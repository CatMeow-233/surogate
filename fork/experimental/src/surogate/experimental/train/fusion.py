"""Fused RMSNorm, RoPE and SwiGLU for Hugging Face decoder models (``fused_kernels``).

Hugging Face runs these three as chains of eager elementwise operations and lets
autograd keep every intermediate it needs. ``apply_fused_kernels`` replaces them
on one built model with single autograd functions from one of two backends:

``torch`` (default backend; CPU and GPU)
    Custom autograd functions written with PyTorch operations. The forward pass
    runs the operations of the Hugging Face code in the same order, so its
    outputs are bitwise equal. What changes is what autograd keeps for the
    backward pass, measured on CPU with saved-tensor hooks
    (``tests/test_fused_kernels.py``):

    - RMSNorm keeps its input and one FP32 reciprocal RMS per row instead of an
      FP32 copy of the input plus the normalized tensor: 4 bytes less per
      element with a trainable weight in FP32 or BF16; with a frozen weight
      (LoRA) autograd keeps no normalized tensor, so 2 bytes less in BF16 and
      nothing less in FP32. Its backward pass uses
      the closed-form gradient, so its gradients differ from autograd's by
      rounding. On the tests' tiny Qwen3 the largest gradient error relative
      to an FP64 oracle was 0.9e-6 (autograd 1.3e-6) in FP32 and 0.0193
      (autograd 0.0189) in BF16.
    - SwiGLU keeps the gate and up projections instead of these and
      ``silu(gate)``; the backward pass recomputes ``silu(gate)`` with the
      operation autograd uses and calls the same ``silu_backward``, so its
      gradients are bitwise equal.
    - RoPE: the torch backend has nothing to remove (autograd keeps only
      ``cos`` and ``sin``), so it refuses ``rope``.

    The number of kernels a step launches is about the same: these functions
    save memory, they do not fuse launches.

``liger`` (CUDA only; needs the ``liger-kernel`` package, tested with 0.8.7)
    Liger Kernel's Triton functions (https://github.com/linkedin/Liger-Kernel):
    ``LigerRMSNormFunction`` (Llama casting), ``LigerSiLUMulFunction`` and
    ``liger_rotary_pos_emb``. One kernel per operation and direction. Its
    arithmetic differs from Hugging Face's by rounding; nothing about it has
    been measured on a GPU here.

What is replaced. RMSNorm: modules of the classes in ``RMS_NORM_CLASSES``, after
a probe shows that the module's own forward computes ``weight * normalize(x)``
bitwise as the torch reference does (this rejects, for example, Gemma's
``1 + weight`` form, whatever the class is called). SwiGLU: the ``forward`` of
modules of the classes in ``MLP_CLASSES`` whose ``act_fn`` the probe shows to be
SiLU; the projections, including PEFT LoRA wrappers, are called unchanged.
RoPE: the module-level ``apply_rotary_pos_emb`` of the modeling module of each
attention class in ``ATTENTION_CLASSES``, after a probe on a fixed input. The
RoPE replacement is visible to every model of that architecture in the process
until ``FusedKernels.restore()``; ``run_training`` restores it in a ``finally``.
RMSNorm and SwiGLU are instance attributes of the model's own modules.

Every replacement counts its calls. ``FusedKernels.check_called()`` raises if a
requested kernel was never called during a forward pass, so a Transformers
version that stops calling the replaced function fails the first step instead of
silently training without it. Probes use a private generator and no dropout, so
applying the kernels does not change the global random state.
"""

from __future__ import annotations

import importlib
import sys
import types
from collections.abc import Callable, Iterable

import torch
import torch.nn.functional as F
from surogate.experimental.train.config import FUSED_KERNEL_BACKENDS as BACKENDS
from surogate.experimental.train.config import FUSED_KERNELS as KERNELS
from torch import nn

# Classes whose forward is `weight * (x.float() * rsqrt(mean(x^2) + eps)).to(x.dtype)` in
# Transformers 5.x. The probe in _check_rms_norm still verifies each module.
RMS_NORM_CLASSES = frozenset({"LlamaRMSNorm", "MistralRMSNorm", "Qwen2RMSNorm", "Qwen3RMSNorm", "Qwen3MoeRMSNorm"})
# Classes whose forward is `down_proj(act_fn(gate_proj(x)) * up_proj(x))`.
MLP_CLASSES = frozenset({"LlamaMLP", "MistralMLP", "Qwen2MLP", "Qwen3MLP", "Qwen3MoeMLP"})
# Attention classes whose forward calls the module-level apply_rotary_pos_emb(q, k, cos, sin).
ATTENTION_CLASSES = frozenset(
    {"LlamaAttention", "MistralAttention", "Qwen2Attention", "Qwen3Attention", "Qwen3MoeAttention"}
)

LIGER_TESTED_VERSION = "0.8.7"


# --------------------------------------------------------------------------- torch backend


class _RMSNormFunction(torch.autograd.Function):
    """Hugging Face RMSNorm; keeps the input and one FP32 reciprocal RMS per row."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        # The same operations, in the same order, as the Hugging Face forward.
        input_dtype = x.dtype
        xf = x.to(torch.float32)
        variance = xf.pow(2).mean(-1, keepdim=True)
        rstd = torch.rsqrt(variance + eps)
        out = weight * (xf * rstd).to(input_dtype)
        ctx.save_for_backward(x, weight, rstd)
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        x, weight, rstd = ctx.saved_tensors
        xf = x.to(torch.float32)
        normed = xf * rstd
        grad_weight = None
        if ctx.needs_input_grad[1]:
            # d(weight * n) / d weight, summed over every leading dimension, in FP32.
            product = grad.to(torch.float32) * normed.to(x.dtype).to(torch.float32)
            grad_weight = product.reshape(-1, product.shape[-1]).sum(0).to(weight.dtype)
        grad_x = None
        if ctx.needs_input_grad[0]:
            # As autograd does, the gradient reaching the FP32 normalized value is (grad * weight)
            # in the output dtype, converted to FP32. Then, with n = x * r and r = rsqrt(mean(x^2) + eps):
            # dx = r * (g - n * mean(g * n)).
            g = (grad * weight).to(torch.float32)
            grad_x = (rstd * (g - normed * (g * normed).mean(-1, keepdim=True))).to(x.dtype)
        return grad_x, grad_weight, None


class _SiLUMulFunction(torch.autograd.Function):
    """silu(gate) * up; keeps gate and up and recomputes silu(gate) in backward."""

    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(gate, up)
        return F.silu(gate) * up

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        gate, up = ctx.saved_tensors
        grad_gate = grad_up = None
        # The operations autograd runs for silu(gate) * up: MulBackward multiplies the incoming
        # gradient by the other factor and SiluBackward calls aten.silu_backward.
        if ctx.needs_input_grad[1]:
            grad_up = grad * F.silu(gate)
        if ctx.needs_input_grad[0]:
            grad_gate = torch.ops.aten.silu_backward(grad * up, gate)
        return grad_gate, grad_up


def torch_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return _RMSNormFunction.apply(x, weight, eps)


def torch_silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _SiLUMulFunction.apply(gate, up)


def reference_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The Hugging Face Llama/Qwen RMSNorm forward, for probes and tests."""
    input_dtype = x.dtype
    xf = x.to(torch.float32)
    variance = xf.pow(2).mean(-1, keepdim=True)
    return weight * (xf * torch.rsqrt(variance + eps)).to(input_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def reference_rope(q, k, cos, sin, unsqueeze_dim=1):
    """The Hugging Face Llama/Qwen apply_rotary_pos_emb, for probes and tests."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


# --------------------------------------------------------------------------- backends


class _Backend:
    name = ""

    def rms_norm(self, x, weight, eps):  # pragma: no cover - interface
        raise NotImplementedError

    def silu_mul(self, gate, up):  # pragma: no cover - interface
        raise NotImplementedError

    def rope(self, original: Callable) -> Callable | None:  # pragma: no cover - interface
        raise NotImplementedError


class _TorchBackend(_Backend):
    name = "torch"

    def rms_norm(self, x, weight, eps):
        return torch_rms_norm(x, weight, eps)

    def silu_mul(self, gate, up):
        return torch_silu_mul(gate, up)

    def rope(self, original):
        return None


class _LigerBackend(_Backend):
    name = "liger"

    def __init__(self):
        try:
            rms = importlib.import_module("liger_kernel.ops.rms_norm")
            swiglu = importlib.import_module("liger_kernel.ops.swiglu")
            rope = importlib.import_module("liger_kernel.transformers.rope")
        except ImportError as error:
            raise ValueError(
                "fused_kernel_backend: liger needs the liger-kernel package "
                f"(tested with {LIGER_TESTED_VERSION}) in the training environment"
            ) from error
        self._rms = rms.LigerRMSNormFunction
        self._silu_mul = swiglu.LigerSiLUMulFunction
        self._rope = rope.liger_rotary_pos_emb
        self.version = getattr(sys.modules.get("liger_kernel"), "__version__", None)

    def rms_norm(self, x, weight, eps):
        # Positional (X, W, eps) with Liger's defaults: offset 0, Llama casting, as its Qwen3 patch uses.
        return self._rms.apply(x, weight, eps)

    def silu_mul(self, gate, up):
        return self._silu_mul.apply(gate, up)

    def rope(self, original):
        liger = self._rope

        def fused(q, k, cos, sin, unsqueeze_dim=1):
            # Liger rotates the whole head with duplicated cos/sin and unsqueeze_dim 1, which is
            # what these architectures pass; anything else keeps the original function.
            if unsqueeze_dim != 1 or cos.shape[-1] != q.shape[-1]:
                return original(q, k, cos, sin, unsqueeze_dim)
            return liger(q, k, cos, sin)

        return fused


def _backend(name: str) -> _Backend:
    if name == "torch":
        return _TorchBackend()
    if name == "liger":
        return _LigerBackend()
    raise ValueError(f"fused_kernel_backend must be one of {', '.join(BACKENDS)}")


# --------------------------------------------------------------------------- application


def _probe_generator() -> torch.Generator:
    return torch.Generator().manual_seed(20261222)


def _check_rms_norm(module: nn.Module) -> None:
    weight = getattr(module, "weight", None)
    eps = getattr(module, "variance_epsilon", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 1 or not isinstance(eps, float):
        raise ValueError(f"{type(module).__name__} lacks the weight/variance_epsilon of a Llama-style RMSNorm")
    generator = _probe_generator()
    x = torch.randn((3, weight.shape[0]), generator=generator).to(device=weight.device, dtype=weight.dtype)
    with torch.no_grad():
        probe_weight = torch.randn(weight.shape, generator=generator).to(device=weight.device, dtype=weight.dtype)
        saved = weight.detach().clone()
        try:
            weight.copy_(probe_weight)
            expected = reference_rms_norm(x, weight, eps)
            actual = type(module).forward(module, x)
        finally:
            weight.copy_(saved)
    if not torch.equal(actual, expected):
        raise ValueError(f"{type(module).__name__}.forward does not compute the Llama-style RMSNorm; not fusing it")


def _check_mlp(module: nn.Module) -> None:
    for name in ("gate_proj", "up_proj", "down_proj", "act_fn"):
        if not hasattr(module, name):
            raise ValueError(f"{type(module).__name__} lacks {name}; not fusing its SwiGLU")
    x = torch.randn((4, 8), generator=_probe_generator())
    with torch.no_grad():
        if not torch.equal(module.act_fn(x), F.silu(x)):
            raise ValueError(f"{type(module).__name__}.act_fn is not SiLU; not fusing its SwiGLU")


def _check_rope(function: Callable) -> None:
    generator = _probe_generator()
    q, k = torch.randn((1, 2, 3, 8), generator=generator), torch.randn((1, 1, 3, 8), generator=generator)
    cos, sin = torch.randn((1, 3, 8), generator=generator), torch.randn((1, 3, 8), generator=generator)
    expected, actual = reference_rope(q, k, cos, sin), function(q, k, cos, sin)
    if not all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True)):
        raise ValueError("apply_rotary_pos_emb does not compute the Llama-style RoPE; not fusing it")


class FusedKernels:
    """The replacements applied to one model; ``restore()`` undoes all of them."""

    def __init__(self, names: tuple[str, ...], backend: _Backend):
        self.names = names
        self.backend = backend
        self.calls = dict.fromkeys(names, 0)
        self.replaced = dict.fromkeys(names, 0)
        self._instance_forwards: list[nn.Module] = []
        self._module_functions: list[tuple[types.ModuleType, Callable]] = []

    def summary(self) -> dict:
        return {
            "backend": self.backend.name,
            "backend_version": getattr(self.backend, "version", None),
            "kernels": list(self.names),
            "replaced": dict(self.replaced),
        }

    def check_called(self) -> None:
        missing = [name for name in self.names if not self.calls[name]]
        if missing:
            raise ValueError(
                f"fused kernels {', '.join(missing)} were requested but the model never called them; "
                "this Transformers version may route around the replaced functions"
            )

    def restore(self) -> None:
        for module in self._instance_forwards:
            module.__dict__.pop("forward", None)
        self._instance_forwards.clear()
        for owner, original in reversed(self._module_functions):
            owner.apply_rotary_pos_emb = original
        self._module_functions.clear()

    def _patch_rms_norm(self, module: nn.Module) -> None:
        backend, calls = self.backend, self.calls

        def forward(self, hidden_states):
            calls["rms_norm"] += 1
            return backend.rms_norm(hidden_states, self.weight, self.variance_epsilon)

        module.forward = types.MethodType(forward, module)
        self._instance_forwards.append(module)
        self.replaced["rms_norm"] += 1

    def _patch_mlp(self, module: nn.Module) -> None:
        backend, calls = self.backend, self.calls

        def forward(self, x):
            calls["swiglu"] += 1
            return self.down_proj(backend.silu_mul(self.gate_proj(x), self.up_proj(x)))

        module.forward = types.MethodType(forward, module)
        self._instance_forwards.append(module)
        self.replaced["swiglu"] += 1

    def _patch_rope(self, owner: types.ModuleType) -> None:
        original = owner.apply_rotary_pos_emb
        if any(module is owner for module, _ in self._module_functions):
            return
        _check_rope(original)
        replacement = self.backend.rope(original)
        if replacement is None:
            raise ValueError(f"fused_kernel_backend {self.backend.name} has no RoPE kernel")
        calls = self.calls

        def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
            calls["rope"] += 1
            return replacement(q, k, cos, sin, unsqueeze_dim)

        self._module_functions.append((owner, original))
        owner.apply_rotary_pos_emb = apply_rotary_pos_emb
        self.replaced["rope"] += 1


def apply_fused_kernels(model: nn.Module, names: Iterable[str], backend: str = "torch") -> FusedKernels:
    """Replace the requested kernels in ``model``; raises before changing anything it cannot replace."""
    names = tuple(names)
    unknown = sorted(set(names) - set(KERNELS))
    if unknown or len(set(names)) != len(names):
        raise ValueError(f"fused_kernels must be distinct names from {', '.join(KERNELS)}")
    chosen = _backend(backend)
    if "rope" in names and chosen.rope(lambda *args: None) is None:
        raise ValueError(f"fused_kernel_backend {backend} has no RoPE kernel; use liger or drop rope")
    fused = FusedKernels(names, chosen)
    norms = [m for m in model.modules() if type(m).__name__ in RMS_NORM_CLASSES] if "rms_norm" in names else []
    mlps = [m for m in model.modules() if type(m).__name__ in MLP_CLASSES] if "swiglu" in names else []
    attention_modules = []
    if "rope" in names:
        seen = set()
        for module in model.modules():
            owner = sys.modules.get(type(module).__module__)
            if type(module).__name__ in ATTENTION_CLASSES and owner is not None and id(owner) not in seen:
                if not callable(getattr(owner, "apply_rotary_pos_emb", None)):
                    raise ValueError(f"{owner.__name__} has no module-level apply_rotary_pos_emb to fuse")
                seen.add(id(owner))
                attention_modules.append(owner)
    for name, found in (("rms_norm", norms), ("swiglu", mlps), ("rope", attention_modules)):
        if name in names and not found:
            raise ValueError(f"fused kernel {name}: the model has no module this trainer knows how to fuse")
    for module in norms + mlps:
        if "forward" in module.__dict__:
            # Something else (an accelerate hook, for example) already wraps this instance.
            raise ValueError(f"{type(module).__name__} already has an instance-level forward; not fusing it")
    for module in norms:
        _check_rms_norm(module)
    for module in mlps:
        _check_mlp(module)
    try:
        for owner in attention_modules:
            fused._patch_rope(owner)
        for module in norms:
            fused._patch_rms_norm(module)
        for module in mlps:
            fused._patch_mlp(module)
    except BaseException:
        fused.restore()
        raise
    return fused
