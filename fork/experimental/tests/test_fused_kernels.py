"""fused_kernels: bitwise forward, gradients, saved-tensor bytes, Liger wiring, restore and refusals."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
import torch
from _saved_tensors import SavedTensorMeter
from surogate.experimental.train import fusion
from surogate.experimental.train.config import TrainConfig
from surogate.experimental.train.engine import run_training
from surogate.experimental.train.fusion import apply_fused_kernels
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

QWEN3 = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    max_position_embeddings=64,
)
BATCH, TOKENS = 2, 12


@pytest.fixture(autouse=True, scope="module")
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def qwen3(dtype=torch.float32, **changes):
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(AutoConfig.for_model("qwen3", **{**QWEN3, **changes}), dtype=dtype)
    with torch.no_grad():
        # Non-trivial norm weights, so that weight gradients and the probe see real values.
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight"):
                parameter.copy_(1 + 0.1 * torch.randn(parameter.shape, generator=torch.Generator().manual_seed(7)))
    return model.train()


def input_ids():
    return torch.randint(0, QWEN3["vocab_size"], (BATCH, TOKENS), generator=torch.Generator().manual_seed(1))


def forward_backward(model):
    """Logits, parameter gradients and the bytes autograd kept, for one forward and backward pass."""
    model.zero_grad(set_to_none=True)
    with SavedTensorMeter(model) as meter:
        logits = model(input_ids=input_ids()).logits
    logits.float().pow(2).mean().backward()
    grads = {name: parameter.grad.clone() for name, parameter in model.named_parameters()}
    return logits.detach(), grads, meter.bytes


def norm_elements():
    """Elements every RMSNorm call normalizes in one forward pass of the QWEN3 stand-in."""
    tokens = BATCH * TOKENS
    q_heads, kv_heads, head_dim = QWEN3["num_attention_heads"], QWEN3["num_key_value_heads"], QWEN3["head_dim"]
    per_layer = 2 * QWEN3["hidden_size"] + q_heads * head_dim + kv_heads * head_dim  # two norms, q_norm, k_norm
    return tokens * (QWEN3["num_hidden_layers"] * per_layer + QWEN3["hidden_size"])  # + final norm


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_torch_backend_keeps_the_forward_bitwise_and_saves_less(dtype):
    model = qwen3(dtype)
    base_logits, base_grads, base_bytes = forward_backward(model)
    measured = {}
    for names in (("rms_norm",), ("swiglu",), ("rms_norm", "swiglu")):
        fused = apply_fused_kernels(model, names)
        try:
            logits, grads, saved = forward_backward(model)
        finally:
            fused.restore()
        assert torch.equal(logits, base_logits), names
        fused.check_called()
        measured[names] = (grads, base_bytes - saved)
    # RMSNorm: Hugging Face keeps an FP32 copy of the input (the input itself in FP32) and the
    # normalized tensor; the fused function keeps the input. 4 bytes per element either way:
    # FP32 keeps x + n instead of x, BF16 keeps x32 (4) + n (2) instead of x (2).
    assert measured[("rms_norm",)][1] == 4 * norm_elements()
    # SwiGLU: silu(gate) is no longer kept, one element per gate element.
    gate = BATCH * TOKENS * QWEN3["intermediate_size"] * QWEN3["num_hidden_layers"]
    assert measured[("swiglu",)][1] == gate * torch.tensor([], dtype=dtype).element_size()
    assert measured[("rms_norm", "swiglu")][1] == measured[("rms_norm",)][1] + measured[("swiglu",)][1]
    # SwiGLU's backward runs autograd's operations: gradients are bitwise equal.
    assert all(torch.equal(measured[("swiglu",)][0][name], base_grads[name]) for name in base_grads)


def test_rms_norm_gradients_are_as_close_to_an_fp64_oracle_as_autograds():
    model = qwen3(torch.float32)
    _, base, _ = forward_backward(model)
    fused = apply_fused_kernels(model, ("rms_norm",))
    try:
        _, grads, _ = forward_backward(model)
    finally:
        fused.restore()
    oracle_model = qwen3(torch.float32).double()
    oracle_model.load_state_dict({key: value.double() for key, value in model.state_dict().items()})
    _, oracle, _ = forward_backward(oracle_model)
    for name, expected in oracle.items():
        scale = expected.abs().max().clamp_min(1e-30)
        autograd_error = float((base[name].double() - expected).abs().max() / scale)
        fused_error = float((grads[name].double() - expected).abs().max() / scale)
        assert fused_error <= max(4 * autograd_error, 1e-6), (name, fused_error, autograd_error)


@pytest.mark.parametrize(("dtype", "saved_per_element"), [(torch.float32, 0), (torch.bfloat16, 2)])
def test_frozen_norm_weights(dtype, saved_per_element):
    """As in LoRA runs: no weight gradient, and autograd no longer keeps the normalized tensor either.

    Hugging Face then keeps the FP32 input (the input itself in FP32), the fused function the
    input: in FP32 both keep the same tensor, in BF16 the fused one keeps 2 bytes instead of 4.
    """
    model = qwen3(dtype)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("norm" not in name)
    _, base_grads, base_bytes = _grads_of_trainable(model)
    fused = apply_fused_kernels(model, ("rms_norm",))
    try:
        _, grads, saved = _grads_of_trainable(model)
    finally:
        fused.restore()
    assert base_bytes - saved == saved_per_element * norm_elements()
    assert grads.keys() == base_grads.keys() and not any("norm" in name for name in grads)


def _grads_of_trainable(model):
    model.zero_grad(set_to_none=True)
    with SavedTensorMeter(model) as meter:
        logits = model(input_ids=input_ids()).logits
    logits.float().pow(2).mean().backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return logits.detach(), grads, meter.bytes


def test_restore_returns_every_module_to_the_hugging_face_code():
    model = qwen3(torch.float32)
    fused = apply_fused_kernels(model, ("rms_norm", "swiglu"))
    assert fused.replaced == {"rms_norm": 9, "swiglu": 2}
    fused.restore()
    assert not any("forward" in module.__dict__ for module in model.modules())


def test_probe_refuses_a_norm_class_with_other_arithmetic():
    class GemmaStyle(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(8))
            self.variance_epsilon = 1e-6

        def forward(self, x):
            return fusion.reference_rms_norm(x, 1 + self.weight, self.variance_epsilon)

    impostor = type("LlamaRMSNorm", (GemmaStyle,), {})
    model = nn.Sequential(impostor())
    before = model[0].weight.detach().clone()
    with pytest.raises(ValueError, match="does not compute the Llama-style RMSNorm"):
        apply_fused_kernels(model, ("rms_norm",))
    assert torch.equal(model[0].weight, before) and "forward" not in model[0].__dict__


def test_probe_does_not_touch_the_global_random_state():
    model = qwen3(torch.float32)
    state = torch.get_rng_state()
    apply_fused_kernels(model, ("rms_norm", "swiglu")).restore()
    assert torch.equal(torch.get_rng_state(), state)


def test_check_called_names_kernels_the_model_never_ran():
    fused = apply_fused_kernels(qwen3(torch.float32), ("rms_norm",))
    try:
        with pytest.raises(ValueError, match="rms_norm were requested but the model never called them"):
            fused.check_called()
    finally:
        fused.restore()


@pytest.mark.parametrize(
    ("names", "backend", "message"),
    [
        (("rope",), "torch", "has no RoPE kernel"),
        (("rms_norm", "rms_norm"), "torch", "distinct names"),
        (("gelu",), "torch", "distinct names"),
        (("rms_norm",), "triton", "fused_kernel_backend must be one of"),
        (("rms_norm",), "liger", "needs the liger-kernel package"),
    ],
)
def test_apply_refuses(names, backend, message, monkeypatch):
    monkeypatch.setitem(sys.modules, "liger_kernel", None)
    with pytest.raises(ValueError, match=message):
        apply_fused_kernels(qwen3(torch.float32), names, backend)


@pytest.fixture
def liger_stand_in(monkeypatch):
    """Liger Kernel's three entry points, computing the Hugging Face arithmetic and counting calls."""
    calls = {"rms_norm": 0, "swiglu": 0, "rope": 0}

    class RMS:
        @staticmethod
        def apply(x, weight, eps):
            calls["rms_norm"] += 1
            return fusion.reference_rms_norm(x, weight, eps)

    class SiLUMul:
        @staticmethod
        def apply(gate, up):
            calls["swiglu"] += 1
            return torch.nn.functional.silu(gate) * up

    def rope(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        calls["rope"] += 1
        return fusion.reference_rope(q, k, cos, sin, unsqueeze_dim)

    modules = {
        "liger_kernel": types.ModuleType("liger_kernel"),
        "liger_kernel.ops": types.ModuleType("liger_kernel.ops"),
        "liger_kernel.ops.rms_norm": types.SimpleNamespace(LigerRMSNormFunction=RMS),
        "liger_kernel.ops.swiglu": types.SimpleNamespace(LigerSiLUMulFunction=SiLUMul),
        "liger_kernel.transformers": types.ModuleType("liger_kernel.transformers"),
        "liger_kernel.transformers.rope": types.SimpleNamespace(liger_rotary_pos_emb=rope),
    }
    modules["liger_kernel"].__version__ = "0.8.7"
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return calls


def test_liger_backend_replaces_all_three_and_restores_the_rope_function(liger_stand_in):
    from transformers.models.qwen3 import modeling_qwen3

    original = modeling_qwen3.apply_rotary_pos_emb
    model = qwen3(torch.float32)
    expected = model(input_ids=input_ids()).logits.detach()
    fused = apply_fused_kernels(model, ("rms_norm", "rope", "swiglu"), "liger")
    try:
        assert modeling_qwen3.apply_rotary_pos_emb is not original
        logits = model(input_ids=input_ids()).logits.detach()
        fused.check_called()
    finally:
        fused.restore()
    assert modeling_qwen3.apply_rotary_pos_emb is original
    assert torch.equal(logits, expected)
    layers = QWEN3["num_hidden_layers"]
    assert liger_stand_in == {"rms_norm": 4 * layers + 1, "swiglu": layers, "rope": layers}
    assert fused.summary() == {
        "backend": "liger",
        "backend_version": "0.8.7",
        "kernels": ["rms_norm", "rope", "swiglu"],
        "replaced": {"rms_norm": 4 * layers + 1, "rope": 1, "swiglu": layers},
    }


def _config(tmp_path: Path, name: str, **changes) -> TrainConfig:
    data = tmp_path / "tokens.jsonl"
    if not data.exists():
        rows = [{"input_ids": [1, 2, 3, 4, 5, 6, 7], "labels": [-100, -100, 3, 4, 5, 6, 7]}] * 3
        data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    values = dict(
        model_config={"model_type": "qwen3", **QWEN3},
        device="cpu",
        dtype="float32",
        train_jsonl=str(data),
        output_dir=str(tmp_path / name),
        gradient_checkpointing=False,
        max_sequence_length=16,
        max_steps=2,
        learning_rate=1e-3,
        optimizer="adamw",
        seed=5,
        shuffle=False,
        save_every=0,
    )
    values.update(changes)
    return TrainConfig(**values)


def _losses(result):
    return [json.loads(line)["loss"] for line in Path(result["metrics_path"]).read_text().splitlines()]


@pytest.mark.parametrize("checkpointing", [False, True])
def test_training_with_fused_kernels_matches_the_first_loss_bitwise(tmp_path, checkpointing):
    base = run_training(_config(tmp_path, "base", gradient_checkpointing=checkpointing))
    fused = run_training(
        _config(tmp_path, "fused", gradient_checkpointing=checkpointing, fused_kernels=["swiglu", "rms_norm"])
    )
    manifest = json.loads(Path(fused["manifest"]).read_text())
    assert manifest["config"]["fused_kernels"] == ["rms_norm", "swiglu"]
    assert manifest["fused_kernels"]["replaced"] == {"rms_norm": 9, "swiglu": 2}
    first, second = _losses(base), _losses(fused)
    assert first[0] == second[0]  # same weights, bitwise-equal forward
    assert abs(first[1] - second[1]) <= 1e-5 * abs(first[1])  # one update with rounded RMSNorm gradients


def test_config_refuses_unsupported_combinations(tmp_path):
    with pytest.raises(ValueError, match="no RoPE kernel"):
        _config(tmp_path, "a", fused_kernels=["rope"])
    with pytest.raises(ValueError, match="applies only when fused_kernels"):
        _config(tmp_path, "b", fused_kernel_backend="liger")
    with pytest.raises(ValueError, match="separate experiments"):
        _config(tmp_path, "c", fused_kernels=["rms_norm"], compile_model=True)
    with pytest.raises(ValueError, match="must not repeat"):
        _config(tmp_path, "d", fused_kernels=["rms_norm", "rms_norm"])
    with pytest.raises(ValueError, match="list of names"):
        _config(tmp_path, "e", fused_kernels="rms_norm")


def test_liger_backend_needs_a_cuda_device(tmp_path, liger_stand_in):
    with pytest.raises(ValueError, match="needs a CUDA device"):
        run_training(_config(tmp_path, "liger", fused_kernels=["rms_norm"], fused_kernel_backend="liger"))


def _recording_apply(monkeypatch, *, skip_forwards=False):
    """Wrap apply_fused_kernels as run_training calls it; record the model and the FusedKernels object.

    The wrapper also replaces the Qwen3 modeling module's apply_rotary_pos_emb through the object's
    own bookkeeping, as the liger backend's RoPE kernel does (that backend itself needs CUDA), so the
    trainer's restore of a process-wide replacement is checked on CPU. With ``skip_forwards`` the
    instance replacements are removed again at once: the model then runs the Hugging Face code and
    never calls a requested kernel.
    """
    from transformers.models.qwen3 import modeling_qwen3

    original_rope = modeling_qwen3.apply_rotary_pos_emb
    monkeypatch.setattr(modeling_qwen3, "apply_rotary_pos_emb", original_rope)  # undone at teardown
    seen = {}
    apply = fusion.apply_fused_kernels

    def recording(model, names, backend="torch"):
        fused = apply(model, names, backend)
        if skip_forwards:
            for module in fused._instance_forwards:
                module.__dict__.pop("forward")
        fused._module_functions.append((modeling_qwen3, original_rope))
        modeling_qwen3.apply_rotary_pos_emb = lambda *args, **kwargs: original_rope(*args, **kwargs)
        seen.update(model=model, fused=fused)
        return fused

    monkeypatch.setattr(fusion, "apply_fused_kernels", recording)
    return seen, modeling_qwen3, original_rope


def _assert_restored(seen, modeling_qwen3, original_rope):
    assert not any("forward" in module.__dict__ for module in seen["model"].modules())
    assert modeling_qwen3.apply_rotary_pos_emb is original_rope


def test_training_restores_every_replacement_after_the_run(tmp_path, monkeypatch):
    seen, modeling_qwen3, original_rope = _recording_apply(monkeypatch)
    run_training(_config(tmp_path, "restored", fused_kernels=["rms_norm", "swiglu"]))
    assert seen["fused"].calls["rms_norm"] and seen["fused"].calls["swiglu"]
    _assert_restored(seen, modeling_qwen3, original_rope)


def test_training_fails_at_the_first_step_when_a_kernel_is_never_called(tmp_path, monkeypatch):
    seen, modeling_qwen3, original_rope = _recording_apply(monkeypatch, skip_forwards=True)
    with pytest.raises(ValueError, match="rms_norm, swiglu were requested but the model never called them"):
        run_training(_config(tmp_path, "never_called", fused_kernels=["rms_norm", "swiglu"]))
    assert (tmp_path / "never_called" / "metrics.jsonl").read_text(encoding="utf-8") == ""  # no step recorded
    _assert_restored(seen, modeling_qwen3, original_rope)
