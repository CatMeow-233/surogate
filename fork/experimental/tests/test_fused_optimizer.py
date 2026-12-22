"""``optimizer_kernels: triton``: fused stochastic-rounding kernels against the PyTorch oracle.

The kernels run on CPU tensors through Triton's interpreter (``_triton_interpreter``),
so these tests check the kernels' arithmetic and indexing, not their speed.
``test_every_kernel_variant_compiles_for_sm120`` compiles them for the RTX 5090
without a GPU; ``test_cuda_kernels_reproduce_the_oracle`` runs the oracle checks
compiled on a CUDA device when one is present.
"""

from __future__ import annotations

import contextlib
import copy
import io
import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import _triton_interpreter
import numpy as np
import pytest
import torch
from surogate.experimental.train import counter_rounding as cr
from surogate.experimental.train.optim import RankScaledAdamW
from torch.utils._python_dispatch import TorchDispatchMode

pytestmark = pytest.mark.skipif(_triton_interpreter.triton is None, reason="triton is not installed")

if _triton_interpreter.triton is not None:
    import triton
    import triton.language as tl
    from surogate.experimental.train import triton_optim

    @triton.jit(do_not_specialize=["seed", "step"])
    def _round_kernel(x_ptr, out_ptr, n, base_block, seed, step, ROWS: tl.constexpr):
        blocks = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS).to(tl.int64)
        lane = tl.arange(0, 4)
        offsets = blocks[:, None] * 4 + lane[None, :]
        mask = offsets < n
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        rounded = triton_optim._round_tile(x, base_block + blocks[:, None], lane[None, :], seed, step)
        tl.store(out_ptr + offsets, rounded, mask=mask)


BF16_MAX = torch.finfo(torch.bfloat16).max


def _bits(tensor):
    return tensor.contiguous().view(torch.int16)


def _optimizer(params, kernels="triton", **options):
    defaults = dict(lr=1e-2, stochastic_rounding=True, rank=1, weight_decay=0.0, scale_rule="rms")
    return RankScaledAdamW(params, kernels=kernels, **{**defaults, **options})


def _parameter(shape, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.nn.Parameter(torch.randn(shape, generator=generator).to(torch.bfloat16))


def _gradient(shape, seed):
    generator = torch.Generator().manual_seed(1000 + seed)
    return torch.randn(shape, generator=generator).to(torch.bfloat16)


@pytest.mark.parametrize("base_block", [0, (1 << 32) - 1, 3 << 33])
@pytest.mark.parametrize("seed, step", [(42, 1), ((1 << 63) - 5, (1 << 40) + 7)])
def test_rounding_helper_reproduces_the_oracle_bit_for_bit(base_block, seed, step):
    values = torch.cat(
        [
            torch.randn(1500, generator=torch.Generator().manual_seed(1)) * 10,
            torch.tensor([0.0, -0.0, math.inf, -math.inf, math.nan, 3.0e38, -3.39e38, BF16_MAX, 2.0**-140]),
        ]
    )
    out = torch.empty(values.numel(), dtype=torch.bfloat16)
    _round_kernel[(triton.cdiv(values.numel(), 64 * 4),)](values, out, values.numel(), base_block, seed, step, ROWS=64)
    expected = cr.stochastic_round_bfloat16(values, seed, step, start=base_block * 4)
    # NaN stays NaN; its payload is whatever the conversion produces (PyTorch's vector code gives 0xFFFF).
    assert torch.equal(out.isnan(), expected.isnan())
    assert torch.equal(_bits(out)[~out.isnan()], _bits(expected)[~expected.isnan()])


def _adam_oracle(param, gradient, first, second, group, moment_step):
    """The fused AdamW+SR arithmetic with each operation rounded to FP32 separately."""
    beta1, beta2 = group["betas"]
    g = gradient.float().reshape(-1)
    first = first.reshape(-1) * beta1 + (1 - beta1) * g
    second = second.reshape(-1) * beta2 + (1 - beta2) * (g * g)
    direction = (first / (1 - beta1**moment_step)) / ((second / (1 - beta2**moment_step)).sqrt() + group["eps"])
    value = param.float().reshape(-1)
    if group["weight_decay"]:
        value = value * (1 - group["lr"] * group["weight_decay"])
    return first, second, value - group["lr"] * direction


@pytest.mark.parametrize("weight_decay", [0.0, 0.1])
@pytest.mark.parametrize("shape", [(5,), (1031,), (2, 1, 3)])
def test_vector_kernel_reproduces_the_oracle_and_the_reference_moments(shape, weight_decay):
    param = _parameter(shape)
    optimizer = _optimizer([param], weight_decay=weight_decay)
    reference_param = torch.nn.Parameter(param.detach().clone())
    reference = _optimizer([reference_param], kernels="reference", weight_decay=weight_decay)
    for step in (1, 2, 3):
        gradient = _gradient(shape, step)
        state = optimizer.state.get(param)
        if state:
            first, second = state["exp_avg"].clone(), state["exp_avg_sq"].clone()
        else:
            first = second = torch.zeros(shape)
        before = param.detach().clone()
        param.grad = gradient
        reference_param.grad = gradient.clone()
        optimizer.step()
        reference.step()
        group = optimizer.param_groups[0]
        first, second, value = _adam_oracle(before, gradient, first, second, group, step)
        state = optimizer.state[param]
        assert torch.equal(state["exp_avg"].reshape(-1), first)
        assert torch.equal(state["exp_avg_sq"].reshape(-1), second)
        expected = cr.stochastic_round_bfloat16(value, state["seed"], step).view(shape)
        assert torch.equal(_bits(param.detach()), _bits(expected))
        # Moments follow the reference path to FP32 rounding; the weights differ only by rounding noise.
        reference_state = reference.state[reference_param]
        torch.testing.assert_close(state["exp_avg"], reference_state["exp_avg"], rtol=1e-6, atol=1e-7)
        assert state["step"] == reference_state["step"] == step


def _expected_factor(gradient, basis, first, second, side, group, moment_step):
    """Float64 formula of RankScaledAdamW's per-matrix multiplier, from the moments before the step."""
    g = gradient.double().numpy()
    p = basis.double().numpy()
    sketch = g @ p if side == "right" else np.swapaxes(p, -2, -1) @ g
    beta1, beta2 = group["betas"]
    m = first.double().numpy() * beta1 + (1 - beta1) * sketch
    v = second.double().numpy() * beta2 + (1 - beta2) * sketch**2
    update = (m / (1 - beta1**moment_step)) / (np.sqrt(v / (1 - beta2**moment_step)) + group["eps"])
    axes = (-2, -1)
    factor = np.sqrt((update**2).sum(axes)) / (np.sqrt((sketch**2).sum(axes)) + group["eps"]) * group["scale"]
    if group["scale_rule"] == "rms":
        nonzeros = np.count_nonzero(g, axis=axes).astype(np.float64)
        absolute, squares = np.abs(g).sum(axes), (g**2).sum(axes)
        ratio = np.divide(math.pi / 2 * absolute**2, squares, out=np.zeros_like(squares), where=squares > 0)
        support = np.where(squares > 0, np.minimum(ratio, nonzeros), nonzeros)
        factor = factor * np.sqrt(support / np.maximum(np.count_nonzero(update, axis=axes), 1))
    return m, v, factor.reshape(-1)


def _sketch_error_bound(gradient, basis, side):
    g, p = np.abs(gradient.double().numpy()), np.abs(basis.double().numpy())
    magnitude = g @ p if side == "right" else np.swapaxes(p, -2, -1) @ g
    return gradient.shape[-1 if side == "right" else -2] * 2.0**-24 * magnitude


def _assert_within(actual, expected, rtol, atol):
    actual = actual.double().numpy()
    excess = np.abs(actual - expected) - (rtol * np.abs(expected) + atol)
    assert excess.max() <= 0, (
        f"largest excess over the tolerance {excess.max():.3g} at {np.unravel_index(excess.argmax(), excess.shape)}"
    )


@pytest.mark.parametrize("scale_rule", ["rms", "constant"])
@pytest.mark.parametrize("rank", [1, 3])
@pytest.mark.parametrize("shape", [(40, 9), (9, 40), (2, 24, 7), (3, 6, 30), (70, 5)])
def test_projected_kernels_reproduce_the_formula_and_round_with_the_counter_stream(shape, rank, scale_rule):
    if rank >= min(shape[-2:]):
        pytest.skip("not projected")
    _check_projected_against_the_formula(shape, rank, scale_rule)


# Shapes whose sketch is split along the reduced dimension (split-K), on both sides. The Qwen3 attention
# and down projections (4096x4096, 1024x4096, 4096x12288) take the right side with 4 to 16 splits; the
# shapes above all have one split on the right.
SPLIT_K = [((64, 300), 1, "right"), ((48, 520), 3, "right"), ((2, 40, 400), 2, "right"), ((300, 64), 1, "left")]


def _side_and_splits(shape, rank):
    param = _parameter(shape)
    optimizer = _optimizer([param], rank=rank)
    param.grad = _gradient(shape, 0)
    optimizer.step()
    side = optimizer.state[param]["projection_side"]
    matrices = math.prod(shape[:-2])
    return side, triton_optim._sketch_geometry(side, shape[-2], shape[-1], matrices, rank)["splits"]


@pytest.mark.parametrize("scale_rule", ["rms", "constant"])
@pytest.mark.parametrize("shape, rank, side", SPLIT_K)
def test_split_k_sketches_reproduce_the_formula(shape, rank, side, scale_rule):
    chosen, splits = _side_and_splits(shape, rank)
    assert chosen == side and splits > 1, "the shape must exercise split-K on this side"
    _check_projected_against_the_formula(shape, rank, scale_rule)


def _check_projected_against_the_formula(shape, rank, scale_rule):
    param = _parameter(shape)
    optimizer = _optimizer([param], rank=rank, scale_rule=scale_rule, weight_decay=0.05, scale=0.7)
    captured = []
    original = triton_optim.projected_sr_step

    def capture(*args):
        captured.append(original(*args))
        return captured[-1]

    triton_optim.projected_sr_step = capture
    try:
        for step in (1, 2, 3):
            gradient = _gradient(shape, step)
            if step == 3:
                gradient[..., : shape[-2] // 2, :] = 0  # a row-sparse gradient: support below nnz
            state = optimizer.state.get(param)
            first = state["exp_avg"].clone() if state else None
            second = state["exp_avg_sq"].clone() if state else None
            before = param.detach().clone()
            param.grad = gradient
            optimizer.step()
            state = optimizer.state[param]
            if first is None:
                first = second = torch.zeros_like(state["exp_avg"])
            group = optimizer.param_groups[0]
            m, v, factor = _expected_factor(
                gradient, state["projector"], first, second, state["projection_side"], group, step
            )
            # FP32 sketch sums carry an absolute error up to about n * 2**-24 * sum |g p| (n summands);
            # near-cancelling sums are compared against that bound rather than relatively.
            bound = _sketch_error_bound(gradient, state["projector"], state["projection_side"])
            beta1, beta2 = group["betas"]
            sketch = (m - beta1 * first.double().numpy()) / (1 - beta1)
            _assert_within(state["exp_avg"], m, 1e-5, (1 - beta1) * bound + 1e-7)
            _assert_within(state["exp_avg_sq"], v, 1e-5, (1 - beta2) * (2 * np.abs(sketch) + bound) * bound + 1e-9)
            kernel_factor = captured[-1]
            np.testing.assert_allclose(kernel_factor.double().numpy(), factor, rtol=2e-5)
            # Given the kernel's factor, the stored weights are the oracle's rounding bit for bit.
            matrices = kernel_factor.numel()
            g = gradient.float().reshape(matrices, -1) * kernel_factor[:, None]
            value = before.float().reshape(matrices, -1) * (1 - group["lr"] * group["weight_decay"]) - group["lr"] * g
            expected = cr.stochastic_round_bfloat16(value.reshape(-1), state["seed"], step).view(shape)
            assert torch.equal(_bits(param.detach()), _bits(expected))
    finally:
        triton_optim.projected_sr_step = original


@pytest.mark.parametrize("shape", [(33, 70), (64, 300), (300, 64)])
def test_draws_do_not_depend_on_block_size_or_split_count(monkeypatch, shape):
    results = []
    for rows, programs in ((256, 1024), (16, 1)):
        monkeypatch.setattr(triton_optim, "_ROWS", rows)
        monkeypatch.setattr(triton_optim, "_TARGET_SKETCH_PROGRAMS", programs)
        param = _parameter(shape)
        vector = _parameter((300,), seed=5)
        optimizer = _optimizer([param, vector], scale_rule="constant")
        for step in (1, 2):
            param.grad = _gradient(shape, step)
            vector.grad = _gradient((300,), step)
            optimizer.step()
        results.append((param.detach().clone(), vector.detach().clone()))
    assert torch.equal(_bits(results[0][1]), _bits(results[1][1]))
    # Split-K reorders the sketch sums, so the factor may differ in its last bits; the noise does not.
    differing = (_bits(results[0][0]) != _bits(results[1][0])).float().mean().item()
    assert differing < 0.01


class _Stub:
    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls[self.name] += 1

        return launch


class _CountOps(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops[str(func.overloadpacket)] += 1
        return func(*args, **(kwargs or {}))


def _model_like_parameters():
    # Vectors, a square matrix, a right and a left projection, an expert batch, and a 3.2M-element
    # matrix that the reference updates in four 2**20-element chunks.
    shapes = [(64,), (64,), (64, 64), (48, 160), (160, 48), (4, 32, 96), (1600, 2000)]
    return [_parameter(shape, seed) for seed, shape in enumerate(shapes)]


def test_one_launch_per_vector_three_per_matrix_and_no_generators(monkeypatch):
    params = _model_like_parameters()
    calls = Counter()
    for name in ("_adamw_sr_kernel", "_scaled_sr_kernel", "_sketch_right_kernel", "_sketch_left_kernel"):
        monkeypatch.setattr(triton_optim, name, _Stub(name, calls))
    monkeypatch.setattr(triton_optim, "_rank_adam_factor_kernel", _Stub("_rank_adam_factor_kernel", calls))
    optimizer = _optimizer(params)
    for param in params:
        param.grad = torch.ones_like(param)
    optimizer.step()  # first step draws the projections
    calls.clear()
    generators = []
    real_generator = torch.Generator
    monkeypatch.setattr(torch, "Generator", lambda *a, **k: generators.append(1) or real_generator(*a, **k))
    with _CountOps() as counted:
        optimizer.step()
    vectors, matrices = 2, len(params) - 2
    assert sum(calls.values()) == vectors + 3 * matrices
    assert calls["_adamw_sr_kernel"] == vectors and calls["_scaled_sr_kernel"] == matrices
    assert calls["_rank_adam_factor_kernel"] == matrices
    assert not generators
    # Host-side PyTorch operations: buffer allocations only (partial sketches, three support
    # sums and the factors per matrix), no elementwise work. Optimizer.step adds a profiler range.
    work = {name: count for name, count in counted.ops.items() if not name.startswith("profiler.")}
    assert work == {"aten.empty": 5 * matrices}, counted.ops


def test_reference_path_operation_count_for_the_same_parameters():
    """The comparison the fused path replaces: PyTorch operations of one reference step (no refresh)."""
    params = _model_like_parameters()
    optimizer = _optimizer(params, kernels="reference")
    for param in params:
        param.grad = torch.ones_like(param)
    optimizer.step()
    with _CountOps() as counted:
        optimizer.step()
    chunk = 1 << 20
    chunks = sum(
        math.prod(p.shape[:-2]) * math.ceil(math.prod(p.shape[-2:]) / chunk)
        if p.ndim >= 2
        else math.ceil(p.numel() / chunk)
        for p in params
    )
    assert counted.ops["aten.randint"] == chunks == 13
    # At least a dozen operations per chunk against the fused path's 1 or 3 launches per parameter.
    assert sum(counted.ops.values()) >= 12 * chunks, counted.ops


def test_sub_ulp_updates_accumulate_in_expectation():
    param = torch.nn.Parameter(torch.ones(1 << 15, dtype=torch.bfloat16))
    optimizer = _optimizer([param], lr=2e-5)
    param.grad = torch.ones_like(param)
    optimizer.step()
    assert (param != 1).any()
    # Adam's first step moves every element by lr; in expectation the rounded weights do too.
    sd = math.sqrt(2e-5 / 2**-8 * (1 - 2e-5 / 2**-8) / param.numel()) * 2**-8
    assert abs(param.double().mean().item() - (1 - 2e-5)) < 5 * sd


def test_identical_parameters_round_independently_and_hooks_match_step():
    shape = (24, 40)
    first, second = _parameter(shape), _parameter(shape)
    hooked = [torch.nn.Parameter(first.detach().clone()), torch.nn.Parameter(second.detach().clone())]
    optimizer = _optimizer([first, second])
    hook_optimizer = _optimizer(hooked)
    for step in (1, 2):
        gradient = _gradient(shape, step)
        for param in (first, second, *hooked):
            param.grad = gradient.clone()
        optimizer.step()
        for param in hooked:
            hook_optimizer.step_parameter(param)
    assert torch.equal(_bits(first.detach()), _bits(hooked[0].detach()))
    assert torch.equal(_bits(second.detach()), _bits(hooked[1].detach()))
    same_start = _optimizer([torch.nn.Parameter(first.detach().clone()), torch.nn.Parameter(first.detach().clone())])
    a, b = same_start.param_groups[0]["params"]
    a.grad = b.grad = _gradient(shape, 9)
    same_start.step()
    assert not torch.equal(_bits(a.detach()), _bits(b.detach())), "parameters must not share rounding noise"


def test_checkpoint_resume_continues_the_same_stream():
    shapes = [(30,), (20, 45)]
    params = [_parameter(shape, seed) for seed, shape in enumerate(shapes)]
    optimizer = _optimizer(params, update_interval=2)
    resumed_params = None
    for step in range(1, 5):
        for index, param in enumerate(params):
            param.grad = _gradient(shapes[index], step)
        if step == 3:
            buffer = io.BytesIO()
            torch.save(optimizer.state_dict(), buffer)
            resumed_params = [torch.nn.Parameter(param.detach().clone()) for param in params]
            resumed = _optimizer(resumed_params, update_interval=2)
            buffer.seek(0)
            resumed.load_state_dict(torch.load(buffer, weights_only=True))
        optimizer.step()
        if resumed_params is not None:
            for index, param in enumerate(resumed_params):
                param.grad = _gradient(shapes[index], step)
            resumed.step()
    for param, other in zip(params, resumed_params, strict=True):
        assert torch.equal(_bits(param.detach()), _bits(other.detach()))


def test_non_stochastic_parameters_take_the_reference_path_bitwise():
    shape = (12, 20)
    results = []
    for kernels in ("reference", "triton"):
        bf16 = _parameter(shape)
        fp32 = torch.nn.Parameter(_parameter(shape).detach().float())
        optimizer = _optimizer([bf16, fp32], kernels=kernels, stochastic_rounding=False)
        for step in (1, 2):
            bf16.grad = _gradient(shape, step)
            fp32.grad = _gradient(shape, step).float()
            optimizer.step()
        results.append((bf16.detach().clone(), fp32.detach().clone()))
    assert torch.equal(_bits(results[0][0]), _bits(results[1][0]))
    assert torch.equal(results[0][1], results[1][1])


def test_unsupported_devices_ranks_and_names_are_refused_before_state_changes(monkeypatch):
    with pytest.raises(ValueError, match="kernels must be one of"):
        RankScaledAdamW([_parameter((3,))], kernels="cuda")
    param = _parameter((40, 50))
    optimizer = _optimizer([param], rank=33)
    param.grad = _gradient((40, 50), 1)
    with pytest.raises(ValueError, match="ranks up to 32"):
        optimizer.step()
    assert not optimizer.state[param]
    monkeypatch.delenv("TRITON_INTERPRET")
    vector = _parameter((8,))
    optimizer = _optimizer([vector])
    vector.grad = _gradient((8,), 1)
    with pytest.raises(RuntimeError, match="runs on CUDA parameters"):
        optimizer.step()
    assert not optimizer.state[vector]


def test_every_kernel_variant_compiles_for_sm120(tmp_path):
    """Triton's real compiler, no GPU: every variant the Qwen3 shapes select, spill-free when cuobjdump is found."""
    script = Path(__file__).resolve().parents[1] / "bench" / "optimizer_step.py"
    env = {key: value for key, value in os.environ.items() if key != "TRITON_INTERPRET"}
    env["TRITON_CACHE_DIR"] = str(tmp_path)
    result = subprocess.run(
        [sys.executable, str(script), "--compile-sm120"], env=env, capture_output=True, text=True, timeout=900
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"failures": 0' in result.stdout


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_kernels_reproduce_the_oracle():
    """Compiled kernels (no interpreter) on the GPU: the same oracle checks, in a fresh process."""
    script = Path(__file__).resolve().parents[1] / "bench" / "optimizer_step.py"
    env = {key: value for key, value in os.environ.items() if key != "TRITON_INTERPRET"}
    result = subprocess.run(
        [sys.executable, str(script), "--check"], env=env, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_state_dict_matches_the_reference_format():
    shape = (16, 40)
    states = []
    for kernels in ("reference", "triton"):
        param = _parameter(shape)
        optimizer = _optimizer([param], kernels=kernels)
        param.grad = _gradient(shape, 1)
        optimizer.step()
        state = copy.deepcopy(optimizer.state_dict())
        states.append({key: (type(value), getattr(value, "shape", None)) for key, value in state["state"][0].items()})
    assert states[0] == states[1]


def test_kernels_launch_on_the_parameter_device(monkeypatch):
    """Triton launches on the current CUDA device; the step functions make the parameter's device current."""
    entered = []

    class _Recorder:
        def __init__(self, device):
            self.device = device

        def __enter__(self):
            entered.append(self.device)

        def __exit__(self, *exc):
            return False

    class _CudaParameter:
        is_cuda = True
        device = torch.device("cuda", 1)

    monkeypatch.setattr(torch.cuda, "device", _Recorder)
    for step in (triton_optim.adamw_sr_step, triton_optim.projected_sr_step):
        with pytest.raises(KeyError):  # the empty state fails inside the guard, before any launch
            step(_CudaParameter(), None, {}, {"rank": 1})
    assert entered == [torch.device("cuda", 1)] * 2
    assert isinstance(triton_optim._device_guard(torch.zeros(1)), contextlib.nullcontext)


def test_configuration_rank_limit_matches_the_kernels():
    from surogate.experimental.train.config import TrainConfig

    values = dict(
        model_config={"model_type": "llama"},
        train_jsonl="tokens.jsonl",
        output_dir="out",
        device="cuda",
        optimizer_kernels="triton",
    )
    assert TrainConfig(**values, projection_rank=triton_optim.MAX_RANK).projection_rank == triton_optim.MAX_RANK
    with pytest.raises(ValueError, match="up to 32"):
        TrainConfig(**values, projection_rank=triton_optim.MAX_RANK + 1)
