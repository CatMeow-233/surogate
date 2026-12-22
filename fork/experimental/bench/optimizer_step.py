"""One RankScaledAdamW step on the parameter shapes of a Qwen3 model: kernels, time and memory.

    python fork/experimental/bench/optimizer_step.py [--model qwen3-8b] [--kernels both] [--device cuda]
        [--shrink 1] [--steps 10] [--json PATH]
    python fork/experimental/bench/optimizer_step.py --check
    python fork/experimental/bench/optimizer_step.py --compile-sm120

Each distinct parameter shape of the model (Qwen3 dense: embedding, attention
and MLP matrices, norms; the LM head when untied) is built once with random
BF16 values and gradients and stepped with ``stochastic_rounding: true`` and
the ``rms`` scale rule; the per-step numbers are multiplied by how often the
shape occurs in the model. One parameter is resident at a time, so an 8B shape
set fits on one 32 GB card. The first step draws the projections and is not
measured; the measured steps are steps 2 .. 1 + ``--steps`` (no refresh).

Per kernel mode the report gives, per optimizer step of the whole model:

- ``kernels``: CUDA kernels and memory operations (torch.profiler, CUDA only);
- ``aten_ops``: PyTorch operations dispatched (every device), with
  ``aten_compute_ops`` leaving out allocations and views;
- ``triton_launches``: launches of the fused kernels (``triton_optim.LAUNCHES``);
- ``seconds``: median wall time of one step (CUDA events on CUDA; on CPU
  ``time.perf_counter``, which says nothing about a GPU);
- ``peak_extra_bytes``: the largest ``max_memory_allocated`` above the resident
  parameter, gradient and state (CUDA only), and ``allocated_bytes``: bytes the
  caching allocator handed out during one step (allocation traffic).

``--shrink N`` divides every model dimension except the layer count by N, for
CPU runs; on the CPU the fused kernels run in Triton's interpreter, so their
times there mean nothing. ``--steps 0`` only counts. ``--check`` runs the fused kernels compiled on CUDA
for two steps and compares the moments and scale factors with a float64 formula
and the weights with the counter-rounding oracle, on shapes that include
right- and left-side split-K sketches and rank 32 (``tests/test_fused_optimizer.py``
runs it when a GPU is present); it exits nonzero on a mismatch. ``--compile-sm120`` needs no GPU:
it compiles every kernel variant the Qwen3 shapes select (ranks 1, 8 and 32,
both scale rules, with and without decay) for sm_120 with Triton's compiler and,
when ``cuobjdump`` is found (``PATH`` or ``CUDA_HOME``), fails on register
spills (nonzero stack or local memory).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from _experimental_checkout import use_checkout_portion  # noqa: E402

use_checkout_portion(Path(__file__).resolve().parents[1] / "src")

from surogate.experimental.train import counter_rounding  # noqa: E402
from surogate.experimental.train.optim import RankScaledAdamW  # noqa: E402

MODELS = {
    # hidden, intermediate, layers, heads, kv heads, head dim, vocabulary, tied embedding/LM head
    "qwen3-0.6b": (1024, 3072, 28, 16, 8, 128, 151936, True),
    "qwen3-4b": (2560, 9728, 36, 32, 8, 128, 151936, True),
    "qwen3-8b": (4096, 12288, 36, 32, 8, 128, 151936, False),
}
_NO_WORK = {
    "aten.empty",
    "aten.empty_strided",
    "aten.view",
    "aten._unsafe_view",
    "aten.as_strided",
    "aten.detach",
    "aten.alias",
    "aten.t",
    "aten.transpose",
    "aten.slice",
    "aten.select",
    "aten.expand",
    "aten.unsqueeze",
    "aten.squeeze",
    "aten.reshape",
    "aten.lift_fresh",
}


def shapes(model: str, shrink: int) -> Counter:
    hidden, intermediate, layers, heads, kv_heads, head_dim, vocabulary, tied = MODELS[model]
    hidden, intermediate, head_dim = hidden // shrink, intermediate // shrink, max(1, head_dim // shrink)
    vocabulary = vocabulary // shrink
    counts: Counter = Counter()
    per_layer = [
        (heads * head_dim, hidden),
        (kv_heads * head_dim, hidden),
        (kv_heads * head_dim, hidden),
        (hidden, heads * head_dim),
        (intermediate, hidden),
        (intermediate, hidden),
        (hidden, intermediate),
        (hidden,),
        (hidden,),
        (head_dim,),
        (head_dim,),
    ]
    for shape in per_layer:
        counts[shape] += layers
    counts[(vocabulary, hidden)] += 1 if tied else 2
    counts[(hidden,)] += 1
    return counts


class CountOps(TorchDispatchMode):
    paused = False

    def __init__(self):
        super().__init__()
        self.ops: Counter = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if not CountOps.paused:
            self.ops[str(func.overloadpacket)] += 1
        return func(*args, **(kwargs or {}))


class _Uncounted:
    """A Triton kernel whose launches CountOps does not see (the interpreter copies tensors with PyTorch)."""

    def __init__(self, kernel):
        self.kernel = kernel

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def run(*args, **kwargs):
            CountOps.paused = True
            try:
                return launch(*args, **kwargs)
            finally:
                CountOps.paused = False

        return run


def _hide_interpreter_ops():
    from surogate.experimental.train import triton_optim

    for name in (
        "_adamw_sr_kernel",
        "_scaled_sr_kernel",
        "_sketch_right_kernel",
        "_sketch_left_kernel",
        "_rank_adam_factor_kernel",
    ):
        setattr(triton_optim, name, _Uncounted(getattr(triton_optim, name)))


def one_shape(shape, kernels, device, steps):
    from surogate.experimental.train import triton_optim

    generator = torch.Generator(device=device).manual_seed(0)
    param = torch.nn.Parameter(torch.randn(shape, device=device, generator=generator, dtype=torch.bfloat16))
    gradient = torch.randn(shape, device=device, generator=generator, dtype=torch.bfloat16)
    optimizer = RankScaledAdamW([param], lr=1e-5, stochastic_rounding=True, kernels=kernels)
    param.grad = gradient
    optimizer.step()  # draws the projection
    cuda = device.type == "cuda"
    seconds = []
    for _ in range(steps):
        param.grad = gradient
        if cuda:
            torch.cuda.synchronize(device)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            optimizer.step()
            end.record()
            torch.cuda.synchronize(device)
            seconds.append(start.elapsed_time(end) / 1000)
        else:
            began = time.perf_counter()
            optimizer.step()
            seconds.append(time.perf_counter() - began)
    report = {"seconds": statistics.median(seconds)} if seconds else {}
    if triton_optim.available():
        triton_optim.LAUNCHES.clear()
    param.grad = gradient
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        resident = torch.cuda.memory_allocated(device)
        allocated = torch.cuda.memory_stats(device)["allocated_bytes.all.allocated"]
    with CountOps() as counted:
        if cuda:
            from torch.profiler import ProfilerActivity, profile

            with profile(activities=[ProfilerActivity.CUDA]) as profiler:
                optimizer.step()
                torch.cuda.synchronize(device)
            report["kernels"] = sum(
                1 for event in profiler.events() if event.device_type == torch.autograd.DeviceType.CUDA
            )
        else:
            optimizer.step()
    report["aten_ops"] = sum(counted.ops.values())
    compute = {
        name: count for name, count in counted.ops.items() if name not in _NO_WORK and not name.startswith("profiler.")
    }
    report["aten_compute_ops"] = sum(compute.values())
    report["aten_compute_breakdown"] = dict(compute)
    report["triton_launches"] = sum(triton_optim.LAUNCHES.values()) if triton_optim.available() else 0
    if cuda:
        report["peak_extra_bytes"] = torch.cuda.max_memory_allocated(device) - resident
        report["allocated_bytes"] = torch.cuda.memory_stats(device)["allocated_bytes.all.allocated"] - allocated
    return report


def bench(args):
    device = torch.device(args.device)
    if device.type == "cpu" and args.kernels != "reference":
        import _triton_interpreter  # noqa: F401  (CPU tensors run the kernels in Triton's interpreter)

        _hide_interpreter_ops()
    counts = shapes(args.model, args.shrink)
    modes = ("reference", "triton") if args.kernels == "both" else (args.kernels,)
    summary = {
        "model": args.model,
        "shrink": args.shrink,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "parameters": sum(count * math.prod(shape) for shape, count in counts.items()),
        "tensors": sum(counts.values()),
        "modes": {},
    }
    for mode in modes:
        totals: Counter = Counter()
        rows = []
        peak = 0
        for shape, count in sorted(counts.items(), key=lambda item: -math.prod(item[0])):
            report = one_shape(shape, mode, device, args.steps)
            rows.append({"shape": list(shape), "count": count, **report})
            peak = max(peak, report.get("peak_extra_bytes", 0))
            for key in ("seconds", "kernels", "aten_ops", "aten_compute_ops", "triton_launches", "allocated_bytes"):
                if key in report:
                    totals[key] += report[key] * count
            if device.type == "cuda":
                torch.cuda.empty_cache()
        summary["modes"][mode] = {**dict(totals), "peak_extra_bytes": peak, "per_shape": rows}
        print(
            json.dumps(
                {"mode": mode, **{key: value for key, value in summary["modes"][mode].items() if key != "per_shape"}}
            ),
            flush=True,
        )
    if len(modes) == 2:
        reference, fused = summary["modes"]["reference"], summary["modes"]["triton"]
        summary["step_time_ratio"] = reference["seconds"] / fused["seconds"]
        print(json.dumps({"reference_seconds_over_triton_seconds": summary["step_time_ratio"]}), flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


# Shape, scale rule, rank, whether the sketch must be split (split-K). (1024, 4096) is the Qwen3
# k/v projection: right side, split-K; (4096, 1024) its left-side transpose; rank 32 is the largest
# rank the kernels take.
CHECK_CASES = (
    ((1031,), "rms", 1, False),
    ((40, 9), "rms", 1, False),
    ((9, 40), "constant", 1, False),
    ((3, 24, 70), "rms", 1, False),
    ((4096, 512), "rms", 1, True),
    ((1024, 4096), "rms", 1, True),
    ((1024, 4096), "constant", 8, True),
    ((4096, 1024), "rms", 1, True),
    ((512, 2048), "rms", 32, True),
)
CHECK_STEPS = 2


def _float64_moments_and_factor(gradient, basis, first, second, side, group, moment_step):
    """Float64 formula of the projected moments and per-matrix factor (as tests/test_fused_optimizer.py).

    Also returns the absolute error bound of an FP32 sketch sum: n * 2**-24 * sum |g p|.
    """
    g = gradient.double()
    p = basis.double()
    sketch = g @ p if side == "right" else p.transpose(-2, -1) @ g
    magnitude = g.abs() @ p.abs() if side == "right" else p.abs().transpose(-2, -1) @ g.abs()
    bound = gradient.shape[-1 if side == "right" else -2] * 2.0**-24 * magnitude
    beta1, beta2 = group["betas"]
    m = first.double() * beta1 + (1 - beta1) * sketch
    v = second.double() * beta2 + (1 - beta2) * sketch**2
    update = (m / (1 - beta1**moment_step)) / ((v / (1 - beta2**moment_step)).sqrt() + group["eps"])
    dims = (-2, -1)
    factor = update.square().sum(dims).sqrt() / (sketch.square().sum(dims).sqrt() + group["eps"]) * group["scale"]
    if group["scale_rule"] == "rms":
        nonzeros = (g != 0).sum(dims).double()
        absolute, squares = g.abs().sum(dims), g.square().sum(dims)
        ratio = torch.where(squares > 0, math.pi / 2 * absolute**2 / squares.clamp_min(1e-300), 0.0)
        support = torch.where(squares > 0, torch.minimum(ratio, nonzeros), nonzeros)
        factor = factor * (support / (update != 0).sum(dims).clamp_min(1).double()).sqrt()
    tolerances = {
        "exp_avg": (1 - beta1) * bound + 1e-7,
        "exp_avg_sq": (1 - beta2) * (2 * sketch.abs() + bound) * bound + 1e-9,
    }
    return {"exp_avg": m, "exp_avg_sq": v}, factor.reshape(-1), tolerances


def _excess(actual, expected, rtol, atol):
    """Largest amount by which |actual - expected| exceeds rtol * |expected| + atol (<= 0 passes)."""
    actual = actual.double().cpu()
    return ((actual - expected).abs() - (rtol * expected.abs() + atol)).max().item()


def _larger(current, value):
    """The larger excess; NaN (a NaN moment or factor) wins and fails the row."""
    if current is None or math.isnan(value):
        return value
    return current if math.isnan(current) else max(current, value)


def check(device, cases=CHECK_CASES, steps=CHECK_STEPS):
    """Compiled kernels against independent formulas; same comparisons as tests/test_fused_optimizer.py.

    Per shape and step: the FP32 moments and the per-matrix factor against a float64 formula
    (moments rtol 1e-5 plus the FP32 sketch-sum bound, factor rtol 1e-4), and the BF16 weights
    against the counter-rounding oracle given the kernel's factor (at most one BF16 step, from FMA
    contraction, in under 0.1 % of the elements). A case marked split-K also fails when the sketch
    is not split, so the right- and left-side split-K paths stay covered.
    """
    from surogate.experimental.train import triton_optim

    failures = []
    for shape, rule, rank, split_k in cases:
        generator = torch.Generator().manual_seed(1)
        start = torch.randn(shape, generator=generator).to(torch.bfloat16)
        param = torch.nn.Parameter(start.to(device))
        optimizer = RankScaledAdamW(
            [param],
            lr=1e-2,
            weight_decay=0.1,
            stochastic_rounding=True,
            kernels="triton",
            scale_rule=rule,
            rank=rank,
            scale=0.7,
        )
        group = optimizer.param_groups[0]
        decay = 1 - group["lr"] * group["weight_decay"]
        captured = []
        original = triton_optim.projected_sr_step

        def capture(*arguments, captured=captured, original=original):
            captured.append(original(*arguments))
            return captured[-1]

        row = {"shape": list(shape), "rule": rule, "rank": rank}
        # factor_excess stays null for unprojected parameters.
        worst = {"max_bf16_steps": 0, "fraction_differing": 0.0, "moment_excess": None, "factor_excess": None}
        ok = True
        triton_optim.projected_sr_step = capture
        try:
            for _ in range(steps):
                gradient = torch.randn(shape, generator=generator).to(torch.bfloat16)
                state = optimizer.state.get(param)
                before = (
                    {name: state[name].detach().cpu().clone() for name in ("exp_avg", "exp_avg_sq")} if state else None
                )
                start = param.detach().cpu().clone()
                param.grad = gradient.to(device)
                optimizer.step()
                state = optimizer.state[param]
                if before is None:
                    before = {name: torch.zeros_like(state[name], device="cpu") for name in ("exp_avg", "exp_avg_sq")}
                if "projector" in state:
                    side = state["projection_side"]
                    matrices = math.prod(shape[:-2])
                    splits = triton_optim._sketch_geometry(side, shape[-2], shape[-1], matrices, rank)["splits"]
                    row.update(side=side, splits=splits)
                    if split_k and splits < 2:
                        ok = False
                    moments, factor, tolerances = _float64_moments_and_factor(
                        gradient,
                        state["projector"].cpu(),
                        before["exp_avg"],
                        before["exp_avg_sq"],
                        side,
                        group,
                        state["moment_step"],
                    )
                    kernel_factor = captured[-1].cpu()
                    worst["factor_excess"] = _larger(worst["factor_excess"], _excess(kernel_factor, factor, 1e-4, 0.0))
                    for name in moments:
                        excess = _excess(state[name], moments[name], 1e-5, tolerances[name])
                        worst["moment_excess"] = _larger(worst["moment_excess"], excess)
                    value = start.float().reshape(matrices, -1) * decay - group["lr"] * (
                        gradient.float().reshape(matrices, -1) * kernel_factor[:, None]
                    )
                else:
                    beta1, beta2 = group["betas"]
                    g = gradient.double().reshape(-1)
                    m = before["exp_avg"].double().reshape(-1) * beta1 + (1 - beta1) * g
                    v = before["exp_avg_sq"].double().reshape(-1) * beta2 + (1 - beta2) * g * g
                    for name, expected in (("exp_avg", m), ("exp_avg_sq", v)):
                        excess = _excess(state[name].reshape(-1), expected, 1e-5, 1e-9)
                        worst["moment_excess"] = _larger(worst["moment_excess"], excess)
                    # The weights are checked from the kernel's own moments, as the fused kernel computes them.
                    first, second = state["exp_avg"].cpu().reshape(-1), state["exp_avg_sq"].cpu().reshape(-1)
                    moment_step = state["moment_step"]
                    direction = (first / (1 - beta1**moment_step)) / (
                        (second / (1 - beta2**moment_step)).sqrt() + group["eps"]
                    )
                    value = start.float().reshape(-1) * decay - group["lr"] * direction
                expected = counter_rounding.stochastic_round_bfloat16(
                    value.reshape(-1), state["seed"], state["step"]
                ).view(shape)
                got = param.detach().cpu()
                # Compiled kernels may contract a multiply-add into one FMA, so the FP32 value before
                # rounding can differ in its last bit; the rounded weight then differs by at most one BF16 step.
                distance = (got.view(torch.int16).int() - expected.view(torch.int16).int()).abs()
                worst["max_bf16_steps"] = max(worst["max_bf16_steps"], distance.max().item())
                worst["fraction_differing"] = max(worst["fraction_differing"], (distance > 0).float().mean().item())
        finally:
            triton_optim.projected_sr_step = original
        ok = (
            ok
            and worst["max_bf16_steps"] <= 1
            and worst["fraction_differing"] < 1e-3
            and worst["moment_excess"] <= 0
            and (worst["factor_excess"] is None or worst["factor_excess"] <= 0)
        )
        row.update(worst, ok=ok)
        print(json.dumps(row))
        if not ok:
            failures.append(shape)
    return 1 if failures else 0


_ARGUMENT_TYPES = {
    "p_ptr": "*bf16",
    "g_ptr": "*bf16",
    "m_ptr": "*fp32",
    "v_ptr": "*fp32",
    "factor_ptr": "*fp32",
    "basis_ptr": "*fp32",
    "partial_ptr": "*fp32",
    "abs_ptr": "*fp32",
    "sq_ptr": "*fp32",
    "nnz_ptr": "*i32",
    "n": "i64",
    "matrix_elements": "i64",
    "seed": "i64",
    "step": "i64",
}


def compile_sm120() -> int:
    import os
    import shutil
    import subprocess
    import tempfile

    import triton
    from surogate.experimental.train import triton_optim
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    if os.environ.get("TRITON_INTERPRET") == "1":
        print("--compile-sm120 compiles real kernels; unset TRITON_INTERPRET", file=sys.stderr)
        return 2
    cuobjdump = shutil.which("cuobjdump") or (
        os.path.join(os.environ["CUDA_HOME"], "bin", "cuobjdump") if os.environ.get("CUDA_HOME") else None
    )
    if cuobjdump and not os.path.exists(cuobjdump):
        cuobjdump = None
    target = GPUTarget("cuda", 120, 32)
    variants = []
    for decay in (True, False):
        variants.append((triton_optim._adamw_sr_kernel, {"APPLY_DECAY": decay, "ROWS": triton_optim._ROWS}, 4))
        variants.append((triton_optim._scaled_sr_kernel, {"APPLY_DECAY": decay, "ROWS": triton_optim._ROWS}, 4))
    for rms in (True, False):
        constants = {"BLOCK": triton_optim._FACTOR_BLOCK, "STAT_BLOCK": triton_optim._STAT_BLOCK, "RMS": rms}
        variants.append((triton_optim._rank_adam_factor_kernel, constants, 4))
    seen = set()
    for model in MODELS:
        for shape in shapes(model, 1):
            if len(shape) < 2:
                continue
            for rank in (1, 8, 32):
                side, _, _ = RankScaledAdamW._projection_shape(torch.empty(shape, device="meta"), rank)
                geometry = triton_optim._sketch_geometry(side, *shape, 1, rank)
                kernel = triton_optim._sketch_right_kernel if side == "right" else triton_optim._sketch_left_kernel
                for stats in (True, False):
                    key = (side, geometry["BM"], geometry["BN"], geometry["RP"], stats, geometry["warps"])
                    if key not in seen:
                        seen.add(key)
                        constants = {"BM": geometry["BM"], "BN": geometry["BN"], "RP": geometry["RP"], "STATS": stats}
                        variants.append((kernel, constants, geometry["warps"]))
    failures = 0
    with tempfile.TemporaryDirectory() as directory:
        for index, (kernel, constants, warps) in enumerate(variants):
            signature = {}
            for name in kernel.arg_names:
                if name in constants:
                    signature[name] = "constexpr"
                elif name in _ARGUMENT_TYPES:
                    signature[name] = _ARGUMENT_TYPES[name]
                elif name in (
                    "rows",
                    "columns",
                    "rank",
                    "columns_per_split",
                    "rows_per_split",
                    "length",
                    "splits",
                    "stat_slots",
                ):
                    signature[name] = "i32"
                else:
                    signature[name] = "fp32"
            row = {"kernel": kernel.fn.__name__, **constants, "num_warps": warps}
            try:
                compiled = triton.compile(
                    ASTSource(fn=kernel, signature=signature, constexprs=constants),
                    target=target,
                    options={"num_warps": warps},
                )
            except Exception as error:  # report every variant, then fail
                row["error"] = f"{type(error).__name__}: {error}"
                failures += 1
                print(json.dumps(row), flush=True)
                continue
            if cuobjdump:
                path = os.path.join(directory, f"{index}.cubin")
                with open(path, "wb") as handle:
                    handle.write(compiled.asm["cubin"])
                usage = subprocess.run(
                    [cuobjdump, "--dump-resource-usage", path], capture_output=True, text=True
                ).stdout
                for field in ("REG", "STACK", "LOCAL"):
                    marker = usage.find(field + ":")
                    if marker >= 0:
                        row[field.lower()] = int(usage[marker + len(field) + 1 :].split()[0])
                if row.get("stack", 0) or row.get("local", 0):
                    row["error"] = "register spills"
                    failures += 1
            print(json.dumps(row), flush=True)
    print(json.dumps({"variants": len(variants), "failures": failures, "spill_check": bool(cuobjdump)}))
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(MODELS), default="qwen3-8b")
    parser.add_argument("--kernels", choices=("reference", "triton", "both"), default="both")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--shrink", type=int, default=1)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--json", default=None, help="also write the full report, with per-shape rows, here")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--compile-sm120", action="store_true")
    args = parser.parse_args()
    if args.compile_sm120:
        return compile_sm120()
    if args.check:
        if not torch.cuda.is_available():
            print("--check needs a CUDA device", file=sys.stderr)
            return 2
        return check(torch.device("cuda"))
    bench(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
