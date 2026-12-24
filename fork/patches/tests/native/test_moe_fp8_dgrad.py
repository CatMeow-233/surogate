"""Ledger topic T151: the input gradient of frozen routed experts on T112's FP8 grouped kernel
(SUROGATE_FORK_MOE_FP8_DGRAD=1), and the BF16 expert copy released under the frozen base storage (=release).

What runs here (no GPU):

1. fork/native/tests/host/moe_fp8_dgrad_check.cpp with the host compiler: switch values, the per-call and per-weight
   rules, the dgrad shapes and W^T addressing, the resident bytes of LFM2-8B-A1B, the release in the trainer's order
   of calls through frozen_base_policy.h's compile_action, and the bound's arithmetic. A second probe reads every
   value of the switch the way the native side does; the Python start-up check must refuse exactly the same values.
2. A float64 oracle of the numerics, in the real order of the GPU path: dH (BF16) quantized to E4M3 with one
   per-tensor scale (amax / 448, upstream's quantize_with_abs_max), each expert's W quantized with its own scale (the
   forward image), the W^T image as the byte transpose of those codes, products accumulated per expert over uneven
   routing with an empty expert, the epilogue (s_w[e] * s_dh) * acc rounded once to BF16. Compared with the float64
   truth on the same BF16 inputs: every element inside moe_fp8_dgrad.h's bound, the relative error, the BF16 path's
   error for scale, a heavy-tailed dH, a layout error caught by the bound, and the error carried into the gate_up
   LoRA gradient through the SwiGLU backward. The E4M3 rounding of the oracle is checked against cuda_fp8.h's host
   conversion when the CUDA headers are found.
3. With nvcc and CUTLASS: fork/native/tests/host/moe_fp8_dgrad_layout_check.cu, the kernel's own strides with the
   swapped shapes against the backward buffers and the W^T image, and a product through those layouts.
4. Source pins: the dispatch's device sequence (run_dgrad, the W^T image's copies), the GPU case
   fork/native/tests/test-fork-moe-fp8-dgrad.cpp (integration-tests '[t151]': that sequence through the real functions
   against upstream's BF16 dgrad on LFM2 shapes; it runs on the card, not here), the two backward hooks, the member
   declaration, the CMake unit, T112's guard for a released weight, the frozen base storage's expert branch and its
   "cannot act" line without the storage, the switch table, the ledger, the documentation and the card.

The GPU behaviour (speed, memory, loss) is unverified here: fork/card/experiments.toml T151-* asks the RTX 5090.
"""

import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pytest

from surogate._fork import switch_values as sv

REPO = Path(__file__).resolve().parents[4]
NATIVE = REPO / "fork/native"
INCLUDE = NATIVE / "include"
HOST_CHECK = NATIVE / "tests/host/moe_fp8_dgrad_check.cpp"
LAYOUT_CHECK = NATIVE / "tests/host/moe_fp8_dgrad_layout_check.cu"

HOST_CHECK_NAMES = [
    "switch_values",
    "call_rules",
    "dgrad_shape_and_transposed_offset",
    "resident_bytes_lfm2_8b_a1b",
    "release_rules",
    "release_in_the_trainer_order",
    "error_bound_arithmetic",
]
LAYOUT_CHECK_NAMES = [
    "dgrad_strides_match_the_backward_buffers",
    "dgrad_product_through_the_layouts",
    "dgrad_product_rejects_the_untransposed_image",
]


def collapse(text: str) -> str:
    return " ".join(text.split())


def read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def _cxx() -> str | None:
    return os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")


def _parse_outcomes(stdout: str) -> tuple[dict[str, str], list[str]]:
    failures = [line for line in stdout.splitlines() if line.startswith("FAIL ")]
    outcomes: dict[str, str] = {}
    for line in stdout.splitlines():
        kind, _, name = line.partition(" ")
        if kind == "ok":
            outcomes[name] = ""
        elif kind == "FAILED":
            outcomes[name] = "; ".join(failures) or "failed"
    return outcomes, [line for line in stdout.splitlines() if line.startswith("info ")]


# ============================================================================================ host check
@pytest.fixture(scope="module")
def host_check(tmp_path_factory):
    cxx = _cxx()
    if cxx is None:
        pytest.skip("no C++ compiler for the T151 host check")
    binary = tmp_path_factory.mktemp("t151-host") / "moe_fp8_dgrad_check"
    build = subprocess.run([cxx, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", f"-I{INCLUDE}", str(HOST_CHECK),
                            "-o", str(binary)], capture_output=True, text=True, timeout=300)
    assert build.returncode == 0, build.stderr[-4000:]
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
    assert result.stdout.rstrip().endswith("ALL PASSED") == (result.returncode == 0), result.stdout[-4000:]
    return _parse_outcomes(result.stdout)


def test_the_host_check_runs_exactly_the_listed_checks(host_check):
    assert sorted(host_check[0]) == sorted(HOST_CHECK_NAMES)


@pytest.mark.parametrize("name", HOST_CHECK_NAMES)
def test_host_check(host_check, name):
    assert host_check[0].get(name) == "", host_check[0].get(name)


def test_the_documented_bytes_are_the_host_checks(host_check):
    info = " ".join(host_check[1])
    m = re.search(r"upstream=(\d+) t112=(\d+) keep=(\d+) release=(\d+)", info)
    assert m, info
    upstream, t112, keep, release = (int(x) for x in m.groups())
    assert round(upstream / 1e9, 2) == 15.50 and round(t112 / 1e9, 2) == 23.25 and round(keep / 1e9, 2) == 31.00
    assert round(release / 1e9, 2) == 15.50 and round((t112 - release) / 1e9, 2) == 7.75
    doc = read("fork/docs/performance.md")
    for text in ("15.50 GB", "23.25 GB", "31.00 GB", "7.75 GB"):
        assert text in doc, text


SWITCH_VALUES = ["", "0", "1", "release", "Release", "RELEASE", "true", "false", "on", "off", "2", " 1", "1 ", "01",
                 "keep", "fp8", "release ", "-1"]

SWITCH_PROBE = r"""
#include <cstdio>
#include <stdexcept>
#include "surogate_fork/moe_fp8_dgrad.h"
int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        try { std::printf("[%s] ok %d\n", argv[i], (int)surogate_fork::moe_fp8_dgrad::parse_mode(argv[i])); }
        catch (const std::invalid_argument& e) { std::printf("[%s] refused %s\n", argv[i], e.what()); }
    }
    return 0;
}
"""


def test_python_refuses_exactly_what_the_native_side_refuses(tmp_path):
    cxx = _cxx()
    if cxx is None:
        pytest.skip("no C++ compiler")
    (tmp_path / "probe.cpp").write_text(SWITCH_PROBE, encoding="utf-8")
    build = subprocess.run([cxx, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", f"-I{INCLUDE}",
                            str(tmp_path / "probe.cpp"), "-o", str(tmp_path / "probe")],
                           capture_output=True, text=True, timeout=120)
    assert build.returncode == 0, build.stderr[-3000:]
    out = subprocess.run([str(tmp_path / "probe"), *SWITCH_VALUES], capture_output=True, text=True, timeout=30,
                         check=True).stdout
    var = "SUROGATE_FORK_MOE_FP8_DGRAD"
    got = dict(line[1:].split("] ", 1) for line in out.splitlines())
    for value in SWITCH_VALUES:
        python = sv.refusal(var, value)
        if got[value].startswith("ok"):
            assert python is None, (value, python)
        else:
            assert python is not None and got[value] == f"refused {python}", (value, got[value], python)
    assert got["release"] == "ok 2" and got["1"] == "ok 1" and got[""] == "ok 0"


# ============================================================================================ the oracle
def bf16(x) -> np.ndarray:
    """Round float32 to BF16 (round to nearest even), returned as float32."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    b = x.view(np.uint32).astype(np.uint64)
    r = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16
    return r.astype(np.uint32).view(np.float32)


def e4m3(x) -> np.ndarray:
    """__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3) as float64 values: round to nearest even, saturate at
    448 (finite inputs)."""
    x = np.asarray(x, dtype=np.float64)
    a, s = np.abs(x), np.sign(x)
    q = np.empty_like(a)
    sub = a < 2.0**-6
    q[sub] = np.rint(a[sub] / 2.0**-9) * 2.0**-9
    _, e = np.frexp(a[~sub])
    step = np.ldexp(1.0, e - 4)
    q[~sub] = np.rint(a[~sub] / step) * step
    return s * np.minimum(q, 448.0)


def quantize(x: np.ndarray) -> tuple[np.ndarray, np.float32]:
    """quantize_with_abs_max on a BF16 tensor: scale = 448 / amax in fp32, codes of scale * x, stored scale 1 / scale."""
    amax = np.float32(np.max(np.abs(x)))
    scale = np.float32(448.0) / np.maximum(amax, np.float32(1e-10))
    return e4m3((x.astype(np.float32) * scale).astype(np.float32)), np.float32(1.0) / scale


E4M3_REL = 2.0**-4 + 2.0**-21  # moe_fp8_dgrad.h kE4m3Rel
E4M3_SUB = 2.0**-10
ACC_REL = 2.0**-21
BF16_REL = 2.0**-8


def element_bound(x: np.ndarray, s: float) -> np.ndarray:
    a = np.abs(x)
    return np.where(a / s >= 2.0**-6, E4M3_REL * a, E4M3_SUB * s)


def routing(rng, experts: int, rows: int) -> np.ndarray:
    counts = rng.multinomial(rows, rng.dirichlet(np.ones(experts)))
    counts[experts // 2] += counts[1]
    counts[1] = 0  # an empty expert (a zero-row group)
    return np.concatenate([[0], np.cumsum(counts)])


def fp8_dgrad(dh: np.ndarray, w: np.ndarray, off: np.ndarray, image_of=lambda e: e) -> dict[str, np.ndarray]:
    """The GPU path's arithmetic, expert by expert, with the truth, the BF16 path and the bound beside it."""
    experts, n, k = w.shape
    rows = dh.shape[0]
    qh, sh = quantize(dh)
    images = [quantize(w[e]) for e in range(experts)]
    out = {name: np.zeros((rows, k)) for name in ("truth", "fp8", "bf16", "bound")}
    for e in range(experts):
        a, b = off[e], off[e + 1]
        if a == b:
            continue
        qw, sw = images[image_of(e)]
        qwt = np.ascontiguousarray(qw.T)  # build_transposed_image: the codes transposed, the scale copied
        h, we = dh[a:b].astype(np.float64), w[e].astype(np.float64)
        exact = h @ we
        out["truth"][a:b] = exact
        out["bf16"][a:b] = bf16(exact.astype(np.float32))
        acc = qh[a:b] @ qwt.T  # E4M3 products are exact; the float64 sum stands for the fp32 accumulator
        alpha = np.float32(np.float32(sw) * np.float32(sh))
        out["fp8"][a:b] = bf16((alpha * acc.astype(np.float32)).astype(np.float32))
        eh, ew = element_bound(h, float(sh)), element_bound(we, float(images[e][1]))
        operand = eh @ np.abs(we) + np.abs(h) @ ew + eh @ ew
        acc_b = (n + 1) * ACC_REL * ((np.abs(h) + eh) @ (np.abs(we) + ew))
        out["bound"][a:b] = operand + acc_b + BF16_REL * (np.abs(exact) + operand + acc_b)
    return out


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


SHAPES = {"gate_up": (3584, 2048), "down": (2048, 1792)}  # LFM2-8B-A1B: (N, K) of each expert weight


@pytest.fixture(scope="module", params=["gate_up", "down"])
def case(request):
    n, k = SHAPES[request.param]
    rng = np.random.default_rng(151 + len(request.param))
    experts, rows = 8, 384
    off = routing(rng, experts, rows)
    w = bf16(rng.standard_normal((experts, n, k)).astype(np.float32) * 0.02)
    return request.param, rng, off, w


@pytest.mark.parametrize("tail", ["gaussian", "heavy"])
def test_every_element_is_inside_the_bound(case, tail):
    name, rng, off, w = case
    rows, n = off[-1], w.shape[1]
    dh = rng.standard_normal((rows, n)).astype(np.float32) * 1e-3
    if tail == "heavy":
        # token rows spread over ~1e6 in norm, plus 1% spikes 30x inside rows
        dh *= np.exp(rng.normal(0.0, 2.5, size=(rows, 1))).astype(np.float32)
        dh *= np.where(rng.random((rows, n)) < 0.01, 30.0, 1.0).astype(np.float32)
    dh = bf16(dh)
    r = fp8_dgrad(dh, w, off)
    err = np.abs(r["fp8"] - r["truth"])
    worst = float((err / np.maximum(r["bound"], 1e-300)).max())
    assert int((err > r["bound"]).sum()) == 0, worst
    fp8_rel, bf16_rel = rel(r["fp8"], r["truth"]), rel(r["bf16"], r["truth"])
    # E4M3 with 3 mantissa bits: about 2^-4 / sqrt(3) per operand, two operands; BF16: one output rounding
    assert 0.02 < fp8_rel < 0.06, fp8_rel
    assert bf16_rel < 0.003, bf16_rel
    print(f"T151 oracle {name} {tail}: fp8 rel {fp8_rel:.4f}, bf16 rel {bf16_rel:.5f}, max err / bound {worst:.3f}")


def test_the_relative_error_catches_a_layout_error(case):
    """Expert e reading expert e+1's image (a wrong group pointer). The worst-case bound is a sum of absolute values:
    on random-sign data it is several times |y| (sqrt(N) x 2^-4 against the cancellation in y), so it does not catch
    this; the relative error does (about sqrt(2) against 0.04)."""
    name, rng, off, w = case
    rows, n = off[-1], w.shape[1]
    dh = bf16(rng.standard_normal((rows, n)).astype(np.float32) * 1e-3)
    good = fp8_dgrad(dh, w, off)
    wrong = fp8_dgrad(dh, w, off, image_of=lambda e: (e + 1) % w.shape[0])
    assert rel(good["fp8"], good["truth"]) < 0.06 and rel(wrong["fp8"], wrong["truth"]) > 0.5
    ratio = float(np.median(good["bound"][good["truth"] != 0] / np.abs(good["truth"][good["truth"] != 0])))
    assert ratio > 1.0, ratio  # what the docs say about the bound's looseness
    print(f"T151 oracle {name}: median bound / |y| = {ratio:.2f}")


def test_the_per_tensor_scale_holds_a_spread_of_about_1e4_in_row_norms():
    """What the per-tensor dH scale costs: the quantization error of each token row against the spread of row norms.
    Documented in performance.md (T151); a per-row or block scale is the follow-up."""
    rng = np.random.default_rng(1510)
    rows, n = 512, 3584
    seen = {}
    for sigma in (1.0, 1.5, 2.5):
        dh = bf16(rng.standard_normal((rows, n)).astype(np.float32) * 1e-3 *
                  np.exp(rng.normal(0.0, sigma, size=(rows, 1))).astype(np.float32))
        q, s = quantize(dh)
        norms = np.linalg.norm(dh, axis=1)
        row_err = np.linalg.norm(q * np.float64(s) - dh, axis=1) / norms
        seen[sigma] = (norms.max() / norms.min(), float(np.quantile(row_err, 0.99)), int((row_err > 0.5).sum()))
    assert seen[1.0][0] > 300 and seen[1.0][1] < 0.03 and seen[1.0][2] == 0
    assert seen[1.5][0] > 3000 and seen[1.5][1] < 0.03 and seen[1.5][2] == 0
    assert seen[2.5][0] > 1e5 and seen[2.5][2] > 0  # beyond ~1e5 small rows fall into the subnormals or to zero


def test_the_error_carried_into_the_gate_up_lora_gradient():
    """The down dgrad's error through the SwiGLU backward into the gate_up LoRA B gradient (one layer, real order):
    linear in d_A, so it stays at the dgrad's relative size."""
    rng = np.random.default_rng(1511)
    experts, rows, hidden, width, rank = 4, 256, 2048, 1792, 16
    off = routing(rng, experts, rows)
    w_down = bf16(rng.standard_normal((experts, hidden, width)).astype(np.float32) * 0.02)
    dy = bf16(rng.standard_normal((rows, hidden)).astype(np.float32) * 1e-3)
    r = fp8_dgrad(dy, w_down, off)
    up = rng.standard_normal((rows, width))
    gate = rng.standard_normal((rows, width))
    sig = 1.0 / (1.0 + np.exp(-gate))
    silu, dsilu = gate * sig, sig * (1.0 + gate * (1.0 - sig))

    def lora_b_grad(d_a: np.ndarray) -> np.ndarray:
        d_gu = np.concatenate([d_a * silu, d_a * up * dsilu], axis=1)  # runtime order [up | gate]
        h = rng_h  # x A^T, rows x rank
        return np.stack([h[off[e]:off[e + 1]].T @ d_gu[off[e]:off[e + 1]] for e in range(experts)])

    rng_h = np.random.default_rng(7).standard_normal((rows, rank))
    truth = lora_b_grad(r["truth"])
    fp8 = lora_b_grad(r["fp8"])
    bf = lora_b_grad(r["bf16"])
    assert rel(fp8, truth) < 0.06 and rel(bf, truth) < 0.003, (rel(fp8, truth), rel(bf, truth))


CVT_PROBE = r"""
#include <cstdio>
#include <cstdlib>
#include <cuda_fp8.h>
int main() {
    float x;
    while (std::scanf("%a", &x) == 1) {
        __nv_fp8_e4m3 q;
        q.__x = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
        std::printf("%a\n", (double)static_cast<float>(q));
    }
    return 0;
}
"""


def _cuda_include() -> Path | None:
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if root and (Path(root) / "include/cuda_fp8.h").exists():
            return Path(root) / "include"
    nvcc = shutil.which("nvcc")
    if nvcc and (Path(nvcc).resolve().parent.parent / "include/cuda_fp8.h").exists():
        return Path(nvcc).resolve().parent.parent / "include"
    return None


def test_the_oracle_rounds_like_cuda_fp8(tmp_path):
    cxx, inc = _cxx(), _cuda_include()
    if cxx is None or inc is None:
        pytest.skip(f"needs a C++ compiler and cuda_fp8.h (found {cxx}, {inc})")
    extra = ["-isystem", str(inc)] + (["-isystem", str(inc / "cccl")] if (inc / "cccl").exists() else [])
    (tmp_path / "cvt.cpp").write_text(CVT_PROBE, encoding="utf-8")
    build = subprocess.run([cxx, "-std=c++17", "-O1", *extra, str(tmp_path / "cvt.cpp"), "-o", str(tmp_path / "cvt")],
                           capture_output=True, text=True, timeout=120)
    assert build.returncode == 0, build.stderr[-3000:]
    rng = np.random.default_rng(3)
    xs = np.concatenate([
        rng.standard_normal(20000) * 100.0,
        rng.uniform(-0.03, 0.03, 20000),            # around the subnormal range
        np.arange(-480, 481, 0.5),                  # near the top, saturation
        np.ldexp(1.0, np.arange(-12, 10)) * 1.0625, # halfway points between codes (ties to even)
        np.ldexp(1.0, np.arange(-12, 10)) * 1.1875,
        [0.0, 2.0**-10, 3 * 2.0**-10, 2.0**-9 * 7.5, 464.0, 465.0, -464.0],
    ]).astype(np.float32)
    feed = "\n".join(float(x).hex() for x in xs) + "\n"
    out = subprocess.run([str(tmp_path / "cvt")], input=feed, capture_output=True, text=True, timeout=120, check=True)
    cuda = np.array([float.fromhex(line) for line in out.stdout.split()])
    ours = e4m3(xs)
    assert cuda.shape == ours.shape
    assert np.array_equal(np.abs(cuda), np.abs(ours)) and np.array_equal(np.signbit(cuda[cuda != 0]),
                                                                          np.signbit(ours[cuda != 0]))


# ============================================================================================ nvcc layout
def _nvcc() -> Path | None:
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")):
        if root and (Path(root) / "bin/nvcc").exists():
            return Path(root) / "bin/nvcc"
    found = shutil.which("nvcc")
    return Path(found) if found else None


def _cutlass_root() -> Path | None:
    env = os.environ.get("CUTLASS_DIR")
    candidates = [Path(env)] if env else []
    candidates += sorted(REPO.glob("csrc/build*/_deps/cutlass-src"))
    for c in candidates:
        if (c / "include/cute/arch/mma_sm120.hpp").exists():
            return c
    return None


@pytest.fixture(scope="module")
def layout_check(tmp_path_factory):
    nvcc, cutlass = _nvcc(), _cutlass_root()
    if nvcc is None or cutlass is None:
        pytest.skip(f"needs nvcc and CUTLASS (found nvcc={nvcc}, CUTLASS={cutlass})")
    binary = tmp_path_factory.mktemp("t151-layout") / "moe_fp8_dgrad_layout_check"
    # the flags of test_fp8_matrix_rate.py's layout check (a host-run test program, not a library unit)
    cmd = [str(nvcc), "-std=c++20", "-O3", "-DNDEBUG", "--expt-relaxed-constexpr", "--expt-extended-lambda",
           "-gencode=arch=compute_120a,code=sm_120a", "-I", str(INCLUDE), "-I", str(REPO / "csrc/src"),
           "-I", str(cutlass / "include"), "-I", str(cutlass / "tools/util/include"), str(LAYOUT_CHECK),
           "-o", str(binary)]
    build = subprocess.run(cmd, capture_output=True, text=True, timeout=1500)
    assert build.returncode == 0, build.stderr[-4000:]
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=300)
    assert result.stdout.rstrip().endswith("ALL PASSED") == (result.returncode == 0), result.stdout[-4000:]
    return _parse_outcomes(result.stdout)[0]


def test_the_layout_check_runs_exactly_the_listed_checks(layout_check):
    assert sorted(layout_check) == sorted(LAYOUT_CHECK_NAMES)


@pytest.mark.parametrize("name", LAYOUT_CHECK_NAMES)
def test_layout_check(layout_check, name):
    assert layout_check.get(name) == "", layout_check.get(name)


# ============================================================================================ source pins
HOOKS = {
    "csrc/src/runtime/ops/moe_grouped_gemm_down.cpp": (
        "zero_d_input(); } else if (fork_moe_fp8_dgrad(op, d_output, d_input, weights, expert_offsets_ptr, "
        "num_experts, hidden_size, intermediate_size, weight_is_compact, llep_weight_ptrs != nullptr)) { "
        "// fork ledger T151: d_input computed on FP8 (opt-in) } else if (d_output.DType == ETensorDType::BF16) { "
        "moe_grouped_gemm_down_backward("),
    "csrc/src/runtime/ops/moe_grouped_gemm_gate_up.cpp": (
        "zero_d_input(); } else if (fork_moe_fp8_dgrad(op, d_gate_up, *d_input_ptr, weights, "
        "expert_offsets_ptr->get<int>(), num_experts, 2 * intermediate_size, hidden_size, weight_is_compact, "
        "llep_weight_ptrs != nullptr)) { // fork ledger T151: d_input computed on FP8 (opt-in) } else if "
        "(d_gate_up.DType == ETensorDType::BF16) { moe_grouped_gemm_gate_up_backward("),
}


@pytest.mark.parametrize("path", sorted(HOOKS))
def test_the_backward_asks_the_fork_dgrad_before_the_bf16_one(path):
    text = collapse(read(path))
    assert HOOKS[path] in text
    # after the QLoRA refresh and the weight gradient, so a refreshed weight never reaches the FP8 path
    assert text.index("refresh_moe_experts_if_needed(") < text.index("fork_moe_fp8_dgrad(")
    assert text.index("backward_moe_base_weights(op,") < text.index("fork_moe_fp8_dgrad(")


def test_the_member_and_the_unit_are_wired():
    header = collapse(read("csrc/src/runtime/executor/compiled_ops.h"))
    assert ("// fork ledger T151: frozen expert input gradients on FP8 (fork/native/src/moe_fp8_dgrad_dispatch.cpp) "
            "bool fork_moe_fp8_dgrad(const CompiledOp& op, const Tensor& d_output, Tensor& d_input, const Tensor& "
            "weights, const int* expert_offsets, int num_experts, int n, int k, bool compact, bool llep);") in header
    cmake = read("fork/native/cmake/fork_native.cmake")
    assert 'target_sources(${target} PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/src/moe_fp8_dgrad_dispatch.cpp")' in cmake


def test_the_dgrad_reuses_t112s_kernel_with_swapped_shapes():
    src = collapse(read("fork/native/src/moe_fp8_dgrad_dispatch.cpp"))
    run = src[src.index("bool run_dgrad("):src.index("namespace { /// Each distinct key once per process")]
    assert "const DgradShape s = dgrad_shape(n, k);" in run
    assert "call.n = s.n; call.k = s.k;" in run
    assert "ops.w_e4m3 = wt_codes; ops.w_scales = wt_scales;" in run
    assert "ops.inp_e4m3 = dh_codes; ops.inp_scale = dh_scale;" in run
    assert "ops.out_bf16 = d_input; ops.expert_offsets = expert_offsets;" in run
    assert "return surogate_fork::moe_fp8::grouped_forward(call, ops, scratch, scratch_bytes, stream);" in run
    # dH quantized as T112 quantizes the forward rows
    assert ("abs_max(dh_amax, d_output, elems, dp, stream); quantize_with_abs_max(static_cast<__nv_fp8_e4m3*>("
            "dh_codes), dh_scale, d_output, dh_amax, elems, dp, stream);") in run
    # the off path returns before touching anything else
    body = src[src.index("bool CompiledExecutor::fork_moe_fp8_dgrad("):]
    assert body.index("if (md::mode() == md::Mode::Off && !released) return false;") < body.index("attach_moe_fp8_cache")
    # every fact of the call before the forward image's entry is attached (attaching allocates a missing entry), and
    # the image is the only thing eligibility adds after it
    attach = body.index("attach_moe_fp8_cache(fwd, name);")
    for early in ("if (const char* why = md::call_rules(c)) return decline(why);",
                  'return decline("gradient buffers missing or not rows x N / rows x K");',
                  'if (scratch_bytes == 0) return decline("no sm_120a/sm_120f image'):
        assert early in body and body.index(early) < attach, early
    assert attach < body.index("c.forward_image = fwd.cached_moe_weights_e4m3 && fwd.cached_moe_weights_e4m3->Data; "
                               "if (const char* why = md::eligibility(c)) return decline(why);")
    assert body.count("md::eligibility(c)") == 1
    # the hook hands run_dgrad the W^T image (wt, not the forward image fwd) and dH's stats block
    assert ("md::run_dgrad(d_output.get<nv_bfloat16>(), static_cast<int>(rows), num_experts, n, k, expert_offsets, "
            "wt.cached_moe_weights_e4m3->Data, wt.cached_moe_weight_scales->get<float>(), q.Data, q.abs_max(), "
            "q.scale(), scratch.Data, scratch_bytes, d_input.get<nv_bfloat16>(), mRunState.DeviceProp, stream);") in body
    assert "q.Stats = stats.get<float>();" in body
    # the W^T image from the forward image, never from BF16: codes transposed per expert, amax and the dequantizing
    # scale copied (a scale taken from amax would be off by 448 per expert, which only the GPU test would see)
    build = src[src.index("void build_transposed_image("):src.index("bool run_dgrad(")]
    assert ("transpose(dst + static_cast<long>(e) * per_expert, src + static_cast<long>(e) * per_expert, n, k, "
            "stream);") in build
    assert ("CUDA_CHECK(cudaMemcpyAsync(amax_t, amax, sizeof(float) * experts, cudaMemcpyDeviceToDevice, "
            "stream));") in build
    assert ("CUDA_CHECK(cudaMemcpyAsync(scales_t, scales, sizeof(float) * experts, cudaMemcpyDeviceToDevice, "
            "stream));") in build
    assert build.count("cudaMemcpyAsync(") == 2
    # upstream's transpose(dst, src, rows, cols): dst is (cols, rows)
    assert "@param[out] dst Destination array of shape (cols, rows)." in read("csrc/src/kernels/transpose.cu")


GPU_TEST = "fork/native/tests/test-fork-moe-fp8-dgrad.cpp"


def test_the_gpu_test_runs_the_hooks_device_sequence_against_upstreams_bf16_dgrad():
    cmake = read("fork/native/cmake/fork_native.cmake")
    block = cmake[cmake.index("if(TARGET integration-tests)"):cmake.index("if(TARGET dsl-run-state-tests)")]
    assert '"${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-moe-fp8-dgrad.cpp"  # T151' in block
    t = collapse(read(GPU_TEST))
    seq = [
        "md::fill_forward_image(d_w, experts, n, k, codes, amax, scales, dp, stream);",
        "md::build_transposed_image(codes, amax, scales, experts, n, k, codes_t, amax_t, scales_t, stream);",
        "md::run_dgrad(d_dh, rows, experts, n, k, d_offsets, codes_t, scales_t, dh_codes, dh_stats, "
        "Tensor::aligned_scale(dh_stats), scratch, scratch_bytes, out_fp8, dp, stream);",
        "moe_grouped_gemm_gate_up_backward(out_bf16, d_dh, d_w, d_offsets, experts, hidden, intermediate, cublas,",
        "moe_grouped_gemm_down_backward(out_bf16, d_dh, d_w, d_offsets, experts, hidden, intermediate, cublas, stream,",
    ]
    pos = [t.index(x) for x in seq]
    assert pos == sorted(pos)
    # LFM2-8B-A1B's shapes, the executor's (n, k) per op, an empty expert, per-expert weight scales
    assert 'Shape{"gate_up", true, 2 * 1792, 2048}, Shape{"down", false, 2048, 1792}' in t
    assert "const int hidden = k, intermediate = n / 2;" in t and "const int hidden = n, intermediate = k;" in t
    assert "const std::vector<int> counts = {75, 0, 33, 61, 7, 90, 46, 72};" in t
    assert "const float s = 0.02f * static_cast<float>(1 + e);" in t
    # the expectation: the FP8 path ran (> 0.5 %) and stays within the FP8 error (< 8 %), per expert too
    assert "CHECK(err.total > 0.005);" in t and "CHECK(err.total < 0.08);" in t
    assert "CHECK(err.per_expert[e] < 0.08);" in t
    assert 'SKIP("no CUDA device with the sm_120 grouped FP8 kernel (T112)");' in t
    # the executor passes these shapes: gate_up n = 2 * intermediate, k = hidden; down n = hidden, k = intermediate
    gate_up = collapse(read("csrc/src/runtime/ops/moe_grouped_gemm_gate_up.cpp"))
    assert "num_experts, 2 * intermediate_size, hidden_size, weight_is_compact," in gate_up
    down = collapse(read("csrc/src/runtime/ops/moe_grouped_gemm_down.cpp"))
    assert "num_experts, hidden_size, intermediate_size, weight_is_compact, llep_weight_ptrs != nullptr)" in down


def test_the_start_up_line_does_not_claim_the_release():
    src = collapse(read("fork/native/src/moe_fp8_dgrad_dispatch.cpp"))
    assert "the frozen base storage releases the BF16 experts" not in src
    assert ('"; the frozen base storage may release the BF16 experts (its first-compile line says " "whether it '
            'did)"') in src


def test_release_without_the_frozen_base_storage_prints_cannot_act():
    src = collapse(read("fork/native/src/frozen_base_storage.cpp"))
    conv = src[src.index("void GraphExecutor::fork_frozen_base_convert(bool in_capture) {"):]
    bf16 = conv[conv.index("if (m == fb::Mode::Bf16) {"):]
    bf16 = bf16[:bf16.index("return; }") + len("return; }")]
    assert ("if (surogate_fork::moe_fp8_dgrad::mode() == surogate_fork::moe_fp8_dgrad::Mode::Release) {") in bf16
    assert "surogate_fork::moe_fp8_dgrad::ReleaseRun expert_run = fb::expert_release_run();" in bf16
    assert "const char* why = surogate_fork::moe_fp8_dgrad::release_refusal(expert_run);" in bf16
    assert '"[fork T151] release cannot act: %s; the BF16 experts stay' in bf16
    assert bf16.index("release cannot act") < bf16.index("mForkFrozenBaseDone = true; return; }")
    # expert_release_run sets frozen_base_on from the storage mode, so the refusal names the storage switch
    run = src[src.index("surogate_fork::moe_fp8_dgrad::ReleaseRun expert_release_run() {"):]
    assert "r.frozen_base_on = mode() != Mode::Bf16;" in run[:run.index("return r;")]
    header = collapse(read("fork/native/include/surogate_fork/moe_fp8_dgrad.h"))
    refusal = header[header.index("inline const char* release_refusal(const ReleaseRun& r) {"):]
    assert refusal.index('if (r.mode != Mode::Release)') < refusal.index("if (!r.frozen_base_on) {") < refusal.index(
        "if (r.expert_parallel)")
    assert ('return "release needs SUROGATE_FORK_FROZEN_BASE_STORAGE=quantized_resident or '
            'quantized_resident_lean";') in refusal


def test_the_forward_image_is_filled_as_t112_fills_it():
    t112 = collapse(read("fork/native/src/moe_fp8_bs_dispatch.cpp"))
    assert ("abs_max(amax + e, w, per_expert, rs.DeviceProp, ctx.stream); quantize_with_abs_max(codes + "
            "static_cast<long>(e) * per_expert, scales + e, w, amax + e, per_expert, rs.DeviceProp, ctx.stream);") in t112
    ours = collapse(read("fork/native/src/moe_fp8_dgrad_dispatch.cpp"))
    assert ("abs_max(amax + e, w, per_expert, dp, stream); quantize_with_abs_max(q + static_cast<long>(e) * "
            "per_expert, scales + e, w, amax + e, per_expert, dp, stream);") in ours


def test_t112_serves_a_released_weight_and_refuses_to_fall_back():
    t112 = collapse(read("fork/native/src/moe_fp8_bs_dispatch.cpp"))
    impl = t112[t112.index("static bool forward_impl("):t112.index("bool try_forward(")]
    assert "!ctx.weights ||" not in impl  # the image serves a weight without BF16 storage
    assert impl.index('trace("BF16 kept: no BF16 weight to fill the image from");') < impl.index("fill_image(ctx, rs);")
    wrapper = t112[t112.index("bool try_forward("):]
    assert "if (forward_impl(ctx)) { return true; }" in wrapper
    assert "if (ctx.weights == nullptr && ctx.num_experts > 0 && ctx.total_tokens > 0) { throw std::runtime_error(" in wrapper


def test_the_frozen_base_storage_has_the_expert_branch():
    src = collapse(read("fork/native/src/frozen_base_storage.cpp"))
    assert "const bool expert = !dense && surogate_fork::moe_fp8_dgrad::deferred_at_construction(" in src
    assert "if (!dense && !expert) return false;" in src
    fill = src[src.index("bool GraphExecutor::fork_frozen_base_fill("):]
    assert fill.index("if (bf16.Rank == 3) {") < fill.index("const fb::Recipe recipe = run_recipe(")
    branch = fill[:fill.index("const fb::Recipe recipe = run_recipe(")]
    assert branch.index("md::fill_forward_image(") < branch.index("md::build_transposed_image(") < branch.index(
        "CUDA_CHECK(cudaStreamSynchronize(mRunState.MainStream));") < branch.index("fwd.initialized = true;")
    assert "MoEFP8WeightCacheEntry& wt = entry(md::transposed_key(name), k, n);" in branch
    conv = src[src.index("void GraphExecutor::fork_frozen_base_convert(bool in_capture) {"):]
    assert "expert_run.expert_parallel = mOptions.EPSize > 1;" in conv
    assert "expert_run.rollout_parity = mOptions.rollout_parity();" in conv
    assert "surogate_fork::moe_fp8::grouped_scratch_bytes(mConfig.NumLocalExperts) > 0" in conv
    assert "et.ok = et.ok && md::consumer_ok(kind, k, fp8_grouped);" in conv
    assert "release cannot act: %s" in conv and "[fork T151] release: %zu stacked expert weights" in conv
    # export reads a released stacked weight back as import_weights writes it (per-expert merge, gate-first halves)
    rel = src[src.index("Tensor Reloader::reload_if_released("):]
    assert "mImpl->merger->apply_expert(name, expert_idx, expert, stream);" in rel
    assert "if (spec && spec->gate_first) dsl::swap_expert_gate_up_halves(out, stream);" in rel
    imp = collapse(read("csrc/src/runtime/dsl/dsl_model_weights.cpp"))
    assert imp.index("adapter_merger->apply(name, param, adapter_stream);") < imp.index(
        "if (spec->gate_first) { swap_expert_gate_up_halves(param, adapter_stream);")


def test_the_switch_is_in_the_start_up_table():
    assert sv.SWITCHES["SUROGATE_FORK_MOE_FP8_DGRAD"][1] == "0, 1 or release (unset or empty is 0)"
    with pytest.raises(ValueError, match="SUROGATE_FORK_MOE_FP8_DGRAD=on is not accepted"):
        sv.check_native_switches({"SUROGATE_FORK_MOE_FP8_DGRAD": "on"})
    sv.check_native_switches({"SUROGATE_FORK_MOE_FP8_DGRAD": "release"})


def test_ledger_docs_and_card():
    ledger = tomllib.loads(read("fork/patches/ledger.toml"))
    topic = next(t for t in ledger["topic"] if t["id"] == "T151")
    assert set(topic["files"]) == {
        "csrc/src/runtime/executor/compiled_ops.h",
        "csrc/src/runtime/ops/moe_grouped_gemm_down.cpp",
        "csrc/src/runtime/ops/moe_grouped_gemm_gate_up.cpp",
    }
    for f in ("fork/native/include/surogate_fork/moe_fp8_dgrad.h", "fork/native/src/moe_fp8_dgrad_dispatch.cpp",
              "fork/native/tests/host/moe_fp8_dgrad_check.cpp", "fork/native/tests/host/moe_fp8_dgrad_layout_check.cu",
              GPU_TEST):
        assert f in topic["fork_files"], f
    assert "fork/patches/tests/native/test_moe_fp8_dgrad.py" in topic["tests"]
    assert GPU_TEST in topic["tests"]
    doc = read("fork/docs/performance.md")
    assert "## 冻结专家的输入梯度走 FP8（T151）" in doc
    assert "| [冻结专家的输入梯度走 FP8](#冻结专家的输入梯度走-fp8t151) | T151 |" in doc
    assert "### T151 " in read("fork/docs/sync.md")
    card = tomllib.loads(read("fork/card/experiments.toml"))
    rows = {e["id"]: e for e in card["experiment"] if e.get("topic") == "T151"}
    assert {"T151-lfm2-release", "T151-lfm2-quality"} <= set(rows)
    for row in rows.values():
        assert row["class"] == "different"
        assert any("fp8 dgrad ran" in p for p in row["b_expect"])
        assert row["refute"]
        # the GPU case runs before the A/B runs (a scale or image error would otherwise hide in the loss tolerance)
        assert {"name": "integration-moe-fp8-dgrad", "cmd": ["{tool.integration_tests}", "[t151]"],
                "expect": "All tests passed", "reject": "No test cases matched"} in row["checks"]
