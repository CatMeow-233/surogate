"""Ledger topics T110-T112 (FP8 matrix rate on sm_120), runnable without a GPU.

T110: SUROGATE_FORK_FP8_GEMM=cutlass_bs moves the per-tensor FP8 x FP8 matmuls of the Tensor dispatcher
(csrc/src/kernels/kernels.cpp, where fp8_hybrid_recipe.cpp's forward, input gradient and weight gradient land) to a
CUTLASS sm_120 GEMM whose MMA atom is the block-scaled instruction with unit scales (fork/native/src/fp8_bs_gemm.cu).
T111: fork/native/bench/fp8-rate, the probe that measures on the card which instruction rate cuBLASLt reaches.
T112: SUROGATE_FORK_MOE_EXPERT_GEMM=fp8_bs runs the forward of frozen routed experts as one unit-scale FP8 grouped GEMM
(fork/native/src/moe_fp8_bs_gemm.cu) from the gate_up/down ops.

What runs here:

1. fork/native/tests/host/fp8_bs_check.cpp with the host compiler against the CUTLASS and CUDA headers: the switch
   values, every fallback rule, CuTe's reading of the layout tags against the callers' conventions, the grouped
   argument budget, and the probe's fp64 oracle (FP8 decoding against cuda_fp8.h for every code). Skipped without
   CUTLASS headers (CUTLASS_DIR or a csrc/build*/_deps/cutlass-src checkout) or CUDA headers (CUDA_HOME, CUDA_PATH,
   /usr/local/cuda).
2. Source pins: the three upstream hooks, the CMake wiring, the atom's PTX and unit-scale word, the kernels taking
   their strides from the checked helpers, the launchers checking the loaded image first, the image marker's
   condition against CUTLASS's own, the switch names in the ledger and the documentation.
3. With nvcc and the CUTLASS headers found:
   - fork/native/tests/host/fp8_bs_layout_check.cu built with nvcc and run on the host: the strides the kernels
     themselves pass (DenseGemm::strides, GroupedGemm::expert_args) evaluated as CuTe layouts against the dispatcher's
     cuBLASLt TN addressing and the MoE buffers, with empty experts;
   - both library units compiled for sm_120a and disassembled: every matrix instruction is the block-scaled form
     (QMMA.SF.16832.F32.*.E8), the scale operand is the constant 0x7f7f7f7f, the dense kernels use no local memory and
     the grouped kernel none inside its K loop, and the image marker of fp8_bs_arch.cuh carries its shared memory;
   - fp8_bs_gemm.cu compiled to compute_89 PTX only (a build CMAKE_CUDA_ARCHITECTURES=89 makes): its GEMM entries
     are CUTLASS's trapping stubs, and the same PTX assembled for sm_120, as the driver's JIT would, gives a marker
     without the shared memory, so the launcher declines instead of trapping.
   About three minutes.

The GPU behaviour (speed, bits against the plain instruction, the oracle on the card) is unverified here:
fork/card/experiments.toml (T110-*, T111-*, T112-*) gives the RTX 5090 measurements.
"""

import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
NATIVE = REPO / "fork/native"
INCLUDE = NATIVE / "include"
BENCH = NATIVE / "bench/fp8-rate"
HOST_CHECK = NATIVE / "tests/host/fp8_bs_check.cpp"

HOST_CHECK_NAMES = [
    "switch_values",
    "dense_fallback_rules",
    "dense_layout_matches_cublaslt_convention",
    "grouped_layout_matches_the_moe_buffers",
    "moe_fallback_rules_and_memory",
    "oracle_decodes_like_cuda_fp8",
    "oracle_bound_separates_a_layout_error",
    "probe_shapes_are_qwen3",
]


def collapse(text: str) -> str:
    return " ".join(text.split())


def _cuda_root() -> Path | None:
    for candidate in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if candidate and (Path(candidate) / "include/cuda_fp8.h").exists():
            return Path(candidate)
    nvcc = shutil.which("nvcc")
    if nvcc and (Path(nvcc).resolve().parent.parent / "include/cuda_fp8.h").exists():
        return Path(nvcc).resolve().parent.parent
    return None


def _cutlass_root() -> Path | None:
    env = os.environ.get("CUTLASS_DIR")
    candidates = [Path(env)] if env else []
    candidates += sorted(REPO.glob("csrc/build*/_deps/cutlass-src"))
    for c in candidates:
        if (c / "include/cute/arch/mma_sm120.hpp").exists():
            return c
    return None


def _cuda_includes(cuda: Path) -> list[str]:
    out = ["-isystem", str(cuda / "include")]
    if (cuda / "include/cccl").exists():
        out += ["-isystem", str(cuda / "include/cccl")]
    return out


@pytest.fixture(scope="module")
def host_checks(tmp_path_factory) -> dict[str, str]:
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    cuda, cutlass = _cuda_root(), _cutlass_root()
    if compiler is None or cuda is None or cutlass is None:
        pytest.skip(
            "the T110-T112 host check needs a C++17 compiler, the CUDA headers (CUDA_HOME, CUDA_PATH or "
            "/usr/local/cuda with include/cuda_fp8.h) and CUTLASS (CUTLASS_DIR or csrc/build*/_deps/cutlass-src); "
            f"found compiler={compiler}, CUDA={cuda}, CUTLASS={cutlass}"
        )
    binary = tmp_path_factory.mktemp("t110-host") / "fp8_bs_check"
    cmd = [
        compiler,
        "-std=c++17",
        "-O1",
        f"-I{INCLUDE}",
        f"-I{BENCH}",
        "-isystem",
        str(cutlass / "include"),
        "-isystem",
        str(cutlass / "tools/util/include"),
        *_cuda_includes(cuda),
        str(HOST_CHECK),
        "-o",
        str(binary),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, f"compiling the host check failed:\n{result.stderr[-4000:]}"
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=110)
    outcomes: dict[str, str] = {}
    failures = [line for line in result.stdout.splitlines() if line.startswith("FAIL ")]
    for line in result.stdout.splitlines():
        kind, _, name = line.partition(" ")
        if kind == "ok":
            outcomes[name] = ""
        elif kind == "FAILED":
            outcomes[name] = "; ".join(failures) or "failed"
    assert result.stdout.rstrip().endswith("ALL PASSED") == (result.returncode == 0), result.stdout[-4000:]
    return outcomes


def test_the_host_check_runs_exactly_the_listed_checks(host_checks):
    assert list(host_checks) == HOST_CHECK_NAMES


@pytest.mark.parametrize("name", HOST_CHECK_NAMES)
def test_host_check(host_checks, name):
    assert name in host_checks, f"the host check did not run {name}"
    assert host_checks[name] == "", host_checks[name]


# ============================================================================================ source pins
def test_the_dispatcher_asks_the_fork_kernel_first():
    """matmul(Tensor&, ..., bool accumulate, stream): the T110 call is the first statement, before cuBLASLt."""
    text = (REPO / "csrc/src/kernels/kernels.cpp").read_text(encoding="utf-8")
    assert '#include "surogate_fork/fp8_bs_dispatch.h"  // fork ledger T110' in text
    head = re.search(
        r"void matmul\(Tensor& c,.*?bool accumulate,\s*cudaStream_t stream\) \{(.*?)std::byte\* ws", text, re.S
    )
    assert head, "matmul(Tensor&, ..., bool accumulate) moved: re-place the T110 hook (fork/docs/sync.md)"
    body = collapse(head.group(1))
    assert body == (
        "// fork ledger T110: SUROGATE_FORK_FP8_GEMM=cutlass_bs runs FP8 x FP8 on the unit-scale block-scaled kernel. "
        "if (surogate_fork::fp8_bs::try_tensor_matmul( c, a, b, bias.has_value(), scale_a, scale_b, M, N, K, mode, "
        "accumulate, stream)) { return; }"
    ), body
    assert text.count("try_tensor_matmul") == 1


@pytest.mark.parametrize("op", ["moe_grouped_gemm_gate_up", "moe_grouped_gemm_down"])
def test_the_expert_forward_asks_the_fork_kernel_first(op):
    text = (REPO / f"csrc/src/runtime/ops/{op}.cpp").read_text(encoding="utf-8")
    assert '#include "surogate_fork/moe_fp8_bs_dispatch.h"  // fork ledger T112' in text
    flat = collapse(text)
    hook = (
        "attach_moe_fp8_cache(ctx, op.inputs[1].name); if (!surogate_fork::moe_fp8::try_forward(ctx)) { "
        "// fork ledger T112: frozen experts on FP8 (opt-in) mRecipe->forward_moe_matmul(ctx); }"
    )
    assert flat.count(hook) == 1, "the recipe branch of the forward changed: re-place the T112 hook"
    assert flat.count("try_forward") == 1, "only the forward (the backward keeps BF16 dgrad)"


def test_cmake_builds_the_four_units():
    text = (NATIVE / "cmake/fork_native.cmake").read_text(encoding="utf-8")
    for unit in ("fp8_bs_gemm.cu", "fp8_bs_dispatch.cpp", "moe_fp8_bs_gemm.cu", "moe_fp8_bs_dispatch.cpp"):
        assert f'"${{SUROGATE_FORK_NATIVE_DIR}}/src/{unit}"' in text, unit


def test_the_atom_is_the_block_scaled_instruction_with_unit_scales():
    text = (INCLUDE / "surogate_fork/fp8_unit_scale_mma.cuh").read_text(encoding="utf-8")
    assert "kUnitScaleWord = 0x7F7F7F7Fu" in text
    assert "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32." in text
    assert '".f32.ue8m0 "' in text
    assert text.count('"r"(kUnitScaleWord)') == 2, "both scale operands are the unit word"
    for types in ('"e4m3.e4m3"', '"e4m3.e5m2"', '"e5m2.e4m3"'):
        assert types in text
    # the traits are the plain atom's: same fragments
    assert "MMA_Traits<SM120_16x8x32_TN<AType, BType, float>>" in text


def test_the_epilogue_folds_both_scales():
    text = collapse((INCLUDE / "surogate_fork/fp8_bs_gemm_kernel.cuh").read_text(encoding="utf-8"))
    assert "Sm90ScalarBroadcast<float, Stride<_0, _0, int64_t>, 2>" in text
    assert "fusion.op_2.op_0.scalar_ptrs[0] = scale_a; fusion.op_2.op_0.scalar_ptrs[1] = scale_b;" in text
    assert "fusion.op_0.scalars[0] = accumulate ? 1.0f : 0.0f;" in text
    grouped = collapse((INCLUDE / "surogate_fork/moe_fp8_bs_gemm_kernel.cuh").read_text(encoding="utf-8"))
    assert "alpha.scalar_ptrs[0] = ops.w_scales;" in grouped and "alpha.dScalar[0] = {_0{}, _0{}, 1};" in grouped
    assert "alpha.scalar_ptrs[1] = ops.inp_scale;" in grouped and "alpha.dScalar[1] = {_0{}, _0{}, 0};" in grouped


def test_the_moe_image_is_filled_as_the_recipe_fills_it():
    """fp8_hybrid_recipe.cpp ensure_moe_fp8_weight_cache: per expert abs_max then quantize_with_abs_max."""
    recipe = collapse((REPO / "csrc/src/recipes/fp8_hybrid/fp8_hybrid_recipe.cpp").read_text(encoding="utf-8"))
    assert (
        "abs_max(abs_max_e, weight_e, static_cast<long>(ctx.N) * ctx.K, rs.DeviceProp, ctx.stream); "
        "quantize_with_abs_max(weight_fp8_e, scale_e, weight_e, abs_max_e, static_cast<long>(ctx.N) * ctx.K, "
        "rs.DeviceProp, ctx.stream);"
    ) in recipe
    fork = collapse((NATIVE / "src/moe_fp8_bs_dispatch.cpp").read_text(encoding="utf-8"))
    assert (
        "abs_max(amax + e, w, per_expert, rs.DeviceProp, ctx.stream); quantize_with_abs_max(codes + "
        "static_cast<long>(e) * per_expert, scales + e, w, amax + e, per_expert, rs.DeviceProp, ctx.stream);"
    ) in fork


def _ledger():
    return tomllib.loads((REPO / "fork/patches/ledger.toml").read_text(encoding="utf-8"))


def test_ledger_topics():
    topics = {t["id"]: t for t in _ledger()["topic"]}
    t110, t111, t112 = topics["T110"], topics["T111"], topics["T112"]
    assert t110["files"] == ["csrc/src/kernels/kernels.cpp"]
    assert t111["files"] == []
    assert sorted(t112["files"]) == [
        "csrc/src/runtime/ops/moe_grouped_gemm_down.cpp",
        "csrc/src/runtime/ops/moe_grouped_gemm_gate_up.cpp",
    ]
    for topic in (t110, t111, t112):
        for path in topic["fork_files"] + topic["tests"]:
            assert (REPO / path).exists(), path
    assert "SUROGATE_FORK_FP8_GEMM" in t110["switch"] and "default cublaslt" in t110["switch"]
    assert "SUROGATE_FORK_MOE_EXPERT_GEMM" in t112["switch"] and "default bf16" in t112["switch"]


def test_switch_names_in_docs_are_the_built_ones():
    perf = (REPO / "fork/docs/performance.md").read_text(encoding="utf-8")
    code = (
        (NATIVE / "src/fp8_bs_gemm.cu").read_text(encoding="utf-8")
        + (NATIVE / "src/moe_fp8_bs_gemm.cu").read_text(encoding="utf-8")
        + (NATIVE / "src/fp8_bs_dispatch.cpp").read_text(encoding="utf-8")
        + (NATIVE / "src/moe_fp8_bs_dispatch.cpp").read_text(encoding="utf-8")
    )
    for name in (
        "SUROGATE_FORK_FP8_GEMM",
        "SUROGATE_FORK_FP8_GEMM_TRACE",
        "SUROGATE_FORK_MOE_EXPERT_GEMM",
        "SUROGATE_FORK_MOE_EXPERT_GEMM_TRACE",
    ):
        assert f'"{name}"' in code, name
        assert name in perf, name
    for value in ("cutlass_bs", "cublaslt", "fp8_bs", "bf16"):
        assert f'"{value}"' in (INCLUDE / "surogate_fork/fp8_bs_gemm.h").read_text(encoding="utf-8") + (
            INCLUDE / "surogate_fork/moe_fp8_bs_gemm.h"
        ).read_text(encoding="utf-8"), value


def test_card_entries_exist():
    text = (REPO / "fork/card/experiments.toml").read_text(encoding="utf-8")
    for exp in ('id = "T111-probe"', 'id = "T110-8b-lora"', 'id = "T112-moe"'):
        assert exp in text, exp


def test_the_kernels_use_the_checked_strides():
    """The strides the layout check evaluates are the ones the kernels pass: no second copy anywhere."""
    dense = collapse((INCLUDE / "surogate_fork/fp8_bs_gemm_kernel.cuh").read_text(encoding="utf-8"))
    assert "const Strides st = strides(p);" in dense
    assert "{static_cast<const ElementA*>(a), st.a, static_cast<const ElementB*>(b), st.b}" in dense
    assert "{{}, d_typed, st.d, d_typed, st.d}" in dense
    assert dense.count("make_cute_packed_stride") == 3, "strides are built in DenseGemm::strides only"
    grouped = collapse((INCLUDE / "surogate_fork/moe_fp8_bs_gemm_kernel.cuh").read_text(encoding="utf-8"))
    assert "const typename G::ExpertArgs x = G::expert_args(e, start, offsets[e + 1] - start, n, k);" in grouped
    for line in (
        "arr.shapes[e] = x.shape;",
        "arr.a[e] = reinterpret_cast<const typename G::ElementA*>(inp + x.a_offset);",
        "arr.b[e] = reinterpret_cast<const typename G::ElementB*>(w + x.b_offset);",
        "arr.d[e] = out + x.d_offset;",
        "arr.sa[e] = x.sa;",
        "arr.sb[e] = x.sb;",
        "arr.sd[e] = x.sd;",
    ):
        assert line in grouped, line
    assert grouped.count("cute::get<0>(") == 3, "stride values are set in GroupedGemm::expert_args only"


def test_the_launchers_check_the_loaded_image_first():
    """V5-1: a build with only older PTX JITs CUTLASS's trapping stubs on a 12.x device; every launch path asks the
    image marker (fp8_bs_arch.cuh) before it launches, and T112 before it fills the image."""
    dense = collapse((NATIVE / "src/fp8_bs_gemm.cu").read_text(encoding="utf-8"))
    assert '#include "surogate_fork/fp8_bs_arch.cuh"' in dense
    body = dense[dense.index("bool runnable_on_current_device() {") :]
    assert ('return arch::device_is_sm12x(device, "[fp8 gemm] SUROGATE_FORK_FP8_GEMM=cutlass_bs", "cuBLASLt") && '
            'arch::loaded_image_has_kernels(device, "[fp8 gemm] SUROGATE_FORK_FP8_GEMM=cutlass_bs", "cuBLASLt");') in body
    gemm = dense[dense.index("bool gemm(const Problem& problem,") :]
    assert gemm.index("if (!runnable_on_current_device()) {") < gemm.index("kernel::DenseGemm<")
    dispatch = collapse((NATIVE / "src/fp8_bs_dispatch.cpp").read_text(encoding="utf-8"))
    assert dispatch.index("if (!runnable_on_current_device()) {") < dispatch.index("const bool ran = gemm(")
    moe = collapse((NATIVE / "src/moe_fp8_bs_gemm.cu").read_text(encoding="utf-8"))
    assert '#include "surogate_fork/fp8_bs_arch.cuh"' in moe
    assert ('return fp8_bs::arch::device_is_sm12x(device, "[moe fp8] SUROGATE_FORK_MOE_EXPERT_GEMM=fp8_bs", '
            '"BF16 experts") && fp8_bs::arch::loaded_image_has_kernels(device, "[moe fp8] '
            'SUROGATE_FORK_MOE_EXPERT_GEMM=fp8_bs", "BF16 experts");') in moe
    scratch = moe[moe.index("std::size_t grouped_scratch_bytes(int num_experts) {") :]
    assert scratch.index("if (!runnable_on(device)) { return 0;") < scratch.index("grouped_workspace_bytes(")
    fwd = moe[moe.index("bool grouped_forward(") :]
    assert fwd.index("if (!runnable_on(device)) { return false; }") < fwd.index("kernel::run_grouped<true>(")
    entry = collapse((NATIVE / "src/moe_fp8_bs_dispatch.cpp").read_text(encoding="utf-8"))
    assert entry.index("if (scratch_bytes == 0) {") < entry.index("fill_image(ctx, rs);")


def test_the_image_answer_is_said_once_and_only_a_definite_one_is_kept():
    """A failed query that is not a missing image (an out-of-memory error while a T93/T100 probe near the margin loads
    the module lazily) is not cached, so the real trainer asks again; every answer is said on stderr without TRACE,
    so the start-up line does not claim more than the build knows."""
    arch = collapse((INCLUDE / "surogate_fork/fp8_bs_arch.cuh").read_text(encoding="utf-8"))
    body = arch[arch.index("bool loaded_image_has_kernels(int device, const char* what, const char* fallback) {"):]
    transient = body[body.index("if (!permanent_query_error(e)) {"):body.index("known.emplace(device, false);")]
    assert "return false;" in transient and "known.emplace" not in transient.split("return false;")[0]
    assert body.index("known.emplace(device, false);") < body.index("const bool ok = marker.sharedSizeBytes")
    assert "known.emplace(device, ok);" in body
    for text in ("runs the sm_120 kernels", "no sm_120a/sm_120f image of the kernels for device",
                 "no loadable image of the kernels for device", "stays for this call, asked again at the "):
        assert text in body, text
    permanent = arch[arch.index("inline bool permanent_query_error(cudaError_t e) {"):]
    permanent = permanent[:permanent.index("}")]
    assert "cudaErrorNoKernelImageForDevice" in permanent and "cudaErrorMemoryAllocation" not in permanent
    for src, flag in (("src/fp8_bs_gemm.cu", "kernels_built()"), ("src/moe_fp8_bs_gemm.cu", "SUROGATE_FORK_MOE_FP8_KERNELS")):
        text = collapse((NATIVE / src).read_text(encoding="utf-8"))
        assert '"built"' not in text, src
        assert f"{flag} ? \"where the device's image has it: the first" in text, src
    # a device that is not 12.x never reaches the image query; the line the start-up line points to comes from here
    sm = arch[arch.index("bool device_is_sm12x(int device, const char* what, const char* fallback) {"):]
    sm = sm[:sm.index("bool loaded_image_has_kernels(")]
    assert "not 12.x; %s stays for this process" in sm and "const bool ok = major == 12;" in sm
    assert sm.index("if (!ok) {") < sm.index("known.emplace(device, ok);")
    assert "known.emplace" not in sm[sm.index("if (e != cudaSuccess) {"):sm.index("const bool ok = major == 12;")]


_MARKER_TERMS = {
    "defined(__CUDA_ARCH_FEAT_SM120_ALL)",
    "defined(__CUDA_ARCH_FEAT_SM121_ALL)",
    "CUDA_ARCH_CONDITIONAL_OR_FAMILY(1200)",
    "CUDA_ARCH_CONDITIONAL_OR_FAMILY(1210)",
}


def _condition_terms(condition: str) -> set[str]:
    """The terms of a preprocessor condition: defined(X) and MACRO(1234)."""
    return set(re.findall(r"defined\(\w+\)|[A-Z_]+\(\d+\)", condition))


def test_the_image_marker_condition_is_cutlass_kernel_condition():
    """The marker is compiled under the sm_12x part of the condition CUTLASS's kernels use for their body
    (ENABLE_SM90_KERNEL_LEVEL), plus the atom's own condition."""
    marker = (INCLUDE / "surogate_fork/fp8_bs_arch.cuh").read_text(encoding="utf-8")
    cond = re.search(r"#if (\(.*?)\n#define SUROGATE_FORK_FP8_BS_DEVICE_PASS_HAS_KERNELS 1", marker, re.S)
    assert cond, "the marker's condition moved"
    ours = _condition_terms(cond.group(1))
    assert ours == _MARKER_TERMS | {"defined(CUTE_ARCH_MXF8F6F4_MMA_ENABLED)"}, ours
    cutlass = _cutlass_root()
    if cutlass is None:
        pytest.skip("needs the CUTLASS headers to compare with the kernels' condition")
    for header in (
        "sm90_gemm_tma_warpspecialized_cooperative.hpp",
        "sm90_gemm_array_tma_warpspecialized_cooperative.hpp",
    ):
        text = (cutlass / "include/cutlass/gemm/kernel" / header).read_text(encoding="utf-8")
        found = re.search(r"#\s*if (\(.*?)\n#\s*define ENABLE_SM90_KERNEL_LEVEL 1", text, re.S)
        assert found, f"{header}: CUTLASS changed how the kernel body is guarded; update fp8_bs_arch.cuh"
        sm12x = {t for t in _condition_terms(found.group(1)) if "12" in t}
        assert sm12x == _MARKER_TERMS, (header, sm12x)


# ============================================================================================== nvcc
def _nvcc() -> Path | None:
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")):
        if root and (Path(root) / "bin/nvcc").exists():
            return Path(root) / "bin/nvcc"
    found = shutil.which("nvcc")
    return Path(found) if found else None


def _nvcc_compile(nvcc: Path, cutlass: Path, source: Path, out: Path, gencode: str, *extra: str) -> None:
    cmd = [
        str(nvcc),
        "-std=c++20",
        "-O3",
        "-DNDEBUG",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        f"-gencode={gencode}",
        "-I",
        str(INCLUDE),
        "-I",
        str(BENCH),
        "-I",
        str(REPO / "csrc/src"),
        "-I",
        str(cutlass / "include"),
        "-I",
        str(cutlass / "tools/util/include"),
        *extra,
        str(source),
        "-o",
        str(out),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=1500)
    assert result.returncode == 0, result.stderr[-4000:]


def _needs_nvcc() -> tuple[Path, Path]:
    nvcc, cutlass = _nvcc(), _cutlass_root()
    if nvcc is None or cutlass is None:
        pytest.skip(f"needs nvcc and CUTLASS (found nvcc={nvcc}, CUTLASS={cutlass})")
    return nvcc, cutlass


def _cuobjdump(nvcc: Path, *args: str) -> str:
    return subprocess.run([str(nvcc.parent / "cuobjdump"), *args], capture_output=True, text=True, check=True).stdout


def _marker_shared(res_usage: str) -> dict[str, int]:
    """SHARED bytes of the image marker and its control, from cuobjdump -res-usage."""
    out = {}
    for name, shared in re.findall(r"Function (\S*arch_marker\S*?):\s*\n?\s*REG:\d+ STACK:\d+ SHARED:(\d+)", res_usage):
        out["control" if "arch_marker_control" in name else "marker"] = int(shared)
    return out


@pytest.fixture(scope="module")
def sass(tmp_path_factory) -> dict[str, str]:
    nvcc, cutlass = _needs_nvcc()
    build = tmp_path_factory.mktemp("t110-sass")
    out = {}
    for unit in ("fp8_bs_gemm.cu", "moe_fp8_bs_gemm.cu"):
        obj = build / (unit + ".o")
        _nvcc_compile(nvcc, cutlass, NATIVE / "src" / unit, obj, "arch=compute_120a,code=sm_120a", "-c")
        out[unit] = _cuobjdump(nvcc, "-sass", str(obj))
        out[unit + ":res"] = _cuobjdump(nvcc, "-res-usage", str(obj))
    return out


LAYOUT_CHECK_NAMES = [
    "dense_kernel_strides_match_cublaslt_tn",
    "dense_check_rejects_a_transposed_layout",
    "grouped_kernel_strides_match_the_moe_buffers",
]


@pytest.fixture(scope="module")
def layout_checks(tmp_path_factory) -> dict[str, str]:
    nvcc, cutlass = _needs_nvcc()
    binary = tmp_path_factory.mktemp("t110-layout") / "fp8_bs_layout_check"
    _nvcc_compile(nvcc, cutlass, NATIVE / "tests/host/fp8_bs_layout_check.cu", binary, "arch=compute_120a,code=sm_120a")
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=110)
    failures = [line for line in result.stdout.splitlines() if line.startswith("FAIL ")]
    outcomes: dict[str, str] = {}
    for line in result.stdout.splitlines():
        kind, _, name = line.partition(" ")
        if kind == "ok":
            outcomes[name] = ""
        elif kind == "FAILED":
            outcomes[name] = "; ".join(failures) or "failed"
    assert result.stdout.rstrip().endswith("ALL PASSED") == (result.returncode == 0), result.stdout[-4000:]
    return outcomes


def test_the_layout_check_runs_exactly_the_listed_checks(layout_checks):
    assert list(layout_checks) == LAYOUT_CHECK_NAMES


@pytest.mark.parametrize("name", LAYOUT_CHECK_NAMES)
def test_layout_check(layout_checks, name):
    assert name in layout_checks, f"the layout check did not run {name}"
    assert layout_checks[name] == "", layout_checks[name]


@pytest.fixture(scope="module")
def old_ptx(tmp_path_factory) -> dict[str, str]:
    """fp8_bs_gemm.cu as a CMAKE_CUDA_ARCHITECTURES=89 build carries it (compute_89 PTX only), and that PTX assembled
    for sm_120 the way the driver's JIT does on an RTX 5090."""
    nvcc, cutlass = _needs_nvcc()
    build = tmp_path_factory.mktemp("t110-ptx89")
    ptx = build / "fp8_bs_gemm.ptx"
    _nvcc_compile(nvcc, cutlass, NATIVE / "src/fp8_bs_gemm.cu", ptx, "arch=compute_89,code=compute_89", "-ptx")
    cubin = build / "jit.cubin"
    subprocess.run(
        [str(nvcc.parent / "ptxas"), "-arch=sm_120", "-O3", str(ptx), "-o", str(cubin)],
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )
    return {"ptx": ptx.read_text(encoding="utf-8"), "res": _cuobjdump(nvcc, "-res-usage", str(cubin))}


@pytest.mark.parametrize("unit", ["fp8_bs_gemm.cu", "moe_fp8_bs_gemm.cu"])
def test_the_sm120a_image_carries_the_marker(sass, unit):
    shared = _marker_shared(sass[unit + ":res"])
    assert set(shared) == {"marker", "control"}, shared
    assert shared["marker"] >= shared["control"] + 128, shared


def test_an_older_ptx_image_is_refused_not_launched(old_ptx):
    """The hazard: the GEMM entries of a compute_89 PTX image are stubs that trap (brkpt, no mma); the marker of the
    same image, JIT-assembled for sm_120, has no extra shared memory, so runnable_on_current_device() is false."""
    entries = re.split(r"\n(?:\.visible |\.weak )?\.entry ", old_ptx["ptx"])[1:]
    gemms = [e for e in entries if "GemmUniversal" in e.split("(", 1)[0]]
    assert len(gemms) == 3, len(gemms)
    assert all("brkpt" in e and "mma." not in e for e in gemms)
    shared = _marker_shared(old_ptx["res"])
    assert set(shared) == {"marker", "control"}, shared
    assert shared["marker"] < shared["control"] + 128, shared


def _functions(dump: str) -> dict[str, str]:
    parts = re.split(r"\n\s+Function : (\S+)\n", dump)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts) - 1, 2)}


@pytest.mark.parametrize("unit,kernels", [("fp8_bs_gemm.cu", 3), ("moe_fp8_bs_gemm.cu", 1)])
def test_every_matrix_instruction_is_the_block_scaled_form(sass, unit, kernels):
    gemms = {name: body for name, body in _functions(sass[unit]).items() if "GemmUniversal" in name}
    assert len(gemms) == kernels, list(gemms)
    for name, body in gemms.items():
        forms = set(re.findall(r"\b([QH]MMA[.A-Z0-9_]*)", body))
        assert forms and all(f.startswith("QMMA.SF.16832.F32.") and f.endswith(".E8") for f in forms), (name, forms)
        assert "0x7f7f7f7f" in body, "the scale register is the unit word"
        lines = body.splitlines()
        mma = [i for i, line in enumerate(lines) if "QMMA" in line]
        inner = lines[mma[0] : mma[-1]]
        assert not any(re.search(r"\b(LDL|STL)\b", line) for line in inner), "local memory inside the K loop"
        if unit == "fp8_bs_gemm.cu":
            assert not re.search(r"\b(LDL|STL)\b", body), "the dense kernels use no local memory"
