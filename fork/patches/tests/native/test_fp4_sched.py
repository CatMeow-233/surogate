"""Ledger topic T97 (stream-K for the training SM120 NVFP4 GEMM, SUROGATE_FORK_FP4_SCHED), runnable without a GPU.

matmul_cutlass_fp4_sm120_alpha (csrc/src/recipes/nvfp4/kernels/matmul_cutlass_fp4_sm120.cu), the GEMM of every
NVFP4 recipe matmul on SM 12.x, asks surogate_fork::fp4_sched::kernel_for which kernel to run; unset, the answer is
upstream's rule. What runs here:

1. fork/native/tests/host/fp4_sched_check.cpp (host C++): the CUDA-free rule (surogate_fork/nvfp4_fp4_sched.h): the
   switch values, upstream's rule under the default, the waves, the auto rule, the estimate, and the stream-K
   decomposition the header models against known answers taken from CUTLASS.
2. With nvcc and CUTLASS found (CUTLASS_DIR, or a build tree's _deps/cutlass-src): fork/native/bench/fp4-streamk/
   probe.cu, which asks CUTLASS v4.6.1's own scheduler for the decomposition and workspace of every Qwen3 0.6B-8B
   GEMM at 2048 and 4096 tokens: the header must agree on every shape and the workspace must fit the trainer's
   128 MiB.
3. Source pins: the upstream hunk (only the alpha entry, the BF16 and FP32 entries untouched), the fork kernel is
   upstream's large alpha-pointer kernel but for the schedule and scheduler (a digest of upstream's block; a
   failing digest means upstream changed the kernel the fork copies), the build wiring, the bench, the switch
   documentation and the ledger.

GPU behaviour (bits, speed) is unverified here: fork/native/bench/fp4-streamk/run.sh bench and fork/card's T97
entries are the RTX 5090 checks.
"""

import hashlib
import itertools
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
FORK_INCLUDE = REPO / "fork/native/include"
SCHED_H = FORK_INCLUDE / "surogate_fork/nvfp4_fp4_sched.h"
STREAMK_H = FORK_INCLUDE / "surogate_fork/nvfp4_sm120_streamk.h"
KERNEL_CUH = FORK_INCLUDE / "surogate_fork/nvfp4_sm120_streamk_kernel.cuh"
FORK_CU = REPO / "fork/native/src/nvfp4_sm120_streamk.cu"
UPSTREAM_CU = REPO / "csrc/src/recipes/nvfp4/kernels/matmul_cutlass_fp4_sm120.cu"
HOST_CHECK = REPO / "fork/native/tests/host/fp4_sched_check.cpp"
PROBE = REPO / "fork/native/bench/fp4-streamk/probe.cu"
BENCH = REPO / "fork/native/bench/fp4-streamk/bench.cu"
RUN_SH = REPO / "fork/native/bench/fp4-streamk/run.sh"
FORK_CMAKE = REPO / "fork/native/cmake/fork_native.cmake"
LEDGER = REPO / "fork/patches/ledger.toml"
PERFORMANCE = REPO / "fork/docs/performance.md"
EXPERIMENTS = REPO / "fork/card/experiments.toml"
SWITCH = "SUROGATE_FORK_FP4_SCHED"
HOST_CASES = ["switch_values", "default_is_upstream", "waves", "stream_k_split", "auto_rule", "estimates"]
#: Digest of upstream's `namespace alpha_ptr { ... }` block at 282f9901 (comments dropped, whitespace collapsed).
ALPHA_PTR_DIGEST = "28ce3c16928b3cd5"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def code(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"//[^\n]*", "", text)).strip()


def block(text: str, start: str, end: str) -> str:
    i = text.index(start)
    return text[i : text.index(end, i) + len(end)]


# ============================================================================================== host check
def _compiler():
    for name in (os.environ.get("CXX"), "c++", "g++", "clang++"):
        if name and shutil.which(name):
            return shutil.which(name)
    return None


@pytest.fixture(scope="module")
def host_check(tmp_path_factory):
    cxx = _compiler()
    if cxx is None:
        pytest.skip("no C++20 compiler")
    binary = tmp_path_factory.mktemp("fp4_sched") / "check"
    build = subprocess.run(
        [cxx, "-std=c++20", "-O2", "-Wall", "-Werror", "-I", str(FORK_INCLUDE), str(HOST_CHECK), "-o", str(binary)],
        capture_output=True,
        text=True,
    )
    if build.returncode != 0 and "c++20" in build.stderr:
        pytest.skip("compiler without C++20")
    assert build.returncode == 0, build.stderr
    return binary


@pytest.mark.parametrize("case", HOST_CASES)
def test_host_check(host_check, case):
    run = subprocess.run([str(host_check), case], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0 and f"PASS {case}" in run.stdout, run.stdout + run.stderr


def test_host_check_lists_every_case(host_check):
    run = subprocess.run([str(host_check), "--list"], capture_output=True, text=True, timeout=60)
    assert run.stdout.split() == HOST_CASES


# ============================================================================================== CUTLASS probe
def _nvcc():
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")):
        if root and (Path(root) / "bin/nvcc").exists():
            return Path(root) / "bin/nvcc"
    found = shutil.which("nvcc")
    return Path(found) if found else None


def _cutlass():
    candidates = [os.environ.get("CUTLASS_DIR")] + [str(p) for p in sorted(REPO.glob("csrc/build*/_deps/cutlass-src"))]
    candidates += [str(p) for p in sorted(REPO.glob("build*/_deps/cutlass-src"))]
    for c in candidates:
        if c and (Path(c) / "include/cutlass/version.h").exists():
            return Path(c)
    return None


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    nvcc, cutlass = _nvcc(), _cutlass()
    if nvcc is None or cutlass is None:
        pytest.skip("needs nvcc and CUTLASS (CUTLASS_DIR or a build tree's _deps/cutlass-src)")
    version = _read(cutlass / "include/cutlass/version.h")
    if not all(
        f"#define CUTLASS_{part} {value}" in version for part, value in (("MAJOR", 4), ("MINOR", 6), ("PATCH", 1))
    ):
        pytest.skip("the known answers are CUTLASS v4.6.1's (csrc/CMakeLists.txt GIT_TAG)")
    binary = tmp_path_factory.mktemp("fp4_probe") / "probe"
    build = subprocess.run(
        [
            str(nvcc),
            "-std=c++20",
            "-O2",
            "--expt-relaxed-constexpr",
            "-gencode",
            "arch=compute_120a,code=sm_120a",
            "-I",
            str(cutlass / "include"),
            "-I",
            str(cutlass / "tools/util/include"),
            "-I",
            str(FORK_INCLUDE),
            str(PROBE),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert build.returncode == 0, build.stderr[-4000:]
    return binary


@pytest.mark.parametrize("tokens", [2048, 4096])
def test_probe_header_matches_cutlass(probe, tokens):
    run = subprocess.run([str(probe), str(tokens)], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    shapes = [line for line in run.stdout.splitlines() if line.startswith("SHAPE ")]
    assert len(shapes) == 4 * 4 * 3
    assert all("header_matches=1" in s and "deterministic=1" in s for s in shapes)
    workspace = int(re.search(r"max_workspace_bytes=(\d+)", run.stdout)[1])
    assert workspace <= 128 << 20, workspace  # model.cpp: CuBlasWorkspace on SM 12.x
    # auto only ever picks shapes that CUTLASS splits.
    for s in shapes:
        if "auto=sk" in s:
            assert "cutlass=stream-k" in s, s


# ============================================================================================== source pins
def test_upstream_hunk():
    text = _read(UPSTREAM_CU)
    assert text.count('#include "surogate_fork/nvfp4_sm120_streamk.h"') == 1
    entry = block(text, "void matmul_cutlass_fp4_sm120_alpha(", "\n}\n")
    body = code(entry)
    assert "const auto fork_kernel = surogate_fork::fp4_sched::kernel_for(M, N, K);" in body
    assert (
        "if (fork_kernel == surogate_fork::fp4_sched::Kernel::Sk256 && "
        "surogate_fork::fp4_sched::matmul_sm120_alpha_streamk(d, a, b, scale_a, scale_b, alpha_ptr, workspace, "
        "workspace_size, M, N, K, stream)) { return; }"
    ) in body
    assert "if (M < 512 || fork_kernel == surogate_fork::fp4_sched::Kernel::Dp128) {" in body
    # The BF16-store and FP32 entries keep upstream's rule (the recipe calls only the alpha entry).
    for name in ("void matmul_cutlass_fp4_sm120(", "void matmul_cutlass_fp4_sm120_f32("):
        other = block(text, name, "\n}\n")
        assert "fork" not in other and "if (M < 512) {" in other, name
    assert text.count("fork_kernel") == 3 and text.count("surogate_fork::") == 4


def test_fork_kernel_is_upstreams_large_alpha_kernel():
    upstream = _read(UPSTREAM_CU)
    alpha = block(upstream, "namespace alpha_ptr {", "}  // namespace alpha_ptr")
    assert hashlib.sha256(code(alpha).encode()).hexdigest()[:16] == ALPHA_PTR_DIGEST, (
        "upstream changed its alpha-pointer kernels: re-copy alpha_ptr::large into "
        "surogate_fork/nvfp4_sm120_streamk_kernel.cuh, then update ALPHA_PTR_DIGEST"
    )
    large = code(block(alpha, "namespace large {", "}  // namespace large"))
    fork = code(_read(KERNEL_CUH))
    assert "using TileShape = cute::Shape<cute::_256, cute::_128, cute::_128>;" in large
    assert "using TileShape = cute::Shape<cute::_256, cute::_128, cute::_128>;" in fork
    # Builder arguments: upstream's, but the schedule named and the stream-K scheduler.
    up_mainloop = re.search(
        r"using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<(.*?)>::CollectiveOp;", large
    )
    fk_mainloop = re.search(
        r"using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<(.*?)>::CollectiveOp;", fork
    )

    def norm(text: str) -> str:
        return re.sub(r"\s+", "", text)

    assert norm(up_mainloop[1]).replace("cutlass::gemm::collective::KernelScheduleAuto", "X") == norm(
        fk_mainloop[1]
    ).replace("cutlass::gemm::KernelTmaWarpSpecializedCooperative", "X")
    up_epi = re.search(
        r"using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<(.*?)>::CollectiveOp;",
        large,
    )
    fk_epi = re.search(
        r"using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<(.*?)>::CollectiveOp;",
        fork,
    )
    assert norm(up_epi[1]) == norm(fk_epi[1])
    assert "CollectiveEpilogue,void>;" in norm(large)
    assert "CollectiveEpilogue,cutlass::gemm::StreamKScheduler>;" in norm(fork)
    for name in (
        "ElementA",
        "ElementB",
        "ElementC",
        "ElementD",
        "LayoutATag",
        "LayoutBTag",
        "LayoutCTag",
        "LayoutDTag",
        "ArchTag",
        "OperatorClass",
        "ClusterShape",
    ):
        up = re.search(rf"using {name} = ([^;]+);", code(upstream))
        fk = re.search(rf"using {name} = ([^;]+);", fork)
        assert up and fk and up[1] == fk[1], name
    for name in ("AlignmentA", "AlignmentB", "AlignmentC", "AlignmentD"):
        assert (
            re.search(rf"constexpr int {name} = ([^;]+);", code(upstream))[1]
            == re.search(rf"constexpr int {name} = ([^;]+);", fork)[1]
        ), name
    # The run arguments are upstream's run_gemm_alpha_ptr's.
    assert "args.epilogue.thread.alpha_ptr = alpha_ptr;" in fork
    assert "decltype(args.scheduler.decomposition_mode)::StreamK;" in fork
    assert "decltype(args.scheduler.reduction_mode)::Deterministic;" in fork


def test_launcher_falls_back_and_reads_the_switch_once():
    text = code(_read(FORK_CU))
    assert (
        "if (gemm_op.can_implement(args) != cutlass::Status::kSuccess) { "
        'report_fallback(m, n, k, device, "can_implement declined", 0, workspace_size); return false; }'
    ) in text
    assert (
        "if (needed > workspace_size || (needed > 0 && workspace == nullptr)) { "
        'report_fallback(m, n, k, device, "workspace too small", needed, workspace == nullptr ? 0 : workspace_size); '
        "return false; }"
    ) in text


def test_every_stream_k_decline_is_logged():
    """The [fork T97] pick line names the kernel picked; a stream-K shape the launcher declines must add a line,
    or a log that says stream-K would hide that the data-parallel kernel ran (for example a small
    SUROGATE_CUBLAS_WS_MB)."""
    source = _read(FORK_CU)
    start = source.index("bool matmul_sm120_alpha_streamk(")
    end = source.index("#else", start)
    body = code(source[start:end])
    declines = body.count("return false;")
    assert declines == 4, body  # cudaGetDevice, SM count, can_implement, workspace
    assert body.count("report_fallback(") == declines
    text = code(source)
    assert '"[fork T97] FP4 GEMM M=%d N=%d K=%d: picks %s (256x128 grid' in text
    assert '"[fork T97] FP4 GEMM M=%d N=%d K=%d: stream-K declined (%s: needs %zu B, has %zu B), "' in text
    assert '"[fork T97] FP4 GEMM M=%d N=%d K=%d: stream-K declined (%s), runs data-parallel 256x128x128' in text
    assert "static const Mode value = [] { const Mode parsed = parse_mode(std::getenv(kSwitch));" in text
    assert "if (current == Mode::Dp) { return pick(Mode::Dp, m, n, k, 0); }" in text
    header = _read(SCHED_H)
    assert f'kSwitch = "{SWITCH}"' in header


def test_build_wiring_bench_and_ledger():
    cmake = _read(FORK_CMAKE)
    assert '"${SUROGATE_FORK_NATIVE_DIR}/src/nvfp4_sm120_streamk.cu"' in cmake
    assert RUN_SH.exists() and os.access(RUN_SH, os.X_OK)
    run_sh = _read(RUN_SH)
    assert "for sched in dp dp128 auto sk; do" in run_sh
    assert "4096 4096 24576  4096 3840 24576" in run_sh  # the roadmap's microbenchmark
    assert "matmul_sm120_alpha_streamk" in _read(BENCH)
    ledger = tomllib.loads(_read(LEDGER))
    topic = {t["id"]: t for t in ledger["topic"]}["T97"]
    assert topic["files"] == ["csrc/src/recipes/nvfp4/kernels/matmul_cutlass_fp4_sm120.cu"]
    for path in topic["fork_files"] + topic["tests"]:
        assert (REPO / path).exists(), path
    assert SWITCH in topic["switch"] and "default" in topic["switch"]
    assert SWITCH in _read(PERFORMANCE)
    assert 'topic = "T97"' in _read(EXPERIMENTS)


def test_card_rows_match_their_pass_text():
    """The 3% step-time bar is the 8B claim; the 0.6B rows only claim "not slower" (probe estimate 0.94x of LoRA GEMM
    time, memset nodes not modelled), so they must not inherit max_ratio 0.97."""
    rows = {}
    for raw in tomllib.loads(_read(EXPERIMENTS))["experiment"]:
        if raw.get("topic") != "T97":
            continue
        matrix = raw.get("matrix") or {}
        axes = list(matrix)
        for combo in itertools.product(*(matrix[a] for a in axes)):
            name = raw.get("id_format", raw["id"])
            for axis, value in zip(axes, combo):
                name = name.replace("{" + axis + "}", str(value))
            rows[name] = raw
    for sched in ("auto", "sk"):
        big = rows[f"T97-qwen3-8b-{sched}"]
        small = rows[f"T97-qwen3-0_6b-{sched}"]
        assert big["model"] == "qwen3-8b" and small["model"] == "qwen3-0_6b"
        assert {"metric": "step_ms", "max_ratio": 0.97} in big["expect"]
        assert all(rule.get("max_ratio", 1.0) >= 1.0 for rule in small.get("expect", [])), small["expect"]
        assert {"metric": "step_ms", "verdict": "worse"} in small["refute"]
