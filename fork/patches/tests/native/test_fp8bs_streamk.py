"""Ledger topic T141 (stream-K for the serve engine's sm_12x block-scaled FP8 GEMM), runnable without a GPU.

csrc/src/serve/ops/linear/fp8_block/fp8_block_sm120_gemm.cu picks a tile for every block-scaled FP8 GEMM on SM 12.x;
with SUROGATE_FORK_SERVE_FP8BS_STREAMK=1 or force, a call on the 128-token tile ("Wide") whose shape CUTLASS's
stream-K scheduler splits runs the same kernel with StreamKScheduler (fork/native/serve/fp8bs_streamk_wide.cu). What
runs here:

1. fork/native/tests/host/fp8bs_streamk_check.cpp (host C++) against surogate_fork/fp8bs_streamk.h: the switch values,
   the 512-token threshold, the decomposition model against T98's model of the same heuristic and against known
   answers taken from CUTLASS for Qwen3-8B, and the estimate.
2. With nvcc and CUTLASS found (CUTLASS_DIR, or a build tree's _deps/cutlass-src): fork/native/bench/fp8bs-streamk/
   probe.cu, which runs upstream's launch_blockwise for the fork's exact kernel types and asks CUTLASS v4.6.1's own
   scheduler for the decomposition and workspace of every Qwen3-8B and 4B prompt GEMM: the header must agree on every
   shape, the reduction must be deterministic and the workspace must fit the cap.
3. Source pins: the three hunks in fp8_block_sm120_gemm.cuh (scheduler parameter defaulting to upstream's, the
   fork_run hand-off, the declaration), the dispatch hook in fp8_block_sm120_gemm.cu (after upstream's tile choice,
   Wide and block-scaled only, mode() first so a wrong value is refused at the first call), the twin's run sequence
   (upstream's: can_implement, workspace, initialize, run), the build wiring, the GPU test's ctest entries, the
   ledger, the docs and the card entries.
4. A model of the serve engine's real call order (host check capture_after_warmup) and a pin on that order in
   upstream (eager warm-up chunk, then the prefill graph captures on the same stream).
5. A float64 oracle of the numerics the docs claim: a model of the blockwise accumulation (accum += tmp * scale per
   k-block, FP32) run once over the whole k range (upstream) and once in the pieces CUTLASS's units take for the
   8B's split tiles, added in a fixed order, over about a million outputs a case: every difference lies within the
   FP32 reassociation bound (two BF16 ulps plus 2 * k-blocks * 2^-24 * the sum of |scaled partials|; outputs that
   cancel differ by many BF16 ulps, so no bound in output ulps holds), and the same pieces give the same bits.

The GPU bits and the speed are unverified here: sinfer_fp8bs_streamk_{0,1,force}_test (fork/native/tests/
test-fork-fp8bs-streamk.cpp) and fork/card/experiments.toml (T141-*) are the RTX 5090 checks.
"""

import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[4]
FORK_INCLUDE = REPO / "fork/native/include"
HEADER = FORK_INCLUDE / "surogate_fork/fp8bs_streamk.h"
LAUNCH_H = FORK_INCLUDE / "surogate_fork/fp8bs_streamk_launch.h"
KERNEL_CUH = FORK_INCLUDE / "surogate_fork/fp8bs_streamk_kernel.cuh"
TWIN_CU = REPO / "fork/native/serve/fp8bs_streamk_wide.cu"
HOST_CHECK = REPO / "fork/native/tests/host/fp8bs_streamk_check.cpp"
GPU_TEST = REPO / "fork/native/tests/test-fork-fp8bs-streamk.cpp"
PROBE = REPO / "fork/native/bench/fp8bs-streamk/probe.cu"
RUN_SH = REPO / "fork/native/bench/fp8bs-streamk/run.sh"
FORK_CMAKE = REPO / "fork/native/cmake/fork_native.cmake"
SM120 = REPO / "csrc/src/serve/ops/linear/fp8_block"
GEMM_CUH = SM120 / "fp8_block_sm120_gemm.cuh"
GEMM_CU = SM120 / "fp8_block_sm120_gemm.cu"
LEDGER = REPO / "fork/patches/ledger.toml"
PERFORMANCE = REPO / "fork/docs/performance.md"
SYNC = REPO / "fork/docs/sync.md"
EXPERIMENTS = REPO / "fork/card/experiments.toml"
SWITCH = "SUROGATE_FORK_SERVE_FP8BS_STREAMK"

HOST_CASES = [
    "switch_values",
    "off_is_upstream",
    "min_tokens",
    "shape_guards",
    "heuristic_matches_t98",
    "force_covers_heuristic",
    "qwen3_8b_known",
    "estimate",
    "capture_after_warmup",
    "decline_once",
]


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def code(text: str) -> str:
    """Comments dropped, whitespace collapsed."""
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return " ".join(re.sub(r"//[^\n]*", " ", text).split())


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
    binary = tmp_path_factory.mktemp("fp8bs_streamk") / "check"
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
    binary = tmp_path_factory.mktemp("fp8bs_probe") / "probe"
    # The toolkit's runtime need not be on the loader's path (CUDA_HOME alone finds nvcc).
    libs = [d for d in (nvcc.resolve().parent.parent / n for n in ("lib64", "lib")) if (d / "libcudart.so").exists()]
    rpath = [a for d in libs for a in ("-Xlinker", f"-rpath={d}")]
    # run.sh's command line (the probe compiles upstream's fp8_block_sm120_gemm.cuh, as the serve build does).
    build = subprocess.run(
        [
            str(nvcc),
            "-std=c++20",
            "-O2",
            "--expt-relaxed-constexpr",
            "-gencode",
            "arch=compute_120a,code=sm_120a",
            "-I",
            str(REPO / "csrc/src/serve"),
            "-I",
            str(REPO / "csrc/src/third_party"),
            "-I",
            str(FORK_INCLUDE),
            "-I",
            str(cutlass / "include"),
            "-I",
            str(cutlass / "tools/util/include"),
            str(PROBE),
            "-lcudart",
            *rpath,
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert build.returncode == 0, build.stderr[-4000:]
    return binary


def test_probe_header_matches_cutlass(probe):
    run = subprocess.run([str(probe), "512", "1024", "2048", "4096", "8192"], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    shapes = [line for line in run.stdout.splitlines() if line.startswith("SHAPE ")]
    assert len(shapes) == 2 * 5 * 4 * 2
    for s in shapes:
        assert "header_matches=1" in s and "deterministic=1" in s, s
        # The twin only ever runs where CUTLASS splits (a data-parallel shape keeps upstream's kernel).
        if "takes=1" in s:
            assert "cutlass=stream-k" in s, s
    summary = re.search(r"SUMMARY shapes=(\d+) mismatches=(\d+) unreached=(\d+) max_workspace_bytes=(\d+)", run.stdout)
    assert summary and summary[2] == "0" and summary[3] == "0"
    assert int(summary[4]) <= 32 << 20


# ============================================================================================== source pins
def test_header_hunks_in_the_cuh():
    text = _read(GEMM_CUH)
    assert text.count("fork ledger T141") == 4
    assert (
        "template <bool WithResidual, bool PerRow, class MmaTileShape, class KernelSchedule, bool SwapAB,\n"
        "          class TileScheduler = void> // fork ledger T141" in text
    )
    # GemmUniversal's fourth parameter defaults to void: upstream's instantiations are the same types.
    assert "Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue, TileScheduler>; // fork ledger T141" in text
    launch = code(block(text, "bool launch_blockwise(const Operands& o) {", "\n}\n"))
    hook = "if constexpr (requires { typename Def::ForkStreamK; }) { return Def::fork_run(args, o.stream); }"
    assert launch.count(hook) == 1
    # The hand-off comes after the arguments are built and before upstream's adapter; upstream's lines are intact.
    assert launch.index("typename Gemm::Arguments args{") < launch.index(hook) < launch.index("static thread_local Gemm gemm;")
    for line in (
        "if (gemm.can_implement(args) != cutlass::Status::kSuccess) { return false; }",
        "if (Gemm::get_workspace_size(args) != 0) { return false; }",
        "if (gemm.initialize(args, nullptr, o.stream) != cutlass::Status::kSuccess) { return false; }",
        "return gemm.run(o.stream) == cutlass::Status::kSuccess;",
    ):
        assert line in launch
    assert "bool launch_wide_streamk(const Operands& o, bool residual, bool force);" in text
    # The twin mirrors this Wide definition; a change here must reach fp8bs_streamk_kernel.cuh.
    assert (
        "using Wide = BlockwiseGemm<WithResidual, PerRow, Shape<_128, _128, _128>, Cooperative, false>;" in text
    )


def test_dispatch_hook():
    text = _read(GEMM_CU)
    assert text.count("fork ledger T141") == 2
    assert text.count('#include "surogate_fork/fp8bs_streamk_launch.h" // fork ledger T141') == 1
    entry = code(block(text, "bool sm120_gemm(const std::uint8_t* act_codes", "\n}\n"))
    choose = "const sm120::TileChoice tile = sm120::choose_tile(tokens, n, std::max(1, sm90::hardware().sm_count));"
    mode = "const streamk::Mode streamk_mode = streamk::mode();"
    hook = (
        "if (streamk_mode != streamk::Mode::Off && tile.family == sm120::Family::Wide && !per_row && "
        "streamk::takes(tokens, n, k, sm90::hardware().sm_count, stream) && "
        "sm120::launch_wide_streamk(o, residual, streamk_mode == streamk::Mode::Force)) { return true; }"
    )
    upstream = "if (sm120::run_tile(tile, o, residual, per_row)) { return true; }"
    assert entry.index(choose) < entry.index(mode) < entry.index(hook) < entry.index(upstream)
    # choose_tile itself is upstream's: the switch never changes which family runs.
    choose_body = code(block(text, "TileChoice choose_tile(std::int32_t tokens, std::int32_t n, int sms) {", "\n}\n"))
    assert "streamk" not in choose_body and "fork" not in choose_body


def test_twin_definition_and_run_sequence():
    kernel = code(_read(KERNEL_CUH))
    base = (
        "BlockwiseGemm<WithResidual, false, Shape<_128, _128, _128>, Cooperative, false, cutlass::gemm::StreamKScheduler>"
    )
    assert kernel.count(base) == 2  # the base and its alias
    assert "using ForkStreamK = void;" in kernel
    run = block(kernel, "static bool fork_run(", "return gemm.run(stream) == cutlass::Status::kSuccess; }")
    order = [
        "configure(args);",
        "static thread_local Gemm gemm;",
        "if (gemm.can_implement(args) != cutlass::Status::kSuccess) { return false; }",
        "Gemm::get_workspace_size(args); bytes != 0",
        "workspace = surogate_fork::fp8bs_streamk::workspace(bytes, stream);",
        "if (workspace == nullptr) { return false; }",
        "if (gemm.initialize(args, workspace, stream) != cutlass::Status::kSuccess) { return false; }",
    ]
    positions = [run.index(step) for step in order]
    assert positions == sorted(positions)
    configure = block(kernel, "static void configure(", "}")
    assert "DecompositionMode::StreamK : DecompositionMode::Heuristic" in configure
    assert "args.scheduler.reduction_mode = ReductionMode::Deterministic;" in configure
    for assertion in ("CollectiveMainloop", "CollectiveEpilogue", "GemmKernel"):
        assert f"typename WideStreamK<" in kernel and assertion in kernel
    twin = code(_read(TWIN_CU))
    assert "std::map<cudaStream_t, std::unique_ptr<sinfer::DeviceArena>> by_stream;" in twin
    assert "if (bytes > kWorkspaceBytes) { return nullptr; }" in twin
    # The header's rule decides (host check capture_after_warmup): a held workspace is used under a capture too,
    # a new one only outside a capture; takes() asks it before the shape, so the first eager call allocates.
    assert twin.count("cudaStreamIsCapturing") == 1
    assert "const bool capture = !held && capturing(stream);" in twin
    assert "switch (workspace_step(held, capture, static_cast<int>(state.by_stream.size()))) {" in twin
    takes = block(twin, "bool takes(int tokens, int n, int k, int sm_count, cudaStream_t stream) {", "&& split; }")
    assert "if (!asks_workspace(m, tokens)) { return false; }" in takes
    # The shape is decided first; every call of at least kMinTokens still asks the workspace, split or not.
    assert "const bool split = takes_shape(m, tokens, n, k, sm_count);" in takes
    assert "return stream_workspace(stream, split, tokens, n, k) != nullptr && split;" in takes
    assert "throw std::invalid_argument(std::string(kSwitch)" in twin
    assert "std::fprintf(stderr, kLogFormat, name(m), kWorkspaceBytes >> 20);" in twin


def test_every_decline_is_reported_and_the_card_rejects_it():
    # The on line only says the switch was read. A server whose twin declined (no workspace under a capture, the
    # stream cap, a failed allocation, CUTLASS refusing a split shape) must say so, or a TTFT row cannot tell "no
    # gain" from "never ran".
    header = _read(HEADER)
    twin = code(_read(TWIN_CU))
    report = block(twin, "void report(Decline why, int tokens, int n, int k) {", "} }")
    assert "printed.fetch_or(1u << static_cast<int>(why), std::memory_order_relaxed), why)" in report
    assert "std::fprintf(stderr, kDeclineFormat, reason(why), tokens, n, k);" in report
    workspace = block(twin, "sinfer::DeviceArena* stream_workspace(", "return buffer.get(); }")
    # A capture or the stream cap is a decline only for a call the twin would have split: a shape CUTLASS keeps
    # data-parallel runs upstream's kernel with or without a workspace, and the line must not name it.
    assert "sinfer::DeviceArena* stream_workspace(cudaStream_t stream, bool split, int tokens, int n, int k) {" in twin
    assert "if (split) { report(capture ? Decline::Capture : Decline::Streams, tokens, n, k); } return nullptr;" in workspace
    assert twin.count("report(capture ? Decline::Capture : Decline::Streams") == 1
    assert "stream_workspace(stream, false, 0, 0, 0);" in twin
    assert "if (buffer == nullptr) { report(Decline::Allocation, tokens, n, k); }" in workspace
    launch = block(twin, "bool launch_wide_streamk(", "return ran; }")
    assert "} else { surogate_fork::fp8bs_streamk::report(surogate_fork::fp8bs_streamk::Decline::Twin, o.tokens, o.n, o.k); }" in launch
    fmt = re.search(r'kDeclineFormat =\s*((?:"[^"]*"\s*)+);', header)
    line = "".join(re.findall(r'"([^"]*)"', fmt.group(1))).replace("\\n", "\n")
    line = line.replace("%s", "the workspace allocation failed", 1) % (8192, 4096, 4096)
    card = tomllib.loads(_read(EXPERIMENTS))
    # The serve rows; the GEMM bench row runs the GPU test, which captures on a stream without a workspace on purpose.
    rows = [e for e in card["experiment"] if e.get("topic") == "T141" and e["workload"] != "fp8bs-streamk-bench"]
    assert [e["id"] for e in rows] == ["T141-ttft-p{p}"]
    for e in rows:
        assert any(re.search(p, line) for p in e.get("b_reject", [])), e["id"]
        assert not any(re.search(p, line) for p in e["b_expect"]), e["id"]


def _upstream_picks_wide(tokens, n, sms):
    """choose_tile in fp8_block_sm120_gemm.cu without a forced tile: the Wide (128-token) family or not."""
    if tokens <= 64:
        return False
    row_tiles = (n + 127) // 128
    waves = lambda tiles: (tiles + sms - 1) // sms
    grid = lambda height: row_tiles * ((tokens + height - 1) // height)
    return not (10 * waves(grid(64)) < 14 * waves(grid(128)))


def test_gpu_test_checks_the_twin_census():
    # Without the census a twin that declines a split shape (can_implement, no workspace) passes the GPU test: eager,
    # the work stream's graph and the reference graph would all be upstream's bits.
    launch = code(_read(LAUNCH_H))
    assert "inline std::atomic<std::uint64_t> twin_launches{0};" in launch
    twin = code(_read(TWIN_CU))
    body = block(twin, "bool launch_wide_streamk(const Operands& o, bool residual, bool force) {", "return ran; }")
    assert body.count("twin_launches.fetch_add(1, std::memory_order_relaxed);") == 1
    assert body.index("if (ran) {") < body.index("twin_launches.fetch_add")
    assert twin.count("twin_launches") == 1  # counted only where CUTLASS accepted the twin
    test = code(_read(GPU_TEST))
    assert '#include "surogate_fork/fp8bs_streamk_launch.h"' in test
    run = block(test, "int run(const Case& c,", "return ok ? 0 : 1; }")
    order = [
        "const std::uint64_t census0 = census();",
        "linear();",
        "const std::uint64_t census_eager = census();",
        "graph_run(stream, false);",
        "const std::uint64_t census_graph = census();",
        "graph_run(reference, false);",
        "const std::uint64_t census_reference = census();",
        "const bool twin = split && upstream_picks_wide(c.tokens, c.rows, sms);",
        "const bool census_ok = ran_eager == (twin ? 4u : 0u) && ran_graph == (twin ? 2u : 0u) && ran_reference == 0;",
        "bool ok = census_ok &&",
    ]
    positions = [run.index(step) for step in order]
    assert positions == sorted(positions)
    # The test's copy of choose_tile is upstream's formula.
    upstream = code(block(_read(GEMM_CU), "TileChoice choose_tile(std::int32_t tokens, std::int32_t n, int sms) {", "\n}\n"))
    for line in (
        "if (tokens <= 64) { return {Family::Mid, 64}; }",
        "const std::int64_t row_tiles = (n + 127) / 128;",
        "return 10 * waves(grid(64)) < 14 * waves(grid(128)) ? TileChoice{Family::Mid, 64} : TileChoice{Family::Wide, 128};",
    ):
        assert line in upstream, line
    assert "10 * waves(grid(64)) < 14 * waves(grid(128))" in block(test, "bool upstream_picks_wide(", "int run(")
    # On the RTX 5090's 170 SMs every case of at least 512 tokens takes the Wide tile, so a split case must count.
    cases = re.findall(r'\{"([^"]+)", (\d+), (\d+), (\d+)\}', _read(GPU_TEST))
    assert len(cases) == 10
    for name, rows, _k, tokens in cases:
        if int(tokens) >= 512:
            assert _upstream_picks_wide(int(tokens), int(rows), 170), name


def test_serve_warms_up_eagerly_before_capturing_prefill_graphs():
    # What makes captured prompt chunks run the twin: upstream's prefill graphs (on by default) run one eager chunk
    # on device.stream before they capture every bucket on device_.stream, and replay on the same stream.
    program = _read(REPO / "csrc/src/serve/family/impl/runtime/program_impl.h")
    startup = program[program.index("prefill_graphs.emplace(device,") :]
    warm = startup.index("warm_prefill();")
    assert warm < startup.index("capture_card.precapture_prefill_graphs(effective_chunk);")
    assert "capture_card.prefill_chunk(" in startup[:warm]
    family = _read(REPO / "csrc/src/serve/family/impl/runtime/prefill_graph.h")
    assert "definition.capture(device_.stream, body);" in family
    context = _read(REPO / "csrc/src/serve/family/impl/runtime/text_context_impl.h")
    assert "executable->launch(ctx_.stream);" in context


def test_log_line_and_switch_text():
    header = _read(HEADER)
    assert f'kSwitch = "{SWITCH}"' in header
    assert "fp8 block stream-K (ledger T141): on (%s)" in header
    assert "kMinTokens = 512" in header and "kWorkspaceBytes = std::size_t{32} << 20" in header


def test_build_wiring_and_gpu_entries():
    cmake = _read(FORK_CMAKE)
    attach = block(cmake, "if(TARGET sinfer_fp8_block_sm120 AND SUROGATE_SERVE_FP4_ARCHS)", "endif()")
    assert 'target_sources(sinfer_fp8_block_sm120 PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/serve/fp8bs_streamk_wide.cu")' in attach
    assert 'target_include_directories(sinfer_fp8_block_sm120 PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")' in attach
    gpu = block(cmake, "if(TARGET sinfer_linear_fp8_block_test)", "endforeach()\n    endif()")
    assert '"${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-fp8bs-streamk.cpp"' in gpu
    assert 'foreach(_setting "0;0" "1;1" "force;force")' in gpu
    assert 'ENVIRONMENT "SUROGATE_FORK_SERVE_FP8BS_STREAMK=${_value}"' in gpu
    test = _read(GPU_TEST)
    assert "cudaStreamBeginCapture" in test and "takes_shape(mode, c.tokens, c.rows, c.k, sms)" in test
    for case in ('"8b-o-2048"', '"8b-down-2048"', '"8b-qkv-1024"', '"whole-wave"', '"below-512"'):
        assert case in test
    assert RUN_SH.exists() and "probe.cu" in _read(RUN_SH)


def test_ledger_docs_and_card():
    ledger = tomllib.loads(_read(LEDGER))
    topic = next(t for t in ledger["topic"] if t["id"] == "T141")
    assert SWITCH in topic["switch"]
    assert set(topic["files"]) == {
        "csrc/src/serve/ops/linear/fp8_block/fp8_block_sm120_gemm.cuh",
        "csrc/src/serve/ops/linear/fp8_block/fp8_block_sm120_gemm.cu",
    }
    for path in (HEADER, LAUNCH_H, KERNEL_CUH, TWIN_CU, HOST_CHECK, GPU_TEST, PROBE, RUN_SH, FORK_CMAKE):
        assert str(path.relative_to(REPO)) in topic["fork_files"], path
    assert "fork/patches/tests/native/test_fp8bs_streamk.py" in topic["tests"]
    perf = _read(PERFORMANCE)
    section = block(perf, "## FP8 块缩放 GEMM 的 stream-K（ledger T141）", "\n## ")
    for needle in (SWITCH, "=1", "force", "不逐位相同", "32 MiB", "sinfer_fp8bs_streamk", "T141-"):
        assert needle in section, needle
    assert "| T141 |" in perf
    sync = _read(SYNC)
    assert "### T141 " in sync and SWITCH in block(sync, "### T141 ", "\n### ")
    card = tomllib.loads(_read(EXPERIMENTS))
    ours = [e for e in card["experiment"] if e.get("topic") == "T141"]
    assert ours, "no T141 card experiment"
    for e in ours:
        assert e["b"]["env"].get(SWITCH) in ("1", "force", "{m}")
        assert any("ledger T141" in pattern for pattern in e["b_expect"])
        assert e.get("refute"), e["id"]


# ============================================================================================== float64 oracle
def _e4m3_grid():
    """All finite non-negative E4M3 (fn) values."""
    values = [0.0]
    for e in range(16):
        for m in range(8):
            if e == 15 and m == 7:
                continue  # NaN
            values.append((m / 8.0) * 2.0**-6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7))
    return np.array(sorted(set(values)))


GRID = _e4m3_grid()


def _to_e4m3(x):
    """Round to nearest E4M3 (ties to the even code; saturating), the codes the engine stores."""
    a = np.clip(np.abs(x), 0, 448.0)
    i = np.searchsorted(GRID, a)
    i = np.clip(i, 1, len(GRID) - 1)
    lo, hi = GRID[i - 1], GRID[i]
    pick_hi = (a - lo) > (hi - a)
    tie = (a - lo) == (hi - a)
    pick_hi |= tie & ((i % 2) == 0)
    return np.sign(x) * np.where(pick_hi, hi, lo)


def _bf16(x):
    """float32 -> BF16 round-to-nearest-even, returned as float32 values."""
    bits = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16
    return rounded.astype(np.uint32).view(np.float32)


def _blocks(rng, tokens, rows, kblocks):
    """Per-k-block FP32 partial dots of quantised activations and weights, and the block scales."""
    x = rng.uniform(-3, 3, size=(tokens, kblocks, 128))
    amax = np.abs(x).max(axis=2, keepdims=True)
    sx = amax / 448.0
    xq = _to_e4m3(x / sx)
    wq = _to_e4m3(rng.uniform(-1, 1, size=(rows, kblocks, 128)))
    sw = rng.uniform(0.5, 2.0, size=(kblocks,)) * 0.01  # one 128 x 128 weight block per k-block for these rows
    # The MMA's FP32 sum of 128 exact FP8 products, modelled as the float64 sum rounded once to float32.
    tmp = np.einsum("tbi,rbi->trb", xq, wq).astype(np.float32)
    scale = (sx[:, :, 0][:, None, :] * sw[None, None, :]).astype(np.float32)  # scale_a * scale_b, FP32
    exact = np.einsum("trb,trb->tr", tmp.astype(np.float64), scale.astype(np.float64))
    return tmp, scale, exact


def _accumulate(tmp, scale, start, stop):
    """sm120_mma_tma_blockwise_scaling's rescale: accum += tmp * scale per k-block (one FP32 FMA each)."""
    acc = np.zeros(tmp.shape[:2], dtype=np.float32)
    for b in range(start, stop):
        acc = (acc.astype(np.float64) + tmp[:, :, b].astype(np.float64) * scale[:, :, b].astype(np.float64)).astype(
            np.float32
        )
    return acc


def _pieces(sk_tiles, sk_units, kblocks):
    """The k ranges CUTLASS's units take over the stream-K tiles: sk_tiles * kblocks iterations, the first
    (total % units) units one more; returns, per tile, its ranges in order."""
    total = sk_tiles * kblocks
    base, big = divmod(total, sk_units)
    bounds, at = [], 0
    for u in range(sk_units):
        bounds.append(at)
        at += base + (1 if u < big else 0)
    bounds.append(total)
    tiles = []
    for t in range(sk_tiles):
        lo, hi = t * kblocks, (t + 1) * kblocks
        cuts = sorted({lo, hi} | {b for b in bounds if lo < b < hi})
        tiles.append([(a - lo, b - lo) for a, b in zip(cuts, cuts[1:])])
    return tiles


SPLIT_CASES = [
    ("8b-o-4096", 174, 170, 32),  # the probe's decomposition (host check kKnown)
    ("8b-down-2048", 172, 170, 96),
    ("8b-qkv-1024", 214, 170, 32),
]


def _bf16_ulp(x):
    a = np.maximum(np.abs(x.astype(np.float64)), 1e-30)
    return np.ldexp(1.0, np.floor(np.log2(a)).astype(int) - 7)


def _split_outcome(sk_tiles, sk_units, kblocks, seed, tokens=256, rows=256, tiles=16):
    """Upstream's sequential sum against the pieces of up to `tiles` split tiles, each applied to one block of
    tokens x rows outputs (about a million outputs a case); returns the BF16 outputs and S, the float64 sum over
    k-blocks of |scaled partial|."""
    rng = np.random.default_rng(seed)
    pieces_by_tile = [p for p in _pieces(sk_tiles, sk_units, kblocks) if len(p) > 1][:tiles]
    assert pieces_by_tile, "the decomposition splits some tile"
    x = rng.uniform(-3, 3, size=(tokens, kblocks, 128))
    sx = np.abs(x).max(axis=2, keepdims=True) / 448.0
    xq = _to_e4m3(x / sx)
    wq = _to_e4m3(rng.uniform(-1, 1, size=(rows, kblocks, 128)))
    sw = rng.uniform(0.5, 2.0, size=(kblocks,)) * 0.01
    tmp = np.stack([xq[:, b, :] @ wq[:, b, :].T for b in range(kblocks)], axis=2).astype(np.float32)
    scale = (sx[:, :, 0][:, None, :] * sw[None, None, :]).astype(np.float32)
    abs_sum = np.abs(tmp.astype(np.float64) * scale.astype(np.float64)).sum(axis=2)
    upstream = _bf16(_accumulate(tmp, scale, 0, kblocks))
    results = []
    for pieces in pieces_by_tile:
        partials = [_accumulate(tmp, scale, a, b) for a, b in pieces]
        total = partials[0]
        for p in partials[1:]:  # the deterministic reduction: a fixed order
            total = (total.astype(np.float64) + p.astype(np.float64)).astype(np.float32)
        results.append(_bf16(total))
    return upstream, results, abs_sum


@pytest.mark.parametrize("name,sk_tiles,sk_units,kblocks", SPLIT_CASES)
def test_split_sums_stay_within_the_reassociation_bound(name, sk_tiles, sk_units, kblocks):
    upstream, results, abs_sum = _split_outcome(sk_tiles, sk_units, kblocks, 141 + sk_tiles + kblocks)
    again = _split_outcome(sk_tiles, sk_units, kblocks, 141 + sk_tiles + kblocks)[1]
    assert all(np.array_equal(a, b) for a, b in zip(results, again)), "the same pieces give the same bits"
    mismatches = 0
    for streamk in results:
        diff = np.abs(streamk.astype(np.float64) - upstream.astype(np.float64))
        ulp = _bf16_ulp(np.maximum(np.abs(streamk), np.abs(upstream)))
        # Two orders of one FP32 sum of k-blocks terms differ by at most 2 * kblocks * 2^-24 * sum |term|, and each
        # BF16 rounding adds at most half an ulp: the GPU test's bound (test-fork-fp8bs-streamk.cpp compare()).
        bound = 2.0 * ulp + 2.0 * kblocks * 2.0**-24 * 1.01 * abs_sum
        assert (diff <= bound).all(), (name, float((diff - bound).max()))
        mismatches += int((streamk != upstream).sum())
    share = mismatches / (len(results) * upstream.size)
    assert 0 < share < 0.01, share  # not bit-identical, but most outputs keep their bits


def test_split_sums_can_differ_by_many_bf16_ulps_near_cancellation():
    # A bound in BF16 ulps of the output alone is wrong: an output that cancels to far below its partials carries
    # the partials' FP32 rounding, many of its own ulps. Over the three cases' millions of outputs some do.
    worst = 0.0
    for _, sk_tiles, sk_units, kblocks in SPLIT_CASES:
        upstream, results, abs_sum = _split_outcome(sk_tiles, sk_units, kblocks, 141 + sk_tiles + kblocks)
        for streamk in results:
            diff = np.abs(streamk.astype(np.float64) - upstream.astype(np.float64))
            ulp = _bf16_ulp(np.maximum(np.abs(streamk), np.abs(upstream)))
            worst = max(worst, float((diff / ulp).max()))
    assert worst > 2.0, worst


def test_whole_tiles_keep_upstreams_bits():
    # A tile a unit covers whole (no cut inside it) is accumulated exactly as upstream does.
    rng = np.random.default_rng(7)
    tmp, scale, _ = _blocks(rng, 16, 16, 32)
    whole = _accumulate(tmp, scale, 0, 32)
    assert np.array_equal(_bf16(whole), _bf16(_accumulate(tmp, scale, 0, 32)))
    tiles = _pieces(340, 170, 32)  # two whole tiles a unit
    assert all(len(p) == 1 for p in tiles)
