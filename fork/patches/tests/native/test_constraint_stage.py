"""Ledger topic T43 (grammar masks filled by a thread pool and uploaded from one pinned arena), runnable without a GPU.

Upstream's ProgramImplCore::update_constraint (csrc/src/serve/family/impl/runtime/program_impl.h) runs, for every
constrained row of a decode round and one row after another on the worker thread, the grammar matcher's accept and
fill, then one pageable cudaMemcpyAsync of the row's bitmask. SUROGATE_SERVE_CONSTRAINT_THREADS=N (N >= 1) stages
the whole round first (ProgramImplCore::stage_constraint_masks, fork/native/include/surogate_fork/constraint_stage.h):
accept and fill on N threads into a pinned arena laid out like the device bitmask tensor, one copy per run of
consecutive lanes, and update_constraint takes the staged device row.

What runs here:

1. fork/native/tests/host/constraint_stage_check.cpp: the two fork headers as production includes them, with
   upstream's csrc/src/serve/core/host_worker_pool.cpp, the CUDA runtime calls replaced by recording stubs (a copy is
   performed only when the stream drains). Over 200 rounds of random lane sets it compares the device bitmask rows
   and sampling pointers with an emulation of upstream's loop, counts copies and bytes, and checks consume(),
   exceptions, the switch parsing and that the pool runs on several threads. Needs a C++20 compiler and the CUDA
   headers (CUDA_HOME, CUDA_PATH or /usr/local/cuda with cuda_runtime.h); skipped without them.
2. Source pins: the engine's four per-row staging loops are each preceded by the staging call under the loop's own
   condition, update_constraint consumes before upstream's code, the engine builds the stage only for N >= 1, and
   fork_native.cmake gives sinfer_engine (the only target compiling program.h) the fork include root.

The host time of real grammars, serial against the pool, is measured by fork/native/bench/constraint-fill/run.sh;
the GPU side (fewer copies, TPOT) is unverified here: fork/docs/performance.md gives the RTX 5090 measurement.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
SERVE = REPO / "csrc/src/serve"
PROGRAM = SERVE / "family/impl/runtime/program.h"
PROGRAM_IMPL = SERVE / "family/impl/runtime/program_impl.h"
INCLUDE = REPO / "fork/native/include"
HOST_CHECK = REPO / "fork/native/tests/host/constraint_stage_check.cpp"

HOST_CHECK_NAMES = [
    "switch_parses_0_to_64_and_refuses_the_rest",
    "lane_runs_groups_consecutive_lanes_only",
    "pool_runs_every_row_exactly_once",
    "pool_uses_more_than_one_thread",
    "pool_rethrows_the_lowest_row_after_all_rows_ran",
    "one_thread_runs_on_the_caller",
    "device_bitmask_rows_bit_identical_to_upstream",
    "sampling_pointers_equal_upstream",
    "rows_not_filled_this_round_keep_their_bytes",
    "one_copy_per_run_of_consecutive_lanes",
    "upstream_copies_one_per_constrained_row",
    "stage_waits_for_the_previous_upload_before_refilling_the_arena",
    "consume_matches_state_and_ledger_once",
    "failing_row_throws_and_uploads_nothing",
]


def collapse(text: str) -> str:
    return " ".join(text.split())


def _cuda_include() -> Path | None:
    for candidate in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if candidate and (Path(candidate) / "include/cuda_runtime.h").exists():
            return Path(candidate) / "include"
    return None


@pytest.fixture(scope="module")
def host_checks(tmp_path_factory) -> dict[str, str]:
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    cuda = _cuda_include()
    if compiler is None or cuda is None:
        pytest.skip(
            "the T43 host check needs a C++20 compiler and the CUDA headers (CUDA_HOME, CUDA_PATH or /usr/local/cuda "
            f"with include/cuda_runtime.h); found compiler={compiler}, CUDA include={cuda}"
        )
    build = tmp_path_factory.mktemp("t43-host")
    binary = build / "constraint_stage_check"
    cmd = [
        compiler,
        "-std=c++20",
        "-O1",
        "-pthread",
        f"-I{INCLUDE}",
        f"-I{SERVE}",
        "-isystem",
        str(cuda),
        str(HOST_CHECK),
        str(SERVE / "core/host_worker_pool.cpp"),
        "-o",
        str(binary),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"compiling the host check failed:\n{result.stderr[-4000:]}"
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=110)
    outcomes: dict[str, str] = {}
    for line in result.stdout.splitlines():
        kind, _, rest = line.partition(" ")
        name, _, detail = rest.partition(" ")
        if kind == "PASS":
            outcomes[name] = ""
        elif kind == "FAIL":
            outcomes[name] = detail or "failed"
    assert result.stdout.rstrip().endswith(f"DONE {sum(1 for v in outcomes.values() if not v)}/{len(outcomes)}"), (
        result.stdout[-4000:],
        result.stderr[-4000:],
    )
    return outcomes


def test_the_host_check_runs_exactly_the_listed_checks(host_checks):
    assert list(host_checks) == HOST_CHECK_NAMES


@pytest.mark.parametrize("name", HOST_CHECK_NAMES)
def test_host_check(host_checks, name):
    assert name in host_checks, f"the host check did not run {name}"
    assert host_checks[name] == "", host_checks[name]


# ============================================================================================ call sites
def _impl() -> str:
    return collapse(PROGRAM_IMPL.read_text(encoding="utf-8"))


def test_every_staged_sampling_loop_is_staged_first():
    """Each loop that calls staged_sampling (the caller of update_constraint) is preceded by the staging call."""
    text = PROGRAM_IMPL.read_text(encoding="utf-8")
    calls = [m.start() for m in re.finditer(r"= staged_sampling\(request, sequence\);", text)]
    assert len(calls) == 4, "upstream added or removed a staged_sampling call: stage it too (fork/docs/sync.md, T43)"
    for call in calls:
        loop = text.rfind("for (std::size_t row = 0;", 0, call)
        before = collapse(text[text.rfind("\n", 0, text.rfind("\n", 0, loop)) : loop])
        assert "stage_constraint_masks(lanes);" in before and before.endswith("// ledger T43"), collapse(
            text[loop - 300 : loop + 120]
        )
        header = text[loop : text.index("\n", loop)]
        if "!speculative_decode" in header:  # the mixed round runs its loop only without speculative decode
            assert "if (!speculative_decode) { stage_constraint_masks(lanes); } // ledger T43" in before
    assert _impl().count("stage_constraint_masks(lanes);") == 4


def test_update_constraint_consumes_before_upstreams_code():
    impl = _impl()
    start = impl.index(
        "void ProgramImplCore::update_constraint(const SequenceState& sequence, RequestControl& request) const {"
    )
    body = impl[start : impl.index("void ProgramImplCore::install_sampling(", start)]
    consume = (
        "if (const std::int32_t* staged = constraint_stage ? constraint_stage->consume(sequence.lane, // ledger T43 "
        "request.constraint.get(), sequence.ledger.size()) : nullptr) { request.sampling_host.token_bitmask = staged; "
        "return; }"
    )
    assert body.index("if (!request.constraint) { return; }") < body.index(consume)
    upstream = (
        "while (request.constraint_frontier < sequence.ledger.size()) { "
        "request.constraint->accept(sequence.ledger[request.constraint_frontier++]); } "
        "request.token_bitmask_host.resize((cfg.token_domain + 31) / 32); "
        "request.constraint->fill(request.token_bitmask_host); "
        "Tensor mask = token_bitmask.slice(1, static_cast<std::int32_t>(sequence.lane), 1); "
        "CUDA_CHECK(cudaMemcpyAsync(mask.data, request.token_bitmask_host.data(), mask.bytes(), "
        "cudaMemcpyHostToDevice, device.stream)); "
        "request.sampling_host.token_bitmask = static_cast<const std::int32_t*>(mask.data); }"
    )
    assert body.index(consume) < body.index(upstream)


def test_the_staging_fill_is_upstreams_accept_and_fill():
    impl = _impl()
    start = impl.index("void ProgramImplCore::stage_constraint_masks(std::span<const std::uint32_t> lanes) {")
    body = impl[start : impl.index("static_cast<std::int32_t*>(token_bitmask.data), device.stream); }", start)]
    assert "if (!constraint_stage) { return; }" in body
    assert (
        "while (request.constraint_frontier < sequence.ledger.size()) { "
        "request.constraint->accept(sequence.ledger[request.constraint_frontier++]); } "
        "request.constraint->fill(mask);"
    ) in body
    assert "return requests[lanes[row]].constraint ? std::int64_t{sequences[lanes[row]].lane} : -1;" in body
    assert "return requests[lanes[row]].constraint.get();" in body
    assert "return sequences[lanes[row]].ledger.size();" in body


def test_the_engine_builds_the_stage_only_when_the_switch_asks():
    impl = _impl()
    build = (
        "token_bitmask = plan.persistent.token_bitmask.bind(backing); "
        "if (const std::uint32_t threads = surogate_fork::constraint::fill_threads(); threads > 0) { // ledger T43 "
        "constraint_stage = std::make_unique<surogate_fork::constraint::ConstraintMaskStage>( threads, "
        "static_cast<std::uint32_t>(token_bitmask.ne[1]), static_cast<std::size_t>(token_bitmask.ne[0])); }"
    )
    assert build in impl
    # the device tensor is [words, lanes]: words contiguous per lane, as the stage's arena and copies assume
    layouts = collapse((SERVE / "family/impl/runtime/layouts_impl.h").read_text(encoding="utf-8"))
    assert (
        "out.token_bitmask = add_tensor(builder, DType::I32, {(plan.geometry.token_domain + 31) / 32, "
        'static_cast<std::int32_t>(plan.max_concurrency)}, "sampling allowed tokens");'
    ) in layouts
    program = collapse(PROGRAM.read_text(encoding="utf-8"))
    assert '#include "surogate_fork/constraint_stage.h" // ledger T43' in program
    assert "std::unique_ptr<surogate_fork::constraint::ConstraintMaskStage> constraint_stage; // ledger T43" in program
    assert "void stage_constraint_masks(std::span<const std::uint32_t> lanes); // ledger T43" in program


def test_only_sinfer_engine_compiles_program_h_and_it_has_the_fork_include_root():
    users = []
    for path in (REPO / "csrc/src").rglob("*"):
        if path.suffix in (".cpp", ".cu") and re.search(
            r'#include "family/impl/runtime/(program|program_impl|instantiate|api_impl)\.h"',
            path.read_text(errors="ignore"),
        ):
            users.append(path.relative_to(REPO).as_posix())
    assert users and all(re.fullmatch(r"csrc/src/serve/targets/[a-z0-9_]+/impl/variant\.cpp", u) for u in users), users
    for user in users:
        target_dir = REPO / Path(user).parent.parent
        assert "target_sources(sinfer_engine PRIVATE" in (target_dir / "CMakeLists.txt").read_text(encoding="utf-8")
    cmake = collapse((REPO / "fork/native/cmake/fork_native.cmake").read_text(encoding="utf-8"))
    assert (
        'if(TARGET sinfer_engine) target_include_directories(sinfer_engine PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include") endif()'
        in cmake
    )


def test_the_documented_switch_is_the_built_one():
    header = collapse((INCLUDE / "surogate_fork/constraint_fill.h").read_text(encoding="utf-8"))
    assert 'parse_fill_threads(std::getenv("SUROGATE_SERVE_CONSTRAINT_THREADS"))' in header
    assert "SUROGATE_SERVE_CONSTRAINT_THREADS" in (REPO / "fork/docs/performance.md").read_text(encoding="utf-8")
    assert "SUROGATE_SERVE_CONSTRAINT_THREADS" in (REPO / "fork/patches/ledger.toml").read_text(encoding="utf-8")
