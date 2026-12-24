"""Ledger topics T121-T123 (cpu_training: the card and the CPU step overlap), runnable without a GPU.

- T121 (SUROGATE_FORK_CPU_GRAD_RESIDENT): block gradients of chosen layers accumulate on the card and reach the host
  once per optimizer step (surogate_fork/cpu_grad_resident.h, fork/native/src/cpu_grad_resident.cu and the DslGradStore
  members in fork/native/src/cpu_grad_store_fork.cpp).
- T122 (SUROGATE_FORK_CPU_STEP_PIPELINE): the CPU AdamW update runs tensor by tensor on a worker thread while the next
  forward is enqueued, each read of a master waiting for its own update (surogate_fork/cpu_step_pipeline.h,
  cpu_step_slot.h).
- T123 (SUROGATE_FORK_CPU_NORM_IN_BACKWARD): the per-tensor squared norms are taken during the last backward
  (surogate_fork/cpu_norm_partials.h).

Two kinds of tests:

- The host checks: fork/native/tests/host/cpu_step_overlap_check.cpp, compiled with the host compiler from the
  production sources (upstream's cpu_adamw.cpp with its own flags; the fork's loops with theirs) against the CUDA
  headers and libcudart (T21's writer is linked because the 8-bit step lives beside it). No GPU is used: T121's
  addition against upstream's and T14's over all 2^32 BF16 operand pairs; T123's sum against cpu_gradient_norm_squared bit for bit; T122's pipelined step
  against a copy of upstream's loop (pinned below) for both codecs, BF16 and FP32 masters, tied and untied heads, 1, 3
  and 4 threads on the reference's thread and on the worker (hidden 192: the qkv and down slots get a team), with a
  reader that checks every master right after its wait, a checkpoint read of the moments, errors while preparing a
  slot, inside a job (also with a reader waiting on the failing job) and on the reading thread, and the destructor of a
  busy pipeline. They need what
  T21's host checks need; without it they are skipped with the reason.
- The protocol check: fork/native/tests/host/cpu_grad_resident_protocol_check.cpp runs the grad store's T121 protocol
  (the functions of cpu_grad_resident.h that DslGradStore's members call; those members only look tensors up and
  forward the requests to CUDA, pinned below) against a model of upstream's host path with the real T13 recorder, and
  is built again against planted mutants of the header, each of which must fail. It needs a C++20 compiler and the
  CUDA headers (cuda_bf16.h), no libcudart.
- Source pins of the upstream call sites and of the upstream loop the reference copies.

The GPU half (the device addition kernel, the copies and the time saved) is unverified here; fork/docs/performance.md
"cpu_training 的 CPU 步与下一步重叠（T121–T123）" gives the 5090 checks and fork/card/experiments.toml the rows.
"""

import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
OPTIMIZER = REPO / "csrc/src/runtime/optimizers/adamw_8bit_optimizer.cpp"
CPU_ADAMW = REPO / "csrc/src/runtime/optimizers/cpu_adamw.cpp"
GS = REPO / "csrc/src/runtime/dsl/dsl_grad_store.cpp"
GS_H = REPO / "csrc/src/runtime/dsl/dsl_grad_store.h"
WM = REPO / "csrc/src/runtime/dsl/dsl_weight_manager.cpp"
FORK_NATIVE = REPO / "fork/native"
HOST_CHECK = FORK_NATIVE / "tests/host/cpu_step_overlap_check.cpp"
PROTOCOL_CHECK = FORK_NATIVE / "tests/host/cpu_grad_resident_protocol_check.cpp"
RESIDENT_H = FORK_NATIVE / "include/surogate_fork/cpu_grad_resident.h"
SLOT_SRC = FORK_NATIVE / "src/cpu_step_slot.cpp"
STORE_SRC = FORK_NATIVE / "src/cpu_grad_store_fork.cpp"
CMAKE = FORK_NATIVE / "cmake/fork_native.cmake"
UTILITIES = REPO / "csrc/src/utilities"

HOST_CHECK_NAMES = [
    "resident_switch_parses_and_refuses_junk",
    "resident_plan_takes_layers_in_order_while_they_fit",
    "resident_bf16_add_equals_upstream_and_t14_for_every_operand_pair",
    "resident_accumulation_over_micro_steps_equals_the_host_path",
    "resident_bytes_per_step_fall_as_counted",
    "norm_switch_parses_and_refuses_junk",
    "norm_partials_register_each_host_buffer_once",
    "norm_partials_combine_equals_upstream_bit_for_bit",
    "pipeline_switch_parses_and_refuses_junk",
    "consumption_rank_orders_embedding_blocks_then_the_rest",
    "pipelined_equals_serial_bf16_master_fp32_moments_untied",
    "pipelined_equals_serial_bf16_master_fp32_moments_tied",
    "pipelined_equals_serial_fp32_master_bf16_grads",
    "pipelined_equals_serial_fp32_master_fp32_grads",
    "pipelined_equals_serial_8bit_state_bf16_master",
    "pipelined_equals_serial_8bit_state_fp32_master",
    "pipelined_equals_serial_with_1_to_4_threads",
    "a_slot_size_error_updates_the_same_prefix_and_throws_upstreams_error",
    "an_unsupported_dtype_updates_the_same_prefix_and_throws_upstreams_error",
    "demand_runs_a_waited_for_job_next_and_counts_it",
    "a_job_error_is_rethrown_once_and_drops_the_rest",
    "a_failing_first_job_releases_a_reader_of_its_master",
    "destroying_a_busy_pipeline_finishes_its_jobs",
    "an_error_on_the_reading_thread_leaves_the_update_complete",
    "wait_master_is_a_no_op_without_pending_jobs",
    "a_master_pending_in_two_pipelines_is_refused",
    # T137
    "embed_split_switch_parses_and_refuses_junk",
    "embed_split_says_why_it_does_nothing",
    "an_on_demand_job_runs_only_when_waited_for",
    "drains_but_deferred_leave_the_deferred_job_running",
    "a_split_takes_ids_until_its_rows_run_then_only_covered_ones",
    "split_embedding_equals_serial_bf16_master",
    "split_embedding_equals_serial_fp32_master_bf16_grads",
    "split_embedding_equals_serial_fp32_master_fp32_grads",
    "split_embedding_equals_serial_with_1_to_4_threads",
    "split_embedding_without_a_forward_waits_for_both_jobs",
    "split_embedding_refuses_a_post_after_its_rest",
    "split_embedding_with_a_failing_later_slot_updates_upstreams_prefix",
    "only_declared_masters_are_split",
    "an_undeclared_master_is_not_split",
]

#: Compiled as the production library compiles them (surogate-common: -O3 -fopenmp, default contraction).
SOURCES = [
    HOST_CHECK,
    FORK_NATIVE / "tests/host/stubs.cpp",
    CPU_ADAMW,
    UTILITIES / "safetensors.cpp",
    UTILITIES / "cu_file_fallback.cpp",
    UTILITIES / "cu_file_common.cpp",
    UTILITIES / "tensor.cpp",
    UTILITIES / "dtype.cpp",
    UTILITIES / "utils.cpp",
    FORK_NATIVE / "src/cpu_adamw_checkpoint.cpp",
    FORK_NATIVE / "src/cpu_step_pipeline.cpp",
    SLOT_SRC,
    FORK_NATIVE / "src/cpu_norm_partials.cpp",
    FORK_NATIVE / "src/cpu_embed_split.cpp",
    FORK_NATIVE / "src/cpu_resident_state.cpp",  # T138: start_step's skip and the containers' hooks
]
#: With cpu_step_kernels.cmake's per-file options.
KERNEL_SOURCES = [FORK_NATIVE / "src/cpu_step_kernels.cpp", FORK_NATIVE / "src/cpu_adamw8bit.cpp"]


def flat(path: Path) -> str:
    return " ".join(path.read_text(encoding="utf-8").split())


def body(path: Path, signature: str) -> str:
    """The brace-balanced body of the first definition matching `signature` (a regex), whitespace collapsed."""
    text = path.read_text(encoding="utf-8")
    match = re.search(signature + r"[^;{]*\{", text)
    assert match, f"{path.relative_to(REPO)}: no definition matching {signature!r}"
    depth, start = 1, match.end()
    for end in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            return " ".join(text[start:end].split())
    raise AssertionError(f"{path.relative_to(REPO)}: unbalanced braces after {signature!r}")


def loop_body(text: str, header: str) -> str:
    """The brace-balanced body of the first `for (...) {` loop starting with `header`, whitespace collapsed."""
    start = text.index(header) + len(header)
    depth = 1
    for end in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            return text[start:end].strip()
    raise AssertionError("unbalanced loop")


# ---------------------------------------------------------------------------------------------------------------
# Host checks


def _cuda_home() -> Path | None:
    for candidate in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if not candidate:
            continue
        root = Path(candidate)
        headers = ("cuda_runtime.h", "cuda_bf16.h", "cuda_fp8.h", "cublas_v2.h", "nvtx3/nvToolsExt.h")
        if all((root / "include" / h).exists() for h in headers) and _cudart_dir(root):
            return root
    return None


def _cudart_dir(root: Path) -> Path | None:
    for lib in ("lib64", "lib", "targets/x86_64-linux/lib"):
        if (root / lib / "libcudart.so").exists():
            return root / lib
    return None


def _header_dirs() -> list[Path] | None:
    roots = [Path(os.environ["FORK_FC_DEPS"])] if os.environ.get("FORK_FC_DEPS") else []
    roots += sorted(REPO.glob("csrc/build*/_deps"))
    for root in roots:
        fmt, json = root / "fmt-src/include", root / "json-src/include"
        if (fmt / "fmt/core.h").exists() and (json / "nlohmann/json.hpp").exists():
            return [fmt, json]
    if Path("/usr/include/fmt/core.h").exists() and Path("/usr/include/nlohmann/json.hpp").exists():
        return []
    return None


#: The host program's stderr lines (filled by host_checks).
HOST_STDERR: list[str] = []


@pytest.fixture(scope="module")
def host_checks(tmp_path_factory) -> dict[str, str]:
    cuda = _cuda_home()
    headers = _header_dirs()
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if cuda is None or headers is None or compiler is None:
        pytest.skip(
            "the T121-T123 host checks need a C++20 compiler with OpenMP, a CUDA toolkit (CUDA_HOME with "
            "cuda_runtime.h, cublas_v2.h, nvtx3 and libcudart.so) and the fmt and nlohmann_json headers "
            f"(FORK_FC_DEPS or csrc/build/_deps); found compiler={compiler}, CUDA_HOME={cuda}, headers={headers}"
        )
    build = tmp_path_factory.mktemp("t121-host")
    flags = ["-std=c++20", "-O3", "-fopenmp", "-DFMT_HEADER_ONLY", f"-I{FORK_NATIVE / 'include'}"]
    flags += [f"-I{REPO / 'csrc/src'}", "-isystem", str(cuda / "include")]
    for directory in headers:
        flags += ["-isystem", str(directory)]
    jobs = [(s, []) for s in SOURCES] + [(s, ["-fno-math-errno", "-ffp-contract=off"]) for s in KERNEL_SOURCES]

    def compile_one(index_job):
        index, (source, extra) = index_job
        obj = build / f"{index:02d}_{source.stem}.o"
        cmd = [compiler, *flags, *extra, "-c", str(source), "-o", str(obj)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        assert result.returncode == 0, f"compiling {source.relative_to(REPO)} failed:\n{result.stderr[-4000:]}"
        return obj

    workers = max(1, min(4, os.cpu_count() or 1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        objects = list(pool.map(compile_one, enumerate(jobs)))
    binary = build / "cpu_step_overlap_check"
    lib = _cudart_dir(cuda)
    link = [compiler, "-fopenmp", *map(str, objects), f"-L{lib}", "-lcudart", f"-Wl,-rpath,{lib}", "-o", str(binary)]
    result = subprocess.run(link, capture_output=True, text=True)
    assert result.returncode == 0, f"linking the host checks failed:\n{result.stderr[-4000:]}"
    env = {k: v for k, v in os.environ.items() if not k.startswith("SUROGATE_FORK_")}
    env["OMP_NUM_THREADS"] = "4"
    result = subprocess.run([str(binary)], capture_output=True, text=True, env=env, timeout=900)
    HOST_STDERR[:] = result.stderr.splitlines()
    outcomes: dict[str, str] = {}
    for line in result.stdout.splitlines():
        if line.startswith("ok "):
            outcomes[line[3:]] = ""
        elif line.startswith("FAIL "):
            name, _, why = line[5:].partition(": ")
            outcomes[name] = why or "failed"
    if "setup" in outcomes:
        pytest.fail(f"the host checks could not set up: {outcomes['setup']}")
    assert result.returncode == sum(1 for why in outcomes.values() if why), (result.stdout, result.stderr)
    return outcomes


def test_the_host_program_runs_exactly_the_listed_checks(host_checks):
    assert list(host_checks) == HOST_CHECK_NAMES


@pytest.mark.parametrize("name", HOST_CHECK_NAMES)
def test_host_check(host_checks, name):
    assert name in host_checks, f"the host program did not run {name}"
    assert host_checks[name] == "", host_checks[name]


def test_the_embed_split_switch_is_never_on_and_silent(host_checks):
    """T137 is on in the host program: its real start_step calls print each reason once, in the order they arise."""
    t137 = [line for line in HOST_STDERR if line.startswith("[surogate fork T137] ")]
    fma = [line for line in t137 if "is ignored" in line]
    if fma:  # a build whose loops do not qualify: that line, once, and nothing else is split or noted
        assert t137 == fma, t137
        return
    eight = [line for line in t137 if "8-bit (T38)" in line]
    undeclared = [line for line in t137 if "no forward gathered an untied embedding" in line]
    split = [line for line in t137 if "embedding update split" in line]
    other = [line for line in t137 if "no slot is a declared embedding table" in line]
    assert len(eight) == 1 and len(undeclared) == 1 and len(split) == 1 and len(other) == 1, t137
    # the T122 checks (no master declared, then the 8-bit ones) run before the first split; the last check steps an
    # undeclared embedding after others were declared
    assert t137.index(undeclared[0]) < t137.index(eight[0]) < t137.index(split[0]) < t137.index(other[0]), t137
    assert len(t137) == 4, t137


def test_the_embed_split_switch_is_checked_at_the_streaming_set_up():
    init = body(STORE_SRC, r"void DslGradStore::fork_init_streaming\(")
    call = "surogate_fork::cpu_embed_split::announce_setup(surogate_fork::cpu_step_pipeline::enabled());"
    # before the multi-GPU return, so every cpu_training run reads the value
    assert init.index(call) < init.index("if (mConfig.num_shards != 1) return;")
    step = body(SLOT_SRC, r"void start_step\(")
    note = (
        "if (first && splits == 0 && cpu_embed_split::enabled()) { cpu_embed_split::say_once(cpu_embed_split::"
        "no_split_note( checkpoint.eight_bit(), cpu_embed_split::loops_qualify(), cpu_embed_split::any_declared())); }"
    )
    assert note in step


# ---------------------------------------------------------------------------------------------------------------
# T121: the grad store's protocol, run as shipped and against planted mutants

PROTOCOL_CHECK_NAMES = [
    "protocol_all_layers_resident_gives_upstreams_host_gradients",
    "protocol_two_layers_resident_gives_upstreams_host_gradients",
    "protocol_budget_bound_gives_upstreams_host_gradients",
    "protocol_nothing_fits_streams_as_upstream",
    "protocol_skips_a_name_without_host_gradient",
    "protocol_plan_inputs_count_every_layer_and_refuse_other_dtypes",
    "protocol_flush_reaches_every_resident_layer",
]

#: One-token changes of cpu_grad_resident.h that the protocol check must reject (old text, new text).
PROTOCOL_MUTANTS = {
    # the last micro-step's D2H reads the slot instead of the accumulator: the host gets one micro-step's gradient
    "last_copy_from_the_slot": ("ops.to_host(e.host, e.acc, e.bytes);", "ops.to_host(e.host, e.slot, e.bytes);"),
    # micro-step 0 adds into the accumulator instead of overwriting it: the sum carries over between steps
    "first_micro_step_adds": ("ops.device_copy(e.acc, e.slot, e.bytes);", "ops.add(e.acc, e.slot, e.nelem, e.bf16);"),
    # T13 is not told that a later copy covers the host buffer: it zeroes bytes upstream does not
    "no_t13_cover": ("ops.cover_host(e.host, e.bytes);", "(void)e;"),
    # an optimizer step that ends before its last micro-step leaves the host gradients stale
    "no_flush": ("        to_host(e.host, e.acc, e.bytes);\n", "        (void)to_host;\n"),
    # FP32 gradients take the BF16 addition
    "every_tensor_bf16": ("static_cast<bool>(is_bf16(g->second))", "true"),
    # the plan counts layer 0 only (the size_t index wraps): every layer looks free, plan_layers takes them all
    "plan_counts_layer_0_only": ("    for (std::size_t l = 0; l < layers; ++l) {", "    for (std::size_t l = 0; l < layers; --l) {"),
    # a gradient of another dtype does not make its layer ineligible
    "plan_ignores_the_dtype": ("if (!supported(it->second)) eligible[l] = false;", "(void)supported;"),
    # the flush of a step without its last micro-step reaches layer 0 only
    "flush_reaches_layer_0_only": ("layer < resident.size() && layer < layer_names.size(); ++layer)",
                                   "layer < resident.size() && layer < layer_names.size(); --layer)"),
}


def _build_protocol_check(build: Path, include_first: Path | None) -> subprocess.CompletedProcess:
    cuda = _cuda_home()
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if cuda is None or compiler is None:
        pytest.skip(f"the T121 protocol check needs a C++20 compiler and the CUDA headers; found {compiler}, {cuda}")
    binary = build / "protocol_check"
    includes = ([f"-I{include_first}"] if include_first else []) + [f"-I{FORK_NATIVE / 'include'}"]
    cmd = [compiler, "-std=c++20", "-O1", *includes, "-isystem", str(cuda / "include"), str(PROTOCOL_CHECK)]
    result = subprocess.run([*cmd, "-o", str(binary)], capture_output=True, text=True)
    assert result.returncode == 0, f"compiling the protocol check failed:\n{result.stderr[-4000:]}"
    return subprocess.run([str(binary)], capture_output=True, text=True, timeout=300)


def test_the_protocol_check_passes_as_shipped(tmp_path):
    result = _build_protocol_check(tmp_path, None)
    lines = result.stdout.splitlines()
    assert [line.split(":")[0][3:] if line.startswith("ok ") else line for line in lines] == PROTOCOL_CHECK_NAMES
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("mutant", sorted(PROTOCOL_MUTANTS))
def test_the_protocol_check_rejects_a_planted_mutant(tmp_path, mutant):
    old, new = PROTOCOL_MUTANTS[mutant]
    text = RESIDENT_H.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"the mutant {mutant} no longer applies: {old!r}"
    shadow = tmp_path / "include" / "surogate_fork"
    shadow.mkdir(parents=True)
    (shadow / "cpu_grad_resident.h").write_text(text.replace(old, new), encoding="utf-8")
    result = _build_protocol_check(tmp_path, tmp_path / "include")
    assert result.returncode > 0 and "FAIL " in result.stdout, f"{mutant} survived:\n{result.stdout}"


# ---------------------------------------------------------------------------------------------------------------
# T122: the upstream loop the reference copies, the fork's branches, the hook


def _statements(code: str) -> list[str]:
    """Statements and branch heads of a C++ snippet, whitespace collapsed (comments dropped)."""
    code = re.sub(r"//[^\n]*", "", code)
    code = " ".join(code.split())
    return [s.strip() for s in re.split(r"[;{}]", code) if s.strip()]


def test_the_reference_is_upstreams_per_slot_loop():
    """reference_step in the host check is upstream's loop body: same statements, same order."""
    upstream = OPTIMIZER.read_text(encoding="utf-8")
    loop = loop_body(upstream, "for (const auto& slot : mImpl->cpu_checkpoint.slots()) {")
    reference = loop_body(HOST_CHECK.read_text(encoding="utf-8"), "for (const auto& slot : checkpoint.slots()) {")
    norm_up = [
        s.replace("model.mWeightManager->get_master", "get_master")
        .replace("model.mGrads->get_cpu_grad", "get_cpu_grad")
        .replace("mImpl->cpu_checkpoint.step_8bit", "checkpoint.step_8bit")
        .replace("mImpl->cpu_checkpoint.eight_bit()", "checkpoint.eight_bit()")
        for s in (re.sub(r"\s+\.", ".", t) for t in _statements(loop))
    ]
    norm_ref = [s.replace("checkpoint.step_8bit(", "checkpoint.step_8bit(") for s in _statements(reference)]
    # a member call broken before its dot by the formatter reads "a .b(": the same call
    norm_up = [re.sub(r"\s+\.", ".", " ".join(s.split())) for s in norm_up]
    norm_ref = [re.sub(r"\s+\.", ".", " ".join(s.split())) for s in norm_ref]
    assert norm_ref == norm_up


def test_prepare_fp32_has_upstreams_branches_and_calls():
    """cpu_step_slot.cpp's prepare_fp32 picks the same function for the same dtypes, with the same arguments."""
    loop = " ".join(
        loop_body(
            OPTIMIZER.read_text(encoding="utf-8"), "for (const auto& slot : mImpl->cpu_checkpoint.slots()) {"
        ).split()
    )
    # the branches live in prepare_fp32_range (T137 runs them over row ranges); prepare_fp32 runs it over [0, n)
    fork = body(SLOT_SRC, r"RangeFn prepare_fp32_range\(")
    assert body(SLOT_SRC, r"std::function<void\(\)> prepare_fp32\(") == (
        "return [range = prepare_fp32_range(name, master, grad, m, v, h), n] { range(0, n); };"
    )
    conditions = [
        "master.DType == ETensorDType::FP32 && grad.DType == ETensorDType::FP32",
        "master.DType == ETensorDType::FP32 && grad.DType == ETensorDType::BF16",
        "master.DType == ETensorDType::BF16",
    ]
    calls = ["cpu_adamw_step(", "cpu_adamw_step_bf16(", "cpu_adamw_step_bf16_param("]
    positions_up = [loop.index(c) for c in conditions]
    positions_fork = [fork.index(c) for c in conditions]
    assert positions_up == sorted(positions_up) and positions_fork == sorted(positions_fork)
    for i, call in enumerate(calls):
        end_up = positions_up[i + 1] if i + 1 < len(positions_up) else len(loop)
        end_fork = positions_fork[i + 1] if i + 1 < len(positions_fork) else len(fork)
        seg_up, seg_fork = loop[positions_up[i] : end_up], fork[positions_fork[i] : end_fork]
        assert f" {call}" in seg_up and f"optimizers::{call}" in seg_fork, call
        # the argument order: master, gradient, m, v, n, lr, beta1, beta2, t, eps, weight decay, grad scale
        assert (
            re.search(r"lr|learning_rate", seg_up)
            and "h.learning_rate, h.beta1, h.beta2, h.t, h.epsilon, h.weight_decay, h.grad_scale" in seg_fork
        )
        assert "learning_rate, beta_1, beta_2, t, epsilon, weight_decay, grad_scale" in seg_up
    assert "unsupported dtype combination for" in loop and "unsupported dtype combination for" in fork
    assert "no longer matches its CPU AdamW slot" in loop
    start = body(SLOT_SRC, r"void start_step\(")
    assert "no longer matches its CPU AdamW slot" in start
    # upstream's order of calls per slot: master, gradient, size check, then the kernel choice
    order = ["master_of(name)", "grad_of(name)", "if (n != slot.n)", "checkpoint.eight_bit()"]
    assert [start.index(o) for o in order] == sorted(start.index(o) for o in order)
    # a throw while preparing runs the prepared slots first
    assert (
        "catch (...) { // Upstream's loop has updated every slot before the one that throws. for (auto& job : "
        "jobs) job.run(); throw; }" in start
    )


def test_the_optimizer_hook():
    streaming = body(OPTIMIZER, r"void AdamW8BitOptimizer::step_cpu_streaming\(")
    hook = (
        "if (surogate_fork::cpu_step_pipeline::enabled() && comm.world_size() == 1 && !stream_is_capturing(stream)) {"
    )
    assert hook in streaming
    # after the norm, the clip factor and the state, before upstream's loop
    assert streaming.index("float grad_scale = token_scale * clip_scale;") < streaming.index(hook)
    assert streaming.index("mImpl->ensure_cpu_streaming_state(model);") < streaming.index(hook)
    assert streaming.index(hook) < streaming.index("for (const auto& slot : mImpl->cpu_checkpoint.slots()) {")
    pipelined = streaming[streaming.index(hook) : streaming.index("// 5. Per-parameter CPU optimizer step")]
    for line in (
        "surogate_fork::cpu_step_pipeline::start_step(",
        "return model.mWeightManager->get_master(name);",
        "return model.mGrads->get_cpu_grad(name);",
        "{learning_rate, beta_1, beta_2, t, epsilon, weight_decay, grad_scale}",
        "model.mWeightManager->invalidate(); model.mWeightManager->sync_work_from_master(stream); "
        "record_event_if_not_capturing(rs.OptimizerDone, stream); return;",
    ):
        assert line in pipelined, line
    # the serial path keeps upstream's tail
    tail = streaming[streaming.index("// 5. Per-parameter CPU optimizer step") :]
    assert "model.mWeightManager->invalidate(); model.mWeightManager->sync_work_from_master(stream);" in tail
    impl = flat(OPTIMIZER)
    member = "std::unique_ptr<surogate_fork::cpu_step_pipeline::UpdatePipeline> fork_pipeline;"
    # joined before the state it writes is destroyed: declared after it
    assert impl.index("CPUAdamWState cpu_state;") < impl.index(member)
    assert impl.index("CpuAdamWCheckpoint cpu_checkpoint;") < impl.index(member)


def test_every_master_access_of_the_weight_manager_waits():
    text = WM.read_text(encoding="utf-8")
    waits = {
        r"Tensor& DslWeightManager::get_master\(": "wait_master(it->second.master.Data)",
        r"void DslWeightManager::synchronize_master\(": "wait_master(entry.master.Data)",
        r"void DslWeightManager::sync_work_from_master\(": "wait_master(entry.master.Data)",
        r"Tensor DslWeightManager::gather_full_master\(": "wait_master(entry.master.Data)",
        # T138: the copy waits on the host for T122's jobs and on its stream for a device-resident update
        r"void DslWeightManager::gather_block\(": "wait_master_for_copy(entry.master.Data, stream)",
        r"void DslWeightManager::iterate_tensors\(": "wait_master(it->second.master.Data)",
    }
    for signature, call in waits.items():
        assert call in body(WM, signature), signature
    gb = body(WM, r"void DslWeightManager::gather_block\(")
    # before the entry's conversion, on every path (sharded, EP slice, plain)
    assert gb.index("wait_master_for_copy(entry.master.Data, stream)") < gb.index("if (entry.master_sharded) {")
    gnb = body(WM, r"void DslWeightManager::gather_non_block\(")
    wait = "capturing ? surogate_fork::cpu_step_pipeline::drain_all() : surogate_fork::cpu_step_pipeline::wait_master(entry->master.Data);"
    assert wait in gnb
    # after T92's skip and the version skip (no master read there), before any conversion
    assert gnb.index("return; }", gnb.index("mForkStaging->holding(")) < gnb.index(wait)
    assert gnb.index(wait) < gnb.index("convert_to_work(entry->master, staging, stream);")
    assert gnb.index(wait) < gnb.index("convert_to_work(entry->master, work, stream);")
    # no other function converts or hands out a master
    assert (
        text.count("convert_to_work(entry.master")
        + text.count("convert_to_work(entry->master")
        + text.count("convert_to_work(local_master")
        == 6
    )


def test_get_waits_whenever_it_hands_out_the_master():
    # cpu_training gives Gemma4's PLI embedding no work copy: the embedding kernel reads the mapped pinned master that
    # get() returns, and gather_non_block never converts it. get() must wait for its update like every other reader.
    for signature in (
        r"(?<!const )Tensor& DslWeightManager::get\(const std::string& name\) ",
        r"const Tensor& DslWeightManager::get\(const std::string& name\) const ",
    ):
        g = body(WM, signature)
        early = (
            "if (it->second.work.Data && it->second.work.Data != it->second.master.Data) { return it->second.work; }"
        )
        assert early in g, signature
        wait = "surogate_fork::cpu_step_pipeline::wait_master(it->second.master.Data);"
        assert (
            g.index(early)
            < g.index(wait)
            < g.index("return it->second.work.Data ? it->second.work : it->second.master;")
        )
        # the master (or a work tensor aliasing it) leaves only after the wait
        assert "return it->second.master;" not in g


def test_the_moments_and_the_host_gradients_wait():
    containers = body(FORK_NATIVE / "src/cpu_adamw_checkpoint.cpp", r"void MomentContainer::iterate_tensors\(")
    assert containers.startswith(
        "// T122: a pipelined CPU update may still be writing the moments; a save or a load "
        "waits for it. cpu_step_pipeline::drain_all();"
    )
    start = body(GS, r"void DslGradStore::start_micro_step\(")
    assert start.startswith(
        "// Fork ledger T122: the pipelined CPU update of the last step reads the host gradients "
        "this micro-step overwrites. // Fork ledger T137: micro-step 0 leaves a deferred embedding remainder running "
        "(offload_non_block_grads waits). if (mStreamGrads) "
        "surogate_fork::cpu_step_pipeline::drain_for_micro_step(micro_step);"
    )


def test_step_8bit_is_prepare_then_run():
    fork = FORK_NATIVE / "src/cpu_adamw_checkpoint.cpp"
    step = body(fork, r"void CpuAdamWCheckpoint::step_8bit\(")
    assert step == "prepare_8bit(slot, master, grad, lr, beta1, beta2, step, eps, weight_decay, grad_scale)();"
    prep = body(fork, r"std::function<void\(\)> CpuAdamWCheckpoint::prepare_8bit\(")
    # the checks before the choice; the returned calls do not throw
    assert prep.index("flash8_state(slot)") < prep.index("does not match its slot") < prep.index("return [")
    for lam in re.findall(r"return \[[^\]]*\] \{([^}]*)\};", prep):
        assert "throw" not in lam


# ---------------------------------------------------------------------------------------------------------------
# T121 and T123: the grad store hooks are the modelled code


def test_grad_store_hooks():
    start = body(GS, r"void DslGradStore::start_micro_step\(")
    assert "mHostOverwrites->begin_step(); fork_begin_step(total_steps);" in start
    assert "mHostOverwrites->zero_rest(); if (micro_step == 1) fork_plan_resident(total_steps);" in start
    alloc = body(GS, r"void DslGradStore::allocate_streaming_buffers\(")
    assert alloc.endswith("fork_init_streaming(); // fork ledgers T121, T123")
    offload = body(GS, r"void DslGradStore::offload_layer_grads\(")
    hook = (
        "if (fork_offload_resident(layer_idx, slot, copy_stream)) { mActiveGradSlot = (mActiveGradSlot + 1) % "
        "kNumGradSlots; return; }"
    )
    assert hook in offload
    # after the compute (and reduce) waits on the copy stream, before upstream's D2H
    assert offload.index("cudaStreamWaitEvent(copy_stream, slot.compute_done, 0)") < offload.index(hook)
    assert offload.index("cudaStreamWaitEvent(copy_stream, slot.reduce_done, 0)") < offload.index(hook)
    assert offload.index(hook) < offload.index("// D2H copy")
    norm = "fork_after_final_host_write(layer_idx, slot, copy_stream); // fork ledger T123"
    assert norm in offload
    assert offload.index("mPendingD2HEvents.push_back(slot.accum_done);") < offload.index(norm)
    wait = body(GS, r"void DslGradStore::wait_all_offloads\(")
    flush = "fork_flush_resident(stream);"
    assert wait.index("CUDA_CHECK(cudaStreamWaitEvent(stream, ev, 0));") < wait.index(flush)
    assert wait.index(flush) < wait.index("CUDA_CHECK(cudaStreamSynchronize(stream));")
    assert wait.index("CUDA_CHECK(cudaStreamSynchronize(stream));") < wait.index("mHostOverwrites->zero_rest();")


def test_resident_members_only_forward_the_shared_protocol():
    # Every decision is in cpu_grad_resident.h (run by the protocol check); the members look tensors up and forward.
    begin = body(STORE_SRC, r"void DslGradStore::fork_begin_step\(")
    assert "rg::begin_step(mForkResidentState, total_steps, !mForkResident.empty()); // T121" in begin
    plan = body(STORE_SRC, r"void DslGradStore::fork_plan_resident\(")
    assert plan.startswith(
        "const auto& mode = surogate_fork::cpu_grad_resident::mode(); if (!rg::should_plan(mForkResidentState, "
        "mode.enabled, mConfig.num_shards, total_steps)) return; mForkResidentState.planned = true;"
    )
    assert "cudaMemGetInfo(&free_bytes, &total_bytes)" in plan
    assert ("rg::layer_plan_inputs( mLayerGradNames, mGrads, [](const Tensor& g) { return g.DType == ETensorDType::BF16 "
            "|| g.DType == ETensorDType::FP32; }, bytes, eligible);") in plan
    assert "surogate_fork::cpu_grad_resident::plan_layers(bytes, eligible, free_bytes, margin, mode.max_layers)" in plan
    assert "aligned_bytes" not in plan  # the counting is layer_plan_inputs' (run by the protocol check)
    # T117's slots, allocated at micro-step 0 down to their own margin, are named when they took memory first
    assert "if (const std::size_t kept = surogate_fork::keep_attention::kept_bytes_total().load(); kept > 0) {" in plan
    entries = body(STORE_SRC, r"std::vector<rg::Entry> resident_entries\(")
    assert entries == (
        "return rg::layer_entries(names, grads, accs, cpu, [](const Tensor& g) { return g.DType == ETensorDType::BF16; });"
    )
    ops = body(STORE_SRC, r"struct CudaOps ")
    for forward in (
        "void device_copy(void* dst, const void* src, std::size_t bytes) { CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, "
        "cudaMemcpyDeviceToDevice, stream)); }",
        "void cover_host(void* host, std::size_t bytes) { cover(host, bytes); }",
        "void add(void* acc, const void* slot, std::size_t nelem, bool bf16) { rg::accumulate(acc, slot, nelem, bf16, "
        "stream); }",
        "void slot_read() { on_slot_read(); }",
        "void to_host(void* host, const void* acc, std::size_t bytes) { CUDA_CHECK(cudaMemcpyAsync(host, acc, bytes, "
        "cudaMemcpyDeviceToHost, stream)); }",
        "void host_written() { on_host_written(); }",
        "void slot_pending() { on_slot_pending(); }",
    ):
        assert forward in ops, forward
    off = body(STORE_SRC, r"bool DslGradStore::fork_offload_resident\(")
    assert (
        "const auto entries = resident_entries(mLayerGradNames[static_cast<std::size_t>(layer_idx)], mGrads, accs, "
        "mCpuGrads);" in off
    )
    for callback in (
        "[&](void* host, std::size_t bytes) { mHostOverwrites->before_copy(host, bytes); }",
        "[&] { CUDA_CHECK(cudaEventRecord(slot.d2h_done, copy_stream)); }",
        "[&] { CUDA_CHECK(cudaEventRecord(slot.accum_done, copy_stream)); mPendingD2HEvents.push_back(slot.accum_done); "
        "fork_after_final_host_write(layer_idx, slot, copy_stream); }",
        "[&] { mPendingD2HEvents.push_back(slot.d2h_done); }",
    ):
        assert callback in off, callback
    assert off.endswith(
        "rg::offload_layer(mForkResidentState, mMicroStep, mIsLastMicroStep, entries, ops); return true;"
    )
    flush = body(STORE_SRC, r"void DslGradStore::fork_flush_resident\(")
    assert flush.startswith("if (!mForkResidentState.flush_pending) return;")
    assert ("const std::vector<rg::Entry> all = rg::all_entries( mLayerGradNames, mGrads, mForkResident, mCpuGrads, "
            "[](const Tensor& g) { return g.DType == ETensorDType::BF16; });") in flush
    assert (
        "rg::flush(mForkResidentState, all, [&](void* host, const void* acc, std::size_t bytes) { "
        "CUDA_CHECK(cudaMemcpyAsync(host, acc, bytes, cudaMemcpyDeviceToHost, stream)); });" in flush
    )
    # no other copy, addition or T13 call in the T121 members
    store = STORE_SRC.read_text(encoding="utf-8")
    assert store.count("cudaMemcpyAsync(") == 3
    assert store.count("rg::accumulate(") == 1
    assert store.count("before_copy(") == 1
    after = body(STORE_SRC, r"void DslGradStore::fork_after_final_host_write\(")
    assert after.startswith("if (!mForkNormPartials || !mIsLastMicroStep) return;")
    assert (
        "cudaLaunchHostFunc(copy_stream, &surogate_fork::cpu_norm_partials::NormPartials::run_layer, payload)" in after
    )
    assert after.endswith(
        "CUDA_CHECK(cudaEventRecord(slot.accum_done, copy_stream)); mPendingD2HEvents.push_back(slot.accum_done);"
    )


def test_the_norm_partials_leave_the_rank_thread_a_cpu():
    # The host function runs during the backward like T14's additions; its sums reach OmpTeam(n) through upstream's
    # cpu_gradient_norm_squared, so the group is set beside the rank thread (omp_team.h) and restored afterwards.
    run = body(FORK_NATIVE / "src/cpu_norm_partials.cpp", r"void NormPartials::run\(int layer\)")
    assert "set_omp_serial_group_beside(mGroup);" in run and "set_omp_serial_group(mGroup)" not in run
    assert run.endswith("detail::omp_thread_serial_group() = previous; detail::omp_thread_beside() = previous_beside;")
    team = flat(FORK_NATIVE / "include/surogate_fork/omp_team.h")
    assert ("explicit OmpTeam(std::size_t n) : OmpTeam(n, detail::omp_thread_serial_group(), "
            "detail::omp_thread_reserved()) {") in team


def test_the_norm_partials_are_built_once_and_only_when_on():
    init = body(STORE_SRC, r"void DslGradStore::fork_init_streaming\(")
    assert ("if (surogate_fork::cpu_norm_partials::should_build(surogate_fork::cpu_norm_partials::enabled(), "
            "mForkNormPartials != nullptr)) {") in init
    assert "cpu_norm_partials::enabled() &&" not in init and "cpu_norm_partials::enabled() ||" not in init


def test_the_norm_hook():
    streaming = body(OPTIMIZER, r"void AdamW8BitOptimizer::step_cpu_streaming\(")
    assert (
        "double norm_sq = fork_partials ? fork_partials->combine(model.mGrads->get_cpu_grads_map(), "
        "model.mGrads->param_names()) : cpu_gradient_norm_squared(model.mGrads->get_cpu_grads_map(), "
        "model.mGrads->param_names());" in streaming
    )
    # what combine() repeats: upstream's visit of the names
    norm = body(CPU_ADAMW, r"double cpu_gradient_norm_squared\(")
    for line in (
        "auto it = cpu_grads.find(name); if (it == cpu_grads.end() || !it->second.Data) continue;",
        "if (seen.count(it->second.Data)) continue; seen.insert(it->second.Data);",
        "total += param_norm;",
    ):
        assert line in norm, line


def test_the_sources_are_built_into_the_library():
    text = CMAKE.read_text(encoding="utf-8")
    for src in (
        "cpu_step_pipeline.cpp",
        "cpu_step_slot.cpp",
        "cpu_norm_partials.cpp",
        "cpu_grad_store_fork.cpp",
        "cpu_grad_resident.cu",
        "cpu_embed_split.cpp",
        "cpu_embed_split.cu",
    ):
        assert f'"${{SUROGATE_FORK_NATIVE_DIR}}/src/{src}"' in text, src


def test_the_kernel_uses_the_shared_addition():
    cu = (FORK_NATIVE / "src/cpu_grad_resident.cu").read_text(encoding="utf-8")
    assert "aw[w] = bf16_add2(aw[w], bw[w]);" in cu
    assert "acc[i] = bf16_add(acc[i], src[i]);" in cu
    assert "__fadd_rn(acc[i], __ldg(src + i))" in cu
    header = (FORK_NATIVE / "include/surogate_fork/cpu_grad_resident.h").read_text(encoding="utf-8")
    assert "__fadd_rn(__uint_as_float(ua), __uint_as_float(ub))" in header


def test_the_model_counts_activation_offload_when_asked():
    # cpu-offload.yaml (the card rows' base) offloads the residual and the saved tensors; --act-bytes adds that flow.
    model = FORK_NATIVE / "bench/cpu-step-overlap/model.py"

    def results(*args):
        out = subprocess.run([sys.executable, "-B", str(model), "--json", *args], capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        return [b for b in json.loads(out.stdout)["results"] if not b.get("sweep")]

    plain, act = results(), results("--act-bytes", "8192")
    assert len(plain) == len(act)
    for a, b in zip(plain, act):
        for ra, rb in zip(a["rows"], b["rows"]):
            assert ra["policy"] == rb["policy"] and rb["step_s"] >= ra["step_s"] - 1e-9
    assert any(rb["step_s"] > ra["step_s"] + 1e-3 for a, b in zip(plain, act) for ra, rb in zip(a["rows"], b["rows"]))


# ---------------------------------------------------------------------------------------------------------------
# T137: the split embedding update's hooks

EXEC_FWD = REPO / "csrc/src/runtime/executor/compiled_ops_execute_forward.cpp"
SPLIT_CU = FORK_NATIVE / "src/cpu_embed_split.cu"
SPLIT_SRC = FORK_NATIVE / "src/cpu_embed_split.cpp"
CONVERT = REPO / "csrc/src/kernels/convert.cu"


def test_the_row_gather_hook_sits_before_t122s_wait():
    gnb = body(WM, r"void DslWeightManager::gather_non_block\(")
    hook = (
        "if (!capturing && mConfig.cpu_training && !mConfig.resident_nonblock && !entry->master_sharded && "
        "name == mEmbeddingName && !is_tied_alias(mLmHeadName) && "
        "surogate_fork::cpu_embed_split::gather_rows(entry->master, entry->work, status.done_event, stream)) { "
        "if (mForkStaging) mForkStaging->forget_work(entry->work.Data); status.fetch_pending = true; "
        "status.is_ready = false; status.version = mVersion; return; }"
    )
    assert hook in gnb
    wait = "capturing ? surogate_fork::cpu_step_pipeline::drain_all()"
    # after T92's skip (which only hits a full gather of this version), before T122's wait and every conversion
    assert gnb.index("return; }", gnb.index("mForkStaging->holding(")) < gnb.index(hook) < gnb.index(wait)


def test_the_weight_manager_takes_its_declaration_back():
    """A probe trainer's (T93, T100) declared embedding address must not split a later trainer's master there."""
    dtor = body(WM, r"DslWeightManager::~DslWeightManager\(")
    hook = (
        "if (const auto* e = find_entry_by_name(mEmbeddingName)) "
        "surogate_fork::cpu_embed_split::undeclare(e->master.Data);"
    )
    assert hook in dtor and dtor.index(hook) < dtor.index("release_cuda_resources();")


def test_the_forward_names_its_token_ids_around_the_gathers():
    fwd = body(EXEC_FWD, r"void CompiledExecutor::gather_forward_non_block_weights\(")
    scope = "const surogate_fork::cpu_embed_split::ForwardIds fork_ids(mExecutionRequest->input_copies);"
    assert scope in fwd
    assert fwd.index("if (!needs_non_block_weight_transfer() || !mExecutionRequest) { return; }") < fwd.index(scope)
    assert fwd.index(scope) < fwd.index("for (const auto& group : mExecutionRequest->gather_before_forward_weight_groups)")
    # the forward's runtime copies are enqueued on MainStream before the forward runs, the gathers on MainStream too
    ge = flat(REPO / "csrc/src/runtime/executor/graph_executor.cpp")
    assert "copy_runtime_inputs(request, rs.MainStream);" in ge


def test_the_host_gradient_writers_wait_for_a_deferred_remainder():
    nb = body(GS, r"void DslGradStore::offload_non_block_grads\(")
    assert nb.startswith(
        "if (!mStreamGrads) return; surogate_fork::cpu_step_pipeline::drain_all(); // fork ledger T137"
    )
    wait = body(GS, r"void DslGradStore::wait_all_offloads\(")
    assert wait.startswith(
        "if (!mStreamGrads) return; surogate_fork::cpu_step_pipeline::drain_all(); // fork ledger T137"
    )
    assert wait.index("drain_all();") < wait.index("mHostOverwrites->zero_rest();")
    # the embedding gradient's only host writers: this copy and T13's recorder (zero_rest, before_copy in the copy)
    bwd = flat(REPO / "csrc/src/runtime/executor/compiled_ops_execute_backward.cpp")
    assert "mGrads.offload_non_block_grads(mRunState.MainStream);" in bwd
    pipe = body(FORK_NATIVE / "src/cpu_step_pipeline.cpp", r"void drain_for_micro_step\(int micro_step\)")
    assert "if (micro_step == 0 && !host_grad_memset_enabled()) { drain_all_but_deferred(); } else { drain_all(); }" in pipe


def test_gather_rows_posts_waits_and_converts_as_upstream():
    g = body(SPLIT_CU, r"bool gather_rows\(")
    order = [
        "if (!enabled()) return false;",
        "declare(master.Data);",
        "if (!cpu_step_pipeline::is_pending(master.Data)) return false;",
        "cudaHostGetDevicePointer(&mapped, master.Data, 0)",
        "if (!post_ids(master.Data, ids->host, ids->n)) return false;",
        "cpu_step_pipeline::wait_master_but_deferred(master.Data);",
        "CUDA_CHECK(cudaStreamWaitEvent(stream, done, 0));",
        "copy_rows_kernel<<<",
        "CUDA_CHECK(cudaEventRecord(done, stream));",
    ]
    assert [g.index(o) for o in order] == sorted(g.index(o) for o in order)
    # every return false comes before the post: a refused path leaves the split untouched
    assert g.rindex("return false;") < g.index("if (!post_ids(") + len("if (!post_ids(master.Data, ids->host, ids->n)) return false;")
    cu = flat(SPLIT_CU)
    assert "dst[j] = static_cast<Dst>(src[j]);" in cu
    assert "target[tid] = static_cast<Dst>(source[tid]);" in flat(CONVERT)


def test_the_rest_job_counts_alone_and_unregisters():
    rest = body(SPLIT_SRC, r"void Split::run_rest\(\)")
    assert rest.startswith("run_rows();")
    assert "const SerialGroupScope alone(nullptr); update_ranges(ranges);" in rest
    assert rest.endswith("unregister_split(this);")
    rows = body(SPLIT_SRC, r"void Split::run_rows\(\)")
    assert "if (mRowsDone || mFixed) return;" in rows and rows.index("mFixed = true;") < rows.index("update_ranges(")
