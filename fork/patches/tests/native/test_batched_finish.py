"""Ledger topic T125 (batched finish of staged prompts at their end), runnable without CUDA.

With SUROGATE_FORK_SERVE_BATCHED_FINISH=1 the executor hands every staged prompt whose last chunk has run to
Program::finish_staged_prompts, which samples the first token of those that qualify in one head pass when at least
two do. The probe compiles the fork header and checks the eligibility rule over every input and the switch, and the
layout of the step's row buffer (configs, positions, tokens, log-probabilities: offsets and size per capacity); the
pins check the premises the batched step relies on (a mixed round never samples, the zero-suffix step is one head
column, the sampler's draw is keyed by seed, position and purpose, not by row) and that the twinned bookkeeping is
still upstream's (digests of the upstream bodies; when one changes, compare the twin in
fork/native/include/surogate_fork/batched_finish_impl.h with it and update the digest). Speed on a GPU and the
tolerance of the tokens are unverified; the 5090 measurement is in fork/docs/performance.md.
"""

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
SERVE = REPO / "csrc/src/serve"
EXECUTOR = SERVE / "runtime/engine/concurrent_executor.h"
PROGRAM = SERVE / "family/impl/runtime/program_impl.h"
PROGRAM_H = SERVE / "family/impl/runtime/program.h"
PREFILL = SERVE / "family/impl/runtime/text_prefill_impl.h"
SAMPLING = SERVE / "api/ops/sampling.h"
RUNTIME_API = SERVE / "api/family/runtime.h"
API_IMPL = SERVE / "family/impl/runtime/api_impl.h"
FORK_INCLUDE = REPO / "fork/native/include"
HEADER = FORK_INCLUDE / "surogate_fork/batched_finish.h"
IMPL = FORK_INCLUDE / "surogate_fork/batched_finish_impl.h"
PROBE = Path(__file__).with_name("batched_finish_probe.cpp")
SWITCH = "SUROGATE_FORK_SERVE_BATCHED_FINISH"

# Digests of the upstream bodies the twin copies (whitespace-normalised), at the 2026-10-23 sync point.
ADVANCE_TAIL_SHA = "d20c935dd1868ab003292ea357c6d9a135a363874fbfd9566401874b83b01fba"
SAMPLE_FROM_HIDDEN_SHA = "a1dee8bbc92df7cd49f2b6b37043bdb2d85ac60c9d4c6220543b923c09f5b1a1"

FIELDS = ("plain_backend", "adapters_enabled", "at_end", "target_only", "vision", "decision", "scores",
          "constraint", "gpu_prefix", "mtp_bridge")


def flat(path: Path) -> str:
    return " ".join(path.read_text(encoding="utf-8").split())


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("no C++ compiler")
    work = tmp_path_factory.mktemp("batched_finish")
    build = subprocess.run([compiler, "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", f"-I{FORK_INCLUDE}",
                            str(PROBE), "-o", str(work / "probe")], capture_output=True, text=True, timeout=180)
    assert build.returncode == 0, build.stderr[-3000:]

    def run(*args, switch=None):
        env = {k: v for k, v in os.environ.items() if k != SWITCH}
        if switch is not None:
            env[SWITCH] = switch
        return subprocess.run([str(work / "probe"), *args], env=env, capture_output=True, text=True, timeout=60,
                              check=False)

    return run


def test_host_half_against_oracles(probe):
    # candidate_of over the request fields, select_lanes against a brute force, the gather (hidden columns,
    # configs, positions) executed on host buffers for shuffled lanes, and the row-to-result mapping.
    result = probe()
    assert result.returncode == 0 and result.stdout.strip().endswith("failures 0"), result.stdout[-3000:]


def test_eligibility_is_the_plain_case_only(probe):
    lines = probe("eligible").stdout.splitlines()
    rows = [tuple(map(int, line.split())) for line in lines if not line.startswith("saved")]
    assert len(rows) == 1 << 10
    for bits, ok in rows:
        values = dict(zip(FIELDS, ((bits >> i) & 1 for i in range(10))))
        expected = values["plain_backend"] and values["at_end"] and not any(
            values[k] for k in FIELDS if k not in ("plain_backend", "at_end"))
        assert ok == int(bool(expected)), values
    assert lines[-1] == "saved 0 0 63"


@pytest.mark.parametrize("value,expected", [(None, "0"), ("", "0"), ("0", "0"), ("true", "0"), ("1", "1")])
def test_switch(probe, value, expected):
    assert probe("switch", switch=value).stdout.strip() == expected


def digest(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def test_twinned_upstream_bodies_unchanged():
    program = PROGRAM.read_text(encoding="utf-8")
    body = program[program.index("ProgramImplCore::advance_prefill(SequenceState"):
                   program.index("runtime::RoundHandle\nProgramImplCore::launch_ordinary_round")]
    tail = body[body.index("const auto pre_sync = Clock::now();"):]
    tail = tail[: tail.index("request.lifecycle = Lifecycle::Pending;")]
    assert digest(tail) == ADVANCE_TAIL_SHA, "advance_prefill's tail changed: compare the twin, then update"
    prefill = PREFILL.read_text(encoding="utf-8")
    start = prefill.index("void sample_from_hidden(PrefillContext& state")
    assert digest(prefill[start: prefill.index("\n}\n", start)]) == SAMPLE_FROM_HIDDEN_SHA, \
        "sample_from_hidden changed: compare the batched device half, then update"


def test_twin_covers_the_plain_tail():
    twin = flat(IMPL)
    for statement in (
        "sequence.ledger.push_back(token[0]);",
        "sequence.prefix_identity.append_generated(1, sequence.rope_delta);",
        "sequence.text_kv_valid = prompt_tokens;",
        "sequence.tail_hidden_valid = true;",
        "request.timings.prefill_seconds = std::max(0.0, staged.elapsed_seconds - vision_seconds);",
        "sequence.rewrite_checkpoint = RewriteCheckpoint{ .valid = true, .kind = rewrite_checkpoint_capture->kind, .frontier = frontier};",
        "staged.prompt.release_all_media_payloads();",
        "request.prefill.reset();",
        "request.prompt_tokens = prompt_tokens - request.resumed_tokens;",
        "request.lifecycle = Lifecycle::Pending;",
        "validate_licensed_tokens(std::span<const TokenId>(batched_finish_host_tokens));",
    ):
        assert statement in twin, statement
    upstream = flat(PROGRAM)
    for statement in (
        "sequence.prefix_identity.append_generated(1, sequence.rope_delta);",
        "staged.prompt.release_all_media_payloads();",
        "request.prompt_tokens = prompt_tokens - request.resumed_tokens;",
    ):
        assert statement in upstream, statement
    # The device half: the head over the gathered columns, the sampler with per-row configs, one sync.
    assert "card.logits_from_hidden(hidden, logits);" in twin
    assert ("ops::sample(logits, tokens, model.geometry.token_domain, configs, positions, ops::kSamplePurposePrefill, "
            "work, device.stream);") in twin
    assert "ops::sampled_logprob(logits, tokens, logprobs, model.geometry.token_domain, configs, device.stream);" in twin
    assert twin.count("device.synchronize();") == 2  # the batch, and the error path


def test_program_calls_the_tested_host_half():
    # The probe checks these header functions; the program must use them, with these arguments, and nothing else
    # for the lane choice, the gather and the results.
    twin = flat(IMPL)
    eligible = twin[twin.index("bool ProgramImplCore::batched_finish_eligible("):]
    eligible = eligible[: eligible.index("std::size_t ProgramImplCore::finish_staged_prompts(")]
    for statement in (
        "if (request.lifecycle != Lifecycle::Prefilling || !request.prefill) { return false; }",
        "const bool plain_backend = speculative_backend == SpeculativeBackend::None && !pipeline_stage() && "
        "stage_holds_head() && io.ordinary.has_value();",
        "surogate_fork::batched_finish::candidate_of( request, sequence, plain_backend, ops::lora_enabled(), "
        "MtpBridgeMode::None);",
        "return surogate_fork::batched_finish::eligible(c);",
    ):
        assert statement in eligible, statement
    body = twin[twin.index("std::size_t ProgramImplCore::finish_staged_prompts("):]
    for statement in (
        "surogate_fork::batched_finish::select_lanes( lanes, capacity, [&](std::uint32_t lane) { return "
        "batched_finish_eligible(lane); }, finished); if (finished.empty()) { return 0; }",
        "return surogate_fork::batched_finish::LaneRow{.tail_hidden = sequence.tail_hidden.data, "
        ".tail_bytes = sequence.tail_hidden.bytes(), .prompt_tokens = requests[lane].prefill->prompt_tokens};",
        "hidden.data, static_cast<std::size_t>(hidden.nb[1]), hidden.slice(1, 0, 1).bytes(), sampling_config.data, "
        "static_cast<std::size_t>(sampling_config.nb[1]), configs, kConfig, batched_finish_copies, "
        "batched_finish_host_positions);",
        "for (const surogate_fork::batched_finish::Copy& copy : batched_finish_copies) { CUDA_CHECK(cudaMemcpyAsync("
        "copy.dst, copy.src, copy.bytes, cudaMemcpyDeviceToDevice, device.stream)); }",
        "CUDA_CHECK(cudaMemcpyAsync(positions_ptr, batched_finish_host_positions.data(), finished.size() * "
        "sizeof(std::int32_t), cudaMemcpyHostToDevice, device.stream));",
        "surogate_fork::batched_finish::for_each_result( std::span<const std::uint32_t>(finished), "
        "std::span<const TokenId>(batched_finish_host_tokens), std::span<const float>(batched_finish_host_logprobs), "
        "[&](std::size_t, std::uint32_t lane, std::span<const TokenId> token, std::span<const float> logprob) {",
        ".round = runtime::GeneratedRound{.tokens = token, .logprobs = logprob},",
    ):
        assert statement in body, statement
    # The row buffer: allocated and sliced by the layout the probe checks (layout_tests), nothing hand-computed.
    for statement in (
        "const surogate_fork::batched_finish::RowLayout layout = surogate_fork::batched_finish::row_layout(capacity, "
        "kConfig); if (surogate_fork::batched_finish::rows_need_allocation(static_cast<bool>(batched_finish_rows), "
        "batched_finish_row_capacity, capacity)) { void* memory = nullptr; if (cudaMalloc(&memory, layout.bytes) "
        "!= cudaSuccess) {",
        "batched_finish_row_capacity = capacity;",
        "auto* configs = reinterpret_cast<ops::SamplingConfig*>(base + layout.configs);",
        "auto* positions_ptr = reinterpret_cast<std::int32_t*>(base + layout.positions);",
        "auto* tokens_ptr = reinterpret_cast<std::int32_t*>(base + layout.tokens);",
        "auto* logprob_ptr = reinterpret_cast<float*>(base + layout.logprobs);",
        # the copies back read n rows of each region
        "CUDA_CHECK(cudaMemcpyAsync(batched_finish_host_tokens.data(), tokens_ptr, finished.size() * sizeof(TokenId), "
        "cudaMemcpyDeviceToHost, device.stream));",
        "CUDA_CHECK(cudaMemcpyAsync(batched_finish_host_logprobs.data(), logprob_ptr, finished.size() * sizeof(float), "
        "cudaMemcpyDeviceToHost, device.stream));",
        "batched_finish_host_tokens.resize(finished.size()); batched_finish_host_logprobs.resize(finished.size());",
    ):
        assert statement in body, statement
    assert "capacity *" not in body.replace("finished.size() *", "") and "* capacity" not in body
    # The gathered rows feed the head, the sampler and the copies back, n of them.
    assert "Tensor hidden = io.ordinary->hidden.slice(1, 0, n);" in body
    assert "Tensor logits = io.ordinary->logits.slice(1, 0, n);" in body
    assert "Tensor positions(positions_ptr, DType::I32, {n});" in body
    assert "const auto n = static_cast<std::int32_t>(finished.size());" in body
    # No second path: no hand-written gather or per-row result left in the program.
    assert "batched_finish_host_tokens[row]" not in body and "sampling_config.slice(" not in body


def test_premises():
    program = flat(PROGRAM)
    # A mixed round never samples a prompt: every segment is staged without a finalizer.
    launch = program[program.index("ProgramImplCore::launch_mixed_round("):]
    assert ".finalize = false," in launch[: launch.index("runtime::MixedRoundResult ProgramImplCore::consume_mixed_round(")]
    # The one-prompt step: the head over one column, then the sampler and the log-probability.
    prefill = flat(PREFILL)
    assert "Tensor logits = state.execution.io.logits.slice(1, 0, 1);" in prefill
    assert "card.logits_from_hidden(hidden, logits);" in prefill
    # The draw of a row does not depend on its index in the batch.
    sampling = flat(SAMPLING)
    sampling = sampling.replace(" * ", " ")
    assert ("Row b uses counter-based RNG key (configs[b].seed,logical_positions[b],purpose), without mutable RNG "
            "state or dependence on the compact row index.") in sampling
    # The per-lane config column the batch gathers.
    assert ("static_cast<const ops::SamplingConfig*>( sampling_config.slice(1, static_cast<std::int32_t>(sequence.lane), "
            "1).data),") in program


def test_hooks():
    executor = flat(EXECUTOR)
    assert '#include "surogate_fork/batched_finish.h" // ledger T125' in executor
    assert "if (!finish_staged_together()) { run_prefill_step(*finishing); } // ledger T125" in executor
    assert executor.count("finish_staged_together()") == 2  # the call and the definition
    assert "if (owner != nullptr && !owner->decode_ready && owner->prefill_remaining == 0) {" in executor
    assert "static constexpr bool kBatchedFinishCapable = !kPipelined && requires(" in executor
    assert '#include "surogate_fork/batched_finish_impl.h" // ledger T125' in flat(PROGRAM)
    assert "std::size_t finish_staged_prompts(std::span<const std::uint32_t> lanes, std::vector<std::uint32_t>& finished," in flat(PROGRAM_H)
    assert "std::size_t finish_staged_prompts(std::span<const std::uint32_t> lanes, std::vector<std::uint32_t>& finished," in flat(RUNTIME_API)
    assert "return impl_->finish_staged_prompts(lanes, finished, results); // ledger T125" in flat(API_IMPL)
    # Off is upstream: the program returns 0 before touching anything.
    twin = flat(IMPL)
    body = twin[twin.index("std::size_t ProgramImplCore::finish_staged_prompts("):]
    assert body.index("if (!surogate_fork::batched_finish::enabled() || !io.ordinary.has_value()) { return 0; }") < \
        body.index("cudaMemcpyAsync")
