"""Ledger topic T86 (prompt-only packed prefill rounds on an MTP engine), runnable without CUDA.

With SUROGATE_FORK_SERVE_MTP_PACKED_PREFILL=1 the executor's prompt-only packing (PATCHES.md #95) also runs on an
MTP engine: with no lane decoding, two or more staged prompts share one zero-lane mixed round instead of taking a
run_prefill_step each. The probe compiles readout_policy.h's can_pack_prefill_only as it stands, beside the
upstream body it replaced (kept here as the oracle), and checks every input: with pack_mtp false (and by default)
it is upstream's function; with pack_mtp true it differs only for an MTP engine, which then packs exactly when no
lane decodes. The fork header's switch is read for "1" only. The pins check the executor's call, the staging that
gives an MTP engine several staged prompts, and the program premises the packed round relies on: the zero-lane
mixed round accepts MTP prompts, gives each segment its own head view, KV row and shifted ids, and leaves the
decode-row work out when there are no rows. Speed (TTFT) and the head's KV on a GPU are unverified; the 5090
measurement is in fork/docs/performance.md.
"""

import itertools
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
SERVE = REPO / "csrc/src/serve"
POLICY = SERVE / "runtime/generation/readout_policy.h"
EXECUTOR = SERVE / "runtime/engine/concurrent_executor.h"
PROGRAM = SERVE / "family/impl/runtime/program_impl.h"
FORK_INCLUDE = REPO / "fork/native/include"
FORK_HEADER = FORK_INCLUDE / "surogate_fork/mtp_packed_prefill.h"
CMAKE = REPO / "fork/native/cmake/fork_native.cmake"
SWITCH = "SUROGATE_FORK_SERVE_MTP_PACKED_PREFILL"
STAGE_TOGETHER = "SUROGATE_SERVE_MTP_STAGE_TOGETHER"


def definition(path: Path, signature: str) -> str:
    text = path.read_text(encoding="utf-8")
    match = re.search(signature, text)
    assert match, f"{path.relative_to(REPO)}: no definition matching {signature!r}"
    depth = 0
    for end in range(text.index("{", match.end()), len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            return text[match.start() : end + 1]
    raise AssertionError("unbalanced braces")


# Upstream's function at the 2026-10-23 sync point, the oracle for pack_mtp = false.
UPSTREAM = r"""
inline bool upstream_can_pack_prefill_only(SpeculativeBackend backend, bool candidate_readout,
                                           bool pack_dflash, bool have_decoders,
                                           bool previous_unit_was_decode) noexcept {
    const bool bypass = backend == SpeculativeBackend::DFlash && candidate_readout;
    const bool enabled = backend == SpeculativeBackend::None || bypass ||
                         (backend == SpeculativeBackend::DFlash && pack_dflash);
    return enabled && (!have_decoders || (bypass && previous_unit_was_decode));
}
"""

MAIN = r"""
int main(int argc, char** argv) {
    if (argc > 1) {
        std::printf("%d\n", int(surogate_fork::mtp_packed_prefill::enabled()));
        return 0;
    }
    using B = SpeculativeBackend;
    for (B backend : {B::None, B::Mtp, B::DFlash})
    for (int bits = 0; bits < 16; ++bits) {
        const bool c = bits & 1, d = bits & 2, h = bits & 4, p = bits & 8;
        std::printf("%d %d %d %d %d %d %d %d %d\n", int(backend), c, d, h, p,
                    int(upstream_can_pack_prefill_only(backend, c, d, h, p)),
                    int(can_pack_prefill_only(backend, c, d, h, p)),
                    int(can_pack_prefill_only(backend, c, d, h, p, false)),
                    int(can_pack_prefill_only(backend, c, d, h, p, true)));
    }
}
"""


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not compiler:
        pytest.skip("no C++ compiler to build the packing probe")
    source = (
        "#include <cstdio>\n#include <cstdint>\n#include <initializer_list>\n#include \"surogate_fork/mtp_packed_prefill.h\"\n"
        "enum class SpeculativeBackend : std::uint8_t { None, Mtp, DFlash };\n"
        + UPSTREAM
        + definition(POLICY, r"inline bool can_pack_prefill_only\(")
        + MAIN
    )
    work = tmp_path_factory.mktemp("mtp_packed_prefill")
    (work / "probe.cpp").write_text(source, encoding="utf-8")
    build = subprocess.run([compiler, "-std=c++20", "-O1", f"-I{FORK_INCLUDE}", str(work / "probe.cpp"),
                            "-o", str(work / "probe")], capture_output=True, text=True, timeout=120)
    assert build.returncode == 0, build.stderr[-3000:]

    def run(*args, switch=None, stage_together=None) -> str:
        env = {k: v for k, v in os.environ.items() if k not in (SWITCH, STAGE_TOGETHER)}
        if switch is not None:
            env[SWITCH] = switch
        if stage_together is not None:
            env[STAGE_TOGETHER] = stage_together
        return subprocess.run([str(work / "probe"), *args], env=env, capture_output=True, text=True,
                              timeout=10, check=True).stdout

    return run


def rows(probe):
    for line in probe().splitlines():
        backend, c, d, h, p, upstream, default, off, on = map(int, line.split())
        yield backend, bool(c), bool(d), bool(h), bool(p), upstream, default, off, on


def test_off_is_upstream_for_every_input(probe):
    seen = 0
    for _, _, _, _, _, upstream, default, off, _ in rows(probe):
        assert default == off == upstream
        seen += 1
    assert seen == 3 * 16


def test_on_changes_only_mtp_and_packs_it_without_decoders(probe):
    for backend, candidate, pack_dflash, decoders, previous, upstream, _, _, on in rows(probe):
        if backend != 1:  # None, DFlash: unchanged
            assert on == upstream
        else:
            assert upstream == 0  # upstream never packs an MTP engine
            assert on == int(not decoders), (candidate, pack_dflash, decoders, previous)


@pytest.mark.parametrize("value,expected", [(None, "0"), ("0", "0"), ("", "0"), ("true", "0"), ("2", "0"), ("1", "1")])
def test_switch_reads_exactly_one(probe, value, expected):
    assert probe("switch", switch=value).strip() == expected


@pytest.mark.parametrize("stage_together,expected", [(None, "1"), ("1", "1"), ("", "1"), ("0", "0")])
def test_switch_is_off_without_staging_together(probe, stage_together, expected):
    # SUROGATE_SERVE_MTP_STAGE_TOGETHER=0 still stages one deferred prompt a pass, so long prompts pile up
    # across passes; the switch must not pack them there (read like the executor: off only for "0").
    assert probe("switch", switch="1", stage_together=stage_together).strip() == expected
    assert probe("switch", stage_together=stage_together).strip() == "0"


def test_header_reads_staging_like_the_executor():
    header = flat(FORK_HEADER)
    assert 'inline constexpr const char* kStageTogether = "SUROGATE_SERVE_MTP_STAGE_TOGETHER";' in header
    assert 'stage_together == nullptr || std::strcmp(stage_together, "0") != 0;' in header


def flat(path: Path) -> str:
    return " ".join(path.read_text(encoding="utf-8").split())


def test_policy_hook_is_a_defaulted_parameter():
    text = flat(POLICY)
    assert "bool previous_unit_was_decode, bool pack_mtp = false) noexcept {" in text
    assert "(backend == SpeculativeBackend::Mtp && pack_mtp);" in text
    assert "surogate_fork" not in text  # upstream's test compiles this header without the fork include


def test_executor_passes_the_switch():
    text = flat(EXECUTOR)
    assert '#include "surogate_fork/mtp_packed_prefill.h"' in text
    assert ("if (can_pack_prefill_only(speculative_backend_, candidate_readout, kPackDFlash, !membership.empty(), "
            "previous_unit_was_decode, surogate_fork::mtp_packed_prefill::enabled())) { // ledger T86") in text
    assert text.count("can_pack_prefill_only(") == 1
    # The packed branch: two packable prompts take one zero-lane mixed round.
    branch = text[text.index("surogate_fork::mtp_packed_prefill::enabled())) {"):]
    branch = branch[: branch.index("previous_unit_was_decode = false; continue; }")]
    assert "if (packable >= 2) {" in branch
    assert "run_mixed_round(RoundMembership{});" in branch
    assert "instance_.program->mixed_round_supported(lane, 0)" in branch
    # Pipelined engines leave the loop iteration before this branch.
    loop = text[: text.index("surogate_fork::mtp_packed_prefill::enabled())) {")]
    assert "pipelined_iteration(have_pending); continue;" in loop


def test_mtp_engine_stages_several_prompts():
    # Without staging together there is never a second staged prompt to pack.
    text = flat(EXECUTOR)
    assert 'std::getenv("SUROGATE_SERVE_MTP_STAGE_TOGETHER"); return value == nullptr || std::string(value) != "0";' in text
    assert ("speculative_backend_ == SpeculativeBackend::Mtp ? kMtpStagesTogether && !execution.gpu_prefix && "
            "!execution.save_gpu_prefix") in text


def test_zero_lane_mixed_round_takes_mtp_prompts():
    text = flat(PROGRAM)
    launch = text[text.index("ProgramImplCore::launch_mixed_round("):text.index("runtime::MixedRoundResult ProgramImplCore::consume_mixed_round(")]
    # The MTP verify shape needs decode lanes; with none the round is the batched prefill step.
    assert "if (speculative_backend == SpeculativeBackend::Mtp && mtp_mixed_verify && !verify && !lanes.empty() &&" in launch
    assert "const bool head = speculative_backend == SpeculativeBackend::Mtp && !target_only;" in launch
    assert ("prefill_lanes.empty() || prefill_lanes.size() > runtime::kMaximumMixedPrefills || "
            "(head && (!io.mtp_decode || decoder->mtp_cache() == nullptr))) {") in launch
    condition = launch.split('throw std::invalid_argument("mixed round requires plain or MTP')[0]
    condition = condition[condition.rindex("if (lanes.size() > batch_capacity ||"):]
    assert re.search(r"(?<![_\w])lanes\.empty\(\)", condition) is None, condition
    # Each prompt segment carries its own head view, head KV row and shifted ids.
    assert ".mtp_kv_table_row = head && stage_holds_head() ? sequence.kv->backend->bound_row() : -1," in launch
    assert ".mtp_kv = head && stage_holds_head() ? mtp_kv_view(sequence) : family::PagedKVCacheView{}," in launch
    assert ".mtp_shifted_ids = head ? std::span<const TokenId>(entry.prompt.token_ids)" in launch
    assert "materialize_sequence_kv(sequence, entry.cursor + nominals[i], (head || flash) ? entry.cursor + nominals[i] : 0);" in launch
    # Decode-row work is guarded by rows; a round with none leaves it out.
    assert "if (rows > 0 && !speculative_decode) {" in launch
    consume = text[text.index("runtime::MixedRoundResult ProgramImplCore::consume_mixed_round("):]
    consume = consume[: consume.index("ProgramImplCore::advance_prefill_mixed(") if "ProgramImplCore::advance_prefill_mixed(" in consume else 20000]
    assert "if (!flash && !mtp_verify && !lanes.empty()) { result.round = runtime::BatchedGeneratedRound{" in consume


def test_executor_test_target_gets_the_fork_include():
    text = flat(CMAKE)
    assert ('if(TARGET sinfer_executor_failure_lock_test) target_include_directories(sinfer_executor_failure_lock_test '
            'PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include") endif()') in text
    users = sorted(p.relative_to(REPO).as_posix() for p in (REPO / "csrc/src").rglob("*.cpp")
                   if '#include "runtime/engine/concurrent_executor.h"' in p.read_text(encoding="utf-8", errors="replace"))
    assert users == ["csrc/src/serve/runtime/engine/engine.cpp", "csrc/src/testing/serve/test_executor_failure_lock.cpp"]
