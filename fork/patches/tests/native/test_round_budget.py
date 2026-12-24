"""Ledger topic T126 (static backlog rule for the prompt window of a mixed round), runnable without CUDA.

SUROGATE_FORK_SERVE_ROUND_BUDGET=backlog lets a mixed round with decode rows take the configured window
(--max-num-batched-tokens) only while the staged prompts have at least BACKLOG tokens left, and at most BASE
otherwise. The probe compiles the fork header and checks window_for against a Python oracle over windows, bases,
thresholds and backlogs, and the reading of the three variables; the pins check the hook in launch_mixed_round:
upstream's window when the rule is off, for zero-lane rounds, for speculative verify rounds (MTP, DFlash), under
--batch-invariant and on pipeline stages.
"""

import itertools
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
PROGRAM = REPO / "csrc/src/serve/family/impl/runtime/program_impl.h"
FORK_INCLUDE = REPO / "fork/native/include"
VARS = ("SUROGATE_FORK_SERVE_ROUND_BUDGET", "SUROGATE_FORK_SERVE_ROUND_BUDGET_BASE",
        "SUROGATE_FORK_SERVE_ROUND_BUDGET_BACKLOG")

WINDOWS = (1, 64, 256, 2048, 3072, 4096, 8192)
BASES = (0, 1, 128, 512, 2048, 5000)
THRESHOLDS = (0, 1, 1000, 4096, 100000)
BACKLOGS = (0, 1, 511, 2047, 2048, 4095, 4096, 8191, 8192, 16384, 1 << 40)
DECODES = (0, 1, 32, 127, 128, 1024, 8192)


def oracle(on, window, base, threshold, backlog, decode=0):
    if not on or window == 0:
        return window
    b = min(max(base if base else window // 2, 1), window)
    t = threshold if threshold else 2 * window
    if backlog >= t:
        return window
    # With decode rows the round keeps at least 128 prompt tokens beside them (capped at the window).
    return b if decode == 0 else min(window, max(b, decode + 128))


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("no C++ compiler")
    source = r"""
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "surogate_fork/round_budget.h"
namespace rb = surogate_fork::round_budget;
int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "env") == 0) {
        const auto& p = rb::policy();
        std::printf("%d %u %u %u %u\n", int(p.backlog), p.base, p.backlog_tokens,
                    rb::window_for(4096, 9000, 32, false), rb::window_for(4096, 9000, 32, true));
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "graph") == 0) {
        for (unsigned w = 0; w <= 9000; w += 37) for (unsigned b : {0u, 1u, 32u, 127u, 128u, 129u, 256u, 4096u})
            std::printf("cap %u %u %u\n", w, b, rb::graph_chunk_cap(w, b));
        // The lone-prompt round of launch_mixed_round: window, prompt cap, graph cap (staged_count 1).
        rb::Policy p; p.backlog = true; p.base = BASE_ARG; p.backlog_tokens = 0;
        for (unsigned window : {2048u, 3072u, 4096u, 8192u}) for (unsigned rows : {1u, 8u, 32u, 128u})
        for (unsigned remaining : {1u, 127u, 1500u, 2016u, 2048u, 3000u, 4000u, 8191u, 9000u, 20000u}) {
            const std::vector<unsigned> lanes{7u};
            const std::uint64_t backlog = rb::staged_backlog(lanes, [&](unsigned) { return std::uint64_t{remaining}; });
            const unsigned round_window = rb::window_for(p, window, backlog, rows);
            const unsigned prompt_cap = round_window > rows ? round_window - rows : 1U;
            const unsigned nominal = std::min(prompt_cap, remaining);
            const unsigned graph = std::min(rb::graph_chunk_cap(round_window, rows), remaining);
            std::printf("round %u %u %u %u %u %u\n", window, rows, remaining, round_window, nominal, graph);
        }
        // staged_backlog sums each lane's tokens left, in any order.
        const std::vector<unsigned> lanes{3u, 0u, 9u};
        const unsigned left[10] = {5, 0, 0, 1000, 0, 0, 0, 0, 0, 70000};
        std::printf("backlog %llu\n", static_cast<unsigned long long>(
            rb::staged_backlog(lanes, [&](unsigned lane) { return std::uint64_t{left[lane]}; })));
        return 0;
    }
    const unsigned windows[] = {WINDOWS};
    const unsigned bases[] = {BASES};
    const unsigned thresholds[] = {THRESHOLDS};
    const unsigned long long backlogs[] = {BACKLOGS};
    const unsigned decodes[] = {DECODES};
    for (int on = 0; on < 2; ++on)
    for (unsigned w : windows) for (unsigned b : bases) for (unsigned t : thresholds) for (unsigned long long g : backlogs)
    for (unsigned d : decodes) {
        rb::Policy p; p.backlog = on; p.base = b; p.backlog_tokens = t;
        std::printf("%d %u %u %u %llu %u %u\n", on, w, b, t, g, d, rb::window_for(p, w, g, d));
    }
}
"""
    source = (source.replace("WINDOWS", ",".join(map(str, WINDOWS))).replace("BASES", ",".join(map(str, BASES)))
              .replace("THRESHOLDS", ",".join(map(str, THRESHOLDS)))
              .replace("BACKLOGS", ",".join(f"{b}ULL" for b in BACKLOGS)).replace("BASE_ARG", "2048")
              .replace("DECODES", ",".join(map(str, DECODES))))
    work = tmp_path_factory.mktemp("round_budget")
    (work / "probe.cpp").write_text(source, encoding="utf-8")
    build = subprocess.run([compiler, "-std=c++20", "-O1", "-Wall", "-Werror", f"-I{FORK_INCLUDE}",
                            str(work / "probe.cpp"), "-o", str(work / "probe")], capture_output=True, text=True,
                           timeout=120)
    assert build.returncode == 0, build.stderr[-3000:]

    def run(*args, **env_values):
        env = {k: v for k, v in os.environ.items() if k not in VARS}
        env.update({k: v for k, v in env_values.items() if v is not None})
        return subprocess.run([str(work / "probe"), *args], env=env, capture_output=True, text=True, timeout=10,
                              check=True).stdout

    return run


def test_window_matches_the_oracle(probe):
    rows = probe().splitlines()
    assert len(rows) == 2 * len(WINDOWS) * len(BASES) * len(THRESHOLDS) * len(BACKLOGS) * len(DECODES)
    for row in rows:
        on, w, b, t, g, d, got = map(int, row.split())
        assert got == oracle(on, w, b, t, g, d), row
        assert 1 <= got <= w
        if not on:
            assert got == w  # fixed: upstream's window, whatever the backlog
        if d:
            # Never less prompt room than upstream's when the window is that small, else at least 128 tokens.
            assert got - d >= min(128, w - d) if w > d else got == w, row


def test_base_at_or_below_the_decode_rows_keeps_a_prompt_share(probe):
    # A BASE not above the decode rows used to give the prompts launch_mixed_round's one-token fallback cap:
    # window 2048, BASE 128, 128 rows -> a 128-token prompt share (upstream 1920), not 1; window 256 (legal) with
    # the default BASE 128 and 128 rows -> the whole window, upstream's 128-token share.
    got = {}
    for row in probe().splitlines():
        on, w, b, t, g, d, value = map(int, row.split())
        got[(on, w, b, t, g, d)] = value
    assert got[(1, 2048, 128, 0, 2047, 128)] == 256    # prompt share 128, not 1
    assert got[(1, 256, 0, 0, 2047, 128)] == 256       # the whole window: upstream's share
    assert got[(0, 2048, 128, 0, 2047, 128)] == 2048   # rule off: upstream
    assert got[(1, 2048, 512, 0, 2047, 1024)] == 1152  # 1024 rows + 128
    assert got[(1, 2048, 2048, 0, 2047, 32)] == 2048
    assert got[(1, 4096, 2048, 0, 2047, 32)] == 2048  # the documented 4096/2048 setup: unchanged
    assert got[(1, 64, 1, 0, 0, 32)] == 64             # floor above a small window: the window


@pytest.mark.parametrize("env,expected", [
    ({}, "0 0 0 4096 4096"),
    ({"SUROGATE_FORK_SERVE_ROUND_BUDGET": "fixed"}, "0 0 0 4096 4096"),
    ({"SUROGATE_FORK_SERVE_ROUND_BUDGET": "backlog"}, "1 0 0 4096 4096"),  # 9000 >= 2 x 4096
    ({"SUROGATE_FORK_SERVE_ROUND_BUDGET": "backlog", "SUROGATE_FORK_SERVE_ROUND_BUDGET_BACKLOG": "10000"},
     "1 0 10000 2048 4096"),
    ({"SUROGATE_FORK_SERVE_ROUND_BUDGET": "backlog", "SUROGATE_FORK_SERVE_ROUND_BUDGET_BASE": "1024",
      "SUROGATE_FORK_SERVE_ROUND_BUDGET_BACKLOG": "10000"}, "1 1024 10000 1024 4096"),
    ({"SUROGATE_FORK_SERVE_ROUND_BUDGET": "backlog", "SUROGATE_FORK_SERVE_ROUND_BUDGET_BASE": "x"}, "1 0 0 4096 4096"),
])
def test_environment(probe, env, expected):
    # The last column is the fixed-cuts call (zero-lane round, --batch-invariant, pipeline stage): always upstream.
    assert probe("env", **env).strip() == expected


def test_graph_chunk_cap(probe):
    rows = [line.split() for line in probe("graph").splitlines()]
    caps = [tuple(map(int, r[1:])) for r in rows if r[0] == "cap"]
    assert caps
    for w, b, got in caps:
        assert got == (((w - b) // 128) * 128 if w > b else 0), (w, b)  # upstream's formula, any window


def test_lone_prompt_graph_round_keeps_to_the_window(probe):
    # The graph-planned lone prompt (staged_count 1) takes graph_nominal tokens instead of the rule's nominal:
    # its cap must come from the round's window, or a round meant to hold BASE runs the configured window
    # (--max-num-batched-tokens 4096, BASE 2048, 32 decode rows, 3000 tokens left: 3000 tokens, not 2016).
    rounds = [tuple(map(int, r[1:])) for r in (line.split() for line in probe("graph").splitlines())
              if r[0] == "round"]
    assert len(rounds) == 4 * 4 * 10
    seen_base = False
    for window, rows, remaining, round_window, nominal, graph in rounds:
        expected_window = window if remaining >= 2 * window else 2048 if window > 2048 else window
        assert round_window == min(expected_window, window), (window, remaining)
        assert graph <= nominal, (window, rows, remaining, round_window, nominal, graph)
        assert graph == min(((round_window - rows) // 128) * 128, remaining)
        if round_window < window and remaining > round_window:
            seen_base = True
    assert seen_base
    assert (4096, 32, 3000, 2048, 2016, 1920) in rounds


def test_staged_backlog_sums_tokens_left(probe):
    line = [l for l in probe("graph").splitlines() if l.startswith("backlog ")]
    assert line == ["backlog 71005"]


def flat(path):
    return " ".join(path.read_text(encoding="utf-8").split())


def test_hook():
    text = flat(PROGRAM)
    assert '#include "surogate_fork/round_budget.h" // ledger T126' in text
    launch = text[text.index("ProgramImplCore::launch_mixed_round("):]
    launch = launch[: launch.index("runtime::MixedRoundResult ProgramImplCore::consume_mixed_round(")]
    assert ("const std::uint32_t round_window = surogate_fork::round_budget::window_for( prefill_chunk, staged_backlog, "
            "decode_columns, decode_columns == 0 || verify != nullptr || ops::batch_invariant() || pipeline_stage());") in launch
    # Speculative verify rounds (MTP via launch_mtp_round, DFlash via launch_dflash_round: both come back with the
    # verify frame) keep the configured window. Their decode_columns are lanes x (draft + 1): with 128 lanes and 7
    # drafts that is 1024, BASE's default at a 2048 window, so the rule would leave the prompts a cap of one token.
    assert text.count("(void)launch_mixed_round(prefill_lanes, lanes, budgets, &frame);") == 2
    assert "const std::uint32_t mixed_chunk_cap = round_window > decode_columns ? round_window - decode_columns : 1U;" in launch
    assert ("const std::uint64_t staged_backlog = surogate_fork::round_budget::staged_backlog( prefill_lanes, "
            "[&](std::uint32_t lane) -> std::uint64_t { const RequestControl::Prefill& entry = *requests[lane].prefill; "
            "return entry.prompt_tokens - entry.cursor; });") in launch
    # The lone-prompt graph's chunk cap comes from the round's window, and it is what the graph takes.
    assert ("const std::uint32_t graph_cap = surogate_fork::round_budget::graph_chunk_cap(round_window, "
            "static_cast<std::uint32_t>(batch_bucket));") in launch
    assert "const std::uint32_t graph_nominal = std::min(graph_cap, staged.prompt_tokens - staged.cursor);" in launch
    assert "nominals[0] = graph_nominal; // the graph's chunk, eager fallback included" in launch
    assert "((prefill_chunk - static_cast<std::uint32_t>(batch_bucket)) / 128U) * 128U" not in launch
    # The window is computed after every prefill lane is checked to be Prefilling with a prompt left.
    assert launch.index('throw std::logic_error("mixed round requires active prefill lanes");') < launch.index("staged_backlog")
    # Upstream's expression is gone from the round, kept nowhere else.
    assert "prefill_chunk > decode_columns ? prefill_chunk - decode_columns : 1U;" not in text
