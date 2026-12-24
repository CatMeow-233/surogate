"""Ledger topic T78 (lookup drafting for the MTP round), runnable without CUDA.

With SUROGATE_FORK_SERVE_LOOKUP_DRAFT=1, launch_mtp_round (csrc/src/serve/family/impl/runtime/program_impl.h) asks
surogate_fork::lookup_draft::Drafter (fork/native/include/surogate_fork/lookup_draft.h) for each wide row's drafts:
a continuation copied from the lane's own ledger where its last tokens occurred before, else the MTP head's
proposal; consume_mtp_round hands the licensed tokens back. Unset, the head's drafts go to the ingress as before.

Host C++ probes of the header:
- the suffix index against a brute-force search in Python (most recent earlier occurrence, longest order first,
  continuation capped by the limit, the ledger end and the token domain), and with a tiny table every draft it
  returns is a verified continuation;
- a ledger that is rewound or replaced rebuilds the index: the answers equal a fresh index's;
- the choice: head drafts without a match, lookup drafts without head drafts, the longer of two that agree,
  the rates at the first difference, and their learning from the licensed tokens;
- the lane pool with more wide lanes than slots: a stable set keeps its indexes (no rebuild per round), the other
  lanes get the head's drafts, a lane idle for a whole round gives its slot up; the pool's memory cap;
- temperature 0: rounds that verify the drafter's drafts against a deterministic toy model produce exactly the
  plain greedy sequence, and every draft of a lookup round is accepted (the toy model's next token is a function
  of the last three, so a correct copy is always right);
- temperature > 0: the exact output distribution (fp64 enumeration) of the textbook speculative accept rule
  (accept d with p(d), else resample from p without d; bonus from p) with index drafts equals plain sampling, to
  1e-12. This holds for any draft that depends on the history only, right or wrong, so it checks the accept rule,
  not the drafter; the CUDA kernel's rule is tied to it only by the source pins below;
- the replay driver (fork/native/bench/lookup-draft/lookup_replay.cpp) on a pure copy stream.
The pins check the hooks and the premises in the engine: the MTP body reads the round's drafts only for the verify
inputs and the accept, the head's alignment ids are the licensed tokens, and the accept kernel's rules.
"""

import os
import random
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
FORK_INCLUDE = REPO / "fork/native/include"
HEADER = FORK_INCLUDE / "surogate_fork/lookup_draft.h"
RUNTIME = REPO / "csrc/src/serve/family/impl/runtime"
PROGRAM = RUNTIME / "program_impl.h"
PROGRAM_H = RUNTIME / "program.h"
MTP = RUNTIME / "mtp_impl.h"
TARGET = RUNTIME / "speculative_target_impl.h"
CONSTRAINT = RUNTIME / "speculative_constraint.h"
KERNELS = REPO / "csrc/src/serve/ops/kernel"
DRIVER = REPO / "fork/native/bench/lookup-draft/lookup_replay.cpp"


def definition(path: Path, signature: str) -> str:
    text = path.read_text(encoding="utf-8")
    match = re.search(signature + r"[^;{]*\{", text)
    assert match, f"{path.relative_to(REPO)}: no definition matching {signature!r}"
    depth = 1
    for end in range(match.end(), len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            return text[match.start() : end + 1]
    raise AssertionError(f"{path.relative_to(REPO)}: unbalanced braces after {signature!r}")


def squash(text: str) -> str:
    return " ".join(text.split())


def compiler():
    found = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not found:
        pytest.skip("no C++ compiler to build the probes")
    return found


def build(tmp_path_factory, name: str, source: str | None = None, path: Path | None = None) -> Path:
    work = tmp_path_factory.mktemp(name)
    src = path
    if source is not None:
        src = work / "probe.cpp"
        src.write_text(source, encoding="utf-8")
    exe = work / "probe"
    done = subprocess.run(
        [compiler(), "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", f"-I{FORK_INCLUDE}", str(src), "-o", str(exe)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return exe


def run(exe: Path, *args: str) -> str:
    done = subprocess.run([str(exe), *args], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return done.stdout


INDEX_PROBE = r"""
#include <cstdio>
#include <cstdlib>
#include <random>
#include "surogate_fork/lookup_draft.h"
namespace ld = surogate_fork::lookup_draft;
int main(int argc, char** argv) {
    if (argc != 6) { return 2; }
    const unsigned log2 = std::strtoul(argv[1], nullptr, 10);
    const unsigned min_match = std::strtoul(argv[2], nullptr, 10), long_match = std::strtoul(argv[3], nullptr, 10);
    const int domain = std::atoi(argv[4]);
    std::mt19937 rng(std::strtoul(argv[5], nullptr, 10));
    // Text with repeats: random tokens over a small vocabulary, and copies of earlier spans.
    std::vector<int> s;
    while (s.size() < 1500) {
        if (s.size() > 20 && rng() % 3 == 0) {
            const std::size_t from = rng() % (s.size() - 10), len = 3 + rng() % 30;
            for (std::size_t i = 0; i < len && from + i < s.size(); ++i) { s.push_back(s[from + i]); }
        } else {
            s.push_back(static_cast<int>(rng() % 12));
        }
    }
    ld::Config c = ld::parse("1", argv[2], argv[3], argv[1], nullptr, nullptr);
    if (c.min_match != min_match || c.long_match != long_match || c.table_log2 != log2) { return 3; }
    ld::Index<int> index(c);
    std::printf("S");
    for (int t : s) { std::printf(" %d", t); }
    std::printf("\n");
    for (std::size_t L = 1; L <= s.size(); ++L) {
        std::span<const int> ledger(s.data(), L);
        index.sync(ledger);
        int out[ld::kMaxDrafts];
        const auto m = index.find(ledger, 5, domain, out);
        std::printf("%zu %u %u %u", L, m.count, m.order, m.position);
        for (unsigned i = 0; i < m.count; ++i) { std::printf(" %d", out[i]); }
        std::printf("\n");
    }
    return 0;
}
"""


def brute(s, L, orders, limit, domain):
    for n in orders:
        if n == 0 or L < n + 1:
            continue
        suffix = s[L - n : L]
        for p in range(L - 2, n - 2, -1):
            if s[p - n + 1 : p + 1] == suffix:
                cont = []
                for t in s[p + 1 : p + 1 + min(limit, L - 1 - p)]:
                    if not 0 <= t < domain:
                        break
                    cont.append(t)
                if cont:
                    return n, p, cont
                break  # the most recent occurrence owns the slot; its empty continuation falls through
    return 0, 0, []


def parse_index(out):
    lines = out.splitlines()
    s = [int(x) for x in lines[0].split()[1:]]
    rows = []
    for line in lines[1:]:
        f = [int(x) for x in line.split()]
        rows.append((f[0], f[1], f[2], f[3], f[4:]))
    return s, rows


@pytest.fixture(scope="module")
def index_probe(tmp_path_factory):
    return build(tmp_path_factory, "lookup_index", INDEX_PROBE)


@pytest.mark.parametrize(
    "min_match,long_match,domain,seed", [(3, 8, 12, 1), (2, 0, 12, 2), (3, 6, 9, 3), (1, 4, 12, 4)]
)
def test_index_matches_brute_force(index_probe, min_match, long_match, domain, seed):
    s, rows = parse_index(run(index_probe, "24", str(min_match), str(long_match), str(domain), str(seed)))
    orders = [long_match, min_match]
    hits = 0
    for L, count, order, p, drafts in rows:
        n, bp, cont = brute(s, L, orders, 5, domain)
        assert (count, order, drafts) == (len(cont), n, cont), f"ledger length {L}"
        if count:
            assert p == bp
            hits += 1
    assert hits > len(rows) // 3  # the stream repeats: most positions have a match


def test_index_with_a_tiny_table_proposes_only_verified_continuations(index_probe):
    s, rows = parse_index(run(index_probe, "10", "3", "8", "12", "5"))
    misses = 0
    for L, count, order, p, drafts in rows:
        if count == 0:
            misses += brute(s, L, [8, 3], 5, 12)[2] != []
            continue
        assert p < L - 1 and s[p - order + 1 : p + 1] == s[L - order : L]
        assert drafts == s[p + 1 : p + 1 + count]
    assert misses < len(rows)  # collisions lose some matches, never return a wrong one


POLICY_PROBE = r"""
#include <cstdio>
#include <vector>
#include "surogate_fork/lookup_draft.h"
namespace ld = surogate_fork::lookup_draft;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)
int main() {
    ld::Config c = ld::parse("1", "2", "0", "12", "2", nullptr);
    CHECK(c.enabled && c.min_match == 2 && c.long_match == 0 && c.table_log2 == 12 && c.lanes == 2 && !c.trace);
    CHECK(!c.lanes_lowered);
    CHECK(!ld::parse(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr).enabled);
    CHECK(!ld::parse("yes", nullptr, nullptr, nullptr, nullptr, nullptr).enabled);
    CHECK(ld::parse("1", "x", "3", "99", "0", "1").min_match == 3);      // malformed: defaults
    CHECK(ld::parse("1", "4", "3", nullptr, nullptr, nullptr).long_match == 0);  // not longer: off
    CHECK(ld::parse("1", "4", "3", nullptr, nullptr, nullptr).long_dropped);
    {   // _MIN_MATCH 8 with _LONG_MATCH unset (default 8): the long table goes off, said so at startup
        const ld::Config m8 = ld::parse("1", "8", nullptr, nullptr, nullptr, nullptr);
        CHECK(m8.min_match == 8 && m8.long_match == 0 && m8.long_dropped && ld::lane_bytes(m8) == 1u << 20);
        const ld::Config zero = ld::parse("1", nullptr, "0", nullptr, nullptr, nullptr);
        CHECK(zero.long_match == 0 && !zero.long_dropped);
        CHECK(!ld::parse("1", nullptr, nullptr, nullptr, nullptr, nullptr).long_dropped);
    }
    CHECK(ld::parse("1", nullptr, nullptr, "99", nullptr, nullptr).table_log2 == 18);
    // The pool stays within kMaxPoolBytes: lanes are lowered, never the tables.
    {
        const ld::Config d0 = ld::parse("1", nullptr, nullptr, nullptr, nullptr, nullptr);
        CHECK(d0.lanes == 4 && !d0.lanes_lowered && ld::lane_bytes(d0) == 2u << 20);
        const ld::Config big = ld::parse("1", nullptr, nullptr, "24", "1024", nullptr);
        CHECK(big.table_log2 == 24 && big.lanes == 2 && big.lanes_lowered);
        const ld::Config one = ld::parse("1", nullptr, "0", "24", "1024", nullptr);
        CHECK(one.lanes == 4 && one.lanes_lowered && ld::lane_bytes(one) == 64u << 20);
        const ld::Config many = ld::parse("1", nullptr, nullptr, "18", "1024", nullptr);
        CHECK(many.lanes == 128 && many.lanes_lowered);
        CHECK(ld::lane_bytes(many) * many.lanes <= ld::kMaxPoolBytes);
        const ld::Config fits = ld::parse("1", nullptr, nullptr, "18", "128", nullptr);
        CHECK(fits.lanes == 128 && !fits.lanes_lowered);
    }
    ld::Drafter<int> d(c);
    // ledger: 5 6 7 8 5 6 -> the suffix (5 6) occurred before, continuation 7 8 5 6.
    std::vector<int> ledger = {5, 6, 7, 8, 5, 6};
    int out[8] = {};
    // No head drafts: the lookup continuation, at most the window.
    CHECK(d.choose(0, 0, ledger, {}, 3, 100, out) == 3 && out[0] == 7 && out[1] == 8 && out[2] == 5);
    // Head agrees with all four lookup drafts and is longer: the head's.
    std::vector<int> head = {7, 8, 5, 6, 9};
    CHECK(d.choose(0, 0, ledger, head, 5, 100, out) == 5 && out[4] == 9);
    // Head agrees and is shorter: lookup extends it.
    std::vector<int> short_head = {7};
    CHECK(d.choose(0, 0, ledger, short_head, 3, 100, out) == 3 && out[1] == 8);
    // Token domain: a continuation token outside [0, domain) ends the drafts.
    CHECK(d.choose(0, 0, ledger, {}, 3, 8, out) == 1);
    // They differ at column 1; equal rates go to lookup.
    std::vector<int> other = {7, 4, 4};
    CHECK(d.choose(0, 0, ledger, other, 3, 100, out) == 3 && out[1] == 8);
    // The target licensed 7 then 4 (the head was right at the difference): the head's rate rises by
    // 1/8 of the distance to 1, lookup's falls by 1/8 of the distance to 0.
    std::vector<int> licensed = {7, 4};
    d.observe(0, licensed, 1);
    CHECK(d.stats().learned == 1 && d.stats().head_right == 1 && d.stats().lookup_right == 0);
    CHECK(d.rates(0)[0] == 0.4375 && d.rates(0)[1] == 0.5625);
    CHECK(d.choose(0, 0, ledger, other, 3, 100, out) == 3 && out[1] == 4);   // now the head
    // A licensed token that is neither source's: learned, nobody right, both rates fall.
    std::vector<int> neither = {7, 5};
    d.observe(0, neither, 1);
    CHECK(d.stats().learned == 2 && d.stats().head_right == 1 && d.stats().lookup_right == 0);
    CHECK(d.rates(0)[0] == 0.4375 * 0.875 && d.rates(0)[1] == 0.5625 * 0.875);
    // A licence that stops before the difference teaches nothing.
    CHECK(d.choose(0, 0, ledger, other, 3, 100, out) == 3);
    std::vector<int> early = {3};
    d.observe(0, early, 0);
    CHECK(d.stats().learned == 2);
    // The window is the row's final limit: the drafts counted are the ones verified.
    const auto drafted = d.stats().drafted;
    CHECK(d.choose(0, 0, ledger, head, 1, 100, out) == 1 && out[0] == 7);
    d.observe(0, licensed, 1);
    CHECK(d.stats().drafted == drafted + 1);
    // No match: the head's drafts untouched (fall-back).
    std::vector<int> fresh = {40, 41, 42, 43};
    CHECK(d.choose(1, 0, fresh, head, 4, 100, out) == 4 && out[0] == 7 && out[3] == 6);
    // No match and no head drafts: nothing (a one-column round).
    CHECK(d.choose(1, 0, fresh, {}, 4, 100, out) == 0);
    // An observe without a choose is ignored.
    d.observe(7, licensed, 1);
    CHECK(d.stats().observed == 4);
    // A third lane in a later round takes the slot of lane 0, idle for a whole round, and starts
    // from fresh rates; the pool never grows past `lanes`.
    CHECK(d.pooled_lanes() == 2);
    CHECK(d.choose(2, 0, ledger, {}, 3, 100, out) == 3);
    CHECK(d.pooled_lanes() == 2 && d.rates(0)[0] == -1.0);
    CHECK(d.rates(2)[0] == 0.5 && d.rates(2)[1] == 0.5);
    CHECK(d.stats().rounds == 11 && d.stats().no_slot == 0 && d.stats().rebuilds == 3);
    // Lane 1 ran in the previous round and lane 2 in this one: a fourth lane gets the head's
    // drafts unchanged and evicts nobody.
    CHECK(d.choose(1, 0, fresh, {}, 4, 100, out) == 0);
    CHECK(d.choose(3, 1, ledger, head, 3, 100, out) == 3 && out[2] == 5 && d.stats().no_slot == 1);
    CHECK(d.rates(3)[0] == -1.0 && d.rates(2)[0] == 0.5 && d.rates(1)[0] == 0.5);
    d.observe(3, licensed, 1);  // no slot, nothing pending
    CHECK(d.stats().observed == 4);
    // Rebuilds: a rewound ledger, then a different one, answer as a fresh index does.
    ld::Index<int> a(ld::parse("1", "2", "4", "12", nullptr, nullptr));
    std::vector<int> long_ledger;
    for (int i = 0; i < 400; ++i) { long_ledger.push_back((i * 7) % 23); }
    a.sync(long_ledger);
    for (std::size_t cut : {399u, 250u, 60u, 300u}) {
        std::span<const int> view(long_ledger.data(), cut);
        ld::Index<int> b(ld::parse("1", "2", "4", "12", nullptr, nullptr));
        a.sync(view); b.sync(view);
        int x[8], y[8];
        const auto ma = a.find(view, 5, 100, x), mb = b.find(view, 5, 100, y);
        CHECK(ma.count == mb.count && ma.position == mb.position && ma.order == mb.order);
        for (unsigned i = 0; i < ma.count; ++i) { CHECK(x[i] == y[i]); }
    }
    std::vector<int> replaced(long_ledger.rbegin(), long_ledger.rend());
    a.sync(replaced);
    ld::Index<int> b(ld::parse("1", "2", "4", "12", nullptr, nullptr));
    b.sync(replaced);
    int x[8], y[8];
    const auto ma = a.find(replaced, 5, 100, x), mb = b.find(replaced, 5, 100, y);
    CHECK(ma.count == mb.count && ma.position == mb.position);
    CHECK(a.table_bytes() == 2u * 4u * 4096u);
    // Same length and the same token at the last ingested position, only the first 16 tokens
    // differ: only the head hash tells, and the index must answer as a fresh one.
    {
        std::vector<int> l1;
        for (int i = 0; i < 398; ++i) { l1.push_back(100 + i); }
        l1.push_back(1);
        l1.push_back(2);
        std::vector<int> l2 = l1;
        l2[0] = 5; l2[1] = 1; l2[2] = 2; l2[3] = 9;
        ld::Index<int> s(ld::parse("1", "2", "4", "16", nullptr, nullptr));
        s.sync(l1);
        const auto before = s.rebuilds();
        s.sync(l2);
        ld::Index<int> f(ld::parse("1", "2", "4", "16", nullptr, nullptr));
        f.sync(l2);
        const auto ms = s.find(l2, 3, 1000, x), mf = f.find(l2, 3, 1000, y);
        CHECK(mf.count == 3 && mf.position == 2 && y[0] == 9);
        CHECK(s.rebuilds() == before + 1);
        CHECK(ms.count == mf.count && ms.position == mf.position && x[0] == y[0]);
    }
    std::printf("OK\n");
    return 0;
}
"""


def test_choice_rates_and_rebuilds(tmp_path_factory):
    assert run(build(tmp_path_factory, "lookup_policy", POLICY_PROBE)).strip() == "OK"


STARTUP_PROBE = r"""
#include "surogate_fork/lookup_draft.h"
namespace ld = surogate_fork::lookup_draft;
int main() {
    ld::Drafter<int> d8(ld::parse("1", nullptr, nullptr, nullptr, nullptr, nullptr));
    ld::Drafter<int> m8(ld::parse("1", "8", nullptr, nullptr, nullptr, nullptr));
    ld::Drafter<int> zero(ld::parse("1", nullptr, "0", nullptr, nullptr, nullptr));
    return 0;
}
"""


def test_startup_line_says_when_the_long_table_is_off(tmp_path_factory):
    """_MIN_MATCH 8 with the default _LONG_MATCH 8 turns the long table off; the startup line says so."""
    exe = build(tmp_path_factory, "lookup_startup", STARTUP_PROBE)
    done = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0
    lines = [line for line in done.stderr.splitlines() if line.startswith("lookup draft (ledger T78): on;")]
    assert len(lines) == 3, done.stderr
    assert "suffixes of 8 tokens, then 3;" in lines[0]
    assert "suffixes of 8 tokens, long table off (_LONG_MATCH not above _MIN_MATCH);" in lines[1]
    assert "suffixes of 3 tokens, long table off;" in lines[2]


POOL_PROBE = r"""
#include <cstdio>
#include <random>
#include <vector>
#include "surogate_fork/lookup_draft.h"
namespace ld = surogate_fork::lookup_draft;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)
// Five lanes run wide rounds with two slots: the pool keeps two lanes, the others get the head's
// drafts, and no index is rebuilt in the steady state, whatever the row order.
int main() {
    const unsigned slots = 2, lanes = 5, rounds = 40, length = 3000;
    std::mt19937 rng(3);
    std::vector<std::vector<int>> ledgers(lanes);
    for (auto& l : ledgers) {
        while (l.size() < length) { l.push_back(static_cast<int>(rng() % 50)); }
    }
    ld::Drafter<int> d(ld::parse("1", nullptr, nullptr, "12", "2", nullptr));
    int out[8];
    const int head[3] = {1, 2, 3};
    auto round = [&](const std::vector<unsigned>& order) {
        for (std::size_t row = 0; row < order.size(); ++row) {
            const unsigned lane = order[row];
            d.choose(lane, row, ledgers[lane], {head, 3}, 3, 100, out);
            ledgers[lane].push_back(static_cast<int>(rng() % 50));
            ledgers[lane].push_back(static_cast<int>(rng() % 50));
            d.observe(lane, std::span<const int>(ledgers[lane].data() + ledgers[lane].size() - 2, 2), 1);
        }
    };
    for (unsigned r = 0; r < rounds; ++r) {
        std::vector<unsigned> order = {0, 1, 2, 3, 4};
        if (r % 2 == 1) { order = {4, 3, 2, 1, 0}; }
        if (r % 3 == 2) { order = {2, 4, 0, 3, 1}; }
        round(order);
    }
    CHECK(d.pooled_lanes() == slots);
    CHECK(d.stats().rebuilds == slots);
    CHECK(d.stats().no_slot == (lanes - slots) * rounds);
    CHECK(d.stats().rounds == lanes * rounds);
    // Each pooled lane indexed its ledger once, then two tokens per round.
    CHECK(d.stats().ingested == slots * (length - 1) + slots * 2 * (rounds - 1));
    CHECK(d.rates(0)[0] >= 0.0 && d.rates(1)[0] >= 0.0 && d.rates(2)[0] == -1.0);
    // Lane 0 leaves. One round later it still holds its slot; after a whole idle round lane 2
    // takes it (one build), and the pool is stable again.
    round({1, 2, 3, 4});
    CHECK(d.rates(0)[0] >= 0.0 && d.rates(2)[0] == -1.0 && d.stats().rebuilds == slots);
    round({1, 2, 3, 4});
    CHECK(d.rates(0)[0] == -1.0 && d.rates(2)[0] >= 0.0 && d.stats().rebuilds == slots + 1);
    for (unsigned r = 0; r < 10; ++r) { round({4, 3, 2, 1}); }
    CHECK(d.stats().rebuilds == slots + 1 && d.pooled_lanes() == slots);
    std::printf("OK\n");
    return 0;
}
"""


def test_lane_pool_never_evicts_a_lane_of_the_steady_set(tmp_path_factory):
    assert run(build(tmp_path_factory, "lookup_pool", POOL_PROBE)).strip() == "OK"


GREEDY_PROBE = r"""
#include <cstdio>
#include <vector>
#include "surogate_fork/lookup_draft.h"
namespace ld = surogate_fork::lookup_draft;
// A deterministic toy model: the next token is a fixed table of the last three, so the text cycles and
// repeats (lookup hits); the head is right on two columns in three, wrong otherwise.
static int model(const std::vector<int>& h) {
    const std::size_t n = h.size();
    const unsigned key = (unsigned)(h[n - 1] * 49 + h[n - 2] * 7 + h[n - 3]);
    return (int)((key * 2654435761u >> 7) % 7);
}
int main() {
    for (unsigned window = 1; window <= 5; ++window) {
        std::vector<int> plain = {1, 2, 3};
        while (plain.size() < 600) { plain.push_back(model(plain)); }
        ld::Drafter<int> d(ld::parse("1", "3", "6", "12", "1", nullptr));
        std::vector<int> ledger = {1, 2, 3};
        unsigned rounds = 0, from_lookup = 0;
        while (ledger.size() < 600) {
            std::vector<int> head;
            std::vector<int> probe = ledger;
            for (unsigned j = 0; j < window; ++j) {
                const int t = (ledger.size() + j) % 3 == 0 ? (model(probe) + 1) % 7 : model(probe);
                head.push_back(t);
                probe.push_back(t);
            }
            int drafts[8];
            const unsigned limit = 600 - ledger.size() - 1 < window ? 600 - ledger.size() - 1 : window;
            const unsigned count = d.choose(0, 0, ledger, head, limit, 7, drafts);
            // The verify: column j's target token given the anchor and drafts before j.
            std::vector<int> ctx = ledger, licensed;
            unsigned a = 0;
            for (;;) {
                const int target = model(ctx);
                licensed.push_back(target);
                if (a < count && drafts[a] == target) { ctx.push_back(target); ++a; continue; }
                break;
            }
            d.observe(0, licensed, (int)a);
            ledger.insert(ledger.end(), licensed.begin(), licensed.end());
            ++rounds;
        }
        ledger.resize(600);
        if (ledger != plain) { std::printf("FAIL window %u\n", window); return 1; }
        from_lookup = (unsigned)(d.stats().lookup_only + d.stats().chose_lookup + d.stats().agree);
        // The next token is a function of the last three, so a continuation of an earlier occurrence
        // of the last three or more tokens is exactly what the model writes: every draft of a
        // lookup round is accepted, and at a difference lookup is right and the head wrong.
        const auto& st = d.stats();
        if (st.lookup_accepted != st.lookup_drafted || st.head_right != 0 ||
            st.lookup_right != st.learned) {
            std::printf("FAIL window %u lookup %llu of %llu right %llu/%llu of %llu\n", window,
                        (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafted,
                        (unsigned long long)st.lookup_right, (unsigned long long)st.head_right,
                        (unsigned long long)st.learned);
            return 1;
        }
        std::printf("window %u rounds %u lookup %u drafted %llu\n", window, rounds, from_lookup,
                    (unsigned long long)st.lookup_drafted);
    }
    return 0;
}
"""


def test_greedy_rounds_reproduce_plain_decoding(tmp_path_factory):
    out = run(build(tmp_path_factory, "lookup_greedy", GREEDY_PROBE))
    rows = [line.split() for line in out.splitlines()]
    assert len(rows) == 5
    for row in rows:
        assert int(row[3]) < 597 and int(row[5]) > 0  # fewer rounds than tokens, and lookup took part
    assert sum(int(row[7]) for row in rows) > 100  # lookup drafts were verified (all of them accepted)


SAMPLING_PROBE = r"""
#include <cmath>
#include <cstdio>
#include <map>
#include <vector>
#include "surogate_fork/lookup_draft.h"
namespace ld = surogate_fork::lookup_draft;
// p(x | history) over a vocabulary of 3, from the last two tokens; fp64.
static std::vector<double> p_of(const std::vector<int>& h) {
    const int a = h[h.size() - 1], b = h[h.size() - 2];
    double w[3], z = 0;
    for (int x = 0; x < 3; ++x) { w[x] = std::exp(0.9 * ((a * 3 + b * 5 + x * 7) % 4) - 0.3 * x); z += w[x]; }
    return {w[0] / z, w[1] / z, w[2] / z};
}
static const unsigned N = 7;  // output tokens
static std::map<std::vector<int>, double> spec, plain;
static unsigned window = 1;
// One round from `h` (n tokens produced so far), with probability `mass` of having got here.
static void round_from(const std::vector<int>& h, unsigned n, double mass) {
    if (n >= N) { spec[std::vector<int>(h.end() - N, h.end())] += mass; return; }
    ld::Index<int> index(ld::parse("1", "1", "3", "10", nullptr, nullptr));
    index.sync(h);
    int drafts[8];
    unsigned c = index.find(h, window, 3, drafts).count;
    if (c > N - n - 1) { c = N - n - 1; }
    std::vector<int> ctx = h;
    double reach = mass;
    for (unsigned i = 0;; ++i) {
        const auto p = p_of(ctx);
        if (i == c) {  // bonus column: sample from p
            for (int x = 0; x < 3; ++x) { auto t = ctx; t.push_back(x); round_from(t, n + i + 1, reach * p[x]); }
            return;
        }
        const int d = drafts[i];
        for (int x = 0; x < 3; ++x) {  // reject d, resample from p without d
            if (x == d || p[d] >= 1.0) { continue; }
            auto t = ctx; t.push_back(x);
            round_from(t, n + i + 1, reach * (1.0 - p[d]) * (p[x] / (1.0 - p[d])));
        }
        reach *= p[d];  // accept d, keep verifying
        ctx.push_back(d);
    }
}
static void plain_from(std::vector<int> h, unsigned n, double mass) {
    if (n == N) { plain[std::vector<int>(h.end() - N, h.end())] += mass; return; }
    const auto p = p_of(h);
    for (int x = 0; x < 3; ++x) { auto t = h; t.push_back(x); plain_from(t, n + 1, mass * p[x]); }
}
int main() {
    const std::vector<int> prompt = {0, 1, 2, 0, 1, 2, 2, 1, 0, 1};
    plain_from(prompt, 0, 1.0);
    double worst = 0;
    for (window = 1; window <= 4; ++window) {
        spec.clear();
        round_from(prompt, 0, 1.0);
        double total = 0;
        for (auto& [k, v] : spec) { total += v; }
        worst = std::fmax(worst, std::fabs(total - 1.0));
        for (auto& [k, v] : plain) { worst = std::fmax(worst, std::fabs(v - spec[k])); }
        if (spec.size() != plain.size()) { std::printf("FAIL support\n"); return 1; }
    }
    std::printf("%zu %.3e\n", plain.size(), worst);
    return worst < 1e-12 ? 0 : 1;
}
"""


def test_sampled_rounds_with_lookup_drafts_are_exact(tmp_path_factory):
    outcomes, worst = run(build(tmp_path_factory, "lookup_sampling", SAMPLING_PROBE)).split()
    assert int(outcomes) == 3**7 and float(worst) < 1e-12


def test_replay_driver_on_a_copy_stream(tmp_path_factory):
    exe = build(tmp_path_factory, "lookup_replay", path=DRIVER)
    rng = random.Random(7)
    prompt = [rng.randrange(1000) for _ in range(800)]
    streams = [("copy", prompt, prompt[:600]), ("novel", prompt, [rng.randrange(1000) for _ in range(600)])]
    data = exe.parent / "streams.bin"
    with open(data, "wb") as f:
        f.write(struct.pack("<I", len(streams)))
        for name, p, o in streams:
            f.write(struct.pack("<I", len(name)) + name.encode() + struct.pack("<II", len(p), len(o)))
            f.write(struct.pack(f"<{len(p)}i", *p) + struct.pack(f"<{len(o)}i", *o))
    import json

    rows = {
        (r["stream"], r["policy"]): r
        for r in map(json.loads, run(exe, str(data), "3", "0.768", "0.768", "3", "8", "1").splitlines())
    }
    tpr = {k: r["tokens"] / r["rounds"] for k, r in rows.items()}
    assert all(r["tokens"] == 600 for r in rows.values())
    assert tpr[("copy", "lookup")] > 3.9 and tpr[("copy", "lookup+head")] > tpr[("copy", "head")] + 1.0
    assert tpr[("novel", "lookup")] < 1.05 and abs(tpr[("novel", "lookup+head")] - tpr[("novel", "head")]) < 0.05


def test_hooks_in_the_round():
    launch = squash(definition(PROGRAM, r"runtime::RoundHandle\s+ProgramImplCore::launch_mtp_round"))
    assert (
        "std::array<TokenId, family::kMtpDecodeMaximumDrafts> drafts = sequence.mtp_drafts; "
        "std::uint32_t proposed = sequence.mtp_draft_count; "
        "if (!narrow && lookup_drafter.enabled() && !pipeline_stage()) {"
    ) in launch
    assert (
        "proposed = lookup_drafter.choose( lanes[row], row, sequence.ledger, "
        "{sequence.mtp_drafts.data(), std::min(sequence.mtp_draft_count, draft_window)}, "
        "std::min( {draft_window, max_by_budget, capacity - sequence.execution_frontier - 1}), "
        "cfg.token_domain, drafts.data());"
    ) in launch
    assert "std::min({proposed, draft_window, max_by_budget, capacity - sequence.execution_frontier - 1})" in launch
    assert "j < extent ? drafts[j] : sequence.ledger.back();" in launch
    assert "sequence.mtp_drafts[j]" not in launch
    consume = squash(definition(PROGRAM, r"runtime::BatchedGeneratedRound ProgramImplCore::consume_mtp_round"))
    head_path = consume.split("if (!stage_holds_head()) {", 1)[1]
    assert (
        "validate_licensed_tokens(row_tokens); if (!narrow && lookup_drafter.enabled()) { "
        "lookup_drafter.observe(lanes[row], row_tokens, accepted_i); }"
    ) in head_path
    program_h = PROGRAM_H.read_text(encoding="utf-8")
    assert '#include "surogate_fork/lookup_draft.h"' in program_h
    assert "surogate_fork::lookup_draft::Drafter<TokenId> lookup_drafter;" in program_h


def test_premises_the_head_never_reads_the_drafts():
    body = squash(definition(MTP, r"auto mtp_decode_batch_body"))
    uses = [m.start() for m in re.finditer(r"(?<!\.)\bcurrent_drafts\b", body)]
    assert len(uses) == 3, "the drafts: declared, verify inputs, accept frame"
    assert "ops::speculative_prepare_verify_inputs(anchors, current_drafts," in body
    assert ".drafts = current_drafts," in body
    # The head is aligned on the licensed columns and proposes from that state.
    after = body.split("ops::mtp_prepare_next_round(", 1)[1]
    assert "current_drafts" not in after
    assert "card.mtp_forward_decode_batch(alignment_ids, target_hidden," in after
    kernel = squash((KERNELS / "mtp_round.cuh").read_text(encoding="utf-8"))
    assert "alignment_ids[row * T + j] = j < a ? verify_ids[row * T + j + 1] : next_anchors[row];" in kernel
    accept = squash(
        definition(
            KERNELS / "speculative_round.cuh",
            r"__launch_bounds__\(kSamplerBlock\) __global__ void speculative_accept_greedy_drafts_kernel",
        )
    )
    assert "while (a < extent && row_targets[a] == row_drafts[a]) { ++a; }" in accept
    assert "if (u < pd) {" in accept
    assert "sampling_pick_from_support(cand_idx, prob, n_support, d, ur);" in accept
    target = squash(TARGET.read_text(encoding="utf-8"))
    assert "execution.constraints->enqueue(frame.drafts, execution.device.stream);" in target
    constraint = squash(CONSTRAINT.read_text(encoding="utf-8"))
    assert "state->fill_draft_masks({drafts + row * (self.width_ - 1), self.width_ - 1}," in constraint


def test_header_is_fork_owned_and_documented():
    text = HEADER.read_text(encoding="utf-8")
    assert text.startswith("// Fork-owned (ledger T78).")
    for name in ("SUROGATE_FORK_SERVE_LOOKUP_DRAFT", "_MIN_MATCH", "_LONG_MATCH", "_TABLE_LOG2", "_LANES", "_TRACE"):
        assert name in text
