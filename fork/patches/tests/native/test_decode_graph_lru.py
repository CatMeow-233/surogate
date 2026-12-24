"""Ledger topic T136 (ordinary decode graph executables kept as an LRU of K batch sizes), runnable without CUDA.

Upstream instantiates one ordinary and one chained decode graph executable per (batch size, topology class) at
startup and books ordinary_graph_allowance_per_lane_bytes x decode_batch_capacity (x 2 with base rounds) for them.
SUROGATE_FORK_SERVE_GRAPH_LRU=K keeps every definition but executables for at most K batch sizes per round flavor.

The probe compiles, as host C++, upstream's own select_graph_profile, select_graph_topology, install_graph_profile
and instantiate_graph_family cut from program_impl.h, the DecodeGraphProfile/Topology/Family structs cut from
program.h, over a fake executable that accounts device bytes, and the fork header. It drives startup and rounds in
the order prepare_graphs and launch_ordinary_round call them and checks: the fork's qualification issues exactly
upstream's qualifying calls; every round launches an uploaded executable instantiated from the requested profile's
definition, the same sequence as upstream; no flavor ever holds executables for more than K batch sizes, ordinary and
chained families leave together, and the live bytes never pass K full entries (the charged bound); a squeezed device
recovers by evicting further entries. The planner's None branch is cut from layouts_impl.h for the plan arithmetic.
Graph bytes and miss times on a GPU are unmeasured; fork/docs/performance.md gives the 5090 check.
"""

import collections
import math
import os
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
SERVE = REPO / "csrc/src/serve"
RUNTIME = SERVE / "family/impl/runtime"
PROGRAM_IMPL = RUNTIME / "program_impl.h"
PROGRAM = RUNTIME / "program.h"
LAYOUTS = RUNTIME / "layouts_impl.h"
TARGET_SUPPORT = RUNTIME / "target_support.h"
TYPES = SERVE / "api/types.h"
QWEN35_VARIANT_H = SERVE / "targets/qwen3_5/impl/variant.h"
QWEN35_VARIANT = SERVE / "targets/qwen3_5/impl/variant.cpp"
FORK_INCLUDE = REPO / "fork/native/include"
HEADER = FORK_INCLUDE / "surogate_fork/decode_graph_lru.h"
SWITCH = "SUROGATE_FORK_SERVE_GRAPH_LRU"
TRACE = "SUROGATE_FORK_SERVE_GRAPH_LRU_TRACE"
MIB = 1 << 20


def braced(text: str, start: int, where: str) -> str:
    open_at = text.index("{", start)
    depth = 0
    for end in range(open_at, len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            return text[start : end + 1]
    raise AssertionError(f"{where}: unbalanced braces")


def definition(path: Path, signature: str) -> str:
    text = path.read_text(encoding="utf-8")
    match = re.search(signature, text)
    assert match, f"{path.relative_to(REPO)}: no definition matching {signature!r}"
    return braced(text, match.start(), str(path.relative_to(REPO))) + (";" if signature.startswith("struct") else "")


PRELUDE = r"""
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "surogate_fork/decode_graph_lru.h"

namespace probe {
using cudaStream_t = int;
struct Memory { std::size_t live = 0, peak = 0, cap = ~std::size_t{0}; std::uint64_t instantiations = 0; };
Memory memory;
std::vector<std::string> events;   // qualifying calls, in order
bool record_events = false;
std::vector<std::string> round_log;   // syncs, instantiations and uploads of rounds, in order
bool log_rounds = false;

struct DecodeGraphDefinition {
    int id = -1;
    std::size_t bytes = 0;
    bool ready() const noexcept { return id >= 0; }
};

class DecodeGraphExecutable {
public:
    DecodeGraphExecutable() = default;
    ~DecodeGraphExecutable() { reset(); }
    DecodeGraphExecutable(const DecodeGraphExecutable&) = delete;
    DecodeGraphExecutable& operator=(const DecodeGraphExecutable&) = delete;
    DecodeGraphExecutable(DecodeGraphExecutable&& o) noexcept : def_(o.def_), bytes_(o.bytes_), uploaded_(o.uploaded_) {
        o.def_ = -1; o.bytes_ = 0; o.uploaded_ = false;
    }
    DecodeGraphExecutable& operator=(DecodeGraphExecutable&& o) noexcept {
        if (this != &o) { reset(); def_ = o.def_; bytes_ = o.bytes_; uploaded_ = o.uploaded_; o.def_ = -1; o.bytes_ = 0; }
        return *this;
    }
    void instantiate(const DecodeGraphDefinition& d) {
        if (!d.ready()) { throw std::logic_error("cannot instantiate an empty CUDA Graph definition"); }
        reset();   // as the real one: the old executable goes first
        if (memory.live + d.bytes > memory.cap) {
            throw std::runtime_error("CUDA Graph instantiation failed: cudaErrorMemoryAllocation");
        }
        memory.live += d.bytes; memory.peak = std::max(memory.peak, memory.live); ++memory.instantiations;
        if (log_rounds) { round_log.push_back("instantiate"); }
        def_ = d.id; bytes_ = d.bytes; uploaded_ = false;
    }
    bool update(const DecodeGraphDefinition& d) {
        if (!ready() || !d.ready()) { throw std::logic_error("CUDA Graph update requires a definition and executable"); }
        if (record_events) { events.push_back("update " + std::to_string(d.id)); }
        def_ = d.id; uploaded_ = false;
        return false;
    }
    void upload(cudaStream_t) {
        if (!ready()) { throw std::logic_error("cannot upload an empty CUDA Graph executable"); }
        if (record_events) { events.push_back("upload " + std::to_string(def_)); }
        if (log_rounds) { round_log.push_back("upload"); }
        uploaded_ = true;
    }
    void launch(cudaStream_t) {
        if (!ready()) { throw std::logic_error("cannot launch an empty CUDA Graph executable"); }
        if (!uploaded_) { throw std::logic_error("launch before upload"); }
        if (record_events) { events.push_back("launch " + std::to_string(def_)); }
    }
    bool ready() const noexcept { return def_ >= 0; }
    void reset() noexcept {
        if (def_ >= 0) { memory.live -= bytes_; }
        def_ = -1; bytes_ = 0; uploaded_ = false;
    }
    int def() const noexcept { return def_; }
    bool uploaded() const noexcept { return uploaded_; }
private:
    int def_ = -1;
    std::size_t bytes_ = 0;
    bool uploaded_ = false;
};

struct DeviceContext {
    cudaStream_t stream = 7;
    void synchronize() { if (log_rounds) { round_log.push_back("sync"); } }
};
inline bool memory_trace_enabled() noexcept { return false; }
inline void trace_memory_phase(const char*) noexcept {}
"""


def probe_source() -> str:
    program = PROGRAM.read_text(encoding="utf-8")
    structs = "\n".join(
        braced(program, program.index(f"struct {name} {{"), "program.h") + ";"
        for name in ("DecodeGraphProfile", "DecodeGraphTopology", "DecodeGraphFamily")
    )
    select_profile = definition(PROGRAM_IMPL, r"DecodeGraphProfile& select_graph_profile\(DecodeGraphFamily& family")
    select_topology = definition(PROGRAM_IMPL, r"DecodeGraphTopology& select_graph_topology\(DecodeGraphFamily& family")
    install = definition(PROGRAM_IMPL, r"DecodeGraphExecutable& install_graph_profile\(DecodeGraphFamily& family")
    family = definition(PROGRAM_IMPL, r"template <class Prepare>\s*void instantiate_graph_family\(")
    through = definition(TARGET_SUPPORT, r"\[\[nodiscard\]\] inline std::vector<GraphExecutionProfile>\s*graph_profiles_through\(")
    ends = re.search(r"graph_profiles_through\(capacity - 1, (\{[^}]*\})\)",
                     definition(QWEN35_VARIANT, r"std::vector<GraphExecutionProfile> Variant::ordinary_graph_profiles\("))
    assert ends, "qwen3_5 ordinary_graph_profiles no longer calls graph_profiles_through(capacity - 1, {...})"
    return (
        PRELUDE + structs + "\n"
        + "struct GraphExecutionProfile { std::uint32_t min = 0, max = 0, topology_class = 0; };\n"
        + "inline " + through.replace("[[nodiscard]] inline ", "", 1) + "\n"
        + f"std::vector<GraphExecutionProfile> qwen35_profiles(std::uint32_t capacity) {{ return graph_profiles_through(capacity - 1, {ends.group(1)}); }}\n"
        + select_profile + "\n" + select_topology + "\n" + install + "\n" + family + "\n"
        + r"""
} // namespace probe

using namespace probe;
using Cache = surogate_fork::graph_lru::Cache<DecodeGraphFamily>;

struct Engine {
    std::uint32_t lanes = 0, capacity = 0, classes = 1;
    std::size_t flavors = 1;
    std::array<DecodeGraphFamily, 2> ordinary, chained;
    Cache cache;
    DeviceContext device;
    int next_id = 0;
    // Bytes grow with b so a larger b never fits in a smaller victim's room.
    static std::size_t bytes(std::uint32_t b, bool chained) { return (chained ? 6 : 4) * 4096 + b * 512; }

    // prepare_graphs' capture order: b outer, planned profile inner; topology_class = class * limit + (b - 1).
    void capture(DecodeGraphFamily& family, bool is_chained) {
        auto planned = qwen35_profiles(capacity);
        for (std::size_t i = 0; i < planned.size(); ++i) { planned[i].topology_class = static_cast<std::uint32_t>(i % classes); }
        for (std::uint32_t b = 1; b <= lanes; ++b) {
            for (const auto& p : planned) {
                family.profiles.emplace_back();
                DecodeGraphProfile& profile = family.profiles.back();
                profile.batch_size = b;
                profile.min_execution_frontier = p.min;
                profile.max_execution_frontier = p.max;
                profile.topology_class = p.topology_class * lanes + (b - 1U);
                profile.definition.id = next_id++;
                profile.definition.bytes = bytes(b, is_chained);
            }
        }
    }
    Engine(std::uint32_t l, std::uint32_t cap, std::uint32_t cls, std::size_t fl, std::uint32_t k)
        : lanes(l), capacity(cap), classes(cls), flavors(fl) {
        for (std::size_t f = 0; f < flavors; ++f) { capture(ordinary[f], false); capture(chained[f], true); }
        if (k != 0) { cache.configure(k, {&ordinary[0], &ordinary[1]}, {&chained[0], &chained[1]}); }
    }
    // The startup of prepare_graphs: each flavor's ordinary then chained family, then fill.
    void startup() {
        const auto prepare = [&](std::uint32_t frontier, std::uint32_t b) {
            if (record_events) { events.push_back("prepare " + std::to_string(frontier) + " " + std::to_string(b)); }
        };
        const auto sync = [&] { device.synchronize(); };
        for (std::size_t f = 0; f < flavors; ++f) {
            for (DecodeGraphFamily* family : {&ordinary[f], &chained[f]}) {
                if (cache.enabled()) { cache.qualify(f, *family, "ordinary", device.stream, prepare, sync); }
                else { instantiate_graph_family(*family, "ordinary", device, prepare); }
            }
        }
        // fill() is the fork's own step after qualification; its uploads are not qualifying calls.
        const bool recording = record_events;
        record_events = false;
        if (cache.enabled()) { cache.fill(device.stream, sync); }
        record_events = recording;
    }
    // launch_ordinary_round's order: ordinary profile (admit, ensure, install), then with a burst the chained one.
    std::pair<int, int> round(std::size_t f, std::uint32_t b, std::uint32_t frontier, bool burst) {
        DecodeGraphProfile& profile = select_graph_profile(ordinary[f], b, frontier, "ordinary batch");
        if (cache.enabled()) {
            cache.admit(f, profile.batch_size);
            cache.ensure(f, ordinary[f], profile, device.stream, [&] { device.synchronize(); });
        }
        DecodeGraphExecutable& exe = install_graph_profile(ordinary[f], profile, "ordinary batch", device.stream);
        if (exe.def() != profile.definition.id || !exe.uploaded()) { throw std::logic_error("wrong ordinary executable"); }
        exe.launch(device.stream);
        int chained_def = -1;
        if (burst) {
            DecodeGraphProfile& cp = select_graph_profile(chained[f], b, frontier, "ordinary chained batch");
            if (cache.enabled()) { cache.ensure(f, chained[f], cp, device.stream, [&] { device.synchronize(); }); }
            DecodeGraphExecutable& ce = install_graph_profile(chained[f], cp, "ordinary chained batch", device.stream);
            if (ce.def() != cp.definition.id || !ce.uploaded()) { throw std::logic_error("wrong chained executable"); }
            ce.launch(device.stream);
            chained_def = ce.def();
        }
        return {exe.def(), chained_def};
    }
    // Batch sizes of flavor f holding any executable, in either family.
    std::set<std::uint32_t> resident(std::size_t f) const {
        std::set<std::uint32_t> out;
        for (const DecodeGraphFamily* family : {&ordinary[f], &chained[f]}) {
            for (const auto& t : family->topologies) {
                if (t.executable.ready()) { out.insert(t.topology_class % lanes + 1U); }
            }
        }
        return out;
    }
    std::size_t entry_bytes(std::uint32_t b) const { return classes * (bytes(b, false) + bytes(b, true)); }
};

int main(int argc, char** argv) {
    const std::string mode = argv[1];
    using namespace surogate_fork::graph_lru;
    try {
        if (mode == "parse_trace") {
            std::printf("%d\n", int(parse_trace(argc > 2 ? argv[2] : nullptr)));
        } else if (mode == "traced") {
            // argv: lanes capacity classes flavors k rounds seed. Rounds as in "rounds" (pass 1 only), with the
            // syncs, instantiations and uploads logged; stdout: the counters, how many consecutive pairs of syncs
            // enclose exactly one instantiation and its upload (install_graph_profile's own rebuilds on a profile
            // switch are neither synchronized nor counted), then each round's flavor and batch size.
            const std::uint32_t lanes = std::stoul(argv[2]), cap = std::stoul(argv[3]), cls = std::stoul(argv[4]);
            const std::size_t fl = std::stoul(argv[5]);
            const std::uint32_t k = std::stoul(argv[6]);
            const int rounds = std::stoi(argv[7]);
            std::mt19937 rng(std::stoul(argv[8]));
            Engine e(lanes, cap, cls, fl, k);
            e.startup();
            log_rounds = true;
            std::string walk;
            std::uint32_t b = 1 + rng() % lanes;
            for (int r = 0; r < rounds; ++r) {
                const std::uint32_t step = rng() % 10;
                if (step < 3 && b > 1) { --b; } else if (step < 5 && b < lanes) { ++b; } else if (step == 9) { b = 1 + rng() % lanes; }
                const std::uint32_t frontier = rng() % cap;
                const std::size_t f = fl == 2 ? rng() % 2 : 0;
                e.round(f, b, frontier, rng() % 3 != 0);
                walk += " " + std::to_string(f) + ":" + std::to_string(b);
            }
            log_rounds = false;
            std::size_t instantiations = 0, syncs = 0, bracketed = 0;
            std::vector<std::size_t> at;
            for (std::size_t i = 0; i < round_log.size(); ++i) {
                instantiations += round_log[i] == "instantiate";
                if (round_log[i] == "sync") { at.push_back(i); }
            }
            syncs = at.size();
            for (std::size_t j = 0; j + 1 < at.size(); j += 2) {
                bracketed += at[j + 1] == at[j] + 3 && round_log[at[j] + 1] == "instantiate" &&
                             round_log[at[j] + 2] == "upload";
            }
            std::printf("misses=%llu entry_misses=%llu instantiations=%zu syncs=%zu bracketed=%zu\n%s\n",
                        (unsigned long long)e.cache.misses(), (unsigned long long)e.cache.entry_misses(),
                        instantiations, syncs, bracketed, walk.c_str() + 1);
        } else if (mode == "parse") {
            const Setting s = parse(argc > 2 ? argv[2] : nullptr);
            std::printf("%d %u\n", int(s.enabled), s.entries);
        } else if (mode == "booked") {
            std::printf("%u %d\n", booked_batches(std::stoul(argv[2])), int(lowers(std::stoul(argv[2]))));
        } else if (mode == "qualify") {
            // argv: lanes capacity classes flavors k -> the qualifying calls must equal upstream's.
            const std::uint32_t lanes = std::stoul(argv[2]), cap = std::stoul(argv[3]), cls = std::stoul(argv[4]);
            const std::size_t fl = std::stoul(argv[5]);
            const std::uint32_t k = std::stoul(argv[6]);
            std::vector<std::string> upstream, fork;
            std::size_t upstream_peak = 0;
            {
                memory = {}; events.clear(); record_events = true;
                Engine e(lanes, cap, cls, fl, 0); e.startup(); upstream = events; upstream_peak = memory.peak;
            }
            memory = {}; events.clear();
            Engine e(lanes, cap, cls, fl, k); e.startup(); fork = events; record_events = false;
            std::size_t bound = 0;
            for (std::uint32_t b = lanes; b > lanes - std::min(k, lanes); --b) { bound += e.entry_bytes(b); }
            bound *= fl;
            bool filled = true;
            for (std::size_t f = 0; f < fl; ++f) {
                const auto r = e.resident(f);
                filled = filled && r.size() == std::min(k, lanes) && *r.begin() == lanes - std::min(k, lanes) + 1;
                for (const DecodeGraphFamily* family : {&e.ordinary[f], &e.chained[f]}) {
                    for (const auto& t : family->topologies) {
                        if (r.count(t.topology_class % lanes + 1U)) { filled = filled && t.executable.ready(); }
                    }
                }
            }
            std::printf("same=%d calls=%zu upstream_peak=%zu peak=%zu bound=%zu live=%zu filled=%d\n",
                        int(upstream == fork), fork.size(), upstream_peak, memory.peak, bound, memory.live, int(filled));
        } else if (mode == "rounds") {
            // argv: lanes capacity classes flavors k rounds seed squeeze(0/1)
            const std::uint32_t lanes = std::stoul(argv[2]), cap = std::stoul(argv[3]), cls = std::stoul(argv[4]);
            const std::size_t fl = std::stoul(argv[5]);
            const std::uint32_t k = std::stoul(argv[6]);
            const int rounds = std::stoi(argv[7]);
            const unsigned seed = std::stoul(argv[8]);
            const bool squeeze = std::string(argv[9]) == "1";
            std::vector<std::pair<int, int>> launched[2];
            std::uint64_t misses = 0, evictions = 0, retries = 0;
            std::size_t peak_after_startup = 0, bound = 0, max_entries = 0;
            for (int pass = 0; pass < 2; ++pass) {
                memory = {};
                Engine e(lanes, cap, cls, fl, pass == 0 ? 0 : k);
                e.startup();
                memory.peak = memory.live;
                std::mt19937 rng(seed);
                std::uint32_t b = 1 + rng() % lanes;
                for (int r = 0; r < rounds; ++r) {
                    // A random walk of the batch size with jumps, frontiers across the profile bands. With
                    // `squeeze`, the first 200 rounds stay at small batch sizes, then another allocation takes
                    // the room they left (pass 1 only), so a later large miss no longer fits in its victim's.
                    const std::uint32_t step = rng() % 10;
                    if (step < 3 && b > 1) { --b; } else if (step < 5 && b < lanes) { ++b; } else if (step == 9) { b = 1 + rng() % lanes; }
                    if (squeeze && r < 200) { b = 1 + b % std::max(1U, lanes / 4); }
                    if (squeeze && r == 200 && pass == 1) { memory.cap = memory.live; }
                    const std::uint32_t frontier = rng() % cap;
                    const std::size_t f = fl == 2 ? rng() % 2 : 0;
                    launched[pass].push_back(e.round(f, b, frontier, rng() % 3 != 0));
                    if (pass == 1) {
                        for (std::size_t g = 0; g < fl; ++g) {
                            const auto res = e.resident(g);
                            max_entries = std::max(max_entries, res.size());
                            for (const std::uint32_t x : res) {
                                if (!e.cache.residency(g).contains(x)) { throw std::logic_error("executable outside the LRU"); }
                            }
                        }
                    }
                }
                if (pass == 1) {
                    misses = e.cache.misses(); evictions = e.cache.evictions(); retries = e.cache.retries();
                    peak_after_startup = memory.peak;
                    for (std::uint32_t x = lanes; x > lanes - std::min(k, lanes); --x) { bound += e.entry_bytes(x); }
                    bound *= fl;
                }
            }
            std::printf("same=%d misses=%llu evictions=%llu retries=%llu peak=%zu bound=%zu max_entries=%zu\n",
                        int(launched[0] == launched[1]), (unsigned long long)misses, (unsigned long long)evictions,
                        (unsigned long long)retries, peak_after_startup, bound, max_entries);
        } else if (mode == "starved") {
            // Nothing fits even after every other entry is gone: the error reaches the round.
            memory = {};
            Engine e(16, 2304, 1, 1, 4);
            e.startup();
            e.round(0, 16, 0, false);   // resident: no allocation
            memory.cap = 0;             // nothing fits any more
            try { e.round(0, 1, 0, false); std::printf("no throw\n"); }
            catch (const std::runtime_error&) {
                std::printf("threw entries=%zu live=%zu\n", e.cache.residency(0).order().size(), memory.live);
            }
        } else if (mode == "trace") {
            // argv: k; stdin: batch sizes; prints the misses of the fork's Residency.
            Residency r; r.configure(std::stoul(argv[2]));
            unsigned long long misses = 0; unsigned b;
            while (std::scanf("%u", &b) == 1) { if (!r.contains(b)) { ++misses; } r.touch(b); }
            std::printf("%llu\n", misses);
        }
    } catch (const std::invalid_argument& error) {
        std::printf("invalid: %s\n", error.what());
    } catch (const std::exception& error) {
        std::printf("error: %s\n", error.what());
        return 3;
    }
}
"""
    )


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not compiler:
        pytest.skip("no C++ compiler to build the graph LRU probe")
    work = tmp_path_factory.mktemp("decode_graph_lru")
    (work / "probe.cpp").write_text(probe_source(), encoding="utf-8")
    build = subprocess.run([compiler, "-std=c++20", "-O1", "-Wall", f"-I{FORK_INCLUDE}", str(work / "probe.cpp"),
                            "-o", str(work / "probe")], capture_output=True, text=True, timeout=180)
    assert build.returncode == 0, build.stderr[-3000:]

    def run(*args: str, switch=None, stdin=None, trace=None, stderr=False):
        env = {k: v for k, v in os.environ.items() if not k.startswith(SWITCH)}
        if switch is not None:
            env[SWITCH] = switch
        if trace is not None:
            env[TRACE] = trace
        done = subprocess.run([str(work / "probe"), *args], env=env, capture_output=True, text=True,
                              timeout=120, input=stdin)
        assert done.returncode == 0, done.stdout + done.stderr
        return (done.stdout.strip(), done.stderr) if stderr else done.stdout.strip()

    return run


def fields(line: str) -> dict:
    return {k: int(v) for k, v in (item.split("=") for item in line.split())}


# -- the switch --------------------------------------------------------------------------------------------------


def test_unset_is_upstream(probe):
    assert probe("parse") == "0 0"
    assert probe("booked", "128") == "128 0"


@pytest.mark.parametrize("value, entries", [("1", 1), ("32", 32), ("0128", 128), ("4096", 4096)])
def test_values(probe, value, entries):
    assert probe("parse", value) == f"1 {entries}"


@pytest.mark.parametrize("value", ["", "0", "-1", "4097", "32 ", " 32", "abc", "1e3", "99999"])
def test_malformed_values_are_refused(probe, value):
    out = probe("parse", value)
    assert out.startswith("invalid: ") and SWITCH in out


def test_booked_batches_and_the_log_line(probe):
    assert probe("booked", "128", switch="32") == "32 1"
    assert probe("booked", "16", switch="32") == "16 0"     # K >= capacity: upstream's booking, cache off
    assert probe("booked", "32", switch="32") == "32 0"
    assert probe("booked", "200", switch="300") == "200 0"


def test_trace_switch(probe):
    assert probe("parse_trace") == "0"
    assert probe("parse_trace", "1") == "1"


@pytest.mark.parametrize("value", ["0", "", "yes", "true", " 1", "2"])
def test_trace_switch_refuses_other_values(probe, value):
    # Presence alone does not turn the trace on: "=0" or "" are refused, naming the switch.
    out = probe("parse_trace", value)
    assert out.startswith("invalid: ") and TRACE in out


# -- startup -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("lanes, classes, flavors, k", [(16, 1, 1, 4), (32, 2, 1, 8), (24, 1, 2, 5), (8, 3, 2, 1)])
def test_qualification_is_upstreams_and_holds_k_entries(probe, lanes, classes, flavors, k):
    got = fields(probe("qualify", str(lanes), "2304", str(classes), str(flavors), str(k)))
    # The same qualifying calls (update, upload, prepare, launch) in the same order as instantiate_graph_family.
    assert got["same"] == 1 and got["calls"] > 0
    # Never more than K full entries a flavor: the K largest batch sizes, which fill() leaves resident.
    assert got["peak"] <= got["bound"]
    assert got["live"] == got["bound"] and got["filled"] == 1
    assert got["upstream_peak"] > got["peak"]


# -- rounds ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("lanes, classes, flavors, k, seed", [(32, 1, 1, 8, 1), (48, 2, 2, 6, 2), (16, 1, 2, 1, 3),
                                                             (128, 1, 1, 32, 4)])
def test_rounds_launch_upstreams_executables_within_k_entries(probe, lanes, classes, flavors, k, seed):
    got = fields(probe("rounds", str(lanes), "2304", str(classes), str(flavors), str(k), "3000", str(seed), "0"))
    # Every round launches an uploaded executable built from its profile's definition, as upstream does.
    assert got["same"] == 1
    assert got["misses"] > 0 and got["evictions"] > 0 and got["retries"] == 0
    # At most K batch sizes a flavor, ordinary and chained leaving together, and the live bytes inside the charge.
    assert got["max_entries"] <= k
    assert got["peak"] <= got["bound"]


def test_a_squeezed_device_evicts_further_and_recovers(probe):
    got = fields(probe("rounds", "32", "2304", "1", "2", "8", "3000", "5", "1"))
    assert got["same"] == 1 and got["retries"] > 0
    assert got["peak"] <= got["bound"]


def test_with_nothing_left_to_evict_the_error_reaches_the_round(probe):
    out = probe("starved")
    assert out.startswith("threw"), out
    # Every other entry was released first (live bytes 0); only the round's own batch size is left in the LRU.
    assert fields(out.split(" ", 1)[1]) == {"entries": 1, "live": 0}


def miss_lines(stderr: str) -> list[dict]:
    lines = [line for line in stderr.splitlines() if line.startswith("graph-lru: miss ")]
    return [dict(item.split("=", 1) for item in line.split("(")[0].split() if "=" in item) for line in lines]


@pytest.mark.parametrize("lanes, classes, flavors, k, seed", [(32, 1, 1, 8, 1), (48, 2, 2, 6, 2), (128, 1, 1, 32, 4)])
def test_trace_lines_count_entry_misses_and_time_the_upload(probe, lanes, classes, flavors, k, seed):
    out, err = probe("traced", str(lanes), "2304", str(classes), str(flavors), str(k), "3000", str(seed),
                     trace="1", stderr=True)
    counters, walk = out.split("\n")
    got = fields(counters)
    lines = miss_lines(err)
    # One line per executable the LRU instantiates; each one timed between a sync before the clock starts and a
    # sync after the upload, so the figure holds the upload's device time. (install_graph_profile's own rebuilds on
    # a profile switch inside a class are upstream's and are neither synchronized nor printed.)
    assert len(lines) == got["misses"] == got["bracketed"] > 0
    assert got["syncs"] == 2 * got["misses"] and got["instantiations"] >= got["misses"]
    # entry=new on the ordinary family marks exactly the rounds whose batch size was not resident: the unit of the
    # simulation (an OrderedDict over the rounds' batch sizes, per flavor, starting from the K largest batch sizes
    # that startup leaves resident). With bursts and classes there are more lines than entry misses.
    rounds = [tuple(map(int, item.split(":"))) for item in walk.split()]
    startup = range(lanes - k + 1, lanes + 1)
    expected = sum(ordered_dict_misses([b for f, b in rounds if f == g], k, startup) for g in range(flavors))
    new_ordinary = [x for x in lines if x["entry"] == "new" and x["family"] == "ordinary"]
    assert len(new_ordinary) == got["entry_misses"] == expected
    assert len(lines) > len(new_ordinary)
    assert {x["family"] for x in lines} == {"ordinary", "chained"}


def test_without_the_trace_rounds_never_synchronize(probe):
    out, err = probe("traced", "32", "2304", "1", "1", "8", "3000", "1", stderr=True)
    got = fields(out.split("\n")[0])
    assert got["misses"] > 0 and got["syncs"] == 0 and "graph-lru:" not in err


# -- the LRU against the simulation of the analysis (open-loop Poisson load, cap 128) -----------------------------


def poisson_batch_sizes(mean_active: int, rounds: int, mean_len: int = 512, cap: int = 128, seed: int = 1):
    rng = random.Random(seed)
    lam = mean_active / mean_len
    active, out = [], []
    for _ in range(rounds):
        n, threshold, p = 0, math.exp(-lam), 1.0
        while True:
            p *= rng.random()
            if p < threshold:
                break
            n += 1
        for _ in range(n):
            if len(active) < cap:
                active.append(int(rng.expovariate(1 / mean_len)) + 1)
        active = [a - 1 for a in active if a > 1]
        if active:
            out.append(len(active))
    return out


def ordered_dict_misses(sizes, k, resident=()):
    lru, misses = collections.OrderedDict((b, 1) for b in resident), 0
    for b in sizes:
        if b in lru:
            lru.move_to_end(b)
        else:
            misses += 1
            lru[b] = 1
            if len(lru) > k:
                lru.popitem(last=False)
    return misses


@pytest.mark.parametrize("mean_active, k", [(100, 32), (64, 32), (100, 24), (16, 8)])
def test_residency_is_an_lru(probe, mean_active, k):
    sizes = poisson_batch_sizes(mean_active, 40000)
    misses = int(probe("trace", str(k), stdin=" ".join(map(str, sizes))))
    assert misses == ordered_dict_misses(sizes, k)
    # The analysis's figures (0.56 % of rounds at 100 lanes and K=32, 1.0 % at K=24) are a model, not a measurement;
    # here only their order of magnitude is held.
    assert misses / len(sizes) < 0.05


# -- the plan ----------------------------------------------------------------------------------------------------


def none_branch() -> str:
    text = LAYOUTS.read_text(encoding="utf-8")
    start = text.index("if (impl->speculative_backend == SpeculativeBackend::None) {")
    block = braced(text, start, "layouts_impl.h None branch")
    return block[block.index("{") + 1 : -1]


PLAN = r"""
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include "surogate_fork/decode_graph_lru.h"
namespace sinfer {
inline constexpr std::int32_t kMaximumBatchColumns = 128;
enum class SpeculativeBackend : std::uint8_t { None, Mtp, DFlash };
enum class WeightsProfile { Nvfp4, GroupwiseInt };
"""


def plan_source() -> str:
    types = TYPES.read_text(encoding="utf-8")
    capacity_one = braced(types, types.index("[[nodiscard]] constexpr std::uint32_t decode_batch_capacity("), "types.h")
    capacity_two = braced(types, types.index("[[nodiscard]] inline std::uint32_t decode_batch_capacity("), "types.h")
    per_lane = definition(QWEN35_VARIANT_H, r"\[\[nodiscard\]\] static constexpr std::size_t\s*ordinary_graph_allowance_per_lane_bytes\(")
    per_lane = per_lane.replace("static constexpr", "constexpr", 1)
    mul = definition(LAYOUTS, r"std::size_t checked_mul\(std::size_t a, std::size_t b, const char\* label\)")
    return (
        PLAN + capacity_one + "\n" + capacity_two + "\n" + per_lane + "\n" + mul + "\n"
        + "template <class V> std::size_t ordinary_graph_allowance_per_lane_bytes(WeightsProfile p) "
          "{ return ordinary_graph_allowance_per_lane_bytes(p); }\nstruct Variant {};\n"
        + r"""
struct Impl {
    std::uint32_t max_concurrency = 0;
    SpeculativeBackend speculative_backend = SpeculativeBackend::None;
    WeightsProfile weights_profile = WeightsProfile::Nvfp4;
    bool base_rounds = false;
    std::size_t graph_allowance_bytes = 0;
};
std::size_t plan(std::uint32_t lanes, bool base_rounds, bool groupwise) {
    Impl storage{lanes, SpeculativeBackend::None, groupwise ? WeightsProfile::GroupwiseInt : WeightsProfile::Nvfp4,
                 base_rounds};
    Impl* impl = &storage;
"""
        + none_branch()
        + r"""
    return impl->graph_allowance_bytes;
}
}  // namespace sinfer
int main(int, char** argv) {
    try {
        std::printf("%zu\n", sinfer::plan(std::stoul(argv[1]), argv[2][0] == '1', argv[3][0] == '1'));
    } catch (const std::invalid_argument& e) { std::printf("invalid: %s\n", e.what()); }
}
"""
    )


@pytest.fixture(scope="module")
def planner(tmp_path_factory):
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not compiler:
        pytest.skip("no C++ compiler to build the plan probe")
    work = tmp_path_factory.mktemp("decode_graph_lru_plan")
    (work / "plan.cpp").write_text(plan_source(), encoding="utf-8")
    build = subprocess.run([compiler, "-std=c++20", "-O1", f"-I{FORK_INCLUDE}", str(work / "plan.cpp"),
                            "-o", str(work / "plan")], capture_output=True, text=True, timeout=120)
    assert build.returncode == 0, build.stderr[-3000:]

    def run(lanes, base, groupwise=False, switch=None) -> int:
        env = {k: v for k, v in os.environ.items() if not k.startswith(SWITCH)}
        if switch is not None:
            env[SWITCH] = switch
        out = subprocess.run([str(work / "plan"), str(lanes), "1" if base else "0", "1" if groupwise else "0"],
                             env=env, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        return int(out) if out.isdigit() else out

    return run


def test_plan_unset_is_upstream(planner):
    assert planner(128, False) == 128 * 12 * MIB          # 1.5 GiB on the all-NVFP4 27B board
    assert planner(128, True) == 2 * 128 * 12 * MIB       # both round flavors
    assert planner(64, False, groupwise=True) == 64 * 24 * MIB
    assert planner(200, False) == 128 * 12 * MIB          # lanes past 128 share graphs


def test_plan_books_k_entries(planner):
    assert planner(128, False, switch="32") == 32 * 12 * MIB
    assert planner(128, True, switch="32") == 2 * 32 * 12 * MIB
    assert planner(128, False, groupwise=True, switch="24") == 24 * 24 * MIB
    assert planner(16, True, switch="32") == planner(16, True)      # K >= capacity: upstream's
    # Calculated, not measured: 1.125 GiB freed at 128 lanes and K = 32, 36,864 FP8 KV tokens at 32 KiB a token.
    freed = planner(128, False) - planner(128, False, switch="32")
    assert freed == 96 * 12 * MIB and freed // (32 * 1024) == 36864


def test_plan_refuses_a_malformed_value(planner):
    out = planner(128, False, switch="0")
    assert isinstance(out, str) and out.startswith("invalid: ") and SWITCH in out


# -- pins: the hooks ---------------------------------------------------------------------------------------------


def test_hooks():
    impl = PROGRAM_IMPL.read_text(encoding="utf-8")
    # Round: admit then ensure before install_graph_profile for the ordinary profile, ensure before the chained one.
    ordinary = impl.index('select_graph_profile(graphs, static_cast<std::uint32_t>(lanes.size()),\n'
                          '                                     maximum_frontier, "ordinary batch");')
    admit = impl.index("ordinary_graph_lru.admit(base_round ? 1 : 0, profile.batch_size);", ordinary)
    ensure = impl.index("ordinary_graph_lru.ensure(base_round ? 1 : 0, graphs, profile, device.stream,\n"
                        "                                          [&] { device.synchronize(); });", admit)
    install = impl.index('install_graph_profile(graphs, profile, "ordinary batch", device.stream)', ordinary)
    assert ordinary < admit < ensure < install
    chained_install = impl.index('install_graph_profile(chained_graphs, chained_profile, "ordinary chained batch"')
    chained_ensure = impl.index("ordinary_graph_lru.ensure(base_round ? 1 : 0, chained_graphs, chained_profile")
    assert install < chained_ensure < chained_install
    # Startup: both ordinary families qualified through the LRU when it is on, then fill(), before the footprint check.
    assert impl.count("ordinary_graph_lru.qualify(flavor, ") == 2
    fill = impl.index("ordinary_graph_lru.fill(device.stream, synchronize_device);")
    assert fill < impl.index('trace_memory_phase("decode graphs captured");')
    assert "surogate_fork::graph_lru::lowers(batch_capacity)" in impl
    assert "surogate_fork::graph_lru::refuse_unattributed(lru_plan, batch_capacity)" in impl
    assert "surogate_fork::graph_lru::refusal_note(lru_plan, batch_capacity)" in impl
    # The executor's flavor index is the families' (rounds, base_rounds) order.
    assert "constexpr std::array<bool, 2> kRoundFlavors{false, true};" in impl
    assert "return base_round ? base_rounds : rounds;" in PROGRAM.read_text(encoding="utf-8")
    assert "surogate_fork::graph_lru::Cache<DecodeGraphFamily> ordinary_graph_lru;" in PROGRAM.read_text(encoding="utf-8")
    layouts = LAYOUTS.read_text(encoding="utf-8")
    assert "surogate_fork::graph_lru::booked_batches( // ledger T136" in none_branch()
    assert "(void)surogate_fork::graph_lru::setting(); // ledger T136" in layouts
    # The real executable frees itself before instantiating, which a miss relies on to reuse its victim's room.
    core = (SERVE / "core/decode_graph.cpp").read_text(encoding="utf-8")
    body = definition(SERVE / "core/decode_graph.cpp", r"void DecodeGraphExecutable::instantiate\(")
    assert body.index("reset();") < body.index("cudaGraphInstantiate(")
    assert "throw std::runtime_error(\"CUDA Graph instantiation failed" in core
    assert "throw std::runtime_error(\"CUDA Graph upload failed" in core
