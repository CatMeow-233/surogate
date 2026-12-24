"""Ledger topic T85 (the per-lane MTP graph allowance at long contexts), runnable without CUDA.

layouts_impl.h books an MTP plan's CUDA graph memory per exact batch size as the sum over topology classes of the
largest per-profile figure: 12 MiB a lane when the profile's final window is at most 4096 tokens, 82 MiB above.
SUROGATE_FORK_SERVE_MTP_GRAPH_MIB=N books N MiB for the long profiles instead. The probe compiles, as host C++,
the planner's own MTP branch cut from layouts_impl.h (with graph_topology_allowance and checked_mul from the same
file, graph_profiles_through from target_support.h, decode_batch_capacity from api/types.h and qwen3_5's
mtp_graph_profiles from its variant.cpp) and the fork header, and checks the allowance on qwen3_5 MTP plans: unset
is upstream's figure (2.56 GiB at 32 lanes and capacity 8192), set is N MiB a lane. The header's parsing, its
refusal note and its KV-sizing backend are checked on their own. The pins check the three hooks. Graph bytes
actually captured are GPU-unverified; fork/docs/performance.md gives the 5090 measurement.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
SERVE = REPO / "csrc/src/serve"
LAYOUTS = SERVE / "family/impl/runtime/layouts_impl.h"
PROGRAM = SERVE / "family/impl/runtime/program_impl.h"
REGISTRY = SERVE / "targets/registry.cpp"
TARGET_SUPPORT = SERVE / "family/impl/runtime/target_support.h"
TYPES = SERVE / "api/types.h"
QWEN35_VARIANT = SERVE / "targets/qwen3_5/impl/variant.cpp"
FORK_INCLUDE = REPO / "fork/native/include"
SWITCH = "SUROGATE_FORK_SERVE_MTP_GRAPH_MIB"
MIB = 1 << 20


def braced(text: str, start: int, where: str) -> str:
    """The text from `start` through the brace that closes the first `{` at or after it."""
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
    return braced(text, match.start(), str(path.relative_to(REPO)))


def mtp_branch() -> str:
    text = LAYOUTS.read_text(encoding="utf-8")
    start = text.index("} else if (impl->speculative_backend == SpeculativeBackend::Mtp) {")
    block = braced(text, start + 2, "layouts_impl.h MTP branch")
    return block[block.index("{") + 1 : -1]


PRELUDE = r"""
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "surogate_fork/mtp_graph_allowance.h"

namespace sinfer {
inline constexpr std::int32_t kMaximumBatchColumns = 128;
enum class SpeculativeBackend : std::uint8_t { None, Mtp, DFlash };
struct GraphExecutionProfile { std::uint32_t min = 0, max = 0, topology_class = 0; };
"""


def probe_source() -> str:
    types = TYPES.read_text(encoding="utf-8")
    capacity_one = braced(types, types.index("[[nodiscard]] constexpr std::uint32_t decode_batch_capacity("), "types.h")
    capacity_two = braced(types, types.index("[[nodiscard]] inline std::uint32_t decode_batch_capacity("), "types.h")
    through = definition(TARGET_SUPPORT, r"\[\[nodiscard\]\] inline std::vector<GraphExecutionProfile>\s*graph_profiles_through\(")
    profiles = definition(QWEN35_VARIANT, r"std::vector<GraphExecutionProfile> Variant::mtp_graph_profiles\(")
    profiles = profiles.replace("Variant::mtp_graph_profiles", "mtp_graph_profiles", 1)
    profiles = profiles.replace("family::graph_profiles_through", "graph_profiles_through")
    mul = definition(LAYOUTS, r"std::size_t checked_mul\(std::size_t a, std::size_t b, const char\* label\)")
    add = definition(LAYOUTS, r"std::size_t checked_add\(std::size_t a, std::size_t b, const char\* label\)")
    topology = definition(LAYOUTS, r"template <class ProfileAllowance>\s*std::size_t graph_topology_allowance\(")
    return (
        PRELUDE
        + capacity_one + "\n" + capacity_two + "\n"
        + "inline " + through.replace("[[nodiscard]] inline ", "", 1) + "\n"
        + profiles + "\n"
        + "constexpr std::size_t kMiB = 1024ULL * 1024ULL;\n"
        + mul + "\n" + add + "\n" + topology + "\n"
        + r"""
struct Impl {
    std::uint32_t capacity = 0, draft_window = 0, max_concurrency = 0;
    SpeculativeBackend speculative_backend = SpeculativeBackend::Mtp;
    std::size_t graph_allowance_bytes = 0;
};
std::size_t plan(std::uint32_t lanes, std::uint32_t capacity, std::uint32_t draft_window) {
    Impl storage{capacity, draft_window, lanes};
    Impl* impl = &storage;
"""
        + mtp_branch()
        + r"""
    return impl->graph_allowance_bytes;
}
}  // namespace sinfer

int main(int argc, char** argv) {
    const std::string mode = argv[1];
    using namespace surogate_fork::mtp_graph_allowance;
    try {
        if (mode == "plan") {
            std::printf("%zu\n", sinfer::plan(std::stoul(argv[2]), std::stoul(argv[3]), std::stoul(argv[4])));
        } else if (mode == "parse") {
            const Setting s = parse(argc > 2 ? argv[2] : nullptr);
            std::printf("%d %llu\n", int(s.overridden), static_cast<unsigned long long>(s.long_mib));
        } else if (mode == "note") {
            std::printf("[%s]\n", refusal_note(std::string(argv[2]) == "mtp", std::stoull(argv[3]),
                                               std::stoull(argv[4]), std::stoull(argv[5]),
                                               std::string(argv[6]) == "1").c_str());
        } else if (mode == "backend") {
            using B = sinfer::SpeculativeBackend;
            const std::uint64_t capacity = std::stoull(argv[2]);
            std::printf("%d %d %d %d %d %d\n", int(kv_sizing_backend(B::Mtp, capacity)),
                        int(kv_sizing_backend(B::None, capacity)), int(kv_sizing_backend(B::DFlash, capacity)),
                        int(refuse_unattributed(true, capacity)), int(refuse_unattributed(false, capacity)),
                        int(lowers(capacity)));
        }
    } catch (const std::invalid_argument& error) {
        std::printf("invalid: %s\n", error.what());
    }
}
"""
    )


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not compiler:
        pytest.skip("no C++ compiler to build the allowance probe")
    work = tmp_path_factory.mktemp("mtp_graph_allowance")
    (work / "probe.cpp").write_text(probe_source(), encoding="utf-8")
    build = subprocess.run([compiler, "-std=c++20", "-O1", f"-I{FORK_INCLUDE}", str(work / "probe.cpp"),
                            "-o", str(work / "probe")], capture_output=True, text=True, timeout=120)
    assert build.returncode == 0, build.stderr[-3000:]

    def run(*args: str, switch=None) -> subprocess.CompletedProcess:
        env = {k: v for k, v in os.environ.items() if k not in (SWITCH, "SUROGATE_SERVE_DFLASH_MAX_LANES")}
        if switch is not None:
            env[SWITCH] = switch
        return subprocess.run([str(work / "probe"), *args], env=env, capture_output=True, text=True,
                              timeout=10, check=True)

    return run


def allowance(probe, lanes, capacity, window, switch=None) -> int:
    return int(probe("plan", str(lanes), str(capacity), str(window), switch=switch).stdout)


@pytest.mark.parametrize("window", [1, 2, 3, 5])
def test_unset_is_upstreams_figure(probe, window):
    # The planner's own numbers: 82 MiB a lane once a profile's window passes 4096, 12 below.
    assert allowance(probe, 32, 8192, window) == 32 * 82 * MIB          # 2.56 GiB, PATCHES.md #153
    assert allowance(probe, 64, 32768, window) == 64 * 82 * MIB
    assert allowance(probe, 128, 2304, window) == 128 * 12 * MIB        # the 2304-token board: untouched
    assert allowance(probe, 200, 8192, window) == 128 * 82 * MIB        # lanes past 128 share graphs


@pytest.mark.parametrize("value", ["16", "24", "82", "120"])
def test_set_books_its_mib_a_lane_at_long_contexts(probe, value):
    n = int(value)
    assert allowance(probe, 32, 8192, 2, value) == 32 * n * MIB
    assert allowance(probe, 64, 32768, 3, value) == 64 * n * MIB
    # Plans that never pass 4096 are not changed, whatever the value.
    assert allowance(probe, 128, 2304, 1, value) == allowance(probe, 128, 2304, 1)
    assert allowance(probe, 8, 4096, 1, value) == allowance(probe, 8, 4096, 1)


def test_values_under_twelve_book_the_short_profiles_figure(probe):
    # The class takes the larger figure, and every plan holds short profiles.
    assert allowance(probe, 32, 8192, 2, "4") == 32 * 12 * MIB


def test_calculated_gain_at_32_lanes(probe):
    upstream = allowance(probe, 32, 8192, 2)
    assert upstream == int(2.5625 * (1 << 30))
    # At 16 MiB (about 1.7x the 9.0-9.4 MiB a lane #153 recorded on the 35B), 2.06 GiB back to KV,
    # 67,584 FP8 tokens at the 27B's 32 KiB a token. Calculated, not measured.
    freed = upstream - allowance(probe, 32, 8192, 2, "16")
    assert freed == 66 * 32 * MIB
    assert freed // (32 * 1024) == 67584


@pytest.mark.parametrize("raw", ["0", "-1", "", "12.5", "1e3", "65537", " 16", "16 ", "abc", "1000000"])
def test_invalid_values_throw(probe, raw):
    out = probe("parse", raw).stdout
    assert out.startswith("invalid: " + SWITCH), out


def test_parse(probe):
    assert probe("parse").stdout.split() == ["0", "82"]
    assert probe("parse", "1").stdout.split() == ["1", "1"]
    assert probe("parse", "65536").stdout.split() == ["1", "65536"]


def test_invalid_switch_refuses_the_plan(probe):
    assert probe("plan", "32", "8192", "2", switch="lots").stdout.startswith("invalid: " + SWITCH)


def test_refusal_note(probe):
    assert probe("note", "mtp", "8192", str(300 * MIB), "32", "1").stdout.strip() == "[]"   # unset: upstream message
    assert probe("note", "none", "8192", str(300 * MIB), "32", "1", switch="8").stdout.strip() == "[]"
    # Where the switch does not lower the allowance, upstream's message stays.
    assert probe("note", "mtp", "2304", str(300 * MIB), "32", "1", switch="8").stdout.strip() == "[]"
    assert probe("note", "mtp", "8192", str(300 * MIB), "32", "1", switch="82").stdout.strip() == "[]"
    note = probe("note", "mtp", "8192", str(300 * MIB), "32", "1", switch="8").stdout
    # A value under 12 books 12, and the note names the figure booked, not the value.
    assert f"{SWITCH}=8 booked 12 MiB a lane" in note and "about 10 MiB a lane over 32 lanes" in note
    assert "raise the value or unset it" in note and "other processes" not in note
    assert f"{SWITCH}=16 booked 16 MiB a lane" in probe("note", "mtp", "8192", str(600 * MIB), "32", "1",
                                                         switch="16").stdout
    assert "other processes" in probe("note", "mtp", "8192", str(300 * MIB), "32", "0", switch="8").stdout


def backend(probe, capacity, switch=None):
    # Mtp None DFlash -> sized as; refuse_unattributed(mtp plan), (other plan); lowers
    return probe("backend", str(capacity), switch=switch).stdout.split()


def test_kv_sizing_backend_and_unattributed_refusal(probe):
    assert backend(probe, 8192) == ["1", "0", "2", "0", "0", "0"]
    assert backend(probe, 8192, "16") == ["0", "0", "2", "1", "0", "1"]
    assert backend(probe, 8192, "4") == ["0", "0", "2", "1", "0", "1"]


@pytest.mark.parametrize("capacity", [2304, 4096])
@pytest.mark.parametrize("value", ["4", "16", "81"])
def test_short_contexts_stay_upstream(probe, capacity, value):
    # The allowance is upstream's there, so the adapter banks are not counted (kv_capacity.h: counting
    # them refused MTP plans that serve) and an unattributed excess only warns, as upstream.
    assert backend(probe, capacity, value) == ["1", "0", "2", "0", "0", "0"]


@pytest.mark.parametrize("value", ["82", "120"])
def test_values_that_do_not_lower_stay_upstream(probe, value):
    assert backend(probe, 32768, value) == ["1", "0", "2", "0", "0", "0"]


@pytest.mark.parametrize("value", ["4", "12", "16", "81", "82", "120"])
def test_lowers_is_exactly_where_the_planner_books_less(probe, value):
    # The two couplings follow lowers(capacity); it must hold exactly where the planner's own MTP branch
    # books less than upstream, for every window and lane count.
    for capacity in [64, 2048, 4095, 4096, 4097, 4100, 8192, 40960]:
        lowers = backend(probe, capacity, value)[5] == "1"
        for window in [1, 2, 3, 5]:
            for lanes in [1, 32]:
                lower = allowance(probe, lanes, capacity, window, value) < allowance(probe, lanes, capacity, window)
                assert lowers == lower, (value, capacity, window, lanes)


def test_every_mtp_profile_list_ends_at_capacity_minus_one():
    # lowers() reads a long profile off the capacity alone: the last profile ends at capacity - 1, so its
    # final window is the capacity. program_impl.h enforces that endpoint (validate_graph_profiles).
    assert 'validate_graph_profiles(planned_profiles, capacity - 1, "MTP");' in flat(PROGRAM)
    for variant in sorted((SERVE / "targets").glob("*/impl/variant.cpp")):
        body = variant.read_text(encoding="utf-8")
        match = re.search(r"Variant::mtp_graph_profiles\(", body)
        if match:
            block = " ".join(braced(body, match.start(), str(variant)).split())
            returns = re.findall(r"return ([^;]*);", block)
            assert all(r == "{}" or re.fullmatch(r"(family::)?graph_profiles_through\(capacity - 1, ends\)", r)
                       for r in returns), (variant, returns)


def flat(path: Path) -> str:
    return " ".join(path.read_text(encoding="utf-8").split())


def test_layouts_hook():
    text = flat(LAYOUTS)
    assert '#include "surogate_fork/mtp_graph_allowance.h"' in text
    assert ("return final_visible <= 4096 ? 12ULL * kMiB : surogate_fork::mtp_graph_allowance::long_context_bytes( "
            "// ledger T85 82ULL * kMiB);") in text
    # The ordinary and DFlash figures stay upstream's.
    assert "return (final_visible <= 4096 ? 64ULL : 96ULL) * kMiB;" in text


def test_program_hook_refuses_loudly():
    text = flat(PROGRAM)
    assert '#include "surogate_fork/mtp_graph_allowance.h"' in text
    assert "const bool mtp_plan = speculative_backend == SpeculativeBackend::Mtp; // ledger T85" in text
    # T136 shares the condition and the message (its own refusal for a plan its switch lowered).
    assert ("if (!prepared.attributed && !surogate_fork::mtp_graph_allowance::refuse_unattributed(mtp_plan, capacity) &&"
            in text)
    assert ('std::to_string(graph_allowance_bytes) + " bytes" + surogate_fork::mtp_graph_allowance::refusal_note( '
            "mtp_plan, capacity, consumed, batch_capacity, prepared.attributed) +") in text
    # `capacity` is the plan's per-sequence capacity, the one the planner booked the allowance for.
    assert "capacity(plan.capacity)" in text
    # The figure compared is the one the planner booked, and it is checked once per process.
    assert "graph_allowance_bytes(plan.graph_allowance_bytes)" in text
    assert "if (consumed > graph_allowance_bytes) {" in text


def test_registry_hook():
    text = flat(REGISTRY)
    assert '#include "surogate_fork/mtp_graph_allowance.h"' in text
    assert ("runtime::kv_sizing_free_bytes( kv_policy, surogate_fork::mtp_graph_allowance::kv_sizing_backend("
            "effective.speculative.backend, // ledger T85 effective.max_context), free_before_adapter_banks, "
            "free_after_adapter_banks);") in text
    # The plan is built from the same options, so effective.max_context is the planner's capacity.
    assert "Target::make_sequence_planner(device, effective, weights_profile, geometry," in text
    assert ".capacity = options.max_context," in flat(LAYOUTS)
    assert text.count("kv_sizing_free_bytes(") == 1
    # The switch is read before anything heavy, whatever the backend: a typo refuses before the weights load.
    start = text.index("ConstructedTarget construct_registered(")
    check = text.index("surogate_fork::mtp_graph_allowance::validate(); // ledger T85", start)
    assert check < text.index("artifact::materialize(", start)
    assert check < text.index("const auto& identity = reader.identity();", start)


def test_every_mtp_profile_list_is_one_topology_class():
    # The note's "a lane" divides by lanes only: no target's mtp_graph_profiles assigns a class.
    for variant in sorted((SERVE / "targets").glob("*/impl/variant.cpp")):
        body = variant.read_text(encoding="utf-8")
        match = re.search(r"Variant::mtp_graph_profiles\(", body)
        if match:
            assert "topology_class" not in braced(body, match.start(), str(variant)), variant
