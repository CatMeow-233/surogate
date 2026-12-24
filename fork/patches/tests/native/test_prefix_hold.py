"""Ledger topic T124 (in-flight shared-prefix hold for requests that share a prompt), runnable without CUDA.

With SUROGATE_FORK_SERVE_PREFIX_HOLD=1 the executor plans a shared-prefix capture on an admitted request whose
prompt the requests queued after it share (a GRPO group), or later on its lane when such requests arrive while it
prefills, and skips those followers in admission until the capture exists, so they fork it instead of prefilling the
prompt again. The probe (prefix_hold_sim.cpp) checks the fork header's functions against brute-force oracles and runs
a round simulation of the executor's admission and of the shared-prefix cache on the same header functions the
executor and the program call (the in-flight view, the reservations, the eviction order, the leader decision, the
late leaders): prefill tokens computed, forks, holds, cancellation and refused captures, slot and page limits, full
caches, stale entries and staggered arrivals. The pins check that the executor, the program and the API call those
functions, and the premises the header relies on. Speed on a GPU is unverified; the 5090 measurement is in
fork/docs/performance.md.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
SERVE = REPO / "csrc/src/serve"
EXECUTOR = SERVE / "runtime/engine/concurrent_executor.h"
RUNTIME_API = SERVE / "api/family/runtime.h"
API_IMPL = SERVE / "family/impl/runtime/api_impl.h"
PROGRAM_H = SERVE / "family/impl/runtime/program.h"
PROGRAM = SERVE / "family/impl/runtime/program_impl.h"
PREFIX = SERVE / "family/impl/runtime/prefix_cache_impl.h"
PLAN = SERVE / "family/impl/runtime/request_plan_impl.h"
PAGED = SERVE / "core/paged_kv_cache.h"
FORK_INCLUDE = REPO / "fork/native/include"
HEADER = FORK_INCLUDE / "surogate_fork/prefix_hold.h"
SIM = Path(__file__).with_name("prefix_hold_sim.cpp")
SWITCHES = (
    "SUROGATE_FORK_SERVE_PREFIX_HOLD",
    "SUROGATE_FORK_SERVE_PREFIX_HOLD_MIN_TOKENS",
    "SUROGATE_FORK_SERVE_PREFIX_HOLD_MS",
    "SUROGATE_FORK_SERVE_PREFIX_HOLD_SCAN",
    "SUROGATE_FORK_SERVE_SHARED_PREFIX_PAGE_FRACTION",
)


def flat(path: Path) -> str:
    return " ".join(path.read_text(encoding="utf-8").split())


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not compiler:
        pytest.skip("no C++ compiler to build the hold probe")
    work = tmp_path_factory.mktemp("prefix_hold")
    build = subprocess.run([compiler, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{FORK_INCLUDE}",
                            str(SIM), "-o", str(work / "sim")], capture_output=True, text=True, timeout=300)
    assert build.returncode == 0, build.stderr[-4000:]

    def run(*args, **env_overrides) -> subprocess.CompletedProcess:
        env = {k: v for k, v in os.environ.items() if k not in SWITCHES}
        env.update({k: v for k, v in env_overrides.items() if v is not None})
        return subprocess.run([str(work / "sim"), *args], env=env, capture_output=True, text=True, timeout=60)

    return run


@pytest.fixture(scope="module")
def table(probe):
    result = probe()
    assert result.returncode == 0, result.stdout[-4000:]
    assert "failures 0" in result.stdout
    rows = {}
    for line in result.stdout.splitlines():
        if "=" not in line or line.startswith("failures"):
            continue
        name, *fields = line.split()
        values = dict(field.split("=") for field in fields)
        rows[(name, values["hold"])] = {k: float(v) for k, v in values.items()}
    return rows


def test_oracles_pass(probe):
    # common_pages, covered, choose_leader, leader_fits, page_budget, settings, the hold clock.
    result = probe()
    assert result.returncode == 0 and "failures 0" in result.stdout, result.stdout[-3000:]


def test_every_request_completes(table):
    for (name, hold), row in table.items():
        assert row["done"] == 1, (name, hold)


def test_grpo_group_prefills_its_prompt_once(table):
    # 32 groups x 8 members x 1000 tokens: off, every member prefills 1000 tokens (upstream's seen-based capture
    # needs 1024); on, each leader prefills 1000 and each follower forks 960 (15 whole pages before the last token)
    # and prefills 40.
    off, on = table[("grpo_p1000", "0")], table[("grpo_p1000", "1")]
    assert off["computed"] == 32 * 8 * 1000 and off["forks"] == 0
    assert on["computed"] == 32 * 1000 + 32 * 7 * (1000 - 960)
    assert on["forks"] == 32 * 7 and on["leaders"] == 32
    assert on["peak_entry_pages"] == 32 * 15
    assert on["mean_first_token_round"] < off["mean_first_token_round"]


def test_short_and_long_prompts(table):
    # 300 tokens: below upstream's 1024-token floor, nothing shared upstream; 4 pages per group with the hold.
    assert table[("grpo_p300", "0")]["computed"] == 32 * 8 * 300
    assert table[("grpo_p300", "1")]["computed"] == 32 * 300 + 32 * 7 * (300 - 256)
    # 2048 tokens: upstream captures (it has seen the hashes) but the members are all admitted already.
    off, on = table[("grpo_p2048", "0")], table[("grpo_p2048", "1")]
    assert off["computed"] == 32 * 8 * 2048 and off["forks"] == 0 and off["peak_entry_pages"] > 0
    assert on["computed"] == 32 * 2048 + 32 * 7 * (2048 - 1984)


def test_slots_and_budget_limit_leaders_without_losing_work(table):
    # 4 slots (upstream's default): leaders beyond the free slots are refused, their groups run as upstream.
    for name in ("grpo_slots4", "budget_small"):
        off, on = table[(name, "0")], table[(name, "1")]
        assert on["refusals"] > 0
        assert off["computed"] > on["computed"]


def test_refused_captures_cost_no_prefill(table):
    # Every capture refused at the boundary: followers are released and lead in turn; the prefill is upstream's.
    off, on = table[("refused", "0")], table[("refused", "1")]
    assert on["computed"] == off["computed"] and on["forks"] == 0
    # The cost is the holds: first tokens come later (rounds, in the simulation).
    assert on["mean_first_token_round"] >= off["mean_first_token_round"]


def test_cancelled_leader_releases_its_followers(table):
    on = table[("cancel_leader", "1")]
    assert on["done"] == 1
    assert on["leaders"] == 4 + 1  # group 0 elects a new leader after the first one is cancelled
    assert on["forks"] == 4 * 7 - 1  # every follower forks, the new leader excepted


def test_short_hold_bound_releases_followers(table):
    short, full = table[("short_hold", "1")], table[("grpo_p1000", "1")]
    assert short["forks"] < full["forks"]  # some followers outlived their 100 ms and prefilled themselves
    assert short["computed"] < table[("short_hold", "0")]["computed"]


def test_no_groups_no_change(table):
    off, on = table[("no_groups", "0")], table[("no_groups", "1")]
    for key in ("computed", "rounds", "mean_first_token_round", "leaders", "forks"):
        assert on[key] == off[key], key


def test_mixed_traffic_keeps_singles(table):
    off, on = table[("mixed_singles", "0")], table[("mixed_singles", "1")]
    assert on["forks"] == 16 * 7
    assert on["computed"] == off["computed"] - 16 * 7 * 960


def test_full_cache_keeps_reserved_entries(table):
    # Groups arrive while earlier ones decode, so the cache fills with forked entries. Eviction takes an
    # unreserved entry first (evict_first): no entry is evicted while its followers still wait for it.
    for name in ("waves_s8", "waves_s16"):
        off, on = table[(name, "0")], table[(name, "1")]
        assert on["reserved_evicted"] == 0, name
        assert on["forks"] >= 7 * on["leaders"] - 7, name  # every leader's followers fork (bar a group in flight)
        assert on["computed"] < 0.4 * off["computed"], name


def test_stale_entries_do_not_switch_the_hold_off(table):
    # 64 never-forked entries no queued request covers, in 64 slots: they are not reserved, so leaders are
    # planned and the stale entries are the eviction victims; the result is that of an empty cache.
    on, clean = table[("stale64", "1")], table[("grpo_p1000", "1")]
    assert on["computed"] == clean["computed"] and on["forks"] == clean["forks"]
    assert on["cold_evicted"] == 32 and on["reserved_evicted"] == 0


def test_members_arriving_later_still_share(table):
    # A group's members arrive one round apart: the first is admitted before the rest are queued. The late
    # decision (elect_late) plans the capture on its lane when the second arrives; the admission-time decision
    # alone captures only for whoever was queued then.
    off, on = table[("staggered", "0")], table[("staggered", "1")]
    only = table[("staggered_admission_only", "1")]
    assert off["computed"] == 32 * 8 * 1000
    assert on["late_leaders"] == 32 and on["forks"] >= 32 * 7 - 2
    assert on["computed"] <= 32 * 1000 + 32 * 7 * 40 + 2 * 1000
    assert only["computed"] > 3 * on["computed"]
    assert on["last_first_token_round"] < only["last_first_token_round"]


def test_capture_over_budget_holds_nobody(table):
    # Prompts of 62 pages against a 40-page budget: capture_shared_prefix would refuse every capture, so none is
    # reported in flight (lane_capture) and no follower waits; first tokens come exactly when they do off.
    off, on = table[("over_budget", "0")], table[("over_budget", "1")]
    assert on["computed"] == off["computed"] and on["forks"] == 0
    assert on["mean_first_token_round"] == off["mean_first_token_round"]
    assert on["last_first_token_round"] == off["last_first_token_round"]


@pytest.mark.parametrize(
    "env,expected",
    [
        ({}, "0 128 5000 64"),
        ({"SUROGATE_FORK_SERVE_PREFIX_HOLD": "true"}, "0 128 5000 64"),
        ({"SUROGATE_FORK_SERVE_PREFIX_HOLD": "1"}, "1 128 5000 64"),
        (
            {
                "SUROGATE_FORK_SERVE_PREFIX_HOLD": "1",
                "SUROGATE_FORK_SERVE_PREFIX_HOLD_MIN_TOKENS": "512",
                "SUROGATE_FORK_SERVE_PREFIX_HOLD_MS": "250",
                "SUROGATE_FORK_SERVE_PREFIX_HOLD_SCAN": "16",
            },
            "1 512 250 16",
        ),
    ],
)
def test_settings_read_from_the_environment(probe, env, expected):
    assert probe("settings", **env).stdout.strip() == expected


@pytest.mark.parametrize("value,expected", [(None, "125"), ("0.25", "250"), ("1", "1000"), ("2", "125"), ("x", "125")])
def test_page_fraction(probe, value, expected):
    result = probe("budget", "1000", SUROGATE_FORK_SERVE_SHARED_PREFIX_PAGE_FRACTION=value)
    assert result.stdout.strip() == expected


def test_page_size_is_upstreams():
    assert "inline constexpr std::int32_t kPagedKVPageSize = 64;" in flat(PAGED)
    assert "inline constexpr std::uint32_t kPageTokens = 64;" in flat(HEADER)


def test_hashes_are_upstreams_chain():
    # The simulation's chain() is shared_prefix_hashes; the bisection in common_pages relies on the chaining.
    text = flat(PREFIX)
    body = text[text.index("ProgramImplCore::shared_prefix_hashes("):]
    body = body[: body.index("return hashes; }")]
    for piece in (
        "const std::size_t pages = (prompt.token_ids.size() - 1) / page;",
        "std::uint64_t h = 0xcbf29ce484222325ULL ^ (static_cast<std::uint64_t>(lora_slot + 2) << 32);",
        "h ^= static_cast<std::uint32_t>(prompt.token_ids[p * page + i]); h *= 0x100000001b3ULL;",
        "h ^= h >> 31; h *= 0x9e3779b97f4a7c15ULL; hashes->push_back(h);",
    ):
        assert piece in body, piece
    sim = flat(SIM)
    assert "h ^= h >> 31; h *= 0x9e3779b97f4a7c15ULL; out.push_back(h);" in sim
    # Hashes exist only while the cache is on: with slots 0 (DFlash, --batch-invariant, pipeline stages) the
    # executor sees no hashes and holds nothing.
    assert "if (shared_prefix_slots != 0 && options.allow_prefix_reuse && prompt.identity.reusable &&" in flat(PLAN)


def test_capture_resets_the_plan_first():
    # A capture is in flight until the chunk reaches it; capture_shared_prefix resets the plan before any refusal,
    # so a refused capture releases the followers (shared_prefix_captures_in_flight no longer lists it).
    text = flat(PREFIX)
    body = text[text.index("void ProgramImplCore::capture_shared_prefix("):]
    head = body[: body.index("if (shared_prefix_slots == 0) { return; }")]
    assert "staged.shared_capture.reset();" in head
    # The leader's chunk stops at the capture (chunk_boundary), in the lone and the mixed path.
    assert "if (shared_capture && cursor < *shared_capture &&" in flat(PROGRAM_H)
    program = flat(PROGRAM)
    assert program.count("if (staged.shared_capture && staged.cursor == *staged.shared_capture) {") == 1
    assert program.count("if (entry.shared_capture && entry.cursor == *entry.shared_capture) {") == 1


def test_program_hooks():
    text = flat(PREFIX)
    assert '#include "surogate_fork/prefix_hold.h" // ledger T124' in text
    # The in-flight view: one lane function, on the tested lane_capture, for both the executor and the leader rule.
    view = text[text.index("ProgramImplCore::hold_lane_capture(std::uint32_t lane) const {"):]
    view = view[: view.index("bool ProgramImplCore::plan_shared_prefix_leader(")]
    for piece in (
        "if (request.lifecycle != Lifecycle::Prefilling || !request.prefill) { return std::nullopt; }",
        "return surogate_fork::prefix_hold::lane_capture( true, request.prefill->shared_capture, "
        "request.prefill->shared_capture_hash, request.prefill->cursor, sequence.kv ? "
        "sequence.kv->text.borrowed_pages() : 0U, shared_prefix_page_budget);",
        "if (const auto capture = hold_lane_capture(lane)) { out.emplace_back(capture->pages, capture->hash); }",
    ):
        assert piece in view, piece
    body = text[text.index("bool ProgramImplCore::plan_shared_prefix_leader("):]
    body = body[: body.index("void ProgramImplCore::drop_shared_prefixes()")]
    for piece in (
        "if (shared_prefix_slots == 0 || lane >= max_concurrency || pages == 0) { return false; }",
        "if (request.lifecycle != Lifecycle::Prefilling || !request.prefill || request.target_only) { return false; }",
        "if (staged.vision_plan) { return false; }",
        "prefix_hold_reservations.prune(now, hold_ms, in_flight, hits_of);",
        "if (const auto capture = hold_lane_capture(other); capture && capture->hash == h) { return true; }",
        ".pages = pages, .hash = hash, .cursor = staged.cursor, .prompt_tokens = staged.prompt_tokens, "
        ".entry_exists = shared_prefixes.contains(hash), .planned_tokens = staged.shared_capture, "
        ".planned_hash = staged.shared_capture_hash, .others = ph::in_flight_load(max_concurrency, lane, "
        "[&](std::uint32_t other) { return hold_lane_capture(other); }), .reserved_entries = ph::protected_entries( "
        "shared_prefixes, [](const auto& item) { return item.first; }, [](const auto& item) { return "
        "item.second->hits; }, prefix_hold_reservations, now, hold_ms), .slots = shared_prefix_slots, "
        ".borrowed_pages = sequence.kv ? sequence.kv->text.borrowed_pages() : 0U, .entry_pages = "
        "shared_prefix_pages(), .page_budget = shared_prefix_page_budget,",
        "const ph::LeaderPlan decision = ph::decide_leader(inputs); if (decision == ph::LeaderPlan::Refuse) { return false; }",
        "prefix_hold_reservations.planned(hash, followers, now);",
        "staged.shared_capture = pages * static_cast<std::uint32_t>(kPagedKVPageSize); "
        "staged.shared_capture_hash = hash; return true;",
    ):
        assert piece in body, piece
    assert body.index("prefix_hold_reservations.planned(hash, followers, now);") < body.index("staged.shared_capture =")
    # drop_shared_prefixes (KV pressure and invalidations) drops reserved entries too; the trace counts them.
    drop = text[text.index("void ProgramImplCore::drop_shared_prefixes() noexcept {"):]
    drop = drop[: drop.index("void ProgramImplCore::capture_shared_prefix(")]
    for piece in (
        "if (shared_prefixes.empty()) { shared_prefix_storage.reset(); return; }",
        'static const bool hold_trace = std::getenv("SUROGATE_SERVE_SHARED_PREFIX_TRACE") != nullptr;',
        "if (hold_trace && !prefix_hold_reservations.empty()) {",
        "reserved += prefix_hold_reservations.protects(hash, entry->hits, now, hold_ms) ? 1U : 0U;",
        "shared_prefixes.clear(); prefix_hold_reservations.entries_dropped([&](std::uint64_t h) { // ledger T124",
        "if (const auto capture = hold_lane_capture(lane); capture && capture->hash == h) { return true; }",
        # The trace's count is the program's own (several engines in one process), not a shared static.
        "prefix_hold_reserved_dropped += reserved;",
    ):
        assert piece in drop, piece
    assert "static std::uint64_t" not in drop
    assert drop.index("if (hold_trace") < drop.index("shared_prefixes.clear();")
    assert drop.index("entries_dropped(") < drop.index("shared_prefix_storage.reset(); // its memory")
    # capture_shared_prefix: the eviction order with the reservations, and the capture noted.
    capture = text[text.index("void ProgramImplCore::capture_shared_prefix("):]
    capture = capture[: capture.index("void ProgramImplCore::restore_shared_prefix(")]
    for piece in (
        "return prefix_hold_reservations.protects(e.hash, e.hits, hold_now, hold_ms);",
        "if (surogate_fork::prefix_hold::evict_first(cold, it->second->last_use, hold_reserved(*it->second), "
        "victim_cold, victim->second->last_use, hold_reserved(*victim->second))) { victim = it; }",
        "shared_prefixes.emplace(hash, std::move(entry)); prefix_hold_reservations.captured(hash, "
        "surogate_fork::prefix_hold::Reservations::Clock::now()); // ledger T124",
        # Upstream's refusals the in-flight view mirrors (lane_capture).
        "pages <= sequence.kv->text.borrowed_pages() ||",
        "if (owned > shared_prefix_page_budget) { return; }",
    ):
        assert piece in capture, piece
    # The deferred leader is Prefilling when the executor plans its capture.
    program = flat(PROGRAM)
    start = program[program.index("runtime::PrefillStepResult ProgramImplCore::start_prefill_lane("):]
    start = start[: start.index("runtime::PrefillStepResult ProgramImplCore::advance_prefill_lane(")]
    assert start.index("request.lifecycle = Lifecycle::Prefilling;") < start.index("if (defer_first_chunk &&")
    # Page budget: unset is upstream's capacity/8.
    assert ("shared_prefix_page_budget = surogate_fork::prefix_hold::page_budget( // ledger T124 (unset: capacity/8) "
            "decoder->text_kv.pool().capacity_pages());") in program
    assert "capacity_pages() / 8" not in program
    # The API: three calls, forwarded.
    api = flat(RUNTIME_API)
    assert "shared_prefix_page_hashes(const RequestBasePlan<Variant>& plan) const noexcept;" in api
    assert "void shared_prefix_captures_in_flight(std::vector<std::pair<std::uint32_t, std::uint64_t>>& out) const;" in api
    assert ("bool plan_shared_prefix_leader(std::uint32_t lane, std::uint32_t pages, std::uint64_t hash, "
            "std::uint32_t followers) noexcept;") in api
    impl = flat(API_IMPL)
    assert "return plan.impl_ != nullptr ? plan.impl_->page_hashes.get() : nullptr;" in impl
    assert "impl_->shared_prefix_captures_in_flight(out);" in impl
    assert "return impl_->plan_shared_prefix_leader(lane, pages, hash, followers);" in impl
    assert "surogate_fork::prefix_hold::Reservations prefix_hold_reservations;" in flat(PROGRAM_H)
    assert "std::uint64_t prefix_hold_reserved_dropped = 0;" in flat(PROGRAM_H)


def test_executor_hooks():
    text = flat(EXECUTOR)
    assert '#include "surogate_fork/prefix_hold.h" // ledger T124' in text
    assert "static constexpr bool kPrefixHoldCapable = !kPipelined && requires(" in text
    # Followers are dropped from the admission snapshot before the head is chosen.
    admit = text[text.index("AdmissionProgress try_admit_one() {"):]
    assert admit.index("std::vector<std::shared_ptr<Request>> queued = pending_snapshot(); prefix_hold_followers(queued); // ledger T124") \
        < admit.index("const std::shared_ptr<Request>& head = queued.front();")
    # The leader is chosen while its base plan exists and planned after its deferred start.
    planned = text[text.index("[[nodiscard]] AdmissionProgress admit_planned_request("):]
    planned = planned[: planned.index("AdmissionProgress try_admit_one() {")]
    leader = planned.index("surogate_fork::prefix_hold::Admission fork_leader = prefix_hold_leader(request); // ledger T124")
    assert planned.index("if (!erase_pending(request)) { return AdmissionProgress::None; }") < leader
    assert leader < planned.index("release_planning_state(request);")
    assert planned.index("/*defer_first_chunk=*/true);") < planned.index("prefix_hold_plan_leader(lane, fork_leader); // ledger T124")
    # Request ids grow with arrival (the leader looks only at requests after it).
    assert "request_id = next_request_id_++;" in text
    # Each glue function is inert unless the switch is on.
    for name in ("void prefix_hold_followers(", "surogate_fork::prefix_hold::Admission prefix_hold_leader("):
        body = text[text.index(name):]
        assert "if (!settings.enabled" in body[:700], name
    glue = text[text.index("void prefix_hold_followers("):]
    glue = glue[: glue.index("surogate_fork::prefix_hold::Admission prefix_hold_leader(")]
    for piece in (
        # Open lanes leave once their request is gone, decoding or done prefilling.
        "return owner == nullptr || owner->id != open.id || owner->decode_ready || owner->prefill_remaining == 0;",
        # Only the newest arrivals get a base plan, at most `scan` of them; the hold reads existing plans only.
        "if (planned_new >= settings.scan) { break; } if (request->id > prefix_hold_seen_) { ++planned_new; "
        "(void)prefix_hold_hashes(request, true); }",
        "const auto read_hashes = [&](const std::shared_ptr<Request>& r) { return prefix_hold_hashes(r, false); };",
        "ph::elect_late( prefix_hold_open_, queued, prefix_hold_seen_, read_hashes, id_of,",
        "return prefix_hold_plan_capture(lane, choice, \"late\");",
        "prefix_hold_seen_ = ph::newest_id(queued, prefix_hold_seen_, id_of);",
        "const std::size_t held = ph::filter_held(queued, std::span<const ph::Capture>(prefix_hold_captures_), "
        "read_hashes, id_of, prefix_hold_clock_, Clock::now(), settings);",
    ):
        assert piece in glue, piece
    assert glue.index("ph::elect_late(") < glue.index("shared_prefix_captures_in_flight(prefix_hold_raw_);")
    hashes = text[text.index("const std::vector<std::uint64_t>* prefix_hold_hashes("):]
    hashes = hashes[: hashes.index("void prefix_hold_followers(")]
    assert "if (!plan || execution.gpu_prefix || execution.save_gpu_prefix) { return nullptr; }" in hashes
    plan = text[text.index("void prefix_hold_plan_leader("):]
    plan = plan[: plan.index("struct SegmentTimer {")]
    assert ("if (admission.choice.pages != 0 && prefix_hold_plan_capture(lane, admission.choice, \"admitted\")) "
            "{ return; }") in plan
    assert "prefix_hold_open_.push_back({.lane = lane, .id = admission.id, .hashes = std::move(admission.hashes)});" in plan
    assert ("instance_.program->plan_shared_prefix_leader(lane, choice.pages, choice.hash, choice.followers);"
            in text)


def test_switch_names_documented():
    header = HEADER.read_text(encoding="utf-8")
    for name in SWITCHES:
        assert name in header, name
