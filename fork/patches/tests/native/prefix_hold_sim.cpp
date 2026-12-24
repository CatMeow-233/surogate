// Ledger T124 host probe: the fork header's functions against brute-force oracles, and a round
// simulation of the executor's admission with the in-flight hold and of the shared-prefix cache
// (prefix_cache_impl.h), both on the header functions the engine calls. Built and run by
// test_prefix_hold.py; no CUDA.
#include "surogate_fork/prefix_hold.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace ph = surogate_fork::prefix_hold;
using Clock = ph::HoldClock::Clock;

static int failures = 0;
#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond);                \
            ++failures;                                                               \
        }                                                                             \
    } while (0)

// Chained page hashes the way shared_prefix_hashes builds them (FNV-1a per token, mixed per page).
static ph::Hashes chain(const std::vector<int>& tokens, int lora_slot = -1) {
    ph::Hashes out;
    const std::size_t pages = tokens.empty() ? 0 : (tokens.size() - 1) / ph::kPageTokens;
    std::uint64_t h = 0xcbf29ce484222325ULL ^ (static_cast<std::uint64_t>(lora_slot + 2) << 32);
    for (std::size_t p = 0; p < pages; ++p) {
        for (std::size_t i = 0; i < ph::kPageTokens; ++i) {
            h ^= static_cast<std::uint32_t>(tokens[p * ph::kPageTokens + i]);
            h *= 0x100000001b3ULL;
        }
        h ^= h >> 31;
        h *= 0x9e3779b97f4a7c15ULL;
        out.push_back(h);
    }
    return out;
}

static void unit_tests() {
    std::mt19937 rng(7);
    // common_pages against a linear scan over random prompts sharing random prefixes.
    for (int trial = 0; trial < 4000; ++trial) {
        const int base = 1 + static_cast<int>(rng() % 900);
        std::vector<int> a(static_cast<std::size_t>(base + rng() % 700)), b;
        for (auto& t : a) { t = static_cast<int>(rng() % 50000); }
        const std::size_t share = rng() % (a.size() + 1);
        b.assign(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(share));
        const std::size_t extra = rng() % 900;
        for (std::size_t i = 0; i < extra; ++i) { b.push_back(static_cast<int>(rng() % 50000)); }
        const int lora_a = -1, lora_b = (trial % 17 == 0) ? 0 : -1;
        const auto ha = chain(a, lora_a), hb = chain(b, lora_b);
        std::size_t brute = 0;
        while (brute < ha.size() && brute < hb.size() && ha[brute] == hb[brute]) { ++brute; }
        CHECK(ph::common_pages(ha, hb) == brute);
        CHECK(ph::common_pages(hb, ha) == brute);
        // Same tokens, same adapter: the common pages are exactly the whole pages of the shared tokens.
        if (lora_a == lora_b) {
            std::size_t same = 0;
            while (same < a.size() && same < b.size() && a[same] == b[same]) { ++same; }
            const std::size_t limit = std::min(ha.size(), hb.size());
            CHECK(brute == std::min(same / ph::kPageTokens, limit));
        } else {
            CHECK(brute == 0);  // another adapter's KV is its own
        }
        // covered: a capture at any depth up to the common pages is covered, past it not.
        if (brute > 0) {
            CHECK(ph::covered(hb, ph::Capture{static_cast<std::uint32_t>(brute), ha[brute - 1]}));
        }
        if (brute < ha.size()) {
            CHECK(!ph::covered(hb, ph::Capture{static_cast<std::uint32_t>(brute + 1), ha[brute]}));
        }
    }
    CHECK(!ph::covered(ph::Hashes{1, 2}, ph::Capture{0, 0}));
    CHECK(!ph::covered(ph::Hashes{1, 2}, ph::Capture{3, 2}));
    // choose_leader against brute force over every depth.
    for (int trial = 0; trial < 3000; ++trial) {
        ph::Hashes leader(40);
        for (std::size_t i = 0; i < leader.size(); ++i) { leader[i] = 1000 + i; }
        std::vector<std::uint32_t> commons(rng() % 12);
        for (auto& c : commons) { c = static_cast<std::uint32_t>(rng() % 41); }
        const std::uint32_t min_pages = static_cast<std::uint32_t>(rng() % 6);
        std::uint64_t best = 0;
        std::uint32_t best_depth = 0, best_count = 0;
        for (std::uint32_t d = 40; d >= std::max<std::uint32_t>(min_pages, 1); --d) {
            std::uint32_t count = 0;
            for (auto c : commons) { count += c >= d ? 1U : 0U; }
            if (static_cast<std::uint64_t>(d) * count > best) {
                best = static_cast<std::uint64_t>(d) * count;
                best_depth = d;
                best_count = count;
            }
            if (d == 1) { break; }
        }
        const auto choice = ph::choose_leader(leader, commons, min_pages);
        CHECK(choice.pages == best_depth);
        CHECK(choice.followers == best_count);
        CHECK(choice.pages == 0 ? choice.hash == 0 : choice.hash == leader[choice.pages - 1]);
    }
    // leader_fits: slots and page budget.
    CHECK(!ph::leader_fits(0, 0, 0, 1, 0, 100));
    CHECK(ph::leader_fits(0, 0, 1, 1, 0, 100));
    CHECK(!ph::leader_fits(1, 0, 1, 1, 0, 100));
    CHECK(!ph::leader_fits(0, 1, 1, 1, 0, 100));
    CHECK(ph::leader_fits(2, 1, 4, 10, 90, 100));
    CHECK(!ph::leader_fits(2, 1, 4, 11, 90, 100));
    CHECK(!ph::leader_fits(0, 0, 4, 101, 0, 100));
    CHECK(ph::leader_fits(0, 0, 4, 100, 0, 100));    // a prefix of exactly the budget fits
    CHECK(ph::leader_fits(0, 0, 4, 60, 40, 100));    // so does one that fills the budget beside the captures
    CHECK(!ph::leader_fits(0, 0, 4, 0, 0, 100));
    // page_budget.
    CHECK(ph::page_budget(1000, nullptr) == 125);
    CHECK(ph::page_budget(1000, "") == 125);
    CHECK(ph::page_budget(1000, "0.5") == 500);
    CHECK(ph::page_budget(1000, "1") == 1000);
    CHECK(ph::page_budget(1000, "0.0001") == 1);
    CHECK(ph::page_budget(1000, "0") == 125);
    CHECK(ph::page_budget(1000, "1.5") == 125);
    CHECK(ph::page_budget(1000, "half") == 125);
    CHECK(ph::page_budget(1000, "-0.2") == 125);
    // Settings.
    {
        const auto s = ph::parse(nullptr, nullptr, nullptr, nullptr);
        CHECK(!s.enabled && s.min_tokens == 128 && s.hold_ms == 5000 && s.scan == 64);
        CHECK(!ph::parse("true", nullptr, nullptr, nullptr).enabled);
        CHECK(!ph::parse("0", nullptr, nullptr, nullptr).enabled);
        CHECK(!ph::parse("", nullptr, nullptr, nullptr).enabled);
        const auto t = ph::parse("1", "256", "100", "8");
        CHECK(t.enabled && t.min_tokens == 256 && t.hold_ms == 100 && t.scan == 8);
        const auto u = ph::parse("1", "0", "x", "-1");
        CHECK(u.min_tokens == 128 && u.hold_ms == 5000 && u.scan == 64);
    }
    // HoldClock: the time bound is total, across captures.
    {
        ph::HoldClock clock;
        const auto t0 = Clock::time_point{};
        CHECK(clock.may_hold(5, t0, 100));
        CHECK(clock.may_hold(5, t0 + std::chrono::milliseconds(99), 100));
        CHECK(!clock.may_hold(5, t0 + std::chrono::milliseconds(100), 100));
        std::unordered_set<std::uint64_t> live{6};
        clock.prune(live);
        CHECK(clock.size() == 0);
    }
}

// The header pieces the program's plan_shared_prefix_leader and capture_shared_prefix call.
static void cache_view_tests() {
    // lane_capture: in flight while the cursor is short of the capture, and only what the cache takes.
    CHECK(!ph::lane_capture(false, 640U, 9, 0, 0, 100));
    CHECK(!ph::lane_capture(true, std::nullopt, 9, 0, 0, 100));
    CHECK(!ph::lane_capture(true, 640U, 9, 640, 0, 100));
    CHECK(!ph::lane_capture(true, 640U, 9, 700, 0, 100));
    const auto ok = ph::lane_capture(true, 640U, 9, 639, 0, 100);
    CHECK(ok && ok->pages == 10 && ok->hash == 9);
    CHECK(ph::lane_capture(true, 640U, 9, 0, 9, 1));     // one page of its own: within a budget of one
    CHECK(!ph::lane_capture(true, 640U, 9, 0, 10, 100)); // borrows every page: capture_shared_prefix refuses
    CHECK(!ph::lane_capture(true, 640U, 9, 0, 0, 9));    // ten pages of its own against a budget of nine
    CHECK(ph::lane_capture(true, 640U, 9, 0, 0, 10));
    // in_flight_load over lanes, one excepted.
    {
        const std::optional<ph::Capture> lanes[] = {ph::Capture{3, 1}, std::nullopt, ph::Capture{5, 2}, ph::Capture{7, 3}};
        const auto all = ph::in_flight_load(4, ~0U, [&](std::uint32_t lane) { return lanes[lane]; });
        CHECK(all.in_flight == 3 && all.pages == 15);
        const auto but2 = ph::in_flight_load(4, 2, [&](std::uint32_t lane) { return lanes[lane]; });
        CHECK(but2.in_flight == 2 && but2.pages == 10);
    }
    // Reservations: kept until the planned followers forked, hold_ms after the capture, or the plan is gone.
    {
        ph::Reservations r;
        const auto t0 = Clock::time_point{} + std::chrono::seconds(10);
        CHECK(!r.protects(1, 0, t0, 100));
        r.planned(1, 3, t0);
        CHECK(r.protects(1, 0, t0, 100) && r.protects(1, 2, t0, 100) && !r.protects(1, 3, t0, 100));
        CHECK(!r.protects(1, 0, t0 + std::chrono::milliseconds(100), 100));  // never captured, plan expired
        r.captured(1, t0 + std::chrono::milliseconds(80));
        CHECK(r.protects(1, 0, t0 + std::chrono::milliseconds(179), 100));   // counted from the capture
        CHECK(!r.protects(1, 0, t0 + std::chrono::milliseconds(180), 100));
        r.captured(2, t0);  // not planned by the hold: not reserved
        CHECK(!r.protects(2, 0, t0, 100));
        r.planned(4, 0, t0);  // at least one follower
        CHECK(r.protects(4, 0, t0, 100) && !r.protects(4, 1, t0, 100));
        r.planned(5, 2, t0);
        // prune: 1 entry with hits 0 still protected; 4 fully forked; 5 neither in flight nor cached.
        r.prune(t0 + std::chrono::milliseconds(150), 100, [](std::uint64_t) { return false; },
                [](std::uint64_t h) -> std::optional<std::uint32_t> {
                    if (h == 1) { return 0U; }
                    if (h == 4) { return 1U; }
                    return std::nullopt;
                });
        CHECK(r.size() == 1 && r.protects(1, 0, t0 + std::chrono::milliseconds(150), 100));
        r.planned(6, 2, t0 + std::chrono::milliseconds(150));
        r.prune(t0 + std::chrono::milliseconds(150), 100, [](std::uint64_t h) { return h == 6; },
                [](std::uint64_t) -> std::optional<std::uint32_t> { return std::nullopt; });
        CHECK(r.size() == 1);  // 6 in flight stays; 1 is not in the cache any more and not in flight
        // A landed capture is not re-armed by a later capture of the same hash (upstream's, after the entry
        // was dropped), and entries_dropped ends landed reservations but keeps those still in flight.
        {
            ph::Reservations e;
            e.planned(20, 3, t0);
            e.captured(20, t0);
            e.captured(20, t0 + std::chrono::milliseconds(90));  // the upstream recapture
            CHECK(!e.protects(20, 0, t0 + std::chrono::milliseconds(100), 100));
            e.planned(21, 3, t0);  // in flight at the drop
            e.entries_dropped([](std::uint64_t h) { return h == 21; });
            CHECK(e.size() == 1 && !e.protects(20, 0, t0, 100) && e.protects(21, 0, t0, 100));
            e.captured(20, t0 + std::chrono::milliseconds(50));  // recapture after the drop: upstream's
            CHECK(!e.protects(20, 0, t0 + std::chrono::milliseconds(50), 100));
            e.planned(20, 3, t0 + std::chrono::milliseconds(60));  // a new plan awaits a capture again
            e.captured(20, t0 + std::chrono::milliseconds(70));
            CHECK(e.protects(20, 0, t0 + std::chrono::milliseconds(169), 100));
        }
        // protected_entries over (hash, hits) pairs.
        ph::Reservations q;
        q.planned(10, 2, t0);
        q.planned(11, 2, t0);
        q.captured(10, t0);
        const std::vector<std::pair<std::uint64_t, std::uint32_t>> entries{{10, 1}, {11, 2}, {12, 0}};
        CHECK(ph::protected_entries(entries, [](const auto& e) { return e.first; }, [](const auto& e) { return e.second; },
                                    q, t0, 100) == 1);
    }
    // evict_first: upstream's order when nothing is reserved; an unreserved entry before a reserved one.
    for (int a_cold = 0; a_cold < 2; ++a_cold) {
        for (int b_cold = 0; b_cold < 2; ++b_cold) {
            for (std::uint64_t a_use = 0; a_use < 3; ++a_use) {
                for (std::uint64_t b_use = 0; b_use < 3; ++b_use) {
                    const bool upstream = a_cold != b_cold ? a_cold != 0 : a_use < b_use;
                    CHECK(ph::evict_first(a_cold, a_use, false, b_cold, b_use, false) == upstream);
                    CHECK(ph::evict_first(a_cold, a_use, true, b_cold, b_use, true) == upstream);
                    CHECK(ph::evict_first(a_cold, a_use, false, b_cold, b_use, true));
                    CHECK(!ph::evict_first(a_cold, a_use, true, b_cold, b_use, false));
                }
            }
        }
    }
    // decide_leader: upstream's refusals, the identical plan, and leader_fits.
    {
        ph::LeaderInputs in;
        in.pages = 10;
        in.hash = 7;
        in.cursor = 0;
        in.prompt_tokens = 1000;
        in.slots = 4;
        in.page_budget = 100;
        CHECK(ph::decide_leader(in) == ph::LeaderPlan::Plan);
        auto t = in;
        t.slots = 0;
        CHECK(ph::decide_leader(t) == ph::LeaderPlan::Refuse);
        t = in;
        t.cursor = 640;
        CHECK(ph::decide_leader(t) == ph::LeaderPlan::Refuse);  // the lane is past the depth
        t = in;
        t.prompt_tokens = 640;
        CHECK(ph::decide_leader(t) == ph::LeaderPlan::Refuse);  // nothing would be left to prefill
        t = in;
        t.entry_exists = true;
        CHECK(ph::decide_leader(t) == ph::LeaderPlan::Refuse);
        t = in;
        t.planned_tokens = 640;
        t.planned_hash = 7;
        t.others.in_flight = 4;
        CHECK(ph::decide_leader(t) == ph::LeaderPlan::Already);  // already planned: kept whatever the load
        t = in;
        t.others.in_flight = 2;
        t.reserved_entries = 1;
        CHECK(ph::decide_leader(t) == ph::LeaderPlan::Plan);
        t.reserved_entries = 2;
        CHECK(ph::decide_leader(t) == ph::LeaderPlan::Refuse);
        t = in;
        t.entry_pages = 85;
        t.others.pages = 5;
        CHECK(ph::decide_leader(t) == ph::LeaderPlan::Plan);
        t.others.pages = 6;
        CHECK(ph::decide_leader(t) == ph::LeaderPlan::Refuse);
        t = in;
        t.borrowed_pages = 4;
        t.entry_pages = 94;
        CHECK(ph::decide_leader(t) == ph::LeaderPlan::Plan);  // owns six of its ten pages
        t.borrowed_pages = 10;
        CHECK(ph::decide_leader(t) == ph::LeaderPlan::Refuse);
    }
    // elect_late: a new arrival sharing the open lane's prompt makes it a leader; old ones do not.
    {
        struct Q {
            std::uint64_t id;
            ph::Hashes hashes;
        };
        const ph::Hashes prompt{1, 2, 3, 4, 5};
        std::vector<Q> queued{{3, {1, 2, 3, 4, 9}}, {5, {1, 2, 3, 4, 5}}, {6, {8, 8}}};
        const auto settings = ph::parse("1", "128", nullptr, nullptr);  // two pages
        std::vector<ph::OpenLane> open{{4, 2, prompt}, {7, 9, prompt}};
        std::vector<std::pair<std::uint32_t, ph::LeaderChoice>> plans;
        const auto plan = [&](std::uint32_t lane, const ph::LeaderChoice& c) {
            plans.emplace_back(lane, c);
            return true;
        };
        const auto hashes_of = [](const Q& q) { return &q.hashes; };
        const auto id_of = [](const Q& q) { return q.id; };
        CHECK(ph::elect_late(open, queued, 5, hashes_of, id_of, plan, 64, settings) == 0);  // nothing new
        CHECK(plans.empty() && open.size() == 2);
        CHECK(ph::elect_late(open, queued, 4, hashes_of, id_of, plan, 64, settings) == 1);  // request 5 is new
        CHECK(plans.size() == 1 && plans[0].first == 4 && open.size() == 1 && open[0].lane == 7);
        // The decision is over the whole queue behind the lane: 3 shares 4 pages, 5 shares 5.
        CHECK(plans[0].second.pages == 4 && plans[0].second.followers == 2 && plans[0].second.hash == 4);
        // A refused plan keeps the lane open; a lane whose request is newer than every arrival is not a leader.
        std::vector<ph::OpenLane> open2{{1, 1, prompt}};
        CHECK(ph::elect_late(open2, queued, 0, hashes_of, id_of, [](std::uint32_t, const ph::LeaderChoice&) { return false; },
                             64, settings) == 0);
        CHECK(open2.size() == 1);
        CHECK(ph::newest_id(queued, 0, id_of) == 6 && ph::newest_id(queued, 9, id_of) == 9);
        // The threshold is ceil(min_tokens / page) whole pages, on both sides of a page boundary: an arrival
        // sharing exactly two pages elects at 128 tokens (two pages), not at 129 (three).
        const std::vector<Q> two{{5, {1, 2, 9}}};
        for (const std::uint32_t min_tokens : {64U, 128U, 129U, 192U}) {
            const std::string raw = std::to_string(min_tokens);
            const auto s = ph::parse("1", raw.c_str(), nullptr, nullptr);
            std::vector<ph::OpenLane> lane{{3, 1, prompt}};
            plans.clear();
            const bool expect = min_tokens <= 128;
            CHECK(ph::elect_late(lane, two, 0, hashes_of, id_of, plan, 64, s) == (expect ? 1U : 0U));
            CHECK(plans.size() == (expect ? 1U : 0U) && lane.size() == (expect ? 0U : 1U));
            if (expect && !plans.empty()) {
                CHECK(plans[0].first == 3 && plans[0].second.pages == 2 && plans[0].second.followers == 1);
            }
            // leader_for at admission: the same threshold over the queue behind the leader.
            const auto choice = ph::leader_for(prompt, 1, two, hashes_of, id_of, 64, s);
            CHECK(choice.pages == (expect ? 2U : 0U) && choice.followers == (expect ? 1U : 0U));
        }
    }
}

// ---- Round simulation ---------------------------------------------------------------------------
// The executor's admission (prefix_hold_followers, prefix_hold_leader, prefix_hold_plan_leader) and the
// program's cache (plan_shared_prefix_leader, capture_shared_prefix's refusals and eviction) on the same
// header functions the engine calls; prefill rounds, decode and the shared-prefix entries are modelled.
struct SimRequest {
    std::uint64_t id = 0;
    std::uint32_t group = 0;
    std::uint32_t prompt = 0;   // tokens
    std::uint32_t output = 0;   // decode rounds before it completes
    std::uint32_t arrive_round = 0;
    ph::Hashes hashes;
    // lane state
    std::uint32_t cursor = 0;
    std::uint32_t borrowed = 0;  // pages forked from an entry
    std::uint32_t decoded = 0;
    std::optional<std::uint32_t> capture;  // tokens
    std::uint64_t capture_hash = 0;
    bool prefilling = false, done = false, cancelled = false, leader = false;
    std::uint32_t admitted_round = 0, first_token_round = 0;
};

struct Entry {
    std::uint32_t pages = 0;
    std::uint32_t hits = 0;
    std::uint64_t last_use = 0;
};

struct Sim {
    // Configuration.
    bool hold = false;
    std::uint32_t lanes = 128, window = 2048, slots = 4, page_budget = 1000000, upstream_min = 1024;
    std::uint32_t hold_ms = 5000, round_ms = 50;
    std::int64_t cancel_leader_of_group = -1;  // cancel that group's leader after its first round
    std::uint32_t cancel_at_round = 1;
    bool refuse_captures = false;              // the program refuses every capture at the boundary
    bool late = true;
    ph::Settings settings;
    // State.
    std::vector<std::shared_ptr<SimRequest>> all;
    std::deque<std::shared_ptr<SimRequest>> arrivals;  // by arrival round
    std::deque<std::shared_ptr<SimRequest>> pending;
    std::vector<std::shared_ptr<SimRequest>> slot;
    std::vector<std::uint32_t> staged;  // lanes, admission order
    std::map<std::uint64_t, Entry> entries;
    std::unordered_set<std::uint64_t> seen;
    ph::HoldClock clock;
    ph::Reservations reservations;
    std::vector<ph::OpenLane> open;
    std::uint64_t seen_id = 0;
    std::uint64_t computed = 0, forks = 0, forked_tokens = 0, max_hold_rounds = 0, use_clock = 0;
    std::uint32_t round = 0, leaders = 0, late_leaders = 0, leader_refusals = 0, peak_entry_pages = 0;
    std::uint32_t reserved_evicted = 0, cold_evicted = 0;

    Clock::time_point now() const { return Clock::time_point{} + std::chrono::milliseconds(round * round_ms); }
    std::uint32_t entry_pages() const {
        std::uint32_t p = 0;
        for (const auto& [h, e] : entries) { p += e.pages; }
        return p;
    }
    // ProgramImplCore::hold_lane_capture.
    std::optional<ph::Capture> lane_capture(std::uint32_t lane) const {
        const auto& r = slot[lane];
        if (!r || !r->prefilling) { return std::nullopt; }
        return ph::lane_capture(true, r->capture, r->capture_hash, r->cursor, r->borrowed, page_budget);
    }
    void captures_in_flight(std::vector<ph::Capture>& out) const {
        out.clear();
        for (std::uint32_t lane = 0; lane < lanes; ++lane) {
            if (const auto c = lane_capture(lane)) { out.push_back(*c); }
        }
    }
    // ProgramImplCore::plan_shared_prefix_leader, on the same header functions.
    bool plan_leader(std::uint32_t lane, const ph::LeaderChoice& choice) {
        auto& r = *slot[lane];
        if (!r.prefilling) { return false; }
        const auto t = now();
        reservations.prune(
            t, settings.hold_ms,
            [&](std::uint64_t h) {
                for (std::uint32_t other = 0; other < lanes; ++other) {
                    if (const auto c = lane_capture(other); c && c->hash == h) { return true; }
                }
                return false;
            },
            [&](std::uint64_t h) -> std::optional<std::uint32_t> {
                const auto it = entries.find(h);
                return it == entries.end() ? std::nullopt : std::optional<std::uint32_t>(it->second.hits);
            });
        const ph::LeaderInputs in{
            .pages = choice.pages,
            .hash = choice.hash,
            .cursor = r.cursor,
            .prompt_tokens = r.prompt,
            .entry_exists = entries.contains(choice.hash),
            .planned_tokens = r.capture,
            .planned_hash = r.capture_hash,
            .others = ph::in_flight_load(lanes, lane, [&](std::uint32_t other) { return lane_capture(other); }),
            .reserved_entries = ph::protected_entries(
                entries, [](const auto& e) { return e.first; }, [](const auto& e) { return e.second.hits; },
                reservations, t, settings.hold_ms),
            .slots = slots,
            .borrowed_pages = r.borrowed,
            .entry_pages = entry_pages(),
            .page_budget = page_budget,
        };
        if (ph::decide_leader(in) == ph::LeaderPlan::Refuse) {
            ++leader_refusals;
            return false;
        }
        reservations.planned(choice.hash, choice.followers, t);
        r.capture = choice.pages * ph::kPageTokens;
        r.capture_hash = choice.hash;
        if (!r.leader) {
            r.leader = true;
            ++leaders;
        }
        return true;
    }
    // Upstream's plan_shared_prefix_capture (seen-based, min 1024 tokens).
    void upstream_capture_plan(SimRequest& r) {
        std::size_t deepest = 0;
        for (std::size_t k = r.hashes.size(); k > 0 && deepest == 0; --k) {
            if (seen.contains(r.hashes[k - 1])) { deepest = k; }
        }
        for (auto h : r.hashes) { seen.insert(h); }
        const auto tokens = static_cast<std::uint32_t>(deepest * ph::kPageTokens);
        if (deepest == 0 || tokens < std::max<std::uint32_t>(upstream_min, ph::kPageTokens) || tokens <= r.cursor ||
            tokens >= r.prompt || entries.contains(r.hashes[deepest - 1])) {
            return;
        }
        r.capture = tokens;
        r.capture_hash = r.hashes[deepest - 1];
    }
    // capture_shared_prefix: its refusals, then eviction in evict_first's order.
    void capture(SimRequest& r) {
        const std::uint32_t tokens = *r.capture;
        const std::uint64_t hash = r.capture_hash;
        r.capture.reset();
        const std::uint32_t pages = tokens / ph::kPageTokens;
        if (refuse_captures || entries.contains(hash) || pages <= r.borrowed) { return; }
        const std::uint32_t owned = pages - r.borrowed;
        if (owned > page_budget) { return; }
        const auto t = now();
        while (!entries.empty() && (entries.size() >= slots || entry_pages() + owned > page_budget)) {
            auto victim = entries.begin();
            for (auto it = entries.begin(); it != entries.end(); ++it) {
                const bool cold = it->second.hits == 0, victim_cold = victim->second.hits == 0;
                if (ph::evict_first(cold, it->second.last_use, reservations.protects(it->first, it->second.hits, t, settings.hold_ms),
                                    victim_cold, victim->second.last_use,
                                    reservations.protects(victim->first, victim->second.hits, t, settings.hold_ms))) {
                    victim = it;
                }
            }
            reserved_evicted += reservations.protects(victim->first, victim->second.hits, t, settings.hold_ms) ? 1U : 0U;
            cold_evicted += victim->second.hits == 0 ? 1U : 0U;
            entries.erase(victim);
        }
        entries[hash] = Entry{owned, 0, ++use_clock};
        reservations.captured(hash, t);
        peak_entry_pages = std::max(peak_entry_pages, entry_pages());
    }
    void admit(std::shared_ptr<SimRequest> r, std::uint32_t lane) {
        // prefix_hold_leader: the decision before the plans go, from the queue behind it.
        ph::Admission admission;
        if (hold) {
            admission.id = r->id;
            admission.hashes = r->hashes;
            admission.choice = ph::leader_for(
                r->hashes, r->id, pending, [](const std::shared_ptr<SimRequest>& q) { return &q->hashes; },
                [](const std::shared_ptr<SimRequest>& q) { return q->id; }, ph::kPageTokens, settings);
        }
        // Lane plan: the deepest entry the request's hashes cover.
        std::uint32_t best = 0;
        std::uint64_t best_hash = 0;
        for (const auto& [h, e] : entries) {
            const std::uint32_t depth = e.pages;  // entries here own all their pages (no nested forks)
            if (depth > best && ph::covered(r->hashes, ph::Capture{depth, h})) {
                best = depth;
                best_hash = h;
            }
        }
        r->cursor = best * ph::kPageTokens;
        r->borrowed = best;
        if (best != 0) {
            auto& e = entries[best_hash];
            ++e.hits;
            e.last_use = ++use_clock;
            ++forks;
            forked_tokens += r->cursor;
        }
        r->prefilling = true;
        r->admitted_round = round;
        slot[lane] = r;
        staged.push_back(lane);
        upstream_capture_plan(*r);  // start_prefill_lane plans upstream's capture
        // prefix_hold_plan_leader: plan, or leave the lane open.
        if (hold && !admission.hashes.empty()) {
            if (admission.choice.pages == 0 || !plan_leader(lane, admission.choice)) {
                std::erase_if(open, [&](const auto& o) { return o.lane == lane; });
                open.push_back({lane, admission.id, admission.hashes});
            }
        }
    }
    // prefix_hold_followers: late leaders, then the hold.
    void followers(std::vector<std::shared_ptr<SimRequest>>& queued) {
        std::erase_if(open, [&](const ph::OpenLane& o) {
            const auto& owner = slot[o.lane];
            return !owner || owner->id != o.id || !owner->prefilling;
        });
        const auto hashes_of = [](const std::shared_ptr<SimRequest>& q) { return &q->hashes; };
        const auto id_of = [](const std::shared_ptr<SimRequest>& q) { return q->id; };
        if (!late) { open.clear(); }
        late_leaders += static_cast<std::uint32_t>(ph::elect_late(
            open, queued, seen_id, hashes_of, id_of,
            [&](std::uint32_t lane, const ph::LeaderChoice& choice) { return plan_leader(lane, choice); }, ph::kPageTokens,
            settings));
        seen_id = ph::newest_id(queued, seen_id, id_of);
        std::vector<ph::Capture> captures;
        captures_in_flight(captures);
        ph::filter_held(queued, std::span<const ph::Capture>(captures), hashes_of, id_of, clock, now(), settings);
    }
    void admission() {
        for (;;) {
            bool free_lane = false;
            std::uint32_t lane = 0;
            for (; lane < lanes; ++lane) {
                if (!slot[lane]) { free_lane = true; break; }
            }
            if (!free_lane || pending.empty()) { return; }
            std::vector<std::shared_ptr<SimRequest>> queued(pending.begin(), pending.end());
            if (hold) { followers(queued); }
            if (queued.empty()) { return; }
            auto head = queued.front();
            for (auto it = pending.begin(); it != pending.end(); ++it) {
                if (*it == head) { pending.erase(it); break; }
            }
            max_hold_rounds = std::max<std::uint64_t>(max_hold_rounds, round - head->arrive_round);
            admit(head, lane);
        }
    }
    void run_round() {
        while (!arrivals.empty() && arrivals.front()->arrive_round <= round) {
            pending.push_back(arrivals.front());
            arrivals.pop_front();
        }
        // Cancellation at the boundary (cancel_active_requests): the lane is cleared.
        if (cancel_leader_of_group >= 0 && round == cancel_at_round) {
            for (std::uint32_t lane = 0; lane < lanes; ++lane) {
                auto& r = slot[lane];
                if (r && r->leader && r->group == static_cast<std::uint32_t>(cancel_leader_of_group)) {
                    r->cancelled = r->done = true;
                    std::erase(staged, lane);
                    r.reset();
                }
            }
        }
        admission();
        // One mixed round: prompts share the window in staging order, each cut at its capture.
        std::uint32_t left = window;
        std::vector<std::uint32_t> finished;
        for (const std::uint32_t lane : staged) {
            if (left == 0) { break; }
            auto& r = *slot[lane];
            std::uint32_t n = std::min(left, r.prompt - r.cursor);
            if (r.capture && r.cursor < *r.capture) { n = std::min(n, *r.capture - r.cursor); }
            r.cursor += n;
            left -= n;
            computed += n;
            if (r.capture && r.cursor == *r.capture) { capture(r); }
            if (r.cursor == r.prompt) { finished.push_back(lane); }
        }
        // Decode rows (one token a round), then the finished prompts become decoders.
        for (std::uint32_t lane = 0; lane < lanes; ++lane) {
            auto& r = slot[lane];
            if (!r || r->prefilling) { continue; }
            if (++r->decoded >= r->output) {
                r->done = true;
                r.reset();
            }
        }
        for (const std::uint32_t lane : finished) {
            slot[lane]->prefilling = false;
            slot[lane]->first_token_round = round;
            std::erase(staged, lane);
        }
        ++round;
    }
    bool all_done() const {
        for (const auto& r : all) {
            if (!r->done) { return false; }
        }
        return true;
    }
};

struct Workload {
    std::uint32_t groups = 32, members = 8, prompt = 1000, output = 30;
    std::uint32_t singles = 0;  // requests with their own prompts, interleaved after each group
    std::uint32_t lanes = 128, window = 2048, slots = 64;
    std::uint32_t member_gap = 0;  // rounds between the arrivals of a group's members (0: all at round 0)
    std::uint32_t stale = 0;       // never-forked entries in the cache before the run (no request covers them)
    bool late = true;              // late leaders (elect_late); false: only the admission-time decision
};

static Sim simulate(const Workload& w, bool hold, std::uint32_t seed, std::uint32_t hold_ms = 5000,
                    std::int64_t cancel_group = -1, bool refuse = false, std::uint32_t page_budget = 1000000) {
    Sim sim;
    sim.hold = hold;
    sim.lanes = w.lanes;
    sim.window = w.window;
    sim.slots = w.slots;
    sim.page_budget = page_budget;
    sim.hold_ms = hold_ms;
    sim.cancel_leader_of_group = cancel_group;
    sim.refuse_captures = refuse;
    sim.late = w.late;
    sim.settings = ph::parse("1", nullptr, std::to_string(hold_ms).c_str(), nullptr);
    sim.slot.resize(w.lanes);
    std::mt19937 rng(seed);
    for (std::uint32_t i = 0; i < w.stale; ++i) {
        sim.entries[0xABCD000000000000ULL + i] = Entry{15, 0, ++sim.use_clock};
    }
    std::uint64_t id = 1;
    for (std::uint32_t g = 0; g < w.groups; ++g) {
        std::vector<int> tokens(w.prompt);
        for (auto& t : tokens) { t = static_cast<int>(rng() % 150000); }
        const auto hashes = chain(tokens);
        for (std::uint32_t m = 0; m < w.members; ++m) {
            auto r = std::make_shared<SimRequest>();
            r->id = id++;
            r->group = g;
            r->prompt = w.prompt;
            r->output = w.output;
            r->hashes = hashes;
            r->arrive_round = m * w.member_gap;
            sim.all.push_back(r);
        }
        for (std::uint32_t s = 0; s < w.singles; ++s) {
            std::vector<int> own(w.prompt);
            for (auto& t : own) { t = static_cast<int>(rng() % 150000); }
            auto r = std::make_shared<SimRequest>();
            r->id = id++;
            r->group = 1000000 + g;
            r->prompt = w.prompt;
            r->output = w.output;
            r->hashes = chain(own);
            sim.all.push_back(r);
        }
    }
    // Arrival order: by round, then by id (ids grow with arrival).
    std::vector<std::shared_ptr<SimRequest>> order = sim.all;
    std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a->arrive_round < b->arrive_round; });
    std::uint64_t next = 1;
    for (auto& r : order) { r->id = next++; }
    sim.arrivals.assign(order.begin(), order.end());
    for (std::uint32_t guard = 0; !sim.all_done() && guard < 100000; ++guard) { sim.run_round(); }
    return sim;
}

static void report(const char* name, const Workload& w, const Sim& s) {
    std::uint64_t ttft = 0, last_first = 0, n = 0;
    for (const auto& r : s.all) {
        if (r->cancelled) { continue; }
        ttft += r->first_token_round;
        last_first = std::max<std::uint64_t>(last_first, r->first_token_round);
        ++n;
    }
    std::printf("%s groups=%u members=%u prompt=%u lanes=%u window=%u slots=%u hold=%d done=%d rounds=%u "
                "computed=%llu forks=%llu forked_tokens=%llu leaders=%u refusals=%u max_queue_rounds=%llu "
                "mean_first_token_round=%.2f last_first_token_round=%llu peak_entry_pages=%u late_leaders=%u "
                "reserved_evicted=%u cold_evicted=%u\n",
                name, w.groups, w.members, w.prompt, w.lanes, w.window, w.slots, int(s.hold), int(s.all_done()),
                s.round, static_cast<unsigned long long>(s.computed), static_cast<unsigned long long>(s.forks),
                static_cast<unsigned long long>(s.forked_tokens), s.leaders, s.leader_refusals,
                static_cast<unsigned long long>(s.max_hold_rounds), n ? double(ttft) / double(n) : 0.0,
                static_cast<unsigned long long>(last_first), s.peak_entry_pages, s.late_leaders, s.reserved_evicted,
                s.cold_evicted);
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "settings") == 0) {
        const auto& s = ph::settings();
        std::printf("%d %u %u %u\n", int(s.enabled), s.min_tokens, s.hold_ms, s.scan);
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "budget") == 0) {
        std::printf("%u\n", ph::page_budget(static_cast<std::uint32_t>(std::atoi(argv[2]))));
        return 0;
    }
    unit_tests();
    cache_view_tests();
    // Scenario rows, parsed by the test.
    struct Row { const char* name; Workload w; std::uint32_t hold_ms; std::int64_t cancel; bool refuse; std::uint32_t budget; };
    const Row rows[] = {
        {"grpo_p1000", {}, 5000, -1, false, 1000000},
        {"grpo_p300", {32, 8, 300, 30, 0, 128, 2048, 64}, 5000, -1, false, 1000000},
        {"grpo_p2048", {32, 8, 2048, 30, 0, 128, 2048, 64}, 5000, -1, false, 1000000},
        {"grpo_slots4", {32, 8, 1000, 30, 0, 128, 2048, 4}, 5000, -1, false, 1000000},
        {"grpo_lanes16", {32, 8, 1000, 30, 0, 16, 2048, 64}, 5000, -1, false, 1000000},
        {"mixed_singles", {16, 8, 1000, 30, 4, 64, 2048, 64}, 5000, -1, false, 1000000},
        {"cancel_leader", {4, 8, 4000, 30, 0, 64, 2048, 64}, 5000, 0, false, 1000000},
        {"refused", {4, 8, 1000, 30, 0, 64, 2048, 64}, 5000, -1, true, 1000000},
        {"short_hold", {32, 8, 1000, 30, 0, 128, 2048, 64}, 100, -1, false, 1000000},
        {"budget_small", {32, 8, 1000, 30, 0, 128, 2048, 64}, 5000, -1, false, 40},
        {"no_groups", {64, 1, 1000, 30, 0, 32, 2048, 64}, 5000, -1, false, 1000000},
        // Groups that arrive while earlier ones decode: the cache fills with forked (hot) entries.
        {"waves_s8", {32, 8, 1000, 30, 0, 64, 2048, 8}, 5000, -1, false, 1000000},
        {"waves_s16", {32, 8, 1000, 30, 0, 64, 2048, 16}, 5000, -1, false, 1000000},
        // Never-forked entries left over from earlier traffic (cancelled followers, timeouts, upstream's own).
        {"stale64", {32, 8, 1000, 30, 0, 128, 2048, 64, 0, 64}, 5000, -1, false, 1000000},
        // Members that arrive one round apart: the first is admitted before the others are queued.
        {"staggered", {32, 8, 1000, 30, 0, 128, 2048, 64, 1, 0}, 5000, -1, false, 1000000},
        {"staggered_admission_only", {32, 8, 1000, 30, 0, 128, 2048, 64, 1, 0, false}, 5000, -1, false, 1000000},
        // A prefix larger than the page budget: the cache would refuse it at the boundary.
        {"over_budget", {8, 8, 4000, 30, 0, 64, 2048, 64}, 5000, -1, false, 40},
    };
    for (const auto& row : rows) {
        for (int hold = 0; hold < 2; ++hold) {
            const Sim s = simulate(row.w, hold != 0, 11, row.hold_ms, row.cancel, row.refuse, row.budget);
            report(row.name, row.w, s);
        }
    }
    std::printf("failures %d\n", failures);
    return failures == 0 ? 0 : 1;
}
