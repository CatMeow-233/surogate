// Fork-owned (ledger T124). In-flight shared-prefix hold: a group of requests that arrive together
// with the same prompt (a GRPO group of G rollouts) prefills that prompt once instead of G times.
//
// Upstream's shared-prefix cache (prefix_cache_impl.h, PATCHES.md #150) captures a page-aligned
// prompt prefix mid-prefill and lets later requests fork it. It plans a capture only for a prefix an
// EARLIER request's page hashes already carried and that is at least 1024 tokens long
// (SUROGATE_SERVE_SHARED_PREFIX_MIN_TOKENS), and a request is matched against captured entries only
// when it is planned for a lane. When G members are queued together, admission with the deferred
// first chunk (PATCHES.md #30) stages them in one pass: the first plans no capture (nothing was seen
// before it), every later one plans its own, the first capture wins and the others are refused
// (`shared_prefixes.contains(hash)`), and all G prefill the whole prompt. Below 1024 tokens nothing is
// shared at all.
//
// With SUROGATE_FORK_SERVE_PREFIX_HOLD=1 the executor does three things:
//  - Leader. When it admits a request, it looks at the requests that arrived after it (at most
//    `scan` of them, SUROGATE_FORK_SERVE_PREFIX_HOLD_SCAN, default 64) and computes, from the chained
//    page hashes, how many whole pages each shares with it. If some share at least `min_tokens`, it
//    asks the program to capture the prefix at the depth that saves the most tokens (pages x
//    followers sharing at least that many), on the leader's staged prefill
//    (Program::plan_shared_prefix_leader). The program refuses when the cache is off (slots 0:
//    DFlash, --batch-invariant, pipeline stages), when the slots would be full of captures in flight
//    and entries still reserved for their followers, or when the page budget cannot take the
//    prefix; then nothing is held.
//  - Late leader. A request admitted with no capture (nobody queued shared its prompt yet) leaves
//    its lane open while it prefills. When a request that arrived since the last admission pass
//    shares at least `min_tokens` with an open lane, the same decision is taken for that lane over
//    the queue behind it (elect_late). The members of a group arrive one HTTP request at a time, so
//    on an idle engine the first is usually admitted before the others are queued.
//  - Hold. While a capture is in flight (Program::shared_prefix_captures_in_flight: a prefilling
//    lane whose cursor has not reached its planned capture, and only a capture the cache would take
//    at the boundary, lane_capture), a queued request whose page hashes contain that capture's
//    prefix is skipped by admission: it stays in the queue, unplanned, and the requests behind it
//    are admitted as if it were not there. When the leader's chunk reaches the boundary the entry
//    exists and the next admission pass plans the follower onto it (it forks the prefix and
//    prefills only the rest of its prompt). When the leader is cancelled, preempted, fails, or its
//    capture is refused, no capture is in flight and the follower is admitted at once, as upstream
//    would have. A follower is never held for longer than `hold_ms` in total (then it is admitted
//    normally); its queue deadline still applies.
// The program keeps an entry the hold planned reserved (Reservations) until its planned followers
// forked it, or `hold_ms` after the capture: a reserved entry counts against new leaders and is
// evicted only after every unreserved one (evict_first). Entries the hold did not plan, and
// reserved ones past their time, are upstream's: never-hit first, then least recently used.
// The executor reads the page hashes of queued requests only from base plans that exist; it plans
// the base of the newest arrivals (at most `scan` a pass, none with a GPU prefix) and of the
// `scan` requests behind a leader, as the backfill scan would.
// There is no deadlock: a hold waits only on a lane that is already admitted and prefilling,
// whose progress does not depend on any held request, and the time bound covers anything else.
//
// Results: the tokens of a follower are those of an engine that admitted it after the capture,
// which upstream already does for a request arriving later (a fork continues from the captured
// KV and recurrent state; its remaining prompt is prefilled in different chunks, so greedy tokens
// can differ at near-ties, the tolerance upstream accepts for every shared-prefix fork). Admission
// order changes: a held follower is overtaken. Off (unset or any value but "1"): upstream.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace surogate_fork::prefix_hold {

inline constexpr const char* kSwitch      = "SUROGATE_FORK_SERVE_PREFIX_HOLD";
inline constexpr const char* kMinTokens   = "SUROGATE_FORK_SERVE_PREFIX_HOLD_MIN_TOKENS";
inline constexpr const char* kHoldMs      = "SUROGATE_FORK_SERVE_PREFIX_HOLD_MS";
inline constexpr const char* kScan        = "SUROGATE_FORK_SERVE_PREFIX_HOLD_SCAN";
inline constexpr const char* kPageFraction = "SUROGATE_FORK_SERVE_SHARED_PREFIX_PAGE_FRACTION";

using Hashes = std::vector<std::uint64_t>;

/// Tokens per KV page, upstream's kPagedKVPageSize (core/paged_kv_cache.h; a test pins the two).
inline constexpr std::uint32_t kPageTokens = 64;

/// A capture a prefilling lane will take: the prefix through `pages` whole pages, named by the
/// chained hash of its last page.
struct Capture {
    std::uint32_t pages = 0;
    std::uint64_t hash  = 0;
};

struct Settings {
    bool enabled             = false;
    std::uint32_t min_tokens = 128;   // shortest prefix worth a capture
    std::uint32_t hold_ms    = 5000;  // longest a follower is held, in total
    std::uint32_t scan       = 64;    // queued requests a leader looks at for followers
};

/// A positive decimal integer, or `fallback` for unset, empty, malformed or zero values.
inline std::uint32_t parse_positive(const char* raw, std::uint32_t fallback) noexcept {
    if (raw == nullptr || *raw == '\0') { return fallback; }
    char* end = nullptr;
    const unsigned long value = std::strtoul(raw, &end, 10);
    if (end == raw || *end != '\0' || value == 0 || value > 0xFFFFFFFFUL) { return fallback; }
    return static_cast<std::uint32_t>(value);
}

inline Settings parse(const char* on, const char* min_tokens, const char* hold_ms, const char* scan) {
    Settings s;
    s.enabled    = on != nullptr && std::strcmp(on, "1") == 0;
    s.min_tokens = parse_positive(min_tokens, s.min_tokens);
    s.hold_ms    = parse_positive(hold_ms, s.hold_ms);
    s.scan       = parse_positive(scan, s.scan);
    return s;
}

/// The settings, read once per process.
inline const Settings& settings() {
    static const Settings value =
        parse(std::getenv(kSwitch), std::getenv(kMinTokens), std::getenv(kHoldMs), std::getenv(kScan));
    return value;
}

/// Whole pages two chained page-hash lists have in common. A page's hash names the prefix through
/// it (shared_prefix_hashes), so equality at page k implies equality at every page before it and
/// the common length is found by bisection; a collision costs at most one capture, because a
/// fork compares the tokens (prefix_matches) before it reuses anything.
inline std::size_t common_pages(std::span<const std::uint64_t> a, std::span<const std::uint64_t> b) noexcept {
    std::size_t lo = 0, hi = std::min(a.size(), b.size());
    while (lo < hi) {  // invariant: the first lo pages match; pages past hi do not (or do not exist)
        const std::size_t mid = lo + (hi - lo + 1) / 2;
        if (a[mid - 1] == b[mid - 1]) { lo = mid; } else { hi = mid - 1; }
    }
    return lo;
}

/// Whether a request with these page hashes would fork the prefix `capture` takes.
inline bool covered(std::span<const std::uint64_t> hashes, const Capture& capture) noexcept {
    return capture.pages != 0 && capture.pages <= hashes.size() && hashes[capture.pages - 1] == capture.hash;
}

struct LeaderChoice {
    std::uint32_t pages     = 0;  // 0: no capture
    std::uint64_t hash      = 0;
    std::uint32_t followers = 0;  // queued requests that share at least `pages`
};

/// The capture depth that saves the most prefill: over the queued requests' common page counts
/// with the leader, the depth d maximising d x (requests sharing at least d pages), at least
/// `min_pages` deep. Ties go to the deeper prefix (fewer followers, same tokens saved, fewer
/// borrowed pages for the rest).
inline LeaderChoice choose_leader(std::span<const std::uint64_t> leader, std::vector<std::uint32_t> commons,
                                  std::uint32_t min_pages) {
    LeaderChoice best;
    std::sort(commons.begin(), commons.end(), std::greater<>());
    std::uint64_t best_saved = 0;
    for (std::size_t i = 0; i < commons.size(); ++i) {
        const std::uint32_t depth = commons[i];
        if (depth < std::max<std::uint32_t>(min_pages, 1)) { break; }
        if (i + 1 < commons.size() && commons[i + 1] == depth) { continue; }  // count all at this depth
        const std::uint64_t saved = static_cast<std::uint64_t>(depth) * (i + 1);
        if (saved > best_saved) {
            best_saved     = saved;
            best.pages     = depth;
            best.followers = static_cast<std::uint32_t>(i + 1);
        }
    }
    if (best.pages != 0) { best.hash = leader[best.pages - 1]; }
    return best;
}

/// Whether the cache can take one more capture without evicting an entry a follower still needs:
/// captures in flight plus the entries the reservations protect stay below the slots (eviction
/// takes an unreserved entry first, evict_first), and the new prefix's own pages fit the page
/// budget beside the entries and the captures in flight.
inline bool leader_fits(std::uint32_t in_flight, std::uint32_t reserved_entries, std::uint32_t slots,
                        std::uint32_t owned_pages, std::uint32_t entry_pages_in_flight,
                        std::uint32_t page_budget) noexcept {
    if (slots == 0 || owned_pages == 0) { return false; }
    if (in_flight + reserved_entries + 1 > slots) { return false; }
    return owned_pages <= page_budget &&
           static_cast<std::uint64_t>(entry_pages_in_flight) + owned_pages <= page_budget;
}

/// The shared-prefix page budget. Unset: upstream's capacity/8. A fraction in (0, 1]: that share
/// of the pool, at least one page. Anything else: upstream's, with one line on stderr.
inline std::uint32_t page_budget(std::uint32_t capacity_pages, const char* raw) {
    const std::uint32_t upstream = capacity_pages / 8;
    if (raw == nullptr || *raw == '\0') { return upstream; }
    char* end = nullptr;
    const double f = std::strtod(raw, &end);
    if (end == raw || *end != '\0' || !(f > 0.0) || f > 1.0) {
        std::fprintf(stderr, "%s=%s ignored (a fraction in (0, 1]); the shared-prefix budget stays capacity/8\n",
                     kPageFraction, raw);
        return upstream;
    }
    const auto pages = static_cast<std::uint32_t>(static_cast<double>(capacity_pages) * f);
    return std::max<std::uint32_t>(pages, 1);
}
inline std::uint32_t page_budget(std::uint32_t capacity_pages) {
    return page_budget(capacity_pages, std::getenv(kPageFraction));
}

/// A lane's planned capture as the hold sees it: in flight while the lane prefills and its cursor
/// is short of the capture, and only when capture_shared_prefix would take it (the prefix owns at
/// least one page beyond what the lane borrows, and no more than the page budget). A capture the
/// cache will refuse at the boundary holds nobody.
inline std::optional<Capture> lane_capture(bool prefilling, const std::optional<std::uint32_t>& capture_tokens,
                                           std::uint64_t hash, std::uint32_t cursor, std::uint32_t borrowed_pages,
                                           std::uint32_t page_budget) noexcept {
    if (!prefilling || !capture_tokens || cursor >= *capture_tokens) { return std::nullopt; }
    const std::uint32_t pages = *capture_tokens / kPageTokens;
    if (pages <= borrowed_pages || pages - borrowed_pages > page_budget) { return std::nullopt; }
    return Capture{pages, hash};
}

/// Captures in flight on the lanes other than `except`, and their pages. `capture_of(lane)` is
/// lane_capture for that lane.
struct Load {
    std::uint32_t in_flight = 0;
    std::uint32_t pages     = 0;
};
template <class CaptureOf>
Load in_flight_load(std::uint32_t lanes, std::uint32_t except, CaptureOf&& capture_of) {
    Load load;
    for (std::uint32_t lane = 0; lane < lanes; ++lane) {
        if (lane == except) { continue; }
        if (const std::optional<Capture> capture = capture_of(lane)) {
            ++load.in_flight;
            load.pages += capture->pages;
        }
    }
    return load;
}

/// The captures the hold planned, and how long their entries are kept for the followers. An entry
/// is reserved from the plan until its planned followers have forked it, or `hold_ms` after the
/// capture landed (a held follower is admitted at the next pass once the entry exists; one that
/// was cancelled, timed out or went elsewhere no longer needs it), or once the capture is neither
/// in flight nor in the cache (refused, leader gone). A reserved entry counts against new leaders
/// (leader_fits) and is the last eviction victim (evict_first). Entries the hold did not plan --
/// upstream's own captures -- are never reserved: they keep upstream's treatment. That includes a
/// later capture of a hash whose planned capture already landed (captured() re-arms only a capture
/// still awaited), and drop_shared_prefixes ends every landed reservation with its entry
/// (entries_dropped), so a recapture by upstream after KV pressure is not reserved.
class Reservations {
public:
    using Clock = std::chrono::steady_clock;
    void planned(std::uint64_t hash, std::uint32_t followers, Clock::time_point now) {
        reserved_[hash] = Reservation{.followers = std::max<std::uint32_t>(followers, 1), .planned = now, .captured = {}};
    }
    /// capture_shared_prefix took the entry. Only the capture a plan still awaits is the hold's: a second
    /// capture of the same hash (upstream's, after the first entry was dropped or evicted) does not re-arm
    /// it. A re-plan goes through planned(), which awaits a capture again.
    void captured(std::uint64_t hash, Clock::time_point now) {
        if (const auto it = reserved_.find(hash); it != reserved_.end() && !it->second.captured) {
            it->second.captured = now;
        }
    }
    /// The cache dropped every entry (drop_shared_prefixes): only plans whose capture is still in
    /// flight keep their reservation. Erases only.
    template <class InFlight>
    void entries_dropped(InFlight&& in_flight) {
        for (auto it = reserved_.begin(); it != reserved_.end();) {
            if (in_flight(it->first)) { ++it; } else { it = reserved_.erase(it); }
        }
    }
    /// Whether the entry `hash`, forked `hits` times so far, is still kept for its followers.
    [[nodiscard]] bool protects(std::uint64_t hash, std::uint32_t hits, Clock::time_point now,
                                std::uint32_t hold_ms) const {
        if (reserved_.empty()) { return false; }
        const auto it = reserved_.find(hash);
        if (it == reserved_.end() || hits >= it->second.followers) { return false; }
        const Clock::time_point since = it->second.captured ? *it->second.captured : it->second.planned;
        return now - since < std::chrono::milliseconds(hold_ms);
    }
    /// Drops what no longer reserves anything: expired or fully forked entries, and plans that are
    /// neither in flight nor in the cache. `in_flight(hash)` and `entry_hits(hash)` (null when the
    /// cache has no such entry) are the program's view.
    template <class InFlight, class EntryHits>
    void prune(Clock::time_point now, std::uint32_t hold_ms, InFlight&& in_flight, EntryHits&& entry_hits) {
        for (auto it = reserved_.begin(); it != reserved_.end();) {
            const std::optional<std::uint32_t> hits = entry_hits(it->first);
            const bool live = hits ? protects(it->first, *hits, now, hold_ms) : in_flight(it->first);
            if (live) { ++it; } else { it = reserved_.erase(it); }
        }
    }
    [[nodiscard]] bool empty() const noexcept { return reserved_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return reserved_.size(); }

private:
    struct Reservation {
        std::uint32_t followers = 1;
        Clock::time_point planned{};
        std::optional<Clock::time_point> captured;
    };
    std::unordered_map<std::uint64_t, Reservation> reserved_;
};

/// The entries (hash, hits) the reservations still protect.
template <class Entries, class HashOf, class HitsOf>
std::uint32_t protected_entries(const Entries& entries, HashOf&& hash_of, HitsOf&& hits_of,
                                const Reservations& reservations, Reservations::Clock::time_point now,
                                std::uint32_t hold_ms) {
    std::uint32_t count = 0;
    if (reservations.empty()) { return 0; }
    for (const auto& entry : entries) {
        count += reservations.protects(hash_of(entry), hits_of(entry), now, hold_ms) ? 1U : 0U;
    }
    return count;
}

/// capture_shared_prefix's eviction order with the reservations: an unreserved entry goes before a
/// reserved one; otherwise upstream's order (never hit first, then least recently used). Whether
/// `a` goes before the current victim `b`. With no reservation it is upstream's comparison.
inline bool evict_first(bool a_cold, std::uint64_t a_last_use, bool a_reserved, bool b_cold, std::uint64_t b_last_use,
                        bool b_reserved) noexcept {
    if (a_reserved != b_reserved) { return !a_reserved; }
    return a_cold != b_cold ? a_cold : a_last_use < b_last_use;
}

/// What plan_shared_prefix_leader does with a request to capture `pages` (hash `hash`) on a
/// prefilling lane: refuse, keep the identical plan it has, or plan it.
enum class LeaderPlan : std::uint8_t { Refuse, Already, Plan };
struct LeaderInputs {
    std::uint32_t pages = 0;
    std::uint64_t hash  = 0;
    std::uint32_t cursor = 0, prompt_tokens = 0;
    bool entry_exists = false;                    // shared_prefixes has the hash already
    std::optional<std::uint32_t> planned_tokens;  // the lane's current capture plan
    std::uint64_t planned_hash = 0;
    Load others;                                  // captures in flight on the other lanes
    std::uint32_t reserved_entries = 0;           // entries the reservations protect
    std::uint32_t slots = 0, borrowed_pages = 0, entry_pages = 0, page_budget = 0;
};
inline LeaderPlan decide_leader(const LeaderInputs& in) noexcept {
    const std::uint32_t tokens = in.pages * kPageTokens;
    if (in.slots == 0 || in.pages == 0 || tokens <= in.cursor || tokens >= in.prompt_tokens || in.entry_exists) {
        return LeaderPlan::Refuse;
    }
    if (in.planned_tokens && *in.planned_tokens == tokens && in.planned_hash == in.hash) { return LeaderPlan::Already; }
    const std::uint32_t owned = in.pages > in.borrowed_pages ? in.pages - in.borrowed_pages : 0U;
    return leader_fits(in.others.in_flight, in.reserved_entries, in.slots, owned, in.entry_pages + in.others.pages,
                       in.page_budget)
               ? LeaderPlan::Plan
               : LeaderPlan::Refuse;
}

/// How long each queued request has been held, so no follower is held past `hold_ms` in total.
class HoldClock {
public:
    using Clock = std::chrono::steady_clock;
    /// True while request `id` may still be held at `now`; the first call starts its clock.
    bool may_hold(std::uint64_t id, Clock::time_point now, std::uint32_t hold_ms) {
        auto [it, inserted] = since_.try_emplace(id, now);
        if (inserted) { ++held_requests_; }
        return now - it->second < std::chrono::milliseconds(hold_ms);
    }
    /// Forget requests that are no longer queued (admitted, cancelled, expired).
    template <class Live> void prune(const Live& live_ids) {
        for (auto it = since_.begin(); it != since_.end();) {
            if (!live_ids.contains(it->first)) { it = since_.erase(it); } else { ++it; }
        }
    }
    [[nodiscard]] std::size_t size() const noexcept { return since_.size(); }
    /// Requests ever held (a counter for the trace).
    [[nodiscard]] std::uint64_t held_requests() const noexcept { return held_requests_; }

private:
    std::unordered_map<std::uint64_t, Clock::time_point> since_;
    std::uint64_t held_requests_ = 0;
};

/// Removes from `queued` (the admission snapshot, front first) every request that waits on a
/// capture in flight and still may be held; the whole queue is looked at, because the backfill
/// scan behind a protected head reaches all of it. `hashes_of(r)`
/// returns the request's page hashes or null (no hashes: never held); `id_of(r)` its id. Clocks of
/// requests no longer queued are dropped; a queued request keeps its clock across captures, so a
/// run of captures cannot hold it past `hold_ms` in total. Returns the requests removed.
template <class Queue, class HashesOf, class IdOf>
std::size_t filter_held(Queue& queued, std::span<const Capture> captures, HashesOf&& hashes_of, IdOf&& id_of,
                        HoldClock& clock, HoldClock::Clock::time_point now, const Settings& s) {
    if (clock.size() != 0) {
        std::unordered_set<std::uint64_t> live;
        live.reserve(queued.size());
        for (const auto& request : queued) { live.insert(id_of(request)); }
        clock.prune(live);
    }
    if (captures.empty()) { return 0; }
    std::size_t kept    = 0;
    const std::size_t n = queued.size();
    for (std::size_t i = 0; i < n; ++i) {
        bool hold = false;
        if (const Hashes* hashes = hashes_of(queued[i])) {
            for (const Capture& capture : captures) {
                if (covered(*hashes, capture)) { hold = true; break; }
            }
        }
        if (hold && clock.may_hold(id_of(queued[i]), now, s.hold_ms)) { continue; }
        if (kept != i) { queued[kept] = std::move(queued[i]); }
        ++kept;
    }
    const std::size_t removed = n - kept;
    queued.resize(kept);
    return removed;
}

/// The leader decision for `leader` (being admitted, id `self`): common pages with each of the
/// first `settings.scan` queued requests that arrived after it (ids grow with arrival). Requests
/// ahead of it in the queue are skipped: they are held on another capture or lead their own.
template <class Queue, class HashesOf, class IdOf>
LeaderChoice leader_for(std::span<const std::uint64_t> leader, std::uint64_t self, const Queue& queued,
                        HashesOf&& hashes_of, IdOf&& id_of, std::uint32_t page_tokens, const Settings& s) {
    std::vector<std::uint32_t> commons;
    std::size_t looked = 0;
    for (const auto& request : queued) {
        if (looked >= s.scan) { break; }
        if (id_of(request) <= self) { continue; }  // ahead of the leader: held or a leader itself
        ++looked;
        const Hashes* hashes = hashes_of(request);
        if (hashes == nullptr) { continue; }
        const auto common = static_cast<std::uint32_t>(common_pages(leader, *hashes));
        if (common != 0) { commons.push_back(common); }
    }
    const std::uint32_t min_pages = (s.min_tokens + page_tokens - 1) / page_tokens;
    return choose_leader(leader, std::move(commons), min_pages);
}

/// The executor's decision for a request it admits: the capture to plan on its lane (none:
/// choice.pages == 0), and its id and page hashes for a late decision if the lane stays open.
struct Admission {
    LeaderChoice choice;
    std::uint64_t id = 0;
    Hashes hashes;
};

/// A prefilling lane that leads no capture yet, with its prompt's page hashes: a request that
/// arrives while it prefills may still share its prompt (the members of a group arrive one HTTP
/// request at a time, so the first is often admitted before the rest are queued).
struct OpenLane {
    std::uint32_t lane = 0;
    std::uint64_t id   = 0;  // the request on the lane
    Hashes hashes;
};

/// Late leaders: for each open lane, when a request that arrived since the last pass (id above
/// `seen`) shares at least `min_tokens` of whole pages with it, the leader decision is taken for
/// that lane now, over the queue behind it (leader_for), and `plan(lane, choice)` asks the
/// program to capture on it (the program refuses once the lane's cursor is past the depth). A lane
/// that gets a capture is no longer open. Returns the captures planned. `seen` is not changed.
template <class Queue, class HashesOf, class IdOf, class Plan>
std::size_t elect_late(std::vector<OpenLane>& open, const Queue& queued, std::uint64_t seen, HashesOf&& hashes_of,
                       IdOf&& id_of, Plan&& plan, std::uint32_t page_tokens, const Settings& s) {
    if (open.empty()) { return 0; }
    const std::uint32_t min_pages = std::max<std::uint32_t>((s.min_tokens + page_tokens - 1) / page_tokens, 1);
    std::size_t planned = 0;
    for (auto it = open.begin(); it != open.end();) {
        bool arrival = false;
        std::size_t looked = 0;
        for (const auto& request : queued) {
            if (looked >= s.scan) { break; }
            const std::uint64_t id = id_of(request);
            if (id <= it->id) { continue; }
            ++looked;
            if (id <= seen) { continue; }
            const Hashes* hashes = hashes_of(request);
            if (hashes != nullptr && common_pages(it->hashes, *hashes) >= min_pages) {
                arrival = true;
                break;
            }
        }
        if (arrival) {
            const LeaderChoice choice = leader_for(std::span<const std::uint64_t>(it->hashes), it->id, queued, hashes_of,
                                                   id_of, page_tokens, s);
            if (choice.pages != 0 && plan(it->lane, choice)) {
                ++planned;
                it = open.erase(it);
                continue;
            }
        }
        ++it;
    }
    return planned;
}

/// The highest request id in `queued` (0 for none): what the next pass counts as already seen.
template <class Queue, class IdOf>
std::uint64_t newest_id(const Queue& queued, std::uint64_t seen, IdOf&& id_of) {
    for (const auto& request : queued) { seen = std::max<std::uint64_t>(seen, id_of(request)); }
    return seen;
}

}  // namespace surogate_fork::prefix_hold
