// Fork-owned (ledger T67). The serve engine's per-request sampling tables as a pool of rows.
//
// Upstream lays out two dense tables over the whole vocabulary with one column per lane
// (family/impl/runtime/layouts_impl.h, persistent_layout): `sampling token counts` (I32) and
// `sampling logit bias` (FP32), [token_domain, max_concurrency] each, so 8 bytes per vocabulary
// entry per lane. A request reads its counts column only when one of its penalties is set
// (install_sampling hands the sampler a null pointer otherwise) and its bias column only when it
// carries a logit_bias map (start_prefill_lane), and the penalties default to zero. The sampler
// and the speculative round already take null pointers for both (api/ops/sampling.h).
//
// SUROGATE_FORK_SERVE_SAMPLING_ROW_POOL=K (an integer >= 1, read once per process) lays both tables
// out with min(K, max_concurrency) columns and hands a column to a request only when it has a
// logit_bias or a nonzero penalty, for the request's lifetime on its lane; the column goes back
// when the request completes or its lane is cleared (abort, preemption, eviction). A request that
// needs a column while all K are held stays queued: can_admit_lane refuses its lanes, the same
// refusal a short KV pool gives, and the executor retries at the next round boundary. Every
// column a request holds is zeroed when it is handed out (the counts) or overwritten (the bias),
// as upstream does per lane, so the sampler reads the same values; a request without either gets
// the null pointers it gets upstream. Unset, 0 or anything that is not a positive integer keeps
// upstream's one column per lane, column = lane, and the per-request memset of the lane's counts.
//
// What a full pool costs. Admission is first come, first served: a queue head that needs a column
// while all K are held gets no lane, and under the default --kv-admission ondemand nothing behind
// it goes first, so every queued request waits, those that need no column too (in reserve mode
// the protection ledger reasons on lanes and pages only, finds the head unblocked and backfills
// nothing either). Admission order does not change; admission time does. A penalty that applies
// to every request (the server's --presence-penalty, --frequency-penalty or --repetition-penalty,
// or one in the artifact's generation_config.json) makes every request need a column, which caps
// the requests running at once at K. The engine therefore prints the pool at startup
// (startup_note) and says once, the first time a request is refused for want of a column, that
// the queue now waits for one (warn_pool_full_once).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace surogate_fork::sampling_row_pool {

/// K from SUROGATE_FORK_SERVE_SAMPLING_ROW_POOL, or 0 for upstream's one column per lane.
inline std::uint32_t parse_rows(const char* value) noexcept {
    if (value == nullptr || *value == '\0') { return 0; }
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || parsed == 0 || parsed > 0xFFFFFFFFUL) { return 0; }
    return static_cast<std::uint32_t>(parsed);
}

inline std::uint32_t configured_rows() {
    static const std::uint32_t rows = parse_rows(std::getenv("SUROGATE_FORK_SERVE_SAMPLING_ROW_POOL"));
    return rows;
}

/// Columns of the two tables for an engine with `lanes` lanes and a pool of `configured` rows.
inline std::uint32_t rows_for(std::uint32_t lanes, std::uint32_t configured) noexcept {
    return configured == 0 ? lanes : std::min(configured, lanes);
}
inline std::uint32_t rows_for(std::uint32_t lanes) { return rows_for(lanes, configured_rows()); }

/// install_sampling's own test for the counts column (presence, frequency, repetition), plus the
/// bias map: the request reads one of the two tables.
inline bool needs_row(bool has_logit_bias, float presence_penalty, float frequency_penalty,
                      float repetition_penalty) noexcept {
    return has_logit_bias || presence_penalty != 0.0F || frequency_penalty != 0.0F ||
           repetition_penalty != 1.0F;
}

/// The startup line of a pooled engine; nothing in per-lane mode.
inline void startup_note(bool pooled, std::uint32_t rows, std::uint32_t lanes) {
    if (!pooled) { return; }
    std::fprintf(stderr,
                 "sampling row pool (SUROGATE_FORK_SERVE_SAMPLING_ROW_POOL): %u columns for %u lanes; "
                 "requests with a logit_bias or a nonzero penalty hold one while they run, and when all "
                 "are held the queue head waits and every request behind it waits too. A default "
                 "penalty (--presence-penalty, --frequency-penalty, --repetition-penalty or "
                 "generation_config.json) caps concurrency at %u.\n",
                 rows, lanes, rows);
    std::fflush(stderr);
}

/// Once per process: the first request refused for want of a column. True when this call warned.
inline bool warn_pool_full_once(std::uint32_t rows) noexcept {
    static std::atomic<bool> warned{false};
    if (warned.exchange(true, std::memory_order_relaxed)) { return false; }
    std::fprintf(stderr,
                 "sampling row pool: all %u columns are held; a request that needs one (logit_bias or a "
                 "penalty) waits at the queue head and the requests behind it wait with it. Raise "
                 "SUROGATE_FORK_SERVE_SAMPLING_ROW_POOL or unset it if this repeats.\n",
                 rows);
    std::fflush(stderr);
    return true;
}

/// Which column each lane's request uses. Per-lane mode is upstream's layout: lane l always uses
/// column l. Pooled mode hands out the lowest free column. Not thread-safe: the engine worker
/// owns it, as it owns the lanes.
class Pool {
public:
    void reset(std::uint32_t lanes, std::uint32_t rows, bool pooled) {
        if (rows == 0 || rows > lanes || (!pooled && rows != lanes)) {
            throw std::invalid_argument("sampling row pool: invalid column count");
        }
        pooled_ = pooled;
        owner_.assign(rows, -1);
        row_of_.assign(lanes, -1);
        if (!pooled_) {
            for (std::uint32_t lane = 0; lane < lanes; ++lane) {
                owner_[lane] = static_cast<std::int32_t>(lane);
                row_of_[lane] = static_cast<std::int32_t>(lane);
            }
        }
    }

    [[nodiscard]] bool pooled() const noexcept { return pooled_; }
    [[nodiscard]] std::uint32_t rows() const noexcept { return static_cast<std::uint32_t>(owner_.size()); }
    /// The lane's column, or -1 when it holds none (pooled mode only).
    [[nodiscard]] std::int32_t row_of(std::uint32_t lane) const noexcept {
        return lane < row_of_.size() ? row_of_[lane] : -1;
    }
    [[nodiscard]] std::uint32_t free_rows() const noexcept {
        return static_cast<std::uint32_t>(std::count(owner_.begin(), owner_.end(), -1));
    }
    /// May a request that `needs` a column start on `lane` now?
    [[nodiscard]] bool admits(std::uint32_t lane, bool needs) const noexcept {
        if (!pooled_ || !needs) { return true; }
        return row_of(lane) >= 0 || std::find(owner_.begin(), owner_.end(), -1) != owner_.end();
    }
    /// admits(), and the once-per-process warning on the first refusal (the admission hooks).
    [[nodiscard]] bool admits_or_warn(std::uint32_t lane, bool needs) const noexcept {
        if (admits(lane, needs)) { return true; }
        (void)warn_pool_full_once(rows());
        return false;
    }
    /// A request starts on `lane`: the column it uses, or -1 when it needs none (pooled mode).
    /// Throws when it needs one and none is free, which admission rules out.
    std::int32_t assign(std::uint32_t lane, bool needs) {
        if (lane >= row_of_.size()) { throw std::out_of_range("sampling row pool: lane out of range"); }
        if (!pooled_) { return row_of_[lane]; }
        if (!needs) {
            release(lane);
            return -1;
        }
        if (row_of_[lane] >= 0) { return row_of_[lane]; }
        const auto it = std::find(owner_.begin(), owner_.end(), -1);
        if (it == owner_.end()) {
            throw std::logic_error("sampling row pool: no free column for an admitted request");
        }
        *it = static_cast<std::int32_t>(lane);
        row_of_[lane] = static_cast<std::int32_t>(it - owner_.begin());
        return row_of_[lane];
    }
    /// The lane's request is over: its column goes back (pooled mode; per-lane mode keeps it).
    void release(std::uint32_t lane) noexcept {
        if (!pooled_ || lane >= row_of_.size() || row_of_[lane] < 0) { return; }
        owner_[static_cast<std::size_t>(row_of_[lane])] = -1;
        row_of_[lane] = -1;
    }

private:
    bool pooled_ = false;
    std::vector<std::int32_t> owner_;  ///< column -> lane, -1 when free
    std::vector<std::int32_t> row_of_; ///< lane -> column, -1 when none
};

}  // namespace surogate_fork::sampling_row_pool
