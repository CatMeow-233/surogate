// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host side of the fork's grammar-mask staging (ledger T43): the switch, the row-parallel fill and the grouping of
// lanes into contiguous copies. No CUDA here; surogate_fork/constraint_stage.h adds the pinned arena and the upload.
//
// Upstream (csrc/src/serve/family/impl/runtime/program_impl.h, ProgramImplCore::update_constraint) handles a
// constrained row inside the per-row staging loop of every decode round: it feeds the row's new ledger tokens to the
// grammar matcher (accept), computes the next-token bitmask (fill, the expensive part: llguidance documents "up to a
// millisecond for a 100k tokenizer"), and enqueues one pageable cudaMemcpyAsync of the row's bitmask. The rows run one
// after another on the worker thread, between the previous round's synchronous consume and the next launch.
//
// SUROGATE_SERVE_CONSTRAINT_THREADS=N (N >= 1) moves accept and fill of every constrained row of a round out of that
// loop, before it, onto N threads (the worker thread and N - 1 pool threads); the bitmasks land in a pinned arena
// laid out like the device bitmask tensor, and are uploaded with one cudaMemcpyAsync per run of consecutive lanes.
// N = 1 keeps the fill serial and changes only the copies. Unset or 0: upstream's loop. The masks, and so the sampled
// tokens, are bit-identical either way: each row's matcher sees the same tokens in the same order and computes the same
// mask; only the thread and the moment differ.

#pragma once

#include "core/host_worker_pool.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace surogate_fork::constraint {

/// Largest accepted SUROGATE_SERVE_CONSTRAINT_THREADS.
inline constexpr std::uint32_t kMaxFillThreads = 64;

/// Parses a SUROGATE_SERVE_CONSTRAINT_THREADS value: null or empty is 0; otherwise a decimal integer in
/// [0, kMaxFillThreads], or std::invalid_argument naming the variable.
inline std::uint32_t parse_fill_threads(const char* value) {
    if (value == nullptr || *value == '\0') {
        return 0;
    }
    std::uint32_t threads = 0;
    for (const char* c = value; *c != '\0'; ++c) {
        if (*c < '0' || *c > '9' || threads > kMaxFillThreads) {
            throw std::invalid_argument(std::string("SUROGATE_SERVE_CONSTRAINT_THREADS must be an integer in [0, ") +
                                        std::to_string(kMaxFillThreads) + "], got '" + value + "'");
        }
        threads = threads * 10 + static_cast<std::uint32_t>(*c - '0');
    }
    if (threads > kMaxFillThreads) {
        throw std::invalid_argument(std::string("SUROGATE_SERVE_CONSTRAINT_THREADS must be an integer in [0, ") +
                                    std::to_string(kMaxFillThreads) + "], got '" + value + "'");
    }
    return threads;
}

/// SUROGATE_SERVE_CONSTRAINT_THREADS, read and validated once per process (the engine reads it when it binds its
/// sampling tensors, so an invalid value fails engine construction).
inline std::uint32_t fill_threads() {
    static const std::uint32_t threads = parse_fill_threads(std::getenv("SUROGATE_SERVE_CONSTRAINT_THREADS"));
    return threads;
}

/// A run of consecutive lanes, one host-to-device copy.
struct LaneRun {
    std::uint32_t first;
    std::uint32_t count;
};

/// The distinct lanes grouped into maximal runs of consecutive values, ascending. Only the given lanes are covered:
/// a lane between two runs is never copied, so a device row this round did not fill is never overwritten.
inline std::vector<LaneRun> lane_runs(std::vector<std::uint32_t> lanes) {
    std::sort(lanes.begin(), lanes.end());
    lanes.erase(std::unique(lanes.begin(), lanes.end()), lanes.end());
    std::vector<LaneRun> runs;
    for (const std::uint32_t lane : lanes) {
        if (!runs.empty() && runs.back().first + runs.back().count == lane) {
            ++runs.back().count;
        } else {
            runs.push_back({lane, 1});
        }
    }
    return runs;
}

/// Runs fn(i) for every i in [0, n) on the calling thread and up to threads - 1 pool threads, and returns once every
/// call has finished. Rows are handed out one at a time from a shared counter, so a slow row does not hold up the
/// others. If calls throw, every row still runs, and the exception of the lowest failing row is rethrown on the
/// calling thread: the same exception upstream's serial loop would have thrown first.
class RowFillPool {
public:
    explicit RowFillPool(std::uint32_t threads)
        : threads_(threads),
          helpers_(threads > 1 ? std::make_unique<sinfer::HostWorkerPool>(threads - 1, threads - 1) : nullptr) {
        if (threads == 0) {
            throw std::invalid_argument("RowFillPool needs at least one thread");
        }
    }

    [[nodiscard]] std::uint32_t threads() const noexcept {
        return threads_;
    }

    template <class Fn>
    void for_each(std::size_t n, Fn&& fn) {
        if (n == 0) {
            return;
        }
        errors_.assign(n, nullptr);
        std::atomic<std::size_t> next{0};
        auto work = [&] {
            for (std::size_t i = next.fetch_add(1, std::memory_order_relaxed); i < n;
                 i = next.fetch_add(1, std::memory_order_relaxed)) {
                try {
                    fn(i);
                } catch (...) {
                    errors_[i] = std::current_exception();
                }
            }
        };
        const std::size_t helpers = helpers_ ? std::min<std::size_t>(threads_ - 1, n - 1) : 0;
        std::vector<std::future<void>> pending;
        pending.reserve(helpers);
        std::exception_ptr submit_error;
        try {
            for (std::size_t h = 0; h < helpers; ++h) {
                pending.push_back(helpers_->submit(work));
            }
        } catch (...) {
            submit_error = std::current_exception();  // the rows still run, on the threads already given work
        }
        work();
        for (std::future<void>& f : pending) {
            f.get();
        }
        for (const std::exception_ptr& error : errors_) {
            if (error) {
                std::rethrow_exception(error);
            }
        }
        if (submit_error) {
            std::rethrow_exception(submit_error);
        }
    }

private:
    std::uint32_t threads_;
    std::unique_ptr<sinfer::HostWorkerPool> helpers_;
    std::vector<std::exception_ptr> errors_;
};

}  // namespace surogate_fork::constraint
