// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// OpenMP team sizes and the ordered reduction for the CPU optimizer regions of
// csrc/src/runtime/optimizers/cpu_adamw.cpp (fork ledger T5).
//
// libgomp sizes its default team once, from the CPU mask of the process. Each trainer rank thread then pins
// itself to its GPU's CPUs (set_cpu_affinity -> nvmlDeviceSetCpuAffinity, which sets the calling thread only),
// team threads inherit that mask, and on a multi-socket or multi-NUMA host a default team runs more threads
// than its CPUs and spin-waits at every barrier. Every region of cpu_adamw.cpp therefore runs OmpTeam(n).threads:
//   - 1 when n < kOmpMinParallelElems: the region's if clause is false and the loop runs on the calling thread,
//     because below that size the fork/join costs more than the parallel loop saves;
//   - otherwise the CPUs in the calling thread's affinity mask, divided by the number of callers whose masks
//     overlap it and that are in a region or left one within their sharing window (a process's rank threads can
//     all pin to the same CPUs), at least 1 and at most omp_get_max_threads(), so OMP_NUM_THREADS still lowers it.
// The mask is read on every such call (one sched_getaffinity syscall), so a thread that re-pins is followed;
// worker threads libgomp already created for it keep the mask they started with.
// A caller is counted from its first such region until its thread exits, except while it has been idle for
// longer than its sharing window: kOmpSharerGapFactor times the longest idle interval it has had between two of
// its regions, and at least kOmpSharerWindowNs. A rank thread's longest interval is a forward/backward pass, so
// it keeps counting between optimizer steps however long they take, from its third step on (it has no interval
// before its second region, and an interval longer than twice the longest so far is not covered either); a
// thread that ran the optimizer a few times in a row and stopped (the Python thread through the AsyncStaleAdamW
// debug binding with overlap=False) stops counting after kOmpSharerWindowNs and does not halve its neighbours'
// teams for the rest of the process. The registry's mutex is held only for that bookkeeping; a forked child that
// never runs the optimizer is unaffected.
//
// A serial group (ledger T14) is a rank thread and the CUDA host functions it enqueues. Their regions never overlap
// in time: the rank thread joins the host functions (wait_all_offloads) before its own next region. The rank thread
// names its group with set_omp_serial_group(key); a host function passes the same key as OmpHostFunction{key}. The
// members of a group count once, together, when a caller counts its sharers, so the host function's regions and
// the rank thread's optimizer regions do not halve each other's teams, while a caller outside the group still sees
// the group as one sharer. The rank thread does keep running while a host function's region runs, outside any
// region: it enqueues the backward kernels, and when it waits for the GPU the CUDA runtime's default schedule
// (cudaDeviceScheduleAuto, which the trainer does not change) spins unless the process has more contexts than the
// system has CPUs. A grouped host function's team therefore leaves one CPU of the group's share to the rank thread:
// its team is the share minus one, at least 1. On the 4-vCPU VM, three micro-steps of additions with a spinning
// rank thread took 104-144 ms on a team of 4 and 79-118 ms on a team of 3; with the rank thread asleep the team of
// 4 is the faster one (67-84 against 72-112 ms) (fork/docs/performance.md, "cpu_training 主机端步"). Without a key
// (the default) every caller counts alone and leaves nothing.
//
// ordered_block_sum() is the reduction the gradient norm uses. Each kOrderedSumBlock-element block is summed in
// index order and the block sums are added in block order, so the result is the same for every team size: it
// does not depend on pinning, on other ranks, on the threshold, or on whether the build has OpenMP. For
// n <= kOrderedSumBlock it is the plain left-to-right sum of the upstream serial loop.
//
// With SUROGATE_FORK_CPU_NORM_ILP=1 (ledger T39) each team thread sums up to kOrderedSumLanes consecutive blocks at
// once, one accumulator per block, interleaving their additions: a block's sum is still its elements added one by
// one in index order into its own double, and the block sums are still added in block order, so the result has the
// same bits as without the switch. Only the dependency chains change: one double addition per element and thread
// waits for the previous one (latency bound, about 4 cycles per element), against up to kOrderedSumLanes chains in
// flight. The number of lanes is chosen so that the team keeps at least as many lane groups as threads.
//
// Without OpenMP (upstream's build of surogate-common) every team is 1 and nothing is registered.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <vector>

#ifdef _OPENMP
#include <chrono>
#include <mutex>
#include <omp.h>
#include <pthread.h>
#include <sched.h>
#endif

// Benchmarks may override the threshold (fork/native/bench/cpu-optimizer); builds use the default.
#ifndef SUROGATE_FORK_OMP_MIN_PARALLEL_ELEMS
#define SUROGATE_FORK_OMP_MIN_PARALLEL_ELEMS 65536
#endif

namespace surogate_fork {

// Smallest loop that gets a team (fork/docs/performance.md, "CPU 优化器并行", has the measurement).
inline constexpr std::size_t kOmpMinParallelElems = SUROGATE_FORK_OMP_MIN_PARALLEL_ELEMS;
// Block of ordered_block_sum. It fixes the summation order: changing it changes the norm's last bits.
inline constexpr std::size_t kOrderedSumBlock = 16384;
// Blocks one thread sums at once under SUROGATE_FORK_CPU_NORM_ILP=1 (T39). It does not change the result.
inline constexpr std::size_t kOrderedSumLanes = 8;

// SUROGATE_FORK_CPU_NORM_ILP=1 (T39), read once per process: exactly "1" interleaves the block sums.
inline bool ordered_sum_ilp_enabled() {
    static const bool on = [] {
        const char* value = std::getenv("SUROGATE_FORK_CPU_NORM_ILP");
        return value != nullptr && std::string_view(value) == "1";
    }();
    return on;
}
// A caller that left its last region still counts as sharing its CPUs for kOmpSharerGapFactor times the longest
// interval it has been idle between two regions, and for at least kOmpSharerWindowNs.
inline constexpr std::int64_t kOmpSharerWindowNs = 1'000'000'000;
inline constexpr std::int64_t kOmpSharerGapFactor = 2;

#ifdef _OPENMP
namespace detail {

struct OmpCaller {
    cpu_set_t mask;
    const void* group = nullptr;                  // serial group of its current or last region, nullptr = none
    int active = 0;                               // regions entered and not yet left
    bool has_left = false;                        // it has left a region, so last_ns is a leave time when idle
    std::int64_t last_ns = 0;                     // when it last entered or left a region
    std::int64_t window_ns = kOmpSharerWindowNs;  // how long after leaving it still counts
};

struct OmpCallers {
    std::mutex mu;
    std::vector<OmpCaller*> live;
};

inline OmpCallers& omp_callers() {
    // Never destroyed: a thread can still leave a region while static destructors run.
    static OmpCallers* callers = new OmpCallers;
    return *callers;
}

inline std::int64_t omp_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// One per calling thread (OmpTeam keeps it thread_local); the contract test creates several in one thread to
// stand for several callers. Destroying it, at thread exit, unregisters the caller.
class OmpCallerSlot {
public:
    OmpCallerSlot() = default;
    OmpCallerSlot(const OmpCallerSlot&) = delete;
    OmpCallerSlot& operator=(const OmpCallerSlot&) = delete;

    ~OmpCallerSlot() {
        if (!mCaller) return;
        auto& callers = omp_callers();
        std::lock_guard<std::mutex> lock(callers.mu);
        callers.live.erase(std::find(callers.live.begin(), callers.live.end(), mCaller));
        delete mCaller;
    }

    // Registers a region on `mask` that starts at `now_ns`, in serial group `group` (nullptr: none), and returns
    // its team size: its share of the mask minus `reserved` CPUs (left to another member of its group that keeps
    // running), at least 1 and at most max_threads.
    int
    enter(const cpu_set_t& mask, std::int64_t now_ns, int max_threads, const void* group = nullptr, int reserved = 0) {
        auto& callers = omp_callers();
        std::lock_guard<std::mutex> lock(callers.mu);
        if (!mCaller) {
            mCaller = new OmpCaller;
            callers.live.push_back(mCaller);
        }
        if (mCaller->active == 0 && mCaller->has_left) {
            const std::int64_t idle_ns = now_ns - mCaller->last_ns;
            if (idle_ns > mCaller->window_ns / kOmpSharerGapFactor) mCaller->window_ns = kOmpSharerGapFactor * idle_ns;
        }
        mCaller->mask = mask;
        mCaller->group = group;
        ++mCaller->active;
        mCaller->last_ns = now_ns;
        const auto shares = [&](const OmpCaller* other) {
            cpu_set_t common;
            CPU_AND(&common, &other->mask, &mask);
            return CPU_COUNT(&common) > 0 && (other->active > 0 || now_ns - other->last_ns <= other->window_ns);
        };
        // The callers sharing these CPUs, this one included; a serial group counts once, at its first such member.
        int sharers = 0;
        for (std::size_t i = 0; i < callers.live.size(); ++i) {
            const OmpCaller* other = callers.live[i];
            if (!shares(other)) continue;
            bool counted = false;
            for (std::size_t j = 0; other->group && j < i && !counted; ++j)
                counted = callers.live[j]->group == other->group && shares(callers.live[j]);
            if (!counted) ++sharers;
        }
        return std::clamp(CPU_COUNT(&mask) / sharers - reserved, 1, std::max(1, max_threads));
    }

    void leave(std::int64_t now_ns) {
        auto& callers = omp_callers();
        std::lock_guard<std::mutex> lock(callers.mu);
        --mCaller->active;
        mCaller->has_left = true;
        mCaller->last_ns = now_ns;
    }

private:
    OmpCaller* mCaller = nullptr;
};

}  // namespace detail
#endif

namespace detail {

// The serial group of the calling thread's OmpTeam(n) regions (see the top of this file).
inline const void*& omp_thread_serial_group() {
    thread_local const void* group = nullptr;
    return group;
}

// Whether the calling thread runs beside its group's rank thread (set_omp_serial_group_beside).
inline bool& omp_thread_beside() {
    thread_local bool beside = false;
    return beside;
}

// The CPUs the calling thread's OmpTeam(n) regions leave to the rank thread of their group: 1 beside it, else 0.
inline int omp_thread_reserved() {
    return omp_thread_serial_group() != nullptr && omp_thread_beside() ? 1 : 0;
}

}  // namespace detail

// Puts the calling thread's later OmpTeam(n) regions in serial group `group`; nullptr takes it out of any group.
inline void set_omp_serial_group(const void* group) {
    detail::omp_thread_serial_group() = group;
    detail::omp_thread_beside() = false;
}

// The same for a thread that runs while the rank thread of `group` keeps running outside any region: a CUDA host
// function whose code builds OmpTeam(n) (T123's norm partials reach cpu_gradient_norm_squared that way). Its
// OmpTeam(n) regions then leave one CPU of the group's share, as OmpTeam(n, OmpHostFunction{group}) does.
inline void set_omp_serial_group_beside(const void* group) {
    detail::omp_thread_serial_group() = group;
    detail::omp_thread_beside() = group != nullptr;
}

// A region run by a CUDA host function that the rank thread of serial group `group` enqueued (see the top of this
// file); nullptr: a host function in no group, which counts alone and leaves nothing.
struct OmpHostFunction {
    const void* group;
};

// The team for one region over `n` elements; keep it alive until the region has finished.
class OmpTeam {
public:
    // A region of the calling thread, in the serial group set_omp_serial_group() or set_omp_serial_group_beside()
    // gave it; beside the rank thread it leaves that thread one CPU of the group's share.
    explicit OmpTeam(std::size_t n)
        : OmpTeam(n, detail::omp_thread_serial_group(), detail::omp_thread_reserved()) {
    }

    // A host function's region in serial group `caller.group`, whatever group the calling thread is in. With a
    // group it leaves one CPU of the group's share to the rank thread.
    OmpTeam(std::size_t n, OmpHostFunction caller)
        : OmpTeam(n, caller.group, caller.group ? 1 : 0) {
    }

    ~OmpTeam() {
#ifdef _OPENMP
        if (mSlot) mSlot->leave(detail::omp_now_ns());
#endif
    }

    OmpTeam(const OmpTeam&) = delete;
    OmpTeam& operator=(const OmpTeam&) = delete;

    int threads = 1;

private:
    OmpTeam(std::size_t n, const void* group, int reserved) {
#ifdef _OPENMP
        if (n < kOmpMinParallelElems) return;
        cpu_set_t mask;
        if (pthread_getaffinity_np(pthread_self(), sizeof(mask), &mask) != 0) {
            threads = omp_get_max_threads();  // a mask wider than cpu_set_t: libgomp's default team
            return;
        }
        thread_local detail::OmpCallerSlot slot;
        mSlot = &slot;
        threads = slot.enter(mask, detail::omp_now_ns(), omp_get_max_threads(), group, reserved);
#else
        (void)n;
        (void)group;
        (void)reserved;
#endif
    }

#ifdef _OPENMP
    detail::OmpCallerSlot* mSlot = nullptr;
#endif
};

namespace detail {

// partial[b] = the index-order sum of block b, for the kLanes full blocks first..first+kLanes-1, their additions
// interleaved (T39). Each lane is one block's own accumulator, so each partial[b] is that block's plain sum.
template <std::size_t kLanes, class Term>
inline void ordered_block_lanes(std::size_t first, const Term& term, double* partial) {
    double sum[kLanes] = {};
    const std::size_t base = first * kOrderedSumBlock;
    for (std::size_t i = 0; i < kOrderedSumBlock; ++i)
        for (std::size_t k = 0; k < kLanes; ++k)
            sum[k] += term(base + k * kOrderedSumBlock + i);
    for (std::size_t k = 0; k < kLanes; ++k)
        partial[first + k] = sum[k];
}

}  // namespace detail

// Sum of term(i) for i in [0, n) in a fixed order (see the top of this file), on `threads` threads; `ilp`
// interleaves the block sums (T39) without changing the result.
template <class Term>
double ordered_block_sum(std::size_t n, const Term& term, int threads, bool ilp) {
    const std::size_t blocks = (n + kOrderedSumBlock - 1) / kOrderedSumBlock;
    const auto block_sum = [&](std::size_t b) {
        const std::size_t end = std::min(n, (b + 1) * kOrderedSumBlock);
        double sum = 0.0;
        for (std::size_t i = b * kOrderedSumBlock; i < end; ++i)
            sum += term(i);
        return sum;
    };
    double total = 0.0;
    if (blocks > 1 && ilp) {
        // Lane groups of `lanes` full blocks, as many lanes as keep at least `threads` groups; the last block,
        // which may be partial, and the full blocks a group does not cover are summed one at a time.
        const std::size_t team = static_cast<std::size_t>(std::max(threads, 1));
        const std::size_t lanes = std::clamp<std::size_t>(blocks / team, 1, kOrderedSumLanes);
        const std::size_t full = n / kOrderedSumBlock;
        const std::size_t groups = full / lanes;
        std::vector<double> partial(blocks);
        const auto group_sum = [&](std::size_t grp) {
            const std::size_t first = grp * lanes;
            switch (lanes) {
                case 8: detail::ordered_block_lanes<8>(first, term, partial.data()); break;
                case 7: detail::ordered_block_lanes<7>(first, term, partial.data()); break;
                case 6: detail::ordered_block_lanes<6>(first, term, partial.data()); break;
                case 5: detail::ordered_block_lanes<5>(first, term, partial.data()); break;
                case 4: detail::ordered_block_lanes<4>(first, term, partial.data()); break;
                case 3: detail::ordered_block_lanes<3>(first, term, partial.data()); break;
                case 2: detail::ordered_block_lanes<2>(first, term, partial.data()); break;
                default: partial[first] = block_sum(first); break;
            }
        };
        static_assert(kOrderedSumLanes == 8, "group_sum dispatches lane counts 1..8");
        const std::size_t rest = groups * lanes;
        if (threads <= 1) {
            for (std::size_t grp = 0; grp < groups; ++grp)
                group_sum(grp);
            for (std::size_t b = rest; b < blocks; ++b)
                partial[b] = block_sum(b);
        } else {
#pragma omp parallel num_threads(threads)
            {
#pragma omp for schedule(static) nowait
                for (std::size_t grp = 0; grp < groups; ++grp)
                    group_sum(grp);
#pragma omp for schedule(static)
                for (std::size_t b = rest; b < blocks; ++b)
                    partial[b] = block_sum(b);
            }
        }
        for (const double sum : partial)
            total += sum;
        return total;
    }
    if (threads <= 1 || blocks <= 1) {
        for (std::size_t b = 0; b < blocks; ++b)
            total += block_sum(b);
        return total;
    }
    std::vector<double> partial(blocks);
#pragma omp parallel for schedule(static) num_threads(threads)
    for (std::size_t b = 0; b < blocks; ++b)
        partial[b] = block_sum(b);
    for (const double sum : partial)
        total += sum;
    return total;
}

template <class Term>
double ordered_block_sum(std::size_t n, const Term& term, int threads) {
    return ordered_block_sum(n, term, threads, ordered_sum_ilp_enabled());
}

template <class Term>
double ordered_block_sum(std::size_t n, const Term& term) {
    const OmpTeam team(n);
    return ordered_block_sum(n, term, team.threads);
}

}  // namespace surogate_fork
