// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Fork-owned (ledger T137). cpu_training with T122's pipelined CPU update: the AdamW update of an untied embedding is
// split in two, the rows the next forward reads first, the rest deferred into the next backward.
//
// Why: T122 (surogate_fork/cpu_step_pipeline.h) runs the update tensor by tensor in the next forward's order, the
// embedding first. Its whole update (Qwen3-8B: 151936 x 4096 parameters, 22 B each with a BF16 master and FP32
// moments, 13.7 GB of host DRAM traffic) stands in front of block 0, and DslGradStore::start_micro_step(0) waits for
// every job before the next backward. The next forward reads only the rows of its token ids (at most B x T of V, a
// few percent at 16k tokens). Every row still takes its step (decay of the moments, weight decay), but nothing reads
// the other rows before the embedding gradient of the next backward is copied to the host.
//
// What runs (the jobs are T122's, see cpu_step_slot.h):
//   1. start_step() makes two jobs instead of one for a master the weight manager declared (declare(), called by its
//      first row gather: DslWeightManager::gather_non_block for the primary embedding, untied, under cpu_training,
//      not sharded, not capturing). Only for the FP32 moments (not T38's 8-bit state, whose groups straddle rows),
//      a rank-2 master, and a build whose AdamW loops give each element the same bits wherever a call starts
//      (cpu_adamw_simd_supported(): the baseline ISA has no fused multiply-add; T5's team split already relies on it).
//      The rows job is on demand (not in the default order); the rest job is deferred, comes last in the default
//      order and waits there until the rows job ran (UpdatePipeline holds a deferred job back while an on-demand job
//      of its master is pending), unless a reader waits for it.
//   2. The forward's gather posts its host token ids (ForwardIds, set by CompiledExecutor::gather_forward_non_block_
//      weights from the request's token_ids copy) with post_ids(). While the rows job has not started, the ids join
//      the row set S and the post is accepted; afterwards it is accepted only if every id is already in S. On
//      acceptance the gather waits for the rows job only (wait_master_but_deferred), which updates every row of S in
//      ascending order, then copies those rows (gather_rows, cpu_embed_split.cu: a kernel reads the mapped pinned
//      master rows named by the device token ids into the work buffer, converting as convert_dtype does). A refused
//      post, a forward without host ids, or any other reader (get_master, a checkpoint, a tied head) waits for both
//      jobs, as T122 does.
//   3. The rest job updates every row not in S. It runs once the worker has done every other job and the rows job,
//      so during the rest of the forward or the next backward: drain_for_micro_step(0) (start_micro_step) leaves it
//      running; offload_non_block_grads and wait_all_offloads, which write the host gradients it reads, wait for it,
//      and so does every other wait of T122. If it starts before the rows job ran, it runs the rows part first (S is
//      then whatever was posted, possibly nothing).
//
// Why the result is bit-identical to the serial step: every row of the master is updated exactly once per step, by
// the call upstream's loop makes for the slot, over a sub-range of the same arrays with the same arguments; each
// element is computed from its own master, gradient and moments, and where a call starts does not change its bits
// under the condition of step 1. The rows the forward copies are updated before the copy is enqueued (the wait
// returns after the worker's writes, mutex release and acquire); the rest job writes only rows outside S, and the
// kernel reads only rows of S, because the device ids are the bytes of the host ids that built S (the forward's
// token_ids copy, enqueued before the gather on the same stream). Duplicates and ids outside [0, V) are ignored on
// both sides (the lookup kernel would read outside the table for the latter, as upstream). The device work copy
// holds stale bytes in rows outside S; under cpu_training the buffer is shared with the lm_head, which overwrites it
// anyway, and no later reader uses the embedding's work copy without gathering it again (T92's reuse record is
// dropped: StagingContents::forget_work).
//
// SUROGATE_FORK_CPU_EMBED_SPLIT (read once per process): unset, empty or "0" off (T122 unchanged); "1" on, which does
// nothing without SUROGATE_FORK_CPU_STEP_PIPELINE=1 and a declared master; anything else throws
// std::invalid_argument naming the variable (checked when DslGradStore sets up its streaming buffers). One line on
// stderr when the first split is made; when the switch is on and does nothing, one line saying why: T122 off (at that
// set-up), the build's loops do not qualify, T38's 8-bit state, or no untied embedding was gathered row by row before
// the first step (a tied LM head, resident_nonblock, a sharded master or a captured forward).
//
// This header and cpu_embed_split.cpp are plain C++ (no CUDA); fork/patches/tests/native/test_cpu_step_overlap.py
// builds them into fork/native/tests/host/cpu_step_overlap_check.cpp. gather_rows and its kernel are in
// cpu_embed_split.cu (fork/native/tests/test-fork-embed-split.cu on a card).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "surogate_fork/cpu_step_pipeline.h"

struct CUevent_st;
struct CUstream_st;
struct Tensor;

namespace surogate_fork::cpu_embed_split {

inline constexpr const char* kEnv = "SUROGATE_FORK_CPU_EMBED_SPLIT";

// "0", empty or nullptr: false; "1": true; anything else throws std::invalid_argument naming kEnv.
bool parse_enabled(const char* value);
// The switch, read once per process.
bool enabled();
// Whether this build's AdamW loops give an element the same bits wherever a call starts (see step 1 above).
bool loops_qualify();

// The weight manager names the master it gathers row by row; start_step splits only declared masters. Its destructor
// takes the name back (undeclare), so a master of a later trainer in this process that is allocated at the same
// address (T93's and T100's probe trainers) is not split.
void declare(const void* master);
void undeclare(const void* master);
[[nodiscard]] bool declared(const void* master);
[[nodiscard]] bool any_declared();

// The stderr line (with its "[surogate fork T137] " prefix, without the newline) for a switch that is on and does
// nothing, or "" when there is nothing to say. setup_note reads enabled() and is given T122's switch; DslGradStore's
// streaming set-up calls announce_setup, so a wrong value fails there, before the first step, whether or not T122 is
// on. no_split_note is for the first step of a pipeline that split nothing, from what start_step knew (a build whose
// loops do not qualify has its own line, from start_step, so the note is "" then).
std::string setup_note(bool pipeline_on);
std::string no_split_note(bool eight_bit, bool loops, bool any_declared);
// Prints a non-empty line on stderr once per process and text.
void say_once(const std::string& line);
// say_once(setup_note(pipeline_on)).
void announce_setup(bool pipeline_on);

// One update call over the elements [first, first + count) of the slot (upstream's function for its dtypes).
using RangeStep = std::function<void(std::size_t first, std::size_t count)>;

class Split {
public:
    // rows x width elements; step updates a range of them.
    Split(const void* master, std::size_t rows, std::size_t width, RangeStep step);

    // Rank thread: the token ids of a forward that reads this master. True when every row they name in [0, rows)
    // is updated by run_rows() (which the caller then waits for), false when the caller has to wait for both jobs.
    bool post(const std::int32_t* ids, std::size_t n);
    // The two jobs (worker thread). run_rest() runs run_rows() first if it has not run.
    void run_rows();
    void run_rest();

    [[nodiscard]] const void* master() const {
        return mMaster;
    }
    struct Stats {
        std::size_t rows_first = 0;  // rows the rows job updated
        std::size_t rows_rest = 0;   // rows the rest job updated
        std::size_t posts_accepted = 0;
        std::size_t posts_refused = 0;
    };
    [[nodiscard]] Stats stats() const;

private:
    // Updates the given row ranges (ascending, disjoint) with one OpenMP team over pieces short enough that each
    // call runs on one thread.
    void update_ranges(const std::vector<std::pair<std::size_t, std::size_t>>& ranges);

    const void* mMaster;
    std::size_t mRows;
    std::size_t mWidth;
    RangeStep mStep;
    mutable std::mutex mMu;
    std::vector<unsigned char> mInS;  // per row: in S
    bool mFixed = false;              // the rows job started: S no longer grows
    bool mRowsDone = false;
    Stats mStats;
};

// The jobs of a split slot for UpdatePipeline: the rows job (on demand) and the rest job (deferred, after every
// other job), in that order. Registers the split for post_ids() until its rest job finished.
std::vector<cpu_step_pipeline::Job> make_jobs(const std::shared_ptr<Split>& split, int rank);
// post() on the split registered for `master`; false when there is none.
bool post_ids(const void* master, const std::int32_t* ids, std::size_t n);
// The split registered for `master`, if any (tests and logs).
std::shared_ptr<Split> registered(const void* master);

// The token ids of the forward being enqueued on this thread: host and device copies of the same int32 array.
struct ForwardIdsView {
    const std::int32_t* host = nullptr;
    const std::int32_t* device = nullptr;
    std::size_t n = 0;
};
const ForwardIdsView* current_forward_ids();
void set_forward_ids(const ForwardIdsView* ids);

// Scope set by CompiledExecutor::gather_forward_non_block_weights around its gathers: the request's token_ids copy,
// when it goes from host to device and both sides are int32 of the same size; otherwise nothing is set.
class ForwardIds {
public:
    template <class Copies>
    explicit ForwardIds(const Copies& copies) {
        if (!enabled()) return;
        for (const auto& c : copies) {
            if (c.name != "token_ids" || !c.source.Data || !c.destination.Data) continue;
            if (c.source.Device != -1 || c.destination.Device < 0) continue;
            if (c.source.DType != decltype(c.source.DType)::INT32 || c.destination.DType != c.source.DType) continue;
            if (c.source.nelem() != c.destination.nelem() || c.source.nelem() <= 0) continue;
            mView = {static_cast<const std::int32_t*>(static_cast<const void*>(c.source.Data)),
                     static_cast<const std::int32_t*>(static_cast<const void*>(c.destination.Data)),
                     static_cast<std::size_t>(c.source.nelem())};
            mPrevious = current_forward_ids();
            set_forward_ids(&mView);
            mSet = true;
            return;
        }
    }
    ~ForwardIds() {
        if (mSet) set_forward_ids(mPrevious);
    }
    ForwardIds(const ForwardIds&) = delete;
    ForwardIds& operator=(const ForwardIds&) = delete;

private:
    ForwardIdsView mView;
    const ForwardIdsView* mPrevious = nullptr;
    bool mSet = false;
};

// cpu_embed_split.cu. Called by DslWeightManager::gather_non_block for the primary untied embedding under
// cpu_training (not capturing, not sharded). Declares the master; then, if a job writing it is pending, this thread
// has forward ids, the master is mapped pinned memory and post_ids() accepts the ids: waits for the rows job,
// orders `stream` after `done` (as upstream before a conversion), enqueues the row copy and records `done`, and
// returns true. Otherwise returns false and the caller takes upstream's path (which waits for both jobs).
bool gather_rows(const Tensor& master, Tensor& work, CUevent_st* done, CUstream_st* stream);

}  // namespace surogate_fork::cpu_embed_split
