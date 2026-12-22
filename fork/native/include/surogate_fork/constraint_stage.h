// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Device side of the fork's grammar-mask staging (ledger T43): the pinned arena and the batched upload. See
// surogate_fork/constraint_fill.h for what the switch SUROGATE_SERVE_CONSTRAINT_THREADS does.
//
// The engine (ProgramImplCore in csrc/src/serve/family/impl/runtime/program_impl.h) owns one ConstraintMaskStage when
// the switch is at least 1. Before each per-row staging loop of a decode round it calls stage(), which
//
//   1. waits for the previous stage's upload to have left the arena (an event; it normally completed long ago,
//      because a constrained round ends with a synchronous consume),
//   2. runs accept and fill of every constrained row on the fill pool, each into its lane's arena row,
//   3. enqueues one cudaMemcpyAsync per run of consecutive lanes on the engine stream, then records the event,
//   4. remembers, per lane, which grammar state and ledger length the uploaded mask belongs to.
//
// update_constraint then calls consume() for its row: when the lane holds a mask staged for exactly this grammar state
// and ledger length, the row takes the device pointer upstream would have computed and skips its own accept, fill and
// pageable copy. Any other call (a request just installed, a lane staging did not reach) misses and runs upstream's
// code unchanged; a miss also forgets the lane's entry, and every stage() forgets all entries first, so an entry never
// outlives the loop it was staged for.

#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "surogate_fork/constraint_fill.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace surogate_fork::constraint {

class ConstraintMaskStage {
public:
    /// lanes x words is the device bitmask tensor's shape ([words, lanes], words contiguous).
    ConstraintMaskStage(std::uint32_t threads, std::uint32_t lanes, std::size_t words)
        : pool_(threads),
          lanes_(lanes),
          words_(words),
          arena_(static_cast<std::size_t>(lanes) * words * sizeof(std::int32_t)),
          staged_(lanes) {
        CUDA_CHECK(cudaEventCreateWithFlags(&uploaded_, cudaEventDisableTiming));
    }
    ~ConstraintMaskStage() {
        cudaEventDestroy(uploaded_);
    }
    ConstraintMaskStage(const ConstraintMaskStage&) = delete;
    ConstraintMaskStage& operator=(const ConstraintMaskStage&) = delete;

    /// For rows [0, rows): lane_of(row) returns the row's lane, or -1 for a row without a constraint; key_of(row)
    /// identifies its grammar state and ledger_of(row) its ledger length after this round's accepts; fill(row, mask)
    /// advances the row's matcher and writes its bitmask into mask (words values). device_masks is the device
    /// bitmask tensor. Exceptions from fill propagate after every row ran (the lowest row's); nothing is uploaded
    /// and nothing is staged then.
    template <class LaneOf, class KeyOf, class LedgerOf, class Fill>
    void stage(std::size_t rows,
               LaneOf&& lane_of,
               KeyOf&& key_of,
               LedgerOf&& ledger_of,
               Fill&& fill,
               std::int32_t* device_masks,
               cudaStream_t stream) {
        for (Entry& entry : staged_) {
            entry = {};
        }
        rows_.clear();
        lanes_of_rows_.clear();
        for (std::size_t row = 0; row < rows; ++row) {
            const std::int64_t lane = lane_of(row);
            if (lane < 0) {
                continue;
            }
            if (lane >= lanes_) {
                throw std::out_of_range("constraint lane outside the bitmask tensor");
            }
            rows_.push_back(row);
            lanes_of_rows_.push_back(static_cast<std::uint32_t>(lane));
        }
        if (rows_.empty()) {
            return;
        }
        if (pending_) {
            CUDA_CHECK(cudaEventSynchronize(uploaded_));
            pending_ = false;
        }
        auto* arena = static_cast<std::int32_t*>(arena_.data());
        pool_.for_each(rows_.size(), [&](std::size_t i) {
            fill(rows_[i],
                 std::span<std::int32_t>(arena + static_cast<std::size_t>(lanes_of_rows_[i]) * words_, words_));
        });
        for (const LaneRun& run : lane_runs(lanes_of_rows_)) {
            const std::size_t offset = static_cast<std::size_t>(run.first) * words_;
            CUDA_CHECK(cudaMemcpyAsync(device_masks + offset,
                                       arena + offset,
                                       static_cast<std::size_t>(run.count) * words_ * sizeof(std::int32_t),
                                       cudaMemcpyHostToDevice,
                                       stream));
            ++copies_;
        }
        CUDA_CHECK(cudaEventRecord(uploaded_, stream));
        pending_ = true;
        for (std::size_t i = 0; i < rows_.size(); ++i) {
            staged_[lanes_of_rows_[i]] = {key_of(rows_[i]), ledger_of(rows_[i]), true};
        }
        device_ = device_masks;
    }

    /// The device bitmask row of lane when stage() uploaded it for this grammar state and ledger length, else null.
    /// Either way the lane's entry is forgotten.
    [[nodiscard]] const std::int32_t* consume(std::uint32_t lane, const void* key, std::size_t ledger) {
        if (lane >= lanes_) {
            return nullptr;
        }
        const Entry entry = staged_[lane];
        staged_[lane] = {};
        if (!entry.valid || entry.key != key || entry.ledger != ledger) {
            return nullptr;
        }
        return device_ + static_cast<std::size_t>(lane) * words_;
    }

    /// Host-to-device copies enqueued so far (for tests and benchmarks).
    [[nodiscard]] std::uint64_t copies() const noexcept {
        return copies_;
    }

private:
    struct Entry {
        const void* key = nullptr;
        std::size_t ledger = 0;
        bool valid = false;
    };
    RowFillPool pool_;
    std::uint32_t lanes_;
    std::size_t words_;
    sinfer::PinnedHostBuffer arena_;
    std::vector<Entry> staged_;
    std::vector<std::size_t> rows_;
    std::vector<std::uint32_t> lanes_of_rows_;
    std::int32_t* device_ = nullptr;
    cudaEvent_t uploaded_ = nullptr;
    bool pending_ = false;
    std::uint64_t copies_ = 0;
};

}  // namespace surogate_fork::constraint
