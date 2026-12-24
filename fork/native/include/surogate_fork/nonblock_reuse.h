// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Fork-owned (ledger T92). cpu_training: the non-block weights are not gathered again while the device buffer
// already holds them, and the non-block gradients are copied to the host once per optimizer step.
//
// Upstream (282f9901), full-parameter cpu_training (no LoRA, so DslWeightManagerConfig::resident_nonblock is off):
//   - embedding and lm_head share one device staging buffer (DslWeightManager::allocate_weights,
//     "embedding_lm_head_work_shared"), and DslWeightManager::gather_non_block refuses its version skip for every
//     cpu_training gather ("it may have been overwritten by lm_head"). A micro-step gathers the embedding and the
//     final norm before the forward, lm_head in the forward's fused loss, then the final norm and lm_head again
//     before the backward (causal_lm_execution_profile.cpp add_backward_weight_groups; with lmhead_chunks > 1 the
//     backward's fused loss gathers it instead). The second lm_head gather converts the same pinned master into the
//     same buffer that already holds it: V x C x 2 bytes over PCIe (1.24 GB for a 151,936 x 4,096 head) plus, with
//     an FP32 master, the conversion. With a tied head (ledger T10) lm_head's master is the embedding's, so both
//     lm_head gathers repeat the embedding's.
//   - DslGradStore::offload_non_block_grads copies every non-block gradient (embedding, lm_head, final norm) to
//     the host at the end of every micro-step's backward, on the main stream. The device copies accumulate over the
//     micro-steps and only the last copy reaches the optimizer, so the copies of micro-steps 0..GA-2 are
//     overwritten before anything reads them. A tied head's two names share one device and one host buffer
//     (T10), so the same bytes go down twice in each call.
//
// SUROGATE_FORK_CPU_NONBLOCK_REUSE (read once per process):
//   unset, "" or "1"  both parts below (the default: bit-identical by construction, and each part only removes copies)
//   "0"           upstream: every gather converts again, every micro-step copies every non-block gradient
//   "gather"      only the gather part;  "grads"  only the gradient part
//   anything else is refused with std::invalid_argument naming the variable: at start-up by
//   surogate/_fork/switch_values.py, and natively when the streaming buffers are allocated
//   (DslGradStore::fork_init_streaming), before the first step.
//
// Gather part: StagingContents records, for each device work buffer a non-block gather wrote, which master it was
// converted from (pointer, dtype, element count) and at which DslWeightManager version. gather_non_block skips the
// conversion when the buffer still holds that master at the current version, and makes the stream wait on the
// event of the gather that wrote it. A version bump (invalidate(), every optimizer step), a write the manager can
// see (get_master or synchronize_master of that master, iterate_tensors, mark_contents_valid, reset_gathers, an
// arena rebind or release) forgets the record, so the next gather converts again. Capturing streams, sharded masters
// and resident_nonblock (LoRA) keep upstream's path.
//
// Gradient part (one GPU only): offload_non_block_grads enqueues nothing on micro-steps before the last; it still
// calls HostGradOverwrites::before_copy for each buffer, so T13 counts the buffer as written and zero_rest() does not
// memset it (the last micro-step's copy covers it in full). The last micro-step copies as upstream, skipping a copy
// whose (destination, source, bytes) this call already enqueued. If the optimizer reads the host gradients without a
// last micro-step having run (wait_all_offloads finds the copy pending), it is enqueued there, before the
// synchronize. The host gradients the optimizer reads are the same bytes either way: the device copy after the last
// backward.
//
// This header is plain host C++ (no CUDA); fork/patches/tests/native/test_cpu_nonblock_reuse.py compiles it and
// replays the gather sequences of a micro-step against a model of the staging buffer.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "surogate_fork/switch_value.h"

namespace surogate_fork::nonblock_reuse {

inline constexpr const char* kEnv = "SUROGATE_FORK_CPU_NONBLOCK_REUSE";

struct Mode {
    bool gather = true;  // skip a gather whose buffer already holds the master at this version
    bool grads = true;   // copy the non-block gradients to the host on the last micro-step only
};

/// Parses SUROGATE_FORK_CPU_NONBLOCK_REUSE (see the top of this file).
inline Mode parse_mode(const char* value) {
    if (value == nullptr || value[0] == '\0') return {};
    const std::string_view v(value);
    if (v == "1") return {};
    if (v == "0") return {false, false};
    if (v == "gather") return {true, false};
    if (v == "grads") return {false, true};
    switch_value::refuse(kEnv, value, "1, 0, gather or grads (unset or empty is 1)");
}

inline const Mode& mode() {
    static const Mode m = parse_mode(std::getenv(kEnv));
    return m;
}

/// What each device work buffer holds after a non-block gather. Keyed by the buffer's address: the shared
/// embedding/lm_head buffer is one key whichever entry wrote it. `event` is opaque here (a cudaEvent_t in the
/// manager). At most a handful of buffers, so a vector.
class StagingContents {
public:
    struct Record {
        const void* work = nullptr;
        const void* master = nullptr;
        int master_dtype = -1;
        std::size_t elements = 0;
        int version = 0;
        void* event = nullptr;
    };

    /// The record of the gather that left `work` holding `master` (same dtype and element count) at `version`, or
    /// nullptr: then the gather must convert.
    [[nodiscard]] const Record* holding(const void* work, const void* master, int master_dtype, std::size_t elements,
                                        int version) const {
        if (!work || !master) return nullptr;
        for (const Record& r : mRecords) {
            if (r.work != work) continue;
            if (r.master == master && r.master_dtype == master_dtype && r.elements == elements && r.version == version)
                return &r;
            return nullptr;
        }
        return nullptr;
    }

    /// A gather converted `master` into `work` at `version`; its completion is `event`.
    void record(const void* work, const void* master, int master_dtype, std::size_t elements, int version,
                void* event) {
        if (!work) return;
        for (Record& r : mRecords) {
            if (r.work == work) {
                r = Record{work, master, master_dtype, elements, version, event};
                return;
            }
        }
        mRecords.push_back(Record{work, master, master_dtype, elements, version, event});
    }

    /// `work` was written by something other than a recorded gather.
    void forget_work(const void* work) {
        for (std::size_t i = 0; i < mRecords.size(); ++i) {
            if (mRecords[i].work == work) {
                mRecords.erase(mRecords.begin() + static_cast<std::ptrdiff_t>(i));
                return;
            }
        }
    }

    /// `master` may have been written: every buffer converted from it must convert again.
    void forget_master(const void* master) {
        for (std::size_t i = mRecords.size(); i-- > 0;) {
            if (mRecords[i].master == master) mRecords.erase(mRecords.begin() + static_cast<std::ptrdiff_t>(i));
        }
    }

    void forget_all() {
        mRecords.clear();
    }

    [[nodiscard]] std::size_t size() const {
        return mRecords.size();
    }

private:
    std::vector<Record> mRecords;
};

/// Whether the gradient part defers this call's copies: one GPU, a micro-step that is not the step's last.
inline bool defer_grad_copies(const Mode& m, int num_shards, bool last_micro_step) {
    return m.grads && num_shards == 1 && !last_micro_step;
}

/// Copies already enqueued by one offload_non_block_grads call; a repeat (a tied head's second name) is skipped.
class CopyDedupe {
public:
    /// True the first time (dst, src, bytes) is seen.
    bool first(const void* dst, const void* src, std::size_t bytes) {
        for (const auto& c : mSeen) {
            if (c.dst == dst && c.src == src && c.bytes == bytes) return false;
        }
        mSeen.push_back(Copy{dst, src, bytes});
        return true;
    }

private:
    struct Copy {
        const void* dst;
        const void* src;
        std::size_t bytes;
    };
    std::vector<Copy> mSeen;
};

}  // namespace surogate_fork::nonblock_reuse
