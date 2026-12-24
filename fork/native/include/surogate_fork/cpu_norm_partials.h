// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Fork-owned (ledger T123). cpu_training: the squared norm of each block gradient is taken on the host while the last
// micro-step's backward still runs, right after that layer's host gradient became final; the optimizer step only adds
// the per-tensor sums and takes the non-block ones.
//
// Upstream (282f9901): step_cpu_streaming calls cpu_gradient_norm_squared(cpu_grads, param_names) after
// wait_all_offloads, on the rank thread, while the card waits: one pass over every host gradient (2 B/param BF16,
// 16.4 GB for Qwen3-8B, about 0.25 s at 65 GB/s). The function (cpu_adamw.cpp, T5's ordered_block_sum) visits the
// names in order, skips a name without a host gradient and a pointer it has seen (a tied lm_head, T10), sums each
// tensor into a double with a fixed block order and adds the tensor sums into `total` in that visiting order.
//
// SUROGATE_FORK_CPU_NORM_IN_BACKWARD (read once per process): unset or "0" upstream (the default: the norm pass now
// runs on the grad store's copy stream during the last backward, where it can delay the next layer's gradient copy
// when host DRAM is saturated; not measured); "1" on; anything else is refused with std::invalid_argument.
//
// With the switch on (one GPU), DslGradStore enqueues NormPartials::run_layer as a host function on the stream that
// wrote the layer's host gradient, after that write (the micro-step-0 D2H when GA = 1, T14's host addition otherwise,
// T121's accumulator copy for a resident layer), at the last micro-step only, and records the event wait_all_offloads
// waits for after it. run_layer computes each tensor's sum by calling upstream's cpu_gradient_norm_squared with that
// one tensor, so the same compiled code and the same switches (T39) compute it; it returns 0.0 + sum = sum (the sums
// are non-negative). combine() then repeats upstream's visit (same names, same skips, same order) and adds the stored
// sum of a tensor whose sum this step's host function took, or calls cpu_gradient_norm_squared for that tensor
// otherwise (non-block gradients, a step that ended without its last micro-step, a failed host function). The total
// is upstream's, bit for bit: the same doubles added in the same order. A partial counts only for the step whose
// micro-step 0 called begin_step(), so nothing from an earlier step is read. Team sizes do not change a sum (T5).
//
// fork/patches/tests/native/test_cpu_step_overlap.py builds this file into
// fork/native/tests/host/cpu_step_overlap_check.cpp with upstream's cpu_adamw.cpp on the host and compares combine()
// with cpu_gradient_norm_squared over tied and untied layouts, missing names and special values. The grad store's call site is pinned in the same Python test, not run.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "utilities/tensor.h"

namespace surogate_fork::cpu_norm_partials {

inline constexpr const char* kEnv = "SUROGATE_FORK_CPU_NORM_IN_BACKWARD";

bool parse_enabled(const char* value);
bool enabled();

// DslGradStore::fork_init_streaming builds the partials once, and only with the switch on.
inline bool should_build(bool switch_on, bool built) {
    return switch_on && !built;
}

class NormPartials {
public:
    // `serial_group`: the grad store's OmpTeam serial group (T14), joined while a host function runs.
    explicit NormPartials(const void* serial_group);

    // Registers layer `layer`'s host gradients (name, host tensor); once, when the grad store allocates them.
    void add_layer(int layer, const std::vector<std::pair<std::string, Tensor>>& host_grads);
    // Micro-step 0 of a step: no partial taken before counts.
    void begin_step();
    // The cudaHostFn_t payload for layer `layer` (stable while this object lives); nullptr for an unknown layer.
    [[nodiscard]] void* layer_payload(int layer);
    static void run_layer(void* payload);

    // Upstream's cpu_gradient_norm_squared(cpu_grads, names), bit for bit, from the partials this step took.
    [[nodiscard]] double combine(const std::unordered_map<std::string, Tensor>& cpu_grads,
                                 const std::vector<std::string>& names) const;
    // Tensors whose stored sum the last combine() used, and those it computed itself (logs and tests).
    [[nodiscard]] std::size_t last_reused() const {
        return mLastReused;
    }
    [[nodiscard]] std::size_t last_computed() const {
        return mLastComputed;
    }
    // Host buffers registered (one per distinct non-null buffer; tests).
    [[nodiscard]] std::size_t registered() const {
        return mEntries.size();
    }

private:
    struct Entry {
        std::string name;
        Tensor host;
        double sum = 0.0;
        std::atomic<std::uint64_t> generation{0};
    };
    struct Payload {
        NormPartials* self = nullptr;
        int layer = -1;
    };
    void run(int layer);

    const void* mGroup = nullptr;
    std::vector<std::unique_ptr<Entry>> mEntries;
    std::unordered_map<const void*, Entry*> mByData;
    std::vector<std::vector<Entry*>> mLayers;
    std::vector<std::unique_ptr<Payload>> mPayloads;
    std::atomic<std::uint64_t> mGeneration{1};
    mutable std::size_t mLastReused = 0;
    mutable std::size_t mLastComputed = 0;
};

}  // namespace surogate_fork::cpu_norm_partials
