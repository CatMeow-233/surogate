// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Fork ledger T123: per-tensor gradient norms taken during the last backward (surogate_fork/cpu_norm_partials.h).
#include "surogate_fork/cpu_norm_partials.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

#include "runtime/optimizers/cpu_adamw.h"
#include "surogate_fork/omp_team.h"

namespace surogate_fork::cpu_norm_partials {

bool parse_enabled(const char* value) {
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0) return false;
    if (std::strcmp(value, "1") == 0) return true;
    throw std::invalid_argument(std::string(kEnv) + "=" + value + ": expected 0 or 1");
}

bool enabled() {
    static const bool on = parse_enabled(std::getenv(kEnv));
    return on;
}

namespace {

// Upstream's sum for one tensor: cpu_gradient_norm_squared over a one-name map returns 0.0 + that tensor's sum.
double tensor_sum(const std::string& name, const Tensor& host) {
    const std::unordered_map<std::string, Tensor> one{{name, host}};
    const std::vector<std::string> names{name};
    return optimizers::cpu_gradient_norm_squared(one, names);
}

}  // namespace

NormPartials::NormPartials(const void* serial_group)
    : mGroup(serial_group) {
}

void NormPartials::add_layer(int layer, const std::vector<std::pair<std::string, Tensor>>& host_grads) {
    if (layer < 0) return;
    if (static_cast<std::size_t>(layer) >= mLayers.size()) {
        mLayers.resize(static_cast<std::size_t>(layer) + 1);
        while (mPayloads.size() < mLayers.size()) {
            auto p = std::make_unique<Payload>();
            p->self = this;
            p->layer = static_cast<int>(mPayloads.size());
            mPayloads.push_back(std::move(p));
        }
    }
    for (const auto& [name, host] : host_grads) {
        if (!host.Data || mByData.count(host.Data) != 0) continue;
        auto e = std::make_unique<Entry>();
        e->name = name;
        e->host = host;
        mByData.emplace(host.Data, e.get());
        mLayers[static_cast<std::size_t>(layer)].push_back(e.get());
        mEntries.push_back(std::move(e));
    }
}

void NormPartials::begin_step() {
    mGeneration.fetch_add(1, std::memory_order_acq_rel);
}

void* NormPartials::layer_payload(int layer) {
    if (layer < 0 || static_cast<std::size_t>(layer) >= mPayloads.size()) return nullptr;
    return mPayloads[static_cast<std::size_t>(layer)].get();
}

void NormPartials::run_layer(void* payload) {
    auto* p = static_cast<Payload*>(payload);
    p->self->run(p->layer);
}

void NormPartials::run(int layer) {
    // A CUDA host function must not throw: a tensor whose sum fails here is computed again by combine().
    // It runs during the backward, while the rank thread enqueues kernels or spins (omp_team.h, T14): its teams leave
    // that thread one CPU, as T14's host additions do. Team sizes do not change a bit of ordered_block_sum.
    const void* previous = detail::omp_thread_serial_group();
    const bool previous_beside = detail::omp_thread_beside();
    set_omp_serial_group_beside(mGroup);
    const std::uint64_t gen = mGeneration.load(std::memory_order_acquire);
    for (Entry* e : mLayers[static_cast<std::size_t>(layer)]) {
        try {
            e->sum = tensor_sum(e->name, e->host);
            e->generation.store(gen, std::memory_order_release);
        } catch (...) {
            e->generation.store(0, std::memory_order_release);
        }
    }
    detail::omp_thread_serial_group() = previous;
    detail::omp_thread_beside() = previous_beside;
}

double NormPartials::combine(const std::unordered_map<std::string, Tensor>& cpu_grads,
                             const std::vector<std::string>& names) const {
    // The visit of cpu_gradient_norm_squared: names in order, no host gradient or no data skipped, a pointer seen
    // before skipped, the tensor sums added into `total` in that order.
    const std::uint64_t gen = mGeneration.load(std::memory_order_acquire);
    double total = 0.0;
    std::unordered_set<const void*> seen;
    mLastReused = 0;
    mLastComputed = 0;
    for (const auto& name : names) {
        auto it = cpu_grads.find(name);
        if (it == cpu_grads.end() || !it->second.Data) continue;
        if (seen.count(it->second.Data)) continue;
        seen.insert(it->second.Data);
        auto e = mByData.find(it->second.Data);
        const bool fresh = e != mByData.end() && e->second->generation.load(std::memory_order_acquire) == gen &&
                           e->second->host.nelem() == it->second.nelem() && e->second->host.DType == it->second.DType;
        if (fresh) {
            total += e->second->sum;
            ++mLastReused;
        } else {
            total += tensor_sum(name, it->second);
            ++mLastComputed;
        }
    }
    return total;
}

}  // namespace surogate_fork::cpu_norm_partials
