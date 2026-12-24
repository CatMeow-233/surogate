// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// The DslGradStore members of fork ledgers T121 (resident block gradients, surogate_fork/cpu_grad_resident.h) and T123
// (norms taken during the last backward, surogate_fork/cpu_norm_partials.h). Upstream's dsl_grad_store.cpp calls them
// from start_micro_step, allocate_streaming_buffers, offload_layer_grads and wait_all_offloads.
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "runtime/dsl/dsl_grad_store.h"
#include "surogate_fork/cpu_embed_split.h"
#include "surogate_fork/cpu_grad_resident.h"
#include "surogate_fork/cpu_norm_partials.h"
#include "surogate_fork/cpu_resident_state.h"
#include "surogate_fork/cpu_step_pipeline.h"
#include "surogate_fork/host_grad_overwrites.h"
#include "surogate_fork/keep_attention.h"
#include "surogate_fork/keep_gemm.h"
#include "surogate_fork/nonblock_reuse.h"
#include "surogate_fork/omp_team.h"
#include "utilities/utils.h"

namespace dsl {

namespace {

namespace rg = surogate_fork::cpu_grad_resident;

// A resident layer's entries (rg::layer_entries over this store's maps).
std::vector<rg::Entry> resident_entries(const std::vector<std::string>& names,
                                        const std::unordered_map<std::string, Tensor>& grads,
                                        const std::unordered_map<std::string, Tensor>& accs,
                                        const std::unordered_map<std::string, Tensor>& cpu) {
    return rg::layer_entries(names, grads, accs, cpu, [](const Tensor& g) { return g.DType == ETensorDType::BF16; });
}

// The requests of rg::offload_layer, forwarded to CUDA unchanged (destination first, as cudaMemcpyAsync).
struct CudaOps {
    cudaStream_t stream;
    std::function<void(void*, std::size_t)> cover;
    std::function<void()> on_slot_read, on_host_written, on_slot_pending;
    void device_copy(void* dst, const void* src, std::size_t bytes) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream));
    }
    void cover_host(void* host, std::size_t bytes) {
        cover(host, bytes);
    }
    void add(void* acc, const void* slot, std::size_t nelem, bool bf16) {
        rg::accumulate(acc, slot, nelem, bf16, stream);
    }
    void slot_read() {
        on_slot_read();
    }
    void to_host(void* host, const void* acc, std::size_t bytes) {
        CUDA_CHECK(cudaMemcpyAsync(host, acc, bytes, cudaMemcpyDeviceToHost, stream));
    }
    void host_written() {
        on_host_written();
    }
    void slot_pending() {
        on_slot_pending();
    }
};

}  // namespace

void DslGradStore::fork_init_streaming() {
    // T137: a wrong value fails here, before the first step; on without T122 it says so once.
    surogate_fork::cpu_embed_split::announce_setup(surogate_fork::cpu_step_pipeline::enabled());
    (void)surogate_fork::nonblock_reuse::mode();  // T92: a wrong value fails here too, on any number of GPUs
    // T138: both values are read (a wrong one fails) here; on without T122 or on several GPUs it says so once.
    surogate_fork::cpu_resident_state::announce_setup(surogate_fork::cpu_step_pipeline::enabled(), mConfig.num_shards);
    // Both need one GPU: the per-layer NCCL reduce (reduce_layer_grads) and ZeRO keep upstream's path.
    if (mConfig.num_shards != 1) return;
    if (surogate_fork::cpu_norm_partials::should_build(surogate_fork::cpu_norm_partials::enabled(),
                                                       mForkNormPartials != nullptr)) {
        mForkNormPartials = std::make_shared<surogate_fork::cpu_norm_partials::NormPartials>(this);
        for (std::size_t layer = 0; layer < mLayerGradNames.size(); ++layer) {
            std::vector<std::pair<std::string, Tensor>> host;
            for (const auto& name : mLayerGradNames[layer]) {
                auto it = mCpuGrads.find(name);
                if (it != mCpuGrads.end() && it->second.Data) host.emplace_back(name, it->second);
            }
            mForkNormPartials->add_layer(static_cast<int>(layer), host);
        }
        std::fprintf(stderr,
                     "[surogate fork T123] block gradient norms taken during the last backward (%zu layers, "
                     "SUROGATE_FORK_CPU_NORM_IN_BACKWARD=1)\n",
                     mLayerGradNames.size());
    }
    (void)surogate_fork::cpu_grad_resident::mode();  // an invalid value fails here, before the first step
}

void DslGradStore::fork_begin_step(int total_steps) {
    if (mForkNormPartials) mForkNormPartials->begin_step();
    // The rank thread's OpenMP regions join the group of its host functions and of T122's worker (omp_team.h): the
    // three never run regions at the same time.
    if (mForkNormPartials || surogate_fork::cpu_step_pipeline::enabled()) surogate_fork::set_omp_serial_group(this);
    rg::begin_step(mForkResidentState, total_steps, !mForkResident.empty());  // T121
}

void DslGradStore::fork_plan_resident(int total_steps) {
    const auto& mode = surogate_fork::cpu_grad_resident::mode();
    if (!rg::should_plan(mForkResidentState, mode.enabled, mConfig.num_shards, total_steps)) return;
    mForkResidentState.planned = true;
    const std::size_t layers = mLayerGradNames.size();
    std::vector<std::size_t> bytes;
    std::vector<bool> eligible;
    rg::layer_plan_inputs(
        mLayerGradNames,
        mGrads,
        [](const Tensor& g) { return g.DType == ETensorDType::BF16 || g.DType == ETensorDType::FP32; },
        bytes,
        eligible);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    const std::size_t margin = surogate_fork::cpu_grad_resident::margin_bytes();
    const auto chosen =
        surogate_fork::cpu_grad_resident::plan_layers(bytes, eligible, free_bytes, margin, mode.max_layers);
    mForkResident.assign(layers, {});
    std::size_t taken = 0;
    int resident = 0;
    for (int l : chosen) {
        std::unordered_map<std::string, Tensor> accs;
        try {
            for (const auto& name : mLayerGradNames[static_cast<std::size_t>(l)]) {
                auto it = mGrads.find(name);
                if (it == mGrads.end()) continue;
                const Tensor& g = it->second;
                std::vector<long> shape(g.Sizes.begin(), g.Sizes.begin() + g.Rank);
                accs.emplace(name,
                             mAllocator->allocate(g.DType,
                                                  ("fork_resident_d_" + name).c_str(),
                                                  EAllocationType::ON_DEVICE,
                                                  shape));
            }
        } catch (const std::exception& e) {
            for (auto& [name, t] : accs)
                mAllocator->free(t);
            std::fprintf(stderr, "[surogate fork T121] layer %d stays streamed: %s\n", l, e.what());
            break;
        }
        taken += bytes[static_cast<std::size_t>(l)];
        mForkResident[static_cast<std::size_t>(l)] = std::move(accs);
        ++resident;
    }
    if (resident == 0) mForkResident.clear();
    std::fprintf(stderr,
                 "[surogate fork T121] resident block gradients: %d of %zu layers, %.1f MiB on the card (free %.1f "
                 "MiB, margin %.1f MiB); they accumulate from the next optimizer step\n",
                 resident,
                 layers,
                 taken / 1048576.0,
                 free_bytes / 1048576.0,
                 margin / 1048576.0);
    // T117 allocates its slots at micro-step 0, down to its own margin, before this plan reads the free memory.
    if (const std::size_t kept = surogate_fork::keep_attention::kept_bytes_total().load(); kept > 0) {
        std::fprintf(stderr,
                     "[surogate fork T121] %.1f MiB of the card are SUROGATE_FORK_KEEP_ATTENTION's slots (T117, "
                     "allocated at the first forward); raise SUROGATE_FORK_KEEP_ATTENTION_MARGIN_MIB to leave room "
                     "for resident gradients\n",
                     kept / 1048576.0);
    }
    // T130 allocates its slots before the first training forward, down to its own margin, as well.
    if (const std::size_t kept = surogate_fork::keep_gemm::kept_bytes_total().load(); kept > 0) {
        std::fprintf(stderr,
                     "[surogate fork T121] %.1f MiB of the card are SUROGATE_FORK_KEEP_GEMM's slots (T130, "
                     "allocated before the first forward); raise SUROGATE_FORK_KEEP_GEMM_MARGIN_MIB to leave room "
                     "for resident gradients\n",
                     kept / 1048576.0);
    }
}

bool DslGradStore::fork_offload_resident(int layer_idx, GradBufferSlot& slot, cudaStream_t copy_stream) {
    if (!mForkResidentState.active || layer_idx < 0 || static_cast<std::size_t>(layer_idx) >= mForkResident.size()) {
        return false;
    }
    const auto& accs = mForkResident[static_cast<std::size_t>(layer_idx)];
    if (accs.empty()) return false;
    // The slot holds this micro-step's gradient (written with accumulate = false); rg::offload_layer folds it in.
    const auto entries =
        resident_entries(mLayerGradNames[static_cast<std::size_t>(layer_idx)], mGrads, accs, mCpuGrads);
    CudaOps ops{copy_stream,
                [&](void* host, std::size_t bytes) { mHostOverwrites->before_copy(host, bytes); },
                [&] { CUDA_CHECK(cudaEventRecord(slot.d2h_done, copy_stream)); },
                [&] {
                    CUDA_CHECK(cudaEventRecord(slot.accum_done, copy_stream));
                    mPendingD2HEvents.push_back(slot.accum_done);
                    fork_after_final_host_write(layer_idx, slot, copy_stream);
                },
                [&] {
                    mPendingD2HEvents.push_back(slot.d2h_done);
                }};
    rg::offload_layer(mForkResidentState, mMicroStep, mIsLastMicroStep, entries, ops);
    return true;
}

void DslGradStore::fork_after_final_host_write(int layer_idx, GradBufferSlot& slot, cudaStream_t copy_stream) {
    if (!mForkNormPartials || !mIsLastMicroStep) return;
    void* payload = mForkNormPartials->layer_payload(layer_idx);
    if (payload == nullptr) return;
    // After the layer's last host write on this stream; wait_all_offloads waits for the event recorded after it.
    CUDA_CHECK(cudaLaunchHostFunc(copy_stream, &surogate_fork::cpu_norm_partials::NormPartials::run_layer, payload));
    CUDA_CHECK(cudaEventRecord(slot.accum_done, copy_stream));
    mPendingD2HEvents.push_back(slot.accum_done);
}

void DslGradStore::fork_flush_resident(cudaStream_t stream) {
    if (!mForkResidentState.flush_pending) return;
    // `stream` already waits for every pending copy-stream event, so the accumulators hold this step's sum.
    const std::vector<rg::Entry> all = rg::all_entries(
        mLayerGradNames, mGrads, mForkResident, mCpuGrads, [](const Tensor& g) { return g.DType == ETensorDType::BF16; });
    rg::flush(mForkResidentState, all, [&](void* host, const void* acc, std::size_t bytes) {
        CUDA_CHECK(cudaMemcpyAsync(host, acc, bytes, cudaMemcpyDeviceToHost, stream));
    });
}

}  // namespace dsl
