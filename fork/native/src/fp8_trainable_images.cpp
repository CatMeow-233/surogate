// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Fork ledger T135: the GraphExecutor side of the FP8 images of trainable block weights
// (SUROGATE_FORK_FP8_TRAINABLE_CACHE=1). GraphExecutor::execute_forward(const ExecutionRequest&) calls
// fork_fp8_trainable_forward right before the forward runs, and execute_backward(const ExecutionRequest&) calls
// fork_fp8_trainable_backward_done after it. The rebuild contract, the admission rule and the order of the device
// work are in surogate_fork/fp8_trainable_images.h (host-tested); this file reads the executor's facts and issues
// the kernels the recipe's per-call path issues (abs_max, quantize_with_abs_max, transpose, scale copy), on the
// main stream, into the executor's own FP8 weight caches.

#include "surogate_fork/fp8_trainable_images.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>

#include "kernels/kernels.h"
#include "runtime/dsl/dsl_param_store.h"
#include "runtime/dsl/dsl_run_state.h"
#include "runtime/executor/execution_request.h"
#include "runtime/executor/graph_executor.h"
#include "runtime/executor/graph_executor_internal.h"
#include "serve/core/unified_memory.h"
#include "utilities/allocator.h"
#include "utilities/utils.h"

namespace dsl {
namespace ft = surogate_fork::fp8_trainable;

namespace {

/// The executor adaptor of ft::rebuild: the per-call path's kernels against mFP8WeightCache / mFP8WeightCacheT.
struct ExecutorOps {
    std::unordered_map<std::string, FP8WeightCacheEntry>& fwd;
    std::unordered_map<std::string, FP8WeightCacheEntry>& tp;
    DslParamStore& weights;
    DslRunState& rs;
    cudaStream_t stream;

    std::unordered_map<std::string, FP8WeightCacheEntry>& map(bool transposed) { return transposed ? tp : fwd; }

    bool has(const std::string& name, bool transposed) { return map(transposed).count(name) != 0; }

    bool allocate(const std::string& name, bool transposed, long rows, long cols) {
        const std::string tag = transposed ? "fp8_cacheT_" : "fp8_cache_";
        FP8WeightCacheEntry entry{};
        entry.weight = rs.Allocator->allocate(ETensorDType::FP8_E4M3, (tag + name).c_str(), EAllocationType::ON_DEVICE,
                                              {rows, cols});
        entry.stats = rs.Allocator->allocate(ETensorDType::FP32, (tag + name + "_stats").c_str(),
                                             EAllocationType::ON_DEVICE, {Tensor::STATS_FLOATS});
        entry.weight.Stats = entry.stats.get<float>();
        entry.initialized = false;
        map(transposed).emplace(name, std::move(entry));
        return true;
    }

    Tensor& image(const std::string& name, bool transposed) { return map(transposed).at(name).weight; }

    void abs_max(const std::string& name) {
        Tensor& w = weights.get(name);
        Tensor& img = image(name, false);
        ::abs_max(img.abs_max(), w, static_cast<long>(w.nelem()), rs.DeviceProp, stream);
    }

    void quantize(const std::string& name) {
        Tensor& w = weights.get(name);
        Tensor& img = image(name, false);
        quantize_with_abs_max(img, img.scale(), w, img.abs_max(), static_cast<long>(w.nelem()), rs.DeviceProp, stream);
    }

    void transpose(const std::string& name) {
        Tensor& img = image(name, false);
        ::transpose(image(name, true), img, static_cast<int>(img.Sizes[0]), static_cast<int>(img.Sizes[1]), stream);
    }

    void copy_scale(const std::string& name) {
        CUDA_CHECK(cudaMemcpyAsync(image(name, true).scale(), image(name, false).scale(), sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
    }

    void set_initialized(const std::string& name, bool transposed, bool value) {
        map(transposed).at(name).initialized = value;
    }
};

}  // namespace

void GraphExecutor::fork_fp8_trainable_forward(const ExecutionRequest& request, int world_size) {
    if (!mForkFp8Trainable) {
        auto st = std::make_shared<ft::State>();
        st->on = ft::parse_switch(std::getenv(ft::kVar));  // a bad value throws before the first forward runs
        mForkFp8Trainable = st;
        if (st->on) {
            ft::RunFacts run;
            run.fp8_forward = mRunState.has_fp8_forward();
            run.fp8_hybrid_backward = mRunState.has_fp8_hybrid_backward();
            run.world_size = world_size;
            std::string why = ft::run_refusal(run);
            if (why.empty()) {
                std::vector<ft::Candidate> seen;
                auto collect = [&](const std::string& name, Tensor& w) {
                    ft::Candidate c;
                    c.name = name;
                    c.rank = w.Rank;
                    c.rows = w.Rank == 2 ? static_cast<long>(w.Sizes[0]) : 0;
                    c.cols = w.Rank == 2 ? static_cast<long>(w.Sizes[1]) : 0;
                    c.bf16 = w.DType == ETensorDType::BF16;
                    c.trainable = mWeights.is_trainable(name);
                    c.transient = mWeights.work_is_transient(name);
                    seen.push_back(std::move(c));
                };
                for_each_fp8_cacheable_weight(/*backward=*/false, {}, collect);
                for_each_fp8_cacheable_weight(/*backward=*/true, {}, collect);
                st->weights = ft::select(seen);
                if (st->weights.empty()) why = "no trainable BF16 block weight reaches an FP8 matmul";
            }
            if (!why.empty()) {
                st->refused = true;
                std::fprintf(stderr, "[fork T135] %s=1: not applied, %s; the per-call quantization stays\n", ft::kVar,
                             why.c_str());
            }
        }
    }
    ft::State& st = *mForkFp8Trainable;
    if (!st.on || st.refused) return;

    ft::ForwardFacts facts;
    facts.micro_step = request.micro_step;
    facts.disable_forward_saves = request.disable_forward_saves;
    facts.reduce_loss_on_completion = request.reduce_loss_on_completion;
    facts.decoding = request.decoding();
    const ft::Action action = st.contract.on_forward(facts);
    if (action == ft::Action::Keep) return;

    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const bool capturing =
        cudaStreamIsCapturing(mRunState.MainStream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone;
    std::size_t missing = 0;
    for (const auto& w : st.weights) {
        if (!mFP8WeightCache.count(w.name)) missing += ft::image_bytes(w.rows, w.cols);
        if (!mFP8WeightCacheT.count(w.name)) missing += ft::image_bytes(w.cols, w.rows);
    }
    // Refused for the rest of the run; images built earlier are left uninitialized so nothing reads them.
    auto refuse = [&] {
        for (const auto& w : st.weights) {
            if (auto it = mFP8WeightCache.find(w.name); it != mFP8WeightCache.end()) it->second.initialized = false;
            if (auto it = mFP8WeightCacheT.find(w.name); it != mFP8WeightCacheT.end()) it->second.initialized = false;
        }
        st.refused = true;
    };
    const ft::Admission admission = ft::admission(missing, capturing);
    if (admission == ft::Admission::RefuseCaptured) {
        refuse();
        std::fprintf(stderr,
                     "[fork T135] %s=1: not applied, the first forward that needs the images is being captured (a "
                     "full-step graph without an eager warmup); the per-call quantization stays\n",
                     ft::kVar);
        return;
    }
    if (admission == ft::Admission::Allocate) {
        std::size_t free_bytes = 0, total_bytes = 0;
        if (sinfer::device_mem_get_info(&free_bytes, &total_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            free_bytes = 0;
        }
        if (!ft::fits(free_bytes, missing, total_bytes)) {
            refuse();
            std::fprintf(stderr,
                         "[fork T135] %s=1: not applied, the images need %zu MiB and %zu MiB are free (margin %zu "
                         "MiB); the per-call quantization stays\n",
                         ft::kVar, missing >> 20, free_bytes >> 20, ft::margin_bytes(total_bytes) >> 20);
            return;
        }
    }
    ExecutorOps ops{mFP8WeightCache, mFP8WeightCacheT, mWeights, mRunState, mRunState.MainStream};
    const std::size_t built = ft::rebuild(ops, st.weights, action, admission == ft::Admission::Allocate);
    if (ft::announce(st, action, built)) {
        std::size_t bytes = 0;
        for (const auto& w : st.weights) bytes += ft::image_bytes(w.rows, w.cols) + ft::image_bytes(w.cols, w.rows);
        std::fprintf(stderr,
                     "[fork T135] %s=1: FP8 images of %zu trainable block weights (forward and W^T, %zu MiB), rebuilt "
                     "at every training micro-step 0\n",
                     ft::kVar, st.weights.size(), bytes >> 20);
    }
}

void GraphExecutor::fork_fp8_trainable_backward_done(const ExecutionRequest& request) {
    if (!mForkFp8Trainable || !mForkFp8Trainable->on) return;
    mForkFp8Trainable->contract.on_backward_done(request.micro_step, request.grad_accum_steps);
}

}  // namespace dsl
