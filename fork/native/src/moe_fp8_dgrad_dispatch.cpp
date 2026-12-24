// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Fork ledger T151 (surogate_fork/moe_fp8_dgrad.h): the input gradient of frozen routed experts on T112's FP8 grouped
// kernel. CompiledExecutor::fork_moe_fp8_dgrad is the one call the gate_up and down backward make before their BF16
// dgrad; the image builders are shared with the frozen base fill (frozen_base_storage.cpp). Host code only.

#include "surogate_fork/moe_fp8_dgrad.h"
#include "surogate_fork/moe_fp8_dgrad_dispatch.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "kernels/kernels.h"
#include "runtime/core/matmul_context.h"
#include "runtime/executor/compiled_ops.h"
#include "surogate_fork/moe_fp8_bs_gemm.h"
#include "utilities/tensor.h"
#include "utilities/utils.h"

namespace surogate_fork::moe_fp8_dgrad {

Mode mode() {
    static const Mode m = [] {
        const Mode parsed = parse_mode(std::getenv(kVar));
        if (parsed != Mode::Off) {
            std::fprintf(stderr,
                         "[fork T151] %s=%s: frozen expert input gradients run on T112's FP8 grouped kernel (E4M3 "
                         "W^T image, per-tensor E4M3 gradient)%s\n",
                         kVar,
                         mode_name(parsed),
                         parsed == Mode::Release
                             ? "; the frozen base storage may release the BF16 experts (its first-compile line says "
                               "whether it did)"
                             : "");
        }
        return parsed;
    }();
    return m;
}

void fill_forward_image(const nv_bfloat16* weight,
                        int experts,
                        int n,
                        int k,
                        void* codes,
                        float* amax,
                        float* scales,
                        const cudaDeviceProp& dp,
                        cudaStream_t stream) {
    auto* q = static_cast<__nv_fp8_e4m3*>(codes);
    const long per_expert = static_cast<long>(n) * k;
    for (int e = 0; e < experts; ++e) {
        const nv_bfloat16* w = weight + static_cast<long>(e) * per_expert;
        abs_max(amax + e, w, per_expert, dp, stream);
        quantize_with_abs_max(q + static_cast<long>(e) * per_expert, scales + e, w, amax + e, per_expert, dp, stream);
    }
}

void build_transposed_image(const void* codes,
                            const float* amax,
                            const float* scales,
                            int experts,
                            int n,
                            int k,
                            void* codes_t,
                            float* amax_t,
                            float* scales_t,
                            cudaStream_t stream) {
    const auto* src = static_cast<const __nv_fp8_e4m3*>(codes);
    auto* dst = static_cast<__nv_fp8_e4m3*>(codes_t);
    const long per_expert = static_cast<long>(n) * k;
    for (int e = 0; e < experts; ++e) {
        // (n rows, k cols) -> (k rows, n cols): element (q, j) lands at j * n + q (transposed_offset)
        transpose(dst + static_cast<long>(e) * per_expert, src + static_cast<long>(e) * per_expert, n, k, stream);
    }
    CUDA_CHECK(cudaMemcpyAsync(amax_t, amax, sizeof(float) * experts, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(scales_t, scales, sizeof(float) * experts, cudaMemcpyDeviceToDevice, stream));
}

bool run_dgrad(const nv_bfloat16* d_output,
               int rows,
               int experts,
               int n,
               int k,
               const int* expert_offsets,
               const void* wt_codes,
               const float* wt_scales,
               void* dh_codes,
               float* dh_amax,
               float* dh_scale,
               void* scratch,
               std::size_t scratch_bytes,
               nv_bfloat16* d_input,
               const cudaDeviceProp& dp,
               cudaStream_t stream) {
    // dH to E4M3 with one per-tensor scale, as T112 quantizes the forward rows.
    const long elems = static_cast<long>(rows) * n;
    abs_max(dh_amax, d_output, elems, dp, stream);
    quantize_with_abs_max(static_cast<__nv_fp8_e4m3*>(dh_codes), dh_scale, d_output, dh_amax, elems, dp, stream);

    const DgradShape s = dgrad_shape(n, k);
    surogate_fork::moe_fp8::Call call;
    call.num_experts = experts;
    call.n = s.n;
    call.k = s.k;
    call.total_tokens = rows;
    call.weight_is_compact = false;
    call.cache_attached = true;
    surogate_fork::moe_fp8::Operands ops;
    ops.inp_e4m3 = dh_codes;
    ops.inp_scale = dh_scale;
    ops.w_e4m3 = wt_codes;
    ops.w_scales = wt_scales;
    ops.out_bf16 = d_input;
    ops.expert_offsets = expert_offsets;
    return surogate_fork::moe_fp8::grouped_forward(call, ops, scratch, scratch_bytes, stream);
}

namespace {

/// Each distinct key once per process: the shapes that ran, and every reason the BF16 dgrad stayed while the switch
/// is on (the "on but cannot act" line, with the first weight it held for).
void say_once(const std::string& key, const std::string& line) {
    static std::mutex mutex;
    static std::set<std::string> seen;
    std::lock_guard<std::mutex> lock(mutex);
    if (seen.insert(key).second) std::fprintf(stderr, "[fork T151] %s\n", line.c_str());
}

bool entry_ready(const modules::MoeMatmulContext& c) {
    return c.cached_moe_weights_e4m3 && c.cached_moe_weights_e4m3->Data && c.cached_moe_weight_amax &&
           c.cached_moe_weight_amax->Data && c.cached_moe_weight_scales && c.cached_moe_weight_scales->Data &&
           c.cached_moe_weights_initialized;
}

}  // namespace

}  // namespace surogate_fork::moe_fp8_dgrad

namespace dsl {

namespace md = surogate_fork::moe_fp8_dgrad;

bool CompiledExecutor::fork_moe_fp8_dgrad(const CompiledOp& op,
                                          const Tensor& d_output,
                                          Tensor& d_input,
                                          const Tensor& weights,
                                          const int* expert_offsets,
                                          int num_experts,
                                          int n,
                                          int k,
                                          bool weight_is_compact,
                                          bool llep) {
    // A released weight (no BF16 storage, frozen base storage with SUROGATE_FORK_MOE_FP8_DGRAD=release) has no other
    // reader: the BF16 dgrad would read a null pointer.
    const bool released = weights.Data == nullptr && weights.nelem() > 0;
    if (md::mode() == md::Mode::Off && !released) return false;  // upstream's BF16 dgrad
    static const std::string kNoName;
    const std::string& name = op.inputs.size() > 2 ? op.inputs[2].name : kNoName;
    auto decline = [&](const std::string& why) {
        if (released) {
            throw std::runtime_error(std::string(md::kVar) + "=release released the BF16 copy of '" + name +
                                     "', and the FP8 input gradient declined: " + why);
        }
        if (md::mode() != md::Mode::Off) md::say_once(why, "BF16 dgrad kept: " + why + " (first: " + name + ")");
        return false;
    };
    if (md::mode() == md::Mode::Off) return decline("SUROGATE_FORK_MOE_FP8_DGRAD is 0");  // released: throws

    md::Call c;
    c.num_experts = num_experts;
    c.n = n;
    c.k = k;
    c.total_tokens = d_output.Rank >= 1 ? static_cast<long>(d_output.Sizes[0]) : 0;
    c.expert_gemm_fp8 = surogate_fork::moe_fp8::selected() == surogate_fork::moe_fp8::ExpertGemm::Fp8Bs;
    c.bf16 = d_output.DType == ETensorDType::BF16 && d_input.DType == ETensorDType::BF16 &&
             weights.DType == ETensorDType::BF16;
    c.weight_is_compact = weight_is_compact;
    c.llep = llep;
    c.expert_parallel = mOptions.EPSize > 1;
    c.qlora = mWeights.qlora_provider() != nullptr;
    c.weight_shape_ok = weights.Rank == 3 && weights.Sizes[0] == num_experts && weights.Sizes[1] == n &&
                        weights.Sizes[2] == k;
    // Every fact of the call first: attach_moe_fp8_cache allocates a missing entry (under LLEP or with FP32 weights
    // the forward never attached one), and a call that declines must not leave an unfilled image in the cache.
    if (const char* why = md::call_rules(c)) return decline(why);
    if (!d_output.Data || !d_input.Data || !expert_offsets || d_output.nelem() != c.total_tokens * n ||
        d_input.nelem() < c.total_tokens * k) {
        return decline("gradient buffers missing or not rows x N / rows x K");
    }
    const std::size_t scratch_bytes = surogate_fork::moe_fp8::grouped_scratch_bytes(num_experts);
    if (scratch_bytes == 0) return decline("no sm_120a/sm_120f image of the grouped kernel for this device");

    modules::MoeMatmulContext fwd;
    fwd.num_experts = num_experts;
    fwd.N = n;
    fwd.K = k;
    attach_moe_fp8_cache(fwd, name);
    c.forward_image = fwd.cached_moe_weights_e4m3 && fwd.cached_moe_weights_e4m3->Data;
    if (const char* why = md::eligibility(c)) return decline(why);

    const cudaStream_t stream = mRunState.MainStream;
    if (!*fwd.cached_moe_weights_initialized) {
        if (released) return decline("the forward image was never built");
        md::fill_forward_image(weights.get<nv_bfloat16>(),
                               num_experts,
                               n,
                               k,
                               fwd.cached_moe_weights_e4m3->Data,
                               fwd.cached_moe_weight_amax->get<float>(),
                               fwd.cached_moe_weight_scales->get<float>(),
                               mRunState.DeviceProp,
                               stream);
        *fwd.cached_moe_weights_initialized = true;
    }

    // The W^T image (E x K x N): built once from the forward image, kept under its own key in the same cache.
    modules::MoeMatmulContext wt;
    wt.num_experts = num_experts;
    wt.N = k;
    wt.K = n;
    attach_moe_fp8_cache(wt, md::transposed_key(name));
    if (!wt.cached_moe_weights_e4m3 || !wt.cached_moe_weights_e4m3->Data) {
        return decline("no room for the W^T image within SUROGATE_FP8_MOE_CACHE_BUDGET_MB (it needs as much as the "
                       "forward image)");
    }
    if (!*wt.cached_moe_weights_initialized) {
        md::build_transposed_image(fwd.cached_moe_weights_e4m3->Data,
                                   fwd.cached_moe_weight_amax->get<float>(),
                                   fwd.cached_moe_weight_scales->get<float>(),
                                   num_experts,
                                   n,
                                   k,
                                   wt.cached_moe_weights_e4m3->Data,
                                   wt.cached_moe_weight_amax->get<float>(),
                                   wt.cached_moe_weight_scales->get<float>(),
                                   stream);
        *wt.cached_moe_weights_initialized = true;
    }
    if (!md::entry_ready(fwd) || !md::entry_ready(wt)) return decline("an image entry is incomplete");

    // dH's E4M3 codes and stats, and the grouped kernel's scratch (run_dgrad)
    const long rows = c.total_tokens;
    Tensor q = mRunState.temp_alloc(ETensorDType::FP8_E4M3, {rows, static_cast<long>(n)}, "fork_moe_fp8_dgrad_dh");
    Tensor stats = mRunState.temp_alloc(ETensorDType::FP32, {Tensor::STATS_FLOATS}, "fork_moe_fp8_dgrad_dh_stats");
    q.Stats = stats.get<float>();
    Tensor scratch =
        mRunState.temp_alloc(ETensorDType::BYTE, {static_cast<long>(scratch_bytes)}, "fork_moe_fp8_dgrad_scratch");
    const bool ran = md::run_dgrad(d_output.get<nv_bfloat16>(),
                                   static_cast<int>(rows),
                                   num_experts,
                                   n,
                                   k,
                                   expert_offsets,
                                   wt.cached_moe_weights_e4m3->Data,
                                   wt.cached_moe_weight_scales->get<float>(),
                                   q.Data,
                                   q.abs_max(),
                                   q.scale(),
                                   scratch.Data,
                                   scratch_bytes,
                                   d_input.get<nv_bfloat16>(),
                                   mRunState.DeviceProp,
                                   stream);

    mRunState.temp_free(scratch);
    mRunState.temp_free(stats);
    mRunState.temp_free(q);
    if (!ran) return decline("the grouped kernel declined (device or CUTLASS arguments)");
    const std::string shape =
        "fp8 dgrad ran: experts=" + std::to_string(num_experts) + " n=" + std::to_string(n) + " k=" + std::to_string(k);
    md::say_once(shape, shape);
    return true;
}

}  // namespace dsl
