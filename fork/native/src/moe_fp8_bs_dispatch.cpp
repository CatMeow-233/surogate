// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Executor-side entry of fork ledger T112 (see surogate_fork/moe_fp8_bs_dispatch.h): fills upstream's FP8 expert
// image on first use, quantizes the permuted rows to E4M3 per tensor, borrows the scratch from the run-state stack
// and calls the grouped kernel. Host code only.

#include "surogate_fork/moe_fp8_bs_dispatch.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include "kernels/kernels.h"
#include "recipes/capability_predicates.h"
#include "runtime/core/fp8_scaling_config.h"
#include "runtime/core/fp8_scaling_state.h"
#include "runtime/core/matmul_context.h"
#include "runtime/training/model.h"
#include "surogate_fork/moe_fp8_bs_gemm.h"
#include "utilities/tensor.h"

namespace surogate_fork::moe_fp8 {

namespace {

bool trace_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SUROGATE_FORK_MOE_EXPERT_GEMM_TRACE");
        return v && std::string_view(v) == "1";
    }();
    return on;
}

void trace(const std::string& line) {
    if (!trace_enabled()) {
        return;
    }
    static std::mutex mutex;
    static std::set<std::string> seen;
    std::lock_guard<std::mutex> lock(mutex);
    if (seen.insert(line).second) {
        std::fprintf(stderr, "[moe fp8] %s\n", line.c_str());
    }
}

/// fp8_hybrid_recipe.cpp ensure_moe_fp8_weight_cache, call for call: one abs_max and one quantize per expert.
void fill_image(modules::MoeMatmulContext& ctx, IRunState& rs) {
    auto* codes = ctx.cached_moe_weights_e4m3->get<__nv_fp8_e4m3>();
    float* amax = ctx.cached_moe_weight_amax->get<float>();
    float* scales = ctx.cached_moe_weight_scales->get<float>();
    const long per_expert = static_cast<long>(ctx.N) * ctx.K;
    for (int e = 0; e < ctx.num_experts; ++e) {
        const nv_bfloat16* w = ctx.weights + static_cast<long>(e) * per_expert;
        abs_max(amax + e, w, per_expert, rs.DeviceProp, ctx.stream);
        quantize_with_abs_max(codes + static_cast<long>(e) * per_expert,
                              scales + e,
                              w,
                              amax + e,
                              per_expert,
                              rs.DeviceProp,
                              ctx.stream);
    }
    *ctx.cached_moe_weights_initialized = true;
}

}  // namespace

static bool forward_impl(modules::MoeMatmulContext& ctx) {
    if (selected() != ExpertGemm::Fp8Bs) {
        return false;
    }
    Call call;
    call.num_experts = ctx.num_experts;
    call.n = ctx.N;
    call.k = ctx.K;
    call.total_tokens = ctx.total_tokens;
    call.weight_is_compact = ctx.weight_is_compact;
    call.cache_attached = ctx.cached_moe_weights_e4m3 && ctx.cached_moe_weights_e4m3->Data &&
                          ctx.cached_moe_weight_amax && ctx.cached_moe_weight_amax->Data &&
                          ctx.cached_moe_weight_scales && ctx.cached_moe_weight_scales->Data &&
                          ctx.cached_moe_weights_initialized;
    if (const char* why = eligibility(call)) {
        trace(std::string("BF16 kept: ") + why);
        return false;
    }
    // The op descriptor's FP8 grouped capability (what FP8HybridRecipe asks too), and never in front of a
    // weight-only quantized image a recipe would read (none of the gate_up/down ops sets one today).
    if (!recipes::descriptor_allows_moe_fp8_grouped(ctx.moe_caps) || ctx.weights_fp8 || ctx.weights_fp4) {
        trace("BF16 kept: the op descriptor does not allow FP8 grouped experts, or a weight-only image is set");
        return false;
    }
    // ctx.weights is read only to fill the image: a weight released by T151 has none and an image built at import.
    if (!ctx.run_state || !ctx.inp || !ctx.out || !ctx.expert_offsets || ctx.total_tokens <= 0) {
        trace("BF16 kept: no rows or no run state");
        return false;
    }
    const std::size_t scratch_bytes = grouped_scratch_bytes(ctx.num_experts);
    if (scratch_bytes == 0) {
        trace("BF16 kept: no sm_120a/sm_120f image of the grouped kernel for this device (not 12.x, or a build "
              "with only older PTX)");
        return false;
    }
    IRunState& rs = *ctx.run_state;
    if (!*ctx.cached_moe_weights_initialized) {
        if (!ctx.weights) {
            trace("BF16 kept: no BF16 weight to fill the image from");
            return false;
        }
        fill_image(ctx, rs);
    }

    const long rows_elems = static_cast<long>(ctx.total_tokens) * ctx.K;
    Tensor rows =
        rs.temp_alloc(ETensorDType::FP8_E4M3, {static_cast<long>(ctx.total_tokens), ctx.K}, "moe_fp8_bs_rows");
    Tensor stats = rs.temp_alloc(ETensorDType::FP32, {Tensor::STATS_FLOATS}, "moe_fp8_bs_rows_stats");
    rows.Stats = stats.get<float>();
    Tensor scratch = rs.temp_alloc(ETensorDType::BYTE, {static_cast<long>(scratch_bytes)}, "moe_fp8_bs_scratch");

    abs_max(rows.abs_max(), ctx.inp, rows_elems, rs.DeviceProp, ctx.stream);
    quantize_with_abs_max(rows.get<__nv_fp8_e4m3>(),
                          rows.scale(),
                          ctx.inp,
                          rows.abs_max(),
                          rows_elems,
                          rs.DeviceProp,
                          ctx.stream);
    Operands ops;
    ops.inp_e4m3 = rows.Data;
    ops.inp_scale = rows.scale();
    ops.w_e4m3 = ctx.cached_moe_weights_e4m3->Data;
    ops.w_scales = ctx.cached_moe_weight_scales->get<float>();
    ops.out_bf16 = ctx.out;
    ops.expert_offsets = ctx.expert_offsets;
    const bool ran = grouped_forward(call, ops, scratch.Data, scratch_bytes, ctx.stream);

    rs.temp_free(scratch);
    rs.temp_free(stats);
    rs.temp_free(rows);
    trace(ran ? "fp8_bs ran: experts=" + std::to_string(ctx.num_experts) + " n=" + std::to_string(ctx.N) +
                    " k=" + std::to_string(ctx.K)
              : std::string("BF16 kept: the grouped kernel declined (device or CUTLASS arguments)"));
    return ran;
}

bool try_forward(modules::MoeMatmulContext& ctx) {
    if (forward_impl(ctx)) {
        return true;
    }
    // Fork ledger T151: an expert weight whose BF16 copy the frozen base storage released (no storage, so no pointer)
    // has no other forward; the recipe's BF16 grouped GEMM would read a null pointer.
    if (ctx.weights == nullptr && ctx.num_experts > 0 && ctx.total_tokens > 0) {
        throw std::runtime_error(
            "SUROGATE_FORK_MOE_FP8_DGRAD=release released a BF16 expert weight, and T112's FP8 forward declined it "
            "(SUROGATE_FORK_MOE_EXPERT_GEMM_TRACE=1 says why)");
    }
    return false;
}

}  // namespace surogate_fork::moe_fp8
