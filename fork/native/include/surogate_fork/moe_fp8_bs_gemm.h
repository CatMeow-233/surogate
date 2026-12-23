// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Frozen routed experts on the sm_120 block-scaled FP8 instruction with unit scales (fork ledger T112).
//
// Today every recipe runs the routed-expert GEMMs (gate_up, down) as BF16 grouped GEMMs: the gate_up/down ops build a
// MoeMatmulContext without inp_quant, so FP8HybridRecipe::forward_moe_matmul takes its BF16 fallback, and the BF16
// recipe has no other path (fork/docs/perf-roadmap/train-native.md item 14). With
//   SUROGATE_FORK_MOE_EXPERT_GEMM=fp8_bs   (default bf16: upstream, unchanged)
// the forward of a frozen expert weight (forward and recompute replay; the input gradient stays BF16) runs as:
//   1. the permuted BF16 rows quantized to E4M3 with one per-tensor scale (upstream's abs_max + quantize_with_abs_max,
//      the kernels of the fp8-hybrid recipe);
//   2. the expert weights' E4M3 image with one scale per expert, upstream's MoE FP8 weight cache
//      (CompiledExecutor::attach_moe_fp8_cache, SUROGATE_FP8_MOE_WEIGHT_CACHE=1, SUROGATE_FP8_MOE_CACHE_BUDGET_MB,
//      refused for trainable weights by ledger T26), filled here on first use with the arithmetic of
//      fp8_hybrid_recipe.cpp's ensure_moe_fp8_weight_cache (per-expert abs_max + quantize_with_abs_max);
//   3. one CUTLASS sm_120 ptr-array grouped GEMM over all experts (problem shapes, pointers and strides built on the
//      device from expert_offsets, so no host offsets and no synchronization), MMA atom of
//      surogate_fork/fp8_unit_scale_mma.cuh, epilogue D = (scale_w[e] * scale_in) * acc rounded to BF16.
// Results differ from the BF16 path (FP8 operands): class "different", off by default.
//
// Memory: the expert image, num_experts * N * K bytes + 8 * num_experts per weight (moe_fp8_image_bytes), lives in the
// upstream cache for the run and counts against SUROGATE_FP8_MOE_CACHE_BUDGET_MB (default 1024 MiB: set it to at least
// the sum over expert weights, see fork/docs/performance.md); per call the run-state stack lends
// total_tokens * K bytes (E4M3 rows) + moe_fp8_call_bytes(num_experts) and takes them back after the launch.
// When an entry is over budget, the weight trainable, the experts compacted (selective QLoRA, LLEP) or a shape
// unaligned, the BF16 path runs unchanged (eligibility() below).
//
// Host-only header: fork/native/tests/host/fp8_bs_check.cpp compiles it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace surogate_fork::moe_fp8 {

enum class ExpertGemm {
    Bf16,
    Fp8Bs,
    Invalid
};

/// SUROGATE_FORK_MOE_EXPERT_GEMM's value: nullptr, "" and "bf16" keep BF16, "fp8_bs" selects the FP8 grouped GEMM,
/// anything else is Invalid (warned once, BF16 kept).
inline ExpertGemm expert_gemm_from_value(const char* value) {
    if (!value || !*value) {
        return ExpertGemm::Bf16;
    }
    const std::string_view v(value);
    if (v == "bf16") {
        return ExpertGemm::Bf16;
    }
    if (v == "fp8_bs") {
        return ExpertGemm::Fp8Bs;
    }
    return ExpertGemm::Invalid;
}

/// What the gate_up/down forward hands over (fields of its MoeMatmulContext).
struct Call {
    int num_experts = 0;
    int n = 0;  // output features per expert
    int k = 0;  // input features per expert
    int total_tokens = 0;
    bool weight_is_compact = false;  // selective expert compaction: weights indexed by active slot, not expert id
    bool cache_attached = false;     // the upstream FP8 image entry exists for this weight (frozen, within budget)
};

inline const char* eligibility(const Call& c) {
    if (c.num_experts <= 0 || c.n <= 0 || c.k <= 0) {
        return "empty expert set";
    }
    if (c.weight_is_compact) {
        return "compacted expert weights (indexed by active slot, not expert id)";
    }
    if (!c.cache_attached) {
        return "no FP8 expert image (SUROGATE_FP8_MOE_WEIGHT_CACHE unset, trainable weight, or over "
               "SUROGATE_FP8_MOE_CACHE_BUDGET_MB)";
    }
    if (c.k % 16 != 0) {
        return "K is not a multiple of 16 (TMA rows of 16 bytes)";
    }
    if (c.n % 8 != 0) {
        return "N is not a multiple of 8 (16-byte BF16 output rows)";
    }
    return nullptr;
}

/// Bytes of one expert weight's FP8 image in upstream's cache: codes plus the amax and scale per expert
/// (compiled_ops.cpp moe_fp8_cache_entry_bytes).
inline std::size_t moe_fp8_image_bytes(int num_experts, int n, int k) {
    return static_cast<std::size_t>(num_experts) * n * k + 2 * sizeof(float) * static_cast<std::size_t>(num_experts);
}

/// The device-side argument arrays one grouped launch reads: per expert a problem shape (3 x int32), three pointers
/// (A, B, D) and three strides (3 x int64 each), each array rounded up to 256 bytes.
inline std::size_t moe_fp8_arg_bytes(int num_experts) {
    auto round = [](std::size_t b) {
        return (b + 255) & ~std::size_t{255};
    };
    const std::size_t e = static_cast<std::size_t>(num_experts);
    return round(e * 3 * sizeof(int32_t)) + 3 * round(e * sizeof(void*)) + 3 * round(e * 3 * sizeof(int64_t));
}

/// The backend this process uses, read once.
ExpertGemm selected();

/// Device pointers of one forward. expert_offsets has num_experts + 1 cumulative row counts (device, INT32).
struct Operands {
    const void* inp_e4m3 = nullptr;    // total_tokens x k
    const float* inp_scale = nullptr;  // one value
    const void* w_e4m3 = nullptr;      // num_experts x n x k
    const float* w_scales = nullptr;   // num_experts values
    void* out_bf16 = nullptr;          // total_tokens x n
    const int* expert_offsets = nullptr;
};

/// Bytes of scratch grouped_forward needs at least (argument arrays + CUTLASS's per-SM tensor-map workspace),
/// 0 when the kernel cannot run here: no sm_120 support in the compiler, a device other than 12.x, or an image for
/// this device without the real sm_120 kernel (only older PTX; surogate_fork/fp8_bs_arch.cuh).
std::size_t grouped_scratch_bytes(int num_experts);

/// Builds the argument arrays from expert_offsets in `scratch` and launches the unit-scale grouped GEMM on
/// `stream`; false, with nothing launched, when grouped_scratch_bytes would be 0, the scratch is too small or CUTLASS
/// rejects the arguments.
bool grouped_forward(const Call& call, const Operands& ops, void* scratch, std::size_t scratch_bytes, void* stream);

}  // namespace surogate_fork::moe_fp8
