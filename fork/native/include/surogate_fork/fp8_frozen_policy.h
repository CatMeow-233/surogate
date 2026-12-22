// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Decisions of the fork's FP8 frozen-weight operands (ledger T34-T37, roadmap train-native items 8 and 10):
// where the E4M3 image of a frozen weight comes from in an fp8-hybrid matmul, whether the BF16 weight has to be
// resolved (for a QLoRA weight: dequantized into the 4-buffer pool) at all, and which weights the tiered FP8
// weight cache holds. Pure C++ without CUDA, so fork/native/tests/host/fp8_frozen_check.cpp (run by
// fork/patches/tests/native/test_fp8_frozen_weights.py) tests the same code production runs.
//
// Image sources, in the order a matmul tries them:
//   cache   - the quantize-once caches GraphExecutor primes (mFP8Cache (N,K) for the forward, mFP8CacheT (K,N) for
//             the dgrad; with T35 the dgrad may also use the forward image of a non-square weight, which the
//             recipe transposes per call; see forward_image_serves_dgrad for why a square one may not).
//   direct  - T37: a QLoRA weight converted from its storage format (FP8 per-block, BnB NF4) straight to E4M3 with
//             the weight's cached amax. Used only for a weight whose direct images were compared byte for byte
//             with the dequantize-then-quantize images at first touch and matched.
//   amax    - T34: the resolved BF16 weight quantized with its cached amax (no abs_max pass); the dgrad image is
//             written transposed by one fused kernel instead of quantize + transpose + scale copy.
//   none    - upstream: the recipe computes abs_max and quantizes on the fly.
// Every source yields the bytes and the scale the upstream on-the-fly path yields for the same weight, because the
// amax of a frozen weight is the same at every touch and every source runs the same per-element conversion.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace surogate_fork::fp8_frozen {

/// The four switches (env vars, read once per process by fp8_frozen_weights.cpp; tests build them directly).
struct Switches {
    bool amax = false;          ///< T34 SUROGATE_FORK_FP8_FROZEN_AMAX=1
    bool tiers = false;         ///< T35 SUROGATE_FORK_FP8_CACHE_TIERS=1
    bool resolve_skip = false;  ///< T36 SUROGATE_FORK_QLORA_RESOLVE_SKIP=1
    bool direct = false;        ///< T37 SUROGATE_FORK_QLORA_DIRECT_FP8=1
    [[nodiscard]] bool store() const {
        return amax || direct;
    }  ///< whether the per-weight amax store is used
};

enum class Source : std::uint8_t {
    None,
    Amax,
    Direct
};

struct Decision {
    bool skip_resolve = false;  ///< the matmul does not resolve (dequantize) the weight
    bool prepare = false;       ///< resolve, then record the amax (and with T37 validate the direct kernels)
    Source source = Source::None;
};

/// What a forward matmul knows about its weight before resolving it.
struct ForwardFacts {
    bool fp8_gemm = false;      ///< the recipe runs the FP8 GEMM (allow_fp8, descriptor caps, FP8 input buffer)
    bool frozen = false;        ///< not trainable: its values never change during the run
    bool external = false;      ///< a QLoRA provider weight (resolving it dequantizes)
    bool bf16_rank2 = false;    ///< the weight's template is a rank-2 BF16 tensor
    bool cache_hit = false;     ///< an initialized forward-cache image exists
    bool entry_ready = false;   ///< the amax store holds this weight's amax
    bool direct_ready = false;  ///< the direct (N,K) image was validated for this weight
};

/// What a dgrad (matmul backward) knows about its weight before resolving it.
struct DgradFacts {
    bool fp8_gemm = false;  ///< the recipe runs the FP8 dgrad (recipe entry conditions, E5M2 buffer, caps)
    bool frozen = false;    ///< weight gradient skipped and not trainable
    bool external = false;
    bool bf16_rank2 = false;
    bool aligned8 = false;     ///< rows and cols multiples of 8 (the fused quantize-and-transpose kernel)
    bool cache_t_hit = false;  ///< an initialized W^T image exists
    bool cache_hit = false;    ///< an initialized forward (N,K) image exists
    bool entry_ready = false;
    bool direct_t_ready = false;  ///< the direct (K,N) image was validated for this weight
    bool square = false;          ///< rows == cols: the recipe reads a forward (N,K) image as W^T (see below)
};

// ---- the facts, from what the executor reads ---------------------------------------------------------------
// fp8_frozen_dispatch.cpp fills these inputs from the matmul context, the parameter store, the FP8 caches and the
// amax store, one plain read per field; forward_facts() and dgrad_facts() combine them. Kept here, pure, so that
// the host check runs the combination production runs.

/// The weight template as the decisions see it.
struct WeightShape {
    bool bf16 = false;  ///< DType == BF16
    bool fp32 = false;  ///< DType == FP32
    int rank = 0;
    long rows = 0;  ///< Sizes[0] (N, the output features)
    long cols = 0;  ///< Sizes[1] (K, the input features)
};

[[nodiscard]] inline bool bf16_rank2(const WeightShape& w) {
    return w.bf16 && w.rank == 2 && w.rows > 0 && w.cols > 0;
}

struct ForwardInputs {
    bool allow_fp8 = false;                    ///< ctx.allow_fp8
    bool op_fp8_eligible = false;              ///< ctx.op_caps has OpCapabilityFp8Eligible
    bool matmul_fp8_forward_eligible = false;  ///< ctx.matmul_caps has MatmulCapabilityFp8ForwardEligible
    bool inp_quant_data = false;               ///< ctx.inp_quant && ctx.inp_quant->Data
    bool trainable = false;                    ///< mWeights.is_trainable(name)
    bool external = false;                     ///< mWeights.is_external(name)
    WeightShape weight;
    bool cache_hit = false;  ///< mFP8Cache holds an initialized image of the weight
    bool entry = false;      ///< the amax store holds the weight
    bool direct_ok = false;  ///< its entry's direct (N,K) image was validated
};

/// FP8HybridRecipe::forward_matmul takes its FP8 GEMM exactly when allow_fp8 and both descriptor predicates hold
/// (descriptor_allows_fp8 / descriptor_allows_matmul_fp8_forward); without the E4M3 input buffer it throws.
[[nodiscard]] inline ForwardFacts forward_facts(const ForwardInputs& in) {
    ForwardFacts f;
    f.fp8_gemm = in.allow_fp8 && in.op_fp8_eligible && in.matmul_fp8_forward_eligible && in.inp_quant_data;
    f.frozen = !in.trainable;
    f.external = in.external;
    f.bf16_rank2 = bf16_rank2(in.weight);
    f.cache_hit = in.cache_hit;
    f.entry_ready = in.entry;
    f.direct_ready = in.entry && in.direct_ok;
    return f;
}

struct DgradInputs {
    bool mode_nt = false;    ///< op.attrs.transpose == NT
    bool dout_fp32 = false;  ///< d_out.DType == FP32
    bool a_fp32 = false;     ///< a.DType == FP32
    bool has_recipe = false;
    bool a_rows_bt = false;  ///< a.Rank >= 1 && a.Sizes[0] == B * T
    bool allow_quant = false;
    bool disable_qkv = false;  ///< disable_frozen_moe_qkv_recipe(...)
    bool fp8_bwd = false;      ///< mRecipe->uses_fp8_hybrid_backward()
    bool has_matmul_op = false;
    bool op_fp8_eligible = false;               ///< op.default_caps has OpCapabilityFp8Eligible
    bool matmul_fp8_backward_eligible = false;  ///< op.matmul_caps has MatmulCapabilityFp8BackwardEligible
    bool grad_buffer_data = false;              ///< fp8_grad_buffer(...) && ->Data (read only when the rest holds)
    bool skip_weight_grad = false;
    bool trainable = false;
    bool external = false;
    WeightShape weight;
    bool cache_t_hit = false;  ///< mFP8CacheT holds an initialized image
    bool cache_hit = false;    ///< mFP8Cache holds an initialized image
    bool entry = false;
    bool direct_t_ok = false;
};

/// dispatch_matmul_backward enters the recipe when the FP32 router branch did not run and
/// `mRecipe && mode == NT && a.Sizes[0] == mB * mT && allow_quant && !disable_qkv_recipe_bwd` holds; the recipe runs
/// the FP8 dgrad when ctx.allow_fp8 survives (uses_fp8_hybrid_backward, a matmul op with an E5M2 buffer) and both
/// descriptor predicates (descriptor_allows_fp8 / descriptor_allows_matmul_fp8_backward) hold.
[[nodiscard]] inline DgradFacts dgrad_facts(const DgradInputs& in) {
    const bool router_branch = in.mode_nt && in.dout_fp32 && (!in.a_fp32 || !in.weight.fp32);
    const bool enters =
        !router_branch && in.has_recipe && in.mode_nt && in.a_rows_bt && in.allow_quant && !in.disable_qkv;
    DgradFacts f;
    f.fp8_gemm = enters && in.fp8_bwd && in.has_matmul_op && in.op_fp8_eligible && in.matmul_fp8_backward_eligible &&
                 in.grad_buffer_data;
    f.frozen = in.skip_weight_grad && !in.trainable;
    f.external = in.external;
    f.bf16_rank2 = bf16_rank2(in.weight);
    f.aligned8 = f.bf16_rank2 && in.weight.rows % 8 == 0 && in.weight.cols % 8 == 0;
    f.square = in.weight.rows == in.weight.cols;
    f.cache_t_hit = in.cache_t_hit;
    f.cache_hit = in.cache_hit;
    f.entry_ready = in.entry;
    f.direct_t_ready = in.entry && in.direct_t_ok;
    return f;
}

/// T35: whether the dgrad may take the forward (N,K) image (`rows` x `cols`) of a weight with no W^T image.
/// FP8HybridRecipe::backward_matmul tells a cached image's layout by its shape alone: (K,N) is W^T and goes into
/// the dinp GEMM as is, (N,K) is W and is transposed per call. For a square weight both tests match and the
/// (K,N) test wins, so a forward image would be used as W^T without the transpose: wrong results. Such a weight
/// takes the dgrad's other sources instead.
[[nodiscard]] inline bool forward_image_serves_dgrad(long rows, long cols) {
    return rows != cols;
}

/// After prepare(), the source the operand builder uses. Direct only where its image was validated.
[[nodiscard]] inline Source source_after_prepare(const Switches& s, bool direct_ok) {
    if (s.direct && direct_ok) return Source::Direct;
    if (s.amax) return Source::Amax;
    return Source::None;
}

[[nodiscard]] inline Decision decide_forward(const ForwardFacts& f, const Switches& s) {
    Decision d;
    if (!f.fp8_gemm || !f.frozen || !f.bf16_rank2) return d;
    if (f.cache_hit) {
        // Upstream resolves and then ignores the BF16 weight (the cache wins); T36 skips the dequantization.
        d.skip_resolve = s.resolve_skip && f.external;
        return d;
    }
    if (!s.amax && !(s.direct && f.external)) return d;
    if (!f.entry_ready) {
        d.prepare = true;  // first touch: needs the BF16 weight
        return d;
    }
    if (s.direct && f.external && f.direct_ready) {
        d.skip_resolve = true;
        d.source = Source::Direct;
        return d;
    }
    if (s.amax) d.source = Source::Amax;
    return d;
}

[[nodiscard]] inline Decision decide_dgrad(const DgradFacts& f, const Switches& s) {
    Decision d;
    if (!f.fp8_gemm || !f.frozen || !f.bf16_rank2) return d;
    if (f.cache_t_hit || (s.tiers && f.cache_hit && !f.square)) {
        d.skip_resolve = s.resolve_skip && f.external;
        return d;
    }
    if (!f.aligned8 || (!s.amax && !(s.direct && f.external))) return d;
    if (!f.entry_ready) {
        d.prepare = true;
        return d;
    }
    if (s.direct && f.external && f.direct_t_ready) {
        d.skip_resolve = true;
        d.source = Source::Direct;
        return d;
    }
    if (s.amax) d.source = Source::Amax;
    return d;
}

// ---- T35: tiered FP8 weight cache ---------------------------------------------------------------------------

struct CacheCandidate {
    std::string name;
    std::size_t bytes = 0;
};

/// Which weights the tiered Auto rule caches. Upstream's Auto caches every forward image and every W^T image or
/// nothing; the tiered rule runs only when that does not fit.
struct CachePlan {
    std::unordered_set<std::string> forward;
    std::unordered_set<std::string> transposed;
    std::size_t forward_bytes = 0;
    std::size_t transposed_bytes = 0;
    std::size_t forward_candidates_bytes = 0;
    std::size_t transposed_candidates_bytes = 0;
    [[nodiscard]] bool empty() const {
        return forward.empty() && transposed.empty();
    }
    [[nodiscard]] bool caches_forward(const std::string& name) const {
        return forward.count(name) > 0;
    }
    [[nodiscard]] bool caches_transposed(const std::string& name) const {
        return transposed.count(name) > 0;
    }
};

namespace detail {
/// One entry per name (largest size kept), sorted by size descending, then name.
inline std::vector<CacheCandidate> unique_by_size(std::vector<CacheCandidate> in) {
    std::sort(in.begin(), in.end(), [](const CacheCandidate& a, const CacheCandidate& b) {
        if (a.name != b.name) return a.name < b.name;
        return a.bytes > b.bytes;
    });
    std::vector<CacheCandidate> out;
    for (auto& c : in) {
        if (c.bytes == 0) continue;
        if (!out.empty() && out.back().name == c.name) continue;
        out.push_back(std::move(c));
    }
    std::sort(out.begin(), out.end(), [](const CacheCandidate& a, const CacheCandidate& b) {
        if (a.bytes != b.bytes) return a.bytes > b.bytes;
        return a.name < b.name;
    });
    return out;
}
}  // namespace detail

/// Fills `budget` bytes: forward images first, then W^T images, each list largest first, skipping what does not
/// fit in what is left. A forward image serves the forward, the recompute replay and (through the per-call
/// transpose of T35) the dgrad, and saves per use what a W^T image saves only in the dgrad, so it comes first;
/// within a tier every image saves bytes in proportion to its size, and the largest (the MLP weights) are the
/// ones L2 does not already absorb.
[[nodiscard]] inline CachePlan
plan_tiers(std::vector<CacheCandidate> forward, std::vector<CacheCandidate> transposed, std::size_t budget) {
    CachePlan plan;
    std::size_t left = budget;
    for (const auto& c : detail::unique_by_size(std::move(forward))) {
        plan.forward_candidates_bytes += c.bytes;
        if (c.bytes <= left) {
            plan.forward.insert(c.name);
            plan.forward_bytes += c.bytes;
            left -= c.bytes;
        }
    }
    for (const auto& c : detail::unique_by_size(std::move(transposed))) {
        plan.transposed_candidates_bytes += c.bytes;
        if (c.bytes <= left) {
            plan.transposed.insert(c.name);
            plan.transposed_bytes += c.bytes;
            left -= c.bytes;
        }
    }
    return plan;
}

/// Upstream's Auto headroom (fp8_weight_caches_fit): max(2 GiB, total/10). The tiered budget is what is left of
/// the free memory after it.
[[nodiscard]] inline std::size_t tier_budget(std::size_t free_bytes, std::size_t total_bytes) {
    const std::size_t margin = std::max<std::size_t>(std::size_t{2} << 30, total_bytes / 10);
    return free_bytes > margin ? free_bytes - margin : 0;
}

}  // namespace surogate_fork::fp8_frozen
