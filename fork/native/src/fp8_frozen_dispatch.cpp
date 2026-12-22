// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Fork ledger T34-T37: the CompiledExecutor side of the FP8 frozen-weight operands. matmul.cpp's dispatch_matmul
// and dispatch_matmul_backward call these four members (declared in compiled_ops.h); the decisions themselves are
// the pure functions of surogate_fork/fp8_frozen_policy.h, and this file only gathers their inputs from the
// executor: the recipe's entry conditions, the weight's parameter-store facts, the FP8 weight caches and the amax
// store, one plain read per input. How the inputs combine (forward_facts / dgrad_facts) is in the policy header,
// where the host check runs it; the reads themselves are pinned by test_fp8_frozen_weights.py.

#include "runtime/executor/compiled_ops.h"

#include <memory>
#include <string>

#include "recipes/recipe.h"
#include "runtime/core/qlora_provider.h"
#include "runtime/dsl/dsl_param_store.h"
#include "runtime/dsl/dsl_run_state.h"
#include "runtime/executor/graph_executor_helpers.h"
#include "runtime/ops/matmul_backward_policy.h"
#include "runtime/qlora/quantized_tensor.h"
#include "surogate_fork/fp8_frozen_weights.h"

namespace dsl {
namespace ff = surogate_fork::fp8_frozen;

namespace {

bool cached(const std::unordered_map<std::string, FP8WeightCacheEntry>* cache, const std::string& name) {
    if (!cache) return false;
    auto it = cache->find(name);
    return it != cache->end() && it->second.initialized && it->second.weight.Data;
}

ff::WeightShape shape_of(const Tensor& t) {
    ff::WeightShape w;
    w.bf16 = t.DType == ETensorDType::BF16;
    w.fp32 = t.DType == ETensorDType::FP32;
    w.rank = t.Rank;
    w.rows = t.Rank >= 1 ? static_cast<long>(t.Sizes[0]) : 0;
    w.cols = t.Rank >= 2 ? static_cast<long>(t.Sizes[1]) : 0;
    return w;
}

}  // namespace

ff::Decision CompiledExecutor::fork_fp8_forward_decision(const modules::MatmulContext& ctx,
                                                         const std::string& weight_name,
                                                         const Tensor& weight_template) {
    const ff::Switches& s = ff::switches();
    if (!s.store() && !s.resolve_skip) return {};
    if (!mWeights.has(weight_name)) return {};
    // One plain read per input; ff::forward_facts (fp8_frozen_policy.h, run by the host check) combines them.
    const ff::Entry* e = mForkFp8Frozen ? mForkFp8Frozen->find(weight_name) : nullptr;
    ff::ForwardInputs in;
    in.allow_fp8 = ctx.allow_fp8;
    in.op_fp8_eligible = ctx.op_caps.has(OpCapabilityFp8Eligible);
    in.matmul_fp8_forward_eligible = ctx.matmul_caps.has(MatmulCapabilityFp8ForwardEligible);
    in.inp_quant_data = ctx.inp_quant && ctx.inp_quant->Data;
    in.trainable = mWeights.is_trainable(weight_name);
    in.external = mWeights.is_external(weight_name);
    in.weight = shape_of(weight_template);
    // dispatch_matmul's lookup: a resolved FP8 weight wins over the cache, but a cache entry exists only for a
    // weight that resolved to BF16/FP32 when it was primed (get_fp8_cached_weight returns FP8 weights unrecorded).
    in.cache_hit = cached(mFP8Cache, weight_name);
    in.entry = e != nullptr;
    in.direct_ok = e && e->direct_ok;
    return ff::decide_forward(ff::forward_facts(in), s);
}

ff::Decision CompiledExecutor::fork_fp8_dgrad_decision(const CompiledOp& op,
                                                       const Tensor& d_out,
                                                       const Tensor& a,
                                                       bool skip_weight_grad,
                                                       Tensor& weight_template) {
    const ff::Switches& s = ff::switches();
    if (!s.store() && !s.resolve_skip && !s.tiers) return {};
    if (op.inputs.size() < 3) return {};
    const std::string& weight_name = op.inputs[2].name;
    if (!mWeights.has(weight_name)) return {};
    weight_template = mWeights.template_tensor(weight_name);
    const Tensor& b = weight_template;

    // One plain read per input; ff::dgrad_facts (fp8_frozen_policy.h, run by the host check) combines them into
    // the recipe's entry conditions (restated there with the upstream lines they predict).
    const bool is_qkv_op = op.attrs.matmul_op.has_value() && *op.attrs.matmul_op == modules::MatmulOp::QKV;
    const bool fp8_bwd = mRecipe && mRecipe->uses_fp8_hybrid_backward();
    const ff::Entry* e = mForkFp8Frozen ? mForkFp8Frozen->find(weight_name) : nullptr;
    ff::DgradInputs in;
    in.mode_nt = op.attrs.transpose == EMMTranspose::NT;
    in.dout_fp32 = d_out.DType == ETensorDType::FP32;
    in.a_fp32 = a.DType == ETensorDType::FP32;
    in.has_recipe = mRecipe != nullptr;
    in.a_rows_bt = a.Rank >= 1 && a.Sizes[0] == mB * mT;
    in.allow_quant = op.attrs.allow_quant;
    in.disable_qkv = disable_frozen_moe_qkv_recipe(is_qkv_op, skip_weight_grad, mConfig.NumExperts, b.DType, fp8_bwd);
    in.fp8_bwd = fp8_bwd;
    in.has_matmul_op = op.attrs.matmul_op.has_value();
    in.op_fp8_eligible = op.default_caps.has(OpCapabilityFp8Eligible);
    in.matmul_fp8_backward_eligible = op.matmul_caps.has(MatmulCapabilityFp8BackwardEligible);
    if (fp8_bwd && in.has_matmul_op) {
        Tensor* buf = fp8_grad_buffer(mRunState, *op.attrs.matmul_op);
        in.grad_buffer_data = buf && buf->Data;
    }
    in.skip_weight_grad = skip_weight_grad;
    in.trainable = mWeights.is_trainable(weight_name);
    in.external = mWeights.is_external(weight_name);
    in.weight = shape_of(b);
    in.cache_t_hit = cached(mFP8CacheT, weight_name);
    in.cache_hit = cached(mFP8Cache, weight_name);
    in.entry = e != nullptr;
    in.direct_t_ok = e && e->direct_t_ok;
    return ff::decide_dgrad(ff::dgrad_facts(in), s);
}

const Tensor* CompiledExecutor::fork_fp8_image(const ff::Decision& d,
                                               const std::string& weight_name,
                                               const Tensor& weight,
                                               bool transposed,
                                               ff::ScopedTemps& temps) {
    if (!d.prepare && d.source == ff::Source::None) return nullptr;
    const ff::Switches& s = ff::switches();
    const cudaStream_t stream = mRunState.MainStream;
    QLoRAWeightProvider* provider = mWeights.is_external(weight_name) ? mWeights.qlora_provider() : nullptr;
    auto storage = [&]() -> const qlora::QuantizedTensor* {
        return provider ? provider->ensure_quantized_resident(weight_name, stream) : nullptr;
    };

    const ff::Entry* e = nullptr;
    ff::Source source = d.source;
    if (d.prepare) {
        if (!mForkFp8Frozen) mForkFp8Frozen = std::make_shared<ff::Store>();
        e = mForkFp8Frozen->prepare(weight_name, weight, s.direct ? storage() : nullptr, mRunState.DeviceProp, stream);
        if (!e) return nullptr;  // capturing before the first eager touch, or no memory: upstream's path
        source = ff::source_after_prepare(s, transposed ? e->direct_t_ok : e->direct_ok);
        if (source == ff::Source::Direct && !provider) source = s.amax ? ff::Source::Amax : ff::Source::None;
    } else {
        e = mForkFp8Frozen ? mForkFp8Frozen->find(weight_name) : nullptr;
        if (!e) return nullptr;
    }
    switch (source) {
        case ff::Source::Amax: return ff::amax_image(temps, *e, weight, transposed, mRunState.DeviceProp, stream);
        case ff::Source::Direct: {
            const qlora::QuantizedTensor* qt = storage();
            if (!qt) return nullptr;
            return ff::direct_image(temps, *e, *qt, transposed, mRunState.DeviceProp, stream);
        }
        case ff::Source::None: break;
    }
    return nullptr;
}

}  // namespace dsl
