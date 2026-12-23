// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Fork ledger T113, T114 (roadmap train-native item 16): the runtime side of the resident quantized frozen base.
// The decisions are the pure functions of surogate_fork/frozen_base_policy.h; this file reads their inputs from the
// executor, the parameter store and the model, and does the work: GraphExecutor::fork_frozen_base_convert_at_compile
// (at the first compile, before the phase arenas; GraphExecutor::fork_frozen_base_convert at the first forward when
// the weights were loaded later) builds the images with the executor's own cache functions (the bytes upstream's
// priming writes) and frees the BF16 storage;
// the guards throw where a released weight's BF16 bytes would be read; the Reloader reads a released weight back
// from the file it was imported from.

#include "surogate_fork/frozen_base_storage.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "config/pretrained_config.h"
#include "kernels/kernels.h"
#include "recipes/recipe.h"
#include "runtime/core/matmul_context.h"
#include "runtime/dsl/dsl_model_internal.h"
#include "runtime/dsl/dsl_param_store.h"
#include "runtime/dsl/dsl_weight_loader.h"
#include "runtime/dsl/tensor_role.h"
#include "runtime/executor/graph_executor.h"
#include "runtime/executor/graph_executor_internal.h"
#include "runtime/executor/graph_executor_utils.h"
#include "runtime/lora/lora_config.h"
#include "runtime/qlora/adapter_merger.h"
#include "runtime/training/runtime_options.h"
#include "serve/core/unified_memory.h"
#include "utilities/allocator.h"
#include "utilities/safetensors.h"
#include "utilities/utils.h"

namespace surogate_fork::frozen_base {

namespace {

constexpr const char* kVar = "SUROGATE_FORK_FROZEN_BASE_STORAGE";

/// Where a store's weights came from (before_fill), for the export reload. Keyed by the store's address and
/// rewritten by every fill of that store, so an entry left by a destroyed store is replaced before a new store at
/// the same address can be released (a store is released only after a fill).
struct Source {
    bool from_file = false;
    std::string file;
    bool allow_cast = true;
    std::string adapter_path;
};

std::mutex& sources_mutex() {
    static std::mutex m;
    return m;
}

std::unordered_map<const void*, Source>& sources() {
    static std::unordered_map<const void*, Source> s;
    return s;
}

std::string released_message(const std::string& name, const char* reader) {
    return std::string(kVar) + "=" + mode_name(mode()) + " released the BF16 copy of '" + name + "', and " + reader +
           " reads it (no FP8/FP4 image serves this call); set " + kVar + "=bf16 to keep the BF16 base";
}

}  // namespace

Mode mode() {
    static const Mode m = [] {
        const Mode parsed = parse_mode(std::getenv(kVar));
        if (parsed != Mode::Bf16) std::fprintf(stderr, "[fork frozen base] storage=%s\n", mode_name(parsed));
        return parsed;
    }();
    return m;
}

bool params_stay_out_of_arena() {
    return mode() != Mode::Bf16;
}

bool released(const dsl::DslParamStore& store, const std::string& name) {
    if (mode() == Mode::Bf16) return false;
    if (!store.has(name) || store.is_external(name) || store.is_storage_alias(name)) return false;
    // the weight manager's parameters (the policy refuses those runs, but the priming loops ask before that)
    if (store.master_tensor(name) != nullptr || store.work_is_transient(name)) return false;
    const Tensor& t = store.get(name);
    return t.Data == nullptr && t.nelem() > 0;
}

void require_bf16(const dsl::DslParamStore& store, const std::string& name, const char* reader) {
    if (released(store, name)) throw std::runtime_error(released_message(name, reader));
}

namespace {

/// The MatmulContext's fields serve_facts (frozen_base_policy.h) decides on, read as plain values.
CallFacts call_facts(const modules::MatmulContext& ctx, bool nvfp4_cutlass, bool backward) {
    CallFacts c;
    c.backward = backward;
    c.allow_fp8 = ctx.allow_fp8;
    c.fp8_op_cap = ctx.op_caps.has(dsl::OpCapabilityFp8Eligible);
    c.fp8_matmul_cap = ctx.matmul_caps.has(backward ? dsl::MatmulCapabilityFp8BackwardEligible
                                                    : dsl::MatmulCapabilityFp8ForwardEligible);
    c.fp8_buffer = backward ? (ctx.dout_quant && ctx.dout_quant->Data) : (ctx.inp_quant && ctx.inp_quant->Data);
    const Tensor* img = ctx.cached_weight;
    c.cached_fp8 = img && img->Data;
    if (c.cached_fp8) {
        c.cached_e4m3 = img->DType == ETensorDType::FP8_E4M3;
        c.cached_rank = img->Rank;
        c.cached_rows = img->Rank >= 1 ? static_cast<long>(img->Sizes[0]) : 0;
        c.cached_cols = img->Rank >= 2 ? static_cast<long>(img->Sizes[1]) : 0;
    }
    c.c_out = ctx.C_out;
    c.c_in = ctx.C_in;
    c.allow_fp4 = ctx.allow_fp4;
    c.fp4_op_cap = ctx.op_caps.has(dsl::OpCapabilityFp4Eligible);
    c.fp4_matmul_cap = ctx.matmul_caps.has(backward ? dsl::MatmulCapabilityFp4BackwardEligible
                                                    : dsl::MatmulCapabilityFp4ForwardEligible);
    c.fp4_cutlass = nvfp4_cutlass;
    c.fp4_data = ctx.cached_fp4_data != nullptr;
    c.fp4_scales = ctx.cached_fp4_scales != nullptr;
    c.fp4_amax = ctx.cached_fp4_amax != nullptr;
    return c;
}

}  // namespace

void require_forward_served(const dsl::DslParamStore& store,
                            const std::string& name,
                            const modules::MatmulContext& ctx,
                            bool nvfp4_cutlass) {
    if (mode() == Mode::Bf16 || !released(store, name)) return;
    if (!served(serve_facts(call_facts(ctx, nvfp4_cutlass, /*backward=*/false)))) {
        throw std::runtime_error(released_message(name, "the forward recipe matmul"));
    }
}

void require_dgrad_served(const dsl::DslParamStore& store,
                          const std::string& name,
                          const modules::MatmulContext& ctx,
                          bool nvfp4_cutlass) {
    if (mode() == Mode::Bf16 || !released(store, name)) return;
    if (!served(serve_facts(call_facts(ctx, nvfp4_cutlass, /*backward=*/true)))) {
        throw std::runtime_error(released_message(name, "the dgrad recipe matmul"));
    }
}

bool lean_dgrad_reads_forward_image(const dsl::DslParamStore& store, const std::string& name) {
    return mode() == Mode::QuantizedResidentLean && released(store, name);
}

void before_fill(const dsl::DslParamStore& store,
                 const std::string* file_name,
                 bool allow_cast,
                 const std::string& adapter_path) {
    if (mode() == Mode::Bf16) return;
    for (const auto& name : store.param_names()) {
        if (released(store, name)) {
            throw std::runtime_error(std::string(kVar) + "=" + mode_name(mode()) + " released the BF16 copy of '" +
                                     name +
                                     "'; importing or initializing weights again is not supported after the "
                                     "first forward (set " +
                                     kVar + "=bf16)");
        }
    }
    Source s;
    s.from_file = file_name != nullptr;
    if (file_name) s.file = *file_name;
    s.allow_cast = allow_cast;
    s.adapter_path = adapter_path;
    std::lock_guard<std::mutex> lock(sources_mutex());
    sources()[&store] = std::move(s);
}

void refuse_shared_base() {
    if (mode() == Mode::Bf16) return;
    throw std::runtime_error(std::string(kVar) + "=" + mode_name(mode()) +
                             " frees the trainer's BF16 base, which the in-process rollout server would read; "
                             "GRPO weight sharing needs " +
                             kVar + "=bf16");
}

// ---- export reload ------------------------------------------------------------------------------------------

struct Reloader::Impl {
    Source source;
    const dsl::MappingTable* mapping = nullptr;
    std::unique_ptr<SafeTensorsReader> reader;
    std::unique_ptr<dsl::DslWeightLoader> loader;
    std::unique_ptr<qlora::AdapterMerger> merger;
};

Reloader::Reloader() = default;
Reloader::~Reloader() = default;

Tensor Reloader::reload_if_released(const dsl::DslParamStore& store,
                                    const std::string& name,
                                    const dsl::MappingTable& import_mapping,
                                    const PretrainedConfig& config,
                                    TensorAllocator& allocator,
                                    cudaStream_t stream) {
    if (!released(store, name)) return Tensor{};
    if (!mImpl) {
        auto impl = std::make_unique<Impl>();
        {
            std::lock_guard<std::mutex> lock(sources_mutex());
            auto it = sources().find(&store);
            if (it != sources().end()) impl->source = it->second;
        }
        if (!impl->source.from_file) {
            throw std::runtime_error(std::string(kVar) + " released the BF16 copy of '" + name +
                                     "', and these weights were not imported from a file (init_weights), so export "
                                     "cannot read them back; set " +
                                     kVar + "=bf16 to export them");
        }
        impl->mapping = &import_mapping;
        impl->reader = std::make_unique<SafeTensorsReader>(impl->source.file);
        impl->loader = std::make_unique<dsl::DslWeightLoader>(*impl->reader, import_mapping, config, allocator);
        if (!impl->source.adapter_path.empty()) {
            impl->merger =
                std::make_unique<qlora::AdapterMerger>(impl->source.adapter_path, import_mapping, *impl->reader);
        }
        mImpl = std::move(impl);
    }
    const Tensor& tmpl = store.template_tensor(name);
    std::vector<long> shape(tmpl.Sizes.begin(), tmpl.Sizes.begin() + tmpl.Rank);
    Tensor out =
        allocator.allocate(tmpl.DType, ("fork_frozen_base_reload_" + name).c_str(), EAllocationType::ON_DEVICE, shape);
    try {
        // import_weights' steps for one parameter: load, merge the stacked adapter, nothing else (a released weight
        // is a dense block matmul weight: no TiedTo, no stacked experts, no gate-first halves).
        int layer = -1;
        const dsl::MappingSpec* spec = dsl::internal::find_mapping_spec(import_mapping, name, layer);
        if (spec && (spec->kind == dsl::MappingSpec::Kind::TiedTo || spec->gate_first)) {
            throw std::runtime_error("unexpected mapping kind for a released weight");
        }
        if (!mImpl->loader->load_param(name, out, mImpl->source.allow_cast, false, &tmpl, stream)) {
            throw std::runtime_error("the tensor is missing from " + mImpl->source.file);
        }
        if (mImpl->merger) mImpl->merger->apply(name, out, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } catch (const std::exception& e) {
        allocator.free(out);
        throw std::runtime_error(std::string(kVar) + ": reloading the released weight '" + name +
                                 "' for export: " + e.what());
    }
    return out;
}

}  // namespace surogate_fork::frozen_base

// ---- the conversion -----------------------------------------------------------------------------------------

namespace dsl {

namespace fb = surogate_fork::frozen_base;

void GraphExecutor::fork_frozen_base_convert_at_compile() {
    if (mForkFrozenBaseDone) return;
    if (fb::mode() == fb::Mode::Bf16) {
        mForkFrozenBaseDone = true;
        return;
    }
    const fb::ConvertPoint at = fb::convert_point(/*at_compile=*/true,
                                                  mCompiledForward && mCompiledBackward,
                                                  mPhaseArenas.allocated,
                                                  mWeights.contents_valid());
    if (at != fb::ConvertPoint::AtCompile) {
        if (!mWeights.contents_valid()) {
            std::fprintf(stderr,
                         "[fork frozen base] the weights are not loaded at the first compile: the conversion waits "
                         "for the first forward, where the activation arenas already sit beside the BF16 base\n");
        }
        return;
    }
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const bool capturing =
        cudaStreamIsCapturing(mRunState.MainStream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone;
    fork_frozen_base_convert(capturing);
}

void GraphExecutor::fork_frozen_base_convert(bool in_capture) {
    if (mForkFrozenBaseDone) return;
    const fb::Mode m = fb::mode();
    if (m == fb::Mode::Bf16) {
        mForkFrozenBaseDone = true;
        return;
    }
    const char* when = mPhaseArenas.allocated ? "first forward, beside the arenas" : "first compile, before the arenas";

    // ---- the run's facts
    fb::RunFacts run;
    run.lora = mLoRAConfig && mLoRAConfig->enabled();
    run.qlora = mWeights.qlora_provider() != nullptr;
    for (const auto& name : mWeights.param_names())
        run.qlora = run.qlora || mWeights.is_external(name);
    run.weight_manager = mWeightManager != nullptr;
    const recipes::Recipe* recipe = mOptions.TrainingRecipe.get();
    if (recipe && recipe->uses_fp8_forward() && recipe->uses_fp8_hybrid_backward() && mRunState.has_fp8_forward() &&
        mRunState.has_fp8_hybrid_backward()) {
        run.recipe = fb::Recipe::Fp8Hybrid;
    } else if (recipe && recipe->is_nvfp4_cutlass() && recipe->uses_fp4_forward() && mOptions.fp4_enabled()) {
        run.recipe = fb::Recipe::Nvfp4Cutlass;
    }
    run.fp8_cache_off = mOptions.Fp8WeightCache == RuntimeOptions::Fp8WeightCacheMode::Off &&
                        std::getenv("SUROGATE_ENABLE_FP8_WEIGHT_CACHE") == nullptr;
    run.fp4_transposed_off = std::getenv("SUROGATE_DISABLE_FP4_WEIGHT_CACHE_T") != nullptr;
    run.tiled_mlp = (mCompiledForward && !mCompiledForward->mlp_tile_groups.empty()) ||
                    (mCompiledBackward && !mCompiledBackward->mlp_tile_groups.empty());
    run.capturing = in_capture;
    if (const std::string why = fb::run_refusal(run, m); !why.empty()) {
        throw std::invalid_argument(std::string("SUROGATE_FORK_FROZEN_BASE_STORAGE=") + fb::mode_name(m) + ": " + why +
                                    "; unset it or set bf16");
    }
    if (!mCompiledForward || !mCompiledBackward) {
        throw std::logic_error("SUROGATE_FORK_FROZEN_BASE_STORAGE: the forward and backward graphs are not compiled");
    }

    // ---- every compiled op that names a parameter (the classification is frozen_base_policy.h's)
    std::unordered_map<std::string, fb::ConsumerTally> consumers;
    auto scan = [&](const CompiledGraph& g, bool backward) {
        std::vector<std::pair<std::size_t, std::size_t>> ranges;
        for (const auto& grp : g.mlp_tile_groups)
            ranges.emplace_back(grp.start_op_idx, grp.end_op_idx);
        const std::vector<char> in_tile = fb::tile_mask(g.ops.size(), ranges);
        for (std::size_t i = 0; i < g.ops.size(); ++i) {
            const CompiledOp& op = g.ops[i];
            fb::OpFacts f;
            f.type = op.type == CompiledOpType::Matmul           ? fb::OpFacts::Type::Matmul
                     : op.type == CompiledOpType::MatmulBias     ? fb::OpFacts::Type::MatmulBias
                     : op.type == CompiledOpType::MatmulBackward ? fb::OpFacts::Type::MatmulBackward
                                                                 : fb::OpFacts::Type::Other;
            f.backward_graph = backward;
            f.nt = op.attrs.transpose == EMMTranspose::NT;
            f.allow_quant = op.attrs.allow_quant;
            f.matmul_op = op.attrs.matmul_op.has_value();
            f.in_tile_group = in_tile[i] != 0;
            for (std::size_t k = 0; k < op.inputs.size(); ++k) {
                const std::string& n = op.inputs[k].name;
                if (n.empty() || !mWeights.has(n)) continue;
                fb::tally(consumers[n], fb::consumer_of_input(f, k));
            }
            for (const auto& ref : op.outputs) {
                if (ref.name.empty() || !mWeights.has(ref.name)) continue;
                fb::tally(consumers[ref.name], fb::consumer_of_output(f));
            }
        }
    };
    scan(*mCompiledForward, /*backward=*/false);
    scan(*mCompiledBackward, /*backward=*/true);

    // ---- the weights, in the store's (sorted) order
    const int skip_first = mOptions.RecipeOptions.skip_quant_first_layers;
    const int skip_last = mOptions.RecipeOptions.skip_quant_last_layers;
    const std::byte* arena_lo = mPhaseArenas.persistent_ptr;
    const std::byte* arena_hi = arena_lo ? arena_lo + mPhaseArenas.persistent_bytes : nullptr;
    const cudaStream_t stream = mRunState.MainStream;

    std::size_t free_before = 0, total = 0, free_after = 0;
    if (sinfer::device_mem_get_info(&free_before, &total) != cudaSuccess) (void)cudaGetLastError();

    std::size_t n_released = 0, released_bytes = 0, image_bytes = 0, n_kept = 0, n_failed = 0;
    std::map<std::string, int> kept_reasons;
    for (const auto& name : mWeights.param_names()) {
        if (mWeights.is_trainable(name)) continue;  // LoRA adapters live elsewhere; a trained router stays as is
        fb::WeightFacts w;
        w.trainable = false;
        w.external = mWeights.is_external(name);
        w.storage_alias = mWeights.is_storage_alias(name);
        if (w.external || w.storage_alias) continue;
        Tensor& t = mWeights.get(name);
        w.bf16 = t.DType == ETensorDType::BF16;
        w.rank = t.Rank;
        w.rows = t.Rank >= 1 ? static_cast<long>(t.Sizes[0]) : 0;
        w.cols = t.Rank >= 2 ? static_cast<long>(t.Sizes[1]) : 0;
        int layer = -1;
        const auto op_kind = matmul_op_from_weight(name, layer);
        w.block_matmul = op_kind.has_value() && layer >= 0;
        // dispatch_matmul_backward: disable_frozen_moe_qkv_recipe(qkv, frozen, experts, BF16, ...) is true
        w.moe_qkv = op_kind == modules::MatmulOp::QKV && mConfig.NumExperts > 0;
        w.quant_layer = layer >= 0 && !(skip_first > 0 && layer < skip_first) &&
                        !(skip_last > 0 && layer >= static_cast<int>(mConfig.NumLayers) - skip_last);
        w.router_gate = is_mlp_gate_weight(name);
        w.shared_expert = tensor_role_is_shared_expert_name(name);
        if (auto it = consumers.find(name); it != consumers.end()) {
            w.consumers = it->second.count;
            w.consumers_ok = it->second.ok;
        }
        const auto* p = static_cast<const std::byte*>(static_cast<const void*>(t.Data));
        w.own_allocation = t.Data != nullptr && !(arena_lo && p >= arena_lo && p < arena_hi);
        if (const char* why = fb::ineligible_reason(w, run.recipe)) {
            // Only weights a quantized GEMM could have read count as kept; norms, biases, embeddings are not reported.
            if (w.block_matmul) {
                ++n_kept;
                ++kept_reasons[why];
            }
            continue;
        }

        const fb::Images im = fb::images_for(m, run.recipe, w.rows, w.cols);
        bool ok = true;
        std::size_t new_bytes = 0;
        auto had = [](const auto& cache, const std::string& n) {
            auto it = cache.find(n);
            return it != cache.end() && it->second.initialized;
        };
        if (im.fp8_forward) {
            if (!had(mFP8WeightCache, name)) new_bytes += fb::fp8_image_bytes(w.rows, w.cols);
            ok = ok && get_fp8_cached_weight(name, t, stream) != nullptr;
        }
        if (im.fp8_transposed) {
            if (!had(mFP8WeightCacheT, name)) new_bytes += fb::fp8_image_bytes(w.cols, w.rows);
            ok = ok && get_fp8_cached_weight_transposed(name, t, stream) != nullptr;
        }
        if (im.fp4_forward) {
            if (!had(mFP4WeightCache, name)) new_bytes += fb::fp4_image_bytes(w.rows, w.cols);
            ok = ok && get_fp4_cached_weight(name, t, stream) != nullptr;
        }
        if (im.fp4_transposed) {
            if (!had(mFP4WeightCacheT, name)) new_bytes += fb::fp4_image_bytes(w.cols, w.rows);
            ok = ok && get_fp4_cached_weight_transposed(name, t, stream) != nullptr;
        }
        if (!ok) {
            // The cache code declined an image (a shape or dtype rule of its own): the weight keeps its BF16 copy.
            ++n_failed;
            std::fprintf(stderr, "[fork frozen base] %s: an image was not built, the BF16 copy stays\n", name.c_str());
            continue;
        }
        // The images are written on `stream`; the BF16 storage is freed only once they exist.
        CUDA_CHECK(cudaStreamSynchronize(stream));
        released_bytes += t.bytes();
        image_bytes += new_bytes;
        mRunState.Allocator->free(t);  // clears t.Data: from here on fb::released(mWeights, name) holds
        if (t.Data != nullptr) {
            throw std::logic_error("SUROGATE_FORK_FROZEN_BASE_STORAGE: the allocator did not release '" + name + "'");
        }
        ++n_released;
    }
    if (sinfer::device_mem_get_info(&free_after, &total) != cudaSuccess) (void)cudaGetLastError();

    std::string kept;
    for (const auto& [why, n] : kept_reasons)
        kept += (kept.empty() ? "" : "; ") + std::to_string(n) + " " + why;
    std::fprintf(stderr,
                 "[fork frozen base] %s at the %s: released %zu BF16 weights (%zu MiB), new images %zu MiB; kept "
                 "BF16: %zu block weights%s%s%s, %zu without an image; device free %zu -> %zu MiB\n",
                 fb::mode_name(m),
                 when,
                 n_released,
                 released_bytes >> 20,
                 image_bytes >> 20,
                 n_kept,
                 kept.empty() ? "" : " (",
                 kept.c_str(),
                 kept.empty() ? "" : ")",
                 n_failed,
                 free_before >> 20,
                 free_after >> 20);
    mForkFrozenBaseDone = true;
}

}  // namespace dsl
