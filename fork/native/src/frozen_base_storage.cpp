// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Fork ledger T113, T114 (roadmap train-native item 16): the runtime side of the resident quantized frozen base.
// The decisions are the pure functions of surogate_fork/frozen_base_policy.h; this file reads their inputs from the
// executor, the parameter store and the model, and does the work in the trainer's order of calls: defer_storage
// (the store's constructor) leaves the candidates without storage; GraphExecutor::fork_frozen_base_convert_at_compile
// (the first compile, before the phase arenas) gives the ineligible ones their storage and leaves the eligible ones
// released; the Filler (import_weights, init_weights) writes each released weight into one transient buffer and
// GraphExecutor::fork_frozen_base_fill builds its images with the executor's own cache functions (the bytes
// upstream's priming writes) before the buffer is freed. The guards throw where a released weight's BF16 bytes
// would be read; the Reloader reads a released weight back from the file it was imported from.

#include "surogate_fork/frozen_base_storage.h"
#include "surogate_fork/moe_fp8_bs_gemm.h"         // T151: T112's switch and kernel check
#include "surogate_fork/moe_fp8_dgrad.h"           // T151: the stacked experts' branch
#include "surogate_fork/moe_fp8_dgrad_dispatch.h"  // T151: the expert images

#include <algorithm>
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
#include "recipes/capability_predicates.h"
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

/// Where a store's weights came from (before_fill), for the export reload. Keyed by the store's address: the
/// constructor of a store that defers a weight (defer_storage) erases the entry, so an entry a destroyed store left
/// at the same address is gone before the new store has a released weight, and every fill rewrites it. A store
/// exported before any fill then finds no source and export throws instead of reading another trainer's file.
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

/// Stores whose released weights have no images yet: set by the first compile when it leaves weights released before
/// they are written, and by a fill that starts writing them; cleared when a fill completes. A forward then throws
/// instead of letting a priming loop quantize a weight that has no storage (fill_pending).
std::unordered_map<const void*, bool>& unfilled() {
    static std::unordered_map<const void*, bool> u;
    return u;
}

void set_unfilled(const dsl::DslParamStore& store, bool value) {
    std::lock_guard<std::mutex> lock(sources_mutex());
    unfilled()[&store] = value;
}

bool fill_pending(const dsl::DslParamStore& store) {
    std::lock_guard<std::mutex> lock(sources_mutex());
    auto it = unfilled().find(&store);
    return it != unfilled().end() && it->second;
}

/// Fork ledger T151: the expert release's run-wide facts that need no executor (expert parallelism, rollout parity
/// and the device's kernel image are added at the conversion).
surogate_fork::moe_fp8_dgrad::ReleaseRun expert_release_run() {
    namespace md = surogate_fork::moe_fp8_dgrad;
    md::ReleaseRun r;
    r.mode = md::mode();
    r.frozen_base_on = mode() != Mode::Bf16;
    r.expert_gemm_fp8 = surogate_fork::moe_fp8::selected() == surogate_fork::moe_fp8::ExpertGemm::Fp8Bs;
    const char* cache = std::getenv("SUROGATE_FP8_MOE_WEIGHT_CACHE");
    r.moe_cache_env = cache != nullptr && std::string(cache) != "0";
    return r;
}

bool expert_gate_up_or_down(const std::string& name) {
    return dsl::tensor_role_is_expert_gate_up_name(name) || dsl::tensor_role_is_expert_down_name(name);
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
    // A released weight is written through the Filler (a transient buffer, its images built again), so a second
    // fill of the store is supported; only the record of the source changes.
    Source s;
    s.from_file = file_name != nullptr;
    if (file_name) s.file = *file_name;
    s.allow_cast = allow_cast;
    s.adapter_path = adapter_path;
    std::lock_guard<std::mutex> lock(sources_mutex());
    sources()[&store] = std::move(s);
}

bool defer_storage(const dsl::DslParamStore& store,
                   const std::string& name,
                   ETensorDType dtype,
                   const std::vector<long>& shape,
                   bool frozen_base,
                   Tensor& out) {
    if (mode() == Mode::Bf16 || !frozen_base) return false;
    int layer = -1;
    const auto op_kind = dsl::matmul_op_from_weight(name, layer);
    const bool dense = deferred_at_construction(mode(),
                                                frozen_base,
                                                /*local=*/true,
                                                dtype == ETensorDType::BF16,
                                                static_cast<int>(shape.size()),
                                                op_kind.has_value() && layer >= 0,
                                                dsl::is_mlp_gate_weight(name),
                                                dsl::tensor_role_is_shared_expert_name(name));
    // T151: a frozen stacked gate_up/down expert weight under SUROGATE_FORK_MOE_FP8_DGRAD=release
    const bool expert = !dense && surogate_fork::moe_fp8_dgrad::deferred_at_construction(
                                      expert_release_run(),
                                      frozen_base,
                                      /*local=*/true,
                                      dtype == ETensorDType::BF16,
                                      static_cast<int>(shape.size()),
                                      expert_gate_up_or_down(name),
                                      dsl::tensor_role_is_shared_expert_name(name));
    if (!dense && !expert) return false;
    {
        // a new store at this address: what a destroyed one recorded is not where these weights come from
        std::lock_guard<std::mutex> lock(sources_mutex());
        sources().erase(&store);
    }
    out = Tensor::empty(dtype, shape);
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void)cudaGetLastError();
        device = 0;
    }
    out.Device = device;  // as TensorAllocator::allocate would set it; Data stays empty
    return true;
}

// ---- the fill -------------------------------------------------------------------------------------------------

Filler::Filler(dsl::DslParamStore& store, dsl::GraphExecutor* executor, TensorAllocator& allocator, cudaStream_t stream)
    : mStore(store), mExecutor(executor), mAllocator(allocator), mStream(stream) {
    if (mode() == Mode::Bf16) return;
    std::size_t total = 0;
    if (sinfer::device_mem_get_info(&mFreeBefore, &total) != cudaSuccess) (void)cudaGetLastError();
}

Filler::~Filler() {
    // An exception between target() and complete(): the buffer goes, the weight stays released without images.
    if (mBuffer.Data) {
        try {
            mAllocator.free(mBuffer);
        } catch (...) {
        }
    }
}

Tensor& Filler::target(const std::string& name, Tensor& param) {
    complete();
    if (mode() == Mode::Bf16 || !released(mStore, name)) return param;
    const bool converted = mExecutor != nullptr && mExecutor->fork_frozen_base_converted();
    const std::vector<long> shape(param.Sizes.begin(), param.Sizes.begin() + param.Rank);
    switch (fill_target(/*released=*/true, converted)) {
        case FillTarget::Transient: {
            if (mFilled == 0 && mDeclined == 0) set_unfilled(mStore, true);  // until finish(): a fill in progress
            mBuffer = mAllocator.allocate(param.DType,
                                          ("fork_frozen_base_fill_" + name).c_str(),
                                          EAllocationType::ON_DEVICE,
                                          shape);
            mPending = name;
            mBufferBytes += mBuffer.bytes();
            mLargestBuffer = std::max(mLargestBuffer, mBuffer.bytes());
            return mBuffer;
        }
        case FillTarget::Allocate: {
            // No converted executor (written before the first compile): the weight takes its storage back, and the
            // first compile converts it from there (convert_point AtCompile).
            float* stats = param.Stats;
            param = mAllocator.allocate(param.DType, name.c_str(), EAllocationType::ON_DEVICE, shape);
            param.Stats = stats;
            ++mRestored;
            return param;
        }
        case FillTarget::Param: break;
    }
    return param;
}

void Filler::complete() {
    if (mPending.empty()) return;
    const std::string name = std::move(mPending);
    mPending.clear();
    // the writes (loader, adapter merge, init kernels) were issued on mStream
    CUDA_CHECK(cudaStreamSynchronize(mStream));
    const bool ok = mExecutor->fork_frozen_base_fill(name, mBuffer, &mImageBytes);  // throws: ~Filler frees
    if (ok) {
        mAllocator.free(mBuffer);
        ++mFilled;
        return;
    }
    // The cache code declined an image (a shape or dtype rule of its own): the buffer is the weight's BF16 storage.
    Tensor& param = mStore.get(name);
    float* stats = param.Stats;
    param = mBuffer;
    param.Stats = stats;
    mBuffer = Tensor{};
    ++mDeclined;
    std::fprintf(stderr, "[fork frozen base] %s: an image was not built, the BF16 copy stays\n", name.c_str());
}

void Filler::finish(const char* what) {
    if (mode() == Mode::Bf16) return;
    complete();
    set_unfilled(mStore, false);  // every parameter was written
    if (mFilled == 0 && mDeclined == 0 && mRestored == 0) return;
    std::size_t free_after = 0, total = 0;
    if (sinfer::device_mem_get_info(&free_after, &total) != cudaSuccess) (void)cudaGetLastError();
    std::fprintf(stderr,
                 "[fork frozen base] %s: images of %zu released weights built from one transient BF16 buffer at a "
                 "time (largest %zu MiB, %zu MiB in all), new images %zu MiB; %zu kept their buffer as BF16 (an "
                 "image declined), %zu took their storage back (no converted executor); device free %zu -> %zu MiB\n",
                 what,
                 mFilled,
                 mLargestBuffer >> 20,
                 mBufferBytes >> 20,
                 mImageBytes >> 20,
                 mDeclined,
                 mRestored,
                 mFreeBefore >> 20,
                 free_after >> 20);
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
                                     "', and these weights were not imported from a file (init_weights, or no "
                                     "import_weights yet), so export cannot read them back; set " +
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
        // import_weights' steps for one parameter: load (a stacked expert weight with the adapter merged expert by
        // expert, T151), merge the adapter, and the gate-first experts' halves into the runtime's order (export swaps
        // them back, as it does for a resident weight). A dense released weight has no TiedTo and no gate-first halves.
        int layer = -1;
        const dsl::MappingSpec* spec = dsl::internal::find_mapping_spec(import_mapping, name, layer);
        const bool stacked = tmpl.Rank == 3;
        if (spec && (spec->kind == dsl::MappingSpec::Kind::TiedTo || (spec->gate_first && !stacked))) {
            throw std::runtime_error("unexpected mapping kind for a released weight");
        }
        dsl::DslWeightLoader::ExpertLoadedCallback on_expert_loaded;
        if (mImpl->merger && stacked) {
            on_expert_loaded = [&](int expert_idx, Tensor& expert) {
                mImpl->merger->apply_expert(name, expert_idx, expert, stream);
            };
        }
        if (!mImpl->loader->load_param(name, out, mImpl->source.allow_cast, false, &tmpl, stream, on_expert_loaded)) {
            throw std::runtime_error("the tensor is missing from " + mImpl->source.file);
        }
        if (mImpl->merger) mImpl->merger->apply(name, out, stream);
        if (spec && spec->gate_first) dsl::swap_expert_gate_up_halves(out, stream);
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

namespace {

/// The quantized path the run's recipe gives frozen weights (frozen_base_policy.h Recipe).
fb::Recipe run_recipe(const recipes::Recipe* recipe, bool fp8_forward, bool fp8_hybrid_backward, bool fp4_enabled) {
    if (recipe && recipe->uses_fp8_forward() && recipe->uses_fp8_hybrid_backward() && fp8_forward &&
        fp8_hybrid_backward) {
        return fb::Recipe::Fp8Hybrid;
    }
    if (recipe && recipe->is_nvfp4_cutlass() && recipe->uses_fp4_forward() && fp4_enabled) {
        return fb::Recipe::Nvfp4Cutlass;
    }
    return fb::Recipe::Other;
}

}  // namespace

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
    if (at != fb::ConvertPoint::AtCompile && at != fb::ConvertPoint::ReleaseBeforeFill) return;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const bool capturing =
        cudaStreamIsCapturing(mRunState.MainStream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone;
    fork_frozen_base_convert(capturing);
}

bool GraphExecutor::fork_frozen_base_converted() const {
    return mForkFrozenBaseDone && fb::mode() != fb::Mode::Bf16;
}

bool GraphExecutor::fork_frozen_base_fill(const std::string& name, Tensor& bf16, std::size_t* new_image_bytes) {
    if (bf16.Rank == 3) {
        // T151: a stacked expert weight's forward image (T112 reads it) and W^T image (the FP8 dgrad), in the MoE
        // FP8 cache the ops attach; built again into the same buffers by a second fill.
        namespace md = surogate_fork::moe_fp8_dgrad;
        const int e = static_cast<int>(bf16.Sizes[0]), n = static_cast<int>(bf16.Sizes[1]),
                  k = static_cast<int>(bf16.Sizes[2]);
        std::size_t new_bytes = 0;
        auto entry = [&](const std::string& key, int rows, int cols) -> MoEFP8WeightCacheEntry& {
            auto it = mMoEFP8WeightCache.find(key);
            if (it == mMoEFP8WeightCache.end()) {
                MoEFP8WeightCacheEntry x{};
                x.weights_e4m3 = mRunState.Allocator->allocate(ETensorDType::FP8_E4M3,
                                                               ("fp8_moe_cache_" + key).c_str(),
                                                               EAllocationType::ON_DEVICE,
                                                               {e, rows, cols});
                x.weight_amax = mRunState.Allocator->allocate(ETensorDType::FP32,
                                                              ("fp8_moe_cache_" + key + "_amax").c_str(),
                                                              EAllocationType::ON_DEVICE,
                                                              {e});
                x.weight_scales = mRunState.Allocator->allocate(ETensorDType::FP32,
                                                                ("fp8_moe_cache_" + key + "_scales").c_str(),
                                                                EAllocationType::ON_DEVICE,
                                                                {e});
                it = mMoEFP8WeightCache.emplace(key, std::move(x)).first;
                new_bytes += md::image_bytes(e, rows, cols);
            }
            it->second.initialized = false;
            return it->second;
        };
        MoEFP8WeightCacheEntry& fwd = entry(name, n, k);
        MoEFP8WeightCacheEntry& wt = entry(md::transposed_key(name), k, n);
        const cudaStream_t stream = mRunState.MainStream;
        md::fill_forward_image(bf16.get<nv_bfloat16>(),
                               e,
                               n,
                               k,
                               fwd.weights_e4m3.Data,
                               fwd.weight_amax.get<float>(),
                               fwd.weight_scales.get<float>(),
                               mRunState.DeviceProp,
                               stream);
        md::build_transposed_image(fwd.weights_e4m3.Data,
                                   fwd.weight_amax.get<float>(),
                                   fwd.weight_scales.get<float>(),
                                   e,
                                   n,
                                   k,
                                   wt.weights_e4m3.Data,
                                   wt.weight_amax.get<float>(),
                                   wt.weight_scales.get<float>(),
                                   stream);
        // the caller frees `bf16` only once both images exist
        CUDA_CHECK(cudaStreamSynchronize(mRunState.MainStream));
        fwd.initialized = true;
        wt.initialized = true;
        if (new_image_bytes) *new_image_bytes += new_bytes;
        return true;
    }
    const fb::Recipe recipe = run_recipe(mOptions.TrainingRecipe.get(),
                                         mRunState.has_fp8_forward(),
                                         mRunState.has_fp8_hybrid_backward(),
                                         mOptions.fp4_enabled());
    const long rows = bf16.Rank >= 1 ? static_cast<long>(bf16.Sizes[0]) : 0;
    const long cols = bf16.Rank >= 2 ? static_cast<long>(bf16.Sizes[1]) : 0;
    const fb::Images im = fb::images_for(fb::mode(), recipe, rows, cols);
    const cudaStream_t stream = mRunState.MainStream;
    // A second fill (another import_weights or init_weights) writes new values: the images are built again, into
    // the buffers they already have (pointers a captured graph holds stay valid).
    auto reset = [&] {
        if (auto it = mFP8WeightCache.find(name); it != mFP8WeightCache.end()) it->second.initialized = false;
        if (auto it = mFP8WeightCacheT.find(name); it != mFP8WeightCacheT.end()) it->second.initialized = false;
        if (auto it = mFP4WeightCache.find(name); it != mFP4WeightCache.end()) it->second.initialized = false;
        if (auto it = mFP4WeightCacheT.find(name); it != mFP4WeightCacheT.end()) it->second.initialized = false;
    };
    std::size_t new_bytes = 0;
    bool ok = true;
    reset();
    try {
        if (im.fp8_forward) {
            if (!mFP8WeightCache.count(name)) new_bytes += fb::fp8_image_bytes(rows, cols);
            ok = ok && get_fp8_cached_weight(name, bf16, stream) != nullptr;
        }
        if (im.fp8_transposed) {
            if (!mFP8WeightCacheT.count(name)) new_bytes += fb::fp8_image_bytes(cols, rows);
            ok = ok && get_fp8_cached_weight_transposed(name, bf16, stream) != nullptr;
        }
        if (im.fp4_forward) {
            if (!mFP4WeightCache.count(name)) new_bytes += fb::fp4_image_bytes(rows, cols);
            ok = ok && get_fp4_cached_weight(name, bf16, stream) != nullptr;
        }
        if (im.fp4_transposed) {
            if (!mFP4WeightCacheT.count(name)) new_bytes += fb::fp4_image_bytes(cols, rows);
            ok = ok && get_fp4_cached_weight_transposed(name, bf16, stream) != nullptr;
        }
        // The images are written on `stream`; the caller frees `bf16` only once they exist.
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } catch (...) {
        reset();  // no half-built image is read as built
        throw;
    }
    if (new_image_bytes) *new_image_bytes += new_bytes;
    return ok;
}

void GraphExecutor::fork_frozen_base_convert(bool in_capture) {
    if (mForkFrozenBaseDone) {
        if (fb::mode() != fb::Mode::Bf16 && fb::fill_pending(mWeights)) {
            throw std::runtime_error(std::string("SUROGATE_FORK_FROZEN_BASE_STORAGE=") + fb::mode_name(fb::mode()) +
                                     ": the released frozen weights have no images yet (import_weights or "
                                     "init_weights did not run, or did not complete: run it again)");
        }
        return;
    }
    const fb::Mode m = fb::mode();
    if (m == fb::Mode::Bf16) {
        // T151: without the frozen base storage the release cannot act; its line, since the one below is not reached
        if (surogate_fork::moe_fp8_dgrad::mode() == surogate_fork::moe_fp8_dgrad::Mode::Release) {
            surogate_fork::moe_fp8_dgrad::ReleaseRun expert_run = fb::expert_release_run();
            expert_run.expert_parallel = mOptions.EPSize > 1;
            expert_run.rollout_parity = mOptions.rollout_parity();
            const char* why = surogate_fork::moe_fp8_dgrad::release_refusal(expert_run);
            std::fprintf(stderr,
                         "[fork T151] release cannot act: %s; the BF16 experts stay (the FP8 dgrad still runs where "
                         "it can)\n",
                         why ? why : "the frozen base storage is bf16");
        }
        mForkFrozenBaseDone = true;
        return;
    }
    const char* when = mPhaseArenas.allocated ? "first forward, beside the arenas" : "first compile, before the arenas";
    const bool written = mWeights.contents_valid();

    // ---- the run's facts
    fb::RunFacts run;
    run.lora = mLoRAConfig && mLoRAConfig->enabled();
    run.qlora = mWeights.qlora_provider() != nullptr;
    for (const auto& name : mWeights.param_names())
        run.qlora = run.qlora || mWeights.is_external(name);
    run.weight_manager = mWeightManager != nullptr;
    run.recipe = run_recipe(mOptions.TrainingRecipe.get(),
                            mRunState.has_fp8_forward(),
                            mRunState.has_fp8_hybrid_backward(),
                            mOptions.fp4_enabled());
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

    // ---- every compiled op that names a parameter (the classification is frozen_base_policy.h's; T151's for the
    // stacked experts is moe_fp8_dgrad.h's)
    namespace md = surogate_fork::moe_fp8_dgrad;
    std::unordered_map<std::string, fb::ConsumerTally> consumers;
    std::unordered_map<std::string, fb::ConsumerTally> expert_consumers;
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
            const md::OpKind kind = op.type == CompiledOpType::MoEGroupedGemmGateUp           ? md::OpKind::GateUpForward
                                    : op.type == CompiledOpType::MoEGroupedGemmDown           ? md::OpKind::DownForward
                                    : op.type == CompiledOpType::MoEGroupedGemmGateUpBackward ? md::OpKind::GateUpBackward
                                    : op.type == CompiledOpType::MoEGroupedGemmDownBackward   ? md::OpKind::DownBackward
                                                                                              : md::OpKind::Other;
            const bool fp8_grouped = recipes::descriptor_allows_moe_fp8_grouped(op.moe_caps);
            for (std::size_t k = 0; k < op.inputs.size(); ++k) {
                const std::string& n = op.inputs[k].name;
                if (n.empty() || !mWeights.has(n)) continue;
                fb::tally(consumers[n], fb::consumer_of_input(f, k));
                fb::ConsumerTally& et = expert_consumers[n];
                ++et.count;
                et.ok = et.ok && md::consumer_ok(kind, k, fp8_grouped);
            }
            for (const auto& ref : op.outputs) {
                if (ref.name.empty() || !mWeights.has(ref.name)) continue;
                fb::tally(consumers[ref.name], fb::consumer_of_output(f));
                fb::ConsumerTally& et = expert_consumers[ref.name];
                ++et.count;
                et.ok = false;  // an op writes it
            }
        }
    };
    scan(*mCompiledForward, /*backward=*/false);
    scan(*mCompiledBackward, /*backward=*/true);

    // ---- the weights, in the store's order
    const int skip_first = mOptions.RecipeOptions.skip_quant_first_layers;
    const int skip_last = mOptions.RecipeOptions.skip_quant_last_layers;
    const std::byte* arena_lo = mPhaseArenas.persistent_ptr;
    const std::byte* arena_hi = arena_lo ? arena_lo + mPhaseArenas.persistent_bytes : nullptr;

    std::size_t free_before = 0, total = 0, free_after = 0;
    if (sinfer::device_mem_get_info(&free_before, &total) != cudaSuccess) (void)cudaGetLastError();

    // T151: the experts' run-wide facts (release_refusal), asked once
    md::ReleaseRun expert_run = fb::expert_release_run();
    expert_run.expert_parallel = mOptions.EPSize > 1;
    expert_run.rollout_parity = mOptions.rollout_parity();
    const char* expert_refusal = md::release_refusal(expert_run);
    if (expert_refusal == nullptr && mConfig.NumLocalExperts > 0) {
        expert_run.kernels = surogate_fork::moe_fp8::grouped_scratch_bytes(mConfig.NumLocalExperts) > 0;
        expert_refusal = md::release_refusal(expert_run);
    }
    std::size_t n_experts_released = 0, experts_released_bytes = 0, experts_image_bytes = 0;
    std::map<std::string, int> experts_kept;

    std::size_t n_released = 0, released_bytes = 0, image_bytes = 0, n_kept = 0, n_failed = 0;
    std::size_t n_unwritten = 0, n_allocated = 0, allocated_bytes = 0;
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
        const bool has_storage = t.Data != nullptr;
        const auto* p = static_cast<const std::byte*>(static_cast<const void*>(t.Data));
        // storage deferred at construction is the store's own (no arena takes the parameters under the switch)
        w.own_allocation = !has_storage || !(arena_lo && p >= arena_lo && p < arena_hi);
        const char* why = fb::ineligible_reason(w, run.recipe);
        const bool stacked = t.Rank == 3;
        if (stacked) {
            // T151: a stacked expert weight takes moe_fp8_dgrad.h's rules instead
            md::ExpertWeight x;
            x.bf16 = w.bf16;
            x.rank = t.Rank;
            x.experts = static_cast<long>(t.Sizes[0]);
            x.n = static_cast<long>(t.Sizes[1]);
            x.k = static_cast<long>(t.Sizes[2]);
            x.model_experts = mConfig.NumLocalExperts;
            x.gate_up_or_down = fb::expert_gate_up_or_down(name);
            x.shared_expert = w.shared_expert;
            if (auto it = expert_consumers.find(name); it != expert_consumers.end()) {
                x.consumers = it->second.count;
                x.consumers_ok = it->second.ok;
            }
            x.own_allocation = w.own_allocation;
            why = x.gate_up_or_down ? (expert_refusal ? expert_refusal : md::expert_ineligible_reason(x))
                                    : "not a routed gate_up/down expert weight";
            if (why != nullptr && x.gate_up_or_down) ++experts_kept[why];
        }
        const std::size_t image_bytes_before = image_bytes;
        switch (fb::compile_action(why == nullptr, has_storage, written)) {
            case fb::CompileAction::Keep:
            case fb::CompileAction::Allocate: {
                if (!has_storage) {
                    // deferred at construction (defer_storage) but not eligible: its storage now, before the
                    // arenas, while no weight has been written
                    std::vector<long> shape(t.Sizes.begin(), t.Sizes.begin() + t.Rank);
                    float* stats = t.Stats;
                    t = mRunState.Allocator->allocate(t.DType, name.c_str(), EAllocationType::ON_DEVICE, shape);
                    t.Stats = stats;
                    ++n_allocated;
                    allocated_bytes += t.bytes();
                }
                // Only weights a quantized GEMM could have read count as kept; norms, biases, embeddings are not
                // reported.
                if (w.block_matmul) {
                    ++n_kept;
                    ++kept_reasons[why ? why : "written while it had no storage"];
                }
                continue;
            }
            case fb::CompileAction::BuildAndFree: {
                if (!fork_frozen_base_fill(name, t, &image_bytes)) {
                    // The cache code declined an image (a shape or dtype rule of its own): the BF16 copy stays.
                    ++n_failed;
                    std::fprintf(stderr,
                                 "[fork frozen base] %s: an image was not built, the BF16 copy stays\n",
                                 name.c_str());
                    continue;
                }
                released_bytes += t.bytes();
                mRunState.Allocator->free(t);  // clears t.Data: from here on fb::released(mWeights, name) holds
                break;
            }
            case fb::CompileAction::Free: {
                released_bytes += t.bytes();
                ++n_unwritten;
                mRunState.Allocator->free(t);
                break;
            }
            case fb::CompileAction::StayReleased: {
                released_bytes += t.bytes();
                ++n_unwritten;
                break;
            }
        }
        if (t.Data != nullptr) {
            throw std::logic_error("SUROGATE_FORK_FROZEN_BASE_STORAGE: the allocator did not release '" + name + "'");
        }
        ++n_released;
        if (stacked) {
            ++n_experts_released;
            experts_released_bytes += t.bytes();
            experts_image_bytes += image_bytes - image_bytes_before;
        }
    }
    if (sinfer::device_mem_get_info(&free_after, &total) != cudaSuccess) (void)cudaGetLastError();

    std::string kept;
    for (const auto& [why, n] : kept_reasons)
        kept += (kept.empty() ? "" : "; ") + std::to_string(n) + " " + why;
    std::string unwritten;
    if (n_unwritten > 0) {
        unwritten = ", " + std::to_string(n_unwritten) +
                    " of them not yet written (no BF16 storage from the store's construction on; their images are "
                    "built when import_weights or init_weights writes them)";
    }
    std::fprintf(stderr,
                 "[fork frozen base] %s at the %s: released %zu BF16 weights (%zu MiB)%s, new images %zu MiB; kept "
                 "BF16: %zu block weights%s%s%s (%zu given their storage now, %zu MiB), %zu without an image; device "
                 "free %zu -> %zu MiB\n",
                 fb::mode_name(m),
                 when,
                 n_released,
                 released_bytes >> 20,
                 unwritten.c_str(),
                 image_bytes >> 20,
                 n_kept,
                 kept.empty() ? "" : " (",
                 kept.c_str(),
                 kept.empty() ? "" : ")",
                 n_allocated,
                 allocated_bytes >> 20,
                 n_failed,
                 free_before >> 20,
                 free_after >> 20);
    if (md::mode() == md::Mode::Release) {
        // T151: one line when the release acts, one when it cannot
        std::string kept_experts;
        std::size_t n_experts_kept = 0;
        for (const auto& [why, n] : experts_kept) {
            kept_experts += (kept_experts.empty() ? "" : "; ") + std::to_string(n) + " " + why;
            n_experts_kept += static_cast<std::size_t>(n);
        }
        if (n_experts_released > 0) {
            std::fprintf(stderr,
                         "[fork T151] release: %zu stacked expert weights without BF16 (%zu MiB), FP8 forward and W^T "
                         "images %zu MiB%s; kept BF16: %zu%s%s%s\n",
                         n_experts_released,
                         experts_released_bytes >> 20,
                         experts_image_bytes >> 20,
                         n_unwritten > 0 ? " (or built when the weights are written)" : "",
                         n_experts_kept,
                         kept_experts.empty() ? "" : " (",
                         kept_experts.c_str(),
                         kept_experts.empty() ? "" : ")");
        } else {
            std::fprintf(stderr,
                         "[fork T151] release cannot act: %s; the BF16 experts stay (the FP8 dgrad still runs where "
                         "it can)\n",
                         expert_refusal ? expert_refusal
                                        : (kept_experts.empty() ? "no stacked expert weight" : kept_experts.c_str()));
        }
    }
    // a forward before the fill throws; also replaces what a destroyed store at the same address left
    fb::set_unfilled(mWeights, n_unwritten > 0);
    mForkFrozenBaseDone = true;
}

}  // namespace dsl
