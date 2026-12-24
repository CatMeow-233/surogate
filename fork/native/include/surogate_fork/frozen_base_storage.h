// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Resident quantized frozen base (fork ledger T113, T114; roadmap train-native item 16): the runtime side. The
// decisions are in frozen_base_policy.h; this header is what the upstream call sites use, each with one line:
//
//   dsl_param_store.cpp      defer_storage() in the constructor: a candidate frozen block weight gets no storage.
//   graph_executor.cpp       params_stay_out_of_arena() keeps the parameters in their own allocations (a slab
//                            cannot be freed in part); GraphExecutor::fork_frozen_base_convert_at_compile() at the
//                            first compile, before the phase arenas, gives the ineligible candidates their storage and
//                            leaves the eligible ones released (or, weights already written, builds their images and
//                            frees the BF16 storage); fork_frozen_base_convert() at the first forward when the compile
//                            hook did not run (defined in frozen_base_storage.cpp).
//   graph_executor.h         those two, fork_frozen_base_converted() and fork_frozen_base_fill() (the images of one
//                            released weight from a transient buffer).
//   dsl_param_store.h        contents_valid(): whether the weights are written at the first compile.
//   graph_executor_weight_cache.cpp  the FP8 priming loops skip released weights (their images exist, or are left
//                            out on purpose by the lean mode).
//   matmul.cpp               require_forward_served / require_dgrad_served before the recipe call, require_bf16 on the
//                            BF16 GEMMs, lean_dgrad_reads_forward_image for the lean dgrad.
//   dsl_model_weights.cpp    before_fill and a Filler in import_weights and init_weights, refuse_shared_base in
//                            shared_base_weights, reload_if_released in export_weights.
//
// A released weight is a local parameter of the DslParamStore (not external, not a tied alias) whose tensor has no
// data while the mode is not bf16: under this mode the persistent arena never takes the parameters, so only
// defer_storage and the conversion leave Data empty.

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "runtime/dsl/mapping_spec.h"
#include "surogate_fork/frozen_base_policy.h"
#include "utilities/tensor.h"

struct PretrainedConfig;
class TensorAllocator;
namespace dsl {
class DslParamStore;
class GraphExecutor;
}  // namespace dsl
namespace modules {
struct MatmulContext;
}  // namespace modules

namespace surogate_fork::frozen_base {

/// SUROGATE_FORK_FROZEN_BASE_STORAGE, parsed once per process (an invalid value throws at the first read).
Mode mode();

/// Whether the parameters stay out of the persistent arena (any mode but bf16).
bool params_stay_out_of_arena();

/// Whether `name` is a local parameter of `store` whose BF16 storage was released.
bool released(const dsl::DslParamStore& store, const std::string& name);

/// Throws std::runtime_error naming the weight and `reader` when `name` is released.
void require_bf16(const dsl::DslParamStore& store, const std::string& name, const char* reader);

/// dispatch_matmul, right before mRecipe->forward_matmul(ctx): throws when `name` is released and no image serves
/// the call (the recipe would read ctx.weight).
void require_forward_served(const dsl::DslParamStore& store,
                            const std::string& name,
                            const modules::MatmulContext& ctx,
                            bool nvfp4_cutlass);

/// dispatch_matmul_backward, right before mRecipe->backward_matmul(ctx).
void require_dgrad_served(const dsl::DslParamStore& store,
                          const std::string& name,
                          const modules::MatmulContext& ctx,
                          bool nvfp4_cutlass);

/// T114: the dgrad of a released weight without a W^T image reads its forward image (which the recipe transposes).
bool lean_dgrad_reads_forward_image(const dsl::DslParamStore& store, const std::string& name);

/// DslParamStore's constructor: true (and `out` an empty tensor of that shape on the current device) when the
/// parameter is created without storage (frozen_base_policy.h deferred_at_construction); false in mode bf16. A
/// deferral also erases the export source recorded for `store`'s address (before_fill), which a destroyed store
/// at the same address may have left.
bool defer_storage(const dsl::DslParamStore& store,
                   const std::string& name,
                   ETensorDType dtype,
                   const std::vector<long>& shape,
                   bool frozen_base,
                   Tensor& out);

/// import_weights (file_name non-null) and init_weights (nullptr): records where the base comes from, for export's
/// reload (a later fill of the same store replaces it).
void before_fill(const dsl::DslParamStore& store,
                 const std::string* file_name,
                 bool allow_cast,
                 const std::string& adapter_path);

/// import_weights and init_weights, one per call: target() gives the tensor to write a parameter into. For a
/// released weight of a converted executor (fill_target Transient) that is a transient BF16 buffer of its shape;
/// the next target() or finish() builds the weight's images from it (GraphExecutor::fork_frozen_base_fill) and
/// frees it, so one buffer exists at a time. A released weight without a converted executor gets its storage back
/// (Allocate). If the cache code declines an image, the buffer becomes the weight's storage. The destructor frees
/// a buffer left by an exception; the weights not yet filled stay released and without images, and a forward
/// throws (GraphExecutor::fork_frozen_base_convert, the store's fill is pending) until a fill completes.
class Filler {
public:
    Filler(dsl::DslParamStore& store, dsl::GraphExecutor* executor, TensorAllocator& allocator, cudaStream_t stream);
    ~Filler();
    Filler(const Filler&) = delete;
    Filler& operator=(const Filler&) = delete;

    Tensor& target(const std::string& name, Tensor& param);
    /// Builds the images of the last buffer and prints one line when weights went through buffers.
    void finish(const char* what);

private:
    void complete();

    dsl::DslParamStore& mStore;
    dsl::GraphExecutor* mExecutor;
    TensorAllocator& mAllocator;
    cudaStream_t mStream;
    std::string mPending;
    Tensor mBuffer;
    std::size_t mFilled = 0, mBufferBytes = 0, mLargestBuffer = 0, mImageBytes = 0, mDeclined = 0, mRestored = 0;
    std::size_t mFreeBefore = 0;
};

/// shared_base_weights (GRPO's in-process server reads the trainer's BF16 base): refused in any mode but bf16 (the
/// eligible weights have no BF16 storage from the store's construction on).
void refuse_shared_base();

/// export_weights: the BF16 values of a released weight, read again from the file it was imported from (and merged
/// with the stacked adapter as import did), into a fresh device tensor the caller frees. An empty Tensor when `name`
/// is not released. Throws when the store's weights did not come from a file (init_weights).
class Reloader {
public:
    Reloader();
    ~Reloader();
    Reloader(const Reloader&) = delete;
    Reloader& operator=(const Reloader&) = delete;

    Tensor reload_if_released(const dsl::DslParamStore& store,
                              const std::string& name,
                              const dsl::MappingTable& import_mapping,
                              const PretrainedConfig& config,
                              TensorAllocator& allocator,
                              cudaStream_t stream);

private:
    struct Impl;
    std::unique_ptr<Impl> mImpl;
};

}  // namespace surogate_fork::frozen_base
