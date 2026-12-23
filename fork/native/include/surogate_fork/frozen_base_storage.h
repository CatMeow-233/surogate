// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Resident quantized frozen base (fork ledger T113, T114; roadmap train-native item 16): the runtime side. The
// decisions are in frozen_base_policy.h; this header is what the upstream call sites use, each with one line:
//
//   graph_executor.cpp       params_stay_out_of_arena() keeps the parameters in their own allocations (a slab
//                            cannot be freed in part); GraphExecutor::fork_frozen_base_convert_at_compile() at the
//                            first compile, before the phase arenas (fork_frozen_base_convert() at the first forward
//                            when the weights were loaded later), builds the images and frees the BF16 storage
//                            (defined in frozen_base_storage.cpp).
//   dsl_param_store.h        contents_valid(): whether the weights are loaded at the first compile.
//   graph_executor_weight_cache.cpp  the FP8 priming loops skip released weights (their images exist, or are left
//                            out on purpose by the lean mode).
//   matmul.cpp               require_forward_served / require_dgrad_served before the recipe call, require_bf16 on the
//                            BF16 GEMMs, lean_dgrad_reads_forward_image for the lean dgrad.
//   dsl_model_weights.cpp    before_fill in import_weights and init_weights, refuse_shared_base in
//                            shared_base_weights, reload_if_released in export_weights.
//
// A released weight is a local parameter of the DslParamStore (not external, not a tied alias) whose tensor has no
// data while the mode is not bf16: the store binds every local parameter to storage at construction and the import
// writes into it; under this mode the persistent arena never takes the parameters, so nothing else clears Data.

#pragma once

#include <memory>
#include <string>

#include <cuda_runtime.h>

#include "runtime/dsl/mapping_spec.h"
#include "surogate_fork/frozen_base_policy.h"
#include "utilities/tensor.h"

struct PretrainedConfig;
class TensorAllocator;
namespace dsl {
class DslParamStore;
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

/// import_weights (file_name non-null) and init_weights (nullptr): refuses when a weight of `store` is released (it
/// has no storage to write into), and records where the base comes from for export's reload.
void before_fill(const dsl::DslParamStore& store,
                 const std::string* file_name,
                 bool allow_cast,
                 const std::string& adapter_path);

/// shared_base_weights (GRPO's in-process server reads the trainer's BF16 base): refused in any mode but bf16, also
/// before the conversion, since the server would keep pointers to storage the conversion frees.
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
