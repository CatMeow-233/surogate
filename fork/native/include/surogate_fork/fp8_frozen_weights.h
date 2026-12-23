// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// FP8 operands of frozen weights in fp8-hybrid matmuls (fork ledger T34-T37, roadmap train-native items 8 and 10).
// The decisions are in fp8_frozen_policy.h; this header holds the per-weight state and the image builders.
//
//   T34 SUROGATE_FORK_FP8_FROZEN_AMAX=1     cache each frozen weight's amax (one float); quantize with it instead of
//                                           running abs_max per call, and write the dgrad image transposed in one
//                                           fused kernel instead of quantize + transpose + scale copy.
//   T35 SUROGATE_FORK_FP8_CACHE_TIERS=1     Auto FP8 weight cache: when the forward + W^T caches do not fit, cache
//                                           what fits (forward images first); the dgrad uses a forward image when
//                                           its W^T image is not cached. (graph_executor_weight_cache.cpp, matmul.cpp)
//   T36 SUROGATE_FORK_QLORA_RESOLVE_SKIP=1  a QLoRA weight is not dequantized when its FP8 image is cached.
//   T37 SUROGATE_FORK_QLORA_DIRECT_FP8=1    a QLoRA weight without a cached image is converted from its storage
//                                           format (FP8 per-block, BnB NF4) straight to E4M3 with its cached amax.
//
// Every switch is read once per process; unset or "0" keeps upstream's path. All four produce the bytes and the
// scale of upstream's on-the-fly path: a frozen weight never changes during a run, so its amax is the same at
// every touch, and every image source runs the same per-element conversion (T37 checks this on the card at first
// touch and falls back per weight). The amax of a weight is computed at its first eager touch; a matmul that is
// being captured before that keeps upstream's path for that weight in the captured graph.
//
// Validity: the same rule as upstream's quantize-once FP8 weight cache, which is never invalidated either: weights
// that are not trainable keep their values for the whole run (LoRA/QLoRA bases, frozen heads).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>

#include "surogate_fork/fp8_frozen_policy.h"
#include "utilities/tensor.h"

class IRunState;
namespace qlora {
struct QuantizedTensor;
}  // namespace qlora

namespace surogate_fork::fp8_frozen {

/// The process-wide switches (environment, read once).
const Switches& switches();

/// Whether GraphExecutor's own graph captures (the evaluation forward, training that fell back to executor graphs)
/// prime the FP8 block images only when fp8_weight_cache_enabled() says so. Upstream primes all of them there
/// whatever was decided, so a run without the cache gets it at the first evaluation. True with T35's tiers (the plan
/// is a decision about free memory) or with SUROGATE_FORK_FP8_CACHE_STRICT=1, which the T93 and T100 planners set
/// before they probe: the probes only train, and the memory they leave free does not cover those images. Otherwise
/// false, upstream's captures.
bool captures_follow_decision();

/// Per-weight state of the amax store.
struct Entry {
    float* amax = nullptr;     ///< device float: abs_max of the BF16 weight, written once
    bool direct_ok = false;    ///< T37: the direct (N,K) image matched the dequantize-then-quantize image
    bool direct_t_ok = false;  ///< T37: the direct (K,N) image matched the dequantize-then-quantize-transpose image
};

/// Counters of a Store, printed once to stderr when it is destroyed (see Store::~Store).
struct StoreStats {
    std::size_t entries = 0;
    std::size_t direct_checked = 0;
    std::size_t direct_ok = 0;
    std::size_t direct_t_ok = 0;
};

/// One per CompiledExecutor. Device memory: one float per frozen weight touched (slabs of 1024 floats).
class Store {
public:
    Store() = default;
    ~Store();
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    [[nodiscard]] const Entry* find(const std::string& name) const;

    /// First touch of `name`: computes the amax of the BF16 `weight` into a persistent slot; with `storage` (T37)
    /// also builds both direct images and compares them byte for byte (and the scale) with the images of the
    /// dequantize-then-quantize path, synchronizing `stream` once. Returns nullptr without recording anything
    /// while `stream` is capturing, or when a device allocation fails.
    const Entry* prepare(const std::string& name,
                         const Tensor& weight,
                         const qlora::QuantizedTensor* storage,
                         const cudaDeviceProp& dp,
                         cudaStream_t stream);

private:
    float* take_slot();
    std::unordered_map<std::string, Entry> mEntries;
    std::vector<float*> mSlabs;
    std::size_t mSlabUsed = 0;
    StoreStats mStats;
};

/// Run-state stack temporaries of one matmul, freed in reverse order when the scope ends (after the recipe call,
/// whose own temporaries are freed by then). At most four per scope.
class ScopedTemps {
public:
    explicit ScopedTemps(IRunState& rs)
        : mRs(rs) {
    }
    ~ScopedTemps();
    ScopedTemps(const ScopedTemps&) = delete;
    ScopedTemps& operator=(const ScopedTemps&) = delete;
    Tensor& alloc(ETensorDType dtype, const std::vector<long>& shape, const char* name);
    /// Whether `t` is one of this scope's temporaries (an image the caller must not keep past the scope).
    [[nodiscard]] bool owns(const Tensor* t) const {
        for (int i = 0; i < mCount; ++i) {
            if (t == &mTemps[static_cast<std::size_t>(i)]) return true;
        }
        return false;
    }

private:
    IRunState& mRs;
    std::array<Tensor, 4> mTemps{};
    int mCount = 0;
};

/// An E4M3 image in `temps`: (rows, cols) when !transposed, else (cols, rows) of the (rows, cols) weight; Stats set,
/// scale() holds the inverse scale the recipe passes to cuBLASLt. nullptr when it cannot be built here.
const Tensor* amax_image(ScopedTemps& temps,
                         const Entry& entry,
                         const Tensor& weight,
                         bool transposed,
                         const cudaDeviceProp& dp,
                         cudaStream_t stream);
const Tensor* direct_image(ScopedTemps& temps,
                           const Entry& entry,
                           const qlora::QuantizedTensor& storage,
                           bool transposed,
                           const cudaDeviceProp& dp,
                           cudaStream_t stream);

// ---- direct kernels (fork/native/src/fp8_frozen_direct.cu) ----------------------------------------------------

/// Formats with a direct kernel: FP8_PER_BLOCK (block 64/128/256) and BNB_NF4 (power-of-two block, with or
/// without double quantization), resident on the device; transposed needs rows and cols multiples of 8.
bool direct_supported(const qlora::QuantizedTensor& storage, bool transposed);

/// Writes the E4M3 image of `storage` scaled from `amax` into `out` ((M,K) or (K,M)) and 1/scale into `scale_out`.
void launch_direct(const qlora::QuantizedTensor& storage,
                   std::uint8_t* out,
                   float* scale_out,
                   const float* amax,
                   bool transposed,
                   bool pow2,
                   const cudaDeviceProp& dp,
                   cudaStream_t stream);

/// Adds the number of positions where a and b differ to *counter.
void launch_count_diff(const std::uint8_t* a,
                       const std::uint8_t* b,
                       long n,
                       unsigned long long* counter,
                       cudaStream_t stream);

}  // namespace surogate_fork::fp8_frozen
