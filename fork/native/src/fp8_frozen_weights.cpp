// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Fork ledger T34-T37: the amax store and the image builders of surogate_fork/fp8_frozen_weights.h.

#include "surogate_fork/fp8_frozen_weights.h"
#include "surogate_fork/switch_value.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>

#include "kernels/kernels.h"
#include "runtime/qlora/quantized_tensor.h"
#include "runtime/training/model.h"
#include "utilities/utils.h"

namespace surogate_fork::fp8_frozen {
namespace {

// Unset, empty or "0" is off, "1" is on; any other value ('false', 'off', 'true') throws naming the variable
// (switch_value.h; surogate/_fork/switch_values.py refuses it at start-up).
bool env_on(const char* name) {
    return surogate_fork::switch_value::flag(name, std::getenv(name));
}

constexpr std::size_t kSlabFloats = 1024;

bool capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) != cudaSuccess) {
        (void)cudaGetLastError();
        return true;  // unknown: do not allocate or synchronize
    }
    return status != cudaStreamCaptureStatusNone;
}

/// Device scratch for the first-touch comparison, outside the run-state stack (whose high-water mark the
/// comparison must not raise). Freed after the comparison's synchronize.
struct DeviceScratch {
    void* ptr = nullptr;
    explicit DeviceScratch(std::size_t bytes) {
        if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            ptr = nullptr;
        }
    }
    ~DeviceScratch() {
        if (ptr) (void)cudaFree(ptr);
    }
    DeviceScratch(const DeviceScratch&) = delete;
    DeviceScratch& operator=(const DeviceScratch&) = delete;
};

Tensor fp8_view(void* ptr, int device, long rows, long cols) {
    return Tensor::from_pointer(static_cast<std::byte*>(ptr),
                                device,
                                ETensorDType::FP8_E4M3,
                                std::vector<long>{rows, cols});
}

}  // namespace

const Switches& switches() {
    static const Switches s = [] {
        Switches out;
        out.amax = env_on("SUROGATE_FORK_FP8_FROZEN_AMAX");
        out.tiers = env_on("SUROGATE_FORK_FP8_CACHE_TIERS");
        out.resolve_skip = env_on("SUROGATE_FORK_QLORA_RESOLVE_SKIP");
        out.direct = env_on("SUROGATE_FORK_QLORA_DIRECT_FP8");
        if (out.amax || out.tiers || out.resolve_skip || out.direct) {
            std::fprintf(stderr,
                         "[fork fp8 frozen weights] amax=%d tiers=%d resolve_skip=%d direct=%d\n",
                         out.amax ? 1 : 0,
                         out.tiers ? 1 : 0,
                         out.resolve_skip ? 1 : 0,
                         out.direct ? 1 : 0);
        }
        return out;
    }();
    return s;
}

bool captures_follow_decision() {
    return switches().tiers || env_on("SUROGATE_FORK_FP8_CACHE_STRICT");
}

Store::~Store() {
    if (mStats.entries > 0) {
        std::fprintf(stderr,
                     "[fork fp8 frozen] amax store: %zu weights; direct images checked for %zu, (N,K) matched %zu, "
                     "(K,N) matched %zu\n",
                     mStats.entries,
                     mStats.direct_checked,
                     mStats.direct_ok,
                     mStats.direct_t_ok);
    }
    for (float* slab : mSlabs) {
        (void)cudaFree(slab);
    }
}

const Entry* Store::find(const std::string& name) const {
    auto it = mEntries.find(name);
    return it == mEntries.end() ? nullptr : &it->second;
}

float* Store::take_slot() {
    if (mSlabs.empty() || mSlabUsed == kSlabFloats) {
        void* p = nullptr;
        if (cudaMalloc(&p, kSlabFloats * sizeof(float)) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        mSlabs.push_back(static_cast<float*>(p));
        mSlabUsed = 0;
    }
    return mSlabs.back() + mSlabUsed++;
}

const Entry* Store::prepare(const std::string& name,
                            const Tensor& weight,
                            const qlora::QuantizedTensor* storage,
                            const cudaDeviceProp& dp,
                            cudaStream_t stream) {
    if (const Entry* e = find(name)) return e;
    if (!weight.Data || weight.DType != ETensorDType::BF16 || weight.Rank != 2) return nullptr;
    if (capturing(stream)) return nullptr;
    float* slot = take_slot();
    if (!slot) return nullptr;

    Entry entry;
    entry.amax = slot;
    const long rows = weight.Sizes[0];
    const long cols = weight.Sizes[1];
    const long n = rows * cols;
    // The kernel the recipe runs on every call (fp8_hybrid_recipe.cpp): the same value at every touch.
    abs_max(entry.amax, weight, n, dp, stream);

    if (storage && storage->M == rows && storage->K == cols &&
        (direct_supported(*storage, false) || direct_supported(*storage, true))) {
        // Compare the direct images with the images of the path they replace, on this very weight.
        DeviceScratch ref(static_cast<std::size_t>(n));
        DeviceScratch dir(static_cast<std::size_t>(n));
        DeviceScratch small(64 + 2 * sizeof(unsigned long long));
        if (ref.ptr && dir.ptr && small.ptr) {
            auto* scales = static_cast<float*>(small.ptr);  // [0..3] reference, [4..7] direct (scale at [1], [5])
            auto* counters = reinterpret_cast<unsigned long long*>(static_cast<std::byte*>(small.ptr) + 64);
            CUDA_CHECK(cudaMemsetAsync(small.ptr, 0, 64 + 2 * sizeof(unsigned long long), stream));
            const bool pow2 = fp8_power_of_two_scales();
            float host_scales[16] = {};
            unsigned long long host_counts[2] = {~0ull, ~0ull};
            bool checked[2] = {false, false};
            for (int t = 0; t < 2; ++t) {
                const bool transposed = t == 1;
                if (!direct_supported(*storage, transposed)) continue;
                Tensor ref_img = transposed ? fp8_view(ref.ptr, weight.Device, cols, rows)
                                            : fp8_view(ref.ptr, weight.Device, rows, cols);
                if (transposed) {
                    quantize_and_transpose_with_abs_max(ref_img,
                                                        scales + 1 + 8 * t,
                                                        weight,
                                                        entry.amax,
                                                        static_cast<int>(rows),
                                                        static_cast<int>(cols),
                                                        dp,
                                                        stream);
                } else {
                    quantize_with_abs_max(ref_img, scales + 1 + 8 * t, weight, entry.amax, n, dp, stream);
                }
                launch_direct(*storage,
                              static_cast<std::uint8_t*>(dir.ptr),
                              scales + 5 + 8 * t,
                              entry.amax,
                              transposed,
                              pow2,
                              dp,
                              stream);
                launch_count_diff(static_cast<const std::uint8_t*>(ref.ptr),
                                  static_cast<const std::uint8_t*>(dir.ptr),
                                  n,
                                  counters + t,
                                  stream);
                checked[t] = true;
                if (t == 0) {
                    // The second pass reuses both buffers: wait for this comparison first.
                    CUDA_CHECK(
                        cudaMemcpyAsync(host_counts, counters, sizeof(host_counts), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(host_scales, scales, 8 * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(host_counts + 1,
                                       counters + 1,
                                       sizeof(unsigned long long),
                                       cudaMemcpyDeviceToHost,
                                       stream));
            CUDA_CHECK(cudaMemcpyAsync(host_scales + 8, scales + 8, 8 * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            ++mStats.direct_checked;
            for (int t = 0; t < 2; ++t) {
                if (!checked[t]) continue;
                const bool same_scale =
                    std::memcmp(&host_scales[1 + 8 * t], &host_scales[5 + 8 * t], sizeof(float)) == 0;
                const bool ok = host_counts[t] == 0 && same_scale;
                (t == 0 ? entry.direct_ok : entry.direct_t_ok) = ok;
                if (!ok) {
                    std::fprintf(stderr,
                                 "[fork fp8 direct] %s %s: %llu of %ld bytes differ from the dequantize path%s; "
                                 "this weight keeps the dequantize path\n",
                                 name.c_str(),
                                 t == 0 ? "(N,K)" : "(K,N)",
                                 host_counts[t],
                                 n,
                                 same_scale ? "" : " (scale differs)");
                }
            }
            mStats.direct_ok += entry.direct_ok ? 1 : 0;
            mStats.direct_t_ok += entry.direct_t_ok ? 1 : 0;
        } else {
            std::fprintf(stderr,
                         "[fork fp8 direct] %s: no device memory for the first-touch comparison; "
                         "this weight keeps the dequantize path\n",
                         name.c_str());
        }
    }
    ++mStats.entries;
    auto [it, inserted] = mEntries.emplace(name, entry);
    (void)inserted;
    return &it->second;
}

ScopedTemps::~ScopedTemps() {
    for (int i = mCount - 1; i >= 0; --i) {
        try {
            mRs.temp_free(mTemps[static_cast<std::size_t>(i)]);
        } catch (const std::exception&) {
            // Unwinding past a failed recipe call: the stack is restored at the layer checkpoint.
        }
    }
}

Tensor& ScopedTemps::alloc(ETensorDType dtype, const std::vector<long>& shape, const char* name) {
    if (mCount >= static_cast<int>(mTemps.size())) {
        throw std::logic_error("fp8_frozen::ScopedTemps: more than four temporaries");
    }
    Tensor& t = mTemps[static_cast<std::size_t>(mCount)];
    t = mRs.temp_alloc(dtype, shape, name);
    ++mCount;
    return t;
}

namespace {
Tensor* image_with_stats(ScopedTemps& temps, long rows, long cols, const char* name) {
    Tensor& img = temps.alloc(ETensorDType::FP8_E4M3, {rows, cols}, name);
    Tensor& stats = temps.alloc(ETensorDType::FP32, {Tensor::STATS_FLOATS}, "fork_fp8_frozen_stats");
    img.Stats = stats.get<float>();
    return &img;
}
}  // namespace

const Tensor* amax_image(ScopedTemps& temps,
                         const Entry& entry,
                         const Tensor& weight,
                         bool transposed,
                         const cudaDeviceProp& dp,
                         cudaStream_t stream) {
    if (!entry.amax || !weight.Data || weight.DType != ETensorDType::BF16 || weight.Rank != 2) return nullptr;
    const long rows = weight.Sizes[0];
    const long cols = weight.Sizes[1];
    if (transposed && (rows % 8 != 0 || cols % 8 != 0)) return nullptr;
    Tensor* img = image_with_stats(temps,
                                   transposed ? cols : rows,
                                   transposed ? rows : cols,
                                   transposed ? "fork_fp8_frozen_wt" : "fork_fp8_frozen_w");
    if (transposed) {
        quantize_and_transpose_with_abs_max(*img,
                                            img->scale(),
                                            weight,
                                            entry.amax,
                                            static_cast<int>(rows),
                                            static_cast<int>(cols),
                                            dp,
                                            stream);
    } else {
        quantize_with_abs_max(*img, img->scale(), weight, entry.amax, rows * cols, dp, stream);
    }
    return img;
}

const Tensor* direct_image(ScopedTemps& temps,
                           const Entry& entry,
                           const qlora::QuantizedTensor& storage,
                           bool transposed,
                           const cudaDeviceProp& dp,
                           cudaStream_t stream) {
    if (!entry.amax || !(transposed ? entry.direct_t_ok : entry.direct_ok)) return nullptr;
    if (!direct_supported(storage, transposed)) return nullptr;
    const long rows = storage.M;
    const long cols = storage.K;
    Tensor* img = image_with_stats(temps,
                                   transposed ? cols : rows,
                                   transposed ? rows : cols,
                                   transposed ? "fork_fp8_direct_wt" : "fork_fp8_direct_w");
    launch_direct(storage,
                  reinterpret_cast<std::uint8_t*>(img->Data),
                  img->scale(),
                  entry.amax,
                  transposed,
                  fp8_power_of_two_scales(),
                  dp,
                  stream);
    return img;
}

}  // namespace surogate_fork::fp8_frozen
