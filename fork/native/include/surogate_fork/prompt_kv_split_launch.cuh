// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host side of the prompt attention KV split (ledger T142): the switch, the per-stream workspace, the combine kernel
// and the launch. The rule and the device helpers are in surogate_fork/prompt_kv_split.h. Included only by
// csrc/src/serve/ops/launcher/gqa_attention_prefill.cu, whose e4m3 Q K^T launch hands a dense, unwindowed launch to
// try_launch() before upstream's own; try_launch() returns false (and launches nothing) whenever the split declines.

#pragma once

#include "surogate_fork/prompt_kv_split.h"

#include "core/engine_context.h"
#include "ops/kernel/func_attribute.cuh"
#include "ops/linear/plane_storage.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>

namespace surogate_fork::prompt_kv_split {

namespace detail {

// One workspace a stream: launches on one stream are ordered, launches on two streams never share one. States live as
// long as the engine context (DevicePlaneStates waits for the device before it frees them), so a graph that captured
// a workspace's address never outlives it.
struct Workspaces {
    std::mutex mutex;
    std::map<cudaStream_t, std::unique_ptr<sinfer::DeviceArena>> by_stream;
};

inline bool capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) != cudaSuccess) {
        (void)cudaGetLastError();
        return true;
    }
    return status != cudaStreamCaptureStatusNone;
}

/// `stream`'s workspace, allocated at its first call outside a capture; under a capture only an existing one.
/// nullptr with `why` (a Decline) when there is none.
inline float* stream_workspace(cudaStream_t stream, int& why) {
    auto& state = sinfer::ops::engine_slot<sinfer::ops::detail::DevicePlaneStates<Workspaces>>().current();
    const std::lock_guard<std::mutex> lock(state.mutex);
    const auto found = state.by_stream.find(stream);
    if (found != state.by_stream.end()) {
        why = kDeclineAlloc;
        return found->second ? static_cast<float*>(found->second->base()) : nullptr;
    }
    if (capturing(stream)) {
        why = kDeclineCapture;
        return nullptr;
    }
    if (static_cast<int>(state.by_stream.size()) >= kMaxStreams) {
        why = kDeclineStreams;
        return nullptr;
    }
    auto& buffer = state.by_stream[stream];
    buffer = sinfer::ops::detail::try_plane_storage(kWorkspaceBytes);
    why = kDeclineAlloc;
    return buffer ? static_cast<float*>(buffer->base()) : nullptr;
}

/// Resident CTAs of `kernel` a SM at 128 threads and `bytes` of dynamic shared memory, and the SM count, on the
/// current device; cached per (device, kernel). {0, 0} when the device cannot be queried.
template <class Kernel>
std::pair<int, int> residency(Kernel* kernel, int threads, int bytes) {
    static std::mutex mutex;
    static std::map<std::tuple<int, const void*>, std::pair<int, int>> known;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void)cudaGetLastError();
        return {0, 0};
    }
    const std::lock_guard<std::mutex> lock(mutex);
    const auto key = std::make_tuple(device, reinterpret_cast<const void*>(kernel));
    if (const auto found = known.find(key); found != known.end()) {
        return found->second;
    }
    int per_sm = 0, sms = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, threads, bytes) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
        (void)cudaGetLastError();
        per_sm = 0;
        sms = 0;
    }
    known[key] = {per_sm, sms};
    return {per_sm, sms};
}

}  // namespace detail

/// Merges the pieces of a live split into the output rows below the chunk's valid tokens; returns at once when the
/// replay's history does not split (piece 0 wrote the output then). One CTA of HeadDim / 2 threads a
/// (token, head), two columns a thread.
template <int HeadDim, typename Metadata>
__global__ void __launch_bounds__(HeadDim / 2) combine_kernel(Args args, const std::int32_t* __restrict__ positions,
                                                               Metadata metadata, int width, int block_keys,
                                                               __nv_bfloat16* __restrict__ out) {
    const int token = static_cast<int>(blockIdx.x);
    const int q_head = static_cast<int>(blockIdx.y);
    const int q_heads = static_cast<int>(gridDim.y);
    if (!live(positions[0], width, args.splits, block_keys) || token >= metadata.valid_tokens(width)) {
        return;
    }
    float w[kMaxSplits];
    const float sum = merge_weights(&args.ml[ml_index(0, token, q_head, width, q_heads)],
                                    static_cast<std::int64_t>(width) * q_heads * 2, args.splits, w);
    const float inverse = sum > 0.0f ? 1.0f / sum : 0.0f;
    const int d = 2 * static_cast<int>(threadIdx.x);
    float x = 0.0f, y = 0.0f;
    for (int s = 0; s < args.splits; ++s) {
        if (w[s] != 0.0f) {
            const float2 v =
                *reinterpret_cast<const float2*>(&args.acc[acc_index(s, token, q_head, d, width, q_heads, HeadDim)]);
            x = fmaf(w[s], v.x, x);
            y = fmaf(w[s], v.y, y);
        }
    }
    *reinterpret_cast<__nv_bfloat162*>(&out[(static_cast<std::int64_t>(token) * q_heads + q_head) * HeadDim + d]) =
        __floats2bfloat162_rn(x * inverse, y * inverse);
}

/// Runs a launch of `grid` (query tiles, query heads, 1) as a split: `split_kernel` on (tiles, heads, splits) with the
/// kernel arguments `kernel_args...` and the workspace appended, then the combine. False, launching nothing, when the
/// switch is off, the launch is not `eligible` (the caller's sliding window or image block), the stream holds no
/// workspace, the split kernel's residency differs from `unsplit_kernel`'s (the
/// wave rule assumes one), or the rule keeps one piece. The caller passes only dense (not QSA) launches. Each decline
/// other than the switch, the eligibility and the rule is counted and printed once by reason (note_decline); the
/// first split grid enqueued eagerly and the first captured each print kLaunchedFormat (note_launched: the host's
/// choice, not the device's, which splits only a long enough history).
template <int HeadDim, int BlockKeys, typename Metadata, typename SplitKernel, typename UnsplitKernel,
          typename... KernelArgs>
bool try_launch(SplitKernel* split_kernel, UnsplitKernel* unsplit_kernel, dim3 grid, int threads, int bytes,
                cudaStream_t stream, bool eligible, const std::int32_t* positions, Metadata metadata,
                __nv_bfloat16* out, int width, KernelArgs... kernel_args) {
    const int requested = mode();
    if (requested == kOff || !eligible || grid.z != 1 || width <= 0) {
        return false;
    }
    // Every eligible eager launch makes sure its stream holds the workspace, whatever its shape, so a graph captured
    // after an eager chunk on the stream (the serve engine's warm-up) splits the shapes the rule splits.
    int why = kDeclineCount;
    float* base = detail::stream_workspace(stream, why);
    if (base == nullptr) {
        note_decline(why);
        return false;
    }
    const int q_heads = static_cast<int>(grid.y);
    if (sinfer::ops::set_func_attribute_per_device(split_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   bytes) != cudaSuccess ||
        sinfer::ops::set_func_attribute_per_device(split_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                   cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
        (void)cudaGetLastError();
        note_decline(kDeclineAttribute);
        return false;
    }
    const auto [split_per_sm, sms] = detail::residency(split_kernel, threads, bytes);
    const auto [unsplit_per_sm, unused] = detail::residency(unsplit_kernel, threads, bytes);
    (void)unused;
    if (split_per_sm <= 0 || split_per_sm != unsplit_per_sm) {
        note_decline(kDeclineResidency);
        return false;
    }
    const long long tiles = static_cast<long long>(grid.x) * grid.y;
    const long long slots = static_cast<long long>(split_per_sm) * sms;
    const int splits = choose_splits(requested, tiles, slots, width, q_heads, HeadDim);
    if (splits < 2) {
        return false;
    }
    Args args;
    args.acc = base;
    args.ml = base + static_cast<std::size_t>(splits) * width * q_heads * HeadDim;
    args.splits = splits;
    split_kernel<<<dim3(grid.x, grid.y, static_cast<unsigned>(splits)), threads, bytes, stream>>>(kernel_args...,
                                                                                                  args);
    combine_kernel<HeadDim, Metadata>
        <<<dim3(static_cast<unsigned>(width), grid.y), HeadDim / 2, 0, stream>>>(args, positions, metadata, width,
                                                                                 BlockKeys, out);
    split_launches.fetch_add(1, std::memory_order_relaxed);
    note_launched(detail::capturing(stream), splits, tiles, slots);
    return true;
}

}  // namespace surogate_fork::prompt_kv_split
