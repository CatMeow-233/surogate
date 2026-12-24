// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// T141: the stream-K twin of the sm_12x block-scaled FP8 GEMM's 128-token tile (surogate_fork/fp8bs_streamk.h has
// the switch, the rule and why; surogate_fork/fp8bs_streamk_kernel.cuh the kernel definition). This unit holds the
// switch's reader, the per-stream workspaces and the launch.
//
// Joins sinfer_fp8_block_sm120, the archive built for the sm_12x targets only (fork/native/cmake/fork_native.cmake);
// a build without them links upstream's stub, which never reaches the hook.

#include "surogate_fork/fp8bs_streamk_kernel.cuh"

#include "core/engine_context.h"
#include "ops/linear/plane_storage.h"
#include "surogate_fork/fp8bs_streamk_launch.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace surogate_fork::fp8bs_streamk {

Mode mode() {
    static const Mode parsed = [] {
        const char* raw = std::getenv(kSwitch);
        const Mode m = parse(raw);
        if (m == Mode::Invalid) {
            throw std::invalid_argument(std::string(kSwitch) + "=" + raw +
                                        ": expected unset, empty, 0, 1 (CUTLASS's heuristic) or force");
        }
        if (m != Mode::Off) {
            std::fprintf(stderr, kLogFormat, name(m), kWorkspaceBytes >> 20);
        }
        return m;
    }();
    return parsed;
}

namespace {

// Prints kDeclineFormat the first time `why` keeps a call off the twin.
void report(Decline why, int tokens, int n, int k) {
    static std::atomic<unsigned> printed{0};
    if (first_decline(printed.fetch_or(1u << static_cast<int>(why), std::memory_order_relaxed), why)) {
        std::fprintf(stderr, kDeclineFormat, reason(why), tokens, n, k);
    }
}

// One workspace a stream: calls on one stream are ordered (CUTLASS zeroes the flags with a memset on that stream
// before each launch, recorded as a memset node when the call is captured), calls on two streams never share one.
// States live as long as the engine context (DevicePlaneStates waits for the device before it frees them), so a
// graph that captured a workspace's address never outlives it; the serve engine replays every graph on the stream
// it captured it on.
struct DeviceWorkspaces {
    std::mutex mutex;
    std::map<cudaStream_t, std::unique_ptr<sinfer::DeviceArena>> by_stream;
};

bool capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &status) != cudaSuccess || status != cudaStreamCaptureStatusNone;
}

// `stream`'s workspace, allocated here at the first call outside a capture; under a capture only an existing one.
// A refusal is reported (once a reason) with the shape of the call that met it: a failed allocation whatever the
// shape (the stream keeps upstream's kernel for good), a capture or the stream cap only when `split` holds, as a
// call the twin would not split keeps upstream's kernel with or without a workspace.
sinfer::DeviceArena* stream_workspace(cudaStream_t stream, bool split, int tokens, int n, int k) {
    auto& state = sinfer::ops::engine_slot<sinfer::ops::detail::DevicePlaneStates<DeviceWorkspaces>>().current();
    const std::lock_guard<std::mutex> lock(state.mutex);
    const auto found = state.by_stream.find(stream);
    const bool held = found != state.by_stream.end();
    const bool capture = !held && capturing(stream);
    switch (workspace_step(held, capture, static_cast<int>(state.by_stream.size()))) {
        case WorkspaceStep::Use: return found->second.get();  // null after a failed allocation, reported then
        case WorkspaceStep::Decline:
            if (split) {
                report(capture ? Decline::Capture : Decline::Streams, tokens, n, k);
            }
            return nullptr;
        case WorkspaceStep::Allocate: break;
    }
    auto& buffer = state.by_stream[stream];
    buffer = sinfer::ops::detail::try_plane_storage(kWorkspaceBytes);
    if (buffer == nullptr) {
        report(Decline::Allocation, tokens, n, k);
    }
    return buffer.get();
}

}  // namespace

bool takes(int tokens, int n, int k, int sm_count, cudaStream_t stream) {
    const Mode m = mode();
    if (!asks_workspace(m, tokens)) {
        return false;
    }
    // Every Wide call of at least kMinTokens tokens outside a capture makes sure its stream holds the workspace,
    // whether or not this shape splits; a captured call runs the twin when its stream holds one. The serve engine
    // runs an eager prompt chunk (warm_prefill) on the stream before it captures the prefill buckets, so the captured
    // prompt GEMMs, the lazily captured mixed rounds and their eager fallbacks all run the same kernel for a shape.
    // A capture on a stream that never ran such a call eagerly keeps upstream's kernel; it prints a decline line only
    // when the shape splits, so the line names a call that should have run the twin.
    const bool split = takes_shape(m, tokens, n, k, sm_count);
    return stream_workspace(stream, split, tokens, n, k) != nullptr && split;
}

void* workspace(std::size_t bytes, cudaStream_t stream) {
    if (bytes > kWorkspaceBytes) {
        return nullptr;
    }
    // takes() made sure of the stream's workspace for this call and reported a refusal; a bytes refusal above is
    // reported as Decline::Twin by launch_wide_streamk.
    sinfer::DeviceArena* buffer = stream_workspace(stream, false, 0, 0, 0);
    return buffer != nullptr ? buffer->base() : nullptr;
}

}  // namespace surogate_fork::fp8bs_streamk

namespace sinfer::ops::detail::fp8_block::sm120 {

bool launch_wide_streamk(const Operands& o, bool residual, bool force) {
    bool ran = false;
    if (force) {
        ran = residual ? launch_blockwise<WideStreamK<true, true>>(o) : launch_blockwise<WideStreamK<false, true>>(o);
    } else {
        ran = residual ? launch_blockwise<WideStreamK<true, false>>(o) : launch_blockwise<WideStreamK<false, false>>(o);
    }
    if (ran) {
        surogate_fork::fp8bs_streamk::twin_launches.fetch_add(1, std::memory_order_relaxed);
    } else {
        surogate_fork::fp8bs_streamk::report(surogate_fork::fp8bs_streamk::Decline::Twin, o.tokens, o.n, o.k);
    }
    return ran;
}

}  // namespace sinfer::ops::detail::fp8_block::sm120
