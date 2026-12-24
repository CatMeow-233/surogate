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

bool takes(int tokens, int n, int k, int sm_count, cudaStream_t stream) {
    const Mode m = mode();
    if (m == Mode::Off || !takes_shape(m, tokens, n, k, sm_count)) {
        return false;
    }
    // A captured call keeps upstream's kernel: the workspace is allocated outside captures, and a call's kernel
    // must not depend on whether an earlier eager call happened to allocate it.
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &capturing) == cudaSuccess && capturing == cudaStreamCaptureStatusNone;
}

namespace {

// One workspace a stream: calls on one stream are ordered (CUTLASS zeroes the flags with a memset on that stream
// before each launch), calls on two streams never share one. States live as long as the engine context
// (DevicePlaneStates waits for the device before it frees them).
struct DeviceWorkspaces {
    std::mutex mutex;
    std::map<cudaStream_t, std::unique_ptr<sinfer::DeviceArena>> by_stream;
};

}  // namespace

void* workspace(std::size_t bytes, cudaStream_t stream) {
    if (bytes > kWorkspaceBytes) {
        return nullptr;
    }
    auto& state = sinfer::ops::engine_slot<sinfer::ops::detail::DevicePlaneStates<DeviceWorkspaces>>().current();
    const std::lock_guard<std::mutex> lock(state.mutex);
    const auto found = state.by_stream.find(stream);
    if (found != state.by_stream.end()) {
        return found->second ? found->second->base() : nullptr;
    }
    if (static_cast<int>(state.by_stream.size()) >= kMaxStreams) {
        return nullptr;
    }
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &capturing) != cudaSuccess || capturing != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    auto& buffer = state.by_stream[stream];
    buffer = sinfer::ops::detail::try_plane_storage(kWorkspaceBytes);
    return buffer ? buffer->base() : nullptr;
}

}  // namespace surogate_fork::fp8bs_streamk

namespace sinfer::ops::detail::fp8_block::sm120 {

bool launch_wide_streamk(const Operands& o, bool residual, bool force) {
    if (force) {
        return residual ? launch_blockwise<WideStreamK<true, true>>(o) : launch_blockwise<WideStreamK<false, true>>(o);
    }
    return residual ? launch_blockwise<WideStreamK<true, false>>(o) : launch_blockwise<WideStreamK<false, false>>(o);
}

}  // namespace sinfer::ops::detail::fp8_block::sm120
