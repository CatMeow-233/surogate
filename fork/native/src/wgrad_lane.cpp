// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Fork ledger T147: the lanes of the weight-gradient half of a matmul backward (SUROGATE_FORK_BWD_WGRAD_STREAM=1).
// The protocol is in surogate_fork/wgrad_lane.h (host-tested); this file owns the CUDA objects.

#include "surogate_fork/wgrad_lane_runtime.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <unordered_map>

#include <cuda_runtime.h>

#include "runtime/training/model.h"
#include "utilities/allocator.h"
#include "utilities/utils.h"

namespace surogate_fork::wgrad_lane {
namespace {

std::mutex g_mutex;
std::unordered_map<cudaStream_t, std::unique_ptr<Lane>> g_lanes;  // keyed by the run state's main stream
std::atomic<int> g_count{0};  // lanes alive: the switch-off path of find() is one atomic load

}  // namespace

bool enabled() {
    static const bool on = parse_switch(std::getenv(kVar));
    return on;
}

void attach_lane(IRunState& rs) {
    if (!rs.MainStream) {
        throw std::logic_error("wgrad_lane::attach_lane: the run state has no main stream yet");
    }
    auto lane = std::make_unique<Lane>();
    CUDA_CHECK(cudaStreamCreateWithFlags(&lane->side, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&lane->fork, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&lane->join, cudaEventDisableTiming));
    // The same size as upstream's workspace: the heuristics' max-workspace preference and the autotune key match.
    lane->workspace = rs.Allocator->allocate(ETensorDType::BYTE, "fork_wgrad_lane_ws",
                                             {static_cast<long>(rs.CuBlasWorkspace.bytes())});
    std::lock_guard<std::mutex> lock(g_mutex);
    auto [it, inserted] = g_lanes.emplace(rs.MainStream, std::move(lane));
    if (!inserted) {
        throw std::logic_error("wgrad_lane::attach_lane: this main stream has a lane already");
    }
    g_count.fetch_add(1, std::memory_order_release);
}

void attach(IRunState& rs) {
    if (!enabled()) return;
    attach_lane(rs);
    static std::once_flag logged;
    std::call_once(logged, [&] {
        std::fprintf(stderr,
                     "[fork T147] %s=1: weight gradients of the BF16 and FP8-hybrid matmul backward on a second "
                     "stream beside dgrad; second cuBLASLt workspace %zu MiB per run state\n",
                     kVar,
                     static_cast<std::size_t>(rs.CuBlasWorkspace.bytes()) >> 20);
    });
}

void detach(cudaStream_t main) noexcept {
    if (g_count.load(std::memory_order_acquire) == 0) return;
    std::unique_ptr<Lane> lane;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_lanes.find(main);
        if (it == g_lanes.end()) return;
        lane = std::move(it->second);
        g_lanes.erase(it);
        g_count.fetch_sub(1, std::memory_order_release);
    }
    // The workspace belongs to the run state's allocator, which frees it after this.
    (void)cudaStreamSynchronize(lane->side);
    (void)cudaEventDestroy(lane->fork);
    (void)cudaEventDestroy(lane->join);
    (void)cudaStreamDestroy(lane->side);
}

Lane* CudaApi::find(cudaStream_t main) {
    if (g_count.load(std::memory_order_acquire) == 0) return nullptr;
    std::lock_guard<std::mutex> lock(g_mutex);
    auto it = g_lanes.find(main);
    return it == g_lanes.end() ? nullptr : it->second.get();
}

void CudaApi::record(cudaEvent_t event, cudaStream_t stream) {
    CUDA_CHECK(cudaEventRecord(event, stream));
}

void CudaApi::wait(cudaStream_t stream, cudaEvent_t event) {
    CUDA_CHECK(cudaStreamWaitEvent(stream, event, 0));
}

}  // namespace surogate_fork::wgrad_lane
