// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// The CUDA side of the weight-gradient lane (fork ledger T147; the protocol is in surogate_fork/wgrad_lane.h).
//
// One lane per run state, keyed by its main stream: a non-blocking stream, a fork and a join event (no timing), and
// a cuBLASLt workspace of the run state's size, allocated by the run state's allocator. IRunState's constructor
// calls attach() (a lane only when SUROGATE_FORK_BWD_WGRAD_STREAM=1; a bad value throws there, before any work), its
// destructor detach(). The recipes (recipe.cpp, fp8_hybrid_recipe.cpp) construct a Pair per backward_matmul call;
// without a lane for ctx.stream it is inactive and the call is upstream's.

#pragma once

#include <cstddef>

#include <cuda_runtime_api.h>

#include "surogate_fork/wgrad_lane.h"
#include "utilities/tensor.h"

class IRunState;

namespace surogate_fork::wgrad_lane {

struct Lane {
    cudaStream_t side = nullptr;
    cudaEvent_t fork = nullptr;
    cudaEvent_t join = nullptr;
    Tensor workspace{};
};

/// SUROGATE_FORK_BWD_WGRAD_STREAM, read once per process (throws on a bad value).
bool enabled();

/// The IRunState constructor: a lane for rs.MainStream when enabled() (one stderr line per process).
void attach(IRunState& rs);
/// A lane for rs.MainStream whatever the switch says (the GPU test).
void attach_lane(IRunState& rs);
/// The IRunState destructor (and the GPU test): waits for the lane and releases it. No-op without a lane.
void detach(cudaStream_t main) noexcept;

struct CudaApi {
    using Stream = cudaStream_t;
    using Event = cudaEvent_t;
    using Tensor = ::Tensor;
    using Lane = wgrad_lane::Lane;
    static Lane* find(cudaStream_t main);
    static void record(cudaEvent_t event, cudaStream_t stream);
    static void wait(cudaStream_t stream, cudaEvent_t event);
    static Tensor& workspace(Lane& lane) { return lane.workspace; }
};

using Pair = BasicPair<CudaApi>;

}  // namespace surogate_fork::wgrad_lane
