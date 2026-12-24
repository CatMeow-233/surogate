// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host entry points of the stream-K twin of the sm_120 block-scaled FP8 GEMM's 128-token tile (ledger T141); the
// switch, the rule and the model are in surogate_fork/fp8bs_streamk.h. Defined in fork/native/serve/
// fp8bs_streamk_wide.cu, which joins sinfer_fp8_block_sm120 (fork/native/cmake/fork_native.cmake).
//
// Hook (csrc/src/serve/ops/linear/fp8_block/fp8_block_sm120_gemm.cu, sm120_gemm): after upstream's choose_tile,
//   if (tile is Wide && !per_row && takes(tokens, n, k, sms, stream) && sm120::launch_wide_streamk(o, residual, force))
//       return true;
// and upstream's run_tile otherwise (also when the twin declines: no workspace, or CUTLASS cannot implement it).
#pragma once

#include "surogate_fork/fp8bs_streamk.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace surogate_fork::fp8bs_streamk {

/// The switch, parsed once per process. Throws std::invalid_argument naming the variable for an Invalid value;
/// prints kLogFormat to stderr once when it is on.
Mode mode();

/// Whether a Wide call on block-scaled weights runs the twin: mode() is on, at least kMinTokens tokens, `stream`
/// holds its workspace (allocated here at such a call outside a capture, whatever the shape; a capturing stream
/// that holds none keeps upstream's kernel) and takes_shape() holds on `sm_count` SMs.
bool takes(int tokens, int n, int k, int sm_count, cudaStream_t stream);

/// `stream`'s workspace (kWorkspaceBytes on the current device, allocated at its first use outside a capture), or
/// nullptr: `bytes` exceeds it, the allocation failed, `stream` is capturing and holds none, or kMaxStreams streams
/// of the device already hold one.
void* workspace(std::size_t bytes, cudaStream_t stream);

/// Census of the twin: calls of sm120::launch_wide_streamk that CUTLASS accepted (eager or captured). Touched only
/// when the twin runs; the GPU test (fork/native/tests/test-fork-fp8bs-streamk.cpp) reads it to tell a split shape
/// that ran upstream's kernel (the twin declined: can_implement, no workspace) from one whose bits happen to agree.
inline std::atomic<std::uint64_t> twin_launches{0};

}  // namespace surogate_fork::fp8bs_streamk
