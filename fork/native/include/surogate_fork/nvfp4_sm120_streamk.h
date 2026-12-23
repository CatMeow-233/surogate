// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// T97: the stream-K instantiation of the training SM120 NVFP4 GEMM and the per-shape choice
// (SUROGATE_FORK_FP4_SCHED, surogate_fork/nvfp4_fp4_sched.h). Defined in fork/native/src/nvfp4_sm120_streamk.cu,
// compiled into surogate-common; csrc/src/recipes/nvfp4/kernels/matmul_cutlass_fp4_sm120.cu calls both from
// matmul_cutlass_fp4_sm120_alpha, the entry every NVFP4 recipe matmul (forward, dgrad, wgrad) takes on SM120.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "surogate_fork/nvfp4_fp4_sched.h"

namespace surogate_fork::fp4_sched {

/// SUROGATE_FORK_FP4_SCHED, read at the first call. With any value but the default it prints one line per
/// process and one line per distinct (M, N, K) naming the kernel picked; matmul_sm120_alpha_streamk adds one line
/// per distinct shape it declines, so a run shows what it ran.
Mode mode();

/// pick(mode(), M, N, K, multiprocessor count of the current device). Dp256 or Dp128 under the default mode,
/// exactly upstream's rule (Dp128 below M = 512).
Kernel kernel_for(int m, int n, int k);

/// The 256x128x128 cooperative stream-K GEMM: D (BF16, M x N row-major) = alpha * A (M x K) * B (N x K)^T with
/// alpha read from `alpha_ptr`, the same operands and layouts as upstream's alpha_ptr::large kernel. Returns false
/// without launching when CUTLASS declines the shape or asks for more than `workspace_size` bytes (the caller
/// then runs the data-parallel kernel); throws, as upstream's launcher does, when initialize or the launch fail.
bool matmul_sm120_alpha_streamk(nv_bfloat16* d,
                                const std::uint8_t* a,
                                const std::uint8_t* b,
                                const std::uint8_t* scale_a,
                                const std::uint8_t* scale_b,
                                const float* alpha_ptr,
                                std::byte* workspace,
                                std::size_t workspace_size,
                                int m,
                                int n,
                                int k,
                                cudaStream_t stream);

}  // namespace surogate_fork::fp4_sched
