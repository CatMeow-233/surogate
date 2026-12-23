// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// The one call csrc/src/kernels/kernels.cpp makes for fork ledger T110: matmul(Tensor&, ...) asks this first and
// returns when it ran the matmul; otherwise the cuBLASLt chain below it runs unchanged. See fp8_bs_gemm.h.
#pragma once

#include <cuda_runtime.h>

#include "kernels/kernels.h"  // EMMTranspose, Tensor (declared)

namespace surogate_fork::fp8_bs {

/// True when SUROGATE_FORK_FP8_GEMM=cutlass_bs and the unit-scale CUTLASS kernel computed
/// c = scale_a * scale_b * op(a) op(b) (+ c when accumulate) on `stream`; false (nothing launched) otherwise.
/// With SUROGATE_FORK_FP8_GEMM_TRACE=1 it prints the first call it ran and each distinct fallback reason once.
bool try_tensor_matmul(Tensor& c,
                       const Tensor& a,
                       const Tensor& b,
                       bool has_bias,
                       const float* scale_a,
                       const float* scale_b,
                       int M,
                       int N,
                       int K,
                       EMMTranspose mode,
                       bool accumulate,
                       cudaStream_t stream);

}  // namespace surogate_fork::fp8_bs
