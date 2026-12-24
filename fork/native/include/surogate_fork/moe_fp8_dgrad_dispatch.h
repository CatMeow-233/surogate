// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Fork ledger T151 (see surogate_fork/moe_fp8_dgrad.h): the two image builders the executor's backward hook
// (CompiledExecutor::fork_moe_fp8_dgrad, fork/native/src/moe_fp8_dgrad_dispatch.cpp) and the frozen base fill
// (GraphExecutor::fork_frozen_base_fill, fork/native/src/frozen_base_storage.cpp) share. Host code; the kernels are
// upstream's (abs_max, quantize_with_abs_max, transpose).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace surogate_fork::moe_fp8_dgrad {

/// The forward image of an E x N x K BF16 expert weight: per expert abs_max then quantize_with_abs_max into
/// codes[e] (N x K E4M3), amax[e] and scales[e] (the dequantizing amax / 448). The arithmetic of T112's fill_image and
/// of fp8_hybrid_recipe.cpp's ensure_moe_fp8_weight_cache, call for call.
void fill_forward_image(const nv_bfloat16* weight,
                        int experts,
                        int n,
                        int k,
                        void* codes,
                        float* amax,
                        float* scales,
                        const cudaDeviceProp& dp,
                        cudaStream_t stream);

/// The W^T image from a forward image: codes_t[e] (K x N) = codes[e]^T byte for byte, amax_t / scales_t copied.
void build_transposed_image(const void* codes,
                            const float* amax,
                            const float* scales,
                            int experts,
                            int n,
                            int k,
                            void* codes_t,
                            float* amax_t,
                            float* scales_t,
                            cudaStream_t stream);

}  // namespace surogate_fork::moe_fp8_dgrad
