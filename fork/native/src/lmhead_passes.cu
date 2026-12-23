// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Device side of the LM-head row compaction under CUDA graphs (fork ledger T109): the row count of the compacted
// LM head is fixed before the launch, so the slots past the real count are padded here instead of being read back
// to the host. surogate_fork/lmhead_passes.h has the contract.

#include "surogate_fork/lmhead_passes.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace surogate_fork::lmhead {

namespace {

constexpr int kPadThreads = 1024;

/// One block. Upstream's compact_valid_indices wrote the valid rows to valid_idx[0, n) and n to *n_valid_dev.
/// Slots [n, rows) get the first row whose target is -100: its loss is untouched and its gradient row is zero, and
/// upstream's scatter zero-fills that row anyway.
__global__ void __launch_bounds__(kPadThreads) pad_compact_indices_kernel(int* __restrict__ valid_idx,
                                                                          const int* __restrict__ n_valid_dev,
                                                                          const int* __restrict__ targets,
                                                                          int all_rows,
                                                                          int rows,
                                                                          int* __restrict__ overflow) {
    const int n = *n_valid_dev;
    if (n > rows) {
        // The graph drops valid rows past `rows`: the host plan was wrong. Report it; nothing here can fix it.
        if (threadIdx.x == 0 && overflow) *overflow = 1;
        return;
    }
    if (n == rows) return;
    __shared__ int first;
    if (threadIdx.x == 0) first = all_rows;
    __syncthreads();
    for (int i = static_cast<int>(threadIdx.x); i < all_rows; i += static_cast<int>(blockDim.x)) {
        if (targets[i] == -100) {
            atomicMin(&first, i);  // the first hit of this thread's stride is its smallest ignored row
            break;
        }
    }
    __syncthreads();
    const int r0 = first;
    if (r0 >= all_rows) {  // n < rows <= all_rows leaves at least one ignored row; anything else is a broken plan
        if (threadIdx.x == 0 && overflow) *overflow = 1;
        return;
    }
    for (int i = n + static_cast<int>(threadIdx.x); i < rows; i += static_cast<int>(blockDim.x))
        valid_idx[i] = padded_slot(i, n, valid_idx, r0);
}

/// Rows [n, rows) of the gathered hidden rows become zero (16-byte stores when C is a multiple of 8).
__global__ void zero_pad_rows_kernel(nv_bfloat16* __restrict__ rows_buf,
                                     const int* __restrict__ n_valid_dev,
                                     int rows,
                                     int C) {
    const int n = *n_valid_dev;
    if (n >= rows) return;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if ((C & 7) == 0) {
        uint4* p = reinterpret_cast<uint4*>(rows_buf);
        const std::size_t begin = static_cast<std::size_t>(n) * C / 8;
        const std::size_t end = static_cast<std::size_t>(rows) * C / 8;
#pragma unroll 1
        for (std::size_t i = begin + tid; i < end; i += stride)
            p[i] = make_uint4(0u, 0u, 0u, 0u);
    } else {
        const std::size_t begin = static_cast<std::size_t>(n) * C;
        const std::size_t end = static_cast<std::size_t>(rows) * C;
#pragma unroll 1
        for (std::size_t i = begin + tid; i < end; i += stride)
            rows_buf[i] = __float2bfloat16(0.0f);
    }
}

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("lmhead_passes: ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

void pad_compact_indices(int* valid_idx,
                         const int* n_valid_dev,
                         const int* targets,
                         int all_rows,
                         int rows,
                         int* overflow,
                         CUstream_st* stream) {
    pad_compact_indices_kernel<<<1, kPadThreads, 0, stream>>>(valid_idx, n_valid_dev, targets, all_rows, rows, overflow);
    check_launch("pad_compact_indices");
}

void zero_pad_rows_bf16(void* gathered, const int* n_valid_dev, int rows, int C, CUstream_st* stream) {
    // A fixed grid (the count is on the device): 340 blocks of 256 threads, 2 a SM on 170 SMs.
    zero_pad_rows_kernel<<<340, 256, 0, stream>>>(static_cast<nv_bfloat16*>(gathered), n_valid_dev, rows, C);
    check_launch("zero_pad_rows_bf16");
}

}  // namespace surogate_fork::lmhead
