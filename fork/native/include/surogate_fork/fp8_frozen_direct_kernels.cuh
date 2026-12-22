// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// T37 (fork ledger) device code: the storage sources and the two direct kernels of fork/native/src/fp8_frozen_direct.cu.
// A header so that fork/native/tests/host/fp8_frozen_check.cpp can compile these very kernels on the host (with CUDA
// stubs) against the upstream dequantization and quantization kernels cut out of their sources
// (fork/patches/tests/native/test_fp8_frozen_weights.py). Include it from one translation unit only: it defines a
// __constant__ table.

#pragma once

#include <cstdint>

#include "surogate_fork/fp8_frozen_arith.h"

namespace surogate_fork::fp8_frozen::kernels {

__device__ __constant__ float kNf4Lut[16] = SUROGATE_FORK_NF4_LUT;

__device__ __forceinline__ float bf16_rounded(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

__device__ __forceinline__ std::uint8_t to_e4m3(float x) {
    return __nv_cvt_float_to_fp8(x, __nv_saturation_t::__NV_SATFINITE, __nv_fp8_interpretation_t::__NV_E4M3);
}

struct Fp8BlockSource {
    const __nv_fp8_e4m3* in;
    const float* block_scales;
    int K;
    int scale_cols;
    int block_size;
    __device__ __forceinline__ float value(long row, long col, long idx) const {
        const int block_row = static_cast<int>(row) / block_size;
        const int block_col = static_cast<int>(col) / block_size;
        const float scale = block_scales[block_row * scale_cols + block_col];
        const float fp32_val = __half2float(__nv_cvt_fp8_to_halfraw(in[idx].__x, __nv_fp8_interpretation_t::__NV_E4M3));
        return bf16_rounded(arith::fp8_block_value(fp32_val, scale));
    }
};

struct Nf4Source {
    const unsigned char* in;
    const float* absmax;
    int blocksize_shift;
    __device__ __forceinline__ float value(long, long, long idx) const {
        const unsigned char packed = in[idx >> 1];
        const int absmax_idx = static_cast<int>(idx >> blocksize_shift);
        const float scale = __ldg(&absmax[absmax_idx]);
        return bf16_rounded(arith::nf4_value(kNf4Lut[arith::nf4_nibble(packed, idx)], scale));
    }
};

struct Nf4DoubleSource {
    const unsigned char* in;
    const unsigned char* absmax_quant;
    const float* absmax_scale;
    const float* absmax_offset;
    int blocksize_shift;
    int group_size;
    __device__ __forceinline__ float value(long, long, long idx) const {
        const unsigned char packed = in[idx >> 1];
        const int absmax_idx = static_cast<int>(idx >> blocksize_shift);
        const int group = absmax_idx / group_size;
        const float scale_dq = __ldg(&absmax_scale[group]);
        const float offset_dq = __ldg(&absmax_offset[group]);
        const unsigned char qabs = __ldg(&absmax_quant[absmax_idx]);
        const float scale = arith::nf4_double_absmax(qabs, scale_dq, offset_dq);
        return bf16_rounded(arith::nf4_value(kNf4Lut[arith::nf4_nibble(packed, idx)], scale));
    }
};

template <class Src>
__global__ void direct_rowmajor_kernel(std::uint8_t* __restrict__ out,
                                       float* __restrict__ scale_out,
                                       Src src,
                                       const float* __restrict__ amax,
                                       int rows,
                                       int cols,
                                       bool pow2) {
    const float scale = arith::scale_from_amax(448.f, *amax, pow2);
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *scale_out = 1.f / scale;
    }
    const long n = static_cast<long>(rows) * cols;
    for (long i = 8L * (static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x); i < n;
         i += 8L * static_cast<long>(blockDim.x) * gridDim.x) {
        std::uint8_t v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const long idx = i + j;
            v[j] = idx < n ? to_e4m3(scale * src.value(idx / cols, idx % cols, idx)) : 0;
        }
        if (i + 8 <= n && (reinterpret_cast<std::uintptr_t>(out + i) & 7) == 0) {
            uint2 packed;
            packed.x = v[0] | (v[1] << 8) | (v[2] << 16) | (static_cast<unsigned>(v[3]) << 24);
            packed.y = v[4] | (v[5] << 8) | (v[6] << 16) | (static_cast<unsigned>(v[7]) << 24);
            *reinterpret_cast<uint2*>(out + i) = packed;
        } else {
            for (int j = 0; j < 8 && i + j < n; ++j)
                out[i + j] = v[j];
        }
    }
}

// The (rows, cols) weight written as its (cols, rows) transpose, one 8x8 tile per thread, the layout of
// apply_and_transpose_helper (transpose_template.cuh) that quantize_and_transpose_with_abs_max uses.
template <class Src>
__global__ void direct_transposed_kernel(std::uint8_t* __restrict__ out,
                                         float* __restrict__ scale_out,
                                         Src src,
                                         const float* __restrict__ amax,
                                         int rows,
                                         int cols,
                                         bool pow2) {
    const float scale = arith::scale_from_amax(448.f, *amax, pow2);
    if (threadIdx.x == 0 && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.y == 0) {
        *scale_out = 1.f / scale;
    }
    const long r = 8L * (static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x);
    const long c = 8L * (static_cast<long>(blockIdx.y) * blockDim.y + threadIdx.y);
    if (c >= cols || r >= rows) return;
    // Read the 8x8 tile row by row (consecutive storage elements), write it column by column: output row c + j
    // holds input column c + j.
    std::uint8_t tile[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const long row = r + i;
            const long col = c + j;
            tile[i][j] = to_e4m3(scale * src.value(row, col, row * cols + col));
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint2 packed;
        packed.x = tile[0][j] | (tile[1][j] << 8) | (tile[2][j] << 16) | (static_cast<unsigned>(tile[3][j]) << 24);
        packed.y = tile[4][j] | (tile[5][j] << 8) | (tile[6][j] << 16) | (static_cast<unsigned>(tile[7][j]) << 24);
        *reinterpret_cast<uint2*>(out + (c + j) * rows + r) = packed;
    }
}

}  // namespace surogate_fork::fp8_frozen::kernels
