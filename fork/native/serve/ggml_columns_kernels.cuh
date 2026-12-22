#pragma once

// Kernels and dispatch shared by the two T58 translation units (ggml_dense_columns.cu for plain
// projections, ggml_swiglu_columns.cu for the fused SwiGLU). See
// fork/native/include/surogate_fork/ggml_decode_columns_policy.h for the routing and switches.
//
// One warp computes one weight row for every column of the batch, so the weight is read once per
// launch instead of once per column (dense_decode_kernel) and the grid keeps a warp per row
// instead of a warp per 16 rows (the int8 tile <16, 8> from T = 3). Each column's result is
// bit-identical to the T = 1 launch:
//   kernel 2 (plain) runs upstream's dense_k_dots<Codec, Columns>, whose per-column work is the
//     same code as dense_k_dot's;
//   kernel 1 (lean) runs surogate_fork::ggml_columns::lean_k_dots, the same floating-point
//     operations in the same order with fewer shuffles (ggml_columns_dot.cuh).
//
// Occupancy. A block holds Rows weight rows (one warp each; two for SwiGLU's gate and up). An
// sm_120 SM (like sm_89) keeps at most 24 blocks and 48 warps resident; ptxas refuses a minimum of
// 25 blocks. One-warp blocks, like upstream's dense_decode_kernel, therefore stop at 24 warps an
// SM, and their bound (24 blocks, at most 85 registers) only keeps ptxas from going past that: a
// 5120-row projection (30.1 warps an SM on 170 SMs) runs in two waves. Every larger block is
// bounded to at most 64 registers, which keeps 32 warps an SM resident; a 5120-row projection at
// four rows a block is 7.5 blocks an SM, one wave. 48 warps would need at most 40 registers, at
// which ptxas spills the Q6_K kernels.

#include "surogate_fork/ggml_columns_dot.cuh"
#include "surogate_fork/ggml_decode_columns_policy.h"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/linear/ggml/ggml_dense_decode.cuh"

#include <cstdint>
#include <type_traits>
#include <utility>

namespace surogate_fork::ggml_columns {

/// Threads a block, and the resident blocks an SM the launch bounds ask for.
template <int Rows, int WarpsPerRow>
struct Occupancy {
    static_assert(Rows == 1 || Rows == 4);
    static constexpr int kWarps     = WarpsPerRow * Rows;
    static constexpr int kThreads   = 32 * kWarps;
    static constexpr int kMinBlocks = kWarps == 1 ? 24 : 32 / kWarps;
};

/// One row's `Columns` results, handed to `store(column, value)` by the lane that holds them.
template <class Codec, int Columns, bool Lean, class Store>
__device__ __forceinline__ void project_row(const typename Codec::Block* __restrict__ w,
                                            const std::int8_t* __restrict__ codes,
                                            const __half2* __restrict__ ds, int k, Store&& store) {
    const int lane = threadIdx.x & 31;
    if constexpr (Lean) {
        constexpr int lanes = KLayout<Codec>::kLanes;
        float total[kLeanPasses<Codec, Columns>];
        lean_k_dots<Codec, Columns>(w, codes, ds, k, total);
#pragma unroll
        for (int p = 0; p < kLeanPasses<Codec, Columns>; ++p) {
            const int column = p * lanes + lane;
            if (lane < lanes && column < Columns) { store(column, total[p]); }
        }
    } else {
        float acc[Columns];
        gg::dense_k_dots<Codec, Columns>(w, codes, ds, k, acc);
        if (lane == 0) {
#pragma unroll
            for (int c = 0; c < Columns; ++c) { store(c, acc[c]); }
        }
    }
}

// `Rows` warps a block, one weight row each, every column inside the warp. The store is
// dense_decode_kernel's.
template <class Codec, int Columns, int Rows, bool Lean>
__global__ __launch_bounds__(Occupancy<Rows, 1>::kThreads, Occupancy<Rows, 1>::kMinBlocks)
void columns_kernel(const typename Codec::Block* __restrict__ weights,
                    const std::int8_t* __restrict__ codes, const __half2* __restrict__ ds, int rows,
                    int k, __nv_bfloat16* out, bool accumulate) {
    const int row = blockIdx.x * Rows + static_cast<int>(threadIdx.x >> 5);
    if (row >= rows) { return; }
    project_row<Codec, Columns, Lean>(
        weights + static_cast<std::int64_t>(row) * (k / gg::QK_K), codes, ds, k,
        [&](int column, float acc) {
            const auto i = static_cast<std::int64_t>(column) * rows + row;
            out[i] = __float2bfloat16_rn(acc + (accumulate ? __bfloat162float(out[i]) : 0.0f));
        });
}

// Two warps a weight row (gate, then up), `Rows` rows a block. Rounds and activates as
// swiglu_k_dual_kernel does.
template <class Gate, class Up, int Columns, int Rows, bool Lean>
__global__ __launch_bounds__(Occupancy<Rows, 2>::kThreads, Occupancy<Rows, 2>::kMinBlocks)
void swiglu_columns_kernel(const std::uint8_t* __restrict__ gate, const std::uint8_t* __restrict__ up,
                           const std::int8_t* __restrict__ codes, const __half2* __restrict__ ds,
                           int rows, int k, __nv_bfloat16* out) {
    __shared__ __nv_bfloat16 halves[Rows][2][Columns];
    const int warp  = static_cast<int>(threadIdx.x >> 5);
    const int local = warp / 2, side = warp & 1;
    const int row   = blockIdx.x * Rows + local;
    if (row < rows) {
        const auto keep = [&](int column, float acc) {
            halves[local][side][column] = __float2bfloat16_rn(acc + 0.0f);
        };
        const auto offset = static_cast<std::int64_t>(row) * (k / gg::QK_K);
        if (side == 0) {
            project_row<Gate, Columns, Lean>(
                reinterpret_cast<const typename Gate::Block*>(gate) + offset, codes, ds, k, keep);
        } else {
            project_row<Up, Columns, Lean>(
                reinterpret_cast<const typename Up::Block*>(up) + offset, codes, ds, k, keep);
        }
    }
    __syncthreads();
    if (threadIdx.x < Rows * Columns) {
        const int r = threadIdx.x / Columns, column = threadIdx.x % Columns;
        const int output_row = blockIdx.x * Rows + r;
        if (output_row < rows) {
            out[static_cast<std::int64_t>(column) * rows + output_row] = __float2bfloat16_rn(
                sinfer::ops::swiglu_clamped(__bfloat162float(halves[r][0][column]),
                                            __bfloat162float(halves[r][1][column]), 0.0f));
        }
    }
}

template <class Fn>
bool with_codec(gg::GgmlType type, Fn&& fn) {
    switch (type) {
    case gg::GgmlType::Q4_K: fn.template operator()<gg::GgmlQ4KPrefill>(); return true;
    case gg::GgmlType::Q5_K: fn.template operator()<gg::GgmlQ5KPrefill>(); return true;
    case gg::GgmlType::Q6_K: fn.template operator()<gg::GgmlQ6KPrefill>(); return true;
    default: return false;
    }
}

/// Calls fn.operator()<columns>() for 2 <= columns <= Max; false for any other count.
template <int Max, class Fn>
bool with_columns(std::int32_t columns, Fn&& fn) {
    bool launched = false;
    [&]<int... C>(std::integer_sequence<int, C...>) {
        ([&] {
            if constexpr (C + 2 <= Max) {
                if (columns == C + 2) {
                    fn.template operator()<C + 2>();
                    launched = true;
                }
            }
        }(), ...);
    }(std::make_integer_sequence<int, kGgmlDecodeColumnsLimit - 1>{});
    return launched;
}

/// Calls fn.operator()<Rows, Lean>() for the kernel and block height; false for any other value.
template <class Fn>
bool with_rows_and_kernel(std::int32_t rows_per_block, GgmlDecodeColumnsKernel kernel, Fn&& fn) {
    const auto rows = [&]<bool Lean>() {
        switch (rows_per_block) {
        case 1: fn.template operator()<1, Lean>(); return true;
        case 4: fn.template operator()<4, Lean>(); return true;
        default: return false;
        }
    };
    switch (kernel) {
    case GgmlDecodeColumnsKernel::Lean: return rows.template operator()<true>();
    case GgmlDecodeColumnsKernel::Plain: return rows.template operator()<false>();
    default: return false;
    }
}

inline bool planes_usable(const std::int8_t* codes, const __half2* ds, std::int32_t rows, std::int32_t k) {
    // The lean kernel reads a superblock's eight activation scales as two 16-byte words.
    return codes != nullptr && ds != nullptr && rows > 0 && k > 0 && k % gg::QK_K == 0 &&
           (reinterpret_cast<std::uintptr_t>(codes) & 3u) == 0 &&
           (reinterpret_cast<std::uintptr_t>(ds) & 15u) == 0;
}

} // namespace surogate_fork::ggml_columns
