// Fork-owned (ledger T115). FlashAttention-2's varlen backward on its full grid with an order-free
// integer dQ accumulation. Compiled with FLASH_NAMESPACE=surogate_flash_intgrid into the static library
// surogate_fork_flash_intgrid (fork/native/cmake/flash_intgrid.cmake), so none of FA2's templates
// collide with upstream's surogate_flash copy.
//
// The dQ/dK/dV kernel is FA2's own compute_dq_dk_dv_seqk_parallel from flash_bwd_kernel_intgrid.h, a
// copy of FA2's flash_bwd_kernel.h that the configure step writes with one change: the fp32 atomicAdd
// loop of the sequence-parallel dQ epilogue calls fork_intgrid_red below. Everything else (tiles,
// masking, the dK/dV path, register use) is FA2's. The launch sequence replaces FA2's
// run_flash_bwd_seqk_parallel for the non-deterministic grid (one thread block per key block):
//   1. clear the per-document K/V maxima, then kv_bound: max |K| and max ||V||^2 per document and K/V head
//      (atomicMax on the bits of non-negative floats: order-free, NaN above Inf above every finite value)
//   2. row_scale: ||dO_i||^2 per row and head, then the row's grid 2^e (flash_intgrid_arith.h); NaN when
//      the row's Q or LSE is not finite; rows of a partial last tile get 0 (their adds are 0, never read)
//   3. FA2's dot_do_o (D_i) with Clear_dQaccum: it zeroes exactly the dQ accumulator tiles the main kernel adds to
//   4. the main kernel, one thread block per (key block, document, head)
//   5. convert: dQ = bf16(int * 2^-e * softmax_scale) into the Q slots of dqkv
// The accumulator holds each tile permuted (flash_intgrid_tile.h): the epilogue scales a value by the row of
// its MMA coordinate and adds it at FA2's own address; the conversion reads the tile back the way FA2's
// convert_dQ does (address accum_coords(i) holds value value_coords(i)).
#pragma once

#include "namespace_config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>

#include <c10/cuda/CUDAException.h>  // C10_CUDA_CHECK, C10_CUDA_KERNEL_LAUNCH_CHECK (csrc/src/third_party shim)

#include "flash.h"
#include "kernel_traits.h"
#include "static_switch.h"
#include "flash_bwd_preprocess_kernel.h"

#include "surogate_fork/flash_intgrid_api.h"
#include "surogate_fork/flash_intgrid_arith.h"
#include "flash_intgrid_tile.h"

namespace FLASH_NAMESPACE {

/// FA2's backward parameters plus the row-scale array (Scratch::row_scale, laid out like dsoftmax_sum:
/// head h, document b, row r at h * (total_q + 128 * b_count) + cu_seqlens[b] + 128 * b + r).
struct Fork_intgrid_bwd_params : public Flash_bwd_params {
    float* fork_row_scale;
    float* fork_kv_bound;
};

/// The sequence-parallel dQ epilogue: element i of this thread's accumulator fragment goes to FA2's own
/// address tdQgdQaccum(i) as round_to_nearest_even(acc_dq(i) * 2^e_row) with an int32 atomic add, where
/// e_row is the scale of the value's own row, get<0>(value_coords(tidx)(i)) (the address row is another
/// row for almost every element, flash_intgrid_tile.h). `scale_row0` is the row-scale index of the
/// m-block's first row. By the bound every product of a row with a finite
/// scale is finite and below 2^30; a row with a NaN scale (any of its dO, Q, LSE or its document's K, V
/// not finite, step 2) adds __float2int_rn(NaN) = 0 and converts to NaN. (A per-element poison branch made
/// ptxas spill at 255 registers on sm_120.)
template <typename Kernel_traits, typename Params, typename TensorDst, typename TensorAcc, typename ThrCopy>
__forceinline__ __device__ void fork_intgrid_red(const Params& params,
                                                 TensorDst& tdQgdQaccum,
                                                 TensorAcc& acc_dq,
                                                 const ThrCopy& /*gmem_thr_copy_dQaccum*/,
                                                 const int64_t scale_row0) {
    using namespace cute;
    constexpr int kElems = decltype(size(acc_dq))::value;
    const auto tdQvdQ = surogate_fork::flash_intgrid::tile::value_coords<Kernel_traits>(threadIdx.x);
    CUTE_STATIC_ASSERT_V(size(tdQvdQ) == size(acc_dq));
    CUTE_STATIC_ASSERT_V(size(tdQgdQaccum) == size(acc_dq));
    const float* scales = params.fork_row_scale + scale_row0;
    // Up to 32 elements (head dims 64, 96, 128) all scale loads come before the first atomic: an atomic add
    // may alias the scales for the compiler, so loads between them are repeated per element; read up front,
    // the fragment's few distinct rows (2 x MMA_M) are loaded once each (ptxas, sm_120a: hdim128 4 loads
    // instead of 32, no spills). The 64 elements of hdim 256 load per element: hoisted, ptxas spilled 36
    // bytes there.
    constexpr bool kHoist = kElems <= 32;
    if constexpr (kHoist) {
        float row_scale[kElems];
#pragma unroll
        for (int i = 0; i < kElems; ++i) row_scale[i] = scales[get<0>(tdQvdQ(i))];
#pragma unroll
        for (int i = 0; i < kElems; ++i) {
            atomicAdd(reinterpret_cast<int*>(&tdQgdQaccum(i)), __float2int_rn(acc_dq(i) * row_scale[i]));
        }
    } else {
#pragma unroll
        for (int i = 0; i < kElems; ++i) {
            atomicAdd(reinterpret_cast<int*>(&tdQgdQaccum(i)), __float2int_rn(acc_dq(i) * scales[get<0>(tdQvdQ(i))]));
        }
    }
}

}  // namespace FLASH_NAMESPACE

// The configure step's copy of FA2's flash_bwd_kernel.h (its one change calls fork_intgrid_red).
#include "flash_bwd_kernel_intgrid.h"

#if !defined(SUROGATE_FORK_FLASH_INTGRID_PATCHED)
#error "flash_bwd_kernel_intgrid.h is not the patched copy written by fork/native/cmake/flash_intgrid.cmake"
#endif

namespace FLASH_NAMESPACE {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define FORK_INTGRID_PARAM_MODIFIER __grid_constant__
#define FORK_INTGRID_ARCH_OK 1
#else
#define FORK_INTGRID_PARAM_MODIFIER
#define FORK_INTGRID_ARCH_OK 0
#endif

namespace fork_intgrid_detail {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

struct Bf16x8 {
    __nv_bfloat162 v[4];
};

__device__ __forceinline__ Bf16x8 load8(const void* p) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    Bf16x8 out;
    static_assert(sizeof(out) == sizeof(raw));
    memcpy(&out, &raw, sizeof(raw));
    return out;
}

__device__ __forceinline__ unsigned int umax(unsigned int a, unsigned int b) {
    return a > b ? a : b;
}

}  // namespace fork_intgrid_detail

/// Step 1: per (document, K/V head), max |K_jd| (slot 0) and max_j ||V_j||^2 (slot 1), as float bits
/// combined with unsigned max, kRows rows per thread block. kv_bound must be zero on entry. (A template so
/// that the eight head-dim translation units that include this header share one definition.)
template <int kRows>
__global__ void __launch_bounds__(fork_intgrid_detail::kThreads)
    fork_intgrid_kv_bound_kernel(const FORK_INTGRID_PARAM_MODIFIER Fork_intgrid_bwd_params params) {
    using namespace fork_intgrid_detail;
    const int m = blockIdx.x;
    const int b = blockIdx.y;
    const int hk = blockIdx.z;
    const int start = params.cu_seqlens_k[b];
    const int len = params.cu_seqlens_k[b + 1] - start;
    const int row0 = m * kRows;
    if (row0 >= len) return;
    const int row_end = min(len, row0 + kRows);
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    unsigned int k_bits = 0;
    unsigned int v_bits = 0;
    for (int r = row0 + warp; r < row_end; r += kWarps) {
        const auto* k = reinterpret_cast<const char*>(params.k_ptr) +
                        2 * ((static_cast<int64_t>(start) + r) * params.k_row_stride + hk * params.k_head_stride);
        const auto* v = reinterpret_cast<const char*>(params.v_ptr) +
                        2 * ((static_cast<int64_t>(start) + r) * params.v_row_stride + hk * params.v_head_stride);
        float v_sq = 0.0f;
        for (int d = lane * 8; d < params.d; d += 32 * 8) {
            const Bf16x8 kk = load8(k + 2 * d);
            const Bf16x8 vv = load8(v + 2 * d);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 kf = __bfloat1622float2(kk.v[j]);
                const float2 vf = __bfloat1622float2(vv.v[j]);
                k_bits = umax(k_bits, __float_as_uint(fabsf(kf.x)));
                k_bits = umax(k_bits, __float_as_uint(fabsf(kf.y)));
                v_sq = fmaf(vf.x, vf.x, v_sq);
                v_sq = fmaf(vf.y, vf.y, v_sq);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v_sq += __shfl_xor_sync(0xffffffffu, v_sq, off);
        // A NaN sum keeps its NaN bits (above Inf as an unsigned); -0 cannot occur in a sum of squares.
        v_bits = umax(v_bits, __float_as_uint(v_sq));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) k_bits = umax(k_bits, __shfl_xor_sync(0xffffffffu, k_bits, off));
    __shared__ unsigned int s_k[kWarps];
    __shared__ unsigned int s_v[kWarps];
    if (lane == 0) {
        s_k[warp] = k_bits;
        s_v[warp] = v_bits;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int kb = 0, vb = 0;
        for (int w = 0; w < kWarps; ++w) {
            kb = umax(kb, s_k[w]);
            vb = umax(vb, s_v[w]);
        }
        unsigned int* out = reinterpret_cast<unsigned int*>(params.fork_kv_bound) + 2 * (b * params.h_k + hk);
        atomicMax(out, kb);
        atomicMax(out + 1, vb);
    }
}

/// Step 2: the grid scale of every row of the m-block (kBlockM rows of document b, query head h).
template <int kBlockM>
__global__ void __launch_bounds__(fork_intgrid_detail::kThreads)
    fork_intgrid_row_scale_kernel(const FORK_INTGRID_PARAM_MODIFIER Fork_intgrid_bwd_params params) {
    using namespace fork_intgrid_detail;
    const int m = blockIdx.x;
    const int b = blockIdx.y;
    const int h = blockIdx.z;
    const int start = params.cu_seqlens_q[b];
    const int len = params.cu_seqlens_q[b + 1] - start;
    if (m * kBlockM >= len) return;
    const int hk = h / params.h_h_k_ratio;
    const float* kvb = params.fork_kv_bound + 2 * (b * params.h_k + hk);
    const float k_abs = kvb[0];
    const float v_sq = kvb[1];
    float* scale_out = params.fork_row_scale + static_cast<int64_t>(h) * (params.total_q + 128 * params.b) + start +
                       128 * b + m * kBlockM;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    for (int rl = warp; rl < kBlockM; rl += kWarps) {
        const int r = m * kBlockM + rl;
        float scale = 0.0f;
        if (r < len) {
            const int64_t row = static_cast<int64_t>(start) + r;
            const auto* g = reinterpret_cast<const char*>(params.do_ptr) +
                            2 * (row * params.do_row_stride + h * params.do_head_stride);
            const auto* q = reinterpret_cast<const char*>(params.q_ptr) +
                            2 * (row * params.q_row_stride + h * params.q_head_stride);
            float do_sq = 0.0f;
            unsigned int q_bits = 0;  // max |Q_id| as bits: only its finiteness is used
            for (int d = lane * 8; d < params.d; d += 32 * 8) {
                const Bf16x8 x = load8(g + 2 * d);
                const Bf16x8 y = load8(q + 2 * d);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(x.v[j]);
                    const float2 qf = __bfloat1622float2(y.v[j]);
                    do_sq = fmaf(f.x, f.x, do_sq);
                    do_sq = fmaf(f.y, f.y, do_sq);
                    q_bits = umax(q_bits, umax(__float_as_uint(fabsf(qf.x)), __float_as_uint(fabsf(qf.y))));
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                do_sq += __shfl_xor_sync(0xffffffffu, do_sq, off);
                q_bits = umax(q_bits, __shfl_xor_sync(0xffffffffu, q_bits, off));
            }
            const float lse = reinterpret_cast<const float*>(params.softmax_lse_ptr)[static_cast<int64_t>(h) * params.total_q + row];
            scale = surogate_fork::flash_intgrid::row_scale(do_sq, v_sq, k_abs);
            // Q or the forward's LSE not finite: the products cannot be bounded either; the row converts to NaN.
            if (surogate_fork::flash_intgrid::exponent_field(__uint_as_float(q_bits)) == 255 ||
                surogate_fork::flash_intgrid::exponent_field(lse) == 255) {
                scale = surogate_fork::flash_intgrid::float_of(surogate_fork::flash_intgrid::kNaNBits);
            }
        }
        if (lane == 0) scale_out[rl] = scale;
    }
}

/// Step 3: FA2's dot(dO, O) preprocess with Clear_dQaccum (zeroes the accumulator tiles step 4 adds to).
template <typename Kernel_traits>
__global__ void fork_intgrid_dot_do_o_kernel(const FORK_INTGRID_PARAM_MODIFIER Fork_intgrid_bwd_params params) {
#if FORK_INTGRID_ARCH_OK
    compute_dot_do_o</*Clear_dQaccum=*/true, Kernel_traits>(params);
#endif
}

/// Step 4: FA2's sequence-parallel dQ/dK/dV kernel on the full grid (gridDim.x = key blocks).
template <typename Kernel_traits, bool Is_causal, bool Is_local, bool Is_even_K>
__global__ void fork_intgrid_dq_dk_dv_kernel(const FORK_INTGRID_PARAM_MODIFIER Fork_intgrid_bwd_params params) {
#if FORK_INTGRID_ARCH_OK
    static_assert(!(Is_causal && Is_local));
    compute_dq_dk_dv_seqk_parallel<Kernel_traits,
                                   /*Is_dropout=*/false,
                                   Is_causal,
                                   Is_local,
                                   /*Has_alibi=*/false,
                                   /*Is_even_MN=*/false,
                                   Is_even_K,
                                   /*Is_softcap=*/false>(params);
#endif
}

/// Step 5: dQ = bf16((float)acc * 2^-e * softmax_scale) into the Q slots of dqkv, one m-block per thread
/// block. The tile is read as FA2's convert_dQ reads it (thread t's address accum_coords(t)(i) holds the
/// value value_coords(t)(i), scaled by that value's row), placed through shared memory and written row by
/// row, 8 columns per store. The whole tile is read: dot_do_o cleared it and the main kernel adds to all
/// of it; values of rows past the document (scale 0, so NaN here) and columns past d are not written.
template <typename Kernel_traits>
__global__ void __launch_bounds__(Kernel_traits::kNThreads)
    fork_intgrid_convert_dq_kernel(const FORK_INTGRID_PARAM_MODIFIER Fork_intgrid_bwd_params params) {
    using namespace cute;
    constexpr int kBlockM = Kernel_traits::kBlockM;
    constexpr int kHeadDim = Kernel_traits::kHeadDim;
    const int m = blockIdx.x;
    const int b = blockIdx.y;
    const int h = blockIdx.z;
    const int start = params.cu_seqlens_q[b];
    const int len = params.cu_seqlens_q[b + 1] - start;
    const int row0 = m * kBlockM;
    if (row0 >= len) return;
    const int rows = min(kBlockM, len - row0);
    __shared__ __align__(16) __nv_bfloat16 s_dq[kBlockM * kHeadDim];
    const float* scales = params.fork_row_scale + static_cast<int64_t>(h) * (params.total_q + 128 * params.b) + start +
                          128 * b + row0;
    const int64_t acc_row_stride = static_cast<int64_t>(params.h) * params.d_rounded;
    const int* acc = reinterpret_cast<const int*>(params.dq_accum_ptr) +
                     (static_cast<int64_t>(start) + 128 * b + row0) * acc_row_stride + static_cast<int64_t>(h) * params.d_rounded;
    const auto tvc = surogate_fork::flash_intgrid::tile::value_coords<Kernel_traits>(threadIdx.x);
    const auto tac = surogate_fork::flash_intgrid::tile::accum_coords<Kernel_traits>(threadIdx.x);
    CUTE_STATIC_ASSERT_V(size(tvc) == size(tac));
#pragma unroll
    for (int i = 0; i < size(tvc); ++i) {
        const int rv = get<0>(tvc(i));
        const int cv = get<1>(tvc(i));
        const int v = acc[get<0>(tac(i)) * acc_row_stride + get<1>(tac(i))];
        const float inv = surogate_fork::flash_intgrid::inverse_scale(scales[rv]);
        s_dq[rv * kHeadDim + cv] =
            __float2bfloat16_rn(surogate_fork::flash_intgrid::convert_value(v, inv, params.scale_softmax_rp_dropout));
    }
    __syncthreads();
    const int chunks = params.d / 8;
    for (int w = threadIdx.x; w < rows * chunks; w += blockDim.x) {
        const int rl = w / chunks;
        const int c = w - rl * chunks;
        const uint4 raw = *reinterpret_cast<const uint4*>(&s_dq[rl * kHeadDim + 8 * c]);
        char* dst = reinterpret_cast<char*>(params.dq_ptr) +
                    2 * ((static_cast<int64_t>(start) + row0 + rl) * params.dq_row_stride + h * params.dq_head_stride + 8 * c);
        *reinterpret_cast<uint4*>(dst) = raw;
    }
}

/// Steps 1-5 for one kernel-traits choice. Mirrors run_flash_bwd_seqk_parallel's grids and its shared
/// memory opt-in; params.deterministic is false (no split offsets).
template <typename Kernel_traits, bool Is_causal>
void fork_intgrid_run(Fork_intgrid_bwd_params& params, cudaStream_t stream) {
    constexpr int kBlockM = Kernel_traits::kBlockM;
    constexpr int kBlockN = Kernel_traits::kBlockN;
    const int num_m_block = (params.seqlen_q + kBlockM - 1) / kBlockM;
    const int num_n_block = (params.seqlen_k + kBlockN - 1) / kBlockN;
    const int kv_blocks = (params.seqlen_k + surogate_fork::flash_intgrid::kKvRows - 1) / surogate_fork::flash_intgrid::kKvRows;
    const dim3 grid_m(num_m_block, params.b, params.h);
    const dim3 grid_n(num_n_block, params.b, params.h);
    const dim3 grid_kv(kv_blocks, params.b, params.h_k);

    C10_CUDA_CHECK(cudaMemsetAsync(params.fork_kv_bound, 0, sizeof(float) * 2 * params.b * params.h_k, stream));
    fork_intgrid_kv_bound_kernel<surogate_fork::flash_intgrid::kKvRows><<<grid_kv, fork_intgrid_detail::kThreads, 0, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    fork_intgrid_row_scale_kernel<kBlockM><<<grid_m, fork_intgrid_detail::kThreads, 0, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    fork_intgrid_dot_do_o_kernel<Kernel_traits><<<grid_m, Kernel_traits::kNThreads, 0, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    constexpr int smem = Kernel_traits::kSmemSize1colblock;
    constexpr bool kIsLocal = !Is_causal;  // the backend takes causal attention or a causal sliding window
    EVENK_SWITCH(params.d == Kernel_traits::kHeadDim, IsEvenKConst, [&] {
        auto kernel = &fork_intgrid_dq_dk_dv_kernel<Kernel_traits, Is_causal, kIsLocal, IsEvenKConst>;
        if (smem >= 48 * 1024) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        }
        kernel<<<grid_n, Kernel_traits::kNThreads, smem, stream>>>(params);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });

    fork_intgrid_convert_dq_kernel<Kernel_traits><<<grid_m, Kernel_traits::kNThreads, 0, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

/// One head-dim bucket (64, 96, 128, 256) and direction; each is instantiated in its own translation unit.
template <int Headdim, bool Is_causal>
void fork_intgrid_run_hdim(Fork_intgrid_bwd_params& params, cudaStream_t stream);
template <>
void fork_intgrid_run_hdim<64, true>(Fork_intgrid_bwd_params& params, cudaStream_t stream);
template <>
void fork_intgrid_run_hdim<64, false>(Fork_intgrid_bwd_params& params, cudaStream_t stream);
template <>
void fork_intgrid_run_hdim<96, true>(Fork_intgrid_bwd_params& params, cudaStream_t stream);
template <>
void fork_intgrid_run_hdim<96, false>(Fork_intgrid_bwd_params& params, cudaStream_t stream);
template <>
void fork_intgrid_run_hdim<128, true>(Fork_intgrid_bwd_params& params, cudaStream_t stream);
template <>
void fork_intgrid_run_hdim<128, false>(Fork_intgrid_bwd_params& params, cudaStream_t stream);
template <>
void fork_intgrid_run_hdim<256, true>(Fork_intgrid_bwd_params& params, cudaStream_t stream);
template <>
void fork_intgrid_run_hdim<256, false>(Fork_intgrid_bwd_params& params, cudaStream_t stream);

}  // namespace FLASH_NAMESPACE
