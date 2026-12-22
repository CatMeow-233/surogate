// Programmatic dependent launch on the in-house GGUF decode chain (ledger T89); see
// surogate_fork/decode_pdl.h for the switch, the covered kernels and the ordering argument.
//
// Each kernel here is an upstream kernel copied with its body unchanged and one prologue line in
// front of its first statement (decode_pdl::enter<true>, surogate_fork/decode_pdl.cuh):
//
//   rmsnorm_cta_twin      rmsnorm_cta_bf16x2_kernel     (ops/kernel/rmsnorm.cuh)
//   rmsnorm_d2048_twin    rmsnorm_d2048_bf16x2_kernel   (ops/kernel/rmsnorm.cuh)
//   q8_planes_twin        quantize_q8_1_planes_kernel   (ops/linear/ggml/ggml_q8_1.cu)
//   dense_decode_twin     dense_decode_kernel<Codec>    (ops/linear/ggml/ggml_dense_decode.cuh)
//   swiglu_decode_twin    swiglu_decode_kernel<G, U, W> (ops/linear/ggml/ggml_swiglu_decode.cuh)
//
// fork/patches/tests/native/test_decode_pdl.py pins the upstream bodies by digest, compares each
// twin's SASS with the upstream kernel's once ACQBULK and PREEXIT are removed, and runs
// fork/tools/pdl_sass_check.py on every kernel of this file.

#include "surogate_fork/decode_pdl.h"
#include "surogate_fork/decode_pdl.cuh"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/rmsnorm.cuh"
#include "ops/linear/ggml/ggml_dense_decode.cuh"
#include "ops/linear/ggml/ggml_q8_1.h"
#include "ops/linear/ggml/ggml_swiglu_decode.cuh"

#include <cstdlib>
#include <utility>

namespace surogate_fork::decode_pdl {
namespace {

namespace gg = sinfer::ops::detail::ggml;
using sinfer::ops::RmsEpilogue;
using sinfer::ops::kWarpSize;
using gg::QK8_1;

// ----------------------------------------------------------------------------------- twins

// rmsnorm_cta_bf16x2_kernel, body unchanged.
template <RmsEpilogue Epilogue, int Block, int MaxPairsPerThread>
__launch_bounds__(Block) __global__
    void rmsnorm_cta_twin(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                          const __nv_bfloat162* z, __nv_bfloat162* out, std::int32_t d,
                          std::int64_t rows, float eps) {
    using namespace sinfer::ops;
    enter<true>();
    static_assert(Block % kWarpSize == 0);
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }

    const int pairs             = d / 2;
    const std::int64_t row_base = row * static_cast<std::int64_t>(pairs);
    __nv_bfloat162 values[MaxPairsPerThread];
    float2 gains[MaxPairsPerThread], operands[MaxPairsPerThread];
    float sum = 0.0f;

#pragma unroll
    for (int k = 0; k < MaxPairsPerThread; ++k) {
        const int pair = static_cast<int>(threadIdx.x) + k * Block;
        if (pair < pairs) {
            values[k]       = x[row_base + pair];
            gains[k]        = rmsnorm_gain2<Epilogue>(weight, pair);
            operands[k]     = float2{0.0f, 0.0f};
            if constexpr (kRmsEpilogueReadsOperand<Epilogue>) {
                operands[k] = __bfloat1622float2(z[row_base + pair]);
            }
            const float2 xf = __bfloat1622float2(values[k]);
            sum += xf.x * xf.x + xf.y * xf.y;
        }
    }

    __shared__ float warp_sums[Block / kWarpSize];
    __shared__ float inv_shared;
    const float block_sum = block_reduce_sum<Block>(sum, warp_sums);
    if (threadIdx.x == 0) { inv_shared = rsqrtf(block_sum / static_cast<float>(d) + eps); }
    __syncthreads();
    const float inv = inv_shared;

#pragma unroll
    for (int k = 0; k < MaxPairsPerThread; ++k) {
        const int pair = static_cast<int>(threadIdx.x) + k * Block;
        if (pair < pairs) {
            const float2 xf = __bfloat1622float2(values[k]);
            const float2 wf = gains[k];
            const float2 zf = operands[k];
            out[row_base + pair] =
                __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(xf.x, inv, wf.x, zf.x),
                                      rmsnorm_epilogue<Epilogue>(xf.y, inv, wf.y, zf.y));
        }
    }
}

// rmsnorm_d2048_bf16x2_kernel, body unchanged.
template <RmsEpilogue Epilogue>
__launch_bounds__(512) __global__
    void rmsnorm_d2048_twin(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                            const __nv_bfloat162* z, __nv_bfloat162* out, std::int64_t rows,
                            float eps) {
    using namespace sinfer::ops;
    enter<true>();
    constexpr int kBlock       = 512;
    constexpr int kPairsPerRow = 1024;
    const std::int64_t row     = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }

    const std::int64_t row_base = row * kPairsPerRow;
    const int pair0             = static_cast<int>(threadIdx.x);
    const int pair1             = pair0 + kBlock;
    const __nv_bfloat162 value0 = x[row_base + pair0];
    const __nv_bfloat162 value1 = x[row_base + pair1];
    const float2 w0 = rmsnorm_gain2<Epilogue>(weight, pair0);
    const float2 w1 = rmsnorm_gain2<Epilogue>(weight, pair1);
    float2 z0{0.0f, 0.0f};
    float2 z1{0.0f, 0.0f};
    if constexpr (kRmsEpilogueReadsOperand<Epilogue>) {
        z0 = __bfloat1622float2(z[row_base + pair0]);
        z1 = __bfloat1622float2(z[row_base + pair1]);
    }
    const float2 x0             = __bfloat1622float2(value0);
    const float2 x1             = __bfloat1622float2(value1);
    const float local_sum       = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;

    __shared__ float warp_sums[kBlock / kWarpSize];
    __shared__ float inv_shared;
    const float sum = block_reduce_sum<kBlock>(local_sum, warp_sums);
    if (threadIdx.x == 0) { inv_shared = rsqrtf(sum * (1.0f / 2048.0f) + eps); }
    __syncthreads();
    const float inv = inv_shared;

    out[row_base + pair0] =
        __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(x0.x, inv, w0.x, z0.x),
                              rmsnorm_epilogue<Epilogue>(x0.y, inv, w0.y, z0.y));
    out[row_base + pair1] =
        __floats2bfloat162_rn(rmsnorm_epilogue<Epilogue>(x1.x, inv, w1.x, z1.x),
                              rmsnorm_epilogue<Epilogue>(x1.y, inv, w1.y, z1.y));
}

// quantize_q8_1_planes_kernel, body unchanged.
__global__ void q8_planes_twin(const __nv_bfloat16* __restrict__ x, std::int8_t* __restrict__ codes,
                               __half2* __restrict__ ds, const int k) {
    using namespace sinfer::ops;
    enter<true>();
    const int i0 = static_cast<int>(blockDim.x) * blockIdx.x + threadIdx.x;
    const int t  = blockIdx.y;
    if (i0 >= k) { return; }
    const float xi = __bfloat162float(x[static_cast<std::size_t>(t) * k + i0]);
    float amax = fabsf(xi);
    amax = warp_max(amax);
    const float d  = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : static_cast<int8_t>(roundf(xi / d));
    codes[static_cast<std::size_t>(t) * k + i0] = q;
    const float sum = d * static_cast<float>(warp_sum(static_cast<int>(q)));
    if ((i0 % QK8_1) == 0) {
        ds[static_cast<std::size_t>(t) * (k / QK8_1) + i0 / QK8_1] = __floats2half2_rn(d, sum);
    }
}

// dense_decode_kernel<Codec>, body unchanged.
template <class Codec>
__global__ __launch_bounds__(32) void dense_decode_twin(
    const typename Codec::Block* __restrict__ weights, const std::int8_t* __restrict__ codes,
    const __half2* __restrict__ ds, int rows, int k, __nv_bfloat16* out, bool accumulate) {
    using namespace gg;
    enter<true>();
    const int row = blockIdx.x, token = blockIdx.y;
    if (row >= rows) { return; }
    const float acc = dense_k_dot<Codec>(weights + static_cast<std::int64_t>(row) * (k / QK_K),
                                         codes + static_cast<std::int64_t>(token) * k,
                                         ds + static_cast<std::int64_t>(token) * (k / 32), k);
    if ((threadIdx.x & 31) == 0) {
        const auto i = static_cast<std::int64_t>(token) * rows + row;
        out[i]       = __float2bfloat16_rn(acc + (accumulate ? __bfloat162float(out[i]) : 0.0f));
    }
}

// swiglu_decode_kernel<Gate, Up, Warps>, body unchanged.
template <GgmlType Gate, GgmlType Up, int Warps = 4>
__global__ __launch_bounds__(Warps * 32) void swiglu_decode_twin(const uint8_t* gate, const uint8_t* up,
                                                          const int8_t* codes, const __half2* ds,
                                                          int rows, int k, int tokens,
                                                          __nv_bfloat16* out) {
    using namespace gg;
    using sinfer::ops::swiglu_clamped;
    enter<true>();
    static_assert(Warps == 2 || Warps == 4);
    constexpr int tile_rows = Warps / 2;
    __shared__ __nv_bfloat16 halves[Warps];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = blockIdx.x * tile_rows + warp / 2, token = blockIdx.y;
    float value = 0;
    if (row < rows) {
        const auto* x      = codes + int64_t(token) * k;
        const auto* scales = ds + int64_t(token) * (k / 32);
        if ((warp & 1) == 0) {
            value = swiglu_row_dot<Gate>(
                gate + int64_t(row) * (k / block_values(Gate)) * block_bytes(Gate), x, scales, k);
        } else {
            value = swiglu_row_dot<Up>(
                up + int64_t(row) * (k / block_values(Up)) * block_bytes(Up), x, scales, k);
        }
    }
    if (lane == 0) { halves[warp] = __float2bfloat16_rn(value + 0.0f); }
    __syncthreads();
    const int output_row = blockIdx.x * tile_rows + threadIdx.x;
    if (threadIdx.x < tile_rows && output_row < rows) {
        out[int64_t(token) * rows + output_row] = __float2bfloat16_rn(
            swiglu_clamped(__bfloat162float(halves[2 * threadIdx.x]),
                           __bfloat162float(halves[2 * threadIdx.x + 1]), 0.0f));
    }
}

// ----------------------------------------------------------------------------------- launches

thread_local LaunchCounts counts;

template <class... KernelArgs, class... CallArgs>
void launch(Kind kind, dim3 grid, dim3 block, cudaStream_t stream, void (*kernel)(KernelArgs...),
            CallArgs&&... args) {
    CUDA_CHECK(sinfer::pdl::launch_dependent({grid, block, 0, stream}, kernel,
                                             std::forward<CallArgs>(args)...));
    count(kind);
}

template <RmsEpilogue Epilogue>
void launch_norm(int block, const __nv_bfloat162* x, const __nv_bfloat162* weight,
                 __nv_bfloat162* out, std::int32_t d, std::int64_t rows, float eps,
                 cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned int>(rows));
    const __nv_bfloat162* z = nullptr; // Plain and Offset read no operand
    if (block == 128) {
        launch(Kind::RmsNormCta, grid, 128, stream,
               rmsnorm_cta_twin<Epilogue, 128, norm_max_pairs(128)>, x, weight, z, out, d, rows, eps);
    } else if (block == 256) {
        launch(Kind::RmsNormCta, grid, 256, stream,
               rmsnorm_cta_twin<Epilogue, 256, norm_max_pairs(256)>, x, weight, z, out, d, rows, eps);
    } else {
        launch(Kind::RmsNormCta, grid, 512, stream,
               rmsnorm_cta_twin<Epilogue, 512, norm_max_pairs(512)>, x, weight, z, out, d, rows, eps);
    }
}

template <GgmlType Gate>
bool launch_swiglu(GgmlType up_type, dim3 grid, const std::uint8_t* g, const std::uint8_t* u,
                   const std::int8_t* codes, const __half2* ds, int rows, int k, int tokens,
                   __nv_bfloat16* out, cudaStream_t stream) {
    constexpr int kWarps = 2; // swiglu_decode_launch's scalar route for K-quant pairs
    switch (up_type) {
    case GgmlType::Q4_K:
        launch(Kind::SwigluDecode, grid, kWarps * 32, stream,
               swiglu_decode_twin<Gate, GgmlType::Q4_K, kWarps>, g, u, codes, ds, rows, k, tokens, out);
        return true;
    case GgmlType::Q5_K:
        launch(Kind::SwigluDecode, grid, kWarps * 32, stream,
               swiglu_decode_twin<Gate, GgmlType::Q5_K, kWarps>, g, u, codes, ds, rows, k, tokens, out);
        return true;
    case GgmlType::Q6_K:
        launch(Kind::SwigluDecode, grid, kWarps * 32, stream,
               swiglu_decode_twin<Gate, GgmlType::Q6_K, kWarps>, g, u, codes, ds, rows, k, tokens, out);
        return true;
    default: return false;
    }
}

} // namespace

bool enabled() noexcept {
    static const bool on = switch_value_on(std::getenv("SUROGATE_FORK_SERVE_DECODE_PDL")) &&
                           sinfer::pdl::pdl_supported();
    return on;
}

void count(Kind kind) noexcept { ++counts.by_kind[static_cast<int>(kind)]; }

LaunchCounts launch_counts() noexcept { return counts; }

bool rmsnorm_cta(bool unit_offset, int block, const __nv_bfloat162* x, const __nv_bfloat162* weight,
                 __nv_bfloat162* out, std::int32_t d, std::int64_t rows, float eps,
                 cudaStream_t stream) {
    if (!decode_width(rows) || !norm_block(block) || !enabled()) { return false; }
    if (unit_offset) {
        launch_norm<RmsEpilogue::Offset>(block, x, weight, out, d, rows, eps, stream);
    } else {
        launch_norm<RmsEpilogue::Plain>(block, x, weight, out, d, rows, eps, stream);
    }
    return true;
}

bool rmsnorm_d2048(const __nv_bfloat162* x, const __nv_bfloat162* weight, __nv_bfloat162* out,
                   std::int64_t rows, float eps, cudaStream_t stream) {
    if (!decode_width(rows) || !enabled()) { return false; }
    const __nv_bfloat162* z = nullptr;
    launch(Kind::RmsNormD2048, dim3(static_cast<unsigned int>(rows)), 512, stream,
           rmsnorm_d2048_twin<RmsEpilogue::Plain>, x, weight, z, out, rows, eps);
    return true;
}

bool q8_planes(const __nv_bfloat16* x, std::int32_t k, std::int32_t tokens, std::int8_t* codes,
               __half2* ds, cudaStream_t stream) {
    if (!decode_width(tokens) || !enabled()) { return false; }
    constexpr int kThreads = 256; // quantize_q8_1_planes_launch's block
    const dim3 grid(static_cast<unsigned>((k + kThreads - 1) / kThreads), static_cast<unsigned>(tokens));
    launch(Kind::Q8Planes, grid, kThreads, stream, q8_planes_twin, x, codes, ds, k);
    return true;
}

bool dense_decode(GgmlType type, const void* blocks, const std::int8_t* codes, const __half2* ds,
                  std::int32_t rows, std::int32_t k, std::int32_t tokens, __nv_bfloat16* out,
                  bool accumulate, cudaStream_t stream) {
    if (!decode_width(tokens) || !enabled()) { return false; }
    const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(tokens));
    const auto run = [&]<class Codec>() {
        launch(Kind::DenseDecode, grid, 32, stream, dense_decode_twin<Codec>,
               static_cast<const typename Codec::Block*>(blocks), codes, ds, rows, k, out, accumulate);
    };
    switch (type) {
    case GgmlType::Q4_K: run.template operator()<gg::GgmlQ4KPrefill>(); return true;
    case GgmlType::Q5_K: run.template operator()<gg::GgmlQ5KPrefill>(); return true;
    case GgmlType::Q6_K: run.template operator()<gg::GgmlQ6KPrefill>(); return true;
    default: return false;
    }
}

bool swiglu_decode(GgmlType gate_type, const void* gate, GgmlType up_type, const void* up,
                   const std::int8_t* codes, const __half2* ds, std::int32_t rows, std::int32_t k,
                   std::int32_t tokens, __nv_bfloat16* out, cudaStream_t stream) {
    if (!decode_width(tokens) || !enabled()) { return false; }
    constexpr int kTileRows = 1; // Warps / 2 with Warps = 2
    const dim3 grid(static_cast<unsigned>((rows + kTileRows - 1) / kTileRows), static_cast<unsigned>(tokens));
    const auto* g = static_cast<const std::uint8_t*>(gate);
    const auto* u = static_cast<const std::uint8_t*>(up);
    switch (gate_type) {
    case GgmlType::Q4_K:
        return launch_swiglu<GgmlType::Q4_K>(up_type, grid, g, u, codes, ds, rows, k, tokens, out, stream);
    case GgmlType::Q5_K:
        return launch_swiglu<GgmlType::Q5_K>(up_type, grid, g, u, codes, ds, rows, k, tokens, out, stream);
    case GgmlType::Q6_K:
        return launch_swiglu<GgmlType::Q6_K>(up_type, grid, g, u, codes, ds, rows, k, tokens, out, stream);
    default: return false;
    }
}

} // namespace surogate_fork::decode_pdl
