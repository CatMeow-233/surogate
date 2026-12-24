#pragma once

// The device side of ledger T145 (surogate_fork/nvfp4_decode_pdl.h): dependent twins of upstream's
// one-token NVFP4 GEMV kernels and the hooks that launch them. Included by the six upstream
// translation units that launch those kernels; each twin is instantiated there, beside the plain
// kernel, with the same Geometry, Schedule, Epilogue and Output.
//
//   nvfp4_gemv_twin          nvfp4_gemv_kernel                  (ops/linear/nvfp4/nvfp4_gemv.cuh)
//   nvfp4_swiglu_gemv_twin   nvfp4_linear_swiglu_decode_kernel  (ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_decode.cu)
//
// Each twin is the upstream kernel's body unchanged behind one prologue call (gemv_enter or
// swiglu_enter): with Prefetch, an L2 prefetch of the code bytes of the rows the warp reads; then
// T89's decode_pdl::enter<true>() (griddepcontrol.wait, then griddepcontrol.launch_dependents).
// Every CTA prefetches, not only the first resident wave: in later CTAs the wait returns at once
// and the prefetch is a redundant L2 request for bytes the body loads right after.
// A twin takes upstream's parameters and one more, prefetch_codes: the hook passes the same codes
// pointer again. The prefetch's inline asm reads that copy, not `codes`: a pointer derived from
// `codes` that reaches an asm statement costs the body's code loads their read-only form
// (LDG.E.64.CONSTANT became LDG.E.64 with nvcc 13.5), and the Prefetch twin would no longer read
// the weights the way upstream's kernel does.
// fork/patches/tests/native/test_nvfp4_decode_pdl.py pins the upstream bodies by digest, checks the
// twins' text against them, and runs fork/tools/pdl_sass_check.py on the compiled twins.

#include "surogate_fork/decode_pdl.cuh"
#include "surogate_fork/nvfp4_decode_pdl.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_gemv.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace surogate_fork::nvfp4_decode_pdl {

// ------------------------------------------------------------------------------------ prologue

/// A hint to bring the L2 line holding `address` in: no register result, no write (SASS CCTL.E.PF2,
/// which pdl_sass_check.py allows before the wait).
__device__ __forceinline__ void prefetch_l2(const std::uint8_t* address) {
    asm volatile("prefetch.global.L2 [%0];" : : "l"(address));
}

/// Every L2 line of each of `rows`' RowBytes code bytes, spread over the warp's lanes.
template <int RowBytes, int Rows>
__device__ __forceinline__ void prefetch_rows(const std::uint8_t* codes, const int (&rows)[Rows]) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const std::uint8_t* row = codes + static_cast<std::int64_t>(rows[r]) * RowBytes;
        const int steps         = prefetch_steps(RowBytes, lane);
        for (int step = 0; step < steps; ++step) { prefetch_l2(row + prefetch_offset(lane, step)); }
        if (lane == 0) { prefetch_l2(row + RowBytes - 1); }
    }
}

template <bool Prefetch, class Geometry, class Schedule>
__device__ __forceinline__ void gemv_enter(const std::uint8_t* codes) {
    if constexpr (Prefetch) {
        const int warp = static_cast<int>(threadIdx.x) >> 5;
        int rows[Schedule::kRowsPerWarp];
#pragma unroll
        for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {
            rows[local_row] = gemv_row(static_cast<int>(blockIdx.x), warp, local_row, Schedule::kRowsPerCta,
                                       Schedule::kRowsPerWarp);
        }
        prefetch_rows<Geometry::kCodeBytesPerRow>(codes, rows);
    }
    decode_pdl::enter<true>();
}

template <bool Prefetch, class Geometry, class Schedule, int Intermediate>
__device__ __forceinline__ void swiglu_enter(const std::uint8_t* codes) {
    if constexpr (Prefetch) {
        const int warp    = static_cast<int>(threadIdx.x) >> 5;
        const int block   = static_cast<int>(blockIdx.x);
        const int rows[2] = {swiglu_row(block, warp, 0, Schedule::kWarpsPerCta, Intermediate),
                             swiglu_row(block, warp, 1, Schedule::kWarpsPerCta, Intermediate)};
        prefetch_rows<Geometry::kCodeBytesPerRow>(codes, rows);
    }
    decode_pdl::enter<true>();
}

// ----------------------------------------------------------------------------------------- twins

// nvfp4_gemv_kernel, body unchanged.
template <bool Prefetch, class Geometry, class Schedule, class Epilogue, class Output>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void nvfp4_gemv_twin(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, float inverse_weight_divisor, Epilogue epilogue,
    Output output, const std::uint8_t* prefetch_codes) {
    using namespace sinfer::ops;
    using namespace sinfer::ops::detail;
    gemv_enter<Prefetch, Geometry, Schedule>(prefetch_codes);
    static_assert((Geometry::kOutputRows % 128) == 0);
    static_assert((Schedule::kRowsPerCta % 4) == 0);
    static_assert((128 % Schedule::kRowsPerCta) == 0);

    __shared__ Nvfp4GemvSharedStorage<Geometry, Schedule> shared;
    constexpr int kCtasPerM128 = 128 / Schedule::kRowsPerCta;
    const int m_tile           = static_cast<int>(blockIdx.x) / kCtasPerM128;
    const int cta_in_tile      = static_cast<int>(blockIdx.x) - m_tile * kCtasPerM128;
    const int rmod_base        = cta_in_tile * (Schedule::kRowsPerCta / 4);
    stage_nvfp4_scales<Geometry, Schedule>(scales, shared, m_tile, rmod_base);

    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int warp      = static_cast<int>(threadIdx.x) >> 5;
    const int flat_row0 = warp * Schedule::kRowsPerWarp;
    int parent_rows[Schedule::kRowsPerWarp];
#pragma unroll
    for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {
        const int flat_row     = flat_row0 + local_row;
        const int rmod         = rmod_base + flat_row / 4;
        const int quartile     = flat_row & 3;
        parent_rows[local_row] = m_tile * 128 + rmod + quartile * 32;
    }

    float accumulators[Schedule::kRowsPerWarp][Schedule::kAccumulatorChains] = {};
    compute_nvfp4_rows<Geometry, Schedule>(x, codes, scales, shared, inverse_weight_divisor,
                                           parent_rows, flat_row0, lane, accumulators);

#pragma unroll
    for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {
        float total = 0.0F;
#pragma unroll
        for (int chain = 0; chain < Schedule::kAccumulatorChains; ++chain) {
            total += accumulators[local_row][chain];
        }
        total = warp_reduce_sum(total);
        if (lane == 0) {
            const int parent_row = parent_rows[local_row];
            output.store(parent_row, 0, epilogue.apply(parent_row, 0, total));
        }
    }
}

// nvfp4_linear_swiglu_decode_kernel, body unchanged; Geometry, Schedule and kIntermediate are the
// names that kernel's file gives them.
template <bool Prefetch, class Geometry, class Schedule, int kIntermediate>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void nvfp4_swiglu_gemv_twin(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, float inverse_weight_divisor, __nv_bfloat16* __restrict__ out,
    const std::uint8_t* prefetch_codes) {
    using namespace sinfer::ops;
    using namespace sinfer::ops::detail;
    swiglu_enter<Prefetch, Geometry, Schedule, kIntermediate>(prefetch_codes);
    __shared__ Nvfp4GemvSharedStorage<Geometry, Schedule> shared;
    constexpr int kCtasPerM128                    = 128 / Schedule::kWarpsPerCta;
    const int block                               = static_cast<int>(blockIdx.x);
    const int m_tile                              = block / kCtasPerM128;
    const int cta_in_tile                         = block - m_tile * kCtasPerM128;
    const int lane                                = static_cast<int>(threadIdx.x) & 31;
    const int warp                                = static_cast<int>(threadIdx.x) >> 5;
    const int flat_pair                           = cta_in_tile * Schedule::kWarpsPerCta + warp;
    const int rmod                                = flat_pair >> 2;
    const int quartile                            = flat_pair & 3;
    const int gate_row                            = m_tile * 128 + rmod + quartile * 32;
    const int parent_rows[Schedule::kRowsPerWarp] = {gate_row, gate_row + kIntermediate};

    float accumulators[Schedule::kRowsPerWarp][Schedule::kAccumulatorChains] = {};
    compute_nvfp4_rows<Geometry, Schedule>(x, codes, scales, shared, inverse_weight_divisor,
                                           parent_rows, warp * Schedule::kRowsPerWarp, lane,
                                           accumulators);

    float gate = 0.0F;
    float up   = 0.0F;
#pragma unroll
    for (int chain = 0; chain < Schedule::kAccumulatorChains; ++chain) {
        gate += accumulators[0][chain];
        up += accumulators[1][chain];
    }
    gate = warp_reduce_sum(gate);
    up   = warp_reduce_sum(up);
    if (lane == 0) { out[gate_row] = __float2bfloat16_rn(silu(gate) * up); }
}

// ---------------------------------------------------------------------------------------- hooks

/// nvfp4_gemv_kernel<Geometry, Schedule> over `blocks` CTAs as a dependent launch, when the switch
/// is on; false (nothing launched) when it is off. The caller passes the arguments of its plain launch.
template <class Geometry, class Schedule, class Epilogue, class Output>
bool gemv(int blocks, const __nv_bfloat16* x, const std::uint8_t* codes, const std::uint8_t* scales,
          float inverse_weight_divisor, Epilogue epilogue, Output output, cudaStream_t stream) {
    const Mode selected = mode();
    if (selected == Mode::Off) { return false; }
    const auto kernel = selected == Mode::Prefetch ? nvfp4_gemv_twin<true, Geometry, Schedule, Epilogue, Output>
                                                   : nvfp4_gemv_twin<false, Geometry, Schedule, Epilogue, Output>;
    CUDA_CHECK(sinfer::pdl::launch_dependent({dim3(static_cast<unsigned>(blocks)), dim3(Schedule::kThreads), 0, stream},
                                             kernel, x, codes, scales, inverse_weight_divisor, epilogue, output, codes));
    count(Kind::Gemv, selected);
    return true;
}

/// nvfp4_linear_swiglu_decode_kernel over `blocks` CTAs as a dependent launch; false as gemv.
template <class Geometry, class Schedule, int Intermediate>
bool swiglu_gemv(int blocks, const __nv_bfloat16* x, const std::uint8_t* codes, const std::uint8_t* scales,
                 float inverse_weight_divisor, __nv_bfloat16* out, cudaStream_t stream) {
    const Mode selected = mode();
    if (selected == Mode::Off) { return false; }
    const auto kernel = selected == Mode::Prefetch ? nvfp4_swiglu_gemv_twin<true, Geometry, Schedule, Intermediate>
                                                   : nvfp4_swiglu_gemv_twin<false, Geometry, Schedule, Intermediate>;
    CUDA_CHECK(sinfer::pdl::launch_dependent({dim3(static_cast<unsigned>(blocks)), dim3(Schedule::kThreads), 0, stream},
                                             kernel, x, codes, scales, inverse_weight_divisor, out, codes));
    count(Kind::SwigluGemv, selected);
    return true;
}

} // namespace surogate_fork::nvfp4_decode_pdl
