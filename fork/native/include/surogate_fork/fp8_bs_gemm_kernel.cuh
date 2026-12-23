// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// The CUTLASS kernel behind surogate_fork::fp8_bs::gemm (fork ledger T110), as a template over the operand types,
// the output type and the matrix instruction, so that fork/native/src/fp8_bs_gemm.cu instantiates the unit-scale
// block-scaled form and the probe (fork/native/bench/fp8-rate) instantiates it beside the plain form: the two
// kernels differ only in the MMA atom.
//
// Layout: the cuBLASLt convention of the dispatcher, kept as is. Problem (M, N, K) with A row-major M x K (the
// cuBLASLt A stored K x M under TRANSA), B column-major K x N (cuBLASLt B, N rows of K), C and D column-major M x N
// with leading dimension M. Both operands are K-major, the only layout the sm_120 FP8 instruction reads.
//
// Mainloop: what CUTLASS's sm_120 builder makes for FP8 (sm120_mma_builder.inl) with the TiledMma built from the
// atom of fp8_unit_scale_mma.cuh: 128 x 128 x 128 tiles, cooperative schedule (two consumer warp groups of 4 x 2
// MMA warps and one TMA producer warp group), stages filling the shared memory left by the epilogue, persistent
// data-parallel tile scheduler, no workspace.
// Epilogue: D = (scale_a * scale_b) * acc + beta * C, beta 0 or 1; with beta 0 the source is not read.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "surogate_fork/fp8_bs_gemm.h"
#include "surogate_fork/fp8_unit_scale_mma.cuh"

// CUTLASS defines these for every pass of a CUDA 12.8+ compiler, so they only say that the templates can be
// instantiated. In a device pass without sm_120a / sm_120f the kernels compile to stubs that trap when launched; a
// launch of such an image does not fail, it traps. Launchers check fp8_bs_arch.cuh's marker first
// (fp8_bs::runnable_on_current_device, moe_fp8::grouped_forward).
#if defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED) || defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)
#define SUROGATE_FORK_FP8_BS_KERNELS 1
#else
#define SUROGATE_FORK_FP8_BS_KERNELS 0
#endif

namespace surogate_fork::fp8_bs::kernel {

/// SMs of the current device, read once per device id (the persistent scheduler sizes its grid with it).
int device_sm_count(int device);

#if SUROGATE_FORK_FP8_BS_KERNELS

using namespace cute;

/// beta * C + (scale_a * scale_b) * acc: CUTLASS's Sm90LinearCombination with a two-pointer alpha
/// (Sm90ScalarBroadcast multiplies its broadcasts) so that no kernel has to multiply the two scales first.
template <class ElementD>
using ScaledLinComb = cutlass::epilogue::fusion::Sm90EVT<
    cutlass::epilogue::fusion::
        Sm90Compute<cutlass::homogeneous_multiply_add, ElementD, float, cutlass::FloatRoundStyle::round_to_nearest>,
    cutlass::epilogue::fusion::Sm90ScalarBroadcast<float, Stride<_0, _0, int64_t>>,  // beta
    cutlass::epilogue::fusion::Sm90SrcFetch<ElementD>,                               // C
    cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::
            Sm90Compute<cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>,
        cutlass::epilogue::fusion::Sm90ScalarBroadcast<float, Stride<_0, _0, int64_t>, 2>,  // scale_a * scale_b
        cutlass::epilogue::fusion::Sm90AccFetch>>;

/// The library's configuration (fp8_bs_gemm.cu): 128 x 128 x 128 cooperative, CUTLASS's sm_120 FP8 default.
using LibraryTile = Shape<_128, _128, _128>;

template <class ElementA,
          class ElementB,
          class ElementD,
          bool kUnitScale,
          class TileShape_ = LibraryTile,
          bool kPingpong = false>
struct DenseGemm {
    using LayoutA = cutlass::layout::RowMajor;
    using LayoutB = cutlass::layout::ColumnMajor;
    using LayoutD = cutlass::layout::ColumnMajor;
    static constexpr int kAlignA = 16;  // elements: 16 bytes of FP8
    static constexpr int kAlignB = 16;
    static constexpr int kAlignD = 128 / cutlass::sizeof_bits<ElementD>::value;

    using TileShape = TileShape_;
    using ClusterShape = Shape<_1, _1, _1>;

    using CollectiveEpilogue =
        typename cutlass::epilogue::collective::CollectiveBuilder<cutlass::arch::Sm120,
                                                                  cutlass::arch::OpClassTensorOp,
                                                                  TileShape,
                                                                  ClusterShape,
                                                                  cutlass::epilogue::collective::EpilogueTileAuto,
                                                                  float,
                                                                  float,
                                                                  ElementD,
                                                                  LayoutD,
                                                                  kAlignD,
                                                                  ElementD,
                                                                  LayoutD,
                                                                  kAlignD,
                                                                  cutlass::epilogue::collective::EpilogueScheduleAuto,
                                                                  ScaledLinComb<ElementD>>::CollectiveOp;

    // sm120_mma_builder.inl, with the TiledMma of the chosen atom: 4 x 2 MMA warps per tile for the cooperative
    // schedule (two consumer warp groups on one tile), 2 x 2 for ping-pong (one warp group per tile).
    using AtomLayout = cute::conditional_t<kPingpong, Layout<Shape<_2, _2, _1>>, Layout<Shape<_4, _2, _1>>>;
    using PermTileM = decltype(cute::min(size<0>(TileShape{}), _128{}));
    using PermTileN = decltype(cute::min(size<1>(TileShape{}), _32{}));
    using TiledMma = decltype(make_tiled_mma(MMA_Atom<MmaOp<ElementA, ElementB, kUnitScale>>{},
                                             AtomLayout{},
                                             Tile<PermTileM, PermTileN, _32>{}));
    static_assert(cutlass::gemm::collective::detail::is_sm120_f8f6f4<TiledMma, ElementA, ElementB>(),
                  "the mainloop must see an F8F6F4 atom (uint8 shared memory, K = 32 per instruction)");
    using SmemLayoutAtom =
        decltype(cutlass::gemm::collective::detail::sm120_rr_smem_selector<uint8_t, decltype(size<2>(TileShape{}))>());
    using SmemCopyAtomA = Copy_Atom<
        decltype(cutlass::gemm::collective::detail::sm120_rr_smem_copy_selector_A<ElementA, ElementB, true>()),
        uint8_t>;
    using SmemCopyAtomB = Copy_Atom<
        decltype(cutlass::gemm::collective::detail::sm120_rr_smem_copy_selector_B<ElementA, ElementB, true>()),
        uint8_t>;
    static constexpr int kStages = cutlass::gemm::collective::detail::sm100_compute_stage_count_or_override<
        cutlass::gemm::collective::detail::sm120_smem_capacity_bytes,
        uint8_t,
        uint8_t,
        TileShape,
        typename cutlass::PipelineTmaUmmaAsync<1>::SharedStorage>(
        cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
            sizeof(typename CollectiveEpilogue::SharedStorage))>{});
    using KernelSchedule = cute::conditional_t<kPingpong,
                                               cutlass::gemm::KernelTmaWarpSpecializedPingpongSm120<2>,
                                               cutlass::gemm::KernelTmaWarpSpecializedCooperativeSm120<2>>;
    using DispatchPolicy = cutlass::gemm::MainloopSm120TmaWarpSpecialized<kStages, 2, ClusterShape, KernelSchedule>;

    using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<DispatchPolicy,
                                                                        TileShape,
                                                                        ElementA,
                                                                        cutlass::gemm::TagToStrideA_t<LayoutA>,
                                                                        ElementB,
                                                                        cutlass::gemm::TagToStrideB_t<LayoutB>,
                                                                        TiledMma,
                                                                        SM90_TMA_LOAD,
                                                                        SmemLayoutAtom,
                                                                        SmemCopyAtomA,
                                                                        cute::identity,
                                                                        SM90_TMA_LOAD,
                                                                        SmemLayoutAtom,
                                                                        SmemCopyAtomB,
                                                                        cute::identity>;

    using GemmKernel =
        cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

    struct Strides {
        typename GemmKernel::StrideA a;
        typename GemmKernel::StrideB b;
        typename GemmKernel::StrideD d;
    };

    /// The strides run() passes, from the kernel's own stride types (the layout tags above): A as (M, K, L), B as
    /// (N, K, L), D as (M, N, L). fork/native/tests/host/fp8_bs_layout_check.cu evaluates them as CuTe layouts against
    /// the dispatcher's cuBLASLt convention.
    static Strides strides(const Problem& p) {
        using StrideA = typename GemmKernel::StrideA;
        using StrideB = typename GemmKernel::StrideB;
        using StrideD = typename GemmKernel::StrideD;
        return {cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(p.m, p.k, 1)),
                cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(p.n, p.k, 1)),
                cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(p.m, p.n, 1))};
    }

    static bool run(const Problem& p,
                    const void* a,
                    const void* b,
                    void* d,
                    const float* scale_a,
                    const float* scale_b,
                    bool accumulate,
                    cudaStream_t stream) {
        const Strides st = strides(p);

        int device = 0;
        if (cudaGetDevice(&device) != cudaSuccess) {
            return false;
        }
        cutlass::KernelHardwareInfo hw_info;
        hw_info.device_id = device;
        hw_info.sm_count = device_sm_count(device);

        auto* d_typed = static_cast<ElementD*>(d);
        typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm,
                                      {p.m, p.n, p.k, 1},
                                      {static_cast<const ElementA*>(a), st.a, static_cast<const ElementB*>(b), st.b},
                                      {{}, d_typed, st.d, d_typed, st.d},
                                      hw_info};
        auto& fusion = args.epilogue.thread;
        // beta: a scalar, 0 (the source is then not loaded) or 1 (accumulate into D in place)
        fusion.op_0.scalars[0] = accumulate ? 1.0f : 0.0f;
        fusion.op_0.scalar_ptrs[0] = nullptr;
        // alpha = scale_a * scale_b, read by the epilogue from device memory
        fusion.op_2.op_0.scalars[0] = 1.0f;
        fusion.op_2.op_0.scalars[1] = 1.0f;
        fusion.op_2.op_0.scalar_ptrs[0] = scale_a;
        fusion.op_2.op_0.scalar_ptrs[1] = scale_b;

        Gemm gemm;
        if (gemm.can_implement(args) != cutlass::Status::kSuccess) {
            return false;
        }
        if (Gemm::get_workspace_size(args) != 0) {
            return false;  // the persistent data-parallel scheduler needs none; never allocate here
        }
        if (gemm.initialize(args, nullptr, stream) != cutlass::Status::kSuccess) {
            return false;
        }
        if (gemm.run(stream) != cutlass::Status::kSuccess) {
            cudaGetLastError();  // e.g. no image for this device at all: leave no error for the caller's checks
            return false;
        }
        return true;
    }
};

#endif  // SUROGATE_FORK_FP8_BS_KERNELS

}  // namespace surogate_fork::fp8_bs::kernel
