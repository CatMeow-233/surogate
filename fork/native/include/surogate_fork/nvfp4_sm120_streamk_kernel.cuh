// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// T97: the CUTLASS type of the stream-K training NVFP4 GEMM, shared by its launcher
// (fork/native/src/nvfp4_sm120_streamk.cu) and the host probe that prints CUTLASS's decomposition and workspace
// for each shape (fork/native/bench/fp4-streamk/probe.cu). Everything but two template arguments is upstream's
// alpha_ptr::large kernel in csrc/src/recipes/nvfp4/kernels/matmul_cutlass_fp4_sm120.cu: the element types,
// layouts, alignments, 256x128x128 tile, 1x1x1 cluster, StageCountAutoCarveout and the epilogue builder
// arguments. The two that differ:
//   - the mainloop schedule KernelTmaWarpSpecializedCooperative, which is what upstream's KernelScheduleAuto
//     resolves to for this builder (sm120_blockscaled_mma_builder.inl: IsCooperative unless a Pingpong tag is
//     given); named because the stream-K scheduler needs the cooperative kernel;
//   - cutlass::gemm::StreamKScheduler instead of `void` (the static persistent scheduler).

#pragma once

#include <cuda_bf16.h>

#include <cstdint>

#include "cutlass/cutlass.h"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "cute/tensor.hpp"

#if defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED) || defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)

namespace surogate_fork::fp4_sched::sm120 {

using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementC = cutlass::bfloat16_t;
using ElementD = cutlass::bfloat16_t;
using ElementAccumulator = float;
using LayoutATag = cutlass::layout::RowMajor;
using LayoutBTag = cutlass::layout::ColumnMajor;
using LayoutCTag = cutlass::layout::RowMajor;
using LayoutDTag = cutlass::layout::RowMajor;
constexpr int AlignmentA = 32;
constexpr int AlignmentB = 32;
constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
using ArchTag = cutlass::arch::Sm120;
using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
using ClusterShape = cute::Shape<cute::_1, cute::_1, cute::_1>;
using TileShape = cute::Shape<cute::_256, cute::_128, cute::_128>;

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag,
    OperatorClass,
    TileShape,
    ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator,
    ElementAccumulator,
    ElementC,
    LayoutCTag,
    AlignmentC,
    ElementD,
    LayoutDTag,
    AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag,
    OperatorClass,
    ElementA,
    LayoutATag,
    AlignmentA,
    ElementB,
    LayoutBTag,
    AlignmentB,
    ElementAccumulator,
    TileShape,
    ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
        sizeof(typename CollectiveEpilogue::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative>::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>,
                                                        CollectiveMainloop,
                                                        CollectiveEpilogue,
                                                        cutlass::gemm::StreamKScheduler>;

using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

/// The arguments upstream's run_gemm_alpha_ptr builds, plus the device and its SM count (upstream leaves both
/// for CUTLASS to query on every call) and the stream-K decomposition. CUTLASS's default, the heuristic one,
/// stays data-parallel whenever the last wave is at least half full (get_num_sk_tiles in
/// tile_scheduler_params.h, v4.6.1), which covers most of the shapes this kernel is picked for (a single
/// partial wave of 128 of 170 tiles, for one); StreamK splits the last one or two waves' tiles over every SM
/// and still runs data-parallel when the tiles fill whole waves or a tile has at most 8 k-blocks. The reduction
/// is the deterministic one (CUTLASS's default, named here): the partials of a tile are added in a fixed order,
/// so a shape gives the same bits on every run on the same SM count, though not the data-parallel kernel's.
/// Splits stay 1.
inline typename Gemm::Arguments make_arguments(nv_bfloat16* d,
                                               const std::uint8_t* a,
                                               const std::uint8_t* b,
                                               const std::uint8_t* scale_a,
                                               const std::uint8_t* scale_b,
                                               const float* alpha_ptr,
                                               int m,
                                               int n,
                                               int k,
                                               int device_id,
                                               int sm_count) {
    using StrideA = typename GemmKernel::StrideA;
    using StrideB = typename GemmKernel::StrideB;
    using StrideC = typename GemmKernel::StrideC;
    using StrideD = typename GemmKernel::StrideD;
    using Sm1xxBlkScaledConfig = typename GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

    auto stride_A = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
    auto stride_B = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
    auto stride_C = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(m, n, 1));
    auto stride_D = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(m, n, 1));
    auto layout_SFA = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(cute::make_shape(m, n, k, 1));
    auto layout_SFB = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(cute::make_shape(m, n, k, 1));

    typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm,
                                  {m, n, k, 1},
                                  {reinterpret_cast<const typename ElementA::DataType*>(a),
                                   stride_A,
                                   reinterpret_cast<const typename ElementB::DataType*>(b),
                                   stride_B,
                                   reinterpret_cast<const typename ElementA::ScaleFactorType*>(scale_a),
                                   layout_SFA,
                                   reinterpret_cast<const typename ElementB::ScaleFactorType*>(scale_b),
                                   layout_SFB},
                                  {{}, nullptr, stride_C, reinterpret_cast<ElementD*>(d), stride_D}};
    args.epilogue.thread.alpha_ptr = alpha_ptr;
    args.hw_info.device_id = device_id;
    args.hw_info.sm_count = sm_count;
    args.scheduler.decomposition_mode = decltype(args.scheduler.decomposition_mode)::StreamK;
    args.scheduler.reduction_mode = decltype(args.scheduler.reduction_mode)::Deterministic;
    return args;
}

}  // namespace surogate_fork::fp4_sched::sm120

#endif  // CUTLASS_ARCH_MMA_SM120_SUPPORTED || CUTLASS_ARCH_MMA_SM121_SUPPORTED
