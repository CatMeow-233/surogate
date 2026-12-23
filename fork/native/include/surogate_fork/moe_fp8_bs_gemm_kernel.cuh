// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// The grouped kernel behind surogate_fork::moe_fp8::grouped_forward (fork ledger T112), a template over the matrix
// instruction so that the probe (fork/native/bench/fp8-rate) can time the unit-scale form beside the plain one.
//
// One group per expert (empty experts included, so group index = expert id = the per-group scale's index):
//   D_e (rows_e x N, row-major, ld N) = scale_w[e] * scale_in * A_e (rows_e x K, row-major) * W_e^T (W_e: N x K)
// i.e. CUTLASS A = the expert's permuted E4M3 rows, B = its E4M3 weight read as a column-major K x N matrix, both
// K-major. Mainloop: CUTLASS's sm_120 ptr-array builder (sm120_array_mma_builder.inl) with the unit-scale atom,
// 128 x 128 x 128 tiles, cooperative schedule. Epilogue: no source; alpha from Sm90ScalarBroadcastPtrArray with two
// strided broadcasts (scale_w with group stride 1, scale_in with stride 0), rounded once to BF16.
// The problem shapes, pointers and strides are written on the device by build_grouped_args from expert_offsets; the
// host passes no problem shapes, so the persistent group scheduler launches one CTA per SM and reads the shapes there.
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "surogate_fork/fp8_unit_scale_mma.cuh"
#include "surogate_fork/moe_fp8_bs_gemm.h"

// Defined in every pass of a CUDA 12.8+ compiler: the templates can be instantiated, nothing more. Outside an
// sm_120a / sm_120f device pass the kernel is a trapping stub; moe_fp8_bs_gemm.cu checks fp8_bs_arch.cuh's marker
// before any launch.
#if defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED) || defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)
#define SUROGATE_FORK_MOE_FP8_KERNELS 1
#else
#define SUROGATE_FORK_MOE_FP8_KERNELS 0
#endif

namespace surogate_fork::moe_fp8::kernel {

#if SUROGATE_FORK_MOE_FP8_KERNELS

using namespace cute;

template <bool kUnitScale>
struct GroupedGemm {
    using ElementA = cutlass::float_e4m3_t;
    using ElementB = cutlass::float_e4m3_t;
    using ElementD = cutlass::bfloat16_t;
    using LayoutA = cutlass::layout::RowMajor;
    using LayoutB = cutlass::layout::ColumnMajor;
    using LayoutD = cutlass::layout::RowMajor;
    static constexpr int kAlign = 16;
    static constexpr int kAlignD = 8;
    using TileShape = Shape<_128, _128, _128>;
    using ClusterShape = Shape<_1, _1, _1>;
    using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;

    // (scale_w[e] * scale_in) * acc
    using Fusion = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::
            Sm90Compute<cutlass::multiplies, ElementD, float, cutlass::FloatRoundStyle::round_to_nearest>,
        cutlass::epilogue::fusion::Sm90ScalarBroadcastPtrArray<float, Stride<_0, _0, int64_t>, 2>,
        cutlass::epilogue::fusion::Sm90AccFetch>;

    using CollectiveEpilogue =
        typename cutlass::epilogue::collective::CollectiveBuilder<cutlass::arch::Sm120,
                                                                  cutlass::arch::OpClassTensorOp,
                                                                  TileShape,
                                                                  ClusterShape,
                                                                  cutlass::epilogue::collective::EpilogueTileAuto,
                                                                  float,
                                                                  float,
                                                                  void,
                                                                  LayoutD*,
                                                                  kAlignD,
                                                                  ElementD,
                                                                  LayoutD*,
                                                                  kAlignD,
                                                                  cutlass::epilogue::collective::EpilogueScheduleAuto,
                                                                  Fusion>::CollectiveOp;

    using TiledMma = decltype(make_tiled_mma(MMA_Atom<fp8_bs::MmaOp<ElementA, ElementB, kUnitScale>>{},
                                             Layout<Shape<_4, _2, _1>>{},
                                             Tile<_128, _32, _32>{}));
    using SmemLayoutAtom = decltype(cutlass::gemm::collective::detail::sm120_rr_smem_selector<uint8_t, _128>());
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
    using KernelSchedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperativeSm120<2>;
    using DispatchPolicy =
        cutlass::gemm::MainloopSm120ArrayTmaWarpSpecialized<kStages, 2, ClusterShape, KernelSchedule>;
    using StrideA = cutlass::gemm::TagToStrideA_t<LayoutA*>;
    using StrideB = cutlass::gemm::TagToStrideB_t<LayoutB*>;

    using CollectiveMainloop = cutlass::gemm::collective::CollectiveMma<DispatchPolicy,
                                                                        TileShape,
                                                                        ElementA,
                                                                        StrideA,
                                                                        ElementB,
                                                                        StrideB,
                                                                        TiledMma,
                                                                        SM90_TMA_LOAD,
                                                                        SmemLayoutAtom,
                                                                        SmemCopyAtomA,
                                                                        cute::identity,
                                                                        SM90_TMA_LOAD,
                                                                        SmemLayoutAtom,
                                                                        SmemCopyAtomB,
                                                                        cute::identity>;

    using GemmKernel = cutlass::gemm::kernel::GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

    using StrideAValue = cute::remove_pointer_t<StrideA>;
    using StrideBValue = cute::remove_pointer_t<StrideB>;
    using StrideDValue = cute::remove_pointer_t<typename Gemm::GemmKernel::InternalStrideD>;
    static_assert(sizeof(StrideAValue) <= 3 * sizeof(int64_t) && sizeof(StrideBValue) <= 3 * sizeof(int64_t) &&
                      sizeof(StrideDValue) <= 3 * sizeof(int64_t),
                  "moe_fp8_arg_bytes reserves three int64 per stride");

    /// One group's arguments, in elements from the bases of the permuted rows, the expert image and the output:
    /// A_e = rows [start, start + rows) of the K-wide E4M3 rows (row-major, ld K), B_e = expert e's N x K weight read
    /// as (N, K), D_e = the same rows of the N-wide output (row-major, ld N). build_grouped_args writes exactly this;
    /// fork/native/tests/host/fp8_bs_layout_check.cu evaluates the strides as CuTe layouts against the MoE buffers.
    struct ExpertArgs {
        typename ProblemShape::UnderlyingProblemShape shape;
        std::size_t a_offset;
        std::size_t b_offset;
        std::size_t d_offset;
        StrideAValue sa;
        StrideBValue sb;
        StrideDValue sd;
    };

    CUTE_HOST_DEVICE static ExpertArgs expert_args(int e, int start, int rows, int n, int k) {
        ExpertArgs x{cute::make_shape(rows, n, k),
                     static_cast<std::size_t>(start) * k,
                     static_cast<std::size_t>(e) * n * k,
                     static_cast<std::size_t>(start) * n,
                     StrideAValue{},
                     StrideBValue{},
                     StrideDValue{}};
        cute::get<0>(x.sa) = k;  // A row-major rows x K
        cute::get<0>(x.sb) = k;  // B column-major K x N: column stride K
        cute::get<0>(x.sd) = n;  // D row-major rows x N
        return x;
    }

    /// The argument arrays inside the caller's scratch, at moe_fp8_arg_bytes' offsets.
    struct Arrays {
        typename ProblemShape::UnderlyingProblemShape* shapes;
        const ElementA** a;
        const ElementB** b;
        ElementD** d;
        StrideAValue* sa;
        StrideBValue* sb;
        StrideDValue* sd;
    };

    static Arrays carve(void* scratch, int num_experts) {
        auto round = [](std::size_t b) {
            return (b + 255) & ~std::size_t{255};
        };
        const std::size_t e = static_cast<std::size_t>(num_experts);
        auto* p = static_cast<std::byte*>(scratch);
        Arrays arr;
        arr.shapes = reinterpret_cast<typename ProblemShape::UnderlyingProblemShape*>(p);
        p += round(e * 3 * sizeof(int32_t));
        arr.a = reinterpret_cast<const ElementA**>(p);
        p += round(e * sizeof(void*));
        arr.b = reinterpret_cast<const ElementB**>(p);
        p += round(e * sizeof(void*));
        arr.d = reinterpret_cast<ElementD**>(p);
        p += round(e * sizeof(void*));
        arr.sa = reinterpret_cast<StrideAValue*>(p);
        p += round(e * 3 * sizeof(int64_t));
        arr.sb = reinterpret_cast<StrideBValue*>(p);
        p += round(e * 3 * sizeof(int64_t));
        arr.sd = reinterpret_cast<StrideDValue*>(p);
        return arr;
    }
};

/// One thread per expert: shape (rows_e, N, K), pointers at the expert's first row / weight, packed strides.
template <class G>
__global__ void build_grouped_args(typename G::Arrays arr,
                                   int num_experts,
                                   int n,
                                   int k,
                                   const int* offsets,
                                   const uint8_t* inp,
                                   const uint8_t* w,
                                   cutlass::bfloat16_t* out) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_experts) {
        return;
    }
    const int start = offsets[e];
    const typename G::ExpertArgs x = G::expert_args(e, start, offsets[e + 1] - start, n, k);
    arr.shapes[e] = x.shape;
    arr.a[e] = reinterpret_cast<const typename G::ElementA*>(inp + x.a_offset);  // one byte per E4M3 element
    arr.b[e] = reinterpret_cast<const typename G::ElementB*>(w + x.b_offset);
    arr.d[e] = out + x.d_offset;
    arr.sa[e] = x.sa;
    arr.sb[e] = x.sb;
    arr.sd[e] = x.sd;
}

template <bool kUnitScale>
bool run_grouped(const Call& call,
                 const Operands& ops,
                 void* scratch,
                 std::size_t scratch_bytes,
                 int sm_count,
                 cudaStream_t stream) {
    using G = GroupedGemm<kUnitScale>;
    using Gemm = typename G::Gemm;
    const std::size_t args_bytes = moe_fp8_arg_bytes(call.num_experts);
    if (scratch_bytes < args_bytes) {
        return false;
    }
    typename G::Arrays arr = G::carve(scratch, call.num_experts);
    build_grouped_args<G>
        <<<(call.num_experts + 127) / 128, 128, 0, stream>>>(arr,
                                                             call.num_experts,
                                                             call.n,
                                                             call.k,
                                                             ops.expert_offsets,
                                                             static_cast<const uint8_t*>(ops.inp_e4m3),
                                                             static_cast<const uint8_t*>(ops.w_e4m3),
                                                             static_cast<cutlass::bfloat16_t*>(ops.out_bf16));
    if (cudaPeekAtLastError() != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    int device = 0;
    cudaGetDevice(&device);
    cutlass::KernelHardwareInfo hw_info;
    hw_info.device_id = device;
    hw_info.sm_count = sm_count;

    typename Gemm::Arguments args;
    args.mode = cutlass::gemm::GemmUniversalMode::kGrouped;
    args.problem_shape = {call.num_experts, arr.shapes, nullptr};
    args.mainloop = {arr.a, arr.sa, arr.b, arr.sb};
    args.epilogue.ptr_C = nullptr;
    args.epilogue.dC = nullptr;
    args.epilogue.ptr_D = arr.d;
    args.epilogue.dD = arr.sd;
    auto& alpha = args.epilogue.thread.op_0;
    alpha.scalars[0] = 1.0f;
    alpha.scalars[1] = 1.0f;
    alpha.scalar_ptrs[0] = ops.w_scales;   // scale_w[e]: group stride 1
    alpha.scalar_ptrs[1] = ops.inp_scale;  // scale_in: the same for every group
    alpha.scalar_ptr_arrays[0] = nullptr;
    alpha.scalar_ptr_arrays[1] = nullptr;
    alpha.dScalar[0] = {_0{}, _0{}, 1};
    alpha.dScalar[1] = {_0{}, _0{}, 0};
    args.hw_info = hw_info;

    Gemm gemm;
    if (gemm.can_implement(args) != cutlass::Status::kSuccess) {
        return false;
    }
    const std::size_t ws = Gemm::get_workspace_size(args);
    if (args_bytes + ws > scratch_bytes) {
        return false;
    }
    void* workspace = ws ? static_cast<std::byte*>(scratch) + args_bytes : nullptr;
    if (gemm.initialize(args, workspace, stream) != cutlass::Status::kSuccess) {
        return false;
    }
    if (gemm.run(stream) != cutlass::Status::kSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

/// Bytes CUTLASS asks for besides the argument arrays (per-SM tensor maps), for sm_count SMs.
std::size_t grouped_workspace_bytes(int num_experts, int sm_count);

#endif  // SUROGATE_FORK_MOE_FP8_KERNELS

}  // namespace surogate_fork::moe_fp8::kernel
