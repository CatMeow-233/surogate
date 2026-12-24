// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// T141: the stream-K twin of the sm_12x block-scaled FP8 GEMM's 128-token tile (surogate_fork/fp8bs_streamk.h has the
// switch, the rule and why). WideStreamK is upstream's Wide<WithResidual, false> definition
// (csrc/src/serve/ops/linear/fp8_block/fp8_block_sm120_gemm.cuh) with CUTLASS's StreamKScheduler as GemmUniversal's
// fourth parameter (BlockwiseGemm's TileScheduler, the first hunk); mainloop, epilogue, tile, stage count and the
// arguments launch_blockwise builds are upstream's. launch_blockwise hands those arguments to fork_run (the second
// hunk), which sets the decomposition and deterministic reduction (configure), takes the stream's workspace, then
// initialises and runs the adapter as upstream does.
//
// Included by fork/native/serve/fp8bs_streamk_wide.cu (the launch) and fork/native/bench/fp8bs-streamk/probe.cu (the
// decomposition CUTLASS computes for these exact types, without a GPU). CUTLASS is header-only and heavy: nothing
// else includes it.
#pragma once

#include "ops/linear/fp8_block/fp8_block_sm120_gemm.cuh"

#include "surogate_fork/fp8bs_streamk_launch.h"

#include <type_traits>

namespace sinfer::ops::detail::fp8_block::sm120 {

// clang-format off
template <bool WithResidual, bool Force>
struct WideStreamK : BlockwiseGemm<WithResidual, false, Shape<_128, _128, _128>, Cooperative, false,
                                   cutlass::gemm::StreamKScheduler> {
    using Base = BlockwiseGemm<WithResidual, false, Shape<_128, _128, _128>, Cooperative, false,
                               cutlass::gemm::StreamKScheduler>;
    using Gemm = typename Base::Gemm;
    using ForkStreamK = void; // the hook in launch_blockwise hands the arguments to fork_run

    /// `force`: DecompositionMode::StreamK, else CUTLASS's heuristic; the reduction is always deterministic.
    static void configure(typename Gemm::Arguments& args) {
        using DecompositionMode = decltype(args.scheduler.decomposition_mode);
        using ReductionMode     = decltype(args.scheduler.reduction_mode);
        args.scheduler.decomposition_mode = Force ? DecompositionMode::StreamK : DecompositionMode::Heuristic;
        args.scheduler.reduction_mode     = ReductionMode::Deterministic;
    }

    static bool fork_run(typename Gemm::Arguments& args, cudaStream_t stream) {
        configure(args);
        static thread_local Gemm gemm;
        if (gemm.can_implement(args) != cutlass::Status::kSuccess) { return false; }
        void* workspace = nullptr;
        if (const std::size_t bytes = Gemm::get_workspace_size(args); bytes != 0) {
            workspace = surogate_fork::fp8bs_streamk::workspace(bytes, stream);
            if (workspace == nullptr) { return false; }
        }
        if (gemm.initialize(args, workspace, stream) != cutlass::Status::kSuccess) { return false; }
        return gemm.run(stream) == cutlass::Status::kSuccess;
    }
};
// clang-format on

// The twin is upstream's Wide definition but for the scheduler.
static_assert(std::is_same_v<typename WideStreamK<false, false>::CollectiveMainloop,
                             typename Wide<false, false>::CollectiveMainloop>);
static_assert(std::is_same_v<typename WideStreamK<true, false>::CollectiveEpilogue,
                             typename Wide<true, false>::CollectiveEpilogue>);
static_assert(std::is_same_v<typename WideStreamK<false, true>::GemmKernel, typename WideStreamK<false, false>::GemmKernel>);

}  // namespace sinfer::ops::detail::fp8_block::sm120
