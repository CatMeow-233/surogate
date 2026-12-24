// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Frozen routed experts on the unit-scale block-scaled FP8 instruction (fork ledger T112): the switch, the scratch
// size and the launcher of the grouped kernel in surogate_fork/moe_fp8_bs_gemm_kernel.cuh. The executor-side entry
// is moe_fp8_bs_dispatch.cpp. Compiled into surogate-common by fork/native/cmake/fork_native.cmake.

#include "surogate_fork/moe_fp8_bs_gemm.h"

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

#include "surogate_fork/fp8_bs_arch.cuh"         // this translation unit's own image marker
#include "surogate_fork/fp8_bs_gemm_kernel.cuh"  // kernel::device_sm_count (fp8_bs_gemm.cu)
#include "surogate_fork/moe_fp8_bs_gemm_kernel.cuh"

namespace surogate_fork::moe_fp8 {

ExpertGemm selected() {
    static const ExpertGemm backend = [] {
        const char* value = std::getenv("SUROGATE_FORK_MOE_EXPERT_GEMM");
        ExpertGemm b = expert_gemm_from_value(value);
        if (b == ExpertGemm::Invalid) {
            std::fprintf(stderr,
                         "[moe fp8] SUROGATE_FORK_MOE_EXPERT_GEMM=%s is not bf16 or fp8_bs; keeping BF16 experts\n",
                         value);
            b = ExpertGemm::Bf16;
        } else if (b == ExpertGemm::Fp8Bs) {
            std::fprintf(stderr,
                         "[moe fp8] SUROGATE_FORK_MOE_EXPERT_GEMM=fp8_bs: frozen expert forwards run the unit-scale "
                         "FP8 grouped GEMM (%s)\n",
                         SUROGATE_FORK_MOE_FP8_KERNELS ? "where the device's image has it: the first expert forward says"
                                                       : "not built for this architecture: BF16 stays");
        }
        return b;
    }();
    return backend;
}

#if SUROGATE_FORK_MOE_FP8_KERNELS
namespace {

/// Compute capability 12.x and an image with the real sm_120 grouped kernel (fp8_bs_arch.cuh): a build that only
/// carries older PTX would JIT CUTLASS's trapping stub.
/// Both checks say once per device what they found (the word the start-up line points to).
bool runnable_on(int device) {
    return fp8_bs::arch::device_is_sm12x(device, "[moe fp8] SUROGATE_FORK_MOE_EXPERT_GEMM=fp8_bs", "BF16 experts") &&
           fp8_bs::arch::loaded_image_has_kernels(device, "[moe fp8] SUROGATE_FORK_MOE_EXPERT_GEMM=fp8_bs",
                                                  "BF16 experts");
}

}  // namespace

namespace kernel {

std::size_t grouped_workspace_bytes(int num_experts, int sm_count) {
    using Gemm = typename GroupedGemm<true>::Gemm;
    typename Gemm::Arguments args;
    args.mode = cutlass::gemm::GemmUniversalMode::kGrouped;
    args.problem_shape = {num_experts, nullptr, nullptr};
    args.hw_info.sm_count = sm_count;
    return Gemm::get_workspace_size(args);
}

}  // namespace kernel
#endif

std::size_t grouped_scratch_bytes(int num_experts) {
#if SUROGATE_FORK_MOE_FP8_KERNELS
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    if (!runnable_on(device)) {
        return 0;  // the caller keeps BF16 before it fills the image or quantizes anything
    }
    const int sms = fp8_bs::kernel::device_sm_count(device);
    return moe_fp8_arg_bytes(num_experts) + kernel::grouped_workspace_bytes(num_experts, sms);
#else
    (void)num_experts;
    return 0;
#endif
}

bool grouped_forward(const Call& call, const Operands& ops, void* scratch, std::size_t scratch_bytes, void* stream) {
#if SUROGATE_FORK_MOE_FP8_KERNELS
    Call c = call;
    c.cache_attached = true;  // the operands are given: only the shape rules apply here
    if (eligibility(c) != nullptr || !ops.inp_e4m3 || !ops.inp_scale || !ops.w_e4m3 || !ops.w_scales || !ops.out_bf16 ||
        !ops.expert_offsets || !scratch) {
        return false;
    }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (!runnable_on(device)) {
        return false;
    }
    return kernel::run_grouped<true>(c,
                                     ops,
                                     scratch,
                                     scratch_bytes,
                                     fp8_bs::kernel::device_sm_count(device),
                                     static_cast<cudaStream_t>(stream));
#else
    (void)call;
    (void)ops;
    (void)scratch;
    (void)scratch_bytes;
    (void)stream;
    return false;
#endif
}

}  // namespace surogate_fork::moe_fp8
