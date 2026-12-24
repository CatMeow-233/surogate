// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Per-tensor FP8 GEMM on the sm_120 block-scaled instruction with unit scales (fork ledger T110): the backend
// switch and the three instances the Tensor dispatcher can reach (E4M3 x E4M3 -> BF16 or FP32, E4M3 x E5M2 ->
// BF16). See surogate_fork/fp8_bs_gemm.h for the switch and the fallback rules, fp8_bs_gemm_kernel.cuh for the
// kernel. Compiled into surogate-common by fork/native/cmake/fork_native.cmake.

#include "surogate_fork/fp8_bs_gemm.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

#include <cuda_runtime.h>

#include "surogate_fork/fp8_bs_arch.cuh"
#include "surogate_fork/fp8_bs_gemm_kernel.cuh"

namespace surogate_fork::fp8_bs {

namespace kernel {

int device_sm_count(int device) {
    static std::mutex mutex;
    static std::unordered_map<int, int> counts;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = counts.find(device);
    if (it != counts.end()) {
        return it->second;
    }
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
        cudaGetLastError();
        sms = 0;
    }
    counts.emplace(device, sms);
    return sms;
}

namespace {

/// Compute capability 12.x, read once per device: the sm_120a cubin runs on nothing else.
bool device_is_sm12x(int device) {
    static std::mutex mutex;
    static std::unordered_map<int, bool> known;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = known.find(device);
    if (it != known.end()) {
        return it->second;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) {
        cudaGetLastError();
        major = 0;
    }
    known.emplace(device, major == 12);
    return major == 12;
}

}  // namespace

}  // namespace kernel

Backend selected_backend() {
    static const Backend backend = [] {
        const char* value = std::getenv("SUROGATE_FORK_FP8_GEMM");
        Backend b = backend_from_value(value);
        if (b == Backend::Invalid) {
            std::fprintf(stderr,
                         "[fp8 gemm] SUROGATE_FORK_FP8_GEMM=%s is not cublaslt or cutlass_bs; keeping cuBLASLt\n",
                         value);
            b = Backend::CublasLt;
        } else if (b == Backend::CutlassBs) {
            std::fprintf(stderr,
                         "[fp8 gemm] SUROGATE_FORK_FP8_GEMM=cutlass_bs: per-tensor FP8 matmuls run the unit-scale "
                         "block-scaled CUTLASS kernel (%s)\n",
                         kernels_built() ? "where the device's image has it: the first matmul says"
                                         : "not built for this architecture: cuBLASLt stays");
        }
        return b;
    }();
    return backend;
}

bool kernels_built() {
    return SUROGATE_FORK_FP8_BS_KERNELS != 0;
}

bool runnable_on_current_device() {
#if SUROGATE_FORK_FP8_BS_KERNELS
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    // The compute capability first (the marker query would JIT older PTX on any device), then the image itself.
    return kernel::device_is_sm12x(device) && arch::loaded_image_has_kernels(device, "[fp8 gemm] SUROGATE_FORK_FP8_GEMM=cutlass_bs", "cuBLASLt");
#else
    return false;
#endif
}

bool gemm(const Problem& problem,
          const void* a,
          const void* b,
          void* d,
          const float* scale_a,
          const float* scale_b,
          bool accumulate,
          void* stream) {
#if SUROGATE_FORK_FP8_BS_KERNELS
    if (eligibility(problem) != nullptr) {
        return false;
    }
    if (!runnable_on_current_device()) {
        return false;  // another device, or an image without the real sm_120 kernels (fp8_bs_arch.cuh)
    }
    auto* s = static_cast<cudaStream_t>(stream);
    using cutlass::bfloat16_t;
    using cutlass::float_e4m3_t;
    using cutlass::float_e5m2_t;
    if (problem.b == Operand::E4M3 && problem.d == Output::BF16) {
        return kernel::DenseGemm<float_e4m3_t, float_e4m3_t, bfloat16_t, true>::run(problem,
                                                                                    a,
                                                                                    b,
                                                                                    d,
                                                                                    scale_a,
                                                                                    scale_b,
                                                                                    accumulate,
                                                                                    s);
    }
    if (problem.b == Operand::E5M2 && problem.d == Output::BF16) {
        return kernel::DenseGemm<float_e4m3_t, float_e5m2_t, bfloat16_t, true>::run(problem,
                                                                                    a,
                                                                                    b,
                                                                                    d,
                                                                                    scale_a,
                                                                                    scale_b,
                                                                                    accumulate,
                                                                                    s);
    }
    if (problem.b == Operand::E4M3 && problem.d == Output::FP32) {
        return kernel::DenseGemm<float_e4m3_t, float_e4m3_t, float, true>::run(problem,
                                                                               a,
                                                                               b,
                                                                               d,
                                                                               scale_a,
                                                                               scale_b,
                                                                               accumulate,
                                                                               s);
    }
    return false;
#else
    (void)problem;
    (void)a;
    (void)b;
    (void)d;
    (void)scale_a;
    (void)scale_b;
    (void)accumulate;
    (void)stream;
    return false;
#endif
}

}  // namespace surogate_fork::fp8_bs
