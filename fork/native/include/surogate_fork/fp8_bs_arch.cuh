// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Whether the code object the driver loads for this translation unit carries the real sm_120 kernels of fork ledger
// T110/T112, or only the stubs CUTLASS compiles in every other device pass (fork ledger T110, T112).
//
// CUTLASS's sm_120 kernels are arch-conditional: their body exists only in a device pass with
// __CUDA_ARCH_FEAT_SM120_ALL / SM121_ALL or the sm_120 / sm_121 family (sm_120a, sm_120f, ...); in any other pass the
// kernel is a stub that prints and traps (CUTE_INVALID_CONTROL_PATH). A build whose only image for a 12.x device is
// older plain PTX (CMAKE_CUDA_ARCHITECTURES=89 or 90, say) therefore launches fine on an RTX 5090, because the driver
// JIT-compiles that PTX, and then traps the context. Checking the compute capability is not enough.
//
// The marker below is compiled with exactly CUTLASS's condition (sm90_gemm_tma_warpspecialized_cooperative.hpp,
// sm90_gemm_array_tma_warpspecialized_cooperative.hpp: ENABLE_SM90_KERNEL_LEVEL, restricted to sm_120 / sm_121) and
// the atom's condition (CUTE_ARCH_MXF8F6F4_MMA_ENABLED, fp8_unit_scale_mma.cuh). Only in such a pass does it declare
// kArchMarkerSharedBytes of static shared memory; a control kernel declares none in every pass (it absorbs whatever
// the toolchain or driver adds to every kernel, such as sm_120's reserved 1 KiB). cudaFuncGetAttributes reports the
// resources of the image the driver picked for the current device, and every kernel of one translation unit comes
// from the same image, so "the marker has kArchMarkerSharedBytes more than the control" means "the GEMM kernels of
// this translation unit are the real ones here".
// The query is not a stream operation: legal during graph capture. Each translation unit that launches these kernels
// includes this header and gets its own marker (anonymous namespace), since each has its own fatbinary.
#pragma once

#include <cstddef>
#include <mutex>
#include <unordered_map>

#include <cuda_runtime.h>

#include "cute/arch/config.hpp"
#include "cutlass/cutlass.h"

#if (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) ||      \
     CUDA_ARCH_CONDITIONAL_OR_FAMILY(1200) || CUDA_ARCH_CONDITIONAL_OR_FAMILY(1210)) && \
    defined(CUTE_ARCH_MXF8F6F4_MMA_ENABLED)
#define SUROGATE_FORK_FP8_BS_DEVICE_PASS_HAS_KERNELS 1
#else
#define SUROGATE_FORK_FP8_BS_DEVICE_PASS_HAS_KERNELS 0
#endif

namespace surogate_fork::fp8_bs::arch {

/// Static shared memory of the marker in a device pass that has the real kernels (0 in every other pass).
constexpr int kArchMarkerWords = 32;
constexpr std::size_t kArchMarkerSharedBytes = kArchMarkerWords * sizeof(unsigned);

namespace {

/// Never launched; only its attributes are read.
__global__ void arch_marker_control(unsigned* out) {
    out[threadIdx.x] = threadIdx.x;
}

/// Never launched; only its attributes are read.
__global__ void arch_marker(unsigned* out) {
#if SUROGATE_FORK_FP8_BS_DEVICE_PASS_HAS_KERNELS
    __shared__ unsigned words[kArchMarkerWords];
    words[threadIdx.x % kArchMarkerWords] = threadIdx.x;
    __syncthreads();
    out[threadIdx.x] = words[(threadIdx.x + 1) % kArchMarkerWords];
#else
    (void)out;
#endif
}

/// True when the image loaded for `device` (the current device) holds the real sm_120 kernels of this translation
/// unit; read once per device. False, with no error left behind, when there is no loadable image at all.
bool loaded_image_has_kernels(int device) {
    static std::mutex mutex;
    static std::unordered_map<int, bool> known;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = known.find(device);
    if (it != known.end()) {
        return it->second;
    }
    cudaFuncAttributes marker{}, control{};
    bool ok = cudaFuncGetAttributes(&marker, arch_marker) == cudaSuccess &&
              cudaFuncGetAttributes(&control, arch_marker_control) == cudaSuccess;
    if (!ok) {
        cudaGetLastError();  // no loadable image at all
    }
    ok = ok && marker.sharedSizeBytes >= control.sharedSizeBytes + kArchMarkerSharedBytes;
    known.emplace(device, ok);
    return ok;
}

}  // namespace

}  // namespace surogate_fork::fp8_bs::arch
