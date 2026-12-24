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
#include <cstdio>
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

/// Whether a failed attribute query says the loaded image can never run these kernels here (no image or PTX the
/// driver can load for this device): only that answer is kept for the process. Any other error (an out-of-memory
/// error while the driver loads the module lazily, say, inside a T93/T100 probe trainer near the margin) is an
/// answer for this call only, so a trainer built later asks again.
inline bool permanent_query_error(cudaError_t e) {
    return e == cudaErrorInvalidDeviceFunction || e == cudaErrorNoKernelImageForDevice ||
           e == cudaErrorInvalidKernelImage || e == cudaErrorInvalidPtx || e == cudaErrorUnsupportedPtxVersion ||
           e == cudaErrorJitCompilerNotFound || e == cudaErrorInvalidSource || e == cudaErrorSharedObjectInitFailed;
}

/// Compute capability 12.x, read once per device: the sm_120a/sm_120f kernels run on nothing else. The start-up line
/// promises a later word per device, so a device that is not 12.x is said once on stderr whatever the trace switch
/// (`what` names the switch, `fallback` the path that stays). A failed query is false and said once, not kept.
bool device_is_sm12x(int device, const char* what, const char* fallback) {
    static std::mutex mutex;
    static std::unordered_map<int, bool> known;
    static std::unordered_map<int, bool> said_failure;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = known.find(device);
    if (it != known.end()) {
        return it->second;
    }
    int major = 0, minor = 0;
    cudaError_t e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (e == cudaSuccess) e = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    if (e != cudaSuccess) {
        cudaGetLastError();
        if (!said_failure[device]) {
            said_failure[device] = true;
            std::fprintf(stderr, "%s: the compute capability query on device %d failed (%s); %s stays for this call\n",
                         what, device, cudaGetErrorString(e), fallback);
        }
        return false;
    }
    const bool ok = major == 12;
    if (!ok) {
        std::fprintf(stderr, "%s: device %d is sm_%d%d, not 12.x; %s stays for this process\n", what, device, major,
                     minor, fallback);
    }
    known.emplace(device, ok);
    return ok;
}

/// True when the image loaded for `device` (the current device) holds the real sm_120 kernels of this translation
/// unit; a definite answer is read once per device and said once on stderr whatever the trace switch (`what` names
/// the switch, `fallback` the path that stays), so the start-up line is not the last word. False, with no error left
/// behind, when the query fails; a failure that is not permanent_query_error is said once and not kept.
bool loaded_image_has_kernels(int device, const char* what, const char* fallback) {
    static std::mutex mutex;
    static std::unordered_map<int, bool> known;
    static std::unordered_map<int, bool> said_transient;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = known.find(device);
    if (it != known.end()) {
        return it->second;
    }
    cudaFuncAttributes marker{}, control{};
    cudaError_t e = cudaFuncGetAttributes(&marker, arch_marker);
    if (e == cudaSuccess) e = cudaFuncGetAttributes(&control, arch_marker_control);
    if (e != cudaSuccess) {
        cudaGetLastError();
        if (!permanent_query_error(e)) {
            if (!said_transient[device]) {
                said_transient[device] = true;
                std::fprintf(stderr,
                             "%s: the image query on device %d failed (%s); %s stays for this call, asked again at the "
                             "next one\n",
                             what, device, cudaGetErrorString(e), fallback);
            }
            return false;
        }
        std::fprintf(stderr, "%s: no loadable image of the kernels for device %d (%s); %s stays for this process\n",
                     what, device, cudaGetErrorString(e), fallback);
        known.emplace(device, false);
        return false;
    }
    const bool ok = marker.sharedSizeBytes >= control.sharedSizeBytes + kArchMarkerSharedBytes;
    if (ok) {
        std::fprintf(stderr, "%s: device %d runs the sm_120 kernels\n", what, device);
    } else {
        std::fprintf(stderr,
                     "%s: no sm_120a/sm_120f image of the kernels for device %d (a build with only older PTX); %s "
                     "stays for this process\n",
                     what, device, fallback);
    }
    known.emplace(device, ok);
    return ok;
}

}  // namespace

}  // namespace surogate_fork::fp8_bs::arch
