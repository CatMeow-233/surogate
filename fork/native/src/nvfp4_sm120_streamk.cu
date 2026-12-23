// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// T97: stream-K for the training SM120 NVFP4 GEMM and the per-shape choice between it and upstream's two
// data-parallel kernels. See surogate_fork/nvfp4_sm120_streamk.h (interface), surogate_fork/nvfp4_fp4_sched.h
// (the rule) and surogate_fork/nvfp4_sm120_streamk_kernel.cuh (the CUTLASS type).

#include "surogate_fork/nvfp4_sm120_streamk.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>

#include "surogate_fork/nvfp4_sm120_streamk_kernel.cuh"

namespace surogate_fork::fp4_sched {

namespace {

const char* kernel_name(Kernel kernel) {
    switch (kernel) {
        case Kernel::Sk256: return "stream-K 256x128x128";
        case Kernel::Dp128: return "data-parallel 128x128x128";
        case Kernel::Dp256: break;
    }
    return "data-parallel 256x128x128";
}

const char* mode_name(Mode m) {
    switch (m) {
        case Mode::Sk: return "sk";
        case Mode::Auto: return "auto";
        case Mode::Dp128: return "dp128";
        case Mode::Dp: break;
    }
    return "dp";
}

constexpr int kMaxDevices = 64;

/// cudaDevAttrMultiProcessorCount of `device`, cached (0 when the query fails: pick() then keeps upstream's rule).
int sm_count_of(int device) {
    static int counts[kMaxDevices] = {};
    static std::once_flag once[kMaxDevices];
    if (device < 0 || device >= kMaxDevices) {
        return 0;
    }
    std::call_once(once[device], [device] {
        int count = 0;
        if (cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
            (void)cudaGetLastError();
            count = 0;
        }
        counts[device] = count;
    });
    return counts[device];
}

/// One line per distinct (M, N, K, device) under a non-default mode naming the kernel picked. When the pick is
/// stream-K and the launcher declines it, report_fallback() adds a second line, so the log shows what ran.
void report(int m, int n, int k, int device, int sm_count, Kernel kernel) {
    static std::mutex mutex;
    static std::set<std::tuple<int, int, int, int>> seen;
    const std::lock_guard<std::mutex> lock(mutex);
    if (!seen.emplace(m, n, k, device).second) {
        return;
    }
    const Grid g = data_parallel_grid(m, n, kLargeTileM, sm_count);
    std::fprintf(
        stderr,
        "[fork T97] FP4 GEMM M=%d N=%d K=%d: picks %s (256x128 grid %lld tiles, %lld waves on %d SMs, %.3f busy)\n",
        m,
        n,
        k,
        kernel_name(kernel),
        static_cast<long long>(g.tiles),
        static_cast<long long>(g.waves),
        sm_count,
        g.efficiency);
}

#if defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED) || defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)

/// One line per distinct (M, N, K, device) when matmul_sm120_alpha_streamk declines a shape that was picked for
/// stream-K: the caller then runs upstream's data-parallel 256x128x128 kernel. `needed` 0: not a workspace reason.
void report_fallback(int m, int n, int k, int device, const char* reason, std::size_t needed, std::size_t available) {
    static std::mutex mutex;
    static std::set<std::tuple<int, int, int, int>> seen;
    const std::lock_guard<std::mutex> lock(mutex);
    if (!seen.emplace(m, n, k, device).second) {
        return;
    }
    if (needed > 0) {
        std::fprintf(stderr,
                     "[fork T97] FP4 GEMM M=%d N=%d K=%d: stream-K declined (%s: needs %zu B, has %zu B), "
                     "runs data-parallel 256x128x128\n",
                     m,
                     n,
                     k,
                     reason,
                     needed,
                     available);
    } else {
        std::fprintf(stderr,
                     "[fork T97] FP4 GEMM M=%d N=%d K=%d: stream-K declined (%s), runs data-parallel 256x128x128\n",
                     m,
                     n,
                     k,
                     reason);
    }
}

#endif  // CUTLASS_ARCH_MMA_SM120_SUPPORTED || CUTLASS_ARCH_MMA_SM121_SUPPORTED

}  // namespace

Mode mode() {
    static const Mode value = [] {
        const Mode parsed = parse_mode(std::getenv(kSwitch));
        if (parsed != Mode::Dp) {
            std::fprintf(stderr,
                         "[fork T97] %s=%s: the SM120 NVFP4 training GEMM picks its kernel per shape\n",
                         kSwitch,
                         mode_name(parsed));
        }
        return parsed;
    }();
    return value;
}

Kernel kernel_for(int m, int n, int k) {
    const Mode current = mode();
    if (current == Mode::Dp) {
        return pick(Mode::Dp, m, n, k, 0);
    }
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void)cudaGetLastError();
        return pick(Mode::Dp, m, n, k, 0);
    }
    const int sm_count = sm_count_of(device);
    const Kernel kernel = sm_count > 0 ? pick(current, m, n, k, sm_count) : pick(Mode::Dp, m, n, k, 0);
    report(m, n, k, device, sm_count, kernel);
    return kernel;
}

#if defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED) || defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)

bool matmul_sm120_alpha_streamk(nv_bfloat16* d,
                                const std::uint8_t* a,
                                const std::uint8_t* b,
                                const std::uint8_t* scale_a,
                                const std::uint8_t* scale_b,
                                const float* alpha_ptr,
                                std::byte* workspace,
                                std::size_t workspace_size,
                                int m,
                                int n,
                                int k,
                                cudaStream_t stream) {
    using Gemm = sm120::Gemm;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void)cudaGetLastError();
        report_fallback(m, n, k, -1, "cudaGetDevice failed", 0, workspace_size);
        return false;
    }
    const int sm_count = sm_count_of(device);
    if (sm_count <= 0) {
        report_fallback(m, n, k, device, "no multiprocessor count", 0, workspace_size);
        return false;
    }
    auto args = sm120::make_arguments(d, a, b, scale_a, scale_b, alpha_ptr, m, n, k, device, sm_count);

    Gemm gemm_op;
    if (gemm_op.can_implement(args) != cutlass::Status::kSuccess) {
        report_fallback(m, n, k, device, "can_implement declined", 0, workspace_size);
        return false;
    }
    // Stream-K keeps its partial tiles and barrier flags in the workspace (upstream's static persistent kernel
    // needs none). initialize() zeroes the flags on `stream`, which a graph capture records as a memset node.
    const std::size_t needed = Gemm::get_workspace_size(args);
    if (needed > workspace_size || (needed > 0 && workspace == nullptr)) {
        report_fallback(m, n, k, device, "workspace too small", needed, workspace == nullptr ? 0 : workspace_size);
        return false;
    }

    if (gemm_op.initialize(args, workspace, stream) != cutlass::Status::kSuccess) {
        throw std::runtime_error("CUTLASS FP4 SM120 stream-K GEMM (alpha-ptr) initialization failed");
    }
    if (gemm_op.run(stream) != cutlass::Status::kSuccess) {
        throw std::runtime_error("CUTLASS FP4 SM120 stream-K GEMM (alpha-ptr) execution failed");
    }
    const cudaError_t err = cudaPeekAtLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUTLASS FP4 SM120 stream-K GEMM (alpha-ptr) launch failed: ") +
                                 cudaGetErrorString(err));
    }
    return true;
}

#else

bool matmul_sm120_alpha_streamk(nv_bfloat16*,
                                const std::uint8_t*,
                                const std::uint8_t*,
                                const std::uint8_t*,
                                const std::uint8_t*,
                                const float*,
                                std::byte*,
                                std::size_t,
                                int,
                                int,
                                int,
                                cudaStream_t) {
    return false;
}

#endif  // CUTLASS_ARCH_MMA_SM120_SUPPORTED || CUTLASS_ARCH_MMA_SM121_SUPPORTED

}  // namespace surogate_fork::fp4_sched
