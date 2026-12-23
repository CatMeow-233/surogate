// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Fork ledger T121: the device accumulation of resident block gradients and the process-wide switches
// (surogate_fork/cpu_grad_resident.h has the design and the numerics).
#include "surogate_fork/cpu_grad_resident.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace surogate_fork::cpu_grad_resident {

const Mode& mode() {
    static const Mode m = parse_mode(std::getenv(kEnv));
    return m;
}

std::size_t margin_bytes() {
    static const std::size_t b = parse_margin_mib(std::getenv(kMarginEnv)) * std::size_t{1024} * 1024;
    return b;
}

namespace {

// Eight BF16 values per thread and 16-byte loads where both pointers allow it; the tail element by element.
__global__ void
accumulate_bf16_kernel(std::uint16_t* __restrict__ acc, const std::uint16_t* __restrict__ src, std::size_t n) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const std::size_t vec = n / 8;
    auto* acc4 = reinterpret_cast<uint4*>(acc);
    const auto* src4 = reinterpret_cast<const uint4*>(src);
    for (std::size_t v = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; v < vec; v += stride) {
        uint4 a = acc4[v];
        const uint4 b = __ldg(src4 + v);
        std::uint32_t* aw = &a.x;
        const std::uint32_t* bw = &b.x;
#pragma unroll
        for (int w = 0; w < 4; ++w)
            aw[w] = bf16_add2(aw[w], bw[w]);
        acc4[v] = a;
    }
    for (std::size_t i = vec * 8 + static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        acc[i] = bf16_add(acc[i], src[i]);
    }
}

__global__ void
accumulate_bf16_scalar_kernel(std::uint16_t* __restrict__ acc, const std::uint16_t* __restrict__ src, std::size_t n) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        acc[i] = bf16_add(acc[i], src[i]);
    }
}

__global__ void accumulate_f32_kernel(float* __restrict__ acc, const float* __restrict__ src, std::size_t n) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        acc[i] = __fadd_rn(acc[i], __ldg(src + i));
    }
}

}  // namespace

void accumulate(void* acc, const void* src, std::size_t n, bool is_bf16, CUstream_st* stream) {
    if (n == 0) return;
    constexpr int kThreads = 256;
    // Enough blocks for every SM several times over; the loops are grid-strided.
    int device = 0;
    int sms = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    const std::size_t max_blocks = static_cast<std::size_t>(sms > 0 ? sms : 1) * 8;
    if (is_bf16) {
        const bool aligned =
            (reinterpret_cast<std::uintptr_t>(acc) % 16 == 0) && (reinterpret_cast<std::uintptr_t>(src) % 16 == 0);
        const std::size_t work = aligned ? (n / 8 + 1) : n;
        const unsigned blocks =
            static_cast<unsigned>(std::min<std::size_t>(max_blocks, (work + kThreads - 1) / kThreads));
        if (aligned) {
            accumulate_bf16_kernel<<<blocks, kThreads, 0, stream>>>(static_cast<std::uint16_t*>(acc),
                                                                    static_cast<const std::uint16_t*>(src),
                                                                    n);
        } else {
            accumulate_bf16_scalar_kernel<<<blocks, kThreads, 0, stream>>>(static_cast<std::uint16_t*>(acc),
                                                                           static_cast<const std::uint16_t*>(src),
                                                                           n);
        }
    } else {
        const unsigned blocks = static_cast<unsigned>(std::min<std::size_t>(max_blocks, (n + kThreads - 1) / kThreads));
        accumulate_f32_kernel<<<blocks, kThreads, 0, stream>>>(static_cast<float*>(acc),
                                                               static_cast<const float*>(src),
                                                               n);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("cpu_grad_resident::accumulate: ") + cudaGetErrorString(err));
    }
}

}  // namespace surogate_fork::cpu_grad_resident
