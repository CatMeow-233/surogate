// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Fork ledger T138: the CUDA Device of the resident AdamW moments (surogate_fork/cpu_resident_state.h): one stream, one
// event per block, and the kernel that runs upstream's AdamW loop body per element (adamw_elem, separately rounded
// IEEE operations) over a gradient and a master in mapped pinned host memory and moments in device memory.
#include "surogate_fork/cpu_resident_state.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "utilities/utils.h"

namespace surogate_fork::cpu_resident_state {

namespace {

// Eight elements a thread and step: one 16-byte load of a BF16 array, two of an FP32 one; a warp reads 256 or 512
// contiguous bytes of host memory per array. The kernel waits on PCIe; it does not overlap the forward, because
// update_with_config (py_train.cpp) ends with cudaDeviceSynchronize, which waits for this stream too, before the next
// forward is enqueued. 32 blocks of 256 threads (about 16K registers and 8 warps each) keep 256 KiB (BF16) to
// 512 KiB (FP32) of mapped loads in flight, several times the PCIe 5.0 bandwidth-delay product
// (about 45 GB/s x 1.5 us = 68 KB). Unmeasured; the grid size does not change any result (each element is independent).
constexpr int kThreads = 256;
constexpr int kMaxBlocks = 32;
constexpr std::size_t kGroup = 8;

__device__ __forceinline__ void load8_bf16(const void* base, std::size_t group, float out[8]) {
    const uint4 u = reinterpret_cast<const uint4*>(base)[group];
    const std::uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        out[2 * k] = bf16_to_f32(static_cast<std::uint16_t>(w[k] & 0xffffu));
        out[2 * k + 1] = bf16_to_f32(static_cast<std::uint16_t>(w[k] >> 16));
    }
}

__device__ __forceinline__ void store8_bf16(void* base, std::size_t group, const float in[8]) {
    std::uint32_t w[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
        w[k] = static_cast<std::uint32_t>(f32_to_bf16(in[2 * k])) |
               (static_cast<std::uint32_t>(f32_to_bf16(in[2 * k + 1])) << 16);
    reinterpret_cast<uint4*>(base)[group] = make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ void load8_f32(const void* base, std::size_t group, float out[8]) {
    const float4 a = reinterpret_cast<const float4*>(base)[2 * group];
    const float4 b = reinterpret_cast<const float4*>(base)[2 * group + 1];
    out[0] = a.x, out[1] = a.y, out[2] = a.z, out[3] = a.w;
    out[4] = b.x, out[5] = b.y, out[6] = b.z, out[7] = b.w;
}

__device__ __forceinline__ void store8_f32(void* base, std::size_t group, const float in[8]) {
    reinterpret_cast<float4*>(base)[2 * group] = make_float4(in[0], in[1], in[2], in[3]);
    reinterpret_cast<float4*>(base)[2 * group + 1] = make_float4(in[4], in[5], in[6], in[7]);
}

// kVector: every pointer is 16-byte aligned; groups of eight first, then the tail element by element.
template <Kind K, bool kVector>
__global__ void resident_adamw_kernel(void* p, const void* g, float* m, float* v, std::size_t n, Scalars s) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    std::size_t first_scalar = 0;
    if constexpr (kVector) {
        const std::size_t groups = n / kGroup;
        for (std::size_t j = tid; j < groups; j += stride) {
            float pf[8], gf[8], mf[8], vf[8];
            if constexpr (K == Kind::kBf16Master) {
                load8_bf16(p, j, pf);
            } else {
                load8_f32(p, j, pf);
            }
            if constexpr (K == Kind::kF32Master_F32Grad) {
                load8_f32(g, j, gf);
            } else {
                load8_bf16(g, j, gf);
            }
            load8_f32(m, j, mf);
            load8_f32(v, j, vf);
#pragma unroll
            for (int k = 0; k < 8; ++k)
                adamw_elem(pf[k], gf[k], mf[k], vf[k], s);
            store8_f32(m, j, mf);
            store8_f32(v, j, vf);
            if constexpr (K == Kind::kBf16Master) {
                store8_bf16(p, j, pf);
            } else {
                store8_f32(p, j, pf);
            }
        }
        first_scalar = groups * kGroup;
    }
    for (std::size_t i = first_scalar + tid; i < n; i += stride)
        step_one(K, p, g, m, v, i, s);
}

bool aligned16(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0;
}

template <Kind K>
void launch_kind(void* p, const void* g, float* m, float* v, std::size_t n, const Scalars& s, cudaStream_t stream) {
    const bool vec = aligned16(p) && aligned16(g) && aligned16(m) && aligned16(v);
    const std::size_t work = vec ? std::max<std::size_t>(n / kGroup, 1) : n;
    const int blocks = static_cast<int>(std::min<std::size_t>((work + kThreads - 1) / kThreads, kMaxBlocks));
    if (vec) {
        resident_adamw_kernel<K, true><<<std::max(blocks, 1), kThreads, 0, stream>>>(p, g, m, v, n, s);
    } else {
        resident_adamw_kernel<K, false><<<std::max(blocks, 1), kThreads, 0, stream>>>(p, g, m, v, n, s);
    }
    CUDA_CHECK(cudaGetLastError());
}

class CudaDevice final : public Device {
public:
    CudaDevice() {
        CUDA_CHECK(cudaStreamCreateWithFlags(&mStream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&mFollow, cudaEventDisableTiming));
    }
    ~CudaDevice() override {
        (void)cudaStreamSynchronize(mStream);
        for (cudaEvent_t e : mLayers)
            if (e) (void)cudaEventDestroy(e);
        (void)cudaEventDestroy(mFollow);
        (void)cudaStreamDestroy(mStream);
    }

    std::size_t free_bytes() override {
        std::size_t free = 0;
        std::size_t total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return free;
    }
    float* allocate(std::size_t bytes) override {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        return static_cast<float*>(p);
    }
    void release(float* base) override {
        CUDA_CHECK(cudaStreamSynchronize(mStream));
        CUDA_CHECK(cudaFree(base));
    }
    void* mapped(void* host) override {
        void* dev = nullptr;
        if (host == nullptr || cudaHostGetDevicePointer(&dev, host, 0) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        return dev;
    }
    void follow(void* main_stream) override {
        CUDA_CHECK(cudaEventRecord(mFollow, static_cast<cudaStream_t>(main_stream)));
        CUDA_CHECK(cudaStreamWaitEvent(mStream, mFollow, 0));
    }
    void upload(float* dev, const float* host, std::size_t n) override {
        CUDA_CHECK(cudaMemcpyAsync(dev, host, n * sizeof(float), cudaMemcpyHostToDevice, mStream));
    }
    void download(float* host, const float* dev, std::size_t n) override {
        CUDA_CHECK(cudaMemcpyAsync(host, dev, n * sizeof(float), cudaMemcpyDeviceToHost, mStream));
        CUDA_CHECK(cudaStreamSynchronize(mStream));
    }
    void step(Kind kind, void* p, const void* g, float* m, float* v, std::size_t n, const Scalars& s) override {
        if (n == 0) return;
        switch (kind) {
        case Kind::kF32Master_F32Grad:
            launch_kind<Kind::kF32Master_F32Grad>(p, g, m, v, n, s, mStream);
            break;
        case Kind::kF32Master_Bf16Grad:
            launch_kind<Kind::kF32Master_Bf16Grad>(p, g, m, v, n, s, mStream);
            break;
        case Kind::kBf16Master:
            launch_kind<Kind::kBf16Master>(p, g, m, v, n, s, mStream);
            break;
        default:
            throw std::logic_error("cpu_resident_state: no kernel for this dtype pair");
        }
    }
    void end_layer(int layer) override {
        if (static_cast<std::size_t>(layer) >= mLayers.size()) mLayers.resize(static_cast<std::size_t>(layer) + 1);
        cudaEvent_t& e = mLayers[static_cast<std::size_t>(layer)];
        if (!e) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(e, mStream));
    }
    void wait_layer(int layer) override {
        if (static_cast<std::size_t>(layer) < mLayers.size() && mLayers[static_cast<std::size_t>(layer)])
            CUDA_CHECK(cudaEventSynchronize(mLayers[static_cast<std::size_t>(layer)]));
    }
    void wait_layer_on(int layer, void* stream) override {
        if (static_cast<std::size_t>(layer) >= mLayers.size() || !mLayers[static_cast<std::size_t>(layer)]) return;
        cudaEvent_t e = mLayers[static_cast<std::size_t>(layer)];
        const auto s = static_cast<cudaStream_t>(stream);
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(s, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
            // A capture cannot wait for an event recorded outside it: the host waits before the capture goes on.
            CUDA_CHECK(cudaEventSynchronize(e));
            return;
        }
        CUDA_CHECK(cudaStreamWaitEvent(s, e, 0));
    }
    void drain() override {
        CUDA_CHECK(cudaStreamSynchronize(mStream));
    }

private:
    cudaStream_t mStream = nullptr;
    cudaEvent_t mFollow = nullptr;
    std::vector<cudaEvent_t> mLayers;
};

}  // namespace

std::unique_ptr<Device> make_cuda_device() {
    return std::make_unique<CudaDevice>();
}

}  // namespace surogate_fork::cpu_resident_state
