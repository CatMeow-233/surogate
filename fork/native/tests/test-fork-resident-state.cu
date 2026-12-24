// Device-resident AdamW moments of the first blocks under cpu_training (fork ledger T138).
// Built into integration-tests by fork/native/cmake/fork_native.cmake; needs a CUDA GPU, skipped otherwise. The CPU
// side (the plan, the protocol, whole pipelined steps with an emulated device, the element function against upstream's
// loops) is fork/patches/tests/native/test_cpu_resident_state.py. Here the CUDA Device runs the real kernel over a
// gradient and a master in mapped pinned host memory and moments in device memory, and the test requires:
//   - the master (BF16 or FP32) and both moments equal, bit for bit, upstream's cpu_adamw.cpp loop on the host over
//     the same inputs (FP32 NaN results may differ in payload only), for the vector path (every pointer 16-byte
//     aligned, a length that is not a multiple of 8: groups of eight, then the tail) and the element path (pointers
//     off by one element), over three steps; the test requires vector_path() to pick the path each case is for;
//   - a copy on another stream that waits with wait_layer_on sees the updated master;
//   - download returns the device moments.
// Where the build's baseline ISA has a fused multiply-add upstream's loop fuses and T138 does nothing; the comparison
// is then skipped.
#include <catch2/catch_test_macros.hpp>

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "runtime/optimizers/cpu_adamw.h"
#include "surogate_fork/cpu_resident_state.h"
#include "surogate_fork/cpu_step_kernels.h"

namespace {

namespace rs = surogate_fork::cpu_resident_state;

bool have_gpu() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

void require_cuda(cudaError_t status) {
    REQUIRE(status == cudaSuccess);
}

bool same_f32(float a, float b) {
    std::uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y || (std::isnan(a) && std::isnan(b));
}

void run_case(rs::Kind kind, std::size_t offset) {
    constexpr std::size_t kN = 1000003;
    const std::size_t n = kN - offset;
    const bool bf16_master = kind == rs::Kind::kBf16Master;
    const bool f32_grad = kind == rs::Kind::kF32Master_F32Grad;
    const std::size_t pe = bf16_master ? 2 : 4;
    const std::size_t ge = f32_grad ? 4 : 2;
    void* host_p = nullptr;
    void* host_g = nullptr;
    require_cuda(cudaHostAlloc(&host_p, (kN + 8) * pe, cudaHostAllocMapped));
    require_cuda(cudaHostAlloc(&host_g, (kN + 8) * ge, cudaHostAllocMapped));
    // The second moment starts a whole number of 16-byte groups after the first (kN + 8 is not a multiple of 4).
    constexpr std::size_t kStride = (kN + 8 + 3) / 4 * 4;
    float* dev = nullptr;
    require_cuda(cudaMalloc(&dev, 2 * kStride * sizeof(float)));
    std::byte* p = static_cast<std::byte*>(host_p) + offset * pe;
    std::byte* g = static_cast<std::byte*>(host_g) + offset * ge;
    float* dm = dev + offset;
    float* dv = dev + kStride + offset;

    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::byte> ref_p(n * pe);
    for (std::size_t i = 0; i < n; ++i) {
        float x = nd(rng) * 0.05f;
        if (i % 1013 == 3) x = 0.0f;
        if (bf16_master) {
            const std::uint16_t b = rs::f32_to_bf16(x);
            std::memcpy(p + 2 * i, &b, 2);
        } else {
            std::memcpy(p + 4 * i, &x, 4);
        }
    }
    std::memcpy(ref_p.data(), p, n * pe);
    std::vector<float> zeros(n, 0.0f), rm(n, 0.0f), rv(n, 0.0f);
    std::vector<std::byte> ref_g(n * ge);

    auto device = rs::make_cuda_device();
    REQUIRE(device->mapped(host_p) != nullptr);
    // offset 0 runs the vector path (as production does: 256-byte moment offsets, page-aligned mapped tensors),
    // offset 1 the element path.
    REQUIRE(rs::vector_path(device->mapped(p), device->mapped(g), dm, dv) == (offset == 0));
    device->upload(dm, zeros.data(), n);
    device->upload(dv, zeros.data(), n);
    cudaStream_t other = nullptr;
    require_cuda(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking));
    std::vector<std::byte> copied(n * pe);
    for (int step = 1; step <= 3; ++step) {
        for (std::size_t i = 0; i < n; ++i) {
            float x = nd(rng) * 4.0f;
            if (i % 97 == 5) x = 1e-41f;
            if (i % 499 == 7) x = 0.0f;
            if (f32_grad) {
                std::memcpy(g + 4 * i, &x, 4);
            } else {
                const std::uint16_t b = rs::f32_to_bf16(x);
                std::memcpy(g + 2 * i, &b, 2);
            }
        }
        std::memcpy(ref_g.data(), g, n * ge);
        const float lr = 1e-3f * static_cast<float>(step), b1 = 0.9f, b2 = 0.95f, eps = 1e-8f, wd = 0.1f;
        const float gs = 1.0f / (4096.0f * static_cast<float>(step));
        const rs::Scalars sc = rs::scalars(lr, b1, b2, step, eps, wd, gs);
        device->follow(nullptr);  // the legacy default stream: nothing pending
        device->step(kind, device->mapped(p), device->mapped(g), dm, dv, n, sc);
        device->end_layer(0);
        // A copy on another stream, ordered after the kernel as gather_block's is.
        device->wait_layer_on(0, other);
        require_cuda(cudaMemcpyAsync(copied.data(), device->mapped(p), n * pe, cudaMemcpyDefault, other));
        require_cuda(cudaStreamSynchronize(other));
        if (kind == rs::Kind::kF32Master_F32Grad) {
            optimizers::cpu_adamw_step(reinterpret_cast<float*>(ref_p.data()), reinterpret_cast<const float*>(ref_g.data()),
                                       rm.data(), rv.data(), n, lr, b1, b2, step, eps, wd, gs);
        } else if (kind == rs::Kind::kF32Master_Bf16Grad) {
            optimizers::cpu_adamw_step_bf16(reinterpret_cast<float*>(ref_p.data()), ref_g.data(), rm.data(), rv.data(),
                                            n, lr, b1, b2, step, eps, wd, gs);
        } else {
            optimizers::cpu_adamw_step_bf16_param(ref_p.data(), ref_g.data(), rm.data(), rv.data(), n, lr, b1, b2,
                                                  step, eps, wd, gs);
        }
        REQUIRE(std::memcmp(copied.data(), ref_p.data(), n * pe) == 0);
        device->wait_layer(0);
        REQUIRE(std::memcmp(p, ref_p.data(), n * pe) == 0);
    }
    std::vector<float> m(n), v(n);
    device->download(m.data(), dm, n);
    device->download(v.data(), dv, n);
    std::size_t bad = 0;
    for (std::size_t i = 0; i < n; ++i)
        bad += !(same_f32(m[i], rm[i]) && same_f32(v[i], rv[i]));
    REQUIRE(bad == 0);
    device.reset();
    require_cuda(cudaStreamDestroy(other));
    require_cuda(cudaFree(dev));
    require_cuda(cudaFreeHost(host_p));
    require_cuda(cudaFreeHost(host_g));
}

}  // namespace

TEST_CASE("T138 resident AdamW kernel equals upstream's CPU loop bit for bit", "[resident-state][fork]") {
    if (!have_gpu()) SKIP("no CUDA GPU");
    if (!surogate_fork::cpu_adamw_simd_supported()) SKIP("this build's baseline ISA fuses multiply-adds; T138 is off");
    for (rs::Kind kind : {rs::Kind::kBf16Master, rs::Kind::kF32Master_Bf16Grad, rs::Kind::kF32Master_F32Grad}) {
        for (std::size_t offset : {std::size_t{0}, std::size_t{1}}) {
            CAPTURE(static_cast<int>(kind), offset);
            run_case(kind, offset);
        }
    }
}
