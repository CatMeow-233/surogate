// Frozen expert input gradients on T112's FP8 grouped kernel (fork ledger T151). Built into integration-tests by
// fork/native/cmake/fork_native.cmake; needs a device with the real sm_120 grouped kernel and skips elsewhere.
//
// The case runs the device sequence CompiledExecutor::fork_moe_fp8_dgrad runs, through the same functions
// (fork/native/src/moe_fp8_dgrad_dispatch.cpp, compiled into surogate-common): fill_forward_image, then
// build_transposed_image, then run_dgrad (dH quantized with one per-tensor scale, grouped_forward with the swapped
// shapes on the W^T image). It compares d_input with upstream's BF16 dgrad (moe_grouped_gemm_{gate_up,down}_backward)
// on LFM2-8B-A1B's expert shapes, 8 experts with uneven routing and one empty expert, each expert with its own weight
// scale. The host float64 oracle (fork/patches/tests/native/test_moe_fp8_dgrad.py) puts the FP8 error at 3.5-3.8 %
// (Frobenius, per expert alike); a W^T image with the wrong scale (amax instead of amax / 448), the wrong expert's
// codes or an untransposed image is off by more than 0.5, and an FP8 path that did not run matches BF16 to < 0.5 %.
#include <catch2/catch_test_macros.hpp>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "kernels/kernels.h"
#include "surogate_fork/moe_fp8_bs_gemm.h"
#include "surogate_fork/moe_fp8_dgrad_dispatch.h"
#include "utilities/tensor.h"

namespace {

void require_cuda(cudaError_t status) {
    REQUIRE(status == cudaSuccess);
}

template <typename T>
T* device_alloc(std::size_t count) {
    void* p = nullptr;
    require_cuda(cudaMalloc(&p, count * sizeof(T) + 16));
    return static_cast<T*>(p);
}

std::vector<nv_bfloat16> to_bf16(const std::vector<float>& v) {
    std::vector<nv_bfloat16> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i)
        out[i] = __float2bfloat16(v[i]);
    return out;
}

struct Errors {
    double total = 0;                 // || fp8 - bf16 ||_F / || bf16 ||_F over all rows
    std::vector<double> per_expert;   // the same per expert with rows (-1 for the empty one)
};

/// One dgrad: d_input (rows x k) = dH (rows x n) . W_e (n x k) per expert, FP8 through the fork's functions and BF16
/// through upstream's. gate_up: n = 2I, k = C; down: n = C, k = I.
Errors run_case(bool gate_up, int experts, int n, int k, const std::vector<int>& counts, std::mt19937& rng) {
    std::vector<int> offsets(experts + 1, 0);
    for (int e = 0; e < experts; ++e)
        offsets[e + 1] = offsets[e] + counts[e];
    const int rows = offsets[experts];
    const std::size_t w_elems = static_cast<std::size_t>(experts) * n * k;

    // each expert its own scale, so a scale or an image taken from the wrong expert shows in that expert's rows
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> w(w_elems), dh(static_cast<std::size_t>(rows) * n);
    for (int e = 0; e < experts; ++e) {
        const float s = 0.02f * static_cast<float>(1 + e);
        for (std::size_t i = 0; i < static_cast<std::size_t>(n) * k; ++i)
            w[static_cast<std::size_t>(e) * n * k + i] = s * normal(rng);
    }
    for (auto& v : dh)
        v = 1e-3f * normal(rng);
    const std::vector<nv_bfloat16> w_bf = to_bf16(w), dh_bf = to_bf16(dh);

    cudaStream_t stream = nullptr;
    require_cuda(cudaStreamCreate(&stream));
    cublasHandle_t cublas = nullptr;
    REQUIRE(cublasCreate(&cublas) == CUBLAS_STATUS_SUCCESS);
    REQUIRE(cublasSetStream(cublas, stream) == CUBLAS_STATUS_SUCCESS);
    cudaDeviceProp dp{};
    require_cuda(cudaGetDeviceProperties(&dp, 0));

    auto* d_w = device_alloc<nv_bfloat16>(w_elems);
    auto* d_dh = device_alloc<nv_bfloat16>(dh.size());
    auto* d_offsets = device_alloc<int>(offsets.size());
    auto* codes = device_alloc<std::uint8_t>(w_elems);
    auto* codes_t = device_alloc<std::uint8_t>(w_elems);
    auto* amax = device_alloc<float>(experts);
    auto* scales = device_alloc<float>(experts);
    auto* amax_t = device_alloc<float>(experts);
    auto* scales_t = device_alloc<float>(experts);
    auto* dh_codes = device_alloc<std::uint8_t>(dh.size());
    auto* dh_stats = device_alloc<float>(Tensor::STATS_FLOATS);  // abs_max, then the aligned scale
    auto* out_fp8 = device_alloc<nv_bfloat16>(static_cast<std::size_t>(rows) * k);
    auto* out_bf16 = device_alloc<nv_bfloat16>(static_cast<std::size_t>(rows) * k);
    const std::size_t scratch_bytes = surogate_fork::moe_fp8::grouped_scratch_bytes(experts);
    auto* scratch = device_alloc<std::uint8_t>(scratch_bytes);

    require_cuda(cudaMemcpy(d_w, w_bf.data(), w_elems * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
    require_cuda(cudaMemcpy(d_dh, dh_bf.data(), dh_bf.size() * sizeof(nv_bfloat16), cudaMemcpyHostToDevice));
    require_cuda(cudaMemcpy(d_offsets, offsets.data(), offsets.size() * sizeof(int), cudaMemcpyHostToDevice));
    // NaN-filled outputs: a row the FP8 path leaves unwritten fails the comparison
    require_cuda(cudaMemset(out_fp8, 0xff, static_cast<std::size_t>(rows) * k * sizeof(nv_bfloat16)));
    require_cuda(cudaMemset(out_bf16, 0, static_cast<std::size_t>(rows) * k * sizeof(nv_bfloat16)));

    namespace md = surogate_fork::moe_fp8_dgrad;
    md::fill_forward_image(d_w, experts, n, k, codes, amax, scales, dp, stream);
    md::build_transposed_image(codes, amax, scales, experts, n, k, codes_t, amax_t, scales_t, stream);
    const bool ran = md::run_dgrad(d_dh, rows, experts, n, k, d_offsets, codes_t, scales_t, dh_codes, dh_stats,
                                   Tensor::aligned_scale(dh_stats), scratch, scratch_bytes, out_fp8, dp, stream);
    REQUIRE(ran);
    if (gate_up) {
        const int hidden = k, intermediate = n / 2;
        moe_grouped_gemm_gate_up_backward(out_bf16, d_dh, d_w, d_offsets, experts, hidden, intermediate, cublas,
                                          stream, offsets.data(), nullptr, /*weight_is_compact=*/false);
    } else {
        const int hidden = n, intermediate = k;
        moe_grouped_gemm_down_backward(out_bf16, d_dh, d_w, d_offsets, experts, hidden, intermediate, cublas, stream,
                                       offsets.data(), nullptr, /*weight_is_compact=*/false);
    }
    require_cuda(cudaStreamSynchronize(stream));
    require_cuda(cudaGetLastError());

    std::vector<nv_bfloat16> got(static_cast<std::size_t>(rows) * k), ref(got.size());
    require_cuda(cudaMemcpy(got.data(), out_fp8, got.size() * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));
    require_cuda(cudaMemcpy(ref.data(), out_bf16, ref.size() * sizeof(nv_bfloat16), cudaMemcpyDeviceToHost));

    Errors err;
    double num_all = 0, den_all = 0;
    for (int e = 0; e < experts; ++e) {
        double num = 0, den = 0;
        for (std::size_t i = static_cast<std::size_t>(offsets[e]) * k; i < static_cast<std::size_t>(offsets[e + 1]) * k;
             ++i) {
            const double g = __bfloat162float(got[i]), r = __bfloat162float(ref[i]);
            num += (g - r) * (g - r);
            den += r * r;
        }
        num_all += num;
        den_all += den;
        err.per_expert.push_back(counts[e] == 0 ? -1.0 : std::sqrt(num / den));
    }
    err.total = std::sqrt(num_all / den_all);

    for (void* p : {static_cast<void*>(d_w), static_cast<void*>(d_dh), static_cast<void*>(d_offsets),
                    static_cast<void*>(codes), static_cast<void*>(codes_t), static_cast<void*>(amax),
                    static_cast<void*>(scales), static_cast<void*>(amax_t), static_cast<void*>(scales_t),
                    static_cast<void*>(dh_codes), static_cast<void*>(dh_stats), static_cast<void*>(out_fp8),
                    static_cast<void*>(out_bf16), static_cast<void*>(scratch)})
        require_cuda(cudaFree(p));
    cublasDestroy(cublas);
    require_cuda(cudaStreamDestroy(stream));
    return err;
}

bool have_grouped_kernel(int experts) {
    int ndev = 0;
    return cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0 &&
           surogate_fork::moe_fp8::grouped_scratch_bytes(experts) > 0;
}

}  // namespace

TEST_CASE("fork T151: FP8 expert dgrad matches upstream's BF16 dgrad within the FP8 error on LFM2 shapes",
          "[moe][fp8][t151]") {
    constexpr int kExperts = 8;
    if (!have_grouped_kernel(kExperts)) SKIP("no CUDA device with the sm_120 grouped FP8 kernel (T112)");
    // uneven routing, one empty expert, row counts that are not tile multiples; 384 rows as the host oracle
    const std::vector<int> counts = {75, 0, 33, 61, 7, 90, 46, 72};
    std::mt19937 rng(151);
    struct Shape {
        const char* name;
        bool gate_up;
        int n, k;
    };
    // LFM2-8B-A1B: hidden C = 2048, moe intermediate I = 1792
    for (const Shape s : {Shape{"gate_up", true, 2 * 1792, 2048}, Shape{"down", false, 2048, 1792}}) {
        INFO(s.name);
        const Errors err = run_case(s.gate_up, kExperts, s.n, s.k, counts, rng);
        INFO("relative error " << err.total);
        CHECK(std::isfinite(err.total));
        CHECK(err.total > 0.005);  // the FP8 path ran (BF16 against BF16 would be ~0)
        CHECK(err.total < 0.08);   // within the FP8 error (oracle: 3.5-3.8 %); wrong scale or image: > 0.5
        for (int e = 0; e < kExperts; ++e) {
            if (err.per_expert[e] < 0) continue;
            INFO("expert " << e << " relative error " << err.per_expert[e]);
            CHECK(std::isfinite(err.per_expert[e]));
            CHECK(err.per_expert[e] < 0.08);
        }
    }
}
