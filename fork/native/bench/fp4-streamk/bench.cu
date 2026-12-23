// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// T97 GPU bench: the training SM120 NVFP4 GEMM (matmul_cutlass_fp4_alpha, the entry nvfp4_recipe.cpp calls for the
// forward, input gradient and weight gradient) on the shapes given, linked against the build's libsurogate-common.
// The kernel the entry runs is the one SUROGATE_FORK_FP4_SCHED picks in this process; run.sh starts one process per
// setting. With the default setting the bench also launches the fork's stream-K kernel directly
// (surogate_fork::fp4_sched::matmul_sm120_alpha_streamk) on the same operands, so one process gives:
//   BENCH sched=<setting> M N K us tflops hash   the entry, median of REPEATS timed loops
//   BENCH sched=sk-direct M N K us tflops hash rel_err_vs_entry deterministic
// `hash` is FNV-1a over the BF16 output bits: equal hashes in two processes mean bit-identical results (run.sh
// compares dp128 with dp this way). `deterministic` is 1 when two stream-K launches gave the same bits.
// The operands are random E2M1 codes with UE4M3 scales in [0.5, 2] and alpha 1; the workspace is 128 MiB, the
// trainer's on SM 12.x (model.cpp, CuBlasWorkspace). Inputs below 96 MB stay in L2 between the timed launches, as
// they partly do in a training step; compare kernels with each other, not with DRAM rooflines.
//
// usage: fp4_streamk_bench M N K [M N K ...]     (REPEATS=5, MIN_MS=200 per timed loop)

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "surogate_fork/nvfp4_sm120_streamk.h"

// csrc/src/kernels/kernels.h (declared here so the bench needs only the fork include root).
void matmul_cutlass_fp4_alpha(nv_bfloat16* c,
                              const uint8_t* a,
                              const uint8_t* b,
                              const uint8_t* scale_a,
                              const uint8_t* scale_b,
                              const float* alpha_ptr,
                              std::byte* workspace,
                              std::size_t workspace_size,
                              int M,
                              int N,
                              int K,
                              cudaStream_t stream);

namespace {

void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "fp4_streamk_bench: %s: %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

int env_int(const char* name, int fallback) {
    const char* raw = std::getenv(name);
    return raw != nullptr && *raw != '\0' ? std::atoi(raw) : fallback;
}

/// CUTLASS's Sm1xxBlkScaledConfig scale bytes for a [rows, k] operand: rows padded to 128, k/16 padded to 4.
std::size_t scale_bytes(std::int64_t rows, std::int64_t k) {
    return static_cast<std::size_t>((rows + 127) / 128 * 128) * static_cast<std::size_t>((k / 16 + 3) / 4 * 4);
}

std::uint8_t* upload(const std::vector<std::uint8_t>& host) {
    std::uint8_t* device = nullptr;
    check(cudaMalloc(&device, host.size()), "cudaMalloc");
    check(cudaMemcpy(device, host.data(), host.size(), cudaMemcpyHostToDevice), "upload");
    return device;
}

std::vector<std::uint8_t> random_codes(std::size_t bytes, std::mt19937& rng) {
    std::vector<std::uint8_t> out(bytes);
    for (auto& b : out) {
        b = static_cast<std::uint8_t>(rng());
    }
    return out;
}

std::vector<std::uint8_t> random_scales(std::size_t bytes, std::mt19937& rng) {
    // UE4M3 0x30..0x40: 0.5 to 2.0.
    std::vector<std::uint8_t> out(bytes);
    for (auto& b : out) {
        b = static_cast<std::uint8_t>(0x30 + rng() % 17);
    }
    return out;
}

std::vector<std::uint16_t> download(const nv_bfloat16* device, std::size_t count) {
    std::vector<std::uint16_t> out(count);
    check(cudaMemcpy(out.data(), device, count * 2, cudaMemcpyDeviceToHost), "download");
    return out;
}

std::uint64_t fnv1a(const std::vector<std::uint16_t>& bits) {
    std::uint64_t h = 1469598103934665603ULL;
    for (const std::uint16_t v : bits) {
        h = (h ^ (v & 0xFFU)) * 1099511628211ULL;
        h = (h ^ (v >> 8U)) * 1099511628211ULL;
    }
    return h;
}

float bf16_value(std::uint16_t bits) {
    const std::uint32_t widened = static_cast<std::uint32_t>(bits) << 16U;
    float out = 0.0F;
    std::memcpy(&out, &widened, sizeof(out));
    return out;
}

/// max |a - b| / max |b|.
double relative_error(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b) {
    double worst = 0.0, scale = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = bf16_value(a[i]), y = bf16_value(b[i]);
        if (!std::isfinite(x)) {
            return INFINITY;
        }
        worst = std::max(worst, std::fabs(x - y));
        scale = std::max(scale, std::fabs(y));
    }
    return scale == 0.0 ? worst : worst / scale;
}

template <class Launch>
double median_us(Launch&& launch, int repeats, double min_ms) {
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "event");
    check(cudaEventCreate(&stop), "event");
    launch();
    check(cudaDeviceSynchronize(), "warm-up");
    check(cudaEventRecord(start), "record");
    launch();
    check(cudaEventRecord(stop), "record");
    check(cudaEventSynchronize(stop), "sync");
    float once = 0.0F;
    check(cudaEventElapsedTime(&once, start, stop), "elapsed");
    const int iters = std::max(3, static_cast<int>(min_ms / std::max(once, 1e-3F)));
    std::vector<double> samples;
    for (int r = 0; r < repeats; ++r) {
        check(cudaEventRecord(start), "record");
        for (int i = 0; i < iters; ++i) {
            launch();
        }
        check(cudaEventRecord(stop), "record");
        check(cudaEventSynchronize(stop), "sync");
        float ms = 0.0F;
        check(cudaEventElapsedTime(&ms, start, stop), "elapsed");
        samples.push_back(ms * 1000.0 / iters);
    }
    check(cudaEventDestroy(start), "event");
    check(cudaEventDestroy(stop), "event");
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4 || (argc - 1) % 3 != 0) {
        std::fprintf(stderr, "usage: fp4_streamk_bench M N K [M N K ...]\n");
        return 2;
    }
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    const int repeats = env_int("REPEATS", 5);
    const double min_ms = env_int("MIN_MS", 200);
    const char* setting = std::getenv(surogate_fork::fp4_sched::kSwitch);
    const std::string sched = setting != nullptr && *setting != '\0' ? setting : "dp";
    const bool direct = surogate_fork::fp4_sched::mode() == surogate_fork::fp4_sched::Mode::Dp;

    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0), "properties");
    std::printf("device %s cc %d.%d sms %d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    const std::size_t workspace_bytes = std::size_t{128} << 20;
    std::byte* workspace = nullptr;
    check(cudaMalloc(&workspace, workspace_bytes), "workspace");
    float* alpha = nullptr;
    check(cudaMalloc(&alpha, sizeof(float)), "alpha");
    const float one = 1.0F;
    check(cudaMemcpy(alpha, &one, sizeof(float), cudaMemcpyHostToDevice), "alpha");

    std::mt19937 rng(97);
    int failures = 0;
    for (int i = 1; i + 2 < argc; i += 3) {
        const int m = std::atoi(argv[i]), n = std::atoi(argv[i + 1]), k = std::atoi(argv[i + 2]);
        std::uint8_t* a = upload(random_codes(static_cast<std::size_t>(m) * k / 2, rng));
        std::uint8_t* b = upload(random_codes(static_cast<std::size_t>(n) * k / 2, rng));
        std::uint8_t* sa = upload(random_scales(scale_bytes(m, k), rng));
        std::uint8_t* sb = upload(random_scales(scale_bytes(n, k), rng));
        nv_bfloat16* d = nullptr;
        const std::size_t count = static_cast<std::size_t>(m) * n;
        check(cudaMalloc(&d, count * 2), "output");
        const double flops = 2.0 * m * n * k;

        const auto entry = [&] {
            matmul_cutlass_fp4_alpha(d, a, b, sa, sb, alpha, workspace, workspace_bytes, m, n, k, nullptr);
        };
        entry();
        check(cudaDeviceSynchronize(), "entry");
        const std::vector<std::uint16_t> reference = download(d, count);
        const double us = median_us(entry, repeats, min_ms);
        std::printf("BENCH sched=%s M=%d N=%d K=%d us=%.2f tflops=%.1f hash=%016llx\n",
                    sched.c_str(),
                    m,
                    n,
                    k,
                    us,
                    flops / us * 1e-6,
                    static_cast<unsigned long long>(fnv1a(reference)));

        if (direct) {
            const auto sk = [&] {
                return surogate_fork::fp4_sched::matmul_sm120_alpha_streamk(d,
                                                                            a,
                                                                            b,
                                                                            sa,
                                                                            sb,
                                                                            alpha,
                                                                            workspace,
                                                                            workspace_bytes,
                                                                            m,
                                                                            n,
                                                                            k,
                                                                            nullptr);
            };
            check(cudaMemset(d, 0xff, count * 2), "poison");
            if (!sk()) {
                std::printf("BENCH sched=sk-direct M=%d N=%d K=%d declined\n", m, n, k);
            } else {
                check(cudaDeviceSynchronize(), "stream-K");
                const std::vector<std::uint16_t> first = download(d, count);
                check(cudaMemset(d, 0xff, count * 2), "poison");
                (void)sk();
                check(cudaDeviceSynchronize(), "stream-K");
                const std::vector<std::uint16_t> second = download(d, count);
                const double error = relative_error(first, reference);
                const bool deterministic = first == second;
                const double sk_us = median_us([&] { (void)sk(); }, repeats, min_ms);
                const bool bad = !(error <= 1e-2) || !deterministic;
                failures += bad ? 1 : 0;
                std::printf("BENCH sched=sk-direct M=%d N=%d K=%d us=%.2f tflops=%.1f hash=%016llx "
                            "rel_err_vs_entry=%.2e deterministic=%d speedup_vs_entry=%.3f%s\n",
                            m,
                            n,
                            k,
                            sk_us,
                            flops / sk_us * 1e-6,
                            static_cast<unsigned long long>(fnv1a(first)),
                            error,
                            deterministic ? 1 : 0,
                            us / sk_us,
                            bad ? "  WRONG" : "");
            }
        }
        cudaFree(a);
        cudaFree(b);
        cudaFree(sa);
        cudaFree(sb);
        cudaFree(d);
    }
    cudaFree(workspace);
    cudaFree(alpha);
    std::printf("%s fp4_streamk_bench (%d wrong)\n", failures == 0 ? "OK" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
