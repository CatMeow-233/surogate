// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Times the CPU AdamW pass of a cpu_training step with FP32 moments (upstream's loops in cpu_adamw.cpp, and the
// same through SUROGATE_FORK_CPU_ADAMW_SIMD=1, T15) against the 8-bit state of fork ledger T38 (cpu_adamw8bit.cpp),
// and the gradient norm with and without SUROGATE_FORK_CPU_NORM_ILP=1 (T39). It links the trainer's own objects,
// compiled with their compile commands (adam8.sh builds and runs it).
//
// usage: adam8bench MODE SHAPE PIN [REPS]
//   MODE   fp32-bf16   FP32 moments, BF16 master and gradient (cpu_adamw_step_bf16_param; the shipped
//                      cpu-offload.yaml); with SUROGATE_FORK_CPU_ADAMW_SIMD=1 the T15 loop
//          fp32-f32    FP32 moments, FP32 master, BF16 gradient (cpu_adamw_step_bf16)
//          8bit-bf16   T38: 8-bit moments, BF16 master and gradient (flash8_step_bf16_param)
//          8bit-f32    T38: 8-bit moments, FP32 master, BF16 gradient (flash8_step_bf16_grad)
//          norm        cpu_gradient_norm_squared over BF16 gradients; prints the norm's bits
//          quality     (adam8bench quality [N] [STEPS] [DECADES] [group]) a noisy quadratic trained with both, see
//                      quality()
//   SHAPE  llama:L:H:I:V as stepbench.cpp
//   PIN    CPUs in the calling thread's mask, 0 = the process mask
//   REPS   timed repetitions after one warm-up step (default 5); the median is printed
// Each AdamW mode also prints the bytes of its moments, the growth of VmRSS while they were allocated and
// initialized (as the first CPU step allocates them), and an FNV-1a hash of the masters and moments after the
// warm-up step, so runs compare across builds, switches and team sizes.
#include "runtime/optimizers/cpu_adamw.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda_bf16.h>

#include "surogate_fork/cpu_adamw8bit.h"
#include "surogate_fork/cpu_step_kernels.h"
#include "surogate_fork/omp_team.h"

namespace {

std::vector<std::size_t> shape(const std::string& spec) {
    long L = 0, h = 0, im = 0, V = 0;
    if (std::sscanf(spec.c_str(), "llama:%ld:%ld:%ld:%ld", &L, &h, &im, &V) != 4) {
        std::fprintf(stderr, "bad SHAPE %s\n", spec.c_str());
        std::exit(2);
    }
    std::vector<std::size_t> params;
    if (V > 0) params.push_back(static_cast<std::size_t>(V * h));
    for (int l = 0; l < L; ++l)
        for (long n : {h, h * h, h * h / 4, h * h / 4, h * h, h, h * im, h * im, h * im})
            params.push_back(static_cast<std::size_t>(n));
    params.push_back(static_cast<std::size_t>(h));
    if (V > 0) params.push_back(static_cast<std::size_t>(V * h));
    return params;
}

std::uint64_t fnv1a(const void* data, std::size_t bytes, std::uint64_t h = 0xcbf29ce484222325ull) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i)
        h = (h ^ p[i]) * 0x100000001b3ull;
    return h;
}

std::uint16_t bf16_bits(float f) {
    const nv_bfloat16 b = __float2bfloat16(f);
    std::uint16_t u;
    std::memcpy(&u, &b, sizeof(u));
    return u;
}

// Gradient-like values: Gaussian-ish magnitudes around `scale`, a heavy tail, both signs, distinct per element.
float synth(std::size_t i, std::uint64_t seed, float scale) {
    std::uint64_t h = (i + 1) * 0x9e3779b97f4a7c15ull ^ (seed + 1) * 0xc2b2ae3d27d4eb4full;
    h ^= h >> 31;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 29;
    const float u1 = (static_cast<float>(h & 0xffffff) + 0.5f) / 16777216.0f;
    const float u2 = static_cast<float>((h >> 24) & 0xffffff) / 16777216.0f;
    float g = std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
    if (((h >> 50) & 255) == 0) g *= 30.0f;  // 1 in 256 elements is an outlier
    return g * scale;
}

void pin(int cpus) {
    if (cpus <= 0) return;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    for (int c = 0; c < cpus; ++c)
        CPU_SET(c, &mask);
    if (pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask) != 0) {
        std::perror("pthread_setaffinity_np");
        std::exit(1);
    }
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double median(std::vector<double> x) {
    std::sort(x.begin(), x.end());
    return x[x.size() / 2];
}

long rss_kb() {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line))
        if (line.rfind("VmRSS:", 0) == 0) return std::strtol(line.c_str() + 6, nullptr, 10);
    return -1;
}

constexpr float kLr = 1e-5f, kBeta1 = 0.9f, kBeta2 = 0.999f, kEps = 1e-8f, kWd = 0.01f, kGradScale = 1.0f / 16384;

struct Tensors {
    std::vector<std::vector<std::uint16_t>> grads, p16;
    std::vector<std::vector<float>> p32;
};

}  // namespace

// A noisy quadratic, 0.5 * mean(a_i (w_i - w*_i)^2) with curvatures a_i log-uniform over DECADES decades around 1
// (per element, or one per 32-element group with "group") and Gaussian gradient noise, trained from the same start with FP32 moments (cpu_adamw_step_bf16) and with the 8-bit state
// (flash8_step_bf16_grad): FP32 masters, BF16 gradients, no weight decay, so the two differ only in how the moments
// are kept. Prints the loss of both at a few steps. A toy for the codec's effect, not a training result.
int quality(std::size_t n, int steps, float decades, bool per_group) {
    std::vector<float> a(n), target(n), w32(n), w8(n), m32(n, 0.0f), v32(n, 0.0f);
    std::vector<std::uint16_t> grad(n);
    std::vector<std::int8_t> m8(n);
    std::vector<std::uint8_t> v8(n);
    std::vector<std::uint16_t> ms(surogate_fork::flash8_groups(n)), vs(surogate_fork::flash8_groups(n));
    const surogate_fork::Flash8State st{m8.data(), v8.data(), ms.data(), vs.data()};
    surogate_fork::flash8_init(st, n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t k = per_group ? i / surogate_fork::kFlash8Group : i;
        const float u = static_cast<float>((k * 2654435761u) % 1000003) / 1000003.0f;
        a[i] = std::pow(10.0f, decades * (u - 0.5f));
        target[i] = synth(i, 5, 0.05f);
        w32[i] = w8[i] = synth(i, 6, 0.05f);
    }
    const auto loss = [&](const std::vector<float>& w) {
        double sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double d = static_cast<double>(w[i]) - target[i];
            sum += 0.5 * a[i] * d * d;
        }
        return sum / static_cast<double>(n);
    };
    const float lr = 1e-3f, noise = 0.02f;
    std::printf("mode=quality n=%zu decades=%g per_group=%d step=0 loss_fp32=%.6e loss_8bit=%.6e\n",
                n,
                decades,
                per_group ? 1 : 0,
                loss(w32),
                loss(w8));
    for (int step = 1; step <= steps; ++step) {
        const float bc1 = 1.0f - std::pow(kBeta1, static_cast<float>(step));
        const float bc2 = 1.0f - std::pow(kBeta2, static_cast<float>(step));
        for (const bool eight : {false, true}) {
            std::vector<float>& w = eight ? w8 : w32;
            for (std::size_t i = 0; i < n; ++i)
                grad[i] =
                    bf16_bits(a[i] * (w[i] - target[i]) + synth(i, 100 + static_cast<std::uint64_t>(step), noise));
            if (eight) {
                surogate_fork::flash8_step_bf16_grad(w.data(),
                                                     grad.data(),
                                                     st,
                                                     n,
                                                     {lr, kBeta1, kBeta2, bc1, bc2, kEps, 0.0f, 1.0f});
            } else {
                optimizers::cpu_adamw_step_bf16(w.data(),
                                                grad.data(),
                                                m32.data(),
                                                v32.data(),
                                                n,
                                                lr,
                                                kBeta1,
                                                kBeta2,
                                                step,
                                                kEps,
                                                0.0f,
                                                1.0f);
            }
        }
        if (step == 10 || step == 100 || step == 300 || step == 1000 || step == steps) {
            const double l32 = loss(w32), l8 = loss(w8);
            std::printf("mode=quality n=%zu step=%d loss_fp32=%.6e loss_8bit=%.6e ratio=%.4f\n",
                        n,
                        step,
                        l32,
                        l8,
                        l8 / l32);
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "quality") {
        const std::size_t n = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : (1u << 20);
        const int steps = argc > 3 ? std::atoi(argv[3]) : 2000;
        const float decades = argc > 4 ? std::strtof(argv[4], nullptr) : 4.0f;
        const bool per_group = argc > 5 && std::string(argv[5]) == "group";
        return quality(n, steps, decades, per_group);
    }
    if (argc < 4) {
        std::fprintf(stderr,
                     "usage: adam8bench MODE SHAPE PIN [REPS] | adam8bench quality [N] [STEPS] [DECADES] [group]\n");
        return 2;
    }
    const std::string mode = argv[1];
    const auto params = shape(argv[2]);
    const int cpus = std::atoi(argv[3]);
    const int reps = argc > 4 ? std::atoi(argv[4]) : 5;
    pin(cpus);
    std::size_t total = 0;
    for (const auto n : params)
        total += n;

    const bool eight = mode.rfind("8bit", 0) == 0;
    const bool f32_master = mode.size() > 4 && mode.substr(mode.size() - 3) == "f32";
    Tensors t;
    t.grads.resize(params.size());
    for (std::size_t k = 0; k < params.size(); ++k) {
        t.grads[k].resize(params[k]);
        for (std::size_t i = 0; i < params[k]; ++i)
            t.grads[k][i] = bf16_bits(synth(i, k, 4.0f));  // summed over 16384 tokens before grad_scale
    }

    if (mode == "norm") {
        std::unordered_map<std::string, Tensor> grads;
        std::vector<std::string> names;
        for (std::size_t k = 0; k < params.size(); ++k) {
            names.push_back("p" + std::to_string(k));
            grads[names.back()] = Tensor::from_pointer(reinterpret_cast<std::byte*>(t.grads[k].data()),
                                                       -1,
                                                       ETensorDType::BF16,
                                                       std::vector<long>{static_cast<long>(params[k])});
        }
        double norm = 0.0;
        std::vector<double> times;
        for (int r = 0; r <= reps; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            norm = optimizers::cpu_gradient_norm_squared(grads, names);
            if (r > 0) times.push_back(ms_since(t0));
        }
        std::uint64_t bits;
        std::memcpy(&bits, &norm, sizeof(bits));
        const double ms = median(times);
        std::printf("mode=norm ilp=%d shape=%s pin=%d elems=%zu ms=%.1f ns_per_elem=%.3f gbps=%.1f norm_bits=%016llx\n",
                    surogate_fork::ordered_sum_ilp_enabled() ? 1 : 0,
                    argv[2],
                    cpus,
                    total,
                    ms,
                    ms * 1e6 / static_cast<double>(total),
                    2.0 * static_cast<double>(total) / (ms * 1e6),
                    static_cast<unsigned long long>(bits));
        return 0;
    }

    for (std::size_t k = 0; k < params.size(); ++k) {
        if (f32_master) {
            t.p32.emplace_back(params[k]);
            for (std::size_t i = 0; i < params[k]; ++i)
                t.p32[k][i] = synth(i, k + 1000, 0.02f);
        } else {
            t.p16.emplace_back(params[k]);
            for (std::size_t i = 0; i < params[k]; ++i)
                t.p16[k][i] = bf16_bits(synth(i, k + 1000, 0.02f));
        }
    }

    // The moments, allocated and initialized as the first CPU step does it.
    const long rss0 = rss_kb();
    std::vector<float> m32, v32;
    std::vector<std::int8_t> m8;
    std::vector<std::uint8_t> v8;
    std::vector<std::uint16_t> ms, vs;
    std::vector<std::size_t> group_offset;
    std::size_t state_bytes = 0;
    if (eight) {
        std::size_t groups = 0;
        for (const auto n : params) {
            group_offset.push_back(groups);
            groups += surogate_fork::flash8_groups(n);
        }
        m8.resize(total);
        v8.resize(total);
        ms.resize(groups);
        vs.resize(groups);
        std::size_t off = 0;
        for (std::size_t k = 0; k < params.size(); ++k) {
            surogate_fork::flash8_init(
                {m8.data() + off, v8.data() + off, ms.data() + group_offset[k], vs.data() + group_offset[k]},
                params[k]);
            off += params[k];
        }
        state_bytes = 2 * total + 4 * groups;
    } else {
        m32.resize(total, 0.0f);
        v32.resize(total, 0.0f);
        state_bytes = 8 * total;
    }
    const long rss1 = rss_kb();

    int team = 0;
    const auto run_step = [&](int step) {
        const float bc1 = 1.0f - std::pow(kBeta1, static_cast<float>(step));
        const float bc2 = 1.0f - std::pow(kBeta2, static_cast<float>(step));
        std::size_t off = 0;
        for (std::size_t k = 0; k < params.size(); ++k) {
            const std::size_t n = params[k];
            if (eight) {
                const surogate_fork::Flash8State st{m8.data() + off,
                                                    v8.data() + off,
                                                    ms.data() + group_offset[k],
                                                    vs.data() + group_offset[k]};
                const surogate_fork::Flash8Step s{kLr, kBeta1, kBeta2, bc1, bc2, kEps, kWd, kGradScale};
                team = f32_master ? surogate_fork::flash8_step_bf16_grad(t.p32[k].data(), t.grads[k].data(), st, n, s)
                                  : surogate_fork::flash8_step_bf16_param(t.p16[k].data(), t.grads[k].data(), st, n, s);
            } else if (f32_master) {
                optimizers::cpu_adamw_step_bf16(t.p32[k].data(),
                                                t.grads[k].data(),
                                                m32.data() + off,
                                                v32.data() + off,
                                                n,
                                                kLr,
                                                kBeta1,
                                                kBeta2,
                                                step,
                                                kEps,
                                                kWd,
                                                kGradScale);
            } else {
                optimizers::cpu_adamw_step_bf16_param(t.p16[k].data(),
                                                      t.grads[k].data(),
                                                      m32.data() + off,
                                                      v32.data() + off,
                                                      n,
                                                      kLr,
                                                      kBeta1,
                                                      kBeta2,
                                                      step,
                                                      kEps,
                                                      kWd,
                                                      kGradScale);
            }
            off += n;
        }
    };

    run_step(1);
    std::uint64_t h = 0xcbf29ce484222325ull;
    for (std::size_t k = 0; k < params.size(); ++k)
        h = f32_master ? fnv1a(t.p32[k].data(), 4 * params[k], h) : fnv1a(t.p16[k].data(), 2 * params[k], h);
    if (eight) {
        h = fnv1a(m8.data(), m8.size(), h);
        h = fnv1a(v8.data(), v8.size(), h);
        h = fnv1a(ms.data(), 2 * ms.size(), h);
        h = fnv1a(vs.data(), 2 * vs.size(), h);
    } else {
        h = fnv1a(m32.data(), 4 * m32.size(), h);
        h = fnv1a(v32.data(), 4 * v32.size(), h);
    }
    std::vector<double> times;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        run_step(2 + r);
        times.push_back(ms_since(t0));
    }
    // Bytes moved per element: master read+write, gradient read, moments read+write (8-bit: 2 B of codes and
    // 1/8 B of FP16 scales each way).
    const double master_b = f32_master ? 8.0 : 4.0;
    const double bytes = master_b + 2.0 + (eight ? 2.0 * (2.0 + 4.0 / 32.0) : 16.0);
    const double med = median(times);
    std::printf("mode=%s simd=%d shape=%s pin=%d team=%d elems=%zu ms=%.1f ns_per_elem=%.3f bytes_per_elem=%.2f "
                "gbps=%.1f state_bytes=%zu rss_growth_kb=%ld hash=%016llx\n",
                mode.c_str(),
                surogate_fork::cpu_adamw_simd_enabled() ? 1 : 0,
                argv[2],
                cpus,
                team,
                total,
                med,
                med * 1e6 / static_cast<double>(total),
                bytes,
                bytes * static_cast<double>(total) / (med * 1e6),
                state_bytes,
                rss1 - rss0,
                static_cast<unsigned long long>(h));
    return 0;
}
