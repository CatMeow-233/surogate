// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Host contract of the 8-bit CPU AdamW state (fork ledger T38, surogate_fork/cpu_adamw8bit.h), without CUDA:
//   1. flash8_f32_to_f16 rounds as the compiler's _Float16 conversion does (round to nearest even, overflow to
//      infinity, subnormals kept) at every rounding decision and on 2^24 spread floats, and flash8_f16_to_f32 is
//      exact for every FP16 value;
//   2. one step of each master type (FP32 master and gradient, FP32 master and BF16 gradient, BF16 master and
//      gradient), run through the library (the production cpu_adamw8bit.cpp with its flags, vectorized clones,
//      OmpTeam teams), gives the bits of the scalar reference below for team sizes 1-4, master sizes with and
//      without a partial last group, and gradients and masters with NaN, infinities, zeros, subnormals and values
//      whose square overflows, over several consecutive steps;
//   3. the first step from the initial state agrees with a float64 evaluation of the same formulas to within a few
//      float ulp of the update, and the requantized codes are within 1 of the float64 codes;
//   4. the switch is read once, and only "1" turns it on (`cpu-adamw8bit-contract switch-only` checks only this).
// The reference is this file's own transcription of the header's formulas, compiled at -O1 -ffp-contract=off
// (CMakeLists.txt), so that neither vectorization nor contraction can make it agree by accident.
// cpu-adamw8bit-contract runs the library with its target_clones, so only the clone this CPU selects; the
// cpu-adamw8bit-contract-<isa> builds (CPU_ADAMW8BIT_ISA defined) run this program against a library built for one
// ISA without clones, and exit 77 (skipped) when the CPU lacks that ISA.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <omp.h>

#include "surogate_fork/cpu_adamw8bit.h"

namespace {

int failures = 0;

void fail(const std::string& what) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++failures;
}

std::uint32_t bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

float from_bits(std::uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// cuda_bf16.hpp's host __float2bfloat16, written out with its branch.
std::uint16_t ref_bf16(float f) {
    const std::uint32_t u = bits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fff;
    const std::uint32_t lsb = (u >> 16) & 1u;
    return static_cast<std::uint16_t>((u + 0x7fffu + lsb) >> 16);
}

float ref_bf16_to_f32(std::uint16_t h) {
    return from_bits(static_cast<std::uint32_t>(h) << 16);
}

float ref_round_clamp(float x, float lo, float hi) {
    if (std::isnan(x)) return 0.0f;
    float r = std::nearbyint(x);  // the default rounding mode: to nearest even
    if (r < lo) r = lo;
    if (r > hi) r = hi;
    return r;
}

// The header's formulas, one element at a time, one group after another.
template <class P, class G>
void ref_step(P* p,
              const G* g,
              std::int8_t* m8,
              std::uint8_t* v8,
              std::uint16_t* ms,
              std::uint16_t* vs,
              std::size_t n,
              const surogate_fork::Flash8Step& s) {
    const float inv127 = 1.0f / 127.0f, inv255 = 1.0f / 255.0f;
    const float inv_bc1 = 1.0f / s.bc1, inv_bc2 = 1.0f / s.bc2;
    for (std::size_t base = 0; base < n; base += 32) {
        const std::size_t len = std::min<std::size_t>(32, n - base);
        const std::size_t grp = base / 32;
        const float scale1 = surogate_fork::flash8_f16_to_f32(ms[grp]);
        const float scale2 = surogate_fork::flash8_f16_to_f32(vs[grp]);
        float gv[32], mv[32], vv[32];
        std::int32_t amax1 = 0, amax2 = 0;
        for (std::size_t j = 0; j < len; ++j) {
            const std::size_t i = base + j;
            float graw;
            if constexpr (sizeof(G) == 2) {
                graw = ref_bf16_to_f32(g[i]);
            } else {
                graw = g[i];
            }
            if (std::isfinite(graw)) {
                const float gs = graw * s.grad_scale;
                const float mq = static_cast<float>(m8[i]) * inv127;
                const float md = mq / (2.0f - std::fabs(mq)) * scale1;
                const float vsq = static_cast<float>(v8[i]) * inv255 * scale2;
                const float vd = vsq * vsq;
                gv[j] = gs;
                mv[j] = s.beta1 * md + (1.0f - s.beta1) * gs;
                vv[j] = s.beta2 * vd + (1.0f - s.beta2) * gs * gs;
            } else {
                gv[j] = mv[j] = vv[j] = 0.0f;
            }
            amax1 = std::max(amax1, static_cast<std::int32_t>(bits(std::fabs(mv[j]))));
            amax2 = std::max(amax2, static_cast<std::int32_t>(bits(std::sqrt(vv[j]))));
        }
        const float abs1 = std::fmax(from_bits(static_cast<std::uint32_t>(amax1)), 1e-12f);
        const float abs2 = std::fmax(from_bits(static_cast<std::uint32_t>(amax2)), 1e-12f);
        const float inv1 = 1.0f / abs1, inv2 = 1.0f / abs2;
        for (std::size_t j = 0; j < len; ++j) {
            const std::size_t i = base + j;
            float param;
            if constexpr (sizeof(P) == 2) {
                param = ref_bf16_to_f32(p[i]);
            } else {
                param = p[i];
            }
            if (gv[j] != 0.0f || mv[j] != 0.0f) {
                const float m_hat = mv[j] * inv_bc1;
                const float v_hat = vv[j] * inv_bc2;
                param = param - s.lr * m_hat / (std::sqrt(v_hat) + s.eps);
                if (s.weight_decay > 0.0f) param = param * (1.0f - s.lr * s.weight_decay);
            }
            if constexpr (sizeof(P) == 2) {
                p[i] = ref_bf16(param);
            } else {
                p[i] = param;
            }
            const float mn = mv[j] * inv1;
            m8[i] = static_cast<std::int8_t>(ref_round_clamp(2.0f * mn / (1.0f + std::fabs(mn)) * 127.0f, -127, 127));
            v8[i] = static_cast<std::uint8_t>(ref_round_clamp(std::sqrt(vv[j]) * inv2 * 255.0f, 0, 255));
        }
        ms[grp] = surogate_fork::flash8_f32_to_f16(abs1);
        vs[grp] = surogate_fork::flash8_f32_to_f16(abs2);
    }
}

void check_f16() {
    // FP16 -> float: every value, against _Float16.
    for (std::uint32_t h = 0; h < 65536; ++h) {
        _Float16 x;
        const auto hb = static_cast<std::uint16_t>(h);
        std::memcpy(&x, &hb, sizeof(x));
        const float want = static_cast<float>(x);
        const float got = surogate_fork::flash8_f16_to_f32(hb);
        if (!(bits(got) == bits(want) || (std::isnan(got) && std::isnan(want)))) {
            fail("f16_to_f32 of " + std::to_string(h));
            return;
        }
    }
    // float -> FP16 at every rounding decision: for each pair of adjacent FP16 magnitudes (and the overflow
    // threshold above the largest), both values, their midpoint, and the floats next to each, with both signs;
    // then 2^24 float bit patterns spread over the whole range, NaNs and infinities included.
    std::vector<float> probes;
    for (std::uint32_t h = 0; h < 0x7c00; ++h) {
        const float lo = surogate_fork::flash8_f16_to_f32(static_cast<std::uint16_t>(h));
        const float hi =
            h + 1 < 0x7c00 ? surogate_fork::flash8_f16_to_f32(static_cast<std::uint16_t>(h + 1)) : 65536.0f;
        const float mid = lo + (hi - lo) / 2;  // exact: FP16 neighbours and their midpoint fit in a float
        for (const float f : {lo, mid, hi}) {
            probes.push_back(f);
            probes.push_back(std::nextafter(f, 0.0f));
            probes.push_back(std::nextafter(f, INFINITY));
        }
    }
    const std::size_t structured = probes.size();
    for (std::size_t k = 0; k < structured; ++k)
        probes.push_back(-probes[k]);
    for (std::uint64_t k = 0; k < (1u << 24); ++k)
        probes.push_back(from_bits(static_cast<std::uint32_t>(k * 0x9e3779b1u + (k >> 7))));
    probes.push_back(INFINITY);
    probes.push_back(-INFINITY);
    probes.push_back(std::nanf(""));
    long long bad = 0;
    float first_bad = 0.0f;
    for (const float f : probes) {
        const _Float16 want = static_cast<_Float16>(f);
        std::uint16_t wb;
        std::memcpy(&wb, &want, sizeof(wb));
        const std::uint16_t got = surogate_fork::flash8_f32_to_f16(f);
        const bool ok = std::isnan(f)
                            ? (got & 0x7c00) == 0x7c00 && (got & 0x3ff) != 0 && (got & 0x8000) == (wb & 0x8000)
                            : got == wb;
        if (!ok && bad++ == 0) first_bad = f;
    }
    if (bad) {
        char text[128];
        std::snprintf(text, sizeof(text), "f32_to_f16 differs from _Float16 on %lld floats, e.g. %a", bad, first_bad);
        fail(text);
    } else {
        std::printf("ok f16 conversions: all 65536 FP16 values, %zu floats at the rounding decisions and 2^24 "
                    "spread\n",
                    2 * structured);
    }
}

// Deterministic data with the special values the kernel must handle.
std::uint64_t mix(std::uint64_t h) {
    h ^= h >> 31;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 29;
    return h;
}

float grad_value(std::size_t i, std::uint64_t seed) {
    const std::uint64_t h = mix((i + 1) * 0x9e3779b97f4a7c15ull ^ (seed + 7) * 0xc2b2ae3d27d4eb4full);
    switch (h % 97) {
        case 0: return std::nanf("");
        case 1: return INFINITY;
        case 2: return -INFINITY;
        case 3: return 0.0f;
        case 4: return -0.0f;
        case 5: return 1e-40f;            // subnormal
        case 6: return 3e38f;             // its square overflows
        case 7: return 65504.0f * 16384;  // the scaled square root of v passes FP16's range
        default: break;
    }
    const float mant = 1.0f + static_cast<float>((h >> 8) & 0xffff) / 65536.0f;
    const int exp = static_cast<int>((h >> 24) % 40) - 20;
    return ((h >> 40) & 1 ? -1.0f : 1.0f) * std::ldexp(mant, exp);
}

float master_value(std::size_t i, std::uint64_t seed) {
    const std::uint64_t h = mix((i + 3) * 0xd6e8feb86659fd93ull ^ seed);
    if (h % 211 == 0) return std::nanf("");
    if (h % 211 == 1) return -0.0f;
    return static_cast<float>(static_cast<std::int64_t>(h % 2000001) - 1000000) * 1e-7f;
}

bool same(float a, float b) {
    return bits(a) == bits(b) || (std::isnan(a) && std::isnan(b));
}

template <class P, class G>
void check_steps(const char* name, std::size_t n, int threads) {
    std::vector<P> p_lib(n), p_ref(n);
    std::vector<G> g(n);
    for (std::size_t i = 0; i < n; ++i) {
        if constexpr (sizeof(P) == 2) {
            p_lib[i] = p_ref[i] = ref_bf16(master_value(i, n));
        } else {
            p_lib[i] = p_ref[i] = master_value(i, n);
        }
    }
    const std::size_t groups = surogate_fork::flash8_groups(n);
    std::vector<std::int8_t> m_lib(n), m_ref(n);
    std::vector<std::uint8_t> v_lib(n), v_ref(n);
    std::vector<std::uint16_t> ms_lib(groups), ms_ref(groups), vs_lib(groups), vs_ref(groups);
    surogate_fork::flash8_init({m_lib.data(), v_lib.data(), ms_lib.data(), vs_lib.data()}, n);
    surogate_fork::flash8_init({m_ref.data(), v_ref.data(), ms_ref.data(), vs_ref.data()}, n);
    omp_set_num_threads(threads);
    for (int step = 1; step <= 4; ++step) {
        for (std::size_t i = 0; i < n; ++i) {
            const float gi = grad_value(i, static_cast<std::uint64_t>(step) * 1000 + n);
            if constexpr (sizeof(G) == 2) {
                g[i] = ref_bf16(gi);
            } else {
                g[i] = gi;
            }
        }
        const surogate_fork::Flash8Step s{1e-3f * static_cast<float>(step),
                                          0.9f,
                                          0.999f,
                                          1.0f - std::pow(0.9f, static_cast<float>(step)),
                                          1.0f - std::pow(0.999f, static_cast<float>(step)),
                                          1e-8f,
                                          step == 3 ? 0.0f : 0.1f,  // one step without decay
                                          1.0f / 4096};
        const surogate_fork::Flash8State st{m_lib.data(), v_lib.data(), ms_lib.data(), vs_lib.data()};
        int team = 0;
        if constexpr (sizeof(P) == 2) {
            team = surogate_fork::flash8_step_bf16_param(p_lib.data(), g.data(), st, n, s);
        } else if constexpr (sizeof(G) == 2) {
            team = surogate_fork::flash8_step_bf16_grad(p_lib.data(), g.data(), st, n, s);
        } else {
            team = surogate_fork::flash8_step_f32(p_lib.data(), g.data(), st, n, s);
        }
        ref_step(p_ref.data(), g.data(), m_ref.data(), v_ref.data(), ms_ref.data(), vs_ref.data(), n, s);
        std::size_t diff = 0;
        for (std::size_t i = 0; i < n; ++i) {
            bool ok;
            if constexpr (sizeof(P) == 2) {
                ok = p_lib[i] == p_ref[i];
            } else {
                ok = same(p_lib[i], p_ref[i]);
            }
            diff += !ok || m_lib[i] != m_ref[i] || v_lib[i] != v_ref[i];
        }
        for (std::size_t k = 0; k < groups; ++k)
            diff += ms_lib[k] != ms_ref[k] || vs_lib[k] != vs_ref[k];
        if (diff) {
            fail(std::string(name) + " n=" + std::to_string(n) + " threads=" + std::to_string(threads) + " (team " +
                 std::to_string(team) + ") step " + std::to_string(step) + ": " + std::to_string(diff) +
                 " elements or groups differ from the reference");
            return;
        }
    }
}

// The first step from the initial state, against float64.
void check_oracle() {
    const std::size_t n = 4096 + 13;
    std::vector<float> p(n), p0(n), g(n);
    for (std::size_t i = 0; i < n; ++i) {
        p[i] = p0[i] = master_value(i, 5);
        float gi = grad_value(i, 11);
        if (!std::isfinite(gi) || std::fabs(gi) > 1e6f) gi = 0.5f;  // finite, representable squares only
        g[i] = gi;
    }
    const std::size_t groups = surogate_fork::flash8_groups(n);
    std::vector<std::int8_t> m(n);
    std::vector<std::uint8_t> v(n);
    std::vector<std::uint16_t> ms(groups), vs(groups);
    const surogate_fork::Flash8State st{m.data(), v.data(), ms.data(), vs.data()};
    surogate_fork::flash8_init(st, n);
    const float lr = 1e-3f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, wd = 0.1f, gscale = 1.0f / 4096;
    const float bc1 = 1.0f - std::pow(b1, 1.0f), bc2 = 1.0f - std::pow(b2, 1.0f);
    surogate_fork::flash8_step_f32(p.data(), g.data(), st, n, {lr, b1, b2, bc1, bc2, eps, wd, gscale});
    double worst_ulps = 0.0;
    int worst_code = 0;
    for (std::size_t base = 0; base < n; base += 32) {
        const std::size_t len = std::min<std::size_t>(32, n - base);
        double a1 = 0.0, a2 = 0.0;
        std::vector<double> md(len), vd(len);
        for (std::size_t j = 0; j < len; ++j) {
            const double gs = static_cast<double>(g[base + j]) * gscale;
            md[j] = (1.0 - b1) * gs;  // decoded initial state is exactly 0
            vd[j] = (1.0 - static_cast<double>(b2)) * gs * gs;
            a1 = std::max(a1, std::fabs(md[j]));
            a2 = std::max(a2, std::sqrt(vd[j]));
        }
        a1 = std::max(a1, 1e-12);
        a2 = std::max(a2, 1e-12);
        for (std::size_t j = 0; j < len; ++j) {
            const std::size_t i = base + j;
            double want = p0[i];
            double update = 0.0;
            if (md[j] != 0.0) {
                update = lr * (md[j] / bc1) / (std::sqrt(vd[j] / bc2) + eps);
                want -= update;
                want *= 1.0 - static_cast<double>(lr) * wd;
            }
            if (!std::isfinite(p0[i])) continue;
            // In ulps of the larger operand of the subtraction: p - update cancels where the two are close.
            const double scale = std::max({std::fabs(want), std::fabs(static_cast<double>(p0[i])), update, 1e-30});
            const double ulp = std::ldexp(1.0, std::ilogb(scale) - 23);
            worst_ulps = std::max(worst_ulps, std::fabs(p[i] - want) / ulp);
            const double mn = md[j] / a1;
            const int m_code = static_cast<int>(std::nearbyint(2.0 * mn / (1.0 + std::fabs(mn)) * 127.0));
            const int v_code = static_cast<int>(std::nearbyint(std::sqrt(vd[j]) / a2 * 255.0));
            worst_code = std::max({worst_code, std::abs(m_code - m[i]), std::abs(v_code - v[i])});
        }
    }
    if (worst_ulps > 4.0 || worst_code > 1) {
        fail("first step vs float64: " + std::to_string(worst_ulps) + " ulp, codes off by " +
             std::to_string(worst_code));
    } else {
        std::printf("ok first step vs float64: masters within %.2f ulp, codes within %d\n", worst_ulps, worst_code);
    }
}

}  // namespace

int main(int argc, char** argv) {
#ifdef CPU_ADAMW8BIT_ISA_FEATURE  // a __builtin_cpu_supports name; the baseline build defines none
    if (!__builtin_cpu_supports(CPU_ADAMW8BIT_ISA_FEATURE)) {
        std::printf("skipped: this CPU lacks %s\n", CPU_ADAMW8BIT_ISA_FEATURE);
        return 77;
    }
#endif
#ifdef CPU_ADAMW8BIT_ISA
    std::printf("library built for %s without clones\n", CPU_ADAMW8BIT_ISA);
#endif
    const bool switch_only = argc > 1 && std::string(argv[1]) == "switch-only";
    const bool first = surogate_fork::cpu_adamw_8bit_enabled();
    setenv("SUROGATE_FORK_CPU_ADAMW_8BIT", first ? "0" : "1", 1);
    if (surogate_fork::cpu_adamw_8bit_enabled() != first) fail("the switch was read again");
    const char* env = std::getenv("CPU_ADAMW8BIT_EXPECT");  // ctest runs the program with the switch set and unset
    if (env && (std::string(env) == "1") != first) fail("the switch reads " + std::to_string(first));
    if (switch_only) {
        if (failures) return 1;
        std::printf("ok the switch reads %d\n", first ? 1 : 0);
        return 0;
    }

    check_f16();
    const int max_threads = std::max(1, std::min(4, omp_get_num_procs()));
    for (const std::size_t n : {std::size_t{1},
                                std::size_t{31},
                                std::size_t{32},
                                std::size_t{33},
                                std::size_t{1000},
                                std::size_t{65536 + 17},
                                std::size_t{300000}}) {
        for (int threads = 1; threads <= max_threads; ++threads) {
            check_steps<float, float>("fp32 master, fp32 grad", n, threads);
            check_steps<float, std::uint16_t>("fp32 master, bf16 grad", n, threads);
            check_steps<std::uint16_t, std::uint16_t>("bf16 master, bf16 grad", n, threads);
        }
    }
    if (!failures) std::printf("ok steps match the scalar reference for teams of 1-%d\n", max_threads);
    check_oracle();
    if (failures) {
        std::fprintf(stderr, "%d 8-bit AdamW contract checks failed\n", failures);
        return 1;
    }
    return 0;
}
