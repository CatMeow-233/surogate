// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// 8-bit AdamW state for the cpu_training step (fork ledger T38); surogate_fork/cpu_adamw8bit.h states the contract.
// fork/native/cmake/cpu_step_kernels.cmake compiles this file with -fno-math-errno -ffp-contract=off, into
// surogate-common and into the CPU contract test alike. It needs only the C++ standard library and OpenMP.

#include "surogate_fork/cpu_adamw8bit.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "surogate_fork/omp_team.h"

// The same clone set as cpu_step_kernels.cpp (see there); the benchmark defines it empty to build one ISA at a time.
#ifndef SUROGATE_FORK_SIMD_CLONES
#if defined(__x86_64__) && defined(__linux__) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12
#define SUROGATE_FORK_SIMD_CLONES __attribute__((target_clones("arch=x86-64-v4", "avx2", "default")))
#else
#define SUROGATE_FORK_SIMD_CLONES
#endif
#endif

#if defined(__GNUC__)
#define SUROGATE_FORK_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define SUROGATE_FORK_ALWAYS_INLINE inline
#endif

namespace surogate_fork {

namespace {

inline std::uint32_t f32_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float bits_f32(std::uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float bf16_to_f32(std::uint16_t h) {
    return bits_f32(static_cast<std::uint32_t>(h) << 16);
}

// __float2bfloat16 (round to nearest even, NaN -> 0x7fff), branch-free as in cpu_step_kernels.cpp.
inline std::uint16_t f32_to_bf16(float f) {
    const std::uint32_t u = f32_bits(f);
    const std::uint32_t rounded = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    return (u & 0x7fffffffu) > 0x7f800000u ? std::uint16_t{0x7fff} : static_cast<std::uint16_t>(rounded);
}

inline std::uint16_t f32_to_f16(float f) {
    std::uint32_t x = f32_bits(f);
    const std::uint32_t sign = x & 0x80000000u;
    x ^= sign;
    std::uint32_t o;
    if (x >= 0x47800000u) {
        // |f| >= 65536 (rounds to infinity), infinity or NaN.
        o = x > 0x7f800000u ? 0x7e00u : 0x7c00u;
    } else if (x < 0x38800000u) {
        // |f| < 2^-14: an FP16 subnormal or zero. Adding 0.5 aligns the 10 mantissa bits at the bottom of the float
        // and rounds them to nearest even; subtracting the bits of 0.5 leaves them.
        o = f32_bits(bits_f32(x) + 0.5f) - 0x3f000000u;
    } else {
        const std::uint32_t mant_odd = (x >> 13) & 1u;
        x += 0xc8000fffu;  // rebias the exponent (15 - 127) << 23, plus the rounding bias 0xfff
        x += mant_odd;
        o = x >> 13;
    }
    return static_cast<std::uint16_t>(o | (sign >> 16));
}

inline float f16_to_f32(std::uint16_t h) {
    constexpr std::uint32_t kShiftedExp = 0x7c00u << 13;
    std::uint32_t o = (static_cast<std::uint32_t>(h) & 0x7fffu) << 13;
    const std::uint32_t exp = kShiftedExp & o;
    o += (127u - 15u) << 23;
    if (exp == kShiftedExp) {
        o += (128u - 16u) << 23;  // infinity or NaN
    } else if (exp == 0) {
        o += 1u << 23;  // subnormal: renormalize (the subtraction is exact)
        o = f32_bits(bits_f32(o) - bits_f32(113u << 23));
    }
    return bits_f32(o | ((static_cast<std::uint32_t>(h) & 0x8000u) << 16));
}

// __float2int_rn followed by the device kernel's integer clamp to [lo, hi], in float: rounding to nearest even by
// adding and subtracting 1.5 * 2^23 is exact for |x| < 2^22, and larger values (only infinities reach here) clamp
// anyway. A NaN gives 0, as cvt.rni.s32.f32 does.
inline float round_clamp(float x, float lo, float hi) {
    constexpr float kMagic = 12582912.0f;  // 1.5 * 2^23
    float r = (x + kMagic) - kMagic;
    r = r < lo ? lo : r;
    r = r > hi ? hi : r;
    return r == r ? r : 0.0f;
}

// The device kernel's float(code) / 127.0f and / 255.0f, as multiplications.
constexpr float kInv127 = 1.0f / 127.0f;
constexpr float kInv255 = 1.0f / 255.0f;

// x / d, where d is constant over the call or a group and inv = 1 / d was computed once. Production builds multiply
// by inv. SUROGATE_FORK_FLASH8_EXACT_DIVISION (a test build only; no CMake target of the trainer defines it) divides
// as the device kernel does, so that fork/patches/tests/native/test_cpu_adamw8bit_device.py can require the bits
// of kFlashAdamW8bitKernel compiled as IEEE host C++, not only a bound.
SUROGATE_FORK_ALWAYS_INLINE float div_const(float x, float d, float inv) {
#ifdef SUROGATE_FORK_FLASH8_EXACT_DIVISION
    (void)inv;
    return x / d;
#else
    (void)d;
    return x * inv;
#endif
}

struct LoadF32 {
    static float load(const float* p, std::size_t i) {
        return p[i];
    }
};
struct LoadBF16 {
    static float load(const std::uint16_t* p, std::size_t i) {
        return bf16_to_f32(p[i]);
    }
};

inline float load_param(const float* p, std::size_t i) {
    return p[i];
}
inline float load_param(const std::uint16_t* p, std::size_t i) {
    return bf16_to_f32(p[i]);
}
inline void store_param(float* p, std::size_t i, float x) {
    p[i] = x;
}
inline void store_param(std::uint16_t* p, std::size_t i, float x) {
    p[i] = f32_to_bf16(x);
}

// The per-call constants of a step: the reciprocals that replace the device kernel's divisions by constants.
struct StepConsts {
    float inv_bc1;
    float inv_bc2;
    float decay_mult;  // 1 - lr * weight_decay when weight_decay > 0, else 1
};

// One group of `len` elements (len == kFlash8Group except for a master's last group): kFlashAdamW8bitKernel's
// phases 1-4 for the elements of one of its groups, expression for expression, except that each division by a
// value that is constant over the call or the group (127, 255, bc1, bc2, the two group absmaxes) is a
// multiplication by its reciprocal (see the header). Three divisions per element remain.
template <class GL, std::size_t kLen, class P, class G>
SUROGATE_FORK_ALWAYS_INLINE void group_step(P* __restrict__ p,
                                            const G* __restrict__ g,
                                            std::int8_t* __restrict__ m8,
                                            std::uint8_t* __restrict__ v8,
                                            std::uint16_t* __restrict__ ms,
                                            std::uint16_t* __restrict__ vs,
                                            std::size_t len,
                                            const Flash8Step& s,
                                            const StepConsts& c) {
    const std::size_t n = kLen ? kLen : len;
    float gv[kFlash8Group];
    float mv[kFlash8Group];
    float vv[kFlash8Group];
    float sq[kFlash8Group];
    const float scale1 = f16_to_f32(*ms);
    const float scale2 = f16_to_f32(*vs);
    // Phases 1 and 2: load the gradient, decode the state, update the moments, and take the group absmax of |m|
    // and sqrt(v), compared as int bit patterns as the kernel's atomicMax does.
    std::int32_t amax1 = 0;
    std::int32_t amax2 = 0;
    for (std::size_t j = 0; j < n; ++j) {
        const float graw = GL::load(g, j);
        // All ones for a finite gradient, zero otherwise: the selects below are bit masks, so the loop has no
        // control flow and vectorizes.
        const std::uint32_t keep = 0u - static_cast<std::uint32_t>((f32_bits(graw) & 0x7f800000u) != 0x7f800000u);
        const float gs = graw * s.grad_scale;
        const float m_quantized = div_const(static_cast<float>(m8[j]), 127.0f, kInv127);
        const float m_dec = m_quantized / (2.0f - std::fabs(m_quantized)) * scale1;
        const float v_sqrt_quantized = div_const(static_cast<float>(v8[j]), 255.0f, kInv255);
        const float v_sqrt = v_sqrt_quantized * scale2;
        const float v_dec = v_sqrt * v_sqrt;
        const float m_new = s.beta1 * m_dec + (1.0f - s.beta1) * gs;
        const float v_new = s.beta2 * v_dec + (1.0f - s.beta2) * gs * gs;
        const float m_kept = bits_f32(f32_bits(m_new) & keep);
        const float v_kept = bits_f32(f32_bits(v_new) & keep);
        gv[j] = bits_f32(f32_bits(gs) & keep);
        mv[j] = m_kept;
        vv[j] = v_kept;
        sq[j] = std::sqrt(v_kept);
        const auto b1 = static_cast<std::int32_t>(f32_bits(std::fabs(m_kept)));
        const auto b2 = static_cast<std::int32_t>(f32_bits(sq[j]));
        amax1 = b1 > amax1 ? b1 : amax1;
        amax2 = b2 > amax2 ? b2 : amax2;
    }
    // fmaxf(absmax, 1e-12f), which also maps a NaN absmax to 1e-12f.
    const float raw1 = bits_f32(static_cast<std::uint32_t>(amax1));
    const float raw2 = bits_f32(static_cast<std::uint32_t>(amax2));
    const float abs1 = raw1 > 1e-12f ? raw1 : 1e-12f;
    const float abs2 = raw2 > 1e-12f ? raw2 : 1e-12f;
    const float inv1 = 1.0f / abs1;
    const float inv2 = 1.0f / abs2;
    // Phases 3 and 4: the parameter update with the unquantized moments, then the requantization.
    for (std::size_t j = 0; j < n; ++j) {
        const float param = load_param(p, j);
        const float m_hat = div_const(mv[j], s.bc1, c.inv_bc1);
        const float v_hat = div_const(vv[j], s.bc2, c.inv_bc2);
        // The kernel's `if (weight_decay > 0) param *= 1 - lr * weight_decay`: decay_mult is 1 without decay, and a
        // multiplication by 1 returns its operand (a NaN may come back quieted).
        const float updated = (param - s.lr * m_hat / (std::sqrt(v_hat) + s.eps)) * c.decay_mult;
        // `if (g != 0 || m != 0)` around the update, as a bit-mask select (no control flow, so the loop
        // vectorizes for both master types).
        const std::uint32_t take = 0u - static_cast<std::uint32_t>((gv[j] != 0.0f) | (mv[j] != 0.0f));
        store_param(p, j, bits_f32((f32_bits(updated) & take) | (f32_bits(param) & ~take)));
        const float m_normalized = div_const(mv[j], abs1, inv1);
        const float m_transformed = 2.0f * m_normalized / (1.0f + std::fabs(m_normalized));
        const float m_scaled = m_transformed * 127.0f;
        m8[j] = static_cast<std::int8_t>(round_clamp(m_scaled, -127.0f, 127.0f));
        const float v_normalized = div_const(sq[j], abs2, inv2);
        const float v_scaled = v_normalized * 255.0f;
        v8[j] = static_cast<std::uint8_t>(round_clamp(v_scaled, 0.0f, 255.0f));
    }
    *ms = f32_to_f16(abs1);
    *vs = f32_to_f16(abs2);
}

// [b, e) of one master, b a multiple of kFlash8Group (the master's groups start at its element 0).
template <class GL, class P, class G>
SUROGATE_FORK_ALWAYS_INLINE void
range_step(P* p, const G* g, const Flash8State& st, std::size_t b, std::size_t e, const Flash8Step& s) {
    const StepConsts c{1.0f / s.bc1, 1.0f / s.bc2, s.weight_decay > 0.0f ? 1.0f - s.lr * s.weight_decay : 1.0f};
    std::size_t i = b;
    for (; i + kFlash8Group <= e; i += kFlash8Group) {
        const std::size_t grp = i / kFlash8Group;
        group_step<GL, kFlash8Group>(p + i, g + i, st.m + i, st.v + i, st.ms + grp, st.vs + grp, kFlash8Group, s, c);
    }
    if (i < e) {
        const std::size_t grp = i / kFlash8Group;
        group_step<GL, 0>(p + i, g + i, st.m + i, st.v + i, st.ms + grp, st.vs + grp, e - i, s, c);
    }
}

SUROGATE_FORK_SIMD_CLONES
void range_f32(float* p, const float* g, const Flash8State st, std::size_t b, std::size_t e, const Flash8Step s) {
    range_step<LoadF32>(p, g, st, b, e, s);
}

SUROGATE_FORK_SIMD_CLONES
void range_bf16_grad(float* p,
                     const std::uint16_t* g,
                     const Flash8State st,
                     std::size_t b,
                     std::size_t e,
                     const Flash8Step s) {
    range_step<LoadBF16>(p, g, st, b, e, s);
}

SUROGATE_FORK_SIMD_CLONES
void range_bf16_param(std::uint16_t* p,
                      const std::uint16_t* g,
                      const Flash8State st,
                      std::size_t b,
                      std::size_t e,
                      const Flash8Step s) {
    range_step<LoadBF16>(p, g, st, b, e, s);
}

// Chunks start on multiples of kChunkElems counted from the master's first element: a multiple of the group (groups
// never straddle two threads) and 64 codes of m and of v. A master's codes start at its slot offset inside the
// checkpoint's arrays, which need not be 64-byte aligned, so two threads can share the cache line at a chunk
// boundary (false sharing only: each byte has one writer).
constexpr std::size_t kChunkElems = 64;
static_assert(kChunkElems % kFlash8Group == 0, "a chunk must hold whole groups");

template <class Body>
void run_chunks(std::size_t n, int threads, const Body& body) {
    if (threads <= 1) {
        body(std::size_t{0}, n);
        return;
    }
#ifdef _OPENMP
    const std::size_t units = (n + kChunkElems - 1) / kChunkElems;
#pragma omp parallel num_threads(threads)
    {
        const auto t = static_cast<std::size_t>(omp_get_thread_num());
        const auto k = static_cast<std::size_t>(omp_get_num_threads());
        const std::size_t begin = std::min(n, units * t / k * kChunkElems);
        const std::size_t end = std::min(n, units * (t + 1) / k * kChunkElems);
        if (begin < end) body(begin, end);
    }
#else
    body(std::size_t{0}, n);
#endif
}

}  // namespace

std::uint16_t flash8_f32_to_f16(float f) {
    return f32_to_f16(f);
}

float flash8_f16_to_f32(std::uint16_t h) {
    return f16_to_f32(h);
}

bool cpu_adamw_8bit_enabled() {
    static const bool on = [] {
        const char* value = std::getenv("SUROGATE_FORK_CPU_ADAMW_8BIT");
        return value && std::string_view(value) == "1";
    }();
    return on;
}

int flash8_step_f32(float* param, const float* grad, const Flash8State& st, std::size_t n, const Flash8Step& s) {
    const OmpTeam team(n);
    run_chunks(n, team.threads, [&](std::size_t b, std::size_t e) { range_f32(param, grad, st, b, e, s); });
    return team.threads;
}

int flash8_step_bf16_grad(float* param,
                          const void* grad_bf16,
                          const Flash8State& st,
                          std::size_t n,
                          const Flash8Step& s) {
    const auto* g = static_cast<const std::uint16_t*>(grad_bf16);
    const OmpTeam team(n);
    run_chunks(n, team.threads, [&](std::size_t b, std::size_t e) { range_bf16_grad(param, g, st, b, e, s); });
    return team.threads;
}

int flash8_step_bf16_param(void* param_bf16,
                           const void* grad_bf16,
                           const Flash8State& st,
                           std::size_t n,
                           const Flash8Step& s) {
    auto* p = static_cast<std::uint16_t*>(param_bf16);
    const auto* g = static_cast<const std::uint16_t*>(grad_bf16);
    const OmpTeam team(n);
    run_chunks(n, team.threads, [&](std::size_t b, std::size_t e) { range_bf16_param(p, g, st, b, e, s); });
    return team.threads;
}

void flash8_init(const Flash8State& st, std::size_t n) {
    std::memset(st.m, 0, n);
    std::memset(st.v, 0, n);
    const std::uint16_t init = flash8_f32_to_f16(1e-7f);
    std::fill(st.ms, st.ms + flash8_groups(n), init);
    std::fill(st.vs, st.vs + flash8_groups(n), init);
}

void flash8_decode(const Flash8State& st, std::size_t n, float* m_out, float* v_out) {
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t grp = i / kFlash8Group;
        const float m_quantized = div_const(static_cast<float>(st.m[i]), 127.0f, kInv127);
        m_out[i] = m_quantized / (2.0f - std::fabs(m_quantized)) * flash8_f16_to_f32(st.ms[grp]);
        const float v_sqrt = div_const(static_cast<float>(st.v[i]), 255.0f, kInv255) * flash8_f16_to_f32(st.vs[grp]);
        v_out[i] = v_sqrt * v_sqrt;
    }
}

}  // namespace surogate_fork
