// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host arithmetic of the FP8 rate probe (fork ledger T111), shared by fp8_rate_probe.cu and the host check
// fork/native/tests/host/fp8_bs_check.cpp (fp8_bs_layout_check.cu uses the routing): exact FP8 and BF16 decoding for
// the fp64 oracle, the oracle's error bound, the Qwen3 dense shapes, the MoE layer shapes and the probe's routing.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace fp8_rate {

/// Exact value of an E4M3 (bias 7, subnormal m * 2^-9) or E5M2 (bias 15, subnormal m * 2^-16) code. The probe's
/// operands are finite (cvt.satfinite), so the NaN/Inf codes are not decoded specially.
inline double fp8_value(uint8_t code, bool e5m2) {
    const int sign = code >> 7;
    double v;
    if (e5m2) {
        const int e = (code >> 2) & 31, m = code & 3;
        v = e == 0 ? std::ldexp(m, -16) : std::ldexp(4 + m, e - 17);
    } else {
        const int e = (code >> 3) & 15, m = code & 7;
        v = e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10);
    }
    return sign ? -v : v;
}

/// Exact value of a BF16 bit pattern.
inline double bf16_value(uint16_t bits) {
    uint32_t w = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &w, 4);
    return f;
}

/// The oracle's bound on |got - ref| for one output: half an ulp of BF16 at |ref| (2^-8 relative), K + 1
/// accumulations of sum |a b| at 21 kept mantissa bits (the FP8 tensor-core accumulator keeps about 21-22, so 2^-21
/// per step, any summation order, plus the scale product), and one float rounding of the beta term. A wrong layout,
/// scale or operand order misses by O(|ref|), far outside it.
inline double oracle_bound(double sum_abs_products, double scale, int k, double ref, double c0_abs) {
    return sum_abs_products * scale * (k + 1) * std::ldexp(1.0, -21) + c0_abs * std::ldexp(1.0, -23) +
           std::fabs(ref) * std::ldexp(1.0, -8) + 1e-30;
}

struct Linear {
    const char* model;
    const char* op;
    int in;
    int out;
};

// Qwen3 dense projections as the DSL builds them: fused QKV ((q + 2 kv) heads x 128), fused gate/up (2 x I).
inline const Linear kLinears[] = {
    {"0.6b", "qkv", 1024, 4096},
    {"0.6b", "o", 2048, 1024},
    {"0.6b", "gate_up", 1024, 6144},
    {"0.6b", "down", 3072, 1024},
    {"1.7b", "qkv", 2048, 4096},
    {"1.7b", "o", 2048, 2048},
    {"1.7b", "gate_up", 2048, 12288},
    {"1.7b", "down", 6144, 2048},
    {"4b", "qkv", 2560, 6144},
    {"4b", "o", 4096, 2560},
    {"4b", "gate_up", 2560, 19456},
    {"4b", "down", 9728, 2560},
    {"8b", "qkv", 4096, 6144},
    {"8b", "o", 4096, 4096},
    {"8b", "gate_up", 4096, 24576},
    {"8b", "down", 12288, 4096},
};

struct MoeShape {
    const char* name;
    int experts;
    int hidden;
    int inter;
};
inline const MoeShape kMoeShapes[] = {{"w-a", 128, 2048, 768}, {"m10", 32, 2048, 1792}};

// Deterministic, uneven routing: expert e gets a share proportional to 1 + (hash(e) mod 4), the remainder on expert 0.
// With empty_every = q > 1, every expert e with e % q == q - 1 gets no rows (the zero-row groups of real routing).
inline std::vector<int> make_offsets(int experts, int rows, int empty_every = 0) {
    std::vector<int> w(experts), off(experts + 1, 0);
    long total_w = 0;
    for (int e = 0; e < experts; ++e) {
        w[e] = 1 + static_cast<int>((static_cast<uint32_t>(e) * 2654435761u >> 13) % 4u);
        if (empty_every > 1 && e % empty_every == empty_every - 1) {
            w[e] = 0;
        }
        total_w += w[e];
    }
    int given = 0;
    for (int e = 0; e < experts; ++e) {
        const int r = static_cast<int>(static_cast<long>(rows) * w[e] / total_w);
        off[e + 1] = off[e] + r;
        given += r;
    }
    const int rest = rows - given;
    for (int e = 0; e <= experts; ++e)
        off[e] += e == 0 ? 0 : rest;  // expert 0 takes the remainder
    return off;
}

}  // namespace fp8_rate
