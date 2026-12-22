// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Per-element arithmetic of the T37 direct conversion (fork/native/src/fp8_frozen_direct.cu): the value a QLoRA
// storage element dequantizes to, rounded to BF16 as the upstream dequantization kernels store it, and the scale
// the upstream FP8 quantizers derive from an amax. The direct kernels multiply that value by the scale and convert
// it with the same saturating E4M3 conversion as quantize_with_abs_max_kernel, so a direct image equals the
// dequantize-then-quantize image byte for byte. Each function copies the expression of the upstream kernel it
// replaces (named per function; fork/patches/tests/native/test_fp8_frozen_weights.py pins those upstream lines and
// compiles this header on the host against the upstream kernel bodies). The expressions are kept verbatim because
// nvcc contracts a*b+c into an FMA by default: the same expression compiled with the same flags contracts the same
// way, and the first-touch byte comparison on the card (Store::prepare) catches the case where it does not.
// The host build needs no CUDA header.

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define SUROGATE_FORK_FP8F_HD __host__ __device__ __forceinline__
#else
#define SUROGATE_FORK_FP8F_HD inline
#endif

namespace surogate_fork::fp8_frozen::arith {

/// NF4 code values: d_nf4_dequant_lut in csrc/src/kernels/bnb_quant.cu.
#define SUROGATE_FORK_NF4_LUT                                                                               \
    {                                                                                                       \
        -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f, -0.28444138169288635f,    \
            -0.18477343022823334f, -0.09105003625154495f, 0.0f, 0.07958029955625534f, 0.16093020141124725f, \
            0.24611230194568634f, 0.33791524171829224f, 0.44070982933044434f, 0.5626170039176941f,          \
            0.7229568362236023f, 1.0f                                                                       \
    }

/// fp8_scale_from_amax in csrc/src/recipes/fp8_hybrid/kernels/quant.cu (E4M3: fp8_max 448).
SUROGATE_FORK_FP8F_HD float scale_from_amax(float fp8_max, float amax, bool pow2) {
    const float scale = fp8_max / fmaxf(amax, 1e-10f);
    if (!pow2 || !(scale > 0.0f) || !isfinite(scale)) return scale;
    int e = 0;
    frexpf(scale, &e);
    return ldexpf(1.0f, e - 1);
}

#if !defined(__CUDA_ARCH__)
/// Host model of __float2bfloat16 / (nv_bfloat16)(float): round to nearest even, NaN kept quiet.
inline float bf16_round(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu)) {
        u = (u | 0x00400000u) & 0xFFFF0000u;
    } else {
        u += 0x7FFFu + ((u >> 16) & 1u);
        u &= 0xFFFF0000u;
    }
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

/// Host model of __half2float(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3)): exact (every E4M3 value is a half).
inline float e4m3_to_float(std::uint8_t code) {
    const int sign = code >> 7;
    const int e = (code >> 3) & 0xF;
    const int m = code & 7;
    float v;
    if (e == 0xF && m == 7) {
        v = NAN;
    } else if (e == 0) {
        v = static_cast<float>(m) * 0.001953125f;  // m * 2^-9
    } else {
        v = std::ldexp(static_cast<float>(8 + m), e - 10);
    }
    return sign ? -v : v;
}
#endif

/// dequantize_per_block_vec_kernel (block_quant.cu): out = (nv_bfloat16)(fp32_val * scale).
SUROGATE_FORK_FP8F_HD float fp8_block_value(float fp32_val, float block_scale) {
    return fp32_val * block_scale;
}

/// kDequantizeBnBNF4DoubleVectorized / kDequantizeBnBNF4DoubleSimple (bnb_quant.cu): the double-quantized absmax.
SUROGATE_FORK_FP8F_HD float nf4_double_absmax(unsigned char qabsmax, float scale, float offset) {
    return ((float)qabsmax - 128.0f) * scale + offset;
}

/// kDequantizeBnBNF4Vectorized / kDequantizeBnBNF4Simple: dDequantizeNF4(nibble) * absmax.
SUROGATE_FORK_FP8F_HD float nf4_value(float code_value, float absmax) {
    return code_value * absmax;
}

/// Nibble of element `idx` in the packed NF4 data: high nibble first (kDequantizeBnBNF4Simple).
SUROGATE_FORK_FP8F_HD unsigned nf4_nibble(unsigned char packed, long idx) {
    return (idx & 1) ? (packed & 0x0Fu) : (packed >> 4);
}

}  // namespace surogate_fork::fp8_frozen::arith
