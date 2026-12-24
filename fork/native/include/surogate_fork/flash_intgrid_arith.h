// Fork-owned (ledger T115). Arithmetic of the integer-grid dQ accumulation, shared by the kernels
// (fork/native/src/flash_intgrid) and the host checks (fork/native/tests/host/flash_intgrid_check.cpp).
//
// FlashAttention-2's backward adds one fp32 partial per key block into the dQ accumulator of every
// query row. Its full grid (one thread block per key block) adds them with fp32 atomics in whatever
// order the blocks finish, so the bits change run to run; the deterministic variant gives each of S
// splits its own fp32 copy and sums the copies in order, which bounds the grid to S x documents x heads
// thread blocks (S = 1 for long rows, attention_backend.h). Here every partial is rounded to an int32
// on a per-row power-of-two grid before a plain integer atomic add. Integer addition is associative,
// so the sum, and the dQ written from it, do not depend on the order of the adds: the full grid keeps
// the bits fixed across runs, grids and packings.
//
// The grid of query row i (head h, document b) is 2^-e_i with e_i chosen from an upper bound of the
// row's total |partial| sum, so no add can overflow:
//   x_c       = the fp32 partial of key block c, element d: sum over keys j of block c of
//               bf16(dS_ij) * K_jd   (FA2 multiplies by the softmax scale only at the end)
//   dS_ij     = P_ij * (dP_ij - D_i), dP_ij = dO_i . V_j, D_i = dO_i . O_i, P_ij in [0, 1], sum_j P_ij = 1
//   sum_c |x_c| <= sum_j |bf16(dS_ij)| |K_jd| <= (1 + 2^-8) * sum_j P_ij (|dP_ij| + |D_i|) * max|K|
//              <= (1 + 2^-8) * (a b + a |O_i|) * c  <= 2.04 a b c
// with a = ||dO_i||_2, b = max_j ||V_j||_2 and c = max_{j,d} |K_jd| over the document's keys of the
// K/V head, since |O_i| <= max_j ||V_j|| (a convex combination, then one bf16 rounding) and the fp32
// MMA sums add a relative error below 2^-16. (In exact arithmetic sum_j P_ij |dP_ij - D_i| is a mean
// absolute deviation of values in [-ab, ab], so a b c is the true maximum; the host check's adversarial
// rows reach 1.003 a b c.) The factor 4 of the bound leaves a margin of 1.96x over 2.04 for the row sum
// of P and the fp32 norms. The exponents come from the IEEE exponent fields of a^2, b^2 and c (integer
// arithmetic only, so host and device agree bit for bit and no rounding mode is involved):
//   E(x) = biased exponent - 126, so x < 2^E(x) for every finite x >= 0 (a zero field counts as 1: 0 and
//          subnormals give -125)
//   bound^2 = 16 a^2 b^2 c^2 < 2^S, S = 4 + E(a^2) + E(b^2) + 2 E(c)
//   e_i = kHeadroomLog2 - ceil(S / 2)    =>    2^e_i * bound < 2^30
// Every add is round-to-nearest(x_c * 2^e_i) with |x_c * 2^e_i| <= 2^30 / 1.96, and there are at most
// C = ceil(L / kBlockN) of them per element, so |sum| < 2^30 / 1.96 + C / 2 < 2^31: no overflow for any
// C below 2^30. The error of the integer sum against the exact sum of the same partials is at most
// C / 2 grid steps, |delta| <= C * 2^-(e_i + 1) <= C * 2^-31 * 2^ceil(S/2), and 2^ceil(S/2) is at most
// 8 times the bound (one bit for each of the three exponent fields, a^2 and b^2 count half), so
// |delta| <= C * bound * 2^-28 = C * a b c * 2^-26. At C = 512 (32k keys, kBlockN = 64) that is
// a b c * 2^-17, below the worst case of the fp32 atomic sum it replaces ((C - 1) * 2^-24 * sum |x_c|).
// kBlockN is 32 for head dim 256, so C = 1024 at 32k keys and 2048 at 64k.
// That comparison is with the fp32 sum's worst case only. The step is absolute (it follows a b c, with c the largest
// |K| over the whole document and every head dim), not the size of the row's dQ: with diffuse attention the true
// elements shrink like 1/sqrt(L), and K outlier channels make c large against the typical |K|. On long documents
// the grid's rounding then becomes the larger error. Host emulation (fork/native/tests/host/flash_intgrid_check.cpp
// section 7, last rows of one document, two K channels 20x the others): mean |dQ - fp64| 1.08x the in-order fp32
// sum's with hdim 128 at 4k tokens, 1.53x at 16k, 3.52x at 32k (0.75 % of mean |dQ| against 0.21 %), 8.25x at 64k
// (1.7 % against 0.20 %); with hdim 256 (kBlockN 32, twice the adds) 4.29x at 16k (0.92 % against 0.21 %), 7.70x at
// 32k, 17.9x at 64k (3.9 % against 0.22 %); 1.05x at 32k / hdim 128 without the outlier channels. The largest
// |int sum| measured there is below 4.1e-5 of 2^31 (the fit bound above is what rules out an overflow).
//
// Special rows: a, b or c non-finite (NaN/Inf in dO, K or V), or a bound above 2^156 (e_i < -126, no
// normal float scale), get the NaN scale; so does a row whose Q or forward LSE is not finite (the row-scale
// kernel checks both), since its scores, and so its partials, cannot be bounded. A NaN-scale row adds
// __float2int_rn(NaN) = 0 everywhere and converts to NaN, as the fp32 path would write NaN or Inf. With
// those rows excluded every input is finite and the bound holds, so no add saturates. A row whose bound is
// tiny takes e_i = 126 (the bound is then below 2^-96 and 2^126 * bound < 2^30 still holds).
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define SUROGATE_FORK_INTGRID_HD __host__ __device__ __forceinline__
#else
#define SUROGATE_FORK_INTGRID_HD inline
#endif

namespace surogate_fork::flash_intgrid {

constexpr int kHeadroomLog2 = 30;   ///< 2^e * bound < 2^kHeadroomLog2
constexpr int kBoundFactorLog2 = 2; ///< bound = 2^2 * a * b * c (4 >= 2.04 needed, see above)
constexpr int kMaxExp = 126;        ///< largest e: 2^126 is a normal float
constexpr int kMinExp = -126;       ///< smallest e: 2^-e = 2^126 is still a normal float
constexpr std::uint32_t kNaNBits = 0x7fc00000u;

SUROGATE_FORK_INTGRID_HD std::uint32_t bits_of(float x) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(x);
#else
    std::uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

SUROGATE_FORK_INTGRID_HD float float_of(std::uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

/// Biased exponent field of a float (0..255); 255 = NaN or Inf.
SUROGATE_FORK_INTGRID_HD int exponent_field(float x) {
    return static_cast<int>((bits_of(x) >> 23) & 0xffu);
}

/// E(x) for finite x >= 0: x < 2^E(x). Zero and subnormals give -125 (the exponent field read as 1).
SUROGATE_FORK_INTGRID_HD int ceil_exponent(float x) {
    const int f = exponent_field(x);
    return (f == 0 ? 1 : f) - 126;
}

/// ceil(s / 2) for any int s.
SUROGATE_FORK_INTGRID_HD int ceil_half(int s) {
    return s >= 0 ? (s + 1) / 2 : -((-s) / 2);
}

/// Grid exponent e of a query row from dO_sq = ||dO_i||^2, v_sq = max_j ||V_j||^2 and k_abs = max |K_jd|
/// (all >= 0 or non-finite). Returns false when no finite scale exists (the row is written as NaN).
SUROGATE_FORK_INTGRID_HD bool row_exponent(float do_sq, float v_sq, float k_abs, int* e_out) {
    if (exponent_field(do_sq) == 255 || exponent_field(v_sq) == 255 || exponent_field(k_abs) == 255) return false;
    const int s = 2 * kBoundFactorLog2 + ceil_exponent(do_sq) + ceil_exponent(v_sq) + 2 * ceil_exponent(k_abs);
    int e = kHeadroomLog2 - ceil_half(s);
    if (e > kMaxExp) e = kMaxExp;
    if (e < kMinExp) return false;
    *e_out = e;
    return true;
}

/// 2^e as a float (kMinExp <= e <= kMaxExp).
SUROGATE_FORK_INTGRID_HD float pow2(int e) {
    return float_of(static_cast<std::uint32_t>(e + 127) << 23);
}

/// The row's scale as stored in the row-scale array: 2^e, or NaN.
SUROGATE_FORK_INTGRID_HD float row_scale(float do_sq, float v_sq, float k_abs) {
    int e = 0;
    return row_exponent(do_sq, v_sq, k_abs, &e) ? pow2(e) : float_of(kNaNBits);
}

/// 1 / scale, exact (scale = 2^e with kMinExp <= e <= kMaxExp). NaN stays NaN; 0 (an unused padding row)
/// gives NaN as well, so a conversion that read such a row would not pass silently.
SUROGATE_FORK_INTGRID_HD float inverse_scale(float scale) {
    const int f = exponent_field(scale);
    if (f == 0 || f == 255) return float_of(kNaNBits);
    return float_of(static_cast<std::uint32_t>(254 - f) << 23);
}

/// The dQ value of an accumulated element before its bf16 rounding: (float)acc * 2^-e * softmax_scale, the
/// conversion kernel's formula (`inv` = inverse_scale of the row's scale).
SUROGATE_FORK_INTGRID_HD float convert_value(std::int32_t acc, float inv, float softmax_scale) {
    return static_cast<float>(acc) * inv * softmax_scale;
}

/// True when the scaled partial cannot be rounded to an int32 (NaN or |v| >= 2^31). The host check asserts
/// it never holds for finite inputs; the kernel relies on the bound instead of testing every product.
SUROGATE_FORK_INTGRID_HD bool scaled_out_of_range(float v) {
    // 2^31 has exponent field 158; NaN/Inf have 255.
    return exponent_field(v) >= 158;
}

}  // namespace surogate_fork::flash_intgrid
