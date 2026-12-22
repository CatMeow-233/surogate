// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Scalar arithmetic of the fork's FP32 sampler normalisers (ledger T42) and the switch that selects them.
//
// Upstream's full-vocabulary sampler routes (csrc/src/serve/ops/kernel/sampling_exact.cuh, sampling_untruncated_exact,
// and sampling_sorted.cuh, sampling_sorted) form every probability mass term as exp((double(x) - max) / T) in FP64:
// a double subtract, a double divide and a double exp per vocabulary token, summed in double. Consumer Blackwell
// (RTX 5090, sm_120) executes FP64 at 1/64 of the FP32 rate, so these loops are the slow part of a nucleus row
// (top_p < 1 with top_k unset) and of a speculative verify column with a wide or untruncated config.
//
// The fork's kernels (surogate_fork/sampler_fp32.cuh) form the same terms in FP32 with an error-free argument:
//
//   term(x, m) = 2^(b), b = (x - m) * log2(e) / T
//
//   1. d = x - m is split exactly into d_hi + d_lo (TwoSum).
//   2. c = log2(e) / T is formed once per row in double and split into c_hi + c_lo.
//   3. b_hi = d_hi * c_hi; the product's rounding error comes back exactly from an FMA; the remaining cross
//      products are added to it as b_lo. |b_lo| <= about 2^-23 |b|.
//   4. term = exp2f(b_hi) * (1 + b_lo ln 2), the second factor applied with one FMA.
//
// What is left is exp2f's own error (CUDA documents at most 2 ulp for exp2f) and the final FMA (half an ulp): a
// relative error of at most 3 * 2^-23 = 3.6e-7 per term (kTermRelBound, with margin), independent of |b|. A plain FP32 exp((x - m) / T) would
// add the argument rounding, |b| * 2^-24 relative, which reaches 1e-5 at |b| = 150; __expf adds 2 + 1.16 |b| ulp.
//
// Each thread accumulates its terms with Neumaier's compensated summation, which keeps the summation error of the
// thread's share within 2^-23 relative (all terms are non-negative), and hands (sum, compensation) on as one double.
// The 256-way block reduction stays in double (upstream's exact_sum), as does the 256-entry scan of the nucleus
// route: these are a few double additions per thread, not per token. The bound the host check
// (fork/native/tests/host/sampler_fp32_check.cpp, run by fork/patches/tests/native/test_sampler_fp32.py) holds the
// implementation to, against a long-double reference on adversarial distributions with exp2f perturbed by +-2 ulp:
//
//   |term_fp32 - term| / term               <= kTermRelBound    (3.6e-7)
//   |total_fp32 - total| / total            <= kTotalRelBound   (6e-7)
//   a nucleus boundary differs from upstream's FP64 boundary only when the exact cumulative mass at that boundary
//   lies within kTotalRelBound * total of top_p * total (the decision band)
//   |p_fp32 - p|                            <= kProbabilityAbsBound (1.1e-6) for every candidate probability p of a
//                                              row whose nucleus boundary agrees with the exact one (always true for
//                                              the untruncated route and for top_p >= 1)
//
// When the boundary does differ (inside the band), the support gains or loses whole tokens: the normaliser changes by
// at least one term, and a candidate at the boundary drops in or out of the support (p becomes 0, or 0 becomes p), so
// p can differ by much more than the bound. The accept test of speculative decoding compares p against a 24-bit
// uniform (granularity 6e-8), so per column an accept decision differs with probability at most 1.1e-6 plus the
// probability that the row's top_p * total lies in the decision band. The sampled token itself is a Gumbel-max draw
// over the support and does not depend on these sums except through the nucleus boundary.
//
// fork/native/tests/host/sampler_fp32_device_check.cpp holds the kernels' device functions themselves (cut out of the
// sources by the same test) to these bounds on 256 host threads, with the nucleus boundary in every 256-element chunk
// of its segment and through the unreached-target fallback.
//
// Everything here is plain float/double arithmetic with explicit rounding (the device build uses the _rn intrinsics,
// which nvcc never contracts), so the host build computes what the kernels compute except for exp2f, whose device
// error the host check models as the documented +-2 ulp. The header needs no CUDA header on the host.

#pragma once

#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__)
#define SUROGATE_FORK_SAMPLER_HD __host__ __device__ __forceinline__
#else
#define SUROGATE_FORK_SAMPLER_HD inline
#endif

namespace surogate_fork::sampler {

/// Bound on the relative error of one mass term: exp2f's 2 ulp (the host check models up to 2.5: its own rounding
/// plus 2 ulp of perturbation) and half an ulp for the final FMA, in units of 2^-23.
inline constexpr double kTermRelBound = 3.0 / 8388608.0;  // 3.58e-7
/// Bound on the relative error of a mass over many terms (see the header comment): the term bound plus 2 ulp of
/// per-thread summation error, rounded up; the double stages add less than 1e-15.
inline constexpr double kTotalRelBound = 6e-7;
/// Bound on the absolute error of a candidate probability p = term / total in [0, 1]: term, total and the final
/// rounding, 3 + 5 + 0.5 ulp, rounded up.
inline constexpr double kProbabilityAbsBound = 1.1e-6;

#if defined(__CUDA_ARCH__)
SUROGATE_FORK_SAMPLER_HD float add_rn(float a, float b) {
    return __fadd_rn(a, b);
}
SUROGATE_FORK_SAMPLER_HD float mul_rn(float a, float b) {
    return __fmul_rn(a, b);
}
SUROGATE_FORK_SAMPLER_HD float fma_rn(float a, float b, float c) {
    return __fmaf_rn(a, b, c);
}
SUROGATE_FORK_SAMPLER_HD float exp2_device(float x) {
    return exp2f(x);
}
#else
// The host check compiles with -ffp-contract=off, so these round once each, as the intrinsics do.
SUROGATE_FORK_SAMPLER_HD float add_rn(float a, float b) {
    return a + b;
}
SUROGATE_FORK_SAMPLER_HD float mul_rn(float a, float b) {
    return a * b;
}
SUROGATE_FORK_SAMPLER_HD float fma_rn(float a, float b, float c) {
    return std::fma(a, b, c);
}
/// The host stand-in for the device exp2f; the host check replaces it to model the device error.
float exp2_device(float x);
#endif

/// log2(e) / T as an unevaluated sum hi + lo of two floats (relative error about 2^-48).
struct ExpScale {
    float hi;
    float lo;
};

SUROGATE_FORK_SAMPLER_HD ExpScale exp_scale(float temperature) {
    const double c = 1.4426950408889634073599246810019 / static_cast<double>(temperature);
    const float hi = static_cast<float>(c);
    return {hi, static_cast<float>(c - static_cast<double>(hi))};
}

/// exp((x - m) / T) for finite x <= m, with the argument carried error-free into exp2f (see the header comment).
SUROGATE_FORK_SAMPLER_HD float mass_term(float x, float m, ExpScale scale) {
    // TwoSum: d_hi + d_lo == x - m exactly.
    const float dh = add_rn(x, -m);
    const float bp = add_rn(dh, -x);
    const float ap = add_rn(dh, -bp);
    const float dl = add_rn(add_rn(x, -ap), add_rn(-m, -bp));
    const float bh = mul_rn(dh, scale.hi);
    const float e = exp2_device(bh);
    if (!(e > 0.0f)) {
        return 0.0f;
    }                                            // underflow, or x - m overflowed to -inf
    const float be = fma_rn(dh, scale.hi, -bh);  // exact rounding error of dh * c_hi
    const float bl = add_rn(be, fma_rn(dh, scale.lo, mul_rn(dl, scale.hi)));
    return fma_rn(e, mul_rn(bl, 0.693147180559945309417232f), e);
}

/// Neumaier's compensated sum of non-negative floats; value() carries both parts on as one double.
struct CompensatedSum {
    float sum = 0.0f;
    float comp = 0.0f;
    SUROGATE_FORK_SAMPLER_HD void add(float v) {
        const float t = add_rn(sum, v);
        comp = add_rn(comp, sum >= v ? add_rn(add_rn(sum, -t), v) : add_rn(add_rn(v, -t), sum));
        sum = t;
    }
    SUROGATE_FORK_SAMPLER_HD double value() const {
        return static_cast<double>(sum) + static_cast<double>(comp);
    }
};

/// term / total as a float probability; total > 0.
SUROGATE_FORK_SAMPLER_HD float probability(float term, double total) {
    return static_cast<float>(static_cast<double>(term) / total);
}

/// SUROGATE_SERVE_SAMPLER_FP32=1 sends nucleus and wide rows (sampling_wide_kernel) and wide or untruncated speculative
/// verify rows (speculative_accept_wide_kernel) to the fork's FP32 kernels; unset, 0 or any other value keeps
/// upstream's FP64 kernels. Read once per process, as the engine's other routing switches are, so a captured graph
/// and every later launch take the same kernel.
inline bool sampler_fp32_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("SUROGATE_SERVE_SAMPLER_FP32");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

}  // namespace surogate_fork::sampler
