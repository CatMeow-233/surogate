// Scalar arithmetic and lane layout of the q8_1 activation planes (ledger T63), shared by the
// fork's fused rmsnorm + quantize kernel (fork/native/serve/ggml/ggml_decode_fusion.cu) and its
// host check (fork/native/tests/host/ggml_decode_fusion_check.cpp).
//
// The planes are what quantize_q8_1_planes_kernel (csrc/src/serve/ops/linear/ggml/ggml_q8_1.cu)
// writes for every group of 32 consecutive BF16 values x_i:
//
//   amax = max |x_i|            (fmaxf over the group)
//   d    = amax / 127           (one IEEE division)
//   q_i  = amax == 0 ? 0 : (int8) roundf(x_i / d)
//   ds   = half2(d, d * (float) sum q_i)
//
// None of the four depends on the order in which the group's values are visited: fmaxf is
// commutative and associative (also with NaN, which it skips), the division and roundf are
// per value, and the sum is of integers. That is what lets the fused kernel quantise from the
// lane layout of the rmsnorm kernel (two values a lane, sixteen lanes a group) and still write
// the bytes the separate kernel (one value a lane, a warp a group) writes. Each function below
// is one rounding per operation, with no a*b+c that nvcc could contract.

#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define SUROGATE_FORK_Q8_HD __host__ __device__ __forceinline__
#else
#define SUROGATE_FORK_Q8_HD inline
#endif

namespace surogate_fork::ggml_q8 {

/// Values per quantisation group (QK8_1).
inline constexpr int kGroup = 32;

/// The group scale d = amax / 127.
SUROGATE_FORK_Q8_HD float scale(float amax) { return amax / 127.0f; }

/// The code of one value: q = round(x / d), 0 for an all-zero group.
SUROGATE_FORK_Q8_HD std::int8_t code(float x, float amax, float d) {
    return amax == 0.0f ? std::int8_t{0} : static_cast<std::int8_t>(roundf(x / d));
}

/// The second half of the ds pair: d times the sum of the group's codes.
SUROGATE_FORK_Q8_HD float code_sum(float d, int sum_of_codes) {
    return d * static_cast<float>(sum_of_codes);
}

// ------------------------------------------------------------------ the fused norm's lane layout
//
// The fused norm holds two consecutive values a lane (pair p holds values 2p and 2p+1 of a row),
// and pair p sits on lane p % 32 (its block size is a multiple of 32). A group is then the
// kPairLanes lanes of one shuffle segment: the kernel reduces amax and the code sum with
// warp_max<kPairLanes> / warp_sum<kPairLanes>, stores the pair's two codes at code_pair_index(pair)
// and, on the group's first lane, the ds pair at ds_index(pair).

/// Lanes holding one group: a shuffle segment of this width.
inline constexpr int kPairLanes = kGroup / 2;
static_assert(kPairLanes * 2 == kGroup && (kPairLanes & (kPairLanes - 1)) == 0);

/// One lane's contribution to the group's amax.
SUROGATE_FORK_Q8_HD float pair_amax(float x0, float x1) { return fmaxf(fabsf(x0), fabsf(x1)); }

/// Where pair `pair`'s two codes go in the row's codes plane, counted in code pairs (char2).
SUROGATE_FORK_Q8_HD int code_pair_index(int pair) { return pair; }

/// log2(kPairLanes).
inline constexpr int kPairLanesShift = 4;
static_assert((1 << kPairLanesShift) == kPairLanes);

/// Whether pair `pair` (>= 0) is the lane that stores its group's ds pair.
SUROGATE_FORK_Q8_HD bool ds_lane(int pair) { return (pair & (kPairLanes - 1)) == 0; }

/// The row's ds index of pair `pair`'s (>= 0) group.
SUROGATE_FORK_Q8_HD int ds_index(int pair) { return pair >> kPairLanesShift; }

} // namespace surogate_fork::ggml_q8
