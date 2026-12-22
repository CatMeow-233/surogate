#pragma once

// The lean weight-once multi-column K-quant dot (ledger T58, SUROGATE_SERVE_GGML_DECODE_COLUMNS=1).
//
// One warp computes one weight row against `Columns` activation columns, decoding each superblock
// once, and returns each column's result bit-identical to upstream's single-column dense_k_dot
// (ggml_dense_decode.cuh). That function's floating-point work per column is fixed:
//
//   per 32-value (Q4_K, Q5_K) or 16-value (Q6_K) group G of superblock b:
//     Q4_K, Q5_K: s = low(ds[c][8b + G]),           v = fma(dm.x * sc_G, dot, -(dm.y * m_G) * sum)
//     Q6_K:       s = (d * scales[G]) * low(ds[c][8b + G/2]),   v = dot
//   two chains, one per group parity p:  acc_p = fma(s, v, acc_p) over b ascending, G = p, p+2, ...
//   result = acc_0 + acc_1
//
// where dot and sum are exact integers (dp4a over the group's codes, and over the activation codes
// alone). Upstream computes dot and sum in every lane of the group (two xor-shuffles each), then
// broadcasts s and v of each group to all 32 lanes (two shuffles a group), so all 32 lanes run both
// chains redundantly: 12 shuffles per superblock and column for Q4_K/Q5_K, 17 for Q6_K.
//
// Here the integers are reduce-scattered instead: within one group's lanes (4 or 2), each lane ends
// up with the exact totals of one column (Q4_K/Q5_K pack dot and sum into one word, dot * 2^13 + sum,
// exact for |sum| <= 32 * 128 and |dot| <= 32 * 31 * 128). The lane that owns (G, c) forms v, and
// for Q6_K also s, with upstream's expressions. Chain (c, p) then runs in one lane, lane p * lanes + j
// for the pass's j-th column, which pulls each group's words from the owner of (G, c): v alone for
// Q4_K/Q5_K, whose s it loads itself (the activation scales of its column), s and v for Q6_K. The
// FMA chains, their order and the final add are upstream's. Per superblock and pass of up to
// `lanes` columns this is (width - 1) + log2(lanes / width) reduce shuffles plus groups / 2 (Q4_K,
// Q5_K) or groups (Q6_K) chain shuffles: 7 for four Q4_K columns against 48, 17 for two Q6_K
// columns against 34.
//
// CPU proof: fork/patches/tests/native/test_ggml_decode_columns.py compiles this file and upstream's
// dense_k_dots (cut from its source) as host C++, runs each warp as 32 lanes in lock step, and
// compares the two bit for bit. Under that probe SUROGATE_FORK_GGML_COLUMNS_HOST_PROBE is defined and the
// probe supplies the codecs and intrinsics.

#ifndef SUROGATE_FORK_GGML_COLUMNS_HOST_PROBE
#include "ops/linear/ggml/ggml_prefill_codec.cuh"
#endif

#include <cstdint>
#include <type_traits>
#include <utility>

namespace surogate_fork::ggml_columns {

namespace gg = sinfer::ops::detail::ggml;

/// Lanes per group, groups per superblock, and chain rounds (groups per K partition).
template <class Codec>
struct KLayout {
    static constexpr int kWidth  = Codec::kScaleWidth;
    static constexpr int kLanes  = kWidth / 8;
    static constexpr int kGroups = gg::QK_K / kWidth;
    static constexpr int kRounds = kGroups / 2;
    static_assert(kLanes * kGroups == 32, "one superblock covers the warp");
};

/// Columns per pass: the group's lanes, one column each.
template <class Codec, int Columns>
inline constexpr int kLeanPasses = (Columns + KLayout<Codec>::kLanes - 1) / KLayout<Codec>::kLanes;

/// The pass's width: its column count rounded up to a power of two, at most the group's lanes.
__host__ __device__ constexpr int lean_pass_width(int remaining, int lanes) {
    int width = 1;
    while (width < remaining && width < lanes) { width *= 2; }
    return width;
}

/// Q4_K/Q5_K partial sums travel as one word: dot * 2^13 + sum, |sum| < 2^12.
__device__ __forceinline__ int pack_dot_sum(int dot, int sum) { return dot * 8192 + sum; }
__device__ __forceinline__ int packed_sum(int word) {
    return static_cast<int>(static_cast<unsigned>(word) << 19) >> 19;
}
__device__ __forceinline__ int packed_dot(int word, int sum) { return (word - sum) >> 13; }

/// Exact integer reduce-scatter over one group's `Lanes` lanes: `v[j]` is this lane's partial for
/// the pass's column j; the result is the group's total for column (lane % Lanes) % Width.
template <int Lanes, int Width>
__device__ __forceinline__ int reduce_scatter(int (&v)[Width]) {
    static_assert(Width >= 1 && Width <= Lanes && (Width & (Width - 1)) == 0);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int d = Width / 2; d >= 1; d /= 2) {
        const bool upper = (lane & d) != 0;
#pragma unroll
        for (int i = 0; i < d; ++i) {
            const int send = upper ? v[i] : v[i + d];
            const int keep = upper ? v[i + d] : v[i];
            v[i]           = keep + __shfl_xor_sync(0xffffffffu, send, d);
        }
    }
#pragma unroll
    for (int d = Width; d < Lanes; d *= 2) { v[0] += __shfl_xor_sync(0xffffffffu, v[0], d); }
    return v[0];
}

/// A row of K-quant superblocks against `Columns` int8 activation columns (`x` [Columns][k],
/// `scales` [Columns][k / 32], as dense_k_dots reads them). On return lane j of the first
/// width(pass) lanes holds column pass * lanes + j in total[pass]; other lanes hold no result.
template <class Codec, int Columns>
__device__ __forceinline__ void lean_k_dots(const typename Codec::Block* __restrict__ w,
                                            const std::int8_t* __restrict__ x,
                                            const __half2* __restrict__ scales, int k,
                                            float (&total)[kLeanPasses<Codec, Columns>]) {
    using Layout              = KLayout<Codec>;
    constexpr int lanes       = Layout::kLanes;
    constexpr int passes      = kLeanPasses<Codec, Columns>;
    constexpr unsigned kFull  = 0xffffffffu;
    static_assert(Columns >= 1 && Columns <= 8);
    const int lane     = threadIdx.x & 31;
    const int group    = lane / lanes;
    const int position = lane % lanes;
    const int offset   = position * 8;
    float acc[passes];
#pragma unroll
    for (int p = 0; p < passes; ++p) { acc[p] = 0.0f; }
#pragma unroll 2
    for (int block = 0; block < k / gg::QK_K; ++block) {
        const auto& b = w[block];
        // The superblock's codes for this lane, as dense_k_dots decodes them.
        unsigned q0, q1;
        float2 pair{};
        float ws = 0;
        if constexpr (Codec::kHasMin) {
            const auto* qs  = reinterpret_cast<const unsigned*>(b.qs + 32 * (group / 2) + offset);
            const int shift = 4 * (group & 1);
            q0              = (qs[0] >> shift) & 0x0f0f0f0fu;
            q1              = (qs[1] >> shift) & 0x0f0f0f0fu;
            if constexpr (std::is_same_v<Codec, gg::GgmlQ5KPrefill>) {
                const auto* qh = reinterpret_cast<const unsigned*>(b.qh + offset);
                q0 |= ((qh[0] >> group) & 0x01010101u) << 4;
                q1 |= ((qh[1] >> group) & 0x01010101u) << 4;
            }
            pair = Codec::scale_pair(reinterpret_cast<const std::uint8_t*>(&b), group);
        } else {
            const int half   = group / 8;
            const int stripe = (group % 8) / 2;
            const int pos    = (group & 1) * 16 + offset;
            const int shift  = 4 * (stripe / 2);
            const auto* ql   = b.ql + 64 * half + 32 * (stripe & 1) + pos;
            const auto* qh   = b.qh + 32 * half + pos;
            q0               = gg::GgmlQ6KPrefill::minus_32(
                ((gg::GgmlQ6KPrefill::load_word(ql) >> shift) & 0x0f0f0f0fu) |
                (((gg::GgmlQ6KPrefill::load_word(qh) >> (2 * stripe)) & 0x03030303u) << 4));
            q1 = gg::GgmlQ6KPrefill::minus_32(
                ((gg::GgmlQ6KPrefill::load_word(ql + 4) >> shift) & 0x0f0f0f0fu) |
                (((gg::GgmlQ6KPrefill::load_word(qh + 4) >> (2 * stripe)) & 0x03030303u) << 4));
            ws = __half2float(b.d) * static_cast<float>(b.scales[group]);
        }
        const auto pass = [&]<int P>() {
            constexpr int c0    = P * lanes;
            constexpr int width = lean_pass_width(Columns - c0, lanes);
            // This lane's partial integer sums for the pass's columns.
            int part[width];
#pragma unroll
            for (int j = 0; j < width; ++j) {
                part[j] = 0;
                if (c0 + j < Columns) {
                    const auto* xv = reinterpret_cast<const int*>(
                        x + std::int64_t(c0 + j) * k + block * gg::QK_K + lane * 8);
                    const int dot =
                        __dp4a(static_cast<int>(q1), xv[1], __dp4a(static_cast<int>(q0), xv[0], 0));
                    if constexpr (Codec::kHasMin) {
                        const int sum = __dp4a(0x01010101, xv[1], __dp4a(0x01010101, xv[0], 0));
                        part[j]       = pack_dot_sum(dot, sum);
                    } else {
                        part[j] = dot;
                    }
                }
            }
            const int mine   = reduce_scatter<lanes, width>(part);
            const int column = c0 + (position & (width - 1));
            if constexpr (Codec::kHasMin) {
                // Only lanes below 2 * lanes run a chain; this is its parity.
                const bool chain = lane < 2 * lanes && position < width && column < Columns;
                const int parity = lane / lanes;
                const auto low   = [](unsigned word) {
                    return __low2float(*reinterpret_cast<const __half2*>(&word));
                };
                // The chain's activation scales: the superblock's eight half2 of its column.
                unsigned act[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) { act[e] = 0u; }
                if (chain) {
                    const auto* base = reinterpret_cast<const uint4*>(
                        scales + std::int64_t(column) * (k / 32) + block * 8);
                    const uint4 lo = base[0];
                    const uint4 hi = base[1];
                    act[0] = lo.x; act[1] = lo.y; act[2] = lo.z; act[3] = lo.w;
                    act[4] = hi.x; act[5] = hi.y; act[6] = hi.z; act[7] = hi.w;
                }
                // The owner of (group, column) forms v exactly as dense_k_dots does.
                const int sum     = packed_sum(mine);
                const int dot     = packed_dot(mine, sum);
                const float value =
                    __fmaf_rn(pair.x, static_cast<float>(dot), -pair.y * static_cast<float>(sum));
#pragma unroll
                for (int g = 0; g < Layout::kRounds; ++g) {
                    // Chain (column, parity) reads group parity + 2g, same position.
                    const float v = __shfl_sync(kFull, value, (lane + 2 * g * lanes) & 31);
                    const float s = low(parity ? act[2 * g + 1] : act[2 * g]);
                    acc[P]        = __fmaf_rn(s, v, acc[P]);
                }
            } else {
                // The owner of (group, column) forms s and v exactly as dense_k_dots does.
                const float scale =
                    column < Columns
                        ? ws * __low2float(scales[std::int64_t(column) * (k / 32) + block * 8 + group / 2])
                        : 0.0f;
                const float value = static_cast<float>(mine);
#pragma unroll
                for (int g = 0; g < Layout::kRounds; ++g) {
                    const int source = (lane + 2 * g * lanes) & 31;
                    const float s    = __shfl_sync(kFull, scale, source);
                    const float v    = __shfl_sync(kFull, value, source);
                    acc[P]           = __fmaf_rn(s, v, acc[P]);
                }
            }
        };
        [&]<int... P>(std::integer_sequence<int, P...>) {
            (pass.template operator()<P>(), ...);
        }(std::make_integer_sequence<int, passes>{});
    }
#pragma unroll
    for (int p = 0; p < passes; ++p) { total[p] = acc[p] + __shfl_xor_sync(kFull, acc[p], lanes); }
}

} // namespace surogate_fork::ggml_columns
