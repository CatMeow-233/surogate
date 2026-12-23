// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Bounded top-128 selection with a certificate for the wide sampling rows (ledger T127, roadmap serve R17): the
// switch, the workspace layout and the certificate arithmetic, shared by the kernels
// (surogate_fork/sampler_bounded.cuh) and the host checks. No CUDA header is needed on the host.
//
// Which rows. sample_batch_launch (csrc/src/serve/ops/launcher/sampling.cu) sends every "filtered wide" row
// (temperature > 0 and either top_k > 20, or top_k unset with top_p < 1; sampling_filtered_wide) through
// sampling_sort_launch, which sorts the whole vocabulary of the row as 64-bit (value, id) keys -- tiles of 1024, then
// log2(V / 1024) merge passes over the whole row, 8 at Gemma's 262,144 tokens -- and then through sampling_wide_kernel,
// which reads the support off the sorted prefix and draws by Gumbel-max over it (sampling_sorted, or T42's
// sampling_sorted_fp32 with SUROGATE_SERVE_SAMPLER_FP32=1). Only the prefix the support covers is ever read.
//
// What the fork does with SUROGATE_SERVE_SAMPLER_BOUNDED=1, for those rows, before the sort:
//
//   1. maxima and threshold: the key of every group of 256 tokens is reduced to its maximum (kGroupItems); then one
//      CTA per row (bounded_threshold_kernel) sorts the S = ceil(V / 256) group maxima, keeps the row maximum M and the
//      threshold L = the 128th largest group maximum (0 when fewer than 128 groups hold a finite token), and resets
//      the row's counters. 128 distinct tokens are >= L, so every token of the row's top 128 is >= L.
//   2. collect: every token whose key is >= L (and finite) is a survivor and is appended to the row's survivor list
//      (at most kSurvivorCap kept; the count goes on, so an overflow is seen). Each tile of 2048 tokens also counts
//      the finite tokens at or above the min_p floor and sums, for the tokens that are not survivors, their mass
//      terms exp((x - M) / T) with T42's FP32 mass_term (the tail).
//   3. finish (one CTA per row): sorts the survivors; their first 128 keys are exactly the first 128 entries of the
//      array the full sort would produce (zeros past the finite tokens, as there). Then decide() below picks a route:
//        kPrefix   top_k in (0, 128], or at most 128 tokens survive the min_p floor: the support lies in the first 128
//                  entries, and sampling_sorted(_fp32) itself is called on those 128 entries with domain 128. It reads
//                  only entries below the support, which are the same entries upstream reads, so the result is
//                  bit-identical by construction.
//        kNucleus  top_p < 1 over more than 128 tokens (top_k unset or not smaller than the count): the nucleus
//                  boundary b is found from the 128 head terms (computed exactly as the active route computes them:
//                  exp((double(x) - M) / T) on the FP64 route, mass_term on T42's) and the total head + tail, and it
//                  is accepted only with a margin that covers both routes' rounding (certificate below). Then
//                  sampling_sorted(_fp32) is called on the 128 entries with top_k = b and top_p = 1, which draws the
//                  same Gumbel-max over the same b tokens.
//        kFallback anything else (top_k > 128 below the count with top_p < 1, top_k > 128 without top_p, more than
//                  kSurvivorCap survivors, a min_p floor whose two roundings disagree on some token, a boundary inside
//                  the margin): the row stays on the sort.
//      A certified row's config is copied with temperature 0 into the configs the sort and sampling_wide_kernel read,
//      so both skip it; a fallback row's copy is verbatim.
//   4. commit (after sampling_wide_kernel): a certified row's token is written and counted in token_counts where
//      sampling_wide_kernel would have done it, so the counts every later kernel of the call reads are unchanged.
//
// The certificate. Upstream's boundary is the first index i whose cumulative mass C(i) reaches top_p * total, with
// C and total summed in its own order (segments of support / 256 terms, a double scan, a sequential or block rescan).
// Here c(i) and t are sums of the same head terms in index order plus the tail:
//   - |C(i) - c(i)| <= kOrderRel * t, the reassociation of identical terms (FP64: at most 2 n u t, n <= 2^20, u = 2^-53,
//     about 2.3e-10 t; T42: the same plus its float compensated sums, below 1e-11 t; kOrderRel = 1e-9),
//   - |total - t| <= kOrderRel * t + (FP64 route ? kTailRel * tail : 0): on T42's route the tail terms are T42's own
//     terms; on the FP64 route they are FP32 terms within T42's total bound kTotalRelBound (6e-7) of the FP64 ones.
// b is accepted when c(b - 1) + E_c < top_p (t - E_t) (1 - 2^-50) and c(b) - E_c >= top_p (t + E_t) (1 + 2^-50); then
// every computed prefix before b is below upstream's target and the one at b reaches it, so upstream's owner thread,
// its rescan and its support are b. The margin rejects a boundary only when the exact cumulative mass lies within about
// 2 (E_c + top_p E_t) of the target; such rows take the sort, so the token is the same as today in every case.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__)
#define SUROGATE_FORK_BOUNDED_HD __host__ __device__ __forceinline__
#else
#define SUROGATE_FORK_BOUNDED_HD inline
#endif

namespace surogate_fork::bounded {

inline constexpr int kTop = 128;            // entries of the sorted prefix the bounded route reproduces
inline constexpr int kGroupItems = 256;     // tokens per group maximum (one warp, 8 tokens a lane)
inline constexpr int kTileItems = 2048;     // tokens per work unit of the maxima and collect passes
inline constexpr int kGroupsPerTile = kTileItems / kGroupItems;
inline constexpr int kSurvivorCap = 2048;   // survivors a row keeps; more takes the sort
inline constexpr int kMaxGroups = 2048;     // group maxima one CTA sorts: V <= 524,288
inline constexpr int kBlock = 256;
inline constexpr int kMinDomain = kTop * kGroupItems;          // 32,768: fewer groups cannot bound the top 128
inline constexpr int kMaxDomain = kMaxGroups * kGroupItems;    // 524,288
inline constexpr double kOrderRel = 1e-9;
inline constexpr double kTailRel = 6e-7 * 1.01;  // surogate_fork::sampler::kTotalRelBound with margin
inline constexpr double kTargetRel = 8.881784197001252e-16;   // 2^-50: the double product top_p * total

static_assert(kTileItems % kGroupItems == 0 && kGroupItems == 32 * 8);

/// SUROGATE_SERVE_SAMPLER_BOUNDED=1 turns the bounded route on; unset, 0 or any other value keeps upstream's sort for
/// every wide row. Read once per process.
inline bool enabled() {
    static const bool value = [] {
        const char* text = std::getenv("SUROGATE_SERVE_SAMPLER_BOUNDED");
        return text != nullptr && std::strcmp(text, "1") == 0;
    }();
    return value;
}

/// Whether a call over `domain` tokens can take the bounded route at all.
SUROGATE_FORK_BOUNDED_HD bool domain_supported(int domain) {
    return domain >= kMinDomain && domain <= kMaxDomain;
}

SUROGATE_FORK_BOUNDED_HD int tiles_of(int domain) {
    return (domain + kTileItems - 1) / kTileItems;
}

SUROGATE_FORK_BOUNDED_HD int groups_of(int domain) {
    return tiles_of(domain) * kGroupsPerTile;
}

/// Per-row state; written whole by the threshold pass of each call (no memset).
struct RowState {
    unsigned long long max_key;    // key of the row maximum (0: no finite token)
    unsigned long long threshold;  // L: survivors have key >= L and key != 0
    float floor_lo;                // the min_p floor under both roundings of M + T log(min_p)
    float floor_hi;
    int survivors;                 // survivors appended (may exceed kSurvivorCap)
    int token;                     // a certified row's draw
    int certified;                 // 1: the commit writes `token`; 0: the sort serves the row
    int pad[7];
};
static_assert(sizeof(RowState) == 64);

/// Per-tile partial of the collect pass.
struct TilePartial {
    int count;      // finite tokens at or above floor_hi
    int ambiguous;  // finite tokens in [floor_lo, floor_hi)
    double tail;    // mass of the non-survivors among `count`
};
static_assert(sizeof(TilePartial) == 16);

/// Byte offsets of the fork's region, which follows upstream's sampling workspace; `config_bytes` is
/// sizeof(SamplingConfig), passed in so this header needs no serve header.
struct Layout {
    std::size_t rows = 0, maxima = 0, survivors = 0, tiles = 0, configs = 0, bytes = 0;
};

SUROGATE_FORK_BOUNDED_HD std::size_t align256(std::size_t v) {
    return (v + 255) / 256 * 256;
}

SUROGATE_FORK_BOUNDED_HD Layout layout(int domain, int columns, std::size_t config_bytes) {
    Layout out;
    if (!domain_supported(domain) || columns <= 0) {
        return out;
    }
    const std::size_t cols = static_cast<std::size_t>(columns);
    std::size_t cursor = 0;
    out.rows = cursor;
    cursor = align256(cursor + cols * sizeof(RowState));
    out.maxima = cursor;
    cursor = align256(cursor + cols * static_cast<std::size_t>(groups_of(domain)) * 8);
    out.survivors = cursor;
    cursor = align256(cursor + cols * static_cast<std::size_t>(kSurvivorCap) * 8);
    out.tiles = cursor;
    cursor = align256(cursor + cols * static_cast<std::size_t>(tiles_of(domain)) * sizeof(TilePartial));
    out.configs = cursor;
    cursor = align256(cursor + cols * config_bytes);
    out.bytes = cursor;
    return out;
}

/// Bytes the fork adds to the sampling workspace (0 with the switch off or an unsupported domain).
inline std::size_t workspace_bytes(int domain, int columns, std::size_t config_bytes) {
    return enabled() ? layout(domain, columns, config_bytes).bytes : 0;
}

enum Route : int {
    kFallback = 0,
    kPrefix = 1,
    kNucleus = 2,
};

/// Route of a filtered-wide row, from its config and the collect pass's counts (the nucleus certificate is separate).
SUROGATE_FORK_BOUNDED_HD Route route_of(int top_k, float top_p, int survivors, int count, int ambiguous,
                                        bool floors_differ) {
    if (survivors > kSurvivorCap) {
        return kFallback;
    }
    if (top_k > 0 && top_k <= kTop) {
        return kPrefix;  // sampling_sorted reads at most top_k entries and applies the floor itself
    }
    if (floors_differ && ambiguous > 0) {
        return kFallback;  // the count of tokens at or above the floor depends on the rounding of the floor
    }
    if (count <= kTop) {
        return kPrefix;
    }
    if (!(top_p < 1.0f)) {
        return kFallback;  // a support of more than 128 tokens without a nucleus
    }
    if (top_k > 0 && top_k < count) {
        return kFallback;  // the total would be over the top_k largest terms, which are not all known
    }
    return kNucleus;
}

/// The certificate's margins for a row of total mass t (head + tail) with `tail` outside the first 128 entries:
/// a computed prefix c(i) certifies upstream's boundary at i when c(i) - e_c >= high and every earlier prefix has
/// c(j) + e_c < low (see the header comment). `fp64_route`: upstream's FP64 sampling_sorted (not T42's) is the
/// reference, so the FP32 tail adds its bound.
struct Margins {
    double e_c;
    double low;
    double high;
};

SUROGATE_FORK_BOUNDED_HD Margins margins(double t, double tail, float top_p, bool fp64_route) {
    const double e_c = kOrderRel * t;
    const double e_t = e_c + (fp64_route ? kTailRel * tail : 0.0);
    const double p = static_cast<double>(top_p);
    return {e_c, p * (t - e_t) * (1.0 - kTargetRel), p * (t + e_t) * (1.0 + kTargetRel)};
}

}  // namespace surogate_fork::bounded
