// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Split-row full-vocabulary sampler (ledger T128, roadmap serve R22 phase 1): the switch, the chunk rule and the
// workspace layout, shared by the kernels (surogate_fork/sampler_split_row.cuh) and the host checks.
//
// Upstream's sampling_full_vocab_kernel (csrc/src/serve/ops/kernel/sampling.cuh) draws every untruncated row
// (temperature > 0, top_k unset, top_p >= 1; sampling_untruncated) by Gumbel-max over the whole vocabulary with ONE CTA
// of 256 threads per row: a 2-byte load and about a hundred instructions (two splitmix64 rounds, log1pf, __logf) per
// token, so a 151,936-token row is 594 dependent iterations per thread, and a round of B rows runs B CTAs on 170 SMs
// (GRPO rollouts: T = 1, top_k = -1). A row with min_p > 0 first takes a second whole pass for its maximum.
//
// With SUROGATE_SERVE_SAMPLER_SPLIT_ROW=1 sample_batch_launch launches the fork's kernels in its place:
//   split_row_max_kernel   only rows with min_p > 0: the maximum of (adjusted logit * (1 / T)) of each chunk.
//   split_row_draw_kernel  every untruncated row, a resident grid over its (row, chunk) units: the chunk's best
//                          (x + Gumbel_v, v) over the tokens at or above the floor (row maximum + __logf(min_p), from
//                          the chunk maxima), as a 64-bit key; the last CTA of the row takes the maximum key and writes
//                          the token and its token_counts entry, as upstream's thread 0 does.
// Per token the arithmetic is upstream's expressions in upstream's order (sampling_adjusted_logit, the multiplication
// by inv_temp = 1.0f / temperature, the floor test, sampling_gumbel keyed by the token id); the winner is the maximum
// of (z, -v) under sampling_better's order, which a 64-bit key (sampling_sort_key) preserves exactly, so the order in
// which chunks are reduced does not matter and the token is bit-identical. The row maximum is an fmaxf reduction,
// which is order-independent except for the sign of a zero maximum, which the floor (maximum + log(min_p)) does not
// see. The bit identity also relies on nvcc contracting the per-token expressions the same way in both kernels. No host
// test checks that: the sm_120a SASS of both loops was compared by hand once (fork/docs/performance.md, T128), and on
// the card the ctest sinfer_sampler_bounded_test (switches unset) compares this route's tokens and token_counts with
// upstream's sampling_full_vocab_kernel bit for bit, which catches a toolkit that contracts them differently.
//
// Not done (phase 2 and 3 of R22): a group Gumbel draw with a new RNG stream, the log-sum-exp for sampled_logprob
// (it would change logprobs in the low bits), folding the route kernels.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__)
#define SUROGATE_FORK_SPLIT_ROW_HD __host__ __device__ __forceinline__
#else
#define SUROGATE_FORK_SPLIT_ROW_HD inline
#endif

namespace surogate_fork::split_row {

inline constexpr int kBlock = 256;
inline constexpr int kMinChunk = 2048;   // tokens a unit takes, at least
inline constexpr int kMaxChunk = 16384;  // and at most
inline constexpr int kMaxChunksPerRow = 512;
inline constexpr int kMinDomain = 2 * kMinChunk;  // below two chunks upstream's one CTA a row is kept

/// SUROGATE_SERVE_SAMPLER_SPLIT_ROW=1 turns the split-row draw on; unset, 0 or any other value keeps upstream's
/// one-CTA-a-row kernel. Read once per process.
inline bool enabled() {
    static const bool value = [] {
        const char* text = std::getenv("SUROGATE_SERVE_SAMPLER_SPLIT_ROW");
        return text != nullptr && std::strcmp(text, "1") == 0;
    }();
    return value;
}

/// Tokens per unit: the largest power of two in [kMinChunk, kMaxChunk] that still gives at least `target_units`
/// units over the batch (a function of the shape and the device only, so a captured graph keeps it). It changes
/// only how the work is cut, never the token.
SUROGATE_FORK_SPLIT_ROW_HD int chunk_items(int domain, int batch, int target_units) {
    int chunk = kMaxChunk;
    while (chunk > kMinChunk && static_cast<long long>((domain + chunk - 1) / chunk) * batch < target_units) {
        chunk >>= 1;
    }
    while ((domain + chunk - 1) / chunk > kMaxChunksPerRow) {
        chunk <<= 1;
    }
    return chunk;
}

SUROGATE_FORK_SPLIT_ROW_HD int chunks_of(int domain, int chunk) {
    return (domain + chunk - 1) / chunk;
}

struct Layout {
    std::size_t keys = 0, maxima = 0, tickets = 0, bytes = 0;
};

SUROGATE_FORK_SPLIT_ROW_HD std::size_t align256(std::size_t v) {
    return (v + 255) / 256 * 256;
}

/// The region for `columns` rows at the smallest chunk (the most chunks a row can have at this domain).
SUROGATE_FORK_SPLIT_ROW_HD Layout layout(int domain, int columns) {
    Layout out;
    if (domain < kMinDomain || columns <= 0) {
        return out;
    }
    int chunks = chunks_of(domain, kMinChunk);
    if (chunks > kMaxChunksPerRow) {
        chunks = kMaxChunksPerRow;
    }
    const std::size_t slots = static_cast<std::size_t>(columns) * static_cast<std::size_t>(chunks);
    out.keys = 0;
    out.maxima = align256(slots * 8);
    out.tickets = align256(out.maxima + slots * 4);
    out.bytes = align256(out.tickets + static_cast<std::size_t>(columns) * 4);
    return out;
}

/// Bytes the fork adds to the sampling workspace (0 with the switch off).
inline std::size_t workspace_bytes(int domain, int columns) {
    return enabled() ? layout(domain, columns).bytes : 0;
}

}  // namespace surogate_fork::split_row
