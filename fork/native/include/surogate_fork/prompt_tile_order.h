// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Longest-first dispatch order of the causal prompt attention tiles (ledger T129, roadmap serve R21).
//
// gqa_attention_prefill_bf16_kernel (csrc/src/serve/ops/kernel/gqa_attention_prefill_bf16.cuh), the prompt kernel of
// the BF16 and e4m3 caches, runs one CTA per (64-row query tile, query head, output-column slice) on the grid
// (ceil(tokens / 64), q_heads, out_split) and takes its tile from blockIdx.x and its head from blockIdx.y. The GPU
// starts CTAs in linear block order, x fastest, so every head's tiles start shortest first and the last CTAs to start
// are the longest tiles of the last head: under a causal mask tile q reads (base + 64 (q + 1)) keys, so a prompt from
// position 0 ends with the costliest work in the final wave.
//
// With SUROGATE_SERVE_GQA_PROMPT_ORDER=lpt the same grid is read the other way: the linear block index within a z
// plane, i = x + y * gridDim.x, gives head = i % gridDim.y and tile = gridDim.x - 1 - i / gridDim.y. The longest tiles
// of every head start first and the short ones fill the tail (longest processing time first), and the heads of one
// tile start next to each other, so the query heads of a KV group read the same keys at about the same time. The map
// is a bijection of the grid onto itself and a CTA computes only from its (tile, head, slice), so every output is
// bit-identical to the ascending order; only the start order changes.
//
// Unset, any other value or "asc": upstream's order (tile = blockIdx.x, head = blockIdx.y). Read once per process.
// set_prompt_tile_order() overrides it for tests.
//
// What this does not touch: the kernel's QSA instantiations (Sparse; they pass ascending to tile_of, because with the
// map in them ptxas spilled more in their 256/512-wide variants), the int8-cache prompt kernel
// (gqa_attention_prefill_i8.cuh), the generic CUDA-core kernel, the decode kernels and the FA3 path on Hopper.

#pragma once

#include <atomic>
#include <cstdlib>
#include <cstring>

#if defined(__CUDACC__)
#define SUROGATE_FORK_PROMPT_ORDER_HD __host__ __device__ __forceinline__
#else
#define SUROGATE_FORK_PROMPT_ORDER_HD inline
#endif

namespace surogate_fork::prompt_order {

inline constexpr int kAscending = 0;     // upstream: tile = blockIdx.x, head = blockIdx.y
inline constexpr int kLongestFirst = 1;  // SUROGATE_SERVE_GQA_PROMPT_ORDER=lpt

struct Tile {
    int q_block;
    int q_head;
};

/// The (query tile, query head) a CTA computes. `order` is kAscending or kLongestFirst; any other value is ascending.
SUROGATE_FORK_PROMPT_ORDER_HD Tile tile_of(int order, unsigned bx, unsigned by, unsigned gx, unsigned gy) {
    if (order != kLongestFirst) {
        return {static_cast<int>(bx), static_cast<int>(by)};
    }
    const unsigned linear = bx + by * gx;  // start order within one z plane
    return {static_cast<int>(gx - 1u - linear / gy), static_cast<int>(linear % gy)};
}

/// The switch as parsed: "lpt" is longest-first, anything else (unset, "asc") ascending.
inline int parse_order(const char* value) {
    return value != nullptr && std::strcmp(value, "lpt") == 0 ? kLongestFirst : kAscending;
}

inline std::atomic<int>& order_switch() {
    static std::atomic<int> value{parse_order(std::getenv("SUROGATE_SERVE_GQA_PROMPT_ORDER"))};
    return value;
}

/// The order the prompt launches pass to the kernel.
inline int tile_order() {
    return order_switch().load(std::memory_order_relaxed);
}

/// Test hook: overrides the environment for later launches.
inline void set_prompt_tile_order(int order) {
    order_switch().store(order == kLongestFirst ? kLongestFirst : kAscending, std::memory_order_relaxed);
}

}  // namespace surogate_fork::prompt_order
