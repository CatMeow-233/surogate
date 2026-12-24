// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// The one-kernel Gated DeltaNet prefill split over two value-row strips (ledger T144).
//
// Upstream's fused kernel (csrc/src/serve/ops/linear_attention/gated_delta_net/chunked/fused.cuh) walks one value
// head's whole prompt in one CTA of 8 warps; warp w owns value rows [16 w, 16 w + 16) of the head's 128 x 128 state
// and every S-dependent product (S Q^T, S K^T, T X, A delta, the state update) works on those rows only. The
// state-free part of a chunk (K K^T, Q K^T and the triangular solve for T) is shared by the 8 warps: warps 0-3 build
// T, warps 4-7 the decayed causal Q K^T. One CTA a head leaves an RTX 5090 with 32 busy SMs of 170 for a 32-value-head
// model, two warps on each of their four sub-partitions.
//
// The twin (fork/native/serve/gdn_fused_strips.cu) runs two CTAs a value head. CTA 2 h + s owns value rows
// [64 s, 64 s + 64) of head h with 4 warps: warp w keeps its 16 rows (64 s + 16 w ...), so each warp's S-dependent
// work and its register footprint are those of an upstream warp, and the CTA recomputes the shared part: warp w
// builds rows [16 w, 16 w + 16) of T (upstream's warp w) and rows [16 (3 - w), 16 (3 - w) + 16) of Q K^T (upstream's
// warp 4 + (3 - w)), so each warp contracts five 16-row blocks before the solve's first barrier. Value rows never mix
// in any product, and T and Q K^T come from upstream's own device functions in upstream's order, so the outputs and
// the end state are bit-identical to upstream's kernel. The V tile is loaded for the strip's 64 columns only.
//
// Switch: SUROGATE_FORK_SERVE_GDN_FUSED_STRIPS. Unset, empty or "1": upstream's kernel. "2": the twin, wherever the
// fused route runs (SUROGATE_SERVE_GDN_PREFILL=fused, or upstream's auto rule 2 H_v >= SMs) and 2 H_v <= SMs (the
// two strips must fit one wave; otherwise upstream's kernel runs). Any other value throws std::invalid_argument at
// the first chunked prefill. Read once per process; set_strips() overrides it for tests. The staged route ignores it;
// with the switch at 2, the first chunked prefill prints scope_note() once, so a switch that the route makes inert
// is not silent.
//
// This header is CUDA-free on the host side (the policy) and holds the index map the kernel and the host probe
// (fork/patches/tests/native/test_gdn_fused_strips.py) both compile.

#pragma once

#include <atomic>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(__CUDACC__)
#define SUROGATE_FORK_GDN_STRIPS_HD __host__ __device__ __forceinline__
#else
#define SUROGATE_FORK_GDN_STRIPS_HD inline
#endif

namespace surogate_fork::gdn_fused_strips {

inline constexpr const char* kSwitch = "SUROGATE_FORK_SERVE_GDN_FUSED_STRIPS";
inline constexpr int kStateDim = 128;                  // upstream's kStateDim
inline constexpr int kChunk = 64;                      // upstream's BT
inline constexpr int kStrips = 2;                      // CTAs a value head
inline constexpr int kStripRows = kStateDim / kStrips; // value rows a CTA owns
inline constexpr int kWarps = kStripRows / 16;         // 16 value rows a warp, as upstream
inline constexpr int kThreads = kWarps * 32;
static_assert(kWarps == 4, "the four warps are also the triangular solve's four row blocks");

// ---------------------------------------------------------------------------------------------- index map

/// The value head and the strip of CTA `block`: the two strips of a head are adjacent, so they start together and
/// share the head's Q, K and gate reads in L2.
SUROGATE_FORK_GDN_STRIPS_HD int head_of(unsigned block) { return static_cast<int>(block / kStrips); }
SUROGATE_FORK_GDN_STRIPS_HD int strip_of(unsigned block) { return static_cast<int>(block % kStrips); }

/// The first value row of a lane: rows dv0 and dv0 + 8 (upstream: warp * 16 + gid).
SUROGATE_FORK_GDN_STRIPS_HD int value_row0(int strip, int warp, int lane) {
    return strip * kStripRows + warp * 16 + (lane >> 2);
}

/// The V-tile column of a lane's ldmatrix.trans read (upstream: warp * 16 + (((lane >> 3) & 1) << 3)).
SUROGATE_FORK_GDN_STRIPS_HD int v_column(int strip, int warp, int lane) {
    return strip * kStripRows + warp * 16 + (((lane >> 3) & 1) << 3);
}

/// The block of T a warp builds (upstream's warps 0-3 by warp index) and the block of Q K^T (upstream's warps 4-7:
/// warp 4 + j builds block j); the reversed pairing gives every warp five 16-row Gram blocks.
SUROGATE_FORK_GDN_STRIPS_HD int inverse_block(int warp) { return warp; }
SUROGATE_FORK_GDN_STRIPS_HD int qk_block(int warp) { return kWarps - 1 - warp; }

/// The 16-byte chunk `c` (0 <= c < 64 * 8) of the strip's half of a V tile: its token row and its first column.
struct Chunk {
    int row;
    int col;
};
SUROGATE_FORK_GDN_STRIPS_HD Chunk v_chunk(int strip, int c) {
    return {c >> 3, strip * kStripRows + ((c & 7) << 3)};
}
inline constexpr int kVChunks = kChunk * (kStripRows / 8);

// ---------------------------------------------------------------------------------------------- policy

/// The switch as parsed: 1 (upstream's kernel) or 2 (the twin). Any other value throws.
inline int parse_strips(const char* value) {
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "1") == 0) return 1;
    if (std::strcmp(value, "2") == 0) return 2;
    throw std::invalid_argument(std::string(kSwitch) + "='" + value +
                                "' is not supported: unset or 1 (upstream's fused kernel) or 2 (two value-row "
                                "strips a value head, ledger T144)");
}

/// Whether the twin runs a fused prefill of `value_heads` heads on `sms` SMs: the switch is 2 and the 2 H_v CTAs
/// fit one wave (one CTA a SM: 88,576 B of shared memory and 255 registers a thread).
inline bool runs_strips(int strips, int value_heads, int sms) {
    return strips == kStrips && value_heads > 0 && kStrips * value_heads <= sms;
}

/// The scope line, printed once per process by check_switch() when the switch is 2: on the staged route (an RTX
/// 5090's default for 2 H_v < SMs) it is the only sign that the switch was read and does nothing there.
inline std::string scope_note(int strips) {
    if (strips != kStrips) return {};
    return std::string("gdn fused strips (ledger T144): ") + kSwitch +
           "=2 acts only on the fused GDN prefill route (SUROGATE_SERVE_GDN_PREFILL=fused, or upstream's auto rule "
           "2 H_v >= SMs); the staged route ignores it";
}

/// The log line for a decision (printed once per process when the switch is on).
inline std::string describe(int strips, int value_heads, int sms) {
    if (strips != kStrips) return {};
    if (runs_strips(strips, value_heads, sms)) {
        return "gdn fused strips (ledger T144): on, 2 CTAs of 4 warps a value head (" + std::to_string(value_heads) +
               " value heads, " + std::to_string(kStrips * value_heads) + " CTAs on " + std::to_string(sms) + " SMs)";
    }
    return "gdn fused strips (ledger T144): on, but " + std::to_string(kStrips * value_heads) + " CTAs exceed " +
           std::to_string(sms) + " SMs; upstream's fused kernel runs";
}

namespace detail {
inline std::atomic<int>& override_value() {
    static std::atomic<int> value{0};  // 0: read the environment
    return value;
}
}  // namespace detail

/// Test hook: 1 or 2 overrides the environment for later launches; 0 goes back to it.
inline void set_strips(int strips) {
    detail::override_value().store(strips == 1 || strips == 2 ? strips : 0, std::memory_order_relaxed);
}

}  // namespace surogate_fork::gdn_fused_strips
