// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// The KV history of a short prompt chunk split across CTAs of the tensor-core prompt attention kernel (ledger T142).
//
// gqa_attention_prefill_bf16_kernel (csrc/src/serve/ops/kernel/gqa_attention_prefill_bf16.cuh) runs one CTA per
// (64-row query tile, query head) and walks every key of the history in it. A short chunk over a long cached history
// (a warm prompt: 512 new tokens behind 32K of shared prefix) has few CTAs, each walking the whole history: Qwen3-8B
// (32 query heads, head dim 128) gives 8 x 32 = 256 CTAs on the 340 slots of a 170-SM card at two CTAs a SM, and
// Qwen3.5-9B (16 heads, 256 wide, also two CTAs a SM with the e4m3 Q K^T path) 128. With the switch the grid gains a
// z extent of `splits`: CTA z walks piece z of the key blocks and stores its unnormalised output rows, row maximum and
// row sum (FP32) in a workspace; a combine kernel merges the pieces with the usual log-sum-exp rescale
// (prompt_kv_split.cuh). Not bit-identical: the FP32 sums are formed in pieces, and the e4m3 P V path rounds P
// against each piece's own running maximum.
//
// Pieces (piece_of): the history blocks [n_block_min, base / Bc), all of whose keys every query of the chunk sees,
// are cut into `splits` contiguous runs of equal size (to one block); the last run also takes the chunk's own causal
// blocks up to the tile's last key. So every piece starts with keys every row of the tile sees: a row's maximum is
// finite after its first block, as in the unsplit kernel.
//
// Whether a launch splits is decided twice:
//   * on the host, per launch, from the shape alone (choose_splits): the waves of the unsplit grid against those of
//     the split one (tiles x splits CTAs on sms x CTAs-a-SM slots), at most kMaxSplits pieces, the workspace within
//     kWorkspaceBytes. Under a CUDA graph the host does not know the history, so this part is fixed per graph bucket.
//   * on the device, per replay, from the history (live): base_pos >= max(kMinHistoryKeys, kHistoryPerWidth * width)
//     and at least one block a piece. When it does not hold, piece 0's CTAs run the unsplit kernel's whole range and
//     write the output themselves (upstream's bits), the other pieces return at once and the combine returns at once.
//     Piece 0, not the last: the hardware hands out a grid's CTAs roughly in blockIdx order (x, then y, then z), so the
//     working CTAs take the slots first and the idle ones fill what is left. That is not free: the host rule splits
//     every chunk up to about 1.7K tokens (8B: 5 pieces at 128..512 wide, 3 at 768..1024, 2 to 1664; 9B up to 1920),
//     whatever its history, so a cold or short-history chunk pays (pieces - 1) x tiles CTAs that read positions[0]
//     and return, and a combine of width x heads CTAs that do the same, per attention layer (cost unmeasured).
//   The zero rows past the chunk's valid tokens (a graph bucket's pad) are written by piece 0 alone (zeroes_pad_rows),
//   live or not: a pad tile's other pieces return at once, before reading positions[0].
//
// What is not split: QSA selections (Sparse), sliding windows, 512-wide heads (their z extent is the output split),
// the int8 cache, the bf16 Q K^T path over an e4m3 cache and the bf16 cache (their kernels are not instantiated with
// the split: the serve default over e4m3 is the e4m3 Q K^T path, SUROGATE_SERVE_PROMPT_ATTENTION_FP8_QK).
//
// Switch SUROGATE_FORK_SERVE_GQA_PROMPT_KV_SPLIT: unset, empty or 0 off (upstream's kernel and launch, unchanged);
// 1 the wave rule above; 2..8 that many pieces whenever the workspace holds them (for A/B runs on the card); anything
// else throws std::invalid_argument naming the variable. mode() parses it; the serve engine calls it in its
// constructor (csrc/src/serve/runtime/engine/engine.cpp, before any weights load), so a bad value stops the engine
// whatever its cache dtype or prompt route; outside an engine (op tests) the first dense e4m3 Q K^T prompt launch
// parses it.
//
// Log lines (stderr, each once per process): kLogFormat when the switch parses on; kLaunchedFormat at the first split
// grid enqueued eagerly and again at the first one captured into a graph (the card's b_expect reads it: a switch that
// is on but whose host rule never picks a split proves nothing). It shows only that the host enqueued a split grid,
// not that the device split it: the device decides per launch or replay from the history (live), and the serve
// engine enqueues split grids at start-up (its warm-up and the precapture of the prompt graphs, history 0). That the
// device split a long history is shown by the GPU test (its outputs differ from upstream's there);
// kDeclineFormat once per reason (Decline) when an eligible launch falls back to upstream's for a reason other than
// the shape (no workspace, the attribute call, the residency check).

#pragma once

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(__CUDACC__)
#define SUROGATE_FORK_KV_SPLIT_HD __host__ __device__ __forceinline__
#else
#define SUROGATE_FORK_KV_SPLIT_HD inline
#endif

namespace surogate_fork::prompt_kv_split {

inline constexpr const char* kSwitch = "SUROGATE_FORK_SERVE_GQA_PROMPT_KV_SPLIT";
inline constexpr const char* kLogFormat =
    "gqa prompt KV split (ledger T142): on (%s), at most %d pieces, workspace %zu MiB a stream\n";

inline constexpr int kMaxSplits = 8;
inline constexpr int kMinHistoryKeys = 4096;
inline constexpr int kHistoryPerWidth = 4;
/// Accept a split only when its modelled time is at most this fraction of the unsplit grid's (in tenths).
inline constexpr int kMaxCostTenths = 9;
inline constexpr std::size_t kWorkspaceBytes = std::size_t{64} << 20;
inline constexpr int kMaxStreams = 8;

inline constexpr const char* kLaunchedFormat =
    "gqa prompt KV split (ledger T142): first split grid %s (%d pieces, %lld tiles on %lld slots; the device splits "
    "only a history of at least max(4096, 4 x width) keys)\n";
inline constexpr const char* kDeclineFormat =
    "gqa prompt KV split (ledger T142): an eligible launch runs unsplit: %s (printed once)\n";

/// Why an eligible launch fell back to upstream's, other than the wave rule keeping one piece.
enum Decline : int {
    kDeclineCapture = 0,  // captured on a stream that has had no eager eligible launch (no workspace yet)
    kDeclineStreams,      // kMaxStreams streams already hold a workspace
    kDeclineAlloc,        // the workspace allocation failed (the stream stays without one)
    kDeclineAttribute,    // setting the split kernel's shared-memory attributes failed
    kDeclineResidency,    // the split instance's CTAs a SM differ from the unsplit one's, or cannot be queried
    kDeclineCount
};

inline const char* decline_reason(int why) {
    switch (why) {
        case kDeclineCapture: return "captured on a stream with no workspace (no eager eligible launch on it before)";
        case kDeclineStreams: return "every one of the streams a process may give a workspace already has one";
        case kDeclineAlloc: return "the 64 MiB workspace allocation failed";
        case kDeclineAttribute: return "setting the split kernel's shared-memory attributes failed";
        case kDeclineResidency: return "the split kernel's CTAs a SM differ from the unsplit kernel's";
        default: return "unknown";
    }
}

/// Census of declines by reason (every occurrence), read by the GPU test for its diagnosis.
inline std::atomic<std::uint64_t> declines[kDeclineCount] = {};

/// Counts a decline and prints kDeclineFormat the first time `why` occurs in the process.
inline void note_decline(int why) {
    static std::atomic<bool> printed[kDeclineCount] = {};
    if (why < 0 || why >= kDeclineCount) {
        return;
    }
    declines[why].fetch_add(1, std::memory_order_relaxed);
    if (!printed[why].exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, kDeclineFormat, decline_reason(why));
    }
}

/// Prints kLaunchedFormat at the first split grid enqueued eagerly and at the first captured into a graph in the
/// process (once each): the host picked a split, the device may still run it unsplit (live).
inline void note_launched(bool captured, int splits, long long tiles, long long slots) {
    static std::atomic<bool> printed[2] = {};
    if (!printed[captured ? 1 : 0].exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, kLaunchedFormat, captured ? "captured into a graph" : "enqueued eagerly", splits, tiles,
                     slots);
    }
}

/// The switch as parsed: kOff, kAuto, a fixed piece count 2..kMaxSplits, or kInvalid.
inline constexpr int kOff = 0;
inline constexpr int kAuto = 1;
inline constexpr int kInvalid = -1;

inline int parse(const char* text) {
    if (text == nullptr || *text == '\0' || std::strcmp(text, "0") == 0) {
        return kOff;
    }
    if (std::strcmp(text, "1") == 0) {
        return kAuto;
    }
    if (text[0] >= '2' && text[0] <= '0' + kMaxSplits && text[1] == '\0') {
        return text[0] - '0';
    }
    return kInvalid;
}

/// The switch, parsed once per process: kOff, kAuto or a fixed count. Throws std::invalid_argument naming the variable
/// for any other value; prints kLogFormat to stderr once when it is on. set_mode_for_tests() overrides it.
inline std::atomic<int>& mode_override() {
    static std::atomic<int> value{kInvalid - 1};  // none
    return value;
}

inline int mode() {
    const int forced = mode_override().load(std::memory_order_relaxed);
    if (forced != kInvalid - 1) {
        return forced;
    }
    static const int parsed = [] {
        const char* raw = std::getenv(kSwitch);
        const int value = parse(raw);
        if (value == kInvalid) {
            throw std::invalid_argument(std::string(kSwitch) + "=" + raw +
                                        ": expected unset, empty, 0, 1 (the wave rule) or a piece count 2..8");
        }
        if (value != kOff) {
            const std::string what = value == kAuto ? std::string("wave rule") : std::to_string(value) + " pieces";
            std::fprintf(stderr, kLogFormat, what.c_str(), value == kAuto ? kMaxSplits : value, kWorkspaceBytes >> 20);
        }
        return value;
    }();
    return parsed;
}

/// Test hook (the GPU test runs upstream's launch and the split in one process): kOff, kAuto or 2..kMaxSplits for
/// later launches; kInvalid - 1 goes back to the environment.
inline void set_mode_for_tests(int value) {
    mode_override().store(value, std::memory_order_relaxed);
}

/// Census: split grids launched (eager or captured), each with its combine. The GPU test reads it to tell a launch
/// that split from one that declined.
inline std::atomic<std::uint64_t> split_launches{0};

/// Workspace bytes of `splits` pieces: FP32 output rows plus (maximum, sum) per (piece, token, head).
constexpr std::size_t workspace_bytes(int splits, int width, int q_heads, int head_dim) {
    return static_cast<std::size_t>(splits) * static_cast<std::size_t>(width) * static_cast<std::size_t>(q_heads) *
           (static_cast<std::size_t>(head_dim) + 2) * sizeof(float);
}

constexpr long long ceil_div(long long a, long long b) {
    return (a + b - 1) / b;
}

/// The wave model's cost of `splits` pieces in units of one unsplit CTA's walk (times splits, to stay integral):
/// ceil(tiles * splits / slots) waves, each of 1 / splits of a walk. Compared as waves(s) * other / (s * other).
constexpr long long waves(long long tiles, long long splits, long long slots) {
    return ceil_div(tiles * splits, slots);
}

/// The piece count of a launch of `tiles` CTAs (query tiles x query heads) on `slots` resident CTAs: 1 (no split) or
/// 2..kMaxSplits. `requested` is the parsed switch. Auto: the count of least modelled time, the smaller on a tie,
/// taken when it is at most kMaxCostTenths / 10 of the unsplit grid's time; fixed: that count. Either way only
/// counts whose workspace fits kWorkspaceBytes.
constexpr int choose_splits(int requested, long long tiles, long long slots, int width, int q_heads, int head_dim) {
    if (requested == kOff || requested == kInvalid || tiles <= 0 || slots <= 0 || width <= 0) {
        return 1;
    }
    if (requested >= 2) {
        return workspace_bytes(requested, width, q_heads, head_dim) <= kWorkspaceBytes ? requested : 1;
    }
    // best = argmin waves(s) / s, compared by cross-multiplication
    int best = 1;
    long long best_waves = waves(tiles, 1, slots);
    for (int s = 2; s <= kMaxSplits; ++s) {
        if (workspace_bytes(s, width, q_heads, head_dim) > kWorkspaceBytes) {
            break;
        }
        const long long w = waves(tiles, s, slots);
        if (w * best < best_waves * s) {
            best = s;
            best_waves = w;
        }
    }
    if (best == 1) {
        return 1;
    }
    // waves(best) / best <= 0.9 * waves(1)
    return best_waves * 10 <= static_cast<long long>(kMaxCostTenths) * waves(tiles, 1, slots) * best ? best : 1;
}

/// What a launch passes the split kernel: its workspace and piece count.
struct Args {
    float* acc = nullptr;  // [splits][width][q_heads][head_dim] unnormalised output rows
    float* ml = nullptr;   // [splits][width][q_heads][2] row maximum (scaled score units) and row sum
    int splits = 1;
};

/// Whether this replay's history splits (the same on every CTA and in the combine).
SUROGATE_FORK_KV_SPLIT_HD bool live(int base_pos, int width, int splits, int block_keys) {
    const int floor_keys = kHistoryPerWidth * width > kMinHistoryKeys ? kHistoryPerWidth * width : kMinHistoryKeys;
    return splits > 1 && base_pos >= floor_keys && base_pos / block_keys >= splits;
}

/// A CTA's key blocks [lo, hi). `partial`: store the piece for the combine; `idle`: return without work (a piece other
/// than piece 0 while the history does not split); neither: the unsplit kernel's whole range and output.
struct Piece {
    int lo;
    int hi;
    bool partial;
    bool idle;
};

template <bool Split>
SUROGATE_FORK_KV_SPLIT_HD Piece piece_of(const Args& args, int split, int base_pos, int width, int block_keys,
                                         int n_block_min, int n_block_max) {
    if constexpr (!Split) {
        return {n_block_min, n_block_max, false, false};
    } else {
        if (!live(base_pos, width, args.splits, block_keys)) {
            // piece 0 works: its CTAs come first in the hardware's dispatch order (ledger T142 review)
            return {n_block_min, n_block_max, false, split != 0};
        }
        const int history = base_pos / block_keys - n_block_min;
        const int lo = n_block_min + static_cast<int>(static_cast<long long>(history) * split / args.splits);
        const int hi = split == args.splits - 1
                           ? n_block_max
                           : n_block_min + static_cast<int>(static_cast<long long>(history) * (split + 1) / args.splits);
        return {lo, hi, true, false};
    }
}

/// Whether a CTA writes the zero rows of the output past the chunk's valid tokens (the pad of a graph bucket): every
/// CTA without the split (z is then the output split, each z its own columns), only piece 0 with it (every piece's
/// columns start at 0, so the other pieces would write the same rows again: a 300-token chunk in the 384 bucket on 7
/// pieces zeroed its pad tile 7 times). Piece 0 reaches the zeroing whether or not the history splits.
template <bool Split>
SUROGATE_FORK_KV_SPLIT_HD constexpr bool zeroes_pad_rows(int split) {
    if constexpr (!Split) {
        return true;
    } else {
        return split == 0;
    }
}

/// Index of (piece, token, head, column) in Args::acc, the output's [token][head][column] layout a piece further.
SUROGATE_FORK_KV_SPLIT_HD std::int64_t acc_index(int split, int token, int q_head, int d, int width, int q_heads,
                                                  int head_dim) {
    return ((static_cast<std::int64_t>(split) * width + token) * q_heads + q_head) * head_dim + d;
}

SUROGATE_FORK_KV_SPLIT_HD std::int64_t ml_index(int split, int token, int q_head, int width, int q_heads) {
    return ((static_cast<std::int64_t>(split) * width + token) * q_heads + q_head) * 2;
}

/// The combine's weights of one (token, head): `ml` points at piece 0's (maximum, sum), pieces `stride` floats apart.
/// M is the largest maximum among pieces with a positive sum, w[s] = 2^((m_s - M) log2 e) (0 for an empty piece), and
/// the result is sum_s w[s] l_s, the merged row sum (0 when no piece saw a key). The output column is
/// sum_s w[s] acc_s / that sum.
SUROGATE_FORK_KV_SPLIT_HD float merge_weights(const float* ml, std::int64_t stride, int splits, float* w) {
    constexpr float kLog2E = 1.4426950408889634074f;
    float top = 0.0f;
    bool any = false;
    for (int s = 0; s < splits; ++s) {
        if (ml[s * stride + 1] > 0.0f && (!any || ml[s * stride] > top)) {
            top = ml[s * stride];
            any = true;
        }
    }
    float sum = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float m = ml[s * stride];
        const float l = ml[s * stride + 1];
        w[s] = any && l > 0.0f ? exp2f((m - top) * kLog2E) : 0.0f;
        sum += w[s] * l;
    }
    return sum;
}

#if defined(__CUDACC__)
/// The split kernel's epilogue: a lane's two rows of its warp's 16, columns n * 8 + 2 lid (+1), unnormalised, and the
/// rows' (maximum, sum) from the quad's first lane; rows at or past `tokens` store nothing (the combine skips them).
template <int PVNt>
__device__ __forceinline__ void store_partial(const Args& args, int split, int width, int q_heads, int head_dim,
                                              int q_head, int qrow0, int qrow1, int tokens, int lid,
                                              const float (&acc)[PVNt][4], float m0, float m1, float l0, float l1) {
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        const int d0 = n * 8 + 2 * lid;
        if (qrow0 < tokens) {
            *reinterpret_cast<float2*>(&args.acc[acc_index(split, qrow0, q_head, d0, width, q_heads, head_dim)]) =
                make_float2(acc[n][0], acc[n][1]);
        }
        if (qrow1 < tokens) {
            *reinterpret_cast<float2*>(&args.acc[acc_index(split, qrow1, q_head, d0, width, q_heads, head_dim)]) =
                make_float2(acc[n][2], acc[n][3]);
        }
    }
    if (lid == 0) {
        if (qrow0 < tokens) {
            *reinterpret_cast<float2*>(&args.ml[ml_index(split, qrow0, q_head, width, q_heads)]) = make_float2(m0, l0);
        }
        if (qrow1 < tokens) {
            *reinterpret_cast<float2*>(&args.ml[ml_index(split, qrow1, q_head, width, q_heads)]) = make_float2(m1, l1);
        }
    }
}
#endif

}  // namespace surogate_fork::prompt_kv_split
