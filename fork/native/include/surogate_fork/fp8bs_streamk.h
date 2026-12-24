// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// T141 (5090 limit study, package P11, idea S3i-G2): stream-K for the serve engine's block-scaled FP8 GEMM on SM 12.x
// (csrc/src/serve/ops/linear/fp8_block/fp8_block_sm120_gemm*.cu, CUTLASS's sm_120 blockwise cooperative kernel).
// Pure host code: the switch, the rule and the decomposition model, shared by the device glue
// (fork/native/serve/fp8bs_streamk_wide.cu), the host check (fork/native/tests/host/fp8bs_streamk_check.cpp) and the
// CUTLASS probe (fork/native/bench/fp8bs-streamk/probe.cu).
//
// Upstream's 128-token tile ("Wide": 128 tokens x 128 weight rows x 128 of k, one CTA per SM) runs CUTLASS's
// persistent data-parallel scheduler: ceil(T/128) * n/128 output tiles in ceil(tiles / SMs) waves. On the 170 SMs of
// an RTX 5090 the Qwen3-8B prompt GEMMs leave the last wave nearly empty (chunk 4096: o and down 1024 tiles = 6.02
// waves run as 7; chunk 2048: 512 tiles = 3.01 waves run as 4). With SUROGATE_FORK_SERVE_FP8BS_STREAMK on, a call
// that takes the Wide tile on block-scaled weights runs the same kernel with CUTLASS's StreamKScheduler instead
// (deterministic reduction), where the rule below says CUTLASS will split k: the tiles of the last one or two waves
// share their k-blocks among all SMs, and one unit adds the FP32 partials of the units before it.
//
// Values:
//   unset, empty, 0   upstream (the persistent kernel everywhere);
//   1                 CUTLASS's heuristic decomposition: stream-K only when the last wave is less than half full
//                     (get_num_sk_tiles' "rudimentary heuristic"); other shapes keep upstream's kernel;
//   force             DecompositionMode::StreamK: stream-K on every shape with a partial last wave;
//   anything else     refused (std::invalid_argument naming the variable, at the first sm_120 FP8 GEMM).
//
// Not bit-identical where it splits: a split tile's FP32 sum over k is formed in two or more pieces and added in a
// fixed order, so the BF16 output can differ from upstream's sequential sum (the data-parallel tiles of the same
// launch compute exactly upstream's sums). The difference is FP32 reassociation: at most about 2 * k-blocks * 2^-24
// times the sum of the k-blocks' |scaled partials|, plus BF16 rounding; usually one BF16 ulp, but many ulps where
// the output cancels to far below its partials. Deterministic: the same shape gives the same bits on every run.
// Graph captures: a stream gets its workspace at its first Wide call of at least kMinTokens tokens outside a capture;
// a captured call runs the twin when its stream holds one (the memset of the flags becomes a graph node), else
// upstream's kernel. The serve engine's eager warm-up chunk runs before it captures the prefill graphs, so eager and
// captured calls of one shape run the same kernel there. Never below kMinTokens tokens (a count of GEMM columns, so
// decode and verify rounds that wide take it as well), never for per-row weights, never for the narrow and mid tiles.
// A call the twin declines prints kDeclineFormat once a reason.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace surogate_fork::fp8bs_streamk {

inline constexpr const char* kSwitch = "SUROGATE_FORK_SERVE_FP8BS_STREAMK";

enum class Mode : int {
    Off = 0,
    Heuristic = 1,  // "1"
    Force = 2,      // "force"
    Invalid = 3,
};

/// Unset, empty and "0" are Off; exactly "1" is Heuristic and exactly "force" Force; any other value is Invalid.
inline Mode parse(const char* raw) noexcept {
    if (raw == nullptr || *raw == '\0' || std::strcmp(raw, "0") == 0) {
        return Mode::Off;
    }
    if (std::strcmp(raw, "1") == 0) {
        return Mode::Heuristic;
    }
    return std::strcmp(raw, "force") == 0 ? Mode::Force : Mode::Invalid;
}

inline const char* name(Mode mode) noexcept {
    switch (mode) {
        case Mode::Off: return "off";
        case Mode::Heuristic: return "heuristic";
        case Mode::Force: return "force";
        case Mode::Invalid: break;
    }
    return "invalid";
}

/// Rounds of fewer tokens keep upstream's kernel. The switch is meant for prompt chunks (the engine's default chunk is
/// 2048 tokens, run eagerly or as a replayed prefill graph), but the floor counts the GEMM's columns only: a decode
/// round of at least 512 lanes (--max-num-seqs 512 or more) and a speculative verify round of at least 512 columns
/// (lanes x (k + 1)) take the twin too, with the same non-identical bits.
inline constexpr std::int64_t kMinTokens = 512;

inline constexpr std::int64_t kTileTokens = 128;  // the Wide tile: 128 tokens (M) ...
inline constexpr std::int64_t kTileRows = 128;    // ... x 128 weight rows (N) ...
inline constexpr std::int64_t kTileK = 128;       // ... x 128 of k: one block scale per k-block

/// CUTLASS v4.6.1 PersistentTileSchedulerSm90StreamKParams::min_iters_per_sk_unit_: a stream-K unit gets at least
/// this many k-blocks, and a tile of at most this many k-blocks is never split.
inline constexpr std::int64_t kMinKBlocksPerUnit = 8;

/// The stream-K workspace each (device, stream) keeps: partials and flags. CUTLASS asks 5-21 MB for the Qwen3 8B and
/// 4B prompt GEMMs at 512-8192 tokens on 170 SMs in either mode (the probe prints it); a call that would need more
/// keeps upstream's kernel. At most kMaxStreams streams a device get one; further streams keep upstream's kernel.
inline constexpr std::size_t kWorkspaceBytes = std::size_t{32} << 20;
inline constexpr int kMaxStreams = 8;

constexpr std::int64_t ceil_div(std::int64_t a, std::int64_t b) {
    return (a + b - 1) / b;
}

/// Output tiles of the Wide tile.
constexpr std::int64_t wide_tiles(std::int64_t tokens, std::int64_t n) {
    return tokens <= 0 || n <= 0 ? 0 : ceil_div(tokens, kTileTokens) * ceil_div(n, kTileRows);
}

/// The decomposition CUTLASS v4.6.1 computes (get_num_sk_tiles, get_num_sk_units in
/// cutlass/gemm/kernel/tile_scheduler_params.h; 1x1 clusters, one CTA per SM): with a partial last wave, the tiles
/// of the last two waves (all tiles below two full waves) are stream-K tiles and the rest data-parallel, unless the
/// heuristic sees a last wave at least half full; the stream-K k-blocks are shared by min(SMs, k-blocks / 8) units.
struct Split {
    std::int64_t tiles = 0;
    std::int64_t dp_tiles = 0;
    std::int64_t sk_tiles = 0;
    std::int64_t sk_units = 0;
    std::int64_t kblocks_per_unit = 0;  ///< the largest share, ceil(sk_tiles * k-blocks / sk_units)
};

constexpr Split split(Mode mode, std::int64_t tiles, std::int64_t kblocks, std::int64_t sm_count) {
    Split s;
    s.tiles = tiles;
    s.dp_tiles = tiles;
    if ((mode != Mode::Heuristic && mode != Mode::Force) || tiles <= 0 || kblocks <= 0 || sm_count <= 0) {
        return s;
    }
    const std::int64_t full_waves = tiles / sm_count;
    const std::int64_t waves = ceil_div(tiles, sm_count);
    if (full_waves == waves || kblocks <= kMinKBlocksPerUnit) {
        return s;
    }
    if (mode == Mode::Heuristic && 2 * (tiles - full_waves * sm_count) >= sm_count) {
        return s;
    }
    const std::int64_t dp_waves = full_waves > 1 ? full_waves - 1 : 0;
    const std::int64_t sk_tiles = tiles - dp_waves * sm_count;
    const std::int64_t by_work = sk_tiles * kblocks / kMinKBlocksPerUnit;
    const std::int64_t units = by_work < sm_count ? by_work : sm_count;
    if (units == 0) {
        return s;
    }
    s.dp_tiles = dp_waves * sm_count;
    s.sk_tiles = sk_tiles;
    s.sk_units = units;
    s.kblocks_per_unit = ceil_div(sk_tiles * kblocks, units);
    return s;
}

/// Whether a Wide call of `tokens` x `n` x `k` runs the stream-K twin in `mode`: at least kMinTokens tokens, and
/// CUTLASS splits it (a data-parallel decomposition would run upstream's tiles with an idle workspace, so upstream's
/// kernel keeps those).
constexpr bool takes_shape(Mode mode, std::int64_t tokens, std::int64_t n, std::int64_t k, std::int64_t sm_count) {
    if (tokens < kMinTokens || k <= 0 || k % kTileK != 0 || n <= 0 || n % kTileRows != 0) {
        return false;
    }
    return split(mode, wide_tiles(tokens, n), k / kTileK, sm_count).sk_units > 0;
}

/// The per-stream workspace rule: a stream that holds a workspace uses it, captured or not (the address is baked
/// into the graph; the workspace lives as long as the engine and CUTLASS's memset of the flags is a graph node); a
/// stream without one gets one only outside a capture (no allocation under a capture) and below kMaxStreams.
enum class WorkspaceStep : int { Use, Allocate, Decline };

constexpr WorkspaceStep workspace_step(bool held, bool capturing, int streams_held) {
    if (held) {
        return WorkspaceStep::Use;
    }
    return capturing || streams_held >= kMaxStreams ? WorkspaceStep::Decline : WorkspaceStep::Allocate;
}

/// Whether a Wide call on block-scaled weights asks its stream's workspace: the switch on and at least kMinTokens
/// tokens, whatever the shape, so a stream's first such eager call allocates it. The call then runs the twin when
/// the stream holds a workspace and takes_shape() holds.
constexpr bool asks_workspace(Mode mode, std::int64_t tokens) {
    return (mode == Mode::Heuristic || mode == Mode::Force) && tokens >= kMinTokens;
}

/// ESTIMATE, not a measurement: a kernel's time in k-blocks of one CTA, data-parallel (waves x k-blocks) and stream-K
/// (its data-parallel waves, then the largest unit, plus `fixup_kblocks` when a unit ends inside a tile: a 128x128
/// FP32 partial is 64 KiB written by one unit and read by the next). The fork docs quote 1-3 k-blocks of fixup.
struct Estimate {
    double dp = 0.0;
    double sk = 0.0;
};

constexpr Estimate estimate(Mode mode, std::int64_t tokens, std::int64_t n, std::int64_t k, std::int64_t sm_count,
                            double fixup_kblocks) {
    Estimate e;
    const std::int64_t tiles = wide_tiles(tokens, n);
    if (tiles <= 0 || k <= 0 || sm_count <= 0) {
        return e;
    }
    const std::int64_t kblocks = ceil_div(k, kTileK);
    e.dp = static_cast<double>(ceil_div(tiles, sm_count) * kblocks);
    const Split s = split(mode, tiles, kblocks, sm_count);
    if (s.sk_units == 0) {
        e.sk = e.dp;
        return e;
    }
    const bool partial = s.sk_tiles % s.sk_units != 0;  // a unit that covers whole tiles needs no fixup
    e.sk = static_cast<double>(s.dp_tiles / sm_count * kblocks + s.kblocks_per_unit) + (partial ? fixup_kblocks : 0.0);
    return e;
}

/// The one line printed once per process when the switch is on.
inline constexpr const char* kLogFormat =
    "fp8 block stream-K (ledger T141): on (%s), the 128x128 sm_120 tile of block-scaled weights where CUTLASS splits "
    "k, deterministic reduction, %zu MiB workspace a stream (graph captures too, once the stream holds it)\n";

/// Why a call the switch sends to the twin keeps upstream's kernel. The on line above says only that the switch was
/// read; these say that the twin did not run for some calls it would have split (Allocation: no later call of that
/// stream runs it), so a run whose twin never ran shows it in its log (the card's T141 rows reject the line).
/// Capture and Streams are reported only for a shape CUTLASS would split (one it keeps data-parallel runs upstream's
/// kernel with or without a workspace); Allocation is reported with the shape of the call that tried to allocate,
/// split or not, since no later call of that stream runs the twin. Each reason is printed once per process, with the
/// shape of the first call that met it.
enum class Decline : int {
    Capture = 0,     // a captured split call on a stream that holds no workspace (no allocation under a capture)
    Streams = 1,     // a split call on a stream without one, kMaxStreams streams of the device already hold one
    Allocation = 2,  // the stream's kWorkspaceBytes allocation failed (the stream keeps upstream's kernel for good)
    Twin = 3,        // CUTLASS declined a split shape: can_implement, a workspace over kWorkspaceBytes, initialize, run
};
inline constexpr int kDeclineKinds = 4;

inline const char* reason(Decline why) noexcept {
    switch (why) {
        case Decline::Capture: return "captured on a stream without a workspace";
        case Decline::Streams: return "the device already holds kMaxStreams workspaces";
        case Decline::Allocation: return "the workspace allocation failed";
        case Decline::Twin: return "CUTLASS declined the twin";
    }
    return "unknown";
}

/// Whether `why` is still to be printed, given the reasons printed so far (one bit each); the device glue keeps the
/// mask in an atomic and prints when this holds for the value its fetch_or returned.
constexpr bool first_decline(unsigned printed, Decline why) {
    return (printed & (1u << static_cast<int>(why))) == 0;
}

/// The decline line: reason(why), then the shape (tokens x n x k) of the first call that met it.
inline constexpr const char* kDeclineFormat =
    "fp8 block stream-K (ledger T141): declined, %s, first at %d x %d x %d (tokens x n x k); such calls run "
    "upstream's kernel (printed once a reason)\n";

}  // namespace surogate_fork::fp8bs_streamk
