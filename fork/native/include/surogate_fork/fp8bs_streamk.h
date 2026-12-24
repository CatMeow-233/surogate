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
// fixed order, so the BF16 output can differ in the last bit from upstream's sequential sum (the data-parallel
// tiles of the same launch compute exactly upstream's sums). Deterministic: the same shape gives the same bits on
// every run. Never under a CUDA graph capture (the workspace is allocated outside captures; a captured call keeps
// upstream's kernel), never below kMinTokens tokens, never for per-row weights, never for the narrow and mid tiles.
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

/// Rounds of fewer tokens keep upstream's kernel: the switch is for prompt chunks (the engine's default chunk is
/// 2048 tokens), not for the decode and mixed rounds that graph captures replay.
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
    "k, deterministic reduction, %zu MiB workspace a stream, never under graph capture\n";

}  // namespace surogate_fork::fp8bs_streamk
