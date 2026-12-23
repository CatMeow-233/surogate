// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// T97: which CUTLASS SM120 kernel the training NVFP4 GEMM (matmul_cutlass_fp4_sm120_alpha, the forward, input
// gradient and weight gradient of every quantized dense matmul) runs for an M >= 512 problem. Pure host code,
// shared by the dispatch (fork/native/src/nvfp4_sm120_streamk.cu) and the host check
// (fork/native/tests/host/nvfp4_fp4_sched_check.cpp).
//
// Upstream runs one kernel for M >= 512: a 256x128x128 tile, one CTA per SM (StageCountAutoCarveout fills the
// shared memory), the cooperative schedule and the `void` tile scheduler, which is the static persistent
// (data-parallel) one: tiles = ceil(M/256) * ceil(N/128), handed out in waves of sm_count. When the last wave is
// partly empty the SMs idle for its length: 512 tiles on 170 SMs take 4 waves, 512 / 680 = 75% of the SM time.
//
// SUROGATE_FORK_FP4_SCHED (read once per process):
//   dp (default, also unset or any unknown value): upstream's kernel for every shape.
//   sk: the stream-K instantiation (same tile, mainloop and epilogue, CUTLASS's StreamKScheduler with its default
//       heuristic decomposition and deterministic reduction) for every M >= 512 shape.
//   auto: stream-K only where the data-parallel grid's last wave is poor and the estimate gives stream-K at least
//       5% with a pessimistic fixup cost (auto_picks_stream_k below), upstream's kernel elsewhere.
//   dp128: upstream's 128x128x128 kernel (the one it runs for M < 512) for every shape; for the owner's tile
//       measurement only, auto never picks it.
// A stream-K launch that cannot run (the caller's workspace is smaller than CUTLASS asks for, or can_implement
// declines) runs upstream's kernel instead.

#pragma once

#include <cstdint>
#include <cstring>

namespace surogate_fork::fp4_sched {

enum class Mode : int {
    Dp = 0,
    Sk = 1,
    Auto = 2,
    Dp128 = 3
};
enum class Kernel : int {
    Dp256 = 0,
    Sk256 = 1,
    Dp128 = 2
};

inline constexpr const char* kSwitch = "SUROGATE_FORK_FP4_SCHED";

/// The switch value: exactly "sk", "auto" or "dp128"; anything else (unset, empty, "dp", a typo) is upstream's.
inline Mode parse_mode(const char* raw) noexcept {
    if (raw == nullptr) {
        return Mode::Dp;
    }
    if (std::strcmp(raw, "sk") == 0) {
        return Mode::Sk;
    }
    if (std::strcmp(raw, "auto") == 0) {
        return Mode::Auto;
    }
    if (std::strcmp(raw, "dp128") == 0) {
        return Mode::Dp128;
    }
    return Mode::Dp;
}

/// Upstream's rule: the small (128x128x128) kernel below this M, the large (256x128x128) one from it.
inline constexpr std::int64_t kLargeMinM = 512;
inline constexpr std::int64_t kLargeTileM = 256;
inline constexpr std::int64_t kTileN = 128;
inline constexpr std::int64_t kTileK = 128;
inline constexpr std::int64_t kSmallTileM = 128;

/// CUTLASS's PersistentTileSchedulerSm90StreamKParams::min_iters_per_sk_unit_ (v4.6.1): a stream-K unit is given
/// at least this many k-blocks, and a tile of at most this many is never split.
inline constexpr std::int64_t kStreamKMinKBlocks = 8;

/// Auto considers stream-K when the data-parallel grid uses at most this share of its SM time (the best case is
/// then 1/0.85 = +17.6% before the fixup cost, see estimate()).
inline constexpr double kAutoMaxEfficiency = 0.85;

struct Grid {
    std::int64_t tiles = 0;
    std::int64_t waves = 0;
    double efficiency = 0.0;  ///< tiles / (waves * sm_count): the share of SM time the grid keeps busy
};

constexpr std::int64_t ceil_div(std::int64_t a, std::int64_t b) {
    return (a + b - 1) / b;
}

/// The static persistent grid of a tile_m x 128 tile at one CTA per SM.
constexpr Grid data_parallel_grid(std::int64_t m, std::int64_t n, std::int64_t tile_m, std::int64_t sm_count) {
    Grid g;
    if (m <= 0 || n <= 0 || sm_count <= 0) {
        return g;
    }
    g.tiles = ceil_div(m, tile_m) * ceil_div(n, kTileN);
    g.waves = ceil_div(g.tiles, sm_count);
    g.efficiency = static_cast<double>(g.tiles) / static_cast<double>(g.waves * sm_count);
    return g;
}

/// The decomposition CUTLASS v4.6.1 computes for the fork kernel (DecompositionMode::StreamK, 1x1 clusters, one
/// CTA per SM): get_num_sk_tiles and get_num_sk_units in cutlass/gemm/kernel/tile_scheduler_params.h. With wave
/// quantization the tiles of the last one or two waves are stream-K tiles (all of them below two full waves), the
/// rest data-parallel; their k-blocks are shared by min(sm_count, k-blocks / 8) units. No stream-K tile when the
/// tiles fill whole waves or a tile has at most 8 k-blocks. The host probe checks this against CUTLASS's own
/// parameters for every Qwen3 shape.
struct StreamKSplit {
    std::int64_t dp_tiles = 0;
    std::int64_t sk_tiles = 0;
    std::int64_t sk_units = 0;
    std::int64_t kblocks_per_unit = 0;  ///< the largest share: ceil(sk_tiles * k-blocks / sk_units)
};

constexpr StreamKSplit stream_k_split(std::int64_t m, std::int64_t n, std::int64_t k, std::int64_t sm_count) {
    StreamKSplit s;
    const Grid g = data_parallel_grid(m, n, kLargeTileM, sm_count);
    s.dp_tiles = g.tiles;
    if (g.tiles == 0 || k <= 0) {
        return s;
    }
    const std::int64_t kblocks = ceil_div(k, kTileK);
    const std::int64_t full_waves = g.tiles / sm_count;
    if (full_waves == g.waves || kblocks <= kStreamKMinKBlocks) {
        return s;
    }
    const std::int64_t dp_waves = full_waves > 1 ? full_waves - 1 : 0;
    const std::int64_t sk_tiles = g.tiles - dp_waves * sm_count;
    const std::int64_t units =
        sk_tiles * kblocks / kStreamKMinKBlocks < sm_count ? sk_tiles * kblocks / kStreamKMinKBlocks : sm_count;
    if (units == 0) {
        return s;
    }
    s.dp_tiles = dp_waves * sm_count;
    s.sk_tiles = sk_tiles;
    s.sk_units = units;
    s.kblocks_per_unit = ceil_div(sk_tiles * kblocks, units);
    return s;
}

/// ESTIMATE, not a measurement: the time of each kernel in units of one 256x128x128 k-block of one CTA, for the
/// predicted-gain tables (fork/docs/performance.md, the probe). Data-parallel: waves x k-blocks per tile.
/// Stream-K: its data-parallel waves, then the largest stream-K unit, plus `fixup_kblocks` when a unit's range
/// ends inside a tile (a 256x128 FP32 partial is 128 KiB, written by one unit and read by the one that finishes
/// the tile; the documented range is 2 to 5 k-blocks). The 128x128 tile is counted at half a k-block per tile
/// k-block, i.e. at the same per-SM efficiency as the 256 tile, which nothing here has measured.
struct Estimate {
    double dp256 = 0.0;
    double sk256 = 0.0;
    double dp128 = 0.0;
};

constexpr Estimate
estimate(std::int64_t m, std::int64_t n, std::int64_t k, std::int64_t sm_count, double fixup_kblocks) {
    Estimate e;
    if (m <= 0 || n <= 0 || k <= 0 || sm_count <= 0) {
        return e;
    }
    const std::int64_t kblocks = ceil_div(k, kTileK);
    const Grid large = data_parallel_grid(m, n, kLargeTileM, sm_count);
    const Grid small = data_parallel_grid(m, n, kSmallTileM, sm_count);
    e.dp256 = static_cast<double>(large.waves * kblocks);
    e.dp128 = 0.5 * static_cast<double>(small.waves * kblocks);
    const StreamKSplit s = stream_k_split(m, n, k, sm_count);
    if (s.sk_units == 0) {
        e.sk256 = e.dp256;
    } else {
        const bool split = s.sk_tiles % s.sk_units != 0;  // a unit that covers whole tiles needs no fixup
        e.sk256 =
            static_cast<double>(s.dp_tiles / sm_count * kblocks + s.kblocks_per_unit) + (split ? fixup_kblocks : 0.0);
    }
    return e;
}

/// Auto charges stream-K the pessimistic end of the fixup range and asks it for at least this estimated gain.
inline constexpr double kAutoFixupKBlocks = 5.0;
inline constexpr double kAutoMinGain = 0.05;

/// The auto rule for an M >= 512 problem: the 256x128 data-parallel grid keeps at most kAutoMaxEfficiency of its
/// SM time busy, and stream-K is estimated at least kAutoMinGain faster with kAutoFixupKBlocks of fixup (which
/// leaves out the short-K shapes, where a partial-tile fixup is a large share of a unit's work).
constexpr bool auto_picks_stream_k(std::int64_t m, std::int64_t n, std::int64_t k, std::int64_t sm_count) {
    if (m < kLargeMinM || sm_count <= 0) {
        return false;
    }
    if (data_parallel_grid(m, n, kLargeTileM, sm_count).efficiency > kAutoMaxEfficiency) {
        return false;
    }
    if (stream_k_split(m, n, k, sm_count).sk_units == 0) {
        return false;
    }
    const Estimate e = estimate(m, n, k, sm_count, kAutoFixupKBlocks);
    return e.sk256 <= (1.0 - kAutoMinGain) * e.dp256;
}

/// The kernel matmul_cutlass_fp4_sm120_alpha runs. M < 512 keeps upstream's small kernel in every mode.
constexpr Kernel pick(Mode mode, std::int64_t m, std::int64_t n, std::int64_t k, std::int64_t sm_count) {
    if (m < kLargeMinM) {
        return Kernel::Dp128;
    }
    switch (mode) {
        case Mode::Sk: return Kernel::Sk256;
        case Mode::Dp128: return Kernel::Dp128;
        case Mode::Auto: return auto_picks_stream_k(m, n, k, sm_count) ? Kernel::Sk256 : Kernel::Dp256;
        case Mode::Dp: break;
    }
    return Kernel::Dp256;
}

}  // namespace surogate_fork::fp4_sched
