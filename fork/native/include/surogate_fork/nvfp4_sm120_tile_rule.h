// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// T98 (roadmap serve R4): the CUTLASS tile a generic NVFP4 W4A4 GEMM takes at 2 to 63 tokens on an SM 12.0 card
// (the RTX 5090) when SUROGATE_SERVE_NVFP4_SM120_RULE=table, at 2 to 255 tokens when it is table255. Pure host code, shared by nvfp4_cutlass_tile_for
// (csrc/src/serve/ops/linear/nvfp4/nvfp4_cublaslt.cpp, through surogate_fork/nvfp4_sm120_tile_rule_device.h), the
// host check (fork/native/tests/host/nvfp4_sm120_tile_rule_check.cpp) and fork/tools/nvfp4_sm120_table.py, which
// implements the same derivation in Python and turns one sinfer_nvfp4_route_bench run into measured rows.
//
// Upstream's rule off GB10 is `rows >= 4096 ? the 256x128x128 tile : cuBLASLt` at every width, measured on prompt
// rounds only. Below 128 tokens every CUTLASS tile of nvfp4_cutlass_gemm (w4fp4_cutlass_gemm.cu) has one token
// tile, so its grid is the weight's row tiles alone:
//   tile 0 (128), 1 (256: two consumer warpgroups over a 256-token tile), 5 (128swap): ceil(rows / 128) CTAs;
//   tile 4 (256swap): ceil(rows / 256) CTAs;
//   tiles 2 and 3 (256sk, 128sk): ceil(rows / 128) output tiles whose k-blocks CUTLASS's stream-K scheduler may
//   spread over every SM (its default heuristic decomposition, stream_k_spreads below).
// One CTA per SM (StageCountAutoCarveout). A 4096-row weight thus runs 32 CTAs on 170 SMs, and every k-block of
// every tile computes the whole token tile (128 or 256 rows of MMA) for at most 63 real tokens. The derivation:
//   - the rule only replaces the 256 tile (rows >= 4096); narrower weights keep cuBLASLt as before;
//   - 128swap (data-parallel, half the 256 tile's MMA per k-block, the swapped form GB10's measured rule picks for
//     its wide tiles) when its grid fills at least kDataParallelMinBusy of its waves;
//   - otherwise 128sk when CUTLASS's heuristic actually splits it (else 128sk is the same data-parallel grid with
//     a workspace), else 128swap.
// GB10's rule (gb10_tile) is not reused: it was measured on 48 SMs, where a 4096-row weight's 16 to 32 CTAs fill
// a third or more of the card; on 170 they fill 9 to 19%.
//
// A measured row (rows, k, token band) from fork/tools/nvfp4_sm120_table.py overrides the derivation on a card of
// kTableSmCount SMs; the rows are in surogate_fork/nvfp4_sm120_tile_rows.inc, empty until the owner's run.
// SUROGATE_SERVE_NVFP4_CUTLASS=<tile>|off|rows still overrides everything (nvfp4_cutlass_tile_for reads it first).
//
// table255 (T98 extended, the 8B at 64-255 decode lanes) answers 2..255 tokens with the same derivation. From 128
// tokens a tile has ceil(tokens / token tile) token tiles (128 for every tile but 256 and 256sk, whose token tile
// is 256), so ctas() counts them: at 128 tokens the derivation is the one below 128, at 129-255 the 128-row tiles
// double (a 6144-row weight: 96 tiles, more than half a wave, so data-parallel 128swap instead of 128sk). The rows
// rule's 256 tile on 32-192 CTAs computes 256 token rows per k-block for at most 255 real ones; the 128 tiles run
// the same or more CTAs with half its MMA per k-block below 129 tokens and the same total MMA above, on twice the
// CTAs. 256 tokens and more (prompt rounds) keep the rows rule as measured. `table` keeps its 2..63 band unchanged.

#pragma once

#include <cstdint>
#include <cstring>

namespace surogate_fork::nvfp4_sm120 {

inline constexpr const char* kSwitch = "SUROGATE_SERVE_NVFP4_SM120_RULE";

enum class Rule : int {
    Rows = 0,
    Table = 1,     // 2..63 tokens
    Table255 = 2,  // 2..255 tokens
    Invalid = 3,   // refused by the device glue
};

/// Unset, empty and "rows" keep upstream's rows rule; exactly "table" or "table255" turn the table on; any other
/// value is Invalid (the device glue refuses it at its first read).
inline Rule parse_rule(const char* raw) noexcept {
    if (raw == nullptr || *raw == '\0' || std::strcmp(raw, "rows") == 0) {
        return Rule::Rows;
    }
    if (std::strcmp(raw, "table") == 0) {
        return Rule::Table;
    }
    return std::strcmp(raw, "table255") == 0 ? Rule::Table255 : Rule::Invalid;
}

/// nvfp4_cutlass_gemm's tile indices (SUROGATE_SERVE_NVFP4_CUTLASS spells them 128, 256, 256sk, 128sk, 256swap,
/// 128swap) and cuBLASLt.
enum Tile : int {
    kCublasLt = -1,
    k128 = 0,
    k256 = 1,
    k256sk = 2,
    k128sk = 3,
    k256swap = 4,
    k128swap = 5,
};

/// The table has no answer: nvfp4_cutlass_tile_for keeps its own rule.
inline constexpr int kNoChoice = -100;

inline constexpr std::int32_t kMinTokens = 2;   // one token: T46's GEMV or upstream's route, never the table
inline constexpr std::int32_t kMaxTokens = 63;  // `table`: 64 and more keep the rows rule as measured
inline constexpr std::int32_t kMaxTokensWide = 255;  // `table255`: 256 and more (prompt rounds) keep the rows rule
inline constexpr std::int32_t kRowsRuleMinRows = 4096;
inline constexpr std::int64_t kTableSmCount = 170;  // the card the measured rows come from (RTX 5090)
inline constexpr double kDataParallelMinBusy = 0.85;
inline constexpr std::int64_t kTileRows = 128;
inline constexpr std::int64_t kTileK = 128;
inline constexpr std::int64_t kStreamKMinKBlocks = 8;  // CUTLASS v4.6.1 min_iters_per_sk_unit_

struct MeasuredRow {
    std::int32_t rows;
    std::int32_t k;
    std::int32_t t_min;
    std::int32_t t_max;
    int tile;
};

// The host check compiles a second time against a fixture written by fork/tools/nvfp4_sm120_table.py.
#ifndef SUROGATE_FORK_NVFP4_SM120_TILE_ROWS
#define SUROGATE_FORK_NVFP4_SM120_TILE_ROWS "surogate_fork/nvfp4_sm120_tile_rows.inc"
#endif

inline constexpr MeasuredRow kMeasuredRows[] = {
#include SUROGATE_FORK_NVFP4_SM120_TILE_ROWS
    {0, 0, 0, 0, kNoChoice},  // end
};

constexpr std::int64_t ceil_div(std::int64_t a, std::int64_t b) {
    return (a + b - 1) / b;
}

/// The last token count `rule` answers; 0 (nothing) for Rows and Invalid.
constexpr std::int32_t max_tokens(Rule rule) {
    return rule == Rule::Table ? kMaxTokens : rule == Rule::Table255 ? kMaxTokensWide : 0;
}

/// CTAs (output tiles) of `tile` at `tokens` tokens: the weight's row tiles (256 rows for 256swap, else 128) times
/// the token tiles (256 tokens for 256 and 256sk, else 128); below 129 tokens every tile has one token tile.
constexpr std::int64_t ctas(int tile, std::int64_t rows, std::int64_t tokens) {
    const std::int64_t row_tiles = tile == k256swap ? ceil_div(rows, 2 * kTileRows) : ceil_div(rows, kTileRows);
    const std::int64_t token_tile = tile == k256 || tile == k256sk ? 2 * kTileRows : kTileRows;
    return row_tiles * ceil_div(tokens > 0 ? tokens : 1, token_tile);
}

/// Whether CUTLASS's stream-K scheduler with its default heuristic decomposition (v4.6.1 get_num_sk_tiles and
/// get_num_sk_units, as nvfp4_cutlass_gemm runs tiles 2 and 3) splits K for `tiles` output tiles of `kblocks`
/// k-blocks: the tiles must not fill whole waves, a tile needs more than 8 k-blocks, the last wave must be less
/// than half full, and there must be work for at least one 8-k-block unit.
constexpr bool stream_k_spreads(std::int64_t tiles, std::int64_t kblocks, std::int64_t sm_count) {
    if (tiles <= 0 || sm_count <= 0) {
        return false;
    }
    const std::int64_t full_waves = tiles / sm_count;
    const std::int64_t waves = ceil_div(tiles, sm_count);
    if (full_waves == waves || kblocks <= kStreamKMinKBlocks) {
        return false;
    }
    const std::int64_t tail = tiles - full_waves * sm_count;
    if (2 * tail >= sm_count) {
        return false;
    }
    const std::int64_t dp_waves = full_waves > 1 ? full_waves - 1 : 0;
    const std::int64_t sk_tiles = tiles - dp_waves * sm_count;
    return sk_tiles * kblocks / kStreamKMinKBlocks > 0;
}

/// Share of SM time a data-parallel grid of `tiles` CTAs keeps busy, one CTA per SM.
constexpr double busy(std::int64_t tiles, std::int64_t sm_count) {
    return tiles <= 0 || sm_count <= 0
               ? 0.0
               : static_cast<double>(tiles) / static_cast<double>(ceil_div(tiles, sm_count) * sm_count);
}

/// The derivation above, for 2..last tokens (kMaxTokens for `table`, kMaxTokensWide for `table255`); kNoChoice
/// outside that band and where the rows rule does not take the 256 tile.
constexpr int derived_tile(std::int64_t rows,
                           std::int64_t k,
                           std::int64_t tokens,
                           std::int64_t sm_count,
                           std::int64_t last = kMaxTokens) {
    if (tokens < kMinTokens || tokens > last || last > kMaxTokensWide || rows < kRowsRuleMinRows || sm_count <= 0) {
        return kNoChoice;
    }
    const std::int64_t tiles = ctas(k128swap, rows, tokens);
    if (busy(tiles, sm_count) >= kDataParallelMinBusy) {
        return k128swap;
    }
    return stream_k_spreads(tiles, ceil_div(k, kTileK), sm_count) ? k128sk : k128swap;
}

/// A measured row for exactly (rows, k) whose token band holds `tokens`, else kNoChoice.
constexpr int measured_tile(std::int64_t rows, std::int64_t k, std::int64_t tokens) {
    for (const MeasuredRow& row : kMeasuredRows) {
        if (row.rows == 0) {
            break;
        }
        if (row.rows == rows && row.k == k && tokens >= row.t_min && tokens <= row.t_max) {
            return row.tile;
        }
    }
    return kNoChoice;
}

/// The table: measured rows on the card they were measured on, the derivation elsewhere and for shapes without a
/// row; kNoChoice outside 2..last tokens (kMaxTokens for `table`, kMaxTokensWide for `table255`).
constexpr int table_tile(std::int64_t rows,
                         std::int64_t k,
                         std::int64_t tokens,
                         std::int64_t sm_count,
                         std::int64_t last = kMaxTokens) {
    if (tokens < kMinTokens || tokens > last || last > kMaxTokensWide) {
        return kNoChoice;
    }
    if (sm_count == kTableSmCount) {
        if (const int tile = measured_tile(rows, k, tokens); tile != kNoChoice) {
            return tile;
        }
    }
    return derived_tile(rows, k, tokens, sm_count, last);
}

}  // namespace surogate_fork::nvfp4_sm120
