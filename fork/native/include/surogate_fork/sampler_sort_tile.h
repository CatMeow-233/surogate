// Fork-owned (ledger T148). The sampler's full-vocabulary sort keys booked for a tile of columns, not for every column.
//
// sample_batch_launch (csrc/src/serve/ops/launcher/sampling.cu) sorts every "filtered wide" row (temperature > 0 with
// top_k > 20, or top_p < 1 with top_k unset) as 64-bit (value, id) keys: sampling_sort_launch writes tiles of 1024 keys
// into sort_keys_a and merges log2(V / 1024) times between sort_keys_a and sort_keys_b, then sampling_wide_kernel reads
// each row's sorted prefix. make_sampling_workspace_layout (ops/common/sampling_workspace.h) books both arrays as
// I64 [V x columns], 2 x V x 8 B a column: at V = 248,077 and 128 columns 484.5 MiB, booked in every decode round's
// workspace and in a prompt chunk's (mixed_sample_rows columns), whatever the round's rows ask for.
//
// Every column's sort reads only its own logits and config and writes only its own keys, and sampling_wide_kernel's
// block b reads only column b. SUROGATE_FORK_SERVE_SORT_TILE=T (16, 32 or 64; read once per process, printed once)
// therefore books the two arrays for T columns (sort_columns()) and, when a call has more than T columns, runs
// upstream's sampling_sort_launch and sampling_wide_kernel once per tile of T columns (the last tile shorter), with
// the logits, configs, positions and output pointers advanced to the tile's first column (sampler_sort_tile.cuh). The
// keys of each column, the support and the token are the same as upstream's: the same kernels compute them from the
// same inputs, only into a buffer that is reused by the next tile. The number of tiles depends on the batch size
// alone, so a captured graph keeps one node set per batch size.
//
// Speculative acceptance (speculative_accept_greedy_drafts_launch, ops/launcher/speculative_round.cu) binds the
// untiled make_sampling_workspace_layout(V, draft_count + 1) per batch row and sorts every column of it, but its
// capacity (speculative_accept_greedy_drafts_workspace_capacity_bytes, ops/wrapper/speculative_round.cpp) takes the
// row stride from sampling_workspace_capacity_bytes. That wrapper therefore opens an UntiledScope around the call:
// inside it sort_columns(c) == c, so the stride it books is upstream's for every draft count (with a tile of 16 and
// 16 or more drafts, the tiled stride would be smaller than the stride the launcher binds and the sort would write
// past the workspace). Every registered target verifies at most 16 columns, which no tile shrinks anyway.
//
// Cost: ceil(B / T) - 1 more sort, merge and wide launches in every call with B > T columns, and the wide kernel
// (one 256-thread block a column) no longer runs every column of the call in one wave: the tiles run one after the
// other on the stream, so a call pays up to ceil(B / T) times the latency of its slowest wide row instead of once.
// With wide rows of a large support (top_p < 1 and top_k unset: the double-precision mass pass covers all of V) that
// is the dominant cost; without wide rows each extra launch is a resident grid that returns after staging the
// configs (upstream's sampling_for_each_unit), about a wave. Not measured on any GPU.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace surogate_fork::sort_tile {

inline constexpr const char* kSwitch      = "SUROGATE_FORK_SERVE_SORT_TILE";
/// Every speculative verify width (draft_count + 1, at most 15 + 1 on every registered target) is at most this, so a
/// tile never shrinks the layout speculative_round.cu replicates per batch row.
inline constexpr std::int32_t kMinimumTile = 16;

/// The switch's value: nullptr is upstream (0); "16", "32" and "64" are the tile; anything else throws, naming the
/// switch.
inline std::int32_t parse(const char* raw) {
    if (raw == nullptr) { return 0; }
    const std::string text(raw);
    if (text == "16") { return 16; }
    if (text == "32") { return 32; }
    if (text == "64") { return 64; }
    throw std::invalid_argument(std::string(kSwitch) + "='" + text +
                                "': expected the sort tile in columns, 16, 32 or 64 (unset: every column)");
}

/// The tile of this process (0: off). The first call reads the switch and prints one line when it is on; a malformed
/// value throws on every call, so the first plan that sizes a sampler workspace refuses it.
inline std::int32_t tile() {
    static const std::int32_t value = [] {
        const std::int32_t parsed = parse(std::getenv(kSwitch));
        if (parsed > 0) {
            std::fprintf(stderr,
                         "[fork T148] %s=%d: sampler sort keys booked for %d columns; wider calls sort in tiles of %d "
                         "columns\n",
                         kSwitch, parsed, parsed, parsed);
        }
        return parsed;
    }();
    return value;
}

/// The columns the sort keys are booked for in a sampling call of `columns` columns: `columns` when the switch is off
/// or the call is no wider than the tile, the tile otherwise.
inline std::int32_t sort_columns_for(std::int32_t tile_columns, std::int32_t columns) {
    return tile_columns > 0 && tile_columns < columns ? tile_columns : columns;
}

/// Depth of the UntiledScopes open on this thread.
inline int& untiled_depth() {
    thread_local int depth = 0;
    return depth;
}

/// While one is alive on this thread, sort_columns() books every column (the switch is still read and checked).
/// Opened by the speculative acceptance capacity, whose launcher binds the untiled layout.
class UntiledScope {
public:
    UntiledScope() { ++untiled_depth(); }
    ~UntiledScope() { --untiled_depth(); }
    UntiledScope(const UntiledScope&)            = delete;
    UntiledScope& operator=(const UntiledScope&) = delete;
};

inline std::int32_t sort_columns(std::int32_t columns) {
    const std::int32_t tile_columns = tile();
    return untiled_depth() > 0 ? columns : sort_columns_for(tile_columns, columns);
}

} // namespace surogate_fork::sort_tile
