// Fork-owned (ledger T115). Integer-grid dQ for FlashAttention-2's varlen backward: the switch and the
// scratch and launch plan (plain C++, no CUDA headers: read by the backend, by flash_attention.cpp's stack
// bound and by the host checks). The entry point is declared in surogate_fork/flash_intgrid_api.h and
// implemented in fork/native/src/flash_intgrid (FA2's backward kernel with one patched epilogue, from a
// copy written at configure time by fork/native/cmake/flash_intgrid.cmake).
//
// SUROGATE_FORK_FLASH_DQ_INTGRID (read once per process):
//   unset / "0"  upstream: the deterministic backward sums S fp32 dQ copies in order (S from the dense
//                geometry, 1 for long rows) on S x documents x heads thread blocks
//   "1"          every deterministic flash-varlen backward runs the full grid (one thread block per
//                64-key block) with order-free int32 adds (surogate_fork/flash_intgrid_arith.h)
//   "auto"       only where the split path is scratch-bound, i.e. flash_varlen_max_dq_splits < 4
//                (long rows: 1 split at 32k tokens and 16 heads); a function of the dense geometry only,
//                so a document still gets the same bits padded alone or packed
// The dQ bits differ from the split path's (another summation, rounded to a grid) but are identical
// across runs, packings, grids and SM counts; the error bound is in flash_intgrid_arith.h.
// SUROGATE_FLASH_ATTN_VARLEN_BWD_NONDETERMINISTIC=1 (upstream's fp32-atomic opt-in) wins: the backend
// takes only deterministic backward calls.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace surogate_fork::flash_intgrid {

enum class Mode { Off, Always, Auto };

inline Mode parse_switch(const char* value) {
    if (value == nullptr) return Mode::Off;
    const std::string_view v(value);
    if (v == "1") return Mode::Always;
    if (v == "auto") return Mode::Auto;
    return Mode::Off;
}

inline Mode mode() {
    static const Mode m = parse_switch(std::getenv("SUROGATE_FORK_FLASH_DQ_INTGRID"));
    return m;
}

/// FA2's head-dim rounding of the accumulator rows (32 up to 128, then 64).
inline long rounded_head_dim(long Hs) {
    return Hs <= 128 ? ((Hs + 31) / 32) * 32 : ((Hs + 63) / 64) * 64;
}

/// The kHeadDim of the kernel unit a head size runs in (fork/native/src/flash_intgrid: 64, 96, 128, 256).
inline int kernel_head_dim(int Hs) {
    return Hs <= 64 ? 64 : Hs <= 96 ? 96 : Hs <= 128 ? 128 : 256;
}

/// Head dimensions the backend instantiates (FA2's sm_86/89/120 kernel traits, at most 99 KB of shared
/// memory per block); FA2 requires a multiple of 8. The tile of the unit must be exactly as wide as the
/// accumulator row (rounded_head_dim): the epilogue adds the whole kBlockM x kHeadDim tile at a row stride
/// of h * rounded_head_dim, so a narrower row (Hs <= 32: 32; 136..192: 192, where FA2 itself runs its
/// hdim-32 or hdim-192 kernel) would add into the next head's columns.
inline bool head_dim_supported(int Hs) {
    return Hs > 0 && Hs <= 256 && Hs % 8 == 0 && rounded_head_dim(Hs) == kernel_head_dim(Hs);
}

/// FA2 picks other kernel traits from 144 KB of opt-in shared memory per block (A100/H100); the backend
/// carries only the small-shared-memory traits of the RTX 50/40/30 series and declines above that.
constexpr int kMaxOptinSmem = 144 * 1024;

/// Whether the backend takes a deterministic backward of this dense geometry. `max_splits` is
/// flash_varlen_max_dq_splits(rows, T, Hq, Hs) and `split_cap` kFlashVarlenMaxDqSplits.
inline bool takes(Mode m, int max_splits, int split_cap) {
    if (m == Mode::Always) return true;
    if (m == Mode::Auto) return max_splits < split_cap;
    return false;
}

/// FA2 kernel tile of the backward on these GPUs (flash_bwd_launch_template.h, the < 144 KB branches):
/// kBlockM x kBlockN per head dim. The key-block count per document is ceil(L / kBlockN).
struct Tile {
    int block_m = 64;
    int block_n = 128;
};
inline Tile tile_for(int Hs) {
    if (Hs <= 64) return {64, 128};
    if (Hs <= 96) return {64, 128};
    if (Hs <= 128) return {64, 64};
    return {64, 32};
}

/// Scratch of one backward call, in elements (dq_accum is int32, the rest fp32). padded = total + 128 * docs.
struct Scratch {
    long dq_accum = 0;   ///< int32, padded x Hq x Hs_rounded: one copy (the split path keeps S)
    long dsoftmax = 0;   ///< fp32, Hq x padded (FA2's D_i = dO_i . O_i)
    long row_scale = 0;  ///< fp32, Hq x padded, same layout as dsoftmax
    long kv_bound = 0;   ///< fp32, docs x Hkv x 2 (max |K| and max ||V||^2 per document and K/V head)
};
inline Scratch scratch(long total_q, long num_docs, long Hq, long Hkv, long Hs) {
    const long padded = total_q + 128 * num_docs;
    Scratch s;
    s.dq_accum = padded * Hq * rounded_head_dim(Hs);
    s.dsoftmax = Hq * padded;
    s.row_scale = Hq * padded;
    s.kv_bound = num_docs * Hkv * 2;
    return s;
}

/// Launches of one backward call (grids as FA2's run_flash_bwd_seqk_parallel sizes them from max_seqlen):
///   memset kv_bound; kv_bound (kKvRows-row blocks x docs x Hkv); row_scale, dot_do_o, convert
///   (ceil(max_seqlen / kBlockM) x docs x Hq); main (ceil(max_seqlen / kBlockN) x docs x Hq).
constexpr int kKvRows = 64;
struct Launches {
    long kv_bound_blocks = 0;
    long m_blocks = 0;     ///< row_scale, dot_do_o and convert, each
    long main_blocks = 0;  ///< the dQ/dK/dV kernel
};
inline Launches launches(int max_seqlen, int num_docs, int Hq, int Hkv, int Hs) {
    const Tile t = tile_for(Hs);
    Launches l;
    l.kv_bound_blocks = static_cast<long>((max_seqlen + kKvRows - 1) / kKvRows) * num_docs * Hkv;
    l.m_blocks = static_cast<long>((max_seqlen + t.block_m - 1) / t.block_m) * num_docs * Hq;
    l.main_blocks = static_cast<long>((max_seqlen + t.block_n - 1) / t.block_n) * num_docs * Hq;
    return l;
}

}  // namespace surogate_fork::flash_intgrid
