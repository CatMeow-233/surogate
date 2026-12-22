#pragma once

// One-column GGML K-quant (Q4_K, Q5_K, Q6_K) decode in thread blocks of several weight rows
// (ledger T82). Plain C++, no CUDA: the CPU tests compile this header alone, and the kernels
// (fork/native/serve/ggml_decode_rows.cu, and T62's fused projection grid in
// fork/native/serve/ggml/ggml_decode_fusion.cu) take their block geometry and launch bounds from it.
//
// Upstream decodes one column with dense_decode_kernel<Codec>: one 32-thread block per weight row.
// An sm_120 SM (like sm_89) keeps at most 24 blocks resident (ptxas ignores a minimum of 25 blocks
// an SM), so those blocks stop at 24 of the SM's 48 warp slots whatever their registers (Q4_K 45,
// Q5_K 56, Q6_K 74 on sm_120a). On a 170-SM card a wave is then 4080 rows: a 5120-row projection
// runs 1.25 waves, a 4096-row one 1.004 waves. With the switch on, a block holds `rows_per_block`
// warps, warp w of block b computing row b * rows_per_block + w with dense_decode_kernel's own
// body (dense_k_dot<Codec> and the same store), so every output is the same bits; only the
// grouping of rows into blocks and the register bound change.
//
// Switches, read once per process at the first one-column K-quant launch:
//   SUROGATE_FORK_GGML_DECODE_ROWS        0 or unset: upstream's one-warp blocks (default)
//                                         2, 4 or 8: weight rows (warps) a block
//   SUROGATE_FORK_GGML_DECODE_ROWS_WARPS  resident warps an SM the launch bounds ask for:
//                                         32 (default: at most 64 registers) or 48 (at most 40;
//                                         a block set holding Q6_K at 4 or 8 rows asks for 40
//                                         warps, at most 48 registers, because ptxas spills it
//                                         at 40)
// Every setting gives the same output bits, but not the same load schedule: at 48 warps, and for
// Q6_K at 4 and 8 rows and 32 warps, ptxas issues part of a warp's second superblock after its first
// dot product (sm_120a, nvcc 13.5), so a warp keeps fewer bytes in flight than upstream's; which
// geometry is fastest is for the card to say (fork/docs/performance.md). An invalid value is refused with
// std::invalid_argument naming the variable; with the switch off (unset or 0) the second variable
// is not read at all.

#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <string>

#if defined(__CUDACC__)
#define SUROGATE_FORK_ROWS_HD __host__ __device__ __forceinline__
#else
#define SUROGATE_FORK_ROWS_HD inline
#endif

namespace surogate_fork {

struct GgmlDecodeRowsPolicy {
    std::int32_t rows_per_block = 0; // 0: upstream's dense_decode_kernel
    std::int32_t warps          = 32;
};

/// The process's policy for the two raw variable values (nullptr or "" = unset).
inline GgmlDecodeRowsPolicy parse_ggml_decode_rows_policy(const char* rows, const char* warps) {
    GgmlDecodeRowsPolicy policy;
    const auto unset = [](const char* raw) { return raw == nullptr || *raw == '\0'; };
    if (!unset(rows)) {
        if (std::strcmp(rows, "0") == 0) {
            policy.rows_per_block = 0;
        } else if (std::strcmp(rows, "2") == 0 || std::strcmp(rows, "4") == 0 ||
                   std::strcmp(rows, "8") == 0) {
            policy.rows_per_block = rows[0] - '0';
        } else {
            throw std::invalid_argument(std::string("SUROGATE_FORK_GGML_DECODE_ROWS=") + rows +
                                        ": expected 0, 2, 4 or 8");
        }
    }
    if (policy.rows_per_block == 0) {
        // Off is upstream behaviour exactly: the other variable is not read, so a stale or invalid
        // value cannot stop a run that does not use the fork kernels.
        return policy;
    }
    if (!unset(warps)) {
        if (std::strcmp(warps, "32") == 0) {
            policy.warps = 32;
        } else if (std::strcmp(warps, "48") == 0) {
            policy.warps = 48;
        } else {
            throw std::invalid_argument(std::string("SUROGATE_FORK_GGML_DECODE_ROWS_WARPS=") + warps +
                                        ": expected 32 or 48");
        }
    }
    return policy;
}

/// The process's policy, read from the environment at the first call.
inline const GgmlDecodeRowsPolicy& ggml_decode_rows_policy() {
    static const GgmlDecodeRowsPolicy policy = parse_ggml_decode_rows_policy(
        std::getenv("SUROGATE_FORK_GGML_DECODE_ROWS"), std::getenv("SUROGATE_FORK_GGML_DECODE_ROWS_WARPS"));
    return policy;
}

/// Whether a one-column launch of `rows` rows takes the multi-row blocks. Upstream's kernel runs a
/// one-column K-quant projection at every row count, so the rows only have to be positive.
constexpr bool ggml_decode_rows_takes(const GgmlDecodeRowsPolicy& policy, std::int32_t tokens,
                                      std::int32_t rows) noexcept {
    return policy.rows_per_block != 0 && tokens == 1 && rows > 0;
}

namespace ggml_decode_rows {

/// The block heights and residency targets the kernels are built for.
inline constexpr int kRowsPerBlock[] = {2, 4, 8};
inline constexpr int kWarpTargets[]  = {32, 48};

/// Resident warps an SM the launch bounds of a block set ask for. `has_q6k`: the launch may run a
/// Q6_K row (its body has the largest register demand). At 48 warps (40 registers) ptxas spills the
/// Q6_K body at 4 and 8 rows a block (8 bytes, sm_120a, nvcc 13.5) but not at 2, so those two ask
/// for 40 warps (48 registers) instead.
constexpr int resident_warps(int rows_per_block, int warps, bool has_q6k) noexcept {
    return warps == 48 && has_q6k && rows_per_block >= 4 ? 40 : warps;
}

/// The minimum resident blocks an SM in the kernels' __launch_bounds__.
constexpr int min_blocks(int rows_per_block, int warps, bool has_q6k) noexcept {
    return resident_warps(rows_per_block, warps, has_q6k) / rows_per_block;
}

/// Threads a block.
constexpr int threads(int rows_per_block) noexcept { return 32 * rows_per_block; }

/// Blocks of a launch over `rows` rows (the last block may hold fewer).
constexpr std::int64_t grid_blocks(std::int64_t rows, int rows_per_block) noexcept {
    return (rows + rows_per_block - 1) / rows_per_block;
}

/// The weight row warp `warp` of block `block` computes; at least `rows` for the tail block's
/// idle warps, which return without loading or storing anything.
SUROGATE_FORK_ROWS_HD std::int64_t warp_row(std::int64_t block, int warp, int rows_per_block) {
    return block * rows_per_block + warp;
}

} // namespace ggml_decode_rows
} // namespace surogate_fork
