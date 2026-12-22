#pragma once

// Which GGML K-quant (Q4_K, Q5_K, Q6_K) decode launches take the fork's weight-once multi-column
// kernels (ledger T58). Plain C++, no CUDA: the CPU tests compile this header alone.
//
// Upstream, a K-quant projection with T columns reads its weight T times at T <= 2 (and at
// T <= 4 when rows <= 4096): dense_decode_kernel runs one warp per (row, column). From T = 3 with
// more rows it takes the int8 tile <16, 8>, one 32-thread block per 16 rows, which leaves a
// 5120-row matrix about two warps per SM of a 170-SM card. The fused SwiGLU does the same with
// swiglu_k_dual_kernel (two columns a launch) and swiglu_k_tile_kernel.
//
// The fork kernels run one warp per row and every column inside it, so a weight row is read once
// per launch. Each column keeps the single-column kernel's arithmetic exactly (dense_k_dot: the
// same two K partitions, the same per-group FMA chain, the same final add), so every output is
// bit-identical to the T = 1 launch, which is what upstream's batch-invariance tests require.
//
// Switches, read once per process:
//   SUROGATE_SERVE_GGML_DECODE_COLUMNS            0 or unset: upstream routes (default)
//                                                 1: the lean kernel (fewer warp shuffles per column)
//                                                 2: the plain kernel (upstream's dense_k_dots loop,
//                                                    widened to the batch's columns)
//   SUROGATE_SERVE_GGML_DECODE_COLUMNS_MAX        widest batch routed, 2..8 (default 4)
//   SUROGATE_SERVE_GGML_DECODE_COLUMNS_MIN_ROWS   from T = 3, a matrix with at most this many rows
//                                                 keeps upstream's route (default 4096); T = 2 is
//                                                 routed at every size
//   SUROGATE_SERVE_GGML_DECODE_COLUMNS_ROWS_PER_BLOCK  weight rows per thread block: 1 (default;
//                                                 one-warp blocks like upstream's, at most 24
//                                                 resident an SM on sm_120) or 4 (at most 64
//                                                 registers, 32 resident warps an SM)
// None of the four changes an output bit; they move work between kernels. An invalid value is
// refused with std::invalid_argument naming the variable. With the switch off (unset or 0) the
// other three are not read at all.

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace surogate_fork {

enum class GgmlDecodeColumnsKernel : int {
    Off   = 0, // upstream routes
    Lean  = 1, // ggml_columns_dot.cuh: reduce-scatter of the integer sums, one shuffle per group
    Plain = 2, // upstream's dense_k_dots<Codec, Columns>
};

struct GgmlDecodeColumnsPolicy {
    GgmlDecodeColumnsKernel kernel = GgmlDecodeColumnsKernel::Off;
    std::int32_t max_columns       = 4;
    std::int32_t min_rows          = 4096;
    std::int32_t rows_per_block    = 1;
};

/// The widest batch the kernels are built for.
inline constexpr std::int32_t kGgmlDecodeColumnsLimit = 8;

namespace detail {

inline bool unset(const char* raw) noexcept { return raw == nullptr || *raw == '\0'; }

inline std::int64_t parse_integer(const char* name, const char* raw, std::int64_t lo, std::int64_t hi) {
    char* end          = nullptr;
    const long long v  = std::strtoll(raw, &end, 10);
    if (end == raw || *end != '\0' || v < lo || v > hi) {
        throw std::invalid_argument(std::string(name) + "=" + raw + ": expected an integer in [" +
                                    std::to_string(lo) + ", " + std::to_string(hi) + "]");
    }
    return v;
}

} // namespace detail

/// The policy for the four raw variable values (nullptr or "" = unset).
inline GgmlDecodeColumnsPolicy parse_ggml_decode_columns_policy(const char* mode, const char* max_columns,
                                                                const char* min_rows,
                                                                const char* rows_per_block) {
    GgmlDecodeColumnsPolicy policy;
    if (!detail::unset(mode)) {
        if (std::strcmp(mode, "0") == 0) {
            policy.kernel = GgmlDecodeColumnsKernel::Off;
        } else if (std::strcmp(mode, "1") == 0) {
            policy.kernel = GgmlDecodeColumnsKernel::Lean;
        } else if (std::strcmp(mode, "2") == 0) {
            policy.kernel = GgmlDecodeColumnsKernel::Plain;
        } else {
            throw std::invalid_argument(std::string("SUROGATE_SERVE_GGML_DECODE_COLUMNS=") + mode +
                                        ": expected 0, 1 (lean kernel) or 2 (plain kernel)");
        }
    }
    if (policy.kernel == GgmlDecodeColumnsKernel::Off) {
        // Off is upstream behaviour exactly: the sub-variables are not read, so a stale or invalid
        // value cannot stop a run that does not use the fork kernels.
        return policy;
    }
    if (!detail::unset(max_columns)) {
        policy.max_columns = static_cast<std::int32_t>(detail::parse_integer(
            "SUROGATE_SERVE_GGML_DECODE_COLUMNS_MAX", max_columns, 2, kGgmlDecodeColumnsLimit));
    }
    if (!detail::unset(min_rows)) {
        policy.min_rows = static_cast<std::int32_t>(detail::parse_integer(
            "SUROGATE_SERVE_GGML_DECODE_COLUMNS_MIN_ROWS", min_rows, 0, INT32_MAX));
    }
    if (!detail::unset(rows_per_block)) {
        if (std::strcmp(rows_per_block, "1") == 0) {
            policy.rows_per_block = 1;
        } else if (std::strcmp(rows_per_block, "4") == 0) {
            policy.rows_per_block = 4;
        } else {
            throw std::invalid_argument(std::string("SUROGATE_SERVE_GGML_DECODE_COLUMNS_ROWS_PER_BLOCK=") +
                                        rows_per_block + ": expected 1 or 4");
        }
    }
    return policy;
}

/// The process's policy, read from the environment at the first call.
inline const GgmlDecodeColumnsPolicy& ggml_decode_columns_policy() {
    static const GgmlDecodeColumnsPolicy policy = parse_ggml_decode_columns_policy(
        std::getenv("SUROGATE_SERVE_GGML_DECODE_COLUMNS"),
        std::getenv("SUROGATE_SERVE_GGML_DECODE_COLUMNS_MAX"),
        std::getenv("SUROGATE_SERVE_GGML_DECODE_COLUMNS_MIN_ROWS"),
        std::getenv("SUROGATE_SERVE_GGML_DECODE_COLUMNS_ROWS_PER_BLOCK"));
    return policy;
}

/// Whether a K-quant projection (or gate/up pair) of `rows` output rows at `tokens` columns takes
/// the fork kernel. T = 1 never does: it is the single-column kernel the columns are compared with.
constexpr bool ggml_decode_columns_takes(const GgmlDecodeColumnsPolicy& policy, std::int32_t tokens,
                                         std::int32_t rows) noexcept {
    return policy.kernel != GgmlDecodeColumnsKernel::Off && tokens >= 2 &&
           tokens <= policy.max_columns && rows > 0 && (tokens == 2 || rows > policy.min_rows);
}

} // namespace surogate_fork
