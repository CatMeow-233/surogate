// Row bookkeeping of the fused projection launch (ledger T62), with no CUDA dependency: the
// admission of a range, the launch table built from up to kMaxRanges ranges, and the row ->
// (range, local row) selection each block of dense_decode_ranges_kernel runs. The kernel
// (fork/native/serve/ggml/ggml_decode_fusion.cu) and its host check
// (fork/native/tests/host/ggml_decode_fusion_check.cpp) both compile this file, so the host check
// runs the selection and admission that ship.

#pragma once

#include "surogate_fork/ggml_decode_columns_policy.h" // T58's routing (plain C++)

#include <cstdint>

#if defined(__CUDACC__)
#define SUROGATE_FORK_RANGES_HD __host__ __device__ __forceinline__
#define SUROGATE_FORK_RANGES_UNROLL _Pragma("unroll")
#else
#define SUROGATE_FORK_RANGES_HD inline
#define SUROGATE_FORK_RANGES_UNROLL
#endif

namespace surogate_fork::ggml_decode_fusion::ranges {

/// Ranges one fused launch takes; a longer run is split into launches of this many.
inline constexpr int kMaxRanges = 4;

/// Codec indices of the kernel's switch (bit 1 << codec in a launch's format set).
enum Codec : int { kQ4K = 0, kQ5K = 1, kQ6K = 2, kCodecCount = 3 };

/// Values per K-quant superblock (QK_K): linear_prequantized_launch requires k a multiple.
inline constexpr std::int32_t kSuperblock = 256;

/// Whether run_dense (csrc/src/serve/ops/linear/ggml/ggml_linear.cu) sends a range of `rows`
/// rows at `tokens` columns to dense_decode_kernel<Codec>: its narrow-batch condition, pinned to
/// upstream's text by fork/patches/tests/native/test_ggml_decode_fusion.py.
constexpr bool row_kernel_shape(std::int32_t rows, std::int32_t tokens) noexcept {
    return tokens <= 2 || (tokens <= 4 && rows <= 4096);
}

/// A range the fused kernel computes exactly as dense_decode_kernel<Codec> would on its own.
constexpr bool admits(int codec, std::int32_t rows, std::int32_t k, std::int32_t tokens) noexcept {
    return codec >= 0 && codec < kCodecCount && rows > 0 && k > 0 && k % kSuperblock == 0 &&
           tokens > 0 && row_kernel_shape(rows, tokens);
}

/// One range as a call site describes it.
template <class Blocks, class Out>
struct Spec {
    int codec          = -1;
    std::int32_t rows  = 0;
    Blocks blocks      = nullptr;
    Out out            = nullptr;
};

/// Whether T58's weight-once column kernels (ggml_decode_columns_policy.h) take any of these ranges
/// on their own. The fused launch then stands aside for the whole group: it runs one warp per
/// (row, column) and would read each weight once per column again. Outputs are the same bits
/// either way, so this decides speed only.
template <class Blocks, class Out>
constexpr bool columns_own(const GgmlDecodeColumnsPolicy& policy, const Spec<Blocks, Out>* specs,
                           int count, std::int32_t tokens) noexcept {
    for (int i = 0; i < count; ++i) {
        if (ggml_decode_columns_takes(policy, tokens, specs[i].rows)) { return true; }
    }
    return false;
}

/// The kernel's parameter block. first[i] is range i's first row in the launch's row space
/// (first[0] == 0); `codecs` is the set of formats present, which picks the instantiation.
template <class Blocks, class Out>
struct Table {
    Blocks blocks[kMaxRanges];
    Out out[kMaxRanges];
    int first[kMaxRanges];
    int rows[kMaxRanges];
    int codec[kMaxRanges];
    int count;
    int total;
    int codecs;
};

/// Fills `table` from specs[0, count), 2 <= count <= kMaxRanges, every spec admitted and with
/// both pointers set, and at most 2^31 - 1 rows in all. Returns false otherwise (the caller then
/// launches one range at a time, as upstream does).
template <class Blocks, class Out>
constexpr bool build(const Spec<Blocks, Out>* specs, int count, std::int32_t k, std::int32_t tokens,
                     Table<Blocks, Out>& table) noexcept {
    if (specs == nullptr || count < 2 || count > kMaxRanges) { return false; }
    table = Table<Blocks, Out>{};
    std::int64_t total = 0;
    for (int i = 0; i < count; ++i) {
        const Spec<Blocks, Out>& spec = specs[i];
        if (!admits(spec.codec, spec.rows, k, tokens) || spec.blocks == nullptr ||
            spec.out == nullptr) {
            return false;
        }
        table.blocks[i] = spec.blocks;
        table.out[i]    = spec.out;
        table.first[i]  = static_cast<int>(total);
        table.rows[i]   = spec.rows;
        table.codec[i]  = spec.codec;
        table.codecs |= 1 << spec.codec;
        total += spec.rows;
        if (total > 0x7fffffff) { return false; }
    }
    table.count = count;
    table.total = static_cast<int>(total);
    return true;
}

/// What one block of the launch computes: row `local` of the range whose blocks and output follow.
template <class Blocks, class Out>
struct Pick {
    Blocks blocks;
    Out out;
    int local;
    int rows;
    int codec;
};

/// The range that holds launch row `row` (0 <= row < table.total). Static indices only: a dynamic
/// index into the kernel's parameter arrays would copy them to the stack.
template <class Blocks, class Out>
SUROGATE_FORK_RANGES_HD Pick<Blocks, Out> pick(const Table<Blocks, Out>& table, int row) {
    Blocks blocks = table.blocks[0];
    Out out       = table.out[0];
    int first = 0, rows = table.rows[0], codec = table.codec[0];
    SUROGATE_FORK_RANGES_UNROLL
    for (int i = 1; i < kMaxRanges; ++i) {
        if (i < table.count && row >= table.first[i]) {
            blocks = table.blocks[i];
            out    = table.out[i];
            first  = table.first[i];
            rows   = table.rows[i];
            codec  = table.codec[i];
        }
    }
    return Pick<Blocks, Out>{blocks, out, row - first, rows, codec};
}

} // namespace surogate_fork::ggml_decode_fusion::ranges
