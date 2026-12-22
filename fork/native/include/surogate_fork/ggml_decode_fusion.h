#pragma once

// Fewer launches on the GGUF K-quant decode path (ledger T62, T63). Two independent switches, both
// read once per process and off by default; with either off, its call sites run upstream's code.
//
// T62  SUROGATE_FORK_GGML_FUSED_PROJECTIONS=1
//      Projections that read one quantised activation -- q, k, (gate,) v of an attention layer, and
//      gate and up where the SwiGLU pair is too large for the fused SwiGLU kernel -- run as one grid
//      of dense_decode rows instead of one launch each. A block computes one row of one range with
//      the code dense_decode_kernel<Codec> runs for that row (dense_k_dot<Codec>, the same store), so
//      every output is bit-identical by construction (confirmed on a GPU only by
//      sinfer_fork_ggml_decode_fusion_test). Taken only where each range would have run
//      dense_decode_kernel on its own (Q4_K, Q5_K or Q6_K; tokens <= 2, or <= 4 with at most 4096
//      rows): up to kMaxRanges ranges a launch, with each range keeping its own format. The
//      admission, the launch table and the per-block range selection are ggml_decode_ranges.h,
//      which the host check runs.
//
// T63  SUROGATE_FORK_GGML_NORM_Q8=1
//      The rmsnorm in front of an attention or MLP block also writes the q8_1 activation planes of
//      its output (int8 codes and the (d, d*sum) pairs, ggml_q8_1.h), and the projections that would
//      quantise that output read them instead: the quantise launch of q/k/v and of gate/up goes away.
//      The norm kernel is upstream's (rmsnorm_cta_bf16x2_kernel or rmsnorm_d2048_bf16x2_kernel, the
//      one launch_rmsnorm picks for the width) with a quantise epilogue on the BF16 values it stores;
//      the BF16 output is still written and both outputs are bit-identical by construction
//      (ggml_q8_planes_arith.h; confirmed on a GPU only by sinfer_fork_ggml_decode_fusion_test).
//      Only inside a NormQ8Window, which the family runtime opens for a decode-phase norm and closes
//      once the block's input projection has run, and only for the norm a window arms, so planes are
//      never read outside the window that wrote them (window and binding: ggml_norm_q8.h). The window
//      does not look at the weight format: a non-GGUF block still runs the fused norm, and its planes
//      go unread.

#include "core/tensor.h"
#include "ops/linear/ggml/ggml_mmvq.h"
#include "surogate_fork/ggml_decode_ranges.h"
#include "surogate_fork/ggml_norm_q8.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace surogate_fork::ggml_decode_fusion {

using sinfer::ops::detail::ggml::GgmlType;

// ---------------------------------------------------------------- T62: one grid for many ranges

[[nodiscard]] bool fused_projections_enabled() noexcept;

/// Ranges one fused launch takes; a longer run is split into launches of this many.
inline constexpr int kMaxRanges = ranges::kMaxRanges;

struct ProjectionRange {
    GgmlType type          = GgmlType::Q4_K;
    const void* blocks     = nullptr; // the range's first row, as ggml_weight_rows cuts it
    std::int32_t rows      = 0;
    __nv_bfloat16* out     = nullptr; // [rows, tokens], contiguous
};

/// The kernel's codec index of a format, or -1 when the fused kernel has no body for it.
constexpr int range_codec(GgmlType type) noexcept {
    switch (type) {
    case GgmlType::Q4_K: return ranges::kQ4K;
    case GgmlType::Q5_K: return ranges::kQ5K;
    case GgmlType::Q6_K: return ranges::kQ6K;
    default: return -1;
    }
}

/// Whether linear_prequantized_launch would run dense_decode_kernel for this range (the row-kernel
/// branch of run_dense in ggml_linear.cu): a K-quant with k a whole number of superblocks, and the
/// narrow-batch condition on its own row count (ranges::admits).
[[nodiscard]] constexpr bool range_takes_row_kernel(GgmlType type, std::int32_t rows, std::int32_t k,
                                                    std::int32_t tokens) noexcept {
    return ranges::admits(range_codec(type), rows, k, tokens);
}

/// One launch for projections[0, count), 2 <= count <= kMaxRanges, every range admitted by
/// range_takes_row_kernel. `planes` is the prequantised activation in linear_prequantized_launch's
/// layout (codes [tokens][k] int8, then ds [tokens][k/32] half2), 16-byte aligned. Returns false and
/// launches nothing when the call is outside that domain; the caller then launches as before.
bool dense_decode_ranges_launch(const ProjectionRange* projections, int count, std::int32_t k,
                                std::int32_t tokens, const void* planes, std::size_t planes_bytes,
                                cudaStream_t stream);

// ---------------------------------------------------------------- T63: rmsnorm writes the planes

// norm_q8_enabled, kNormQ8MaxTokens, NormQ8Window, BoundPlanes and bound_planes: ggml_norm_q8.h.

/// out = rmsnorm(x) as ops::rmsnorm computes it, plus the q8_1 planes of out, when a window is
/// armed and the call is in the fused kernel's domain (BF16 rows of a width launch_rmsnorm runs
/// on the CTA or d2048 kernel, a multiple of 32, at most kNormQ8MaxTokens rows, and a planes
/// buffer that already fits, or can grow outside a graph capture; norm_q8_route). Disarms the
/// window either way.
/// Returns false without launching anything when it did not run; the caller runs ops::rmsnorm.
bool rmsnorm_q8(const sinfer::Tensor& x, const sinfer::Tensor& weight, float eps, bool unit_offset,
                sinfer::Tensor& out, cudaStream_t stream);

/// Bytes the fused norm's planes buffers of this engine hold (live and retired, every device). The
/// buffer grows in the pre-capture warm-up like ggml::scratch_for's, so ggml::scratch_bytes() adds
/// this for prepare_graphs to leave out of the graph figure, as it leaves out the scratch.
[[nodiscard]] std::size_t planes_bytes() noexcept;

// ---------------------------------------------------------------- launch counts

/// Fused launches the calling thread has made since it started: what the GPU test reads to see
/// that a switch setting really took the fused paths. Not read on the serve path.
struct LaunchCounts {
    std::uint64_t ranges = 0; // dense_decode_ranges_launch calls that launched
    std::uint64_t norms  = 0; // rmsnorm_q8 calls that launched
};
[[nodiscard]] LaunchCounts launch_counts() noexcept;

} // namespace surogate_fork::ggml_decode_fusion
