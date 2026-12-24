#pragma once

// One-token NVFP4 GEMV for the fused projections of generic shapes (ledger T46, serve roadmap R2).
//
// A generic NVFP4 shape (one outside the five registered geometries and the hidden-2560 family,
// is_nvfp4_generic_problem in csrc/src/serve/ops/linear/nvfp4/nvfp4_config.h) has no in-house A16
// ladder. Upstream's plain `linear` already sends it to the generic-K decode GEMV at one token
// (Nvfp4GemvKGeometry, `SUROGATE_NVFP4_GENERIC_GEMV`, on by default), but the three fused ops do
// not: linear_add (o and down projections with the residual add), attn_input_proj (one
// q|k|gate|v parent) and gdn_input_proj (one qkv|z parent) quantize the activation and run the
// W4A4 GEMM through nvfp4_cublaslt_gemm, which at 4096 rows and more takes the 256x128 CUTLASS
// tile (nvfp4_cutlass_tile_for): one token on a 256-row tile, a 4096-row weight on 32 CTAs
// (the tile's 128 side spans weight rows).
//
// SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED=1 sends those three ops, at exactly one token, through
// upstream's own GEMV kernel (nvfp4_gemv_kernel with the generic-K schedule) with two output
// forms: the residual add (upstream's Nvfp4AddResidualEpilogue, written in place) and up to four
// consecutive row segments, each into its own [rows, 1] output
// (surogate_fork/nvfp4_generic_gemv_outputs.cuh). The GEMV reads the BF16 activation as it is;
// the W4A4 route reads it quantized to NVFP4 with the weight's input divisor. The results
// therefore differ (the GEMV's are the A16 numerics `linear` already serves at one token), and
// the switch is off by default until it is measured on a card. Unset, 0 or any other value keeps
// upstream's route; `SUROGATE_NVFP4_GENERIC_GEMV=0` (upstream's switch for `linear`) also keeps it.
// Both are read once per process, as the engine's other routing switches are, so the workspace
// plan and every later dispatch (and a captured decode graph) agree on the route.
//
// Shapes served: every generic shape whose K the generic GEMV is instantiated for
// (nvfp4_generic_gemv_k: a whole number of 256-value phases and a K in
// SINFER_NVFP4_FOR_EACH_ACTIVATION_K; 2112 is not and stays on cuBLASLt). The five hidden-2560
// geometries (Nvfp4GemvOnlyProblem) are not served: they keep their own exact-geometry GEMVs, and an
// attention parent of that geometry split otherwise than 4096/1024 keeps upstream's W4A4 route.
// Wider rounds do not move.

#include "core/tensor.h"
#include "ops/linear/nvfp4/nvfp4_config.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace surogate_fork {

inline constexpr const char* kNvfp4GenericGemvFusedSwitch = "SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED";

/// The routing rule, with the two switches passed in (host-testable).
constexpr bool nvfp4_generic_gemv_fused_takes(std::int32_t output_rows, std::int32_t input_rows,
                                              std::int32_t tokens, bool fused_enabled,
                                              bool generic_gemv_enabled) {
    return tokens == 1 && fused_enabled && generic_gemv_enabled &&
           sinfer::ops::detail::is_nvfp4_generic_problem(output_rows, input_rows) &&
           !sinfer::ops::detail::is_nvfp4_gemv_only_problem(output_rows, input_rows) &&
           sinfer::ops::detail::nvfp4_generic_gemv_k(input_rows);
}

/// SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED=1 and SUROGATE_NVFP4_GENERIC_GEMV not "0..."
/// (upstream's own reading of its switch, nvfp4_dispatch.cpp generic_gemv_enabled). Read once.
inline bool nvfp4_generic_gemv_fused_enabled() {
    static const bool enabled = [] {
        const char* fused   = std::getenv(kNvfp4GenericGemvFusedSwitch);
        const char* generic = std::getenv("SUROGATE_NVFP4_GENERIC_GEMV");
        const bool generic_on = generic == nullptr || generic[0] != '0';
        return fused != nullptr && std::strcmp(fused, "1") == 0 && generic_on;
    }();
    return enabled;
}

/// Whether the fork GEMV serves this projection at this width.
inline bool nvfp4_generic_gemv_fused_serves(std::int32_t output_rows, std::int32_t input_rows,
                                            std::int32_t tokens) {
    return tokens == 1 && nvfp4_generic_gemv_fused_enabled() &&
           nvfp4_generic_gemv_fused_takes(output_rows, input_rows, tokens, true, true);
}

/// residual[n, 1] += W x for x [k, 1] BF16, written in place (one rounding to BF16, as the W4A4
/// route's beta = 1 GEMM). Throws unless nvfp4_generic_gemv_fused_takes holds for the weight.
void nvfp4_generic_gemv_add_residual(const sinfer::Tensor& x, const sinfer::Weight& weight,
                                     sinfer::Tensor& residual, cudaStream_t stream);

/// W x for x [k, 1] BF16, rows split in order into `count` (1..4) outputs [rows_i, 1] whose row
/// counts sum to weight.n. Throws on any other split.
void nvfp4_generic_gemv_segments(const sinfer::Tensor& x, const sinfer::Weight& weight,
                                 sinfer::Tensor* const* outputs, int count, cudaStream_t stream);

} // namespace surogate_fork
