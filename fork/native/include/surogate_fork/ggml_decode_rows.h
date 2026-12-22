#pragma once

// One-column GGML K-quant decode in blocks of several weight rows (ledger T82). The switches and
// the block geometry are in ggml_decode_rows_policy.h; the kernels are in
// fork/native/serve/ggml_decode_rows.cu.
//
// No upstream file changes for this topic: upstream's run_dense (ggml_linear.cu) already calls
// T58's ggml_decode_columns_linear after quantising the activation planes, for every K-quant
// launch (plain linears, linear_add, the attention projections that share one quantisation,
// ggml_project_rows and the LM head), and that function hands a one-column call to
// ggml_decode_rows_linear below. T62's fused projection grid (ggml_decode_fusion.cu) takes the same
// policy for its one-column launches.

#include "surogate_fork/ggml_decode_rows_policy.h"

#include "ops/linear/ggml/ggml_mmvq.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace surogate_fork {

/// out[rows] (+)= W . x for one column of a Q4_K, Q5_K or Q6_K weight when the policy takes the
/// call; `codes` and `ds` are the q8_1 planes quantize_q8_1_planes_launch wrote for that column.
/// Returns false, launching nothing, for any other type, for tokens != 1, or when the switch is off.
bool ggml_decode_rows_linear(sinfer::ops::detail::ggml::GgmlType type, const void* blocks,
                             std::int32_t rows, std::int32_t k, const std::int8_t* codes,
                             const __half2* ds, std::int32_t tokens, __nv_bfloat16* out,
                             bool accumulate, cudaStream_t stream);

/// Launches the multi-row kernel at `rows_per_block` (2, 4 or 8) and `warps` (32 or 48) whatever
/// the environment says. For the column bench and tests; true when it launched.
bool ggml_decode_rows_linear_with(std::int32_t rows_per_block, std::int32_t warps,
                                  sinfer::ops::detail::ggml::GgmlType type, const void* blocks,
                                  std::int32_t rows, std::int32_t k, const std::int8_t* codes,
                                  const __half2* ds, __nv_bfloat16* out, bool accumulate,
                                  cudaStream_t stream);

/// Resident blocks an SM of that kernel on the current device (cudaOccupancy...), for the bench's
/// grid-fill column; 0 when no such kernel exists.
int ggml_decode_rows_blocks_per_sm(std::int32_t rows_per_block, std::int32_t warps,
                                   sinfer::ops::detail::ggml::GgmlType type);

} // namespace surogate_fork
