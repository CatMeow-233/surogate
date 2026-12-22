#pragma once

// The fork's weight-once multi-column GGML K-quant decode (ledger T58). The routing policy and its
// switches are in ggml_decode_columns_policy.h; the kernels are in fork/native/serve/
// (ggml_columns_kernels.cuh, compiled by ggml_dense_columns.cu and ggml_swiglu_columns.cu).
//
// Upstream keeps one hook in each of two launchers, after the activation planes are quantised:
// run_dense (ggml_linear.cu: plain linears, linear_add, the attention projections that share one
// quantisation, the LM head) and swiglu_decode_launch (ggml_swiglu.cu). Each hook returns from the
// launcher when the call below returns true, and otherwise continues with upstream's routes.

#include "surogate_fork/ggml_decode_columns_policy.h"

#include "ops/linear/ggml/ggml_mmvq.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace surogate_fork {

/// out[rows, tokens] (+)= W . x for a Q4_K, Q5_K or Q6_K weight when the policy takes the call;
/// `codes` and `ds` are the q8_1 planes quantize_q8_1_planes_launch wrote for `tokens` columns.
/// Returns false, launching nothing, for any other type or when the policy declines. A one-column
/// call (tokens == 1) is handed to T82's ggml_decode_rows_linear (ggml_decode_rows.h), which also
/// returns false with its switch off.
bool ggml_decode_columns_linear(sinfer::ops::detail::ggml::GgmlType type, const void* blocks,
                                std::int32_t rows, std::int32_t k, const std::int8_t* codes,
                                const __half2* ds, std::int32_t tokens, __nv_bfloat16* out,
                                bool accumulate, cudaStream_t stream);

/// out[rows, tokens] = swiglu(gate . x, up . x), each projection rounded to BF16 first, as
/// swiglu_k_dual_kernel does, for a pair of K-quant weights when the policy takes the call.
/// Returns false, launching nothing, otherwise.
bool ggml_decode_columns_swiglu(sinfer::ops::detail::ggml::GgmlType gate_type, const void* gate,
                                sinfer::ops::detail::ggml::GgmlType up_type, const void* up,
                                std::int32_t rows, std::int32_t k, const std::int8_t* codes,
                                const __half2* ds, std::int32_t tokens, __nv_bfloat16* out,
                                cudaStream_t stream);

/// Launches the kernel that `kernel` names at exactly `columns` columns and `rows_per_block`,
/// whatever the environment says. For the column bench and tests; true when it launched.
bool ggml_decode_columns_linear_with(GgmlDecodeColumnsKernel kernel, std::int32_t rows_per_block,
                                     sinfer::ops::detail::ggml::GgmlType type, const void* blocks,
                                     std::int32_t rows, std::int32_t k, const std::int8_t* codes,
                                     const __half2* ds, std::int32_t columns, __nv_bfloat16* out,
                                     bool accumulate, cudaStream_t stream);

/// The SwiGLU counterpart of ggml_decode_columns_linear_with.
bool ggml_decode_columns_swiglu_with(GgmlDecodeColumnsKernel kernel, std::int32_t rows_per_block,
                                     sinfer::ops::detail::ggml::GgmlType gate_type, const void* gate,
                                     sinfer::ops::detail::ggml::GgmlType up_type, const void* up,
                                     std::int32_t rows, std::int32_t k, const std::int8_t* codes,
                                     const __half2* ds, std::int32_t columns, __nv_bfloat16* out,
                                     cudaStream_t stream);

/// Resident blocks per SM of one column kernel on the current device (cudaOccupancy...), for the
/// bench's grid-fill column; 0 when no such kernel exists. The SwiGLU form is for a homogeneous pair.
int ggml_decode_columns_blocks_per_sm(GgmlDecodeColumnsKernel kernel, std::int32_t rows_per_block,
                                      sinfer::ops::detail::ggml::GgmlType type, std::int32_t columns);
int ggml_decode_columns_swiglu_blocks_per_sm(GgmlDecodeColumnsKernel kernel,
                                             std::int32_t rows_per_block,
                                             sinfer::ops::detail::ggml::GgmlType type,
                                             std::int32_t columns);

} // namespace surogate_fork
