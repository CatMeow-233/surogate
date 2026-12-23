// Fork-owned (ledger T115). The entry point of the integer-grid dQ backward (fork/native/src/flash_intgrid),
// called by the attention backend flash_varlen_intgrid (fork/native/src/flash_intgrid/backend_flash_intgrid.cpp).
#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "surogate_fork/flash_intgrid.h"

namespace surogate_fork::flash_intgrid {

/// Arguments of one backward call: the tensors of attention_backward_flash_varlen
/// (csrc/src/runtime/attention/attention_kernels.h) plus the backend's scratch.
struct BackwardArgs {
    nv_bfloat16* dqkv = nullptr;
    const float* lse = nullptr;
    const nv_bfloat16* out = nullptr;
    const nv_bfloat16* dout = nullptr;
    const nv_bfloat16* qkv = nullptr;
    const std::int32_t* cu_seqlens = nullptr;
    std::int32_t* dq_accum = nullptr;  ///< Scratch::dq_accum; cleared by the dot_do_o kernel
    float* dsoftmax = nullptr;         ///< Scratch::dsoftmax
    float* row_scale = nullptr;        ///< Scratch::row_scale; every row the main kernel reads is written
    float* kv_bound = nullptr;         ///< Scratch::kv_bound; cleared here
    nv_bfloat16* dk_expanded = nullptr;  ///< GQA only, as upstream
    nv_bfloat16* dv_expanded = nullptr;
    int num_docs = 0;
    int max_seqlen = 0;
    int total_q = 0;
    int Hq = 0;
    int Hkv = 0;
    int Hs = 0;
    float softmax_scale = 0.0f;  ///< 0 = 1/sqrt(Hs)
    int window_size = 0;         ///< 0 = causal
};

/// Runs the backward on `stream` (fork/native/src/flash_intgrid/flash_intgrid_api.cu). Writes dQ, dK and dV
/// into dqkv like attention_backward_flash_varlen, including the GQA reduce into the K/V slots.
void backward(const BackwardArgs& args, cudaStream_t stream);

}  // namespace surogate_fork::flash_intgrid
