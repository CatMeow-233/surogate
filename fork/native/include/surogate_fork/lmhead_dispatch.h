// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// The pieces of fork ledger T107 that dispatch_fused_lm_head_loss and its backward
// (csrc/src/runtime/ops/fused_lm_head_loss.cpp) call with the executor's tensors. The decisions are in
// surogate_fork/lmhead_passes.h (no CUDA or tensor types there, so the host checks compile it as it is).

#pragma once

#include <cublasLt.h>
#include <cuda_runtime.h>

#include "surogate_fork/lmhead_passes.h"
#include "utilities/tensor.h"

namespace surogate_fork::lmhead {

/// Decides what a training forward leaves for its backward (sets res.held, res.gradient, res.gradient_dtype,
/// res.capture_id) and, for forward_grad, returns the [rows, C] gradient buffer in the dtype the backward's d_xF had
/// (Data null otherwise). `facts.dx_dtype_known` and `facts.outer_capture` are filled in here: forward_grad needs
/// `stream` to be capturing while `executor_capture` (CompiledExecutor::mCapturing, set while GraphExecutor captures
/// its own forward or backward graph) is false, i.e. train_step_graphed's full-step capture. Never allocates.
Tensor forward_gradient_buffer(ForwardFacts facts,
                               Resident& res,
                               long rows,
                               int C,
                               bool executor_capture,
                               cudaStream_t stream);

/// Takes what the forward left for this backward and decides (a forward gradient is copied only when this backward
/// runs in the capture the forward ran in); learns d_xF's dtype and, outside a capture, sizes the forward_grad buffer
/// for d_xF. With `held_out` null and a
/// forward_grad gradient to copy, copies it into d_xF (the caller then returns); a compacted backward passes
/// `held_out` and scatters the gradient rows itself.
BackwardPlan backward_plan_for(const Shape& shape,
                               bool distillation,
                               bool head_gradient,
                               bool dloss_is_one,
                               Tensor* d_xF,
                               cudaStream_t stream,
                               Resident* held_out = nullptr);

/// forward_grad: one chunk's backward as dispatch_fused_lm_head_loss_backward runs it with d_loss = 1, right after
/// the forward's cross-entropy of that chunk: the cross-entropy backward in place on `logits` (chunked kernel above
/// CROSS_ENTROPY_MAX_FUSED_SIZE, fused below, the forward's logsumexp), then grad rows [row0, row0 + rows) =
/// dlogits . W in BF16 (forward_grad never runs with the FP8 LM head, so the backward's lm_head_dx_matmul would
/// decline too).
void forward_grad_chunk(Tensor& logits,
                        Tensor* logsumexp,
                        const Tensor& targets,
                        long rows,
                        int V,
                        float fused_softcap,
                        Tensor& weight,
                        const Tensor& grad,
                        long row0,
                        int C,
                        cublasLtHandle_t handle,
                        Tensor& workspace,
                        cudaStream_t stream);

}  // namespace surogate_fork::lmhead
