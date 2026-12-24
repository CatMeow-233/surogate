// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Fork ledger T107 and T134: the executor-facing pieces of the LM-head logits reuse and forward_grad
// (surogate_fork/lmhead_dispatch.h). The decisions are in surogate_fork/lmhead_passes.h.

#include "surogate_fork/lmhead_dispatch.h"

#include <optional>
#include <stdexcept>
#include <string>

#include "kernels/kernels.h"
#include "runtime/executor/graph_executor_utils.h"
#include "utilities/dtype.h"
#include "utilities/utils.h"

namespace surogate_fork::lmhead {

namespace {

struct Capture {
    unsigned long long id = 0;  ///< the active capture `stream` records into, 0 when none
    bool any = false;           ///< any capture status but none (an invalidated capture must not allocate either)
};

Capture capture_of(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    unsigned long long id = 0;
    CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, &id));
    return {status == cudaStreamCaptureStatusActive ? id : 0, status != cudaStreamCaptureStatusNone};
}

}  // namespace

Tensor forward_gradient_buffer(ForwardFacts facts,
                               Resident& res,
                               long rows,
                               int C,
                               bool executor_capture,
                               cudaStream_t stream,
                               const Tensor* head_grad,
                               const void* grads,
                               int micro_step) {
    const int dtype = learned_dx_dtype(res.shape.logits);
    facts.dx_dtype_known = dtype >= 0;
    const unsigned long long capture = facts.mode == GradMode::ForwardGrad ? capture_of(stream).id : 0;
    facts.outer_capture = capture != 0 && !executor_capture;
    // T134: a trainable head takes its dW here only after its capture started micro-step 0 in the forward.
    const bool trainable = facts.head_trainable && head_grad && head_grad->Data;
    facts.head_dw_ready = facts.mode == GradMode::ForwardGrad && trainable && facts.outer_capture &&
                          head_dw_ready(head_dw_in_forward(), trainable, micro_step, early_started(grads, capture));
    ForwardAction action = forward_action(facts);
    Tensor grad{};
    if (action == ForwardAction::ForwardGrad) {
        grad = Tensor::empty(static_cast<ETensorDType>(dtype), {rows, static_cast<long>(C)});
        // Under a capture: never allocates (an eager backward did, prepare_forward_grad).
        grad.Data = static_cast<std::byte*>(gradient_buffer(res.shape.logits, grad.bytes(), /*capturing=*/true));
        if (!grad.Data) action = ForwardAction::HoldLogits;  // no buffer of that size yet: reuse only
    }
    res.held = action == ForwardAction::ForwardGrad  ? Held::Gradient
             : action == ForwardAction::HoldLogits   ? Held::LastLogits
                                                     : Held::Nothing;
    res.gradient = res.held == Held::Gradient ? grad.Data : nullptr;
    res.gradient_dtype = res.held == Held::Gradient ? dtype : -1;
    res.capture_id = res.held == Held::Gradient ? capture : 0;
    if (res.held != Held::Gradient) grad.Data = nullptr;
    res.weight_grad = res.held == Held::Gradient && facts.head_dw_ready ? head_grad->Data : nullptr;  // T134
    res.weight_grad_accumulate = res.weight_grad ? forward_dw_accumulate(micro_step, 0) : false;
    if (res.weight_grad) note_head_dw();
    return grad;
}

BackwardPlan backward_plan_for(const Shape& shape,
                               bool distillation,
                               bool head_gradient,
                               bool dloss_is_one,
                               Tensor* d_xF,
                               cudaStream_t stream,
                               Resident* held_out,
                               const void* d_weight,
                               bool d_weight_accumulate) {
    const Resident held = take(shape);
    BackwardFacts facts;
    facts.distillation = distillation;
    facts.head_gradient = head_gradient;
    facts.dloss_is_one = dloss_is_one;
    facts.has_dx = d_xF != nullptr;
    facts.dx_dtype = d_xF ? static_cast<int>(d_xF->DType) : -1;
    const Capture capture = capture_of(stream);
    facts.capture_id = capture.id;
    facts.d_weight = d_weight;
    facts.d_weight_accumulate = d_weight_accumulate;
    if (d_xF) {
        learn_dx_dtype(shape.logits, facts.dx_dtype);
        prepare_forward_grad(shape.logits, d_xF->bytes(), capture.any);
    }
    const BackwardPlan plan = backward_plan(facts, held);
    if (plan.fatal) throw std::logic_error(std::string("SUROGATE_FORK_LMHEAD_HEAD_DW=1: ") + plan.fatal);
    note_backward(plan, held);
    if (held_out) {
        *held_out = held;
    } else if (plan.copy_gradient && d_xF) {
        CUDA_CHECK(cudaMemcpyAsync(d_xF->Data, held.gradient, d_xF->bytes(), cudaMemcpyDeviceToDevice, stream));
    }
    return plan;
}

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
                        cudaStream_t stream) {
    const Tensor unit_dloss = Tensor::empty(ETensorDType::FP32, {rows});  // Data null: the kernels read 1.0f
    if (V > CROSS_ENTROPY_MAX_FUSED_SIZE) {
        chunked_cross_entropy_backward(logits, logits, logsumexp, unit_dloss, targets, static_cast<int>(rows), V, V,
                                       fused_softcap, stream);
    } else {
        fused_cross_entropy_backward(logits, logits, logsumexp, unit_dloss, targets, static_cast<int>(rows), V, V,
                                     fused_softcap, stream);
    }
    Tensor slice = grad;
    slice.Data = grad.Data + static_cast<std::size_t>(row0) * get_dtype_size(grad.DType) * static_cast<std::size_t>(C);
    slice.Sizes[0] = rows;
    matmul(slice, weight, logits, std::nullopt, nullptr, nullptr, handle, workspace, C, static_cast<int>(rows), V,
           dsl::swap_transpose(EMMTranspose::NN), false, stream);
}

void forward_weight_grad_chunk(const Resident& res,
                               const Tensor& head_grad,
                               const Tensor& xF_rows,
                               const Tensor& dlogits,
                               int chunk,
                               long rows,
                               int V,
                               int C,
                               cublasLtHandle_t handle,
                               Tensor& workspace,
                               cudaStream_t stream) {
    Tensor d_weight = head_grad;
    const bool accumulate = res.weight_grad_accumulate || chunk != 0;  // forward_dw_accumulate(micro_step, chunk)
    matmul(d_weight, xF_rows, dlogits, std::nullopt, nullptr, nullptr, handle, workspace, C, V, static_cast<int>(rows),
           dsl::swap_transpose(EMMTranspose::TN), accumulate, stream);
}

bool start_micro_step_early(const void* grads,
                            int micro_step,
                            bool training_forward,
                            bool streaming_grads,
                            bool offloading_grads,
                            int world_size,
                            bool lora_only,
                            cudaStream_t stream) {
    // Read on every forward request, so a bad value of the switch throws at the first forward.
    const bool enabled = head_dw_in_forward();
    if (!enabled || micro_step != 0) return false;
    const Capture capture = capture_of(stream);
    if (capture.id == 0) return false;
    EarlyStartFacts f;
    f.enabled = enabled;
    f.outer_capture = true;  // the request level: GraphExecutor's own forward graph begins inside execute_forward
    f.micro_step = micro_step;
    f.training_forward = training_forward;
    f.streaming_grads = streaming_grads;
    f.offloading_grads = offloading_grads;
    f.world_size = world_size;
    f.lora_only = lora_only;
    if (!start_micro_step_in_forward(f)) return false;
    note_early_start(grads, capture.id);
    return true;
}

bool micro_step_started_early(const void* grads, int micro_step, cudaStream_t stream) {
    if (micro_step != 0 || !head_dw_in_forward()) return false;
    return take_early_start(grads, capture_of(stream).id);
}

}  // namespace surogate_fork::lmhead
