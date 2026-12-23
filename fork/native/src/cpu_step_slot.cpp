// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Fork ledger T122: step_cpu_streaming's per-slot loop, prepared on the rank thread (surogate_fork/cpu_step_slot.h).
#include "surogate_fork/cpu_step_slot.h"

#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>

namespace surogate_fork::cpu_step_pipeline {

std::function<void()> prepare_fp32(const std::string& name,
                                   const Tensor& master,
                                   const Tensor& grad,
                                   float* m,
                                   float* v,
                                   std::size_t n,
                                   const Hyper& h) {
    void* p = master.Data;
    const void* g = grad.Data;
    if (master.DType == ETensorDType::FP32 && grad.DType == ETensorDType::FP32) {
        return [=] {
            optimizers::cpu_adamw_step(static_cast<float*>(p),
                                       static_cast<const float*>(g),
                                       m,
                                       v,
                                       n,
                                       h.learning_rate,
                                       h.beta1,
                                       h.beta2,
                                       h.t,
                                       h.epsilon,
                                       h.weight_decay,
                                       h.grad_scale);
        };
    } else if (master.DType == ETensorDType::FP32 && grad.DType == ETensorDType::BF16) {
        return [=] {
            optimizers::cpu_adamw_step_bf16(static_cast<float*>(p),
                                            g,
                                            m,
                                            v,
                                            n,
                                            h.learning_rate,
                                            h.beta1,
                                            h.beta2,
                                            h.t,
                                            h.epsilon,
                                            h.weight_decay,
                                            h.grad_scale);
        };
    } else if (master.DType == ETensorDType::BF16) {
        return [=] {
            optimizers::cpu_adamw_step_bf16_param(p,
                                                  g,
                                                  m,
                                                  v,
                                                  n,
                                                  h.learning_rate,
                                                  h.beta1,
                                                  h.beta2,
                                                  h.t,
                                                  h.epsilon,
                                                  h.weight_decay,
                                                  h.grad_scale);
        };
    }
    throw std::runtime_error("AdamW8BitOptimizer::step_cpu_streaming: unsupported dtype combination for " + name +
                             " (master=" + std::to_string(static_cast<int>(master.DType)) +
                             ", grad=" + std::to_string(static_cast<int>(grad.DType)) + ")");
}

void start_step(UpdatePipeline& pipeline,
                cpu_adamw_checkpoint::CpuAdamWCheckpoint& checkpoint,
                optimizers::CPUAdamWState& state,
                const std::function<Tensor&(const std::string&)>& master_of,
                const std::function<const Tensor&(const std::string&)>& grad_of,
                const Hyper& h) {
    // Earlier jobs must be done before their slots are prepared again (start() drains too).
    pipeline.drain();
    std::vector<Job> jobs;
    jobs.reserve(checkpoint.slots().size());
    try {
        for (const auto& slot : checkpoint.slots()) {
            const std::string& name = slot.name;
            const std::size_t offset = slot.offset;
            Tensor& master = master_of(name);
            const Tensor& grad = grad_of(name);
            const auto n = static_cast<std::size_t>(master.nelem());
            if (n != slot.n) {
                throw std::logic_error("AdamW8BitOptimizer::step_cpu_streaming: " + name +
                                       " no longer matches its CPU AdamW slot");
            }
            std::function<void()> run =
                checkpoint.eight_bit()
                    ? checkpoint.prepare_8bit(slot,
                                              master,
                                              grad,
                                              h.learning_rate,
                                              h.beta1,
                                              h.beta2,
                                              h.t,
                                              h.epsilon,
                                              h.weight_decay,
                                              h.grad_scale)
                    : prepare_fp32(name, master, grad, state.m.data() + offset, state.v.data() + offset, n, h);
            jobs.push_back(Job{master.Data, consumption_rank(name), std::move(run)});
        }
    } catch (...) {
        // Upstream's loop has updated every slot before the one that throws.
        for (auto& job : jobs)
            job.run();
        throw;
    }
    const bool first = pipeline.stats().starts == 0;
    const std::size_t count = jobs.size();
    pipeline.start(std::move(jobs));
    if (first) {
        std::fprintf(stderr,
                     "[surogate fork T122] CPU AdamW update pipelined into the next forward: %zu tensors on a worker "
                     "thread (SUROGATE_FORK_CPU_STEP_PIPELINE=1)\n",
                     count);
    }
}

}  // namespace surogate_fork::cpu_step_pipeline
