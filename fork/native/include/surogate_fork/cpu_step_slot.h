// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Fork-owned (ledger T122). The loop of AdamW8BitOptimizer::step_cpu_streaming with each slot's call prepared on the
// rank thread and run by an UpdatePipeline (surogate_fork/cpu_step_pipeline.h has the design).
//
// start_step() visits the slots in slot order and, for each, makes upstream's calls in upstream's order: master_of
// (DslWeightManager::get_master), grad_of (DslGradStore::get_cpu_grad), the size check, then the kernel choice:
// CpuAdamWCheckpoint::prepare_8bit for the 8-bit state (T38; step_8bit is prepare_8bit()()), prepare_fp32 for the FP32
// moments, whose branches are upstream's (fork/patches/tests/native/test_cpu_step_overlap.py pins them against the
// loop in adamw_8bit_optimizer.cpp). A check that throws throws here, with upstream's message, after the slots before
// it ran on the calling thread, so the state and the exception are upstream's. Otherwise the prepared calls become
// jobs keyed by the master's storage and the pipeline starts. A master that ledger T137 splits (an untied embedding
// the weight manager declared, surogate_fork/cpu_embed_split.h) becomes two jobs of the same call over row ranges.
#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>

#include "runtime/optimizers/cpu_adamw.h"
#include "surogate_fork/cpu_adamw_checkpoint.h"
#include "surogate_fork/cpu_resident_state.h"
#include "surogate_fork/cpu_step_pipeline.h"
#include "utilities/tensor.h"

namespace surogate_fork::cpu_step_pipeline {

struct Hyper {
    float learning_rate = 0.f;
    float beta1 = 0.f;
    float beta2 = 0.f;
    int t = 1;
    float epsilon = 0.f;
    float weight_decay = 0.f;
    float grad_scale = 1.f;
};

// One slot's call over the elements [first, first + n) of its arrays (ledger T137; prepare_fp32 runs it over [0, n)).
using RangeFn = std::function<void(std::size_t first, std::size_t n)>;

// Upstream's FP32-moment branches for one slot, with element offsets into the master, the gradient and the
// moments: cpu_adamw_step (FP32 master and gradient), cpu_adamw_step_bf16 (FP32 master, BF16 gradient),
// cpu_adamw_step_bf16_param (BF16 master); any other combination throws upstream's error.
RangeFn prepare_fp32_range(const std::string& name,
                           const Tensor& master,
                           const Tensor& grad,
                           float* m,
                           float* v,
                           const Hyper& h);

// Upstream's FP32-moment branches for one slot: cpu_adamw_step (FP32 master and gradient), cpu_adamw_step_bf16 (FP32
// master, BF16 gradient), cpu_adamw_step_bf16_param (BF16 master); any other combination throws upstream's error.
std::function<void()> prepare_fp32(const std::string& name,
                                   const Tensor& master,
                                   const Tensor& grad,
                                   float* m,
                                   float* v,
                                   std::size_t n,
                                   const Hyper& h);

// Ledger T138 (surogate_fork/cpu_resident_state.h): before start_step(), the resident blocks' kernels. Reads the slots
// of `checkpoint`, the moments of `state` and the two lookups; `make_device` is cpu_resident_state::make_cuda_device in
// production. start_step() then leaves the slots cpu_resident_state::owns_slot() names out of the jobs.
void step_resident(cpu_resident_state::Holder& holder,
                   const cpu_adamw_checkpoint::CpuAdamWCheckpoint& checkpoint,
                   optimizers::CPUAdamWState& state,
                   const std::function<Tensor&(const std::string&)>& master_of,
                   const std::function<const Tensor&(const std::string&)>& grad_of,
                   const Hyper& h,
                   const std::function<std::unique_ptr<cpu_resident_state::Device>()>& make_device,
                   void* main_stream);

void start_step(UpdatePipeline& pipeline,
                cpu_adamw_checkpoint::CpuAdamWCheckpoint& checkpoint,
                optimizers::CPUAdamWState& state,
                const std::function<Tensor&(const std::string&)>& master_of,
                const std::function<const Tensor&(const std::string&)>& grad_of,
                const Hyper& h);

}  // namespace surogate_fork::cpu_step_pipeline
