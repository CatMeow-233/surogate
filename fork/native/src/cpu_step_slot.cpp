// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Fork ledger T122: step_cpu_streaming's per-slot loop, prepared on the rank thread (surogate_fork/cpu_step_slot.h).
#include "surogate_fork/cpu_step_slot.h"

#include "surogate_fork/cpu_embed_split.h"
#include "surogate_fork/cpu_resident_state.h"
#include "surogate_fork/cpu_step_kernels.h"

#include <cstddef>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace surogate_fork::cpu_step_pipeline {

RangeFn prepare_fp32_range(const std::string& name,
                           const Tensor& master,
                           const Tensor& grad,
                           float* m,
                           float* v,
                           const Hyper& h) {
    // Element offsets into the same arrays (ledger T137 updates an embedding in row ranges; T122 passes [0, n)).
    std::byte* p = static_cast<std::byte*>(master.Data);
    const std::byte* g = static_cast<const std::byte*>(grad.Data);
    if (master.DType == ETensorDType::FP32 && grad.DType == ETensorDType::FP32) {
        return [=](std::size_t first, std::size_t n) {
            optimizers::cpu_adamw_step(reinterpret_cast<float*>(p) + first,
                                       reinterpret_cast<const float*>(g) + first,
                                       m + first,
                                       v + first,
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
        return [=](std::size_t first, std::size_t n) {
            optimizers::cpu_adamw_step_bf16(reinterpret_cast<float*>(p) + first,
                                            g + 2 * first,
                                            m + first,
                                            v + first,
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
        return [=](std::size_t first, std::size_t n) {
            optimizers::cpu_adamw_step_bf16_param(p + 2 * first,
                                                  g + 2 * first,
                                                  m + first,
                                                  v + first,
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

std::function<void()> prepare_fp32(const std::string& name,
                                   const Tensor& master,
                                   const Tensor& grad,
                                   float* m,
                                   float* v,
                                   std::size_t n,
                                   const Hyper& h) {
    return [range = prepare_fp32_range(name, master, grad, m, v, h), n] { range(0, n); };
}

namespace {

// Ledger T137: whether this slot's update is split into the rows of the next forward and the rest.
bool split_slot(const cpu_adamw_checkpoint::CpuAdamWCheckpoint& checkpoint, const Tensor& master) {
    if (!cpu_embed_split::enabled() || checkpoint.eight_bit() || master.Rank != 2) return false;
    if (master.Sizes[0] < 2 || master.Sizes[1] < 1 || !cpu_embed_split::declared(master.Data)) return false;
    if (!cpu_embed_split::loops_qualify()) {
        static const bool once = [] {
            std::fprintf(stderr,
                         "[surogate fork T137] SUROGATE_FORK_CPU_EMBED_SPLIT=1 is ignored: this build's baseline ISA "
                         "has a fused multiply-add, so upstream's AdamW loops need not give an element the same bits "
                         "in a call that starts elsewhere\n");
            return true;
        }();
        (void)once;
        return false;
    }
    return true;
}

}  // namespace

void step_resident(cpu_resident_state::Holder& holder,
                   const cpu_adamw_checkpoint::CpuAdamWCheckpoint& checkpoint,
                   optimizers::CPUAdamWState& state,
                   const std::function<Tensor&(const std::string&)>& master_of,
                   const std::function<const Tensor&(const std::string&)>& grad_of,
                   const Hyper& h,
                   const std::function<std::unique_ptr<cpu_resident_state::Device>()>& make_device,
                   void* main_stream) {
    namespace rs = cpu_resident_state;
    if (!rs::mode().enabled) return;
    std::vector<rs::StepSlot> slots;
    slots.reserve(checkpoint.slots().size());
    for (const auto& slot : checkpoint.slots())
        slots.push_back({slot.name, slot.offset, slot.n});
    const auto ref = [](const Tensor& t) {
        return rs::TensorRef{t.Data, static_cast<int>(t.DType), static_cast<std::size_t>(t.nelem())};
    };
    rs::StepInputs in;
    in.owner = &checkpoint;
    in.eight_bit = checkpoint.eight_bit();
    in.loops_qualify = cpu_adamw_simd_supported();
    in.slots = &slots;
    in.m = &state.m;
    in.v = &state.v;
    in.master_of = [&](const std::string& name) { return ref(master_of(name)); };
    in.grad_of = [&](const std::string& name) { return ref(grad_of(name)); };
    in.fp32_code = static_cast<int>(ETensorDType::FP32);
    in.bf16_code = static_cast<int>(ETensorDType::BF16);
    in.lr = h.learning_rate;
    in.beta1 = h.beta1;
    in.beta2 = h.beta2;
    in.step = h.t;
    in.eps = h.epsilon;
    in.weight_decay = h.weight_decay;
    in.grad_scale = h.grad_scale;
    rs::step(holder, in, make_device, main_stream);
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
    jobs.reserve(checkpoint.slots().size() + 1);
    std::size_t splits = 0;
    try {
        for (const auto& slot : checkpoint.slots()) {
            const std::string& name = slot.name;
            const std::size_t offset = slot.offset;
            // Ledger T138: a device kernel updates this slot (step_resident validated every slot first).
            if (cpu_resident_state::owns_slot(&checkpoint, name)) continue;
            Tensor& master = master_of(name);
            const Tensor& grad = grad_of(name);
            const auto n = static_cast<std::size_t>(master.nelem());
            if (n != slot.n) {
                throw std::logic_error("AdamW8BitOptimizer::step_cpu_streaming: " + name +
                                       " no longer matches its CPU AdamW slot");
            }
            if (split_slot(checkpoint, master)) {
                // Ledger T137: the same call over row ranges, as two jobs (surogate_fork/cpu_embed_split.h).
                auto split = std::make_shared<cpu_embed_split::Split>(
                    master.Data,
                    static_cast<std::size_t>(master.Sizes[0]),
                    static_cast<std::size_t>(master.Sizes[1]),
                    prepare_fp32_range(name, master, grad, state.m.data() + offset, state.v.data() + offset, h));
                for (auto& job : cpu_embed_split::make_jobs(split, consumption_rank(name)))
                    jobs.push_back(std::move(job));
                ++splits;
                continue;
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
    // Ledger T137: a switch that is on and split nothing in a pipeline's first step says why (once per reason).
    if (first && splits == 0 && cpu_embed_split::enabled()) {
        cpu_embed_split::say_once(cpu_embed_split::no_split_note(
            checkpoint.eight_bit(), cpu_embed_split::loops_qualify(), cpu_embed_split::any_declared()));
    }
    static bool split_logged = false;
    if (splits > 0 && !split_logged) {
        split_logged = true;
        std::fprintf(stderr,
                     "[surogate fork T137] embedding update split: the rows the next forward reads first, the rest "
                     "deferred into the next backward (SUROGATE_FORK_CPU_EMBED_SPLIT=1)\n");
    }
}

}  // namespace surogate_fork::cpu_step_pipeline
