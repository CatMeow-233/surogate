// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// CPU-only checks of fork ledgers T121 (resident block gradients), T122 (layer-pipelined CPU update) and T123 (norms
// taken during the last backward). Built and run by fork/patches/tests/native/test_cpu_step_overlap.py with the host
// compiler from the production sources: upstream's csrc/src/runtime/optimizers/cpu_adamw.cpp (the AdamW loops and
// cpu_gradient_norm_squared), fork/native/src/cpu_step_kernels.cpp (T14/T15) and cpu_adamw8bit.cpp (T38) with their
// own flags, cpu_adamw_checkpoint.cpp (T21's layout and the 8-bit step), cpu_step_pipeline.cpp, cpu_step_slot.cpp and
// cpu_norm_partials.cpp, plus what they link (utilities/tensor.cpp, dtype.cpp, utils.cpp, safetensors.cpp and the
// stubs). No GPU is used. Each check prints "ok <name>" or "FAIL <name>: <why>"; the exit status is the number of
// failures.
//
// The serial reference of T122 is upstream's per-slot loop of AdamW8BitOptimizer::step_cpu_streaming, copied below
// (reference_step); the Python test pins it, statement by statement, against adamw_8bit_optimizer.cpp.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <cuda_bf16.h>
#include <omp.h>
#include <sched.h>

#include "runtime/optimizers/cpu_adamw.h"
#include "surogate_fork/cpu_adamw_checkpoint.h"
#include "surogate_fork/cpu_embed_split.h"
#include "surogate_fork/cpu_grad_resident.h"
#include "surogate_fork/cpu_norm_partials.h"
#include "surogate_fork/cpu_step_kernels.h"
#include "surogate_fork/cpu_step_pipeline.h"
#include "surogate_fork/cpu_step_slot.h"
#include "surogate_fork/omp_team.h"
#include "utilities/tensor.h"
#include "utilities/tensor_container.h"

namespace ck = surogate_fork::cpu_adamw_checkpoint;
namespace pl = surogate_fork::cpu_step_pipeline;
namespace np = surogate_fork::cpu_norm_partials;
namespace rg = surogate_fork::cpu_grad_resident;
namespace es = surogate_fork::cpu_embed_split;

namespace {

int g_failures = 0;

void report(const char* name, bool ok, const std::string& why = {}) {
    if (ok) {
        std::printf("ok %s\n", name);
    } else {
        std::printf("FAIL %s: %s\n", name, why.c_str());
        ++g_failures;
    }
    std::fflush(stdout);
}

void check(const char* name, const std::function<std::string()>& body) {
    // CPU_STEP_OVERLAP_ONLY=<part of a name>: run only the checks whose name contains it (for a quick rerun by hand;
    // the Python test never sets it).
    static const char* only = std::getenv("CPU_STEP_OVERLAP_ONLY");
    if (only != nullptr && *only != '\0' && std::strstr(name, only) == nullptr) return;
    try {
        const std::string why = body();
        report(name, why.empty(), why);
    } catch (const std::exception& e) {
        report(name, false, std::string("threw: ") + e.what());
    }
}

std::uint16_t f2bf_bits(float f) {
    const __nv_bfloat16 b = static_cast<__nv_bfloat16>(f);  // cuda_bf16.hpp's host conversion
    std::uint16_t u;
    std::memcpy(&u, &b, 2);
    return u;
}

float bf_bits2f(std::uint16_t u) {
    std::uint32_t w = static_cast<std::uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &w, 4);
    return f;
}

// ---------------------------------------------------------------------------------------------------------------
// A synthetic model: masters and host gradients by name, in DslParamStore's sorted name order.

struct Buffer {
    std::vector<std::byte> bytes;
    Tensor tensor;
    Buffer(ETensorDType dtype, std::vector<long> shape) {
        long n = 1;
        for (long d : shape)
            n *= d;
        bytes.assign(static_cast<std::size_t>(n) * get_dtype_size(dtype), std::byte{0});
        tensor = Tensor::from_pointer(bytes.data(), -1, dtype, shape);
    }
};

void fill_random(Buffer& b, std::mt19937& rng, float scale, bool specials) {
    std::normal_distribution<float> dist(0.0f, scale);
    const std::size_t n = static_cast<std::size_t>(b.tensor.nelem());
    for (std::size_t i = 0; i < n; ++i) {
        float v = dist(rng);
        if (specials) {
            switch (i % 997) {
                case 3: v = INFINITY; break;
                case 5: v = -INFINITY; break;
                case 7: v = NAN; break;
                case 11: v = 1e-41f; break;  // FP32 subnormal, a BF16 subnormal after rounding
                case 13: v = -0.0f; break;
                default: break;
            }
        }
        if (b.tensor.DType == ETensorDType::FP32) {
            reinterpret_cast<float*>(b.bytes.data())[i] = v;
        } else {
            const std::uint16_t u = f2bf_bits(v);
            std::memcpy(b.bytes.data() + 2 * i, &u, 2);
        }
    }
}

struct Model {
    std::vector<std::string> names;                         // param_names(): sorted, with a tied alias
    std::map<std::string, std::shared_ptr<Buffer>> master;  // alias shares the embedding's
    std::map<std::string, std::shared_ptr<Buffer>> grad;
    std::unordered_map<std::string, Tensor> grads_map;

    Model(int layers, long hidden, ETensorDType master_dtype, ETensorDType grad_dtype, bool tied, unsigned seed) {
        std::mt19937 rng(seed);
        auto add = [&](const std::string& name, std::vector<long> shape) {
            master[name] = std::make_shared<Buffer>(master_dtype, shape);
            grad[name] = std::make_shared<Buffer>(grad_dtype, shape);
            fill_random(*master[name], rng, 0.05f, false);
            fill_random(*grad[name], rng, 1.0f, true);
        };
        add("embedding", {300, hidden});
        for (int l = 0; l < layers; ++l) {
            const std::string p = "blocks[" + std::to_string(l) + "].";
            add(p + "attn_qkv_weight", {3 * hidden, hidden});
            add(p + "mlp_down_weight", {hidden, 2 * hidden});
            add(p + "ln1_weight", {hidden});
        }
        add("final_norm", {hidden});
        if (tied) {
            master["lm_head"] = master["embedding"];
            grad["lm_head"] = grad["embedding"];
        } else {
            add("lm_head", {300, hidden});
        }
        for (const auto& [name, b] : master)
            names.push_back(name);  // std::map: sorted like DslParamStore
        for (const auto& [name, g] : grad)
            grads_map.emplace(name, g->tensor);
    }
    Tensor& master_of(const std::string& name) {
        return master.at(name)->tensor;
    }
    const Tensor& grad_of(const std::string& name) const {
        return grad.at(name)->tensor;
    }
    std::vector<ck::Param> params() {
        std::vector<ck::Param> p;
        for (const auto& name : names)
            p.push_back({name, &master.at(name)->tensor});
        return p;
    }
    std::vector<std::byte> snapshot() const {
        std::vector<std::byte> out;
        std::vector<const Buffer*> seen;
        for (const auto& name : names) {
            const Buffer* b = master.at(name).get();
            bool dup = false;
            for (auto* s : seen)
                dup = dup || s == b;
            if (dup) continue;
            seen.push_back(b);
            out.insert(out.end(), b->bytes.begin(), b->bytes.end());
        }
        return out;
    }
    // A deep copy (the alias stays an alias).
    std::unique_ptr<Model> clone() const {
        auto m = std::unique_ptr<Model>(new Model());
        m->names = names;
        std::map<const Buffer*, std::shared_ptr<Buffer>> copied;
        auto copy = [&](const std::shared_ptr<Buffer>& b) {
            auto it = copied.find(b.get());
            if (it != copied.end()) return it->second;
            auto c = std::make_shared<Buffer>(*b);
            c->tensor.Data = c->bytes.data();
            copied[b.get()] = c;
            return c;
        };
        for (const auto& [name, b] : master)
            m->master[name] = copy(b);
        for (const auto& [name, g] : grad)
            m->grad[name] = copy(g);
        for (const auto& [name, g] : m->grad)
            m->grads_map.emplace(name, g->tensor);
        return m;
    }

private:
    Model() = default;
};

// Upstream's per-slot loop of AdamW8BitOptimizer::step_cpu_streaming (adamw_8bit_optimizer.cpp, "5. Per-parameter CPU
// optimizer step"), with model.mWeightManager->get_master and model.mGrads->get_cpu_grad as callables.
void reference_step(ck::CpuAdamWCheckpoint& checkpoint,
                    optimizers::CPUAdamWState& cpu_state,
                    const std::function<Tensor&(const std::string&)>& get_master,
                    const std::function<const Tensor&(const std::string&)>& get_cpu_grad,
                    float learning_rate,
                    float beta_1,
                    float beta_2,
                    int t,
                    float epsilon,
                    float weight_decay,
                    float grad_scale) {
    using namespace optimizers;
    for (const auto& slot : checkpoint.slots()) {
        const std::string& name = slot.name;
        const std::size_t offset = slot.offset;
        Tensor& master = get_master(name);
        const Tensor& grad = get_cpu_grad(name);
        const auto n = static_cast<std::size_t>(master.nelem());
        if (n != slot.n) {
            throw std::logic_error("AdamW8BitOptimizer::step_cpu_streaming: " + name +
                                   " no longer matches its CPU AdamW slot");
        }
        if (checkpoint.eight_bit()) {
            checkpoint
                .step_8bit(slot, master, grad, learning_rate, beta_1, beta_2, t, epsilon, weight_decay, grad_scale);
            continue;
        }

        if (master.DType == ETensorDType::FP32 && grad.DType == ETensorDType::FP32) {
            cpu_adamw_step(master.get<float>(),
                           grad.get<float>(),
                           cpu_state.m.data() + offset,
                           cpu_state.v.data() + offset,
                           n,
                           learning_rate,
                           beta_1,
                           beta_2,
                           t,
                           epsilon,
                           weight_decay,
                           grad_scale);
        } else if (master.DType == ETensorDType::FP32 && grad.DType == ETensorDType::BF16) {
            cpu_adamw_step_bf16(master.get<float>(),
                                grad.Data,
                                cpu_state.m.data() + offset,
                                cpu_state.v.data() + offset,
                                n,
                                learning_rate,
                                beta_1,
                                beta_2,
                                t,
                                epsilon,
                                weight_decay,
                                grad_scale);
        } else if (master.DType == ETensorDType::BF16) {
            cpu_adamw_step_bf16_param(master.Data,
                                      grad.Data,
                                      cpu_state.m.data() + offset,
                                      cpu_state.v.data() + offset,
                                      n,
                                      learning_rate,
                                      beta_1,
                                      beta_2,
                                      t,
                                      epsilon,
                                      weight_decay,
                                      grad_scale);
        } else {
            throw std::runtime_error("AdamW8BitOptimizer::step_cpu_streaming: unsupported dtype combination for " +
                                     name + " (master=" + std::to_string(static_cast<int>(master.DType)) +
                                     ", grad=" + std::to_string(static_cast<int>(grad.DType)) + ")");
        }
    }
}

std::vector<std::byte> moments(ck::CpuAdamWCheckpoint& checkpoint) {
    // Through T21's containers, as a checkpoint save reads them (they wait for a pipelined update first).
    std::vector<std::byte> out;
    for (ITensorContainer* c : {static_cast<ITensorContainer*>(checkpoint.momentum()),
                                static_cast<ITensorContainer*>(checkpoint.variance())}) {
        c->iterate_tensors([&](std::string, const TensorShard& t) {
            const auto* p = reinterpret_cast<const std::byte*>(t.Data);
            out.insert(out.end(), p, p + t.bytes());
        });
    }
    return out;
}

struct Run {
    std::unique_ptr<Model> model;
    optimizers::CPUAdamWState state;
    ck::CpuAdamWCheckpoint checkpoint;
};

pl::Hyper hyper_for(int step) {
    return {1e-3f * (1.0f + 0.1f * step), 0.9f, 0.999f, step, 1e-8f, 0.1f, 0.37f + 0.01f * step};
}

// Hidden size of compare_pipelined's model: its qkv (3 x 192 x 192) and down (192 x 384) slots are above
// kOmpMinParallelElems, so their AdamW loops get a team; the embedding and lm_head (300 x 192) and the norms stay below.
constexpr long kPipelinedHidden = 192;
static_assert(3 * kPipelinedHidden * kPipelinedHidden > static_cast<long>(surogate_fork::kOmpMinParallelElems) &&
                  300 * kPipelinedHidden < static_cast<long>(surogate_fork::kOmpMinParallelElems),
              "compare_pipelined mixes slots with and without a team");

// Steps `steps` times serially and pipelined; after every pipelined start a reader thread reads the masters in the
// next forward's order through wait_master, and compares each with the serial bytes as soon as its wait returns.
// `worker_threads` > 0 sets the worker thread's OpenMP thread count (omp_set_num_threads inside a job: the worker is a
// std::thread and keeps OMP_NUM_THREADS otherwise) and requires a large slot to get a team of at most that many
// threads, and of more than one whenever the worker's share can be: min(asked, CPUs in its mask / 2) >= 2, because
// OmpTeam divides the mask by its sharers and this thread, which ran the reference step's regions, may be one.
std::string compare_pipelined(ETensorDType master_dtype,
                              ETensorDType grad_dtype,
                              bool tied,
                              ck::Codec codec,
                              int steps,
                              bool reader,
                              int worker_threads = 0) {
    Model base(4, kPipelinedHidden, master_dtype, grad_dtype, tied, 1234);
    Run serial{base.clone(), {}, {}};
    Run piped{base.clone(), {}, {}};
    serial.checkpoint.initialize(serial.state, serial.model->params(), codec);
    piped.checkpoint.initialize(piped.state, piped.model->params(), codec);
    pl::UpdatePipeline pipeline(&piped);
    if (worker_threads > 0) {
        static int setup_master = 0;
        int team = 0;
        int mask_cpus = 0;
        std::vector<pl::Job> setup;
        setup.push_back({&setup_master, 0, [&] {
                             omp_set_num_threads(worker_threads);
                             cpu_set_t mask;
                             CPU_ZERO(&mask);
                             if (sched_getaffinity(0, sizeof(mask), &mask) == 0) mask_cpus = CPU_COUNT(&mask);
                             const surogate_fork::OmpTeam t(3 * kPipelinedHidden * kPipelinedHidden);
                             team = t.threads;
                         }});
        pipeline.start(std::move(setup));
        pipeline.drain();
        // OmpTeam gives the worker the CPUs of its mask divided by its sharers, and this thread, which ran the
        // reference step's regions shortly before, may count as one: the share is at least mask_cpus / 2. A team of
        // two or more is required only when that share and the ask both allow it (4 CPUs or more for any ask > 1);
        // with 2 or 3 CPUs the team may be 1 or more, never more than asked.
        const int floor_share = std::min(worker_threads, mask_cpus / 2);
        if (team < 1 || team > worker_threads || (floor_share >= 2 && team < 2)) {
            return "the worker's team for a qkv slot has " + std::to_string(team) + " threads with " +
                   std::to_string(worker_threads) + " asked and " + std::to_string(mask_cpus) + " CPUs in its mask";
        }
    }
    for (int s = 1; s <= steps; ++s) {
        const pl::Hyper h = hyper_for(s);
        reference_step(
            serial.checkpoint,
            serial.state,
            [&](const std::string& n) -> Tensor& { return serial.model->master_of(n); },
            [&](const std::string& n) -> const Tensor& { return serial.model->grad_of(n); },
            h.learning_rate,
            h.beta1,
            h.beta2,
            h.t,
            h.epsilon,
            h.weight_decay,
            h.grad_scale);
        pl::start_step(
            pipeline,
            piped.checkpoint,
            piped.state,
            [&](const std::string& n) -> Tensor& { return piped.model->master_of(n); },
            [&](const std::string& n) -> const Tensor& { return piped.model->grad_of(n); },
            h);
        std::string why;
        if (reader) {
            // embedding, blocks[0..], final_norm, lm_head: what the next forward gathers, in its order
            std::vector<std::string> order = {"embedding"};
            for (int l = 0; l < 4; ++l)
                for (const char* p : {"attn_qkv_weight", "ln1_weight", "mlp_down_weight"})
                    order.push_back("blocks[" + std::to_string(l) + "]." + p);
            order.push_back("final_norm");
            order.push_back("lm_head");
            std::thread rank([&] {
                for (const auto& n : order) {
                    const Buffer* b = piped.model->master.at(n).get();
                    pl::wait_master(b->tensor.Data);
                    if (std::memcmp(b->bytes.data(), serial.model->master.at(n)->bytes.data(), b->bytes.size()) != 0) {
                        why = "step " + std::to_string(s) + ": " + n + " differs right after its wait";
                        return;
                    }
                }
            });
            rank.join();
            if (!why.empty()) return why;
        }
        // A checkpoint save: T21's containers wait for the update.
        if (moments(piped.checkpoint) != moments(serial.checkpoint)) return "step " + std::to_string(s) + ": moments";
        if (piped.model->snapshot() != serial.model->snapshot()) return "step " + std::to_string(s) + ": masters";
        if (pl::pending_masters() != 0) return "masters still pending after the save";
    }
    return {};
}


// ---------------------------------------------------------------------------------------------------------------
// T137: the split embedding update against upstream's loop.

// The ids a forward reads: duplicates, ids outside [0, rows) and, for a few steps, none.
std::vector<std::int32_t> forward_ids(std::mt19937& rng, std::size_t n, int rows) {
    std::uniform_int_distribution<int> pick(-3, rows + 2);
    std::vector<std::int32_t> ids(n);
    for (auto& id : ids)
        id = pick(rng);
    for (std::size_t i = 0; i + 7 < n; i += 7)
        ids[i + 7] = ids[i];  // repeated tokens
    return ids;
}

enum class SplitScenario {
    kForward,       // the forward posts its ids, waits for the rows, then the backward starts and the copy waits
    kNoForward,     // nothing posts (an eval or a checkpoint first): a full wait
    kLatePost,      // the rest ran before the forward posted: the post is refused
    kErrorInSlot,   // a later slot throws while it is prepared: the split slot is updated on the rank thread
};

// Steps serially (upstream's loop) and pipelined with the embedding declared, so that start_step splits it. After
// each start, a reader on another thread plays the next forward: it posts ids, waits for the rows job only and
// compares the rows of those ids with the serial bytes right away, then waits for the other masters in forward
// order; then the backward starts (drain_for_micro_step(0)), the embedding gradient copy waits (drain_all), and
// masters, moments and the norm inputs are compared bit for bit.
std::string compare_split(ETensorDType master_dtype, ETensorDType grad_dtype, SplitScenario scenario, int steps) {
    Model base(4, 64, master_dtype, grad_dtype, /*tied=*/false, 4321);
    Run serial{base.clone(), {}, {}};
    Run piped{base.clone(), {}, {}};
    serial.checkpoint.initialize(serial.state, serial.model->params(), ck::Codec::kFp32);
    piped.checkpoint.initialize(piped.state, piped.model->params(), ck::Codec::kFp32);
    const Buffer* emb = piped.model->master.at("embedding").get();
    const Buffer* emb_serial = serial.model->master.at("embedding").get();
    const int rows = static_cast<int>(emb->tensor.Sizes[0]);
    const std::size_t row_bytes = emb->bytes.size() / static_cast<std::size_t>(rows);
    es::declare(emb->tensor.Data);
    pl::UpdatePipeline pipeline(&piped);
    std::mt19937 rng(99);
    for (int s = 1; s <= steps; ++s) {
        const pl::Hyper h = hyper_for(s);
        reference_step(
            serial.checkpoint,
            serial.state,
            [&](const std::string& n) -> Tensor& { return serial.model->master_of(n); },
            [&](const std::string& n) -> const Tensor& { return serial.model->grad_of(n); },
            h.learning_rate,
            h.beta1,
            h.beta2,
            h.t,
            h.epsilon,
            h.weight_decay,
            h.grad_scale);
        if (scenario == SplitScenario::kErrorInSlot) {
            // final_norm's gradient has the wrong size for its slot: upstream throws there after the slots before it
            Buffer wrong(grad_dtype, {5});
            bool thrown = false;
            try {
                pl::start_step(
                    pipeline,
                    piped.checkpoint,
                    piped.state,
                    [&](const std::string& n) -> Tensor& {
                        return n == "final_norm" ? wrong.tensor : piped.model->master_of(n);
                    },
                    [&](const std::string& n) -> const Tensor& { return piped.model->grad_of(n); },
                    h);
            } catch (const std::logic_error&) {
                thrown = true;
            }
            if (!thrown) return "step " + std::to_string(s) + ": no error";
            // finish upstream's loop past the bad slot by hand on both sides, so the next step compares again
            if (es::registered(emb->tensor.Data)) return "the split stays registered after the error";
            if (std::memcmp(emb->bytes.data(), emb_serial->bytes.data(), emb->bytes.size()) != 0)
                return "step " + std::to_string(s) + ": embedding after the error";
            return {};
        }
        pl::start_step(
            pipeline,
            piped.checkpoint,
            piped.state,
            [&](const std::string& n) -> Tensor& { return piped.model->master_of(n); },
            [&](const std::string& n) -> const Tensor& { return piped.model->grad_of(n); },
            h);
        if (!es::registered(emb->tensor.Data)) return "step " + std::to_string(s) + ": the embedding was not split";
        const std::vector<std::int32_t> ids = forward_ids(rng, 120, rows);
        std::string why;
        std::thread rank([&] {
            if (scenario == SplitScenario::kForward) {
                if (!es::post_ids(emb->tensor.Data, ids.data(), ids.size())) {
                    why = "the forward's post was refused";
                    return;
                }
                pl::wait_master_but_deferred(emb->tensor.Data);
                for (std::int32_t id : ids) {
                    if (id < 0 || id >= rows) continue;
                    const std::size_t off = static_cast<std::size_t>(id) * row_bytes;
                    if (std::memcmp(emb->bytes.data() + off, emb_serial->bytes.data() + off, row_bytes) != 0) {
                        why = "row " + std::to_string(id) + " differs right after the rows wait";
                        return;
                    }
                }
            } else if (scenario == SplitScenario::kNoForward) {
                pl::wait_master(emb->tensor.Data);
                if (std::memcmp(emb->bytes.data(), emb_serial->bytes.data(), emb->bytes.size()) != 0) {
                    why = "the embedding differs after a full wait";
                    return;
                }
            } else {
                pl::drain_all();
                if (es::post_ids(emb->tensor.Data, ids.data(), ids.size())) {
                    why = "a post after the rest ran was accepted";
                    return;
                }
            }
            for (int l = 0; l < 4; ++l)
                for (const char* p : {"attn_qkv_weight", "ln1_weight", "mlp_down_weight"})
                    pl::wait_master(piped.model->master_of("blocks[" + std::to_string(l) + "]." + p).Data);
            pl::drain_for_micro_step(0);  // the next backward starts: the remainder may still run
            pl::drain_all();              // its embedding gradient copy (offload_non_block_grads)
        });
        rank.join();
        if (!why.empty()) return "step " + std::to_string(s) + ": " + why;
        if (moments(piped.checkpoint) != moments(serial.checkpoint)) return "step " + std::to_string(s) + ": moments";
        if (piped.model->snapshot() != serial.model->snapshot()) return "step " + std::to_string(s) + ": masters";
        if (pl::pending_masters() != 0) return "masters still pending after the copy";
        if (es::registered(emb->tensor.Data)) return "the split stays registered after its rest ran";
    }
    return {};
}

}  // namespace

int run_checks();

int main() {
    try {
        return run_checks();
    } catch (const std::exception& e) {
        report("setup", false, std::string("threw: ") + e.what());
        return g_failures;
    }
}

int run_checks() {
    // T137's switch is read once per process; only masters a test declares are split, and those tests run last.
    setenv(es::kEnv, "1", 1);
    // ----------------------------------------------------------------------------------------------- T121
    check("resident_switch_parses_and_refuses_junk", [] {
        if (rg::parse_mode(nullptr).enabled || rg::parse_mode("").enabled || rg::parse_mode("0").enabled)
            return std::string("unset, empty or 0 is on");
        if (!rg::parse_mode("auto").enabled || rg::parse_mode("auto").max_layers != std::numeric_limits<int>::max())
            return std::string("auto");
        if (rg::parse_mode("12").max_layers != 12) return std::string("12");
        for (const char* bad : {"yes", "-1", "1x", "on"}) {
            try {
                (void)rg::parse_mode(bad);
                return std::string("accepted ") + bad;
            } catch (const std::invalid_argument& e) {
                if (std::string(e.what()).find(rg::kEnv) == std::string::npos) return std::string("no variable name");
            }
        }
        if (rg::parse_margin_mib(nullptr) != rg::kDefaultMarginMiB || rg::parse_margin_mib("512") != 512)
            return std::string("margin");
        return std::string();
    });

    check("resident_plan_takes_layers_in_order_while_they_fit", [] {
        const std::vector<std::size_t> bytes = {100, 100, 100, 100};
        auto plan = rg::plan_layers(bytes, {true, true, true, true}, 1000, 650, 99);
        if (plan != std::vector<int>({0, 1, 2})) return std::string("budget 350 -> 3 layers");
        plan = rg::plan_layers(bytes, {true, false, true, true}, 1000, 650, 99);
        if (plan != std::vector<int>({0, 2, 3})) return std::string("ineligible layer skipped");
        plan = rg::plan_layers(bytes, {true, true, true, true}, 1000, 0, 2);
        if (plan != std::vector<int>({0, 1})) return std::string("max_layers");
        plan = rg::plan_layers(bytes, {true, true, true, true}, 500, 600, 99);
        if (!plan.empty()) return std::string("free below the margin");
        plan = rg::plan_layers({100, 350, 50}, {true, true, true}, 400, 0, 99);
        if (plan != std::vector<int>({0})) return std::string("the first layer that does not fit ends the choice");
        return std::string();
    });

    check("resident_bf16_add_equals_upstream_and_t14_for_every_operand_pair", [] {
        // Upstream's accumulate_staged_layer: dst = static_cast<nv_bfloat16>(float(dst) + float(src)); T14's
        // host_grad_add_bf16 on the same rows; the kernel's bf16_add and its packed bf16_add2.
        std::atomic<long> bad_up{0}, bad_t14{0}, bad_pair{0};
        std::atomic<long> first_a{-1};
#pragma omp parallel
        {
            std::vector<std::uint16_t> dst(65536), src(65536), t14(65536);
#pragma omp for schedule(dynamic, 256)
            for (long a = 0; a < 65536; ++a) {
                for (long b = 0; b < 65536; ++b) {
                    dst[b] = static_cast<std::uint16_t>(a);
                    src[b] = static_cast<std::uint16_t>(b);
                }
                std::memcpy(t14.data(), dst.data(), 2 * 65536);
                surogate_fork::host_grad_add_bf16(t14.data(), src.data(), 65536, nullptr);
                for (long b = 0; b < 65536; ++b) {
                    const std::uint16_t mine =
                        rg::bf16_add(static_cast<std::uint16_t>(a), static_cast<std::uint16_t>(b));
                    const float val =
                        bf_bits2f(static_cast<std::uint16_t>(a)) + bf_bits2f(static_cast<std::uint16_t>(b));
                    const std::uint16_t up = f2bf_bits(val);
                    if (mine != up) {
                        bad_up.fetch_add(1);
                        long expected = -1;
                        first_a.compare_exchange_strong(expected, a);
                    }
                    if (mine != t14[b]) bad_t14.fetch_add(1);
                }
                for (long b = 0; b + 1 < 65536; b += 2) {
                    const std::uint32_t wa = static_cast<std::uint32_t>(a) | (static_cast<std::uint32_t>(b) << 16);
                    const std::uint32_t wb = static_cast<std::uint32_t>(b + 1) | (static_cast<std::uint32_t>(a) << 16);
                    const std::uint32_t got = rg::bf16_add2(wa, wb);
                    const std::uint32_t want =
                        static_cast<std::uint32_t>(
                            rg::bf16_add(static_cast<std::uint16_t>(a), static_cast<std::uint16_t>(b + 1))) |
                        (static_cast<std::uint32_t>(
                             rg::bf16_add(static_cast<std::uint16_t>(b), static_cast<std::uint16_t>(a)))
                         << 16);
                    if (got != want) bad_pair.fetch_add(1);
                }
            }
        }
        if (bad_up || bad_t14 || bad_pair) {
            return "differs from upstream in " + std::to_string(bad_up.load()) +
                   " pairs (first a=" + std::to_string(first_a.load()) + "), from T14 in " +
                   std::to_string(bad_t14.load()) + ", packed in " + std::to_string(bad_pair.load());
        }
        std::printf("info resident_bf16_add: 4294967296 operand pairs equal to upstream's and T14's addition\n");
        return std::string();
    });

    check("resident_accumulation_over_micro_steps_equals_the_host_path", [] {
        // Upstream: h = s0 (D2H at micro-step 0), then h = bf16(h + s_k) per micro-step on the host; T121: acc = s0
        // (device copy), acc = bf16_add(acc, s_k), one D2H at the last. Same bytes after GA micro-steps.
        std::mt19937 rng(7);
        for (int ga : {2, 3, 4, 8}) {
            Buffer h(ETensorDType::BF16, {4099}), acc(ETensorDType::BF16, {4099});
            for (int k = 0; k < ga; ++k) {
                Buffer s(ETensorDType::BF16, {4099});
                fill_random(s, rng, k == 0 ? 3.0f : 0.5f, true);
                auto* hp = reinterpret_cast<std::uint16_t*>(h.bytes.data());
                auto* ap = reinterpret_cast<std::uint16_t*>(acc.bytes.data());
                const auto* sp = reinterpret_cast<const std::uint16_t*>(s.bytes.data());
                for (int i = 0; i < 4099; ++i) {
                    if (k == 0) {
                        hp[i] = sp[i];
                        ap[i] = sp[i];
                    } else {
                        hp[i] = f2bf_bits(bf_bits2f(hp[i]) + bf_bits2f(sp[i]));
                        ap[i] = rg::bf16_add(ap[i], sp[i]);
                    }
                }
            }
            if (h.bytes != acc.bytes) return "GA=" + std::to_string(ga) + " differs";
        }
        return std::string();
    });

    // The grad store's protocol (begin_step, should_plan, offload_layer, flush) is checked by
    // cpu_grad_resident_protocol_check.cpp, which the Python test also builds against planted mutants.

    check("resident_bytes_per_step_fall_as_counted", [] {
        // Qwen3-8B blocks (36 x 192,946,432 BF16 elements), GA=4: upstream copies 4 x 2 B/param over PCIe and adds
        // 3 x 6 B/param on the host; T121 copies 2 B/param once and adds on the card (6 B/param of device traffic per
        // micro-step after the first, 4 B/param for the micro-step-0 copy).
        const double p = 36.0 * 192946432.0;
        const int ga = 4;
        const double up_d2h = ga * 2.0 * p, up_host = (ga - 1) * 6.0 * p;
        const double t121_d2h = 2.0 * p, t121_dev = 4.0 * p + (ga - 1) * 6.0 * p;
        std::printf("info resident_bytes Qwen3-8B GA=4: D2H %.1f -> %.1f GB, host additions %.1f -> 0 GB, device "
                    "%.1f GB (%.0f ms at 1.6 TB/s)\n",
                    up_d2h / 1e9,
                    t121_d2h / 1e9,
                    up_host / 1e9,
                    t121_dev / 1e9,
                    t121_dev / 1.6e12 * 1e3);
        if (std::abs(up_d2h / 1e9 - 55.6) > 0.1 || std::abs(up_host / 1e9 - 125.0) > 0.1)
            return std::string("the byte counts of the documentation changed");
        return std::string();
    });

    // ----------------------------------------------------------------------------------------------- T123
    check("norm_switch_parses_and_refuses_junk", [] {
        if (np::parse_enabled(nullptr) || np::parse_enabled("0") || !np::parse_enabled("1"))
            return std::string("values");
        try {
            (void)np::parse_enabled("2");
            return std::string("accepted 2");
        } catch (const std::invalid_argument& e) {
            if (std::string(e.what()).find(np::kEnv) == std::string::npos) return std::string("no variable name");
        }
        return std::string();
    });

    check("norm_partials_register_each_host_buffer_once", [] {
        // Built once and only with the switch on (fork_init_streaming).
        if (np::should_build(false, false) || !np::should_build(true, false) || np::should_build(true, true) ||
            np::should_build(false, true))
            return std::string("should_build");
        // Two names on one host buffer (a tied head) and a name without data: one entry, the shared buffer once.
        Model m(1, 192, ETensorDType::BF16, ETensorDType::BF16, true, 7);
        np::NormPartials partials(&m);
        partials.add_layer(0, {{"embedding", m.grad_of("embedding")}, {"lm_head", m.grad_of("lm_head")},
                               {"null_param", Tensor{}}});
        if (partials.registered() != 1) return "registered " + std::to_string(partials.registered());
        partials.add_layer(1, {{"embedding", m.grad_of("embedding")}, {"final_norm", m.grad_of("final_norm")}});
        if (partials.registered() != 2) return "registered " + std::to_string(partials.registered()) + " after layer 1";
        partials.begin_step();
        np::NormPartials::run_layer(partials.layer_payload(0));
        np::NormPartials::run_layer(partials.layer_payload(1));
        const std::vector<std::string> names = {"embedding", "final_norm", "lm_head"};
        const double up = optimizers::cpu_gradient_norm_squared(m.grads_map, names);
        const double got = partials.combine(m.grads_map, names);
        if (std::memcmp(&up, &got, sizeof(double)) != 0) return std::string("combine differs from upstream");
        if (partials.last_reused() != 2 || partials.last_computed() != 0)
            return "reused " + std::to_string(partials.last_reused());
        return std::string();
    });

    check("norm_partials_combine_equals_upstream_bit_for_bit", [] {
        for (bool tied : {false, true}) {
            for (ETensorDType gd : {ETensorDType::BF16, ETensorDType::FP32}) {
                for (int threads : {1, 2, 4}) {
                    omp_set_num_threads(threads);
                    Model m(3, 192, ETensorDType::BF16, gd, tied, 99 + threads);
                    // missing names and a null tensor are skipped by both
                    auto names = m.names;
                    names.insert(names.begin() + 2, "no_such_param");
                    auto grads = m.grads_map;
                    grads["null_param"] = Tensor{};
                    names.push_back("null_param");
                    np::NormPartials partials(&m);
                    for (int l = 0; l < 3; ++l) {
                        std::vector<std::pair<std::string, Tensor>> host;
                        for (const auto& n : m.names)
                            if (n.rfind("blocks[" + std::to_string(l) + "]", 0) == 0)
                                host.emplace_back(n, m.grad_of(n));
                        partials.add_layer(l, host);
                    }
                    partials.begin_step();
                    // layers 0 and 2 "finished" during the backward; layer 1 and the non-block ones did not
                    np::NormPartials::run_layer(partials.layer_payload(0));
                    np::NormPartials::run_layer(partials.layer_payload(2));
                    const double up = optimizers::cpu_gradient_norm_squared(grads, names);
                    const double got = partials.combine(grads, names);
                    if (std::memcmp(&up, &got, sizeof(double)) != 0) {
                        return "tied=" + std::to_string(tied) + " threads=" + std::to_string(threads) + ": " +
                               std::to_string(got) + " vs " + std::to_string(up);
                    }
                    if (partials.last_reused() != 6) return "reused " + std::to_string(partials.last_reused());
                    // a new step: the partials of the last one are not read, even when the data changed
                    partials.begin_step();
                    std::mt19937 rng(5);
                    fill_random(*m.grad.at("blocks[0].attn_qkv_weight"), rng, 2.0f, false);
                    const double up2 = optimizers::cpu_gradient_norm_squared(grads, names);
                    const double got2 = partials.combine(grads, names);
                    if (std::memcmp(&up2, &got2, sizeof(double)) != 0) return std::string("stale partial was read");
                    if (partials.last_reused() != 0) return std::string("reused a partial of an earlier step");
                }
            }
        }
        omp_set_num_threads(4);
        return std::string();
    });

    // ----------------------------------------------------------------------------------------------- T122
    check("pipeline_switch_parses_and_refuses_junk", [] {
        if (pl::parse_enabled(nullptr) || pl::parse_enabled("0") || !pl::parse_enabled("1"))
            return std::string("values");
        try {
            (void)pl::parse_enabled("on");
            return std::string("accepted on");
        } catch (const std::invalid_argument& e) {
            if (std::string(e.what()).find(pl::kEnv) == std::string::npos) return std::string("no variable name");
        }
        return std::string();
    });

    check("consumption_rank_orders_embedding_blocks_then_the_rest", [] {
        if (!(pl::consumption_rank("embedding") < pl::consumption_rank("blocks[0].ln1_weight") &&
              pl::consumption_rank("blocks[2].x") < pl::consumption_rank("blocks[10].x") &&
              pl::consumption_rank("blocks[35].x") < pl::consumption_rank("final_norm") &&
              pl::consumption_rank("final_norm") == pl::consumption_rank("lm_head")))
            return std::string("order");
        return std::string();
    });

    struct Case {
        const char* name;
        ETensorDType master;
        ETensorDType grad;
        bool tied;
        ck::Codec codec;
    };
    for (const Case& c : {Case{"pipelined_equals_serial_bf16_master_fp32_moments_untied",
                               ETensorDType::BF16,
                               ETensorDType::BF16,
                               false,
                               ck::Codec::kFp32},
                          Case{"pipelined_equals_serial_bf16_master_fp32_moments_tied",
                               ETensorDType::BF16,
                               ETensorDType::BF16,
                               true,
                               ck::Codec::kFp32},
                          Case{"pipelined_equals_serial_fp32_master_bf16_grads",
                               ETensorDType::FP32,
                               ETensorDType::BF16,
                               false,
                               ck::Codec::kFp32},
                          Case{"pipelined_equals_serial_fp32_master_fp32_grads",
                               ETensorDType::FP32,
                               ETensorDType::FP32,
                               true,
                               ck::Codec::kFp32},
                          Case{"pipelined_equals_serial_8bit_state_bf16_master",
                               ETensorDType::BF16,
                               ETensorDType::BF16,
                               true,
                               ck::Codec::kFlash8},
                          Case{"pipelined_equals_serial_8bit_state_fp32_master",
                               ETensorDType::FP32,
                               ETensorDType::BF16,
                               false,
                               ck::Codec::kFlash8}}) {
        check(c.name, [&] { return compare_pipelined(c.master, c.grad, c.tied, c.codec, 3, true); });
    }

    check("pipelined_equals_serial_with_1_to_4_threads", [] {
        // the reference (this thread) and the worker both run their large slots with 1, 3 and 4 threads
        for (int threads : {1, 3, 4}) {
            omp_set_num_threads(threads);
            const std::string why =
                compare_pipelined(ETensorDType::BF16, ETensorDType::BF16, false, ck::Codec::kFp32, 2, false, threads);
            if (!why.empty()) return "threads=" + std::to_string(threads) + ": " + why;
        }
        omp_set_num_threads(4);
        return std::string();
    });

    auto failing_slot = [](bool wrong_size) {
        // Slot k throws while it is prepared: upstream's loop has updated slots 0..k-1 and throws at k.
        // upstream refuses an FP16 gradient only beside an FP32 master (a BF16 master reads any gradient as BF16)
        Model base(3, 64, wrong_size ? ETensorDType::BF16 : ETensorDType::FP32, ETensorDType::BF16, false, 77);
        Run serial{base.clone(), {}, {}};
        Run piped{base.clone(), {}, {}};
        serial.checkpoint.initialize(serial.state, serial.model->params());
        piped.checkpoint.initialize(piped.state, piped.model->params());
        const std::string bad = "blocks[1].mlp_down_weight";
        Buffer wrong(wrong_size ? ETensorDType::BF16 : ETensorDType::FP16,
                     wrong_size ? std::vector<long>{5} : std::vector<long>{64, 128});
        auto master_of = [&](Run& r) {
            return [&r, &wrong, bad, wrong_size](const std::string& n) -> Tensor& {
                if (n == bad && wrong_size) return wrong.tensor;
                return r.model->master_of(n);
            };
        };
        auto grad_of = [&](Run& r) {
            return [&r, &wrong, bad, wrong_size](const std::string& n) -> const Tensor& {
                if (n == bad && !wrong_size) return wrong.tensor;
                return r.model->grad_of(n);
            };
        };
        const pl::Hyper h = hyper_for(1);
        std::string serial_msg, piped_msg;
        try {
            reference_step(serial.checkpoint,
                           serial.state,
                           master_of(serial),
                           grad_of(serial),
                           h.learning_rate,
                           h.beta1,
                           h.beta2,
                           h.t,
                           h.epsilon,
                           h.weight_decay,
                           h.grad_scale);
        } catch (const std::exception& e) {
            serial_msg = e.what();
        }
        pl::UpdatePipeline pipeline(&piped);
        try {
            pl::start_step(pipeline, piped.checkpoint, piped.state, master_of(piped), grad_of(piped), h);
        } catch (const std::exception& e) {
            piped_msg = e.what();
        }
        if (serial_msg.empty()) return std::string("the reference did not throw");
        if (piped_msg != serial_msg) return "message: " + piped_msg + " vs " + serial_msg;
        if (pipeline.busy() || pl::pending_masters() != 0) return std::string("jobs were started");
        if (piped.model->snapshot() != serial.model->snapshot()) return std::string("masters differ");
        if (moments(piped.checkpoint) != moments(serial.checkpoint)) return std::string("moments differ");
        return std::string();
    };
    check("a_slot_size_error_updates_the_same_prefix_and_throws_upstreams_error", [&] { return failing_slot(true); });
    check("an_unsupported_dtype_updates_the_same_prefix_and_throws_upstreams_error",
          [&] { return failing_slot(false); });

    check("demand_runs_a_waited_for_job_next_and_counts_it", [] {
        std::vector<int> ran;
        std::mutex mu;
        std::vector<int> storage(8);
        pl::UpdatePipeline pipeline(nullptr);
        std::vector<pl::Job> jobs;
        std::atomic<bool> gate{false};
        std::atomic<bool> inside{false};
        for (int i = 0; i < 8; ++i) {
            jobs.push_back({&storage[i], i, [&, i] {
                                if (i == 0) {
                                    inside.store(true);
                                    while (!gate.load())
                                        std::this_thread::yield();
                                }
                                std::lock_guard<std::mutex> lk(mu);
                                ran.push_back(i);
                            }});
        }
        pipeline.start(std::move(jobs));
        // the worker is inside job 0 until the gate opens; meanwhile a reader asks for job 7
        while (!inside.load())
            std::this_thread::yield();
        std::thread waiter([&] { pl::wait_master(&storage[7]); });
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        gate.store(true);
        waiter.join();
        pipeline.drain();
        if (ran.size() != 8 || ran[0] != 0 || ran[1] != 7) {
            std::string order;
            for (int r : ran)
                order += std::to_string(r) + " ";
            return "order " + order;
        }
        if (pipeline.stats().demanded < 1) return std::string("demand not counted");
        return std::string();
    });

    check("a_job_error_is_rethrown_once_and_drops_the_rest", [] {
        std::vector<int> storage(4);
        std::atomic<int> runs{0};
        pl::UpdatePipeline pipeline(nullptr);
        std::vector<pl::Job> jobs;
        for (int i = 0; i < 4; ++i) {
            jobs.push_back({&storage[i], i, [&, i] {
                                ++runs;
                                if (i == 1) throw std::runtime_error("job 1 failed");
                            }});
        }
        pipeline.start(std::move(jobs));
        while (pipeline.busy())
            std::this_thread::yield();  // the failure has happened; job 3 was dropped
        std::string first;
        try {
            pl::wait_master(&storage[3]);
        } catch (const std::exception& e) {
            first = e.what();
        }
        if (first != "job 1 failed") return "first wait: '" + first + "'";
        try {
            pl::wait_master(&storage[2]);
            pipeline.drain();
            pl::drain_all();
        } catch (const std::exception& e) {
            return std::string("rethrown twice: ") + e.what();
        }
        if (runs.load() != 2 || pl::pending_masters() != 0) return "runs " + std::to_string(runs.load());
        // the pipeline is usable again
        std::vector<pl::Job> again;
        again.push_back({&storage[0], 0, [&] {
                             ++runs;
                         }});
        pipeline.start(std::move(again));
        pipeline.drain();
        if (runs.load() != 3) return std::string("not usable after an error");
        return std::string();
    });

    check("a_failing_first_job_releases_a_reader_of_its_master", [] {
        // Job 0 fails while a reader waits on its master: the reader gets the error instead of waiting for good.
        std::vector<int> storage(3);
        pl::UpdatePipeline pipeline(nullptr);
        std::atomic<bool> inside{false}, gate{false}, returned{false};
        std::vector<pl::Job> jobs;
        for (int i = 0; i < 3; ++i) {
            jobs.push_back({&storage[i], i, [&, i] {
                                if (i != 0) return;
                                inside.store(true);
                                while (!gate.load())
                                    std::this_thread::yield();
                                throw std::runtime_error("job 0 failed");
                            }});
        }
        pipeline.start(std::move(jobs));
        while (!inside.load())
            std::this_thread::yield();
        std::string seen;
        std::thread reader([&] {
            try {
                pl::wait_master(&storage[0]);
                seen = "no error";
            } catch (const std::exception& e) {
                seen = e.what();
            }
            returned.store(true);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(100));  // the reader is waiting on job 0
        gate.store(true);
        const auto t0 = std::chrono::steady_clock::now();
        while (!returned.load() && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(20))
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        if (!returned.load()) {
            // the reader would block forever: report and leave, the pipeline cannot be destroyed
            std::printf("FAIL a_failing_first_job_releases_a_reader_of_its_master: the reader still waits\n");
            std::fflush(stdout);
            std::_Exit(99);
        }
        reader.join();
        if (seen != "job 0 failed") return "reader: '" + seen + "'";
        try {
            pipeline.drain();
            pl::drain_all();
        } catch (const std::exception& e) {
            return std::string("rethrown twice: ") + e.what();
        }
        if (pl::pending_masters() != 0) return std::string("masters still pending");
        return std::string();
    });

    check("destroying_a_busy_pipeline_finishes_its_jobs", [] {
        Model base(4, 256, ETensorDType::BF16, ETensorDType::BF16, false, 3);
        Run serial{base.clone(), {}, {}};
        Run piped{base.clone(), {}, {}};
        serial.checkpoint.initialize(serial.state, serial.model->params());
        piped.checkpoint.initialize(piped.state, piped.model->params());
        const pl::Hyper h = hyper_for(1);
        reference_step(
            serial.checkpoint,
            serial.state,
            [&](const std::string& n) -> Tensor& { return serial.model->master_of(n); },
            [&](const std::string& n) -> const Tensor& { return serial.model->grad_of(n); },
            h.learning_rate,
            h.beta1,
            h.beta2,
            h.t,
            h.epsilon,
            h.weight_decay,
            h.grad_scale);
        {
            pl::UpdatePipeline pipeline(&piped);
            pl::start_step(
                pipeline,
                piped.checkpoint,
                piped.state,
                [&](const std::string& n) -> Tensor& { return piped.model->master_of(n); },
                [&](const std::string& n) -> const Tensor& { return piped.model->grad_of(n); },
                h);
        }  // the optimizer's Impl destroys it before the moments (member order)
        if (pl::pending_masters() != 0) return std::string("pending after destruction");
        if (piped.model->snapshot() != serial.model->snapshot()) return std::string("masters");
        if (moments(piped.checkpoint) != moments(serial.checkpoint)) return std::string("moments");
        return std::string();
    });

    check("an_error_on_the_reading_thread_leaves_the_update_complete", [] {
        // The next forward throws (an OOM) after its first gather; whatever reads the state afterwards (a save, the
        // destructor) sees the whole update, as after a serial step.
        Model base(4, 128, ETensorDType::BF16, ETensorDType::BF16, true, 11);
        Run serial{base.clone(), {}, {}};
        Run piped{base.clone(), {}, {}};
        serial.checkpoint.initialize(serial.state, serial.model->params());
        piped.checkpoint.initialize(piped.state, piped.model->params());
        const pl::Hyper h = hyper_for(2);
        reference_step(
            serial.checkpoint,
            serial.state,
            [&](const std::string& n) -> Tensor& { return serial.model->master_of(n); },
            [&](const std::string& n) -> const Tensor& { return serial.model->grad_of(n); },
            h.learning_rate,
            h.beta1,
            h.beta2,
            h.t,
            h.epsilon,
            h.weight_decay,
            h.grad_scale);
        pl::UpdatePipeline pipeline(&piped);
        pl::start_step(
            pipeline,
            piped.checkpoint,
            piped.state,
            [&](const std::string& n) -> Tensor& { return piped.model->master_of(n); },
            [&](const std::string& n) -> const Tensor& { return piped.model->grad_of(n); },
            h);
        bool thrown = false;
        try {
            pl::wait_master(piped.model->master_of("embedding").Data);
            throw std::runtime_error("out of memory in the forward");
        } catch (const std::runtime_error&) {
            thrown = true;
        }
        if (!thrown) return std::string("no error");
        // a save of the weights: iterate_tensors waits per master; the moments: the containers drain
        for (const auto& n : piped.model->names)
            pl::wait_master(piped.model->master_of(n).Data);
        if (piped.model->snapshot() != serial.model->snapshot()) return std::string("masters");
        if (moments(piped.checkpoint) != moments(serial.checkpoint)) return std::string("moments");
        return std::string();
    });

    check("wait_master_is_a_no_op_without_pending_jobs", [] {
        int x = 0;
        pl::wait_master(&x);
        pl::wait_master(nullptr);
        pl::drain_all();
        return pl::pending_masters() == 0 ? std::string() : std::string("pending");
    });

    check("a_master_pending_in_two_pipelines_is_refused", [] {
        int x = 0;
        std::atomic<bool> gate{false};
        pl::UpdatePipeline a(nullptr), b(nullptr);
        std::vector<pl::Job> ja;
        ja.push_back({&x, 0, [&] {
                          while (!gate.load())
                              std::this_thread::yield();
                      }});
        a.start(std::move(ja));
        std::vector<pl::Job> jb;
        jb.push_back({&x, 0, [] {
                      }});
        bool refused = false;
        try {
            b.start(std::move(jb));
        } catch (const std::logic_error&) {
            refused = true;
        }
        gate.store(true);
        a.drain();
        return refused ? std::string() : std::string("accepted");
    });

    // ----------------------------------------------------------------------------------------------- T137
    check("embed_split_switch_parses_and_refuses_junk", [] {
        if (es::parse_enabled(nullptr) || es::parse_enabled("") || es::parse_enabled("0"))
            return std::string("unset, empty or 0 is on");
        if (!es::parse_enabled("1")) return std::string("1 is off");
        for (const char* bad : {"yes", "2", "1 ", "on", "true"}) {
            try {
                es::parse_enabled(bad);
                return std::string("accepted ") + bad;
            } catch (const std::invalid_argument& e) {
                if (std::string(e.what()).find(es::kEnv) == std::string::npos) return std::string("no variable name");
            }
        }
        return std::string();
    });
    check("embed_split_says_why_it_does_nothing", [] {
        // The switch is on in this process (run_checks sets it before anything reads it).
        const std::string tag = "[surogate fork T137] ";
        const std::string off = es::setup_note(false);
        if (off.rfind(tag, 0) != 0 || off.find(pl::kEnv) == std::string::npos) return "T122 off: " + off;
        if (!es::setup_note(true).empty()) return std::string("T122 on still noted");
        if (!es::no_split_note(true, false, false).empty() || !es::no_split_note(false, false, true).empty())
            return std::string("the FMA line is said twice");
        const std::string eight = es::no_split_note(true, true, true);
        if (eight.rfind(tag, 0) != 0 || eight.find("8-bit") == std::string::npos) return "8-bit: " + eight;
        const std::string none = es::no_split_note(false, true, false);
        if (none.rfind(tag, 0) != 0 || none.find("tied LM head") == std::string::npos) return "undeclared: " + none;
        const std::string shape = es::no_split_note(false, true, true);
        if (shape.rfind(tag, 0) != 0 || shape == none || shape == eight) return "declared: " + shape;
        return std::string();
    });

    check("an_on_demand_job_runs_only_when_waited_for", [] {
        int a = 0, b = 0;
        std::atomic<bool> ran_b{false};
        pl::UpdatePipeline p(nullptr);
        std::vector<pl::Job> jobs(2);
        jobs[0] = {&a, 0, [] {}};
        jobs[1] = {&b, -1, [&] { ran_b.store(true); }};  // first by rank, but on demand
        jobs[1].on_demand = true;
        p.start(std::move(jobs));
        pl::wait_master(&a);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        if (ran_b.load()) return std::string("ran without a wait");
        if (!p.busy() || pl::pending_masters() != 1) return std::string("not pending");
        pl::wait_master(&b);
        if (!ran_b.load()) return std::string("did not run on its wait");
        // a drain demands an on-demand job too
        int c = 0;
        std::atomic<bool> ran_c{false};
        std::vector<pl::Job> more(1);
        more[0] = {&c, 0, [&] { ran_c.store(true); }};
        more[0].on_demand = true;
        p.start(std::move(more));
        pl::drain_all_but_deferred();
        return ran_c.load() && pl::pending_masters() == 0 ? std::string() : std::string("a drain left it");
    });

    check("drains_but_deferred_leave_the_deferred_job_running", [] {
        int a = 0, d = 0;
        std::atomic<bool> gate{false}, started{false}, finished{false};
        pl::UpdatePipeline p(nullptr);
        std::vector<pl::Job> jobs(2);
        jobs[0] = {&a, 0, [] {}};
        jobs[1] = {&d, 1, [&] {
                       started.store(true);
                       while (!gate.load())
                           std::this_thread::yield();
                       finished.store(true);
                   }};
        jobs[1].deferred = true;
        p.start(std::move(jobs));
        pl::drain_all_but_deferred();
        pl::drain_for_micro_step(0);
        pl::wait_master_but_deferred(&d);
        if (finished.load()) return std::string("the deferred job was waited for");
        while (!started.load())
            std::this_thread::yield();  // it is in the default order: the worker runs it without a wait
        std::thread release([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            gate.store(true);
        });
        pl::drain_for_micro_step(1);  // later micro-steps wait for it
        const bool ok = finished.load();
        release.join();
        return ok && pl::pending_masters() == 0 ? std::string() : std::string("drain_for_micro_step(1) returned early");
    });

    check("a_split_takes_ids_until_its_rows_run_then_only_covered_ones", [] {
        std::vector<int> updates(10 * 3, 0);
        auto split = std::make_shared<es::Split>(&updates, 10, 3, [&](std::size_t first, std::size_t n) {
            for (std::size_t i = first; i < first + n; ++i)
                ++updates[i];
        });
        const std::int32_t a[] = {4, 2, 2, -1, 10, 77};
        const std::int32_t b[] = {5};
        const std::int32_t covered[] = {2, 5, 4};
        const std::int32_t outside[] = {3};
        if (!split->post(a, 6) || !split->post(b, 1)) return std::string("refused before the rows ran");
        split->run_rows();
        if (!split->post(covered, 3)) return std::string("refused ids already in S");
        if (split->post(outside, 1)) return std::string("accepted an id outside S after the rows ran");
        for (int r = 0; r < 10; ++r) {
            const int want = (r == 2 || r == 4 || r == 5) ? 1 : 0;
            for (int j = 0; j < 3; ++j)
                if (updates[r * 3 + j] != want) return "row " + std::to_string(r) + " after the rows job";
        }
        split->run_rows();  // the job again: nothing
        split->run_rest();
        for (int v : updates)
            if (v != 1) return std::string("an element was not updated exactly once");
        const auto st = split->stats();
        if (st.rows_first != 3 || st.rows_rest != 7) return std::string("row counts");
        // a rest that runs first takes the rows part with it, once
        std::vector<int> u2(4 * 2, 0);
        es::Split early(&u2, 4, 2, [&](std::size_t first, std::size_t n) {
            for (std::size_t i = first; i < first + n; ++i)
                ++u2[i];
        });
        early.run_rest();
        early.run_rows();
        for (int v : u2)
            if (v != 1) return std::string("rest before rows");
        return early.post(b, 0) && !early.post(covered, 1) ? std::string() : std::string("post after an early rest");
    });

    check("split_embedding_equals_serial_bf16_master", [] {
        return compare_split(ETensorDType::BF16, ETensorDType::BF16, SplitScenario::kForward, 3);
    });
    check("split_embedding_equals_serial_fp32_master_bf16_grads", [] {
        return compare_split(ETensorDType::FP32, ETensorDType::BF16, SplitScenario::kForward, 3);
    });
    check("split_embedding_equals_serial_fp32_master_fp32_grads", [] {
        return compare_split(ETensorDType::FP32, ETensorDType::FP32, SplitScenario::kForward, 3);
    });
    check("split_embedding_equals_serial_with_1_to_4_threads", [] {
        for (int threads : {1, 2, 3, 4}) {
            omp_set_num_threads(threads);
            const std::string why = compare_split(ETensorDType::BF16, ETensorDType::BF16, SplitScenario::kForward, 2);
            if (!why.empty()) return "threads=" + std::to_string(threads) + ": " + why;
        }
        omp_set_num_threads(4);
        return std::string();
    });
    check("split_embedding_without_a_forward_waits_for_both_jobs", [] {
        return compare_split(ETensorDType::BF16, ETensorDType::BF16, SplitScenario::kNoForward, 2);
    });
    check("split_embedding_refuses_a_post_after_its_rest", [] {
        return compare_split(ETensorDType::BF16, ETensorDType::BF16, SplitScenario::kLatePost, 2);
    });
    check("split_embedding_with_a_failing_later_slot_updates_upstreams_prefix", [] {
        return compare_split(ETensorDType::BF16, ETensorDType::BF16, SplitScenario::kErrorInSlot, 1);
    });
    check("only_declared_masters_are_split", [] {
        Model base(2, 64, ETensorDType::BF16, ETensorDType::BF16, false, 5);
        Run r{base.clone(), {}, {}};
        r.checkpoint.initialize(r.state, r.model->params(), ck::Codec::kFp32);
        pl::UpdatePipeline p(&r);
        pl::start_step(
            p,
            r.checkpoint,
            r.state,
            [&](const std::string& n) -> Tensor& { return r.model->master_of(n); },
            [&](const std::string& n) -> const Tensor& { return r.model->grad_of(n); },
            hyper_for(1));
        const bool split = es::registered(r.model->master_of("embedding").Data) != nullptr;
        const std::size_t jobs = p.stats().jobs;
        p.drain();
        if (split) return std::string("an undeclared embedding was split");
        return jobs == r.checkpoint.slots().size() ? std::string() : std::string("job count");
    });
    check("an_undeclared_master_is_not_split", [] {
        // The weight manager's destructor undeclares its embedding: a later trainer's master at that address stays whole
        Model base(2, 64, ETensorDType::BF16, ETensorDType::BF16, false, 6);
        Run r{base.clone(), {}, {}};
        r.checkpoint.initialize(r.state, r.model->params(), ck::Codec::kFp32);
        const void* emb = r.model->master_of("embedding").Data;
        es::declare(emb);
        if (!es::declared(emb)) return std::string("not declared");
        es::undeclare(emb);
        es::undeclare(nullptr);
        if (es::declared(emb)) return std::string("still declared");
        pl::UpdatePipeline p(&r);
        pl::start_step(
            p,
            r.checkpoint,
            r.state,
            [&](const std::string& n) -> Tensor& { return r.model->master_of(n); },
            [&](const std::string& n) -> const Tensor& { return r.model->grad_of(n); },
            hyper_for(1));
        const bool split = es::registered(emb) != nullptr;
        p.drain();
        return split ? std::string("an undeclared master was split") : std::string();
    });

    return g_failures;
}
