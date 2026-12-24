// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// CPU-only checks of fork ledger T138 (device-resident AdamW moments of the first blocks under cpu_training). Built and
// run by fork/patches/tests/native/test_cpu_resident_state.py with the host compiler from the production sources:
// upstream's cpu_adamw.cpp (the reference loops, production flags), fork/native/src/cpu_resident_state.cpp (the plan
// and the protocol), cpu_step_slot.cpp and cpu_step_pipeline.cpp (T122's step with T138's hooks), cpu_adamw_checkpoint.cpp
// (T21's layout and containers), cpu_step_kernels.cpp and cpu_adamw8bit.cpp with their own flags. This file itself is
// compiled with -ffp-contract=off: it runs the kernel's element function (adamw_elem) on the host, where only the
// absence of contraction makes it the separately rounded sequence the device executes.
//
// The device is HostDevice below: its moments live in separate arrays filled with a NaN pattern, and its work (uploads,
// kernels) is queued and runs only when a wait, a drain or a download asks for it, in queue order, as a CUDA stream would
// have run it by then. A missing upload, a missing wait or a missing download therefore shows up as a wrong bit. Each
// check prints "ok <name>" or "FAIL <name>: <why>"; the exit status is the number of failures.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/optimizers/cpu_adamw.h"
#include "surogate_fork/cpu_adamw_checkpoint.h"
#include "surogate_fork/cpu_resident_state.h"
#include "surogate_fork/cpu_step_kernels.h"
#include "surogate_fork/cpu_step_pipeline.h"
#include "surogate_fork/cpu_step_slot.h"
#include "utilities/tensor.h"

namespace ck = surogate_fork::cpu_adamw_checkpoint;
namespace pl = surogate_fork::cpu_step_pipeline;
namespace rs = surogate_fork::cpu_resident_state;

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
    try {
        const std::string why = body();
        report(name, why.empty(), why);
    } catch (const std::exception& e) {
        report(name, false, std::string("threw: ") + e.what());
    }
}

std::uint32_t bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// FP32 results: equal bits, or both NaN (the device returns the canonical NaN; the header states the difference).
bool same_f32(float a, float b) {
    return bits(a) == bits(b) || (std::isnan(a) && std::isnan(b));
}

// ---------------------------------------------------------------------------------------------------------------
// The emulated device.

class HostDevice final : public rs::Device {
public:
    explicit HostDevice(std::size_t free) : mFree(free) {}
    ~HostDevice() override {
        run_all();
    }
    std::size_t free_bytes() override {
        return mFree;
    }
    float* allocate(std::size_t bytes) override {
        ++allocations;
        auto* p = static_cast<float*>(std::aligned_alloc(256, (bytes + 255) / 256 * 256));
        const std::uint32_t pattern = 0x7fc01234u;  // a NaN: a moment the step never uploaded poisons the result
        for (std::size_t i = 0; i < bytes / 4; ++i)
            std::memcpy(p + i, &pattern, 4);
        return p;
    }
    void release(float* base) override {
        run_all();
        std::free(base);
        ++releases;
    }
    void* mapped(void* host) override {
        return host;
    }
    void follow(void*) override {
        ++follows;
    }
    void upload(float* dev, const float* host, std::size_t n) override {
        std::vector<float> copy(host, host + n);  // cudaMemcpyAsync from pageable memory copies the source now
        mQueue.push_back({[dev, copy = std::move(copy)] { std::memcpy(dev, copy.data(), copy.size() * 4); }, -1});
        ++uploads;
    }
    void download(float* host, const float* dev, std::size_t n) override {
        run_all();
        std::memcpy(host, dev, n * 4);
        ++downloads;
    }
    void step(rs::Kind kind, void* p, const void* g, float* m, float* v, std::size_t n, const rs::Scalars& s) override {
        mQueue.push_back({[=] {
                              for (std::size_t i = 0; i < n; ++i)
                                  rs::step_one(kind, p, g, m, v, i, s);
                          },
                          -1});
        ++kernels;
    }
    void end_layer(int layer) override {
        mQueue.push_back({nullptr, layer});
    }
    void wait_layer(int layer) override {
        ++host_waits;
        run_until(layer);
    }
    void wait_layer_on(int layer, void*) override {
        ++stream_waits;
        run_until(layer);  // the copy that follows on that stream sees the device work before the event
    }
    void drain() override {
        run_all();
    }

    int allocations = 0, releases = 0, follows = 0, uploads = 0, downloads = 0, kernels = 0;
    int host_waits = 0, stream_waits = 0;
    std::size_t queued() const {
        return mQueue.size();
    }

private:
    struct Op {
        std::function<void()> fn;
        int layer_end;
    };
    void run_all() {
        while (!mQueue.empty()) {
            Op op = std::move(mQueue.front());
            mQueue.pop_front();
            if (op.fn) op.fn();
        }
    }
    void run_until(int layer) {
        const bool pending = std::any_of(mQueue.begin(), mQueue.end(), [&](const Op& o) { return o.layer_end == layer; });
        if (!pending) return;
        while (!mQueue.empty()) {
            Op op = std::move(mQueue.front());
            mQueue.pop_front();
            if (op.fn) op.fn();
            if (op.layer_end == layer) return;
        }
    }
    std::size_t mFree;
    std::deque<Op> mQueue;
};

// ---------------------------------------------------------------------------------------------------------------
// A small model: an embedding, `layers` blocks of four tensors (sizes not multiples of 8 included) and a head.

struct Model {
    ETensorDType master_dtype;
    ETensorDType grad_dtype;
    std::vector<std::string> names;
    std::map<std::string, std::vector<std::uint8_t>> master_bytes, grad_bytes;
    std::map<std::string, Tensor> masters, grads;
    std::map<std::string, std::size_t> sizes;
};

std::uint16_t bf16_of(float f) {
    return rs::f32_to_bf16(f);
}

Model make_model(ETensorDType master, ETensorDType grad, int layers, std::uint32_t seed) {
    Model md;
    md.master_dtype = master;
    md.grad_dtype = grad;
    md.names.push_back("embedding");
    for (int l = 0; l < layers; ++l) {
        for (const char* t : {".attn.qkv_weight", ".ln1_weight", ".mlp.down_weight", ".mlp.up_weight"})
            md.names.push_back("blocks[" + std::to_string(l) + "]" + t);
    }
    md.names.push_back("lm_head");
    std::sort(md.names.begin(), md.names.end());  // DslParamStore's sorted name order
    std::mt19937 rng(seed);
    std::normal_distribution<float> w(0.0f, 0.05f);
    std::uniform_int_distribution<int> extra(0, 13);
    for (const auto& name : md.names) {
        std::size_t n = name.find("ln1") != std::string::npos ? 37 : 96 + static_cast<std::size_t>(extra(rng)) * 8 + 5;
        if (name == "embedding" || name == "lm_head") n = 211;
        md.sizes[name] = n;
        const std::size_t me = master == ETensorDType::FP32 ? 4 : 2;
        md.master_bytes[name].resize(n * me + 64);
        md.grad_bytes[name].resize(n * (grad == ETensorDType::FP32 ? 4 : 2) + 64);
        for (std::size_t i = 0; i < n; ++i) {
            const float x = w(rng);
            if (master == ETensorDType::FP32) {
                std::memcpy(md.master_bytes[name].data() + 4 * i, &x, 4);
            } else {
                const std::uint16_t b = bf16_of(x);
                std::memcpy(md.master_bytes[name].data() + 2 * i, &b, 2);
            }
        }
        md.masters[name] = Tensor::from_pointer(reinterpret_cast<std::byte*>(md.master_bytes[name].data()), -1, master,
                                                std::vector<long>{static_cast<long>(n)});
        md.grads[name] = Tensor::from_pointer(reinterpret_cast<std::byte*>(md.grad_bytes[name].data()), -1, grad,
                                              std::vector<long>{static_cast<long>(n)});
    }
    return md;
}

void fill_grads(Model& md, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.0f, 3.0f);
    for (const auto& name : md.names) {
        const std::size_t n = md.sizes[name];
        for (std::size_t i = 0; i < n; ++i) {
            float x = g(rng);
            if (i % 53 == 7) x = 0.0f;
            if (i % 97 == 11) x = 1e-41f;  // subnormal
            if (md.grad_dtype == ETensorDType::FP32) {
                std::memcpy(md.grad_bytes[name].data() + 4 * i, &x, 4);
            } else {
                const std::uint16_t b = bf16_of(x);
                std::memcpy(md.grad_bytes[name].data() + 2 * i, &b, 2);
            }
        }
    }
}

// Upstream's per-slot loop of step_cpu_streaming (adamw_8bit_optimizer.cpp, "5. Per-parameter CPU optimizer step"),
// with the FP32 moments: the reference every pipelined step must equal.
void reference_step(const std::vector<ck::Slot>& slots, Model& md, optimizers::CPUAdamWState& st, const pl::Hyper& h) {
    for (const auto& slot : slots) {
        Tensor& master = md.masters.at(slot.name);
        const Tensor& grad = md.grads.at(slot.name);
        const auto n = static_cast<std::size_t>(master.nelem());
        if (n != slot.n) throw std::logic_error("AdamW8BitOptimizer::step_cpu_streaming: " + slot.name +
                                                " no longer matches its CPU AdamW slot");
        float* m = st.m.data() + slot.offset;
        float* v = st.v.data() + slot.offset;
        if (master.DType == ETensorDType::FP32 && grad.DType == ETensorDType::FP32) {
            optimizers::cpu_adamw_step(master.get<float>(), grad.get<float>(), m, v, n, h.learning_rate, h.beta1,
                                       h.beta2, h.t, h.epsilon, h.weight_decay, h.grad_scale);
        } else if (master.DType == ETensorDType::FP32 && grad.DType == ETensorDType::BF16) {
            optimizers::cpu_adamw_step_bf16(master.get<float>(), grad.Data, m, v, n, h.learning_rate, h.beta1, h.beta2,
                                            h.t, h.epsilon, h.weight_decay, h.grad_scale);
        } else {
            optimizers::cpu_adamw_step_bf16_param(master.Data, grad.Data, m, v, n, h.learning_rate, h.beta1, h.beta2,
                                                  h.t, h.epsilon, h.weight_decay, h.grad_scale);
        }
    }
}

std::vector<ck::Param> params_of(const Model& md) {
    std::vector<ck::Param> params;
    for (const auto& name : md.names)
        params.push_back({name, &md.masters.at(name)});
    return params;
}

// A master's bytes against the reference model's.
std::string compare_master(const Model& a, const Model& b, const std::string& name) {
    const std::size_t n = a.sizes.at(name);
    if (a.master_dtype == ETensorDType::BF16) {
        if (std::memcmp(a.master_bytes.at(name).data(), b.master_bytes.at(name).data(), 2 * n) != 0)
            return "master " + name + " differs";
        return {};
    }
    for (std::size_t i = 0; i < n; ++i) {
        float x, y;
        std::memcpy(&x, a.master_bytes.at(name).data() + 4 * i, 4);
        std::memcpy(&y, b.master_bytes.at(name).data() + 4 * i, 4);
        if (!same_f32(x, y)) return "master " + name + " differs at " + std::to_string(i);
    }
    return {};
}

std::string compare_moments(const std::vector<float>& a, const std::vector<float>& b, const char* what) {
    if (a.size() != b.size()) return std::string(what) + " sizes differ";
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!same_f32(a[i], b[i])) return std::string(what) + " differs at " + std::to_string(i);
    return {};
}

// Reads every tensor of a container (a checkpoint save) into a flat copy.
std::vector<float> saved(ck::MomentContainer* c) {
    std::vector<float> out;
    c->iterate_tensors([&](const std::string& name, const TensorShard& t) {
        if (name == ck::kFormatTensor) return;
        const auto* p = reinterpret_cast<const float*>(t.Data);
        out.insert(out.end(), p, p + t.nelem());
    });
    return out;
}

struct Run {
    std::size_t free_for_blocks = 0;  // device bytes above the margin
    int steps = 3;
    bool load_before_last = false;    // a resume between the last two steps
    bool read_without_wait = false;   // also check that an unwaited read sees the old master
};

// Pipelined steps with T138 against the serial reference; the readers wait as the weight manager does (gather_block's
// wait_master_for_copy in forward order, then wait_master for the rest), and each master is compared right after its
// wait. Returns "" or what differed.
std::string run_steps(ETensorDType master, ETensorDType grad, int layers, const Run& run, int* resident_out = nullptr,
                      HostDevice** device_out = nullptr, int* kernels_out = nullptr) {
    Model md = make_model(master, grad, layers, 11);
    Model ref = make_model(master, grad, layers, 11);
    ck::CpuAdamWCheckpoint cp;
    ck::CpuAdamWCheckpoint ref_cp;
    optimizers::CPUAdamWState st;
    optimizers::CPUAdamWState ref_st;
    cp.initialize(st, params_of(md), ck::Codec::kFp32);
    ref_cp.initialize(ref_st, params_of(ref), ck::Codec::kFp32);
    rs::Holder holder;
    HostDevice* device = nullptr;
    const std::size_t margin = rs::margin_bytes();
    auto make_device = [&]() -> std::unique_ptr<rs::Device> {
        auto d = std::make_unique<HostDevice>(margin + run.free_for_blocks);
        device = d.get();
        return d;
    };
    pl::UpdatePipeline pipeline(nullptr);
    int fake_stream = 0;
    std::string why;
    for (int s = 0; s < run.steps && why.empty(); ++s) {
        fill_grads(md, 100 + s);
        fill_grads(ref, 100 + s);
        if (run.load_before_last && s == run.steps - 1) {
            // A resume: the files overwrite the host moments with other values (both runs get the same).
            // load_checkpoint: begin_load, the reader writes every listed tensor, finish_load.
            pl::drain_all();
            cp.begin_load();
            std::mt19937 rng(5);
            std::uniform_real_distribution<float> u(0.0f, 0.01f);
            for (ck::MomentContainer* c : {cp.momentum(), cp.variance()}) {
                c->iterate_tensors([&](const std::string& name, const TensorShard& t) {
                    if (name == ck::kFormatTensor) {
                        const std::int32_t v1 = ck::kFormatVersion;
                        std::memcpy(t.Data, &v1, 4);
                        c->set_format(v1);
                        return;
                    }
                    auto* f = reinterpret_cast<float*>(t.Data);
                    for (long i = 0; i < t.nelem(); ++i)
                        f[i] = u(rng) * (c == cp.variance() ? u(rng) : 1.0f);
                });
            }
            cp.finish_load();
            ref_st.m = st.m;
            ref_st.v = st.v;
        }
        const pl::Hyper h{1e-3f * (1 + s), 0.9f, 0.95f, 1 + s, 1e-8f, 0.1f, 0.37f / (1 + s)};
        reference_step(ref_cp.slots(), ref, ref_st, h);
        std::function<Tensor&(const std::string&)> master_of = [&](const std::string& n) -> Tensor& {
            pl::wait_master(md.masters.at(n).Data);  // DslWeightManager::get_master
            return md.masters.at(n);
        };
        std::function<const Tensor&(const std::string&)> grad_of = [&](const std::string& n) -> const Tensor& {
            return md.grads.at(n);
        };
        pl::step_resident(holder, cp, st, master_of, grad_of, h, make_device, &fake_stream);
        pl::start_step(pipeline, cp, st, master_of, grad_of, h);
        if (run.read_without_wait && device && rs::owns_slot(&cp, "blocks[0].attn.qkv_weight")) {
            if (compare_master(md, ref, "blocks[0].attn.qkv_weight").empty())
                return "a resident master was updated before anything waited for it";
        }
        // The next forward: gather_block in layer order, then the rest.
        for (int l = 0; l < layers && why.empty(); ++l) {
            for (const auto& name : md.names) {
                if (rs::block_layer(name) != l) continue;
                pl::wait_master_for_copy(md.masters.at(name).Data, &fake_stream);
                why = compare_master(md, ref, name);
                if (!why.empty()) break;
            }
        }
        for (const auto& name : md.names) {
            if (!why.empty()) break;
            if (rs::block_layer(name) >= 0) continue;
            pl::wait_master(md.masters.at(name).Data);
            why = compare_master(md, ref, name);
        }
        // The next backward's micro-step 0 (drain_for_micro_step), as DslGradStore::start_micro_step.
        pl::drain_for_micro_step(0);
    }
    if (why.empty()) {
        // A checkpoint save reads the moments through T21's containers.
        why = compare_moments(saved(cp.momentum()), saved(ref_cp.momentum()), "saved m");
        if (why.empty()) why = compare_moments(saved(cp.variance()), saved(ref_cp.variance()), "saved v");
        if (why.empty()) why = compare_moments(st.m, ref_st.m, "host m after the save");
        if (why.empty()) why = compare_moments(st.v, ref_st.v, "host v after the save");
    }
    if (resident_out) *resident_out = rs::resident_layers();
    if (device_out) *device_out = device;
    if (kernels_out) *kernels_out = device ? device->kernels : 0;
    return why;
}

// Block `layer`'s device bytes in a model of `layers` blocks (the sizes follow the sorted name order; 0: layer + 1).
std::size_t block_bytes(ETensorDType master, ETensorDType grad, int layer, int layers = 0) {
    Model md = make_model(master, grad, layers > 0 ? layers : layer + 1, 11);
    std::size_t b = 0;
    for (const auto& name : md.names)
        if (rs::block_layer(name) == layer) b += rs::slot_bytes(md.sizes[name]);
    return b;
}

}  // namespace

int run_checks();

// "--values v...": each value through both native readers, one line each (the Python test compares them with
// surogate/_fork/switch_values.py).
int print_values(int argc, char** argv) {
    for (int i = 2; i < argc; ++i) {
        const char* v = argv[i];
        try {
            const rs::Mode m = rs::parse_mode(v);
            std::printf("%s [%s] ok %d\n", rs::kEnv, v, m.enabled ? m.max_layers : 0);
        } catch (const std::invalid_argument& e) {
            std::printf("%s [%s] refused %s\n", rs::kEnv, v, e.what());
        }
        try {
            std::printf("%s [%s] ok %zu\n", rs::kMarginEnv, v, rs::parse_margin_bytes(v) >> 20);
        } catch (const std::invalid_argument& e) {
            std::printf("%s [%s] refused %s\n", rs::kMarginEnv, v, e.what());
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--values") == 0) return print_values(argc, argv);
    try {
        return run_checks();
    } catch (const std::exception& e) {
        report("setup", false, std::string("threw: ") + e.what());
        return g_failures;
    }
}

int run_checks() {
    // Read once per process: every block that fits, a 1 MiB margin.
    setenv(rs::kEnv, "auto", 1);
    setenv(rs::kMarginEnv, "1", 1);

    check("resident_state_switch_parses_and_refuses_junk", [] {
        for (const char* off : {static_cast<const char*>(nullptr), "", "0"})
            if (rs::parse_mode(off).enabled) return std::string("unset, empty or 0 is on");
        if (!rs::parse_mode("auto").enabled || rs::parse_mode("auto").max_layers != INT_MAX) return std::string("auto");
        if (rs::parse_mode("7").max_layers != 7 || !rs::parse_mode("7").enabled) return std::string("7");
        for (const char* bad : {"yes", "-1", "1x", " 3", "on", "00", "0x4", "auto ", "99999999999"}) {
            try {
                (void)rs::parse_mode(bad);
                return std::string("accepted ") + bad;
            } catch (const std::invalid_argument& e) {
                if (std::string(e.what()).find(rs::kEnv) == std::string::npos) return std::string("no variable name");
            }
        }
        if (rs::parse_margin_bytes(nullptr) != (rs::kDefaultMarginMiB << 20) || rs::parse_margin_bytes("3") != (3u << 20))
            return std::string("margin");
        for (const char* bad : {"4G", "-1", "1.5"}) {
            try {
                (void)rs::parse_margin_bytes(bad);
                return std::string("margin accepted ") + bad;
            } catch (const std::invalid_argument&) {
            }
        }
        if (rs::block_layer("blocks[12].mlp") != 12 || rs::block_layer("embedding") != -1 ||
            rs::block_layer("blocks[].x") != -1 || rs::block_layer("xblocks[1]") != -1)
            return std::string("block_layer");
        return std::string();
    });

    check("resident_state_plan_takes_a_prefix_of_blocks_while_they_fit", [] {
        // blocks 0..3, two slots each of 100 elements, plus a non-block slot
        std::vector<rs::SlotInfo> s;
        for (int l = 0; l < 4; ++l)
            for (int k = 0; k < 2; ++k)
                s.push_back({l, 100, true});
        s.push_back({-1, 1000, true});
        const std::size_t per = 2 * rs::slot_bytes(100);
        auto p = rs::plan_layers(s, 4, 1000 + 2 * per, 1000, INT_MAX);
        if (p.layers != 2 || p.bytes != 2 * per || p.slots != std::vector<std::size_t>{0, 1, 2, 3})
            return "two blocks fit: " + std::to_string(p.layers);
        if (rs::plan_layers(s, 4, 1000 + 9 * per, 1000, INT_MAX).layers != 4) return std::string("all fit");
        if (rs::plan_layers(s, 4, 1000 + 9 * per, 1000, 3).layers != 3) return std::string("count");
        if (rs::plan_layers(s, 4, 999, 1000, INT_MAX).layers != 0) return std::string("margin");
        s[2].supported = false;  // block 1 has an unsupported slot: block 0 only, although block 2 would fit
        if (rs::plan_layers(s, 4, 1000 + 9 * per, 1000, INT_MAX).layers != 1) return std::string("ineligible");
        s[2].supported = true;
        s[0].supported = false;
        if (rs::plan_layers(s, 4, 1000 + 9 * per, 1000, INT_MAX).layers != 0) return std::string("block 0");
        if (rs::plan_layers(s, 5, 1000 + 99 * per, 1000, INT_MAX).layers != 0) return std::string("block 0 again");
        s[0].supported = true;
        if (rs::plan_layers(s, 6, 1000 + 99 * per, 1000, INT_MAX).layers != 4) return std::string("a block with no slot");
        if (rs::slot_bytes(1) != 512 || rs::slot_bytes(64) != 512 || rs::slot_bytes(65) != 1024)
            return std::string("slot bytes");
        return std::string();
    });

    check("resident_state_the_vector_path_needs_every_pointer_aligned", [] {
        alignas(16) static float buf[64];
        float* a = buf;
        if (!rs::vector_path(a, a + 4, a + 8, a + 12)) return std::string("all aligned");
        for (int which = 0; which < 4; ++which) {
            float* q[4] = {a, a + 4, a + 8, a + 12};
            q[which] += 1;  // one FP32 element (and two BF16 ones) off
            if (rs::vector_path(q[0], q[1], q[2], q[3])) return "pointer " + std::to_string(which) + " is off";
        }
        return std::string();
    });

    check("resident_state_element_equals_upstreams_loops_bit_for_bit", [] {
        // Random and special values through the kernel's element function and through cpu_adamw.cpp's three loops.
        std::mt19937 rng(3);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_int_distribution<std::uint32_t> any;
        const std::vector<float> special = {0.0f, -0.0f, 1e-45f, -1e-45f, 1e-38f, 3.4e38f, -3.4e38f,
                                            std::numeric_limits<float>::infinity(),
                                            -std::numeric_limits<float>::infinity(),
                                            std::numeric_limits<float>::quiet_NaN(), 1.0f, -1.0f, 65504.0f};
        const std::size_t n = 20000;
        for (int variant = 0; variant < 6; ++variant) {
            const float lr = variant % 2 ? 3e-4f : 1.0f;
            const float b1 = variant < 2 ? 0.9f : 0.8f;
            const float b2 = variant < 4 ? 0.999f : 0.95f;
            const int step = variant == 5 ? 100000 : 1 + variant * 7;
            const float eps = variant == 3 ? 0.0f : 1e-8f;
            const float wd = variant == 4 ? 0.0f : 0.01f;
            const float gs = variant == 2 ? 1e30f : 1.0f / 16384.0f;
            const rs::Scalars sc = rs::scalars(lr, b1, b2, step, eps, wd, gs);
            for (int kind = 0; kind < 3; ++kind) {
                std::vector<float> p32(n), g32(n), m(n), v(n);
                std::vector<std::uint16_t> p16(n), g16(n);
                for (std::size_t i = 0; i < n; ++i) {
                    float a = nd(rng), b = nd(rng) * 10.0f, c = nd(rng) * 1e-3f, d = std::fabs(nd(rng)) * 1e-6f;
                    if (i % 5 == 0) {
                        const std::uint32_t r = any(rng);
                        std::memcpy(&b, &r, 4);
                    }
                    if (i % 7 == 1) a = special[i % special.size()];
                    if (i % 11 == 2) b = special[(i / 11) % special.size()];
                    if (i % 13 == 3) c = special[(i / 13) % special.size()];
                    if (i % 17 == 4) d = std::fabs(special[(i / 17) % special.size()]);
                    p32[i] = a, g32[i] = b, m[i] = c, v[i] = d;
                    p16[i] = bf16_of(a), g16[i] = bf16_of(b);
                }
                std::vector<float> rp32 = p32, rm = m, rv = v;
                std::vector<std::uint16_t> rp16 = p16;
                const auto k = static_cast<rs::Kind>(kind);
                for (std::size_t i = 0; i < n; ++i) {
                    void* p = kind == 2 ? static_cast<void*>(p16.data()) : static_cast<void*>(p32.data());
                    const void* g = kind == 0 ? static_cast<const void*>(g32.data()) : static_cast<const void*>(g16.data());
                    rs::step_one(k, p, g, m.data(), v.data(), i, sc);
                }
                if (kind == 0) {
                    optimizers::cpu_adamw_step(rp32.data(), g32.data(), rm.data(), rv.data(), n, lr, b1, b2, step, eps,
                                               wd, gs);
                } else if (kind == 1) {
                    optimizers::cpu_adamw_step_bf16(rp32.data(), g16.data(), rm.data(), rv.data(), n, lr, b1, b2, step,
                                                    eps, wd, gs);
                } else {
                    optimizers::cpu_adamw_step_bf16_param(rp16.data(), g16.data(), rm.data(), rv.data(), n, lr, b1, b2,
                                                          step, eps, wd, gs);
                }
                for (std::size_t i = 0; i < n; ++i) {
                    const bool ok = same_f32(m[i], rm[i]) && same_f32(v[i], rv[i]) &&
                                    (kind == 2 ? p16[i] == rp16[i] : same_f32(p32[i], rp32[i]));
                    if (!ok) {
                        return "variant " + std::to_string(variant) + " kind " + std::to_string(kind) + " element " +
                               std::to_string(i);
                    }
                }
            }
        }
        return std::string();
    });

    for (const auto& [name, master, grad] :
         {std::tuple{"resident_state_steps_equal_serial_bf16_master", ETensorDType::BF16, ETensorDType::BF16},
          std::tuple{"resident_state_steps_equal_serial_fp32_master_bf16_grads", ETensorDType::FP32, ETensorDType::BF16},
          std::tuple{"resident_state_steps_equal_serial_fp32_master_fp32_grads", ETensorDType::FP32,
                     ETensorDType::FP32}}) {
        const ETensorDType mdt = master, gdt = grad;
        check(name, [mdt, gdt] {
            // Two of five blocks fit (the third does not).
            Run run;
            run.free_for_blocks = block_bytes(mdt, gdt, 0) + block_bytes(mdt, gdt, 1) + 16;
            run.read_without_wait = true;
            int resident = -1;
            const std::string why = run_steps(mdt, gdt, 5, run, &resident);
            if (!why.empty()) return why;
            if (resident != 2) return "resident blocks " + std::to_string(resident) + ", expected 2";
            return std::string();
        });
    }

    check("resident_state_steps_equal_serial_with_every_block_resident", [] {
        Run run;
        run.free_for_blocks = std::size_t{1} << 30;
        int resident = -1;
        const std::string why = run_steps(ETensorDType::BF16, ETensorDType::BF16, 4, run, &resident);
        if (!why.empty()) return why;
        return resident == 4 ? std::string() : "resident " + std::to_string(resident);
    });

    check("resident_state_more_than_ten_blocks_step_every_resident_slot_once", [] {
        // 24 blocks in DslParamStore's sorted name order (blocks[0], blocks[10], ..., blocks[19], blocks[1], ...): 12 and
        // then all 24 resident. Every resident slot is launched once a step, and the masters and moments equal the serial
        // loop's bit for bit (a block left unlaunched keeps its old master and moments).
        for (int want : {12, 24}) {
            Run run;
            for (int l = 0; l < want; ++l)
                run.free_for_blocks += block_bytes(ETensorDType::BF16, ETensorDType::BF16, l, 24);
            run.free_for_blocks += 16;
            int resident = -1;
            int kernels = -1;
            const std::string why =
                run_steps(ETensorDType::BF16, ETensorDType::BF16, 24, run, &resident, nullptr, &kernels);
            if (!why.empty()) return std::to_string(want) + " resident: " + why;
            if (resident != want) return "resident " + std::to_string(resident) + ", expected " + std::to_string(want);
            if (kernels != run.steps * 4 * want)
                return "kernels " + std::to_string(kernels) + ", expected " + std::to_string(run.steps * 4 * want);
        }
        return std::string();
    });

    check("resident_state_a_resume_uploads_the_loaded_moments", [] {
        Run run;
        run.free_for_blocks = std::size_t{1} << 30;
        run.load_before_last = true;
        return run_steps(ETensorDType::BF16, ETensorDType::BF16, 3, run);
    });

    check("resident_state_nothing_fits_leaves_every_slot_on_the_host", [] {
        Run run;
        run.free_for_blocks = 0;
        int resident = -1;
        const std::string why = run_steps(ETensorDType::BF16, ETensorDType::BF16, 3, run, &resident);
        if (!why.empty()) return why;
        return resident == 0 ? std::string() : std::string("resident blocks with no room");
    });

    check("resident_state_only_the_owning_optimizer_skips_its_slots", [] {
        // Two optimizers with the same parameter names: only the one whose blocks are resident leaves them out.
        Model md = make_model(ETensorDType::BF16, ETensorDType::BF16, 2, 11);
        ck::CpuAdamWCheckpoint cp, other;
        optimizers::CPUAdamWState st, other_st;
        cp.initialize(st, params_of(md), ck::Codec::kFp32);
        other.initialize(other_st, params_of(md), ck::Codec::kFp32);
        rs::Holder holder;
        std::function<Tensor&(const std::string&)> master_of = [&](const std::string& n) -> Tensor& {
            return md.masters.at(n);
        };
        std::function<const Tensor&(const std::string&)> grad_of = [&](const std::string& n) -> const Tensor& {
            return md.grads.at(n);
        };
        const pl::Hyper h{1e-3f, 0.9f, 0.95f, 1, 1e-8f, 0.0f, 1.0f};
        pl::step_resident(holder, cp, st, master_of, grad_of, h,
                          [] { return std::make_unique<HostDevice>(std::size_t{1} << 31); }, nullptr);
        if (!rs::owns_slot(&cp, "blocks[1].ln1_weight")) return std::string("not resident");
        if (rs::owns_slot(&other, "blocks[1].ln1_weight")) return std::string("another optimizer's slot");
        if (rs::owns_slot(&cp, "embedding")) return std::string("a non-block slot");
        holder.reset();
        if (rs::owns_slot(&cp, "blocks[1].ln1_weight") || rs::resident_layers() != 0)
            return std::string("still registered after destruction");
        return std::string();
    });

    check("resident_state_a_slot_that_no_longer_matches_gives_the_moments_back", [] {
        // After a resident step, a resident slot's master changes size: T138 hands the moments back and start_step
        // throws upstream's error after updating upstream's prefix on the host (the serial loop does the same).
        Model md = make_model(ETensorDType::BF16, ETensorDType::BF16, 3, 11);
        Model ref = make_model(ETensorDType::BF16, ETensorDType::BF16, 3, 11);
        ck::CpuAdamWCheckpoint cp, ref_cp;
        optimizers::CPUAdamWState st, ref_st;
        cp.initialize(st, params_of(md), ck::Codec::kFp32);
        ref_cp.initialize(ref_st, params_of(ref), ck::Codec::kFp32);
        rs::Holder holder;
        HostDevice* device = nullptr;
        pl::UpdatePipeline pipeline(nullptr);
        auto make_device = [&]() -> std::unique_ptr<rs::Device> {
            auto d = std::make_unique<HostDevice>(std::size_t{1} << 31);
            device = d.get();
            return d;
        };
        std::function<Tensor&(const std::string&)> master_of = [&](const std::string& n) -> Tensor& {
            pl::wait_master(md.masters.at(n).Data);
            return md.masters.at(n);
        };
        std::function<const Tensor&(const std::string&)> grad_of = [&](const std::string& n) -> const Tensor& {
            return md.grads.at(n);
        };
        for (int s = 0; s < 2; ++s) {
            fill_grads(md, 7 + s);
            fill_grads(ref, 7 + s);
            const pl::Hyper h{1e-3f, 0.9f, 0.95f, 1 + s, 1e-8f, 0.1f, 0.5f};
            if (s == 1) {
                const std::string bad = "blocks[1].mlp.down_weight";
                for (Model* x : {&md, &ref})
                    x->masters[bad] = Tensor::from_pointer(reinterpret_cast<std::byte*>(x->master_bytes[bad].data()),
                                                           -1, ETensorDType::BF16, std::vector<long>{3});
            }
            std::string ref_error, error;
            try {
                reference_step(ref_cp.slots(), ref, ref_st, h);
            } catch (const std::logic_error& e) {
                ref_error = e.what();
            }
            try {
                pl::step_resident(holder, cp, st, master_of, grad_of, h, make_device, nullptr);
                pl::start_step(pipeline, cp, st, master_of, grad_of, h);
            } catch (const std::logic_error& e) {
                error = e.what();
            }
            pl::drain_all();
            if (error != ref_error) return "error '" + error + "' instead of '" + ref_error + "'";
            if (s == 0 && rs::resident_layers() != 3) return std::string("not resident at step 0");
            if (s == 1 && rs::resident_layers() != 0) return std::string("still resident after the mismatch");
            if (s == 1 && (device == nullptr || device->downloads == 0)) return std::string("no download");
        }
        for (const auto& name : md.names) {
            if (name == "blocks[1].mlp.down_weight") continue;
            const std::string why = compare_master(md, ref, name);
            if (!why.empty()) return why;
        }
        const std::string why = compare_moments(st.m, ref_st.m, "m");
        return why.empty() ? compare_moments(st.v, ref_st.v, "v") : why;
    });

    check("resident_state_nothing_is_resident_with_the_8bit_state", [] {
        Model md = make_model(ETensorDType::BF16, ETensorDType::BF16, 2, 11);
        ck::CpuAdamWCheckpoint cp;
        optimizers::CPUAdamWState st;
        cp.initialize(st, params_of(md), ck::Codec::kFlash8);
        rs::Holder holder;
        bool made = false;
        std::function<Tensor&(const std::string&)> master_of = [&](const std::string& n) -> Tensor& {
            return md.masters.at(n);
        };
        std::function<const Tensor&(const std::string&)> grad_of = [&](const std::string& n) -> const Tensor& {
            return md.grads.at(n);
        };
        const pl::Hyper h{1e-3f, 0.9f, 0.95f, 1, 1e-8f, 0.0f, 1.0f};
        pl::step_resident(holder, cp, st, master_of, grad_of, h,
                          [&] {
                              made = true;
                              return std::make_unique<HostDevice>(std::size_t{1} << 31);
                          },
                          nullptr);
        if (made || rs::resident_layers() != 0) return std::string("resident with the 8-bit state");
        return std::string();
    });

    check("resident_state_waits_reach_the_device_only_for_resident_masters", [] {
        // wait_master_for_copy never waits on the host for a resident master; drains and host readers do.
        Model md = make_model(ETensorDType::BF16, ETensorDType::BF16, 2, 11);
        ck::CpuAdamWCheckpoint cp;
        optimizers::CPUAdamWState st;
        cp.initialize(st, params_of(md), ck::Codec::kFp32);
        rs::Holder holder;
        HostDevice* device = nullptr;
        std::function<Tensor&(const std::string&)> master_of = [&](const std::string& n) -> Tensor& {
            return md.masters.at(n);
        };
        std::function<const Tensor&(const std::string&)> grad_of = [&](const std::string& n) -> const Tensor& {
            return md.grads.at(n);
        };
        fill_grads(md, 1);
        const pl::Hyper h{1e-3f, 0.9f, 0.95f, 1, 1e-8f, 0.0f, 1.0f};
        pl::step_resident(holder, cp, st, master_of, grad_of, h,
                          [&] {
                              auto d = std::make_unique<HostDevice>(std::size_t{1} << 31);
                              device = d.get();
                              return d;
                          },
                          nullptr);
        if (device == nullptr || device->kernels != 8 || device->uploads != 16 || device->follows != 1)
            return std::string("kernels, uploads or the main-stream wait");
        int s = 0;
        pl::wait_master_for_copy(md.masters.at("blocks[0].ln1_weight").Data, &s);
        if (device->stream_waits != 1 || device->host_waits != 0) return std::string("the copy wait");
        if (device->queued() == 0) return std::string("block 1's work ran at block 0's wait");
        pl::wait_master(md.masters.at("embedding").Data);
        if (device->host_waits != 0) return std::string("a host wait for a non-resident master");
        pl::wait_master(md.masters.at("blocks[1].ln1_weight").Data);
        if (device->host_waits != 1 || device->queued() != 0) return std::string("the host wait");
        pl::drain_all();
        return std::string();
    });

    return g_failures;
}
