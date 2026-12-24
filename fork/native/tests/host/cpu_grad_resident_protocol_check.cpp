// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// CPU-only check of fork ledger T121's grad-store protocol. DslGradStore's fork_* members
// (fork/native/src/cpu_grad_store_fork.cpp) take every decision through the functions of
// surogate_fork/cpu_grad_resident.h (begin_step, should_plan, plan_layers, layer_entries, offload_layer, flush) and
// only forward their copy and addition requests to CUDA. This program drives the same functions over host memory,
// micro-step by micro-step, against a model of upstream's host path (D2H at micro-step 0, the host addition after),
// with the real T13 recorder (surogate_fork/host_grad_overwrites.h), and requires the host gradients the optimizer
// reads to be upstream's bytes after every optimizer step, and T13 to zero no more bytes than upstream.
//
// Built and run by fork/patches/tests/native/test_cpu_step_overlap.py, which also builds it against planted mutants
// of the header and requires each of them to fail. Each check prints "ok <name>" or "FAIL <name>: <why>"; the exit
// status is the number of failures.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda_bf16.h>

#include "surogate_fork/cpu_grad_resident.h"
#include "surogate_fork/host_grad_overwrites.h"

namespace rg = surogate_fork::cpu_grad_resident;

namespace {

int g_failures = 0;

void check(const char* name, const std::function<std::string()>& body) {
    std::string why;
    try {
        why = body();
    } catch (const std::exception& e) {
        why = std::string("threw: ") + e.what();
    }
    if (why.empty()) {
        std::printf("ok %s\n", name);
    } else {
        std::printf("FAIL %s: %s\n", name, why.c_str());
        ++g_failures;
    }
    std::fflush(stdout);
}

std::uint16_t f2bf_bits(float f) {
    const __nv_bfloat16 b = static_cast<__nv_bfloat16>(f);  // cuda_bf16.hpp's host conversion, as upstream's loop
    std::uint16_t u;
    std::memcpy(&u, &b, 2);
    return u;
}

float bf_bits2f(std::uint16_t u) {
    const std::uint32_t w = static_cast<std::uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &w, 4);
    return f;
}

// A tensor as layer_entries reads it.
struct FakeTensor {
    void* Data = nullptr;
    std::size_t n = 0;
    bool is_bf16 = true;
    bool supported = true;  // a dtype the resident addition takes (BF16 or FP32)
    [[nodiscard]] std::size_t bytes() const {
        return n * (is_bf16 ? 2 : 4);
    }
    [[nodiscard]] std::size_t nelem() const {
        return n;
    }
};

using Map = std::unordered_map<std::string, FakeTensor>;

// Upstream's host addition, BF16 (accumulate_staged_layer) or FP32.
void host_add(void* dst, const void* src, std::size_t n, bool bf16) {
    if (bf16) {
        auto* d = static_cast<std::uint16_t*>(dst);
        const auto* s = static_cast<const std::uint16_t*>(src);
        for (std::size_t i = 0; i < n; ++i)
            d[i] = f2bf_bits(bf_bits2f(d[i]) + bf_bits2f(s[i]));
    } else {
        auto* d = static_cast<float*>(dst);
        const auto* s = static_cast<const float*>(src);
        for (std::size_t i = 0; i < n; ++i)
            d[i] = d[i] + s[i];
    }
}

// The device addition of cpu_grad_resident.cu, on the host: bf16_add per element (BF16), IEEE single addition (FP32).
void device_add(void* acc, const void* src, std::size_t n, bool bf16) {
    if (bf16) {
        auto* a = static_cast<std::uint16_t*>(acc);
        const auto* s = static_cast<const std::uint16_t*>(src);
        for (std::size_t i = 0; i < n; ++i)
            a[i] = rg::bf16_add(a[i], s[i]);
    } else {
        auto* a = static_cast<float*>(acc);
        const auto* s = static_cast<const float*>(src);
        for (std::size_t i = 0; i < n; ++i)
            a[i] = a[i] + s[i];
    }
}

// One gradient store: per layer, gradient names; per name, a device slot, a host gradient and (resident layers) an
// accumulator. Each layer has a BF16 tensor, an FP32 tensor and, in layer 1, a name without a host gradient.
struct Store {
    static constexpr int kLayers = 6;
    std::vector<std::vector<std::string>> names;
    std::unordered_map<std::string, std::vector<unsigned char>> slot_mem, host_mem, acc_mem;
    Map slots, host;
    std::vector<Map> accs;  // per layer; empty: streamed
    std::unique_ptr<surogate_fork::HostGradOverwrites> ow;
    rg::StepState state;
    std::size_t zeroed = 0;
    // event protocol of offload_layer: one slot_read per call, then exactly one of host_written / slot_pending
    int slot_reads = 0, host_writes = 0, pendings = 0;

    explicit Store(bool memset_mode)
        : ow(std::make_unique<surogate_fork::HostGradOverwrites>(memset_mode)) {
        for (int l = 0; l < kLayers; ++l) {
            std::vector<std::string> layer = {"blocks[" + std::to_string(l) + "].w_bf16",
                                              "blocks[" + std::to_string(l) + "].w_fp32"};
            if (l == 1) layer.push_back("blocks[1].frozen");  // a slot without host gradient: skipped everywhere
            for (const auto& name : layer) {
                const bool bf16 = name.find("fp32") == std::string::npos;
                const std::size_t n = bf16 ? 1031 + 64 * static_cast<std::size_t>(l) : 257;
                slot_mem[name].assign(n * (bf16 ? 2 : 4), 0);
                slots[name] = FakeTensor{slot_mem[name].data(), n, bf16};
                if (name.find("frozen") != std::string::npos) continue;
                host_mem[name].assign(n * (bf16 ? 2 : 4), 0xA5);  // stale bytes of an earlier step
                host[name] = FakeTensor{host_mem[name].data(), n, bf16};
                ow->add(host_mem[name].data(), host_mem[name].size());
            }
            names.push_back(layer);
        }
    }

    [[nodiscard]] std::vector<rg::Entry> entries(int l) const {
        return rg::layer_entries(names[static_cast<std::size_t>(l)],
                                 slots,
                                 accs[static_cast<std::size_t>(l)],
                                 host,
                                 [](const FakeTensor& t) { return t.is_bf16; });
    }

    // fork_plan_resident: layer bytes and dtypes as the grad store counts them (layer_plan_inputs), the choice of
    // plan_layers, one accumulator per gradient with a slot (here also for the name without a host gradient).
    void plan(std::size_t free_bytes, std::size_t margin, int max_layers) {
        state.planned = true;
        std::vector<std::size_t> bytes;
        std::vector<bool> eligible;
        rg::layer_plan_inputs(names, slots, [](const FakeTensor& t) { return t.supported; }, bytes, eligible);
        accs.assign(kLayers, {});
        for (int l : rg::plan_layers(bytes, eligible, free_bytes, margin, max_layers)) {
            for (const auto& name : names[static_cast<std::size_t>(l)]) {
                const FakeTensor& s = slots.at(name);
                acc_mem[name].assign(s.bytes(), 0x5A);
                accs[static_cast<std::size_t>(l)][name] = FakeTensor{acc_mem[name].data(), s.n, s.is_bf16};
            }
        }
        bool any = false;
        for (const auto& a : accs)
            any = any || !a.empty();
        if (!any) accs.clear();
    }

    struct Ops {
        Store& s;
        void device_copy(void* dst, const void* src, std::size_t bytes) {
            std::memcpy(dst, src, bytes);
        }
        void cover_host(void* h, std::size_t bytes) {
            s.ow->before_copy(h, bytes);
        }
        void add(void* acc, const void* slot, std::size_t n, bool bf16) {
            device_add(acc, slot, n, bf16);
        }
        void slot_read() {
            ++s.slot_reads;
        }
        void to_host(void* h, const void* acc, std::size_t bytes) {
            std::memcpy(h, acc, bytes);
        }
        void host_written() {
            ++s.host_writes;
        }
        void slot_pending() {
            ++s.pendings;
        }
    };

    // offload_layer_grads of the fork: fork_offload_resident's guard, then the shared protocol; otherwise upstream.
    void offload(int l, int micro_step, bool last) {
        if (state.active && l < static_cast<int>(accs.size()) && !accs[static_cast<std::size_t>(l)].empty()) {
            const int reads = slot_reads, done = host_writes + pendings;
            Ops ops{*this};
            rg::offload_layer(state, micro_step, last, entries(l), ops);
            if (slot_reads != reads + 1 || host_writes + pendings != done + 1)
                throw std::runtime_error("offload_layer broke the event protocol");
            return;
        }
        upstream_offload(l, micro_step);
    }

    void upstream_offload(int l, int micro_step) {
        for (const auto& name : names[static_cast<std::size_t>(l)]) {
            auto h = host.find(name);
            if (h == host.end()) continue;
            const FakeTensor& s = slots.at(name);
            if (micro_step == 0) {
                ow->before_copy(h->second.Data, s.bytes());
                std::memcpy(h->second.Data, s.Data, s.bytes());
            } else {
                host_add(h->second.Data, s.Data, s.n, s.is_bf16);
            }
        }
    }

    // wait_all_offloads: T121's flush, then T13's zero_rest.
    void wait_all_offloads() {
        const std::vector<rg::Entry> all =
            rg::all_entries(names, slots, accs, host, [](const FakeTensor& t) { return t.is_bf16; });
        rg::flush(state, all, [](void* h, const void* acc, std::size_t bytes) { std::memcpy(h, acc, bytes); });
        zeroed += ow->zero_rest();
    }
};

// Fills every slot of a layer with this micro-step's gradient (BF16 normal values, some specials; FP32 normals).
void fill_layer(Store& a, Store& b, int l, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> special(0, 199);
    for (const auto& name : a.names[static_cast<std::size_t>(l)]) {
        auto& sa = a.slot_mem[name];
        auto& sb = b.slot_mem[name];
        if (a.slots.at(name).is_bf16) {
            auto* p = reinterpret_cast<std::uint16_t*>(sa.data());
            for (std::size_t i = 0; i < sa.size() / 2; ++i) {
                const int sp = special(rng);
                p[i] = sp == 0 ? 0x7f80u : sp == 1 ? 0x0001u : sp == 2 ? 0x7fc1u : f2bf_bits(nd(rng) * 8.f);
            }
        } else {
            auto* p = reinterpret_cast<float*>(sa.data());
            for (std::size_t i = 0; i < sa.size() / 4; ++i)
                p[i] = nd(rng);
        }
        sb = sa;
    }
}

// One run: upstream's store against T121's over a sequence of optimizer steps (GA, micro-steps that run).
std::string run(bool memset_mode, std::size_t free_bytes, std::size_t margin, int max_layers, int expect_resident) {
    Store up(memset_mode), fk(memset_mode);
    std::mt19937 rng(41 + static_cast<unsigned>(max_layers) + (memset_mode ? 100u : 0u));
    const std::vector<std::pair<int, int>> steps = {{1, 1}, {4, 4}, {4, 4}, {1, 1}, {4, 2}, {3, 3}, {2, 1}, {2, 2}};
    for (std::size_t si = 0; si < steps.size(); ++si) {
        const auto [ga, ran] = steps[si];
        for (int ms = 0; ms < ran; ++ms) {
            const bool last = ms == ga - 1;
            // start_micro_step
            for (Store* s : {&up, &fk}) {
                if (ms == 0) {
                    s->ow->begin_step();
                    if (s == &fk) rg::begin_step(s->state, ga, !s->accs.empty());
                } else {
                    s->zeroed += s->ow->zero_rest();
                    if (s == &fk && ms == 1 && rg::should_plan(s->state, true, 1, ga))
                        s->plan(free_bytes, margin, max_layers);
                }
            }
            // backward: layers L-1..0
            for (int l = Store::kLayers - 1; l >= 0; --l) {
                fill_layer(up, fk, l, rng);
                up.upstream_offload(l, ms);
                fk.offload(l, ms, last);
            }
        }
        up.wait_all_offloads();
        fk.wait_all_offloads();
        if (fk.zeroed > up.zeroed) return "step " + std::to_string(si) + ": T13 zeroed more with T121 than upstream";
        for (const auto& [name, mem] : up.host_mem) {
            if (fk.host_mem.at(name) != mem) return "step " + std::to_string(si) + ": " + name + " differs";
        }
    }
    int resident = 0;
    for (const auto& a : fk.accs)
        resident += a.empty() ? 0 : 1;
    if (resident != expect_resident) {
        return "expected " + std::to_string(expect_resident) + " resident layers, got " + std::to_string(resident);
    }
    if (expect_resident > 0 && fk.host_writes == 0) return "no resident layer reached the host at a last micro-step";
    return {};
}

}  // namespace

int main() {
    constexpr std::size_t kMiB = 1u << 20;
    check("protocol_all_layers_resident_gives_upstreams_host_gradients", [] {
        for (bool memset_mode : {false, true}) {
            const std::string why = run(memset_mode, 64 * kMiB, 0, 1 << 30, Store::kLayers);
            if (!why.empty()) return std::string(memset_mode ? "memset mode: " : "") + why;
        }
        return std::string();
    });
    check("protocol_two_layers_resident_gives_upstreams_host_gradients", [] {
        for (bool memset_mode : {false, true}) {
            const std::string why = run(memset_mode, 64 * kMiB, 0, 2, 2);
            if (!why.empty()) return std::string(memset_mode ? "memset mode: " : "") + why;
        }
        return std::string();
    });
    check("protocol_budget_bound_gives_upstreams_host_gradients", [] {
        // free minus margin (10000 bytes) holds layers 0 and 1 (3584 + 5888 bytes after the 256-byte rounding) but
        // not layer 2 (3840 bytes)
        return run(false, 2 * kMiB + 10000, 2 * kMiB, 1 << 30, 2);
    });
    check("protocol_nothing_fits_streams_as_upstream", [] { return run(false, kMiB, 2 * kMiB, 1 << 30, 0); });
    check("protocol_skips_a_name_without_host_gradient", [] {
        Store s(false);
        s.plan(64 * kMiB, 0, 1 << 30);
        const auto e = s.entries(1);
        if (e.size() != 2) return "layer 1 has " + std::to_string(e.size()) + " entries, expected 2";
        if (!e[0].bf16 || e[1].bf16) return std::string("the BF16 flag does not follow the tensor");
        if (e[0].slot != s.slots.at("blocks[1].w_bf16").Data || e[0].acc != s.accs[1].at("blocks[1].w_bf16").Data ||
            e[0].host != s.host.at("blocks[1].w_bf16").Data || e[0].bytes != s.slots.at("blocks[1].w_bf16").bytes())
            return std::string("an entry points at the wrong buffer");
        return std::string();
    });
    check("protocol_plan_inputs_count_every_layer_and_refuse_other_dtypes", [] {
        // The grad store's counting (layer_plan_inputs) against the sizes Store lays out, and a layer with a gradient
        // of another dtype is not eligible; plan_layers then skips it and takes the next.
        Store s(false);
        s.slots.at("blocks[3].w_fp32").supported = false;
        std::vector<std::size_t> bytes;
        std::vector<bool> eligible;
        rg::layer_plan_inputs(s.names, s.slots, [](const FakeTensor& t) { return t.supported; }, bytes, eligible);
        if (bytes.size() != Store::kLayers || eligible.size() != Store::kLayers) return std::string("sizes");
        for (int l = 0; l < Store::kLayers; ++l) {
            std::size_t want = 0;
            for (const auto& name : s.names[static_cast<std::size_t>(l)]) want += (s.slots.at(name).bytes() + 255) / 256 * 256;
            if (bytes[static_cast<std::size_t>(l)] != want || want == 0)
                return "layer " + std::to_string(l) + ": " + std::to_string(bytes[static_cast<std::size_t>(l)]) + " bytes";
            if (eligible[static_cast<std::size_t>(l)] != (l != 3)) return "layer " + std::to_string(l) + " eligibility";
        }
        s.plan(64 * kMiB, 0, 1 << 30);
        if (s.accs.size() != Store::kLayers || !s.accs[3].empty() || s.accs[4].empty())
            return std::string("the layer of another dtype was planned, or the plan stopped at it");
        return std::string();
    });
    check("protocol_flush_reaches_every_resident_layer", [] {
        // A step that ends before its last micro-step: every resident layer's accumulators reach the host.
        Store s(false);
        s.plan(64 * kMiB, 0, 1 << 30);
        const std::vector<rg::Entry> all =
            rg::all_entries(s.names, s.slots, s.accs, s.host, [](const FakeTensor& t) { return t.is_bf16; });
        std::size_t want = 0;
        for (int l = 0; l < Store::kLayers; ++l) want += s.entries(l).size();
        if (all.size() != want || want != 2 * Store::kLayers) return "entries " + std::to_string(all.size());
        for (int l = 0; l < Store::kLayers; ++l) {
            const auto e = s.entries(l);
            for (std::size_t i = 0; i < e.size(); ++i)
                if (all[2 * static_cast<std::size_t>(l) + i].acc != e[i].acc) return "layer " + std::to_string(l) + " order";
        }
        s.state.flush_pending = true;
        std::size_t copied = 0;
        rg::flush(s.state, all, [&](void*, const void*, std::size_t bytes) { copied += bytes; });
        std::size_t bytes = 0;
        for (const auto& e : all) bytes += e.bytes;
        if (copied != bytes || s.state.flush_pending) return std::string("flush copied ") + std::to_string(copied);
        return std::string();
    });
    return g_failures;
}
