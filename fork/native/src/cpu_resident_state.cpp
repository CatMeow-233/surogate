// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Fork ledger T138: the plan, the protocol and the registry of the device-resident AdamW moments
// (surogate_fork/cpu_resident_state.h has the design). Plain C++; the CUDA side is the Device the caller passes.
#include "surogate_fork/cpu_resident_state.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "surogate_fork/cpu_step_pipeline.h"
#include "surogate_fork/switch_value.h"

namespace surogate_fork::cpu_resident_state {

namespace {
constexpr const char* kTag = "[surogate fork T138] ";
}  // namespace

Mode parse_mode(const char* value) {
    Mode m;
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0) return m;
    if (std::strcmp(value, "auto") == 0) {
        m.enabled = true;
        return m;
    }
    const auto n = switch_value::count(kEnv, value, 0, static_cast<std::uint64_t>(INT_MAX),
                                       "0, auto or a positive block count (unset or empty is 0)");
    if (n == 0) switch_value::refuse(kEnv, value, "0, auto or a positive block count (unset or empty is 0)");
    m.enabled = true;
    m.max_layers = static_cast<int>(n);
    return m;
}

std::size_t parse_margin_bytes(const char* value) {
    const auto mib = switch_value::count(kMarginEnv, value, kDefaultMarginMiB, std::uint64_t{1} << 40,
                                         "a whole number of MiB");
    return static_cast<std::size_t>(mib) << 20;
}

const Mode& mode() {
    static const Mode m = parse_mode(std::getenv(kEnv));
    return m;
}

std::size_t margin_bytes() {
    static const std::size_t b = parse_margin_bytes(std::getenv(kMarginEnv));
    return b;
}

int block_layer(std::string_view name) {
    constexpr std::string_view kBlocks = "blocks[";
    if (name.rfind(kBlocks, 0) != 0) return -1;
    long layer = 0;
    std::size_t i = kBlocks.size();
    bool digits = false;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
        layer = layer * 10 + (name[i] - '0');
        if (layer > (1 << 20)) return -1;
        digits = true;
        ++i;
    }
    return digits && i < name.size() && name[i] == ']' ? static_cast<int>(layer) : -1;
}

Plan plan_layers(const std::vector<SlotInfo>& slots,
                 int num_layers,
                 std::size_t free_bytes,
                 std::size_t margin,
                 int max_layers) {
    Plan plan;
    if (free_bytes <= margin) {
        plan.stop = "the free device memory is not above the margin";
        return plan;
    }
    std::size_t budget = free_bytes - margin;
    std::vector<std::vector<std::size_t>> by_layer(static_cast<std::size_t>(std::max(num_layers, 0)));
    for (std::size_t i = 0; i < slots.size(); ++i) {
        const int l = slots[i].layer;
        if (l >= 0 && l < num_layers) by_layer[static_cast<std::size_t>(l)].push_back(i);
    }
    plan.stop = "every block is resident";
    for (int l = 0; l < num_layers; ++l) {
        if (plan.layers >= max_layers) {
            plan.stop = "the switch's block count was reached";
            break;
        }
        const auto& idx = by_layer[static_cast<std::size_t>(l)];
        if (idx.empty()) {
            plan.stop = "a block has no slot";
            break;
        }
        std::size_t bytes = 0;
        bool ok = true;
        for (std::size_t i : idx) {
            ok = ok && slots[i].supported;
            bytes += slot_bytes(slots[i].n);
        }
        if (!ok) {
            plan.stop = "a block has a slot with a dtype pair the kernel does not cover";
            break;
        }
        if (bytes > budget) {
            plan.stop = "the next block's moments do not fit above the margin";
            break;
        }
        budget -= bytes;
        plan.bytes += bytes;
        plan.slots.insert(plan.slots.end(), idx.begin(), idx.end());
        ++plan.layers;
    }
    // plan.slots stays grouped by block in ascending block order (slot order within a block): T21's slot order follows
    // the sorted names (blocks[0], blocks[10], ..., blocks[1], ...), and launch() records block l's event after the
    // run of slots of block l, so a slot-ordered list would leave blocks 1-9 unlaunched once more than ten are resident.
    return plan;
}

Scalars scalars(float lr, float beta1, float beta2, int step, float eps, float weight_decay, float grad_scale) {
    // cpu_adamw.cpp, before its loop (each of its three functions computes these the same way).
    const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));
    const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));
    const float wd_factor = 1.0f - lr * weight_decay;
    return {lr, beta1, beta2, 1.0f - beta1, 1.0f - beta2, bc1, bc2, eps, wd_factor, grad_scale};
}

Kind kind_of(int master_dtype, int grad_dtype, int fp32_code, int bf16_code) {
    // prepare_fp32_range's branches, in its order.
    if (master_dtype == fp32_code && grad_dtype == fp32_code) return Kind::kF32Master_F32Grad;
    if (master_dtype == fp32_code && grad_dtype == bf16_code) return Kind::kF32Master_Bf16Grad;
    // Upstream's third branch takes any gradient with a BF16 master and reads it as BF16; the kernel does the same
    // only for a BF16 gradient, so a BF16 master with another gradient dtype stays on the host.
    if (master_dtype == bf16_code && grad_dtype == bf16_code) return Kind::kBf16Master;
    return Kind::kUnsupported;
}

void say_once(const std::string& line) {
    static std::mutex mu;
    static std::set<std::string> said;
    std::lock_guard<std::mutex> lk(mu);
    if (!said.insert(line).second) return;
    std::fprintf(stderr, "%s%s\n", kTag, line.c_str());
}

void announce_setup(bool pipeline_on, int num_shards) {
    const Mode& m = mode();
    (void)margin_bytes();
    if (!m.enabled) return;
    if (!pipeline_on) {
        say_once(std::string(kEnv) + " is set but does nothing: it needs SUROGATE_FORK_CPU_STEP_PIPELINE=1 (T122), "
                 "whose pipelined step it joins");
    } else if (num_shards != 1) {
        say_once(std::string(kEnv) + " is set but does nothing: it needs one GPU (T122's pipelined step)");
    }
}

// ---------------------------------------------------------------------------------------------------------------

struct ResidentSlot {
    std::string name;
    int layer = 0;
    std::size_t offset = 0;
    std::size_t n = 0;
    Kind kind = Kind::kUnsupported;
    float* dm = nullptr;
    float* dv = nullptr;
    const void* master = nullptr;  // host master (registry key)
};

class Resident {
public:
    Resident(const void* owner, std::vector<float>* m, std::vector<float>* v, std::unique_ptr<Device> device)
        : owner(owner), m(m), v(v), device(std::move(device)) {}

    const void* owner;
    std::vector<float>* m;
    std::vector<float>* v;
    std::unique_ptr<Device> device;
    float* base = nullptr;
    std::vector<ResidentSlot> slots;
    int layers = 0;
    bool active = false;
    bool launched = false;     // the stream holds or held kernels
    bool needs_upload = true;  // the host arrays are the newer copies
    bool m_device_newer = false;
    bool v_device_newer = false;
};

namespace {

struct Registry {
    std::mutex mu;
    std::vector<Resident*> live;
    std::unordered_map<const void*, std::pair<Resident*, int>> by_master;
    std::atomic<int> count{0};
};

Registry& registry() {
    static Registry* r = new Registry();
    return *r;
}

// cpu_step_pipeline's external waits (installed with the first resident set).
void ext_wait_master(const void* master) {
    wait_master(master);
}
bool ext_wait_master_on(const void* master, void* stream) {
    return wait_master_on(master, stream);
}
void ext_drain() {
    drain();
}
const cpu_step_pipeline::ExternalWaits kWaits{&ext_wait_master, &ext_wait_master_on, &ext_drain};

// Called with the registry lock held.
void download_locked(Resident& r, bool m_array, bool v_array) {
    if (!r.launched) return;
    r.device->drain();
    for (const auto& s : r.slots) {
        if (m_array && r.m_device_newer) r.device->download(r.m->data() + s.offset, s.dm, s.n);
        if (v_array && r.v_device_newer) r.device->download(r.v->data() + s.offset, s.dv, s.n);
    }
    if (m_array) r.m_device_newer = false;
    if (v_array) r.v_device_newer = false;
}

void unregister_locked(Registry& reg, Resident* r) {
    auto it = std::find(reg.live.begin(), reg.live.end(), r);
    if (it == reg.live.end()) return;
    reg.live.erase(it);
    for (auto mit = reg.by_master.begin(); mit != reg.by_master.end();) {
        if (mit->second.first == r) {
            mit = reg.by_master.erase(mit);
        } else {
            ++mit;
        }
    }
    reg.count.store(static_cast<int>(reg.live.size()), std::memory_order_release);
}

// Gives the moments back to the host, stops, unregisters and frees the device memory. Lock held.
void retire_locked(Registry& reg, Resident& r) {
    if (r.active) {
        download_locked(r, true, true);
        r.device->drain();
    }
    unregister_locked(reg, &r);
    if (r.base) r.device->release(r.base);
    r.base = nullptr;
    r.slots.clear();
    r.layers = 0;
    r.active = false;
}

// Upstream's per-slot checks of start_step (prepare_fp32_range's dtype pairs, the slot size); false: a slot upstream
// would refuse.
bool all_slots_valid(const StepInputs& in, int fp32, int bf16) {
    for (const auto& slot : *in.slots) {
        const TensorRef master = in.master_of(slot.name);
        const TensorRef grad = in.grad_of(slot.name);
        if (master.nelem != slot.n) return false;
        if (master.dtype == fp32 && (grad.dtype == fp32 || grad.dtype == bf16)) continue;
        if (master.dtype == bf16) continue;
        return false;
    }
    return true;
}

}  // namespace

void ResidentDeleter::operator()(Resident* r) const noexcept {
    if (r == nullptr) return;
    try {
        Registry& reg = registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        if (r->launched) r->device->drain();
        unregister_locked(reg, r);
        if (r->base) r->device->release(r->base);
    } catch (...) {
    }
    delete r;
}

void step(Holder& holder,
          const StepInputs& in,
          const std::function<std::unique_ptr<Device>()>& make_device,
          void* main_stream) {
    const Mode& md = mode();
    if (!md.enabled) return;
    Registry& reg = registry();
    const int g_fp32 = in.fp32_code;
    const int g_bf16 = in.bf16_code;
    if (!holder) {
        holder.reset(new Resident(in.owner, in.m, in.v, nullptr));
        Resident& r = *holder;
        if (in.eight_bit) {
            say_once("nothing is resident: the moments are T38's 8-bit state (SUROGATE_FORK_CPU_ADAMW_8BIT=1), which "
                     "the device kernel does not implement");
            return;
        }
        if (!in.loops_qualify) {
            say_once("nothing is resident: this build's baseline ISA has a fused multiply-add, which upstream's CPU "
                     "AdamW loop uses and the device kernel does not, so their results would differ");
            return;
        }
        std::vector<SlotInfo> infos;
        infos.reserve(in.slots->size());
        int max_layer = -1;
        for (const auto& slot : *in.slots) {
            SlotInfo info;
            info.layer = block_layer(slot.name);
            info.n = slot.n;
            const TensorRef master = in.master_of(slot.name);
            const TensorRef grad = in.grad_of(slot.name);
            const Kind kind = kind_of(master.dtype, grad.dtype, g_fp32, g_bf16);
            info.supported = kind != Kind::kUnsupported && master.nelem == slot.n && master.data && grad.data &&
                             slot.offset + slot.n <= in.m->size() && slot.offset + slot.n <= in.v->size();
            max_layer = std::max(max_layer, info.layer);
            infos.push_back(info);
        }
        const int num_layers = in.num_layers > 0 ? in.num_layers : max_layer + 1;
        r.device = make_device();
        const std::size_t free_bytes = r.device->free_bytes();
        const std::size_t margin = margin_bytes();
        Plan plan = plan_layers(infos, num_layers, free_bytes, margin, md.max_layers);
        if (plan.layers > 0) {
            r.base = r.device->allocate(plan.bytes);
            if (r.base == nullptr) {
                say_once("nothing is resident: the device allocation of " + std::to_string(plan.bytes >> 20) +
                         " MiB failed");
                return;
            }
        }
        // Every resident master must have a mapped device pointer (cudaHostAllocMapped); otherwise nothing.
        std::size_t at = 0;
        for (std::size_t i : plan.slots) {
            const StepSlot& slot = (*in.slots)[i];
            ResidentSlot s;
            s.name = slot.name;
            s.layer = infos[i].layer;
            s.offset = slot.offset;
            s.n = slot.n;
            const TensorRef master = in.master_of(slot.name);
            const TensorRef grad = in.grad_of(slot.name);
            s.kind = kind_of(master.dtype, grad.dtype, g_fp32, g_bf16);
            s.master = master.data;
            const std::size_t one = slot_bytes(slot.n) / 2;
            s.dm = reinterpret_cast<float*>(reinterpret_cast<std::byte*>(r.base) + at);
            s.dv = reinterpret_cast<float*>(reinterpret_cast<std::byte*>(r.base) + at + one);
            at += 2 * one;
            if (r.device->mapped(master.data) == nullptr || r.device->mapped(grad.data) == nullptr) {
                r.device->release(r.base);
                r.base = nullptr;
                r.slots.clear();
                say_once("nothing is resident: a master or host gradient of " + slot.name +
                         " has no mapped device pointer");
                return;
            }
            r.slots.push_back(std::move(s));
        }
        if (plan.layers == 0) {
            say_once(std::string("nothing is resident: ") + plan.stop + " (free " +
                     std::to_string(free_bytes >> 20) + " MiB, margin " + std::to_string(margin >> 20) + " MiB)");
            return;
        }
        r.layers = plan.layers;
        r.active = true;
        {
            std::lock_guard<std::mutex> lk(reg.mu);
            reg.live.push_back(&r);
            for (const auto& s : r.slots)
                reg.by_master[s.master] = {&r, s.layer};
            reg.count.store(static_cast<int>(reg.live.size()), std::memory_order_release);
        }
        cpu_step_pipeline::set_external_waits(&kWaits);
        char line[512];
        std::snprintf(line,
                      sizeof(line),
                      "AdamW moments of blocks 0-%d resident on the card: %d of %d blocks, %zu tensors, %.1f MiB "
                      "(free %.1f MiB, margin %.1f MiB; %s); a device kernel updates them, the rest stays on T122's "
                      "worker (%s)",
                      plan.layers - 1,
                      plan.layers,
                      num_layers,
                      r.slots.size(),
                      plan.bytes / 1048576.0,
                      free_bytes / 1048576.0,
                      margin / 1048576.0,
                      plan.stop,
                      kEnv);
        std::fprintf(stderr, "%s%s\n", kTag, line);
    }
    Resident& r = *holder;
    if (!r.active) return;
    // Every slot as start_step() checks it; a slot upstream would refuse ends T138 first (moments back on the host),
    // so start_step() throws upstream's error after upstream's prefix.
    bool valid = all_slots_valid(in, g_fp32, g_bf16);
    for (const auto& s : r.slots) {
        if (!valid) break;
        const TensorRef master = in.master_of(s.name);
        const TensorRef grad = in.grad_of(s.name);
        valid = master.data == s.master && master.nelem == s.n &&
                kind_of(master.dtype, grad.dtype, g_fp32, g_bf16) == s.kind && grad.data != nullptr &&
                r.device->mapped(grad.data) != nullptr;
    }
    if (!valid) {
        std::lock_guard<std::mutex> lk(reg.mu);
        retire_locked(reg, r);
        say_once("resident moments given back to the host: a slot no longer matches its plan, so this optimizer "
                 "steps every slot on the host from now on");
        return;
    }
    const Scalars sc = scalars(in.lr, in.beta1, in.beta2, in.step, in.eps, in.weight_decay, in.grad_scale);
    std::vector<void*> grads;
    grads.reserve(r.slots.size());
    for (const auto& s : r.slots)
        grads.push_back(r.device->mapped(in.grad_of(s.name).data));
    std::lock_guard<std::mutex> lk(reg.mu);
    r.device->follow(main_stream);
    if (r.needs_upload) {
        for (const auto& s : r.slots) {
            r.device->upload(s.dm, r.m->data() + s.offset, s.n);
            r.device->upload(s.dv, r.v->data() + s.offset, s.n);
        }
        r.needs_upload = false;
    }
    // r.slots is grouped by block in ascending order (plan_layers); the check below throws rather than skip a block.
    std::size_t i = 0;
    for (int l = 0; l < r.layers; ++l) {
        for (; i < r.slots.size() && r.slots[i].layer == l; ++i) {
            const ResidentSlot& s = r.slots[i];
            r.device->step(s.kind,
                           r.device->mapped(const_cast<void*>(s.master)),
                           grads[i],
                           s.dm,
                           s.dv,
                           s.n,
                           sc);
        }
        r.device->end_layer(l);
    }
    if (i != r.slots.size()) throw std::logic_error("cpu_resident_state: the resident slots are not grouped by block");
    r.launched = true;
    r.m_device_newer = true;
    r.v_device_newer = true;
}

bool owns_slot(const void* owner, const std::string& name) {
    Registry& reg = registry();
    if (reg.count.load(std::memory_order_acquire) == 0) return false;
    std::lock_guard<std::mutex> lk(reg.mu);
    for (Resident* r : reg.live) {
        if (r->owner != owner || !r->active) continue;
        for (const auto& s : r->slots)
            if (s.name == name) return true;
    }
    return false;
}

void wait_master(const void* master) {
    Registry& reg = registry();
    if (reg.count.load(std::memory_order_acquire) == 0 || master == nullptr) return;
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.by_master.find(master);
    if (it == reg.by_master.end() || !it->second.first->launched) return;
    it->second.first->device->wait_layer(it->second.second);
}

bool wait_master_on(const void* master, void* stream) {
    Registry& reg = registry();
    if (reg.count.load(std::memory_order_acquire) == 0 || master == nullptr) return false;
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.by_master.find(master);
    if (it == reg.by_master.end()) return false;
    if (it->second.first->launched) it->second.first->device->wait_layer_on(it->second.second, stream);
    return true;
}

void drain() {
    Registry& reg = registry();
    if (reg.count.load(std::memory_order_acquire) == 0) return;
    std::lock_guard<std::mutex> lk(reg.mu);
    for (Resident* r : reg.live)
        if (r->launched) r->device->drain();
}

void moments_to_host(const std::vector<float>* data) {
    Registry& reg = registry();
    if (reg.count.load(std::memory_order_acquire) == 0 || data == nullptr) return;
    std::lock_guard<std::mutex> lk(reg.mu);
    for (Resident* r : reg.live)
        download_locked(*r, r->m == data, r->v == data);
}

void host_moments_changed() {
    Registry& reg = registry();
    if (reg.count.load(std::memory_order_acquire) == 0) return;
    std::lock_guard<std::mutex> lk(reg.mu);
    for (Resident* r : reg.live) {
        download_locked(*r, true, true);
        r->needs_upload = true;
    }
}

int resident_layers() {
    Registry& reg = registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    int n = 0;
    for (Resident* r : reg.live)
        n += r->layers;
    return n;
}

}  // namespace surogate_fork::cpu_resident_state
