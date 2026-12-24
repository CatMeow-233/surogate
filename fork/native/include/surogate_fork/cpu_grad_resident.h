// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Fork-owned (ledger T121). cpu_training with gradient accumulation: block gradients of chosen layers accumulate on
// the card and reach the host once per optimizer step (python-rl R16, train-native #22 prerequisite).
//
// Upstream (282f9901): the cpu_training grad store keeps no device storage for block gradients
// (DslGradStore constructor, "CPU-RAM centric: skip GPU allocation for block grads"). Every micro-step writes each
// layer's gradient into one of two rotating device slots (prepare_layer_grads, accumulate = false), copies it to the
// host (offload_layer_grads) and, from micro-step 1 on, a host function adds the staged copy into the host gradient
// in BF16: dst = bf16(float(dst) + float(src)) (accumulate_staged_layer; T14 vectorizes the same bits). Per layer and
// micro-step after the first that is 2 B/param over PCIe plus 6 B/param of host DRAM traffic, and 2 B/param over PCIe
// at micro-step 0: for Qwen3-8B (6.94B block parameters, GA=4) 55.6 GB D2H and 125 GB of host additions a step.
//
// SUROGATE_FORK_CPU_GRAD_RESIDENT (read once per process):
//   unset or "0"  upstream's streaming path (the default: the change costs device memory)
//   "auto"        every layer whose gradients fit, in layer order, under the free device memory minus the margin
//   "<N>"         at most N layers (N > 0), still only what fits
//   anything else is refused with std::invalid_argument at the first read, naming the variable.
// SUROGATE_FORK_CPU_GRAD_RESIDENT_MARGIN_MIB: device memory left free (default 2048).
//
// Only on one GPU (no per-layer NCCL reduce), with gradient accumulation (GA > 1), for BF16 and FP32 block gradients.
// The layers are chosen once, at micro-step 1 of the first optimizer step with GA > 1 (after one full forward and
// backward, so cudaMemGetInfo sees the arenas and caches the run allocates lazily), and accumulate from the next
// optimizer step's micro-step 0 on; the step that chose them streams as upstream.
//
// For a resident layer, offload_layer_grads enqueues on the same stream upstream's D2H uses, after the same
// compute_done (and reduce_done) waits:
//   micro-step 0               acc = slot (cudaMemcpyAsync device to device); T13's before_copy() records that the
//                              last micro-step's copy covers the host buffer, so zero_rest() does not memset it
//   0 < micro-step < last      acc = bf16_add(acc, slot)          (resident_grad_add)
//   last micro-step (> 0)      acc = bf16_add(acc, slot), then acc -> host gradient (cudaMemcpyAsync D2H)
// and records the slot's d2h_done after the device work, so the slot is reused only after it was read. A step that
// reaches the optimizer without its last micro-step (wait_all_offloads with the flush pending) copies every resident
// accumulator to the host there, before the synchronize, as T92 does for the non-block gradients.
//
// Numerics: bit-identical to upstream's host path for BF16 gradients. Upstream's host gradient after micro-step k is
// h_k = bf16(float(h_{k-1}) + float(s_k)) with h_0 = s_0, where s_k is the slot's bytes; the device computes
// acc_k = bf16_add(acc_{k-1}, s_k) with acc_0 = s_0, and bf16_add below is the host function's own expression:
// IEEE single addition rounded to nearest (__fadd_rn on the device, which nvcc never contracts; surogate-common's CUDA
// flags have no --use_fast_math, so subnormals are kept, as on the host without FTZ/DAZ), then round to nearest even
// to BF16 with every NaN mapped to 0x7fff (cuda_bf16.hpp's host conversion, T14's host_grad_add_bf16). FP32 gradients
// match except for NaN payloads (the device returns the canonical NaN; x86 propagates an operand's payload), as T14
// states for its FP32 loop. fork/patches/tests/native/test_cpu_step_overlap.py builds
// fork/native/tests/host/cpu_step_overlap_check.cpp, which checks bf16_add against host_grad_add_bf16 and upstream's
// cast loop over all 2^32 operand pairs, and fork/native/tests/host/cpu_grad_resident_protocol_check.cpp, which runs
// the protocol below (the code the grad store calls) against a model of upstream's host path, with the real T13
// recorder; the Python test also builds that program with planted mutants of this header and requires it to fail.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#define SUROGATE_FORK_HD __host__ __device__ __forceinline__
#else
#define SUROGATE_FORK_HD inline
#endif

namespace surogate_fork::cpu_grad_resident {

inline constexpr const char* kEnv = "SUROGATE_FORK_CPU_GRAD_RESIDENT";
inline constexpr const char* kMarginEnv = "SUROGATE_FORK_CPU_GRAD_RESIDENT_MARGIN_MIB";
inline constexpr std::size_t kDefaultMarginMiB = 2048;

struct Mode {
    bool enabled = false;
    int max_layers = std::numeric_limits<int>::max();  // "auto": no limit beyond what fits
};

// Parses the switch value (nullptr: unset). Throws std::invalid_argument naming the variable.
inline Mode parse_mode(const char* value) {
    Mode m;
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0) return m;
    if (std::strcmp(value, "auto") == 0) {
        m.enabled = true;
        return m;
    }
    char* end = nullptr;
    const long n = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || n <= 0 || n > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(std::string(kEnv) + "=" + value + ": expected 0, auto or a positive layer count");
    }
    m.enabled = true;
    m.max_layers = static_cast<int>(n);
    return m;
}

inline std::size_t parse_margin_mib(const char* value) {
    if (value == nullptr || value[0] == '\0') return kDefaultMarginMiB;
    char* end = nullptr;
    const unsigned long long n = std::strtoull(value, &end, 10);
    if (end == value || *end != '\0') {
        throw std::invalid_argument(std::string(kMarginEnv) + "=" + value + ": expected a number of MiB");
    }
    return static_cast<std::size_t>(n);
}

// Both read once per process.
const Mode& mode();
std::size_t margin_bytes();

// One device allocation per gradient tensor, rounded as the allocator does (256 B).
inline std::size_t aligned_bytes(std::size_t bytes) {
    return (bytes + 255) / 256 * 256;
}

// Which layers become resident: layers in index order while their bytes fit under `free_bytes - margin` and fewer
// than `max_layers` were taken; a layer that is not eligible (dtype) is skipped, the first that does not fit ends the
// choice. Pure, for the host test.
inline std::vector<int> plan_layers(const std::vector<std::size_t>& layer_bytes,
                                    const std::vector<bool>& eligible,
                                    std::size_t free_bytes,
                                    std::size_t margin,
                                    int max_layers) {
    std::vector<int> chosen;
    if (free_bytes <= margin) return chosen;
    std::size_t budget = free_bytes - margin;
    for (std::size_t l = 0; l < layer_bytes.size(); ++l) {
        if (static_cast<int>(chosen.size()) >= max_layers) break;
        if (l < eligible.size() && !eligible[l]) continue;
        if (layer_bytes[l] > budget) break;
        budget -= layer_bytes[l];
        chosen.push_back(static_cast<int>(l));
    }
    return chosen;
}

// dst = bf16(float(a) + float(b)), round to nearest even, every NaN -> 0x7fff: the expression of upstream's
// accumulate_staged_layer (static_cast<nv_bfloat16>(float) on the host) and of T14's host_grad_add_bf16.
SUROGATE_FORK_HD std::uint16_t bf16_add(std::uint16_t a, std::uint16_t b) {
    const std::uint32_t ua = static_cast<std::uint32_t>(a) << 16;
    const std::uint32_t ub = static_cast<std::uint32_t>(b) << 16;
#if defined(__CUDA_ARCH__)
    std::uint32_t u = __float_as_uint(__fadd_rn(__uint_as_float(ua), __uint_as_float(ub)));
#else
    float fa;
    float fb;
    std::memcpy(&fa, &ua, sizeof(fa));
    std::memcpy(&fb, &ub, sizeof(fb));
    const float s = fa + fb;
    std::uint32_t u;
    std::memcpy(&u, &s, sizeof(u));
#endif
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fffu;
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}

// Two BF16 values packed in a 32-bit word (low half first), each through bf16_add: the kernel's vector path.
SUROGATE_FORK_HD std::uint32_t bf16_add2(std::uint32_t a, std::uint32_t b) {
    const std::uint16_t lo = bf16_add(static_cast<std::uint16_t>(a & 0xffffu), static_cast<std::uint16_t>(b & 0xffffu));
    const std::uint16_t hi = bf16_add(static_cast<std::uint16_t>(a >> 16), static_cast<std::uint16_t>(b >> 16));
    return static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
}

// ---------------------------------------------------------------------------------------------------------------
// The grad store's protocol. DslGradStore's fork_* members (fork/native/src/cpu_grad_store_fork.cpp) only look up
// tensors and forward these functions' requests to CUDA; every decision of the protocol is here, so the host check
// (fork/native/tests/host/cpu_grad_resident_protocol_check.cpp) drives the same code against upstream's host path.

struct StepState {
    bool planned = false;        // the layers were chosen (once per process and grad store)
    bool active = false;         // this optimizer step accumulates on the card
    bool flush_pending = false;  // an accumulator holds a sum the host gradient does not have yet
};

// start_micro_step(0): accumulate from the optimizer step after the one that chose the layers, while the step has
// several micro-steps; a step with one micro-step streams as upstream.
inline void begin_step(StepState& s, int total_steps, bool have_resident_layers) {
    s.active = s.planned && total_steps > 1 && have_resident_layers;
    s.flush_pending = false;
}

// start_micro_step(1): whether this call chooses the layers (the first optimizer step with GA > 1, one GPU).
inline bool should_plan(const StepState& s, bool enabled, int num_shards, int total_steps) {
    return !s.planned && enabled && num_shards == 1 && total_steps > 1;
}

// One gradient tensor of a resident layer: this micro-step's device slot, the device accumulator, the host gradient.
struct Entry {
    void* slot = nullptr;
    void* acc = nullptr;
    void* host = nullptr;
    std::size_t bytes = 0;
    std::size_t nelem = 0;
    bool bf16 = false;
};

// The layer's entries in gradient-name order; a name without a slot, an accumulator or a host gradient is skipped, as
// upstream's loops skip a missing name. The maps hold tensors with Data, bytes() and nelem().
template <class GradMap, class AccMap, class HostMap, class IsBf16>
std::vector<Entry> layer_entries(const std::vector<std::string>& names,
                                 const GradMap& grads,
                                 const AccMap& accs,
                                 const HostMap& host,
                                 IsBf16&& is_bf16) {
    std::vector<Entry> out;
    for (const auto& name : names) {
        auto g = grads.find(name);
        auto a = accs.find(name);
        auto h = host.find(name);
        if (g == grads.end() || a == accs.end() || h == host.end()) continue;
        out.push_back({g->second.Data,
                       a->second.Data,
                       h->second.Data,
                       static_cast<std::size_t>(g->second.bytes()),
                       static_cast<std::size_t>(g->second.nelem()),
                       static_cast<bool>(is_bf16(g->second))});
    }
    return out;
}

// fork_plan_resident's inputs to plan_layers: per layer (`layer_names[l]`), the bytes its accumulators take (one
// aligned_bytes per gradient the store has; a name without a gradient is skipped) and whether every such gradient has
// a dtype the addition supports (`supported(tensor)`: BF16 or FP32).
template <class GradMap, class Supported>
void layer_plan_inputs(const std::vector<std::vector<std::string>>& layer_names,
                       const GradMap& grads,
                       Supported&& supported,
                       std::vector<std::size_t>& bytes,
                       std::vector<bool>& eligible) {
    const std::size_t layers = layer_names.size();
    bytes.assign(layers, 0);
    eligible.assign(layers, true);
    for (std::size_t l = 0; l < layers; ++l) {
        for (const auto& name : layer_names[l]) {
            auto it = grads.find(name);
            if (it == grads.end()) continue;
            if (!supported(it->second)) eligible[l] = false;
            bytes[l] += aligned_bytes(static_cast<std::size_t>(it->second.bytes()));
        }
    }
}

// fork_flush_resident's entries: layer_entries of every layer `resident` holds accumulators for (resident[l] empty:
// streamed, no entries), in layer order.
template <class GradMap, class AccMap, class HostMap, class IsBf16>
std::vector<Entry> all_entries(const std::vector<std::vector<std::string>>& layer_names,
                               const GradMap& grads,
                               const std::vector<AccMap>& resident,
                               const HostMap& host,
                               IsBf16&& is_bf16) {
    std::vector<Entry> all;
    for (std::size_t layer = 0; layer < resident.size() && layer < layer_names.size(); ++layer) {
        const auto e = layer_entries(layer_names[layer], grads, resident[layer], host, is_bf16);
        all.insert(all.end(), e.begin(), e.end());
    }
    return all;
}

// offload_layer_grads of a resident layer, all on the copy stream, after upstream's compute/reduce waits. `ops`:
//   device_copy(dst, src, bytes)       device to device
//   cover_host(host, bytes)            T13's before_copy: a later copy of this step writes the whole host buffer
//   add(acc, slot, nelem, bf16)        resident_grad_add
//   slot_read()                        record the slot's d2h_done (compute may reuse the slot)
//   to_host(host, acc, bytes)          device to host
//   host_written()                     record accum_done, push it, T123's norm of the layer
//   slot_pending()                     push d2h_done as the layer's pending event
template <class Ops>
void offload_layer(StepState& s, int micro_step, bool last_micro_step, const std::vector<Entry>& entries, Ops& ops) {
    for (const Entry& e : entries) {
        if (micro_step == 0) {
            ops.device_copy(e.acc, e.slot, e.bytes);
            ops.cover_host(e.host, e.bytes);
        } else {
            ops.add(e.acc, e.slot, e.nelem, e.bf16);
        }
    }
    ops.slot_read();
    if (last_micro_step && micro_step > 0) {
        for (const Entry& e : entries)
            ops.to_host(e.host, e.acc, e.bytes);
        ops.host_written();
        s.flush_pending = false;
    } else {
        ops.slot_pending();
        s.flush_pending = true;
    }
}

// wait_all_offloads, after its event waits: a step that reached the optimizer without its last micro-step copies every
// resident accumulator (`all`: the entries of every resident layer) to the host. `to_host(host, acc, bytes)` as above.
template <class ToHost>
void flush(StepState& s, const std::vector<Entry>& all, ToHost&& to_host) {
    if (!s.flush_pending) return;
    for (const Entry& e : all)
        to_host(e.host, e.acc, e.bytes);
    s.flush_pending = false;
}

}  // namespace surogate_fork::cpu_grad_resident

struct CUstream_st;  // cudaStream_t is CUstream_st* (cuda_runtime_api.h)
namespace surogate_fork::cpu_grad_resident {
// acc[i] = bf16_add(acc[i], src[i]) (BF16, `is_bf16`) or acc[i] = acc[i] + src[i] (FP32), n elements, on `stream`.
// fork/native/src/cpu_grad_resident.cu.
void accumulate(void* acc, const void* src, std::size_t n, bool is_bf16, CUstream_st* stream);
}  // namespace surogate_fork::cpu_grad_resident
