// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Fork-owned (ledger T138). cpu_training full fine-tune: the FP32 AdamW moments of the first k blocks live on the card,
// and a device kernel updates those blocks with upstream's expression, bit for bit, while T122's worker updates the
// rest on the host (package P09 of the 2026-12 hardware-limit study, idea N4i-2).
//
// Upstream (282f9901) with T122: after the backward the rank thread takes the norm, the clip factor and grad_scale,
// then T122's worker updates every master on the host in the next forward's order (embedding, blocks[0], blocks[1],
// ...), and gather_block(l) waits for block l's update. Each block costs 22 B/param of host DRAM traffic (BF16 master
// read and write 4, FP32 m and v read and write 16, BF16 gradient read 2), so the first forward layers wait for the
// host: the exposure is max_l(sum of the host update time of blocks 0..l - l x the forward time of a layer).
//
// What T138 changes, with SUROGATE_FORK_CPU_RESIDENT_STATE set (read once per process):
//   - At the first pipelined optimizer step (step_cpu_streaming's T122 branch, after one forward and backward, so
//     cudaMemGetInfo sees the arenas) plan_layers() picks blocks 0, 1, 2, ... while their moments (8 B/param, two FP32
//     arrays a slot) fit under the free device memory minus the margin, every slot of the block has a supported dtype
//     pair and fewer than the switch's count were taken. The first block that does not qualify ends the choice: only
//     a prefix of the forward order shortens the host queue's front.
//   - The device copies of those moments are filled from the host arrays (zeros, or what a resume loaded) and from
//     then on the device copies are the current ones.
//   - Every step, launch() validates every slot as start_step() would (size, dtype pair), records an event on the
//     main stream, and on its own stream runs one kernel per resident slot, block by block, recording one event per
//     block. The kernel reads the BF16/FP32 gradient and the master from host memory through their mapped pinned
//     pointers (cudaHostAllocMapped, as every cpu_training master and host gradient is), reads and writes the device
//     moments, and writes the master back to the pinned host master. The host master stays the master everyone reads;
//     gather_block's H2D copy is unchanged. start_step() leaves the resident slots out of T122's jobs. The kernels do
//     not overlap the next forward: MultiGPUPyTrainer::update_with_config (py_train.cpp) ends with
//     cudaDeviceSynchronize, which waits for T138's non-blocking stream as well, so they run alone on the card between
//     the optimizer step and the first forward kernel while T122's worker keeps updating blocks k.. on the host.
//   - Readers: gather_block(l) calls cpu_step_pipeline::wait_master_for_copy, which makes its copy stream wait for block
//     l's event (no host wait); every host reader of a master (get_master, iterate_tensors, synchronize_master, ...)
//     goes through wait_master, which T138 extends with a host wait on the block's event; every drain (start_micro_step,
//     offload_non_block_grads, wait_all_offloads, T21's containers) waits for T138's stream. The next backward's
//     gradient copies of block l are ordered after block l's forward, which waited for the kernel.
//   - T21's checkpoint containers read the host moments: MomentContainer::iterate_tensors first copies the device
//     moments of its array to the host (moments_to_host), and begin_load/finish_load mark the host arrays as the
//     newer ones (host_moments_changed), so the next step uploads them again.
//
// Numerics. The kernel computes each element with adamw_elem() below: upstream's loop body of cpu_adamw.cpp
// (cpu_adamw_step, cpu_adamw_step_bf16, cpu_adamw_step_bf16_param), operation by operation, each rounded to nearest
// once: __fmul_rn, __fadd_rn, __fsub_rn, __fdiv_rn and __fsqrt_rn, which nvcc never fuses into an FMA, and which are
// IEEE operations without denormal flushing under surogate-common's CUDA flags (no --use_fast_math, no -ftz). The
// scalars (bias corrections with std::pow, the weight-decay factor) are computed on the host with cpu_adamw.cpp's own
// expressions (scalars()). BF16 conversions are integer operations equal to cuda_bf16.hpp's host path: widening is a
// shift, narrowing rounds to nearest even and maps every NaN to 0x7fff. Upstream's host loop gives these bits where the
// build's baseline ISA has no fused multiply-add (cpu_adamw_simd_supported(), upstream's x86-64 wheel; T15's fork
// loops give the same bits there); elsewhere T138 does nothing and says so. One difference remains, as T14 and T121
// state for their FP32 paths: an FP32 result that is NaN (m, v, or an FP32 master) may carry another NaN payload,
// because the device returns the canonical NaN and x86 propagates an operand's payload. BF16 masters match outright.
//
// Memory: device 8 B/param of the resident blocks (Qwen3-8B, 193M parameters a block: 1.55 GB a block), plus one event
// a block and a stream. The host arrays stay allocated (T21's layout), so host memory does not shrink. Host DRAM per
// resident parameter and step: 6 B (gradient and master read, master write, all through PCIe) instead of 22 B.
//
// SUROGATE_FORK_CPU_RESIDENT_STATE: unset, "" or "0" off (the default: the device memory goes to the state); "auto"
// every block that fits; "<N>" (N > 0, decimal digits) at most N blocks. Anything else throws std::invalid_argument
// naming the variable, at the grad store's streaming set-up (before the first step) and in surogate/_fork/
// switch_values.py when the configuration is built. SUROGATE_FORK_CPU_RESIDENT_STATE_MARGIN_MIB: device memory left free
// (default 2048). Needs SUROGATE_FORK_CPU_STEP_PIPELINE=1 (T122), one GPU, no capture, FP32 moments (not T38's 8-bit
// state); otherwise one stderr line says why nothing is resident.
//
// This header and fork/native/src/cpu_resident_state.cpp are plain C++ (no CUDA): every decision is made there, and the
// CUDA operations go through the Device interface. fork/native/src/cpu_resident_state.cu implements it with the
// kernel; fork/native/tests/host/cpu_resident_state_check.cpp implements it on the host, with deferred execution, and
// checks whole pipelined steps against upstream's loop.
#pragma once

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#if defined(__CUDACC__)
#define SUROGATE_FORK_T138_HD __host__ __device__ __forceinline__
#else
#define SUROGATE_FORK_T138_HD inline
#endif

namespace surogate_fork::cpu_resident_state {

inline constexpr const char* kEnv = "SUROGATE_FORK_CPU_RESIDENT_STATE";
inline constexpr const char* kMarginEnv = "SUROGATE_FORK_CPU_RESIDENT_STATE_MARGIN_MIB";
inline constexpr std::size_t kDefaultMarginMiB = 2048;

struct Mode {
    bool enabled = false;
    int max_layers = INT_MAX;  // "auto": no limit beyond what fits
};

// The switch value (nullptr: unset). Throws std::invalid_argument("<VAR>=<value> is not accepted: expected ...").
Mode parse_mode(const char* value);
// The margin in bytes (switch_value::count: decimal MiB, default 2048).
std::size_t parse_margin_bytes(const char* value);
// Both read once per process.
const Mode& mode();
std::size_t margin_bytes();

// The layer of a block parameter "blocks[N]...", or -1.
int block_layer(std::string_view name);

// The dtype pairs of upstream's FP32-moment branches (cpu_step_slot.cpp prepare_fp32_range).
enum class Kind : int {
    kF32Master_F32Grad = 0,   // cpu_adamw_step
    kF32Master_Bf16Grad = 1,  // cpu_adamw_step_bf16
    kBf16Master = 2,          // cpu_adamw_step_bf16_param (BF16 gradient)
    kUnsupported = 3,
};

// One slot of the CPU AdamW layout as the plan sees it.
struct SlotInfo {
    int layer = -1;  // block_layer(name); -1: not a block, never resident
    std::size_t n = 0;
    bool supported = false;  // a dtype pair adamw_elem covers and the slot size matches
};

// Device bytes of one slot's moments: two FP32 arrays, each rounded up to 256 bytes.
inline std::size_t slot_bytes(std::size_t n) {
    const std::size_t one = (n * sizeof(float) + 255) / 256 * 256;
    return 2 * one;
}

struct Plan {
    int layers = 0;          // blocks 0 .. layers-1 are resident
    std::size_t bytes = 0;   // their slot_bytes
    std::vector<std::size_t> slots;  // indices into the slot list, by block 0, 1, ... (slot order within a block)
    const char* stop = "";   // why the choice ended (log)
};

// Blocks 0, 1, 2, ... while each has at least one slot, all its slots are supported, its bytes fit what is left of
// `free_bytes - margin`, and fewer than `max_layers` were taken; the first block that fails ends the plan.
// `num_layers`: the model's block count (blocks without slots end the plan). Pure, for the host check.
Plan plan_layers(const std::vector<SlotInfo>& slots,
                 int num_layers,
                 std::size_t free_bytes,
                 std::size_t margin,
                 int max_layers);

// The scalars of one AdamW step, as cpu_adamw.cpp computes them before its loop.
struct Scalars {
    float lr;
    float beta1;
    float beta2;
    float one_minus_beta1;  // (1.0f - beta1), as the loop computes it
    float one_minus_beta2;
    float bc1;  // 1.0f - std::pow(beta1, float(step))
    float bc2;
    float eps;
    float wd_factor;  // 1.0f - lr * weight_decay
    float grad_scale;
};
Scalars scalars(float lr, float beta1, float beta2, int step, float eps, float weight_decay, float grad_scale);

// ---------------------------------------------------------------------------------------------------------------
// The element operations. On the device each is one correctly rounded IEEE operation that nvcc never contracts; the
// host versions are the same operations and give the same bits when the translation unit is compiled without
// contraction (-ffp-contract=off), which the host check does; production never runs them on the host.
SUROGATE_FORK_T138_HD float mul(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
SUROGATE_FORK_T138_HD float add(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}
SUROGATE_FORK_T138_HD float sub(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}
SUROGATE_FORK_T138_HD float div(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}
SUROGATE_FORK_T138_HD float sqrt_rn(float a) {
#if defined(__CUDA_ARCH__)
    return __fsqrt_rn(a);
#else
    return std::sqrt(a);
#endif
}

SUROGATE_FORK_T138_HD float bf16_to_f32(std::uint16_t h) {
    const std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

// cuda_bf16.hpp's host __float2bfloat16: every NaN -> 0x7fff, otherwise round to nearest even.
SUROGATE_FORK_T138_HD std::uint16_t f32_to_bf16(float f) {
#if defined(__CUDA_ARCH__)
    const std::uint32_t u = __float_as_uint(f);
#else
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
#endif
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fffu;
    return static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// One element of upstream's loop: p, m and v are updated in place, g is the widened gradient.
//   gi = g * grad_scale
//   m = beta1 * m + (1 - beta1) * gi
//   v = beta2 * v + (1 - beta2) * gi * gi          ((1 - beta2) * gi first, as C++ associates it)
//   p = p * wd_factor - lr * m_hat / (sqrt(v_hat) + eps)   with m_hat = m / bc1, v_hat = v / bc2
SUROGATE_FORK_T138_HD void adamw_elem(float& p, float g, float& m, float& v, const Scalars& s) {
    const float gi = mul(g, s.grad_scale);
    m = add(mul(s.beta1, m), mul(s.one_minus_beta1, gi));
    v = add(mul(s.beta2, v), mul(mul(s.one_minus_beta2, gi), gi));
    const float m_hat = div(m, s.bc1);
    const float v_hat = div(v, s.bc2);
    p = sub(mul(p, s.wd_factor), div(mul(s.lr, m_hat), add(sqrt_rn(v_hat), s.eps)));
}

// The element loop of one slot over [first, first + count), as the kernel runs it per element (and the host check's
// emulation runs it serially). p: float* (FP32 master) or uint16_t* (BF16 master); g: float* or uint16_t*.
SUROGATE_FORK_T138_HD void step_one(Kind kind, void* p, const void* g, float* m, float* v, std::size_t i,
                                    const Scalars& s) {
    if (kind == Kind::kBf16Master) {
        auto* pb = static_cast<std::uint16_t*>(p);
        float pi = bf16_to_f32(pb[i]);
        adamw_elem(pi, bf16_to_f32(static_cast<const std::uint16_t*>(g)[i]), m[i], v[i], s);
        pb[i] = f32_to_bf16(pi);
    } else if (kind == Kind::kF32Master_Bf16Grad) {
        adamw_elem(static_cast<float*>(p)[i], bf16_to_f32(static_cast<const std::uint16_t*>(g)[i]), m[i], v[i], s);
    } else {
        adamw_elem(static_cast<float*>(p)[i], static_cast<const float*>(g)[i], m[i], v[i], s);
    }
}

// Whether the kernel takes its vector path (groups of eight elements through 16-byte loads and stores, then the tail
// element by element) rather than step_one per element: every pointer must be 16-byte aligned. The CUDA Device decides
// with this function; the GPU test requires it to hold for its aligned case, so that case cannot fall back silently.
inline bool vector_path(const void* p, const void* g, const float* m, const float* v) {
    const auto aligned16 = [](const void* ptr) { return (reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0; };
    return aligned16(p) && aligned16(g) && aligned16(m) && aligned16(v);
}

// ---------------------------------------------------------------------------------------------------------------
// The CUDA operations T138 needs. cpu_resident_state.cu implements them with a stream, one event per block and the
// kernel; the host check implements them on the host with deferred execution (work runs only when waited for).
class Device {
public:
    virtual ~Device() = default;
    // cudaMemGetInfo's free bytes.
    virtual std::size_t free_bytes() = 0;
    // Device memory for the moments; nullptr on failure (no exception).
    virtual float* allocate(std::size_t bytes) = 0;
    virtual void release(float* base) = 0;
    // The device pointer of a mapped pinned host buffer; nullptr when it has none.
    virtual void* mapped(void* host) = 0;
    // The stream waits for everything `main_stream` has been given so far.
    virtual void follow(void* main_stream) = 0;
    // Host array -> device array (n floats), and back (host waits).
    virtual void upload(float* dev, const float* host, std::size_t n) = 0;
    virtual void download(float* host, const float* dev, std::size_t n) = 0;
    // One slot's update on the stream: every element through step_one.
    virtual void step(Kind kind, void* p, const void* g, float* m, float* v, std::size_t n, const Scalars& s) = 0;
    // Records block `layer`'s event after its slots.
    virtual void end_layer(int layer) = 0;
    // The host waits for block `layer`'s event; `stream` waits for it (no host wait).
    virtual void wait_layer(int layer) = 0;
    virtual void wait_layer_on(int layer, void* stream) = 0;
    // The host waits for everything on the stream.
    virtual void drain() = 0;
};

// What launch() reads of the optimizer: the slots (T21's layout), the moments and two lookups that return the master
// and the host gradient of a parameter name (DslWeightManager::get_master, DslGradStore::get_cpu_grad).
struct TensorRef {
    void* data = nullptr;
    int dtype = -1;  // ETensorDType value
    std::size_t nelem = 0;
};
struct StepSlot {
    std::string name;
    std::size_t offset = 0;
    std::size_t n = 0;
};
struct StepInputs {
    const void* owner = nullptr;  // the CPU AdamW checkpoint object: keys the slots start_step leaves out
    bool eight_bit = false;       // T38's state: nothing is resident
    bool loops_qualify = false;   // cpu_adamw_simd_supported(): upstream's loop does not fuse multiply-adds
    const std::vector<StepSlot>* slots = nullptr;
    std::vector<float>* m = nullptr;
    std::vector<float>* v = nullptr;
    std::function<TensorRef(const std::string&)> master_of;
    std::function<TensorRef(const std::string&)> grad_of;
    int num_layers = 0;  // blocks in the model (the highest block index of the slots + 1 when 0)
    int fp32_code = -1;  // ETensorDType::FP32 and ::BF16 as ints (this header does not include the tensor headers)
    int bf16_code = -1;
    float lr = 0.f, beta1 = 0.f, beta2 = 0.f, eps = 0.f, weight_decay = 0.f, grad_scale = 1.f;
    int step = 1;
};

// The resident blocks of one optimizer (AdamW8BitOptimizer's Impl owns it; launch() creates it at the first step).
class Resident;
struct ResidentDeleter {
    void operator()(Resident* r) const noexcept;
};
using Holder = std::unique_ptr<Resident, ResidentDeleter>;

// The kinds a dtype pair maps to (ETensorDType values: FP32 and BF16 as passed in).
Kind kind_of(int master_dtype, int grad_dtype, int fp32_code, int bf16_code);

// The step's T138 part, before start_step(): plans at the first call (with `make_device`), then validates every slot,
// uploads the moments if the host holds the newer ones, and enqueues the resident slots' kernels after `main_stream`.
// Validation failure (a slot whose size or dtype upstream's loop would refuse) gives the moments back to the host and
// ends T138 for this optimizer, so start_step() throws upstream's error with upstream's state. Does nothing when the
// switch is off.
void step(Holder& holder,
          const StepInputs& in,
          const std::function<std::unique_ptr<Device>()>& make_device,
          void* main_stream);

// Whether `owner`'s slot `name` is resident (start_step() leaves it out of T122's jobs).
bool owns_slot(const void* owner, const std::string& name);
// The host waits for a resident master's last update (T122's wait_master calls it); no-op for other masters.
void wait_master(const void* master);
// `stream` waits for a resident master's last update; false when `master` is not resident.
bool wait_master_on(const void* master, void* stream);
// The host waits for every resident update in flight.
void drain();
// T21's containers: before `data` (an m or v array) is read, the device copies of its resident slots go back to it.
void moments_to_host(const std::vector<float>* data);
// T21's load: the host arrays are now the newer copies (the device copies are first given back, so the moments the
// load does not overwrite stay current); the next step uploads them.
void host_moments_changed();
// Resident blocks in this process (tests and logs).
int resident_layers();

// The grad store's streaming set-up: reads (and refuses) both values now, and says once why the switch does nothing
// when T122 is off or the run has more than one GPU.
void announce_setup(bool pipeline_on, int num_shards);
// The reason lines (each printed once per process).
void say_once(const std::string& line);

}  // namespace surogate_fork::cpu_resident_state

struct CUstream_st;  // cudaStream_t is CUstream_st* (cuda_runtime_api.h)
namespace surogate_fork::cpu_resident_state {
// The CUDA Device (fork/native/src/cpu_resident_state.cu).
std::unique_ptr<Device> make_cuda_device();
}  // namespace surogate_fork::cpu_resident_state
