// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// 8-bit AdamW state for the cpu_training step (fork ledger T38): the codec and update rule of the GPU path's
// flash_adamw_8bit kernel (csrc/src/runtime/optimizers/flash_adamw_8bit.cu, kFlashAdamW8bitKernel), as host loops.
//
// Upstream's step_cpu_streaming keeps FP32 m and v (8 B/param, 65.5 GB at Qwen3-8B) even though the run selected
// adamw_8bit. With SUROGATE_FORK_CPU_ADAMW_8BIT=1 the CPU step keeps, per master of n elements:
//   m  int8  [n]        softsign code of m / absmax(|m|) of its 32-element group, in [-127, 127]
//   v  uint8 [n]        linear code of sqrt(v) / absmax(sqrt(v)) of its group, in [0, 255]
//   ms FP16  [groups]   absmax(|m|) of each group (at least 1e-12 before the FP16 rounding)
//   vs FP16  [groups]   absmax(sqrt(v)) of each group
// groups = ceil(n / 32), counted from the master's first element, as the device kernel counts them; 2.125 B/param.
//
// One step, per element, is the device kernel's expression (phases 1-4 there):
//   g = grad * grad_scale; a non-finite grad (before the scaling) sets g = m = v = 0 for the element;
//   m = beta1 * decode(m) + (1 - beta1) * g;  v = beta2 * decode(v) + (1 - beta2) * g * g;
//   if g != 0 or m != 0: p -= lr * (m / bc1) / (sqrt(v / bc2) + eps), then p *= 1 - lr * wd when wd > 0;
//   (the update uses the unquantized m and v; the master is stored back either way)
//   requantize m and v with the group absmax of the new values.
// It differs from upstream's FP32-state CPU loop (cpu_adamw.cpp) beyond the quantization: decay after the Adam
// term instead of before it (a difference of lr^2 * wd * update), elements with g = m = 0 are not decayed, and a
// non-finite gradient element resets its state instead of making it NaN.
//
// Arithmetic: the kernel's expressions in its order, with each division by a value that is constant over the call
// or over a group (127 and 255 in the decode, bc1 and bc2, the two group absmaxes in the requantization) replaced
// by a multiplication with its reciprocal, computed once. That leaves three divisions per element (the inverse
// softsign of the decode, the Adam update, the softsign of the encode) instead of nine; the replaced quotients can
// differ from the IEEE quotient in the last bit, and so can a code at a rounding boundary. The GPU build is not IEEE
// either: nvcc runs with --use_fast_math (approximate division and square root, flush to zero), contracts
// multiply-adds, and the kernel computes the bias corrections with __powf. CPU and GPU states therefore agree within
// those approximations only, and a state moved from one to the other is not bit-identical.
//
// Bits: each element is computed by one thread in a fixed order of IEEE operations, so the result does not depend
// on the team size, the chunking or the clone (x86-64-v4, AVX2, baseline), up to a NaN payload in an FP32 master.
// fork/native/cmake/cpu_step_kernels.cmake compiles the source with -fno-math-errno -ffp-contract=off, so no clone
// fuses a multiply-add. The host contract (fork/native/openmp-contract/cpu_adamw8bit_check.cpp) checks this against
// a scalar reference built separately, once with the clones (the one the CPU selects) and once per ISA of the clone
// set built without clones (cpu-adamw8bit-contract-<isa>, skipped where the CPU lacks the ISA).
// fork/patches/tests/native/test_cpu_adamw8bit_device.py compiles kFlashAdamW8bitKernel itself as host C++ (IEEE
// arithmetic): it bounds the difference to this build, and requires the kernel's bits from a build of this source
// with SUROGATE_FORK_FLASH8_EXACT_DIVISION (the kernel's divisions instead of the reciprocals; test builds only).
#pragma once

#include <cstddef>
#include <cstdint>

namespace surogate_fork {

inline constexpr std::size_t kFlash8Group = 32;  // FLASH_ADAMW8BIT_GROUP_SIZE

[[nodiscard]] constexpr std::size_t flash8_groups(std::size_t n) {
    return (n + kFlash8Group - 1) / kFlash8Group;
}

// SUROGATE_FORK_CPU_ADAMW_8BIT=1 (T38), read once per process: exactly "1" turns the 8-bit CPU state on.
bool cpu_adamw_8bit_enabled();

// The scalars of one step. bc1/bc2 are 1 - beta^step as cpu_adamw.cpp computes them (std::pow in float).
struct Flash8Step {
    float lr;
    float beta1;
    float beta2;
    float bc1;
    float bc2;
    float eps;
    float weight_decay;
    float grad_scale;
};

// One master's state; all four arrays belong to the same master, ms/vs hold flash8_groups(n) entries.
struct Flash8State {
    std::int8_t* m;
    std::uint8_t* v;
    std::uint16_t* ms;  // FP16 bits
    std::uint16_t* vs;  // FP16 bits
};

// One step over a master of n elements, on the calling thread's OmpTeam team (T5). Each returns the team size.
int flash8_step_f32(float* param, const float* grad, const Flash8State& st, std::size_t n, const Flash8Step& s);
int flash8_step_bf16_grad(float* param,
                          const void* grad_bf16,
                          const Flash8State& st,
                          std::size_t n,
                          const Flash8Step& s);
int flash8_step_bf16_param(void* param_bf16,
                           const void* grad_bf16,
                           const Flash8State& st,
                           std::size_t n,
                           const Flash8Step& s);

// The state kInitFlashAdamW8bitState writes: zero codes, scales FP16(1e-7).
void flash8_init(const Flash8State& st, std::size_t n);

// Decoded m and v, as phase 1 of a step reads them (for tests and diagnostics).
void flash8_decode(const Flash8State& st, std::size_t n, float* m_out, float* v_out);

// FP16 conversions of the codec: float -> FP16 rounds to nearest even (overflow to infinity, subnormals kept, NaN
// stays NaN), FP16 -> float is exact. Exposed for the exhaustive test.
std::uint16_t flash8_f32_to_f16(float f);
float flash8_f16_to_f32(std::uint16_t h);

}  // namespace surogate_fork
