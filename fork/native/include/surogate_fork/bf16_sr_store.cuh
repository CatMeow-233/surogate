// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Opt-in stochastic rounding of the BF16 master weights in the flash 8-bit AdamW (fork ledger T70).
//
// Upstream's kFlashAdamW8bitKernel and kFlashAdamW8bitMultiTensorKernel (csrc/src/runtime/optimizers/
// flash_adamw_8bit.cu) compute the updated parameter in FP32 and store it as `p[idx] = T(param)`: round to nearest
// for a BF16 master, which is what a full fine-tune gets when master_dtype is left at the model dtype. An update
// smaller than half a BF16 ulp is lost (|w| ~ 0.02 has an ulp of 1.2e-4, an lr 1e-6 Adam step moves it by ~1e-6).
// With SUROGATE_FORK_ADAMW8_SR_MASTER=1 the BF16 stores round stochastically instead:
//
//     bits(SR(x)) = (bits(x) + r) >> 16,   r uniform on {0, ..., 65535}
//
// Unbiased, exactly: write bits(x) = 65536 h + l with 0 <= l < 65536. The sum carries into h + 1 iff r >= 65536 - l,
// which has probability l / 65536. The BF16 values with patterns h and h + 1 are one BF16 ulp u apart (also when
// h + 1 starts the next binade: the step from the largest mantissa to the next power of two is u of the lower
// binade), and x = value(h) + u l / 65536 because FP32 extends the BF16 mantissa by those 16 bits at the same
// exponent. So E[SR(x)] = value(h) + u l / 65536 = x for every finite x, both signs (the pattern is sign and
// magnitude, so the magnitude is rounded), subnormals included. A BF16-representable x (l = 0) is never moved.
//
// r is a counter-based hash of (seed, tensor salt, optimizer step, element), nothing else: no state, no counter,
// nothing to checkpoint. A resumed run passes the same step numbers (the trainer resumes `step` from the checkpoint
// and the graphed step reads it from the device-resident opt_step that is rewritten before every replay), so it
// draws the same noise as an uninterrupted run; every graph replay draws fresh noise because the step changes.
// This is why the step is keyed directly and the T24 graph-generation counter (sr_graph_generation.cuh, not
// checkpointed) is not used.
//
// Keys: the single-tensor kernel gets the FNV-1a hash of the parameter's name as salt and the index of its first
// element in the whole master as elem_base (a ZeRO-1 partition slice passes its offset), so the noise of an element
// does not depend on how the masters are laid out or split. The multi-tensor (LoRA) kernel mixes the tensor index
// into a fixed salt. The seed is SUROGATE_FORK_ADAMW8_SR_SEED (default 0).
//
// Not covered: FP16 masters (the optimizer refuses them), FP32 masters (nothing to round), the CPU AdamW of
// cpu_training (csrc/src/runtime/optimizers/cpu_adamw.cpp) and the full-precision AdamW (adamw.cu).
//
// Host and device: everything below compiles with nvcc and with a host C++17 compiler
// (fork/native/tests/host/bf16_sr_store_check.cpp checks it on the CPU).

#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

#if defined(__CUDACC__)
#define SUROGATE_FORK_SR_HD __host__ __device__ __forceinline__
#else
#define SUROGATE_FORK_SR_HD inline
#endif

namespace surogate_fork::bf16_sr {

/// Identifies the noise stream of one tensor. Passed by value to the kernels.
struct MasterSrKey {
    uint32_t seed = 0;       ///< SUROGATE_FORK_ADAMW8_SR_SEED
    uint32_t salt = 0;       ///< name_salt(parameter name), or kLoraSalt for the multi-tensor kernel
    uint64_t elem_base = 0;  ///< index of the tensor's element 0 in the whole master
};

/// Salt of the multi-tensor (LoRA) kernel; the tensor index is mixed into it.
constexpr uint32_t kLoraSalt = 0x4C6F5241u;  // "LoRA"

/// lowbias32 (C. Wellons, "Prospecting for hash functions"): a bijection of uint32 with near-ideal avalanche.
SUROGATE_FORK_SR_HD uint32_t mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

/// The per-launch word: one value for every element of a tensor at one optimizer step.
SUROGATE_FORK_SR_HD uint32_t step_word(uint32_t seed, uint32_t salt, uint32_t step) {
    return mix32(mix32(mix32(seed ^ 0x9E3779B9u) ^ salt) ^ step);
}

/// The salt of tensor `tensor_index` of the multi-tensor kernel.
SUROGATE_FORK_SR_HD uint32_t tensor_salt(uint32_t salt, uint32_t tensor_index) {
    return salt ^ mix32(tensor_index + 0x632BE5ABu);
}

/// 16 random bits for element `elem` under `word` (two keyed rounds, so that the streams of two steps are not
/// index shifts of one another).
SUROGATE_FORK_SR_HD uint32_t noise16(uint32_t word, uint64_t elem) {
    uint32_t h = mix32(static_cast<uint32_t>(elem) ^ word);
    h = mix32(h ^ static_cast<uint32_t>(elem >> 32) ^ (word * 0x9E3779B9u + 0x7F4A7C15u));
    return h >> 16;
}

SUROGATE_FORK_SR_HD uint32_t float_bits(float x) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(x);
#else
    uint32_t b;
    std::memcpy(&b, &x, sizeof(b));
    return b;
#endif
}

/// BF16 bit pattern of x rounded stochastically with the 16 random bits r16 (see the file comment). Inf stays inf;
/// a NaN stays a NaN (quiet bit set, as the RN cast makes it). A finite x above the largest BF16 rounds to inf with
/// probability l / 65536, as the expectation demands.
SUROGATE_FORK_SR_HD uint16_t bf16_bits_stochastic(float x, uint32_t r16) {
    const uint32_t b = float_bits(x);
    if ((b & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((b >> 16) | ((b & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    return static_cast<uint16_t>((b + (r16 & 0xFFFFu)) >> 16);
}

/// The 16 noise bits of element `elem` of a tensor with key `key` at optimizer step `step`.
SUROGATE_FORK_SR_HD uint32_t element_noise(const MasterSrKey& key, uint32_t step, uint64_t elem) {
    return noise16(step_word(key.seed, key.salt, step), key.elem_base + elem);
}

// Host side (nvcc parses these in its device pass too, so they are not hidden behind __CUDA_ARCH__).

/// FNV-1a over the parameter name: the per-tensor salt of the single-tensor kernel.
inline uint32_t name_salt(std::string_view name) {
    uint32_t h = 0x811C9DC5u;
    for (const char c : name) {
        h ^= static_cast<unsigned char>(c);
        h *= 0x01000193u;
    }
    return h;
}

/// SUROGATE_FORK_ADAMW8_SR_MASTER=1: BF16 masters of the flash 8-bit AdamW round stochastically. Read once per
/// process; any other value (or unset) keeps upstream's round-to-nearest store.
inline bool sr_master_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("SUROGATE_FORK_ADAMW8_SR_MASTER");
        if (!v || !*v || std::string_view(v) == "0") return false;
        if (std::string_view(v) == "1") return true;
        throw std::invalid_argument(std::string("SUROGATE_FORK_ADAMW8_SR_MASTER must be 0 or 1, got '") + v + "'");
    }();
    return enabled;
}

/// SUROGATE_FORK_ADAMW8_SR_SEED: a uint32 (decimal or 0x hex), default 0. Read once per process.
inline uint32_t sr_master_seed() {
    static const uint32_t seed = [] {
        const char* v = std::getenv("SUROGATE_FORK_ADAMW8_SR_SEED");
        if (!v || !*v) return uint32_t{0};
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(v, &end, 0);
        if (end == v || *end != '\0' || parsed > 0xFFFFFFFFull || v[0] == '-') {
            throw std::invalid_argument(std::string("SUROGATE_FORK_ADAMW8_SR_SEED must be a uint32, got '") + v + "'");
        }
        return static_cast<uint32_t>(parsed);
    }();
    return seed;
}

/// The key for a single-tensor launch, or none (nullptr semantics: has_value false) when the switch is off.
struct OptionalKey {
    bool has_value = false;
    MasterSrKey key{};
    const MasterSrKey* get() const {
        return has_value ? &key : nullptr;
    }
};

inline OptionalKey master_key(std::string_view name, uint64_t elem_base) {
    OptionalKey out;
    if (!sr_master_enabled()) return out;
    out.has_value = true;
    out.key = MasterSrKey{sr_master_seed(), name_salt(name), elem_base};
    return out;
}

/// The multi-tensor (LoRA) kernel's key, or nullptr when the switch is off.
inline const MasterSrKey* lora_key() {
    static const OptionalKey key = [] {
        OptionalKey out;
        if (sr_master_enabled()) {
            out.has_value = true;
            out.key = MasterSrKey{sr_master_seed(), kLoraSalt, 0};
        }
        return out;
    }();
    return key.get();
}

}  // namespace surogate_fork::bf16_sr
