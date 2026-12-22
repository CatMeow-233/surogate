// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// The fork's FP32-normaliser sampler kernels (ledger T42), selected by SUROGATE_SERVE_SAMPLER_FP32=1 in
// csrc/src/serve/ops/launcher/sampling.cu and, through surogate_fork/sampler_fp32_speculative.cuh,
// csrc/src/serve/ops/launcher/speculative_round.cu.
//
// sampling_wide_fp32_kernel and speculative_accept_wide_fp32_kernel are upstream's sampling_wide_kernel
// (ops/kernel/sampling_sorted.cuh) and speculative_accept_wide_kernel (ops/kernel/speculative_round.cuh) with two
// device functions swapped:
//
//   sampling_untruncated_exact -> sampling_untruncated_fp32
//   sampling_sorted            -> sampling_sorted_fp32
//
// Both keep upstream's route selection, tie order, Gumbel keys, RNG purposes and outputs. What changes:
//
// - Every per-token mass term is surogate_fork::sampler::mass_term (FP32, error-free argument, see sampler_fp32.h)
//   accumulated per thread with CompensatedSum, instead of exp((double(x) - max) / T) summed in double. The 256-way
//   reduction (exact_sum) and the 256-entry scan of the nucleus route stay in double.
// - The nucleus boundary: upstream's thread holding the boundary rescanned its contiguous segment alone, one FP64
//   exp per element (support / 256 elements, 501 at a 128,256-token vocabulary). Here the whole block rescans that
//   segment 256 elements at a time with a double inclusive scan and takes the first element whose cumulative mass
//   reaches top_p * total. Upstream's fallback is kept: if rounding leaves the target unreached at the segment's end,
//   the support ends there and the normaliser is the rescanned cumulative mass.
//
// Results: the sampled token is the same Gumbel-max draw over the same support, so it is bit-identical whenever the
// nucleus boundary is; the boundary can differ only when the exact cumulative mass lies within the decision band
// (sampler_fp32.h). Where the boundary agrees, candidate probabilities, and with them speculative accept decisions,
// differ in the low bits (bound in sampler_fp32.h); where it differs, the support and with it p differ. Hence the
// switch is off by default.
//
// Upstream changes to the copied kernels must be mirrored here: fork/patches/tests/native/test_sampler_fp32.py pins
// a digest of upstream's four copied functions and fails when one changes.

#pragma once

#include "ops/kernel/sampling_sorted.cuh"
#include "surogate_fork/sampler_fp32.h"

#include <climits>

namespace surogate_fork::sampler {

using sinfer::ops::ExactSample;
using sinfer::ops::ExactSamplingScratch;
using sinfer::ops::SamplingConfig;
using sinfer::ops::SortedSamplingScratch;
using sinfer::ops::kSamplerBlock;

struct SortedFp32Scratch {
    SortedSamplingScratch base;
    double running;  // cumulative mass before the chunk being rescanned
    int boundary;    // thread whose segment holds the nucleus boundary, -1 when none qualified
    int hit;         // first index of the chunk whose cumulative mass reaches the target
};

// sampling_untruncated_exact with FP32 mass terms (see the file comment). The token draw is upstream's.
__device__ inline ExactSample sampling_untruncated_fp32(
    const __nv_bfloat16* logits, int domain, const SamplingConfig& cfg, int position, int purpose,
    ExactSamplingScratch& scratch, int candidate = -1, int excluded = -1,
    const int32_t* overlay = nullptr, int overlay_len = 0) {
    using namespace sinfer::ops;
    float max = -CUDART_INF_F;
    for (int v = threadIdx.x; v < domain; v += blockDim.x) {
        max = fmaxf(max, sampling_adjusted_logit(__bfloat162float(logits[v]), v, cfg, overlay, overlay_len));
    }
    max = exact_max(max, scratch);
    const float floor = cfg.min_p > 0 ? max + cfg.temperature * logf(cfg.min_p) : -CUDART_INF_F;
    const ExpScale scale = exp_scale(cfg.temperature);
    CompensatedSum part;
    unsigned long long best = 0;
    for (int v = threadIdx.x; v < domain; v += blockDim.x) {
        const float x = sampling_adjusted_logit(__bfloat162float(logits[v]), v, cfg, overlay, overlay_len);
        if (!isfinite(x) || x < floor) { continue; }
        part.add(mass_term(x, max, scale));
        if (v != excluded) {
            const auto key = sampling_sort_key((x - max) / cfg.temperature + sampling_gumbel(cfg.seed, position, purpose, v), v);
            if (key > best) { best = key; }
        }
    }
    const double total = exact_sum(part.value(), scratch);
    best = sampling_block_max_key(best, scratch.keys);
    float p = 0;
    if (candidate >= 0 && candidate < domain) {
        const float x = sampling_adjusted_logit(__bfloat162float(logits[candidate]), candidate, cfg, overlay, overlay_len);
        if (isfinite(x) && x >= floor && total > 0) { p = probability(mass_term(x, max, scale), total); }
    }
    return {sampling_key_index(best), p};
}

// sampling_sorted with FP32 mass terms and a block-parallel boundary rescan (see the file comment).
__device__ inline ExactSample sampling_sorted_fp32(const unsigned long long* sorted, int domain,
    const SamplingConfig& cfg, int position, int purpose, SortedFp32Scratch& fork_scratch,
    unsigned long long candidate_key = 0, int excluded = -1) {
    using namespace sinfer::ops;
    SortedSamplingScratch& scratch = fork_scratch.base;
    if (!sorted[0]) { return {INT_MAX, 0}; }
    const float maximum = sampling_key_float(sorted[0]);
    const ExpScale scale = exp_scale(cfg.temperature);
    if (threadIdx.x == 0) {
        int low = 0, high = cfg.top_k > 0 ? min(domain, cfg.top_k) : domain;
        const float floor = cfg.min_p > 0 ? maximum + cfg.temperature * logf(cfg.min_p) : -CUDART_INF_F;
        while (low < high) {
            const int mid = low + (high - low) / 2;
            if (sorted[mid] && sampling_key_float(sorted[mid]) >= floor) { low = mid + 1; }
            else { high = mid; }
        }
        scratch.support = low;
        scratch.normalizer = 1;
        fork_scratch.boundary = -1;
    }
    __syncthreads();
    if (cfg.top_p < 1 || candidate_key) {
        const int segment = div_up(scratch.support, kSamplerBlock);
        const int begin = threadIdx.x * segment, end = min(begin + segment, scratch.support);
        CompensatedSum part;
        for (int i = begin; i < end; ++i) { part.add(mass_term(sampling_key_float(sorted[i]), maximum, scale)); }
        scratch.mass[threadIdx.x] = part.value();
        __syncthreads();
        // Inclusive scan of contiguous segment masses locates the nucleus boundary.
        for (int step = 1; step < kSamplerBlock; step *= 2) {
            const double add = threadIdx.x >= step ? scratch.mass[threadIdx.x - step] : 0;
            __syncthreads();
            scratch.mass[threadIdx.x] += add;
            __syncthreads();
        }
        const double total = scratch.mass[kSamplerBlock - 1];
        const double prefix = threadIdx.x ? scratch.mass[threadIdx.x - 1] : 0;
        if (cfg.top_p < 1) {
            const double target = fmax(double(cfg.top_p) * total, 1e-300);
            if (prefix < target && scratch.mass[threadIdx.x] >= target) {
                fork_scratch.boundary = threadIdx.x;
                fork_scratch.running = prefix;
            }
            __syncthreads(); // boundary and running are published; mass is free for the rescan
            const int owner = fork_scratch.boundary;
            if (owner >= 0) {
                const int first = owner * segment, last = min(first + segment, scratch.support);
                double running = fork_scratch.running;
                bool reached = false;
                for (int base = first; base < last; base += kSamplerBlock) {
                    const int i = base + static_cast<int>(threadIdx.x);
                    const double term = i < last ? double(mass_term(sampling_key_float(sorted[i]), maximum, scale)) : 0.0;
                    __syncthreads(); // every thread has read the previous chunk's mass and hit
                    scratch.mass[threadIdx.x] = term;
                    if (threadIdx.x == 0) { fork_scratch.hit = INT_MAX; }
                    __syncthreads();
                    for (int step = 1; step < kSamplerBlock; step *= 2) {
                        const double add = threadIdx.x >= step ? scratch.mass[threadIdx.x - step] : 0;
                        __syncthreads();
                        scratch.mass[threadIdx.x] += add;
                        __syncthreads();
                    }
                    const double cumulative = running + scratch.mass[threadIdx.x];
                    if (i < last && cumulative >= target) { atomicMin(&fork_scratch.hit, i); }
                    __syncthreads();
                    const int hit = fork_scratch.hit;
                    if (hit != INT_MAX) {
                        if (i == hit) {
                            scratch.support = i + 1;
                            scratch.normalizer = cumulative;
                        }
                        reached = true;
                        break; // uniform: every thread read the same hit
                    }
                    running += scratch.mass[kSamplerBlock - 1];
                }
                if (!reached && threadIdx.x == 0) {
                    scratch.support = last;
                    scratch.normalizer = running;
                }
            }
        } else if (threadIdx.x == 0) { scratch.normalizer = total; }
        __syncthreads();
    }
    unsigned long long best = 0;
    for (int i = threadIdx.x; i < scratch.support; i += kSamplerBlock) {
        const auto key = sorted[i];
        const int token = sampling_key_index(key);
        if (token == excluded) { continue; }
        const auto draw = sampling_sort_key((sampling_key_float(key) - maximum) / cfg.temperature +
            sampling_gumbel(cfg.seed, position, purpose, token), token);
        if (draw > best) { best = draw; }
    }
    best = sampling_block_max_key(best, scratch.warp_keys);
    float p = 0;
    if (candidate_key && scratch.support && candidate_key >= sorted[scratch.support - 1]) {
        p = probability(mass_term(sampling_key_float(candidate_key), maximum, scale), scratch.normalizer);
    }
    return {sampling_key_index(best), p};
}

// sampling_wide_kernel with sampling_sorted_fp32.
static __global__ void sampling_wide_fp32_kernel(const __nv_bfloat16* logits, const unsigned long long* sorted,
    int32_t* out, const SamplingConfig* configs, const int32_t* positions, int purpose, int domain, int physical_rows) {
    using namespace sinfer::ops;
    const int row = blockIdx.x;
    const SamplingConfig cfg = configs[row];
    if (!sampling_filtered_wide(cfg)) { return; }
    __shared__ SortedFp32Scratch scratch;
    const auto* keys = sorted ? sorted + int64_t(row) * domain :
        sampling_sort_local(logits + int64_t(row) * physical_rows, domain, cfg, scratch.base);
    const SampleKey key = sample_key(cfg, positions[row], purpose);
    const auto result = sampling_sorted_fp32(keys, domain, cfg, key.position, key.purpose, scratch);
    if (threadIdx.x == 0) {
        out[row] = result.token;
        if (cfg.token_counts && result.token < domain) { atomicAdd(cfg.token_counts + result.token, 1); }
    }
}

// The sampling launcher's only change: `select(sampling_wide_kernel)<<<...>>>(...)` launches the fork kernel with the
// same grid, block and arguments when SUROGATE_SERVE_SAMPLER_FP32=1, and upstream's kernel otherwise. The signatures
// must stay equal, so an upstream signature change fails to compile here instead of launching with other arguments.
// Internal linkage, like the kernels it returns: every translation unit that includes this header gets its own.
using WideKernel = decltype(&sinfer::ops::sampling_wide_kernel);

static inline WideKernel select(WideKernel upstream) {
    return sampler_fp32_enabled() ? &sampling_wide_fp32_kernel : upstream;
}

} // namespace surogate_fork::sampler
