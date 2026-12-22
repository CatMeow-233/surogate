// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// The speculative half of the fork's FP32-normaliser sampler (ledger T42): speculative_accept_wide_fp32_kernel,
// upstream's speculative_accept_wide_kernel (ops/kernel/speculative_round.cuh) with sampling_untruncated_fp32 and
// sampling_sorted_fp32 (surogate_fork/sampler_fp32.cuh). A separate header because upstream's kernel has external
// linkage and is defined in speculative_round.cuh, which only csrc/src/serve/ops/launcher/speculative_round.cu may
// include.

#pragma once

#include "ops/kernel/speculative_round.cuh"
#include "surogate_fork/sampler_fp32.cuh"

namespace surogate_fork::sampler {

// speculative_accept_wide_kernel with sampling_untruncated_fp32 and sampling_sorted_fp32.
static __global__ void speculative_accept_wide_fp32_kernel(
    const __nv_bfloat16* logits, const int32_t* drafts, const int32_t* extents,
    int32_t* lengths, int32_t* anchors, int32_t* tokens, int32_t* counts, int32_t* accepted,
    const SamplingConfig* configs, int domain, int physical_rows, int k,
    const unsigned long long* sorted, size_t sorted_row_stride) {
    using namespace sinfer::ops;
    const int row = blockIdx.x, width = k + 1;
    const SamplingConfig cfg = configs[row];
    if (!sampling_wide(cfg)) { return; }
    const int extent = min(k, max(0, extents[row]));
    const int length = lengths[row];
    const auto* row_drafts = drafts + row * k;
    __shared__ union { ExactSamplingScratch untruncated; SortedFp32Scratch filtered; } scratch;
    __shared__ int stop;
    __shared__ int produced;
    for (int col = 0; col <= extent; ++col) {
        const int draft = col < extent ? row_drafts[col] : -1;
        const int purpose = col < extent ? kSamplePurposeSpeculativeCorrection : kSamplePurposeSpeculativeBonus;
        const auto* column = logits + (int64_t(row) * width + col) * physical_rows;
        ExactSample result;
        if (sampling_untruncated(cfg)) {
            result = sampling_untruncated_fp32(column, domain, cfg, length + col + 1,
                purpose, scratch.untruncated, draft, draft, row_drafts, col);
        } else {
            const auto* keys = sorted ? reinterpret_cast<const unsigned long long*>(
                reinterpret_cast<const char*>(sorted) + row * sorted_row_stride) + int64_t(col) * domain :
                sampling_sort_local(column, domain, cfg, scratch.filtered.base, row_drafts, col);
            const float x = draft >= 0 && draft < domain ? sampling_adjusted_logit(
                __bfloat162float(column[draft]), draft, cfg, row_drafts, col) : -CUDART_INF_F;
            result = sampling_sorted_fp32(keys, domain, cfg, length + col + 1, purpose, scratch.filtered,
                isfinite(x) ? sampling_sort_key(x, draft) : 0, draft);
        }
        if (threadIdx.x == 0) {
            const bool keep = col < extent && sampling_uniform(cfg.seed, length + col + 1,
                kSamplePurposeSpeculativeAccept, 0) < result.candidate_probability;
            tokens[row * width + col] = keep ? draft : result.token;
            stop = !keep;
            produced = col + 1;
        }
        __syncthreads();
        if (stop) { break; }
    }
    if (threadIdx.x == 0) {
        counts[row] = produced;
        accepted[row] = produced - 1;
        anchors[row] = tokens[row * width + produced - 1];
        lengths[row] = length + produced;
        for (int i = produced; i < width; ++i) { tokens[row * width + i] = 0; }
        if (cfg.token_counts) {
            for (int i = 0; i < produced; ++i) {
                const int token = tokens[row * width + i];
                if (token >= 0 && token < domain) { atomicAdd(cfg.token_counts + token, 1); }
            }
        }
    }
}

// The speculative launcher's only change, as select(WideKernel) in sampler_fp32.cuh.
using AcceptWideKernel = decltype(&sinfer::ops::speculative_accept_wide_kernel);

static inline AcceptWideKernel select(AcceptWideKernel upstream) {
    return sampler_fp32_enabled() ? &speculative_accept_wide_fp32_kernel : upstream;
}

} // namespace surogate_fork::sampler
