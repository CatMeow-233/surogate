// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// The split-row full-vocabulary sampler kernels and their launch hook (ledger T128; design in sampler_split_row.h).
//
// sample_batch_launch (csrc/src/serve/ops/launcher/sampling.cu) calls launch() where it launched
// sampling_full_vocab_kernel; launch() returns false with the switch off, and the launcher then launches upstream's
// kernel as before. With the switch on it launches split_row_max_kernel and split_row_draw_kernel, always both, so a
// captured graph has one node set whatever the rows ask; each runs a resident grid that admits only its rows' units
// (sampling_for_each_unit), so a round without untruncated rows costs one wave each.
//
// The per-token body (draw_token) is upstream's loop body; fork/patches/tests/native/test_sampler_split_row.py checks
// it against upstream's text and runs the kernels' device functions on host threads against upstream's kernel body.

#pragma once

#include "surogate_fork/sampler_split_row.h"

#if !defined(SUROGATE_FORK_SPLIT_ROW_HOST_PROBE)
#include "core/arena.h"
#include "ops/kernel/sampling_sorted.cuh"  // the helpers; sampling.cuh defines external kernels

#include <algorithm>
#include <stdexcept>
#endif

namespace surogate_fork::split_row {

using sinfer::ops::SamplingConfig;

/// Which rows: upstream's sampling_full_vocab_kernel's.
__device__ __forceinline__ bool takes(const SamplingConfig& cfg) {
    return sinfer::ops::sampling_untruncated(cfg);
}

__device__ __forceinline__ bool takes_max(const SamplingConfig& cfg) {
    return takes(cfg) && cfg.min_p > 0.0f;
}

struct Views {
    unsigned long long* keys;  // [columns][chunks]: each chunk's best (z, v) as a sort key
    float* maxima;             // [columns][chunks]: each chunk's maximum of x * inv_temp (min_p rows)
    int* tickets;              // [columns]
    int chunk;
    int chunks;
};

/// The chunk's maximum of the scaled adjusted logits: upstream's first pass, over [begin, end).
__device__ inline float chunk_max(const __nv_bfloat16* row, int begin, int end, const SamplingConfig& cfg,
                                  float inv_temp) {
    using namespace sinfer::ops;
    float local = -CUDART_INF_F;
    for (int v = begin + static_cast<int>(threadIdx.x); v < end; v += kBlock) {
        local = fmaxf(local, sampling_adjusted_logit(__bfloat162float(row[v]), v, cfg) * inv_temp);
    }
    return local;
}

/// Upstream's per-token body of the draw: x scaled, floor test, Gumbel, sampling_better.
__device__ __forceinline__ void draw_token(float raw, int v, const SamplingConfig& cfg, float inv_temp,
                                           float floor_value, int position, int purpose, float& best, int& best_v) {
    using namespace sinfer::ops;
    const float x = sampling_adjusted_logit(raw, v, cfg) * inv_temp;
    if (x < floor_value) { return; }
    const float z = x + sampling_gumbel(cfg.seed, position, purpose, static_cast<unsigned>(v));
    if (sampling_better(z, v, best, best_v)) {
        best   = z;
        best_v = v;
    }
}

#if !defined(SUROGATE_FORK_SPLIT_ROW_HOST_PROBE)
/// Eight BF16 logits from one 16-byte load, widened.
__device__ __forceinline__ void load8(const __nv_bfloat16* p, float (&out)[8]) {
    const uint4 packed = *reinterpret_cast<const uint4*>(p);
    const auto* values = reinterpret_cast<const __nv_bfloat16*>(&packed);
#pragma unroll
    for (int i = 0; i < 8; ++i) { out[i] = __bfloat162float(values[i]); }
}
#endif

/// The chunk's best (z, v) over [begin, end) for this thread; `aligned` rows are read 16 bytes at a time. Which
/// thread sees which token does not matter: the reduction is a maximum under a total order.
__device__ inline void chunk_draw(const __nv_bfloat16* row, int begin, int end, bool aligned, const SamplingConfig& cfg,
                                  float inv_temp, float floor_value, int position, int purpose, float& best,
                                  int& best_v) {
    const int tid = static_cast<int>(threadIdx.x);
    int scalar_begin = begin;
    if (aligned) {
        constexpr int kVector = 8;
        const int vector_end = begin + (end - begin) / kVector * kVector;
        for (int v = begin + tid * kVector; v < vector_end; v += kBlock * kVector) {
            float values[kVector];
            load8(row + v, values);
#pragma unroll
            for (int i = 0; i < kVector; ++i) {
                draw_token(values[i], v + i, cfg, inv_temp, floor_value, position, purpose, best, best_v);
            }
        }
        scalar_begin = vector_end;
    }
    for (int v = scalar_begin + tid; v < end; v += kBlock) {
        draw_token(__bfloat162float(row[v]), v, cfg, inv_temp, floor_value, position, purpose, best, best_v);
    }
}

struct Scratch {
    float value[kBlock];
    int index[kBlock];
    unsigned long long keys[kBlock / 32];
    float floor_value;
    int is_last;
};

/// One (row, chunk) unit of the max pass.
__device__ inline void max_unit(const __nv_bfloat16* logits, int physical_rows, int domain, const SamplingConfig& cfg,
                                int row, int chunk, const Views& v, Scratch& s) {
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* column = logits + static_cast<std::int64_t>(row) * physical_rows;
    const int begin = chunk * v.chunk;
    const int end = begin + v.chunk < domain ? begin + v.chunk : domain;
    s.value[tid] = chunk_max(column, begin, end, cfg, 1.0f / cfg.temperature);
    __syncthreads();
    for (int step = kBlock / 2; step > 0; step >>= 1) {
        if (tid < step) { s.value[tid] = fmaxf(s.value[tid], s.value[tid + step]); }
        __syncthreads();
    }
    if (tid == 0) { v.maxima[static_cast<std::int64_t>(row) * v.chunks + chunk] = s.value[0]; }
    __syncthreads();  // s is reused by the next unit
}

/// One (row, chunk) unit of the draw; the row's last unit writes the token. Returns true on that unit.
__device__ inline bool draw_unit(const __nv_bfloat16* logits, std::int32_t* out, int physical_rows, int domain,
                                 const SamplingConfig& cfg, const std::int32_t* positions, int purpose, int row,
                                 int chunk, const Views& v, Scratch& s) {
    using namespace sinfer::ops;
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* column = logits + static_cast<std::int64_t>(row) * physical_rows;
    const float inv_temp = 1.0f / cfg.temperature;
    const SampleKey key = sample_key(cfg, positions[row], purpose);
    if (tid == 0) {
        float floor_value = -CUDART_INF_F;
        if (cfg.min_p > 0.0f) {
            float maximum = -CUDART_INF_F;
            for (int c = 0; c < v.chunks; ++c) {
                maximum = fmaxf(maximum, v.maxima[static_cast<std::int64_t>(row) * v.chunks + c]);
            }
            floor_value = maximum + __logf(cfg.min_p);  // upstream: red_val[0] + __logf(cfg.min_p)
        }
        s.floor_value = floor_value;
    }
    __syncthreads();
    const int begin = chunk * v.chunk;
    const int end = begin + v.chunk < domain ? begin + v.chunk : domain;
    const bool aligned = (reinterpret_cast<std::uintptr_t>(column + begin) & 15u) == 0;
    float best = -CUDART_INF_F;
    int best_v = INT_MAX;
    chunk_draw(column, begin, end, aligned, cfg, inv_temp, s.floor_value, key.position, key.purpose, best, best_v);
    s.value[tid] = best;
    s.index[tid] = best_v;
    __syncthreads();
    for (int step = kBlock / 2; step > 0; step >>= 1) {
        if (tid < step && sampling_better(s.value[tid + step], s.index[tid + step], s.value[tid], s.index[tid])) {
            s.value[tid] = s.value[tid + step];
            s.index[tid] = s.index[tid + step];
        }
        __syncthreads();
    }
    if (tid == 0) {
        v.keys[static_cast<std::int64_t>(row) * v.chunks + chunk] = sampling_sort_key(s.value[0], s.index[0]);
#if !defined(SUROGATE_FORK_SPLIT_ROW_HOST_PROBE)
        __threadfence();
#endif
        s.is_last = atomicAdd(&v.tickets[row], 1) + 1 == v.chunks ? 1 : 0;
    }
    __syncthreads();
    const bool last = s.is_last != 0;
    if (last) {
        unsigned long long top = 0ULL;
        for (int c = tid; c < v.chunks; c += kBlock) {
#if !defined(SUROGATE_FORK_SPLIT_ROW_HOST_PROBE)
            const unsigned long long k = __ldcg(&v.keys[static_cast<std::int64_t>(row) * v.chunks + c]);
#else
            const unsigned long long k = v.keys[static_cast<std::int64_t>(row) * v.chunks + c];
#endif
            top = k > top ? k : top;
        }
        top = sampling_block_max_key(top, s.keys);
        if (tid == 0) {
            const int index = sampling_key_index(top);
            // Every token can fall below the min_p floor only if the floor is above the maximum, which it cannot be;
            // the guard is for a row of non-finite logits (upstream's).
            const int picked = index == INT_MAX ? 0 : index;
            out[row] = picked;
            if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }
            v.tickets[row] = 0;
        }
    }
    __syncthreads();  // s is reused by the next unit
    return last;
}

#if !defined(SUROGATE_FORK_SPLIT_ROW_HOST_PROBE)
__launch_bounds__(kBlock) static __global__ void split_row_max_kernel(const __nv_bfloat16* logits,
    const SamplingConfig* configs, int domain, int physical_rows, int batch, Views v) {
    using namespace sinfer::ops;
    __shared__ SamplingRowAdmission rows;
    __shared__ Scratch scratch;
    if (blockIdx.x == 0) {
        // The draw launch after this one counts its units here; this launch's first CTA zeroes the counters, as
        // sampling_partial_topk_kernel's does for group_done.
        for (int row = static_cast<int>(threadIdx.x); row < batch; row += kBlock) { v.tickets[row] = 0; }
    }
    sampling_for_each_unit(rows, batch, 1, v.chunks, nullptr, [&](int row) { return takes_max(configs[row]); },
                           [&](int row, int, int chunk) {
                               const SamplingConfig cfg = configs[row];
                               max_unit(logits, physical_rows, domain, cfg, row, chunk, v, scratch);
                           });
}

__launch_bounds__(kBlock) static __global__ void split_row_draw_kernel(const __nv_bfloat16* logits, std::int32_t* out,
    const SamplingConfig* configs, const std::int32_t* positions, int purpose, int domain, int physical_rows,
    int batch, Views v) {
    using namespace sinfer::ops;
    __shared__ SamplingRowAdmission rows;
    __shared__ Scratch scratch;
    sampling_for_each_unit(rows, batch, 1, v.chunks, nullptr, [&](int row) { return takes(configs[row]); },
                           [&](int row, int, int chunk) {
                               const SamplingConfig cfg = configs[row];
                               (void)draw_unit(logits, out, physical_rows, domain, cfg, positions, purpose, row, chunk,
                                               v, scratch);
                           });
}

/// The two kernels, whatever the switch says (the GPU test runs both draws in one process); `chunk` 0 takes the
/// launcher's rule.
static inline void launch_unchecked(const __nv_bfloat16* logits, std::int32_t* out, const SamplingConfig* configs,
                                    const std::int32_t* positions, int purpose, int domain, int physical_rows,
                                    int batch, sinfer::DeviceSpan workspace, std::size_t offset, int chunk,
                                    cudaStream_t stream) {
    using namespace sinfer::ops;
    const Layout l = layout(domain, batch);
    if (offset + l.bytes > workspace.bytes) {
        throw std::invalid_argument(
            "sample: the sampling workspace has no room for the split-row draw (SUROGATE_SERVE_SAMPLER_SPLIT_ROW=1); "
            "size it with sampling_workspace_capacity_bytes");
    }
    auto* base = static_cast<std::byte*>(workspace.data) + offset;
    if (chunk == 0) {
        const int resident = std::max(1, cooperative_capacity_per_device(split_row_draw_kernel, kBlock, 0));
        chunk = chunk_items(domain, batch, 2 * resident);
    }
    if (chunk < kMinChunk || chunks_of(domain, chunk) > kMaxChunksPerRow) {
        throw std::invalid_argument("split-row sampler: a chunk below 2048 tokens or past 512 chunks a row");
    }
    Views v{reinterpret_cast<unsigned long long*>(base + l.keys), reinterpret_cast<float*>(base + l.maxima),
            reinterpret_cast<int*>(base + l.tickets), chunk, chunks_of(domain, chunk)};
    const std::int64_t units = static_cast<std::int64_t>(v.chunks) * batch;
    split_row_max_kernel<<<sampling_resident_grid(split_row_max_kernel, units), kBlock, 0, stream>>>(
        logits, configs, domain, physical_rows, batch, v);
    CUDA_CHECK(cudaGetLastError());
    split_row_draw_kernel<<<sampling_resident_grid(split_row_draw_kernel, units), kBlock, 0, stream>>>(
        logits, out, configs, positions, purpose, domain, physical_rows, batch, v);
    CUDA_CHECK(cudaGetLastError());
}

/// In place of sampling_full_vocab_kernel's launch: false with the switch off (the caller launches upstream's
/// kernel). `offset` is where the fork's region starts in the sampling workspace.
static inline bool launch(const __nv_bfloat16* logits, std::int32_t* out, const SamplingConfig* configs,
                          const std::int32_t* positions, int purpose, int domain, int physical_rows, int batch,
                          sinfer::DeviceSpan workspace, std::size_t offset, cudaStream_t stream) {
    if (!enabled() || batch <= 0 || domain < kMinDomain) { return false; }
    launch_unchecked(logits, out, configs, positions, purpose, domain, physical_rows, batch, workspace, offset, 0,
                     stream);
    return true;
}
#endif

}  // namespace surogate_fork::split_row
