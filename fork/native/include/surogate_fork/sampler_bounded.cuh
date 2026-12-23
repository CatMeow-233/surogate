// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// The bounded top-128 sampler kernels and their two launch hooks (ledger T127; design in sampler_bounded.h).
//
// sample_batch_launch (csrc/src/serve/ops/launcher/sampling.cu) calls prepare() before sampling_sort_launch and passes
// the configs it returns to the sort and to sampling_wide_kernel, and calls commit() right after sampling_wide_kernel.
// With the switch off both return at once (prepare returns `configs`), so the launch sequence is upstream's.
//
// With the switch on, prepare() launches four kernels, each with the same node set whatever the rows ask (a captured
// graph never changes shape):
//   bounded_maxima_kernel     resident grid over the (row, 2048-token tile) units of the filtered-wide rows: the
//                             maximum key of each 256-token group (one warp, 8 tokens a lane).
//   bounded_threshold_kernel  one CTA per row: sorts the group maxima, writes M, L and the two floors, resets the
//                             row's counters.
//   bounded_collect_kernel    resident grid over the same units: appends the survivors (key >= L), counts the tokens
//                             at or above the floor and sums the tail mass.
//   bounded_finish_kernel<F>  one CTA per row: sorts the survivors, picks the route (sampler_bounded.h) and, for a
//                             certified row, draws with upstream's sampling_sorted (F = false) or T42's
//                             sampling_sorted_fp32 (F = true, SUROGATE_SERVE_SAMPLER_FP32=1) on the first 128 entries;
//                             writes the masked configs.
// commit() launches bounded_commit_kernel: a certified row's token goes to `out` and its token_counts entry.
//
// The device bodies are plain functions over threadIdx and __syncthreads, with the warp primitives in two helpers, so
// fork/native/tests/host/sampler_bounded_device_check.cpp runs them on 256 host threads against upstream's
// sampling_sorted over the full sort (SUROGATE_FORK_BOUNDED_HOST_PROBE skips the CUDA-only parts).

#pragma once

#include "surogate_fork/sampler_bounded.h"

#if !defined(SUROGATE_FORK_BOUNDED_HOST_PROBE)
#include "core/arena.h"
#include "ops/kernel/sampling_sorted.cuh"
#include "surogate_fork/sampler_fp32.cuh"

#include <stdexcept>
#include <type_traits>
#endif

namespace surogate_fork::bounded {

using sinfer::ops::SamplingConfig;

/// The rows this route takes: exactly the rows the sort and sampling_wide_kernel serve.
__device__ __forceinline__ bool takes(const SamplingConfig& cfg) {
    return sinfer::ops::sampling_filtered_wide(cfg);
}

/// Rows whose route depends on how many tokens reach the floor (top_k is not a small cap).
__device__ __forceinline__ bool needs_count(const SamplingConfig& cfg) {
    return !(cfg.top_k > 0 && cfg.top_k <= kTop);
}

/// Rows that may take the nucleus certificate and so need the tail mass.
__device__ __forceinline__ bool needs_tail(const SamplingConfig& cfg) {
    return needs_count(cfg) && cfg.top_p < 1.0f;
}

/// The key the sort would hold for token v: upstream's sampling_sort_tiles_kernel expression.
__device__ __forceinline__ unsigned long long token_key(const __nv_bfloat16* row, int v, const SamplingConfig& cfg) {
    using namespace sinfer::ops;
    const float x = sampling_adjusted_logit(__bfloat162float(row[v]), v, cfg);
    return isfinite(x) ? sampling_sort_key(x, v) : 0ULL;
}

#if !defined(SUROGATE_FORK_BOUNDED_HOST_PROBE)
/// Maximum over the 32 lanes of a warp, returned to every lane.
__device__ __forceinline__ unsigned long long warp_max_key(unsigned long long key) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned long long other = __shfl_xor_sync(0xffffffffu, key, offset);
        key = other > key ? other : key;
    }
    return key;
}

/// Appends one slot per lane whose `take` holds to `*counter` (one atomic per warp); returns the lane's slot, or -1.
/// Every lane of the warp calls it.
__device__ __forceinline__ int warp_append(bool take, int* counter) {
    const unsigned mask = __ballot_sync(0xffffffffu, take);
    if (mask == 0u) {
        return -1;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int leader = __ffs(static_cast<int>(mask)) - 1;
    int base = 0;
    if (lane == leader) {
        base = atomicAdd(counter, __popc(mask));
    }
    base = __shfl_sync(0xffffffffu, base, leader);
    return take ? base + __popc(mask & ((1u << lane) - 1u)) : -1;
}
#endif

/// Sorts s[0, n) descending in place; n is a power of two in [2, 4096]. Every thread of the block calls it.
__device__ inline void sort_desc(unsigned long long* s, int n) {
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int t = static_cast<int>(threadIdx.x); t < n / 2; t += kBlock) {
                const int lo = 2 * j * (t / j) + (t % j);
                const int hi = lo + j;
                const unsigned long long a = s[lo];
                const unsigned long long b = s[hi];
                // Blocks with bit k clear end descending, the others ascending; the last merge (k = n) is descending.
                if (((lo & k) == 0) ? (a < b) : (a > b)) {
                    s[lo] = b;
                    s[hi] = a;
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ int pow2_at_least(int n) {
    int p = 2;
    while (p < n) {
        p <<= 1;
    }
    return p;
}

/// The fork's workspace region, bound once per launch.
struct Views {
    RowState* rows;
    unsigned long long* maxima;     // [columns][groups]
    unsigned long long* survivors;  // [columns][kSurvivorCap]
    TilePartial* tiles;             // [columns][tiles]
    SamplingConfig* configs;        // [columns]: the configs the sort and sampling_wide_kernel read
    int groups;
    int tiles_per_row;
};

// ------------------------------------------------------------------------------------------------ 1. group maxima
/// One (row, tile) unit: the maximum key of each of the tile's 8 groups of 256 tokens (warp w takes tokens
/// tile * 2048 + i * 256 + w * 32 + lane, i < 8).
__device__ inline void maxima_unit(const __nv_bfloat16* logits, int physical_rows, int domain,
                                   const SamplingConfig& cfg, int row, int tile, const Views& v) {
    const __nv_bfloat16* column = logits + static_cast<std::int64_t>(row) * physical_rows;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int first = tile * kTileItems + warp * 32 + lane;
    unsigned long long best = 0ULL;
#pragma unroll
    for (int i = 0; i < kGroupsPerTile; ++i) {
        const int token = first + i * kGroupItems;
        if (token < domain) {
            const unsigned long long key = token_key(column, token, cfg);
            best = key > best ? key : best;
        }
    }
    best = warp_max_key(best);
    if (lane == 0) {
        v.maxima[static_cast<std::int64_t>(row) * v.groups + tile * kGroupsPerTile + warp] = best;
    }
}

// ------------------------------------------------------------------------------------------------ 2. threshold
/// One CTA per row: M, L and the floors; `buffer` holds kMaxGroups keys in shared memory.
__device__ inline void threshold_row(const SamplingConfig& cfg, int row, const Views& v, unsigned long long* buffer) {
    using namespace sinfer::ops;
    const int tid = static_cast<int>(threadIdx.x);
    if (!takes(cfg)) {
        if (tid == 0) {
            v.rows[row].certified = 0;
        }
        return;
    }
    const int n = pow2_at_least(v.groups);
    for (int i = tid; i < n; i += kBlock) {
        buffer[i] = i < v.groups ? v.maxima[static_cast<std::int64_t>(row) * v.groups + i] : 0ULL;
    }
    __syncthreads();
    sort_desc(buffer, n);
    if (tid == 0) {
        RowState state{};
        state.max_key = buffer[0];
        state.threshold = buffer[kTop - 1];  // 0 when fewer than 128 groups hold a finite token: every finite survives
        float lo = -CUDART_INF_F, hi = -CUDART_INF_F;
        if (cfg.min_p > 0 && buffer[0] != 0ULL) {
            // upstream: maximum + cfg.temperature * logf(cfg.min_p), contracted or not
            const float maximum = sampling_key_float(buffer[0]);
            const float lg = logf(cfg.min_p);
            const float fused = __fmaf_rn(cfg.temperature, lg, maximum);
            const float split = __fadd_rn(maximum, __fmul_rn(cfg.temperature, lg));
            lo = fused < split ? fused : split;
            hi = fused < split ? split : fused;
        }
        state.floor_lo = lo;
        state.floor_hi = hi;
        v.rows[row] = state;  // survivors, token and certified start at 0
    }
}

// ------------------------------------------------------------------------------------------------ 3. collect
struct CollectScratch {
    int count[kBlock];
    int ambiguous[kBlock];
    double tail[kBlock];
};

/// One (row, tile) unit: survivors appended, and with needs_count the tile's count, ambiguous count and tail mass.
/// Thread t takes tokens tile * 2048 + i * 256 + t, i < 8.
__device__ inline void collect_unit(const __nv_bfloat16* logits, int physical_rows, int domain,
                                    const SamplingConfig& cfg, int row, int tile, const Views& v,
                                    CollectScratch& scratch) {
    using namespace sinfer::ops;
    const __nv_bfloat16* column = logits + static_cast<std::int64_t>(row) * physical_rows;
    const int tid = static_cast<int>(threadIdx.x);
    const RowState state = v.rows[row];
    const bool counting = needs_count(cfg);
    const bool tailing = needs_tail(cfg);
    const float maximum = sampling_key_float(state.max_key);
    const surogate_fork::sampler::ExpScale scale = surogate_fork::sampler::exp_scale(cfg.temperature);
    unsigned long long* survivors = v.survivors + static_cast<std::int64_t>(row) * kSurvivorCap;
    int count = 0, ambiguous = 0;
    surogate_fork::sampler::CompensatedSum tail;
#pragma unroll
    for (int i = 0; i < kGroupsPerTile; ++i) {
        const int token = tile * kTileItems + i * kGroupItems + tid;
        const unsigned long long key = token < domain ? token_key(column, token, cfg) : 0ULL;
        const bool survivor = key != 0ULL && key >= state.threshold;
        const int slot = warp_append(survivor, &v.rows[row].survivors);
        if (survivor && slot < kSurvivorCap) {
            survivors[slot] = key;
        }
        if (counting && key != 0ULL) {
            const float x = sampling_key_float(key);  // the value the sorted route reads back
            if (x >= state.floor_hi) {
                ++count;
                if (tailing && !survivor) {
                    tail.add(surogate_fork::sampler::mass_term(x, maximum, scale));
                }
            } else if (x >= state.floor_lo) {
                ++ambiguous;
            }
        }
    }
    if (!counting) {
        return;  // uniform: the row's config decides
    }
    scratch.count[tid] = count;
    scratch.ambiguous[tid] = ambiguous;
    scratch.tail[tid] = tail.value();
    __syncthreads();
    for (int step = kBlock / 2; step > 0; step >>= 1) {
        if (tid < step) {
            scratch.count[tid] += scratch.count[tid + step];
            scratch.ambiguous[tid] += scratch.ambiguous[tid + step];
            scratch.tail[tid] += scratch.tail[tid + step];
        }
        __syncthreads();
    }
    if (tid == 0) {
        v.tiles[static_cast<std::int64_t>(row) * v.tiles_per_row + tile] =
            TilePartial{scratch.count[0], scratch.ambiguous[0], scratch.tail[0]};
    }
    __syncthreads();  // scratch is reused by the next unit
}

// ------------------------------------------------------------------------------------------------ 4. finish
template <bool Fp32>
struct FinishScratch {
    unsigned long long keys[kSurvivorCap];
    double head[kTop];
    double sum[kBlock];
    int count[kBlock];
    int ambiguous[kBlock];
    int route;
    int support;
    int first_reach;     // the first prefix that certainly reaches the target
    int first_possible;  // the first prefix that may reach it
    Margins margins;
    SamplingConfig draw;  // the config the draw reads: the row's, or the certified nucleus as a top-k
    // sampling_sorted's own scratch (its sort storage and local keys are not used on this path)
    using Sorted = std::conditional_t<Fp32, surogate_fork::sampler::SortedFp32Scratch, sinfer::ops::SortedSamplingScratch>;
    Sorted sorted;
};

/// One CTA per row: the route, the certificate and the draw; writes the row's masked config and state.
template <bool Fp32>
__device__ inline void finish_row(const SamplingConfig* configs, const std::int32_t* positions, int purpose,
                                  int domain, int row, const Views& v, FinishScratch<Fp32>& s) {
    using namespace sinfer::ops;
    const int tid = static_cast<int>(threadIdx.x);
    const SamplingConfig& cfg = configs[row];  // read in place: a copy of the whole struct spills
    if (!takes(cfg)) {
        if (tid == 0) {
            v.configs[row] = cfg;
        }
        return;
    }
    const RowState state = v.rows[row];
    const int survivors = state.survivors;
    if (survivors > kSurvivorCap) {
        if (tid == 0) {
            v.configs[row] = cfg;
            v.rows[row].certified = 0;
        }
        return;
    }
    const int n = pow2_at_least(survivors > kTop ? survivors : kTop);
    const unsigned long long* list = v.survivors + static_cast<std::int64_t>(row) * kSurvivorCap;
    for (int i = tid; i < n; i += kBlock) {
        s.keys[i] = i < survivors ? list[i] : 0ULL;
    }
    // The tiles' counts and tails, summed in tile order below; then the tail of the survivors past the first 128.
    const bool counting = needs_count(cfg);
    const bool tailing = needs_tail(cfg);
    s.count[tid] = 0;
    s.ambiguous[tid] = 0;
    if (counting && tid < v.tiles_per_row) {
        const TilePartial part = v.tiles[static_cast<std::int64_t>(row) * v.tiles_per_row + tid];
        s.count[tid] = part.count;
        s.ambiguous[tid] = part.ambiguous;
        s.sum[tid] = part.tail;
    } else {
        s.sum[tid] = 0.0;
    }
    __syncthreads();
    sort_desc(s.keys, n);
    double tail = 0.0;
    int count = 0, ambiguous = 0;
    if (counting) {
        if (tid == 0) {
            for (int t = 0; t < v.tiles_per_row; ++t) {
                count += s.count[t];
                ambiguous += s.ambiguous[t];
                tail += s.sum[t];
            }
        }
        __syncthreads();  // s.sum is reused for the survivors' tail
        const float maximum = sampling_key_float(s.keys[0]);
        const surogate_fork::sampler::ExpScale scale = surogate_fork::sampler::exp_scale(cfg.temperature);
        surogate_fork::sampler::CompensatedSum part;
        if (tailing) {
            for (int i = kTop + tid; i < survivors; i += kBlock) {
                const float x = sampling_key_float(s.keys[i]);
                if (x >= state.floor_hi) {
                    part.add(surogate_fork::sampler::mass_term(x, maximum, scale));
                }
            }
        }
        s.sum[tid] = part.value();
        __syncthreads();
        for (int step = kBlock / 2; step > 0; step >>= 1) {
            if (tid < step) {
                s.sum[tid] += s.sum[tid + step];
            }
            __syncthreads();
        }
        if (tid == 0) {
            tail += s.sum[0];
        }
    }
    if (tid == 0) {
        s.route = route_of(cfg.top_k, cfg.top_p, survivors, count, ambiguous, state.floor_lo != state.floor_hi);
        s.support = 0;
    }
    __syncthreads();
    if (s.route == kNucleus) {
        // The head terms, computed as the reference route computes them, and their prefix sums (a block scan: any
        // order is within the margin's e_c of upstream's).
        if (tid < kTop) {
            const float maximum = sampling_key_float(s.keys[0]);
            const float x = sampling_key_float(s.keys[tid]);
            if constexpr (Fp32) {
                s.head[tid] = static_cast<double>(
                    surogate_fork::sampler::mass_term(x, maximum, surogate_fork::sampler::exp_scale(cfg.temperature)));
            } else {
                s.head[tid] = exp((double(x) - maximum) / cfg.temperature);  // sampling_sorted's term
            }
        }
        __syncthreads();
        for (int step = 1; step < kTop; step <<= 1) {
            const double add = tid < kTop && tid >= step ? s.head[tid - step] : 0.0;
            __syncthreads();
            if (tid < kTop) {
                s.head[tid] += add;
            }
            __syncthreads();
        }
        if (tid == 0) {
            s.margins = margins(s.head[kTop - 1] + tail, tail, cfg.top_p, !Fp32);
            s.first_reach = kTop;
            s.first_possible = kTop;
        }
        __syncthreads();
        if (tid < kTop) {
            const double c = s.head[tid];
            if (c - s.margins.e_c >= s.margins.high) {
                atomicMin(&s.first_reach, tid);
            }
            if (c + s.margins.e_c >= s.margins.low) {
                atomicMin(&s.first_possible, tid);
            }
        }
        __syncthreads();
        if (tid == 0) {
            // certified when some prefix certainly reaches the target and no earlier one may
            const bool certified = s.first_reach < kTop && s.first_possible == s.first_reach;
            s.support = certified ? s.first_reach + 1 : 0;
            if (!certified) {
                s.route = kFallback;
            }
        }
        __syncthreads();
    }
    const int route = s.route;
    if (route == kFallback) {
        if (tid == 0) {
            v.configs[row] = cfg;
            v.rows[row].certified = 0;
        }
        return;
    }
    if (tid == 0) {
        s.draw = cfg;
        if (route == kNucleus) {
            s.draw.top_k = s.support;  // the certified nucleus, drawn as a top-k over the same sorted prefix
            s.draw.top_p = 1.0f;
        }
    }
    __syncthreads();
    const SampleKey key = sample_key(cfg, positions[row], purpose);
    ExactSample result;
    if constexpr (Fp32) {
        result = surogate_fork::sampler::sampling_sorted_fp32(s.keys, kTop, s.draw, key.position, key.purpose,
                                                              s.sorted);
    } else {
        result = sampling_sorted(s.keys, kTop, s.draw, key.position, key.purpose, s.sorted);
    }
    if (tid == 0) {
        v.configs[row] = cfg;
        v.configs[row].temperature = 0.0f;  // sampling_filtered_wide is false: the sort and the wide kernel skip it
        v.rows[row].token = result.token;
        v.rows[row].certified = 1;
    }
}

#if !defined(SUROGATE_FORK_BOUNDED_HOST_PROBE)
// ------------------------------------------------------------------------------------------------ kernels
__launch_bounds__(kBlock) static __global__ void bounded_maxima_kernel(const __nv_bfloat16* logits,
    const SamplingConfig* configs, int domain, int physical_rows, int batch, Views v) {
    using namespace sinfer::ops;
    __shared__ SamplingRowAdmission rows;
    sampling_for_each_unit(rows, batch, 1, v.tiles_per_row, nullptr,
                           [&](int row) { return takes(configs[row]); },
                           [&](int row, int, int tile) {
                               const SamplingConfig cfg = configs[row];
                               maxima_unit(logits, physical_rows, domain, cfg, row, tile, v);
                           });
}

__launch_bounds__(kBlock) static __global__ void bounded_threshold_kernel(const SamplingConfig* configs, Views v) {
    __shared__ unsigned long long buffer[kMaxGroups];
    const int row = static_cast<int>(blockIdx.x);
    threshold_row(configs[row], row, v, buffer);
}

__launch_bounds__(kBlock) static __global__ void bounded_collect_kernel(const __nv_bfloat16* logits,
    const SamplingConfig* configs, int domain, int physical_rows, int batch, Views v) {
    using namespace sinfer::ops;
    __shared__ SamplingRowAdmission rows;
    __shared__ CollectScratch scratch;
    sampling_for_each_unit(rows, batch, 1, v.tiles_per_row, nullptr,
                           [&](int row) { return takes(configs[row]); },
                           [&](int row, int, int tile) {
                               const SamplingConfig cfg = configs[row];
                               collect_unit(logits, physical_rows, domain, cfg, row, tile, v, scratch);
                           });
}

template <bool Fp32>
__launch_bounds__(kBlock) static __global__ void bounded_finish_kernel(const SamplingConfig* configs,
    const std::int32_t* positions, int purpose, int domain, Views v) {
    __shared__ FinishScratch<Fp32> scratch;
    finish_row<Fp32>(configs, positions, purpose, domain, static_cast<int>(blockIdx.x), v, scratch);
}

static __global__ void bounded_commit_kernel(std::int32_t* out, const SamplingConfig* configs, int domain, int batch,
                                             Views v) {
    const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= batch) {
        return;
    }
    const SamplingConfig& cfg = configs[row];
    if (!takes(cfg) || v.rows[row].certified == 0) {
        return;
    }
    const int token = v.rows[row].token;
    out[row] = token;  // sampling_wide_kernel's two writes, for the row it skipped
    if (cfg.token_counts && token < domain) {
        atomicAdd(cfg.token_counts + token, 1);
    }
}

// ------------------------------------------------------------------------------------------------ launch hooks
static inline Views bind(sinfer::DeviceSpan workspace, std::size_t offset, int domain, int batch) {
    const Layout l = layout(domain, batch, sizeof(SamplingConfig));
    if (offset + l.bytes > workspace.bytes) {
        throw std::invalid_argument(
            "sample: the sampling workspace has no room for the bounded route (SUROGATE_SERVE_SAMPLER_BOUNDED=1); "
            "size it with sampling_workspace_capacity_bytes");
    }
    auto* base = static_cast<std::byte*>(workspace.data) + offset;
    return Views{reinterpret_cast<RowState*>(base + l.rows),
                 reinterpret_cast<unsigned long long*>(base + l.maxima),
                 reinterpret_cast<unsigned long long*>(base + l.survivors),
                 reinterpret_cast<TilePartial*>(base + l.tiles),
                 reinterpret_cast<SamplingConfig*>(base + l.configs),
                 groups_of(domain),
                 tiles_of(domain)};
}

/// The four kernels of prepare(), whatever the switch says (the GPU test runs both routes in one process). `fp32`
/// picks the T42 draw.
static inline const SamplingConfig* launch_prepare(const __nv_bfloat16* logits, int physical_rows, int domain,
                                                   const SamplingConfig* configs, const std::int32_t* positions,
                                                   int purpose, int batch, sinfer::DeviceSpan workspace, std::size_t offset,
                                                   bool fp32, cudaStream_t stream) {
    using namespace sinfer::ops;
    const Views v = bind(workspace, offset, domain, batch);
    const std::int64_t units = static_cast<std::int64_t>(v.tiles_per_row) * batch;
    bounded_maxima_kernel<<<sampling_resident_grid(bounded_maxima_kernel, units), kBlock, 0, stream>>>(
        logits, configs, domain, physical_rows, batch, v);
    CUDA_CHECK(cudaGetLastError());
    bounded_threshold_kernel<<<static_cast<unsigned>(batch), kBlock, 0, stream>>>(configs, v);
    CUDA_CHECK(cudaGetLastError());
    bounded_collect_kernel<<<sampling_resident_grid(bounded_collect_kernel, units), kBlock, 0, stream>>>(
        logits, configs, domain, physical_rows, batch, v);
    CUDA_CHECK(cudaGetLastError());
    if (fp32) {
        bounded_finish_kernel<true><<<static_cast<unsigned>(batch), kBlock, 0, stream>>>(configs, positions, purpose,
                                                                                        domain, v);
    } else {
        bounded_finish_kernel<false><<<static_cast<unsigned>(batch), kBlock, 0, stream>>>(configs, positions, purpose,
                                                                                         domain, v);
    }
    CUDA_CHECK(cudaGetLastError());
    return v.configs;
}

static inline void launch_commit(std::int32_t* out, int domain, const SamplingConfig* configs, int batch,
                                 sinfer::DeviceSpan workspace, std::size_t offset, cudaStream_t stream) {
    const Views v = bind(workspace, offset, domain, batch);
    bounded_commit_kernel<<<static_cast<unsigned>((batch + 127) / 128), 128, 0, stream>>>(out, configs, domain, batch,
                                                                                         v);
    CUDA_CHECK(cudaGetLastError());
}

/// Before sampling_sort_launch: returns the configs the sort and sampling_wide_kernel must read. `offset` is
/// upstream's layout size, where the fork's region starts.
static inline const SamplingConfig* prepare(const __nv_bfloat16* logits, int physical_rows, int domain,
                                            const SamplingConfig* configs, const std::int32_t* positions,
                                            int purpose, int batch, sinfer::DeviceSpan workspace, std::size_t offset,
                                            cudaStream_t stream) {
    if (!enabled() || !domain_supported(domain) || batch <= 0) { return configs; }
    return launch_prepare(logits, physical_rows, domain, configs, positions, purpose, batch, workspace, offset,
                          surogate_fork::sampler::sampler_fp32_enabled(), stream);
}

/// After sampling_wide_kernel: the certified rows' tokens and counts.
static inline void commit(std::int32_t* out, int domain, const SamplingConfig* configs, int batch,
                          sinfer::DeviceSpan workspace, std::size_t offset, cudaStream_t stream) {
    if (!enabled() || !domain_supported(domain) || batch <= 0) { return; }
    launch_commit(out, domain, configs, batch, workspace, offset, stream);
}
#endif

}  // namespace surogate_fork::bounded
