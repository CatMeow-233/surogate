// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// CUDA stand-ins and a 256-thread block runner for the host checks that run sampler device code as it stands in the
// sources (ledger T127, sampler_bounded_device_check.cpp; T128, sampler_split_row_device_check.cpp; T148,
// sampler_sort_tile_device_check.cpp). A block is 256
// host threads, __syncthreads a std::barrier, the atomics std::atomic_ref, and the warp primitives the fork headers
// call (warp_max_key, warp_append) are defined over shared state by the check that includes this file. Upstream's
// sampling_block_max_key (warp shuffles) is a block maximum through shared memory, as in T42's
// sampler_fp32_device_check.cpp. Compile with -ffp-contract=off so that the host rounds every operation once.
//
// Include order in a check: this file, then the extracted upstream definitions (the test writes them), then the fork
// header with its *_HOST_PROBE macro defined.

#pragma once

#include <algorithm>
#include <atomic>
#include <barrier>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <math.h>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#define __device__
#define __host__
#define __global__
#define __forceinline__ inline
#define SINFER_KERNEL_HD
#define CUDART_INF_F INFINITY
#define __launch_bounds__(...)

struct ProbeDim3 {
    unsigned int x, y, z;
};
inline thread_local ProbeDim3 threadIdx{0, 0, 0};
inline thread_local ProbeDim3 blockIdx{0, 0, 0};
inline const ProbeDim3 blockDim{256, 1, 1};
inline std::barrier<>* g_block_barrier = nullptr;

inline void __syncthreads() {
    g_block_barrier->arrive_and_wait();
}
inline void __threadfence() {}
inline int atomicAdd(int* address, int value) {
    return std::atomic_ref<int>(*address).fetch_add(value);
}
inline int atomicMin(int* address, int value) {
    std::atomic_ref<int> ref(*address);
    int current = ref.load();
    while (value < current && !ref.compare_exchange_weak(current, value)) {
    }
    return current;
}
inline int min(int a, int b) {
    return a < b ? a : b;
}
inline int max(int a, int b) {
    return a > b ? a : b;
}
using std::isfinite;
typedef float __nv_bfloat16;  // the checks store BF16-rounded floats
inline float __bfloat162float(float x) {
    return x;
}
inline float __logf(float x) {
    return logf(x);
}
inline float __fmaf_rn(float a, float b, float c) {
    return std::fma(a, b, c);
}
inline float __fadd_rn(float a, float b) {
    return a + b;
}
inline float __fmul_rn(float a, float b) {
    return a * b;
}
inline unsigned int __float_as_uint(float f) {
    unsigned int u;
    std::memcpy(&u, &f, 4);
    return u;
}
inline float __uint_as_float(unsigned int u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// The value a BF16 store keeps: round to nearest even at 16 bits (finite inputs).
inline float probe_bf16(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        return x;  // inf and NaN stay
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}

namespace sinfer::ops {
inline unsigned long long g_tile_sort_keys[1024];
struct SamplingTileSort {  // cub::BlockRadixSort<unsigned long long, 256, 4>
    struct TempStorage {};
    SamplingTileSort() = default;
    explicit SamplingTileSort(TempStorage&) {}
    // T148's check runs upstream's sort kernels: the block's 1024 keys in descending order, thread t ending with
    // positions t, t + 256, t + 512, t + 768 (striped). The keys of a row are distinct except the zeros of non-finite
    // tokens, so the order cub's radix sort gives them is the only one.
    void SortDescendingBlockedToStriped(unsigned long long (&items)[4]) {
        for (int i = 0; i < 4; ++i) g_tile_sort_keys[threadIdx.x * 4 + i] = items[i];
        __syncthreads();
        if (threadIdx.x == 0) std::sort(g_tile_sort_keys, g_tile_sort_keys + 1024, std::greater<unsigned long long>());
        __syncthreads();
        for (int i = 0; i < 4; ++i) items[i] = g_tile_sort_keys[threadIdx.x + i * 256];
        __syncthreads();
    }
};
inline unsigned long long g_block_keys[256];
// Upstream's sampling_block_max_key reduces with warp shuffles; thread 0 ends with the block maximum, as here.
inline unsigned long long sampling_block_max_key(unsigned long long key, unsigned long long*) {
    g_block_keys[threadIdx.x] = key;
    __syncthreads();
    unsigned long long best = 0;
    for (unsigned long long k : g_block_keys) {
        best = std::max(best, k);
    }
    __syncthreads();
    return best;
}
}  // namespace sinfer::ops

/// 256 threads that live for the whole check and run one block at a time.
class ProbeBlock {
public:
    ProbeBlock() {
        g_block_barrier = &sync_;
        threads_.reserve(256);
        for (unsigned int t = 0; t < 256; ++t) {
            threads_.emplace_back([this, t] {
                threadIdx.x = t;
                for (;;) {
                    start_.arrive_and_wait();
                    if (quit_) {
                        return;
                    }
                    blockIdx = block_;
                    (*body_)();
                    done_.arrive_and_wait();
                }
            });
        }
    }
    ~ProbeBlock() {
        quit_ = true;
        start_.arrive_and_wait();
        for (auto& thread : threads_) {
            thread.join();
        }
    }
    void run(const std::function<void()>& body, ProbeDim3 block = {0, 0, 0}) {
        body_ = &body;
        block_ = block;
        start_.arrive_and_wait();
        done_.arrive_and_wait();
    }

private:
    std::barrier<> sync_{256}, start_{257}, done_{257};
    std::vector<std::thread> threads_;
    const std::function<void()>* body_ = nullptr;
    ProbeDim3 block_{0, 0, 0};
    bool quit_ = false;
};

inline void run_block(const std::function<void()>& body, ProbeDim3 block = {0, 0, 0}) {
    static ProbeBlock probe;
    probe.run(body, block);
}

// ---------------------------------------------------------------------------------------------- reporting
inline int g_checks = 0, g_passed = 0;
inline void report(const char* name, bool ok, const std::string& detail) {
    ++g_checks;
    g_passed += ok ? 1 : 0;
    std::printf("%s %s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
    std::fflush(stdout);
}
inline void measured(const char* key, const std::string& value) {
    std::printf("MEASURED %s %s\n", key, value.c_str());
}
inline int finish_report() {
    std::printf("DONE %d/%d\n", g_passed, g_checks);
    return g_passed == g_checks ? 0 : 1;
}
