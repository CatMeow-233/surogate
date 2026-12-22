// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host check of the fork's FP32 sampler device functions themselves (ledger T42), built and run by
// fork/patches/tests/native/test_sampler_fp32.py.
//
// sampler_fp32_check.cpp replays the kernels' block structure in its own host code; this check runs the device code
// as it stands in the sources instead. The test cuts these definitions out of the sources into
// sampler_fp32_device_extract.inc, in this order, and this file includes it:
//
//   ops/common/sampling_workspace.h  kSamplerSortItems, kSamplerSortTile, kSamplerBlock, kSamplerFastCandidates
//   ops/common/math.h                div_up
//   api/ops/sampling.h               SamplingConfig
//   ops/kernel/sampling_device.cuh   the RNG, Gumbel, sort-key and adjusted-logit helpers
//   ops/kernel/sampling_exact.cuh    ExactSamplingScratch, exact_sum, exact_max, ExactSample, sampling_untruncated_exact
//   ops/kernel/sampling_sorted.cuh   SortedSamplingScratch, sampling_sorted
//   surogate_fork/sampler_fp32.cuh   SortedFp32Scratch, sampling_untruncated_fp32, sampling_sorted_fp32
//
// What CUDA would supply comes from here: a block is 256 host threads, __syncthreads is a std::barrier, atomicMin
// works on std::atomic_ref, and sampling_block_max_key (upstream's warp-shuffle reduction, the same code on both
// sides) is a block maximum through shared memory. Only thread 0's results are read, as the kernels read them.
// Compiled with -ffp-contract=off, so the host rounds what the device rounds; the device exp2f (2 ulp) is modelled as
// in sampler_fp32_check.cpp, plus a "split" model that perturbs the first pass of the nucleus route by +2 ulp and its
// boundary rescan by -2 ulp, which is how the rescan can end below the target the first pass said it reaches.
//
// The nucleus checks build top_p from the long-double oracle so that the boundary lies wherever the check wants it,
// in particular in the second and third 256-element chunk of its thread's segment (a segment holds support / 256
// elements: 594 at a 151,936-token vocabulary, 501 at 128,256), which is the part of the rescan only a vocabulary of
// more than 65,536 tokens reaches.
//
// usage: sampler_fp32_device_check [rescan]   ("rescan": only checks 1 and 2, with two exp2f models; the test's
// mutation cases use it). Output: "PASS <name> <detail>" or "FAIL <name> <detail>" per check, "MEASURED <key> <value>"
// lines, then "DONE <passed>/<total>". The exit code is 0 only when every check passed.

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
#include <vector>

// ---------------------------------------------------------------------------------------------- CUDA stand-ins
#define __device__
#define __host__
#define __global__
#define __forceinline__ inline
#define SINFER_KERNEL_HD
#define CUDART_INF_F INFINITY

struct ProbeDim3 {
    unsigned int x, y, z;
};
inline thread_local ProbeDim3 threadIdx{0, 0, 0};
inline const ProbeDim3 blockDim{256, 1, 1};
inline std::barrier<>* g_block_barrier = nullptr;

inline void __syncthreads() {
    g_block_barrier->arrive_and_wait();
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
typedef float __nv_bfloat16;  // the probe stores BF16-rounded floats
inline float __bfloat162float(float x) {
    return x;
}
inline float __logf(float x) {
    return logf(x);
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

namespace sinfer::ops {
struct SamplingTileSort {  // cub::BlockRadixSort; only its storage type is named by SortedSamplingScratch
    struct TempStorage {};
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

#include "surogate_fork/sampler_fp32.h"

#include "sampler_fp32_device_extract.inc"

namespace sf = surogate_fork::sampler;
using sinfer::ops::SamplingConfig;

// ---------------------------------------------------------------------------------------------- device exp2f model
enum class ExpModel {
    exact,
    up2,
    down2,
    random,
    split
};
static ExpModel g_model = ExpModel::exact;
static thread_local long t_calls = 0;
static thread_local long t_first_pass = 0;  // split: this thread's first-pass calls (+2 ulp); later calls -2 ulp
static thread_local std::uint64_t t_random = 1;

static float step_ulps(float v, int ulps) {
    for (; ulps > 0; --ulps) {
        v = std::nextafter(v, INFINITY);
    }
    for (; ulps < 0; ++ulps) {
        v = std::nextafter(v, 0.0f);
    }
    return v;
}

float surogate_fork::sampler::exp2_device(float x) {
    const float v = std::exp2(x);
    const long call = t_calls++;
    if (!(v > 0.0f) || !std::isfinite(v)) {
        return v;
    }
    switch (g_model) {
        case ExpModel::exact: return v;
        case ExpModel::up2: return step_ulps(v, 2);
        case ExpModel::down2: return step_ulps(v, -2);
        case ExpModel::random:
            t_random = t_random * 6364136223846793005ULL + 1442695040888963407ULL;
            return step_ulps(v, static_cast<int>((t_random >> 33) % 5) - 2);
        case ExpModel::split: return step_ulps(v, call < t_first_pass ? 2 : -2);
    }
    return v;
}

static const char* model_name(ExpModel m) {
    switch (m) {
        case ExpModel::exact: return "exact";
        case ExpModel::up2: return "+2ulp";
        case ExpModel::down2: return "-2ulp";
        case ExpModel::random: return "random";
        case ExpModel::split: return "split";
    }
    return "?";
}

// ---------------------------------------------------------------------------------------------- block runner
struct Result {
    int token = 0;
    float p = 0;
    int support = 0;
    double normalizer = 0;
};

// 256 threads that live for the whole check and run one block at a time, so that a case costs no thread creation.
class Block {
public:
    Block() {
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
                    t_calls = 0;
                    t_first_pass = first_pass_->empty() ? 0 : (*first_pass_)[t];
                    t_random = 0x9E3779B97F4A7C15ull * (t + 1);
                    out_[t] = (*body_)();
                    done_.arrive_and_wait();
                }
            });
        }
    }
    ~Block() {
        quit_ = true;
        start_.arrive_and_wait();
        for (auto& thread : threads_) {
            thread.join();
        }
    }
    // Runs body on every thread; first_pass[t] (split model) is thread t's first-pass exp2f count. Thread 0's result.
    Result run(const std::function<Result()>& body, const std::vector<long>& first_pass) {
        body_ = &body;
        first_pass_ = &first_pass;
        start_.arrive_and_wait();
        done_.arrive_and_wait();
        return out_[0];
    }

private:
    std::barrier<> sync_{256}, start_{257}, done_{257};
    std::vector<std::thread> threads_;
    const std::function<Result()>* body_ = nullptr;
    const std::vector<long>* first_pass_ = nullptr;
    Result out_[256];
    bool quit_ = false;
};

static Result run_block(const std::function<Result()>& body, const std::vector<long>& first_pass = {}) {
    static Block block;
    return block.run(body, first_pass);
}

static Result fork_sorted(const std::vector<unsigned long long>& keys,
                          const SamplingConfig& cfg,
                          int position,
                          unsigned long long candidate,
                          int excluded,
                          const std::vector<long>& first_pass = {}) {
    auto scratch = std::make_unique<sf::SortedFp32Scratch>();
    return run_block(
        [&] {
            const auto r = sf::sampling_sorted_fp32(keys.data(),
                                                    static_cast<int>(keys.size()),
                                                    cfg,
                                                    position,
                                                    5,
                                                    *scratch,
                                                    candidate,
                                                    excluded);
            return Result{r.token, r.candidate_probability, scratch->base.support, scratch->base.normalizer};
        },
        first_pass);
}

static Result upstream_sorted(const std::vector<unsigned long long>& keys,
                              const SamplingConfig& cfg,
                              int position,
                              unsigned long long candidate,
                              int excluded) {
    auto scratch = std::make_unique<sinfer::ops::SortedSamplingScratch>();
    const ExpModel saved = g_model;
    g_model = ExpModel::exact;  // upstream calls no exp2f; keep the model out of it anyway
    const Result r = run_block([&] {
        const auto s = sinfer::ops::sampling_sorted(keys.data(),
                                                    static_cast<int>(keys.size()),
                                                    cfg,
                                                    position,
                                                    5,
                                                    *scratch,
                                                    candidate,
                                                    excluded);
        return Result{s.token, s.candidate_probability, scratch->support, scratch->normalizer};
    });
    g_model = saved;
    return r;
}

template <class F>
static Result
untruncated(F f, const std::vector<float>& logits, const SamplingConfig& cfg, int position, int candidate) {
    auto scratch = std::make_unique<sinfer::ops::ExactSamplingScratch>();
    return run_block([&] {
        const auto r = f(logits.data(),
                         static_cast<int>(logits.size()),
                         cfg,
                         position,
                         5,
                         *scratch,
                         candidate,
                         candidate,
                         nullptr,
                         0);
        return Result{r.token, r.candidate_probability, 0, 0};
    });
}

// ---------------------------------------------------------------------------------------------- oracle
static float bf16_round(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

static std::vector<unsigned long long> sorted_keys(const std::vector<float>& logits) {
    std::vector<unsigned long long> keys(logits.size(), 0);
    for (std::size_t v = 0; v < logits.size(); ++v) {
        keys[v] = std::isfinite(logits[v]) ? sinfer::ops::sampling_sort_key(logits[v], static_cast<int>(v)) : 0;
    }
    std::sort(keys.begin(), keys.end(), std::greater<>());
    return keys;
}

// The exact nucleus of sampling_sorted: support after top_k and min_p, cumulative masses in sorted order (Kahan in
// long double) and the total summed in ascending order.
struct Exact {
    int filtered = 0;
    float maximum = 0;
    std::vector<long double> term, cum;
    long double total = 0;
    int support = 0;  // after top_p
    long double normalizer = 0;
};

static Exact exact_nucleus(const std::vector<unsigned long long>& keys, const SamplingConfig& cfg) {
    Exact e;
    const int V = static_cast<int>(keys.size());
    e.maximum = sinfer::ops::sampling_key_float(keys[0]);
    const float T = cfg.temperature;
    const int high = cfg.top_k > 0 ? std::min(V, cfg.top_k) : V;
    const float floor = cfg.min_p > 0 ? e.maximum + T * logf(cfg.min_p) : -INFINITY;
    while (e.filtered < high && keys[e.filtered] && sinfer::ops::sampling_key_float(keys[e.filtered]) >= floor) {
        ++e.filtered;
    }
    e.term.resize(e.filtered);
    e.cum.resize(e.filtered);
    long double s = 0, c = 0;
    for (int i = 0; i < e.filtered; ++i) {
        e.term[i] = std::exp((static_cast<long double>(sinfer::ops::sampling_key_float(keys[i])) - e.maximum) / T);
        const long double y = e.term[i] - c, u = s + y;
        c = (u - s) - y;
        s = u;
        e.cum[i] = s;
    }
    std::vector<long double> ascending(e.term.rbegin(), e.term.rend());
    std::sort(ascending.begin(), ascending.end());
    s = c = 0;
    for (long double t : ascending) {
        const long double y = t - c, u = s + y;
        c = (u - s) - y;
        s = u;
    }
    e.total = s;
    e.support = e.filtered;
    e.normalizer = e.total;
    if (cfg.top_p < 1) {
        const long double target = static_cast<long double>(static_cast<double>(cfg.top_p)) * e.total;
        for (int i = 0; i < e.filtered; ++i) {
            if (e.cum[i] >= target) {
                e.support = i + 1;
                e.normalizer = e.cum[i];
                break;
            }
        }
    }
    return e;
}

// The smallest relative distance between top_p * total and a cumulative mass at an index the two boundaries disagree
// on: a boundary may differ from the exact one only when this is inside the decision band.
static double band_needed(const Exact& e, const SamplingConfig& cfg, int a, int b) {
    const long double target = static_cast<long double>(static_cast<double>(cfg.top_p)) * e.total;
    double need = 1e300;
    for (int j = std::min(a, b) - 1; j <= std::max(a, b) - 2; ++j) {
        if (j >= 0 && j < e.filtered) {
            need = std::min(need, static_cast<double>(std::fabs(e.cum[j] - target) / e.total));
        }
    }
    return need;
}

static long double exact_probability(const Exact& e, const std::vector<unsigned long long>& keys, int rank) {
    return rank < e.support ? e.term[rank] / e.normalizer : 0.0L;
}

// ---------------------------------------------------------------------------------------------- reporting
static int g_passed = 0, g_total = 0;

static void report(bool ok, const char* name, const std::string& detail) {
    ++g_total;
    g_passed += ok ? 1 : 0;
    std::printf("%s %s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
    std::fflush(stdout);
}

template <class... A>
static std::string fmt(const char* f, A... a) {
    char buffer[512];
    std::snprintf(buffer, sizeof(buffer), f, a...);
    return buffer;
}

static std::vector<float> near_flat(int V, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> u(0.0f, 0.25f);
    std::vector<float> x(V);
    for (auto& v : x) {
        v = bf16_round(u(rng));
    }
    return x;
}

static std::vector<float> peaked(int V, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> n(0.0f, 2.0f);
    std::vector<float> x(V);
    for (auto& v : x) {
        v = bf16_round(n(rng));
    }
    x[5] = bf16_round(x[5] + 6.0f);
    x[V / 3] = bf16_round(x[V / 3] + 5.0f);
    return x;
}

int main(int argc, char** argv) {
    // "rescan": checks 1 and 2 only, two exp2f models (the mutation tests of the rescan use it).
    const bool rescan_only = argc > 1 && std::strcmp(argv[1], "rescan") == 0;
    std::vector<ExpModel> models = {ExpModel::exact, ExpModel::up2, ExpModel::down2, ExpModel::random};
    if (rescan_only) {
        models = {ExpModel::exact, ExpModel::random};
    }
    int position = 11;

    // 1. Boundary placed mid-step at chosen offsets of its thread's segment, including the second and third
    //    256-element chunk: the fork must find exactly the exact (and upstream's) boundary in every exp2f model.
    {
        struct Row {
            const char* name;
            std::vector<float> logits;
            float temperature;
            int top_k;
        };
        std::vector<Row> rows;
        rows.push_back({"flat151936", near_flat(151936, 7), 1.0f, 0});
        rows.push_back({"flat128256", near_flat(128256, 8), 0.6f, 0});
        rows.push_back({"flat151936_topk70000", near_flat(151936, 9), 1.0f, 70000});
        bool ok = true;
        int cases = 0, second_chunk = 0, third_chunk = 0;
        double worst_norm = 0, worst_p = 0;
        std::string first_failure;
        auto fail = [&](const std::string& what) {
            if (ok) {
                first_failure = what;
            }
            ok = false;
        };
        for (const Row& row : rows) {
            const auto keys = sorted_keys(row.logits);
            SamplingConfig cfg;
            cfg.temperature = row.temperature;
            cfg.top_k = row.top_k;
            cfg.seed = 0x5EED0000ull + static_cast<unsigned>(row.logits.size());
            cfg.top_p = 1.0f;
            const Exact full = exact_nucleus(keys, cfg);
            const int segment = (full.filtered + 255) / 256;
            int k = 0;
            for (int offset : {0, 1, 255, 256, 257, 400, 511, 512, 550, segment - 1}) {
                if (offset >= segment) {
                    continue;
                }
                const int owner = (17 + 23 * k++) % 200;
                const int j = owner * segment + offset;
                if (j >= full.filtered) {
                    continue;
                }
                const long double before = j > 0 ? full.cum[j - 1] : 0.0L;
                cfg.top_p = static_cast<float>(((before + full.cum[j]) / 2) / full.total);
                const Exact e = exact_nucleus(keys, cfg);
                const long double target = static_cast<long double>(static_cast<double>(cfg.top_p)) * e.total;
                const double margin = static_cast<double>(std::min(e.cum[j] - target, target - before) / e.total);
                if (e.support != j + 1 || margin <= 4 * sf::kTotalRelBound) {
                    fail(fmt("%s offset %d: case construction (exact support %d, wanted %d, margin %.3g)",
                             row.name,
                             offset,
                             e.support,
                             j + 1,
                             margin));
                    continue;
                }
                const unsigned long long inside = keys[j / 2], outside = keys[j + 3];
                const Result up_in = upstream_sorted(keys, cfg, position, inside, -1);
                if (up_in.support != j + 1) {
                    fail(fmt("%s offset %d: upstream support %d, exact %d", row.name, offset, up_in.support, j + 1));
                }
                for (ExpModel model : models) {
                    g_model = model;
                    const bool use_inside = model == ExpModel::exact || model == ExpModel::down2;
                    const Result f = fork_sorted(keys, cfg, position, use_inside ? inside : outside, -1);
                    ++cases;
                    second_chunk += offset >= 256 && offset < 512;
                    third_chunk += offset >= 512;
                    if (f.support != j + 1) {
                        fail(fmt("%s offset %d (%s): fork support %d, exact %d",
                                 row.name,
                                 offset,
                                 model_name(model),
                                 f.support,
                                 j + 1));
                        continue;
                    }
                    const double norm = static_cast<double>(std::fabs(f.normalizer - e.normalizer) / e.normalizer);
                    worst_norm = std::max(worst_norm, norm);
                    if (norm > sf::kTotalRelBound) {
                        fail(fmt("%s offset %d (%s): normaliser rel error %.3g",
                                 row.name,
                                 offset,
                                 model_name(model),
                                 norm));
                    }
                    const long double p = exact_probability(e, keys, use_inside ? j / 2 : j + 3);
                    const double perr = static_cast<double>(std::fabs(f.p - p));
                    worst_p = std::max(worst_p, perr);
                    if (perr > sf::kProbabilityAbsBound || (!use_inside && f.p != 0.0f)) {
                        fail(fmt("%s offset %d (%s): candidate p %.9g, exact %.9Lg",
                                 row.name,
                                 offset,
                                 model_name(model),
                                 f.p,
                                 p));
                    }
                    if (use_inside && f.token != up_in.token) {
                        fail(fmt("%s offset %d (%s): token %d, upstream %d",
                                 row.name,
                                 offset,
                                 model_name(model),
                                 f.token,
                                 up_in.token));
                    }
                }
                g_model = ExpModel::exact;
                ++position;
            }
        }
        ok = ok && second_chunk > 0 && third_chunk > 0;
        report(ok,
               "device_nucleus_boundary_in_every_chunk_of_the_segment",
               ok ? fmt("cases=%d second_chunk=%d third_chunk=%d", cases, second_chunk, third_chunk) : first_failure);
        std::printf("MEASURED device_nucleus_mid_step_normaliser_max_rel_error %.3e\n", worst_norm);
        std::printf("MEASURED device_nucleus_mid_step_probability_max_abs_error %.3e\n", worst_p);
    }

    // 2. The rescan ends below the target: first pass +2 ulp, rescan -2 ulp, top_p between the two masses of the
    //    first segment. The support must end at that segment's end, with the rescanned mass as the normaliser.
    {
        const auto logits = near_flat(151936, 10);
        const auto keys = sorted_keys(logits);
        SamplingConfig cfg;
        cfg.temperature = 1.0f;
        cfg.seed = 0xFA11BACCull;
        const Exact full = exact_nucleus(keys, cfg);
        const int segment = (full.filtered + 255) / 256;
        const sf::ExpScale scale = sf::exp_scale(cfg.temperature);
        g_model = ExpModel::split;
        double first = 0, rescan = 0, total = 0;
        t_calls = 0;
        t_first_pass = LONG_MAX;  // +2 ulp
        for (int i = 0; i < full.filtered; ++i) {
            const double term = sf::mass_term(sinfer::ops::sampling_key_float(keys[i]), full.maximum, scale);
            total += term;
            first += i < segment ? term : 0.0;
        }
        t_calls = 0;
        t_first_pass = 0;  // -2 ulp
        for (int i = 0; i < segment; ++i) {
            rescan += sf::mass_term(sinfer::ops::sampling_key_float(keys[i]), full.maximum, scale);
        }
        cfg.top_p = static_cast<float>(((first + rescan) / 2) / total);
        const double target = static_cast<double>(cfg.top_p) * total;
        const bool constructed = rescan < target * (1 - 1e-9) && target < first * (1 - 1e-9);
        std::vector<long> first_pass(256);
        for (int t = 0; t < 256; ++t) {
            first_pass[t] = std::clamp(full.filtered - t * segment, 0, segment);
        }
        const Result f = fork_sorted(keys, cfg, position++, keys[3], -1, first_pass);
        g_model = ExpModel::exact;
        const double norm_vs_rescan = std::fabs(f.normalizer - rescan) / rescan;
        const double norm_vs_exact =
            static_cast<double>(std::fabs(f.normalizer - full.cum[segment - 1]) / full.cum[segment - 1]);
        const bool ok = constructed && f.support == segment && norm_vs_rescan <= 1e-12 &&
                        norm_vs_exact <= sf::kTotalRelBound && f.p > 0;
        report(ok,
               "device_nucleus_unreached_target_ends_the_support_at_the_segment",
               fmt("constructed=%d support=%d segment=%d normaliser_vs_rescan=%.3g normaliser_vs_exact=%.3g",
                   constructed ? 1 : 0,
                   f.support,
                   segment,
                   norm_vs_rescan,
                   norm_vs_exact));
    }

    if (rescan_only) {
        std::printf("DONE %d/%d\n", g_passed, g_total);
        return g_passed == g_total ? 0 : 1;
    }

    // 3. Ordinary rows (one chunk per segment, filters, top_p = 1 with a candidate): the fork's boundary differs from
    //    the exact one only inside the decision band; where it agrees, normaliser, probability and token agree too.
    {
        bool ok = true;
        std::string first_failure;
        int cases = 0, differ = 0;
        double worst_norm = 0, worst_p = 0, worst_band = 0;
        for (int V : {32000, 4099}) {
            const auto logits = peaked(V, 40u + static_cast<unsigned>(V));
            const auto keys = sorted_keys(logits);
            struct Config {
                float T, top_p, min_p;
                int top_k;
            };
            const Config configs[] = {{1.0f, 0.5f, 0, 0},
                                      {1.0f, 0.9f, 0, 0},
                                      {0.6f, 0.95f, 0, 0},
                                      {1.0f, 0.9f, 0.05f, 0},
                                      {1.7f, 0.9f, 0, 2000},
                                      {1.0f, 1.0f, 0, 2000},
                                      {0.6f, 1.0f, 0.05f, 0}};
            for (const Config& c : configs) {
                SamplingConfig cfg;
                cfg.temperature = c.T;
                cfg.top_p = c.top_p;
                cfg.min_p = c.min_p;
                cfg.top_k = c.top_k;
                cfg.seed = 0xC0FFEEull * static_cast<unsigned>(V) + static_cast<unsigned>(cases);
                const Exact e = exact_nucleus(keys, cfg);
                const int rank = std::min(1, e.support - 1);
                const Result up = upstream_sorted(keys, cfg, position, keys[rank], -1);
                for (ExpModel model : {ExpModel::exact, ExpModel::random}) {
                    g_model = model;
                    const Result f = fork_sorted(keys, cfg, position, keys[rank], -1);
                    ++cases;
                    if (f.support != e.support) {
                        ++differ;
                        const double need = band_needed(e, cfg, f.support, e.support);
                        worst_band = std::max(worst_band, need);
                        if (need > sf::kTotalRelBound && ok) {
                            first_failure = fmt("V=%d top_p=%g: fork support %d, exact %d, outside the band (%.3g)",
                                                V,
                                                c.top_p,
                                                f.support,
                                                e.support,
                                                need);
                            ok = false;
                        }
                        continue;
                    }
                    const double norm = static_cast<double>(std::fabs(f.normalizer - e.normalizer) / e.normalizer);
                    const double perr = static_cast<double>(std::fabs(f.p - exact_probability(e, keys, rank)));
                    worst_norm = std::max(worst_norm, norm);
                    worst_p = std::max(worst_p, perr);
                    const bool tok_ok = up.support != f.support || up.token == f.token;
                    if ((norm > sf::kTotalRelBound || perr > sf::kProbabilityAbsBound || !tok_ok) && ok) {
                        first_failure = fmt("V=%d top_p=%g (%s): normaliser %.3g p %.3g token %d/%d",
                                            V,
                                            c.top_p,
                                            model_name(model),
                                            norm,
                                            perr,
                                            f.token,
                                            up.token);
                        ok = false;
                    }
                }
                g_model = ExpModel::exact;
                ++position;
            }
        }
        report(ok,
               "device_nucleus_small_rows_agree_with_the_oracle",
               ok ? fmt("cases=%d boundary_differs=%d", cases, differ) : first_failure);
        std::printf("MEASURED device_nucleus_small_rows_normaliser_max_rel_error %.3e\n", worst_norm);
        std::printf("MEASURED device_nucleus_small_rows_probability_max_abs_error %.3e\n", worst_p);
    }

    // 4. Untruncated route over a full vocabulary: the token is upstream's (same Gumbel keys over the same set) and
    //    the candidate probability is within the bound of the exact one.
    {
        bool ok = true;
        std::string first_failure;
        double worst_p = 0;
        int cases = 0;
        const auto logits = peaked(151936, 77);
        for (float T : {0.6f, 1.0f, 1.7f}) {
            for (float min_p : {0.0f, 0.05f}) {
                for (int candidate : {5, 12345}) {
                    SamplingConfig cfg;
                    cfg.temperature = T;
                    cfg.min_p = min_p;
                    cfg.seed = 0xABCDull + static_cast<unsigned>(cases);
                    float mx = -INFINITY;
                    for (float v : logits) {
                        mx = std::max(mx, v);
                    }
                    const float floor = min_p > 0 ? mx + T * logf(min_p) : -INFINITY;
                    std::vector<long double> terms;
                    for (float v : logits) {
                        if (v >= floor) {
                            terms.push_back(std::exp((static_cast<long double>(v) - mx) / T));
                        }
                    }
                    std::sort(terms.begin(), terms.end());
                    long double total = 0;
                    for (long double t : terms) {
                        total += t;
                    }
                    const long double p = logits[candidate] >= floor
                                              ? std::exp((static_cast<long double>(logits[candidate]) - mx) / T) / total
                                              : 0.0L;
                    g_model = ExpModel::exact;
                    const auto upstream_fn = [](auto&&... a) {
                        return sinfer::ops::sampling_untruncated_exact(a...);
                    };
                    const auto fork_fn = [](auto&&... a) {
                        return sf::sampling_untruncated_fp32(a...);
                    };
                    const Result up = untruncated(upstream_fn, logits, cfg, position, candidate);
                    for (ExpModel model : {ExpModel::exact, ExpModel::up2, ExpModel::down2}) {
                        g_model = model;
                        const Result f = untruncated(fork_fn, logits, cfg, position, candidate);
                        ++cases;
                        const double perr = static_cast<double>(std::fabs(f.p - p));
                        worst_p = std::max(worst_p, perr);
                        if ((f.token != up.token || perr > sf::kProbabilityAbsBound) && ok) {
                            first_failure =
                                fmt("T=%g min_p=%g cand=%d (%s): token %d/%d p %.9g upstream %.9g exact %.9Lg",
                                    T,
                                    min_p,
                                    candidate,
                                    model_name(model),
                                    f.token,
                                    up.token,
                                    f.p,
                                    up.p,
                                    p);
                            ok = false;
                        }
                    }
                    g_model = ExpModel::exact;
                    ++position;
                }
            }
        }
        report(ok,
               "device_untruncated_token_is_upstreams_and_probability_within_bound",
               ok ? fmt("cases=%d", cases) : first_failure);
        std::printf("MEASURED device_untruncated_probability_max_abs_error %.3e\n", worst_p);
    }

    std::printf("DONE %d/%d\n", g_passed, g_total);
    return g_passed == g_total ? 0 : 1;
}
