// GPU cases for the fork's FP32 sampler kernels (ledger T42) at vocabularies past 65,536 tokens.
//
// Upstream's sinfer_speculative_round_test, which fork_native.cmake also runs with SUROGATE_SERVE_SAMPLER_FP32=1,
// uses domains of 257 and 4099 tokens: a thread's segment then holds at most 17 elements, so the block rescan of
// sampling_sorted_fp32 never leaves its first 256-element chunk. At 151,936 tokens a segment holds 594 elements and at
// 128,256 it holds 501, so a boundary past the 256th element of its segment needs the multi-chunk rescan.
//
// 1. Device functions on the card's own exp2f: one block per case runs sampling_sorted_fp32 and upstream's
//    sampling_sorted on near-flat rows of 151,936 and 128,256 tokens (and 151,936 with top_k 70,000), with top_p placed
//    halfway between two cumulative masses of the long-double oracle so that the boundary falls at a chosen offset of
//    its segment, in the first, second and third chunk. Both must return exactly the oracle's support; the fork's
//    normaliser and candidate probability must be within the bounds of surogate_fork/sampler_fp32.h, and its token
//    must be upstream's. The untruncated route (sampling_untruncated_fp32 against sampling_untruncated_exact) must
//    return upstream's token and a probability within the bound.
// 2. The public sample() on an all-zero 151,936-token row with top_p 0.75: the support is exactly the first 113,952
//    token ids (every term is exactly 1, so every sum is exact on both routes), and the boundary lies at element 497 (from 0) of
//    thread 191's segment, in the second chunk. No sampled token may lie outside it. ctest runs this binary with the
//    switch unset (upstream's sampling_wide_kernel) and set to 1 (the fork's sampling_wide_fp32_kernel through
//    select()); the binary checks that the route it reports is the one the environment asked for.
//
// fork/native/cmake/fork_native.cmake builds it as sinfer_sampler_fp32_wide_test beside sinfer_speculative_round_test.
// Exit 77 without a CUDA device.

#include "api/ops/sampling.h"
#include "ops/common/sampling_workspace.h"
#include "ops/op_tester.h"
#include "surogate_fork/sampler_fp32.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace sinfer;
using namespace sinfer::test;
namespace sf = surogate_fork::sampler;

namespace {

constexpr int kPurpose = ops::kSamplePurposeDecode;

struct ProbeOut {
    int token;
    float p;
    int support;
    double normalizer;
};

__global__ void sort_keys_kernel(const float* logits, unsigned long long* keys, int n) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n) { keys[v] = isfinite(logits[v]) ? ops::sampling_sort_key(logits[v], v) : 0ull; }
}

template <bool Fork>
__global__ void sorted_probe_kernel(const unsigned long long* keys, int domain, const ops::SamplingConfig* configs,
                                    const int* positions, const unsigned long long* candidates, ProbeOut* out) {
    const int c = blockIdx.x;
    const unsigned long long* row = keys + static_cast<std::int64_t>(c) * domain;
    if constexpr (Fork) {
        __shared__ sf::SortedFp32Scratch scratch;
        const auto r = sf::sampling_sorted_fp32(row, domain, configs[c], positions[c], kPurpose, scratch, candidates[c]);
        if (threadIdx.x == 0) { out[c] = {r.token, r.candidate_probability, scratch.base.support, scratch.base.normalizer}; }
    } else {
        __shared__ ops::SortedSamplingScratch scratch;
        const auto r = ops::sampling_sorted(row, domain, configs[c], positions[c], kPurpose, scratch, candidates[c]);
        if (threadIdx.x == 0) { out[c] = {r.token, r.candidate_probability, scratch.support, scratch.normalizer}; }
    }
}

template <bool Fork>
__global__ void untruncated_probe_kernel(const __nv_bfloat16* logits, int domain, const ops::SamplingConfig* configs,
                                         const int* positions, const int* candidates, ProbeOut* out) {
    const int c = blockIdx.x;
    __shared__ ops::ExactSamplingScratch scratch;
    ops::ExactSample r;
    if constexpr (Fork) {
        r = sf::sampling_untruncated_fp32(logits, domain, configs[c], positions[c], kPurpose, scratch, candidates[c],
                                          candidates[c]);
    } else {
        r = ops::sampling_untruncated_exact(logits, domain, configs[c], positions[c], kPurpose, scratch, candidates[c],
                                            candidates[c]);
    }
    if (threadIdx.x == 0) { out[c] = {r.token, r.candidate_probability, 0, 0}; }
}

int key_index(unsigned long long key) { // sampling_key_index on the host
    return key == 0ull ? INT32_MAX : static_cast<int>(0xffffffffu - static_cast<unsigned int>(key));
}

std::vector<float> near_flat(int n, std::uint32_t seed) {
    std::vector<float> x(static_cast<std::size_t>(n));
    fill_uniform(x, seed, 0.0f, 0.25f);
    round_to_bf16(x);
    return x;
}

// Keys of `logits`, built by the device's sampling_sort_key and sorted descending on the host.
std::vector<unsigned long long> sorted_keys(const std::vector<float>& logits) {
    const int n = static_cast<int>(logits.size());
    DeviceBuffer d_logits = to_device(logits);
    DeviceBuffer d_keys(logits.size() * sizeof(unsigned long long));
    sort_keys_kernel<<<(n + 255) / 256, 256>>>(static_cast<const float*>(d_logits.p),
                                                static_cast<unsigned long long*>(d_keys.p), n);
    cuda_synchronize();
    auto keys = from_device<unsigned long long>(d_keys, logits.size());
    std::sort(keys.begin(), keys.end(), [](unsigned long long a, unsigned long long b) { return a > b; });
    return keys;
}

struct Oracle {
    int filtered = 0;
    std::vector<long double> term, cum;
    long double total = 0;
};

// Masses of the support after top_k (min_p unused here), in sorted order, in long double.
Oracle oracle(const std::vector<float>& logits, const std::vector<unsigned long long>& keys, float T, int top_k) {
    Oracle o;
    const int V = static_cast<int>(keys.size());
    o.filtered = top_k > 0 ? std::min(V, top_k) : V;
    const long double m = logits[static_cast<std::size_t>(key_index(keys[0]))];
    o.term.resize(static_cast<std::size_t>(o.filtered));
    o.cum.resize(static_cast<std::size_t>(o.filtered));
    long double s = 0, c = 0;
    for (int i = 0; i < o.filtered; ++i) {
        o.term[i] = std::exp((static_cast<long double>(logits[static_cast<std::size_t>(key_index(keys[i]))]) - m) / T);
        const long double y = o.term[i] - c, u = s + y;
        c = (u - s) - y;
        s = u;
        o.cum[i] = s;
    }
    o.total = s;
    return o;
}

int device_function_cases() {
    struct Row {
        const char* name;
        int domain;
        float temperature;
        int top_k;
        std::uint32_t seed;
    };
    const Row rows[] = {{"flat151936", 151936, 1.0f, 0, 7}, {"flat128256", 128256, 0.6f, 0, 8},
                        {"flat151936_topk70000", 151936, 1.0f, 70000, 9}};
    int failures = 0, cases = 0, multi_chunk = 0;
    for (const Row& row : rows) {
        const auto logits = near_flat(row.domain, row.seed);
        const auto keys = sorted_keys(logits);
        const Oracle o = oracle(logits, keys, row.temperature, row.top_k);
        const int segment = (o.filtered + 255) / 256;
        std::vector<ops::SamplingConfig> configs;
        std::vector<int> positions, wanted;
        std::vector<unsigned long long> candidates;
        std::vector<long double> probability, normaliser;
        int k = 0;
        for (int offset : {0, 1, 255, 256, 257, 400, 511, 512, 550, segment - 1}) {
            if (offset >= segment) { continue; }
            const int owner = (17 + 23 * k++) % 200;
            const int j = owner * segment + offset;
            if (j + 3 >= o.filtered) { continue; }
            const long double before = j > 0 ? o.cum[j - 1] : 0.0L;
            ops::SamplingConfig cfg;
            cfg.temperature = row.temperature;
            cfg.top_k = row.top_k;
            cfg.top_p = static_cast<float>(((before + o.cum[j]) / 2) / o.total);
            cfg.seed = 0x5EED0000ull + static_cast<unsigned>(configs.size());
            const long double target = static_cast<long double>(static_cast<double>(cfg.top_p)) * o.total;
            const double margin = static_cast<double>(std::min(o.cum[j] - target, target - before) / o.total);
            if (!(target > before && target <= o.cum[j]) || margin <= 4 * sf::kTotalRelBound) {
                std::cerr << row.name << " offset " << offset << ": case construction failed\n";
                ++failures;
                continue;
            }
            const bool inside = configs.size() % 2 == 0;
            configs.push_back(cfg);
            positions.push_back(11 + static_cast<int>(configs.size()));
            wanted.push_back(j + 1);
            candidates.push_back(keys[static_cast<std::size_t>(inside ? j / 2 : j + 3)]);
            probability.push_back(inside ? o.term[static_cast<std::size_t>(j / 2)] / o.cum[j] : 0.0L);
            normaliser.push_back(o.cum[j]);
            multi_chunk += offset >= 256;
        }
        const int n = static_cast<int>(configs.size());
        std::vector<unsigned long long> all_keys;
        all_keys.reserve(keys.size() * static_cast<std::size_t>(n));
        for (int c = 0; c < n; ++c) { all_keys.insert(all_keys.end(), keys.begin(), keys.end()); }
        DeviceBuffer d_keys = to_device(all_keys), d_configs = to_device(configs), d_positions = to_device(positions),
                     d_candidates = to_device(candidates);
        DeviceBuffer d_fork(sizeof(ProbeOut) * static_cast<std::size_t>(n)),
            d_up(sizeof(ProbeOut) * static_cast<std::size_t>(n));
        const auto* k_ptr = static_cast<const unsigned long long*>(d_keys.p);
        const auto* c_ptr = static_cast<const ops::SamplingConfig*>(d_configs.p);
        const auto* p_ptr = static_cast<const int*>(d_positions.p);
        const auto* cand_ptr = static_cast<const unsigned long long*>(d_candidates.p);
        sorted_probe_kernel<true><<<n, ops::kSamplerBlock>>>(k_ptr, row.domain, c_ptr, p_ptr, cand_ptr,
                                                             static_cast<ProbeOut*>(d_fork.p));
        sorted_probe_kernel<false><<<n, ops::kSamplerBlock>>>(k_ptr, row.domain, c_ptr, p_ptr, cand_ptr,
                                                              static_cast<ProbeOut*>(d_up.p));
        cuda_synchronize();
        const auto fork = from_device<ProbeOut>(d_fork, static_cast<std::size_t>(n));
        const auto up = from_device<ProbeOut>(d_up, static_cast<std::size_t>(n));
        for (int c = 0; c < n; ++c) {
            ++cases;
            const double norm = static_cast<double>(std::fabs(fork[c].normalizer - normaliser[c]) / normaliser[c]);
            const double perr = static_cast<double>(std::fabs(fork[c].p - probability[c]));
            const bool ok = fork[c].support == wanted[c] && up[c].support == wanted[c] &&
                            norm <= sf::kTotalRelBound && perr <= sf::kProbabilityAbsBound &&
                            fork[c].token == up[c].token;
            if (!ok) {
                std::cerr << row.name << " case " << c << ": support fork " << fork[c].support << " upstream "
                          << up[c].support << " exact " << wanted[c] << ", normaliser rel error " << norm
                          << ", p error " << perr << ", token fork " << fork[c].token << " upstream " << up[c].token
                          << '\n';
                ++failures;
            }
        }
    }
    if (multi_chunk == 0) {
        std::cerr << "no case reached the second chunk of a segment\n";
        ++failures;
    }
    std::cout << "sorted device-function cases: " << cases << " (" << multi_chunk << " past the first chunk), "
              << failures << " failures\n";
    return failures;
}

int untruncated_cases() {
    constexpr int domain = 151936;
    std::vector<float> logits(domain);
    std::mt19937 rng(77);
    std::normal_distribution<float> normal(0.0f, 2.0f);
    for (auto& x : logits) { x = normal(rng); }
    logits[5] += 6.0f;
    round_to_bf16(logits);
    const float mx = *std::max_element(logits.begin(), logits.end());
    std::vector<ops::SamplingConfig> configs;
    std::vector<int> positions, candidates;
    std::vector<long double> expected;
    for (float T : {0.6f, 1.0f, 1.7f}) {
        for (float min_p : {0.0f, 0.05f}) {
            for (int candidate : {5, 12345}) {
                ops::SamplingConfig cfg;
                cfg.temperature = T;
                cfg.min_p = min_p;
                cfg.seed = 0xABCDull + configs.size();
                const float floor = min_p > 0 ? mx + T * std::log(min_p) : -INFINITY;
                std::vector<long double> terms;
                for (float x : logits) {
                    if (x >= floor) { terms.push_back(std::exp((static_cast<long double>(x) - mx) / T)); }
                }
                std::sort(terms.begin(), terms.end());
                long double total = 0;
                for (long double t : terms) { total += t; }
                configs.push_back(cfg);
                positions.push_back(100 + static_cast<int>(configs.size()));
                candidates.push_back(candidate);
                expected.push_back(logits[candidate] >= floor
                                       ? std::exp((static_cast<long double>(logits[candidate]) - mx) / T) / total
                                       : 0.0L);
            }
        }
    }
    const int n = static_cast<int>(configs.size());
    DeviceBuffer d_logits = to_device_bf16(logits), d_configs = to_device(configs), d_positions = to_device(positions),
                 d_candidates = to_device(candidates);
    DeviceBuffer d_fork(sizeof(ProbeOut) * static_cast<std::size_t>(n)),
        d_up(sizeof(ProbeOut) * static_cast<std::size_t>(n));
    const auto* l_ptr = static_cast<const __nv_bfloat16*>(d_logits.p);
    const auto* c_ptr = static_cast<const ops::SamplingConfig*>(d_configs.p);
    const auto* p_ptr = static_cast<const int*>(d_positions.p);
    const auto* cand_ptr = static_cast<const int*>(d_candidates.p);
    untruncated_probe_kernel<true><<<n, ops::kSamplerBlock>>>(l_ptr, domain, c_ptr, p_ptr, cand_ptr,
                                                              static_cast<ProbeOut*>(d_fork.p));
    untruncated_probe_kernel<false><<<n, ops::kSamplerBlock>>>(l_ptr, domain, c_ptr, p_ptr, cand_ptr,
                                                               static_cast<ProbeOut*>(d_up.p));
    cuda_synchronize();
    const auto fork = from_device<ProbeOut>(d_fork, static_cast<std::size_t>(n));
    const auto up = from_device<ProbeOut>(d_up, static_cast<std::size_t>(n));
    int failures = 0;
    for (int c = 0; c < n; ++c) {
        const double perr = static_cast<double>(std::fabs(fork[c].p - expected[c]));
        if (fork[c].token != up[c].token || perr > sf::kProbabilityAbsBound) {
            std::cerr << "untruncated case " << c << ": token fork " << fork[c].token << " upstream " << up[c].token
                      << ", p error " << perr << '\n';
            ++failures;
        }
    }
    std::cout << "untruncated device-function cases: " << n << ", " << failures << " failures\n";
    return failures;
}

// The public sample() on an all-zero row: support exactly the first ceil(0.75 * domain) token ids.
int public_sample_case() {
    constexpr int domain = 151936, batch = 32, calls = 64;
    constexpr int support = (3 * domain + 3) / 4; // 113,952
    const std::vector<std::uint16_t> zeros(static_cast<std::size_t>(domain) * batch, f32_to_bf16(0.0f));
    DeviceBuffer d_logits = to_device(zeros);
    ops::SamplingConfig cfg;
    cfg.temperature = 1;
    cfg.top_p = 0.75f;
    cfg.seed = 0x7357ull;
    std::vector<ops::SamplingConfig> configs(batch, cfg);
    DeviceBuffer d_configs = to_device(configs);
    std::vector<int> positions(static_cast<std::size_t>(batch) * calls);
    for (std::size_t i = 0; i < positions.size(); ++i) { positions[i] = static_cast<int>(i); }
    DeviceBuffer d_positions = to_device(positions);
    DeviceBuffer d_out(positions.size() * sizeof(std::int32_t));
    Tensor logits_tensor(d_logits.p, DType::BF16, {domain, batch});
    const std::size_t workspace_bytes = ops::sampling_workspace_capacity_bytes(domain, batch, batch);
    WorkspaceArena workspace(std::max<std::size_t>(256, workspace_bytes));
    for (int call = 0; call < calls; ++call) {
        Tensor out(static_cast<std::int32_t*>(d_out.p) + call * batch, DType::I32, {batch});
        Tensor pos(static_cast<std::int32_t*>(d_positions.p) + call * batch, DType::I32, {batch});
        ops::sample(logits_tensor, out, domain, static_cast<const ops::SamplingConfig*>(d_configs.p), pos,
                    kPurpose, workspace, nullptr);
    }
    cuda_synchronize();
    const auto tokens = from_device<int>(d_out, positions.size());
    int outside = 0, upper_half = 0;
    for (int t : tokens) {
        outside += t < 0 || t >= support;
        upper_half += t >= support / 2 && t < support;
    }
    const double fraction = static_cast<double>(upper_half) / static_cast<double>(tokens.size());
    const int failures = (outside > 0) + (std::fabs(fraction - 0.5) > 0.05);
    std::cout << "public sample(): " << tokens.size() << " draws, " << outside << " outside the support of "
              << support << ", upper-half fraction " << fraction << ", route "
              << (sf::sampler_fp32_enabled() ? "fork FP32" : "upstream FP64") << '\n';
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    const char* env = std::getenv("SUROGATE_SERVE_SAMPLER_FP32");
    const bool asked = env != nullptr && std::strcmp(env, "1") == 0;
    int failures = 0;
    if (sf::sampler_fp32_enabled() != asked) {
        std::cerr << "the sampler route does not follow SUROGATE_SERVE_SAMPLER_FP32\n";
        ++failures;
    }
    failures += device_function_cases();
    failures += untruncated_cases();
    failures += public_sample_case();
    std::cout << (failures == 0 ? "OK" : "FAIL") << " T42 wide-vocabulary cases\n";
    return failures == 0 ? 0 : 1;
}
