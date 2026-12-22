// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host check of the fork's FP32 sampler normalisers (ledger T42), built and run by
// fork/patches/tests/native/test_sampler_fp32.py with the host compiler and -ffp-contract=off.
//
// It includes the arithmetic the kernels call (surogate_fork/sampler_fp32.h: mass_term, CompensatedSum, exp_scale,
// probability) and replays, thread by thread, the block structure of the two kernels in
// surogate_fork/sampler_fp32.cuh (256 threads; strided terms and the halving double reduction of exact_sum for the
// untruncated route; contiguous segments, the Hillis-Steele double scan and the block rescan of the boundary segment
// for the nucleus route). The same replay of upstream's FP64 code (sampling_exact.cuh, sampling_sorted.cuh) runs
// beside it. Both are compared with a long-double oracle (64-bit significand) on adversarial distributions. The
// device exp2f, documented to 2 ulp, is modelled by perturbing the host exp2f by -2, 0 and +2 ulp on every term, and
// by a pseudo-random per-call choice in [-2, 2] ulp.
//
// Output: one line per check, "PASS <name> <detail>" or "FAIL <name> <detail>", then "MEASURED <key> <value>" lines
// (the largest errors seen), then "DONE <passed>/<total>". The exit code is 0 only when every check passed.

#include "surogate_fork/sampler_fp32.h"

#include <algorithm>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace sf = surogate_fork::sampler;

// ---------------------------------------------------------------------------------------------- device exp2f model
static int g_exp_ulps = 0;         // fixed perturbation in ulp, applied to every call
static bool g_exp_random = false;  // per-call perturbation in [-2, 2] ulp instead
static std::uint64_t g_exp_state = 1;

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
    float v = std::exp2(x);
    if (!(v > 0.0f) || !std::isfinite(v)) {
        return v;
    }
    if (g_exp_random) {
        g_exp_state = g_exp_state * 6364136223846793005ULL + 1442695040888963407ULL;
        return step_ulps(v, static_cast<int>((g_exp_state >> 33) % 5) - 2);
    }
    return step_ulps(v, g_exp_ulps);
}

// ---------------------------------------------------------------------------------------------- helpers
constexpr int kBlock = 256;

static float bf16_round(float x) {  // round to nearest even, as __float2bfloat16 (no NaN here)
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    u &= 0xFFFF0000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

static std::uint64_t splitmix64(std::uint64_t x) {  // sampling_device.cuh's sampling_splitmix64
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static float uniform24(std::uint64_t seed, int position) {  // sampling_uniform(seed, position, purpose 0, sub 0)
    std::uint64_t key =
        splitmix64(seed ^ (static_cast<std::uint64_t>(static_cast<unsigned>(position)) * 0xD1B54A32D192ED03ull));
    key = splitmix64(key);
    return static_cast<float>(static_cast<unsigned>(key >> 40)) * (1.0f / 16777216.0f);
}

// exact_sum: the halving tree of sampling_exact.cuh over 256 doubles.
static double tree_sum(std::vector<double> v) {
    for (int step = kBlock / 2; step > 0; step /= 2) {
        for (int t = 0; t < step; ++t) {
            v[t] += v[t + step];
        }
    }
    return v[0];
}

// The Hillis-Steele inclusive scan of sampling_sorted (reads before writes in each step).
static void block_scan(std::vector<double>& v) {
    for (int step = 1; step < kBlock; step *= 2) {
        std::vector<double> add(kBlock, 0.0);
        for (int t = step; t < kBlock; ++t) {
            add[t] = v[t - step];
        }
        for (int t = 0; t < kBlock; ++t) {
            v[t] += add[t];
        }
    }
}

// ---------------------------------------------------------------------------------------------- oracle
// Long-double terms summed in ascending order with Kahan compensation: relative error ~1e-19.
static long double oracle_term(float x, float m, float T) {
    return std::exp((static_cast<long double>(x) - static_cast<long double>(m)) / static_cast<long double>(T));
}

static long double oracle_sum(const std::vector<float>& xs, float m, float T, float floor) {
    std::vector<long double> terms;
    terms.reserve(xs.size());
    for (float x : xs) {
        if (std::isfinite(x) && x >= floor) {
            terms.push_back(oracle_term(x, m, T));
        }
    }
    std::sort(terms.begin(), terms.end());
    long double s = 0, c = 0;
    for (long double t : terms) {
        const long double y = t - c;
        const long double u = s + y;
        c = (u - s) - y;
        s = u;
    }
    return s;
}

// ---------------------------------------------------------------------------------------------- untruncated route
struct Untruncated {
    float max;
    double total;
};

// sampling_untruncated_fp32: strided terms, CompensatedSum per thread, exact_sum.
static Untruncated untruncated_fp32(const std::vector<float>& x, float T, float min_p) {
    float max = -INFINITY;
    for (float v : x) {
        max = std::fmax(max, v);
    }
    const float floor = min_p > 0 ? max + T * std::log(min_p) : -INFINITY;
    const sf::ExpScale scale = sf::exp_scale(T);
    std::vector<double> part(kBlock);
    for (int t = 0; t < kBlock; ++t) {
        sf::CompensatedSum s;
        for (std::size_t v = t; v < x.size(); v += kBlock) {
            if (!std::isfinite(x[v]) || x[v] < floor) {
                continue;
            }
            s.add(sf::mass_term(x[v], max, scale));
        }
        part[t] = s.value();
    }
    return {max, tree_sum(part)};
}

// sampling_untruncated_exact (upstream): strided double terms, exact_sum.
static Untruncated untruncated_fp64(const std::vector<float>& x, float T, float min_p) {
    float max = -INFINITY;
    for (float v : x) {
        max = std::fmax(max, v);
    }
    const float floor = min_p > 0 ? max + T * std::log(min_p) : -INFINITY;
    std::vector<double> part(kBlock);
    for (int t = 0; t < kBlock; ++t) {
        double s = 0;
        for (std::size_t v = t; v < x.size(); v += kBlock) {
            if (!std::isfinite(x[v]) || x[v] < floor) {
                continue;
            }
            s += std::exp((static_cast<double>(x[v]) - max) / T);
        }
        part[t] = s;
    }
    return {max, tree_sum(part)};
}

// ---------------------------------------------------------------------------------------------- nucleus route
struct Nucleus {
    int support;
    double normalizer;
};

// sampling_sorted_fp32 on keys sorted descending (s[0] is the maximum), support already cut by min_p / top_k.
static Nucleus nucleus_fp32(const std::vector<float>& s, int support, float T, float top_p) {
    const float maximum = s[0];
    const sf::ExpScale scale = sf::exp_scale(T);
    const int segment = (support + kBlock - 1) / kBlock;
    std::vector<double> mass(kBlock);
    for (int t = 0; t < kBlock; ++t) {
        sf::CompensatedSum part;
        const int begin = t * segment, end = std::min(begin + segment, support);
        for (int i = begin; i < end; ++i) {
            part.add(sf::mass_term(s[i], maximum, scale));
        }
        mass[t] = part.value();
    }
    block_scan(mass);
    const double total = mass[kBlock - 1];
    if (!(top_p < 1)) {
        return {support, total};
    }
    const double target = std::fmax(static_cast<double>(top_p) * total, 1e-300);
    int owner = -1;
    double running = 0;
    for (int t = 0; t < kBlock; ++t) {
        const double prefix = t ? mass[t - 1] : 0;
        if (prefix < target && mass[t] >= target) {
            owner = t;
            running = prefix;
        }
    }
    if (owner < 0) {
        return {support, 1.0};
    }
    const int first = owner * segment, last = std::min(first + segment, support);
    for (int base = first; base < last; base += kBlock) {
        std::vector<double> chunk(kBlock, 0.0);
        for (int t = 0; t < kBlock; ++t) {
            const int i = base + t;
            chunk[t] = i < last ? static_cast<double>(sf::mass_term(s[i], maximum, scale)) : 0.0;
        }
        block_scan(chunk);
        for (int t = 0; t < kBlock; ++t) {
            const int i = base + t;
            if (i < last && running + chunk[t] >= target) {
                return {i + 1, running + chunk[t]};
            }
        }
        running += chunk[kBlock - 1];
    }
    return {last, running};
}

// sampling_sorted (upstream): contiguous double segments, the same scan, the owner's serial double rescan.
static Nucleus nucleus_fp64(const std::vector<float>& s, int support, float T, float top_p) {
    const float maximum = s[0];
    const int segment = (support + kBlock - 1) / kBlock;
    std::vector<double> mass(kBlock);
    for (int t = 0; t < kBlock; ++t) {
        double m = 0;
        const int begin = t * segment, end = std::min(begin + segment, support);
        for (int i = begin; i < end; ++i) {
            m += std::exp((static_cast<double>(s[i]) - maximum) / T);
        }
        mass[t] = m;
    }
    block_scan(mass);
    const double total = mass[kBlock - 1];
    if (!(top_p < 1)) {
        return {support, total};
    }
    const double target = std::fmax(static_cast<double>(top_p) * total, 1e-300);
    Nucleus out{support, 1.0};
    for (int t = 0; t < kBlock; ++t) {
        const double prefix = t ? mass[t - 1] : 0;
        if (prefix < target && mass[t] >= target) {
            const int begin = t * segment, end = std::min(begin + segment, support);
            double cumulative = prefix;
            for (int i = begin; i < end; ++i) {
                cumulative += std::exp((static_cast<double>(s[i]) - maximum) / T);
                if (cumulative >= target || i + 1 == end) {
                    return {i + 1, cumulative};
                }
            }
        }
    }
    return out;
}

// The exact nucleus: the smallest prefix whose oracle mass reaches top_p times the oracle total.
struct NucleusOracle {
    long double total;
    std::vector<long double> cumulative;  // cumulative[i] = mass of s[0..i]
    int support(float top_p) const {      // the exact boundary for top_p
        if (!(top_p < 1)) {
            return static_cast<int>(cumulative.size());
        }
        const long double target = static_cast<long double>(top_p) * total;
        return static_cast<int>(std::lower_bound(cumulative.begin(), cumulative.end(), target) - cumulative.begin()) +
               1;
    }
};

static NucleusOracle nucleus_oracle(const std::vector<float>& s, int support, float T) {
    NucleusOracle o{0, std::vector<long double>(support)};
    long double c = 0, run = 0;
    for (int i = 0; i < support; ++i) {  // descending terms: Kahan keeps ~1e-19 relative
        const long double y = oracle_term(s[i], s[0], T) - c;
        const long double u = run + y;
        c = (u - run) - y;
        run = u;
        o.cumulative[i] = run;
    }
    o.total = run;
    return o;
}

// ---------------------------------------------------------------------------------------------- distributions
struct Row {
    std::string name;
    std::vector<float> logits;  // adjusted logits, bf16 values
};

static std::vector<Row> distributions(int V, std::uint32_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    std::vector<Row> rows;
    auto add = [&](const std::string& name, auto&& gen) {
        Row r{name + "_V" + std::to_string(V), std::vector<float>(V)};
        for (int v = 0; v < V; ++v) {
            r.logits[v] = bf16_round(gen(v));
        }
        rows.push_back(std::move(r));
    };
    add("flat", [&](int) { return 3.0f; });
    add("flat_noise", [&](int) { return 3.0f + 0.01f * gauss(rng); });
    add("spike_tail", [&](int v) { return v == 17 ? 0.0f : -5.0f - 15.0f * uni(rng); });
    add("gauss1", [&](int) { return gauss(rng); });
    add("gauss3", [&](int) { return 3.0f * gauss(rng); });
    add("gauss10", [&](int) { return 10.0f * gauss(rng); });
    add("zipf", [&](int v) { return -1.1f * std::log(1.0f + static_cast<float>(v)); });
    add("wide_range", [&](int) { return -80.0f + 100.0f * uni(rng); });
    add("ties", [&](int v) { return static_cast<float>(v % 7) * 0.5f - 2.0f; });
    add("heavy_tail_at_depth", [&](int v) { return v == 0 ? 0.0f : -10.0f; });  // mass at |b| = 14.4 bits
    add("bimodal", [&](int v) { return (v % 2 ? 8.0f : -8.0f) + 0.5f * gauss(rng); });
    add("big_values", [&](int) { return 2000.0f + 40.0f * gauss(rng); });  // large |x|: x - m rounds in fp32
    return rows;
}

// ---------------------------------------------------------------------------------------------- checks
static int g_pass = 0, g_total = 0;
static void report(bool ok, const char* name, const std::string& detail) {
    ++g_total;
    g_pass += ok;
    std::printf("%s %s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
}

static std::string fmt(const char* f, double a, double b = 0, double c = 0) {
    char buf[256];
    std::snprintf(buf, sizeof buf, f, a, b, c);
    return buf;
}

static void set_exp(int mode) {  // mode 3 = random per call
    g_exp_random = mode == 3;
    g_exp_ulps = mode == 3 ? 0 : mode;
    g_exp_state = 0x5EED;
}
static const int kExpModes[] = {-2, 0, 2, 3};

int main() {
    const float temps[] = {0.05f, 0.6f, 1.0f, 1.7f};
    const float top_ps[] = {0.5f, 0.9f, 0.95f, 0.999f};
    const float min_ps[] = {0.0f, 0.05f};
    std::vector<Row> rows;
    for (int V : {151936, 32000}) {
        auto r = distributions(V, 1234u + static_cast<unsigned>(V));
        rows.insert(rows.end(), r.begin(), r.end());
    }

    // 1. Per-term relative error of mass_term, over d = x - m on a dense grid and several temperatures.
    {
        double worst = 0;
        const double bound = sf::kTermRelBound;
        for (int mode : kExpModes) {
            set_exp(mode);
            for (float T : {0.05f, 0.3f, 0.6f, 1.0f, 1.7f, 3.0f}) {
                const sf::ExpScale scale = sf::exp_scale(T);
                std::mt19937 rng(99);
                std::uniform_real_distribution<float> mag(0.0f, 1.0f);
                for (int n = 0; n < 200000; ++n) {
                    const float m = bf16_round(40.0f * (mag(rng) - 0.5f));
                    const float x = bf16_round(m - 100.0f * T * mag(rng));
                    if (x > m) {
                        continue;
                    }
                    const long double ref = oracle_term(x, m, T);
                    if (ref < 1e-30L) {
                        continue;
                    }
                    const float got = sf::mass_term(x, m, scale);
                    worst = std::max(worst, static_cast<double>(std::fabs((got - ref) / ref)));
                }
            }
        }
        report(worst <= bound, "mass_term_relative_error_within_3ulp", fmt("worst=%.3e bound=%.3e", worst, bound));
        std::printf("MEASURED mass_term_max_rel_error %.3e\n", worst);
    }

    // 2. Untruncated totals and candidate probabilities, fp32 and upstream fp64, against the oracle.
    double worst_total_fp32 = 0, worst_total_fp64 = 0, worst_p_fp32 = 0, worst_p_fp64 = 0;
    {
        bool ok_total = true, ok_p = true;
        for (const Row& row : rows) {
            for (float T : temps) {
                for (float min_p : min_ps) {
                    const float max = *std::max_element(row.logits.begin(), row.logits.end());
                    const float floor = min_p > 0 ? max + T * std::log(min_p) : -INFINITY;
                    const long double ref = oracle_sum(row.logits, max, T, floor);
                    set_exp(0);
                    const Untruncated up = untruncated_fp64(row.logits, T, min_p);
                    worst_total_fp64 =
                        std::max(worst_total_fp64, static_cast<double>(std::fabs((up.total - ref) / ref)));
                    for (int mode : kExpModes) {
                        set_exp(mode);
                        const Untruncated got = untruncated_fp32(row.logits, T, min_p);
                        const double rel = static_cast<double>(std::fabs((got.total - ref) / ref));
                        worst_total_fp32 = std::max(worst_total_fp32, rel);
                        if (rel > sf::kTotalRelBound) {
                            ok_total = false;
                            std::printf("  total %s T=%g min_p=%g mode=%d rel=%.3e\n",
                                        row.name.c_str(),
                                        T,
                                        min_p,
                                        mode,
                                        rel);
                        }
                        // candidates: the maximum, the middle index, a tail index
                        for (int cand : {static_cast<int>(std::max_element(row.logits.begin(), row.logits.end()) -
                                                          row.logits.begin()),
                                         static_cast<int>(row.logits.size() / 2),
                                         static_cast<int>(row.logits.size() - 3)}) {
                            const float x = row.logits[cand];
                            if (!(x >= floor)) {
                                continue;
                            }
                            const long double pref = oracle_term(x, max, T) / ref;
                            const float p = sf::probability(sf::mass_term(x, max, sf::exp_scale(T)), got.total);
                            const double err = static_cast<double>(std::fabs(p - pref));
                            worst_p_fp32 = std::max(worst_p_fp32, err);
                            if (err > sf::kProbabilityAbsBound) {
                                ok_p = false;
                                std::printf("  p %s T=%g cand=%d err=%.3e\n", row.name.c_str(), T, cand, err);
                            }
                            if (mode == 0) {
                                const float pu =
                                    static_cast<float>(std::exp((static_cast<double>(x) - max) / T) / up.total);
                                worst_p_fp64 = std::max(worst_p_fp64, static_cast<double>(std::fabs(pu - pref)));
                            }
                        }
                    }
                }
            }
        }
        report(ok_total,
               "untruncated_total_within_bound",
               fmt("worst=%.3e bound=%.3e", worst_total_fp32, sf::kTotalRelBound));
        report(ok_p,
               "untruncated_candidate_probability_within_bound",
               fmt("worst=%.3e bound=%.3e", worst_p_fp32, sf::kProbabilityAbsBound));
        std::printf("MEASURED untruncated_total_max_rel_error_fp32 %.3e\n", worst_total_fp32);
        std::printf("MEASURED untruncated_total_max_rel_error_fp64_upstream %.3e\n", worst_total_fp64);
        std::printf("MEASURED untruncated_p_max_abs_error_fp32 %.3e\n", worst_p_fp32);
        std::printf("MEASURED untruncated_p_max_abs_error_fp64_upstream %.3e\n", worst_p_fp64);
    }

    // 3. Nucleus route: boundary, normaliser and the boundary token's probability against the oracle; boundaries that
    //    differ from the oracle must lie in the decision band. Two sets of top_p: the grid {0.5, 0.9, 0.95, 0.999}
    //    and values placed on exact steps of the cumulative mass (as close as a float gets), the adversarial case.
    {
        long cases[2] = {0, 0}, flips_fp32[2] = {0, 0}, flips_fp64[2] = {0, 0}, fp32_vs_fp64[2] = {0, 0};
        long outside_band = 0;
        double worst_norm = 0, worst_pb = 0;
        bool ok_norm = true, ok_pb = true;
        for (const Row& row : rows) {
            std::vector<float> sorted(row.logits);
            std::sort(sorted.begin(), sorted.end(), std::greater<float>());
            for (float T : temps) {
                for (float min_p : min_ps) {
                    const float floor = min_p > 0 ? sorted[0] + T * std::log(min_p) : -INFINITY;
                    int support = 0;
                    while (support < static_cast<int>(sorted.size()) && sorted[support] >= floor) {
                        ++support;
                    }
                    const NucleusOracle o = nucleus_oracle(sorted, support, T);
                    std::vector<std::pair<float, int>> top_p_list;  // (top_p, set)
                    for (float tp : top_ps) {
                        top_p_list.push_back({tp, 0});
                    }
                    for (int k : {1, 3, 10, support / 3, support / 2}) {
                        if (k >= 1 && k < support) {
                            const float tp = static_cast<float>(o.cumulative[k - 1] / o.total);
                            if (tp < 1.0f) {
                                top_p_list.push_back({tp, 1});
                            }
                        }
                    }
                    for (const auto& [top_p, set] : top_p_list) {
                        const int ref_support = o.support(top_p);
                        const long double ref_norm = o.cumulative[ref_support - 1];
                        set_exp(0);
                        const Nucleus up = nucleus_fp64(sorted, support, T, top_p);
                        if (up.support != ref_support) {
                            ++flips_fp64[set];
                        }
                        for (int mode : kExpModes) {
                            set_exp(mode);
                            const Nucleus got = nucleus_fp32(sorted, support, T, top_p);
                            ++cases[set];
                            if (mode == 0 && got.support != up.support) {
                                ++fp32_vs_fp64[set];
                            }
                            if (got.support != ref_support) {
                                ++flips_fp32[set];
                                // the band: the exact cumulative mass at the earlier boundary is within bound * total
                                // of the target (every boundary between the two lies in between)
                                const long double target = static_cast<long double>(top_p) * o.total;
                                const int lo = std::min(got.support, ref_support) - 1;
                                const int hi = std::max(got.support, ref_support) - 2;
                                const long double margin =
                                    std::max(std::fabs(o.cumulative[lo] - target),
                                             std::fabs(o.cumulative[std::max(lo, hi)] - target)) /
                                    o.total;
                                if (margin > sf::kTotalRelBound) {
                                    ++outside_band;
                                    std::printf("  flip outside band %s T=%g top_p=%.9g got=%d ref=%d margin=%.3e\n",
                                                row.name.c_str(),
                                                T,
                                                top_p,
                                                got.support,
                                                ref_support,
                                                static_cast<double>(margin));
                                }
                                continue;  // normaliser comparisons only for agreeing boundaries
                            }
                            const double nrel = static_cast<double>(std::fabs((got.normalizer - ref_norm) / ref_norm));
                            worst_norm = std::max(worst_norm, nrel);
                            if (nrel > sf::kTotalRelBound) {
                                ok_norm = false;
                                std::printf("  normaliser %s T=%g top_p=%.9g rel=%.3e\n",
                                            row.name.c_str(),
                                            T,
                                            top_p,
                                            nrel);
                            }
                            // the boundary token (smallest probability in the support) and the most likely one
                            for (int b : {got.support - 1, 0}) {
                                const long double pref = oracle_term(sorted[b], sorted[0], T) / ref_norm;
                                const float p = sf::probability(sf::mass_term(sorted[b], sorted[0], sf::exp_scale(T)),
                                                                got.normalizer);
                                const double err = static_cast<double>(std::fabs(p - pref));
                                worst_pb = std::max(worst_pb, err);
                                if (err > sf::kProbabilityAbsBound) {
                                    ok_pb = false;
                                }
                            }
                        }
                    }
                }
            }
        }
        const long all_cases = cases[0] + cases[1], all_flips = flips_fp32[0] + flips_fp32[1];
        report(outside_band == 0,
               "nucleus_boundary_differs_only_inside_the_band",
               fmt("cases=%.0f flips=%.0f outside=%.0f",
                   static_cast<double>(all_cases),
                   static_cast<double>(all_flips),
                   static_cast<double>(outside_band)));
        report(ok_norm,
               "nucleus_normaliser_within_bound",
               fmt("worst=%.3e bound=%.3e", worst_norm, sf::kTotalRelBound));
        report(ok_pb,
               "nucleus_probability_within_bound",
               fmt("worst=%.3e bound=%.3e", worst_pb, sf::kProbabilityAbsBound));
        const char* names[2] = {"grid", "on_step"};
        for (int set = 0; set < 2; ++set) {
            std::printf("MEASURED nucleus_%s_cases %ld\n", names[set], cases[set]);
            std::printf("MEASURED nucleus_%s_boundary_differs_from_oracle_fp32 %ld of %ld\n",
                        names[set],
                        flips_fp32[set],
                        cases[set]);
            std::printf("MEASURED nucleus_%s_boundary_differs_from_oracle_fp64_upstream %ld of %ld\n",
                        names[set],
                        flips_fp64[set],
                        cases[set] / 4);
            std::printf("MEASURED nucleus_%s_boundary_fp32_vs_fp64_upstream_exact_exp %ld of %ld\n",
                        names[set],
                        fp32_vs_fp64[set],
                        cases[set] / 4);
        }
        std::printf("MEASURED nucleus_normaliser_max_rel_error_fp32 %.3e\n", worst_norm);
        std::printf("MEASURED nucleus_probability_max_abs_error_fp32 %.3e\n", worst_pb);
    }

    // 4. Accept decisions: 10^6 draws of the 24-bit uniform against p from the fp32 route and from the oracle.
    {
        long differ = 0, draws = 0;
        double allowed = 0;
        set_exp(3);
        for (const Row& row : rows) {
            if (row.logits.size() != 151936) {
                continue;
            }
            const float T = 0.6f;
            const Untruncated got = untruncated_fp32(row.logits, T, 0.0f);
            const float max = got.max;
            const long double ref = oracle_sum(row.logits, max, T, -INFINITY);
            // the most likely token keeps p away from 0 for the flatter rows too
            const int cand =
                static_cast<int>(std::max_element(row.logits.begin(), row.logits.end()) - row.logits.begin());
            const float p = sf::probability(sf::mass_term(row.logits[cand], max, sf::exp_scale(T)), got.total);
            const double pref = static_cast<double>(oracle_term(row.logits[cand], max, T) / ref);
            for (int n = 0; n < 1000000 / 12; ++n) {
                const float u = uniform24(0xC0FFEEull + static_cast<std::uint64_t>(cand), n);
                differ += (u < p) != (static_cast<double>(u) < pref);
                ++draws;
            }
            allowed += std::fabs(static_cast<double>(p) - pref) * (1000000 / 12);
        }
        // Expected disagreements = draws x |p - p_ref|; allow 5 sigma of Poisson noise plus one.
        const double limit = allowed + 5.0 * std::sqrt(allowed) + 1.0;
        report(
            differ <= limit,
            "accept_decisions_differ_at_most_by_the_probability_error",
            fmt("draws=%.0f differ=%.0f limit=%.2f", static_cast<double>(draws), static_cast<double>(differ), limit));
        std::printf("MEASURED accept_draws %ld\n", draws);
        std::printf("MEASURED accept_decisions_differing %ld\n", differ);
    }

    // 5. Negative control: the same route with a plain fp32 exp((x - m) / T), whose device expf is modelled with the
    //    same +-2 ulp, on a two-level row built so that the fp32 quotient (x - m) / T rounds by nearly half an ulp
    //    and the deep level carries most of the mass. Its total error exceeds the per-term bound the fork guarantees
    //    (kTermRelBound), the fork's stays inside: the error-free argument is what the bound rests on.
    {
        const int V = 151936;
        // a temperature and a bf16 depth d with q = d / T in [8, 10] (the deep level then holds over 87% of the mass)
        // whose fp32 quotient rounds worst
        float T = 0, depth = 0, worst_round = 0;
        for (float t : {0.55f, 0.6f, 0.65f, 0.7f, 0.75f, 0.8f, 0.85f, 0.9f, 0.95f}) {
            for (float d = 8.0f * t; d <= 10.0f * t; d = std::nextafter(d, INFINITY)) {
                if (bf16_round(d) != d) {
                    continue;
                }
                const long double exact = static_cast<long double>(d) / t;
                const float r = static_cast<float>(std::fabs(static_cast<long double>(d / t) - exact));
                if (r > worst_round) {
                    worst_round = r;
                    depth = d;
                    T = t;
                }
            }
        }
        std::vector<float> two(V, -depth);
        two[0] = 0.0f;
        const long double ref = oracle_sum(two, 0.0f, T, -INFINITY);
        double plain_worst = 0, fork_worst = 0;
        for (int mode : kExpModes) {
            set_exp(mode);
            std::vector<double> part(kBlock);
            for (int t = 0; t < kBlock; ++t) {
                sf::CompensatedSum s;
                for (int v = t; v < V; v += kBlock) {
                    const float e = std::exp((two[v] - 0.0f) / T);
                    s.add(g_exp_random ? step_ulps(e, static_cast<int>(v % 5) - 2) : step_ulps(e, g_exp_ulps));
                }
                part[t] = s.value();
            }
            plain_worst = std::max(plain_worst, static_cast<double>(std::fabs((tree_sum(part) - ref) / ref)));
            fork_worst = std::max(fork_worst,
                                  static_cast<double>(std::fabs((untruncated_fp32(two, T, 0.0f).total - ref) / ref)));
        }
        report(plain_worst > sf::kTermRelBound && fork_worst <= sf::kTermRelBound,
               "negative_control_plain_fp32_exp_exceeds_the_term_bound",
               fmt("plain=%.3e fork=%.3e bound=%.3e", plain_worst, fork_worst, sf::kTermRelBound));
        std::printf("MEASURED negative_control_depth %.6g temperature %.6g quotient_rounding %.3e\n",
                    depth,
                    T,
                    worst_round);
        std::printf("MEASURED negative_control_plain_fp32_exp_rel_error %.3e\n", plain_worst);
        std::printf("MEASURED negative_control_fork_rel_error %.3e\n", fork_worst);
    }

    std::printf("DONE %d/%d\n", g_pass, g_total);
    return g_pass == g_total ? 0 : 1;
}
