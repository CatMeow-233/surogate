// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host check of the bounded top-128 sampler's device code (ledger T127), built and run by
// fork/patches/tests/native/test_sampler_bounded.py.
//
// The device bodies of surogate_fork/sampler_bounded.cuh (maxima_unit, threshold_row, collect_unit, finish_row) run as
// they stand in the header, on 256 host threads (sampler_block_probe.h), against upstream's own route: every token's
// key as sampling_sort_tiles_kernel forms it, the whole row sorted, then upstream's sampling_sorted (or T42's
// sampling_sorted_fp32) over the full sorted row, as sampling_wide_kernel calls it. The test cuts those upstream and
// T42 definitions out of the sources into sampler_bounded_device_extract.inc (after the stand-ins, before the fork
// header). A certified row must draw exactly upstream's token for every seed; a row the check expects the bounded
// route to serve must be certified; a row it expects on the sort must not be.
//
// Rows: Gemma's, Llama's and Qwen's vocabularies (262,144, 128,256 and 151,936 tokens) and the edges of the supported
// range (32,768 and 524,288), with Gaussian, Zipf-like, peaked, clustered, flat, grammar-masked and non-finite logits,
// logit bias and the three penalties; the defaults of Gemma (T 1, top_k 64, top_p 0.95) and Llama (T 0.6, top_p 0.9),
// min_p, top_k from 21 to 1000, and nucleus targets placed at chosen distances from a cumulative-mass step to drive the
// certificate's margin. Two crafted rows must stay on the sort: top_k in (128, count) with top_p < 1, and a token
// exactly at the lower of the min_p floor's two roundings (run_guard_rows).
//
// usage: sampler_bounded_device_check [quick]. Output: "PASS <name> <detail>" / "FAIL <name> <detail>", "MEASURED"
// lines, "DONE <passed>/<total>"; exit code 0 only when every check passed.

#include "sampler_block_probe.h"

#include "surogate_fork/sampler_fp32.h"

#include "sampler_bounded_device_extract.inc"

// The device exp2f is within 2 ulp (CUDA's documented bound). The FP32 tail of the bounded route against upstream's
// FP64 terms is the case where its error matters, so it is modelled at its worst, +2 ulp on every call. Against T42's
// route both sides call this same function.
float surogate_fork::sampler::exp2_device(float x) {
    float v = std::exp2(x);
    if (v > 0.0f && std::isfinite(v)) {
        v = std::nextafter(std::nextafter(v, INFINITY), INFINITY);
    }
    return v;
}

namespace surogate_fork::bounded {
inline unsigned long long g_warp_keys[256];
// __shfl_xor_sync reduction of the device build: every lane gets its warp's maximum.
inline unsigned long long warp_max_key(unsigned long long key) {
    g_warp_keys[threadIdx.x] = key;
    __syncthreads();
    const unsigned first = threadIdx.x & ~31u;
    unsigned long long best = 0;
    for (unsigned i = first; i < first + 32; ++i) {
        best = std::max(best, g_warp_keys[i]);
    }
    __syncthreads();
    return best;
}
// One slot per taking lane; the device build hands out a warp's slots with one atomic, here one each (the order of the
// list differs, which the finish pass's sort removes).
inline int warp_append(bool take, int* counter) {
    return take ? atomicAdd(counter, 1) : -1;
}
}  // namespace surogate_fork::bounded

#define SUROGATE_FORK_BOUNDED_HOST_PROBE 1
#include "surogate_fork/sampler_bounded.cuh"

namespace sb = surogate_fork::bounded;
namespace so = sinfer::ops;
using so::SamplingConfig;

static constexpr int kPurpose = 3;

// ---------------------------------------------------------------------------------------------- rows
struct Row {
    std::string name;
    int domain = 0;
    std::vector<float> logits;  // BF16-rounded
    std::vector<int> counts;    // token_counts, when penalties are on
    std::vector<float> bias;
    std::vector<std::int32_t> mask;
};

static std::mt19937_64 g_rng(20261223);

static Row make_row(const std::string& kind, int domain) {
    Row row;
    row.name = kind + "@" + std::to_string(domain);
    row.domain = domain;
    row.logits.resize(static_cast<std::size_t>(domain));
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    auto& x = row.logits;
    if (kind == "gauss1" || kind == "gauss2" || kind == "gauss4") {
        const float sigma = kind == "gauss1" ? 1.0f : kind == "gauss2" ? 2.0f : 4.0f;
        for (auto& v : x) v = sigma * gauss(g_rng);
    } else if (kind == "zipf") {
        std::vector<int> perm(static_cast<std::size_t>(domain));
        for (int i = 0; i < domain; ++i) perm[static_cast<std::size_t>(i)] = i;
        std::shuffle(perm.begin(), perm.end(), g_rng);
        for (int r = 0; r < domain; ++r) x[static_cast<std::size_t>(perm[static_cast<std::size_t>(r)])] = 12.0f - 1.1f * std::log(1.0f + r);
    } else if (kind == "peaked") {
        for (auto& v : x) v = gauss(g_rng);
        x[static_cast<std::size_t>(domain / 3)] = 18.0f;
        x[static_cast<std::size_t>(domain / 5)] = 15.5f;
    } else if (kind == "clustered") {
        for (auto& v : x) v = gauss(g_rng);
        const int begin = domain / 2;
        for (int i = 0; i < 600; ++i) x[static_cast<std::size_t>(begin + i)] = 6.0f + 0.5f * gauss(g_rng);
    } else if (kind == "spikes") {
        // exactly 128 groups hold one large token each: the 128th largest token is the 128th group maximum, so the
        // threshold has no slack. A group is a tile's warp: tokens tile * 2048 + i * 256 + warp * 32 + lane.
        for (auto& v : x) v = 0.25f * gauss(g_rng);
        const int groups = domain / 2048 * 8;  // full tiles only
        for (int i = 0; i < 128; ++i) {
            const int group = static_cast<int>((static_cast<long long>(i) * groups) / 128);
            const int token = (group / 8) * 2048 + (i % 8) * 256 + (group % 8) * 32 + (i * 7) % 32;
            x[static_cast<std::size_t>(token)] = 4.0f + 0.03125f * static_cast<float>(i);
        }
    } else if (kind == "flat") {
        for (auto& v : x) v = 1.0f;
    } else if (kind == "ties") {
        for (auto& v : x) v = static_cast<float>(static_cast<int>(4.0f * gauss(g_rng))) * 0.5f;
    } else if (kind == "nonfinite") {
        for (auto& v : x) v = 2.0f * gauss(g_rng);
        for (int i = 0; i < domain; i += 97) x[static_cast<std::size_t>(i)] = -INFINITY;
        for (int i = 13; i < domain; i += 991) x[static_cast<std::size_t>(i)] = NAN;
        x[7] = INFINITY;
    } else if (kind == "masked") {
        for (auto& v : x) v = 2.0f * gauss(g_rng);
        row.mask.assign(static_cast<std::size_t>((domain + 31) / 32), 0);
        for (int i = 0; i < 100; ++i) {
            const int v = static_cast<int>(unit(g_rng) * static_cast<float>(domain - 1));
            row.mask[static_cast<std::size_t>(v / 32)] |= static_cast<std::int32_t>(1u << (v % 32));
        }
    } else if (kind == "biased") {
        for (auto& v : x) v = 2.0f * gauss(g_rng);
        row.bias.assign(static_cast<std::size_t>(domain), 0.0f);
        row.counts.assign(static_cast<std::size_t>(domain), 0);
        for (int i = 0; i < 4000; ++i) {
            const int v = static_cast<int>(unit(g_rng) * static_cast<float>(domain - 1));
            row.bias[static_cast<std::size_t>(v)] += 0.37f * gauss(g_rng);
            row.counts[static_cast<std::size_t>(v)] += 1 + (i % 3);
        }
    } else {
        std::fprintf(stderr, "unknown row kind %s\n", kind.c_str());
        std::abort();
    }
    for (auto& v : x) v = probe_bf16(v);
    return row;
}

static SamplingConfig config_for(const Row& row, float temperature, int top_k, float top_p, float min_p,
                                 unsigned long long seed, bool penalties) {
    SamplingConfig c{};
    c.temperature = temperature;
    c.top_k = top_k;
    c.top_p = top_p;
    c.min_p = min_p;
    c.seed = seed;
    if (!row.mask.empty()) c.token_bitmask = row.mask.data();
    if (!row.bias.empty()) c.logit_bias = row.bias.data();
    if (penalties && !row.counts.empty()) {
        c.token_counts = const_cast<int*>(row.counts.data());
        c.presence_penalty = 0.4f;
        c.frequency_penalty = 0.15f;
        c.repetition_penalty = 1.1f;
    }
    return c;
}

// ---------------------------------------------------------------------------------------------- upstream's route
static std::vector<unsigned long long> sorted_keys(const Row& row, const SamplingConfig& cfg) {
    std::vector<unsigned long long> keys(static_cast<std::size_t>(row.domain));
    for (int v = 0; v < row.domain; ++v) {
        const float x = so::sampling_adjusted_logit(row.logits[static_cast<std::size_t>(v)], v, cfg);
        keys[static_cast<std::size_t>(v)] = isfinite(x) ? so::sampling_sort_key(x, v) : 0ULL;
    }
    std::sort(keys.begin(), keys.end(), std::greater<>());
    return keys;
}

struct Draw {
    int token;
    int support;  // the support sampling_sorted drew from
};

static Draw upstream_draw(const std::vector<unsigned long long>& keys, const SamplingConfig& cfg, int position,
                          bool fp32) {
    int token = -2, support = -2;
    const so::SampleKey key = so::sample_key(cfg, position, kPurpose);
    if (fp32) {
        auto scratch = std::make_unique<surogate_fork::sampler::SortedFp32Scratch>();
        run_block([&] {
            const auto r = surogate_fork::sampler::sampling_sorted_fp32(keys.data(), static_cast<int>(keys.size()), cfg,
                                                                        key.position, key.purpose, *scratch);
            if (threadIdx.x == 0) {
                token = r.token;
                support = scratch->base.support;
            }
        });
    } else {
        auto scratch = std::make_unique<so::SortedSamplingScratch>();
        run_block([&] {
            const auto r = so::sampling_sorted(keys.data(), static_cast<int>(keys.size()), cfg, key.position,
                                               key.purpose, *scratch);
            if (threadIdx.x == 0) {
                token = r.token;
                support = scratch->support;
            }
        });
    }
    return {token, support};
}

// ---------------------------------------------------------------------------------------------- the fork's route
struct Bounded {
    std::vector<sb::RowState> rows{1};
    std::vector<unsigned long long> maxima, survivors;
    std::vector<sb::TilePartial> tiles;
    std::vector<SamplingConfig> configs{1};
    sb::Views views{};
};

// Passes 1-3 for one row (they do not depend on the seed).
static std::unique_ptr<Bounded> bounded_passes(const Row& row, const SamplingConfig& cfg) {
    auto b = std::make_unique<Bounded>();
    const int groups = sb::groups_of(row.domain), tiles = sb::tiles_of(row.domain);
    b->maxima.assign(static_cast<std::size_t>(groups), 0xdeadULL);
    b->survivors.assign(sb::kSurvivorCap, 0xbeefULL);
    b->tiles.assign(static_cast<std::size_t>(tiles), sb::TilePartial{-7, -7, -7.0});
    b->rows[0].survivors = 77;  // the threshold pass resets it
    b->views = sb::Views{b->rows.data(), b->maxima.data(), b->survivors.data(), b->tiles.data(), b->configs.data(),
                         groups, tiles};
    const sb::Views v = b->views;
    for (int t = 0; t < tiles; ++t) {
        run_block([&] { sb::maxima_unit(row.logits.data(), row.domain, row.domain, cfg, 0, t, v); });
    }
    std::vector<unsigned long long> buffer(sb::kMaxGroups);
    run_block([&] { sb::threshold_row(cfg, 0, v, buffer.data()); });
    auto scratch = std::make_unique<sb::CollectScratch>();
    for (int t = 0; t < tiles; ++t) {
        run_block([&] { sb::collect_unit(row.logits.data(), row.domain, row.domain, cfg, 0, t, v, *scratch); });
    }
    return b;
}

// Field by field: a struct copy need not carry its padding bytes.
static bool same_config(const SamplingConfig& a, const SamplingConfig& b) {
    bool same = a.temperature == b.temperature && a.top_k == b.top_k && a.top_logprobs == b.top_logprobs &&
                a.top_p == b.top_p && a.min_p == b.min_p && a.presence_penalty == b.presence_penalty &&
                a.frequency_penalty == b.frequency_penalty && a.repetition_penalty == b.repetition_penalty &&
                a.seed == b.seed && a.token_bitmask_stride == b.token_bitmask_stride &&
                a.token_bitmask == b.token_bitmask && a.logit_bias == b.logit_bias && a.token_counts == b.token_counts &&
                a.suppressed_count == b.suppressed_count && a.continue_decode_key == b.continue_decode_key;
    for (int i = 0; i < SamplingConfig::kMaxSuppressed; ++i) same = same && a.suppressed[i] == b.suppressed[i];
    return same;
}

struct Outcome {
    bool certified;
    int token;
    bool masked_ok;
    int support;
};

static Outcome bounded_finish(Bounded& b, const SamplingConfig& cfg, int position, bool fp32) {
    const std::int32_t positions[1] = {position};
    const SamplingConfig configs[1] = {cfg};
    int support = -1;
    if (fp32) {
        auto s = std::make_unique<sb::FinishScratch<true>>();
        s->sorted.base.support = -1;
        run_block([&] { sb::finish_row<true>(configs, positions, kPurpose, 0, 0, b.views, *s); });
        support = s->sorted.base.support;
    } else {
        auto s = std::make_unique<sb::FinishScratch<false>>();
        s->sorted.support = -1;
        run_block([&] { sb::finish_row<false>(configs, positions, kPurpose, 0, 0, b.views, *s); });
        support = s->sorted.support;
    }
    const bool certified = b.rows[0].certified == 1;
    const SamplingConfig& copy = b.configs[0];
    SamplingConfig expect = cfg;
    if (certified) expect.temperature = 0.0f;
    const bool masked_ok = same_config(copy, expect) &&
                           (certified ? !so::sampling_filtered_wide(copy) : so::sampling_filtered_wide(copy));
    return {certified, b.rows[0].token, masked_ok, support};
}

// ---------------------------------------------------------------------------------------------- checks
struct Tally {
    long draws = 0, certified = 0, mismatched = 0, unexpected = 0, masked_bad = 0;
    std::string first;
};

static std::vector<std::pair<std::string, std::pair<long, long>>> g_labels;  // label -> (draws, certified)

static void count_label(const char* label, bool certified) {
    for (auto& [name, tally] : g_labels) {
        if (name == label) {
            ++tally.first;
            tally.second += certified ? 1 : 0;
            return;
        }
    }
    g_labels.push_back({label, {1, certified ? 1 : 0}});
}

enum class Expect { serve, sort, either };

static void run_config(Tally& tally, const Row& row, const SamplingConfig& base, Expect expect, int seeds, bool fp32,
                       const char* label) {
    const auto keys = sorted_keys(row, base);
    auto passes = bounded_passes(row, base);
    // survivors contain the 128 largest keys
    for (int seed = 0; seed < seeds; ++seed) {
        SamplingConfig cfg = base;
        cfg.seed = base.seed + 7919ULL * static_cast<unsigned long long>(seed);
        const int position = 100 + seed * 13;
        const Outcome got = bounded_finish(*passes, cfg, position, fp32);
        ++tally.draws;
        count_label(label, got.certified);
        if (!got.masked_ok) {
            ++tally.masked_bad;
        }
        if (got.certified) {
            ++tally.certified;
            const Draw want = upstream_draw(keys, cfg, position, fp32);
            if (want.token != got.token || want.support != got.support) {
                ++tally.mismatched;
                if (tally.first.empty()) {
                    tally.first = std::string(label) + " " + row.name + " seed " + std::to_string(seed) + ": got " +
                                  std::to_string(got.token) + "/" + std::to_string(got.support) + " want " +
                                  std::to_string(want.token) + "/" + std::to_string(want.support);
                }
            }
        }
        const bool wrong_route = (expect == Expect::serve && !got.certified) || (expect == Expect::sort && got.certified);
        if (wrong_route) {
            ++tally.unexpected;
            if (tally.first.empty()) {
                tally.first = std::string(label) + " " + row.name + ": certified " + std::to_string(got.certified) +
                              " against the expected route";
            }
        }
    }
}

static std::string describe(const Tally& t) {
    return "draws " + std::to_string(t.draws) + " certified " + std::to_string(t.certified) + " mismatched " +
           std::to_string(t.mismatched) + " unexpected " + std::to_string(t.unexpected) + " masked_bad " +
           std::to_string(t.masked_bad) + (t.first.empty() ? "" : " first: " + t.first);
}

static bool clean(const Tally& t) {
    return t.mismatched == 0 && t.unexpected == 0 && t.masked_bad == 0 && t.draws > 0;
}

static void check_sort_desc() {
    bool ok = true;
    std::string detail;
    for (int n : {2, 4, 128, 256, 512, 1024, 2048}) {
        std::vector<unsigned long long> keys(static_cast<std::size_t>(n));
        for (auto& k : keys) k = g_rng() >> (g_rng() % 40);
        keys[0] = keys[static_cast<std::size_t>(n - 1)];  // a duplicate
        auto want = keys;
        std::sort(want.begin(), want.end(), std::greater<>());
        run_block([&] { sb::sort_desc(keys.data(), n); });
        if (keys != want) {
            ok = false;
            detail += " n=" + std::to_string(n);
        }
    }
    report("sort_desc_matches_std_sort", ok, ok ? "n in {2..2048}" : "differs at" + detail);
}

static void check_survivors_hold_the_top(const std::vector<std::string>& kinds, const std::vector<int>& domains) {
    bool ok = true;
    std::string detail;
    long rows = 0;
    for (int domain : domains) {
        for (const auto& kind : kinds) {
            const Row row = make_row(kind, domain);
            const SamplingConfig cfg = config_for(row, 1.0f, 64, 0.95f, 0.0f, 1, true);
            const auto keys = sorted_keys(row, cfg);
            auto b = bounded_passes(row, cfg);
            const int n = std::min(b->rows[0].survivors, sb::kSurvivorCap);
            std::vector<unsigned long long> got(b->survivors.begin(), b->survivors.begin() + n);
            std::sort(got.begin(), got.end(), std::greater<>());
            got.resize(sb::kTop, 0ULL);
            std::vector<unsigned long long> want(keys.begin(), keys.begin() + sb::kTop);
            ++rows;
            if (b->rows[0].survivors <= sb::kSurvivorCap && got != want) {
                ok = false;
                detail += " " + row.name;
            }
            if (b->rows[0].max_key != keys[0]) {
                ok = false;
                detail += " max:" + row.name;
            }
        }
    }
    report("survivors_hold_the_top_128", ok, "rows " + std::to_string(rows) + (ok ? "" : " failed:" + detail));
}

// Nucleus targets on both sides of a cumulative-mass step inside the first 128: top_p runs over the 81 floats around
// C(b) / total (a float top_p moves the target in steps of about 6e-8 of the total, so some land within the routes'
// rounding of the step). The row's passes and its full sort are shared by all of them.
static void run_margin(Tally& tally, const Row& row, bool fp32) {
    SamplingConfig cfg = config_for(row, 1.0f, 0, 0.9f, 0.0f, 99, false);
    const auto keys = sorted_keys(row, cfg);
    auto passes = bounded_passes(row, cfg);
    const float maximum = so::sampling_key_float(keys[0]);
    long double total = 0.0L;
    std::vector<long double> cumulative;
    for (unsigned long long key : keys) {
        if (!key) break;
        total += std::exp((static_cast<long double>(so::sampling_key_float(key)) - maximum) / cfg.temperature);
        if (cumulative.size() < sb::kTop) cumulative.push_back(total);
    }
    for (int b : {3, 17, 60, 120}) {
        float p = static_cast<float>(cumulative[static_cast<std::size_t>(b)] / total);
        for (int k = 0; k < 40; ++k) p = std::nextafter(p, 0.0f);
        for (int k = 0; k < 81; ++k, p = std::nextafter(p, 2.0f)) {
            cfg.top_p = p;
            const int position = 300 + k;
            const Outcome got = bounded_finish(*passes, cfg, position, fp32);
            ++tally.draws;
            count_label("margin", got.certified);
            if (!got.masked_ok) ++tally.masked_bad;
            if (got.certified) {
                ++tally.certified;
                const Draw want = upstream_draw(keys, cfg, position, fp32);
                if (want.token != got.token || want.support != got.support) {
                    ++tally.mismatched;
                    if (tally.first.empty()) {
                        tally.first = "margin " + row.name + " b " + std::to_string(b) + " k " + std::to_string(k) +
                                      ": got " + std::to_string(got.token) + "/" + std::to_string(got.support) +
                                      " want " + std::to_string(want.token) + "/" + std::to_string(want.support);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------- guard rows
// Token in group g (a tile's warp, see "spikes"): distinct groups keep every placed token its group's maximum.
static int token_of_group(int g) {
    return (g / sb::kGroupsPerTile) * sb::kTileItems + (g % sb::kGroupsPerTile) * 32;
}

// top_k in (128, count) with top_p < 1: upstream's nucleus total covers only the top_k largest terms, the bounded
// route's total every term above the floor, so the route must leave the row on the sort. Here upstream's support is
// 110 tokens (total over the top 200) and a nucleus over every token would give 120.
static Row make_top_k_steps_row(int domain) {
    Row row;
    row.name = "top_k_steps@" + std::to_string(domain);
    row.domain = domain;
    row.logits.assign(static_cast<std::size_t>(domain), -5.0f);
    for (int g = 0; g < 200; ++g) {
        row.logits[static_cast<std::size_t>(token_of_group(g))] = g < 100 ? 5.0f : g < 128 ? 4.5f : 0.0f;
    }
    return row;
}

// A temperature and min_p whose floor M + T log(min_p) rounds lower without contraction (upstream's expression as the
// host compiles it, -ffp-contract=off) than with it (the device may contract it).
static bool split_floor_below_fused(float maximum, float& temperature, float& min_p, float& split) {
    for (float t : {0.7f, 0.9f, 0.6f, 1.1f, 1.3f, 0.8f, 1.0f}) {
        for (float p : {0.03f, 0.05f, 0.01f, 0.02f, 0.07f, 0.1f, 0.15f, 0.2f}) {
            const float lg = std::log(p);
            const float fused = __fmaf_rn(t, lg, maximum);
            const float lower = __fadd_rn(maximum, __fmul_rn(t, lg));
            if (lower < fused) {
                temperature = t;
                min_p = p;
                split = lower;
                return true;
            }
        }
    }
    return false;
}

// 128 tokens at the maximum, one token (through logit_bias) exactly at the lower rounding of the min_p floor, the rest
// far below it. Upstream's support (split floor) is 129 tokens; a floor counted at the upper rounding sees 128. The
// route must fall back (the count depends on the floor's rounding).
static Row make_floor_band_row(int domain, float maximum, float split) {
    Row row;
    row.name = "floor_band@" + std::to_string(domain);
    row.domain = domain;
    row.logits.assign(static_cast<std::size_t>(domain), -30.0f);
    row.bias.assign(static_cast<std::size_t>(domain), 0.0f);
    for (int g = 0; g < 128; ++g) {
        row.logits[static_cast<std::size_t>(token_of_group(g))] = maximum;
    }
    const int band = token_of_group(300);
    row.logits[static_cast<std::size_t>(band)] = 0.0f;
    row.bias[static_cast<std::size_t>(band)] = split;  // 0 + split: the adjusted logit is split exactly
    return row;
}

static void run_guard_rows(Tally& tally, bool fp32) {
    const int domain = 151936;
    const Row steps = make_top_k_steps_row(domain);
    run_config(tally, steps, config_for(steps, 1.0f, 200, 0.9f, 0.0f, 61, false), Expect::sort, 2, fp32,
               "top_k_below_count");
    const float maximum = 10.0f;
    float temperature = 0.0f, min_p = 0.0f, split = 0.0f;
    if (!split_floor_below_fused(maximum, temperature, min_p, split)) {
        ++tally.unexpected;
        if (tally.first.empty()) tally.first = "no temperature/min_p pair splits the floor's roundings";
        return;
    }
    const Row band = make_floor_band_row(domain, maximum, split);
    // top_p close to 1: upstream's nucleus over 129 tokens reaches the band token, a prefix of 128 does not
    run_config(tally, band, config_for(band, temperature, 0, 0.9999f, min_p, 62, false), Expect::sort, 2, fp32,
               "floor_band");
    // top_p 0.5: the boundary lies in the head, so a count of 129 with no ambiguous token would certify a nucleus
    // over a total whose last term depends on the floor's rounding
    run_config(tally, band, config_for(band, temperature, 0, 0.5f, min_p, 63, false), Expect::sort, 2, fp32,
               "floor_band_nucleus");
}

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::strcmp(argv[1], "quick") == 0;
    check_sort_desc();
    const std::vector<int> domains = quick ? std::vector<int>{151936} : std::vector<int>{262144, 128256, 151936};
    const std::vector<std::string> kinds = {"gauss1", "gauss2", "gauss4", "zipf",   "peaked", "clustered",
                                            "spikes", "ties",   "nonfinite", "masked", "biased"};
    check_survivors_hold_the_top(kinds, domains);
    const int seeds = quick ? 4 : 12;

    for (const bool fp32 : {false, true}) {
        Tally prefix, nucleus, fallback;
        for (int domain : domains) {
            for (const auto& kind : kinds) {
                const Row row = make_row(kind, domain);
                // the prefix route: top_k at most 128 (Gemma's default and others), or few tokens past the floor
                run_config(prefix, row, config_for(row, 1.0f, 64, 0.95f, 0.0f, 11, true), Expect::serve, seeds, fp32,
                           "gemma");
                run_config(prefix, row, config_for(row, 0.7f, 21, 1.0f, 0.0f, 12, true), Expect::serve, seeds, fp32,
                           "top_k21");
                run_config(prefix, row, config_for(row, 1.3f, 128, 0.8f, 0.0f, 13, false), Expect::serve, seeds, fp32,
                           "top_k128");
                // the nucleus route: Llama's default and others; served when the nucleus fits in 128
                run_config(nucleus, row, config_for(row, 0.6f, 0, 0.9f, 0.0f, 21, true), Expect::either, seeds, fp32,
                           "llama");
                run_config(nucleus, row, config_for(row, 1.0f, 0, 0.5f, 0.0f, 22, false), Expect::either, seeds, fp32,
                           "top_p0.5");
                run_config(nucleus, row, config_for(row, 0.8f, 0, 0.95f, 0.05f, 23, true), Expect::either, seeds, fp32,
                           "min_p");
                run_config(nucleus, row, config_for(row, 1.0f, 1000, 0.9f, 0.0f, 24, false), Expect::either, seeds,
                           fp32, "top_k1000_top_p");
                // the sort: top_k past 128 without a nucleus
                run_config(fallback, row, config_for(row, 1.0f, 300, 1.0f, 0.0f, 31, false),
                           kind == "masked" ? Expect::either : Expect::sort, 2, fp32, "top_k300");
                run_config(fallback, row, config_for(row, 0.9f, 200, 1.0f, 0.0f, 32, false),
                           kind == "masked" ? Expect::either : Expect::sort, 2, fp32, "top_k200");
            }
            const Row flat = make_row("flat", domain);
            run_config(fallback, flat, config_for(flat, 1.0f, 64, 0.95f, 0.0f, 41, false), Expect::sort, 2, fp32,
                       "flat_overflow");
        }
        const std::string suffix = fp32 ? "_fp32_route" : "_fp64_route";
        report(("prefix_route_draws_upstreams_token" + suffix).c_str(), clean(prefix), describe(prefix));
        report(("nucleus_route_draws_upstreams_token" + suffix).c_str(), clean(nucleus), describe(nucleus));
        run_guard_rows(fallback, fp32);
        report(("fallback_rows_stay_on_the_sort" + suffix).c_str(), clean(fallback), describe(fallback));
        measured(("nucleus_certified_share" + suffix).c_str(),
                 std::to_string(nucleus.draws ? static_cast<double>(nucleus.certified) / nucleus.draws : 0.0));

        Tally margin;
        for (const char* kind : {"zipf", "peaked"}) {
            run_margin(margin, make_row(kind, 151936), fp32);
        }
        report(("nucleus_target_near_a_step_draws_upstreams_token_or_falls_back" + suffix).c_str(), clean(margin),
               describe(margin));
    }

    // the supported range's edges
    {
        Tally edges;
        for (int domain : {sb::kMinDomain, sb::kMaxDomain}) {
            const Row row = make_row("gauss2", domain);
            run_config(edges, row, config_for(row, 1.0f, 64, 0.95f, 0.0f, 51, false), Expect::serve, 3, false, "edge");
            run_config(edges, row, config_for(row, 0.6f, 0, 0.9f, 0.0f, 52, false), Expect::either, 3, false, "edge");
        }
        report("edges_of_the_supported_domain", clean(edges), describe(edges));
    }
    for (const auto& [name, tally] : g_labels) {
        measured(("certified_share_" + name).c_str(),
                 std::to_string(tally.second) + "/" + std::to_string(tally.first));
    }
    return finish_report();
}
