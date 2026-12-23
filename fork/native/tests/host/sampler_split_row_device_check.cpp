// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host check of the split-row full-vocabulary sampler's device code (ledger T128), built and run by
// fork/patches/tests/native/test_sampler_split_row.py.
//
// The fork's device bodies (surogate_fork/sampler_split_row.cuh: max_unit, draw_unit) run as they stand in the header,
// unit by unit, on 256 host threads (sampler_block_probe.h). The reference is upstream's sampling_full_vocab_kernel
// itself: the test cuts its definition out of csrc/src/serve/ops/kernel/sampling.cuh (with the helpers it calls) into
// sampler_split_row_device_extract.inc, where __global__ is empty and __shared__ arrays are function statics, which
// the 256 threads of the block share as a CTA's threads share shared memory. Both write `out` and token_counts; both
// must hold the same values after every row, for every chunk size the launcher can pick, with the 16-byte load path
// and without it.
//
// usage: sampler_split_row_device_check [quick]. Output as the other host checks: PASS/FAIL lines, DONE n/m.

#include "sampler_block_probe.h"

#include "surogate_fork/sampler_fp32.h"  // T42's definitions in the shared extract need it

float surogate_fork::sampler::exp2_device(float x) {
    return std::exp2(x);  // not called by either draw
}

#define __shared__ static
#include "sampler_split_row_device_extract.inc"
#undef __shared__

namespace surogate_fork::split_row {
// Eight logits; the device build widens one 16-byte load. Here a "row" of BF16 is floats, so the same eight values.
inline void load8(const __nv_bfloat16* p, float (&out)[8]) {
    for (int i = 0; i < 8; ++i) out[i] = p[i];
}
}  // namespace surogate_fork::split_row

#define SUROGATE_FORK_SPLIT_ROW_HOST_PROBE 1
#include "surogate_fork/sampler_split_row.cuh"

namespace sr = surogate_fork::split_row;
namespace so = sinfer::ops;
using so::SamplingConfig;

static constexpr int kPurpose = 2;
static std::mt19937_64 g_rng(1223);

struct Row {
    std::string name;
    int domain = 0;
    int physical = 0;  // logits stride; the tail past `domain` is padding
    std::vector<float> logits;
    std::vector<int> counts;
    std::vector<float> bias;
    std::vector<std::int32_t> mask;
};

static Row make_row(const std::string& kind, int domain, int physical) {
    Row row;
    row.name = kind + "@" + std::to_string(domain);
    row.domain = domain;
    row.physical = physical;
    row.logits.assign(static_cast<std::size_t>(physical) + 8, 99.0f);  // padding must never be read
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    for (int v = 0; v < domain; ++v) {
        float x = 2.0f * gauss(g_rng);
        if (kind == "ties") x = static_cast<float>(static_cast<int>(x)) * 0.25f;
        if (kind == "flat") x = 0.5f;
        row.logits[static_cast<std::size_t>(v)] = probe_bf16(x);
    }
    if (kind == "nonfinite") {
        for (int v = 0; v < domain; v += 37) row.logits[static_cast<std::size_t>(v)] = -INFINITY;
        for (int v = 5; v < domain; v += 1013) row.logits[static_cast<std::size_t>(v)] = NAN;
    }
    if (kind == "allneginf") {
        for (int v = 0; v < domain; ++v) row.logits[static_cast<std::size_t>(v)] = -INFINITY;
    }
    if (kind == "masked") {
        row.mask.assign(static_cast<std::size_t>((domain + 31) / 32), 0);
        for (int i = 0; i < 300; ++i) {
            const int v = static_cast<int>(unit(g_rng) * static_cast<float>(domain - 1));
            row.mask[static_cast<std::size_t>(v / 32)] |= static_cast<std::int32_t>(1u << (v % 32));
        }
    }
    if (kind == "biased") {
        row.bias.assign(static_cast<std::size_t>(domain), 0.0f);
        row.counts.assign(static_cast<std::size_t>(domain), 0);
        for (int i = 0; i < 3000; ++i) {
            const int v = static_cast<int>(unit(g_rng) * static_cast<float>(domain - 1));
            row.bias[static_cast<std::size_t>(v)] += 0.5f * gauss(g_rng);
            row.counts[static_cast<std::size_t>(v)] += 1 + i % 4;
        }
    }
    return row;
}

static SamplingConfig config_for(Row& row, float temperature, float min_p, unsigned long long seed, int top_k,
                                 float top_p, bool penalties) {
    SamplingConfig c{};
    c.temperature = temperature;
    c.top_k = top_k;
    c.top_p = top_p;
    c.min_p = min_p;
    c.seed = seed;
    if (!row.mask.empty()) c.token_bitmask = row.mask.data();
    if (!row.bias.empty()) c.logit_bias = row.bias.data();
    if (penalties && !row.counts.empty()) {
        c.token_counts = row.counts.data();
        c.presence_penalty = 0.3f;
        c.frequency_penalty = 0.2f;
        c.repetition_penalty = 1.2f;
    }
    return c;
}

// upstream's kernel on one block; returns (out, the counts after it)
static std::pair<int, std::vector<int>> upstream(Row& row, const SamplingConfig& cfg, int position) {
    std::int32_t out = -5;
    const std::vector<int> saved = row.counts;
    const std::int32_t positions[1] = {position};
    run_block([&] {
        so::sampling_full_vocab_kernel(row.logits.data(), &out, &cfg, positions, kPurpose, row.domain, row.physical);
    });
    std::vector<int> after = row.counts;
    row.counts = saved;
    return {out, after};
}

static std::pair<int, std::vector<int>> split(Row& row, const SamplingConfig& cfg, int position, int chunk,
                                              bool vector_loads) {
    std::int32_t out = -5;
    const std::vector<int> saved = row.counts;
    const std::int32_t positions[1] = {position};
    const int chunks = sr::chunks_of(row.domain, chunk);
    std::vector<unsigned long long> keys(static_cast<std::size_t>(chunks), 0x5555ULL);
    std::vector<float> maxima(static_cast<std::size_t>(chunks), 1e30f);
    int ticket = 0;
    sr::Views v{keys.data(), maxima.data(), &ticket, chunk, chunks};
    auto scratch = std::make_unique<sr::Scratch>();
    // the vector path needs the chunk start 16-byte aligned on the device; here it is taken when the pointer is
    std::vector<float> shifted;
    const float* base = row.logits.data();
    if (!vector_loads) {
        shifted.assign(row.logits.size() + 1, 0.0f);
        std::copy(row.logits.begin(), row.logits.end(), shifted.begin() + 1);
        base = shifted.data() + 1;  // misaligned by 4 bytes
    }
    if (cfg.min_p > 0.0f) {
        for (int c = 0; c < chunks; ++c) {
            run_block([&] { sr::max_unit(base, row.physical, row.domain, cfg, 0, c, v, *scratch); });
        }
    }
    // the units of a row can finish in any order
    std::vector<int> order(static_cast<std::size_t>(chunks));
    for (int c = 0; c < chunks; ++c) order[static_cast<std::size_t>(c)] = c;
    std::shuffle(order.begin(), order.end(), g_rng);
    int last = 0;
    for (int c : order) {
        bool was_last = false;
        run_block([&] {
            const bool l = sr::draw_unit(base, &out, row.physical, row.domain, cfg, positions, kPurpose, 0, c, v,
                                         *scratch);
            if (threadIdx.x == 0) was_last = l;
        });
        last += was_last ? 1 : 0;
    }
    if (last != 1 || ticket != 0) out = -9;  // exactly one unit finishes the row and it resets the counter
    std::vector<int> after = row.counts;
    row.counts = saved;
    return {out, after};
}

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::strcmp(argv[1], "quick") == 0;
    // chunk rule
    {
        bool ok = true;
        for (int domain : {4096, 32000, 128256, 151936, 262144, 524288, 1 << 21}) {
            for (int batch : {1, 8, 64, 128}) {
                const int c = sr::chunk_items(domain, batch, 2 * 1020);
                ok &= c >= sr::kMinChunk && (c & (c - 1)) == 0 && sr::chunks_of(domain, c) <= sr::kMaxChunksPerRow;
                ok &= sr::chunks_of(domain, c) <= sr::chunks_of(domain, sr::kMinChunk);  // fits the layout
            }
        }
        report("chunk_rule_stays_in_the_layout", ok, "domains 4096..2^21, batch 1..128");
    }
    const std::vector<int> domains = quick ? std::vector<int>{151936} : std::vector<int>{4096, 128256, 262144};
    const std::vector<std::string> kinds = {"gauss", "ties", "flat", "nonfinite", "allneginf", "masked", "biased"};
    long rows = 0, mismatched = 0, counts_bad = 0;
    std::string first;
    for (int domain : domains) {
        for (const auto& kind : kinds) {
            Row row = make_row(kind, domain, domain + (domain % 3 == 0 ? 0 : 5));
            struct C { float t, min_p; bool pen; int top_k; float top_p; };
            for (const C c : {C{1.0f, 0.0f, true, 0, 1.0f}, C{0.7f, 0.0f, false, -1, 1.0f}, C{1.3f, 0.05f, true, 0, 1.0f},
                              C{1.0f, 0.3f, false, 0, 1.0f}, C{0.5f, 1.0f, false, 0, 1.0f}}) {
                for (int seed = 0; seed < 2; ++seed) {
                    const SamplingConfig cfg = config_for(row, c.t, c.min_p, 1000 + seed, c.top_k, c.top_p, c.pen);
                    const int position = 7 + 31 * seed;
                    const auto want = upstream(row, cfg, position);
                    for (int chunk : {sr::kMinChunk, 4096, sr::kMaxChunk}) {
                        for (bool vec : {true, false}) {
                            const auto got = split(row, cfg, position, chunk, vec);
                            ++rows;
                            if (got.first != want.first) {
                                ++mismatched;
                                if (first.empty()) {
                                    first = row.name + " t=" + std::to_string(c.t) + " min_p=" + std::to_string(c.min_p) +
                                            " chunk " + std::to_string(chunk) + (vec ? " vec" : " scalar") + ": got " +
                                            std::to_string(got.first) + " want " + std::to_string(want.first);
                                }
                            }
                            if (got.second != want.second) ++counts_bad;
                        }
                    }
                }
            }
        }
    }
    report("split_row_draws_upstreams_token", mismatched == 0 && rows > 0,
           "draws " + std::to_string(rows) + " mismatched " + std::to_string(mismatched) +
               (first.empty() ? "" : " first: " + first));
    report("split_row_counts_like_upstream", counts_bad == 0, "draws " + std::to_string(rows) + " bad " +
                                                                  std::to_string(counts_bad));
    // rows upstream's kernel leaves alone are left alone
    {
        Row row = make_row("gauss", 151936, 151936);
        bool ok = true;
        for (const auto& [t, k, p] : {std::tuple{0.0f, 0, 1.0f}, std::tuple{1.0f, 40, 1.0f}, std::tuple{1.0f, 0, 0.9f}}) {
            SamplingConfig cfg = config_for(row, t, 0.0f, 3, k, p, false);
            ok &= !sr::takes(cfg) && so::sampling_untruncated(cfg) == sr::takes(cfg);
        }
        SamplingConfig untruncated = config_for(row, 1.0f, 0.1f, 3, 0, 1.0f, false);
        ok &= sr::takes(untruncated) && sr::takes_max(untruncated);
        report("split_row_takes_exactly_the_untruncated_rows", ok, "greedy, top_k 40, top_p 0.9, untruncated");
    }
    return finish_report();
}
