// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host check of the prompt attention KV split (ledger T142), compiled from the real header
// (fork/native/include/surogate_fork/prompt_kv_split.h) by fork/patches/tests/native/test_prompt_kv_split.py.
//
//   * the decline and launch notes (counted, printed once each to stderr);
//   * the switch parser and the wave rule on the Qwen3-8B and Qwen3.5-9B shapes (fixtures printed as `rule ...`);
//   * piece_of: the pieces of every CTA cover the unsplit range exactly, in order, none empty, each starting with a
//     block all of whose keys every query of the chunk sees; a history that does not split leaves piece 0 (the first CTAs the
//     hardware dispatches) the whole range and idles the others;
//   * the pad rows of a graph bucket: every CTA's path in the kernel's order, pad rows zeroed exactly once (piece 0);
//   * the split arithmetic in the kernel's order: per piece an FP32 online softmax over 32-key blocks against the
//     running maximum (exp2 of scaled scores, the rescale, l and acc), then merge_weights and the combine's sum, against
//     attention in float64 over the same keys, with the causal diagonal tile, padding rows and a chunk at the end of a
//     long history. The bound: the split's error at most 2x the unsplit FP32 order's plus 2^-20 of the output scale.
//
// Prints `failures N` and exits nonzero on any failure.

#include "surogate_fork/prompt_kv_split.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>
#include <stdlib.h>

namespace ks = surogate_fork::prompt_kv_split;

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    }
}

constexpr int kBc = 32;  // key block of the e4m3 Q K^T path at head dim 128 and 256
constexpr int kBr = 64;
constexpr float kLog2E = 1.4426950408889634074f;

// One piece of the kernel's walk for one query row: blocks [lo, hi), keys up to `last` visible, FP32 throughout.
struct RowState {
    float m = -INFINITY;
    float l = 0.0f;
    std::vector<float> acc;
};

RowState walk(const std::vector<float>& scores, const std::vector<std::vector<float>>& values, int lo, int hi,
              int last, int dim) {
    RowState st;
    st.acc.assign(dim, 0.0f);
    for (int kb = lo; kb < hi; ++kb) {
        float bm = -INFINITY;
        for (int j = kb * kBc; j < (kb + 1) * kBc; ++j) {
            if (j <= last) bm = std::max(bm, scores[j]);
        }
        const float nm = std::max(st.m, bm);
        const float base = nm == -INFINITY ? 0.0f : nm * kLog2E;
        const float alpha = st.m == nm ? 1.0f : std::exp2(std::fma(st.m, kLog2E, -base));
        st.m = nm;
        float bl = 0.0f;
        std::vector<float> pv(dim, 0.0f);
        for (int j = kb * kBc; j < (kb + 1) * kBc; ++j) {
            const float p = j <= last ? std::exp2(std::fma(scores[j], kLog2E, -base)) : 0.0f;
            bl += p;
            for (int d = 0; d < dim; ++d) pv[d] = std::fma(p, values[j][d], pv[d]);
        }
        st.l = std::fma(st.l, alpha, bl);
        for (int d = 0; d < dim; ++d) st.acc[d] = st.acc[d] * alpha + pv[d];
    }
    return st;
}

void check_parser() {
    expect(ks::parse(nullptr) == ks::kOff, "unset is off");
    expect(ks::parse("") == ks::kOff, "empty is off");
    expect(ks::parse("0") == ks::kOff, "0 is off");
    expect(ks::parse("1") == ks::kAuto, "1 is the wave rule");
    for (int n = 2; n <= ks::kMaxSplits; ++n) {
        const char text[2] = {static_cast<char>('0' + n), '\0'};
        expect(ks::parse(text) == n, "2..8 is a fixed count");
    }
    expect(ks::parse("9") == ks::kInvalid, "9 is refused");
    expect(ks::parse("on") == ks::kInvalid, "on is refused");
    expect(ks::parse("10") == ks::kInvalid, "10 is refused");
    expect(ks::parse(" 1") == ks::kInvalid, "a space is refused");
    expect(ks::parse("-1") == ks::kInvalid, "-1 is refused");
}

// The environment is read once, at the first mode(): a bad value throws naming the variable; the test hook overrides.
void check_mode(const char* value) {
    if (value != nullptr) setenv(ks::kSwitch, value, 1);
    bool threw = false;
    int got = -100;
    try {
        got = ks::mode();
    } catch (const std::invalid_argument& error) {
        threw = std::string(error.what()).find(ks::kSwitch) != std::string::npos;
    }
    const int want = ks::parse(value);
    expect(want == ks::kInvalid ? threw : got == want, "mode() reads the switch");
    ks::set_mode_for_tests(4);
    expect(ks::mode() == 4, "the test hook overrides");
    ks::set_mode_for_tests(ks::kInvalid - 1);
}

// The log lines that tell a split that ran from one that declined: each decline reason counted every time and printed
// once, the first split grid printed once (the test reads stderr for the counts of lines).
void check_notes() {
    for (int why = 0; why < ks::kDeclineCount; ++why) {
        for (int other = why + 1; other < ks::kDeclineCount; ++other) {
            expect(std::string(ks::decline_reason(why)) != ks::decline_reason(other), "the reasons differ");
        }
    }
    ks::note_decline(ks::kDeclineAlloc);
    ks::note_decline(ks::kDeclineAlloc);
    ks::note_decline(ks::kDeclineResidency);
    ks::note_decline(ks::kDeclineCount);  // out of range: ignored
    ks::note_decline(-1);
    expect(ks::declines[ks::kDeclineAlloc].load() == 2, "every decline is counted");
    expect(ks::declines[ks::kDeclineResidency].load() == 1, "a decline counts under its reason");
    expect(ks::declines[ks::kDeclineCapture].load() == 0, "other reasons stay at zero");
    ks::note_launched(false, 5, 256, 340);
    ks::note_launched(false, 3, 512, 340);
    ks::note_launched(true, 7, 192, 340);
    ks::note_launched(true, 2, 704, 340);
}

void check_rule() {
    struct Case {
        const char* name;
        int tiles, slots, width, heads, dim, want;
    };
    // 170 SMs x 2 CTAs; tiles = ceil(width / 64) x query heads.
    const Case cases[] = {
        {"8b-warm-512", 8 * 32, 340, 512, 32, 128, 5},
        {"9b-warm-512", 8 * 16, 340, 512, 16, 256, 5},
        {"8b-warm-256", 4 * 32, 340, 256, 32, 128, 5},
        {"8b-warm-1024", 16 * 32, 340, 1024, 32, 128, 3},
        {"9b-warm-1024", 16 * 16, 340, 1024, 16, 256, 1},  // 3 pieces model no gain, 4 or more overflow 64 MiB
        {"8b-cold-2048", 32 * 32, 340, 2048, 32, 128, 1},
        {"8b-cold-4096", 64 * 32, 340, 4096, 32, 128, 1},
        {"9b-cold-4096", 64 * 16, 340, 4096, 16, 256, 1},
    };
    for (const Case& c : cases) {
        const int got = ks::choose_splits(ks::kAuto, c.tiles, c.slots, c.width, c.heads, c.dim);
        std::printf("rule %s %d bytes %zu\n", c.name, got, ks::workspace_bytes(got, c.width, c.heads, c.dim));
        expect(got == c.want, c.name);
        expect(got == 1 || ks::workspace_bytes(got, c.width, c.heads, c.dim) <= ks::kWorkspaceBytes, "budget");
    }
    expect(ks::choose_splits(ks::kOff, 256, 340, 512, 32, 128) == 1, "off keeps one piece");
    expect(ks::choose_splits(4, 256, 340, 512, 32, 128) == 4, "a fixed count is taken");
    expect(ks::choose_splits(8, 64 * 32, 340, 4096, 32, 128) == 1, "a fixed count past the budget is not");
    // Never worse than one piece in the model, at most kMaxSplits, within the budget.
    for (int tiles = 1; tiles <= 2048; tiles += 7) {
        for (int slots : {170, 340, 188, 96}) {
            const int s = ks::choose_splits(ks::kAuto, tiles, slots, 512, 32, 128);
            expect(s >= 1 && s <= ks::kMaxSplits, "range");
            if (s > 1) {
                expect(ks::waves(tiles, s, slots) * 10 <= 9LL * ks::waves(tiles, 1, slots) * s, "gain >= 10%");
            }
        }
    }
}

void check_pieces() {
    for (int splits = 2; splits <= ks::kMaxSplits; ++splits) {
        for (int width : {64, 100, 512, 1024}) {
            for (int base : {0, 100, 4095, 4096, 4097, 8191, 32768, 32769 + 17, 131072}) {
                const int n_max = (base + width - 1) / kBc + 1;  // the last tile's last key
                ks::Args args;
                args.splits = splits;
                const bool live = ks::live(base, width, splits, kBc);
                expect(live == (base >= std::max(4096, 4 * width) && base / kBc >= splits), "live predicate");
                int next = 0;
                for (int z = 0; z < splits; ++z) {
                    const ks::Piece p = ks::piece_of<true>(args, z, base, width, kBc, 0, n_max);
                    if (!live) {
                        expect(p.lo == 0 && p.hi == n_max && !p.partial, "short history: whole range");
                        expect(p.idle == (z != 0), "short history: only piece 0 works");
                        continue;
                    }
                    expect(p.partial && !p.idle, "live pieces store partials");
                    expect(p.lo == next, "pieces are contiguous");
                    expect(p.hi > p.lo, "no piece is empty");
                    expect((p.lo + 1) * kBc - 1 < base, "a piece starts with keys every row sees");
                    next = p.hi;
                }
                if (live) expect(next == n_max, "pieces cover the range");
                const ks::Piece whole = ks::piece_of<false>(args, 3, base, width, kBc, 0, n_max);
                expect(whole.lo == 0 && whole.hi == n_max && !whole.partial && !whole.idle, "no split: upstream");
            }
        }
    }
}

// The kernel's paths in its order, per CTA (query tile, piece), counting the writes of each output row: a row past the
// valid tokens (the pad of a graph bucket) is zeroed exactly once, by piece 0, live or not, and a valid row is written
// once when the history does not split and never by the split kernel when it does (the combine writes it). Upstream's
// grid (Split false) has one z here, as in its launch for head dim 128 and 256. Prints `pad <case> <zeroing CTAs>`.
template <bool Split>
void check_pad_rows(const char* name, int width, int tokens, int base, int splits) {
    ks::Args args;
    args.splits = Split ? splits : 1;
    const int z_extent = Split ? splits : 1;
    std::vector<int> pad_writes(width, 0);
    std::vector<int> row_writes(width, 0);
    int zeroing = 0;
    for (int q_block = 0; q_block * kBr < width; ++q_block) {
        const int q0 = q_block * kBr;
        const int q_end = std::min(q0 + kBr, width);
        for (int z = 0; z < z_extent; ++z) {
            if (q0 >= tokens) {  // the pad tile's early return
                if (ks::zeroes_pad_rows<Split>(z)) {
                    ++zeroing;
                    for (int r = q0; r < q_end; ++r) ++pad_writes[r];
                }
                continue;
            }
            const int n_max = (base + std::min(q_end, tokens) - 1) / kBc + 1;
            const ks::Piece p = ks::piece_of<Split>(args, z, base, width, kBc, 0, n_max);
            if (Split && p.idle) continue;
            if (Split && p.partial) {  // store_partial, then the zero tail
                if (ks::zeroes_pad_rows<Split>(z)) {
                    if (tokens < q_end) ++zeroing;
                    for (int r = tokens; r < q_end; ++r) ++pad_writes[r];
                }
                continue;
            }
            for (int r = q0; r < std::min(q_end, tokens); ++r) ++row_writes[r];
            if (tokens < q_end) ++zeroing;
            for (int r = tokens; r < q_end; ++r) ++pad_writes[r];  // upstream's unguarded zero tail
        }
    }
    const bool live = Split && ks::live(base, width, splits, kBc);
    bool pad_once = true;
    bool rows_ok = true;
    for (int r = 0; r < width; ++r) {
        if (r >= tokens) pad_once = pad_once && pad_writes[r] == 1 && row_writes[r] == 0;
        else rows_ok = rows_ok && pad_writes[r] == 0 && row_writes[r] == (live ? 0 : 1);
    }
    expect(pad_once, "every pad row is zeroed exactly once");
    expect(rows_ok, "valid rows: written once unsplit, left to the combine when live");
    std::printf("pad %s %d\n", name, zeroing);
}

// Attention of one chunk over `base` cached keys in float64, against the split and unsplit FP32 walks.
void check_numerics(int base, int width, int splits, int dim, std::uint32_t seed, float score_span) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    const int keys = base + width;
    const int n_max_all = (keys + kBc - 1) / kBc;
    std::vector<std::vector<float>> values(n_max_all * kBc, std::vector<float>(dim, 0.0f));
    for (int j = 0; j < keys; ++j) {
        for (int d = 0; d < dim; ++d) values[j][d] = uni(rng);
    }
    const int tokens = width - 3;  // the last rows are padding: valid_tokens < width
    double worst_split = 0.0, worst_unsplit = 0.0, scale_out = 0.0;
    ks::Args args;
    args.splits = splits;
    const bool live = ks::live(base, width, splits, kBc);
    expect(live, "numerics case splits");
    std::vector<float> ml(static_cast<std::size_t>(splits) * 2);
    std::vector<std::vector<float>> accs(splits);
    for (int row = 0; row < tokens; row += (row < 2 * kBr ? 1 : 37)) {
        const int last = base + row;
        const int q0 = (row / kBr) * kBr;
        const int tile_last = base + std::min(q0 + kBr, tokens) - 1;
        const int n_max = tile_last / kBc + 1;
        std::vector<float> scores(n_max_all * kBc, -INFINITY);
        for (int j = 0; j <= last; ++j) scores[j] = score_span * uni(rng);
        // float64 reference
        double top = -INFINITY;
        for (int j = 0; j <= last; ++j) top = std::max(top, static_cast<double>(scores[j]));
        std::vector<double> ref(dim, 0.0);
        double den = 0.0;
        for (int j = 0; j <= last; ++j) {
            const double p = std::exp(static_cast<double>(scores[j]) - top);
            den += p;
            for (int d = 0; d < dim; ++d) ref[d] += p * values[j][d];
        }
        for (int d = 0; d < dim; ++d) ref[d] /= den;
        // unsplit FP32 walk
        const RowState whole = walk(scores, values, 0, n_max, last, dim);
        // split walks and the combine
        for (int z = 0; z < splits; ++z) {
            const ks::Piece p = ks::piece_of<true>(args, z, base, width, kBc, 0, n_max);
            const RowState st = walk(scores, values, p.lo, p.hi, last, dim);
            ml[2 * z] = st.m;
            ml[2 * z + 1] = st.l;
            accs[z] = st.acc;
        }
        float w[ks::kMaxSplits];
        const float sum = ks::merge_weights(ml.data(), 2, splits, w);
        expect(sum > 0.0f, "a valid row has a positive merged sum");
        for (int d = 0; d < dim; ++d) {
            float x = 0.0f;
            for (int z = 0; z < splits; ++z) {
                if (w[z] != 0.0f) x = std::fma(w[z], accs[z][d], x);
            }
            const float got = x * (1.0f / sum);
            const float unsplit = whole.acc[d] / whole.l;
            worst_split = std::max(worst_split, std::fabs(got - ref[d]));
            worst_unsplit = std::max(worst_unsplit, std::fabs(unsplit - ref[d]));
            scale_out = std::max(scale_out, std::fabs(ref[d]));
        }
    }
    const double bound = 2.0 * worst_unsplit + std::ldexp(std::max(scale_out, 1e-3), -20);
    std::printf("numerics base %d width %d splits %d dim %d span %.1f: split %.3e unsplit %.3e bound %.3e\n", base,
                width, splits, dim, score_span, worst_split, worst_unsplit, bound);
    expect(worst_split <= bound, "split error within the bound");
}

void check_empty_pieces() {
    // A piece that saw no key (sum 0) gets weight 0; all empty gives sum 0 (the combine writes 0).
    float ml[6] = {-INFINITY, 0.0f, 2.0f, 3.0f, 1.0f, 2.0f};
    float w[3];
    const float sum = ks::merge_weights(ml, 2, 3, w);
    expect(w[0] == 0.0f && w[1] == 1.0f, "empty piece weight 0, top piece weight 1");
    expect(std::fabs(sum - (3.0f + 2.0f * std::exp(-1.0f))) < 1e-6f, "merged sum");
    float none[4] = {-INFINITY, 0.0f, -INFINITY, 0.0f};
    expect(ks::merge_weights(none, 2, 2, w) == 0.0f, "no key: sum 0");
}

}  // namespace

int main(int argc, char** argv) {
    check_mode(argc > 1 ? argv[1] : nullptr);
    check_parser();
    check_notes();
    check_rule();
    check_pieces();
    check_empty_pieces();
    // a 300-token chunk in the 384 bucket on 7 pieces (the review's case), cold and warm, and upstream's grid
    check_pad_rows<true>("cold-300-in-384", 384, 300, 0, 7);
    check_pad_rows<true>("warm-300-in-384", 384, 300, 32768, 7);
    check_pad_rows<true>("warm-500-in-512", 512, 500, 32768, 5);
    check_pad_rows<false>("upstream-300-in-384", 384, 300, 0, 1);
    check_numerics(4096, 512, 5, 128, 1u, 4.0f);
    check_numerics(8192, 512, 8, 64, 2u, 12.0f);
    check_numerics(4096 + 64 * 7, 1024, 3, 32, 3u, 30.0f);
    check_numerics(32768, 256, 5, 16, 4u, 8.0f);
    std::printf("failures %d\n", failures);
    return failures != 0;
}
