// Host check of ledger T62 and T63 (surogate_fork/ggml_decode_fusion.h), run by
// fork/patches/tests/native/test_ggml_decode_fusion.py. No CUDA needed.
//
// The host-side logic the fused kernels and their call sites run is in three CUDA-free headers,
// and this check compiles those headers, not copies of them:
//   surogate_fork/ggml_q8_planes_arith.h  the quantise arithmetic and the fused norm's lane layout
//   surogate_fork/ggml_decode_ranges.h    the fused projection launch's admission, table and the
//                                         row -> (range, local row) selection of its blocks
//   surogate_fork/ggml_norm_q8.h          the window, the per-thread binding and the norm's
//                                         kernel choice
// What it cannot run is the device code around them (the shuffles, loads and stores, and the
// K-quant dot products): sinfer_fork_ggml_decode_fusion_test checks those on a GPU.
//
// 1. q8_planes_*: one row of the fused norm's quantise, emulated lane by lane on the header's
//    layout (two values a lane, kPairLanes-lane xor-tree segments, the header's code and ds
//    indices), against a transcription of upstream's quantize_q8_1_planes_kernel (one value a
//    lane, a warp a group, xor tree of width 32): every code byte and every (d, d*sum) pair of the
//    row bit for bit, with unwritten slots caught by a sentinel; over random, zero, signed-zero,
//    tie and extreme-magnitude groups and every row width the fused norm takes; and against an
//    fp64 oracle where d is a normal fp32 number. Negative controls: a raw-sum ds (llama.cpp's
//    q8_1), ties-to-even codes and a 32-lane segment are caught.
// 2. ranges_*: ranges::build and ranges::pick over random range sets: every launch row selects the
//    right range, local row, format and pointers, and covers every row of every range exactly
//    once; build refuses what it must; ranges::admits equals run_dense's row-kernel condition,
//    which the pytest passes in as SUROGATE_FORK_UPSTREAM_ROW_KERNEL(rows, tokens), taken from
//    csrc/src/serve/ops/linear/ggml/ggml_linear.cu.
// 3. norm_*: norm_q8_route keeps the fused kernels inside the shapes they are written for, and the
//    window arms one norm, scopes its binding to the window and to the thread.
//
// Usage: ggml_decode_fusion_check [case ...]; prints "PASS <case>" per case, exit 0 when all pass.
// Build: c++ -std=c++20 -O2 -ffp-contract=off -pthread -I fork/native/include
//        '-DSUROGATE_FORK_UPSTREAM_ROW_KERNEL(rows,tokens)=(<run_dense condition>)' this file.

#include "surogate_fork/ggml_decode_ranges.h"
#include "surogate_fork/ggml_norm_q8.h"
#include "surogate_fork/ggml_q8_planes_arith.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifndef SUROGATE_FORK_UPSTREAM_ROW_KERNEL
#error "pass run_dense's row-kernel condition as SUROGATE_FORK_UPSTREAM_ROW_KERNEL(rows, tokens)"
#endif

// The definitions ggml_decode_fusion.cu gives the window header, with the switch under the
// check's control.
namespace {
bool norm_q8_switch = true;
} // namespace

namespace surogate_fork::ggml_decode_fusion {
bool norm_q8_enabled() noexcept { return norm_q8_switch; }
NormQ8Binding& thread_binding() noexcept {
    thread_local NormQ8Binding binding;
    return binding;
}
} // namespace surogate_fork::ggml_decode_fusion

namespace {

namespace q8     = surogate_fork::ggml_q8;
namespace fusion = surogate_fork::ggml_decode_fusion;
namespace ranges = surogate_fork::ggml_decode_fusion::ranges;

int failures = 0;

void fail(const char* test, const std::string& what) {
    std::fprintf(stderr, "FAIL %s: %s\n", test, what.c_str());
    ++failures;
}

float bf16_to_float(std::uint16_t bits) { return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16); }

// Round-to-nearest-even float -> BF16 bits (finite inputs).
std::uint16_t float_to_bf16(float x) {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(x);
    return static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// The planes of one row: d codes, then d/32 (d, d*sum) pairs (as floats, before the half2 store,
// which is the same __floats2half2_rn on both sides). Slots start at a sentinel, so a slot the
// emulated kernel never writes shows up.
struct Row {
    std::vector<std::int8_t> codes;
    std::vector<float> d, d_sum;
    explicit Row(int width)
        : codes(static_cast<std::size_t>(width), std::int8_t{-128}),
          d(static_cast<std::size_t>(width / q8::kGroup), std::numeric_limits<float>::quiet_NaN()),
          d_sum(d.size(), std::numeric_limits<float>::quiet_NaN()) {}
};

bool same_bits(float a, float b) { return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b); }

bool same(const Row& a, const Row& b) {
    if (a.codes != b.codes || a.d.size() != b.d.size()) { return false; }
    for (std::size_t i = 0; i < a.d.size(); ++i) {
        if (!same_bits(a.d[i], b.d[i]) || !same_bits(a.d_sum[i], b.d_sum[i])) { return false; }
    }
    return true;
}

// quantize_q8_1_planes_kernel over a row: lane i of the warp for group g holds x[32g + i];
// warp_max and warp_sum are xor trees over offsets 16, 8, 4, 2, 1 (ops/common/warp.cuh); lane i
// stores code i, lane 0 the group's pair.
Row upstream_row(const float* x, int width) {
    Row row(width);
    for (int g = 0; g < width / 32; ++g) {
        const float* v = x + 32 * g;
        float amax[32];
        int q[32];
        for (int i = 0; i < 32; ++i) { amax[i] = std::fabs(v[i]); }
        for (int offset = 16; offset > 0; offset >>= 1) {
            float next[32];
            for (int i = 0; i < 32; ++i) { next[i] = std::fmax(amax[i], amax[i ^ offset]); }
            std::memcpy(amax, next, sizeof next);
        }
        for (int i = 0; i < 32; ++i) {
            const float d = amax[i] / 127.0f;
            const std::int8_t c = amax[i] == 0.0f ? 0 : static_cast<std::int8_t>(std::round(v[i] / d));
            row.codes[static_cast<std::size_t>(32 * g + i)] = c;
            q[i] = c;
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            int next[32];
            for (int i = 0; i < 32; ++i) { next[i] = q[i] + q[i ^ offset]; }
            std::memcpy(q, next, sizeof next);
        }
        const float d = amax[0] / 127.0f;
        row.d[static_cast<std::size_t>(g)]     = d;
        row.d_sum[static_cast<std::size_t>(g)] = d * static_cast<float>(q[0]);
    }
    return row;
}

// q8_store_pair (fork/native/serve/ggml/ggml_decode_fusion.cu) over a row, lane by lane: pair p
// holds x[2p], x[2p+1] on lane p % 32; warp_max<Lanes> / warp_sum<Lanes> are xor trees within
// each Lanes-wide segment of the warp; the stores use the header's indices. `lanes` is
// q8::kPairLanes except in the negative control.
Row fused_row(const float* x, int width, int lanes = q8::kPairLanes) {
    Row row(width);
    const int pairs = width / 2;
    for (int base = 0; base < pairs; base += 32) {
        const int warp = std::min(32, pairs - base); // pairs % kPairLanes == 0, so whole segments
        float amax[32] = {};
        int sum[32]    = {};
        float d[32];
        std::int8_t q0[32], q1[32];
        for (int lane = 0; lane < warp; ++lane) {
            const int p = base + lane;
            amax[lane]  = q8::pair_amax(x[2 * p], x[2 * p + 1]);
        }
        for (int offset = lanes / 2; offset > 0; offset >>= 1) {
            float next[32];
            for (int lane = 0; lane < 32; ++lane) { next[lane] = std::fmax(amax[lane], amax[lane ^ offset]); }
            std::memcpy(amax, next, sizeof next);
        }
        for (int lane = 0; lane < warp; ++lane) {
            const int p = base + lane;
            d[lane]     = q8::scale(amax[lane]);
            q0[lane]    = q8::code(x[2 * p], amax[lane], d[lane]);
            q1[lane]    = q8::code(x[2 * p + 1], amax[lane], d[lane]);
            sum[lane]   = q0[lane] + q1[lane];
        }
        for (int offset = lanes / 2; offset > 0; offset >>= 1) {
            int next[32];
            for (int lane = 0; lane < 32; ++lane) { next[lane] = sum[lane] + sum[lane ^ offset]; }
            std::memcpy(sum, next, sizeof next);
        }
        for (int lane = 0; lane < warp; ++lane) {
            const int p = base + lane;
            const auto at = static_cast<std::size_t>(2 * q8::code_pair_index(p));
            if (at + 1 >= row.codes.size()) { continue; } // out of the row: left at the sentinel
            row.codes[at]     = q0[lane];
            row.codes[at + 1] = q1[lane];
            if (q8::ds_lane(p)) {
                const auto g = static_cast<std::size_t>(q8::ds_index(p));
                if (g < row.d.size()) {
                    row.d[g]     = d[lane];
                    row.d_sum[g] = q8::code_sum(d[lane], sum[lane]);
                }
            }
        }
    }
    return row;
}

void check_oracle(const char* test, const float* x, const Row& row) {
    for (std::size_t g = 0; g < row.d.size(); ++g) {
        const float* v = x + 32 * g;
        double amax = 0.0;
        for (int i = 0; i < 32; ++i) { amax = std::fmax(amax, std::fabs(static_cast<double>(v[i]))); }
        const std::int8_t* codes = row.codes.data() + 32 * g;
        if (amax == 0.0) {
            for (int i = 0; i < 32; ++i) {
                if (codes[i] != 0) { fail(test, "nonzero code in an all-zero group"); return; }
            }
            continue;
        }
        // The oracle holds where d is a normal fp32 number; below 2^-126 (groups whose amax is under
        // about 1.5e-36) d is subnormal and both kernels round it to fewer bits alike.
        const float d = row.d[g];
        if (d < std::numeric_limits<float>::min()) { continue; }
        const double d_exact = amax / 127.0;
        if (std::fabs(d - d_exact) > d_exact * std::ldexp(1.0, -24)) { fail(test, "d is not amax/127 rounded"); return; }
        long sum = 0;
        for (int i = 0; i < 32; ++i) {
            const double ratio = static_cast<double>(v[i]) / static_cast<double>(d);
            // roundf sees the fp32 quotient, within half an ulp of the exact one.
            if (std::fabs(codes[i] - ratio) > 0.5 + std::fabs(ratio) * std::ldexp(1.0, -23) || codes[i] < -127) {
                fail(test, "code is not round(x/d) within [-127, 127]");
                return;
            }
            sum += codes[i];
        }
        const double d_sum = static_cast<double>(d) * static_cast<double>(sum);
        if (std::fabs(row.d_sum[g] - d_sum) > std::fabs(d_sum) * std::ldexp(1.0, -24)) {
            fail(test, "d*sum is not rounded d*sum");
            return;
        }
    }
}

using Generator = std::function<void(float*, std::mt19937&)>; // fills one 32-value group

// `groups` groups, laid out as rows of the given width (in groups) the generator fills group by
// group; every value is rounded to BF16, as the norm stores it.
void run_rows(const char* test, const Generator& generate, int groups, int row_groups = 4) {
    std::mt19937 rng(0x51u + static_cast<unsigned>(groups));
    const int width = 32 * row_groups;
    std::vector<float> x(static_cast<std::size_t>(width));
    for (int n = 0; n < groups; n += row_groups) {
        for (int g = 0; g < row_groups; ++g) { generate(x.data() + 32 * g, rng); }
        for (float& v : x) { v = bf16_to_float(float_to_bf16(v)); }
        const Row up = upstream_row(x.data(), width), fused = fused_row(x.data(), width);
        if (!same(up, fused)) {
            fail(test, "fused row differs from upstream's at group " + std::to_string(n));
            return;
        }
        check_oracle(test, x.data(), fused);
    }
}

void normal_group(float* x, std::mt19937& rng) {
    std::normal_distribution<float> v(0.0f, 2.0f);
    for (int i = 0; i < 32; ++i) { x[i] = v(rng); }
}

void q8_planes_random() { run_rows("q8_planes_random", normal_group, 200000); }

void q8_planes_zero_and_signed_zero() {
    run_rows("q8_planes_zero_and_signed_zero", [](float* x, std::mt19937& rng) {
        std::uniform_int_distribution<int> coin(0, 3);
        for (int i = 0; i < 32; ++i) {
            const int c = coin(rng);
            x[i] = c == 0 ? 0.0f : c == 1 ? -0.0f : c == 2 ? 0.0f : (i == 31 && coin(rng) == 0 ? 1e-30f : -0.0f);
        }
    }, 20000);
}

void q8_planes_ties() {
    // Values on k + 1/2 of the code grid: amax = 127 * 2^e, x = (k + 0.5) * 2^e, exact in BF16 for
    // small k, so roundf's away-from-zero tie rule is exercised.
    run_rows("q8_planes_ties", [](float* x, std::mt19937& rng) {
        std::uniform_int_distribution<int> k(-15, 15), e(-20, 20);
        const float unit = std::ldexp(1.0f, e(rng));
        for (int i = 0; i < 32; ++i) { x[i] = (static_cast<float>(k(rng)) + 0.5f) * unit; }
        x[0] = 127.0f * unit;
    }, 50000);
}

void q8_planes_extremes() {
    run_rows("q8_planes_extremes", [](float* x, std::mt19937& rng) {
        std::uniform_real_distribution<float> m(-1.0f, 1.0f);
        std::uniform_int_distribution<int> e(-126, 120);
        const int scale = e(rng);
        for (int i = 0; i < 32; ++i) { x[i] = std::ldexp(m(rng), scale); }
    }, 50000);
}

// Every width the fused norm takes (norm_q8_route), as whole rows: groups with very different
// magnitudes side by side, so a group boundary in the wrong place changes d.
void q8_planes_row_widths() {
    std::mt19937 rng(23);
    std::uniform_int_distribution<int> e(-12, 12);
    int widths = 0;
    for (int width = 32; width <= 8192; width += 32) {
        if (fusion::norm_q8_route(width, 1, false).kernel == fusion::NormQ8Kernel::None &&
            fusion::norm_q8_route(width, 1, true).kernel == fusion::NormQ8Kernel::None) {
            continue;
        }
        ++widths;
        std::vector<float> x(static_cast<std::size_t>(width));
        for (int g = 0; g < width / 32; ++g) {
            normal_group(x.data() + 32 * g, rng);
            const float unit = std::ldexp(1.0f, e(rng));
            for (int i = 0; i < 32; ++i) { x[static_cast<std::size_t>(32 * g + i)] *= unit; }
        }
        for (float& v : x) { v = bf16_to_float(float_to_bf16(v)); }
        const Row up = upstream_row(x.data(), width), fused = fused_row(x.data(), width);
        if (!same(up, fused)) {
            fail("q8_planes_row_widths", "fused row differs from upstream's at width " + std::to_string(width));
            return;
        }
        check_oracle("q8_planes_row_widths", x.data(), fused);
    }
    if (widths < 100) { fail("q8_planes_row_widths", "too few widths routed: " + std::to_string(widths)); }
}

// Negative controls: the comparison sees the changes a port could plausibly make.
void q8_planes_negative_controls() {
    std::mt19937 rng(11);
    std::normal_distribution<float> v(0.0f, 2.0f);
    std::uniform_int_distribution<int> k(-15, 15), e(-8, 8);
    std::vector<float> x(256);
    bool raw_sum_differs = false, rint_differs = false, wide_segment_differs = false;
    for (int n = 0; n < 1000 && !(raw_sum_differs && rint_differs && wide_segment_differs); ++n) {
        for (int g = 0; g < 8; ++g) {
            const float unit = std::ldexp(1.0f, e(rng));
            for (int i = 0; i < 32; ++i) { x[static_cast<std::size_t>(32 * g + i)] = bf16_to_float(float_to_bf16(v(rng) * unit)); }
        }
        const Row up = upstream_row(x.data(), 256);
        Row raw      = fused_row(x.data(), 256);
        for (std::size_t g = 0; g < raw.d.size(); ++g) {
            float sum = 0.0f;
            for (int i = 0; i < 32; ++i) { sum += x[32 * g + static_cast<std::size_t>(i)]; }
            raw.d_sum[g] = sum; // llama.cpp's q8_1: the sum of x, not d times the sum of the codes
        }
        raw_sum_differs |= !same(up, raw);
        wide_segment_differs |= !same(up, fused_row(x.data(), 256, 2 * q8::kPairLanes));
        for (int i = 0; i < 32; ++i) { x[static_cast<std::size_t>(i)] = static_cast<float>(k(rng)) + 0.5f; }
        x[0] = 127.0f;
        const Row up_ties = upstream_row(x.data(), 32);
        Row even          = up_ties;
        for (int i = 0; i < 32; ++i) {
            even.codes[static_cast<std::size_t>(i)] =
                static_cast<std::int8_t>(std::nearbyint(x[static_cast<std::size_t>(i)] / up_ties.d[0])); // ties to even
        }
        rint_differs |= !same(up_ties, even);
    }
    if (!raw_sum_differs) { fail("q8_planes_negative_controls", "a raw-sum ds went unnoticed"); }
    if (!rint_differs) { fail("q8_planes_negative_controls", "ties-to-even codes went unnoticed"); }
    if (!wide_segment_differs) { fail("q8_planes_negative_controls", "a 32-lane group segment went unnoticed"); }
}

// ---------------------------------------------------------------------------------------- ranges

// Tagged pointers: range i's blocks and output are &tags[i] and &outs[i], so a block that picks the
// wrong range's pointers is seen.
using Spec  = ranges::Spec<const int*, int*>;
using Table = ranges::Table<const int*, int*>;

void ranges_pick_covers_every_row_once() {
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> count(2, ranges::kMaxRanges), rows(1, 20000), codec(0, ranges::kCodecCount - 1);
    int tags[ranges::kMaxRanges], outs[ranges::kMaxRanges];
    for (int trial = 0; trial < 3000; ++trial) {
        const int n = count(rng);
        Spec specs[ranges::kMaxRanges];
        int codecs = 0;
        for (int i = 0; i < n; ++i) {
            specs[i] = Spec{codec(rng), trial < 10 ? 1 + i : rows(rng), &tags[i], &outs[i]};
            codecs |= 1 << specs[i].codec;
        }
        Table table{};
        if (!ranges::build(specs, n, 4096, 1, table)) {
            fail("ranges_pick_covers_every_row_once", "build refused an admitted range set");
            return;
        }
        if (table.codecs != codecs || table.count != n) {
            fail("ranges_pick_covers_every_row_once", "the table's format set or count is wrong");
            return;
        }
        std::vector<std::vector<int>> hits(static_cast<std::size_t>(n));
        int total = 0;
        for (int i = 0; i < n; ++i) {
            hits[static_cast<std::size_t>(i)].assign(static_cast<std::size_t>(specs[i].rows), 0);
            total += specs[i].rows;
        }
        if (table.total != total) {
            fail("ranges_pick_covers_every_row_once", "the table's row count is not the sum of the ranges");
            return;
        }
        for (int row = 0; row < table.total; ++row) {
            const auto p = ranges::pick(table, row);
            const long which = p.blocks - tags;
            if (which < 0 || which >= n || p.out != &outs[which] || p.rows != specs[which].rows ||
                p.codec != specs[which].codec || p.local < 0 || p.local >= p.rows) {
                fail("ranges_pick_covers_every_row_once", "row " + std::to_string(row) + " selects the wrong range");
                return;
            }
            ++hits[static_cast<std::size_t>(which)][static_cast<std::size_t>(p.local)];
        }
        for (const auto& h : hits) {
            for (int v : h) {
                if (v != 1) { fail("ranges_pick_covers_every_row_once", "a row is computed other than once"); return; }
            }
        }
    }
}

void ranges_build_refusals() {
    int tag = 0, out = 0;
    const Spec good{ranges::kQ4K, 1024, &tag, &out};
    Table table{};
    const auto refuses = [&](std::vector<Spec> specs, int k, int tokens, const char* what) {
        if (ranges::build(specs.data(), static_cast<int>(specs.size()), k, tokens, table)) {
            fail("ranges_build_refusals", what);
        }
    };
    refuses({good}, 4096, 1, "one range");
    refuses({good, good, good, good, good}, 4096, 1, "more than kMaxRanges");
    refuses({good, Spec{-1, 1024, &tag, &out}}, 4096, 1, "a format without a body");
    refuses({good, Spec{ranges::kCodecCount, 1024, &tag, &out}}, 4096, 1, "a codec index past the last");
    refuses({good, Spec{ranges::kQ6K, 1024, nullptr, &out}}, 4096, 1, "null blocks");
    refuses({good, Spec{ranges::kQ6K, 1024, &tag, nullptr}}, 4096, 1, "null output");
    refuses({good, Spec{ranges::kQ6K, 0, &tag, &out}}, 4096, 1, "an empty range");
    refuses({good, good}, 4096 + 32, 1, "k not a whole number of superblocks");
    refuses({good, Spec{ranges::kQ4K, 6144, &tag, &out}}, 4096, 3, "a range run_dense sends to the tile kernel");
    refuses({Spec{ranges::kQ4K, 0x7fffffff, &tag, &out}, good}, 4096, 1, "more than 2^31 - 1 rows");
    if (ranges::build(static_cast<const Spec*>(nullptr), 2, 4096, 1, table)) { fail("ranges_build_refusals", "null specs"); }
    const std::vector<Spec> ok{good, Spec{ranges::kQ6K, 1024, &tag, &out}};
    if (!ranges::build(ok.data(), 2, 4096, 4, table)) { fail("ranges_build_refusals", "refused an admitted pair"); }
}

// ranges::admits (what range_takes_row_kernel returns) against run_dense's own condition, as the
// pytest extracts it from ggml_linear.cu.
void ranges_admission_is_run_dense() {
    const auto upstream = [](int rows, int tokens) { return static_cast<bool>(SUROGATE_FORK_UPSTREAM_ROW_KERNEL(rows, tokens)); };
    for (int codec = -1; codec <= ranges::kCodecCount; ++codec) {
        const bool kquant = codec >= 0 && codec < ranges::kCodecCount;
        for (int tokens = 0; tokens <= 9; ++tokens) {
            for (int rows : {0, 1, 512, 1024, 4095, 4096, 4097, 6144, 17408, 248320}) {
                for (int k : {0, 256, 2048, 2080, 4096, 5120}) {
                    const bool expected = kquant && rows > 0 && tokens > 0 && k > 0 && k % 256 == 0 && upstream(rows, tokens);
                    if (ranges::admits(codec, rows, k, tokens) != expected) {
                        fail("ranges_admission_is_run_dense", "admission differs at codec " + std::to_string(codec) +
                                                                  " rows " + std::to_string(rows) + " k " + std::to_string(k) +
                                                                  " tokens " + std::to_string(tokens));
                        return;
                    }
                }
            }
        }
    }
}

// T58 before T62: with its switch on, every batch a column kernel takes must fall out of the fused
// launch, and no other; with it off the fused launch keeps everything it admits.
void columns_go_first() {
    using surogate_fork::parse_ggml_decode_columns_policy;
    int tag = 0, out = 0;
    struct Setting { const char* mode; const char* max; const char* min_rows; };
    for (const Setting s : {Setting{nullptr, nullptr, nullptr}, Setting{"0", "8", "0"}, Setting{"1", nullptr, nullptr},
                            Setting{"2", "2", nullptr}, Setting{"1", "8", "0"}, Setting{"2", "4", "1024"}}) {
        const auto policy = parse_ggml_decode_columns_policy(s.mode, s.max, s.min_rows, nullptr);
        const bool on     = s.mode != nullptr && s.mode[0] != '0';
        const int max     = s.max == nullptr ? 4 : s.max[0] - '0';
        const int floor   = s.min_rows == nullptr ? 4096 : std::atoi(s.min_rows);
        for (int tokens = 1; tokens <= 9; ++tokens) {
            for (const int a : {512, 1024, 1025, 4096, 4097, 17408}) {
                for (const int b : {512, 4096, 5120}) {
                    const auto takes = [&](int rows) {
                        return on && tokens >= 2 && tokens <= max && (tokens == 2 || rows > floor);
                    };
                    const Spec specs[2] = {{ranges::kQ4K, a, &tag, &out}, {ranges::kQ6K, b, &tag, &out}};
                    if (ranges::columns_own(policy, specs, 2, tokens) != (takes(a) || takes(b))) {
                        fail("columns_go_first", "wrong owner at tokens " + std::to_string(tokens) + ", rows " +
                                                     std::to_string(a) + " and " + std::to_string(b));
                        return;
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------ norm

// The fused kernels' own preconditions, for every routed shape: the CTA kernel's register
// budget holds the whole row (MaxPairsPerThread * Block pairs), the row is whole q8_1 groups (so a
// shuffle segment never straddles its end), the d2048 kernel sees exactly 2048 plain-gain values,
// and nothing is routed past kNormQ8MaxTokens columns.
void norm_route_stays_in_kernel_shapes() {
    int cta = 0, d2048 = 0;
    for (int d = -64; d <= 9000; ++d) {
        for (int tokens = -1; tokens <= fusion::kNormQ8MaxTokens + 2; ++tokens) {
            for (const bool offset : {false, true}) {
                const fusion::NormQ8Route r = fusion::norm_q8_route(d, tokens, offset);
                if (r.kernel == fusion::NormQ8Kernel::None) { continue; }
                const std::string at = "d " + std::to_string(d) + " tokens " + std::to_string(tokens);
                if (tokens <= 0 || tokens > fusion::kNormQ8MaxTokens || d % q8::kGroup != 0 ||
                    (d / 2) % q8::kPairLanes != 0) {
                    fail("norm_route_stays_in_kernel_shapes", "routed outside the domain at " + at);
                    return;
                }
                if (r.kernel == fusion::NormQ8Kernel::D2048) {
                    ++d2048;
                    if (d != 2048 || offset || r.block != 512) { fail("norm_route_stays_in_kernel_shapes", "d2048 at " + at); return; }
                } else {
                    ++cta;
                    const int b = r.block;
                    if ((b != 128 && b != 256 && b != 512) || d <= 256 ||
                        d / 2 > b * fusion::rms_cta_max_pairs(b) || b != fusion::rmsnorm_cta_block(d)) {
                        fail("norm_route_stays_in_kernel_shapes", "CTA block outside its budget at " + at);
                        return;
                    }
                }
            }
        }
    }
    if (cta == 0 || d2048 == 0) { fail("norm_route_stays_in_kernel_shapes", "a kernel is never routed"); }
    // Widths of the models the plan measures.
    for (int d : {2048, 2560, 3584, 4096, 5120}) {
        if (fusion::norm_q8_route(d, 1, false).kernel == fusion::NormQ8Kernel::None) {
            fail("norm_route_stays_in_kernel_shapes", "width " + std::to_string(d) + " is not routed");
        }
    }
}

// The planes buffer grows only outside a capture, and the warm-up's eager rounds that fuse run 1 lane: the
// growth a norm asks for must already hold every width a capture may take (1..kNormQ8MaxTokens columns),
// for every routed width, d 8192 included (8 x 9216 = 73728 B, past the 64 KiB a 1-lane round rounds to).
void norm_planes_reserve_covers_every_captured_width() {
    const char* test = "norm_planes_reserve_covers_every_captured_width";
    int routed = 0;
    for (int d = 32; d <= 16384; d += 32) {
        if (fusion::norm_q8_route(d, 1, false).kernel == fusion::NormQ8Kernel::None &&
            fusion::norm_q8_route(d, 1, true).kernel == fusion::NormQ8Kernel::None) {
            continue;
        }
        ++routed;
        const std::size_t widest = static_cast<std::size_t>(fusion::kNormQ8MaxTokens) * (d / 32) * 36U;
        for (int tokens = 1; tokens <= fusion::kNormQ8MaxTokens; ++tokens) {
            const std::size_t need = static_cast<std::size_t>(tokens) * (d / 32) * 36U;
            if (fusion::norm_q8_planes_bytes(d, tokens) != need) {
                fail(test, "planes bytes differ from q8_1_bytes at d " + std::to_string(d));
                return;
            }
            if (fusion::norm_q8_planes_reserve(d, tokens) != widest) {
                fail(test, "reserve at d " + std::to_string(d) + " tokens " + std::to_string(tokens) +
                               " does not cover kNormQ8MaxTokens columns");
                return;
            }
        }
    }
    if (routed == 0 || fusion::norm_q8_route(8192, 1, false).kernel == fusion::NormQ8Kernel::None) {
        fail(test, "d 8192 is not routed");
    }
    if (fusion::norm_q8_planes_reserve(8192, 1) != 73728U || fusion::norm_q8_planes_reserve(8192, 12) != 110592U) {
        fail(test, "reserve at d 8192");
    }
}

void norm_window_scopes_the_binding() {
    const char* test = "norm_window_scopes_the_binding";
    int x = 0, other = 0;
    std::int8_t codes[64];
    const fusion::BoundPlanes planes{codes, nullptr, codes, sizeof codes};
    auto& binding = fusion::thread_binding();
    norm_q8_switch = true;
    if (binding.take_arm() || fusion::bound_planes(&x, 2048, 1) != nullptr) { fail(test, "armed or bound before any window"); }
    {
        fusion::NormQ8Window window(true);
        if (!binding.take_arm()) { fail(test, "an open decode window does not arm the norm"); }
        if (binding.take_arm()) { fail(test, "a window arms more than one norm"); }
        binding.bind(&x, 2048, 1, planes);
        const fusion::BoundPlanes* found = fusion::bound_planes(&x, 2048, 1);
        if (found == nullptr || found->codes != codes || found->bytes != sizeof codes) { fail(test, "bound planes not found"); }
        if (fusion::bound_planes(&other, 2048, 1) != nullptr || fusion::bound_planes(&x, 4096, 1) != nullptr ||
            fusion::bound_planes(&x, 2048, 2) != nullptr || fusion::bound_planes(nullptr, 2048, 1) != nullptr) {
            fail(test, "planes found for another input or shape");
        }
        bool seen_elsewhere = true;
        std::thread([&] { seen_elsewhere = fusion::bound_planes(&x, 2048, 1) != nullptr; }).join();
        if (seen_elsewhere) { fail(test, "planes visible on another thread"); }
        window.close();
        if (fusion::bound_planes(&x, 2048, 1) != nullptr) { fail(test, "planes still bound after close()"); }
        window.close(); // closing twice is harmless
    }
    {
        fusion::NormQ8Window window(true);
        if (!binding.take_arm()) { fail(test, "a second window does not re-arm"); }
        binding.bind(&x, 2048, 1, planes);
    }
    if (fusion::bound_planes(&x, 2048, 1) != nullptr) { fail(test, "planes still bound after the destructor"); }
    {
        fusion::NormQ8Window window(true);
        binding.bind(&x, 2048, 1, planes);
        { fusion::NormQ8Window prefill(false); } // an inert window leaves the open one alone
        if (fusion::bound_planes(&x, 2048, 1) == nullptr) { fail(test, "an inert window cleared the binding"); }
    }
    {
        fusion::NormQ8Window prefill(false);
        if (binding.take_arm()) { fail(test, "a prefill window arms the norm"); }
    }
    norm_q8_switch = false;
    {
        fusion::NormQ8Window off(true);
        if (binding.take_arm()) { fail(test, "a window arms the norm with the switch off"); }
    }
    norm_q8_switch = true;
}

} // namespace

int main(int argc, char** argv) {
    const std::map<std::string, void (*)()> cases = {
        {"q8_planes_random", q8_planes_random},
        {"q8_planes_zero_and_signed_zero", q8_planes_zero_and_signed_zero},
        {"q8_planes_ties", q8_planes_ties},
        {"q8_planes_extremes", q8_planes_extremes},
        {"q8_planes_row_widths", q8_planes_row_widths},
        {"q8_planes_negative_controls", q8_planes_negative_controls},
        {"ranges_pick_covers_every_row_once", ranges_pick_covers_every_row_once},
        {"ranges_build_refusals", ranges_build_refusals},
        {"ranges_admission_is_run_dense", ranges_admission_is_run_dense},
        {"columns_go_first", columns_go_first},
        {"norm_route_stays_in_kernel_shapes", norm_route_stays_in_kernel_shapes},
        {"norm_planes_reserve_covers_every_captured_width", norm_planes_reserve_covers_every_captured_width},
        {"norm_window_scopes_the_binding", norm_window_scopes_the_binding},
    };
    std::vector<std::string> names;
    for (int i = 1; i < argc; ++i) { names.emplace_back(argv[i]); }
    if (names.empty()) {
        for (const auto& [name, fn] : cases) { (void)fn; names.push_back(name); }
    }
    for (const auto& name : names) {
        const auto it = cases.find(name);
        if (it == cases.end()) { std::fprintf(stderr, "unknown case %s\n", name.c_str()); return 2; }
        const int before = failures;
        it->second();
        if (failures == before) { std::printf("PASS %s\n", name.c_str()); }
    }
    return failures == 0 ? 0 : 1;
}
