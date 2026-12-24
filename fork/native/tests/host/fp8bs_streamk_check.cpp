// Host check of ledger T141's CUDA-free rule (surogate_fork/fp8bs_streamk.h), the header the serve engine's sm_12x
// block-scaled FP8 GEMM dispatch (csrc/src/serve/ops/linear/fp8_block/fp8_block_sm120_gemm.cu, through
// fork/native/serve/fp8bs_streamk_wide.cu) compiles: the switch values, the minimum round, the decomposition the
// header models against T98's model of the same CUTLASS heuristic (surogate_fork/nvfp4_sm120_tile_rule.h) and
// against the known answers fork/native/bench/fp8bs-streamk/probe.cu printed from CUTLASS v4.6.1's own parameters
// for Qwen3-8B, and the estimate. Run by fork/patches/tests/native/test_fp8bs_streamk.py with one case name per run.

#include "surogate_fork/fp8bs_streamk.h"
#include "surogate_fork/nvfp4_sm120_tile_rule.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>

namespace sk = surogate_fork::fp8bs_streamk;

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

constexpr int kSms = 170;

void switch_values() {
    expect(sk::parse(nullptr) == sk::Mode::Off, "unset is upstream's");
    expect(sk::parse("") == sk::Mode::Off, "empty is upstream's");
    expect(sk::parse("0") == sk::Mode::Off, "0 is upstream's");
    expect(sk::parse("1") == sk::Mode::Heuristic, "1 is CUTLASS's heuristic");
    expect(sk::parse("force") == sk::Mode::Force, "force");
    for (const char* bad : {"2", "on", "true", "yes", "01", " 1", "1 ", "Force", "FORCE", "heuristic", "sk", "-1"}) {
        expect(sk::parse(bad) == sk::Mode::Invalid, "every other value is refused");
    }
    expect(std::strcmp(sk::kSwitch, "SUROGATE_FORK_SERVE_FP8BS_STREAMK") == 0, "switch name");
    expect(std::strcmp(sk::name(sk::Mode::Heuristic), "heuristic") == 0 && std::strcmp(sk::name(sk::Mode::Force), "force") == 0,
           "mode names in the log line");
}

void off_is_upstream() {
    for (int tokens : {1, 64, 511, 512, 1024, 2048, 4096, 32768}) {
        for (int n : {128, 4096, 6144, 24576}) {
            for (int k : {128, 1024, 4096, 12288}) {
                expect(!sk::takes_shape(sk::Mode::Off, tokens, n, k, kSms), "off never takes a shape");
                expect(!sk::takes_shape(sk::Mode::Invalid, tokens, n, k, kSms), "invalid never takes a shape");
                const sk::Split s = sk::split(sk::Mode::Off, sk::wide_tiles(tokens, n), k / 128, kSms);
                expect(s.sk_units == 0 && s.dp_tiles == s.tiles, "off is data-parallel");
            }
        }
    }
}

void min_tokens() {
    // 256 tokens of the 8B's o: 64 tiles, one partial wave, 32 k-blocks -- CUTLASS would split it, the rule does not.
    expect(sk::split(sk::Mode::Heuristic, sk::wide_tiles(256, 4096), 32, kSms).sk_units > 0, "CUTLASS splits 256 x 4096");
    for (int tokens : {65, 128, 256, 300, 511}) {
        expect(!sk::takes_shape(sk::Mode::Heuristic, tokens, 4096, 4096, kSms), "below 512 tokens: upstream's kernel");
        expect(!sk::takes_shape(sk::Mode::Force, tokens, 4096, 4096, kSms), "below 512 tokens even forced");
    }
    expect(sk::kMinTokens == 512, "the threshold the docs quote");
}

void shape_guards() {
    expect(!sk::takes_shape(sk::Mode::Force, 4096, 4096, 4000, kSms), "k not a multiple of 128");
    expect(!sk::takes_shape(sk::Mode::Force, 4096, 4000, 4096, kSms), "n not a multiple of 128");
    expect(!sk::takes_shape(sk::Mode::Force, 4096, 4096, 1024, kSms), "8 k-blocks or fewer are never split");
    expect(sk::takes_shape(sk::Mode::Force, 4096, 4096, 1152, kSms), "9 k-blocks may be split");
    expect(!sk::takes_shape(sk::Mode::Force, 4096, 4096, 4096, 0), "no SM count");
    // Whole waves: 1280 tokens x 2176 rows = 10 x 17 = 170 tiles on 170 SMs.
    expect(sk::wide_tiles(1280, 2176) == 170, "170 tiles");
    expect(!sk::takes_shape(sk::Mode::Force, 1280, 2176, 4096, kSms), "whole waves stay data-parallel");
    expect(sk::wide_tiles(4097, 4096) == 33 * 32, "a partial token tile counts");
}

void heuristic_matches_t98() {
    // T98 modelled the same get_num_sk_tiles heuristic for the NVFP4 tiles; on output tiles and k-blocks the two
    // models must agree.
    for (std::int64_t tiles = 1; tiles <= 3 * kSms + 7; ++tiles) {
        for (std::int64_t kblocks : {1, 8, 9, 16, 32, 96}) {
            const bool ours = sk::split(sk::Mode::Heuristic, tiles, kblocks, kSms).sk_units > 0;
            const bool t98 = surogate_fork::nvfp4_sm120::stream_k_spreads(tiles, kblocks, kSms);
            expect(ours == t98, "heuristic split agrees with T98's stream_k_spreads");
        }
    }
}

void force_covers_heuristic() {
    for (int tokens : {512, 640, 1024, 1536, 2048, 3072, 4096, 8192, 16384}) {
        for (int n : {1024, 2048, 4096, 6144, 8192, 19456, 24576}) {
            for (int k : {2048, 2560, 4096, 9728, 12288}) {
                if (sk::takes_shape(sk::Mode::Heuristic, tokens, n, k, kSms)) {
                    expect(sk::takes_shape(sk::Mode::Force, tokens, n, k, kSms), "force splits wherever 1 does");
                    const sk::Split h = sk::split(sk::Mode::Heuristic, sk::wide_tiles(tokens, n), k / 128, kSms);
                    const sk::Split f = sk::split(sk::Mode::Force, sk::wide_tiles(tokens, n), k / 128, kSms);
                    expect(h.sk_tiles == f.sk_tiles && h.sk_units == f.sk_units, "same split where both split");
                }
            }
        }
    }
}

struct Known {
    int tokens, n, k;
    sk::Mode mode;
    int tiles, sk_tiles, sk_units, dp_tiles;
};

// What CUTLASS v4.6.1 computes on 170 SMs for the fork kernel (fork/native/bench/fp8bs-streamk/probe.cu, run with
// SM_COUNT=170 on the build's CUTLASS; dp_tiles is its dp_units): Qwen3-8B qkv (6144 x 4096), o (4096 x 4096), gate_up (24576 x 4096) and
// down (4096 x 12288) at 1024, 2048 and 4096 tokens.
constexpr Known kKnown[] = {
    {1024, 6144, 4096, sk::Mode::Heuristic, 384, 214, 170, 170},  // qkv
    {1024, 6144, 4096, sk::Mode::Force, 384, 214, 170, 170},  // qkv
    {1024, 4096, 4096, sk::Mode::Heuristic, 256, 0, 0, 256},  // o
    {1024, 4096, 4096, sk::Mode::Force, 256, 256, 170, 0},  // o
    {1024, 24576, 4096, sk::Mode::Heuristic, 1536, 176, 170, 1360},  // gate_up
    {1024, 24576, 4096, sk::Mode::Force, 1536, 176, 170, 1360},  // gate_up
    {1024, 4096, 12288, sk::Mode::Heuristic, 256, 0, 0, 256},  // down
    {1024, 4096, 12288, sk::Mode::Force, 256, 256, 170, 0},  // down
    {2048, 6144, 4096, sk::Mode::Heuristic, 768, 0, 0, 768},  // qkv
    {2048, 6144, 4096, sk::Mode::Force, 768, 258, 170, 510},  // qkv
    {2048, 4096, 4096, sk::Mode::Heuristic, 512, 172, 170, 340},  // o
    {2048, 4096, 4096, sk::Mode::Force, 512, 172, 170, 340},  // o
    {2048, 24576, 4096, sk::Mode::Heuristic, 3072, 182, 170, 2890},  // gate_up
    {2048, 24576, 4096, sk::Mode::Force, 3072, 182, 170, 2890},  // gate_up
    {2048, 4096, 12288, sk::Mode::Heuristic, 512, 172, 170, 340},  // down
    {2048, 4096, 12288, sk::Mode::Force, 512, 172, 170, 340},  // down
    {4096, 6144, 4096, sk::Mode::Heuristic, 1536, 176, 170, 1360},  // qkv
    {4096, 6144, 4096, sk::Mode::Force, 1536, 176, 170, 1360},  // qkv
    {4096, 4096, 4096, sk::Mode::Heuristic, 1024, 174, 170, 850},  // o
    {4096, 4096, 4096, sk::Mode::Force, 1024, 174, 170, 850},  // o
    {4096, 24576, 4096, sk::Mode::Heuristic, 6144, 194, 170, 5950},  // gate_up
    {4096, 24576, 4096, sk::Mode::Force, 6144, 194, 170, 5950},  // gate_up
    {4096, 4096, 12288, sk::Mode::Heuristic, 1024, 174, 170, 850},  // down
    {4096, 4096, 12288, sk::Mode::Force, 1024, 174, 170, 850},  // down
};

void qwen3_8b_known() {
    for (const Known& c : kKnown) {
        const std::int64_t tiles = sk::wide_tiles(c.tokens, c.n);
        const sk::Split s = sk::split(c.mode, tiles, c.k / 128, kSms);
        if (tiles != c.tiles || s.sk_tiles != c.sk_tiles || s.sk_units != c.sk_units ||
            (c.sk_units > 0 && s.dp_tiles != c.dp_tiles)) {
            std::printf("FAIL known T=%d n=%d k=%d mode=%s: tiles %lld/%d sk_tiles %lld/%d sk_units %lld/%d dp %lld/%d\n",
                        c.tokens, c.n, c.k, sk::name(c.mode), static_cast<long long>(tiles), c.tiles,
                        static_cast<long long>(s.sk_tiles), c.sk_tiles, static_cast<long long>(s.sk_units), c.sk_units,
                        static_cast<long long>(s.dp_tiles), c.dp_tiles);
            ++failures;
        }
    }
    expect(sizeof(kKnown) / sizeof(kKnown[0]) == 24, "4 linears x 3 widths x 2 modes");
}

void estimate() {
    // The 8B's o at 4096 tokens: 1024 tiles, 7 waves of 32 k-blocks = 224 data-parallel; stream-K 5 waves (160) and
    // 174 tiles x 32 k-blocks over 170 units (33), plus the fixup.
    const sk::Estimate e = sk::estimate(sk::Mode::Heuristic, 4096, 4096, 4096, kSms, 2.0);
    expect(e.dp == 224.0, "o at 4096: 7 waves of 32");
    expect(e.sk == 160.0 + 33.0 + 2.0, "o at 4096: 5 waves, the largest unit and the fixup");
    // gate_up at 4096 tokens: 6144 tiles = 36 waves and 24 tiles, 37 x 32 data-parallel.
    const sk::Estimate g = sk::estimate(sk::Mode::Heuristic, 4096, 24576, 4096, kSms, 2.0);
    expect(g.dp == 37.0 * 32.0, "gate_up at 4096: 37 waves");
    expect(g.sk < g.dp, "gate_up at 4096: stream-K estimated faster");
    // A shape the rule leaves alone estimates equal.
    const sk::Estimate q = sk::estimate(sk::Mode::Heuristic, 2048, 6144, 4096, kSms, 2.0);
    expect(q.sk == q.dp, "qkv at 2048: the heuristic keeps data-parallel");
    const sk::Estimate qf = sk::estimate(sk::Mode::Force, 2048, 6144, 4096, kSms, 2.0);
    expect(qf.sk < qf.dp, "qkv at 2048 forced: estimated faster");
}

struct Case {
    const char* name;
    void (*run)();
};

constexpr Case kCases[] = {
    {"switch_values", switch_values},
    {"off_is_upstream", off_is_upstream},
    {"min_tokens", min_tokens},
    {"shape_guards", shape_guards},
    {"heuristic_matches_t98", heuristic_matches_t98},
    {"force_covers_heuristic", force_covers_heuristic},
    {"qwen3_8b_known", qwen3_8b_known},
    {"estimate", estimate},
};

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--list") == 0) {
        for (const Case& c : kCases) {
            std::printf("%s\n", c.name);
        }
        return 0;
    }
    if (argc != 2) {
        std::fprintf(stderr, "usage: fp8bs_streamk_check <case>|--list\n");
        return 2;
    }
    for (const Case& c : kCases) {
        if (std::strcmp(argv[1], c.name) == 0) {
            c.run();
            if (failures == 0) {
                std::printf("PASS %s\n", c.name);
            }
            return failures == 0 ? 0 : 1;
        }
    }
    std::fprintf(stderr, "unknown case %s\n", argv[1]);
    return 2;
}
