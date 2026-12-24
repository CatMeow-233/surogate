// Host check of ledger T98's CUDA-free table (surogate_fork/nvfp4_sm120_tile_rule.h), the header that
// nvfp4_cutlass_tile_for compiles through surogate_fork/nvfp4_sm120_tile_rule_device.h: the switch values, the
// token band, the CTA counts, CUTLASS's stream-K heuristic as the header models it, the derivation on the
// Qwen3.5-9B and Gemma 3 12B shapes, table255's 64-255 band on the Qwen3-8B, 9B and 27B shapes, and the measured
// rows. Run by
// fork/patches/tests/native/test_nvfp4_sm120_table.py, once against the checked-in rows (empty) and once against a
// fixture the Python tool writes (-DSUROGATE_FORK_NVFP4_SM120_TILE_ROWS=...); `grid` answers "ROWS K TOKENS SM LAST"
// lines from stdin (LAST is the band's last token count, 63 or 255) so the test can compare the header with the
// tool's Python copy of the derivation.

#include "surogate_fork/nvfp4_sm120_tile_rule.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace t = surogate_fork::nvfp4_sm120;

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
    expect(t::parse_rule(nullptr) == t::Rule::Rows, "unset is the rows rule");
    expect(t::parse_rule("") == t::Rule::Rows && t::parse_rule("rows") == t::Rule::Rows, "empty and rows");
    for (const char* bad : {"TABLE", "table ", "1", "on", "table256", "table63", "255", "Table255"}) {
        expect(t::parse_rule(bad) == t::Rule::Invalid, "any other value is refused");
    }
    expect(t::parse_rule("table") == t::Rule::Table, "table");
    expect(t::parse_rule("table255") == t::Rule::Table255, "table255");
    expect(t::max_tokens(t::Rule::Table) == 63 && t::max_tokens(t::Rule::Table255) == 255, "the two bands");
    expect(t::max_tokens(t::Rule::Rows) == 0 && t::max_tokens(t::Rule::Invalid) == 0, "no band");
    expect(std::strcmp(t::kSwitch, "SUROGATE_SERVE_NVFP4_SM120_RULE") == 0, "switch name");
}

void token_band() {
    for (int tokens : {-1, 0, 1, 64, 65, 128, 2048}) {
        expect(t::table_tile(4096, 4096, tokens, kSms) == t::kNoChoice, "outside 2..63 the caller's rule stands");
        expect(t::table_tile(4096, 4096, tokens, kSms, t::kMaxTokens) == t::kNoChoice, "table's band is 2..63");
    }
    for (int tokens = 2; tokens <= 63; ++tokens) {
        expect(t::table_tile(4096, 4096, tokens, kSms) != t::kNoChoice, "2..63 answer for a 4096-row weight");
    }
    for (int rows : {128, 1024, 2048, 3840, 3968}) {
        expect(t::derived_tile(rows, 4096, 8, kSms) == t::kNoChoice, "below 4096 rows cuBLASLt stays");
    }
    expect(t::derived_tile(4096, 4096, 8, 0) == t::kNoChoice, "no SM count, no answer");
}

void ctas() {
    for (int tokens : {1, 2, 63}) {
        expect(t::ctas(t::k128swap, 4096, tokens) == 32 && t::ctas(t::k128, 4096, tokens) == 32 &&
                   t::ctas(t::k256, 4096, tokens) == 32,
               "a 4096-row weight is 32 row tiles of 128");
        expect(t::ctas(t::k256swap, 4096, tokens) == 16, "the 256 swap tile halves them (gb10_tile's mid-size choice)");
        expect(t::ctas(t::k128sk, 24576, tokens) == 192 && t::ctas(t::k128swap, 4224, tokens) == 33, "rounding up");
    }
    expect(t::busy(32, kSms) == 32.0 / 170.0 && t::busy(340, kSms) == 1.0 && t::busy(0, kSms) == 0.0, "busy share");
}

void ctas_token_tiles() {
    // From 129 tokens a 128-token tile has two token tiles; the 256 tiles (1, 2) keep one up to 256.
    for (int tile : {t::k128, t::k128sk, t::k128swap}) {
        expect(t::ctas(tile, 6144, 128) == 48 && t::ctas(tile, 6144, 129) == 96 && t::ctas(tile, 6144, 255) == 96 &&
                   t::ctas(tile, 6144, 256) == 96 && t::ctas(tile, 6144, 257) == 144,
               "128-token tiles: ceil(tokens / 128)");
    }
    for (int tile : {t::k256, t::k256sk}) {
        expect(t::ctas(tile, 6144, 255) == 48 && t::ctas(tile, 6144, 256) == 48 && t::ctas(tile, 6144, 257) == 96,
               "256-token tiles: ceil(tokens / 256)");
    }
    expect(t::ctas(t::k256swap, 6144, 128) == 24 && t::ctas(t::k256swap, 6144, 129) == 48,
           "the 256 swap tile: 256 weight rows, 128 tokens");
    expect(t::ctas(t::k128sk, 24576, 192) == 384 && t::ctas(t::k128swap, 4096, 160) == 64, "the 8B's gate/up and o");
}

void stream_k_heuristic() {
    // CUTLASS v4.6.1 get_num_sk_tiles, heuristic decomposition (what tiles 2 and 3 run): stream-K only when the
    // last wave is less than half full and a tile has more than 8 k-blocks.
    expect(t::stream_k_spreads(32, 32, kSms), "32 tiles of 32 k-blocks spread");
    expect(!t::stream_k_spreads(96, 32, kSms), "96 of 170: the last wave is more than half full, data-parallel");
    expect(t::stream_k_spreads(84, 32, kSms) && !t::stream_k_spreads(85, 32, kSms), "the half-wave boundary");
    expect(t::stream_k_spreads(192, 32, kSms), "192 tiles: a 22-tile tail");
    expect(!t::stream_k_spreads(32, 8, kSms) && t::stream_k_spreads(32, 9, kSms), "more than 8 k-blocks");
    expect(!t::stream_k_spreads(340, 32, kSms), "whole waves");
    expect(!t::stream_k_spreads(0, 32, kSms) && !t::stream_k_spreads(32, 32, 0), "degenerate");
}

struct Shape {
    int rows, k, tile;
    const char* what;
};

void wide_band() {
    // table255 at 64-255 tokens. Qwen3-8B (hidden 4096: qkv 6144 if fused, o and q 4096, k and v 1024, gate|up
    // 24576, down 4096 x 12288), Qwen3.5-9B segments and a 5120-wide weight. At 64-128 tokens one token tile, so
    // the derivation is the one below 64; at 129-255 two token tiles.
    struct Band {
        int rows, k, tile_128, tile_255;
        const char* what;
    };
    const Band bands[] = {
        {6144, 4096, t::k128sk, t::k128swap, "8B qkv: 48 tiles spread; 96 tiles fill more than half a wave"},
        {4096, 4096, t::k128sk, t::k128sk, "8B o and q: 32, then 64 tiles"},
        {24576, 4096, t::k128sk, t::k128sk, "8B gate|up: 192 (22-tile tail), then 384 (44-tile tail)"},
        {4096, 12288, t::k128sk, t::k128sk, "8B down: 32, then 64 tiles of 96 k-blocks"},
        {12288, 4096, t::k128swap, t::k128sk, "96 tiles data-parallel; 192 tiles (22-tile tail) spread"},
        {8192, 4096, t::k128sk, t::k128swap, "9B GDN qkv: 64 tiles; 128 tiles are more than half a wave"},
        {10240, 5120, t::k128sk, t::k128swap, "a 10240 x 5120 weight: 80 tiles spread; 160 tiles fill 94% of a wave"},
        {1024, 4096, t::kNoChoice, t::kNoChoice, "k and v: under 4096 rows, cuBLASLt stays"},
        {21760, 4096, t::k128swap, t::k128swap, "170 then 340 tiles: whole waves"},
    };
    for (const Band& b : bands) {
        for (int tokens : {64, 96, 127, 128}) {
            expect(t::table_tile(b.rows, b.k, tokens, kSms, t::kMaxTokensWide) == b.tile_128, b.what);
            expect(t::table_tile(b.rows, b.k, tokens, kSms) == t::kNoChoice, "table (2..63) does not answer");
        }
        for (int tokens : {129, 160, 192, 255}) {
            expect(t::table_tile(b.rows, b.k, tokens, kSms, t::kMaxTokensWide) == b.tile_255, b.what);
        }
        for (int tokens : {2, 17, 63}) {
            expect(t::table_tile(b.rows, b.k, tokens, kSms, t::kMaxTokensWide) ==
                       t::table_tile(b.rows, b.k, tokens, kSms, t::kMaxTokens),
                   "below 64 the two bands agree");
        }
        for (int tokens : {256, 257, 512, 2048}) {
            expect(t::table_tile(b.rows, b.k, tokens, kSms, t::kMaxTokensWide) == t::kNoChoice,
                   "256 and more tokens: the rows rule");
        }
    }
    expect(t::derived_tile(4096, 4096, 64, kSms, 256) == t::kNoChoice &&
               t::table_tile(4096, 4096, 64, kSms, 256) == t::kNoChoice,
           "no band past 255");
}

void streamk_workspace_bound() {
    // Every split the table can pick fits the 64 MiB per-thread arena (w4fp4_cutlass_gemm.cu's
    // kStreamKWorkspaceBytes): at most the stream-K tiles' 128 x 128 FP32 partials, and the heuristic leaves fewer
    // than two waves of them.
    constexpr std::int64_t kArena = std::int64_t{64} << 20;
    constexpr std::int64_t kPartial = t::kTileRows * t::kTileRows * 4;
    std::int64_t worst = 0;
    for (std::int64_t rows = 4096; rows <= 65536; rows += 128) {
        for (std::int64_t tokens = 2; tokens <= t::kMaxTokensWide; ++tokens) {
            if (t::derived_tile(rows, 4096, tokens, kSms, t::kMaxTokensWide) != t::k128sk) {
                continue;
            }
            const std::int64_t tiles = t::ctas(t::k128sk, rows, tokens);
            const std::int64_t full_waves = tiles / kSms;
            const std::int64_t dp_waves = full_waves > 1 ? full_waves - 1 : 0;
            const std::int64_t sk_tiles = tiles - dp_waves * kSms;
            worst = sk_tiles > worst ? sk_tiles : worst;
        }
    }
    expect(worst > 0 && worst < 2 * kSms, "fewer than two waves of stream-K tiles");
    expect(worst * kPartial <= kArena, "the partials fit the 64 MiB arena");
}

void derivation() {
    // Qwen3.5-9B (hidden 4096) and Gemma 3 12B (hidden 3840) projections the generic W4A4 route serves at 2-63
    // tokens; the rows rule takes the 256 tile for every one of 4096 rows or more.
    const Shape shapes[] = {
        {4096, 4096, t::k128sk, "9B o, the q, gate and z segments: 32 tiles, stream-K over 170 SMs"},
        {4096, 12288, t::k128sk, "9B down: 32 tiles of 96 k-blocks"},
        {10240,
         4096,
         t::k128sk,
         "80 tiles, 47% busy (a 10240-row weight; 9B's q|k|gate|v parent is called per segment)"},
        {12288, 4096, t::k128swap, "96 tiles, stream-K stays data-parallel (not a 9B call: qkv|z runs per segment)"},
        {24576, 4096, t::k128sk, "9B gate/up: 192 tiles"},
        {8192, 4096, t::k128sk, "9B GDN qkv segment: 64 tiles"},
        {1024, 4096, t::kNoChoice, "9B k and v segments: under 4096 rows, the rows rule keeps cuBLASLt"},
        {4096, 3840, t::k128sk, "Gemma 3 12B q"},
        {30720, 3840, t::k128sk, "Gemma 3 12B gate/up: 240 tiles"},
        {21760, 4096, t::k128swap, "170 tiles fill a wave: data-parallel"},
        {43520, 4096, t::k128swap, "340 tiles"},
        {4096, 1024, t::k128swap, "8 k-blocks: no split, data-parallel"},
    };
    for (const Shape& s : shapes) {
        for (int tokens : {2, 7, 16, 63}) {
            expect(t::derived_tile(s.rows, s.k, tokens, kSms) == s.tile, s.what);
            if (t::measured_tile(s.rows, s.k, tokens) == t::kNoChoice) {
                expect(t::table_tile(s.rows, s.k, tokens, kSms) == s.tile, "no measured row: the derivation");
            }
        }
    }
    // Another SM count derives for its own card (and ignores rows measured on 170 SMs).
    expect(t::derived_tile(12288, 4096, 8, 188) == t::k128swap, "96 of 188 SMs: still over half a wave");
    expect(t::derived_tile(10240, 4096, 8, 188) == t::k128sk, "80 of 188 SMs: under half a wave");
    expect(t::derived_tile(4096, 4096, 8, 48) == t::k128swap, "GB10's 48 SMs: 32 tiles fill 67%, data-parallel");
}

void measured_rows_empty() {
    expect(t::kMeasuredRows[0].rows == 0 && t::kMeasuredRows[0].tile == t::kNoChoice,
           "the checked-in table has no measured row yet");
    expect(t::measured_tile(4096, 4096, 8) == t::kNoChoice, "nothing measured");
}

void measured_rows_fixture() {
    // The fixture the test writes with fork/tools/nvfp4_sm120_table.py from tests/data/nvfp4_route_bench.txt:
    // 4096 x 4096 takes cuBLASLt from 2 to 7 tokens and 128sk from 8 to 63; 3840 x 4096 takes 128swap from 16.
    expect(t::kMeasuredRows[0].rows != 0, "fixture rows present");
    expect(t::table_tile(4096, 4096, 2, kSms) == t::kCublasLt && t::table_tile(4096, 4096, 7, kSms) == t::kCublasLt,
           "a measured cuBLASLt band");
    expect(t::table_tile(4096, 4096, 8, kSms) == t::k128sk && t::table_tile(4096, 4096, 63, kSms) == t::k128sk,
           "a measured stream-K band");
    expect(t::table_tile(3840, 4096, 2, kSms) == t::kCublasLt && t::table_tile(3840, 4096, 16, kSms) == t::k128swap,
           "a measured row below 4096 rows overrides cuBLASLt");
    expect(t::table_tile(4096, 4096, 8, 188) == t::k128sk && t::table_tile(4096, 4096, 2, 188) == t::k128sk,
           "rows measured on 170 SMs do not apply to 188");
    expect(t::table_tile(4096, 4096, 64, kSms) == t::kNoChoice, "the band still ends at 63");
    // The fixture's 64, 128 and 192 widths give rows for 64..255, which only table255 reads.
    expect(t::table_tile(4096, 4096, 64, kSms, t::kMaxTokensWide) == t::k128sk &&
               t::table_tile(4096, 4096, 255, kSms, t::kMaxTokensWide) == t::k128sk,
           "a measured 64-255 stream-K band");
    expect(t::table_tile(3840, 4096, 100, kSms, t::kMaxTokensWide) == t::k128swap &&
               t::table_tile(3840, 4096, 100, kSms) == t::kNoChoice,
           "a measured 64-255 row below 4096 rows, under table255 only");
    expect(t::table_tile(4096, 4096, 256, kSms, t::kMaxTokensWide) == t::kNoChoice, "the wide band ends at 255");
    expect(t::table_tile(24576, 4096, 8, kSms) == t::k128sk, "an unmeasured shape keeps the derivation");
}

struct Case {
    const char* name;
    void (*run)();
};

constexpr Case kCases[] = {
    {"switch_values", switch_values},
    {"token_band", token_band},
    {"ctas", ctas},
    {"ctas_token_tiles", ctas_token_tiles},
    {"stream_k_heuristic", stream_k_heuristic},
    {"derivation", derivation},
    {"wide_band", wide_band},
    {"streamk_workspace_bound", streamk_workspace_bound},
    {"measured_rows_empty", measured_rows_empty},
    {"measured_rows_fixture", measured_rows_fixture},
};

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--list") == 0) {
        for (const Case& c : kCases) {
            std::printf("%s\n", c.name);
        }
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "grid") == 0) {
        // Lines "ROWS K TOKENS SM LAST" on stdin, one table answer per line on stdout.
        long long rows = 0, k = 0, tokens = 0, sms = 0, last = 0;
        while (std::scanf("%lld %lld %lld %lld %lld", &rows, &k, &tokens, &sms, &last) == 5) {
            std::printf("%d\n", t::table_tile(rows, k, tokens, sms, last));
        }
        return 0;
    }
    if (argc != 2) {
        std::fprintf(stderr, "usage: nvfp4_sm120_tile_rule_check <case>|--list|grid\n");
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
