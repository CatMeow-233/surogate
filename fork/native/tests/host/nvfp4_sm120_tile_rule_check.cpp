// Host check of ledger T98's CUDA-free table (surogate_fork/nvfp4_sm120_tile_rule.h), the header that
// nvfp4_cutlass_tile_for compiles through surogate_fork/nvfp4_sm120_tile_rule_device.h: the switch values, the
// token band, the CTA counts, CUTLASS's stream-K heuristic as the header models it, the derivation on the
// Qwen3.5-9B and Gemma 3 12B shapes, and the measured rows. Run by
// fork/patches/tests/native/test_nvfp4_sm120_table.py, once against the checked-in rows (empty) and once against a
// fixture the Python tool writes (-DSUROGATE_FORK_NVFP4_SM120_TILE_ROWS=...); `grid` answers "ROWS K TOKENS SM"
// lines from stdin so the test can compare the header with the tool's Python copy of the derivation.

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
    for (const char* rows : {"", "rows", "TABLE", "table ", "1", "on"}) {
        expect(t::parse_rule(rows) == t::Rule::Rows, "anything but table keeps the rows rule");
    }
    expect(t::parse_rule("table") == t::Rule::Table, "table");
    expect(std::strcmp(t::kSwitch, "SUROGATE_SERVE_NVFP4_SM120_RULE") == 0, "switch name");
}

void token_band() {
    for (int tokens : {-1, 0, 1, 64, 65, 128, 2048}) {
        expect(t::table_tile(4096, 4096, tokens, kSms) == t::kNoChoice, "outside 2..63 the caller's rule stands");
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
    expect(t::ctas(t::k128swap, 4096) == 32 && t::ctas(t::k128, 4096) == 32 && t::ctas(t::k256, 4096) == 32,
           "a 4096-row weight is 32 row tiles of 128");
    expect(t::ctas(t::k256swap, 4096) == 16, "the 256 swap tile halves them (gb10_tile's mid-size choice)");
    expect(t::ctas(t::k128sk, 24576) == 192 && t::ctas(t::k128swap, 4224) == 33, "rounding up");
    expect(t::busy(32, kSms) == 32.0 / 170.0 && t::busy(340, kSms) == 1.0 && t::busy(0, kSms) == 0.0, "busy share");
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
    {"stream_k_heuristic", stream_k_heuristic},
    {"derivation", derivation},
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
        // Lines "ROWS K TOKENS SM" on stdin, one table answer per line on stdout.
        long long rows = 0, k = 0, tokens = 0, sms = 0;
        while (std::scanf("%lld %lld %lld %lld", &rows, &k, &tokens, &sms) == 4) {
            std::printf("%d\n", t::table_tile(rows, k, tokens, sms));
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
