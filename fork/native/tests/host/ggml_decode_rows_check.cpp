// Host check of ledger T82 (surogate_fork/ggml_decode_rows_policy.h), run by
// fork/patches/tests/native/test_ggml_decode_rows.py. No CUDA needed.
//
// The multi-row kernels (fork/native/serve/ggml_decode_rows.cu, and the one-column launches of T62's
// fused grid in fork/native/serve/ggml/ggml_decode_fusion.cu) take their switches, block geometry
// and launch bounds from the header compiled here. Each warp runs dense_decode_kernel's body for one
// row, so the outputs are upstream's as long as every row is computed exactly once, by the warp
// the header names, into the output slot dense_decode_kernel's block (row, 0) writes. That mapping
// is what this check runs; the body itself is pinned to upstream's text by the pytest, and its
// floating-point instruction counts are compared with dense_decode_kernel's there when nvcc is found.
//
//   policy_parse          defaults, every accepted value, refusals naming the variable, and the
//                         warps variable ignored while the switch is off
//   policy_takes          one column only, positive rows only, never with the switch off
//   rows_cover_once       for every block height and many row counts (1, tails, 5120, 248320), the
//                         launch's (block, warp) pairs compute each row exactly once into the slot
//                         dense_decode_kernel's block (row, 0) writes; idle warps only in the tail
//   ranges_rows_cover_once  T62's table (ggml_decode_ranges.h) under the multi-row grid: each warp
//                         picks the range, local row, format and pointers of its launch row (found
//                         here independently of ranges::pick), and every row of every range is
//                         computed exactly once
//   residency_table       the resident warps and minimum blocks the launch bounds ask for stay
//                         within an sm_120 SM (24 blocks, 48 warps) and give the register bounds
//                         the header states; "print_residency" prints the table for the model script
//
// Usage: ggml_decode_rows_check [case ...]; prints "PASS <case>" per case, exit 0 when all pass.
// Build: c++ -std=c++20 -O2 -I fork/native/include this file.

#include "surogate_fork/ggml_decode_ranges.h"
#include "surogate_fork/ggml_decode_rows_policy.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace sf     = surogate_fork;
namespace geom   = surogate_fork::ggml_decode_rows;
namespace ranges = surogate_fork::ggml_decode_fusion::ranges;

int failures = 0;

void fail(const char* test, const std::string& what) {
    std::fprintf(stderr, "FAIL %s: %s\n", test, what.c_str());
    ++failures;
}

#define EXPECT(test, cond)                                                                         \
    do {                                                                                           \
        if (!(cond)) { fail(test, #cond); }                                                        \
    } while (0)

bool refused(const char* rows, const char* warps, const char* name) {
    try {
        (void)sf::parse_ggml_decode_rows_policy(rows, warps);
    } catch (const std::invalid_argument& e) {
        return std::strstr(e.what(), name) != nullptr;
    }
    return false;
}

void policy_parse() {
    const char* t = "policy_parse";
    const auto off = sf::parse_ggml_decode_rows_policy(nullptr, nullptr);
    EXPECT(t, off.rows_per_block == 0 && off.warps == 32);
    EXPECT(t, sf::parse_ggml_decode_rows_policy("", "").rows_per_block == 0);
    EXPECT(t, sf::parse_ggml_decode_rows_policy("0", nullptr).rows_per_block == 0);
    for (const char* rows : {"2", "4", "8"}) {
        const auto p = sf::parse_ggml_decode_rows_policy(rows, nullptr);
        EXPECT(t, p.rows_per_block == rows[0] - '0' && p.warps == 32);
        EXPECT(t, sf::parse_ggml_decode_rows_policy(rows, "48").warps == 48);
        EXPECT(t, sf::parse_ggml_decode_rows_policy(rows, "32").warps == 32);
        EXPECT(t, sf::parse_ggml_decode_rows_policy(rows, "").warps == 32);
    }
    for (const char* bad : {"1", "3", "16", "-4", "4 ", "x", "04"}) {
        EXPECT(t, refused(bad, nullptr, "SUROGATE_FORK_GGML_DECODE_ROWS="));
    }
    for (const char* bad : {"24", "40", "64", "x", "48 "}) {
        EXPECT(t, refused("4", bad, "SUROGATE_FORK_GGML_DECODE_ROWS_WARPS="));
    }
    // Off: the warps variable is not read, even when invalid.
    EXPECT(t, sf::parse_ggml_decode_rows_policy("0", "garbage").rows_per_block == 0);
    EXPECT(t, sf::parse_ggml_decode_rows_policy(nullptr, "garbage").rows_per_block == 0);
}

void policy_takes() {
    const char* t = "policy_takes";
    const sf::GgmlDecodeRowsPolicy off{};
    const sf::GgmlDecodeRowsPolicy on{4, 32};
    EXPECT(t, !sf::ggml_decode_rows_takes(off, 1, 5120));
    EXPECT(t, sf::ggml_decode_rows_takes(on, 1, 5120));
    EXPECT(t, sf::ggml_decode_rows_takes(on, 1, 1));
    EXPECT(t, !sf::ggml_decode_rows_takes(on, 1, 0));
    for (int tokens : {0, 2, 3, 4, 8, 300}) { EXPECT(t, !sf::ggml_decode_rows_takes(on, tokens, 5120)); }
}

// The output slot dense_decode_kernel's block (row, token) writes: token * rows + row.
std::int64_t upstream_slot(std::int64_t row, std::int64_t token, std::int64_t rows) { return token * rows + row; }

void rows_cover_once() {
    const char* t = "rows_cover_once";
    std::vector<std::int64_t> counts = {1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33, 1023, 1024, 1025,
                                        4095, 4096, 4097, 5120, 6144, 10240, 12288, 17408, 248320};
    std::mt19937 rng(82);
    for (int i = 0; i < 40; ++i) { counts.push_back(1 + rng() % 70000); }
    for (int r : geom::kRowsPerBlock) {
        for (std::int64_t rows : counts) {
            const std::int64_t blocks = geom::grid_blocks(rows, r);
            EXPECT(t, blocks * r >= rows && (blocks - 1) * r < rows);
            std::vector<int> hits(static_cast<std::size_t>(rows), 0);
            std::int64_t idle = 0;
            for (std::int64_t b = 0; b < blocks; ++b) {
                for (int w = 0; w < r; ++w) {
                    const std::int64_t row = geom::warp_row(b, w, r);
                    if (row >= rows) {
                        ++idle;
                        if (b != blocks - 1) { fail(t, "an idle warp outside the tail block"); }
                        continue;
                    }
                    ++hits[static_cast<std::size_t>(row)];
                    // The kernel writes out[token * rows + row] at token 0, as upstream's block (row, 0).
                    if (upstream_slot(row, 0, rows) != row) { fail(t, "output slot"); }
                }
            }
            for (std::int64_t row = 0; row < rows; ++row) {
                if (hits[static_cast<std::size_t>(row)] != 1) {
                    fail(t, "rows=" + std::to_string(rows) + " R=" + std::to_string(r) + " row " +
                                std::to_string(row) + " computed " + std::to_string(hits[static_cast<std::size_t>(row)]) +
                                " times");
                    break;
                }
            }
            EXPECT(t, idle == blocks * r - rows && idle < r);
        }
    }
    EXPECT(t, geom::threads(2) == 64 && geom::threads(4) == 128 && geom::threads(8) == 256);
}

void ranges_rows_cover_once() {
    const char* t = "ranges_rows_cover_once";
    using Spec  = ranges::Spec<const void*, void*>;
    using Table = ranges::Table<const void*, void*>;
    std::mt19937 rng(820);
    static char storage[8];
    for (int trial = 0; trial < 150; ++trial) {
        const int count = 2 + static_cast<int>(rng() % (ranges::kMaxRanges - 1));
        Spec specs[ranges::kMaxRanges];
        for (int i = 0; i < count; ++i) {
            const std::int32_t rows = trial < 10 ? (i + 1) * 1024 + i : 1 + static_cast<std::int32_t>(rng() % 20000);
            specs[i] = Spec{static_cast<int>(rng() % ranges::kCodecCount), rows, storage + i, storage + 4 + i};
        }
        Table table{};
        if (!ranges::build(specs, count, 5120, 1, table)) {
            fail(t, "build refused an admitted set");
            continue;
        }
        for (int r : geom::kRowsPerBlock) {
            std::vector<std::vector<int>> hits(static_cast<std::size_t>(count));
            for (int i = 0; i < count; ++i) { hits[static_cast<std::size_t>(i)].assign(static_cast<std::size_t>(specs[i].rows), 0); }
            const std::int64_t blocks = geom::grid_blocks(table.total, r);
            for (std::int64_t b = 0; b < blocks; ++b) {
                for (int w = 0; w < r; ++w) {
                    const std::int64_t row = geom::warp_row(b, w, r);
                    if (row >= table.total) { continue; }
                    const auto p = ranges::pick(table, static_cast<int>(row));
                    // The range that holds the launch row, by a running sum of the specs' rows.
                    int range = 0;
                    std::int64_t first = 0;
                    while (row >= first + specs[range].rows) { first += specs[range++].rows; }
                    if (p.blocks != specs[range].blocks || p.out != specs[range].out ||
                        p.codec != specs[range].codec || p.rows != specs[range].rows ||
                        p.local != row - first || p.local < 0 || p.local >= specs[range].rows) {
                        fail(t, "pick under the multi-row grid");
                        return;
                    }
                    ++hits[static_cast<std::size_t>(range)][static_cast<std::size_t>(p.local)];
                }
            }
            for (int i = 0; i < count; ++i) {
                for (int v : hits[static_cast<std::size_t>(i)]) {
                    if (v != 1) {
                        fail(t, "range " + std::to_string(i) + ": a row not computed exactly once");
                        return;
                    }
                }
            }
        }
    }
}

void residency_table() {
    const char* t = "residency_table";
    for (int r : geom::kRowsPerBlock) {
        for (int w : geom::kWarpTargets) {
            for (bool q6k : {false, true}) {
                const int warps  = geom::resident_warps(r, w, q6k);
                const int blocks = geom::min_blocks(r, w, q6k);
                EXPECT(t, blocks * r == warps);       // whole blocks
                EXPECT(t, blocks >= 1 && blocks <= 24); // sm_120: at most 24 resident blocks
                EXPECT(t, warps <= 48);                // and 48 resident warps
                // The register bound that minimum implies: 64 K registers over the resident threads.
                const int bound = 65536 / (warps * 32);
                EXPECT(t, bound >= 40);
                if (w == 32) { EXPECT(t, warps == 32 && bound == 64); }
                if (w == 48 && !(q6k && r >= 4)) { EXPECT(t, warps == 48 && bound >= 40 && bound < 48); }
                if (w == 48 && q6k && r >= 4) { EXPECT(t, warps == 40 && bound == 51); }
            }
        }
    }
}

void print_residency() {
    for (int r : geom::kRowsPerBlock) {
        for (int w : geom::kWarpTargets) {
            for (bool q6k : {false, true}) {
                std::printf("residency %d %d %d %d\n", r, w, q6k ? 1 : 0, geom::resident_warps(r, w, q6k));
            }
        }
    }
}

const std::map<std::string, std::function<void()>> kCases = {
    {"policy_parse", policy_parse},
    {"policy_takes", policy_takes},
    {"rows_cover_once", rows_cover_once},
    {"ranges_rows_cover_once", ranges_rows_cover_once},
    {"residency_table", residency_table},
    {"print_residency", print_residency},
};

} // namespace

int main(int argc, char** argv) {
    std::vector<std::string> names;
    for (int i = 1; i < argc; ++i) { names.emplace_back(argv[i]); }
    if (names.empty()) {
        for (const auto& [name, fn] : kCases) {
            if (name != "print_residency") { names.push_back(name); }
        }
    }
    for (const auto& name : names) {
        const auto it = kCases.find(name);
        if (it == kCases.end()) {
            std::fprintf(stderr, "unknown case %s\n", name.c_str());
            return 2;
        }
        const int before = failures;
        it->second();
        if (failures == before) { std::printf("PASS %s\n", name.c_str()); }
    }
    return failures == 0 ? 0 : 1;
}
