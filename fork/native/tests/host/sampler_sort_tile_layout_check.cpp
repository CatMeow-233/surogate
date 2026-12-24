// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host check of the sampler workspace layout with the sort tile (ledger T148), built and run by
// fork/patches/tests/native/test_sampler_sort_tile.py together with csrc/src/serve/core/{layout,tensor,dtype}.cpp.
//
// make_sampling_workspace_layout (csrc/src/serve/ops/common/sampling_workspace.h, as it stands) is built for every
// vocabulary, column count and tile below with upstream's call (no sort columns) and with the fork's
// (sort_columns_for(tile, columns), surogate_fork/sampler_sort_tile.h). The expected sizes come from an independent
// formula, not from the builder: each sort array is V x min(columns, tile) x 8 B rounded up to 256 B, every other
// region keeps upstream's size, every region stays 256-B aligned, and the total (the row stride speculative
// acceptance replicates per batch row) stays a multiple of 256. Layouts of at most 16 columns, the widest
// speculative verify width, must be byte for byte upstream's for every tile.
//
// Output: "PASS <name> <detail>" / "FAIL <name> <detail>", "MEASURED" lines, "DONE <passed>/<total>".

#include "ops/common/sampling_workspace.h"
#include "surogate_fork/sampler_sort_tile.h"

#include <cstdio>
#include <string>
#include <vector>

namespace so = sinfer::ops;
namespace st = surogate_fork::sort_tile;

static int g_checks = 0, g_passed = 0;
static void report(const char* name, bool ok, const std::string& detail) {
    ++g_checks;
    g_passed += ok ? 1 : 0;
    std::printf("%s %s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
}

static std::size_t align256(std::size_t x) { return (x + 255) & ~std::size_t(255); }

static std::vector<const sinfer::TensorRegion*> regions(const so::SamplingWorkspaceLayout& l) {
    return {&l.sort_keys_a, &l.sort_keys_b, &l.partial_keys, &l.dist_idx, &l.dist_prob, &l.dist_support, &l.group_done,
            &l.speculative_finalize_count};
}

int main() {
    const int domains[] = {200, 1000, 1024, 1025, 4097, 32768, 128256, 151669, 151936, 248077, 248320, 262144};
    const int tiles[]   = {16, 32, 64};
    std::vector<int> columns;
    for (int c = 1; c <= 20; ++c) columns.push_back(c);
    for (int c : {31, 32, 33, 40, 63, 64, 65, 100, 127, 128, 129, 192, 256}) columns.push_back(c);

    int failures = 0, layouts = 0;
    std::string first;
    int speculative_failures = 0;
    for (int v : domains) {
        for (int c : columns) {
            const auto off = so::make_sampling_workspace_layout(v, c);
            for (int t : tiles) {
                const int sort_cols = st::sort_columns_for(t, c);
                const auto on       = so::make_sampling_workspace_layout(v, c, sort_cols);
                ++layouts;
                std::string why;
                const bool keyed = v > so::kSamplerSortTile;
                const std::size_t want_sort = keyed ? std::size_t(v) * std::size_t(c < t ? c : t) * 8 : 0;
                if (on.sort_keys_a.region.bytes != want_sort || on.sort_keys_b.region.bytes != want_sort) {
                    why += " sort-bytes";
                }
                const auto ro = regions(off), rn = regions(on);
                for (std::size_t i = 2; i < ro.size(); ++i) {
                    if (ro[i]->region.bytes != rn[i]->region.bytes) { why += " region" + std::to_string(i); }
                }
                for (const auto* r : rn) {
                    if (r->region.bytes && r->region.offset % 256 != 0) { why += " unaligned"; }
                }
                if (on.bytes % 256 != 0) { why += " stride"; }
                if (on.multiblock != off.multiblock || on.partial_stride != off.partial_stride) { why += " route"; }
                // The total: upstream's less the two sort arrays' difference (each rounded to 256 B, the next region
                // starts 256-aligned).
                std::size_t want_total = off.bytes;
                if (keyed) {
                    want_total -= 2 * (align256(std::size_t(v) * c * 8) - align256(want_sort));
                }
                if (on.bytes != want_total) { why += " total"; }
                if (c <= st::kMinimumTile) {
                    bool same = on.bytes == off.bytes;
                    for (std::size_t i = 0; i < ro.size(); ++i) {
                        same = same && ro[i]->region.offset == rn[i]->region.offset &&
                               ro[i]->region.bytes == rn[i]->region.bytes;
                    }
                    if (!same) {
                        why += " speculative";
                        ++speculative_failures;
                    }
                }
                if (!why.empty()) {
                    ++failures;
                    if (first.empty()) {
                        first = "V=" + std::to_string(v) + " c=" + std::to_string(c) + " T=" + std::to_string(t) + why;
                    }
                }
            }
        }
    }
    report("layout_books_the_tile_and_keeps_the_rest", failures == 0,
           std::to_string(layouts) + " layouts, " + std::to_string(failures) + " wrong" +
               (first.empty() ? "" : ", first: " + first));
    report("speculative_widths_keep_upstreams_layout", speculative_failures == 0,
           std::to_string(speculative_failures) + " layouts of <= 16 columns differ");

    // The switch: unset is off, 16/32/64 are tiles, everything else is refused.
    bool parse_ok = st::parse(nullptr) == 0 && st::parse("16") == 16 && st::parse("32") == 32 && st::parse("64") == 64;
    for (const char* bad : {"", "0", "1", "8", "15", "17", "128", "16 ", " 16", "016", "x", "-16", "1e1"}) {
        try {
            (void)st::parse(bad);
            parse_ok = false;
        } catch (const std::invalid_argument& e) {
            parse_ok = parse_ok && std::string(e.what()).find(st::kSwitch) != std::string::npos;
        }
    }
    report("switch_values", parse_ok, "unset off; 16, 32, 64; others throw naming the switch");

    for (int v : {151669, 248077, 262144}) {
        for (int t : tiles) {
            const auto off = so::make_sampling_workspace_layout(v, 128);
            const auto on  = so::make_sampling_workspace_layout(v, 128, st::sort_columns_for(t, 128));
            std::printf("MEASURED layout V=%d columns=128 T=%d upstream=%zu tiled=%zu saved_mib=%.1f\n", v, t, off.bytes,
                        on.bytes, double(off.bytes - on.bytes) / (1024.0 * 1024.0));
        }
    }
    std::printf("DONE %d/%d\n", g_passed, g_checks);
    return g_passed == g_checks ? 0 : 1;
}
