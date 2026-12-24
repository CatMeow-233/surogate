// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host check of the speculative acceptance workspace with the sort tile (ledger T148), built and run by
// fork/patches/tests/native/test_sampler_sort_tile.py together with csrc/src/serve/core/{layout,tensor,dtype}.cpp.
//
// The test cuts three definitions out of the sources as they stand and writes them to
// sampler_sort_tile_speculative_extract.inc: sampling_workspace_exact_bytes (ops/launcher/sampling.cu),
// sampling_workspace_capacity_bytes (ops/wrapper/sampling.cpp) and
// speculative_accept_greedy_drafts_workspace_capacity_bytes (ops/wrapper/speculative_round.cpp).
//
// speculative_accept_greedy_drafts_launch (ops/launcher/speculative_round.cu) binds
// make_sampling_workspace_layout(V, draft_count + 1) per batch row, untiled, and uses its bytes as the row stride of
// the sort. The capacity must therefore book at least that stride for every draft count, whatever the switch says,
// and exactly upstream's stride (the untiled layout plus T127's and T128's regions). The ordinary sample() path must
// stay tiled, before and after a speculative capacity call. Run once per switch value (the switch is read once per
// process).
//
// Output: "PASS <name> <detail>" / "FAIL <name> <detail>", "DONE <passed>/<total>".

#include "api/ops/sampling.h"
#include "ops/common/sampling_workspace.h"
#include "surogate_fork/sampler_bounded.h"
#include "surogate_fork/sampler_sort_tile.h"
#include "surogate_fork/sampler_split_row.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

namespace sinfer::ops {
namespace detail {
std::size_t sampling_workspace_exact_bytes(std::int32_t token_domain, std::int32_t columns);
}
std::size_t sampling_workspace_capacity_bytes(std::int32_t token_domain, std::int32_t min_lanes,
                                              std::int32_t max_lanes);
std::size_t speculative_accept_greedy_drafts_workspace_capacity_bytes(std::int32_t token_domain,
                                                                      std::int32_t min_drafts,
                                                                      std::int32_t max_drafts,
                                                                      std::int32_t min_batch,
                                                                      std::int32_t max_batch);
} // namespace sinfer::ops

#include "sampler_sort_tile_speculative_extract.inc"

namespace so = sinfer::ops;
namespace st = surogate_fork::sort_tile;

static int g_checks = 0, g_passed = 0;
static void report(const char* name, bool ok, const std::string& detail) {
    ++g_checks;
    g_passed += ok ? 1 : 0;
    std::printf("%s %s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
}

// Upstream's row bytes for `columns` columns, every column sorted (sampling_workspace_exact_bytes without the tile).
static std::size_t untiled_exact(std::int32_t v, std::int32_t columns) {
    return so::make_sampling_workspace_layout(v, columns).bytes +
           surogate_fork::bounded::workspace_bytes(v, columns, sizeof(so::SamplingConfig)) +
           surogate_fork::split_row::workspace_bytes(v, columns);
}

static constexpr std::int32_t kVocabularies[] = {1500, 4099, 32000, 128256, 151669, 151936, 248077, 262144};

int main() {
    const std::int32_t tile = st::tile();
    std::printf("TILE %d\n", tile);

    {   // Every draft count 0..63: the booked stride is upstream's and covers the layout the launcher binds.
        bool ok = true;
        std::string detail;
        int cases = 0;
        for (const std::int32_t v : kVocabularies) {
            for (std::int32_t k = 0; k < 64; ++k) {
                const std::size_t booked = so::speculative_accept_greedy_drafts_workspace_capacity_bytes(v, k, k, 1, 1);
                const std::size_t bound  = so::make_sampling_workspace_layout(v, k + 1).bytes;
                const std::size_t want   = untiled_exact(v, k + 1);
                const std::size_t batch8 = so::speculative_accept_greedy_drafts_workspace_capacity_bytes(v, k, k, 1, 8);
                ++cases;
                if (booked < bound || booked != want || batch8 != 8 * want) {
                    if (ok) {
                        detail = "V=" + std::to_string(v) + " k=" + std::to_string(k) + " booked=" +
                                 std::to_string(booked) + " launcher_row=" + std::to_string(bound) +
                                 " upstream=" + std::to_string(want);
                    }
                    ok = false;
                }
            }
        }
        report("speculative_stride_covers_the_bound_layout", ok, ok ? std::to_string(cases) + " cases" : detail);
    }

    {   // The ordinary sample() path stays tiled, before and after a speculative capacity call.
        bool ok = st::untiled_depth() == 0;
        std::string detail;
        for (const std::int32_t v : kVocabularies) {
            for (const std::int32_t columns : {1, 16, 17, 33, 64, 65, 128}) {
                const std::int32_t sorted = st::sort_columns_for(tile, columns);
                const std::size_t want =
                    so::make_sampling_workspace_layout(v, columns, sorted).bytes +
                    surogate_fork::bounded::workspace_bytes(v, columns, sizeof(so::SamplingConfig)) +
                    surogate_fork::split_row::workspace_bytes(v, columns);
                const std::size_t before = so::sampling_workspace_capacity_bytes(v, columns, columns);
                (void)so::speculative_accept_greedy_drafts_workspace_capacity_bytes(v, 20, 20, 1, 4);
                const std::size_t after = so::sampling_workspace_capacity_bytes(v, columns, columns);
                const bool v_ok = (v <= so::kSamplerTileItems ? before == 0 : before == want) && after == before &&
                                  st::untiled_depth() == 0;
                if (!v_ok && ok) {
                    detail = "V=" + std::to_string(v) + " columns=" + std::to_string(columns) + " before=" +
                             std::to_string(before) + " after=" + std::to_string(after) + " want=" +
                             std::to_string(want);
                }
                ok = ok && v_ok;
            }
        }
        if (tile > 0) {   // and the tile does shrink the ordinary 128-column call
            ok = ok && so::sampling_workspace_capacity_bytes(248077, 128, 128) < untiled_exact(248077, 128);
        }
        report("sample_path_stays_tiled", ok, ok ? "" : detail);
    }

    {   // A refused call leaves no scope open.
        bool threw = false;
        try {
            (void)so::speculative_accept_greedy_drafts_workspace_capacity_bytes(248077, 3, 2, 1, 1);
        } catch (const std::invalid_argument&) { threw = true; }
        report("no_scope_left_open", threw && st::untiled_depth() == 0,
               "depth=" + std::to_string(st::untiled_depth()));
    }

    std::printf("DONE %d/%d\n", g_passed, g_checks);
    return g_passed == g_checks ? 0 : 1;
}
