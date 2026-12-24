// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
// T141 host probe: what CUTLASS's stream-K scheduler does with the serve engine's block-scaled FP8 prompt GEMMs on a
// card of SM_COUNT SMs (default 170, the RTX 5090), without a GPU. The arguments are the ones upstream's
// launch_blockwise (csrc/src/serve/ops/linear/fp8_block/fp8_block_sm120_gemm.cuh) builds for the fork's exact kernel
// types (surogate_fork/fp8bs_streamk_kernel.cuh): the probe's Def derives from WideStreamK and replaces fork_run,
// which the hook in launch_blockwise calls, by a function that records what CUTLASS v4.6.1 decides through the
// kernel's own TileScheduler::to_underlying_arguments and GemmKernel::get_workspace_size, then declines.
//
// For every shape (Qwen3-8B's qkv, o, gate_up and down, and the 4B's, at the token counts given on the command line)
// and both modes (heuristic, force) it prints one line:
//   SHAPE model= linear= T= N= K= mode= tiles= waves= busy= cutlass=stream-k|data-parallel sk_tiles= sk_units=
//         dp_units= ktiles_per_sk_unit= splits= reduction_units= deterministic= workspace_bytes= header_matches=
//         takes= est_dp_over_sk_fix1= est_dp_over_sk_fix3=
// and a SUMMARY line with the largest workspace and the number of shapes where surogate_fork/fp8bs_streamk.h's model
// disagrees with CUTLASS. Built and run by fork/native/bench/fp8bs-streamk/run.sh and by
// fork/patches/tests/native/test_fp8bs_streamk.py when nvcc and CUTLASS are found.
#include "cutlass/version.h"
#include "surogate_fork/fp8bs_streamk.h"
#include "surogate_fork/fp8bs_streamk_kernel.cuh"

#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

namespace sm120 = sinfer::ops::detail::fp8_block::sm120;
namespace sk = surogate_fork::fp8bs_streamk;

namespace {

struct Decomposition {
    bool reached = false;
    bool stream_k = false;
    unsigned sk_tiles = 0, sk_units = 0, dp_units = 0, k_tiles_per_sk_unit = 0, splits = 1, reduction_units = 0;
    std::size_t workspace = 0;
    bool deterministic = false;
};

Decomposition g_seen;
int g_sm_count = 170;

template <bool Force>
struct Probe : sm120::WideStreamK<false, Force> {
    using Base = sm120::WideStreamK<false, Force>;
    using Gemm = typename Base::Gemm;
    using GemmKernel = typename Base::GemmKernel;

    static bool fork_run(typename Gemm::Arguments& args, cudaStream_t) {
        Base::configure(args);
        args.hw_info.sm_count = g_sm_count;  // no device here: the card's SM count
        Decomposition d;
        d.reached = true;
        d.workspace = Gemm::get_workspace_size(args);
        using Scheduler = typename GemmKernel::TileScheduler;
        using TileShape = typename GemmKernel::TileShape;
        using ClusterShape = typename GemmKernel::ClusterShape;
        constexpr uint32_t subtiles = GemmKernel::CollectiveEpilogue::get_store_pipe_increment(TileShape{});
        const auto problem = cute::append<4>(args.problem_shape, 1);
        const auto params = Scheduler::to_underlying_arguments(problem, TileShape{}, ClusterShape{}, args.hw_info,
                                                               args.scheduler, nullptr, subtiles);
        // On SM120 StreamKScheduler is PersistentTileSchedulerSm100StreamK (tile_scheduler.hpp), whose parameters
        // wrap the SM90 stream-K decomposition in sk_params_.
        const auto& p = params.sk_params_;
        d.sk_tiles = p.sk_tiles_;
        d.sk_units = p.sk_units_;
        d.dp_units = static_cast<unsigned>(p.units_per_problem_) - p.sk_units_;
        d.k_tiles_per_sk_unit = static_cast<unsigned>(p.divmod_k_tiles_per_sk_unit_.divisor);
        d.splits = static_cast<unsigned>(p.divmod_splits_.divisor);
        d.reduction_units = p.separate_reduction_units_;
        d.stream_k = d.sk_units > 0 || d.splits > 1;
        d.deterministic =
            p.reduction_mode_ == std::remove_cv_t<std::remove_reference_t<decltype(p)>>::ReductionMode::Deterministic;
        g_seen = d;
        return false;  // nothing launches
    }
};

struct Model {
    const char* name;
    int hidden, intermediate, heads, kv_heads, head_dim;
};

// Qwen3 configs (config.json on the Hub): the serve engine runs one GEMM over the fused q/k/v and gate/up parents
// (fp8_block.cu's staged q/k/v route and linear_swiglu.cpp).
constexpr Model kModels[] = {
    {"8B", 4096, 12288, 32, 8, 128},
    {"4B", 2560, 9728, 32, 8, 128},
};

template <bool Force>
Decomposition decompose(int tokens, int n, int k) {
    g_seen = Decomposition{};
    const sm120::Operands o{nullptr, nullptr, nullptr, nullptr, nullptr, tokens, n, k, nullptr};
    (void)sm120::launch_blockwise<Probe<Force>>(o);
    return g_seen;
}

}  // namespace

int main(int argc, char** argv) {
    g_sm_count = std::getenv("SM_COUNT") ? std::atoi(std::getenv("SM_COUNT")) : 170;
    std::vector<int> token_counts;
    for (int i = 1; i < argc; ++i) {
        token_counts.push_back(std::atoi(argv[i]));
    }
    if (token_counts.empty()) {
        token_counts = {512, 1024, 2048, 4096, 8192};
    }
    std::printf("probe: sm_count=%d tile 128x128x128 (Wide), CUTLASS %d.%d.%d\n", g_sm_count, CUTLASS_MAJOR,
                CUTLASS_MINOR, CUTLASS_PATCH);
    std::size_t max_workspace = 0;
    int mismatches = 0, unreached = 0, shapes = 0;
    for (const Model& model : kModels) {
        const int c = model.hidden;
        const int q = model.heads * model.head_dim;
        const int qkv = (model.heads + 2 * model.kv_heads) * model.head_dim;
        struct Linear {
            const char* name;
            int n, k;
        };
        const Linear linears[] = {{"qkv", qkv, c}, {"o", c, q}, {"gate_up", 2 * model.intermediate, c},
                                  {"down", c, model.intermediate}};
        for (int tokens : token_counts) {
            for (const Linear& lin : linears) {
                for (const sk::Mode mode : {sk::Mode::Heuristic, sk::Mode::Force}) {
                    const Decomposition d = mode == sk::Mode::Force ? decompose<true>(tokens, lin.n, lin.k)
                                                                    : decompose<false>(tokens, lin.n, lin.k);
                    ++shapes;
                    if (!d.reached) {
                        ++unreached;
                    }
                    const std::int64_t tiles = sk::wide_tiles(tokens, lin.n);
                    const sk::Split s = sk::split(mode, tiles, lin.k / sk::kTileK, g_sm_count);
                    const bool same = static_cast<unsigned>(s.sk_tiles) == d.sk_tiles &&
                                      static_cast<unsigned>(s.sk_units) == d.sk_units &&
                                      (d.sk_units == 0 || static_cast<unsigned>(s.dp_tiles) == d.dp_units) &&
                                      (s.sk_units > 0) == d.stream_k && (s.sk_units > 0) == (d.workspace > 0);
                    if (!same) {
                        ++mismatches;
                    }
                    if (d.workspace > max_workspace) {
                        max_workspace = d.workspace;
                    }
                    const sk::Estimate e1 = sk::estimate(mode, tokens, lin.n, lin.k, g_sm_count, 1.0);
                    const sk::Estimate e3 = sk::estimate(mode, tokens, lin.n, lin.k, g_sm_count, 3.0);
                    const std::int64_t waves = sk::ceil_div(tiles, g_sm_count);
                    std::printf("SHAPE model=%s linear=%s T=%d N=%d K=%d mode=%s tiles=%lld waves=%lld busy=%.3f "
                                "cutlass=%s sk_tiles=%u sk_units=%u dp_units=%u ktiles_per_sk_unit=%u splits=%u "
                                "reduction_units=%u deterministic=%d workspace_bytes=%zu header_matches=%d takes=%d "
                                "est_dp_over_sk_fix1=%.3f est_dp_over_sk_fix3=%.3f\n",
                                model.name, lin.name, tokens, lin.n, lin.k, sk::name(mode),
                                static_cast<long long>(tiles), static_cast<long long>(waves),
                                static_cast<double>(tiles) / static_cast<double>(waves * g_sm_count),
                                d.stream_k ? "stream-k" : "data-parallel", d.sk_tiles, d.sk_units, d.dp_units,
                                d.k_tiles_per_sk_unit, d.splits, d.reduction_units, d.deterministic ? 1 : 0,
                                d.workspace, same ? 1 : 0,
                                sk::takes_shape(mode, tokens, lin.n, lin.k, g_sm_count) ? 1 : 0, e1.dp / e1.sk,
                                e3.dp / e3.sk);
                }
            }
        }
    }
    std::printf("SUMMARY shapes=%d mismatches=%d unreached=%d max_workspace_bytes=%zu cap_bytes=%zu\n", shapes,
                mismatches, unreached, max_workspace, sk::kWorkspaceBytes);
    return mismatches == 0 && unreached == 0 && max_workspace <= sk::kWorkspaceBytes ? 0 : 1;
}
