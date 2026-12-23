// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// T97 host probe: what CUTLASS's stream-K scheduler does with each NVFP4 training GEMM of Qwen3 0.6B, 1.7B, 4B and
// 8B on a card of SM_COUNT SMs (default 170, the RTX 5090), without a GPU. For every shape (forward, input
// gradient, weight gradient of qkv, o, gate_up, down at B*T tokens) it prints:
//   - the data-parallel grid upstream runs (256x128 tiles, waves, the share of SM time kept busy);
//   - the stream-K decomposition CUTLASS v4.6.1 computes for the fork kernel (surogate_fork/
//     nvfp4_sm120_streamk_kernel.cuh) through the kernel's own TileScheduler::to_underlying_arguments, and the
//     workspace GemmKernel::get_workspace_size asks for;
//   - what SUROGATE_FORK_FP4_SCHED=auto picks (surogate_fork/nvfp4_fp4_sched.h) and the ESTIMATED ratio of the
//     data-parallel time to the stream-K time (estimate(), fixup of 2 and 5 k-blocks).
//
// Built and run by fork/native/bench/fp4-streamk/run.sh probe; fork/patches/tests/native/test_fp4_sched.py runs it
// when nvcc and CUTLASS are found. Output lines: "SHAPE ...", "SUMMARY ...".

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include "cutlass/version.h"
#include "surogate_fork/nvfp4_fp4_sched.h"
#include "surogate_fork/nvfp4_sm120_streamk_kernel.cuh"

namespace sched = surogate_fork::fp4_sched;

namespace {

struct Model {
    const char* name;
    int hidden, intermediate, heads, kv_heads, head_dim;
};

// Qwen3 configs (config.json on the Hub): fused qkv and gate_up, as the DSL's dense block runs them.
constexpr Model kModels[] = {
    {"0.6B", 1024, 3072, 16, 8, 128},
    {"1.7B", 2048, 6144, 16, 8, 128},
    {"4B", 2560, 9728, 32, 8, 128},
    {"8B", 4096, 12288, 32, 8, 128},
};

struct Decomposition {
    bool stream_k = false;
    unsigned sk_tiles = 0, sk_units = 0, dp_units = 0, k_tiles_per_sk_unit = 0, splits = 1, reduction_units = 0;
    std::size_t workspace = 0;
    bool deterministic = false;
};

Decomposition decompose(int m, int n, int k, int sm_count) {
    using namespace surogate_fork::fp4_sched::sm120;
    using Scheduler = typename GemmKernel::TileScheduler;
    auto args = make_arguments(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, m, n, k, 0, sm_count);
    Decomposition d;
    d.workspace = Gemm::get_workspace_size(args);
    auto problem = cute::append<4>(args.problem_shape, 1);
    constexpr uint32_t subtiles = CollectiveEpilogue::get_store_pipe_increment(TileShape{});
    const auto params = Scheduler::to_underlying_arguments(problem,
                                                           TileShape{},
                                                           ClusterShape{},
                                                           args.hw_info,
                                                           args.scheduler,
                                                           nullptr,
                                                           subtiles);
    // On SM120 StreamKScheduler is PersistentTileSchedulerSm100StreamK (tile_scheduler.hpp), whose parameters
    // wrap the SM90 stream-K decomposition in sk_params_.
    const auto& sk = params.sk_params_;
    d.sk_tiles = sk.sk_tiles_;
    d.sk_units = sk.sk_units_;
    d.dp_units = static_cast<unsigned>(sk.units_per_problem_) - sk.sk_units_;
    d.k_tiles_per_sk_unit = static_cast<unsigned>(sk.divmod_k_tiles_per_sk_unit_.divisor);
    d.splits = static_cast<unsigned>(sk.divmod_splits_.divisor);
    d.reduction_units = sk.separate_reduction_units_;
    d.stream_k = d.sk_units > 0 || d.splits > 1;
    d.deterministic =
        sk.reduction_mode_ == std::remove_cv_t<std::remove_reference_t<decltype(sk)>>::ReductionMode::Deterministic;
    return d;
}

}  // namespace

int main(int argc, char** argv) {
    const int sm_count = std::getenv("SM_COUNT") ? std::atoi(std::getenv("SM_COUNT")) : 170;
    const int tokens = argc > 1 ? std::atoi(argv[1]) : 4096;
    std::printf("probe: sm_count=%d tokens=%d tile 256x128x128, CUTLASS %d.%d.%d\n",
                sm_count,
                tokens,
                CUTLASS_MAJOR,
                CUTLASS_MINOR,
                CUTLASS_PATCH);
    std::size_t max_workspace = 0;
    int mismatches = 0;
    for (const Model& model : kModels) {
        const int c = model.hidden;
        const int q = model.heads * model.head_dim;
        const int qkv = (model.heads + 2 * model.kv_heads) * model.head_dim;
        struct Linear {
            const char* name;
            int out, in;
        };
        const Linear linears[] = {{"qkv", qkv, c},
                                  {"o", c, q},
                                  {"gate_up", 2 * model.intermediate, c},
                                  {"down", c, model.intermediate}};
        double dp_time[3] = {}, sk_time_2[3] = {}, sk_time_5[3] = {}, auto_time_2[3] = {};
        for (const Linear& lin : linears) {
            // matmul_cutlass_fp4_alpha's M, N, K for the three passes (nvfp4_recipe.cpp).
            const int shapes[3][3] = {{tokens, lin.out, lin.in}, {tokens, lin.in, lin.out}, {lin.out, lin.in, tokens}};
            const char* passes[3] = {"fwd", "dgrad", "wgrad"};
            for (int p = 0; p < 3; ++p) {
                const int m = shapes[p][0], n = shapes[p][1], k = shapes[p][2];
                const sched::Grid g = sched::data_parallel_grid(m, n, sched::kLargeTileM, sm_count);
                const Decomposition d = decompose(m, n, k, sm_count);
                const sched::Estimate e2 = sched::estimate(m, n, k, sm_count, 2.0);
                const sched::Estimate e5 = sched::estimate(m, n, k, sm_count, 5.0);
                const sched::StreamKSplit h = sched::stream_k_split(m, n, k, sm_count);
                const bool same = static_cast<unsigned>(h.sk_tiles) == d.sk_tiles &&
                                  static_cast<unsigned>(h.sk_units) == d.sk_units &&
                                  (d.sk_units == 0 || static_cast<unsigned>(h.dp_tiles) == d.dp_units);
                if (!same) {
                    ++mismatches;
                }
                const bool picks = sched::pick(sched::Mode::Auto, m, n, k, sm_count) == sched::Kernel::Sk256;
                if (d.workspace > max_workspace) {
                    max_workspace = d.workspace;
                }
                // Totals of the estimated times (k-block units, comparable across shapes).
                dp_time[p] += e2.dp256;
                sk_time_2[p] += e2.sk256;
                sk_time_5[p] += e5.sk256;
                auto_time_2[p] += picks ? e2.sk256 : e2.dp256;
                std::printf("SHAPE model=%s linear=%s pass=%s M=%d N=%d K=%d tiles=%lld waves=%lld busy=%.3f "
                            "cutlass=%s sk_tiles=%u sk_units=%u dp_units=%u ktiles_per_sk_unit=%u splits=%u "
                            "reduction_units=%u header_matches=%d deterministic=%d workspace_bytes=%zu auto=%s "
                            "est_dp_over_sk_fix2=%.3f "
                            "est_dp_over_sk_fix5=%.3f\n",
                            model.name,
                            lin.name,
                            passes[p],
                            m,
                            n,
                            k,
                            static_cast<long long>(g.tiles),
                            static_cast<long long>(g.waves),
                            g.efficiency,
                            d.stream_k ? "stream-k" : "data-parallel",
                            d.sk_tiles,
                            d.sk_units,
                            d.dp_units,
                            d.k_tiles_per_sk_unit,
                            d.splits,
                            d.reduction_units,
                            same ? 1 : 0,
                            d.deterministic ? 1 : 0,
                            d.workspace,
                            picks ? "sk" : "dp",
                            e2.dp256 / e2.sk256,
                            e5.dp256 / e5.sk256);
            }
        }
        const char* passes[3] = {"fwd", "dgrad", "wgrad"};
        double all[4] = {};
        for (int p = 0; p < 3; ++p) {
            all[0] += dp_time[p];
            all[1] += auto_time_2[p];
            all[2] += sk_time_2[p];
            all[3] += sk_time_5[p];
        }
        std::printf("SUMMARY model=%s pass=all est_gemm_time_auto_over_dp_fix2=%.3f est_all_sk_over_dp_fix2=%.3f "
                    "est_all_sk_over_dp_fix5=%.3f\n",
                    model.name,
                    all[1] / all[0],
                    all[2] / all[0],
                    all[3] / all[0]);
        // LoRA trains no base weight gradient: its NVFP4 GEMMs are the forward and the input gradient.
        const double lora_dp = dp_time[0] + dp_time[1];
        std::printf("SUMMARY model=%s pass=fwd+dgrad est_gemm_time_auto_over_dp_fix2=%.3f est_all_sk_over_dp_fix2=%.3f "
                    "est_all_sk_over_dp_fix5=%.3f\n",
                    model.name,
                    (auto_time_2[0] + auto_time_2[1]) / lora_dp,
                    (sk_time_2[0] + sk_time_2[1]) / lora_dp,
                    (sk_time_5[0] + sk_time_5[1]) / lora_dp);
        for (int p = 0; p < 3; ++p) {
            std::printf("SUMMARY model=%s pass=%s est_gemm_time_auto_over_dp_fix2=%.3f est_all_sk_over_dp_fix2=%.3f "
                        "est_all_sk_over_dp_fix5=%.3f\n",
                        model.name,
                        passes[p],
                        auto_time_2[p] / dp_time[p],
                        sk_time_2[p] / dp_time[p],
                        sk_time_5[p] / dp_time[p]);
        }
    }
    std::printf("SUMMARY max_workspace_bytes=%zu header_mismatches=%d\n", max_workspace, mismatches);
    return mismatches == 0 ? 0 : 1;
}
