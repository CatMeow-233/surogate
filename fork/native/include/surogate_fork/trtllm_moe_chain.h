#pragma once

// The vendored TensorRT-LLM fused MoE's launch chain (ledger T146): its own programmatic dependent
// launch, and the widen kernel folded into its finalize.
//
// Switch: SUROGATE_FORK_SERVE_TRTLLM_MOE_CHAIN, read once per process, default off.
//   unset, "" or "0"  off: upstream's runMoe(enable_pdl = false), finalize to BF16, widen to FP32
//   "1"               pdl: trtllm_moe::run passes enable_pdl = true to runMoe
//   "2"               fold: the unfused finalize writes routed_sum itself; no widen kernel
//   "3"               both
// Any other value is refused (std::invalid_argument naming the variable) at the first served round,
// which the engine runs when it warms up or captures its first graph, before it serves a request.
// The pdl bit is also off when upstream's sinfer::pdl::pdl_supported() is false (SUROGATE_SERVE_NO_PDL
// set, or a device below sm_90). One line on stderr when the switch is set says what runs. The
// tactic timing in prepare() and in a mid-round tune keeps upstream's plain launches and its BF16
// output, so the tactics and the on-disk cache do not depend on the switch.
//
// pdl. The runner's chain for the routed-NVFP4 profile (unfused finalize, no LoRA, no expert
// parallelism) is seven kernels: fusedBuildExpertMapsSortFirstToken (or the three-step prologue when
// a round is too wide for one block), expandInputRows, computeStridesTmaWarpSpecialized, the fc1
// grouped GEMM, doActivation, the fc2 grouped GEMM, finalizeMoeRouting. With enable_pdl each is
// launched with cudaLaunchAttributeProgrammaticStreamSerialization; the flag reaches every one of
// them (moe_kernels launchers, tma_ws_input.enable_pdl for the CUTLASS GEMMs, which are compiled with
// CUTLASS_ENABLE_GDC_FOR_SM100=1, whose guard covers sm_120). FlashInfer, whose copy this is, turns it
// on by default from sm_90. What keeps the bits: every kernel of the chain executes
// griddepcontrol.wait (SASS ACQBULK) before its first global memory access and before it can exit,
// with one exception each way, both checked on the SASS by
// fork/patches/tests/native/test_trtllm_moe_chain.py:
//   - computeStridesTmaWarpSpecialized: threads whose expert index is past the expert count exit
//     before the wait. They touch no memory, and thread 0 of block 0 (expert 0) always waits, so the
//     grid still completes only after its predecessor.
//   - doActivation reads expert_first_token_offset[num_experts] (the round's expanded row count,
//     tokens * top_k with every expert local) before its wait. That value is written by the chain's
//     first kernel. doActivation's predecessor is the fc1 GEMM, whose every CTA reaches
//     griddepcontrol.launch_dependents or its exit only after its own wait (the SASS check, all 11
//     grouped-GEMM objects); that wait returned only after computeStrides completed, which completed
//     after its own wait, which returned after expandInputRows completed, which completed after its
//     wait for the first kernel. So the read follows the write's completion. It is upstream
//     TensorRT-LLM's order, not the fork's; the GPU test and the card's greedy A/B are what would
//     catch it if the hardware disagreed.
// The kernel before the chain (the shared expert's gate|up or the router's selection kernel, plain
// launches) never triggers, so the first kernel is scheduled as it exits. The kernel after the chain
// (widen, the shared expert's down or the combine) is a plain launch, which waits for the whole
// chain.
//
// fold. With the unfused finalize (the default; SUROGATE_SERVE_MOE_TRTLLM_FUSED_FINALIZE=1 keeps
// the fold off and the widen kernel on) gemm2() launches the same finalizeMoeRoutingKernelLauncher
// template with OutputType surogate_fork::trtllm_moe_chain::Bf16Widened (surogate_fork/trtllm_moe_fold.cuh)
// and routed_sum as its output: same loads, same FP32 sum in the same order, the same float -> BF16
// converter, then __bfloat162float, stored as FP32. routed_sum receives upstream's bits; the BF16
// staging block is not written (it stays reserved: no memory changes). The wrapper offers the target
// for one runMoe call (offer_fold_target) and launches the widen kernel itself when gemm2() did not
// take it, so a path that cannot fold computes upstream's way.
//
// Gains are estimates pending RTX 5090 measurement: see fork/docs/performance.md
// ("TensorRT-LLM 融合 MoE 的依赖启动与 widen 折叠").

#include "surogate_fork/trtllm_moe_chain_policy.h"

#include <cstdint>

namespace surogate_fork::trtllm_moe_chain {

/// What SUROGATE_FORK_SERVE_TRTLLM_MOE_CHAIN selects (pdl off when sinfer::pdl::pdl_supported() is
/// false); read once per process, throws std::invalid_argument for a value parse_mode refuses.
[[nodiscard]] Mode mode();

/// The fold's hand-off from trtllm_moe::run to the vendored gemm2(), on the calling thread: run()
/// offers routed_sum for one runMoe call, gemm2() takes it (nullptr when none is offered), and run()
/// asks whether it was taken. offer_fold_target(nullptr) withdraws an offer.
void offer_fold_target(float* target) noexcept;
[[nodiscard]] float* take_fold_target() noexcept;
[[nodiscard]] bool fold_target_taken() noexcept;

/// One run()'s offer: made on construction (nullptr offers nothing), withdrawn on destruction, also
/// when runMoe throws, so a later tactic timing (which calls runMoe too) never finds a stale target.
class FoldOffer {
public:
    explicit FoldOffer(float* target) noexcept { offer_fold_target(target); }
    ~FoldOffer() { offer_fold_target(nullptr); }
    FoldOffer(const FoldOffer&)            = delete;
    FoldOffer& operator=(const FoldOffer&) = delete;
    [[nodiscard]] bool taken() const noexcept { return fold_target_taken(); }
};

/// What the calling thread's served rounds did: what the GPU test reads to see that the switch
/// really changed the launches.
struct Counts {
    std::uint64_t rounds      = 0;   // trtllm_moe::run calls
    std::uint64_t pdl_rounds  = 0;   // ... that passed enable_pdl = true
    std::uint64_t folded      = 0;   // ... whose finalize stored routed_sum itself
    std::uint64_t widened     = 0;   // ... that ran the widen kernel
};
[[nodiscard]] Counts counts() noexcept;
void count_round(bool pdl, bool folded) noexcept;

} // namespace surogate_fork::trtllm_moe_chain
