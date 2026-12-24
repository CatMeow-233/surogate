// Fork-owned (ledger T152). T130's kept projection outputs (keep_gemm.h) under the fp8-hybrid forward recipe, so
// that the recompute replay of a frozen-base LoRA run on fp8-hybrid (the Qwen3-8B LoRA r16 workload) binds the
// forward's qkv, attention-output and gate/up outputs instead of running those three FP8 GEMMs, their input
// quantizations and their LoRA forwards a second time. The planner, the slots, the margin and the graph rules are
// T130's (one consumer of the free memory, not a second one); this header only decides when T130 may act under
// fp8-hybrid and what a restore does that the BF16 path does not need.
//
// SUROGATE_FORK_KEEP_GEMM_FP8=1|on (unset, "", "0" or "off" = off; any other value throws std::invalid_argument
// naming the variable at the first forward, in fork_keep_gemm_prepare, also with T130 off; read once per process).
// It widens T130 only: with SUROGATE_FORK_KEEP_GEMM off it does nothing (one "on but cannot act" line), and NVFP4
// stays recomputed.
//
// Bits (upstream 282f9901 code, read, not run on a GPU): under fp8-hybrid the forward GEMM of a projection is
// quantize(x) -> E4M3 x E4M3 cuBLASLt (or the fork's FP8 paths, T34-T37, T110, T113/T114) -> BF16 out, then the
// BF16 LoRA slices. The replay recomputes the same out from the replayed x (the recompute contract T117, T130 and
// T131 rely on) because
//   - the delayed scale it quantizes with (FP8ScalingState::get_scale) changes only in delayed_scaling_update, at the
//     optimizer step, never between a layer's forward and its replay;
//   - the amax the replay records (quantize_with_delayed_scale -> handle_absmax_reduction) is an atomicMax on the
//     float bits into a slot GraphExecutor::begin_step zeroes once per step and only the optimizer step reads; the
//     forward already folded the same value in, and max(a, a) = a, so skipping the replay's record changes no
//     recorded amax, history or later scale (T131 makes the same argument for the dead down GEMM);
//   - the backward never reads fp8_forward_quants(): dispatch_matmul_backward passes no inp_quant, and a frozen
//     base weight has no weight gradient (skip_weight_grad), the only reader of the forward FP8 buffer's stats.
// Under JIT scaling (no FP8 scaling state) the residual norm and SwiGLU pre-quantize into those buffers and set a
// ready flag the next matmul consumes; a restored matmul consumes it as T31's skipped matmul does
// (restore_consumes_ready_flag), so no later matmul reads a stale buffer as ready. fp8-hybrid always builds the
// scaling state (dsl_run_state.cpp), so no flag is set there.
// Where cuBLASLt rejects the FP8 GEMM inside a capture and falls back to BF16 ("[WARNING] FP8 forward matmul failed")
// while the eager replay runs FP8, upstream's replay does not reproduce the forward; the backward then reads the
// forward's own bytes, so results differ from upstream there (the recompute contract is already broken).
//
// Memory: the FP8 W^T images the backward caches (fp8_weight_cache) are primed at the first backward upstream,
// after T130's slots took the free memory down to the margin. Where T152 makes T130 plan, GraphExecutor primes
// them before the forward (primes_transposed_before_forward), under the same condition the backward primes them
// with (backward_captures decides capture as execute_backward does), so the plan sees them (T117 does the same for
// its slots).
#pragma once

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace surogate_fork::keep_gemm_fp8 {

inline constexpr const char* kSwitch = "SUROGATE_FORK_KEEP_GEMM_FP8";

/// The switch: nullptr, "", "0", "off" = off; "1", "on" = on; anything else throws (T130's values).
inline bool parse_switch(const char* value) {
    if (value == nullptr) return false;
    const std::string_view v(value);
    if (v.empty() || v == "0" || v == "off") return false;
    if (v == "1" || v == "on") return true;
    throw std::invalid_argument(std::string(kSwitch) + "='" + std::string(v) +
                                "' is not one of 0, off, 1, on (fork ledger T152)");
}

inline bool enabled() {
    static const bool on = parse_switch(std::getenv(kSwitch));
    return on;
}

/// Whether the switch lifts T130's FP8 run conditions (keep_gemm.h RunFacts) for this run's recipe: on, the
/// fp8-hybrid recipe (E4M3 forward with delayed scaling), and no FP4 forward.
inline bool lifts(bool on, bool fp8_hybrid_recipe, bool fp4_forward) {
    return on && fp8_hybrid_recipe && !fp4_forward;
}

/// Why the switch, being on, cannot act in this run (nullptr: it is off, or it acts), for the one
/// "on but cannot act" line. T130's own conditions (weight manager, tiled MLP, ...) print T130's line.
inline const char* idle_reason(bool on, bool t130_on, bool fp8_hybrid_recipe, bool fp4_forward, bool recompute) {
    if (!on) return nullptr;
    if (!t130_on) return "SUROGATE_FORK_KEEP_GEMM is off (T152 only widens T130)";
    if (fp4_forward) return "NVFP4 forward recipe (its projections stay recomputed)";
    if (!fp8_hybrid_recipe) return "the forward recipe is not fp8-hybrid (T130 keeps a BF16 forward by itself)";
    if (!recompute) return "recompute is off (there is no replay)";
    return nullptr;
}

/// Why the switch, lifting T130's conditions, still cannot act once T130 planned (nullptr: the plan keeps outputs,
/// and the "acts" line is printed instead).
inline const char* plan_idle_reason(int kept_outputs) {
    return kept_outputs > 0 ? nullptr : "T130's plan keeps no output (free memory below the margin)";
}

/// Whether a restored matmul consumes the FP8 pre-quantized-input flag dispatch_matmul would have consumed (T31's
/// rule for a skipped matmul): under an FP8 forward, for every matmul but a separate gate projection (which only
/// peeks at the LN2 flag; T130 never keeps it).
inline bool restore_consumes_ready_flag(bool fp8_forward, bool gate_weight) {
    return fp8_forward && !gate_weight;
}

/// Whether the next backward runs captured: execute_backward's use_graphs outside a capture
/// (mBackwardGraphsEnabled && mBackwardGraphCapturable && !needs_split_bwd, where needs_split_bwd is doc masking,
/// capture-unsafe ops or a tiled MLP in the compiled backward). The forward's own use_graphs is not this: a
/// backward with a non-capturable op (embedding_backward, ...) runs eagerly after a captured forward.
inline bool backward_captures(bool bwd_graphs_enabled, bool bwd_capturable, bool doc_masking, bool capture_unsafe,
                              bool tiled_mlp_bwd) {
    return bwd_graphs_enabled && bwd_capturable && !(doc_masking || capture_unsafe || tiled_mlp_bwd);
}

/// Whether GraphExecutor primes the backward's FP8 W^T images before this forward: T152 makes T130 plan slots now
/// (`acts`), and the backward would build them (upstream's rule in execute_backward: the weight cache is on, or the
/// backward captures (backward_captures) and T35's captures_follow_decision is off).
inline bool primes_transposed_before_forward(bool acts, bool cache_enabled, bool backward_captures,
                                             bool captures_follow_decision) {
    return acts && (cache_enabled || (backward_captures && !captures_follow_decision));
}

}  // namespace surogate_fork::keep_gemm_fp8
