// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Fork ledger T151: the input gradient of frozen routed experts on T112's FP8 grouped kernel, and (with the frozen
// base storage of T113/T114) the BF16 expert copy released.
//
// T112 runs the forward of a frozen expert weight W (E x N x K, BF16) as E4M3 rows times its E4M3 image, but the input
// gradient dX = dH * W_e stays the BF16 grouped GEMM, so the BF16 experts stay resident beside the FP8 image. With
//   SUROGATE_FORK_MOE_FP8_DGRAD=1        (default 0: upstream's BF16 dgrad, unchanged)
// the gate_up and down backward compute dX on the same CUTLASS sm_120 ptr-array kernel T112 compiled:
//   1. a second image W^T (E x K x N, E4M3), the forward image transposed expert by expert (the same codes and the same
//      per-expert scale: E4M3 rounding commutes with a transpose), kept in the executor's MoE FP8 cache under
//      transposed_key(name) and counted against SUROGATE_FP8_MOE_CACHE_BUDGET_MB like the forward image;
//   2. dH (total_tokens x N, BF16) quantized to E4M3 with one per-tensor scale (abs_max + quantize_with_abs_max, as
//      T112 quantizes the forward rows);
//   3. grouped_forward with the shapes swapped (output width K, contraction N): D_e = s_w[e] * s_dh * dH_e (W^T_e)^T,
//      which is dH_e * W_e, rounded once to BF16 into d_input (overwritten, as the BF16 path's beta = 0 does).
// With
//   SUROGATE_FORK_MOE_FP8_DGRAD=release  (needs SUROGATE_FORK_FROZEN_BASE_STORAGE=quantized_resident or
//                                         quantized_resident_lean, T112's fp8_bs and SUROGATE_FP8_MOE_WEIGHT_CACHE=1)
// the frozen stacked experts are also candidates of the frozen base storage: no BF16 storage from the store's
// construction on, both images built from one transient BF16 buffer at import (fork_frozen_base_fill), the buffer
// freed. An expert weight then holds 2 x E x N x K bytes (two FP8 images) in place of 3 x E x N x K (BF16 plus T112's
// image): the same bytes as upstream's BF16 experts alone, 1 x E x N x K fewer than T112.
// Results differ from the BF16 dgrad (E4M3 operands): class "different", off by default. The error bound is
// dgrad_error_bound below; the host check compares it with a float64 truth.
//
// Plain host C++ (no CUDA): fork/patches/tests/native/test_moe_fp8_dgrad.py compiles it.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "surogate_fork/switch_value.h"

namespace surogate_fork::moe_fp8_dgrad {

constexpr const char* kVar = "SUROGATE_FORK_MOE_FP8_DGRAD";
constexpr const char* kAccepted = "0, 1 or release (unset or empty is 0)";

enum class Mode : std::uint8_t {
    Off,     ///< upstream: BF16 dgrad
    Keep,    ///< FP8 dgrad, BF16 experts stay
    Release  ///< FP8 dgrad and, under the frozen base storage, no BF16 copy of the frozen experts
};

/// The switch's value: unset, "" and "0" are Off, "1" Keep, "release" Release; anything else throws
/// std::invalid_argument naming the variable (surogate/_fork/switch_values.py refuses the same values first).
inline Mode parse_mode(const char* value) {
    if (value == nullptr || value[0] == '\0') return Mode::Off;
    const std::string_view v(value);
    if (v == "0") return Mode::Off;
    if (v == "1") return Mode::Keep;
    if (v == "release") return Mode::Release;
    switch_value::refuse(kVar, value, kAccepted);
}

inline const char* mode_name(Mode m) {
    switch (m) {
        case Mode::Off: return "0";
        case Mode::Keep: return "1";
        case Mode::Release: return "release";
    }
    return "0";
}

/// The process's mode, read once; one stderr line when it is not Off (moe_fp8_dgrad_dispatch.cpp).
Mode mode();

/// The W^T image's key in the executor's MoE FP8 cache (beside the forward image keyed by the weight's own name).
inline std::string transposed_key(const std::string& weight) {
    return weight + "#fork_T151_wT";
}

// ---- one backward call ---------------------------------------------------------------------------------------

/// What the gate_up / down backward hands over. n and k are the forward's (weight E x n x k, d_output rows x n,
/// d_input rows x k).
struct Call {
    int num_experts = 0;
    int n = 0;
    int k = 0;
    long total_tokens = 0;
    bool expert_gemm_fp8 = false;  ///< T112 selected (SUROGATE_FORK_MOE_EXPERT_GEMM=fp8_bs)
    bool bf16 = false;             ///< d_output and d_input are BF16, the weight is BF16 (or released)
    bool weight_is_compact = false;
    bool llep = false;            ///< LLEP per-expert weight pointers (merged experts)
    bool expert_parallel = false;  ///< EPSize > 1 (the weight is a slice of the local experts)
    bool qlora = false;           ///< a QLoRA provider: a refresh rewrites the forward image, the W^T would be stale
    bool forward_image = false;   ///< the forward image's cache entry exists (frozen, within budget, env set)
    bool weight_shape_ok = false;  ///< the weight is (num_experts, n, k)
};

/// Why the FP8 dgrad declines on the facts of the call alone (everything but the forward image), or nullptr. The hook
/// asks this before it attaches the forward image's cache entry, which allocates a missing one: a call declined here
/// (LLEP, expert parallelism, FP32 weights, ...) never takes cache memory.
inline const char* call_rules(const Call& c) {
    if (!c.expert_gemm_fp8) return "T112 is off (SUROGATE_FORK_MOE_EXPERT_GEMM is not fp8_bs)";
    if (c.num_experts <= 0 || c.n <= 0 || c.k <= 0) return "empty expert set";
    if (c.total_tokens <= 0) return "no rows";
    if (!c.bf16) return "not BF16 (gradient, input gradient or weight)";
    if (c.weight_is_compact) return "compacted expert weights (indexed by active slot, not expert id)";
    if (c.llep || c.expert_parallel) return "expert parallelism or LLEP (the weight is not the local E x N x K block)";
    if (c.qlora) return "a QLoRA base (its refresh rewrites the forward image; the W^T image would be stale)";
    if (!c.weight_shape_ok) return "the weight is not (experts, N, K)";
    // The forward needs K % 16 (rows of 16 E4M3 bytes) and N % 8; the dgrad contracts over N and writes K wide.
    if (c.n % 16 != 0 || c.k % 16 != 0) return "N or K is not a multiple of 16 (TMA rows of 16 E4M3 bytes)";
    return nullptr;
}

/// Why the FP8 dgrad declines (the BF16 dgrad runs), or nullptr: call_rules, then the forward image.
inline const char* eligibility(const Call& c) {
    if (const char* why = call_rules(c)) return why;
    if (!c.forward_image) {
        return "no FP8 expert image (SUROGATE_FP8_MOE_WEIGHT_CACHE unset, trainable weight, or over "
               "SUROGATE_FP8_MOE_CACHE_BUDGET_MB)";
    }
    return nullptr;
}

/// The grouped kernel's shapes for the dgrad: output width = forward K, contraction = forward N.
struct DgradShape {
    int n = 0;  ///< grouped_forward's n (output features)
    int k = 0;  ///< grouped_forward's k (contraction)
};

inline DgradShape dgrad_shape(int forward_n, int forward_k) {
    return DgradShape{forward_k, forward_n};
}

/// Element (e, j, q) of the W^T image (E x K x N, row-major) is element (e, q, j) of W (E x N x K): its byte offset.
inline std::size_t transposed_offset(int e, int j, int q, int n, int k) {
    return static_cast<std::size_t>(e) * n * k + static_cast<std::size_t>(j) * n + static_cast<std::size_t>(q);
}

// ---- bytes --------------------------------------------------------------------------------------------------

/// One FP8 image of an E x N x K weight in the MoE cache: codes plus amax and scale per expert
/// (compiled_ops.cpp moe_fp8_cache_entry_bytes).
inline std::size_t image_bytes(long experts, long n, long k) {
    return static_cast<std::size_t>(experts) * n * k + 2 * sizeof(float) * static_cast<std::size_t>(experts);
}

inline std::size_t bf16_bytes(long experts, long n, long k) {
    return 2 * static_cast<std::size_t>(experts) * n * k;
}

/// Resident bytes of one frozen expert weight.
struct Resident {
    std::size_t upstream = 0;  ///< BF16 only (T112 off)
    std::size_t t112 = 0;      ///< BF16 + forward image
    std::size_t keep = 0;      ///< BF16 + forward image + W^T (SUROGATE_FORK_MOE_FP8_DGRAD=1)
    std::size_t release = 0;   ///< forward image + W^T (release, under the frozen base storage)
};

inline Resident resident_bytes(long experts, long n, long k) {
    Resident r;
    r.upstream = bf16_bytes(experts, n, k);
    r.t112 = r.upstream + image_bytes(experts, n, k);
    r.keep = r.t112 + image_bytes(experts, n, k);
    r.release = 2 * image_bytes(experts, n, k);
    return r;
}

/// Bytes one FP8 dgrad call moves besides the GEMM's own operand reads: abs_max reads dH (2 bytes an element),
/// quantize reads it again and writes E4M3 (1 byte); the borrowed stack holds rows x n bytes for its duration.
inline std::size_t quant_traffic_bytes(long rows, long n) {
    return static_cast<std::size_t>(rows) * n * (2 + 2 + 1);
}

/// The GEMM's operand bytes per call: E4M3 dH and W^T plus the BF16 output, against the BF16 path's BF16 dH and W.
struct GemmBytes {
    std::size_t fp8 = 0;
    std::size_t bf16 = 0;
};

inline GemmBytes gemm_operand_bytes(long rows, long experts, long n, long k) {
    GemmBytes b;
    const std::size_t w = static_cast<std::size_t>(experts) * n * k;
    const std::size_t a = static_cast<std::size_t>(rows) * n;
    const std::size_t d = 2 * static_cast<std::size_t>(rows) * k;
    b.fp8 = a + w + d;
    b.bf16 = 2 * a + 2 * w + d;
    return b;
}

// ---- release (the frozen base storage's expert branch) ------------------------------------------------------

/// The run-wide conditions of the release; the frozen base mode itself is checked by its own run_refusal.
struct ReleaseRun {
    Mode mode = Mode::Off;
    bool frozen_base_on = false;   ///< SUROGATE_FORK_FROZEN_BASE_STORAGE is not bf16
    bool expert_gemm_fp8 = false;  ///< T112's fp8_bs
    bool moe_cache_env = false;    ///< SUROGATE_FP8_MOE_WEIGHT_CACHE set and not "0" (attach_moe_fp8_cache)
    bool expert_parallel = false;  ///< EPSize > 1
    bool rollout_parity = false;   ///< GLM/MoE rollout parity: its grouped kernel reads the BF16 weight
    bool kernels = true;           ///< this device's image has the real sm_120 grouped kernel (grouped_scratch_bytes)
};

/// Why the frozen experts keep their BF16 copy in this run, or nullptr. Not an error: the line is logged once.
inline const char* release_refusal(const ReleaseRun& r) {
    if (r.mode != Mode::Release) return "SUROGATE_FORK_MOE_FP8_DGRAD is not release";
    if (!r.frozen_base_on) {
        return "release needs SUROGATE_FORK_FROZEN_BASE_STORAGE=quantized_resident or quantized_resident_lean";
    }
    if (!r.expert_gemm_fp8) return "release needs SUROGATE_FORK_MOE_EXPERT_GEMM=fp8_bs (T112 serves the forward)";
    if (!r.moe_cache_env) return "release needs SUROGATE_FP8_MOE_WEIGHT_CACHE=1 (the forward attaches the images there)";
    if (r.expert_parallel) return "expert parallelism (the ops slice the BF16 weight per rank)";
    if (r.rollout_parity) return "rollout parity (its grouped kernel reads the BF16 weight)";
    if (!r.kernels) return "this device has no sm_120a/sm_120f image of the grouped kernel";
    return nullptr;
}

/// DslParamStore's constructor: whether a stacked expert weight is created without storage (a superset of the
/// eligible ones, as frozen_base_policy.h's deferred_at_construction is for rank-2 weights). The run-wide conditions
/// that need no compiled graph and no device are part of it (release_refusal with kernels = true).
inline bool deferred_at_construction(const ReleaseRun& r, bool frozen_base, bool local, bool bf16, int rank,
                                     bool expert_gate_up_or_down, bool shared_expert) {
    ReleaseRun pre = r;
    pre.kernels = true;
    return release_refusal(pre) == nullptr && frozen_base && local && bf16 && rank == 3 && expert_gate_up_or_down &&
           !shared_expert;
}

/// Who reads a stacked expert weight in the compiled graphs.
enum class OpKind : std::uint8_t {
    GateUpForward,
    DownForward,
    GateUpBackward,
    DownBackward,
    Other
};

/// Whether one read is one this topic serves: the weight operand (input 1 forward, input 2 backward) of the
/// gate_up/down grouped GEMM ops, the forward with the descriptor's FP8 grouped capability (T112's try_forward asks it).
inline bool consumer_ok(OpKind kind, std::size_t slot, bool fp8_grouped_cap) {
    switch (kind) {
        case OpKind::GateUpForward:
        case OpKind::DownForward: return slot == 1 && fp8_grouped_cap;
        case OpKind::GateUpBackward:
        case OpKind::DownBackward: return slot == 2;
        case OpKind::Other: return false;
    }
    return false;
}

struct ExpertWeight {
    bool trainable = false;
    bool external = false;
    bool bf16 = false;
    int rank = 0;
    long experts = 0;
    long n = 0;
    long k = 0;
    long model_experts = 0;  ///< NumLocalExperts (the ops' num_experts)
    bool gate_up_or_down = false;
    bool shared_expert = false;
    int consumers = 0;
    bool consumers_ok = true;
    bool own_allocation = true;
};

/// Why one stacked expert weight keeps its BF16 copy, or nullptr (the run-wide release_refusal came first).
inline const char* expert_ineligible_reason(const ExpertWeight& w) {
    if (w.trainable) return "trainable";
    if (w.external) return "held by the QLoRA provider";
    if (!w.bf16 || w.rank != 3 || w.experts <= 0 || w.n <= 0 || w.k <= 0) return "not a rank-3 BF16 tensor";
    if (!w.gate_up_or_down || w.shared_expert) return "not a routed gate_up/down expert weight";
    if (w.experts != w.model_experts) return "not one slot per expert (compacted or sliced)";
    if (w.n % 16 != 0 || w.k % 16 != 0) return "N or K is not a multiple of 16";
    if (w.consumers == 0) return "no compiled op reads it";
    if (!w.consumers_ok) return "an op other than the gate_up/down grouped GEMM (with FP8 grouped capability) reads it";
    if (!w.own_allocation) return "its storage is inside an arena slab";
    return nullptr;
}

// ---- the error bound ----------------------------------------------------------------------------------------

/// E4M3: 3 mantissa bits, so round-to-nearest leaves at most 2^-4 of |x| for |x| at or above the smallest normal
/// 2^-6 (scaled units) and at most half the subnormal step 2^-9 below it; the per-tensor scale s maps amax to 448.
/// The fp32 scale 448 / amax and its stored inverse add a few 2^-24 relative: 2^-21 more covers them.
constexpr double kE4m3Rel = 0.0625 + 4.76837158203125e-07;  // 2^-4 + 2^-21
constexpr double kE4m3SubAbs = 0.0009765625;   // 2^-10 (half of 2^-9), in scaled units
constexpr double kE4m3MinNormal = 0.015625;    // 2^-6, in scaled units
constexpr double kAccRel = 4.76837158203125e-07;  // 2^-21: the FP8 tensor core's accumulator (T110's oracle bound)
constexpr double kBf16Rel = 0.00390625;        // 2^-8: one BF16 rounding of the output

/// Bound on |x - s * q(x / s)| for one element, s = amax / 448 of its tensor (per expert for W, per tensor for dH).
inline double element_error_bound(double x, double s) {
    const double a = std::fabs(x);
    if (s <= 0.0) return 0.0;
    return a / s >= kE4m3MinNormal ? kE4m3Rel * a : kE4m3SubAbs * s;
}

/// One output element y = sum_n h_n w_n of the FP8 dgrad against its exact value on the same BF16 inputs:
///   |y_fp8 - y| <= sum_n (eh_n |w_n| + |h_n| ew_n + eh_n ew_n)          (operand rounding)
///                 + (N + 1) 2^-21 sum_n (|h_n| + eh_n)(|w_n| + ew_n)     (accumulator)
///                 + 2^-8 (|y| + the two terms above)                     (BF16 output)
/// where eh_n, ew_n are element_error_bound of h_n (scale s_h) and w_n (scale s_w[e]). The caller sums the parts.
struct BoundParts {
    double operand = 0.0;  ///< sum of eh|w| + |h|ew + eh ew
    double abs_sum = 0.0;  ///< sum of (|h| + eh)(|w| + ew)
};

inline double dgrad_error_bound(const BoundParts& p, double y_abs, long contraction) {
    const double acc = static_cast<double>(contraction + 1) * kAccRel * p.abs_sum;
    return p.operand + acc + kBf16Rel * (y_abs + p.operand + acc);
}

}  // namespace surogate_fork::moe_fp8_dgrad
