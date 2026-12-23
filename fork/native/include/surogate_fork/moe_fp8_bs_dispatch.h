// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// The one call the gate_up and down forwards make for fork ledger T112 (csrc/src/runtime/ops/
// moe_grouped_gemm_gate_up.cpp, moe_grouped_gemm_down.cpp): after attach_moe_fp8_cache, ask this first and run the
// recipe's forward_moe_matmul only when it returns false. See moe_fp8_bs_gemm.h.
#pragma once

namespace modules {
struct MoeMatmulContext;
}  // namespace modules

namespace surogate_fork::moe_fp8 {

/// True when SUROGATE_FORK_MOE_EXPERT_GEMM=fp8_bs and ctx.out holds the expert forward computed by the unit-scale
/// FP8 grouped GEMM; false with ctx.out untouched otherwise (the caller's BF16 path then runs).
/// With SUROGATE_FORK_MOE_EXPERT_GEMM_TRACE=1 it prints each distinct shape it ran and each fallback reason once.
bool try_forward(modules::MoeMatmulContext& ctx);

}  // namespace surogate_fork::moe_fp8
