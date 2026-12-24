// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host entry points of the two-strip fused Gated DeltaNet prefill (ledger T144); the switch, the selection rule and
// the kernel's design are in surogate_fork/gdn_fused_strips.h. Defined in fork/native/serve/gdn_fused_strips.cu,
// which joins sinfer_ops (fork/native/cmake/fork_native.cmake).
//
// Hook (csrc/src/serve/ops/linear_attention/gated_delta_net/chunked/launch.cu, launch_chunked): check_switch() first, then on
// the fused route
//   CUDA_CHECK(selected(H_v) ? launch(cfg) : chunked::launch_fused(cfg));

#pragma once

#include "ops/linear_attention/gated_delta_net/chunked/launch.h"

#include <cuda_runtime.h>

namespace surogate_fork::gdn_fused_strips {

/// Parses the switch once per process; throws std::invalid_argument for a value other than unset, "", "1" or "2".
/// At 2, prints scope_note() of surogate_fork/gdn_fused_strips.h once per process (whatever the route).
void check_switch();

/// Whether a fused prefill of `value_heads` value heads runs the twin (switch 2 and 2 H_v <= SMs of the current
/// device). Prints the log line of surogate_fork/gdn_fused_strips.h once per process when the switch is 2.
bool selected(int value_heads);

/// The twin: the checks of upstream's launch_fused, then 2 H_v CTAs of 128 threads.
cudaError_t launch(const sinfer::ops::detail::gated_delta_net::chunked::fused_config& cfg);

}  // namespace surogate_fork::gdn_fused_strips
