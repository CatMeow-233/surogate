// Ledger T146: the switch of the fused-MoE launch chain, its log line, the fold's hand-off and the
// round counters (surogate_fork/trtllm_moe_chain.h). The hooks are in
// ops/sparse_moe/trtllm/trtllm_moe.cu (run) and in the vendored cutlass_fused_moe_kernels.cuh (gemm2);
// the folded finalize's output element is in surogate_fork/trtllm_moe_fold.cuh.

#include "surogate_fork/trtllm_moe_chain.h"

#include "core/pdl.cuh"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace surogate_fork::trtllm_moe_chain {
namespace {

thread_local float* offered = nullptr;
thread_local bool taken     = false;
thread_local Counts tally;

Mode read_mode() {
    const char* raw = std::getenv(kSwitch);
    Mode requested{};
    if (!parse_mode(raw, requested)) {
        throw std::invalid_argument(std::string(kSwitch) + "=" + raw +
                                    ": expected 0 (off), 1 (dependent launch of the fused MoE's kernels), 2 "
                                    "(finalize stores the FP32 routed sum, no widen kernel) or 3 (both)");
    }
    if (!requested.any()) { return requested; }
    if (requested.pdl && !sinfer::pdl::pdl_supported()) {
        std::fprintf(stderr,
                     "[fork T146] %s=%s: programmatic dependent launch is unavailable (SUROGATE_SERVE_NO_PDL "
                     "set, or a device below sm_90); the fused MoE's kernels launch plainly\n",
                     kSwitch, raw);
        requested.pdl = false;
    }
    std::fprintf(stderr,
                 "[fork T146] fused MoE chain (%s=%s): dependent launch %s; finalize %s\n", kSwitch, raw,
                 requested.pdl ? "on" : "off",
                 requested.fold ? "stores the FP32 routed sum (no widen kernel; the fused-finalize epilogue, "
                                  "SUROGATE_SERVE_MOE_TRTLLM_FUSED_FINALIZE=1, keeps the widen kernel)"
                                : "stores BF16, widen kernel kept");
    return requested;
}

} // namespace

Mode mode() {
    static const Mode selected = read_mode();
    return selected;
}

void offer_fold_target(float* target) noexcept {
    offered = target;
    taken   = false;
}

float* take_fold_target() noexcept {
    float* target = offered;
    offered       = nullptr;
    if (target != nullptr) { taken = true; }
    return target;
}

bool fold_target_taken() noexcept { return taken; }

void count_round(bool pdl, bool folded) noexcept {
    ++tally.rounds;
    if (pdl) { ++tally.pdl_rounds; }
    if (folded) {
        ++tally.folded;
    } else {
        ++tally.widened;
    }
}

Counts counts() noexcept { return tally; }

} // namespace surogate_fork::trtllm_moe_chain
