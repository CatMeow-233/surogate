// Fork-owned (ledger T86). Prompt-only packed prefill rounds on an MTP engine.
//
// With no decode lane active, the executor packs staged prompts into one prompt-only round
// (concurrent_executor.h, the can_pack_prefill_only branch; PATCHES.md #95) only without a draft
// head, or with DFlash under SUROGATE_SERVE_DFLASH_PACKED_PREFILL=1. An MTP engine stages a burst
// of arrivals together (SUROGATE_SERVE_MTP_STAGE_TOGETHER, on by default) but, with no lane
// decoding, advances them one run_prefill_step at a time. The program's zero-lane mixed round
// already takes MTP prompts: launch_mixed_round accepts an empty decode set (pipeline stages use
// it), and each prompt segment carries its own head view, KV table row and shifted ids, so the
// head is aligned over every segment as in a mixed round beside decoders.
//
// SUROGATE_FORK_SERVE_MTP_PACKED_PREFILL=1 lets an MTP engine take that packed round. Unset or any
// other value: upstream (one prompt a step). Read once per process. With
// SUROGATE_SERVE_MTP_STAGE_TOGETHER=0 (upstream's one prompt per pass) the switch is off as well:
// admission there still stages a prompt with a deferred first chunk on each pass, so prompts longer
// than one window pile up across passes and would otherwise be packed. Results are not bit-identical:
// a packed prompt is cut into chunks by what is left of the round's window, so a recurrent
// (GDN) state and the GEMM shapes of its chunks differ from a lone prefill; greedy tokens can
// change at near-ties, the tolerance #95 accepted for engines without a draft head.
#pragma once

#include <cstdlib>
#include <cstring>

namespace surogate_fork::mtp_packed_prefill {

inline constexpr const char* kSwitch = "SUROGATE_FORK_SERVE_MTP_PACKED_PREFILL";
// Upstream's staging switch, read the way concurrent_executor.h reads it (off only for "0").
inline constexpr const char* kStageTogether = "SUROGATE_SERVE_MTP_STAGE_TOGETHER";

/// Whether the two values enable packing: the switch is exactly "1" and staging together is on.
inline bool enabled_for(const char* raw, const char* stage_together) {
    const bool on = raw != nullptr && std::strcmp(raw, "1") == 0;
    const bool staged = stage_together == nullptr || std::strcmp(stage_together, "0") != 0;
    return on && staged;
}

/// The switch's value, read once.
inline bool enabled() {
    static const bool value = enabled_for(std::getenv(kSwitch), std::getenv(kStageTogether));
    return value;
}

}  // namespace surogate_fork::mtp_packed_prefill
