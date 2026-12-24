// Fork-owned (ledger T85). The per-lane CUDA graph allowance of an MTP engine at long contexts.
//
// layouts_impl.h (build_sequence_plan) books MTP graph memory as, per exact batch size, the sum
// over topology classes of the largest per-profile figure in each class: 12 MiB when the profile's
// final window (profile.max + 2 x draft_window, capped at the capacity) is at most 4096 tokens,
// 82 MiB above. Every target's mtp_graph_profiles puts its profiles in class 0, so a plan whose
// capacity passes 4096 books 82 MiB a lane: 2.56 GiB at 32 lanes, which PATCHES.md #153 records
// against 289-301 MiB of graphs captured (Qwen3.6-35B-A3B, MTP 2, 32 lanes; GPU not named there).
// The allowance is part of device_reservation_bytes, so an automatic KV capacity gives it up.
//
// SUROGATE_FORK_SERVE_MTP_GRAPH_MIB=N (an integer in [1, 65536]) books N MiB a lane for those
// long-context profiles instead of 82. Unset: upstream's 82. Any other value throws when the first
// engine's construction starts (validate(), called by construct_registered before the weights load,
// whatever the backend). Read once per process. The 12 MiB figure of the short profiles stays, and the class takes the
// larger of the two, so a value under 12 books 12.
//
// The switch acts on a plan only where it lowers what upstream books: an MTP plan whose capacity
// passes 4096 tokens (every target's mtp_graph_profiles ends at capacity - 1, so its last profile
// is a long one) and N < 82 (lowers()). Elsewhere (contexts up to 4096, N >= 82) the allowance is
// upstream's or larger, and the two couplings below stay off, so the plan behaves as upstream
// apart from any larger booking. No arithmetic changes: the switch moves the KV capacity an
// automatic plan resolves to, and whether the engine starts. A different KV capacity can change
// admission and preemption under memory pressure, and with them the batch schedule, so outputs
// are bit-identical at the same batch schedule, not under every load.
//
// A bound that is too small does not pass silently. Upstream already refuses a startup whose
// captured graphs exceed the allowance when the footprint is this process's own (NVML
// attribution) and only warns when it cannot attribute it, because an unattributed figure counts
// every process on the device. Where the switch lowers the allowance, an unattributed excess
// refuses too, and the message names the switch and the bytes a lane the capture took. The price:
// with the switch set, a startup must not overlap another process's allocations on the same
// device (another engine loading), or that process's bytes can refuse it.
//
// Adapter banks: with a draft head, an automatic KV capacity is sized against the free memory read
// before the --enable-lora banks are allocated (runtime::kv_sizing_free_bytes); PATCHES.md #153
// relies on the 82 MiB slack to hold them. Where the switch lowers the allowance, registry.cpp
// sizes the MTP plan after the banks, as upstream does for engines without a draft head
// (kv_sizing_backend), so with --enable-lora the KV is smaller than the freed graph room alone
// would give. lowers() does not look at the graph switch: with --enforce-eager no allowance is
// booked, yet such an MTP plan with N < 82 past 4096 tokens is sized after the banks too (a smaller
// KV, nothing else).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace surogate_fork::mtp_graph_allowance {

inline constexpr const char* kSwitch               = "SUROGATE_FORK_SERVE_MTP_GRAPH_MIB";
inline constexpr std::uint64_t kMiB                = 1024ULL * 1024ULL;
inline constexpr std::uint64_t kUpstreamLongMiB    = 82;
inline constexpr std::uint64_t kMaximumMiB         = 65536;

struct Setting {
    bool overridden        = false;
    std::uint64_t long_mib = kUpstreamLongMiB;
};

/// The switch's value. nullptr is upstream; anything but a decimal integer in [1, kMaximumMiB]
/// throws, naming the switch.
inline Setting parse(const char* raw) {
    if (raw == nullptr) { return {}; }
    const std::string text(raw);
    bool digits = !text.empty() && text.size() <= 6;
    for (const char c : text) { digits = digits && c >= '0' && c <= '9'; }
    const unsigned long long value = digits ? std::strtoull(text.c_str(), nullptr, 10) : 0ULL;
    if (!digits || value < 1 || value > kMaximumMiB) {
        throw std::invalid_argument(std::string(kSwitch) + "='" + text +
                                    "': expected MiB a lane as an integer in [1, 65536]");
    }
    return Setting{true, static_cast<std::uint64_t>(value)};
}

inline const Setting& setting() {
    static const Setting value = [] {
        const Setting parsed = parse(std::getenv(kSwitch));
        if (parsed.overridden) {
            std::fprintf(stderr,
                         "%s=%llu: MTP graphs past 4096 tokens booked at %llu MiB a lane per "
                         "topology class (upstream %llu)\n",
                         kSwitch, static_cast<unsigned long long>(parsed.long_mib),
                         static_cast<unsigned long long>(parsed.long_mib),
                         static_cast<unsigned long long>(kUpstreamLongMiB));
            std::fflush(stderr);
        }
        return parsed;
    }();
    return value;
}

inline bool overridden() { return setting().overridden; }

/// Reads (and prints) the switch at the start of every engine's construction (registry.cpp), so a
/// malformed value refuses before the weights load, also for a backend it does not act on.
inline void validate() { (void)setting(); }

/// The MiB a lane a long-context class books with the switch set: the short profiles' 12 MiB is
/// in every class, and the class takes the larger figure.
inline constexpr std::uint64_t kShortMiB = 12;
inline std::uint64_t booked_long_mib() {
    const std::uint64_t n = setting().long_mib;
    return n < kShortMiB ? kShortMiB : n;
}

/// The bytes a lane a long-context MTP profile books: `upstream_bytes` (82 MiB) unless the switch
/// is set.
inline std::uint64_t long_context_bytes(std::uint64_t upstream_bytes) {
    const Setting& s = setting();
    return s.overridden ? s.long_mib * kMiB : upstream_bytes;
}

/// Whether the switch lowers what an MTP plan of `capacity` tokens books: it holds a profile past
/// 4096 (its last profile ends at capacity - 1 with a final window of `capacity`) and N < 82.
inline bool lowers(std::uint64_t capacity) {
    return overridden() && setting().long_mib < kUpstreamLongMiB && capacity > 4096;
}

/// Whether an excess the driver cannot attribute to this process refuses the startup: only an
/// MTP plan whose allowance the switch lowered (upstream warns and continues).
inline bool refuse_unattributed(bool mtp_plan, std::uint64_t capacity) {
    return mtp_plan && lowers(capacity);
}

/// Appended to the allowance refusal of an MTP plan with the switch set: what was booked, what a
/// lane took, and the two ways out. Empty otherwise, so upstream's message is unchanged.
inline std::string refusal_note(bool mtp_plan, std::uint64_t capacity, std::uint64_t consumed,
                                std::uint64_t lanes, bool attributed) {
    if (!mtp_plan || !lowers(capacity)) { return {}; }
    const std::uint64_t per_lane_mib =
        lanes == 0 ? 0 : (consumed + lanes * kMiB - 1) / (lanes * kMiB);
    std::string note = "; " + std::string(kSwitch) + "=" + std::to_string(setting().long_mib) +
                       " booked " + std::to_string(booked_long_mib()) +
                       " MiB a lane, and the capture took about " + std::to_string(per_lane_mib) +
                       " MiB a lane over " + std::to_string(lanes) +
                       " lanes: raise the value or unset it for upstream's " +
                       std::to_string(kUpstreamLongMiB);
    if (!attributed) {
        note += " (the driver could not attribute the footprint to this process, so the figure "
                "may include other processes on the device)";
    }
    return note;
}

/// The backend an automatic KV capacity is sized for: an MTP plan of `capacity` tokens whose
/// allowance the switch lowered is sized after the adapter banks, like a plan without a draft
/// head, because the slack that held them is smaller. Every other plan keeps its backend.
/// `Backend` is sinfer::SpeculativeBackend (kept a template so this header needs no serve include).
template <class Backend>
Backend kv_sizing_backend(Backend backend, std::uint64_t capacity) {
    return backend == Backend::Mtp && lowers(capacity) ? Backend::None : backend;
}

}  // namespace surogate_fork::mtp_graph_allowance
