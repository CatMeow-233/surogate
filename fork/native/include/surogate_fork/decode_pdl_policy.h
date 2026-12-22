#pragma once

// Programmatic dependent launch on the in-house GGUF decode chain (ledger T89): the CUDA-free part,
// compiled by the kernels' translation unit and by the host check
// (fork/native/tests/host/decode_pdl_check.cpp). See surogate_fork/decode_pdl.h for the switch, the
// kernels it covers and the ordering argument.

#include <cstdint>
#include <cstring>

namespace surogate_fork::decode_pdl {

/// The widest call a hook takes: decode rounds, MTP verify and narrow rounds (at most 8 columns).
/// Wider calls (prefill) keep upstream's plain launches: their neighbours are tile and MMA kernels
/// that never trigger, so a dependent launch there would only add an unmeasured variable.
inline constexpr std::int64_t kMaxTokens = 8;

/// The switch value that turns the launches on: exactly "1". Unset, "0" or anything else is off.
[[nodiscard]] inline bool switch_value_on(const char* raw) noexcept {
    return raw != nullptr && std::strcmp(raw, "1") == 0;
}

/// Whether a call of `tokens` columns (or rows, for a norm over [d, tokens]) is a decode width.
[[nodiscard]] constexpr bool decode_width(std::int64_t tokens) noexcept {
    return tokens >= 1 && tokens <= kMaxTokens;
}

/// The kernel kinds the switch converts; LaunchCounts has one counter per kind.
enum class Kind : int {
    RmsNormCta = 0,  // rmsnorm_cta_bf16x2_kernel twin (Plain, Offset; blocks 128, 256, 512)
    RmsNormD2048,    // rmsnorm_d2048_bf16x2_kernel twin (Plain)
    Q8Planes,        // quantize_q8_1_planes_kernel twin
    DenseDecode,     // dense_decode_kernel<Codec> twin (Q4_K, Q5_K, Q6_K)
    SwigluDecode,    // swiglu_decode_kernel<Gate, Up, 2> twin (K-quant pairs)
    FusedRanges,     // T62's dense_decode_ranges_kernel, dependent instantiation
    FusedNormQ8,     // T63's rmsnorm_q8 kernels, dependent instantiation
    Count,
};
inline constexpr int kKinds = static_cast<int>(Kind::Count);

/// The block sizes the norm twin is instantiated for: those launch_rmsnorm_cta is called with.
[[nodiscard]] constexpr bool norm_block(int block) noexcept {
    return block == 128 || block == 256 || block == 512;
}

/// launch_rmsnorm's register budget for each CTA block size (kRmsCtaMaxPairs in rmsnorm.cu).
[[nodiscard]] constexpr int norm_max_pairs(int block) noexcept { return block == 512 ? 8 : 6; }

} // namespace surogate_fork::decode_pdl
