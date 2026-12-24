#pragma once

// The fused-MoE launch chain (ledger T146): the CUDA-free part, compiled by the switch's translation
// unit (fork/native/serve/trtllm_moe_chain.cu), by the vendored runner's hook
// (surogate_fork/trtllm_moe_fold.cuh) and by the host check
// (fork/native/tests/host/trtllm_moe_chain_check.cpp). See surogate_fork/trtllm_moe_chain.h for the
// switch, what each bit changes and why the outputs keep their bits.

#include <cstdint>
#include <cstring>

namespace surogate_fork::trtllm_moe_chain {

inline constexpr const char* kSwitch = "SUROGATE_FORK_SERVE_TRTLLM_MOE_CHAIN";

/// What the switch selects. Two independent bits: `pdl` passes enable_pdl = true to the vendored
/// runner's runMoe for every served round; `fold` lets its unfused finalize kernel store the routed
/// sum straight into the FP32 `routed_sum` (rounded to BF16 first) instead of the BF16 staging block
/// that the wrapper's widen kernel then converts.
struct Mode {
    bool pdl  = false;
    bool fold = false;

    [[nodiscard]] constexpr bool any() const noexcept { return pdl || fold; }
};

/// Unset, "" or "0": off; "1": pdl; "2": fold; "3": both. False (and `mode` untouched) for any other
/// value: the caller refuses it.
[[nodiscard]] inline bool parse_mode(const char* raw, Mode& mode) noexcept {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") == 0) {
        mode = Mode{};
        return true;
    }
    if (raw[1] != '\0' || raw[0] < '1' || raw[0] > '3') { return false; }
    const int bits = raw[0] - '0';
    mode           = Mode{(bits & 1) != 0, (bits & 2) != 0};
    return true;
}

/// FINALIZE_ELEM_PER_THREAD of the vendored finalize kernels: 128 bits over the narrower of the
/// output and the GEMM output element. The folded store's element is 32 bits wide, so with BF16 GEMM
/// output the kernel keeps upstream's 8 elements per thread, its grid and its loop.
[[nodiscard]] constexpr int finalize_elements_per_thread(int output_bits, int gemm_output_bits) noexcept {
    return 128 / (output_bits < gemm_output_bits ? output_bits : gemm_output_bits);
}

/// The value the fold stores for one FP32 sum, as a host model: round to BF16 to nearest even (the
/// finalize kernel's conversion), then widen (the widen kernel's __bfloat162float, a 16-bit shift).
/// A NaN becomes cuda_bf16.h's host NaN, 0x7fff. The device code does not use this function: it calls
/// the conversion upstream's finalize calls (cutlass::NumericArrayConverter<__nv_bfloat16, float, N>)
/// and then __bfloat162float, so whatever the GPU's conversion does with a NaN, the fold does too. The
/// host check compares this model with cuda_bf16.h's host conversions over every FP32 pattern.
[[nodiscard]] constexpr std::uint32_t bf16_widened_bits(std::uint32_t bits) noexcept {
    if ((bits & 0x7fffffffu) > 0x7f800000u) { return 0x7fff0000u; }
    const std::uint32_t lsb = (bits >> 16) & 1u;
    return (bits + 0x7fffu + lsb) & 0xffff0000u;
}

} // namespace surogate_fork::trtllm_moe_chain
