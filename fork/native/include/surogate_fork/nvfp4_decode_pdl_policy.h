#pragma once

// Programmatic dependent launch of the one-token NVFP4 GEMVs (ledger T145): the CUDA-free part,
// compiled by the twins (surogate_fork/nvfp4_decode_pdl.cuh), the switch's translation unit and the
// host check (fork/native/tests/host/nvfp4_decode_pdl_check.cpp). See surogate_fork/nvfp4_decode_pdl.h
// for the switch, the kernels it covers and the ordering argument.

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define SUROGATE_FORK_NVFP4_PDL_HD __host__ __device__ __forceinline__
#else
#define SUROGATE_FORK_NVFP4_PDL_HD inline
#endif

namespace surogate_fork::nvfp4_decode_pdl {

inline constexpr const char* kSwitch = "SUROGATE_FORK_SERVE_NVFP4_DECODE_PDL";

/// What the switch selects. Off: upstream's plain launches. Wait: the twins wait (and trigger) as
/// their first statement. Prefetch: before the wait they also issue prefetch.global.L2 for the code
/// bytes of the weight rows their warp reads.
enum class Mode : int { Off = 0, Wait = 1, Prefetch = 2 };

/// Unset, "" or "0": Off; "1": Wait; "2": Prefetch. False (and `mode` untouched) for any other value:
/// the caller refuses it.
[[nodiscard]] inline bool parse_mode(const char* raw, Mode& mode) noexcept {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") == 0) {
        mode = Mode::Off;
        return true;
    }
    if (std::strcmp(raw, "1") == 0) {
        mode = Mode::Wait;
        return true;
    }
    if (std::strcmp(raw, "2") == 0) {
        mode = Mode::Prefetch;
        return true;
    }
    return false;
}

/// The kernel kinds the switch converts; LaunchCounts has one counter per kind.
enum class Kind : int {
    Gemv = 0,   // nvfp4_gemv_kernel<Geometry, Schedule, Epilogue, Output>: six launch sites
    SwigluGemv, // nvfp4_linear_swiglu_decode_kernel (the 27B's gate|up GEMV with SiLU(gate) * up)
    Count,
};
inline constexpr int kKinds = static_cast<int>(Kind::Count);

// ------------------------------------------------------------------------------ weight prefetch
// prefetch.global.L2 names one byte; the hardware fetches the L2 line that holds it. Each lane of a
// warp takes every 32nd 128-byte step of a row from the row's first byte on, and lane 0 also takes the
// row's last byte, so every line a row touches is named whatever the row's alignment (the host check
// proves it for every 16-byte alignment). A larger line only fetches more; a smaller one (32-byte
// sectors) would leave gaps, which costs speed, never a value.
inline constexpr int kPrefetchStep  = 128;
inline constexpr int kPrefetchLanes = 32;

/// How many steps lane `lane` takes in a row of `bytes` bytes.
[[nodiscard]] SUROGATE_FORK_NVFP4_PDL_HD constexpr int prefetch_steps(int bytes, int lane) noexcept {
    const int first = lane * kPrefetchStep;
    return first < bytes ? (bytes - first + kPrefetchLanes * kPrefetchStep - 1) / (kPrefetchLanes * kPrefetchStep)
                         : 0;
}

/// The byte offset, from the row's first byte, of lane `lane`'s step `step`.
[[nodiscard]] SUROGATE_FORK_NVFP4_PDL_HD constexpr int prefetch_offset(int lane, int step) noexcept {
    return lane * kPrefetchStep + step * kPrefetchLanes * kPrefetchStep;
}

// Which weight rows a warp reads: the same arithmetic as the upstream kernels' row mapping (the host
// check compares the two over whole grids; the pytest pins the upstream kernels by digest). A wrong
// row here only prefetches a line nobody reads.

/// nvfp4_gemv_kernel: CTA `block` covers rows_per_cta rows of one 128-row tile, in the tile's
/// (row mod 32, row / 32) interleave; warp `warp` owns rows_per_warp consecutive flat rows of it.
[[nodiscard]] SUROGATE_FORK_NVFP4_PDL_HD constexpr int gemv_row(int block, int warp, int local_row, int rows_per_cta,
                                     int rows_per_warp) noexcept {
    const int ctas_per_m128 = 128 / rows_per_cta;
    const int m_tile        = block / ctas_per_m128;
    const int cta_in_tile   = block - m_tile * ctas_per_m128;
    const int rmod_base     = cta_in_tile * (rows_per_cta / 4);
    const int flat_row      = warp * rows_per_warp + local_row;
    return m_tile * 128 + rmod_base + flat_row / 4 + (flat_row & 3) * 32;
}

/// nvfp4_linear_swiglu_decode_kernel: warp `warp` of CTA `block` reads one gate row and the up row
/// `intermediate` rows below it (local_row 0 and 1).
[[nodiscard]] SUROGATE_FORK_NVFP4_PDL_HD constexpr int swiglu_row(int block, int warp, int local_row, int warps_per_cta,
                                       int intermediate) noexcept {
    const int ctas_per_m128 = 128 / warps_per_cta;
    const int m_tile        = block / ctas_per_m128;
    const int cta_in_tile   = block - m_tile * ctas_per_m128;
    const int flat_pair     = cta_in_tile * warps_per_cta + warp;
    const int gate_row      = m_tile * 128 + (flat_pair >> 2) + (flat_pair & 3) * 32;
    return local_row == 0 ? gate_row : gate_row + intermediate;
}

} // namespace surogate_fork::nvfp4_decode_pdl
