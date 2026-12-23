// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Per-tensor FP8 GEMM on the sm_120 block-scaled matrix instruction with unit scales (fork ledger T110).
//
// SUROGATE_FORK_FP8_GEMM selects the backend of every per-tensor FP8 x FP8 matmul that goes through the Tensor
// dispatcher matmul(Tensor&, ...) in csrc/src/kernels/kernels.cpp, which is where the fp8-hybrid recipe's forward
// (E4M3 x E4M3), input gradient and weight gradient (E4M3 x E5M2) land (fp8_hybrid_recipe.cpp):
//   cublaslt   (default, also unset or empty) cuBLASLt, upstream's path, unchanged;
//   cutlass_bs CUTLASS 4.x sm_120 TMA warp-specialized GEMM whose MMA atom is the block-scaled instruction with
//              UE8M0 scales fixed to 2^0 (surogate_fork/fp8_unit_scale_mma.cuh); the two per-tensor scales are
//              folded into the epilogue as alpha = scale_a * scale_b, then D = alpha * acc + beta * C in FP32 and
//              one rounding to the output type, as cuBLASLt does.
// Results: within tolerance of cuBLASLt, not bit-identical (another tile shape and K order). The unit-scale
// instruction itself returns the plain instruction's bits (CUTLASS issue 3732, measured on an RTX 5080);
// fork/native/bench/fp8-rate checks that on the card.
//
// A call the kernel does not cover falls back to cuBLASLt unchanged (eligibility() below, the only rules):
// not TN (both operands K-contiguous), a bias, K % 16 != 0 (TMA rows of 16 bytes), M not a multiple of the
// output's 16-byte vector (8 BF16, 4 FP32), a pointer not 16-byte aligned, operand types other than
// E4M3 x E4M3 or E4M3 x E5M2, an FP32 output with an E5M2 operand, a null scale pointer; and, checked at run time
// once per device (runnable_on_current_device), a device other than compute capability 12.x or a build whose image
// for this device lacks the real sm_120 kernels (only older PTX, e.g. CMAKE_CUDA_ARCHITECTURES=89: the driver would
// JIT CUTLASS's trapping stubs; surogate_fork/fp8_bs_arch.cuh).
//
// This header is host-only (no CUDA headers), so fork/native/tests/host/fp8_bs_check.cpp compiles the policy.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace surogate_fork::fp8_bs {

enum class Backend {
    CublasLt,
    CutlassBs,
    Invalid
};

/// SUROGATE_FORK_FP8_GEMM's value: nullptr, "" and "cublaslt" are cuBLASLt, "cutlass_bs" the CUTLASS kernel,
/// anything else Invalid (the caller warns once and keeps cuBLASLt).
inline Backend backend_from_value(const char* value) {
    if (!value || !*value) {
        return Backend::CublasLt;
    }
    const std::string_view v(value);
    if (v == "cublaslt") {
        return Backend::CublasLt;
    }
    if (v == "cutlass_bs") {
        return Backend::CutlassBs;
    }
    return Backend::Invalid;
}

enum class Operand {
    E4M3,
    E5M2,
    Other
};
enum class Output {
    BF16,
    FP32,
    Other
};

/// One call of matmul_cublaslt as the Tensor dispatcher makes it: column-major D (m x n, ldc = m) =
/// op(A) (m x k) * op(B) (k x n), with A stored k x m (lda = k) under trans_a and B k x n (ldb = k) without trans_b.
struct Problem {
    int m = 0;
    int n = 0;
    int k = 0;
    bool trans_a = true;
    bool trans_b = false;
    Operand a = Operand::Other;
    Operand b = Operand::Other;
    Output d = Output::Other;
    bool has_bias = false;
    bool has_scales = true;  // both scale pointers non-null
    std::uintptr_t a_ptr = 0;
    std::uintptr_t b_ptr = 0;
    std::uintptr_t d_ptr = 0;
};

/// Bytes of one output element, 0 for an unsupported output type.
inline int output_bytes(Output d) {
    return d == Output::BF16 ? 2 : d == Output::FP32 ? 4 : 0;
}

/// nullptr when the CUTLASS kernel computes the problem exactly as cuBLASLt would be asked to, otherwise the
/// reason it is left to cuBLASLt.
inline const char* eligibility(const Problem& p) {
    if (p.m <= 0 || p.n <= 0 || p.k <= 0) {
        return "empty problem";
    }
    if (!p.trans_a || p.trans_b) {
        return "not TN: an operand is not K-contiguous";
    }
    if (p.has_bias) {
        return "bias epilogue";
    }
    if (!p.has_scales) {
        return "a scale pointer is null";
    }
    if (p.a != Operand::E4M3 || (p.b != Operand::E4M3 && p.b != Operand::E5M2)) {
        return "operand types other than E4M3 x E4M3 or E4M3 x E5M2";
    }
    const int out_bytes = output_bytes(p.d);
    if (out_bytes == 0) {
        return "output type other than BF16 or FP32";
    }
    if (p.d == Output::FP32 && p.b != Operand::E4M3) {
        return "FP32 output with an E5M2 operand (the dispatcher has no such call)";
    }
    if (p.k % 16 != 0) {
        return "K is not a multiple of 16 (TMA rows of 16 bytes)";
    }
    if ((static_cast<long long>(p.m) * out_bytes) % 16 != 0) {
        return "M is not a multiple of the output's 16-byte vector";
    }
    if ((p.a_ptr | p.b_ptr | p.d_ptr) % 16 != 0) {
        return "a pointer is not 16-byte aligned";
    }
    return nullptr;
}

/// The backend this process uses, read once from SUROGATE_FORK_FP8_GEMM.
Backend selected_backend();

/// Launches D = scale_a * scale_b * op(A) op(B) + (accumulate ? D : 0) on `stream` with the unit-scale kernel and
/// returns true, or returns false having launched nothing (eligibility() fails, runnable_on_current_device() is
/// false, or CUTLASS rejects the arguments). Pointers are device pointers;
/// a_type/b_type/d_type use the enums above. Capture-safe: no allocation, no synchronization.
bool gemm(const Problem& problem,
          const void* a,
          const void* b,
          void* d,
          const float* scale_a,
          const float* scale_b,
          bool accumulate,
          void* stream);

/// True when the compiler knew sm_120 (CUDA 12.8+). It says nothing about the image a device loads: see
/// runnable_on_current_device().
bool kernels_built();

/// True when the current device is compute capability 12.x and the image the driver loads for it carries the real
/// sm_120 kernels (an sm_120a or sm_120f cubin, or matching PTX), read once per device without a launch (capture-safe).
/// False for a build that only carries older PTX: CUTLASS's kernels are trapping stubs there.
bool runnable_on_current_device();

}  // namespace surogate_fork::fp8_bs
