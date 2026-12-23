// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Tensor-level entry of fork ledger T110 (see surogate_fork/fp8_bs_dispatch.h): maps the dispatcher's Tensors to
// a surogate_fork::fp8_bs::Problem and calls the unit-scale CUTLASS kernel. Host code only.

#include "surogate_fork/fp8_bs_dispatch.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <string>
#include <string_view>

#include "surogate_fork/fp8_bs_gemm.h"
#include "utilities/tensor.h"

namespace surogate_fork::fp8_bs {

namespace {

Operand operand_of(ETensorDType t) {
    return t == ETensorDType::FP8_E4M3 ? Operand::E4M3 : t == ETensorDType::FP8_E5M2 ? Operand::E5M2 : Operand::Other;
}

Output output_of(ETensorDType t) {
    return t == ETensorDType::BF16 ? Output::BF16 : t == ETensorDType::FP32 ? Output::FP32 : Output::Other;
}

bool trace_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SUROGATE_FORK_FP8_GEMM_TRACE");
        return v && std::string_view(v) == "1";
    }();
    return on;
}

void trace(const std::string& line) {
    static std::mutex mutex;
    static std::set<std::string> seen;
    std::lock_guard<std::mutex> lock(mutex);
    if (seen.insert(line).second) {
        std::fprintf(stderr, "[fp8 gemm] %s\n", line.c_str());
    }
}

}  // namespace

bool try_tensor_matmul(Tensor& c,
                       const Tensor& a,
                       const Tensor& b,
                       bool has_bias,
                       const float* scale_a,
                       const float* scale_b,
                       int M,
                       int N,
                       int K,
                       EMMTranspose mode,
                       bool accumulate,
                       cudaStream_t stream) {
    // Only FP8 x FP8: every other call returns before the switch is even read.
    if (a.DType != ETensorDType::FP8_E4M3 && a.DType != ETensorDType::FP8_E5M2) {
        return false;
    }
    if (selected_backend() != Backend::CutlassBs) {
        return false;
    }
    Problem p;
    p.m = M;
    p.n = N;
    p.k = K;
    p.trans_a = mode == EMMTranspose::TN || mode == EMMTranspose::TT;
    p.trans_b = mode == EMMTranspose::NT || mode == EMMTranspose::TT;
    p.a = operand_of(a.DType);
    p.b = operand_of(b.DType);
    p.d = output_of(c.DType);
    p.has_bias = has_bias;
    p.has_scales = scale_a != nullptr && scale_b != nullptr;
    p.a_ptr = reinterpret_cast<std::uintptr_t>(a.Data);
    p.b_ptr = reinterpret_cast<std::uintptr_t>(b.Data);
    p.d_ptr = reinterpret_cast<std::uintptr_t>(c.Data);
    if (const char* why = eligibility(p)) {
        if (trace_enabled()) {
            trace(std::string("cuBLASLt kept: ") + why);
        }
        return false;
    }
    if (!runnable_on_current_device()) {
        if (trace_enabled()) {
            trace("cuBLASLt kept: no sm_120a/sm_120f image of the kernel for this device (not 12.x, or a build with "
                  "only older PTX)");
        }
        return false;
    }
    const bool ran = gemm(p, a.Data, b.Data, c.Data, scale_a, scale_b, accumulate, stream);
    if (trace_enabled()) {
        trace(ran ? std::string("cutlass_bs ran (first call: m=") + std::to_string(M) + " n=" + std::to_string(N) +
                        " k=" + std::to_string(K) + ")"
                  : std::string("cuBLASLt kept: the kernel declined (CUTLASS rejected the arguments)"));
    }
    return ran;
}

}  // namespace surogate_fork::fp8_bs
