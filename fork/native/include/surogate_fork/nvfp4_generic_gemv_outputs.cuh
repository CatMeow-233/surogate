#pragma once

// The segment output of the fork's one-token NVFP4 GEMV (ledger T46): the `Output` parameter of
// upstream's nvfp4_gemv_kernel (csrc/src/serve/ops/linear/nvfp4/nvfp4_gemv.cuh), which calls
// store(parent_row, token, value) once per weight row from lane 0 of the warp that reduced it.
// A fused parent's rows are consecutive segments (q|k|gate|v, qkv|z), each written to its own
// [rows, T] output, so one launch reads the weight once for all of them. The residual form needs
// nothing new: upstream's Nvfp4AddResidualEpilogue with Nvfp4ContiguousOutput over the residual.
//
// fork/patches/tests/native/test_nvfp4_generic_gemv_fused.py compiles this header on the host
// (with stand-ins for the CUDA qualifiers and the BF16 type) and checks that the kernel's row
// mapping writes every element of every segment exactly once.

#include <cuda_bf16.h>

#include <cstdint>

namespace surogate_fork {

struct Nvfp4GemvSegmentOutput {
    static constexpr int kMax = 4;
    int count = 0;
    std::int32_t end[kMax] = {}; // cumulative row ends from the parent's first row
    __nv_bfloat16* out[kMax] = {};

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token,
                                          float value) const {
        // Constant indices only (an unrolled select, not out[i] with a run-time i), so the
        // struct stays in the kernel's parameter space instead of a copy on the stack.
        __nv_bfloat16* base = out[0];
        std::int32_t begin  = 0;
        std::int32_t rows   = end[0];
#pragma unroll
        for (int segment = 1; segment < kMax; ++segment) {
            if (segment < count && parent_row >= end[segment - 1]) {
                base  = out[segment];
                begin = end[segment - 1];
                rows  = end[segment] - end[segment - 1];
            }
        }
        base[static_cast<std::int64_t>(token) * rows + (parent_row - begin)] =
            __float2bfloat16_rn(value);
    }
};

} // namespace surogate_fork
