#pragma once

// The device side of ledger T146's fold (surogate_fork/trtllm_moe_chain.h): the output element the
// vendored finalize kernel is instantiated with when it stores the routed sum straight into the FP32
// routed_sum, and the conversion that makes that store upstream's two steps. Included by
// third_party/trtllm_moe/fused_moe/cutlass_backend/cutlass_fused_moe_kernels.cuh, whose gemm2() launches
// finalizeMoeRoutingKernelLauncher<Bf16Widened, ...> instead of <__nv_bfloat16, ...> when the wrapper
// has offered a target (take_fold_target()).
//
// Upstream: finalize sums a token's experts in FP32 (ComputeElem), converts with
// cutlass::NumericArrayConverter<__nv_bfloat16, float, 8> and stores BF16; the wrapper's widen kernel
// then stores __bfloat162float of every element into routed_sum. The fold: the same kernel template,
// so the same loads, the same FP32 sum in the same order, then the same converter, then
// __bfloat162float, stored as 32-bit elements into routed_sum. The finalize loop, the grid and the
// elements per thread do not change: a Bf16Widened is 32 bits wide and the GEMM output is BF16, so
// FINALIZE_ELEM_PER_THREAD stays 128 / 16 = 8 (static_assert below).

#include "surogate_fork/trtllm_moe_chain.h"
#include "surogate_fork/trtllm_moe_chain_policy.h"

#include <cuda_bf16.h>

#include "cutlass/array.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/numeric_types.h"

namespace surogate_fork::trtllm_moe_chain {

/// One routed_sum element as the folded finalize writes it: an FP32 value that holds a BF16 one.
struct Bf16Widened {
    float value;
};
static_assert(sizeof(Bf16Widened) == sizeof(float) && alignof(Bf16Widened) == alignof(float));
static_assert(cutlass::sizeof_bits<Bf16Widened>::value == 32);
static_assert(finalize_elements_per_thread(cutlass::sizeof_bits<Bf16Widened>::value,
                                           cutlass::sizeof_bits<__nv_bfloat16>::value) ==
                  finalize_elements_per_thread(cutlass::sizeof_bits<__nv_bfloat16>::value,
                                               cutlass::sizeof_bits<__nv_bfloat16>::value),
              "the folded finalize must keep upstream's elements per thread");

} // namespace surogate_fork::trtllm_moe_chain

namespace cutlass {

/// FP32 sums -> Bf16Widened: upstream's own float -> __nv_bfloat16 array conversion (the type the
/// unfused finalize instantiates), then the widen kernel's __bfloat162float per element.
template <int N, FloatRoundStyle Round>
struct NumericArrayConverter<surogate_fork::trtllm_moe_chain::Bf16Widened, float, N, Round> {
    using result_type = Array<surogate_fork::trtllm_moe_chain::Bf16Widened, N>;
    using source_type = Array<float, N>;
    static FloatRoundStyle const round_style = Round;

    CUTLASS_HOST_DEVICE
    static result_type convert(source_type const& source) {
        NumericArrayConverter<__nv_bfloat16, float, N, Round> narrow;
        Array<__nv_bfloat16, N> const rounded = narrow(source);
        result_type result;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < N; ++i) { result[i].value = __bfloat162float(rounded[i]); }
        return result;
    }

    CUTLASS_HOST_DEVICE
    result_type operator()(source_type const& s) const { return convert(s); }
};

} // namespace cutlass
