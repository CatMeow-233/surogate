// One-token NVFP4 GEMV for generic shapes in linear_add, attn_input_proj and gdn_input_proj
// (ledger T46, serve roadmap R2). The kernel is upstream's nvfp4_gemv_kernel with the generic-K
// geometry and schedule its `linear` route uses (nvfp4_gemv.cu launch_generic); only the output
// forms are the fork's. The switch and the routing rule are in
// fork/native/include/surogate_fork/nvfp4_generic_gemv_fused.h; fork/native/cmake/fork_native.cmake
// compiles this file into sinfer_ops.
#include "surogate_fork/nvfp4_generic_gemv_fused.h"
#include "surogate_fork/nvfp4_generic_gemv_outputs.cuh"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_gemv.cuh"
#include "ops/linear/nvfp4/nvfp4_output.cuh"
#include "ops/linear_add/nvfp4/nvfp4_linear_add_epilogue.cuh"

#include <cuda_bf16.h>

#include <stdexcept>
#include <string>

namespace surogate_fork {
namespace {

using sinfer::DType;
using sinfer::Tensor;
using sinfer::Weight;
namespace detail = sinfer::ops::detail;

bool one_column_bf16(const Tensor& t, std::int32_t rows) {
    return t.dtype == DType::BF16 && t.is_contiguous() && t.ne[0] == rows && t.ne[1] == 1 &&
           t.data != nullptr;
}

void require_problem(const Tensor& x, const Weight& weight, const char* op) {
    if (!nvfp4_generic_gemv_fused_takes(weight.n, weight.k, 1, true, true) ||
        !one_column_bf16(x, weight.k)) {
        throw std::invalid_argument(std::string(op) +
                                    ": the fork GEMV takes one BF16 column of a generic NVFP4 shape");
    }
}

template <std::int32_t K, class Epilogue, class Output>
void launch(const Tensor& x, const Weight& weight, Epilogue epilogue, Output output,
            cudaStream_t stream) {
    using Geometry = detail::Nvfp4GemvKGeometry<K>;
    using Schedule = typename detail::Nvfp4GenericDecodeSchedule<K>::Type;
    static_assert((K % (32 * Schedule::kValuesPerLane)) == 0);
    // The kernel reads its output rows only through the grid: one CTA per kRowsPerCta rows of a
    // 128-row scale tile, as upstream's launch_generic sizes it.
    const int blocks                   = weight.n / Schedule::kRowsPerCta;
    const float inverse_weight_divisor = 1.0F / weight.weight_scale_divisor;
    detail::nvfp4_gemv_kernel<Geometry, Schedule><<<blocks, Schedule::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales), inverse_weight_divisor, epilogue, output);
    CUDA_CHECK(cudaGetLastError());
}

template <class Epilogue, class Output>
void launch_by_k(const Tensor& x, const Weight& weight, Epilogue epilogue, Output output,
                 cudaStream_t stream) {
    switch (weight.k) {
#define SUROGATE_FORK_NVFP4_K_CASE(K)                                                             \
    case K:                                                                                       \
        if constexpr (((K) % 256) == 0) {                                                         \
            launch<K>(x, weight, epilogue, output, stream);                                       \
            return;                                                                               \
        }                                                                                         \
        break;
        SINFER_NVFP4_FOR_EACH_ACTIVATION_K(SUROGATE_FORK_NVFP4_K_CASE)
#undef SUROGATE_FORK_NVFP4_K_CASE
    default:
        break;
    }
    throw std::invalid_argument("nvfp4 fork GEMV: no GEMV for this K");
}

} // namespace

void nvfp4_generic_gemv_add_residual(const Tensor& x, const Weight& weight, Tensor& residual,
                                     cudaStream_t stream) {
    require_problem(x, weight, "nvfp4 linear_add (fork GEMV)");
    if (!one_column_bf16(residual, weight.n)) {
        throw std::invalid_argument("nvfp4 linear_add (fork GEMV): residual must be [n, 1] BF16");
    }
    auto* out = static_cast<__nv_bfloat16*>(residual.data);
    launch_by_k(x, weight, detail::Nvfp4AddResidualEpilogue{out, weight.n},
                detail::Nvfp4ContiguousOutput{out, weight.n}, stream);
}

void nvfp4_generic_gemv_segments(const Tensor& x, const Weight& weight, Tensor* const* outputs,
                                 int count, cudaStream_t stream) {
    require_problem(x, weight, "nvfp4 projection (fork GEMV)");
    if (outputs == nullptr || count < 1 || count > Nvfp4GemvSegmentOutput::kMax) {
        throw std::invalid_argument("nvfp4 projection (fork GEMV): one to four outputs");
    }
    Nvfp4GemvSegmentOutput segments;
    std::int32_t end = 0;
    for (int i = 0; i < count; ++i) {
        const Tensor* out = outputs[i];
        if (out == nullptr || out->ne[0] <= 0 || !one_column_bf16(*out, out->ne[0])) {
            throw std::invalid_argument("nvfp4 projection (fork GEMV): outputs must be [rows, 1] BF16");
        }
        end += out->ne[0];
        segments.end[i] = end;
        segments.out[i] = static_cast<__nv_bfloat16*>(out->data);
    }
    segments.count = count;
    if (end != weight.n) {
        throw std::invalid_argument("nvfp4 projection (fork GEMV): segments do not cover the weight");
    }
    launch_by_k(x, weight, detail::Nvfp4IdentityEpilogue{}, segments, stream);
}

} // namespace surogate_fork
