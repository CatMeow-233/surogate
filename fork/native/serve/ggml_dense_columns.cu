// Weight-once multi-column decode for GGML K-quant (Q4_K, Q5_K, Q6_K) projections (ledger T58).
// Upstream's run_dense (ggml_linear.cu: plain linears, linear_add, the attention projections that
// share one quantisation, the LM head) calls ggml_decode_columns_linear after quantising the
// activation planes; with SUROGATE_SERVE_GGML_DECODE_COLUMNS unset or 0 it returns false and
// upstream's routes run. The kernels are in ggml_columns_kernels.cuh;
// fork/native/cmake/fork_native.cmake compiles this file into sinfer_ops.
#include "ggml_columns_kernels.cuh"

#include "surogate_fork/ggml_decode_columns.h"
#include "surogate_fork/ggml_decode_rows.h" // T82

namespace surogate_fork {

namespace gg = sinfer::ops::detail::ggml;
using namespace ggml_columns;

bool ggml_decode_columns_linear_with(GgmlDecodeColumnsKernel kernel, std::int32_t rows_per_block,
                                     gg::GgmlType type, const void* blocks, std::int32_t rows,
                                     std::int32_t k, const std::int8_t* codes, const __half2* ds,
                                     std::int32_t columns, __nv_bfloat16* out, bool accumulate,
                                     cudaStream_t stream) {
    if (blocks == nullptr || out == nullptr || !planes_usable(codes, ds, rows, k)) { return false; }
    bool launched = false;
    with_codec(type, [&]<class Codec>() {
        with_rows_and_kernel(rows_per_block, kernel, [&]<int Rows, bool Lean>() {
            launched = with_columns<kGgmlDecodeColumnsLimit>(columns, [&]<int Columns>() {
                columns_kernel<Codec, Columns, Rows, Lean>
                    <<<(rows + Rows - 1) / Rows, Occupancy<Rows, 1>::kThreads, 0, stream>>>(
                        static_cast<const typename Codec::Block*>(blocks), codes, ds, rows, k, out,
                        accumulate);
            });
        });
    });
    return launched;
}

bool ggml_decode_columns_linear(gg::GgmlType type, const void* blocks, std::int32_t rows,
                                std::int32_t k, const std::int8_t* codes, const __half2* ds,
                                std::int32_t tokens, __nv_bfloat16* out, bool accumulate,
                                cudaStream_t stream) {
    // T82: run_dense reaches this hook for every K-quant launch; one column goes to the multi-row
    // blocks of SUROGATE_FORK_GGML_DECODE_ROWS (default off: false, upstream's kernel runs).
    if (tokens == 1) {
        return ggml_decode_rows_linear(type, blocks, rows, k, codes, ds, tokens, out, accumulate, stream);
    }
    const GgmlDecodeColumnsPolicy& policy = ggml_decode_columns_policy();
    if (!ggml_decode_columns_takes(policy, tokens, rows)) { return false; }
    return ggml_decode_columns_linear_with(policy.kernel, policy.rows_per_block, type, blocks, rows,
                                           k, codes, ds, tokens, out, accumulate, stream);
}

int ggml_decode_columns_blocks_per_sm(GgmlDecodeColumnsKernel kernel, std::int32_t rows_per_block,
                                      gg::GgmlType type, std::int32_t columns) {
    int blocks = 0;
    with_codec(type, [&]<class Codec>() {
        with_rows_and_kernel(rows_per_block, kernel, [&]<int Rows, bool Lean>() {
            with_columns<kGgmlDecodeColumnsLimit>(columns, [&]<int Columns>() {
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &blocks, columns_kernel<Codec, Columns, Rows, Lean>, Occupancy<Rows, 1>::kThreads, 0));
            });
        });
    });
    return blocks;
}

} // namespace surogate_fork
