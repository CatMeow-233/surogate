// Weight-once multi-column decode for the fused SwiGLU of a GGML K-quant gate/up pair (ledger T58).
// Upstream's swiglu_decode_launch (ggml_swiglu.cu) calls ggml_decode_columns_swiglu after
// quantising the activation planes; with SUROGATE_SERVE_GGML_DECODE_COLUMNS unset or 0 it returns
// false and upstream's routes run. Each projection is rounded to BF16 before the activation, as
// swiglu_k_dual_kernel, swiglu_k_tile_kernel and swiglu_decode_kernel do. The kernels are in
// ggml_columns_kernels.cuh; fork/native/cmake/fork_native.cmake compiles this file into sinfer_ops.
#include "ggml_columns_kernels.cuh"

#include "surogate_fork/ggml_decode_columns.h"

namespace surogate_fork {

namespace gg = sinfer::ops::detail::ggml;
using namespace ggml_columns;

namespace {

/// Calls fn.operator()<Gate, Up>() for a K-quant pair; a mixed pair only up to four columns,
/// the widest upstream admits for one (swiglu_decode_admits).
template <class Fn>
bool with_pair(gg::GgmlType gate_type, gg::GgmlType up_type, std::int32_t columns, Fn&& fn) {
    if (gate_type != up_type && columns > 4) { return false; }
    bool launched = false;
    with_codec(gate_type, [&]<class Gate>() {
        with_codec(up_type, [&]<class Up>() { launched = fn.template operator()<Gate, Up>(); });
    });
    return launched;
}

template <class Gate, class Up>
inline constexpr int kPairColumns = std::is_same_v<Gate, Up> ? kGgmlDecodeColumnsLimit : 4;

} // namespace

bool ggml_decode_columns_swiglu_with(GgmlDecodeColumnsKernel kernel, std::int32_t rows_per_block,
                                     gg::GgmlType gate_type, const void* gate, gg::GgmlType up_type,
                                     const void* up, std::int32_t rows, std::int32_t k,
                                     const std::int8_t* codes, const __half2* ds,
                                     std::int32_t columns, __nv_bfloat16* out, cudaStream_t stream) {
    if (gate == nullptr || up == nullptr || out == nullptr || !planes_usable(codes, ds, rows, k)) {
        return false;
    }
    return with_pair(gate_type, up_type, columns, [&]<class Gate, class Up>() {
        bool launched = false;
        with_rows_and_kernel(rows_per_block, kernel, [&]<int Rows, bool Lean>() {
            launched = with_columns<kPairColumns<Gate, Up>>(columns, [&]<int Columns>() {
                swiglu_columns_kernel<Gate, Up, Columns, Rows, Lean>
                    <<<(rows + Rows - 1) / Rows, Occupancy<Rows, 2>::kThreads, 0, stream>>>(
                        static_cast<const std::uint8_t*>(gate), static_cast<const std::uint8_t*>(up),
                        codes, ds, rows, k, out);
            });
        });
        return launched;
    });
}

bool ggml_decode_columns_swiglu(gg::GgmlType gate_type, const void* gate, gg::GgmlType up_type,
                                const void* up, std::int32_t rows, std::int32_t k,
                                const std::int8_t* codes, const __half2* ds, std::int32_t tokens,
                                __nv_bfloat16* out, cudaStream_t stream) {
    const GgmlDecodeColumnsPolicy& policy = ggml_decode_columns_policy();
    if (!ggml_decode_columns_takes(policy, tokens, rows)) { return false; }
    return ggml_decode_columns_swiglu_with(policy.kernel, policy.rows_per_block, gate_type, gate,
                                           up_type, up, rows, k, codes, ds, tokens, out, stream);
}

int ggml_decode_columns_swiglu_blocks_per_sm(GgmlDecodeColumnsKernel kernel,
                                             std::int32_t rows_per_block, gg::GgmlType type,
                                             std::int32_t columns) {
    int blocks = 0;
    with_pair(type, type, columns, [&]<class Gate, class Up>() {
        with_rows_and_kernel(rows_per_block, kernel, [&]<int Rows, bool Lean>() {
            with_columns<kPairColumns<Gate, Up>>(columns, [&]<int Columns>() {
                CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                    &blocks, swiglu_columns_kernel<Gate, Up, Columns, Rows, Lean>,
                    Occupancy<Rows, 2>::kThreads, 0));
            });
        });
        return true;
    });
    return blocks;
}

} // namespace surogate_fork
