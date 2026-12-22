// One-column GGML K-quant (Q4_K, Q5_K, Q6_K) decode in thread blocks of several weight rows
// (ledger T82); see surogate_fork/ggml_decode_rows_policy.h for the switches and the occupancy
// reasoning. T58's ggml_decode_columns_linear (ggml_dense_columns.cu), which upstream's run_dense
// calls for every K-quant launch, hands its one-column calls to ggml_decode_rows_linear;
// fork/native/cmake/fork_native.cmake compiles this file into sinfer_ops.
//
// Each warp runs dense_decode_kernel<Codec>'s body (ops/linear/ggml/ggml_dense_decode.cuh) for its
// row at token 0: the same dense_k_dot<Codec> call on the same pointers and the same store
// expression, so the output bits are upstream's. Only the block a row belongs to and the register
// bound differ; fork/patches/tests/native/test_ggml_decode_rows.py pins the body to upstream's text
// and, with nvcc found, compares the floating-point instruction counts of every instantiation with
// dense_decode_kernel<Codec>'s.

#include "surogate_fork/ggml_decode_rows.h"

#include "core/device.h"
#include "ops/linear/ggml/ggml_dense_decode.cuh"

#include <cstdint>
#include <type_traits>

namespace surogate_fork {
namespace {

namespace gg   = sinfer::ops::detail::ggml;
namespace geom = ggml_decode_rows;

template <class Codec>
inline constexpr bool kIsQ6K = std::is_same_v<Codec, gg::GgmlQ6KPrefill>;

// Rows warps a block; warp w of block b computes row b * Rows + w, as dense_decode_kernel's block
// (b * Rows + w, 0) would.
template <class Codec, int Rows, int Warps>
__global__ __launch_bounds__(geom::threads(Rows), geom::min_blocks(Rows, Warps, kIsQ6K<Codec>))
void dense_decode_rows_kernel(const typename Codec::Block* __restrict__ weights,
                              const std::int8_t* __restrict__ codes, const __half2* __restrict__ ds,
                              int rows, int k, __nv_bfloat16* out, bool accumulate) {
    const std::int64_t wide = geom::warp_row(blockIdx.x, static_cast<int>(threadIdx.x >> 5), Rows);
    if (wide >= rows) { return; }
    const int row = static_cast<int>(wide), token = 0;
    const float acc = gg::dense_k_dot<Codec>(weights + static_cast<std::int64_t>(row) * (k / gg::QK_K),
                                             codes + static_cast<std::int64_t>(token) * k,
                                             ds + static_cast<std::int64_t>(token) * (k / 32), k);
    if ((threadIdx.x & 31) == 0) {
        const auto i = static_cast<std::int64_t>(token) * rows + row;
        out[i]       = __float2bfloat16_rn(acc + (accumulate ? __bfloat162float(out[i]) : 0.0f));
    }
}

template <class Fn>
bool with_codec(gg::GgmlType type, Fn&& fn) {
    switch (type) {
    case gg::GgmlType::Q4_K: fn.template operator()<gg::GgmlQ4KPrefill>(); return true;
    case gg::GgmlType::Q5_K: fn.template operator()<gg::GgmlQ5KPrefill>(); return true;
    case gg::GgmlType::Q6_K: fn.template operator()<gg::GgmlQ6KPrefill>(); return true;
    default: return false;
    }
}

/// Calls fn.operator()<Rows, Warps>() for a built geometry; false for any other.
template <class Fn>
bool with_geometry(std::int32_t rows_per_block, std::int32_t warps, Fn&& fn) {
    const auto at = [&]<int Rows>() {
        switch (warps) {
        case 32: fn.template operator()<Rows, 32>(); return true;
        case 48: fn.template operator()<Rows, 48>(); return true;
        default: return false;
        }
    };
    switch (rows_per_block) {
    case 2: return at.template operator()<2>();
    case 4: return at.template operator()<4>();
    case 8: return at.template operator()<8>();
    default: return false;
    }
}

} // namespace

bool ggml_decode_rows_linear_with(std::int32_t rows_per_block, std::int32_t warps, gg::GgmlType type,
                                  const void* blocks, std::int32_t rows, std::int32_t k,
                                  const std::int8_t* codes, const __half2* ds, __nv_bfloat16* out,
                                  bool accumulate, cudaStream_t stream) {
    if (blocks == nullptr || codes == nullptr || ds == nullptr || out == nullptr || rows <= 0 ||
        k <= 0 || k % gg::QK_K != 0) {
        return false;
    }
    bool launched = false;
    with_codec(type, [&]<class Codec>() {
        launched = with_geometry(rows_per_block, warps, [&]<int Rows, int Warps>() {
            const auto grid = static_cast<unsigned>(geom::grid_blocks(rows, Rows));
            dense_decode_rows_kernel<Codec, Rows, Warps><<<grid, geom::threads(Rows), 0, stream>>>(
                static_cast<const typename Codec::Block*>(blocks), codes, ds, rows, k, out, accumulate);
        });
    });
    return launched;
}

bool ggml_decode_rows_linear(gg::GgmlType type, const void* blocks, std::int32_t rows, std::int32_t k,
                             const std::int8_t* codes, const __half2* ds, std::int32_t tokens,
                             __nv_bfloat16* out, bool accumulate, cudaStream_t stream) {
    if (type != gg::GgmlType::Q4_K && type != gg::GgmlType::Q5_K && type != gg::GgmlType::Q6_K) {
        return false;
    }
    const GgmlDecodeRowsPolicy& policy = ggml_decode_rows_policy();
    if (!ggml_decode_rows_takes(policy, tokens, rows)) { return false; }
    return ggml_decode_rows_linear_with(policy.rows_per_block, policy.warps, type, blocks, rows, k,
                                        codes, ds, out, accumulate, stream);
}

int ggml_decode_rows_blocks_per_sm(std::int32_t rows_per_block, std::int32_t warps, gg::GgmlType type) {
    int blocks = 0;
    with_codec(type, [&]<class Codec>() {
        with_geometry(rows_per_block, warps, [&]<int Rows, int Warps>() {
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks, dense_decode_rows_kernel<Codec, Rows, Warps>, geom::threads(Rows), 0));
        });
    });
    return blocks;
}

} // namespace surogate_fork
