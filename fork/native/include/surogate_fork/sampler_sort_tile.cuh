// Fork-owned (ledger T148). The tile loop of SUROGATE_FORK_SERVE_SORT_TILE (see sampler_sort_tile.h).
//
// sample_batch_launch (csrc/src/serve/ops/launcher/sampling.cu) calls launch() where upstream calls
// sampling_sort_launch and sampling_wide_kernel; when it returns false (switch off, a call no wider than the tile, or a
// vocabulary that fits one sort tile and books no keys), upstream's two launches run as before. When it returns true
// it has run exactly those two launches once per tile of columns, on views that start at the tile's first column:
// the sort with batch = the tile's width and upstream's row stride (V keys a column), then the wide kernel with one
// block a column of the tile. Order and stream are upstream's; the configs are the ones the caller passes to the sort
// (T127's wide_configs), and T42's select() picks the wide kernel as it does upstream.
#pragma once

#include "surogate_fork/sampler_sort_tile.h"
#include "surogate_fork/sampler_fp32.cuh" // ledger T42: select(sampling_wide_kernel)

#include "core/device.h"
#include "core/tensor.h"
#include "ops/common/sampling_workspace.h"
#include "ops/kernel/sampling_sorted.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace surogate_fork::sort_tile {

/// Upstream's sort and wide draw over tiles of `tile` columns (the last one shorter). `scratch` holds sort keys for
/// at least `tile` columns.
inline void launch_tiles(std::int32_t tile, const sinfer::Tensor& logits, std::int32_t* out, std::int32_t token_domain,
                         const sinfer::ops::SamplingConfig* configs, const std::int32_t* positions,
                         std::int32_t purpose, std::int32_t batch, sinfer::ops::SamplingWorkspace scratch,
                         cudaStream_t stream) {
    using namespace sinfer::ops;
    const std::int32_t physical_rows = logits.ne[0];
    const auto* base                 = static_cast<const __nv_bfloat16*>(logits.data);
    for (std::int32_t first = 0; first < batch; first += tile) {
        const std::int32_t width = std::min(tile, batch - first);
        const auto* columns      = base + static_cast<std::int64_t>(first) * physical_rows;
        sinfer::Tensor view      = logits;
        view.data                = const_cast<__nv_bfloat16*>(columns);
        view.ne[1]               = width;
        const auto* sorted = sampling_sort_launch(view, token_domain, configs + first, nullptr, nullptr, 1, width,
                                                  scratch, static_cast<size_t>(token_domain) * sizeof(unsigned long long),
                                                  stream);
        surogate_fork::sampler::select(sampling_wide_kernel)<<<width, kSamplerBlock, 0, stream>>>(
            columns, sorted, out + first, configs + first, positions + first, purpose, token_domain, physical_rows);
        CUDA_CHECK(cudaGetLastError());
    }
}

/// Called where upstream sorts and draws the wide rows. `scratch` is bound from the layout built with
/// sort_columns(batch) sort columns. Returns false, having launched nothing, when the caller must run upstream's two
/// launches: switch off, a call no wider than the tile, or a vocabulary of one sort tile (no keys are booked).
inline bool launch(const sinfer::Tensor& logits, std::int32_t* out, std::int32_t token_domain,
                   const sinfer::ops::SamplingConfig* configs, const std::int32_t* positions, std::int32_t purpose,
                   std::int32_t batch, sinfer::ops::SamplingWorkspace scratch, cudaStream_t stream) {
    const std::int32_t tile = sort_columns(batch);
    if (tile >= batch || token_domain <= sinfer::ops::kSamplerSortTile) { return false; }
    launch_tiles(tile, logits, out, token_domain, configs, positions, purpose, batch, scratch, stream);
    return true;
}

} // namespace surogate_fork::sort_tile
