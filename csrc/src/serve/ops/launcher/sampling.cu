// Implements: include/sinfer/ops/sampling.h
// Match: validated contiguous BF16/I32 tensors and a shared-layout workspace.
// Algorithm assumptions: launcher and kernels use sampler_multiblock_ok() from
// the same layout authority, so exactly one finite route owns each shape.
#include "ops/launcher/sampling.h"

#include "ops/common/math.h"
#include "ops/kernel/sampling.cuh"
#include "core/device.h"
#include "surogate_fork/sampler_fp32.cuh" // ledger T42
#include "surogate_fork/sampler_bounded.cuh" // ledger T127
#include "surogate_fork/sampler_split_row.cuh" // ledger T128
#include "surogate_fork/sampler_sort_tile.cuh" // fork ledger T148

namespace sinfer::ops::detail {

void sampling_update_greedy_targets_launch(const Tensor& logits, Tensor& targets,
                                           std::int32_t token_domain, const SamplingConfig* configs,
                                           cudaStream_t stream) {
    sampling_update_greedy_targets_kernel<<<dim3(logits.ne[1], logits.ne[2]), kSamplerBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), static_cast<std::int32_t*>(targets.data),
        configs, token_domain, logits.ne[0], logits.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t sampling_workspace_exact_bytes(std::int32_t token_domain, std::int32_t columns) {
    return make_sampling_workspace_layout(token_domain, columns,
                                          surogate_fork::sort_tile::sort_columns(columns)).bytes + // fork ledger T148
           surogate_fork::bounded::workspace_bytes(token_domain, columns, sizeof(SamplingConfig)) + // ledger T127
           surogate_fork::split_row::workspace_bytes(token_domain, columns); // ledger T128
}

void sample_batch_launch(const Tensor& logits, Tensor& out, std::int32_t token_domain,
                         const SamplingConfig* configs, const Tensor& logical_positions,
                         std::int32_t purpose, DeviceSpan workspace, cudaStream_t stream) {
    const std::int32_t physical_rows     = logits.ne[0];
    const std::int32_t batch             = logits.ne[1];
    const auto* positions                = static_cast<const std::int32_t*>(logical_positions.data);
    const SamplingWorkspaceLayout layout = make_sampling_workspace_layout(
        token_domain, batch, surogate_fork::sort_tile::sort_columns(batch)); // fork ledger T148
    const SamplingWorkspace scratch = layout.bind(workspace);
    // ledger T127: rows the bounded top-128 route certifies leave the sort; wide_configs masks them.
    const std::size_t bounded_offset = layout.bytes;
    const SamplingConfig* wide_configs = surogate_fork::bounded::prepare(
        static_cast<const __nv_bfloat16*>(logits.data), physical_rows, token_domain, configs, positions, purpose,
        batch, workspace, bounded_offset, stream);
    // fork ledger T148: SUROGATE_FORK_SERVE_SORT_TILE=T runs the sort and the wide draw per tile of T columns.
    if (!surogate_fork::sort_tile::launch(logits, static_cast<int32_t*>(out.data), token_domain, wide_configs,
                                          positions, purpose, batch, scratch, stream)) {
    const auto* sorted = sampling_sort_launch(logits, token_domain, wide_configs, nullptr, nullptr,
        1, batch, scratch, static_cast<size_t>(token_domain) * sizeof(unsigned long long), stream);
    surogate_fork::sampler::select(sampling_wide_kernel)<<<batch, kSamplerBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), sorted, static_cast<int32_t*>(out.data), wide_configs,
        positions, purpose, token_domain, physical_rows);
    CUDA_CHECK(cudaGetLastError());
    }
    surogate_fork::bounded::commit(static_cast<std::int32_t*>(out.data), token_domain, configs, batch, workspace,
                                   bounded_offset, stream); // ledger T127
    // Rows that asked for no truncation are drawn from the whole vocabulary. Which
    // rows those are is a property of the device-resident configs, so the choice is
    // made per column inside the kernels rather than here: this launch handles the
    // untruncated columns and returns immediately for the rest, and the candidate
    // routes below do the reverse. Always launched, so a captured graph records the
    // same node set whatever a later round happens to ask for.
    // ledger T128: SUROGATE_SERVE_SAMPLER_SPLIT_ROW=1 draws these rows over several CTAs a row instead.
    if (!surogate_fork::split_row::launch(static_cast<const __nv_bfloat16*>(logits.data),
            static_cast<std::int32_t*>(out.data), configs, positions, purpose, token_domain, physical_rows, batch,
            workspace, bounded_offset + surogate_fork::bounded::workspace_bytes(token_domain, batch,
                                                                                sizeof(SamplingConfig)),
            stream)) {
    sampling_full_vocab_kernel<<<static_cast<unsigned int>(batch), kSamplerBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), static_cast<std::int32_t*>(out.data),
        configs, positions, purpose, token_domain, physical_rows);
    CUDA_CHECK(cudaGetLastError());
    }
    if (!layout.multiblock) {
        sample_row_kernel<<<static_cast<unsigned int>(batch), kSamplerBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits.data), static_cast<std::int32_t*>(out.data),
            configs, positions, purpose, token_domain, physical_rows);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int32_t partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const std::int32_t groups         = sampler_group_count(partial_blocks);
    const unsigned int partial_grid = sampling_resident_grid(
        sampling_partial_topk_kernel, static_cast<std::int64_t>(partial_blocks) * batch);
    sampling_partial_topk_kernel<<<partial_grid, kSamplerBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), configs, token_domain, physical_rows,
        batch, scratch);
    CUDA_CHECK(cudaGetLastError());
    const std::int32_t greedy_chunks = div_up(token_domain, kSamplerGreedyChunkItems);
    sampling_greedy_kernel<<<dim3(static_cast<unsigned int>(greedy_chunks),
                                  static_cast<unsigned int>(batch)), kSamplerBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), static_cast<std::int32_t*>(out.data),
        configs, token_domain, physical_rows, greedy_chunks, scratch);
    CUDA_CHECK(cudaGetLastError());
    const dim3 group_grid(static_cast<unsigned int>(groups), static_cast<unsigned int>(batch));
    sampling_group_finalize_sample_kernel<<<group_grid, kSamplerGroupBlock, 0, stream>>>(
        static_cast<std::int32_t*>(out.data), configs, positions, purpose, token_domain,
        partial_blocks, groups, scratch);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace sinfer::ops::detail
