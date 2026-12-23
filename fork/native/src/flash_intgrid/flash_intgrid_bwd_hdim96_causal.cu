// Fork-owned (ledger T115). Head dim 96, causal attention. The kernel traits are FA2's for GPUs
// with less than 144 KB of opt-in shared memory per block (flash_bwd_launch_template.h, run_mha_bwd_hdim96).
#include "flash_intgrid_bwd.cuh"

namespace FLASH_NAMESPACE {

template <>
void fork_intgrid_run_hdim<96, true>(Fork_intgrid_bwd_params& params, cudaStream_t stream) {
    fork_intgrid_run<Flash_bwd_kernel_traits<96, 64, 128, 8, 2, 4, 4, true, false, cutlass::bfloat16_t>, true>(params, stream);
}

}  // namespace FLASH_NAMESPACE
