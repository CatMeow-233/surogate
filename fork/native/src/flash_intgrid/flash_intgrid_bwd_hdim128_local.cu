// Fork-owned (ledger T115). Head dim 128, a causal sliding window (FA2's Is_local path). The kernel traits are FA2's for GPUs
// with less than 144 KB of opt-in shared memory per block (flash_bwd_launch_template.h, run_mha_bwd_hdim128).
#include "flash_intgrid_bwd.cuh"

namespace FLASH_NAMESPACE {

template <>
void fork_intgrid_run_hdim<128, false>(Fork_intgrid_bwd_params& params, cudaStream_t stream) {
    fork_intgrid_run<Flash_bwd_kernel_traits<128, 64, 64, 8, 4, 2, 2, true, false, cutlass::bfloat16_t>, false>(params, stream);
}

}  // namespace FLASH_NAMESPACE
