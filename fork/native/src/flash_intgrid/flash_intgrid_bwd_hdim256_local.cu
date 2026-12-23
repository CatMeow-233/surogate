// Fork-owned (ledger T115). Head dim 256, a causal sliding window (FA2's Is_local path). The kernel traits are FA2's for GPUs
// with less than 144 KB of opt-in shared memory per block (flash_bwd_launch_template.h, run_mha_bwd_hdim256).
#include "flash_intgrid_bwd.cuh"

namespace FLASH_NAMESPACE {

template <>
void fork_intgrid_run_hdim<256, false>(Fork_intgrid_bwd_params& params, cudaStream_t stream) {
    fork_intgrid_run<Flash_bwd_kernel_traits<256, 64, 32, 8, 4, 1, 2, true, true, cutlass::bfloat16_t>, false>(params, stream);
}

}  // namespace FLASH_NAMESPACE
