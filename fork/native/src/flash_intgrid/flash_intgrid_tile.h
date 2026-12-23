// Fork-owned (ledger T115). Where FlashAttention-2's backward keeps the elements of one dQ tile
// (kBlockM x kHeadDim of one m-block and head), shared by the kernels of flash_intgrid_bwd.cuh and by the
// host check that runs them with FA2's real kernel traits (fork/native/tests/host/flash_intgrid_tile_check.cpp).
//
// Element i of thread tidx's dQ accumulator fragment acc_dq is the MMA C element value_coords(tidx)(i)
// (acc_dq = partition_fragment_C(TiledMmadQ, tile)). FA2's sequence-parallel epilogue adds acc_dq(i) at
// tdQgdQaccum(i), whose tile coordinate is accum_coords(tidx)(i) (GmemTiledCopydQaccumAtomicAdd, 8 x 32
// threads, one value each). The two are different coordinates for almost every element: the accumulator
// buffer holds the tile permuted, and FA2's convert_dQ undoes the permutation by reading through the
// atomic-copy partition and placing through the MMA partition. So a row's scale is chosen by the value's
// coordinate (value_coords), and the conversion reads address accum_coords(i) as value value_coords(i).
#pragma once

#include <cute/tensor.hpp>

namespace surogate_fork::flash_intgrid::tile {

/// Tile coordinates (row, column) of the values of thread tidx's dQ accumulator fragment.
template <typename Kernel_traits>
CUTE_HOST_DEVICE auto value_coords(int tidx) {
    using namespace cute;
    typename Kernel_traits::TiledMmadQ tiled_mma_dq;
    return tiled_mma_dq.get_thread_slice(tidx).partition_C(
        make_identity_tensor(Shape<Int<Kernel_traits::kBlockM>, Int<Kernel_traits::kHeadDim>>{}));
}

/// Tile coordinates (row, column) of the accumulator addresses thread tidx adds its fragment to.
template <typename Kernel_traits>
CUTE_HOST_DEVICE auto accum_coords(int tidx) {
    using namespace cute;
    typename Kernel_traits::GmemTiledCopydQaccumAtomicAdd gmem_tiled_copy_dq_accum;
    return gmem_tiled_copy_dq_accum.get_thread_slice(tidx).partition_D(
        make_identity_tensor(Shape<Int<Kernel_traits::kBlockM>, Int<Kernel_traits::kHeadDim>>{}));
}

}  // namespace surogate_fork::flash_intgrid::tile
