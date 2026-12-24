// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// Fork ledger T137: the row gather of a split embedding update (surogate_fork/cpu_embed_split.h has the design).
#include "surogate_fork/cpu_embed_split.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

#include "surogate_fork/cpu_step_pipeline.h"
#include "utilities/tensor.h"
#include "utilities/utils.h"

namespace surogate_fork::cpu_embed_split {

namespace {

// One block per token (grid-stride): the row the token names, 16 bytes per load where the row allows it. Rows that
// several tokens name are written more than once with the same bytes.
__global__ void copy_rows_kernel(std::byte* __restrict__ work,
                                 const std::byte* __restrict__ master,
                                 const std::int32_t* __restrict__ ids,
                                 long n_ids,
                                 long rows,
                                 long row_bytes) {
    const bool vec = row_bytes % 16 == 0 && reinterpret_cast<std::uintptr_t>(work) % 16 == 0 &&
                     reinterpret_cast<std::uintptr_t>(master) % 16 == 0;
    for (long t = blockIdx.x; t < n_ids; t += gridDim.x) {
        const std::int32_t id = ids[t];
        if (id < 0 || id >= rows) continue;
        const std::byte* src = master + static_cast<long>(id) * row_bytes;
        std::byte* dst = work + static_cast<long>(id) * row_bytes;
        if (vec) {
            const auto* s4 = reinterpret_cast<const uint4*>(src);
            auto* d4 = reinterpret_cast<uint4*>(dst);
            for (long j = threadIdx.x; j < row_bytes / 16; j += blockDim.x)
                d4[j] = s4[j];
        } else {
            for (long j = threadIdx.x; j < row_bytes; j += blockDim.x)
                dst[j] = src[j];
        }
    }
}

// The same rows with a dtype conversion: static_cast<Dst>(Src), the expression of convert_dtype_kernel
// (csrc/src/kernels/convert.cu), so each element has convert_to_work's bits.
template <class Src, class Dst>
__global__ void convert_rows_kernel(Dst* __restrict__ work,
                                    const Src* __restrict__ master,
                                    const std::int32_t* __restrict__ ids,
                                    long n_ids,
                                    long rows,
                                    long width) {
    for (long t = blockIdx.x; t < n_ids; t += gridDim.x) {
        const std::int32_t id = ids[t];
        if (id < 0 || id >= rows) continue;
        const Src* src = master + static_cast<long>(id) * width;
        Dst* dst = work + static_cast<long>(id) * width;
        for (long j = threadIdx.x; j < width; j += blockDim.x)
            dst[j] = static_cast<Dst>(src[j]);
    }
}

bool qualifies(const Tensor& master, const Tensor& work) {
    if (master.Rank != 2 || master.Sizes[0] <= 0 || master.Sizes[1] <= 0) return false;
    if (!master.Data || !work.Data || master.Data == work.Data || work.Device < 0) return false;
    if (work.nelem() != master.nelem()) return false;
    if (master.DType == work.DType) return master.DType == ETensorDType::BF16 || master.DType == ETensorDType::FP32;
    return (master.DType == ETensorDType::FP32 && work.DType == ETensorDType::BF16) ||
           (master.DType == ETensorDType::BF16 && work.DType == ETensorDType::FP32);
}

}  // namespace

bool gather_rows(const Tensor& master, Tensor& work, CUevent_st* done, CUstream_st* stream) {
    if (!enabled()) return false;
    declare(master.Data);
    if (!cpu_step_pipeline::is_pending(master.Data)) return false;
    const ForwardIdsView* ids = current_forward_ids();
    if (ids == nullptr || ids->n == 0 || !qualifies(master, work)) return false;
    // The kernel reads the master where it lies (cudaHostAllocMapped under cpu_training).
    void* mapped = nullptr;
    if (cudaHostGetDevicePointer(&mapped, master.Data, 0) != cudaSuccess || mapped == nullptr) {
        (void)cudaGetLastError();
        return false;
    }
    if (!post_ids(master.Data, ids->host, ids->n)) return false;
    cpu_step_pipeline::wait_master_but_deferred(master.Data);
    CUDA_CHECK(cudaStreamWaitEvent(stream, done, 0));
    const long rows = master.Sizes[0];
    const long width = master.Sizes[1];
    const long n = static_cast<long>(ids->n);
    const int grid = static_cast<int>(std::min<long>(n, 65535));
    if (master.DType == work.DType) {
        const long row_bytes = width * static_cast<long>(get_dtype_size(master.DType));
        copy_rows_kernel<<<grid, 256, 0, stream>>>(work.Data,
                                                   static_cast<const std::byte*>(mapped),
                                                   ids->device,
                                                   n,
                                                   rows,
                                                   row_bytes);
    } else if (master.DType == ETensorDType::FP32) {
        convert_rows_kernel<float, nv_bfloat16><<<grid, 256, 0, stream>>>(reinterpret_cast<nv_bfloat16*>(work.Data),
                                                                           static_cast<const float*>(mapped),
                                                                           ids->device,
                                                                           n,
                                                                           rows,
                                                                           width);
    } else {
        convert_rows_kernel<nv_bfloat16, float><<<grid, 256, 0, stream>>>(reinterpret_cast<float*>(work.Data),
                                                                           static_cast<const nv_bfloat16*>(mapped),
                                                                           ids->device,
                                                                           n,
                                                                           rows,
                                                                           width);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(done, stream));
    return true;
}

}  // namespace surogate_fork::cpu_embed_split
