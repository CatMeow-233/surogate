// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// T37 (fork ledger): QLoRA storage straight to a per-tensor E4M3 image. Each element is dequantized with the
// expression of the upstream dequantization kernel (rounded to BF16, as that kernel stores it), multiplied by the
// scale quantize_with_abs_max_kernel derives from the same amax and converted with the same saturating E4M3
// conversion; see surogate_fork/fp8_frozen_arith.h. The images replace dequantize (s + 2 bytes per element) plus
// quantize (3 bytes) with s + 1 bytes per element. Not a measured speed-up: the kernels are simple grid-stride
// (row-major) and 8x8-tile (transposed) loops; RTX 5090 timings are open (fork/docs/performance.md).

#include "surogate_fork/fp8_frozen_weights.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <stdexcept>

#include "runtime/qlora/quantized_tensor.h"
#include "surogate_fork/fp8_frozen_direct_kernels.cuh"
#include "utilities/utils.h"

namespace surogate_fork::fp8_frozen {
namespace {

using namespace kernels;

template <class Src>
void launch_for(const Src& src,
                std::uint8_t* out,
                float* scale_out,
                const float* amax,
                int rows,
                int cols,
                bool transposed,
                bool pow2,
                const cudaDeviceProp& dp,
                cudaStream_t stream) {
    if (transposed) {
        const dim3 block(8, 8);
        const dim3 grid(static_cast<unsigned>(div_ceil(rows, 8 * 8)), static_cast<unsigned>(div_ceil(cols, 8 * 8)));
        direct_transposed_kernel<<<grid, block, 0, stream>>>(out, scale_out, src, amax, rows, cols, pow2);
    } else {
        const int block = 256;
        const long n = static_cast<long>(rows) * cols;
        const long wanted = (n + 8L * block - 1) / (8L * block);
        const long cap = 8L * dp.multiProcessorCount;
        const int grid = static_cast<int>(std::max(1L, std::min(wanted, cap)));
        direct_rowmajor_kernel<<<grid, block, 0, stream>>>(out, scale_out, src, amax, rows, cols, pow2);
    }
    CUDA_CHECK(cudaGetLastError());
}

__global__ void count_diff_kernel(const std::uint8_t* __restrict__ a,
                                  const std::uint8_t* __restrict__ b,
                                  long n,
                                  unsigned long long* counter) {
    unsigned long long local = 0;
    for (long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<long>(blockDim.x) * gridDim.x) {
        local += a[i] != b[i];
    }
    if (local) atomicAdd(counter, local);
}

bool power_of_two(int x) {
    return x > 0 && (x & (x - 1)) == 0;
}

}  // namespace

bool direct_supported(const qlora::QuantizedTensor& qt, bool transposed) {
    if (qt.M <= 0 || qt.K <= 0 || qt.data.is_null() || qt.is_on_host() || qt.scales.is_null()) return false;
    if (transposed && (qt.M % 8 != 0 || qt.K % 8 != 0)) return false;
    switch (qt.format) {
        case qlora::QuantFormat::FP8_PER_BLOCK:
            return qt.block_size == 64 || qt.block_size == 128 || qt.block_size == 256;
        case qlora::QuantFormat::BNB_NF4:
            if (!power_of_two(qt.block_size)) return false;
            if (qt.double_quant) {
                return !qt.meta.is_null() && !qt.meta2.is_null() && qt.double_quant_group_size > 0;
            }
            return true;
        default: return false;
    }
}

void launch_direct(const qlora::QuantizedTensor& qt,
                   std::uint8_t* out,
                   float* scale_out,
                   const float* amax,
                   bool transposed,
                   bool pow2,
                   const cudaDeviceProp& dp,
                   cudaStream_t stream) {
    if (!direct_supported(qt, transposed)) {
        throw std::logic_error("fp8_frozen::launch_direct: unsupported storage");
    }
    const int rows = qt.M;
    const int cols = qt.K;
    if (qt.format == qlora::QuantFormat::FP8_PER_BLOCK) {
        Fp8BlockSource src{qt.data.get<__nv_fp8_e4m3>(),
                           qt.scales.get<float>(),
                           cols,
                           static_cast<int>(div_ceil(cols, qt.block_size)),
                           qt.block_size};
        launch_for(src, out, scale_out, amax, rows, cols, transposed, pow2, dp, stream);
        return;
    }
    const int shift = 31 - __builtin_clz(static_cast<unsigned>(qt.block_size));
    if (qt.double_quant) {
        Nf4DoubleSource src{qt.data.get<unsigned char>(),
                            qt.scales.get<unsigned char>(),
                            qt.meta.get<float>(),
                            qt.meta2.get<float>(),
                            shift,
                            qt.double_quant_group_size};
        launch_for(src, out, scale_out, amax, rows, cols, transposed, pow2, dp, stream);
    } else {
        Nf4Source src{qt.data.get<unsigned char>(), qt.scales.get<float>(), shift};
        launch_for(src, out, scale_out, amax, rows, cols, transposed, pow2, dp, stream);
    }
}

void launch_count_diff(const std::uint8_t* a,
                       const std::uint8_t* b,
                       long n,
                       unsigned long long* counter,
                       cudaStream_t stream) {
    const int block = 256;
    const long wanted = (n + block - 1) / block;
    const int grid = static_cast<int>(std::max(1L, std::min(wanted, 4096L)));
    count_diff_kernel<<<grid, block, 0, stream>>>(a, b, n, counter);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace surogate_fork::fp8_frozen
