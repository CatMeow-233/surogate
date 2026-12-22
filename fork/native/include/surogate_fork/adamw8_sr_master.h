// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Launchers of the flash 8-bit AdamW with a stochastically rounded BF16 master (fork ledger T70). They are defined
// in csrc/src/runtime/optimizers/flash_adamw_8bit.cu, next to the kernels they instantiate, and take exactly the
// arguments of upstream's optimizers::flash_adamw_update_8bit / flash_adamw_update_8bit_multi_tensor for BF16,
// plus the noise key. A null key runs upstream's round-to-nearest kernel instantiation unchanged; a key runs the
// instantiation whose store is surogate_fork::bf16_sr::bf16_bits_stochastic (surogate_fork/bf16_sr_store.cuh).
//
// AdamW8BitOptimizer::update (adamw_8bit_optimizer.cpp) calls update_bf16 with master_key(name, offset), which is
// null unless SUROGATE_FORK_ADAMW8_SR_MASTER=1. Upstream's BF16 multi-tensor launcher (the LoRA path,
// dsl_model_lora.cpp) forwards to update_bf16_multi_tensor with a key when the switch is set.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

#include "surogate_fork/bf16_sr_store.cuh"

namespace surogate_fork::bf16_sr {

void update_bf16(nv_bfloat16* p,
                 const nv_bfloat16* g,
                 signed char* state1,
                 unsigned char* state2,
                 half* scales1,
                 half* scales2,
                 size_t n,
                 float lr,
                 float beta1,
                 float beta2,
                 int step,
                 float eps,
                 float weight_decay,
                 const float* gnorm_scale,
                 const float* opt_params,
                 const int* opt_step,
                 cudaStream_t stream,
                 const MasterSrKey* key);

void update_bf16_multi_tensor(nv_bfloat16** params,
                              nv_bfloat16** grads,
                              const int* sizes,
                              int num_tensors,
                              signed char* state1,
                              unsigned char* state2,
                              half* scales1,
                              half* scales2,
                              const int* state_offsets,
                              size_t total_params,
                              float lr,
                              float beta1,
                              float beta2,
                              int step,
                              float eps,
                              float weight_decay,
                              const float* gnorm_scale,
                              const float* opt_params,
                              const int* opt_step,
                              cudaStream_t stream,
                              const MasterSrKey* key);

}  // namespace surogate_fork::bf16_sr
