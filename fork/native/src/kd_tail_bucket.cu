// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Tail-bucket KL for offline top-K distillation (fork ledger T71): the per-row pass that runs before the KD
// backward kernels of csrc/src/kernels/fused_classifier.cu. The math and the edge cases are in
// surogate_fork/kd_tail_bucket.h.

#include "surogate_fork/kd_tail_bucket.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace surogate_fork::kd_tail {

namespace {

constexpr int kThreads = 256;

/// Upstream's maybe_softcap_value (fused_classifier.cu, file-local there); the test pins that the two agree.
__device__ __forceinline__ float softcap_value(float v, float softcap) {
    return softcap > 0.0f ? softcap * tanhf(v / softcap) : v;
}

template <typename T>
__device__ __forceinline__ T warp_sum(T v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    return v;
}

template <class floatX>
__global__ void __launch_bounds__(kThreads) prepare_rows_kernel(float* ratio,
                                                                float* q,
                                                                const floatX* logits,
                                                                const float* lse_tau,
                                                                const int* ids,
                                                                const float* teacher_logprobs,
                                                                const int* targets,
                                                                int rows,
                                                                int K,
                                                                int V,
                                                                int P,
                                                                float inv_tau,
                                                                float softcap,
                                                                float min_mass,
                                                                float* kd_loss_accum,
                                                                float tau_sq) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    if (targets[row] == -100) {
        if (threadIdx.x == 0) {
            ratio[row] = 0.0f;
            ratio[rows + row] = 1.0f;
        }
        return;
    }
    const int64_t base = static_cast<int64_t>(row) * K;
    const floatX* logits_row = logits + static_cast<int64_t>(row) * P;
    const float row_lse = lse_tau[row];

    double teacher = 0.0, student = 0.0;
    int valid = 0;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const int id = ids[base + k];
        if (id < 0 || id >= V) continue;
        const float mass = expf(teacher_logprobs[base + k]);
        if (!(mass > 0.0f)) continue;  // not kept: capture's -inf placeholder (id 0) for a teacher-only token
        teacher += static_cast<double>(mass);
        // the expression the backward kernels use for p_tau
        student +=
            static_cast<double>(expf(softcap_value(static_cast<float>(logits_row[id]), softcap) * inv_tau - row_lse));
        ++valid;
    }
    __shared__ double s_teacher[kThreads / 32], s_student[kThreads / 32];
    __shared__ int s_valid[kThreads / 32];
    __shared__ bool s_tail;
    teacher = warp_sum(teacher);
    student = warp_sum(student);
    valid = warp_sum(valid);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) {
        s_teacher[warp] = teacher;
        s_student[warp] = student;
        s_valid[warp] = valid;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0, s = 0;
        int v = 0;
        for (int w = 0; w < static_cast<int>((blockDim.x + 31) / 32); ++w) {
            t += s_teacher[w];
            s += s_student[w];
            v += s_valid[w];
        }
        const RowDecision d = decide(t, s, v, V, min_mass);
        ratio[row] = d.r;
        ratio[rows + row] = d.c;
        s_tail = d.tail;
        if (d.tail && kd_loss_accum) atomicAdd(kd_loss_accum, tau_sq * static_cast<float>(d.kl_tail));
    }
    __syncthreads();
    if (!s_tail) return;  // zero policy: upstream's normalized q stays
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const int id = ids[base + k];
        // 0 marks an entry that is not kept (outside [0, V) or zero mass); the backward kernels skip it
        q[base + k] = (id >= 0 && id < V) ? expf(teacher_logprobs[base + k]) : 0.0f;
    }
}

}  // namespace

bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SUROGATE_FORK_KD_TAIL_BUCKET");
        if (!v || !*v || std::string_view(v) == "0") return false;
        if (std::string_view(v) == "1") return true;
        throw std::invalid_argument(std::string("SUROGATE_FORK_KD_TAIL_BUCKET must be 0 or 1, got '") + v + "'");
    }();
    return on;
}

float min_mass() {
    static const float value = [] {
        const char* v = std::getenv("SUROGATE_FORK_KD_TAIL_MIN_MASS");
        if (!v || !*v) return 1e-3f;
        char* end = nullptr;
        const float parsed = std::strtof(v, &end);
        if (end == v || *end != '\0' || !(parsed > 0.0f && parsed <= 0.5f)) {
            throw std::invalid_argument(std::string("SUROGATE_FORK_KD_TAIL_MIN_MASS must be in (0, 0.5], got '") + v +
                                        "'");
        }
        return parsed;
    }();
    return value;
}

void require_unit_temperature(float tau) {
    if (std::fabs(tau - 1.0f) > 1e-6f) {
        throw std::invalid_argument(
            "SUROGATE_FORK_KD_TAIL_BUCKET=1 needs distillation.temperature = 1: the tail mass of a tempered teacher is "
            "not determined by its top-K logprobs (unset the switch to use the renormalized top-K loss)");
    }
}

void prepare_rows(float* ratio,
                  float* q,
                  const void* logits,
                  bool logits_bf16,
                  const float* lse_tau,
                  const int* ids,
                  const float* teacher_logprobs,
                  const int* targets,
                  int rows,
                  int K,
                  int V,
                  int P,
                  float inv_tau,
                  float softcap,
                  float min_mass,
                  float* kd_loss_accum,
                  float tau_sq,
                  CUstream_st* stream) {
    if (rows <= 0) return;
    if (logits_bf16) {
        prepare_rows_kernel<<<rows, kThreads, 0, stream>>>(ratio,
                                                           q,
                                                           static_cast<const nv_bfloat16*>(logits),
                                                           lse_tau,
                                                           ids,
                                                           teacher_logprobs,
                                                           targets,
                                                           rows,
                                                           K,
                                                           V,
                                                           P,
                                                           inv_tau,
                                                           softcap,
                                                           min_mass,
                                                           kd_loss_accum,
                                                           tau_sq);
    } else {
        prepare_rows_kernel<<<rows, kThreads, 0, stream>>>(ratio,
                                                           q,
                                                           static_cast<const float*>(logits),
                                                           lse_tau,
                                                           ids,
                                                           teacher_logprobs,
                                                           targets,
                                                           rows,
                                                           K,
                                                           V,
                                                           P,
                                                           inv_tau,
                                                           softcap,
                                                           min_mass,
                                                           kd_loss_accum,
                                                           tau_sq);
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("kd_tail::prepare_rows: ") + cudaGetErrorString(status));
    }
}

}  // namespace surogate_fork::kd_tail
