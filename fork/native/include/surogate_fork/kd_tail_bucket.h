// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Tail-bucket KL for offline top-K distillation (fork ledger T71). Opt-in: SUROGATE_FORK_KD_TAIL_BUCKET=1.
//
// Upstream (docs/guides/distillation.md, "the loss") renormalizes the teacher's K stored logprobs over the K entries
// (the "zero" missing-mass policy) and minimizes tau^2 KL(q || p_tau) against the full student softmax. The stored
// logprobs are full-vocabulary log-softmax values (surogate/distill/capture.py: topk(logits) - logsumexp(logits);
// vLLM's prompt_logprobs are normalized the same way), so the mass the teacher puts outside its top-K is known:
// Q_T = 1 - sum_k exp(lp_k). The tail-bucket option keeps it, as one more outcome:
//
//   teacher  Q = (Q_1, ..., Q_K, Q_T),           Q_k = exp(lp_k)
//   student  P = (p_1, ..., p_K, P_T),           p = softmax(z), P_T = 1 - sum_k p_k (the student's mass on the rest)
//   loss     KL_bucket = sum_k Q_k log(Q_k / p_k) + Q_T log(Q_T / P_T)
//
// This is the exact KL between the two distributions coarsened to K + 1 outcomes. By the data-processing inequality
// (merging outcomes cannot increase a KL) it is a LOWER BOUND of the full-vocabulary KL(teacher || student), equal to
// it only when the student's distribution inside the tail is proportional to the teacher's. It is not the full KL.
//
// Gradient with respect to the logits z_i (tau = 1; d log p_k / d z_i = [i = k] - p_i,
// d log P_T / d z_i = [i in tail] p_i / P_T - p_i, and sum Q = 1):
//
//   dKL/dz_i = p_i - Q_i                 for a kept id i
//   dKL/dz_i = p_i (1 - r),  r = Q_T / P_T   for every other id
//
// so the kernels scale the dense softmax term by c - r per row and write the kept ids as c p - Q (upstream writes
// p - q_renormalized everywhere, with no row factor); c is 1 except for the vanishing student tail described below.
// The gradient sums to zero over the vocabulary:
// sum_k (p_k - Q_k) + P_T (1 - r) = (1 - P_T) - (1 - Q_T) + P_T - Q_T = 0.
//
// Edge cases, decided per row by decide() below:
//   - K equal to the vocabulary (every vocabulary id kept): there is no tail, the row runs the zero policy.
//   - Vanishing teacher tail, Q_T < min_mass (and Q_T <= 0, which fp16 rounding of the stored logprobs produces):
//     the row runs the zero policy, bit for bit (upstream's normalized q, r = 0). The fp16 logprobs carry an error of
//     up to |lp| 2^-11 each, which puts an error of about 4.9e-4 times the kept entropy on Q_T; a tail below
//     min_mass (default 1e-3, SUROGATE_FORK_KD_TAIL_MIN_MASS) is not resolvable from the sidecars.
//   - Vanishing student tail, P_T < m = min_mass: -log P_T is continued below m by its tangent at m, so the tail term
//     is Q_T (log(Q_T / m) + 1 - P_T / m). The loss stays convex in P_T, continuous with a continuous gradient, and a
//     lower bound (the tangent lies below -log). With r = Q_T / m <= 1 / m and
//       c = 1 - Q_T + r P_T   (1 for P_T >= m, where r = Q_T / P_T)
//     its gradient is c p_i - Q_i at a kept id and (c - r) p_i elsewhere: still bounded by 1, still summing to zero,
//     and still raising a tail the student has all but given up. (Flooring P_T instead, Q_T log(Q_T / m), has no
//     gradient towards the tail at all.) P_T is 1 - sum_k p_k in double; its error is set by the FP32 logsumexp the
//     kernels share (about 1e-6), far below m, and a negative value counts as 0.
//   - Ids outside [0, V) (teacher vocabulary larger than the student's) are not kept: their teacher mass is part of
//     Q_T, as it is mass the student can only place in its tail.
//   - Entries whose teacher probability expf(lp) is 0 are not kept: their id stays in the tail (it is not counted in
//     the student's kept mass, and the backward kernels leave its dense value p (c - r)). This is what capture writes
//     for a teacher-only token (surogate/distill/capture.py: id 0 with lp = -inf), possibly several times in a row and
//     next to a real kept id 0; the real entry then gets p_0 - Q_0, the placeholders change nothing.
//   - The kept entries of a row (id in [0, V), expf(lp) > 0) are distinct ids, as capture's top-K writes them; a
//     duplicate kept id would count its teacher and student mass twice.
//   - tau != 1 is refused: the tail mass of the tempered teacher, sum_tail exp(lp/tau) / Z_tau, is not determined by
//     the top-K logprobs.
//   - candidate_only distillation (a different objective) ignores the switch.
//
// The `kd_loss` metric becomes the mean tail-bucket KL per valid token. Rows that run the zero policy report the
// zero-policy KL, as upstream.

#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define SUROGATE_FORK_KD_HD __host__ __device__ __forceinline__
#else
#define SUROGATE_FORK_KD_HD inline
#endif

struct CUstream_st;  // cudaStream_t, without the CUDA headers (the host checks compile this file without them)

namespace surogate_fork::kd_tail {

/// SUROGATE_FORK_KD_TAIL_BUCKET=1 (default 0): distillation uses the tail-bucket KL. Read once per process.
bool enabled();

/// SUROGATE_FORK_KD_TAIL_MIN_MASS (default 1e-3, in (0, 0.5]): the smallest teacher tail treated as a bucket, and
/// the student tail below which the loss continues along its tangent. Read once per process.
float min_mass();

/// Throws std::invalid_argument unless tau == 1 (see the file comment).
void require_unit_temperature(float tau);

/// The per-row decision from the row sums (double, over the kept entries: id in [0, V) and expf(lp) > 0).
struct RowDecision {
    bool tail = false;   ///< false: the row runs the zero policy (r = 0, c = 1, upstream's q)
    float r = 0.0f;      ///< Q_T / max(P_T, min_mass)
    float c = 1.0f;      ///< factor of p in the KD gradient: 1, or 1 - Q_T + r P_T for P_T < min_mass
    double kl_tail = 0;  ///< Q_T log(Q_T / P_T), or its tangent at min_mass for P_T < min_mass
};

SUROGATE_FORK_KD_HD RowDecision decide(double teacher_kept, double student_kept, int valid, int V, float min_mass) {
    RowDecision d;
    if (valid >= V) return d;  // every vocabulary id kept: no tail
    const double qt = 1.0 - teacher_kept;
    if (!(qt >= static_cast<double>(min_mass))) return d;  // vanishing (or fp16-negative) teacher tail
    const double m = min_mass;
    double pt = 1.0 - student_kept;
    d.tail = true;
    if (pt >= m) {
        d.r = static_cast<float>(qt / pt);
        d.kl_tail = qt * log(qt / pt);
        return d;
    }
    if (!(pt > 0.0)) pt = 0.0;
    d.r = static_cast<float>(qt / m);
    d.c = static_cast<float>(1.0 - qt * (1.0 - pt / m));
    d.kl_tail = qt * (log(qt / m) + 1.0 - pt / m);
    return d;
}

/// The whole gradient at a kept id of a tail row: CE part, KD part c p_tau - Q (Q unnormalized), dloss, softcap.
SUROGATE_FORK_KD_HD float kept_dlogit(float capped,
                                      float lse,
                                      float lse_tau,
                                      float inv_tau,
                                      bool is_target,
                                      float q,
                                      float c,
                                      float ce_w,
                                      float kd_scale,
                                      float dloss,
                                      float inv_softcap,
                                      bool has_softcap) {
    const float prob = expf(capped - lse);
    const float prob_tau = expf(capped * inv_tau - lse_tau);
    const float indicator = is_target ? 1.0f : 0.0f;
    float d = (ce_w * (prob - indicator) + kd_scale * (c * prob_tau - q)) * dloss;
    if (has_softcap) {
        const float y = capped * inv_softcap;
        d *= 1.0f - y * y;
    }
    return d;
}

/// Before the KD backward of one LM-head chunk (fused_lm_head_loss.cpp): for each of `rows` rows, from the teacher
/// logprobs and the student's (softcapped) logits at the kept ids, write r to ratio[row] (0 for a zero-policy row) and
/// c to ratio[rows + row] (1 for a zero-policy row), and for a tail row overwrite q[row, :] with exp(lp) (0 at entries that are not kept) and add tau_sq * kl_tail to
/// kd_loss_accum (may be null). Rows with targets[row] == -100 get r = 0, c = 1. `logits` is [rows, P] BF16 or FP32, read
/// before the backward overwrites it; `lse_tau` is the logsumexp the backward kernel uses for p_tau.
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
                  CUstream_st* stream);

}  // namespace surogate_fork::kd_tail
