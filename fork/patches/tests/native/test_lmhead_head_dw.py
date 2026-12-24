"""Ledger topic T134 (SUROGATE_FORK_LMHEAD_HEAD_DW=1: a trainable LM head's weight gradient in the forward), no GPU.

The probe compiles, as host C++, the real fork/native/src/lmhead_passes.cpp and fork/native/src/lmhead_dispatch.cpp
against the stub headers of test_lmhead_passes.py (CUDA runtime with a capture state the probe sets, Tensor,
cuBLASLt and the kernel declarations). The probe defines the cross-entropy backward (softmax minus one-hot, d_loss
read as 1 when its pointer is null, as the kernels do) and the GEMM: a BF16 GEMM with a fixed FP32 summation order
and one rounding of acc + C (beta = 1) or acc (beta = 0), which also logs every call (output, inputs by content,
M, N, K, mode, accumulate).

Two schedules of a full-step capture over 1-3 micro-steps, each with a tied head (after every backward an
embedding scatter adds rounded rows into the same gradient, as encoder_backward does) and 1-4 chunks:

- upstream: start_micro_step at the backward's entry (zero on micro-step 0), the forward's logits and
  cross-entropy, then the backward's chunk loop as fused_lm_head_loss.cpp runs it: logits recompute, cross-entropy
  backward, dW with accumulate = d_weight_accumulate || chunk != 0, dX;
- T134: GraphExecutor's early start (start_micro_step_early, the real function) zeroes micro-step 0 at the forward's
  entry, the forward runs forward_gradient_buffer, forward_grad_chunk and forward_weight_grad_chunk (real), and the
  backward asks micro_step_started_early and backward_plan_for (real), which copies d_xF and runs no GEMM.

The test requires the same bits for the head gradient (with the scatter) and d_xF, the same logged dW call sequence
(output buffer, the chunk's rows, the dlogits, M N K, mode, accumulate flag, in the same order), one logits GEMM
less per chunk and no backward GEMM, the one-line note once; that every way the backward cannot pair with the
forward's dW (another buffer, another accumulate flag, another capture, another LM-head forward or shape in
between, KD or a custom d_loss in the backward) throws std::logic_error instead of recomputing; that the early start
refuses streamed or offloaded gradients, more than one GPU, LoRA, evaluation forwards, micro-steps past 0 and
eager forwards; and that a bad switch value throws std::invalid_argument naming the variable. A numpy BF16 model
shows why the order matters (the same order gives the same bits, T107 reuse's last-first order does not), and the
pins keep the upstream hooks and the GEMM call the model follows visible. GPU behaviour is unverified here;
fork/docs/performance.md (T134) gives the RTX 5090 check.
"""

import importlib.util
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[4]
LM_HEAD = REPO / "csrc/src/runtime/ops/fused_lm_head_loss.cpp"
GRAPH_EXEC = REPO / "csrc/src/runtime/executor/graph_executor.cpp"
GRAD_STORE = REPO / "csrc/src/runtime/dsl/dsl_grad_store.cpp"
BWD_BIND = REPO / "csrc/src/runtime/executor/compiled_ops_execute_backward.cpp"
PROFILE = REPO / "csrc/src/runtime/executor/causal_lm_execution_profile.cpp"
FORK_H = REPO / "fork/native/include/surogate_fork/lmhead_passes.h"
FORK_CPP = REPO / "fork/native/src/lmhead_passes.cpp"
FORK_DISPATCH = REPO / "fork/native/src/lmhead_dispatch.cpp"


def sibling():
    spec = importlib.util.spec_from_file_location("t107_lmhead_passes", HERE / "test_lmhead_passes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T107 = sibling()
flat = T107.flat
definition = T107.definition

PROBE = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>
#include "kernels/kernels.h"
#include "runtime/executor/graph_executor_utils.h"
#include "surogate_fork/lmhead_dispatch.h"
#include "surogate_fork/lmhead_passes.h"

namespace lh = surogate_fork::lmhead;

static float bf(float v) {  // round to nearest even BF16, as __float2bfloat16 (no NaN here)
    std::uint32_t u; std::memcpy(&u, &v, 4); u += 0x7FFFu + ((u >> 16) & 1u); u &= 0xFFFF0000u;
    float r; std::memcpy(&r, &u, 4); return r;
}
static std::uint64_t fnv(const void* p, std::size_t n, std::uint64_t h = 1469598103934665603ull) {
    const auto* b = static_cast<const unsigned char*>(p);
    for (std::size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

// Values are float storage holding BF16-rounded values (FP32 tensors, so byte sizes and offsets match the storage).
namespace dsl { EMMTranspose swap_transpose(EMMTranspose m) { return m; } }

struct Call { bool into_dw; std::uint64_t a, b; int M, N, K, mode; bool acc; };
static std::vector<Call> g_dw_calls;
static const void* g_dw_ptr = nullptr;  // the head gradient of the running step
static int g_dx_gemms = 0, g_dw_gemms = 0;

// The two GEMM shapes of the LM head (row-major, float storage of BF16 values):
//   TN, dW[V][C] (+)= sum_r x[r][c] * g[r][v]  (M = C, N = V, K = rows)
//   NN, dX[r][c]    = sum_v g[r][v] * W[v][c]  (M = C, N = rows, K = V)
void matmul(Tensor& c, const Tensor& a, const Tensor& b, std::optional<Tensor>, const float*, const float*,
            cublasLtHandle_t, Tensor&, int M, int N, int K, EMMTranspose mode, bool accumulate, cudaStream_t) {
    float* C = reinterpret_cast<float*>(c.Data);
    const float* A = reinterpret_cast<const float*>(a.Data);
    const float* B = reinterpret_cast<const float*>(b.Data);
    if (mode == EMMTranspose::TN) {
        ++g_dw_gemms;
        g_dw_calls.push_back({c.Data == g_dw_ptr, fnv(A, sizeof(float) * K * M), fnv(B, sizeof(float) * K * N), M, N, K,
                              (int)mode, accumulate});
        for (int v = 0; v < N; ++v)
            for (int cc = 0; cc < M; ++cc) {
                float acc = 0.0f;
                for (int r = 0; r < K; ++r) acc += A[r * M + cc] * B[r * N + v];
                C[v * M + cc] = bf(accumulate ? acc + C[v * M + cc] : acc);
            }
    } else if (mode == EMMTranspose::NN) {
        ++g_dx_gemms;
        for (int r = 0; r < N; ++r)
            for (int cc = 0; cc < M; ++cc) {
                float acc = 0.0f;
                for (int v = 0; v < K; ++v) acc += B[r * K + v] * A[v * M + cc];
                C[r * M + cc] = bf(accumulate ? acc + C[r * M + cc] : acc);
            }
    } else {
        std::printf("unexpected GEMM mode\n");
        std::exit(7);
    }
}

static void ce_backward(Tensor& dlogits, const Tensor* lse, const Tensor& dloss, const Tensor& targets, int BT, int V) {
    float* L = reinterpret_cast<float*>(dlogits.Data);
    const float* S = reinterpret_cast<const float*>(lse->Data);
    const int* T = reinterpret_cast<const int*>(targets.Data);
    const float* D = reinterpret_cast<const float*>(dloss.Data);
    for (int r = 0; r < BT; ++r) {
        const float d = D ? D[r] : 1.0f;
        for (int v = 0; v < V; ++v) {
            const float p = std::exp(L[r * V + v] - S[r]);
            L[r * V + v] = T[r] == -100 ? 0.0f : bf(d * (p - (v == T[r] ? 1.0f : 0.0f)));
        }
    }
}
void fused_cross_entropy_backward(Tensor& dl, const Tensor&, const Tensor* lse, const Tensor& dloss,
                                  const Tensor& t, int BT, int V, int, float, cudaStream_t, const KdBackwardArgs*) {
    ce_backward(dl, lse, dloss, t, BT, V);
}
void chunked_cross_entropy_backward(Tensor& dl, const Tensor&, const Tensor* lse, const Tensor& dloss,
                                    const Tensor& t, int BT, int V, int, float, cudaStream_t, const KdBackwardArgs*) {
    ce_backward(dl, lse, dloss, t, BT, V);
}
namespace surogate_fork::lmhead {  // lmhead_passes.cu (not compiled here; the probe never compacts)
void pad_compact_indices(int*, const int*, const int*, int, int, int*, CUstream_st*) { std::exit(8); }
void zero_pad_rows_bf16(void*, const int*, int, int, CUstream_st*) { std::exit(8); }
}

static std::uint32_t rng = 777;
static float urand() { rng = rng * 1664525u + 1013904223u; return (rng >> 8) * (1.0f / 16777216.0f); }

static Tensor tensor(std::vector<float>& v, std::vector<long> shape, ETensorDType dt = ETensorDType::FP32) {
    Tensor t = Tensor::empty(dt, shape);
    t.Data = reinterpret_cast<std::byte*>(v.data());
    return t;
}

struct Setup {
    int R = 16, C = 8, V = 40, chunks = 2, ga = 1;
    std::vector<float> W, dW;                    // the tied head / embedding and its gradient
    std::vector<std::vector<float>> xF;          // per micro-step [R][C]
    std::vector<std::vector<int>> tgt, tok;      // per micro-step
    std::vector<float> logits, lse, dloss, dx;   // logits buffer [rows of a chunk][V]
    int grads_key = 0;                           // the gradient store's address
};

static Setup make(int chunks, int ga, int V) {
    Setup s;
    s.chunks = chunks; s.ga = ga; s.V = V;
    s.W.resize(s.V * s.C); s.dW.assign(s.V * s.C, 0.0f);
    for (auto& w : s.W) w = bf(urand() - 0.5f);
    for (int m = 0; m < ga; ++m) {
        std::vector<float> x(s.R * s.C);
        for (auto& v : x) v = bf(2.0f * urand() - 1.0f);
        s.xF.push_back(x);
        std::vector<int> t(s.R), k(s.R);
        for (int r = 0; r < s.R; ++r) { t[r] = (r % 5 == 3) ? -100 : (int)(urand() * s.V) % s.V; k[r] = (int)(urand() * s.V) % s.V; }
        s.tgt.push_back(t); s.tok.push_back(k);
    }
    s.logits.assign((s.R / chunks) * s.V, 0.0f);
    s.lse.assign(s.R, 0.0f);
    s.dloss.assign(s.R, 1.0f);
    s.dx.assign(s.R * s.C, 0.0f);
    return s;
}

static int g_logits_gemms = 0;
static void logits_gemm(Setup& s, int m, int chunk) {  // lm_head_logits_matmul of one chunk
    ++g_logits_gemms;
    const int rows = s.R / s.chunks;
    for (int r = 0; r < rows; ++r)
        for (int v = 0; v < s.V; ++v) {
            float acc = 0.0f;
            for (int c = 0; c < s.C; ++c) acc += s.xF[m][(chunk * rows + r) * s.C + c] * s.W[v * s.C + c];
            s.logits[r * s.V + v] = bf(acc);
        }
}
static void ce_forward(Setup& s, int chunk) {  // the logsumexp the backward reads from scratch
    const int rows = s.R / s.chunks;
    for (int r = 0; r < rows; ++r) {
        float mx = -1e30f;
        for (int v = 0; v < s.V; ++v) mx = std::fmax(mx, s.logits[r * s.V + v]);
        float sum = 0.0f;
        for (int v = 0; v < s.V; ++v) sum += std::exp(s.logits[r * s.V + v] - mx);
        s.lse[chunk * rows + r] = mx + std::log(sum);
    }
}
static void embedding_scatter(Setup& s, int m) {  // encoder_backward's adds into the tied gradient (fixed order)
    for (int r = 0; r < s.R; ++r)
        for (int c = 0; c < s.C; ++c) {
            float& g = s.dW[s.tok[m][r] * s.C + c];
            g = bf(g + s.dx[r * s.C + c] * 0.25f);
        }
}
static lh::Shape shape_of(Setup& s, int m) {
    return {s.logits.data(), s.tgt[m].data(), (long)s.R, -1, (long)(s.R / s.chunks), s.V, s.C, 0.0f, nullptr};
}
static void zero_all(Setup& s) { std::fill(s.dW.begin(), s.dW.end(), 0.0f); }

// fused_lm_head_loss.cpp's backward chunk loop for a trainable head (no reuse, chunks 0..n-1)
static void upstream_backward(Setup& s, int m) {
    const int rows = s.R / s.chunks;
    const bool d_weight_accumulate = m > 0;  // mAccumulateTensors: start_micro_step's mAccumulate
    Tensor dW = tensor(s.dW, {s.V, s.C});
    Tensor Wt = tensor(s.W, {s.V, s.C});
    Tensor ws{};
    for (int chunk : lh::chunk_order(s.chunks, false)) {
        logits_gemm(s, m, chunk);
        Tensor lg = tensor(s.logits, {rows, s.V});
        Tensor lse = tensor(s.lse, {s.R}, ETensorDType::FP32); lse.Data += sizeof(float) * chunk * rows;
        Tensor dl = tensor(s.dloss, {rows}, ETensorDType::FP32); dl.Data += sizeof(float) * chunk * rows;
        Tensor tg = Tensor::empty(ETensorDType::INT32, {rows}); tg.Data = reinterpret_cast<std::byte*>(s.tgt[m].data() + chunk * rows);
        chunked_cross_entropy_backward(lg, lg, &lse, dl, tg, rows, s.V, s.V, 0.0f, nullptr, nullptr);
        Tensor xs = tensor(s.xF[m], {rows, s.C}); xs.Data += sizeof(float) * chunk * rows * s.C;
        const bool accumulate = d_weight_accumulate || (chunk != 0);
        matmul(dW, xs, lg, std::nullopt, nullptr, nullptr, nullptr, ws, s.C, s.V, rows,
               dsl::swap_transpose(EMMTranspose::TN), accumulate, nullptr);
        Tensor dxs = tensor(s.dx, {rows, s.C}); dxs.Data += sizeof(float) * chunk * rows * s.C;
        matmul(dxs, Wt, lg, std::nullopt, nullptr, nullptr, nullptr, ws, s.C, rows, s.V,
               dsl::swap_transpose(EMMTranspose::NN), false, nullptr);
    }
}

static void forward(Setup& s, int m, bool with_t134, unsigned long long capture) {
    const int rows = s.R / s.chunks;
    if (with_t134 && lh::start_micro_step_early(&s.grads_key, m, true, false, false, 1, false, nullptr)) zero_all(s);
    lh::forget(s.logits.data(), nullptr);
    lh::Resident res;
    res.shape = shape_of(s, m);
    Tensor dW = tensor(s.dW, {s.V, s.C});
    Tensor Wt = tensor(s.W, {s.V, s.C});
    Tensor ws{};
    lh::ForwardFacts f;
    f.mode = lh::grad_mode();
    f.training_forward = true;
    f.head_trainable = true;
    Tensor grad = lh::forward_gradient_buffer(f, res, s.R, s.C, false, nullptr, &dW, &s.grads_key, m);
    (void)capture;
    for (int chunk = 0; chunk < s.chunks; ++chunk) {
        logits_gemm(s, m, chunk);
        ce_forward(s, chunk);
        if (grad.Data) {
            Tensor lg = tensor(s.logits, {rows, s.V});
            Tensor lse = tensor(s.lse, {s.R}, ETensorDType::FP32); lse.Data += sizeof(float) * chunk * rows;
            Tensor tg = Tensor::empty(ETensorDType::INT32, {rows}); tg.Data = reinterpret_cast<std::byte*>(s.tgt[m].data() + chunk * rows);
            lh::forward_grad_chunk(lg, &lse, tg, rows, s.V, 0.0f, Wt, grad, (long)chunk * rows, s.C, nullptr, ws, nullptr);
            if (res.weight_grad) {
                Tensor xs = tensor(s.xF[m], {rows, s.C}); xs.Data += sizeof(float) * chunk * rows * s.C;
                lh::forward_weight_grad_chunk(res, dW, xs, lg, chunk, rows, s.V, s.C, nullptr, ws, nullptr);
            }
        }
    }
    if (res.held != lh::Held::Nothing) {
        res.last_row0 = (long)(s.chunks - 1) * rows;
        res.last_rows = rows;
        lh::hold(res);
    }
}

// GraphExecutor::execute_backward's start and the op's plan; returns the plan
static lh::BackwardPlan backward(Setup& s, int m, bool with_t134, const void* d_weight_override = nullptr,
                                 int accumulate_override = -1, bool kd = false, bool dloss_one = true) {
    if (!(with_t134 && lh::micro_step_started_early(&s.grads_key, m, nullptr)) && m == 0) zero_all(s);
    Tensor dx = tensor(s.dx, {s.R, s.C});
    const bool acc = accumulate_override >= 0 ? accumulate_override != 0 : m > 0;
    const void* dwp = d_weight_override ? d_weight_override : s.dW.data();
    const lh::BackwardPlan plan =
        lh::backward_plan_for(shape_of(s, m), kd, true, dloss_one, &dx, nullptr, nullptr, dwp, acc);
    if (plan.copy_gradient) return plan;
    upstream_backward(s, m);
    return plan;
}

static void set_capture(unsigned long long id) {
    probe_capture().status = id ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
    probe_capture().id = id;
}

struct Result { std::uint64_t dw = 0, dx = 0; std::vector<Call> calls; int logits = 0, bwd_dw = 0, dxg = 0, copies = 0; };

// train_step_graphed: an eager warmup step (learns d_xF's dtype, allocates the buffer, zero_grads), then a captured step
static Result run_step(int chunks, int ga, int V, bool with_t134, unsigned long long capture) {
    rng = 777 + chunks * 13 + ga * 101 + V;
    Setup s = make(chunks, ga, V);
    g_dw_ptr = s.dW.data();
    set_capture(0);
    for (int m = 0; m < ga; ++m) { forward(s, m, with_t134, 0); backward(s, m, with_t134); embedding_scatter(s, m); }
    // the gradient the step before left (zero_grads clears it before the first capture; a replay starts from the
    // last step's values, and only micro-step 0's zeroing may remove them)
    for (auto& g : s.dW) g = bf(urand() - 0.5f);
    g_dw_calls.clear(); g_logits_gemms = 0; g_dw_gemms = 0; g_dx_gemms = 0;
    set_capture(capture);
    Result out;
    for (int m = 0; m < ga; ++m) {
        forward(s, m, with_t134, capture);
        const int dw_before = g_dw_gemms;
        const lh::BackwardPlan p = backward(s, m, with_t134);
        out.bwd_dw += g_dw_gemms - dw_before;
        out.copies += p.copy_gradient ? 1 : 0;
        embedding_scatter(s, m);
    }
    set_capture(0);
    out.dw = fnv(s.dW.data(), s.dW.size() * sizeof(float));
    out.dx = fnv(s.dx.data(), s.dx.size() * sizeof(float));
    out.calls = g_dw_calls;
    out.logits = g_logits_gemms;
    out.dxg = g_dx_gemms;
    return out;
}

static unsigned long long g_capture = 100;

static int compare() {
    int bad = 0;
    for (int V : {40, 100})  // fused (<= 64) and chunked cross-entropy
        for (int chunks = 1; chunks <= 4; chunks *= 2)
            for (int ga = 1; ga <= 3; ++ga) {
                const Result up = run_step(chunks, ga, V, false, ++g_capture);
                const Result fk = run_step(chunks, ga, V, true, ++g_capture);
                bool same_calls = up.calls.size() == fk.calls.size();
                for (std::size_t i = 0; same_calls && i < up.calls.size(); ++i) {
                    const Call &a = up.calls[i], &b = fk.calls[i];
                    same_calls = a.into_dw && b.into_dw && a.a == b.a && a.b == b.b && a.M == b.M && a.N == b.N && a.K == b.K &&
                                 a.mode == b.mode && a.acc == b.acc;
                }
                std::printf("cfg V=%d chunks=%d ga=%d dw=%d dx=%d calls=%d n_calls=%zu up_logits=%d fk_logits=%d "
                            "fk_bwd_dw=%d up_dx=%d fk_dx=%d copies=%d\n",
                            V, chunks, ga, up.dw == fk.dw, up.dx == fk.dx, same_calls, fk.calls.size(), up.logits,
                            fk.logits, fk.bwd_dw, up.dxg, fk.dxg, fk.copies);
                std::string accs;
                for (const Call& c : fk.calls) accs += c.acc ? '1' : '0';
                std::printf("acc V=%d chunks=%d ga=%d %s\n", V, chunks, ga, accs.c_str());
                if (up.dw != fk.dw || up.dx != fk.dx || !same_calls) ++bad;
            }
    return bad;
}

template <class F> static const char* throws(F&& f) {
    try { f(); } catch (const std::logic_error& e) {
        if (dynamic_cast<const std::invalid_argument*>(&e)) return "invalid";
        static std::string msg; msg = e.what(); return msg.c_str();
    } catch (...) { return "other"; }
    return "none";
}

// Every way a backward cannot pair with the forward that added dW
static void fatal_cases() {
    auto start = [](Setup& s, int ga) {
        set_capture(0);
        for (int m = 0; m < ga; ++m) { forward(s, m, true, 0); backward(s, m, true); }
        set_capture(++g_capture);
    };
    {
        Setup s = make(2, 1, 40); start(s, 1);
        forward(s, 0, true, 0);
        static std::vector<float> other(40 * 8);
        std::printf("fatal other_buffer: %s\n", throws([&] { backward(s, 0, true, other.data()); }));
    }
    {
        Setup s = make(2, 1, 40); start(s, 1);
        forward(s, 0, true, 0);
        std::printf("fatal accumulate: %s\n", throws([&] { backward(s, 0, true, nullptr, 1); }));
    }
    {
        Setup s = make(2, 1, 40); start(s, 1);
        forward(s, 0, true, 0);
        set_capture(++g_capture);
        std::printf("fatal capture: %s\n", throws([&] { backward(s, 0, true); }));
    }
    {
        Setup s = make(2, 1, 40); start(s, 1);
        forward(s, 0, true, 0);
        std::printf("fatal second_forward: %s\n", throws([&] { forward(s, 0, true, 0); }));
        lh::release(s.logits.data());
    }
    {
        Setup s = make(2, 2, 40); start(s, 2);
        forward(s, 0, true, 0);
        std::printf("fatal shape: %s\n", throws([&] {
            lh::Shape sh = shape_of(s, 0);
            sh.targets = s.tgt[1].data();
            Tensor dx = tensor(s.dx, {s.R, s.C});
            lh::backward_plan_for(sh, false, true, true, &dx, nullptr, nullptr, s.dW.data(), false);
        }));
    }
    {
        Setup s = make(2, 1, 40); start(s, 1);
        forward(s, 0, true, 0);
        std::printf("fatal kd: %s\n", throws([&] { backward(s, 0, true, nullptr, -1, true); }));
    }
    {
        Setup s = make(2, 1, 40); start(s, 1);
        forward(s, 0, true, 0);
        std::printf("fatal custom_dloss: %s\n", throws([&] { backward(s, 0, true, nullptr, -1, false, false); }));
    }
    set_capture(0);
}

// A captured forward that added dW whose capture ended before its backward (a throw abandoned it): the record is
// dropped at the next LM-head forward of another capture or an eager one, and that step pairs as usual; inside the
// same capture a second forward still throws.
static void stale_cases() {
    auto start = [](Setup& s) {
        set_capture(0);
        forward(s, 0, true, 0); backward(s, 0, true);
    };
    {  // abandoned, then the retried capture
        Setup s = make(2, 1, 40); start(s);
        set_capture(++g_capture);
        forward(s, 0, true, 0);
        set_capture(++g_capture);  // the retry's capture
        const char* f = throws([&] { forward(s, 0, true, 0); });
        int copy = -1;
        const char* b = throws([&] { copy = backward(s, 0, true).copy_gradient ? 1 : 0; });
        std::printf("stale retry_capture forward=%s backward=%s copy=%d\n", f, b, copy);
        lh::release(s.logits.data());
    }
    {  // abandoned, then an eager step (and a trainer rebuilt at the same address starts eager too)
        Setup s = make(2, 1, 40); start(s);
        set_capture(++g_capture);
        forward(s, 0, true, 0);
        set_capture(0);
        const char* f = throws([&] { forward(s, 0, true, 0); });
        int copy = -1;
        const char* b = throws([&] { copy = backward(s, 0, true).copy_gradient ? 1 : 0; });
        const char* f2 = throws([&] { forward(s, 0, true, 0); });
        std::printf("stale eager forward=%s backward=%s copy=%d forward_again=%s\n", f, b, copy, f2);
        lh::release(s.logits.data());
    }
    {  // the same capture: still refused
        Setup s = make(2, 1, 40); start(s);
        set_capture(++g_capture);
        forward(s, 0, true, 0);
        std::printf("stale same_capture forward=%s\n", throws([&] { forward(s, 0, true, 0); }));
        lh::release(s.logits.data());
    }
    set_capture(0);
}

static void gates() {
    // the early start, one fact changed at a time (micro-step 0, training, one GPU, nothing streamed, a capture)
    auto early = [](int ms, bool training, bool streaming, bool offloading, int world, bool lora, bool capture) {
        static int key = 0;
        set_capture(capture ? ++g_capture : 0);
        const bool r = lh::start_micro_step_early(&key, ms, training, streaming, offloading, world, lora, nullptr);
        set_capture(0);
        return r ? 1 : 0;
    };
    std::printf("early base=%d ms1=%d eval=%d streaming=%d offloading=%d world2=%d lora=%d eager=%d\n",
                early(0, true, false, false, 1, false, true), early(1, true, false, false, 1, false, true),
                early(0, false, false, false, 1, false, true), early(0, true, true, false, 1, false, true),
                early(0, true, false, true, 1, false, true), early(0, true, false, false, 2, false, true),
                early(0, true, false, false, 1, true, true), early(0, true, false, false, 1, false, false));
    // the forward's action for a trainable head
    lh::ForwardFacts f;
    f.mode = lh::GradMode::ForwardGrad; f.training_forward = true; f.head_trainable = true;
    f.dx_dtype_known = true; f.outer_capture = true;
    auto act = [](lh::ForwardFacts g) { return (int)lh::forward_action(g); };
    lh::ForwardFacts ready = f; ready.head_dw_ready = true;
    lh::ForwardFacts kd = ready; kd.distillation = true;
    lh::ForwardFacts temp = ready; temp.temperature = true;
    lh::ForwardFacts capsoft = ready; capsoft.temperature = true; capsoft.softcap = true;
    lh::ForwardFacts fp8 = ready; fp8.fp8_head = true;
    lh::ForwardFacts soft = ready; soft.softcap = true;
    std::printf("action not_ready=%d ready=%d kd=%d temperature=%d softcap_temperature=%d fp8=%d softcap=%d\n",
                act(f), act(ready), act(kd), act(temp), act(capsoft), act(fp8), act(soft));
    std::printf("ready switch_off=%d frozen=%d no_micro_step=%d not_started=%d all=%d\n",
                lh::head_dw_ready(false, true, 0, true), lh::head_dw_ready(true, false, 0, true),
                lh::head_dw_ready(true, true, -1, true), lh::head_dw_ready(true, true, 0, false),
                lh::head_dw_ready(true, true, 0, true));
    std::printf("dw_accumulate ms0c0=%d ms0c1=%d ms1c0=%d\n", lh::forward_dw_accumulate(0, 0),
                lh::forward_dw_accumulate(0, 1), lh::forward_dw_accumulate(1, 0));
}

// The switch off (or forward_grad without it): a trainable head keeps upstream's backward
static void off_mode() {
    const Result a = run_step(2, 2, 40, true, ++g_capture);
    std::printf("off copies=%d bwd_dw=%zu logits=%d\n", a.copies, a.calls.size(), a.logits);
}

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "";
    try {
        if (what == "parse") {
            std::printf("head_dw=%d\n", lh::head_dw_in_forward() ? 1 : 0);
            return 0;
        }
        if (what == "compare") { const int bad = compare(); std::printf(bad ? "FAIL\n" : "ok\n"); return bad ? 1 : 0; }
        if (what == "fatal") { fatal_cases(); return 0; }
        if (what == "gates") { gates(); return 0; }
        if (what == "stale") { stale_cases(); return 0; }
        if (what == "off") { off_mode(); return 0; }
    } catch (const std::invalid_argument& e) {
        std::printf("invalid_argument: %s\n", e.what());
        return 3;
    }
    return 2;
}
"""


@pytest.fixture(scope="module")
def probe(tmp_path_factory) -> Path:
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("no C++ compiler (g++, c++ or clang++) to build the T134 probe")
    work = tmp_path_factory.mktemp("lmhead_head_dw")
    for name, text in T107.STUBS.items():
        (work / "stub" / name).parent.mkdir(parents=True, exist_ok=True)
        (work / "stub" / name).write_text(text, encoding="utf-8")
    source = work / "head_dw_probe.cpp"
    source.write_text(PROBE, encoding="utf-8")
    binary = work / "head_dw_probe"
    built = subprocess.run(
        [compiler, "-std=c++20", "-O1", "-Wall", "-Wno-unused-function", "-I", str(work / "stub"), "-I",
         str(REPO / "fork/native/include"), str(source), str(FORK_CPP), str(FORK_DISPATCH), "-o", str(binary)],
        capture_output=True, text=True,
    )
    assert built.returncode == 0, built.stderr[-6000:]
    return binary


CLEAN_ENV = {
    k: v
    for k, v in os.environ.items()
    if not k.startswith(("SUROGATE_FORK_LMHEAD_", "SUROGATE_FULLSTEP_GRAPH_MODE"))
}
ON = {"SUROGATE_FORK_LMHEAD_GRAD": "forward_grad", "SUROGATE_FORK_LMHEAD_HEAD_DW": "1"}


def run(probe: Path, what: str, **env) -> subprocess.CompletedProcess:
    return subprocess.run([str(probe), what], capture_output=True, text=True, env={**CLEAN_ENV, **env}, timeout=300,
                          check=False)


def fields(line: str) -> dict:
    return dict(f.split("=", 1) for f in line.split()[1:] if "=" in f)


def test_same_bits_and_the_same_dw_calls_as_upstream(probe):
    out = run(probe, "compare", **ON)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stdout[-4000:] + out.stderr[-2000:]
    rows = [fields(l) for l in out.stdout.splitlines() if l.startswith("cfg ")]
    assert len(rows) == 2 * 3 * 3
    for r in rows:
        chunks, ga = int(r["chunks"]), int(r["ga"])
        assert r["dw"] == r["dx"] == r["calls"] == "1", r
        assert int(r["n_calls"]) == chunks * ga, r                   # every chunk's dW, once
        assert int(r["fk_bwd_dw"]) == 0 and int(r["copies"]) == ga, r  # the backward copies and runs no GEMM
        assert int(r["up_logits"]) == 2 * chunks * ga and int(r["fk_logits"]) == chunks * ga, r
        assert int(r["up_dx"]) == int(r["fk_dx"]) == chunks * ga, r
    for line in out.stdout.splitlines():
        if line.startswith("acc "):
            r = fields(line)
            chunks, ga = int(r["chunks"]), int(r["ga"])
            # upstream's rule, chunk 0 of micro-step 0 overwrites, everything after accumulates
            expect = "".join("1" if (m > 0 or c != 0) else "0" for m in range(ga) for c in range(chunks))
            assert line.split()[-1] == expect, line
    assert out.stderr.count("SUROGATE_FORK_LMHEAD_HEAD_DW=1: the forward adds the trainable head's weight") == 1


def test_switch_off_keeps_upstreams_backward(probe):
    for env in ({}, {"SUROGATE_FORK_LMHEAD_GRAD": "forward_grad"}, {"SUROGATE_FORK_LMHEAD_HEAD_DW": "0"}):
        out = run(probe, "off", **env)
        assert out.returncode == 0, out.stdout + out.stderr
        r = fields(next(l for l in out.stdout.splitlines() if l.startswith("off ")))
        assert r == {"copies": "0", "bwd_dw": str(2 * 2), "logits": str(2 * 2 * 2)}, (env, r)
        assert "HEAD_DW=1: the forward adds" not in out.stderr


def test_a_backward_that_cannot_pair_throws(probe):
    out = run(probe, "fatal", **ON)
    assert out.returncode == 0, out.stdout + out.stderr
    got = {l.split()[1].rstrip(":"): l.split(":", 1)[1].strip() for l in out.stdout.splitlines() if l.startswith("fatal ")}
    assert got.keys() == {"other_buffer", "accumulate", "capture", "second_forward", "shape", "kd", "custom_dloss"}
    for case, msg in got.items():
        assert msg not in ("none", "other", "invalid") and "SUROGATE_FORK_LMHEAD_HEAD_DW=1" in msg, (case, msg)
    assert "another head-gradient buffer" in got["other_buffer"]
    assert "accumulate flag" in got["accumulate"]
    assert "another capture" in got["capture"]
    assert "another LM-head forward" in got["second_forward"]
    assert "another shape" in got["shape"]
    assert "plain SFT backward" in got["kd"] and "plain SFT backward" in got["custom_dloss"]


def test_an_abandoned_capture_does_not_poison_the_buffer(probe):
    """A capture abandoned between the forward that added dW and its backward (any throw inside the captured
    backward; surogate/_fork/micro_batch_auto.py then builds another trainer in the same process) leaves a record
    that nothing replayed: the next LM-head forward of another capture or an eager one drops it with one note."""
    out = run(probe, "stale", **ON)
    assert out.returncode == 0, out.stdout + out.stderr
    got = {l.split()[1]: fields(l) for l in out.stdout.splitlines() if l.startswith("stale ")}
    assert got["retry_capture"] == {"forward": "none", "backward": "none", "copy": "1"}, got
    assert got["eager"] == {"forward": "none", "backward": "none", "copy": "0", "forward_again": "none"}, got
    assert "another LM-head forward" in out.stdout.split("stale same_capture forward=", 1)[1].splitlines()[0]
    assert out.stderr.count("dropped the record of a captured forward whose capture ended before its backward") == 1


def test_gates(probe):
    out = run(probe, "gates", **ON)
    assert out.returncode == 0, out.stdout + out.stderr
    lines = {l.split()[0]: fields(l) for l in out.stdout.splitlines()}
    assert lines["early"] == {"base": "1", "ms1": "0", "eval": "0", "streaming": "0", "offloading": "0",
                              "world2": "0", "lora": "0", "eager": "0"}
    # 2 ForwardGrad, 1 HoldLogits, 0 Nothing
    assert lines["action"] == {"not_ready": "1", "ready": "2", "kd": "0", "temperature": "1",
                               "softcap_temperature": "0", "fp8": "1", "softcap": "2"}
    assert lines["ready"] == {"switch_off": "0", "frozen": "0", "no_micro_step": "0", "not_started": "0", "all": "1"}
    assert lines["dw_accumulate"] == {"ms0c0": "0", "ms0c1": "1", "ms1c0": "1"}


@pytest.mark.parametrize(
    "env,needle",
    [
        ({"SUROGATE_FORK_LMHEAD_HEAD_DW": "yes", "SUROGATE_FORK_LMHEAD_GRAD": "forward_grad"}, "0 or 1"),
        ({"SUROGATE_FORK_LMHEAD_HEAD_DW": "2", "SUROGATE_FORK_LMHEAD_GRAD": "forward_grad"}, "0 or 1"),
        ({"SUROGATE_FORK_LMHEAD_HEAD_DW": "1"}, "needs SUROGATE_FORK_LMHEAD_GRAD=forward_grad"),
        ({"SUROGATE_FORK_LMHEAD_HEAD_DW": "1", "SUROGATE_FORK_LMHEAD_GRAD": "recompute"}, "forward_grad"),
        ({**ON, "SUROGATE_FULLSTEP_GRAPH_MODE": "fwd"}, "SUROGATE_FULLSTEP_GRAPH_MODE=fwd"),
    ],
)
def test_invalid_switch_values_throw(probe, env, needle):
    out = run(probe, "parse", **env)
    assert out.returncode == 3 and "SUROGATE_FORK_LMHEAD_HEAD_DW" in out.stdout and needle in out.stdout, out.stdout


@pytest.mark.parametrize("env", [{}, {"SUROGATE_FORK_LMHEAD_HEAD_DW": "0"}, ON,
                                 {**ON, "SUROGATE_FULLSTEP_GRAPH_MODE": "fwd_bwd"}])
def test_valid_switch_values_parse(probe, env):
    out = run(probe, "parse", **env)
    want = "1" if env.get("SUROGATE_FORK_LMHEAD_HEAD_DW") == "1" else "0"
    assert out.returncode == 0 and f"head_dw={want}" in out.stdout, out.stdout


def test_bf16_order_matters():
    """Why the forward must keep the backward's chunk order: BF16 accumulation of the chunks' dW contributions in
    order 0..n-1 (what upstream's backward and T134's forward do) gives the same bits each time; T107 reuse's order
    (last chunk first) gives other bits for most inputs, which is why reuse refuses a trainable head."""
    np = pytest.importorskip("numpy")

    def bf16(x):
        u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
        u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
        return u.astype(np.uint32).view(np.float32)

    rng = np.random.default_rng(134)
    differs = 0
    for _ in range(20):
        parts = [bf16(rng.standard_normal((64, 32)).astype(np.float32) * 0.1) for _ in range(4)]
        prior = bf16(rng.standard_normal((64, 32)).astype(np.float32))

        def chain(order, start):
            acc = start.copy()
            for i in order:
                acc = bf16(acc + parts[i])
            return acc

        a, b = chain([0, 1, 2, 3], prior), chain([0, 1, 2, 3], prior)
        assert a.tobytes() == b.tobytes()
        differs += chain([3, 0, 1, 2], prior).tobytes() != a.tobytes()
    assert differs >= 15


def test_hooks_in_the_upstream_files():
    lm = flat(LM_HEAD.read_text(encoding="utf-8"))
    fwd = flat(definition(LM_HEAD, r"void CompiledExecutor::dispatch_fused_lm_head_loss\(const CompiledOp& op\)"))
    assert fwd.count(flat("fork_head_grad = mGrads.get_param_grad(weight_name, accum);")) == 1
    assert fwd.count(flat("mRunState.MainStream, fork_head_grad, &mGrads, "
                          "mExecutionRequest ? mExecutionRequest->micro_step : -1);")) == 1
    call = flat("surogate_fork::lmhead::forward_weight_grad_chunk(fork_res, *fork_head_grad, xF_slice, logits, "
                "nano_step, nano_batch_size, V, C, mRunState.CublasLtHandle, mRunState.CuBlasWorkspace, "
                "mRunState.MainStream);")
    assert fwd.count(call) == 1 and lm.count(call) == 1
    # after the chunk's forward_grad_chunk (dlogits in place), inside the forward's chunk loop 0..n-1
    assert fwd.index(flat("surogate_fork::lmhead::forward_grad_chunk(logits, logsumexp,")) < fwd.index(call)
    assert flat("for (int nano_step = 0; nano_step < lmhead_chunks; ++nano_step) {") in fwd
    bwd = flat(definition(LM_HEAD, r"void CompiledExecutor::dispatch_fused_lm_head_loss_backward\("))
    assert bwd.count(flat("mRunState.MainStream, nullptr, d_weight_ptr ? d_weight_ptr->Data : nullptr, "
                          "d_weight_accumulate);")) == 1
    # the backward the forward reproduces: chunks 0..n-1 (no reuse for a trainable head), upstream's accumulate rule
    # and GEMM call; forward_weight_grad_chunk makes the same call with the forward's flag
    assert flat("for (int nano_step : surogate_fork::lmhead::chunk_order(lmhead_chunks, fork_plan.reuse_last)) {") in bwd
    assert flat("const bool accumulate = d_weight_accumulate || (nano_step != 0);") in bwd
    assert flat("matmul(*d_weight_ptr, xF_slice, logits, std::nullopt, nullptr, nullptr, mRunState.CublasLtHandle, "
                "mRunState.CuBlasWorkspace, static_cast<int>(C), static_cast<int>(V), "
                "static_cast<int>(nano_batch_size), swap_transpose(EMMTranspose::TN), accumulate, "
                "mRunState.MainStream);") in bwd
    assert flat("d_weight_accumulate = mAccumulateTensors.count(op.outputs[1].name) > 0;") in bwd
    disp = flat(definition(FORK_DISPATCH, r"void forward_weight_grad_chunk\("))
    assert flat("matmul(d_weight, xF_rows, dlogits, std::nullopt, nullptr, nullptr, handle, workspace, C, V, "
                "static_cast<int>(rows), dsl::swap_transpose(EMMTranspose::TN), accumulate, stream);") in disp
    assert flat("const bool accumulate = res.weight_grad_accumulate || chunk != 0;") in disp
    # the micro-step's flag: mAccumulate (micro_step > 0) for a gradient that is neither streamed nor a block gradient
    bind = flat(definition(BWD_BIND, r"void CompiledExecutor::bind_param_gradient_tensors_for_backward\(\)"))
    assert flat("if (accumulate) { mAccumulateTensors.insert(grad_name); }") in bind
    store = flat(GRAD_STORE.read_text(encoding="utf-8"))
    assert flat("mAccumulate = micro_step > 0; if (!mAccumulate) { zero_all(stream);") in store
    assert flat("if (mStreamGrads && is_block_grad(name)) { accumulate = false; } else { accumulate = mAccumulate; }") in store
    ge = GRAPH_EXEC.read_text(encoding="utf-8")
    assert '#include "surogate_fork/lmhead_passes.h"  // fork T134' in ge
    fe = flat(definition(GRAPH_EXEC, r"ExecutionResult GraphExecutor::execute_forward\(const ExecutionRequest& request"))
    early = flat("if (surogate_fork::lmhead::start_micro_step_early(&mGrads, request.micro_step, "
                 "!request.reduce_loss_on_completion && !request.decoding(), mGrads.is_streaming_grads(), "
                 "mGrads.is_offloading(), comm.world_size(), rs.is_lora_only_mode(), rs.MainStream)) { "
                 "mGrads.start_micro_step(rs.MainStream, request.micro_step, request.grad_accum_steps); }")
    assert fe.count(early) == 1
    assert fe.index(early) < fe.index(flat("execute_forward(request.batch, request.sequence, comm,"))
    be = flat(definition(GRAPH_EXEC, r"ExecutionResult GraphExecutor::execute_backward\(const ExecutionRequest& request"))
    skip = flat("if (surogate_fork::lmhead::micro_step_started_early(&grads, request.micro_step, rs.MainStream)) {")
    assert be.count(skip) == 1
    assert be.index(skip) < be.index(flat("} else if (request.micro_step == 0) {")) < be.index(
        flat("grads.start_micro_step(grad_stream, request.micro_step, request.grad_accum_steps);"))
    # the early branch gives the store the is-last flag start_micro_step would have set from the backward's count
    # (the forward request carries grad_accum_steps = 1)
    assert be.count(flat("grads.fork_set_last_micro_step(request.micro_step == request.grad_accum_steps - 1); } "
                         "else if (request.micro_step == 0) {")) == 1
    assert be.index(skip) < be.index(flat("grads.fork_set_last_micro_step("))
    assert flat("mIsLastMicroStep = (micro_step == total_steps - 1);") in store
    gsh = flat(GRAD_STORE.with_suffix(".h").read_text(encoding="utf-8"))
    assert flat("void fork_set_last_micro_step(bool last) { mIsLastMicroStep = last; }") in gsh
    assert flat("ExecutionRequest request; request.batch = inputs.Sizes[0];") in flat(
        PROFILE.read_text(encoding="utf-8")) and "request.grad_accum_steps" not in definition(
        PROFILE, r"ExecutionRequest CausalLMExecutionProfile::make_forward_request\(")
    # nothing else in the two files starts a micro-step of the base gradients
    assert len(re.findall(r"\bgrads\.start_micro_step\(|mGrads\.start_micro_step\(", ge)) == 3
