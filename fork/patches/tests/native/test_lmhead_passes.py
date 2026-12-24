"""Ledger topics T107, T108 and T109 (work the fused LM head does in training that changes no result), without a GPU.

The probe compiles, as host C++, the fork's planning (fork/native/include/surogate_fork/lmhead_passes.h and the real
fork/native/src/lmhead_passes.cpp) and its executor-facing calls (the real fork/native/src/lmhead_dispatch.cpp),
against stub headers (STUBS: the CUDA runtime with malloc allocations and a capture state the probe sets, Tensor,
cuBLASLt, and the kernel and GEMM declarations, which the probe defines on its model with their arguments checked),
the fork's two kernels from fork/native/src/lmhead_passes.cu, and upstream's kernels as they stand in the sources: the chunked
cross-entropy forward and backward, the temperature scaling and the softcap kernels from fused_classifier.cu, and the
ordered compaction, gather and scatter kernels from lmhead_compact.cu. Blocks run as one thread except the
compaction and pad kernels, which run as blocks of OS threads with a real barrier and real warp ballots.

On top of them a model of dispatch_fused_lm_head_loss and its backward (uncompacted and compacted) follows the
dispatch's structure step for step: the same kernels in the same order, the fork's decisions and calls taken from the
real functions (the per-chunk reuse tests are the ones the hooks call; HOOK_CALLS pins each fork call of the hooks as
whole text, so the model's arguments are the hook's), and a GEMM with a fixed summation order (the probe's stand-in for cuBLASLt's determinism, which upstream's
backward already assumes when it reads the forward's logsumexp). The probe runs once per SUROGATE_FORK_LMHEAD_GRAD
value (the mode is read once per process) and prints a hash of every result; the test then requires:

- recompute (upstream), reuse and forward_grad give the same bits for d_xF and the losses, for 1-4 chunks, with and
  without softcap and per-token temperatures, uncompacted, compacted eagerly and compacted with a planned row count,
  over three micro-step schedules: train_step_graphed's (eager warmup, the full-step capture, its replay), all eager,
  and GraphExecutor's own graphs (a backward graph captured on the first backward and replayed after eager forwards,
  or both graphs captured and replayed); a replay runs only the device part with what its capture decided;
- forward_grad only under the full-step capture, its copy only in the forward's capture, the forward never
  allocates, and the stderr notes name each kind (reuse, copy, fallback) once;
- the backward runs chunks, chunks - 1 and 0 logits GEMMs (and 0 input-gradient GEMMs for forward_grad), except where
  the rule says it must recompute (softcap with temperature, a trainable head, distillation, a custom d_loss for
  forward_grad, an evaluation forward or a second backward in between);
- d_xF against a float64 oracle of the same loss (BF16 tolerance);
- T108: all-ones inverse temperatures leave the same bits with the pass skipped; values that are not all exactly 1, a
  softcap, or a range outside the recorded upload keep the pass;
- T109: the planned row count (granule, fixed rows, monotonic growth, recapture only when a step needs more rows,
  reset_plan for a new trainer at an old run-state address), the stack margin the warmup's shrink keeps,
  the pad kernel (first ignored row in the padded slots, overflow flag, nothing when the count equals the rows) and
  the zero kernel (16-byte and scalar paths), and the padded compaction gives the eager compaction's bits in the
  model (on a GPU the GEMMs see another M: within tolerance, as the ledger says);
- every switch value outside its list throws std::invalid_argument naming the variable.

The pins check that the upstream files carry the hooks this model follows. GPU behaviour is unverified here;
fork/docs/performance.md gives the RTX 5090 runs (fork/card/experiments.toml, topics T107-T109).
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
CLASSIFIER = REPO / "csrc/src/kernels/fused_classifier.cu"
COMPACT = REPO / "csrc/src/kernels/lmhead_compact.cu"
KERNELS_H = REPO / "csrc/src/kernels/kernels.h"
LM_HEAD = REPO / "csrc/src/runtime/ops/fused_lm_head_loss.cpp"
MODEL_EXEC = REPO / "csrc/src/runtime/dsl/dsl_model_execution.cpp"
PY_TRAIN = REPO / "csrc/src/binding/py_train.cpp"
SFT_CONFIG = REPO / "surogate/core/config/sft_config.py"
FORK_H = REPO / "fork/native/include/surogate_fork/lmhead_passes.h"
FORK_CPP = REPO / "fork/native/src/lmhead_passes.cpp"
FORK_CU = REPO / "fork/native/src/lmhead_passes.cu"
FORK_DISPATCH = REPO / "fork/native/src/lmhead_dispatch.cpp"
CMAKE = REPO / "fork/native/cmake/fork_native.cmake"
PY_MODULE = REPO / "surogate/_fork/lmhead_compact.py"


def definition(path: Path, signature: str, terminator: str = "") -> str:
    """The first definition matching `signature` (a regex) through its closing brace; comments skipped."""
    text = path.read_text(encoding="utf-8")
    match = re.search(signature + r"[^;{]*\{", text)
    assert match, f"{path.relative_to(REPO)}: no definition matching {signature!r}"
    depth, i = 1, match.end()
    while i < len(text):
        two = text[i : i + 2]
        if two == "//":
            i = text.index("\n", i)
            continue
        if two == "/*":
            i = text.index("*/", i) + 2
            continue
        c = text[i]
        if c in "\"'":
            j = i + 1
            while text[j] != c:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        depth += {"{": 1, "}": -1}.get(c, 0)
        if depth == 0:
            return text[match.start() : i + 1] + terminator
        i += 1
    raise AssertionError(f"{path.relative_to(REPO)}: unbalanced braces after {signature!r}")


def line_matching(path: Path, pattern: str) -> str:
    match = re.search(pattern, path.read_text(encoding="utf-8"), re.MULTILINE)
    assert match, f"{path.relative_to(REPO)}: no line matching {pattern!r}"
    return match.group(0)


# Stubs of the headers fork/native/src/lmhead_passes.cpp and fork/native/src/lmhead_dispatch.cpp include, so both
# compile as they are: device memory is host memory, mapped host memory maps to itself, the capture state of the
# stream is what the probe sets (probe_capture()), and a device copy is a memcpy the probe records (a graph replays
# the copy it recorded). The kernels and the GEMM lmhead_dispatch.cpp calls are defined by the probe on its model.
STUBS = {
    "cuda_runtime.h": r"""
#pragma once
#include <cstddef>
#include <cstdlib>
#include <cstring>
typedef int cudaError_t;
constexpr cudaError_t cudaSuccess = 0;
constexpr unsigned cudaHostAllocMapped = 2;
struct CUstream_st;
typedef CUstream_st* cudaStream_t;
enum cudaStreamCaptureStatus {
    cudaStreamCaptureStatusNone = 0, cudaStreamCaptureStatusActive = 1, cudaStreamCaptureStatusInvalidated = 2 };
enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
struct ProbeCapture { cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone; unsigned long long id = 0; };
inline ProbeCapture& probe_capture() { static ProbeCapture c; return c; }
struct ProbeCopy { void* dst = nullptr; const void* src = nullptr; std::size_t bytes = 0; };
inline ProbeCopy& probe_last_copy() { static ProbeCopy c; return c; }
inline const char* cudaGetErrorString(cudaError_t) { return "stub"; }
inline cudaError_t cudaMalloc(void** p, std::size_t n) { *p = std::calloc(n ? n : 1, 1); return *p ? 0 : 2; }
inline int& probe_frees() { static int n = 0; return n; }
inline cudaError_t cudaFree(void* p) { if (p) { std::free(p); ++probe_frees(); } return 0; }
inline cudaError_t cudaHostAlloc(void** p, std::size_t n, unsigned) { *p = std::calloc(n ? n : 1, 1); return *p ? 0 : 2; }
inline cudaError_t cudaHostGetDevicePointer(void** d, void* h, unsigned) { *d = h; return 0; }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) { *s = probe_capture().status; return 0; }
inline cudaError_t cudaStreamGetCaptureInfo(cudaStream_t, cudaStreamCaptureStatus* s, unsigned long long* id = nullptr) {
    *s = probe_capture().status;
    if (id) *id = probe_capture().id;
    return 0;
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, std::size_t n, cudaMemcpyKind, cudaStream_t) {
    std::memcpy(dst, src, n);
    probe_last_copy() = {dst, src, n};
    return 0;
}
""",
    "cublasLt.h": r"""
#pragma once
struct cublasLtContext;
typedef cublasLtContext* cublasLtHandle_t;
""",
    "utilities/dtype.h": r"""
#pragma once
enum class ETensorDType : int { FP32, BF16, FP16, INT32, INT8, FP8_E4M3, FP8_E5M2, FP4_E2M1, BYTE };
constexpr int get_dtype_size(const ETensorDType t) {
    return t == ETensorDType::FP32 || t == ETensorDType::INT32 ? 4
         : t == ETensorDType::BF16 || t == ETensorDType::FP16 ? 2 : 1;
}
""",
    "utilities/utils.h": r"""
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#define CUDA_CHECK(status) do { if ((status) != cudaSuccess) { std::printf("CUDA_CHECK %s\n", #status); std::exit(9); } } while (0)
""",
    "utilities/tensor.h": r"""
#pragma once
#include <array>
#include <cstddef>
#include <vector>
#include "dtype.h"
#include "utils.h"
constexpr int MAX_TENSOR_DIM = 5;
struct Tensor {  // the members and functions lmhead_dispatch.cpp uses, as utilities/tensor.h has them
    ETensorDType DType = ETensorDType::BYTE;
    std::array<long, MAX_TENSOR_DIM> Sizes{};
    std::byte* Data = nullptr;
    float* Stats = nullptr;
    int Rank = 0;
    int Device = -1;
    constexpr std::size_t nelem() const { std::size_t n = 1; for (int i = 0; i < Rank; ++i) n *= Sizes[i]; return n; }
    constexpr std::size_t bytes() const { return nelem() * get_dtype_size(DType); }
    static Tensor empty(ETensorDType dtype, const std::vector<long>& shape) {
        Tensor t;
        t.DType = dtype;
        t.Rank = (int)shape.size();
        for (int i = 0; i < t.Rank; ++i) t.Sizes[i] = shape[i];
        for (int i = t.Rank; i < MAX_TENSOR_DIM; ++i) t.Sizes[i] = 1;
        return t;
    }
};
""",
    "kernels/kernels.h": r"""
#pragma once
#include <optional>
#include <cublasLt.h>
#include "utilities/tensor.h"
enum class EMMTranspose { TT, TN, NT, NN };
struct KdBackwardArgs;
constexpr int CROSS_ENTROPY_MAX_FUSED_SIZE = 64;  // the probe's vocabulary (100) takes the chunked kernel
void fused_cross_entropy_backward(Tensor& dlogits, const Tensor& logits, const Tensor* logsumexp, const Tensor& dloss,
                                  const Tensor& targets, int BT, int V, int P, float softcap, cudaStream_t stream,
                                  const KdBackwardArgs* kd = nullptr);
void chunked_cross_entropy_backward(Tensor& dlogits, const Tensor& logits, const Tensor* logsumexp, const Tensor& dloss,
                                    const Tensor& targets, int BT, int V, int P, float softcap, cudaStream_t stream,
                                    const KdBackwardArgs* kd = nullptr);
void matmul(Tensor& c, const Tensor& a, const Tensor& b, std::optional<Tensor> bias, const float* scale_a,
            const float* scale_b, cublasLtHandle_t handle, Tensor& workspace, int M, int N, int K, EMMTranspose mode,
            bool accumulate, cudaStream_t stream);
""",
    "runtime/executor/graph_executor_utils.h": r"""
#pragma once
#include "kernels/kernels.h"
namespace dsl {
EMMTranspose swap_transpose(EMMTranspose mode);
}
""",
}

PRELUDE = r"""
#include <math.h>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
#define __shared__ static
struct probe_dim3 { unsigned int x, y, z; };
static probe_dim3 blockIdx{0, 0, 0}, gridDim{1, 1, 1};
static thread_local probe_dim3 threadIdx{0, 0, 0}, blockDim{1, 1, 1};
struct ProbeWarp { std::unique_ptr<std::barrier<>> sync; unsigned bits[32]; };
static std::unique_ptr<std::barrier<>> probe_block_sync;
static std::vector<ProbeWarp> probe_warps;
static std::mutex probe_atomic;
static inline void __syncthreads() { if (probe_block_sync) probe_block_sync->arrive_and_wait(); }
static inline unsigned __ballot_sync(unsigned, int predicate) {
    if (probe_warps.empty()) return predicate ? 1u : 0u;
    ProbeWarp& w = probe_warps[threadIdx.x / 32];
    w.bits[threadIdx.x % 32] = predicate ? 1u : 0u;
    w.sync->arrive_and_wait();
    unsigned mask = 0;
    for (int l = 0; l < 32; ++l) mask |= w.bits[l] << l;
    w.sync->arrive_and_wait();
    return mask;
}
static inline int __popc(unsigned v) { return __builtin_popcount(v); }
static inline int atomicMin(int* a, int v) { std::lock_guard<std::mutex> l(probe_atomic); int o = *a; if (v < o) *a = v; return o; }
static inline float atomicAdd(float* a, float v) { std::lock_guard<std::mutex> l(probe_atomic); float o = *a; *a += v; return o; }
static inline int atomicAdd(int* a, int v) { std::lock_guard<std::mutex> l(probe_atomic); int o = *a; *a += v; return o; }
template <class F> static void run_block(int threads, F&& body) {
    if (threads == 1) { threadIdx = {0, 0, 0}; blockDim = {1, 1, 1}; body(); return; }
    if (threads % 32 != 0) std::exit(6);
    probe_block_sync = std::make_unique<std::barrier<>>(threads);
    probe_warps = std::vector<ProbeWarp>(threads / 32);
    for (ProbeWarp& w : probe_warps) w.sync = std::make_unique<std::barrier<>>(32);
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&body, t, threads] {
            threadIdx = {static_cast<unsigned>(t), 0, 0};
            blockDim = {static_cast<unsigned>(threads), 1, 1};
            body();
        });
    for (std::thread& t : pool) t.join();
    probe_warps.clear();
    probe_block_sync.reset();
}
static inline float warpReduceMax(float v) { return v; }
static inline float warpReduceSum(float v) { return v; }

struct nv_bfloat16 {  // round to nearest even, as __float2bfloat16 (the probe has no NaN)
    std::uint16_t bits;
    nv_bfloat16() = default;
    nv_bfloat16(float value) {
        std::uint32_t u;
        std::memcpy(&u, &value, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        bits = static_cast<std::uint16_t>(u >> 16);
    }
    operator float() const {
        std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
        float value;
        std::memcpy(&value, &u, 4);
        return value;
    }
};
static inline nv_bfloat16 __float2bfloat16(float v) { return nv_bfloat16(v); }
struct uint4 { unsigned x, y, z, w; };
static inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return {a, b, c, d}; }
"""

MODEL = r"""
// =============================================================================== the model of the fused LM head
namespace lh = surogate_fork::lmhead;
using bf16 = nv_bfloat16;

static std::uint64_t fnv(const void* p, std::size_t n, std::uint64_t h = 1469598103934665603ull) {
    const auto* b = static_cast<const unsigned char*>(p);
    for (std::size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
static std::uint32_t rng_state = 12345;
static float urand() { rng_state = rng_state * 1664525u + 1013904223u; return (rng_state >> 8) * (1.0f / 16777216.0f); }

struct Counters { int fwd_logits = 0, fwd_dx = 0, bwd_logits = 0, bwd_dx = 0, temp_passes = 0, copies = 0; };

enum Sched { Graphed = 0, EagerOnly = 1, ExecBwd = 2, ExecBoth = 3 };

struct Config {
    int R = 24, C = 16, V = 100, chunks = 2;
    float softcap = 0.0f;
    int temp = 0;                    // 0 none, 1 all ones, 2 mixed
    int compact = 0;                 // 0 off, 1 eager (read-back), 2 planned rows (T109)
    long granule = 8;
    bool head_trainable = false, kd = false, custom_dloss = false;
    int intrude = 0;                 // 1: an evaluation forward between forward and backward; 2: a second backward
    int sched = Graphed;             // the micro-step schedule (run_config)
    std::string name;
};

struct Run {
    Config cfg;
    std::vector<bf16> x, W, out, dx;
    std::vector<int> targets, idx;
    std::vector<float> inv, lse, chunk_lse, losses, dloss;
    int nvalid_dev = 0;
    const float* inv_member = nullptr;   // CompiledExecutor::mInvTemperatureGpu
    int compact_nvalid = -1;             // CompiledExecutor::mLmheadCompactNValid
    Counters k;
    bool exec_capture = false;       // CompiledExecutor::mCapturing
    int chunk_size = 48, bwd_chunk = 40; // vocabulary chunks of the CE kernels (small, so V spans several)
};

static void gemm_logits(Run& m, bf16* out, const bf16* x, long rows) {  // logits = x W^T, a fixed order
    for (long r = 0; r < rows; ++r)
        for (int v = 0; v < m.cfg.V; ++v) {
            float acc = 0.0f;
            for (int c = 0; c < m.cfg.C; ++c) acc += float(x[r * m.cfg.C + c]) * float(m.W[(size_t)v * m.cfg.C + c]);
            out[r * m.cfg.V + v] = bf16(acc);
        }
}
static void gemm_dx(Run& m, bf16* dx, const bf16* dlog, long rows) {  // d_xF = dlogits W, a fixed order
    for (long r = 0; r < rows; ++r)
        for (int c = 0; c < m.cfg.C; ++c) {
            float acc = 0.0f;
            for (int v = 0; v < m.cfg.V; ++v) acc += float(dlog[r * m.cfg.V + v]) * float(m.W[(size_t)v * m.cfg.C + c]);
            dx[r * m.cfg.C + c] = bf16(acc);
        }
}
static void softcap_rows(Run& m, bf16* p, long rows) {
    blockDim = {1, 1, 1}; threadIdx = {0, 0, 0};
    const long n = rows * m.cfg.V;
    for (long i = 0; i < n; ++i) { blockIdx.x = (unsigned)i; softcap_logits_kernel<bf16>(p, 1.0f / m.cfg.softcap, m.cfg.softcap, n); }
}
static void softcap_back(Run& m, bf16* d, const bf16* capped, long rows) {
    blockDim = {1, 1, 1}; threadIdx = {0, 0, 0};
    const long n = rows * m.cfg.V;
    for (long i = 0; i < n; ++i) { blockIdx.x = (unsigned)i; softcap_logits_backward_kernel<bf16, bf16>(d, capped, 1.0f / m.cfg.softcap, n); }
}
static void scale_rows(Run& m, bf16* p, const float* inv, long rows) {
    ++m.k.temp_passes;
    blockDim = {1, 1, 1}; threadIdx = {0, 0, 0};
    for (long r = 0; r < rows; ++r)
        for (int c = 0; c < m.cfg.V; ++c) { blockIdx.x = (unsigned)r; blockIdx.y = (unsigned)c; scale_logits_rows_kernel<bf16>(p, inv, (int)rows, m.cfg.V, m.cfg.V); }
    blockIdx.y = 0;
}
static void ce_forward(Run& m, bf16* logits, float* losses, float* lse, float* chunk_lse, const int* tgt, long rows, float softcap) {
    const int n_chunks = (m.cfg.V + m.chunk_size - 1) / m.chunk_size;
    blockDim = {1, 1, 1}; threadIdx = {0, 0, 0};
    int valid = 0;
    for (long r = 0; r < rows; ++r)
        for (int c = 0; c < n_chunks; ++c) {
            blockIdx.x = (unsigned)r; blockIdx.y = (unsigned)c;
            chunked_cross_entropy_forward_kernel<bf16>(logits, losses, chunk_lse, tgt, &valid, (int)rows, m.cfg.V, m.cfg.V, n_chunks, m.chunk_size, softcap);
        }
    blockIdx.y = 0;
    for (long r = 0; r < rows; ++r) { blockIdx.x = (unsigned)r; logsumexp_reduce_kernel(lse, chunk_lse, (int)rows, n_chunks); }
    for (long r = 0; r < rows; ++r) { blockIdx.x = (unsigned)r; finalize_loss_kernel(losses, lse, tgt, (int)rows); }
}
static void ce_backward(Run& m, bf16* logits, const float* lse, const float* dloss, const int* tgt, long rows, float softcap) {
    const int n_blocks = (m.cfg.V + m.bwd_chunk - 1) / m.bwd_chunk;
    blockDim = {1, 1, 1}; threadIdx = {0, 0, 0};
    for (long r = 0; r < rows; ++r)
        for (int b = 0; b < n_blocks; ++b) {
            blockIdx.x = (unsigned)r; blockIdx.y = (unsigned)b;
            chunked_cross_entropy_backward_kernel<bf16>(logits, logits, lse, dloss, tgt, (int)rows, m.cfg.V, m.cfg.V, m.bwd_chunk, softcap);
        }
    blockIdx.y = 0;
}

static void init(Run& m, const Config& cfg) {
    m.cfg = cfg;
    rng_state = 12345;
    const int R = cfg.R, C = cfg.C, V = cfg.V;
    m.x.resize((size_t)R * C); m.W.resize((size_t)V * C);
    for (auto& v : m.x) v = bf16(urand() * 4.0f - 2.0f);
    for (auto& v : m.W) v = bf16(urand() * 1.0f - 0.5f);
    m.targets.resize(R);
    for (int r = 0; r < R; ++r) m.targets[r] = (r % 3 == 0 || r < 5) ? -100 : (int)(urand() * V) % V;
    m.inv.assign(R, 1.0f);
    if (cfg.temp == 2) for (int r = 0; r < R; ++r) m.inv[r] = 1.0f / (0.7f + 0.6f * urand());
    if (cfg.temp) lh::note_inv_temperature(m.inv.data(), (size_t)R, m.inv.data());  // the upload records the values
    m.inv_member = cfg.temp ? m.inv.data() : nullptr;
    m.out.assign((size_t)R * V, bf16(0.0f));  // [rows a chunk, V]; sized for every row
    m.lse.assign(R, 0.0f); m.chunk_lse.assign((size_t)R * 8, 0.0f); m.losses.assign(R, 0.0f);
    // stale slots name a valid row (R - 1 is one), so an unpadded slot would count that row twice
    m.dx.assign((size_t)R * C, bf16(0.0f)); m.idx.assign(R, R - 1);
    m.dloss.assign(R, 1.0f);
    if (cfg.custom_dloss) for (int r = 0; r < R; ++r) m.dloss[r] = 0.25f + urand();
}

// ---------------------------------------------------------------- tensors over the model's buffers
static Tensor tview(const void* p, ETensorDType dtype, std::vector<long> dims) {
    Tensor t = Tensor::empty(dtype, dims);
    t.Data = (std::byte*)p;
    return t;
}
static Run* g_run = nullptr;  // the run the stub kernels below work on
static int chunked_ce_calls = 0, fused_ce_calls = 0;

// lmhead_dispatch.cpp's kernels and GEMM (the stub kernels/kernels.h declares them): the model's own, with the
// arguments checked against the backward's calls of them in fused_lm_head_loss.cpp.
static void ce_backward(Run& m, bf16* logits, const float* lse, const float* dloss, const int* tgt, long rows, float softcap);
static void gemm_dx(Run& m, bf16* dx, const bf16* dlog, long rows);
static void ce_backward_stub(Tensor& dl, const Tensor& lg, const Tensor* lse, const Tensor& dloss, const Tensor& tg,
                             int BT, int V, int P, float softcap, const KdBackwardArgs* kd) {
    // in place on the logits, V == P, the forward's logsumexp, no distillation; d_loss null reads 1.0f
    if (dl.Data != lg.Data || V != P || V != g_run->cfg.V || !lse || kd || dloss.DType != ETensorDType::FP32) std::exit(7);
    ce_backward(*g_run, (bf16*)dl.Data, (const float*)lse->Data, (const float*)dloss.Data, (const int*)tg.Data, BT, softcap);
}
void chunked_cross_entropy_backward(Tensor& dl, const Tensor& lg, const Tensor* lse, const Tensor& dloss, const Tensor& tg,
                                    int BT, int V, int P, float softcap, cudaStream_t, const KdBackwardArgs* kd) {
    ++chunked_ce_calls;
    ce_backward_stub(dl, lg, lse, dloss, tg, BT, V, P, softcap, kd);
}
void fused_cross_entropy_backward(Tensor& dl, const Tensor& lg, const Tensor* lse, const Tensor& dloss, const Tensor& tg,
                                  int BT, int V, int P, float softcap, cudaStream_t, const KdBackwardArgs* kd) {
    ++fused_ce_calls;
    ce_backward_stub(dl, lg, lse, dloss, tg, BT, V, P, softcap, kd);
}
void matmul(Tensor& c, const Tensor& a, const Tensor& b, std::optional<Tensor> bias, const float* sa, const float* sb,
            cublasLtHandle_t, Tensor&, int M, int N, int K, EMMTranspose mode, bool accumulate, cudaStream_t) {
    // the backward's input-gradient GEMM: d_xF[N, M] = dlogits[N, K] . W[K, M], (C, rows, V, swap(NN), no accumulate)
    Run& m = *g_run;
    if (bias || sa || sb || accumulate || mode != dsl::swap_transpose(EMMTranspose::NN) || M != m.cfg.C ||
        K != m.cfg.V || a.Data != (const std::byte*)m.W.data() || c.Sizes[0] != N || c.DType != ETensorDType::BF16)
        std::exit(8);
    gemm_dx(m, (bf16*)c.Data, (const bf16*)b.Data, N);
}
namespace dsl {
EMMTranspose swap_transpose(EMMTranspose mode) {  // as graph_executor_utils.cpp
    switch (mode) {
        case EMMTranspose::NN: return EMMTranspose::NN;
        case EMMTranspose::NT: return EMMTranspose::TN;
        case EMMTranspose::TN: return EMMTranspose::NT;
        case EMMTranspose::TT: return EMMTranspose::TT;
    }
    return EMMTranspose::NN;
}
}  // namespace dsl

// ---------------------------------------------------------------- captures and replays
// A phase runs eagerly, under the trainer's full-step capture (outer: CompiledExecutor::mCapturing false), or under
// one of GraphExecutor's own graphs (mCapturing true). A replay runs only the device part with what the host part
// decided at capture time: no forget, hold, take, learn or allocation.
enum Phase { Eager = 0, Outer = 1, Exec = 2, Replay = 3 };
static void enter(Run& m, int phase, unsigned long long id) {
    const bool capturing = phase == Outer || phase == Exec;
    probe_capture().status = capturing ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
    probe_capture().id = capturing ? id : 0;
    m.exec_capture = phase == Exec;
}
struct FwdBake { Tensor grad{}; const float* inv = nullptr; };
struct BwdBake { lh::BackwardPlan plan; const float* inv = nullptr; ProbeCopy copy; };

// ---------------------------------------------------------------- dispatch_fused_lm_head_loss (uncompacted, training)
static void forward_plain(Run& m, bool training, const FwdBake* replay = nullptr, FwdBake* bake = nullptr) {
    const long BT = m.cfg.R, nano = BT / m.cfg.chunks;
    const int V = m.cfg.V, C = m.cfg.C;
    FwdBake p;
    lh::Resident res;
    std::optional<lh::InvTemperatureScope> scope;
    if (replay) {
        p = *replay;
    } else {
        lh::forget(m.out.data(), nullptr);
        scope.emplace(m.inv_member, m.cfg.R, m.cfg.softcap);
        res.shape = {m.out.data(), m.targets.data(), BT, -1, nano, V, C, m.cfg.softcap, m.inv_member};
        lh::ForwardFacts f;
        f.mode = lh::grad_mode(); f.training_forward = training; f.distillation = m.cfg.kd;
        f.temperature = m.inv_member != nullptr; f.softcap = m.cfg.softcap > 0.0f; f.head_trainable = m.cfg.head_trainable;
        p.grad = lh::forward_gradient_buffer(f, res, BT, C, m.exec_capture, nullptr);
        p.inv = m.inv_member;
    }
    const bool fuse = m.cfg.softcap > 0.0f && p.inv == nullptr;
    Tensor W = tview(m.W.data(), ETensorDType::BF16, {V, C}), ws = Tensor::empty(ETensorDType::BYTE, {1});
    for (int s = 0; s < m.cfg.chunks; ++s) {
        const long off = s * nano;
        gemm_logits(m, m.out.data(), m.x.data() + off * C, nano); ++m.k.fwd_logits;
        if (m.cfg.softcap > 0.0f && !fuse) softcap_rows(m, m.out.data(), nano);
        if (p.inv) scale_rows(m, m.out.data(), p.inv + off, nano);
        ce_forward(m, m.out.data(), m.losses.data() + off, m.lse.data() + off, m.chunk_lse.data() + off * 8, m.targets.data() + off, nano, fuse ? m.cfg.softcap : 0.0f);
        if (p.grad.Data) {  // as the hook: the chunk's backward with d_loss = 1, the CE forward's softcap
            Tensor logits = tview(m.out.data(), ETensorDType::BF16, {nano, V});
            Tensor lse = tview(m.lse.data() + off, ETensorDType::FP32, {nano});
            Tensor tgt = tview(m.targets.data() + off, ETensorDType::INT32, {nano});
            lh::forward_grad_chunk(logits, &lse, tgt, nano, V, fuse ? m.cfg.softcap : 0.0f, W, p.grad, off, C, nullptr, ws, nullptr);
            ++m.k.fwd_dx;
        }
    }
    if (!replay && res.held != lh::Held::Nothing) { res.last_row0 = (m.cfg.chunks - 1) * nano; res.last_rows = nano; lh::hold(res); }
    if (bake) *bake = p;
}

static void backward_plain(Run& m, const BwdBake* replay = nullptr, BwdBake* bake = nullptr) {
    const long BT = m.cfg.R, nano = BT / m.cfg.chunks;
    const int V = m.cfg.V, C = m.cfg.C;
    BwdBake b;
    std::optional<lh::InvTemperatureScope> scope;
    if (replay) {
        b = *replay;
        if (b.copy.bytes) { std::memcpy(b.copy.dst, b.copy.src, b.copy.bytes); ++m.k.copies; }  // the graph's copy node
    } else {
        scope.emplace(m.inv_member, m.cfg.R, m.cfg.softcap);
        Tensor dx = tview(m.dx.data(), ETensorDType::BF16, {BT, C});
        probe_last_copy() = {};
        b.plan = lh::backward_plan_for({m.out.data(), m.targets.data(), BT, -1, nano, V, C, m.cfg.softcap, m.inv_member},
                                       m.cfg.kd, m.cfg.head_trainable, !m.cfg.custom_dloss, &dx, nullptr);
        b.inv = m.inv_member;
        b.copy = probe_last_copy();
        if (b.copy.bytes) ++m.k.copies;
    }
    if (bake) *bake = b;
    if (b.plan.copy_gradient) return;  // the hook returns: backward_plan_for copied d_xF
    const bool fuse = m.cfg.softcap > 0.0f && b.inv == nullptr;
    for (int s : lh::chunk_order(m.cfg.chunks, b.plan.reuse_last)) {
        const long off = s * nano;
        const bool reused = lh::reused_chunk(b.plan, s, m.cfg.chunks);
        if (!reused) { gemm_logits(m, m.out.data(), m.x.data() + off * C, nano); ++m.k.bwd_logits; }
        if (m.cfg.softcap > 0.0f && !fuse) softcap_rows(m, m.out.data(), nano);
        std::vector<bf16> capped;
        if (m.cfg.softcap > 0.0f && !fuse) capped.assign(m.out.begin(), m.out.begin() + nano * V);
        if (b.inv && !reused) scale_rows(m, m.out.data(), b.inv + off, nano);
        ce_backward(m, m.out.data(), m.lse.data() + off, m.dloss.data() + off, m.targets.data() + off, nano, fuse ? m.cfg.softcap : 0.0f);
        if (b.inv) scale_rows(m, m.out.data(), b.inv + off, nano);
        if (!capped.empty()) softcap_back(m, m.out.data(), capped.data(), nano);
        gemm_dx(m, m.dx.data() + off * C, m.out.data(), nano); ++m.k.bwd_dx;
    }
}

// ---------------------------------------------------------------- the compacted forward and backward
static void gather_rows(const bf16* src, const int* idx, bf16* dst, int n, int C) {
    blockDim = {1, 1, 1}; threadIdx = {0, 0, 0};
    for (int r = 0; r < n; ++r) { blockIdx.x = (unsigned)r; gather_rows_kernel<bf16>(src, idx, dst, n, C); }
}
static void gather_ints(const int* src, const int* idx, int* dst, int n) {
    blockDim = {1, 1, 1}; threadIdx = {0, 0, 0};
    for (int r = 0; r < n; ++r) { blockIdx.x = (unsigned)r; gather_int_kernel(src, idx, dst, n); }
}
static void gather_floats(const float* src, const int* idx, float* dst, int n) {
    blockDim = {1, 1, 1}; threadIdx = {0, 0, 0};
    for (int r = 0; r < n; ++r) { blockIdx.x = (unsigned)r; gather_float_kernel(src, idx, dst, n); }
}
static void zero_pad(bf16* rows_buf, const int* nvalid, int rows, int C, int grid, int threads) {
    gridDim = {(unsigned)grid, 1, 1};
    for (int b = 0; b < grid; ++b)
        for (int t = 0; t < threads; ++t) {
            blockIdx.x = (unsigned)b; threadIdx = {(unsigned)t, 0, 0}; blockDim = {(unsigned)threads, 1, 1};
            surogate_fork::lmhead::zero_pad_rows_kernel(rows_buf, nvalid, rows, C);
        }
    gridDim = {1, 1, 1};
}
static int overflow_flag = 0;
static void pad(Run& m, int rows) {
    blockIdx.x = 0;
    run_block(64, [&] { surogate_fork::lmhead::pad_compact_indices_kernel(m.idx.data(), &m.nvalid_dev, m.targets.data(), m.cfg.R, rows, &overflow_flag); });
}

static void forward_compact(Run& m, bool training) {
    lh::forget(m.out.data(), nullptr);
    lh::InvTemperatureScope scope(m.inv_member, m.cfg.R, m.cfg.softcap);
    const long BT = m.cfg.R;
    const int V = m.cfg.V, C = m.cfg.C;
    blockIdx.x = 0;
    run_block(32, [&] { compact_valid_indices_kernel(m.targets.data(), m.idx.data(), &m.nvalid_dev, (int)BT); });
    int n_valid = m.nvalid_dev;
    const bool padded = m.cfg.compact == 2;
    if (padded) {
        const long rows = lh::compact_rows_for(m.nvalid_dev, BT, m.cfg.granule, 0);
        pad(m, (int)rows);
        n_valid = (int)rows;
    }
    lh::note_padded(m.idx.data(), padded);
    m.compact_nvalid = n_valid;
    const long max_nano = std::max<long>(1, BT / m.cfg.chunks);
    std::vector<bf16> xc((size_t)n_valid * C);
    std::vector<int> tc(n_valid);
    std::vector<float> lc(n_valid, 0.0f), ic(n_valid);
    gather_rows(m.x.data(), m.idx.data(), xc.data(), n_valid, C);
    if (padded) zero_pad(xc.data(), &m.nvalid_dev, n_valid, C, 3, 4);
    gather_ints(m.targets.data(), m.idx.data(), tc.data(), n_valid);
    const bool has_inv = m.inv_member != nullptr;
    if (has_inv) gather_floats(m.inv_member, m.idx.data(), ic.data(), n_valid);
    lh::Resident res;
    res.shape = {m.out.data(), m.targets.data(), BT, n_valid, max_nano, V, C, m.cfg.softcap, m.inv_member};
    lh::ForwardFacts f;
    f.mode = lh::grad_mode(); f.training_forward = training; f.temperature = has_inv; f.softcap = m.cfg.softcap > 0.0f;
    f.head_trainable = m.cfg.head_trainable;
    Tensor grad = lh::forward_gradient_buffer(f, res, BT, C, m.exec_capture, nullptr);  // sized for every row
    const bool fuse = m.cfg.softcap > 0.0f && !has_inv;
    Tensor W = tview(m.W.data(), ETensorDType::BF16, {V, C}), ws = Tensor::empty(ETensorDType::BYTE, {1});
    for (long start = 0; start < n_valid; start += max_nano) {
        const long nano = std::min<long>(max_nano, n_valid - start);
        gemm_logits(m, m.out.data(), xc.data() + start * C, nano); ++m.k.fwd_logits;
        if (m.cfg.softcap > 0.0f && !fuse) softcap_rows(m, m.out.data(), nano);
        if (has_inv) scale_rows(m, m.out.data(), ic.data() + start, nano);
        ce_forward(m, m.out.data(), lc.data() + start, m.lse.data() + start, m.chunk_lse.data() + start * 8, tc.data() + start, nano, fuse ? m.cfg.softcap : 0.0f);
        if (grad.Data) {
            Tensor logits = tview(m.out.data(), ETensorDType::BF16, {nano, V});
            Tensor lse = tview(m.lse.data() + start, ETensorDType::FP32, {nano});
            Tensor tgt = tview(tc.data() + start, ETensorDType::INT32, {nano});
            lh::forward_grad_chunk(logits, &lse, tgt, nano, V, fuse ? m.cfg.softcap : 0.0f, W, grad, start, C, nullptr, ws, nullptr);
            ++m.k.fwd_dx;
        }
    }
    if (res.held != lh::Held::Nothing) {
        res.last_row0 = ((n_valid - 1) / max_nano) * max_nano; res.last_rows = n_valid - res.last_row0; lh::hold(res);
    }
    blockDim = {1, 1, 1}; threadIdx = {0, 0, 0};
    for (int r = 0; r < n_valid; ++r) { blockIdx.x = (unsigned)r; scatter_loss_add_kernel(lc.data(), m.idx.data(), m.losses.data(), n_valid); }
}

static void scatter(Run& m, const bf16* src, int n_valid) {
    blockDim = {1, 1, 1}; threadIdx = {0, 0, 0};
    for (int r = 0; r < m.cfg.R; ++r) { blockIdx.x = (unsigned)r; scatter_rows_zerofill_kernel<bf16>(src, m.idx.data(), m.dx.data(), m.cfg.R, n_valid, m.cfg.C); }
    for (int r = 0; r < n_valid; ++r) { blockIdx.x = (unsigned)r; scatter_rows_writeback_kernel<bf16>(src, m.idx.data(), m.dx.data(), n_valid, m.cfg.C); }
}

static void backward_compact(Run& m) {
    lh::InvTemperatureScope scope(m.inv_member, m.cfg.R, m.cfg.softcap);
    const long BT = m.cfg.R;
    const int V = m.cfg.V, C = m.cfg.C;
    const int n_valid = m.compact_nvalid;
    const long max_nano = std::max<long>(1, BT / m.cfg.chunks);
    lh::Resident held;
    Tensor dx = tview(m.dx.data(), ETensorDType::BF16, {BT, C});
    const lh::BackwardPlan plan = lh::backward_plan_for({m.out.data(), m.targets.data(), BT, n_valid, max_nano, V, C, m.cfg.softcap, m.inv_member},
                                                        m.cfg.kd, m.cfg.head_trainable, !m.cfg.custom_dloss, &dx, nullptr, &held);
    if (plan.copy_gradient) { scatter(m, (const bf16*)held.gradient, n_valid); ++m.k.copies; m.compact_nvalid = -1; return; }
    std::vector<bf16> xc((size_t)n_valid * C), dxc((size_t)n_valid * C);
    std::vector<int> tc(n_valid);
    std::vector<float> dc(n_valid), ic(n_valid);
    gather_rows(m.x.data(), m.idx.data(), xc.data(), n_valid, C);
    if (lh::padded(m.idx.data())) zero_pad(xc.data(), &m.nvalid_dev, n_valid, C, 2, 3);
    gather_ints(m.targets.data(), m.idx.data(), tc.data(), n_valid);
    gather_floats(m.dloss.data(), m.idx.data(), dc.data(), n_valid);
    const bool has_inv = m.inv_member != nullptr;
    if (has_inv) gather_floats(m.inv_member, m.idx.data(), ic.data(), n_valid);
    const bool fuse = m.cfg.softcap > 0.0f && !has_inv;
    for (long start : lh::chunk_starts(n_valid, max_nano, plan.reuse_last)) {
        const long nano = std::min<long>(max_nano, n_valid - start);
        const bool reused = lh::reused_compact_chunk(plan, start, nano, n_valid);
        if (!reused) { gemm_logits(m, m.out.data(), xc.data() + start * C, nano); ++m.k.bwd_logits; }
        if (m.cfg.softcap > 0.0f && !fuse) softcap_rows(m, m.out.data(), nano);
        std::vector<bf16> capped;
        if (m.cfg.softcap > 0.0f && !fuse) capped.assign(m.out.begin(), m.out.begin() + nano * V);
        if (has_inv && !reused) scale_rows(m, m.out.data(), ic.data() + start, nano);
        ce_backward(m, m.out.data(), m.lse.data() + start, dc.data() + start, tc.data() + start, nano, fuse ? m.cfg.softcap : 0.0f);
        if (has_inv) scale_rows(m, m.out.data(), ic.data() + start, nano);
        if (!capped.empty()) softcap_back(m, m.out.data(), capped.data(), nano);
        gemm_dx(m, dxc.data() + start * C, m.out.data(), nano); ++m.k.bwd_dx;
    }
    scatter(m, dxc.data(), n_valid);
    m.compact_nvalid = -1;
}

// ---------------------------------------------------------------- float64 oracle of d_xF (sum loss, d_loss per row)
static double oracle_error(Run& m) {
    const int R = m.cfg.R, C = m.cfg.C, V = m.cfg.V;
    double worst = 0.0, scale = 1e-30;
    std::vector<double> want((size_t)R * C, 0.0);
    for (int r = 0; r < R; ++r) {
        if (m.targets[r] == -100) continue;
        std::vector<double> z(V), y(V), p(V);
        const double t = m.cfg.temp ? (double)m.inv[r] : 1.0;
        for (int v = 0; v < V; ++v) {
            double a = 0.0;
            for (int c = 0; c < C; ++c) a += (double)float(m.x[(size_t)r * C + c]) * (double)float(m.W[(size_t)v * C + c]);
            z[v] = a;
            y[v] = m.cfg.softcap > 0 ? m.cfg.softcap * std::tanh(a / m.cfg.softcap) : a;
        }
        double mx = -1e300, s = 0.0;
        for (int v = 0; v < V; ++v) mx = std::max(mx, y[v] * t);
        for (int v = 0; v < V; ++v) s += std::exp(y[v] * t - mx);
        for (int v = 0; v < V; ++v) p[v] = std::exp(y[v] * t - mx) / s;
        for (int c = 0; c < C; ++c) {
            double g = 0.0;
            for (int v = 0; v < V; ++v) {
                double d = (p[v] - (v == m.targets[r] ? 1.0 : 0.0)) * (double)m.dloss[r] * t;
                if (m.cfg.softcap > 0) { const double q = std::tanh(z[v] / m.cfg.softcap); d *= 1.0 - q * q; }
                g += d * (double)float(m.W[(size_t)v * C + c]);
            }
            want[(size_t)r * C + c] = g;
            scale = std::max(scale, std::fabs(g));
        }
    }
    for (std::size_t i = 0; i < want.size(); ++i) worst = std::max(worst, std::fabs((double)float(m.dx[i]) - want[i]));
    return worst / scale;
}

// ---------------------------------------------------------------- one configuration over its micro-steps
struct Step { int fwd, bwd; unsigned long long fwd_id, bwd_id; };
// Graphed: train_step_graphed (eager warmup, the full-step capture, its replay); Eager: no graph; ExecBwd: the
// executor captures its backward graph on the first backward and replays it after eager forwards (ZeRO-3 block
// gathers keep its forward graph off); ExecBoth: the executor captures both graphs and replays them.
static std::vector<Step> schedule(const Config& c) {
    switch (c.sched) {
        case Graphed: {
            std::vector<Step> s{{Eager, Eager, 0, 0}, {Outer, Outer, 1, 1}};
            if (!c.compact && !c.intrude) s.push_back({Replay, Replay, 0, 0});
            return s;
        }
        case EagerOnly: return {{Eager, Eager, 0, 0}, {Eager, Eager, 0, 0}};
        case ExecBwd: return {{Eager, Exec, 0, 7}, {Eager, Replay, 0, 0}, {Eager, Replay, 0, 0}};
        default: return {{Exec, Exec, 8, 9}, {Replay, Replay, 0, 0}};
    }
}

static void run_config(const Config& cfg) {
    // every run keeps its buffers, so no two configurations share a logits address (the record's key)
    static std::vector<std::unique_ptr<Run>> keep;
    keep.emplace_back(new Run());
    Run& m = *keep.back();
    g_run = &m;
    init(m, cfg);
    FwdBake fwd_bake;
    BwdBake bwd_bake;
    for (const Step& st : schedule(cfg)) {
        m.k = Counters{};
        std::fill(m.losses.begin(), m.losses.end(), 0.0f);
        enter(m, st.fwd, st.fwd_id);
        if (cfg.compact) forward_compact(m, true);
        else if (st.fwd == Replay) forward_plain(m, true, &fwd_bake);
        else forward_plain(m, true, nullptr, &fwd_bake);
        if (cfg.intrude == 1) {  // an evaluation forward (reduce_loss_on_completion) on other rows overwrites the buffer
            Run e = m;
            std::swap(e.x, m.x);
            for (auto& v : m.x) v = bf16(float(v) * 0.5f);
            if (cfg.compact) forward_compact(m, false); else forward_plain(m, false);
            std::swap(e.x, m.x);
            if (cfg.compact) forward_compact(m, false); else forward_plain(m, false);  // the LSE upstream reads again
        }
        enter(m, st.bwd, st.bwd_id);
        if (cfg.compact) backward_compact(m);
        else if (st.bwd == Replay) backward_plain(m, &bwd_bake);
        else backward_plain(m, nullptr, &bwd_bake);
        if (cfg.intrude == 2) { if (cfg.compact) { m.compact_nvalid = m.nvalid_dev; } if (cfg.compact != 1) { if (cfg.compact) backward_compact(m); else backward_plain(m); } }
        enter(m, Eager, 0);
    }
    std::printf("cfg %s dx=%016llx loss=%016llx lse=%016llx fwd_logits=%d fwd_dx=%d bwd_logits=%d bwd_dx=%d temp=%d copies=%d err=%.3e\n",
                cfg.name.c_str(), (unsigned long long)fnv(m.dx.data(), m.dx.size() * 2),
                (unsigned long long)fnv(m.losses.data(), m.losses.size() * 4),
                (unsigned long long)fnv(m.lse.data(), m.lse.size() * 4), m.k.fwd_logits, m.k.fwd_dx, m.k.bwd_logits,
                m.k.bwd_dx, m.k.temp_passes, m.k.copies, oracle_error(m));
}

static std::vector<Config> configs() {
    std::vector<Config> out;
    auto name = [](int compact, int chunks, float softcap, int temp) {
        return "c" + std::to_string(compact) + "_k" + std::to_string(chunks) + "_s" + std::to_string((int)softcap) +
               "_t" + std::to_string(temp);
    };
    for (int compact = 0; compact < 3; ++compact)
        for (int chunks : {1, 2, 3, 4})
            for (float softcap : {0.0f, 5.0f})
                for (int temp : {0, 1, 2}) {
                    Config c;
                    c.compact = compact; c.chunks = chunks; c.softcap = softcap; c.temp = temp;
                    c.name = name(compact, chunks, softcap, temp);
                    out.push_back(c);
                }
    // the other schedules on a part of the grid (executor graphs only uncompacted: upstream's compaction reads the
    // row count back, which no executor graph replays)
    for (int sched : {EagerOnly, ExecBwd, ExecBoth})
        for (int compact = 0; compact < (sched == EagerOnly ? 3 : 1); ++compact)
            for (int chunks : {1, 4})
                for (float softcap : {0.0f, 5.0f})
                    for (int temp : {0, 1}) {
                        Config c;
                        c.compact = compact; c.chunks = chunks; c.softcap = softcap; c.temp = temp; c.sched = sched;
                        c.name = name(compact, chunks, softcap, temp) + (sched == EagerOnly ? "_eager" : sched == ExecBwd ? "_execbwd" : "_execboth");
                        out.push_back(c);
                    }
    for (int compact = 0; compact < 3; ++compact) {
        Config c; c.compact = compact; c.chunks = 4;
        Config a = c; a.head_trainable = true; a.name = "c" + std::to_string(compact) + "_trainable"; out.push_back(a);
        Config b = c; b.custom_dloss = true; b.name = "c" + std::to_string(compact) + "_custom"; out.push_back(b);
        Config d = c; d.intrude = 1; d.name = "c" + std::to_string(compact) + "_evalbetween"; out.push_back(d);
        if (compact != 1) { Config e = c; e.intrude = 2; e.name = "c" + std::to_string(compact) + "_twice"; out.push_back(e); }
    }
    Config kd; kd.chunks = 4; kd.kd = true; kd.name = "c0_kd"; out.push_back(kd);
    return out;
}
"""

UNITS = r"""
// =============================================================================== decision and plan unit checks
static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

static void unit_checks() {
    // chunk order: every chunk once, the last first when reused
    for (int n = 0; n < 9; ++n)
        for (bool last : {false, true}) {
            auto o = lh::chunk_order(n, last);
            CHECK((int)o.size() == n);
            std::vector<int> seen(n, 0);
            for (int i : o) { CHECK(i >= 0 && i < n); if (i >= 0 && i < n) ++seen[i]; }
            for (int s : seen) CHECK(s == 1);
            if (n > 0) CHECK(o[0] == (last ? n - 1 : 0));
        }
    for (long rows = 0; rows < 40; ++rows)
        for (long cr = 1; cr < 12; ++cr)
            for (bool last : {false, true}) {
                auto st = lh::chunk_starts(rows, cr, last);
                long covered = 0;
                for (long s : st) { CHECK(s % cr == 0 && s < rows); covered += std::min(cr, rows - s); }
                CHECK(covered == rows);
                if (rows > 0 && last) CHECK(st[0] + std::min(cr, rows - st[0]) == rows);
            }
    // the forward rule, against an independent statement of it
    for (int bits = 0; bits < (1 << 9); ++bits)
        for (int mode = 0; mode < 3; ++mode) {
            lh::ForwardFacts f;
            f.mode = (lh::GradMode)mode;
            f.training_forward = bits & 1; f.logprobs = bits & 2; f.distillation = bits & 4; f.temperature = bits & 8;
            f.softcap = bits & 16; f.fp8_head = bits & 32; f.head_trainable = bits & 64; f.dx_dtype_known = bits & 128;
            f.outer_capture = bits & 256;
            const bool any = mode != 0 && f.training_forward && !f.logprobs && !f.distillation && !(f.softcap && f.temperature);
            const bool fg = any && mode == 2 && !f.temperature && !f.fp8_head && !f.head_trainable && f.dx_dtype_known &&
                            f.outer_capture;
            const auto a = lh::forward_action(f);
            CHECK(a == (fg ? lh::ForwardAction::ForwardGrad : any ? lh::ForwardAction::HoldLogits : lh::ForwardAction::Nothing));
        }
    for (int held = 0; held < 3; ++held)
        for (int bits = 0; bits < 128; ++bits) {
            lh::Resident r; r.held = (lh::Held)held; r.gradient_dtype = 3; r.capture_id = (bits & 64) ? 0 : 5;
            lh::BackwardFacts f;
            f.distillation = bits & 1; f.head_gradient = bits & 2; f.dloss_is_one = bits & 4; f.has_dx = bits & 8;
            f.dx_dtype = (bits & 16) ? 3 : 4; f.capture_id = (bits & 32) ? 5 : 6;
            const auto p = lh::backward_plan(f, r);
            const bool ok = held != 0 && !f.distillation && !f.head_gradient;
            const bool same_capture = r.capture_id != 0 && f.capture_id == r.capture_id;
            CHECK(p.reuse_last == (ok && held == 1));
            CHECK(p.copy_gradient == (ok && held == 2 && f.dloss_is_one && same_capture && (!f.has_dx || f.dx_dtype == 3)));
            CHECK(!(p.reuse_last && p.copy_gradient));
            if (!p.reuse_last && !p.copy_gradient) CHECK(p.reason && *p.reason);
        }
    // the backward hooks' per-chunk tests: only the chunk whose logits the buffer holds skips its GEMM
    for (int n = 1; n < 6; ++n)
        for (bool last : {false, true}) {
            lh::BackwardPlan p; p.reuse_last = last;
            int reused = 0;
            for (int i : lh::chunk_order(n, last)) { if (lh::reused_chunk(p, i, n)) { ++reused; CHECK(i == n - 1); } }
            CHECK(reused == (last ? 1 : 0));
            if (last) CHECK(lh::reused_chunk(p, lh::chunk_order(n, true)[0], n));
        }
    for (long rows = 1; rows < 30; ++rows)
        for (long cr = 1; cr < 9; ++cr)
            for (bool last : {false, true}) {
                lh::BackwardPlan p; p.reuse_last = last;
                int reused = 0;
                for (long st : lh::chunk_starts(rows, cr, last)) {
                    const long nano = std::min(cr, rows - st);
                    if (lh::reused_compact_chunk(p, st, nano, rows)) { ++reused; CHECK(st == ((rows - 1) / cr) * cr); }
                }
                CHECK(reused == (last ? 1 : 0));
            }
    // the registry: one entry per buffer, take consumes, shapes must agree, forget clears, the dtype survives both
    int buf_a = 0, buf_b = 0, tg = 0;
    lh::Shape sa{&buf_a, &tg, 24, -1, 12, 100, 16, 0.0f, nullptr}, sb = sa;
    sb.logits = &buf_b;
    lh::Resident ra; ra.shape = sa; ra.held = lh::Held::LastLogits;
    lh::hold(ra);
    lh::Resident rb; rb.shape = sb; rb.held = lh::Held::LastLogits;
    lh::hold(rb);
    lh::Shape other = sa; other.chunk_rows = 8;
    CHECK(lh::take(other).held == lh::Held::Nothing);   // a mismatched backward recomputes ...
    CHECK(lh::take(sa).held == lh::Held::Nothing);      // ... and the entry is gone
    CHECK(lh::take(sb).held == lh::Held::LastLogits);   // the other buffer is untouched
    CHECK(lh::take(sb).held == lh::Held::Nothing);      // a second backward recomputes
    lh::hold(ra); lh::forget(&buf_a, nullptr);
    CHECK(lh::take(sa).held == lh::Held::Nothing);
    lh::learn_dx_dtype(&buf_a, 5); lh::hold(ra); (void)lh::take(sa); lh::forget(&buf_a, nullptr);
    CHECK(lh::learned_dx_dtype(&buf_a) == 5);
    CHECK(lh::learned_dx_dtype(&tg) == -1);
    for (const auto field : {0, 1, 2, 3, 4, 5, 6, 7}) {  // every shape field takes part
        lh::Shape s = sa;
        switch (field) {
            case 0: s.targets = &buf_b; break; case 1: s.rows = 23; break; case 2: s.compact_rows = 3; break;
            case 3: s.vocab = 99; break; case 4: s.hidden = 15; break; case 5: s.softcap = 1.0f; break;
            case 6: s.inv_temperature = (const float*)&tg; break; default: s.chunk_rows = 11; break;
        }
        lh::hold(ra);
        CHECK(lh::take(s).held == lh::Held::Nothing);
    }
    // the gradient buffer grows outside a capture only, and keeps the old one
    void* g1 = lh::gradient_buffer(&buf_a, 64, false);
    CHECK(g1 && lh::gradient_buffer(&buf_a, 32, true) == g1);
    CHECK(lh::gradient_buffer(&buf_a, 128, true) == nullptr);
    CHECK(lh::gradient_buffer(&buf_a, 128, false) != nullptr);

    // T108: the upload record
    std::vector<float> ones(16, 1.0f), mixed(16, 1.0f), dev(32, 0.0f);
    mixed[7] = 0.99999994f;
    lh::note_inv_temperature(dev.data(), 16, ones.data());
    CHECK(lh::unit_inv_temperature(dev.data(), 16));
    CHECK(lh::unit_inv_temperature(dev.data() + 4, 8));       // a window inside the upload
    CHECK(!lh::unit_inv_temperature(dev.data() + 8, 16));     // reaches past it
    CHECK(!lh::unit_inv_temperature(dev.data() + 16, 4));     // outside every upload
    lh::note_inv_temperature(dev.data(), 16, mixed.data());   // a new upload over the same range replaces the old
    CHECK(!lh::unit_inv_temperature(dev.data(), 16));
    lh::note_inv_temperature(dev.data() + 8, 8, ones.data()); // overlaps the mixed one: that record goes
    CHECK(lh::unit_inv_temperature(dev.data() + 8, 8));
    CHECK(!lh::unit_inv_temperature(dev.data(), 4));
    std::vector<float> nan(4, 1.0f); nan[2] = NAN;
    CHECK(!lh::all_unit(nan.data(), 4) && lh::all_unit(ones.data(), 16) && !lh::all_unit(mixed.data(), 16));
    CHECK(lh::drop_temperature(true, true, 0.0f) && !lh::drop_temperature(true, true, 30.0f));
    CHECK(!lh::drop_temperature(false, true, 0.0f) && !lh::drop_temperature(true, false, 0.0f));
    {
        lh::note_inv_temperature(dev.data(), 16, ones.data());
        const float* member = dev.data();
        { lh::InvTemperatureScope s(member, 16, 0.0f); CHECK(member == (lh::skip_noop_passes() ? nullptr : dev.data())); }
        CHECK(member == dev.data());
        { lh::InvTemperatureScope s(member, 16, 30.0f); CHECK(member == dev.data()); }
        const float* none = nullptr;
        { lh::InvTemperatureScope s(none, 16, 0.0f); CHECK(none == nullptr); }
    }
    // accuracy: computed whenever upstream would, except in training forwards (no loss reduction) with the switch on
    for (int b = 0; b < 16; ++b) {
        const bool en = b & 1, attr = b & 2, req = b & 4, red = b & 8;
        CHECK(lh::want_accuracy_for(en, attr, req, red) == (attr && (!en || !req || red)));
    }

    // T109: the row rule
    for (long needed = 0; needed <= 40; ++needed)
        for (long rows : {1L, 7L, 24L, 40L})
            for (long g : {1L, 8L, 16L})
                for (long fixed : {0L, 4L, 30L}) {
                    if (needed > rows) continue;
                    const long r = lh::compact_rows_for(needed, rows, g, fixed);
                    CHECK(r >= needed && r <= rows && r >= 1);
                    if (fixed == 0 && r < rows) CHECK(r % g == 0 && r - needed < g + (needed == 0 ? g : 0));
                    if (fixed >= needed && fixed > 0) CHECK(r == std::min(fixed, rows));
                }
    std::vector<int> t1(24, -100), t2(24, -100);
    for (int i = 0; i < 10; ++i) t1[i] = i;
    for (int i = 0; i < 17; ++i) t2[i] = i;
    CHECK(lh::count_valid(t1.data(), 24) == 10);
}

// lmhead_dispatch.cpp as the hooks call it: the forward takes forward_grad only under the trainer's full-step capture
// and a buffer an eager backward sized, never allocates, and records its capture; the backward copies d_xF's bytes
// only in that same capture.
static void dispatch_checks() {
    const int bf = (int)ETensorDType::BF16;
    const long rows = 8;
    const int C = 4;
    int key = 0, tg = 0, other = 0;
    std::vector<bf16> dxv((size_t)rows * C, bf16(0.0f));
    const lh::Shape shape{&key, &tg, rows, -1, 4, 10, C, 0.0f, nullptr};
    lh::ForwardFacts f; f.mode = lh::GradMode::ForwardGrad; f.training_forward = true;
    auto fwd = [&](const void* logits, bool exec, long r, Tensor* out = nullptr) {
        lh::Resident res; res.shape = shape; res.shape.logits = logits;
        Tensor t = lh::forward_gradient_buffer(f, res, r, C, exec, nullptr);
        if (out) *out = t;
        CHECK((t.Data != nullptr) == (res.held == lh::Held::Gradient));
        CHECK(res.gradient == (void*)t.Data);
        return res;
    };
    auto set_capture = [](unsigned long long id) {
        probe_capture().status = id ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
        probe_capture().id = id;
    };
    set_capture(3);
    CHECK(fwd(&key, false, rows).held == lh::Held::LastLogits);   // no backward yet: the dtype is unknown
    lh::learn_dx_dtype(&key, bf);
    CHECK(fwd(&key, false, rows).held == lh::Held::LastLogits);   // no buffer yet, and the forward does not allocate
    CHECK(lh::gradient_buffer(&key, 1, true) == nullptr);
    void* buf = lh::gradient_buffer(&key, (std::size_t)rows * C * 2, false);  // what an eager backward allocates
    Tensor t;
    lh::Resident r = fwd(&key, false, rows, &t);
    CHECK(r.held == lh::Held::Gradient && r.gradient == buf && r.gradient_dtype == bf && r.capture_id == 3);
    CHECK(t.DType == ETensorDType::BF16 && t.Sizes[0] == rows && t.Sizes[1] == C && t.bytes() == (std::size_t)rows * C * 2);
    CHECK(fwd(&key, true, rows).held == lh::Held::LastLogits);      // an executor graph: reuse only
    r = fwd(&key, false, 2 * rows);                                  // the buffer is too small
    CHECK(r.held == lh::Held::LastLogits && r.gradient == nullptr && r.capture_id == 0);
    set_capture(0);
    CHECK(fwd(&key, false, rows).held == lh::Held::LastLogits);      // eager: reuse only
    lh::learn_dx_dtype(&other, bf);
    f.mode = lh::GradMode::Reuse;
    set_capture(3);
    CHECK(fwd(&key, false, rows).held == lh::Held::LastLogits);      // the mode decides first
    f.mode = lh::GradMode::ForwardGrad;
    // the backward: a copy of d_xF's bytes in the forward's capture only
    Tensor dx = Tensor::empty(ETensorDType::BF16, {rows, (long)C});
    dx.Data = (std::byte*)dxv.data();
    for (int c = 0; c < 4; ++c) {
        set_capture(3);
        lh::hold(fwd(&key, false, rows));
        set_capture(c == 0 ? 3 : c == 1 ? 4 : 0);
        probe_last_copy() = {};
        const lh::BackwardPlan p = lh::backward_plan_for(shape, false, false, c != 3, &dx, nullptr);
        const bool copy = c == 0;
        CHECK(p.copy_gradient == copy && !p.reuse_last);
        CHECK(copy ? (probe_last_copy().dst == (void*)dxv.data() && probe_last_copy().src == buf &&
                      probe_last_copy().bytes == (std::size_t)rows * C * 2)
                   : probe_last_copy().bytes == 0);
    }
    {   // the compacted backward gets the gradient and scatters it itself
        set_capture(3);
        lh::hold(fwd(&key, false, rows));
        lh::Resident held;
        probe_last_copy() = {};
        const lh::BackwardPlan p = lh::backward_plan_for(shape, false, false, true, &dx, nullptr, &held);
        CHECK(p.copy_gradient && held.gradient == buf && probe_last_copy().bytes == 0);
    }
    {   // the forward's gradient is BF16: a d_xF of another dtype is not copied into (the dtype guard), and a backward
        // that writes no d_xF takes the gradient as it is (nothing to guard)
        set_capture(3);
        lh::hold(fwd(&key, false, rows));
        std::vector<float> dx32v((size_t)rows * C, 0.0f);
        Tensor dx32 = Tensor::empty(ETensorDType::FP32, {rows, (long)C});
        dx32.Data = (std::byte*)dx32v.data();
        probe_last_copy() = {};
        lh::BackwardPlan p = lh::backward_plan_for(shape, false, false, true, &dx32, nullptr);
        CHECK(!p.copy_gradient && !p.reuse_last && p.reason && std::string(p.reason).find("dtype") != std::string::npos);
        CHECK(probe_last_copy().bytes == 0);
        lh::learn_dx_dtype(&key, bf);                                // the FP32 backward taught its dtype: undo
        lh::hold(fwd(&key, false, rows));
        probe_last_copy() = {};
        p = lh::backward_plan_for(shape, false, false, true, nullptr, nullptr);
        CHECK(p.copy_gradient && probe_last_copy().bytes == 0);
    }
    set_capture(0);
}

static void prepare_checks() {  // run with SUROGATE_FORK_LMHEAD_GRAD=forward_grad: only an eager backward allocates
    const long rows = 8;
    const int C = 4;
    std::vector<bf16> dxv((size_t)rows * C, bf16(0.0f));
    Tensor dx = Tensor::empty(ETensorDType::BF16, {rows, (long)C});
    dx.Data = (std::byte*)dxv.data();
    static int keys[3];
    const cudaStreamCaptureStatus states[3] = {cudaStreamCaptureStatusActive, cudaStreamCaptureStatusInvalidated,
                                               cudaStreamCaptureStatusNone};
    for (int i = 0; i < 3; ++i) {
        probe_capture().status = states[i];
        probe_capture().id = states[i] == cudaStreamCaptureStatusActive ? 11 : 0;
        int tg = 0;
        (void)lh::backward_plan_for({&keys[i], &tg, rows, -1, 4, 10, C, 0.0f, nullptr}, false, false, true, &dx, nullptr);
        CHECK((lh::gradient_buffer(&keys[i], (std::size_t)rows * C * 2, true) != nullptr) == (i == 2));
        CHECK(lh::learned_dx_dtype(&keys[i]) == (int)ETensorDType::BF16);
    }
    probe_capture() = {};
}

static void release_checks() {  // a destroyed trainer frees its buffers (the probes of T93/T100 come before the run)
    static int key = 0, other = 0;
    void* a = lh::gradient_buffer(&key, 64, false);
    void* b = lh::gradient_buffer(&key, 128, false);           // grows: the first is retired, not freed
    CHECK(a && b && a != b && probe_frees() == 0);
    lh::learn_dx_dtype(&key, (int)ETensorDType::BF16);
    void* c = lh::gradient_buffer(&other, 32, false);
    lh::release(&key);
    CHECK(probe_frees() == 2);                                 // the current buffer and the retired one
    CHECK(lh::learned_dx_dtype(&key) == -1);                   // a later trainer at this address learns afresh
    CHECK(lh::gradient_buffer(&key, 16, true) == nullptr);     // and finds no buffer of the earlier one
    CHECK(lh::gradient_buffer(&other, 32, true) == c);         // other trainers' entries stay
    lh::release(&key);
    lh::release(nullptr);
    CHECK(probe_frees() == 2);
    lh::release(&other);
    CHECK(probe_frees() == 3);
}

static void note_checks() {  // stderr: each kind once, the copy even after a reuse (the warmup step reuses)
    lh::Resident logits; logits.held = lh::Held::LastLogits;
    lh::Resident grad; grad.held = lh::Held::Gradient;
    lh::BackwardPlan reuse; reuse.reuse_last = true;
    lh::BackwardPlan copy; copy.copy_gradient = true;
    lh::BackwardPlan fall; fall.reason = "probe reason";
    for (int i = 0; i < 2; ++i) {
        lh::note_backward(reuse, logits);
        lh::note_backward(copy, grad);
        lh::note_backward(fall, logits);
        lh::note_backward(fall, lh::Resident{});  // nothing held: no note
    }
}

struct Tensorish { void* Data = nullptr; };

static void plan_checks() {  // run with SUROGATE_FORK_LMHEAD_COMPACT=graph_safe, _GRANULE=8
    std::vector<int> few(24, -100), more(24, -100), all(24, 3);
    for (int i = 0; i < 10; ++i) few[i] = 1;
    for (int i = 0; i < 17; ++i) more[i] = 1;
    const int* s1[2] = {few.data(), few.data()};
    const int* s2[2] = {few.data(), more.data()};
    int rs = 0;
    CHECK(!lh::plan_graph_step(&rs, s1, 2, 24, false, true));             // first capture: 16 rows
    auto g = lh::capture_rows(&rs, true, true, 24);
    CHECK(g.rows == 16 && g.overflow_device && g.overflow_host);
    CHECK(lh::capture_rows(&rs, true, false, 24).rows == 24);       // an evaluation capture runs every row
    CHECK(lh::capture_rows(&rs, false, true, 24).rows == 0);        // nothing captures: upstream's read-back
    CHECK(!lh::plan_graph_step(&rs, s1, 2, 24, true, true));              // fits: replay
    CHECK(lh::plan_graph_step(&rs, s2, 2, 24, true, true));               // needs 24 rows: recapture
    CHECK(lh::capture_rows(&rs, true, true, 24).rows == 24);
    CHECK(!lh::plan_graph_step(&rs, s1, 2, 24, true, true));              // monotonic: no recapture back down
    *g.overflow_host = 1;
    bool threw = false;
    try { (void)lh::plan_graph_step(&rs, s1, 2, 24, true, true); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    int other = 0;
    CHECK(lh::capture_rows(&other, true, true, 24).rows == 24);     // a context without a plan: every row
    const int* s3[1] = {all.data()};
    CHECK(!lh::plan_graph_step(&other, s3, 1, 24, false, true));
    CHECK(lh::capture_rows(&other, true, true, 24).rows == 24);
    std::vector<Tensorish> ts(2);                                    // the form py_train.cpp calls
    ts[0].Data = few.data(); ts[1].Data = few.data();
    int third = 0;
    CHECK(!lh::plan_graph_step_tensors(&third, ts, 2, 24, false, true));
    CHECK(lh::capture_rows(&third, true, true, 24).rows == 16);
    // a new trainer at an old run-state address (the recompute: auto probe planned every row there) starts afresh
    int reused_address = 0;
    CHECK(!lh::plan_graph_step(&reused_address, s3, 1, 24, false, true));
    CHECK(lh::capture_rows(&reused_address, true, true, 24).rows == 24);
    auto flag = lh::capture_rows(&reused_address, true, true, 24);
    *flag.overflow_host = 1;
    lh::reset_plan(&reused_address);
    CHECK(lh::capture_rows(&reused_address, true, true, 24).rows == 24);  // no plan: every row
    CHECK(!lh::plan_graph_step(&reused_address, s1, 2, 24, false, true));        // the flag was cleared: no throw
    CHECK(lh::capture_rows(&reused_address, true, true, 24).rows == 16);
    lh::reset_plan(&rs + 1000);                                            // unknown address: nothing to do
    // a capture that never ran the compacted head (its rows were not BF16) runs every row: no step recaptures it
    int full_head = 0;
    CHECK(!lh::plan_graph_step(&full_head, s1, 2, 24, false, true));
    for (int step = 0; step < 3; ++step) CHECK(!lh::plan_graph_step(&full_head, step ? s2 : s1, 2, 24, true, true));
    // the switch without lmhead_drop_ignored_rows plans nothing: every capture runs every row, none is redone
    int no_compaction = 0;
    CHECK(!lh::plan_graph_step(&no_compaction, s1, 2, 24, false, false));
    CHECK(lh::capture_rows(&no_compaction, true, true, 24).rows == 24);
    for (int step = 0; step < 3; ++step) {
        CHECK(!lh::plan_graph_step(&no_compaction, s2, 2, 24, true, false));
        CHECK(!lh::plan_graph_step_tensors(&no_compaction, ts, 2, 24, true, false));
    }
    // the stack the warmup keeps: (rows - the warmup's largest valid count) x (6 C + 16) bytes
    CHECK(lh::stack_margin_for(10, 24, 16) == 14u * (6u * 16u + 16u));
    CHECK(lh::stack_margin_for(24, 24, 16) == 0 && lh::stack_margin_for(3, 24, 0) == 0);
    CHECK(lh::stack_margin_for(22938, 32768, 4096) == 9830ull * (6ull * 4096ull + 16ull));
    CHECK(lh::stack_margin_bytes(s2, 2, 24, 16, true) == 7u * 112u);      // largest valid count 17 of 24
    CHECK(lh::stack_margin_bytes(s2, 2, 24, 16, false) == 0);             // compaction off
    CHECK(lh::stack_margin_bytes_tensors(ts, 2, 24, 16, true) == 14u * 112u);
    // V-sized temporaries of one chunk (softcap copy, FP8 dlogits) count the chunk rows that can still grow
    CHECK(lh::stack_margin_for(10, 24, 16, 300, 8) == 14u * 112u);            // the warmup's chunk was already full
    CHECK(lh::stack_margin_for(2, 24, 16, 300, 8) == 22u * 112u + 6u * 300u);
    CHECK(lh::stack_margin_for(2, 24, 16, 300, 0) == 22u * 112u);
    int logits_key = 0;
    lh::note_row_temporary(&logits_key, lh::RowTemporary::Fp8Dlogits, 50, 20);
    lh::note_row_temporary(&logits_key, lh::RowTemporary::SoftcapLogits, 100, 20);
    lh::note_row_temporary(&logits_key, lh::RowTemporary::Fp8Dlogits, 40, 20);  // the largest of a kind is kept
    CHECK(lh::stack_margin_bytes(s2, 2, 24, 16, true, &logits_key) == 7u * 112u + 3u * 150u);  // 20 - 17 rows
    CHECK(lh::stack_margin_bytes(s2, 2, 24, 16, true, nullptr) == 7u * 112u);
    lh::release(&logits_key);  // a trainer's teardown forgets them
    CHECK(lh::stack_margin_bytes(s2, 2, 24, 16, true, &logits_key) == 7u * 112u);
    // every micro-step's tensor is read, the first one too: 17 valid rows in micro-step 0, 10 in micro-step 1
    std::vector<Tensorish> mf(2);
    mf[0].Data = more.data(); mf[1].Data = few.data();
    CHECK(lh::stack_margin_bytes_tensors(mf, 2, 24, 16, true) == 7u * 112u);
    int fourth = 0;
    CHECK(!lh::plan_graph_step_tensors(&fourth, mf, 2, 24, false, true));
    CHECK(lh::capture_rows(&fourth, true, true, 24).rows == 24);    // 17 rounded up to the granule of 8
}

static void plan_off_checks() {  // run without SUROGATE_FORK_LMHEAD_COMPACT: nothing plans, nothing pads
    std::vector<int> more(24, 1);
    const int* s2[1] = {more.data()};
    int rs = 0;
    CHECK(!lh::plan_graph_step(&rs, s2, 1, 24, false, true));
    CHECK(!lh::plan_graph_step(&rs, s2, 1, 24, true, true));
    std::vector<Tensorish> ts(1);
    ts[0].Data = more.data();
    CHECK(!lh::plan_graph_step_tensors(&rs, ts, 1, 24, true, true));
    for (bool cap : {false, true})
        for (bool train : {false, true}) CHECK(lh::capture_rows(&rs, cap, train, 24).rows == 0);
    CHECK(lh::stack_margin_bytes(s2, 1, 24, 16, true) == 0 && lh::stack_margin_bytes_tensors(ts, 1, 24, 16, true) == 0);
}

static void kernel_checks() {
    // the pad kernel: padded slots point at the first ignored row; overflow is flagged; equal counts change nothing
    for (int threads : {32, 64, 1024})
        for (int nvalid_case = 0; nvalid_case < 5; ++nvalid_case) {
            const int all = 50;
            std::vector<int> tg(all, 1);
            for (int i = 0; i < all; ++i) if (i % 4 == 1 || i > 40) tg[i] = -100;
            std::vector<int> idx(all, -7);
            int n = 0;
            for (int i = 0; i < all; ++i) if (tg[i] != -100) idx[n++] = i;
            const int rows = nvalid_case == 0 ? n : nvalid_case == 1 ? n + 5 : nvalid_case == 2 ? all : nvalid_case == 3 ? n + 1 : n - 1;
            std::vector<int> before = idx;
            int ov = 0;
            blockIdx.x = 0;
            run_block(threads, [&] { surogate_fork::lmhead::pad_compact_indices_kernel(idx.data(), &n, tg.data(), all, rows, &ov); });
            if (rows < n) { CHECK(ov == 1 && idx == before); continue; }
            CHECK(ov == 0);
            for (int i = 0; i < n; ++i) CHECK(idx[i] == before[i]);
            for (int i = n; i < rows; ++i) CHECK(idx[i] == 1);       // the first ignored row
            for (int i = rows; i < all; ++i) CHECK(idx[i] == before[i]);
            for (int i = 0; i < rows; ++i) CHECK(lh::padded_slot(i, n, before.data(), 1) == idx[i]);
        }
    {   // every row valid and more slots than rows cannot happen; the kernel flags it instead of writing
        std::vector<int> tg(8, 2), idx(8, 0);
        int n = 8, ov = 0;
        blockIdx.x = 0;
        run_block(32, [&] { surogate_fork::lmhead::pad_compact_indices_kernel(idx.data(), &n, tg.data(), 8, 8, &ov); });
        CHECK(ov == 0);
    }
    // the zero kernel: rows [n, rows) only, on the 16-byte path (C % 8 == 0) and the scalar path
    for (int C : {16, 24, 13})
        for (int n : {0, 3, 9}) {
            const int rows = 9;
            std::vector<bf16> b((size_t)rows * C + 8, bf16(1.5f));
            int nv = n;
            zero_pad(b.data(), &nv, rows, C, 3, 5);
            for (int i = 0; i < rows * C + 8; ++i) {
                const bool zero = i >= n * C && i < rows * C;
                CHECK(float(b[i]) == (zero ? 0.0f : 1.5f));
            }
        }
}
"""

MAIN = r"""
int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "units";
    try {
        if (what == "units") { unit_checks(); kernel_checks(); dispatch_checks(); }
        else if (what == "notes") note_checks();
        else if (what == "prepare") prepare_checks();
        else if (what == "release") release_checks();
        else if (what == "plan") plan_checks();
        else if (what == "plan_off") plan_off_checks();
        else if (what == "model") { for (const Config& c : configs()) run_config(c); }
        else if (what == "parse") {  // the first read of each switch, under the environment the test sets
            (void)lh::grad_mode(); (void)lh::skip_noop_passes(); (void)lh::graph_safe_compaction();
            (void)lh::compact_granule(); (void)lh::compact_fixed_rows();
            std::printf("parsed\n");
        }
    } catch (const std::invalid_argument& e) {
        std::printf("invalid_argument: %s\n", e.what());
        return 3;
    }
    if (failures) { std::printf("%d failures\n", failures); return 1; }
    std::printf("ok\n");
    return 0;
}
"""


def probe_source() -> str:
    parts = [
        PRELUDE,
        "#include <optional>",
        '#include "kernels/kernels.h"',
        '#include "runtime/executor/graph_executor_utils.h"',
        '#include "surogate_fork/lmhead_dispatch.h"',
        '#include "surogate_fork/lmhead_passes.h"',
        "// ---- kernels.h ----",
        line_matching(KERNELS_H, r"^constexpr int CROSS_ENTROPY_BACKWARD_CHUNK_SIZE = \d+;$"),
        "// ---- fused_classifier.cu ----",
        line_matching(CLASSIFIER, r"^using reduction_func_t = float \(\*\)\(float\);$"),
        "template <reduction_func_t> static inline float blockReduce(float value, bool = false, float = 0.0f) "
        "{ return value; }",
        definition(CLASSIFIER, r"__device__ __forceinline__ float maybe_softcap_value\("),
        definition(CLASSIFIER, r"template <class floatX>\s*__global__ void chunked_cross_entropy_forward_kernel\("),
        definition(CLASSIFIER, r"__global__ void logsumexp_reduce_kernel\("),
        definition(CLASSIFIER, r"__global__ void finalize_loss_kernel\("),
        definition(CLASSIFIER, r"template <class floatX>\s*__global__ void chunked_cross_entropy_backward_kernel\("),
        definition(CLASSIFIER, r"template <class floatX>\s*__global__ void scale_logits_rows_kernel\("),
        definition(CLASSIFIER, r"template <typename T>\s*__global__ void softcap_logits_kernel\("),
        definition(
            CLASSIFIER, r"template <typename TDLogits, typename TCap>\s*__global__ void softcap_logits_backward_kernel\("
        ),
        "// ---- lmhead_compact.cu ----",
        definition(COMPACT, r"__global__ void compact_valid_indices_kernel\("),
        definition(COMPACT, r"template <class T>\s*__global__ void gather_rows_kernel\("),
        definition(COMPACT, r"__global__ void\s*gather_int_kernel\("),
        definition(COMPACT, r"__global__ void gather_float_kernel\("),
        definition(COMPACT, r"template <class T>\s*__global__ void scatter_rows_zerofill_kernel\("),
        definition(COMPACT, r"template <class T>\s*__global__ void scatter_rows_writeback_kernel\("),
        definition(COMPACT, r"__global__ void scatter_loss_add_kernel\("),
        "// ---- fork/native/src/lmhead_passes.cu ----",
        "namespace surogate_fork::lmhead {",
        line_matching(FORK_CU, r"^constexpr int kPadThreads = \d+;$"),
        definition(FORK_CU, r"__global__ void __launch_bounds__\(kPadThreads\) pad_compact_indices_kernel\("),
        definition(FORK_CU, r"__global__ void zero_pad_rows_kernel\("),
        "}  // namespace surogate_fork::lmhead",
        MODEL,
        UNITS,
        MAIN,
    ]
    return "\n\n".join(parts)


@pytest.fixture(scope="module")
def probe(tmp_path_factory) -> Path:
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("no C++ compiler (g++, c++ or clang++) to build the LM-head probe")
    work = tmp_path_factory.mktemp("lmhead_passes")
    for name, text in STUBS.items():
        (work / "stub" / name).parent.mkdir(parents=True, exist_ok=True)
        (work / "stub" / name).write_text(text, encoding="utf-8")
    source = work / "lmhead_probe.cpp"
    source.write_text(probe_source(), encoding="utf-8")
    binary = work / "lmhead_probe"
    built = subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-O1",
            "-pthread",
            "-Wall",
            "-Wno-unused-function",
            "-Wno-unused-variable",
            "-I",
            str(work / "stub"),
            "-I",
            str(REPO / "fork/native/include"),
            str(source),
            str(FORK_CPP),
            str(FORK_DISPATCH),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr[-6000:]
    return binary


CLEAN_ENV = {
    k: v
    for k, v in os.environ.items()
    if not k.startswith(("SUROGATE_FORK_LMHEAD_GRAD", "SUROGATE_FORK_LMHEAD_SKIP_NOOP", "SUROGATE_FORK_LMHEAD_COMPACT"))
}


def run(probe: Path, what: str, **env) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(probe), what], capture_output=True, text=True, env={**CLEAN_ENV, **env}, timeout=600, check=False
    )


def test_units_and_kernels(probe):
    for skip in ("1", "0"):
        out = run(probe, "units", SUROGATE_FORK_LMHEAD_SKIP_NOOP=skip)
        assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stdout[-4000:] + out.stderr[-2000:]


def test_graph_row_plan(probe):
    out = run(probe, "plan", SUROGATE_FORK_LMHEAD_COMPACT="graph_safe", SUROGATE_FORK_LMHEAD_COMPACT_GRANULE="8")
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stdout[-4000:]


def test_plan_is_inert_when_off(probe):
    for env in ({}, {"SUROGATE_FORK_LMHEAD_COMPACT": "off"}):
        out = run(probe, "plan_off", **env)
        assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stdout[-4000:]


@pytest.mark.parametrize(
    "var,value",
    [
        ("SUROGATE_FORK_LMHEAD_GRAD", "reuse_last"),
        ("SUROGATE_FORK_LMHEAD_GRAD", "1"),
        ("SUROGATE_FORK_LMHEAD_SKIP_NOOP", "yes"),
        ("SUROGATE_FORK_LMHEAD_COMPACT", "on"),
        ("SUROGATE_FORK_LMHEAD_COMPACT_GRANULE", "0"),
        ("SUROGATE_FORK_LMHEAD_COMPACT_ROWS", "-4"),
        ("SUROGATE_FORK_LMHEAD_COMPACT_ROWS", "12x"),
    ],
)
def test_invalid_switch_values_throw(probe, var, value):
    out = run(probe, "parse", **{var: value})
    assert out.returncode == 3 and var in out.stdout, out.stdout


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"SUROGATE_FORK_LMHEAD_GRAD": "recompute", "SUROGATE_FORK_LMHEAD_SKIP_NOOP": "0"},
        {"SUROGATE_FORK_LMHEAD_GRAD": "forward_grad", "SUROGATE_FORK_LMHEAD_COMPACT": "graph_safe",
         "SUROGATE_FORK_LMHEAD_COMPACT_GRANULE": "16", "SUROGATE_FORK_LMHEAD_COMPACT_ROWS": "64"},
    ],
)
def test_valid_switch_values_parse(probe, env):
    out = run(probe, "parse", **env)
    assert out.returncode == 0 and "parsed" in out.stdout, out.stdout


def model_rows(probe: Path, **env) -> dict[str, dict]:
    out = run(probe, "model", **env)
    assert out.returncode == 0, out.stdout[-4000:] + out.stderr[-2000:]
    rows = {"stderr": out.stderr}
    for line in out.stdout.splitlines():
        if not line.startswith("cfg "):
            continue
        name, *fields = line.split()[1:]
        rows[name] = dict(f.split("=") for f in fields)
    assert len(rows) > 1
    return rows


def configs(rows: dict) -> dict:
    return {k: v for k, v in rows.items() if k != "stderr"}


@pytest.fixture(scope="module")
def models(probe):
    return {
        mode: {skip: model_rows(probe, SUROGATE_FORK_LMHEAD_GRAD=mode, SUROGATE_FORK_LMHEAD_SKIP_NOOP=skip) for skip in ("0", "1")}
        for mode in ("recompute", "reuse", "forward_grad")
    }


def test_every_mode_gives_the_same_bits(models):
    base = configs(models["recompute"]["0"])
    for mode, by_skip in models.items():
        for skip, rows in by_skip.items():
            rows = configs(rows)
            assert rows.keys() == base.keys()
            for name, r in rows.items():
                for key in ("dx", "loss", "lse"):
                    assert r[key] == base[name][key], f"{mode} skip={skip} {name}: {key} differs from upstream"


def test_padded_compaction_matches_the_eager_compaction_in_the_model(models):
    rows = configs(models["recompute"]["0"])
    for name, r in rows.items():
        if name.startswith("c2_"):
            twin = "c1_" + name[3:]
            if twin in rows:
                assert r["dx"] == rows[twin]["dx"] and r["loss"] == rows[twin]["loss"], name


SCHEDULES = ("eager", "execbwd", "execboth")


def schedule_of(name: str) -> tuple[str, str]:
    for sched in SCHEDULES:
        if name.endswith("_" + sched):
            return sched, name[: -len(sched) - 1]
    return "graphed", name


def test_gemm_counts_follow_the_rule(models):
    """Per micro-step (the last of each schedule): the backward's logits GEMMs are chunks (recompute), chunks - 1 (reuse)
    or 0 (forward_grad, whose input-gradient GEMMs move to the forward and whose backward is one copy), unless the rule
    says the backward must recompute. forward_grad only under the trainer's full-step capture (the graphed schedule:
    eager warmup, capture, replay); eagerly and in the executor's own graphs it is reuse."""
    for mode in ("recompute", "reuse", "forward_grad"):
        for skip in ("0", "1"):
            for name, r in configs(models[mode][skip]).items():
                sched, base = schedule_of(name)
                compact = int(name[1])
                plain = re.match(r"c\d_k(\d)_s(\d+)_t(\d)$", base)
                k, softcap, temp = (int(plain[1]), plain[2] != "0", int(plain[3])) if plain else (4, False, 0)
                fwd, fwd_dx, bwd, bwd_dx, copies = (
                    int(r[f]) for f in ("fwd_logits", "fwd_dx", "bwd_logits", "bwd_dx", "copies")
                )
                if compact == 0:
                    assert fwd == (3 * k if "evalbetween" in name else k), name
                # the temperature the dispatch sees: T108 drops all-ones values when there is no softcap
                temperature = temp == 2 or (temp == 1 and (softcap or skip == "0"))
                refuse = (softcap and temperature) or any(s in name for s in ("trainable", "kd", "evalbetween"))
                fg = mode == "forward_grad" and sched == "graphed"
                if mode == "recompute" or refuse:
                    # the forward computed no gradient, except forward_grad before an evaluation forward forgot it
                    assert fwd_dx == 0 or (fg and "evalbetween" in name), name
                    assert bwd == bwd_dx > 0 and copies == 0, name
                    continue
                if "twice" in name:  # the second backward finds nothing held and recomputes everything
                    continue
                if fg and not temperature and "custom" not in name:
                    assert bwd == 0 and bwd_dx == 0 and fwd_dx == fwd and copies == 1, name
                elif fg and "custom" in name:
                    assert fwd_dx > 0 and bwd == bwd_dx and copies == 0, name  # the forward work is wasted
                else:
                    assert fwd_dx == 0 and bwd == bwd_dx - 1 and copies == 0, name


def test_replayed_backward_graphs_keep_the_bits(models):
    """V2-F2: GraphExecutor captures its backward graph on the first backward and replays it without host code, while
    the forward runs eagerly (its forward graph is off under ZeRO-3 block gathers). The replay repeats the plan it was
    captured with, so the forward must leave what that plan reads: under forward_grad the eager forward leaves the
    logits (reuse) instead of overwriting them with their gradient."""
    base = configs(models["recompute"]["0"])
    seen = 0
    for name, r in configs(models["forward_grad"]["1"]).items():
        if schedule_of(name)[0] in ("execbwd", "execboth"):
            seen += 1
            assert r["dx"] == base[name]["dx"] and r["loss"] == base[name]["loss"], name
            assert int(r["fwd_dx"]) == 0 and int(r["copies"]) == 0, name
    assert seen >= 16


def test_only_an_eager_backward_allocates_the_forward_grad_buffer(probe):
    out = run(probe, "prepare", SUROGATE_FORK_LMHEAD_GRAD="forward_grad")
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stdout[-3000:]


def test_a_destroyed_trainer_frees_its_forward_grad_buffers(probe):
    out = run(probe, "release", SUROGATE_FORK_LMHEAD_GRAD="forward_grad")
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stdout[-3000:]


def test_backward_notes_name_each_kind_once(probe, models):
    """V2-F1: the card rows of forward_grad look for the copy line; the eager warmup step's reuse comes first."""
    for mode in ("forward_grad", "reuse"):
        out = run(probe, "notes", SUROGATE_FORK_LMHEAD_GRAD=mode)
        assert out.returncode == 0, out.stdout + out.stderr
        prefix = f"[fork lmhead] SUROGATE_FORK_LMHEAD_GRAD={mode}: the backward "
        for line in ("reuses the logits of the last forward chunk", "copies the input gradient the forward computed",
                     "recomputes (probe reason)"):
            assert out.stderr.count(prefix + line) == 1, (line, out.stderr)
    out = run(probe, "notes", SUROGATE_FORK_LMHEAD_GRAD="recompute")
    assert "[fork lmhead]" not in out.stderr
    log = models["forward_grad"]["1"]["stderr"]  # the model's runs: warmup reuse, then the captured copy
    first_reuse = log.index("forward_grad: the backward reuses the logits of the last forward chunk")
    assert log.index("forward_grad: the backward copies the input gradient the forward computed") > first_reuse
    assert "the backward copies" not in models["reuse"]["1"]["stderr"]


def test_unit_temperature_passes_are_skipped(models):
    on, off = configs(models["recompute"]["1"]), configs(models["recompute"]["0"])
    for name in on:
        if name.endswith("_t1") and "_s0_" in name:
            assert int(on[name]["temp"]) == 0 and int(off[name]["temp"]) > 0, name
            assert on[name]["dx"] == off[name]["dx"], name
        if name.endswith("_t2") or (name.endswith("_t1") and "_s0_" not in name):
            assert on[name]["temp"] == off[name]["temp"], name


def test_float64_oracle(models):
    for name, r in configs(models["reuse"]["1"]).items():
        if "kd" in name:
            continue
        assert float(r["err"]) < 2.5e-2, f"{name}: d_xF error {r['err']} relative to its largest entry"


# ---------------------------------------------------------------------------------------------------------- pins
def flat(text: str) -> str:
    """Whitespace collapsed, and no space after an opening or before a closing bracket (clang-format's wrapping)."""
    return re.sub(r"\s*([()\[\]{}])\s*", r"\1", re.sub(r"\s+", " ", text))


# The fork calls in fused_lm_head_loss.cpp as the model above makes them: the same arguments, so the model's bits
# stand for the hook's. Each call is pinned whole (a changed argument fails here), with how often it occurs.
HOOK_CALLS = [
    ("surogate_fork::lmhead::forget(mRunState.non_block_activations().output.Data, mRunState.MainStream);", 1),
    ("surogate_fork::lmhead::InvTemperatureScope fork_unit_temperature(mInvTemperatureGpu, BT, op.attrs.softcap);", 1),
    ("surogate_fork::lmhead::InvTemperatureScope fork_unit_temperature(mInvTemperatureGpu, xF_flat.Sizes[0], "
     "op.attrs.softcap);", 1),
    # the forward's record: the same shape the backward builds below
    ("fork_res.shape = {mRunState.non_block_activations().output.Data, targets.Data, BT, -1, nano_batch_size, V, C, "
     "op.attrs.softcap, mInvTemperatureGpu};", 1),
    ("fork_res.shape = {mRunState.non_block_activations().output.Data, targets.Data, BT, n_valid, max_nano, V, C, "
     "op.attrs.softcap, mInvTemperatureGpu};", 1),
    ("fork_grad = surogate_fork::lmhead::forward_gradient_buffer(f, fork_res, BT, C, mCapturing, "
     "mRunState.MainStream);", 1),
    # T134 (uncompacted only): the head's gradient, the store and the micro-step for the head's dW in the forward
    ("fork_grad = surogate_fork::lmhead::forward_gradient_buffer(f, fork_res, BT, C, mCapturing, "
     "mRunState.MainStream, fork_head_grad, &mGrads, mExecutionRequest ? mExecutionRequest->micro_step : -1);", 1),
    # forward_grad: the chunk's backward with the softcap the chunk's cross-entropy forward was given
    ("surogate_fork::lmhead::forward_grad_chunk(logits, logsumexp, tgt_slice, nano_batch_size, V, "
     "fuse_softcap_forward ? op.attrs.softcap : 0.0f, weight, fork_grad, token_offset, C, mRunState.CublasLtHandle, "
     "mRunState.CuBlasWorkspace, mRunState.MainStream);", 1),
    ("surogate_fork::lmhead::forward_grad_chunk(logits, &logsumexp_view, tgt_slice, nano, V, "
     "fuse_softcap_forward ? op.attrs.softcap : 0.0f, weight, fork_grad, start, C, mRunState.CublasLtHandle, "
     "mRunState.CuBlasWorkspace, mRunState.MainStream);", 1),
    ("fork_res.last_row0 = static_cast<long>(lmhead_chunks - 1) * nano_batch_size;", 1),
    ("surogate_fork::lmhead::backward_plan_for({mRunState.non_block_activations().output.Data, targets.Data, BT, -1, "
     "BT / static_cast<long>(std::max(1, mOptions.LMHeadChunks)), V, C, op.attrs.softcap, mInvTemperatureGpu}, "
     "kd_active() || mKdCandidateOnly, d_weight_ptr != nullptr, d_loss_seeded && !mCustomDLossGpu, d_xF_ptr, "
     "mRunState.MainStream, nullptr, d_weight_ptr ? d_weight_ptr->Data : nullptr, d_weight_accumulate);", 1),
    ("if (fork_plan.copy_gradient) return;", 1),
    ("surogate_fork::lmhead::backward_plan_for({mRunState.non_block_activations().output.Data, targets.Data, BT, "
     "n_valid, fork_max_nano, V, C, op.attrs.softcap, mInvTemperatureGpu}, kd_active(), d_weight_ptr != nullptr, "
     "d_loss_seeded && !mCustomDLossGpu, d_xF_ptr, mRunState.MainStream, &fork_held);", 1),
    ("scatter_rows_zerofill_bf16(grad.get<nv_bfloat16>(), mLmheadCompactValidIdx, d_xF_ptr->get<nv_bfloat16>(), "
     "static_cast<int>(BT), n_valid, C, mRunState.MainStream);", 1),
    ("for (int nano_step : surogate_fork::lmhead::chunk_order(lmhead_chunks, fork_plan.reuse_last)) {", 1),
    ("const bool fork_reused = surogate_fork::lmhead::reused_chunk(fork_plan, nano_step, lmhead_chunks);", 1),
    ("for (long start : surogate_fork::lmhead::chunk_starts(n_valid, max_nano, fork_plan.reuse_last)) {", 1),
    ("const bool fork_reused = surogate_fork::lmhead::reused_compact_chunk(fork_plan, start, nano, n_valid);", 1),
    ("if (!fork_reused) { lm_head_logits_matmul(logits, weight, xF_slice, weight_name, V, C, "
     "static_cast<int>(nano_batch_size)); }", 1),
    ("if (!fork_reused) { lm_head_logits_matmul(logits, weight, xF_slice, weight_name, V, C, static_cast<int>(nano)); }", 1),
    ("if (mInvTemperatureGpu && !fork_reused) { const float* inv_t = mInvTemperatureGpu + token_offset;", 1),
    ("if (has_inv_t_compact && !fork_reused) { const float* inv_t = inv_t_compact.get<float>() + start;", 1),
    ("surogate_fork::lmhead::pad_compact_indices(mLmheadCompactValidIdx, mLmheadCompactNValidDev, targets.get<int>(), "
     "static_cast<int>(BT), static_cast<int>(fork_rows.rows), fork_rows.overflow_device, mRunState.MainStream);", 1),
    ("surogate_fork::lmhead::zero_pad_rows_bf16(xF_compact.Data, mLmheadCompactNValidDev, n_valid, C, "
     "mRunState.MainStream);", 2),
    # T109's stack margin: the compacted backward's V-sized chunk temporaries, as it takes them
    ("surogate_fork::lmhead::note_row_temporary( mRunState.non_block_activations().output.Data, "
     "surogate_fork::lmhead::RowTemporary::SoftcapLogits, static_cast<std::size_t>(V) * get_dtype_size(logits.DType), "
     "max_nano);", 1),
    ("} else { // fork ledger T109: the FP8 head's E5M2 dlogits {nano, V}; the stack margin counts it "
     "surogate_fork::lmhead::note_row_temporary(mRunState.non_block_activations().output.Data, "
     "surogate_fork::lmhead::RowTemporary::Fp8Dlogits, static_cast<std::size_t>(V), max_nano); }", 1),
]


def test_hooks_in_the_upstream_files():
    lm = LM_HEAD.read_text(encoding="utf-8")
    assert "#include \"surogate_fork/lmhead_dispatch.h\"" in lm
    flat_lm = flat(lm)
    for call, count in HOOK_CALLS:
        assert flat_lm.count(flat(call)) == count, f"fused_lm_head_loss.cpp: {call!r} not {count} time(s)"
    assert lm.count("surogate_fork::lmhead::forward_grad_chunk(") == 2
    assert lm.count("surogate_fork::lmhead::backward_plan_for(") == 2
    assert lm.count("surogate_fork::lmhead::forward_gradient_buffer(") == 2
    assert lm.count("fork_reused =") == 2
    # the cross-entropy forward calls forward_grad follows: the same softcap expression
    assert flat_lm.count(flat("fuse_softcap_forward ? op.attrs.softcap : 0.0f,")) >= 6
    assert lm.count("fork_accuracy ? ") == 5 and "op.attrs.compute_accuracy ?" not in lm
    disp = flat(FORK_DISPATCH.read_text(encoding="utf-8"))
    # forward_grad_chunk runs the backward's two calls with the same arguments (d_loss null reads 1.0f); the probe
    # compiles this file, these pins only keep the comparison with the backward's own calls visible
    assert flat("chunked_cross_entropy_backward(logits, logits, logsumexp, unit_dloss, targets") in disp
    assert flat("fused_cross_entropy_backward(logits, logits, logsumexp, unit_dloss, targets") in disp
    assert flat("dsl::swap_transpose(EMMTranspose::NN), false, stream") in disp
    back = flat(definition(LM_HEAD, r"void CompiledExecutor::dispatch_fused_lm_head_loss_backward\("))
    assert flat("static_cast<int>(C), static_cast<int>(nano_batch_size), static_cast<int>(V), "
                "swap_transpose(EMMTranspose::NN), false, mRunState.MainStream);") in back
    ex = MODEL_EXEC.read_text(encoding="utf-8")
    assert ex.count("surogate_fork::lmhead::note_inv_temperature(") == 2
    assert ex.count("inv_temperature.Data,") == 2  # the two uploads, each followed by its record
    pt = flat(PY_TRAIN.read_text(encoding="utf-8"))
    assert pt.count(flat("surogate_fork::lmhead::plan_graph_step_tensors(&rs, gs.targets, micro_steps, B * T_step, "
                         "gs.captured, mOptions.SkipIgnoredLMHeadRows)")) == 1
    assert pt.count(flat("ctx.FullStepGraph = std::make_unique<sFullStepGraphState>(); "
                         "surogate_fork::lmhead::reset_plan(&rs);")) == 1
    assert pt.count(flat("surogate_fork::lmhead::stack_margin_bytes_tensors(gs.targets, micro_steps, B * T_step, "
                         "mConfig->HiddenSize, mOptions.SkipIgnoredLMHeadRows, "
                         "dsl_rs->non_block_activations().output.Data)")) == 1
    assert pt.count(flat("shrink_stack_to_high_water_mark(safety_mb * 1024 * 1024 + fork_margin,")) == 1
    # the worker thread that owns ctx.Model frees the forward_grad buffers on every exit of main_loop, right before
    # the model (and with it the run state and the logits) goes: the normal exit (after the device sync and the
    # full-step graph), a peer's crash, and its own work item's exception before the rethrow (an OOM'd probe trainer
    # of T93/T100); the destructor must not read ctx.Model, which that thread resets concurrently
    dtor = flat(definition(PY_TRAIN, r"MultiGPUPyTrainer::~MultiGPUPyTrainer\(\)"))
    helper = flat(definition(PY_TRAIN, r"static void fork_release_lmhead_buffers\(Ctx& ctx\) noexcept"))
    assert flat("surogate_fork::lmhead::release(rs->non_block_activations().output.Data);") in helper
    assert "catch(...){}" in helper
    rel = "fork_release_lmhead_buffers(ctx);"
    assert rel not in dtor and "ctx.Model" not in dtor
    loop = flat(definition(PY_TRAIN, r"void MultiGPUPyTrainer::main_loop\(NCCLCommunicator& comm\)"))
    assert loop.count(rel) == 3
    tail = loop[loop.index("comm.barrier();"):]
    assert tail.index("ctx.FullStepGraph.reset();") < tail.index(rel) < tail.index("ctx.Model.reset();")
    head = loop[:loop.index("comm.barrier();")]
    crashed = head[head.rindex(flat("if (mHasCrashed.load()) {")):]
    assert crashed.index("ctx.FullStepGraph.reset();") < crashed.index(rel) < crashed.index("ctx.Model.reset();")
    work = loop[loop.index(flat("work(ctx); } catch (const std::exception& e) {")):]
    assert work.index(rel) < work.index("throw;")
    sc = SFT_CONFIG.read_text(encoding="utf-8")
    assert "and not graphs_stay_on(logger):" in sc
    cm = CMAKE.read_text(encoding="utf-8")
    assert all(f"src/{f}" in cm for f in ("lmhead_passes.cpp", "lmhead_dispatch.cpp", "lmhead_passes.cu"))
    assert "tests/test-fork-lmhead-passes.cu" in cm


def test_the_python_switch_matches_the_native_one(monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("lmhead_compact", PY_MODULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class Log:
        lines: list[str] = []

        def info(self, s):
            self.lines.append(s)

    for value, want in (("", "off"), ("off", "off"), ("graph_safe", "graph_safe")):
        monkeypatch.setenv(mod.ENV, value)
        assert mod.mode() == want
        assert mod.graphs_stay_on(Log()) == (want == "graph_safe")
    monkeypatch.setenv(mod.ENV, "on")
    with pytest.raises(ValueError, match=mod.ENV):
        mod.mode()
    assert re.search(r'"off"\) == 0\) return false;\s*if \(std::strcmp\(value, "graph_safe"\)', FORK_CPP.read_text())


def test_grpo_and_dpo_say_the_switch_is_inert(monkeypatch):
    """SFTConfig logs that graphs stay on under graph_safe; GRPO and DPO turn graphs off right after, and say so."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("lmhead_compact", PY_MODULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class Log:
        def __init__(self):
            self.lines = []

        def info(self, s):
            self.lines.append(s)

    for value, said in (("", False), ("off", False), ("graph_safe", True)):
        monkeypatch.setenv(mod.ENV, value)
        log = Log()
        assert mod.note_graphs_off(log, "GRPO") is said and len(log.lines) == int(said)
    assert "GRPO turns CUDA graphs off" in log.lines[0] and "has no effect" in log.lines[0]
    for path, who in (("surogate/grpo/config.py", "GRPO"), ("surogate/dpo/config.py", "DPO")):
        body = flat((REPO / path).read_text(encoding="utf-8"))
        block = flat("if self.use_cuda_graphs: self.use_cuda_graphs = False self.runtime_config.use_cuda_graphs = False "
                     "from surogate._fork.lmhead_compact import note_graphs_off # fork ledger T109 "
                     f'note_graphs_off(logger, "{who}")')
        assert body.count(block) == 1, path
        assert body.index("self.__post_init__()") < body.index(block)
