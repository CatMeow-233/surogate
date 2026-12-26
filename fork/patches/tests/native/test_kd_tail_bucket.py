"""Ledger topic T71 (tail-bucket KL for offline top-K distillation), runnable without a GPU.

Upstream's distillation loss renormalizes the teacher's K stored logprobs over the K entries ("zero" missing-mass
policy). With SUROGATE_FORK_KD_TAIL_BUCKET=1 the KD term is the exact KL of the teacher and the student coarsened
to K + 1 outcomes (the K kept ids and one bucket holding the rest of the mass), a LOWER BOUND of the
full-vocabulary KL; the math is in fork/native/include/surogate_fork/kd_tail_bucket.h.

The probe compiles, as host C++ with one thread per block (the row pass also as a 256-thread block of OS threads with
a real barrier and warp shuffles), the kernels as they stand in the sources:
maybe_softcap_value, kd_normalize_teacher_topk_kernel, kd_cross_entropy_backward_kernel and
kd_chunked_cross_entropy_backward_kernel from csrc/src/kernels/fused_classifier.cu (both instantiations), the
KdBackwardArgs struct from kernels.h, and the fork's prepare_rows_kernel (fork/native/src/kd_tail_bucket.cu) with
the header. It then checks:

- the tail-bucket gradient and the reported KD loss against a float64 autograd oracle (torch), BF16 and FP32
  logits, with and without softcap, fused and chunked kernels;
- the gradient's KD part sums to zero over the vocabulary in tail rows;
- rows whose teacher tail vanishes, rows where K covers the vocabulary and masked rows are bit-identical to the
  zero policy (upstream's arithmetic), so is the whole batch when every row is such a row;
- the zero-policy instantiation (kTail = false) matches the oracle of the renormalized loss;
- a vanishing student tail (P_T < min_mass) follows the tangent of the tail term at min_mass: the same oracle, a
  gradient that still sums to zero, stays bounded and raises the tail, and no jump at min_mass;
- teacher ids outside the student vocabulary count as tail mass, and capture's placeholders for them (id 0 with
  logprob -inf, also next to a real kept id 0) are neither kept nor student mass;
- the row pass as launched (256 threads: strided loop, warp shuffles, cross-warp sum) equals the one-thread run;
- numerically, the bucket KL never exceeds the full-vocabulary KL (data-processing inequality) and equals it when the
  student's tail is proportional to the teacher's.

GPU behaviour is unverified here; fork/docs/performance.md gives the RTX 5090 runs.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[4]
KERNEL = REPO / "csrc/src/kernels/fused_classifier.cu"
KERNELS_H = REPO / "csrc/src/kernels/kernels.h"
OBJECTIVE_H = REPO / "csrc/src/kernels/candidate_objective.h"
FORK_SRC = REPO / "fork/native/src/kd_tail_bucket.cu"
FORK_H = REPO / "fork/native/include/surogate_fork/kd_tail_bucket.h"
LM_HEAD = REPO / "csrc/src/runtime/ops/fused_lm_head_loss.cpp"
CMAKE = REPO / "fork/native/cmake/fork_native.cmake"

MIN_MASS = 1e-3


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


PRELUDE = r"""
#include <math.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <barrier>
#include <memory>
#include <thread>
#include <type_traits>

// ---- CUDA host stubs ----------------------------------------------------------------------------------------------
// By default one thread per block: block reductions are the identity, the other lanes of a shuffle hold zero.
// run_block(threads, f) runs f as a block of `threads` (a multiple of 32) OS threads instead, with a real
// __syncthreads barrier and real warp shuffles; __shared__ statics are then shared by the block, as on the device.
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
struct probe_dim3 { unsigned int x, y, z; };
static probe_dim3 blockIdx{0, 0, 0};
static thread_local probe_dim3 threadIdx{0, 0, 0}, blockDim{1, 1, 1};
struct ProbeWarp {
    std::unique_ptr<std::barrier<>> sync;
    std::uint64_t slot[32];
};
static std::unique_ptr<std::barrier<>> probe_block_sync;
static std::vector<ProbeWarp> probe_warps;
// The probe runs backward with one thread. Only prepare_rows uses multiple threads.
static inline int __syncthreads_or(int predicate) { return predicate; }
static inline void __syncthreads() {
    if (probe_block_sync) probe_block_sync->arrive_and_wait();
}
template <class T> static inline T __shfl_down_sync(unsigned, T value, int offset) {
    static_assert(sizeof(T) <= sizeof(std::uint64_t));
    if (probe_warps.empty()) return T(0);
    ProbeWarp& warp = probe_warps[threadIdx.x / 32];
    const unsigned lane = threadIdx.x % 32;
    std::memcpy(&warp.slot[lane], &value, sizeof(T));
    warp.sync->arrive_and_wait();
    T result = value;  // a source lane past the warp returns the caller's own value, as on the device
    if (lane + offset < 32) std::memcpy(&result, &warp.slot[lane + offset], sizeof(T));
    warp.sync->arrive_and_wait();
    return result;
}
template <class F> static void run_block(int threads, F&& body) {
    if (threads == 1) {
        threadIdx = {0, 0, 0};
        blockDim = {1, 1, 1};
        body();
        return;
    }
    if (threads % 32 != 0) std::exit(6);
    probe_block_sync = std::make_unique<std::barrier<>>(threads);
    probe_warps = std::vector<ProbeWarp>(threads / 32);
    for (ProbeWarp& w : probe_warps) w.sync = std::make_unique<std::barrier<>>(32);
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&body, t, threads] {
            threadIdx = {static_cast<unsigned>(t), 0, 0};
            blockDim = {static_cast<unsigned>(threads), 1, 1};
            body();
        });
    }
    for (std::thread& t : pool) t.join();
    probe_warps.clear();
    probe_block_sync.reset();
}
static inline float atomicAdd(float* address, float value) { float old = *address; *address += value; return old; }
static inline float warpReduceMax(float value) { return value; }
static inline float warpReduceSum(float value) { return value; }

struct nv_bfloat16 {  // round to nearest even, as __float2bfloat16 (the probe has no NaN)
    std::uint16_t bits;
    unsigned stores = 0;
    nv_bfloat16() = default;
    nv_bfloat16(const nv_bfloat16&) = default;
    nv_bfloat16& operator=(const nv_bfloat16& value) {
        bits = value.bits;
        ++stores;
        return *this;
    }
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

template <class T, std::size_t N> struct GenericVector {  // vec.cuh: element access, size, load
    T values[N];
    static constexpr const std::size_t size = N;
    T& operator[](int index) { return values[index]; }
    const T& operator[](int index) const { return values[index]; }
    static GenericVector load(const T* address) {
        GenericVector result;
        for (std::size_t k = 0; k < N; ++k) result.values[k] = address[k];
        return result;
    }
};
"""

PROBE_MAIN = r"""
// ---- probe: one batch from a file, results to a file ------------------------------------------------------------
template <class T> static std::vector<T> take(FILE* f, size_t n) {
    std::vector<T> v(n);
    if (std::fread(v.data(), sizeof(T), n, f) != n) std::exit(5);
    return v;
}

template <class floatX>
static int run(int rows, int V, int K, bool tail, bool chunked, int prep_threads, float softcap, float ce_w, float kd_w,
               float min_mass, FILE* in, FILE* out) {
    const int P = V;
    const auto logits_in = take<float>(in, static_cast<size_t>(rows) * V);
    const auto ids = take<int>(in, static_cast<size_t>(rows) * K);
    const auto lp = take<float>(in, static_cast<size_t>(rows) * K);
    const auto targets = take<int>(in, rows);
    const auto dloss = take<float>(in, rows);
    std::vector<floatX> logits(logits_in.begin(), logits_in.end());
    // the forward's FP32 logsumexp of the (softcapped) logits, here in double rounded once
    std::vector<float> lse(rows);
    for (int r = 0; r < rows; ++r) {
        double m = -INFINITY, s = 0;
        for (int i = 0; i < V; ++i) m = fmax(m, (double)maybe_softcap_value((float)logits[(size_t)r * P + i], softcap));
        for (int i = 0; i < V; ++i) s += exp((double)maybe_softcap_value((float)logits[(size_t)r * P + i], softcap) - m);
        lse[r] = (float)(m + log(s));
    }
    std::vector<float> q((size_t)rows * K), ratio((size_t)rows * 2, 0.0f);  // r, then c
    float accum = 0.0f;
    for (int r = 0; r < rows; ++r) {
        blockIdx.x = r;
        kd_normalize_teacher_topk_kernel(q.data(), lp.data(), ids.data(), targets.data(), rows, K, V, 1.0f);
    }
    if (tail) {
        for (int r = 0; r < rows; ++r) {
            blockIdx.x = r;
            run_block(prep_threads, [&] {
                surogate_fork::kd_tail::prepare_rows_kernel<floatX>(ratio.data(), q.data(), logits.data(), lse.data(),
                    ids.data(), lp.data(), targets.data(), rows, K, V, P, 1.0f, softcap, min_mass, &accum, 1.0f);
            });
        }
    }
    KdBackwardArgs kd;
    kd.ids = ids.data();
    kd.q = q.data();
    kd.lse_tau = lse.data();
    kd.inv_tau = 1.0f;
    kd.ce_w = ce_w;
    kd.kd_scale = kd_w;
    kd.tau_sq = 1.0f;
    kd.kd_loss_accum = &accum;
    kd.K = K;
    kd.tail_ratio = tail ? ratio.data() : nullptr;
    for (int r = 0; r < rows; ++r) {
        blockIdx.x = r;
        if (chunked) {
            const int chunks = (V + CROSS_ENTROPY_BACKWARD_CHUNK_SIZE - 1) / CROSS_ENTROPY_BACKWARD_CHUNK_SIZE;
            for (int c = 0; c < chunks; ++c) {
                blockIdx.y = c;
                if (tail)
                    kd_chunked_cross_entropy_backward_kernel<floatX, true>(logits.data(), logits.data(), lse.data(), dloss.data(),
                        targets.data(), rows, V, P, CROSS_ENTROPY_BACKWARD_CHUNK_SIZE, softcap, kd);
                else
                    kd_chunked_cross_entropy_backward_kernel<floatX>(logits.data(), logits.data(), lse.data(), dloss.data(),
                        targets.data(), rows, V, P, CROSS_ENTROPY_BACKWARD_CHUNK_SIZE, softcap, kd);
            }
            blockIdx.y = 0;
        } else if (tail) {
            kd_cross_entropy_backward_kernel<floatX, true>(logits.data(), logits.data(), lse.data(), dloss.data(),
                targets.data(), rows, V, P, softcap, kd);
        } else {
            kd_cross_entropy_backward_kernel<floatX>(logits.data(), logits.data(), lse.data(), dloss.data(),
                targets.data(), rows, V, P, softcap, kd);
        }
    }
    // Serial execution hides the race: subtracting zero gives the right number but issues a competing store.
    if constexpr (std::is_same_v<floatX, nv_bfloat16>) {
        std::vector<unsigned> expected(logits.size(), 1);  // dense pass, including masked rows
        for (size_t k = 0; k < q.size(); ++k)
            if (q[k] > 0) ++expected[(k / K) * P + ids[k]];
        for (size_t i = 0; i < logits.size(); ++i) {
            if (logits[i].stores != expected[i]) {
                std::fprintf(stderr, "row %zu id %zu: %u stores, expected %u\n", i / P, i % P,
                             logits[i].stores, expected[i]);
                return 7;
            }
        }
    }
    std::vector<float> d(logits.begin(), logits.end());
    std::fwrite(d.data(), 4, d.size(), out);
    std::fwrite(ratio.data(), 4, rows, out);
    std::fwrite(q.data(), 4, q.size(), out);
    std::fwrite(&accum, 4, 1, out);
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    FILE* in = std::fopen(argv[1], "rb");
    FILE* out = std::fopen(argv[2], "wb");
    if (!in || !out) return 5;
    const auto header = take<int>(in, 7);   // rows V K tail chunked bf16 prep_threads
    const auto params = take<float>(in, 4); // softcap ce_w kd_w min_mass
    const int rc = header[5] ? run<nv_bfloat16>(header[0], header[1], header[2], header[3], header[4], header[6],
                                                params[0], params[1], params[2], params[3], in, out)
                             : run<float>(header[0], header[1], header[2], header[3], header[4], header[6], params[0],
                                          params[1], params[2], params[3], in, out);
    std::fclose(out);
    std::printf("OK\n");
    return rc;
}
"""


def probe_source() -> str:
    fork_src = FORK_SRC.read_text(encoding="utf-8")
    parts = [
        PRELUDE,
        "// ---- candidate_objective.h / kernels.h ----",
        line_matching(OBJECTIVE_H, r"^enum class CandidateObjective : int \{[^}]*\};$"),
        line_matching(KERNELS_H, r"^constexpr int CROSS_ENTROPY_BACKWARD_CHUNK_SIZE = \d+;$"),
        definition(KERNELS_H, r"struct KdBackwardArgs", ";"),
        "// ---- fork header ----",
        '#include "surogate_fork/kd_tail_bucket.h"',
        "// ---- fused_classifier.cu ----",
        line_matching(KERNEL, r"^using reduction_func_t = float \(\*\)\(float\);$"),
        "template <reduction_func_t> static inline float blockReduce(float value, bool = false, float = 0.0f) "
        "{ return value; }",
        line_matching(KERNEL, r"^constexpr int KD_MAX_TOPK_SMEM = \d+;$"),
        definition(KERNEL, r"struct SoftmaxParams", ";"),
        definition(KERNEL, r"__device__ __forceinline__ float maybe_softcap_value\("),
        definition(KERNEL, r"template <class floatX>\s*__device__ SoftmaxParams\s*prepare_softmax_blockwide3\("),
        definition(KERNEL, r"__global__ void kd_normalize_teacher_topk_kernel\("),
        definition(
            KERNEL, r"template <class floatX, bool kTail = false>\s*__global__ void kd_cross_entropy_backward_kernel\("
        ),
        definition(
            KERNEL,
            r"template <class floatX, bool kTail = false>\s*__global__ void kd_chunked_cross_entropy_backward_kernel\(",
        ),
        "// ---- fork/native/src/kd_tail_bucket.cu ----",
        "namespace surogate_fork::kd_tail {",
        line_matching(FORK_SRC, r"^constexpr int kThreads = \d+;$"),
        definition(FORK_SRC, r"__device__ __forceinline__ float softcap_value\("),
        definition(FORK_SRC, r"template <typename T>\s*__device__ __forceinline__ T warp_sum\("),
        definition(
            FORK_SRC, r"template <class floatX>\s*__global__ void __launch_bounds__\(kThreads\) prepare_rows_kernel\("
        ),
        "}  // namespace surogate_fork::kd_tail",
        PROBE_MAIN,
    ]
    assert "prepare_rows_kernel" in fork_src
    return "\n\n".join(parts)


@pytest.fixture(scope="module")
def probe(tmp_path_factory) -> Path:
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("no C++ compiler (g++, c++ or clang++) to build the tail-bucket probe")
    work = tmp_path_factory.mktemp("kd_tail_bucket")
    source = work / "kd_tail_probe.cpp"
    source.write_text(probe_source(), encoding="utf-8")
    binary = work / "kd_tail_probe"
    built = subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-Wall",
            "-Wno-unused-function",
            "-Wno-unknown-pragmas",
            "-I",
            str(REPO / "fork/native/include"),
            str(source),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert built.returncode == 0, built.stderr[-4000:]
    return binary


def run_probe(
    probe,
    tmp_path,
    logits,
    ids,
    lp,
    targets,
    dloss,
    *,
    tail,
    chunked=False,
    bf16=False,
    softcap=0.0,
    ce_w=0.5,
    kd_w=0.5,
    min_mass=MIN_MASS,
    prep_threads=1,
):
    rows, V = logits.shape
    K = ids.shape[1]
    inp = tmp_path / "in.bin"
    out = tmp_path / "out.bin"
    with open(inp, "wb") as f:
        f.write(np.array([rows, V, K, int(tail), int(chunked), int(bf16), prep_threads], np.int32).tobytes())
        f.write(np.array([softcap, ce_w, kd_w, min_mass], np.float32).tobytes())
        f.write(logits.astype(np.float32).tobytes())
        f.write(ids.astype(np.int32).tobytes())
        f.write(lp.astype(np.float32).tobytes())
        f.write(targets.astype(np.int32).tobytes())
        f.write(dloss.astype(np.float32).tobytes())
    r = subprocess.run([str(probe), str(inp), str(out)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "OK", r.stdout + r.stderr
    raw = np.fromfile(out, dtype=np.float32)
    d = raw[: rows * V].reshape(rows, V)
    ratio = raw[rows * V : rows * V + rows]
    q = raw[rows * V + rows : rows * V + rows + rows * K].reshape(rows, K)
    return d, ratio, q, float(raw[-1])


def bf16_round(x):
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16 << 16
    return u.astype(np.uint32).view(np.float32)


def make_batch(rng, rows, V, K, *, teacher_temp=1.0, student_scale=2.0, bf16=False):
    """Random student logits and a full-vocabulary teacher; the sidecar keeps its top-K fp16 logprobs."""
    logits = (rng.normal(0, student_scale, (rows, V))).astype(np.float32)
    if bf16:
        logits = bf16_round(logits)
    t = rng.normal(0, 2.0, (rows, V)) / teacher_temp
    teacher_lp = t - np.log(np.exp(t - t.max(1, keepdims=True)).sum(1, keepdims=True)) - t.max(1, keepdims=True)
    ids = np.argsort(-teacher_lp, axis=1)[:, :K].astype(np.int32)
    lp = np.take_along_axis(teacher_lp, ids, 1).astype(np.float16).astype(np.float32)
    targets = rng.integers(0, V, rows).astype(np.int32)
    dloss = np.full(rows, 1.0 / rows, np.float32)
    return logits, ids, lp, targets, dloss, teacher_lp


torch = pytest.importorskip("torch")


def oracle(logits, ids, lp, targets, dloss, *, tail, softcap=0.0, ce_w=0.5, kd_w=0.5, min_mass=MIN_MASS):
    """float64 autograd: per row ce_w CE + kd_w KL (bucket or renormalized), times dloss; tau = 1."""
    z = torch.tensor(logits.astype(np.float64), requires_grad=True)
    zc = softcap * torch.tanh(z / softcap) if softcap > 0 else z
    logp = torch.log_softmax(zc, dim=1)
    total, kl_sum = 0.0, 0.0
    for r in range(z.shape[0]):
        if targets[r] == -100:
            continue
        keep = [(k, int(i)) for k, i in enumerate(ids[r]) if 0 <= i < z.shape[1] and kept_mass(lp[r, k]) > 0]
        kk = torch.tensor([i for _, i in keep])
        lpk = torch.tensor([float(lp[r, k]) for k, _ in keep], dtype=torch.float64)
        Q = torch.exp(lpk)
        qt = 1.0 - float(Q.sum())
        lpp = logp[r, kk]
        use_tail = tail and len(keep) < z.shape[1] and qt >= min_mass
        if use_tail:
            pt = 1.0 - torch.exp(lpp).sum()
            # below min_mass, -log P_T continues along its tangent
            neg_log_pt = -torch.log(pt) if float(pt.detach()) >= min_mass else -np.log(min_mass) + 1.0 - pt / min_mass
            kl = (Q * (lpk - lpp)).sum() + qt * (np.log(qt) + neg_log_pt)
        else:
            qn = Q / Q.sum()
            kl = (qn * (torch.log(qn) - lpp)).sum()
        ce = -logp[r, int(targets[r])]
        total = total + float(dloss[r]) * (ce_w * ce + kd_w * kl)
        kl_sum += float(kl.detach())
    total.backward()
    return z.grad.numpy(), kl_sum


def kept_mass(lp):
    """expf of a stored logprob, as the kernels compute it; 0 for capture's -inf placeholders (and fp32 underflow)."""
    with np.errstate(under="ignore"):
        return float(np.exp(np.float32(lp)))


def assert_close(got, want, rtol):
    scale = np.abs(want).max()
    err = np.abs(got - want).max()
    assert err <= rtol * scale, f"max abs error {err:.3g} vs scale {scale:.3g}"


# ================================================================================================= tests
@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("softcap", [0.0, 30.0])
def test_tail_gradient_and_loss_match_the_fp64_oracle(probe, tmp_path, bf16, chunked, softcap):
    rng = np.random.default_rng(71 + 2 * bf16 + chunked)
    V = 9000 if chunked else 700  # chunked: three chunks of CROSS_ENTROPY_BACKWARD_CHUNK_SIZE
    logits, ids, lp, targets, dloss, _ = make_batch(rng, 6, V, 32, teacher_temp=1.5, bf16=bf16)
    d, ratio, q, kl = run_probe(
        probe, tmp_path, logits, ids, lp, targets, dloss, tail=True, chunked=chunked, bf16=bf16, softcap=softcap
    )
    assert np.all(ratio > 0), ratio  # every row has a real tail here
    want, kl_want = oracle(logits, ids, lp, targets, dloss, tail=True, softcap=softcap)
    # BF16 dlogits are rounded once at the store (2^-9 relative); FP32 carries expf/lse rounding
    assert_close(d, want, 4e-3 if bf16 else 2e-5)
    assert abs(kl - kl_want) <= 1e-4 * max(1.0, abs(kl_want)), (kl, kl_want)
    # tail rows hold the unnormalized teacher probabilities exp(lp) (expf: within an ulp of numpy's exp)
    assert np.allclose(q, np.where((ids >= 0) & (ids < V), np.exp(lp.astype(np.float64)), 0), rtol=3e-7, atol=0)


def test_zero_policy_instantiation_matches_the_renormalized_oracle(probe, tmp_path):
    rng = np.random.default_rng(7)
    logits, ids, lp, targets, dloss, _ = make_batch(rng, 5, 600, 16, teacher_temp=1.5)
    d, ratio, _, kl = run_probe(probe, tmp_path, logits, ids, lp, targets, dloss, tail=False)
    want, kl_want = oracle(logits, ids, lp, targets, dloss, tail=False)
    assert_close(d, want, 2e-5)
    assert abs(kl - kl_want) <= 1e-4 * max(1.0, abs(kl_want))
    assert np.all(ratio == 0)


def test_kd_part_of_a_tail_row_sums_to_zero(probe, tmp_path):
    rng = np.random.default_rng(9)
    logits, ids, lp, targets, dloss, _ = make_batch(rng, 4, 800, 24, teacher_temp=2.0)
    d, ratio, _, _ = run_probe(probe, tmp_path, logits, ids, lp, targets, dloss, tail=True, ce_w=0.0, kd_w=1.0)
    assert np.all(ratio > 0)
    sums = d.astype(np.float64).sum(1) / dloss
    assert np.abs(sums).max() < 1e-5, sums


def test_rows_without_a_resolvable_tail_are_bit_identical_to_the_zero_policy(probe, tmp_path):
    """Vanishing teacher tail (Q_T < min_mass, also fp16-negative), K covering the vocabulary, masked rows."""
    rng = np.random.default_rng(11)
    V, K = 64, 64
    logits, ids, lp, targets, dloss, teacher_lp = make_batch(rng, 6, V, K)  # K == V: no tail in any row
    for bf16 in (False, True):
        for chunked in (False, True):
            a = run_probe(probe, tmp_path, logits, ids, lp, targets, dloss, tail=False, bf16=bf16, chunked=chunked)
            b = run_probe(probe, tmp_path, logits, ids, lp, targets, dloss, tail=True, bf16=bf16, chunked=chunked)
            assert np.array_equal(a[0].view(np.uint32), b[0].view(np.uint32))
            assert a[3] == b[3] and np.all(b[1] == 0)
    # a confident teacher: almost all mass in the top 8 (Q_T < 1e-3), one masked row
    V, K = 500, 8
    logits, ids, lp, targets, dloss, teacher_lp = make_batch(rng, 5, V, K, teacher_temp=0.05)
    qt = 1.0 - np.exp(lp.astype(np.float64)).sum(1)
    assert np.all(qt < MIN_MASS), qt
    targets[2] = -100
    a = run_probe(probe, tmp_path, logits, ids, lp, targets, dloss, tail=False)
    b = run_probe(probe, tmp_path, logits, ids, lp, targets, dloss, tail=True)
    assert np.array_equal(a[0].view(np.uint32), b[0].view(np.uint32)) and a[3] == b[3]
    assert np.all(b[1] == 0)
    assert np.all(a[0][2] == 0)


def test_mixed_batch_changes_only_the_tail_rows(probe, tmp_path):
    rng = np.random.default_rng(13)
    logits, ids, lp, targets, dloss, _ = make_batch(rng, 4, 400, 8, teacher_temp=1.0)
    conf = make_batch(rng, 4, 400, 8, teacher_temp=0.05)
    for r in (1, 3):  # confident rows: no tail
        ids[r], lp[r] = conf[1][r], conf[2][r]
    a = run_probe(probe, tmp_path, logits, ids, lp, targets, dloss, tail=False)
    b = run_probe(probe, tmp_path, logits, ids, lp, targets, dloss, tail=True)
    assert np.all(b[1][[1, 3]] == 0) and np.all(b[1][[0, 2]] > 0)
    for r in (1, 3):
        assert np.array_equal(a[0][r].view(np.uint32), b[0][r].view(np.uint32))
    for r in (0, 2):
        assert not np.array_equal(a[0][r], b[0][r])


def confident_student(logits, ids, tail_mass):
    """Shift each row's kept logits so that the student's mass outside them is tail_mass[row]."""
    z = logits.astype(np.float64)
    for r, mass in enumerate(tail_mass):
        kept = np.zeros(z.shape[1], bool)
        kept[ids[r]] = True
        a, b = np.log(np.exp(z[r, kept]).sum()), np.log(np.exp(z[r, ~kept]).sum())
        z[r, kept] += b - a + np.log1p(-mass) - np.log(mass)
    return z.astype(np.float32)


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("ce_w, kd_w", [(0.0, 1.0), (0.5, 0.5)])
def test_vanishing_student_tail_follows_the_tangent(probe, tmp_path, chunked, ce_w, kd_w):
    """P_T from just above min_mass to far below it: gradient and loss of the tangent-continued bucket KL."""
    rng = np.random.default_rng(17)
    V, K = 9000 if chunked else 300, 8
    masses = [2e-3, 1.01e-3, 9.9e-4, 5e-4, 1e-4, 1e-12]
    logits, ids, lp, targets, dloss, _ = make_batch(rng, len(masses), V, K, teacher_temp=1.0)
    logits = confident_student(logits, ids, masses)
    d, ratio, _, kl = run_probe(
        probe, tmp_path, logits, ids, lp, targets, dloss, tail=True, chunked=chunked, ce_w=ce_w, kd_w=kd_w
    )
    qt = 1.0 - np.exp(lp.astype(np.float64)).sum(1)
    assert np.all(qt > 0.1)
    assert np.allclose(ratio, qt / np.maximum(masses, MIN_MASS), rtol=2e-3), (ratio, qt)
    want, kl_want = oracle(logits, ids, lp, targets, dloss, tail=True, ce_w=ce_w, kd_w=kd_w)
    # P_T = 1 - sum p_k carries the FP32 logsumexp's error (about 1e-6 here), 1e-3 of min_mass
    assert_close(d, want, 2e-3)
    assert abs(kl - kl_want) <= 2e-3 * max(1.0, abs(kl_want)), (kl, kl_want)
    g = d.astype(np.float64) / dloss[:, None]
    assert np.abs(g).max() <= 1.0 + 1e-6
    assert np.abs(g.sum(1)).max() < 3e-3, g.sum(1)
    if ce_w == 0.0:
        tail = np.ones_like(g, bool)
        np.put_along_axis(tail, ids, False, 1)
        pull = np.where(tail, g, 0.0).sum(1)
        assert np.all(pull[:-1] < 0), pull  # descent raises the tail (nothing is left to raise at 1e-12)


def test_decide_is_continuous_at_min_mass_and_stays_below_the_bucket_kl():
    """The arithmetic of decide() for P_T < min_mass, restated: value, r and c meet the plain branch at min_mass."""
    header = FORK_H.read_text(encoding="utf-8")
    for line in (
        "d.r = static_cast<float>(qt / m);",
        "d.c = static_cast<float>(1.0 - qt * (1.0 - pt / m));",
        "d.kl_tail = qt * (log(qt / m) + 1.0 - pt / m);",
    ):
        assert header.count(line) == 1, line
    m = MIN_MASS
    for qt in (1e-3, 0.1, 0.9):
        for pt in (0.0, 1e-9, 1e-4, 9.999e-4, m):
            c = 1.0 - qt * (1.0 - pt / m)
            kl = qt * (np.log(qt / m) + 1.0 - pt / m)
            if pt > 0:
                assert kl <= qt * np.log(qt / pt) + 1e-15
            r = qt / m
            assert abs(c * (1 - pt) - (1 - qt) + (c - r) * pt) < 1e-12  # the gradient sums to zero
        assert c == 1.0 and abs(kl - qt * np.log(qt / m)) < 1e-15


def test_ids_outside_the_student_vocabulary_are_tail_mass(probe, tmp_path):
    rng = np.random.default_rng(19)
    V, K = 400, 16
    logits, ids, lp, targets, dloss, _ = make_batch(rng, 3, V, K, teacher_temp=1.5)
    ids[:, 0] = V + 5  # a teacher-only token, its mass must land in the bucket
    d, ratio, q, kl = run_probe(probe, tmp_path, logits, ids, lp, targets, dloss, tail=True)
    assert np.all(q[:, 0] == 0) and np.all(ratio > 0)
    want, kl_want = oracle(logits, ids, lp, targets, dloss, tail=True)
    assert_close(d, want, 2e-5)
    assert abs(kl - kl_want) <= 1e-4 * max(1.0, abs(kl_want))


def add_capture_placeholders(ids, lp, rows_with_real_id0, count=2):
    """What surogate/distill/capture.py writes for teacher-only tokens (ids >= the student vocabulary): id 0 with
    logprob -inf, in the last `count` entries of every row. In `rows_with_real_id0` token 0 is also a real kept id
    (the teacher's top entry relabelled to 0), so the placeholders collide with it."""
    for r in range(ids.shape[0]):
        if r in rows_with_real_id0 and 0 not in ids[r, :-count]:
            ids[r, 0] = 0
        ids[r, -count:] = 0
        lp[r, -count:] = -np.inf


@pytest.mark.parametrize("chunked", [False, True])
def test_capture_placeholders_are_neither_kept_nor_student_mass(probe, tmp_path, chunked):
    rng = np.random.default_rng(29)
    V, K = 9000 if chunked else 400, 16
    logits, ids, lp, targets, dloss, _ = make_batch(rng, 4, V, K, teacher_temp=1.5)
    add_capture_placeholders(ids, lp, rows_with_real_id0=(1, 3))
    logits[:, 0] += 6.0  # the student puts real mass on token 0, so counting it per placeholder would show
    d, ratio, q, kl = run_probe(probe, tmp_path, logits, ids, lp, targets, dloss, tail=True, chunked=chunked)
    assert np.all(ratio > 0) and np.all(q[:, -2:] == 0)
    want, kl_want = oracle(logits, ids, lp, targets, dloss, tail=True)
    # r of every row from the distinct kept ids, in float64
    z = logits.astype(np.float64)
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    for r in range(4):
        kept = ids[r, :-2]
        qt = 1.0 - np.exp(lp[r, :-2].astype(np.float64)).sum()
        pt = max(1.0 - p[r, kept].sum(), MIN_MASS)
        assert abs(ratio[r] - qt / pt) <= 1e-5 * qt / pt, (r, ratio[r], qt / pt)
    assert_close(d, want, 2e-5)
    assert abs(kl - kl_want) <= 1e-4 * max(1.0, abs(kl_want)), (kl, kl_want)


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("tail", [False, True])
@pytest.mark.parametrize("bf16", [False, True])
def test_zero_policy_placeholder_does_not_write_id_zero(probe, tmp_path, chunked, tail, bf16):
    V, K = (151936 if chunked else 32000), 64
    logits = np.zeros((2, V), np.float32)
    logits[:, 0] = 9  # visible background gradient when id 0 occurs only as padding
    ids = np.tile(np.arange(K, dtype=np.int32), (2, 1))
    ids[1, 0] = 63
    ids[:, -1] = 0
    lp = np.full((2, K), -12, np.float16)
    lp[:, 0], lp[:, -1] = -0.0005, -np.inf  # residual mass < 1e-3, even after fp16 rounding
    args = logits, ids, lp, np.full(2, K, np.int32), np.ones(2, np.float32)
    d, ratio, q, kl = run_probe(probe, tmp_path, *args, tail=tail, chunked=chunked, bf16=bf16)
    assert np.all(ratio == 0) and np.all(q[:, -1] == 0) and np.all(q[:, 0] > 0.99)
    want, kl_want = oracle(*args, tail=tail)
    assert d[0, 0] < 0 < d[1, 0]
    assert_close(d, want, 4e-3 if bf16 else 2e-5)
    assert abs(kl - kl_want) <= 1e-4 * max(1.0, abs(kl_want))


@pytest.mark.parametrize("K", [96, 300])
def test_row_pass_with_a_full_block_equals_one_thread(probe, tmp_path, K):
    """prepare_rows_kernel as launched (256 threads: strided loop, warp shuffles, the cross-warp sum) against the
    one-thread probe and the float64 oracle. K = 96 spans three warps, K = 300 makes threads stride past 256."""
    rng = np.random.default_rng(31 + K)
    logits, ids, lp, targets, dloss, _ = make_batch(rng, 3, 1200, K, teacher_temp=3.0)
    add_capture_placeholders(ids, lp, rows_with_real_id0=(), count=1)
    one = run_probe(probe, tmp_path, logits, ids, lp, targets, dloss, tail=True, prep_threads=1)
    block = run_probe(probe, tmp_path, logits, ids, lp, targets, dloss, tail=True, prep_threads=256)
    assert np.all(block[1] > 0)
    assert np.allclose(block[1], one[1], rtol=1e-6, atol=0), (block[1], one[1])
    assert np.array_equal(block[2].view(np.uint32), one[2].view(np.uint32))  # q rewrite: per entry, no reduction
    want, kl_want = oracle(logits, ids, lp, targets, dloss, tail=True)
    assert_close(block[0], want, 2e-5)
    assert abs(block[3] - kl_want) <= 1e-4 * max(1.0, abs(kl_want))


def test_bucket_kl_is_a_lower_bound_of_the_full_kl():
    """Data-processing inequality, numerically: coarsening to K+1 outcomes never increases the KL; equality when the
    student's tail is the teacher's tail up to scale."""
    rng = np.random.default_rng(23)
    for _ in range(200):
        V, K = int(rng.integers(20, 400)), int(rng.integers(1, 19))
        t = rng.normal(0, rng.uniform(0.2, 3), V)
        s = rng.normal(0, rng.uniform(0.2, 3), V)
        pt = np.exp(t - t.max())
        pt /= pt.sum()
        ps = np.exp(s - s.max())
        ps /= ps.sum()
        keep = np.argsort(-pt)[:K]
        tail = np.setdiff1d(np.arange(V), keep)
        full = float(np.sum(pt * (np.log(pt) - np.log(ps))))
        qt, st = pt[tail].sum(), ps[tail].sum()
        bucket = float(np.sum(pt[keep] * (np.log(pt[keep]) - np.log(ps[keep]))) + qt * np.log(qt / st))
        assert bucket <= full + 1e-12
        # proportional tails: equality
        ps2 = ps.copy()
        ps2[tail] = pt[tail] / qt * st
        full2 = float(np.sum(pt * (np.log(pt) - np.log(ps2))))
        bucket2 = float(np.sum(pt[keep] * (np.log(pt[keep]) - np.log(ps2[keep]))) + qt * np.log(qt / st))
        assert abs(full2 - bucket2) <= 1e-9 * max(1.0, abs(full2))


# ======================================================================================== source pins
def test_the_softcap_copy_matches_upstream():
    up = definition(KERNEL, r"__device__ __forceinline__ float maybe_softcap_value\(")
    fork = definition(FORK_SRC, r"__device__ __forceinline__ float softcap_value\(")

    def body(text):
        return re.sub(r"\s+", " ", text[text.index("{") :])

    assert body(up) == body(fork)


def test_the_default_instantiations_keep_upstreams_arithmetic():
    src = KERNEL.read_text()
    assert src.count("template <class floatX, bool kTail = false>") == 2
    assert src.count("if constexpr (kTail)") == 4  # two dense scalings, two kept-id rewrites
    # upstream's kept-id correction is still the path of kTail = false and of zero-policy rows
    assert src.count("        float sub = kd.kd_scale * qk * dloss_val;\n") == 2
    # only a non-null tail_ratio launches the tail instantiation
    assert src.count("} else if (kd && kd->ids && kd->tail_ratio) {  // fork ledger T71") == 2
    assert src.count("<Type, true><<<") == 2
    kh = KERNELS_H.read_text()
    assert "    const float* tail_ratio = nullptr;\n};" in kh


def test_the_lm_head_loss_runs_the_row_pass_before_the_backward():
    src = LM_HEAD.read_text()
    assert '#include "surogate_fork/kd_tail_bucket.h"  // fork ledger T71' in src
    i_pass = src.index("surogate_fork::kd_tail::prepare_rows(")
    assert src.index("kd_args.lse_tau = ") < i_pass  # p_tau of the row pass uses the backward's logsumexp
    assert (
        i_pass < src.index("chunked_cross_entropy_backward(logits,") < src.index("fused_cross_entropy_backward(logits,")
    )
    assert "if (kd_enabled && !mKdCandidateOnly && surogate_fork::kd_tail::enabled()) {" in src
    assert "surogate_fork::kd_tail::require_unit_temperature(mKdTemperature);" in src
    assert "fuse_softcap_backward ? op.attrs.softcap : 0.0f," in src[i_pass : i_pass + 1200]
    assert src.index("kd_args.tail_ratio = kd_tail_ratio.get<float>();") > i_pass
    assert '{2 * nano_batch_size}, "kd_tail_ratio")' in src  # r and c of every row
    # LIFO temp frees: the ratio goes before the logsumexp buffers allocated earlier
    assert src.index("if (kd_tail_ratio.Data) mRunState.temp_free(kd_tail_ratio);") < src.index(
        "            mRunState.temp_free(kd_lse_scratch);"
    )


def test_the_row_pass_is_built():
    assert '"${SUROGATE_FORK_NATIVE_DIR}/src/kd_tail_bucket.cu"' in CMAKE.read_text()


def test_the_documented_switches_are_the_built_ones():
    src = FORK_SRC.read_text()
    for name in ("SUROGATE_FORK_KD_TAIL_BUCKET", "SUROGATE_FORK_KD_TAIL_MIN_MASS"):
        assert f'std::getenv("{name}")' in src
        for doc in ("fork/patches/ledger.toml", "fork/docs/performance.md"):
            assert name in (REPO / doc).read_text(), (name, doc)
    assert "return 1e-3f;" in src and MIN_MASS == 1e-3
    assert "LOWER BOUND" in FORK_H.read_text()


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("tail", [False, True])
@pytest.mark.parametrize("ce_w", [0.0, 0.4])
def test_empty_teacher_has_only_ce_gradient(probe, tmp_path, chunked, tail, ce_w):
    V, K = (151936 if chunked else 32000), 64
    logits = np.zeros((3, V), np.float32)
    logits[:, 3] = 12
    ids = np.zeros((3, K), np.int32)
    lp = np.full((3, K), -np.inf, np.float16)
    ids[1, :] = V  # out of range even with finite logprobs
    lp[1, :] = -6
    ids[2, -1], lp[2, -1] = V - 1, 0  # sole valid entry in another warp and vocabulary chunk
    targets = np.array([1, 2, 3])
    d, _, q, kl = run_probe(probe, tmp_path, logits, ids, lp, targets, np.ones(3),
                            tail=tail, chunked=chunked, ce_w=ce_w, kd_w=1)
    probs = np.exp(logits.astype(np.float64))
    probs /= probs.sum(1, keepdims=True)
    want = ce_w * probs
    want[np.arange(3), targets] -= ce_w
    want[2] += probs[2]
    want[2, -1] -= 1
    assert not q[:2].any()
    np.testing.assert_allclose(d, want, atol=2e-6, rtol=2e-5)
    if not ce_w:
        assert not d[:2].any()
    assert abs(kl + np.log(probs[2, -1])) < 2e-5
