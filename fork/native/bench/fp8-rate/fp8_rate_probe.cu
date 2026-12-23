// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// FP8 matrix-rate probe for sm_120 (fork ledger T111, roadmap train-native items 13 and 14, zero-code experiment Z7).
//
// Answers on the card, in well under a minute of run time, which FP8 matrix instruction rate cuBLASLt reaches at the
// shapes the fp8-hybrid recipe hands it, and what the unit-scale block-scaled CUTLASS kernel of ledger T110 does at
// the same shapes:
//
//  1. ceiling lines: the instruction rate of four matrix instructions measured from registers (no memory traffic):
//     plain FP8 with f32 accumulation (kind::f8f6f4, SASS QMMA.16832.F32), block-scaled FP8 with unit scales
//     (kind::mxf8f6f4, QMMA.SF.16832.F32...E8), plain FP8 with f16 accumulation, and BF16 with f32 accumulation.
//  2. gemm lines: TFLOP/s of every backend at the dense shapes of Qwen3 0.6B, 1.7B, 4B and 8B (fused QKV, attention
//     output, fused gate/up, down) for the three passes (forward E4M3 x E4M3, input gradient E4M3 x E5M2, weight
//     gradient E4M3 x E5M2 accumulating), plus 8192^3, with L2 flushed before every timed launch ("cold") and
//     back to back ("hot"). cuBLASLt is called with the descriptors of matmul_cublaslt (csrc/src/kernels/matmul.cpp):
//     COMPUTE_32F, scalar A/B scale pointers, 128 MiB workspace limit, up to 32 heuristic results. Three cuBLASLt
//     rows: the first heuristic that succeeds (what an untuned or captured call runs), the fastest algorithm whose
//     output equals it bit for bit (what the default autotune picks), and the fastest algorithm of all.
//  3. verdict lines: each cuBLASLt rate against the measured plain-FP8 ceiling. A rate above 1.05 x that ceiling
//     cannot come from the plain instruction; a rate below it is consistent with it (run.sh then names the kernel
//     with nsys and disassembles it with cuobjdump where the library's cubins are visible).
//  4. bits/accuracy lines: the unit-scale and plain CUTLASS kernels compared bit for bit (identical expected, CUTLASS
//     issue 3732), CUTLASS and cuBLASLt against an fp64 oracle on sampled outputs (fp8_rate_oracle.h oracle_bound:
//     one rounding of the output type plus (K + 1) * 2^-21 of sum |a b|), CUTLASS against cuBLASLt (max relative
//     difference).
//  5. estimate lines: the 8B LoRA micro-step (4096 tokens, 36 layers) GEMM time per backend, forward + input
//     gradient (+ one replay forward with recompute), from the cold timings above. An estimate from kernel timings,
//     not a step-time measurement.
//  6. moe lines (ledger T112): the unit-scale FP8 grouped GEMM and its plain twin at the routed-expert shapes of a
//     Qwen3-30B-A3B-like layer (W-A) and an LFM2-8B-A1B-like layer (M10), 8k/16k/32k routed rows with uneven
//     routing and 16k rows with every fourth expert empty, bit comparison of the two forms, fp64 oracle on sampled
//     outputs, and, when run.sh links libsurogate-common, the in-tree BF16 grouped GEMM (moe_grouped_gemm, what every
//     recipe runs today) and the whole FP8 op as T112 runs it (upstream's abs_max + quantize_with_abs_max of the
//     BF16 rows, then the grouped GEMM): fp8_bs_speedup_cold is the GEMM alone, fp8_bs_op_speedup_cold the op.
//
// usage: fp8_rate_probe [--tokens N] [--reps N] [--quick] [--cublaslt-only] [--no-moe] [--moe-only]
//   --quick          only Qwen3-8B shapes and 8192^3
//   --cublaslt-only  only the cuBLASLt rows (for the nsys pass of run.sh), no MoE section
// Build: fork/native/bench/fp8-rate/run.sh (compiles against a configured csrc build's CUTLASS and flags).

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "fp8_rate_oracle.h"
#include "surogate_fork/fp8_bs_gemm.h"
#include "surogate_fork/fp8_bs_gemm_kernel.cuh"
#include "surogate_fork/moe_fp8_bs_gemm.h"
#include "surogate_fork/moe_fp8_bs_gemm_kernel.cuh"
#if defined(FP8_RATE_PROBE_WITH_SUROGATE_COMMON)
#include <cublas_v2.h>

#include "kernels/kernels.h"  // moe_grouped_gemm, the BF16 baseline
#endif

#define CHECK_CUDA(x)                                                                                     \
    do {                                                                                                  \
        cudaError_t e_ = (x);                                                                             \
        if (e_ != cudaSuccess) {                                                                          \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(2);                                                                                 \
        }                                                                                                 \
    } while (0)
#define CHECK_LT(x)                                                                                         \
    do {                                                                                                    \
        cublasStatus_t s_ = (x);                                                                            \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                                                  \
            std::fprintf(stderr, "cuBLASLt error %d at %s:%d\n", static_cast<int>(s_), __FILE__, __LINE__); \
            std::exit(2);                                                                                   \
        }                                                                                                   \
    } while (0)

namespace {

using namespace fp8_rate;
using surogate_fork::fp8_bs::Operand;
using surogate_fork::fp8_bs::Output;
using surogate_fork::fp8_bs::Problem;

// ---------------------------------------------------------------------------------------------------- ceilings
// Each warp keeps kChains independent accumulators so that the issue rate, not the MMA latency, bounds the loop.
constexpr int kChains = 8;
constexpr int kIters = 4096;

enum class Form {
    PlainF32,
    UnitScaleF32,
    PlainF16,
    Bf16F32
};

template <Form kForm>
__global__ void __launch_bounds__(256) ceiling_kernel(float* sink, uint32_t seed) {
    uint32_t a[4], b[2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        a[i] = (seed * 2654435761u + threadIdx.x * 97u + i) & 0x3C3C3C3Cu;
#pragma unroll
    for (int i = 0; i < 2; ++i)
        b[i] = (seed * 40503u + threadIdx.x * 31u + i) & 0x3C3C3C3Cu;
    float acc[kChains][4];
    uint32_t hacc[kChains][2];
#pragma unroll
    for (int c = 0; c < kChains; ++c) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[c][j] = 0.f;
        hacc[c][0] = hacc[c][1] = 0u;
    }
    const uint32_t sf = 0x7F7F7F7Fu;
    for (int it = 0; it < kIters; ++it) {
#pragma unroll
        for (int c = 0; c < kChains; ++c) {
            if constexpr (kForm == Form::PlainF32) {
                asm volatile(
                    "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                    "{%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[c][0]), "+f"(acc[c][1]), "+f"(acc[c][2]), "+f"(acc[c][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
            } else if constexpr (kForm == Form::UnitScaleF32) {
                asm volatile(
                    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32."
                    "ue8m0 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                    : "+f"(acc[c][0]), "+f"(acc[c][1]), "+f"(acc[c][2]), "+f"(acc[c][3])
                    : "r"(a[0]),
                      "r"(a[1]),
                      "r"(a[2]),
                      "r"(a[3]),
                      "r"(b[0]),
                      "r"(b[1]),
                      "r"(sf),
                      "h"(uint16_t(0)),
                      "h"(uint16_t(0)),
                      "r"(sf),
                      "h"(uint16_t(0)),
                      "h"(uint16_t(0)));
            } else if constexpr (kForm == Form::PlainF16) {
                asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, "
                             "{%6,%7}, {%0,%1};\n"
                             : "+r"(hacc[c][0]), "+r"(hacc[c][1])
                             : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
            } else {
                // m16n8k16 BF16: half the K of one FP8 instruction, counted with its own FLOPs below
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                    "{%0,%1,%2,%3};\n"
                    : "+f"(acc[c][0]), "+f"(acc[c][1]), "+f"(acc[c][2]), "+f"(acc[c][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
            }
        }
    }
    float s = 0.f;
#pragma unroll
    for (int c = 0; c < kChains; ++c) {
        s += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3] + __uint_as_float(hacc[c][0] ^ hacc[c][1]);
    }
    if (s == 1234.5f) sink[blockIdx.x * blockDim.x + threadIdx.x] = s;  // never true; keeps the loop alive
}

template <Form kForm>
double ceiling_tflops(int sms, float* sink) {
    const int blocks = sms * 4;  // 4 blocks x 8 warps = 32 warps per SM
    const int threads = 256;
    ceiling_kernel<kForm><<<blocks, threads>>>(sink, 1u);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    float best = 1e30f;
    for (int r = 0; r < 5; ++r) {
        CHECK_CUDA(cudaEventRecord(e0));
        ceiling_kernel<kForm><<<blocks, threads>>>(sink, 2u + r);
        CHECK_CUDA(cudaEventRecord(e1));
        CHECK_CUDA(cudaEventSynchronize(e1));
        float ms = 0.f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
        best = std::min(best, ms);
    }
    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    const double k = kForm == Form::Bf16F32 ? 16.0 : 32.0;
    const double flops = 2.0 * 16 * 8 * k * kChains * kIters * (static_cast<double>(blocks) * threads / 32);
    return flops / (best * 1e-3) / 1e12;
}

// ---------------------------------------------------------------------------------------------------- operands
__device__ __forceinline__ uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Finite codes spread over 8 binades: u in [-1, 1) times 2^(e - 4), e in [0, 8).
template <bool kE5M2>
__global__ void fill_fp8(uint8_t* out, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint32_t h = mix(static_cast<uint32_t>(i) * 0x9E3779B9u ^ seed);
        const float u = (static_cast<float>(h & 0xFFFFu) / 32768.0f) - 1.0f;
        const float x = ldexpf(u, static_cast<int>((h >> 16) & 7u) - 4);
        out[i] = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, kE5M2 ? __NV_E5M2 : __NV_E4M3);
    }
}

__global__ void fill_bf16(__nv_bfloat16* out, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint32_t h = mix(static_cast<uint32_t>(i) ^ seed);
        out[i] = __float2bfloat16((static_cast<float>(h & 0xFFFFu) / 32768.0f) - 1.0f);
    }
}

// ---------------------------------------------------------------------------------------------------- shapes
struct Pass {
    const char* name;  // fwd, dgrad, wgrad
    bool b_e5m2;
    bool accumulate;
};
constexpr Pass kFwd{"fwd", false, false};
constexpr Pass kDgrad{"dgrad", true, false};
constexpr Pass kWgrad{"wgrad", true, true};

struct Case {
    std::string model, op;
    Pass pass;
    Problem p;
};

// The calls fp8_hybrid_recipe.cpp makes (cuBLASLt column-major m x n = op(A) m x k * B k x n, TN):
//   fwd   matmul(out, W, x, m = out features, n = tokens, k = in features)
//   dgrad matmul(dx, W^T, dy_e5m2, m = in features, n = tokens, k = out features)
//   wgrad matmul(dW, x^T, dy^T_e5m2, m = in features, n = out features, k = tokens), accumulating
Problem make_problem(int m, int n, int k, const Pass& pass) {
    Problem p;
    p.m = m;
    p.n = n;
    p.k = k;
    p.a = Operand::E4M3;
    p.b = pass.b_e5m2 ? Operand::E5M2 : Operand::E4M3;
    p.d = Output::BF16;
    return p;
}

std::vector<Case> make_cases(int tokens, bool quick) {
    std::vector<Case> cases;
    for (const Linear& l : kLinears) {
        if (quick && std::string(l.model) != "8b") continue;
        cases.push_back({l.model, l.op, kFwd, make_problem(l.out, tokens, l.in, kFwd)});
        cases.push_back({l.model, l.op, kDgrad, make_problem(l.in, tokens, l.out, kDgrad)});
        cases.push_back({l.model, l.op, kWgrad, make_problem(l.in, l.out, tokens, kWgrad)});
    }
    for (const Pass& pass : {kFwd, kDgrad, kWgrad}) {
        cases.push_back({"cube", "8192", pass, make_problem(8192, 8192, 8192, pass)});
    }
    return cases;
}

// ---------------------------------------------------------------------------------------------------- backends
using RunFn = bool (*)(const Problem&, const void*, const void*, void*, const float*, const float*, bool, cudaStream_t);

namespace k = surogate_fork::fp8_bs::kernel;
using cute::_128;
using cute::_64;
using cute::Shape;
using cutlass::bfloat16_t;
using cutlass::float_e4m3_t;
using cutlass::float_e5m2_t;

template <bool kUnit, class Tile, bool kPing>
bool run_variant(const Problem& p,
                 const void* a,
                 const void* b,
                 void* d,
                 const float* sa,
                 const float* sb,
                 bool acc,
                 cudaStream_t s) {
    if (p.b == Operand::E5M2) {
        return k::DenseGemm<float_e4m3_t, float_e5m2_t, bfloat16_t, kUnit, Tile, kPing>::run(p,
                                                                                             a,
                                                                                             b,
                                                                                             d,
                                                                                             sa,
                                                                                             sb,
                                                                                             acc,
                                                                                             s);
    }
    return k::DenseGemm<float_e4m3_t, float_e4m3_t, bfloat16_t, kUnit, Tile, kPing>::run(p, a, b, d, sa, sb, acc, s);
}

struct Variant {
    const char* name;
    RunFn run;
};
// index 0 is the library's configuration (fp8_bs_gemm.cu), index 1 the same kernel with the plain instruction
const Variant kVariants[] = {
    {"cutlass_bs_128x128x128_coop", &run_variant<true, Shape<_128, _128, _128>, false>},
    {"cutlass_plain_128x128x128_coop", &run_variant<false, Shape<_128, _128, _128>, false>},
    {"cutlass_bs_128x128x64_coop", &run_variant<true, Shape<_128, _128, _64>, false>},
    // ping-pong at 128 x 128 x 128 spills (128 accumulators a thread under the 168-register cap of 384 threads),
    // so its tile is 128 x 64: one warp group per tile, the epilogue of one overlapping the mainloop of the other
    {"cutlass_bs_128x64x128_pingpong", &run_variant<true, Shape<_128, _64, _128>, true>},
};

struct LtCall {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    std::vector<cublasLtMatmulHeuristicResult_t> algos;
};

// matmul_cublaslt's descriptors for FloatA = E4M3, FloatB = E4M3/E5M2, FloatC = BF16, no bias.
LtCall make_lt_call(cublasLtHandle_t h, const Problem& p, size_t ws_bytes) {
    LtCall call;
    CHECK_LT(cublasLtMatmulDescCreate(&call.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t t = CUBLAS_OP_T, n = CUBLAS_OP_N;
    CHECK_LT(cublasLtMatmulDescSetAttribute(call.op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t)));
    CHECK_LT(cublasLtMatmulDescSetAttribute(call.op, CUBLASLT_MATMUL_DESC_TRANSB, &n, sizeof(n)));
    const cudaDataType_t bt = p.b == Operand::E5M2 ? CUDA_R_8F_E5M2 : CUDA_R_8F_E4M3;
    CHECK_LT(cublasLtMatrixLayoutCreate(&call.a, CUDA_R_8F_E4M3, p.k, p.m, p.k));
    CHECK_LT(cublasLtMatrixLayoutCreate(&call.b, bt, p.k, p.n, p.k));
    CHECK_LT(cublasLtMatrixLayoutCreate(&call.c, CUDA_R_16BF, p.m, p.n, p.m));
    cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_DEFAULT;
    CHECK_LT(cublasLtMatmulDescSetAttribute(call.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
    cublasLtMatmulPreference_t pref;
    CHECK_LT(cublasLtMatmulPreferenceCreate(&pref));
    CHECK_LT(cublasLtMatmulPreferenceSetAttribute(pref,
                                                  CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                  &ws_bytes,
                                                  sizeof(ws_bytes)));
    cublasLtMatmulHeuristicResult_t res[32];
    int returned = 0;
    cublasLtMatmulAlgoGetHeuristic(h, call.op, call.a, call.b, call.c, call.c, pref, 32, res, &returned);
    for (int i = 0; i < returned; ++i) {
        if (res[i].state == CUBLAS_STATUS_SUCCESS) call.algos.push_back(res[i]);
    }
    cublasLtMatmulPreferenceDestroy(pref);
    return call;
}

int algo_attr(const cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoConfigAttributes_t attr) {
    int v = -1;
    size_t written = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, &v, sizeof(v), &written) != CUBLAS_STATUS_SUCCESS) return -1;
    return v;
}

// ---------------------------------------------------------------------------------------------------- timing
struct Buffers {
    uint8_t* a = nullptr;
    uint8_t* b = nullptr;
    __nv_bfloat16* d = nullptr;
    __nv_bfloat16* d2 = nullptr;
    __nv_bfloat16* d_init = nullptr;
    float* scales = nullptr;  // [scale_a, scale_b]
    void* ws = nullptr;
    size_t ws_bytes = 0;
    uint8_t* flush = nullptr;
    size_t flush_bytes = 0;
};

struct Timing {
    double cold_ms = 0, hot_ms = 0;
    bool ok = false;
};

template <class Launch>
Timing time_launch(Launch&& launch, const Buffers& buf, int reps, cudaStream_t s) {
    Timing t;
    for (int w = 0; w < 2; ++w) {
        if (!launch()) return t;
    }
    CHECK_CUDA(cudaStreamSynchronize(s));
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    std::vector<float> cold;
    for (int r = 0; r < reps; ++r) {
        CHECK_CUDA(cudaMemsetAsync(buf.flush, r & 0xFF, buf.flush_bytes, s));  // evicts the 96 MB L2
        CHECK_CUDA(cudaEventRecord(e0, s));
        launch();
        CHECK_CUDA(cudaEventRecord(e1, s));
        CHECK_CUDA(cudaEventSynchronize(e1));
        float ms = 0;
        CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
        cold.push_back(ms);
    }
    CHECK_CUDA(cudaEventRecord(e0, s));
    for (int r = 0; r < reps; ++r)
        launch();
    CHECK_CUDA(cudaEventRecord(e1, s));
    CHECK_CUDA(cudaEventSynchronize(e1));
    float hot = 0;
    CHECK_CUDA(cudaEventElapsedTime(&hot, e0, e1));
    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    std::sort(cold.begin(), cold.end());
    t.cold_ms = cold[cold.size() / 2];
    t.hot_ms = hot / reps;
    t.ok = true;
    return t;
}

double tflops(const Problem& p, double ms) {
    return 2.0 * p.m * p.n * static_cast<double>(p.k) / (ms * 1e-3) / 1e12;
}

bool same_bits(const void* x, const void* y, size_t bytes, size_t* differing) {
    std::vector<uint16_t> hx(bytes / 2), hy(bytes / 2);
    CHECK_CUDA(cudaMemcpy(hx.data(), x, bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hy.data(), y, bytes, cudaMemcpyDeviceToHost));
    size_t diff = 0;
    for (size_t i = 0; i < hx.size(); ++i)
        diff += hx[i] != hy[i];
    *differing = diff;
    return diff == 0;
}

// ---------------------------------------------------------------------------------------------------- accuracy
struct Accuracy {
    size_t samples = 0, violations = 0;
    double max_err_over_bound = 0;
};

// D[i, j] (column-major, ld = m) against the fp64 dot product of the FP8 codes times both scales, plus D_init when
// accumulating, within oracle_bound.
Accuracy check_oracle(const Problem& p,
                      const uint8_t* a_dev,
                      const uint8_t* b_dev,
                      const __nv_bfloat16* d_dev,
                      const __nv_bfloat16* init_dev,
                      bool accumulate,
                      float sa,
                      float sb) {
    const size_t a_bytes = static_cast<size_t>(p.m) * p.k, b_bytes = static_cast<size_t>(p.n) * p.k;
    std::vector<uint8_t> ha(a_bytes), hb(b_bytes);
    std::vector<uint16_t> hd(static_cast<size_t>(p.m) * p.n), hi;
    CHECK_CUDA(cudaMemcpy(ha.data(), a_dev, a_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hb.data(), b_dev, b_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hd.data(), d_dev, hd.size() * 2, cudaMemcpyDeviceToHost));
    if (accumulate) {
        hi.resize(hd.size());
        CHECK_CUDA(cudaMemcpy(hi.data(), init_dev, hi.size() * 2, cudaMemcpyDeviceToHost));
    }
    double lut_a[256], lut_b[256];
    for (int c = 0; c < 256; ++c) {
        lut_a[c] = fp8_value(static_cast<uint8_t>(c), false);
        lut_b[c] = fp8_value(static_cast<uint8_t>(c), p.b == Operand::E5M2);
    }
    Accuracy acc;
    uint32_t h = 12345u;
    for (int s = 0; s < 2048; ++s) {
        h = h * 1664525u + 1013904223u;
        const int i = static_cast<int>(h % static_cast<uint32_t>(p.m));
        h = h * 1664525u + 1013904223u;
        const int j = static_cast<int>(h % static_cast<uint32_t>(p.n));
        double dot = 0, mag = 0;
        const uint8_t* ar = ha.data() + static_cast<size_t>(i) * p.k;  // A row i: k contiguous codes
        const uint8_t* bc = hb.data() + static_cast<size_t>(j) * p.k;  // B column j: k contiguous codes
        for (int kk = 0; kk < p.k; ++kk) {
            const double x = lut_a[ar[kk]] * lut_b[bc[kk]];
            dot += x;
            mag += std::fabs(x);
        }
        const double scale = static_cast<double>(sa) * sb;
        double ref = dot * scale;
        double c0 = 0;
        if (accumulate) {
            c0 = bf16_value(hi[static_cast<size_t>(j) * p.m + i]);
            ref += c0;
        }
        const double bound = oracle_bound(mag, scale, p.k, ref, std::fabs(c0));
        const double got = bf16_value(hd[static_cast<size_t>(j) * p.m + i]);
        const double ratio = std::fabs(got - ref) / bound;
        acc.max_err_over_bound = std::max(acc.max_err_over_bound, ratio);
        acc.violations += ratio > 1.0;
        ++acc.samples;
    }
    return acc;
}

double max_rel_diff(const __nv_bfloat16* x_dev, const __nv_bfloat16* y_dev, size_t n) {
    std::vector<uint16_t> hx(n), hy(n);
    CHECK_CUDA(cudaMemcpy(hx.data(), x_dev, n * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hy.data(), y_dev, n * 2, cudaMemcpyDeviceToHost));
    double max_abs = 0, max_ref = 0;
    for (size_t i = 0; i < n; ++i) {
        const double a = bf16_value(hx[i]), b = bf16_value(hy[i]);
        max_abs = std::max(max_abs, std::fabs(a - b));
        max_ref = std::max(max_ref, std::fabs(b));
    }
    return max_ref > 0 ? max_abs / max_ref : max_abs;
}

// ---------------------------------------------------------------------------------------------------- MoE experts
// Routed-expert shapes (roadmap train-native item 14): W-A, a Qwen3-30B-A3B-like layer (128 experts, hidden 2048,
// expert width 768), and M10, an LFM2-8B-A1B-like layer (32 experts, hidden 2048, expert width 1792).

namespace mk = surogate_fork::moe_fp8::kernel;

void run_moe_section(int reps, const Buffers& buf_proto, cudaStream_t s, bool with_bf16_baseline) {
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    int sms = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    for (const MoeShape& ms : kMoeShapes) {
        for (int op = 0; op < 2; ++op) {
            const int n = op == 0 ? 2 * ms.inter : ms.hidden;
            const int kk = op == 0 ? ms.hidden : ms.inter;
            const size_t w_elems = static_cast<size_t>(ms.experts) * n * kk;
            // uneven routing at three row counts, and at 16k rows once more with every fourth expert empty
            // (zero-row groups, as real routing has them)
            for (auto [rows, empty_every] :
                 {std::pair{8192, 0}, std::pair{16384, 0}, std::pair{16384, 4}, std::pair{32768, 0}}) {
                const std::vector<int> off = make_offsets(ms.experts, rows, empty_every);
                uint8_t *inp = nullptr, *w = nullptr;
                __nv_bfloat16 *out = nullptr, *out2 = nullptr;
                float *w_scales = nullptr, *in_scale = nullptr;
                int* d_off = nullptr;
                void* scratch = nullptr;
                const size_t scratch_bytes = surogate_fork::moe_fp8::moe_fp8_arg_bytes(ms.experts) + (size_t{8} << 20);
                CHECK_CUDA(cudaMalloc(&inp, static_cast<size_t>(rows) * kk));
                CHECK_CUDA(cudaMalloc(&w, w_elems));
                CHECK_CUDA(cudaMalloc(&out, static_cast<size_t>(rows) * n * 2));
                CHECK_CUDA(cudaMalloc(&out2, static_cast<size_t>(rows) * n * 2));
                CHECK_CUDA(cudaMalloc(&w_scales, ms.experts * sizeof(float)));
                CHECK_CUDA(cudaMalloc(&in_scale, sizeof(float)));
                CHECK_CUDA(cudaMalloc(&d_off, off.size() * sizeof(int)));
                CHECK_CUDA(cudaMalloc(&scratch, scratch_bytes));
                std::vector<float> hs(ms.experts);
                for (int e = 0; e < ms.experts; ++e)
                    hs[e] = std::ldexp(1.0f, -(e % 5)) * 0.75f;
                const float hin = 0.125f;
                CHECK_CUDA(cudaMemcpy(w_scales, hs.data(), hs.size() * sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(in_scale, &hin, sizeof(float), cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(d_off, off.data(), off.size() * sizeof(int), cudaMemcpyHostToDevice));
                fill_fp8<false><<<1024, 256, 0, s>>>(inp, static_cast<size_t>(rows) * kk, 21u);
                fill_fp8<false><<<1024, 256, 0, s>>>(w, w_elems, 23u);
                surogate_fork::moe_fp8::Call call;
                call.num_experts = ms.experts;
                call.n = n;
                call.k = kk;
                call.total_tokens = rows;
                surogate_fork::moe_fp8::Operands ops;
                ops.inp_e4m3 = inp;
                ops.inp_scale = in_scale;
                ops.w_e4m3 = w;
                ops.w_scales = w_scales;
                ops.expert_offsets = d_off;
                char head[160];
                std::snprintf(head,
                              sizeof(head),
                              "layer=%s op=%s experts=%d rows=%d n=%d k=%d routing=%s",
                              ms.name,
                              op == 0 ? "gate_up" : "down",
                              ms.experts,
                              rows,
                              n,
                              kk,
                              empty_every ? "empty4" : "uneven");
                const double flops = 2.0 * rows * n * static_cast<double>(kk);
                [[maybe_unused]] double unit_ms = 0;
                for (int v = 0; v < 2; ++v) {
                    ops.out_bf16 = v == 0 ? out : out2;
                    const Timing t = time_launch(
                        [&] {
                            return v == 0 ? mk::run_grouped<true>(call, ops, scratch, scratch_bytes, sms, s)
                                          : mk::run_grouped<false>(call, ops, scratch, scratch_bytes, sms, s);
                        },
                        buf_proto,
                        reps,
                        s);
                    if (!t.ok) {
                        std::printf("moe %s backend=%s status=declined\n", head, v == 0 ? "fp8_bs" : "fp8_plain");
                        continue;
                    }
                    if (v == 0) unit_ms = t.cold_ms;
                    std::printf("moe %s backend=%s tflops_cold=%.1f tflops_hot=%.1f ms_cold=%.3f\n",
                                head,
                                v == 0 ? "fp8_bs" : "fp8_plain",
                                flops / (t.cold_ms * 1e-3) / 1e12,
                                flops / (t.hot_ms * 1e-3) / 1e12,
                                t.cold_ms);
                }
                size_t differing = 0;
                const bool identical = same_bits(out, out2, static_cast<size_t>(rows) * n * 2, &differing);
                std::printf("bits moe %s compare=unit_scale_vs_plain identical=%d differing=%zu\n",
                            head,
                            identical ? 1 : 0,
                            differing);
                // fp64 oracle on sampled rows: row r belongs to the expert whose offset range holds it
                {
                    std::vector<uint8_t> ha(static_cast<size_t>(rows) * kk), hw(w_elems);
                    std::vector<uint16_t> hd(static_cast<size_t>(rows) * n);
                    CHECK_CUDA(cudaMemcpy(ha.data(), inp, ha.size(), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(hw.data(), w, hw.size(), cudaMemcpyDeviceToHost));
                    CHECK_CUDA(cudaMemcpy(hd.data(), out, hd.size() * 2, cudaMemcpyDeviceToHost));
                    size_t viol = 0, samples = 0;
                    double worst = 0;
                    uint32_t h = 777u;
                    for (int t = 0; t < 1024; ++t) {
                        h = h * 1664525u + 1013904223u;
                        const int r = static_cast<int>(h % static_cast<uint32_t>(rows));
                        h = h * 1664525u + 1013904223u;
                        const int j = static_cast<int>(h % static_cast<uint32_t>(n));
                        int e = 0;
                        while (off[e + 1] <= r)
                            ++e;
                        double dot = 0, mag = 0;
                        for (int q = 0; q < kk; ++q) {
                            const double x = fp8_value(ha[static_cast<size_t>(r) * kk + q], false) *
                                             fp8_value(hw[(static_cast<size_t>(e) * n + j) * kk + q], false);
                            dot += x;
                            mag += std::fabs(x);
                        }
                        const double sc = static_cast<double>(hs[e]) * hin;
                        const double ref = dot * sc;
                        const double bound = oracle_bound(mag, sc, kk, ref, 0.0);
                        const double got = bf16_value(hd[static_cast<size_t>(r) * n + j]);
                        worst = std::max(worst, std::fabs(got - ref) / bound);
                        viol += std::fabs(got - ref) > bound;
                        ++samples;
                    }
                    std::printf("accuracy moe %s fp8_bs_violations=%zu/%zu fp8_bs_max_err_over_bound=%.3f\n",
                                head,
                                viol,
                                samples,
                                worst);
                }
#if defined(FP8_RATE_PROBE_WITH_SUROGATE_COMMON)
                if (with_bf16_baseline) {
                    // The in-tree BF16 path every recipe runs today (Recipe::forward_moe_matmul -> moe_grouped_gemm)
                    __nv_bfloat16 *bi = nullptr, *bw = nullptr;
                    CHECK_CUDA(cudaMalloc(&bi, static_cast<size_t>(rows) * kk * 2));
                    CHECK_CUDA(cudaMalloc(&bw, w_elems * 2));
                    fill_bf16<<<1024, 256, 0, s>>>(bi, static_cast<size_t>(rows) * kk, 31u);
                    fill_bf16<<<1024, 256, 0, s>>>(bw, w_elems, 37u);
                    static cublasHandle_t cublas = nullptr;
                    if (!cublas) CHECK_LT(cublasCreate(&cublas));
                    const Timing t = time_launch(
                        [&] {
                            moe_grouped_gemm(out2,
                                             bi,
                                             bw,
                                             d_off,
                                             ms.experts,
                                             n,
                                             kk,
                                             cublas,
                                             s,
                                             off.data(),
                                             1.0f,
                                             0.0f,
                                             EMMTranspose::TN,
                                             nullptr,
                                             false,
                                             -1,
                                             nullptr);
                            return cudaPeekAtLastError() == cudaSuccess;
                        },
                        buf_proto,
                        reps,
                        s);
                    if (t.ok) {
                        std::printf("moe %s backend=bf16_in_tree tflops_cold=%.1f tflops_hot=%.1f ms_cold=%.3f "
                                    "fp8_bs_speedup_cold=%.3f\n",
                                    head,
                                    flops / (t.cold_ms * 1e-3) / 1e12,
                                    flops / (t.hot_ms * 1e-3) / 1e12,
                                    t.cold_ms,
                                    unit_ms > 0 ? t.cold_ms / unit_ms : 0.0);
                    }
                    // What T112's try_forward launches per call besides the GEMM: upstream's abs_max and
                    // quantize_with_abs_max over the total_tokens x K BF16 rows (twice per MoE layer, and again in
                    // the recompute replay). fp8_bs_speedup_cold above is the GEMM alone; fp8_bs_op_speedup_cold
                    // is the op T112 replaces, quantization included.
                    {
                        static cudaDeviceProp prop{};
                        static bool have_prop = false;
                        if (!have_prop) {
                            CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
                            have_prop = true;
                        }
                        const long row_elems = static_cast<long>(rows) * kk;
                        __nv_fp8_e4m3* qrows = nullptr;
                        float* qstats = nullptr;  // [abs_max, scale]
                        CHECK_CUDA(cudaMalloc(&qrows, static_cast<size_t>(row_elems)));
                        CHECK_CUDA(cudaMalloc(&qstats, 2 * sizeof(float)));
                        surogate_fork::moe_fp8::Operands qops = ops;
                        qops.inp_e4m3 = qrows;
                        qops.inp_scale = qstats + 1;
                        qops.out_bf16 = out2;
                        auto quantize = [&] {
                            abs_max(qstats, bi, row_elems, prop, s);
                            quantize_with_abs_max(qrows, qstats + 1, bi, qstats, row_elems, prop, s);
                            return cudaPeekAtLastError() == cudaSuccess;
                        };
                        const Timing tq = time_launch(quantize, buf_proto, reps, s);
                        const Timing top = time_launch(
                            [&] {
                                return quantize() && mk::run_grouped<true>(call, qops, scratch, scratch_bytes, sms, s);
                            },
                            buf_proto,
                            reps,
                            s);
                        if (tq.ok && top.ok) {
                            std::printf("moe %s backend=fp8_bs_with_quant ms_cold=%.3f quant_ms_cold=%.3f "
                                        "fp8_bs_op_speedup_cold=%.3f\n",
                                        head,
                                        top.cold_ms,
                                        tq.cold_ms,
                                        t.ok && top.cold_ms > 0 ? t.cold_ms / top.cold_ms : 0.0);
                        } else {
                            std::printf("moe %s backend=fp8_bs_with_quant status=declined\n", head);
                        }
                        CHECK_CUDA(cudaFree(qrows));
                        CHECK_CUDA(cudaFree(qstats));
                    }
                    CHECK_CUDA(cudaFree(bi));
                    CHECK_CUDA(cudaFree(bw));
                }
#else
                (void)with_bf16_baseline;
#endif
                CHECK_CUDA(cudaFree(inp));
                CHECK_CUDA(cudaFree(w));
                CHECK_CUDA(cudaFree(out));
                CHECK_CUDA(cudaFree(out2));
                CHECK_CUDA(cudaFree(w_scales));
                CHECK_CUDA(cudaFree(in_scale));
                CHECK_CUDA(cudaFree(d_off));
                CHECK_CUDA(cudaFree(scratch));
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    int tokens = 4096, reps = 7;
    bool quick = false, lt_only = false, moe = true, dense = true;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--tokens" && i + 1 < argc)
            tokens = std::atoi(argv[++i]);
        else if (arg == "--reps" && i + 1 < argc)
            reps = std::max(3, std::atoi(argv[++i]));
        else if (arg == "--quick")
            quick = true;
        else if (arg == "--cublaslt-only")
            lt_only = true, moe = false;
        else if (arg == "--no-moe")
            moe = false;
        else if (arg == "--moe-only")
            dense = false;
        else {
            std::fprintf(stderr,
                         "usage: fp8_rate_probe [--tokens N] [--reps N] [--quick] [--cublaslt-only] [--no-moe] "
                         "[--moe-only]\n");
            return 2;
        }
    }
    int dev = 0, count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    int clock_khz = 0, mem_khz = 0;
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev);
    cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, dev);
    std::printf("device name=\"%s\" cc=%d.%d sms=%d l2_mib=%d max_clock_mhz=%d cublaslt=%zu\n",
                prop.name,
                prop.major,
                prop.minor,
                prop.multiProcessorCount,
                prop.l2CacheSize >> 20,
                clock_khz / 1000,
                static_cast<size_t>(cublasLtGetVersion()));
    if (prop.major != 12) {
        std::printf("skip: not compute capability 12.x\n");
        return 77;
    }

    // 1. ceilings
    float* sink = nullptr;
    CHECK_CUDA(cudaMalloc(&sink, static_cast<size_t>(prop.multiProcessorCount) * 4 * 256 * sizeof(float)));
    const double c_plain = ceiling_tflops<Form::PlainF32>(prop.multiProcessorCount, sink);
    const double c_unit = ceiling_tflops<Form::UnitScaleF32>(prop.multiProcessorCount, sink);
    const double c_f16 = ceiling_tflops<Form::PlainF16>(prop.multiProcessorCount, sink);
    const double c_bf16 = ceiling_tflops<Form::Bf16F32>(prop.multiProcessorCount, sink);
    std::printf("ceiling form=plain_fp8_f32acc sass=QMMA.16832.F32.E4M3.E4M3 tflops=%.1f\n", c_plain);
    std::printf("ceiling form=unit_scale_fp8_f32acc sass=QMMA.SF.16832.F32.E4M3.E4M3.E8 tflops=%.1f\n", c_unit);
    std::printf("ceiling form=plain_fp8_f16acc sass=QMMA.16832.F16.E4M3.E4M3 tflops=%.1f\n", c_f16);
    std::printf("ceiling form=bf16_f32acc sass=HMMA.16816.F32.BF16 tflops=%.1f\n", c_bf16);
    std::printf("ceiling_ratio unit_scale_over_plain=%.3f\n", c_unit / c_plain);

    // 2. buffers sized for the largest case
    const std::vector<Case> cases = make_cases(tokens, quick);
    size_t max_a = 0, max_b = 0, max_d = 0;
    for (const Case& c : cases) {
        max_a = std::max(max_a, static_cast<size_t>(c.p.m) * c.p.k);
        max_b = std::max(max_b, static_cast<size_t>(c.p.n) * c.p.k);
        max_d = std::max(max_d, static_cast<size_t>(c.p.m) * c.p.n);
    }
    Buffers buf;
    buf.ws_bytes = size_t{128} << 20;  // model.cpp: 128 MiB on compute capability 12.x
    buf.flush_bytes = size_t{256} << 20;
    CHECK_CUDA(cudaMalloc(&buf.a, max_a));
    CHECK_CUDA(cudaMalloc(&buf.b, max_b));
    CHECK_CUDA(cudaMalloc(&buf.d, max_d * 2));
    CHECK_CUDA(cudaMalloc(&buf.d2, max_d * 2));
    CHECK_CUDA(cudaMalloc(&buf.d_init, max_d * 2));
    CHECK_CUDA(cudaMalloc(&buf.scales, 2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&buf.ws, buf.ws_bytes));
    CHECK_CUDA(cudaMalloc(&buf.flush, buf.flush_bytes));
    const float host_scales[2] = {0.5f, 0.0625f};
    CHECK_CUDA(cudaMemcpy(buf.scales, host_scales, sizeof(host_scales), cudaMemcpyHostToDevice));
    const float* sa = buf.scales;
    const float* sb = buf.scales + 1;
    cudaStream_t s;
    CHECK_CUDA(cudaStreamCreate(&s));
    cublasLtHandle_t lt;
    CHECK_LT(cublasLtCreate(&lt));
    fill_bf16<<<1024, 256, 0, s>>>(buf.d_init, max_d, 7u);

    struct Totals {
        double lt_ref = 0, lt_tuned = 0, lt_best = 0, bs = 0, plain = 0, best_cutlass = 0;
    };
    Totals t8_fwd, t8_dgrad, t8_wgrad;

    for (const Case& c : cases) {
        if (!dense) break;
        const Problem& p = c.p;
        fill_fp8<false><<<1024, 256, 0, s>>>(buf.a, static_cast<size_t>(p.m) * p.k, 11u);
        if (p.b == Operand::E5M2) {
            fill_fp8<true><<<1024, 256, 0, s>>>(buf.b, static_cast<size_t>(p.n) * p.k, 13u);
        } else {
            fill_fp8<false><<<1024, 256, 0, s>>>(buf.b, static_cast<size_t>(p.n) * p.k, 13u);
        }
        CHECK_CUDA(cudaStreamSynchronize(s));
        const size_t d_bytes = static_cast<size_t>(p.m) * p.n * 2;
        const bool acc = c.pass.accumulate;
        auto reset_d = [&](__nv_bfloat16* d) {
            CHECK_CUDA(cudaMemcpyAsync(d, buf.d_init, d_bytes, cudaMemcpyDeviceToDevice, s));
        };
        const float alpha = 1.0f, beta = acc ? 1.0f : 0.0f;
        const float beta_zero = 0.0f;
        char head[192];
        std::snprintf(head,
                      sizeof(head),
                      "model=%s op=%s pass=%s m=%d n=%d k=%d",
                      c.model.c_str(),
                      c.op.c_str(),
                      c.pass.name,
                      p.m,
                      p.n,
                      p.k);

        // cuBLASLt: the reference algorithm (first heuristic that succeeds), the fastest bit-identical one, the fastest.
        // Timed with beta 0 so that every repetition computes the same thing; the accumulate path is checked below.
        LtCall call = make_lt_call(lt, p, buf.ws_bytes);
        if (call.algos.empty()) {
            std::printf("gemm %s backend=cublaslt status=no_algorithm\n", head);
            continue;
        }
        auto lt_launch = [&](const cublasLtMatmulAlgo_t& algo, __nv_bfloat16* d, const float* b_) {
            CHECK_LT(cublasLtMatmulDescSetAttribute(call.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa)));
            CHECK_LT(cublasLtMatmulDescSetAttribute(call.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb)));
            return cublasLtMatmul(lt,
                                  call.op,
                                  &alpha,
                                  buf.a,
                                  call.a,
                                  buf.b,
                                  call.b,
                                  b_,
                                  d,
                                  call.c,
                                  d,
                                  call.c,
                                  &algo,
                                  buf.ws,
                                  buf.ws_bytes,
                                  s) == CUBLAS_STATUS_SUCCESS;
        };
        int ref_idx = -1;
        for (size_t i = 0; i < call.algos.size() && ref_idx < 0; ++i) {
            CHECK_CUDA(cudaMemsetAsync(buf.d, 0, d_bytes, s));
            if (lt_launch(call.algos[i].algo, buf.d, &beta_zero)) ref_idx = static_cast<int>(i);
        }
        if (ref_idx < 0) {
            std::printf("gemm %s backend=cublaslt status=all_algorithms_failed\n", head);
            continue;
        }
        CHECK_CUDA(cudaStreamSynchronize(s));
        double ref_ms = 0, tuned_ms = 1e30, best_ms = 1e30;
        int tuned_idx = ref_idx, best_idx = ref_idx;
        for (size_t i = static_cast<size_t>(ref_idx); i < call.algos.size(); ++i) {
            const auto& algo = call.algos[i].algo;
            CHECK_CUDA(cudaMemsetAsync(buf.d2, 0, d_bytes, s));
            if (!lt_launch(algo, buf.d2, &beta_zero)) continue;
            size_t differing = 0;
            const bool identical = same_bits(buf.d, buf.d2, d_bytes, &differing);
            const Timing t = time_launch([&] { return lt_launch(algo, buf.d2, &beta_zero); }, buf, reps, s);
            if (!t.ok) continue;
            if (static_cast<int>(i) == ref_idx) ref_ms = t.cold_ms;
            if (identical && t.cold_ms < tuned_ms) tuned_ms = t.cold_ms, tuned_idx = static_cast<int>(i);
            if (t.cold_ms < best_ms) best_ms = t.cold_ms, best_idx = static_cast<int>(i);
            std::printf("algo %s index=%zu id=%d tile=%d stages=%d splitk=%d swizzle=%d custom=%d bits_equal_ref=%d "
                        "tflops_cold=%.1f tflops_hot=%.1f\n",
                        head,
                        i,
                        algo_attr(algo, CUBLASLT_ALGO_CONFIG_ID),
                        algo_attr(algo, CUBLASLT_ALGO_CONFIG_TILE_ID),
                        algo_attr(algo, CUBLASLT_ALGO_CONFIG_STAGES_ID),
                        algo_attr(algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM),
                        algo_attr(algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING),
                        algo_attr(algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION),
                        identical ? 1 : 0,
                        tflops(p, t.cold_ms),
                        tflops(p, t.hot_ms));
        }
        std::printf("gemm %s backend=cublaslt_ref tflops_cold=%.1f algo_index=%d\n", head, tflops(p, ref_ms), ref_idx);
        std::printf("gemm %s backend=cublaslt_tuned tflops_cold=%.1f algo_index=%d\n",
                    head,
                    tflops(p, tuned_ms),
                    tuned_idx);
        std::printf("gemm %s backend=cublaslt_best tflops_cold=%.1f algo_index=%d\n",
                    head,
                    tflops(p, best_ms),
                    best_idx);
        const double r_tuned = tflops(p, tuned_ms);
        std::printf("verdict %s cublaslt_tuned_over_plain_ceiling=%.3f form=%s\n",
                    head,
                    r_tuned / c_plain,
                    r_tuned > 1.05 * c_plain ? "not_plain_only" : "consistent_with_plain");
        Totals* tot = c.model == "8b" ? (c.pass.name == std::string("fwd")     ? &t8_fwd
                                         : c.pass.name == std::string("dgrad") ? &t8_dgrad
                                                                               : &t8_wgrad)
                                      : nullptr;
        if (tot) {
            tot->lt_ref += ref_ms;
            tot->lt_tuned += tuned_ms;
            tot->lt_best += best_ms;
        }
        if (lt_only) continue;

        // CUTLASS variants. Variant 0 (the library configuration) writes buf.d and variant 1 (the same kernel with
        // the plain instruction) buf.d2; the bit comparison runs right after variant 1, before variants 2 and 3
        // overwrite buf.d, so it compares exactly the two twins that differ only in the MMA atom.
        double best_cutlass_ms = 1e30;
        bool twin_ok[2] = {false, false};
        for (size_t v = 0; v < sizeof(kVariants) / sizeof(kVariants[0]); ++v) {
            __nv_bfloat16* d = v == 1 ? buf.d2 : buf.d;
            const Timing t =
                time_launch([&] { return kVariants[v].run(p, buf.a, buf.b, d, sa, sb, false, s); }, buf, reps, s);
            if (v < 2) twin_ok[v] = t.ok;
            if (v == 1) {
                // Bits: unit-scale vs plain instruction in the same kernel (beta 0 outputs of the timing loop).
                if (twin_ok[0] && twin_ok[1]) {
                    CHECK_CUDA(cudaStreamSynchronize(s));
                    size_t differing = 0;
                    const bool identical = same_bits(buf.d, buf.d2, d_bytes, &differing);
                    std::printf("bits %s compare=unit_scale_vs_plain identical=%d differing=%zu of %zu\n",
                                head,
                                identical ? 1 : 0,
                                differing,
                                d_bytes / 2);
                } else {
                    std::printf("bits %s compare=unit_scale_vs_plain status=not_run\n", head);
                }
            }
            if (!t.ok) {
                std::printf("gemm %s backend=%s status=declined\n", head, kVariants[v].name);
                continue;
            }
            std::printf("gemm %s backend=%s tflops_cold=%.1f tflops_hot=%.1f\n",
                        head,
                        kVariants[v].name,
                        tflops(p, t.cold_ms),
                        tflops(p, t.hot_ms));
            best_cutlass_ms = std::min(best_cutlass_ms, t.cold_ms);
            if (tot && v == 0) tot->bs += t.cold_ms;
            if (tot && v == 1) tot->plain += t.cold_ms;
        }
        if (tot) tot->best_cutlass += best_cutlass_ms;

        // Accuracy: the library configuration and cuBLASLt against the fp64 oracle, with the pass's own beta.
        reset_d(buf.d);
        kVariants[0].run(p, buf.a, buf.b, buf.d, sa, sb, acc, s);
        reset_d(buf.d2);
        lt_launch(call.algos[ref_idx].algo, buf.d2, &beta);
        CHECK_CUDA(cudaStreamSynchronize(s));
        const Accuracy ab = check_oracle(p, buf.a, buf.b, buf.d, buf.d_init, acc, host_scales[0], host_scales[1]);
        const Accuracy al = check_oracle(p, buf.a, buf.b, buf.d2, buf.d_init, acc, host_scales[0], host_scales[1]);
        std::printf(
            "accuracy %s accumulate=%d cutlass_bs_violations=%zu/%zu cutlass_bs_max_err_over_bound=%.3f "
            "cublaslt_violations=%zu/%zu cublaslt_max_err_over_bound=%.3f cutlass_bs_vs_cublaslt_max_rel=%.3e\n",
            head,
            acc ? 1 : 0,
            ab.violations,
            ab.samples,
            ab.max_err_over_bound,
            al.violations,
            al.samples,
            al.max_err_over_bound,
            max_rel_diff(buf.d, buf.d2, d_bytes / 2));
    }

    // 5. the 8B LoRA micro-step estimate: 36 layers x (forward + input gradient), and + one replay forward
    auto est = [&](const char* backend, double fwd, double dgrad, double wgrad) {
        std::printf(
            "estimate model=8b tokens=%d backend=%s gemm_ms_lora=%.1f gemm_ms_lora_recompute=%.1f gemm_ms_full=%.1f "
            "(kernel timings x 36 layers; not a step time)\n",
            tokens,
            backend,
            36 * (fwd + dgrad),
            36 * (2 * fwd + dgrad),
            36 * (fwd + dgrad + wgrad));
    };
    if (t8_fwd.lt_ref > 0) {
        est("cublaslt_ref", t8_fwd.lt_ref, t8_dgrad.lt_ref, t8_wgrad.lt_ref);
        est("cublaslt_tuned", t8_fwd.lt_tuned, t8_dgrad.lt_tuned, t8_wgrad.lt_tuned);
        est("cublaslt_best", t8_fwd.lt_best, t8_dgrad.lt_best, t8_wgrad.lt_best);
        if (!lt_only) {
            est("cutlass_bs_library", t8_fwd.bs, t8_dgrad.bs, t8_wgrad.bs);
            est("cutlass_plain", t8_fwd.plain, t8_dgrad.plain, t8_wgrad.plain);
            est("cutlass_best_variant", t8_fwd.best_cutlass, t8_dgrad.best_cutlass, t8_wgrad.best_cutlass);
        }
    }
    if (moe) {
        run_moe_section(reps, buf, s, true);
    }
    std::printf("done\n");
    return 0;
}
