// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// CPU checks of the fork's FP8 frozen-weight operands (fork ledger T34-T37). Built and run by
// fork/patches/tests/native/test_fp8_frozen_weights.py, which writes `fp8_frozen_upstream_cut.inc`: the upstream
// kernels this code must agree with, cut out of csrc/src (quant.cu, transpose_template.cuh, block_quant.cu,
// bnb_quant.cu) and wrapped in namespace upstream. Both the cut kernels and the fork's own kernels
// (surogate_fork/fp8_frozen_direct_kernels.cuh) run here as host C++: every (block, thread) of a launch in turn,
// with the CUDA built-ins below. The conversions are host models: BF16 round to nearest even, and an E4M3
// saturating round-to-nearest-even taken from an fp64 table of the 127 finite codes; with -DFORK_CUDA_HEADERS the
// program also links fp8_frozen_cvt_ref.cpp and compares that model with cuda_fp8.h's host conversion.
//
//   fp8_frozen_check            run every check; prints "ok <name>" or "FAIL <name>: <why>"; exit status = failures
//
// Checks:
//   policy_*        exhaustive over the facts and switches of fp8_frozen_policy.h: with every switch off nothing
//                   changes; the weight is not resolved only when an FP8 image exists and the recipe takes the FP8
//                   GEMM; an image source is chosen only where no cache image exists.
//   facts_*         forward_facts / dgrad_facts: exhaustive over the executor reads against the upstream
//                   conditions they restate (recipe entry, FP8 GEMM, frozen = not trainable).
//   recipe_dgrad_*  the recipe's shape test on a cached dgrad image (W^T when (K,N), else W transposed per call):
//                   every image the T35/T34/T37 call site passes yields W^T @ dout, square weights included.
//   plan_*          plan_tiers: budget respected, forward first, all-or-nothing limits, duplicates, determinism.
//   amax_*          T34: quantize-and-transpose with the amax equals quantize-then-transpose byte for byte, the
//                   scale is the same, power-of-two scales on and off.
//   direct_*        T37: the fork's direct (N,K) and (K,N) images equal upstream dequantize -> quantize (and
//                   -> quantize-and-transpose) byte for byte, scale included, for FP8 per-block (64/128/256) and
//                   NF4 with and without double quantization, through both the vectorized and the simple upstream
//                   kernels.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

// ---- CUDA host stubs -------------------------------------------------------------------------------------------
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __constant__
struct dim3 {
    unsigned int x = 1, y = 1, z = 1;
};
static dim3 blockIdx, threadIdx, blockDim, gridDim;
using std::isfinite;

struct uint2 {
    unsigned int x, y;
};

template <class T>
static inline T __ldg(const T* p) {
    return *p;
}
static inline int __clz(int x) {
    return x == 0 ? 32 : __builtin_clz(static_cast<unsigned>(x));
}

static inline float bf16_bits_to_float(std::uint16_t b) {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static inline std::uint16_t float_to_bf16_bits(float x) {  // __float2bfloat16: round to nearest even
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu)) return static_cast<std::uint16_t>((u >> 16) | 0x40);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}
struct nv_bfloat16 {
    std::uint16_t bits = 0;
    nv_bfloat16() = default;
    nv_bfloat16(float v)
        : bits(float_to_bf16_bits(v)) {
    }
    operator float() const {
        return bf16_bits_to_float(bits);
    }
};
struct nv_bfloat162 {
    nv_bfloat16 x, y;
};
static inline nv_bfloat16 __float2bfloat16(float v) {
    return nv_bfloat16(v);
}
static inline float __bfloat162float(nv_bfloat16 v) {
    return static_cast<float>(v);
}

struct __nv_fp8_e4m3 {
    unsigned char __x;
};
struct __nv_fp8_e5m2 {
    unsigned char __x;
};
enum __nv_fp8_interpretation_t {
    __NV_E4M3,
    __NV_E5M2
};
enum __nv_saturation_t {
    __NV_NOSAT,
    __NV_SATFINITE
};

// fp64 table of the finite non-negative E4M3 values (codes 0x00-0x7E).
static double g_e4m3[127];
static void init_e4m3() {
    for (int c = 0; c < 127; ++c) {
        const int e = (c >> 3) & 0xF, m = c & 7;
        g_e4m3[c] = e == 0 ? m * std::ldexp(1.0, -9) : (8 + m) * std::ldexp(1.0, e - 10);
    }
}
// Saturating round to nearest, ties to the even code, NaN -> 0x7F; the model of __nv_cvt_float_to_fp8(x,
// __NV_SATFINITE, __NV_E4M3).
static inline unsigned char e4m3_satfinite(float x) {
    if (std::isnan(x)) return 0x7F;
    const unsigned char sign = std::signbit(x) ? 0x80 : 0x00;
    const double a = std::fabs(static_cast<double>(x));
    if (a >= g_e4m3[126]) return sign | 0x7E;
    int hi = static_cast<int>(std::lower_bound(g_e4m3, g_e4m3 + 127, a) - g_e4m3);  // g[hi] >= a
    if (g_e4m3[hi] == a) return sign | static_cast<unsigned char>(hi);
    const int lo = hi - 1;
    const double dl = a - g_e4m3[lo], dh = g_e4m3[hi] - a;
    const int pick = dl < dh ? lo : (dh < dl ? hi : ((lo & 1) == 0 ? lo : hi));
    return sign | static_cast<unsigned char>(pick);
}
static inline unsigned char __nv_cvt_float_to_fp8(float x, __nv_saturation_t sat, __nv_fp8_interpretation_t interp) {
    if (sat != __NV_SATFINITE || interp != __NV_E4M3) {
        std::fprintf(stderr, "unexpected FP8 conversion mode\n");
        std::abort();
    }
    return e4m3_satfinite(x);
}
struct __half_raw {
    float value;  // exact: every E4M3 value is a half
};
static inline __half_raw __nv_cvt_fp8_to_halfraw(unsigned char code, __nv_fp8_interpretation_t) {
    const int e = (code >> 3) & 0xF, m = code & 7;
    float v = (e == 0xF && m == 7)
                  ? NAN
                  : static_cast<float>(e == 0 ? m * std::ldexp(1.0, -9) : (8 + m) * std::ldexp(1.0, e - 10));
    return {(code & 0x80) ? -v : v};
}
static inline float __half2float(__half_raw h) {
    return h.value;
}

// utils.h's FP8 traits (the cut quantizer reads them)
template <class T>
constexpr float fp8_max_v = 0.f;
template <>
constexpr float fp8_max_v<__nv_fp8_e4m3> = 448.f;
template <class T>
constexpr __nv_fp8_interpretation_t fp8_interpretation_v = __NV_E4M3;

// vec.cuh's GenericVector: element access, size, load, store
template <class T, std::size_t N>
struct GenericVector {
    T values[N];
    static constexpr const std::size_t size = N;
    T& operator[](int i) {
        return values[i];
    }
    const T& operator[](int i) const {
        return values[i];
    }
    static GenericVector load(const T* address) {
        GenericVector r;
        std::memcpy(r.values, address, sizeof r.values);
        return r;
    }
    void store(T* address) {
        std::memcpy(address, values, sizeof values);
    }
};

namespace upstream {
#include "fp8_frozen_upstream_cut.inc"
}  // namespace upstream

#include "surogate_fork/fp8_frozen_direct_kernels.cuh"
#include "surogate_fork/fp8_frozen_policy.h"

#if defined(FORK_CUDA_HEADERS)
unsigned char nvidia_e4m3_satfinite(float x);  // fp8_frozen_cvt_ref.cpp
#endif

namespace ff = surogate_fork::fp8_frozen;
namespace fk = surogate_fork::fp8_frozen::kernels;

namespace {

int g_failures = 0;

void check(const char* name, const std::function<std::string()>& body) {
    const std::string why = body();
    if (why.empty()) {
        std::printf("ok %s\n", name);
    } else {
        std::printf("FAIL %s: %s\n", name, why.c_str());
        ++g_failures;
    }
    std::fflush(stdout);
}

std::string fmt(const char* f, long a = 0, long b = 0, long c = 0) {
    char buf[256];
    std::snprintf(buf, sizeof buf, f, a, b, c);
    return buf;
}

// Every (block, thread) of a launch, x fastest.
template <class F>
void launch(dim3 grid, dim3 block, F&& body) {
    gridDim = grid;
    blockDim = block;
    for (unsigned by = 0; by < grid.y; ++by)
        for (unsigned bx = 0; bx < grid.x; ++bx)
            for (unsigned ty = 0; ty < block.y; ++ty)
                for (unsigned tx = 0; tx < block.x; ++tx) {
                    blockIdx = dim3{bx, by, 1};
                    threadIdx = dim3{tx, ty, 1};
                    body();
                }
}

// ---- policy ------------------------------------------------------------------------------------------------

ff::Switches switches_of(unsigned bits) {
    ff::Switches s;
    s.amax = bits & 1;
    s.tiers = bits & 2;
    s.resolve_skip = bits & 4;
    s.direct = bits & 8;
    return s;
}

std::string policy_forward() {
    long cases = 0;
    for (unsigned sw = 0; sw < 16; ++sw) {
        const ff::Switches s = switches_of(sw);
        for (unsigned fb = 0; fb < 128; ++fb, ++cases) {
            ff::ForwardFacts f;
            f.fp8_gemm = fb & 1;
            f.frozen = fb & 2;
            f.external = fb & 4;
            f.bf16_rank2 = fb & 8;
            f.cache_hit = fb & 16;
            f.entry_ready = fb & 32;
            f.direct_ready = fb & 64;
            const ff::Decision d = ff::decide_forward(f, s);
            const bool changed = d.skip_resolve || d.prepare || d.source != ff::Source::None;
            if ((sw & ~2u) == 0 && changed) return fmt("switches %ld facts %ld: changed with T34/T36/T37 off", sw, fb);
            if (changed && !(f.fp8_gemm && f.frozen && f.bf16_rank2))
                return fmt("switches %ld facts %ld: acts outside the FP8 GEMM of a frozen BF16 weight", sw, fb);
            if (d.skip_resolve) {
                const bool image = f.cache_hit || (d.source == ff::Source::Direct && f.entry_ready && f.direct_ready);
                if (!image || !f.external) return fmt("switches %ld facts %ld: skip without an image", sw, fb);
                if (f.cache_hit && !s.resolve_skip)
                    return fmt("switches %ld facts %ld: cache skip with T36 off", sw, fb);
            }
            if (d.source != ff::Source::None && f.cache_hit)
                return fmt("switches %ld facts %ld: an image source beside the cache", sw, fb);
            if (d.source == ff::Source::Direct && !(s.direct && f.external && f.direct_ready))
                return fmt("switches %ld facts %ld: direct without validation", sw, fb);
            if (d.source == ff::Source::Amax && (!s.amax || d.skip_resolve))
                return fmt("switches %ld facts %ld: amax image without T34 or without the weight", sw, fb);
            if (d.prepare && (f.entry_ready || d.skip_resolve || f.cache_hit))
                return fmt("switches %ld facts %ld: prepare where it is not first touch", sw, fb);
        }
    }
    return cases == 16 * 128 ? "" : "case count";
}

std::string policy_dgrad() {
    for (unsigned sw = 0; sw < 16; ++sw) {
        const ff::Switches s = switches_of(sw);
        for (unsigned fb = 0; fb < 1024; ++fb) {
            ff::DgradFacts f;
            f.fp8_gemm = fb & 1;
            f.frozen = fb & 2;
            f.external = fb & 4;
            f.bf16_rank2 = fb & 8;
            f.aligned8 = fb & 16;
            f.cache_t_hit = fb & 32;
            f.cache_hit = fb & 64;
            f.entry_ready = fb & 128;
            f.direct_t_ready = fb & 256;
            f.square = fb & 512;
            const ff::Decision d = ff::decide_dgrad(f, s);
            const bool changed = d.skip_resolve || d.prepare || d.source != ff::Source::None;
            if ((sw & ~2u) == 0 && changed) return fmt("switches %ld facts %ld: changed with T34/T36/T37 off", sw, fb);
            if (changed && !(f.fp8_gemm && f.frozen && f.bf16_rank2))
                return fmt("switches %ld facts %ld: acts outside the FP8 dgrad of a frozen BF16 weight", sw, fb);
            // a square weight's forward image is not a dgrad image (forward_image_serves_dgrad)
            const bool cache_image = f.cache_t_hit || (s.tiers && f.cache_hit && !f.square);
            if (d.skip_resolve) {
                const bool image = cache_image || (d.source == ff::Source::Direct && f.direct_t_ready && f.entry_ready);
                if (!image || !f.external) return fmt("switches %ld facts %ld: skip without an image", sw, fb);
                if (cache_image && !s.resolve_skip)
                    return fmt("switches %ld facts %ld: cache skip with T36 off", sw, fb);
            }
            if (d.source != ff::Source::None && cache_image)
                return fmt("switches %ld facts %ld: an image source beside a cached image", sw, fb);
            if (d.source != ff::Source::None && !f.aligned8)
                return fmt("switches %ld facts %ld: transposed image of an unaligned weight", sw, fb);
            if (d.source == ff::Source::Direct && !(s.direct && f.external && f.direct_t_ready))
                return fmt("switches %ld facts %ld: direct without validation", sw, fb);
            if (d.source == ff::Source::Amax && (!s.amax || d.skip_resolve))
                return fmt("switches %ld facts %ld: amax image without T34 or without the weight", sw, fb);
            if (!s.amax && !s.direct && (d.prepare || d.source != ff::Source::None))
                return fmt("switches %ld facts %ld: store used with T34 and T37 off", sw, fb);
        }
    }
    return "";
}

std::string policy_after_prepare() {
    for (unsigned sw = 0; sw < 16; ++sw) {
        const ff::Switches s = switches_of(sw);
        for (int ok = 0; ok < 2; ++ok) {
            const ff::Source src = ff::source_after_prepare(s, ok);
            if (src == ff::Source::Direct && !(s.direct && ok)) return "direct without a validated image";
            if (src == ff::Source::Amax && !s.amax) return "amax without T34";
            if (src == ff::Source::None && (s.amax || (s.direct && ok))) return "no source where one exists";
        }
    }
    return "";
}

// ---- facts ------------------------------------------------------------------------------------------------
// forward_facts / dgrad_facts against the upstream conditions they restate, written out here independently.

std::vector<ff::WeightShape> shapes_for_facts() {
    std::vector<ff::WeightShape> out;
    const long dims[][2] = {{4096, 4096}, {6144, 4096}, {4096, 12288}, {12, 16}, {16, 12}, {0, 8}, {8, 0}};
    for (int dtype = 0; dtype < 3; ++dtype)  // BF16, FP32, other
        for (int rank = 1; rank <= 3; ++rank)
            for (const auto& d : dims) {
                ff::WeightShape w;
                w.bf16 = dtype == 0;
                w.fp32 = dtype == 1;
                w.rank = rank;
                w.rows = d[0];
                w.cols = rank >= 2 ? d[1] : 0;
                out.push_back(w);
            }
    return out;
}

std::string facts_forward() {
    const auto shapes = shapes_for_facts();
    long cases = 0;
    for (const auto& w : shapes)
        for (unsigned b = 0; b < (1u << 9); ++b, ++cases) {
            ff::ForwardInputs in;
            in.allow_fp8 = b & 1;
            in.op_fp8_eligible = b & 2;
            in.matmul_fp8_forward_eligible = b & 4;
            in.inp_quant_data = b & 8;
            in.trainable = b & 16;
            in.external = b & 32;
            in.cache_hit = b & 64;
            in.entry = b & 128;
            in.direct_ok = b & 256;
            in.weight = w;
            const ff::ForwardFacts f = ff::forward_facts(in);
            // FP8HybridRecipe::forward_matmul: allow_fp8 && descriptor_allows_fp8 && ..._matmul_fp8_forward, and
            // the E4M3 input buffer; a trainable weight is never frozen.
            const bool gemm = in.allow_fp8 && in.op_fp8_eligible && in.matmul_fp8_forward_eligible && in.inp_quant_data;
            const bool rank2 = w.bf16 && w.rank == 2 && w.rows > 0 && w.cols > 0;
            if (f.fp8_gemm != gemm) return fmt("inputs %ld: fp8_gemm", b);
            if (f.frozen == in.trainable) return fmt("inputs %ld: frozen must be !trainable", b);
            if (f.external != in.external || f.cache_hit != in.cache_hit) return fmt("inputs %ld: copied facts", b);
            if (f.bf16_rank2 != rank2) return fmt("inputs %ld rank %ld rows %ld: bf16_rank2", b, w.rank, w.rows);
            if (f.entry_ready != in.entry || f.direct_ready != (in.entry && in.direct_ok))
                return fmt("inputs %ld: store facts", b);
        }
    return cases == long(shapes.size()) << 9 ? "" : "case count";
}

std::string facts_dgrad() {
    const auto shapes = shapes_for_facts();
    long cases = 0;
    for (const auto& w : shapes)
        for (unsigned b = 0; b < (1u << 19); ++b, ++cases) {
            ff::DgradInputs in;
            in.mode_nt = b & 1;
            in.dout_fp32 = b & 2;
            in.a_fp32 = b & 4;
            in.has_recipe = b & 8;
            in.a_rows_bt = b & 16;
            in.allow_quant = b & 32;
            in.disable_qkv = b & 64;
            in.fp8_bwd = b & 128;
            in.has_matmul_op = b & 256;
            in.op_fp8_eligible = b & 512;
            in.matmul_fp8_backward_eligible = b & 1024;
            in.grad_buffer_data = b & 2048;
            in.skip_weight_grad = b & 4096;
            in.trainable = b & 8192;
            in.external = b & 16384;
            in.cache_t_hit = b & 32768;
            in.cache_hit = b & 65536;
            in.entry = b & 131072;
            in.direct_t_ok = b & 262144;
            in.weight = w;
            const ff::DgradFacts f = ff::dgrad_facts(in);
            // dispatch_matmul_backward: the FP32 router branch runs first when
            //   mode == NT && d_out.DType == FP32 && (a.DType != FP32 || b.DType != FP32);
            // the recipe is entered when !used_recipe && mRecipe && mode == NT && a.Sizes[0] == mB * mT &&
            //   allow_quant && !disable_qkv_recipe_bwd;
            // ctx.allow_fp8 = allow_quant && uses_fp8_hybrid_backward(), cleared without a matmul op's E5M2 buffer;
            // the recipe's FP8 dgrad needs both descriptor predicates.
            const bool router = in.mode_nt && in.dout_fp32 && (!in.a_fp32 || !w.fp32);
            const bool enters =
                !router && in.has_recipe && in.mode_nt && in.a_rows_bt && in.allow_quant && !in.disable_qkv;
            const bool allow_fp8 = in.allow_quant && in.fp8_bwd && in.has_matmul_op && in.grad_buffer_data;
            const bool gemm = enters && allow_fp8 && in.op_fp8_eligible && in.matmul_fp8_backward_eligible;
            const bool rank2 = w.bf16 && w.rank == 2 && w.rows > 0 && w.cols > 0;
            if (f.fp8_gemm != gemm) return fmt("inputs %ld: fp8_gemm", b);
            // a weight is frozen in the dgrad only when its gradient is skipped AND it is not trainable
            if (f.frozen != (in.skip_weight_grad && !in.trainable)) return fmt("inputs %ld: frozen", b);
            if (f.external != in.external) return fmt("inputs %ld: external", b);
            if (f.bf16_rank2 != rank2) return fmt("inputs %ld: bf16_rank2", b);
            if (f.aligned8 != (rank2 && w.rows % 8 == 0 && w.cols % 8 == 0)) return fmt("inputs %ld: aligned8", b);
            if (f.square != (w.rows == w.cols)) return fmt("inputs %ld: square", b);
            if (f.cache_t_hit != in.cache_t_hit || f.cache_hit != in.cache_hit) return fmt("inputs %ld: caches", b);
            if (f.entry_ready != in.entry || f.direct_t_ready != (in.entry && in.direct_t_ok))
                return fmt("inputs %ld: store facts", b);
        }
    return cases == long(shapes.size()) << 19 ? "" : "case count";
}

// ---- the recipe's reading of a cached dgrad image -------------------------------------------------------------
// FP8HybridRecipe::backward_matmul, steps 2 and 3 (the Python test pins the lines): with N = C_out = weight rows and
// K = C_in = weight cols, a cached E4M3 image of shape (K, N) is used as W^T without a transpose, checked first;
// else one of shape (N, K) is used as W and transposed per call; else the BF16 weight is quantized on the fly.

enum class RecipeUse {
    AsTransposed,
    TransposePerCall,
    OnTheFly
};

RecipeUse recipe_dgrad_use(long img_rows, long img_cols, long N, long K) {
    const bool cached_is_transposed = img_rows == K && img_cols == N;
    if (cached_is_transposed) return RecipeUse::AsTransposed;
    if (img_rows == N && img_cols == K) return RecipeUse::TransposePerCall;
    return RecipeUse::OnTheFly;
}

/// The dgrad image matmul.cpp's dispatch_matmul_backward hands the recipe for a frozen weight: the W^T cache, else
/// (T35) the forward cache where forward_image_serves_dgrad allows it, else a fork W^T image (T34/T37) or none.
/// Returns whether the recipe computes with W^T; `used` tells whether an image was passed at all.
bool dgrad_correct(long N, long K, bool cache_t, bool cache_fwd, bool tiers, bool fork_wt, bool& used) {
    used = true;
    if (cache_t) return recipe_dgrad_use(K, N, N, K) == RecipeUse::AsTransposed;
    if (tiers && cache_fwd && ff::forward_image_serves_dgrad(N, K))
        return recipe_dgrad_use(N, K, N, K) == RecipeUse::TransposePerCall;
    if (fork_wt) return recipe_dgrad_use(K, N, N, K) == RecipeUse::AsTransposed;
    used = false;
    return true;  // on the fly from the BF16 weight
}

std::string recipe_dgrad_layout() {
    // the model reproduces the hazard: a square forward image is read as W^T
    if (recipe_dgrad_use(4096, 4096, 4096, 4096) != RecipeUse::AsTransposed) return "model: square (N,K) image";
    if (ff::forward_image_serves_dgrad(4096, 4096)) return "a square forward image reaches the dgrad";
    const long shapes[][2] = {{4096, 4096}, {6144, 4096}, {24576, 4096}, {4096, 12288}, {8, 8}, {16, 8}, {8, 16}};
    for (const auto& s : shapes) {
        const long N = s[0], K = s[1];
        for (unsigned bits = 0; bits < 16; ++bits) {
            bool used = false;
            if (!dgrad_correct(N, K, bits & 1, bits & 2, bits & 4, bits & 8, used))
                return fmt("weight %ldx%ld sources %ld: the recipe would not compute W^T @ dout", N, K, bits);
        }
        // the decision agrees with the call site: with T35 and only a forward image, T36 may skip the resolve
        // only when the call site will pass that image
        for (unsigned sw = 0; sw < 16; ++sw) {
            const ff::Switches sws = switches_of(sw);
            ff::DgradFacts f;
            f.fp8_gemm = f.frozen = f.external = f.bf16_rank2 = f.aligned8 = true;
            f.cache_hit = true;
            f.square = N == K;
            const ff::Decision d = ff::decide_dgrad(f, sws);
            const bool passes = sws.tiers && ff::forward_image_serves_dgrad(N, K);
            if (d.skip_resolve && !passes && d.source == ff::Source::None)
                return fmt("weight %ldx%ld switches %ld: resolve skipped, no image passed", N, K, sw);
            if (passes && d.source != ff::Source::None) return fmt("weight %ldx%ld: source beside a cache", N, K);
        }
    }
    // the 8B plan of the docs at 10 GiB: o_proj (square) mostly gets no W^T image; its dgrad must still be right
    std::vector<ff::CacheCandidate> f8;
    struct W {
        const char* n;
        long r, c;
    };
    const W ws[] = {{"qkv_weight", 6144, 4096},
                    {"out_weight", 4096, 4096},
                    {"mlp_up_weight", 24576, 4096},
                    {"mlp_down_weight", 4096, 12288}};
    for (int l = 0; l < 36; ++l)
        for (const W& w : ws)
            f8.push_back({"blocks[" + std::to_string(l) + "]." + w.n, std::size_t(w.r * w.c) + 32});
    const auto plan = ff::plan_tiers(f8, f8, std::size_t{10} << 30);
    long square_without_wt = 0;
    for (int l = 0; l < 36; ++l)
        for (const W& w : ws) {
            const std::string name = "blocks[" + std::to_string(l) + "]." + w.n;
            const bool ct = plan.caches_transposed(name), cf = plan.caches_forward(name);
            if (w.r == w.c && !ct && cf) ++square_without_wt;
            for (int fork_wt = 0; fork_wt < 2; ++fork_wt) {
                bool used = false;
                if (!dgrad_correct(w.r, w.c, ct, cf, true, fork_wt, used)) return "8B: wrong dgrad operand for " + name;
            }
        }
    std::printf("info recipe_dgrad_layout: 8B at 10 GiB, %ld square weights with only a forward image take the "
                "dgrad's other sources\n",
                square_without_wt);
    return square_without_wt > 0 ? "" : "8B: the case under test did not occur";
}

// ---- plan --------------------------------------------------------------------------------------------------

std::string plan_checks() {
    using C = ff::CacheCandidate;
    const std::vector<C> fwd = {{"a", 100}, {"b", 60}, {"c", 60}, {"d", 10}, {"b", 60}};
    const std::vector<C> bwd = {{"a", 100}, {"b", 60}, {"c", 60}, {"d", 10}};
    const std::size_t sum = 230;
    {
        auto p = ff::plan_tiers(fwd, bwd, 0);
        if (!p.empty()) return "budget 0 cached something";
    }
    {
        auto p = ff::plan_tiers(fwd, bwd, 2 * sum);
        if (p.forward.size() != 4 || p.transposed.size() != 4 || p.forward_bytes != sum || p.transposed_bytes != sum)
            return "full budget did not cache everything";
        if (p.forward_candidates_bytes != sum) return "duplicate candidate counted twice";
    }
    {
        auto p = ff::plan_tiers(fwd, bwd, sum);
        if (p.forward_bytes != sum || !p.transposed.empty()) return "forward images must come first";
    }
    for (std::size_t budget = 0; budget <= 2 * sum + 5; ++budget) {
        auto p = ff::plan_tiers(fwd, bwd, budget);
        auto q = ff::plan_tiers(fwd, bwd, budget);
        if (p.forward != q.forward || p.transposed != q.transposed) return "not deterministic";
        if (p.forward_bytes + p.transposed_bytes > budget) return fmt("budget %ld exceeded", budget);
        // greedy, largest first: an unchosen forward image did not fit in what was left when its turn came
        std::size_t left = budget;
        for (const C& c : std::vector<C>{{"a", 100}, {"b", 60}, {"c", 60}, {"d", 10}}) {
            const bool fits = c.bytes <= left;
            if (fits != p.caches_forward(c.name)) return fmt("budget %ld: forward order", budget);
            if (fits) left -= c.bytes;
        }
        // the W^T images fill what the forward images left, in the same order
        for (const C& c : std::vector<C>{{"a", 100}, {"b", 60}, {"c", 60}, {"d", 10}}) {
            const bool fits = c.bytes <= left;
            if (fits != p.caches_transposed(c.name)) return fmt("budget %ld: W^T order", budget);
            if (fits) left -= c.bytes;
        }
    }
    // the 8B example of the docs: Qwen3-8B, 36 layers, qkv 6144x4096, out 4096x4096, up(gate+up) 24576x4096,
    // down 4096x12288; FP8 image = rows x cols bytes + 32 bytes of stats
    std::vector<C> f8;
    for (int l = 0; l < 36; ++l) {
        const std::string p = "blocks[" + std::to_string(l) + "].";
        f8.push_back({p + "qkv_weight", 6144ul * 4096 + 32});
        f8.push_back({p + "out_weight", 4096ul * 4096 + 32});
        f8.push_back({p + "mlp_up_weight", 24576ul * 4096 + 32});
        f8.push_back({p + "mlp_down_weight", 4096ul * 12288 + 32});
    }
    std::size_t total = 0;
    for (const auto& c : f8)
        total += c.bytes;
    const auto p = ff::plan_tiers(f8, f8, std::size_t{10} << 30);
    if (p.forward_bytes != total) return "8B: 10 GiB does not hold the 6.5 GiB forward images";
    if (p.forward_bytes + p.transposed_bytes > (std::size_t{10} << 30)) return "8B: budget";
    std::printf("info plan_8b: forward images %zu MiB of %zu MiB, W^T %zu MiB, at a 10 GiB budget\n",
                p.forward_bytes >> 20,
                total >> 20,
                p.transposed_bytes >> 20);
    if (ff::tier_budget(std::size_t{20} << 30, std::size_t{32} << 30) !=
        (std::size_t{20} << 30) - (std::size_t{32} << 30) / 10)
        return "tier_budget margin";
    if (ff::tier_budget(std::size_t{1} << 30, std::size_t{32} << 30) != 0) return "tier_budget below the margin";
    return "";
}

// ---- images ------------------------------------------------------------------------------------------------

struct Image {
    std::vector<unsigned char> bytes;
    float inv_scale = 0.f;
};

float host_amax(const std::vector<nv_bfloat16>& w) {
    float m = 0.f;  // reduce_abs_max_kernel: fmaxf over fabsf((float)x), starting at 0
    for (auto v : w)
        m = fmaxf(m, fabsf(static_cast<float>(v)));
    return m;
}

Image upstream_quantize(const std::vector<nv_bfloat16>& w, float amax, bool pow2) {
    Image img;
    img.bytes.assign(w.size(), 0xAA);
    std::vector<__nv_fp8_e4m3> out(w.size());
    const long n = static_cast<long>(w.size());
    launch(dim3{3, 1, 1}, dim3{5, 1, 1}, [&] {
        upstream::quantize_with_abs_max_kernel<__nv_fp8_e4m3, nv_bfloat16>(out.data(),
                                                                           &img.inv_scale,
                                                                           w.data(),
                                                                           &amax,
                                                                           n,
                                                                           pow2);
    });
    for (std::size_t i = 0; i < out.size(); ++i)
        img.bytes[i] = out[i].__x;
    return img;
}

Image upstream_quantize_transposed(const std::vector<nv_bfloat16>& w, int rows, int cols, float amax, bool pow2) {
    Image img;
    std::vector<__nv_fp8_e4m3> out(w.size(), __nv_fp8_e4m3{0xAA});
    const dim3 block{8, 8, 1};
    const dim3 grid{static_cast<unsigned>((rows + 63) / 64), static_cast<unsigned>((cols + 63) / 64), 1};
    launch(grid, block, [&] {
        upstream::quantize_and_transpose_with_abs_max_kernel<8, nv_bfloat16>(out.data(),
                                                                             &img.inv_scale,
                                                                             w.data(),
                                                                             &amax,
                                                                             rows,
                                                                             cols,
                                                                             pow2);
    });
    img.bytes.resize(out.size());
    for (std::size_t i = 0; i < out.size(); ++i)
        img.bytes[i] = out[i].__x;
    return img;
}

template <class Src>
Image fork_direct(const Src& src, int rows, int cols, float amax, bool transposed, bool pow2) {
    Image img;
    img.bytes.assign(static_cast<std::size_t>(rows) * cols, 0xAA);
    if (transposed) {
        const dim3 grid{static_cast<unsigned>((rows + 63) / 64), static_cast<unsigned>((cols + 63) / 64), 1};
        launch(grid, dim3{8, 8, 1}, [&] {
            fk::direct_transposed_kernel(img.bytes.data(), &img.inv_scale, src, &amax, rows, cols, pow2);
        });
    } else {
        launch(dim3{2, 1, 1}, dim3{7, 1, 1}, [&] {
            fk::direct_rowmajor_kernel(img.bytes.data(), &img.inv_scale, src, &amax, rows, cols, pow2);
        });
    }
    return img;
}

std::string compare(const Image& a, const Image& b, const char* what) {
    if (a.bytes.size() != b.bytes.size()) return std::string(what) + ": sizes differ";
    long diff = 0, first = -1;
    for (std::size_t i = 0; i < a.bytes.size(); ++i) {
        if (a.bytes[i] != b.bytes[i]) {
            if (first < 0) first = static_cast<long>(i);
            ++diff;
        }
    }
    if (diff) return std::string(what) + fmt(": %ld bytes differ, first at %ld", diff, first);
    if (std::memcmp(&a.inv_scale, &b.inv_scale, 4) != 0) return std::string(what) + ": scale differs";
    return "";
}

std::vector<unsigned char> transpose_bytes(const std::vector<unsigned char>& w, int rows, int cols) {
    std::vector<unsigned char> t(w.size());
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            t[static_cast<std::size_t>(c) * rows + r] = w[static_cast<std::size_t>(r) * cols + c];
    return t;
}

// A BF16 weight with spread magnitudes, a zero row and a few exact ties.
std::vector<nv_bfloat16> random_weight(int rows, int cols, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> g(0.f, 1.f);
    std::uniform_real_distribution<float> e(-8.f, 4.f);
    std::vector<nv_bfloat16> w(static_cast<std::size_t>(rows) * cols);
    for (std::size_t i = 0; i < w.size(); ++i)
        w[i] = nv_bfloat16(g(rng) * std::exp2(e(rng)));
    for (int c = 0; c < cols; ++c)
        w[static_cast<std::size_t>(c)] = nv_bfloat16(0.f);
    return w;
}

std::string amax_checks() {
    const int shapes[][2] = {{8, 8}, {64, 136}, {136, 200}, {264, 72}};
    for (auto& sh : shapes) {
        for (int pow2 = 0; pow2 < 2; ++pow2) {
            const auto w = random_weight(sh[0], sh[1], 7u + static_cast<unsigned>(sh[0] * 3 + sh[1]));
            const float amax = host_amax(w);
            const Image nk = upstream_quantize(w, amax, pow2);
            Image tp;
            tp.bytes = transpose_bytes(nk.bytes, sh[0], sh[1]);  // the recipe's transpose() of the (N,K) image
            tp.inv_scale = nk.inv_scale;                         // and its D2D scale copy
            const Image fused = upstream_quantize_transposed(w, sh[0], sh[1], amax, pow2);
            const std::string why = compare(fused, tp, "fused vs quantize+transpose");
            if (!why.empty()) return why + fmt(" (%ldx%ld pow2 %ld)", sh[0], sh[1], pow2);
        }
    }
    return "";
}

// ---- storage formats ---------------------------------------------------------------------------------------

struct Fp8Block {
    int rows, cols, block;
    std::vector<__nv_fp8_e4m3> q;
    std::vector<float> scales;
    int scale_cols() const {
        return (cols + block - 1) / block;
    }
};

Fp8Block make_fp8_block(int rows, int cols, int block, unsigned seed) {
    std::mt19937 rng(seed);
    Fp8Block s{rows, cols, block, {}, {}};
    s.q.resize(static_cast<std::size_t>(rows) * cols);
    for (auto& v : s.q) {
        unsigned char c = static_cast<unsigned char>(rng() & 0xFF);
        if ((c & 0x7F) == 0x7F) c ^= 0x01;  // no NaN codes
        v.__x = c;
    }
    const int nb = ((rows + block - 1) / block) * s.scale_cols();
    std::uniform_real_distribution<float> e(-12.f, 2.f);
    for (int i = 0; i < nb; ++i)
        s.scales.push_back(std::exp2(e(rng)) * (1.f + (rng() % 7) / 8.f));
    return s;
}

std::vector<nv_bfloat16> upstream_dequant_fp8(const Fp8Block& s) {
    std::vector<nv_bfloat16> out(s.q.size());
    auto run = [&](auto kernel) {
        launch(dim3{3, 1, 1}, dim3{4, 1, 1}, [&] {
            kernel(out.data(), s.q.data(), s.scales.data(), s.rows, s.cols, s.scale_cols());
        });
    };
    if (s.block == 64)
        run(upstream::dequantize_per_block_vec_kernel<64>);
    else if (s.block == 128)
        run(upstream::dequantize_per_block_vec_kernel<128>);
    else
        run(upstream::dequantize_per_block_vec_kernel<256>);
    return out;
}

struct Nf4 {
    int rows, cols, block, group;
    bool dq;
    std::vector<unsigned char> packed;  // padded to 4-byte words (the vectorized kernel reads whole words)
    std::vector<float> absmax;          // single quantization
    std::vector<unsigned char> qabs;    // double quantization
    std::vector<float> gscale, goffset;
    long n() const {
        return static_cast<long>(rows) * cols;
    }
};

Nf4 make_nf4(int rows, int cols, int block, bool dq, int group, unsigned seed) {
    std::mt19937 rng(seed);
    Nf4 s{rows, cols, block, group, dq, {}, {}, {}, {}, {}};
    const long n = s.n();
    s.packed.resize(static_cast<std::size_t>(((n + 1) / 2 + 3) / 4 * 4 + 4));
    for (auto& b : s.packed)
        b = static_cast<unsigned char>(rng() & 0xFF);
    const long nb = (n + block - 1) / block;
    std::uniform_real_distribution<float> e(-10.f, 1.f);
    if (!dq) {
        for (long i = 0; i < nb; ++i)
            s.absmax.push_back(std::exp2(e(rng)));
    } else {
        for (long i = 0; i < nb; ++i)
            s.qabs.push_back(static_cast<unsigned char>(rng() & 0xFF));
        const long ng = (nb + group - 1) / group;
        for (long g = 0; g < ng; ++g) {
            s.gscale.push_back(std::exp2(e(rng)) / 127.f);
            s.goffset.push_back(std::exp2(e(rng)) * 1.5f);
        }
    }
    return s;
}

std::vector<nv_bfloat16> upstream_dequant_nf4(const Nf4& s, bool vectorized) {
    const long n = s.n();
    std::vector<nv_bfloat16> out(static_cast<std::size_t>(n + 8));
    const int shift = 31 - __builtin_clz(static_cast<unsigned>(s.block));
    if (vectorized) {
        const long threads = (n + 7) / 8;
        launch(dim3{static_cast<unsigned>((threads + 31) / 32), 1, 1}, dim3{32, 1, 1}, [&] {
            auto* o = reinterpret_cast<nv_bfloat162*>(out.data());
            auto* in = reinterpret_cast<const std::uint32_t*>(s.packed.data());
            if (s.dq) {
                upstream::kDequantizeBnBNF4DoubleVectorized(o,
                                                            in,
                                                            s.qabs.data(),
                                                            s.gscale.data(),
                                                            s.goffset.data(),
                                                            shift,
                                                            s.group,
                                                            n);
            } else {
                upstream::kDequantizeBnBNF4Vectorized(o, in, s.absmax.data(), shift, n);
            }
        });
    } else {
        const long threads = (n + 1) / 2;
        launch(dim3{static_cast<unsigned>((threads + 31) / 32), 1, 1}, dim3{32, 1, 1}, [&] {
            if (s.dq) {
                upstream::kDequantizeBnBNF4DoubleSimple(out.data(),
                                                        s.packed.data(),
                                                        s.qabs.data(),
                                                        s.gscale.data(),
                                                        s.goffset.data(),
                                                        s.block,
                                                        s.group,
                                                        n);
            } else {
                upstream::kDequantizeBnBNF4Simple(out.data(), s.packed.data(), s.absmax.data(), s.block, n);
            }
        });
    }
    out.resize(static_cast<std::size_t>(n));
    return out;
}

template <class Src>
std::string direct_case(const Src& src, const std::vector<nv_bfloat16>& bf16, int rows, int cols, const char* what) {
    const float amax = host_amax(bf16);
    for (int pow2 = 0; pow2 < 2; ++pow2) {
        std::string why =
            compare(fork_direct(src, rows, cols, amax, false, pow2), upstream_quantize(bf16, amax, pow2), "(N,K)");
        if (!why.empty()) return std::string(what) + " " + why + fmt(" pow2 %ld", pow2);
        if (rows % 8 == 0 && cols % 8 == 0) {
            why = compare(fork_direct(src, rows, cols, amax, true, pow2),
                          upstream_quantize_transposed(bf16, rows, cols, amax, pow2),
                          "(K,N)");
            if (!why.empty()) return std::string(what) + " " + why + fmt(" pow2 %ld", pow2);
        }
    }
    return "";
}

std::string direct_fp8_block() {
    const int shapes[][3] = {{136, 200, 64}, {136, 200, 128}, {264, 520, 256}, {8, 8, 128}, {7, 13, 64}};
    for (auto& sh : shapes) {
        const Fp8Block s = make_fp8_block(sh[0], sh[1], sh[2], 11u + static_cast<unsigned>(sh[0] + sh[1] + sh[2]));
        const auto bf16 = upstream_dequant_fp8(s);
        fk::Fp8BlockSource src{s.q.data(), s.scales.data(), s.cols, s.scale_cols(), s.block};
        const std::string why = direct_case(src, bf16, s.rows, s.cols, "fp8 block");
        if (!why.empty()) return why + fmt(" (%ldx%ld block %ld)", sh[0], sh[1], sh[2]);
    }
    return "";
}

std::string direct_nf4(bool dq) {
    const int shapes[][3] = {{136, 200, 64}, {64, 136, 128}, {7, 13, 64}, {16, 40, 256}};
    for (auto& sh : shapes) {
        const Nf4 s = make_nf4(sh[0], sh[1], sh[2], dq, 4, 23u + static_cast<unsigned>(sh[0] * sh[1] + sh[2]));
        const int shift = 31 - __builtin_clz(static_cast<unsigned>(s.block));
        for (int vec = 0; vec < 2; ++vec) {
            const auto bf16 = upstream_dequant_nf4(s, vec);
            std::string why;
            if (dq) {
                fk::Nf4DoubleSource src{s.packed.data(),
                                        s.qabs.data(),
                                        s.gscale.data(),
                                        s.goffset.data(),
                                        shift,
                                        s.group};
                why = direct_case(src, bf16, s.rows, s.cols, vec ? "nf4 double (vectorized)" : "nf4 double (simple)");
            } else {
                fk::Nf4Source src{s.packed.data(), s.absmax.data(), shift};
                why = direct_case(src, bf16, s.rows, s.cols, vec ? "nf4 (vectorized)" : "nf4 (simple)");
            }
            if (!why.empty()) return why + fmt(" (%ldx%ld block %ld)", sh[0], sh[1], sh[2]);
        }
    }
    return "";
}

std::string e4m3_model() {
    // the model against its own definition: monotone, exact on every code, saturating, ties to even
    for (int c = 0; c < 127; ++c) {
        if (e4m3_satfinite(static_cast<float>(g_e4m3[c])) != c) return fmt("code %ld not exact", c);
        if (e4m3_satfinite(-static_cast<float>(g_e4m3[c])) != (0x80 | c)) return fmt("code -%ld not exact", c);
    }
    if (e4m3_satfinite(1e9f) != 0x7E || e4m3_satfinite(INFINITY) != 0x7E || e4m3_satfinite(-INFINITY) != 0xFE)
        return "saturation";
    if (e4m3_satfinite(NAN) != 0x7F) return "NaN";
    if (e4m3_satfinite(1.0625f) != 0x38) return "tie 1.0625 -> 1.0 (even)";
    if (e4m3_satfinite(1.1875f) != 0x3A) return "tie 1.1875 -> 1.25 (even)";
#if defined(FORK_CUDA_HEADERS)
    // and against cuda_fp8.h's host conversion on every float with |x| in [2^-12, 2^10] (and their negatives)
    std::uint32_t lo, hi;
    float flo = std::ldexp(1.f, -12), fhi = std::ldexp(1.f, 10);
    std::memcpy(&lo, &flo, 4);
    std::memcpy(&hi, &fhi, 4);
    for (std::uint32_t u = lo; u <= hi; u += 3) {
        float x;
        std::memcpy(&x, &u, 4);
        if (e4m3_satfinite(x) != nvidia_e4m3_satfinite(x) || e4m3_satfinite(-x) != nvidia_e4m3_satfinite(-x))
            return fmt("differs from cuda_fp8.h at bits 0x%lx", static_cast<long>(u));
    }
#endif
    return "";
}

}  // namespace

int main() {
    init_e4m3();
    check("e4m3_model", e4m3_model);
    check("policy_forward", policy_forward);
    check("policy_dgrad", policy_dgrad);
    check("policy_after_prepare", policy_after_prepare);
    check("facts_forward", facts_forward);
    check("facts_dgrad", facts_dgrad);
    check("recipe_dgrad_layout", recipe_dgrad_layout);
    check("plan_tiers", plan_checks);
    check("amax_fused_transpose", amax_checks);
    check("direct_fp8_block", direct_fp8_block);
    check("direct_nf4", [] { return direct_nf4(false); });
    check("direct_nf4_double", [] { return direct_nf4(true); });
    return g_failures;
}
