// Fork ledger T115: the integer-grid dQ backward of FlashAttention-2 varlen on a GPU (integration-tests).
//
// [flash-intgrid] (runs with the suite):
//   - two runs give the same dQKV bits; a document gives the same dQKV bits alone and packed behind another;
//   - dK and dV (and the GQA-reduced K/V slots) equal the deterministic split path's bit for bit: the main
//     kernel's dK/dV code and the dot_do_o kernel are FA2's, unchanged;
//   - dQ against an fp64 reference of the same bf16 inputs is as close as the split path's dQ.
// [.flash-intgrid-bench] (hidden; fork/card/experiments.toml T115-bench runs it): the roadmap's packed row
//   cu_seqlens = {0, 24576, 32768}, Hq 16 and 32 (Hkv 8, Hs 128), the split path (upstream's default), the fp32
//   atomic path and the integer grid, each with the memsets its backend issues, timed with CUDA events.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "runtime/attention/attention_backend.h"
#include "runtime/attention/attention_kernels.h"
#include "surogate_fork/flash_intgrid_api.h"

namespace {

namespace fi = surogate_fork::flash_intgrid;

void ok(cudaError_t s) {
    REQUIRE(s == cudaSuccess);
}

struct Buf {
    void* p = nullptr;
    std::size_t n = 0;
    explicit Buf(std::size_t bytes) : n(bytes) {
        ok(cudaMalloc(&p, bytes));
        ok(cudaMemset(p, 0, bytes));
    }
    ~Buf() { cudaFree(p); }
    template <class T>
    T* as() const { return static_cast<T*>(p); }
};

struct Geometry {
    std::vector<int> cu;  // cu_seqlens
    int Hq = 4, Hkv = 2, Hs = 128, window = 0;
    int total() const { return cu.back(); }
    int docs() const { return static_cast<int>(cu.size()) - 1; }
    int max_len() const {
        int m = 0;
        for (int i = 0; i + 1 < static_cast<int>(cu.size()); ++i) m = std::max(m, cu[i + 1] - cu[i]);
        return m;
    }
};

enum class Path { Split, Atomic, Intgrid };

// Inputs and outputs of one attention problem on the device.
struct Problem {
    Geometry g;
    int H = 0;
    Buf* qkv = nullptr;
    Buf* out = nullptr;
    Buf* lse = nullptr;
    Buf* dout = nullptr;
    Buf* cu = nullptr;
    std::vector<nv_bfloat16> h_qkv, h_dout;

    Problem(const Geometry& geo, const std::vector<nv_bfloat16>& qkv_host, const std::vector<nv_bfloat16>& dout_host)
        : g(geo), H(geo.Hq + 2 * geo.Hkv), h_qkv(qkv_host), h_dout(dout_host) {
        qkv = new Buf(h_qkv.size() * 2);
        dout = new Buf(h_dout.size() * 2);
        out = new Buf(static_cast<std::size_t>(g.total()) * g.Hq * g.Hs * 2);
        lse = new Buf(static_cast<std::size_t>(g.total()) * g.Hq * 4);
        cu = new Buf(g.cu.size() * 4);
        ok(cudaMemcpy(qkv->p, h_qkv.data(), h_qkv.size() * 2, cudaMemcpyHostToDevice));
        ok(cudaMemcpy(dout->p, h_dout.data(), h_dout.size() * 2, cudaMemcpyHostToDevice));
        ok(cudaMemcpy(cu->p, g.cu.data(), g.cu.size() * 4, cudaMemcpyHostToDevice));
        attention_forward_flash_varlen(out->as<nv_bfloat16>(), lse->as<float>(), qkv->as<nv_bfloat16>(), cu->as<int32_t>(),
                                       g.docs(), g.max_len(), g.total(), g.Hq, g.Hkv, g.Hs, nullptr, 0.0f, g.window);
        ok(cudaDeviceSynchronize());
    }
    ~Problem() {
        delete qkv;
        delete out;
        delete lse;
        delete dout;
        delete cu;
    }
};

// One backward call with the scratch and memsets of the backend that runs `path`
// (backend_flash_varlen.cpp for Split/Atomic, backend_flash_intgrid.cpp for Intgrid), on `stream`.
struct Runner {
    const Problem& p;
    Buf dqkv;
    Buf* dq_accum = nullptr;
    Buf dsoftmax;
    Buf row_scale;
    Buf kv_bound;
    Buf* dk_exp = nullptr;
    Buf* dv_exp = nullptr;
    int splits = 1;

    Runner(const Problem& prob, int sms)
        : p(prob),
          dqkv(static_cast<std::size_t>(prob.g.total()) * prob.H * prob.g.Hs * 2),
          dsoftmax(static_cast<std::size_t>(prob.g.Hq) * (prob.g.total() + 128 * prob.g.docs()) * 4),
          row_scale(static_cast<std::size_t>(prob.g.Hq) * (prob.g.total() + 128 * prob.g.docs()) * 4),
          kv_bound(static_cast<std::size_t>(prob.g.docs()) * prob.g.Hkv * 2 * 4) {
        const auto& g = p.g;
        // The training dispatch's split count for a one-row batch of the packed length.
        splits = dsl::flash_varlen_dq_splits(1, g.total(), g.Hq, g.Hs, sms);
        const std::size_t stride = static_cast<std::size_t>(g.total() + 128 * g.docs()) * g.Hq * fi::rounded_head_dim(g.Hs);
        dq_accum = new Buf(stride * 4 * static_cast<std::size_t>(std::max(splits, 1)));
        if (g.Hq != g.Hkv) {
            dk_exp = new Buf(static_cast<std::size_t>(g.total()) * g.Hq * g.Hs * 2);
            dv_exp = new Buf(static_cast<std::size_t>(g.total()) * g.Hq * g.Hs * 2);
        }
    }
    ~Runner() {
        delete dq_accum;
        delete dk_exp;
        delete dv_exp;
    }

    void run(Path path, cudaStream_t s) {
        const auto& g = p.g;
        const std::size_t stride = static_cast<std::size_t>(g.total() + 128 * g.docs()) * g.Hq * fi::rounded_head_dim(g.Hs);
        ok(cudaMemsetAsync(dsoftmax.p, 0, dsoftmax.n, s));
        if (dk_exp) {
            ok(cudaMemsetAsync(dk_exp->p, 0, dk_exp->n, s));
            ok(cudaMemsetAsync(dv_exp->p, 0, dv_exp->n, s));
        }
        if (path == Path::Intgrid) {
            fi::BackwardArgs a;
            a.dqkv = dqkv.as<nv_bfloat16>();
            a.lse = p.lse->as<float>();
            a.out = p.out->as<nv_bfloat16>();
            a.dout = p.dout->as<nv_bfloat16>();
            a.qkv = p.qkv->as<nv_bfloat16>();
            a.cu_seqlens = p.cu->as<int32_t>();
            a.dq_accum = dq_accum->as<int32_t>();
            a.dsoftmax = dsoftmax.as<float>();
            a.row_scale = row_scale.as<float>();
            a.kv_bound = kv_bound.as<float>();
            a.dk_expanded = dk_exp ? dk_exp->as<nv_bfloat16>() : nullptr;
            a.dv_expanded = dv_exp ? dv_exp->as<nv_bfloat16>() : nullptr;
            a.num_docs = g.docs();
            a.max_seqlen = g.max_len();
            a.total_q = g.total();
            a.Hq = g.Hq;
            a.Hkv = g.Hkv;
            a.Hs = g.Hs;
            a.window_size = g.window;
            fi::backward(a, s);  // no d_qkv fill: the documents cover every row
            return;
        }
        const bool det = path == Path::Split;
        const int sp = det ? splits : 1;
        ok(cudaMemsetAsync(dq_accum->p, 0, stride * 4 * sp, s));
        ok(cudaMemsetAsync(dqkv.p, 0, dqkv.n, s));
        attention_backward_flash_varlen(dqkv.as<nv_bfloat16>(), p.lse->as<float>(), p.out->as<nv_bfloat16>(),
                                        p.dout->as<nv_bfloat16>(), p.qkv->as<nv_bfloat16>(), p.cu->as<int32_t>(),
                                        dq_accum->as<float>(), dsoftmax.as<float>(),
                                        dk_exp ? dk_exp->as<nv_bfloat16>() : nullptr,
                                        dv_exp ? dv_exp->as<nv_bfloat16>() : nullptr, g.docs(), g.max_len(), g.total(), g.Hq,
                                        g.Hkv, g.Hs, det, s, 0.0f, g.window, sp);
    }

    std::vector<nv_bfloat16> fetch() const {
        std::vector<nv_bfloat16> h(dqkv.n / 2);
        ok(cudaMemcpy(h.data(), dqkv.p, dqkv.n, cudaMemcpyDeviceToHost));
        return h;
    }
};

int sm_count() {
    int dev = 0, sms = 0;
    ok(cudaGetDevice(&dev));
    ok(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    return sms;
}

bool intgrid_capable() {
    int dev = 0, smem = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    return smem < fi::kMaxOptinSmem;
}

std::vector<nv_bfloat16> random_bf16(std::size_t n, std::uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<nv_bfloat16> v(n);
    for (auto& x : v) x = __float2bfloat16(d(rng));
    return v;
}

float f(nv_bfloat16 x) {
    return __bfloat162float(x);
}

bool same_bits(const nv_bfloat16* a, const nv_bfloat16* b, std::size_t n) {
    return std::memcmp(a, b, n * sizeof(nv_bfloat16)) == 0;
}

// Section [lo, hi) of every row's H*Hs slots (Q = [0, Hq*Hs), K/V after) for rows [r0, r1).
bool same_section(const std::vector<nv_bfloat16>& a, int ra, const std::vector<nv_bfloat16>& b, int rb, int rows,
                  int H, int Hs, int lo, int hi) {
    for (int r = 0; r < rows; ++r) {
        if (!same_bits(&a[(static_cast<std::size_t>(ra + r) * H) * Hs + lo], &b[(static_cast<std::size_t>(rb + r) * H) * Hs + lo],
                       static_cast<std::size_t>(hi - lo))) {
            return false;
        }
    }
    return true;
}

// fp64 dQ of one document (causal, no window) from the bf16 inputs: dQ_i = scale * sum_j P_ij (dP_ij - D_i) K_j.
std::vector<double> reference_dq(const Problem& p, int doc) {
    const auto& g = p.g;
    const int L = g.cu[doc + 1] - g.cu[doc], s0 = g.cu[doc], Hs = g.Hs, H = p.H, ratio = g.Hq / g.Hkv;
    const double scale = 1.0 / std::sqrt(double(Hs));
    std::vector<double> dq(static_cast<std::size_t>(L) * g.Hq * Hs, 0.0);
    auto q = [&](int t, int h, int d) { return double(f(p.h_qkv[(static_cast<std::size_t>(s0 + t) * H + h) * Hs + d])); };
    auto k = [&](int t, int h, int d) { return double(f(p.h_qkv[(static_cast<std::size_t>(s0 + t) * H + g.Hq + h) * Hs + d])); };
    auto v = [&](int t, int h, int d) {
        return double(f(p.h_qkv[(static_cast<std::size_t>(s0 + t) * H + g.Hq + g.Hkv + h) * Hs + d]));
    };
    auto go = [&](int t, int h, int d) { return double(f(p.h_dout[(static_cast<std::size_t>(s0 + t) * g.Hq + h) * Hs + d])); };
    std::vector<double> s(L), pr(L), dp(L);
    for (int h = 0; h < g.Hq; ++h) {
        const int hk = h / ratio;
        for (int i = 0; i < L; ++i) {
            double mx = -1e300;
            for (int j = 0; j <= i; ++j) {
                double a = 0;
                for (int d = 0; d < Hs; ++d) a += q(i, h, d) * k(j, hk, d);
                s[j] = a * scale;
                mx = std::max(mx, s[j]);
            }
            double l = 0;
            for (int j = 0; j <= i; ++j) l += std::exp(s[j] - mx);
            double D = 0;
            for (int j = 0; j <= i; ++j) {
                pr[j] = std::exp(s[j] - mx) / l;
                double a = 0;
                for (int d = 0; d < Hs; ++d) a += go(i, h, d) * v(j, hk, d);
                dp[j] = a;
                D += pr[j] * a;
            }
            for (int j = 0; j <= i; ++j) {
                const double ds = pr[j] * (dp[j] - D);
                for (int d = 0; d < Hs; ++d) dq[(static_cast<std::size_t>(i) * g.Hq + h) * Hs + d] += scale * ds * k(j, hk, d);
            }
        }
    }
    return dq;
}

Geometry geo(std::vector<int> cu, int Hq, int Hkv, int Hs, int window = 0) {
    Geometry g;
    g.cu = std::move(cu);
    g.Hq = Hq;
    g.Hkv = Hkv;
    g.Hs = Hs;
    g.window = window;
    return g;
}

}  // namespace

TEST_CASE("fork T115: integer-grid dQ is order-free, packing-invariant and matches FA2's dK/dV", "[flash-intgrid]") {
    if (!intgrid_capable()) {
        SKIP("the integer-grid backend carries FA2's < 144 KB shared-memory traits only");
    }
    const int sms = sm_count();
    for (const int Hs : {64, 128}) {
        for (const int window : {0, 96}) {
            // A: one document of 700 tokens; B: the same document behind a 333-token one.
            const int LA = 700, LB = 333, Hq = 4, Hkv = 2, H = Hq + 2 * Hkv;
            const auto docA_qkv = random_bf16(static_cast<std::size_t>(LA) * H * Hs, 11 + Hs, 1.0f);
            const auto docA_dout = random_bf16(static_cast<std::size_t>(LA) * Hq * Hs, 12 + Hs, 0.05f);
            const auto docB_qkv = random_bf16(static_cast<std::size_t>(LB) * H * Hs, 13 + Hs, 1.0f);
            const auto docB_dout = random_bf16(static_cast<std::size_t>(LB) * Hq * Hs, 14 + Hs, 0.05f);
            std::vector<nv_bfloat16> packed_qkv(docB_qkv), packed_dout(docB_dout);
            packed_qkv.insert(packed_qkv.end(), docA_qkv.begin(), docA_qkv.end());
            packed_dout.insert(packed_dout.end(), docA_dout.begin(), docA_dout.end());

            Problem alone(geo({0, LA}, Hq, Hkv, Hs, window), docA_qkv, docA_dout);
            Problem packed(geo({0, LB, LB + LA}, Hq, Hkv, Hs, window), packed_qkv, packed_dout);

            Runner ra(alone, sms), rb(alone, sms), rs(alone, sms), rp(packed, sms);
            ra.run(Path::Intgrid, nullptr);
            rb.run(Path::Intgrid, nullptr);
            rs.run(Path::Split, nullptr);
            rp.run(Path::Intgrid, nullptr);
            ok(cudaDeviceSynchronize());
            const auto a = ra.fetch(), b = rb.fetch(), sp = rs.fetch(), pk = rp.fetch();
            INFO("Hs=" << Hs << " window=" << window);
            CHECK(same_bits(a.data(), b.data(), a.size()));                       // run to run
            CHECK(same_section(a, 0, pk, LB, LA, H, Hs, 0, H * Hs));               // alone vs packed, all of dQKV
            CHECK(same_section(a, 0, sp, 0, LA, H, Hs, Hq * Hs, H * Hs));          // dK, dV = FA2's split path
            if (window == 0) {
                const auto ref = reference_dq(alone, 0);
                double err_i = 0, err_s = 0, mx = 0;
                for (int t = 0; t < LA; ++t) {
                    for (int h = 0; h < Hq; ++h) {
                        for (int d = 0; d < Hs; ++d) {
                            const double r = ref[(static_cast<std::size_t>(t) * Hq + h) * Hs + d];
                            const std::size_t at = (static_cast<std::size_t>(t) * H + h) * Hs + d;
                            mx = std::max(mx, std::fabs(r));
                            err_i = std::max(err_i, std::fabs(double(f(a[at])) - r));
                            err_s = std::max(err_s, std::fabs(double(f(sp[at])) - r));
                        }
                    }
                }
                INFO("dQ max error vs fp64: intgrid " << err_i << ", split " << err_s << ", max |dQ| " << mx);
                CHECK(err_i <= 1.25 * err_s + 1e-3 * mx);
                CHECK(err_i <= 2e-2 * mx);
            }
        }
    }
}

TEST_CASE("fork T115 bench: packed 24k+8k row, split vs atomic vs integer grid", "[.flash-intgrid-bench]") {
    if (!intgrid_capable()) {
        SKIP("the integer-grid backend carries FA2's < 144 KB shared-memory traits only");
    }
    const int sms = sm_count();
    for (const int Hq : {16, 32}) {
        const int Hkv = 8, Hs = 128, H = Hq + 2 * Hkv, total = 32768;
        Problem p(geo({0, 24576, total}, Hq, Hkv, Hs), random_bf16(static_cast<std::size_t>(total) * H * Hs, 7, 1.0f),
                  random_bf16(static_cast<std::size_t>(total) * Hq * Hs, 8, 0.02f));
        Runner r(p, sms);
        cudaStream_t s;
        ok(cudaStreamCreate(&s));
        cudaEvent_t e0, e1;
        ok(cudaEventCreate(&e0));
        ok(cudaEventCreate(&e1));
        double ms[3] = {0, 0, 0};
        const Path paths[3] = {Path::Split, Path::Atomic, Path::Intgrid};
        std::vector<nv_bfloat16> first_intgrid;
        bool intgrid_stable = true;
        for (int k = 0; k < 3; ++k) {
            for (int w = 0; w < 2; ++w) r.run(paths[k], s);
            constexpr int reps = 5;
            ok(cudaEventRecord(e0, s));
            for (int i = 0; i < reps; ++i) r.run(paths[k], s);
            ok(cudaEventRecord(e1, s));
            ok(cudaEventSynchronize(e1));
            float t = 0;
            ok(cudaEventElapsedTime(&t, e0, e1));
            ms[k] = t / reps;
            if (paths[k] == Path::Intgrid) {
                first_intgrid = r.fetch();
                r.run(Path::Intgrid, s);
                ok(cudaStreamSynchronize(s));
                const auto again = r.fetch();
                intgrid_stable = same_bits(first_intgrid.data(), again.data(), again.size());
            }
        }
        std::printf("[fork T115 bench] cu_seqlens={0,24576,32768} Hq=%d Hkv=%d Hs=%d splits=%d: split %.3f ms, "
                    "atomic %.3f ms, intgrid %.3f ms; split/intgrid %.2fx, atomic/intgrid %.2fx; intgrid bits stable=%d\n",
                    Hq, Hkv, Hs, r.splits, ms[0], ms[1], ms[2], ms[0] / ms[2], ms[1] / ms[2], intgrid_stable ? 1 : 0);
        CHECK(intgrid_stable);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaStreamDestroy(s);
    }
}
