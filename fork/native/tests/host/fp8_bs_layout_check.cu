// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Layout check of fork ledger topics T110 and T112 (fork/patches/tests/native/test_fp8_matrix_rate.py builds it with
// nvcc and runs it on the host; no GPU, no kernel is instantiated or launched).
//
// It takes the operand strides from the kernels' own code, DenseGemm<...>::strides (what DenseGemm::run passes) and
// GroupedGemm<...>::expert_args (what build_grouped_args writes per expert), builds CuTe layouts from them with the
// kernels' mode order (A as (M, K, L), B as (N, K, L), D as (M, N, L)) and evaluates every sampled element against
// the caller's addressing:
//   dense (the Tensor dispatcher's cuBLASLt TN call): op(A)(i, q) at q + i * K (A stored K x M, lda = K),
//     B(q, j) at q + j * K (ldb = K), D(i, j) at i + j * M (ldc = M);
//   grouped (the MoE buffers): rows (total, K) row-major, weights (E, N, K) row-major, output (total, N) row-major,
//     expert e's rows starting at offsets[e], empty experts included.
// A changed layout tag or stride assignment in either kernel header fails here.

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "fp8_rate_oracle.h"
#include "surogate_fork/fp8_bs_gemm_kernel.cuh"
#include "surogate_fork/moe_fp8_bs_gemm_kernel.cuh"

#if !SUROGATE_FORK_FP8_BS_KERNELS || !SUROGATE_FORK_MOE_FP8_KERNELS
#error "the layout check needs a CUDA 12.8+ compiler (the kernel templates are compiled out otherwise)"
#endif

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

template <class Body>
void run(const char* name, Body&& body) {
    const int before = failures;
    body();
    std::printf("%s %s\n", failures == before ? "ok" : "FAILED", name);
}

using namespace surogate_fork;

template <class G>
bool dense_matches(int m, int n, int k) {
    fp8_bs::Problem p;
    p.m = m;
    p.n = n;
    p.k = k;
    const typename G::Strides st = G::strides(p);
    const auto la = cute::make_layout(cute::make_shape(m, k, 1), st.a);
    const auto lb = cute::make_layout(cute::make_shape(n, k, 1), st.b);
    const auto ld = cute::make_layout(cute::make_shape(m, n, 1), st.d);
    bool ok = true;
    for (int t = 0; t < 4096 && ok; ++t) {
        const int i = static_cast<int>((t * 7919L) % m), j = static_cast<int>((t * 104729L) % n),
                  q = static_cast<int>((t * 1299709L) % k);
        ok &= static_cast<long>(la(i, q, 0)) == q + static_cast<long>(i) * k;
        ok &= static_cast<long>(lb(j, q, 0)) == q + static_cast<long>(j) * k;
        ok &= static_cast<long>(ld(i, j, 0)) == i + static_cast<long>(j) * m;
    }
    // the corners: a transposed layout can agree on a sparse sample only by accident, never on all four
    for (auto [i, j, q] : {std::tuple{0, 0, 0},
                           std::tuple{m - 1, 0, k - 1},
                           std::tuple{0, n - 1, 1 % k},
                           std::tuple{m - 1, n - 1, k - 1}}) {
        ok &= static_cast<long>(la(i, q, 0)) == q + static_cast<long>(i) * k;
        ok &= static_cast<long>(lb(j, q, 0)) == q + static_cast<long>(j) * k;
        ok &= static_cast<long>(ld(i, j, 0)) == i + static_cast<long>(j) * m;
    }
    return ok;
}

template <class G>
bool grouped_matches(int experts, int total, int n, int k, int empty_every) {
    const std::vector<int> off = fp8_rate::make_offsets(experts, total, empty_every);
    bool ok = off.front() == 0 && off.back() == total;
    for (int e = 0; e < experts && ok; ++e) {
        const int start = off[e], rows = off[e + 1] - off[e];
        const typename G::ExpertArgs x = G::expert_args(e, start, rows, n, k);
        ok &= cute::get<0>(x.shape) == rows && cute::get<1>(x.shape) == n && cute::get<2>(x.shape) == k;
        const auto la = cute::make_layout(cute::make_shape(rows, k, 1), x.sa);
        const auto lb = cute::make_layout(cute::make_shape(n, k, 1), x.sb);
        const auto ld = cute::make_layout(cute::make_shape(rows, n, 1), x.sd);
        for (int t = 0; t < 64 && ok; ++t) {
            const int j = static_cast<int>((t * 104729L + e) % n), q = static_cast<int>((t * 1299709L + e) % k);
            ok &= x.b_offset + static_cast<long>(lb(j, q, 0)) ==
                  (static_cast<std::size_t>(e) * n + j) * static_cast<std::size_t>(k) + q;  // W[e][j][q]
            if (rows == 0) {
                continue;
            }
            const int r = static_cast<int>((t * 7919L + e) % rows);
            ok &= x.a_offset + static_cast<long>(la(r, q, 0)) ==
                  static_cast<std::size_t>(start + r) * k + q;  // rows[start + r][q]
            ok &= x.d_offset + static_cast<long>(ld(r, j, 0)) ==
                  static_cast<std::size_t>(start + r) * n + j;  // out[start + r][j]
        }
    }
    return ok;
}

}  // namespace

int main() {
    using cutlass::bfloat16_t;
    using cutlass::float_e4m3_t;
    using cutlass::float_e5m2_t;
    namespace dk = fp8_bs::kernel;
    const std::tuple<int, int, int> shapes[] = {{6144, 4096, 4096}, {4096, 4096, 12288}, {24, 40, 48}, {8, 16, 16}};

    run("dense_kernel_strides_match_cublaslt_tn", [&] {
        for (auto [m, n, k] : shapes) {
            const std::string s = std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k);
            // the three library instances (fp8_bs_gemm.cu) and the probe's plain twin
            check(dense_matches<dk::DenseGemm<float_e4m3_t, float_e4m3_t, bfloat16_t, true>>(m, n, k),
                  "e4m3 bf16 " + s);
            check(dense_matches<dk::DenseGemm<float_e4m3_t, float_e5m2_t, bfloat16_t, true>>(m, n, k),
                  "e5m2 bf16 " + s);
            check(dense_matches<dk::DenseGemm<float_e4m3_t, float_e4m3_t, float, true>>(m, n, k), "e4m3 fp32 " + s);
            check(dense_matches<dk::DenseGemm<float_e4m3_t, float_e4m3_t, bfloat16_t, false>>(m, n, k), "plain " + s);
        }
    });

    run("dense_check_rejects_a_transposed_layout", [&] {
        // negative control: the same evaluation on a kernel whose D is row-major must fail
        struct RowMajorD {
            struct Strides {
                cutlass::gemm::TagToStrideA_t<cutlass::layout::RowMajor> a;
                cutlass::gemm::TagToStrideB_t<cutlass::layout::ColumnMajor> b;
                cutlass::gemm::TagToStrideC_t<cutlass::layout::RowMajor> d;
            };
            static Strides strides(const fp8_bs::Problem& p) {
                return {cutlass::make_cute_packed_stride(decltype(Strides::a){}, cute::make_shape(p.m, p.k, 1)),
                        cutlass::make_cute_packed_stride(decltype(Strides::b){}, cute::make_shape(p.n, p.k, 1)),
                        cutlass::make_cute_packed_stride(decltype(Strides::d){}, cute::make_shape(p.m, p.n, 1))};
            }
        };
        for (auto [m, n, k] : shapes) {
            check(!dense_matches<RowMajorD>(m, n, k), "a row-major D is caught");
        }
    });

    run("grouped_kernel_strides_match_the_moe_buffers", [&] {
        for (const fp8_rate::MoeShape& ms : fp8_rate::kMoeShapes) {
            for (int op = 0; op < 2; ++op) {
                const int n = op == 0 ? 2 * ms.inter : ms.hidden;
                const int k = op == 0 ? ms.hidden : ms.inter;
                for (int empty_every : {0, 4}) {
                    const std::string s = std::string(ms.name) + (op == 0 ? " gate_up" : " down") +
                                          (empty_every ? " with empty experts" : "");
                    check(grouped_matches<moe_fp8::kernel::GroupedGemm<true>>(ms.experts, 16384, n, k, empty_every),
                          "unit-scale " + s);
                    check(grouped_matches<moe_fp8::kernel::GroupedGemm<false>>(ms.experts, 16384, n, k, empty_every),
                          "plain " + s);
                }
            }
        }
    });

    if (failures == 0) {
        std::printf("ALL PASSED\n");
        return 0;
    }
    std::printf("%d FAILURES\n", failures);
    return 1;
}
