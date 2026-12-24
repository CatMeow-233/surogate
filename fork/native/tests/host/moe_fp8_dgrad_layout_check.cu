// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Layout check of fork ledger T151 (fork/patches/tests/native/test_moe_fp8_dgrad.py builds it with nvcc and runs it
// on the host; no GPU, no kernel is instantiated or launched).
//
// The FP8 dgrad calls T112's grouped kernel with the shapes swapped (moe_fp8_dgrad.h dgrad_shape: output width = the
// forward K, contraction = the forward N) and the W^T image (E x K x N, built by transposing each expert's N x K
// forward image). This program takes the strides from the kernel's own GroupedGemm<true>::expert_args, builds CuTe
// layouts with the kernel's mode order (A (M, K, L), B (N, K, L), D (M, N, L)) and checks against the backward's
// buffers: dH (rows x N, row-major), the W^T image at transposed_offset, d_input (rows x K, row-major), expert e's
// rows starting at offsets[e], empty experts included. It then multiplies small integer matrices through those
// layouts and compares every element with dH_e * W_e computed directly; the negative control feeds the forward image
// (not transposed) to the same layouts and must fail.

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "surogate_fork/moe_fp8_bs_gemm_kernel.cuh"
#include "surogate_fork/moe_fp8_dgrad.h"

#if !SUROGATE_FORK_MOE_FP8_KERNELS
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
using G = moe_fp8::kernel::GroupedGemm<true>;
namespace md = moe_fp8_dgrad;

std::vector<int> offsets(int experts, int total, int empty_every) {
    // uneven routing: expert e gets weight (e % 5) + 1, every empty_every-th expert none
    std::vector<int> w(experts);
    long sum = 0;
    for (int e = 0; e < experts; ++e) {
        w[e] = (empty_every > 0 && e % empty_every == empty_every - 1) ? 0 : (e % 5) + 1;
        sum += w[e];
    }
    std::vector<int> off(experts + 1, 0);
    long acc = 0;
    for (int e = 0; e < experts; ++e) {
        acc += w[e];
        off[e + 1] = static_cast<int>(acc * total / sum);
    }
    off[experts] = total;
    return off;
}

/// The dgrad's arguments against the backward buffers, sampled.
bool strides_match(int experts, int total, int n, int k, int empty_every) {
    const std::vector<int> off = offsets(experts, total, empty_every);
    const md::DgradShape s = md::dgrad_shape(n, k);
    bool ok = s.n == k && s.k == n;
    for (int e = 0; e < experts && ok; ++e) {
        const int start = off[e], rows = off[e + 1] - off[e];
        const G::ExpertArgs x = G::expert_args(e, start, rows, s.n, s.k);
        ok &= cute::get<0>(x.shape) == rows && cute::get<1>(x.shape) == k && cute::get<2>(x.shape) == n;
        const auto la = cute::make_layout(cute::make_shape(rows, s.k, 1), x.sa);
        const auto lb = cute::make_layout(cute::make_shape(s.n, s.k, 1), x.sb);
        const auto ld = cute::make_layout(cute::make_shape(rows, s.n, 1), x.sd);
        for (int t = 0; t < 64 && ok; ++t) {
            const int j = static_cast<int>((t * 104729L + e) % k);   // output column (forward K)
            const int q = static_cast<int>((t * 1299709L + e) % n);  // contraction (forward N)
            ok &= x.b_offset + static_cast<long>(lb(j, q, 0)) == md::transposed_offset(e, j, q, n, k);
            if (rows == 0) continue;
            const int r = static_cast<int>((t * 7919L + e) % rows);
            ok &= x.a_offset + static_cast<long>(la(r, q, 0)) == static_cast<std::size_t>(start + r) * n + q;  // dH
            ok &= x.d_offset + static_cast<long>(ld(r, j, 0)) == static_cast<std::size_t>(start + r) * k + j;  // dX
        }
    }
    return ok;
}

/// D through the kernel's layouts from the given B image, compared with dH_e * W_e; true when all agree.
bool product_matches(int experts, int total, int n, int k, bool feed_transposed) {
    const std::vector<int> off = offsets(experts, total, 3);
    std::vector<int> w(static_cast<std::size_t>(experts) * n * k), wt(w.size()), dh(static_cast<std::size_t>(total) * n);
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = static_cast<int>((i * 2654435761u) % 7) - 3;
    for (std::size_t i = 0; i < dh.size(); ++i) dh[i] = static_cast<int>((i * 40503u) % 5) - 2;
    // the W^T image as build_transposed_image writes it: transpose(dst_e, src_e, rows = n, cols = k)
    for (int e = 0; e < experts; ++e)
        for (int q = 0; q < n; ++q)
            for (int j = 0; j < k; ++j)
                wt[md::transposed_offset(e, j, q, n, k)] = w[(static_cast<std::size_t>(e) * n + q) * k + j];
    const std::vector<int>& b_image = feed_transposed ? wt : w;
    const md::DgradShape s = md::dgrad_shape(n, k);
    bool ok = true;
    for (int e = 0; e < experts; ++e) {
        const int start = off[e], rows = off[e + 1] - off[e];
        const G::ExpertArgs x = G::expert_args(e, start, rows, s.n, s.k);
        const auto la = cute::make_layout(cute::make_shape(rows, s.k, 1), x.sa);
        const auto lb = cute::make_layout(cute::make_shape(s.n, s.k, 1), x.sb);
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < k; ++j) {
                long via = 0, direct = 0;
                for (int q = 0; q < n; ++q) {
                    via += static_cast<long>(dh[x.a_offset + la(r, q, 0)]) * b_image[x.b_offset + lb(j, q, 0)];
                    direct += static_cast<long>(dh[static_cast<std::size_t>(start + r) * n + q]) *
                              w[(static_cast<std::size_t>(e) * n + q) * k + j];
                }
                ok &= via == direct;
            }
        }
    }
    return ok;
}

}  // namespace

int main() {
    // LFM2-8B-A1B (32 experts, hidden 2048, expert width 1792): gate_up (N = 3584, K = 2048), down (N = 2048,
    // K = 1792); W-A (128 experts, hidden 2048, width 768); and a small shape
    struct Shape {
        const char* name;
        int experts, n, k;
    };
    const Shape shapes[] = {{"m10 gate_up", 32, 3584, 2048},
                            {"m10 down", 32, 2048, 1792},
                            {"w-a gate_up", 128, 1536, 2048},
                            {"w-a down", 128, 2048, 768},
                            {"small", 5, 48, 32}};

    run("dgrad_strides_match_the_backward_buffers", [&] {
        for (const Shape& sh : shapes) {
            for (int empty_every : {0, 4}) {
                check(strides_match(sh.experts, 16384, sh.n, sh.k, empty_every),
                      std::string(sh.name) + (empty_every ? " with empty experts" : ""));
            }
        }
    });

    run("dgrad_product_through_the_layouts", [&] {
        check(product_matches(5, 37, 48, 32, true), "5 experts, 37 rows, N 48, K 32");
        check(product_matches(3, 20, 16, 64, true), "3 experts, 20 rows, N 16, K 64");
    });

    run("dgrad_product_rejects_the_untransposed_image", [&] {
        check(!product_matches(5, 37, 48, 32, false), "the forward image read as W^T is caught");
    });

    if (failures == 0) {
        std::printf("ALL PASSED\n");
        return 0;
    }
    std::printf("%d FAILURES\n", failures);
    return 1;
}
