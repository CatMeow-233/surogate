// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host check of fork ledger topics T110-T112 (fork/patches/tests/native/test_fp8_matrix_rate.py builds and runs it):
// the switches, the fallback rules, how CuTe reads the layout tags the kernels are meant to use against the layouts
// the callers use, the argument-array budget of the grouped kernel, and the probe's fp64 oracle arithmetic. Compiled
// with the host compiler against the CUTLASS and CUDA headers; no GPU. The strides the kernels themselves pass are
// checked by fp8_bs_layout_check.cu (nvcc: it includes the kernel headers).

#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "cute/layout.hpp"
#include "cutlass/gemm/gemm.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/util/packed_stride.hpp"
#include "fp8_rate_oracle.h"
#include "surogate_fork/fp8_bs_gemm.h"
#include "surogate_fork/moe_fp8_bs_gemm.h"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

void run(const char* name, const std::function<void()>& body) {
    const int before = failures;
    body();
    std::printf("%s %s\n", failures == before ? "ok" : "FAILED", name);
}

using namespace surogate_fork;

fp8_bs::Problem
tn(int m, int n, int k, fp8_bs::Operand b = fp8_bs::Operand::E4M3, fp8_bs::Output d = fp8_bs::Output::BF16) {
    fp8_bs::Problem p;
    p.m = m;
    p.n = n;
    p.k = k;
    p.a = fp8_bs::Operand::E4M3;
    p.b = b;
    p.d = d;
    p.a_ptr = 0x10000;
    p.b_ptr = 0x20000;
    p.d_ptr = 0x30000;
    return p;
}

}  // namespace

int main() {
    run("switch_values", [] {
        check(fp8_bs::backend_from_value(nullptr) == fp8_bs::Backend::CublasLt, "unset is cuBLASLt");
        check(fp8_bs::backend_from_value("") == fp8_bs::Backend::CublasLt, "empty is cuBLASLt");
        check(fp8_bs::backend_from_value("cublaslt") == fp8_bs::Backend::CublasLt, "cublaslt");
        check(fp8_bs::backend_from_value("cutlass_bs") == fp8_bs::Backend::CutlassBs, "cutlass_bs");
        check(fp8_bs::backend_from_value("CUTLASS_BS") == fp8_bs::Backend::Invalid, "case matters");
        check(fp8_bs::backend_from_value("1") == fp8_bs::Backend::Invalid, "1 is not a value");
        check(moe_fp8::expert_gemm_from_value(nullptr) == moe_fp8::ExpertGemm::Bf16, "moe unset is bf16");
        check(moe_fp8::expert_gemm_from_value("bf16") == moe_fp8::ExpertGemm::Bf16, "moe bf16");
        check(moe_fp8::expert_gemm_from_value("fp8_bs") == moe_fp8::ExpertGemm::Fp8Bs, "moe fp8_bs");
        check(moe_fp8::expert_gemm_from_value("fp8") == moe_fp8::ExpertGemm::Invalid, "moe fp8 is not a value");
    });

    run("dense_fallback_rules", [] {
        using fp8_bs::eligibility;
        // every call fp8_hybrid_recipe.cpp makes at Qwen3 shapes is eligible
        for (const auto& l : fp8_rate::kLinears) {
            for (int tokens : {2048, 4096, 8192}) {
                check(!eligibility(tn(l.out, tokens, l.in)), std::string("fwd ") + l.model + " " + l.op);
                check(!eligibility(tn(l.in, tokens, l.out, fp8_bs::Operand::E5M2)),
                      std::string("dgrad ") + l.model + " " + l.op);
                check(!eligibility(tn(l.in, l.out, tokens, fp8_bs::Operand::E5M2)),
                      std::string("wgrad ") + l.model + " " + l.op);
            }
        }
        auto p = tn(4096, 4096, 4096);
        p.trans_a = false;
        check(eligibility(p) != nullptr, "NN goes to cuBLASLt");
        p = tn(4096, 4096, 4096);
        p.trans_b = true;
        check(eligibility(p) != nullptr, "TT goes to cuBLASLt");
        p = tn(4096, 4096, 4096);
        p.has_bias = true;
        check(eligibility(p) != nullptr, "bias goes to cuBLASLt");
        p.has_bias = false;
        p.has_scales = false;
        check(eligibility(p) != nullptr, "null scale goes to cuBLASLt");
        check(eligibility(tn(4096, 4096, 4104)) != nullptr, "K % 16 != 0");
        check(eligibility(tn(4096, 4096, 4112)) == nullptr, "K % 16 == 0");
        check(eligibility(tn(4100, 4096, 4096)) != nullptr, "M not a multiple of 8 for BF16");
        check(eligibility(tn(4104, 4096, 4096)) == nullptr, "M multiple of 8 for BF16");
        check(eligibility(tn(4100, 4096, 4096, fp8_bs::Operand::E4M3, fp8_bs::Output::FP32)) == nullptr,
              "M multiple of 4 for FP32");
        check(eligibility(tn(4098, 4096, 4096, fp8_bs::Operand::E4M3, fp8_bs::Output::FP32)) != nullptr,
              "M not a multiple of 4 for FP32");
        check(eligibility(tn(4096, 4096, 4096, fp8_bs::Operand::E5M2, fp8_bs::Output::FP32)) != nullptr,
              "FP32 with E5M2 goes to cuBLASLt");
        p = tn(4096, 4096, 4096);
        p.a = fp8_bs::Operand::E5M2;
        check(eligibility(p) != nullptr, "E5M2 A goes to cuBLASLt");
        p = tn(4096, 4096, 4096);
        p.d_ptr += 8;
        check(eligibility(p) != nullptr, "unaligned D");
        check(eligibility(tn(0, 4096, 4096)) != nullptr, "empty");
    });

    run("dense_layout_matches_cublaslt_convention", [] {
        // The convention: CuTe's strides for the tags RowMajor A, ColumnMajor B and D, against matmul_cublaslt's
        // column-major convention: A stored k x m (lda = k) read transposed, B k x n (ldb = k), C m x n (ldc = m).
        // That the kernel uses these tags is fp8_bs_layout_check.cu's job (DenseGemm::strides).
        using StrideA = cutlass::gemm::TagToStrideA_t<cutlass::layout::RowMajor>;
        using StrideB = cutlass::gemm::TagToStrideB_t<cutlass::layout::ColumnMajor>;
        using StrideD = cutlass::gemm::TagToStrideC_t<cutlass::layout::ColumnMajor>;
        for (auto [m, n, k] : {std::tuple{6144, 4096, 4096}, std::tuple{4096, 4096, 12288}, std::tuple{24, 40, 48}}) {
            const auto sa = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
            const auto sb = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
            const auto sd = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(m, n, 1));
            const auto la = cute::make_layout(cute::make_shape(m, k, 1), sa);
            const auto lb = cute::make_layout(cute::make_shape(n, k, 1), sb);
            const auto ld = cute::make_layout(cute::make_shape(m, n, 1), sd);
            bool ok = true;
            for (int t = 0; t < 4096 && ok; ++t) {
                const int i = (t * 7919) % m, j = (t * 104729) % n, q = (t * 1299709) % k;
                ok &= la(i, q, 0) == static_cast<long>(q) + static_cast<long>(i) * k;  // A(k=q, m=i), lda = k
                ok &= lb(j, q, 0) == static_cast<long>(q) + static_cast<long>(j) * k;  // B(k=q, n=j), ldb = k
                ok &= ld(i, j, 0) == static_cast<long>(i) + static_cast<long>(j) * m;  // C(m=i, n=j), ldc = m
            }
            check(ok, "dense strides " + std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k));
            // negative control: a row-major D would be another layout
            using StrideWrong = cutlass::gemm::TagToStrideC_t<cutlass::layout::RowMajor>;
            const auto lw =
                cute::make_layout(cute::make_shape(m, n, 1),
                                  cutlass::make_cute_packed_stride(StrideWrong{}, cute::make_shape(m, n, 1)));
            check(lw(1, 0, 0) != ld(1, 0, 0), "the negative control differs");
        }
    });

    run("grouped_layout_matches_the_moe_buffers", [] {
        // The convention: get<0> of each stride set to K, K and N, as GroupedGemm::expert_args does (checked on the
        // kernel's own code by fp8_bs_layout_check.cu). The MoE buffers: permuted rows (total, K) row-major, weights
        // (E, N, K) row-major, output (total, N) row-major.
        using StrideA = cute::remove_pointer_t<cutlass::gemm::TagToStrideA_t<cutlass::layout::RowMajor*>>;
        using StrideB = cute::remove_pointer_t<cutlass::gemm::TagToStrideB_t<cutlass::layout::ColumnMajor*>>;
        using StrideD = cute::remove_pointer_t<cutlass::gemm::TagToStrideC_t<cutlass::layout::RowMajor*>>;
        const int n = 1536, k = 2048, rows = 300;
        StrideA sa{};
        StrideB sb{};
        StrideD sd{};
        cute::get<0>(sa) = k;
        cute::get<0>(sb) = k;
        cute::get<0>(sd) = n;
        const auto la = cute::make_layout(cute::make_shape(rows, k, 1), sa);
        const auto lb = cute::make_layout(cute::make_shape(n, k, 1), sb);
        const auto ld = cute::make_layout(cute::make_shape(rows, n, 1), sd);
        bool ok = true;
        for (int t = 0; t < 4096 && ok; ++t) {
            const int r = (t * 7919) % rows, j = (t * 104729) % n, q = (t * 1299709) % k;
            ok &= la(r, q, 0) == static_cast<long>(r) * k + q;  // rows[start + r][q]
            ok &= lb(j, q, 0) == static_cast<long>(j) * k + q;  // W_e[j][q]
            ok &= ld(r, j, 0) == static_cast<long>(r) * n + j;  // out[start + r][j]
        }
        check(ok, "grouped strides");
        check(sizeof(StrideA) <= 3 * sizeof(int64_t) && sizeof(StrideB) <= 3 * sizeof(int64_t) &&
                  sizeof(StrideD) <= 3 * sizeof(int64_t),
              "strides fit the reserved three int64");
        check(sizeof(cute::Shape<int, int, int>) == 3 * sizeof(int32_t), "problem shape is three int32");
        for (int e : {1, 8, 32, 128, 256}) {
            const std::size_t need = 3 * sizeof(int32_t) * e + 3 * sizeof(void*) * e +
                                     (sizeof(StrideA) + sizeof(StrideB) + sizeof(StrideD)) * e;
            check(moe_fp8::moe_fp8_arg_bytes(e) >= need && moe_fp8::moe_fp8_arg_bytes(e) % 256 == 0,
                  "argument bytes for " + std::to_string(e) + " experts");
        }
        check(moe_fp8::moe_fp8_arg_bytes(128) < 64 * 1024, "128 experts need under 64 KiB of arguments");
    });

    run("moe_fallback_rules_and_memory", [] {
        moe_fp8::Call c;
        c.num_experts = 128;
        c.n = 1536;
        c.k = 2048;
        c.total_tokens = 8192;
        c.cache_attached = true;
        check(moe_fp8::eligibility(c) == nullptr, "W-A gate_up eligible");
        c.cache_attached = false;
        check(moe_fp8::eligibility(c) != nullptr, "no image: BF16");
        c.cache_attached = true;
        c.weight_is_compact = true;
        check(moe_fp8::eligibility(c) != nullptr, "compact: BF16");
        c.weight_is_compact = false;
        c.k = 2056;
        check(moe_fp8::eligibility(c) != nullptr, "K % 16");
        c.k = 2048;
        c.n = 1540;
        check(moe_fp8::eligibility(c) != nullptr, "N % 8");
        // image bytes: codes + amax + scale per expert, as compiled_ops.cpp's moe_fp8_cache_entry_bytes
        check(moe_fp8::moe_fp8_image_bytes(128, 1536, 2048) == 128ull * 1536 * 2048 + 8 * 128, "image bytes");
        // W-A layer (gate_up + down) = 128 * 3 * 768 * 2048 codes = 576 MiB; 48 such layers = 27 GiB
        const double layer_mib =
            (moe_fp8::moe_fp8_image_bytes(128, 1536, 2048) + moe_fp8::moe_fp8_image_bytes(128, 2048, 768)) / 1048576.0;
        check(std::fabs(layer_mib - 576.0) < 0.01, "W-A layer image is 576 MiB");
    });

    run("oracle_decodes_like_cuda_fp8", [] {
        for (int c = 0; c < 256; ++c) {
            const auto code = static_cast<__nv_fp8_storage_t>(c);
            const bool e4m3_nan = (c & 0x7F) == 0x7F;
            const bool e5m2_special = ((c >> 2) & 31) == 31;
            if (!e4m3_nan) {
                const __half_raw h = __nv_cvt_fp8_to_halfraw(code, __NV_E4M3);
                float f;
                __half hh(h);
                f = __half2float(hh);
                check(static_cast<double>(f) == fp8_rate::fp8_value(static_cast<uint8_t>(c), false),
                      "e4m3 code " + std::to_string(c));
            }
            if (!e5m2_special) {
                const __half_raw h = __nv_cvt_fp8_to_halfraw(code, __NV_E5M2);
                __half hh(h);
                const float f = __half2float(hh);
                check(static_cast<double>(f) == fp8_rate::fp8_value(static_cast<uint8_t>(c), true),
                      "e5m2 code " + std::to_string(c));
            }
        }
        check(fp8_rate::bf16_value(0x3F80) == 1.0 && fp8_rate::bf16_value(0xC040) == -3.0, "bf16 decode");
        // UE8M0 0x7F is 2^(127 - 127) = 1: the unit scale of every byte of fp8_bs::kUnitScaleWord (0x7F7F7F7F)
        check(std::ldexp(1.0, 0x7F - 127) == 1.0, "UE8M0 0x7F is one");
    });

    run("oracle_bound_separates_a_layout_error", [] {
        // K = 4096 products of magnitude 1/16 with random signs: sum |a b| = 256, a typical |ref| ~ 4.
        const double mag = 256.0, ref = 4.0;
        const double bound = fp8_rate::oracle_bound(mag, 1.0, 4096, ref, 0.0);
        check(bound < 0.6 && bound > 0.0, "bound " + std::to_string(bound) + " below a transposed operand's O(|ref|)");
        check(fp8_rate::oracle_bound(mag, 1.0, 4096, ref, 2.0) > bound, "beta term widens it");
    });

    run("probe_shapes_are_qwen3", [] {
        // (hidden, intermediate, q heads, kv heads) of Qwen3 0.6B, 1.7B, 4B, 8B (config.json), head_dim 128
        struct Cfg {
            const char* model;
            int hidden, inter, q, kv;
        };
        const Cfg cfgs[] = {{"0.6b", 1024, 3072, 16, 8},
                            {"1.7b", 2048, 6144, 16, 8},
                            {"4b", 2560, 9728, 32, 8},
                            {"8b", 4096, 12288, 32, 8}};
        int seen = 0;
        for (const auto& l : fp8_rate::kLinears) {
            for (const auto& c : cfgs) {
                if (std::string(l.model) != c.model) continue;
                const std::string op = l.op;
                if (op == "qkv") check(l.in == c.hidden && l.out == (c.q + 2 * c.kv) * 128, l.model + op);
                if (op == "o") check(l.in == c.q * 128 && l.out == c.hidden, l.model + op);
                if (op == "gate_up") check(l.in == c.hidden && l.out == 2 * c.inter, l.model + op);
                if (op == "down") check(l.in == c.inter && l.out == c.hidden, l.model + op);
                ++seen;
            }
        }
        check(seen == 16, "16 projections");
        for (const auto& ms : fp8_rate::kMoeShapes) {
            for (int rows : {8192, 16384, 32768}) {
                const auto off = fp8_rate::make_offsets(ms.experts, rows);
                bool mono = off.front() == 0 && off.back() == rows;
                for (int e = 0; e < ms.experts; ++e)
                    mono &= off[e + 1] >= off[e];
                check(mono, std::string("routing ") + ms.name + " " + std::to_string(rows));
            }
        }
    });

    std::printf("%s\n", failures == 0 ? "ALL PASSED" : "FAILURES");
    return failures == 0 ? 0 : 1;
}
