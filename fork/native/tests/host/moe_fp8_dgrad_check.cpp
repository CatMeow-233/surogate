// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host check of fork ledger T151 (fork/patches/tests/native/test_moe_fp8_dgrad.py builds it with the host compiler):
// the switch values, the per-call and per-weight rules, the dgrad shapes and the W^T addressing, the resident bytes
// on LFM2-8B-A1B, the release in the trainer's order of calls (construction, first compile, fill) through
// frozen_base_policy.h's compile_action, and the error bound's arithmetic. Prints "ok <name>" / "FAILED <name>",
// "info ..." lines with the numbers the documentation quotes, and "ALL PASSED" at the end.

#include <cstdio>
#include <stdexcept>
#include <string>

#include "surogate_fork/frozen_base_policy.h"
#include "surogate_fork/moe_fp8_dgrad.h"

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

namespace md = surogate_fork::moe_fp8_dgrad;
namespace fb = surogate_fork::frozen_base;

std::string str(const char* s) {
    return s ? s : "(null)";
}

md::Call good_call() {
    md::Call c;
    c.num_experts = 32;
    c.n = 3584;
    c.k = 2048;
    c.total_tokens = 16384;
    c.expert_gemm_fp8 = true;
    c.bf16 = true;
    c.forward_image = true;
    c.weight_shape_ok = true;
    return c;
}

md::ReleaseRun good_run() {
    md::ReleaseRun r;
    r.mode = md::Mode::Release;
    r.frozen_base_on = true;
    r.expert_gemm_fp8 = true;
    r.moe_cache_env = true;
    return r;
}

md::ExpertWeight good_weight() {
    md::ExpertWeight w;
    w.bf16 = true;
    w.rank = 3;
    w.experts = 32;
    w.n = 3584;
    w.k = 2048;
    w.model_experts = 32;
    w.gate_up_or_down = true;
    w.consumers = 3;  // forward, replay forward (the same op list) and backward
    return w;
}

}  // namespace

int main() {
    run("switch_values", [] {
        struct V {
            const char* v;
            int mode;  // -1 refused
        };
        const V vs[] = {{nullptr, 0}, {"", 0}, {"0", 0}, {"1", 1}, {"release", 2}, {"Release", -1}, {"RELEASE", -1},
                        {"true", -1}, {"on", -1}, {"2", -1}, {" 1", -1}, {"1 ", -1}, {"keep", -1}, {"fp8", -1}};
        for (const V& x : vs) {
            int got = -1;
            std::string what;
            try {
                got = static_cast<int>(md::parse_mode(x.v));
            } catch (const std::invalid_argument& e) {
                what = e.what();
            }
            check(got == x.mode, std::string("value ") + str(x.v));
            if (x.mode < 0) {
                check(what == std::string("SUROGATE_FORK_MOE_FP8_DGRAD=") + x.v +
                                  " is not accepted: expected 0, 1 or release (unset or empty is 0)",
                      std::string("refusal text for ") + x.v);
            }
        }
        check(std::string(md::mode_name(md::Mode::Release)) == "release", "mode name");
    });

    run("call_rules", [] {
        check(md::eligibility(good_call()) == nullptr, "an LFM2 gate_up dgrad runs");
        md::Call down = good_call();
        down.n = 2048;
        down.k = 1792;
        check(md::eligibility(down) == nullptr, "an LFM2 down dgrad runs");
        struct Flip {
            void (*apply)(md::Call&);
            const char* reason;
        };
        const Flip flips[] = {
            {[](md::Call& c) { c.expert_gemm_fp8 = false; }, "T112 is off"},
            {[](md::Call& c) { c.num_experts = 0; }, "empty expert set"},
            {[](md::Call& c) { c.total_tokens = 0; }, "no rows"},
            {[](md::Call& c) { c.bf16 = false; }, "not BF16"},
            {[](md::Call& c) { c.weight_is_compact = true; }, "compacted"},
            {[](md::Call& c) { c.llep = true; }, "expert parallelism or LLEP"},
            {[](md::Call& c) { c.expert_parallel = true; }, "expert parallelism or LLEP"},
            {[](md::Call& c) { c.qlora = true; }, "QLoRA"},
            {[](md::Call& c) { c.weight_shape_ok = false; }, "not (experts, N, K)"},
            {[](md::Call& c) { c.forward_image = false; }, "no FP8 expert image"},
            {[](md::Call& c) { c.n = 3576; }, "multiple of 16"},
            {[](md::Call& c) { c.k = 2040; }, "multiple of 16"},
        };
        for (const Flip& f : flips) {
            md::Call c = good_call();
            f.apply(c);
            const std::string why = str(md::eligibility(c));
            check(why.find(f.reason) != std::string::npos, std::string("expected '") + f.reason + "', got " + why);
            // call_rules (asked before the cache entry is attached) declines every flip but the missing image
            const std::string early = str(md::call_rules(c));
            const bool image = std::string(f.reason) == "no FP8 expert image";
            check(image ? md::call_rules(c) == nullptr : early == why,
                  std::string("call_rules for '") + f.reason + "', got " + early);
        }
        md::Call no_image = good_call();
        no_image.forward_image = false;
        no_image.llep = true;  // a call LLEP declines is declined before the image is looked up
        check(str(md::call_rules(no_image)).find("LLEP") != std::string::npos, "call_rules without an image");
    });

    run("dgrad_shape_and_transposed_offset", [] {
        const md::DgradShape s = md::dgrad_shape(3584, 2048);
        check(s.n == 2048 && s.k == 3584, "gate_up: output width hidden, contraction 2 x width");
        const md::DgradShape d = md::dgrad_shape(2048, 1792);
        check(d.n == 1792 && d.k == 2048, "down: output width the expert width, contraction hidden");
        // W^T[e][j][q] = W[e][q][j]: every element of a small expert block lands once, inside its expert
        const int e_count = 3, n = 16, k = 48;
        std::string seen(static_cast<std::size_t>(e_count) * n * k, '\0');
        bool inside = true;
        for (int e = 0; e < e_count; ++e)
            for (int q = 0; q < n; ++q)
                for (int j = 0; j < k; ++j) {
                    const std::size_t o = md::transposed_offset(e, j, q, n, k);
                    inside &= o / (static_cast<std::size_t>(n) * k) == static_cast<std::size_t>(e);
                    ++seen[o];
                }
        bool once = true;
        for (char c : seen) once &= c == 1;
        check(inside && once, "a permutation within each expert");
        check(md::transposed_offset(1, 2, 3, n, k) == static_cast<std::size_t>(1) * n * k + 2 * n + 3, "row-major K x N");
        check(md::transposed_key("blocks[3].experts_gate_up") == "blocks[3].experts_gate_up#fork_T151_wT", "key");
    });

    run("resident_bytes_lfm2_8b_a1b", [] {
        // 22 MoE layers x 32 experts x (gate_up 3584 x 2048 + down 2048 x 1792) = 7.75e9 parameters
        const long layers = 22, e = 32;
        md::Resident total;
        for (int op = 0; op < 2; ++op) {
            const long n = op == 0 ? 3584 : 2048, k = op == 0 ? 2048 : 1792;
            const md::Resident r = md::resident_bytes(e, n, k);
            total.upstream += layers * r.upstream;
            total.t112 += layers * r.t112;
            total.keep += layers * r.keep;
            total.release += layers * r.release;
        }
        std::printf("info lfm2_8b_a1b experts_bytes upstream=%zu t112=%zu keep=%zu release=%zu\n",
                    total.upstream, total.t112, total.keep, total.release);
        check(total.upstream == 2ull * 22 * 32 * 11010048ull, "upstream BF16 15.5 GB");
        check(total.t112 - total.release == 22ull * 32 * 11010048ull - 22ull * 2 * 8 * 32, "release saves one image");
        check(total.keep - total.t112 == total.t112 - total.upstream, "keep adds one image");
        check(total.release - total.upstream == 22ull * 2 * 2 * 8 * 32, "release equals BF16 plus the scales");
        // the per-call extras: the borrowed E4M3 rows and the quantization traffic, 16k rows
        std::printf("info lfm2_8b_a1b per_call rows=16384 gate_up_quant_bytes=%zu down_quant_bytes=%zu "
                    "gate_up_gemm_fp8=%zu gate_up_gemm_bf16=%zu\n",
                    md::quant_traffic_bytes(16384, 3584),
                    md::quant_traffic_bytes(16384, 2048),
                    md::gemm_operand_bytes(16384, 32, 3584, 2048).fp8,
                    md::gemm_operand_bytes(16384, 32, 3584, 2048).bf16);
        check(md::quant_traffic_bytes(16384, 3584) == 16384ull * 3584 * 5, "dH read twice, written once in E4M3");
    });

    run("release_rules", [] {
        check(md::release_refusal(good_run()) == nullptr, "the full set releases");
        struct Flip {
            void (*apply)(md::ReleaseRun&);
            const char* reason;
        };
        const Flip flips[] = {
            {[](md::ReleaseRun& r) { r.mode = md::Mode::Keep; }, "is not release"},
            {[](md::ReleaseRun& r) { r.frozen_base_on = false; }, "SUROGATE_FORK_FROZEN_BASE_STORAGE"},
            {[](md::ReleaseRun& r) { r.expert_gemm_fp8 = false; }, "fp8_bs"},
            {[](md::ReleaseRun& r) { r.moe_cache_env = false; }, "SUROGATE_FP8_MOE_WEIGHT_CACHE"},
            {[](md::ReleaseRun& r) { r.expert_parallel = true; }, "expert parallelism"},
            {[](md::ReleaseRun& r) { r.rollout_parity = true; }, "rollout parity"},
            {[](md::ReleaseRun& r) { r.kernels = false; }, "sm_120a"},
        };
        for (const Flip& f : flips) {
            md::ReleaseRun r = good_run();
            f.apply(r);
            const std::string why = str(md::release_refusal(r));
            check(why.find(f.reason) != std::string::npos, std::string("expected '") + f.reason + "', got " + why);
        }
        // construction does not know the device: kernels is not asked there
        md::ReleaseRun no_kernels = good_run();
        no_kernels.kernels = false;
        check(md::deferred_at_construction(no_kernels, true, true, true, 3, true, false), "deferred before the device");
        check(!md::deferred_at_construction(good_run(), false, true, true, 3, true, false), "trained base: not");
        check(!md::deferred_at_construction(good_run(), true, true, true, 2, true, false), "rank 2: the dense rule");
        check(!md::deferred_at_construction(good_run(), true, true, true, 3, false, false), "an expert bias: not");
        check(!md::deferred_at_construction(good_run(), true, true, true, 3, true, true), "a shared expert: not");
        check(!md::deferred_at_construction(good_run(), true, true, false, 3, true, false), "not BF16: not");
        md::ReleaseRun keep = good_run();
        keep.mode = md::Mode::Keep;
        check(!md::deferred_at_construction(keep, true, true, true, 3, true, false), "SUROGATE_FORK_MOE_FP8_DGRAD=1: not");

        check(md::consumer_ok(md::OpKind::GateUpForward, 1, true) && md::consumer_ok(md::OpKind::DownBackward, 2, false),
              "the grouped GEMM ops' weight slots");
        check(!md::consumer_ok(md::OpKind::GateUpForward, 1, false), "a forward without FP8 grouped capability");
        check(!md::consumer_ok(md::OpKind::DownForward, 0, true) && !md::consumer_ok(md::OpKind::Other, 1, true),
              "another slot or op");

        check(md::expert_ineligible_reason(good_weight()) == nullptr, "an LFM2 gate_up weight is eligible");
        struct WFlip {
            void (*apply)(md::ExpertWeight&);
            const char* reason;
        };
        const WFlip wflips[] = {
            {[](md::ExpertWeight& w) { w.trainable = true; }, "trainable"},
            {[](md::ExpertWeight& w) { w.external = true; }, "QLoRA"},
            {[](md::ExpertWeight& w) { w.rank = 2; }, "rank-3"},
            {[](md::ExpertWeight& w) { w.shared_expert = true; }, "routed"},
            {[](md::ExpertWeight& w) { w.experts = 8; }, "one slot per expert"},
            {[](md::ExpertWeight& w) { w.k = 2040; }, "multiple of 16"},
            {[](md::ExpertWeight& w) { w.consumers = 0; }, "no compiled op"},
            {[](md::ExpertWeight& w) { w.consumers_ok = false; }, "an op other than"},
            {[](md::ExpertWeight& w) { w.own_allocation = false; }, "arena"},
        };
        for (const WFlip& f : wflips) {
            md::ExpertWeight w = good_weight();
            f.apply(w);
            const std::string why = str(md::expert_ineligible_reason(w));
            check(why.find(f.reason) != std::string::npos, std::string("expected '") + f.reason + "', got " + why);
        }
    });

    run("release_in_the_trainer_order", [] {
        // construction (deferred: no storage) -> first compile before any write -> the fill writes it
        const bool deferred = md::deferred_at_construction(good_run(), true, true, true, 3, true, false);
        const bool eligible = md::release_refusal(good_run()) == nullptr &&
                              md::expert_ineligible_reason(good_weight()) == nullptr;
        check(deferred && fb::compile_action(eligible, /*has_storage=*/false, /*written=*/false) ==
                              fb::CompileAction::StayReleased,
              "eligible, deferred, unwritten: stays released, images at the fill");
        check(fb::fill_target(/*released=*/true, /*converted=*/true) == fb::FillTarget::Transient,
              "the fill writes a transient buffer and builds the images from it");
        // the device turns out to have no sm_120 kernel: the deferred weight gets its storage before the arenas
        md::ReleaseRun no_kernels = good_run();
        no_kernels.kernels = false;
        check(fb::compile_action(md::release_refusal(no_kernels) == nullptr, false, false) ==
                  fb::CompileAction::Allocate,
              "refused at the compile: storage now");
        // weights written before the first compile (another order): images from the storage, then freed
        check(fb::compile_action(eligible, true, true) == fb::CompileAction::BuildAndFree, "AtCompile order");
        // not deferred (mode 1): nothing changes for the store
        check(fb::compile_action(false, true, false) == fb::CompileAction::Keep, "SUROGATE_FORK_MOE_FP8_DGRAD=1");
    });

    run("error_bound_arithmetic", [] {
        // one element: normal and subnormal ranges of the scaled value (s = amax / 448)
        const double s = 1.0 / 448.0;
        check(md::element_error_bound(1.0, s) == md::kE4m3Rel, "normal: 2^-4 (+2^-21) of |x|");
        check(md::element_error_bound(1e-6, s) == md::kE4m3SubAbs * s, "subnormal: half the step 2^-9, scaled");
        md::BoundParts p;
        p.operand = 1.0;
        p.abs_sum = 10.0;
        const double b = md::dgrad_error_bound(p, 2.0, 99);
        const double acc = 100.0 * md::kAccRel * 10.0;
        check(b == 1.0 + acc + md::kBf16Rel * (2.0 + 1.0 + acc), "the three parts");
        std::printf("info bound_constants e4m3_rel=%.17g e4m3_sub_abs=%.17g acc_rel=%.17g bf16_rel=%.17g\n",
                    md::kE4m3Rel, md::kE4m3SubAbs, md::kAccRel, md::kBf16Rel);
    });

    if (failures == 0) {
        std::printf("ALL PASSED\n");
        return 0;
    }
    std::printf("%d FAILURES\n", failures);
    return 1;
}
