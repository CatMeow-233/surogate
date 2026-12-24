// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// CPU checks of the resident quantized frozen base (fork ledger T113, T114). Built and run by
// fork/patches/tests/native/test_frozen_base_storage.py; plain C++17, no CUDA.
//
//   frozen_base_check     run every check; prints "ok <name>" or "FAIL <name>: <why>", and "info" lines with the
//                         byte arithmetic of the Qwen3 shapes; exit status = number of failures
//
// Checks:
//   mode_parse          the switch values; unset and empty are bf16; anything else throws naming the variable.
//   run_refusal         exhaustive over the run facts and modes: bf16 never refuses; the policy runs exactly when
//                       none of the blocking facts holds; every blocking fact alone refuses.
//   consumers           consumer_ok: only the weight operand of a quantized NT matmul (forward or dgrad), outside a
//                       tiled-MLP range, passes; every single fault fails.
//   consumer_scan       consumer_of_input / consumer_of_output / tile_mask / tally, exhaustive over op type, graph,
//                       operand slot, output and the four attributes, against the rule written out: only input 1 of
//                       a forward Matmul/MatmulBias or input 2 of a backward MatmulBackward, NT, allow_quant, with a
//                       matmul_op and outside the tiled ranges, counts as served; one bad consumer spoils the tally.
//   eligibility         ineligible_reason: the clean block weight is eligible, each single fault gives its reason.
//   images              images_for per mode and recipe; the lean mode keeps W^T exactly for square weights.
//   lean_dgrad_layout   for every weight shape, the image the dgrad call site picks (W^T first, else the forward
//                       image when T35's forward_image_serves_dgrad allows it) exists under every mode, and the recipe
//                       reads it as W^T (fp8_dgrad_image_ok).
//   served              exhaustive over the 10 serve facts against the two recipe paths written out.
//   serve_facts         serve_facts(CallFacts) then served(), over the cached-image shapes, dtypes and ranks and every
//                       flag, against the recipes' reading written out (FP8 forward: an E4M3 image; FP8 dgrad: an
//                       E4M3 image of shape (K,N), or (N,K) which the recipe transposes; otherwise ctx.weight).
//   convert_point       at the first compile, both graphs compiled and no arena yet: AtCompile when the weights are
//                       written, ReleaseBeforeFill when not (the trainer's order); otherwise the first forward.
//   first_step_peak     with the conversion before the arenas the first-step peak is the converted state plus the
//                       arenas; with the arenas first it is BF16 plus arenas (the 8B numbers performance.md quotes).
//   bytes               the byte formulas (BF16, FP8 image, NVFP4 scales and image) against direct counts.
//   conversion_peak     conversion_totals: the device never holds more than one weight's images above the start
//                       when every weight's images are no larger than its BF16 copy, and the net is the difference.
//   compile_and_fill    compile_action and fill_target over every input; written values are never freed before their
//                       images exist; transient_fill_totals keeps the images and returns the buffers.
//   trainer_order       a device ledger driven through the trainer's order of calls (construction, the first compile
//                       with its arenas, import, the first forward) with the policy deciding each weight: mode bf16
//                       is upstream byte for byte; under the switch no eligible BF16 is on the card with the arenas,
//                       the import adds at most one weight's buffer, every released weight is served; also the order
//                       with the import first, a fill that throws in the middle and a second fill, and that every
//                       eligible weight is deferred at construction (exhaustive). Prints the 8B numbers the
//                       documentation quotes.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "surogate_fork/fp8_frozen_policy.h"
#include "surogate_fork/frozen_base_policy.h"

namespace fb = surogate_fork::frozen_base;

static int g_failures = 0;

static void report(const char* name, bool ok, const std::string& why = {}) {
    if (ok) {
        std::printf("ok %s\n", name);
    } else {
        ++g_failures;
        std::printf("FAIL %s: %s\n", name, why.c_str());
    }
}

// ---- mode_parse ------------------------------------------------------------------------------------------------
static void check_mode_parse() {
    std::string why;
    auto expect = [&](const char* raw, fb::Mode m) {
        if (fb::parse_mode(raw) != m) why += std::string("'") + (raw ? raw : "(null)") + "' ";
    };
    expect(nullptr, fb::Mode::Bf16);
    expect("", fb::Mode::Bf16);
    expect("bf16", fb::Mode::Bf16);
    expect("quantized_resident", fb::Mode::QuantizedResident);
    expect("quantized_resident_lean", fb::Mode::QuantizedResidentLean);
    for (const char* bad : {"1", "on", "BF16", "quantized", "quantized_resident ", "fp8"}) {
        try {
            (void)fb::parse_mode(bad);
            why += std::string("accepted '") + bad + "' ";
        } catch (const std::invalid_argument& e) {
            if (std::strstr(e.what(), "SUROGATE_FORK_FROZEN_BASE_STORAGE") == nullptr) why += "message lacks the name ";
        }
    }
    for (fb::Mode m : {fb::Mode::Bf16, fb::Mode::QuantizedResident, fb::Mode::QuantizedResidentLean}) {
        if (fb::parse_mode(fb::mode_name(m)) != m) why += "mode_name round trip ";
    }
    report("mode_parse", why.empty(), why);
}

// ---- run_refusal -----------------------------------------------------------------------------------------------
static void check_run_refusal() {
    std::string why;
    const fb::Mode modes[] = {fb::Mode::Bf16, fb::Mode::QuantizedResident, fb::Mode::QuantizedResidentLean};
    const fb::Recipe recipes[] = {fb::Recipe::Other, fb::Recipe::Fp8Hybrid, fb::Recipe::Nvfp4Cutlass};
    int combos = 0;
    for (fb::Mode m : modes) {
        for (fb::Recipe r : recipes) {
            for (unsigned bits = 0; bits < (1u << 7); ++bits) {
                fb::RunFacts f;
                f.lora = bits & 1;
                f.qlora = bits & 2;
                f.weight_manager = bits & 4;
                f.fp8_cache_off = bits & 8;
                f.fp4_transposed_off = bits & 16;
                f.tiled_mlp = bits & 32;
                f.capturing = bits & 64;
                f.recipe = r;
                const bool refused = !fb::run_refusal(f, m).empty();
                const bool blocking = !f.lora || f.qlora || f.weight_manager || r == fb::Recipe::Other ||
                                      (m == fb::Mode::QuantizedResidentLean && r != fb::Recipe::Fp8Hybrid) ||
                                      (r == fb::Recipe::Fp8Hybrid && f.fp8_cache_off) ||
                                      (r == fb::Recipe::Nvfp4Cutlass && f.fp4_transposed_off) || f.tiled_mlp ||
                                      f.capturing;
                const bool want = m != fb::Mode::Bf16 && blocking;
                if (refused != want && why.size() < 400) {
                    why += "mode " + std::string(fb::mode_name(m)) + " recipe " + std::to_string(int(r)) + " bits " +
                           std::to_string(bits) + "; ";
                }
                ++combos;
            }
        }
    }
    report("run_refusal", why.empty() && combos == 3 * 3 * 128, why);
}

// ---- consumers -------------------------------------------------------------------------------------------------
static void check_consumers() {
    std::string why;
    using K = fb::ConsumerFacts::Kind;
    for (K kind : {K::MatmulForward, K::MatmulBackward}) {
        fb::ConsumerFacts good;
        good.kind = kind;
        good.weight_input = true;
        good.nt = true;
        good.allow_quant = true;
        good.matmul_op = true;
        if (!fb::consumer_ok(good)) why += "clean consumer refused; ";
        auto faulty = [&](auto&& mutate, const char* what) {
            fb::ConsumerFacts c = good;
            mutate(c);
            if (fb::consumer_ok(c)) why += std::string(what) + " accepted; ";
        };
        faulty([](fb::ConsumerFacts& c) { c.weight_input = false; }, "other operand");
        faulty([](fb::ConsumerFacts& c) { c.output = true; }, "output");
        faulty([](fb::ConsumerFacts& c) { c.nt = false; }, "not NT");
        faulty([](fb::ConsumerFacts& c) { c.allow_quant = false; }, "no allow_quant");
        faulty([](fb::ConsumerFacts& c) { c.matmul_op = false; }, "no matmul_op");
        faulty([](fb::ConsumerFacts& c) { c.in_tile_group = true; }, "tiled");
        faulty([](fb::ConsumerFacts& c) { c.kind = K::Other; }, "other op");
    }
    report("consumers", why.empty(), why);
}

// ---- consumer_scan ---------------------------------------------------------------------------------------------
static void check_consumer_scan() {
    std::string why;
    using T = fb::OpFacts::Type;
    int cases = 0;
    for (T type : {T::Matmul, T::MatmulBias, T::MatmulBackward, T::Other}) {
        for (int bits = 0; bits < 32; ++bits) {
            fb::OpFacts op;
            op.type = type;
            op.backward_graph = bits & 1;
            op.nt = bits & 2;
            op.allow_quant = bits & 4;
            op.matmul_op = bits & 8;
            op.in_tile_group = bits & 16;
            const bool attrs = op.nt && op.allow_quant && op.matmul_op && !op.in_tile_group;
            for (std::size_t slot = 0; slot < 4; ++slot) {
                const bool fwd = !op.backward_graph && (type == T::Matmul || type == T::MatmulBias) && slot == 1;
                const bool bwd = op.backward_graph && type == T::MatmulBackward && slot == 2;
                const bool want = (fwd || bwd) && attrs;
                if (fb::consumer_ok(fb::consumer_of_input(op, slot)) != want && why.size() < 300) {
                    why += "input type " + std::to_string(int(type)) + " bits " + std::to_string(bits) + " slot " +
                           std::to_string(slot) + "; ";
                }
                ++cases;
            }
            if (fb::consumer_ok(fb::consumer_of_output(op))) why += "an output counted as served; ";
        }
    }
    // tile_mask: inclusive ranges, clipped to the graph
    const std::vector<char> mask = fb::tile_mask(10, {{2, 4}, {8, 20}});
    const std::vector<char> want_mask = {0, 0, 1, 1, 1, 0, 0, 0, 1, 1};
    if (mask != want_mask) why += "tile_mask; ";
    // tally: a parameter with one bad consumer among good ones is not served
    fb::OpFacts good;
    good.type = T::Matmul;
    good.nt = good.allow_quant = good.matmul_op = true;
    fb::OpFacts good_bwd = good;
    good_bwd.type = T::MatmulBackward;
    good_bwd.backward_graph = true;
    fb::ConsumerTally t;
    fb::tally(t, fb::consumer_of_input(good, 1));
    fb::tally(t, fb::consumer_of_input(good_bwd, 2));
    if (t.count != 2 || !t.ok) why += "two good consumers; ";
    fb::tally(t, fb::consumer_of_input(good_bwd, 1));  // the weight read as the dgrad's other operand
    if (t.count != 3 || t.ok) why += "a bad consumer kept the tally ok; ";
    fb::tally(t, fb::consumer_of_input(good, 1));
    if (t.ok) why += "the tally recovered; ";
    report("consumer_scan", why.empty() && cases == 4 * 32 * 4, why);
}

// ---- eligibility -----------------------------------------------------------------------------------------------
static void check_eligibility() {
    std::string why;
    fb::WeightFacts clean;
    clean.bf16 = true;
    clean.rank = 2;
    clean.rows = 6144;
    clean.cols = 4096;
    clean.block_matmul = true;
    clean.quant_layer = true;
    clean.consumers = 3;  // forward, replay shares the op, dgrad
    clean.consumers_ok = true;
    clean.own_allocation = true;
    for (fb::Recipe r : {fb::Recipe::Fp8Hybrid, fb::Recipe::Nvfp4Cutlass}) {
        if (fb::ineligible_reason(clean, r) != nullptr) why += "clean weight refused; ";
    }
    struct Fault {
        const char* what;
        void (*mutate)(fb::WeightFacts&);
        fb::Recipe recipe;
    };
    const Fault faults[] = {
        {"trainable", [](fb::WeightFacts& w) { w.trainable = true; }, fb::Recipe::Fp8Hybrid},
        {"external", [](fb::WeightFacts& w) { w.external = true; }, fb::Recipe::Fp8Hybrid},
        {"alias", [](fb::WeightFacts& w) { w.storage_alias = true; }, fb::Recipe::Fp8Hybrid},
        {"fp32", [](fb::WeightFacts& w) { w.bf16 = false; }, fb::Recipe::Fp8Hybrid},
        {"rank1", [](fb::WeightFacts& w) { w.rank = 1; }, fb::Recipe::Fp8Hybrid},
        {"empty", [](fb::WeightFacts& w) { w.rows = 0; }, fb::Recipe::Fp8Hybrid},
        {"non-block", [](fb::WeightFacts& w) { w.block_matmul = false; }, fb::Recipe::Fp8Hybrid},
        {"router", [](fb::WeightFacts& w) { w.router_gate = true; }, fb::Recipe::Fp8Hybrid},
        {"shared expert", [](fb::WeightFacts& w) { w.shared_expert = true; }, fb::Recipe::Fp8Hybrid},
        {"moe qkv", [](fb::WeightFacts& w) { w.moe_qkv = true; }, fb::Recipe::Fp8Hybrid},
        {"skip_quant", [](fb::WeightFacts& w) { w.quant_layer = false; }, fb::Recipe::Fp8Hybrid},
        {"no consumer", [](fb::WeightFacts& w) { w.consumers = 0; }, fb::Recipe::Fp8Hybrid},
        {"bad consumer", [](fb::WeightFacts& w) { w.consumers_ok = false; }, fb::Recipe::Fp8Hybrid},
        {"odd fp4", [](fb::WeightFacts& w) { w.cols = 4097; }, fb::Recipe::Nvfp4Cutlass},
        {"arena", [](fb::WeightFacts& w) { w.own_allocation = false; }, fb::Recipe::Fp8Hybrid},
    };
    for (const auto& f : faults) {
        fb::WeightFacts w = clean;
        f.mutate(w);
        if (fb::ineligible_reason(w, f.recipe) == nullptr) why += std::string(f.what) + " accepted; ";
    }
    // An odd dimension is fine for FP8 (no packing).
    fb::WeightFacts odd = clean;
    odd.cols = 4097;
    if (fb::ineligible_reason(odd, fb::Recipe::Fp8Hybrid) != nullptr) why += "odd fp8 refused; ";
    report("eligibility", why.empty(), why);
}

// ---- images ----------------------------------------------------------------------------------------------------
static void check_images() {
    std::string why;
    const long shapes[][2] = {{6144, 4096}, {4096, 4096}, {24576, 4096}, {4096, 12288}, {1024, 1024}, {2, 4}};
    for (const auto& s : shapes) {
        const long n = s[0], k = s[1];
        auto none = fb::images_for(fb::Mode::Bf16, fb::Recipe::Fp8Hybrid, n, k);
        if (none.fp8_forward || none.fp8_transposed || none.fp4_forward || none.fp4_transposed) why += "bf16 builds; ";
        auto full = fb::images_for(fb::Mode::QuantizedResident, fb::Recipe::Fp8Hybrid, n, k);
        if (!full.fp8_forward || !full.fp8_transposed || full.fp4_forward || full.fp4_transposed) why += "fp8 full; ";
        auto lean = fb::images_for(fb::Mode::QuantizedResidentLean, fb::Recipe::Fp8Hybrid, n, k);
        if (!lean.fp8_forward || lean.fp8_transposed != (n == k) || lean.fp4_forward) why += "fp8 lean; ";
        auto fp4 = fb::images_for(fb::Mode::QuantizedResident, fb::Recipe::Nvfp4Cutlass, n, k);
        if (!fp4.fp4_forward || !fp4.fp4_transposed || fp4.fp8_forward || fp4.fp8_transposed) why += "fp4; ";
        auto other = fb::images_for(fb::Mode::QuantizedResident, fb::Recipe::Other, n, k);
        if (other.fp8_forward || other.fp8_transposed || other.fp4_forward || other.fp4_transposed) why += "other; ";
    }
    report("images", why.empty(), why);
}

// ---- lean_dgrad_layout -----------------------------------------------------------------------------------------
static void check_lean_dgrad_layout() {
    std::string why;
    for (long n = 1; n <= 40; ++n) {
        for (long k = 1; k <= 40; ++k) {
            for (fb::Mode m : {fb::Mode::QuantizedResident, fb::Mode::QuantizedResidentLean}) {
                const fb::Images im = fb::images_for(m, fb::Recipe::Fp8Hybrid, n, k);
                // dispatch_matmul_backward: mFP8CacheT first; then (T35 or T114) the forward image when
                // forward_image_serves_dgrad holds.
                long img_rows = -1, img_cols = -1;
                if (im.fp8_transposed) {
                    img_rows = k;
                    img_cols = n;
                } else if (im.fp8_forward && surogate_fork::fp8_frozen::forward_image_serves_dgrad(n, k)) {
                    img_rows = n;
                    img_cols = k;
                }
                if (img_rows < 0) {
                    why += "no dgrad image " + std::to_string(n) + "x" + std::to_string(k) + "; ";
                    continue;
                }
                // The recipe (FP8HybridRecipe::backward_matmul) reads a (K,N) image as W^T and transposes an (N,K)
                // one; a square forward image would be read as W^T untransposed. The image picked here is W^T when
                // it comes from mFP8CacheT, so the recipe's reading is right iff it is (K,N)-from-W^T or (N,K)
                // with N != K.
                const bool from_wt = im.fp8_transposed;
                const bool recipe_reads_as_wt = img_rows == k && img_cols == n;
                const bool right = from_wt ? recipe_reads_as_wt : (!recipe_reads_as_wt && img_rows == n);
                if (!right || !fb::fp8_dgrad_image_ok(true, img_rows, img_cols, n, k)) {
                    why += "wrong layout " + std::to_string(n) + "x" + std::to_string(k) + "; ";
                }
            }
        }
    }
    report("lean_dgrad_layout", why.empty(), why.substr(0, 400));
}

// ---- served ----------------------------------------------------------------------------------------------------
static void check_served() {
    std::string why;
    for (unsigned bits = 0; bits < (1u << 10); ++bits) {
        fb::ServeFacts f;
        f.allow_fp8 = bits & 1;
        f.fp8_caps = bits & 2;
        f.fp8_matmul_caps = bits & 4;
        f.fp8_buffer = bits & 8;
        f.fp8_image = bits & 16;
        f.allow_fp4 = bits & 32;
        f.fp4_caps = bits & 64;
        f.fp4_matmul_caps = bits & 128;
        f.fp4_cutlass = bits & 256;
        f.fp4_image = bits & 512;
        // FP8HybridRecipe: !(allow_fp8 && caps && matmul caps) -> BF16 GEMM on ctx.weight; no buffer -> throw;
        // a cached E4M3 image -> no read of ctx.weight. NVFP4Recipe: !(allow_fp4 && caps && matmul caps) -> BF16
        // GEMM; CUBLASLT backend -> cuDNN path quantizing ctx.weight; CUTLASS with cached data/scales/amax -> no read.
        const bool fp8 = (bits & 31u) == 31u;
        const bool fp4 = (bits & 992u) == 992u;
        if (fb::served(f) != (fp8 || fp4)) why += std::to_string(bits) + " ";
    }
    report("served", why.empty(), why.substr(0, 400));
}

// ---- serve_facts -----------------------------------------------------------------------------------------------
static void check_serve_facts() {
    std::string why;
    const long n = 6144, k = 4096;
    struct Img {
        bool data, e4m3;
        int rank;
        long rows, cols;
    };
    const Img imgs[] = {
        {false, true, 2, k, n},  // no image
        {true, true, 2, n, k},   // forward (N,K)
        {true, true, 2, k, n},   // W^T (K,N)
        {true, false, 2, k, n},  // wrong dtype
        {true, true, 1, n * k, 0},
        {true, true, 2, n, n},  // a shape neither layout has
        {true, true, 2, k, k},
    };
    int cases = 0;
    for (bool backward : {false, true}) {
        for (const auto& img : imgs) {
            for (unsigned bits = 0; bits < (1u << 11); ++bits) {
                fb::CallFacts c;
                c.backward = backward;
                c.c_out = n;
                c.c_in = k;
                c.cached_fp8 = img.data;
                c.cached_e4m3 = img.e4m3;
                c.cached_rank = img.rank;
                c.cached_rows = img.rows;
                c.cached_cols = img.cols;
                c.allow_fp8 = bits & 1;
                c.fp8_op_cap = bits & 2;
                c.fp8_matmul_cap = bits & 4;
                c.fp8_buffer = bits & 8;
                c.allow_fp4 = bits & 16;
                c.fp4_op_cap = bits & 32;
                c.fp4_matmul_cap = bits & 64;
                c.fp4_cutlass = bits & 128;
                c.fp4_data = bits & 256;
                c.fp4_scales = bits & 512;
                c.fp4_amax = bits & 1024;
                // FP8HybridRecipe: the gate, then the buffer, then the image the direction can read without
                // ctx.weight (forward: E4M3 image; dgrad: (K,N) as W^T or (N,K) transposed per call).
                const bool e4m3 = img.data && img.e4m3 && img.rank == 2;
                const bool fp8_img =
                    backward ? e4m3 && ((img.rows == k && img.cols == n) || (img.rows == n && img.cols == k)) : e4m3;
                const bool fp8 = (bits & 15u) == 15u && fp8_img;
                // NVFP4Recipe: the gate, the CUTLASS backend, all three cached parts.
                const bool fp4 = (bits & 2032u) == 2032u;
                if (fb::served(fb::serve_facts(c)) != (fp8 || fp4) && why.size() < 300) {
                    why += std::string(backward ? "dgrad" : "fwd") + " img " + std::to_string(img.rows) + "x" +
                           std::to_string(img.cols) + " bits " + std::to_string(bits) + "; ";
                }
                ++cases;
            }
        }
    }
    report("serve_facts", why.empty() && cases == 2 * 7 * 2048, why);
}

// ---- convert_point ---------------------------------------------------------------------------------------------
static void check_convert_point() {
    std::string why;
    for (int bits = 0; bits < 16; ++bits) {
        const bool at_compile = bits & 1, graphs = bits & 2, arenas = bits & 4, contents = bits & 8;
        const fb::ConvertPoint p = fb::convert_point(at_compile, graphs, arenas, contents);
        const fb::ConvertPoint want = !at_compile          ? fb::ConvertPoint::AtFirstForward
                                      : (!graphs || arenas) ? fb::ConvertPoint::NotYet
                                      : contents            ? fb::ConvertPoint::AtCompile
                                                            : fb::ConvertPoint::ReleaseBeforeFill;
        if (p != want) why += std::to_string(bits) + " ";
    }
    // the trainer's order: the first compile (inside the constructor) sees no contents
    if (fb::convert_point(true, true, false, false) != fb::ConvertPoint::ReleaseBeforeFill) why += "trainer order; ";
    report("convert_point", why.empty(), why);
}

// ---- first_step_peak -------------------------------------------------------------------------------------------
static void check_first_step_peak() {
    std::string why;
    // Qwen3-8B nvfp4 (skip_quant_last_layers=4): 128 weights, 12.35 GB BF16 freed, 6.95 GB of images; arenas of the
    // recompute: false run at 2048 tokens, 11.2 GB (5.47 MB/token, estimate).
    std::vector<fb::ConversionStep> steps;
    const long shapes[][2] = {{6144, 4096}, {4096, 4096}, {24576, 4096}, {4096, 12288}};
    for (int layer = 0; layer < 32; ++layer) {
        for (const auto& s : shapes) {
            fb::ConversionStep st;
            st.bf16 = fb::bf16_bytes(s[0], s[1]);
            st.images =
                fb::image_bytes(fb::images_for(fb::Mode::QuantizedResident, fb::Recipe::Nvfp4Cutlass, s[0], s[1]),
                                s[0],
                                s[1]);
            steps.push_back(st);
        }
    }
    const fb::ConversionTotals t = fb::conversion_totals(steps);
    const std::size_t arenas = 11200000000ull;
    const long long before = fb::first_step_peak(t, arenas, /*convert_before_arenas=*/true);
    const long long after = fb::first_step_peak(t, arenas, /*convert_before_arenas=*/false);
    // conversion first: the arenas land in the freed memory, the peak is the converted state plus the arenas
    if (before != t.net + static_cast<long long>(arenas)) why += "before: not the steady state; ";
    // arenas first: the BF16 base and the arenas at once, plus the conversion's transient
    if (after != static_cast<long long>(arenas + t.peak_extra)) why += "after: not BF16 + arenas; ";
    if (after - before != static_cast<long long>(t.freed - t.allocated) + static_cast<long long>(t.peak_extra)) {
        why += "difference; ";
    }
    // without arenas the conversion's own transient is the peak
    if (fb::first_step_peak(t, 0, true) != static_cast<long long>(t.peak_extra)) why += "no arenas; ";
    std::printf("info first_step_peak Qwen3-8B nvfp4 skip_last=4, arenas 11.20 GB: conversion before the arenas "
                "%+.2f GB, after them %+.2f GB (relative to the BF16 state before the conversion)\n",
                static_cast<double>(before) / 1e9,
                static_cast<double>(after) / 1e9);
    report("first_step_peak", why.empty(), why);
}

// ---- bytes -----------------------------------------------------------------------------------------------------
static void check_bytes() {
    std::string why;
    if (fb::bf16_bytes(4096, 12288) != 4096ull * 12288 * 2) why += "bf16; ";
    if (fb::fp8_image_bytes(4096, 12288) != 4096ull * 12288 + 32) why += "fp8; ";
    // compute_nvfp4_cutlass_scale_size by counting: rows rounded up to 128, scale columns ceil(cols/16) rounded to 4.
    for (long rows : {1L, 127L, 128L, 129L, 4096L, 6144L, 12288L}) {
        for (long cols : {16L, 17L, 64L, 4096L, 12288L, 24576L}) {
            long r = 0;
            while (r < rows)
                r += 128;
            long sc = 0;
            for (long c = 0; c < cols; c += 16)
                ++sc;
            while (sc % 4 != 0)
                ++sc;
            if (fb::nvfp4_scale_bytes(rows, cols) != static_cast<std::size_t>(r * sc)) {
                why += "scales " + std::to_string(rows) + "x" + std::to_string(cols) + "; ";
            }
        }
    }
    if (fb::fp4_image_bytes(4096, 4096) != 4096ull * 2048 + fb::nvfp4_scale_bytes(4096, 4096) + 4) why += "fp4; ";
    report("bytes", why.empty(), why);
}

// ---- conversion_peak and the Qwen3 arithmetic -------------------------------------------------------------------
struct Model {
    const char* name;
    long hidden, inter, layers, q_heads, kv_heads, head_dim, vocab;
    bool tied;
};

static std::vector<std::pair<long, long>> block_shapes(const Model& m) {
    const long qkv = (m.q_heads + 2 * m.kv_heads) * m.head_dim;
    return {{qkv, m.hidden}, {m.hidden, m.q_heads * m.head_dim}, {2 * m.inter, m.hidden}, {m.hidden, m.inter}};
}

static double gb(std::size_t b) {
    return static_cast<double>(b) / 1e9;
}

static void check_conversion_peak() {
    std::string why;
    const Model models[] = {
        {"Qwen3-8B", 4096, 12288, 36, 32, 8, 128, 151936, false},
        {"Qwen3-4B", 2560, 9728, 36, 32, 8, 128, 151936, true},
        {"Qwen3-0.6B", 1024, 3072, 28, 16, 8, 128, 151936, true},
    };
    for (const auto& m : models) {
        for (int skip_last : {0, 4}) {
            for (auto [mode, recipe, label] :
                 {std::tuple{fb::Mode::QuantizedResident, fb::Recipe::Fp8Hybrid, "fp8"},
                  std::tuple{fb::Mode::QuantizedResidentLean, fb::Recipe::Fp8Hybrid, "fp8-lean"},
                  std::tuple{fb::Mode::QuantizedResident, fb::Recipe::Nvfp4Cutlass, "nvfp4"}}) {
                std::vector<fb::ConversionStep> steps;
                std::size_t max_images = 0, kept_bf16 = 0, growth = 0;
                for (long layer = 0; layer < m.layers; ++layer) {
                    for (auto [n, k] : block_shapes(m)) {
                        if (layer >= m.layers - skip_last) {
                            kept_bf16 += fb::bf16_bytes(n, k);
                            continue;
                        }
                        fb::ConversionStep s;
                        s.bf16 = fb::bf16_bytes(n, k);
                        s.images = fb::image_bytes(fb::images_for(mode, recipe, n, k), n, k);
                        max_images = std::max(max_images, s.images);
                        if (s.images > s.bf16) growth += s.images - s.bf16;
                        if (s.images > s.bf16 + 64) why += std::string(m.name) + " image larger than BF16; ";
                        steps.push_back(s);
                    }
                }
                const fb::ConversionTotals t = fb::conversion_totals(steps);
                // Above the start the device holds at most one weight's images plus what earlier weights grew by
                // (FP8: 32 stats bytes per image).
                if (t.peak_extra > max_images + growth) why += "peak above one weight; ";
                if (t.net != static_cast<long long>(t.allocated) - static_cast<long long>(t.freed)) why += "net; ";
                const std::size_t head = (m.tied ? 1 : 2) * fb::bf16_bytes(m.vocab, m.hidden);
                std::printf(
                    "info %s skip_last=%d %s: BF16 released %.2f GB, images %.2f GB, resident change "
                    "%+.2f GB, conversion peak +%.3f GB; BF16 kept (skip_quant) %.2f GB; embedding/head %.2f GB\n",
                    m.name,
                    skip_last,
                    label,
                    gb(t.freed),
                    gb(t.allocated),
                    static_cast<double>(t.net) / 1e9,
                    gb(t.peak_extra),
                    gb(kept_bf16),
                    gb(head));
            }
        }
    }
    // Hand check of the 8B totals the documentation quotes: 192,937,984 block matmul parameters per layer.
    std::size_t per_layer = 0;
    for (auto [n, k] : block_shapes(models[0]))
        per_layer += static_cast<std::size_t>(n) * k;
    if (per_layer != 192937984ull) why += "8B per-layer parameter count " + std::to_string(per_layer) + "; ";
    report("conversion_peak", why.empty(), why);
}

// ---- the trainer's order of calls -----------------------------------------------------------------------------
// A device ledger driven through the calls in the order the trainer makes them (py_train.cpp main_loop: the model
// and its DslParamStore, then allocate_run_state, whose ensure_graphs_compiled compiles both graphs and allocates
// the phase arenas; Python's import_weights or init_weights after the constructor; the first forward primes), with
// the policy functions deciding each weight at each call. test_frozen_base_storage.py pins that order in the sources.
struct Ledger {
    long long level = 0, peak = 0;
    void alloc(std::size_t b) {
        level += static_cast<long long>(b);
        peak = std::max(peak, level);
    }
    void free(std::size_t b) {
        level -= static_cast<long long>(b);
    }
};

struct SimWeight {
    long rows = 0, cols = 0;
    bool quant_layer = true;  // the only eligibility fact that varies here (skip_quant_last_layers)
    bool storage = false;     // holds its BF16 storage
    bool written = false;     // its values were written (into the storage or a transient buffer)
    bool images = false;      // its images exist and are built from its values
    std::size_t image_alloc = 0;  // bytes of image buffers allocated for it (reused by a second fill)
};

struct SimSetup {
    fb::Mode mode = fb::Mode::Bf16;
    fb::Recipe recipe = fb::Recipe::Fp8Hybrid;
    std::size_t other = 0;       // embedding, head, norms: allocated at construction, never deferred
    std::size_t arenas = 0;      // the phase arenas of the first compile
    std::size_t step_extra = 0;  // what the first step allocates beyond the arenas (optimizer state, workspaces)
    bool upstream_primes = false;  // the first forward primes the images of the quantized weights that keep BF16
    bool import_first = false;     // another order: the weights are written before the first compile
    int fail_at = -1;              // the fill throws at this weight (after its buffer is allocated)
};

struct SimResult {
    long long construction = 0, after_compile = 0, import_peak = 0, after_import = 0, steady = 0, peak = 0;
    std::size_t released = 0, transient = 0, largest_transient = 0, unserved = 0;
    bool threw = false;
};

static std::vector<SimWeight> sim_weights(const Model& m, int skip_last) {
    std::vector<SimWeight> ws;
    for (long layer = 0; layer < m.layers; ++layer) {
        for (auto [n, k] : block_shapes(m)) {
            SimWeight w;
            w.rows = n;
            w.cols = k;
            w.quant_layer = layer < m.layers - skip_last;
            ws.push_back(w);
        }
    }
    return ws;
}

static std::size_t sim_images(const SimSetup& s, const SimWeight& w) {
    return fb::image_bytes(fb::images_for(s.mode == fb::Mode::Bf16 ? fb::Mode::QuantizedResident : s.mode,
                                          s.recipe,
                                          w.rows,
                                          w.cols),
                           w.rows,
                           w.cols);
}

static bool sim_released(const SimSetup& s, const SimWeight& w) {
    return s.mode != fb::Mode::Bf16 && !w.storage;
}

/// One fill (import_weights or init_weights) of every weight, the Filler's steps.
static void sim_fill(const SimSetup& s, std::vector<SimWeight>& ws, bool converted, Ledger& d, SimResult& r) {
    long long start = d.level;
    for (std::size_t i = 0; i < ws.size(); ++i) {
        SimWeight& w = ws[i];
        switch (fb::fill_target(sim_released(s, w), converted)) {
            case fb::FillTarget::Param: w.written = true; break;
            case fb::FillTarget::Allocate:
                d.alloc(fb::bf16_bytes(w.rows, w.cols));
                w.storage = true;
                w.written = true;
                break;
            case fb::FillTarget::Transient: {
                const std::size_t buf = fb::bf16_bytes(w.rows, w.cols);
                d.alloc(buf);
                if (static_cast<int>(i) == s.fail_at) {
                    d.free(buf);  // ~Filler; the weights from here on stay released without images
                    r.threw = true;
                    r.import_peak = d.peak - start;
                    return;
                }
                w.images = false;  // fork_frozen_base_fill resets, then builds into the same buffers
                const std::size_t img = sim_images(s, w);
                if (w.image_alloc == 0) {
                    d.alloc(img);
                    w.image_alloc = img;
                }
                w.images = true;
                w.written = true;
                d.free(buf);
                ++r.transient;
                r.largest_transient = std::max(r.largest_transient, buf);
                break;
            }
        }
    }
    r.import_peak = d.peak - start;
}

static SimResult simulate(const SimSetup& s, const Model& m, int skip_last, std::vector<SimWeight>* out = nullptr) {
    SimResult r;
    Ledger d;
    std::vector<SimWeight> ws = sim_weights(m, skip_last);
    // the model and its parameter store
    d.alloc(s.other);
    for (auto& w : ws) {
        if (!fb::deferred_at_construction(s.mode, true, true, true, 2, true, false, false)) {
            d.alloc(fb::bf16_bytes(w.rows, w.cols));
            w.storage = true;
        }
    }
    r.construction = d.level;
    bool written = false;
    if (s.import_first) {
        sim_fill(s, ws, /*converted=*/false, d, r);
        written = true;
    }
    // allocate_run_state -> ensure_graphs_compiled -> compile_graphs: the hook, then the arenas
    bool converted = false;
    if (s.mode != fb::Mode::Bf16) {
        const fb::ConvertPoint at = fb::convert_point(true, true, false, written);
        if (at == fb::ConvertPoint::AtCompile || at == fb::ConvertPoint::ReleaseBeforeFill) {
            for (auto& w : ws) {
                switch (fb::compile_action(w.quant_layer, w.storage, written)) {
                    case fb::CompileAction::Keep: break;
                    case fb::CompileAction::Allocate:
                        d.alloc(fb::bf16_bytes(w.rows, w.cols));
                        w.storage = true;
                        break;
                    case fb::CompileAction::BuildAndFree:
                        if (w.image_alloc == 0) {
                            w.image_alloc = sim_images(s, w);
                            d.alloc(w.image_alloc);
                        }
                        w.images = true;
                        d.free(fb::bf16_bytes(w.rows, w.cols));
                        w.storage = false;
                        break;
                    case fb::CompileAction::Free:
                        d.free(fb::bf16_bytes(w.rows, w.cols));
                        w.storage = false;
                        break;
                    case fb::CompileAction::StayReleased: break;
                }
                if (!w.storage) ++r.released;
            }
            converted = true;
        }
    }
    d.alloc(s.arenas);
    r.after_compile = d.level;
    if (!s.import_first) sim_fill(s, ws, converted, d, r);
    r.after_import = d.level;
    // the first forward: upstream's priming of the quantized weights that keep BF16 (released ones are skipped)
    if (!r.threw) {
        for (auto& w : ws) {
            if (s.upstream_primes && w.quant_layer && w.storage && w.image_alloc == 0) {
                w.image_alloc = sim_images(s, w);
                d.alloc(w.image_alloc);
                w.images = true;
            }
        }
        d.alloc(s.step_extra);
        r.steady = d.level;
    }
    for (const auto& w : ws) {
        if (sim_released(s, w) && !w.images) ++r.unserved;
    }
    r.peak = d.peak;
    if (out) *out = ws;
    return r;
}

static void check_trainer_order() {
    std::string why;
    const Model m8{"Qwen3-8B", 4096, 12288, 36, 32, 8, 128, 151936, false};
    const std::size_t other = 2 * fb::bf16_bytes(m8.vocab, m8.hidden);  // embedding and head, 2.49 GB
    auto gbs = [](long long b) { return static_cast<double>(b) / 1e9; };

    // Upstream written out (mode bf16): every byte at the same call as the simulation with the policy in bf16.
    for (auto [recipe, skip, primes] : {std::tuple{fb::Recipe::Nvfp4Cutlass, 4, true},
                                        std::tuple{fb::Recipe::Fp8Hybrid, 0, false}}) {
        SimSetup s;
        s.recipe = recipe;
        s.other = other;
        s.arenas = 11200000000ull;
        s.step_extra = 2000000000ull;
        s.upstream_primes = primes;
        const SimResult r = simulate(s, m8, skip);
        std::size_t bf16 = 0, img = 0;
        for (const auto& w : sim_weights(m8, skip)) {
            bf16 += fb::bf16_bytes(w.rows, w.cols);
            if (primes && w.quant_layer) img += sim_images(s, w);
        }
        const long long want_peak = static_cast<long long>(other + bf16 + s.arenas + img + s.step_extra);
        if (r.construction != static_cast<long long>(other + bf16) || r.peak != want_peak || r.released != 0 ||
            r.transient != 0) {
            why += "bf16 is not upstream; ";
        }
    }

    // The trainer's order under the switch: nothing eligible holds BF16 beside the arenas; the fill adds at most
    // one weight's buffer above the converted state.
    struct Case {
        const char* label;
        fb::Mode mode;
        fb::Recipe recipe;
        int skip;
        bool primes;
        std::size_t arenas, extra;
    };
    const Case cases[] = {
        {"nvfp4 skip_last=4, arenas 11.20 GB (2048 tokens, recompute off)", fb::Mode::QuantizedResident,
         fb::Recipe::Nvfp4Cutlass, 4, true, 11200000000ull, 2000000000ull},
        {"nvfp4 skip_last=4, arenas 1.84 GB (B=2 x 2048, recompute on)", fb::Mode::QuantizedResident,
         fb::Recipe::Nvfp4Cutlass, 4, true, 1840000000ull, 2000000000ull},
        {"fp8 lean, arenas 1.84 GB (B=2 x 2048, recompute on)", fb::Mode::QuantizedResidentLean,
         fb::Recipe::Fp8Hybrid, 0, false, 1840000000ull, 2000000000ull},
        {"fp8, arenas 1.84 GB (B=2 x 2048, recompute on)", fb::Mode::QuantizedResident, fb::Recipe::Fp8Hybrid, 0,
         false, 1840000000ull, 2000000000ull},
    };
    for (const auto& c : cases) {
        SimSetup up;
        up.recipe = c.recipe;
        up.other = other;
        up.arenas = c.arenas;
        up.step_extra = c.extra;
        up.upstream_primes = c.primes;
        SimSetup sw = up;
        sw.mode = c.mode;
        const SimResult u = simulate(up, m8, c.skip);
        std::vector<SimWeight> ws;
        const SimResult r = simulate(sw, m8, c.skip, &ws);
        std::size_t released_bf16 = 0, kept_bf16 = 0, images = 0, largest = 0;
        for (const auto& w : ws) {
            if (w.quant_layer) {
                released_bf16 += fb::bf16_bytes(w.rows, w.cols);
                images += sim_images(sw, w);
                largest = std::max(largest, fb::bf16_bytes(w.rows, w.cols));
            } else {
                kept_bf16 += fb::bf16_bytes(w.rows, w.cols);
            }
        }
        const long long converted = static_cast<long long>(other + kept_bf16 + c.arenas + images);
        if (r.construction != static_cast<long long>(other)) why += std::string(c.label) + ": construction; ";
        if (r.after_compile != static_cast<long long>(other + kept_bf16 + c.arenas)) why += "after compile; ";
        if (r.after_import != converted) why += std::string(c.label) + ": converted state; ";
        if (r.import_peak > static_cast<long long>(images + largest)) why += "import above one buffer; ";
        if (r.unserved != 0 || r.threw) why += "unserved weights; ";
        if (r.largest_transient != largest) why += "largest buffer; ";
        // the first-step saving is the released BF16 minus the images upstream did not have, as long as the step's
        // own allocations exceed the one buffer the fill held
        const long long upstream_images = c.primes ? static_cast<long long>(images) : 0;
        const long long saving = u.peak - r.peak;
        if (c.extra >= largest &&
            saving != static_cast<long long>(released_bf16) - static_cast<long long>(images) + upstream_images) {
            why += std::string(c.label) + ": saving; ";
        }
        std::printf("info trainer_order Qwen3-8B %s, step extra %.2f GB: upstream peak %.2f GB; switch: construction "
                    "%.2f GB, after the compile %.2f GB, import +%.2f GB (largest buffer %.3f GB), peak %.2f GB, "
                    "saving %.2f GB\n",
                    c.label,
                    gbs(static_cast<long long>(c.extra)),
                    gbs(u.peak),
                    gbs(r.construction),
                    gbs(r.after_compile),
                    gbs(r.import_peak),
                    gbs(static_cast<long long>(largest)),
                    gbs(r.peak),
                    gbs(saving));
    }

    // Weights written before the first compile (another order): they take their storage back at the fill, and the
    // compile builds the images from it and frees it before the arenas (AtCompile).
    {
        SimSetup s;
        s.mode = fb::Mode::QuantizedResident;
        s.recipe = fb::Recipe::Nvfp4Cutlass;
        s.other = other;
        s.arenas = 11200000000ull;
        s.import_first = true;
        std::vector<SimWeight> ws;
        const SimResult r = simulate(s, m8, 4, &ws);
        std::size_t images = 0, kept = 0;
        for (const auto& w : ws) {
            if (w.quant_layer) images += sim_images(s, w);
            else kept += fb::bf16_bytes(w.rows, w.cols);
        }
        if (r.unserved != 0 || r.transient != 0) why += "import first: unserved; ";
        if (r.after_compile != static_cast<long long>(other + kept + images + s.arenas)) why += "import first: state; ";
    }

    // A fill that throws in the middle: the buffer goes, the earlier weights keep their images, the later ones stay
    // released without images (their GEMMs throw); a second fill completes them and allocates no image twice.
    {
        SimSetup s;
        s.mode = fb::Mode::QuantizedResidentLean;
        s.recipe = fb::Recipe::Fp8Hybrid;
        s.other = other;
        s.arenas = 1840000000ull;
        s.fail_at = 70;
        std::vector<SimWeight> ws;
        SimResult r = simulate(s, m8, 0, &ws);
        std::size_t built = 0;
        for (int i = 0; i < 70; ++i)
            built += sim_images(s, ws[static_cast<std::size_t>(i)]);
        if (!r.threw || r.unserved != ws.size() - 70) why += "failure: unserved count; ";
        if (r.after_import != static_cast<long long>(other + s.arenas + built)) why += "failure: leaked buffer; ";
        Ledger d;
        d.level = r.after_import;
        d.peak = d.level;
        SimResult again;
        s.fail_at = -1;
        sim_fill(s, ws, /*converted=*/true, d, again);
        std::size_t all = 0;
        for (const auto& w : ws)
            all += sim_images(s, w);
        std::size_t unserved = 0;
        for (const auto& w : ws)
            unserved += sim_released(s, w) && !w.images;
        if (unserved != 0 || d.level != static_cast<long long>(other + s.arenas + all)) why += "second fill; ";
    }

    // deferred_at_construction covers every eligible weight (the compile can only allocate, never find an eligible
    // weight with storage it would have to free before the arenas), and nothing in mode bf16
    for (int bits = 0; bits < (1 << 7); ++bits) {
        const bool frozen = bits & 1, local = bits & 2, bf16 = bits & 4, rank2 = bits & 8, block = bits & 16,
                   router = bits & 32, shared = bits & 64;
        fb::WeightFacts w;
        w.trainable = !frozen;
        w.external = !local;
        w.bf16 = bf16;
        w.rank = rank2 ? 2 : 3;
        w.rows = 64;
        w.cols = 64;
        w.block_matmul = block;
        w.router_gate = router;
        w.shared_expert = shared;
        w.quant_layer = true;
        w.consumers = 1;
        w.consumers_ok = true;
        w.own_allocation = true;
        const bool eligible = fb::ineligible_reason(w, fb::Recipe::Fp8Hybrid) == nullptr;
        const bool deferred = fb::deferred_at_construction(fb::Mode::QuantizedResident, frozen, local, bf16,
                                                           w.rank, block, router, shared);
        if (eligible && !deferred) why += "eligible not deferred " + std::to_string(bits) + "; ";
        if (fb::deferred_at_construction(fb::Mode::Bf16, frozen, local, bf16, w.rank, block, router, shared)) {
            why += "bf16 defers; ";
        }
    }
    report("trainer_order", why.empty(), why);
}

// ---- compile_action and fill_target ------------------------------------------------------------------------------
static void check_compile_and_fill() {
    std::string why;
    for (int bits = 0; bits < 8; ++bits) {
        const bool eligible = bits & 1, storage = bits & 2, written = bits & 4;
        const fb::CompileAction a = fb::compile_action(eligible, storage, written);
        fb::CompileAction want;
        if (!eligible || (written && !storage)) want = storage ? fb::CompileAction::Keep : fb::CompileAction::Allocate;
        else if (written) want = fb::CompileAction::BuildAndFree;
        else want = storage ? fb::CompileAction::Free : fb::CompileAction::StayReleased;
        if (a != want) why += "compile " + std::to_string(bits) + "; ";
        // never frees values that were written without building their images first
        if (written && a == fb::CompileAction::Free) why += "frees written values; ";
    }
    if (fb::fill_target(false, false) != fb::FillTarget::Param || fb::fill_target(false, true) != fb::FillTarget::Param ||
        fb::fill_target(true, true) != fb::FillTarget::Transient ||
        fb::fill_target(true, false) != fb::FillTarget::Allocate) {
        why += "fill_target; ";
    }
    // transient_fill_totals: the images stay, the buffers go; the peak is the images so far plus one buffer and
    // its images
    std::vector<fb::ConversionStep> steps = {{200, 100}, {100, 50}, {300, 150}};
    const fb::ConversionTotals t = fb::transient_fill_totals(steps);
    if (t.net != 300 || t.allocated != 300 || t.freed != 0 || t.peak_extra != 150 + 300 + 150) why += "fill totals; ";
    report("compile_and_fill", why.empty(), why);
}

int main() {
    check_mode_parse();
    check_run_refusal();
    check_consumers();
    check_consumer_scan();
    check_eligibility();
    check_images();
    check_lean_dgrad_layout();
    check_served();
    check_serve_facts();
    check_convert_point();
    check_first_step_peak();
    check_bytes();
    check_conversion_peak();
    check_compile_and_fill();
    check_trainer_order();
    return g_failures;
}
