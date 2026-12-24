"""Ledger topic T130 (keep the qkv, attention-output and gate/up projection outputs for the recompute replay), no GPU.

With SUROGATE_FORK_KEEP_GEMM=1 the training forward copies the outputs of the planned projections into per-layer
slots, and replay_layer_forward binds them as the ops' outputs instead of running those GEMMs and their LoRA
forwards (surogate_fork/keep_gemm.h; the executor side is fork/native/src/keep_gemm_dispatch.cpp).

The probe compiles the header (with T117's Book, which keeps the slots) and checks:
- the switch and the margin variable refuse malformed values; the margin rule is T93's/T117's;
- which ops are keepable (plain qkv/att_out/up matmuls and the fused matmul+SwiGLU's `up`, not the gate, the down,
  matmuls with a bias, grouped LoRA, ops without tensor ids), and the run conditions (BF16 forward only);
- the greedy plan: never over the budget for a sweep of budgets, the order by FLOP per byte (att_out first for
  Qwen3-0.6B), and the Qwen3-0.6B one-row-32k case: 16.75 GiB keeps att_out on all 28 layers and qkv + gate/up on
  24 (the analysis' numbers), which removes 88% of the replay's GEMM FLOP (2.31e13 per row; estimate);
- a real-order run: the first training forward plans and records layer by layer in graph order, the replay
  restores in reverse order exactly the planned outputs, an evaluation invalidates, the next training forward
  records again, a capture before the first record poisons, a refused allocation stays recomputed;
- several matmuls of one kind in a layer (Qwen3.5/3.6's separate q, k, v and lin_in_proj_qkv/z, all MatmulOp::QKV)
  get one slot each, and the replay binds every op to the block its own forward wrote (tagged host blocks);
- the packed-row order with CUDA graphs on: the prepare step allocates outside any capture, the first record runs
  inside a captured split-attention segment and the replay restores inside a capture, for two steps; without the
  prepare step the same order poisons every output;
- evaluation and scoring forwards between replayed training forwards (real order of a packed split-attention run):
  with the prepare step's rearm every later restore hits and reads that step's block, without it none does (the
  eval's or the scoring pass's invalidation stuck); a training replay of segments an evaluation captured restores
  nothing (without the rearm: the previous step's block);
- GraphExecutor's shared graphs (mGraphB's first reset, capture only when absent) with evaluations: when an
  evaluation captures the graphs a training forward would replay, fork_keep_gemm_recapture has them captured again
  (without it every later restore misses), never restores a stale block, and resets at most once per evaluation
  capture (random orders);
- a scoring pass of the base model in a LoRA run (LoRA state detached) leaves prepare before its "no LoRA" line.
Pins: the prepare call in GraphExecutor::execute_forward (outside capture, after the eager priming, before the ops
run), record/restore keyed by the op's own slot, T121's free-memory note naming T130's slots.
The pins check the hunks in matmul.cpp, matmul_swiglu.cpp, compiled_ops_execute.cpp, compiled_ops.h, the CMake
line and the DSL premise (the three outputs are share_policy when_recomputed). Step time, memory and bit-identical
gradients are GPU-unverified: the 5090 check is fork/card/experiments.toml T130-long.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
INCLUDE = REPO / "fork/native/include"
MATMUL = REPO / "csrc/src/runtime/ops/matmul.cpp"
MATMUL_SWIGLU = REPO / "csrc/src/runtime/ops/matmul_swiglu.cpp"
EXECUTE = REPO / "csrc/src/runtime/executor/compiled_ops_execute.cpp"
COMPILED_OPS_H = REPO / "csrc/src/runtime/executor/compiled_ops.h"
DISPATCH = REPO / "fork/native/src/keep_gemm_dispatch.cpp"
CMAKE = REPO / "fork/native/cmake/fork_native.cmake"
ATTENTION_PY = REPO / "surogate/dsl/modules/attention.py"
MLP_PY = REPO / "surogate/dsl/modules/mlp.py"

PROBE = r"""
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include "surogate_fork/keep_attention.h"
#include "surogate_fork/keep_gemm.h"
namespace ka = surogate_fork::keep_attention;
namespace kg = surogate_fork::keep_gemm;
static int bad = 0;
#define EXPECT(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)
static bool throws_switch(const char* v) { try { kg::parse_switch(v); } catch (const std::invalid_argument&) { return true; } return false; }
static bool throws_margin(const char* v) { try { kg::margin_bytes(1, v); } catch (const std::invalid_argument&) { return true; } return false; }

// Qwen3-0.6B: hidden 1024, 16 q heads and 8 kv heads of 128, intermediate 3072, 28 layers; one 32k row.
static std::vector<kg::Candidate> qwen3_06b(long BT) {
    std::vector<kg::Candidate> c;
    for (int L = 0; L < 28; ++L) {  // graph order: qkv, att_out, up
        c.push_back({L, kg::kQKV, std::size_t(BT) * 4096 * 2, 1024, 2});
        c.push_back({L, kg::kAttnOut, std::size_t(BT) * 1024 * 2, 2048, 2});
        c.push_back({L, kg::kMLPUp, std::size_t(BT) * 6144 * 2, 1024, 2});
    }
    return c;
}

int main() {
    const std::size_t G = std::size_t(1) << 30, M = std::size_t(1) << 20;
    EXPECT(!kg::parse_switch(nullptr));
    EXPECT(!kg::parse_switch(""));
    EXPECT(!kg::parse_switch("0"));
    EXPECT(!kg::parse_switch("off"));
    EXPECT(kg::parse_switch("1"));
    EXPECT(kg::parse_switch("on"));
    EXPECT(throws_switch("auto"));
    EXPECT(throws_switch("true"));
    EXPECT(throws_switch("2"));
    EXPECT(throws_switch(" 1"));
    EXPECT(kg::margin_bytes(32 * G, nullptr) == 2 * G);
    EXPECT(kg::margin_bytes(80 * G, nullptr) == 80 * G / 100 * 6);
    EXPECT(kg::margin_bytes(32 * G, "512") == 512 * M);
    EXPECT(kg::margin_bytes(32 * G, "0") == 0);
    EXPECT(throws_margin("-1"));
    EXPECT(throws_margin("2GiB"));
    EXPECT(kg::fits(6 * G, 3 * G, 2 * G));
    EXPECT(!kg::fits(4 * G, 3 * G, 2 * G));
    EXPECT(kg::budget(10 * G, 2 * G, 3 * G) == 5 * G);
    EXPECT(kg::budget(4 * G, 2 * G, 3 * G) == 0);

    // Keepable ops.
    kg::OpFacts f; f.plain_matmul = true; f.outputs = 1; f.layer = 3;
    for (int k = 0; k < 3; ++k) { auto x = f; x.matmul_op = k; EXPECT(kg::keepable_kind(x) == k); EXPECT(kg::kept_output(x) == 0); }
    { auto x = f; x.matmul_op = -1; EXPECT(kg::keepable_kind(x) == -1); }               // down, LM head, router
    { auto x = f; x.matmul_op = kg::kMLPUp; x.gate_weight = true; EXPECT(kg::keepable_kind(x) == -1); }
    { auto x = f; x.matmul_op = kg::kQKV; x.grouped_lora = true; EXPECT(kg::keepable_kind(x) == -1); }
    { auto x = f; x.matmul_op = kg::kQKV; x.outputs = -1; EXPECT(kg::keepable_kind(x) == -1); }
    { auto x = f; x.matmul_op = kg::kQKV; x.layer = -1; EXPECT(kg::keepable_kind(x) == -1); }
    { auto x = f; x.matmul_op = kg::kQKV; x.plain_matmul = false; EXPECT(kg::keepable_kind(x) == -1); }  // MatmulBias
    kg::OpFacts sw; sw.fused_swiglu = true; sw.outputs = 2; sw.layer = 0; sw.matmul_op = kg::kMLPUp;
    EXPECT(kg::keepable_kind(sw) == kg::kMLPUp);
    EXPECT(kg::kept_output(sw) == 1);
    { auto x = sw; x.matmul_op = kg::kQKV; EXPECT(kg::keepable_kind(x) == -1); }
    { auto x = sw; x.outputs = 1; EXPECT(kg::keepable_kind(x) == -1); }
    kg::RunFacts r;
    EXPECT(kg::run_allows(r));
    { auto x = r; x.fp8_or_fp4_forward = true; EXPECT(!kg::run_allows(x)); }
    { auto x = r; x.fp8_delayed_scaling = true; EXPECT(!kg::run_allows(x)); }
    { auto x = r; x.weight_manager = true; EXPECT(!kg::run_allows(x)); }
    { auto x = r; x.tiled_mlp = true; EXPECT(!kg::run_allows(x)); }
    { auto x = r; x.full_finetune = true; EXPECT(!kg::run_allows(x)); }  // optimizer state comes after the forward
    // the "off in this run" reason, and no Store (so no poisoning and no poison line) where the run keeps T130 off
    EXPECT(kg::off_reason(r) == nullptr);
    { auto x = r; x.fp8_or_fp4_forward = true; EXPECT(std::string(kg::off_reason(x)) == "FP8/FP4 forward recipe"); }
    { auto x = r; x.fp8_delayed_scaling = true; EXPECT(std::string(kg::off_reason(x)) == "FP8 delayed scaling"); }
    { auto x = r; x.full_finetune = true; x.fp8_or_fp4_forward = true; EXPECT(std::string(kg::off_reason(x)) == "no LoRA"); }
    EXPECT(!kg::record_needs_store(false, true, false) && !kg::record_needs_store(false, false, true));
    EXPECT(kg::record_needs_store(true, true, false) && kg::record_needs_store(true, false, true));
    EXPECT(!kg::record_needs_store(true, false, false));
    // the poison line once per Store: a second Store (another executor) still reports its own poisoning
    EXPECT(kg::poison_note_due(false, 0, 1) && !kg::poison_note_due(true, 0, 1) && !kg::poison_note_due(false, 1, 1));
    // T117's route with the switch as minimum row length 1.
    ka::RouteInputs in; in.min_row_len = 1; in.row_len = 1; in.recompute = true; in.training_forward = true;
    EXPECT(ka::route(in) == ka::Route::Record);
    { auto x = in; x.in_replay = true; EXPECT(ka::route(x) == ka::Route::Restore); }
    { auto x = in; x.recompute = false; EXPECT(ka::route(x) == ka::Route::Off); }
    { auto x = in; x.chunked = true; EXPECT(ka::route(x) == ka::Route::Off); }
    { auto x = in; x.parity = true; EXPECT(ka::route(x) == ka::Route::Off); }
    { auto x = in; x.training_forward = false; EXPECT(ka::route(x) == ka::Route::Off); }

    // The plan never exceeds its budget and is greedy by FLOP per byte.
    const long BT = 32768;
    const auto cands = qwen3_06b(BT);
    std::size_t prev_total = 0;
    for (std::size_t b = 0; b <= 24 * G; b += 64 * M) {
        const auto keep = kg::plan(cands, b);
        std::size_t total = 0; int att = 0;
        for (std::size_t i = 0; i < cands.size(); ++i) if (keep[i]) { total += cands[i].bytes; att += cands[i].kind == kg::kAttnOut; }
        EXPECT(total <= b);
        EXPECT(total >= prev_total);  // more budget never keeps less
        prev_total = total;
        // att_out (2*2048/2 FLOP per byte) is taken before any qkv/up (2*1024/2) while it fits
        if (b >= 28 * cands[1].bytes) EXPECT(att == 28);
    }
    {
        // Ties by layer then kind: with room for one layer of qkv + up after att_out, it is layer 0.
        const auto keep = kg::plan(cands, 28 * cands[1].bytes + cands[0].bytes + cands[2].bytes);
        EXPECT(keep[0] && keep[2] && !keep[3] && !keep[5]);
    }
    const std::size_t budget = G * 1675 / 100;  // 16.75 GiB
    const auto keep = kg::plan(cands, budget);
    kg::Plan plan; plan.set(cands, keep);
    int qkv = 0, att = 0, up = 0, last_qkv_layer = -1;
    double flop_all = 0, flop_kept = 0;
    for (std::size_t i = 0; i < cands.size(); ++i) {
        const double fl = 2.0 * cands[i].in_features * (cands[i].bytes / 2);  // 2*K per output element
        flop_all += fl;
        if (!keep[i]) continue;
        flop_kept += fl;
        if (cands[i].kind == kg::kQKV) { ++qkv; last_qkv_layer = cands[i].layer; }
        if (cands[i].kind == kg::kAttnOut) ++att;
        if (cands[i].kind == kg::kMLPUp) ++up;
    }
    EXPECT(plan.planned());
    EXPECT(plan.keeps(0, kg::kAttnOut) && plan.keeps(27, kg::kAttnOut));
    EXPECT(plan.keeps(23, kg::kQKV) && plan.keeps(23, kg::kMLPUp) && !plan.keeps(24, kg::kQKV) && !plan.keeps(24, kg::kMLPUp));
    std::printf("plan06 att=%d qkv=%d up=%d last_qkv_layer=%d bytes=%zu count=%d\n", att, qkv, up, last_qkv_layer,
                plan.bytes(), plan.count());
    std::printf("flop06 all=%.6e kept=%.6e\n", flop_all, flop_kept);

    // A real-order run, as keep_gemm_dispatch.cpp drives the Book (index = slot_index(layer, kind)).
    ka::Book book;
    std::size_t allocated = 0;
    std::vector<char> block(1);  // host stand-in for the device blocks
    auto alloc_ok = [&](std::size_t want) -> void* { allocated += want; return block.data(); };
    auto alloc_refused = [&](std::size_t) -> void* { return nullptr; };
    auto forward = [&](bool capturing, bool eval) {
        for (const auto& c : cands) {  // graph order
            const int idx = kg::slot_index(c.layer, c.kind);
            if (eval) { book.eval_forward(idx); continue; }
            if (!plan.keeps(c.layer, c.kind)) continue;
            ka::Slot* s = book.slot_for_record(idx, c.bytes, 0, capturing, alloc_ok);
            if (s) book.mark_recorded(*s, c.bytes, 0);
        }
    };
    auto replay_restores = [&]() {
        int n = 0;
        for (auto it = cands.rbegin(); it != cands.rend(); ++it) {  // backward: last layer first
            const ka::Slot* s = book.slot_for_restore(kg::slot_index(it->layer, it->kind), it->bytes, 0, false);
            EXPECT((s != nullptr) == plan.keeps(it->layer, it->kind));
            n += s != nullptr;
        }
        return n;
    };
    forward(false, false);
    EXPECT(allocated == plan.bytes());
    EXPECT(replay_restores() == plan.count());
    forward(false, true);  // an evaluation
    int after_eval = 0;
    for (const auto& c : cands) after_eval += book.slot_for_restore(kg::slot_index(c.layer, c.kind), c.bytes, 0, false) != nullptr;
    EXPECT(after_eval == 0);
    forward(false, false);
    EXPECT(allocated == plan.bytes());  // the blocks are reused
    EXPECT(replay_restores() == plan.count());
    // A capture before any slot exists records nothing and poisons: never restored afterwards.
    ka::Book book2;
    ka::Slot* s0 = book2.slot_for_record(kg::slot_index(0, kg::kQKV), cands[0].bytes, 0, true, alloc_ok);
    EXPECT(s0 == nullptr);
    s0 = book2.slot_for_record(kg::slot_index(0, kg::kQKV), cands[0].bytes, 0, false, alloc_ok);
    EXPECT(s0 == nullptr);  // a poisoned output gets no block later either
    EXPECT(book2.slot_for_restore(kg::slot_index(0, kg::kQKV), cands[0].bytes, 0, false) == nullptr);
    EXPECT(book2.poisoned_layers() == 1);
    // A refused allocation is not retried: the output stays recomputed.
    ka::Book book3;
    EXPECT(book3.slot_for_record(kg::slot_index(1, kg::kMLPUp), cands[5].bytes, 0, false, alloc_refused) == nullptr);
    EXPECT(book3.slot_for_record(kg::slot_index(1, kg::kMLPUp), cands[5].bytes, 0, false, alloc_ok) == nullptr);
    // Slot indices of different (layer, kind, ordinal) never collide.
    EXPECT(kg::slot_index(1, 0) == kg::slot_index(0, 2, kg::kMaxPerKind - 1) + 1);

    // Several matmuls of one kind in a layer (Qwen3.5/3.6: separate q, k, v projections in a full-attention layer,
    // lin_in_proj_qkv and lin_in_proj_z in a linear-attention one, all MatmulOp::QKV): each gets its own slot, and the
    // replay binds each op to the block its own forward wrote. k and v have the same size, so a slot shared by the
    // three would hand V to k_proj with matching sizes.
    {
        struct Op { kg::OpFacts f; std::size_t bytes; char tag; long in; };
        auto mm = [](int layer, int mop) { kg::OpFacts x; x.plain_matmul = true; x.outputs = 1; x.layer = layer; x.matmul_op = mop; return x; };
        auto swf = [](int layer) { kg::OpFacts x; x.fused_swiglu = true; x.outputs = 2; x.layer = layer; x.matmul_op = kg::kMLPUp; return x; };
        const std::size_t BTn = 32768;
        // Qwen3.5-0.8B-like shapes: hidden 1024, q+gate 2 x 8 x 256, kv 2 x 256, intermediate 3584
        std::vector<Op> ops = {
            {mm(0, kg::kQKV), BTn * 4096 * 2, 'Q', 1024}, {mm(0, kg::kQKV), BTn * 512 * 2, 'K', 1024},
            {mm(0, kg::kQKV), BTn * 512 * 2, 'V', 1024},  {mm(0, -1), 0, '-', 0},  // a norm or a view between
            {mm(0, kg::kAttnOut), BTn * 1024 * 2, 'O', 2048}, {swf(0), BTn * 7168 * 2, 'U', 1024},
            {mm(1, kg::kQKV), BTn * 6144 * 2, 'q', 1024}, {mm(1, kg::kQKV), BTn * 2048 * 2, 'z', 1024},
            {mm(1, kg::kAttnOut), BTn * 1024 * 2, 'o', 2048}, {swf(1), BTn * 7168 * 2, 'u', 1024},
        };
        std::vector<kg::OpFacts> facts;
        for (const Op& o : ops) facts.push_back(o.f);
        const std::vector<int> slots = kg::assign_slots(facts);
        EXPECT(slots[0] == kg::slot_index(0, kg::kQKV, 0));
        EXPECT(slots[1] == kg::slot_index(0, kg::kQKV, 1));
        EXPECT(slots[2] == kg::slot_index(0, kg::kQKV, 2));
        EXPECT(slots[3] == -1);
        EXPECT(slots[4] == kg::slot_index(0, kg::kAttnOut, 0) && slots[5] == kg::slot_index(0, kg::kMLPUp, 0));
        EXPECT(slots[6] == kg::slot_index(1, kg::kQKV, 0) && slots[7] == kg::slot_index(1, kg::kQKV, 1));
        int distinct = 0;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            if (slots[i] < 0) continue;
            bool dup = false;
            for (std::size_t j = 0; j < i; ++j) dup |= slots[j] == slots[i];
            distinct += !dup;
        }
        EXPECT(distinct == 9);
        // Non-contiguous layers still count per (layer, kind).
        { std::vector<kg::OpFacts> x = {mm(2, kg::kQKV), mm(3, kg::kQKV), mm(2, kg::kQKV)};
          const auto sx = kg::assign_slots(x);
          EXPECT(sx[0] == kg::slot_index(2, kg::kQKV, 0) && sx[1] == kg::slot_index(3, kg::kQKV, 0) && sx[2] == kg::slot_index(2, kg::kQKV, 1)); }
        // Past kMaxPerKind an op is not kept; the indices never collide across (layer, kind, ordinal).
        { std::vector<kg::OpFacts> x(kg::kMaxPerKind + 1, mm(0, kg::kAttnOut));
          EXPECT(kg::assign_slots(x).back() == -1); }
        EXPECT(kg::slot_index(0, kg::kQKV, kg::kMaxPerKind) == -1);
        EXPECT(kg::slot_index(0, kg::kMLPUp, kg::kMaxPerKind - 1) + 1 == kg::slot_index(1, kg::kQKV, 0));
        EXPECT(kg::slot_ordinal(kg::slot_index(5, kg::kAttnOut, 3)) == 3);

        std::vector<kg::Candidate> c35;
        std::vector<std::size_t> op_of;
        for (std::size_t i = 0; i < ops.size(); ++i) {
            if (slots[i] < 0) continue;
            c35.push_back({ops[i].f.layer, kg::keepable_kind(ops[i].f), ops[i].bytes, ops[i].in, 2});
            c35.back().ordinal = kg::slot_ordinal(slots[i]);
            op_of.push_back(i);
        }
        kg::Plan p35; p35.set(c35, kg::plan(c35, std::size_t(64) * G));  // room for all
        std::size_t want = 0;
        for (const auto& c : c35) want += c.bytes;
        EXPECT(p35.count() == 9 && p35.bytes() == want);
        for (std::size_t i = 0; i < ops.size(); ++i) EXPECT(p35.keeps_slot(slots[i]) == (slots[i] >= 0));

        // The packed-row order with CUDA graphs on (train_step_graphed): fork_keep_gemm_prepare plans and allocates
        // outside any capture; the warmup forward runs in split-attention mode, whose matmul segments are captured
        // at their first execution, so the first record is inside a capture; then the replay restores (also inside
        // captured backward segments). Each block is a host buffer tagged by what its forward wrote.
        std::vector<std::vector<char>> blocks;
        blocks.reserve(64);
        auto alloc_tag = [&](std::size_t) -> void* { blocks.emplace_back(1, '\0'); return blocks.back().data(); };
        ka::Book b35;
        for (std::size_t i = 0; i < ops.size(); ++i) {  // prepare: not capturing
            if (!p35.keeps_slot(slots[i])) continue;
            EXPECT(b35.slot_for_record(slots[i], ops[i].bytes, 0, false, alloc_tag) != nullptr);
        }
        EXPECT(blocks.size() == 9);
        for (int step = 0; step < 2; ++step) {
            for (std::size_t i = 0; i < ops.size(); ++i) {  // forward, captured segments
                if (!p35.keeps_slot(slots[i])) continue;
                ka::Slot* s = b35.slot_for_record(slots[i], ops[i].bytes, 0, true, alloc_tag);
                EXPECT(s != nullptr);
                if (!s) continue;
                *static_cast<char*>(s->att) = static_cast<char>(ops[i].tag + step);  // the device copy
                b35.mark_recorded(*s, ops[i].bytes, 0);
            }
            for (std::size_t i = ops.size(); i-- > 0;) {  // replay, backward order
                if (slots[i] < 0) continue;
                const ka::Slot* s = b35.slot_for_restore(slots[i], ops[i].bytes, 0, true);
                EXPECT(s != nullptr);
                if (s) EXPECT(*static_cast<const char*>(s->att) == static_cast<char>(ops[i].tag + step));
            }
        }
        EXPECT(blocks.size() == 9 && b35.poisoned_layers() == 0);
        // Later steps: the prepare pass runs before every eager forward, then the captured segments replay their
        // copies without the host record (no slot_for_record, no mark_recorded). Prepare must leave the fitting
        // blocks alone, or it clears `valid` and every restore misses from here on.
        for (int step = 2; step < 4; ++step) {
            for (std::size_t i = 0; i < ops.size(); ++i) {  // prepare: not capturing
                if (!p35.keeps_slot(slots[i])) continue;
                const auto& bs = b35.slots();
                const ka::Slot* s =
                    static_cast<std::size_t>(slots[i]) < bs.size() ? &bs[static_cast<std::size_t>(slots[i])] : nullptr;
                EXPECT(s != nullptr && !kg::prepare_needs_block(s, ops[i].bytes));
                if (kg::prepare_needs_block(s, ops[i].bytes)) b35.slot_for_record(slots[i], ops[i].bytes, 0, false, alloc_tag);
            }
            for (std::size_t i = 0; i < ops.size(); ++i) {  // forward: graph replay of the segments, device copy only
                if (!p35.keeps_slot(slots[i])) continue;
                *static_cast<char*>(b35.slots()[static_cast<std::size_t>(slots[i])].att) = static_cast<char>(ops[i].tag + step);
            }
            for (std::size_t i = ops.size(); i-- > 0;) {  // replay, backward order (a graph replay, no host call)
                if (slots[i] < 0) continue;
                const ka::Slot* s = b35.slot_for_restore(slots[i], ops[i].bytes, 0, true);
                EXPECT(s != nullptr);
                if (s) EXPECT(*static_cast<const char*>(s->att) == static_cast<char>(ops[i].tag + step));
            }
        }
        EXPECT(blocks.size() == 9 && b35.poisoned_layers() == 0);
        // A slot not yet allocated, refused, poisoned or captured: prepare hands only the first to the Book.
        {
            ka::Slot none_yet, refused, small;
            refused.refused = true;
            small.att = blocks[0].data(); small.att_cap = 1;
            EXPECT(kg::prepare_needs_block<ka::Slot>(nullptr, 8));
            EXPECT(kg::prepare_needs_block(&none_yet, 8));
            EXPECT(!kg::prepare_needs_block(&refused, 8));
            EXPECT(kg::prepare_needs_block(&small, 8));
            EXPECT(!kg::prepare_needs_block(&small, 1));
            small.captured = true;
            EXPECT(!kg::prepare_needs_block(&small, 8));
            small.captured = false; small.poisoned = true;
            EXPECT(!kg::prepare_needs_block(&small, 8));
        }
        // Without the prepare step (the first record inside the segment capture), every output is poisoned.
        ka::Book late;
        for (std::size_t i = 0; i < ops.size(); ++i) {
            if (!p35.keeps_slot(slots[i])) continue;
            EXPECT(late.slot_for_record(slots[i], ops[i].bytes, 0, true, alloc_tag) == nullptr);
            EXPECT(late.slot_for_restore(slots[i], ops[i].bytes, 0, true) == nullptr);
        }
        EXPECT(late.poisoned_layers() == 9);

        // Evaluation and scoring forwards between replayed training forwards, in the real order of a packed
        // split-attention run: the dispatch's capture notes (record) and prepare's rearm (keep_gemm_dispatch.cpp)
        // modelled step by step. `rearmed` = with the rearm, `plain` = the same order without it (what the code did
        // before: an eval's eval_forward or a scoring pass's forward_without_record cleared `valid`, and no host code
        // set it again while the segments replayed).
        {
            for (int with_rearm = 0; with_rearm < 2; ++with_rearm) {
                ka::Book bk;
                kg::Captures caps;
                auto prepare = [&](int cache) {
                    for (std::size_t i = 0; i < ops.size(); ++i) {
                        if (!p35.keeps_slot(slots[i])) continue;
                        const auto& bs = bk.slots();
                        auto slot_of = [&]() -> const ka::Slot* {
                            return static_cast<std::size_t>(slots[i]) < bs.size() ? &bk.slots()[static_cast<std::size_t>(slots[i])] : nullptr;
                        };
                        if (kg::prepare_needs_block(slot_of(), ops[i].bytes)) {
                            bk.slot_for_record(slots[i], ops[i].bytes, 0, false, alloc_tag);
                            continue;
                        }
                        if (!with_rearm) continue;
                        switch (kg::rearm(slot_of(), caps.of(slots[i], cache), ops[i].bytes)) {
                            case kg::Rearm::Valid:
                                if (ka::Slot* w = bk.slot_for_record(slots[i], ops[i].bytes, 0, false, [](std::size_t) -> void* { return nullptr; }))
                                    bk.mark_recorded(*w, ops[i].bytes, 0);
                                break;
                            case kg::Rearm::Invalid: bk.invalidate(slots[i]); break;
                            case kg::Rearm::Keep: break;
                        }
                    }
                };
                // A training forward whose segments are captured now (host record inside the capture).
                auto train_capture = [&](char step) {
                    for (std::size_t i = 0; i < ops.size(); ++i) {
                        if (slots[i] < 0) continue;
                        caps.note(slots[i], kg::kSegments, false);
                        if (!p35.keeps_slot(slots[i])) continue;
                        ka::Slot* s = bk.slot_for_record(slots[i], ops[i].bytes, 0, true, alloc_tag);
                        if (!s) continue;
                        *static_cast<char*>(s->att) = static_cast<char>(ops[i].tag + step);
                        bk.mark_recorded(*s, ops[i].bytes, 0);
                        if (!s->poisoned) caps.note(slots[i], kg::kSegments, true);
                    }
                };
                // A replay of segments captured by a training forward: the device copy only, no host code.
                auto train_replay = [&](char step) {
                    for (std::size_t i = 0; i < ops.size(); ++i) {
                        if (!p35.keeps_slot(slots[i])) continue;
                        *static_cast<char*>(bk.slots()[static_cast<std::size_t>(slots[i])].att) = static_cast<char>(ops[i].tag + step);
                    }
                };
                // The backward's replay (eager in split mode): how many restores hit, and every hit must read this
                // step's forward.
                auto restores = [&](char step) {
                    int hit = 0;
                    for (std::size_t i = ops.size(); i-- > 0;) {
                        if (slots[i] < 0) continue;
                        const ka::Slot* s = bk.slot_for_restore(slots[i], ops[i].bytes, 0, false);
                        if (!s) continue;
                        ++hit;
                        EXPECT(*static_cast<const char*>(s->att) == static_cast<char>(ops[i].tag + step));
                    }
                    return hit;
                };
                // An evaluation of a row without document boundaries: no split, its host record runs (eager here)
                // and only invalidates; it does not capture the segments.
                auto eval_eager = [&]() {
                    for (std::size_t i = 0; i < ops.size(); ++i) if (slots[i] >= 0) bk.eval_forward(slots[i]);
                };
                // A scoring pass (disable_forward_saves): eager, forward_without_record outside a capture.
                auto score_eager = [&]() {
                    for (std::size_t i = 0; i < ops.size(); ++i) if (slots[i] >= 0) bk.forward_without_record(slots[i], false);
                };
                int step = 0;
                prepare(kg::kSegments); train_capture(static_cast<char>(step));
                EXPECT(restores(static_cast<char>(step)) == 9);
                ++step; prepare(kg::kSegments); train_replay(static_cast<char>(step));
                EXPECT(restores(static_cast<char>(step)) == 9);
                eval_eager();
                int after_eval = 0;
                for (int k = 0; k < 3; ++k) {
                    ++step; prepare(kg::kSegments); train_replay(static_cast<char>(step));
                    after_eval += restores(static_cast<char>(step));
                }
                score_eager();
                int after_score = 0;
                for (int k = 0; k < 3; ++k) {
                    ++step; prepare(kg::kSegments); train_replay(static_cast<char>(step));
                    after_score += restores(static_cast<char>(step));
                }
                EXPECT(after_eval == (with_rearm ? 27 : 0));
                EXPECT(after_score == (with_rearm ? 27 : 0));
                // Segment graphs reset (B or T changed) and an evaluation with document boundaries captures them
                // first (Skips); a full-forward training capture then records (valid). A training forward that
                // replays the evaluation's segments must not restore: the blocks hold the full-forward step.
                ++step;
                for (std::size_t i = 0; i < ops.size(); ++i) {  // evaluation captures the segments
                    if (slots[i] < 0) continue;
                    caps.note(slots[i], kg::kSegments, false);
                    bk.eval_forward(slots[i]);
                }
                const char full_step = static_cast<char>(step);
                prepare(kg::kFullForward);
                for (std::size_t i = 0; i < ops.size(); ++i) {  // training, full-forward capture: host record
                    if (slots[i] < 0) continue;
                    caps.note(slots[i], kg::kFullForward, false);
                    if (!p35.keeps_slot(slots[i])) continue;
                    ka::Slot* s = bk.slot_for_record(slots[i], ops[i].bytes, 0, true, alloc_tag);
                    if (!s) continue;
                    *static_cast<char*>(s->att) = static_cast<char>(ops[i].tag + full_step);
                    bk.mark_recorded(*s, ops[i].bytes, 0);
                    if (!s->poisoned) caps.note(slots[i], kg::kFullForward, true);
                }
                EXPECT(restores(full_step) == 9);
                ++step; prepare(kg::kSegments);  // training replays the evaluation's segments: no copy
                int stale = 0;
                for (std::size_t i = ops.size(); i-- > 0;) {
                    if (slots[i] < 0) continue;
                    if (bk.slot_for_restore(slots[i], ops[i].bytes, 0, false)) ++stale;
                }
                EXPECT(stale == (with_rearm ? 0 : 9));  // without the rearm: 9 restores of the previous step's block
                // The full-forward graph a training capture wrote is rearmed again.
                ++step; prepare(kg::kFullForward);
                for (std::size_t i = 0; i < ops.size(); ++i)
                    if (p35.keeps_slot(slots[i])) *static_cast<char*>(bk.slots()[static_cast<std::size_t>(slots[i])].att) = static_cast<char>(ops[i].tag + step);
                EXPECT(restores(static_cast<char>(step)) == 9);
                EXPECT(bk.poisoned_layers() == 0);
                std::printf("evalorder rearm=%d after_eval=%d after_score=%d stale=%d\n", with_rearm, after_eval,
                            after_score, stale);
            }
            // rearm's own cases: Keep without a capture seen, for a block that does not fit or was never captured,
            // or a poisoned one; Invalid for a graph that skips the copy whatever the slot holds.
            ka::Slot fit; fit.att = blocks[0].data(); fit.att_cap = 8; fit.att_bytes = 8; fit.captured = true;
            EXPECT(kg::rearm(&fit, kg::Replay::Writes, 8) == kg::Rearm::Valid);
            EXPECT(kg::rearm(&fit, kg::Replay::Unknown, 8) == kg::Rearm::Keep);
            EXPECT(kg::rearm(&fit, kg::Replay::Skips, 8) == kg::Rearm::Invalid);
            EXPECT(kg::rearm<ka::Slot>(nullptr, kg::Replay::Skips, 8) == kg::Rearm::Invalid);
            EXPECT(kg::rearm<ka::Slot>(nullptr, kg::Replay::Writes, 8) == kg::Rearm::Keep);
            EXPECT(kg::rearm(&fit, kg::Replay::Writes, 16) == kg::Rearm::Keep);
            EXPECT(kg::rearm(&fit, kg::Replay::Writes, 4) == kg::Rearm::Keep);  // the record had other bytes
            fit.captured = false; EXPECT(kg::rearm(&fit, kg::Replay::Writes, 8) == kg::Rearm::Keep);
            fit.captured = true; fit.poisoned = true; EXPECT(kg::rearm(&fit, kg::Replay::Writes, 8) == kg::Rearm::Keep);
            kg::Captures c;
            EXPECT(c.of(3, kg::kSegments) == kg::Replay::Unknown && c.of(-1, 0) == kg::Replay::Unknown);
            c.note(3, kg::kSegments, true); c.note(3, -1, false); c.note(3, kg::kCaches, false);
            EXPECT(c.of(3, kg::kSegments) == kg::Replay::Writes && c.of(3, kg::kFullForward) == kg::Replay::Unknown);
            c.note(3, kg::kSegments, false);
            EXPECT(c.of(3, kg::kSegments) == kg::Replay::Skips);
        }
        // GraphExecutor's ownership of the shared graphs, in the real order of a packed split-attention run with
        // periodic evaluations: the segment graphs and the full-forward graph are shared by training and
        // evaluation and only captured when absent; mGraphB starts at 0, so the first forward of a row without
        // document boundaries resets every graph once (reset_cuda_graphs); before a training forward,
        // fork_keep_gemm_recapture (with_fix) may reset them too, before that mGraphB check and before prepare.
        // Sequences are pairs: T/E = training/evaluation forward, d/n = row with/without document boundaries.
        {
            std::vector<int> kept;
            for (std::size_t i = 0; i < ops.size(); ++i) if (p35.keeps_slot(slots[i])) kept.push_back(slots[i]);
            struct Run { int train = 0, full_train = 0, hits = 0, stale = 0, resets = 0, eval_caps = 0; };
            auto simulate = [&](const std::string& seq, bool with_fix) {
                Run run;
                ka::Book bk;
                kg::Captures caps;
                bool exists[kg::kCaches] = {false, false};
                std::vector<char> writes[kg::kCaches] = {std::vector<char>(ops.size(), 0), std::vector<char>(ops.size(), 0)};
                bool graph_b_set = false;
                auto reset_all = [&]() { exists[0] = exists[1] = false; };
                char tag = 0;
                for (std::size_t q = 0; q + 1 < seq.size(); q += 3) {
                    const bool train = seq[q] == 'T';
                    const bool doc = seq[q + 1] == 'd';
                    const int cache = doc ? kg::kSegments : kg::kFullForward;
                    ++tag;
                    if (train && with_fix && (doc || exists[kg::kFullForward]) && kg::wants_recapture(caps, cache, kept)) {
                        caps.forget();
                        reset_all();
                        ++run.resets;
                    }
                    if (!doc && !graph_b_set) { reset_all(); graph_b_set = true; }
                    if (train) {  // prepare, with the rearm (keep_gemm_dispatch.cpp)
                        for (std::size_t i = 0; i < ops.size(); ++i) {
                            if (!p35.keeps_slot(slots[i])) continue;
                            auto slot_of = [&]() -> const ka::Slot* {
                                return static_cast<std::size_t>(slots[i]) < bk.slots().size() ? &bk.slots()[static_cast<std::size_t>(slots[i])] : nullptr;
                            };
                            if (kg::prepare_needs_block(slot_of(), ops[i].bytes)) {
                                bk.slot_for_record(slots[i], ops[i].bytes, 0, false, alloc_tag);
                                continue;
                            }
                            switch (kg::rearm(slot_of(), caps.of(slots[i], cache), ops[i].bytes)) {
                                case kg::Rearm::Valid:
                                    if (ka::Slot* w = bk.slot_for_record(slots[i], ops[i].bytes, 0, false, [](std::size_t) -> void* { return nullptr; }))
                                        bk.mark_recorded(*w, ops[i].bytes, 0);
                                    break;
                                case kg::Rearm::Invalid: bk.invalidate(slots[i]); break;
                                case kg::Rearm::Keep: break;
                            }
                        }
                    }
                    if (exists[cache]) {  // replay: the device copies the capture recorded, no host code
                        for (std::size_t i = 0; i < ops.size(); ++i)
                            if (writes[cache][i]) *static_cast<char*>(bk.slots()[static_cast<std::size_t>(slots[i])].att) = static_cast<char>(ops[i].tag + tag);
                    } else {  // capture: the host code runs (fork_keep_gemm_record)
                        exists[cache] = true;
                        if (!train) ++run.eval_caps;
                        for (std::size_t i = 0; i < ops.size(); ++i) {
                            writes[cache][i] = 0;
                            if (slots[i] < 0) continue;
                            caps.note(slots[i], cache, false);
                            if (!train) {
                                caps.note_foreign(cache);
                                bk.eval_forward(slots[i]);
                                continue;
                            }
                            if (!p35.keeps_slot(slots[i])) continue;
                            ka::Slot* s = bk.slot_for_record(slots[i], ops[i].bytes, 0, true, alloc_tag);
                            if (!s) continue;
                            *static_cast<char*>(s->att) = static_cast<char>(ops[i].tag + tag);
                            bk.mark_recorded(*s, ops[i].bytes, 0);
                            if (!s->poisoned) { caps.note(slots[i], cache, true); writes[cache][i] = 1; }
                        }
                    }
                    if (!train) continue;
                    ++run.train;
                    int hit = 0;
                    for (std::size_t i = ops.size(); i-- > 0;) {  // the backward's eager replay
                        if (slots[i] < 0) continue;
                        const ka::Slot* s = bk.slot_for_restore(slots[i], ops[i].bytes, 0, false);
                        if (!s) continue;
                        ++hit;
                        if (*static_cast<const char*>(s->att) != static_cast<char>(ops[i].tag + tag)) ++run.stale;
                    }
                    run.hits += hit;
                    if (hit == static_cast<int>(kept.size())) ++run.full_train;
                }
                EXPECT(bk.poisoned_layers() == 0);
                return run;
            };
            const std::string evals_first = "Td Td Td Ed En Ed Td Td Td Td Td Td";
            const std::string train_first = "Td Td Td Ed En Td Td Td Ed Td Td Td";
            for (int with_fix = 0; with_fix < 2; ++with_fix) {
                const Run a = simulate(evals_first, with_fix != 0);
                const Run b = simulate(train_first, with_fix != 0);
                EXPECT(a.stale == 0 && b.stale == 0);
                std::printf("recapture fix=%d evals_first full=%d/%d resets=%d train_first full=%d/%d resets=%d\n",
                            with_fix, a.full_train, a.train, a.resets, b.full_train, b.train, b.resets);
            }
            // Random orders: never a stale block; with the fix every training forward restores every kept output,
            // and each reset answers an evaluation capture (no recapture loop).
            unsigned rng = 12345u;
            int bad_orders = 0, fixed_orders = 0;
            for (int n = 0; n < 4000; ++n) {
                std::string seq;
                for (int k = 0; k < 24; ++k) {
                    rng = rng * 1103515245u + 12345u;
                    const unsigned r = (rng >> 16) & 7u;
                    seq += (r < 5 ? 'T' : 'E');
                    seq += ((r & 1u) ? 'd' : 'n');
                    seq += ' ';
                }
                const Run plain = simulate(seq, false), fixed = simulate(seq, true);
                EXPECT(plain.stale == 0 && fixed.stale == 0);
                EXPECT(fixed.full_train == fixed.train);
                EXPECT(fixed.resets <= fixed.eval_caps);
                if (plain.full_train < plain.train) ++bad_orders;
                if (fixed.full_train == fixed.train) ++fixed_orders;
            }
            std::printf("recapture random bad_without=%d full_with=%d of 4000\n", bad_orders, fixed_orders);
            kg::Captures c;
            c.note(1, kg::kSegments, false);
            EXPECT(!kg::wants_recapture(c, kg::kSegments, std::vector<int>{1}));  // a training capture is not foreign
            c.note_foreign(kg::kSegments); c.note_foreign(-1); c.note_foreign(kg::kCaches);
            EXPECT(c.foreign(kg::kSegments) && !c.foreign(kg::kFullForward) && !c.foreign(-1));
            EXPECT(kg::wants_recapture(c, kg::kSegments, std::vector<int>{1}));
            EXPECT(!kg::wants_recapture(c, kg::kSegments, std::vector<int>{2}));  // not a kept slot
            EXPECT(!kg::wants_recapture(c, kg::kFullForward, std::vector<int>{1}));
            c.forget();
            EXPECT(!c.foreign(kg::kSegments) && c.of(1, kg::kSegments) == kg::Replay::Unknown);
        }
        std::printf("qwen35 slots=%d kept=%d\n", distinct, p35.count());
    }

    std::printf("enabled %d\n", kg::enabled() ? 1 : 0);
    std::printf("bad %d\n", bad);
    return bad == 0 ? 0 : 1;
}
"""


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("no C++ compiler to build the T130 probe")
    work = tmp_path_factory.mktemp("keep_gemm")
    (work / "probe.cpp").write_text(PROBE, encoding="utf-8")
    build = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{INCLUDE}", str(work / "probe.cpp"),
                            "-o", str(work / "probe")], capture_output=True, text=True, timeout=120)
    assert build.returncode == 0, build.stderr[-3000:]
    return work / "probe"


def run(probe, env=None):
    environ = {k: v for k, v in os.environ.items() if not k.startswith("SUROGATE_FORK_KEEP_")}
    environ.update(env or {})
    return subprocess.run([str(probe)], capture_output=True, text=True, timeout=30, env=environ)


def test_header_checks(probe):
    r = run(probe)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "bad 0" in r.stdout
    assert "enabled 0" in r.stdout


def test_qwen3_06b_plan_matches_the_analysis(probe):
    out = run(probe).stdout
    m = re.search(r"plan06 att=(\d+) qkv=(\d+) up=(\d+) last_qkv_layer=(\d+) bytes=(\d+) count=(\d+)", out)
    assert m, out
    att, qkv, up, last, nbytes, count = map(int, m.groups())
    assert (att, qkv, up, last, count) == (28, 24, 24, 23, 76)
    assert nbytes == int(16.75 * 2**30)  # 1.75 GiB of att_out + 24 x 0.625 GiB
    f = re.search(r"flop06 all=(\S+) kept=(\S+)", out)
    flop_all, flop_kept = float(f.group(1)), float(f.group(2))
    # 2 x 12.58M parameters x 28 layers x 32768 tokens (qkv 1024x4096, o 2048x1024, gate/up 1024x6144)
    assert flop_all == pytest.approx(2 * (1024 * 4096 + 2048 * 1024 + 1024 * 6144) * 28 * 32768)
    assert flop_all == pytest.approx(2.31e13, rel=0.005)
    assert flop_kept == pytest.approx(2.03e13, rel=0.005)
    assert flop_kept / flop_all == pytest.approx(0.88, abs=0.005)


def test_switch_values(probe):
    assert "enabled 1" in run(probe, {"SUROGATE_FORK_KEEP_GEMM": "1"}).stdout
    assert "enabled 1" in run(probe, {"SUROGATE_FORK_KEEP_GEMM": "on"}).stdout
    assert "enabled 0" in run(probe, {"SUROGATE_FORK_KEEP_GEMM": "off"}).stdout
    r = run(probe, {"SUROGATE_FORK_KEEP_GEMM": "auto"})
    assert r.returncode != 0 and "SUROGATE_FORK_KEEP_GEMM" in r.stderr


def test_estimate_printed_not_measured():
    # The gain is an estimate from FLOP counts at an assumed BF16 GEMM rate; nothing here ran on a GPU.
    flop_kept = 2.03e13
    for rate_tf in (190, 215):
        s = flop_kept / (rate_tf * 1e12)
        assert 0.09 < s < 0.11
    copy_bytes = 2 * int(16.75 * 2**30)  # the forward's one copy into the slots (read + write)
    for bw in (1.5e12, 1.6e12):
        assert 0.02 < copy_bytes / bw < 0.025


def test_dsl_premise_when_recomputed():
    att = ATTENTION_PY.read_text(encoding="utf-8")
    mlp = MLP_PY.read_text(encoding="utf-8")
    for name in ("qkv", "att_out"):
        m = re.search(r'register_activation\(\s*"%s",.*?share_policy="(\w+)"' % name, att, re.S)
        assert m and m.group(1) == "when_recomputed", name
    m = re.search(r'register_activation\(\s*"up",.*?share_policy="(\w+)"', mlp, re.S)
    assert m and m.group(1) == "when_recomputed"


def test_upstream_hunks():
    matmul = MATMUL.read_text(encoding="utf-8")
    body = matmul.split("void CompiledExecutor::dispatch_matmul(const CompiledOp& op", 1)[1].split(
        "void CompiledExecutor::dispatch_matmul_backward", 1)[0]
    tail = body.rsplit("apply_lora_forward_payload(&lora_apply_ctx);", 1)[1]
    assert "fork_keep_gemm_record(op, out);  // fork ledger T130" in tail  # after the LoRA slices
    sw = MATMUL_SWIGLU.read_text(encoding="utf-8")
    body = sw.split("void CompiledExecutor::dispatch_matmul_swiglu(const CompiledOp& op", 1)[1].split(
        "void CompiledExecutor::dispatch_matmul_swiglu_backward", 1)[0]
    assert "fork_keep_gemm_record(op, up_out);  // fork ledger T130" in body
    assert body.index("fork_keep_gemm_record") > body.index("apply_lora_forward_payload(&lora_apply_ctx);")
    ex = EXECUTE.read_text(encoding="utf-8")
    loop = ex.split("for (std::size_t idx = start; idx < end && idx < fwd_graph.ops.size(); ++idx) {\n        const auto& op", 1)[1]
    i_t31 = loop.index("fork T31: a dead op is skipped")
    i_keep = loop.index("if (fork_keep_gemm_restore(op)) continue;")
    i_tile = loop.index("execute_tiled_mlp(")
    i_fn = loop.index("op.fn(*this, op")
    assert i_t31 < i_keep < i_tile < i_fn
    persist = ex.split("for (auto& [name, tensor] : *mSaved) {", 1)[1][:400]
    assert "if (fork_keep_gemm_owns(tensor.Data)) continue;  // fork ledger T130" in persist
    h = COMPILED_OPS_H.read_text(encoding="utf-8")
    for decl in ("std::shared_ptr<surogate_fork::keep_gemm::Store> mForkKeepGemm;",
                 "void fork_keep_gemm_record(const CompiledOp& op, const Tensor& out);",
                 "bool fork_keep_gemm_restore(const CompiledOp& op);",
                 "bool fork_keep_gemm_owns(const std::byte* ptr) const;"):
        assert decl in h, decl
    assert "src/keep_gemm_dispatch.cpp" in CMAKE.read_text(encoding="utf-8")


def test_eval_and_scoring_between_replayed_training_forwards(probe):
    out = run(probe).stdout
    assert "evalorder rearm=0 after_eval=0 after_score=0 stale=9" in out, out  # the order without the rearm
    assert "evalorder rearm=1 after_eval=27 after_score=27 stale=0" in out, out


def test_evaluation_captured_graphs_are_captured_again_by_training(probe):
    # An evaluation reaching the first row without document boundaries before training resets every graph
    # (GraphExecutor's mGraphB starts at 0) and captures them without records; without the recapture every later
    # training replay recomputes the kept outputs for the rest of the run.
    out = run(probe).stdout
    assert "recapture fix=0 evals_first full=3/9 resets=0 train_first full=9/9 resets=0" in out, out
    assert "recapture fix=1 evals_first full=9/9 resets=1 train_first full=9/9 resets=0" in out, out
    m = re.search(r"recapture random bad_without=(\d+) full_with=(\d+) of 4000", out)
    assert m and int(m.group(1)) > 0 and int(m.group(2)) == 4000, out
    ge = (REPO / "csrc/src/runtime/executor/graph_executor.cpp").read_text(encoding="utf-8")
    body = ge.split("void GraphExecutor::execute_forward(long B,", 1)[1].split("void GraphExecutor::execute_backward(", 1)[0]
    hook = ("if (!in_capture && mCompiledExecutor->fork_keep_gemm_recapture(*mCompiledForward, T, use_split_attention,\n"
            "                                                                   use_graphs && mForwardGraph != nullptr)) {\n"
            "        reset_cuda_graphs();\n    }")
    assert body.count(hook) == 1
    i = body.index(hook)
    # after both path decisions, before the B/T reset, the capture decision and prepare
    assert body.index("const bool use_graphs = save_forward") < i < body.index("if (use_graphs && (mGraphB != B")
    assert i < body.index("const bool capturing = use_graphs && mForwardGraph == nullptr;")
    assert i < body.index("fork_keep_gemm_prepare(*mCompiledForward, T)")
    assert "bool fork_keep_gemm_recapture(const CompiledGraph& graph, long T, bool split, bool full_replays);" in \
        COMPILED_OPS_H.read_text(encoding="utf-8")
    d = DISPATCH.read_text(encoding="utf-8")
    fn = d.split("bool CompiledExecutor::fork_keep_gemm_recapture(", 1)[1].split("void CompiledExecutor::fork_keep_gemm_record(", 1)[0]
    # off: no store exists, the switch is not parsed here (prepare throws on a wrong value)
    assert fn.index("if (!mForkKeepGemm || !kg::enabled()") < fn.index("kg::wants_recapture(store.captures, cache, kept)")
    assert "!ka::is_training_forward(" in fn and "!= ka::Route::Record" in fn and "store.captures.forget();" in fn
    assert "const int cache = split ? kg::kSegments : full_replays ? kg::kFullForward : -1;" in fn
    assert "if (mForkKeepGemm && idx >= 0 && r != ka::Route::Record) mForkKeepGemm->captures.note_foreign(cap_cache);" in d


def test_qwen35_projections_keep_their_own_slots(probe):
    # Qwen3.5/3.6: q, k, v (and lin_in_proj_qkv, lin_in_proj_z) are all MatmulOp::QKV in one layer
    out = run(probe).stdout
    assert "qwen35 slots=9 kept=9" in out, out
    utils = (REPO / "csrc/src/runtime/executor/graph_executor_utils.cpp").read_text(encoding="utf-8")
    m = re.search(r'field == "full_q_proj_weight" \|\| field == "full_k_proj_weight" \|\|\s*'
                  r'field == "full_v_proj_weight" \|\| field == "lin_in_proj_qkv_weight" \|\|\s*'
                  r'field == "lin_in_proj_z_weight"\) \{\s*return modules::MatmulOp::QKV;', utils)
    assert m, "the premise of the ordinal key moved: re-check which matmuls share a (layer, kind)"


def test_prepare_runs_before_the_forward_outside_capture():
    ge = (REPO / "csrc/src/runtime/executor/graph_executor.cpp").read_text(encoding="utf-8")
    body = ge.split("void GraphExecutor::execute_forward(long B,", 1)[1].split("void GraphExecutor::execute_backward(", 1)[0]
    line = "if (!in_capture) mCompiledExecutor->fork_keep_gemm_prepare(*mCompiledForward, T);  // fork ledger T130"
    assert body.count(line) == 1
    i = body.index(line)
    # after the eager branch's saved-buffer preallocation and weight priming, before the ops run (or are captured)
    assert body.index("prepare_saved_buffers_for_capture(save_list, mCompiledForward.get());") < i
    assert body.rindex("prime_profile_fp8_weight_caches(/*backward=*/false, /*transposed=*/false);", 0, i) < i
    assert i < body.index("auto run_ops = [&]() {") < body.index("trace_or_execute_cuda_graph_with_stack(run_ops,")
    h = COMPILED_OPS_H.read_text(encoding="utf-8")
    assert "void fork_keep_gemm_prepare(const CompiledGraph& graph, long T);" in h
    d = DISPATCH.read_text(encoding="utf-8")
    prep = d.split("void CompiledExecutor::fork_keep_gemm_prepare(", 1)[1].split("void CompiledExecutor::fork_keep_gemm_record(", 1)[0]
    assert "capturing(mRunState.MainStream)) return;" in prep
    assert "!= ka::Route::Record" in prep and "fork_keep_gemm_make_plan(store, graph, T, mRecomputeEnabled,\n" in prep
    assert "store.book.slot_for_record(idx, want, 0, false," in prep
    # a fitting block is skipped (the probe's later steps check why), and a full fine-tune is off with one log line
    assert "if (kg::prepare_needs_block(slot_of(), want)) {" in prep
    assert prep.index("prepare_needs_block") < prep.index("store.book.slot_for_record(")
    assert prep.index("if (mLoRAConfig == nullptr) {") < prep.index("fork_keep_gemm_make_plan(")
    # a request that is not a training forward leaves before the LoRA check (a base-model scoring pass detaches
    # the LoRA state for that one forward and must not print the "no LoRA" line)
    assert prep.index("!ka::is_training_forward(mExecutionRequest->mode == ExecutionMode::Forward,") < prep.index(
        "if (mLoRAConfig == nullptr) {")
    # a replayed graph's capture notes stand in for the host record (the probe's evalorder case checks why)
    assert "switch (kg::rearm(slot_of(), store.captures.of(idx, cache), want)) {" in prep
    assert "store.book.mark_recorded(*s, want, 0);" in prep and "store.book.invalidate(idx);" in prep
    assert "mForceLinear ? -1 : (mSplitAttentionGraphs ? kg::kSegments : kg::kFullForward)" in prep
    assert "mSplitAttentionGraphs ? kg::kSegments : mCapturing ? kg::kFullForward : -1" in d
    assert "mForkKeepGemm->captures.note(idx, cap_cache, false);" in d
    assert "if (!s->poisoned) store.captures.note(idx, cap_cache, true);" in d
    assert '"[fork T130] keep GEMM: off in this run: no LoRA' in prep
    assert "r.full_finetune = !lora_configured;" in d
    assert "if (!kg::enabled() || mInReplay || mLoRAConfig == nullptr) return;" in d
    # record and restore key the Book by the op's own slot, never by (layer, kind) alone
    rec = d.split("void CompiledExecutor::fork_keep_gemm_record(", 1)[1]
    assert "op_slot(*mForkKeepGemm, mCurrentGraph, op)" in rec
    assert "slot_index(layer, kind)" not in d
    assert "kg::assign_slots(facts)" in d


def test_the_plan_reserves_t133s_gdn_slots_as_it_does_t117s():
    """T133's GDN slots allocate during the forward, after the plan's blocks: the plan leaves their bytes free (as
    T117's), else with both switches on every GDN layer would find free memory at the margin and stay unkept."""
    d = DISPATCH.read_text(encoding="utf-8")
    plan = d[d.index("static void fork_keep_gemm_make_plan("):d.index("static void* fork_keep_gemm_alloc(")]
    assert "if (const std::size_t gdn = gdn_keep_reserve(op, gdn_docs, recompute); gdn > 0) {" in plan
    assert "kg::budget(free_b, margin, reserved + reserved_gdn)" in plan and "for T133 %zu MiB" in plan
    reserve = d[d.index("static std::size_t gdn_keep_reserve("):d.index("static void fork_keep_gemm_make_plan(")]
    assert "op.type != CompiledOpType::ChunkGatedDeltaRule" in reserve
    # the compiler never sets attrs.layer_idx for a GDN op (only for matmuls): the layer is found as the GDN op finds
    # it, from its input refs and their blocks.N.* names; gating on attrs.layer_idx would reserve nothing
    assert "op_layer_idx(op) < 0" in reserve and "attrs.layer_idx" not in reserve
    assert '#include "runtime/executor/compiled_ops_helpers.h"' in d
    helpers = (REPO / "csrc/src/runtime/executor/compiled_ops_helpers.h").read_text(encoding="utf-8")
    lidx = helpers[helpers.index("inline int op_layer_idx(const CompiledOp& op) {"):]
    lidx = lidx[:lidx.index("\n}\n")]
    assert "for (const auto& t : op.inputs) try_name(t.name);" in lidx and "parse_block_param(v, idx, field)" in lidx
    comp = (REPO / "csrc/src/runtime/dsl/graph_compiler.cpp").read_text(encoding="utf-8")
    gdn_attrs = comp[comp.index("if (type == CompiledOpType::ChunkGatedDeltaRule || type == CompiledOpType::ChunkGatedDeltaRuleBackward) {"):]
    gdn_attrs = gdn_attrs[:gdn_attrs.index("// Pre-resolve tensor IDs")]
    assert "layer_idx" not in gdn_attrs
    op_gdn = (REPO / "csrc/src/runtime/ops/gated_delta_rule.cpp").read_text(encoding="utf-8")
    assert "op_layer_idx(op)" in op_gdn
    assert "gk::slot_bytes((*o)[0], (*o)[1], (*o)[2], K, (*o)[3], gdn_docs, recompute)" in reserve
    # the documents as fork_gdn_keep_restore decides T133's route: the switch, LoRA, T102's document masking
    docs = d[d.index("static int gdn_plan_docs("):d.index("static std::size_t gdn_keep_reserve(")]
    assert "gk::may_keep(true, lora) && doc_masking && num_docs > 0 ? num_docs : 0" in docs
    gdn = (REPO / "fork/native/src/gdn_keep_dispatch.cpp").read_text(encoding="utf-8")
    assert "gv::enabled() && mCuSeqlensGpu != nullptr && mNumDocs > 0" in gdn
    assert d.count("gdn_plan_docs(mLoRAConfig != nullptr, mCuSeqlensGpu != nullptr, mNumDocs)") == 2
    assert d.count("fork_keep_gemm_make_plan(store,") == 2


def test_t121_names_t130s_slots():
    src = (REPO / "fork/native/src/cpu_grad_store_fork.cpp").read_text(encoding="utf-8")
    assert "surogate_fork::keep_gemm::kept_bytes_total().load()" in src
    assert "SUROGATE_FORK_KEEP_GEMM_MARGIN_MIB" in src


def test_dispatch_contract():
    d = DISPATCH.read_text(encoding="utf-8")
    # BF16 forward only, T117's route and Book, plan before the first record and never inside a capture
    assert "recipe->uses_fp8_forward() || recipe->uses_fp4_forward()" in d
    assert "ka::route(in)" in d and "keep_attention::Book book;" in d
    assert "if (cap || mCurrentGraph == nullptr)" in d
    # the fused op rebuilds its activation with dispatch_matmul_swiglu's call
    assert "swiglu_forward(out_3d, up_3d, nullptr, static_cast<int>(mB), static_cast<int>(mT), static_cast<int>(D)," in d
    sw = MATMUL_SWIGLU.read_text(encoding="utf-8")
    assert "swiglu_forward(out_3d,\n                   up_3d,\n                   nullptr," in sw
    # one log line with the plan
    assert d.count('"[fork T130] keep GEMM: plan keeps') == 1
    # a run its conditions keep T130 off in creates no Store at a record point, so a captured forward of an FP8/FP4
    # run poisons nothing and does not print the poison line the T130-long card reads as lost slots; that line is
    # once per Store (a decode executor's does not hide the training executor's)
    rec = d[d.index("void CompiledExecutor::fork_keep_gemm_record("):d.index("bool CompiledExecutor::fork_keep_gemm_restore(")]
    allowed = rec.index("if (!mForkKeepGemm && !run_allowed) return;")
    assert allowed < rec.index("std::make_shared<kg::Store>()") and "kg::record_needs_store(run_allowed, cap," in rec
    # a decode variant executor never runs a training forward: no Store, so its captured token steps print no poison
    # line claiming T130 lost its slots
    decode = rec.index("if (!mForkKeepGemm && mExecutionRequest != nullptr && mExecutionRequest->decoding()) return;")
    assert allowed < decode < rec.index("std::make_shared<kg::Store>()")
    note = d[d.index("static void note_poisoned_gemm("):d.index("static void fork_keep_gemm_make_plan(")]
    assert "static bool" not in note and "kg::poison_note_due(store->said_poisoned," in note
    assert "bool said_poisoned = false;" in d
    prep = d[d.index("void CompiledExecutor::fork_keep_gemm_prepare("):d.index("bool CompiledExecutor::fork_keep_gemm_recapture(")]
    assert prep.index("note_off_in_run(") < prep.index("std::make_shared<kg::Store>()")
