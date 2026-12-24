"""Ledger topic T117 (keep attention output and LSE for the recompute replay above a row length), no GPU.

With SUROGATE_FORK_KEEP_ATTENTION=<min T> (or auto = 8192) the training forward copies every layer's attention
output and LSE into a per-layer slot, and replay_layer_forward's attention op copies them back instead of running
the attention kernels again (surogate_fork/keep_attention.h; the executor side is
fork/native/src/keep_attention_dispatch.cpp).

The probe compiles the header and checks:
- the switch, the margin rule and the route table (recompute off, chunked, sinks, parity, Eval and short rows
  stay upstream);
- the slot book over a training sequence: forward records, replay restores the same sizes, an Eval forward
  invalidates (layer 0 too), a new slot's block is the output bytes plus the LSE bytes with the LSE right
  behind the output, a capture without a slot records nothing (the replay then recomputes), the margin refusal is
  sticky, a larger geometry gets a new block and keeps the old one (a captured graph may read it);
- graphs: a capture that reaches a layer's record point without recording (no slot yet, or a forward no
  backward follows) poisons the layer, so the sequence "forward graph captured before the slot exists, eager
  forward records, forward graph replays (no record), backward graph captured" never captures a restore of a
  stale slot; a block a capture used never moves; a poisoned layer still records into a fitting block;
- the memory the switch costs (bytes per token and layer, totals for Qwen3-0.6B and 8B at 8k and 32k) and the
  share of the step it removes, as an estimate from FLOP counts (printed, not measured).
The pins check the two dispatch calls, the member declarations and the CMake source line. GPU-unverified: the
5090 check is fork/card/experiments.toml T117-*.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
INCLUDE = REPO / "fork/native/include"
FLASH_ATTENTION = REPO / "csrc/src/runtime/attention/flash_attention.cpp"
COMPILED_OPS_H = REPO / "csrc/src/runtime/executor/compiled_ops.h"
DISPATCH = REPO / "fork/native/src/keep_attention_dispatch.cpp"
CMAKE = REPO / "fork/native/cmake/fork_native.cmake"
ATTENTION_PY = REPO / "surogate/dsl/modules/attention.py"
GRAPH_EXECUTOR = REPO / "csrc/src/runtime/executor/graph_executor.cpp"

PROBE = r"""
#include <cstdio>
#include <vector>
#include "surogate_fork/keep_attention.h"
namespace ka = surogate_fork::keep_attention;
static int bad = 0;
#define EXPECT(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)

int main() {
    EXPECT(ka::parse_min_row_len(nullptr) == 0);
    EXPECT(ka::parse_min_row_len("0") == 0);
    EXPECT(ka::parse_min_row_len("auto") == 8192);
    EXPECT(ka::parse_min_row_len("16384") == 16384);
    EXPECT(ka::parse_min_row_len("1") == 1);
    EXPECT(ka::parse_min_row_len("on") == 0);
    const std::size_t G = std::size_t(1) << 30;
    EXPECT(ka::margin_bytes(32 * G, nullptr) == 2 * G);            // max(2 GiB, 6% of 32 GiB = 1.92 GiB)
    EXPECT(ka::margin_bytes(80 * G, nullptr) == 80 * G / 100 * 6);  // 6% above 33 GiB
    EXPECT(ka::margin_bytes(32 * G, "512") == (std::size_t(512) << 20));
    EXPECT(ka::fits(6 * G, 32 * G, 3 * G, nullptr));
    EXPECT(!ka::fits(4 * G, 32 * G, 3 * G, nullptr));

    ka::RouteInputs in;
    in.min_row_len = 8192; in.row_len = 32768; in.recompute = true; in.training_forward = true;
    EXPECT(ka::route(in) == ka::Route::Record);
    in.in_replay = true;
    EXPECT(ka::route(in) == ka::Route::Restore);
    in.in_replay = false;
    { auto x = in; x.row_len = 4096; EXPECT(ka::route(x) == ka::Route::Off); }
    { auto x = in; x.recompute = false; EXPECT(ka::route(x) == ka::Route::Off); }
    { auto x = in; x.chunked = true; EXPECT(ka::route(x) == ka::Route::Off); }
    { auto x = in; x.sinks = true; EXPECT(ka::route(x) == ka::Route::Off); }
    { auto x = in; x.parity = true; EXPECT(ka::route(x) == ka::Route::Off); }
    { auto x = in; x.training_forward = false; EXPECT(ka::route(x) == ka::Route::Off); }   // Eval
    { auto x = in; x.min_row_len = 0; EXPECT(ka::route(x) == ka::Route::Off); }

    // Which forwards are training forwards. The evaluation reaches the dispatch as a Forward request (execute_eval
    // copies the Eval request and sets mode Forward) whose reduce_loss_on_completion stays set.
    EXPECT(ka::is_training_forward(true, false, false, false, false));     // full fine-tune
    EXPECT(ka::is_training_forward(true, false, false, true, true));       // LoRA, state attached
    EXPECT(!ka::is_training_forward(true, false, false, true, false));     // DPO reference forward
    EXPECT(!ka::is_training_forward(true, true, false, false, false));     // scoring, prefill
    EXPECT(!ka::is_training_forward(true, false, true, false, false));     // evaluation
    EXPECT(!ka::is_training_forward(true, false, true, true, true));       // evaluation with LoRA
    EXPECT(!ka::is_training_forward(false, false, false, false, false));   // any other mode
    // The test runs the probe with SUROGATE_FORK_KEEP_ATTENTION=auto.
    EXPECT(ka::min_row_len() == 8192);
    EXPECT(ka::kept_bytes_total().load() == 0);
    EXPECT(ka::may_keep(8192, true) && ka::may_keep(32768, true));
    EXPECT(!ka::may_keep(8191, true) && !ka::may_keep(32768, false));

    // A training sequence with a fake allocator.
    std::vector<std::vector<char>> heap;
    int allocs = 0, budget = 3;
    std::size_t last_alloc = 0;   // the bytes the book asked for: att_cap + lse_cap of the new slot
    auto alloc = [&](std::size_t n) -> void* {
        if (budget-- <= 0) return nullptr;
        ++allocs;
        last_alloc = n;
        heap.emplace_back(n);
        return heap.back().data();
    };
    // A block holds the attention output and the LSE behind it: the LSE pointer lies inside the block.
    auto block_fits = [&](const ka::Slot& s) {
        return last_alloc == s.att_cap + s.lse_cap &&
               static_cast<const char*>(s.lse) == static_cast<const char*>(s.att) + s.att_cap;
    };
    ka::Book book;
    const std::size_t att = 1000, lse = 64;
    for (int L = 0; L < 4; ++L) {
        ka::Slot* s = book.slot_for_record(L, att, lse, /*capturing=*/false, alloc);
        if (L < 3) { EXPECT(s != nullptr); if (s) { EXPECT(block_fits(*s) && s->att_cap == att && s->lse_cap == lse); book.mark_recorded(*s, att, lse); } }
        else EXPECT(s == nullptr);                                // the margin refused layer 3
    }
    EXPECT(allocs == 3);
    for (int L = 0; L < 3; ++L) EXPECT(book.slot_for_restore(L, att, lse, false) != nullptr);
    EXPECT(book.slot_for_restore(3, att, lse, false) == nullptr);      // recomputed
    EXPECT(book.slot_for_restore(0, att + 2, lse, false) == nullptr);  // other sizes: recomputed
    budget = 10;
    EXPECT(book.slot_for_record(3, att, lse, false, alloc) == nullptr);  // a refusal is not retried
    book.forward_without_record(1, false);                        // an Eval forward (eager)
    EXPECT(book.slot_for_restore(1, att, lse, false) == nullptr);
    book.forward_without_record(0, false);                        // layer 0 too: its record is stale
    EXPECT(book.slot_for_restore(0, att, lse, false) == nullptr);
    book.invalidate(2);                                           // the same, through the alias
    EXPECT(book.slot_for_restore(2, att, lse, false) == nullptr);
    EXPECT(book.poisoned_layers() == 0);
    // A larger geometry outside a capture: a new block, the old one retired, not freed.
    const int before = allocs;
    { ka::Slot* s = book.slot_for_record(0, 2 * att, lse, false, alloc); EXPECT(s != nullptr); EXPECT(s && block_fits(*s) && s->att_cap == 2 * att); book.mark_recorded(*s, 2 * att, lse); }
    EXPECT(allocs == before + 1 && book.retired().size() == 1);
    EXPECT(book.slot_for_restore(0, 2 * att, lse, false) != nullptr);
    // A smaller one reuses the block.
    { ka::Slot* s = book.slot_for_record(0, att, lse, false, alloc); EXPECT(s != nullptr && allocs == before + 1); }
    // Under a capture an existing slot records (and pins its block); a missing one poisons the layer.
    { ka::Slot* s = book.slot_for_record(1, att, lse, true, alloc); EXPECT(s != nullptr); book.mark_recorded(*s, att, lse); }
    EXPECT(book.slot_for_restore(1, att, lse, false) != nullptr);
    EXPECT(book.slot_for_record(5, att, lse, true, alloc) == nullptr);
    EXPECT(book.poisoned_layers() == 1);
    EXPECT(book.slot_for_record(5, att, lse, false, alloc) == nullptr);  // never allocated afterwards
    // A block a capture used does not move: a larger geometry poisons the layer instead (layer 1).
    { const std::size_t retired = book.retired().size(); const int a0 = allocs;
      EXPECT(book.slot_for_record(1, 2 * att, lse, false, alloc) == nullptr);
      EXPECT(book.retired().size() == retired && allocs == a0 && book.poisoned_layers() == 2); }
    // A poisoned layer still records into its fitting block, but is never restorable again.
    { ka::Slot* s = book.slot_for_record(1, att, lse, false, alloc); EXPECT(s != nullptr); book.mark_recorded(*s, att, lse); }
    EXPECT(book.slot_for_restore(1, att, lse, false) == nullptr);
    // A forward no backward follows, inside a capture: poisoned too.
    book.forward_without_record(2, true);
    EXPECT(book.slot_for_restore(2, att, lse, false) == nullptr && book.poisoned_layers() == 3);
    // A restore inside a capture pins the block.
    { ka::Slot* s = book.slot_for_record(0, att, lse, false, alloc); EXPECT(s != nullptr); book.mark_recorded(*s, att, lse); }
    EXPECT(book.slot_for_restore(0, att, lse, true) != nullptr);
    EXPECT(book.slot_for_record(0, 4 * att, lse, false, alloc) == nullptr && book.poisoned_layers() == 4);

    // The stale-restore sequence: micro-step 0 is a whole-forward capture before any slot exists, micro-step
    // 1 runs eagerly (document masking), micro-step 2 replays the forward graph and captures backward graph 1.
    {
        ka::Book b2;
        auto alloc2 = [&](std::size_t n) -> void* { heap.emplace_back(n); return heap.back().data(); };
        const int layers = 3;
        for (int L = 0; L < layers; ++L) EXPECT(b2.slot_for_record(L, att, lse, /*capturing=*/true, alloc2) == nullptr);
        for (int L = 0; L < layers; ++L) {                          // eager forward: no slot is ever made
            ka::Slot* s = b2.slot_for_record(L, att, lse, false, alloc2);
            EXPECT(s == nullptr);
            if (s) b2.mark_recorded(*s, att, lse);
        }
        // forward graph replay: no host code; backward capture asks for restores
        for (int L = 0; L < layers; ++L) EXPECT(b2.slot_for_restore(L, att, lse, /*capturing=*/true) == nullptr);
        EXPECT(b2.poisoned_layers() == layers);
    }
    // Eager steps first (the slot exists), then a whole-forward capture: it records, and a later capture of
    // the backward may restore (every replay of that forward graph writes the block).
    {
        ka::Book b3;
        auto alloc3 = [&](std::size_t n) -> void* { heap.emplace_back(n); return heap.back().data(); };
        { ka::Slot* s = b3.slot_for_record(0, att, lse, false, alloc3); EXPECT(s != nullptr); b3.mark_recorded(*s, att, lse); }
        { ka::Slot* s = b3.slot_for_record(0, att, lse, true, alloc3); EXPECT(s != nullptr); b3.mark_recorded(*s, att, lse); }
        EXPECT(b3.slot_for_restore(0, att, lse, true) != nullptr && b3.poisoned_layers() == 0);
    }
    // Packed training with evaluations: a training step records (eager), an evaluation forward is captured, then
    // the training full-step graph is captured again (the micro-step count changed). The evaluation invalidates the
    // slot without poisoning it, so the recaptured forward records and the recaptured backward restores.
    {
        ka::Book b4;
        auto alloc4 = [&](std::size_t n) -> void* { heap.emplace_back(n); return heap.back().data(); };
        const int layers = 3;
        for (int L = 0; L < layers; ++L) { ka::Slot* s = b4.slot_for_record(L, att, lse, false, alloc4); EXPECT(s != nullptr); if (s) b4.mark_recorded(*s, att, lse); }
        for (int L = 0; L < layers; ++L) EXPECT(b4.slot_for_restore(L, att, lse, true) != nullptr);  // first graph
        EXPECT(ka::is_eval_forward(true, true) && !ka::is_eval_forward(true, false) && !ka::is_eval_forward(false, true));
        for (int L = 0; L < layers; ++L) b4.eval_forward(L);                     // evaluation, inside a capture
        b4.eval_forward(layers + 4);                                             // a layer without a slot: nothing
        EXPECT(b4.slots().size() == std::size_t(layers));
        for (int L = 0; L < layers; ++L) EXPECT(b4.slot_for_restore(L, att, lse, false) == nullptr);  // stale
        EXPECT(b4.poisoned_layers() == 0);
        for (int L = 0; L < layers; ++L) { ka::Slot* s = b4.slot_for_record(L, att, lse, true, alloc4); EXPECT(s != nullptr); if (s) b4.mark_recorded(*s, att, lse); }
        for (int L = 0; L < layers; ++L) EXPECT(b4.slot_for_restore(L, att, lse, true) != nullptr);
        EXPECT(b4.poisoned_layers() == 0);
    }

    // Memory and an estimate of the saving.
    struct M { const char* name; long layers, Hq, Hs; double linear_flop_per_token; } ms[] = {
        {"Qwen3-0.6B", 28, 16, 128, 2 * 0.44e9}, {"Qwen3-8B", 36, 32, 128, 2 * 6.95e9}};
    for (const M& m : ms) {
        const long bpt = ka::bytes_per_token(m.Hq, m.Hs, 2);
        for (long T : {8192L, 32768L}) {
            const double gib = double(bpt) * m.layers * T / double(1L << 30);
            // Causal attention forward per token, averaged over a T-token document: 2 * 2 * Hq * Hs * T / 2.
            const double attn_fwd = 2.0 * m.Hq * m.Hs * double(T) * m.layers;
            // Step with recompute (LoRA, frozen base): linear fwd + replay + dgrad = 3x; attention fwd + replay
            // + backward (2.5x fwd) = 4.5x. The kept path drops one attention forward.
            const double step = 3 * m.linear_flop_per_token + 4.5 * attn_fwd;
            std::printf("%s T=%ld: %ld B per token and layer, %.2f GiB for one row; estimate: replay attention %.1f%% of step FLOPs\n",
                        m.name, T, bpt, gib, 100.0 * attn_fwd / step);
        }
    }
    std::printf("%s\n", bad ? "KEEP FAILED" : "KEEP OK");
    return bad ? 1 : 0;
}
"""


def test_keep_attention_policy_and_book(tmp_path):
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("needs a C++17 compiler")
    src = tmp_path / "probe.cpp"
    src.write_text(PROBE, encoding="utf-8")
    exe = tmp_path / "probe"
    subprocess.run([cxx, "-std=c++17", "-O1", "-Wall", "-Werror", f"-I{INCLUDE}", str(src), "-o", str(exe)], check=True,
                   capture_output=True, text=True)
    env = {**os.environ, "SUROGATE_FORK_KEEP_ATTENTION": "auto"}
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120, env=env)
    assert run.returncode == 0 and "KEEP OK" in run.stdout, run.stdout + run.stderr
    rows = re.findall(r"(Qwen3-\S+) T=(\d+): (\d+) B per token and layer, ([0-9.]+) GiB", run.stdout)
    got = {(name, int(t)): (int(b), float(g)) for name, t, b, g in rows}
    assert got[("Qwen3-0.6B", 32768)] == (4160, 3.55)
    assert got[("Qwen3-8B", 32768)][0] == 8320 and abs(got[("Qwen3-8B", 32768)][1] - 9.14) < 0.01


def test_dispatch_hooks_pinned():
    text = FLASH_ATTENTION.read_text(encoding="utf-8")
    assert re.search(
        r"if \(mOptions\.MoeRolloutParity\)\s*consistent_forward\(false\);\s*"
        r"else if \(!fork_keep_attention_restore\(layer_idx, out, lse, sinks != nullptr\)\)[^\n]*\n\s*backend\.forward\(params\);",
        text,
    )
    # Record after the sinks block (which the route excludes anyway), before the outputs are stored.
    fwd = text[text.index("void CompiledExecutor::dispatch_flash_attention(") : text.index("void CompiledExecutor::dispatch_flash_attention_backward(")]
    rec = fwd.index("fork_keep_attention_record(layer_idx, out, lse, sinks != nullptr);")
    assert fwd.index("apply_sinks_forward(out,\n                            lse,") < rec < fwd.rindex("store_tensor(op.outputs[0], out);")
    # The decode branch returns before either call.
    assert fwd.index("if (mExecutionRequest && mExecutionRequest->decoding())") < fwd.index("fork_keep_attention_restore")
    h = COMPILED_OPS_H.read_text(encoding="utf-8")
    assert "std::shared_ptr<surogate_fork::keep_attention::Store> mForkKeepAttention;" in h
    assert "bool fork_keep_attention_restore(int layer_idx, Tensor& out, Tensor& lse, bool has_sinks);" in h
    assert "void fork_keep_attention_record(int layer_idx, const Tensor& out, const Tensor& lse, bool has_sinks);" in h
    assert 'src/keep_attention_dispatch.cpp")   # T117' in CMAKE.read_text(encoding="utf-8")


def test_dispatch_inputs_pinned():
    text = DISPATCH.read_text(encoding="utf-8")
    # Only forwards a backward follows record: saves on, and the LoRA run state attached when LoRA is configured
    # (scoring/prefill disable saves; compute_ref_logprobs detaches the LoRA state for the DPO reference).
    flat = " ".join(text.split())
    assert ("return ka::is_training_forward(request->mode == ExecutionMode::Forward, request->disable_forward_saves, "
            "request->reduce_loss_on_completion, lora_configured, lora_state_attached);") in flat
    assert "training_forward(mExecutionRequest, mLoRAConfig != nullptr, mLoRARunState != nullptr)" in text
    assert "in.parity = options.MoeRolloutParity;" in text
    assert "mForkKeepAttention->book.forward_without_record(layer_idx, cap);" in text
    # the evaluation is told apart before the poisoning branch and only invalidates (captured or not)
    ev = flat.index("ka::is_eval_forward(mExecutionRequest->mode == ExecutionMode::Forward, "
                    "mExecutionRequest->reduce_loss_on_completion)) { if (mForkKeepAttention) "
                    "mForkKeepAttention->book.eval_forward(layer_idx); return; }")
    assert ev < flat.index("mForkKeepAttention->book.forward_without_record(layer_idx, cap);")
    assert "store.book.slot_for_record(layer_idx, att_bytes, lse_bytes, cap, alloc);" in text
    assert "slot_for_restore(layer_idx, out.bytes(), lse.bytes(), capturing(mRunState.MainStream))" in text
    assert 'std::getenv("SUROGATE_FORK_KEEP_ATTENTION_MARGIN_MIB")' in text
    # the process-wide count T121's plan line reads: every allocation added, every store's bytes taken off
    assert "store.bytes += want; ka::kept_bytes_total() += want;" in flat
    assert "~Store() { kept_bytes_total() -= bytes;" in flat


def test_a_full_fine_tune_keeps_no_slots():
    """Its optimizer state is allocated at the first optimizer step, after the first forward's slots took free memory
    down to the margin: without LoRA the record returns before any Store exists (no slot, so no restore), once said."""
    text = DISPATCH.read_text(encoding="utf-8")
    flat = " ".join(text.split())
    record = flat[flat.index("void CompiledExecutor::fork_keep_attention_record("):]
    gate = record.index("if (!ka::run_allows_slots(mLoRAConfig != nullptr)) {")
    assert gate < record.index("if (!mForkKeepAttention) mForkKeepAttention = std::make_shared<ka::Store>(); "
                               "ka::Store& store = *mForkKeepAttention;")
    assert "off in this run: no LoRA" in record[gate:gate + 600]
    header = (INCLUDE / "surogate_fork/keep_attention.h").read_text(encoding="utf-8")
    assert "inline bool run_allows_slots(bool lora_configured) { return lora_configured; }" in header


def test_eval_request_shape_the_predicate_reads():
    # make_eval_request sets reduce_loss_on_completion; execute_eval forwards a copy with mode Forward, so the mode
    # alone does not tell the evaluation apart. Every other Forward builder leaves the flag false.
    profile = (REPO / "csrc/src/runtime/executor/causal_lm_execution_profile.cpp").read_text(encoding="utf-8")
    ev = profile[profile.index("CausalLMExecutionProfile::make_eval_request(") :]
    ev = ev[: ev.index("return request;")]
    assert "request.mode = ExecutionMode::Eval;" in ev and "request.reduce_loss_on_completion = true;" in ev
    assert "disable_forward_saves" not in ev
    ge = GRAPH_EXECUTOR.read_text(encoding="utf-8")
    assert re.search(r"ExecutionRequest fwd = request;\s*fwd\.mode = ExecutionMode::Forward;\s*execute_forward\(fwd, comm\);", ge)


def test_fp8_transposed_images_primed_before_the_slots():
    # Both eager forward branches that prime the decided FP8 forward images also prime the W^T images when slots
    # may be kept, so the slots' margin test sees them (upstream primes W^T at the first backward).
    ge = GRAPH_EXECUTOR.read_text(encoding="utf-8")
    fwd = ge[ge.index("void GraphExecutor::execute_forward(") :]
    fwd = fwd[: fwd.index("auto run_ops = [&]()")]
    hook = ("if (fp8_weight_cache_enabled()) {\n            prime_fp8_weight_cache({});\n"
            "            // fork T117: kept attention slots fill free memory down to their margin during this forward\n"
            "            // (fork ledger T133: so do the kept GDN slots)\n"
            "            if (surogate_fork::keep_attention::may_keep(T, recompute_active) ||\n"
            "                surogate_fork::gdn_keep::may_keep(save_forward, mLoRAConfig != nullptr))\n"
            "                prime_fp8_weight_cache_transposed({});")
    assert fwd.count(hook) == 2
    assert fwd.index("const bool recompute_active =") < fwd.index(hook)
    assert '#include "surogate_fork/keep_attention.h"  // fork T117' in ge


def test_upstream_policy_the_switch_works_around():
    # att and lse are recomputed whenever recompute is on (share_policy always_recompute).
    text = ATTENTION_PY.read_text(encoding="utf-8")
    assert re.search(r'"lse",\s*\("B", "Hq", "T"\),\s*dtype="fp32",\s*save=True,\s*share_policy="always_recompute"', text)
