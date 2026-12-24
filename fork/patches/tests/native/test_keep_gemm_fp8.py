"""Ledger topic T152 (T130's kept projection outputs under the fp8-hybrid recipe), no GPU.

With SUROGATE_FORK_KEEP_GEMM=1 and SUROGATE_FORK_KEEP_GEMM_FP8=1, a frozen-base LoRA run on fp8-hybrid (the Qwen3-8B
LoRA r16 workload) keeps the forward's qkv, attention-output and gate/up outputs in T130's slots, and the recompute
replay binds them instead of running those three FP8 GEMMs, their E4M3 input quantizations and their LoRA forwards
(surogate_fork/keep_gemm_fp8.h; the executor side is T130's fork/native/src/keep_gemm_dispatch.cpp).

The probe compiles keep_gemm.h, keep_gemm_fp8.h and T117's keep_attention.h and checks:
- the switch's values (T130's), value by value against surogate/_fork/switch_values.py;
- the lift: T130's RunFacts allow fp8-hybrid (FP8 forward and delayed scaling) only with the switch, never NVFP4,
  and every other T130 condition still keeps it off; T130's own rows (no lift) are unchanged;
- the "on but cannot act" reasons, the ready-flag rule and the W^T priming rule;
- the plan for Qwen3-8B at B=2, T=2048 (4096 tokens per micro-step): 272 MiB per layer, all 36 layers in
  9792 MiB, 30 layers plus one attention output at 8 GiB, never over the budget, 4.2e13 replay GEMM FLOP;
- the FP8 ready flags in a real-order replay under JIT scaling: with the restore consuming the flag the flags seen by
  every matmul that runs are upstream's; without it the next forward's first projection reads a stale buffer.
A bit-exact emulation of the amax record (unsigned atomicMax on the float bits, zeroed once per step, read only by
the optimizer step's history update) in the real order shows that skipping the replay's records of the three kept
projections leaves histories and scales bit-identical. Pins: the restore's flag consumption, the run facts, the
GraphExecutor hunk (before T130's prepare, outside capture), the compiled_ops.h declaration, the code the argument
rests on (no inp_quant in the backward, the fused norm's and SwiGLU's pre-quantization gated on JIT scaling), and
the Python side (T100's blocker, the start-up value check). Bits, step time and memory on the card are
GPU-unverified: fork/card/experiments.toml T152-8b.
"""

import os
import random
import re
import shutil
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from surogate._fork import keep_gemm
from surogate._fork import switch_values as sv

REPO = Path(__file__).resolve().parents[4]
INCLUDE = REPO / "fork/native/include"
DISPATCH = REPO / "fork/native/src/keep_gemm_dispatch.cpp"
GRAPH_EXEC = REPO / "csrc/src/runtime/executor/graph_executor.cpp"
COMPILED_OPS_H = REPO / "csrc/src/runtime/executor/compiled_ops.h"
MATMUL = REPO / "csrc/src/runtime/ops/matmul.cpp"
MATMUL_SWIGLU = REPO / "csrc/src/runtime/ops/matmul_swiglu.cpp"
FUSED_NORM = REPO / "csrc/src/runtime/ops/fused_residual_rmsnorm.cpp"
RECIPE = REPO / "csrc/src/recipes/fp8_hybrid/fp8_hybrid_recipe.cpp"
RUN_STATE = REPO / "csrc/src/runtime/dsl/dsl_run_state.cpp"
MBA = REPO / "surogate/_fork/micro_batch_auto.py"

VALUES = ["", "0", "1", "on", "off", "true", "yes", "2", " 1", "1 ", "ON", "auto"]

PROBE = r"""
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include "surogate_fork/keep_attention.h"
#include "surogate_fork/keep_gemm.h"
#include "surogate_fork/keep_gemm_fp8.h"
namespace kg = surogate_fork::keep_gemm;
namespace kf = surogate_fork::keep_gemm_fp8;
static int bad = 0;
#define EXPECT(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++bad; } } while (0)
static const char* verdict(const char* v) {
    try { return kf::parse_switch(v) ? "on" : "off"; } catch (const std::invalid_argument&) { return "refused"; }
}
static std::string str(const char* s) { return s ? s : "(null)"; }

// Qwen3-8B: hidden 4096, 32 q heads and 8 kv heads of 128, intermediate 12288, 36 layers; B=2, T=2048.
static std::vector<kg::Candidate> qwen3_8b(long BT) {
    std::vector<kg::Candidate> c;
    for (int L = 0; L < 36; ++L) {  // graph order: qkv, att_out, up (fused gate/up)
        c.push_back({L, kg::kQKV, std::size_t(BT) * 6144 * 2, 4096, 2});
        c.push_back({L, kg::kAttnOut, std::size_t(BT) * 4096 * 2, 4096, 2});
        c.push_back({L, kg::kMLPUp, std::size_t(BT) * 24576 * 2, 4096, 2});
    }
    return c;
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) std::printf("value [%s] %s\n", argv[i], verdict(argv[i]));
    EXPECT(std::string(verdict(nullptr)) == "off");

    // The lift: T130's rows without it are unchanged.
    kg::RunFacts hybrid; hybrid.fp8_or_fp4_forward = true; hybrid.fp8_delayed_scaling = true;
    EXPECT(!kg::run_allows(hybrid));
    EXPECT(str(kg::off_reason(hybrid)) == "FP8/FP4 forward recipe");
    { auto x = hybrid; x.fp8_hybrid_lifted = true; EXPECT(kg::run_allows(x)); EXPECT(kg::off_reason(x) == nullptr); }
    { auto x = hybrid; x.fp8_hybrid_lifted = true; x.weight_manager = true; EXPECT(!kg::run_allows(x));
      EXPECT(str(kg::off_reason(x)) == "weight manager (offload, streaming or sharding)"); }
    { auto x = hybrid; x.fp8_hybrid_lifted = true; x.tiled_mlp = true; EXPECT(!kg::run_allows(x)); }
    { auto x = hybrid; x.fp8_hybrid_lifted = true; x.full_finetune = true; EXPECT(!kg::run_allows(x));
      EXPECT(str(kg::off_reason(x)) == "no LoRA"); }
    { kg::RunFacts x; x.fp8_hybrid_lifted = true; EXPECT(kg::run_allows(x)); }  // a BF16 run: T130 as before
    EXPECT(kf::lifts(true, true, false));
    EXPECT(!kf::lifts(false, true, false));   // switch off
    EXPECT(!kf::lifts(true, false, false));   // BF16: nothing to lift
    EXPECT(!kf::lifts(true, true, true));     // an FP4 forward stays recomputed
    EXPECT(!kf::lifts(true, false, true));    // NVFP4

    // "on but cannot act"
    EXPECT(kf::idle_reason(false, false, true, false, true) == nullptr);
    EXPECT(str(kf::idle_reason(true, false, true, false, true)) == "SUROGATE_FORK_KEEP_GEMM is off (T152 only widens T130)");
    EXPECT(str(kf::idle_reason(true, true, false, true, true)) == "NVFP4 forward recipe (its projections stay recomputed)");
    EXPECT(str(kf::idle_reason(true, true, false, false, true)).find("not fp8-hybrid") != std::string::npos);
    EXPECT(str(kf::idle_reason(true, true, true, false, false)) == "recompute is off (there is no replay)");
    EXPECT(kf::idle_reason(true, true, true, false, true) == nullptr);  // it acts

    // the ready-flag rule (T31's) and the W^T priming rule (execute_backward's)
    EXPECT(kf::restore_consumes_ready_flag(true, false));
    EXPECT(!kf::restore_consumes_ready_flag(false, false));
    EXPECT(!kf::restore_consumes_ready_flag(true, true));
    EXPECT(kf::primes_transposed_before_forward(true, true, false, true));
    EXPECT(kf::primes_transposed_before_forward(true, false, true, false));
    EXPECT(!kf::primes_transposed_before_forward(true, false, true, true));
    EXPECT(!kf::primes_transposed_before_forward(true, false, false, false));
    EXPECT(!kf::primes_transposed_before_forward(false, true, true, false));
    // execute_backward's capture decision, not the forward's: a backward with a non-capturable op, doc masking,
    // capture-unsafe ops or a tiled MLP runs eagerly and (cache off) never builds W^T images
    for (int m = 0; m < 32; ++m) {
        const bool en = m & 1, cap = m & 2, doc = m & 4, unsafe = m & 8, tiled = m & 16;
        EXPECT(kf::backward_captures(en, cap, doc, unsafe, tiled) == (en && cap && !doc && !unsafe && !tiled));
    }
    // upstream's two priming branches of execute_backward, over every input: capturing primes W^T when
    // !captures_follow_decision || cache; otherwise only when the cache is on
    for (int m = 0; m < 128; ++m) {
        const bool cache = m & 1, cfd = m & 2, en = m & 4, cap = m & 8, doc = m & 16, unsafe = m & 32, tiled = m & 64;
        const bool use_graphs_bwd = en && cap && !doc && !unsafe && !tiled;
        const bool upstream = use_graphs_bwd ? (!cfd || cache) : cache;
        EXPECT(kf::primes_transposed_before_forward(true, cache, kf::backward_captures(en, cap, doc, unsafe, tiled),
                                                    cfd) == upstream);
    }
    // the plan keeps nothing: the "on but cannot act" line, not the acts line
    EXPECT(str(kf::plan_idle_reason(0)) == "T130's plan keeps no output (free memory below the margin)");
    EXPECT(kf::plan_idle_reason(1) == nullptr);

    // Qwen3-8B, 4096 tokens per micro-step.
    const std::size_t M = std::size_t(1) << 20, G = std::size_t(1) << 30;
    const auto c = qwen3_8b(4096);
    std::size_t per_layer = c[0].bytes + c[1].bytes + c[2].bytes;
    std::printf("layer8b bytes=%zu\n", per_layer);
    double flop_all = 0;
    for (const auto& x : c) flop_all += double(x.bytes / x.elem_bytes) * 2.0 * double(x.in_features);
    std::printf("flop8b all=%.6e\n", flop_all);
    for (std::size_t budget : {std::size_t(9792) * M, 8 * G, std::size_t(5) * G + 300 * M}) {
        kg::Plan p; p.set(c, kg::plan(c, budget));
        int full = 0, att_extra = 0;
        for (int L = 0; L < 36; ++L) {
            const bool q = p.keeps(L, kg::kQKV), a = p.keeps(L, kg::kAttnOut), u = p.keeps(L, kg::kMLPUp);
            if (q && a && u) ++full; else if (a) ++att_extra;
        }
        std::printf("plan8b budget=%zu full=%d extra_att=%d bytes=%zu count=%d\n", budget >> 20, full, att_extra,
                    p.bytes(), p.count());
    }
    // never over the budget, and a larger budget never keeps less, for a sweep
    std::size_t last = 0;
    for (std::size_t b = 0; b <= 12 * G; b += 97 * M) {
        kg::Plan p; p.set(c, kg::plan(c, b));
        EXPECT(p.bytes() <= b);
        EXPECT(p.bytes() >= last);
        last = p.bytes();
    }
    std::printf("bad %d\n", bad);
    return bad == 0 ? 0 : 1;
}
"""


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("no C++ compiler to build the T152 probe")
    work = tmp_path_factory.mktemp("keep_gemm_fp8")
    (work / "probe.cpp").write_text(PROBE, encoding="utf-8")
    build = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{INCLUDE}", str(work / "probe.cpp"),
                            "-o", str(work / "probe")], capture_output=True, text=True, timeout=120)
    assert build.returncode == 0, build.stderr[-3000:]
    environ = {k: v for k, v in os.environ.items() if not k.startswith("SUROGATE_FORK_KEEP_")}
    r = subprocess.run([str(work / "probe"), *VALUES], capture_output=True, text=True, timeout=30, env=environ)
    return r


def test_header_checks(probe):
    assert probe.returncode == 0, probe.stdout + probe.stderr
    assert "bad 0" in probe.stdout


def test_switch_values_match_the_start_up_check(probe):
    native = dict(re.findall(r"value \[(.*?)\] (\w+)", probe.stdout))
    assert set(native) == set(VALUES)
    for value in VALUES:
        python = sv.refusal(keep_gemm.ENV_FP8, value)
        if native[value] == "refused":
            assert python is not None and python.startswith(f"{keep_gemm.ENV_FP8}={value} is not accepted"), value
        else:
            assert python is None, (value, python)
            assert keep_gemm.enabled(value) == (native[value] == "on"), value
    assert native["on"] == "on" and native["off"] == "off" and native["true"] == "refused"


def test_qwen3_8b_plan(probe):
    out = probe.stdout
    per_layer = int(re.search(r"layer8b bytes=(\d+)", out).group(1))
    assert per_layer == 4096 * (6144 + 4096 + 24576) * 2 == 272 * 2**20  # 285 MB per layer
    rows = {int(b): (int(f), int(a), int(n), int(k))
            for b, f, a, n, k in re.findall(r"plan8b budget=(\d+) full=(\d+) extra_att=(\d+) bytes=(\d+) count=(\d+)", out)}
    assert rows[9792] == (36, 0, 36 * per_layer, 108)            # all 36 layers: 9.56 GiB
    assert rows[8192] == (30, 1, 30 * per_layer + 32 * 2**20, 91)  # equal FLOP/byte: whole layers, then a smaller one
    assert rows[5420][0] == 19
    flop_all = float(re.search(r"flop8b all=(\S+)", out).group(1))
    # 2 x 4096 tokens x (4096 x (6144 + 4096 + 24576)) x 36 layers: the replay GEMMs T152 can remove
    assert flop_all == pytest.approx(2 * 4096 * 4096 * (6144 + 4096 + 24576) * 36)
    assert flop_all == pytest.approx(4.205e13, rel=0.001)


# -- FP8 ready flags in the real replay order (JIT scaling) --------------------------------------------------------

LN1, LN2, ATT, SWIGLU = 1, 2, 4, 8


def replay_and_next_forward(layers, kept, consume_on_restore, down_dropped=True):
    """DslRunState's flag word through a backward's replays (layers L-1..0) and the next forward's first projection.

    Producers (JIT scaling only): the fused residual norm of a layer's LN1/LN2 pre-quantizes and sets the flag; the
    fused matmul+SwiGLU sets SWIGLU. Layer 0's LN1 is a plain RMSNorm (no fused residual), so it sets nothing; the
    next forward's layer-0 qkv then consumes LN1 only if a stale flag is left. Returns what each matmul that runs
    saw (op, layer, ready) and that stale read.
    """
    flags = 0
    seen = []

    def consume(flag):
        nonlocal flags
        ready = bool(flags & flag)
        flags &= ~flag
        return ready

    for L in reversed(range(layers)):
        if L > 0:
            flags |= LN1                              # fused_residual_rmsnorm (ln1 of layer L)
        if L in kept:
            if consume_on_restore:
                consume(LN1)                          # T152: the restored qkv consumes the flag
        else:
            seen.append(("qkv", L, consume(LN1)))
        if L in kept:
            if consume_on_restore:
                consume(ATT)
        else:
            seen.append(("att_out", L, consume(ATT)))
        flags |= LN2                                  # fused_residual_rmsnorm (ln2)
        if L in kept:
            if consume_on_restore:
                consume(LN2)                          # the restore rebuilds SwiGLU but does not pre-quantize it
        else:
            seen.append(("up", L, consume(LN2)))
            flags |= SWIGLU                           # matmul_swiglu pre-quantizes for down
        if down_dropped:
            consume(SWIGLU)                           # T31: the dead down matmul consumes the flag
        else:
            seen.append(("down", L, consume(SWIGLU)))
    stale = consume(LN1)                              # next forward, layer 0 qkv after a plain RMSNorm
    return seen, stale


def test_restored_matmuls_consume_the_flags_dispatch_matmul_would_have():
    for layers in (1, 2, 5):
        base, base_stale = replay_and_next_forward(layers, kept=set(), consume_on_restore=True)
        assert not base_stale
        for kept in ({0}, {layers - 1}, set(range(layers)), set(range(0, layers, 2))):
            seen, stale = replay_and_next_forward(layers, kept, consume_on_restore=True)
            assert not stale, (layers, kept)
            assert seen == [s for s in base if s[1] not in kept], (layers, kept)


def test_without_the_consumption_a_stale_ln1_flag_is_read():
    base, _ = replay_and_next_forward(3, kept=set(), consume_on_restore=True)
    # layer 1 kept: the replayed layer 0 qkv (after a plain RMSNorm) would read layer 1's quantized ln1 as ready
    seen, _ = replay_and_next_forward(3, kept={1}, consume_on_restore=False)
    assert ("qkv", 0, True) in seen and ("qkv", 0, False) in base
    # every layer kept: the next forward's layer 0 qkv would
    _, stale = replay_and_next_forward(3, kept={0, 1, 2}, consume_on_restore=False)
    assert stale


def test_down_run_without_the_swiglu_flag_quantizes_itself():
    # T31 off: the down matmul of a restored layer finds no SWIGLU flag and runs its own JIT quantization; the pins
    # below check that both quantizations are the same two kernels on the same input.
    seen, _ = replay_and_next_forward(2, kept={1}, consume_on_restore=True, down_dropped=False)
    assert ("down", 1, False) in seen and ("down", 0, True) in seen


# -- the amax record in the real order (fp8-hybrid: delayed scaling) -----------------------------------------------


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def record(buf, q, values):
    """handle_absmax_reduction: fmaxf(|v|) per thread, then unsigned atomicMax on the float bits into buf[q]."""
    m = 0.0
    for v in values:
        m = max(m, abs(f32(v)))
    buf[q] = max(buf[q], bits(m))


def train(steps, ga, layers, kept, t152, noise=0.0, seed=0):
    rng = random.Random(seed)
    nq = layers * 4  # FWD_LN1 (qkv), FWD_ATT (att_out), FWD_LN2 (up), FWD_SWIGLU (down)
    hist = [[0.0] * 4 for _ in range(nq)]
    scales = [1.0] * nq
    for _ in range(steps):
        recorded = [0] * nq  # GraphExecutor::begin_step at micro step 0
        for _ in range(ga):
            acts = {}
            for L in range(layers):
                for kind in range(4):
                    acts[(L, kind)] = [rng.uniform(-8, 8) * (1 + L) for _ in range(16)]
                    record(recorded, L * 4 + kind, acts[(L, kind)])
            for L in reversed(range(layers)):
                for kind in range(3):  # down is dead in the replay (T31/T131) either way
                    if t152 and L in kept:
                        continue  # restored: no GEMM, no quantization, no record
                    vals = [v * (1 + noise) for v in acts[(L, kind)]]
                    record(recorded, L * 4 + kind, vals)
        for q in range(nq):  # delayed_scaling_update at the optimizer step (MAX over the history)
            new = struct.unpack("<f", struct.pack("<I", recorded[q]))[0]
            hist[q] = [new] + hist[q][:-1]
            amax = max(hist[q])
            scales[q] = f32(448.0 / amax) if amax > 0 else scales[q]
    return hist, [bits(s) for s in scales]


def test_skipping_the_kept_projections_records_leaves_histories_and_scales_bit_identical():
    for seed in range(4):
        for kept in ({0}, {1, 2}, {0, 1, 2}):
            assert train(5, 3, 3, kept, t152=False, seed=seed) == train(5, 3, 3, kept, t152=True, seed=seed)


def test_the_claim_needs_the_replay_to_reproduce_the_forward():
    a = train(3, 2, 2, {0, 1}, t152=False, noise=1e-3)
    b = train(3, 2, 2, {0, 1}, t152=True, noise=1e-3)
    assert a != b


# -- pins -----------------------------------------------------------------------------------------------------------


def flat(path):
    return " ".join(path.read_text(encoding="utf-8").split())


def test_dispatch_contract():
    text = flat(DISPATCH)
    for line in (
        '#include "surogate_fork/keep_gemm_fp8.h"',
        "r.fp8_hybrid_lifted = kf::lifts(kf::enabled(), recipe != nullptr && recipe->is_fp8_hybrid(), "
        "recipe != nullptr && recipe->uses_fp4_forward());",
        "if (!mInReplay) note_keep_gemm_fp8(mRecipe, mRecomputeEnabled); // ledger T152 "
        "if (!kg::enabled() || mInReplay || capturing(mRunState.MainStream)) return;",
        "if (kf::restore_consumes_ready_flag(mRecipe != nullptr && mRecipe->uses_fp8_forward(), f.gate_weight) && "
        "op.attrs.matmul_op.has_value()) {",
        "const DslRunState::FP8BufferReady flag = fp8_ready_flag_for_matmul_op(*op.attrs.matmul_op); "
        "if (flag != DslRunState::FP8Ready_None) mRunState.consume_fp8_buffer_ready(flag);",
        "bool CompiledExecutor::fork_keep_gemm_fp8_primes(const CompiledGraph& graph, long T) {",
        "[fork T152] keep GEMM FP8: on but cannot act: %s",
        "static void note_keep_gemm_fp8_acts(const kg::Store& store) { "
        "if (const char* why = kf::plan_idle_reason(store.plan.count())) { "
        'std::fprintf(stderr, "[fork T152] keep GEMM FP8: on but cannot act: %s\\n", why); return; }',
        "[fork T152] keep GEMM FP8: T130 keeps %d projection outputs",
    ):
        assert line in text, line
    # the flag is consumed after the slot lookup succeeded and before the op is skipped
    body = text[text.index("bool CompiledExecutor::fork_keep_gemm_restore("):]
    assert body.index("if (s == nullptr) return false;") < body.index("consume_fp8_buffer_ready(flag)") < \
        body.index("kept.Data = static_cast<std::byte*>(s->att);")


def test_graph_executor_primes_the_transposed_images_before_t130_plans():
    text = flat(GRAPH_EXEC)
    hunk = ("// fork ledger T152: T130 plans under fp8-hybrid next; the backward's W^T images are primed first, so it "
            "sees them if (!in_capture && mCompiledExecutor->fork_keep_gemm_fp8_primes(*mCompiledForward, T) && "
            "surogate_fork::keep_gemm_fp8::primes_transposed_before_forward( true, fp8_weight_cache_enabled(), "
            "surogate_fork::keep_gemm_fp8::backward_captures( mBackwardGraphsEnabled, mBackwardGraphCapturable, "
            "doc_masking_active, has_capture_unsafe_ops, mCompiledBackward && !mCompiledBackward->mlp_tile_groups.empty()), "
            "surogate_fork::fp8_frozen::captures_follow_decision())) "
            "prime_fp8_weight_cache_transposed({}); "
            "if (!in_capture) mCompiledExecutor->fork_keep_gemm_prepare(*mCompiledForward, T); // fork ledger T130")
    assert hunk in text
    assert '#include "surogate_fork/keep_gemm_fp8.h" // fork ledger T152' in text
    # the backward's own priming condition is the one mirrored
    assert ("if (!surogate_fork::fp8_frozen::captures_follow_decision() || fp8_weight_cache_enabled()) { "
            "prime_fp8_weight_cache({}); prime_fp8_weight_cache_transposed({}); }") in text
    assert "} else if (!in_capture) { if (fp8_weight_cache_enabled()) { prime_fp8_weight_cache_transposed({}); }" in text
    # ... and the backward's capture decision is the one backward_captures mirrors: the same terms, and the
    # doc-masking and capture-unsafe terms equal the forward's ones the hunk passes
    assert ("const bool needs_split_bwd = doc_masking_active_bwd || has_capture_unsafe_bwd || has_tiled_mlp_bwd;"
            in text)
    assert ("const bool use_graphs = mBackwardGraphsEnabled && mBackwardGraphCapturable && !in_capture && "
            "!needs_split_bwd;") in text
    assert "const bool has_tiled_mlp_bwd = mCompiledBackward && !mCompiledBackward->mlp_tile_groups.empty();" in text
    assert ("const bool doc_masking_active_bwd = (mDocMaskingNumDocs > 0) && !force_full_capture_bwd;" in text and
            "const bool doc_masking_active = doc_masking_active_raw && !force_full_capture;" in text and
            "const bool doc_masking_active_raw = (mDocMaskingNumDocs > 0);" in text)
    assert ("graph_has_capture_unsafe_ops(mCompiledForward ? mCompiledForward.get() : mCompiledBackward.get());"
            in text)
    assert "const bool has_capture_unsafe_ops = graph_has_capture_unsafe_ops(mCompiledForward.get());" in text
    assert "bool fork_keep_gemm_fp8_primes(const CompiledGraph& graph, long T); // fork ledger T152" in flat(COMPILED_OPS_H)


def test_the_code_the_bit_argument_rests_on():
    matmul = flat(MATMUL)
    backward = matmul[matmul.index("void CompiledExecutor::dispatch_matmul_backward("):]
    assert "inp_quant" not in backward  # the backward never reads the forward's FP8 buffers
    assert "skip_weight_grad = (grad == nullptr || !grad->Data);" in backward
    recipe = flat(RECIPE)
    assert "if (!ctx.skip_weight_grad && ctx.dweight) { // Quantize-and-transpose input activation to E4M3" in recipe
    # JIT pre-quantization (the only flag producers) is off under delayed scaling; fp8-hybrid always builds it
    assert "mRunState.has_fp8_forward() && !mRunState.has_fp8_delayed_scaling() &&" in flat(FUSED_NORM)
    sw = flat(MATMUL_SWIGLU)
    assert "mRunState.has_fp8_forward() && !mRunState.has_fp8_delayed_scaling()) {" in sw
    assert "if (options.fp8_hybrid_enabled()) { modules::FP8ScalingConfig fp8_cfg{};" in flat(RUN_STATE)
    # the pre-quantization and the matmul's own JIT path are the same two kernels on the same input
    assert ("abs_max(fp8_buf.abs_max(), swiglu_flat, num_elements, mRunState.DeviceProp, mRunState.MainStream); "
            "quantize_with_abs_max(fp8_buf, fp8_buf.scale(), swiglu_flat, fp8_buf.abs_max(), num_elements,") in sw
    assert ("abs_max(inp_fp8.abs_max(), *ctx.inp, num_elements, rs.DeviceProp, ctx.stream); "
            "quantize_with_abs_max(inp_fp8, inp_fp8.scale(), *ctx.inp, inp_fp8.abs_max(), num_elements,") in recipe
    # the delayed path quantizes with the step's scale and records into the per-layer slot
    assert "scaling_state->get_recorded_amax_ptr(qidx), // Record amax for next iteration" in recipe


# -- Python side ----------------------------------------------------------------------------------------------------


def cfg(**kw):
    base = dict(lora=True, recompute=True, recipe="bf16", offload_master=False, shard_weights=False)
    base.update(kw)
    return SimpleNamespace(**base)


def test_t100_sees_t130_under_fp8_hybrid_only_with_the_switch():
    on = {"SUROGATE_FORK_KEEP_GEMM": "1"}
    assert keep_gemm.applies(cfg(), on)
    for recipe in ("fp8_hybrid", "fp8-hybrid"):
        assert not keep_gemm.applies(cfg(recipe=recipe), on)
        for value in ("1", "on"):
            assert keep_gemm.applies(cfg(recipe=recipe), {**on, keep_gemm.ENV_FP8: value})
        assert not keep_gemm.applies(cfg(recipe=recipe), {keep_gemm.ENV_FP8: "1"})  # T130 off
        assert not keep_gemm.applies(cfg(recipe=recipe, recompute=False), {**on, keep_gemm.ENV_FP8: "1"})
        assert not keep_gemm.applies(cfg(recipe=recipe, lora=False), {**on, keep_gemm.ENV_FP8: "1"})
    assert not keep_gemm.applies(cfg(recipe="nvfp4"), {**on, keep_gemm.ENV_FP8: "1"})
    assert "or fp8_hybrid with SUROGATE_FORK_KEEP_GEMM_FP8, T152" in MBA.read_text(encoding="utf-8")


def test_the_start_up_check_refuses_a_wrong_value():
    with pytest.raises(ValueError) as e:
        sv.check_native_switches({keep_gemm.ENV_FP8: "true"})
    assert "SUROGATE_FORK_KEEP_GEMM_FP8=true is not accepted: expected 0, off, 1 or on" in str(e.value)
    sv.check_native_switches({keep_gemm.ENV_FP8: "on"})
