"""Ledger topic T131 (T31's replay mask under FP8 delayed scaling).

fp8-hybrid always builds the FP8 scaling state, so T31 (SUROGATE_FORK_REPLAY_DCE=1) skipped nothing there. With
SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED=1 the replay skips the dead down GEMM under delayed scaling too, but only an op
whose amax record (its delayed-scaling quantizer index) an op of the same layer's forward already wrote.

- The probe compiles fork/native/include/surogate_fork/replay_live_mask.h as host C++ against a model of one dense
  Qwen3 fp8-hybrid layer (fused gate/up + SwiGLU, as the compiled graph has it) and prints the replay's op list for
  T31 alone (every op runs) and with T131 (down and its view skipped), the subset check of the skipped ops'
  quantizer indices, an op whose index only the replay would record (kept, together with the view feeding it), and
  the switch parsing.
- A bit-exact emulation of the record (handle_absmax_reduction: unsigned atomicMax on the float bits) in the real
  call order (begin_step at micro step 0, forward layers 0..L-1, backward replays L-1..0, GA micro steps, history
  update in the optimizer step) shows identical amax histories and scales with and without the replay's records,
  and that the claim depends on the replay quantizing the forward's bits.
- Pins on the upstream code the argument rests on.
"""

import os
import random
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
FORK_INCLUDE = REPO / "fork/native/include"
REPLAY = REPO / "csrc/src/runtime/executor/compiled_ops_execute.cpp"
QUANT = REPO / "csrc/src/recipes/fp8_hybrid/kernels/quant.cu"
KUTIL = REPO / "csrc/src/kernels/kernel_utils.cuh"
DELAYED = REPO / "csrc/src/recipes/fp8_hybrid/kernels/delayed_scaling.cu"
RECIPE = REPO / "csrc/src/recipes/fp8_hybrid/fp8_hybrid_recipe.cpp"
GRAPH_EXEC = REPO / "csrc/src/runtime/executor/graph_executor.cpp"
HELPERS = REPO / "csrc/src/runtime/executor/graph_executor_helpers.cpp"
SWIGLU = REPO / "csrc/src/runtime/ops/swiglu.cpp"
MATMUL_SWIGLU = REPO / "csrc/src/runtime/ops/matmul_swiglu.cpp"
FUSED_NORM = REPO / "csrc/src/runtime/ops/fused_residual_rmsnorm.cpp"
MATMUL = REPO / "csrc/src/runtime/ops/matmul.cpp"

PROBE = r"""
#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include "surogate_fork/replay_live_mask.h"

namespace rlm = surogate_fork::replay_live_mask;

enum class Slot { Mapped, Saved, Parameter, LN1, LN1RSTD, QKV, Att, LSE, AttOut, LN2, LN2RSTD, MLPUp, SwiGLU, MLPDown,
                  Residual };
// Quantizer kinds of fp8_quantizer_index (graph_executor_helpers.cpp): QKV -> FWD_LN1, AttnOut -> FWD_ATT,
// MLPUp -> FWD_LN2, MLPDown -> FWD_SWIGLU; the index is layer * 4 + kind here.
enum Kind { LN1 = 0, ATT = 1, LN2 = 2, SWIGLU = 3, NONE = -1 };
struct Ref { int tensor_id = -1; bool is_gradient = false; std::string name; int layer_idx = -1; Slot slot = Slot::Mapped; };
struct Op { std::string type; std::vector<Ref> inputs, outputs; int kind = NONE; int layer = -1; };
struct Graph {
    std::vector<Op> ops;
    int num_tensors = 0;
    std::vector<std::size_t> layer_start_indices, layer_end_indices;
};

static std::map<std::string, int> ids;
static int tid(const std::string& n) {
    auto it = ids.find(n);
    if (it != ids.end()) return it->second;
    const int id = static_cast<int>(ids.size());
    ids[n] = id;
    return id;
}
struct R { std::string name; Slot slot = Slot::Mapped; int layer = -1; bool grad = false; };
static Ref ref(const R& r) { return Ref{tid(r.name), r.grad, r.name, r.layer, r.slot}; }
static Op op(const std::string& type, std::vector<R> in, std::vector<R> out, int kind = NONE, int layer = -1) {
    Op o; o.type = type; o.kind = kind; o.layer = layer;
    for (auto& r : in) o.inputs.push_back(ref(r));
    for (auto& r : out) o.outputs.push_back(ref(r));
    return o;
}

// One dense Qwen3 layer as the fp8-hybrid graph has it: the gate/up projection is fused with SwiGLU (MatmulSwiGLU,
// not prunable); the down projection's output reaches the next block only through a view.
static void block(Graph& g, int L, const std::string& x_in, const std::string& variant) {
    const std::string p = "blocks[" + std::to_string(L) + "].";
    g.layer_start_indices.push_back(g.ops.size());
    g.ops.push_back(op("FusedResidualRMSNorm", {{x_in}, {"residual_in" + std::to_string(L)}},
                       {{p + "res_att", Slot::Residual, L}, {p + "ln1", Slot::LN1, L}, {p + "ln1_rstd", Slot::LN1RSTD, L}}));
    g.ops.push_back(op("Matmul", {{p + "ln1", Slot::LN1, L}, {p + "qkv_weight", Slot::Parameter}}, {{p + "qkv", Slot::QKV, L}}, LN1, L));
    g.ops.push_back(op("QKVQKNormRoPE", {{p + "qkv", Slot::QKV, L}}, {{p + "qkv_rope", Slot::QKV, L}}));
    g.ops.push_back(op("FlashAttention", {{p + "qkv_rope", Slot::QKV, L}}, {{p + "att", Slot::Att, L}, {p + "lse", Slot::LSE, L}}));
    g.ops.push_back(op("Matmul", {{p + "att", Slot::Att, L}, {p + "out_weight", Slot::Parameter}}, {{p + "att_out", Slot::AttOut, L}}, ATT, L));
    g.ops.push_back(op("FusedResidualRMSNorm", {{p + "att_out", Slot::AttOut, L}, {p + "res_att", Slot::Residual, L}},
                       {{p + "res_ffn", Slot::Residual, L}, {p + "ln2", Slot::LN2, L}, {p + "ln2_rstd", Slot::LN2RSTD, L}}));
    g.ops.push_back(op("MatmulSwiGLU", {{p + "ln2", Slot::LN2, L}, {p + "mlp_up_weight", Slot::Parameter}},
                       {{p + "mlp_up", Slot::MLPUp, L}, {p + "swiglu", Slot::SwiGLU, L}}, LN2, L));
    if (variant == "replay_only") {
        // A view of the activation feeding a second down-kind matmul whose output nothing reads either.
        g.ops.push_back(op("View", {{p + "swiglu", Slot::SwiGLU, L}}, {{p + "swiglu_v"}}));
        g.ops.push_back(op("Matmul", {{p + "swiglu_v"}, {p + "extra_weight", Slot::Parameter}}, {{p + "extra_out"}}, SWIGLU, L));
    }
    g.ops.push_back(op("Matmul", {{p + "swiglu", Slot::SwiGLU, L}, {p + "mlp_down_weight", Slot::Parameter}},
                       {{p + "mlp_down_flat", Slot::MLPDown, L}}, SWIGLU, L));
    g.ops.push_back(op("View", {{p + "mlp_down_flat", Slot::MLPDown, L}}, {{p + "mlp_down", Slot::MLPDown, L}}));
    g.layer_end_indices.push_back(g.ops.size());
}

int main(int argc, char** argv) {
    const std::string variant = argc > 1 ? argv[1] : "base";
    if (variant == "parse") {
        const char* cases[][2] = {{nullptr, "1"}, {"", "1"}, {"0", "1"}, {"1", "1"}, {"1", "0"}, {"2", "1"},
                                  {"yes", "1"}, {"on", "1"}, {" 1", "1"}, {"0", "0"}};
        for (auto& c : cases) {
            const bool dce = std::string(c[1]) == "1";
            try {
                std::printf("parse %s %d %d\n", c[0] ? (*c[0] ? c[0] : "<empty>") : "<unset>", dce ? 1 : 0,
                            rlm::parse_fp8_delayed_switch(c[0], dce) ? 1 : 0);
            } catch (const std::invalid_argument& e) {
                std::printf("parse %s %d throws %s\n", c[0] ? c[0] : "<unset>", dce ? 1 : 0, e.what());
            }
        }
        return 0;
    }
    if (variant == "validate") {
        // What GraphExecutor::init_compiled_execution does when the executor is built: no replay, no active().
        try {
            rlm::validate_switches();
            std::printf("validated\n");
        } catch (const std::invalid_argument& e) {
            std::printf("throws %s\n", e.what());
        }
        try {
            rlm::validate_switches();
            std::printf("validated again\n");
        } catch (const std::invalid_argument& e) {
            std::printf("throws again %s\n", e.what());
        }
        return 0;
    }
    if (variant == "active") {
        // Process-level reading of both variables (the caller passes has_fp8_delayed_scaling()).
        try {
            std::printf("active_nondelayed %d\n", rlm::active(false) ? 1 : 0);
            std::printf("active_delayed %d\n", rlm::active(true) ? 1 : 0);
            std::printf("active_delayed %d\n", rlm::active(true) ? 1 : 0);
        } catch (const std::invalid_argument& e) {
            std::printf("throws %s\n", e.what());
        }
        return 0;
    }
    Graph fwd;
    block(fwd, 0, "x0", variant);
    block(fwd, 1, "blocks[0].mlp_down", variant);
    fwd.num_tensors = static_cast<int>(ids.size());

    std::vector<std::string> save_list;
    for (int L = 0; L < 2; ++L) {
        const std::string p = "blocks[" + std::to_string(L) + "].";
        for (const char* f : {"ln1", "ln1_rstd", "qkv_rope", "att", "lse", "ln2", "ln2_rstd", "mlp_up", "swiglu",
                              "res_att", "res_ffn"}) {
            save_list.push_back(p + f);
        }
    }
    Graph bwd;
    for (int L = 1; L >= 0; --L) {
        const std::string p = "blocks[" + std::to_string(L) + "].";
        bwd.ops.push_back(op("MatmulBackward", {{"d_" + p + "mlp_down", Slot::Mapped, L, true}, {p + "swiglu", Slot::Saved, L},
                                                {p + "mlp_down_weight", Slot::Parameter}}, {{"d_" + p + "swiglu", Slot::Mapped, L, true}}));
        bwd.ops.push_back(op("MatmulSwiGLUBackward", {{"d_" + p + "swiglu", Slot::Mapped, L, true}, {p + "mlp_up", Slot::Saved, L},
                                                      {p + "ln2", Slot::Saved, L}}, {{"d_" + p + "ln2", Slot::Mapped, L, true}}));
        bwd.ops.push_back(op("FusedResidualRMSNormBackward", {{"d_" + p + "ln2", Slot::Mapped, L, true}, {p + "res_ffn", Slot::Saved, L},
                                                               {p + "ln2_rstd", Slot::Saved, L}}, {{"d_" + p + "res_att", Slot::Mapped, L, true}}));
    }
    auto for_each_tid = [&](const std::string& name, const auto& mark) {
        auto it = ids.find(name);
        if (it != ids.end() && it->second < fwd.num_tensors) mark(it->second);
    };
    auto is_block_slot = [](Slot s) { return s != Slot::Mapped && s != Slot::Saved && s != Slot::Parameter; };
    // The caller's whitelist (compiled_ops_execute.cpp): Matmul, MatmulBias and View.
    auto prunable = [&](std::size_t i) { return fwd.ops[i].type == "Matmul" || fwd.ops[i].type == "View"; };
    // The recorded index of op i, as the caller computes it from fp8_quantizer_index.
    auto recorded_by = [&](std::size_t i) { const auto& o = fwd.ops[i]; return o.kind < 0 ? -1 : o.layer * 4 + o.kind; };
    // "replay_only": the forward did not run the extra matmul (as with a required_mask that drops it).
    auto ran_in_forward = [&](std::size_t i) {
        if (variant != "replay_only") return true;
        return !(fwd.ops[i].type == "Matmul" && fwd.ops[i].outputs[0].name.find("extra_out") != std::string::npos);
    };

    for (int L = 0; L < 2; ++L) {
        const std::size_t lo = fwd.layer_start_indices[L], hi = fwd.layer_end_indices[L];
        // T31 alone under delayed scaling: the caller does not use the mask (active(true) is false), every op runs.
        std::printf("t31 %d", L);
        for (std::size_t i = lo; i < hi; ++i) std::printf(" %s:1", fwd.ops[i].type.c_str());
        std::printf("\n");
        // T131: a fresh cache, as the caller keeps one for the delayed variant.
        rlm::Cache cache;
        const auto& mask = cache.mask(fwd, &bwd, &save_list, static_cast<std::size_t>(L), for_each_tid, is_block_slot,
                                      rlm::delayed_prunable(lo, hi, prunable, recorded_by, ran_in_forward));
        std::printf("t131 %d", L);
        std::set<int> forward_recorded, skipped_recorded;
        for (std::size_t i = lo; i < hi; ++i) {
            std::printf(" %s:%d", fwd.ops[i].type.c_str(), mask[i - lo] ? 1 : 0);
            if (recorded_by(i) >= 0 && ran_in_forward(i)) forward_recorded.insert(recorded_by(i));
            if (!mask[i - lo] && recorded_by(i) >= 0) skipped_recorded.insert(recorded_by(i));
        }
        std::printf("\n");
        bool subset = true;
        for (int q : skipped_recorded) subset = subset && forward_recorded.count(q) > 0;
        std::printf("subset %d %d skipped_records %zu\n", L, subset ? 1 : 0, skipped_recorded.size());
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("no C++ compiler to build the T131 probe")
    work = tmp_path_factory.mktemp("replay_dce_fp8_delayed")
    (work / "probe.cpp").write_text(PROBE, encoding="utf-8")
    build = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{FORK_INCLUDE}", str(work / "probe.cpp"),
                            "-o", str(work / "probe")], capture_output=True, text=True, timeout=120)
    assert build.returncode == 0, build.stderr[-3000:]
    return work / "probe"


def run(probe, variant="base", env=None):
    environ = {k: v for k, v in os.environ.items() if not k.startswith("SUROGATE_FORK_REPLAY_DCE")}
    environ.update(env or {})
    r = subprocess.run([str(probe), variant], capture_output=True, text=True, timeout=10, check=True, env=environ)
    return r.stdout, r.stderr


def op_lists(out):
    lists = {}
    for line in out.splitlines():
        f = line.split()
        if f[0] in ("t31", "t131"):
            lists[(f[0], int(f[1]))] = [tuple(x.rsplit(":", 1)) for x in f[2:]]
    return lists


LAYER = ["FusedResidualRMSNorm", "Matmul", "QKVQKNormRoPE", "FlashAttention", "Matmul", "FusedResidualRMSNorm",
         "MatmulSwiGLU", "Matmul", "View"]


def test_the_plan_diff_of_one_fp8_hybrid_layer(probe):
    out, _ = run(probe)
    lists = op_lists(out)
    for L in (0, 1):
        assert lists[("t31", L)] == [(t, "1") for t in LAYER]
        # T131: down and its view are dead; qkv, o-proj and the fused gate/up + SwiGLU still run.
        assert lists[("t131", L)] == [(t, "0" if i >= 7 else "1") for i, t in enumerate(LAYER)]
        assert f"subset {L} 1 skipped_records 1" in out  # FWD_SWIGLU only, which the forward recorded


def test_an_index_only_the_replay_records_keeps_its_op_and_its_input(probe):
    out, _ = run(probe, "replay_only")
    lists = op_lists(out)
    for L in (0, 1):
        types = [t for t, _ in lists[("t131", L)]]
        assert types == LAYER[:7] + ["View", "Matmul"] + LAYER[7:]
        keep = [k for _, k in lists[("t131", L)]]
        # The extra matmul records FWD_SWIGLU too, but the down matmul (the forward's recorder of that index) ran in
        # the forward, so the index is covered and both may go; see the next case for an uncovered index.
        assert keep[7:] == ["0", "0", "0", "0"]
        assert f"subset {L} 1" in out


def test_an_uncovered_index_keeps_the_op(probe, tmp_path):
    # Same probe, but the down projection records a different kind than the extra matmul: patch the kind of the
    # extra matmul to ATT of the next layer's numbering so that no forward op covers it.
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    src = PROBE.replace('{{p + "extra_out"}}, SWIGLU, L));', '{{p + "extra_out"}}, SWIGLU, L + 10));')
    assert src != PROBE
    (tmp_path / "p.cpp").write_text(src, encoding="utf-8")
    subprocess.run([cxx, "-std=c++17", f"-I{FORK_INCLUDE}", str(tmp_path / "p.cpp"), "-o", str(tmp_path / "p")],
                   check=True, capture_output=True, timeout=120)
    out, _ = run(tmp_path / "p", "replay_only")
    lists = op_lists(out)
    for L in (0, 1):
        keep = [k for _, k in lists[("t131", L)]]
        # The extra matmul and the view feeding it run (the view because a kept op reads it); down and its view go.
        assert keep[7:] == ["1", "1", "0", "0"]
        assert f"subset {L} 1" in out


def test_switch_parsing_refuses_wrong_values(probe):
    out, _ = run(probe, "parse")
    got = {}
    for line in out.splitlines():
        f = line.split(" ", 3)
        got[(f[1], f[2])] = f[3]
    assert got[("<unset>", "1")] == "0"
    assert got[("<empty>", "1")] == "0"
    assert got[("0", "1")] == "0" and got[("0", "0")] == "0"
    assert got[("1", "1")] == "1"
    assert got[("1", "0")].startswith("throws SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED=1 needs SUROGATE_FORK_REPLAY_DCE=1")
    for bad in ("2", "yes", "on"):
        assert got[(bad, "1")].startswith("throws SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED must be 0 or 1"), bad


@pytest.mark.parametrize(
    "env, nondelayed, delayed, logs",
    [
        ({}, 0, 0, False),
        ({"SUROGATE_FORK_REPLAY_DCE": "1"}, 1, 0, False),
        ({"SUROGATE_FORK_REPLAY_DCE": "1", "SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED": "0"}, 1, 0, False),
        ({"SUROGATE_FORK_REPLAY_DCE": "1", "SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED": "1"}, 1, 1, True),
    ],
)
def test_active_follows_both_switches_and_logs_once(probe, env, nondelayed, delayed, logs):
    out, err = run(probe, "active", env)
    assert f"active_nondelayed {nondelayed}" in out
    assert out.count(f"active_delayed {delayed}") == 2
    assert err.count("[fork T131] replay DCE under FP8 delayed scaling: on") == (1 if logs else 0)


@pytest.mark.parametrize("env", [{"SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED": "1"},
                                 {"SUROGATE_FORK_REPLAY_DCE": "1", "SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED": "true"}])
def test_active_refuses_at_the_first_call(probe, env):
    out, _ = run(probe, "active", env)
    assert out.startswith("throws SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED"), out


@pytest.mark.parametrize(
    "env, refused",
    [
        ({}, None),
        ({"SUROGATE_FORK_REPLAY_DCE": "1"}, None),
        ({"SUROGATE_FORK_REPLAY_DCE": "1", "SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED": "1"}, None),
        ({"SUROGATE_FORK_REPLAY_DCE": "1", "SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED": ""}, None),
        ({"SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED": "0"}, None),
        ({"SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED": "1"}, "SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED=1 needs"),
        ({"SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED": "x"}, "SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED must be 0 or 1"),
        ({"SUROGATE_FORK_REPLAY_DCE": "1", "SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED": "true"},
         "SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED must be 0 or 1"),
    ],
)
def test_validation_refuses_without_any_replay(probe, env, refused):
    # A run without recompute never calls active(); the setup call alone must refuse, and keep refusing.
    out, err = run(probe, "validate", env)
    if refused is None:
        assert out == "validated\nvalidated again\n", out
    else:
        lines = out.splitlines()
        assert lines[0].startswith("throws " + refused), out
        assert lines[1].startswith("throws again " + refused), out
    assert "[fork T131]" not in err  # the log line belongs to the first delayed-scaling replay


def test_the_switches_are_validated_when_the_executor_is_built():
    text = flat(GRAPH_EXEC)
    assert '#include "surogate_fork/replay_live_mask.h" // fork ledger T131' in text
    body = text.split("void GraphExecutor::init_compiled_execution() {", 1)[1]
    call = "surogate_fork::replay_live_mask::validate_switches(); // fork ledger T131"
    # First statement, before the executor exists and long before set_recompute_fn hands out the only replay path.
    assert body.lstrip().startswith(call), body[:200]
    assert body.index(call) < body.index("mCompiledExecutor->set_recompute_fn(")
    ctor = text.split("void GraphExecutor::init_compiled_execution() {", 1)[0]
    assert "init_compiled_execution();" in ctor  # the constructor builds it, every run


# -- bit-exact emulation of the recorded amax in the real call order ------------------------------------------------


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def record(buf, q, values):
    """handle_absmax_reduction: per-thread fmaxf(|v|), then unsigned atomicMax on the float bits into buf[q]."""
    m = 0.0
    for v in values:
        m = max(m, abs(f32(v)))
    buf[q] = max(buf[q], bits(m))


def history_update(hist, scales, recorded, history_len, fp8_max=448.0):
    """delayed_scaling_update_kernel with amax_compute_algo MAX: roll, insert the recorded amax, scale from the max."""
    for q in range(len(recorded)):
        new = struct.unpack("<f", struct.pack("<I", recorded[q]))[0]
        hist[q] = [new] + hist[q][:-1] if history_len > 1 else [new]
        amax = max(hist[q])
        scales[q] = f32(fp8_max / amax) if amax > 0 else scales[q]


def train(steps, ga, layers, replay_records, replay_noise=0.0, seed=0):
    rng = random.Random(seed)
    nq = layers * 4
    hist = [[0.0] * 4 for _ in range(nq)]
    scales = [1.0] * nq
    for _ in range(steps):
        recorded = [0] * nq  # GraphExecutor::begin_step at micro step 0
        for _ in range(ga):
            acts = {}
            for L in range(layers):  # forward: every matmul records its input's amax
                for kind in range(4):
                    acts[(L, kind)] = [rng.uniform(-8, 8) for _ in range(16)]
                    record(recorded, L * 4 + kind, acts[(L, kind)])
            for L in reversed(range(layers)):  # backward: replay of layer L re-quantizes the same inputs
                for kind in range(4):
                    if kind == 3 and not replay_records:  # T131: the dead down GEMM is skipped
                        continue
                    vals = acts[(L, kind)]
                    if replay_noise:
                        vals = [v * (1 + replay_noise) for v in vals]
                    record(recorded, L * 4 + kind, vals)
        history_update(hist, scales, recorded, 4)  # the optimizer step
    return hist, [bits(s) for s in scales]


def test_skipping_the_replay_record_leaves_histories_and_scales_bit_identical():
    for seed in range(5):
        a = train(steps=6, ga=4, layers=3, replay_records=True, seed=seed)
        b = train(steps=6, ga=4, layers=3, replay_records=False, seed=seed)
        assert a == b


def test_the_claim_needs_the_replay_to_quantize_the_forwards_bits():
    # A replay whose inputs differ from the forward's (non-bit-identical recompute) would change the record: the
    # card check compares the runs bitwise for that reason.
    a = train(steps=3, ga=2, layers=2, replay_records=True, replay_noise=1e-3)
    b = train(steps=3, ga=2, layers=2, replay_records=False, replay_noise=1e-3)
    assert a != b


def test_max_of_equal_float_bits_is_idempotent_for_every_nonnegative_class():
    for v in (0.0, 1e-45, 1.0, 448.0, 3.4e38, float("inf")):
        buf = [0]
        record(buf, 0, [v])
        first = buf[0]
        record(buf, 0, [v])
        assert buf[0] == first


# -- pins on the code the argument rests on --------------------------------------------------------------------


def flat(path):
    return " ".join(path.read_text(encoding="utf-8").split())


def test_the_record_is_an_unsigned_atomic_max_into_the_recorded_buffer():
    kutil = flat(KUTIL)
    assert "atomicMax(reinterpret_cast<unsigned int*>(abs_max_ptr), __float_as_uint(*block_max));" in kutil
    quant = flat(QUANT)
    assert "handle_absmax_reduction(recorded_amax, &block_abs_max, thread_abs_max);" in quant
    recipe = flat(RECIPE)
    assert "scaling_state->get_recorded_amax_ptr(qidx), // Record amax for next iteration" in recipe
    assert "scaling_state->get_scale(qidx)," in recipe


def test_records_are_zeroed_once_per_step_and_read_only_by_the_history_update():
    ge = flat(GRAPH_EXEC)
    assert "if (request.micro_step == 0) { begin_step(); }" in ge
    assert "fp8_state->zero_recorded_amaxes(rs.MainStream);" in ge
    readers = []
    for p in (REPO / "csrc/src").rglob("*"):
        if p.suffix in (".cpp", ".cu", ".h", ".cuh") and "recorded_amaxes()" in p.read_text(encoding="utf-8", errors="ignore"):
            readers.append(p.relative_to(REPO).as_posix())
    assert sorted(readers) == ["csrc/src/recipes/fp8_hybrid/kernels/delayed_scaling.cu",
                               "csrc/src/runtime/core/fp8_scaling_state.h"], readers
    callers = set()
    for p in (REPO / "csrc/src").rglob("*.cpp"):
        if re.search(r"\bdelayed_scaling_update\(", p.read_text(encoding="utf-8", errors="ignore")):
            callers.add(p.relative_to(REPO).as_posix())
    # Only optimizer steps update the history (never between a forward and its replay).
    assert callers == {"csrc/src/runtime/dsl/dsl_model_lora.cpp", "csrc/src/runtime/optimizers/adamw_8bit_optimizer.cpp",
                       "csrc/src/runtime/optimizers/adamw_optimizer.cpp", "csrc/src/runtime/optimizers/normuon_optimizer.cpp"}, callers


def test_under_delayed_scaling_no_producer_prequantizes_and_down_records_swiglu():
    assert "!mRunState.has_fp8_delayed_scaling()) {" in flat(SWIGLU)
    assert "mRunState.has_fp8_forward() && !mRunState.has_fp8_delayed_scaling()) {" in flat(MATMUL_SWIGLU)
    assert "mRunState.has_fp8_forward() && !mRunState.has_fp8_delayed_scaling() &&" in flat(FUSED_NORM)
    helpers = flat(HELPERS)
    assert ("case ::modules::MatmulOp::MLPDown: return modules::get_quantizer_index(layer_idx, "
            "modules::QuantizerIndex::FWD_SWIGLU);") in helpers
    matmul = flat(MATMUL)
    assert "ctx.delayed_quantizer_idx = fp8_quantizer_index(mRunState, *op.attrs.matmul_op, op.attrs.layer_idx);" in matmul


def test_the_replay_hook():
    text = flat(REPLAY)
    for line in (
        "if (surogate_fork::replay_live_mask::active(mRunState.has_fp8_delayed_scaling())) {",
        "if (!mRunState.has_fp8_delayed_scaling()) { fork_live = &fork_replay_live_mask(fwd_graph, saved_graph, mSaveList, layer_idx); }",
        "} else if (mFwdOpLo == 0 && mFwdOpHi >= fwd_graph.ops.size()) {",
        "if (!o.attrs.allow_quant || !o.attrs.matmul_op.has_value() || !mRecipe || !mRecipe->uses_fp8_forward()) return -1;",
        "return fp8_quantizer_index(mRunState, *o.attrs.matmul_op, o.attrs.layer_idx);",
        "fork_live = &fork_replay_live_mask(fwd_graph, saved_graph, mSaveList, layer_idx, recorded_by);",
        "thread_local surogate_fork::replay_live_mask::Cache delayed_cache;",
        "return fwd.required_mask.empty() || (i < fwd.required_mask.size() && fwd.required_mask[i]);",
        "surogate_fork::replay_live_mask::delayed_prunable(lo, hi, prunable, recorded_by, ran_in_forward));",
    ):
        assert line in text, line
    assert text.count("fork ledger T131") >= 2
