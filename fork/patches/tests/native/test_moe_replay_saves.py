"""Ledger topic T30 (MoE intermediates that the recompute replay regenerates are not copied into persistent buffers).

With SUROGATE_FORK_MOE_SKIP_REPLAYED_SAVES=1 and forward replay active, save_moe_layer_tensors,
prepare_saved_buffers_for_capture and save_tensors skip the persistent copy of a MoE tensor that replay regenerates
and that no op outside its own layer reads (directly or through a view). The predicate is
surogate_fork::moe_replay_saves (fork/native/include/surogate_fork/moe_replay_saves.h); the probe compiles it as host
C++ against a model of a Qwen3-MoE block pair, checks which tensors keep their copy, and counts the bytes the skip
removes for the roadmap's M10 shape from the probe's answer (a recalculation of the roadmap estimate over the
modelled tensor set, not a measurement), and that Cache::get recomputes after the graph changes in place (op count,
tensor count, layer ranges). The pins check the three call sites in compiled_ops_save.cpp. Peak memory, step time and bit-identical gradients are GPU-unverified; fork/docs/performance.md
gives the 5090 check.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
SAVE = REPO / "csrc/src/runtime/executor/compiled_ops_save.cpp"
FORWARD = REPO / "csrc/src/runtime/executor/compiled_ops_execute_forward.cpp"
REPLAY = REPO / "csrc/src/runtime/executor/compiled_ops_execute.cpp"
FORK_INCLUDE = REPO / "fork/native/include"

# Two MoE blocks as the forward graph lays them out (qwen3_moe.py: norm, attention, norm, router, softmax -> router_probs,
# top-k, permute, grouped gate_up, activation, grouped down, unpermute -> moe_out, view -> mlp_down, which the next
# block reads). The MoE outputs are those of the Qwen3-MoE and LFM2-MoE forward IR.
# Every op: (name, alias, inputs, outputs). Tensor names become ids in order of first appearance.
PROBE = r"""
#include <cstdio>
#include <map>
#include <string>
#include <vector>
#include "surogate_fork/moe_replay_saves.h"

struct Ref { int tensor_id = -1; };
struct Op { std::string name; bool alias = false; std::vector<Ref> inputs, outputs; };
struct Graph {
    std::vector<Op> ops;
    int num_tensors = 0;
    std::vector<std::size_t> layer_start_indices, layer_end_indices;
};

static std::map<std::string, int> ids;
static std::vector<std::string> names;
static int tid(const std::string& n) {
    auto it = ids.find(n);
    if (it != ids.end()) return it->second;
    ids[n] = static_cast<int>(names.size());
    names.push_back(n);
    return ids[n];
}
static Op op(const std::string& name, bool alias, std::vector<std::string> in, std::vector<std::string> out) {
    Op o; o.name = name; o.alias = alias;
    for (auto& n : in) o.inputs.push_back({tid(n)});
    for (auto& n : out) o.outputs.push_back({tid(n)});
    return o;
}

static void block(Graph& g, int L, const std::string& x_in) {
    const std::string p = "blocks[" + std::to_string(L) + "].";
    g.layer_start_indices.push_back(g.ops.size());
    g.ops.push_back(op("ln1", false, {x_in, "residual"}, {p + "res_att_in", p + "ln1", p + "ln1_rstd"}));
    g.ops.push_back(op("attn", false, {p + "ln1"}, {p + "att_out"}));
    g.ops.push_back(op("ln2", false, {p + "att_out", p + "res_att_in"}, {p + "res_ffn", p + "ln2", p + "ln2_rstd"}));
    g.ops.push_back(op("view_ln2", true, {p + "ln2"}, {p + "ln2_flat"}));
    g.ops.push_back(op("router", false, {p + "ln2_flat"}, {p + "router_logits"}));
    g.ops.push_back(op("softmax", false, {p + "router_logits"}, {p + "router_probs"}));
    g.ops.push_back(op("topk", false, {p + "router_probs"}, {p + "routing_weights", p + "routing_indices"}));
    g.ops.push_back(op("permute", false, {p + "ln2_flat", p + "routing_indices"}, {p + "permuted_input", p + "scatter_indices"}));
    g.ops.push_back(op("gate_up", false, {p + "permuted_input"}, {p + "expert_gate_up"}));
    g.ops.push_back(op("act", false, {p + "expert_gate_up"}, {p + "expert_act"}));
    g.ops.push_back(op("down", false, {p + "expert_act"}, {p + "expert_down"}));
    g.ops.push_back(op("unpermute", false, {p + "expert_down", p + "routing_weights", p + "scatter_indices"}, {p + "moe_out"}));
    g.ops.push_back(op("view_out", true, {p + "moe_out"}, {p + "mlp_down"}));
    g.layer_end_indices.push_back(g.ops.size());
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "base";
    Graph g;
    g.ops.push_back(op("embed", false, {"token_ids"}, {"x0"}));
    block(g, 0, "x0");
    block(g, 1, "blocks[0].mlp_down");
    if (mode == "foreign_reader") {
        // An op after the blocks (outside every range) reads layer 1's expert_act.
        g.ops.push_back(op("probe", false, {"blocks[1].expert_act"}, {"probe_out"}));
    }
    if (mode == "view_escape") {
        // A view of layer 0's expert_down inside layer 0 is read by layer 1: the source escapes too.
        g.ops.insert(g.ops.begin() + static_cast<long>(g.layer_end_indices[0]) - 1,
                     op("view_down", true, {"blocks[0].expert_down"}, {"blocks[0].expert_down_flat"}));
        for (std::size_t L = 0; L < g.layer_end_indices.size(); ++L) {
            if (L > 0) ++g.layer_start_indices[L];
            ++g.layer_end_indices[L];
        }
        g.ops[g.layer_start_indices[1] + 1].inputs.push_back({tid("blocks[0].expert_down_flat")});
    }
    if (mode == "cache") {
        // Cache::get on one graph object changed in place: each step must give layer_local_owners' answer for
        // the graph as it is now, and each changes that answer, so a stale cache shows.
        g.ops.push_back(op("final_norm", false, {"blocks[1].mlp_down", "residual"}, {"xF"}));
        g.num_tensors = static_cast<int>(names.size());
        auto alias = [](const Op& o) { return o.alias; };
        surogate_fork::moe_replay_saves::Cache cache;
        auto step = [&](const char* name) {
            const std::vector<int> fresh = surogate_fork::moe_replay_saves::layer_local_owners(g, alias);
            const std::vector<int>& got = cache.get(g, alias);
            std::printf("%s_same %d\n", name, got == fresh ? 1 : 0);
            return fresh;
        };
        const auto first = step("first");
        const auto again = step("again");
        std::printf("again_equal %d\n", again == first ? 1 : 0);
        // more ops, same tensors and ranges: a reader of layer 1's expert_act after the blocks (writes x0 again)
        g.ops.push_back(op("probe", false, {"blocks[1].expert_act"}, {"x0"}));
        const auto more_ops = step("ops");
        std::printf("ops_changed %d\n", more_ops != again ? 1 : 0);
        // more tensors, same ops and ranges
        tid("unused");
        g.num_tensors = static_cast<int>(names.size());
        const auto more_tensors = step("tensors");
        std::printf("tensors_changed %d\n", more_tensors.size() != more_ops.size() ? 1 : 0);
        // other ranges, same counts: layer 1 absent (start unset), then layer 0 absent (end unset)
        const std::size_t start1 = g.layer_start_indices[1];
        g.layer_start_indices[1] = static_cast<std::size_t>(-1);
        const auto no_start = step("start");
        std::printf("start_changed %d\n", no_start != more_tensors ? 1 : 0);
        g.layer_start_indices[1] = start1;
        const auto restored = step("restored");
        std::printf("restored_equal %d\n", restored == more_tensors ? 1 : 0);
        g.layer_end_indices[0] = static_cast<std::size_t>(-1);
        const auto no_end = step("end");
        std::printf("end_changed %d\n", no_end != more_tensors ? 1 : 0);
        std::printf("end_layer0_moe %d\n", no_end[static_cast<std::size_t>(tid("blocks[0].expert_act"))]);
        return 0;
    }
    if (mode == "overlap") {
        g.layer_start_indices[1] = g.layer_end_indices[0] - 2;  // ranges overlap on two ops
    }
    if (mode == "absent") {
        g.layer_start_indices[1] = static_cast<std::size_t>(-1);
    }
    g.ops.push_back(op("final_norm", false, {"blocks[1].mlp_down", "residual"}, {"xF"}));
    g.num_tensors = static_cast<int>(names.size());
    auto owners = surogate_fork::moe_replay_saves::layer_local_owners(g, [](const Op& o) { return o.alias; });
    for (int t = 0; t < g.num_tensors; ++t) std::printf("%s %d\n", names[t].c_str(), owners[t]);
    return 0;
}
"""

SWITCH_PROBE = r"""
#include <cstdio>
#include "surogate_fork/moe_replay_saves.h"
int main() {
    using namespace surogate_fork::moe_replay_saves;
    const char* values[] = {"1", "0", "", "true", "yes", "2", " 1"};
    for (const char* v : values) std::printf("parse [%s] %d\n", v, parse_switch(v) ? 1 : 0);
    std::printf("parse [null] %d\n", parse_switch(nullptr) ? 1 : 0);
    for (int bits = 0; bits < 32; ++bits) {
        RunState s{bool(bits & 1), bool(bits & 2), bool(bits & 4), bool(bits & 8), bool(bits & 16)};
        std::printf("run %d %d\n", bits, skip_allowed(s) ? 1 : 0);
    }
    std::printf("enabled %d\n", enabled() ? 1 : 0);
}
"""

MOE_NAMES = ("router_logits", "router_probs", "routing_weights", "routing_indices", "permuted_input", "scatter_indices",
             "expert_gate_up", "expert_act", "expert_down", "moe_out")


def compiler():
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("no C++ compiler to build the T30 probe")
    return cxx


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    work = tmp_path_factory.mktemp("moe_replay_saves")
    binaries = {}
    for name, text in (("owners", PROBE), ("switch", SWITCH_PROBE)):
        (work / f"{name}.cpp").write_text(text, encoding="utf-8")
        build = subprocess.run([compiler(), "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{FORK_INCLUDE}",
                                str(work / f"{name}.cpp"), "-o", str(work / name)],
                               capture_output=True, text=True, timeout=120)
        assert build.returncode == 0, build.stderr[-3000:]
        binaries[name] = work / name
    return binaries


def owners(probe, mode="base"):
    out = subprocess.run([str(probe["owners"]), mode], capture_output=True, text=True, timeout=10, check=True).stdout
    return {name: int(owner) for name, owner in (line.rsplit(" ", 1) for line in out.splitlines())}


def test_layer_local_moe_tensors_skip_and_the_block_output_keeps_its_copy(probe):
    got = owners(probe)
    for L in (0, 1):
        p = f"blocks[{L}]."
        for name in MOE_NAMES[:-1]:
            assert got[p + name] == L, (p + name, got[p + name])
        # moe_out is read by the next block (and the final norm) through its view mlp_down.
        assert got[p + "moe_out"] == -1
        assert got[p + "mlp_down"] == -1
        # ln2_flat feeds only layer-local ops, but its view source ln2 is read by nothing outside either.
        assert got[p + "ln2"] == L and got[p + "ln2_flat"] == L
    # Inputs produced outside every layer range and the model-scope tensors never qualify.
    for name in ("token_ids", "x0", "residual", "xF"):
        assert got[name] == -1, name


def test_a_reader_outside_the_layer_keeps_the_copy(probe):
    got = owners(probe, "foreign_reader")
    assert got["blocks[1].expert_act"] == -1
    assert got["blocks[1].expert_gate_up"] == 1 and got["blocks[0].expert_act"] == 0


def test_an_escaping_view_keeps_its_source(probe):
    got = owners(probe, "view_escape")
    assert got["blocks[0].expert_down_flat"] == -1
    assert got["blocks[0].expert_down"] == -1
    assert got["blocks[1].expert_down"] == 1


def test_overlapping_or_absent_ranges_keep_the_copies(probe):
    got = owners(probe, "overlap")
    # The overlapped ops (unpermute and view_out of layer 0) count as foreign: what they produce and what they
    # read keeps its copy, the rest of layer 0 does not.
    assert got["blocks[0].moe_out"] == -1 and got["blocks[0].expert_down"] == -1
    assert got["blocks[0].expert_act"] == 0
    got = owners(probe, "absent")
    for name in MOE_NAMES:
        assert got["blocks[1]." + name] == -1, name


def test_the_cache_follows_a_graph_changed_in_place(probe):
    # Same object, other op count, tensor count or layer ranges (start or end unset): the cached owners are
    # recomputed, and each change alters the answer.
    got = owners(probe, "cache")
    for step in ("first", "again", "ops", "tensors", "start", "restored", "end"):
        assert got[f"{step}_same"] == 1, step
    assert got["again_equal"] == 1 and got["restored_equal"] == 1
    for step in ("ops", "tensors", "start", "end"):
        assert got[f"{step}_changed"] == 1, step
    assert got["end_layer0_moe"] == -1  # a layer whose end is unset owns nothing


def test_switch_and_run_conditions(probe):
    out = subprocess.run([str(probe["switch"])], capture_output=True, text=True, timeout=10, check=True,
                         env={k: v for k, v in os.environ.items() if k != "SUROGATE_FORK_MOE_SKIP_REPLAYED_SAVES"}).stdout
    lines = out.splitlines()
    parsed = {line.split("[")[1].split("]")[0]: line.endswith(" 1") for line in lines if line.startswith("parse")}
    assert parsed == {"1": True, "0": False, "": False, "true": False, "yes": False, "2": False, " 1": False,
                      "null": False}
    for line in lines:
        if line.startswith("run "):
            _, bits, allowed = line.split()
            b = int(bits)
            expected = bool(b & 1) and bool(b & 2) and bool(b & 4) and not (b & 8) and not (b & 16)
            assert bool(int(allowed)) == expected, bits
    assert "enabled 0" in lines  # default off
    on = subprocess.run([str(probe["switch"])], capture_output=True, text=True, timeout=10, check=True,
                        env={**os.environ, "SUROGATE_FORK_MOE_SKIP_REPLAYED_SAVES": "1"}).stdout
    assert "enabled 1" in on.splitlines()


def test_bytes_the_predicate_removes_at_the_roadmap_m10_shape(probe):
    """Bytes per layer that the predicate takes out of the persistent buffers, summed over the probe's answer.

    A recalculation of the roadmap estimate (train-native item 4), not a measurement and not an independent oracle:
    the byte sizes are typed in here, the probe decides which tensors count. Shape: C=2048, E=64, k=8, M_e=1024
    (expert intermediate), 4096 tokens, 32 layers, BF16 activations, FP32 router logits, probabilities and routing
    weights, int32 indices. The real graph's MoE tensor set and dtypes are checked on the card
    (`saved_buffers_total_bytes()`).
    """
    C, E, k, M, BT, layers = 2048, 64, 8, 1024, 4096, 32
    bf16, f32, i32 = 2, 4, 4
    sizes = {
        "router_logits": BT * E * f32,
        "router_probs": BT * E * f32,
        "routing_weights": BT * k * f32,
        "routing_indices": BT * k * i32,
        "permuted_input": BT * k * C * bf16,
        "scatter_indices": BT * k * i32,
        "expert_gate_up": BT * k * 2 * M * bf16,
        "expert_act": BT * k * M * bf16,
        "expert_down": BT * k * C * bf16,
        "moe_out": BT * C * bf16,
    }
    assert set(sizes) == set(MOE_NAMES)
    got = owners(probe)
    for L in (0, 1):
        p = f"blocks[{L}]."
        skipped = sum(v for n, v in sizes.items() if got[p + n] == L)
        kept = sum(v for n, v in sizes.items() if got[p + n] == -1)
        assert kept == 16_777_216  # only moe_out stays: 16.8 MB per layer (the roadmap's figure)
        assert skipped + kept == sum(sizes.values())
        # The roadmap's 0.49 GB/layer and 15.6 GB over 32 layers count moe_out and not router_probs.
        assert round((skipped + kept - sizes["router_probs"]) / 1e9, 2) == 0.49
        assert round((skipped + kept - sizes["router_probs"]) * layers / 1e9, 1) == 15.6
        assert round(skipped / 1e9, 3) == 0.472  # estimate per layer, router_probs included
        assert round(skipped * layers / 1e9, 1) == 15.1  # estimate of the persistent bytes removed
        # The forward copies those bytes once per micro-step: as much read as written.
        assert round(2 * skipped * layers / 1e9, 1) == 30.2


def body(path: Path, signature: str) -> str:
    text = path.read_text(encoding="utf-8")
    match = re.search(signature + r"[^;{]*\{", text)
    assert match, f"{path.relative_to(REPO)}: no definition matching {signature!r}"
    depth = 1
    for end in range(match.end(), len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            return " ".join(text[match.start(): end + 1].split())
    raise AssertionError(f"{path.relative_to(REPO)}: unbalanced braces after {signature!r}")


def test_the_three_call_sites_use_the_predicate():
    text = SAVE.read_text(encoding="utf-8")
    assert '#include "surogate_fork/moe_replay_saves.h"' in text
    save_moe = body(SAVE, r"void CompiledExecutor::save_moe_layer_tensors\(")
    assert ("const surogate_fork::moe_replay_saves::RunState fork_t30{ surogate_fork::moe_replay_saves::enabled(), "
            "mRecomputeEnabled && static_cast<bool>(mRecomputeFn), mFwdOpLo == 0 && mFwdOpHi >= "
            "mCurrentGraph->ops.size(), mConfig.EPSize > 1, mOptions.OffloadSavedTensors};") in save_moe
    # The skip sits after the MoE classification and before any copy.
    assert save_moe.index("if (!is_moe_tensor) continue;") < save_moe.index(
        "if (fork_moe_replay_regenerates(mCurrentGraph, tid, fork_t30)) continue;") < save_moe.index("cudaMemcpyAsync")
    prepare = body(SAVE, r"void CompiledExecutor::prepare_saved_buffers_for_capture\(")
    # The full run state, field by field: the forward replay condition is what makes the skip safe (without replay
    # nothing rebinds the save-list entry before the backward reads it).
    assert ("const surogate_fork::moe_replay_saves::RunState fork_t30{ surogate_fork::moe_replay_saves::enabled(), "
            "forward_replay_active, fork_t30_graph && mFwdOpLo == 0 && mFwdOpHi >= fork_t30_graph->ops.size(), "
            "mConfig.EPSize > 1, mOptions.OffloadSavedTensors};") in prepare
    assert ("const bool recompute_enabled = mRecomputeEnabled; " in prepare and
            "const bool forward_replay_active = recompute_enabled && static_cast<bool>(mRecomputeFn);" in prepare)
    assert prepare.index("const bool forward_replay_active =") < prepare.index("RunState fork_t30{")
    assert "fork_moe_replay_regenerates(fork_t30_graph, fork_t30_graph->find_tensor_id(name), fork_t30)" in prepare
    assert prepare.index("const bool force_persist =") < prepare.index("const bool need_persist =")
    save = body(SAVE, r"void CompiledExecutor::save_tensors\(")
    # An explicit force_persist caller (moe_topk's forced save of its input) keeps upstream's copy in eager runs.
    assert ("const surogate_fork::moe_replay_saves::RunState fork_t30{ surogate_fork::moe_replay_saves::enabled() && "
            "!force_persist, forward_replay_active, !sub_range_forward, mConfig.EPSize > 1, "
            "mOptions.OffloadSavedTensors};") in save
    assert ("const bool recompute_enabled = mRecomputeEnabled; " in save and
            "const bool forward_replay_active = recompute_enabled && static_cast<bool>(mRecomputeFn);" in save)
    assert "const bool sub_range_forward = mCurrentGraph && (mFwdOpLo > 0 || mFwdOpHi < mCurrentGraph->ops.size());" in save
    assert save.index("const bool forward_replay_active =") < save.index("RunState fork_t30{")
    assert "!fork_moe_replay_regenerates(mCurrentGraph, mCurrentGraph->find_tensor_id(name), fork_t30);" in save


def test_premises():
    # Replay is a separate loop: it does not call on_fwd_layer_end, so save_moe_layer_tensors runs only in the forward.
    replay = body(REPLAY, r"void CompiledExecutor::replay_layer_forward\(")
    assert "save_moe_layer_tensors" not in replay and "on_fwd_layer_end" not in replay
    # Replay rebinds every save-list entry of its layer to the replayed tensor.
    assert "(*mSaved)[name] = mTensors[tid];" in replay
    # Forward replay saves metadata only for block tensors that are not in mSaved yet.
    forward = FORWARD.read_text(encoding="utf-8")
    assert "if (mConfig.NumExperts > 0) save_moe_layer_tensors(L);" in forward
    assert "const bool forward_replay_active = mRecomputeEnabled && static_cast<bool>(mRecomputeFn);" in forward
