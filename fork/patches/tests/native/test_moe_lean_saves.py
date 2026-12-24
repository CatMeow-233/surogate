"""Ledger topic T132 (without recompute, the MoE backward rematerializes X and A instead of saving them).

With SUROGATE_FORK_MOE_LEAN_SAVES=1 and recompute off, GraphExecutor::init rewrites the derived backward: per
routed-expert layer one fork_moe_remat op before the down GEMM's backward rebuilds X (the permuted expert input) from
the saved router input and the forward's gather indices, and A (the expert activation) from the saved H; the save list
is recomputed and save_moe_layer_tensors skips the copies of X and A (surogate_fork/moe_lean_saves.h,
fork/native/src/moe_lean_saves_dispatch.cpp).

The probe compiles the fork header as host C++ and runs it on the real LFM2-MoE forward IR (built by the DSL here) and on
a backward built the way the upstream autodiff rules build it (their input order is pinned below). A torch oracle checks
bit for bit that the rebuild with the forward's gather indices and the kernel's SwiGLU formula gives the forward's
tensors, and that re-running the permutation instead would not. The pins check the upstream calls the dispatch copies
and the hunks. Step time, peak memory and bit-identical gradients on a GPU are unverified (fork/docs/performance.md
gives the 5090 check).
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
FORK_INCLUDE = REPO / "fork/native/include"
HEADER = FORK_INCLUDE / "surogate_fork/moe_lean_saves.h"
DISPATCH = REPO / "fork/native/src/moe_lean_saves_dispatch.cpp"
GATE_UP = REPO / "csrc/src/runtime/ops/moe_grouped_gemm_gate_up.cpp"
DOWN = REPO / "csrc/src/runtime/ops/moe_grouped_gemm_down.cpp"
MATMUL = REPO / "csrc/src/runtime/ops/matmul.cpp"
SWIGLU = REPO / "csrc/src/runtime/ops/swiglu.cpp"
PERMUTE = REPO / "csrc/src/runtime/ops/moe_permute.cpp"
PERMUTE_CU = REPO / "csrc/src/kernels/moe/moe_dispatch_permute.cu"
SWIGLU_CU = REPO / "csrc/src/kernels/swiglu.cu"
REGISTRATIONS = REPO / "csrc/src/runtime/executor/op_registrations.cpp"
SAVE = REPO / "csrc/src/runtime/executor/compiled_ops_save.cpp"
EXECUTOR = REPO / "csrc/src/runtime/executor/graph_executor.cpp"
COMPILER_H = REPO / "csrc/src/runtime/dsl/graph_compiler.h"
COMPILER = REPO / "csrc/src/runtime/dsl/graph_compiler.cpp"
COMPILED_OPS_H = REPO / "csrc/src/runtime/executor/compiled_ops.h"
FORK_CMAKE = REPO / "fork/native/cmake/fork_native.cmake"

sys.path.insert(0, str(REPO))

# LFM2-8B-A1B's shape (hidden 2048, expert intermediate 1792, 32 experts, top-4), narrowed to 6 layers so the IR builds
# fast: two dense layers, then MoE conv / attention layers.
LFM2_MOE = {
    "architectures": ["Lfm2MoeForCausalLM"], "model_type": "lfm2_moe", "hidden_size": 2048, "intermediate_size": 7168,
    "moe_intermediate_size": 1792, "num_hidden_layers": 6, "num_attention_heads": 32, "num_key_value_heads": 8,
    "vocab_size": 65536, "num_experts": 32, "num_experts_per_tok": 4, "num_dense_layers": 2, "norm_eps": 1e-5,
    "max_position_embeddings": 128000, "layer_types": ["conv", "conv", "full_attention", "conv", "conv", "full_attention"],
    "conv_L_cache": 3, "rope_theta": 1e6, "tie_word_embeddings": True, "routed_scaling_factor": 1.0,
    "norm_topk_prob": True, "use_expert_bias": True,
}

PROBE = r"""
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include "surogate_fork/moe_lean_saves.h"

namespace mls = surogate_fork::moe_lean_saves;

struct Op {
    std::string name, kernel_type;
    std::vector<std::string> inputs, outputs;
    std::set<std::string> attrs;
};
struct Graph {
    std::vector<Op> operations;
    std::set<std::string> outputs;
};

static std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    if (s.empty()) return out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep)) out.push_back(item);
    return out;
}

// Lines: "F|type|in,in|out,out|attr,attr", "B|...", "O|graph output".
static void load(const char* path, Graph& fwd, Graph& bwd) {
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        auto f = split(line, '|');
        while (f.size() < 5) f.push_back("");
        if (f[0] == "O") { fwd.outputs.insert(f[1]); continue; }
        Op op;
        op.name = f[1];
        op.kernel_type = f[1];
        op.inputs = split(f[2], ',');
        op.outputs = split(f[3], ',');
        for (auto& a : split(f[4], ',')) op.attrs.insert(a);
        (f[0] == "F" ? fwd : bwd).operations.push_back(op);
    }
}

static std::string join(const std::vector<std::string>& v) {
    std::string s;
    for (std::size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + v[i];
    return s;
}

// A compiled-graph model for remat_candidates: tensor ids in order of first appearance, an op's layer is the highest
// block index among its non-gradient names (as annotate_layer_boundaries detects it).
struct Ref { int tensor_id = -1; };
struct COp { std::string type; std::vector<Ref> inputs, outputs; };
struct CGraph {
    std::vector<COp> ops;
    int num_tensors = 0;
    std::vector<std::size_t> layer_start_indices, layer_end_indices;
};

static int layer_of(const std::string& name) {
    if (name.rfind("blocks[", 0) != 0) return -1;
    return std::stoi(name.substr(7, name.find(']') - 7));
}

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const std::string mode = argv[1];
    Graph fwd, bwd;
    load(argv[2], fwd, bwd);
    if (mode == "chains") {
        for (const auto& c : mls::find_chains(fwd))
            std::printf("chain %s %s %s %s %s\n", c.x_src.c_str(), c.x.c_str(), c.scatter.c_str(), c.h.c_str(), c.a.c_str());
        return 0;
    }
    if (mode == "rewrite") {
        const int n = mls::rewrite_backward(fwd, bwd, [](const std::string& id, const std::vector<std::string>& in,
                                                         const std::vector<std::string>& out) {
            Op op;
            op.name = mls::kRematOp;
            op.kernel_type = mls::kRematOp;
            op.inputs = in;
            op.outputs = out;
            op.attrs.insert("id=" + id);
            return op;
        });
        std::printf("rewritten %d\n", n);
        for (const auto& op : bwd.operations)
            std::printf("B|%s|%s|%s\n", op.kernel_type.c_str(), join(op.inputs).c_str(), join(op.outputs).c_str());
        return 0;
    }
    if (mode == "candidates") {
        CGraph g;
        std::map<std::string, int> ids;
        std::vector<std::string> names;
        auto tid = [&](const std::string& n) {
            auto it = ids.find(n);
            if (it != ids.end()) return it->second;
            ids[n] = static_cast<int>(names.size());
            names.push_back(n);
            return ids[n];
        };
        int current = -1;
        for (const auto& op : fwd.operations) {
            COp c;
            c.type = op.kernel_type;
            int layer = -1;
            for (auto& n : op.inputs) { c.inputs.push_back({tid(n)}); layer = std::max(layer, layer_of(n)); }
            for (auto& n : op.outputs) { c.outputs.push_back({tid(n)}); layer = std::max(layer, layer_of(n)); }
            if (layer >= 0 && layer != current) {
                if (current >= 0) g.layer_end_indices.push_back(g.ops.size());
                g.layer_start_indices.push_back(g.ops.size());
                current = layer;
            }
            g.ops.push_back(c);
        }
        if (current >= 0) g.layer_end_indices.push_back(g.ops.size());
        g.num_tensors = static_cast<int>(names.size());
        auto role = [](const COp& o) {
            if (o.type == "moe_permute") return mls::Role::Permute;
            if (o.type == "moe_grouped_gemm_gate_up") return mls::Role::GateUp;
            if (o.type == "swiglu") return mls::Role::SwiGLU;
            if (o.type == "moe_grouped_gemm_down") return mls::Role::Down;
            return mls::Role::Other;
        };
        auto alias = [](const COp& o) { return o.type == "view"; };
        mls::Cache cache;
        const auto& cand = cache.get(g, role, alias);
        const auto& again = cache.get(g, role, alias);
        if (&cand != &again) return 3;
        for (int t = 0; t < g.num_tensors; ++t)
            if (cand[t]) std::printf("candidate %s\n", names[t].c_str());
        return 0;
    }
    return 2;
}
"""

SWITCH_PROBE = r"""
#include <cstdio>
#include <stdexcept>
#include "surogate_fork/moe_lean_saves.h"
int main() {
    using namespace surogate_fork::moe_lean_saves;
    const char* values[] = {"1", "0", "", "true", "on", "2", " 1", "1 "};
    for (const char* v : values) {
        try {
            std::printf("parse [%s] %d\n", v, parse_switch(v) ? 1 : 0);
        } catch (const std::invalid_argument& e) {
            std::printf("parse [%s] throws %s\n", v, e.what());
        }
    }
    std::printf("parse [null] %d\n", parse_switch(nullptr) ? 1 : 0);
    for (int bits = 0; bits < 32; ++bits) {
        RunState s{bool(bits & 1), bool(bits & 2), bool(bits & 4), bool(bits & 8), bool(bits & 16)};
        const char* why = declined_because(s);
        std::printf("run %d %d %s\n", bits, rewrite_allowed(s) ? 1 : 0, why ? why : "-");
    }
    for (int i = 0; i < 2; ++i) {
        try {
            std::printf("enabled %d\n", enabled() ? 1 : 0);
        } catch (const std::invalid_argument& e) {
            std::printf("enabled throws %s\n", e.what());
        }
    }
    std::vector<char> cand = {0, 1, 0};
    const std::string x = "blocks[2].permuted_input";
    std::printf("skip-before %d\n", skip_copy(true, false, cand, 1, x));  // no rewrite replaced its reads yet
    Rewritten::instance().add(x);
    std::printf("skip %d %d %d %d %d %d\n", skip_copy(true, false, cand, 1, x), skip_copy(false, false, cand, 1, x),
                skip_copy(true, true, cand, 1, x), skip_copy(true, false, cand, 0, x), skip_copy(true, false, cand, 7, x),
                skip_copy(true, false, cand, 1, "blocks[3].permuted_input"));
    std::printf("bytes %ld\n", remat_bytes(4096L * 4, 2048, 1792, 2));
    std::printf("name %s %s\n", remat_name("blocks[3].permuted_input").c_str(), remat_name("x").c_str());
    // Output shapes from the saved inputs: x [N, C], scatter [N*K], H [N*K, 2M] (LFM2-8B-A1B at B*T = 4096, top-4).
    auto shape = [](std::size_t i, std::vector<long> x, std::vector<long> s, std::vector<long> h) {
        std::string r = "[";
        for (long d : remat_output_shape(i, x, s, h)) r += (r.size() > 1 ? "," : "") + std::to_string(d);
        return r + "]";
    };
    std::printf("shape %s %s\n", shape(0, {4096, 2048}, {16384}, {16384, 3584}).c_str(),
                shape(1, {4096, 2048}, {16384}, {16384, 3584}).c_str());
    std::printf("shape-scatter %s %s\n", shape(0, {4096, 2048}, {16384}, {}).c_str(),
                shape(1, {4096, 2048}, {16384}, {}).c_str());
    std::printf("shape-unknown %s %s %s %s\n", shape(0, {}, {16384}, {16384, 3584}).c_str(),
                shape(0, {4096, 2048}, {}, {}).c_str(), shape(1, {4096, 2048}, {16384}, {16384, 3583}).c_str(),
                shape(2, {4096, 2048}, {16384}, {16384, 3584}).c_str());
}
"""


def compiler():
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("no C++ compiler to build the T132 probe")
    return cxx


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    work = tmp_path_factory.mktemp("moe_lean_saves")
    binaries = {}
    for name, text in (("graph", PROBE), ("switch", SWITCH_PROBE)):
        (work / f"{name}.cpp").write_text(text, encoding="utf-8")
        build = subprocess.run([compiler(), "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{FORK_INCLUDE}",
                                str(work / f"{name}.cpp"), "-o", str(work / name)],
                               capture_output=True, text=True, timeout=180)
        assert build.returncode == 0, build.stderr[-3000:]
        binaries[name] = work / name
    binaries["work"] = work
    return binaries


@pytest.fixture(scope="module")
def lfm2_forward():
    from surogate.dsl.ir_builder import build_dsl_ir_from_python

    ir = build_dsl_ir_from_python("Lfm2MoeForCausalLM", LFM2_MOE)
    module = (json.loads(ir) if isinstance(ir, str) else ir)["modules"][0]
    forward = module["forward"]
    params = set(forward.get("params", {})) | set(module.get("params", {}))
    return forward, params


def op_type(op):
    kt = op.get("kernel_type") or ""
    return op["name"] if kt in ("", "custom") else kt


def build_backward(forward, params):
    """The backward ops in reverse forward order, with the input lists the upstream rules write (pinned below for the
    ops this topic reads; any other op conservatively reads every non-parameter input saved)."""
    saved = lambda n: n if n in params else "saved." + n  # noqa: E731
    ops = []
    for op in reversed(forward["operations"]):
        t, ins, outs = op_type(op), op["inputs"], op["outputs"]
        d_out = "d_" + outs[0]
        d_ins = ["d_" + n for n in ins]
        if t == "moe_grouped_gemm_gate_up":
            ops.append(("moe_grouped_gemm_gate_up_backward", [d_out, saved(ins[0]), saved(ins[1]), "saved." + ins[2]], [d_ins[0]]))
        elif t == "moe_grouped_gemm_down":
            ops.append(("moe_grouped_gemm_down_backward", [d_out, saved(ins[0]), saved(ins[1]), "saved." + ins[2]], [d_ins[0]]))
        elif t == "swiglu":
            ops.append(("swiglu_backward", [d_out, "saved." + ins[0]], [d_ins[0]]))
        elif t == "moe_unpermute":
            ops.append(("moe_unpermute_backward", [d_out] + ["saved." + n for n in ins], [d_ins[0], d_ins[1]]))
        elif t == "moe_permute":
            ops.append(("moe_permute_backward", [d_out, "saved." + outs[1]], [d_ins[0]]))
        elif t == "matmul":
            ops.append(("matmul_backward", [d_out, saved(ins[0]), saved(ins[1])], [d_ins[0], d_ins[1]]))
        elif t == "view":
            ops.append(("view_backward", [d_out], [d_ins[0]]))
        else:
            ops.append((t + "_backward", [d_out] + [saved(n) for n in ins], d_ins))
    return ops


def write_graph(path, forward, backward):
    lines = []
    for op in forward["operations"]:
        lines.append("|".join(["F", op_type(op), ",".join(op["inputs"]), ",".join(op["outputs"]),
                               ",".join(sorted((op.get("attrs") or {}).keys()))]))
    for name in forward.get("outputs", {}):
        lines.append("O|" + name)
    for t, ins, outs in backward:
        lines.append("|".join(["B", t, ",".join(ins), ",".join(outs), ""]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(probe, mode, graph_file):
    return subprocess.run([str(probe["graph"]), mode, str(graph_file)], capture_output=True, text=True, timeout=30,
                          check=True).stdout


def saves(backward_lines):
    return {i[6:] for _, ins, _ in backward_lines for i in ins if i.startswith("saved.")}


def parse_backward(out):
    ops = []
    for line in out.splitlines():
        if line.startswith("B|"):
            _, t, ins, outs = line.split("|")
            ops.append((t, ins.split(",") if ins else [], outs.split(",") if outs else []))
    return ops


def moe_layers(forward):
    return sorted({int(re.match(r"blocks\[(\d+)\]", op["outputs"][0]).group(1))
                   for op in forward["operations"] if op_type(op) == "moe_permute"})


def test_the_real_lfm2_moe_graph_rewrites_every_moe_layer(probe, lfm2_forward):
    forward, params = lfm2_forward
    layers = moe_layers(forward)
    assert layers == [2, 3, 4, 5]  # the two dense layers keep their FFN
    backward = build_backward(forward, params)
    path = probe["work"] / "lfm2.txt"
    write_graph(path, forward, backward)

    chains = [line.split()[1:] for line in run(probe, "chains", path).splitlines()]
    assert [(c[1], c[4]) for c in chains] == [(f"blocks[{L}].permuted_input", f"blocks[{L}].expert_act") for L in layers]
    assert all(c[0] == f"blocks[{L}].ffn_ln_flat" and c[3] == f"blocks[{L}].expert_gate_up" for c, L in zip(chains, layers))

    out = run(probe, "rewrite", path)
    assert out.splitlines()[0] == f"rewritten {len(layers)}"
    rewritten = parse_backward(out)
    assert len(rewritten) == len(backward) + len(layers)

    before, after = saves(backward), saves(rewritten)
    # Exactly X and A of each MoE layer leave the save list; nothing joins it: the router's matmul already saves x, and
    # swiglu's backward already saves H.
    assert before - after == {f"blocks[{L}].{f}" for L in layers for f in ("permuted_input", "expert_act")}
    assert after - before == set()
    for L in layers:
        p = f"blocks[{L}]."
        assert p + "ffn_ln_flat" in before and p + "expert_gate_up" in before and p + "expert_down" in before
        i = next(k for k, op in enumerate(rewritten) if op[0] == "fork_moe_remat" and op[1][0] == f"saved.{p}ffn_ln_flat")
        remat = rewritten[i]
        assert remat[1] == [f"saved.{p}ffn_ln_flat", f"saved.{p}scatter_indices", f"saved.{p}expert_gate_up"]
        assert remat[2] == [f"{p}fork_remat_permuted_input", f"{p}fork_remat_expert_act"]
        # Right before the down GEMM's backward, which reads A'; the gate/up backward (later) reads X'.
        down = rewritten[i + 1]
        assert down[0] == "moe_grouped_gemm_down_backward" and down[1][1] == f"{p}fork_remat_expert_act"
        gate_up = next(op for op in rewritten[i + 1:] if op[0] == "moe_grouped_gemm_gate_up_backward")
        assert gate_up[1][1] == f"{p}fork_remat_permuted_input"
        assert rewritten.index(gate_up) > i + 1


def test_patterns_the_rewrite_declines(probe, lfm2_forward, tmp_path):
    forward, params = lfm2_forward
    import copy

    def chains_of(fwd, bwd=None):
        path = tmp_path / "g.txt"
        write_graph(path, fwd, bwd if bwd is not None else build_backward(fwd, params))
        return run(probe, "chains", path).count("chain "), run(probe, "rewrite", path).splitlines()[0]

    assert chains_of(forward) == (4, "rewritten 4")
    # A SwiGLU with a clamp limit (swiglu_limit) is not the plain swiglu_forward the remat calls.
    limited = copy.deepcopy(forward)
    for op in limited["operations"]:
        if op_type(op) == "swiglu" and op["inputs"][0].startswith("blocks[3]."):
            op.setdefault("attrs", {})["limit"] = 7.0
    assert chains_of(limited) == (3, "rewritten 3")
    # X read by another op (here a probe after the layer): it must stay saved.
    extra = copy.deepcopy(forward)
    extra["operations"].append({"name": "probe", "kernel_type": "probe", "inputs": ["blocks[4].permuted_input"],
                                "outputs": ["probe_out"], "attrs": {}})
    assert chains_of(extra) == (3, "rewritten 3")
    # Expert parallelism: the gate/up input is ep_dispatch's output, not moe_permute's.
    ep = copy.deepcopy(forward)
    for op in ep["operations"]:
        if op_type(op) == "moe_grouped_gemm_gate_up" and op["inputs"][0].startswith("blocks[5]."):
            op["inputs"][0] = "blocks[5].ep_recv_input"
    assert chains_of(ep)[0] == 3
    # A backward op other than the gate/up backward reads saved X: the layer is left alone.
    bwd = build_backward(forward, params)
    bwd.append(("other_backward", ["d_q", "saved.blocks[2].permuted_input"], ["d_r"]))
    assert chains_of(forward, bwd) == (4, "rewritten 3")
    # The down GEMM groups by another scatter tensor than the gate/up GEMM's.
    other_scatter = copy.deepcopy(forward)
    for op in other_scatter["operations"]:
        if op_type(op) == "moe_grouped_gemm_down" and op["inputs"][0].startswith("blocks[2]."):
            op["inputs"][2] = "blocks[2].other_scatter"
    assert chains_of(other_scatter) == (3, "rewritten 3")
    # X or A is a graph output: the caller reads it after the forward, so it stays saved.
    for field in ("permuted_input", "expert_act"):
        out = copy.deepcopy(forward)
        out.setdefault("outputs", {})[f"blocks[3].{field}"] = {}
        assert chains_of(out) == (3, "rewritten 3"), field
    # The gate/up backward reads saved X at another input than 1: not the rule's layout, the layer is left alone (and
    # input 1 is not overwritten).
    bwd = build_backward(forward, params)
    k = next(i for i, op in enumerate(bwd) if op[0] == "moe_grouped_gemm_gate_up_backward" and
             op[1][1] == "saved.blocks[4].permuted_input")
    t, ins, outs = bwd[k]
    bwd[k] = (t, [ins[0], "saved.blocks[4].other", "saved.blocks[4].permuted_input", ins[3]], outs)
    path = tmp_path / "g2.txt"
    write_graph(path, forward, bwd)
    out = run(probe, "rewrite", path)
    assert out.splitlines()[0] == "rewritten 3"
    gate_up = [op for op in parse_backward(out) if op[0] == "moe_grouped_gemm_gate_up_backward"
               and "saved.blocks[4].permuted_input" in op[1]]
    assert gate_up and gate_up[0][1][1] == "saved.blocks[4].other"
    # The gate/up backward before the down backward (not the reverse order autodiff writes).
    bwd = build_backward(forward, params)
    g = next(i for i, op in enumerate(bwd) if op[0] == "moe_grouped_gemm_gate_up_backward" and
             op[1][1] == "saved.blocks[5].permuted_input")
    d = next(i for i, op in enumerate(bwd) if op[0] == "moe_grouped_gemm_down_backward" and
             op[1][1] == "saved.blocks[5].expert_act")
    assert d < g
    bwd[d], bwd[g] = bwd[g], bwd[d]
    assert chains_of(forward, bwd) == (4, "rewritten 3")


def test_copy_skip_candidates_on_the_compiled_layout(probe, lfm2_forward):
    forward, params = lfm2_forward
    path = probe["work"] / "lfm2_candidates.txt"
    write_graph(path, forward, build_backward(forward, params))
    cands = {line.split()[1] for line in run(probe, "candidates", path).splitlines()}
    # X and A of every MoE layer; not H, Y, the router tensors, the scatter indices or the block output moe_out (the
    # next layer reads it through the mlp_down view).
    assert cands == {f"blocks[{L}].{f}" for L in moe_layers(forward) for f in ("permuted_input", "expert_act")}


def test_switch_values_run_conditions_and_bytes(probe):
    env = {k: v for k, v in os.environ.items() if k != "SUROGATE_FORK_MOE_LEAN_SAVES"}
    out = subprocess.run([str(probe["switch"])], capture_output=True, text=True, timeout=10, check=True, env=env).stdout
    lines = out.splitlines()
    parse = {line.split("]")[0][7:]: line.split("] ", 1)[1] for line in lines if line.startswith("parse [")}
    assert parse["1"] == "1" and parse["0"] == "0" and parse[""] == "0" and parse["null"] == "0"
    for bad in ("true", "on", "2", " 1", "1 "):
        assert parse[bad].startswith("throws SUROGATE_FORK_MOE_LEAN_SAVES=" + bad + ":"), parse[bad]
    runs = {int(line.split()[1]): line.split(" ", 3)[2:] for line in lines if line.startswith("run ")}
    for bits, (allowed, why) in runs.items():
        expect = bits & 1 and bits & 2 and bits & 4 and not bits & 8 and not bits & 16
        assert allowed == ("1" if expect else "0")
        assert (why == "-") == bool(expect)
    assert runs[0b00111] == ["1", "-"]
    assert runs[0b00101][1].startswith("recompute is on")
    assert "enabled 0" in lines
    assert "skip-before 0" in lines and "skip 1 0 0 0 0 0" in lines
    # X ([16384, 2048]) + A ([16384, 1792]) in BF16 at B*T = 4096, top-4: 125.8 MB per MoE layer.
    assert "bytes 125829120" in lines
    assert "name blocks[3].fork_remat_permuted_input fork_remat_x" in lines
    # The shapes the saved X ([B*T*K, C]) and A ([B*T*K, M]) carried; empty (stack bound) when the inputs do not tell.
    assert "shape [16384,2048] [16384,1792]" in lines
    assert "shape-scatter [16384,2048] []" in lines
    assert "shape-unknown [] [] [] []" in lines
    # A wrong value throws on every read, not only the first.
    bad = subprocess.run([str(probe["switch"])], capture_output=True, text=True, timeout=10, check=True,
                         env=dict(env, SUROGATE_FORK_MOE_LEAN_SAVES="yes")).stdout.splitlines()
    assert sum(line.startswith("enabled throws SUROGATE_FORK_MOE_LEAN_SAVES=yes") for line in bad) == 2
    on = subprocess.run([str(probe["switch"])], capture_output=True, text=True, timeout=10, check=True,
                        env=dict(env, SUROGATE_FORK_MOE_LEAN_SAVES="1")).stdout.splitlines()
    assert on.count("enabled 1") == 2


def test_the_saved_bytes_at_the_lfm2_8b_a1b_shape():
    # LFM2-8B-A1B: 24 layers, 2 dense, so 22 MoE layers; BT = 2 x 2048, top-4, hidden 2048, expert intermediate 1792.
    rows, hidden, m, layers = 4096 * 4, 2048, 1792, 22
    x, a = rows * hidden * 2, rows * m * 2
    assert (round(x / 1e6, 1), round(a / 1e6, 1)) == (67.1, 58.7)
    assert round((x + a) * layers / 1e9, 2) == 2.77  # persistent saves removed per micro-step (estimate)
    # The forward no longer D2D-copies them (read + write); the backward rebuilds them: gather reads 16.8 MB of x and
    # the gather indices and writes X; SwiGLU reads H (117.4 MB) and writes A.
    copies = 2 * (x + a) * layers
    remat = (rows // 4 * hidden * 2 + rows * 4 + x + rows * 2 * m * 2 + a) * layers
    assert round(copies / 1e9, 2) == 5.54 and round(remat / 1e9, 2) == 5.72


def test_oracle_the_rebuild_is_the_forward_bit_for_bit():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(132)
    tokens, k, experts, hidden, m = 96, 4, 8, 64, 48
    x = (torch.randn(tokens, hidden, generator=g) * 3).to(torch.bfloat16)
    idx = torch.stack([torch.randperm(experts, generator=g)[:k] for _ in range(tokens)])  # [tokens, k]

    def gather_indices(order_seed):
        # moe_build_indices places assignments by atomicAdd on per-expert counters, so the order inside an expert
        # depends on scheduling: model it as a seeded shuffle per expert.
        flat = idx.reshape(-1)
        gen = torch.Generator().manual_seed(order_seed)
        out = []
        for e in range(experts):
            members = (flat == e).nonzero().flatten()
            out.append(members[torch.randperm(len(members), generator=gen)])
        return torch.cat(out)

    def permute_tokens(x, gather):  # moe_permute_tokens_kernel: out[i] = inp[gather[i] / top_k]
        return x[gather // k]

    def swiglu(h):  # swiglu_forward_kernel: [up, gate] halves, float math, one rounding to BF16
        up, gate = h[:, :m].float(), h[:, m:].float()
        return (up * (gate / (1 + torch.exp(-gate)))).to(torch.bfloat16)

    gather = gather_indices(1)
    X = permute_tokens(x, gather)
    w1 = (torch.randn(2 * m, hidden, generator=g) / 8).to(torch.bfloat16)
    H = (X.float() @ w1.float().t()).to(torch.bfloat16)
    A = swiglu(H)

    # The rebuild: the forward's gather indices (persisted per layer) and the saved H.
    X_r, A_r = permute_tokens(x, gather), swiglu(H)
    assert torch.equal(X_r.view(torch.int16), X.view(torch.int16))
    assert torch.equal(A_r.view(torch.int16), A.view(torch.int16))
    # The expert LoRA gradients that read them (float64 oracle of dA = (dH B)^T X per expert, dB-side reads A).
    dH = torch.randn(H.shape, generator=g, dtype=torch.float64)
    lora_b = torch.randn(2 * m, 8, generator=g, dtype=torch.float64)
    assert torch.equal((dH @ lora_b).t() @ X_r.double(), (dH @ lora_b).t() @ X.double())
    assert torch.equal(A_r.double().t() @ dH[:, :m], A.double().t() @ dH[:, :m])
    # Re-running moe_permute instead would draw another order inside the experts: X no longer lines up with the saved
    # H's rows. That is why the remat reads the persisted gather indices.
    assert not torch.equal(permute_tokens(x, gather_indices(2)).view(torch.int16), X.view(torch.int16))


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


def flat(path: Path) -> str:
    return " ".join(path.read_text(encoding="utf-8").split())


def test_pin_the_rules_read_their_activation_at_input_one():
    gate_up = body(GATE_UP, r"std::vector<Operation> moe_grouped_gemm_gate_up_backward\(const BackwardRuleContext& ctx\)")
    assert "{ctx.d_output, inp_ref, weights_ref, scatter_ref}" in gate_up
    assert "std::string inp_ref = ctx.is_param(inp) ? inp : saved_ref(inp);" in gate_up
    down = body(DOWN, r"std::vector<Operation> moe_grouped_gemm_down_backward\(const BackwardRuleContext& ctx\)")
    assert "{ctx.d_output, inp_ref, weights_ref, scatter_ref}" in down
    # The router matmul's backward saves its input, the same x the permutation gathers from.
    matmul = flat(MATMUL)
    assert "std::string A_for_dB = ctx.is_param(A) ? A : saved_ref(A);" in matmul
    assert "std::vector<std::string> inputs = {dC, A_for_dB, B_for_dA};" in matmul
    swiglu = body(SWIGLU, r"std::vector<Operation> swiglu_backward\(const BackwardRuleContext& ctx\)")
    assert "{ctx.d_output, saved_ref(gate_up)}" in swiglu
    # The backward reads them at op input 1, as the dispatch does.
    assert "Tensor& inp = resolve_tensor(op.inputs[1]);" in flat(GATE_UP)
    assert "Tensor& inp = resolve_tensor(op.inputs[1]);" in flat(DOWN)


def test_pin_the_remat_calls_the_forward_functions_with_the_forward_arguments():
    permute = body(PERMUTE, r"void CompiledExecutor::dispatch_moe_permute\(const CompiledOp& op\)")
    assert ("moe_permute_tokens(permuted.get<nv_bfloat16>(), inp.get<nv_bfloat16>(), gather_indices.get<int>(), "
            "total_tokens, num_tokens, hidden_size, top_k, mRunState.MainStream);") in permute
    assert 'save_buffer("moe_gather_indices", gather_indices);' in permute
    assert "const std::string key = moe_saved_key(layer_idx, suffix.c_str());" in permute
    swiglu = body(SWIGLU, r"void CompiledExecutor::dispatch_swiglu\(const CompiledOp& op\)")
    assert ("swiglu_forward(out, inp, nullptr, 1, static_cast<int>(N), static_cast<int>(D), mRunState.MainStream);"
            in swiglu)
    remat = body(DISPATCH, r"void CompiledExecutor::fork_dispatch_moe_remat\(const CompiledOp& op\)")
    assert ("moe_permute_tokens(x_r.get<nv_bfloat16>(), x.get<nv_bfloat16>(), static_cast<const int*>(gather), "
            "static_cast<int>(total), static_cast<int>(num_tokens), static_cast<int>(hidden), top_k, "
            "mRunState.MainStream);") in remat
    assert ("swiglu_forward(a_r, h, nullptr, 1, static_cast<int>(total), static_cast<int>(d), mRunState.MainStream);"
            in remat)
    assert 'moe_saved_key(layer, "moe_gather_indices")' in remat
    # Output 0 is X', output 1 is A': the order of the names rewrite_backward writes ({x_r, a_r}).
    assert remat.index("store_tensor(op.outputs[0], x_r);") < remat.index("store_tensor(op.outputs[1], a_r);")
    assert "std::vector<std::string>{x_r, a_r}" in flat(HEADER)
    # moe_permute_backward reads the same persisted gather indices.
    assert 'moe_saved_key(layer_idx, "moe_gather_indices")' in body(
        PERMUTE, r"void CompiledExecutor::dispatch_moe_permute_backward\(const CompiledOp& op\)")
    # The gather kernel is a copy and the SwiGLU kernels are elementwise: no atomics, so launch shape cannot change bits.
    gather_kernel = body(PERMUTE_CU, r"__global__ void moe_permute_tokens_kernel\(")
    assert "atomic" not in gather_kernel
    assert "atomic" not in body(SWIGLU_CU, r"__global__ void swiglu_forward_kernel\(")
    assert "if (abs_max_ptr)" in body(SWIGLU_CU, r"__global__ void swiglu_forward_kernel\(")


def test_pin_a_new_op_type_is_needed_and_registered():
    # swiglu has no backward dispatch, so a forward op cannot run in the backward graph as it is.
    assert 'REGISTER_COMPILED_OP_NO_COMM("swiglu", SwiGLU, ::dsl::fwd_swiglu, nullptr, Elementwise);' in flat(REGISTRATIONS)
    assert "compiled.fn = is_backward ? desc->backward_fn : (desc->forward_fn ? desc->forward_fn : desc->backward_fn);" in flat(COMPILER)
    header = flat(COMPILER_H)
    assert "// Sentinel Unknown, ForkMoERemat // fork ledger T132" in header
    compiler = flat(COMPILER)
    assert '{"fork_moe_remat", CompiledOpType::ForkMoERemat}, // fork ledger T132' in compiler
    unsafe = body(COMPILER, r"inline bool is_capture_unsafe_op_type\(CompiledOpType type\)")
    assert "case CompiledOpType::ForkMoERemat: // fork ledger T132" in unsafe
    dispatch = flat(DISPATCH)
    assert 'REGISTER_COMPILED_OP_NO_COMM("fork_moe_remat", ForkMoERemat, nullptr, ::dsl::fork_bwd_moe_remat, MoE);' in dispatch
    assert 'REGISTER_STACK_BOUND("fork_moe_remat", ForkMoERemat, ::dsl::fork_moe_remat_stack_bound);' in dispatch
    assert "moe_lean_saves_dispatch.cpp" in FORK_CMAKE.read_text(encoding="utf-8")
    ops_h = flat(COMPILED_OPS_H)
    assert "void fork_dispatch_moe_remat(const CompiledOp& op); // fork ledger T132" in ops_h
    assert "int fork_moe_lean_rewrite(const Graph& forward, Graph& backward, const RuntimeOptions& options, const std::string& model_type);" in ops_h


def test_pin_the_compiler_gives_the_outputs_their_shapes():
    # Without a rule the two Mapped outputs take the {B,T,C} default, which check_shape_fallbacks refuses for a
    # backward output (and for one that is read): the compile of the rewritten backward would throw.
    compiler = flat(COMPILER)
    assert '#include "surogate_fork/moe_lean_saves.h" // fork ledger T132' in compiler
    rule = ("} else if (compiled.type == CompiledOpType::ForkMoERemat) { // fork ledger T132 "
            "// X' in x's dtype, A' in H's dtype, with the shapes the saved X and A carried. "
            "if (compiled.inputs.size() == 3 && i < 2) { ref.dtype = compiled.inputs[i == 0 ? 0 : 2].dtype; "
            "ref.shape = surogate_fork::moe_lean_saves::remat_output_shape( i, compiled.inputs[0].shape, "
            "compiled.inputs[1].shape, compiled.inputs[2].shape); } } else { "
            "// Default for activation tensors")
    assert rule in compiler
    # Inside the Mapped-slot chain, before its {B,T,C} default; check_shape_fallbacks refuses the default.
    mapped = compiler.index("if (ref.slot == TensorSlot::Mapped) {", compiler.index("auto ref = resolve_tensor_ref(op.outputs[i], true, op, *env_ptr);"))
    assert mapped < compiler.index(rule) < compiler.index("ref.dtype = ETensorDType::BF16; shape_default(); }", mapped)
    assert "if (fallback.consumed || (is_backward && !fallback.output.empty())) {" in compiler
    # A shaped output is counted with the Mapped outputs on the stack already; the bound holds only unshaped ones.
    assert "case TensorSlot::Mapped: on_stack = true; break;" in flat(REPO / "csrc/src/runtime/dsl/buffer_plan.cpp")
    bound = body(DISPATCH, r"long fork_moe_remat_stack_bound\(const CompiledOp& op, const BufferPlan& plan\)")
    assert "return (unshaped(0) ? align_stack_bytes(rows * plan.C * elem) : 0) + (unshaped(1) ? align_stack_bytes(rows * plan.MoeM * elem) : 0);" in bound


def test_pin_the_hunks_sit_where_the_header_assumes():
    init = body(EXECUTOR, r"void GraphExecutor::init\(const GraphExecutorOptions& options\)")
    derive = init.index("mDerivedBackward = derive_backward_graph(*mForward, derive_opts);")
    rewrite = init.index("fork_moe_lean_rewrite(*mForward, *mDerivedBackward, mOptions, mConfig.ModelTypeName); // fork ledger T132")
    merge = init.index("for (const auto& s : mDerivedBackward->save) {")
    assert derive < rewrite < merge
    # A module-provided backward reads the switch too: a wrong value throws before the first forward, and an on
    # switch prints why it does nothing.
    module = init.index("mBackward = &mModule.backward.value(); fork_moe_lean_module_backward(mOptions, mConfig.ModelTypeName); // fork ledger T132")
    assert module < init.index("} else if (options.auto_backward) {") < derive
    assert "void fork_moe_lean_module_backward(const RuntimeOptions& options, const std::string& model_type); // fork ledger T132" in flat(COMPILED_OPS_H)
    module_fn = body(DISPATCH, r"void fork_moe_lean_module_backward\(const RuntimeOptions& options, const std::string& model_type\)")
    assert "run_state(options, model_type, /*derived_backward=*/false);" in module_fn
    assert "if (!run.switch_on) return;" in module_fn and "mls::declined_because(run)" in module_fn
    assert "mls::RunState{mls::enabled()," in flat(DISPATCH)
    # The rewrite recomputes the save list the merge reads.
    assert "if (rewritten > 0) backward.save = compute_required_saves(forward, backward);" in flat(DISPATCH)
    save_moe = body(SAVE, r"void CompiledExecutor::save_moe_layer_tensors\(")
    t30 = save_moe.index("if (fork_moe_replay_regenerates(mCurrentGraph, tid, fork_t30)) continue;")
    t132 = save_moe.index("if (surogate_fork::moe_lean_saves::enabled() && // fork ledger T132 "
                          "fork_moe_lean_skips(mCurrentGraph, tid, name, mSaveSet.count(name) > 0)) continue;")
    copy = save_moe.index("cudaMemcpyAsync(dst_buffer, tensor.Data, bytes, cudaMemcpyDeviceToDevice")
    assert t30 < t132 < copy
    # save_moe_layer_tensors copies every MoE-named tensor of the layer whether or not the backward reads it: without
    # the skip, X and A would still be copied after they leave the save list.
    assert "classify_moe_tensor(mCurrentGraph, tid, name, \"CompiledExecutor::save_moe_layer_tensors\");" in save_moe
    # The LFM2-MoE experts are LagunaMoEExperts with a plain swiglu (no limit attribute unless swiglu_limit is set).
    moe = flat(REPO / "surogate/dsl/modules/moe.py")
    assert 'expert_act = g.swiglu( expert_gate_up, out_name=tracer.prefixed("expert_act"), limit=getattr(self, "swiglu_limit", None), )' in moe


# -- the card experiments of T132 and recompute: auto (T93) ------------------------------------------------------------
# The time gain of T132 exists only where recompute: auto picks true with the switch off and false with it on. By the
# documents' own estimate that is rare, so the experiment that claims the time gain (T132-replay) fixes both sides, and
# the one that runs the probe (T132-auto) checks the decision and reads A's decision instead of expecting a time gain.

CATALOG = REPO / "fork/card/experiments.toml"
SAVED_BYTES = 2.77e9  # X and A of the 22 routed-expert layers (performance.md, T132)


def _card():
    sys.path.insert(0, str(REPO / "fork/card/src"))
    from surogate_card import catalog as C
    from surogate_card import readers as R

    return C.load(CATALOG), R


def _recompute_auto_tests():
    import importlib.util

    spec = importlib.util.spec_from_file_location("fork_t93_tests", Path(__file__).with_name("test_recompute_auto.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _recompute_settings(cat, e):
    w = cat.workloads[e.workload]
    base = {**w.get("config", {}).get("set", {}), **e.raw.get("set", {})}
    return {**base, **e.a.set}.get("recompute"), {**base, **e.b.set}.get("recompute")


def test_card_auto_decisions_in_the_documented_range():
    """float64 model of the decision: free after the probe = card - full save set (A) and + 2.77 GB (B)."""
    from surogate._fork import recompute_auto as ra

    total = int(34.2e9)
    margin = ra.margin_bytes(total)
    n, a_true = 2401, 0
    for i in range(n):
        saves = 29.8e9 + (32.2e9 - 29.8e9) * i / (n - 1)
        free_a = int(total - saves)
        free_b = int(free_a + SAVED_BYTES)
        a_true += ra.decide([free_a], total, margin).recompute
        assert not ra.decide([free_b], total, margin).recompute
        # The pinned-margin procedure of T132-auto's reads_text: F + 1400 MiB flips the decision on either side.
        pinned = ra.margin_bytes(total, str(free_a // ra.MIB + 1400))
        assert ra.decide([free_a], total, pinned).recompute and not ra.decide([free_b], total, pinned).recompute
    # A picks true in only about 6% of the range: an expected time gain on the probe's decision would mostly fail.
    assert 0 < a_true / n < 0.1


def test_card_auto_true_metric_reads_the_planner_line(tmp_path, monkeypatch):
    """The auto_true metric counts plan_recompute's decision line and not the config's 'read as recompute=true' line."""
    import surogate.utils.logger as logger_mod
    from surogate._fork import recompute_auto as ra

    cat, R = _card()
    t93 = _recompute_auto_tests()
    spec = cat.workloads["sft"]["metrics"]["auto_true"]
    for free, want in ((1 * t93.GIB, 1.0), (8 * t93.GIB, 0.0)):
        # Real order: SFTConfig reads auto (take_auto logs), then the trainer wrapper plans (plan_recompute logs).
        config_log = t93.Log()
        monkeypatch.setattr(logger_mod, "get_logger", lambda: config_log)
        cfg = t93.config()
        assert ra.take_auto(cfg, "auto") is True
        decision, log = t93.plan(cfg, t93.FakeSurogate([free]), monkeypatch)
        assert decision.recompute == bool(want)
        assert any("read as recompute=true" in line for line in config_log.lines)
        run = tmp_path / f"run-{free}"
        run.mkdir()
        (run / "stdout.txt").write_text("\n".join(config_log.lines + log.lines) + "\n", encoding="utf-8")
        assert R.read_regex(run, spec) == want


def test_card_t132_auto_expects_no_time_gain_and_replay_fixes_both_sides():
    cat, _ = _card()
    time_metrics = {"step_ms", "tok_s"}
    auto = cat.experiment("T132-auto")
    assert _recompute_settings(cat, auto) == ("auto", "auto")
    assert not [r for r in auto.expect + auto.refute if r["metric"] in time_metrics]
    # b_expect enforces B's decision; a bound on B alone would call the row confirmed although A chose false as well.
    assert "auto_true" in auto.reads and auto.expect == []
    assert any("recompute=false" in p for p in auto.b_expect)
    assert "SUROGATE_FORK_RECOMPUTE_AUTO_MARGIN_MIB" in auto.reads_text
    replay = cat.experiment("T132-replay")
    assert _recompute_settings(cat, replay) == ("true", "false")
    assert "SUROGATE_FORK_MOE_LEAN_SAVES" not in replay.a.env and replay.b.env == {"SUROGATE_FORK_MOE_LEAN_SAVES": "1"}
    assert replay.primary == "step_ms"
    assert any(r["metric"] == "step_ms" and r.get("max_delta", 0) < 0 for r in replay.expect)
    assert any("fork T132" in p for p in replay.b_expect)
