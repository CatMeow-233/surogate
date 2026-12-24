"""Ledger topic T31 (the recompute replay runs only the ops whose results the backward reads).

With SUROGATE_FORK_REPLAY_DCE=1, replay_layer_forward skips a dense matmul or a view of the layer when nothing the
backward reads depends on it. The mask is surogate_fork::replay_live_mask (fork/native/include/surogate_fork/
replay_live_mask.h); the probe compiles it as host C++ against a model of a dense Qwen3 SwiGLU block (forward graph,
backward reads, save list), checks which ops replay runs, counts the base GEMMs per replayed layer (4 -> 3), and sums
the multiply-accumulates of the matmuls the mask skips for Qwen3-0.6B and Qwen3-8B (a recalculation of the roadmap
estimate, not a measurement). Edge cases: tensor id 0 is traced like any other, a layer without a range (unset start
or end, an index at or past the range count) runs every op, and the cache follows a change of the layer ranges, the
backward graph, the save list or the forward op count at the same addresses. The pins check the replay loop. Step time and bit-identical gradients are GPU-unverified; fork/docs/performance.md gives the
5090 check.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
REPLAY = REPO / "csrc/src/runtime/executor/compiled_ops_execute.cpp"
MATMUL = REPO / "csrc/src/runtime/ops/matmul.cpp"
FORK_INCLUDE = REPO / "fork/native/include"

PROBE = r"""
#include <cstdio>
#include <map>
#include <string>
#include <vector>
#include "surogate_fork/replay_live_mask.h"

enum class Slot { Mapped, Saved, Parameter, LN1, LN1RSTD, QKV, Att, LSE, AttOut, LN2, LN2RSTD, MLPUp, SwiGLU, MLPDown,
                  Residual };
struct Ref { int tensor_id = -1; bool is_gradient = false; std::string name; int layer_idx = -1; Slot slot = Slot::Mapped; };
struct Op { std::string type; std::vector<Ref> inputs, outputs; };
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
struct R { std::string name; Slot slot = Slot::Mapped; int layer = -1; bool grad = false; };
static Ref ref(const R& r) { return Ref{tid(r.name), r.grad, r.name, r.layer, r.slot}; }
static Op op(const std::string& type, std::vector<R> in, std::vector<R> out) {
    Op o; o.type = type;
    for (auto& r : in) o.inputs.push_back(ref(r));
    for (auto& r : out) o.outputs.push_back(ref(r));
    return o;
}

// One dense SwiGLU block (qwen3.py): fused residual norm, qkv, qk-norm+rope, attention, o-proj, fused residual norm,
// gate_up, swiglu, down, view to the block output that the next block reads.
static void block(Graph& g, int L, const std::string& x_in, const std::string& variant) {
    const std::string p = "blocks[" + std::to_string(L) + "].";
    g.layer_start_indices.push_back(g.ops.size());
    g.ops.push_back(op("FusedResidualRMSNorm", {{x_in}, {"residual_in" + std::to_string(L)}},
                       {{p + "res_att", Slot::Residual, L}, {p + "ln1", Slot::LN1, L}, {p + "ln1_rstd", Slot::LN1RSTD, L}}));
    g.ops.push_back(op("Matmul", {{p + "ln1", Slot::LN1, L}, {p + "qkv_weight", Slot::Parameter}}, {{p + "qkv", Slot::QKV, L}}));
    g.ops.push_back(op("QKVQKNormRoPE", {{p + "qkv", Slot::QKV, L}}, {{p + "qkv_rope", Slot::QKV, L}}));
    g.ops.push_back(op("FlashAttention", {{p + "qkv_rope", Slot::QKV, L}}, {{p + "att", Slot::Att, L}, {p + "lse", Slot::LSE, L}}));
    g.ops.push_back(op("Matmul", {{p + "att", Slot::Att, L}, {p + "out_weight", Slot::Parameter}}, {{p + "att_out", Slot::AttOut, L}}));
    g.ops.push_back(op("FusedResidualRMSNorm", {{p + "att_out", Slot::AttOut, L}, {p + "res_att", Slot::Residual, L}},
                       {{p + "res_ffn", Slot::Residual, L}, {p + "ln2", Slot::LN2, L}, {p + "ln2_rstd", Slot::LN2RSTD, L}}));
    g.ops.push_back(op("Matmul", {{p + "ln2", Slot::LN2, L}, {p + "mlp_up_weight", Slot::Parameter}}, {{p + "mlp_up", Slot::MLPUp, L}}));
    g.ops.push_back(op("SwiGLU", {{p + "mlp_up", Slot::MLPUp, L}}, {{p + "swiglu", Slot::SwiGLU, L}}));
    g.ops.push_back(op("Matmul", {{p + "swiglu", Slot::SwiGLU, L}, {p + "mlp_down_weight", Slot::Parameter}},
                       {{p + "mlp_down_flat", Slot::MLPDown, L}}));
    g.ops.push_back(op("View", {{p + "mlp_down_flat", Slot::MLPDown, L}}, {{p + "mlp_down", Slot::MLPDown, L}}));
    if (variant == "post_norm") {
        // Gemma-style post-FFN norm inside the block reads mlp_down; its backward reads it too.
        g.ops.push_back(op("RMSNorm", {{p + "mlp_down", Slot::MLPDown, L}}, {{p + "post_ffn", Slot::Mapped, L}}));
    }
    if (variant == "no_outputs") {
        // A prunable op without outputs cannot be proven dead: it must run.
        g.ops.push_back(op("Matmul", {{p + "swiglu", Slot::SwiGLU, L}}, {}));
    }
    if (variant == "untracked") {
        // An op output without a tensor id: the op must run.
        Op o = op("Matmul", {{p + "swiglu", Slot::SwiGLU, L}}, {});
        o.outputs.push_back(Ref{});
        g.ops.push_back(o);
    }
    g.layer_end_indices.push_back(g.ops.size());
}

int main(int argc, char** argv) {
    const std::string variant = argc > 1 ? argv[1] : "base";
    // tensor id 0 is layer 0's qkv projection: a prunable matmul whose output only the kept rope op reads
    if (variant == "tid_zero") tid("blocks[0].qkv");
    Graph fwd;
    block(fwd, 0, "x0", variant);
    block(fwd, 1, "blocks[0].mlp_down", variant);
    fwd.num_tensors = static_cast<int>(names.size());

    // What the backward reads (saved refs carry the stripped name and the layer; gradients are skipped).
    std::vector<std::string> save_list;
    for (int L = 0; L < 2; ++L) {
        const std::string p = "blocks[" + std::to_string(L) + "].";
        for (const char* f : {"ln1", "ln1_rstd", "qkv_rope", "att", "lse", "ln2", "ln2_rstd", "mlp_up", "swiglu",
                              "res_att", "res_ffn"}) {
            save_list.push_back(p + f);
        }
        if (variant == "post_norm") save_list.push_back(p + "mlp_down");
    }
    Graph bwd;
    for (int L = 1; L >= 0; --L) {
        const std::string p = "blocks[" + std::to_string(L) + "].";
        // matmul backward of the down projection: reads d_out, its input (swiglu) and the weight, not its output
        bwd.ops.push_back(op("MatmulBackward", {{"d_" + p + "mlp_down", Slot::Mapped, L, true}, {p + "swiglu", Slot::Saved, L},
                                                {p + "mlp_down_weight", Slot::Parameter}}, {{"d_" + p + "swiglu", Slot::Mapped, L, true}}));
        bwd.ops.push_back(op("SwiGLUBackward", {{"d_" + p + "swiglu", Slot::Mapped, L, true}, {p + "mlp_up", Slot::Saved, L}},
                             {{"d_" + p + "mlp_up", Slot::Mapped, L, true}}));
        if (variant == "tid_reader") {
            // A backward op reading the down matmul's output by tensor id only (no name, no block slot).
            Op o = op("Probe", {}, {{"d_probe_tid", Slot::Mapped, L, true}});
            o.inputs.push_back(Ref{tid(p + "mlp_down_flat"), false, "", -1, Slot::Mapped});
            bwd.ops.push_back(o);
        }
        if (variant == "slot_reader") {
            // A backward op reading the block output through its slot (any alias name).
            bwd.ops.push_back(op("Probe", {{p + "anything", Slot::MLPDown, L}}, {{"d_probe", Slot::Mapped, L, true}}));
        }
        bwd.ops.push_back(op("FusedResidualRMSNormBackward", {{"d_" + p + "ln2", Slot::Mapped, L, true}, {p + "res_ffn", Slot::Saved, L},
                                                               {p + "ln2_rstd", Slot::Saved, L}}, {{"d_" + p + "res_att", Slot::Mapped, L, true}}));
    }
    auto for_each_tid = [&](const std::string& name, const auto& mark) {
        auto it = ids.find(name);
        if (it != ids.end() && it->second < fwd.num_tensors) mark(it->second);
    };
    auto is_block_slot = [](Slot s) { return s != Slot::Mapped && s != Slot::Saved && s != Slot::Parameter; };
    const bool tiled = variant == "tiled";
    auto prunable = [&](std::size_t i) {
        const auto& t = fwd.ops[i].type;
        if (t != "Matmul" && t != "View") return false;
        if (tiled) {  // the MLP of every block is an MLP tile group: gate_up .. view
            for (std::size_t L = 0; L < fwd.layer_start_indices.size(); ++L) {
                if (i >= fwd.layer_start_indices[L] + 6 && i <= fwd.layer_start_indices[L] + 9) return false;
            }
        }
        return true;
    };
    surogate_fork::replay_live_mask::Cache cache;
    for (int L = 0; L < 2; ++L) {
        const auto& mask = cache.mask(fwd, &bwd, &save_list, static_cast<std::size_t>(L), for_each_tid, is_block_slot, prunable);
        int gemms = 0;
        for (std::size_t i = 0; i < mask.size(); ++i) {
            const auto& o = fwd.ops[fwd.layer_start_indices[L] + i];
            std::printf("op %d %zu %s %d\n", L, i, o.type.c_str(), mask[i] ? 1 : 0);
            if (mask[i] && o.type == "Matmul") ++gemms;
        }
        std::printf("gemms %d %d skipped %zu\n", L, gemms, surogate_fork::replay_live_mask::count_skipped(mask));
    }
    // A layer without a range runs every op (empty mask); a second call hits the cache.
    std::printf("absent %zu\n", cache.mask(fwd, &bwd, &save_list, 7, for_each_tid, is_block_slot, prunable).size());
    const auto* first = &cache.mask(fwd, &bwd, &save_list, 0, for_each_tid, is_block_slot, prunable);
    const auto* again = &cache.mask(fwd, &bwd, &save_list, 0, for_each_tid, is_block_slot, prunable);
    std::printf("cached %d\n", first == again ? 1 : 0);
    // Another save list of the same size that names the block output: the cache must not reuse the first answer.
    std::vector<std::string> other = save_list;
    other[0] = "blocks[0].mlp_down";
    const auto& m_other = cache.mask(fwd, &bwd, &other, 0, for_each_tid, is_block_slot, prunable);
    std::printf("other_save_list_skipped %zu\n", surogate_fork::replay_live_mask::count_skipped(m_other));
    std::printf("enabled %d\n", surogate_fork::replay_live_mask::enabled() ? 1 : 0);
    if (variant == "edges") {
        using surogate_fork::replay_live_mask::count_skipped;
        // Layers without a range: an unset start or end (-1), and layer indices at or past the range count, also
        // when the end list is longer than the start list. Each runs every op (empty mask).
        Graph g = fwd;
        g.layer_start_indices.push_back(static_cast<std::size_t>(-1));
        g.layer_end_indices.push_back(g.ops.size());
        g.layer_start_indices.push_back(g.layer_start_indices[1]);
        g.layer_end_indices.push_back(static_cast<std::size_t>(-1));
        g.layer_end_indices.push_back(g.ops.size());  // a fifth end without a start
        surogate_fork::replay_live_mask::Cache c;
        std::printf("unset_start %zu\n", c.mask(g, &bwd, &save_list, 2, for_each_tid, is_block_slot, prunable).size());
        std::printf("unset_end %zu\n", c.mask(g, &bwd, &save_list, 3, for_each_tid, is_block_slot, prunable).size());
        std::printf("past_starts %zu\n", c.mask(g, &bwd, &save_list, 4, for_each_tid, is_block_slot, prunable).size());
        std::printf("past_both %zu\n", c.mask(g, &bwd, &save_list, 5, for_each_tid, is_block_slot, prunable).size());
        // The cache after a change at the same addresses: each change below alters the answer, so a stale cache
        // shows. Layer 0's range shrinks to its first eight ops (no down GEMM, no view).
        Graph h = fwd;
        std::vector<std::string> saves = save_list;
        Graph back = bwd;
        surogate_fork::replay_live_mask::Cache k;
        std::printf("k_first_size %zu\n", k.mask(h, &back, &saves, 0, for_each_tid, is_block_slot, prunable).size());
        std::printf("k_first_skipped %zu\n", count_skipped(k.mask(h, &back, &saves, 0, for_each_tid, is_block_slot, prunable)));
        h.layer_end_indices[0] = h.layer_start_indices[0] + 8;
        std::printf("k_range_size %zu\n", k.mask(h, &back, &saves, 0, for_each_tid, is_block_slot, prunable).size());
        std::printf("k_range_skipped %zu\n", count_skipped(k.mask(h, &back, &saves, 0, for_each_tid, is_block_slot, prunable)));
        h.layer_end_indices[0] = fwd.layer_end_indices[0];
        std::printf("k_back %zu\n", count_skipped(k.mask(h, &back, &saves, 0, for_each_tid, is_block_slot, prunable)));
        // The backward graph gains a reader of layer 0's block output.
        back.ops.push_back(op("Probe", {{"blocks[0].mlp_down", Slot::MLPDown, 0}}, {{"d_probe0", Slot::Mapped, 0, true}}));
        std::printf("k_bwd %zu\n", count_skipped(k.mask(h, &back, &saves, 0, for_each_tid, is_block_slot, prunable)));
        // The save list gains layer 1's block output.
        saves.push_back("blocks[1].mlp_down");
        std::printf("k_save %zu\n", count_skipped(k.mask(h, &back, &saves, 1, for_each_tid, is_block_slot, prunable)));
        // The forward graph gains an op inside layer 1 that reads the down GEMM's output; layer 1's range grows.
        Graph f2 = fwd;
        std::vector<std::string> saves2 = save_list;
        auto prunable2 = [&f2](std::size_t i) { return f2.ops[i].type == "Matmul" || f2.ops[i].type == "View"; };
        surogate_fork::replay_live_mask::Cache k2;
        std::printf("k2_first %zu\n", count_skipped(k2.mask(f2, &bwd, &saves2, 1, for_each_tid, is_block_slot, prunable2)));
        f2.ops.push_back(op("RMSNorm", {{"blocks[1].mlp_down_flat", Slot::MLPDown, 1}}, {{"blocks[1].post", Slot::Mapped, 1}}));
        f2.layer_end_indices[1] = f2.ops.size();
        saves2.back() = "blocks[1].post";  // same count, same address: only the forward graph and its range changed
        std::printf("k2_fwd %zu\n", count_skipped(k2.mask(f2, &bwd, &saves2, 1, for_each_tid, is_block_slot, prunable2)));
        // Only the op count changes: an op inserted before layer 0 with the ranges' numbers kept. Layer 1's range
        // then starts at layer 0's view (read by layer 1's norm) and ends before layer 1's view.
        Graph f3 = fwd;
        auto prunable3 = [&f3](std::size_t i) { return f3.ops[i].type == "Matmul" || f3.ops[i].type == "View"; };
        surogate_fork::replay_live_mask::Cache k3;
        std::printf("k3_first %zu\n", count_skipped(k3.mask(f3, &bwd, &save_list, 1, for_each_tid, is_block_slot, prunable3)));
        f3.ops.insert(f3.ops.begin(), op("Matmul", {{"x0"}}, {{"pre"}}));
        std::printf("k3_ops %zu\n", count_skipped(k3.mask(f3, &bwd, &save_list, 1, for_each_tid, is_block_slot, prunable3)));
    }
    return 0;
}
"""

ORDER = ["FusedResidualRMSNorm", "Matmul", "QKVQKNormRoPE", "FlashAttention", "Matmul", "FusedResidualRMSNorm", "Matmul",
         "SwiGLU", "Matmul", "View"]


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("no C++ compiler to build the T31 probe")
    work = tmp_path_factory.mktemp("replay_live_mask")
    (work / "probe.cpp").write_text(PROBE, encoding="utf-8")
    # _GLIBCXX_ASSERTIONS: an out-of-range read of a layer range aborts the probe instead of reading past the vector.
    build = subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-D_GLIBCXX_ASSERTIONS", f"-I{FORK_INCLUDE}", str(work / "probe.cpp"),
                            "-o", str(work / "probe")], capture_output=True, text=True, timeout=120)
    assert build.returncode == 0, build.stderr[-3000:]
    return work / "probe"


def run(probe, variant="base", env=None):
    environ = {k: v for k, v in os.environ.items() if k != "SUROGATE_FORK_REPLAY_DCE"}
    environ.update(env or {})
    out = subprocess.run([str(probe), variant], capture_output=True, text=True, timeout=10, check=True, env=environ).stdout
    ops, gemms, extra = {}, {}, {}
    for line in out.splitlines():
        f = line.split()
        if f[0] == "op":
            ops.setdefault(int(f[1]), []).append((f[3], f[4] == "1"))
        elif f[0] == "gemms":
            gemms[int(f[1])] = (int(f[2]), int(f[4]))
        else:
            extra[f[0]] = int(f[1])
    return ops, gemms, extra


def test_dense_block_skips_the_down_gemm_and_its_view(probe):
    ops, gemms, extra = run(probe)
    for L in (0, 1):
        assert [t for t, _ in ops[L]] == ORDER
        assert [live for _, live in ops[L]] == [True] * 8 + [False, False]
        assert gemms[L] == (3, 2)  # base GEMMs per replayed layer 4 -> 3
    assert extra["absent"] == 0 and extra["cached"] == 1
    # A second save list (same size, other address) that roots mlp_down keeps the down GEMM and its view.
    assert extra["other_save_list_skipped"] == 0
    assert extra["enabled"] == 0  # default off
    assert run(probe, env={"SUROGATE_FORK_REPLAY_DCE": "1"})[2]["enabled"] == 1
    assert run(probe, env={"SUROGATE_FORK_REPLAY_DCE": "true"})[2]["enabled"] == 0


def test_tensor_id_zero_is_traced_like_any_other(probe):
    # Layer 0's qkv projection writes tensor 0, which only the kept rope op reads: the projection runs.
    ops, gemms, _ = run(probe, "tid_zero")
    for L in (0, 1):
        assert [live for _, live in ops[L]] == [True] * 8 + [False, False], (L, ops[L])
        assert gemms[L] == (3, 2)


def test_layers_without_a_range_and_the_cache_key(probe):
    _, _, extra = run(probe, "edges")
    # unset start or end, a layer at the start count with an end listed, and one past both: every op runs
    assert extra["unset_start"] == 0 and extra["unset_end"] == 0
    assert extra["past_starts"] == 0 and extra["past_both"] == 0
    # The cache follows changes at the same addresses: the layer range, the backward graph, the save list and the
    # forward graph (op count and range).
    assert extra["k_first_size"] == 10 and extra["k_first_skipped"] == 2
    assert extra["k_range_size"] == 8 and extra["k_range_skipped"] == 0
    assert extra["k_back"] == 2 and extra["k_bwd"] == 0 and extra["k_save"] == 0
    assert extra["k3_first"] == 2 and extra["k3_ops"] == 1
    assert extra["k2_first"] == 2 and extra["k2_fwd"] == 1  # the down GEMM runs, its view is still dead


@pytest.mark.parametrize("variant", ["post_norm", "slot_reader", "tiled"])
def test_a_reader_or_a_tile_group_keeps_the_down_gemm(probe, variant):
    ops, gemms, _ = run(probe, variant)
    for L in (0, 1):
        assert all(live for _, live in ops[L]), (variant, ops[L])
        assert gemms[L] == (4, 0)


def test_an_untraceable_output_keeps_its_op(probe):
    ops, gemms, _ = run(probe, "untracked")
    for L in (0, 1):
        assert ops[L][-1] == ("Matmul", True)
        # the untracked matmul reads swiglu, the down GEMM is still dead
        assert ops[L][8] == ("Matmul", False) and ops[L][9] == ("View", False)


def test_a_backward_read_by_tensor_id_keeps_the_down_gemm(probe):
    # The backward reads mlp_down_flat by id only: the down matmul runs, the view to mlp_down (read by nobody) not.
    ops, gemms, _ = run(probe, "tid_reader")
    for L in (0, 1):
        assert ops[L][8] == ("Matmul", True) and ops[L][9] == ("View", False)
        assert gemms[L] == (4, 1)


def test_an_op_without_outputs_keeps_running(probe):
    ops, _, _ = run(probe, "no_outputs")
    for L in (0, 1):
        assert ops[L][-1] == ("Matmul", True)
        assert ops[L][8] == ("Matmul", False) and ops[L][9] == ("View", False)


def test_macs_of_the_skipped_matmuls_per_token(probe):
    """Multiply-accumulates per token and layer of the matmuls the mask skips, summed over the probe's answer.

    A recalculation of the roadmap estimate (train-native item 11), not a measurement and not an independent oracle:
    the shapes are typed in here, the probe decides which matmuls run. Qwen3-0.6B: C=1024, C_ff=3072, 16 q and 8 kv
    heads of 128; Qwen3-8B: C=4096, C_ff=12288, 32 q and 8 kv heads of 128 (Hugging Face configs). The roadmap quotes
    3.15M and 50.3M for the base down GEMM. With LoRA on down_proj (rank r) the replay also drops x A (C_ff x r) and
    (x A) B (r x C). The share of the step (-5.2% / -8.1% FLOPs) is the roadmap's estimate and is measured on the card.
    """
    ops, _, _ = run(probe)
    for C, C_ff, hq, hkv, base_roadmap in ((1024, 3072, 16, 8, 3.15e6), (4096, 12288, 32, 8, 50.3e6)):
        d = 128
        # The four matmuls of the modelled block in graph order: qkv, o-proj, gate_up, down.
        macs = [C * (hq + 2 * hkv) * d, hq * d * C, C * 2 * C_ff, C_ff * C]
        for L in (0, 1):
            matmul_live = [live for t, live in ops[L] if t == "Matmul"]
            assert len(matmul_live) == len(macs)
            skipped = sum(m for m, live in zip(macs, matmul_live) if not live)
            assert skipped == C_ff * C
            assert abs(skipped - base_roadmap) / base_roadmap < 0.005
            r = 16
            assert skipped + C_ff * r + r * C == C_ff * (C + r) + r * C  # with LoRA-down at rank 16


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


def test_the_replay_loop_uses_the_mask():
    text = REPLAY.read_text(encoding="utf-8")
    assert '#include "surogate_fork/replay_live_mask.h"' in text
    mask = body(REPLAY, r"const std::vector<char>& fork_replay_live_mask\(")
    for line in ("if (op.type != CompiledOpType::Matmul && op.type != CompiledOpType::MatmulBias && "
                 "op.type != CompiledOpType::View) { return false; }",
                 "if (idx >= tg.start_op_idx && idx <= tg.end_op_idx) return false;",
                 "return s != TensorSlot::Mapped && s != TensorSlot::Saved && s != TensorSlot::Parameter;"):
        assert line in mask, line
    replay = body(REPLAY, r"void CompiledExecutor::replay_layer_forward\(")
    # Without FP8 delayed scaling the mask is used whenever T31 is on (T131 adds the delayed-scaling branch).
    assert ("if (surogate_fork::replay_live_mask::active(mRunState.has_fp8_delayed_scaling())) { "
            "if (!mRunState.has_fp8_delayed_scaling()) { "
            "fork_live = &fork_replay_live_mask(fwd_graph, saved_graph, mSaveList, layer_idx); }") in replay
    # The skip comes after the loss-op skip and before the tile-group dispatch and the op call.
    skip = replay.index("if (fork_live && idx - start < fork_live->size() && !(*fork_live)[idx - start]) {")
    assert replay.index("op.type == CompiledOpType::FusedLMHeadLoss") < skip < replay.index(
        "auto tg_it = replay_tile_groups.find(idx);") < replay.index("op.fn(*this, op, static_cast<const void*>(hook));")
    # saved_graph is the backward graph: replay runs from the backward and swaps the graphs.
    assert "const CompiledGraph* saved_graph = mCurrentGraph;" in replay
    assert replay.index("const CompiledGraph* saved_graph = mCurrentGraph;") < replay.index("mCurrentGraph = &fwd_graph;")


def test_the_fp8_flag_mirror_matches_dispatch_matmul():
    replay = body(REPLAY, r"void CompiledExecutor::replay_layer_forward\(")
    assert ("if (op.type != CompiledOpType::View && op.attrs.allow_quant && op.attrs.matmul_op.has_value() && mRecipe && "
            "mRecipe->uses_fp8_forward() && !(op.inputs.size() > 1 && is_mlp_gate_weight(op.inputs[1].name))) {") in replay
    assert "mRunState.consume_fp8_buffer_ready(flag);" in replay
    # dispatch_matmul consumes the flag on this path and keeps it for a gate projection.
    matmul = body(MATMUL, r"void CompiledExecutor::dispatch_matmul\(")
    assert "if (op.attrs.allow_quant && op.attrs.matmul_op.has_value()) {" in matmul
    assert "if (is_gate_projection && mRunState.is_fp8_buffer_ready(ready_flag)) {" in matmul
    assert "} else if (mRunState.consume_fp8_buffer_ready(ready_flag)) {" in matmul
