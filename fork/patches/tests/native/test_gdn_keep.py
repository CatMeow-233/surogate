"""Ledger topic T133 (SUROGATE_FORK_GDN_KEEP: the gated delta rule's o, H and VNew kept from the training forward),
without a GPU.

1. The switch and its margin: accepted values, refused values (the probe compiles the real header).
2. The slot layout at Qwen3.5-0.8B shapes, against a float64 count of the bytes; its chunk capacity covers T102's
   NT_cap for any document count up to the graph cap and grows past it.
3. The route table against a Python oracle.
4. The Keeper in the executor's real call order (gdn_keep_probe.cpp drives the header's class): eager training steps
   record, restore and take the kept backward; evaluations, forwards without record and CUDA graph captures follow
   T117's rules, and a model of the captured graphs (decisions fixed at capture, no host code at replay) never reads
   a block the latest training forward did not write, over random orders of steps.
5. The hooks sit where the dispatch needs them (upstream gated_delta_rule.cpp, graph_executor.cpp, compiled_ops.h,
   T102's executor), and the Python side turns the switch off where T117's is turned off.

The bit equality of the kept backward with the recomputing one is in test_gdn_varlen.py (the Triton interpreter runs
plan_backward(kept_h) on the forward's H and VNew with every other buffer poisoned). Speed and memory on the card:
fork/card/experiments.toml (T133-*).
"""

import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
PROBE_SRC = REPO / "fork/native/tests/host/gdn_keep_probe.cpp"
MIB = 1 << 20


def read(rel):
    return (REPO / rel).read_text()


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("no C++ compiler")
    out = tmp_path_factory.mktemp("gdn_keep") / "gdn_keep_probe"
    subprocess.run(
        [cxx, "-std=c++20", "-O1", "-Wall", "-Wextra", "-Werror", f"-I{REPO / 'fork/native/include'}", str(PROBE_SRC),
         "-o", str(out)],
        check=True,
    )
    return out


def run(probe, *args, env=None):
    e = dict(os.environ)
    e.pop("SUROGATE_OUTER_CAPTURE_MAX_DOCS", None)
    e.update(env or {})
    return json.loads(subprocess.run([str(probe), *map(str, args)], capture_output=True, text=True, env=e,
                                     check=True).stdout)


# ------------------------------------------------------------------------------------------- 1. switch


@pytest.mark.parametrize("value, on", [("-", False), ("", False), ("0", False), ("off", False), ("1", True),
                                       ("on", True)])
def test_switch_values(probe, value, on):
    assert run(probe, "switch", value, "-") == {"on": on, "margin_mib": -1}


@pytest.mark.parametrize("value", ["yes", "2", "ON", " 1", "true"])
def test_wrong_switch_values_are_refused(probe, value):
    err = run(probe, "switch", value, "-")["error"]
    assert "SUROGATE_FORK_GDN_KEEP" in err and "fork ledger T133" in err


def test_margin_values(probe):
    assert run(probe, "switch", "1", "4096")["margin_mib"] == 4096
    assert run(probe, "switch", "1", "0")["margin_mib"] == 0
    for bad in ("4G", "-1", "1.5", "x"):
        assert "SUROGATE_FORK_GDN_KEEP_MARGIN_MIB" in run(probe, "switch", "1", bad)["error"]


def test_the_switch_is_validated_when_the_executor_is_built():
    src = read("csrc/src/runtime/executor/graph_executor.cpp")
    body = src[src.index("void GraphExecutor::init_compiled_execution() {"):]
    first = body.split("\n")[1:3]
    assert "replay_live_mask::validate_switches();" in first[0]
    assert first[1].strip().startswith("surogate_fork::gdn_keep::validate_switches();  // fork ledger T133")
    assert '#include "surogate_fork/gdn_keep.h"  // fork ledger T133' in src
    header = read("fork/native/include/surogate_fork/gdn_keep.h")
    assert "inline void validate_switches() {\n    (void)switches();\n}" in header


# ------------------------------------------------------------------------------------------- 2. layout


def test_slot_layout_qwen35_0_8b(probe):
    # Qwen3.5-0.8B: 16 value heads, K = V = 128; one 32k row with at most 64 documents (the graph cap).
    T, H, K, V = 32768, 16, 128, 128
    cap = T // 64 + 64 - 1  # T102's NT_cap at 64 documents: ceil(T/64) + N - 1
    want = {"o": T * H * V * 2, "ht": H * K * V * 4, "h": cap * H * K * V * 2, "vnew": T * H * V * 2}
    for n in (1, 33, 64):
        got = run(probe, "layout", 1, T, H, K, V, n, 1)
        assert {k: got[k] for k in want} == want and got["slot_chunk_cap"] == cap
        assert got["stack_h_elems"] * 2 <= got["h"]  # the plan's H (NT_cap of this N) fits the slot's
    assert want["o"] == 128 * MIB and want["h"] == 287.5 * MIB and want["vnew"] == 128 * MIB
    total = run(probe, "layout", 1, T, H, K, V, 33, 1)["total"]
    assert total == sum(want.values())  # every part is a multiple of 256 B here
    assert abs(18 * total / (1 << 30) - 9.57) < 0.01  # 18 GDN layers: 9.57 GiB
    # recompute off: no replay, o is not kept
    off = run(probe, "layout", 1, T, H, K, V, 33, 0)
    assert off["o"] == 0 and off["total"] == total - want["o"]
    # more documents than the cap: the slot grows with the plan's capacity, the count rounded up to a power of two
    # (the cap train_step_graphed raises itself to)
    big = run(probe, "layout", 1, T, H, K, V, 100, 1)
    assert big["nt_cap"] == T // 64 + 99 and big["slot_chunk_cap"] == T // 64 + 127
    for n in range(65, 300, 7):
        got = run(probe, "layout", 1, T, H, K, V, n, 1)
        assert got["slot_chunk_cap"] == T // 64 + (1 << (n - 1).bit_length()) - 1 and got["stack_h_elems"] * 2 <= got["h"]
    # the cap follows SUROGATE_OUTER_CAPTURE_MAX_DOCS as T102's stack bound does
    raised = run(probe, "layout", 1, T, H, K, V, 33, 1, env={"SUROGATE_OUTER_CAPTURE_MAX_DOCS": "256"})
    assert raised["slot_chunk_cap"] == T // 64 + 255 and raised["bound_documents"] == 256


def test_slot_bytes_is_the_layout_t130_reserves(probe):
    T, H, K, V = 32768, 16, 128, 128
    for n, recompute in ((1, 1), (33, 1), (64, 0), (100, 1), (300, 0)):
        got = run(probe, "slot_bytes", 1, T, H, K, V, n, recompute)["slot_bytes"]
        assert got == run(probe, "layout", 1, T, H, K, V, n, recompute)["total"] > 0
    # no documents, or a geometry T102 refuses (N x H above the grid's 65535): nothing is kept, nothing reserved
    assert run(probe, "slot_bytes", 1, T, H, K, V, 0, 1)["slot_bytes"] == 0
    assert run(probe, "slot_bytes", 1, T, H, K, V, 5000, 1)["slot_bytes"] == 0


def test_layout_offsets_are_aligned_and_disjoint(probe):
    rng = random.Random(3)
    for _ in range(200):
        B, T, H = rng.randint(1, 4), rng.choice([1, 63, 64, 65, 1000, 4096]), rng.choice([1, 2, 16])
        K, V, N = rng.choice([64, 128]), rng.choice([32, 64, 128]), rng.randint(1, 80)
        got = run(probe, "layout", B, T, H, K, V, N, rng.randint(0, 1))
        assert got["ht_off"] >= got["o"] and got["h_off"] >= got["ht_off"] + got["ht"]
        assert got["vnew_off"] >= got["h_off"] + got["h"] and got["total"] >= got["vnew_off"] + got["vnew"]
        for k in ("ht_off", "h_off", "vnew_off", "total"):
            assert got[k] % 256 == 0
        assert got["stack_h_elems"] * 2 <= got["h"]


# ------------------------------------------------------------------------------------------- 3. route


def oracle_route(on, varlen, lora, recompute, replay, training, backward):
    if not (on and varlen and lora):
        return 0
    if backward:
        return 0 if replay else 3
    if replay:
        return 2 if recompute else 0
    return 1 if training else 0


def test_route_table(probe):
    for m, r in run(probe, "routes"):
        bits = [bool(m >> i & 1) for i in range(7)]
        assert r == oracle_route(*bits), (m, bits, r)


# ------------------------------------------------------------------------------------------- 4. call sequences


class Keeper:
    """The probe's Keeper, one command at a time."""

    def __init__(self, probe, grants, budget=None):
        args = [str(probe), "keeper", str(grants)] + ([] if budget is None else [str(budget)])
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def ask(self, *words):
        self.p.stdin.write(" ".join(map(str, words)) + "\n")
        self.p.stdin.flush()
        return self.p.stdout.readline().strip()

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=10)


TOTAL = 1000  # slot bytes (one geometry)


class Executor:
    """The executor's order of calls per micro-step (recompute on), and a model of the device and of captured graphs:
    a capture runs the host code once (its decisions are what the graph does at every replay); a replay runs no host
    code. A block's content is the micro-step whose training forward wrote it last."""

    def __init__(self, probe, layers, grants, recompute=True):
        self.k = Keeper(probe, grants)
        self.layers, self.recompute = layers, recompute
        self.content = {}  # block id -> micro-step that wrote it
        self.step = 0
        self.graph = None  # the latest captured training step: list of (op, layer, block)
        self.restored = self.kept_backward = self.stale = 0

    def begin(self, L, replay, training, evaluation, cap):
        return int(self.k.ask("begin", L, int(replay), int(training), int(evaluation), int(cap), int(self.recompute),
                              1))

    def forward(self, cap, ops, declined=()):
        for L in range(self.layers):
            # Record, but T102's plan declines this call (gdn_varlen.h decide: the temporaries exceed the free stack)
            # and upstream's loops run: neither record_slot nor record_done is called
            if self.begin(L, False, True, False, cap) == 1 and L not in declined:
                block = int(self.k.ask("record", L, TOTAL, int(cap)))
                if block >= 0:
                    ops.append(("write", L, block))
                    self.k.ask("done", L, TOTAL, 7)

    def backward(self, cap, ops):
        for L in reversed(range(self.layers)):
            if self.recompute and self.begin(L, True, True, False, cap) == 2:
                block = int(self.k.ask("lookup", L, TOTAL, 7, int(cap)))
                if block >= 0:
                    ops.append(("restore", L, block))
            block = int(self.k.ask("lookup", L, TOTAL, 7, int(cap)))
            if block >= 0:
                ops.append(("kept_backward", L, block))

    def apply(self, ops):
        self.step += 1
        for op, L, block in ops:
            if op == "write":
                self.content[block] = self.step
            else:
                self.restored += op == "restore"
                self.kept_backward += op == "kept_backward"
                self.stale += self.content.get(block) != self.step

    def train(self, captured=False, declined=()):
        ops = []
        self.forward(captured, ops, declined)
        self.backward(captured, ops)
        if captured:
            self.graph = ops
        self.apply(ops)

    def replay_graph(self):
        if self.graph is not None:
            self.apply(self.graph)

    def other_forward(self, evaluation, cap):
        for L in range(self.layers):
            self.begin(L, False, False, evaluation, cap)

    def poisoned(self):
        return int(self.k.ask("poisoned"))


def test_eager_steps_restore_every_layer_and_take_the_kept_backward(probe):
    ex = Executor(probe, layers=18, grants=100)
    for _ in range(3):
        ex.train()
    assert ex.restored == ex.kept_backward == 3 * 18 and ex.stale == 0
    ex.other_forward(evaluation=True, cap=False)  # an evaluation invalidates, the next training forward records again
    ex.train()
    assert ex.restored == ex.kept_backward == 4 * 18 and ex.stale == 0 and ex.poisoned() == 0
    ex.k.close()


def test_recompute_off_keeps_only_the_backward_half(probe):
    ex = Executor(probe, layers=4, grants=100, recompute=False)
    ex.train()
    ex.train()
    assert ex.restored == 0 and ex.kept_backward == 8 and ex.stale == 0
    ex.k.close()


def test_the_margin_keeps_the_first_layers_and_never_retries(probe):
    ex = Executor(probe, layers=6, grants=4)
    ex.train()
    ex.train()
    assert ex.kept_backward == 2 * 4 and ex.stale == 0
    ex.k.close()


def test_a_capture_without_slots_poisons_every_layer(probe):
    # SUROGATE_DSL_GRAPH_SKIP_WARMUP=1 with the full-step graph: the first training forward is a capture.
    ex = Executor(probe, layers=5, grants=100)
    ex.train(captured=True)
    for _ in range(3):
        ex.replay_graph()
    ex.train()
    assert ex.poisoned() == 5 and ex.restored == ex.kept_backward == 0 and ex.stale == 0
    ex.k.close()


def test_warmup_then_full_step_capture_keeps_every_layer(probe):
    # train_step_graphed: one eager warmup step (it allocates the slots), then the captured step and its replays;
    # an evaluation between them only invalidates on the host.
    ex = Executor(probe, layers=5, grants=100)
    ex.train()
    ex.other_forward(evaluation=True, cap=False)
    ex.train(captured=True)
    for _ in range(4):
        ex.replay_graph()
        ex.other_forward(evaluation=True, cap=True)
    assert ex.poisoned() == 0 and ex.stale == 0 and ex.kept_backward == 6 * 5 and ex.restored == 6 * 5
    ex.k.close()


def test_a_record_t102_declines_leaves_no_record_behind(probe):
    # fork_gdn_keep_restore answers Record before T102 decides; when T102 then runs upstream's loops, the slot still
    # holds the previous micro-step with the same key (B, T, H, K, V, N carry no cu_seqlens): forward_begin's
    # invalidate is what keeps the replay and the backward from reading it.
    ex = Executor(probe, layers=4, grants=100)
    ex.train()
    assert ex.restored == ex.kept_backward == 4
    ex.train(declined={1, 3})
    assert ex.stale == 0 and ex.restored == ex.kept_backward == 4 + 2
    ex.train()
    assert ex.stale == 0 and ex.restored == ex.kept_backward == 4 + 2 + 4
    ex.train(captured=True, declined={0})
    ex.replay_graph()
    assert ex.stale == 0
    ex.k.close()


def test_rising_document_counts_above_the_cap_free_the_old_block_and_stay_kept(probe):
    # The eager split-attention forward passes the exact document count of every micro-step. Qwen3.5-0.8B, one 32k
    # row, 18 GDN layers, 20 GiB above the margin, counts past the default cap of 64 that rise and fall again.
    T, H, K, V, layers = 32768, 16, 128, 128, 18
    counts = [90, 100, 120, 140, 160, 180, 200, 150, 120, 90, 33]
    totals = {n: run(probe, "layout", 1, T, H, K, V, n, 1)["total"] for n in counts}
    k = Keeper(probe, grants=10**6, budget=20 << 30)
    biggest = 0
    for n in counts:
        biggest = max(biggest, totals[n])
        for L in range(layers):
            assert k.ask("begin", L, 0, 1, 0, 0, 1, 1) == "1"
            assert int(k.ask("record", L, totals[n], 0)) >= 0, (n, L)
            k.ask("done", L, totals[n], n)
        for L in reversed(range(layers)):
            assert int(k.ask("lookup", L, totals[n], n, 0)) >= 0, (n, L)
        live = json.loads(k.ask("live"))
        assert live["live_blocks"] == layers and live["live_bytes"] == layers * biggest, (n, live)
        assert live["retired"] == 0
    # two sizes (128 and 256 documents): every layer allocates twice and frees once
    live = json.loads(k.ask("live"))
    assert live["allocs"] == 2 * layers and live["freed"] == 1 * layers
    assert abs(layers * biggest / (1 << 30) - 18 * (128 + 1 + (512 + 255) * 0.5 + 128) / 1024) < 1e-9
    k.close()


def test_eager_warmup_above_the_cap_then_capture_at_the_raised_cap_stays_kept(probe):
    # train_step_graphed without SUROGATE_OUTER_CAPTURE_MAX_DOCS: the eager warmup passes each micro-step's exact
    # document count n, then the capture pads to the raised cap round_up_pow2(n) (py_train.cpp's auto-raise and
    # capture_doc_cap). The warmup's slot must already hold the capture's geometry, which cannot allocate.
    T, H, K, V, layers = 32768, 16, 128, 128, 4
    for n in (65, 100, 130, 150, 192, 200, 260, 300, 448, 500):
        cap = 1 << (n - 1).bit_length()
        eager = run(probe, "layout", 1, T, H, K, V, n, 1)["total"]
        captured = run(probe, "layout", 1, T, H, K, V, cap, 1)["total"]
        assert eager == captured, (n, cap)
        k = Keeper(probe, grants=10**6, budget=40 << 30)
        for total, N, capturing in ((eager, n, 0), (captured, cap, 1)):
            for L in range(layers):
                assert k.ask("begin", L, 0, 1, 0, capturing, 1, 1) == "1"
                assert int(k.ask("record", L, total, capturing)) >= 0, (n, L, capturing)
                k.ask("done", L, total, N)
            for L in reversed(range(layers)):
                assert int(k.ask("lookup", L, total, N, capturing)) >= 0, (n, L, capturing)
        assert k.ask("poisoned") == "0" and json.loads(k.ask("live"))["allocs"] == layers, n
        k.close()


def test_random_orders_never_read_a_stale_block(probe):
    rng = random.Random(133)
    for trial in range(150):
        ex = Executor(probe, layers=3, grants=rng.choice([0, 2, 3, 100]), recompute=rng.random() < 0.8)
        for _ in range(12):
            r = rng.random()
            if r < 0.3:
                ex.train()
            elif r < 0.35:
                ex.train(declined={L for L in range(3) if rng.random() < 0.5})
            elif r < 0.5:
                ex.train(captured=True)
            elif r < 0.7:
                ex.replay_graph()
            elif r < 0.8:
                ex.other_forward(evaluation=True, cap=rng.random() < 0.5)
            else:  # a forward without record a backward can follow (the DPO reference forward)
                ex.other_forward(evaluation=False, cap=rng.random() < 0.5)
        assert ex.stale == 0, trial
        ex.k.close()


# ------------------------------------------------------------------------------------------- 5. hooks


def test_forward_restore_hook_sits_before_the_l2_norm():
    src = read("csrc/src/runtime/ops/gated_delta_rule.cpp")
    fwd = src[src.index("void CompiledExecutor::dispatch_gated_delta_rule_common("):
              src.index("void CompiledExecutor::dispatch_chunk_gated_delta_rule(const CompiledOp& op)")]
    hook = fwd.index("    // fork ledger T133: the replay copies back the kept o and final state and runs no GDN kernel\n"
                     "    if (fork_gdn_keep_restore(op_layer_idx(op), initial_state != nullptr, out_val, state_val)) {\n"
                     "        if (!op.outputs.empty() && !op.outputs[0].name.empty()) store_tensor(op.outputs[0], *out_ptr);\n"
                     "        if (op.outputs.size() > 1 && !op.outputs[1].name.empty()) store_tensor(op.outputs[1], *final_state_ptr);\n"
                     "        return;\n    }\n")
    assert fwd.index("Tensor* final_state_ptr = &state_val;") < hook < fwd.index("const bool use_l2norm")
    assert hook < fwd.index("decode_delta_rule(") < fwd.index("fork_gdn_varlen_forward(")
    assert src.count("fork_gdn_keep_restore(") == 1


def test_backward_layer_hook_sits_before_t102s_call():
    src = read("csrc/src/runtime/ops/gated_delta_rule.cpp")
    line = "    fork_gdn_keep_backward_layer(op_layer_idx(op));  // fork ledger T133"
    i = src.index(line)
    rest = src[i:].split("\n")
    assert rest[1].startswith("    // fork T102:") and rest[2].startswith("    const bool fork_varlen =")
    assert src.count("fork_gdn_keep_backward_layer(") == 1


def test_t102_executor_binds_the_slot_and_runs_the_kept_plan():
    src = read("fork/native/src/gdn_varlen.cpp")
    fwd = src[src.index("bool CompiledExecutor::fork_gdn_varlen_forward("):
              src.index("bool CompiledExecutor::fork_gdn_varlen_backward(")]
    bwd = src[src.index("bool CompiledExecutor::fork_gdn_varlen_backward("):]
    # the temporaries are allocated as before (the stack layout is the switch-off one), then H/VNew rebound
    assert fwd.index("for (gv::Buf b : gv::temporaries(false))") < fwd.index("fork_gdn_keep_record_slot(geo)")
    assert fwd.index("bind(gv::Buf::H, kept + l.h_off()), bind(gv::Buf::VNew, kept + l.vnew_off());") < \
        fwd.index("mForkGdnVarlen->run(gv::plan_forward(geo, scale)") < \
        fwd.index("fork_gdn_keep_record_done(kept, out, final_state, geo);")
    assert bwd.index("for (gv::Buf b : gv::temporaries(true))") < bwd.index("fork_gdn_keep_backward_slot(geo)")
    assert "gv::plan_backward(geo, scale, kept != nullptr)" in bwd
    assert "temporaries(false)" in fwd and "temporaries(bool backward)" in read(
        "fork/native/include/surogate_fork/gdn_varlen.h")


def test_declarations_and_build_wiring():
    h = read("csrc/src/runtime/executor/compiled_ops.h")
    assert "namespace surogate_fork::gdn_keep {  // fork ledger T133" in h
    for decl in ("std::shared_ptr<surogate_fork::gdn_keep::Store> mForkGdnKeep;",
                 "int mForkGdnKeepRecordLayer = -1, mForkGdnKeepBackLayer = -1;",
                 "bool fork_gdn_keep_restore(int layer_idx, bool initial_state, const Tensor& out, const Tensor& final_state);",
                 "void fork_gdn_keep_backward_layer(int layer_idx) { mForkGdnKeepBackLayer = layer_idx; }",
                 "std::byte* fork_gdn_keep_record_slot(const surogate_fork::gdn_varlen::Geometry& geo);",
                 "const std::byte* fork_gdn_keep_backward_slot(const surogate_fork::gdn_varlen::Geometry& geo);"):
        assert decl in h, decl
    assert '"${SUROGATE_FORK_NATIVE_DIR}/src/gdn_keep_dispatch.cpp")   # T133' in read("fork/native/cmake/fork_native.cmake")


def test_the_training_forward_is_t117s_reading():
    src = read("fork/native/src/gdn_keep_dispatch.cpp")
    assert re.search(r"ka::is_training_forward\(mExecutionRequest->mode == ExecutionMode::Forward,\s*"
                     r"mExecutionRequest->disable_forward_saves,\s*"
                     r"mExecutionRequest->reduce_loss_on_completion, true, mLoRARunState != nullptr\)", src)
    assert "if (mLoRAConfig == nullptr) {" in src and "[fork T133] keep GDN: off in this run: no LoRA" in src
    # T102's own conditions, so the route is Off exactly where T102's plan does not run
    for cond in ("gv::enabled()", "mCuSeqlensGpu != nullptr", "mNumDocs > 0", "!sequence_chunk_active()",
                 "!initial_state", "!mOptions.MoeRolloutParity", "!decoding"):
        assert cond in src, cond


def test_the_dispatch_frees_the_too_small_block_and_logs_kept_once_per_layer():
    src = read("fork/native/src/gdn_keep_dispatch.cpp")
    body = src[src.index("std::byte* CompiledExecutor::fork_gdn_keep_record_slot("):
               src.index("void CompiledExecutor::fork_gdn_keep_record_done(")]
    assert "CUDA_CHECK(cudaFree(old));" in body and "store.bytes -= had;" in body
    assert "store.keeper.record_slot(layer_idx, l.total(), capturing(mRunState.MainStream), alloc, release)" in body
    grown, kept = body.index("slot grown for %d documents"), body.index("layer %d kept, %zu MiB")
    assert body.index("if (released) {") < grown < kept  # a regrowth never prints the line gdn_kept counts
    book = read("fork/native/include/surogate_fork/keep_attention.h")
    rel = book[book.index("void* release_too_small("):book.index("void mark_recorded(")]
    assert "s.captured || s.poisoned || s.refused" in rel and "capturing" in rel.split("\n")[1]


def test_the_wt_cache_is_primed_before_a_forward_that_may_allocate_slots():
    src = read("csrc/src/runtime/executor/graph_executor.cpp")
    hunk = ("            // fork T117: kept attention slots fill free memory down to their margin during this forward\n"
            "            // (fork ledger T133: so do the kept GDN slots)\n"
            "            if (surogate_fork::keep_attention::may_keep(T, recompute_active) ||\n"
            "                surogate_fork::gdn_keep::may_keep(save_forward, mLoRAConfig != nullptr))\n"
            "                prime_fp8_weight_cache_transposed({});\n")
    assert src.count(hunk) == 2
    assert "surogate_fork::keep_attention::may_keep(T, recompute_active)) prime_fp8" not in src
    header = read("fork/native/include/surogate_fork/gdn_keep.h")
    assert ("inline bool may_keep(bool save_forward, bool lora) {\n"
            "    return save_forward && lora && enabled() && gdn_varlen::enabled();\n}") in header


# ------------------------------------------------------------------------------------------- Python side


LOG = logging.getLogger("t133")


def test_colocate_turns_it_off_on_both_paths(caplog):
    from surogate._fork import keep_attention as kc

    for execution, memory in (("serve", "the KV memory the sleeping SharedServer released"),
                              ("training", "the decode pages every training phase frees")):
        for value in ("1", "on"):
            env = {"SUROGATE_FORK_GDN_KEEP": value, "OTHER": "1"}
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="t133"):
                assert kc.disable_under_sleeping_server(execution, LOG, env)
            assert env == {"OTHER": "1"}
            assert (f"[fork T133] SUROGATE_FORK_GDN_KEEP={value} is turned off for native co-located GRPO on the "
                    f"{execution} path: its GDN slots would be allocated in {memory}") in caplog.text
    for execution, env in (("training", {"SUROGATE_FORK_GDN_KEEP": "0"}), ("serve", {"SUROGATE_FORK_GDN_KEEP": "0"}),
                           ("serve", {"SUROGATE_FORK_GDN_KEEP": "yes"})):  # a wrong value is the native side's error
        before = dict(env)
        assert not kc.disable_under_sleeping_server(execution, LOG, env) and env == before
