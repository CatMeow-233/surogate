"""Ledger topics T102 and T103 (varlen chunked gated delta rule for packed documents, SUROGATE_GDN_VARLEN=1),
without a GPU.

1. The generator (surogate/_fork/gdn_varlen_kernels.py) still finds every upstream prologue it rewrites, and the
   generated kernels differ from upstream's only there.
2. Upstream's per-document loops (transcribed in gdn_varlen_oracle.py) and the fork's plan (printed from
   surogate_fork/gdn_varlen.h by fork/native/tests/host/gdn_varlen_plan.cpp, executed step by step) run on the same
   inputs in the Triton interpreter; every output of the forward and the backward op must be equal bit for bit, a
   second run of the plan (the recompute replay) must repeat them, a later layout replayed through the plan built
   for the first one (a CUDA graph's fixed document count) must match its own per-document run, and both must be
   within BF16 error of an FP64 autograd reference of the recurrence. Layouts cover 1-token documents, exact chunk
   multiples, documents that are not, empty documents in the middle and empty padded slots at the end.
3. The metadata kernel flags a layout the plan cannot run (more documents than the plan's count, a document crossing
   a row, a decreasing list, a chunk count past the capacity) instead of computing a wrong answer.
4. Launch counts and buffer sizes of the plan; the geometry's refusals. Ledger T133: the backward on the forward's
   H and VNew (plan_backward(kept_h), gdr_vl_fwd_h left out, every other buffer poisoned) equals the recomputing
   backward bit for bit in every case of (2), and its plan is the backward without exactly that launch.
5. (Needs only Triton's CUDA backend, no GPU.) Each varlen kernel compiled for sm_120 with its per-document kernel's
   configuration runs the same floating-point operations in the same LLVM IR order as the per-document kernel.

The interpreter evaluates BF16 through FP32 and accumulates dot products in NumPy's order, so (2) shows that the
two paths run the same operations on the same values, not what the tensor cores return; (5) ties the compiled
kernels to that. Speed is a GPU question: fork/card/experiments.toml (gdn-varlen).
"""

import ast
import collections
import hashlib
import json
import math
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
ORACLE = Path(__file__).with_name("gdn_varlen_oracle.py")
PLAN_SRC = REPO / "fork/native/tests/host/gdn_varlen_plan.cpp"
HEADER = REPO / "fork/native/include/surogate_fork/gdn_varlen.h"

pytest.importorskip("triton")
pytest.importorskip("torch")


@pytest.fixture(scope="module")
def plan_bin(tmp_path_factory):
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("no C++ compiler")
    out = tmp_path_factory.mktemp("gdn_varlen") / "gdn_varlen_plan"
    subprocess.run(
        [
            cxx,
            "-std=c++20",
            "-O1",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{REPO / 'fork/native/include'}",
            str(PLAN_SRC),
            "-o",
            str(out),
        ],
        check=True,
    )
    return out


def oracle(plan_bin, case, timeout=1200):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")
    proc = subprocess.run(
        [sys.executable, "-B", str(ORACLE), str(plan_bin), json.dumps(case)],
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def plan(plan_bin, *args):
    proc = subprocess.run([str(plan_bin), *map(str, args)], capture_output=True, text=True)
    return proc.returncode, json.loads(proc.stdout)


# ------------------------------------------------------------------------------------------- 1. generator


def test_generated_sources_differ_only_in_the_declared_prologues():
    import inspect

    from surogate._fork import gdn_varlen_kernels as gvk
    from surogate.kernels.triton import gated_delta_rule as gdr

    kernels = gvk.generate(gdr)
    for name, (base, subs) in gvk.VARLEN_SPECS.items():
        upstream = inspect.getsource(getattr(gdr, base).fn)
        src = kernels[name][1]
        # Undo the substitutions: the upstream body must come back exactly (decorator and name aside).
        back = src
        for old, new, _ in subs:
            back = back.replace(new, old)
        body = upstream[upstream.index("\ndef ") + 1 :] if not upstream.startswith("def ") else upstream
        assert back.split("(", 1)[1] == body.split("(", 1)[1], name
        assert "tl.program_id" in src and "cu_seqlens" in src


def test_generator_refuses_a_changed_upstream_prologue():
    from surogate._fork import gdn_varlen_kernels as gvk

    base = "def k(\n    x,\n    T,\n    H: tl.constexpr,\n):\n    i_t, i_bh = tl.program_id(0), tl.program_id(1)\n    pass\n"
    with pytest.raises(RuntimeError, match="no longer has the expected text"):
        gvk.varlen_source(base, "k_vl", [gvk._CHUNK_PARAMS, gvk._CHUNK_PROLOGUE])


def test_every_plan_kernel_has_a_manifest_and_a_source():
    from surogate._fork import gdn_varlen_kernels as gvk

    names = re.findall(r'"(gdr_vl_\w+)"', HEADER.read_text().split("kernel_names()")[1])
    assert sorted(names) == sorted(list(gvk.SOURCE_MANIFEST) + ["gdr_vl_metadata", "gdr_vl_indices"])
    for _, (gen, src_manifest) in gvk.SOURCE_MANIFEST.items():
        assert gen in gvk.VARLEN_SPECS and src_manifest.startswith("gdr_")


# ------------------------------------------------------------------------------------------- 2. bits

CASES = {
    # A 1-token document, a 63-token one, an exact chunk, then a row that is one two-chunk document; two padded
    # empty slots at the end (a graph's cap).
    "edges_pad": {"H": 2, "K": 64, "V": 64, "T": 128, "rows": [[1, 63, 64], [128]], "pad": 2},
    # Lengths that are not chunk multiples and an empty document in the middle of the list.
    "ragged_mid_empty": {
        "H": 2,
        "K": 64,
        "V": 64,
        "T": 256,
        "rows": [[65, 1, 190], [127, 129]],
        "mid_empty": [1],
        "seed": 3,
    },
    # K = 128 exercises the second 64-row block of the recurrences; BV 64 for fwd_h; one row of three documents.
    "k128": {
        "H": 1,
        "K": 128,
        "V": 64,
        "T": 192,
        "rows": [[70, 58, 64]],
        "tiles": {"BV_h": 64, "BK_bwd": 64},
        "seed": 5,
    },
    # The plan built for the first layout's document count, replayed with two other layouts (fewer documents,
    # padded), as a captured graph is.
    "replay": {
        "H": 2,
        "K": 64,
        "V": 64,
        "T": 128,
        "rows": [[10, 20, 30, 68], [64, 64]],
        "pad": 1,
        "seed": 7,
        "layouts": [{"rows": [[128], [100, 28]]}, {"rows": [[1, 1, 126], [127, 1]]}],
    },
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_varlen_plan_equals_per_document_bits(plan_bin, name):
    res = oracle(plan_bin, CASES[name])
    for i, row in enumerate(res["layouts"]):
        where = f"{name} layout {i}"
        assert row["status"] == [0, 0], where
        assert all(row["bit_equal"].values()), (where, row["bit_equal"])
        assert all(row["replay_equal"].values()), (where, row["replay_equal"])
        assert not any(row["nan"].values()), (where, row["nan"])
        # BF16 inputs and intermediates: a few percent of the norm at most (measured here: about 1%).
        for out, err in row["rel_err_fp64"].items():
            assert err < 0.05, (where, out, err)
        # One launch per stage, whatever the number of documents.
        assert row["launches"] == {"forward": 8, "backward": 12, "backward_kept": 11}, where
        # Ledger T133: the backward on the training forward's H and VNew (no gdr_vl_fwd_h, every other buffer
        # poisoned) gives the recomputing backward's bits.
        assert row["kept_equal"] and all(row["kept_equal"].values()), (where, row["kept_equal"])


# ------------------------------------------------------------------------------------------- 3. refusals


@pytest.mark.parametrize(
    "case,bit",
    [
        ({"cu": [0, 64, 128], "total": 128, "row": 128, "nt_cap": 3}, 0),
        ({"cu": [0, 64, 100], "total": 128, "row": 128, "nt_cap": 3}, 2),  # documents beyond the plan's count
        ({"cu": [0, 100, 256], "total": 256, "row": 128, "nt_cap": 5}, 8),  # crosses a row
        ({"cu": [0, 80, 60, 128], "total": 128, "row": 128, "nt_cap": 5}, 4),  # decreasing
        ({"cu": [1, 64, 128], "total": 128, "row": 128, "nt_cap": 3}, 1),
        ({"cu": [0, 1, 2, 3, 128], "total": 128, "row": 128, "nt_cap": 4}, 16),  # 5 chunks > cap 4
    ],
)
def test_metadata_status(plan_bin, case, bit):
    res = oracle(plan_bin, dict(case, metadata_only=True))
    assert res["status"] == bit or (bit and res["status"] & bit), res
    if bit == 0:
        assert res["offsets"] == [0, 1, 2]
        assert res["indices"] == [0, 0, 1, 0, -1, 0]


def test_metadata_blocks_and_many_documents(plan_bin):
    # More documents than one block of the prefix sum (BLOCK 256): 300 documents of 1-3 tokens and empty ones.
    rng = random.Random(11)
    lengths = [rng.choice([0, 1, 2, 3]) for _ in range(300)]
    total = sum(lengths)
    cu = [0]
    for n in lengths:
        cu.append(cu[-1] + n)
    cap = min(total, math.ceil(total / 64) + len(lengths) - 1)
    res = oracle(plan_bin, {"metadata_only": True, "cu": cu, "total": total, "row": total, "nt_cap": cap})
    assert res["status"] == 0
    want_off, want_idx, c = [0], [], 0
    for d, n in enumerate(lengths):
        want_idx += [x for i in range(math.ceil(n / 64)) for x in (d, i)]
        c += math.ceil(n / 64)
        want_off.append(c)
    want_idx += [x for i in range(cap - c) for x in (-1, i)]
    assert res["offsets"] == want_off and res["indices"] == want_idx


# ------------------------------------------------------------------------------------------- 4. plan shape


def test_launch_counts_and_buffers(plan_bin):
    # Qwen3.5-0.8B shapes: H=16 value heads, K=V=128; a 16-row x 1024-token micro-batch, cap 64 documents.
    rc, p = plan(plan_bin, 16, 1024, 16, 128, 128, 64, 32, 64, 32, 64, 0.0883883476)
    assert rc == 0
    launches = lambda d: sum(1 for s in p[d] if s["kind"] == "launch")  # noqa: E731
    assert launches("forward") == 8 and launches("backward") == 12
    assert p["NT_cap"] == 16 * 1024 // 64 + 63 and p["NK"] == 2
    # Upstream at the same layout launches 6 per document forward, 9 kernels + 3 stream ops per document backward.
    assert p["per_document_forward"] == 6 and p["per_document_backward_per_doc"] == 12
    b = p["buffers"]
    hkv = 16 * 128 * 128
    assert b["H"] == [p["NT_cap"] * hkv, 2] and b["DH"] == b["H"]
    assert b["DGNk"] == [2 * 16384 * 16, 4] and b["Indices"] == [2 * p["NT_cap"], 4] and b["Cu"] == [65, 4]
    # Every chunk grid spans NT_cap x H; the recurrences N x H; fwd_o (V/BV) x NT_cap x H.
    grids = {s["kernel"]: s["grid"] for s in p["forward"] + p["backward"] if s["kind"] == "launch"}
    assert grids["gdr_vl_kkt_fwd"] == [p["NT_cap"], 16, 1]
    assert grids["gdr_vl_fwd_h"] == [4, 64 * 16, 1] and grids["gdr_vl_bwd_dhu"] == [4, 64 * 16, 1]
    assert grids["gdr_vl_fwd_o"] == [2, p["NT_cap"], 16] and grids["gdr_vl_bwd_dqkwg"] == [2, p["NT_cap"], 16]
    assert grids["gdr_vl_indices"] == [65, 1, 1] and grids["gdr_vl_metadata"] == [1, 1, 1]


def test_kept_backward_is_the_backward_without_fwd_h(plan_bin):
    """Ledger T133: plan_backward(kept_h) is plan_backward with exactly the recomputed gdr_vl_fwd_h left out, at
    Qwen3.5-0.8B shapes; the forward's fwd_h launch writes H and VNew with the same kernel, grid and arguments the
    dropped launch has, except the final-state pointer and ht_row (the Ht store only, masked by K_ht in the kernel)."""
    rc, p = plan(plan_bin, 1, 32768, 16, 128, 128, 64, 32, 64, 32, 64, 0.0883883476)
    assert rc == 0
    full, kept = p["backward"], p["backward_kept"]
    fwd_h = [i for i, s in enumerate(full) if s["kernel"] == "gdr_vl_fwd_h"]
    assert len(fwd_h) == 1 and not any(s["kernel"] == "gdr_vl_fwd_h" for s in kept)
    assert kept == full[: fwd_h[0]] + full[fwd_h[0] + 1 :]
    (fwd,) = [s for s in p["forward"] if s["kernel"] == "gdr_vl_fwd_h"]
    dropped = full[fwd_h[0]]
    assert fwd["grid"] == dropped["grid"]
    differ = [i for i, (a, b) in enumerate(zip(fwd["args"], dropped["args"])) if a != b]
    assert differ == [7, 10], differ  # ht (Ht vs Scratch) and ht_row (T vs 0)
    assert fwd["args"][10] == ["i32", 32768] and dropped["args"][10] == ["i32", 0]
    # H and VNew are what the backward kernels after the prefix read; the kept plan writes neither.
    uses_h = [
        s["kernel"]
        for s in kept
        if s["kind"] == "launch" and any(a[:2] in (["ptr", "H"], ["ptr", "VNew"]) for a in s["args"])
    ]
    assert uses_h == ["gdr_vl_bwd_dqkwg"]


def test_capacity_bound_holds_for_random_layouts(plan_bin):
    rng = random.Random(5)
    for _ in range(2000):
        T, B = rng.choice([64, 100, 128, 1000, 4096]), rng.randint(1, 8)
        rows = []
        for _ in range(B):
            cuts = sorted(rng.sample(range(1, T), min(T - 1, rng.randint(0, 12)))) if T > 1 else []
            edges = [0] + cuts + [T]
            rows.append([edges[i + 1] - edges[i] for i in range(len(edges) - 1)])
        n = sum(len(r) for r in rows) + rng.randint(0, 5)
        chunks = sum(math.ceil(x / 64) for r in rows for x in r)
        cap = min(B * T, math.ceil(B * T / 64) + n - 1)
        assert chunks <= cap


def test_geometry_refusals(plan_bin):
    rc, p = plan(plan_bin, 512, 8192, 64, 128, 128, 64, 32, 64, 32, 64, 0.1)  # 4M tokens x 64 heads x 128
    assert rc == 1 and "32-bit" in p["error"]
    rc, p = plan(plan_bin, 1, 1024, 32, 128, 128, 4096, 32, 64, 32, 64, 0.1)  # 4096 docs x 32 heads > 65535
    assert rc == 1 and "grid" in p["error"]
    rc, p = plan(plan_bin, 1, 1024, 16, 512, 128, 4, 32, 64, 32, 64, 0.1)
    assert rc == 1 and "K > 256" in p["error"]


def route(plan_bin, B, T, H, N, backward, free, capturing, K=128, V=128):
    proc = subprocess.run(
        [str(plan_bin), "route", *map(str, (B, T, H, K, V, N, 32, 64, 32, 64, int(backward), free, int(capturing)))],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def test_refused_geometry_runs_upstream_eagerly_and_throws_in_capture(plan_bin):
    # 4096 one-token documents x 16 heads > 65535 grid rows: upstream's loop has no such limit, so an eager call
    # runs it; under a capture upstream would mix documents through the whole row, so the call throws.
    plenty = 1 << 40
    for backward in (False, True):
        r = route(plan_bin, 1, 8192, 16, 4096, backward, plenty, False)
        assert r["route"] == "upstream" and "grid" in r["reason"], r
        r = route(plan_bin, 1, 8192, 16, 4096, backward, plenty, True)
        assert r["route"] == "refuse" and "grid" in r["reason"], r
        assert route(plan_bin, 1, 8192, 16, 4095, backward, plenty, False)["route"] == "varlen"
        assert route(plan_bin, 1, 8192, 32, 2048, backward, plenty, True)["route"] == "refuse"


def test_temporaries_larger_than_the_free_stack_run_upstream_eagerly(plan_bin):
    _, p = plan(plan_bin, 2, 4096, 16, 128, 128, 33, 32, 64, 32, 64, 0.1)
    for backward, need in ((False, p["stack_forward"]), (True, p["stack_backward"])):
        assert route(plan_bin, 2, 4096, 16, 33, backward, need, False)["route"] == "varlen"
        r = route(plan_bin, 2, 4096, 16, 33, backward, need - 1, False)
        assert r["route"] == "upstream" and "MiB free" in r["reason"], r
        assert route(plan_bin, 2, 4096, 16, 33, backward, need - 1, True)["route"] == "refuse"
    assert p["stack_backward"] > p["stack_forward"]


def _aligned(n):
    return -(-n // 4096) * 4096


@pytest.mark.parametrize("B,T,H,N", [(2, 4096, 16, 64), (2, 4096, 16, 33), (1, 100, 4, 3), (8, 1000, 32, 128)])
def test_stack_bytes_match_the_buffers(plan_bin, B, T, H, N):
    _, p = plan(plan_bin, B, T, H, 128, 128, N, 32, 64, 32, 64, 0.1)
    b = p["buffers"]
    fwd = ["GCum", "A", "Ai", "W", "U", "H", "VNew", "H0", "Offsets", "Indices", "Status"]
    bwd = fwd + ["DH", "DV2", "DW", "DGWy", "DGNk", "DGOut", "DHt", "Scratch"]
    assert p["stack_forward"] == sum(_aligned(b[n][0] * b[n][1]) for n in fwd)
    assert p["stack_backward"] == sum(_aligned(b[n][0] * b[n][1]) for n in bwd)
    # Beyond upstream's bound (h and dh at B*ceil(T/64) slots, no metadata): the extra slots and the metadata.
    hkv = H * 128 * 128
    whole_row = _aligned(B * math.ceil(T / 64) * hkv * 2)
    extra = 2 * max(0, _aligned(p["NT_cap"] * hkv * 2) - whole_row)
    extra += sum(_aligned(b[n][0] * b[n][1]) for n in ("Offsets", "Indices", "Status"))
    assert p["stack_over_whole_row"] == extra


def test_stack_bound_plans_for_the_graph_document_cap(plan_bin):
    # 0.8B shapes at the default cap of 64: 63 extra slots of 512 KiB in each of h and dh (about 63 MiB) that
    # upstream's bound did not count, more than half its smallest 128 MiB safety margin.
    env = dict(os.environ)
    env.pop("SUROGATE_OUTER_CAPTURE_MAX_DOCS", None)
    args = [str(plan_bin), "2", "4096", "16", "128", "128", "64", "32", "64", "32", "64", "0.1"]
    out = subprocess.run(args, capture_output=True, text=True, env=env)
    p = json.loads(out.stdout)
    assert p["bound_documents"] == 64
    assert p["stack_over_whole_row"] == 2 * 63 * 512 * 1024 + 3 * 4096
    for value, want in (("128", 128), ("0", 64), ("junk", 64), ("100000", 64)):
        env["SUROGATE_OUTER_CAPTURE_MAX_DOCS"] = value
        out = subprocess.run([str(plan_bin), "1", "64", "1", "64", "64", "1", "32", "32", "32", "32", "0.1"],
                             capture_output=True, text=True, env=env)
        assert json.loads(out.stdout)["bound_documents"] == want, value
    op = (REPO / "csrc/src/runtime/ops/gated_delta_rule.cpp").read_text()
    bound = op[op.index("long cgr_backward_stack_bound(") : op.index('REGISTER_STACK_BOUND("chunk_gated_delta_rule_backward"')]
    assert "if (surogate_fork::gdn_varlen::enabled()) {" in bound
    assert "stack_bytes_over_whole_row(\n            B, T, Hv, K, V, surogate_fork::gdn_varlen::bound_documents());" in bound
    src = (REPO / "fork/native/src/gdn_varlen.cpp").read_text()
    assert "static_cast<long>(mRunState.Stack.unused_capacity())" in src
    assert src.count("for (gv::Buf b : gv::temporaries(") == 2


def test_switch_read_once_and_only_one(plan_bin):
    for value, want in (("1", True), ("0", False), ("true", False), (None, False)):
        env = dict(os.environ)
        env.pop("SUROGATE_GDN_VARLEN", None)
        if value is not None:
            env["SUROGATE_GDN_VARLEN"] = value
        out = subprocess.run(
            [str(plan_bin), "1", "64", "1", "64", "64", "1", "32", "32", "32", "32", "0.1"],
            capture_output=True,
            text=True,
            env=env,
        )
        assert json.loads(out.stdout)["enabled"] is want, value


# ------------------------------------------------------------------------------------------- 5. compiled kernels

_LL_FLOAT = re.compile(
    r"= (fmul|fadd|fsub|fdiv|fneg|fptrunc|fpext|fcmp \w+|call \w+ @llvm\.(?:nvvm|fma|exp|maxnum|minnum)"
    r"[\w.]*)"
)
_PTX_FLOAT = re.compile(r"^\s*(?:@%p\d+\s+)?((?:mma|fma|mul|add|sub|neg|ex2|cvt|max|min|div|rcp|sqrt|lg2)[\w.]*)", re.M)


def _ptx_float_ops(ptx):
    return [op for op in _PTX_FLOAT.findall(ptx) if any(t in op for t in ("f32", "f16", "bf16", "mma", "ex2"))]


# The 0.8B example's geometry (H=16, K=V=128) with one configuration each from upstream's autotuning lists.
_SM120 = [
    (
        "gdr_vl_cumsum",
        "chunk_local_cumsum_kernel",
        {"s": "*fp32", "o": "*fp32", "T": "i32"},
        {"H": 16, "BT": 64, "REVERSE": 1},
        2,
        2,
    ),
    (
        "gdr_vl_kkt_fwd",
        "chunk_scaled_dot_kkt_fwd_kernel",
        {"k": "*bf16", "g": "*fp32", "beta": "*bf16", "A": "*fp32", "T": "i32"},
        {"H": 16, "K": 128, "BT": 64, "BK": 64},
        4,
        3,
    ),
    (
        "gdr_vl_solve_tril",
        "solve_tril_64x64_kernel",
        {"A": "*fp32", "Ai": "*bf16", "T": "i32"},
        {"H": 16, "BT": 64, "USE_TMA": 0, "DOT_PRECISION": "ieee"},
        4,
        2,
    ),
    (
        "gdr_vl_wy_fwd",
        "recompute_w_u_fwd_kernel",
        {
            "k": "*bf16",
            "v": "*bf16",
            "beta": "*bf16",
            "w": "*bf16",
            "u": "*bf16",
            "A": "*bf16",
            "g": "*fp32",
            "T": "i32",
        },
        {"H": 16, "K": 128, "V": 128, "BT": 64, "BK": 64, "BV": 64},
        4,
        3,
    ),
    (
        "gdr_vl_fwd_h",
        "chunk_fwd_h_kernel",
        {
            "k": "*bf16",
            "v": "*bf16",
            "w": "*bf16",
            "v_new": "*bf16",
            "g": "*fp32",
            "h": "*bf16",
            "h0": "*bf16",
            "ht": "*fp32",
            "T": "i32",
        },
        {"H": 16, "K": 128, "V": 128, "BT": 64, "BV": 32},
        4,
        2,
    ),
    (
        "gdr_vl_fwd_o",
        "chunk_fwd_o_kernel",
        {
            "q": "*bf16",
            "k": "*bf16",
            "v": "*bf16",
            "h": "*bf16",
            "g": "*fp32",
            "o": "*bf16",
            "scale": "fp32",
            "T": "i32",
        },
        {"H": 16, "K": 128, "V": 128, "BT": 64, "BK": 64, "BV": 64},
        4,
        3,
    ),
    (
        "gdr_vl_bwd_dv_local",
        "chunk_bwd_dv_local_kernel",
        {"q": "*bf16", "k": "*bf16", "g": "*fp32", "do": "*bf16", "dv": "*bf16", "scale": "fp32", "T": "i32"},
        {"H": 16, "K": 128, "V": 128, "BT": 64, "BK": 64, "BV": 64},
        4,
        2,
    ),
    (
        "gdr_vl_bwd_dhu",
        "chunk_bwd_dhu_kernel",
        {
            "q": "*bf16",
            "k": "*bf16",
            "w": "*bf16",
            "g": "*fp32",
            "dht": "*fp32",
            "dh0": "*fp32",
            "do": "*bf16",
            "dh": "*bf16",
            "dv": "*bf16",
            "dv2": "*bf16",
            "scale": "fp32",
            "T": "i32",
        },
        {"H": 16, "K": 128, "V": 128, "BT": 64, "BV": 32},
        4,
        2,
    ),
    (
        "gdr_vl_bwd_dqkwg",
        "chunk_bwd_dqkwg_kernel",
        {
            "q": "*bf16",
            "k": "*bf16",
            "v": "*bf16",
            "g": "*fp32",
            "h": "*bf16",
            "do": "*bf16",
            "dh": "*bf16",
            "dq": "*bf16",
            "dk": "*bf16",
            "dw": "*bf16",
            "dv": "*bf16",
            "dg": "*fp32",
            "scale": "fp32",
            "B": "i32",
            "T": "i32",
        },
        {"H": 16, "K": 128, "V": 128, "BT": 64, "BK": 64, "BV": 64},
        4,
        2,
    ),
    (
        "gdr_vl_bwd_wy",
        "prepare_wy_repr_bwd_kernel",
        {
            "k": "*bf16",
            "v": "*bf16",
            "beta": "*bf16",
            "g": "*fp32",
            "A": "*bf16",
            "dw": "*bf16",
            "du": "*bf16",
            "dk": "*bf16",
            "dv": "*bf16",
            "db": "*bf16",
            "dg": "*fp32",
            "T": "i32",
        },
        {"H": 16, "K": 128, "V": 128, "BT": 64, "BK": 64, "BV": 64},
        4,
        2,
    ),
]


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") == "1", reason="needs Triton's compiler, not the interpreter")
@pytest.mark.parametrize("case", _SM120, ids=[c[0] for c in _SM120])
def test_sm120_float_operations_identical(case):
    """Compiles both kernels for sm_120 (no GPU needed): the FP operations of the LLVM IR, in order, and the multiset
    of FP instructions of the PTX must be equal. Upstream's sm_120 build uses the Blackwell safe_dot (an identity
    inline asm around tl.dot); the CPU import picks the plain one, so it is set here as the GPU import sets it."""
    import triton
    import triton.language as tl
    from triton.backends.nvidia.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    from surogate._fork import gdn_varlen_kernels as gvk
    from surogate.kernels.triton import gated_delta_rule as gdr

    @triton.jit
    def safe_dot_blackwell(a, b):
        return tl.inline_asm_elementwise(
            asm="mov.f32 $0, $1;", constraints="=r,r", args=[tl.dot(a, b)], dtype=tl.float32, is_pure=True, pack=1
        )

    saved = gdr.safe_dot
    gdr.safe_dot = safe_dot_blackwell
    try:
        name, base, sig, const, warps, stages = case
        fn = gvk.generate(gdr)[name][0]
        opts = {"num_warps": warps, "num_stages": stages}
        try:
            a = triton_compile(
                ASTSource(fn=getattr(gdr, base), signature=sig, constexprs=const),
                target=GPUTarget("cuda", 120, 32),
                options=opts,
            )
        except Exception as e:  # no ptxas for sm_120 in this Triton
            pytest.skip(f"Triton cannot compile for sm_120 here: {e}")
        b = triton_compile(
            ASTSource(
                fn=fn,
                signature=gvk.varlen_signature(sig, fn),
                constexprs={k: v for k, v in const.items() if k in fn.arg_names},
            ),
            target=GPUTarget("cuda", 120, 32),
            options=opts,
        )
    finally:
        gdr.safe_dot = saved
    assert _LL_FLOAT.findall(a.asm["llir"]) == _LL_FLOAT.findall(b.asm["llir"])
    assert collections.Counter(_ptx_float_ops(a.asm["ptx"])) == collections.Counter(_ptx_float_ops(b.asm["ptx"]))
    assert a.metadata.shared == b.metadata.shared


_PER_DOC_NAME = {
    "gdr_vl_kkt_fwd": "gdr_kkt_fwd",
    "gdr_vl_solve_tril": "gdr_solve_tril",
    "gdr_vl_wy_fwd": "gdr_wy_fwd",
    "gdr_vl_fwd_h": "gdr_fwd_h",
    "gdr_vl_fwd_o": "gdr_fwd_o",
    "gdr_vl_bwd_dv_local": "gdr_bwd_dv_local",
    "gdr_vl_bwd_dhu": "gdr_bwd_dhu",
    "gdr_vl_bwd_dqkwg": "gdr_bwd_dqkwg",
    "gdr_vl_bwd_wy": "gdr_bwd_wy",
}


@pytest.mark.skipif(os.environ.get("TRITON_INTERPRET") == "1", reason="needs Triton's compiler, not the interpreter")
def test_compile_from_per_document_manifests(tmp_path, plan_bin):
    """compile_gdn_varlen reads each per-document manifest (as compile_gated_delta_rule writes it after autotuning)
    and compiles the varlen kernel with the same constants, warps and stages; the manifest's parameters are the
    ones the plan passes, in its order."""
    from surogate._fork import gdn_varlen_kernels as gvk
    from surogate.kernels.compiler import compile_triton_kernel
    from surogate.kernels.triton import gated_delta_rule as gdr

    per_doc = {}
    try:
        for name, base, sig, const, warps, stages in _SM120:
            if name == "gdr_vl_cumsum":
                for direction, rev in (("fwd", 0), ("rev", 1)):
                    per_doc[f"gdr_cumsum_{direction}"] = compile_triton_kernel(
                        getattr(gdr, base),
                        sig,
                        dict(const, REVERSE=rev),
                        tmp_path / "doc",
                        f"gdr_cumsum_{direction}",
                        num_warps=warps,
                        num_stages=stages,
                        sm=120,
                    )
            else:
                per_doc[_PER_DOC_NAME[name]] = compile_triton_kernel(
                    getattr(gdr, base),
                    sig,
                    const,
                    tmp_path / "doc",
                    _PER_DOC_NAME[name],
                    num_warps=warps,
                    num_stages=stages,
                    sm=120,
                )
    except Exception as e:
        pytest.skip(f"Triton cannot compile for sm_120 here: {e}")
    out = gvk.compile_gdn_varlen(per_doc, tmp_path / "vl", sm=120)
    rc, p = plan(plan_bin, 16, 1024, 16, 128, 128, 64, 32, 64, 32, 64, 0.088)
    assert rc == 0
    args = {s["kernel"]: len(s["args"]) for s in p["forward"] + p["backward"] if s["kind"] == "launch"}
    assert sorted(out) == sorted(args)
    for name, path in out.items():
        meta = json.loads(Path(path).read_text())
        assert len(meta["signature"]) == args[name], name
        assert meta["sm"] == 120 and Path(path).with_suffix(".cubin").exists()
        if name in gvk.SOURCE_MANIFEST:
            src = json.loads(Path(per_doc[gvk.SOURCE_MANIFEST[name][1]]).read_text())
            assert (meta["num_warps"], meta["num_stages"]) == (src["num_warps"], src["num_stages"]), name
            for key, value in meta["constants"].items():
                assert src["constants"][key] == value, (name, key)
    md = json.loads(Path(out["gdr_vl_metadata"]).read_text())
    assert md["constants"]["TRAP"] == 1
    # The production metadata kernel stops the step on a bad layout: its PTX holds the trap.
    from triton.backends.nvidia.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    k = triton_compile(
        ASTSource(
            fn=gvk.generate(gdr)["gdr_vl_metadata"][0],
            signature={x: md["signature"][x] for x in md["signature"]},
            constexprs=md["constants"],
        ),
        target=GPUTarget("cuda", 120, 32),
        options={"num_warps": 4, "num_stages": 1},
    )
    assert "trap;" in k.asm["ptx"]


# ------------------------------------------------------------------------------------------- 6. hooks


def test_row_packing_keeps_graphs_only_with_switch_and_extension(monkeypatch):
    import types

    from surogate._fork import gdn_varlen
    from surogate.train import row_packing

    ir = json.dumps({"modules": [{"ops": [{"name": "chunk_gated_delta_rule"}]}]})
    monkeypatch.setattr(row_packing, "gated_delta_rule_in", lambda _ir: True)
    fake = types.ModuleType("surogate._surogate")
    monkeypatch.setitem(sys.modules, "surogate._surogate", fake)
    import surogate

    monkeypatch.setattr(surogate, "_surogate", fake, raising=False)
    monkeypatch.delenv("SUROGATE_GDN_VARLEN", raising=False)
    assert row_packing.cuda_graphs_for_gated_delta_rule(ir, use_cuda_graphs=True, packed=True)[0] is False
    monkeypatch.setenv("SUROGATE_GDN_VARLEN", "1")
    monkeypatch.setenv("SUROGATE_GDN_VARLEN_GRAPHS", "1")
    assert row_packing.cuda_graphs_for_gated_delta_rule(ir, use_cuda_graphs=True, packed=True)[0] is False  # old build
    fake.FORK_GDN_VARLEN = True
    monkeypatch.delenv("SUROGATE_GDN_VARLEN_GRAPHS")  # T102 alone keeps upstream's eager decision
    assert row_packing.cuda_graphs_for_gated_delta_rule(ir, use_cuda_graphs=True, packed=True)[0] is False
    monkeypatch.setenv("SUROGATE_GDN_VARLEN_GRAPHS", "1")
    keep, msg = row_packing.cuda_graphs_for_gated_delta_rule(ir, use_cuda_graphs=True, packed=True)
    assert keep is True and msg == gdn_varlen.GRAPHS_KEPT_MESSAGE
    assert row_packing.cuda_graphs_for_gated_delta_rule(ir, use_cuda_graphs=False, packed=True) == (False, None)
    keep, _ = row_packing.cuda_graphs_for_gated_delta_rule(ir, use_cuda_graphs=True, packed=False)
    assert keep is True
    monkeypatch.setenv("SUROGATE_GDN_VARLEN", "true")  # only "1" counts
    assert row_packing.cuda_graphs_for_gated_delta_rule(ir, use_cuda_graphs=True, packed=True)[0] is False


def test_compile_hook_is_inert_without_switch(monkeypatch):
    from surogate._fork import gdn_varlen

    monkeypatch.delenv("SUROGATE_GDN_VARLEN", raising=False)
    assert gdn_varlen.compile_if_enabled({}, 16, 128, 128, 120) == {}
    src = (REPO / "surogate/kernels/jit_compile.py").read_text()
    assert "compile_if_enabled(gdr_manifests, H, K, V, _detect_sm())" in src


def test_native_hooks_in_place():
    op = (REPO / "csrc/src/runtime/ops/gated_delta_rule.cpp").read_text()
    # Forward: before upstream's document branch; backward: ahead of the chain, which it heads.
    fwd = op.index("fork_gdn_varlen_forward(")
    assert fwd < op.index("const bool documents = mCuSeqlensGpu != nullptr && mCuSeqlensCpu != nullptr && mNumDocs")
    assert "const bool documents = !fork_varlen && mCuSeqlensGpu" in op
    assert (
        "if (fork_varlen) {\n        fill_zero(*d_initial, stream);\n    } else if (mOptions.MoeRolloutParity) {" in op
    )
    assert (
        "mForkGdnVarlen = surogate_fork::gdn_varlen::load_kernels(options.JitKernelManifests);"
        in (REPO / "csrc/src/runtime/executor/compiled_ops.cpp").read_text()
    )
    assert 'm.attr("FORK_GDN_VARLEN") = true;' in (REPO / "csrc/src/binding/binding.cpp").read_text()
    assert "src/gdn_varlen.cpp" in (REPO / "fork/native/cmake/fork_native.cmake").read_text()


def _region(text, start):
    assert text.count(start) == 1, f"gated_delta_rule.cpp: {start!r} is no longer one region"
    j = text.index("{", text.index(start) + len(start) - 1)
    depth = 0
    for k in range(j, len(text)):
        depth += text[k] == "{"
        depth -= text[k] == "}"
        if depth == 0:
            return text[j : k + 1]
    raise AssertionError(f"unbalanced braces after {start!r}")


def _code(text):
    return re.sub(r"\s+", " ", re.sub(r"//[^\n]*", "", text)).strip()


def upstream_digests(text):
    pinned = ast.literal_eval(re.search(r"^UPSTREAM_DIGESTS = (\{.*?\n\})", ORACLE.read_text(), re.S | re.M).group(1))
    return pinned, {k: hashlib.sha256(_code(_region(text, k)).encode()).hexdigest()[:16] for k in pinned}


def test_upstream_per_document_loops_are_the_transcribed_ones():
    pinned, now = upstream_digests((REPO / "csrc/src/runtime/ops/gated_delta_rule.cpp").read_text())
    assert len(pinned) == 4
    changed = [k for k in pinned if now[k] != pinned[k]]
    assert not changed, (
        f"upstream changed {changed} in csrc/src/runtime/ops/gated_delta_rule.cpp: the bit identity of T102 rests on "
        "per_document() in gdn_varlen_oracle.py and the plan in gdn_varlen.h matching that code; re-sync both "
        f"(fork/docs/sync.md, T102), then set UPSTREAM_DIGESTS to {now}"
    )


def test_upstream_pin_sees_a_changed_reduction_order():
    text = (REPO / "csrc/src/runtime/ops/gated_delta_rule.cpp").read_text()
    pinned, _ = upstream_digests(text)
    # The mutant of the review: dg_wy added to dg before the K-block partials instead of after them.
    backward = _region(text, "    } else if (per_document) {")
    lines = backward.split("\n")
    wy = next(i for i, line in enumerate(lines) if "dg_wy.get<float>(), 1, d_g->get<float>()" in line)
    first = next(i for i, line in enumerate(lines) if "cublasSaxpy" in line)
    assert first < wy
    moved = lines[:first] + [lines[wy]] + lines[first:wy] + lines[wy + 1 :]
    mutated = text.replace(backward, "\n".join(moved))
    assert upstream_digests(mutated)[1]["    } else if (per_document) {"] != pinned["    } else if (per_document) {"]
    comment_only = text.replace(backward, backward.replace("{", "{ // note", 1))
    assert upstream_digests(comment_only)[1] == pinned


@pytest.mark.parametrize(
    "doc,ht_row,written",
    [
        ((0, 30), 128, [False, False]),  # ends inside row 0: not the row's last document
        ((98, 128), 128, [True, False]),  # ends row 0
        ((128, 256), 128, [False, True]),  # a whole row
        ((200, 256), 0, [False, False]),  # ht_row 0: the backward's recompute stores nothing
        ((128, 128), 128, [False, False]),  # empty (a padded slot at a row start): returns before any store
    ],
)
def test_final_state_written_only_by_the_document_ending_a_row(plan_bin, doc, ht_row, written):
    res = oracle(plan_bin, {"ht_rows": True, "row": 128, "rows": 2, "doc": list(doc), "ht_row": ht_row})
    assert res["written"] == written and not any(res["partial"]), res


# ------------------------------------------------------------------------------------------- 7. on the card


def _cuda():
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not _cuda(), reason="needs a CUDA GPU (the card check of fork/card/experiments.toml T102-gpu-bits)")
def test_gpu_bits_qwen35_shapes(plan_bin):
    """The same comparison on the GPU with Triton's JIT (tensor cores, the Blackwell safe_dot on sm_120): Qwen3.5-0.8B
    head shapes, two 1024-token rows of GSM8K-sized documents, eight padded slots, then a replay with another
    layout. The FP64 reference is forward only here (the gradients' reference runs in the CPU cases)."""
    rows0 = [[200, 180, 1, 64, 128, 300, 151], [512, 256, 63, 65, 128]]
    rows1 = [[1024], [1, 1, 1, 1021]]
    case = {
        "H": 16,
        "K": 128,
        "V": 128,
        "T": 1024,
        "rows": rows0,
        "pad": 8,
        "seed": 13,
        "fp64": "forward",
        "tiles": {"BV_h": 32, "BV_o": 64, "fwd_o_BK": 64, "BV_dhu": 32, "BK_bwd": 64},
        "layouts": [{"rows": rows1}],
    }
    env = dict(os.environ, GDN_ORACLE_DEVICE="cuda")
    proc = subprocess.run(
        [sys.executable, "-B", str(ORACLE), str(plan_bin), json.dumps(case)],
        capture_output=True,
        text=True,
        env=env,
        timeout=3600,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    for i, row in enumerate(res["layouts"]):
        assert row["device"] == "cuda"
        assert row["status"] == [0, 0], i
        assert all(row["bit_equal"].values()), (i, row["bit_equal"])
        assert all(row["replay_equal"].values()), (i, row["replay_equal"])
        # T133 on the tensor cores: the backward on the forward's H and VNew gives the recomputing backward's bits.
        assert row["kept_equal"] and all(row["kept_equal"].values()), (i, row["kept_equal"])
        assert not any(row["nan"].values()), (i, row["nan"])
        for out, err in row["rel_err_fp64"].items():
            assert err < 0.05, (i, out, err)
    print(json.dumps(res["layouts"][0]["rel_err_fp64"]))
