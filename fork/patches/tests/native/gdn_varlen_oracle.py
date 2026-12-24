"""Ledger topic T102: runs upstream's per-document gated delta rule and the fork's varlen plan on the same inputs in
the Triton interpreter (CPU), and an FP64 reference of the recurrence. Driven by test_gdn_varlen.py in a subprocess
(TRITON_INTERPRET must be set before triton is imported); prints one JSON object.

Per-document path: a line-by-line transcription of the two GdnDocument loops of
csrc/src/runtime/ops/gated_delta_rule.cpp (pointers become tensor views at the same element offsets). Varlen path:
the steps printed by fork/native/tests/host/gdn_varlen_plan.cpp from surogate_fork/gdn_varlen.h, executed as
listed, with the kernels surogate/_fork/gdn_varlen_kernels.py generates.

usage: gdn_varlen_oracle.py <plan binary> <case json>
case: {"H", "K", "V", "T", "rows": [[doc lengths of row 0], ...], "pad": empty slots at the end,
       "mid_empty": [indices where an empty document is inserted], "tiles": {...}, "seed",
       "layouts": optional list of further layouts run through the same plan (graph replay)}
"""

import json
import os
import subprocess
import sys
from pathlib import Path

# GDN_ORACLE_DEVICE=cuda runs both paths on the GPU (the card check); the default is the CPU interpreter.
DEVICE = os.environ.get("GDN_ORACLE_DEVICE", "cpu")
if DEVICE == "cpu":
    os.environ["TRITON_INTERPRET"] = "1"
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

if DEVICE == "cpu":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gdn_varlen_interp  # noqa: E402

    gdn_varlen_interp.install()
from surogate._fork import gdn_varlen_kernels as gvk  # noqa: E402
from surogate.kernels.triton import gated_delta_rule as gdr  # noqa: E402

BT = 64


def cdiv(a, b):
    return (a + b - 1) // b


def cu_from(rows, T, pad, mid_empty):
    lengths = [n for row in rows for n in row]
    for r in rows:
        assert sum(r) == T, "documents must tile each row"
    for i in sorted(mid_empty, reverse=True):
        lengths.insert(i, 0)
    cu = [0]
    for n in lengths:
        cu.append(cu[-1] + n)
    cu += [cu[-1]] * pad
    return cu


def make_inputs(B, T, H, K, V, seed):
    g = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=g, device="cpu")

    q = torch.nn.functional.normalize(randn(B, T, H, K), dim=-1).to(torch.bfloat16)
    k = torch.nn.functional.normalize(randn(B, T, H, K), dim=-1).to(torch.bfloat16)
    v = randn(B, T, H, V).to(torch.bfloat16)
    gate = torch.nn.functional.logsigmoid(randn(B, T, H) + 3.0).float()
    beta = torch.sigmoid(randn(B, T, H)).to(torch.bfloat16)
    do = randn(B, T, H, V).to(torch.bfloat16)
    return {n: t.to(DEVICE) for n, t in dict(q=q, k=k, v=v, g=gate, beta=beta, do=do).items()}


def at(t, elements):
    return t.view(-1)[elements:]


# ---------------------------------------------------------------- upstream per-document loops

# What per_document() transcribes: the code of upstream's regions in csrc/src/runtime/ops/gated_delta_rule.cpp
# (comments dropped, whitespace collapsed, sha256 prefix). test_gdn_varlen.py fails when one changes; then re-read the
# region, update per_document() and the plan in gdn_varlen.h to match it, and only then this table (fork/docs/sync.md,
# T102).
UPSTREAM_DIGESTS = {
    "struct GdnDocument {": "b8664b7221fb7872",
    "std::vector<GdnDocument> gdn_documents(": "1e225cb079b1c043",
    "    if (documents && !whole_row_reason) {": "b29d725760b83848",
    "    } else if (per_document) {": "545a4c764379434d",
}


def per_document(x, cu, B, T, H, K, V, tiles, scale):
    docs, chunk = [], 0
    for d in range(len(cu) - 1):
        s, e = cu[d], cu[d + 1]
        if e == s:
            continue
        docs.append((s, e - s, chunk))
        chunk += cdiv(e - s, BT)
    slots = chunk
    q, k, v, gin, beta, do = x["q"], x["k"], x["v"], x["g"], x["beta"], x["do"]
    bf, f32 = torch.bfloat16, torch.float32
    out = {}

    def fwd_intermediates(store_ht):
        gc = torch.empty(B, T, H, dtype=f32)
        A = torch.empty(B, T, H, BT, dtype=f32)
        Ai = torch.zeros(B, T, H, BT, dtype=bf)
        w = torch.empty(B, T, H, K, dtype=bf)
        u = torch.empty(B, T, H, V, dtype=bf)
        h = torch.empty(slots, H, K, V, dtype=bf)
        vn = torch.empty(B, T, H, V, dtype=bf)
        h0 = torch.zeros(1, H, K, V, dtype=bf)
        ht = torch.full((B, H, K, V), float("nan"), dtype=f32) if store_ht else torch.empty(1, H, K, V, dtype=f32)
        for o, Td, ch in docs:
            NTd = cdiv(Td, BT)
            gdr.chunk_local_cumsum_kernel[(NTd, H)](at(gin, o * H), at(gc, o * H), Td, H=H, BT=BT, REVERSE=0)
            gdr.chunk_scaled_dot_kkt_fwd_kernel[(NTd, H)](
                at(k, o * H * K),
                at(gc, o * H),
                at(beta, o * H),
                at(A, o * H * BT),
                Td,
                H=H,
                K=K,
                BT=BT,
                BK=tiles["kkt_BK"],
            )
            gdr.solve_tril_64x64_kernel[(NTd, H)](
                at(A, o * H * BT), at(Ai, o * H * BT), Td, H=H, BT=BT, USE_TMA=0, DOT_PRECISION="ieee"
            )
            gdr.recompute_w_u_fwd_kernel[(NTd, H)](
                at(k, o * H * K),
                at(v, o * H * V),
                at(beta, o * H),
                at(w, o * H * K),
                at(u, o * H * V),
                at(Ai, o * H * BT),
                at(gc, o * H),
                Td,
                H=H,
                K=K,
                V=V,
                BT=BT,
                BK=64,
                BV=64,
            )
            htd = at(ht, (o // T) * H * K * V) if store_ht else ht
            gdr.chunk_fwd_h_kernel[(cdiv(V, tiles["BV_h"]), H)](
                at(k, o * H * K),
                at(u, o * H * V),
                at(w, o * H * K),
                at(vn, o * H * V),
                at(gc, o * H),
                at(h, ch * H * K * V),
                h0,
                htd,
                Td,
                H=H,
                K=K,
                V=V,
                BT=BT,
                BV=tiles["BV_h"],
            )
        return gc, A, Ai, w, u, h, vn, ht

    # forward op
    gc, A, Ai, w, u, h, vn, ht = fwd_intermediates(True)
    o_out = torch.empty(B, T, H, V, dtype=bf)
    for o, Td, ch in docs:
        NTd = cdiv(Td, BT)
        gdr.chunk_fwd_o_kernel[(cdiv(V, tiles["BV_o"]), NTd, H)](
            at(q, o * H * K),
            at(k, o * H * K),
            at(vn, o * H * V),
            at(h, ch * H * K * V),
            at(gc, o * H),
            at(o_out, o * H * V),
            scale,
            Td,
            H=H,
            K=K,
            V=V,
            BT=BT,
            BK=tiles["fwd_o_BK"],
            BV=tiles["BV_o"],
        )
    out["O"], out["Ht"] = o_out, ht

    # backward op (recomputes the forward intermediates per document, as upstream does)
    gc, A, Ai, w, u, h, vn, _ = fwd_intermediates(False)
    BKb = tiles["BK_bwd"]
    NK = cdiv(K, BKb)
    max_len = max(Td for _, Td, _ in docs)
    dh = torch.empty(slots, H, K, V, dtype=bf)
    dv2 = torch.empty(B, T, H, V, dtype=bf)
    dw = torch.empty(B, T, H, K, dtype=bf)
    dg_wy = torch.empty(B, T, H, dtype=f32)
    dg_nk = torch.empty(NK, max_len, H, dtype=f32)
    dht = torch.zeros(1, H, K, V, dtype=f32)
    dh0 = torch.empty(1, H, K, V, dtype=f32)
    dq = torch.empty(B, T, H, K, dtype=bf)
    dk = torch.empty(B, T, H, K, dtype=bf)
    dv = torch.empty(B, T, H, V, dtype=bf)
    dg = torch.empty(B, T, H, dtype=f32)
    db = torch.empty(B, T, H, dtype=bf)
    for o, Td, ch in docs:
        NTd = cdiv(Td, BT)
        gdr.chunk_bwd_dv_local_kernel[(NTd, H)](
            at(q, o * H * K),
            at(k, o * H * K),
            at(gc, o * H),
            at(do, o * H * V),
            at(dv, o * H * V),
            scale,
            Td,
            H=H,
            K=K,
            V=V,
            BT=BT,
            BK=64,
            BV=64,
        )
        gdr.chunk_bwd_dhu_kernel[(cdiv(V, tiles["BV_dhu"]), H)](
            at(q, o * H * K),
            at(k, o * H * K),
            at(w, o * H * K),
            at(gc, o * H),
            dht,
            dh0,
            at(do, o * H * V),
            at(dh, ch * H * K * V),
            at(dv, o * H * V),
            at(dv2, o * H * V),
            scale,
            Td,
            H=H,
            K=K,
            V=V,
            BT=BT,
            BV=tiles["BV_dhu"],
        )
        gdr.chunk_bwd_dqkwg_kernel[(NK, NTd, H)](
            at(q, o * H * K),
            at(k, o * H * K),
            at(vn, o * H * V),
            at(gc, o * H),
            at(h, ch * H * K * V),
            at(do, o * H * V),
            at(dh, ch * H * K * V),
            at(dq, o * H * K),
            at(dk, o * H * K),
            at(dw, o * H * K),
            at(dv2, o * H * V),
            dg_nk,
            scale,
            1,
            Td,
            H=H,
            K=K,
            V=V,
            BT=BT,
            BK=BKb,
            BV=64,
        )
        n = Td * H
        dg_doc = at(dg, o * H)[:n]
        dg_doc.copy_(dg_nk.view(-1)[:n])
        for nk in range(1, NK):
            dg_doc.add_(dg_nk.view(-1)[nk * n : (nk + 1) * n])
        gdr.prepare_wy_repr_bwd_kernel[(NTd, H)](
            at(k, o * H * K),
            at(v, o * H * V),
            at(beta, o * H),
            at(gc, o * H),
            at(Ai, o * H * BT),
            at(dw, o * H * K),
            at(dv2, o * H * V),
            at(dk, o * H * K),
            at(dv, o * H * V),
            at(db, o * H),
            at(dg_wy, o * H),
            Td,
            H=H,
            K=K,
            V=V,
            BT=BT,
            BK=64,
            BV=64,
        )
    dg.view(-1).add_(dg_wy.view(-1))
    dg_out = torch.empty_like(dg)
    for o, Td, _ch in docs:
        gdr.chunk_local_cumsum_kernel[(cdiv(Td, BT), H)](at(dg, o * H), at(dg_out, o * H), Td, H=H, BT=BT, REVERSE=1)
    dg.copy_(dg_out)
    out.update(DQ=dq, DK=dk, DV=dv, DG=dg, DB=db)
    return out


# ---------------------------------------------------------------- the fork's plan


DTYPES = {2: torch.bfloat16, 4: torch.float32}
INT_BUFS = {"Cu", "Offsets", "Indices", "Status"}


def run_plan(plan, x, cu, B, T, H, K, V, tiles, kernels, launches):
    bufs = {}
    for name, (elems, nbytes) in plan["buffers"].items():
        dtype = torch.int32 if name in INT_BUFS else DTYPES[nbytes]
        # Poison every buffer the plan must write before it reads (NaN / -7), so a missed write shows.
        bufs[name] = torch.full((max(elems, 1),), -7 if name in INT_BUFS else float("nan"), dtype=dtype)
    for name, key in (("Q", "q"), ("K", "k"), ("V", "v"), ("GIn", "g"), ("Beta", "beta"), ("DO", "do")):
        assert bufs[name].numel() == x[key].numel() and bufs[name].dtype == x[key].dtype, name
        bufs[name] = x[key].reshape(-1).clone()
    bufs["Cu"] = torch.tensor(cu, dtype=torch.int32)
    assert plan["buffers"]["Cu"][0] == len(cu)
    consts = {
        "gdr_vl_metadata": dict(BT=BT, BLOCK=gvk.METADATA_BLOCK, TRAP=0),
        "gdr_vl_indices": dict(BLOCK=gvk.INDICES_BLOCK),
        "gdr_vl_cumsum_fwd": dict(H=H, BT=BT, REVERSE=0),
        "gdr_vl_cumsum_rev": dict(H=H, BT=BT, REVERSE=1),
        "gdr_vl_kkt_fwd": dict(H=H, K=K, BT=BT, BK=tiles["kkt_BK"]),
        "gdr_vl_solve_tril": dict(H=H, BT=BT, USE_TMA=0, DOT_PRECISION="ieee"),
        "gdr_vl_wy_fwd": dict(H=H, K=K, V=V, BT=BT, BK=64, BV=64),
        "gdr_vl_fwd_h": dict(H=H, K=K, V=V, BT=BT, BV=tiles["BV_h"]),
        "gdr_vl_fwd_o": dict(H=H, K=K, V=V, BT=BT, BK=tiles["fwd_o_BK"], BV=tiles["BV_o"]),
        "gdr_vl_bwd_dv_local": dict(H=H, K=K, V=V, BT=BT, BK=64, BV=64),
        "gdr_vl_bwd_dhu": dict(H=H, K=K, V=V, BT=BT, BV=tiles["BV_dhu"]),
        "gdr_vl_bwd_dqkwg": dict(H=H, K=K, V=V, BT=BT, BK=tiles["BK_bwd"], BV=64),
        "gdr_vl_bwd_wy": dict(H=H, K=K, V=V, BT=BT, BK=64, BV=64),
    }
    fn_of = {name: gvk.SOURCE_MANIFEST[name][0] if name in gvk.SOURCE_MANIFEST else name for name in consts}
    kept = {}
    for direction in ("forward", "backward", "backward_kept"):
        if direction == "backward_kept":
            # Ledger T133: the backward that binds H and VNew to the training forward's bytes and skips gdr_vl_fwd_h.
            # Every other buffer is poisoned again (the op's inputs and cu_seqlens excepted), so the kept backward can
            # read nothing the recomputing backward left behind.
            for name, (elems, nbytes) in plan["buffers"].items():
                if name in ("Q", "K", "V", "GIn", "Beta", "DO", "Cu"):
                    continue
                bufs[name] = torch.full_like(bufs[name], -7 if name in INT_BUFS else float("nan"))
            bufs["H"], bufs["VNew"] = kept["H"].clone(), kept["VNew"].clone()
        for step in plan[direction]:
            kind = step["kind"]
            if kind == "launch":
                launches[direction] = launches.get(direction, 0) + 1
                args = []
                for a in step["args"]:
                    if a[0] == "ptr":
                        args.append(bufs[a[1]].view(-1)[a[2] :])
                    elif a[0] == "i32":
                        args.append(int(a[1]))
                    else:
                        args.append(float(a[1]))
                fn = kernels[fn_of[step["kernel"]]][0]
                g = tuple(step["grid"])
                fn[g](*args, **consts[step["kernel"]])
            elif kind == "memset":
                bufs[step["dst"]].view(-1)[: step["count"]].zero_()
            elif kind == "copy":
                bufs[step["dst"]].view(-1)[: step["count"]].copy_(
                    bufs[step["src"]].view(-1)[step["src_off"] : step["src_off"] + step["count"]]
                )
            elif kind == "axpy":
                bufs[step["dst"]].view(-1)[: step["count"]].add_(
                    bufs[step["src"]].view(-1)[step["src_off"] : step["src_off"] + step["count"]]
                )
            else:
                raise ValueError(kind)
        if direction == "forward":
            fwd_status = int(bufs["Status"][0])
            fwd = {"O": bufs["O"].clone(), "Ht": bufs["Ht"].clone()}
            kept = {"H": bufs["H"].clone(), "VNew": bufs["VNew"].clone()}
        elif direction == "backward":
            out = dict(fwd)
            for name in ("DQ", "DK", "DV", "DG", "DB"):
                out[name] = bufs[name].clone()
            bwd_status = int(bufs["Status"][0])
            meta = {"Offsets": bufs["Offsets"].clone(), "Indices": bufs["Indices"].clone()}
    out_kept = {name: bufs[name].clone() for name in ("DQ", "DK", "DV", "DG", "DB")}
    bufs.update(meta)
    return out, fwd_status, bwd_status, bufs, out_kept


# ---------------------------------------------------------------- FP64 reference


def reference(x, cu, B, T, H, K, V, scale, grads=True):
    """Gated delta rule per document in FP64 with autograd: S <- S*exp(g_t); u = beta_t (v_t - S^T k_t);
    S += k_t u^T; o_t = scale * S^T q_t; S starts at zero at every document start."""
    leaves = {
        n: x[n].double().cpu().reshape(B * T, H, -1 if n in "qkv" else 1).clone().requires_grad_(grads)
        for n in ("q", "k", "v", "g", "beta")
    }
    q, k, v, gt, bt = (leaves[n] for n in ("q", "k", "v", "g", "beta"))
    outs, finals = [], torch.zeros(B, H, K, V, dtype=torch.float64, device="cpu")
    for d in range(len(cu) - 1):
        s, e = cu[d], cu[d + 1]
        S = torch.zeros(H, K, V, dtype=torch.float64, device="cpu")
        for t in range(s, e):
            S = S * torch.exp(gt[t, :, 0])[:, None, None]
            u = bt[t, :, 0][:, None] * (v[t] - torch.einsum("hkv,hk->hv", S, k[t]))
            S = S + k[t][:, :, None] * u[:, None, :]
            outs.append(scale * torch.einsum("hkv,hk->hv", S, q[t]))
        if e > s and e % T == 0:
            finals[e // T - 1] = S.detach()
    o = torch.stack(outs).reshape(B, T, H, V)
    if not grads:  # forward only: the autograd graph of a long batch at full head shapes does not fit host memory
        return {"O": o.detach(), "Ht": finals}
    o.backward(x["do"].double().cpu())
    return {
        "O": o.detach(),
        "Ht": finals,
        "DQ": q.grad.reshape(B, T, H, K),
        "DK": k.grad.reshape(B, T, H, K),
        "DV": v.grad.reshape(B, T, H, V),
        "DG": gt.grad.reshape(B, T, H),
        "DB": bt.grad.reshape(B, T, H),
    }


def bits(t):
    t = t.contiguous().view(-1)
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t.view(torch.int32)


def metadata_only(case):
    """gdr_vl_metadata and gdr_vl_indices alone on a given cu_seqlens: the status word and the tables."""
    kernels = gvk.generate(gdr)
    cu = torch.tensor(case["cu"], dtype=torch.int32)
    N = len(case["cu"]) - 1
    offsets = torch.full((N + 1,), -7, dtype=torch.int32)
    status = torch.full((1,), -7, dtype=torch.int32)
    indices = torch.full((2 * case["nt_cap"],), -7, dtype=torch.int32)
    kernels["gdr_vl_metadata"][0][(1,)](
        cu,
        offsets,
        status,
        N,
        case["total"],
        case["row"],
        case["nt_cap"],
        BT=BT,
        BLOCK=case.get("block", gvk.METADATA_BLOCK),
        TRAP=0,
    )
    if int(status[0]) == 0:
        kernels["gdr_vl_indices"][0][(N + 1,)](offsets, indices, N, case["nt_cap"], BLOCK=gvk.INDICES_BLOCK)
    print(json.dumps({"status": int(status[0]), "offsets": offsets.tolist(), "indices": indices.tolist()}))


def ht_rows(case):
    """gdr_vl_fwd_h alone for one document [bos, eos) of a batch of rows of ROW tokens, with the final-state buffer
    poisoned: which rows it writes. The interpreter runs CTAs one after another, so a store by every document of a row
    would still leave the last one's state; this checks the predicate itself (exactly the document that ends a row)."""
    kernels = gvk.generate(gdr)
    H, K, V, ROW, B = 1, 64, 64, case["row"], case["rows"]
    bos, eos = case["doc"]
    x = make_inputs(1, B * ROW, H, K, V, 0)
    f32, bf = torch.float32, torch.bfloat16
    ht = torch.full((B, H, K, V), float("nan"), dtype=f32)
    n_chunks = cdiv(eos - bos, BT)
    args = (
        x["k"],
        x["v"],
        x["k"].clone(),
        torch.empty(1, B * ROW, H, V, dtype=bf),
        torch.zeros(1, B * ROW, H, dtype=f32),
        torch.empty(max(n_chunks, 1), H, K, V, dtype=bf),
        torch.zeros(1, H, K, V, dtype=bf),
        ht,
        torch.tensor([bos, eos], dtype=torch.int32),
        torch.tensor([0, n_chunks], dtype=torch.int32),
        case["ht_row"],
    )
    kernels["gdr_vl_fwd_h"][0][(V // 32, H)](*args, H=H, K=K, V=V, BT=BT, BV=32)
    print(
        json.dumps(
            {
                "written": [bool(not torch.isnan(ht[r]).any()) for r in range(B)],
                "partial": [bool(torch.isnan(ht[r]).any() and not torch.isnan(ht[r]).all()) for r in range(B)],
            }
        )
    )


def main():
    torch.set_default_device(DEVICE)
    plan_bin, case = sys.argv[1], json.loads(sys.argv[2])
    if case.get("metadata_only"):
        return metadata_only(case)
    if case.get("ht_rows"):
        return ht_rows(case)
    H, K, V, T = case["H"], case["K"], case["V"], case["T"]
    tiles = dict(kkt_BK=64, BV_h=32, BV_o=64, fwd_o_BK=64, BV_dhu=32, BK_bwd=32) | case.get("tiles", {})
    layouts = [case] + case.get("layouts", [])
    B = len(case["rows"])
    scale = K**-0.5
    cus = [cu_from(c["rows"], T, c.get("pad", 0), c.get("mid_empty", [])) for c in layouts]
    N = max(len(c) - 1 for c in cus)
    cus = [c + [c[-1]] * (N + 1 - len(c)) for c in cus]  # later layouts padded to the captured count
    plan = json.loads(
        subprocess.check_output(
            [
                plan_bin,
                str(B),
                str(T),
                str(H),
                str(K),
                str(V),
                str(N),
                str(tiles["BV_h"]),
                str(tiles["BV_o"]),
                str(tiles["BV_dhu"]),
                str(tiles["BK_bwd"]),
                repr(scale),
            ]
        )
    )
    kernels = gvk.generate(gdr)
    result = {"N": N, "NT_cap": plan["NT_cap"], "layouts": []}
    for li, cu in enumerate(cus):
        x = make_inputs(B, T, H, K, V, case.get("seed", 0) + li)
        ref = per_document(x, cu, B, T, H, K, V, tiles, scale)
        launches = {}
        got, st_f, st_b, bufs, got_kept = run_plan(plan, x, cu, B, T, H, K, V, tiles, kernels, launches)
        again, _, _, _, _ = run_plan(plan, x, cu, B, T, H, K, V, tiles, kernels, {})  # recompute replay
        docs = sum(1 for i in range(N) if cu[i + 1] > cu[i])
        row = {
            "documents": docs,
            "status": [st_f, st_b],
            "launches": launches,
            "bit_equal": {},
            "replay_equal": {},
            "nan": {},
            "rel_err_fp64": {},
            "kept_equal": {},
        }
        for name in ("DQ", "DK", "DV", "DG", "DB"):  # T133: the kept-H/VNew backward against the recomputing one
            row["kept_equal"][name] = bool(torch.equal(bits(got_kept[name]), bits(got[name])))
        for name in ("O", "Ht", "DQ", "DK", "DV", "DG", "DB"):
            row["bit_equal"][name] = bool(torch.equal(bits(ref[name]), bits(got[name])))
            row["replay_equal"][name] = bool(torch.equal(bits(again[name]), bits(got[name])))
            row["nan"][name] = bool(torch.isnan(got[name].float()).any())
        if case.get("fp64", True):
            r64 = reference(x, cu, B, T, H, K, V, scale, grads=case.get("fp64") != "forward")
            for name, want in r64.items():
                have = got[name].double().cpu().reshape(want.shape)
                row["rel_err_fp64"][name] = float((have - want).norm() / want.norm().clamp_min(1e-30))
        # The varlen buffers' metadata, for the layout checks.
        row["offsets"] = bufs["Offsets"].tolist()
        row["indices"] = bufs["Indices"].tolist()
        row["device"] = DEVICE
        result["layouts"].append(row)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
