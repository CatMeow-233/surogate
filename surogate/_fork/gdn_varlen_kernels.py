# Fork-owned (ledger T102). Varlen chunked gated delta rule kernels for packed documents.
#
# Upstream runs one copy of its chunked pipeline per packed document (csrc/src/runtime/ops/
# gated_delta_rule.cpp, the GdnDocument loops): every kernel is launched once per document with the
# document's pointers, its length as T and B = 1. The kernels here are those same kernels with a
# different prologue only: a CTA reads which document and which chunk it handles from device
# metadata (cu_seqlens, the per-document first chunk slot, a chunk -> (document, chunk) table with
# -1 sentinels), so one launch covers every document of the batch and the launch can be captured in
# a CUDA graph and replayed for any document layout of at most N documents.
#
# The varlen sources are GENERATED from the in-repo kernels (surogate/kernels/triton/
# gated_delta_rule.py) by exact text substitutions (VARLEN_SPECS). Every substitution must match the
# upstream source the stated number of times, so an upstream edit to a prologue fails here loudly
# instead of drifting; an upstream edit to a kernel body flows into the varlen kernel unchanged.
# The body after the prologue is the upstream text, so a CTA of the varlen kernel runs the same
# floating-point operations as the CTA of the per-document launch it replaces (only integer address
# arithmetic differs); compile_gdn_varlen compiles each one with the configuration that the
# autotuner chose for its per-document kernel (same tiles, warps and stages), read from the
# per-document manifest.
#
# Only device code is generated here; the launch plan is fork/native/include/surogate_fork/
# gdn_varlen.h. Host checks: fork/patches/tests/native/test_gdn_varlen.py.

from __future__ import annotations

import itertools
import json
import linecache
import textwrap
from pathlib import Path

# name -> (upstream kernel, [(old, new, expected count)]). The varlen kernel's parameters replace
# upstream's scalar T (and B) by device metadata pointers; the prologues below compute bos and T
# for the CTA's document. The per-chunk kernels' grids are (NT_cap, H) (fwd_o: (V/BV, NT_cap, H),
# dqkwg: (NK, NT_cap, H)); the two recurrences' grids are (V/BV, N*H).

_CHUNK_PARAMS = ("    T,\n    H: tl.constexpr,", "    cu_seqlens,\n    chunk_indices,\n    H: tl.constexpr,", 1)
_CHUNK_PROLOGUE = (
    "    i_t, i_bh = tl.program_id(0), tl.program_id(1)\n    i_b, i_h = i_bh // H, i_bh % H\n    bos = i_b * T\n",
    "    i_t, i_bh = tl.program_id(0), tl.program_id(1)\n"
    "    i_h = i_bh % H\n"
    "    i_n = tl.load(chunk_indices + i_t * 2)\n"
    "    if i_n < 0:\n"
    "        return\n"
    "    i_t = tl.load(chunk_indices + i_t * 2 + 1)\n"
    "    bos = tl.load(cu_seqlens + i_n)\n"
    "    T = tl.load(cu_seqlens + i_n + 1) - bos\n",
    1,
)
_CHUNK3_PROLOGUE = (
    "    i_b, i_h = i_bh // H, i_bh % H\n    NT = tl.cdiv(T, BT)\n    i_tg = i_b * NT + i_t\n    bos = i_b * T\n",
    "    i_h = i_bh % H\n"
    "    i_tg = i_t\n"
    "    i_n = tl.load(chunk_indices + i_t * 2)\n"
    "    if i_n < 0:\n"
    "        return\n"
    "    i_t = tl.load(chunk_indices + i_t * 2 + 1)\n"
    "    bos = tl.load(cu_seqlens + i_n)\n"
    "    T = tl.load(cu_seqlens + i_n + 1) - bos\n",
    1,
)
_RECURRENCE_PROLOGUE = (
    "    i_n, i_h = i_nh // H, i_nh % H\n    bos = i_n * T\n    NT = tl.cdiv(T, BT)\n    boh = i_n * NT\n",
    "    i_n, i_h = i_nh // H, i_nh % H\n"
    "    bos = tl.load(cu_seqlens + i_n)\n"
    "    eos = tl.load(cu_seqlens + i_n + 1)\n"
    "    T = eos - bos\n"
    "    if T == 0:\n"
    "        return\n"
    "    NT = tl.cdiv(T, BT)\n"
    "    boh = tl.load(chunk_offsets + i_n)\n",
    1,
)

VARLEN_SPECS: dict[str, tuple[str, list[tuple[str, str, int]]]] = {
    "gdr_vl_cumsum": ("chunk_local_cumsum_kernel", [_CHUNK_PARAMS, _CHUNK_PROLOGUE]),
    "gdr_vl_kkt_fwd": ("chunk_scaled_dot_kkt_fwd_kernel", [_CHUNK_PARAMS, _CHUNK_PROLOGUE]),
    "gdr_vl_solve_tril": ("solve_tril_64x64_kernel", [_CHUNK_PARAMS, _CHUNK_PROLOGUE]),
    "gdr_vl_wy_fwd": ("recompute_w_u_fwd_kernel", [_CHUNK_PARAMS, _CHUNK_PROLOGUE]),
    "gdr_vl_bwd_dv_local": ("chunk_bwd_dv_local_kernel", [_CHUNK_PARAMS, _CHUNK_PROLOGUE]),
    "gdr_vl_bwd_wy": ("prepare_wy_repr_bwd_kernel", [_CHUNK_PARAMS, _CHUNK_PROLOGUE]),
    "gdr_vl_fwd_o": ("chunk_fwd_o_kernel", [_CHUNK_PARAMS, _CHUNK3_PROLOGUE]),
    "gdr_vl_bwd_dqkwg": (
        "chunk_bwd_dqkwg_kernel",
        [
            (
                "    B,\n    T,\n    H: tl.constexpr,",
                "    cu_seqlens,\n    chunk_indices,\n    TOTAL,\n    H: tl.constexpr,",
                1,
            ),
            _CHUNK3_PROLOGUE,
            # dg is [NK, tokens, H] over the whole batch (upstream: [NK, B, T, H] of one document).
            ("    all = B * T\n", "    all = TOTAL\n", 1),
        ],
    ),
    "gdr_vl_fwd_h": (
        "chunk_fwd_h_kernel",
        [
            (
                "    T,\n    H: tl.constexpr,",
                "    cu_seqlens,\n    chunk_offsets,\n    ht_row,\n    H: tl.constexpr,",
                1,
            ),
            _RECURRENCE_PROLOGUE,
            # h0 is the per-document path's zero buffer [1, H, K, V]. The final state of a row is its
            # last document's (upstream's documents of a row write it in order, the last one wins):
            # only the document ending at a row end stores it, at that row; ht_row = 0 stores nothing
            # (the backward's recompute, whose ht upstream sends to a scratch buffer). A store is
            # suppressed through the block pointer's bounds (K_ht = 0 rows), not by a branch.
            (
                "    h0 = h0 + i_nh * K * V\n    ht = ht + i_nh * K * V\n",
                "    h0 = h0 + i_h * K * V\n"
                "    ht_rows = tl.maximum(ht_row, 1)\n"
                "    i_r = (eos - 1) // ht_rows\n"
                "    K_ht = tl.where((ht_row > 0) & (eos == (i_r + 1) * ht_rows), K, 0)\n"
                "    ht = ht + (i_r * H + i_h) * K * V\n",
                1,
            ),
            ("p_ht = tl.make_block_ptr(ht, (K, V),", "p_ht = tl.make_block_ptr(ht, (K_ht, V),", 4),
        ],
    ),
    "gdr_vl_bwd_dhu": (
        "chunk_bwd_dhu_kernel",
        [
            ("    T,\n    H: tl.constexpr,", "    cu_seqlens,\n    chunk_offsets,\n    H: tl.constexpr,", 1),
            _RECURRENCE_PROLOGUE,
            # dht is the per-document path's zero buffer [1, H, K, V]; dh0 went to a scratch buffer
            # that nothing reads, so the varlen kernel does not store it (no row is in bounds).
            (
                "    dh0 = dh0 + i_nh * K * V\n    dht = dht + i_nh * K * V\n",
                "    dh0 = dh0 + i_h * K * V\n    dht = dht + i_h * K * V\n",
                1,
            ),
            ("p_dh0 = tl.make_block_ptr(dh0, (K, V),", "p_dh0 = tl.make_block_ptr(dh0, (0, V),", 4),
        ],
    ),
}

# Per-document manifest whose configuration each varlen kernel copies. The two cumsum directions are
# one upstream kernel with REVERSE as a constant; each gets its own varlen manifest.
SOURCE_MANIFEST = {
    "gdr_vl_cumsum_fwd": ("gdr_vl_cumsum", "gdr_cumsum_fwd"),
    "gdr_vl_cumsum_rev": ("gdr_vl_cumsum", "gdr_cumsum_rev"),
    "gdr_vl_kkt_fwd": ("gdr_vl_kkt_fwd", "gdr_kkt_fwd"),
    "gdr_vl_solve_tril": ("gdr_vl_solve_tril", "gdr_solve_tril"),
    "gdr_vl_wy_fwd": ("gdr_vl_wy_fwd", "gdr_wy_fwd"),
    "gdr_vl_fwd_h": ("gdr_vl_fwd_h", "gdr_fwd_h"),
    "gdr_vl_fwd_o": ("gdr_vl_fwd_o", "gdr_fwd_o"),
    "gdr_vl_bwd_dv_local": ("gdr_vl_bwd_dv_local", "gdr_bwd_dv_local"),
    "gdr_vl_bwd_dhu": ("gdr_vl_bwd_dhu", "gdr_bwd_dhu"),
    "gdr_vl_bwd_dqkwg": ("gdr_vl_bwd_dqkwg", "gdr_bwd_dqkwg"),
    "gdr_vl_bwd_wy": ("gdr_vl_bwd_wy", "gdr_bwd_wy"),
}

# Replacement of upstream's scalar parameters in the AOT signature.
_PARAM_TYPES = {"cu_seqlens": "*i32", "chunk_indices": "*i32", "chunk_offsets": "*i32", "TOTAL": "i32", "ht_row": "i32"}
_REMOVED_PARAMS = ("T", "B")

_counter = itertools.count()


def varlen_source(base_src: str, name: str, substitutions: list[tuple[str, str, int]]) -> str:
    """The generated source of one varlen kernel: upstream's source with the decorator removed, the
    function renamed and every substitution applied (each must occur exactly `count` times)."""
    src = textwrap.dedent(base_src)
    start = src.index("\ndef ") + 1 if not src.startswith("def ") else 0
    src = src[start:]
    head, rest = src.split("(", 1)
    src = f"def {name}(" + rest
    for old, new, count in substitutions:
        found = src.count(old)
        if found != count:
            raise RuntimeError(
                f"{name}: the upstream kernel no longer has the expected text ({found} matches, expected {count}): "
                f"{old.strip()[:80]!r}; re-derive VARLEN_SPECS from surogate/kernels/triton/gated_delta_rule.py"
            )
        src = src.replace(old, new)
    return src


def generate(module=None) -> dict:
    """{varlen name: (triton JITFunction, generated source)} built from `module` (default: the in-repo
    gated_delta_rule module). The generated functions resolve globals (tl, safe_dot, ...) in a copy
    of that module's namespace, so they use the same safe_dot as the per-document kernels."""
    import inspect

    import triton

    if module is None:
        from surogate.kernels.triton import gated_delta_rule as module
    out = {}
    for name, (base, subs) in VARLEN_SPECS.items():
        fn = getattr(module, base)
        base_src = inspect.getsource(fn.fn if hasattr(fn, "fn") else fn)
        src = varlen_source(base_src, name, subs)
        filename = f"<surogate-fork-gdn-varlen-{name}-{next(_counter)}>"
        linecache.cache[filename] = (len(src), None, src.splitlines(keepends=True), filename)
        namespace = dict(vars(module))
        exec(compile(src, filename, "exec"), namespace)
        out[name] = (triton.jit(namespace[name]), src)
    out.update(_metadata_kernels())
    return out


def _metadata_kernels() -> dict:
    import triton
    import triton.language as tl

    @triton.jit
    def gdn_vl_metadata(
        cu, offsets, status, N, TOTAL, ROW, NT_CAP, BT: tl.constexpr, BLOCK: tl.constexpr, TRAP: tl.constexpr
    ):
        # One CTA: per-document first chunk slots (prefix sum of ceil(len / BT)) and the checks of the
        # contract the varlen launches rely on. status bits: 1 cu[0] != 0, 2 cu[N] != TOTAL (documents
        # beyond the captured count, or a short list), 4 a decreasing offset, 8 a document crossing a
        # row, 16 more chunks than NT_CAP. TRAP stops the kernel (a sticky launch error: the step fails
        # loudly, also inside a replayed CUDA graph, instead of silently mixing documents).
        carry = 0
        bad = 0
        for start in range(tl.cdiv(N, BLOCK)):
            i = start * BLOCK + tl.arange(0, BLOCK)
            m = i < N
            bos = tl.load(cu + i, m, 0)
            eos = tl.load(cu + i + 1, m, 0)
            chunks = tl.where(m & (eos > bos), tl.cdiv(eos - bos, BT), 0)
            dec = tl.sum(tl.where(m & (eos < bos), 1, 0))
            cross = tl.sum(tl.where(m & (eos > bos) & (bos // ROW != (eos - 1) // ROW), 1, 0))
            bad = bad | tl.where(dec > 0, 4, 0) | tl.where(cross > 0, 8, 0)
            prefix = tl.cumsum(chunks)
            tl.store(offsets + i, carry + prefix - chunks, m)
            carry += tl.sum(chunks)
        tl.store(offsets + N, carry)
        first = tl.load(cu)
        last = tl.load(cu + N)
        bad = bad | tl.where(first != 0, 1, 0) | tl.where(last != TOTAL, 2, 0) | tl.where(carry > NT_CAP, 16, 0)
        tl.store(status, bad)
        if TRAP:
            if bad != 0:
                tl.inline_asm_elementwise("trap; mov.b32 $0, $1;", "=r,r", [bad], dtype=tl.int32, is_pure=False, pack=1)

    @triton.jit
    def gdn_vl_indices(offsets, indices, N, NT_CAP, BLOCK: tl.constexpr):
        # CTA d < N writes (d, chunk) for its document's chunks; CTA N writes -1 sentinels into the
        # unused capacity, so every chunk-parallel grid of NT_CAP CTAs stays valid for any layout.
        doc = tl.program_id(0)
        start = tl.load(offsets + doc)
        end = tl.load(offsets + doc + 1) if doc < N else NT_CAP
        end = tl.minimum(end, NT_CAP)
        for tile in range(tl.cdiv(end - start, BLOCK)):
            i = tile * BLOCK + tl.arange(0, BLOCK)
            m = start + i < end
            tl.store(indices + (start + i) * 2, tl.where(doc < N, doc, -1), m)
            tl.store(indices + (start + i) * 2 + 1, i, m)

    return {
        "gdr_vl_metadata": (gdn_vl_metadata, None),
        "gdr_vl_indices": (gdn_vl_indices, None),
    }


METADATA_BLOCK = 256
INDICES_BLOCK = 128


def varlen_signature(per_doc_signature: dict[str, str], fn) -> dict[str, str]:
    """The AOT signature of a varlen kernel: the per-document manifest's types for the parameters both
    have, the metadata types for the new ones, in the varlen function's parameter order."""
    sig = {}
    for arg in fn.arg_names:
        if arg in per_doc_signature:
            sig[arg] = per_doc_signature[arg]
        elif arg in _PARAM_TYPES:
            sig[arg] = _PARAM_TYPES[arg]
    for removed in _REMOVED_PARAMS:
        sig.pop(removed, None)
    return sig


def compile_gdn_varlen(
    per_doc_manifests: dict[str, str], output_dir: str | Path, sm: int | None = None, module=None
) -> dict[str, str]:
    """Compile the varlen kernels with their per-document kernels' recorded configurations.

    per_doc_manifests: the gdr_* manifests compile_gated_delta_rule produced (name -> path).
    Returns name -> manifest path for the gdr_vl_* kernels."""
    from surogate.kernels.compiler import compile_triton_kernel

    kernels = generate(module)
    output_dir = Path(output_dir)
    manifests: dict[str, str] = {}
    for vl_name, (gen_name, src_name) in SOURCE_MANIFEST.items():
        if src_name not in per_doc_manifests:
            raise RuntimeError(f"{vl_name}: per-document manifest {src_name} missing")
        meta = json.loads(Path(per_doc_manifests[src_name]).read_text())
        fn = kernels[gen_name][0]
        constants = {k: v for k, v in meta["constants"].items() if k in fn.arg_names}
        manifests[vl_name] = compile_triton_kernel(
            fn,
            varlen_signature(meta["signature"], fn),
            constants,
            output_dir,
            vl_name,
            num_warps=int(meta["num_warps"]),
            num_stages=int(meta["num_stages"]),
            sm=sm if sm is not None else int(meta["sm"]),
            dot_input_precision=meta.get("dot_input_precision"),
        )
    md = kernels["gdr_vl_metadata"][0]
    manifests["gdr_vl_metadata"] = compile_triton_kernel(
        md,
        {"cu": "*i32", "offsets": "*i32", "status": "*i32", "N": "i32", "TOTAL": "i32", "ROW": "i32", "NT_CAP": "i32"},
        {"BT": 64, "BLOCK": METADATA_BLOCK, "TRAP": 1},
        output_dir,
        "gdr_vl_metadata",
        num_warps=4,
        num_stages=1,
        sm=sm if sm is not None else int(json.loads(Path(per_doc_manifests["gdr_fwd_h"]).read_text())["sm"]),
    )
    ix = kernels["gdr_vl_indices"][0]
    manifests["gdr_vl_indices"] = compile_triton_kernel(
        ix,
        {"offsets": "*i32", "indices": "*i32", "N": "i32", "NT_CAP": "i32"},
        {"BLOCK": INDICES_BLOCK},
        output_dir,
        "gdr_vl_indices",
        num_warps=4,
        num_stages=1,
        sm=sm if sm is not None else int(json.loads(Path(per_doc_manifests["gdr_fwd_h"]).read_text())["sm"]),
    )
    return manifests
