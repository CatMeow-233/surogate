"""Ledger topic T144 (the fused Gated DeltaNet prefill split over two value-row strips), runnable without a GPU.

Upstream's fused kernel (csrc/src/serve/ops/linear_attention/gated_delta_net/chunked/fused.cuh) walks one value head
in one CTA of 8 warps; SUROGATE_FORK_SERVE_GDN_FUSED_STRIPS=2 runs fork/native/serve/gdn_fused_strips.cu instead: two
CTAs of 4 warps a value head, each owning 64 value rows and recomputing the chunk's T and Q K^T. What runs here:

1. A host probe compiled from surogate_fork/gdn_fused_strips.h (the index map the kernel uses and the policy): every
   state word of a head is owned by exactly one (strip, warp, lane, register); the V columns a strip loads are exactly the
   columns its warps' ldmatrix reads touch, and those are the warps' value rows; the T / Q K^T blocks are a
   bijection with five Gram blocks a warp; the switch values and the one-wave rule.
2. The twin's kernel body equals upstream's fused_kernel after exactly the substitutions listed in
   gdn_fused_strips.cu (comments dropped, whitespace collapsed), and upstream's kernel and the helpers the twin calls
   are pinned by digest: an upstream change fails here and has to be re-copied.
3. The hook in chunked/launch.cu, the build wiring, the GPU test's entries, the ledger, the docs and the card entry.
4. A float64 model of the chunk algebra as fused.cuh computes it (T by the triangular solve, delta, out, the state
   update, the bf16 rounding of the state at chunk boundaries and of delta before the update), run once over all 128
   value rows and once per 64-row strip with each strip's own T: outputs and end state are equal bit for bit, and the
   model matches the token-by-token gated delta rule. Perturbing one strip's state leaves the other strip's rows
   unchanged. The FLOP split quoted in fork/docs/performance.md is counted from the same shapes.

The GPU bits and the speed are unverified here: sinfer_gdn_fused_strips_test (fork/native/tests/
test-fork-gdn-fused-strips.cpp) and fork/card/experiments.toml (T144-*) are the RTX 5090 checks.
"""

import hashlib
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[4]
CHUNKED = REPO / "csrc/src/serve/ops/linear_attention/gated_delta_net/chunked"
FUSED_CUH = CHUNKED / "fused.cuh"
FUSED_CU = CHUNKED / "fused.cu"
LAUNCH_CU = CHUNKED / "launch.cu"
HEADER = REPO / "fork/native/include/surogate_fork/gdn_fused_strips.h"
LAUNCH_H = REPO / "fork/native/include/surogate_fork/gdn_fused_strips_launch.h"
TWIN_CU = REPO / "fork/native/serve/gdn_fused_strips.cu"
GPU_TEST = REPO / "fork/native/tests/test-fork-gdn-fused-strips.cpp"
FORK_CMAKE = REPO / "fork/native/cmake/fork_native.cmake"
LEDGER = REPO / "fork/patches/ledger.toml"
PERFORMANCE = REPO / "fork/docs/performance.md"
SYNC = REPO / "fork/docs/sync.md"
EXPERIMENTS = REPO / "fork/card/experiments.toml"
SWITCH = "SUROGATE_FORK_SERVE_GDN_FUSED_STRIPS"

#: Digests of upstream code the twin copies or calls, at 35ef8825 (comments dropped, whitespace collapsed). A change
#: means upstream changed the fused kernel: re-copy fused_kernel into strips_kernel, re-run the GPU test on a card,
#: then update the digest.
PINS = {
    "fused_kernel": "2e1b4e66a5b8e45f",
    "helpers": "efbb49037c5f990a",
    "launch_fused": "0fc5752b6fa72b37",
}


def collapse(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return " ".join(re.sub(r"//[^\n]*", " ", text).split())


def digest(text: str) -> str:
    return hashlib.sha256(collapse(text).encode()).hexdigest()[:16]


def upstream_kernel() -> str:
    text = FUSED_CUH.read_text(encoding="utf-8")
    start = text.index("__launch_bounds__(kThreads, 1) __global__")
    end = text.index("} // namespace sinfer::ops::detail::gated_delta_net::chunked::fused")
    return text[start:end]


def upstream_helpers() -> str:
    text = FUSED_CUH.read_text(encoding="utf-8")
    start = text.index("using sinfer::ops::Cache;")
    end = text.index("__launch_bounds__(kThreads, 1) __global__")
    return text[start:end]


def upstream_launch() -> str:
    text = FUSED_CU.read_text(encoding="utf-8")
    return text[text.index("cudaError_t launch_fused(") :]


def twin_kernel() -> str:
    text = TWIN_CU.read_text(encoding="utf-8")
    start = text.index("__launch_bounds__(kThreads, 1) __global__")
    end = text.index("int switch_value() {")
    return text[start:end]


# ---------------------------------------------------------------------------------------------------- 1. host probe

PROBE = r"""
#include "surogate_fork/gdn_fused_strips.h"
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
namespace gs = surogate_fork::gdn_fused_strips;
static int throws(const char* v) {
    try { gs::parse_strips(v); } catch (const std::invalid_argument& e) {
        return std::string(e.what()).find(gs::kSwitch) != std::string::npos ? 1 : 2;
    }
    return 0;
}
int main() {
    int failures = 0;
    failures += gs::kWarps != 4 || gs::kThreads != 128 || gs::kStripRows != 64 || gs::kStrips != 2;
    for (int H_v = 1; H_v <= 64; ++H_v) {
        std::vector<int> owned(H_v * gs::kStateDim * gs::kStateDim, 0);  // state words
        for (unsigned block = 0; block < unsigned(gs::kStrips * H_v); ++block) {
            const int h = gs::head_of(block), s = gs::strip_of(block);
            failures += h < 0 || h >= H_v || s < 0 || s >= gs::kStrips;
            failures += block != unsigned(h * gs::kStrips + s);  // the strips of a head are adjacent
            std::set<int> v_cols_read, v_cols_loaded;
            for (int w = 0; w < gs::kWarps; ++w) {
                std::set<int> rows, cols;
                for (int lane = 0; lane < 32; ++lane) {
                    const int r = gs::value_row0(s, w, lane);
                    rows.insert(r);
                    rows.insert(r + 8);
                    for (int n = 0; n < gs::kStateDim / 8; ++n) {  // key columns 8 n + 2 lid, + 1 (upstream's tiles)
                        for (int e = 0; e < 2; ++e) {
                            const int dk = 8 * n + 2 * (lane & 3) + e;
                            ++owned[(h * gs::kStateDim + r) * gs::kStateDim + dk];
                            ++owned[(h * gs::kStateDim + r + 8) * gs::kStateDim + dk];
                        }
                    }
                    const int c = gs::v_column(s, w, lane);
                    for (int e = 0; e < 8; ++e) { cols.insert(c + e); v_cols_read.insert(c + e); }
                }
                // ldmatrix.trans of the warp's 16 V columns yields the warp's own 16 value rows
                failures += rows != cols || rows.size() != 16;
                failures += *rows.begin() != s * gs::kStripRows + 16 * w;
            }
            for (int c = 0; c < gs::kVChunks; ++c) {
                const gs::Chunk ch = gs::v_chunk(s, c);
                failures += ch.row < 0 || ch.row >= gs::kChunk || (ch.col & 7) != 0;
                for (int e = 0; e < 8; ++e) v_cols_loaded.insert(ch.col + e);
            }
            failures += v_cols_loaded != v_cols_read || v_cols_read.size() != 64;
            // every (row, 16-byte column group) of the strip's half tile is loaded exactly once
            std::set<std::pair<int, int>> seen;
            for (int c = 0; c < gs::kVChunks; ++c) seen.insert({gs::v_chunk(s, c).row, gs::v_chunk(s, c).col});
            failures += int(seen.size()) != gs::kVChunks;
        }
        for (int o : owned) failures += o != 1;
    }
    std::set<int> inv, qk;
    for (int w = 0; w < gs::kWarps; ++w) {
        inv.insert(gs::inverse_block(w));
        qk.insert(gs::qk_block(w));
        failures += gs::inverse_block(w) != w;  // the solve's row block is upstream's warp index (scratch, barriers)
        failures += (gs::inverse_block(w) + 1) + (gs::qk_block(w) + 1) != 5;  // Gram blocks before the barrier
    }
    failures += inv.size() != 4 || qk.size() != 4 || *inv.rbegin() != 3 || *qk.rbegin() != 3;
    failures += gs::parse_strips(nullptr) != 1 || gs::parse_strips("") != 1 || gs::parse_strips("1") != 1;
    failures += gs::parse_strips("2") != 2;
    for (const char* bad : {"0", "3", "4", "two", " 2", "2 ", "on", "-1"}) failures += throws(bad) != 1;
    failures += !gs::runs_strips(2, 32, 170) || !gs::runs_strips(2, 85, 170) || gs::runs_strips(2, 86, 170);
    failures += gs::runs_strips(2, 32, 48) || gs::runs_strips(1, 32, 170) || gs::runs_strips(2, 0, 170);
    failures += !gs::describe(1, 32, 170).empty();
    failures += gs::describe(2, 32, 170).find("ledger T144): on, 2 CTAs") == std::string::npos;
    failures += gs::describe(2, 32, 48).find("upstream's fused kernel runs") == std::string::npos;
    failures += !gs::scope_note(1).empty();  // the switch off prints nothing
    failures += gs::scope_note(2).find("ledger T144): SUROGATE_FORK_SERVE_GDN_FUSED_STRIPS=2 acts only on the fused") ==
                std::string::npos;
    failures += gs::scope_note(2).find("SUROGATE_SERVE_GDN_PREFILL=fused") == std::string::npos;
    failures += gs::scope_note(2).find("the staged route ignores it") == std::string::npos;
    std::printf("failures %d\n", failures);
    return failures != 0;
}
"""


def compiler():
    return os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")


def test_index_map_and_policy_compiled_from_the_header(tmp_path):
    cxx = compiler()
    if cxx is None:
        pytest.skip("needs a C++17 compiler")
    source = tmp_path / "probe.cpp"
    source.write_text(PROBE, encoding="utf-8")
    binary = tmp_path / "probe"
    result = subprocess.run([cxx, "-std=c++17", "-O1", f"-I{REPO / 'fork/native/include'}", str(source), "-o",
                             str(binary)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr[-3000:]
    run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60, env={"PATH": os.environ["PATH"]})
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.strip() == "failures 0"


# ---------------------------------------------------------------------------------------------------- 2. twin body

UPSTREAM_PHASE1 = (
    "if (warp < kInverseWarps) { state_products(); switch (warp) { "
    "case 0: inverse_role<0>(T_view, scr, k_s, gc_s, beta_s, warp, lane); break; "
    "case 1: inverse_role<1>(T_view, scr, k_s, gc_s, beta_s, warp, lane); break; "
    "case 2: inverse_role<2>(T_view, scr, k_s, gc_s, beta_s, warp, lane); break; "
    "default: inverse_role<3>(T_view, scr, k_s, gc_s, beta_s, warp, lane); break; } } else { switch (warp) { "
    "case 4: qk_role<0>(A_view, q_s, k_s, gc_s, scale, lane); break; "
    "case 5: qk_role<1>(A_view, q_s, k_s, gc_s, scale, lane); break; "
    "case 6: qk_role<2>(A_view, q_s, k_s, gc_s, scale, lane); break; "
    "default: qk_role<3>(A_view, q_s, k_s, gc_s, scale, lane); break; } state_products(); }"
)
TWIN_PHASE1 = (
    "switch (qk_block(warp)) { "
    "case 0: fz::qk_role<0>(A_view, q_s, k_s, gc_s, scale, lane); break; "
    "case 1: fz::qk_role<1>(A_view, q_s, k_s, gc_s, scale, lane); break; "
    "case 2: fz::qk_role<2>(A_view, q_s, k_s, gc_s, scale, lane); break; "
    "default: fz::qk_role<3>(A_view, q_s, k_s, gc_s, scale, lane); break; } state_products(); "
    "switch (inverse_block(warp)) { "
    "case 0: fz::inverse_role<0>(T_view, scr, k_s, gc_s, beta_s, warp, lane); break; "
    "case 1: fz::inverse_role<1>(T_view, scr, k_s, gc_s, beta_s, warp, lane); break; "
    "case 2: fz::inverse_role<2>(T_view, scr, k_s, gc_s, beta_s, warp, lane); break; "
    "default: fz::inverse_role<3>(T_view, scr, k_s, gc_s, beta_s, warp, lane); break; }"
)

#: (upstream text, twin text, expected count): the whole difference between the two kernels.
SUBSTITUTIONS = [
    ("void fused_kernel(", "void strips_kernel(", 1),
    ("using L = smem_layout;", "using L = fz::smem_layout;", 1),
    ("const int tid = static_cast<int>(threadIdx.x);", "const int tid = static_cast<int>(threadIdx.x);", 1),
    ("const int h = static_cast<int>(blockIdx.x);",
     "const int h = head_of(blockIdx.x); const int strip = strip_of(blockIdx.x);", 1),
    ("const int dv0 = warp * 16 + gid;", "const int dv0 = value_row0(strip, warp, lane);", 1),
    ("load_tile(q_s,", "load_tile_t(q_s,", 1),
    ("load_gates(", "fz::load_gates(", 1),
    ("load_tile(kv_s + (c & 1) * kTileElems,", "load_tile_t(kv_s + (c & 1) * kTileElems,", 1),
    ("load_tile(kv_s + ((c + 1) & 1) * kTileElems, v_head + static_cast<std::int64_t>(c) * BT * v_row, v_row, "
     "rows_of(c), tid);",
     "load_v_strip(kv_s + ((c + 1) & 1) * kTileElems, v_head + static_cast<std::int64_t>(c) * BT * v_row, v_row, "
     "rows_of(c), strip, tid);", 1),
    ("scan_gates(", "fz::scan_gates(", 2),
    (UPSTREAM_PHASE1, TWIN_PHASE1, 1),
    ("const int v_col = warp * 16 + (((lane >> 3) & 1) << 3);", "const int v_col = v_column(strip, warp, lane);", 1),
    ("tf32_a_from_acc(", "fz::tf32_a_from_acc(", 2),
]


def test_the_twin_is_upstreams_kernel_with_the_listed_changes_only():
    upstream = collapse(upstream_kernel())
    for old, new, count in SUBSTITUTIONS:
        assert upstream.count(old) == count, (old, upstream.count(old))
        upstream = upstream.replace(old, new)
    twin = collapse(twin_kernel())
    # the twin's local helpers have their own names, and nothing else was edited
    assert twin == upstream, _first_difference(twin, upstream)


def _first_difference(a: str, b: str) -> str:
    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return f"twin: ...{a[max(0, i - 120):i + 120]}...\nexpected: ...{b[max(0, i - 120):i + 120]}..."


def test_the_helpers_are_a_verbatim_copy_of_upstreams():
    up = upstream_helpers()
    # what the twin leaves out: upstream's thread count, the asserts on it, and load_tile (load_tile_t instead)
    up = up.replace("static_assert(BT == 64 && kStateDim == 128);", "")
    up = up.replace("inline constexpr int kWarps        = 8;", "").replace(
        "inline constexpr int kThreads      = kWarps * 32;", "")
    up = up.replace("static_assert(kInverseWarps == 4 && kWarps * 16 == kStateDim);", "")
    up = up[: up.index("__device__ __forceinline__ void load_tile(")] + up[up.index("// One chunk's g and beta"):]
    text = TWIN_CU.read_text(encoding="utf-8")
    copy = text[text.index("// ---- copied from fused.cuh") : text.index("// ---- end of the copy")]
    assert collapse(copy) == collapse(up), _first_difference(collapse(copy), collapse(up))
    # and the twin does not include fused.cuh (its fused_kernel's host stub would be defined twice in sinfer_ops)
    assert '#include "ops/linear_attention/gated_delta_net/chunked/fused.cuh"' not in text


def test_the_twin_loaders_are_upstreams_with_the_twin_thread_count():
    up = collapse(upstream_helpers())
    load = up[up.index("__device__ __forceinline__ void load_tile("):]
    load = load[: load.index("} }") + 3]
    twin = collapse(TWIN_CU.read_text(encoding="utf-8"))
    mine = twin[twin.index("__device__ __forceinline__ void load_tile_t("):]
    mine = mine[: mine.index("} }") + 3]
    assert mine.replace("load_tile_t(", "load_tile(") == load
    assert "c += kThreads" in mine and "inline constexpr int kThreads = kWarps * 32;" in collapse(
        HEADER.read_text(encoding="utf-8"))


def test_upstream_code_the_twin_copies_is_pinned():
    got = {"fused_kernel": digest(upstream_kernel()), "helpers": digest(upstream_helpers()),
           "launch_fused": digest(upstream_launch())}
    assert got == PINS, f"upstream changed fused.cuh / fused.cu; re-copy the twin, re-run the GPU test: {got}"


def test_the_twin_launch_keeps_upstreams_checks():
    up = collapse(upstream_launch())
    tw = collapse(TWIN_CU.read_text(encoding="utf-8"))
    tw = tw[tw.index("cudaError_t launch(const up::fused_config& cfg) {"):]
    for check in ("v.check_shape()", "v.check_full_chunks()",
                  "if (cfg.valid_tokens < 0 || cfg.valid_tokens > cfg.L) { return cudaErrorInvalidValue; }",
                  "cfg.out == nullptr", "cfg.L / BT, cfg.valid_tokens ? cfg.valid_tokens : cfg.L);"):
        assert check in up and check in tw, check
    assert "v.check_grid(grid, 1)" in tw and "static_cast<std::int64_t>(kStrips) * cfg.H_v" in tw
    assert "strips_kernel<<<static_cast<unsigned>(grid), kThreads, smem_bytes, cfg.stream>>>" in tw
    assert "constexpr int smem_bytes = fz::smem_layout::bytes;" in tw


# ---------------------------------------------------------------------------------------------------- 3. wiring

def test_the_switch_is_not_silent_on_the_staged_route():
    # check_switch() runs before upstream picks the route, so at 2 it prints the scope line once per process; the
    # decision line of selected() follows only on the fused route.
    tw = collapse(TWIN_CU.read_text(encoding="utf-8"))
    assert ("void check_switch() { if (switch_value() != kStrips) return; static std::once_flag noted; "
            'std::call_once(noted, [] { std::fprintf(stderr, "%s\\n", scope_note(kStrips).c_str()); }); }') in tw
    assert "check_switch()" in LAUNCH_H.read_text(encoding="utf-8") and "scope_note()" in LAUNCH_H.read_text(
        encoding="utf-8")
    assert "chunked/launch.cu, launch_chunked" in LAUNCH_H.read_text(encoding="utf-8")


def test_the_hook_in_launch_cu():
    text = LAUNCH_CU.read_text(encoding="utf-8")
    assert '#include "surogate_fork/gdn_fused_strips_launch.h" // fork ledger T144' in text
    body = collapse(text)
    assert ("std::size_t workspace_bytes, cudaStream_t stream) { surogate_fork::gdn_fused_strips::check_switch(); "
            "if (fused_prefill(v.ne[1])) {") in body
    assert ("CUDA_CHECK(surogate_fork::gdn_fused_strips::selected(fused.H_v) ? "
            "surogate_fork::gdn_fused_strips::launch(fused) : chunked::launch_fused(fused)); return; }") in body
    assert text.count("fork ledger T144") == 3
    assert "chunked::launch_fused(fused)" in body and body.count("launch_fused") == 1


def test_build_wiring_and_gpu_entries():
    cmake = FORK_CMAKE.read_text(encoding="utf-8")
    assert 'target_sources(sinfer_ops PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/serve/gdn_fused_strips.cu")' in cmake
    assert '"${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-gdn-fused-strips.cpp"' in cmake
    assert "add_test(NAME sinfer_gdn_fused_strips_test COMMAND sinfer_gdn_fused_strips_test)" in cmake
    assert "add_test(NAME sinfer_gated_delta_net_fused_strips_on_test COMMAND sinfer_gated_delta_net_test)" in cmake
    assert 'ENVIRONMENT "SUROGATE_SERVE_GDN_PREFILL=fused;SUROGATE_FORK_SERVE_GDN_FUSED_STRIPS=2"' in cmake
    gpu = GPU_TEST.read_text(encoding="utf-8")
    assert "strips::launch(cfg) : chunked::launch_fused(cfg)" in gpu and "OK T144 cases" in gpu
    assert "return 77;" in gpu


def test_ledger_docs_and_card():
    ledger = tomllib.loads(LEDGER.read_text(encoding="utf-8"))
    topic = next(t for t in ledger["topic"] if t["id"] == "T144")
    assert topic["files"] == ["csrc/src/serve/ops/linear_attention/gated_delta_net/chunked/launch.cu"]
    for path in (HEADER, LAUNCH_H, TWIN_CU, GPU_TEST, Path(__file__)):
        assert str(path.relative_to(REPO)) in topic["fork_files"]
    assert SWITCH in topic["switch"]
    perf = PERFORMANCE.read_text(encoding="utf-8")
    assert "(ledger T144)" in perf and f"{SWITCH}=2" in perf and "待 RTX 5090 实测" in perf
    assert "| T144 |" in perf
    assert "### T144 " in SYNC.read_text(encoding="utf-8")
    card = tomllib.loads(EXPERIMENTS.read_text(encoding="utf-8"))
    mine = [e for e in card["experiment"] if e.get("topic") == "T144"]
    assert mine and all(e.get("b_expect") for e in mine if e.get("mode", "ab") == "ab")
    for e in mine:
        if e.get("mode", "ab") == "ab":
            assert e["b"]["env"][SWITCH] == "2" and e["b"]["env"]["SUROGATE_SERVE_GDN_PREFILL"] == "fused"
            assert e["a"]["env"]["SUROGATE_SERVE_GDN_PREFILL"] == "fused" and SWITCH not in e["a"]["env"]
            assert e.get("refute") and e["class"] == "identical"
            assert e["b_expect"] == [r"gdn fused strips \(ledger T144\): on, 2 CTAs"]


# ---------------------------------------------------------------------------------------------------- 4. float64 model

def bf16(x: np.ndarray) -> np.ndarray:
    """Round float64 to bf16 (round to nearest even), through float32 as the device does."""
    f = np.asarray(x, dtype=np.float32)
    u = f.view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32).astype(np.float64)


def solve_t(k: np.ndarray, gc: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """T = (I + strict_lower(beta_t exp(gc_t - gc_s) k_t.k_s))^-1 diag(beta), by forward substitution in a fixed
    order (rows ascending, columns ascending)."""
    n = k.shape[0]
    a = np.zeros((n, n))
    for t in range(n):
        for s in range(t):
            a[t, s] = beta[t] * np.exp(gc[t] - gc[s]) * float(np.dot(k[t], k[s]))
    inv = np.zeros((n, n))
    for t in range(n):
        inv[t, t] = 1.0
        for s in range(t):
            acc = 0.0
            for r in range(s, t):
                acc += a[t, r] * inv[r, s]
            inv[t, s] = -acc
    return inv * beta[None, :]


def chunk_model(rows: slice, q, k, v, g, beta, state, scale, chunk=64):
    """The fused kernel's algebra for the value rows `rows` of one head (S rows value, columns key), float64 with the
    kernel's two roundings: the state to bf16 at every chunk boundary and delta to bf16 before the update."""
    S = state[rows].copy()
    tokens = v.shape[0]
    out = np.zeros((tokens, S.shape[0]))
    for c0 in range(0, tokens, chunk):
        sl = slice(c0, c0 + chunk)
        kc, qc, vc, bc = k[sl], q[sl], v[sl][:, rows], beta[sl]
        gc = np.cumsum(g[sl])
        T = solve_t(kc, gc, bc)  # the shared part: the same for every strip
        decay = np.exp(gc)
        X = vc.T - (S @ kc.T) * decay[None, :]          # V - diag(exp(gc)) K S^T, value rows first
        delta = X @ T.T                                  # T (V - ...), transposed
        A = np.tril(np.exp(gc[:, None] - gc[None, :]) * (qc @ kc.T)) * scale
        out[sl] = (scale * (S @ qc.T) * decay[None, :] + delta @ A.T).T
        w = np.exp(gc[-1] - gc)
        S = np.exp(gc[-1]) * S + bf16(delta * w[None, :]) @ kc
        S = bf16(S)
    return out, S


def recurrent_reference(q, k, v, g, beta, state, scale):
    """The gated delta rule token by token, float64: S <- exp(g) S; S <- S + beta (v - S k) k^T; o = scale S q."""
    S = state.copy()
    out = np.zeros_like(v)
    for t in range(v.shape[0]):
        S = np.exp(g[t]) * S
        S = S + beta[t] * np.outer(v[t] - S @ k[t], k[t])
        out[t] = scale * (S @ q[t])
    return out, S


def inputs(seed, tokens=128, d=128, g_max=0.6):
    rng = np.random.default_rng(seed)
    q = bf16(rng.standard_normal((tokens, d)) / np.sqrt(d))
    k = rng.standard_normal((tokens, d))
    k = bf16(k / np.linalg.norm(k, axis=1, keepdims=True))
    v = bf16(rng.standard_normal((tokens, d)))
    g = -g_max * rng.random(tokens)
    beta = 0.02 + 0.96 * rng.random(tokens)
    state = bf16(0.3 * rng.standard_normal((d, d)))
    return q, k, v, g, beta, state, 1.0 / np.sqrt(d)


@pytest.mark.parametrize("seed", [1, 2])
def test_two_strips_give_the_unsplit_bits_in_a_fixed_order_model(seed):
    q, k, v, g, beta, state, scale = inputs(seed)
    out, S = chunk_model(slice(0, 128), q, k, v, g, beta, state, scale)
    parts = [chunk_model(slice(64 * s, 64 * s + 64), q, k, v, g, beta, state, scale) for s in range(2)]
    split_out = np.concatenate([p[0] for p in parts], axis=1)
    split_S = np.concatenate([p[1] for p in parts], axis=0)
    assert np.array_equal(split_out, out) and np.array_equal(split_S, S)
    # four warps of 16 rows inside a strip are independent too
    rows = [chunk_model(slice(16 * w, 16 * w + 16), q, k, v, g, beta, state, scale) for w in range(8)]
    assert np.array_equal(np.concatenate([r[1] for r in rows], axis=0), S)


def test_one_strips_state_does_not_reach_the_other_strip():
    q, k, v, g, beta, state, scale = inputs(3, g_max=0.02)  # weak decays: the bump survives both chunks
    out, S = chunk_model(slice(0, 128), q, k, v, g, beta, state, scale)
    bumped = state.copy()
    bumped[64:] += bf16(np.full((64, 128), 0.5))
    out2, S2 = chunk_model(slice(0, 128), q, k, v, g, beta, bumped, scale)
    assert np.array_equal(out2[:, :64], out[:, :64]) and np.array_equal(S2[:64], S[:64])
    assert not np.array_equal(S2[64:], S[64:])


def test_the_model_is_the_gated_delta_rule():
    q, k, v, g, beta, state, scale = inputs(4)
    ref_out, ref_S = recurrent_reference(q, k, v, g, beta, state, scale)
    out, S = chunk_model(slice(0, 128), q, k, v, g, beta, state, scale)
    # only the bf16 roundings (state per chunk, delta) separate the two
    assert np.max(np.abs(S - ref_S)) < 0.05 * np.max(np.abs(ref_S))
    assert np.max(np.abs(out - ref_out)) < 0.05 * np.max(np.abs(ref_out))


# MMA issue slots of one chunk (64 tokens) of one head, counted from fused.cuh's loops: a bf16 m16n8k16 (4,096 FLOP)
# and a tf32 m16n8k8 (2,048 FLOP, half the rate) take one slot each. block_gram<RB> runs j <= RB, so only the 10 causal
# 16x16 blocks of the 16 in K K^T and Q K^T are computed; T X and A delta run j <= n, 36 of the 64 m16n8 tiles.
BF16_FLOP, TF32_FLOP = 2 * 16 * 8 * 16, 2 * 16 * 8 * 8
STATE = (128 // 16) * (64 // 16) * 4      # S Q^T and S K^T of a warp's 16 rows: state_products
UPDATE = (64 // 16) * (128 // 16) * 2     # phase 3, S += (decayed delta)^T K
TX = sum(n + 1 for n in range(64 // 8))   # delta = T X, and again out += A delta (tf32)


def gram(rb):                             # block_gram<RB>: k over 128 / 16, j <= RB, two mma each
    return (128 // 16) * (rb + 1) * 2


def solve(rb):                            # inverse_role<RB>'s compute_off_diag<RB, J>: (RB - J) + 1 mma16 of 4 tf32
    return sum(((rb - j) + 1) * 4 for j in range(rb))


def test_flop_split_quoted_in_the_docs():
    cuh = collapse(FUSED_CUH.read_text(encoding="utf-8"))
    prep = collapse((CHUNKED / "prepare_wy_wu.cuh").read_text(encoding="utf-8"))
    assert cuh.count("for (int j = 0; j <= RB; ++j)") == 3       # block_gram and the two masking loops
    assert cuh.count("for (int j = 0; j <= n; ++j)") == 2        # T X and A delta: the lower triangle only
    assert "for (int k = MY_J; k < MY_W; ++k)" in prep
    # per chunk and head, in FLOP
    kkt = sum(gram(rb) for rb in range(4)) * BF16_FLOP           # K K^T; Q K^T the same
    shared = 2 * kkt + 0.17e6                                    # plus the solve, about (tensor part 0.13 M)
    rows = 8 * (STATE * BF16_FLOP + 2 * TX * TF32_FLOP + UPDATE * BF16_FLOP)
    assert round(kkt / 1e6, 2) == 0.66 and round(shared / 1e6, 2) == 1.48 and round(rows / 1e6, 1) == 7.5
    assert round(sum(solve(rb) for rb in range(4)) * TF32_FLOP / 1e6, 2) == 0.13
    # The busiest sub-partition, warps s and s + 4 on sub-partition s (the usual warp % 4 mapping); each phase
    # ends at a CTA barrier, so the phase's busiest sub-partition sets its time.
    def upstream(with_solve):
        p1 = max(STATE + gram(s) + with_solve * solve(s) + gram(s) + STATE for s in range(4))
        return p1 + 2 * 2 * TX + 2 * UPDATE
    def twin(with_solve):   # warp w: Q K^T block 3 - w, the state products, T block w
        p1 = max(gram(3 - s) + STATE + gram(s) + with_solve * solve(s) for s in range(4))
        return p1 + 2 * TX + UPDATE
    assert (upstream(1), twin(1), upstream(0), twin(0)) == (692, 380, 656, 344)
    assert round(twin(1) / upstream(1), 2) == 0.55 and round(twin(0) / upstream(0), 2) == 0.52
    # A warp's own phase-1 chain: upstream's longest is warp 3 (state, T block 3 with its solve), the twin's warp 3
    up_chain = max(max(STATE + gram(w) + solve(w), gram(w) + STATE) for w in range(4))
    tw_chain = max(gram(3 - w) + STATE + gram(w) + solve(w) for w in range(4))
    assert (up_chain, tw_chain) == (228, 244) and round(tw_chain / up_chain - 1, 2) == 0.07
    perf = PERFORMANCE.read_text(encoding="utf-8")
    section = perf[perf.index("## GDN 融合 prefill 按 value 行分成两条"):]
    section = section.split("\n## ", 1)[0]     # up to the next section, if any
    for quoted in ("0.66 M", "1.48 M", "7.5 M", "692", "380", "0.55", "0.52", "228", "244", "+7%"):
        assert quoted in section, quoted
    for stale in ("2.27 M", "8.4 M", "2.66 M", "1.62 M", "0.61", "1.05 M", "1.3 M"):
        assert stale not in section, stale
    ledger = LEDGER.read_text(encoding="utf-8")
    topic = ledger[ledger.index('id = "T144"'):]
    topic = topic[:topic.index("[[topic]]")] if "[[topic]]" in topic else topic
    for stale in ("2.27 MFLOP", "2.66 MFLOP", "0.61", "included from fused.cuh"):
        assert stale not in topic, stale
    assert "0.55" in topic and "copied verbatim from fused.cuh" in topic
