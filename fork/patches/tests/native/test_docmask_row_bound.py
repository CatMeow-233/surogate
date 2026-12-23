"""Ledger topic T116 (flash attention under cap-and-pad launched with max_seqlen = T instead of B*T), no GPU.

Under a full-step CUDA graph with packed documents, GraphExecutor::set_doc_masking pins max_seqlen to the
token count B*T, so FlashAttention-2's grids are B times taller than any document can be: rows of T at most,
since documents never cross a row (T17). surogate_fork/docmask_row_bound.h launches the placeholder as T; the
dispatch in flash_attention.cpp calls it for the forward and the backward.

The probe compiles the header with T17's scanner (surogate_fork/doc_mask_staging.h) and checks, on random
per-row packings padded to a cap as train_step_graphed stages them:
- the switch and the classification (placeholder -> T, eager values unchanged, anything else passed through);
- every FA2 thread block that finds rows or keys under B*T is launched under T, and no other is (forward,
  dot_do_o and convert_dQ grids over kBlockM, the atomic and T115 grids over kBlockN, the split path's key-block
  loop): the same work in the same blocks, hence the same bits; launched blocks shrink by B times;
- the pins: both dispatch sites call the header with the chunk-mode exclusion.
Kernel timings are GPU-unverified; the 5090 check is fork/card/experiments.toml T116-*.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
INCLUDE = REPO / "fork/native/include"
FLASH_ATTENTION = REPO / "csrc/src/runtime/attention/flash_attention.cpp"
GRAPH_EXECUTOR = REPO / "csrc/src/runtime/executor/graph_executor.cpp"
PROFILE = REPO / "csrc/src/runtime/executor/causal_lm_execution_profile.cpp"

PROBE = r"""
#include <cstdio>
#include <random>
#include <set>
#include <tuple>
#include <vector>
#include "surogate_fork/doc_mask_staging.h"
#include "surogate_fork/docmask_row_bound.h"
namespace rb = surogate_fork::docmask_row_bound;
namespace dm = surogate_fork::doc_mask;

using Block = std::tuple<int, int>;  // (tile index within the document, document slot)
// FA2's rule: a thread block (tile m, document b) of a grid over `tile` rows has work iff m * tile < len_b.
static void blocks(const std::vector<int>& cu, int max_seqlen, int tile, std::set<Block>* work, long* launched) {
    const int docs = static_cast<int>(cu.size()) - 1;
    const int m_blocks = (max_seqlen + tile - 1) / tile;
    *launched += static_cast<long>(m_blocks) * docs;
    for (int b = 0; b < docs; ++b)
        for (int m = 0; m < m_blocks; ++m)
            if (m * tile < cu[b + 1] - cu[b]) work->insert({m, b});
}
// The split path's loop: split s visits key blocks s, s+S, ... below ceil(seqlen_k / kBlockN).
static std::set<Block> split_visits(const std::vector<int>& cu, int seqlen_k, int kBlockN, int S) {
    std::set<Block> v;
    const int docs = static_cast<int>(cu.size()) - 1;
    for (int b = 0; b < docs; ++b)
        for (int s = 0; s < S; ++s)
            for (int n = s; n < (seqlen_k + kBlockN - 1) / kBlockN; n += S)
                if (n * kBlockN < cu[b + 1] - cu[b]) v.insert({n, b});
    return v;
}

int main() {
    int bad = 0;
    bad += rb::parse_switch(nullptr) != true;
    bad += rb::parse_switch("1") != true;
    bad += rb::parse_switch("0") != false;
    bad += rb::classify(true, true, 4096, 2048, 4096) != rb::Kind::RowBound;
    bad += rb::classify(true, true, 1900, 2048, 4096) != rb::Kind::Unchanged;
    bad += rb::classify(true, true, 2048, 2048, 2048) != rb::Kind::Unchanged;   // B = 1
    bad += rb::classify(true, true, 3000, 2048, 4096) != rb::Kind::Anomaly;
    bad += rb::classify(false, true, 4096, 2048, 4096) != rb::Kind::Unchanged;
    bad += rb::classify(true, false, 4096, 2048, 4096) != rb::Kind::Unchanged;  // dense or chunked
    bad += rb::launch_max_seqlen(true, true, 3000, 2048, 4096) != 3000;
    bad += rb::launch_max_seqlen(true, true, 8192, 2048, 8192) != 2048;

    std::mt19937 rng(116);
    long launched_pad = 0, launched_row = 0, cases = 0;
    for (int trial = 0; trial < 400; ++trial) {
        const int B = 1 + static_cast<int>(rng() % 8);
        const int T = 128 * (1 + static_cast<int>(rng() % 24));
        std::vector<int> pos(static_cast<size_t>(B) * T);
        for (int b = 0; b < B; ++b) {
            int p = 0;
            for (int t = 0; t < T; ++t) {
                if (t > 0 && rng() % 300 == 0) p = 0;  // document boundary
                pos[static_cast<size_t>(b) * T + t] = p++;
            }
        }
        const dm::MicroStepDocuments docs = dm::scan_micro_step_documents(pos.data(), B, T);
        // Cap-and-pad: cap = next power of two >= docs, trailing slots = B*T (empty documents).
        int cap = 1;
        while (cap < docs.num_docs()) cap <<= 1;
        std::vector<int> cu(docs.cu_seqlens.begin(), docs.cu_seqlens.end());
        while (static_cast<int>(cu.size()) < cap + 1) cu.push_back(B * T);
        for (size_t i = 0; i + 1 < cu.size(); ++i)
            if (cu[i + 1] - cu[i] > T) ++bad;  // the invariant the bound rests on
        const int pad_max = B * T;
        const int row_max = rb::launch_max_seqlen(true, true, pad_max, T, B * T);
        if (row_max != (B > 1 ? T : B * T)) ++bad;
        for (int tile : {32, 64, 128}) {
            std::set<Block> w_pad, w_row;
            long l_pad = 0, l_row = 0;
            blocks(cu, pad_max, tile, &w_pad, &l_pad);
            blocks(cu, row_max, tile, &w_row, &l_row);
            if (w_pad != w_row) ++bad;
            if (l_row * B != l_pad && B > 1 && T % tile == 0) ++bad;
            launched_pad += l_pad;
            launched_row += l_row;
        }
        for (int S : {1, 2, 4}) {
            if (split_visits(cu, pad_max, 64, S) != split_visits(cu, row_max, 64, S)) ++bad;
        }
        ++cases;
    }
    std::printf("cases %ld: launched blocks %ld under B*T, %ld under T (%.2fx fewer)\n", cases, launched_pad,
                launched_row, double(launched_pad) / double(launched_row));
    std::printf("%s\n", bad ? "ROW BOUND FAILED" : "ROW BOUND OK");
    return bad ? 1 : 0;
}
"""


def test_row_bound_launches_the_same_work(tmp_path):
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("needs a C++17 compiler")
    src = tmp_path / "probe.cpp"
    src.write_text(PROBE, encoding="utf-8")
    exe = tmp_path / "probe"
    subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Werror", f"-I{INCLUDE}", str(src), "-o", str(exe)], check=True,
                   capture_output=True, text=True)
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0 and "ROW BOUND OK" in run.stdout, run.stdout + run.stderr
    ratio = float(re.search(r"\(([0-9.]+)x fewer\)", run.stdout).group(1))
    assert ratio > 2.0, run.stdout


def test_dispatch_sites_pinned():
    text = FLASH_ATTENTION.read_text(encoding="utf-8")
    call = ("params.max_doc_seqlen = surogate_fork::docmask_row_bound::launch_max_seqlen(\n"
            "        mCuSeqlensGpu != nullptr && !sequence_chunk_active(), mMaxDocSeqlen, static_cast<int>(mT), mTotalDocTokens);")
    assert text.count(call) == 2, "forward and backward dispatch"
    assert "params.max_doc_seqlen = mMaxDocSeqlen;" not in text
    assert '#include "surogate_fork/docmask_row_bound.h"  // fork T116' in text


def test_upstream_facts_the_bound_rests_on():
    # Cap-and-pad pins max_seqlen and total_q to B*T (the placeholder the header recognises) ...
    ge = GRAPH_EXECUTOR.read_text(encoding="utf-8")
    assert re.search(r"effective_num_docs = mDocMaskingPadMaxDocs;\s*effective_max_seqlen = total_q;\s*effective_total_q = total_q;", ge)
    # ... and documents restart at every row start in the scan that builds cu_seqlens.
    prof = PROFILE.read_text(encoding="utf-8")
    assert "int doc_start = b * T;" in prof
    assert "const int last_len = (b + 1) * T - doc_start;" in prof
