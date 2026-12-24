"""Ledger topic T129 (longest-first start order of the causal prompt attention tiles), runnable without a GPU.

gqa_attention_prefill_bf16_kernel takes its query tile from blockIdx.x and its head from blockIdx.y; the GPU starts
CTAs x fastest, so the longest causal tiles of the last head start last. SUROGATE_SERVE_GQA_PROMPT_ORDER=lpt reads the
same grid through surogate_fork::prompt_order::tile_of (fork/native/include/surogate_fork/prompt_tile_order.h):
longest tiles first, heads next to each other. A CTA computes only from its (tile, head, slice), and the map is a
bijection of the grid, so the outputs are bit-identical; only the start order changes.

What runs here: the map itself (bijection, longest-first order, the switch parser) compiled from the header with the
host compiler; the kernel and launcher hooks; the tail model (fork/native/bench/prompt-tile-order/simulate.py), which
must never prefer the ascending order. The register count that sets CTAs per SM is read from the sm_120a build
(fork/docs/performance.md, T129); speed is GPU-unverified (fork/card/experiments.toml).
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
HEADER = REPO / "fork/native/include/surogate_fork/prompt_tile_order.h"
KERNEL = REPO / "csrc/src/serve/ops/kernel/gqa_attention_prefill_bf16.cuh"
LAUNCHER = REPO / "csrc/src/serve/ops/launcher/gqa_attention_prefill.cu"
SIMULATOR = REPO / "fork/native/bench/prompt-tile-order/simulate.py"

PROBE = r"""
#include "surogate_fork/prompt_tile_order.h"
#include <cstdio>
#include <vector>
namespace po = surogate_fork::prompt_order;
int main() {
    int failures = 0;
    for (unsigned gx = 1; gx <= 70; ++gx) {
        for (unsigned gy = 1; gy <= 40; ++gy) {
            std::vector<int> seen(gx * gy, 0);
            int previous_block = 1 << 30;
            for (unsigned by = 0; by < gy; ++by) {
                for (unsigned bx = 0; bx < gx; ++bx) {
                    const po::Tile asc = po::tile_of(po::kAscending, bx, by, gx, gy);
                    failures += asc.q_block != int(bx) || asc.q_head != int(by);
                    const po::Tile t = po::tile_of(po::kLongestFirst, bx, by, gx, gy);
                    failures += t.q_block < 0 || t.q_block >= int(gx) || t.q_head < 0 || t.q_head >= int(gy);
                    if (t.q_block >= 0 && t.q_block < int(gx) && t.q_head >= 0 && t.q_head < int(gy)) {
                        ++seen[t.q_block * gy + t.q_head];
                    }
                    // in start order (x fastest) the tile index never grows, and the heads of a tile are adjacent
                    failures += t.q_block > previous_block;
                    previous_block = t.q_block;
                    const unsigned linear = bx + by * gx;
                    failures += t.q_head != int(linear % gy);
                    failures += po::tile_of(7, bx, by, gx, gy).q_block != int(bx);  // unknown order: ascending
                }
            }
            for (int s : seen) failures += s != 1;
        }
    }
    failures += po::parse_order(nullptr) != po::kAscending;
    failures += po::parse_order("lpt") != po::kLongestFirst;
    failures += po::parse_order("asc") != po::kAscending;
    failures += po::parse_order("LPT") != po::kAscending;
    failures += po::parse_order("1") != po::kAscending;
    po::set_prompt_tile_order(po::kLongestFirst);
    failures += po::tile_order() != po::kLongestFirst;
    po::set_prompt_tile_order(5);
    failures += po::tile_order() != po::kAscending;
    std::printf("failures %d\n", failures);
    return failures != 0;
}
"""


def test_the_map_is_a_longest_first_bijection(tmp_path):
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("needs a C++17 compiler")
    source = tmp_path / "probe.cpp"
    source.write_text(PROBE, encoding="utf-8")
    binary = tmp_path / "probe"
    result = subprocess.run(
        [compiler, "-std=c++17", "-O1", f"-I{REPO / 'fork/native/include'}", str(source), "-o", str(binary)],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60, env={"PATH": os.environ["PATH"]})
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.strip() == "failures 0"


def collapse(text: str) -> str:
    return " ".join(re.sub(r"//[^\n]*", " ", text).split())


def test_the_kernel_reads_its_tile_through_the_map():
    text = collapse(KERNEL.read_text(encoding="utf-8"))
    assert '#include "surogate_fork/prompt_tile_order.h"' in KERNEL.read_text(encoding="utf-8")
    # T142 appends its workspace argument after the order
    assert (
        "GqaBlockMask block_mask = GqaBlockMask{}, int tile_order = 0 /* ledger T129 */, "
        "surogate_fork::prompt_kv_split::Args kv_split = {} /* fork ledger T142 */) {" in text
    )
    assert (
        "const auto fork_tile = surogate_fork::prompt_order::tile_of(Sparse ? 0 : tile_order, blockIdx.x, blockIdx.y, "
        "gridDim.x, gridDim.y); const int q_block = fork_tile.q_block; const int q_head = fork_tile.q_head;" in text
    )
    # nothing else in the kernel reads blockIdx.x or blockIdx.y
    body = text[text.index("void gqa_attention_prefill_bf16_kernel(") :]
    body = body[: body.index("const int d_out0")]
    assert "static_cast<int>(blockIdx.x)" not in body and "static_cast<int>(blockIdx.y)" not in body
    rest = text[text.index("const int d_out0") :]
    rest = rest[: rest.index("template", 1)] if "template" in rest[1:] else rest
    assert "blockIdx.x" not in rest and "blockIdx.y" not in rest


def test_every_bf16_and_e4m3_prompt_launch_passes_the_order_and_the_int8_one_does_not():
    text = collapse(LAUNCHER.read_text(encoding="utf-8"))
    # three upstream launches and T142's split launch of the e4m3 Q K^T kernel
    assert text.count("surogate_fork::prompt_order::tile_order()") == 4
    i8 = text[text.index("gqa_attention_prefill_i8_kernel<Geometry, Metadata> <<<") :]
    i8 = i8[: i8.index(");") + 2]
    assert "tile_order" not in i8


def test_the_tail_model_never_prefers_ascending():
    result = subprocess.run([sys.executable, "-I", str(SIMULATOR)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    rows = [line.split() for line in result.stdout.splitlines()[1:] if line.strip()]
    assert rows
    for row in rows:
        assert float(row[-1]) <= 1.0, row


BENCH = REPO / "csrc/src/testing/serve/bench/ops/causal_softmax_attention_bench.cu"
CATALOG = REPO / "fork/card/experiments.toml"
PERFORMANCE = REPO / "fork/docs/performance.md"


def bench_geometries() -> set[str]:
    """The --geometry values the bench's parser accepts; any other value exits 2 through usage()."""
    text = BENCH.read_text(encoding="utf-8")
    parser = text[text.index('argument == "--geometry"') :]
    parser = parser[: parser.index('argument == "--kv-dtype"')]
    accepted = set(re.findall(r'value == "([^"]+)"', parser))
    assert "d128-h32-kv8" in accepted, accepted
    return accepted


def test_every_t129_bench_geometry_is_one_the_bench_accepts():
    import tomllib

    accepted = bench_geometries()
    catalog = tomllib.loads(CATALOG.read_text(encoding="utf-8"))
    workload = catalog["workload"]["attention-prompt-bench"]
    used = {workload["vars"]["geometry"]}
    experiments = [e for e in catalog["experiment"] if e.get("workload") == "attention-prompt-bench"]
    assert experiments
    for experiment in experiments:
        geometry = experiment.get("vars", {}).get("geometry", workload["vars"]["geometry"])
        if geometry == "{g}":
            used |= set(experiment["matrix"]["g"])
        else:
            used.add(geometry)
    doc = PERFORMANCE.read_text(encoding="utf-8")
    section = doc[doc.index("## prompt 注意力的 tile 从最长的开始（ledger T129）") :]
    end = section.find("\n## ", 1)
    section = section if end < 0 else section[:end]
    # every geometry name in the section, in the commands and in the pass criteria
    documented = set(re.findall(r"\bd\d+-h\d+-kv\d+\b", section))
    assert documented
    used |= documented
    assert used <= accepted, sorted(used - accepted)
