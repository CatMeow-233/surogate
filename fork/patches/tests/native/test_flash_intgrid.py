"""Ledger topic T115 (integer-grid dQ for the deterministic FlashAttention-2 varlen backward), without a GPU.

SUROGATE_FORK_FLASH_DQ_INTGRID=1|auto selects the attention backend flash_varlen_intgrid for deterministic
backward calls: FA2's sequence-parallel kernel on its full grid (one thread block per key block) whose dQ
epilogue adds round_to_nearest(partial * 2^e_row) with int32 atomics instead of fp32 ones, so the sum does not
depend on the order of the adds. The arithmetic is fork/native/include/surogate_fork/flash_intgrid_arith.h.

- host check (fork/native/tests/host/flash_intgrid_check.cpp, built here with g++): the bound of every row
  holds also for adversarial rows (no int32 overflow), the integer sum and the converted value equal the exact
  sum of the same fp32 partials within C/2 grid steps (plus the conversion's fp32 rounding), also on rows of a
  16k-token document (C = 256), the sum is identical for every order of the adds while fp32 sums are not, the
  bf16 dQ is as close to an fp64 oracle as the fp32 sum in order (worst row and mean), and special rows (zero,
  NaN, Inf, huge) go to NaN or a clamped scale as documented;
- tile check (fork/native/tests/host/flash_intgrid_tile_check.cpp, built against the fetched FA2 and CUTLASS
  headers): with FA2's real kernel traits of all eight units, the epilogue (scale by the value's MMA row, add
  at FA2's address) and the conversion (read FA2's address as the MMA element) reproduce every dQ element bit
  for bit; FA2's accumulator holds the tile permuted, so the row-major mapping of the first version is wrong;
- the plan header: switch values, which geometries `auto` takes, scratch bytes against the split path's and the
  launch counts for the roadmap's 24k+8k row;
- the configure step's patch (fork/native/cmake/flash_intgrid.cmake) run with cmake -P on a fetched FA2 copy
  (FORK_FC_DEPS or csrc/build*/_deps): exactly one anchor, and the copy differs from FA2's file only there;
- pins: the backend's registration and conditions, the launch order, the stack bound and the CMake wiring.

The kernels are compiled for sm_120a in the session that wrote them (registers and spills: fork/docs/performance.md);
nothing here runs them. Speed and bits on a GPU: fork/card/experiments.toml T115-*.
"""

import difflib
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
INCLUDE = REPO / "fork/native/include"
HOST = REPO / "fork/native/tests/host/flash_intgrid_check.cpp"
TILE_HOST = REPO / "fork/native/tests/host/flash_intgrid_tile_check.cpp"
CMAKE_MODULE = REPO / "fork/native/cmake/flash_intgrid.cmake"
FORK_NATIVE_CMAKE = REPO / "fork/native/cmake/fork_native.cmake"
SRC = REPO / "fork/native/src/flash_intgrid"
BACKEND = SRC / "backend_flash_intgrid.cpp"
CUH = SRC / "flash_intgrid_bwd.cuh"
API = SRC / "flash_intgrid_api.cu"
FLASH_ATTENTION = REPO / "csrc/src/runtime/attention/flash_attention.cpp"
ATTENTION_BACKEND = REPO / "csrc/src/runtime/attention/attention_backend.h"


def _cxx():
    return os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")


def _build_and_run(tmp_path: Path, source: Path | str, name: str) -> str:
    cxx = _cxx()
    if cxx is None:
        pytest.skip("needs a C++17 compiler")
    if isinstance(source, str):
        src = tmp_path / f"{name}.cpp"
        src.write_text(source, encoding="utf-8")
    else:
        src = source
    exe = tmp_path / name
    subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{INCLUDE}", str(src), "-o", str(exe)],
                   check=True, capture_output=True, text=True)
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stdout + run.stderr
    return run.stdout


def test_host_check_against_fp64_oracle(tmp_path):
    out = _build_and_run(tmp_path, HOST, "flash_intgrid_check")
    assert "ALL CHECKS PASSED (0 failures)" in out, out
    fit = float(re.search(r"fit: max sum\|x\|\*2\^e = ([0-9.]+)", out).group(1))
    assert fit < 1 / 1.96, out
    ratio = float(re.search(r"adversarial: max sum\|x\| / \(a\*b\*c\) = ([0-9.]+)", out).group(1))
    assert 0.9 < ratio <= 2.04, out
    assert re.search(r"int sums never", out), out
    grid = re.search(r"grid: max \|int sum - exact partial sum\| = ([0-9.]+) x \(C/2 grid steps\), rows up to C = (\d+)", out)
    assert grid and float(grid.group(1)) <= 1.0 and int(grid.group(2)) >= 256, out
    conv = float(re.search(r"convert: max \|dQ before bf16 - exact partial sum \* scale\| = ([0-9.]+) x", out).group(1))
    assert conv <= 1.0, out
    mean = re.search(r"fp64: mean \|dQ - oracle\| over all elements: intgrid \S+, fp32 in order \S+ \(ratio ([0-9.]+)\)", out)
    assert mean and float(mean.group(1)) <= 1.01, out
    # Section 7: on long documents with diffuse heads and K outlier channels the grid's rounding is the larger error,
    # growing with the length (the numbers fork/docs/performance.md quotes for T115; host emulation, not a GPU run)
    # and with the head dim at the same length (hdim 256 runs kBlockN 32, twice the adds of hdim 128).
    lines = list(re.finditer(r"long document L=(\d+) D=(\d+) kBlockN=\d+ K channels x(\d+): .*\(ratio ([0-9.]+)\)"
                             r".*; largest \|int sum\| (\S+) of 2\^31", out))
    long = {(int(m.group(1)), int(m.group(2)), float(m.group(3))): float(m.group(4)) for m in lines}
    assert len(long) == 8, out
    assert long[(4096, 128, 20.0)] < 1.3 and long[(32768, 128, 1.0)] < 1.3, long
    assert 1.2 < long[(16384, 128, 20.0)] < 2.0, long
    assert 2.5 < long[(32768, 128, 20.0)] < 5.0, long
    assert 5.0 < long[(65536, 128, 20.0)] < 12.0, long
    assert 3.0 < long[(16384, 256, 20.0)] < 6.0, long
    assert 5.0 < long[(32768, 256, 20.0)] < 11.0, long
    assert 10.0 < long[(65536, 256, 20.0)] < 30.0, long
    for (length, hdim, _), ratio in long.items():  # at one length the larger head dim is the larger error
        if hdim == 256:
            assert ratio > long[(length, 128, 20.0)], long
    # the int32 accumulator stays far from overflow (the measured largest |int sum| as a fraction of 2^31)
    assert max(float(m.group(5)) for m in lines) < 1e-3, out


def test_host_check_catches_a_planted_grid_error(tmp_path):
    """A conversion off by 64 grid steps (the first version of the host check passed one off by 1024) fails."""
    text = HOST.read_text(encoding="utf-8")
    needle = "const float conv = fi::convert_value(isum32, inv, p.scale);"
    assert needle in text
    mutant = tmp_path / "flash_intgrid_check_mutant.cpp"
    mutant.write_text(text.replace(needle, "const float conv = fi::convert_value(isum32 + ((d % 2) ? 64 : -64), inv, p.scale);"),
                      encoding="utf-8")
    cxx = _cxx()
    if cxx is None:
        pytest.skip("needs a C++17 compiler")
    exe = tmp_path / "mutant"
    subprocess.run([cxx, "-std=c++17", "-O2", f"-I{INCLUDE}", str(mutant), "-o", str(exe)], check=True,
                   capture_output=True, text=True)
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
    assert run.returncode != 0 and "converted value off by" in run.stdout, run.stdout


def _cuda_include_dirs() -> list[Path]:
    homes = [os.environ.get(k) for k in ("CUDA_HOME", "CUDA_PATH")]
    nvcc = shutil.which("nvcc")
    if nvcc:
        homes.append(str(Path(nvcc).resolve().parents[1]))
    for home in homes:
        if home and (Path(home) / "include/cuda_runtime_api.h").exists():
            inc = Path(home) / "include"
            return [inc] + ([inc / "cccl"] if (inc / "cccl").is_dir() else [])
    return []


def test_tile_mapping_with_fa2_traits(tmp_path):
    """The epilogue and conversion mapping (flash_intgrid_tile.h) against FA2's real kernel traits."""
    src = _fa2_kernel_header()
    cuda = _cuda_include_dirs()
    cxx = _cxx()
    if src is None or not cuda or cxx is None:
        pytest.skip("needs a fetched FlashAttention source, the CUDA headers (CUDA_HOME or nvcc) and a C++17 compiler")
    fa2_src = src.parent
    cutlass = src.parents[3].parent / "cutlass-src/include"
    if not cutlass.is_dir():
        pytest.skip("needs the fetched CUTLASS headers next to the FlashAttention source")
    exe = tmp_path / "tile_check"
    flags = [f"-I{d}" for d in cuda] + [f"-I{fa2_src}", f"-I{cutlass}", f"-I{SRC}", f"-I{INCLUDE}"]
    subprocess.run([cxx, "-std=c++17", "-O2", *flags, str(TILE_HOST), "-o", str(exe)], check=True, capture_output=True,
                   text=True)
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0 and "TILE CHECK PASSED (0 failures)" in run.stdout, run.stdout + run.stderr
    units = re.findall(r"tile (hdim\d+) \((\d+)x(\d+), \d+ threads\): (\d+) of (\d+) elements exact; "
                       r"first-version mapping wrong at (\d+) of (\d+)", run.stdout)
    assert [u[0] for u in units] == ["hdim64", "hdim96", "hdim128", "hdim256"], run.stdout
    for _, _, _, exact, total, old_wrong, old_total in units:
        assert exact == total and int(total) > 0, run.stdout
        assert int(old_wrong) > int(old_total) // 2, run.stdout  # the row-major reading is wrong almost everywhere
    # The check runs the traits of the eight units.
    text = TILE_HOST.read_text(encoding="utf-8")
    for t in ("Flash_bwd_kernel_traits<64, 64, 128, 8, 2, 4, 4, true, false, T>",
              "Flash_bwd_kernel_traits<96, 64, 128, 8, 2, 4, 4, true, false, T>",
              "Flash_bwd_kernel_traits<128, 64, 64, 8, 4, 2, 2, true, false, T>",
              "Flash_bwd_kernel_traits<256, 64, 32, 8, 4, 1, 2, true, true, T>"):
        assert t in text, t


PLAN_PROBE = r"""
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include "surogate_fork/flash_intgrid.h"
namespace fi = surogate_fork::flash_intgrid;
// attention_backend.h's split rule (pinned against the source by the test).
static long stride(long rows, long T, long Hq, long Hs) { return (rows * T + 128) * Hq * fi::rounded_head_dim(Hs) * 4; }
static int max_splits(long rows, long T, long Hq, long Hs) {
    return (int)std::min<long>(4, std::max(1L, (512L << 20) / std::max(1L, stride(rows, T, Hq, Hs))));
}
static int splits(long rows, long T, long Hq, long Hs, int sms) {
    long rh = std::max(1L, rows * Hq);
    return (int)std::clamp<long>((sms + rh - 1) / rh, 1, max_splits(rows, T, Hq, Hs));
}
int main() {
    int bad = 0;
    bad += fi::parse_switch(nullptr) != fi::Mode::Off;
    bad += fi::parse_switch("0") != fi::Mode::Off;
    bad += fi::parse_switch("1") != fi::Mode::Always;
    bad += fi::parse_switch("auto") != fi::Mode::Auto;
    bad += fi::parse_switch("yes") != fi::Mode::Off;
    bad += fi::head_dim_supported(80) != true;
    bad += fi::head_dim_supported(72) != true;
    bad += fi::head_dim_supported(100) != false;
    bad += fi::head_dim_supported(264) != false;
    // The unit's tile must be as wide as the accumulator row: FA2 runs 32 and 136..192 with other kernels.
    bad += fi::head_dim_supported(32) != false;
    bad += fi::head_dim_supported(40) != true;
    bad += fi::head_dim_supported(136) != false;
    bad += fi::head_dim_supported(160) != false;
    bad += fi::head_dim_supported(192) != false;
    bad += fi::head_dim_supported(200) != true;
    bad += fi::head_dim_supported(256) != true;
    for (int hs = 8; hs <= 256; hs += 8)
        if (fi::head_dim_supported(hs) && fi::rounded_head_dim(hs) != fi::kernel_head_dim(hs)) ++bad;
    // geometry: rows, T, Hq, Hkv, Hs
    struct G { const char* name; long rows, T, Hq, Hkv, Hs; } gs[] = {
        {"D0.6 2x2048", 2, 2048, 16, 8, 128}, {"0.6B 1x32768", 1, 32768, 16, 8, 128},
        {"8B 1x32768", 1, 32768, 32, 8, 128}, {"0.6B 1x16384", 1, 16384, 16, 8, 128},
        {"0.6B 1x8192", 1, 8192, 16, 8, 128},
    };
    for (const G& g : gs) {
        const int ms = max_splits(g.rows, g.T, g.Hq, g.Hs);
        const int s = splits(g.rows, g.T, g.Hq, g.Hs, 170);
        const bool autot = fi::takes(fi::Mode::Auto, ms, 4);
        const fi::Scratch sc = fi::scratch(g.rows * g.T, 2, g.Hq, g.Hkv, g.Hs);
        const long split_dq = (long)s * (g.rows * g.T + 256) * g.Hq * fi::rounded_head_dim(g.Hs) * 4;
        const long intgrid = sc.dq_accum * 4 + sc.row_scale * 4 + sc.kv_bound * 4;
        std::printf("geometry %s: splits %d (cap %d) auto=%d split-dq MiB %.1f intgrid MiB %.1f\n", g.name, s, ms,
                    autot ? 1 : 0, split_dq / 1048576.0, intgrid / 1048576.0);
        if (fi::takes(fi::Mode::Always, ms, 4) != true) ++bad;
        if (fi::takes(fi::Mode::Off, ms, 4) != false) ++bad;
    }
    // The roadmap's packed row: documents 24576 + 8192 in one 32768-token row, 0.6B heads, hdim 128.
    const int L0 = 24576, L1 = 8192, Hq = 16;
    const fi::Tile t = fi::tile_for(128);
    const fi::Launches l = fi::launches(L0, 2, Hq, 8, 128);  // eager: max_seqlen = the longest document
    const long work = (long)((L0 + t.block_n - 1) / t.block_n + (L1 + t.block_n - 1) / t.block_n) * Hq;
    std::printf("24k+8k: split path %d x 2 docs x %d heads = %d thread blocks; intgrid grid %ld (%ld with keys)\n",
                splits(1, 32768, Hq, 128, 170), Hq, splits(1, 32768, Hq, 128, 170) * 2 * Hq, l.main_blocks, work);
    std::printf("tile hdim128 %dx%d\n", t.block_m, t.block_n);
    std::printf("%s\n", bad ? "PLAN FAILED" : "PLAN OK");
    return bad ? 1 : 0;
}
"""


def test_plan_header(tmp_path):
    out = _build_and_run(tmp_path, PLAN_PROBE, "plan")
    assert "PLAN OK" in out, out
    rows = dict(re.findall(r"geometry (.+?): (splits .*)", out))
    # auto takes exactly the scratch-bound geometries (long rows), not D0.6's 2x2048
    assert "auto=0" in rows["D0.6 2x2048"] and "splits 4 (cap 4)" in rows["D0.6 2x2048"], out
    for name in ("0.6B 1x32768", "8B 1x32768", "0.6B 1x16384"):
        assert "auto=1" in rows[name], out
    assert "splits 1 (cap 1)" in rows["0.6B 1x32768"], out
    m = re.search(r"24k\+8k: split path 1 x 2 docs x 16 heads = 32 thread blocks; intgrid grid (\d+) \((\d+) with keys\)", out)
    assert m and int(m.group(1)) == 384 * 2 * 16 and int(m.group(2)) == (384 + 128) * 16, out


def test_split_rule_pinned():
    """The probe's copy of the split rule matches attention_backend.h."""
    text = ATTENTION_BACKEND.read_text(encoding="utf-8")
    assert "constexpr int kFlashVarlenMaxDqSplits = 4;" in text
    assert "constexpr long kFlashVarlenDqScratchBudget = 512L << 20;" in text
    assert "return (rows * T + 128) * Hq * Hs_rounded * static_cast<long>(sizeof(float));" in text
    assert "const long fill = (std::max(1, sm_count) + rows_heads - 1) / rows_heads;" in text


def _fa2_kernel_header() -> Path | None:
    roots = [Path(os.environ["FORK_FC_DEPS"])] if os.environ.get("FORK_FC_DEPS") else []
    roots += sorted(REPO.glob("csrc/build*/_deps"))
    for root in roots:
        p = root / "flash_attn-src/csrc/flash_attn/src/flash_bwd_kernel.h"
        if p.exists():
            return p
    return None


def test_configure_patch_on_fetched_fa2(tmp_path):
    src = _fa2_kernel_header()
    cmake = shutil.which("cmake")
    if src is None or cmake is None:
        pytest.skip("needs cmake and a fetched FlashAttention source (FORK_FC_DEPS or csrc/build*/_deps)")
    out = tmp_path / "flash_bwd_kernel_intgrid.h"
    script = tmp_path / "gen.cmake"
    script.write_text(
        f'set(SUROGATE_FORK_NATIVE_DIR "{REPO / "fork/native"}")\n'
        f'include("{CMAKE_MODULE}")\n'
        f'surogate_fork_write_flash_intgrid_kernel("{src}" "{out}")\n',
        encoding="utf-8",
    )
    run = subprocess.run([cmake, "-P", str(script)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    original = src.read_text(encoding="utf-8").splitlines()
    patched = out.read_text(encoding="utf-8").splitlines()
    assert patched[3] == "#define SUROGATE_FORK_FLASH_INTGRID_PATCHED 1"
    body = patched[4:]
    # Exactly the two-line atomicAdd block (with its #pragma unroll) became one call; every other line is FA2's.
    ops = [op for op in difflib.SequenceMatcher(a=original, b=body, autojunk=False).get_opcodes() if op[0] != "equal"]
    assert len(ops) == 1 and ops[0][0] == "replace", ops
    _, i1, i2, j1, j2 = ops[0]
    assert [line.strip() for line in original[i1:i2]] == [
        "#pragma unroll",
        "for (int i = 0; i < size(acc_dq); ++i) { atomicAdd(&tdQgdQaccum(i), acc_dq(i)); }",
    ], original[i1:i2]
    assert j2 - j1 == 1 and "fork_intgrid_red<Kernel_traits>(params, tdQgdQaccum, acc_dq" in body[j1], body[j1:j2]
    # Idempotent: a second run leaves the file as it is.
    mtime = out.stat().st_mtime_ns
    subprocess.run([cmake, "-P", str(script)], check=True, capture_output=True)
    assert out.stat().st_mtime_ns == mtime


def test_configure_patch_refuses_a_missing_anchor(tmp_path):
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("needs cmake")
    fake = tmp_path / "flash_bwd_kernel.h"
    fake.write_text("// no anchor here\n", encoding="utf-8")
    script = tmp_path / "gen.cmake"
    script.write_text(
        f'set(SUROGATE_FORK_NATIVE_DIR "{REPO / "fork/native"}")\n'
        f'include("{CMAKE_MODULE}")\n'
        f'surogate_fork_write_flash_intgrid_kernel("{fake}" "{tmp_path / "out.h"}")\n',
        encoding="utf-8",
    )
    run = subprocess.run([cmake, "-P", str(script)], capture_output=True, text=True)
    assert run.returncode != 0 and "occurs 0 times" in run.stderr, run.stderr


def test_backend_registration_and_conditions():
    text = BACKEND.read_text(encoding="utf-8")
    assert 'return "flash_varlen_intgrid";' in text
    assert "return attention_priority::kFlashVarlen + 1;" in text
    supports = text[text.index("bool supports(") : text.index("void forward(")]
    # Off unless the switch selects it, and only for deterministic backward calls (forward calls leave
    # deterministic_bwd false, so the forward always stays upstream's flash_varlen).
    assert "if (mode == intgrid::Mode::Off || !p.deterministic_bwd) return false;" in supports
    assert "p.chunk_kv_len > 0 || !p.causal || p.dtype != ETensorDType::BF16" in supports
    assert "sharedMemPerBlockOptin >= static_cast<size_t>(intgrid::kMaxOptinSmem)" in supports
    assert "flash_varlen_max_dq_splits(p.B, p.T, p.Hq, p.Hs), kFlashVarlenMaxDqSplits" in supports
    backward = text[text.index("void backward(") :]
    assert "fill_zero(dsoftmax, p.stream);" in backward
    assert "cudaMemsetAsync" not in backward  # dot_do_o clears dq_accum
    assert re.search(r"if \(!documents_cover_all_rows\(p\)\) \{\s*fill_zero\(p\.d_qkv", backward)
    cover = text[text.index("static bool documents_cover_all_rows(") : text.index("static void synthesize_dense_cu_seqlens_if_needed(")]
    # Only eager calls skip the fill: a cap-and-pad capture can drop the documents past its cap.
    assert "cudaStreamIsCapturing(p.stream, &status)" in cover and "return false;" in cover
    assert "p.cu_seqlens_cpu[0] == 0 && static_cast<long>(p.cu_seqlens_cpu[p.num_docs]) == rows" in cover
    assert "intgrid::backward(a, p.stream);" in backward


def test_launch_sequence():
    text = CUH.read_text(encoding="utf-8")
    run = text[text.index("void fork_intgrid_run(") :]
    order = [
        "cudaMemsetAsync(params.fork_kv_bound",
        "fork_intgrid_kv_bound_kernel<",
        "fork_intgrid_row_scale_kernel<kBlockM>",
        "fork_intgrid_dot_do_o_kernel<Kernel_traits>",
        "fork_intgrid_dq_dk_dv_kernel<Kernel_traits, Is_causal, kIsLocal, IsEvenKConst>",
        "fork_intgrid_convert_dq_kernel<Kernel_traits>",
    ]
    pos = [run.index(s) for s in order]
    assert pos == sorted(pos), pos
    assert "compute_dot_do_o</*Clear_dQaccum=*/true, Kernel_traits>(params);" in text
    assert "/*Is_even_MN=*/false" in text and "/*Is_dropout=*/false" in text
    red = text[text.index("__forceinline__ __device__ void fork_intgrid_red(") : text.index("// The configure step's copy")]
    # The scale is the value's own (MMA) row; the address is FA2's (flash_intgrid_tile.h).
    assert "tile::value_coords<Kernel_traits>(threadIdx.x)" in red
    assert "atomicAdd(reinterpret_cast<int*>(&tdQgdQaccum(i)), __float2int_rn(acc_dq(i) * row_scale[i]));" in red
    assert "row_scale[i] = scales[get<0>(tdQvdQ(i))];" in red
    assert "atomicAdd(reinterpret_cast<int*>(&tdQgdQaccum(i)), __float2int_rn(acc_dq(i) * scales[get<0>(tdQvdQ(i))]));" in red
    assert "partition_D(cdQ)" not in red
    convert = text[text.index("fork_intgrid_convert_dq_kernel(const") : text.index("/// Steps 1-5")]
    assert "tile::value_coords<Kernel_traits>(threadIdx.x)" in convert and "tile::accum_coords<Kernel_traits>(threadIdx.x)" in convert
    assert "acc[get<0>(tac(i)) * acc_row_stride + get<1>(tac(i))]" in convert
    assert "inverse_scale(scales[rv])" in convert and "convert_value(v, inv, params.scale_softmax_rp_dropout)" in convert
    api = API.read_text(encoding="utf-8")
    assert "params.deterministic = false;" in api and "params.unpadded_lse = true;" in api
    assert "reduce_scatter_dkv(a.dqkv, a.dk_expanded, a.dv_expanded" in api
    # Eight head-dim units, the traits of FA2's small-shared-memory branches.
    traits = {
        64: "Flash_bwd_kernel_traits<64, 64, 128, 8, 2, 4, 4, true, false, cutlass::bfloat16_t>",
        96: "Flash_bwd_kernel_traits<96, 64, 128, 8, 2, 4, 4, true, false, cutlass::bfloat16_t>",
        128: "Flash_bwd_kernel_traits<128, 64, 64, 8, 4, 2, 2, true, false, cutlass::bfloat16_t>",
        256: "Flash_bwd_kernel_traits<256, 64, 32, 8, 4, 1, 2, true, true, cutlass::bfloat16_t>",
    }
    for hdim, t in traits.items():
        for kind, causal in (("causal", "true"), ("local", "false")):
            unit = (SRC / f"flash_intgrid_bwd_hdim{hdim}_{kind}.cu").read_text(encoding="utf-8")
            assert f"fork_intgrid_run_hdim<{hdim}, {causal}>" in unit and f"fork_intgrid_run<{t}, {causal}>" in unit


def test_fa2_traits_pinned_against_fetched_source():
    src = _fa2_kernel_header()
    if src is None:
        pytest.skip("needs a fetched FlashAttention source")
    launch = (src.parent / "flash_bwd_launch_template.h").read_text(encoding="utf-8")
    for line in (
        "run_flash_bwd<Flash_bwd_kernel_traits<Headdim, 64, 128, 8, 2, 4, 4, true, false, T>, Is_dropout, Is_causal>(params, stream);",
        "run_flash_bwd<Flash_bwd_kernel_traits<Headdim, 64, 64, 8, 4, 2, 2, true, false, T>, Is_dropout, Is_causal>(params, stream);",
        "run_flash_bwd<Flash_bwd_kernel_traits<Headdim, 64, 32, 8, 4, 1, 2, true, true, T>, false, Is_causal>(params, stream);",
    ):
        assert line in launch, line
    pre = (src.parent / "flash_bwd_preprocess_kernel.h").read_text(encoding="utf-8")
    assert "if (Clear_dQaccum) {" in pre


def test_stack_bound_and_wiring():
    text = FLASH_ATTENTION.read_text(encoding="utf-8")
    # MoE rollout parity repacks the [B,H,T] LSE for every flash-varlen backend, the integer-grid one included.
    assert 'std::string_view(backend.name()).starts_with("flash_varlen") && mB > 1' in text
    assert 'std::string_view(backend.name()) == "flash_varlen"' not in text
    assert '#include "surogate_fork/flash_intgrid.h"  // fork T115' in text
    assert re.search(
        r"if \(dq_splits == 1 && surogate_fork::flash_intgrid::mode\(\) != surogate_fork::flash_intgrid::Mode::Off\) \{\s*"
        r"flash_varlen_bytes \+= align_stack_bytes\(padded_total \* Hq \* FP32\) \+ align_stack_bytes\(2 \* Hkv \* FP32\);",
        text,
    )
    cm = FORK_NATIVE_CMAKE.read_text(encoding="utf-8")
    assert 'include("${CMAKE_CURRENT_LIST_DIR}/flash_intgrid.cmake")' in cm
    assert "surogate_fork_add_flash_intgrid(${target})" in cm
    module = CMAKE_MODULE.read_text(encoding="utf-8")
    assert "FLASH_NAMESPACE=surogate_flash_intgrid" in module
    assert 'target_sources(${target} PRIVATE "${_dir}/backend_flash_intgrid.cpp")' in module
