"""Ledger topic T82 (one-column GGML K-quant decode in blocks of several rows), runnable without a GPU.

With SUROGATE_FORK_GGML_DECODE_ROWS=2|4|8 a one-column Q4_K/Q5_K/Q6_K projection runs dense_decode_kernel's body
in thread blocks of that many weight rows (fork/native/serve/ggml_decode_rows.cu, reached through T58's hook in
run_dense), and T62's fused projection grid does the same for its one-column launches
(fork/native/serve/ggml/ggml_decode_fusion.cu). Meant to be bit-identical to upstream.

What runs here:

1. fork/native/tests/host/ggml_decode_rows_check.cpp (host C++, no CUDA), compiled from the header the kernels use
   (surogate_fork/ggml_decode_rows_policy.h, with T62's ggml_decode_ranges.h): the switches, and that the launch
   geometry computes every row exactly once into the slot dense_decode_kernel writes, for plain launches and for
   T62's table; the residency table stays inside an sm_120 SM.
2. The occupancy model (fork/native/bench/ggml-columns/occupancy_model.py): its launch-bound floor is the header's,
   its register residency follows cuda_occupancy.h (and is what the docs tell the card to expect), its wave counts
   are the arithmetic the docs quote, it runs on every preset, and it reads a GGUF header.
3. Source pins: the fork kernel body is upstream's dense_decode_kernel body at token 0 (and upstream's body is the
   one T62's digest pins), the T58 hook hands one column to T82 before T58's own policy, T62's launch takes the
   policy at one column only, the build wiring, the bench, the docs and the ledger.
4. With nvcc found: every T82 kernel compiles for sm_120a without local memory, within the register bound its
   launch bounds state, with the residency the model assumes, and with the floating-point instruction counts of
   dense_decode_kernel of its format.

GPU behaviour (bits, time) is unverified here; fork/docs/performance.md ("GGUF 单列解码的多行 block") gives the
RTX 5090 checks.
"""

import hashlib
import importlib.util
import os
import re
import shutil
import struct
import subprocess
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
SERVE = REPO / "csrc/src/serve"
GGML = SERVE / "ops/linear/ggml"
FORK_INCLUDE = REPO / "fork/native/include"
POLICY_H = FORK_INCLUDE / "surogate_fork/ggml_decode_rows_policy.h"
ROWS_H = FORK_INCLUDE / "surogate_fork/ggml_decode_rows.h"
ROWS_CU = REPO / "fork/native/serve/ggml_decode_rows.cu"
COLUMNS_CU = REPO / "fork/native/serve/ggml_dense_columns.cu"
FUSION_CU = REPO / "fork/native/serve/ggml/ggml_decode_fusion.cu"
HOST_CHECK = REPO / "fork/native/tests/host/ggml_decode_rows_check.cpp"
MODEL = REPO / "fork/native/bench/ggml-columns/occupancy_model.py"
BENCH = REPO / "fork/native/bench/ggml-columns/ggml_columns_bench.cu"
RUN_SH = REPO / "fork/native/bench/ggml-columns/run.sh"
CMAKE = REPO / "fork/native/cmake/fork_native.cmake"
FUSION_TEST = REPO / "fork/native/tests/test-fork-ggml-decode-fusion.cpp"
LEDGER = REPO / "fork/patches/ledger.toml"
PERFORMANCE = REPO / "fork/docs/performance.md"
SWITCHES = ("SUROGATE_FORK_GGML_DECODE_ROWS", "SUROGATE_FORK_GGML_DECODE_ROWS_WARPS")

HOST_CASES = ["policy_parse", "policy_takes", "rows_cover_once", "ranges_rows_cover_once", "residency_table"]

#: dense_decode_kernel's body (comments dropped, whitespace collapsed) at 282f9901; the same digest
#: test_ggml_decode_fusion.py pins for T62's copy.
DENSE_DECODE_DIGEST = "390b81e6816d56f5"


def definition(path: Path, signature: str) -> str:
    text = path.read_text(encoding="utf-8")
    match = re.search(signature, text)
    assert match, f"{path.relative_to(REPO)}: no definition matching {signature!r}"
    depth = 0
    for j in range(text.index("{", match.end()), len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[match.start() : j + 1]
    raise AssertionError(f"{path}: unbalanced braces after {signature!r}")


def code(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"//[^\n]*", "", text)).strip()


def _compiler():
    for name in (os.environ.get("CXX"), "c++", "g++", "clang++"):
        if name and shutil.which(name):
            return shutil.which(name)
    return None


# ============================================================================================== host check
@pytest.fixture(scope="module")
def host_check(tmp_path_factory):
    cxx = _compiler()
    if cxx is None:
        pytest.skip("no C++20 compiler")
    binary = tmp_path_factory.mktemp("ggml_decode_rows") / "check"
    build = subprocess.run([cxx, "-std=c++20", "-O2", "-I", str(FORK_INCLUDE), str(HOST_CHECK), "-o", str(binary)],
                           capture_output=True, text=True)
    if build.returncode != 0 and "c++20" in build.stderr:
        pytest.skip("compiler without C++20")
    assert build.returncode == 0, build.stderr
    return binary


@pytest.mark.parametrize("case", HOST_CASES)
def test_host_check(host_check, case):
    run = subprocess.run([str(host_check), case], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0 and f"PASS {case}" in run.stdout, run.stdout + run.stderr


def test_host_check_lists_every_case():
    listed = re.findall(r'\{"(\w+)", \w+\}', HOST_CHECK.read_text(encoding="utf-8"))
    assert sorted(listed) == sorted(HOST_CASES + ["print_residency"])


# ============================================================================================== model
@pytest.fixture(scope="module")
def model():
    spec = importlib.util.spec_from_file_location("occupancy_model", MODEL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_model_residency_is_the_headers(host_check, model):
    run = subprocess.run([str(host_check), "print_residency"], capture_output=True, text=True, check=True)
    rows = re.findall(r"residency (\d+) (\d+) (\d+) (\d+)", run.stdout)
    assert len(rows) == 12
    for r, w, q6k, warps in rows:
        assert model.t82_resident_warps(int(r), int(w), q6k == "1") == int(warps), (r, w, q6k)
    assert model.ROWS == (2, 4, 8) and model.WARPS == (32, 48)


def test_register_residency_follows_cuda_occupancy(model):
    # cuda_occupancy.h, cudaOccMaxBlocksPerSMRegsLimit for compute capability 12: registers x 32 a warp rounded
    # up to 256, warps placed per 16 K-register sub-partition (4 an SM), then 24 blocks and 48 warps an SM.
    cases = {(48, 1): 24, (48, 2): 40, (48, 4): 40, (48, 8): 40, (55, 2): 36, (56, 4): 36, (56, 8): 32,
             (61, 4): 32, (64, 2): 32, (40, 2): 48, (40, 8): 48, (46, 4): 40, (46, 8): 40, (80, 1): 24,
             (45, 1): 24, (74, 1): 24}
    for (registers, warps_per_block), warps in cases.items():
        assert model.register_warps(registers, warps_per_block) == warps, (registers, warps_per_block)


def test_model_t82_residency_is_the_compiled_kernels(model):
    # The launch bounds are a floor; the model runs every geometry at its registers' residency.
    assert sorted(model.T82_REGISTERS) == sorted((k, r, w) for k in ("Q4_K", "Q5_K", "Q6_K")
                                                 for r in model.ROWS for w in model.WARPS)
    for (kind, rows, warps), registers in model.T82_REGISTERS.items():
        floor = model.t82_resident_warps(rows, warps, kind == "Q6_K")
        resident = model.t82_occupancy_warps(kind, rows, warps)
        assert registers <= 65536 // (floor * 32) and floor <= resident <= 48, (kind, rows, warps)
        assert resident % rows == 0
    blocks = {k: "/".join(str(model.t82_occupancy_warps(k, r, 32) // r) for r in model.ROWS)
              for k in ("Q4_K", "Q5_K", "Q6_K")}
    assert blocks == {"Q4_K": "20/10/5", "Q5_K": "18/9/4", "Q6_K": "16/8/4"}
    # What the docs tell the card to expect in the bench's blocks_per_sm column.
    performance = PERFORMANCE.read_text(encoding="utf-8")
    assert (f"`rows2/4/8` 在 Q4_K 上应为 {blocks['Q4_K']}（40 个 warp，48 个寄存器）、Q5_K 上 {blocks['Q5_K']}"
            in performance)
    assert f"Q6_K 上 {blocks['Q6_K']}（32 个 warp）" in performance
    w48 = [model.t82_occupancy_warps(k, r, 48) // r for k in ("Q4_K", "Q6_K") for r in (4, 8)]
    assert w48 == [12, 6, 10, 5]
    assert "`rows4w48`、`rows8w48` 在 Q4_K、Q5_K 上应为 12、6，Q6_K 上为 10、5" in performance
    assert "| T82 Q4_K，32 warp，2/4/8 行 | 48 | 40 / 40 / 40 |" in performance
    assert "| T82 Q5_K，32 warp，2/4/8 行 | 55 / 56 / 56 | 36 / 36 / 32 |" in performance


def test_model_arithmetic(model):
    args = model.argparse.Namespace(sms=170, bandwidth=1674.5, latency_ns=700.0)
    # Upstream: 24 one-warp blocks an SM (the block limit, not the 45/56/74 registers).
    assert [model.upstream_resident_warps(t) for t in ("Q4_K", "Q5_K", "Q6_K")] == [24, 24, 24]
    report = model.shape_report(5120, "Q5_K", 17408, args)
    assert abs(report["waves"] - 5120 / 4080) < 1e-9 and abs(report["last_warps"] - 1040 / 170) < 1e-9
    assert abs(model.shape_report(4096, "Q6_K", 12288, args)["waves"] - 4096 / 4080) < 1e-9
    # Two superblocks a warp in flight; rows shorter than that keep the whole row.
    assert model.in_flight_bytes("Q4_K", 5120) == 288 and model.in_flight_bytes("Q6_K", 256) == 210
    # A fluid launch never beats the bandwidth, and the wave model is never faster than the fluid one.
    for rows in (512, 4096, 5120, 17408, 248320):
        for kind in ("Q4_K", "Q5_K", "Q6_K"):
            for resident in (24, 32, 40, 48):
                fluid = model.kernel_time_us(rows, kind, 5120, resident, args, waves=False)
                wave = model.kernel_time_us(rows, kind, 5120, resident, args)
                floor = rows * model.row_bytes(kind, 5120) / (args.bandwidth * 1e9) * 1e6
                assert fluid >= floor * (1 - 1e-9) and wave >= fluid * (1 - 1e-9)
    # swiglu_decode_admits at one token: the 27B and 9B pairs are above 64 MiB, the 8B's Q4_K pair below.
    assert not model.swiglu_fuses("Q4_K", "Q4_K", 17408, 5120)
    assert not model.swiglu_fuses("Q5_K", "Q5_K", 12288, 4096)
    assert model.swiglu_fuses("Q4_K", "Q4_K", 14336, 4096)
    assert model.swiglu_fuses("IQ4_NL", "IQ4_NL", 17408, 5120)
    assert not model.swiglu_fuses("IQ4_XS", "IQ4_XS", 17408, 5120)


def test_model_runs_on_every_preset(model, capsys):
    assert model.main([]) == 0
    out = capsys.readouterr().out
    for name in ("27b", "9b", "8b", "0.8b"):
        assert f"== {name}:" in out
    assert "ESTIMATES FROM A MODEL, NOT MEASUREMENTS" in out
    assert "head                     248320x5120" in out and "bus full at 24 warps, no gain expected" in out


def test_model_reads_a_gguf_header(model, tmp_path):
    def string(s):
        b = s.encode()
        return struct.pack("<Q", len(b)) + b

    body = b"GGUF" + struct.pack("<IQQ", 3, 3, 1)
    body += string("general.name") + struct.pack("<I", 8) + string("probe")
    for name, dims, kind in (("blk.0.ffn_gate.weight", (4096, 14336), 12), ("blk.0.ffn_up.weight", (4096, 14336), 12),
                             ("output.weight", (4096, 128256), 14)):
        body += string(name) + struct.pack("<I", 2) + struct.pack("<QQ", *dims) + struct.pack("<IQ", kind, 0)
    path = tmp_path / "probe.gguf"
    path.write_bytes(body)
    parsed = model.from_gguf(path)
    assert ("output", 128256, 4096, "Q6_K", 1) in parsed["tensors"]
    assert parsed["pairs"] == [("Q4_K", "Q4_K", 14336, 4096, 1)]
    calls = model.classify(parsed)
    assert ("head", 128256, 4096, "Q6_K", 1, "row") in calls
    assert any(c[5].startswith("swiglu:") for c in calls)


# ============================================================================================== pins
def test_kernel_body_is_upstreams():
    upstream = definition(GGML / "ggml_dense_decode.cuh", r"void\s+dense_decode_kernel\(")
    assert hashlib.sha256(code(upstream).encode()).hexdigest()[:16] == DENSE_DECODE_DIGEST, (
        "dense_decode_kernel changed upstream: re-copy its body into fork/native/serve/ggml_decode_rows.cu")
    body = code(upstream[upstream.index("const float acc") :])
    body = body.replace("dense_k_dot<Codec>(", "gg::dense_k_dot<Codec>(").replace("(k / QK_K)", "(k / gg::QK_K)")
    fork = definition(ROWS_CU, r"void dense_decode_rows_kernel\(")
    assert body in code(fork)
    assert "const int row = static_cast<int>(wide), token = 0;" in fork
    assert "geom::warp_row(blockIdx.x, static_cast<int>(threadIdx.x >> 5), Rows)" in fork
    assert "if (wide >= rows) { return; }" in fork
    # T62's copy and the multi-row ranges kernel share one dispatch to that copy.
    ranges_rows = definition(FUSION_CU, r"void dense_decode_ranges_rows_kernel\(")
    assert "ranges::pick(args, static_cast<int>(row))" in ranges_rows
    assert "range_pick_row<Codecs>(p, 0, codes, ds, k, accumulate);" in ranges_rows
    assert "if (row >= args.total) { return; }" in ranges_rows
    assert "range_pick_row<Codecs>(p, token, codes, ds, k, accumulate);" in definition(
        FUSION_CU, r"void dense_decode_ranges_kernel\(")


def test_launch_bounds_come_from_the_header():
    text = ROWS_CU.read_text(encoding="utf-8")
    assert "__launch_bounds__(geom::threads(Rows), geom::min_blocks(Rows, Warps, kIsQ6K<Codec>))" in text
    assert "<<<grid, geom::threads(Rows), 0, stream>>>" in text
    assert "geom::grid_blocks(rows, Rows)" in text
    fusion = FUSION_CU.read_text(encoding="utf-8")
    assert "__launch_bounds__(ggml_decode_rows::threads(Rows), ggml_decode_rows::min_blocks(Rows, 32, false))" in fusion
    assert "ggml_decode_rows::grid_blocks(args.total, Rows)" in fusion


def test_hooks():
    linear = definition(COLUMNS_CU, r"bool ggml_decode_columns_linear\(gg::GgmlType")
    one = linear.index("if (tokens == 1) {")
    assert one < linear.index("ggml_decode_columns_policy()")
    assert re.search(r"if \(tokens == 1\) \{\s*return ggml_decode_rows_linear\(type, blocks, rows, k, codes, ds, tokens, "
                     r"out, accumulate, stream\);\s*\}", linear)
    rows = definition(ROWS_CU, r"bool ggml_decode_rows_linear\(gg::GgmlType")
    assert "if (!ggml_decode_rows_takes(policy, tokens, rows)) { return false; }" in rows
    assert "type != gg::GgmlType::Q4_K && type != gg::GgmlType::Q5_K && type != gg::GgmlType::Q6_K" in rows
    launch = definition(FUSION_CU, r"bool dense_decode_ranges_launch\(")
    assert "const bool multi_row = ggml_decode_rows_takes(rows_policy, tokens, args.total);" in launch
    assert launch.index("ranges::build(") < launch.index("multi_row")
    # Upstream's run_dense still calls T58's hook for every K-quant launch (T82 has no upstream hunk).
    run_dense = definition(GGML / "ggml_linear.cu", r"void run_dense\(")
    kquant = run_dense[: run_dense.index("const auto launch = [&]<class Codec>()")]
    assert "surogate_fork::ggml_decode_columns_linear(type, blocks, rows, k, codes, ds, tokens, out," in kquant
    assert "ggml_decode_rows" not in (GGML / "ggml_linear.cu").read_text(encoding="utf-8")


def test_switches_default_off_and_are_documented():
    text = POLICY_H.read_text(encoding="utf-8")
    assert 'std::getenv("SUROGATE_FORK_GGML_DECODE_ROWS"), std::getenv("SUROGATE_FORK_GGML_DECODE_ROWS_WARPS")' in text
    assert "std::int32_t rows_per_block = 0; // 0: upstream's dense_decode_kernel" in text
    performance = PERFORMANCE.read_text(encoding="utf-8")
    for name in SWITCHES:
        assert name in performance and name in ROWS_H.read_text(encoding="utf-8") + text


def test_build_wiring_bench_and_ledger():
    cmake = CMAKE.read_text(encoding="utf-8")
    assert '"${SUROGATE_FORK_NATIVE_DIR}/serve/ggml_decode_rows.cu"' in cmake
    assert "foreach(_rows 2 4 8 2w48 4w48 8w48)" in cmake
    assert "add_test(NAME sinfer_linear_ggml_k_rows${_rows}_test COMMAND sinfer_linear_ggml_k_test)" in cmake
    assert 'FAIL_REGULAR_EXPRESSION "Only built-in zero-weight cases ran" ENVIRONMENT "${_env}")' in cmake
    assert "add_test(NAME sinfer_fork_ggml_decode_fusion_rows4_test COMMAND sinfer_fork_ggml_decode_fusion_test)" in cmake
    assert 'ENVIRONMENT "SUROGATE_FORK_GGML_DECODE_ROWS=4")' in cmake
    # The fused grid's GPU case at one column with odd range lengths: blocks straddle ranges and the last block
    # has idle warps for 2, 4 and 8 rows; guard bytes after every output catch a store past a range.
    fusion_test = FUSION_TEST.read_text(encoding="utf-8")
    odd = "{4096, 1, {{GgmlType::Q4_K, 1027}, {GgmlType::Q6_K, 513}, {GgmlType::Q5_K, 259}}, true},"
    assert odd in definition(FUSION_TEST, r"void check_ranges\(")
    lengths, total = (1027, 513, 259), 1799
    for rows in (2, 4, 8):
        firsts = (0, 1027, 1540)
        assert total % rows != 0 and any(f % rows != 0 for f in firsts), rows
    assert sum(lengths) == total
    assert 'expect(guard_kept, "the fused launch writes nothing past a range\'s output");' in fusion_test
    bench = BENCH.read_text(encoding="utf-8")
    for name in ("rows2", "rows4", "rows8", "rows4w48", "rows8w48"):
        assert f'{{"{name}", K::Off, 1, false, false, ' in bench
    assert "unset SUROGATE_FORK_GGML_DECODE_ROWS: the upstream rows must be upstream's routes" in bench
    for kind in ("IQ4_XS", "Q8_0", "IQ4_NL", "Q3_K", "IQ3_S"):
        assert f"T::{kind}, " in bench
    assert "-u SUROGATE_FORK_GGML_DECODE_ROWS" in RUN_SH.read_text(encoding="utf-8")
    ledger = tomllib.loads(LEDGER.read_text(encoding="utf-8"))
    topic = {t["id"]: t for t in ledger["topic"]}["T82"]
    assert topic["files"] == []
    assert "default off" in topic["switch"] and "SUROGATE_FORK_GGML_DECODE_ROWS" in topic["switch"]
    for path in topic["fork_files"] + topic["tests"]:
        assert (REPO / path).exists(), path
    for path in ("fork/native/serve/ggml_decode_rows.cu", "fork/native/include/surogate_fork/ggml_decode_rows_policy.h",
                 "fork/native/serve/ggml_dense_columns.cu", "fork/native/serve/ggml/ggml_decode_fusion.cu"):
        assert path in topic["fork_files"], path


# ============================================================================================== nvcc
def _nvcc():
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")):
        if root and (Path(root) / "bin/nvcc").exists():
            return Path(root) / "bin/nvcc"
    found = shutil.which("nvcc")
    return Path(found) if found else None


REFERENCE_TU = r"""
#include "ops/linear/ggml/ggml_dense_decode.cuh"
namespace gg = sinfer::ops::detail::ggml;
template __global__ void gg::dense_decode_kernel<gg::GgmlQ4KPrefill>(const gg::block_q4_K*, const std::int8_t*, const __half2*, int, int, __nv_bfloat16*, bool);
template __global__ void gg::dense_decode_kernel<gg::GgmlQ5KPrefill>(const gg::block_q5_K*, const std::int8_t*, const __half2*, int, int, __nv_bfloat16*, bool);
template __global__ void gg::dense_decode_kernel<gg::GgmlQ6KPrefill>(const gg::block_q6_K*, const std::int8_t*, const __half2*, int, int, __nv_bfloat16*, bool);
"""

FLOAT_OPS = ("FFMA", "FMUL", "FADD", "MUFU", "FMNMX", "F2I", "FRND", "IDP", "HADD2", "I2F", "I2FP", "F2FP")


def _build(nvcc: Path, source: Path, out: Path):
    build = subprocess.run(
        # the flags of sinfer_ops: no --expt-relaxed-constexpr there, so a host-only constexpr call must fail here
        [str(nvcc), "-std=c++20", "-O3", "-DNDEBUG", "-gencode",
         "arch=compute_120a,code=sm_120a", "-I", str(SERVE), "-I", str(FORK_INCLUDE), "-c", str(source), "-o", str(out)],
        capture_output=True, text=True, timeout=600,
    )
    assert build.returncode == 0, build.stderr[-4000:]
    tool = nvcc.parent / "cuobjdump"
    sass = subprocess.run([str(tool), "-sass", str(out)], capture_output=True, text=True, check=True).stdout
    usage = subprocess.run([str(tool), "-res-usage", str(out)], capture_output=True, text=True, check=True).stdout
    kernels, current = {}, None
    for line in sass.splitlines():
        if m := re.match(r"\s*Function : (\S+)", line):
            current = m.group(1)
            kernels[current] = []
        elif current and (m := re.match(r"\s*/\*[0-9a-f]{4}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)", line)):
            kernels[current].append(m.group(1))
    registers = {m.group(1): int(m.group(2)) for m in re.finditer(r"Function (\S+):\s*\n?\s*REG:(\d+)", usage)}
    return kernels, registers


def _counts(ops):
    out = {}
    for op in ops:
        base = op.split(".")[0]
        if base in FLOAT_OPS:
            out[base] = out.get(base, 0) + 1
    return out


@pytest.mark.skipif(_nvcc() is None, reason="nvcc not found")
def test_sass_float_ops_equal_upstream_and_registers_fit(tmp_path, model):
    nvcc = _nvcc()
    reference = tmp_path / "reference.cu"
    reference.write_text(REFERENCE_TU)
    ref, _ = _build(nvcc, reference, tmp_path / "reference.o")
    fork, registers = _build(nvcc, ROWS_CU, tmp_path / "rows.o")
    fusion, fusion_registers = _build(nvcc, FUSION_CU, tmp_path / "fusion.o")
    seen = 0
    for codec, bit in (("Q4K", 1), ("Q5K", 2), ("Q6K", 4)):
        found = [n for n in ref if re.search(rf"dense_decode_kernelI.*Ggml{codec}Prefill", n)]
        assert len(found) == 1
        upstream = _counts(ref[found[0]])
        for rows in (2, 4, 8):
            for warps in (32, 48):
                names = [n for n in fork if re.search(rf"dense_decode_rows_kernelI.*Ggml{codec}PrefillELi{rows}ELi{warps}E", n)]
                assert len(names) == 1, (codec, rows, warps, names)
                assert _counts(fork[names[0]]) == upstream, (codec, rows, warps)
                resident = 40 if warps == 48 and codec == "Q6K" and rows >= 4 else warps
                assert registers[names[0]] <= 65536 // (resident * 32), (codec, rows, warps, registers[names[0]])
                # The model (and the card expectations in performance.md) assume these registers' residency.
                kind = codec[:2] + "_K"
                assert model.register_warps(registers[names[0]], rows) == model.t82_occupancy_warps(kind, rows, warps), (
                    codec, rows, warps, registers[names[0]])
                seen += 1
            names = [n for n in fusion if re.search(rf"dense_decode_ranges_rows_kernelILi{bit}ELi{rows}EE", n)]
            assert len(names) == 1, (codec, rows, names)
            assert _counts(fusion[names[0]]) == upstream, (codec, rows)
            assert fusion_registers[names[0]] <= 64
            expected = 32 if codec == "Q6K" or rows == 8 else 36  # performance.md's T62 multi-row row
            assert model.register_warps(fusion_registers[names[0]], rows) == expected, (codec, rows)
    assert seen == 18
    for kernels in (fork, fusion):
        for name, ops in kernels.items():
            assert not any(op.startswith(("LDL", "STL")) for op in ops), f"{name} uses local memory"
