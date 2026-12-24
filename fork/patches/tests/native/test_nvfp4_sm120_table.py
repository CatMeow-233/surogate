"""Ledger topic T98 (roadmap serve R4: the SM 12.0 tile table of generic NVFP4 weights at 2-63 tokens,
SUROGATE_SERVE_NVFP4_SM120_RULE=table, and at 2-255 tokens, =table255), runnable without a GPU.

nvfp4_cutlass_tile_for (csrc/src/serve/ops/linear/nvfp4/nvfp4_cublaslt.cpp) asks
surogate_fork/nvfp4_sm120_tile_rule.h for a tile when the switch is table, the card is SM 12.0 and
SUROGATE_SERVE_NVFP4_CUTLASS is unset; nvfp4_cublaslt_prewarm then builds the stream-K workspace before a capture.
What runs here:

1. fork/native/tests/host/nvfp4_sm120_tile_rule_check.cpp (host C++), twice: against the checked-in measured rows
   (none yet) and against rows that fork/tools/nvfp4_sm120_table.py writes from a synthetic bench log
   (nvfp4_table_fixtures/route_bench.txt, invented numbers in sinfer_nvfp4_route_bench's format).
2. fork/native/tests/host/nvfp4_sm120_tile_rule_device_check.cpp: the device glue itself
   (nvfp4_sm120_tile_rule_device.h) against a CUDA stand-in, one process per switch value: unset and rows never ask
   the device or the table, table answers 2-63, table255 2-255, any other value is refused at every call.
3. The tool: the rows it derives from the fixture, its summary, and its Python copy of the derivation against the
   header's on a grid of shapes, token counts and SM counts.
4. Source pins: the two hunks of nvfp4_cublaslt.cpp and the prewarm of w4fp4_cutlass_gemm.{h,cu}, upstream's tile
   names and indices (SUROGATE_SERVE_NVFP4_CUTLASS's parser, the bench's table) against the header's and the
   tool's, the T46 boundary (one token never reaches the table), the switch documentation and the ledger.

GPU behaviour (speed, bits) is unverified here: fork/card's T98 entries run the route bench and the engine A/B on an
RTX 5090.
"""

import importlib.util
import itertools
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
FORK_INCLUDE = REPO / "fork/native/include"
RULE_H = FORK_INCLUDE / "surogate_fork/nvfp4_sm120_tile_rule.h"
DEVICE_H = FORK_INCLUDE / "surogate_fork/nvfp4_sm120_tile_rule_device.h"
ROWS_INC = FORK_INCLUDE / "surogate_fork/nvfp4_sm120_tile_rows.inc"
HOST_CHECK = REPO / "fork/native/tests/host/nvfp4_sm120_tile_rule_check.cpp"
DEVICE_CHECK = REPO / "fork/native/tests/host/nvfp4_sm120_tile_rule_device_check.cpp"
CUDA_STUB = REPO / "fork/native/tests/host/nvfp4_sm120_cuda_stub"
TOOL = REPO / "fork/tools/nvfp4_sm120_table.py"
FIXTURE = Path(__file__).resolve().parent / "nvfp4_table_fixtures/route_bench.txt"
SERVE = REPO / "csrc/src/serve"
CUBLASLT_CPP = SERVE / "ops/linear/nvfp4/nvfp4_cublaslt.cpp"
CUTLASS_H = SERVE / "ops/linear/w8a8/w4fp4_cutlass_gemm.h"
CUTLASS_CU = SERVE / "ops/linear/w8a8/w4fp4_cutlass_gemm.cu"
ROUTE_BENCH = REPO / "csrc/src/testing/serve/ops/linear/bench_nvfp4_routes.cpp"
LEDGER = REPO / "fork/patches/ledger.toml"
PERFORMANCE = REPO / "fork/docs/performance.md"
EXPERIMENTS = REPO / "fork/card/experiments.toml"
SWITCH = "SUROGATE_SERVE_NVFP4_SM120_RULE"
_COMMON_CASES = [
    "switch_values",
    "token_band",
    "ctas",
    "ctas_token_tiles",
    "stream_k_heuristic",
    "derivation",
    "wide_band",
    "streamk_workspace_bound",
]
EMPTY_CASES = _COMMON_CASES + ["measured_rows_empty"]
FIXTURE_CASES = _COMMON_CASES + ["measured_rows_fixture"]
# 2-63 (the `table` band) and 64-255 (read only under table255) are filled separately.
FIXTURE_ROWS = [
    (3840, 4096, 2, 15, -1),
    (3840, 4096, 16, 63, 5),
    (3840, 4096, 64, 255, 5),
    (4096, 4096, 2, 7, -1),
    (4096, 4096, 8, 63, 3),
    (4096, 4096, 64, 255, 3),
]


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def code(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"//[^\n]*", "", text)).strip()


def load_tool():
    spec = importlib.util.spec_from_file_location("nvfp4_sm120_table", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = load_tool()


# ============================================================================================== host check
def _compiler():
    for name in (os.environ.get("CXX"), "c++", "g++", "clang++"):
        if name and shutil.which(name):
            return shutil.which(name)
    return None


def _build(tmp: Path, name: str, extra: list[str], source: Path = HOST_CHECK) -> Path:
    cxx = _compiler()
    if cxx is None:
        pytest.skip("no C++20 compiler")
    binary = tmp / name
    build = subprocess.run(
        [
            cxx,
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Werror",
            "-I",
            str(FORK_INCLUDE),
            *extra,
            str(source),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
    )
    if build.returncode != 0 and "c++20" in build.stderr:
        pytest.skip("compiler without C++20")
    assert build.returncode == 0, build.stderr
    return binary


@pytest.fixture(scope="module")
def fixture_inc(tmp_path_factory):
    out = tmp_path_factory.mktemp("nvfp4_rows") / "rows.inc"
    assert tool.main(["from-bench", str(FIXTURE), "--write", str(out)]) == 0
    return out


@pytest.fixture(scope="module")
def checks(tmp_path_factory, fixture_inc):
    tmp = tmp_path_factory.mktemp("nvfp4_table")
    return {
        "empty": _build(tmp, "empty", []),
        "fixture": _build(tmp, "fixture", [f'-DSUROGATE_FORK_NVFP4_SM120_TILE_ROWS="{fixture_inc}"']),
    }


@pytest.mark.parametrize("which,case", [("empty", c) for c in EMPTY_CASES] + [("fixture", c) for c in FIXTURE_CASES])
def test_host_check(checks, which, case):
    run = subprocess.run([str(checks[which]), case], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0 and f"PASS {case}" in run.stdout, run.stdout + run.stderr


def test_host_check_lists_every_case(checks):
    run = subprocess.run([str(checks["empty"]), "--list"], capture_output=True, text=True, timeout=60)
    assert run.stdout.split() == sorted(set(EMPTY_CASES + FIXTURE_CASES), key=(EMPTY_CASES + FIXTURE_CASES).index)


def test_python_derivation_is_the_headers(checks):
    """The tool's copy against the header on both bands (no measured rows: the empty build)."""
    grid = list(
        itertools.product(
            [128, 1024, 2048, 3840, 4096, 5120, 8192, 10240, 10752, 12288, 21760, 24576, 30720, 43520, 49152],
            [1024, 1152, 2048, 3840, 4096, 12288, 15360],
            [0, 1, 2, 3, 17, 63, 64, 96, 127, 128, 129, 192, 255, 256, 257],
            [48, 84, 170, 188],
            [63, 255],
        )
    )
    lines = "".join(f"{r} {k} {t} {s} {last}\n" for r, k, t, s, last in grid)
    run = subprocess.run([str(checks["empty"]), "grid"], input=lines, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    answers = [int(x) for x in run.stdout.split()]
    assert len(answers) == len(grid)
    mismatches = [(g, a, tool.derived_tile(*g)) for g, a in zip(grid, answers) if a != tool.derived_tile(*g)]
    assert not mismatches, mismatches[:10]


# ============================================================================================== the tool
def test_tool_rows_from_the_fixture(fixture_inc):
    rows = tool.table_rows(tool.parse_bench(_read(FIXTURE)), 0.03)
    assert rows == FIXTURE_ROWS
    text = _read(fixture_inc)
    for n, k, lo, hi, tile in FIXTURE_ROWS:
        assert f"    {{{n}, {k}, {lo}, {hi}, {tile}}},  // {tool.TILE_NAMES[tile]}" in text


def test_tool_tolerance_keeps_the_derived_tile():
    bench = {(4096, 4096): {8: {tool.T128SK: 10.2, tool.CUBLASLT: 10.0}, 16: {tool.T128SK: 11.0, tool.CUBLASLT: 10.0}}}
    rows = tool.table_rows(bench, 0.03)
    assert rows == [(4096, 4096, 2, 15, tool.T128SK), (4096, 4096, 16, 63, tool.CUBLASLT)]


def test_tool_summary(capsys):
    assert tool.main(["from-bench", str(FIXTURE)]) == 0
    err = capsys.readouterr().err
    summary = re.search(r"SUMMARY rows_rule_us=([\d.]+) derived_us=([\d.]+) table_us=([\d.]+) best_us=([\d.]+)", err)
    rows_rule, derived, table, best = map(float, summary.groups())
    # Fixture, widths 2..48 (64 and 128 are outside the band). Rows rule: 4096 rows take the 256 tile (6 x 58 us),
    # 3840 rows cuBLASLt (3 x 8 + 3 x 20). Derived: 128sk for 4096 rows (6 x 10), cuBLASLt for 3840. Table: the best
    # route per width (9 + 9 + 4 x 10, then 3 x 8 + 3 x 12).
    assert (rows_rule, derived, table, best) == (432.0, 144.0, 118.0, 118.0)
    # The 64-255 band (table255), widths 64, 128 and 192: 4096 rows take the 256 tile under the rows rule (3 x 58),
    # 128sk derived and measured (3 x 10); 3840 rows cuBLASLt (3 x 20) under the rows rule and the derivation,
    # 128swap measured (3 x 12).
    wide = re.search(
        r"SUMMARY_64_255 rows_rule_us=([\d.]+) derived_us=([\d.]+) table_us=([\d.]+) best_us=([\d.]+)", err
    )
    assert tuple(map(float, wide.groups())) == (234.0, 90.0, 66.0, 66.0)


def test_tool_reads_the_real_bench_format():
    # bench_nvfp4_routes.cpp's report() format and tile names.
    bench = _read(ROUTE_BENCH)
    assert 'std::printf("n=%6d k=%6d T=%4d  %-16s %9.1f us  %6.1f GB/s  %6.1f TFLOP/s\\n"' in bench
    names = re.findall(r'\{"(cutlass_\w+)", (\d)\}', bench)
    assert {name: int(i) for name, i in names} == {n: t for t, n in tool.TILE_NAMES.items() if t >= 0}
    line = "n=  4096 k=  4096 T=   8  cutlass_128sk         10.0 us   943.7 GB/s     6.7 TFLOP/s"
    assert tool.parse_bench(line) == {(4096, 4096): {8: {tool.T128SK: 10.0}}}


def test_derive_command_runs(capsys):
    assert tool.main(["derive", "4096", "4096", "3840", "4096"]) == 0
    out = capsys.readouterr().out
    assert "ESTIMATE" in out and "table=cutlass_128sk rows_rule=cutlass_256" in out
    assert "n=3840 k=4096 T=2 table=cublaslt rows_rule=cublaslt" in out
    assert "T=128" not in out
    assert tool.main(["derive", "--wide", "6144", "4096"]) == 0
    out = capsys.readouterr().out
    assert "n=6144 k=4096 T=128 table=cutlass_128sk rows_rule=cutlass_256 ctas128=48 " in out
    assert "n=6144 k=4096 T=129 table=cutlass_128swap rows_rule=cutlass_256 ctas128=96 " in out


def test_wide_band_on_the_8b_shapes():
    """The package's derivation, by hand: at 128 tokens the four Qwen3-8B shapes spread (48, 32, 192 and 32 tiles);
    at 129-255 the qkv's 96 tiles fill more than half a wave and go data-parallel."""
    sk, swap = tool.T128SK, tool.T128SWAP
    for (n, k), at_128, at_255 in (
        ((6144, 4096), sk, swap),
        ((4096, 4096), sk, sk),
        ((24576, 4096), sk, sk),
        ((4096, 12288), sk, sk),
    ):
        for t in (64, 96, 128):
            assert tool.derived_tile(n, k, t, last=tool.MAX_TOKENS_WIDE) == at_128, (n, k, t)
            assert tool.derived_tile(n, k, t) == tool.NO_CHOICE, (n, k, t)
        for t in (129, 160, 192, 255):
            assert tool.derived_tile(n, k, t, last=tool.MAX_TOKENS_WIDE) == at_255, (n, k, t)
        for t in (256, 2048):
            assert tool.derived_tile(n, k, t, last=tool.MAX_TOKENS_WIDE) == tool.NO_CHOICE
    assert [tool.ctas(tool.T128SWAP, n, 128) for n in (6144, 4096, 24576)] == [48, 32, 192]
    assert tool.ctas(tool.T256, 6144, 255) == 48 and tool.ctas(tool.T128SWAP, 6144, 255) == 96


def test_segments_without_a_measured_width_get_no_row():
    """A bench that measured only 2-63 writes no 64-255 row (the derivation keeps that band), and the other way."""
    narrow = {(4096, 4096): {8: {tool.T128SK: 10.0, tool.CUBLASLT: 14.0}}}
    assert tool.table_rows(narrow, 0.03) == [(4096, 4096, 2, 63, tool.T128SK)]
    wide = {(4096, 4096): {96: {tool.T128SK: 10.0, tool.T256: 58.0}, 192: {tool.T128SWAP: 9.0, tool.T128SK: 12.0}}}
    assert tool.table_rows(wide, 0.03) == [(4096, 4096, 64, 191, tool.T128SK), (4096, 4096, 192, 255, tool.T128SWAP)]


# ============================================================================================== source pins
def test_upstream_hunks():
    text = _read(CUBLASLT_CPP)
    assert text.count('#include "surogate_fork/nvfp4_sm120_tile_rule_device.h"') == 1
    tile_for = code(text[text.index("int nvfp4_cutlass_tile_for(") :].split("\n}\n")[0])
    # Order: an explicit SUROGATE_SERVE_NVFP4_CUTLASS tile or `rows` first, GB10's rule, then the table, then rows.
    assert (
        tile_for.index("if (setting != kCutlassPolicy && setting != kRowsPolicy) { return setting; }")
        < tile_for.index("device_is_gb10()")
        < tile_for.index("surogate_fork::nvfp4_sm120::rule_tile(rows, k, tokens)")
        < tile_for.index("return rows >= 4096 ? 1 : -1;")
    )
    assert (
        "if (setting == kCutlassPolicy) { if (const int tile = surogate_fork::nvfp4_sm120::rule_tile(rows, k, tokens); "
        "tile != surogate_fork::nvfp4_sm120::kNoChoice) { return tile; } }" in tile_for
    )
    prewarm = code(text[text.index("void nvfp4_cublaslt_prewarm()") :].split("\n}\n")[0])
    assert (
        "(void)state_for_current_device(); if (surogate_fork::nvfp4_sm120::table_sm_count() > 0) "
        "{ nvfp4_cutlass_streamk_prewarm(); }" in prewarm
    )
    assert "void nvfp4_cutlass_streamk_prewarm();" in _read(CUTLASS_H)
    assert "void nvfp4_cutlass_streamk_prewarm() { (void)streamk_workspace(0, nullptr); }" in _read(CUTLASS_CU)


def test_tile_indices_are_upstreams():
    setting = code(_read(CUBLASLT_CPP))
    parsed = dict(re.findall(r'if \(value == "(\w+)"\) \{ return (\d); \}', setting))
    assert parsed == {"128": "0", "256": "1", "256sk": "2", "128sk": "3", "256swap": "4", "128swap": "5"}
    header = code(_read(RULE_H))
    for name, index in (("k128", 0), ("k256", 1), ("k256sk", 2), ("k128sk", 3), ("k256swap", 4), ("k128swap", 5)):
        assert f"{name} = {index}," in header
    # The stream-K tiles run CUTLASS's default (heuristic) decomposition, which stream_k_spreads models.
    cu = _read(CUTLASS_CU)
    assert "decomposition_mode" not in cu and "case 3: return launch<false, Narrow, StreamK>" in code(cu)


def test_one_token_and_prompt_rounds_never_reach_the_table():
    header = code(_read(RULE_H))
    assert "kMinTokens = 2;" in header and "kMaxTokens = 63;" in header and "kMaxTokensWide = 255;" in header
    assert tool.MAX_TOKENS == 63 and tool.MAX_TOKENS_WIDE == 255
    for t in (1, 64, 2048):
        assert tool.derived_tile(4096, 4096, t) == tool.NO_CHOICE
    for t in (1, 256, 2048):
        assert tool.derived_tile(4096, 4096, t, last=tool.MAX_TOKENS_WIDE) == tool.NO_CHOICE


def test_device_glue_reads_once_and_only_on_sm120():
    glue = code(_read(DEVICE_H))
    assert "static const TableState state = [] {" in glue
    assert "if (rule == Rule::Rows) { return TableState{}; }" in glue
    assert "const bool on = major == 12 && minor == 0 && count > 0;" in glue
    assert "return on ? TableState{count, max_tokens(rule)} : TableState{};" in glue
    assert "table_tile(rows, k, tokens, state.sm_count, state.last)" in glue
    assert f'kSwitch = "{SWITCH}"' in _read(RULE_H)


@pytest.fixture(scope="module")
def device_check(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("nvfp4_glue")
    return _build(tmp, "glue", ["-I", str(CUDA_STUB)], DEVICE_CHECK)


def _glue(binary: Path, value, **stub) -> tuple[str, str]:
    env = {k: v for k, v in os.environ.items() if k != SWITCH and not k.startswith("SUROGATE_FORK_STUB_")}
    if value is not None:
        env[SWITCH] = value
    env.update({f"SUROGATE_FORK_STUB_{k.upper()}": str(v) for k, v in stub.items()})
    run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60, env=env)
    assert run.returncode == 0, run.stdout + run.stderr
    return run.stdout, run.stderr


def _tiles(out: str) -> dict[tuple[int, int, int], int]:
    found = re.findall(r"^TILE (\d+) (\d+) (\d+) (-?\d+)$", out, re.M)
    return {(int(r), int(k), int(t)): int(tile) for r, k, t, tile in found}


@pytest.mark.parametrize("value", [None, "", "rows"])
def test_glue_rows_rule_never_asks_the_device_or_the_table(device_check, value):
    out, err = _glue(device_check, value)
    assert "SMS 0" in out and "QUERIES 0" in out and "[fork T98]" not in err
    tiles = _tiles(out)
    assert len(tiles) == 45 and set(tiles.values()) == {tool.NO_CHOICE}


@pytest.mark.parametrize("value,last", [("table", 63), ("table255", 255)])
def test_glue_answers_its_band(device_check, value, last):
    out, err = _glue(device_check, value)
    assert "SMS 170" in out and "QUERIES 4" in out
    assert err.count("[fork T98]") == 1
    assert f"[fork T98] {SWITCH}={value}: 2-{last} token NVFP4 GEMMs take the SM 12.0 tile table" in err
    tiles = _tiles(out)
    for (rows, k, t), tile in tiles.items():
        assert tile == tool.derived_tile(rows, k, t, 170, last), (rows, k, t, tile)
    if last == 255:
        assert tiles[(6144, 4096, 128)] == tool.T128SK and tiles[(6144, 4096, 192)] == tool.T128SWAP
    assert tiles[(4096, 4096, 64)] == (tool.T128SK if last == 255 else tool.NO_CHOICE)
    assert tiles[(4096, 4096, 256)] == tool.NO_CHOICE and tiles[(4096, 4096, 1)] == tool.NO_CHOICE


def test_glue_keeps_the_rows_rule_off_sm120(device_check):
    out, err = _glue(device_check, "table255", cc_minor=1, sms=48)  # GB10
    assert "SMS 0" in out and "not an SM 12.0 card, rows rule kept" in err
    assert set(_tiles(out).values()) == {tool.NO_CHOICE}


@pytest.mark.parametrize("value", ["TABLE", "on", "1", "table256", "table "])
def test_glue_refuses_other_values(device_check, value):
    out, err = _glue(device_check, value)
    assert out.count(f"REFUSED {SWITCH}={value}: expected rows, table or table255") == 2, out
    assert "QUERIES 0" in out and "TILE" not in out and "[fork T98]" not in err


def test_checked_in_rows_are_empty_or_generated():
    text = _read(ROWS_INC)
    rows = re.findall(r"^\s*\{(\d+), (\d+), (\d+), (\d+), (-?\d+)\},", text, re.M)
    assert "Generated by fork/tools/nvfp4_sm120_table.py" in text
    for _n, _k, lo, hi, tile in rows:
        assert 2 <= int(lo) <= int(hi) <= 255 and int(tile) in tool.TILE_NAMES
        assert int(hi) <= 63 or int(lo) >= 64, "a row never spans both bands"


def test_wide_segment_needs_a_width_above_128(capsys, tmp_path):
    """A bench run with the older width list (2..63, 64, 256) has one 64-255 width; a row read off T=64 alone would
    reach 255 and, on 6144 rows, keep 128sk at 129-255 where the derivation goes data-parallel (128swap). Such a
    segment, and one whose widths all lie at or below 128, gets no row and keeps the derivation."""
    routes = {tool.CUBLASLT: 30.0, tool.T128: 40.0, tool.T256: 58.0, tool.T256SK: 50.0, tool.T128SK: 10.0,
              tool.T256SWAP: 45.0, tool.T128SWAP: 11.0}
    old_widths = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 63, 64, 256]
    for n in (6144, 4096):
        rows = tool.table_rows({(n, 4096): {t: dict(routes) for t in old_widths}}, 0.03)
        assert all(hi <= tool.MAX_TOKENS for _, _, _, hi, _ in rows), rows
        rows = tool.table_rows({(n, 4096): {t: dict(routes) for t in (64, 96, 128)}}, 0.03)
        assert rows == [], rows
    assert tool.derived_tile(6144, 4096, 129, last=tool.MAX_TOKENS_WIDE) == tool.T128SWAP
    # Two widths with one above 128 fill the segment.
    rows = tool.table_rows({(6144, 4096): {64: dict(routes), 160: {**routes, tool.T128SWAP: 10.1}}}, 0.03)
    assert rows == [(6144, 4096, 64, 159, tool.T128SK), (6144, 4096, 160, 255, tool.T128SWAP)]
    # from-bench names the segment it left to the derivation.
    text = "\n".join(
        f"n=  6144 k=  4096 T={t:4d}  cutlass_128sk         10.0 us   943.7 GB/s     6.7 TFLOP/s" for t in (8, 64)
    )
    tmp = tmp_path / "old.txt"
    tmp.write_text(text)
    assert tool.main(["from-bench", str(tmp)]) == 0
    err = capsys.readouterr().err
    assert "from-bench: n=6144 k=4096: 64-255 measured only at [64]; that band keeps the derivation" in err


def test_ledger_and_docs():
    ledger = tomllib.loads(_read(LEDGER))
    topic = {t["id"]: t for t in ledger["topic"]}["T98"]
    assert set(topic["files"]) == {
        "csrc/src/serve/ops/linear/nvfp4/nvfp4_cublaslt.cpp",
        "csrc/src/serve/ops/linear/w8a8/w4fp4_cutlass_gemm.h",
        "csrc/src/serve/ops/linear/w8a8/w4fp4_cutlass_gemm.cu",
    }
    for path in topic["fork_files"] + topic["tests"]:
        assert (REPO / path).exists(), path
    assert SWITCH in topic["switch"] and "default" in topic["switch"]
    assert SWITCH in _read(PERFORMANCE)
    assert 'topic = "T98"' in _read(EXPERIMENTS)
    # Every place that lists the switch's values names table255, and no doc says prompt rounds of 64 tokens or more
    # never reach the table without the table255 exception.
    roadmap = _read(REPO / "fork/docs/perf-roadmap/serve.md")
    assert f"{SWITCH}=table|rows" not in roadmap and roadmap.count(f"{SWITCH}=table|table255|rows") == 2
    assert "prompt 轮（≥ 64 个 token）与 GB10 不受影响" not in _read(PERFORMANCE)


# ============================================================================== card entries and the width check
WIDTHS_TEST = REPO / "fork/native/tests/test-fork-nvfp4-sm120-widths.cpp"
FORK_CMAKE = REPO / "fork/native/cmake/fork_native.cmake"
SEGMENT_SHAPES = [
    (4096, 4096),
    (1024, 4096),
    (8192, 4096),
    (4096, 12288),
    (24576, 4096),
    (4096, 3840),
    (2048, 3840),
    (3840, 4096),
    (30720, 3840),
    (3840, 15360),
    (6144, 4096),
]


def _experiments(topic: str) -> dict[str, dict]:
    """The catalog's [[experiment]] entries of `topic`, one per matrix row, keyed by the expanded id."""
    out = {}
    for raw in tomllib.loads(_read(EXPERIMENTS))["experiment"]:
        if raw.get("topic") != topic:
            continue
        matrix = raw.get("matrix") or {}
        axes = list(matrix)
        for combo in itertools.product(*(matrix[a] for a in axes)):
            name = raw.get("id_format", raw["id"])
            for axis, value in zip(axes, combo):
                name = name.replace("{" + axis + "}", str(value))
            out[name] = {**raw, "vars": {**raw.get("vars", {}), **{a: str(v) for a, v in zip(axes, combo)}}}
    return out


def test_card_one_user_row_expects_no_change():
    """One token per decode round never reaches the table (kMinTokens = 2), so T98-u1 must pass when B equals A:
    a 1.2x expectation or a refute at B/A <= 1.0 would give the wrong verdict whenever the claim holds."""
    rows = _experiments("T98")
    assert {"T98-route-bench", "T98-u1", "T98-u4", "T98-u8", "T98-u16"} <= set(rows)
    one = rows["T98-u1"]
    assert one["vars"]["users"] == "1"
    for rule in one.get("expect", []) + one.get("refute", []):
        assert rule.get("min_ratio", 0.0) <= 1.0, rule
    for rule in one.get("refute", []):
        assert "max_ratio" not in rule or rule["max_ratio"] < 0.97, rule
    for users in (4, 8, 16):
        row = rows[f"T98-u{users}"]
        assert row["vars"]["users"].replace("{u}", row["vars"]["u"]) == str(users)
        assert {"metric": "decode_tok_s", "min_ratio": 1.2} in row["expect"]


def test_route_bench_entry_runs_the_width_check_on_engine_shapes():
    bench = _experiments("T98")["T98-route-bench"]
    checks = {c["name"]: c for c in bench.get("checks", [])}
    assert "^sinfer_fork_nvfp4_sm120_widths_test$" in checks["widths"]["cmd"]
    assert "WRONG" in checks["widths"]["reject"] and "Skipped" in checks["widths"]["reject"]
    workload = tomllib.loads(_read(EXPERIMENTS))["workload"]["nvfp4-route-bench"]
    args = [int(a) for a in workload["cmd"][2:]]
    assert sorted(zip(args[::2], args[1::2])) == sorted(SEGMENT_SHAPES)


def test_width_check_covers_every_table_width():
    """Upstream's route bench checks results at T = 8, 32 and 128 only; the fork's GPU test checks 2..63."""
    upstream = code(_read(ROUTE_BENCH))
    assert "for (const int t : {8, 32, 128}) { failures += check(p, t, &usable); }" in upstream
    source = _read(WIDTHS_TEST)
    text = code(source)
    assert "for (int t = table::kMinTokens; t <= 128; ++t) { out.push_back(t); }" in text
    assert "out.insert(out.end(), std::begin(kWideWidths), std::end(kWideWidths));" in text
    wide = re.search(r"kWideWidths\[\] = \{(.*?)\};", source, re.S).group(1)
    wide = [int(w) for w in wide.split(",")]
    assert min(wide) == 129 and max(wide) == 255 and wide == sorted(set(wide))
    assert "table::table_tile(p.n, p.k, t, sm_count, table::kMaxTokensWide)" in text
    shapes = re.search(r"kShapes\[\] = \{(.*?)\};", source, re.S).group(1)
    assert [tuple(map(int, m)) for m in re.findall(r"\{(\d+), (\d+)\}", shapes)] == SEGMENT_SHAPES
    for n, k in SEGMENT_SHAPES:  # every engine shape of 4096 rows or more gets a CUTLASS tile from the table
        for t in (2, 63):
            assert (tool.derived_tile(n, k, t) >= 0) == (n >= 4096), (n, k, t)
        for t in (64, 128, 129, 255):
            assert (tool.derived_tile(n, k, t, last=tool.MAX_TOKENS_WIDE) >= 0) == (n >= 4096), (n, k, t)
    assert 'setenv("SUROGATE_SERVE_NVFP4_CUTLASS", "off", 1);' in text
    assert "const bool bad = !(error <= 1e-2) || repeat_differs;" in text
    assert "return counts.wrong == 0 ? 0 : 1;" in text
    # Both forms the engine calls: the store (input projections, beta 0) and the in-place residual
    # (nvfp4_linear_add_w4a4's o and down at verify widths: C == D, beta 1, CUTLASS's launch<true, ...>), the
    # latter from a random residual and against cuBLASLt with beta 1.
    assert "o.fill_residual(p, check(p, t, sm_count, false, o, counts)); check(p, t, sm_count, true, o, counts);" in text
    assert "residual ? 1.0F : 0.0F," in text
    assert "residual ? out.data : nullptr, out.data," in text
    assert "cudaMemcpy(out.data, residual_buffer.p, bytes, cudaMemcpyDeviceToDevice)" in text
    # The residual is drawn on the output's scale (plus or minus the store reference's largest |W x|): the measure
    # divides by the largest |reference|, so a small residual let a dropped or doubled C pass near the bound.
    assert "fill_uniform(values, 977U + static_cast<std::uint32_t>(t), -a, a);" in text
    assert "-8.0F, 8.0F" not in text
    assert "scale = std::max(scale, std::fabs(static_cast<double>(value)));" in text
    assert "return scale;" in text
    cmake = code(_read(FORK_CMAKE))
    assert '"${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-nvfp4-sm120-widths.cpp"' in cmake
    assert '"${_t98_dir}/ops/linear/linear_test_common.cpp"' in cmake
    assert "add_test(NAME sinfer_fork_nvfp4_sm120_widths_test COMMAND sinfer_fork_nvfp4_sm120_widths_test)" in cmake


def test_docs_name_the_calls_the_engine_makes():
    """The attention and GDN input projections call the GEMM per segment, so the parent shapes are not table rows."""
    perf = _read(PERFORMANCE)
    start = perf.index("## 服务端 SM 12.0 的 NVFP4 tile 表（ledger T98）")
    section = perf[start:]
    assert "| 10240 × 4096" not in section and "| 12288 × 4096" not in section
    assert "| 8192 × 4096（9B GDN 的 qkv 段） | 128sk |" in section
    assert "sinfer_fork_nvfp4_sm120_widths_test" in section


def test_width_check_runs_the_tables_tile_twice():
    """table255's stream-K splits must reduce in the same order every run: the GPU test compares two runs bitwise."""
    text = code(_read(WIDTHS_TEST))
    assert "if (tile.index == picked) { o.prepare(p, residual); const bool ran = o.cutlass(p, tile.index, residual);" in text
    assert "std::memcmp(second.data(), first.data(), count * sizeof(float)) != 0;" in text
    assert "const bool bad = !(error <= 1e-2) || repeat_differs;" in text


def test_card_wide_band_entries():
    rows = _experiments("T98")
    assert {"T98w-route-bench", "T98w-u64", "T98w-u96", "T98w-u128", "T98w-u128-vs-128sk", "T98w-det-u128"} <= set(rows)
    for name in ("T98w-u64", "T98w-u96", "T98w-u128", "T98w-u128-vs-128sk", "T98w-det-u128"):
        row = rows[name]
        assert row["model"] == "q8b-nvfp4"
        assert row["b"]["env"] == {SWITCH: "table255"}
        assert row["b_expect"] == [r"\[fork T98\] SUROGATE_SERVE_NVFP4_SM120_RULE=table255: 2-255 token"]
        users = int(row["vars"]["users"].replace("{u}", row["vars"].get("u", "")))
        assert int(row["vars"]["lanes"]) >= users  # every user decodes in the same round
    for users in (64, 96, 128):
        assert {"metric": "decode_tok_s", "min_ratio": 1.1} in rows[f"T98w-u{users}"]["expect"]
    det = rows["T98w-det-u128"]
    assert det["class"] == "identical" and det["a"] == det["b"]
    assert rows["T98w-u128-vs-128sk"]["a"]["env"] == {"SUROGATE_SERVE_NVFP4_CUTLASS": "128sk"}
    workload = tomllib.loads(_read(EXPERIMENTS))["workload"]["nvfp4-route-bench"]
    widths = [int(t) for t in workload["env"]["SUROGATE_NVFP4_BENCH_T"].split(",")]
    assert {64, 96, 128, 160, 192, 255, 256} <= set(widths)
    # The 8B's four shapes are timed (6144 x 4096 only by this workload).
    args = [int(a) for a in workload["cmd"][2:]]
    assert {(6144, 4096), (4096, 4096), (24576, 4096), (4096, 12288)} <= set(zip(args[::2], args[1::2]))


def test_fake_card_prints_both_lines():
    fake = tomllib.loads(_read(REPO / "fork/card/fake/profile.toml"))
    messages = {e["match"].get(SWITCH): e["message"] for e in fake["effect"] if SWITCH in e.get("match", {})}
    assert messages["table"].startswith(f"[fork T98] {SWITCH}=table: 2-63 token NVFP4 GEMMs")
    assert messages["table255"].startswith(f"[fork T98] {SWITCH}=table255: 2-255 token NVFP4 GEMMs")
    glue = _read(DEVICE_H)
    assert '"2-255 token NVFP4 GEMMs take the SM 12.0 tile table"' in glue
    assert '"2-63 token NVFP4 GEMMs take the SM 12.0 tile table"' in glue
