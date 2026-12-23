"""Ledger topic T98 (roadmap serve R4: the SM 12.0 tile table of generic NVFP4 weights at 2-63 tokens,
SUROGATE_SERVE_NVFP4_SM120_RULE=table), runnable without a GPU.

nvfp4_cutlass_tile_for (csrc/src/serve/ops/linear/nvfp4/nvfp4_cublaslt.cpp) asks
surogate_fork/nvfp4_sm120_tile_rule.h for a tile when the switch is table, the card is SM 12.0 and
SUROGATE_SERVE_NVFP4_CUTLASS is unset; nvfp4_cublaslt_prewarm then builds the stream-K workspace before a capture.
What runs here:

1. fork/native/tests/host/nvfp4_sm120_tile_rule_check.cpp (host C++), twice: against the checked-in measured rows
   (none yet) and against rows that fork/tools/nvfp4_sm120_table.py writes from a synthetic bench log
   (nvfp4_table_fixtures/route_bench.txt, invented numbers in sinfer_nvfp4_route_bench's format).
2. The tool: the rows it derives from the fixture, its summary, and its Python copy of the derivation against the
   header's on a grid of shapes, token counts and SM counts.
3. Source pins: the two hunks of nvfp4_cublaslt.cpp and the prewarm of w4fp4_cutlass_gemm.{h,cu}, upstream's tile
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
EMPTY_CASES = ["switch_values", "token_band", "ctas", "stream_k_heuristic", "derivation", "measured_rows_empty"]
FIXTURE_CASES = ["switch_values", "token_band", "ctas", "stream_k_heuristic", "derivation", "measured_rows_fixture"]
FIXTURE_ROWS = [(3840, 4096, 2, 15, -1), (3840, 4096, 16, 63, 5), (4096, 4096, 2, 7, -1), (4096, 4096, 8, 63, 3)]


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


def _build(tmp: Path, name: str, extra: list[str]) -> Path:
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
            str(HOST_CHECK),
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
    grid = list(
        itertools.product(
            [128, 1024, 2048, 3840, 4096, 5120, 8192, 10240, 10752, 12288, 21760, 24576, 30720, 43520, 49152],
            [1024, 1152, 2048, 3840, 4096, 12288, 15360],
            [0, 1, 2, 3, 17, 63, 64, 256],
            [48, 84, 170, 188],
        )
    )
    lines = "".join(f"{r} {k} {t} {s}\n" for r, k, t, s in grid)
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
    assert "kMinTokens = 2;" in header and "kMaxTokens = 63;" in header
    for t in (1, 64, 2048):
        assert tool.derived_tile(4096, 4096, t) == tool.NO_CHOICE


def test_device_glue_reads_once_and_only_on_sm120():
    glue = code(_read(DEVICE_H))
    assert "static const int sms = [] { if (parse_rule(std::getenv(kSwitch)) != Rule::Table) { return 0; }" in glue
    assert "const bool on = major == 12 && minor == 0 && count > 0;" in glue
    assert f'kSwitch = "{SWITCH}"' in _read(RULE_H)


def test_checked_in_rows_are_empty_or_generated():
    text = _read(ROWS_INC)
    rows = re.findall(r"^\s*\{(\d+), (\d+), (\d+), (\d+), (-?\d+)\},", text, re.M)
    assert "Generated by fork/tools/nvfp4_sm120_table.py" in text
    for _n, _k, lo, hi, tile in rows:
        assert 2 <= int(lo) <= int(hi) <= 63 and int(tile) in tool.TILE_NAMES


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
    assert "for (int t = table::kMinTokens; t <= table::kMaxTokens; ++t) { out.push_back(t); }" in text
    shapes = re.search(r"kShapes\[\] = \{(.*?)\};", source, re.S).group(1)
    assert [tuple(map(int, m)) for m in re.findall(r"\{(\d+), (\d+)\}", shapes)] == SEGMENT_SHAPES
    for n, k in SEGMENT_SHAPES:  # every engine shape of 4096 rows or more gets a CUTLASS tile from the table
        for t in (2, 63):
            assert (tool.derived_tile(n, k, t) >= 0) == (n >= 4096), (n, k, t)
    assert 'setenv("SUROGATE_SERVE_NVFP4_CUTLASS", "off", 1);' in text
    assert "const bool bad = !(error <= 1e-2);" in text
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
