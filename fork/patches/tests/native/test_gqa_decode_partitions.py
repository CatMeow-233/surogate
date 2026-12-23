"""Ledger topics T95 (fine decode partitions on sm_12x) and T96 (two-slot K/V ring), runnable without a GPU.

SUROGATE_SERVE_GQA_FINE_PARTITIONS=1|long gives a cc 12.x device Hopper's fine key partitions (or those plus 512-key
partitions past 64K) in the split-KV small-T decode kernels; SUROGATE_SERVE_GQA_DECODE_RING=1 stages the next BF16
key tile while the current one is scored, for launches whose grid is one wave. surogate_fork/gqa_decode_partitions.h
states the rules. What runs here:

1. fork/native/tests/host/gqa_decode_partitions_check.cu, compiled by nvcc as host code over the kernels' own header
   (the tables, the launch capacity, the shared-memory layouts): switch parsing, every table tiles the keys within the
   kernel's page and QSA lists, the capacity bounds every row's partitions, a model of the partial kernel and the
   reducer against an fp64 oracle with batch invariance (B=1 against a B=8 envelope) and equal bits below 4096 keys,
   and the ring's shared-memory rule over every registered shape. Skipped without nvcc.
2. Source pins: the kernels read the table they are given and nothing else, every launch passes the host's table,
   the ring path issues the plain path's loads and skips only its synchronous stage and wait, the switches are
   documented, the build and the ledger.
3. With nvcc: one geometry's plain and ring kernels compile for sm_120a; the ring holds two cp.async groups (a wait
   for one outstanding group, then for none), the same tensor-core instructions as the plain kernel and no local
   memory.

GPU behaviour (bits on the card, time, occupancy) is unverified here: fork/card/experiments.toml (T95-*, T96-*) and
fork/docs/performance.md give the RTX 5090 measurements.
"""

import collections
import itertools
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
SERVE = REPO / "csrc/src/serve"
FORK_INCLUDE = REPO / "fork/native/include"
HEADER = FORK_INCLUDE / "surogate_fork/gqa_decode_partitions.h"
HOST_CHECK = REPO / "fork/native/tests/host/gqa_decode_partitions_check.cu"
DECODE = SERVE / "ops/kernel/gqa_attention_decode.cuh"
BF16 = SERVE / "ops/kernel/gqa_attention_decode_bf16.cuh"
LAUNCH = SERVE / "ops/launcher/gqa_attention_decode_launch.cuh"
LEDGER = REPO / "fork/patches/ledger.toml"
PERFORMANCE = REPO / "fork/docs/performance.md"
EXPERIMENTS = REPO / "fork/card/experiments.toml"
FINE = "SUROGATE_SERVE_GQA_FINE_PARTITIONS"
RING = "SUROGATE_SERVE_GQA_DECODE_RING"
CASES = ["switches", "tables", "capacity", "merge", "ring"]


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def code(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"//[^\n]*", "", text)).strip()


def definition(path: Path, signature: str) -> str:
    """The text from `signature` to the closing brace of the body that follows it."""
    text = _read(path)
    match = re.search(signature, text)
    assert match, f"{path}: {signature!r} not found"
    # The body opens at the first `{` after the parameter list (default arguments such as `GqaBlockMask{}` have
    # braces of their own); a lambda or a variable has no parameter list before its `{`.
    qualifiers = r"\s*(?:const\s*)?(?:noexcept\s*)?(?:->\s*[\w:<>]+\s*)?\{"
    here = re.compile(qualifiers).match(text, match.end())
    found = here or re.compile(r"\)" + qualifiers).search(text, match.end())
    start = found.end() - 1
    depth = 0
    for j in range(start, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[match.start() : j + 1]
    raise AssertionError(f"{path}: unbalanced braces after {signature!r}")


def _nvcc():
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")):
        if root and (Path(root) / "bin/nvcc").exists():
            return Path(root) / "bin/nvcc"
    found = shutil.which("nvcc")
    return Path(found) if found else None


def _compile(nvcc: Path, source: Path, out: Path, *extra: str) -> None:
    build = subprocess.run(
        # the flags of sinfer_ops: no --expt-relaxed-constexpr there, so a host-only constexpr call must fail here
        [str(nvcc), "-std=c++20", "-O3", "-DNDEBUG",
         "-gencode=arch=compute_120a,code=sm_120a", "-I", str(SERVE), "-I", str(FORK_INCLUDE), *extra, str(source),
         "-o", str(out)],
        capture_output=True, text=True, timeout=1800)
    assert build.returncode == 0, build.stderr[-4000:]


# ============================================================================================== host check
@pytest.fixture(scope="module")
def host_check(tmp_path_factory):
    nvcc = _nvcc()
    if nvcc is None:
        pytest.skip("nvcc not found")
    binary = tmp_path_factory.mktemp("gqa_decode_partitions") / "check"
    _compile(nvcc, HOST_CHECK, binary)
    return binary


@pytest.mark.parametrize("case", CASES)
def test_host_check(host_check, case):
    run = subprocess.run([str(host_check), case], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout + run.stderr
    assert f"ok {case}" in run.stdout


def test_host_check_lists_every_case(host_check):
    main = definition(HOST_CHECK, r"int main\(int argc, char\*\* argv\)")
    assert set(re.findall(r'run\("(\w+)", check_\w+\)', main)) == set(CASES)
    run = subprocess.run([str(host_check), "nope"], capture_output=True, text=True)
    assert run.returncode == 2


def test_host_check_quotes_the_capacities_the_docs_use(host_check):
    run = subprocess.run([str(host_check), "capacity"], capture_output=True, text=True, timeout=600)
    assert "capacity table 0: 4K=32 8K=40 16K=56 32K=64 64K=80 128K=112" in run.stdout
    assert "capacity table 1: 4K=32 8K=64 16K=128 32K=192 64K=320 128K=352" in run.stdout
    assert "capacity table 2: 4K=32 8K=64 16K=128 32K=192 64K=320 128K=448" in run.stdout
    perf = _read(PERFORMANCE)
    for row in ("| 32K | 64 | 192 | 192 |", "| 128K | 112 | 352 | 448 |"):
        assert row in perf, row


# ============================================================================================== source pins
def partial_kernel() -> str:
    return code(definition(BF16, r"__global__ void gqa_attention_small_t_tc_partial_bf16_kernel\("))


def reducer() -> str:
    return code(definition(DECODE, r"__global__ void gqa_attention_small_t_reduce_output_kernel\("))


def test_kernels_read_only_the_table_they_are_given():
    for name, body in (("partial", partial_kernel()), ("reducer", reducer())):
        assert not re.search(r"gqa_key_partition(?:_begin)?\(", body), name
        assert "gqa_fine_key_partitions" not in body and "gqa_partition_table" not in body, name
    partial = partial_kernel()
    assert partial.count("partition_table)") == 4  # first, last, begin, end
    assert "gqa_key_partition_in(last_pos, partition_table) + 1 - gqa_key_partition_in(key_lo, partition_table)" in (
        reducer())
    for body in (partial_kernel(), reducer()):
        assert "std::int32_t partition_table" in body


def test_every_launch_passes_the_hosts_table():
    launch = code(_read(LAUNCH))
    # QSA, resident, ring, dense partial launches and the reducer.
    assert launch.count("gqa_partition_table()") == 6  # the five launches and the capacity
    assert ("return gqa_small_t_partition_capacity(envelope.max_visible_keys, span, gqa_partition_table());"
            in launch)
    host = code(definition(DECODE, r"inline int gqa_host_partition_table\(\)"))
    assert ("known = 1 + surogate_fork::gqa_decode_partitions::device_table( major, minor, "
            "surogate_fork::gqa_decode_partitions::fine_switch());") in host
    # Upstream's one-argument forms answer the host table on the host and Hopper's constant on the device.
    table = code(definition(DECODE, r"__host__ __device__ inline int gqa_partition_table\(\)"))
    assert "return gqa_fine_key_partitions() ? 1 : 0;" in table and "detail::gqa_host_partition_table();" in table


def test_upstream_tables_unchanged():
    """Table 0 and 1 are upstream's default and Hopper tables; table 2 adds one line to each function."""
    part = code(definition(DECODE, r"__host__ __device__ inline int gqa_key_partition_in\("))
    begin = code(definition(DECODE, r"__host__ __device__ inline int gqa_key_partition_begin_in\("))
    assert part == code("""__host__ __device__ inline int gqa_key_partition_in(int key, int table) {
        if (table != 0) {
            if (key < 16384) { return key / 128; }
            if (key < 65536) { return 128 + (key - 16384) / 256; }
            if (table == 2) { return 320 + (key - 65536) / 512; }
            return 320 + (key - 65536) / 2048;
        }
        if (key < 4096) { return key / 128; }
        if (key < 16384) { return 32 + (key - 4096) / 512; }
        return 56 + (key - 16384) / 2048;
    }""")
    assert begin == code("""__host__ __device__ inline int gqa_key_partition_begin_in(int partition, int table) {
        if (table != 0) {
            if (partition < 128) { return partition * 128; }
            if (partition < 320) { return 16384 + (partition - 128) * 256; }
            if (table == 2) { return 65536 + (partition - 320) * 512; }
            return 65536 + (partition - 320) * 2048;
        }
        if (partition < 32) { return partition * 128; }
        if (partition < 56) { return 4096 + (partition - 32) * 512; }
        return 16384 + (partition - 56) * 2048;
    }""")


def test_ring_issues_the_plain_loads_and_skips_only_the_synchronous_stage():
    body = partial_kernel()
    ring = code(definition(BF16, r"const auto ring_stage = \[&\]\(int kb, __nv_bfloat16\* ring_k\)"))
    # The same loads: input rows for this call's own tokens, the cache otherwise (stage_cache_pair), zeros outside.
    for piece in ("sinfer::ops::cp_async<16>(k_dst, &input.k[off]);", "sinfer::ops::cp_async<16>(v_dst, &input.v[off]);",
                  "stage_cache_pair(k_dst, v_dst, &cache_k[off], &cache_v[off]);",
                  "store_vec(k_dst, make_int4(0, 0, 0, 0));", "store_vec(v_dst, make_int4(0, 0, 0, 0));",
                  "from_new = new_token >= 0 && new_token < valid_tokens && key >= first_pos;",
                  "&ring_k[key_l * D + gqa_small_t_tc_swz(key_l, d)]", "sinfer::ops::cp_commit();"):
        assert piece in ring, piece
    # Plain path: the synchronous stage then commit, wait for everything, barrier. Ring: stage kb + 1, wait for one.
    assert "if constexpr (!Ring) { sinfer::ops::cp_commit(); sinfer::ops::cp_wait<0>(); } __syncthreads();" in body
    assert "staged = true;" in body and "for (int chunk = staged ? Bc * (D / 8) : tid; chunk < Bc * (D / 8);" in body
    assert "constexpr int kRingSlot1At = QResident ? ResidentSmem::kBytes : Smem::kBytes;" in body
    assert ("static_assert(!Ring || (!kFp8Cache && !Sparse && !LaneColumns && Geometry::HeadDim <= 256)" in body)


def test_ring_reads_the_slot_each_tile_was_staged_into():
    """Every stage and every read takes its slot from ring_slot_k, i.e. ring_slot (the rule the host check's `ring`
    case replays against the plain loop), and the wait follows ring_outstanding. A read or a stage of the other slot
    would score the wrong tile; the SASS test counts instructions and would not see it."""
    body = partial_kernel()
    assert ("const auto ring_slot_k = [ring_k0, ring_k1](int kb) { "
            "return surogate_fork::gqa_decode_partitions::ring_slot(kb) != 0 ? ring_k1 : ring_k0; };") in body
    assert "if constexpr (Ring) { if (key_blocks > 0) { ring_stage(0, ring_slot_k(0)); } }" in body
    # The wait test is ring_outstanding(kb, key_blocks) != 0, spelled as it was (the same SASS as before the helper).
    assert ("if constexpr (Ring) { if (kb + 1 < key_blocks) { ring_stage(kb + 1, ring_slot_k(kb + 1)); "
            "sinfer::ops::cp_wait<1>(); } else { sinfer::ops::cp_wait<0>(); } k_s = ring_slot_k(kb); "
            "v_s = k_s + Bc * D; staged = true; }") in body
    # The slots are named nowhere else: the declarations, the capture and the one selection.
    assert body.count("ring_k0") == 3 and body.count("ring_k1") == 3
    assert body.count("ring_stage(") == 2  # tile 0 and tile kb + 1 (the definition is `ring_stage = [&]`)
    header = code(_read(HEADER))
    assert "constexpr int ring_slot(int kb) noexcept { return kb & 1; }" in header
    assert "constexpr int ring_outstanding(int kb, int key_blocks) noexcept { return kb + 1 < key_blocks ? 1 : 0; }" in (
        header)


def test_host_check_quotes_the_ring_grids_the_card_uses(host_check):
    """Which bench launches take the ring (an estimate of the card's co-residency; the card's query decides): the
    T96 bench rows and performance.md quote these lines."""
    run = subprocess.run([str(host_check), "ring"], capture_output=True, text=True, timeout=600)
    out = run.stdout
    expected = {
        ("d256-h16-kv2", 0): "(one wave 170; ring 2K to 64K)",
        ("d256-h16-kv2", 1): "(one wave 170; ring 2K to 8K)",
        ("d256-h24-kv4", 0): "(one wave 170; ring 2K to 8K)",
        ("d256-h24-kv4", 1): "(one wave 170; ring 2K to 4K)",
        ("d128-h32-kv8", 0): "(one wave 340; ring 2K to 8K)",
        ("d128-h32-kv8", 1): "(one wave 340; ring 2K to 4K)",
        ("d128-h16-kv8", 0): "(one wave 340; ring 2K to 8K)",
    }
    for (bench, table), tail in expected.items():
        line = next((l for l in out.splitlines() if l.startswith(f"ring grids {bench} ") and f"table {table} B=1:" in l),
                    None)
        assert line and line.endswith(tail), (bench, table, line)
        b8 = next(l for l in out.splitlines() if l.startswith(f"ring grids {bench} ") and f"table {table} B=8:" in l)
        assert b8.endswith("ring none)"), b8
    perf = _read(PERFORMANCE)
    for row in ("| d256-h16-kv2（Gqa256_16q2） | 2K–64K", "| d256-h24-kv4（Gqa256_24q4） | 2K–8K",
                "| d128-h32-kv8（Gqa128_32q8，要 T16） | 2K–8K"):
        assert row in perf, row
    by_id = {e["id"]: e for e in tomllib.loads(_read(EXPERIMENTS))["experiment"]}
    assert "d256-h16-kv2 的 B=1 从 2K 到 64K 都启用" in by_id["T96-bench-{g}"]["pass"]
    assert "d256-h24-kv4 的 B=1 从 2K 到 8K 启用" in by_id["T96-bench-{g}"]["pass"]
    assert "环在 B=1 的 2K 到 8K 启用" in by_id["T96-bench-d128-h32-kv8"]["pass"]


def _fork_shapes():
    text = _read(FORK_INCLUDE / "surogate_fork/gqa_fork_shapes.h")
    table = re.search(r"kGqaForkShapes\[\] = \{(.*?)\};", text, re.S).group(1)
    return {tuple(int(v) for v in m) for m in re.findall(r"\{(\d+), (\d+), (\d+)\}", table)}


def _substitute(value, sub):
    if isinstance(value, str):
        for axis, v in sub.items():
            value = value.replace("{" + axis + "}", v)
        return value
    if isinstance(value, dict):
        return {_substitute(k, sub): _substitute(v, sub) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute(v, sub) for v in value]
    return value


def _expanded(entry):
    """The experiments a catalog entry stands for, one per matrix combination (as fork/card expands them)."""
    matrix = entry.get("matrix")
    if not matrix:
        return [entry]
    rest = {k: v for k, v in entry.items() if k != "matrix"}
    return [_substitute(rest, dict(zip(matrix, combo))) for combo in itertools.product(*matrix.values())]


def test_bench_rows_on_fork_shapes_turn_t16_on_both_sides():
    """A fork-registered shape (T16) runs the generic split-KV kernel unless SUROGATE_SERVE_GQA_FORK_SHAPES=1, and
    the generic kernel has neither the partition tables nor the ring: a T95/T96 row on such a shape without T16 on
    both sides would compare the generic kernel with itself."""
    forks = _fork_shapes()
    assert (128, 32, 8) in forks
    seen = 0
    for raw in tomllib.loads(_read(EXPERIMENTS))["experiment"]:
        if raw["topic"] not in ("T95", "T96"):
            continue
        for e in _expanded(raw):
            geometry = e.get("vars", {}).get("geometry")
            if not geometry:
                continue
            m = re.fullmatch(r"d(\d+)-h(\d+)-kv(\d+)", geometry)
            assert m, geometry
            if tuple(int(v) for v in m.groups()) not in forks:
                continue
            seen += 1
            for side in ("a", "b"):
                assert e.get(side, {}).get("env", {}).get("SUROGATE_SERVE_GQA_FORK_SHAPES") == "1", (e["id"], side)
    assert seen == 3  # T95-bench-d128-h32-kv8-{1,long}, T96-bench-d128-h32-kv8


def test_ring_launch_rule():
    launch = code(_read(LAUNCH))
    helper = code(definition(LAUNCH, r"const auto launch_ring = \[&\]"))
    assert "if (!parts::ring_enabled()) { return false; }" in helper
    assert "const int ring_smem = smem + parts::ring_slot_bytes(Geometry::HeadDim);" in helper
    assert "::sinfer::ops::cooperative_capacity_per_device(ring_kernel, threads, ring_smem)" in helper
    assert launch.count("if (launch_ring(gqa_attention_small_t_tc_partial_bf16_kernel<") == 2
    assert launch.count("surogate_fork::gqa_decode_partitions::ring_capable( Geometry::HeadDim, kBf16Cache, false, "
                        "TokenTile, LaneColumns,") == 2


def test_switches_default_off_and_documented():
    header = _read(HEADER)
    assert f'inline constexpr const char* kFineSwitch = "{FINE}";' in header
    assert f'inline constexpr const char* kRingSwitch = "{RING}";' in header
    assert "static const int table = fine_switch_table(std::getenv(kFineSwitch));" in header
    assert "const bool on = ring_switch_value(std::getenv(kRingSwitch));" in header
    # The log lines the card's experiments expect on their B side.
    assert '"gqa decode ring (ledger T96): on\\n"' in header
    assert '"gqa decode partitions (ledger T95): device %d cc %d.%d uses the %s table\\n"' in header
    assert "report_device_table(device, major, minor, known - 1);" in code(_read(DECODE))
    perf = _read(PERFORMANCE)
    for name in (FINE, RING):
        assert name in perf
    catalog = tomllib.loads(_read(EXPERIMENTS))
    by_topic = collections.defaultdict(list)
    for e in catalog["experiment"]:
        by_topic[e["topic"]].append(e)
    assert any(e.get("b", {}).get("env", {}).get(FINE) == "1" for e in by_topic["T95"])
    assert any(e.get("b", {}).get("env", {}).get(FINE) == "long" for e in by_topic["T95"])
    assert any(e.get("b", {}).get("env", {}).get(RING) == "1" and e["class"] == "identical" for e in by_topic["T96"])
    assert all(e["class"] != "identical" for e in by_topic["T95"])


def test_ledger():
    ledger = tomllib.loads(_read(LEDGER))
    topics = {t["id"]: t for t in ledger["topic"]}
    for tid, name in (("T95", FINE), ("T96", RING)):
        topic = topics[tid]
        assert name in topic["switch"] and "default" in topic["switch"]
        for path in topic["files"] + topic["fork_files"] + topic["tests"]:
            assert (REPO / path).exists(), path
    assert set(topics["T95"]["files"]) == {
        "csrc/src/serve/ops/kernel/gqa_attention_decode.cuh",
        "csrc/src/serve/ops/kernel/gqa_attention_decode_bf16.cuh",
        "csrc/src/serve/ops/launcher/gqa_attention_decode_launch.cuh",
    }
    assert set(topics["T96"]["files"]) == {
        "csrc/src/serve/ops/kernel/gqa_attention_decode_bf16.cuh",
        "csrc/src/serve/ops/launcher/gqa_attention_decode_launch.cuh",
    }
    assert "results differ" in topics["T95"]["switch"]
    assert "bit-identical" in topics["T96"]["switch"]


# ============================================================================================== nvcc
SASS_TU = r"""
#include "ops/kernel/gqa_attention_decode_bf16.cuh"
namespace o = sinfer::ops;
// Width-one decode kernels the launcher picks (append and cached input): the 256-wide resident tile and the
// two-warp 128-wide tile, each plain and with the ring.
void* refs[] = {
    (void*)&o::gqa_attention_small_t_tc_partial_bf16_kernel<o::Gqa256_8q1, 1, 2, false, false, o::GqaCachedInput,
        __nv_bfloat16, false, 4, false, 128, true, false>,
    (void*)&o::gqa_attention_small_t_tc_partial_bf16_kernel<o::Gqa256_8q1, 1, 2, false, false, o::GqaCachedInput,
        __nv_bfloat16, false, 4, false, 128, true, true>,
    (void*)&o::gqa_attention_small_t_tc_partial_bf16_kernel<o::Gqa128_16q8, 1, 2, true, true, o::GqaAppendInput,
        __nv_bfloat16, false, 4, false, 128, false, false>,
    (void*)&o::gqa_attention_small_t_tc_partial_bf16_kernel<o::Gqa128_16q8, 1, 2, true, true, o::GqaAppendInput,
        __nv_bfloat16, false, 4, false, 128, false, true>,
};
"""


def _functions(dump: str) -> dict:
    out, name = {}, None
    for line in dump.splitlines():
        m = re.match(r"\s+Function : (\S+)", line)
        if m:
            name = m.group(1)
            out[name] = []
            continue
        m = re.match(r"\s+/\*[0-9a-f]{4}\*/\s+(.*?);", line)
        if name and m:
            out[name].append(m.group(1).strip())
    return out


@pytest.fixture(scope="module")
def sass(tmp_path_factory):
    nvcc = _nvcc()
    if nvcc is None:
        pytest.skip("nvcc not found")
    work = tmp_path_factory.mktemp("gqa_decode_ring")
    source = work / "ring.cu"
    source.write_text(SASS_TU)
    obj = work / "ring.o"
    _compile(nvcc, source, obj, "-c")
    dump = subprocess.run([str(nvcc.parent / "cuobjdump"), "-sass", str(obj)], capture_output=True, text=True,
                          check=True).stdout
    funcs = _functions(dump)
    assert len(funcs) == 4, list(funcs)
    # Mangled names: the Ring argument is the last template argument (Lb0E / Lb1E before the closing E).
    pairs = collections.defaultdict(dict)
    for name, body in funcs.items():
        m = re.search(r"Lb([01])EEEv", name)
        assert m, name
        pairs[name[: m.start()]][m.group(1) == "1"] = body
    assert len(pairs) == 2
    return pairs


def _opcodes(body):
    return collections.Counter(re.sub(r"^@!?U?P\w+\s+", "", ins).split(" ")[0] for ins in body)


def test_sass_ring_waits_for_one_group_and_spills_nothing(sass):
    for key, variants in sass.items():
        plain, ring = _opcodes(variants[False]), _opcodes(variants[True])
        assert ring["LDGDEPBAR"] == 2 and plain["LDGDEPBAR"] == 1, key
        ring_waits = sorted(ins for ins in variants[True] if ins.startswith("DEPBAR"))
        assert ring_waits == ["DEPBAR.LE SB0, 0x0", "DEPBAR.LE SB0, 0x1"], ring_waits
        assert [ins for ins in variants[False] if ins.startswith("DEPBAR")] == ["DEPBAR.LE SB0, 0x0"]
        assert ring["HMMA.16816.F32.BF16"] == plain["HMMA.16816.F32.BF16"] > 0, key
        for op in ("STL", "LDL"):
            assert not any(o.startswith(op) for o in ring), (key, op)
        assert ring["BAR.SYNC.DEFER_BLOCKING"] == plain["BAR.SYNC.DEFER_BLOCKING"], key
