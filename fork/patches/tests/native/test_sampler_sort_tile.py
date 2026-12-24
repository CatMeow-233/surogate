"""Ledger topic T148 (the sampler's full-vocabulary sort keys booked for a tile of columns), runnable without a GPU.

make_sampling_workspace_layout books the sort's two key arrays as I64 [V x columns]: 2 x V x 8 B a column, 484.5 MiB at
V = 248,077 and 128 columns, in every decode round's workspace and in a prompt chunk's. Every column's sort and wide
draw is independent, so SUROGATE_FORK_SERVE_SORT_TILE=T (16, 32 or 64) books T columns and, in calls wider than T,
runs upstream's sampling_sort_launch and sampling_wide_kernel once per tile of T columns
(fork/native/include/surogate_fork/sampler_sort_tile.h and .cuh).

What runs here:

1. fork/native/tests/host/sampler_sort_tile_layout_check.cpp with the real sampling_workspace.h and core/layout.cpp,
   tensor.cpp, dtype.cpp: sort arrays of V x min(columns, T) x 8 B, every other region and the alignment of the row
   stride speculative acceptance replicates unchanged, layouts of at most 16 columns byte for byte upstream's, and
   the switch's accepted and refused values. Needs a C++20 compiler and the CUDA headers (cuda_runtime.h, from
   CUDA_HOME or the scratch toolkit); skipped without them.
2. fork/native/tests/host/sampler_sort_tile_device_check.cpp: upstream's sort kernels, merge passes and wide kernel
   (cut out of sampling_sorted.cuh) and the fork's tile loop (cut out of sampler_sort_tile.cuh), with every
   `<<<...>>>` launch rewritten to a host launcher over 256 fibers (probe_fibers.h). Against upstream's launches over all
   columns: same tokens and token_counts, same keys at every tile's draw, the tiles' launches in column order, no
   write past the booked tile. Mutants of the loop's offsets, its width and its end must make it fail.
3. fork/native/tests/host/sampler_sort_tile_speculative_check.cpp: sampling_workspace_exact_bytes (sampling.cu),
   sampling_workspace_capacity_bytes (wrapper/sampling.cpp) and speculative_accept_greedy_drafts_workspace_capacity_bytes
   (wrapper/speculative_round.cpp) cut out of the sources, run with the switch unset, 16, 32 and 64: the speculative
   row stride is upstream's and covers the untiled layout speculative_round.cu binds for every draft count 0..63 (a
   direct caller of the public op may verify 16 or more columns), while sample()'s capacity stays tiled. Without the
   wrapper's UntiledScope the check fails at 16 or more drafts (a mutant).
4. Pins: the launcher hooks in sampling.cu (the fallback is upstream's two launches, unchanged), the layout hunk, the
   speculative wrapper's scope, and that no registered target verifies more than 16 columns in a speculative round.

GPU behaviour (time of the extra launches, the workspace and KV capacity on a real model) is unverified:
fork/docs/performance.md and fork/card/experiments.toml give the RTX 5090 measurement.
"""

import importlib.util
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
SERVE = REPO / "csrc/src/serve"
KERNEL = SERVE / "ops/kernel"
LAUNCHER = SERVE / "ops/launcher"
WORKSPACE_H = SERVE / "ops/common/sampling_workspace.h"
INCLUDE = REPO / "fork/native/include"
HOST = REPO / "fork/native/tests/host"
FORK_H = INCLUDE / "surogate_fork/sampler_sort_tile.h"
FORK_CUH = INCLUDE / "surogate_fork/sampler_sort_tile.cuh"
DEVICE_CHECK = HOST / "sampler_sort_tile_device_check.cpp"
LAYOUT_CHECK = HOST / "sampler_sort_tile_layout_check.cpp"

_spec = importlib.util.spec_from_file_location("t42_sampler_fp32", Path(__file__).with_name("test_sampler_fp32.py"))
t42 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t42)

LAUNCH = re.compile(r"([\w:]+(?:\([\w:]+\))?)<<<(.*?)>>>\(", re.S)


def host_launches(text: str) -> str:
    """`kernel<<<grid, block, smem, stream>>>(args)` -> `probe_launch(kernel, probe_grid(grid, ...), args)`."""
    rewritten, count = LAUNCH.subn(lambda m: f"probe_launch({m.group(1)}, probe_grid({m.group(2)}), ", text)
    assert count > 0, "no launch to rewrite"
    return rewritten


def extract(fork_cuh: str | None = None) -> str:
    """T42's extract, sample_key, and upstream's sort and wide path; then the fork's tile loop."""
    api_h = SERVE / "api/ops/sampling.h"
    sorted_cuh = KERNEL / "sampling_sorted.cuh"
    api = api_h.read_text(encoding="utf-8")
    workspace = WORKSPACE_H.read_text(encoding="utf-8")
    sorted_text = sorted_cuh.read_text(encoding="utf-8")
    fork = fork_cuh if fork_cuh is not None else FORK_CUH.read_text(encoding="utf-8")

    def d(text: str, path: Path, signature: str, terminator: str = "") -> str:
        return t42.raw_definition(text, path, signature, terminator)

    upstream = [
        "namespace sinfer::ops {",
        d(api, api_h, r"enum SamplePurpose\b", ";"),
        d(api, api_h, r"struct SampleKey\b", ";"),
        d(api, api_h, r"inline SampleKey sample_key\("),
        d(workspace, WORKSPACE_H, r"struct SamplingWorkspace\b", ";"),
        t42.raw_line(sorted_text, sorted_cuh, r"^inline constexpr int kSamplerStagedRows\s*=[^;]*;$"),
        d(sorted_text, sorted_cuh, r"struct SamplingRowAdmission\b", ";"),
        d(sorted_text, sorted_cuh, r"template <class Take>\s*__device__ inline int sampling_stage_rows\("),
        d(sorted_text, sorted_cuh, r"template <class Take, class Body>\s*__device__ inline void sampling_for_each_unit\("),
        d(sorted_text, sorted_cuh, r"static __global__ void sampling_sort_tiles_kernel\("),
        d(sorted_text, sorted_cuh, r"static __global__ void sampling_merge_keys_kernel\("),
        d(sorted_text, sorted_cuh, r"template <class Kernel>\s*inline unsigned int sampling_resident_grid\("),
        host_launches(d(sorted_text, sorted_cuh, r"inline const unsigned long long\* sampling_sort_launch\(")),
        d(sorted_text, sorted_cuh, r"__device__ inline const unsigned long long\* sampling_sort_local\("),
        d(sorted_text, sorted_cuh, r"static __global__ void sampling_wide_kernel\("),
        "}  // namespace sinfer::ops",
    ]
    tile = [
        '#include "surogate_fork/sampler_sort_tile.h"',
        "namespace surogate_fork::sort_tile {",
        host_launches(d(fork, FORK_CUH, r"inline void launch_tiles\(")),
        d(fork, FORK_CUH, r"inline bool launch\("),
        "}  // namespace surogate_fork::sort_tile",
    ]
    return t42.device_extract() + "\n\n".join(upstream + tile) + "\n"


DEVICE_CHECK_NAMES = [
    "reference_sort_is_a_full_sort",
    "tiled_draw_is_upstreams_token",
    "tiled_draw_counts_like_upstream",
    "each_tile_reads_upstreams_sorted_keys",
    "launches_are_the_tiles_in_column_order",
    "no_write_past_the_booked_tile",
    "launch_reads_the_switch",
]

# Broken variants of the tile loop; each must make the device check fail (quick mode).
MUTANTS = {
    "positions_not_advanced": ("positions + first, purpose", "positions, purpose"),
    "output_not_advanced": ("columns, sorted, out + first,", "columns, sorted, out,"),
    "sort_reads_the_first_tiles_configs": ("configs + first, nullptr, nullptr", "configs, nullptr, nullptr"),
    # (the wide kernel's logits argument is read only without sort keys, V <= 1024, which never tiles: not a mutant)
    "sort_reads_the_first_tiles_logits": (
        "view.data                = const_cast<__nv_bfloat16*>(columns);",
        "view.data                = const_cast<__nv_bfloat16*>(base);",
    ),
    "sort_over_the_rest_of_the_batch": ("nullptr, nullptr, 1, width,", "nullptr, nullptr, 1, batch - first,"),
    "last_tile_dropped": ("first < batch; first += tile", "first + tile <= batch; first += tile"),
}


def compiler() -> str:
    found = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if found is None:
        pytest.skip("the T148 host checks need a C++20 compiler (CXX, g++, clang++ or c++)")
    return found


def parse(stdout: str) -> dict[str, str]:
    outcomes: dict[str, str] = {}
    for line in stdout.splitlines():
        kind, _, rest = line.partition(" ")
        name, _, detail = rest.partition(" ")
        if kind in ("PASS", "FAIL"):
            outcomes[name] = "" if kind == "PASS" else (detail or "failed")
    assert stdout.rstrip().endswith(f"DONE {sum(1 for v in outcomes.values() if not v)}/{len(outcomes)}"), stdout[-3000:]
    return outcomes


def run_device_check(build: Path, mutant: str | None = None, args: tuple[str, ...] = ()) -> tuple[dict[str, str], str]:
    fork = FORK_CUH.read_text(encoding="utf-8")
    if mutant is not None:
        old, new = MUTANTS[mutant]
        assert fork.count(old) == 1, f"mutant text {old!r} occurs {fork.count(old)} times in {FORK_CUH.name}"
        fork = fork.replace(old, new)
    (build / "sampler_sort_tile_device_extract.inc").write_text(extract(fork), encoding="utf-8")
    binary = build / "sampler_sort_tile_device_check"
    cmd = [compiler(), "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", f"-I{build}", f"-I{HOST}",
           f"-I{INCLUDE}", str(DEVICE_CHECK), "-o", str(binary)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0 and "<barrier>" in result.stderr:
        pytest.skip("the T148 device-code check needs a C++20 standard library with <barrier>")
    assert result.returncode == 0, f"compiling the device-code check failed:\n{result.stderr[-4000:]}"
    env = {k: v for k, v in os.environ.items() if k != "SUROGATE_FORK_SERVE_SORT_TILE"}
    result = subprocess.run([str(binary), *args], capture_output=True, text=True, timeout=1500, env=env)
    return parse(result.stdout), result.stdout + result.stderr


# The full check covers Qwen's and the 27B's vocabularies: about 25 s to build and run on an idle 4-vCPU host, more on a
# busy one, so the tests that build and run it carry their own limit instead of fork/dev's.
DEVICE_CHECK_TIMEOUT = pytest.mark.timeout(1800)


@pytest.fixture(scope="module")
def device_checks(tmp_path_factory) -> tuple[dict[str, str], str]:
    return run_device_check(tmp_path_factory.mktemp("t148-device"))


@DEVICE_CHECK_TIMEOUT
def test_the_device_check_runs_exactly_the_listed_checks(device_checks):
    assert list(device_checks[0]) == DEVICE_CHECK_NAMES


@DEVICE_CHECK_TIMEOUT
@pytest.mark.parametrize("name", DEVICE_CHECK_NAMES)
def test_device_check(device_checks, name):
    assert device_checks[0][name] == "", device_checks[0][name]


@DEVICE_CHECK_TIMEOUT
def test_the_switch_prints_one_line(device_checks):
    lines = [line for line in device_checks[1].splitlines() if line.startswith("[fork T148]")]
    assert lines == [
        "[fork T148] SUROGATE_FORK_SERVE_SORT_TILE=16: sampler sort keys booked for 16 columns; wider calls sort in "
        "tiles of 16 columns"
    ]


@DEVICE_CHECK_TIMEOUT
@pytest.mark.parametrize("mutant", list(MUTANTS))
def test_the_device_check_catches_a_broken_loop(tmp_path, mutant):
    outcomes, stdout = run_device_check(tmp_path, mutant, ("quick",))
    assert any(outcomes.values()), f"mutant {mutant} passed every device check:\n{stdout[-3000:]}"


# ============================================================================================ layout
def cuda_include() -> Path | None:
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if root and (Path(root) / "include/cuda_runtime.h").exists():
            return Path(root) / "include"
    return None


def test_the_layout_books_the_tile(tmp_path):
    include = cuda_include()
    if include is None:
        pytest.skip("the T148 layout check needs cuda_runtime.h (set CUDA_HOME)")
    binary = tmp_path / "sampler_sort_tile_layout_check"
    core = SERVE / "core"
    cmd = [compiler(), "-std=c++20", "-O1", f"-I{SERVE}", f"-I{INCLUDE}", "-isystem", str(include), str(LAYOUT_CHECK),
           str(core / "layout.cpp"), str(core / "tensor.cpp"), str(core / "dtype.cpp"), "-o", str(binary)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, f"compiling the layout check failed:\n{result.stderr[-4000:]}"
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=300)
    outcomes = parse(result.stdout)
    assert list(outcomes) == [
        "layout_books_the_tile_and_keeps_the_rest",
        "speculative_widths_keep_upstreams_layout",
        "switch_values",
    ]
    assert all(v == "" for v in outcomes.values()), outcomes
    assert "MEASURED layout V=248077 columns=128 T=16 upstream=518425856 tiled=73872128 saved_mib=424.0" in result.stdout


# ============================================================================================ speculative stride
SAMPLING_CU = LAUNCHER / "sampling.cu"
SAMPLING_CPP = SERVE / "ops/wrapper/sampling.cpp"
SPECULATIVE_CPP = SERVE / "ops/wrapper/speculative_round.cpp"
SPECULATIVE_CHECK = HOST / "sampler_sort_tile_speculative_check.cpp"
SCOPE_LINE = "    const surogate_fork::sort_tile::UntiledScope untiled;\n"


def speculative_extract(speculative_cpp: str | None = None) -> str:
    """The three capacity definitions, verbatim from the sources (the speculative one optionally replaced)."""
    cu = SAMPLING_CU.read_text(encoding="utf-8")
    cpp = SAMPLING_CPP.read_text(encoding="utf-8")
    spec = speculative_cpp if speculative_cpp is not None else SPECULATIVE_CPP.read_text(encoding="utf-8")
    d = t42.raw_definition
    return "\n\n".join([
        "namespace sinfer::ops::detail {",
        d(cu, SAMPLING_CU, r"std::size_t sampling_workspace_exact_bytes\("),
        "}  // namespace sinfer::ops::detail",
        "namespace sinfer::ops {",
        d(cpp, SAMPLING_CPP, r"std::size_t sampling_workspace_capacity_bytes\("),
        d(spec, SPECULATIVE_CPP, r"std::size_t speculative_accept_greedy_drafts_workspace_capacity_bytes\("),
        "}  // namespace sinfer::ops",
    ]) + "\n"


def build_speculative_check(build: Path, speculative_cpp: str | None = None) -> Path:
    include = cuda_include()
    if include is None:
        pytest.skip("the T148 speculative check needs cuda_runtime.h (set CUDA_HOME)")
    (build / "sampler_sort_tile_speculative_extract.inc").write_text(speculative_extract(speculative_cpp), "utf-8")
    binary = build / "sampler_sort_tile_speculative_check"
    core = SERVE / "core"
    cmd = [compiler(), "-std=c++20", "-O1", f"-I{build}", f"-I{SERVE}", f"-I{INCLUDE}", "-isystem", str(include),
           str(SPECULATIVE_CHECK), str(core / "layout.cpp"), str(core / "tensor.cpp"), str(core / "dtype.cpp"),
           "-o", str(binary)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, f"compiling the speculative check failed:\n{result.stderr[-4000:]}"
    return binary


def run_speculative_check(binary: Path, tile: str | None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if k not in ("SUROGATE_FORK_SERVE_SORT_TILE", "SUROGATE_SERVE_SAMPLER_BOUNDED", "SUROGATE_SERVE_SAMPLER_SPLIT_ROW")}
    if tile is not None:
        env["SUROGATE_FORK_SERVE_SORT_TILE"] = tile
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=300, env=env)
    assert f"TILE {tile or 0}" in result.stdout, result.stdout + result.stderr
    return parse(result.stdout)


@pytest.fixture(scope="module")
def speculative_binary(tmp_path_factory) -> Path:
    return build_speculative_check(tmp_path_factory.mktemp("t148-speculative"))


@pytest.mark.parametrize("tile", [None, "16", "32", "64"])
def test_the_speculative_stride_is_upstreams(speculative_binary, tile):
    outcomes = run_speculative_check(speculative_binary, tile)
    assert list(outcomes) == ["speculative_stride_covers_the_bound_layout", "sample_path_stays_tiled",
                              "no_scope_left_open"]
    assert all(v == "" for v in outcomes.values()), outcomes


def test_the_speculative_check_catches_a_tiled_stride(tmp_path):
    spec = SPECULATIVE_CPP.read_text(encoding="utf-8")
    assert spec.count(SCOPE_LINE) == 1
    binary = build_speculative_check(tmp_path, spec.replace(SCOPE_LINE, ""))
    assert run_speculative_check(binary, None)["speculative_stride_covers_the_bound_layout"] == ""
    failure = run_speculative_check(binary, "16")["speculative_stride_covers_the_bound_layout"]
    # The first failing case is the first vocabulary with sort keys at 16 drafts (17 columns).
    assert failure.startswith("V=1500 k=16 "), failure


# ============================================================================================ pins
def test_the_launcher_hooks():
    raw = (LAUNCHER / "sampling.cu").read_text(encoding="utf-8")
    assert '#include "surogate_fork/sampler_sort_tile.cuh" // fork ledger T148' in raw
    text = t42.collapse(t42.strip_comments(raw))
    assert (
        "return make_sampling_workspace_layout(token_domain, columns, "
        "surogate_fork::sort_tile::sort_columns(columns)).bytes +" in text
    )
    assert (
        "const SamplingWorkspaceLayout layout = make_sampling_workspace_layout( token_domain, batch, "
        "surogate_fork::sort_tile::sort_columns(batch));" in text
    )
    # The hook takes T127's configs and, when it declines, upstream's two launches run as they were. The device check's
    # reference is these two launches.
    fallback = (
        "if (!surogate_fork::sort_tile::launch(logits, static_cast<int32_t*>(out.data), token_domain, wide_configs, "
        "positions, purpose, batch, scratch, stream)) { "
        "const auto* sorted = sampling_sort_launch(logits, token_domain, wide_configs, nullptr, nullptr, 1, batch, "
        "scratch, static_cast<size_t>(token_domain) * sizeof(unsigned long long), stream); "
        "surogate_fork::sampler::select(sampling_wide_kernel)<<<batch, kSamplerBlock, 0, stream>>>( "
        "static_cast<const __nv_bfloat16*>(logits.data), sorted, static_cast<int32_t*>(out.data), wide_configs, "
        "positions, purpose, token_domain, physical_rows); CUDA_CHECK(cudaGetLastError()); } "
        "surogate_fork::bounded::commit("
    )
    assert fallback in text
    assert text.index("surogate_fork::bounded::prepare(") < text.index(fallback)


def test_the_layout_hunk():
    text = t42.collapse(WORKSPACE_H.read_text(encoding="utf-8"))
    assert "std::int32_t columns, std::int32_t sort_columns = 0) { // fork ledger T148" in text
    assert (
        "const std::int32_t sorted = sort_columns > 0 && sort_columns < columns ? sort_columns : columns; "
        "// fork ledger T148" in text
    )
    assert text.count("{token_domain, sorted}, 256") == 2
    # Speculative acceptance builds its replicated layout with every column sorted.
    spec = t42.collapse((LAUNCHER / "speculative_round.cu").read_text(encoding="utf-8"))
    assert "make_sampling_workspace_layout(token_domain, cols);" in spec
    # ... and its capacity books that stride untiled (the speculative check above runs this definition).
    wrapper = SPECULATIVE_CPP.read_text(encoding="utf-8")
    assert '#include "surogate_fork/sampler_sort_tile.h" // fork ledger T148' in wrapper
    scope = wrapper.index(SCOPE_LINE)
    assert wrapper.index("sampling_workspace_capacity_bytes(token_domain, min_drafts + 1", scope) > scope


def test_no_speculative_round_verifies_more_than_the_minimum_tile():
    tile = re.search(r"kMinimumTile = (\d+);", FORK_H.read_text(encoding="utf-8"))
    assert tile and int(tile.group(1)) == 16
    widths = {}
    for config in sorted((SERVE / "targets").glob("*/impl/config.h")):
        for name, value in re.findall(r"kMaximum(Mtp|DFlash)DraftTokens\s*=\s*(\d+)\s*;", config.read_text("utf-8")):
            widths[f"{config.parent.parent.name}:{name}"] = int(value) + 1
    assert widths, "no target declares its draft limits"
    assert max(widths.values()) <= int(tile.group(1)), widths
    # Lookup drafts (T78) verify through the same speculative path, at most kMaxDrafts a row.
    lookup = re.search(r"kMaxDrafts = (\d+);", (INCLUDE / "surogate_fork/lookup_draft.h").read_text(encoding="utf-8"))
    assert lookup and int(lookup.group(1)) + 1 <= int(tile.group(1))
    parse_values = re.findall(r'if \(text == "(\d+)"\) \{ return \d+; \}', FORK_H.read_text(encoding="utf-8"))
    assert parse_values == ["16", "32", "64"]


def _extra_launches_per_round(columns, tile, vocab):
    """Extra sort, merge and wide launches of one tiled sampling call over upstream's single call.

    Counted the way sampling_sort_launch issues them: one sort, one merge per doubling of the run from
    kSamplerSortTile while it is below the domain, one wide kernel; one such set per tile instead of one per call.
    """
    header = WORKSPACE_H.read_text(encoding="utf-8")
    items = int(re.search(r"kSamplerSortItems\s*=\s*(\d+);", header).group(1))
    assert re.search(r"kSamplerSortTile\s*=\s*256\s*\*\s*kSamplerSortItems;", header)
    source = (KERNEL / "sampling_sorted.cuh").read_text(encoding="utf-8")
    assert "for (int64_t run = kSamplerSortTile; run < domain; run *= 2)" in source
    merges, run = 0, 256 * items
    while run < vocab:
        merges, run = merges + 1, run * 2
    tiles = -(-columns // tile)
    return (tiles - 1) * (2 + merges), merges


def test_the_card_launch_estimate_uses_the_round_width():
    # Ordinary rounds pick the graph of exactly lanes.size() columns, so a closed loop of U users never samples
    # more than min(U, lanes) columns: the card's 100-user experiments may not quote the 128-column figure.
    program = (SERVE / "family/impl/runtime/program_impl.h").read_text(encoding="utf-8")
    assert "return profile.batch_size == batch_size &&" in program
    assert re.search(r"select_graph_profile\(graphs, static_cast<std::uint32_t>\(lanes\.size\(\)\)", program)
    tomllib = pytest.importorskip("tomllib")
    card = tomllib.loads((REPO / "fork/card/experiments.toml").read_text(encoding="utf-8"))
    found = 0
    for experiment in card["experiment"]:
        if not experiment["id"].startswith("T148-s27b-"):
            continue
        found += 1
        columns = min(int(experiment["vars"]["users"]), int(experiment["vars"]["lanes"]))
        tile = int(experiment["b"]["env"]["SUROGATE_FORK_SERVE_SORT_TILE"])
        extra, merges = _extra_launches_per_round(columns, tile, 248_077)
        assert merges == 8
        assert f"最多 {-(-columns // tile)} 个 tile" in experiment["pass"], experiment["id"]
        assert f"每轮最多多 {extra} 次空启动" in experiment["pass"], experiment["id"]
        # 2-5 us a launch.
        assert f"约 {extra * 2 / 1000:.2f}–{extra * 5 / 1000:.2f} ms" in experiment["pass"], experiment["id"]
    assert found == 2
    doc = (REPO / "fork/docs/performance.md").read_text(encoding="utf-8")
    assert _extra_launches_per_round(128, 16, 248_077)[0] == 70
    assert "每次采样调用 80 次启动，上游 10 次，多 70 次" in doc
    assert _extra_launches_per_round(100, 16, 248_077)[0] == 60
    assert "即最多多 60 次（V = 248,077），约 0.12–0.30 ms" in doc
    assert _extra_launches_per_round(128, 16, 128_256)[1] == 7


def test_the_wide_cost_is_given_per_model():
    # Wide-kernel serialization: ceil(B / T) row latencies instead of one. Llama-3 8B's 0.67 ms row (T42's estimate)
    # gives about 4.7 ms more at B = 128, T = 16; the 27B's vocabulary about doubles the row (about 9 ms), which is
    # 9/55 to 9/40 of a 40-55 ms 27B round. The 27B's share may not be quoted from Llama's 4.7 ms.
    row, tiles = 0.67, 128 // 16
    assert round((tiles - 1) * row, 1) == 4.7
    low, high = 9 / 55, 9 / 40
    assert (int(low * 100), -int(-high * 100 // 1)) == (16, 23)  # 16.4% and 22.5%, rounded outward
    doc = (REPO / "fork/docs/performance.md").read_text(encoding="utf-8")
    assert "多约 9 ms，相对 27B 128 lane 一轮约 40–55 ms 约慢 16–23%" in doc
    assert "9–17%" not in doc
    ledger = (REPO / "fork/patches/ledger.toml").read_text(encoding="utf-8")
    assert "the 27B, V = 248,077, about +9 ms, about 16-23% of a 40-55 ms round" in ledger
    assert "9-17%" not in ledger
