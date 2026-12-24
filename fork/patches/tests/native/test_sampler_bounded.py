"""Ledger topic T127 (bounded top-128 sampling with a certificate for the wide rows), runnable without a GPU.

sample_batch_launch sorts the whole vocabulary of every "filtered wide" row (top_k > 20, or top_p < 1 with top_k unset:
Gemma's and Llama's defaults) and merges it log2(V / 1024) times before sampling_wide_kernel reads a prefix of at most
the support. SUROGATE_SERVE_SAMPLER_BOUNDED=1 (fork/native/include/surogate_fork/sampler_bounded.h and .cuh) finds the
row's 128 largest keys from a threshold on the 256-token group maxima, and draws with upstream's own sampling_sorted
(or T42's sampling_sorted_fp32) on those 128 entries when the support provably lies inside them; other rows stay on the
sort, whose configs mark the served rows as done.

What runs here:

1. fork/native/tests/host/sampler_bounded_device_check.cpp: the fork's device bodies as they stand in the header and
   upstream's sampling_sorted / T42's sampling_sorted_fp32 (cut out of the sources below) as 256 fibers. Every
   certified draw must be upstream's token over the full sort; rows the route must serve are served, rows it must leave
   are left; nucleus targets placed 1e-12 .. 1e-3 of the total from a cumulative step draw upstream's token or fall
   back; crafted rows for top_k in (128, count) with top_p < 1 and for a token at the lower rounding of the min_p
   floor must stay on the sort. Mutants of the threshold, the prefix route, the margin, the survivor tail, the
   top_k-below-count fallback and the two floor guards must make it fail.
2. Source pins: the launcher hooks, the switch name, and a digest of the upstream functions whose semantics the route
   reproduces (sampling_sorted, sampling_filtered_wide, sampling_sort_tiles_kernel's key, sampling_wide_kernel).

GPU behaviour (speed, the share of rows certified on real traffic, the cub-free kernels on the card) is unverified:
fork/docs/performance.md and fork/card/experiments.toml give the RTX 5090 measurement.
"""

import hashlib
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
INCLUDE = REPO / "fork/native/include"
HOST = REPO / "fork/native/tests/host"
FORK_H = INCLUDE / "surogate_fork/sampler_bounded.h"
FORK_CUH = INCLUDE / "surogate_fork/sampler_bounded.cuh"
DEVICE_CHECK = HOST / "sampler_bounded_device_check.cpp"

_spec = importlib.util.spec_from_file_location("t42_sampler_fp32", Path(__file__).with_name("test_sampler_fp32.py"))
t42 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t42)


def extract() -> str:
    """T42's extract (upstream helpers, sampling_sorted, T42's sampling_sorted_fp32) plus sample_key."""
    api_h = SERVE / "api/ops/sampling.h"
    text = api_h.read_text(encoding="utf-8")
    extra = [
        "namespace sinfer::ops {",
        t42.raw_definition(text, api_h, r"enum SamplePurpose\b", ";"),
        t42.raw_definition(text, api_h, r"struct SampleKey\b", ";"),
        t42.raw_definition(text, api_h, r"inline SampleKey sample_key\("),
        "}  // namespace sinfer::ops",
    ]
    return t42.device_extract() + "\n\n".join(extra) + "\n"


DEVICE_CHECK_NAMES = [
    "sort_desc_matches_std_sort",
    "survivors_hold_the_top_128",
    "prefix_route_draws_upstreams_token_fp64_route",
    "nucleus_route_draws_upstreams_token_fp64_route",
    "fallback_rows_stay_on_the_sort_fp64_route",
    "nucleus_target_near_a_step_draws_upstreams_token_or_falls_back_fp64_route",
    "prefix_route_draws_upstreams_token_fp32_route",
    "nucleus_route_draws_upstreams_token_fp32_route",
    "fallback_rows_stay_on_the_sort_fp32_route",
    "nucleus_target_near_a_step_draws_upstreams_token_or_falls_back_fp32_route",
    "edges_of_the_supported_domain",
]

# Broken variants of the fork's header; each must make the device check fail (quick mode).
MUTANTS = {
    # a threshold one group maximum too high can drop the 128th key
    "threshold_too_high": (FORK_CUH, "state.threshold = buffer[kTop - 1];", "state.threshold = buffer[kTop - 3];"),
    # a top_k above 128 read off the first 128 entries
    "prefix_route_past_128": (FORK_H, "if (top_k > 0 && top_k <= kTop) {", "if (top_k > 0 && top_k <= 2 * kTop) {"),
    # no rounding margin: a target within the FP32 tail error of a step is certified on the wrong side
    "no_margin": (
        FORK_H,
        "const double e_c = kOrderRel * t;\n    const double e_t = e_c + (fp64_route ? kTailRel * tail : 0.0);",
        "const double e_c = 0.0;\n    const double e_t = 0.0;",
    ),
    # the survivors past the first 128 left out of the total
    "survivor_tail_dropped": (FORK_CUH, "tail += s.sum[0];", "tail += 0.0 * s.sum[0];"),
    # a nucleus over every token above the floor when top_k (> 128) cuts the row: upstream's total is the top_k's
    "top_k_below_count_served": (
        FORK_H, "if (top_k > 0 && top_k < count) {", "if (false && top_k > 0 && top_k < count) {"
    ),
    # a count that depends on the rounding of the min_p floor taken at face value
    "floor_ambiguity_ignored": (
        FORK_H, "if (floors_differ && ambiguous > 0) {", "if (false && floors_differ && ambiguous > 0) {"
    ),
    # tokens counted from the lower rounding of the floor, so no token is ever ambiguous
    "count_at_the_lower_floor": (
        FORK_CUH,
        "            if (x >= state.floor_hi) {\n                ++count;",
        "            if (x >= state.floor_lo) {\n                ++count;",
    ),
}


def compiler() -> str:
    found = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if found is None:
        pytest.skip("the T127 device-code check needs a C++20 compiler (CXX, g++, clang++ or c++)")
    return found


def run_check(build: Path, mutant: str | None = None, args: tuple[str, ...] = ()) -> tuple[dict[str, str], str]:
    include = INCLUDE
    if mutant is not None:
        path, old, new = MUTANTS[mutant]
        text = path.read_text(encoding="utf-8")
        assert text.count(old) == 1, f"mutant text {old!r} occurs {text.count(old)} times in {path.name}"
        include = build / "include"
        shutil.copytree(INCLUDE, include)
        (include / "surogate_fork" / path.name).write_text(text.replace(old, new), encoding="utf-8")
    (build / "sampler_bounded_device_extract.inc").write_text(extract(), encoding="utf-8")
    binary = build / "sampler_bounded_device_check"
    cmd = [compiler(), "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", f"-I{build}", f"-I{HOST}",
           f"-I{include}", str(DEVICE_CHECK), "-o", str(binary)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0 and "<barrier>" in result.stderr:
        pytest.skip("the T127 device-code check needs a C++20 standard library with <barrier>")
    assert result.returncode == 0, f"compiling the device-code check failed:\n{result.stderr[-4000:]}"
    result = subprocess.run([str(binary), *args], capture_output=True, text=True, timeout=1200)
    outcomes: dict[str, str] = {}
    for line in result.stdout.splitlines():
        kind, _, rest = line.partition(" ")
        name, _, detail = rest.partition(" ")
        if kind in ("PASS", "FAIL"):
            outcomes[name] = "" if kind == "PASS" else (detail or "failed")
    assert result.stdout.rstrip().endswith(f"DONE {sum(1 for v in outcomes.values() if not v)}/{len(outcomes)}"), (
        result.stdout[-4000:],
        result.stderr[-4000:],
    )
    return outcomes, result.stdout


# The full device check can run for minutes on a busy host (one thread, 256 fibers), longer than fork/dev's limit per test
# (FORK_TEST_TIMEOUT, default 120 s, which counts the module fixture's setup in the first test that needs it): the
# tests that build and run it carry their own limit (pytest-timeout's marker wins over --timeout).
DEVICE_CHECK_TIMEOUT = pytest.mark.timeout(1800)


@pytest.fixture(scope="module")
def device_checks(tmp_path_factory) -> dict[str, str]:
    outcomes, _ = run_check(tmp_path_factory.mktemp("t127-device"))
    return outcomes


@DEVICE_CHECK_TIMEOUT
def test_the_device_check_runs_exactly_the_listed_checks(device_checks):
    assert list(device_checks) == DEVICE_CHECK_NAMES


@DEVICE_CHECK_TIMEOUT
@pytest.mark.parametrize("name", DEVICE_CHECK_NAMES)
def test_device_check(device_checks, name):
    assert device_checks[name] == "", device_checks[name]


@DEVICE_CHECK_TIMEOUT
@pytest.mark.parametrize("mutant", list(MUTANTS))
def test_the_device_check_catches_a_broken_route(tmp_path, mutant):
    outcomes, stdout = run_check(tmp_path, mutant, ("quick",))
    assert any(outcomes.values()), f"mutant {mutant} passed every device check:\n{stdout[-3000:]}"


# ============================================================================================ launcher and switch
def test_the_launcher_hooks():
    raw = (LAUNCHER / "sampling.cu").read_text(encoding="utf-8")
    assert '#include "surogate_fork/sampler_bounded.cuh" // ledger T127' in raw
    text = t42.collapse(t42.strip_comments(raw))
    assert "surogate_fork::bounded::workspace_bytes(token_domain, columns, sizeof(SamplingConfig))" in text
    # prepare() before the sort, its configs into the sort and the wide kernel, commit() right after the wide kernel
    order = [
        "const SamplingConfig* wide_configs = surogate_fork::bounded::prepare(",
        "sampling_sort_launch(logits, token_domain, wide_configs, nullptr, nullptr,",
        "surogate_fork::sampler::select(sampling_wide_kernel)<<<batch, kSamplerBlock, 0, stream>>>(",
        "static_cast<int32_t*>(out.data), wide_configs, positions, purpose, token_domain, physical_rows);",
        "surogate_fork::bounded::commit(",
        "sampling_full_vocab_kernel<<<",
    ]
    positions = [text.find(piece) for piece in order]
    assert all(p >= 0 for p in positions), list(zip(order, positions))
    assert positions == sorted(positions)
    # every other launch keeps the caller's configs; T148's tile loop (in place of the sort and the wide kernel when
    # it is on) takes the same wide_configs
    assert text.count("wide_configs") == 4
    assert "surogate_fork::sort_tile::launch(logits, static_cast<int32_t*>(out.data), token_domain, wide_configs," in text


def test_the_switch_is_read_once_and_only_1_enables_it():
    header = t42.collapse(FORK_H.read_text(encoding="utf-8"))
    assert 'std::getenv("SUROGATE_SERVE_SAMPLER_BOUNDED")' in header
    assert 'return text != nullptr && std::strcmp(text, "1") == 0;' in header
    assert "return enabled() ? layout(domain, columns, config_bytes).bytes : 0;" in header
    cuh = t42.collapse(FORK_CUH.read_text(encoding="utf-8"))
    assert "if (!enabled() || !domain_supported(domain) || batch <= 0) { return configs; }" in cuh
    assert "if (!enabled() || !domain_supported(domain) || batch <= 0) { return; }" in cuh


def test_the_route_uses_upstreams_draw_functions():
    cuh = t42.collapse(FORK_CUH.read_text(encoding="utf-8"))
    assert "result = sampling_sorted(s.keys, kTop, s.draw, key.position, key.purpose, s.sorted);" in cuh
    assert (
        "result = surogate_fork::sampler::sampling_sorted_fp32(s.keys, kTop, s.draw, key.position, key.purpose, "
        "s.sorted);" in cuh
    )
    # the masked copy is what makes the sort and sampling_wide_kernel skip a served row
    assert "v.configs[row].temperature = 0.0f;" in cuh
    # the key expression is the sort's
    tiles = t42.collapse((KERNEL / "sampling_sorted.cuh").read_text(encoding="utf-8"))
    assert "items[i] = isfinite(x) ? sampling_sort_key(x, v) : 0;" in tiles
    assert "return isfinite(x) ? sampling_sort_key(x, v) : 0ULL;" in cuh


# The upstream functions whose semantics the bounded route reproduces, at the upstream commit it was written against.
# On a mismatch compare `git diff 282f9901 HEAD -- csrc/src/serve/ops/kernel/`, carry the change into
# surogate_fork/sampler_bounded.{h,cuh} (and its device check), then record the new digest (fork/docs/sync.md, T127).
PINNED_SHA256 = {
    ("sampling_sorted.cuh", r"__device__ inline ExactSample sampling_sorted\("): (
        "9fa49cedb299d3bdc4897e87bc10dffd4b5f6e3644c960f5f60e25421ea4b923"
    ),
    ("sampling_sorted.cuh", r"__device__ inline bool sampling_filtered_wide\("): (
        "760ee2dfc5b0e12c4fa4916de3fee0ed3c4a39b98d039ac00bf8c5b8b70c7127"
    ),
    ("sampling_sorted.cuh", r"static __global__ void sampling_sort_tiles_kernel\("): (
        "73fcb930643f950cdea71cd78bb1f2d00aaf901452ff4505b191f4c747a3ef6c"
    ),
    ("sampling_sorted.cuh", r"static __global__ void sampling_wide_kernel\("): (
        "dec88387207198fa38115c3ed4a86ef2add29b723f8cf4286370a3c8c47556b3"
    ),
    ("sampling_exact.cuh", r"__device__ inline bool sampling_wide\("): (
        "ef95e102a95cef107215f06d00b0ec119984aac5e9a65892b7ad84ccd45ce377"
    ),
}


def _digest(file: str, signature: str) -> str:
    return hashlib.sha256(t42.definition(KERNEL / file, signature).encode()).hexdigest()


@pytest.mark.parametrize("file,signature", list(PINNED_SHA256))
def test_the_upstream_functions_the_route_reproduces_are_unchanged(file, signature):
    expected = PINNED_SHA256[(file, signature)]
    assert _digest(file, signature) == expected, (
        f"upstream changed {file}: {signature}; see the comment above PINNED_SHA256"
    )


def test_the_sampled_output_diff_captures_one_request_at_a_time():
    """Without --batch-invariant the batch composition changes low logit bits; at concurrency > 1 that composition
    follows HTTP timing, so an exact log-probability diff would refute a bit-identical switch on noise."""
    import tomllib

    catalog = tomllib.loads((REPO / "fork/card/experiments.toml").read_text(encoding="utf-8"))
    workload = catalog["workload"]["serve-sampled"]
    capture = workload["capture"][0]
    concurrency = capture[capture.index("--concurrency") + 1]
    batch_invariant = "--batch-invariant" in workload["server"]
    resolved = workload["vars"].get(concurrency.strip("{}"), concurrency)
    assert batch_invariant or resolved == "1", resolved
    for experiment in catalog["experiment"]:
        if experiment.get("workload") == "serve-sampled":
            overridden = experiment.get("vars", {}).get(concurrency.strip("{}"))
            invariant = batch_invariant or "--batch-invariant" in experiment.get("args", [])
            assert invariant or overridden in (None, "1"), experiment["id"]
    tool = (REPO / "fork/patches/bench/serve_sampled_diff.py").read_text(encoding="utf-8")
    assert 'r.add_argument("--concurrency", type=int, default=1)' in tool
