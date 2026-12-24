"""Ledger topic T128 (split-row full-vocabulary sampler, roadmap serve R22 phase 1), runnable without a GPU.

Upstream's sampling_full_vocab_kernel draws an untruncated row (temperature > 0, top_k unset, top_p >= 1) by Gumbel-max
over the whole vocabulary with one CTA of 256 threads per row. SUROGATE_SERVE_SAMPLER_SPLIT_ROW=1
(fork/native/include/surogate_fork/sampler_split_row.h and .cuh) splits each row into chunks of 2,048 to 16,384 tokens,
one resident-grid unit each, with upstream's per-token expressions, and lets the row's last unit reduce the chunk
winners, so the token is the same.

What runs here:

1. fork/native/tests/host/sampler_split_row_device_check.cpp: the fork's max_unit and draw_unit as they stand in the
   header, unit by unit in a shuffled order, as 256 fibers, against upstream's sampling_full_vocab_kernel itself
   (cut out of csrc/src/serve/ops/kernel/sampling.cuh below, __shared__ arrays as function statics): the same token and
   the same token_counts on Gaussian, tied, flat, non-finite, all -inf, grammar-masked, biased and penalised rows, with
   and without min_p, at 4,096 to 262,144 tokens, every chunk size, with the 16-byte load path and without it. Mutants
   of the reduction and the floor must make it fail.
2. Source pins: the per-token body is upstream's, the launcher hook, the switch name, a digest of upstream's kernel.

GPU behaviour (speed; the compiled per-token loop, whose instruction mix fork/docs/performance.md records from the
sm_120a build) is unverified here: fork/card/experiments.toml gives the RTX 5090 measurement.
"""

import hashlib
import importlib.util
import os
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
FORK_H = INCLUDE / "surogate_fork/sampler_split_row.h"
FORK_CUH = INCLUDE / "surogate_fork/sampler_split_row.cuh"
DEVICE_CHECK = HOST / "sampler_split_row_device_check.cpp"

_spec = importlib.util.spec_from_file_location("t42_sampler_fp32", Path(__file__).with_name("test_sampler_fp32.py"))
t42 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t42)


def extract() -> str:
    """Upstream's helpers (T42's extract) plus sample_key, sampling_better and sampling_full_vocab_kernel."""
    api_h = SERVE / "api/ops/sampling.h"
    device_cuh = KERNEL / "sampling_device.cuh"
    sampling_cuh = KERNEL / "sampling.cuh"
    api = api_h.read_text(encoding="utf-8")
    device = device_cuh.read_text(encoding="utf-8")
    sampling = sampling_cuh.read_text(encoding="utf-8")
    parts = [
        "namespace sinfer::ops {",
        t42.raw_definition(api, api_h, r"enum SamplePurpose\b", ";"),
        t42.raw_definition(api, api_h, r"struct SampleKey\b", ";"),
        t42.raw_definition(api, api_h, r"inline SampleKey sample_key\("),
        t42.raw_definition(device, device_cuh, r"__device__ __forceinline__ bool sampling_better\("),
        t42.raw_definition(sampling, sampling_cuh, r"void sampling_full_vocab_kernel\("),
        "}  // namespace sinfer::ops",
    ]
    return t42.device_extract() + "\n\n".join(parts) + "\n"


DEVICE_CHECK_NAMES = [
    "chunk_rule_stays_in_the_layout",
    "split_row_draws_upstreams_token",
    "split_row_counts_like_upstream",
    "split_row_takes_exactly_the_untruncated_rows",
]

MUTANTS = {
    # the row's first chunk left out of the final reduction (an all -inf row draws token 0, which lies there)
    "reduce_skips_the_first_chunk": (
        FORK_CUH,
        "for (int c = tid; c < v.chunks; c += kBlock) {",
        "for (int c = tid + 1; c < v.chunks; c += kBlock) {",
    ),
    # the floor from the first chunk's maximum only
    "floor_from_one_chunk": (FORK_CUH, "for (int c = 0; c < v.chunks; ++c) {", "for (int c = 0; c < 1; ++c) {"),
    # the vector path skipping the last token of each load
    "vector_path_short": (FORK_CUH, "for (int i = 0; i < kVector; ++i) {", "for (int i = 0; i + 1 < kVector; ++i) {"),
}


def compiler() -> str:
    found = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if found is None:
        pytest.skip("the T128 device-code check needs a C++20 compiler (CXX, g++, clang++ or c++)")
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
    (build / "sampler_split_row_device_extract.inc").write_text(extract(), encoding="utf-8")
    binary = build / "sampler_split_row_device_check"
    cmd = [compiler(), "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", f"-I{build}", f"-I{HOST}",
           f"-I{include}", str(DEVICE_CHECK), "-o", str(binary)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0 and "<barrier>" in result.stderr:
        pytest.skip("the T128 device-code check needs a C++20 standard library with <barrier>")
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
    outcomes, _ = run_check(tmp_path_factory.mktemp("t128-device"))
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
def test_the_device_check_catches_a_broken_split(tmp_path, mutant):
    outcomes, stdout = run_check(tmp_path, mutant, ("quick",))
    assert any(outcomes.values()), f"mutant {mutant} passed every device check:\n{stdout[-3000:]}"


def test_the_per_token_body_is_upstreams():
    upstream = t42.definition(KERNEL / "sampling.cuh", r"void sampling_full_vocab_kernel\(")
    fork = t42.definition(FORK_CUH, r"__device__ __forceinline__ void draw_token\(")
    for piece in (
        "const float x = sampling_adjusted_logit(__bfloat162float(logits[base + v]), v, cfg) * inv_temp;",
        "if (x < floor_value) { continue; }",
        "const float z = x + sampling_gumbel(cfg.seed, position, key.purpose, static_cast<unsigned>(v));",
        "if (sampling_better(z, v, best, best_v)) { best = z; best_v = v; }",
        "const float inv_temp = 1.0f / cfg.temperature;",
        "floor_value = red_val[0] + __logf(cfg.min_p);",
        "const int picked = red_idx[0] == INT_MAX ? 0 : red_idx[0];",
        "if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }",
    ):
        assert piece in upstream, f"upstream's kernel changed: {piece!r}"
    for piece in (
        "const float x = sampling_adjusted_logit(raw, v, cfg) * inv_temp;",
        "if (x < floor_value) { return; }",
        "const float z = x + sampling_gumbel(cfg.seed, position, purpose, static_cast<unsigned>(v));",
        "if (sampling_better(z, v, best, best_v)) { best = z; best_v = v; }",
    ):
        assert piece in fork, piece
    rest = t42.collapse(t42.strip_comments(FORK_CUH.read_text(encoding="utf-8")))
    assert "const float inv_temp = 1.0f / cfg.temperature;" in rest
    assert "floor_value = maximum + __logf(cfg.min_p);" in rest
    assert "const int picked = index == INT_MAX ? 0 : index;" in rest
    assert "if (cfg.token_counts != nullptr) { atomicAdd(&cfg.token_counts[picked], 1); }" in rest


def test_the_launcher_hook_and_the_switch():
    text = t42.collapse((LAUNCHER / "sampling.cu").read_text(encoding="utf-8"))
    assert '#include "surogate_fork/sampler_split_row.cuh" // ledger T128' in text
    assert "surogate_fork::split_row::workspace_bytes(token_domain, columns); // ledger T128" in text
    hook = text.index("if (!surogate_fork::split_row::launch(")
    upstream_launch = text.index("sampling_full_vocab_kernel<<<")
    assert hook < upstream_launch
    assert text.count("sampling_full_vocab_kernel<<<") == 1
    header = t42.collapse(FORK_H.read_text(encoding="utf-8"))
    assert 'std::getenv("SUROGATE_SERVE_SAMPLER_SPLIT_ROW")' in header
    assert 'return text != nullptr && std::strcmp(text, "1") == 0;' in header
    cuh = t42.collapse(FORK_CUH.read_text(encoding="utf-8"))
    assert "if (!enabled() || batch <= 0 || domain < kMinDomain) { return false; }" in cuh


# Upstream's kernel at the commit the split was written against; on a change, carry it into draw_token / draw_unit and
# the device check, then record the new digest (fork/docs/sync.md, T128).
UPSTREAM_KERNEL_SHA256 = "4c98bcda1d1108b7c801662e4f1f900663d3d93e380751d7543c70f957ea55fa"


def test_upstreams_kernel_is_unchanged():
    digest = hashlib.sha256(
        t42.definition(KERNEL / "sampling.cuh", r"void sampling_full_vocab_kernel\(").encode()
    ).hexdigest()
    assert digest == UPSTREAM_KERNEL_SHA256, "upstream changed sampling_full_vocab_kernel; see the comment above"
