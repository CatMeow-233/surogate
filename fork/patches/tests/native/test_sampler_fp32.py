"""Ledger topic T42 (FP32 normalisers for nucleus and wide sampling and for speculative accept), runnable without a GPU.

Upstream's full-vocabulary sampler routes form every mass term as exp((double(x) - max) / T) in FP64 and sum in
double: sampling_untruncated_exact (csrc/src/serve/ops/kernel/sampling_exact.cuh, the untruncated speculative verify
columns) and sampling_sorted (sampling_sorted.cuh, nucleus rows with top_k unset and wide verify columns), whose
nucleus boundary is then rescanned serially, in FP64, by one thread. RTX 5090 runs FP64 at 1/64 of the FP32 rate.
SUROGATE_SERVE_SAMPLER_FP32=1 launches the fork's copies of the two kernels (fork/native/include/surogate_fork/
sampler_fp32.cuh and sampler_fp32_speculative.cuh), which form the terms in FP32 with an error-free argument, sum them
with compensation, keep the double block reduction and scan, and rescan the boundary segment with the whole block.

What runs here:

1. fork/native/tests/host/sampler_fp32_check.cpp: the arithmetic the kernels call (surogate_fork/sampler_fp32.h),
   compiled with the host compiler and -ffp-contract=off, inside a thread-by-thread replay of both kernels' block
   structure and of upstream's FP64 code, against a long-double oracle on adversarial distributions, with the device
   exp2f modelled as +-2 ulp. Checks the bounds stated in sampler_fp32.h (term, total, probability), that a nucleus
   boundary differs from the exact one only inside the decision band, accept decisions over 10^6 draws, and a
   negative control. Skipped without a C++17 compiler.
2. fork/native/tests/host/sampler_fp32_device_check.cpp: the device functions themselves (upstream's sampling_sorted
   and sampling_untruncated_exact, the fork's sampling_sorted_fp32 and sampling_untruncated_fp32, and the upstream
   helpers they call), cut out of the sources and run on 256 host threads with a barrier for __syncthreads. It places
   the nucleus boundary in the first, second and third 256-element chunk of its segment at 128,256 and 151,936 tokens
   and drives the unreached-target fallback; four mutants of the rescan must each make it fail. Skipped without a
   C++20 compiler and standard library.
3. Source pins: the launchers launch through select(); the fork kernels are upstream's kernels with only the
   documented substitutions; the upstream device functions the fork rewrote are the ones the fork rewrote from (a
   digest; on a mismatch, mirror the change); the documented switch name is the built one.

GPU behaviour (speed, the FP64 instruction count of the compiled kernels, end-to-end sampling statistics, the card's
own exp2f) is unverified here: fork/docs/performance.md gives the RTX 5090 measurement, including the GPU cases of
fork/native/tests/test-fork-sampler-fp32.cu (ctest sinfer_sampler_fp32_wide_test and sinfer_sampler_fp32_wide_on_test).
"""

import hashlib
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
FORK_CUH = INCLUDE / "surogate_fork/sampler_fp32.cuh"
FORK_SPEC = INCLUDE / "surogate_fork/sampler_fp32_speculative.cuh"
FORK_H = INCLUDE / "surogate_fork/sampler_fp32.h"
HOST_CHECK = REPO / "fork/native/tests/host/sampler_fp32_check.cpp"

HOST_CHECK_NAMES = [
    "mass_term_relative_error_within_3ulp",
    "untruncated_total_within_bound",
    "untruncated_candidate_probability_within_bound",
    "nucleus_boundary_differs_only_inside_the_band",
    "nucleus_normaliser_within_bound",
    "nucleus_probability_within_bound",
    "accept_decisions_differ_at_most_by_the_probability_error",
    "negative_control_plain_fp32_exp_exceeds_the_term_bound",
]


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def collapse(text: str) -> str:
    return " ".join(text.split())


def definition(path: Path, signature: str) -> str:
    """The first definition matching `signature` (a regex) through its closing brace, comments removed, collapsed."""
    text = strip_comments(path.read_text(encoding="utf-8"))
    match = re.search(signature + r"[^;{]*\{", text)
    assert match, f"{path.relative_to(REPO)}: no definition matching {signature!r}"
    depth = 1
    for end in range(match.end(), len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            return collapse(text[match.start() : end + 1])
    raise AssertionError(f"{path.relative_to(REPO)}: unbalanced braces after {signature!r}")


# ============================================================================================ host check
@pytest.fixture(scope="module")
def host_checks(tmp_path_factory) -> dict[str, str]:
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("the T42 host check needs a C++17 compiler (CXX, g++, clang++ or c++)")
    build = tmp_path_factory.mktemp("t42-host")
    binary = build / "sampler_fp32_check"
    cmd = [compiler, "-std=c++17", "-O2", "-ffp-contract=off", f"-I{INCLUDE}", str(HOST_CHECK), "-o", str(binary)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"compiling the host check failed:\n{result.stderr[-4000:]}"
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=110)
    outcomes: dict[str, str] = {}
    for line in result.stdout.splitlines():
        kind, _, rest = line.partition(" ")
        name, _, detail = rest.partition(" ")
        if kind == "PASS":
            outcomes[name] = ""
        elif kind == "FAIL":
            outcomes[name] = detail or "failed"
    assert result.stdout.rstrip().endswith(f"DONE {sum(1 for v in outcomes.values() if not v)}/{len(outcomes)}"), (
        result.stdout[-4000:],
        result.stderr[-4000:],
    )
    return outcomes


def test_the_host_check_runs_exactly_the_listed_checks(host_checks):
    assert list(host_checks) == HOST_CHECK_NAMES


@pytest.mark.parametrize("name", HOST_CHECK_NAMES)
def test_host_check(host_checks, name):
    assert name in host_checks, f"the host check did not run {name}"
    assert host_checks[name] == "", host_checks[name]


# ============================================================================================ device-code check
# fork/native/tests/host/sampler_fp32_device_check.cpp runs the device functions as they stand in the sources (cut out
# below) on 256 host threads. Unlike the replay above it exercises the block rescan of sampling_sorted_fp32 itself,
# with the nucleus boundary in the second and third 256-element chunk of its segment and with the unreached-target
# fallback. The mutation tests show that it catches a broken rescan.
DEVICE_CHECK = REPO / "fork/native/tests/host/sampler_fp32_device_check.cpp"
DEVICE_CHECK_NAMES = [
    "device_nucleus_boundary_in_every_chunk_of_the_segment",
    "device_nucleus_unreached_target_ends_the_support_at_the_segment",
    "device_nucleus_small_rows_agree_with_the_oracle",
    "device_untruncated_token_is_upstreams_and_probability_within_bound",
]
# Broken variants of sampling_sorted_fp32's rescan; each must make the device check fail.
RESCAN_MUTANTS = {
    "running_not_advanced_past_a_chunk": ("running += scratch.mass[kSamplerBlock - 1];", ""),
    "support_one_short_at_the_hit": ("scratch.support = i + 1;", "scratch.support = i;"),
    "fallback_support_one_short": ("scratch.support = last;", "scratch.support = last - 1;"),
    "fallback_dropped": ("if (!reached && threadIdx.x == 0) {", "if (false) {"),
}


def raw_definition(text: str, path: Path, signature: str, terminator: str = "") -> str:
    """The first definition matching `signature` through its closing brace, verbatim; comments and literals skipped."""
    match = re.search(signature + r"[^;{]*\{", text)
    assert match, f"{path.relative_to(REPO)}: no definition matching {signature!r}"
    depth, i = 1, match.end()
    while i < len(text):
        two = text[i : i + 2]
        if two == "//":
            i = text.index("\n", i)
            continue
        if two == "/*":
            i = text.index("*/", i) + 2
            continue
        c = text[i]
        if c in "\"'":
            j = i + 1
            while text[j] != c:
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        depth += {"{": 1, "}": -1}.get(c, 0)
        if depth == 0:
            return text[match.start() : i + 1] + terminator
        i += 1
    raise AssertionError(f"{path.relative_to(REPO)}: unbalanced braces after {signature!r}")


def raw_line(text: str, path: Path, pattern: str) -> str:
    match = re.search(pattern, text, re.MULTILINE)
    assert match, f"{path.relative_to(REPO)}: no line matching {pattern!r}"
    return match.group(0)


def device_extract(mutation: tuple[str, str] | None = None) -> str:
    """sampler_fp32_device_extract.inc: the definitions sampler_fp32_device_check.cpp lists, in its order."""
    workspace_h = SERVE / "ops/common/sampling_workspace.h"
    math_h = SERVE / "ops/common/math.h"
    api_h = SERVE / "api/ops/sampling.h"
    device_cuh = KERNEL / "sampling_device.cuh"
    exact_cuh = KERNEL / "sampling_exact.cuh"
    sorted_cuh = KERNEL / "sampling_sorted.cuh"
    texts = {p: p.read_text(encoding="utf-8") for p in (workspace_h, math_h, api_h, device_cuh, exact_cuh, sorted_cuh)}
    fork = FORK_CUH.read_text(encoding="utf-8")
    if mutation is not None:
        old, new = mutation
        assert fork.count(old) == 1, f"mutant text {old!r} occurs {fork.count(old)} times in sampler_fp32.cuh"
        fork = fork.replace(old, new)
    texts[FORK_CUH] = fork

    def d(path: Path, signature: str, terminator: str = "") -> str:
        return raw_definition(texts[path], path, signature, terminator)

    parts = ["namespace sinfer::ops {"]
    for name in ("kSamplerSortItems", "kSamplerSortTile", "kSamplerBlock", "kSamplerFastCandidates"):
        parts.append(raw_line(texts[workspace_h], workspace_h, rf"^inline constexpr int {name}\s*=[^;]*;$"))
    parts.append(d(math_h, r"template <class T>\s*SINFER_KERNEL_HD constexpr T div_up\("))
    parts.append(d(api_h, r"struct SamplingConfig\b", ";"))
    for function in (
        "unsigned long long sampling_splitmix64",
        "unsigned int sampling_uniform_bits",
        "bool sampling_untruncated",
        "float sampling_gumbel",
        "unsigned int sampling_ordered_float",
        "unsigned long long sampling_sort_key",
        "float sampling_key_float",
        "int sampling_key_index",
        "bool sampling_suppressed",
        "float sampling_adjusted_logit",
    ):
        parts.append(d(device_cuh, r"__device__ __forceinline__ " + function + r"\("))
    parts.append(d(exact_cuh, r"__device__ inline bool sampling_wide\("))
    parts.append(d(exact_cuh, r"struct ExactSamplingScratch\b", ";"))
    parts.append(d(exact_cuh, r"__device__ inline double exact_sum\("))
    parts.append(d(exact_cuh, r"__device__ inline float exact_max\("))
    parts.append(d(exact_cuh, r"struct ExactSample\b", ";"))
    parts.append(d(exact_cuh, r"__device__ inline ExactSample sampling_untruncated_exact\("))
    parts.append(d(sorted_cuh, r"struct SortedSamplingScratch\b", ";"))
    parts.append(d(sorted_cuh, r"__device__ inline bool sampling_filtered_wide\("))
    parts.append(d(sorted_cuh, r"__device__ inline ExactSample sampling_sorted\("))
    parts.append("}  // namespace sinfer::ops")
    parts.append("namespace surogate_fork::sampler {")
    parts.append(
        "using sinfer::ops::ExactSample; using sinfer::ops::ExactSamplingScratch; using sinfer::ops::SamplingConfig;\n"
        "using sinfer::ops::SortedSamplingScratch; using sinfer::ops::kSamplerBlock;"
    )
    parts.append(d(FORK_CUH, r"struct SortedFp32Scratch\b", ";"))
    parts.append(d(FORK_CUH, r"__device__ inline ExactSample sampling_untruncated_fp32\("))
    parts.append(d(FORK_CUH, r"__device__ inline ExactSample sampling_sorted_fp32\("))
    parts.append("}  // namespace surogate_fork::sampler")
    return "\n\n".join(parts) + "\n"


def device_compiler() -> str:
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("the T42 device-code check needs a C++20 compiler (CXX, g++, clang++ or c++)")
    return compiler


def run_device_check(
    build: Path, mutation: tuple[str, str] | None = None, args: tuple[str, ...] = ()
) -> tuple[dict[str, str], str]:
    (build / "sampler_fp32_device_extract.inc").write_text(device_extract(mutation), encoding="utf-8")
    binary = build / "sampler_fp32_device_check"
    cmd = [
        device_compiler(),
        "-std=c++20",
        "-O2",
        "-ffp-contract=off",
        "-pthread",
        f"-I{build}",
        f"-I{INCLUDE}",
        str(DEVICE_CHECK),
        "-o",
        str(binary),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0 and "<barrier>" in result.stderr:
        pytest.skip("the T42 device-code check needs a C++20 standard library with <barrier>")
    assert result.returncode == 0, f"compiling the device-code check failed:\n{result.stderr[-4000:]}"
    result = subprocess.run([str(binary), *args], capture_output=True, text=True, timeout=300)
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


@pytest.fixture(scope="module")
def device_checks(tmp_path_factory) -> dict[str, str]:
    outcomes, _ = run_device_check(tmp_path_factory.mktemp("t42-device"))
    return outcomes


def test_the_device_check_runs_exactly_the_listed_checks(device_checks):
    assert list(device_checks) == DEVICE_CHECK_NAMES


@pytest.mark.parametrize("name", DEVICE_CHECK_NAMES)
def test_device_check(device_checks, name):
    assert name in device_checks, f"the device-code check did not run {name}"
    assert device_checks[name] == "", device_checks[name]


@pytest.mark.parametrize("mutant", list(RESCAN_MUTANTS))
def test_the_device_check_catches_a_broken_rescan(tmp_path, mutant):
    outcomes, stdout = run_device_check(tmp_path, RESCAN_MUTANTS[mutant], ("rescan",))
    assert any(outcomes.values()), f"mutant {mutant} passed every device check:\n{stdout[-2000:]}"


# ============================================================================================ launchers
def test_the_launchers_launch_through_select_and_nothing_else_changed():
    sampling = collapse((LAUNCHER / "sampling.cu").read_text(encoding="utf-8"))
    assert '#include "surogate_fork/sampler_fp32.cuh" // ledger T42' in sampling
    assert "surogate_fork::sampler::select(sampling_wide_kernel)<<<batch, kSamplerBlock, 0, stream>>>(" in sampling
    assert sampling.count("sampling_wide_kernel") == 1
    spec = collapse((LAUNCHER / "speculative_round.cu").read_text(encoding="utf-8"))
    assert '#include "surogate_fork/sampler_fp32_speculative.cuh" // ledger T42' in spec
    assert (
        "surogate_fork::sampler::select(speculative_accept_wide_kernel)<<<batch, kSamplerBlock, 0, stream>>>(" in spec
    )
    assert spec.count("speculative_accept_wide_kernel") == 1


def test_select_returns_upstream_unless_the_switch_is_exactly_1():
    header = collapse(FORK_H.read_text(encoding="utf-8"))
    assert 'std::getenv("SUROGATE_SERVE_SAMPLER_FP32")' in header
    assert 'return value != nullptr && std::strcmp(value, "1") == 0;' in header
    for path, kernel in ((FORK_CUH, "sampling_wide_fp32_kernel"), (FORK_SPEC, "speculative_accept_wide_fp32_kernel")):
        text = collapse(path.read_text(encoding="utf-8"))
        assert f"return sampler_fp32_enabled() ? &{kernel} : upstream;" in text


# ============================================================================================ copied kernels
# Upstream's kernel with these substitutions is the fork kernel, apart from the `using namespace` line.
WIDE_SUBSTITUTIONS = [
    ("static __global__ void sampling_wide_kernel(", "static __global__ void sampling_wide_fp32_kernel("),
    ("__shared__ SortedSamplingScratch scratch;", "__shared__ SortedFp32Scratch scratch;"),
    ("domain, cfg, scratch);", "domain, cfg, scratch.base);"),
    ("sampling_sorted(keys,", "sampling_sorted_fp32(keys,"),
]
ACCEPT_SUBSTITUTIONS = [
    ("__global__ void speculative_accept_wide_kernel(", "static __global__ void speculative_accept_wide_fp32_kernel("),
    (
        "union { ExactSamplingScratch untruncated; SortedSamplingScratch filtered; }",
        "union { ExactSamplingScratch untruncated; SortedFp32Scratch filtered; }",
    ),
    ("result = sampling_untruncated_exact(", "result = sampling_untruncated_fp32("),
    (
        "sampling_sort_local(column, domain, cfg, scratch.filtered,",
        "sampling_sort_local(column, domain, cfg, scratch.filtered.base,",
    ),
    ("result = sampling_sorted(keys,", "result = sampling_sorted_fp32(keys,"),
]


def substituted(text: str, substitutions) -> str:
    for old, new in substitutions:
        assert text.count(old) == 1, f"upstream text changed: {old!r} occurs {text.count(old)} times"
        text = text.replace(old, new)
    return text


def without_using(text: str) -> str:
    return text.replace(" using namespace sinfer::ops;", "")


def test_the_fork_wide_kernel_is_upstreams_with_the_fp32_route():
    upstream = definition(KERNEL / "sampling_sorted.cuh", r"static __global__ void sampling_wide_kernel\(")
    fork = definition(FORK_CUH, r"static __global__ void sampling_wide_fp32_kernel\(")
    assert without_using(fork) == substituted(upstream, WIDE_SUBSTITUTIONS)


def test_the_fork_accept_kernel_is_upstreams_with_the_fp32_routes():
    upstream = definition(KERNEL / "speculative_round.cuh", r"__global__ void speculative_accept_wide_kernel\(")
    fork = definition(FORK_SPEC, r"static __global__ void speculative_accept_wide_fp32_kernel\(")
    assert without_using(fork) == substituted(upstream, ACCEPT_SUBSTITUTIONS)


# ============================================================================================ rewritten functions
# The upstream device functions sampler_fp32.cuh rewrote, at the upstream commit the rewrite started from. A change
# upstream (a new filter, another tie order, other RNG purposes) must be carried into sampling_untruncated_fp32 and
# sampling_sorted_fp32 by hand; then record the new digest here.
REWRITTEN_AT = "282f9901"
REWRITTEN_SHA256 = {
    ("sampling_exact.cuh", r"__device__ inline ExactSample sampling_untruncated_exact\("): (
        "95adb73db6217415a71613a5acf421c90d2406174d46aa054c218c6919193965"
    ),
    ("sampling_exact.cuh", r"__device__ inline double exact_sum\("): (
        "2b28023da0192ec32bd2dde1dbf019e5ed88815c5eaa12ddf11675f607765a52"
    ),
    ("sampling_sorted.cuh", r"__device__ inline ExactSample sampling_sorted\("): (
        "9fa49cedb299d3bdc4897e87bc10dffd4b5f6e3644c960f5f60e25421ea4b923"
    ),
}


def digest(file: str, signature: str) -> str:
    return hashlib.sha256(definition(KERNEL / file, signature).encode()).hexdigest()


@pytest.mark.parametrize("file,signature", list(REWRITTEN_SHA256))
def test_the_upstream_functions_the_fork_rewrote_are_unchanged(file, signature):
    assert digest(file, signature) == REWRITTEN_SHA256[(file, signature)], (
        f"upstream changed {file}: {signature}. Compare `git diff {REWRITTEN_AT} HEAD -- csrc/src/serve/ops/kernel/"
        f"{file}` with fork/native/include/surogate_fork/sampler_fp32.cuh, carry the change over, rerun this "
        "module's host check, then record the new digest here (fork/docs/sync.md, T42)"
    )


def test_the_rewrites_keep_upstreams_draws_and_filters():
    """Everything but the mass arithmetic is upstream's, line for line: support search, floor, Gumbel keys, candidate test."""
    untruncated_up = definition(
        KERNEL / "sampling_exact.cuh", r"__device__ inline ExactSample sampling_untruncated_exact\("
    )
    untruncated_fk = definition(FORK_CUH, r"__device__ inline ExactSample sampling_untruncated_fp32\(")
    sorted_up = definition(KERNEL / "sampling_sorted.cuh", r"__device__ inline ExactSample sampling_sorted\(")
    sorted_fk = definition(FORK_CUH, r"__device__ inline ExactSample sampling_sorted_fp32\(")
    shared_untruncated = [
        "max = fmaxf(max, sampling_adjusted_logit(__bfloat162float(logits[v]), v, cfg, overlay, overlay_len));",
        "max = exact_max(max, scratch);",
        "const float floor = cfg.min_p > 0 ? max + cfg.temperature * logf(cfg.min_p) : -CUDART_INF_F;",
        "if (!isfinite(x) || x < floor) { continue; }",
        "const auto key = sampling_sort_key((x - max) / cfg.temperature + sampling_gumbel(cfg.seed, position, purpose, v), v);",
        "best = sampling_block_max_key(best, scratch.keys);",
        "return {sampling_key_index(best),",
    ]
    for line in shared_untruncated:
        assert line in untruncated_up and line in untruncated_fk, line
    assert "exp((double(x) - max) / cfg.temperature)" in untruncated_up
    assert "exp(" not in untruncated_fk.replace("exp_scale(", "")
    shared_sorted = [
        "const float floor = cfg.min_p > 0 ? maximum + cfg.temperature * logf(cfg.min_p) : -CUDART_INF_F;",
        "if (sorted[mid] && sampling_key_float(sorted[mid]) >= floor) { low = mid + 1; }",
        "const int segment = div_up(scratch.support, kSamplerBlock);",
        "const double target = fmax(double(cfg.top_p) * total, 1e-300);",
        "if (prefix < target && scratch.mass[threadIdx.x] >= target) {",
        "const auto draw = sampling_sort_key((sampling_key_float(key) - maximum) / cfg.temperature + "
        "sampling_gumbel(cfg.seed, position, purpose, token), token);",
        "if (candidate_key && scratch.support && candidate_key >= sorted[scratch.support - 1]) {",
        "best = sampling_block_max_key(best, scratch.warp_keys);",
    ]
    for line in shared_sorted:
        assert line in sorted_up and line in sorted_fk, line
    assert "exp(" not in sorted_fk.replace("exp_scale(", "")


def test_the_documented_switch_is_the_built_one():
    docs = (REPO / "fork/docs/performance.md").read_text(encoding="utf-8")
    assert "SUROGATE_SERVE_SAMPLER_FP32" in docs
    ledger = (REPO / "fork/patches/ledger.toml").read_text(encoding="utf-8")
    assert "SUROGATE_SERVE_SAMPLER_FP32=1" in ledger


def test_upstreams_speculative_round_test_runs_again_with_the_switch_on():
    cmake = collapse((REPO / "fork/native/cmake/fork_native.cmake").read_text(encoding="utf-8"))
    assert (
        "if(TARGET sinfer_speculative_round_test) add_test(NAME sinfer_speculative_round_sampler_fp32_test COMMAND "
        "sinfer_speculative_round_test) set_tests_properties(sinfer_speculative_round_sampler_fp32_test PROPERTIES "
        'SKIP_RETURN_CODE 77 ENVIRONMENT "SUROGATE_SERVE_SAMPLER_FP32=1")'
    ) in cmake
    assert (
        'add_executable(sinfer_sampler_fp32_wide_test EXCLUDE_FROM_ALL "${SUROGATE_FORK_NATIVE_DIR}/tests/'
        'test-fork-sampler-fp32.cu")'
    ) in cmake
    assert "add_test(NAME sinfer_sampler_fp32_wide_test COMMAND sinfer_sampler_fp32_wide_test)" in cmake
    assert "add_test(NAME sinfer_sampler_fp32_wide_on_test COMMAND sinfer_sampler_fp32_wide_test)" in cmake
    assert (
        'set_tests_properties(sinfer_sampler_fp32_wide_test PROPERTIES ENVIRONMENT "SUROGATE_SERVE_SAMPLER_FP32=0")'
    ) in cmake
    assert (
        'set_tests_properties(sinfer_sampler_fp32_wide_on_test PROPERTIES ENVIRONMENT "SUROGATE_SERVE_SAMPLER_FP32=1")'
    ) in cmake
    tests = collapse((REPO / "csrc/src/testing/serve/CMakeLists.txt").read_text(encoding="utf-8"))
    assert "sinfer_add_op_test(sinfer_speculative_round_test SOURCES ops/test_speculative_round.cpp" in tests
    # its wide cases are the ones that reach speculative_accept_wide_kernel
    source = (REPO / "csrc/src/testing/serve/ops/test_speculative_round.cpp").read_text(encoding="utf-8")
    assert "int wide_speculative_distribution_case()" in source
