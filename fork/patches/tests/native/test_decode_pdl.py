"""Ledger topic T89 (programmatic dependent launch on the in-house GGUF decode chain), runnable without a GPU.

With SUROGATE_FORK_SERVE_DECODE_PDL=1 the decode norm, the q8_1 quantise, dense_decode, the scalar SwiGLU decode
kernel and (with their own switches) T62's and T63's fused kernels are launched as programmatic dependents of the
kernel before them; each such kernel is the upstream kernel with griddepcontrol.wait and launch_dependents in front
of its first statement (surogate_fork/decode_pdl.h states the ordering argument). What runs here:

1. fork/native/tests/host/decode_pdl_check.cpp (host C++): the CUDA-free policy header the kernels compile.
2. A model of the launch rules (dependent start, wait, completion as a happens-before graph): chains of kernels that
   keep R1 and R2 never read a buffer before its writer completed, and each planted break of R1 or R2 does.
3. The checker, fork/tools/pdl_sass_check.py: its results on pdl_fixtures/planted.sm_120a.sass (planted mistakes,
   checked in) and on hand-written control flow (uniform-predicate branches, calls, indirect branches, loops).
4. Source pins: the twins' bodies are the upstream bodies (text equality once the prologue is removed), the
   upstream bodies are pinned by digest, the launch geometry the twins use is upstream's, the hooks sit where
   decode_pdl.h says, the switch is documented and off by default, the build wiring and the ledger.
5. With nvcc found (CUDA_HOME, CUDA_PATH, PATH): the twins and T62/T63's dependent instantiations compile for
   sm_120a and sm_90a and pass the checker (R1, R2 and R3, exact counts); one fat archive of both TUs for sm_89,
   sm_90a and sm_120a passes the checker run that ctest's sinfer_fork_decode_pdl_sass_test makes on the serve
   build's objects (the same arguments, read from fork_native.cmake); the plain instantiations hold no PDL instruction,
   the twins' PTX equals the upstream kernels' once the two griddepcontrol instructions are removed, their SASS has
   the same arithmetic instructions, no local memory, and the planted fixture rebuilds to the same results.

A failing digest means upstream changed a kernel a twin copies: re-copy it into fork/native/serve/decode_pdl.cu,
then update the digest here. GPU behaviour (bits, launch counts, time) is unverified here: sinfer_fork_decode_pdl_test
(fork/native/tests/test-fork-decode-pdl.cpp) and fork/docs/performance.md give the RTX 5090 checks.
"""

import collections
import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
SERVE = REPO / "csrc/src/serve"
GGML = SERVE / "ops/linear/ggml"
FORK_INCLUDE = REPO / "fork/native/include"
FORK_CU = REPO / "fork/native/serve/decode_pdl.cu"
FUSION_CU = REPO / "fork/native/serve/ggml/ggml_decode_fusion.cu"
FORK_H = FORK_INCLUDE / "surogate_fork/decode_pdl.h"
POLICY_H = FORK_INCLUDE / "surogate_fork/decode_pdl_policy.h"
DEVICE_H = FORK_INCLUDE / "surogate_fork/decode_pdl.cuh"
HOST_CHECK = REPO / "fork/native/tests/host/decode_pdl_check.cpp"
GPU_TEST = REPO / "fork/native/tests/test-fork-decode-pdl.cpp"
FORK_CMAKE = REPO / "fork/native/cmake/fork_native.cmake"
LEDGER = REPO / "fork/patches/ledger.toml"
PERFORMANCE = REPO / "fork/docs/performance.md"
CHECKER = REPO / "fork/tools/pdl_sass_check.py"
FIXTURES = Path(__file__).resolve().parent / "pdl_fixtures"
SWITCH = "SUROGATE_FORK_SERVE_DECODE_PDL"
#: The functions ctest's sinfer_fork_decode_pdl_sass_test checks in the serve build (fork_native.cmake).
SASS_SELECT = "^_ZN13surogate_fork(10decode_pdl.*_twin|18ggml_decode_fusion.*Lb1EEEv)"

HOST_CASES = ["switch_values", "decode_widths", "norm_blocks", "kinds"]

#: twin -> (upstream file, upstream signature, twin signature, digest of the upstream kernel at 5425ca66; comments
#: dropped, whitespace collapsed, as test_ggml_decode_fusion.py digests the same kernels).
TWINS = {
    "rmsnorm_cta": (SERVE / "ops/kernel/rmsnorm.cuh", r"void rmsnorm_cta_bf16x2_kernel\(", r"void rmsnorm_cta_twin\(",
                    "c270d9200a8c9370"),
    "rmsnorm_d2048": (SERVE / "ops/kernel/rmsnorm.cuh", r"void rmsnorm_d2048_bf16x2_kernel\(",
                      r"void rmsnorm_d2048_twin\(", "dff5120429baf729"),
    "q8_planes": (GGML / "ggml_q8_1.cu", r"void quantize_q8_1_planes_kernel\(", r"void q8_planes_twin\(",
                  "83a626197e88b40d"),
    "dense_decode": (GGML / "ggml_dense_decode.cuh", r"void\s+dense_decode_kernel\(", r"void\s+dense_decode_twin\(",
                     "390b81e6816d56f5"),
    "swiglu_decode": (GGML / "ggml_swiglu_decode.cuh", r"void swiglu_decode_kernel\(", r"void swiglu_decode_twin\(",
                      "7304c9b893c31e9b"),
}


def load_checker():
    spec = importlib.util.spec_from_file_location("pdl_sass_check", CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = load_checker()


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def definition(path: Path, signature: str) -> str:
    """The text from `signature` to the closing brace of the body that follows it."""
    text = _read(path)
    match = re.search(signature, text)
    assert match, f"{path}: {signature!r} not found"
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


def digest(text: str) -> str:
    return hashlib.sha256(code(text).encode()).hexdigest()[:16]


def body(text: str) -> str:
    """The statements of a function definition: from its first `{` on, comments dropped."""
    return code(text[text.index("{") :])


# ============================================================================================== host check
def _compiler():
    for name in (os.environ.get("CXX"), "c++", "g++", "clang++"):
        if name and shutil.which(name):
            return shutil.which(name)
    return None


@pytest.fixture(scope="module")
def host_check(tmp_path_factory):
    cxx = _compiler()
    if cxx is None:
        pytest.skip("no C++20 compiler")
    binary = tmp_path_factory.mktemp("decode_pdl") / "check"
    build = subprocess.run([cxx, "-std=c++20", "-O2", "-I", str(FORK_INCLUDE), str(HOST_CHECK), "-o", str(binary)],
                           capture_output=True, text=True)
    if build.returncode != 0 and "c++20" in build.stderr:
        pytest.skip("compiler without C++20")
    assert build.returncode == 0, build.stderr
    return binary


@pytest.mark.parametrize("case", HOST_CASES)
def test_host_check(host_check, case):
    run = subprocess.run([str(host_check), case], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0 and f"PASS {case}" in run.stdout, run.stdout + run.stderr


def test_host_check_lists_every_case(host_check):
    run = subprocess.run([str(host_check), "--list"], capture_output=True, text=True, timeout=60)
    assert run.stdout.split() == HOST_CASES


# ============================================================================================== launch model
def races(chain):
    """Reads not ordered after their writer's completion, for a stream of kernels.

    `chain` is a list of (launch, body): launch "plain" or "dependent"; body one of
      "twin"        wait, trigger, then read every earlier kernel's output and write its own (R1, R2 kept)
      "early_read"  read before the wait (R1 broken)
      "no_wait"     no wait at all and no memory access (R2 broken: it can complete before its primary)
      "join"        upstream's q4/q5 dependent: reads only what was written before its primary, waits at its end
      "silent"      a kernel without PDL instructions (cuBLASLt, CUTLASS, every unconverted kernel): never triggers
      "trigger"     a kernel that triggers at its start and never waits (upstream's q4/q5 primaries)
    Kernel i writes buffer i. Each kernel has the events start, wait (if it has one), read (all its memory
    accesses), exit (its blocks have left) and end (complete, its writes visible). A dependent launch may start once
    its primary has started and triggered (the earliest case: a trigger at the primary's first instruction), or,
    when the primary never triggers ("silent"), once the primary's blocks have exited -- which orders nothing in
    memory: only a wait, or a plain launch, comes after the primary's end. A wait returns after its primary's end.
    Returns [(reader, writer)] for every read not ordered after its writer's end.
    """
    edges = collections.defaultdict(set)

    def edge(a, b):
        edges[a].add(b)

    for i, (launch, kind) in enumerate(chain):
        start, wait, read, done, end = ("start", i), ("wait", i), ("read", i), ("exit", i), ("end", i)
        if kind in ("twin",):
            edge(start, wait), edge(wait, read), edge(read, done)
        elif kind in ("early_read", "join"):
            edge(start, read), edge(read, wait), edge(wait, done)
        elif kind in ("no_wait", "silent", "trigger"):
            edge(start, read), edge(read, done)
        else:
            raise ValueError(kind)
        edge(done, end)
        if i == 0:
            continue
        previous_kind = chain[i - 1][1]
        if launch == "plain":
            edge(("end", i - 1), start)
        else:
            edge(("exit", i - 1) if previous_kind == "silent" else ("start", i - 1), start)
            if kind != "no_wait":
                edge(("end", i - 1), wait)

    def reaches(a, b):
        seen, stack = {a}, [a]
        while stack:
            node = stack.pop()
            if node == b:
                return True
            for nxt in edges[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False

    found = []
    for i, (_, kind) in enumerate(chain):
        if kind in ("no_wait",):
            continue  # reads nothing
        sources = range(i - 1) if kind == "join" else range(i)
        for j in sources:
            if not reaches(("end", j), ("read", i)):
                found.append((i, j))
    return found


def test_model_chains_of_twins_are_ordered():
    plain = ("plain", "silent")
    assert races([plain] * 6) == []
    assert races([plain] + [("dependent", "twin")] * 8) == []
    # Twins behind kernels that never trigger, and plain kernels behind twins.
    assert races([plain, ("dependent", "twin"), plain, ("dependent", "twin"), ("dependent", "twin"), plain]) == []
    # Upstream's q4/q5 pair (plain primary, dependent joining at its end) between twins.
    chain = [plain, ("dependent", "twin"), ("plain", "trigger"), ("dependent", "join"), ("dependent", "twin"),
             ("dependent", "twin")]
    assert races(chain) == []


def test_model_finds_each_planted_break():
    plain = ("plain", "silent")
    # R1: a read before the wait sees the primary unfinished.
    assert (2, 1) in races([plain, ("dependent", "twin"), ("dependent", "early_read")])
    # R2: a dependent that never waits can complete first; the twin after it then reads kernel 0 early, though
    # its own wait is right.
    assert (2, 0) in races([("plain", "trigger"), ("dependent", "no_wait"), ("dependent", "twin")])
    # The join pattern is safe only for what was written before its primary: reading its primary is a race.
    assert races([plain, ("plain", "trigger"), ("dependent", "early_read")]) == [(2, 1)]
    # Behind a kernel that never triggers, a dependent starts after the primary's blocks exit, but only the wait
    # makes their writes visible: a read before the wait is a race there too.
    assert races([plain, plain, ("dependent", "early_read")]) == [(2, 1)]


# ============================================================================================== checker
def _expected(name: str, require_trigger: bool):
    """The rules a planted kernel must fail, from its name."""
    match = re.search(r"pdl_(ok|bad_r(\d))_", name)
    assert match, name
    if match.group(1) == "ok":
        return set()
    rule = f"R{match.group(2)}"
    if rule == "R3" and not require_trigger:
        return set()
    return {rule}


def _check_planted(text: str):
    functions = [f for f in check.parse_sass(text) if "pdl_" in f.name]
    assert len(functions) == 15, [f.name for f in functions]
    for require_trigger in (False, True):
        for function in functions:
            result = check.check_function(function, ("R1", "R2"), require_trigger)
            failed = {p.split()[0] for p in result.problems}
            expected = _expected(function.name, require_trigger)
            # A kernel planted for one rule may break another as well (no wait at all breaks R1 too); the
            # planted rule must be among those reported, and a correct kernel must report nothing.
            if expected:
                assert expected <= failed, (function.name, require_trigger, result.problems)
            else:
                assert not failed, (function.name, require_trigger, result.problems)


def test_checker_planted_fixture():
    _check_planted(_read(FIXTURES / "planted.sm_120a.sass"))


def test_checker_cli_on_the_fixture():
    sass = str(FIXTURES / "planted.sm_120a.sass")
    run = lambda *a: subprocess.run(["python3", "-I", str(CHECKER), *a], capture_output=True, text=True, timeout=60)
    assert run("--select", "pdl_ok_", "--expect", "4", "--require-trigger", sass).returncode == 0
    assert run("--select", "pdl_bad_r1_", sass).returncode == 1
    assert run("--select", "pdl_bad_r2_", sass).returncode == 1
    assert run("--select", "pdl_bad_r3_", sass).returncode == 0  # R3 only on request
    assert run("--select", "pdl_bad_r3_", "--require-trigger", sass).returncode == 1
    assert run("--select", "pdl_ok_", "--expect", "5", sass).returncode == 1  # a missing kernel fails
    assert run("--rules", "R9", sass).returncode == 2


def _fat_dump(*cubins):
    """cuobjdump -sass text of a fat binary: (arch, [(name, instructions)]) per cubin."""
    lines = []
    for arch, functions in cubins:
        lines += ["", "Fatbin elf code:", "================", f"arch = sm_{arch}", "code version = [1,8]", "",
                  f"\tcode for sm_{arch}", f"\t.target\tsm_{arch}", ""]
        for name, body in functions:
            lines.append(f"\t\tFunction : {name}")
            lines += [f"        /*{i * 16:04x}*/                   {ins} ;" for i, ins in enumerate(body)]
    return "\n".join(lines) + "\n"


GOOD = ["S2R R0, SR_TID.X", "ACQBULK", "PREEXIT", "LDG.E R2, desc[UR4][R2.64]", "EXIT"]
UNGUARDED = ["S2R R0, SR_TID.X", "LDG.E R2, desc[UR4][R2.64]", "EXIT"]  # what sm_89 makes of the prologue


def test_checker_keeps_each_cubins_architecture(tmp_path):
    functions = check.parse_sass(_fat_dump((89, [("k_twin", UNGUARDED)]), ("90a", [("k_twin", GOOD)]),
                                           ("120a", [("k_twin", GOOD), ("other", UNGUARDED)])))
    assert [(f.name, f.arch) for f in functions] == [("k_twin", 89), ("k_twin", 90), ("k_twin", 120), ("other", 120)]
    assert check.parse_sass("\t\tFunction : f\n        /*0000*/ EXIT ;")[0].arch == 0


def test_checker_cli_architectures(tmp_path):
    fat = tmp_path / "fat.sass"
    fat.write_text(_fat_dump((89, [("k_twin", UNGUARDED)]), ("90a", [("k_twin", GOOD)]), ("120a", [("k_twin", GOOD)])))
    lost = tmp_path / "lost.sass"  # sm_120a's copy of the twin is gone, another kernel is there
    lost.write_text(_fat_dump(("90a", [("k_twin", GOOD)]), ("120a", [("other", GOOD)])))
    run = lambda *a: subprocess.run(["python3", "-I", str(CHECKER), "--select", "_twin", *a], capture_output=True,
                                    text=True, timeout=60)
    assert run("--require-trigger", str(fat)).returncode == 1  # sm_89's copy has no wait
    assert run("--min-arch", "90", "--require-trigger", "--expect-per-arch", "1", str(fat)).returncode == 0
    assert run("--min-arch", "90", "--expect", "2", str(fat)).returncode == 0
    assert run("--min-arch", "90", "--expect-per-arch", "2", str(fat)).returncode == 1
    result = run("--min-arch", "90", "--expect-per-arch", "1", str(lost))
    assert result.returncode == 1 and "sm_120: selected 0 functions" in result.stdout
    assert run("--min-arch", "130", "--expect-per-arch", "1", str(fat)).returncode == 1  # nothing to check fails
    assert run("--cuobjdump", str(tmp_path / "missing"), str(fat)).returncode == 1  # text input: not needed


def _function(lines: str):
    text = "\t\tFunction : synthetic\n" + "\n".join(
        f"        /*{i * 16:04x}*/                   {line} ;" for i, line in enumerate(lines.strip().splitlines()))
    (function,) = check.parse_sass(text)
    return function


def _problems(lines: str, require_trigger=False):
    return check.check_function(_function(lines), ("R1", "R2"), require_trigger).problems


def test_checker_control_flow():
    # A uniform-predicate branch around the wait: the fall-through path reaches the load without it.
    assert any(p.startswith("R1") for p in _problems("""
        BRA.U !UP0, 0x30
        ACQBULK
        PREEXIT
        LDG.E R2, desc[UR4][R2.64]
        EXIT"""))
    # The same with the wait on both paths is clean.
    assert _problems("""
        ACQBULK
        BRA.U !UP0, 0x30
        NOP
        LDG.E R2, desc[UR4][R2.64]
        EXIT""") == []
    # A predicated wait does not count.
    assert any(p.startswith("R1") for p in _problems("""
        @P0 ACQBULK
        LDG.E R2, desc[UR4][R2.64]
        EXIT"""))
    # A loop whose body loads, entered before the wait.
    assert any(p.startswith("R1") for p in _problems("""
        LDG.E R2, desc[UR4][R2.64]
        @P0 BRA 0x0
        ACQBULK
        EXIT"""))
    # A subroutine called before the wait is analysed in the caller's state.
    assert any(p.startswith("R1") for p in _problems("""
        CALL.REL.NOINC 0x30
        ACQBULK
        EXIT
        STG.E desc[UR4][R2.64], R3
        RET.REL.NODEC R20 0x0"""))
    assert _problems("""
        ACQBULK
        CALL.REL.NOINC 0x30
        EXIT
        STG.E desc[UR4][R2.64], R3
        RET.REL.NODEC R20 0x0""") == []
    # An indirect branch has unknown targets: the function fails.
    assert any("unknown" in p for p in _problems("""
        ACQBULK
        BRX R2 -0x10
        EXIT"""))
    # Shared, local and constant memory and an L2 prefetch before the wait are allowed; cp.async is not.
    assert _problems("""
        LDC R1, c[0x0][0x37c]
        STS [R0], R1
        LDS R2, [R0]
        STL [R1], R2
        CCTL.E.PF2 [R2]
        ACQBULK
        EXIT""") == []
    assert any(p.startswith("R1") for p in _problems("""
        LDGSTS.E.BYPASS.128 [R5], desc[UR6][R2.64]
        ACQBULK
        EXIT"""))
    # A predicated exit before the wait breaks R2; the trigger rule only on request.
    assert any(p.startswith("R2") for p in _problems("""
        @P0 EXIT
        ACQBULK
        EXIT"""))
    assert _problems("ACQBULK\nEXIT") == []
    assert any(p.startswith("R3") for p in _problems("ACQBULK\nEXIT", require_trigger=True))
    assert _problems("ACQBULK\nPREEXIT\nEXIT", require_trigger=True) == []


# ============================================================================================== source pins
@pytest.mark.parametrize("name", sorted(TWINS))
def test_twin_bodies_are_the_upstream_bodies(name):
    upstream_path, upstream_sig, twin_sig, expected = TWINS[name]
    upstream = definition(upstream_path, upstream_sig)
    assert digest(upstream) == expected, (
        f"{upstream_path.relative_to(REPO)}: the kernel the {name} twin copies changed upstream; re-copy it into "
        f"fork/native/serve/decode_pdl.cu, then update the digest")
    twin = definition(FORK_CU, twin_sig)
    statements = body(twin)
    prologue = re.match(r"\{ (?:using [^;]*; )*enter<true>\(\); ", statements)
    assert prologue, f"{name}: the twin must open with its using-declarations and enter<true>()"
    assert statements.count("enter<") == 1
    assert "{ " + statements[prologue.end() :] == body(upstream), f"{name}: the twin body differs from upstream's"


def test_twin_launch_geometry_is_upstreams():
    rmsnorm = _read(SERVE / "ops/launcher/rmsnorm.cu")
    assert "constexpr int kRmsCtaMaxPairs = Block == 512 ? 8 : 6;" in rmsnorm
    assert "constexpr int norm_max_pairs(int block) noexcept { return block == 512 ? 8 : 6; }" in _read(POLICY_H)
    cta = definition(SERVE / "ops/launcher/rmsnorm.cu", r"void launch_rmsnorm_cta\(")
    assert "rmsnorm_cta_bf16x2_kernel<Epilogue, Block, kRmsCtaMaxPairs<Block>>" in cta
    assert "<<<static_cast<unsigned int>(rows), Block, 0, stream>>>" in cta
    assert "rmsnorm_d2048_bf16x2_kernel<Epilogue><<<static_cast<unsigned int>(rows), 512, 0, stream>>>" in rmsnorm
    q8 = definition(GGML / "ggml_q8_1.cu", r"void quantize_q8_1_planes_launch\(")
    assert "constexpr int kThreads = 256;" in q8
    assert "const dim3 grid(static_cast<unsigned>((k + kThreads - 1) / kThreads), count);" in q8
    linear = _read(GGML / "ggml_linear.cu")
    assert "dense_decode_kernel<Codec><<<dim3(rows, tokens), 32, 0, stream>>>(" in linear
    swiglu = definition(GGML / "ggml_swiglu.cu", r"void swiglu_decode_launch\(")
    assert "constexpr int warps = k_quant(Gate) || k_quant(Up) ? 2 : 4;" in swiglu
    assert "<<<dim3((rows + warps / 2 - 1) / (warps / 2), tokens), warps * 32, 0, stream>>>(" in swiglu
    fork = _read(FORK_CU)
    assert "constexpr int kThreads = 256; // quantize_q8_1_planes_launch's block" in fork
    assert "constexpr int kWarps = 2; // swiglu_decode_launch's scalar route for K-quant pairs" in fork
    assert "const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(tokens));" in fork
    assert fork.count("rmsnorm_cta_twin<Epilogue, ") == 3


def test_upstream_hooks():
    hooks = {
        SERVE / "ops/launcher/rmsnorm.cu": ("surogate_fork::decode_pdl::rmsnorm_cta(", "surogate_fork::decode_pdl::rmsnorm_d2048("),
        GGML / "ggml_q8_1.cu": ("surogate_fork::decode_pdl::q8_planes(",),
        GGML / "ggml_linear.cu": ("surogate_fork::decode_pdl::dense_decode(",),
        GGML / "ggml_swiglu.cu": ("surogate_fork::decode_pdl::swiglu_decode(",),
    }
    for path, calls in hooks.items():
        text = _read(path)
        assert len(re.findall(r'#include "surogate_fork/decode_pdl.h"\s+// fork T89', text)) == 1, path
        assert text.count("surogate_fork::decode_pdl::") == len(calls), path
        assert text.count("// fork T89") == len(calls) + 1, path
    # Each hook returns before the plain launch it replaces, inside the branch that launch is in.
    cta = definition(SERVE / "ops/launcher/rmsnorm.cu", r"void launch_rmsnorm_cta\(")
    assert cta.index("decode_pdl::rmsnorm_cta(") < cta.index("rmsnorm_cta_bf16x2_kernel<")
    assert "if constexpr (Epilogue == RmsEpilogue::Plain || Epilogue == RmsEpilogue::Offset) {" in cta
    norm = definition(SERVE / "ops/launcher/rmsnorm.cu", r"void launch_rmsnorm\(const Tensor& x")
    branch = norm[norm.index("aligned2 && d == 2048") :]
    assert branch.index("Epilogue == RmsEpilogue::Plain &&") < branch.index("decode_pdl::rmsnorm_d2048(") < \
        branch.index("rmsnorm_d2048_bf16x2_kernel<Epilogue><<<")
    q8 = definition(GGML / "ggml_q8_1.cu", r"void quantize_q8_1_planes_launch\(")
    assert q8.index('throw std::invalid_argument("q8_1 planes') < q8.index("decode_pdl::q8_planes(") < q8.index("for (std::int64_t first")
    run_dense = definition(GGML / "ggml_linear.cu", r"void run_dense\(")
    row = run_dense[run_dense.index("if (tokens <= 2 || (tokens <= 4 && rows <= 4096)) {") :]
    assert row.index("decode_pdl::dense_decode(type, blocks, codes, ds, rows, k, tokens,") < \
        row.index("dense_decode_kernel<Codec><<<")
    assert run_dense.index("ggml_decode_columns_linear(") < run_dense.index("decode_pdl::dense_decode(")  # T58 first
    swiglu = definition(GGML / "ggml_swiglu.cu", r"void swiglu_decode_launch\(")
    scalar = swiglu[swiglu.index("const auto scalar = [&] {") :]
    assert scalar.index("if (k_quant(Gate) && k_quant(Up) &&") < scalar.index("decode_pdl::swiglu_decode(Gate, g, Up, u,") < \
        scalar.index("swiglu_decode_kernel<Gate, Up, warps>")
    assert swiglu.index("ggml_decode_columns_swiglu(") < swiglu.index("decode_pdl::swiglu_decode(")


def test_fused_kernels_have_a_dependent_instantiation():
    fusion = _read(FUSION_CU)
    for kernel in ("dense_decode_ranges_kernel", "rmsnorm_q8_cta_kernel", "rmsnorm_q8_d2048_kernel"):
        text = definition(FUSION_CU, rf"void {kernel}\(")
        assert code(text[text.index("{") :]).startswith("{ surogate_fork::decode_pdl::enter<Dependent>();"), kernel
    assert fusion.count("launch_maybe_dependent(") == 6  # the helper, the ranges launch, four norm launches
    assert "if (surogate_fork::decode_pdl::enabled()) {" in definition(FUSION_CU, r"void launch_maybe_dependent\(")
    # Every launch goes through the helper, except T82's blocks of several rows: plain, and only when T82 takes
    # the call (they have no dependent form).
    launches = re.findall(r"(\w+)(?:<[^<>;]*>)?\s*<<<", fusion)
    assert launches == ["kernel", "dense_decode_ranges_rows_kernel"], launches
    ranges = code(definition(FUSION_CU, r"bool dense_decode_ranges_launch\("))
    helper, rows = ranges.index("launch_maybe_dependent("), ranges.index("const auto rows_launch")
    assert ranges.index("if (!multi_row) {") < helper < ranges.index("return; }", helper) < rows


def test_switch_default_off_and_documented():
    fork = _read(FORK_CU)
    assert f'switch_value_on(std::getenv("{SWITCH}"))' in fork
    assert "sinfer::pdl::pdl_supported()" in definition(FORK_CU, r"bool enabled\(\) noexcept")
    assert 'return raw != nullptr && std::strcmp(raw, "1") == 0;' in _read(POLICY_H)
    for path in (FORK_H, PERFORMANCE):
        assert SWITCH in _read(path), path
    # Every hook declines before launching when the switch is off.
    for name in ("rmsnorm_cta", "rmsnorm_d2048", "q8_planes", "dense_decode", "swiglu_decode"):
        text = code(definition(FORK_CU, rf"bool {name}\("))
        assert re.search(r"\{ if \(!decode_width\(\w+\)(?: \|\| !norm_block\(block\))? \|\| !enabled\(\)\) \{ return false; \}",
                         text), name
    device = _read(DEVICE_H)
    assert "sinfer::pdl::wait_for_dependencies();\n        sinfer::pdl::trigger_dependents();" in device


def test_gpu_test_covers_every_kind_and_width():
    """What sinfer_fork_decode_pdl_test runs (it cannot run here): the widths and the switch settings."""
    gpu = _read(GPU_TEST)
    cases = definition(GPU_TEST, r"const Case kCases\[\] =")
    tokens = {int(t) for t in re.findall(r"\{\d+, \d+, (\d+), (?:true|false)\}", cases)}
    assert tokens == {1, 2, 3, 4, 8}, tokens  # 4: the dense twin at rows <= 4096; 8: norm and q8 twins
    assert "{1024, 3584, 4, false}" in cases  # every projection of d = 1024 is at most 4096 rows
    fused = definition(GPU_TEST, r"const Case kFusedCases\[\] =")
    assert {int(t) for t in re.findall(r"\{\d+, \d+, (\d+), (?:true|false)\}", fused)} == {1, 2, 4}
    # T62/T63's call sites are reached through the upstream functions they hook, inside a window.
    chain = definition(GPU_TEST, r"struct FusedChain(?= \{)")
    for call in ("fusion::NormQ8Window window(true);", "fusion::rmsnorm_q8(", "gg::ggml_linear_projections(",
                 "gg::ggml_swiglu("):
        assert call in chain, call
    main = definition(GPU_TEST, r"int main\(int argc, char\*\* argv\)")
    assert 'Setting{"0", "0"}, Setting{"1", "0"}, Setting{"0", "1"}, Setting{"1", "1"}' in main
    assert "pdl::Kind::FusedRanges, pdl::Kind::FusedNormQ8" in main
    assert "t89 && fused && supported ? n > 0 : n == 0" in main
    assert "(child.ranges > 0) == fused && (child.norms > 0) == fused" in main
    assert "{kProjections, fused}, {kNormQ8, fused}" in gpu
    # The mixed gate/up pair is admitted up to 4 columns only (swiglu_decode_admits).
    assert "c.tokens > 4 ? GgmlType::Q4_K : GgmlType::Q5_K" in gpu
    assert "if (gate != up && tokens > 4) { return false; }" in _read(GGML / "ggml_swiglu.cu")


def test_build_wiring_and_ledger():
    cmake = _read(FORK_CMAKE)
    assert '"${SUROGATE_FORK_NATIVE_DIR}/serve/decode_pdl.cu"' in cmake
    assert "sinfer_add_op_test(sinfer_fork_decode_pdl_test" in cmake
    assert 'ENVIRONMENT "SUROGATE_FORK_SERVE_DECODE_PDL=1"' in cmake
    assert "add_test(NAME sinfer_fork_decode_pdl_sass_test" in cmake
    ledger = tomllib.loads(_read(LEDGER))
    topics = {t["id"]: t for t in ledger["topic"]}
    topic = topics["T89"]
    assert set(topic["files"]) == {
        "csrc/src/serve/ops/launcher/rmsnorm.cu",
        "csrc/src/serve/ops/linear/ggml/ggml_q8_1.cu",
        "csrc/src/serve/ops/linear/ggml/ggml_linear.cu",
        "csrc/src/serve/ops/linear/ggml/ggml_swiglu.cu",
    }
    for path in topic["fork_files"] + topic["tests"]:
        assert (REPO / path).exists(), path
    assert "default off" in topic["switch"] and SWITCH in topic["switch"]


# ============================================================================================== nvcc
def _nvcc():
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")):
        if root and (Path(root) / "bin/nvcc").exists():
            return Path(root) / "bin/nvcc"
    found = shutil.which("nvcc")
    return Path(found) if found else None


REFERENCE_TU = r"""
#include "ops/kernel/rmsnorm.cuh"
#include "ops/linear/ggml/ggml_dense_decode.cuh"
#include "ops/linear/ggml/ggml_swiglu_decode.cuh"
namespace gg = sinfer::ops::detail::ggml;
using sinfer::ops::RmsEpilogue;
using gg::GgmlType;
template __global__ void gg::dense_decode_kernel<gg::GgmlQ4KPrefill>(const gg::block_q4_K*, const std::int8_t*, const __half2*, int, int, __nv_bfloat16*, bool);
template __global__ void gg::dense_decode_kernel<gg::GgmlQ5KPrefill>(const gg::block_q5_K*, const std::int8_t*, const __half2*, int, int, __nv_bfloat16*, bool);
template __global__ void gg::dense_decode_kernel<gg::GgmlQ6KPrefill>(const gg::block_q6_K*, const std::int8_t*, const __half2*, int, int, __nv_bfloat16*, bool);
#define CTA(E, B, P) template __global__ void sinfer::ops::rmsnorm_cta_bf16x2_kernel<RmsEpilogue::E, B, P>(const __nv_bfloat162*, const __nv_bfloat162*, const __nv_bfloat162*, __nv_bfloat162*, std::int32_t, std::int64_t, float);
CTA(Plain, 512, 8) CTA(Offset, 512, 8) CTA(Plain, 256, 6) CTA(Offset, 256, 6) CTA(Plain, 128, 6) CTA(Offset, 128, 6)
template __global__ void sinfer::ops::rmsnorm_d2048_bf16x2_kernel<RmsEpilogue::Plain>(const __nv_bfloat162*, const __nv_bfloat162*, const __nv_bfloat162*, __nv_bfloat162*, std::int64_t, float);
#define SW(G, U) template __global__ void gg::swiglu_decode_kernel<GgmlType::G, GgmlType::U, 2>(const uint8_t*, const uint8_t*, const int8_t*, const __half2*, int, int, int, __nv_bfloat16*);
SW(Q4_K, Q4_K) SW(Q4_K, Q5_K) SW(Q4_K, Q6_K) SW(Q5_K, Q4_K) SW(Q5_K, Q5_K) SW(Q5_K, Q6_K) SW(Q6_K, Q4_K) SW(Q6_K, Q5_K) SW(Q6_K, Q6_K)
"""

#: twin mangled-name pattern -> upstream mangled-name pattern (cuobjdump names, sm_120a).
PAIRS = (
    [(rf"rmsnorm_cta_twinILN6sinfer3ops11RmsEpilogueE{e}ELi{b}ELi{p}E",
      rf"rmsnorm_cta_bf16x2_kernelILNS0_11RmsEpilogueE{e}ELi{b}ELi{p}E")
     for e in "01" for b, p in (("128", "6"), ("256", "6"), ("512", "8"))]
    + [(r"rmsnorm_d2048_twin", r"rmsnorm_d2048_bf16x2_kernel"), (r"q8_planes_twin", r"quantize_q8_1_planes_kernel")]
    + [(rf"dense_decode_twinIN6sinfer3ops6detail4ggml14Ggml{q}Prefill", rf"dense_decode_kernelINS2_14Ggml{q}Prefill")
       for q in ("Q4K", "Q5K", "Q6K")]
    + [(rf"swiglu_decode_twinILN6sinfer3ops6detail4ggml8GgmlTypeE{g}ELS7_{u}ELi2E",
        rf"swiglu_decode_kernelILNS2_8GgmlTypeE{g}ELS4_{u}ELi2E") for g in "234" for u in "234"]
)

#: Arithmetic and conversion opcodes compared as a multiset (register moves and scheduling may differ).
ARITHMETIC = ("FFMA", "FMUL", "FADD", "MUFU", "FMNMX", "FSETP", "FSEL", "FCHK", "F2I", "F2F", "F2FP", "FRND",
              "I2F", "I2FP", "IDP", "IMAD", "IADD3", "IADD", "LEA", "LOP3", "SHF", "SHFL", "ISETP", "SEL", "HADD2",
              "HMUL2", "LDG", "STG", "LD", "ST", "LDS", "STS", "BAR", "REDG", "ATOMG")


def _compile(nvcc: Path, source: Path, out: Path, *extra: str, archs=("120a",)) -> None:
    gencode = [f"-gencode=arch=compute_{a},code=sm_{a}" for a in archs]
    build = subprocess.run(
        # the flags of sinfer_ops: no --expt-relaxed-constexpr there, so a host-only constexpr call must fail here
        [str(nvcc), "-std=c++20", "-O3", "-DNDEBUG", "-lineinfo", *gencode,
         "-I", str(SERVE), "-I", str(FORK_INCLUDE), *extra, str(source), "-o", str(out)],
        capture_output=True, text=True, timeout=900)
    assert build.returncode == 0, build.stderr[-4000:]


def _sass(nvcc: Path, source: Path, out: Path):
    _compile(nvcc, source, out, "-c")
    dump = subprocess.run([str(nvcc.parent / "cuobjdump"), "-sass", str(out)], capture_output=True, text=True,
                          check=True).stdout
    return check.parse_sass(dump)


def _ptx_bodies(nvcc: Path, source: Path, out: Path) -> dict:
    _compile(nvcc, source, out, "-ptx")
    text = out.read_text(encoding="utf-8")
    bodies = {}
    for part in re.split(r"\n(?=(?:\.visible\s+|\.weak\s+)*\.entry\s)", text)[1:]:
        name = re.search(r"\.entry\s+(\S+?)\s*\(", part).group(1)
        part += "\n"  # the split took the newline after an entry that the next one follows directly
        part = part[: part.find("\n}\n") + 3]
        part = re.sub(r"\n\s*griddepcontrol\.[a-z_]+;", "", part)
        part = re.sub(r"\n\s*\.loc[^\n]*", "", part)
        part = re.sub(r"\n\s*//[^\n]*", "", part)
        part = re.sub(r"_ZZ\w+E\d+(\w+)", r"LOCAL_\1", part)  # function-local shared arrays carry the kernel's name
        part = re.sub(r"\$L__BB\d+_", "L_", part).replace(name, "NAME")
        bodies[name] = part.split("\n", 1)[1]
    return bodies


def _one(items, pattern):
    found = [item for item in items if re.search(pattern, item if isinstance(item, str) else item.name)]
    assert len(found) == 1, (pattern, len(found))
    return found[0]


def _arithmetic(function) -> collections.Counter:
    counts = collections.Counter()
    for ins in function.instructions:
        if ins.base in ARITHMETIC:
            counts[ins.opcode] += 1
    return counts


@pytest.fixture(scope="module")
def nvcc_objects(tmp_path_factory):
    nvcc = _nvcc()
    if nvcc is None:
        pytest.skip("nvcc not found")
    work = tmp_path_factory.mktemp("decode_pdl_nvcc")
    reference = work / "reference.cu"
    reference.write_text(REFERENCE_TU)
    return {
        "nvcc": nvcc,
        "work": work,
        "twins": _sass(nvcc, FORK_CU, work / "twins.o"),
        "reference": _sass(nvcc, reference, work / "reference.o") + _sass(nvcc, GGML / "ggml_q8_1.cu", work / "q8.o"),
        "fusion": _sass(nvcc, FUSION_CU, work / "fusion.o"),
    }


def test_sass_dependent_kernels_pass_the_checker(nvcc_objects):
    twins = nvcc_objects["twins"]
    assert len(twins) == 20, [f.name for f in twins]
    for function in twins:
        result = check.check_function(function, ("R1", "R2"), require_trigger=True)
        assert result.ok, (function.name, result.problems)
    fusion = nvcc_objects["fusion"]
    dependent = [f for f in fusion if re.search(r"Lb1EEEv", f.name)]
    rows = [f for f in fusion if "dense_decode_ranges_rows_kernel" in f.name]  # T82: 7 format sets x 2, 4, 8 rows
    plain = [f for f in fusion if not re.search(r"Lb1EEEv", f.name)]
    assert (len(dependent), len(plain), len(rows)) == (14, 14 + 21, 21)
    assert not any(f in dependent for f in rows)
    for function in dependent:
        result = check.check_function(function, ("R1", "R2"), require_trigger=True)
        assert result.ok, (function.name, result.problems)
    for function in plain:
        assert not any(i.opcode in (check.WAIT, check.TRIGGER) for i in function.instructions), function.name


def test_sass_checker_run_of_the_serve_build(nvcc_objects):
    """sm_90a (an H100 runs the twins too) and the serve archive's flags and architectures: one fat object per TU,
    archived as sinfer_ops archives them, checked with the arguments of ctest's sinfer_fork_decode_pdl_sass_test."""
    nvcc, work = nvcc_objects["nvcc"], nvcc_objects["work"]
    serve_flags = ("--expt-extended-lambda", "-Xcompiler=-fPIC", "--compress-mode=size", "-c")
    objects = []
    for source in (FORK_CU, FUSION_CU):
        out = work / f"{source.stem}.fat.o"
        _compile(nvcc, source, out, *serve_flags, archs=("89", "90a", "120a"))
        objects.append(out)
    archive = work / "libops.a"
    subprocess.run(["ar", "rcs", str(archive), *map(str, objects)], check=True)
    cmake = _read(FORK_CMAKE)
    block = cmake[cmake.index("add_test(NAME sinfer_fork_decode_pdl_sass_test") :]
    block = block[: block.index("COMMAND_EXPAND_LISTS)")]  # this add_test alone; T145's follows it
    assert f'--select "{SASS_SELECT}"' in block
    assert "--min-arch 90 --expect-per-arch 34 --require-trigger" in block
    assert block.count("$<FILTER:$<TARGET_OBJECTS:sinfer_ops>,INCLUDE,") == 2  # one argument per object
    args = ["--select", SASS_SELECT, "--min-arch", "90", "--expect-per-arch", "34", "--require-trigger", "--list",
            "--cuobjdump", str(nvcc.parent / "cuobjdump")]
    for inputs in (objects, [archive]):
        result = subprocess.run(["python3", "-I", str(CHECKER), *args, *map(str, inputs)], capture_output=True,
                                text=True, timeout=300)
        assert result.returncode == 0, result.stdout[-4000:]
        assert "ok   sm_90: 34 functions" in result.stdout and "ok   sm_120: 34 functions" in result.stdout
        assert "68 functions checked, 0 failures" in result.stdout
    # Without --min-arch the sm_89 copies (the prologue compiles to nothing there) fail, as they should.
    unfiltered = subprocess.run(["python3", "-I", str(CHECKER), "--select", SASS_SELECT, "--cuobjdump",
                                 str(nvcc.parent / "cuobjdump"), str(archive)], capture_output=True, text=True,
                                timeout=300)
    assert unfiltered.returncode == 1 and "102 functions checked, 34 failures" in unfiltered.stdout


def test_sass_twins_do_upstreams_arithmetic(nvcc_objects):
    twins, reference = nvcc_objects["twins"], nvcc_objects["reference"]
    for twin_pattern, upstream_pattern in PAIRS:
        twin, upstream = _one(twins, twin_pattern), _one(reference, upstream_pattern)
        assert _arithmetic(twin) == _arithmetic(upstream), (twin_pattern, _arithmetic(twin) - _arithmetic(upstream),
                                                            _arithmetic(upstream) - _arithmetic(twin))
        assert sum(i.opcode == check.WAIT for i in twin.instructions) == 1
        assert not any(i.base in ("LDL", "STL") for i in twin.instructions), f"{twin.name} uses local memory"


def test_ptx_twins_equal_upstream(nvcc_objects):
    nvcc, work = nvcc_objects["nvcc"], nvcc_objects["work"]
    twins = _ptx_bodies(nvcc, FORK_CU, work / "twins.ptx")
    reference = work / "reference.cu"
    upstream = _ptx_bodies(nvcc, reference, work / "reference.ptx")
    upstream.update(_ptx_bodies(nvcc, GGML / "ggml_q8_1.cu", work / "q8.ptx"))
    for twin_pattern, upstream_pattern in PAIRS:
        twin_body = twins[_one(twins, twin_pattern)].rstrip()
        upstream_body = upstream[_one(upstream, upstream_pattern)].rstrip()
        assert twin_body == upstream_body, twin_pattern


def test_planted_fixture_rebuilds_to_the_same_results(nvcc_objects):
    functions = _sass(nvcc_objects["nvcc"], FIXTURES / "planted.cu", nvcc_objects["work"] / "planted.o")
    dump = "\n".join(
        [f"\t\tFunction : {f.name}" + "".join(f"\n        /*{i.address:04x}*/ {i.text} ;" for i in f.instructions)
         for f in functions])
    _check_planted(dump)


def test_sass_checker_catches_a_misplaced_wait_in_a_twin(nvcc_objects):
    """Mutations of decode_pdl.cu: the checker must fail the twins they break, and only those."""
    text = _read(FORK_CU)
    dense = definition(FORK_CU, r"void\s+dense_decode_twin\(")
    q8 = definition(FORK_CU, r"void q8_planes_twin\(")
    swiglu = definition(FORK_CU, r"void swiglu_decode_twin\(")
    # dense: the wait after the early return (R2); q8: after its first store (R1); swiglu: no wait at all.
    late_exit = dense.replace("    enter<true>();\n", "").replace(
        "if (row >= rows) { return; }", "if (row >= rows) { return; }\n    enter<true>();")
    # (After the codes store, not after the activation load: the compiler may sink a load of a const
    # __restrict__ pointer past the wait's memory clobber, which is safe; a store it may not move.)
    late_load = q8.replace("    enter<true>();\n", "").replace(
        "codes[static_cast<std::size_t>(t) * k + i0] = q;", "codes[static_cast<std::size_t>(t) * k + i0] = q;\n    enter<true>();")
    no_wait = swiglu.replace("enter<true>();", "sinfer::pdl::trigger_dependents();")
    for before, after in ((dense, late_exit), (q8, late_load), (swiglu, no_wait)):
        assert after != before
        text = text.replace(before, after)
    mutated = nvcc_objects["work"] / "decode_pdl_mutated.cu"
    mutated.write_text(text)
    functions = _sass(nvcc_objects["nvcc"], mutated, nvcc_objects["work"] / "decode_pdl_mutated.o")
    assert len(functions) == 20
    for function in functions:
        failed = {p.split()[0] for p in check.check_function(function, ("R1", "R2"), True).problems}
        if "dense_decode_twin" in function.name:
            assert "R2" in failed, function.name
        elif "q8_planes_twin" in function.name:
            assert "R1" in failed, function.name
        elif "swiglu_decode_twin" in function.name:
            assert {"R1", "R2"} <= failed, function.name
        else:
            assert not failed, function.name
