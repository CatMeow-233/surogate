"""Ledger topic T145 (programmatic dependent launch of the one-token NVFP4 GEMVs), runnable without a GPU.

With SUROGATE_FORK_SERVE_NVFP4_DECODE_PDL=1 (or 2) the one-token NVFP4 GEMV kernels are launched as programmatic
dependents of the kernel before them; each is upstream's kernel behind a prologue that (in mode 2) prefetches the
code bytes of its warp's weight rows to L2 and then waits and triggers (surogate_fork/nvfp4_decode_pdl.h states the
ordering argument). What runs here:

1. fork/native/tests/host/nvfp4_decode_pdl_check.cpp (host C++): the switch values, the prefetch steps cover every
   L2 line of a row at every alignment, and the prefetch row mapping is the upstream kernels' row mapping and covers
   every row of a grid exactly once.
2. Source pins: the twins' bodies are the upstream bodies (text equality once the prologue is removed), the upstream
   kernels are pinned by digest, every hook passes the arguments of the plain launch it replaces and sits right
   before it, the prefetch reads only the `codes` parameter (a planted prefetch of the activation is caught), the
   switch is documented and off by default, the build wiring, the GPU test's settings and the ledger.
3. With nvcc found (CUDA_HOME, CUDA_PATH, PATH): the six upstream TUs compile for sm_90a and sm_120a with the twins;
   fork/tools/pdl_sass_check.py passes every twin (R1, R2, R3) with the arguments of ctest's
   sinfer_fork_nvfp4_decode_pdl_sass_test; the plain kernels hold no PDL or prefetch instruction; the Wait twins hold
   no prefetch and the Prefetch twins hold CCTL.E.PF2 before the wait only; the Wait twins' PTX equals the upstream
   kernels' once the two griddepcontrol instructions and the extra parameter are removed; both forms keep the upstream kernels' arithmetic,
   no local memory; and a twin mutated to load the activation before its wait fails R1.

A failing digest means upstream changed a kernel a twin copies: re-copy it into
fork/native/include/surogate_fork/nvfp4_decode_pdl.cuh, then update the digest here. GPU behaviour (bits, launch
counts, time) is unverified here: sinfer_fork_nvfp4_decode_pdl_test (fork/native/tests/test-fork-nvfp4-decode-pdl.cpp)
and fork/docs/performance.md give the RTX 5090 checks.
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
OPS = SERVE / "ops"
FORK_INCLUDE = REPO / "fork/native/include"
DEVICE_H = FORK_INCLUDE / "surogate_fork/nvfp4_decode_pdl.cuh"
FORK_H = FORK_INCLUDE / "surogate_fork/nvfp4_decode_pdl.h"
POLICY_H = FORK_INCLUDE / "surogate_fork/nvfp4_decode_pdl_policy.h"
FORK_CU = REPO / "fork/native/serve/nvfp4_decode_pdl.cu"
HOST_CHECK = REPO / "fork/native/tests/host/nvfp4_decode_pdl_check.cpp"
GPU_TEST = REPO / "fork/native/tests/test-fork-nvfp4-decode-pdl.cpp"
FORK_CMAKE = REPO / "fork/native/cmake/fork_native.cmake"
LEDGER = REPO / "fork/patches/ledger.toml"
PERFORMANCE = REPO / "fork/docs/performance.md"
SYNC = REPO / "fork/docs/sync.md"
EXPERIMENTS = REPO / "fork/card/experiments.toml"
CHECKER = REPO / "fork/tools/pdl_sass_check.py"
SWITCH = "SUROGATE_FORK_SERVE_NVFP4_DECODE_PDL"
#: The functions ctest's sinfer_fork_nvfp4_decode_pdl_sass_test checks in the serve build (fork_native.cmake).
SASS_SELECT = "^_ZN13surogate_fork16nvfp4_decode_pdl.*_twinI"

HOST_CASES = ["switch_values", "prefetch_lines", "gemv_rows", "swiglu_rows", "kinds"]

GEMV_CUH = OPS / "linear/nvfp4/nvfp4_gemv.cuh"
SWIGLU_CU = OPS / "linear_swiglu/nvfp4/nvfp4_linear_swiglu_decode.cu"
#: twin -> (upstream file, upstream signature, twin signature, prologue call, digest of the upstream kernel at
#: 430dbedc; comments dropped, whitespace collapsed, as test_decode_pdl.py digests T89's kernels).
TWINS = {
    "gemv": (GEMV_CUH, r"void nvfp4_gemv_kernel\(", r"void nvfp4_gemv_twin\(",
             "gemv_enter<Prefetch, Geometry, Schedule>(prefetch_codes);", "c8c348f3b5f9e308"),
    "swiglu": (SWIGLU_CU, r"void nvfp4_linear_swiglu_decode_kernel\(", r"void nvfp4_swiglu_gemv_twin\(",
               "swiglu_enter<Prefetch, Geometry, Schedule, kIntermediate>(prefetch_codes);", "5116e788a712e7fa"),
}

#: upstream TU -> (hook calls, twin instantiations per architecture: kernels x {Wait, Prefetch}).
HOOKED = {
    OPS / "linear/nvfp4/nvfp4_gemv.cu": (2, 60),
    OPS / "attn_input_proj/nvfp4/nvfp4_attn_input_decode.cu": (1, 4),
    OPS / "gdn_input_proj/nvfp4/nvfp4_gdn_input_decode.cu": (1, 4),
    OPS / "gdn_input_proj/nvfp4/nvfp4_gdn_snapshot_decode.cu": (1, 2),
    OPS / "linear_add/nvfp4/nvfp4_linear_add_decode.cu": (1, 8),
    SWIGLU_CU: (1, 2),
}
TWINS_PER_ARCH = sum(n for _, n in HOOKED.values())


def load_checker():
    spec = importlib.util.spec_from_file_location("pdl_sass_check", CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = load_checker()


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _balanced(text: str, start: int, open_char: str, close_char: str) -> int:
    """Index one past the bracket that closes the one at `start`."""
    depth = 0
    for j in range(start, len(text)):
        if text[j] == open_char:
            depth += 1
        elif text[j] == close_char:
            depth -= 1
            if depth == 0:
                return j + 1
    raise AssertionError("unbalanced brackets")


def definition(path: Path, signature: str, text: str = None) -> str:
    """The text from `signature` to the closing brace of the body that follows it."""
    text = _read(path) if text is None else text
    match = re.search(signature, text)
    assert match, f"{path}: {signature!r} not found"
    return text[match.start() : _balanced(text, text.index("{", match.end()), "{", "}")]


def code(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"//[^\n]*", "", text)).strip()


def digest(text: str) -> str:
    return hashlib.sha256(code(text).encode()).hexdigest()[:16]


def body(text: str) -> str:
    return code(text[text.index("{") :])


def _args(call: str) -> list:
    """The top-level comma-separated arguments of the first parenthesised list in `call`."""
    start = call.index("(")
    inner = call[start + 1 : _balanced(call, start, "(", ")") - 1]
    parts, depth, current = [], 0, ""
    for ch in inner:
        if ch in "([{":
            depth += 1
        if ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += ch
    parts.append(current)
    return [re.sub(r"\s*::\s*", "::", code(part)) for part in parts]  # clang-format may break after "std::"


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
    binary = tmp_path_factory.mktemp("nvfp4_decode_pdl") / "check"
    build = subprocess.run([cxx, "-std=c++20", "-O2", "-Wall", "-Werror", "-I", str(FORK_INCLUDE), str(HOST_CHECK),
                            "-o", str(binary)], capture_output=True, text=True)
    if build.returncode != 0 and "c++20" in build.stderr:
        pytest.skip("compiler without C++20")
    assert build.returncode == 0, build.stderr
    return binary


@pytest.mark.parametrize("case", HOST_CASES)
def test_host_check(host_check, case):
    run = subprocess.run([str(host_check), case], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0 and f"PASS {case}" in run.stdout, run.stdout + run.stderr


def test_host_check_lists_every_case(host_check):
    run = subprocess.run([str(host_check), "--list"], capture_output=True, text=True, timeout=60)
    assert run.stdout.split() == HOST_CASES


# ============================================================================================== source pins
@pytest.mark.parametrize("name", sorted(TWINS))
def test_twin_bodies_are_the_upstream_bodies(name):
    upstream_path, upstream_sig, twin_sig, prologue_call, expected = TWINS[name]
    upstream = definition(upstream_path, upstream_sig)
    assert digest(upstream) == expected, (
        f"{upstream_path.relative_to(REPO)}: the kernel the {name} twin copies changed upstream; re-copy it into "
        f"{DEVICE_H.relative_to(REPO)}, then update the digest")
    twin = definition(DEVICE_H, twin_sig)
    statements = body(twin)
    prologue = re.match(r"\{ using namespace sinfer::ops; using namespace sinfer::ops::detail; " + re.escape(prologue_call)
                        + " ", statements)
    assert prologue, f"{name}: the twin must open with its using-directives and {prologue_call}"
    assert "{ " + statements[prologue.end() :] == body(upstream), f"{name}: the twin body differs from upstream's"
    # The parameters are upstream's, and one more: the copy of the codes pointer the prefetch reads.
    assert _args(twin[twin.index("(") :]) == [*_args(upstream[upstream.index("(") :]),
                                              "const std::uint8_t* prefetch_codes"], name


def test_twin_launch_bounds_are_upstreams():
    gemv = _read(GEMV_CUH)
    assert "__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void nvfp4_gemv_kernel(" in gemv
    swiglu = code(_read(SWIGLU_CU))
    assert "__global__ __launch_bounds__( Schedule::kThreads, Schedule:: kMinBlocksPerSm) void nvfp4_linear_swiglu_decode_kernel(" in swiglu
    device = _read(DEVICE_H)
    assert device.count("__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void nvfp4_") == 2
    assert device.count("dim3(Schedule::kThreads), 0, stream}") == 2  # both hooks launch upstream's block


def test_prologue_waits_and_prefetches_only_the_codes():
    device = _read(DEVICE_H)
    for enter in (r"void gemv_enter\(", r"void swiglu_enter\("):
        text = code(definition(DEVICE_H, enter))
        assert text.endswith("decode_pdl::enter<true>(); }"), enter  # the wait is the prologue's last statement
        assert "if constexpr (Prefetch) {" in text
    assert prefetch_sources(device) == {"codes", "prefetch_codes"}
    # The planted mistake: a prefetch of the activation instead of the codes is caught.
    planted = device.replace("gemv_enter<Prefetch, Geometry, Schedule>(prefetch_codes);",
                             "gemv_enter<Prefetch, Geometry, Schedule>(reinterpret_cast<const std::uint8_t*>(x));", 1)
    assert planted != device and prefetch_sources(planted) != {"codes", "prefetch_codes"}
    # prefetch_codes is the codes pointer: both hooks pass `codes` again as the twins' last argument.
    assert device.count("kernel, x, codes, scales, inverse_weight_divisor, epilogue, output, codes));") == 1
    assert device.count("kernel, x, codes, scales, inverse_weight_divisor, out, codes));") == 1
    # Inside the twins the asm sees only that copy, never a pointer derived from `codes` (which would cost the
    # body's code loads their read-only LDG.*.CONSTANT form: test_sass_forms_and_arithmetic compares opcodes).
    for twin_sig in (r"void nvfp4_gemv_twin\(", r"void nvfp4_swiglu_gemv_twin\("):
        assert "(prefetch_codes);" in definition(DEVICE_H, twin_sig)
    # The prefetch instruction is issued in one place, from prefetch_rows only.
    assert device.count('asm volatile("prefetch.global.L2 [%0];" : : "l"(address));') == 1
    assert len(re.findall(r"\bprefetch_l2\(", device)) == 3  # the definition and prefetch_rows' two calls
    assert "decode_pdl::enter<true>();" in definition(DEVICE_H, r"void gemv_enter\(")
    t89 = _read(FORK_INCLUDE / "surogate_fork/decode_pdl.cuh")
    assert "sinfer::pdl::wait_for_dependencies();\n        sinfer::pdl::trigger_dependents();" in t89


def prefetch_sources(device: str) -> set:
    """The first argument of every prefetch_rows call (in the *_enter functions: their parameter `codes`), and the
    argument each twin passes to its *_enter call."""
    calls = []
    for match in re.finditer(r"\b(?:prefetch_rows|gemv_enter|swiglu_enter)<[^;{]*?>\(", device):
        call = device[match.start() : _balanced(device, match.end() - 1, "(", ")")]
        if re.match(r"\w+<[^;{]*?>\(const ", call):
            continue  # a definition's parameter list, not a call
        calls.append(_args(call[call.index(">(") + 1 :])[0])
    return set(calls)


def _hook_and_launch(text: str):
    """[(hook call text, plain launch text)] in file order."""
    pairs = []
    for match in re.finditer(r"surogate_fork::nvfp4_decode_pdl::(?:gemv|swiglu_gemv)<", text):
        hook = text[match.start() : _balanced(text, text.index("(", match.end()), "(", ")")]
        rest = text[match.start() + len(hook) :]
        launch_at = re.search(r"\w+(?:<[^;{}]*?>)?\s*<<<", rest)
        assert launch_at, "no plain launch after the hook"
        between = rest[: launch_at.start()]
        assert code(between) == ") { return; }", f"the hook is not right before its launch: {between!r}"
        launch = rest[launch_at.start() :]
        launch = launch[: _balanced(launch, launch.index("(", launch.index(">>>")), "(", ")")]
        pairs.append((hook, launch))
    return pairs


@pytest.mark.parametrize("path", sorted(HOOKED), ids=lambda p: p.stem)
def test_upstream_hooks(path):
    text = _read(path)
    calls, _ = HOOKED[path]
    assert len(re.findall(r'#include "surogate_fork/nvfp4_decode_pdl.cuh" // fork ledger T145\n', text)) == 1
    assert text.count("surogate_fork::nvfp4_decode_pdl::") == calls
    assert text.count("fork ledger T145") == calls + 1
    assert text.count("// fork ledger T145: dependent launch, SUROGATE_FORK_SERVE_NVFP4_DECODE_PDL (default off)") == calls
    pairs = _hook_and_launch(text)
    assert len(pairs) == calls
    for hook, launch in pairs:
        hook_args = _args(hook)
        grid = code(launch[launch.index("<<<") + 3 : launch.index(">>>")]).split(", ")
        launch_args = _args(launch[launch.index(">>>") :])
        assert grid[1:] == ["Schedule::kThreads", "0", "stream"], grid  # the twin launches with this block
        assert hook_args == [grid[0], *launch_args, "stream"], (hook_args, grid, launch_args)
        # The template arguments are the plain launch's Geometry and Schedule (and kIntermediate for SwiGLU).
        template = code(hook[hook.index("<") + 1 : hook.index(">(")])
        if "nvfp4_gemv_kernel<" in launch:
            assert template == code(launch[launch.index("<") + 1 : launch.index(">")]) == "Geometry, Schedule"
        else:
            assert "nvfp4_linear_swiglu_decode_kernel<<<" in launch and template == "Geometry, Schedule, kIntermediate"


def test_every_one_token_gemv_launch_is_hooked():
    """Every launch of the two kernels in the decode TUs has its hook; the small-T, W4A4 and T46 routes have none."""
    for path in sorted(OPS.rglob("*.cu")):
        text = _read(path)
        launches = len(re.findall(r"nvfp4_gemv_kernel<Geometry, Schedule><<<|nvfp4_linear_swiglu_decode_kernel<<<", text))
        hooks = text.count("surogate_fork::nvfp4_decode_pdl::")
        assert hooks == launches, path
        if launches:
            assert path in HOOKED, path


def test_switch_default_off_and_documented():
    fork = _read(FORK_CU)
    assert "const char* raw = std::getenv(kSwitch);" in fork
    assert "if (!parse_mode(raw, requested)) {\n        throw std::invalid_argument(" in fork
    assert "if (!sinfer::pdl::pdl_supported()) {" in fork
    assert "static const Mode selected = read_mode();" in fork
    assert fork.count('std::fprintf(stderr,\n                     "[fork T145]') == 1
    assert fork.count('std::fprintf(stderr,\n                 "[fork T145]') == 1
    policy = _read(POLICY_H)
    assert f'inline constexpr const char* kSwitch = "{SWITCH}";' in policy
    assert 'if (raw == nullptr || raw[0] == \'\\0\' || std::strcmp(raw, "0") == 0) {' in policy
    for path in (FORK_H, PERFORMANCE, SYNC):
        assert SWITCH in _read(path), path
    # Each hook declines before launching when the mode is Off.
    for hook in (r"bool gemv\(", r"bool swiglu_gemv\("):
        text = code(definition(DEVICE_H, hook))
        assert text.index("if (selected == Mode::Off) { return false; }") < text.index("launch_dependent(")


def test_gpu_test_covers_every_setting_and_kind():
    gpu = _read(GPU_TEST)
    main = definition(GPU_TEST, r"int main\(int argc, char\*\* argv\)")
    assert ('Setting{"0", "0"}, Setting{"0", "1"}, Setting{"0", "2"}, Setting{"1", "0"},\n'
            '                                  Setting{"1", "1"}, Setting{"1", "2"}') in main
    assert "child.bytes == reference.bytes" in main
    run = definition(GPU_TEST, r"void run\(cudaStream_t stream\)")
    for call in ("nvfp4_attn_input_decode_launch(", "nvfp4_linear_add_decode_launch(", "nvfp4_gdn_input_decode_launch(",
                 "launch_nvfp4_decode(tn, up.weight", "launch_nvfp4_decode(tn, generic.weight",
                 "nvfp4_linear_swiglu_decode_launch(", "sinfer::ops::rmsnorm("):
        assert call in run, call
    # The weight shapes reach the hooked routes: the 2560 family, a generic K, the 27B's gate|up and down.
    for shape in ("random_weight(10240, 2560", "random_weight(2560, 4096", "random_weight(12288, 2560",
                  "random_weight(18432, 2560", "random_weight(2560, 9216", "random_weight(2048, 2560",
                  "random_weight(34816, 5120", "random_weight(5120, 17408"):
        assert shape in gpu, shape
    assert "cudaStreamBeginCapture" in gpu and "for (int replay = 0; replay < 8; ++replay)" in gpu


def test_build_wiring_and_ledger():
    cmake = _read(FORK_CMAKE)
    assert '"${SUROGATE_FORK_NATIVE_DIR}/serve/nvfp4_decode_pdl.cu"' in cmake
    assert "sinfer_add_op_test(sinfer_fork_nvfp4_decode_pdl_test" in cmake
    block = cmake[cmake.index("add_test(NAME sinfer_fork_nvfp4_decode_pdl_sass_test") :]
    block = block[: block.index("endif()")]
    assert f'--select "{SASS_SELECT}"' in block
    assert f"--min-arch 90 --expect-per-arch {TWINS_PER_ARCH} --require-trigger" in block
    for path in HOOKED:
        assert f"INCLUDE,/{path.stem}\\\\.cu\\\\.o$>" in block, path
    ledger = tomllib.loads(_read(LEDGER))
    topic = {t["id"]: t for t in ledger["topic"]}["T145"]
    assert set(topic["files"]) == {str(p.relative_to(REPO)) for p in HOOKED}
    for path in topic["fork_files"] + topic["tests"]:
        assert (REPO / path).exists(), path
    assert "default off" in topic["switch"] and SWITCH in topic["switch"]
    experiments = _read(EXPERIMENTS)
    assert 'topic = "T145"' in experiments


def _t145_section() -> str:
    text = _read(PERFORMANCE)
    start = text.index("## NVFP4 单 token GEMV 的依赖启动（ledger T145）")
    end = text.index("\n## ", start + 1)
    return text[start:end]


def test_gdn_input_projection_has_no_norm_twin_predecessor():
    """The edge account matches the code: on nvfp4-all a GDN layer's input norm is the fused gating kernel,
    which is launched plainly (no T89 twin, no trigger), so only attention input norms and post norms
    precede a GEMV twin."""
    variant = _read(SERVE / "targets/qwen3_5/impl/variant.cpp")
    control = variant[variant.index("::gdn_norm_control_projection(") :]
    control = control[: control.index("\nvoid Variant::post_mixer(")]
    quantized = control[control.index("if (const auto* split =") :]
    assert "ops::gdn_norm_gating_proj(" in quantized and "ops::rmsnorm(" not in quantized
    wrapper = _read(OPS / "wrapper/gdn_gating_proj.cpp")
    for root in (OPS / "gdn_gating_proj", OPS / "wrapper/gdn_gating_proj.cpp"):
        files = [root] if root.is_file() else sorted(root.rglob("*.c*"))
        for path in files:
            body = _read(path)
            assert "launch_dependent" not in body and "griddepcontrol" not in body and "fork ledger" not in body, path
    assert "bf16_gdn_gating_proj_generic_launch" in wrapper
    section = _t145_section()
    assert "128 条" not in section and "0.06–0.19" not in section
    assert "共 80 条" in section and "gdn_norm_gating_proj" in section
    card = {e["id"]: e for e in tomllib.loads(_read(EXPERIMENTS))["experiment"]}["T145-{m}-p{p}"]
    assert "0.06–0.19" not in card["pass"] and "80 条" in card["pass"]
    assert "0.06" not in _read(LEDGER).split('id = "T145"')[1].split("[[topic]]")[0]


def test_card_models_reach_the_hooks():
    """q8b-nvfp4 cannot load (the Qwen3 target takes groupwise-int only), and generic NVFP4 shapes at T=1
    leave linear_add on W4A4: the T145 rows run the 27B and the hidden-2560 4B instead."""
    package = _read(SERVE / "targets/qwen3/impl/package.cpp")
    assert 'identity.weights_id == "groupwise-int"' in package and "nvfp4" not in package.lower()
    plan = _read(OPS / "linear_add/nvfp4/nvfp4_linear_add_plan.cpp")
    assert "tokens == 1 && is_nvfp4_gemv_only_problem(output_rows, input_rows)" in plan
    assert "if (is_nvfp4_generic_problem(output_rows, input_rows)) { return Nvfp4LinearAddRoute::W4A4; }" in plan
    card = tomllib.loads(_read(EXPERIMENTS))
    rows = {e["id"]: e for e in card["experiment"]}["T145-{m}-p{p}"]
    assert rows["matrix"]["m"] == ["s27b-nvfp4", "q35-4b-nvfp4"]
    assert "2560" in card["input"]["q35-4b-nvfp4"]["desc"]
    section = _t145_section()
    assert "Qwen3-8B NVFP4（通用形状" not in section and "Qwen3.5-4B NVFP4（hidden 2560" in section


def test_prefetch_in_every_cta_is_documented():
    """The prologue prefetches in every CTA (no blockIdx test), so the docs must not credit the first wave only."""
    device = _read(DEVICE_H)
    for enter in ("gemv_enter(", "swiglu_enter("):
        body = device[device.index(f"__device__ __forceinline__ void {enter}") :]
        body = body[body.index("if constexpr (Prefetch) {") + 1 : body.index("decode_pdl::enter<true>();")]
        # The only branch is the compile-time mode: no CTA-dependent condition guards prefetch_rows.
        assert "prefetch_rows<" in body and "if (" not in body and "?" not in body, enter
    section = _t145_section()
    assert "第一批 block 的权重行同时流进 L2" not in section and "每个 block 都发" in section
    assert "every CTA" in _read(LEDGER).split('id = "T145"')[1].split("[[topic]]")[0]



# ============================================================================================== nvcc
def _nvcc():
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")):
        if root and (Path(root) / "bin/nvcc").exists():
            return Path(root) / "bin/nvcc"
    found = shutil.which("nvcc")
    return Path(found) if found else None


def _compile(nvcc: Path, source: Path, out: Path, *extra: str, archs=("120a",), first_include: Path = None) -> None:
    gencode = [f"-gencode=arch=compute_{a},code=sm_{a}" for a in archs]
    third_party = SERVE.parent / "third_party"
    first = ["-I", str(first_include)] if first_include is not None else []
    build = subprocess.run(
        # the flags of sinfer_ops: no --expt-relaxed-constexpr there, so a host-only constexpr call must fail here
        [str(nvcc), "-std=c++20", "-O3", "-DNDEBUG", "-lineinfo", *gencode, "-Xcompiler=-fPIC", "--compress-mode=size",
         *first, "-I", str(SERVE), "-I", str(third_party), "-I", str(FORK_INCLUDE), *extra, "-x", "cu", str(source),
         "-o", str(out)],
        capture_output=True, text=True, timeout=1800)
    assert build.returncode == 0, build.stderr[-4000:]


def _sass(nvcc: Path, path: Path):
    dump = subprocess.run([str(nvcc.parent / "cuobjdump"), "-sass", str(path)], capture_output=True, text=True,
                          check=True).stdout
    return check.parse_sass(dump)


def _ptx_bodies(nvcc: Path, source: Path, out: Path) -> dict:
    _compile(nvcc, source, out, "-ptx")
    text = out.read_text(encoding="utf-8")
    bodies = {}
    for part in re.split(r"\n(?=(?:\.visible\s+|\.weak\s+)*\.entry\s)", text)[1:]:
        name = re.search(r"\.entry\s+(\S+?)\s*\(", part).group(1)
        part += "\n"
        part = part[: part.find("\n}\n") + 3]
        part = re.sub(r"\n\s*griddepcontrol\.[a-z_]+;", "", part)
        part = re.sub(r"\n\s*\.loc[^\n]*", "", part)
        part = re.sub(r"\n\s*//[^\n]*", "", part)
        part = re.sub(r"_ZZ\w+E\d+(\w+)", r"LOCAL_\1", part)
        part = re.sub(r"\$L__BB\d+_", "L_", part).replace(name, "NAME")
        bodies[name] = part.split("\n", 1)[1]
    return bodies


def _demangle(names):
    tool = shutil.which("c++filt")
    if tool is None:
        pytest.skip("c++filt not found")
    out = subprocess.run([tool], input="\n".join(names), capture_output=True, text=True, check=True).stdout
    return dict(zip(names, out.splitlines()))


def _upstream_of(demangled: str) -> str:
    """The demangled name of the upstream kernel a twin copies."""
    match = re.match(r"void surogate_fork::nvfp4_decode_pdl::(nvfp4_gemv_twin|nvfp4_swiglu_gemv_twin)<(?:true|false), (.*)$",
                     demangled)
    assert match, demangled
    if match.group(1) == "nvfp4_gemv_twin":
        # The twin's last parameter, prefetch_codes, is not upstream's.
        rest = re.sub(r", unsigned char const\*\)$", ")", match.group(2))
        assert rest != match.group(2), demangled
        return "void sinfer::ops::detail::nvfp4_gemv_kernel<" + rest
    return "nvfp4_linear_swiglu_decode_kernel"


ARITHMETIC = ("FFMA", "FMUL", "FADD", "MUFU", "FMNMX", "FSETP", "FSEL", "F2F", "F2FP", "I2F", "HADD2", "HMUL2",
              "SHFL", "LDG", "STG", "LDS", "STS", "BAR", "REDG", "ATOMG")


def _arithmetic(function) -> collections.Counter:
    return collections.Counter(ins.opcode for ins in function.instructions if ins.base in ARITHMETIC)


@pytest.fixture(scope="module")
def nvcc_objects(tmp_path_factory):
    nvcc = _nvcc()
    if nvcc is None:
        pytest.skip("nvcc not found")
    work = tmp_path_factory.mktemp("nvfp4_decode_pdl_nvcc")
    objects, functions = [], {}
    for path in sorted(HOOKED):
        out = work / f"{path.stem}.o"
        _compile(nvcc, path, out, "-c", archs=("90a", "120a"))
        objects.append(out)
        functions[path] = _sass(nvcc, out)
    return {"nvcc": nvcc, "work": work, "objects": objects, "functions": functions}


def test_sass_checker_run_of_the_serve_build(nvcc_objects):
    """The arguments of ctest's sinfer_fork_nvfp4_decode_pdl_sass_test, on the six TUs built for sm_90a and sm_120a."""
    nvcc, objects = nvcc_objects["nvcc"], nvcc_objects["objects"]
    archive = nvcc_objects["work"] / "libops.a"
    subprocess.run(["ar", "rcs", str(archive), *map(str, objects)], check=True)
    args = ["--select", SASS_SELECT, "--min-arch", "90", "--expect-per-arch", str(TWINS_PER_ARCH), "--require-trigger",
            "--list", "--cuobjdump", str(nvcc.parent / "cuobjdump")]
    for inputs in (objects, [archive]):
        result = subprocess.run(["python3", "-I", str(CHECKER), *args, *map(str, inputs)], capture_output=True,
                                text=True, timeout=600)
        assert result.returncode == 0, result.stdout[-4000:]
        assert f"ok   sm_90: {TWINS_PER_ARCH} functions" in result.stdout
        assert f"ok   sm_120: {TWINS_PER_ARCH} functions" in result.stdout
        assert f"{2 * TWINS_PER_ARCH} functions checked, 0 failures" in result.stdout


def test_sass_forms_and_arithmetic(nvcc_objects):
    for path, functions in nvcc_objects["functions"].items():
        twins = [f for f in functions if "nvfp4_decode_pdl" in f.name and "_twinI" in f.name]
        plain = [f for f in functions if f not in twins]
        assert len(twins) == 2 * HOOKED[path][1], (path, len(twins))  # two architectures
        for function in plain:  # upstream's kernels: no PDL, no prefetch
            assert not any(i.opcode in (check.WAIT, check.TRIGGER) or i.base == "CCTL" for i in function.instructions), \
                function.name
        names = _demangle([f.name for f in functions])
        by_arch = collections.defaultdict(dict)
        for function in plain:
            demangled = names[function.name]
            key = "nvfp4_linear_swiglu_decode_kernel" if "nvfp4_linear_swiglu_decode_kernel" in demangled else \
                re.sub(r"\(anonymous namespace\)::", "", demangled)
            by_arch[function.arch][key] = function
        for twin in twins:
            prefetch = "_twinILb1E" in twin.name
            first_wait = next(n for n, i in enumerate(twin.instructions) if i.opcode == check.WAIT)
            cctl = [n for n, i in enumerate(twin.instructions) if i.base == "CCTL"]
            if prefetch:
                assert cctl and all(n < first_wait for n in cctl), twin.name
                assert {twin.instructions[n].opcode for n in cctl} == {"CCTL.E.PF2"}, twin.name
            else:
                assert not cctl, twin.name
            assert sum(i.opcode == check.WAIT for i in twin.instructions) == 1, twin.name
            assert not any(i.base in ("LDL", "STL") for i in twin.instructions), f"{twin.name} uses local memory"
            upstream_key = re.sub(r"\(anonymous namespace\)::", "", _upstream_of(names[twin.name]))
            upstream = by_arch[twin.arch][upstream_key]
            assert _arithmetic(twin) == _arithmetic(upstream), (twin.name, _arithmetic(twin) - _arithmetic(upstream),
                                                                _arithmetic(upstream) - _arithmetic(twin))


def test_ptx_wait_twins_equal_upstream(nvcc_objects):
    """The Wait form's PTX is the upstream kernel's plus the two griddepcontrol instructions and the declaration of
    prefetch_codes (linear_add and the SwiGLU TU: both kernels)."""
    nvcc, work = nvcc_objects["nvcc"], nvcc_objects["work"]
    for path in (OPS / "linear_add/nvfp4/nvfp4_linear_add_decode.cu", SWIGLU_CU):
        bodies = _ptx_bodies(nvcc, path, work / f"{path.stem}.ptx")
        names = _demangle(list(bodies))
        plain = {re.sub(r"\(anonymous namespace\)::", "", names[n]) if "swiglu" not in names[n]
                 else "nvfp4_linear_swiglu_decode_kernel": b for n, b in bodies.items() if "_twinI" not in n}
        waits = [n for n in bodies if "_twinILb0E" in n]
        assert len(waits) == HOOKED[path][1] // 2
        for name in waits:
            upstream = plain[re.sub(r"\(anonymous namespace\)::", "", _upstream_of(names[name]))]
            # The twin's one extra parameter, prefetch_codes, is declared last and unused in the Wait form.
            twin = re.sub(r",\n\s*\.param \.u64 \.ptr \.align 1 NAME_param_\d+\n\)", "\n)", bodies[name], count=1)
            assert twin != bodies[name], names[name]
            assert twin.rstrip() == upstream.rstrip(), names[name]


def test_sass_checker_catches_a_load_before_the_wait(nvcc_objects):
    """A twin whose prologue reads the activation before its wait fails R1; the unmutated prologue passes."""
    device = _read(DEVICE_H)
    mutated = device.replace(
        "    gemv_enter<Prefetch, Geometry, Schedule>(prefetch_codes);\n",
        "    if (threadIdx.x == 0 && x[0] == __float2bfloat16_rn(2.0f)) { output.store(0, 0, 0.0f); }\n"
        "    gemv_enter<Prefetch, Geometry, Schedule>(prefetch_codes);\n", 1)
    assert mutated != device
    include = nvcc_objects["work"] / "mutated_include/surogate_fork"
    include.mkdir(parents=True, exist_ok=True)
    (include / "nvfp4_decode_pdl.cuh").write_text(mutated)
    source = OPS / "linear_add/nvfp4/nvfp4_linear_add_decode.cu"
    out = nvcc_objects["work"] / "mutated.o"
    _compile(nvcc_objects["nvcc"], source, out, "-c", first_include=include.parent)
    functions = _sass(nvcc_objects["nvcc"], out)
    twins = [f for f in functions if "_twinI" in f.name]
    failed = [f for f in twins if "R1" in {p.split()[0] for p in check.check_function(f, ("R1", "R2"), True).problems}]
    assert len(failed) == len(twins) == HOOKED[source][1], [f.name for f in failed]
    for function in nvcc_objects["functions"][source]:
        if "_twinI" in function.name and function.arch == 120:
            assert check.check_function(function, ("R1", "R2"), True).ok, function.name
