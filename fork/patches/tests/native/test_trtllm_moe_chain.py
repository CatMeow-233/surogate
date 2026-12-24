"""Ledger topic T146 (the vendored TensorRT-LLM fused MoE: its own PDL, and the widen kernel folded into its
finalize), runnable without a GPU.

SUROGATE_FORK_SERVE_TRTLLM_MOE_CHAIN=1 passes enable_pdl = true to the vendored runner's runMoe; =2 lets its unfused
finalize store the routed sum, rounded to BF16, straight into the FP32 routed_sum (no widen kernel); =3 both
(surogate_fork/trtllm_moe_chain.h states the ordering argument and the bit argument). What runs here:

1. fork/native/tests/host/trtllm_moe_chain_check.cpp (host C++): the switch values, the finalize kernel's elements
   per thread with the folded element, and a float64 oracle of "round to BF16 to nearest even, then widen" against
   the policy's bit model. With nvcc and CUTLASS also its fold_converter case: the fold's real converter
   (cutlass::NumericArrayConverter<Bf16Widened, float, 8>) against upstream's finalize conversion followed by the
   widen kernel's, on every FP32 pattern.
2. Source pins on the real files: trtllm_moe.cu's launch() forwards its enable_pdl to runMoe and only run() passes
   the switch (tactic timing stays plain), run() offers routed_sum only with the unfused finalize and keeps the widen
   kernel whenever gemm2() did not take it, the vendored gemm2()'s folded launch passes the same arguments as the
   upstream finalize launch except the output, the hunks are marked, the switch is documented and off by default,
   the build wiring, the GPU test's settings, ledger, docs and card.
3. fork/tools/trtllm_moe_chain_sass_check.py on planted SASS (a second pre-wait load in doActivation, a pre-wait
   load in a GEMM prefix, a branch past the wait, a pre-wait load in computeStrides): each is caught.
4. With nvcc and CUTLASS: a small TU instantiating upstream's and the fold's finalize launchers from the vendored
   header; the folded kernels keep upstream's arithmetic instruction sequence (same FADD/FFMA/F2F.BF16.F32 order),
   loads and wait/trigger, and pass the chain checker. With a build tree's libsinfer_trtllm_moe.a (or
   SUROGATE_FORK_TRTLLM_MOE_ARCHIVE): the checker on the whole runner, as ctest's sinfer_fork_trtllm_moe_chain_sass_test.

GPU behaviour (bits, counts, time) is unverified here: sinfer_fork_trtllm_moe_chain_test
(fork/native/tests/test-fork-trtllm-moe-chain.cpp) and fork/docs/performance.md give the RTX 5090 checks.
"""

import collections
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
SERVE = REPO / "csrc/src/serve"
TRT = REPO / "csrc/src/third_party/trtllm_moe"
KERNELS_CUH = TRT / "fused_moe/cutlass_backend/cutlass_fused_moe_kernels.cuh"
WRAPPER = SERVE / "ops/sparse_moe/trtllm/trtllm_moe.cu"
FORK_INCLUDE = REPO / "fork/native/include"
CHAIN_H = FORK_INCLUDE / "surogate_fork/trtllm_moe_chain.h"
POLICY_H = FORK_INCLUDE / "surogate_fork/trtllm_moe_chain_policy.h"
FOLD_CUH = FORK_INCLUDE / "surogate_fork/trtllm_moe_fold.cuh"
FORK_CU = REPO / "fork/native/serve/trtllm_moe_chain.cu"
HOST_CHECK = REPO / "fork/native/tests/host/trtllm_moe_chain_check.cpp"
GPU_TEST = REPO / "fork/native/tests/test-fork-trtllm-moe-chain.cpp"
FORK_CMAKE = REPO / "fork/native/cmake/fork_native.cmake"
LEDGER = REPO / "fork/patches/ledger.toml"
PERFORMANCE = REPO / "fork/docs/performance.md"
SYNC = REPO / "fork/docs/sync.md"
EXPERIMENTS = REPO / "fork/card/experiments.toml"
CHECKER = REPO / "fork/tools/trtllm_moe_chain_sass_check.py"
SWITCH = "SUROGATE_FORK_SERVE_TRTLLM_MOE_CHAIN"
HOST_CASES = ["switch_values", "elements_per_thread", "model_against_float64"]
TRT_DEFINES = [
    "-DCOMPILE_BLACKWELL_SM120_TMA_GROUPED_GEMMS", "-DCOMPILE_BLACKWELL_TMA_GEMMS", "-DCUTLASS_ENABLE_GDC_FOR_SM100=1",
    "-DENABLE_BF16", "-DENABLE_FP4", "-DENABLE_FP8", "-DFLASHINFER_ENABLE_BF16", "-DFLASHINFER_ENABLE_F16",
    "-DFLASHINFER_ENABLE_FP4_E2M1", "-DFLASHINFER_ENABLE_FP8_E4M3", "-DFLASHINFER_ENABLE_FP8_E5M2",
    "-DFLASHINFER_ENABLE_FP8_E8M0", "-DUSING_OSS_CUTLASS_MOE_GEMM",
]


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def code(text: str) -> str:
    """Comments dropped, whitespace collapsed."""
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _balanced(text: str, start: int, open_char: str = "(", close_char: str = ")") -> int:
    depth = 0
    for i in range(start, len(text)):
        if text[i] == open_char:
            depth += 1
        elif text[i] == close_char:
            depth -= 1
            if depth == 0:
                return i
    raise AssertionError("unbalanced")


def _args(call: str) -> list:
    """Top-level comma-separated arguments of the parenthesised list that closes `call`."""
    end = call.rindex(")")
    depth, start = 0, end
    for i in range(end, -1, -1):
        depth += call[i] == ")"
        depth -= call[i] == "("
        if depth == 0:
            start = i
            break
    out, depth, current = [], 0, ""
    for ch in call[start + 1:end]:
        if ch in "(<[{":
            depth += 1
        elif ch in ")>]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(current.strip())
            current = ""
        else:
            current += ch
    out.append(current.strip())
    return out


def _call(text: str, head: str, nth: int = 0) -> str:
    starts = [m.start() for m in re.finditer(re.escape(head), text)]
    assert len(starts) > nth, f"{head!r} occurs {len(starts)} times"
    start = starts[nth]
    paren = start + len(head) - 1 if head.endswith("(") else text.index("(", start)
    return text[start:_balanced(text, paren) + 1]


def _function(text: str, signature: str) -> str:
    start = text.index(signature)
    brace = text.index("{", start)
    return text[start:_balanced(text, brace, "{", "}") + 1]


# ============================================================================================== host check
def _compiler():
    for name in (os.environ.get("CXX"), "c++", "g++", "clang++"):
        if name and shutil.which(name):
            return shutil.which(name)
    return None


def _nvcc():
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")):
        if root and (Path(root) / "bin/nvcc").exists():
            return Path(root) / "bin/nvcc"
    found = shutil.which("nvcc")
    return Path(found) if found else None


def _cutlass():
    candidates = [os.environ.get("CUTLASS_DIR")] + [str(p) for p in sorted(REPO.glob("csrc/build*/_deps/cutlass-src"))]
    candidates += [str(p) for p in sorted(REPO.glob("build*/_deps/cutlass-src"))]
    for c in candidates:
        if c and (Path(c) / "include/cutlass/version.h").exists():
            return Path(c)
    return None


@pytest.fixture(scope="module")
def host_check(tmp_path_factory):
    cxx = _compiler()
    if cxx is None:
        pytest.skip("no C++17 compiler")
    binary = tmp_path_factory.mktemp("trtllm_moe_chain") / "check"
    build = subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(FORK_INCLUDE),
                            str(HOST_CHECK), "-o", str(binary)], capture_output=True, text=True)
    assert build.returncode == 0, build.stderr
    return binary


@pytest.mark.parametrize("case", HOST_CASES)
def test_host_check(host_check, case):
    run = subprocess.run([str(host_check), case], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0 and f"case {case}" in run.stdout, run.stdout + run.stderr


def test_host_check_runs_every_case(host_check):
    run = subprocess.run([str(host_check)], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stdout
    assert re.findall(r"^case (\w+)$", run.stdout, flags=re.M) == HOST_CASES


def test_fold_converter_on_every_fp32_pattern(tmp_path):
    nvcc, cutlass = _nvcc(), _cutlass()
    if nvcc is None or cutlass is None:
        pytest.skip("needs nvcc and CUTLASS (CUTLASS_DIR or a build tree's _deps/cutlass-src)")
    binary = tmp_path / "check_fold"
    build = subprocess.run([str(nvcc), "-std=c++17", "-O2", "-x", "cu", "-arch=sm_120a", "-DSUROGATE_FORK_T146_CUTLASS",
                            "-I", str(FORK_INCLUDE), "-I", str(cutlass / "include"), str(HOST_CHECK), "-o", str(binary)],
                           capture_output=True, text=True, timeout=600)
    assert build.returncode == 0, build.stderr[-4000:]
    run = subprocess.run([str(binary), "fold_converter"], capture_output=True, text=True, timeout=900)
    assert run.returncode == 0 and "case fold_converter" in run.stdout, run.stdout


# ============================================================================================== source pins
def test_launch_forwards_enable_pdl_and_only_run_sets_it():
    text = code(_read(WRAPPER))
    launch = _function(text, "void launch(const Geometry& geometry, const __nv_bfloat16* x")
    assert "bool enable_pdl = false" in launch
    run_moe = _call(launch, "state(geometry).runner.runMoe(")
    args = _args(run_moe)
    assert args[-2] == "enable_pdl" and args[-1] == "stream", "runMoe must receive launch()'s enable_pdl"
    # Two callers: the tactic timing (upstream's plain launch: no trailing argument) and run().
    calls = [m.start() for m in re.finditer(r"\blaunch\(geometry,", text)]
    assert len(calls) == 2
    timing = _args(_call(text, "launch(geometry, buffers.x"))
    assert timing[-1] == "stream", "tactic timing must keep upstream's plain launch"
    served = _args(_call(text, "launch(geometry, x, tokens"))
    assert served[-2:] == ["stream", "fork_chain.pdl"]


def test_run_folds_only_unfused_and_keeps_widen_otherwise():
    text = code(_read(WRAPPER))
    run = _function(text, "void run(const Geometry& geometry, const __nv_bfloat16* x, std::int32_t tokens")
    assert "const chain::Mode fork_chain = chain::mode();" in run
    assert "const chain::FoldOffer fold(fork_chain.fold && !fused_finalize() ? routed_sum : nullptr);" in run
    tail = run[run.index("launch(geometry, x, tokens"):]
    assert re.search(r"chain::count_round\(fork_chain\.pdl, fold\.taken\(\)\); if \(fold\.taken\(\)\) \{ return; \} "
                     r"widen\(output, routed_sum, static_cast<std::int64_t>\(tokens\) \* geometry\.hidden, stream\);",
                     tail), "the widen kernel must run whenever gemm2() did not take the target"
    assert run.index("chain::FoldOffer") > run.index("tune_bucket(geometry, bucket, experts"), \
        "the offer is made after a mid-round tune, so the tune's runMoe calls cannot take it"


def test_fold_offer_is_withdrawn_on_every_exit():
    header = code(_read(CHAIN_H))
    assert "explicit FoldOffer(float* target) noexcept { offer_fold_target(target); }" in header
    assert "~FoldOffer() { offer_fold_target(nullptr); }" in header
    body = code(_read(FORK_CU))
    assert "float* take_fold_target() noexcept { float* target = offered; offered = nullptr;" in body
    assert "thread_local float* offered = nullptr;" in body


def test_gemm2_fold_passes_upstreams_finalize_arguments():
    text = code(_read(KERNELS_CUH))
    gemm2 = _function(text, "Enable>::gemm2( MoeGemmRunner<T, WeightType, OutputType, ScaleBiasType, IsMXFPX>& gemm_runner")
    fork = gemm2[gemm2.index("if constexpr (std::is_same_v<OutputType, __nv_bfloat16>)"):]
    assert fork.startswith("if constexpr (std::is_same_v<OutputType, __nv_bfloat16>) { if (has_different_output_type_tma_ws) "
                           "{ if (float* const folded = surogate_fork::trtllm_moe_chain::take_fold_target()) {")
    folded = _args(_call(fork, "finalizeMoeRoutingKernelLauncher<Folded, UnfusedGemmOutputType>("))
    upstream = _args(_call(gemm2, "finalizeMoeRoutingKernelLauncher<OutputType, UnfusedGemmOutputType>("))
    assert len(folded) == len(upstream) == 17
    assert folded[1] == "reinterpret_cast<Folded*>(folded)" and upstream[1] == "final_output"
    assert folded[:1] + folded[2:] == upstream[:1] + upstream[2:], "same rows, scales, maps, sizes, PDL flag and stream"
    after = fork[fork.index("finalizeMoeRoutingKernelLauncher<Folded"):]
    assert re.match(r"finalizeMoeRoutingKernelLauncher<Folded, UnfusedGemmOutputType>\(.*?\); "
                    r"sync_check_cuda_error\(stream\); return; \} \} \} if \(has_different_output_type_ampere", after)
    assert text.count("take_fold_target()") == 1, "only gemm2() takes the target"
    # gemm2 is where the unfused finalize runs; the fused path launches no finalize and never reaches the take.
    assert gemm2.index("take_fold_target") > gemm2.index("bool has_different_output_type_tma_ws")


def test_fold_converter_is_upstreams_conversion_then_widen():
    text = code(_read(FOLD_CUH))
    assert "struct NumericArrayConverter<surogate_fork::trtllm_moe_chain::Bf16Widened, float, N, Round>" in text
    assert "NumericArrayConverter<__nv_bfloat16, float, N, Round> narrow; Array<__nv_bfloat16, N> const rounded = narrow(source);" in text
    assert "result[i].value = __bfloat162float(rounded[i]);" in text
    assert "static_assert(cutlass::sizeof_bits<Bf16Widened>::value == 32);" in text


def test_hunks_are_marked():
    wrapper = _read(WRAPPER)
    assert '#include "surogate_fork/trtllm_moe_chain.h" // fork ledger T146' in wrapper
    assert "bool enable_pdl = false /* fork ledger T146 */" in wrapper
    assert "// fork ledger T146: SUROGATE_FORK_SERVE_TRTLLM_MOE_CHAIN" in wrapper
    kernels = _read(KERNELS_CUH)
    assert '#include "surogate_fork/trtllm_moe_fold.cuh"  // fork ledger T146' in kernels
    assert "// fork ledger T146: the wrapper's FP32 routed sum" in kernels


def test_switch_default_off_refused_and_logged():
    body = _read(FORK_CU)
    policy = _read(POLICY_H)
    assert f'inline constexpr const char* kSwitch = "{SWITCH}";' in policy
    assert "throw std::invalid_argument(std::string(kSwitch)" in body
    assert body.count('"[fork T146] ') == 2
    assert "sinfer::pdl::pdl_supported()" in body
    assert "static const Mode selected = read_mode();" in body
    # Off by default: no card profile turns it on (the card's experiment sets it per run).
    for profile in (REPO / "fork/card/profiles").glob("*.env"):
        assert f"{SWITCH}=" not in _read(profile), profile


def test_build_wiring():
    cmake = _read(FORK_CMAKE)
    block = cmake[cmake.index("# T146: the fused-MoE chain's switch"):]
    assert "if(TARGET sinfer_trtllm_moe AND SINFER_TRTLLM_MOE_REAL)" in block
    assert 'target_sources(sinfer_trtllm_moe PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/serve/trtllm_moe_chain.cu")' in block
    # The include root is a property of the three sources that need it: on the target it would change the command of
    # every grouped-GEMM instantiation, and an upgrade would rebuild them all (6-8 GB of host memory each).
    assert "target_include_directories(sinfer_trtllm_moe " not in cmake
    includers = [REPO / "csrc/src/serve/ops/sparse_moe/trtllm/trtllm_moe.cu",
                 REPO / "csrc/src/third_party/trtllm_moe/fused_moe/cutlass_backend/cutlass_fused_moe_instantiation.cu",
                 REPO / "fork/native/serve/trtllm_moe_chain.cu"]
    prop = block[block.index("set_property(SOURCE"):block.index("APPEND PROPERTY INCLUDE_DIRECTORIES")]
    assert prop.count('.cu"') == len(includers) and all(f"/{p.name}" in prop and p.is_file() for p in includers)
    vendored = REPO / "csrc/src/third_party/trtllm_moe"
    assert [p for p in vendored.rglob("*.cu") if "cutlass_fused_moe_kernels.cuh" in _read(p)] == [includers[1]]
    assert "sinfer_fork_trtllm_moe_chain_test" in cmake
    assert "test-fork-trtllm-moe-chain.cpp" in cmake
    assert "trtllm_moe_chain_sass_check.py" in cmake
    assert '--expect "folded=${_t146_folded}" --expect "gemm=${_t146_gemm}"' in cmake
    # the object filters are lists: without COMMAND_EXPAND_LISTS the check gets them as one file name with semicolons
    sass = cmake[cmake.index("add_test(NAME sinfer_fork_trtllm_moe_chain_sass_test"):]
    assert "COMMAND_EXPAND_LISTS)" in sass[:sass.index("endif()")]


def test_sass_ctests_expand_their_object_lists():
    # A $<FILTER:...> argument that matches several objects is one semicolon-joined string unless the add_test call
    # carries COMMAND_EXPAND_LISTS; the checker then opens a path that does not exist (T146's filter matches 11).
    cmake = _read(FORK_CMAKE)
    calls = []
    for m in re.finditer(r"add_test\(NAME (\w+)", cmake):
        depth, i = 0, cmake.index("(", m.start())
        for j in range(i, len(cmake)):
            depth += {"(": 1, ")": -1}.get(cmake[j], 0)
            if depth == 0:
                break
        call = cmake[m.start():j + 1]
        if "$<FILTER:$<TARGET_OBJECTS:" in call:
            calls.append((m.group(1), call))
    assert {name for name, _ in calls} >= {"sinfer_fork_trtllm_moe_chain_sass_test", "sinfer_fork_decode_pdl_sass_test",
                                           "sinfer_fork_nvfp4_decode_pdl_sass_test"}
    assert [name for name, call in calls if "COMMAND_EXPAND_LISTS" not in call] == []


def test_gpu_test_covers_every_setting():
    text = _read(GPU_TEST)
    assert 'for (const char* value : {"0", "1", "2", "3"})' in text
    assert "child.bytes == reference.bytes" in text
    assert "XDG_CACHE_HOME" in text and "cudaStreamBeginCapture" in text
    assert "kRounds{{32, 7, 128, 2}}" in text and "kLayers          = 2" in text


def _t146_ledger():
    ledger = tomllib.loads(_read(LEDGER))
    topics = [t for t in ledger["topic"] if t["id"] == "T146"]
    assert len(topics) == 1
    return topics[0]


def test_ledger_docs_and_card():
    topic = _t146_ledger()
    assert set(topic["files"]) == {
        "csrc/src/serve/ops/sparse_moe/trtllm/trtllm_moe.cu",
        "csrc/src/third_party/trtllm_moe/fused_moe/cutlass_backend/cutlass_fused_moe_kernels.cuh",
    }
    for f in ("fork/native/include/surogate_fork/trtllm_moe_chain.h", "fork/native/include/surogate_fork/trtllm_moe_fold.cuh",
              "fork/native/serve/trtllm_moe_chain.cu", "fork/tools/trtllm_moe_chain_sass_check.py"):
        assert f in topic["fork_files"]
    assert SWITCH in topic["switch"]
    perf = _read(PERFORMANCE)
    assert "TensorRT-LLM 融合 MoE 的依赖启动与 widen 折叠" in perf and SWITCH in perf
    assert "T146" in _read(SYNC)
    card = tomllib.loads(_read(EXPERIMENTS))
    experiments = [e for e in card.get("experiment", []) if "T146" in e.get("id", "") or "T146" in e.get("topic", "")]
    assert experiments, "a card experiment for T146"
    for e in experiments:
        assert e.get("b_expect") and e.get("refute")



def _t146_ledger_comment() -> str:
    """The comment block above T146's files = [...] in ledger.toml."""
    text = _read(LEDGER)
    start = text.index('id = "T146"')
    end = text.index("\nfiles = [", start)
    return text[start:end]


def test_gain_estimate_adds_up_from_its_parts():
    # Inputs, each tied to the code: the widen kernel reads BF16 and writes FP32 (6 B per element); the fold makes
    # the finalize write 4 B instead of 2 B, so the net traffic saved is 4 B per element.
    widen = code(_read(WRAPPER))
    assert "widen_kernel(const __nv_bfloat16* __restrict__ source, float* __restrict__ target" in widen
    layers, hidden, boundaries = 40, 2048, 6
    net_bytes = (2 + 4) - (4 - 2)
    bandwidth = 63e6 / 0.04e-3  # the section's own rate: 63 MB in about 0.04 ms
    pdl = [boundaries * layers * us * 1e-3 for us in (0.5, 1.0)]  # ms
    node = [layers * us * 1e-3 for us in (2.0, 3.0)]  # ms
    traffic = {lanes: lanes * hidden * net_bytes * layers / bandwidth * 1e3 for lanes in (32, 128)}  # ms
    total = {lanes: (pdl[0] + node[0] + traffic[lanes], pdl[1] + node[1] + traffic[lanes]) for lanes in traffic}
    pct32 = (100 * total[32][0] / 15.0, 100 * total[32][1] / 12.5)
    pct128 = (100 * total[128][0] / 35.0, 100 * total[128][1] / 30.0)
    expect = {
        "pdl": f"{pdl[0]:.2f}–{pdl[1]:.2f}",
        "t32": f"{total[32][0]:.2f}–{total[32][1]:.2f}",
        "t128": f"{total[128][0]:.2f}–{total[128][1]:.2f}",
        "p32": f"{pct32[0]:.1f}–{pct32[1]:.1f}%",
        "p128": f"{pct128[0]:.1f}–{pct128[1]:.1f}%",
    }
    assert expect == {"pdl": "0.12–0.24", "t32": "0.21–0.37", "t128": "0.23–0.39", "p32": "1.4–2.9%",
                      "p128": "0.6–1.3%"}
    perf = _read(PERFORMANCE)
    section = perf[perf.index("## TensorRT-LLM 融合 MoE 的依赖启动与 widen 折叠"):]
    section = section[: section.index("\n## ", 10)]
    card = tomllib.loads(_read(EXPERIMENTS))
    passes = " ".join(e.get("pass", "") for e in card.get("experiment", []) if "T146" in e.get("topic", ""))
    ledger = _t146_ledger_comment()
    for where, text, dash in (("performance.md", section, "–"), ("card", passes, "–"), ("ledger", ledger, "-")):
        for key, value in expect.items():
            if key == "pdl" and where == "card":
                continue
            assert value.replace("–", dash) in text, (where, key, value)
        for stale in ("0.19–0.33", "0.22–0.36", "1.3–2.6", "0.6–1.2", "0.1–0.2 ms"):
            assert stale.replace("–", dash) not in text, (where, stale)
    assert "0.12–0.24" in passes and "净省" in passes and "净省 4 B" in section


# ============================================================================================== SASS checker
def _checker():
    spec = importlib.util.spec_from_file_location("trtllm_moe_chain_sass_check", CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sass(name: str, body: list) -> str:
    lines = ["\tcode for sm_120a", "\t\tarch = sm_120a", f"\t\tFunction : {name}"]
    for i, ins in enumerate(body):
        lines.append(f"        /*{i * 16:04x}*/                   {ins} ;  /* 0x0 */")
    return "\n".join(lines) + "\n"


ACT = "_ZN12tensorrt_llm7kernels15cutlass_kernels18doActivationKernelIfake"
GEMM = "_ZN7cutlass13device_kernelINS_4gemm6kernel13GemmUniversalIfake"
STRIDES = "_ZN12tensorrt_llm7kernels15cutlass_kernels38computeStridesTmaWarpSpecializedKernelIfake"
EXPAND = "_ZN12tensorrt_llm7kernels15cutlass_kernels21expandInputRowsKernelIfake"


@pytest.mark.parametrize("name,body,ok", [
    (ACT, ["LDG.E.64 R2, desc[UR4][R4.64]", "ACQBULK", "LDG.E R6, desc[UR4][R8.64]", "PREEXIT", "EXIT"], True),
    (ACT, ["LDG.E.64 R2, desc[UR4][R4.64]", "LDG.E R3, desc[UR4][R4.64]", "ACQBULK", "EXIT"], False),
    (ACT, ["LDG.E.64.CONSTANT R2, desc[UR4][R4.64]", "ACQBULK", "EXIT"], False),
    (GEMM, ["@P0 BRA 0x20", "MOV R1, R2", "ACQBULK", "BRX R8 -0x40", "LDG.E R2, desc[UR4][R4.64]", "EXIT"], True),
    (GEMM, ["LDG.E R2, desc[UR4][R4.64]", "ACQBULK", "BRX R8 -0x40", "EXIT"], False),
    (GEMM, ["@P0 BRA 0x40", "ACQBULK", "BRX R8 -0x40", "EXIT", "EXIT"], False),
    (STRIDES, ["@P0 EXIT", "ACQBULK", "LDG.E R2, desc[UR4][R4.64]", "EXIT"], True),
    (STRIDES, ["LDG.E R2, desc[UR4][R4.64]", "@P0 EXIT", "ACQBULK", "EXIT"], False),
    (EXPAND, ["@P0 EXIT", "ACQBULK", "EXIT"], False),
])
def test_checker_catches_planted_violations(tmp_path, name, body, ok):
    path = tmp_path / "planted.sass"
    path.write_text(_sass(name, body))
    run = subprocess.run([sys.executable, "-I", str(CHECKER), str(path)], capture_output=True, text=True)
    assert (run.returncode == 0) == ok, run.stdout


# ============================================================================================== nvcc
FINALIZE_TU = """#include "cutlass_fused_moe_kernels.cuh"
namespace tensorrt_llm::kernels::cutlass_kernels {
INSTANTIATE_FINALIZE_MOE_ROUTING(__nv_bfloat16, __nv_bfloat16, __nv_bfloat16)
INSTANTIATE_FINALIZE_MOE_ROUTING(surogate_fork::trtllm_moe_chain::Bf16Widened, __nv_bfloat16, __nv_bfloat16)
}
"""


@pytest.fixture(scope="module")
def finalize_sass(tmp_path_factory):
    nvcc, cutlass = _nvcc(), _cutlass()
    if nvcc is None or cutlass is None:
        pytest.skip("needs nvcc and CUTLASS (CUTLASS_DIR or a build tree's _deps/cutlass-src)")
    work = tmp_path_factory.mktemp("trtllm_finalize")
    source = work / "finalize.cu"
    source.write_text(FINALIZE_TU)
    include = [FORK_INCLUDE, SERVE, TRT, TRT / "nv_internal", TRT / "nv_internal/include",
               TRT / "nv_internal/tensorrt_llm/cutlass_extensions/include",
               TRT / "nv_internal/tensorrt_llm/kernels/cutlass_kernels/include",
               TRT / "nv_internal/tensorrt_llm/kernels/cutlass_kernels", TRT / "cutlass_instantiations/120",
               TRT / "flashinfer_include", TRT / "fused_moe/cutlass_backend", cutlass / "include",
               cutlass / "tools/util/include"]
    obj = work / "finalize.o"
    build = subprocess.run([str(nvcc), "-std=c++17", "-O3", "-DNDEBUG", *TRT_DEFINES, *[f"-I{p}" for p in include],
                            "--generate-code=arch=compute_120a,code=[sm_120a]", "--expt-relaxed-constexpr",
                            "-static-global-template-stub=false", "-c", str(source), "-o", str(obj)],
                           capture_output=True, text=True, timeout=1200)
    assert build.returncode == 0, build.stderr[-4000:]
    dump = subprocess.run([str(nvcc.parent / "cuobjdump"), "-sass", str(obj)], capture_output=True, text=True, check=True)
    return obj, dump.stdout


def _functions(sass: str) -> dict:
    out, current = {}, None
    for line in sass.splitlines():
        m = re.search(r"Function : (\S+)", line)
        if m:
            current = m.group(1)
            out[current] = []
            continue
        m = re.match(r"\s+/\*[0-9a-f]{4}\*/\s+(.*?)\s*;", line)
        if current and m:
            out[current].append(re.sub(r"^@!?U?P\w+\s+", "", m.group(1)).split()[0])
    return out


ARITH = ("FFMA", "FADD", "FMUL", "F2F", "F2FP", "HADD2", "HFMA2", "FMNMX")


@pytest.mark.parametrize("kernel", ["24finalizeMoeRoutingKernel", "33finalizeMoeRoutingNoFillingKernel"])
@pytest.mark.parametrize("mode", ["0", "1"])
def test_folded_finalize_keeps_upstreams_arithmetic(finalize_sass, kernel, mode):
    functions = _functions(finalize_sass[1])
    up = [k for k in functions if f"{kernel}I13__nv_bfloat16S3_S3_LNS1_9ScaleModeE{mode}" in k]
    fold = [k for k in functions if f"{kernel}IN13surogate_fork16trtllm_moe_chain11Bf16Widened" in k
            and f"ScaleModeE{mode}" in k]
    assert len(up) == 1 and len(fold) == 1
    a, b = functions[up[0]], functions[fold[0]]
    arith = lambda ops: [o for o in ops if o.split(".")[0] in ARITH]
    assert arith(a) == arith(b), "same FP32 sum, same order, same BF16 conversion"
    count = lambda ops, *names: collections.Counter(o for o in ops if o.split(".")[0] in names)
    assert count(a, "LDG", "ACQBULK", "PREEXIT") == count(b, "LDG", "ACQBULK", "PREEXIT")
    assert sum(count(b, "STG").values()) == 2 * sum(count(a, "STG").values()), "32-bit stores of the widened values"
    assert not count(b, "LDL", "STL"), "no local memory"


def test_folded_finalize_passes_the_chain_checker(finalize_sass):
    obj, _ = finalize_sass
    nvcc = _nvcc()
    run = subprocess.run([sys.executable, "-I", str(CHECKER), "--cuobjdump", str(nvcc.parent / "cuobjdump"),
                          "--expect", "folded=4", str(obj)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout


def _archive():
    explicit = os.environ.get("SUROGATE_FORK_TRTLLM_MOE_ARCHIVE")
    if explicit:
        return Path(explicit)
    found = sorted(REPO.glob("csrc/build*/libsinfer_trtllm_moe.a")) + sorted(REPO.glob("build*/libsinfer_trtllm_moe.a"))
    return found[0] if found else None


def test_whole_runner_passes_the_chain_checker():
    archive, nvcc = _archive(), _nvcc()
    if archive is None or nvcc is None or not archive.exists():
        pytest.skip("needs a serve build's libsinfer_trtllm_moe.a (or SUROGATE_FORK_TRTLLM_MOE_ARCHIVE) and cuobjdump")
    run = subprocess.run([sys.executable, "-I", str(CHECKER), "--cuobjdump", str(nvcc.parent / "cuobjdump"),
                          "--expect", "gemm=88", str(archive)], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout[-4000:]
    # A build with the T146 hunk carries the fold's four instantiations.
    assert "folded 4;" in run.stdout, run.stdout[-400:]
