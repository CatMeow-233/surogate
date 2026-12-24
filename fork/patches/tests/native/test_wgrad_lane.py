"""Ledger topic T147 (SUROGATE_FORK_BWD_WGRAD_STREAM=1: wgrad on a second stream beside dgrad), no GPU.

fork/native/tests/host/wgrad_lane_check.cpp compiles, as host C++, the real
fork/native/include/surogate_fork/wgrad_lane.h and the real bodies of Recipe::backward_matmul (recipe.cpp, the BF16
backward) and FP8HybridRecipe::backward_matmul (fp8_hybrid_recipe.cpp, the FP8 path and its BF16 fallback), cut
from the sources here. It runs them in real call orders on a device model with vector-clock streams and events, a
strict LIFO stack at fake addresses, and byte ranges for every kernel access, and checks: no unordered conflicting
access (a race) anywhere; with a lane, wgrad is beside dgrad in every call; every read has the producer it has in
upstream's order; with no lane, the trace is upstream's exactly; the stack peak of a call is max(D, W) upstream
and D + W with a lane (D, W: the dgrad and wgrad temporaries). "Upstream's order" is the fork text with the T147
lines stripped (strip_fork below), so the check also shows that the hunks change nothing else.

Mutations of the header and of the FP8 body (no wait at the join, no wait at the fork, the lanes sharing a
workspace, a dgrad temporary freed before the join) must each make the probe report a race. GPU behaviour (overlap,
speed, bits on cuBLASLt) is unverified here; fork/docs/performance.md (T147) gives the RTX 5090 check.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
HEADER = REPO / "fork/native/include/surogate_fork/wgrad_lane.h"
RUNTIME_H = REPO / "fork/native/include/surogate_fork/wgrad_lane_runtime.h"
RUNTIME_CPP = REPO / "fork/native/src/wgrad_lane.cpp"
PROBE = REPO / "fork/native/tests/host/wgrad_lane_check.cpp"
RECIPE = REPO / "csrc/src/recipes/recipe.cpp"
FP8 = REPO / "csrc/src/recipes/fp8_hybrid/fp8_hybrid_recipe.cpp"
MODEL = REPO / "csrc/src/runtime/training/model.cpp"
MATMUL_KERNEL = REPO / "csrc/src/kernels/matmul.cpp"
MATMUL_OP = REPO / "csrc/src/runtime/ops/matmul.cpp"
CMAKE = REPO / "fork/native/cmake/fork_native.cmake"

BF16_SIG = "void Recipe::backward_matmul(modules::MatmulContext& ctx) const"
FP8_SIG = "void FP8HybridRecipe::backward_matmul(modules::MatmulContext& ctx) const"

SCENARIOS = (
    ["switch", "bf16", "bf16_bias_flag", "bf16_lora_frozen", "bf16_other_stream"]
    + [
        f"fp8_{k}{'_inpq' if iq else ''}{'_bias' if b else ''}"
        for k in ("quantized_per_call", "cached_nk", "cached_wt", "fp8_weight")
        for iq in (False, True)
        for b in (False, True)
    ]
    + ["fp8_bf16_fallback", "fp8_lora_frozen"]
)


def function_body(text: str, signature: str) -> str:
    """The braces of the function `signature` (skipping string literals and // comments)."""
    i = text.index(signature)
    j = text.index("{", i)
    depth = 0
    k = j
    while True:
        c = text[k]
        if c == '"':
            k += 1
            while text[k] != '"':
                k += 2 if text[k] == "\\" else 1
        elif text.startswith("//", k):
            k = text.index("\n", k)
            continue
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[j : k + 1]
        k += 1


def strip_fork(body: str) -> str:
    """Upstream's text: the body without the T147 lines."""
    lines = body.split("\n")
    out = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if "surogate_fork::wgrad_lane::Pair fork_wgrad(" in ln or ln.strip().startswith("// fork ledger T147"):
            i += 1
            continue
        if ln.strip().startswith("fork_wgrad.join(rs);"):
            i += 1
            continue
        if re.fullmatch(r"\s*if \(!fork_wgrad\.hold\(\w+, \w+\)\) \{  // fork ledger T147", ln):
            assert lines[i + 3].strip() == "}", lines[i : i + 4]
            out += [lines[i + 1][4:], lines[i + 2][4:]]
            i += 4
            continue
        ln = ln.replace(" && !fork_wgrad.hold(weight_stats, weight_e4m3)) {  // fork ledger T147", ") {")
        ln = ln.replace("fork_wgrad.workspace(rs.CuBlasWorkspace),  // fork ledger T147", "rs.CuBlasWorkspace,")
        ln = ln.replace("fork_wgrad.stream()", "ctx.stream")
        out.append(ln)
        i += 1
    text = "\n".join(out)
    assert "fork_wgrad" not in text and "T147" not in text, text
    return text


def bodies_inc(bf16_text: str, fp8_text: str, upstream_from=None) -> str:
    """`upstream_from`: the (bf16, fp8) texts upstream's bodies are stripped from (default: the fork's own)."""
    bf16 = function_body(bf16_text, BF16_SIG)
    fp8 = function_body(fp8_text, FP8_SIG)
    ub, uf = upstream_from or (bf16_text, fp8_text)
    up = (strip_fork(function_body(ub, BF16_SIG)), strip_fork(function_body(uf, FP8_SIG)))
    parts = []
    for ns, b, f in (("up", *up), ("fork", bf16, fp8)):
        parts.append(f"namespace {ns} {{\nvoid bf16(modules::MatmulContext& ctx) {b}\n"
                     f"void fp8(modules::MatmulContext& ctx) {f}\n}}  // namespace {ns}\n")
    return "\n".join(parts)


def _compiler():
    for name in (os.environ.get("CXX"), "c++", "g++", "clang++"):
        if name and shutil.which(name):
            return shutil.which(name)
    return None


def _build(work: Path, tag: str, header: str, bf16_text: str, fp8_text: str, upstream_from=None) -> Path:
    compiler = _compiler()
    if compiler is None:
        pytest.skip("the T147 host checks need a C++17 compiler (CXX, c++, g++ or clang++)")
    inc = work / f"inc_{tag}"
    (inc / "surogate_fork").mkdir(parents=True)
    (inc / "surogate_fork" / "wgrad_lane.h").write_text(header, encoding="utf-8")
    (inc / "wgrad_lane_bodies.inc").write_text(bodies_inc(bf16_text, fp8_text, upstream_from), encoding="utf-8")
    out = work / f"probe_{tag}"
    flags = ["-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-Wno-unused-variable", "-Wno-unused-parameter",
             "-Wno-unused-function", "-I", str(inc)]
    result = subprocess.run([compiler, *flags, str(PROBE), "-o", str(out)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-6000:]
    return out


def _run(binary: Path):
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=110)
    return result.returncode, result.stdout


def _sources():
    return (HEADER.read_text(encoding="utf-8"), RECIPE.read_text(encoding="utf-8"), FP8.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    work = tmp_path_factory.mktemp("wgrad_lane")
    return _run(_build(work, "real", *_sources()))


def test_the_lane_keeps_every_value_and_overlaps_every_call(probe):
    code, out = probe
    assert code == 0, out[-4000:]
    ok = [line.split()[1] for line in out.splitlines() if line.startswith("ok ")]
    assert ok == SCENARIOS, out
    assert "FAIL" not in out and "race" not in out


HEADER_MUTATIONS = {
    # the join records but the caller's stream does not wait: the next op and the next call race with the lane
    "no_join_wait": ("        Api::record(mLane->join, mLane->side);\n        Api::wait(mMain, mLane->join);\n"
                     "        mJoined = true;",
                     "        Api::record(mLane->join, mLane->side);\n        mJoined = true;"),
    # the lane does not wait for the fork: it reads dY (and the E5M2 dY) before they are written
    "no_fork_wait": ("            Api::wait(mLane->side, mLane->fork);\n", ""),
    # both halves on one cuBLASLt workspace
    "shared_workspace": ("return mLane ? Api::workspace(*mLane) : upstream;", "return upstream;"),
}


@pytest.mark.parametrize("name", sorted(HEADER_MUTATIONS))
def test_the_probe_sees_a_broken_protocol(tmp_path, name):
    old, new = HEADER_MUTATIONS[name]
    header, bf16, fp8 = _sources()
    assert header.count(old) == 1, name
    code, out = _run(_build(tmp_path, name, header.replace(old, new), bf16, fp8))
    assert code != 0 and "race" in out, out[-3000:]


def test_the_probe_sees_a_dgrad_temp_freed_before_the_join(tmp_path):
    header, bf16, fp8 = _sources()
    old = "if (!fork_wgrad.hold(weight_tp_stats, weight_tp)) {  // fork ledger T147"
    assert fp8.count(old) == 1
    mutated = fp8.replace(old, "if (true) {  // fork ledger T147")
    code, out = _run(_build(tmp_path, "no_hold", header, bf16, mutated, upstream_from=(bf16, fp8)))
    # the wgrad half's activation_tp lands on weight_tp's bytes while the dgrad GEMM reads them
    assert code != 0 and "race" in out and "activation_tp" in out, out[-3000:]


def flat(path: Path) -> str:
    return re.sub(r"\s+", " ", path.read_text(encoding="utf-8"))


def test_the_hunks_are_the_ones_the_probe_strips():
    for path, sig, counts in (
        (RECIPE, BF16_SIG, {"Pair fork_wgrad(": 1, "fork_wgrad.stream()": 1, "fork_wgrad.workspace(": 1,
                            "fork_wgrad.join(rs);": 1, "fork_wgrad.hold(": 0}),
        (FP8, FP8_SIG, {"Pair fork_wgrad(": 2, "fork_wgrad.stream()": 9, "fork_wgrad.workspace(": 2,
                        "fork_wgrad.join(rs);": 2, "fork_wgrad.hold(": 2}),
    ):
        text = path.read_text(encoding="utf-8")
        body = function_body(text, sig)
        for pat, n in counts.items():
            assert body.count(pat) == n, (path.name, pat, body.count(pat))
        # every fork line of the file is in the body the probe runs, besides the include
        assert text.count("fork_wgrad") == body.count("fork_wgrad"), path.name
        assert text.count("fork ledger T147") == body.count("fork ledger T147") + 1, path.name
        assert '#include "surogate_fork/wgrad_lane_runtime.h" // fork ledger T147' in flat(path)
    fp8 = flat(FP8)
    # the fork point is after the E5M2 quantization of dY that both halves read
    assert ("quantize_with_abs_max(dout_e5m2, dout_e5m2.scale(), *ctx.dout, dout_e5m2.abs_max(), "
            "static_cast<long>(M) * N, rs.DeviceProp, ctx.stream); // fork ledger T147: step 4 (wgrad) runs on the "
            "lane beside steps 2-3, from here; their temps are held to the join "
            "surogate_fork::wgrad_lane::Pair fork_wgrad(ctx.stream, !ctx.skip_weight_grad && ctx.dweight);") in fp8


def test_the_run_state_owns_the_lane():
    model = flat(MODEL)
    assert ("CUDA_CHECK(cudaEventRecord(OptimizerDone, MainStream)); CUDA_CHECK(cudaStreamSynchronize(MainStream)); "
            "surogate_fork::wgrad_lane::attach(*this); // fork ledger T147") in model
    assert ("surogate_fork::wgrad_lane::detach(MainStream); // fork ledger T147 destroy_stream(MainStream); }"
            in model)
    assert model.count("wgrad_lane::") == 2
    # the workspace exists before the lane copies its size
    assert model.index("CuBlasWorkspace = Allocator->allocate(") < model.index("wgrad_lane::attach(")
    cpp = flat(RUNTIME_CPP)
    assert ("lane->workspace = rs.Allocator->allocate(ETensorDType::BYTE, \"fork_wgrad_lane_ws\", "
            "{static_cast<long>(rs.CuBlasWorkspace.bytes())});") in cpp
    assert "static const bool on = parse_switch(std::getenv(kVar));" in cpp
    assert "cudaStreamCreateWithFlags(&lane->side, cudaStreamNonBlocking)" in cpp
    assert "CUDA_CHECK(cudaEventRecord(event, stream));" in cpp
    assert "CUDA_CHECK(cudaStreamWaitEvent(stream, event, 0));" in cpp
    assert "\"[fork T147] %s=1: weight gradients of the BF16 and FP8-hybrid matmul backward on a second \"" in cpp
    assert "using Pair = BasicPair<CudaApi>;" in flat(RUNTIME_H)
    assert '"${SUROGATE_FORK_NATIVE_DIR}/src/wgrad_lane.cpp") # T147' in flat(CMAKE)


def test_the_algorithm_choice_depends_on_the_workspace_size_only():
    # Same-size workspaces give the same heuristic query (max-workspace preference) and the same autotune key; the
    # autotune never tunes on a capturing stream and keeps only candidates bit-identical to the reference.
    kern = flat(MATMUL_KERNEL)
    assert ("cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, "
            "&workspace_size, sizeof(workspace_size))") in kern
    assert "static_cast<int>(workspace_size / (1024ull * 1024ull))," in kern
    assert "if (stream_is_capturing(stream) || returned_results <= 1) { return false; }" in kern
    # the dispatcher hands the recipe the main stream and runs LoRA and the hooks after the recipe returns
    op = flat(MATMUL_OP)
    assert "ctx.stream = mRunState.MainStream;" in op
    assert op.index("mRecipe->backward_matmul(ctx);") < op.index("modules::detail::apply_lora_slices_backward(")


# Qwen3 shapes (config.json: hidden_size, intermediate_size, 16 query heads, 8 KV heads, head_dim 128); the
# fused gate_up goes through matmul_swiglu with C_out = 2 * intermediate_size.
QWEN3 = {"0.6B": (1024, 3072), "1.7B": (2048, 6144)}
TOKENS = 4096


def stack_extra_mib(hidden: int, inter: int) -> dict:
    """Per-call stack bytes the lane adds when quantizing per call, min(2 N K, K M + N M) (the probe checks the
    rule: upstream peaks at max(D, W), the lane at D + W), in MiB per linear (K = C_in, N = C_out)."""
    qkv = 16 * 128 + 2 * 8 * 128
    shapes = {"qkv": (hidden, qkv), "o": (16 * 128, hidden), "gate_up": (hidden, 2 * inter), "down": (inter, hidden)}
    return {k: min(2 * n * kk, (kk + n) * TOKENS) / 2**20 for k, (kk, n) in shapes.items()}


def test_the_stated_stack_peak_is_the_largest_call():
    small, big = stack_extra_mib(*QWEN3["0.6B"]), stack_extra_mib(*QWEN3["1.7B"])
    assert max(small, key=small.get) == "gate_up" and max(big, key=big.get) == "gate_up"
    assert (small["gate_up"], small["qkv"], small["down"], big["gate_up"]) == (12, 8, 6, 48)
    perf = (REPO / "fork/docs/performance.md").read_text(encoding="utf-8")
    sec = perf[perf.index("## 反向的 wgrad 放到第二条流（T147）"):]
    sec = sec[: sec.index("\n## ", 1)]
    assert "Qwen3-0.6B 的 N=6144、K=1024，约 12 MiB；1.7B 的 N=12288、K=2048，约 48 MiB" in sec
    assert "min(留下的, K·M+N·M)" in sec and "0.6B 约 6 MiB" not in sec
    card = (REPO / "fork/card/experiments.toml").read_text(encoding="utf-8")
    for exp, text in (("T147-fp8-06b", "0.6B 的 N=6144、K=1024，约 12 MiB"),
                      ("T147-fp8-17b", "1.7B 的 N=12288、K=2048，约 48 MiB")):
        block = card[card.index(f'id = "{exp}"'):]
        block = block[: block.index("[[experiment]]")] if "[[experiment]]" in block else block
        assert text in block and "min(2·N·K, K·M+N·M)" in block and "约 6 MiB" not in block, exp
    # the estimate deducts the two cross-stream dependencies of every pair: 28 layers x 4 calls
    assert "112 对，每个 micro-step 约 224 个依赖" in sec and "| 约 0 到 −3 ms" in sec
