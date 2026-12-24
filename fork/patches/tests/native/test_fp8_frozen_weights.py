"""Ledger topics T34-T37: FP8 operands of frozen weights (roadmap train-native items 8 and 10); no GPU needed.

T34 caches each frozen weight's amax and builds its FP8 images from it; T35 adds the tiered Auto FP8 weight cache and
lets the dgrad use a forward image; T36 skips the dequantization of a QLoRA weight whose FP8 image is cached; T37
converts QLoRA storage (FP8 per-block, BnB NF4) straight to E4M3. All four are off by default and must produce the
bytes and scale of upstream's on-the-fly path (fork/docs/performance.md, "冻结权重的 FP8 操作数").

The host program fork/native/tests/host/fp8_frozen_check.cpp checks the decision tables exhaustively, the tiered
plan, and the images: the upstream quantizers and dequantizers named below are cut out of their sources, compiled as
host C++ with CUDA stubs and run thread by thread beside the fork's own kernels (surogate_fork/fp8_frozen_direct_
kernels.cuh); the images must agree byte for byte. With the CUDA headers (CUDA_HOME, CUDA_PATH or /usr/local/cuda) the
program also compares its E4M3 conversion model with cuda_fp8.h's host conversion. The pins below check that the
upstream code the fork copies or predicts is still what it was: the per-element expressions, the NF4 table, the
kernels the launchers run, the recipe conditions fp8_frozen_dispatch.cpp restates and the call sites in matmul.cpp.
GPU behaviour (timings, the first-touch comparison on the card) is unverified here; the measurement is in
fork/docs/performance.md.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
NATIVE = REPO / "fork/native"
HOST_CHECK = NATIVE / "tests/host/fp8_frozen_check.cpp"
CVT_REF = NATIVE / "tests/host/fp8_frozen_cvt_ref.cpp"
QUANT = REPO / "csrc/src/recipes/fp8_hybrid/kernels/quant.cu"
TRANSPOSE = REPO / "csrc/src/kernels/transpose_template.cuh"
BLOCK_QUANT = REPO / "csrc/src/kernels/block_quant.cu"
BNB = REPO / "csrc/src/kernels/bnb_quant.cu"
MATMUL = REPO / "csrc/src/runtime/ops/matmul.cpp"
RECIPE = REPO / "csrc/src/recipes/fp8_hybrid/fp8_hybrid_recipe.cpp"
WEIGHT_CACHE = REPO / "csrc/src/runtime/executor/graph_executor_weight_cache.cpp"
COMPILED_OPS_H = REPO / "csrc/src/runtime/executor/compiled_ops.h"
GRAPH_EXECUTOR_H = REPO / "csrc/src/runtime/executor/graph_executor.h"
GRAPH_EXECUTOR = REPO / "csrc/src/runtime/executor/graph_executor.cpp"
CAPS = REPO / "csrc/src/recipes/capability_predicates.h"
DISPATCH = NATIVE / "src/fp8_frozen_dispatch.cpp"
ARITH = NATIVE / "include/surogate_fork/fp8_frozen_arith.h"
CMAKE = NATIVE / "cmake/fork_native.cmake"

HOST_CHECK_NAMES = [
    "e4m3_model",
    "policy_forward",
    "policy_dgrad",
    "policy_after_prepare",
    "facts_forward",
    "facts_dgrad",
    "recipe_dgrad_layout",
    "plan_tiers",
    "amax_fused_transpose",
    "direct_fp8_block",
    "direct_nf4",
    "direct_nf4_double",
]


def definition(path: Path, signature: str) -> str:
    """The first definition matching `signature` (a regex) through its closing brace; comments and literals skipped."""
    text = path.read_text(encoding="utf-8")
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
            return text[match.start() : i + 1]
        i += 1
    raise AssertionError(f"{path.relative_to(REPO)}: unbalanced braces after {signature!r}")


def squash(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    return re.sub(r"\s+", " ", text).strip()


NF4_LUT = r"__device__ __constant__ float d_nf4_dequant_lut\[16\] = \{[^}]*\};"

CUTS = [
    (QUANT, r"__device__ __forceinline__ float fp8_scale_from_amax\("),
    (
        TRANSPOSE,
        r"template <int VEC_SIZE, typename F, typename TD, class TS>\s*__device__ void apply_and_transpose_helper\(",
    ),
    (
        QUANT,
        r"template <\s*typename FloatOut,\s*typename FloatIn,\s*typename _ =\s*std::enable_if_t<[^;{]*>>\s*"
        r"__global__ void quantize_with_abs_max_kernel\(",
    ),
    (
        QUANT,
        r"template <int BLK, class floatX>\s*__global__ void quantize_and_transpose_with_abs_max_kernel\(__nv_fp8_e4m3\* out",
    ),
    (BLOCK_QUANT, r"template <int BLOCK_SIZE = 128>\s*__global__ void dequantize_per_block_vec_kernel\("),
    (BNB, r"__device__ __forceinline__ float dDequantizeNF4\("),
    (BNB, r"__global__ void\s*kDequantizeBnBNF4Vectorized\("),
    (BNB, r"__global__ void kDequantizeBnBNF4Simple\("),
    (BNB, r"__global__ void kDequantizeBnBNF4DoubleVectorized\("),
    (BNB, r"__global__ void kDequantizeBnBNF4DoubleSimple\("),
]


def upstream_cut() -> str:
    parts = ["// Generated by fork/patches/tests/native/test_fp8_frozen_weights.py from the upstream sources.\n"]
    lut = re.search(NF4_LUT, BNB.read_text(encoding="utf-8"), re.S)
    assert lut, "bnb_quant.cu: d_nf4_dequant_lut not found"
    parts.append(lut.group(0))
    for path, signature in CUTS:
        parts.append(f"// {path.relative_to(REPO)}\n" + definition(path, signature))
    return "\n\n".join(parts) + "\n"


def _compiler():
    for name in (os.environ.get("CXX"), "c++", "g++", "clang++"):
        if name and shutil.which(name):
            return shutil.which(name)
    return None


def _cuda_include():
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if root and (Path(root) / "include/cuda_fp8.h").is_file():
            return Path(root) / "include"
    return None


@pytest.fixture(scope="module")
def host_binary(tmp_path_factory):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("the T34-T37 host checks need a C++17 compiler (CXX, c++, g++ or clang++)")
    work = tmp_path_factory.mktemp("fp8_frozen")
    (work / "fp8_frozen_upstream_cut.inc").write_text(upstream_cut(), encoding="utf-8")
    out = work / "fp8_frozen_check"
    # -ffp-contract=off: the cut upstream code and the fork header are compiled the same way, without contraction, so
    # the check compares the expressions themselves; on the device nvcc contracts both alike (performance.md).
    flags = [
        "-std=c++17",
        "-O2",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wno-unused-parameter",
        "-Wno-unknown-pragmas",
        "-Wno-sign-compare",  # upstream code cut out of .cu files
        "-I",
        str(work),
        "-I",
        str(NATIVE / "include"),
    ]
    sources = [str(HOST_CHECK)]
    cuda = _cuda_include()
    if cuda is not None:
        ref = work / "cvt_ref.o"
        result = subprocess.run(
            [compiler, "-std=c++17", "-O2", "-isystem", str(cuda), "-c", str(CVT_REF), "-o", str(ref)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        flags.append("-DFORK_CUDA_HEADERS")
        sources.append(str(ref))
    result = subprocess.run([compiler, *flags, *sources, "-o", str(out)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-6000:]
    return out, cuda is not None


@pytest.fixture(scope="module")
def host_checks(host_binary):
    binary, _ = host_binary
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=110)
    lines = [line for line in result.stdout.splitlines() if line.strip() and not line.startswith("info ")]
    return {line.split()[1].rstrip(":"): line for line in lines}, result.returncode


def test_the_host_program_runs_exactly_the_listed_checks(host_checks):
    checks, _ = host_checks
    assert list(checks) == HOST_CHECK_NAMES


@pytest.mark.parametrize("name", HOST_CHECK_NAMES)
def test_host_check(host_checks, name):
    checks, _ = host_checks
    assert checks[name].startswith("ok "), checks[name]


def test_the_8b_plan_message_states_the_summed_images():
    """plan_8b's failure message and performance.md name the 36-layer Qwen3-8B forward images: 6.47 GiB."""
    total = 36 * (6144 * 4096 + 4096 * 4096 + 24576 * 4096 + 4096 * 12288 + 4 * 32)
    stated = f"{total / 2**30:.1f} GiB"
    assert stated == "6.5 GiB"
    assert f"does not hold the {stated} forward images" in HOST_CHECK.read_text(encoding="utf-8")
    assert f"T35 全部前向图像（约 {stated}）" in (NATIVE.parent / "docs/performance.md").read_text(encoding="utf-8")


# ===================================================================================== source pins
def test_the_arith_header_copies_the_upstream_expressions():
    """fp8_frozen_arith.h restates five upstream expressions; each must still be in the upstream kernel it names."""
    quant = squash(QUANT.read_text(encoding="utf-8"))
    block = squash(BLOCK_QUANT.read_text(encoding="utf-8"))
    bnb = squash(BNB.read_text(encoding="utf-8"))
    assert "const float scale = fp8_max / fmaxf(amax, 1e-10f);" in quant
    assert "frexpf(scale, &e); return ldexpf(1.0f, e - 1);" in quant
    assert "bf16_vals[i] = (nv_bfloat16)(fp32_val * scale);" in block
    assert "const float scale0 = ((float)qabs0 - 128.0f) * scale0_dq + offset0_dq;" in bnb
    assert "const float local_abs_max = ((float)qabsmax - 128.0f) * scale + offset;" in bnb
    assert "out0.x = __float2bfloat16(dDequantizeNF4(b0 >> 4) * scale0);" in bnb
    assert "out[elem_idx] = (nv_bfloat16)(dDequantizeNF4(packed >> 4) * local_abs_max);" in bnb
    arith = squash(ARITH.read_text(encoding="utf-8"))
    assert "return ((float)qabsmax - 128.0f) * scale + offset;" in arith
    assert "return fp32_val * block_scale;" in arith
    assert "return code_value * absmax;" in arith


def test_the_nf4_table_is_upstreams():
    upstream = re.search(NF4_LUT, BNB.read_text(encoding="utf-8"), re.S).group(0)
    fork = re.search(r"#define SUROGATE_FORK_NF4_LUT(.*?)\}", ARITH.read_text(encoding="utf-8"), re.S).group(0)
    number = r"-?\d+\.\d+f"
    assert re.findall(number, upstream) == re.findall(number, fork)
    assert len(re.findall(number, upstream)) == 16


def test_the_launchers_run_the_kernels_the_check_cuts():
    """The comparison covers the kernels production launches: dequantize_per_block runs the vectorized per-block
    kernel; dequantize_bnb_nf4(_double) runs the vectorized kernel when aligned and n >= 8, else the simple one;
    quantize_with_abs_max and quantize_and_transpose_with_abs_max (E4M3, BF16 in) run the cut quantizers with BLK 8."""
    block = squash(definition(BLOCK_QUANT, r"void dequantize_per_block\(nv_bfloat16\* out"))
    for size in (128, 64, 256):
        assert f"dequantize_per_block_vec_kernel<{size}> <<<num_blocks, threads_per_block, 0, stream>>>" in block
    for name, vec, simple in [
        ("dequantize_bnb_nf4", "kDequantizeBnBNF4Vectorized<<<", "kDequantizeBnBNF4Simple<<<"),
        ("dequantize_bnb_nf4_double", "kDequantizeBnBNF4DoubleVectorized<<<", "kDequantizeBnBNF4DoubleSimple<<<"),
    ]:
        launcher = squash(definition(BNB, rf"void {name}\(nv_bfloat16\* out"))
        assert "if (aligned && n >= 8) {" in launcher and vec in launcher and simple in launcher
    imp = squash(definition(QUANT, r"void quantize_and_transpose_with_abs_max_imp\("))
    assert "const int BLK = std::is_same_v<floatIn, float> ? 4 : 8;" in imp
    assert "dim3 block_size = {8, 8};" in imp


def test_the_dispatch_restates_the_recipe_conditions():
    """fork_fp8_dgrad_decision and fork_fp8_forward_decision predict when the recipe reads the BF16 weight; the
    upstream conditions they restate must be unchanged."""
    matmul = squash(MATMUL.read_text(encoding="utf-8"))
    assert (
        "if (!used_recipe && mRecipe && mode == EMMTranspose::NT && a.Sizes[0] == mB * mT && allow_quant && "
        "!disable_qkv_recipe_bwd) {"
    ) in matmul
    assert (
        "if (mode == EMMTranspose::NT && d_out.DType == ETensorDType::FP32 && (a.DType != ETensorDType::FP32 || "
        "b.DType != ETensorDType::FP32)) {"
    ) in matmul
    assert "ctx.allow_fp8 = allow_quant && mRecipe->uses_fp8_hybrid_backward();" in matmul
    assert (
        "if (ctx.allow_fp8 && op.attrs.matmul_op.has_value()) { ctx.dout_quant = fp8_grad_buffer(mRunState, *op.attrs.matmul_op); if (!ctx.dout_quant || !ctx.dout_quant->Data) { ctx.allow_fp8 = false; } }"
        in matmul
    )
    recipe = squash(RECIPE.read_text(encoding="utf-8"))
    assert (
        'if (!ctx.allow_fp8 || !descriptor_allows_fp8(ctx.op_caps, "FP8HybridRecipe::forward_matmul") || '
        '!descriptor_allows_matmul_fp8_forward(ctx.matmul_caps, "FP8HybridRecipe::forward_matmul")) {'
    ) in recipe
    assert (
        'if (!ctx.allow_fp8 || !descriptor_allows_fp8(ctx.op_caps, "FP8HybridRecipe::backward_matmul") || '
        '!descriptor_allows_matmul_fp8_backward(ctx.matmul_caps, "FP8HybridRecipe::backward_matmul")) {'
    ) in recipe
    caps = squash(CAPS.read_text(encoding="utf-8"))
    assert 'return descriptor_allows_capability(caps, dsl::OpCapabilityFp8Eligible, context, "FP8Eligible");' in caps
    assert 'dsl::MatmulCapabilityFp8ForwardEligible, context, "FP8ForwardEligible");' in caps
    assert 'dsl::MatmulCapabilityFp8BackwardEligible, context, "FP8BackwardEligible");' in caps
    # the recipe's reading of a cached dgrad image, modelled by the host check recipe_dgrad_layout: (K, N) is W^T
    # and is tested first, (N, K) is W and is transposed per call
    bwd_recipe = squash(definition(RECIPE, r"void FP8HybridRecipe::backward_matmul\("))
    transposed_test = (
        "const bool cached_is_transposed = (cached_is_fp8 && cached_fp8->Rank == 2 && cached_fp8->Sizes[0] == K && "
        "cached_fp8->Sizes[1] == N);"
    )
    plain_test = (
        "} else if (cached_is_fp8 && cached_fp8->Rank == 2 && cached_fp8->Sizes[0] == N && cached_fp8->Sizes[1] == K) {"
    )
    assert transposed_test in bwd_recipe and plain_test in bwd_recipe
    step3 = bwd_recipe.index("if (cached_is_transposed) { if (!cached_fp8->scale()) {")
    assert bwd_recipe.index(transposed_test) < step3
    assert "const int N = ctx.C_out;" in bwd_recipe and "const int K = ctx.C_in;" in bwd_recipe


# Every executor read that feeds forward_facts / dgrad_facts (fp8_frozen_dispatch.cpp). The host checks facts_* test
# how the reads combine; these pins fix the reads themselves, so that a dispatch that, say, treats a trainable weight
# as frozen fails here.
DISPATCH_FORWARD_READS = [
    "in.allow_fp8 = ctx.allow_fp8;",
    "in.op_fp8_eligible = ctx.op_caps.has(OpCapabilityFp8Eligible);",
    "in.matmul_fp8_forward_eligible = ctx.matmul_caps.has(MatmulCapabilityFp8ForwardEligible);",
    "in.inp_quant_data = ctx.inp_quant && ctx.inp_quant->Data;",
    "in.trainable = mWeights.is_trainable(weight_name);",
    "in.external = mWeights.is_external(weight_name);",
    "in.weight = shape_of(weight_template);",
    "in.cache_hit = cached(mFP8Cache, weight_name);",
    "in.entry = e != nullptr;",
    "in.direct_ok = e && e->direct_ok;",
    "return ff::decide_forward(ff::forward_facts(in), s);",
]
DISPATCH_DGRAD_READS = [
    "const bool is_qkv_op = op.attrs.matmul_op.has_value() && *op.attrs.matmul_op == modules::MatmulOp::QKV;",
    "const bool fp8_bwd = mRecipe && mRecipe->uses_fp8_hybrid_backward();",
    "in.mode_nt = op.attrs.transpose == EMMTranspose::NT;",
    "in.dout_fp32 = d_out.DType == ETensorDType::FP32;",
    "in.a_fp32 = a.DType == ETensorDType::FP32;",
    "in.has_recipe = mRecipe != nullptr;",
    "in.a_rows_bt = a.Rank >= 1 && a.Sizes[0] == mB * mT;",
    "in.allow_quant = op.attrs.allow_quant;",
    "in.disable_qkv = disable_frozen_moe_qkv_recipe(is_qkv_op, skip_weight_grad, mConfig.NumExperts, b.DType, fp8_bwd);",
    "in.fp8_bwd = fp8_bwd;",
    "in.has_matmul_op = op.attrs.matmul_op.has_value();",
    "in.op_fp8_eligible = op.default_caps.has(OpCapabilityFp8Eligible);",
    "in.matmul_fp8_backward_eligible = op.matmul_caps.has(MatmulCapabilityFp8BackwardEligible);",
    "if (fp8_bwd && in.has_matmul_op) { Tensor* buf = fp8_grad_buffer(mRunState, *op.attrs.matmul_op); "
    "in.grad_buffer_data = buf && buf->Data; }",
    "in.skip_weight_grad = skip_weight_grad;",
    "in.trainable = mWeights.is_trainable(weight_name);",
    "in.external = mWeights.is_external(weight_name);",
    "in.weight = shape_of(b);",
    "in.cache_t_hit = cached(mFP8CacheT, weight_name);",
    "in.cache_hit = cached(mFP8Cache, weight_name);",
    "in.entry = e != nullptr;",
    "in.direct_t_ok = e && e->direct_t_ok;",
    "return ff::decide_dgrad(ff::dgrad_facts(in), s);",
]


def _assignments(body: str) -> list[str]:
    """The `in.<field> = ...;` statements of a function body, in order."""
    return re.findall(r"\bin\.\w+ = [^;]*;", body)


def test_the_dispatch_reads_are_pinned():
    fwd = squash(definition(DISPATCH, r"ff::Decision CompiledExecutor::fork_fp8_forward_decision\("))
    bwd = squash(definition(DISPATCH, r"ff::Decision CompiledExecutor::fork_fp8_dgrad_decision\("))
    for line in DISPATCH_FORWARD_READS:
        assert line in fwd, line
    for line in DISPATCH_DGRAD_READS:
        assert line in bwd, line
    # no other assignment to an input (a later `in.trainable = false;` would undo a pinned read)
    assert _assignments(fwd) == [x for x in DISPATCH_FORWARD_READS if x.startswith("in.")]
    expected_bwd = [x for x in DISPATCH_DGRAD_READS if x.startswith("in.")]
    expected_bwd.insert(
        expected_bwd.index("in.skip_weight_grad = skip_weight_grad;"), "in.grad_buffer_data = buf && buf->Data;"
    )
    assert _assignments(bwd) == expected_bwd
    shape = squash(definition(DISPATCH, r"ff::WeightShape shape_of\("))
    for line in (
        "w.bf16 = t.DType == ETensorDType::BF16;",
        "w.fp32 = t.DType == ETensorDType::FP32;",
        "w.rank = t.Rank;",
        "w.rows = t.Rank >= 1 ? static_cast<long>(t.Sizes[0]) : 0;",
        "w.cols = t.Rank >= 2 ? static_cast<long>(t.Sizes[1]) : 0;",
    ):
        assert line in shape, line
    helpers = squash(definition(DISPATCH, r"bool cached\("))
    assert "return it != cache->end() && it->second.initialized && it->second.weight.Data;" in helpers
    # the recipe's cached-image branches come before the branches that read ctx.weight
    fwd = squash(definition(RECIPE, r"void FP8HybridRecipe::forward_matmul\("))
    assert fwd.index(
        "if (ctx.cached_weight && ctx.cached_weight->Data && ctx.cached_weight->DType == ETensorDType::FP8_E4M3) {"
    ) < fwd.index("} else if (ctx.weight->DType == ETensorDType::BF16) {")
    assert "if (!ctx.weight->Data) {" in fwd  # T36/T37 guard of the BF16 fallback


def test_matmul_call_sites():
    matmul = squash(MATMUL.read_text(encoding="utf-8"))
    assert '#include "surogate_fork/fp8_frozen_weights.h"' in matmul
    fwd = squash(definition(MATMUL, r"void CompiledExecutor::dispatch_matmul\("))
    assert (
        "const auto fork_fp8 = fork_fp8_forward_decision(ctx, weight_name, b_template); "
        "Tensor& b = fork_fp8.skip_resolve ? b_template : resolve_weight();"
    ) in fwd
    assert "ctx.cached_weight = fork_fp8_image(fork_fp8, weight_name, b, false, fork_temps);" in fwd
    assert "if (fork_temps.owns(ctx.cached_weight)) ctx.cached_weight = nullptr;" in fwd
    # a missing image falls back to upstream's resolve before the recipe call
    assert fwd.index("if (!ctx.cached_fp4_data && !ctx.cached_weight) { ctx.weight = &resolve_weight(); }") < fwd.index(
        "mRecipe->forward_matmul(ctx);"
    )
    bwd = squash(definition(MATMUL, r"void CompiledExecutor::dispatch_matmul_backward\("))
    assert (
        "const auto fork_fp8 = fork_fp8_dgrad_decision(op, d_out, a, skip_weight_grad, fork_b_template); "
        "Tensor& b = fork_fp8.skip_resolve ? fork_b_template : resolve_tensor(op.inputs[2]);"
    ) in bwd
    assert "surogate_fork::fp8_frozen::switches().tiers" in bwd
    # the recipe's N and K are the weight's rows and cols
    assert "ctx.C_out = static_cast<int>(b.Sizes[0]);" in bwd
    # T35 hands the dgrad a forward image only where the recipe transposes it (not for a square weight)
    assert (
        "if (it != mFP8Cache->end() && it->second.initialized && it->second.weight.Data && "
        "surogate_fork::fp8_frozen::forward_image_serves_dgrad(it->second.weight.Sizes[0], "
        "it->second.weight.Sizes[1])) { ctx.cached_weight = &it->second.weight;"
    ) in bwd
    assert "ctx.cached_weight = fork_fp8_image(fork_fp8, weight_name, b, true, fork_temps);" in bwd
    assert (
        "if (fork_fp8.skip_resolve && !(ctx.allow_fp8 && ctx.cached_weight)) { "
        "ctx.weight = &resolve_tensor(op.inputs[2]);"
    ) in bwd
    assert bwd.index("ctx.weight = &resolve_tensor(op.inputs[2]);") < bwd.index("mRecipe->backward_matmul(ctx);")


def test_the_tiered_plan_filters_the_priming():
    cache = squash(WEIGHT_CACHE.read_text(encoding="utf-8"))
    assert "if (mForkFp8CachePlan && !mForkFp8CachePlan->caches_forward(name)) return;" in cache
    assert "if (mForkFp8CachePlan && !mForkFp8CachePlan->caches_transposed(name)) return;" in cache
    assert "surogate_fork::fp8_frozen::switches().tiers" in cache
    # the candidates are the weights fp8_weight_caches_fit counts
    fit = squash(definition(WEIGHT_CACHE, r"bool GraphExecutor::fp8_weight_caches_fit\("))
    assert (
        "return weight.Rank == 2 && (weight.DType == ETensorDType::BF16 || weight.DType == ETensorDType::FP32) && "
        "!mWeights.is_trainable(name) && !mWeights.work_is_transient(name);"
    ) in fit
    assert "const std::size_t margin = std::max<std::size_t>(std::size_t{2} << 30, total_bytes / 10);" in fit
    assert "mForkFp8CachePlan" in squash(GRAPH_EXECUTOR_H.read_text(encoding="utf-8"))
    assert "mForkFp8Frozen" in squash(COMPILED_OPS_H.read_text(encoding="utf-8"))


def test_priming_in_the_executor_captures_can_follow_the_decision():
    """The eager branches prime the FP8 block images when fp8_weight_cache_enabled() says so. The two capture branches
    of the executor's own graphs do the same under captures_follow_decision() (T35's tiers, or
    SUROGATE_FORK_FP8_CACHE_STRICT=1, which T93/T100 set); otherwise they prime everything, as upstream: the first
    evaluation capture of a run with fp8_weight_cache: off then builds every forward image (Qwen3-8B 3.1-6.5 GiB)."""
    text = GRAPH_EXECUTOR.read_text(encoding="utf-8")
    eager = "if (fp8_weight_cache_enabled()) {"
    capture = ("if (!surogate_fork::fp8_frozen::captures_follow_decision() || fp8_weight_cache_enabled()) {")
    for function, guards in (("execute_forward", [capture, eager, eager, eager, eager]),
                             ("execute_backward", [capture, capture, eager])):
        body = text[text.index(f"void GraphExecutor::{function}("):]
        body = squash(body[:body.index("auto run_ops = [&]()")])
        if function == "execute_forward":
            # T152 primes the backward's W^T before T130 plans, by the rule of the backward's own branches: its helper
            # gets fp8_weight_cache_enabled() and captures_follow_decision() (test_keep_gemm_fp8.py compares it).
            first = body.index("if (!in_capture && mCompiledExecutor->fork_keep_gemm_fp8_primes(")
            last = body.index("prime_fp8_weight_cache_transposed({});", first) + len("prime_fp8_weight_cache_transposed({});")
            hook = body[first:last]
            assert "keep_gemm_fp8::primes_transposed_before_forward( true, fp8_weight_cache_enabled()," in hook
            assert "surogate_fork::fp8_frozen::captures_follow_decision()))" in hook and ";" not in hook[:-1]
            body = body[:first] + body[last:]
        found = []
        for m in re.finditer(r"prime_fp8_weight_cache(_transposed)?\(\{\}\);", body):
            guard, at = max(((g, body.rfind(g, 0, m.start())) for g in (eager, capture)), key=lambda x: x[1])
            assert at >= 0 and "}" not in body[at:m.start()].replace("({})", ""), body[max(0, m.start() - 300):m.end()]
            found.append(guard)
        assert found == guards, function
    source = squash((NATIVE / "src/fp8_frozen_weights.cpp").read_text(encoding="utf-8"))
    assert ('bool captures_follow_decision() { return switches().tiers || env_on("SUROGATE_FORK_FP8_CACHE_STRICT"); }'
            in source)


def test_the_sources_are_compiled_into_the_library():
    cmake = CMAKE.read_text(encoding="utf-8")
    for name in ("fp8_frozen_weights.cpp", "fp8_frozen_direct.cu", "fp8_frozen_dispatch.cpp"):
        assert f'"${{SUROGATE_FORK_NATIVE_DIR}}/src/{name}"' in cmake
