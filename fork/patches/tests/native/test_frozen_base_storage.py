"""Ledger topics T113, T114: resident quantized frozen base (roadmap train-native item 16); no GPU needed.

SUROGATE_FORK_FROZEN_BASE_STORAGE=quantized_resident (T113) keeps only the FP8 or NVFP4 images of every eligible
frozen block weight of a LoRA run on fp8-hybrid or the CUTLASS nvfp4 recipe; quantized_resident_lean (T114,
fp8-hybrid only) keeps W^T images for square weights only and lets the dgrad of the others read the forward image,
which the recipe transposes per call. In the trainer's order of calls (the constructor compiles both graphs and
allocates the phase arenas, Python imports afterwards) the parameter store creates the candidates without storage,
the first compile gives the ineligible ones their storage before the arenas, and import_weights / init_weights write
each released weight into one transient buffer from which the executor builds its images. Default bf16 is upstream
(fork/docs/performance.md, "常驻的量化冻结 base").

The host program fork/native/tests/host/frozen_base_check.cpp checks the decisions of
surogate_fork/frozen_base_policy.h exhaustively, drives a device ledger through the trainer's order of calls with
those decisions (trainer_order) and prints the byte arithmetic of the Qwen3 shapes. The pins below check that the
upstream code the policy restates or relies on is still what it was: the order of calls in py_train.cpp,
dsl_model_execution.cpp and the Python trainers, the recipes' entry conditions and image use, the call sites in
dsl_param_store.cpp, matmul.cpp, graph_executor.cpp, graph_executor_weight_cache.cpp and dsl_model_weights.cpp, the
parameter store's and the allocator's behaviour that makes a freed weight read as released, and the NVFP4 scale
size formula. GPU behaviour (memory, speed, the card run) is unverified here.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
NATIVE = REPO / "fork/native"
HOST_CHECK = NATIVE / "tests/host/frozen_base_check.cpp"
POLICY = NATIVE / "include/surogate_fork/frozen_base_policy.h"
RUNTIME = NATIVE / "src/frozen_base_storage.cpp"
CMAKE = NATIVE / "cmake/fork_native.cmake"
MATMUL = REPO / "csrc/src/runtime/ops/matmul.cpp"
FP8_RECIPE = REPO / "csrc/src/recipes/fp8_hybrid/fp8_hybrid_recipe.cpp"
FP4_RECIPE = REPO / "csrc/src/recipes/nvfp4/nvfp4_recipe.cpp"
CAPS = REPO / "csrc/src/recipes/capability_predicates.h"
OP_TYPES = REPO / "csrc/src/runtime/executor/op_descriptor_types.h"
EXECUTOR = REPO / "csrc/src/runtime/executor/graph_executor.cpp"
EXECUTOR_H = REPO / "csrc/src/runtime/executor/graph_executor.h"
WEIGHT_CACHE = REPO / "csrc/src/runtime/executor/graph_executor_weight_cache.cpp"
MODEL_WEIGHTS = REPO / "csrc/src/runtime/dsl/dsl_model_weights.cpp"
PARAM_STORE = REPO / "csrc/src/runtime/dsl/dsl_param_store.cpp"
PARAM_STORE_H = REPO / "csrc/src/runtime/dsl/dsl_param_store.h"
ALLOCATOR = REPO / "csrc/src/utilities/allocator.cpp"
SAVE = REPO / "csrc/src/runtime/executor/compiled_ops_save.cpp"
EXEC_FWD = REPO / "csrc/src/runtime/executor/compiled_ops_execute_forward.cpp"
EXEC_BWD = REPO / "csrc/src/runtime/executor/compiled_ops_execute_backward.cpp"
FP4_QUANT = REPO / "csrc/src/recipes/nvfp4/kernels/quant_nvfp4_cutlass.cu"
LEDGER = REPO / "fork/patches/ledger.toml"
PY_TRAIN = REPO / "csrc/src/binding/py_train.cpp"
MODEL_EXEC = REPO / "csrc/src/runtime/dsl/dsl_model_execution.cpp"
TRAINERS = [REPO / p for p in ("surogate/train/trainer.py", "surogate/grpo/trainer.py", "surogate/dpo/trainer.py",
                               "surogate/train/distributed.py")]
PROBES = [REPO / "surogate/_fork/recompute_auto.py", REPO / "surogate/_fork/micro_batch_auto.py"]

HOST_CHECK_NAMES = [
    "mode_parse",
    "run_refusal",
    "consumers",
    "consumer_scan",
    "eligibility",
    "images",
    "lean_dgrad_layout",
    "served",
    "serve_facts",
    "convert_point",
    "first_step_peak",
    "bytes",
    "conversion_peak",
    "compile_and_fill",
    "trainer_order",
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


def _compiler():
    for name in (os.environ.get("CXX"), "c++", "g++", "clang++"):
        if name and shutil.which(name):
            return shutil.which(name)
    return None


@pytest.fixture(scope="module")
def host_checks(tmp_path_factory):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("the T113/T114 host checks need a C++17 compiler (CXX, c++, g++ or clang++)")
    out = tmp_path_factory.mktemp("frozen_base") / "frozen_base_check"
    flags = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(NATIVE / "include")]
    result = subprocess.run([compiler, *flags, str(HOST_CHECK), "-o", str(out)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-6000:]
    run = subprocess.run([str(out)], capture_output=True, text=True, timeout=110)
    lines = [line for line in run.stdout.splitlines() if line.strip()]
    checks = {line.split()[1].rstrip(":"): line for line in lines if not line.startswith("info ")}
    info = [line for line in lines if line.startswith("info ")]
    return checks, info, run.returncode


def test_the_host_program_runs_exactly_the_listed_checks(host_checks):
    checks, _, returncode = host_checks
    assert list(checks) == HOST_CHECK_NAMES
    assert returncode == sum(1 for line in checks.values() if not line.startswith("ok "))


@pytest.mark.parametrize("name", HOST_CHECK_NAMES)
def test_host_check(host_checks, name):
    checks, _, _ = host_checks
    assert checks[name].startswith("ok "), checks[name]


def test_the_8b_arithmetic_the_documentation_quotes(host_checks):
    """performance.md quotes these lines (Qwen3-8B, the D8 shapes): BF16 13.89 GB of block matmul weights; FP8 both
    images 13.89 GB, lean 7.55 GB, NVFP4 7.81 GB; with skip_quant_last_layers=4 12.35 GB released."""
    _, info, _ = host_checks
    text = "\n".join(info)
    assert "Qwen3-8B skip_last=0 fp8: BF16 released 13.89 GB, images 13.89 GB" in text
    assert "Qwen3-8B skip_last=0 fp8-lean: BF16 released 13.89 GB, images 7.55 GB" in text
    assert "Qwen3-8B skip_last=0 nvfp4: BF16 released 13.89 GB, images 7.81 GB" in text
    assert "Qwen3-8B skip_last=4 nvfp4: BF16 released 12.35 GB, images 6.95 GB" in text
    assert "conversion peak +0.201 GB" in text
    # the first-step peak with the conversion before the arenas (the converted state) and after them (BF16 + arenas)
    assert "conversion before the arenas +5.80 GB, after them +11.28 GB" in text
    # the trainer's order (construction defers, the compile releases, the import fills through one buffer)
    assert (
        "Qwen3-8B nvfp4 skip_last=4, arenas 11.20 GB (2048 tokens, recompute off), step extra 2.00 GB: upstream peak "
        "36.53 GB; switch: construction 2.49 GB, after the compile 15.23 GB, import +7.09 GB (largest buffer 0.201 GB), "
        "peak 24.18 GB, saving 12.35 GB"
    ) in text
    # T113-fp4-8b's own setting (examples/sft/qwen3/qwen3-lora-fp4.yaml as written)
    assert (
        "Qwen3-8B nvfp4 skip_last=4, arenas 1.84 GB (B=2 x 2048, recompute on), step extra 2.00 GB: upstream peak "
        "27.17 GB; switch: construction 2.49 GB, after the compile 5.87 GB, import +7.09 GB (largest buffer 0.201 GB), "
        "peak 14.82 GB, saving 12.35 GB"
    ) in text
    assert "Qwen3-8B fp8 lean, arenas 1.84 GB (B=2 x 2048, recompute on), step extra 2.00 GB: upstream peak 20.22 GB" in text
    assert "peak 13.88 GB, saving 6.34 GB" in text
    assert "import +13.99 GB (largest buffer 0.201 GB), peak 20.22 GB, saving -0.00 GB" in text


# ===================================================================================== source pins
def test_the_trainer_compiles_and_allocates_the_arenas_before_python_imports():
    """The order trainer_order drives: the rank thread builds the model (its DslParamStore), then allocate_run_state,
    which compiles both graphs (ensure_graphs_compiled -> compile_graphs, where the hook and the arena allocation
    sit), and only then reports ready; Python calls import_weights / init_weights on the constructed trainer. So the
    first compile never sees written weights (convert_point ReleaseBeforeFill)."""
    loop = squash(definition(PY_TRAIN, r"void MultiGPUPyTrainer::main_loop\("))
    create = "ctx.Model = modules::ModelFactory::create_lora_from_pretrained_config("
    alloc = "ctx.Model->allocate_run_state(mOptions, comm, B, T, true);"
    assert loop.index(create) < loop.index(alloc) < loop.index("mIsReady.fetch_add(1)")
    assert "import_weights" not in loop[: loop.index("while (mIsRunning.load()) { if (auto work = fetch_work(ctx)")]
    run_state = squash(definition(MODEL_EXEC, r"void DslModel::allocate_run_state\("))
    assert run_state.index("mExecutor = std::make_unique<GraphExecutor>(") < run_state.index("exec->ensure_graphs_compiled(B, T);")
    ensure = squash(definition(EXECUTOR_H, r"void ensure_graphs_compiled\(long B, long T\)"))
    assert "compile_graphs(B, T);" in ensure
    for path in TRAINERS:
        text = path.read_text(encoding="utf-8")
        assert "import_weights(" in text, path
        # every trainer is built before its weights are imported
        first_build = min(i for i in (text.find("SurogateTrainer("), text.find("_surogate.SurogateTrainer(")) if i >= 0)
        assert first_build < text.index(".import_weights("), path
    for path in PROBES:  # T93 and T100: constructed probes, weights from init_weights
        text = path.read_text(encoding="utf-8")
        assert ".init_weights()" in text and "import_weights(" not in text.replace("``import``", ""), path


def test_the_store_defers_the_candidates_at_construction():
    ctor = squash(definition(PARAM_STORE, r"DslParamStore::DslParamStore\("))
    assert (
        "if (entry.external || entry.managed_by_weight_manager || entry.storage_alias) { entry.tensor = "
        "Tensor::empty(dtype, shape); } else if (!surogate_fork::frozen_base::defer_storage(*this, name, dtype, shape, "
        "freeze_base, entry.tensor)) { entry.tensor = mAllocator->allocate(dtype, name.c_str(), "
        "EAllocationType::ON_DEVICE, shape); }"
    ) in ctor
    assert ctor.index("const bool freeze_base = lora_config && lora_config->enabled();") < ctor.index("defer_storage(")
    runtime = squash(definition(RUNTIME, r"bool defer_storage\("))
    assert "if (mode() == Mode::Bf16 || !frozen_base) return false;" in runtime
    assert "deferred_at_construction(mode(), frozen_base, true, dtype == ETensorDType::BF16," in runtime
    assert "out = Tensor::empty(dtype, shape);" in runtime
    # the export source is keyed by the store's address: a deferring store erases what a destroyed store at the same
    # address recorded, before it has a released weight, so export before a fill throws instead of reading that file
    assert runtime.index("sources().erase(&store);") < runtime.index("out = Tensor::empty(dtype, shape);")
    assert runtime.index("deferred_at_construction(") < runtime.index("sources().erase(&store);")
    fill = squash(definition(RUNTIME, r"void before_fill\("))
    assert "sources()[&store] = std::move(s);" in fill
    reload = squash(definition(RUNTIME, r"Tensor Reloader::reload_if_released\("))
    assert reload.index("auto it = sources().find(&store);") < reload.index("if (!impl->source.from_file) { throw")
    # nothing between construction and the first compile reads a parameter's bytes: the compile reads shapes only
    exe = EXECUTOR.read_text(encoding="utf-8")
    assert "mWeights.get(" not in exe and "mWeights.template_tensor(ref.name)" in exe


def test_fp8_recipe_entry_and_image_use():
    fwd = squash(definition(FP8_RECIPE, r"void FP8HybridRecipe::forward_matmul\("))
    assert (
        'if (!ctx.allow_fp8 || !descriptor_allows_fp8(ctx.op_caps, "FP8HybridRecipe::forward_matmul") || '
        '!descriptor_allows_matmul_fp8_forward(ctx.matmul_caps, "FP8HybridRecipe::forward_matmul")) {'
    ) in fwd
    assert "if (!ctx.inp_quant || !ctx.inp_quant->Data) { throw" in fwd
    cached = "if (ctx.cached_weight && ctx.cached_weight->Data && ctx.cached_weight->DType == ETensorDType::FP8_E4M3) {"
    assert fwd.index(cached) < fwd.index("} else if (ctx.weight->DType == ETensorDType::BF16) {")
    assert "if (!ctx.weight->Data) {" in fwd and "SUROGATE_FORK_FROZEN_BASE_STORAGE=bf16" in fwd
    bwd = squash(definition(FP8_RECIPE, r"void FP8HybridRecipe::backward_matmul\("))
    assert (
        'if (!ctx.allow_fp8 || !descriptor_allows_fp8(ctx.op_caps, "FP8HybridRecipe::backward_matmul") || '
        '!descriptor_allows_matmul_fp8_backward(ctx.matmul_caps, "FP8HybridRecipe::backward_matmul")) {'
    ) in bwd
    assert "if (!ctx.dout_quant || !ctx.dout_quant->Data) { throw" in bwd
    assert "const int N = ctx.C_out;" in bwd and "const int K = ctx.C_in;" in bwd
    assert (
        "(cached_is_fp8 && cached_fp8->Rank == 2 && cached_fp8->Sizes[0] == K && cached_fp8->Sizes[1] == N)"
    ) in bwd
    assert "} else if (cached_is_fp8 && cached_fp8->Rank == 2 && cached_fp8->Sizes[0] == N && cached_fp8->Sizes[1] == K) {" in bwd
    # without an image the dgrad quantizes ctx.weight: the case require_dgrad_served refuses
    assert bwd.index("} else if (!cached_is_transposed) {") < bwd.index("abs_max(weight_e4m3.abs_max(), *ctx.weight")


def test_nvfp4_recipe_entry_and_image_use():
    for fn, half in (("forward_matmul", "forward"), ("backward_matmul", "backward")):
        body = squash(definition(FP4_RECIPE, rf"void NVFP4Recipe::{fn}\("))
        assert (
            f'if (!ctx.allow_fp4 || !descriptor_allows_fp4(ctx.op_caps, "NVFP4Recipe::{fn}") || '
            f'!descriptor_allows_matmul_fp4_{half}(ctx.matmul_caps, "NVFP4Recipe::{fn}")) {{'
        ) in body
        assert f"if (mConfig.backend == EMatmulBackend::CUTLASS) {{ {fn}_cutlass(ctx); return; }}" in body
        cutlass = squash(definition(FP4_RECIPE, rf"void NVFP4Recipe::{fn}_cutlass\("))
        assert "(ctx.cached_fp4_data != nullptr && ctx.cached_fp4_scales != nullptr && ctx.cached_fp4_amax != nullptr)" in cutlass


def test_capability_predicates_are_flag_tests():
    """served() reads op_caps.has / matmul_caps.has; the recipes' context variants add only logging and refuse an
    empty descriptor, which has() refuses too."""
    caps = squash(CAPS.read_text(encoding="utf-8"))
    assert "inline bool descriptor_allows_capability(dsl::OpCapabilities caps, std::uint32_t flag) { return caps.has(flag); }" in caps
    assert "if (caps.flags == dsl::OpCapabilityNone) {" in caps and "const bool allowed = caps.has(flag);" in caps
    assert "if (caps.flags == dsl::MatmulCapabilityNone) {" in caps
    assert "return (flags & flag) == flag;" in squash(OP_TYPES.read_text(encoding="utf-8"))


def test_matmul_call_sites():
    matmul = squash(MATMUL.read_text(encoding="utf-8"))
    assert '#include "surogate_fork/frozen_base_storage.h"' in matmul
    fwd = squash(definition(MATMUL, r"void CompiledExecutor::dispatch_matmul\("))
    guard = "surogate_fork::frozen_base::require_forward_served(mWeights, weight_name, ctx, mRecipe->is_nvfp4_cutlass());"
    assert fwd.index("if (!ctx.cached_fp4_data && !ctx.cached_weight) { ctx.weight = &resolve_weight(); }") < fwd.index(guard)
    assert fwd.index(guard) < fwd.index("mRecipe->forward_matmul(ctx);")
    assert (
        'if (!used_recipe) { surogate_fork::frozen_base::require_bf16(mWeights, weight_name, "the BF16 matmul"); '
        "Tensor& b = resolve_weight();"
    ) in fwd
    # the recipe path is entered only for the trainer's own rows: decode, tiled MLP and the like take the BF16 GEMM
    assert "if (mRecipe && op.attrs.transpose == EMMTranspose::NT && a.Sizes[0] == mB * mT && !is_shared_weight) {" in fwd
    bwd = squash(definition(MATMUL, r"void CompiledExecutor::dispatch_matmul_backward\("))
    dguard = "surogate_fork::frozen_base::require_dgrad_served(mWeights, weight_name, ctx, mRecipe->is_nvfp4_cutlass());"
    assert bwd.index("ctx.allow_fp8 = false;") < bwd.index(dguard)  # the E5M2 buffer test runs first
    assert bwd.index("ctx.cached_fp4_data = &it->second.data;") < bwd.index(dguard)
    assert bwd.index(dguard) < bwd.index("mRecipe->backward_matmul(ctx);")
    assert (
        "(surogate_fork::fp8_frozen::switches().tiers || "
        "surogate_fork::frozen_base::lean_dgrad_reads_forward_image(mWeights, weight_name))"
    ) in bwd
    assert (
        'if (!used_recipe) { surogate_fork::frozen_base::require_bf16(mWeights, weight_name, "the BF16 matmul backward");'
    ) in bwd
    assert 'surogate_fork::frozen_base::require_bf16(mWeights, weight_name, "the FP32 matmul backward");' in bwd


def test_the_frozen_moe_qkv_dgrad_rule_is_what_the_policy_excludes():
    """ineligible_reason refuses the QKV weight of a model with experts because its frozen dgrad takes the BF16 GEMM."""
    policy = squash((REPO / "csrc/src/runtime/ops/matmul_backward_policy.h").read_text(encoding="utf-8"))
    assert "const bool streamed_fp8 = weight_dtype == ETensorDType::FP8_E4M3 && fp8_hybrid_backward;" in policy
    assert "return qkv && frozen && experts > 0 && !streamed_fp8;" in policy
    runtime = squash(RUNTIME.read_text(encoding="utf-8"))
    assert "w.moe_qkv = op_kind == modules::MatmulOp::QKV && mConfig.NumExperts > 0;" in runtime


def test_a_parameter_resolves_through_the_store_every_pass():
    """The guards see a released weight because the executor reads parameters from the store (mTensors is reset at
    every forward and backward), and the store hands out its own entry, which the conversion frees in place."""
    assert "case TensorSlot::Parameter: return mWeights.get(ref.name);" in squash(SAVE.read_text(encoding="utf-8"))
    for path in (EXEC_FWD, EXEC_BWD):
        assert "mTensors.assign(static_cast<std::size_t>(graph.num_tensors), Tensor{});" in squash(
            path.read_text(encoding="utf-8")
        )
    get = squash(definition(PARAM_STORE, r"Tensor& DslParamStore::get\(const std::string& name\)"))
    assert get.endswith("return it->second.tensor; }")
    free = squash(definition(ALLOCATOR, r"void TensorAllocator::free\(Tensor& tensor\)"))
    assert "CUDA_CHECK(cudaFree(it->Pointer));" in free and free.endswith("tensor.Data = nullptr; }")


def test_graph_executor_hooks():
    text = squash(EXECUTOR.read_text(encoding="utf-8"))
    assert (
        "base_persistent_bytes = mWeights.rebindable_persistent_bytes(*mCompiledForward); "
        "if (surogate_fork::frozen_base::params_stay_out_of_arena()) base_persistent_bytes = 0;"
    ) in text
    assert "if (base_persistent_bytes > 0) { mWeights.release_storage_for_persistent_arena(" in text
    assert (
        "if (!surogate_fork::frozen_base::params_stay_out_of_arena()) "
        "mWeights.rebind_to_persistent_arena(*mCompiledForward, mPhaseArenas, mRunState.MainStream);"
    ) in text
    fwd = squash(definition(EXECUTOR, r"void GraphExecutor::execute_forward\("))
    conv = "fork_frozen_base_convert(in_capture);"
    assert fwd.index("compile_graphs(B, T);") < fwd.index(conv)
    assert fwd.index(conv) < fwd.index("prime_fp8_weight_cache({});")
    assert fwd.index(conv) < fwd.index("trace_or_execute_cuda_graph_with_stack(")
    header = squash(EXECUTOR_H.read_text(encoding="utf-8"))
    assert (
        "void fork_frozen_base_convert_at_compile(); void fork_frozen_base_convert(bool in_capture); "
        "bool mForkFrozenBaseDone = false;"
    ) in header
    public = header[header.index("class GraphExecutor final") : header.index("private: void init(const GraphExecutorOptions& options);")]
    assert (
        "bool fork_frozen_base_converted() const; "
        "bool fork_frozen_base_fill(const std::string& name, Tensor& bf16, std::size_t* new_image_bytes);"
    ) in public


def test_the_conversion_runs_before_the_phase_arenas_are_allocated():
    """At the first compile the conversion sits after both graphs are compiled and before the phase arenas are
    released and allocated: the arenas then take the memory the BF16 copies left, and the first step's peak is the
    converted state (first_step_peak). A conversion at the first forward would hold BF16 base and arenas at once."""
    comp = squash(definition(EXECUTOR, r"void GraphExecutor::compile_graphs\(long B, long T\)"))
    hook = "fork_frozen_base_convert_at_compile();"
    assert comp.count(hook) == 1
    assert comp.index("if (mPhaseArenas.allocated) { throw") < comp.index(hook)
    assert comp.index("mCompiledBackward = std::make_unique<CompiledGraph>(") < comp.index(hook)
    assert comp.index("dsl::finalize_save_for_bwd(*mCompiledForward,") < comp.index(hook)
    assert comp.index(hook) < comp.index("dsl::release_phase_arenas(mPhaseArenas);")
    assert comp.index(hook) < comp.index("dsl::compute_arena_sizes(mPhaseArenas,")
    assert comp.index(hook) < comp.index("dsl::allocate_phase_arenas(mPhaseArenas);")
    at = squash(definition(RUNTIME, r"void GraphExecutor::fork_frozen_base_convert_at_compile\("))
    assert (
        "fb::convert_point( true, mCompiledForward && mCompiledBackward, mPhaseArenas.allocated, "
        "mWeights.contents_valid());"
    ) in at
    assert "if (at != fb::ConvertPoint::AtCompile && at != fb::ConvertPoint::ReleaseBeforeFill) return;" in at
    assert at.index("cudaStreamIsCapturing(mRunState.MainStream, &status)") < at.index("fork_frozen_base_convert(capturing);")
    # the store's flag is the one import_weights / init_weights set (mark_contents_valid), read as is
    store_h = squash(PARAM_STORE_H.read_text(encoding="utf-8"))
    assert "bool contents_valid() const { return mContentsValid; }" in store_h
    assert "void DslParamStore::mark_contents_valid() { mContentsValid = true;" in squash(PARAM_STORE.read_text(encoding="utf-8"))
    # nothing between the conversion and the arenas re-allocates the parameters: their base slab is 0 under the
    # switch, so release_storage_for_persistent_arena is not called and the rebind is skipped (test_graph_executor_hooks)


def test_the_runtime_glue_uses_the_policy_functions():
    """The decisions live in frozen_base_policy.h (tested by the host checks); the runtime only reads facts. The
    conversion synchronizes the stream after the images are written and before the BF16 storage is freed."""
    runtime = squash(RUNTIME.read_text(encoding="utf-8"))
    assert "if (!served(serve_facts(call_facts(ctx, nvfp4_cutlass, false)))) {" in runtime
    assert "if (!served(serve_facts(call_facts(ctx, nvfp4_cutlass, true)))) {" in runtime
    facts = squash(definition(RUNTIME, r"CallFacts call_facts\("))
    for line in (
        "c.backward = backward;",
        "c.fp8_buffer = backward ? (ctx.dout_quant && ctx.dout_quant->Data) : (ctx.inp_quant && ctx.inp_quant->Data);",
        "c.cached_fp8 = img && img->Data;",
        "c.cached_e4m3 = img->DType == ETensorDType::FP8_E4M3;",
        "c.cached_rank = img->Rank;",
        "c.cached_rows = img->Rank >= 1 ? static_cast<long>(img->Sizes[0]) : 0;",
        "c.cached_cols = img->Rank >= 2 ? static_cast<long>(img->Sizes[1]) : 0;",
        "c.c_out = ctx.C_out;",
        "c.c_in = ctx.C_in;",
        "c.fp4_data = ctx.cached_fp4_data != nullptr;",
        "c.fp4_scales = ctx.cached_fp4_scales != nullptr;",
        "c.fp4_amax = ctx.cached_fp4_amax != nullptr;",
    ):
        assert line in facts, line
    conv = squash(definition(RUNTIME, r"void GraphExecutor::fork_frozen_base_convert\(bool in_capture\)"))
    assert "const std::vector<char> in_tile = fb::tile_mask(g.ops.size(), ranges);" in conv
    assert "f.backward_graph = backward;" in conv
    assert "f.in_tile_group = in_tile[i] != 0;" in conv
    assert "fb::tally(consumers[n], fb::consumer_of_input(f, k));" in conv
    assert "fb::tally(consumers[ref.name], fb::consumer_of_output(f));" in conv
    assert "w.consumers = it->second.count; w.consumers_ok = it->second.ok;" in conv
    assert "switch (fb::compile_action(why == nullptr, has_storage, written)) {" in conv
    assert "w.own_allocation = !has_storage || !(arena_lo && p >= arena_lo && p < arena_hi);" in conv
    # written weights: the images first (fork_frozen_base_fill synchronizes), then the free
    build = conv[conv.index("case fb::CompileAction::BuildAndFree:") : conv.index("case fb::CompileAction::Free:")]
    assert build.index("if (!fork_frozen_base_fill(name, t, &image_bytes)) {") < build.index("mRunState.Allocator->free(t);")
    alloc = conv[conv.index("case fb::CompileAction::Keep:") : conv.index("case fb::CompileAction::BuildAndFree:")]
    assert "t = mRunState.Allocator->allocate(t.DType, name.c_str(), EAllocationType::ON_DEVICE, shape);" in alloc
    fill = squash(definition(RUNTIME, r"bool GraphExecutor::fork_frozen_base_fill\("))
    assert fill.index("reset();") < fill.index("get_fp8_cached_weight(name, bf16, stream)")
    assert fill.index("get_fp4_cached_weight_transposed(name, bf16, stream)") < fill.index("CUDA_CHECK(cudaStreamSynchronize(stream));")
    assert "} catch (...) { reset(); throw; }" in fill
    # the Filler: one buffer at a time, written on its stream, freed only after the images exist
    complete = squash(definition(RUNTIME, r"void Filler::complete\("))
    assert complete.index("CUDA_CHECK(cudaStreamSynchronize(mStream));") < complete.index(
        "mExecutor->fork_frozen_base_fill(name, mBuffer, &mImageBytes);"
    ) < complete.index("mAllocator.free(mBuffer);")
    target = squash(definition(RUNTIME, r"Tensor& Filler::target\("))
    assert target.startswith("Tensor& Filler::target(const std::string& name, Tensor& param) { complete();")
    assert "switch (fill_target( true, converted)) {" in target
    # a forward before a complete fill throws instead of letting a priming loop read a weight without storage
    assert "if (fb::mode() != fb::Mode::Bf16 && fb::fill_pending(mWeights)) {" in conv
    assert "fb::set_unfilled(mWeights, n_unwritten > 0);" in conv
    assert "set_unfilled(mStore, false);" in squash(definition(RUNTIME, r"void Filler::finish\("))
    assert "set_unfilled(mStore, true);" in target
    assert "if (mBuffer.Data) { try { mAllocator.free(mBuffer); } catch (...) { } }" in squash(
        definition(RUNTIME, r"Filler::~Filler\(")
    )


def test_weight_cache_hooks_and_the_priming_the_conversion_relies_on():
    each = squash(definition(WEIGHT_CACHE, r"void GraphExecutor::for_each_fp8_cacheable_weight\("))
    skip = "if (surogate_fork::frozen_base::released(mWeights, weight_name)) { continue; }"
    assert each.index(skip) < each.index("fn(weight_name, mWeights.get(weight_name));")
    # an initialized image is never written again: the later priming and prefetch calls do not read the BF16 copy
    for sig in (r"const Tensor\* GraphExecutor::get_fp8_cached_weight\(", r"GraphExecutor::get_fp8_cached_weight_transposed\("):
        assert "if (!it->second.initialized) {" in squash(definition(WEIGHT_CACHE, sig))
    fp4 = squash(definition(WEIGHT_CACHE, r"GraphExecutor::get_fp4_cached_weight\(const std::string& name"))
    assert "if (it != mFP4WeightCache.end() && it->second.initialized) { return &it->second; }" in fp4
    fp4t = squash(definition(WEIGHT_CACHE, r"GraphExecutor::get_fp4_cached_weight_transposed\("))
    assert 'if (std::getenv("SUROGATE_DISABLE_FP4_WEIGHT_CACHE_T") != nullptr) { return nullptr; }' in fp4t
    assert "if (!it->second.initialized) {" in fp4t
    prefetch = squash(definition(WEIGHT_CACHE, r"void GraphExecutor::prefetch_layer_weights\("))
    assert "if (!it->second.initialized) {" in prefetch


def test_model_weight_hooks():
    init = squash(definition(MODEL_WEIGHTS, r"void DslModel::init_weights\("))
    assert (
        "Tensor& param = fork_fill.target(name, use_weight_manager ? mWeightManager->get_master(name) : "
        "mParams->get(name));"
    ) in init
    assert init.index("fork_fill.target(name,") < init.index("fill(param, [&](Tensor& t) { fill_normal(")
    assert init.index("++subseq; }") < init.index('fork_fill.finish("init_weights");') < init.index("if (lora_enabled())")
    assert "*mParams, dynamic_cast<GraphExecutor*>(mExecutor.get()), *mAllocator, nullptr);" in init
    assert init.index("surogate_fork::frozen_base::before_fill(*mParams, nullptr, false, mAdapterPath);") < init.index(
        "mParams->mark_contents_valid();"
    )
    imp = squash(definition(MODEL_WEIGHTS, r"void DslModel::import_weights\("))
    assert imp.index("surogate_fork::frozen_base::before_fill(*mParams, &file_name, allow_cast, mAdapterPath);") < imp.index(
        "mParams->mark_contents_valid();"
    )
    assert (
        "Tensor& param = fork_fill.target(name, mWeightManager ? mWeightManager->get_master(name) : mParams->get(name));"
    ) in imp
    assert "*mParams, dynamic_cast<GraphExecutor*>(mExecutor.get()), *mAllocator, adapter_stream);" in imp
    assert imp.index("cudaStream_t adapter_stream =") < imp.index("surogate_fork::frozen_base::Filler fork_fill(")
    # the loader, the adapter merge and the gate-first swap write the target, then the next target() builds images
    assert imp.index("fork_fill.target(name,") < imp.index("loader.load_param(name, param, allow_cast,")
    assert imp.index("adapter_merger->apply(name, param, adapter_stream);") < imp.index('fork_fill.finish("import_weights");')
    assert imp.index('fork_fill.finish("import_weights");') < imp.index("loader.resolve_tied_params(")
    # the reload repeats import's per-parameter steps: the loader with the import mapping, then the adapter merge
    assert "DslWeightLoader loader(reader, mHfMapping, *mConfig, *mAllocator, shard_config, moe_config);" in imp
    assert "adapter_merger->apply(name, param, adapter_stream);" in imp
    exp = squash(definition(MODEL_WEIGHTS, r"void DslModel::export_weights\("))
    reload = "if (!full.Data) full = fork_reload.reload_if_released(*mParams, name, mHfMapping, *mConfig, *mAllocator, stream);"
    assert exp.index(reload) < exp.index("if (spec->gate_first) {", exp.index(reload))
    assert exp.index(reload) < exp.index("exports_of(name, full.Data ? full : source_of(name), param_exports);")
    assert "if (full.Data) mAllocator->free(full);" in exp
    shared = squash(definition(MODEL_WEIGHTS, r"DslModel::shared_base_weights\("))
    assert "surogate_fork::frozen_base::refuse_shared_base();" in shared
    runtime = squash(RUNTIME.read_text(encoding="utf-8"))
    assert "impl->loader = std::make_unique<dsl::DslWeightLoader>(*impl->reader, import_mapping, config, allocator);" in runtime
    assert "if (mImpl->merger) mImpl->merger->apply(name, out, stream);" in runtime


def test_nvfp4_scale_size_formula():
    body = squash(definition(FP4_QUANT, r"size_t compute_nvfp4_cutlass_scale_size\("))
    assert "int num_scale_cols = div_ceil(cols, kNVFP4BlockSize);" in body
    assert "int aligned_rows = div_ceil(rows, kNVFP4TileDim) * kNVFP4TileDim;" in body
    assert "int aligned_cols = div_ceil(num_scale_cols, 4) * 4;" in body
    text = FP4_QUANT.read_text(encoding="utf-8")
    assert "constexpr int kNVFP4BlockSize = 16;" in text and "constexpr int kNVFP4TileDim = 128;" in text


def test_the_source_is_compiled_into_the_library_and_the_topics_are_recorded():
    assert '"${SUROGATE_FORK_NATIVE_DIR}/src/frozen_base_storage.cpp"' in CMAKE.read_text(encoding="utf-8")
    ledger = LEDGER.read_text(encoding="utf-8")
    for topic in ("T113", "T114"):
        assert f'id = "{topic}"' in ledger
    assert "SUROGATE_FORK_FROZEN_BASE_STORAGE" in POLICY.read_text(encoding="utf-8")
