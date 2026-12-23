"""Ledger topics T62 and T63 (fewer launches on the GGUF K-quant decode path), runnable without a GPU.

T62 (SUROGATE_FORK_GGML_FUSED_PROJECTIONS=1) runs the projections of one quantised activation -- q, k, (gate,) v,
and gate and up where the SwiGLU pair is above the fused SwiGLU kernel's 64 MiB limit -- as one grid of
dense_decode rows. T63 (SUROGATE_FORK_GGML_NORM_Q8=1) lets the decode rmsnorm in front of an attention or MLP block
write the q8_1 planes of its output, so the quantise launch of those projections goes away. Both are meant to be
bit-identical to upstream; the kernels are in fork/native/serve/ggml/ggml_decode_fusion.cu.

What runs here:

1. fork/native/tests/host/ggml_decode_fusion_check.cpp (host C++, no CUDA). It compiles the CUDA-free headers the
   kernels and the call sites use (ggml_q8_planes_arith.h, ggml_decode_ranges.h, ggml_norm_q8.h), not copies:
   whole rows of the fused norm's quantise, emulated lane by lane on the header's layout, against a transcription
   of upstream's quantize_q8_1_planes_kernel, bit for bit, with an fp64 oracle and negative controls; the fused
   projection launch's table and per-block selection cover every row once with the right range; its admission
   equals run_dense's row-kernel condition, which this file extracts from ggml_linear.cu and passes in; the norm's
   kernel choice stays in the kernels' shapes; the window scopes the binding. The device code around those
   headers (shuffles, loads, stores, dot products) is checked only by the GPU test.
2. Source pins: the upstream code the fork kernels copy or mirror is what they copied (digests of the bodies of
   dense_decode_kernel, dense_k_dots, quantize_q8_1_planes_kernel, rmsnorm_cta_bf16x2_kernel,
   rmsnorm_d2048_bf16x2_kernel, rmsnorm_cta_block, launch_rmsnorm, rmsnorm_launch and rmsnorm_impl, and the
   run_dense row-kernel condition); the upstream hunks are present and each window closes right after the
   projection it serves; the switches are the documented ones and default off; the build wiring and the ledger.
3. With nvcc found (CUDA_HOME, CUDA_PATH, PATH): the fork kernels compile for sm_120a without local memory, and
   their floating-point instruction counts equal upstream's: the fused projection kernel of one format against
   dense_decode_kernel of that format, and the fused norm with its quantise cut out against the upstream norm.

A failing digest means upstream changed code the fork copied: re-copy it into ggml_decode_fusion.cu (or drop the
topic if upstream fused the launches itself), then update the digest here. GPU behaviour (bits, launch counts,
time) is unverified here; sinfer_fork_ggml_decode_fusion_test (fork/native/tests/test-fork-ggml-decode-fusion.cpp)
and fork/docs/performance.md give the RTX 5090 checks.
"""

import hashlib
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
RUNTIME = SERVE / "family/impl/runtime"
FORK_INCLUDE = REPO / "fork/native/include"
FORK_CU = REPO / "fork/native/serve/ggml/ggml_decode_fusion.cu"
FORK_H = FORK_INCLUDE / "surogate_fork/ggml_decode_fusion.h"
RANGES_H = FORK_INCLUDE / "surogate_fork/ggml_decode_ranges.h"
NORM_H = FORK_INCLUDE / "surogate_fork/ggml_norm_q8.h"
ARITH_H = FORK_INCLUDE / "surogate_fork/ggml_q8_planes_arith.h"
HOST_CHECK = REPO / "fork/native/tests/host/ggml_decode_fusion_check.cpp"
GPU_TEST = REPO / "fork/native/tests/test-fork-ggml-decode-fusion.cpp"
FORK_CMAKE = REPO / "fork/native/cmake/fork_native.cmake"
LEDGER = REPO / "fork/patches/ledger.toml"
PERFORMANCE = REPO / "fork/docs/performance.md"
SWITCHES = ("SUROGATE_FORK_GGML_FUSED_PROJECTIONS", "SUROGATE_FORK_GGML_NORM_Q8")

HOST_CASES = [
    "q8_planes_random",
    "q8_planes_zero_and_signed_zero",
    "q8_planes_ties",
    "q8_planes_extremes",
    "q8_planes_row_widths",
    "q8_planes_negative_controls",
    "ranges_pick_covers_every_row_once",
    "ranges_build_refusals",
    "ranges_admission_is_run_dense",
    "columns_go_first",
    "norm_route_stays_in_kernel_shapes",
    "norm_planes_reserve_covers_every_captured_width",
    "norm_window_scopes_the_binding",
]

#: Digests of the upstream bodies the fork copies or mirrors (comments dropped, whitespace collapsed), at 282f9901.
UPSTREAM_DIGESTS = {
    "dense_decode_kernel": (GGML / "ggml_dense_decode.cuh", r"void\s+dense_decode_kernel\(", "390b81e6816d56f5"),
    # With T58's widened static_assert (Columns 1..8); upstream's own text, 1 or 2 columns, is 5636b0dba97d4989.
    "dense_k_dots": (GGML / "ggml_dense_decode.cuh", r"dense_k_dots\(const typename", "b1a292738912dcaf"),
    "quantize_q8_1_planes_kernel": (GGML / "ggml_q8_1.cu", r"void quantize_q8_1_planes_kernel\(", "83a626197e88b40d"),
    "rmsnorm_cta_bf16x2_kernel": (SERVE / "ops/kernel/rmsnorm.cuh", r"void rmsnorm_cta_bf16x2_kernel\(", "c270d9200a8c9370"),
    "rmsnorm_d2048_bf16x2_kernel": (SERVE / "ops/kernel/rmsnorm.cuh", r"void rmsnorm_d2048_bf16x2_kernel\(", "dff5120429baf729"),
    "rmsnorm_cta_block": (SERVE / "ops/launcher/rmsnorm.cu", r"constexpr int rmsnorm_cta_block\(", "caa97ff77e380b0e"),
    # With T89's dependent-launch hook in the d2048 branch; upstream's own text is 614535c7c4d4b06e.
    "launch_rmsnorm": (SERVE / "ops/launcher/rmsnorm.cu", r"void launch_rmsnorm\(const Tensor& x", "a066ec5bc43bdf4e"),
    "rmsnorm_launch": (
        SERVE / "ops/launcher/rmsnorm.cu",
        r"void rmsnorm_launch\(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,\s*const Tensor\* z, GatedRmsGate",
        "9ad040d29059ab50",
    ),
    "rmsnorm_impl": (SERVE / "ops/wrapper/rmsnorm.cpp", r"void rmsnorm_impl\(", "b50606544dac71da"),
}


def definition(path: Path, signature: str) -> str:
    """The text of the first definition matching `signature` (a regex), through its closing brace."""
    text = path.read_text(encoding="utf-8")
    match = re.search(signature, text)
    assert match, f"{path.relative_to(REPO)}: no definition matching {signature!r}"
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


def balanced(text: str, start: int) -> str:
    """The parenthesised expression that opens at text[start] == "(", parentheses included."""
    assert text[start] == "("
    depth = 0
    for j in range(start, len(text)):
        depth += {"(": 1, ")": -1}.get(text[j], 0)
        if depth == 0:
            return text[start : j + 1]
    raise AssertionError("unbalanced parentheses")


def without_t89_hook(run_dense: str) -> str:
    """run_dense without T89's dependent-launch hook, which sits between the row-kernel condition and its launch."""
    return re.sub(r"// fork T89:[^\n]*\n\s*if \(surogate_fork::decode_pdl::dense_decode\(.*?\{ return; \}", "", run_dense,
                  flags=re.S)


def upstream_row_kernel_condition() -> str:
    """run_dense's condition for dense_decode_kernel<Codec>: the `if` that guards its launch."""
    run_dense = definition(GGML / "ggml_linear.cu", r"void run_dense\(")
    head = without_t89_hook(run_dense)[: without_t89_hook(run_dense).index("dense_decode_kernel<Codec><<<")]
    start = head.rindex("if (") + 3
    condition = balanced(head, start)
    assert re.fullmatch(r"[()\s\w<=>|&]+", condition), condition
    return condition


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
    binary = tmp_path_factory.mktemp("ggml_decode_fusion") / "check"
    condition = upstream_row_kernel_condition()
    build = subprocess.run(
        [cxx, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread", "-I", str(FORK_INCLUDE),
         f"-DSUROGATE_FORK_UPSTREAM_ROW_KERNEL(rows,tokens)={condition}", str(HOST_CHECK), "-o", str(binary)],
        capture_output=True,
        text=True,
    )
    if build.returncode != 0 and "c++20" in build.stderr:
        pytest.skip("compiler without C++20")
    assert build.returncode == 0, build.stderr
    return binary


@pytest.mark.parametrize("case", HOST_CASES)
def test_host_check(host_check, case):
    run = subprocess.run([str(host_check), case], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0 and f"PASS {case}" in run.stdout, run.stdout + run.stderr


def test_host_check_lists_every_case():
    text = HOST_CHECK.read_text(encoding="utf-8")
    listed = re.findall(r'\{"(\w+)", \w+\}', text)
    assert sorted(listed) == sorted(HOST_CASES)


# ============================================================================================== pins
@pytest.mark.parametrize("name", sorted(UPSTREAM_DIGESTS))
def test_upstream_code_the_fork_copies_is_unchanged(name):
    path, signature, expected = UPSTREAM_DIGESTS[name]
    assert digest(definition(path, signature)) == expected, (
        f"{path.relative_to(REPO)}: {name} changed upstream; re-copy it into {FORK_CU.relative_to(REPO)} "
        "(see the module docstring), then update the digest"
    )


def test_row_kernel_condition_is_mirrored():
    """range_takes_row_kernel admits exactly the ranges run_dense sends to dense_decode_kernel<Codec>.

    The host check compares ranges::admits against the condition extracted here; this pins the rest: the launch
    that condition guards, the formats it covers, and that the fork's predicate and kernel are the header's."""
    run_dense = without_t89_hook(definition(GGML / "ggml_linear.cu", r"void run_dense\("))
    condition = upstream_row_kernel_condition()
    after = run_dense[run_dense.index(f"if {condition} {{") :]
    assert after.index("dense_decode_kernel<Codec><<<dim3(rows, tokens), 32, 0, stream>>>") < after.index("return;")
    assert "if (type == GgmlType::Q4_K || type == GgmlType::Q5_K || type == GgmlType::Q6_K) {" in run_dense
    predicate = definition(FORK_H, r"constexpr bool range_takes_row_kernel\(")
    assert "return ranges::admits(range_codec(type), rows, k, tokens);" in predicate
    codec = definition(FORK_H, r"constexpr int range_codec\(")
    for name, index in (("Q4_K", "kQ4K"), ("Q5_K", "kQ5K"), ("Q6_K", "kQ6K")):
        assert f"case GgmlType::{name}: return ranges::{index};" in codec
    assert "default: return -1;" in codec
    kernel = definition(FORK_CU, r"void dense_decode_ranges_kernel\(")
    assert "ranges::pick(args, static_cast<int>(blockIdx.x))" in kernel
    launch = definition(FORK_CU, r"bool dense_decode_ranges_launch\(")
    assert "ranges::build(specs, count, k, tokens, args)" in launch
    assert "switch (args.codecs) {" in launch
    # T58's column kernels go first: the fused launch declines a group they would take.
    first = "if (ranges::columns_own(ggml_decode_columns_policy(), specs, count, tokens)) { return false; }"
    assert launch.index(first) < launch.index("ranges::build(")
    assert "static_assert(ranges::kSuperblock == gg::QK_K);" in FORK_CU.read_text(encoding="utf-8")


def test_fork_copies_the_norm_routing():
    upstream = definition(SERVE / "ops/launcher/rmsnorm.cu", r"constexpr int rmsnorm_cta_block\(")
    fork = definition(NORM_H, r"constexpr int rmsnorm_cta_block\(")
    assert code(upstream) == code(fork)
    launcher = (SERVE / "ops/launcher/rmsnorm.cu").read_text(encoding="utf-8")
    assert "inline constexpr int kRmsCtaMaxPairs = Block == 512 ? 8 : 6;" in launcher
    assert "constexpr int rms_cta_max_pairs(int block) { return block == 512 ? 8 : 6; }" in NORM_H.read_text()
    route = definition(NORM_H, r"constexpr NormQ8Route norm_q8_route\(")
    # launch_rmsnorm: widths up to 256 take the d128/warp kernels, a plain 2048 the d2048 kernel.
    assert "if (d == 2048 && !unit_offset) { return {NormQ8Kernel::D2048, 512}; }" in route
    assert "const int block = d <= 256 ? 0 : rmsnorm_cta_block(d);" in route
    norm = definition(FORK_CU, r"bool rmsnorm_q8\(")
    assert "const NormQ8Route route = norm_q8_route(d, tokens, unit_offset);" in norm
    assert "if (!binding.take_arm()) { return false; }" in norm
    assert "binding.bind(out.data, d, tokens, BoundPlanes{codes, ds, planes, bytes});" in norm
    assert "x.dtype != DType::BF16" in norm  # an FP32 residual takes rmsnorm_fp32_kernel: declined
    # The window and the lookup are the header's (which the host check runs); the .cu only holds the state.
    binding = definition(FORK_CU, r"NormQ8Binding& thread_binding\(\) noexcept")
    assert "thread_local NormQ8Binding binding;" in binding
    assert "NormQ8Window::" not in FORK_CU.read_text(encoding="utf-8")
    assert "bound_planes(" not in FORK_CU.read_text(encoding="utf-8")


def test_fused_quantise_uses_the_shared_layout():
    """q8_store_pair reduces and stores with the layout the host check emulates, and nothing of its own."""
    store = definition(FORK_CU, r"void q8_store_pair\(")
    for line in (
        "sinfer::ops::warp_max<ggml_q8::kPairLanes>(ggml_q8::pair_amax(v.x, v.y))",
        "sinfer::ops::warp_sum<ggml_q8::kPairLanes>(static_cast<int>(q0) + static_cast<int>(q1))",
        "const float d    = ggml_q8::scale(amax);",
        "ggml_q8::code(v.x, amax, d)",
        "ggml_q8::code(v.y, amax, d)",
        "reinterpret_cast<char2*>(codes_row)[ggml_q8::code_pair_index(pair)] = codes;",
        "if (ggml_q8::ds_lane(pair)) {",
        "ds_row[ggml_q8::ds_index(pair)] = __floats2half2_rn(d, ggml_q8::code_sum(d, sum));",
    ):
        assert line in store, line
    assert not re.search(r"\b(?:16|15|>> ?4|>> ?5|32)\b", code(store)), "a literal lane width or index in q8_store_pair"


def test_fork_kernels_keep_the_upstream_store_and_quantise():
    text = FORK_CU.read_text(encoding="utf-8")
    store = "out[i]       = __float2bfloat16_rn(acc + (accumulate ? __bfloat162float(out[i]) : 0.0f));"
    assert store in definition(GGML / "ggml_dense_decode.cuh", r"void\s+dense_decode_kernel\(")
    assert store in definition(FORK_CU, r"void range_row\(")
    assert "gg::dense_k_dot<Codec>(" in definition(FORK_CU, r"void range_row\(")
    quantise = definition(GGML / "ggml_q8_1.cu", r"void quantize_q8_1_planes_kernel\(")
    assert "const float d  = amax / 127.0f;" in quantise
    assert "const int8_t q = amax == 0.0f ? 0 : static_cast<int8_t>(roundf(xi / d));" in quantise
    assert "const float sum = d * static_cast<float>(warp_sum(static_cast<int>(q)));" in quantise
    assert "__floats2half2_rn(d, sum)" in quantise
    arith = (FORK_INCLUDE / "surogate_fork/ggml_q8_planes_arith.h").read_text(encoding="utf-8")
    assert "return amax / 127.0f;" in arith
    assert "amax == 0.0f ? std::int8_t{0} : static_cast<std::int8_t>(roundf(x / d));" in arith
    assert "return d * static_cast<float>(sum_of_codes);" in arith
    assert "__floats2half2_rn(d, ggml_q8::code_sum(d, sum))" in text
    # The norm part: upstream's sum, reduction, inverse and epilogue lines.
    for line in (
        "sum += xf.x * xf.x + xf.y * xf.y;",
        "const float block_sum = sinfer::ops::block_reduce_sum<Block>(sum, warp_sums);",
        "inv_shared = rsqrtf(block_sum / static_cast<float>(d) + eps);",
        "const float local_sum       = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;",
        "inv_shared = rsqrtf(sum * (1.0f / 2048.0f) + eps);",
    ):
        assert line in text, line


def test_upstream_hunks():
    dispatch = (GGML / "ggml_dispatch.cpp").read_text(encoding="utf-8")
    assert dispatch.count('#include "surogate_fork/ggml_decode_fusion.h" // fork T62, T63') == 1
    projections = definition(GGML / "ggml_dispatch.cpp", r"void ggml_linear_projections\(")
    assert "const auto* bound = mapped ? nullptr : fusion::bound_planes(x.data, k, tokens);" in projections
    assert "bool quantized = bound != nullptr;" in projections
    assert "if (fusion::fused_projections_enabled()) {" in projections
    assert projections.index("quantize_q8_1_planes_launch") < projections.index("fusion::dense_decode_ranges_launch")
    swiglu = definition(GGML / "ggml_dispatch.cpp", r"bool ggml_swiglu\(const Tensor& x")
    assert "fusion::bound_planes(in.x, w.k, tokens)" in swiglu
    assert "!fusion::dense_decode_ranges_launch(pair, 2, w.k, tokens, planes.data, planes.bytes, stream)" in swiglu
    decode = definition(GGML / "ggml_swiglu.cu", r"void swiglu_decode_launch\(")
    assert "surogate_fork::ggml_decode_fusion::bound_planes(x, k, tokens)" in decode
    policy = (RUNTIME / "residual_policy.h").read_text(encoding="utf-8")
    assert policy.count("surogate_fork::ggml_decode_fusion::rmsnorm_q8(residual, norm, eps,") == 2
    for name in ("attention_norm", "post_mixer_norm"):
        body = definition(RUNTIME / "residual_policy.h", rf"static void {name}\(")
        assert body.index("rmsnorm_q8(") < body.index("ops::rmsnorm(")


def test_planes_buffer_is_left_out_of_the_graph_figure():
    """T63's planes buffer grows in prepare_graphs' warm-up, between the two footprint samples: it must be in the
    bytes subtracted from the graph figure (ggml::scratch_bytes), or it is booked as graph memory against the
    allowance that T85 makes a hard limit (review SERVE-C1)."""
    scratch = definition(GGML / "ggml_dispatch.cpp", r"std::size_t scratch_bytes\(\) noexcept")
    assert "return total + surogate_fork::ggml_decode_fusion::planes_bytes(); // fork T63" in scratch
    prepare = (RUNTIME / "program_impl.h").read_text(encoding="utf-8")
    assert "ops::detail::ggml::scratch_bytes();" in prepare.split("const std::size_t plane_bytes =", 1)[1][:300]
    fork = FORK_CU.read_text(encoding="utf-8")
    grow = definition(FORK_CU, r"void\* planes_buffer\(")
    assert "state.retired_bytes += buffer.bytes;" in grow
    counted = definition(FORK_CU, r"std::size_t planes_bytes\(\) noexcept")
    assert "sinfer::ops::engine_slot<PlanesState>()" in counted and "state.retired_bytes" in counted
    assert "total += buffer.bytes;" in counted
    assert "[[nodiscard]] std::size_t planes_bytes() noexcept;" in FORK_H.read_text(encoding="utf-8")
    assert fork.count("cudaMalloc(") == 1, "every planes allocation goes through planes_buffer"


def test_planes_grow_once_for_every_captured_width():
    """The planes buffer cannot grow under a capture, and the warm-up's only fused eager round is 1 lane wide: the
    first growth reserves kNormQ8MaxTokens columns (norm_q8_planes_reserve), or the 2..8-column graphs of a model
    with d > 7281 are captured without the fused norm; a capture that still finds it short says so once."""
    grow = definition(FORK_CU, r"void\* planes_buffer\(")
    assert "void* planes_buffer(std::size_t bytes, std::size_t reserve, cudaStream_t stream)" in grow
    assert "const std::size_t wanted = reserve > bytes ? reserve : bytes;" in grow
    assert "const std::size_t grown = (wanted + 65535) & ~std::size_t{65535};" in " ".join(grow.split())
    assert grow.index("if (capturing(stream))") < grow.index("cudaMalloc(")
    assert "if (!told.exchange(true))" in grow
    norm = definition(FORK_CU, r"bool rmsnorm_q8\(")
    assert "planes_buffer(bytes, norm_q8_planes_reserve(d, tokens), stream);" in norm


def test_windows_close_right_after_their_projection():
    """A window spans its norm and the projection that reads the planes, nothing after it."""
    attn = definition(RUNTIME / "text_context_impl.h", r"void TextContext::attn_mix\(")
    opened = attn.index("NormQ8Window norm_q8(ph != Phase::Prefill);")
    norm = attn.index("Hooks::attention_norm(")
    projection = attn.index("Variant::attention_projection(")
    closed = attn.index("norm_q8.close();")
    assert opened < norm < projection < closed
    between = attn[projection:closed]
    assert between.count(";") == 1, "only the projection call runs between it and the close"
    assert closed < attn.index("fused_qk_norm_rope(")
    mlp = definition(RUNTIME / "text_context_impl.h", r"void TextContext::mlp_tail\(")
    opened = mlp.index("NormQ8Window norm_q8(ph != Phase::Prefill);")
    norm = mlp.index("Hooks::post_mixer_norm(")
    mixer = mlp.index("Variant::post_mixer(h, *m.payload, x, ph, work_, s);")
    closed = mlp.index("norm_q8.close();")
    assert opened < norm < mixer < closed < mlp.index("Hooks::layer_epilogue(")


def test_switches_default_off_and_are_documented():
    text = FORK_CU.read_text(encoding="utf-8")
    assert 'return raw != nullptr && std::strcmp(raw, "1") == 0;' in definition(FORK_CU, r"bool switch_on\(")
    for name in SWITCHES:
        assert f'switch_on("{name}")' in text
        assert name in FORK_H.read_text(encoding="utf-8")
        assert name in PERFORMANCE.read_text(encoding="utf-8")


def test_build_wiring_and_ledger():
    cmake = FORK_CMAKE.read_text(encoding="utf-8")
    assert '"${SUROGATE_FORK_NATIVE_DIR}/serve/ggml/ggml_decode_fusion.cu"' in cmake
    assert 'target_include_directories(sinfer_engine PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")' in cmake
    assert '"${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-ggml-decode-fusion.cpp"' in cmake
    ledger = tomllib.loads(LEDGER.read_text(encoding="utf-8"))
    topics = {t["id"]: t for t in ledger["topic"]}
    assert set(topics["T62"]["files"]) == {
        "csrc/src/serve/ops/linear/ggml/ggml_dispatch.cpp",
    }
    assert set(topics["T63"]["files"]) == {
        "csrc/src/serve/ops/linear/ggml/ggml_dispatch.cpp",
        "csrc/src/serve/ops/linear/ggml/ggml_swiglu.cu",
        "csrc/src/serve/family/impl/runtime/residual_policy.h",
        "csrc/src/serve/family/impl/runtime/text_context_impl.h",
    }
    for topic in ("T62", "T63"):
        for path in topics[topic]["fork_files"] + topics[topic]["tests"]:
            assert (REPO / path).exists(), path
        assert "default off" in topics[topic]["switch"]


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
namespace gg = sinfer::ops::detail::ggml;
using sinfer::ops::RmsEpilogue;
template __global__ void gg::dense_decode_kernel<gg::GgmlQ4KPrefill>(const gg::block_q4_K*, const std::int8_t*, const __half2*, int, int, __nv_bfloat16*, bool);
template __global__ void gg::dense_decode_kernel<gg::GgmlQ5KPrefill>(const gg::block_q5_K*, const std::int8_t*, const __half2*, int, int, __nv_bfloat16*, bool);
template __global__ void gg::dense_decode_kernel<gg::GgmlQ6KPrefill>(const gg::block_q6_K*, const std::int8_t*, const __half2*, int, int, __nv_bfloat16*, bool);
#define CTA(E, B, P) template __global__ void sinfer::ops::rmsnorm_cta_bf16x2_kernel<RmsEpilogue::E, B, P>(const __nv_bfloat162*, const __nv_bfloat162*, const __nv_bfloat162*, __nv_bfloat162*, std::int32_t, std::int64_t, float);
CTA(Plain, 512, 8) CTA(Offset, 512, 8) CTA(Plain, 256, 6) CTA(Offset, 256, 6) CTA(Plain, 128, 6) CTA(Offset, 128, 6)
template __global__ void sinfer::ops::rmsnorm_d2048_bf16x2_kernel<RmsEpilogue::Plain>(const __nv_bfloat162*, const __nv_bfloat162*, const __nv_bfloat162*, __nv_bfloat162*, std::int64_t, float);
"""

FLOAT_OPS = ("FFMA", "FMUL", "FADD", "MUFU", "FMNMX", "F2I", "FRND", "IDP", "HADD2", "I2F", "I2FP")


def _sass(nvcc: Path, source: Path, out: Path) -> dict[str, list[str]]:
    build = subprocess.run(
        # the flags of sinfer_ops: no --expt-relaxed-constexpr there, so a host-only constexpr call must fail here
        [str(nvcc), "-std=c++20", "-O3", "-DNDEBUG", "-gencode",
         "arch=compute_120a,code=sm_120a", "-I", str(SERVE), "-I", str(FORK_INCLUDE), "-c", str(source), "-o", str(out)],
        capture_output=True, text=True, timeout=600,
    )
    assert build.returncode == 0, build.stderr[-4000:]
    cuobjdump = nvcc.parent / "cuobjdump"
    dump = subprocess.run([str(cuobjdump), "-sass", str(out)], capture_output=True, text=True, check=True).stdout
    kernels, current = {}, None
    for line in dump.splitlines():
        if m := re.match(r"\s*Function : (\S+)", line):
            current = m.group(1)
            kernels[current] = []
        elif current and (m := re.match(r"\s*/\*[0-9a-f]{4}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)", line)):
            kernels[current].append(m.group(1))
    return kernels


def _counts(ops: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for op in ops:
        base = op.split(".")[0]
        if base in FLOAT_OPS:
            out[base] = out.get(base, 0) + 1
    return out


def _one(kernels: dict[str, list[str]], pattern: str) -> list[str]:
    found = [name for name in kernels if re.search(pattern, name)]
    assert len(found) == 1, (pattern, found)
    return kernels[found[0]]


@pytest.mark.skipif(_nvcc() is None, reason="nvcc not found")
def test_sass_float_ops_equal_upstream(tmp_path):
    nvcc = _nvcc()
    reference = tmp_path / "reference.cu"
    reference.write_text(REFERENCE_TU)
    ref = _sass(nvcc, reference, tmp_path / "reference.o")
    fork = _sass(nvcc, FORK_CU, tmp_path / "fork.o")
    # The fused norm with its quantise cut out: what must equal the upstream norm.
    stripped = tmp_path / "fork_without_quantise.cu"
    text = FORK_CU.read_text(encoding="utf-8")
    text, cut = re.subn(r"^(\s*)q8_store_pair\([^;]*\);$", r"\1(void)0;", text, flags=re.M)
    assert cut == 3, "the CTA kernel quantises once a pass, the d2048 kernel twice"
    stripped.write_text(text)
    no_q8 = _sass(nvcc, stripped, tmp_path / "fork_without_quantise.o")
    for codec, bit in (("Q4K", 1), ("Q5K", 2), ("Q6K", 4)):
        upstream = _counts(_one(ref, rf"dense_decode_kernelI.*Ggml{codec}Prefill"))
        fused = _counts(_one(fork, rf"dense_decode_ranges_kernelILi{bit}ELb0E"))
        assert fused == upstream, (codec, fused, upstream)
    for epilogue in ("0", "1"):
        for block, pairs in (("512", "8"), ("256", "6"), ("128", "6")):
            upstream = _counts(_one(ref, rf"rmsnorm_cta_bf16x2_kernelILNS0_11RmsEpilogueE{epilogue}ELi{block}ELi{pairs}E"))
            fused = _counts(_one(no_q8, rf"rmsnorm_q8_cta_kernelILN6sinfer3ops11RmsEpilogueE{epilogue}ELi{block}ELi{pairs}ELb0E"))
            assert fused == upstream, (epilogue, block, fused, upstream)
    upstream = _counts(_one(ref, r"rmsnorm_d2048_bf16x2_kernel"))
    fused = _counts(_one(no_q8, r"rmsnorm_q8_d2048_kernelILN6sinfer3ops11RmsEpilogueE1ELb0E"))
    assert fused == upstream, (fused, upstream)
    for name, ops in fork.items():
        assert not any(op.startswith(("LDL", "STL")) for op in ops), f"{name} uses local memory"
