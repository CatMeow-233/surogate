"""Ledger topic T46 (one-token NVFP4 GEMV for generic shapes in the fused projections), runnable without CUDA.

With SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED=1 the NVFP4 plans of linear_add, attn_input_proj and gdn_input_proj send
one token of a generic shape (Qwen3.5-9B's o, down, q|k|gate|v and qkv|z parents among them) to upstream's generic-K
GEMV kernel through fork/native/serve/nvfp4_generic_gemv_fused.cu, instead of quantizing the activation and running
the W4A4 GEMM. Two probes check this on the host:

* The route probe compiles the plans' own routing functions (resolve_route, launch_a16, the workspace capacity and the
  dispatch of each of the three files, cut out of the sources) against the real nvfp4_config.h, core/tensor.h and the
  fork header, with recording stand-ins for the launchers and the W4A4 workspace, and runs them with the switches unset,
  off, on, and on with upstream's SUROGATE_NVFP4_GENERIC_GEMV=0. Off, every case takes upstream's launcher; on, exactly
  the one-token generic cases move, to the fork launcher with the right segments, and the workspace each plan reserves
  equals what its dispatch takes (the invariant upstream's GPU tests check) for linear_add and gdn_input_proj.
* The output probe runs the row mapping of upstream's nvfp4_gemv_kernel (cut out of nvfp4_gemv.cuh) over every CTA,
  warp and row of the generic schedule (Nvfp4GenericDecodeSchedule, from the real header) and stores through the fork's
  segment output and upstream's residual epilogue, compiled on the host: every element of every segment is written
  exactly once with its row's value, nothing outside the outputs is touched, and the residual sum is rounded once.

The GEMV arithmetic itself is upstream's (the one `linear` runs at one token); its numbers against a float64 reference
and its speed are checked on a GPU by fork/native/tests/test-fork-nvfp4-generic-gemv.cpp (fork/docs/performance.md).
"""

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
CONFIG = OPS / "linear/nvfp4/nvfp4_config.h"
GEMV = OPS / "linear/nvfp4/nvfp4_gemv.cuh"
GEMV_CU = OPS / "linear/nvfp4/nvfp4_gemv.cu"
LINEAR_ADD = OPS / "linear_add/nvfp4/nvfp4_linear_add_plan.cpp"
GDN = OPS / "gdn_input_proj/nvfp4/nvfp4_gdn_input_plan.cpp"
ATTN = OPS / "attn_input_proj/nvfp4/nvfp4_attn_input_plan.cpp"
TENSOR_CPP = SERVE / "core/tensor.cpp"
DTYPE_CPP = SERVE / "core/dtype.cpp"
FORK_INCLUDE = REPO / "fork/native/include"
FORK_HEADER = FORK_INCLUDE / "surogate_fork/nvfp4_generic_gemv_fused.h"
FORK_OUTPUTS = FORK_INCLUDE / "surogate_fork/nvfp4_generic_gemv_outputs.cuh"
FORK_UNIT = REPO / "fork/native/serve/nvfp4_generic_gemv_fused.cu"
FORK_GPU_TEST = REPO / "fork/native/tests/test-fork-nvfp4-generic-gemv.cpp"
FORK_CMAKE = REPO / "fork/native/cmake/fork_native.cmake"
LEDGER = REPO / "fork/patches/ledger.toml"
PERFORMANCE = REPO / "fork/docs/performance.md"
SWITCH = "SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED"
UPSTREAM_SWITCH = "SUROGATE_NVFP4_GENERIC_GEMV"

# Host stand-ins: the CUDA qualifiers and stream type the headers name, the BF16 type the output forms store (round to
# nearest even, with a store counter), and the vector store nvfp4_output.cuh's other member uses.
STUB_CUDA_RUNTIME = """#pragma once
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
struct CUstream_st;
typedef CUstream_st* cudaStream_t;
"""
STUB_CUDA_BF16 = """#pragma once
#include <cstdint>
#include <cstring>
#include "cuda_runtime.h"
struct __nv_bfloat16 { std::uint16_t bits; };
inline long probe_bf16_stores = 0;
inline __nv_bfloat16 __float2bfloat16_rn(float f) {
    ++probe_bf16_stores;
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return __nv_bfloat16{static_cast<std::uint16_t>(u >> 16)};
}
inline float __bfloat162float(__nv_bfloat16 h) {
    const std::uint32_t u = static_cast<std::uint32_t>(h.bits) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
"""
STUB_MEMORY = """#pragma once
struct uint4 { unsigned x, y, z, w; };
template <class T, class V> inline void store_vec(T*, V) {}
"""


def definition(path: Path, signature: str) -> str:
    """The text of the first definition matching `signature` (a regex), through its closing brace."""
    text = path.read_text(encoding="utf-8")
    match = re.search(signature + r"[^;{]*\{", text)
    assert match, f"{path.relative_to(REPO)}: no definition matching {signature!r}"
    depth = 1
    for end in range(match.end(), len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            return text[match.start() : end + 1]
    raise AssertionError(f"{path.relative_to(REPO)}: unbalanced braces after {signature!r}")


def plan_functions(path: Path, route_enum: str, capacity: str, dispatch: str) -> str:
    return "\n".join(
        (
            definition(path, rf"enum class {route_enum}\b") + ";",
            definition(path, rf"{route_enum} resolve_route\("),
            definition(path, r"void launch_a16\("),
            definition(path, rf"std::size_t {capacity}\("),
            definition(path, rf"void {dispatch}\("),
        )
    )


#: (op, parent rows, K, output split or (), tokens). The 9B rows: o 4096x4096, down 4096x12288, attention parent
#: 10240x4096 (q 4096, k 1024, gate 4096, v 1024), GDN parent 12288x4096 (qkv 8192, z 4096).
CASES = [
    *[("linear_add", n, k, (), t) for n, k in [(4096, 4096), (4096, 12288), (2048, 6144), (1024, 3584), (3840, 15360),
                                                (5120, 6144), (5120, 17408), (2560, 4096), (2560, 9216), (2816, 2112)]
      for t in (1, 2, 4, 8, 64)],
    *[("gdn", n, k, split, t) for n, k, split in [(12288, 4096, (8192, 4096)), (16384, 5120, (10240, 6144)),
                                                  (12288, 2560, (8192, 4096)), (8192, 2048, (6144, 2048))]
      for t in (1, 2, 64)],
    *[("attn", n, k, split, t) for n, k, split in [(10240, 4096, (4096, 1024, 4096, 1024)),
                                                   (14336, 5120, (6144, 1024, 6144, 1024)),
                                                   (10240, 2560, (4096, 1024, 4096, 1024)),
                                                   (10240, 2560, (4608, 512, 4608, 512)),
                                                   (2816, 2112, (1024, 384, 1024, 384))]
      for t in (1, 3, 4, 64)],
]


def route_probe_source() -> str:
    rows = ",\n".join(
        '        {"%s", %d, %d, %d, {%s}, %d}' % (op, n, k, len(split), ", ".join(map(str, split)) or "0", t)
        for op, n, k, split, t in CASES
    )
    linear_add = plan_functions(LINEAR_ADD, "Nvfp4LinearAddRoute", "nvfp4_linear_add_workspace_capacity_bytes",
                                "nvfp4_linear_add_dispatch")
    gdn = plan_functions(GDN, "Nvfp4GdnInputRoute", "nvfp4_gdn_input_workspace_capacity_bytes", "nvfp4_gdn_input_dispatch")
    attn = plan_functions(ATTN, "Nvfp4AttnInputRoute", "nvfp4_attn_input_workspace_capacity_bytes",
                          "nvfp4_attn_input_dispatch")
    return f"""
#include "core/tensor.h"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "surogate_fork/nvfp4_generic_gemv_fused.h"
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace sinfer::ops {{
enum class LinearPolicy : std::uint8_t {{ A16Only, AllowA8, AllowA4 }};
}}

// What a dispatch did: the launchers it called, in order, and the W4A4 scratch it took.
static std::string calls;
static void record(const char* name) {{ calls += calls.empty() ? "" : ","; calls += name; }}

namespace sinfer {{
struct WorkspaceArena {{
    struct Scope {{}};
    Scope scope() {{ return {{}}; }}
    std::size_t peak = 0;
}};
}} // namespace sinfer

namespace surogate_fork {{
void nvfp4_generic_gemv_add_residual(const sinfer::Tensor&, const sinfer::Weight&, sinfer::Tensor&, cudaStream_t) {{
    record("fork_add_residual");
}}
void nvfp4_generic_gemv_segments(const sinfer::Tensor&, const sinfer::Weight& weight, sinfer::Tensor* const* outputs,
                                 int count, cudaStream_t) {{
    std::string name = "fork_segments";
    int rows = 0;
    for (int i = 0; i < count; ++i) {{ name += ":" + std::to_string(outputs[i]->ne[0]); rows += outputs[i]->ne[0]; }}
    if (rows != weight.n) {{ throw std::invalid_argument("segments do not cover the weight"); }}
    record(name.c_str());
}}
}} // namespace surogate_fork

namespace sinfer::ops::detail {{
struct Nvfp4W4a4Workspace {{}};
std::size_t nvfp4_w4a4_workspace_capacity_bytes(std::int32_t tokens, std::int32_t k) {{
    return 4096 + static_cast<std::size_t>(tokens) * static_cast<std::size_t>(k);
}}
Nvfp4W4a4Workspace allocate_nvfp4_w4a4_workspace(WorkspaceArena& arena, std::int32_t tokens, std::int32_t k) {{
    arena.peak = std::max(arena.peak, nvfp4_w4a4_workspace_capacity_bytes(tokens, k));
    return {{}};
}}
#define PROBE_LAUNCHER(name, ...) void name(__VA_ARGS__) {{ record(#name); }}
PROBE_LAUNCHER(nvfp4_linear_add_decode_launch, const Tensor&, const Weight&, Tensor&, cudaStream_t)
PROBE_LAUNCHER(nvfp4_linear_add_small_t_launch, const Tensor&, const Weight&, Tensor&, cudaStream_t)
PROBE_LAUNCHER(nvfp4_linear_add_w4a4_launch, const Tensor&, const Weight&, Tensor&, Nvfp4W4a4Workspace, cudaStream_t)
PROBE_LAUNCHER(nvfp4_gdn_input_decode_launch, const Tensor&, const Weight&, Tensor&, Tensor&, cudaStream_t)
PROBE_LAUNCHER(nvfp4_gdn_input_small_t_launch, const Tensor&, const Weight&, Tensor&, Tensor&, cudaStream_t)
PROBE_LAUNCHER(nvfp4_gdn_input_w4a4_launch, const Tensor&, const Weight&, Tensor&, Tensor&, Nvfp4W4a4Workspace,
               cudaStream_t)
PROBE_LAUNCHER(nvfp4_attn_input_decode_launch, const Tensor&, const Weight&, Tensor&, Tensor&, Tensor&, Tensor&,
               cudaStream_t)
PROBE_LAUNCHER(nvfp4_attn_input_small_t_launch, const Tensor&, const Weight&, Tensor&, Tensor&, Tensor&, Tensor&,
               cudaStream_t)
PROBE_LAUNCHER(nvfp4_attn_input_w4a4_launch, const Tensor&, const Weight&, Tensor&, Tensor&, Tensor&, Tensor&,
               Nvfp4W4a4Workspace, cudaStream_t)
#undef PROBE_LAUNCHER

namespace probe_linear_add {{
{linear_add}
}} // namespace probe_linear_add
namespace probe_gdn {{
{gdn}
}} // namespace probe_gdn
namespace probe_attn {{
{attn}
}} // namespace probe_attn
}} // namespace sinfer::ops::detail

struct Case {{
    const char* op;
    int n, k, parts, split[4], tokens;
}};

int main() {{
    using namespace sinfer;
    using namespace sinfer::ops;
    using namespace sinfer::ops::detail;
    static const Case cases[] = {{
{rows}
    }};
    std::printf("enabled %d\\n", surogate_fork::nvfp4_generic_gemv_fused_enabled() ? 1 : 0);
    alignas(16) static unsigned char memory[64];
    for (const Case& c : cases) {{
        for (const LinearPolicy policy : {{LinearPolicy::AllowA4, LinearPolicy::A16Only}}) {{
            Weight weight;
            weight.n = c.n;
            weight.k = c.k;
            Tensor x(memory, DType::BF16, {{c.k, c.tokens}});
            WorkspaceArena arena;
            calls.clear();
            std::size_t capacity = 0;
            std::string error;
            try {{
                if (std::string(c.op) == "linear_add") {{
                    capacity = probe_linear_add::nvfp4_linear_add_workspace_capacity_bytes(c.n, c.k, policy, c.tokens,
                                                                                           c.tokens);
                    Tensor residual(memory, DType::BF16, {{c.n, c.tokens}});
                    probe_linear_add::nvfp4_linear_add_dispatch(x, weight, residual, policy, arena, nullptr);
                }} else if (std::string(c.op) == "gdn") {{
                    capacity = probe_gdn::nvfp4_gdn_input_workspace_capacity_bytes(policy, c.tokens, c.tokens, c.n, c.k);
                    Tensor qkv(memory, DType::BF16, {{c.split[0], c.tokens}});
                    Tensor z(memory, DType::BF16, {{c.split[1], c.tokens}});
                    probe_gdn::nvfp4_gdn_input_dispatch(x, weight, qkv, z, policy, &arena, nullptr);
                }} else {{
                    capacity = probe_attn::nvfp4_attn_input_workspace_capacity_bytes(policy, c.tokens, c.tokens, c.n, c.k);
                    Tensor q(memory, DType::BF16, {{c.split[0], c.tokens}});
                    Tensor k(memory, DType::BF16, {{c.split[1], c.tokens}});
                    Tensor gate(memory, DType::BF16, {{c.split[2], c.tokens}});
                    Tensor v(memory, DType::BF16, {{c.split[3], c.tokens}});
                    probe_attn::nvfp4_attn_input_dispatch(x, weight, q, gate, k, v, policy, &arena, nullptr);
                }}
            }} catch (const std::exception& e) {{
                error = e.what();
                for (char& ch : error) {{ if (ch == ' ') ch = '_'; }}
            }}
            std::printf("case %s %d %d %d %d %d %d %d %s capacity=%zu peak=%zu calls=%s error=%s\\n", c.op, c.n, c.k,
                        c.split[0], c.split[1], c.split[2], c.split[3], c.tokens,
                        policy == LinearPolicy::AllowA4 ? "A4" : "A16", capacity, arena.peak,
                        calls.empty() ? "-" : calls.c_str(), error.empty() ? "-" : error.c_str());
        }}
    }}
    return 0;
}}
"""


def compiler() -> str:
    found = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    if not found:
        pytest.skip("no C++ compiler (g++, c++ or clang++) to build the probes")
    return found


def write_stubs(work: Path) -> Path:
    stubs = work / "stubs"
    (stubs / "ops/common").mkdir(parents=True)
    (stubs / "cuda_runtime.h").write_text(STUB_CUDA_RUNTIME, encoding="utf-8")
    (stubs / "cuda_bf16.h").write_text(STUB_CUDA_BF16, encoding="utf-8")
    (stubs / "ops/common/memory.cuh").write_text(STUB_MEMORY, encoding="utf-8")
    return stubs


def build(work: Path, name: str, source: str, extra: list[str]) -> Path:
    stubs = write_stubs(work) if not (work / "stubs").exists() else work / "stubs"
    path, binary = work / f"{name}.cpp", work / name
    path.write_text(source, encoding="utf-8")
    result = subprocess.run(
        [compiler(), "-std=c++20", "-O1", f"-I{stubs}", f"-I{SERVE}", f"-I{FORK_INCLUDE}", str(path), *extra,
         "-o", str(binary)],
        capture_output=True,
        text=True,
        timeout=110,
    )
    assert result.returncode == 0, f"{name} does not compile:\n{result.stderr[-4000:]}"
    return binary


@pytest.fixture(scope="module")
def route_probe(tmp_path_factory) -> Path:
    return build(tmp_path_factory.mktemp("t46_routes"), "routes", route_probe_source(), [str(TENSOR_CPP), str(DTYPE_CPP)])


def run(binary: Path, fused: str | None, generic: str | None = None) -> list[str]:
    env = {k: v for k, v in os.environ.items() if k not in (SWITCH, UPSTREAM_SWITCH)}
    if fused is not None:
        env[SWITCH] = fused
    if generic is not None:
        env[UPSTREAM_SWITCH] = generic
    return subprocess.run([str(binary)], capture_output=True, text=True, env=env, timeout=30, check=True).stdout.splitlines()


def table(lines: list[str]) -> dict[tuple, dict[str, str]]:
    out = {}
    for line in lines:
        if line.startswith("case "):
            _, op, n, k, s0, s1, s2, s3, t, policy, *fields = line.split()
            out[(op, int(n), int(k), (int(s0), int(s1), int(s2), int(s3)), int(t), policy)] = dict(
                f.split("=", 1) for f in fields
            )
    return out


def generic_gemv_shape(n: int, k: int) -> bool:
    """The shapes the fork route serves: generic (not registered), not hidden-2560 GEMV-only, a K the GEMV is built for."""
    lines = CONFIG.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("#define SINFER_NVFP4_FOR_EACH_ACTIVATION_K(X)"))
    macro = [lines[start]]
    while macro[-1].rstrip().endswith("\\"):
        macro.append(lines[start + len(macro)])
    ks = {int(v) for v in re.findall(r"X\((\d+)\)", "\n".join(macro))}
    assert {4096, 12288, 2112, 21504} <= ks, ks
    registered = {(14336, 5120), (16384, 5120), (34816, 5120), (5120, 6144), (5120, 17408)}
    gemv_only = {(10240, 2560), (12288, 2560), (18432, 2560), (2560, 4096), (2560, 9216)}
    return n % 128 == 0 and k % 64 == 0 and (n, k) not in registered | gemv_only and k in ks and k % 256 == 0


@pytest.mark.parametrize("fused,generic", [(None, None), ("0", None), ("", None), ("true", None), ("on", None),
                                           ("10", None), ("1 ", None), (" 1", None), ("01", None),
                                           ("1", "0"), ("1", "0x")])
def test_switch_off_or_upstream_gemv_off_routes_exactly_as_upstream(route_probe, fused, generic):
    lines = run(route_probe, fused, generic)
    assert "enabled 0" in lines
    rows = table(lines)
    assert len(rows) == 2 * len(CASES)
    for key, row in rows.items():
        assert "fork" not in row["calls"], (key, row)
    # Upstream's routes, spelled out for the cases the switch would move: W4A4 at one token, with its scratch.
    for (op, n, k, split, t, policy), row in rows.items():
        if t == 1 and generic_gemv_shape(n, k):
            launcher = "nvfp4_linear_add_w4a4_launch" if op == "linear_add" else f"nvfp4_{op}_input_w4a4_launch"
            assert row["calls"] == launcher, (op, n, k, split, policy, row)
            assert int(row["peak"]) > 0 and int(row["peak"]) == int(row["capacity"]), (op, n, k, row)


def test_switch_on_moves_exactly_the_one_token_generic_cases(route_probe):
    off = table(run(route_probe, None))
    lines = run(route_probe, "1")
    assert "enabled 1" in lines
    on = table(lines)
    moved = set()
    for key, row in on.items():
        op, n, k, split, t, policy = key
        if row["calls"] == off[key]["calls"]:
            assert row == off[key], key
            continue
        moved.add(key)
        assert t == 1 and generic_gemv_shape(n, k), key
        assert row["error"] == "-" and int(row["peak"]) == 0, (key, row)
        if op == "linear_add":
            assert row["calls"] == "fork_add_residual" and int(row["capacity"]) == 0, (key, row)
        elif op == "gdn":
            assert row["calls"] == f"fork_segments:{split[0]}:{split[1]}" and int(row["capacity"]) == 0, (key, row)
        else:
            assert row["calls"] == "fork_segments:%d:%d:%d:%d" % split, (key, row)
            # attn_input_proj's plan reserves the generic W4A4 scratch whatever the route (upstream), so it is unchanged.
            assert row["capacity"] == off[key]["capacity"], (key, row)
    expected = {
        ("linear_add", 4096, 4096), ("linear_add", 4096, 12288), ("linear_add", 2048, 6144), ("linear_add", 1024, 3584),
        ("linear_add", 3840, 15360), ("gdn", 12288, 4096), ("gdn", 8192, 2048), ("attn", 10240, 4096),
    }
    # The hidden-2560 family keeps its exact-geometry GEMVs (and another split of its attention parent, W4A4).
    assert {(op, n, k) for op, n, k, *_ in moved} == expected
    assert len(moved) == 2 * len(expected)


def test_plans_and_dispatch_agree_on_the_scratch_with_the_switch_on(route_probe):
    """Where the switch moves a case, the plan's high-water mark equals what the dispatch takes (upstream's GPU tests
    demand it) for linear_add and GDN; attn_input_proj's plan keeps reserving the generic W4A4 scratch, as upstream's does
    for every route. Unmoved cases are compared whole with the switch off above, so upstream's own mismatches (the
    hidden-2560 GDN parent at one token reserves W4A4 scratch its decode GEMV never takes) stay as they were."""
    off = table(run(route_probe, None))
    for key, row in table(run(route_probe, "1")).items():
        if row["calls"] == off[key]["calls"]:
            continue
        op = key[0]
        if op in ("linear_add", "gdn"):
            assert row["peak"] == row["capacity"] == "0", (key, row)
        else:
            assert row["peak"] == "0" and row["capacity"] == off[key]["capacity"], (key, row)


def validation_probe_source() -> str:
    """The fork unit's argument checks (one_column_bf16, require_problem and the two launchers, cut out of the .cu) with
    a recording stand-in for launch_by_k, so the checks run on the host exactly as written."""
    unit = FORK_UNIT
    checks = "\n".join(
        (
            definition(unit, r"bool one_column_bf16\("),
            definition(unit, r"void require_problem\("),
        )
    )
    launchers = "\n".join(
        (
            definition(unit, r"void nvfp4_generic_gemv_add_residual\("),
            definition(unit, r"void nvfp4_generic_gemv_segments\("),
        )
    )
    return f"""
#include "core/tensor.h"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_output.cuh"
#include "ops/linear_add/nvfp4/nvfp4_linear_add_epilogue.cuh"
#include "surogate_fork/nvfp4_generic_gemv_fused.h"
#include "surogate_fork/nvfp4_generic_gemv_outputs.cuh"
#include <cstdio>
#include <stdexcept>
#include <string>

namespace surogate_fork {{
static std::string launched;
namespace {{
using sinfer::DType;
using sinfer::Tensor;
using sinfer::Weight;
namespace detail = sinfer::ops::detail;
{checks}
template <class Epilogue, class Output>
void launch_by_k(const Tensor&, const Weight&, Epilogue, Output output, cudaStream_t) {{
    if constexpr (requires {{ output.count; }}) {{
        launched = "segments";
        for (int i = 0; i < output.count; ++i) {{ launched += ":" + std::to_string(output.end[i]); }}
    }} else {{
        launched = "residual";
    }}
}}
}} // namespace
{launchers}
}} // namespace surogate_fork

using namespace sinfer;
alignas(16) static unsigned char memory[1 << 16];

static void report(const char* label, void (*body)()) {{
    surogate_fork::launched.clear();
    std::string result;
    try {{
        body();
        result = "ok:" + surogate_fork::launched;
    }} catch (const std::invalid_argument&) {{
        result = surogate_fork::launched.empty() ? "throws" : "throws_after_launch";
    }}
    std::printf("%s %s\\n", label, result.c_str());
}}

static Weight weight(int n, int k) {{ Weight w; w.n = n; w.k = k; return w; }}

static void segments(int n, std::initializer_list<int> rows, DType dtype = DType::BF16, int columns = 1) {{
    Tensor x(memory, DType::BF16, {{4096, 1}});
    Tensor outs[6];
    Tensor* ptrs[6] = {{}};
    int count = 0;
    for (int r : rows) {{ outs[count] = Tensor(memory, dtype, {{r, columns}}); ptrs[count] = &outs[count]; ++count; }}
    surogate_fork::nvfp4_generic_gemv_segments(x, weight(n, 4096), ptrs, count, nullptr);
}}

int main() {{
    report("exact_two", [] {{ segments(12288, {{8192, 4096}}); }});
    report("exact_four", [] {{ segments(10240, {{4096, 1024, 4096, 1024}}); }});
    report("exact_one", [] {{ segments(4096, {{4096}}); }});
    report("short", [] {{ segments(12288, {{8192, 2048}}); }});
    report("long", [] {{ segments(12288, {{8192, 4096, 128}}); }});
    report("over_by_one_segment", [] {{ segments(4096, {{1024, 1024, 1024, 512, 512}}); }});
    report("none", [] {{ segments(4096, {{}}); }});
    report("not_bf16", [] {{ segments(12288, {{8192, 4096}}, DType::FP32); }});
    report("two_columns", [] {{ segments(12288, {{8192, 4096}}, DType::BF16, 2); }});
    report("registered_shape", [] {{
        Tensor x(memory, DType::BF16, {{5120, 1}});
        Tensor o(memory, DType::BF16, {{14336, 1}});
        Tensor* p[] = {{&o}};
        surogate_fork::nvfp4_generic_gemv_segments(x, weight(14336, 5120), p, 1, nullptr);
    }});
    report("residual_exact", [] {{
        Tensor x(memory, DType::BF16, {{4096, 1}});
        Tensor r(memory, DType::BF16, {{4096, 1}});
        surogate_fork::nvfp4_generic_gemv_add_residual(x, weight(4096, 4096), r, nullptr);
    }});
    report("residual_wrong_rows", [] {{
        Tensor x(memory, DType::BF16, {{4096, 1}});
        Tensor r(memory, DType::BF16, {{2048, 1}});
        surogate_fork::nvfp4_generic_gemv_add_residual(x, weight(4096, 4096), r, nullptr);
    }});
    report("residual_two_tokens", [] {{
        Tensor x(memory, DType::BF16, {{4096, 2}});
        Tensor r(memory, DType::BF16, {{4096, 2}});
        surogate_fork::nvfp4_generic_gemv_add_residual(x, weight(4096, 4096), r, nullptr);
    }});
    return 0;
}}
"""


def test_the_launchers_reject_what_the_gemv_cannot_serve(tmp_path):
    """Run the fork unit's own argument checks: a split that does not cover the parent exactly, more than four or no
    outputs, a non-BF16 or multi-column output, a registered shape and a mis-shaped residual all throw before a launch;
    exact splits launch with their cumulative row ends."""
    binary = build(tmp_path, "validation", validation_probe_source(), [str(TENSOR_CPP), str(DTYPE_CPP)])
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=30, check=True)
    got = dict(line.split(" ", 1) for line in result.stdout.splitlines())
    assert got == {
        "exact_two": "ok:segments:8192:12288",
        "exact_four": "ok:segments:4096:5120:9216:10240",
        "exact_one": "ok:segments:4096",
        "short": "throws",
        "long": "throws",
        "over_by_one_segment": "throws",
        "none": "throws",
        "not_bf16": "throws",
        "two_columns": "throws",
        "registered_shape": "throws",
        "residual_exact": "ok:residual",
        "residual_wrong_rows": "throws",
        "residual_two_tokens": "throws",
    }, result.stdout


def kernel_row_mapping() -> str:
    """The CTA/warp/row to parent-row mapping of nvfp4_gemv_kernel, as written in nvfp4_gemv.cuh."""
    body = definition(GEMV, r"__global__ __launch_bounds__\(Schedule::kThreads, Schedule::kMinBlocksPerSm\) void nvfp4_gemv_kernel\(")
    start = body.index("constexpr int kCtasPerM128")
    stop = body.index("float accumulators[")
    mapping = body[start:stop]
    mapping = re.sub(r"stage_nvfp4_scales<Geometry, Schedule>\([^;]*\);", "", mapping)
    assert "blockIdx.x" in mapping and "threadIdx.x" in mapping, "nvfp4_gemv_kernel's row mapping moved"
    mapping = mapping.replace("static_cast<int>(blockIdx.x)", "block_index").replace(
        "static_cast<int>(threadIdx.x)", "thread_index"
    )
    # The kernel's own store: lane 0 of each warp, once per row, through the epilogue then the output.
    assert "if (lane == 0) {" in body and "output.store(parent_row, 0, epilogue.apply(parent_row, 0, total));" in body
    return mapping


def output_probe_source() -> str:
    mapping = kernel_row_mapping()
    return f"""
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_output.cuh"
#include "ops/linear_add/nvfp4/nvfp4_linear_add_epilogue.cuh"
#include "surogate_fork/nvfp4_generic_gemv_outputs.cuh"
#include <cmath>
#include <cstdio>
#include <vector>

using namespace sinfer::ops::detail;

static float row_value(int row) {{ return static_cast<float>((row * 37) % 251 - 125) * 0.25F; }}
static float residual_value(int row) {{ return static_cast<float>((row * 11) % 97 - 48) * 0.5F; }}
constexpr std::uint16_t kSentinel = 0xFFC1;  // a NaN no store produces
constexpr int kGuard = 64;

template <int K, class Epilogue, class Output>
void run_grid(int n, const Epilogue& epilogue, const Output& output) {{
    using Geometry = Nvfp4GemvKGeometry<K>;
    using Schedule = typename Nvfp4GenericDecodeSchedule<K>::Type;
    const int blocks = n / Schedule::kRowsPerCta;  // the fork launcher's grid
    for (int block_index = 0; block_index < blocks; ++block_index) {{
        for (int thread_index = 0; thread_index < Schedule::kThreads; thread_index += 32) {{
{mapping}
            for (int local_row = 0; local_row < Schedule::kRowsPerWarp; ++local_row) {{
                const int parent_row = parent_rows[local_row];
                const float total = row_value(parent_row);
                if (lane == 0) {{
                    output.store(parent_row, 0, epilogue.apply(parent_row, 0, total));
                }}
            }}
        }}
    }}
}}

static int check(const char* label, const std::vector<std::uint16_t>& buffer, int rows, int first_parent_row,
                 bool add_residual) {{
    int failures = 0;
    for (int i = 0; i < kGuard; ++i) {{
        if (buffer[i] != kSentinel || buffer[kGuard + rows + i] != kSentinel) {{ ++failures; }}
    }}
    for (int r = 0; r < rows; ++r) {{
        const int parent = first_parent_row + r;
        const float expected = add_residual ? row_value(parent) + residual_value(parent) : row_value(parent);
        const std::uint16_t want = __float2bfloat16_rn(expected).bits;
        if (buffer[kGuard + r] != want) {{ ++failures; }}
    }}
    std::printf("%s rows=%d failures=%d\\n", label, rows, failures);
    return failures;
}}

template <int K>
int segments(int n, std::vector<int> split) {{
    std::vector<std::vector<std::uint16_t>> buffers;
    surogate_fork::Nvfp4GemvSegmentOutput output;
    int end = 0;
    for (int rows : split) {{ buffers.emplace_back(rows + 2 * kGuard, kSentinel); }}
    for (std::size_t i = 0; i < split.size(); ++i) {{
        end += split[i];
        output.end[i] = end;
        output.out[i] = reinterpret_cast<__nv_bfloat16*>(buffers[i].data() + kGuard);
    }}
    output.count = static_cast<int>(split.size());
    const long before = probe_bf16_stores;
    run_grid<K>(n, Nvfp4IdentityEpilogue{{}}, output);
    const long stores = probe_bf16_stores - before;
    int failures = stores == n ? 0 : 1;
    std::printf("segments K=%d n=%d stores=%ld\\n", K, n, stores);
    int begin = 0;
    for (std::size_t i = 0; i < split.size(); ++i) {{
        failures += check("segment", buffers[i], split[i], begin, false);
        begin += split[i];
    }}
    return failures;
}}

template <int K>
int residual(int n) {{
    std::vector<std::uint16_t> buffer(n + 2 * kGuard, kSentinel);
    auto* out = reinterpret_cast<__nv_bfloat16*>(buffer.data() + kGuard);
    for (int r = 0; r < n; ++r) {{ buffer[kGuard + r] = __float2bfloat16_rn(residual_value(r)).bits; }}
    const long before = probe_bf16_stores;
    run_grid<K>(n, Nvfp4AddResidualEpilogue{{out, n}}, Nvfp4ContiguousOutput{{out, n}});
    const long stores = probe_bf16_stores - before;
    std::printf("residual K=%d n=%d stores=%ld\\n", K, n, stores);
    return (stores == n ? 0 : 1) + check("residual", buffer, n, 0, true);
}}

int main() {{
    int failures = 0;
    failures += residual<4096>(4096);
    failures += residual<12288>(4096);
    failures += residual<3840>(3840);
    failures += residual<6144>(2048);
    failures += segments<4096>(10240, {{4096, 1024, 4096, 1024}});
    failures += segments<4096>(12288, {{8192, 4096}});
    failures += segments<2560>(10240, {{4608, 512, 4608, 512}});
    failures += segments<5376>(8192, {{4096, 1024, 2048, 1024}});
    failures += segments<2048>(384, {{128, 128, 128}});
    failures += segments<1024>(4096, {{4096}});
    std::printf("total failures=%d\\n", failures);
    return failures == 0 ? 0 : 1;
}}
"""


def test_every_output_element_is_written_once_with_its_rows_value(tmp_path):
    binary = build(tmp_path, "outputs", output_probe_source(), [])
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout[-4000:]
    lines = result.stdout.splitlines()
    assert "total failures=0" in lines
    assert sum(1 for line in lines if line.startswith(("segment rows=", "residual rows="))) == 4 + 4 + 2 + 4 + 4 + 3 + 1


def test_the_launcher_uses_upstreams_generic_gemv_instantiation():
    """The fork unit launches what upstream's `linear` launches at one token, with only the output forms changed."""
    unit = " ".join(FORK_UNIT.read_text(encoding="utf-8").split())
    upstream = " ".join(definition(GEMV_CU, r"void launch_generic\(").split())
    for needle in ("using Geometry = Nvfp4GemvKGeometry<K>;", "using Schedule = typename Nvfp4GenericDecodeSchedule<K>::Type;",
                   "const int blocks = weight.n / Schedule::kRowsPerCta;", "1.0F / weight.weight_scale_divisor;",
                   "<<<blocks, Schedule::kThreads, 0, stream>>>"):
        assert needle in upstream, f"upstream's launch_generic changed: {needle}"
    for needle in ("using Geometry = detail::Nvfp4GemvKGeometry<K>;",
                   "using Schedule = typename detail::Nvfp4GenericDecodeSchedule<K>::Type;",
                   "const int blocks = weight.n / Schedule::kRowsPerCta;", "1.0F / weight.weight_scale_divisor;",
                   "detail::nvfp4_gemv_kernel<Geometry, Schedule><<<blocks, Schedule::kThreads, 0, stream>>>",
                   "if constexpr (((K) % 256) == 0)", "SINFER_NVFP4_FOR_EACH_ACTIVATION_K(SUROGATE_FORK_NVFP4_K_CASE)",
                   "detail::Nvfp4AddResidualEpilogue{out, weight.n}", "detail::Nvfp4ContiguousOutput{out, weight.n}"):
        assert needle in unit, needle
    assert "if constexpr (((K) % 256) == 0)" in GEMV_CU.read_text(encoding="utf-8")
    assert "return (input_rows % 256) == 0 && nvfp4_activation_k_instantiated(input_rows);" in CONFIG.read_text(
        encoding="utf-8"
    )


def test_the_three_plans_call_the_fork_route_at_one_place_each():
    for path, calls in ((LINEAR_ADD, 2), (GDN, 2), (ATTN, 1)):
        text = path.read_text(encoding="utf-8")
        assert text.count('#include "surogate_fork/nvfp4_generic_gemv_fused.h" // fork (ledger T46)') == 1, path
        assert text.count("surogate_fork::nvfp4_generic_gemv_fused_serves(") == calls, path
    dispatch = " ".join(definition(LINEAR_ADD, r"void nvfp4_linear_add_dispatch\(").split())
    assert dispatch.index("nvfp4_generic_gemv_fused_serves(weight.n, weight.k, x.ne[1])") < dispatch.index("resolve_route(")
    gdn = " ".join(definition(GDN, r"void nvfp4_gdn_input_dispatch\(").split())
    assert gdn.index("nvfp4_gdn_input_decode_launch") < gdn.index("Tensor* const outputs[] = {&qkv, &z};")
    attn = " ".join(definition(ATTN, r"void nvfp4_attn_input_dispatch\(").split())
    assert attn.index("nvfp4_attn_input_decode_launch") < attn.index("Tensor* const outputs[] = {&q, &k, &gate, &v};")
    # The generic W4A4 route slices the attention parent in the same order (q, k, gate, v).
    w4a4 = " ".join((OPS / "attn_input_proj/nvfp4/nvfp4_attn_input_w4a4.cu").read_text(encoding="utf-8").split())
    assert ("{0, q_rows, &q}, {q_rows, k_rows, &k}, {q_rows + k_rows, gate_rows, &gate}, "
            "{q_rows + k_rows + gate_rows, v_rows, &v},") in w4a4


def test_the_switch_reads_and_the_unit_is_attached():
    header = FORK_HEADER.read_text(encoding="utf-8")
    assert f'kNvfp4GenericGemvFusedSwitch = "{SWITCH}"' in header
    assert 'std::getenv("SUROGATE_NVFP4_GENERIC_GEMV")' in header and "generic[0] != '0'" in header
    upstream = definition(OPS / "linear/nvfp4/nvfp4_dispatch.cpp", r"bool generic_gemv_enabled\(")
    assert 'std::getenv("SUROGATE_NVFP4_GENERIC_GEMV")' in upstream and "value[0] != '0'" in upstream
    hook = re.search(r"function\(_surogate_fork_attach_serve\)(.*?)endfunction\(\)", FORK_CMAKE.read_text(encoding="utf-8"), re.S)
    assert hook and '"${SUROGATE_FORK_NATIVE_DIR}/serve/nvfp4_generic_gemv_fused.cu"' in hook.group(1)
    cmake = " ".join(hook.group(1).split())
    assert "add_test(NAME sinfer_nvfp4_generic_gemv_fused_test COMMAND sinfer_nvfp4_generic_gemv_fused_test)" in cmake
    assert "add_test(NAME sinfer_nvfp4_generic_gemv_fused_on_test COMMAND sinfer_nvfp4_generic_gemv_fused_test)" in cmake
    assert f'ENVIRONMENT "{SWITCH}=1"' in cmake and f'ENVIRONMENT "{SWITCH}=0"' in cmake


def test_the_topic_and_its_gpu_checks_are_documented():
    ledger = tomllib.loads(LEDGER.read_text(encoding="utf-8"))
    topics = [t for t in ledger["topic"] if SWITCH in t.get("switch", "")]
    assert len(topics) == 1 and topics[0]["id"] == "T46"
    topic = topics[0]
    for path in (LINEAR_ADD, GDN, ATTN):
        assert str(path.relative_to(REPO)) in topic["files"], path
    for path in (FORK_HEADER, FORK_OUTPUTS, FORK_UNIT, FORK_GPU_TEST, FORK_CMAKE, Path(__file__)):
        assert str(path.relative_to(REPO)) in topic["fork_files"], path
    doc = PERFORMANCE.read_text(encoding="utf-8")
    for needle in (f"{SWITCH}=1", "sinfer_nvfp4_generic_gemv_fused_test", "bench"):
        assert needle in doc, needle
