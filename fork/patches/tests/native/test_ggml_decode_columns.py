"""Ledger topic T58 (weight-once multi-column GGML K-quant decode), runnable without a GPU.

Three groups of checks.

1. The routing policy (fork/native/include/surogate_fork/ggml_decode_columns_policy.h), compiled
   alone with the host compiler: defaults, every accepted value, refusals, and the route table.

2. Bit identity of the column kernels' arithmetic. The probe compiles, as host C++:
   - upstream's dense_k_dots, cut from csrc/src/serve/ops/linear/ggml/ggml_dense_decode.cuh as it
     stands, with the codec members it calls (scale_pair of GgmlQ4KPrefill and GgmlQ5KPrefill,
     minus_32 and load_word of GgmlQ6KPrefill, get_scale_min_k4) cut from their sources;
   - the fork's lean_k_dots (fork/native/include/surogate_fork/ggml_columns_dot.cuh), unchanged.
   The block structs come from the real ggml_blocks.h. Each warp runs as 32 lanes on ucontext
   stacks in one thread: a lane runs until its next shuffle, and the shuffle returns once all 32
   lanes have reached it, so __shfl_sync / __shfl_xor_sync see exactly the warp's values. FMAs are
   std::fmaf and nothing else is contracted (-ffp-contract=off), matching nvcc's code for these
   expressions (no a*b+c pattern appears outside an explicit __fmaf_rn; the SASS check in
   fork/docs/performance.md covers the device side). For Q4_K, Q5_K and Q6_K, 2..8 columns, three
   K lengths (one, three and five superblocks, so the unroll-by-2 tail runs) and random as well as
   extreme blocks and activations, every column of both column kernels (lean, and upstream's
   dense_k_dots widened to the batch) must equal the single-column dense_k_dots<Codec, 1> on that
   column alone, bit for bit.

3. Source pins: the two hooks and the widened static_assert in the upstream files, the CMake
   wiring, and the ledger entry.

The CUDA headers (cuda_fp16.h, cuda_bf16.h) are needed for group 2; they are found through
CUDA_HOME, CUDA_PATH, /usr/local/cuda or nvcc on PATH, and group 2 is skipped without them.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
SERVE = REPO / "csrc/src/serve"
GGML = SERVE / "ops/linear/ggml"
FORK_INCLUDE = REPO / "fork/native/include"
POLICY_H = FORK_INCLUDE / "surogate_fork/ggml_decode_columns_policy.h"
DOT_CUH = FORK_INCLUDE / "surogate_fork/ggml_columns_dot.cuh"
KERNELS = REPO / "fork/native/serve/ggml_columns_kernels.cuh"
CMAKE = REPO / "fork/native/cmake/fork_native.cmake"
LEDGER = REPO / "fork/patches/ledger.toml"

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the probe uses ucontext")


def _compiler():
    for name in (os.environ.get("CXX"), "g++", "c++", "clang++"):
        if name and shutil.which(name):
            return shutil.which(name)
    return None


def _cuda_include():
    roots = [os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"]
    nvcc = shutil.which("nvcc")
    if nvcc:
        roots.append(str(Path(nvcc).resolve().parents[1]))
    for root in roots:
        if root and (Path(root) / "include/cuda_fp16.h").is_file() and (Path(root) / "include/cuda_bf16.h").is_file():
            return Path(root) / "include"
    return None


def definition(text: str, signature: str, where: str) -> str:
    """The first definition matching `signature` (a regex) through its closing brace; comments and literals skipped."""
    match = re.search(signature + r"[^;{]*\{", text)
    assert match, f"{where}: no definition matching {signature!r}"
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
    raise AssertionError(f"{where}: unbalanced braces after {signature!r}")


def _build(tmp: Path, name: str, source: str, flags: list[str]) -> Path:
    cxx = _compiler()
    if cxx is None:
        pytest.skip("no C++ compiler (CXX, g++, c++ or clang++)")
    src = tmp / f"{name}.cpp"
    src.write_text(source, encoding="utf-8")
    out = tmp / name
    cmd = [cxx, "-std=c++20", "-O1", "-ffp-contract=off", "-fno-fast-math", "-w", *flags, str(src), "-o", str(out)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, f"probe build failed:\n{' '.join(cmd)}\n{result.stderr[-6000:]}"
    return out


# ----------------------------------------------------------------------------------------------
# 1. policy

POLICY_PROBE = r"""
#include "surogate_fork/ggml_decode_columns_policy.h"
#include <cstdio>
using namespace surogate_fork;
static int failures = 0;
#define EXPECT(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)
static bool refused(const char* a, const char* b, const char* c, const char* d) {
    try { parse_ggml_decode_columns_policy(a, b, c, d); } catch (const std::invalid_argument&) { return true; }
    return false;
}
int main() {
    const auto off = parse_ggml_decode_columns_policy(nullptr, nullptr, nullptr, nullptr);
    EXPECT(off.kernel == GgmlDecodeColumnsKernel::Off && off.max_columns == 4 && off.min_rows == 4096 &&
           off.rows_per_block == 1);
    EXPECT(parse_ggml_decode_columns_policy("", "", "", "").kernel == GgmlDecodeColumnsKernel::Off);
    EXPECT(parse_ggml_decode_columns_policy("0", nullptr, nullptr, nullptr).kernel == GgmlDecodeColumnsKernel::Off);
    EXPECT(parse_ggml_decode_columns_policy("1", nullptr, nullptr, nullptr).kernel == GgmlDecodeColumnsKernel::Lean);
    EXPECT(parse_ggml_decode_columns_policy("2", nullptr, nullptr, nullptr).kernel == GgmlDecodeColumnsKernel::Plain);
    const auto set = parse_ggml_decode_columns_policy("1", "8", "0", "4");
    EXPECT(set.max_columns == 8 && set.min_rows == 0 && set.rows_per_block == 4);
    EXPECT(parse_ggml_decode_columns_policy("1", "2", "100", "1").rows_per_block == 1);
    for (const char* bad : {"3", "on", "true", "-1", "1 "}) { EXPECT(refused(bad, nullptr, nullptr, nullptr)); }
    for (const char* bad : {"1", "9", "x", "4x"}) { EXPECT(refused("1", bad, nullptr, nullptr)); }
    for (const char* bad : {"-1", "x", "4096.0"}) { EXPECT(refused("1", nullptr, bad, nullptr)); }
    for (const char* bad : {"0", "2", "3", "5", "8", "01"}) { EXPECT(refused("1", nullptr, nullptr, bad)); }
    // With the switch off the three sub-variables are not read: a stale or invalid value must not
    // throw inside the engine, and the policy is the default one (upstream routes).
    for (const char* mode : {(const char*)nullptr, "", "0"}) {
        EXPECT(!refused(mode, "16", nullptr, nullptr));
        EXPECT(!refused(mode, nullptr, "x", nullptr));
        EXPECT(!refused(mode, nullptr, nullptr, "2"));
        const auto stale = parse_ggml_decode_columns_policy(mode, "16", "-1", "2");
        EXPECT(stale.kernel == GgmlDecodeColumnsKernel::Off && stale.max_columns == 4 && stale.min_rows == 4096 &&
               stale.rows_per_block == 1);
    }
    EXPECT(refused("2", "16", nullptr, nullptr) && refused("2", nullptr, nullptr, "2"));
    // Off never takes; T = 1 never takes; T = 2 at every size; from T = 3 above min_rows only.
    for (int t = 1; t <= 8; ++t) { EXPECT(!ggml_decode_columns_takes(off, t, 248320)); }
    const auto on = parse_ggml_decode_columns_policy("1", nullptr, nullptr, nullptr);
    EXPECT(!ggml_decode_columns_takes(on, 1, 248320));
    EXPECT(ggml_decode_columns_takes(on, 2, 1) && ggml_decode_columns_takes(on, 2, 1024));
    EXPECT(!ggml_decode_columns_takes(on, 3, 4096) && ggml_decode_columns_takes(on, 3, 4097));
    EXPECT(ggml_decode_columns_takes(on, 4, 5120) && !ggml_decode_columns_takes(on, 5, 5120));
    EXPECT(!ggml_decode_columns_takes(on, 2, 0));
    const auto wide = parse_ggml_decode_columns_policy("2", "8", "0", nullptr);
    for (int t = 2; t <= 8; ++t) { EXPECT(ggml_decode_columns_takes(wide, t, 16)); }
    EXPECT(!ggml_decode_columns_takes(wide, 9, 16));
    std::printf("%s\n", failures ? "FAILED" : "PASS");
    return failures ? 1 : 0;
}
"""


def test_policy(tmp_path):
    exe = _build(tmp_path, "policy", POLICY_PROBE, ["-I", str(FORK_INCLUDE)])
    result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0 and result.stdout.strip().endswith("PASS"), result.stdout + result.stderr


# ----------------------------------------------------------------------------------------------
# 2. bit identity

LANE_PRELUDE = r"""
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <vector_functions.h>
#include <vector_types.h>
#include <ucontext.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include "ops/linear/ggml/ggml_blocks.h"

// ---- one warp as 32 lanes on their own stacks, switched at every shuffle ----
struct ProbeIndex { unsigned x = 0, y = 0, z = 0; };
static ProbeIndex threadIdx;
namespace probe {
ucontext_t scheduler;
ucontext_t lanes[32];
int current = 0;
bool done[32];
std::uint32_t slot[32], snapshot[32];
long long exchanges = 0;
std::function<void()> body;
alignas(16) static char stacks[32][1 << 17];
void trampoline() {
    body();
    done[current] = true;
}
std::uint32_t exchange(std::uint32_t value, int source) {
    slot[current] = value;
    swapcontext(&lanes[current], &scheduler);
    return snapshot[source];
}
// Runs `f` on all 32 lanes in lock step; false if the lanes diverged in their shuffle count.
bool run_warp(std::function<void()> f) {
    body = std::move(f);
    for (int l = 0; l < 32; ++l) {
        getcontext(&lanes[l]);
        lanes[l].uc_stack.ss_sp   = stacks[l];
        lanes[l].uc_stack.ss_size = sizeof(stacks[l]);
        lanes[l].uc_link          = &scheduler;
        makecontext(&lanes[l], trampoline, 0);
        done[l] = false;
    }
    for (;;) {
        int finished = 0;
        for (int l = 0; l < 32; ++l) {
            if (done[l]) { ++finished; continue; }
            current     = l;
            threadIdx.x = static_cast<unsigned>(l);
            swapcontext(&scheduler, &lanes[l]);
            finished += done[l];
        }
        if (finished == 32) { return true; }
        if (finished != 0) { return false; }
        std::memcpy(snapshot, slot, sizeof(slot));
        ++exchanges;
    }
}
template <class T>
T shuffle(T value, int source) {
    static_assert(sizeof(T) == 4);
    std::uint32_t bits;
    std::memcpy(&bits, &value, 4);
    bits = exchange(bits, source);
    T out;
    std::memcpy(&out, &bits, 4);
    return out;
}
inline int segment_source(int lane, int source, int width) { return (lane / width) * width + source % width; }
inline int xor_source(int lane, int mask, int width) {
    const int source = lane ^ mask;
    return source / width > lane / width ? lane : source;
}
} // namespace probe

inline int __shfl_sync(unsigned, int v, int s, int w = 32) { return probe::shuffle(v, probe::segment_source(probe::current, s, w)); }
inline float __shfl_sync(unsigned, float v, int s, int w = 32) { return probe::shuffle(v, probe::segment_source(probe::current, s, w)); }
inline int __shfl_xor_sync(unsigned, int v, int m, int w = 32) { return probe::shuffle(v, probe::xor_source(probe::current, m, w)); }
inline float __shfl_xor_sync(unsigned, float v, int m, int w = 32) { return probe::shuffle(v, probe::xor_source(probe::current, m, w)); }
inline int __dp4a(int a, int b, int c) {
    for (int i = 0; i < 4; ++i) {
        c += static_cast<int>(static_cast<std::int8_t>(a >> (8 * i))) *
             static_cast<int>(static_cast<std::int8_t>(b >> (8 * i)));
    }
    return c;
}
inline float __fmaf_rn(float a, float b, float c) { return std::fmaf(a, b, c); }
inline unsigned __funnelshift_r(unsigned lo, unsigned hi, unsigned shift) {
    shift &= 31u;
    return shift ? (lo >> shift) | (hi << (32u - shift)) : lo;
}
"""


def _codec_source() -> str:
    """The codec members dense_k_dots calls, cut from upstream's sources, in stand-in codec structs."""
    prefill = (GGML / "ggml_prefill_codec.cuh").read_text(encoding="utf-8")
    dequant = (GGML / "ggml_dequant.cuh").read_text(encoding="utf-8")
    q4 = definition(prefill, r"struct GgmlQ4KPrefill\s*", "GgmlQ4KPrefill")
    q5 = definition(prefill, r"struct GgmlQ5KPrefill\s*", "GgmlQ5KPrefill")
    q6 = definition(prefill, r"struct GgmlQ6KPrefill\s*", "GgmlQ6KPrefill")
    member = r"__device__ static __forceinline__ [\w:]+ {}\("
    q4_pair = definition(q4, member.format("scale_pair"), "GgmlQ4KPrefill::scale_pair")
    q5_pair = definition(q5, member.format("scale_pair"), "GgmlQ5KPrefill::scale_pair")
    minus_32 = definition(q6, member.format("minus_32"), "GgmlQ6KPrefill::minus_32")
    load_word = definition(q6, member.format("load_word"), "GgmlQ6KPrefill::load_word")
    scale_min = definition(dequant, r"static inline __host__ __device__ void get_scale_min_k4\(", "get_scale_min_k4")
    for text, field in ((q4, "kScaleWidth   = 32"), (q5, "kScaleWidth   = 32"), (q6, "kScaleWidth   = 16")):
        assert re.search(field.replace(" ", r"\s*"), text), f"codec scale width changed: {field}"
    for text, value in ((q4, "true"), (q5, "true"), (q6, "false")):
        assert re.search(r"kHasMin\s*=\s*" + value, text), "codec kHasMin changed"
    return f"""
namespace sinfer::ops::detail::ggml {{
{scale_min}
struct GgmlQ4KPrefill {{
    using Block = block_q4_K;
    static constexpr int kScaleWidth = 32;
    static constexpr bool kHasMin = true;
    {q4_pair}
}};
struct GgmlQ5KPrefill {{
    using Block = block_q5_K;
    static constexpr int kScaleWidth = 32;
    static constexpr bool kHasMin = true;
    {q5_pair}
}};
struct GgmlQ6KPrefill {{
    using Block = block_q6_K;
    static constexpr int kScaleWidth = 16;
    static constexpr bool kHasMin = false;
    {minus_32}
    {load_word}
}};
}} // namespace sinfer::ops::detail::ggml
"""


def _reference_source() -> str:
    text = (GGML / "ggml_dense_decode.cuh").read_text(encoding="utf-8")
    dots = definition(text, r"template <class Codec, int Columns>\s*__device__ __forceinline__ void\s*dense_k_dots\(",
                      "dense_k_dots")
    return f"namespace sinfer::ops::detail::ggml {{\n{dots}\n}}\n"


IDENTITY_MAIN = r"""
namespace gg = sinfer::ops::detail::ggml;
using surogate_fork::ggml_columns::KLayout;
using surogate_fork::ggml_columns::kLeanPasses;
using surogate_fork::ggml_columns::lean_k_dots;

static std::uint32_t bits(float f) { std::uint32_t u; std::memcpy(&u, &f, 4); return u; }

struct Case {
    std::vector<std::uint8_t> blocks; // one row, padded for load_word's aligned reads
    std::vector<std::int8_t> codes;   // [columns][k]
    std::vector<__half2> ds;          // [columns][k / 32]
};

template <class Codec>
Case make_case(std::mt19937& rng, int k, int columns, int style) {
    using Block = typename Codec::Block;
    Case c;
    const int nb = k / gg::QK_K;
    c.blocks.assign(nb * sizeof(Block) + 64, 0);
    for (std::size_t i = 0; i < nb * sizeof(Block); ++i) {
        c.blocks[i] = style == 1 ? 0xff : style == 2 ? 0x00 : static_cast<std::uint8_t>(rng());
    }
    std::uniform_real_distribution<float> scale(-2.0f, 2.0f);
    for (int b = 0; b < nb; ++b) {
        auto* block = reinterpret_cast<Block*>(c.blocks.data() + b * sizeof(Block));
        const __half d = __float2half_rn(style == 3 ? 0.0f : scale(rng) * (style == 1 ? 1.0f : 1e-3f));
        const __half m = __float2half_rn(scale(rng) * 1e-3f);
        if constexpr (requires { block->dm; }) { block->dm = __halves2half2(d, m); }
        else { block->d = d; }
    }
    c.codes.resize(std::size_t(columns) * k);
    for (auto& v : c.codes) {
        v = style == 1 ? (rng() & 1 ? 127 : -127) : style == 2 ? -127 : static_cast<std::int8_t>(int(rng() % 255) - 127);
    }
    c.ds.resize(std::size_t(columns) * (k / 32));
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    for (auto& v : c.ds) {
        const float d = style == 3 ? 0.0f : unit(rng) * 0.05f;
        v = __floats2half2_rn(d, d * 3.0f);
    }
    return c;
}

// One warp's results: lane 0 of dense_k_dots, or the owning lanes of lean_k_dots.
template <class Codec, int Columns, bool Lean>
bool warp_dots(const Case& c, int k, float (&out)[Columns], int column_offset = 0) {
    const auto* w = reinterpret_cast<const typename Codec::Block*>(c.blocks.data());
    const std::int8_t* x = c.codes.data() + std::size_t(column_offset) * k;
    const __half2* s = c.ds.data() + std::size_t(column_offset) * (k / 32);
    float lanes_out[32][Columns];
    const bool lockstep = probe::run_warp([&] {
        const int lane = static_cast<int>(threadIdx.x);
        if constexpr (Lean) {
            float total[kLeanPasses<Codec, Columns>];
            lean_k_dots<Codec, Columns>(w, x, s, k, total);
            for (int p = 0; p < kLeanPasses<Codec, Columns>; ++p) { lanes_out[lane][p] = total[p]; }
        } else {
            float acc[Columns];
            gg::dense_k_dots<Codec, Columns>(w, x, s, k, acc);
            for (int j = 0; j < Columns; ++j) { lanes_out[lane][j] = acc[j]; }
        }
    });
    for (int j = 0; j < Columns; ++j) {
        if constexpr (Lean) {
            constexpr int lanes = KLayout<Codec>::kLanes;
            out[j] = lanes_out[j % lanes][j / lanes];
        } else {
            out[j] = lanes_out[0][j];
        }
    }
    return lockstep;
}

static int failures = 0, compared = 0;

template <class Codec, int Columns>
void check(const char* name, std::mt19937& rng) {
    for (int k : {256, 768, 1280}) {
        for (int style = 0; style < 4; ++style) {
            for (int trial = 0; trial < (style == 0 ? 3 : 1); ++trial) {
                const Case c = make_case<Codec>(rng, k, Columns, style);
                float lean[Columns], plain[Columns];
                bool ok = warp_dots<Codec, Columns, true>(c, k, lean);
                ok &= warp_dots<Codec, Columns, false>(c, k, plain);
                for (int j = 0; j < Columns; ++j) {
                    float single[1];
                    ok &= warp_dots<Codec, 1, false>(c, k, single, j);
                    ++compared;
                    if (!ok || bits(lean[j]) != bits(single[0]) || bits(plain[j]) != bits(single[0])) {
                        ++failures;
                        std::printf("FAIL %s C=%d k=%d style=%d column %d: single %a (%08x) lean %a (%08x) plain %a (%08x) lockstep=%d\n",
                                    name, Columns, k, style, j, single[0], bits(single[0]), lean[j], bits(lean[j]),
                                    plain[j], bits(plain[j]), int(ok));
                    }
                }
            }
        }
    }
}

template <class Codec, int... C>
void check_all(const char* name, std::mt19937& rng, std::integer_sequence<int, C...>) {
    (check<Codec, C + 2>(name, rng), ...);
}

int main() {
    std::mt19937 rng(20261222);
    check_all<gg::GgmlQ4KPrefill>("Q4_K", rng, std::make_integer_sequence<int, 7>{});
    check_all<gg::GgmlQ5KPrefill>("Q5_K", rng, std::make_integer_sequence<int, 7>{});
    check_all<gg::GgmlQ6KPrefill>("Q6_K", rng, std::make_integer_sequence<int, 7>{});
    std::printf("%d columns compared, %lld warp exchanges, %d failures\n", compared, probe::exchanges, failures);
    std::printf("%s\n", failures ? "FAILED" : "PASS");
    return failures ? 1 : 0;
}
"""


@pytest.fixture(scope="module")
def identity_probe(tmp_path_factory):
    cuda = _cuda_include()
    if cuda is None:
        pytest.skip("no CUDA headers (cuda_fp16.h, cuda_bf16.h) under CUDA_HOME, CUDA_PATH, /usr/local/cuda or nvcc's root")
    source = (
        LANE_PRELUDE
        + _codec_source()
        + _reference_source()
        + "#define SUROGATE_FORK_GGML_COLUMNS_HOST_PROBE 1\n#include \"surogate_fork/ggml_columns_dot.cuh\"\n"
        + IDENTITY_MAIN
    )
    tmp = tmp_path_factory.mktemp("t58")
    return _build(tmp, "identity", source, ["-isystem", str(cuda), "-I", str(SERVE), "-I", str(FORK_INCLUDE)])


def test_column_kernels_match_the_single_column_dot(identity_probe):
    result = subprocess.run([str(identity_probe)], capture_output=True, text=True, timeout=600)
    assert result.returncode == 0 and result.stdout.strip().endswith("PASS"), result.stdout[-6000:] + result.stderr


# ----------------------------------------------------------------------------------------------
# 3. source pins


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_upstream_hooks():
    linear = _read(GGML / "ggml_linear.cu")
    swiglu = _read(GGML / "ggml_swiglu.cu")
    decode = _read(GGML / "ggml_dense_decode.cuh")
    assert linear.count('#include "surogate_fork/ggml_decode_columns.h"') == 1
    assert swiglu.count('#include "surogate_fork/ggml_decode_columns.h"') == 1
    assert len(re.findall(r"surogate_fork::ggml_decode_columns_\w+\(", linear)) == 1
    assert len(re.findall(r"surogate_fork::ggml_decode_columns_\w+\(", swiglu)) == 1
    # The linear hook sits in run_dense's K-quant branch, after the planes are quantised and before
    # upstream's own routes; the SwiGLU hook after swiglu_decode_launch quantises.
    run_dense = definition(linear, r"void run_dense\(", "run_dense")
    kquant = run_dense[: run_dense.index("const auto launch = [&]<class Codec>()")]
    assert "quantize_q8_1_planes_launch(x, k, tokens, codes, ds, stream)" in kquant
    assert re.search(r"if \(surogate_fork::ggml_decode_columns_linear\(type, blocks, rows, k, codes, ds, tokens, out,\s*"
                     r"beta != 0\.0f, stream\)\) \{\s*CUDA_CHECK\(cudaGetLastError\(\)\);\s*return;\s*\}", kquant)
    launch = definition(swiglu, r"void swiglu_decode_launch\(", "swiglu_decode_launch")
    head = launch[: launch.index("const auto launch = [&]<GgmlType Gate, GgmlType Up>()")]
    assert head.index("quantize_q8_1_planes_launch(x, k, tokens, codes, ds, stream)") < head.index("ggml_decode_columns_swiglu")
    assert re.search(r"if \(surogate_fork::ggml_decode_columns_swiglu\(gate_type, gate, up_type, up, rows, k, codes, ds,\s*"
                     r"tokens, out, stream\)\) \{\s*CUDA_CHECK\(cudaGetLastError\(\)\);\s*return;\s*\}", head)
    assert "static_assert(Columns >= 1 && Columns <= 8);" in decode
    assert "Columns == 1 || Columns == 2" not in decode


def test_fork_sources_and_wiring():
    cmake = _read(CMAKE)
    assert '"${SUROGATE_FORK_NATIVE_DIR}/serve/ggml_dense_columns.cu"' in cmake
    assert '"${SUROGATE_FORK_NATIVE_DIR}/serve/ggml_swiglu_columns.cu"' in cmake
    for name, env in (
        ("sinfer_linear_ggml_k_columns_lean_test", "SUROGATE_SERVE_GGML_DECODE_COLUMNS=1;"),
        ("sinfer_linear_ggml_k_columns_plain_test", "SUROGATE_SERVE_GGML_DECODE_COLUMNS=2;"),
        ("sinfer_linear_ggml_k_columns_lean_rows4_test", "SUROGATE_SERVE_GGML_DECODE_COLUMNS_ROWS_PER_BLOCK=4;"),
    ):
        assert f"add_test(NAME {name} COMMAND sinfer_linear_ggml_k_test)" in cmake
        assert re.search(re.escape(name) + r" PROPERTIES\s*ENVIRONMENT \"[^\"]*" + re.escape(env), cmake), name
    assert "sinfer_ggml_columns_bench" in cmake
    # A run without fixtures only covers zero weights, whose outputs do not depend on the column a
    # lane computes; the fork entries fail on upstream's message for it instead of passing.
    zero_only = "Only built-in zero-weight cases ran"
    assert zero_only in _read(REPO / "csrc/src/testing/serve/ops/linear/ggml/test_ggml_k.cpp")
    guard = re.search(r"sinfer_linear_ggml_k_columns_lean_test sinfer_linear_ggml_k_columns_plain_test\s*"
                      r"sinfer_linear_ggml_k_columns_lean_rows4_test PROPERTIES SKIP_RETURN_CODE 77(.*?)\)", cmake, re.S)
    assert guard and f'FAIL_REGULAR_EXPRESSION "{zero_only}"' in guard.group(1)
    # The bench times upstream's dense_decode_kernel at every width, not only the route it picks.
    bench = _read(REPO / "fork/native/bench/ggml-columns/ggml_columns_bench.cu")
    assert '{"dense", K::Off, 1, false, true}' in bench
    assert "gg::dense_decode_kernel<Codec><<<dim3(rows, tokens), 32, 0, stream_>>>(" in bench
    kernels = _read(KERNELS)
    # The plain kernel runs upstream's dot; the lean one the fork header's.
    assert "gg::dense_k_dots<Codec, Columns>(" in kernels and "lean_k_dots<Codec, Columns>(" in kernels
    # Output rounding as dense_decode_kernel and swiglu_k_dual_kernel do it.
    assert "__float2bfloat16_rn(acc + (accumulate ? __bfloat162float(out[i]) : 0.0f))" in kernels
    assert "__float2bfloat16_rn(acc + 0.0f)" in kernels
    assert "swiglu_clamped(__bfloat162float(halves[r][0][column])" in kernels
    dot = _read(DOT_CUH)
    assert "#ifndef SUROGATE_FORK_GGML_COLUMNS_HOST_PROBE" in dot


def test_ledger_topic():
    ledger = _read(LEDGER)
    block = ledger[ledger.index('id = "T58"') :]
    block = block[: block.find("[[topic]]") if "[[topic]]" in block else len(block)]
    for path in (
        "csrc/src/serve/ops/linear/ggml/ggml_dense_decode.cuh",
        "csrc/src/serve/ops/linear/ggml/ggml_linear.cu",
        "csrc/src/serve/ops/linear/ggml/ggml_swiglu.cu",
        "fork/native/serve/ggml_dense_columns.cu",
        "fork/patches/tests/native/test_ggml_decode_columns.py",
    ):
        assert f'"{path}"' in block, path
    assert "SUROGATE_SERVE_GGML_DECODE_COLUMNS" in block
    # References a maintainer can resolve in the repository only.
    for path in (LEDGER, REPO / "fork/docs/performance.md", REPO / "fork/native/bench/ggml-columns/ggml_columns_bench.cu",
                 REPO / "fork/native/bench/ggml-columns/run.sh"):
        text = block if path == LEDGER else _read(path)
        assert not re.search(r"\bP2-[01]\b|\bS1-F1\b|\blessons S\d", text), path
