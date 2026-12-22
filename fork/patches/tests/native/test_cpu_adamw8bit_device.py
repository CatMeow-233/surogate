"""Ledger topic T38 (8-bit CPU AdamW state for cpu_training), runnable without CUDA.

Two kinds of tests:

- The device comparison: kFlashAdamW8bitKernel, inverse_softsign and softsign_transform are cut out of
  csrc/src/runtime/optimizers/flash_adamw_8bit.cu as they stand and compiled as host C++ with IEEE arithmetic
  (-ffp-contract=off): one block of 256 std::threads, __syncthreads a std::barrier, the shared absmax arrays shared
  by those threads, atomicMax a compare-and-swap loop, FP16 through _Float16. The probe links the production
  fork/native/src/cpu_adamw8bit.cpp with its flags and runs both on the same state and gradients: one step from a
  random state, and 200 steps from the initial state with each keeping its own state. The CPU port replaces the
  kernel's divisions by per-call and per-group constants with reciprocal multiplications (surogate_fork/
  cpu_adamw8bit.h), so the two may differ in the last bit of a quotient and by one in a code at a rounding
  boundary; the bounds below say how far. Bounds cannot see every change of formula or order (moving the weight
  decay before the Adam term changes a master by about lr * wd of its update), so the same probe is also linked
  against the port built with SUROGATE_FORK_FLASH8_EXACT_DIVISION, which divides as the kernel does, and that build
  must give the kernel's bits exactly, including cases with a large lr * wd and group absmaxes below the 1e-12
  floor. The GPU build itself is not IEEE (--use_fast_math, contraction, __powf), so this is a check of the port's
  formulas, not of the GPU's bits. It needs a C++20 compiler with OpenMP; without one it is skipped.
- Source pins of the upstream call site in step_cpu_streaming and of the CMake wiring.

What the probe checks on a GPU host is nothing: GPU behaviour is unverified here; fork/docs/performance.md
("cpu_training 的 8-bit CPU AdamW 状态") gives the RTX 5090 check.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
KERNEL = REPO / "csrc/src/runtime/optimizers/flash_adamw_8bit.cu"
KERNEL_H = REPO / "csrc/src/runtime/optimizers/flash_adamw_8bit.h"
OPTIMIZER = REPO / "csrc/src/runtime/optimizers/adamw_8bit_optimizer.cpp"
FORK = REPO / "fork/native"
PORT = FORK / "src/cpu_adamw8bit.cpp"
CMAKE = FORK / "cmake/cpu_step_kernels.cmake"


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


def line_matching(path: Path, pattern: str) -> str:
    match = re.search(pattern, path.read_text(encoding="utf-8"), re.MULTILINE)
    assert match, f"{path.relative_to(REPO)}: no line matching {pattern!r}"
    return match.group(0)


PRELUDE = r"""
#include <algorithm>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "surogate_fork/cpu_adamw8bit.h"

// ---- CUDA host stubs: one block of real threads ---------------------------------------------------------------
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
struct probe_dim3 { unsigned int x, y, z; };
static thread_local probe_dim3 threadIdx{0, 0, 0};
static probe_dim3 blockIdx{0, 0, 0}, gridDim{1, 1, 1}, blockDim{256, 1, 1};
static std::barrier<>* g_barrier = nullptr;
static inline void __syncthreads() { g_barrier->arrive_and_wait(); }
static inline int atomicMax(int* address, int value) {
    std::atomic_ref<int> cell(*address);
    int old = cell.load();
    while (old < value && !cell.compare_exchange_weak(old, value)) {}
    return old;
}
using std::isinf;
using std::isnan;
using std::max;
using std::min;
static inline int __float_as_int(float f) {
    int i;
    std::memcpy(&i, &f, sizeof(i));
    return i;
}
static inline float probe_powf(float x, float y) { return std::pow(x, y); }  // glibc declares __powf itself
#define __powf probe_powf
static inline int __float2int_rn(float x) {  // cvt.rni.s32.f32: nearest even, NaN -> 0, saturating
    if (std::isnan(x)) return 0;
    const float r = std::nearbyint(x);
    if (r >= 2147483648.0f) return 2147483647;
    if (r < -2147483648.0f) return -2147483647 - 1;
    return static_cast<int>(r);
}
struct half { _Float16 value; };
static inline float __half2float(half h) { return static_cast<float>(h.value); }
static inline half __float2half(float f) { return half{static_cast<_Float16>(f)}; }
struct nv_bfloat16 {  // __float2bfloat16: round to nearest even, NaN -> 0x7fff
    std::uint16_t bits;
    nv_bfloat16() = default;
    nv_bfloat16(float value) {
        std::uint32_t u;
        std::memcpy(&u, &value, 4);
        bits = (u & 0x7fffffffu) > 0x7f800000u ? 0x7fff : static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
    explicit operator float() const {
        std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
        float value;
        std::memcpy(&value, &u, 4);
        return value;
    }
};
// The kernel's T70 branch (kSrMaster, not instantiated here) names these.
static inline nv_bfloat16 __ushort_as_bfloat16(unsigned short bits) {
    nv_bfloat16 value;
    value.bits = bits;
    return value;
}
#include "surogate_fork/bf16_sr_store.cuh"
"""

PROBE_MAIN = r"""
// ---- probe ----------------------------------------------------------------------------------------------------
template <class T>
static void device_step(T* p, T* g, std::int8_t* m8, std::uint8_t* v8, std::uint16_t* ms, std::uint16_t* vs, int n,
                        float lr, float b1, float b2, float eps, int step, float wd, float gscale) {
    std::barrier<> barrier(256);
    g_barrier = &barrier;
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < 256; ++t) {
        threads.emplace_back([&, t] {
            threadIdx.x = t;
            kFlashAdamW8bitKernel<T>(p, g, reinterpret_cast<signed char*>(m8), v8, reinterpret_cast<half*>(ms),
                                     reinterpret_cast<half*>(vs), b1, b2, eps, step, lr, wd, nullptr, nullptr,
                                     &gscale, n);
        });
    }
    for (auto& th : threads) th.join();
}

static std::uint64_t mix(std::uint64_t h) {
    h ^= h >> 31; h *= 0xbf58476d1ce4e5b9ull; h ^= h >> 29; h *= 0x94d049bb133111ebull; h ^= h >> 32;
    return h;
}
static float gauss(std::uint64_t h) {
    const float u1 = (static_cast<float>(h & 0xffffff) + 0.5f) / 16777216.0f;
    const float u2 = static_cast<float>((h >> 24) & 0xffffff) / 16777216.0f;
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
}
static float grad_value(std::size_t i, std::uint64_t step, bool specials) {
    const std::uint64_t h = mix((i + 1) * 0x9e3779b97f4a7c15ull + step * 0xc2b2ae3d27d4eb4full);
    if (specials) {
        switch (h % 211) {
            case 0: return std::nanf("");
            case 1: return INFINITY;
            case 2: return 0.0f;
            default: break;
        }
    }
    float x = gauss(h) * 4.0f;
    if (((h >> 50) & 127) == 0) x *= 30.0f;
    return x;
}

static float to_float(float x) { return x; }
static float to_float(nv_bfloat16 x) { return static_cast<float>(x); }

struct Stats {
    double max_param_rel = 0.0;  // |cpu - device| / max(|update|, ulp of the master)
    long param_diff = 0, code_diff = 0, scale_diff = 0;
    long param_bits = 0, scale_bits = 0;  // elements and groups whose stored bits differ at all
    int max_code = 0;
    long elems = 0, groups = 0;
};

template <class T>
static Stats compare(float lr,
                     const std::vector<T>& p0, const std::vector<T>& pd, const std::vector<T>& pc,
                     const std::vector<std::int8_t>& md, const std::vector<std::int8_t>& mc,
                     const std::vector<std::uint8_t>& vd, const std::vector<std::uint8_t>& vc,
                     const std::vector<std::uint16_t>& smd, const std::vector<std::uint16_t>& smc,
                     const std::vector<std::uint16_t>& svd, const std::vector<std::uint16_t>& svc) {
    Stats s;
    const std::size_t n = p0.size();
    s.elems = static_cast<long>(n);
    for (std::size_t i = 0; i < n; ++i) {
        const float a = to_float(pd[i]), b = to_float(pc[i]), before = to_float(p0[i]);
        s.param_bits += std::memcmp(&pd[i], &pc[i], sizeof(T)) != 0;
        if (std::isnan(a) || std::isnan(b)) {
            if (std::isnan(a) != std::isnan(b)) { s.param_diff++; s.max_param_rel = 1e30; }
            continue;
        }
        if (a != b) {
            s.param_diff++;
            // Relative to the element's update, but at least lr (where m cancels to nearly zero the update's own
            // size is no scale) and at least the master's own rounding (BF16).
            const double ulp = std::ldexp(1.0, std::ilogb(std::max(std::fabs(a), 1e-30f)) - (sizeof(T) == 2 ? 7 : 23));
            const double scale = std::max({std::fabs(static_cast<double>(a) - before), static_cast<double>(lr), ulp});
            s.max_param_rel = std::max(s.max_param_rel, std::fabs(static_cast<double>(a) - b) / scale);
        }
        const int dm = std::abs(md[i] - mc[i]), dv = std::abs(vd[i] - vc[i]);
        s.code_diff += (dm != 0) + (dv != 0);
        s.max_code = std::max({s.max_code, dm, dv});
    }
    s.groups = static_cast<long>(smd.size());
    for (std::size_t k = 0; k < smd.size(); ++k) {
        // FP16 bit patterns of positive values are ordered: one step is one FP16 ulp.
        s.scale_diff += std::abs(smd[k] - smc[k]) > 1 || std::abs(svd[k] - svc[k]) > 1;
        s.scale_bits += smd[k] != smc[k] || svd[k] != svc[k];
    }
    return s;
}

template <class T>
// `tiny` scales the gradients of group k by 2^-(4 * (k % 16)), so that group absmaxes run from about 1e-4 down past
// the kernel's 1e-12 floor; `lr` and `wd` large make the order of the decay against the Adam term visible.
static int run(const char* tag, int n, int steps, bool random_state, float lr = 1e-4f, float wd = 0.01f,
               bool tiny = false) {
    const std::size_t groups = (static_cast<std::size_t>(n) + 31) / 32;
    std::vector<T> p0(n), pd(n), pc(n), g(n);
    std::vector<std::int8_t> md(n), mc(n);
    std::vector<std::uint8_t> vd(n), vc(n);
    std::vector<std::uint16_t> smd(groups), smc(groups), svd(groups), svc(groups);
    for (int i = 0; i < n; ++i) p0[i] = pd[i] = pc[i] = T(gauss(mix(i + 77)) * 0.02f);
    surogate_fork::flash8_init({mc.data(), vc.data(), smc.data(), svc.data()}, n);
    if (random_state) {
        for (int i = 0; i < n; ++i) {
            const std::uint64_t h = mix(i * 31 + 5);
            mc[i] = static_cast<std::int8_t>(static_cast<int>(h % 255) - 127);
            vc[i] = static_cast<std::uint8_t>((h >> 8) % 256);
        }
        for (std::size_t k = 0; k < groups; ++k) {
            const std::uint64_t h = mix(k * 7 + 3);
            smc[k] = static_cast<std::uint16_t>(0x0400 + h % 0x3000);         // positive normal FP16 values
            svc[k] = static_cast<std::uint16_t>(k % 5 ? 0x0400 + (h >> 16) % 0x3000 : 1 + (h >> 16) % 0x3ff);
        }
    }
    md = mc; vd = vc; smd = smc; svd = svc;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f, gscale = 1.0f / 16384;
    for (int step = 1; step <= steps; ++step) {
        for (int i = 0; i < n; ++i) {
            const float x = grad_value(i, step, random_state);
            g[i] = T(tiny ? std::ldexp(x, -4 * ((i / 32) % 16)) : x);
        }
        p0 = pd;
        device_step<T>(pd.data(), g.data(), md.data(), vd.data(), smd.data(), svd.data(), n, lr, b1, b2, eps, step,
                       wd, gscale);
        const surogate_fork::Flash8Step s{lr, b1, b2, 1.0f - std::pow(b1, static_cast<float>(step)),
                                          1.0f - std::pow(b2, static_cast<float>(step)), eps, wd, gscale};
        const surogate_fork::Flash8State st{mc.data(), vc.data(), smc.data(), svc.data()};
        if constexpr (sizeof(T) == 2) {
            surogate_fork::flash8_step_bf16_param(pc.data(), g.data(), st, n, s);
        } else {
            surogate_fork::flash8_step_f32(pc.data(), g.data(), st, n, s);
        }
        if (random_state) break;  // one step from the same state
    }
    // After many steps each side has its own state; compare the decoded moments too.
    std::vector<float> m_dev(n), v_dev(n), m_cpu(n), v_cpu(n);
    surogate_fork::flash8_decode({md.data(), vd.data(), smd.data(), svd.data()}, n, m_dev.data(), v_dev.data());
    surogate_fork::flash8_decode({mc.data(), vc.data(), smc.data(), svc.data()}, n, m_cpu.data(), v_cpu.data());
    double m_rel = 0.0, v_rel = 0.0, m_ref = 0.0, v_ref = 0.0;
    for (int i = 0; i < n; ++i) {
        m_ref = std::max(m_ref, static_cast<double>(std::fabs(m_dev[i])));
        v_ref = std::max(v_ref, static_cast<double>(v_dev[i]));
    }
    for (int i = 0; i < n; ++i) {
        m_rel = std::max(m_rel, std::fabs(static_cast<double>(m_dev[i]) - m_cpu[i]) / std::max(m_ref, 1e-30));
        v_rel = std::max(v_rel, std::fabs(static_cast<double>(v_dev[i]) - v_cpu[i]) / std::max(v_ref, 1e-30));
    }
    const Stats st = compare(lr, random_state ? p0 : std::vector<T>(n, T(0.0f)), pd, pc, md, mc, vd, vc, smd, smc, svd, svc);
    double p_rel = 0.0, p_ref = 0.0;
    for (int i = 0; i < n; ++i) p_ref = std::max(p_ref, static_cast<double>(std::fabs(to_float(pd[i]) - to_float(T(gauss(mix(i + 77)) * 0.02f)))));
    for (int i = 0; i < n; ++i) {
        const float a = to_float(pd[i]), b = to_float(pc[i]);
        if (std::isnan(a) || std::isnan(b)) continue;
        p_rel = std::max(p_rel, std::fabs(static_cast<double>(a) - b) / std::max(p_ref, 1e-30));
    }
    std::printf("STAT %s n=%d steps=%d param_diff=%ld/%ld max_param_diff_lr=%.3g code_diff=%ld/%ld max_code=%d "
                "scale_over_1ulp=%ld/%ld moment_rel_m=%.3g moment_rel_v=%.3g drift_rel=%.3g param_bits=%ld "
                "scale_bits=%ld\n",
                tag, n, random_state ? 1 : steps, st.param_diff, st.elems, st.max_param_rel, st.code_diff,
                2 * st.elems, st.max_code, st.scale_diff, st.groups, m_rel, v_rel, p_rel, st.param_bits,
                st.scale_bits);
    return 0;
}

int main() {
    run<float>("f32-one-step", 65536 + 5, 1, true);
    run<nv_bfloat16>("bf16-one-step", 40000, 1, true);
    run<float>("f32-200-steps", 16384 + 7, 200, false);
    run<nv_bfloat16>("bf16-200-steps", 16384 + 7, 200, false);
    run<float>("f32-wd-tiny-50-steps", 16384 + 7, 50, false, 1e-2f, 0.5f, true);
    run<nv_bfloat16>("bf16-wd-tiny-50-steps", 16384 + 7, 50, false, 1e-2f, 0.5f, true);
    std::printf("OK\n");
    return 0;
}
"""


def probe_source() -> str:
    parts = [
        PRELUDE,
        "// ---- flash_adamw_8bit.h / .cu ----",
        line_matching(KERNEL_H, r"^constexpr int FLASH_ADAMW8BIT_GROUP_SIZE = \d+;$"),
        "namespace optimizers {",
        line_matching(KERNEL, r"^constexpr int FLASH_GROUP_SIZE = [^;]*;"),
        line_matching(KERNEL, r"^constexpr int FLASH_BLOCK_THREADS = [^;]*;"),
        line_matching(KERNEL, r"^constexpr int FLASH_BLOCK_SIZE_N = [^;]*;"),
        line_matching(KERNEL, r"^constexpr int FLASH_GROUPS_PER_BLOCK = [^;]*;"),
        line_matching(KERNEL, r"^constexpr int FLASH_N_PER_THREAD = [^;]*;"),
        definition(KERNEL, r"__device__ __forceinline__ float softsign_transform\("),
        definition(KERNEL, r"__device__ __forceinline__ float inverse_softsign\("),
        definition(
            KERNEL,
            r"template <typename T, bool kSrMaster = false>\s*__launch_bounds__\([^)]*\) __global__\s*"
            r"void kFlashAdamW8bitKernel\([^{]*MasterSrKey sr_key = \{\}\)",  # through T70's defaulted last parameter
        ),
        "}  // namespace optimizers",
        "using optimizers::kFlashAdamW8bitKernel;",
        PROBE_MAIN,
    ]
    return "\n\n".join(parts)


STAT = re.compile(
    r"STAT (\S+) n=(\d+) steps=(\d+) param_diff=(\d+)/(\d+) max_param_diff_lr=(\S+) code_diff=(\d+)/(\d+) "
    r"max_code=(\d+) scale_over_1ulp=(\d+)/(\d+) moment_rel_m=(\S+) moment_rel_v=(\S+) drift_rel=(\S+) "
    r"param_bits=(\d+) scale_bits=(\d+)"
)
TAGS = {
    "f32-one-step",
    "bf16-one-step",
    "f32-200-steps",
    "bf16-200-steps",
    "f32-wd-tiny-50-steps",
    "bf16-wd-tiny-50-steps",
}


def run_probe(work: Path, exact: bool) -> dict:
    """Builds and runs the probe against the port as production compiles it, or (exact) with
    SUROGATE_FORK_FLASH8_EXACT_DIVISION, the kernel's divisions in place of the reciprocal multiplications."""
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("no C++ compiler (g++ or clang++) to build the 8-bit AdamW device probe")
    source = work / "probe.cpp"
    source.write_text(probe_source(), encoding="utf-8")
    include = str(FORK / "include")
    name = "exact" if exact else "production"
    port_obj = work / f"cpu_adamw8bit-{name}.o"
    # The port with its production flags (fork/native/cmake/cpu_step_kernels.cmake), at -O3 as in Release.
    build = [
        [compiler, "-std=c++20", "-O3", "-fopenmp", "-fno-math-errno", "-ffp-contract=off", "-I", include]
        + (["-DSUROGATE_FORK_FLASH8_EXACT_DIVISION"] if exact else [])
        + ["-c", str(PORT), "-o", str(port_obj)],
        [
            compiler,
            "-std=c++20",
            "-O2",
            "-ffp-contract=off",
            "-fopenmp",
            "-pthread",
            "-I",
            include,
            str(source),
            str(port_obj),
            "-o",
            str(work / f"probe-{name}"),
        ],
    ]
    for cmd in build:
        built = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if built.returncode != 0 and ("fopenmp" in built.stderr or "omp.h" in built.stderr):
            pytest.skip("the compiler has no OpenMP: " + built.stderr[-300:])
        assert built.returncode == 0, built.stderr[-4000:]
    out = subprocess.run([str(work / f"probe-{name}")], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0 and out.stdout.rstrip().endswith("OK"), out.stdout + out.stderr
    result = {}
    for line in out.stdout.splitlines():
        m = STAT.match(line)
        if m:
            g = m.groups()
            result[g[0]] = {
                "param_diff": int(g[3]),
                "elems": int(g[4]),
                "max_param_diff_lr": float(g[5]),
                "code_diff": int(g[6]),
                "codes": int(g[7]),
                "max_code": int(g[8]),
                "scale_over_1ulp": int(g[9]),
                "moment_rel_m": float(g[11]),
                "moment_rel_v": float(g[12]),
                "drift_rel": float(g[13]),
                "param_bits": int(g[14]),
                "scale_bits": int(g[15]),
                "line": line,
            }
    assert set(result) == TAGS, out.stdout
    return result


@pytest.fixture(scope="module")
def stats(tmp_path_factory) -> dict:
    return run_probe(tmp_path_factory.mktemp("cpu_adamw8bit_device"), exact=False)


@pytest.fixture(scope="module")
def exact_stats(tmp_path_factory) -> dict:
    return run_probe(tmp_path_factory.mktemp("cpu_adamw8bit_device_exact"), exact=True)


@pytest.mark.parametrize("tag", sorted(TAGS))
def test_with_the_kernels_divisions_the_port_has_the_kernels_bits(exact_stats, tag):
    """The port built with SUROGATE_FORK_FLASH8_EXACT_DIVISION computes the kernel's expressions in the kernel's
    order, so every master, code and scale must have the bits of kFlashAdamW8bitKernel compiled as IEEE host C++,
    after one step from a random state and after 50 or 200 steps with each side keeping its own state. This is the
    test that notices a change of formula or order on either side (an upstream rewrite of the kernel included): the
    bounds of the production build below would let a difference of lr * wd in the decay order, or a moved absmax
    floor, pass. The 50-step cases use lr 1e-2 and weight decay 0.5, and groups with absmaxes below 1e-12."""
    s = exact_stats[tag]
    print(s["line"])
    assert s["param_bits"] == 0 and s["code_diff"] == 0 and s["scale_bits"] == 0, s["line"]


@pytest.mark.parametrize("tag", ["f32-one-step", "bf16-one-step"])
def test_one_step_matches_the_device_kernel_to_the_last_bits(stats, tag):
    """From the same random state: codes within 1 of the kernel's, scales within one FP16 ulp, FP32 masters within
    1e-4 of their update (at least lr), BF16 masters within one BF16 ulp."""
    s = stats[tag]
    print(s["line"])
    assert s["max_code"] <= 1, s["line"]
    assert s["code_diff"] <= s["codes"] // 100, s["line"]  # at most 1% of the codes move by one
    assert s["scale_over_1ulp"] == 0, s["line"]
    bound = 1.0 if tag.startswith("bf16") else 1e-4
    assert s["max_param_diff_lr"] <= bound, s["line"]


@pytest.mark.parametrize("tag", ["f32-200-steps", "bf16-200-steps", "f32-wd-tiny-50-steps", "bf16-wd-tiny-50-steps"])
def test_many_steps_stay_with_the_device_kernel(stats, tag):
    """Each side keeps its own state for 200 (or 50) steps: the decoded moments and the masters stay within 1% of
    the largest moment and of the largest total update."""
    s = stats[tag]
    print(s["line"])
    assert s["moment_rel_m"] <= 1e-2 and s["moment_rel_v"] <= 1e-2, s["line"]
    assert s["drift_rel"] <= 1e-2, s["line"]


def test_step_cpu_streaming_steps_8bit_slots_through_the_fork_module():
    text = " ".join(OPTIMIZER.read_text(encoding="utf-8").split())
    hook = (
        "if (mImpl->cpu_checkpoint.eight_bit()) { mImpl->cpu_checkpoint .step_8bit(slot, master, grad, "
        "learning_rate, beta_1, beta_2, t, epsilon, weight_decay, grad_scale); continue; }"
    )
    assert hook in text
    # The hook sits after the slot-size check and before upstream's FP32-state branches.
    assert text.index("no longer matches its CPU AdamW slot") < text.index(hook) < text.index("cpu_adamw_step(master")


def test_the_port_gets_the_kernels_flags():
    text = CMAKE.read_text(encoding="utf-8")
    assert "SUROGATE_FORK_CPU_ADAMW8BIT_SRC" in text
    assert re.search(
        r'set_source_files_properties\("\$\{SUROGATE_FORK_CPU_STEP_KERNELS_SRC\}" "\$\{SUROGATE_FORK_CPU_ADAMW8BIT_SRC\}"'
        r'\s*PROPERTIES COMPILE_OPTIONS "-fno-math-errno;-ffp-contract=off"\)',
        text,
    )
