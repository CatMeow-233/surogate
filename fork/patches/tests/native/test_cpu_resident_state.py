"""Ledger topic T138 (SUROGATE_FORK_CPU_RESIDENT_STATE): the FP32 AdamW moments of the first blocks on the card under
cpu_training, updated by a device kernel with upstream's expression, runnable without a GPU.

- The host checks: fork/native/tests/host/cpu_resident_state_check.cpp, compiled with the host compiler from the
  production sources (upstream's cpu_adamw.cpp with production flags; T138's protocol, T122's step and T21's containers;
  the fork loops with their flags) and run against an emulated device whose work runs only when waited for. They check
  the switch, the plan, the kernel's element function against upstream's three loops over random and special values,
  whole pipelined steps (BF16 and FP32 masters, two of five blocks and every block resident, nothing resident) against
  upstream's serial loop with readers that check each master right after its wait, a checkpoint save, a resume, a slot
  that stops matching (upstream's error and prefix) and the 8-bit state. They need what T21's host checks need.
- Planted mutants: the host program built again with one protocol step or one rounding step removed must fail.
- The kernel's PTX (needs nvcc): only separately rounded mul/add/sub/div/sqrt in f32, no fma, no .ftz, no approximation.
- The Python start-up check refuses exactly the values the native readers refuse.
- Source pins of the hooks in upstream files and fork modules.

The GPU half (the kernel on the card, its PCIe rate, the time saved) is unverified here; fork/docs/performance.md
"cpu_training 前几层的 AdamW 状态留在卡上（T138）" gives the RTX 5090 checks and fork/card/experiments.toml the rows.
"""

import concurrent.futures
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from surogate._fork import switch_values as sv

REPO = Path(__file__).resolve().parents[4]
FORK_NATIVE = REPO / "fork/native"
UTILITIES = REPO / "csrc/src/utilities"
HEADER = FORK_NATIVE / "include/surogate_fork/cpu_resident_state.h"
CORE = FORK_NATIVE / "src/cpu_resident_state.cpp"
KERNEL = FORK_NATIVE / "src/cpu_resident_state.cu"
SLOT = FORK_NATIVE / "src/cpu_step_slot.cpp"
PIPELINE = FORK_NATIVE / "src/cpu_step_pipeline.cpp"
CHECKPOINT = FORK_NATIVE / "src/cpu_adamw_checkpoint.cpp"
CHECK = FORK_NATIVE / "tests/host/cpu_resident_state_check.cpp"
OPTIMIZER = REPO / "csrc/src/runtime/optimizers/adamw_8bit_optimizer.cpp"
WM = REPO / "csrc/src/runtime/dsl/dsl_weight_manager.cpp"
STORE = FORK_NATIVE / "src/cpu_grad_store_fork.cpp"
CMAKE = FORK_NATIVE / "cmake/fork_native.cmake"

HOST_CHECK_NAMES = [
    "resident_state_switch_parses_and_refuses_junk",
    "resident_state_plan_takes_a_prefix_of_blocks_while_they_fit",
    "resident_state_the_vector_path_needs_every_pointer_aligned",
    "resident_state_element_equals_upstreams_loops_bit_for_bit",
    "resident_state_steps_equal_serial_bf16_master",
    "resident_state_steps_equal_serial_fp32_master_bf16_grads",
    "resident_state_steps_equal_serial_fp32_master_fp32_grads",
    "resident_state_steps_equal_serial_with_every_block_resident",
    "resident_state_more_than_ten_blocks_step_every_resident_slot_once",
    "resident_state_a_resume_uploads_the_loaded_moments",
    "resident_state_nothing_fits_leaves_every_slot_on_the_host",
    "resident_state_only_the_owning_optimizer_skips_its_slots",
    "resident_state_a_slot_that_no_longer_matches_gives_the_moments_back",
    "resident_state_nothing_is_resident_with_the_8bit_state",
    "resident_state_waits_reach_the_device_only_for_resident_masters",
]

#: Compiled as surogate-common compiles them (-O3 -fopenmp, default contraction); the check file without contraction.
SOURCES = [
    FORK_NATIVE / "tests/host/stubs.cpp",
    REPO / "csrc/src/runtime/optimizers/cpu_adamw.cpp",
    UTILITIES / "safetensors.cpp",
    UTILITIES / "cu_file_fallback.cpp",
    UTILITIES / "cu_file_common.cpp",
    UTILITIES / "tensor.cpp",
    UTILITIES / "dtype.cpp",
    UTILITIES / "utils.cpp",
    CHECKPOINT,
    PIPELINE,
    SLOT,
    FORK_NATIVE / "src/cpu_embed_split.cpp",
    CORE,
]
KERNEL_SOURCES = [FORK_NATIVE / "src/cpu_step_kernels.cpp", FORK_NATIVE / "src/cpu_adamw8bit.cpp"]
NO_CONTRACT = ["-fno-math-errno", "-ffp-contract=off"]


def flat(path: Path) -> str:
    return " ".join(path.read_text(encoding="utf-8").split())


def body(path: Path, signature: str) -> str:
    """The brace-balanced body of the first definition matching `signature` (a regex), whitespace collapsed."""
    text = path.read_text(encoding="utf-8")
    match = re.search(signature + r"[^;{]*\{", text)
    assert match, f"{path.relative_to(REPO)}: no definition matching {signature!r}"
    depth, start = 1, match.end()
    for end in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            return " ".join(text[start:end].split())
    raise AssertionError(f"{path.relative_to(REPO)}: unbalanced braces after {signature!r}")


# ---------------------------------------------------------------------------------------------------------------
# Host checks


def _cuda_home() -> Path | None:
    for candidate in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if not candidate:
            continue
        root = Path(candidate)
        headers = ("cuda_runtime.h", "cuda_bf16.h", "cuda_fp8.h", "cublas_v2.h", "nvtx3/nvToolsExt.h")
        if all((root / "include" / h).exists() for h in headers) and _cudart_dir(root):
            return root
    return None


def _cudart_dir(root: Path) -> Path | None:
    for lib in ("lib64", "lib", "targets/x86_64-linux/lib"):
        if (root / lib / "libcudart.so").exists():
            return root / lib
    return None


def _header_dirs() -> list[Path] | None:
    roots = [Path(os.environ["FORK_FC_DEPS"])] if os.environ.get("FORK_FC_DEPS") else []
    roots += sorted(REPO.glob("csrc/build*/_deps"))
    for root in roots:
        fmt, json = root / "fmt-src/include", root / "json-src/include"
        if (fmt / "fmt/core.h").exists() and (json / "nlohmann/json.hpp").exists():
            return [fmt, json]
    if Path("/usr/include/fmt/core.h").exists() and Path("/usr/include/nlohmann/json.hpp").exists():
        return []
    return None


class Builder:
    """Compiles the host program once; rebuilds it with mutated copies of single sources."""

    def __init__(self, work: Path):
        cuda = _cuda_home()
        headers = _header_dirs()
        compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
        if cuda is None or headers is None or compiler is None:
            pytest.skip(
                "the T138 host checks need a C++20 compiler with OpenMP, a CUDA toolkit (CUDA_HOME with "
                "cuda_runtime.h, cublas_v2.h, nvtx3 and libcudart.so) and the fmt and nlohmann_json headers "
                f"(FORK_FC_DEPS or csrc/build/_deps); found compiler={compiler}, CUDA_HOME={cuda}, headers={headers}"
            )
        self.work = work
        self.compiler = compiler
        self.lib = _cudart_dir(cuda)
        self.flags = ["-std=c++20", "-O3", "-fopenmp", "-DFMT_HEADER_ONLY"]
        self.includes = [f"-I{FORK_NATIVE / 'include'}", f"-I{REPO / 'csrc/src'}", "-isystem", str(cuda / "include")]
        for directory in headers:
            self.includes += ["-isystem", str(directory)]
        self.jobs = [(CHECK, NO_CONTRACT)] + [(s, []) for s in SOURCES] + [(s, NO_CONTRACT) for s in KERNEL_SOURCES]
        self.objects = self._compile_all(self.jobs, work / "base", [])

    def _compile(self, source: Path, extra: list[str], out: Path, include_first: list[str]) -> Path:
        obj = out / f"{source.parent.name}_{source.stem}.o"
        cmd = [self.compiler, *self.flags, *include_first, *self.includes, *extra, "-c", str(source), "-o", str(obj)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        assert result.returncode == 0, f"compiling {source} failed:\n{result.stderr[-4000:]}"
        return obj

    def _compile_all(self, jobs, out: Path, include_first) -> dict:
        out.mkdir(parents=True, exist_ok=True)
        workers = max(1, min(4, os.cpu_count() or 1))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            objs = list(pool.map(lambda j: self._compile(j[0], j[1], out, include_first), jobs))
        return {job[0]: obj for job, obj in zip(jobs, objs)}

    def link(self, objects: dict, out: Path) -> Path:
        binary = out / "cpu_resident_state_check"
        cmd = [self.compiler, "-fopenmp", *map(str, objects.values()), f"-L{self.lib}", "-lcudart",
               f"-Wl,-rpath,{self.lib}", "-o", str(binary)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        assert result.returncode == 0, f"linking failed:\n{result.stderr[-4000:]}"
        return binary

    def mutant(self, name: str, path: Path, old: str, new: str) -> Path:
        """The program with `old` replaced by `new` in `path` (a source or the header)."""
        text = path.read_text(encoding="utf-8")
        assert text.count(old) == 1, f"mutant {name}: {old!r} is not unique in {path.name}"
        out = self.work / f"mutant_{name}"
        out.mkdir()
        objects = dict(self.objects)
        if path == HEADER:
            inc = out / "include/surogate_fork"
            inc.mkdir(parents=True)
            (inc / path.name).write_text(text.replace(old, new), encoding="utf-8")
            users = [j for j in self.jobs if j[0] in (CHECK, CORE, SLOT, CHECKPOINT, PIPELINE)]
            objects.update(self._compile_all(users, out, [f"-I{out / 'include'}"]))
        else:
            copy = out / path.name
            copy.write_text(text.replace(old, new), encoding="utf-8")
            extra = next(j[1] for j in self.jobs if j[0] == path)
            objects[path] = self._compile(copy, extra, out, [f"-I{path.parent}"])
        return self.link(objects, out)


def run_program(binary: Path, *args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("SUROGATE_FORK_")}
    env["OMP_NUM_THREADS"] = "2"
    return subprocess.run([str(binary), *args], capture_output=True, text=True, env=env, timeout=900)


def outcomes_of(result: subprocess.CompletedProcess) -> dict[str, str]:
    outcomes: dict[str, str] = {}
    for line in result.stdout.splitlines():
        if line.startswith("ok "):
            outcomes[line[3:]] = ""
        elif line.startswith("FAIL "):
            name, _, why = line[5:].partition(": ")
            outcomes[name] = why or "failed"
    return outcomes


@pytest.fixture(scope="module")
def builder(tmp_path_factory) -> Builder:
    return Builder(tmp_path_factory.mktemp("t138-host"))


@pytest.fixture(scope="module")
def host_run(builder):
    binary = builder.link(builder.objects, builder.work / "base")
    result = run_program(binary)
    outcomes = outcomes_of(result)
    if "setup" in outcomes:
        pytest.fail(f"the host checks could not set up: {outcomes['setup']}")
    assert result.returncode == sum(1 for why in outcomes.values() if why), (result.stdout, result.stderr)
    return binary, outcomes, result.stderr.splitlines()


def test_the_host_program_runs_exactly_the_listed_checks(host_run):
    assert list(host_run[1]) == HOST_CHECK_NAMES


@pytest.mark.parametrize("name", HOST_CHECK_NAMES)
def test_host_check(host_run, name):
    outcomes = host_run[1]
    assert name in outcomes, f"the host program did not run {name}"
    assert outcomes[name] == "", outcomes[name]


def test_the_log_says_what_is_resident_and_why_nothing_is(host_run):
    lines = [line for line in host_run[2] if line.startswith("[surogate fork T138] ")]
    on = [line for line in lines if "resident on the card" in line]
    assert any("AdamW moments of blocks 0-1 resident on the card: 2 of 5 blocks" in line for line in on), lines
    assert all("SUROGATE_FORK_CPU_RESIDENT_STATE" in line for line in on)
    # each reason once per process, however many optimizers hit it
    for reason in ("nothing is resident: the free device memory is not above the margin",
                   "nothing is resident: the moments are T38's 8-bit state",
                   "resident moments given back to the host: a slot no longer matches its plan"):
        assert sum(1 for line in lines if reason in line) == 1, (reason, lines)


MUTANTS = {
    # the device moments start from what the host holds (zeros, or a resume's)
    "no_upload": (CORE, "    if (r.needs_upload) {", "    if (false) {"),
    # a checkpoint save reads the device moments back first
    "no_download": (CORE, "        download_locked(*r, r->m == data, r->v == data);", "        (void)data;"),
    # a resume's moments reach the device
    "no_reupload_after_load": (CORE, "        r->needs_upload = true;", "        (void)r;"),
    # the plan lists the resident slots by block, not in slot order (sorted names put blocks[10] before blocks[1])
    "slots_in_slot_order": (CORE, "    // plan.slots stays grouped by block", "    std::sort(plan.slots.begin(), plan.slots.end());\n    // plan.slots stays grouped by block"),
    # start_step leaves the resident slots out (otherwise they take two steps)
    "slot_stepped_twice": (SLOT, "            if (cpu_resident_state::owns_slot(&checkpoint, name)) continue;", ""),
    # gather_block's copy is ordered after the block's kernel
    "copy_not_ordered": (PIPELINE, "    if (const ExternalWaits* x = external()) (void)x->wait_master_on(master, stream);  // T138: no host wait",
                         "    (void)stream;"),
    # host readers wait for the kernel
    "host_reader_does_not_wait": (PIPELINE, "    if (const ExternalWaits* x = external()) x->wait_master(master);  // T138\n}\n\nvoid wait_master_for_copy",
                                  "}\n\nvoid wait_master_for_copy"),
    # upstream's association: (1 - beta2) * gi first, then * gi
    "v_term_reassociated": (HEADER, "mul(mul(s.one_minus_beta2, gi), gi)", "mul(s.one_minus_beta2, mul(gi, gi))"),
    # p * wd_factor - (lr * m_hat) / (sqrt(v_hat) + eps), not lr * (m_hat / ...)
    "update_reassociated": (HEADER, "div(mul(s.lr, m_hat), add(sqrt_rn(v_hat), s.eps))",
                            "mul(s.lr, div(m_hat, add(sqrt_rn(v_hat), s.eps)))"),
    # the BF16 master rounds to nearest even
    "bf16_truncates": (HEADER, "return static_cast<std::uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);",
                       "return static_cast<std::uint16_t>(u >> 16);"),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_a_planted_mutant_fails(builder, host_run, name):
    path, old, new = MUTANTS[name]
    binary = builder.mutant(name, path, old, new)
    outcomes = outcomes_of(run_program(binary))
    failed = [n for n, why in outcomes.items() if why]
    assert failed, f"mutant {name} passed every check"


# ---------------------------------------------------------------------------------------------------------------
# The switch values

VALUES = ["", "0", "1", "7", "007", "00", "auto", "AUTO", "auto ", " 1", "-1", "+1", "0x4", "1.5", "4G", "on", "yes",
          "2147483647", "2147483648", "1099511627776", "1099511627777", "99999999999999999999"]


def test_python_refuses_exactly_what_the_native_side_refuses(host_run):
    result = run_program(host_run[0], "--values", *VALUES)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert len(lines) == 2 * len(VALUES)
    for line in lines:
        var, rest = line.split(" [", 1)
        value, _, verdict = rest.partition("] ")
        python = sv.refusal(var, value)
        if verdict.startswith("ok "):
            assert python is None, (var, value, python)
        else:
            assert verdict == f"refused {python}", (var, value, verdict, python)


# ---------------------------------------------------------------------------------------------------------------
# The kernel


def _nvcc() -> str | None:
    for candidate in (os.environ.get("NVCC"), shutil.which("nvcc")):
        if candidate and Path(candidate).exists():
            return candidate
    cuda = _cuda_home()
    if cuda and (cuda / "bin/nvcc").exists():
        return str(cuda / "bin/nvcc")
    return None


def test_the_kernel_rounds_every_operation_and_fuses_none(tmp_path):
    nvcc = _nvcc()
    headers = _header_dirs()
    if nvcc is None or headers is None:
        pytest.skip(f"needs nvcc and the fmt headers (nvcc={nvcc}, headers={headers})")
    out = tmp_path / "rs.ptx"
    # surogate-common's CUDA flags for this file (compile_commands.json): -O3 -std=c++20 --expt-relaxed-constexpr
    # --expt-extended-lambda, no --use_fast_math, no -ftz.
    cmd = [nvcc, "-O3", "-std=c++20", "--expt-relaxed-constexpr", "--expt-extended-lambda", "-arch=compute_120a",
           "-DFMT_HEADER_ONLY=1", f"-I{FORK_NATIVE / 'include'}", f"-I{REPO / 'csrc/src'}",
           *[f"-I{d}" for d in headers], "-ptx", str(KERNEL), "-o", str(out)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 and "arch" in result.stderr:
        pytest.skip(f"this nvcc cannot target compute_120a: {result.stderr[-300:]}")
    assert result.returncode == 0, result.stderr[-3000:]
    ptx = out.read_text()
    ops = re.findall(r"\b(fma|mul|add|sub|div|sqrt|rcp|rsqrt)\.([a-z0-9.]*)f32\b", ptx)
    kinds = {f"{op}.{mod}" for op, mod in ops}
    assert {"mul.rn.", "add.rn.", "sub.rn.", "div.rn.", "sqrt.rn."} <= kinds, kinds
    assert not any(op in ("fma", "rcp", "rsqrt") for op, _ in ops), kinds
    assert ".ftz" not in ptx and ".approx" not in ptx and ".full" not in ptx
    # per element: 8 multiplications, 3 additions, 1 subtraction, 3 divisions, 1 square root
    counts = {k: sum(1 for op, mod in ops if f"{op}.{mod}" == k) for k in kinds}
    assert counts["mul.rn."] == 8 * counts["sqrt.rn."] and counts["div.rn."] == 3 * counts["sqrt.rn."]
    assert counts["add.rn."] == 3 * counts["sqrt.rn."] and counts["sub.rn."] == counts["sqrt.rn."]


def test_the_element_function_is_upstreams_loop_body():
    loop = body(REPO / "csrc/src/runtime/optimizers/cpu_adamw.cpp", r"void cpu_adamw_step\(")
    for line in (
        "const float gi = g[i] * grad_scale;",
        "m[i] = beta1 * m[i] + (1.0f - beta1) * gi;",
        "v[i] = beta2 * v[i] + (1.0f - beta2) * gi * gi;",
        "const float m_hat = m[i] / bc1;",
        "const float v_hat = v[i] / bc2;",
        "p[i] = p[i] * wd_factor - lr * m_hat / (std::sqrt(v_hat) + eps);",
        "const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));",
        "const float wd_factor = 1.0f - lr * weight_decay;",
    ):
        assert line in loop, line
    elem = body(HEADER, r"SUROGATE_FORK_T138_HD void adamw_elem\(")
    assert elem == (
        "const float gi = mul(g, s.grad_scale); m = add(mul(s.beta1, m), mul(s.one_minus_beta1, gi)); "
        "v = add(mul(s.beta2, v), mul(mul(s.one_minus_beta2, gi), gi)); const float m_hat = div(m, s.bc1); "
        "const float v_hat = div(v, s.bc2); "
        "p = sub(mul(p, s.wd_factor), div(mul(s.lr, m_hat), add(sqrt_rn(v_hat), s.eps)));"
    )
    sc = body(CORE, r"Scalars scalars\(")
    assert "const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step));" in sc
    assert "const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step));" in sc
    assert "const float wd_factor = 1.0f - lr * weight_decay;" in sc
    # the device operations
    for fn, intrinsic in (("mul", "__fmul_rn"), ("add", "__fadd_rn"), ("sub", "__fsub_rn"), ("div", "__fdiv_rn"),
                          ("sqrt_rn", "__fsqrt_rn")):
        assert intrinsic in body(HEADER, rf"SUROGATE_FORK_T138_HD float {fn}\("), fn


# ---------------------------------------------------------------------------------------------------------------
# Hooks


def test_the_optimizer_hook():
    streaming = body(OPTIMIZER, r"void AdamW8BitOptimizer::step_cpu_streaming\(")
    hook = "if (surogate_fork::cpu_step_pipeline::enabled() && comm.world_size() == 1 && !stream_is_capturing(stream)) {"
    resident = ("surogate_fork::cpu_step_pipeline::step_resident(mImpl->fork_resident, mImpl->cpu_checkpoint, cpu_state, "
                "master_of, grad_of, hyper, surogate_fork::cpu_resident_state::make_cuda_device, stream);")
    start = "surogate_fork::cpu_step_pipeline::start_step( *mImpl->fork_pipeline, mImpl->cpu_checkpoint, cpu_state, master_of, grad_of, hyper);"
    assert streaming.index(hook) < streaming.index(resident) < streaming.index(start)
    assert "// Fork ledger T138" in streaming[streaming.index(hook) : streaming.index(resident)]
    # after the norm and grad_scale (the kernel needs them), on the T122 path only
    assert streaming.index("float grad_scale = token_scale * clip_scale;") < streaming.index(resident)
    assert streaming.count("step_resident(") == 1
    impl = flat(OPTIMIZER)
    member = "surogate_fork::cpu_resident_state::Holder fork_resident;"
    # declared after the pipeline and the state, so it drains and frees first
    assert impl.index("std::unique_ptr<surogate_fork::cpu_step_pipeline::UpdatePipeline> fork_pipeline;") < impl.index(member)


def test_start_step_leaves_resident_slots_out_before_any_lookup():
    start = body(SLOT, r"void start_step\(")
    skip = "if (cpu_resident_state::owns_slot(&checkpoint, name)) continue;"
    assert skip in start
    # before master_of: that would wait on the host for the kernel just enqueued
    assert start.index(skip) < start.index("Tensor& master = master_of(name);")
    resident = body(SLOT, r"void step_resident\(")
    assert "in.loops_qualify = cpu_adamw_simd_supported();" in resident
    assert "in.eight_bit = checkpoint.eight_bit();" in resident


def test_gather_block_orders_its_copy_after_the_kernel():
    gb = body(WM, r"void DslWeightManager::gather_block\(")
    wait = "surogate_fork::cpu_step_pipeline::wait_master_for_copy(entry.master.Data, stream);"
    assert wait in gb and gb.index(wait) < gb.index("if (entry.master_sharded) {")
    copy = body(PIPELINE, r"void wait_master_for_copy\(")
    assert copy.startswith("if (auto st = pending_state(master)) wait_on(*st, master);")
    assert "x->wait_master(" not in copy


def test_every_drain_and_host_wait_reaches_the_external_owner():
    for signature in (r"void wait_master\(", r"void wait_master_but_deferred\(", r"void drain_all\(",
                      r"void drain_all_but_deferred\("):
        assert "if (const ExternalWaits* x = external())" in body(PIPELINE, signature), signature
    # UpdatePipeline::drain (start_step's own drain) does not wait for the device
    assert "external()" not in body(PIPELINE, r"void UpdatePipeline::drain\(")


def test_the_checkpoint_containers_take_the_moments_back():
    it = body(CHECKPOINT, r"void MomentContainer::iterate_tensors\(")
    get_back = "if (mBoundFormat == kFormatVersion) cpu_resident_state::moments_to_host(mData);"
    assert it.index("cpu_step_pipeline::drain_all();") < it.index("if (!mLoading && !save_state_enabled()) return;")
    assert it.index("if (!mLoading && !save_state_enabled()) return;") < it.index(get_back) < it.index("callback(")
    for signature in (r"void CpuAdamWCheckpoint::begin_load\(", r"void CpuAdamWCheckpoint::finish_load\("):
        assert "cpu_resident_state::host_moments_changed();" in body(CHECKPOINT, signature), signature


def test_the_switch_is_read_at_the_streaming_set_up():
    setup = body(STORE, r"void DslGradStore::fork_init_streaming\(")
    call = ("surogate_fork::cpu_resident_state::announce_setup(surogate_fork::cpu_step_pipeline::enabled(), "
            "mConfig.num_shards);")
    # before the one-GPU return, so a wrong value fails on any number of GPUs
    assert setup.index(call) < setup.index("if (mConfig.num_shards != 1) return;")


def test_the_sources_are_built_into_the_library_and_the_gpu_test():
    text = flat(CMAKE)
    assert ('"${SUROGATE_FORK_NATIVE_DIR}/src/cpu_resident_state.cpp" '
            '"${SUROGATE_FORK_NATIVE_DIR}/src/cpu_resident_state.cu")') in text
    assert '"${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-resident-state.cu"' in text


def test_the_gpu_test_runs_the_vector_path_and_the_element_path():
    # The CUDA Device picks the path with vector_path(); the GPU test requires the aligned case to take the vector path
    # (as production does) and the case off by one element to take the element path, and lays the second moment out
    # on a 16-byte boundary (kN + 8 FP32 elements is 12 bytes past one).
    kernel = flat(KERNEL)
    assert "const bool vec = vector_path(p, g, m, v);" in kernel
    gpu = flat(FORK_NATIVE / "tests/test-fork-resident-state.cu")
    assert "REQUIRE(rs::vector_path(device->mapped(p), device->mapped(g), dm, dv) == (offset == 0));" in gpu
    stride = re.search(r"constexpr std::size_t kStride = (.+?) / 4 \* 4;", gpu)
    assert stride and stride.group(1) == "(kN + 8 + 3)" and "float* dv = dev + kStride + offset;" in gpu
    n = int(re.search(r"constexpr std::size_t kN = (\d+);", gpu).group(1))
    assert (n + 8) * 4 % 16 != 0 and (n + 8 + 3) // 4 * 4 * 4 % 16 == 0


def test_the_probes_refuse_to_measure_t138s_memory():
    from surogate._fork import micro_batch_auto, recompute_auto

    class Config:
        cpu_training = True
        lora = False
        recompute = True
        gradient_accumulation_steps = 4

    env = {"SUROGATE_FORK_CPU_RESIDENT_STATE": "auto"}
    assert any("T138" in r for r in recompute_auto.blockers(Config(), env)), recompute_auto.blockers(Config(), env)
    assert any("T138" in r for r in micro_batch_auto.blockers(Config(), env))
    for off in ({}, {"SUROGATE_FORK_CPU_RESIDENT_STATE": "0"}):
        assert not any("T138" in r for r in recompute_auto.blockers(Config(), off))
        assert not any("T138" in r for r in micro_batch_auto.blockers(Config(), off))


def test_the_kernels_finish_before_the_next_forward():
    # performance.md and the card rows rest on this order: update_with_config syncs the whole device after the
    # optimizer (T138's non-blocking stream included) and cpu_training forces graphs off, so the resident kernels never
    # overlap the next forward. Upstream dropping that sync would put them on the forward's SMs: re-estimate then.
    trainer = body(REPO / "csrc/src/binding/py_train.cpp", r"MultiGPUPyTrainer::update_with_config\(")
    call = trainer.index("ctx.Model->update_with_config(")
    assert "CUDA_CHECK(cudaDeviceSynchronize());" in trainer[call:]
    binding = flat(REPO / "csrc/src/binding/binding.cpp")
    assert ".UseCudaGraphs = cpu_training ? false : use_cuda_graphs," in binding

    # The model carries the same barrier: in every step the first forward kernel starts after the last T138 write.
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("t138_overlap_model", FORK_NATIVE / "bench/cpu-step-overlap/model.py")
    model = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = model  # its dataclasses look their module up
    try:
        spec.loader.exec_module(model)
    finally:
        del sys.modules[spec.name]
    rates = model.Rates(tflops=180.0, pcie=45.0, dram=65.0, cpu=65.0, act=0.0)
    for m in (model.QWEN3_8B, model.QWEN3_4B):
        k = model.t138_layers(m)
        assert k > 0
        pol = model.Policy("T138", 0, True, True, 22.0, 0.05, k)
        p = model.build(m, pol, rates, 16384, 1, steps=3)
        model.simulate(p, rates)
        fwd = [t for t in p.tasks if t.tag == "fwd"]
        writes = [t for t in p.tasks if t.lane == "t138_w"]
        assert len(writes) == 3 * k  # one optimizer step after each of the three steps
        for s in range(2):
            first_fwd = fwd[(s + 1) * m.layers]
            assert first_fwd.start >= max(t.end for t in writes[s * k : (s + 1) * k]) - 1e-12
