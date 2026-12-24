"""Ledger topic T70 (stochastic rounding of the BF16 master in the flash 8-bit AdamW), runnable without a GPU.

Upstream's flash 8-bit AdamW (csrc/src/runtime/optimizers/flash_adamw_8bit.cu) stores the updated parameter with
`p[idx] = T(param)`: round to nearest for a BF16 master, the default master of a full fine-tune with
`optimizer: adamw_8bit`. SUROGATE_FORK_ADAMW8_SR_MASTER=1 (default off) instantiates the kernels with
kSrMaster = true, whose store is surogate_fork::bf16_sr::bf16_bits_stochastic (fork/native/include/surogate_fork/
bf16_sr_store.cuh) with noise keyed on (seed, tensor, optimizer step, element).

What runs here:

1. fork/native/tests/host/bf16_sr_store_check.cpp, the header compiled with the host compiler: the rounding returns
   one of the two neighbours, never moves a BF16 value, has the exact expectation x over the 65536 noise values,
   keeps inf and NaN; the hashed noise is uniform, uncorrelated across steps, elements, tensors and seeds, unbiased
   in the mean; the key does not depend on the ZeRO partition; a resumed run draws what an uninterrupted run draws
   (and a counter-keyed one does not). Skipped without a C++17 compiler.
2. A numpy emulation of the hash and of the rounding, request by request against the header.
3. The realised-displacement simulation of the header (`sim` mode) at five learning rates: round to nearest
   realises a small fraction of the FP32-master displacement at SFT/RL learning rates, stochastic rounding all of
   it in the mean.
4. Source pins: the upstream kernels keep their RN store in the default instantiation, the SR instantiation calls
   the checked header, only BF16 dispatches to it, the optimizer and the LoRA launcher pass the keys, the GPU test
   is built, and the start-up note (surogate/_fork/adamw8_sr_master.py) is hooked into the SFT config.
5. The start-up note's decisions.

The GPU behaviour (the kernel stores exactly what the header computes, graph replays key on the device step) is
unverified here: fork/native/tests/test-fork-adamw8-sr.cu is the RTX 5090 check.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[4]
NATIVE = REPO / "fork/native"
HOST_CHECK = NATIVE / "tests/host/bf16_sr_store_check.cpp"
KERNEL = REPO / "csrc/src/runtime/optimizers/flash_adamw_8bit.cu"
OPTIMIZER = REPO / "csrc/src/runtime/optimizers/adamw_8bit_optimizer.cpp"
SFT_CONFIG = REPO / "surogate/core/config/sft_config.py"
CMAKE = NATIVE / "cmake/fork_native.cmake"

sys.path.insert(0, str(REPO))
from surogate._fork import adamw8_sr_master as note  # noqa: E402

HOST_CHECK_NAMES = [
    "fnv1a_known_answers",
    "mix32_is_a_bijection_on_a_window",
    "sr_returns_one_of_the_two_neighbours",
    "sr_never_moves_a_bf16_value",
    "sr_expectation_over_all_noise_values_is_exactly_x",
    "inf_and_nan_are_kept",
    "noise_is_uniform_in_both_bytes",
    "noise_is_uncorrelated_across_steps_elements_salts_and_seeds",
    "hashed_noise_gives_an_unbiased_mean",
    "element_key_does_not_depend_on_the_partition",
    "resume_draws_what_the_uninterrupted_run_draws",
    "simulation_sr_realises_the_fp32_displacement",
]

M32 = np.uint64(0xFFFFFFFF)


# ============================================================================================ emulation
def mix32(x):
    x = np.asarray(x, dtype=np.uint64) & M32
    x ^= x >> np.uint64(16)
    x = (x * np.uint64(0x7FEB352D)) & M32
    x ^= x >> np.uint64(15)
    x = (x * np.uint64(0x846CA68B)) & M32
    x ^= x >> np.uint64(16)
    return x


def step_word(seed, salt, step):
    return mix32(mix32(mix32(np.uint64(seed) ^ np.uint64(0x9E3779B9)) ^ np.uint64(salt)) ^ np.uint64(step))


def noise16(word, elem):
    elem = np.asarray(elem, dtype=np.uint64)
    word = np.asarray(word, dtype=np.uint64)
    h = mix32((elem & M32) ^ word)
    h = mix32(h ^ (elem >> np.uint64(32)) ^ ((word * np.uint64(0x9E3779B9) + np.uint64(0x7F4A7C15)) & M32))
    return h >> np.uint64(16)


def bf16_sr_bits(x, r16):
    b = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    special = (b & np.uint64(0x7F800000)) == np.uint64(0x7F800000)
    nan_bit = np.where((b & np.uint64(0x007FFFFF)) != 0, np.uint64(0x40), np.uint64(0))
    return np.where(
        special, (b >> np.uint64(16)) | nan_bit, (b + (np.asarray(r16, np.uint64) & np.uint64(0xFFFF))) >> np.uint64(16)
    )


def fnv1a(name):
    h = 0x811C9DC5
    for byte in name.encode():
        h = ((h ^ byte) * 0x01000193) & 0xFFFFFFFF
    return h


# ===================================================================================== host program
def _compiler():
    for name in (os.environ.get("CXX"), "c++", "g++", "clang++"):
        if name and shutil.which(name):
            return shutil.which(name)
    return None


@pytest.fixture(scope="module")
def host_binary(tmp_path_factory):
    compiler = _compiler()
    if compiler is None:
        pytest.skip("the T70 host checks need a C++17 compiler (CXX, c++, g++ or clang++)")
    out = tmp_path_factory.mktemp("adamw8_sr") / "bf16_sr_store_check"
    flags = ["-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-I", str(NATIVE / "include")]
    result = subprocess.run([compiler, *flags, str(HOST_CHECK), "-o", str(out)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-4000:]
    return out


@pytest.fixture(scope="module")
def host_checks(host_binary):
    result = subprocess.run([str(host_binary)], capture_output=True, text=True, timeout=240)
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    return {line.split()[1].rstrip(":"): line for line in lines}, result.returncode


def test_the_host_program_runs_exactly_the_listed_checks(host_checks):
    checks, _ = host_checks
    assert list(checks) == HOST_CHECK_NAMES


@pytest.mark.parametrize("name", HOST_CHECK_NAMES)
def test_host_check(host_checks, name):
    checks, _ = host_checks
    assert checks[name].startswith("ok "), checks[name]


def _c_float(x):
    """A float as strtof reads it."""
    if np.isnan(x):
        return "nan"
    if np.isinf(x):
        return "inf" if x > 0 else "-inf"
    return float(x).hex()


def test_the_header_computes_what_the_emulation_computes(host_binary, tmp_path):
    rng = np.random.default_rng(70)
    rows = rng.integers(0, 2**32, (2000, 3), dtype=np.uint64)
    elems = np.concatenate([rng.integers(0, 2**40, 1000, dtype=np.uint64), np.arange(1000, dtype=np.uint64)])
    xs = np.concatenate(
        [rng.normal(0, 0.02, 1500), rng.normal(0, 1, 500) * 2.0 ** rng.integers(-120, 120, 500)]
    ).astype(np.float32)
    xs = np.concatenate([xs, np.array([np.inf, -np.inf, np.nan, 0.0, -0.0, 3.4e38], dtype=np.float32)])
    rs = rng.integers(0, 2**16, xs.size)
    names = ["", "model.embed_tokens.weight", "lm_head.weight", "model.layers.31.mlp.down_proj.weight"]
    lines = [f"noise {s} {a} {t} {e}" for (s, a, t), e in zip(rows, elems)]
    lines += [f"sr {_c_float(x)} {r}" for x, r in zip(xs, rs)]
    lines += [f"salt {n}" for n in names if n]
    requests = tmp_path / "requests.txt"
    requests.write_text("\n".join(lines) + "\n")
    result = subprocess.run([str(host_binary), "dump", str(requests)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    got = [int(v) for v in result.stdout.split()]
    want = [int(noise16(step_word(s, a, t), e)) for (s, a, t), e in zip(rows, elems)]
    want += [int(v) for v in bf16_sr_bits(xs, rs)]
    want += [fnv1a(n) for n in names if n]
    assert got == want


def test_simulation_at_five_learning_rates(host_binary):
    result = subprocess.run(
        [str(host_binary), "sim", "100000", "200", "1e-6", "1e-5", "2e-5", "1e-4", "1e-3"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    rows = {}
    for line in result.stdout.split("\n"):
        if line.strip():
            f = line.split()
            rows[float(f[1])] = {f[i]: float(f[i + 1]) for i in range(2, len(f), 2)}
    assert sorted(rows) == [1e-6, 1e-5, 2e-5, 1e-4, 1e-3]
    for lr, r in rows.items():
        assert 0.97 < r["sr"] < 1.03, (lr, r)  # unbiased: the mean displacement is the FP32 master's
    assert rows[1e-6]["rn"] < 0.05 and rows[1e-5]["rn"] < 0.2 and rows[2e-5]["rn"] < 0.35  # the RN stall
    assert rows[1e-3]["error_rn"] < 0.1  # at large steps RN is fine
    for lr in rows:  # SR trades the stall for noise: always closer to the FP32 master than RN here
        assert rows[lr]["error_sr"] < rows[lr]["error_rn"], (lr, rows[lr])


# ======================================================================================== source pins
def _text(path):
    return path.read_text()


def test_the_default_instantiations_keep_upstreams_store():
    src = _text(KERNEL)
    assert src.count("template <typename T, bool kSrMaster = false>") == 2
    # both stores of upstream's instantiations, each the else branch of the fork's `if constexpr (kSrMaster)`
    assert len(re.findall(r"\} else \{\n\s+p\[idx\] = T\(param\);\n", src)) == 2
    assert src.count("p[idx] = T(param);") == 2
    assert src.count("if constexpr (kSrMaster)") == 4  # two words, two stores
    # the RN launches are upstream's, untouched
    assert "kFlashAdamW8bitKernel<T><<<grid_size, FLASH_BLOCK_THREADS, 0, stream>>>(p," in src
    assert "kFlashAdamW8bitMultiTensorKernel<T><<<grid_size, FLASH_BLOCK_THREADS, 0, stream>>>(params," in src
    # the SR kernel's launch bounds only change the kSrMaster instantiation
    assert (
        "__launch_bounds__(FLASH_BLOCK_THREADS, kSrMaster ? 4 : 3) __global__\n    void kFlashAdamW8bitKernel(" in src
    )


def test_the_sr_instantiation_runs_the_checked_header():
    src = _text(KERNEL)
    assert '#include "surogate_fork/adamw8_sr_master.h"' in src
    assert "surogate_fork::bf16_sr::step_word(sr_key.seed, sr_key.salt, step_val)" in src
    assert (
        "bf16_bits_stochastic(\n                        param, surogate_fork::bf16_sr::noise16(sr_word, sr_key.elem_base + idx))"
        in src
    )
    assert "surogate_fork::bf16_sr::tensor_salt(sr_key.salt, tensor_idx), step_val)" in src
    assert "param, surogate_fork::bf16_sr::noise16(sr_word, static_cast<uint64_t>(idx))" in src
    # step_val is opt_step[0] under graphs (read before the word), the host step otherwise
    assert src.index("step_val = opt_step[0];") < src.index("sr_word = surogate_fork::bf16_sr::step_word(sr_key.seed")


def test_only_bf16_dispatches_to_the_sr_instantiation():
    src = _text(KERNEL)
    assert src.count("if constexpr (std::is_same_v<T, nv_bfloat16>) {  // fork ledger T70") == 2
    assert src.count("<T, true><<<") == 2
    tail = src[src.index("void flash_adamw_update_8bit_multi_tensor(nv_bfloat16** params") :]
    assert "surogate_fork::bf16_sr::lora_key());  // fork ledger T70" in tail[: tail.index("\n}\n")]
    assert "void update_bf16(" in src and "void update_bf16_multi_tensor(" in src


def test_the_optimizer_passes_the_partition_independent_key():
    src = _text(OPTIMIZER)
    assert '#include "surogate_fork/adamw8_sr_master.h"  // fork ledger T70' in src
    assert (
        "surogate_fork::bf16_sr::master_key(\n"
        "                slot.name, slot.wm_sharded ? static_cast<uint64_t>(model.mShardIdx) * n : slot.elem_offset);"
    ) in src
    assert "surogate_fork::bf16_sr::update_bf16(val.template get<nv_bfloat16>()," in src
    assert "sr_key.get());" in src
    # the FP32 master path is upstream's
    assert "flash_adamw_update_8bit(val.template get<float>()," in src


def test_the_gpu_test_is_built():
    assert '"${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-adamw8-sr.cu"' in _text(CMAKE)


def test_the_start_up_note_is_hooked_into_the_sft_config():
    src = _text(SFT_CONFIG)
    assert "from surogate._fork.adamw8_sr_master import log_bf16_master_note  # fork ledger T70" in src
    assert "log_bf16_master_note(self, logger)" in src


def test_the_documented_switches_are_the_built_ones():
    header = _text(NATIVE / "include/surogate_fork/bf16_sr_store.cuh")
    assert 'std::getenv("SUROGATE_FORK_ADAMW8_SR_MASTER")' in header
    assert 'std::getenv("SUROGATE_FORK_ADAMW8_SR_SEED")' in header
    assert note.ENV == "SUROGATE_FORK_ADAMW8_SR_MASTER" and note.SEED_ENV == "SUROGATE_FORK_ADAMW8_SR_SEED"
    for doc in ("fork/patches/ledger.toml", "fork/docs/performance.md", "fork/docs/sync.md"):
        text = (REPO / doc).read_text()
        assert "SUROGATE_FORK_ADAMW8_SR_MASTER" in text, doc


# ===================================================================================== start-up note
def _config(**kw):
    base = dict(
        optimizer="adamw_8bit",
        lora=False,
        cpu_training=False,
        master_dtype=None,
        torch_dtype="torch.bfloat16",
        learning_rate=1e-5,
        lora_dtype="fp32",
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_note_warns_for_a_low_lr_bf16_full_fine_tune(monkeypatch):
    monkeypatch.delenv(note.ENV, raising=False)
    level, message = note.bf16_master_note(_config())
    assert level == "warning" and note.ENV in message
    assert note.bf16_master_note(_config(master_dtype="bf16"))[0] == "warning"


@pytest.mark.parametrize(
    "kw",
    [
        dict(learning_rate=2e-4),
        dict(master_dtype="fp32"),
        dict(torch_dtype="torch.float32"),
        dict(lora=True),
        dict(optimizer="adamw"),
        dict(cpu_training=True),
    ],
)
def test_note_is_silent_where_nothing_is_lost(monkeypatch, kw):
    monkeypatch.delenv(note.ENV, raising=False)
    assert note.bf16_master_note(_config(**kw)) is None


def test_note_with_the_switch_on(monkeypatch):
    monkeypatch.setenv(note.ENV, "1")
    assert note.bf16_master_note(_config())[0] == "info"
    assert note.bf16_master_note(_config(lora=True, lora_dtype="bf16"))[0] == "info"
    assert note.bf16_master_note(_config(master_dtype="fp32"))[0] == "warning"  # nothing to round
    assert note.bf16_master_note(_config(optimizer="adamw"))[0] == "warning"
    monkeypatch.setenv(note.ENV, "yes")
    with pytest.raises(ValueError):
        note.bf16_master_note(_config())


class RecordingLogger:
    def __init__(self):
        self.lines = []

    def info(self, message):
        self.lines.append(("info", message))

    def warning(self, message):
        self.lines.append(("warning", message))


def test_the_start_up_note_reaches_the_logger(monkeypatch):
    """log_bf16_master_note as SFTConfig calls it: one line at the note's level, nothing when there is no note."""
    monkeypatch.delenv(note.ENV, raising=False)
    logger = RecordingLogger()
    note.log_bf16_master_note(_config(), logger)
    assert logger.lines == [note.bf16_master_note(_config())] and logger.lines[0][0] == "warning"
    note.log_bf16_master_note(_config(learning_rate=2e-4), logger)
    assert len(logger.lines) == 1
    monkeypatch.setenv(note.ENV, "1")
    note.log_bf16_master_note(_config(), logger)
    assert logger.lines[1][0] == "info"
