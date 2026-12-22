"""Start-up note on the BF16 master of the flash 8-bit AdamW (ledger topic T70).

A full fine-tune with `optimizer: adamw_8bit` and `master_dtype` left at the
model dtype keeps a BF16 master, and upstream's kernel stores every update with
round to nearest: a step smaller than half a BF16 ulp is lost. At |w| ~ 0.02 the
ulp is 1.2e-4, so most steps at the learning rates of SFT and RL are lost
(fork/native/tests/host/bf16_sr_store_check.cpp `sim`: 1.2 % / 12.9 % / 25.5 %
of the FP32-master displacement realised at lr 1e-6 / 1e-5 / 2e-5 after 200
steps, a CPU simulation, not a training run).

`SUROGATE_FORK_ADAMW8_SR_MASTER=1` makes the kernel round those stores
stochastically (surogate_fork/bf16_sr_store.cuh). This module only logs: a
warning when the configuration is exposed and the switch is off, a note when the
switch is on but nothing it changes is in use. It reads the switch the way the
native code does (unset, empty or 0 is off, 1 is on, anything else is refused by
the native code at the first optimizer step and here at start-up).
"""

from __future__ import annotations

import os

ENV = "SUROGATE_FORK_ADAMW8_SR_MASTER"
SEED_ENV = "SUROGATE_FORK_ADAMW8_SR_SEED"
LOW_LR = 1e-4  # below this, most BF16 round-to-nearest updates of |w| ~ 0.02 are lost (see the module docstring)

_BF16 = ("bf16", "bfloat16")


def sr_master_enabled() -> bool:
    value = os.environ.get(ENV, "")
    if value in ("", "0"):
        return False
    if value == "1":
        return True
    raise ValueError(f"{ENV} must be 0 or 1, not {value!r}")


def _master_is_bf16(config) -> bool:
    master = (getattr(config, "master_dtype", None) or "").lower()
    if master:
        return master in _BF16
    model_dtype = str(getattr(config, "torch_dtype", "") or "").lower()
    return model_dtype.endswith("bfloat16") or model_dtype in _BF16


def bf16_master_note(config) -> tuple[str, str] | None:
    """(level, message) for the start-up log, or None. `config` is an SFTConfig (or a subclass)."""
    adamw8 = getattr(config, "optimizer", None) == "adamw_8bit"
    lora = bool(getattr(config, "lora", False))
    # cpu_training runs a full fine-tune's optimizer on the CPU; LoRA keeps its adapters' optimizer on the GPU.
    flash_bf16 = adamw8 and not lora and not getattr(config, "cpu_training", False) and _master_is_bf16(config)
    lora_bf16 = adamw8 and lora and (getattr(config, "lora_dtype", None) or "").lower() in _BF16
    enabled = sr_master_enabled()
    if enabled and (flash_bf16 or lora_bf16):
        seed = os.environ.get(SEED_ENV, "") or "0"
        what = "LoRA adapter (lora_dtype bf16)" if lora_bf16 else "master"
        return ("info", f"{ENV}=1: the BF16 {what} of the flash 8-bit AdamW is rounded stochastically (seed {seed}).")
    if enabled:
        return (
            "warning",
            f"{ENV}=1 has no effect here: it changes only a BF16 master of optimizer adamw_8bit on the GPU "
            "(full fine-tune, or LoRA with a BF16 adapter dtype), not adamw, normuon, cpu_training or an FP32 master.",
        )
    lr = getattr(config, "learning_rate", None)
    if flash_bf16 and lr is not None and lr < LOW_LR:
        return (
            "warning",
            f"Full fine-tune with adamw_8bit and a BF16 master at learning_rate {lr:g}: the optimizer stores the "
            "master with round-to-nearest, which drops every update below half a BF16 ulp (|w| ~ 0.02 has an ulp of "
            "1.2e-4). Set master_dtype and gradient_dtype to fp32, or try "
            f"{ENV}=1 (fork, stochastic rounding of the BF16 master, unmeasured on loss curves).",
        )
    return None


def log_bf16_master_note(config, logger) -> None:
    note = bf16_master_note(config)
    if note is not None:
        level, message = note
        getattr(logger, level)(message)
