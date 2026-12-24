"""Start-up check of fork switch values that the native code reads late (ledger T34-T37, T70, T92, T117, T122, T138,
T151, T152).

The native readers of these variables run at the first forward, the first backward or the first optimizer step,
after the model is loaded (for cpu_training after the whole host load; for T70's seed inside the full-step capture).
Some used to accept a value partly: ``SUROGATE_FORK_KEEP_ATTENTION_MARGIN_MIB=4G`` was a 4 MiB margin, and every
value but ``0`` turned the T34-T37 switches on, ``false`` included. The native side now reads them with
``fork/native/include/surogate_fork/switch_value.h``; this module applies the same rules to the same variables when
the configuration is built (``SFTConfig.__post_init__``, so SFT, DPO and GRPO), so a wrong value is refused before
the model is loaded, naming the variable and the values it accepts.

Rules (as switch_value.h):
  flag    unset, empty or ``0`` is off, ``1`` is on, anything else is refused
  count   unset or empty is the default, else decimal digits only (no sign, spaces or suffix) up to a maximum
  uint32  unset or empty is the default, else decimal digits or ``0x`` and hex digits, at most 0xFFFFFFFF
  choice  unset or empty is the default, else one of the listed words
"""

from __future__ import annotations

import os
import re

_DECIMAL = re.compile(r"[0-9]+")
_HEX = re.compile(r"0[xX][0-9a-fA-F]+")

FLAG = "0 or 1 (unset or empty is 0)"
MIB = "a whole number of MiB"
UINT32 = "a uint32 in decimal or 0x hex (no sign, no spaces)"


def _flag(value: str) -> bool:
    return value in ("", "0", "1")


def _count(maximum: int):
    return lambda value: value == "" or (_DECIMAL.fullmatch(value) is not None and int(value) <= maximum)


def _uint32(value: str) -> bool:
    if value == "":
        return True
    if _DECIMAL.fullmatch(value):
        return int(value) <= 0xFFFFFFFF
    return _HEX.fullmatch(value) is not None and int(value, 16) <= 0xFFFFFFFF


def _choice(*words: str):
    return lambda value: value == "" or value in words


def _blocks(value: str) -> bool:
    """T138 (cpu_resident_state.cpp parse_mode): off, auto, or a positive block count up to INT_MAX."""
    if value in ("", "0", "auto"):
        return True
    return _DECIMAL.fullmatch(value) is not None and 0 < int(value) <= 0x7FFFFFFF


# variable -> (accepts(value), accepted values as the native refusal names them)
SWITCHES = {
    # T34-T37 (fp8_frozen_weights.cpp env_on)
    "SUROGATE_FORK_FP8_FROZEN_AMAX": (_flag, FLAG),
    "SUROGATE_FORK_FP8_CACHE_TIERS": (_flag, FLAG),
    "SUROGATE_FORK_QLORA_RESOLVE_SKIP": (_flag, FLAG),
    "SUROGATE_FORK_QLORA_DIRECT_FP8": (_flag, FLAG),
    "SUROGATE_FORK_FP8_CACHE_STRICT": (_flag, FLAG),
    # T70 (bf16_sr_store.cuh)
    "SUROGATE_FORK_ADAMW8_SR_MASTER": (_flag, FLAG),
    "SUROGATE_FORK_ADAMW8_SR_SEED": (_uint32, UINT32),
    # T92 (nonblock_reuse.h parse_mode)
    "SUROGATE_FORK_CPU_NONBLOCK_REUSE": (_choice("1", "0", "gather", "grads"),
                                         "1, 0, gather or grads (unset or empty is 1)"),
    # T117 (keep_attention.h margin_bytes; at most 2^40 MiB, so the shift to bytes cannot wrap)
    "SUROGATE_FORK_KEEP_ATTENTION_MARGIN_MIB": (_count(1 << 40), MIB),
    # T122 (cpu_step_pipeline.cpp parse_enabled)
    "SUROGATE_FORK_CPU_STEP_PIPELINE": (_flag, FLAG),
    # T152 (keep_gemm_fp8.h parse_switch: T130's values)
    "SUROGATE_FORK_KEEP_GEMM_FP8": (_choice("0", "1", "off", "on"), "0, off, 1 or on (unset or empty is off)"),
    # T138 (cpu_resident_state.cpp parse_mode and parse_margin_bytes; the margin at most 2^40 MiB, as T117's)
    "SUROGATE_FORK_CPU_RESIDENT_STATE": (_blocks, "0, auto or a positive block count (unset or empty is 0)"),
    "SUROGATE_FORK_CPU_RESIDENT_STATE_MARGIN_MIB": (_count(1 << 40), MIB),
    # T151 (moe_fp8_dgrad.h parse_mode)
    "SUROGATE_FORK_MOE_FP8_DGRAD": (_choice("0", "1", "release"), "0, 1 or release (unset or empty is 0)"),
}


def refusal(name: str, value: str) -> str | None:
    """The native refusal text for this value, or None when it is accepted (or the variable is not one of these)."""
    entry = SWITCHES.get(name)
    if entry is None:
        return None
    accepts, accepted = entry
    return None if accepts(value) else f"{name}={value} is not accepted: expected {accepted}"


def check_native_switches(env=None) -> None:
    """Raise ValueError naming every set variable whose value the native side would refuse later."""
    env = os.environ if env is None else env
    problems = [p for name in SWITCHES if name in env for p in [refusal(name, env[name])] if p is not None]
    if problems:
        raise ValueError("; ".join(problems))
