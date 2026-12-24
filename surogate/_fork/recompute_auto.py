"""``recompute: auto`` for the native SFT trainer (ledger topic T93, train-native #6).

Upstream's recompute is binary. ``recompute: true`` (the default) replays every block's forward in the backward;
``recompute: false`` keeps the activations, which the roadmap prices at 27% (0.6B) to 31% (8B) of the MACs per token
and which fits on a 32 GB card for 4B models (train-native.md #6). Whether it fits depends on everything else the run
holds, so the choice is left to the user. ``recompute: auto`` makes it from a measurement:

1. ``SFTConfig`` reads ``auto`` as ``true`` (``take_auto``), so every decision the config makes from ``recompute``
   (QLoRA, the LoRA ``lmhead_chunks`` carve-out, saved-tensor offload, dispatch-PP) is the one it makes for ``true``.
   ``plan_recompute`` runs where ``SurogateTrainerWrapper`` is built: single-node ``surogate sft`` and the debug tools
   that build it (``surogate/debug/diff.py``, ``surogate/debug/gradients.py``), which therefore probe as well. GRPO,
   DPO and the multi-node Ray path (``distributed:`` set; ``RayDistributedTrainer`` builds its own trainers) never call
   it, so there ``auto`` stays ``true`` and the only line printed is the config's ``read as recompute=true``.
2. Before the trainer is built, ``plan_recompute`` builds a disposable trainer with the same options except
   ``recompute=false``, initialises its weights at random (``init_weights``; no import), and runs
   ``SUROGATE_FORK_RECOMPUTE_AUTO_PROBE_STEPS`` (default 2) full training steps on constant tokens with the run's
   optimizer, so the arenas, the saved activations, the lazily built caches, the CUDA graphs and the optimizer state
   all exist. It then reads the free memory of every GPU (``get_gpu_info``), deletes the probe and picks
   ``recompute=false`` when the smallest free figure is at least the margin, ``true`` otherwise.
3. The margin is ``SUROGATE_FORK_RECOMPUTE_AUTO_MARGIN_MIB`` if set, else max(2 GiB, 6% of the card); on a 32 GB
   card the 2 GiB floor applies. It is left for what the probe steps do not show: allocator growth on later batches
   (more documents per row, other shapes), evaluation, checkpoint staging, other processes on the card. It is a guess,
   not a measurement; the 5090 check in fork/docs/performance.md measures what the real run uses after the probe.
4. Any failure of the probe (out of memory, an exception from a model the random initialisation or the constant batch
   does not suit) chooses ``true`` and prints the exception. So do the settings the probe does not cover: dispatch-PP,
   distillation, QLoRA or pre-quantized weights (the config already forced ``true``), saved-tensor or residual offload
   (they require recompute), ``sequence_chunks`` > 1 or ``long_context`` (other memory regimes), vision training, and
   a LoRA run under the fp8-hybrid recipe with ``fp8_weight_cache: auto``: the executor decides that cache once, at
   the first step, from the free memory then (``fp8_weight_caches_fit``: copies + max(2 GiB, 10% of the card)), so
   recompute=false can switch off a cache that recompute=true would keep, and the probe's free figure cannot tell
   whether that is a gain. Setting ``fp8_weight_cache`` to ``on`` or ``off`` (or SUROGATE_ENABLE_FP8_WEIGHT_CACHE)
   makes the cache the same in both and lets ``auto`` probe (with ``off``, the evaluation graphs keep to it too once
   the probe has run: ``hold_fp8_cache_decision``). Likewise ``cpu_training`` with
   ``SUROGATE_FORK_CPU_GRAD_RESIDENT`` set (ledger T121): its accumulators take the free memory down to their own
   margin at the probe's first step with GA > 1, so the probe would measure that margin. And
   ``SUROGATE_FORK_GDN_KEEP`` with ``SUROGATE_GDN_VARLEN=1`` and LoRA (ledger T133): its GDN slots are on with
   recompute=false too and take the free memory down to their own margin (the same default as this one) at the
   probe's first training forward, so the probe would measure that margin.

The decision is printed (``[recompute: auto] ...``) with the numbers it used. ``true`` and ``false`` are untouched:
``plan_recompute`` returns at once unless the config said ``auto``.

Results: when ``auto`` picks ``true`` the run is the ``recompute: true`` run. When it picks ``false`` the run is a
``recompute: false`` run with the config decisions of ``true`` (a LoRA run keeps the ``lmhead_chunks`` carve-out of
LoRA+recompute), so compare it with ``recompute: true`` at the same ``lmhead_chunks``. Upstream's runtime contract
says the two give the same gradients (runtime_options.h: false "guarantees bit-exact gradients", FFT recompute
"recomputes bit-exactly"); that is upstream's claim, unverified here. The probe costs one extra trainer construction
and the probe steps before training starts; the weights are still imported only once, by the real trainer.
"""

from __future__ import annotations

import gc
import os
import time
from dataclasses import dataclass

GIB = 1 << 30
MIB = 1 << 20
ENV_MARGIN = "SUROGATE_FORK_RECOMPUTE_AUTO_MARGIN_MIB"
ENV_STEPS = "SUROGATE_FORK_RECOMPUTE_AUTO_PROBE_STEPS"
DEFAULT_STEPS = 2
MIN_MARGIN = 2 * GIB
MARGIN_FRACTION = 0.06
PREFIX = "[recompute: auto]"


def take_auto(config, raw):
    """SFTConfig hook: ``auto`` (any case) marks the config and reads as ``True``; anything else is returned as is."""
    auto = isinstance(raw, str) and raw.strip().lower() == "auto"
    config.fork_recompute_auto = auto
    if auto:
        from surogate.utils.logger import get_logger

        get_logger().info(f"{PREFIX} read as recompute=true; only single-node surogate sft (and the debug tools that "
                          f"build its trainer) measures and may turn it off; GRPO, DPO and distributed runs keep true")
    return True if auto else raw


def margin_bytes(total: int, env: str | None = None) -> int:
    """The free memory the probe must leave: the env value in MiB, else max(2 GiB, 6% of the card)."""
    if env is not None and env.strip() != "":
        value = int(env)
        if value < 0:
            raise ValueError(f"{ENV_MARGIN} must be a non-negative number of MiB, got {env!r}")
        return value * MIB
    return max(MIN_MARGIN, int(total * MARGIN_FRACTION))


def probe_steps(env: str | None = None) -> int:
    if env is None or env.strip() == "":
        return DEFAULT_STEPS
    value = int(env)
    if value < 1:
        raise ValueError(f"{ENV_STEPS} must be at least 1, got {env!r}")
    return value


def blockers(config, env: dict | None = None) -> list[str]:
    """Settings under which ``auto`` keeps ``true`` without probing (see the module docstring)."""
    env = os.environ if env is None else env
    reasons = []
    if getattr(config, "parallelism", None) == "dispatch_pp":
        reasons.append("parallelism: dispatch_pp")
    if getattr(config, "distillation", None) is not None:
        reasons.append("distillation")
    quant = (getattr(getattr(config, "model_info", None), "quant_info", None) or {}).get("quant_method", "")
    if (getattr(config, "qlora_bnb", False) or getattr(config, "qlora_fp8", False) or
            getattr(config, "qlora_fp4", False) or str(quant).startswith("prequant_")):
        reasons.append("QLoRA or pre-quantized weights (recompute is required)")
    if getattr(config, "offload_saved_tensors", False):
        reasons.append("offload_saved_tensors (requires recompute)")
    if getattr(config, "offload_residual", False):
        reasons.append("offload_residual")
    if int(getattr(config, "sequence_chunks", 1) or 1) > 1:
        reasons.append("sequence_chunks > 1")
    if getattr(config, "long_context", False):
        reasons.append("long_context")
    if getattr(config, "train_vision", False):
        reasons.append("train_vision")
    recipe = str(getattr(config, "recipe", None) or "").replace("-", "_").lower()
    cache = str(getattr(config, "fp8_weight_cache", None) or "auto").lower()
    if (recipe == "fp8_hybrid" and getattr(config, "lora", False) and cache == "auto" and
            env.get("SUROGATE_ENABLE_FP8_WEIGHT_CACHE") is None):
        reasons.append("fp8_hybrid LoRA with fp8_weight_cache: auto (recompute=false could switch the FP8 weight "
                       "cache off; set fp8_weight_cache to on or off to probe)")
    # Fork ledger T121: its device accumulators take the free memory but SUROGATE_FORK_CPU_GRAD_RESIDENT_MARGIN_MIB at
    # the first step with GA > 1, the probe's included, so the probe would measure T121's margin, not recompute=false.
    resident = env.get("SUROGATE_FORK_CPU_GRAD_RESIDENT", "").strip()
    if getattr(config, "cpu_training", False) and resident not in ("", "0"):
        reasons.append("cpu_training with SUROGATE_FORK_CPU_GRAD_RESIDENT (T121 sizes its device accumulators from "
                       "the free memory the probe would measure)")
    # Fork ledger T138: its device moments take the free memory down to their own margin at the first pipelined
    # optimizer step, the probe's included, so the probe would measure that margin.
    if getattr(config, "cpu_training", False) and env.get("SUROGATE_FORK_CPU_RESIDENT_STATE", "") not in ("", "0"):
        reasons.append("cpu_training with SUROGATE_FORK_CPU_RESIDENT_STATE (T138 sizes its device AdamW moments from "
                       "the free memory the probe would measure)")
    # Fork ledger T133: its GDN slots (on with recompute=false, o left out) take free memory down to their own margin
    # at the probe's first training forward; the switch is read once per process, so the probe cannot drop it.
    if (env.get("SUROGATE_FORK_GDN_KEEP", "") in ("1", "on") and env.get("SUROGATE_GDN_VARLEN", "") == "1"
            and getattr(config, "lora", False)):
        reasons.append("SUROGATE_FORK_GDN_KEEP with SUROGATE_GDN_VARLEN=1 and LoRA (T133 keeps the gated delta "
                       "rule's H and VNew down to its margin at the first training forward, so the probe would measure "
                       "that margin)")
    return reasons


@dataclass(frozen=True)
class Decision:
    recompute: bool
    reason: str


def decide(free: list[int], total: int, margin: int) -> Decision:
    """``false`` when every GPU kept at least ``margin`` bytes free after the probe steps."""
    if not free:
        return Decision(True, "no GPU reported its free memory")
    low = min(free)
    gpu = free.index(low)
    numbers = f"min free {low / GIB:.2f} GiB (GPU {gpu}) of {total / GIB:.2f} GiB, margin {margin / GIB:.2f} GiB"
    if low >= margin:
        return Decision(False, f"recompute=false fits: {numbers}")
    return Decision(True, f"recompute=false leaves too little: {numbers}")


def _probe_trainer(surogate, config, options):
    from surogate.utils.tensor import to_surogate_dtype

    dtype = to_surogate_dtype(config.torch_dtype)
    if getattr(config, "from_scratch", False):
        pretrained = surogate.PretrainedConfig.from_name(config.model_info.model_name, dtype)
    else:
        pretrained = surogate.PretrainedConfig.from_pretrained(config.model_dir, dtype)
    kwargs = dict(ngpu=config.gpus, config=pretrained, options=options,
                  batch_size=config.per_device_train_batch_size, seq_len=config.trainer_seq_len,
                  grad_accum=config.gradient_accumulation_steps, memcpy_all_gather=config.memcpy_all_gather,
                  memcpy_send_recv=config.memcpy_send_recv)
    if getattr(config, "lora", False):
        kwargs.update(lora_config=config.lora_config, qlora_config=config.qlora_config)
    return surogate.SurogateTrainer(**kwargs)


def _probe_batch(config):
    import numpy as np

    rows = config.gpus * config.per_device_train_batch_size * config.gradient_accumulation_steps
    seq = config.sequence_len
    tokens = np.zeros((rows, seq), dtype=np.int32)
    targets = np.ones((rows, seq), dtype=np.int32)  # every position supervised: the whole LM head runs
    positions = np.tile(np.arange(seq, dtype=np.int32), (rows, 1))
    return tokens, targets, positions


def _optimizer_config(surogate, config):
    lr = float(config.learning_rate or 0.0)
    return surogate.OptimizerConfig(
        optimizer=config.optimizer, learning_rate=lr, weight_decay=config.weight_decay,
        grad_clip=config.max_grad_norm, adamw_beta1=config.adamw_beta1, adamw_beta2=config.adamw_beta2,
        adamw_epsilon=config.adamw_epsilon, normuon_momentum=config.normuon_momentum,
        normuon_beta2=config.normuon_beta2, normuon_lr=lr, normuon_cautious_wd=config.normuon_cautious_wd)


def measure(surogate, config, steps: int) -> tuple[list[int], int]:
    """Build the probe with recompute=false, run ``steps`` training steps, return (free per GPU, total)."""
    options = config.runtime_config
    previous = options.recompute
    options.recompute = "false"
    probe = None
    try:
        probe = _probe_trainer(surogate, config, options)
        probe.init_weights()
        tokens, targets, positions = _probe_batch(config)
        opt = _optimizer_config(surogate, config)
        for step in range(steps):
            probe.train_step_graphed(tokens, targets, positions, opt, step + 1)
        infos = probe.get_gpu_info()
        return [int(i.mem_free) for i in infos], max((int(i.mem_total) for i in infos), default=0)
    finally:
        options.recompute = previous
        del probe
        gc.collect()


ENV_CACHE_STRICT = "SUROGATE_FORK_FP8_CACHE_STRICT"


def hold_fp8_cache_decision() -> None:
    """Called before the first probe of T93 or T100: from here on the executor's own graph captures build no FP8
    images that fp8_weight_cache decided against (ledger T35, ``captures_follow_decision``). Upstream's first
    evaluation capture builds all of them (3.1-6.5 GiB on Qwen3-8B), and the probes only train, so the margin they
    leave does not cover it. The evaluation then quantizes on the fly, as the training capture does. A value the
    user set stays."""
    os.environ.setdefault(ENV_CACHE_STRICT, "1")


def plan_recompute(config, logger, surogate=None) -> Decision | None:
    """Trainer hook: resolve ``recompute: auto`` before the trainer is built. None unless the config said auto."""
    if not getattr(config, "fork_recompute_auto", False):
        return None
    if surogate is None:
        from surogate import _surogate as surogate
    reasons = blockers(config)
    if reasons:
        decision = Decision(True, "not probed: " + ", ".join(reasons))
    else:
        steps = probe_steps(os.environ.get(ENV_STEPS))
        hold_fp8_cache_decision()
        started = time.monotonic()
        try:
            free, total = measure(surogate, config, steps)
        except Exception as error:  # noqa: BLE001 - any probe failure falls back to recompute=true
            decision = Decision(True, f"probe failed ({type(error).__name__}: {error})")
        else:
            decision = decide(free, total, margin_bytes(total, os.environ.get(ENV_MARGIN)))
            decision = Decision(decision.recompute,
                                f"{decision.reason}; {steps} probe step(s) in {time.monotonic() - started:.1f} s")
    config.recompute = decision.recompute
    config.runtime_config.recompute = "true" if decision.recompute else "false"
    logger.info(f"{PREFIX} recompute={'true' if decision.recompute else 'false'}: {decision.reason}")
    return decision
