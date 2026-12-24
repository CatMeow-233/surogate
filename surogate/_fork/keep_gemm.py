"""Ledger topic T130 (keep the qkv, attention-output and gate/up projection outputs for the replay), Python side.

``enabled`` reads ``SUROGATE_FORK_KEEP_GEMM`` for the values the native side accepts (keep_gemm.h parse_switch;
any other value is left for the native side to refuse at the first forward). ``applies`` mirrors the run-level
conditions (keep_gemm.h RunFacts) that the configuration shows: T100's planner keeps the configured split only when
T130 can take memory (``micro_batch_auto.blockers``).

Under native co-located GRPO the switch is turned off on both execution paths, for T117's reasons
(``keep_attention.disable_under_sleeping_server``): before the first training forward, ``fork_keep_gemm_prepare``
plans the kept outputs from ``cudaMemGetInfo`` free memory minus the margin (max(2 GiB, 6 %)) and allocates every
planned slot with ``cudaMalloc``; the slots live as long as the executor. T130 has no row length floor, so the slots
would take whatever that free figure counts down to the margin.

- ``serve``: that forward runs after ``begin_shared_training`` has put the ``SharedServer`` to sleep and released its
  KV pages, so the free figure includes the KV, and the next ``publish_shared_adapter`` must map it again
  (``engine_->wake()``). T94's reserve (max(4 GiB, 12 %)) does not cover the slots, so the wake could fail and stop
  the run after the first step.
- ``training`` (the resident training model answers rollouts): every ``begin_training`` calls
  ``reset_decode_state``, which trims the decode page pool (``DecodePagePool::trim``), so the free figure includes
  the decode pages the next rollout phase allocates again; the pool then finds only the margin left
  (``DecodeCapacityError``, or far fewer sessions).

The variable is removed, with one log line, before ``GRPOTrainer`` is built (the native side reads it once, at the
first prepare or matmul record, which is later). Turning it off is process-wide; co-located GRPO owns the process.
Not measured on a GPU.
"""

from __future__ import annotations

import os

ENV = "SUROGATE_FORK_KEEP_GEMM"
# Ledger T152 (keep_gemm_fp8.h): lets T130 keep under the fp8_hybrid recipe; needs ENV, never NVFP4.
ENV_FP8 = "SUROGATE_FORK_KEEP_GEMM_FP8"


def enabled(value: str | None) -> bool:
    """keep_gemm.h parse_switch for its accepted values: "1" or "on" is on; unset, "", "0", "off" are off."""
    return value in ("1", "on")


def applies(config, env=None) -> bool:
    """The switch is on and the run conditions the configuration shows let T130 keep slots (keep_gemm.h RunFacts).

    LoRA (no full fine-tune), recompute on, a BF16 forward recipe (not nvfp4; FP8 delayed scaling only comes with
    fp8_hybrid), or fp8_hybrid with SUROGATE_FORK_KEEP_GEMM_FP8 on (ledger T152, keep_gemm_fp8.h lifts), and no weight
    manager from offload_master or shard_weights (dsl_model.cpp builds one for either unless the weights are
    quantized). A weight manager built for a master dtype other than the model's is not
    visible here, so such a run still counts as one T130 applies to.
    """
    env = os.environ if env is None else env
    if not enabled(env.get(ENV)):
        return False
    if not getattr(config, "lora", False) or getattr(config, "recompute", True) is False:
        return False
    recipe = (getattr(config, "recipe", None) or "bf16").replace("-", "_")
    if recipe != "bf16" and not (recipe == "fp8_hybrid" and enabled(env.get(ENV_FP8))):
        return False
    quantized = any(getattr(config, k, False) for k in ("qlora_fp4", "qlora_fp8", "qlora_bnb"))
    if not quantized and (getattr(config, "offload_master", False) or getattr(config, "shard_weights", False)):
        return False
    return True


_WHY = {
    "serve": "its projection slots would be allocated in the KV memory the sleeping SharedServer released and must map "
             "again at the next publication",
    "training": "its projection slots would be allocated in the decode pages every training phase frees and the next "
                "rollout phase allocates again",
}


def turn_off_under_sleeping_server(execution: str, logger, env=None) -> bool:
    """Called by grpo_native_colocate before the trainer is built; True when the switch was removed.

    Both execution paths turn it off (see the module docstring); the name stays for the hook in native_colocate.py.
    """
    env = os.environ if env is None else env
    value = env.get(ENV)
    if not enabled(value):
        return False
    del env[ENV]
    why = _WHY.get(execution, _WHY["training"])
    logger.warning(
        f"[fork T130] {ENV}={value} is turned off for native co-located GRPO on the {execution} path: {why}, which "
        "neither the slots' margin nor SUROGATE_FORK_COLOCATE_CONCURRENCY's reserve accounts for"
    )
    return True
