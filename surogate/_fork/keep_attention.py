"""Ledger topic T117 (keep attention output and LSE for the replay) on the Python side.

``min_row_len`` reads ``SUROGATE_FORK_KEEP_ATTENTION`` as the native side does; T100's planner uses it to keep the
configured split (``micro_batch_auto.blockers``). Under native co-located GRPO the switch is turned off on both
execution paths:

``SUROGATE_FORK_KEEP_ATTENTION`` keeps each layer's attention output and LSE in slots allocated at the first
training forward while ``cudaMemGetInfo`` leaves the margin (max(2 GiB, 6 %)) free, and never frees them while the
executor lives (``fork/native/include/surogate_fork/keep_attention.h``).

- ``serve``: that forward runs inside a training phase, after ``begin_shared_training`` has put the ``SharedServer``
  to sleep and released its KV pages, so the free figure includes the KV, and the next ``publish_shared_adapter``
  must map it again (``engine_->wake()``). Slots of 2.3 GiB (Qwen3-8B, one 8192-token row) to 9.1 GiB (one 32k row)
  would sit in that KV; T94's reserve (max(4 GiB, 12 %)) does not cover them, so the wake could fail and stop the run
  after the first step.
- ``training`` (the resident training model answers rollouts): nothing sleeps, but every ``begin_training``
  (``surogate/grpo/shared_model.py``) calls ``reset_decode_state``, which trims the decode page pool and frees every
  cached page (``DecodePagePool::trim``). The training forward that follows counts that memory as free and keeps
  slots in it down to the margin; the pool grows again lazily in the next rollout phase and then finds only the
  margin left (``DecodeCapacityError`` "Insufficient free VRAM for decode execution workspace", or far fewer
  sessions). T94's ``auto`` sizes the lanes from free memory read before any slot exists, so it would promise lanes
  the slots took.

Nothing on the trainer side knows how many bytes the sleeping server or the trimmed pool needs again, so the switch is
turned off for the run, with one log line, before ``GRPOTrainer`` is built (the native side reads the variable once,
at the first record or restore, which is a training forward later). Turning it off is process-wide; co-located GRPO
owns the process. Not measured on a GPU.

Ledger topic T133 (``SUROGATE_FORK_GDN_KEEP``, the gated delta rule's o, H and VNew kept from the training forward)
sizes its slots by the same ``cudaMemGetInfo`` rule at the first training forward and never frees them either, so the
same function turns it off on both paths, with its own log line.
"""

from __future__ import annotations

import os

ENV = "SUROGATE_FORK_KEEP_ATTENTION"
GDN_KEEP_ENV = "SUROGATE_FORK_GDN_KEEP"  # ledger T133 (fork/native/include/surogate_fork/gdn_keep.h)


def min_row_len(value: str | None) -> int:
    """The native switch's reading (keep_attention.h parse_min_row_len): 0 = off, "auto" = 8192."""
    if value is None:
        return 0
    if value == "auto":
        return 8192
    if not value or not value.isdigit() or not value.isascii():
        return 0
    n = int(value)
    return n if n <= (1 << 40) else 0


_WHY = {
    "serve": "its {slots} would be allocated in the KV memory the sleeping SharedServer released and must map "
             "again at the next publication",
    "training": "its {slots} would be allocated in the decode pages every training phase frees and the next "
                "rollout phase allocates again",
}


def disable_under_sleeping_server(execution: str, logger, env=None) -> bool:
    """Called by grpo_native_colocate before the trainer is built; True when a switch (T117 or T133) was removed.

    Both execution paths turn it off (see the module docstring); the name stays for the hook in native_colocate.py.
    """
    env = os.environ if env is None else env
    why = _WHY.get(execution, _WHY["training"])
    gdn = env.get(GDN_KEEP_ENV)
    removed_gdn = gdn in ("1", "on")  # a wrong value is left for the native side to refuse
    if removed_gdn:
        del env[GDN_KEEP_ENV]
        logger.warning(
            f"[fork T133] {GDN_KEEP_ENV}={gdn} is turned off for native co-located GRPO on the {execution} path: "
            f"{why.format(slots='GDN slots')}"
        )
    value = env.get(ENV)
    if min_row_len(value) <= 0:
        return removed_gdn
    del env[ENV]
    logger.warning(
        f"[fork T117] {ENV}={value} is turned off for native co-located GRPO on the {execution} path: "
        f"{why.format(slots='attention slots')}, which neither the slots' margin nor "
        "SUROGATE_FORK_COLOCATE_CONCURRENCY's reserve accounts for"
    )
    return True
