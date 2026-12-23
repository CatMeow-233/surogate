"""Stop issuing surplus rollout groups once the batch is covered (ledger topic T105, python-rl R6 second half).

``Scheduler._fill_inflight_requests`` keeps ``max_inflight_rollouts`` rollouts in flight. Whenever a rollout
finishes, ``_schedule_next_request`` starts a new group, even when the groups already running and the rollouts
already accepted cover the batch. With ``prefetch_batches`` off (native co-located GRPO, ``max_async_level`` 0) every
group still running when the batch is full is cancelled (``cancel_inflight_rollouts``): its prefill and decoding
were done for nothing, and in the tail of the rollout phase they share decode rounds with the originals. The roadmap
puts this at 7.7-11.9% of the rollout phase on Qwen3-0.6B and 3-4% on 8B (python-rl.md R6, a simulation, not a
measurement).

``SUROGATE_FORK_GRPO_STOP_SURPLUS=1`` (read when the Scheduler is built; unset or ``0`` keeps upstream) starts a new
group only while

    rollouts_per_example * (groups running + groups waiting for deferred scoring) + rollouts accepted < batch_size

so a group that is dropped (failed rollouts, a raised rollout, a failed group score) or whose rollouts the buffer
does not accept frees room for exactly one replacement, at the moment it is lost. A failed rollout inside a group is
re-scheduled inside that group, as upstream does; that is not a new group and is never held back.

It acts only where it cannot starve a batch of replacements it needs in advance, and stays inert, saying why, when:
- ``prefetch_batches`` is on (surplus then crosses into the next batch instead of being cancelled);
- the batch is counted in tokens (``token_batch_size``), where the number of groups a batch needs is not known;
- a filter that drops whole groups is on: ``buffer.online_difficulty_filtering``, ``buffer.flat_group_filtering``,
  or ``SUROGATE_GRPO_SAMPLE_EXCLUDE=1`` (ledger T75). Their replacements would then only start after the loss,
  in the tail.

Results: the batch is then made of the groups started for it; upstream's batch is the first groups to finish,
which can include a surplus group that overtook a slow original (a bias towards short completions), and the
cancelled surplus consumed buffer draws (and examples, with ``sample_without_replacement``). Batches, buffer state
and so training results differ, hence off by default.
"""

from __future__ import annotations

import os

ENV = "SUROGATE_FORK_GRPO_STOP_SURPLUS"


def stop_surplus_requested() -> bool:
    value = (os.environ.get(ENV) or "0").strip() or "0"
    if value not in ("0", "1"):
        raise ValueError(f"{ENV} must be 0 or 1, not {value!r}")
    return value == "1"


def refusal(config, prefetch_batches: bool) -> str | None:
    """Why the gate must stay inert for this run, or None."""
    if prefetch_batches:
        return "prefetch_batches is on (max_async_level > 0): surplus rollouts are kept for the next batch"
    if getattr(config, "token_batch_size", None) is not None:
        return "token_batch_size is set: the number of groups a batch needs is unknown"
    buffer = getattr(config, "buffer", None)
    for name in ("online_difficulty_filtering", "flat_group_filtering"):
        if getattr(buffer, name, False):
            return f"buffer.{name} is on: dropped groups need replacements in advance"
    if (os.environ.get("SUROGATE_GRPO_SAMPLE_EXCLUDE") or "0").strip() == "1":
        return "SUROGATE_GRPO_SAMPLE_EXCLUDE=1 (T75) can drop whole groups: they need replacements in advance"
    return None


class SurplusGate:
    """Allows a new rollout group only while the running groups do not already cover the batch."""

    def __init__(self, rollouts_per_example: int):
        self.rollouts_per_example = int(rollouts_per_example)
        self.held_back = 0  # fills that stopped here instead of starting a group (diagnostics)

    @classmethod
    def from_env(cls, config, prefetch_batches: bool, logger=None) -> SurplusGate | None:
        if not stop_surplus_requested():
            return None
        why = refusal(config, prefetch_batches)
        if why is not None:
            if logger is not None:
                logger.warning(f"[grpo stop surplus] {ENV}=1 is ignored: {why}")
            return None
        if logger is not None:
            logger.info(f"[grpo stop surplus] {ENV}=1: no new rollout group once running groups cover the batch")
        return cls(config.rollouts_per_example)

    def may_start_group(self, scheduler) -> bool:
        covered = self.rollouts_per_example * (len(scheduler.groups) + len(scheduler.scoring_tasks))
        covered += int(getattr(scheduler, "_fork_batch_progress", 0))
        if covered < scheduler.batch_target:
            return True
        self.held_back += 1
        return False
