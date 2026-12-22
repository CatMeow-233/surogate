"""Per-rollout exclusion from the GRPO group baseline (ledger topic T75).

Upstream's rollout filters (surogate/grpo/orchestrator/filters.py) clear a detected
rollout's completion mask but keep its reward in the group baseline, and the
advantage is computed over fixed groups of `rollouts_per_example`. THOR's GRPO
(thor_edit_exp, verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py,
`generate_sequences`) instead removes a sample before reward and advantage are
computed: a sample whose code failed, whose response is at most 150 tokens long, or
whose last 100 tokens hold no non-empty `\\boxed{...}` is dropped; a group with fewer
than ceil(0.5 * group size) kept samples is dropped whole; then the flat-group filter
(std of the kept rewards is 0) and the std-normalized advantage both run on the kept
samples only (ray_trainer.py, core_algos.compute_grpo_outcome_advantage).

The environment decides; this module only applies the decision. A rollout is excluded
when its metrics carry `sample_exclude` > 0 (an environment sets it with a rubric
metric of weight 0; surogate/_fork/grpo_thor_env.py does). Two hooks:

- `kept_group_rewards` in `Buffer.update` (orchestrator/buffer.py): the flat-group
  check, the reward EMAs and the easy/hard pools see the kept rewards only, and a group
  with fewer kept rollouts than the threshold is not accepted (the scheduler keeps
  generating until the batch is full, as THOR regenerates until it has its prompts).
- `exclude_samples` in the orchestrator loop (orchestrator/grpo_orch.py): each group's
  advantage is recomputed over its kept rollouts with the configured advantage
  function (so `advantage.type: custom` with an `import_path` still applies).
- `drop_excluded` right after the interleave step there: the excluded rollouts produce
  no training samples at all: they are not in the packed batch, and their tokens count
  nowhere (not in `progress/decode_tokens` or `progress/prefill_tokens`). The rollouts
  stay in `train_rollouts`, so the step's reward and rollout metrics, and
  `progress/tokens`, still describe every generated rollout.

Switch, read on every call: `SUROGATE_GRPO_SAMPLE_EXCLUDE=0` (default) leaves both hooks
as identities, so results are bit-identical to upstream; `=1` applies the exclusion.
`SUROGATE_GRPO_SAMPLE_EXCLUDE_MIN_KEPT` (default 0.5) is the fraction of a group that
must be kept: the threshold is ceil(fraction * group size), 8 of 16 as in THOR, and
never below 2. THOR accepts a group with one kept sample (possible only when the
threshold is below 2: groups of 2 at 0.5, or small fractions) and gives it the advantage
r / (1 + eps); a group-normalized advantage over one rollout has no group to normalize
by (upstream's `std_normalized_advantage` returns NaN for it), so such groups are
dropped here. Nothing is checkpointed. The buffer's
write-ahead log holds only groups the buffer accepted, whole and with their metrics, so
the orchestrator hook excludes the same rollouts after a replay as before it.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from typing import Any

SWITCH = "SUROGATE_GRPO_SAMPLE_EXCLUDE"
MIN_KEPT = "SUROGATE_GRPO_SAMPLE_EXCLUDE_MIN_KEPT"
METRIC = "sample_exclude"


def enabled() -> bool:
    value = os.environ.get(SWITCH, "0").strip()
    if value not in ("0", "1"):
        raise ValueError(f"{SWITCH} must be 0 or 1, got {value!r}")
    return value == "1"


def min_kept(group_size: int) -> int:
    """Kept rollouts a group needs: ceil(fraction * size), at least 2 (see the module docstring)."""
    raw = os.environ.get(MIN_KEPT, "0.5").strip()
    try:
        fraction = float(raw)
    except ValueError as exc:
        raise ValueError(f"{MIN_KEPT} must be a number in [0, 1], got {raw!r}") from exc
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"{MIN_KEPT} must be in [0, 1], got {raw!r}")
    return max(2, math.ceil(fraction * group_size))


def is_excluded(rollout: Any) -> bool:
    metrics = rollout.get("metrics") or {}
    return float(metrics.get(METRIC, 0.0) or 0.0) > 0.0


def kept_group_rewards(rollouts: Sequence[Any], rewards: list[float]) -> list[float] | None:
    """Buffer hook: the rewards the group's checks should see, or None when the group is dropped.

    Off: returns `rewards` itself. On: the rewards of the kept rollouts, in order, or
    None when fewer than `min_kept(len(rollouts))` are kept.
    """
    if not enabled():
        return rewards
    kept = [reward for reward, rollout in zip(rewards, rollouts, strict=True) if not is_excluded(rollout)]
    if len(kept) < min_kept(len(rollouts)):
        from surogate.utils.logger import get_logger

        get_logger().info(
            f"SAMPLE-EXCLUDE-DROP example={rollouts[0].get('example_id')} kept {len(kept)}/{len(rollouts)} "
            f"< {min_kept(len(rollouts))} — group not accepted (ledger T75)"
        )
        return None
    return kept


def exclude_samples(
    rollouts: Sequence[Any],
    advantages: list[float],
    samples_per_problem: int,
    advantage_config: Any,
) -> tuple[list[float], list[bool]]:
    """Orchestrator hook: (advantages, excluded) for `rollouts`, in order.

    Off: returns `advantages` itself and no exclusions. On: groups are the consecutive
    runs of `samples_per_problem` rollouts that `compute_advantages` assumes (checked
    here: one example id per group); each group's kept rollouts get the configured
    advantage function applied to them alone, excluded ones get 0.0 and are flagged.
    A group below the threshold is flagged whole (the buffer hook normally drops such
    groups before they reach the batch).
    """
    if not enabled():
        return advantages, [False] * len(rollouts)
    from surogate.grpo.orchestrator.advantage import compute_advantages

    n = len(rollouts)
    if samples_per_problem <= 0 or n % samples_per_problem:
        raise ValueError(f"{n} rollouts do not form groups of {samples_per_problem}")
    out = [0.0] * n
    excluded = [True] * n
    for start in range(0, n, samples_per_problem):
        group = rollouts[start:start + samples_per_problem]
        ids = {rollout["example_id"] for rollout in group}
        if len(ids) != 1:
            raise ValueError(f"rollouts {start}..{start + samples_per_problem - 1} mix example ids {sorted(ids)}")
        kept = [i for i, rollout in enumerate(group) if not is_excluded(rollout)]
        if len(kept) < min_kept(len(group)):
            continue
        values = compute_advantages(
            [group[i]["reward"] for i in kept],
            [_completion_len(group[i]) for i in kept],
            len(kept),
            advantage_config,
        )
        for i, value in zip(kept, values, strict=True):
            out[start + i] = value
            excluded[start + i] = False
    return out, excluded


def drop_excluded(results: list[Any], excluded: list[bool]) -> list[Any]:
    """Orchestrator hook: the per-rollout training samples with those of excluded rollouts set to None.

    None is what the orchestrator's collection loop already skips (a rollout with no
    trajectory); off, `excluded` is all False and `results` itself is returned.
    """
    if not any(excluded):
        return results
    return [None if dropped else samples for samples, dropped in zip(results, excluded, strict=True)]


def _completion_len(rollout: Any) -> int:
    from surogate.grpo.orchestrator.vf_utils import get_completion_len

    return get_completion_len(rollout)
