"""Start-up check that the co-located rollout server can hold the run's in-flight rollouts (ledger topic T28).

``capacity.size_pending_capacity`` (upstream) sizes the rollout server's admission bound,
``max_num_seqs + max_pending_requests``, to the run's demand (``orch.max_inflight_rollouts``, which defaults to
``batch_size``, plus online eval and a judge that dials the same server), but caps the derived
``max_pending_requests`` at ``MAX_DERIVED_PENDING`` (512) so the native engine's eager thread pool stays under a
container's pid limit. Past the cap it only logs a warning, and with an explicit ``max_pending_requests`` below the
demand it says nothing. Requests over the bound are answered 429 at once (native engine, and T28's queue on the
training path, whose limit is the same pending count plus one waiter per lane). The OpenAI SDK gives up after about
48 s of retries, so whenever the queue cannot drain that many rollouts inside the window, each refused rollout
counts toward ``MAX_ROLLOUT_ATTEMPTS_PER_GROUP``, groups are dropped, and eight dropped groups without a completed
rollout in between end the run (``RolloutFailureLoop``). A documented THOR configuration (batch_size 2048, no
``max_inflight_rollouts``) reached this: 2048 rollouts against a bound of 520 at 8 lanes.

``check(infer_config, orch_config, logger)`` runs in ``grpo_native_colocate`` right after
``size_pending_capacity``, before the trainer and the server are built. Switch
``SUROGATE_FORK_COLOCATE_INFLIGHT`` (read and validated there):

- ``warn`` (default): nothing changes; when the demand exceeds the bound one line names the
  ``max_inflight_rollouts`` that fits (also when ``max_pending_requests`` was set by hand, where upstream is silent).
- ``refuse``: the same condition raises ValueError before any model is loaded.
- ``bound``: ``orch.max_inflight_rollouts`` is lowered to the bound minus the eval and judge demand, so no rollout
  request is over the bound. Refused when that leaves fewer than ``rollouts_per_example``. This changes which
  rollouts are in flight at once, so a run's batches can differ from the unbounded run; the decode lanes stay the
  same, and they, not the in-flight count, set the decode rate (the argument of capacity.py's own docstring; not
  measured on this setup).

The bound used is ``max_num_seqs + max_pending_requests`` as ``size_pending_capacity`` leaves them. T94's auto lanes
are chosen later and only ever raise ``max_num_seqs``, so the bound checked here is never larger than the one the
server runs with.
"""

from __future__ import annotations

import os

ENV = "SUROGATE_FORK_COLOCATE_INFLIGHT"
MODES = ("warn", "refuse", "bound")
PREFIX = "[colocate inflight]"


def mode(env=None) -> str:
    """The switch value; ValueError for anything but warn, refuse, bound (unset or empty is warn)."""
    env = os.environ if env is None else env
    raw = env.get(ENV)
    if raw is None or raw == "":
        return "warn"
    if raw not in MODES:
        raise ValueError(f"{ENV} must be one of {', '.join(MODES)}, not {raw!r}")
    return raw


def admission_bound(infer_config) -> int:
    """Requests the rollout server holds at once before it answers 429: the lanes plus the pending queue."""
    return int(infer_config.max_num_seqs or 1) + int(infer_config.max_pending_requests or 0)


def check(infer_config, orch_config, logger, env=None) -> int | None:
    """Compare the run's demand with the admission bound; returns the max_inflight_rollouts the run keeps.

    None when the demand fits (nothing is logged or changed)."""
    from surogate.grpo.utils.capacity import _rollout_demand

    chosen = mode(env)
    demand = _rollout_demand(orch_config)
    bound = admission_bound(infer_config)
    if demand <= bound:
        return None
    inflight = int(orch_config.max_inflight_rollouts)
    other = demand - inflight
    fits = bound - other
    group = int(orch_config.rollouts_per_example)
    what = (f"{demand} requests can be in flight (max_inflight_rollouts {inflight}"
            + (f" plus {other} eval/judge" if other else "")
            + f") against an admission bound of {bound} (max_num_seqs {infer_config.max_num_seqs} + "
            f"max_pending_requests {infer_config.max_pending_requests}); requests past it get 429 and become lost "
            f"rollouts once the SDK's retries run out")
    if chosen == "bound" and fits >= group:
        orch_config.max_inflight_rollouts = fits
        logger.info(f"{PREFIX} {what}; {ENV}=bound lowers max_inflight_rollouts to {fits}")
        return fits
    hint = (f"set orch max_inflight_rollouts to at most {fits}" if fits >= group else
            f"no max_inflight_rollouts of at least rollouts_per_example ({group}) fits; lower the eval or judge "
            f"demand or raise infer.max_pending_requests")
    if chosen == "warn":
        logger.warning(f"{PREFIX} {what}; {hint}, or set {ENV}=bound (lower it automatically) or refuse")
        return inflight
    raise ValueError(f"{PREFIX} {what}; {hint}")
