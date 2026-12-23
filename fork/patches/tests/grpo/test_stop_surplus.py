"""Stop issuing surplus rollout groups at the end of a batch (ledger topic T105).

The real Scheduler (built through its __init__, so the hook there runs) drives the real generate_batch,
_fill_inflight_requests, _schedule_next_request and schedule_rollout. Only the rollout itself (run_rollout) is an
emulated server: `lanes` FIFO slots, each rollout holding one slot for its duration. The buffer is a pass-through, as
Buffer is with every filter off. Durations are in units of 10 ms.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from types import SimpleNamespace

import pytest

from surogate._fork import grpo_stop_surplus as G
from surogate.core.config.grpo_orch_config import GRPOSamplingConfig
from surogate.grpo.orchestrator import scheduler as scheduler_mod
from surogate.grpo.orchestrator.scheduler import MAX_ROLLOUT_ATTEMPTS_PER_GROUP, Scheduler

UNIT = 0.01
RUN_DIR = {}


@pytest.fixture(autouse=True)
def _run_dir(tmp_path):
    RUN_DIR["path"] = tmp_path / "run_default"  # no broadcasts there: the policy never moves in these tests


class _Buffer:
    def __init__(self, reject_examples=()):
        self.rollout_buffer = []
        self.drawn = 0
        self.reject = set(reject_examples)

    def sample_examples(self, n):
        out = [{"example_id": self.drawn + i, "task": "t", "info": {}} for i in range(n)]
        self.drawn += n
        return out

    def update(self, rollouts):
        if rollouts and rollouts[0]["example_id"] in self.reject:
            return  # a filter that drops the whole group
        self.rollout_buffer.extend(rollouts)

    def sample_rollouts(self, n):
        n = min(n, len(self.rollout_buffer))
        out, self.rollout_buffer = self.rollout_buffer[-n:], self.rollout_buffer[:-n]
        return out


class _Server:
    """FIFO lanes; records every rollout started, finished, and the lane time of cancelled ones."""

    def __init__(self, lanes, duration, fail=lambda ex, n: None):
        self.n_lanes = lanes
        self._lanes = {}  # one semaphore per event loop: each batch below runs in its own asyncio.run
        self.duration = duration
        self.fail = fail
        self.started = defaultdict(int)  # example id -> rollouts started
        self.lane_time_kept = 0.0
        self.lane_time_wasted = 0.0
        self.finished = []

    async def run_rollout(self, *, example, **_):
        ex = example["example_id"]
        self.started[ex] += 1
        attempt = self.started[ex]
        loop = asyncio.get_running_loop()
        lanes = self._lanes.setdefault(id(loop), asyncio.Semaphore(self.n_lanes))
        async with lanes:
            t0 = loop.time()
            try:
                await asyncio.sleep(self.duration(ex, attempt) * UNIT)
            except asyncio.CancelledError:
                self.lane_time_wasted += loop.time() - t0
                raise
            self.lane_time_kept += loop.time() - t0
        outcome = self.fail(ex, attempt)
        if outcome == "raise":
            raise RuntimeError("env died")
        self.finished.append(ex)
        return {
            "example_id": ex,
            "task": "t",
            "info": {},
            "trajectory": [] if outcome == "empty" else [{}],
            "error": {"error_chain_repr": "boom"} if outcome == "error" else None,
            "reward": 1.0,
        }


def _scheduler(monkeypatch, server, *, batch=16, rpe=4, inflight=16, prefetch=False, buffer=None, **cfg):
    monkeypatch.setattr(scheduler_mod, "run_rollout", server.run_rollout)
    config = SimpleNamespace(
        batch_size=batch,
        token_batch_size=None,
        rollouts_per_example=rpe,
        sampling=GRPOSamplingConfig({"temperature": 1.0}),
        max_steps=10,
        model=SimpleNamespace(name="m"),
        log=SimpleNamespace(json_logging=False),
        env=[],
        buffer=SimpleNamespace(**cfg.pop("buffer_cfg", {})),
        output_dir=RUN_DIR["path"],
        checkpoint_wait_timeout=5,
        batch_stall_timeout=600,
        verification=SimpleNamespace(enabled=False),
    )
    for k, v in cfg.items():
        setattr(config, k, v)
    client = SimpleNamespace(api_base_url="http://x", extra_headers={})
    pool = SimpleNamespace(clients=[client], get_metrics=lambda: {})
    sched = Scheduler(
        env=SimpleNamespace(),
        inference_pool=pool,
        buffer=buffer or _Buffer(),
        config=config,
        max_inflight_rollouts=inflight,
        max_async_level=0,
        max_off_policy_steps=8,
        strict_async_level=True,
        tasks_per_minute=None,
        prefetch_batches=prefetch,
    )
    return sched


def _batch(sched, step=0):
    async def go():
        try:
            return await asyncio.wait_for(sched.generate_batch(step=step), timeout=30)
        finally:
            await sched.stop()

    return asyncio.run(go())


def _skewed(ex, attempt):  # one slow original per batch, the rest fast: today's surplus overtakes it
    return 9 if ex % 4 == 1 else 2


def _ids(rollouts):
    return sorted({r["example_id"] for r in rollouts})


def test_off_issues_surplus_and_cancels_it(monkeypatch):
    monkeypatch.delenv(G.ENV, raising=False)
    server = _Server(lanes=8, duration=_skewed)
    sched = _scheduler(monkeypatch, server)
    assert sched._fork_surplus is None
    out = _batch(sched)
    assert len(out) == 16
    started_groups = len(server.started)
    assert started_groups > 4  # upstream starts groups past the four the batch needs
    assert server.lane_time_wasted > 0
    print(
        f"\noff: groups started {started_groups}, batch examples {_ids(out)}, "
        f"lane time kept {server.lane_time_kept:.2f}s wasted {server.lane_time_wasted:.2f}s"
    )


def test_on_starts_exactly_the_groups_the_batch_needs(monkeypatch):
    monkeypatch.setenv(G.ENV, "1")
    server = _Server(lanes=8, duration=_skewed)
    sched = _scheduler(monkeypatch, server)
    assert isinstance(sched._fork_surplus, G.SurplusGate)
    out = _batch(sched)
    assert len(out) == 16
    assert sorted(server.started) == [0, 1, 2, 3] and all(n == 4 for n in server.started.values())
    assert _ids(out) == [0, 1, 2, 3]  # the groups started for the batch, the slow one included
    assert server.lane_time_wasted == 0 and sched.cancelled_rollouts_count == 0
    assert sched.buffer.drawn == 4
    # No rollout is lost or duplicated: every one started finished and is in the batch exactly once.
    assert sorted(server.finished) == sorted(r["example_id"] for r in out)
    print(f"\non: groups started {len(server.started)}, lane time kept {server.lane_time_kept:.2f}s wasted 0")


def test_on_across_steps_draws_no_extra_examples(monkeypatch):
    monkeypatch.setenv(G.ENV, "1")
    server = _Server(lanes=8, duration=_skewed)
    sched = _scheduler(monkeypatch, server)
    seen = []
    for step in range(3):
        sched.ckpt_step = step  # the policy of this step is published (no trainer in this test)
        seen.append(_ids(_batch(sched, step)))
    assert seen == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    assert sched.buffer.drawn == 12


@pytest.mark.parametrize("inflight", [4, 8, 64])
def test_on_with_any_inflight_bound_still_fills_the_batch(monkeypatch, inflight):
    monkeypatch.setenv(G.ENV, "1")
    server = _Server(lanes=4, duration=_skewed)
    sched = _scheduler(monkeypatch, server, inflight=inflight)
    out = _batch(sched)
    assert len(out) == 16 and sorted(server.started) == [0, 1, 2, 3]


def test_on_a_dropped_group_gets_exactly_one_replacement(monkeypatch):
    monkeypatch.setenv(G.ENV, "1")
    # example 2 raises on its first rollout: upstream drops the group on a raise
    server = _Server(lanes=8, duration=lambda ex, a: 2, fail=lambda ex, a: "raise" if ex == 2 else None)
    sched = _scheduler(monkeypatch, server)
    out = _batch(sched)
    assert len(out) == 16
    assert _ids(out) == [0, 1, 3, 4]  # group 4 replaced group 2, and nothing else was issued
    assert sorted(server.started) == [0, 1, 2, 3, 4]


def test_on_failed_rollouts_retry_inside_their_group(monkeypatch):
    monkeypatch.setenv(G.ENV, "1")
    fails = lambda ex, a: "error" if ex == 1 and a <= 3 else None  # noqa: E731
    server = _Server(lanes=8, duration=lambda ex, a: 2, fail=fails)
    sched = _scheduler(monkeypatch, server)
    out = _batch(sched)
    assert _ids(out) == [0, 1, 2, 3] and server.started[1] == 4 + 3


def test_on_a_poison_group_is_replaced_after_its_attempts(monkeypatch):
    monkeypatch.setenv(G.ENV, "1")
    server = _Server(lanes=8, duration=lambda ex, a: 1, fail=lambda ex, a: "empty" if ex == 0 else None)
    sched = _scheduler(monkeypatch, server)
    out = _batch(sched)
    assert _ids(out) == [1, 2, 3, 4]
    assert server.started[0] == MAX_ROLLOUT_ATTEMPTS_PER_GROUP
    assert sched.total_dropped_groups == 1


def test_on_a_group_the_buffer_rejects_is_replaced(monkeypatch):
    monkeypatch.setenv(G.ENV, "1")
    server = _Server(lanes=8, duration=lambda ex, a: 2)
    sched = _scheduler(monkeypatch, server, buffer=_Buffer(reject_examples={3}))
    out = _batch(sched)
    assert _ids(out) == [0, 1, 2, 4]


def test_on_deferred_scoring_counts_and_a_failed_score_is_replaced(monkeypatch):
    monkeypatch.setenv(G.ENV, "1")
    server = _Server(lanes=8, duration=lambda ex, a: 1)
    sched = _scheduler(monkeypatch, server)
    sched.deferred_group_scoring_tasks = {"t"}
    sched.config.verification.enabled = True

    async def score(rollouts):
        await asyncio.sleep(5 * UNIT)  # scoring outlasts the rollouts: pending scores must count as covered
        if rollouts[0]["example_id"] == 1:
            raise RuntimeError("judge down")
        return rollouts

    sched._score_group_if_deferred = score
    out = _batch(sched)
    assert _ids(out) == [0, 2, 3, 4]
    assert sorted(server.started) == [0, 1, 2, 3, 4]


@pytest.mark.parametrize(
    "kw,env,why",
    [
        (dict(prefetch=True), {}, "prefetch_batches"),
        (dict(token_batch_size=4096), {}, "token_batch_size"),
        (dict(buffer_cfg={"online_difficulty_filtering": True}), {}, "online_difficulty_filtering"),
        (dict(buffer_cfg={"flat_group_filtering": True}), {}, "flat_group_filtering"),
        ({}, {"SUROGATE_GRPO_SAMPLE_EXCLUDE": "1"}, "SAMPLE_EXCLUDE"),
    ],
)
def test_inert_where_replacements_are_needed_in_advance(monkeypatch, kw, env, why):
    monkeypatch.setenv(G.ENV, "1")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    warnings = []
    monkeypatch.setattr(
        scheduler_mod,
        "get_logger",
        lambda: SimpleNamespace(warning=warnings.append, info=lambda *_: None, debug=lambda *_: None),
    )
    server = _Server(lanes=8, duration=lambda ex, a: 1)
    sched = _scheduler(monkeypatch, server, **kw)
    assert sched._fork_surplus is None
    assert len(warnings) == 1 and why in warnings[0] and "ignored" in warnings[0]


def test_switch_values(monkeypatch):
    for v, on in (("", False), ("0", False), ("1", True)):
        monkeypatch.setenv(G.ENV, v)
        assert G.stop_surplus_requested() is on
    monkeypatch.setenv(G.ENV, "yes")
    with pytest.raises(ValueError, match=G.ENV):
        G.stop_surplus_requested()
