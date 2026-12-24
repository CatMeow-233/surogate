"""Event-driven phase hand-over of native co-located GRPO (ledger topic T104).

The co-located loop is driven with the real pieces: SharedPolicy (its broadcast, begin_training and acknowledge),
SharedInferencePool, the Scheduler's own policy wait (maybe_update_policy -> _apply_policy_update), the trainer's
_setup_data, SinglePacker, GRPODataLoader and the training-batch transport. Only the serving engine is a stub. The
same run is made with the file hand-over (upstream) and with SUROGATE_FORK_GRPO_HANDOFF=memory, and the trainer must
receive the same micro-batches, every step exactly once, in the same order, with the same rollouts.bin on disk.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from surogate._fork import grpo_phase_handoff as H
from surogate.core.config.grpo_orch_config import GRPOSamplingConfig
from surogate.grpo import native_colocate as NC
from surogate.grpo import packer as packer_module
from surogate.grpo import runs as runs_module
from surogate.grpo.orchestrator.scheduler import Scheduler
from surogate.grpo.transport import filesystem as filesystem_module
from surogate.grpo.transport import setup_training_batch_sender
from surogate.grpo.transport.types import TrainingBatch, TrainingSample


def _samples(step):
    def sample(prompt, completion, adv):
        return TrainingSample(
            prompt_ids=[t + step * 100 for t in prompt],
            prompt_mask=[False] * len(prompt),
            completion_ids=[t + step * 100 for t in completion],
            completion_mask=[True] * len(completion),
            completion_logprobs=[-0.25 - 0.125 * i for i in range(len(completion))],
            completion_temperatures=[0.7] * len(completion),
            # aliased by prepare_sample and extended by packing: the hand-over must not depend on it
            teacher_logprobs=[-1.0 - 0.5 * i for i in range(len(prompt) + len(completion))],
            advantage=float(adv),
            reward=float(adv),
        )

    return [sample([1, 2], [3, 4], step + 0.5), sample([5], [6, 7], -step - 0.25), sample([8], [9], 0.1 * step)]


class _Server:
    uses_live_adapter = True

    def __init__(self):
        self.version = None
        self.events = []

    def summary(self):
        return dict(
            policy_version=self.version, shared_base_bytes=0, serving_base_allocated_bytes=0, base_upload_bytes=0
        )

    def publish(self, name, modules, step):
        self.version = step
        self.events.append(("publish", step))

    def begin_training(self):
        self.events.append(("train", self.version))


def _manager(train_dir: Path, run_dir: Path):
    return SimpleNamespace(
        output_dir=train_dir,
        max_runs=1,
        discover_runs=Mock(),
        progress=[SimpleNamespace(step=0)],
        ready_to_update=[False],
        used_idxs=[0],
        idx_2_id={0: run_dir.name},
        get_run_dir=lambda _: run_dir,
    )


def _wire(monkeypatch, manager):
    for module in (packer_module, filesystem_module, runs_module):
        monkeypatch.setattr(module, "get_multi_run_manager", lambda: manager)
    monkeypatch.setattr(packer_module, "init_multi_run_manager", lambda **_: None)


def _scheduler(run_dir, pool):
    config = SimpleNamespace(
        batch_size=8,
        token_batch_size=None,
        rollouts_per_example=4,
        sampling=GRPOSamplingConfig({"temperature": 1.0}),
        max_steps=100,
        model=SimpleNamespace(name="base"),
        log=SimpleNamespace(json_logging=False),
        env=[],
        buffer=SimpleNamespace(),
        output_dir=Path(run_dir),
        checkpoint_wait_timeout=30,
        batch_stall_timeout=600,
        verification=SimpleNamespace(enabled=False),
    )
    return Scheduler(
        env=SimpleNamespace(),
        inference_pool=pool,
        buffer=SimpleNamespace(),
        config=config,
        max_inflight_rollouts=8,
        max_async_level=0,
        max_off_policy_steps=8,
        strict_async_level=True,
        tasks_per_minute=None,
        lora_name="policy",
        prefetch_batches=False,
    )


def _colocated_run(monkeypatch, trainer_module, root: Path, mode: str, *, start=0, steps=4, train_s=0.03):
    """One co-located run of `steps` steps from resume step `start`; returns what the trainer received."""
    monkeypatch.setenv(H.ENV, mode)
    train_dir, run_dir = root, root / "run_default"
    run_dir.mkdir(parents=True)
    manager = _manager(train_dir, run_dir)
    _wire(monkeypatch, manager)
    if start:  # a resumed run: the stale batch of the step before the checkpoint is still around
        setup_training_batch_sender(run_dir, SimpleNamespace(type="filesystem")).send(
            TrainingBatch(_samples(start - 1), start - 1)
        )
    train = SimpleNamespace(lora_alpha=16, lora_rank=8, output_dir=str(train_dir))
    orch = SimpleNamespace(model=SimpleNamespace(lora_adapter="policy"), output_dir=str(run_dir))
    server = _Server()
    policy = NC.SharedPolicy(server, train, orch, start_step=start)
    handoff = H.install_handoff(policy, orch)
    assert (handoff is not None) == (mode == "memory")
    policy.broadcast(None, start)  # grpo_native_colocate's first publication

    trainer = trainer_module.GRPOTrainer.__new__(trainer_module.GRPOTrainer)
    trainer.config = SimpleNamespace(
        transport_type="filesystem",
        output_dir=str(train_dir),
        sequence_len=8,
        pad_to_multiple_of=4,
        tokenizer=None,
        single_sample_bins=False,
    )
    trainer.phase_controller = policy
    received, errors, waits = [], [], []

    def train_loop():  # GRPOTrainer.train's order: broadcast, pack, receive, begin_training, train, checkpoint
        try:
            trainer._setup_data(start_step=start)
            for orch_step in range(start, start + steps):
                if orch_step > 0:
                    policy.broadcast(None, orch_step)
                t0 = time.perf_counter()
                trainer.packer.pack()
                waits.append(time.perf_counter() - t0)
                trainer.data_loader.wait_for_batch()
                received.append((orch_step, trainer.data_loader.get_batch()))
                policy.begin_training(orch_step)
                time.sleep(train_s)
            policy.broadcast(None, start + steps)
        except BaseException as err:  # noqa: BLE001
            errors.append(err)

    async def orchestrate():
        pool = NC.SharedInferencePool(SimpleNamespace(update_model_name=lambda name: None), policy)
        scheduler = _scheduler(run_dir, pool)
        scheduler.step = scheduler.ckpt_step = start
        sender = setup_training_batch_sender(run_dir, SimpleNamespace(type="filesystem"))
        sender = H.batch_sender(pool, sender)  # the grpo_orch hook
        ckpt_waits = []
        try:
            for step in range(start, start + steps):
                scheduler.step = step
                await scheduler.maybe_update_policy()  # waits for policy `step` at max_async_level 0
                ckpt_waits.append(scheduler.wait_for_ckpt_time if step > start else 0.0)
                assert server.version == step
                sender.send(TrainingBatch(_samples(step), step))
        finally:
            sender.close()
        return ckpt_waits

    thread = threading.Thread(target=train_loop, daemon=True)
    thread.start()
    try:
        ckpt_waits = asyncio.run(asyncio.wait_for(orchestrate(), timeout=60))
    finally:
        thread.join(timeout=30)
        policy.stop_event.set()  # as _run's finally: a failed orchestrator must not leave the trainer waiting
        thread.join(timeout=5)
    assert not errors, errors
    files = {p.relative_to(run_dir).as_posix(): p.read_bytes() for p in sorted(run_dir.glob("rollouts/step_*/*"))}
    return dict(
        received=received, ckpt_waits=ckpt_waits, pack_waits=waits, files=files, events=server.events, policy=policy
    )


def _same(a, b):
    assert [s for s, _ in a] == [s for s, _ in b]
    for (_, xs), (_, ys) in zip(a, b, strict=True):
        assert len(xs) == len(ys)
        for x, y in zip(xs, ys, strict=True):
            assert x.keys() == y.keys()
            for k in x:
                if x[k] is None:
                    assert y[k] is None, k
                else:
                    assert x[k].dtype == y[k].dtype and x[k].shape == y[k].shape, k
                    np.testing.assert_array_equal(x[k], y[k], err_msg=k)


@pytest.mark.parametrize("start", [0, 6])
def test_memory_handoff_trains_the_same_batches_in_order_and_writes_the_same_files(
    monkeypatch, trainer_module, tmp_path, start
):
    with monkeypatch.context() as m:
        fs = _colocated_run(m, trainer_module, tmp_path / "fs", "fs", start=start)
    with monkeypatch.context() as m:
        mem = _colocated_run(m, trainer_module, tmp_path / "memory", "memory", start=start)

    steps = list(range(start, start + 4))
    assert [s for s, _ in mem["received"]] == steps  # every step once, in order, nothing stale
    _same(mem["received"], fs["received"])
    assert mem["received"][0][1][0]["input_ids"][0, 0] == start * 100 + 1
    assert mem["files"] == fs["files"]  # rollouts.bin byte for byte, including the stale pre-resume step
    assert len(mem["files"]) == 4 + (1 if start else 0)
    assert mem["events"] == fs["events"]  # the same publish/train phase sequence on the server
    assert (tmp_path / "memory/run_default/broadcasts" / f"step_{start + 4}" / "STABLE").exists()
    # The memory hand-over waits for events, not for poll periods. Only a loose bound: the VM is shared.
    assert max(mem["ckpt_waits"]) < 0.5
    print(f"\nstart={start} wait for policy (s): fs {fs['ckpt_waits'][1:]} memory {mem['ckpt_waits'][1:]}")


def test_off_by_default_changes_nothing(monkeypatch, tmp_path):
    monkeypatch.delenv(H.ENV, raising=False)
    policy = SimpleNamespace(version=-1, broadcast=Mock(), stop_event=threading.Event(), start_step=0)
    broadcast = policy.broadcast
    assert H.install_handoff(policy, SimpleNamespace(output_dir=str(tmp_path))) is None
    assert policy.broadcast is broadcast and not hasattr(policy, "fork_handoff")
    pool = NC.SharedInferencePool(SimpleNamespace(), policy)
    assert H.policy_waiter(pool) is None and H.policy_waiter(None) is None
    sender = object()
    assert H.batch_sender(pool, sender) is sender and H.batch_sender(None, sender) is sender
    packer = SimpleNamespace(receiver="fs")
    H.attach_receiver(packer, policy)
    assert packer.receiver == "fs"
    for bad in ("1", "Memory", "file"):
        monkeypatch.setenv(H.ENV, bad)
        with pytest.raises(ValueError, match=H.ENV):
            H.handoff_mode()
    monkeypatch.setenv(H.ENV, "fs")
    assert H.install_handoff(policy, SimpleNamespace(output_dir=str(tmp_path))) is None


def test_the_wait_returns_for_an_existing_stable_file_times_out_and_leaves_no_waiter(tmp_path):
    signal = H.PolicySignal(version=2)
    stable = tmp_path / "STABLE"

    async def go():
        await signal.wait(2)  # already published
        stable.touch()
        await signal.wait(5, stable, timeout=5)  # resume: published before anyone waited
        stable.unlink()
        with pytest.raises(TimeoutError, match="policy 7"):
            await signal.wait(7, stable, timeout=0.05)
        task = asyncio.create_task(signal.wait(9, stable, timeout=None))
        await asyncio.sleep(0.01)
        task.cancel()  # the orchestrator is cancelled while it waits
        with pytest.raises(asyncio.CancelledError):
            await task
        t = asyncio.create_task(signal.wait(3))
        await asyncio.sleep(0.01)
        threading.Thread(target=signal.published, args=(3,)).start()
        await asyncio.wait_for(t, 2)

    asyncio.run(go())
    assert signal._waiters == []
    signal.published(1)  # never lowers the version
    assert signal.version == 3


def test_a_failed_background_write_fails_the_next_send_and_close(tmp_path):
    mailbox = H.BatchMailbox()
    sender = H.MemoryTrainingBatchSender(tmp_path, mailbox)
    calls = []

    def broken(step, data):
        calls.append(step)
        raise OSError("disk full")

    sender._write = broken
    sender.send(TrainingBatch(_samples(0), 0))
    assert mailbox.pending() == [0]  # the trainer already has step 0
    for _ in range(100):
        if sender._writes[0].done():
            break
        time.sleep(0.01)
    with pytest.raises(OSError, match="disk full"):
        sender.send(TrainingBatch(_samples(1), 1))
    assert mailbox.pending() == [0]  # step 1 was not handed over
    sender.send(TrainingBatch(_samples(1), 1))
    with pytest.raises(OSError, match="disk full"):
        sender.close()
    with pytest.raises(RuntimeError, match="closed"):
        sender.send(TrainingBatch(_samples(2), 2))
    assert calls == [0, 1]
    with pytest.raises(RuntimeError, match="twice"):
        mailbox.put(1, b"")


def test_a_stopped_run_stops_the_waiting_packer(monkeypatch, trainer_module, tmp_path):
    monkeypatch.setenv(H.ENV, "memory")
    run_dir = tmp_path / "run_default"
    run_dir.mkdir()
    manager = _manager(tmp_path, run_dir)
    _wire(monkeypatch, manager)
    train = SimpleNamespace(lora_alpha=16, lora_rank=8, output_dir=str(tmp_path))
    orch = SimpleNamespace(model=SimpleNamespace(lora_adapter="policy"), output_dir=str(run_dir))
    policy = NC.SharedPolicy(_Server(), train, orch, start_step=0)
    H.install_handoff(policy, orch)
    trainer = trainer_module.GRPOTrainer.__new__(trainer_module.GRPOTrainer)
    trainer.config = SimpleNamespace(
        transport_type="filesystem",
        output_dir=str(tmp_path),
        sequence_len=8,
        pad_to_multiple_of=4,
        tokenizer=None,
        single_sample_bins=False,
    )
    trainer.phase_controller = policy
    trainer._setup_data(start_step=0)
    assert isinstance(trainer.packer.receiver, H.MemoryTrainingBatchReceiver)
    outcome = []

    def pack():
        try:
            trainer.packer.pack()
        except InterruptedError as err:
            outcome.append(err)

    thread = threading.Thread(target=pack)
    thread.start()
    time.sleep(0.2)
    stopped = time.perf_counter()
    policy.stop_event.set()  # what _run's finally does when the orchestrator fails
    thread.join(timeout=5)
    assert not thread.is_alive() and len(outcome) == 1
    assert time.perf_counter() - stopped < H.STOP_POLL_S + 0.2 + 0.5
    assert manager.progress[0].step == 0 and manager.ready_to_update == [False]  # nothing was packed


def _within(fn, stop: threading.Event, timeout_s: float = 10.0):
    """fn() on a helper thread: a receiver that blocks where it must return fails the test instead of hanging it
    (stop is set so the stuck call ends)."""
    out = []
    thread = threading.Thread(target=lambda: out.append(fn()), daemon=True)
    thread.start()
    thread.join(timeout_s)
    if thread.is_alive():
        stop.set()
        thread.join(H.STOP_POLL_S * 4)
        pytest.fail(f"receive() did not return within {timeout_s} s")
    return out[0]


def test_receiver_holds_back_while_the_previous_step_trains_and_ignores_other_steps(tmp_path):
    manager = _manager(tmp_path, tmp_path / "run_default")
    mailbox = H.BatchMailbox()
    stop = threading.Event()
    rx = H.MemoryTrainingBatchReceiver(mailbox, 4, stop, manager=manager)
    sender = H.MemoryTrainingBatchSender(tmp_path, mailbox)
    sender.send(TrainingBatch(_samples(5), 5))
    manager.ready_to_update[0] = True
    t0 = time.perf_counter()
    assert _within(rx.receive, stop) == [] and not rx.can_receive()
    assert time.perf_counter() - t0 >= H.STOP_POLL_S * 0.9
    manager.ready_to_update[0] = False
    threading.Timer(0.05, lambda: sender.send(TrainingBatch(_samples(4), 4))).start()
    (b4,) = _within(rx.receive, stop)  # blocks for step 4 although step 5 is waiting
    (b5,) = _within(rx.receive, stop)
    assert (b4.step, b5.step, b4.run_idx) == (4, 5, 0)
    assert rx.next_step == 6
    sender.close()
    assert sorted(p.parent.name for p in (tmp_path / "rollouts").glob("step_*/rollouts.bin")) == ["step_4", "step_5"]


CHECKED = [
    (H.ENV, "Memory", {}),
    ("SUROGATE_FORK_GRPO_STOP_SURPLUS", "yes", {}),
    ("SUROGATE_GRPO_SAMPLE_EXCLUDE", "true", {}),
    ("SUROGATE_GRPO_SAMPLE_EXCLUDE_MIN_KEPT", "half", {"SUROGATE_GRPO_SAMPLE_EXCLUDE": "1"}),
    ("SUROGATE_GRPO_DETOK", "incremantal", {}),
    ("SUROGATE_GRPO_LIVE_DISPATCH", "yes", {}),
    ("SUROGATE_SHARED_SERVER_QUEUE", "lifo", {}),
    ("SUROGATE_SHARED_SERVER_ABORT", "2", {}),
    ("SUROGATE_FORK_COLOCATE_INFLIGHT", "on", {}),
    ("SUROGATE_FORK_MOE_ROLLOUT_POLICY", "bogus", {}),
    ("SUROGATE_FORK_COLOCATE_RESERVE_MIB", "-1", {"SUROGATE_FORK_COLOCATE_CONCURRENCY": "auto"}),
    ("SUROGATE_FORK_COLOCATE_MAX_SEQS", "0", {"SUROGATE_FORK_COLOCATE_CONCURRENCY": "auto"}),
]


@pytest.mark.parametrize("env, bad, also", CHECKED, ids=[c[0] for c in CHECKED])
def test_a_mistyped_switch_fails_before_the_trainer_is_built(monkeypatch, env, bad, also):
    from surogate.grpo import native_checkpoint

    built = []
    monkeypatch.setattr(NC, "validate_configs", lambda *_: None)
    monkeypatch.setattr(native_checkpoint, "NativeCheckpointCoordinator", lambda *a, **k: built.append(a))
    for name, *_ in CHECKED:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("SUROGATE_FORK_COLOCATE_CONCURRENCY", raising=False)
    for name, value in also.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv(env, bad)
    with pytest.raises(ValueError, match=env):
        NC.grpo_native_colocate(SimpleNamespace(), SimpleNamespace(), SimpleNamespace())
    assert built == []  # nothing after the switch check ran: no checkpoint coordinator, no trainer, no server


@pytest.mark.parametrize("env, bad", [("SUROGATE_GRPO_SAMPLE_EXCLUDE_MIN_KEPT", "half"),
                                      ("SUROGATE_FORK_COLOCATE_RESERVE_MIB", "-1"),
                                      ("SUROGATE_FORK_COLOCATE_MAX_SEQS", "0")])
def test_a_value_its_switch_does_not_read_is_left_alone(monkeypatch, env, bad):
    # MIN_KEPT is read only under SAMPLE_EXCLUDE=1, RESERVE_MIB and MAX_SEQS only under CONCURRENCY=auto.
    for name, *_ in CHECKED:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("SUROGATE_FORK_COLOCATE_CONCURRENCY", raising=False)
    monkeypatch.setenv(env, bad)
    H.check_switches()


def test_the_packer_waits_on_the_mailbox_instead_of_spinning(tmp_path):
    """While the expected step is missing, each take() blocks up to STOP_POLL_S rather than returning at once."""
    manager = _manager(tmp_path, tmp_path / "run_default")
    takes = []

    class CountingMailbox(H.BatchMailbox):
        def take(self, step, timeout):
            takes.append(step)
            return super().take(step, timeout)

    mailbox = CountingMailbox()
    stop = threading.Event()
    rx = H.MemoryTrainingBatchReceiver(mailbox, 3, stop, manager=manager)
    sender = H.MemoryTrainingBatchSender(tmp_path, mailbox)
    try:
        threading.Timer(0.2, lambda: sender.send(TrainingBatch(_samples(3), 3))).start()
        (batch,) = _within(rx.receive, stop)
        assert batch.step == 3
        # 0.2 s of waiting against a 0.5 s poll: one blocking take, two if the timer fired late.
        assert len(takes) <= 2, len(takes)
    finally:
        sender.close()


@pytest.mark.parametrize("mode", ["memory", "fs"])
def test_orchestrate_sets_up_its_sender_through_the_hook(monkeypatch, tmp_path, source_block, mode):
    """orchestrate()'s sender setup, executed from the checkout: under memory the batches reach the mailbox the
    packer waits on (without the hook the orchestrator would write files and the packer wait forever)."""
    monkeypatch.setenv(H.ENV, mode)
    policy = SimpleNamespace(version=-1, broadcast=Mock(), stop_event=threading.Event(), start_step=0)
    handoff = H.install_handoff(policy, SimpleNamespace(output_dir=str(tmp_path)))
    pool = NC.SharedInferencePool(SimpleNamespace(), policy)
    config = SimpleNamespace(output_dir=str(tmp_path), rollout_transport=SimpleNamespace(type="filesystem"))
    ns = dict(Path=Path, config=config, inference_pool=pool, setup_training_batch_sender=setup_training_batch_sender,
              logger=SimpleNamespace(info=lambda message: None))
    ns, _ = source_block("surogate/grpo/orchestrator/grpo_orch.py", "orchestrate",
                         "training_batch_sender = setup_training_batch_sender(",
                         "training_batch_sender = batch_sender(", ns)
    sender = ns["training_batch_sender"]
    try:
        if mode == "memory":
            assert isinstance(sender, H.MemoryTrainingBatchSender) and sender.mailbox is handoff.mailbox
            sender.send(TrainingBatch(_samples(0), 0))
            assert handoff.mailbox.pending() == [0]
        else:
            assert handoff is None and not isinstance(sender, H.MemoryTrainingBatchSender)
    finally:
        sender.close()
