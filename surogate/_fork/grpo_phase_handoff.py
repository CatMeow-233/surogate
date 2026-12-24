"""Event-driven phase hand-over of native co-located GRPO (ledger topic T104, python-rl R23).

Native co-located GRPO runs the trainer in a worker thread and the orchestrator on the event loop of the same
process. Upstream hands the two phases over through files, by polling:

- rollouts -> training: the orchestrator writes ``rollouts/step_<n>/rollouts.bin`` (msgpack, tmp file + rename) and
  the packer looks for it every 0.2 s (``SinglePacker.pack``), then reads and decodes it;
- training -> rollouts: the trainer publishes the adapter and touches ``broadcasts/step_<n>/STABLE``
  (``SharedPolicy.broadcast``) and the orchestrator looks for that file every second (``wait_for_path`` in
  ``Scheduler._apply_policy_update``).

Each poll costs half its period on average while the card has nothing to do: 0.5 s + 0.1 s = about 0.6 s a step,
at worst 1.2 s (roadmap R23; an estimate from the polling periods, not a measurement).

``SUROGATE_FORK_GRPO_HANDOFF=memory`` (read once when the run starts; ``fs``, unset or empty keeps upstream's
hand-over) replaces both polls by notifications inside the process:

- ``SharedPolicy.broadcast`` is wrapped: after upstream's broadcast returns (STABLE is still touched, the run
  directory looks the same) the published version is signalled, and the orchestrator's wait for that step returns
  at once. The wait also returns when the STABLE file already exists, and keeps upstream's timeout.
- The orchestrator's training-batch sender encodes the batch exactly as the file sender does, puts the bytes into
  an in-process mailbox and wakes the packer; the same bytes are written to ``rollouts.bin`` by one background
  thread, in step order, so the file stays as the record of what was trained (resume moves it aside as before).
  A failed background write is raised by the next ``send`` or by ``close``.
- The packer's receiver takes the bytes of the step it expects from the mailbox and decodes them with the same
  decoder. The packer therefore sees the very bytes the file holds: the packed micro-batches are those of the file
  hand-over, bit for bit, in the same order. It blocks until its step arrives; it wakes every 0.5 s to see whether
  the run is stopping (``SharedPolicy.stop_event``), so a stop is noticed as before (the packer's
  ``check_cancelled``) at most 0.5 s later than with the 0.2 s poll.

Only ``grpo_native_colocate`` installs it (one trainer worker, one run, ``max_async_level`` 0). Off by default: the
data path is bit-identical, but the background write runs beside the training step in the same process, and its
cost there is not measured on the target card.
"""

from __future__ import annotations

import asyncio
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from surogate.grpo.transport.base import TrainingBatchReceiver, TrainingBatchSender
from surogate.grpo.transport.filesystem import BATCH_FILE_NAME, BATCH_FILE_TMP_NAME
from surogate.grpo.transport.types import TrainingBatch
from surogate.grpo.utils.pathing import get_rollout_dir, get_step_path

ENV = "SUROGATE_FORK_GRPO_HANDOFF"
STOP_POLL_S = 0.5


def handoff_mode() -> str:
    value = (os.environ.get(ENV) or "fs").strip() or "fs"
    if value not in ("fs", "memory"):
        raise ValueError(f"{ENV} must be fs or memory, not {value!r}")
    return value


def check_switches() -> None:
    """Called first by grpo_native_colocate: a mistyped value of a co-located GRPO switch raises before any model is
    loaded, not after the server is built or the first rollouts ran. Reads only the environment; the hooks read the
    same values again where they act.

    This switch and T105's (SUROGATE_FORK_GRPO_STOP_SURPLUS); T75's SUROGATE_GRPO_SAMPLE_EXCLUDE (and its _MIN_KEPT
    when it is 1); T11's SUROGATE_GRPO_DETOK and T12's SUROGATE_GRPO_LIVE_DISPATCH (read by the training-path server,
    checked on both paths); T28's SUROGATE_SHARED_SERVER_QUEUE / _ABORT and SUROGATE_FORK_COLOCATE_INFLIGHT; T118's
    SUROGATE_FORK_MOE_ROLLOUT_POLICY (also on a dense model); T94's SUROGATE_FORK_COLOCATE_RESERVE_MIB / _MAX_SEQS
    only when SUROGATE_FORK_COLOCATE_CONCURRENCY=auto, the only case that reads them."""
    from surogate._fork import (
        colocate_concurrency,
        colocate_inflight,
        grpo_detok,
        grpo_live_dispatch,
        grpo_sample_exclude,
        moe_rollout_policy,
        shared_admission,
    )
    from surogate._fork.grpo_stop_surplus import stop_surplus_requested

    handoff_mode()
    stop_surplus_requested()
    if grpo_sample_exclude.enabled():
        grpo_sample_exclude.min_kept(2)
    grpo_detok.detok_mode()
    grpo_live_dispatch.live_dispatch_enabled()
    shared_admission._switch(os.environ, shared_admission.QUEUE_ENV, "fifo", ("fifo", "reject"))
    shared_admission._switch(os.environ, shared_admission.ABORT_ENV, "1", ("0", "1"))
    colocate_inflight.mode()
    moe_rollout_policy.policy()
    if colocate_concurrency.enabled():
        colocate_concurrency.reserve_bytes(0, os.environ.get(colocate_concurrency.ENV_RESERVE))
        colocate_concurrency.cap_lanes(None, None, os.environ.get(colocate_concurrency.ENV_CAP))


class PolicySignal:
    """The newest published policy version, awaited on the event loop and set from the trainer thread."""

    def __init__(self, version: int = -1):
        self._lock = threading.Lock()
        self.version = version
        self._waiters: list[tuple[int, asyncio.AbstractEventLoop, asyncio.Future]] = []

    def published(self, version: int) -> None:
        with self._lock:
            self.version = max(self.version, version)
            ready = [w for w in self._waiters if w[0] <= self.version]
            self._waiters = [w for w in self._waiters if w[0] > self.version]
        for _, loop, fut in ready:
            try:
                loop.call_soon_threadsafe(_resolve, fut)
            except RuntimeError:  # the loop is closed: nobody waits any more
                pass

    async def wait(self, step: int, stable: Path | None = None, timeout: float | None = None) -> None:
        """Return once version >= step (or the STABLE file exists); TimeoutError after timeout seconds (0/None: never)."""
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        with self._lock:
            if self.version >= step:
                return
            entry = (step, loop, fut)
            self._waiters.append(entry)
        try:
            if stable is not None and stable.exists():
                return
            await asyncio.wait_for(asyncio.shield(fut), timeout=timeout or None)
        except TimeoutError:
            raise TimeoutError(
                f"waited {timeout}s for policy {step} and the trainer never published it. The trainer thread has "
                f"stopped or is still training ({ENV}=memory)."
            ) from None
        finally:
            with self._lock:
                if entry in self._waiters:
                    self._waiters.remove(entry)


def _resolve(fut: asyncio.Future) -> None:
    if not fut.done():
        fut.set_result(None)


class BatchMailbox:
    """Encoded training batches by step, from the orchestrator to the packer of the same process."""

    def __init__(self):
        self._cond = threading.Condition()
        self._bytes: dict[int, bytes] = {}

    def put(self, step: int, data: bytes) -> None:
        with self._cond:
            if step in self._bytes:
                raise RuntimeError(f"training batch {step} was handed over twice")
            self._bytes[step] = data
            self._cond.notify_all()

    def take(self, step: int, timeout: float) -> bytes | None:
        with self._cond:
            if step not in self._bytes:
                self._cond.wait_for(lambda: step in self._bytes, timeout=timeout)
            return self._bytes.pop(step, None)

    def pending(self) -> list[int]:
        with self._cond:
            return sorted(self._bytes)


class MemoryTrainingBatchSender(TrainingBatchSender):
    """Hands the encoded batch to the mailbox at once and writes the same bytes to rollouts.bin in the background."""

    def __init__(self, output_dir: Path, mailbox: BatchMailbox, logger=None):
        super().__init__(output_dir)
        self.rollout_dir = get_rollout_dir(output_dir)
        self.mailbox = mailbox
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grpo-rollouts-bin")
        self._writes = []
        self._closed = False

    def _raise_failed_write(self) -> None:
        done = [f for f in self._writes if f.done()]
        self._writes = [f for f in self._writes if not f.done()]
        for f in done:
            f.result()  # re-raises a failed write of an earlier step

    def _write(self, step: int, data: bytes) -> None:
        step_path = get_step_path(self.rollout_dir, step)
        step_path.mkdir(parents=True, exist_ok=True)
        tmp = step_path / BATCH_FILE_TMP_NAME
        with open(tmp, "wb") as f:
            f.write(data)
        tmp.rename(step_path / BATCH_FILE_NAME)

    def send(self, batch: TrainingBatch) -> None:
        if self._closed:
            raise RuntimeError("training batch sender is closed")
        self._raise_failed_write()
        data = self.encoder.encode(batch)
        self.mailbox.put(batch.step, data)
        self._writes.append(self._writer.submit(self._write, batch.step, data))

    def flush(self) -> None:
        for f in list(self._writes):
            f.result()
        self._writes = []

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.flush()
        finally:
            self._writer.shutdown(wait=True)


class MemoryTrainingBatchReceiver(TrainingBatchReceiver):
    """The packer's side: the next step's bytes from the mailbox, decoded as the file receiver decodes the file."""

    def __init__(self, mailbox: BatchMailbox, start_step: int, stop_event: threading.Event, manager=None):
        super().__init__()
        self.mailbox = mailbox
        self.next_step = start_step
        self.stop_event = stop_event
        self._manager = manager

    @property
    def manager(self):
        if self._manager is None:
            from surogate.grpo.runs import get_multi_run_manager

            self._manager = get_multi_run_manager()
        return self._manager

    def _run_idx(self):
        idxs = list(self.manager.used_idxs)
        if len(idxs) > 1:
            raise RuntimeError(f"{ENV}=memory serves one run, found {len(idxs)}")
        return idxs[0] if idxs else None

    def can_receive(self) -> bool:
        idx = self._run_idx()
        return idx is not None and not self.manager.ready_to_update[idx] and self.next_step in self.mailbox.pending()

    def receive(self) -> list[TrainingBatch]:
        """Block until the expected step arrives; [] when the run stops, its run is not discovered yet, or the
        previous step is still training (the packer then backs off as it does on an empty file poll)."""
        while not self.stop_event.is_set():
            idx = self._run_idx()
            if idx is None or self.manager.ready_to_update[idx]:
                self.stop_event.wait(STOP_POLL_S)
                return []
            data = self.mailbox.take(self.next_step, STOP_POLL_S)
            if data is None:
                continue
            batch: TrainingBatch = self.decoder.decode(data)
            batch.run_idx = idx
            self.next_step += 1
            return [batch]
        return []


class Handoff:
    """What one co-located run shares between its trainer thread and its orchestrator."""

    def __init__(self, policy, orch_config, logger=None):
        self.signal = PolicySignal(policy.version)
        self.mailbox = BatchMailbox()
        self.policy = policy
        self.output_dir = Path(orch_config.output_dir)
        self.logger = logger

    def receiver(self, start_step: int) -> MemoryTrainingBatchReceiver:
        return MemoryTrainingBatchReceiver(self.mailbox, start_step, self.policy.stop_event)

    def sender(self, fs_sender) -> MemoryTrainingBatchSender:
        return MemoryTrainingBatchSender(Path(getattr(fs_sender, "output_dir", self.output_dir)), self.mailbox)

    async def wait_for_policy(self, step: int, stable: Path | None, timeout: float | None) -> None:
        await self.signal.wait(step, stable, timeout)


def install_handoff(policy, orch_config, logger=None) -> Handoff | None:
    """Called once by grpo_native_colocate, before the first broadcast; None (nothing changed) unless memory."""
    if handoff_mode() != "memory":
        return None
    handoff = Handoff(policy, orch_config, logger)
    upstream_broadcast = policy.broadcast

    def broadcast(trainer, step):
        out = upstream_broadcast(trainer, step)
        handoff.signal.published(policy.version)
        return out

    policy.broadcast = broadcast
    policy.fork_handoff = handoff
    if logger is not None:
        logger.info(
            f"[grpo handoff] {ENV}=memory: policy versions and training batches are handed over in memory; "
            "rollouts.bin is still written, by a background thread"
        )
    return handoff


def _handoff_of(obj) -> Handoff | None:
    found = getattr(obj, "fork_handoff", None)
    if isinstance(found, Handoff):
        return found
    policy = getattr(obj, "__dict__", {}).get("policy")  # SharedInferencePool keeps the policy as an attribute
    found = getattr(policy, "fork_handoff", None)
    return found if isinstance(found, Handoff) else None


def policy_waiter(inference_pool):
    """The scheduler's wait for policy step n, or None to keep upstream's STABLE poll."""
    handoff = _handoff_of(inference_pool)
    return None if handoff is None else handoff.wait_for_policy


def batch_sender(inference_pool, sender):
    """The orchestrator's training-batch sender: the memory one when the run installed the hand-over."""
    handoff = _handoff_of(inference_pool)
    if handoff is None:
        return sender
    sender.close()
    return handoff.sender(sender)


def attach_receiver(packer, phase_controller) -> None:
    """Give the packer the memory receiver when its phase controller installed the hand-over."""
    handoff = _handoff_of(phase_controller)
    if handoff is None:
        return
    start = getattr(packer.receiver, "_start_step", None)
    packer.receiver = handoff.receiver(handoff.policy.start_step if start is None else start)
