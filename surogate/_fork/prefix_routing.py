"""Routing rows for decode sessions restored from a cached prefix (ledger topic T118).

The training-path server (``SharedModelServer`` with a ``DecodeScheduler``) caches prompt prefixes: the first
session of a group prefills the prompt, ``cache_decode_prefix`` snapshots its decode state, and the other sessions
start from ``restore_decode_prefix``. The routing capture lives in the decode state (``GlmDecodeState::routing``),
but ``GlmDecodeState::fork`` does not copy it, so a restored session logs rows only from the restored length on
(``record_routing_capture`` restarts the log there). ``decode_session_routing`` then reports ``start > 0`` and the
orchestrator fills the prompt positions before ``start`` with -1 rows: the trainer runs its own routing there.

``PrefixRoutingTrainer`` wraps the trainer handed to the ``DecodeScheduler`` and keeps, for every cached prefix,
the rows the prefix's owner logged for those positions. Those are the experts that produced the cached KV, so
prepending them to a restored session's rows is exact, not an approximation. It intercepts five calls and passes
everything else through:

- ``cache_decode_prefix(session, prefix)``: after a successful snapshot, store the session's rows when they start
  at position 0 (directly, or composed with the rows of the prefix it was itself restored from).
- ``restore_decode_prefix(prefix, session)``: remember the stored rows of that prefix for the new session.
- ``decode_session_routing(session)``: prepend the remembered rows when the session's own rows begin where they
  end (or earlier; the session's own rows win). Otherwise the session's rows are returned unchanged.
- ``release_decode_sessions`` / ``release_decode_prefixes``: forget the rows of released sessions and prefixes.

``DecodeScheduler.invalidate_prefixes`` (called by ``SharedModelServer.begin_training`` before every training phase)
drops all prefixes without telling the trainer, and prefix ids only grow, so ``begin_training`` also calls
``forget_all`` (through ``forget``); without it every phase would leave the rows of up to ``decode_prefix_entries``
prefixes behind. Nothing is stored while routing capture is off (``decode_session_routing`` returns None then).
Memory: one int16 row per prefix position and captured layer x top_k, 1.5 MiB for 2048 positions x 48 layers x 8
experts, at most ``decode_prefix_entries`` (32 by default) prefixes, i.e. the prefixes the scheduler holds. Installed only under ``SUROGATE_FORK_MOE_ROLLOUT_POLICY=
r3_corrected`` (``wrap``); exact mode keeps upstream's rows bit for bit.
"""

from __future__ import annotations

import numpy as np

from surogate._fork import moe_rollout_policy


def compose(base: np.ndarray | None, raw):
    """Rows of a restored session: ``base`` (positions [0, len(base))) followed by the session's own ``raw``."""
    if base is None:
        return raw
    if raw is None:
        return 0, base
    start, rows = raw
    rows = np.asarray(rows)
    if start < 0 or start > len(base) or rows.shape[1:] != base.shape[1:]:
        return raw
    return 0, np.concatenate([base[:start], rows], axis=0)


class PrefixRoutingTrainer:
    """The trainer as the decode scheduler sees it, with routing rows carried across prefix restores."""

    def __init__(self, trainer):
        self._inner = trainer
        self._prefix_rows: dict[int, np.ndarray] = {}
        self._session_base: dict[int, np.ndarray] = {}
        self.restored_rows = 0  # rows prepended to released sessions so far

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def _composed(self, session):
        return compose(self._session_base.get(session), self._inner.decode_session_routing(session))

    def cache_decode_prefix(self, session, prefix):
        ok = self._inner.cache_decode_prefix(session, prefix)
        if ok:
            rows = self._composed(session)
            if rows is not None and rows[0] == 0:
                self._prefix_rows[prefix] = np.asarray(rows[1])
            else:
                self._prefix_rows.pop(prefix, None)
        return ok

    def restore_decode_prefix(self, prefix, session):
        ok = self._inner.restore_decode_prefix(prefix, session)
        self._session_base.pop(session, None)
        if ok and prefix in self._prefix_rows:
            self._session_base[session] = self._prefix_rows[prefix]
        return ok

    def decode_session_routing(self, session):
        raw = self._inner.decode_session_routing(session)
        base = self._session_base.get(session)
        result = compose(base, raw)
        if base is not None and result is not raw:
            self.restored_rows += int(min(len(base), raw[0] if raw is not None else len(base)))
        return result

    def release_decode_sessions(self, sessions):
        for session in sessions:
            self._session_base.pop(session, None)
        return self._inner.release_decode_sessions(sessions)

    def release_decode_prefixes(self, prefixes):
        for prefix in prefixes:
            self._prefix_rows.pop(prefix, None)
        return self._inner.release_decode_prefixes(prefixes)

    def forget_all(self):
        """The scheduler dropped every prefix and session (``invalidate_prefixes``): drop their rows too."""
        self._prefix_rows.clear()
        self._session_base.clear()


def forget(trainer) -> None:
    """SharedModelServer.begin_training hook after ``invalidate_prefixes``; a no-op unless ``trainer`` is the wrapper."""
    if isinstance(trainer, PrefixRoutingTrainer):
        trainer.forget_all()


def wrap(trainer, env: dict | None = None):
    """The object SharedModelServer hands to its DecodeScheduler: the wrapper under r3_corrected, else the trainer."""
    if moe_rollout_policy.policy(env) != "r3_corrected":
        return trainer
    if not all(hasattr(trainer, n) for n in ("cache_decode_prefix", "restore_decode_prefix", "decode_session_routing")):
        return trainer
    return PrefixRoutingTrainer(trainer)
