"""The THOR environment's reward pool survives a dead worker (ledger topic T75).

A worker that dies (an OOM kill, a crash inside math_verify) marks a
ProcessPoolExecutor broken, and every later submission raises BrokenProcessPool.
`ThorTirEnv.in_pool` replaces the broken pool and retries the call once. Needs only
verifiers (no THOR checkout): the pool here is a plain spawn pool.
"""

from __future__ import annotations

import asyncio
import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import pytest

pytest.importorskip("verifiers")

from surogate._fork import grpo_thor_env  # noqa: E402


def spawn_pool(root, workers):
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))


def bare_env(monkeypatch):
    monkeypatch.setattr(grpo_thor_env.thor_scoring, "reward_pool", spawn_pool)
    env = grpo_thor_env.ThorTirEnv.__new__(grpo_thor_env.ThorTirEnv)  # only the pool state is needed
    env.source = type("Source", (), {"root": "unused"})()
    env.reward_workers = 1
    env.logger = logging.getLogger("test_thor_env_pool")
    env._pool = None
    return env


def test_a_broken_pool_is_rebuilt_and_the_call_retried(monkeypatch):
    env = bare_env(monkeypatch)
    try:
        broken = env.pool()
        with pytest.raises(BrokenProcessPool):
            broken.submit(os._exit, 1).result(timeout=60)  # the worker dies
        assert asyncio.run(env.in_pool(abs, -3)) == 3
        assert env._pool is not None and env._pool is not broken
        assert asyncio.run(env.in_pool(abs, -4)) == 4  # the new pool stays
    finally:
        if env._pool is not None:
            env._pool.shutdown()


def test_a_pool_that_breaks_again_raises(monkeypatch):
    env = bare_env(monkeypatch)
    try:
        with pytest.raises(BrokenProcessPool):
            asyncio.run(env.in_pool(os._exit, 1))  # dies on the first call and on the retry
    finally:
        if env._pool is not None:
            env._pool.shutdown()
