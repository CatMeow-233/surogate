"""THOR environment pieces the end-to-end golden test does not reach (fork/docs/thor-grpo.md), in seconds.

test_thor_env.py compares whole rollouts with THOR. Its budget scenarios cut through a step that starts at the
cut, never through a model turn that crosses it, and its sandbox always answers. These tests drive the pieces
directly: the training trajectory cut of ``generate_past_cut=True`` (``cut_steps`` through the env's cleanup), the
``is_truncated`` flag of a turn, the sandbox error mapping (with THOR's observation when THOR_ROOT is set), and the
rounds counter with its two endings (``max_rounds`` and the budget). Most run without THOR's checkout: the rollout
rules here only need a stand-in for the four THOR functions ``TirRollout`` calls.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
from types import SimpleNamespace

import pytest

pytest.importorskip("verifiers")

from surogate._fork import grpo_thor_env  # noqa: E402
from surogate._fork.thor import rollout as thor_rollout  # noqa: E402

PROMPT = [7, 7, 7, 7, 7]
EOS = 0


class CharTokenizer:
    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class StubSource:
    """THOR's rules as TirRollout calls them: a stop-string round executes, nothing holds a complete block."""

    stop = ("```",)

    def python_execution(self, finish_reason, stop_reason):
        return finish_reason == "stop" and stop_reason == "```"

    def detect_tool(self, text):
        return False, None, None, None


def step(prompt_len, completion):
    return dict(
        tokens=dict(prompt_ids=list(range(prompt_len)), prompt_mask=[0] * prompt_len, completion_ids=list(completion),
                    completion_mask=[1] * len(completion), completion_logprobs=[-1.0] * len(completion),
                    is_truncated=False),
        is_truncated=False,
    )


def test_the_thor_limit_cuts_the_turn_that_crosses_max_response_length():
    """generate_past_cut=True: the env's cleanup trains only the first max_response_length response tokens."""
    limits = thor_rollout.Limits(max_response_tokens=10, max_sequence_tokens=len(PROMPT) + 40)
    tir = thor_rollout.TirRollout(StubSource(), CharTokenizer(), list(PROMPT), frozenset({EOS}), limits)
    cut = len(PROMPT) + limits.max_response_tokens  # 15
    before = step(5, [1, 2, 3, 4])  # ends at 9, before the cut
    crossing = step(12, [5, 6, 7, 8, 9, 10])  # 4 model + 3 observation tokens before it; crosses at 15
    past = step(18, [11, 12])  # starts past the cut: generated (counts for the code filter), not trained
    state = dict(thor=tir, trajectory=[before, crossing, past])
    untouched = json.loads(json.dumps(before))
    env = SimpleNamespace(limits=limits)
    asyncio.run(grpo_thor_env.ThorTirEnv.cut_trajectory(env, state))
    assert len(state["trajectory"]) == 2
    assert state["trajectory"][0] == untouched
    tokens = crossing["tokens"]
    assert len(tokens["prompt_ids"]) + len(tokens["completion_ids"]) == cut
    assert tokens["completion_ids"] == [5, 6, 7] and tokens["completion_mask"] == [1, 1, 1]
    assert tokens["completion_logprobs"] == [-1.0] * 3
    assert tokens["is_truncated"] is True and crossing["is_truncated"] is True


def test_a_turn_ending_at_the_cut_is_kept_whole_and_the_next_one_dropped():
    trajectory = [step(5, [1] * 10), step(15, [2, 2])]  # the first turn ends exactly at the cut; the next starts there
    first = json.loads(json.dumps(trajectory[0]))
    grpo_thor_env.cut_steps(trajectory, len(PROMPT) + 10)
    assert trajectory == [first]


def test_the_budget_mode_leaves_the_trajectory_alone():
    limits = thor_rollout.Limits(max_response_tokens=10)
    tir = thor_rollout.TirRollout(StubSource(), CharTokenizer(), list(PROMPT), frozenset({EOS}), limits)
    trajectory = [step(5, [1] * 20)]
    expected = json.loads(json.dumps(trajectory))
    asyncio.run(grpo_thor_env.ThorTirEnv.cut_trajectory(SimpleNamespace(limits=limits),
                                                        dict(thor=tir, trajectory=trajectory)))
    assert trajectory == expected


class FakeClient:
    def __init__(self, ids, finish):
        self.ids, self.finish, self.bodies = ids, finish, []
        self.client = self

    async def post(self, path, body, cast_to):
        self.bodies.append(body)
        choice = dict(token_ids=self.ids, finish_reason=self.finish,
                      logprobs=dict(content=[dict(logprob=-0.5) for _ in self.ids]))
        return SimpleNamespace(json=lambda: dict(id="r", created=1, choices=[choice]))


@pytest.mark.parametrize("finish, truncated", [("length", True), ("stop", False)])
def test_a_turn_is_truncated_exactly_when_the_server_hit_max_tokens(finish, truncated):
    limits = thor_rollout.Limits(max_response_tokens=10, max_sequence_tokens=len(PROMPT) + 40)
    tir = thor_rollout.TirRollout(StubSource(), CharTokenizer(), list(PROMPT), frozenset({EOS}), limits)
    client = FakeClient([65, 66, 67], finish)
    state = dict(thor=tir, client=client, model="policy", sampling_args={})
    env = SimpleNamespace(tokenizer=CharTokenizer(), increment_state_usage_from_response=lambda state, response: None)
    response = asyncio.run(grpo_thor_env.ThorTirEnv.get_model_response(env, state, []))
    message = response.message
    assert message.is_truncated is truncated
    assert message.finish_reason == ("length" if truncated else "stop")
    assert message.tokens.completion_ids == [65, 66, 67]
    # THOR's limit: each request may ask for max_response_length tokens, not only what is left of it.
    assert client.bodies[0]["max_tokens"] == 10


def closed_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}/run_code"  # nothing listens: the connection is refused


def test_a_sandbox_that_refuses_the_connection_is_thors_unknown_error():
    sandbox = grpo_thor_env.Sandbox(closed_url(), client_timeout=5, run_timeout=30, concurrency=1)
    assert asyncio.run(sandbox.run("print(1)")) == {"error": "unknown"}


def test_thor_observes_the_unknown_error_as_a_failed_execution():
    """With THOR's checkout: env_response on a refused sandbox gives THOR's observation and ends the sample."""
    root = os.environ.get("THOR_ROOT")
    if not root:
        pytest.skip("set THOR_ROOT to the owner's THOR checkout")
    pytest.importorskip("json5")
    from surogate._fork.thor import source as thor_source

    source = thor_source.load(root)
    tir = thor_rollout.TirRollout(source, CharTokenizer(), list(PROMPT), frozenset({EOS}), thor_rollout.Limits())
    tir.pending = "print(1)"
    sandbox = grpo_thor_env.Sandbox(closed_url(), client_timeout=5, run_timeout=30, concurrency=1)
    state = dict(thor=tir)
    (reply,) = asyncio.run(grpo_thor_env.ThorTirEnv.env_response(SimpleNamespace(sandbox=sandbox), [], state))
    assert reply.content == "\n```output\nUnknownError\n```\n"
    assert tir.passes == [0] and tir.done and tir.finish == "failed_execution"
    assert state["final_env_response"] == [reply]


def test_rounds_count_each_request_and_max_rounds_ends_the_rollout():
    """Opening fences without a block never execute; the max_rounds guard ends them, and thor_rounds counts them."""
    limits = thor_rollout.Limits(max_response_tokens=100, max_rounds=3)
    tir = thor_rollout.TirRollout(StubSource(), CharTokenizer(), list(PROMPT), frozenset({EOS}), limits)
    for expected in (1, 2, 3):
        assert not tir.done
        request = tir.request()
        assert request["stop"] == ["```"]
        assert tir.completion([65, 66], "stop", request["stop"]) is None
        assert tir.rounds == expected
    assert tir.done and tir.finish == "max_rounds"


def test_a_stop_string_round_that_reaches_the_budget_ends_the_rollout():
    limits = thor_rollout.Limits(max_response_tokens=4)
    tir = thor_rollout.TirRollout(StubSource(), CharTokenizer(), list(PROMPT), frozenset({EOS}), limits)
    request = tir.request()
    assert request["max_tokens"] == 4
    assert tir.completion([65, 66, 67, 68, 69], "stop", request["stop"]) is None  # the extra id is dropped
    assert tir.response_ids == [65, 66, 67, 68] and tir.rounds == 1
    assert tir.done and tir.finish == "budget"
