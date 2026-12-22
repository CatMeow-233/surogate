"""One THOR tool-integrated rollout as token-level state (no I/O).

THOR's `_tir_generate` (thor_edit_exp, verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py)
runs the whole batch in synchronous rounds through vLLM with the stop string "```":

1. A round that ends on the stop string (`_python_execution`) and whose text holds a
   complete code block (`_detect_tool`, which reads only that round's text) runs the
   program on SandboxFusion and appends the formatted observation
   (`postproc_observation`) to the response; the observation is masked out of the loss.
2. A round that ends on the stop string without a complete block (the opening fence)
   continues in the next round with nothing appended.
3. Anything else (EOS, length) ends the sample.
4. In training a sample whose execution failed is not continued.
5. After 5 rounds with an execution the stop string is dropped, so the model writes to
   EOS.
6. The response is cut to `max_response_length` (3200) tokens at the end.

This class keeps the same rules per rollout, on token ids. It never re-tokenizes:
the context of each request is the prompt ids, every sampled id, and the ids of each
observation string; the masks follow from which list a token came from. Differences
from THOR (each consequence of keeping sampled ids, or of running per rollout instead
of per batch) are listed in fork/docs/thor-grpo.md.

The limit of rule 5 counts this rollout's own executions. THOR's counter
(`num_llm_calls_available`) is shared by the batch and decremented once per round in
which any sample executed, so in THOR a sample can reach the no-stop round with fewer
than 5 of its own calls.

Rule 6 has two modes (`Limits.max_sequence_tokens`):

- 0 (default), a budget: each request asks for at most the tokens left of
  `max_response_length`, an observation is cut to what is left, and the rollout ends at
  the budget. Generation stops at the cut, so no execution after it happens. THOR does
  not stop there (see the next mode); a sample whose first failed execution would come
  after the cut is excluded by THOR's code filter and kept here, so the kept set can
  differ from THOR's. The `thor_reached_cut` metric counts the rollouts this can affect.
- > 0, THOR's limit: THOR ends a sample only when its whole sequence is longer than
  `prompt_length + response_length` (`_tir_generate`, after each round), and each
  round's `max_tokens` is `response_length` within vLLM's `max_model_len` of the same
  sum. With `max_sequence_tokens` set to that sum the rollout runs the same way:
  executions after the cut happen and count for the code filter. What THOR trains on,
  filters by length and `\\boxed`, and scores is the response cut to
  `max_response_length` (`trained_ids`); the environment cuts the training trajectory
  there too. One edge differs: a sequence of exactly the limit ends here, where THOR
  would send a prompt of `max_model_len` tokens.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Limits:
    max_response_tokens: int = 3200     # THOR max_gen_length (data.max_response_length)
    max_tool_calls: int = 5             # THOR max_interaction_round / num_llm_calls_available
    stop_after_failure: bool = True     # THOR filter_code in training: a failed execution ends the sample
    max_rounds: int = 0                 # 0: unbounded, as THOR; a guard against endless opening fences
    max_sequence_tokens: int = 0        # 0: stop at max_response_tokens; > 0: THOR's prompt_length + response_length


@dataclass
class TirRollout:
    """State of one rollout. `request` -> `completion` -> (`observation`)* until `done`."""

    source: Any
    tokenizer: Any
    prompt_ids: list[int]
    eos_ids: frozenset[int]
    limits: Limits = Limits()
    response_ids: list[int] = field(default_factory=list)
    passes: list[int] = field(default_factory=list)
    passes_before_cut: int = 0  # passes[:passes_before_cut] are of programs written before max_response_tokens
    tool_calls: int = 0
    rounds: int = 0
    done: bool = False
    finish: str | None = None   # "eos", "length", "budget", "failed_execution", "max_rounds"
    pending: str | None = None  # program to execute before the next request

    def remaining(self) -> int:
        """Tokens that may still be appended to the response."""
        if self.limits.max_sequence_tokens > 0:
            return self.limits.max_sequence_tokens - len(self.prompt_ids) - len(self.response_ids)
        return self.limits.max_response_tokens - len(self.response_ids)

    @property
    def trained_ids(self) -> list[int]:
        """The response THOR trains on, filters by length and boxed answer, and scores."""
        return self.response_ids[: self.limits.max_response_tokens]

    def stop(self) -> list[str] | None:
        """THOR drops the stop list once the tool calls are used up (and with max_tool_calls 0)."""
        return list(self.source.stop) if self.tool_calls < self.limits.max_tool_calls else None

    def request(self) -> dict[str, Any]:
        assert not self.done and self.pending is None and self.remaining() > 0
        # THOR's per-round max_tokens is response_length; the budget mode never has more left than that.
        max_tokens = min(self.remaining(), self.limits.max_response_tokens)
        return dict(prompt_ids=self.prompt_ids + self.response_ids, max_tokens=max_tokens, stop=self.stop())

    def completion(self, ids: list[int], finish_reason: str, stop: list[str] | None) -> str | None:
        """Record one round's sampled ids. Returns the program to run, or None."""
        assert not self.done and self.pending is None
        ids = list(ids)[: self.remaining()]
        self.response_ids += ids
        self.rounds += 1
        eos = bool(ids) and ids[-1] in self.eos_ids
        # The server reports "stop" both for an EOS token and for a stop string; THOR's
        # _python_execution(finish_reason, stop_reason) is True only for the stop string.
        stop_reason = stop[0] if (stop and finish_reason == "stop" and not eos) else None
        if not self.source.python_execution(finish_reason, stop_reason):
            self._end("eos" if eos else str(finish_reason))
            return None
        if self.remaining() <= 0:
            self._end("budget")
            return None
        text = self.tokenizer.decode(ids, skip_special_tokens=False)
        found, _, program, _ = self.source.detect_tool(text)
        if found:
            import json5  # THOR: call_list.append(json5.loads(x)['code'])

            self.pending = json5.loads(program)["code"]
            return self.pending
        if self.limits.max_rounds and self.rounds >= self.limits.max_rounds:
            self._end("max_rounds")
        return None

    def observation(self, sandbox_result: dict) -> str:
        """Record the SandboxFusion result of the pending program; returns the observation string."""
        assert self.pending is not None
        self.pending = None
        text, passed = self.source.postproc_observation(self.source.sandbox_postproc(sandbox_result))
        self.tool_calls += 1
        self.passes.append(int(passed))
        if len(self.response_ids) < self.limits.max_response_tokens:
            self.passes_before_cut = len(self.passes)
        ids = self.tokenizer.encode(text, add_special_tokens=False)[: self.remaining()]
        self.response_ids += ids
        if not passed and self.limits.stop_after_failure:
            # THOR appends the EOS text to every response whose last round did not end on
            # length, this one included. Such a sample is excluded from training; the EOS
            # is kept here only so that its filter inputs (length, boxed window) are THOR's.
            # No later turn follows, so these ids never reach a training sample.
            if self.remaining() > 0:
                self.response_ids.append(min(self.eos_ids))
            self._end("failed_execution")
        elif self.remaining() <= 0:
            self._end("budget")
        elif self.limits.max_rounds and self.rounds >= self.limits.max_rounds:
            self._end("max_rounds")
        return text

    def _end(self, reason: str) -> None:
        self.done, self.finish = True, reason
