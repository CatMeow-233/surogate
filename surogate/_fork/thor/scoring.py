"""THOR's reward and per-sample filters for one finished rollout.

Reward. THOR scores a response with `verl.utils.reward_score._default_compute_score`
(math_verifier.compute_score for its data sources), imported here from the owner's
checkout at a configured path, unmodified. `math_verify` times its parsing and
verification out with `signal.alarm`, which only works on a process's main thread:
off the main thread `signal.signal` raises, `parse()` swallows it and returns `[]`,
and the verifier silently falls back to string comparison (THOR's LAUNCH_5090.md
section 2.2). A Verifiers rubric may run reward functions on threads, so every call
goes to a `spawn` process pool and runs on a worker's main thread. The workers import
only `verl/utils/reward_score` (its own modules and their imports: `math_verify`,
`jsonlines`); the heavy `verl/__init__.py` and `verl/utils/__init__.py` (torch, ray,
tensordict) are skipped by registering those two packages as empty namespaces over the
checkout's directories.

Filters. THOR's `generate_sequences` keeps a sample only when (training branch):

- every code execution passed: `execution_passes` is the mean of the per-call passes,
  stored in a `torch.long` tensor (so 0.5 truncates to 0), and must equal 1; a sample
  that ran no code has 1.0;
- the response is longer than `min_response_length` (150) tokens, counted by
  `get_eos_mask` (up to and including the first EOS);
- `check_abnormal_boxed_response` finds a non-empty `\\boxed{...}` in the last 100
  non-pad tokens.

`flags` computes the same three from the rollout's token ids. The response THOR scores
and filters is its re-tokenized text; here it is the sampled ids plus the observation
ids, whose decoded text is the same string up to the differences listed in
fork/docs/thor-grpo.md.
"""

from __future__ import annotations

import multiprocessing
import sys
import threading
import types
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_COMPUTE_SCORE = None


def _init_worker(root: str) -> None:
    global _COMPUTE_SCORE
    base = Path(root)
    for name, sub in (("verl", "verl"), ("verl.utils", "verl/utils")):
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [str(base / sub)]
            sys.modules[name] = package
    from verl.utils.reward_score import _default_compute_score

    _COMPUTE_SCORE = _default_compute_score


def _score(data_source: str, solution: str, ground_truth: Any, extra_info: Any, reward_type: str) -> tuple[float, bool]:
    """(score, ran on the main thread) in a pool worker."""
    assert _COMPUTE_SCORE is not None
    score = _COMPUTE_SCORE(data_source=data_source, solution_str=solution, ground_truth=ground_truth,
                           extra_info=extra_info, reward_type=reward_type)
    return float(score), threading.current_thread() is threading.main_thread()


def reward_pool(root: str | Path, workers: int) -> ProcessPoolExecutor:
    """A spawn pool whose workers have imported THOR's reward_score package."""
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=_init_worker, initargs=(str(Path(root).expanduser().resolve()),))


@dataclass(frozen=True)
class Flags:
    """THOR's per-sample filter inputs and results for one response."""

    valid_length: int        # tokens up to and including the first EOS (get_eos_mask)
    execution_pass: int      # THOR's truncated mean of per-call passes; 1 when no code ran
    length_ok: bool
    boxed_ok: bool
    code_ok: bool

    def excluded(self, filter_code: bool, filter_length: bool, filter_boxed: bool) -> bool:
        return ((filter_code and not self.code_ok) or (filter_length and not self.length_ok)
                or (filter_boxed and not self.boxed_ok))


def valid_length(response_ids: list[int], eos_ids: set[int]) -> int:
    for i, token in enumerate(response_ids):
        if token in eos_ids:
            return i + 1
    return len(response_ids)


def flags(source: Any, tokenizer: Any, response_ids: list[int], passes: list[int], eos_ids: set[int],
          min_response_length: int) -> Flags:
    length = valid_length(response_ids, eos_ids)
    # int() is THOR's torch.long conversion of the mean (vllm_rollout_spmd.py, end of _tir_generate).
    execution = int(sum(passes) / len(passes)) if passes else 1
    return Flags(
        valid_length=length,
        execution_pass=execution,
        length_ok=length > min_response_length,
        boxed_ok=source.boxed_ok(tokenizer, response_ids) if response_ids else False,
        code_ok=execution == 1,
    )


def solution_text(tokenizer: Any, response_ids: list[int], eos_ids: set[int]) -> str:
    """The string THOR's NaiveRewardManager scores: the response up to the first EOS, special tokens kept."""
    return tokenizer.decode(response_ids[:valid_length(response_ids, eos_ids)])
