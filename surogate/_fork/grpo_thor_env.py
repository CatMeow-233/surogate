"""THOR tool-integrated math rollouts as a Verifiers environment for native co-located GRPO (fork/docs/thor-grpo.md).

Use it as the orchestrator's environment by module path (Verifiers imports the env id
as a module name):

    env:
      - id: surogate._fork.grpo_thor_env
        args:
          thor_root: /path/to/thor_edit_exp      # the owner's checkout; code is loaded from it, not copied
          model_path: /path/to/Qwen2.5-Math-7B   # tokenizer (the policy's)
          data_files: [/path/to/code_rl_train.parquet]
          sandbox_url: http://127.0.0.1:8080/run_code

with `SUROGATE_GRPO_SAMPLE_EXCLUDE=1` in the orchestrator's environment so that the
`sample_exclude` metric this env writes takes effect (ledger T75), and, on the training
server path that a Qwen2 policy uses, `SUROGATE_GRPO_DETOK=incremental` (ledger T11):
every request carries the stop string "```". The full recipe, the measurements to run
on the card and the list of differences from THOR are in fork/docs/thor-grpo.md.

What a rollout does (rules from THOR's `_tir_generate`, applied per rollout on token
ids by `surogate._fork.thor.rollout.TirRollout`):

- prompt: THOR's plain-text template (default `tir_base_0309`) with `[PROMPT]`
  replaced by `prompt[1]['content']` of the dataset row, encoded without special
  tokens; rows whose prompt is longer than `max_prompt_length - 10` tokens are
  dropped, as THOR's `RLHFDataset` does;
- each model turn is one request with the raw token context (`"tokens"`, so no chat
  template is applied and nothing is re-tokenized), stop "```" while tool calls are
  left, and `max_tokens` equal to what is left of `max_response_length`; with
  `generate_past_cut=True`, THOR's limit instead: generation goes on until the sequence
  reaches `max_prompt_length + max_response_length`, executions past the cut count for
  the code filter, and the training trajectory is cut at `max_response_length`;
- the program is extracted from the decoded ids of that turn (not from the message
  content: the training-path server cuts the content before the stop string, which
  would leave THOR's `extract_program` with an open block and no program);
- programs run on SandboxFusion with THOR's request body and timeouts; the observation
  string is THOR's, encoded and appended to the context as prompt tokens (mask 0);
- reward: THOR's `_default_compute_score` on the response up to the first EOS,
  in spawned worker processes (main thread, so math_verify's SIGALRM timeouts work);
- per-sample exclusion (code failed, response <= 150 tokens, no `\\boxed` in the last
  100 tokens) is written as the `sample_exclude` metric; the group threshold and the
  kept-only baseline are applied by the orchestrator hooks of ledger T75.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import verifiers as vf

from surogate._fork.thor import rollout as thor_rollout
from surogate._fork.thor import scoring as thor_scoring
from surogate._fork.thor import source as thor_source


def _jsonable(value: Any) -> Any:
    """Parquet rows carry numpy scalars and arrays; the info column is stored as JSON."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def build_rows(frame: Any, template: str, tokenizer: Any, max_prompt_length: int) -> list[dict[str, Any]]:
    """Dataset rows from THOR's parquet columns (prompt, reward_model, data_source, extra_info)."""
    rows = []
    for record in frame.to_dict(orient="records"):
        record = _jsonable(record)
        text = template.replace("[PROMPT]", record["prompt"][1]["content"])
        if len(tokenizer.encode(text)) > max_prompt_length - 10:
            continue
        ground_truth = record["reward_model"]["ground_truth"]
        rows.append(dict(
            question=text,
            answer=str(ground_truth),
            info=json.dumps(dict(thor_prompt=text, ground_truth=ground_truth,
                                 data_source=record.get("data_source", ""), extra_info=record.get("extra_info"))),
        ))
    return rows


class Sandbox:
    """SandboxFusion client with THOR's request body, timeout and error mapping."""

    def __init__(self, url: str, client_timeout: float, run_timeout: int, concurrency: int):
        self.url, self.client_timeout, self.run_timeout = url, client_timeout, run_timeout
        self.concurrency = concurrency
        self._gate: asyncio.Semaphore | None = None

    def _post(self, code: str) -> dict:
        import requests

        body = {"code": code, "language": "python", "run_timeout": self.run_timeout,
                "compile_timeout": self.run_timeout}
        try:
            return requests.post(self.url, json=body, timeout=self.client_timeout).json()
        except Exception:  # THOR's send_request: any failure is {"error": "unknown"}
            return {"error": "unknown"}

    async def run(self, code: str) -> dict:
        if self._gate is None:
            self._gate = asyncio.Semaphore(self.concurrency)
        async with self._gate:
            return await asyncio.to_thread(self._post, code)


class ThorTirEnv(vf.MultiTurnEnv):
    """One THOR rollout per Verifiers rollout; see the module docstring."""

    def __init__(self, *, source: Any, tokenizer: Any, limits: thor_rollout.Limits, sandbox: Sandbox,
                 eos_ids: set[int], reward_workers: int, reward_type: str, filter_code: bool,
                 filter_length: bool, filter_boxed: bool, min_response_length: int, **kwargs: Any):
        super().__init__(**kwargs)
        self.source, self.tokenizer, self.limits, self.sandbox = source, tokenizer, limits, sandbox
        self.eos_ids = frozenset(eos_ids)
        self.reward_workers, self.reward_type = reward_workers, reward_type
        self.filter_code, self.filter_length, self.filter_boxed = filter_code, filter_length, filter_boxed
        self.min_response_length = min_response_length
        self._pool = None

    def pool(self):
        if self._pool is None:
            self._pool = thor_scoring.reward_pool(self.source.root, self.reward_workers)
        return self._pool

    async def in_pool(self, fn: Any, *args: Any) -> Any:
        """Run fn(*args) in the reward pool; a broken pool (a worker died) is rebuilt and the call retried once."""
        loop = asyncio.get_running_loop()
        pool = self.pool()
        try:
            return await loop.run_in_executor(pool, fn, *args)
        except BrokenProcessPool:
            if self._pool is pool:  # the first call to see this pool broken replaces it
                self.logger.warning("THOR reward pool broken (a worker process died); rebuilding it, retrying once")
                self._pool = None
                pool.shutdown(wait=False, cancel_futures=True)
            return await loop.run_in_executor(self.pool(), fn, *args)

    async def setup_state(self, state: vf.State) -> vf.State:
        info = state["info"]
        prompt_ids = self.tokenizer.encode(info["thor_prompt"], add_special_tokens=False)
        state["thor"] = thor_rollout.TirRollout(self.source, self.tokenizer, prompt_ids, self.eos_ids, self.limits)
        return state

    async def get_model_response(self, state: vf.State, prompt: vf.Messages, client: Any = None,
                                 model: str | None = None, tool_defs: Any = None,
                                 sampling_args: vf.SamplingArgs | None = None) -> vf.Response:
        import httpx

        tir: thor_rollout.TirRollout = state["thor"]
        request = tir.request()
        client = client if client is not None else state["client"]
        model = model or state["model"]
        args = dict(sampling_args or state.get("sampling_args") or {})
        extra = args.pop("extra_body", None) or {}
        for key in ("max_tokens", "max_completion_tokens", "stop", "n", "logprobs", "top_logprobs", "tools"):
            args.pop(key, None)
        body = {k: v for k, v in {**args, **extra}.items() if v is not None}
        body.update(model=model, messages=[{"role": "user", "content": ""}], tokens=request["prompt_ids"],
                    max_tokens=request["max_tokens"], stop=request["stop"], logprobs=True, return_token_ids=True)
        if request["stop"] is None:
            body.pop("stop")
        raw = await client.client.post("/chat/completions/tokens", body=body, cast_to=httpx.Response)
        data = raw.json()
        choice = data["choices"][0]
        ids = [int(t) for t in choice["token_ids"]]
        logprobs = [float(c["logprob"]) for c in (choice.get("logprobs") or {}).get("content") or []]
        if len(logprobs) != len(ids):
            raise vf.Error(f"server returned {len(ids)} token ids and {len(logprobs)} logprobs")
        finish = choice.get("finish_reason") or "stop"
        tir.completion(ids, finish, request["stop"])
        text = self.tokenizer.decode(ids, skip_special_tokens=False)
        n_prompt = len(request["prompt_ids"])
        response = vf.Response(
            id=data.get("id") or uuid.uuid4().hex, created=int(data.get("created") or time.time()), model=model,
            usage=vf.Usage(prompt_tokens=n_prompt, reasoning_tokens=0, completion_tokens=len(ids),
                           total_tokens=n_prompt + len(ids)),
            message=vf.ResponseMessage(
                content=text, finish_reason="length" if finish == "length" else "stop",
                is_truncated=finish == "length",
                tokens=vf.ResponseTokens(prompt_ids=list(request["prompt_ids"]), prompt_mask=[0] * n_prompt,
                                         completion_ids=ids, completion_mask=[1] * len(ids),
                                         completion_logprobs=logprobs)),
        )
        self.increment_state_usage_from_response(state, response)
        return response

    async def env_response(self, messages: vf.Messages, state: vf.State, **kwargs: Any) -> vf.Messages:
        tir: thor_rollout.TirRollout = state["thor"]
        text = ""
        if tir.pending is not None:
            text = tir.observation(await self.sandbox.run(tir.pending))
        reply = [vf.UserMessage(content=text)]
        if tir.done:
            state["final_env_response"] = reply
        return reply

    @vf.stop
    async def thor_finished(self, state: vf.State) -> bool:
        tir = state.get("thor")
        return tir is not None and tir.done and tir.pending is None

    @vf.cleanup
    async def cut_trajectory(self, state: vf.State) -> None:
        """With THOR's limit, train only the first max_response_tokens of the response, as THOR does."""
        tir = state.get("thor")
        if tir is not None and self.limits.max_sequence_tokens > 0:
            cut_steps(state["trajectory"], len(tir.prompt_ids) + self.limits.max_response_tokens)

    async def scored(self, state: vf.State) -> dict[str, float]:
        """Reward, filter results and counters of a finished rollout, computed once."""
        if "thor_scores" in state:
            return state["thor_scores"]
        tir: thor_rollout.TirRollout = state["thor"]
        info = state["info"]
        # THOR filters by length and boxed answer and scores the response cut to max_response_length;
        # the code filter sees every execution (with THOR's limit, also those after the cut).
        trained = tir.trained_ids
        flags = thor_scoring.flags(self.source, self.tokenizer, trained, tir.passes, set(self.eos_ids),
                                   self.min_response_length)
        before_cut = thor_scoring.flags(self.source, self.tokenizer, trained, tir.passes[:tir.passes_before_cut],
                                        set(self.eos_ids), self.min_response_length)
        solution = thor_scoring.solution_text(self.tokenizer, trained, set(self.eos_ids))
        reward, main_thread = await self.in_pool(
            thor_scoring._score, info.get("data_source", ""), solution, info["ground_truth"],
            info.get("extra_info"), self.reward_type)
        if not main_thread:
            raise RuntimeError("THOR reward ran off a worker's main thread; math_verify timeouts would not fire")
        state["thor_scores"] = dict(
            reward=reward,
            sample_exclude=float(flags.excluded(self.filter_code, self.filter_length, self.filter_boxed)),
            thor_code_ok=float(flags.code_ok), thor_length_ok=float(flags.length_ok),
            thor_boxed_ok=float(flags.boxed_ok), thor_tool_calls=float(tir.tool_calls),
            thor_rounds=float(tir.rounds), thor_response_tokens=float(flags.valid_length),
            thor_reached_cut=float(len(tir.response_ids) >= self.limits.max_response_tokens),
            thor_untrained_tokens=float(len(tir.response_ids) - len(trained)),
            thor_code_ok_changed_by_cut=float(flags.code_ok != before_cut.code_ok),
        )
        return state["thor_scores"]


def cut_steps(trajectory: list, limit: int) -> None:
    """Cut a rollout's trajectory in place to its first `limit` tokens (prompt + response).

    A step whose context already reaches the limit is dropped with every later one (the
    cut fell in an observation, which is masked); the step that crosses it keeps the
    completion tokens before it. The steps carry no routed-experts rows (the requests
    are built here without them).
    """
    for index, step in enumerate(trajectory):
        tokens = step["tokens"]
        room = limit - len(tokens["prompt_ids"])
        if room <= 0:
            del trajectory[index:]
            return
        if len(tokens["completion_ids"]) > room:
            for key in ("completion_ids", "completion_mask", "completion_logprobs"):
                tokens[key] = list(tokens[key])[:room]
            tokens["is_truncated"] = True
            step["is_truncated"] = True


def _check_group_threshold(source: Any, logger: Any) -> None:
    """THOR's group threshold is filter_ratio; here it is SUROGATE_GRPO_SAMPLE_EXCLUDE_MIN_KEPT (ledger T75)."""
    from surogate._fork import grpo_sample_exclude

    raw = os.environ.get(grpo_sample_exclude.MIN_KEPT, "0.5").strip()
    try:
        fraction = float(raw)
    except ValueError:
        return  # the orchestrator hook raises on it
    if fraction != source.filter_ratio:
        logger.warning(f"THOR's filter_ratio is {source.filter_ratio}, but {grpo_sample_exclude.MIN_KEPT}={raw}: "
                       f"the group threshold follows {grpo_sample_exclude.MIN_KEPT}, not THOR's source")


def _rubric(env_ref: list) -> vf.Rubric:
    def metric(name: str):
        async def fn(state, **kwargs) -> float:
            return (await env_ref[0].scored(state))[name]

        fn.__name__ = name
        return fn

    names = ["sample_exclude", "thor_code_ok", "thor_length_ok", "thor_boxed_ok", "thor_tool_calls",
             "thor_rounds", "thor_response_tokens", "thor_reached_cut", "thor_untrained_tokens",
             "thor_code_ok_changed_by_cut"]
    reward = metric("reward")
    reward.__name__ = "thor_reward"
    return vf.Rubric(funcs=[reward, *(metric(n) for n in names)], weights=[1.0] + [0.0] * len(names))


def load_environment(
    thor_root: str,
    model_path: str,
    data_files: str | list[str],
    sandbox_url: str = "http://127.0.0.1:8080/run_code",
    template_type: str = "tir_base_0309",
    max_prompt_length: int = 800,
    max_response_length: int = 3200,
    max_tool_calls: int = 5,
    max_rounds: int = 0,
    sandbox_concurrency: int | None = None,
    sandbox_client_timeout: float | None = None,
    sandbox_run_timeout: int | None = None,
    reward_workers: int = 4,
    reward_type: str = "default",
    filter_code: bool = True,
    filter_length: bool = True,
    filter_boxed: bool = True,
    min_response_length: int | None = None,
    generate_past_cut: bool = False,
    num_examples: int = -1,
    **kwargs: Any,
) -> vf.Environment:
    """THOR TIR environment. Defaults are THOR's run_code_grpo.sh values; `None` means "read from THOR's source".

    `generate_past_cut` (default False) picks the length rule of `TirRollout`: False stops
    at `max_response_length` (no tokens generated past it; the kept set can differ from
    THOR's); True is THOR's limit of `max_prompt_length + max_response_length` (THOR's
    kept set; more generated tokens, which are not trained on).
    """
    import pandas as pd
    from datasets import Dataset
    from transformers import AutoTokenizer

    source = thor_source.load(thor_root)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    files = [data_files] if isinstance(data_files, str) else list(data_files)
    frame = pd.concat([pd.read_parquet(Path(f).expanduser()) for f in files], ignore_index=True)
    rows = build_rows(frame, source.template(template_type), tokenizer, max_prompt_length)
    if num_examples > 0:
        rows = rows[:num_examples]
    if not rows:
        raise ValueError("no THOR dataset row fits max_prompt_length")
    eos = {tokenizer.eos_token_id} - {None}
    config_eos = json.loads((Path(model_path).expanduser() / "config.json").read_text()).get("eos_token_id")
    eos |= set(config_eos if isinstance(config_eos, list) else [config_eos]) - {None}
    env_ref: list = []
    env = ThorTirEnv(
        source=source, tokenizer=tokenizer,
        limits=thor_rollout.Limits(max_response_tokens=max_response_length, max_tool_calls=max_tool_calls,
                                   stop_after_failure=filter_code, max_rounds=max_rounds,
                                   max_sequence_tokens=max_prompt_length + max_response_length
                                   if generate_past_cut else 0),
        sandbox=Sandbox(sandbox_url,
                        source.client_timeout if sandbox_client_timeout is None else sandbox_client_timeout,
                        source.run_timeout if sandbox_run_timeout is None else sandbox_run_timeout,
                        source.sandbox_threads if sandbox_concurrency is None else sandbox_concurrency),
        eos_ids=eos, reward_workers=reward_workers, reward_type=reward_type,
        filter_code=filter_code, filter_length=filter_length, filter_boxed=filter_boxed,
        min_response_length=source.min_response_length if min_response_length is None else min_response_length,
        dataset=Dataset.from_list(rows), rubric=_rubric(env_ref), max_turns=-1, **kwargs,
    )
    env_ref.append(env)
    _check_group_threshold(source, env.logger)
    return env
