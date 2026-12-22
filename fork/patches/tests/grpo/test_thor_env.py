"""THOR tool-integrated rollouts through surogate's training-path rollout server (fork/docs/thor-grpo.md).

Golden test against THOR itself. THOR's `vLLMRollout._tir_generate` (with
`_get_prompts_and_indices` and `_tokenize_and_find_mask_token_indices`) is executed
from the owner's checkout with a scripted engine that returns each round's text the
way vLLM does (stop string included, EOS not); its output is the response ids, the
observation mask and the execution passes. The port then runs the same rounds end to
end: `load_environment` on a parquet file, Verifiers' `run_rollout`, HTTP to a real
`SharedModelServer` whose fake trainer replays THOR's model tokens by position, a local
SandboxFusion stand-in that runs the programs with the same interpreter, reward in
spawned workers, and the orchestrator's `interleave_rollout`. The training sample's ids
and mask must equal THOR's, token for token.

The tokenizer has one token per character, so THOR's re-tokenization of its response
text is the identity and the comparison is exact; with a BPE tokenizer THOR trains on
re-tokenized ids that were never sampled, which is the difference the
port removes, not one it should reproduce.

Needs THOR_ROOT (the owner's checkout) and THOR's runtime imports `json5`,
`jsonlines` and `math_verify`; skips without them.
"""

from __future__ import annotations

import ast
import asyncio
import copy
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verifiers")
pytest.importorskip("tokenizers")
for _module in ("json5", "jsonlines", "math_verify", "pyarrow"):
    pytest.importorskip(_module)

THOR_ROOT = os.environ.get("THOR_ROOT")
if not THOR_ROOT:
    pytest.skip("set THOR_ROOT to the owner's THOR checkout", allow_module_level=True)

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

from surogate._fork import grpo_thor_env  # noqa: E402
from surogate._fork.thor import scoring  # noqa: E402
from surogate._fork.thor import source as thor_source  # noqa: E402
from surogate.grpo.orchestrator.trajectories import interleave_rollout  # noqa: E402
from surogate.grpo.shared_model import SharedModelServer  # noqa: E402

EOS = "<|endoftext|>"
QUESTION = "What is 1+1?"


def char_tokenizer() -> PreTrainedTokenizerFast:
    chars = [chr(c) for c in range(32, 127)] + ["\n", "\t"]
    vocab = {EOS: 0, "<unk>": 1, **{c: i + 2 for i, c in enumerate(chars)}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
    tok.decoder = decoders.Fuse()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token=EOS, pad_token=EOS, unk_token="<unk>",
                                   clean_up_tokenization_spaces=False)
    fast.add_special_tokens({"eos_token": EOS})
    return fast


def run_program(code: str, timeout: int) -> dict:
    """SandboxFusion's run_result for a Python program (the fields THOR reads)."""
    try:
        done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=timeout)
        return {"status": "Success", "run_result": {"status": "Finished", "return_code": done.returncode,
                                                    "stdout": done.stdout, "stderr": done.stderr}}
    except subprocess.TimeoutExpired:
        return {"status": "Failed", "run_result": {"status": "TimeLimitExceeded", "return_code": None,
                                                   "stdout": "", "stderr": ""}}


class Sandbox:
    def __init__(self):
        calls = self.calls = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append(body)
                data = json.dumps(run_program(body["code"], body["run_timeout"])).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_port}/run_code"

    def close(self):
        self.http.shutdown()
        self.http.server_close()


def thor_tir_generate(tokenizer, prompt_ids, rounds, num_llm_calls, response_length, sandbox_url):
    """THOR's _tir_generate on one sample with a scripted engine; returns (ids, mask, execution_pass)."""
    path = Path(THOR_ROOT) / thor_source.ROLLOUT_FILE
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    import json5

    ns = {"copy": copy, "json": json, "json5": json5, "torch": torch, "Tuple": tuple}
    exec(thor_source._top_level(tree, src, ["OBS_START", "OBS_END", "extract_program", "_detect_tool"]), ns)
    methods = [thor_source._method(tree, thor_source.ROLLOUT_CLASS, name) for name in
               ("_get_prompts_and_indices", "_tokenize_and_find_mask_token_indices", "_tir_generate",
                "code_interpreter_batch_call", "send_request")]
    body = "\n\n".join(thor_source._segment(src, m) for m in methods)
    exec("from concurrent.futures import ThreadPoolExecutor, as_completed\nimport requests\n"
         "class Rollout:\n" + "\n".join("    " + line for line in body.splitlines()), ns)
    script = list(rounds)

    class Engine:
        def generate(self, prompts, sampling_params, use_tqdm=False):
            out = []
            for i, _ in enumerate(prompts):
                text, finish, stop = script.pop(0)
                out.append(SimpleNamespace(request_id=str(i), outputs=[SimpleNamespace(
                    text=text, finish_reason=finish, stop_reason=stop)]))
            return out

    ro = ns["Rollout"]()
    ro.tokenizer = tokenizer
    ro.inference_engine = Engine()
    flags = dict(filter_code=True, use_remote_code=True)
    ro.config = SimpleNamespace(num_llm_calls_available=num_llm_calls, prompt_length=800,
                                response_length=response_length, sandbox_url=sandbox_url,
                                get=lambda key, default=None: flags.get(key, default))
    params = SimpleNamespace(n=1, detokenize=False, include_stop_str_in_output=False, stop=None)
    ids, masks, passes = ro._tir_generate(prompts=[{"prompt_token_ids": prompt_ids}], sampling_params=params)
    assert not script, "THOR consumed fewer rounds than scripted"
    return list(ids[0]), [int(m) for m in masks[0].tolist()], int(passes[0])


class ReplayTrainer:
    """Fake trainer: at response position i the logits peak on the id THOR's response has there."""

    def __init__(self, vocab, prompt_len):
        self.batch_size, self.seq_length = 1, 4096
        self.vocab, self.prompt_len = vocab, prompt_len
        self.ids, self.mask = [], []
        self.asked = []

    def get_shared_base_weights(self):
        return dict(w=torch.zeros(8, dtype=torch.bfloat16))

    def next_token_logits(self, inputs, positions):
        i = int(positions[0]) + 1 - self.prompt_len
        self.asked.append(i)
        logits = np.zeros((1, self.vocab), dtype=np.float32)
        if 0 <= i < len(self.ids) and self.mask[i] == 1:
            logits[0, self.ids[i]] = 30.0
        else:  # asked for a position that is an observation or past the end: emit EOS, the test then fails
            logits[0, 0] = 30.0
        return logits


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tokenizer = char_tokenizer()
    root = tmp_path_factory.mktemp("thor_env")
    model = root / "model"
    tokenizer.save_pretrained(model)
    # No model_type: with "qwen2" AutoTokenizer would rebuild the tokenizer as Qwen2Tokenizer.
    (model / "config.json").write_text(json.dumps(dict(eos_token_id=0, vocab_size=len(tokenizer))))
    import pandas as pd

    data = root / "train.parquet"
    pd.DataFrame([dict(prompt=[dict(role="system", content=""), dict(role="user", content=QUESTION)],
                       reward_model=dict(ground_truth="2"), data_source="math", extra_info=dict(index=0))]
                 ).to_parquet(data)
    sandbox = Sandbox()
    source = thor_source.load(THOR_ROOT)
    prompt_ids = tokenizer.encode(source.template("tir_base_0309").replace("[PROMPT]", QUESTION),
                                  add_special_tokens=False)
    trainer = ReplayTrainer(len(tokenizer), len(prompt_ids))
    server = SharedModelServer(trainer, tokenizer, dict(vocab_size=len(tokenizer)),
                               dict(host="127.0.0.1", port=0, model="policy", max_context=4096,
                                    max_concurrency=2, eos_token_id=[0]))
    server.publish("policy", [], 0)
    yield SimpleNamespace(tokenizer=tokenizer, model=model, data=data, sandbox=sandbox, server=server,
                          trainer=trainer, prompt_ids=prompt_ids, source=source)
    server.close()
    sandbox.close()


def port_rollout(world, rounds_ids_mask, **env_args):
    from openai import AsyncOpenAI
    from verifiers.clients import OpenAIChatCompletionsClient

    ids, mask = rounds_ids_mask
    world.trainer.ids, world.trainer.mask, world.trainer.asked = ids, mask, []
    env = grpo_thor_env.load_environment(thor_root=THOR_ROOT, model_path=str(world.model),
                                         data_files=[str(world.data)], sandbox_url=world.sandbox.url,
                                         reward_workers=1, **env_args)
    row = env.get_dataset()[0]
    client = OpenAIChatCompletionsClient(AsyncOpenAI(
        base_url=f"http://127.0.0.1:{world.server.http.server_port}/v1", api_key="unused"))

    from surogate.grpo.orchestrator.vf_utils import run_group

    async def go():  # the orchestrator's call, with its required state columns (trajectory, sampling_args)
        return await run_group(env, client, "policy", dict(row), 1, dict(temperature=0.0))

    try:
        (output,) = asyncio.run(go())
    finally:
        if env._pool is not None:
            env._pool.shutdown()
    return output


SCENARIOS = {
    "text_only": ([("The answer is \\boxed{2}.", "stop", None)], 5, 3200),
    "opening_fence_then_code": ([
        ("Let me compute.\n```", "stop", "```"),
        ("python\nprint(1+1)\n```", "stop", "```"),
        ("\nSo the answer is \\boxed{2}.", "stop", None)], 5, 3200),
    "tool_calls_used_up": ([
        ("First\n```python\nprint(3)\n```", "stop", "```"),
        ("Then\n```python\nprint(4)\n```", "stop", "```"),
        ("```python\nprint(5)\n```\nNo more tools: \\boxed{2}", "stop", None)], 2, 3200),
    "length": ([("I am still thinking about it", "length", None)], 5, 28),
    # 26 model tokens, then an 18-token observation cut at the 40-token budget. THOR keeps
    # generating and cuts afterwards; its tokens after the cut are dropped, its masked
    # observation tail is never trained on.
    "budget_cuts_observation": ([
        ("x\n```python\nprint(1+1)\n```", "stop", "```"),
        ("past the budget", "stop", None)], 5, 40),
    # As above, but THOR's second round runs a program that fails, after the cut: THOR's code
    # filter excludes the sample. Only generate_past_cut=True runs that program.
    "late_failure_past_cut": ([
        ("x\n```python\nprint(1+1)\n```", "stop", "```"),
        ("y\n```python\nraise ValueError('late')\n```", "stop", "```")], 5, 40),
    "failed_execution": ([("Try\n```python\nraise ValueError('boom')\n```", "stop", "```")], 5, 3200),
    "empty_stdout": ([("Try\n```python\nx = 2\n```", "stop", "```")], 5, 3200),
}


@pytest.mark.parametrize("past_cut", [False, True], ids=["budget", "thor_limit"])
@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_training_sample_equals_thor(world, name, past_cut):
    rounds, calls, response_length = SCENARIOS[name]
    thor_ids, thor_mask, thor_pass = thor_tir_generate(world.tokenizer, world.prompt_ids, rounds, calls,
                                                       response_length, world.sandbox.url)
    # The policy replays THOR's whole response, before THOR cuts it to response_length.
    full_ids, full_mask, _ = thor_tir_generate(world.tokenizer, world.prompt_ids, rounds, calls, 4000,
                                               world.sandbox.url)
    assert full_ids[:len(thor_ids)] == thor_ids and full_mask[:len(thor_mask)] == thor_mask
    output = port_rollout(world, (full_ids, full_mask), max_tool_calls=calls, max_response_length=response_length,
                          generate_past_cut=past_cut)
    assert output["error"] is None, output["error"]
    samples = interleave_rollout(output)
    assert samples is not None and len(samples) == 1  # the extension property held across every turn
    sample = samples[0]
    assert sample.prompt_ids == world.prompt_ids
    n = len(sample.completion_ids)
    metrics = output["metrics"]
    past = len(full_ids) - len(thor_ids)  # tokens THOR generated after its cut
    assert metrics["thor_reached_cut"] == float(past > 0 or len(thor_ids) == response_length)
    assert metrics["thor_untrained_tokens"] == (float(past) if past_cut else 0.0)
    if name in ("budget_cuts_observation", "late_failure_past_cut"):
        assert len(thor_ids) == 40 and sample.completion_ids == thor_ids[:n] and n == 26
        assert all(sample.completion_mask) and not any(thor_mask[n:])
    if name == "late_failure_past_cut":
        assert thor_pass == 0  # THOR: the program after the cut failed, the sample is excluded
        # With THOR's limit the port sees that execution too; the budget stops before it.
        assert metrics["thor_code_ok"] == (0.0 if past_cut else 1.0)
        assert metrics["thor_code_ok_changed_by_cut"] == (1.0 if past_cut else 0.0)
        assert metrics["thor_tool_calls"] == (2.0 if past_cut else 1.0)
    elif name == "budget_cuts_observation":
        assert metrics["thor_code_ok"] == 1.0 and thor_pass == 1
    elif name in ("failed_execution", "empty_stdout"):
        # THOR stops the sample after the failed call; its observation and EOS follow no model turn,
        # so they are in no training sample. The sample is excluded anyway.
        assert sample.completion_ids == thor_ids[:n] and thor_mask[n:] and not any(thor_mask[n:-1])
        assert metrics["sample_exclude"] == 1.0 and metrics["thor_code_ok"] == 0.0 and thor_pass == 0
    else:
        assert sample.completion_ids == thor_ids
        assert [int(m) for m in sample.completion_mask] == thor_mask
        assert metrics["thor_code_ok"] == float(thor_pass == 1)
    if name != "late_failure_past_cut":
        assert metrics["thor_code_ok_changed_by_cut"] == 0.0
    # The replayed policy was only ever asked for model positions.
    assert all(full_mask[i] == 1 for i in world.trainer.asked if i < len(full_mask))

    # Reward: THOR's scorer on THOR's response, in this process's main thread.
    valid = scoring.valid_length(thor_ids, {0})
    with pytest.MonkeyPatch.context() as patch:
        for key in [k for k in sys.modules if k == "verl" or k.startswith("verl.")]:
            patch.delitem(sys.modules, key)
        scoring._init_worker(THOR_ROOT)
        expected = scoring._COMPUTE_SCORE(data_source="math", solution_str=world.tokenizer.decode(thor_ids[:valid]),
                                          ground_truth="2", extra_info=dict(index=0), reward_type="default")
        for key in [k for k in sys.modules if k == "verl" or k.startswith("verl.")]:
            sys.modules.pop(key)
    assert output["reward"] == expected
    assert metrics["thor_response_tokens"] == valid
    if name in ("text_only", "opening_fence_then_code", "tool_calls_used_up"):
        assert output["reward"] == 1.0 and metrics["sample_exclude"] == 1.0  # 1.0: shorter than 150 tokens
        assert metrics["thor_length_ok"] == 0.0 and metrics["thor_boxed_ok"] == 1.0


def test_closing_fence_is_cut_from_the_server_content(world):
    """The training-path server cuts the content before the stop string; the port must not read it."""
    import requests

    text = "python\nprint(1+1)\n```"
    ids = world.tokenizer.encode(text, add_special_tokens=False)
    world.trainer.ids, world.trainer.mask = ids, [1] * len(ids)
    url = f"http://127.0.0.1:{world.server.http.server_port}/v1/chat/completions/tokens"
    body = dict(model="policy", tokens=world.prompt_ids, max_tokens=64, stop=["```"], temperature=0, logprobs=True)
    choice = requests.post(url, json=body, timeout=30).json()["choices"][0]
    assert choice["message"]["content"] == "python\nprint(1+1)\n"
    assert choice["token_ids"] == ids and choice["finish_reason"] == "stop"
    detect = world.source.detect_tool
    assert detect(choice["message"]["content"])[0] is False  # extract_program: block still open
    assert detect(world.tokenizer.decode(choice["token_ids"]))[2] == json.dumps({"code": "print(1+1)\n"})


def test_sandbox_request_is_thors(world):
    world.sandbox.calls.clear()
    rounds = SCENARIOS["opening_fence_then_code"][0]
    ids, mask, _ = thor_tir_generate(world.tokenizer, world.prompt_ids, rounds, 5, 3200, world.sandbox.url)
    thor_call = world.sandbox.calls[-1]
    world.sandbox.calls.clear()
    port_rollout(world, (ids, mask))
    assert world.sandbox.calls == [thor_call]
    assert thor_call == {"code": "print(1+1)\n", "language": "python", "run_timeout": 30, "compile_timeout": 30}


def test_reward_runs_on_a_worker_main_thread():
    """math_verify's SIGALRM timeouts work in the pool and not on a thread."""
    pool = scoring.reward_pool(THOR_ROOT, 1)
    try:
        def score(solution, gt):
            return pool.submit(scoring._score, "math", solution, gt, None, "default").result(timeout=120)

        assert score("so \\boxed{\\frac{1}{2}}" + EOS, "0.5") == (1.0, True)
        assert score("so \\boxed{2\\sqrt{3}}" + EOS, "\\sqrt{12}") == (1.0, True)
        # sympy cannot finish this comparison; math_verify's alarm (5 s) fires and the score is 0.
        assert score("so \\boxed{9^{9^{9^{9}}}}" + EOS, "1") == (0.0, True)
        off_main = pool.submit(_score_on_a_thread, "so \\boxed{2\\sqrt{3}}" + EOS, "\\sqrt{12}").result(timeout=120)
        assert off_main == 0.0  # the trap the pool avoids: string fallback only
    finally:
        pool.shutdown()


def _score_on_a_thread(solution, gt):
    out = {}
    thread = threading.Thread(target=lambda: out.setdefault("score", scoring._score("math", solution, gt, None,
                                                                                   "default")[0]))
    thread.start()
    thread.join()
    return out["score"]
