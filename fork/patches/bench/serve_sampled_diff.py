"""Seeded sampled output capture and diff for the serve sampler switches (ledger topics T67, T127, T128).

    python3 -I fork/patches/bench/serve_sampled_diff.py run  --url http://127.0.0.1:8080 --model NAME --out A.jsonl
    python3 -I fork/patches/bench/serve_sampled_diff.py diff A.jsonl B.jsonl

serve_greedy_diff.py sends temperature 0, which never reaches the sampler routes these switches change. `run` sends
a fixed set of chat completions with a fixed `seed` per request, `--concurrency` at a time, and writes one JSON line
per request with the text, the token count and the sampled tokens' log-probabilities.

The default concurrency is 1, and the diff relies on it. The engine keys every draw by seed, position and purpose, but
the logits themselves are not batch-invariant unless the server runs with --batch-invariant: which requests share a
round can change their low bits, and that composition follows HTTP timing and each side's own speed. Two runs at
concurrency > 1 can therefore differ in log-probabilities (and, more rarely, in a sampled token) with no switch at all.
One request at a time fixes the composition, so any difference is the switch's. A higher --concurrency is accepted
only for a server started with --batch-invariant, or as an A/A control; `run` says so when it is used. Mixed rows in
one call (served rows next to rows left on the sort) are covered by the ctests, not by this tool.

The set covers the routes:

  - Gemma's defaults (top_k 64, top_p 0.95) and other top_k in (20, 128]: the bounded route's prefix case (T127);
  - Llama's defaults (top_p 0.9, top_k unset) and min_p: the nucleus certificate (T127);
  - top_k 200 with top_p: a row the bounded route leaves on the sort (T127);
  - temperature 1 with top_k -1 and top_p 1, with and without min_p, with log-probabilities: the untruncated draw
    (T128; GRPO rollouts sample this way);
  - penalties and a logit_bias on both kinds, and each penalty with Qwen's defaults (top_k 20): these rows read the
    token counts, one column a request, which T67 pools. `--penalties-only` sends just the rows with a penalty.

Every variant states top_k, top_p and min_p explicitly, so generation_config.json defaults do not change the route.
`diff` compares two runs request by request (reasoning, text, and the log-probabilities as written) and exits 1 when
anything differs, or when neither run generated any text. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPTS = [
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "List ten unusual uses for a paperclip, one line each.",
    "Explain how photosynthesis works to a ten-year-old.",
    "Write a Python function that checks whether a string is a palindrome, then test it.",
    "Describe a walk through a busy market in the morning.",
    "Give five arguments for and against remote work.",
]

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

VARIANTS = [
    {"temperature": 1.0, "top_k": 64, "top_p": 0.95, "min_p": 0.0},  # Gemma
    {"temperature": 0.7, "top_k": 100, "top_p": 1.0, "min_p": 0.0},
    {"temperature": 0.6, "top_k": -1, "top_p": 0.9, "min_p": 0.0},  # Llama
    {"temperature": 0.8, "top_k": -1, "top_p": 0.95, "min_p": 0.05},
    {"temperature": 1.0, "top_k": 200, "top_p": 0.9, "min_p": 0.0},
    {"temperature": 1.0, "top_k": -1, "top_p": 1.0, "min_p": 0.0, "logprobs": True},  # GRPO rollouts
    {"temperature": 1.0, "top_k": -1, "top_p": 1.0, "min_p": 0.1},
    {"temperature": 1.0, "top_k": -1, "top_p": 0.9, "min_p": 0.0, "presence_penalty": 0.5,
     "logit_bias": {"13": -2, "11": 1}},
    {"temperature": 1.0, "top_k": -1, "top_p": 1.0, "min_p": 0.0, "frequency_penalty": 0.3,
     "repetition_penalty": 1.1},
    {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "min_p": 0.0, "presence_penalty": 1.0},  # Qwen, not thinking
    {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "min_p": 0.0, "frequency_penalty": 0.5},
    {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "min_p": 0.0, "repetition_penalty": 1.1},
]
PENALTIES = ("presence_penalty", "frequency_penalty", "repetition_penalty")


def requests_for(repeat: int, penalties_only: bool = False):
    for r in range(repeat):
        for p, prompt in enumerate(PROMPTS):
            for v, extra in enumerate(VARIANTS):
                if penalties_only and not any(name in extra for name in PENALTIES):
                    continue
                yield f"{r}-{p}-{v}", 1000 * r + 37 * p + v, prompt, extra


def post(url: str, model: str, max_tokens: int, key: str, seed: int, prompt: str, extra: dict) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "seed": seed, **extra}
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=600) as response:
        reply = json.load(response)
    choice = reply["choices"][0]
    message = choice["message"]
    logprobs = None
    if choice.get("logprobs") and choice["logprobs"].get("content") is not None:
        logprobs = [entry.get("logprob") for entry in choice["logprobs"]["content"]]
    return {"key": key, "variant": extra, "seed": seed, "text": message.get("content"),
            "reasoning": message.get("reasoning_content") or message.get("reasoning"),
            "finish": choice.get("finish_reason"), "tokens": reply.get("usage", {}).get("completion_tokens"),
            "logprobs": logprobs}


def run(args) -> int:
    if args.concurrency != 1:
        print(f"concurrency {args.concurrency}: rounds batch requests by HTTP timing; without --batch-invariant on the "
              "server, low-bit logit differences are not the switch's (see the module docstring)", file=sys.stderr)
    jobs = list(requests_for(args.repeat, args.penalties_only))
    with ThreadPoolExecutor(args.concurrency) as pool:
        results = list(pool.map(lambda job: post(args.url, args.model, args.max_tokens, *job), jobs))
    with open(args.out, "w", encoding="utf-8") as out:
        for row in results:
            out.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"{len(results)} requests written to {args.out}")
    if not any(generated(row) for row in results):
        print("no request returned any text: there is nothing to compare")
        return 1
    return 0


def generated(row: dict) -> str:
    """Everything the request generated: the reasoning, then the answer."""
    return (row.get("reasoning") or "") + (row.get("text") or "")


def diff(args) -> int:
    def load(path):
        with open(path, encoding="utf-8") as f:
            return {row["key"]: row for row in map(json.loads, f)}

    a, b = load(args.a), load(args.b)
    if a.keys() != b.keys():
        print("the two runs hold different requests")
        return 1
    if not any(generated(row) for row in [*a.values(), *b.values()]):
        print("neither run holds any generated text: nothing was compared")
        return 1
    changed = [k for k in sorted(a) if any((a[k].get(f) or "") != (b[k].get(f) or "") for f in ("reasoning", "text"))]
    logprobs = [k for k in sorted(a) if k not in changed and a[k].get("logprobs") != b[k].get("logprobs")]
    for k in changed[:20]:
        print(f"text differs: {k} {a[k]['variant']}")
    for k in logprobs[:20]:
        print(f"log-probabilities differ: {k} {a[k]['variant']}")
    print(f"{len(a)} requests, {len(changed)} texts differ, {len(logprobs)} log-probability lists differ")
    return 1 if changed or logprobs else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--concurrency", type=int, default=1)
    r.add_argument("--max-tokens", type=int, default=128)
    r.add_argument("--repeat", type=int, default=2)
    r.add_argument("--penalties-only", action="store_true", help="only the variants with a penalty (T67)")
    d = sub.add_parser("diff")
    d.add_argument("a")
    d.add_argument("b")
    args = parser.parse_args()
    return run(args) if args.command == "run" else diff(args)


if __name__ == "__main__":
    sys.exit(main())
