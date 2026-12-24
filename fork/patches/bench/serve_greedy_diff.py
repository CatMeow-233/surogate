"""Greedy output capture and diff for the serve memory switches (ledger topics T66, T67, T68).

    python3 -I fork/patches/bench/serve_greedy_diff.py run  --url http://127.0.0.1:8080 --model NAME --out A.jsonl
    python3 -I fork/patches/bench/serve_greedy_diff.py diff A.jsonl B.jsonl

`run` sends a fixed set of chat completions at temperature 0, `--concurrency` at a time (default 32), and writes one
JSON line per request with the generated text and token count. The set mixes requests without sampling tables,
with a logit_bias map, with presence/frequency penalties, with a repetition penalty, and with both, so a pooled
table (T67) is shared and refills, and a request that needs a column can queue. The last prompt is about 600 tokens
long (several query tiles of the prompt attention); the others are short. A greedy row is the argmax of its raw
logits plus logit_bias: it never reads the penalties or the token counts, so of T67's two tables only logit_bias is
compared here; serve_sampled_diff.py covers the counts.

A model whose template thinks by default (Qwen) spends these short replies on reasoning, which the server returns as
`reasoning_content`, apart from `content`. Both are written and `diff` compares both, request by request; it exits 1
when any differs, and also when neither run generated any text, since nothing was compared then. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPTS = [
    "List the first twelve prime numbers and explain why 1 is not prime.",
    "Write a short Python function that reverses a linked list, then explain it.",
    "Describe how a hash map handles collisions, in five sentences.",
    "Translate into French: The weather is cold but the coffee is warm.",
    "Summarise the causes of the French Revolution in one paragraph.",
    "Give three tips for writing clear commit messages.",
    "What is the derivative of x^3 * sin(x)? Show the steps.",
    "Explain the difference between TCP and UDP for a beginner.",
    # About 600 tokens: a prompt of several 64-row query tiles, so that a switch that reorders the prompt tiles (T129)
    # is compared on a prompt it actually reorders; the short prompts above fit in one tile.
    "Read this log of measurements and say which sensor drifted most, quoting its readings:\n"
    + "\n".join(f"sensor {i % 7}: reading {(i * 37) % 101} at minute {i}" for i in range(48)),
]

# The server under test is reached directly: proxy variables in the environment are ignored.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

VARIANTS = [
    {},
    {"logit_bias": {"13": -100, "11": 5}},
    {"presence_penalty": 0.8},
    {"frequency_penalty": 0.5},
    {"repetition_penalty": 1.1},
    {"presence_penalty": 0.4, "logit_bias": {"220": -3}},
]


def requests_for(repeat: int):
    for r in range(repeat):
        for p, prompt in enumerate(PROMPTS):
            for v, extra in enumerate(VARIANTS):
                yield f"{r}-{p}-{v}", prompt, extra


def post(url: str, model: str, max_tokens: int, key: str, prompt: str, extra: dict) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "max_tokens": max_tokens, **extra}
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with OPENER.open(request, timeout=600) as response:
        reply = json.load(response)
    choice = reply["choices"][0]
    message = choice["message"]
    return {"key": key, "variant": extra, "text": message.get("content"),
            "reasoning": message.get("reasoning_content") or message.get("reasoning"),
            "finish": choice.get("finish_reason"), "tokens": reply.get("usage", {}).get("completion_tokens")}


def run(args) -> int:
    jobs = list(requests_for(args.repeat))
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
    for k in changed[:20]:
        print(f"differs: {k} {a[k]['variant']}")
    print(f"{len(a)} requests, {len(changed)} differ")
    return 1 if changed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--concurrency", type=int, default=32)
    r.add_argument("--max-tokens", type=int, default=128)
    r.add_argument("--repeat", type=int, default=2)
    d = sub.add_parser("diff")
    d.add_argument("a")
    d.add_argument("b")
    args = parser.parse_args()
    return run(args) if args.command == "run" else diff(args)


if __name__ == "__main__":
    sys.exit(main())
