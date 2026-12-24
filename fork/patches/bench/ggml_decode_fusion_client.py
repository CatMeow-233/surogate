"""One-client greedy load and output capture for the GGUF decode launch fusion (ledger T62, T63).

    python fork/patches/bench/ggml_decode_fusion_client.py run --url http://127.0.0.1:8000 --model bench \
        --seconds 90 --out fusion_11.json
    python fork/patches/bench/ggml_decode_fusion_client.py compare fusion_00.json fusion_11.json

`run` keeps exactly one request in flight against a running `surogate serve` for `--seconds` (greedy,
logprobs and token ids requested, thinking off), cycling through a fixed list of prompts, and writes every
response's choices with its wall time. Start the server with SUROGATE_SERVE_ROUND_TIMING=1: its stderr then
prints `decode <ms>/<rounds>` every 5 s. At one lane a round is a chained burst of up to 8 tokens
(SUROGATE_SERVE_BURST_CAP, default 8), so ms per round compares settings but is not the per-token time;
`run` prints completion_tokens, and --seconds over it bounds the per-token time from above.
`compare` checks that two runs produced the same choices (text, token ids, logprobs) for every prompt they
both answered, which is the bit-identity claim of both switches, and exits 1 on the first difference.
Standard library only.
"""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import time
from urllib.parse import urlparse

PROMPTS = [
    "Write a long, detailed history of the printing press, from movable type to offset lithography.",
    "Explain, step by step and at length, how a CPU executes a single instruction.",
    "Describe a walk through a large city at dawn in as much detail as you can.",
    "List and explain one hundred facts about the ocean.",
]


def post(connection: http.client.HTTPConnection, payload: dict) -> dict:
    body = json.dumps(payload).encode("utf-8")
    connection.request("POST", "/v1/chat/completions", body=body,
                       headers={"Content-Type": "application/json", "Content-Length": str(len(body))})
    response = connection.getresponse()
    data = response.read()
    if response.status != 200:
        raise SystemExit(f"HTTP {response.status}: {data[:400]!r}")
    return json.loads(data)


def run(args: argparse.Namespace) -> int:
    url = urlparse(args.url)
    connection = http.client.HTTPConnection(url.hostname, url.port or 80, timeout=600)
    results = []
    deadline = time.monotonic() + args.seconds
    i = 0
    while time.monotonic() < deadline or i < len(PROMPTS):
        prompt = PROMPTS[i % len(PROMPTS)]
        payload = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens": args.max_tokens,
            "temperature": 0.0,
            "logprobs": True,
            "return_token_ids": True,
            "enable_thinking": False,
        }
        start = time.monotonic()
        answer = post(connection, payload)
        results.append({"prompt": i % len(PROMPTS), "seconds": time.monotonic() - start,
                        "usage": answer.get("usage"), "choices": answer.get("choices")})
        i += 1
    with open(args.out, "w", encoding="utf-8") as out:
        json.dump({"model": args.model, "max_tokens": args.max_tokens, "results": results}, out)
    tokens = sum((r["usage"] or {}).get("completion_tokens", 0) for r in results)
    print(json.dumps({"requests": len(results), "completion_tokens": tokens, "out": args.out}))
    return 0


def compare(args: argparse.Namespace) -> int:
    first = {}
    with open(args.a, encoding="utf-8") as a, open(args.b, encoding="utf-8") as b:
        left, right = json.load(a)["results"], json.load(b)["results"]
    for r in left:
        first.setdefault(r["prompt"], r["choices"])
    checked = 0
    for r in right:
        if r["prompt"] in first:
            if r["choices"] != first[r["prompt"]]:
                print(f"DIFFERENT: prompt {r['prompt']}")
                return 1
            checked += 1
    print(f"IDENTICAL: {checked} responses over {len(first)} prompts")
    return 0 if checked else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", default="http://127.0.0.1:8000")
    r.add_argument("--model", default="bench")
    r.add_argument("--seconds", type=float, default=90.0)
    r.add_argument("--max-tokens", type=int, default=512)
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = parser.parse_args()
    return run(args) if args.command == "run" else compare(args)


if __name__ == "__main__":
    sys.exit(main())
