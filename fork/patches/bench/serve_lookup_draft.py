"""Copy-heavy chat requests for the lookup-drafting switch (ledger T78), one user, with decode timing.

    python3 -I fork/patches/bench/serve_lookup_draft.py run --url http://127.0.0.1:8080 --model NAME --out A.jsonl
    python3 -I fork/patches/bench/serve_greedy_diff.py diff A.jsonl B.jsonl

`run` builds its requests from Git-tracked files of this checkout: a rename
in a source file with the whole file as the answer (rewrite), copying one section of a document verbatim (extract),
and a control with nothing to copy (prose). It streams each reply at --temperature (default 0), one at a time by
default, and writes one JSON line per request: the reasoning and the text, the completion tokens, the time to the
first piece of either and the decode rate after it. The summary prints the decode rate per kind. The lines have the
fields serve_greedy_diff.py's `diff` compares (key, prompt_sha256, variant, reasoning, text, tokens, finish).

Start the server with --no-thinking. A model that thinks first spends much of --max-tokens on reasoning, which copies
little: the rates are then correct for the whole reply but say little about copying, and the summary says so. It also
counts the replies cut off at --max-tokens. `run` exits 1 for an incomplete reply or an untimed kind. Requires Git and the Python standard library.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

# The documented python -I invocation omits the script directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _serve_compare import write_results  # noqa: E402

REPO = Path(__file__).resolve().parents[3]

# The server under test is reached directly: proxy variables in the environment are ignored.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

PROSE = [
    "Write a short story, about 300 words, about a lighthouse keeper who finds a map.",
    "Explain, in about 300 words, why the sky is blue at noon and red at sunset.",
    "Describe a walk through a market town in autumn, in about 300 words.",
]


def sources(suffix: str, low: int, high: int):
    # Never send untracked files (virtual environments, build outputs, local notes).
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", f"fork/*{suffix}"], cwd=REPO)
    for name in tracked.decode("utf-8").split("\0"):
        if name:
            path = REPO / name
            if path.is_file() and path.resolve() == path and low <= path.stat().st_size <= high:
                yield path


def rewrite_requests():
    for p in sources(".py", 3000, 9000):
        text = p.read_text(encoding="utf-8")
        names = Counter(re.findall(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b", text))
        name = next((n for n, c in names.most_common() if c >= 3), None)
        if name is None:
            continue
        ask = (
            f"Rename `{name}` to `{name}_v2` everywhere in this file. Reply with the complete new file in one "
            f"code block and nothing else.\n\n```python\n{text}```"
        )
        yield f"rewrite:{p.relative_to(REPO)}", ask


def extract_requests():
    for p in sources(".md", 4000, 16000):
        text = p.read_text(encoding="utf-8")
        heads = [h for h in re.findall(r"^#{2,3} .+$", text, flags=re.M)]
        if not heads:
            continue
        head = heads[len(heads) // 2]
        ask = (
            f"Copy the section that starts with the heading `{head}` verbatim, up to the next heading of the "
            f"same level, and nothing else.\n\n{text}"
        )
        yield f"extract:{p.relative_to(REPO)}", ask


def all_requests(per_kind: int):
    yield from islice(rewrite_requests(), per_kind)
    yield from islice(extract_requests(), per_kind)
    for i, prompt in enumerate(PROSE[:per_kind]):
        yield f"prose:{i}", prompt


def post(url: str, model: str, max_tokens: int, temperature: float, key: str, prompt: str) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature > 0:
        body["seed"] = 1234
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    first = last = None
    parts, thoughts, tokens, finish = [], [], None, None
    with OPENER.open(request, timeout=1800) as response:
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("error") is not None:
                raise ValueError(f"{key} received a stream error")
            choices = chunk.get("choices", [])
            if chunk.get("usage") is not None:
                if choices or finish is None or tokens is not None:
                    raise ValueError(f"{key} received out-of-order usage")
                tokens = chunk["usage"].get("completion_tokens")
                continue
            if finish is not None or len(choices) != 1:
                raise ValueError(f"{key} received an unexpected stream event")
            choice = choices[0]
            delta = choice.get("delta") or {}
            piece, thought = delta.get("content"), delta.get("reasoning_content") or delta.get("reasoning")
            if piece or thought:  # usage counts the tokens of both, so the clock runs over both
                now = time.perf_counter()
                first = first if first is not None else now
                last = now
                parts.append(piece or "")
                thoughts.append(thought or "")
            finish = choice.get("finish_reason")
        else:
            raise ValueError(f"{key} stream ended before [DONE]")
    ttft = (first - started) if first is not None else None
    rate = None
    if type(tokens) is int and tokens > 1 and first is not None and last > first:
        rate = (tokens - 1) / (last - first)
    return {
        "key": key,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "variant": {"temperature": temperature},
        "text": "".join(parts),
        "reasoning": "".join(thoughts),
        "finish": finish,
        "tokens": tokens,
        "ttft_s": ttft,
        "decode_tok_s": rate,
    }


def run(args) -> int:
    jobs = list(all_requests(args.per_kind))
    if {key.split(":", 1)[0] for key, _ in jobs} != {"rewrite", "extract", "prose"}:
        print("missing lookup workload: expected rewrite, extract and prose", file=sys.stderr)
        return 1
    try:
        with ThreadPoolExecutor(args.concurrency) as pool:
            results = list(pool.map(lambda job: post(args.url, args.model, args.max_tokens, args.temperature, *job), jobs))
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    if not write_results(args.out, results):
        return 1
    by_kind: dict[str, list[dict]] = {}
    for row in results:
        by_kind.setdefault(row["key"].split(":", 1)[0], []).append(row)
    untimed = []
    for kind, rows in by_kind.items():
        timed = [r for r in rows if r["decode_tok_s"]]
        tokens = sum(r["tokens"] - 1 for r in timed)
        seconds = sum((r["tokens"] - 1) / r["decode_tok_s"] for r in timed)
        rate = tokens / seconds if seconds else float("nan")
        print(f"{kind}: {len(rows)} requests, {tokens} decode tokens, {rate:.1f} tok/s after the first token")
        if not timed:
            untimed.append(kind)
    thinking = sum(1 for r in results if r["reasoning"])
    if thinking:
        print(f"{thinking} replies hold reasoning: start the server with --no-thinking to time the copying itself")
    cut = sum(1 for r in results if r["finish"] == "length")
    if cut:
        print(f"{cut} replies were cut off at {args.max_tokens} tokens")
    if untimed:
        print(f"no reply of kind {', '.join(untimed)} could be timed", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--concurrency", type=int, default=1)
    r.add_argument("--max-tokens", type=int, default=2048)
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--per-kind", type=int, default=8)
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
