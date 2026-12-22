"""Burst time-to-first-token on an idle server, for packed prompt-only rounds (ledger topic T86).

    python3 -I fork/patches/bench/mtp_burst_ttft.py --url http://127.0.0.1:8080 --model NAME \
        --burst 8 --bursts 20 --out on.jsonl
    python3 -I fork/patches/bench/mtp_burst_ttft.py diff off.jsonl on.jsonl

Each burst sends `--burst` streamed chat completions at the same moment to a server with nothing running, at
temperature 0 and `--max-tokens` (default 32), then waits for all of them and pauses `--gap` seconds so the next
burst also lands on an idle engine. Prompts are about `--prompt-words` words (default 150, about 200 tokens),
each with its own leading line so no two share a prefix. Per burst it records each request's time to first
content and the burst's largest; at the end it prints TTFT p50 and p50 of the per-burst maximum, and the change
of packed_prefill_rounds_total and packed_prefill_prompts_total on /metrics. `--out` writes one JSON line per
request (burst, index, ttft, text); `diff` compares two such files request by request and prints how many texts
differ (exit 1 when any does). A request that fails (an HTTP error such as 429, a timeout, a broken stream) is
recorded with its error instead of a TTFT; its burst is left out of the statistics, the failures are counted
and printed, and the run exits 2: a run with failures neither confirms nor refutes a TTFT change. `diff` counts
requests that failed on either side apart from differing texts, and exits 1 when there are any. Standard library
only.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import threading
import time
import urllib.request

WORDS = ("the engine reads each prompt once and writes its cache before the first token is sampled "
         "while the other prompts of the same burst wait for their turn or share the round").split()


def prompt(burst: int, index: int, words: int) -> str:
    body = " ".join(WORDS[(burst * 7 + index * 3 + i) % len(WORDS)] for i in range(words))
    return f"Request {burst}-{index}. Summarise the following text in one sentence.\n{body}"


def metrics(url: str) -> dict[str, float]:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=10) as response:
            text = response.read().decode("utf-8", "replace")
    except OSError:
        return {}
    out: dict[str, float] = {}
    for name in ("packed_prefill_rounds_total", "packed_prefill_prompts_total"):
        total = 0.0
        for match in re.finditer(r"^\S*" + name + r"(?:\{[^}]*\})?\s+([0-9.eE+-]+)$", text, re.M):
            total += float(match.group(1))
        out[name] = total
    return out


def one(url: str, model: str, text: str, max_tokens: int, timeout: float, start: threading.Event,
        result: dict) -> None:
    body = json.dumps({"model": model, "stream": True, "temperature": 0, "max_tokens": max_tokens,
                       "messages": [{"role": "user", "content": text}]}).encode()
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
    start.wait()
    begin = time.perf_counter()
    first = None
    pieces = []
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                delta = json.loads(line[5:]).get("choices", [{}])[0].get("delta", {})
                content = delta.get("content") or delta.get("reasoning_content") or ""
                if content and first is None:
                    first = time.perf_counter() - begin
                pieces.append(content)
    except Exception as error:  # noqa: BLE001 -- any failure is recorded, never raised out of the thread
        result["error"] = f"{type(error).__name__}: {error}"
        return
    result["ttft"] = first if first is not None else time.perf_counter() - begin
    result["text"] = "".join(pieces)


def run(args: argparse.Namespace) -> int:
    before = metrics(args.url)
    records, maxima, all_ttft, failures = [], [], [], []
    for burst in range(args.bursts):
        start = threading.Event()
        results = [dict() for _ in range(args.burst)]
        threads = [threading.Thread(target=one, args=(args.url, args.model, prompt(burst, i, args.prompt_words),
                                                      args.max_tokens, args.timeout, start, results[i]))
                   for i in range(args.burst)]
        for thread in threads:
            thread.start()
        start.set()
        for thread in threads:
            thread.join()
        for i, r in enumerate(results):
            if "error" not in r and "ttft" not in r:
                r["error"] = "no result"
            if "error" in r:
                failures.append((burst, i, r["error"]))
                records.append({"burst": burst, "index": i, "error": r["error"]})
            else:
                records.append({"burst": burst, "index": i, "ttft": r["ttft"], "text": r["text"]})
        if all("error" not in r for r in results):
            ttfts = [r["ttft"] for r in results]
            maxima.append(max(ttfts))
            all_ttft.extend(ttfts)
        time.sleep(args.gap)
    after = metrics(args.url)
    if maxima:
        print(f"burst {args.burst} x {len(maxima)} complete bursts: TTFT p50 {1e3 * statistics.median(all_ttft):.1f} ms, "
              f"per-burst max p50 {1e3 * statistics.median(maxima):.1f} ms, max {1e3 * max(maxima):.1f} ms")
    else:
        print(f"burst {args.burst} x {args.bursts}: no burst completed without a failed request")
    for name in ("packed_prefill_rounds_total", "packed_prefill_prompts_total"):
        if name in before and name in after:
            print(f"{name}: +{after[name] - before[name]:g}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
    if failures:
        print(f"{len(failures)} failed requests in {len({b for b, _, _ in failures})} of {args.bursts} bursts "
              "(left out of the statistics; the run is not a measurement):")
        for burst, index, error in failures[:5]:
            print(f"  burst {burst} request {index}: {error}")
        return 2
    return 0


def diff(a: str, b: str) -> int:
    def load(path: str) -> dict:
        with open(path, encoding="utf-8") as handle:
            return {(r["burst"], r["index"]): r for r in map(json.loads, handle)}
    left, right = load(a), load(b)
    keys = sorted(set(left) | set(right))
    failed = [k for k in keys if k not in left or k not in right or "error" in left[k] or "error" in right[k]]
    compared = [k for k in keys if k not in failed]
    differ = [k for k in compared if left[k]["text"] != right[k]["text"]]
    print(f"{len(differ)} of {len(compared)} texts differ")
    for key in differ[:5]:
        print(f"  burst {key[0]} request {key[1]}")
    if failed:
        print(f"{len(failed)} requests failed or are missing on one side and were not compared")
    return 1 if differ or failed else 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "diff":
        if len(sys.argv) != 4:
            sys.exit("usage: mtp_burst_ttft.py diff A.jsonl B.jsonl")
        return diff(sys.argv[2], sys.argv[3])
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", default="bench")
    parser.add_argument("--burst", type=int, default=8, help="simultaneous requests a burst")
    parser.add_argument("--bursts", type=int, default=20)
    parser.add_argument("--prompt-words", type=int, default=150)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--gap", type=float, default=2.0, help="idle seconds between bursts")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--out", default="")
    return run(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
