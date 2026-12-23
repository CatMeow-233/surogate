"""Waves of GRPO-like groups against a server, for the in-flight shared-prefix hold (ledger topic T124).

    python3 -I fork/patches/bench/serve_group_prefill.py --url http://127.0.0.1:8080 --model NAME \
        --groups 32 --members 8 --prompt-words 750 --max-tokens 256 --waves 3 --out on.jsonl
    python3 -I fork/patches/bench/serve_group_prefill.py diff off.jsonl on.jsonl

Each wave sends `--groups` x `--members` streamed chat completions at the same moment: the members of a group carry
the same prompt (about `--prompt-words` words, about 1.3 tokens a word), the groups and the waves each their own
(distinct first line), as a GRPO step sends its rollouts; with `--stagger-ms D` member m of every group is sent m x D
milliseconds after the wave starts (a trainer that submits a group's rollouts one after another), and its TTFT counts
from its own send. It waits for the whole wave, then pauses `--gap` seconds.
Per wave it records the wall time from the first send to the last response (the rollout phase of a step) and every
request's time to first content; at the end it prints the median wave time, TTFT p50 and p99 over all requests,
and the change of prefill_tokens_total and of prefix_cache_hit_tokens_total{tier="shared_prefix"} on /metrics
(prompt tokens the engine prefilled, and those a fork reused). `--out` writes one JSON line per request (wave,
group, member, ttft, text); `diff` compares two such files request by request and prints how many texts differ
(exit 1 when any does). A failed request (HTTP error, timeout, broken stream) is recorded with its error; its wave
is left out of the statistics and the run exits 2: a run with failures is not a measurement. Standard library only.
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

WORDS = ("a policy reads the same question several times and writes several answers so that the group can be "
         "compared with itself while the trainer waits for every member of every group").split()


def prompt(wave: int, group: int, words: int) -> str:
    body = " ".join(WORDS[(wave * 13 + group * 5 + i * 7) % len(WORDS)] for i in range(words))
    return f"Question {wave}-{group}. Answer step by step.\n{body}"


def metrics(url: str) -> dict[str, float]:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=10) as response:
            text = response.read().decode("utf-8", "replace")
    except OSError:
        return {}
    out: dict[str, float] = {}
    patterns = {
        "prefill_tokens_total": r"^\S*prefill_tokens_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)$",
        "shared_prefix_hit_tokens": r'^\S*prefix_cache_hit_tokens_total\{[^}]*tier="shared_prefix"[^}]*\}\s+([0-9.eE+-]+)$',
        "kv_preemptions_total": r"^\S*kv_preemptions_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)$",
    }
    for name, pattern in patterns.items():
        out[name] = sum(float(m.group(1)) for m in re.finditer(pattern, text, re.M))
    return out


def one(url: str, model: str, text: str, max_tokens: int, temperature: float, seed: int, timeout: float,
        start: threading.Event, result: dict, delay: float = 0.0) -> None:
    payload = {"model": model, "stream": True, "temperature": temperature, "max_tokens": max_tokens,
               "messages": [{"role": "user", "content": text}]}
    if temperature > 0:
        payload["seed"] = seed
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    start.wait()
    if delay > 0:
        time.sleep(delay)
    begin = time.perf_counter()
    result["sent"] = begin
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
    result["end"] = time.perf_counter()
    result["text"] = "".join(pieces)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def run(args: argparse.Namespace) -> int:
    before = metrics(args.url)
    records, wave_seconds, ttfts, failures = [], [], [], []
    for wave in range(args.waves):
        start = threading.Event()
        keys = [(g, m) for g in range(args.groups) for m in range(args.members)]
        results = {key: {} for key in keys}
        threads = [threading.Thread(target=one, args=(args.url, args.model, prompt(wave, g, args.prompt_words),
                                                      args.max_tokens, args.temperature,
                                                      wave * 1_000_003 + g * 1009 + m, args.timeout, start,
                                                      results[(g, m)], m * getattr(args, "stagger_ms", 0.0) / 1e3))
                   for g, m in keys]
        for thread in threads:
            thread.start()
        sent = time.perf_counter()
        start.set()
        for thread in threads:
            thread.join()
        ok = True
        for (g, m), r in results.items():
            if "error" not in r and "ttft" not in r:
                r["error"] = "no result"
            if "error" in r:
                ok = False
                failures.append((wave, g, m, r["error"]))
                records.append({"wave": wave, "group": g, "member": m, "error": r["error"]})
            else:
                records.append({"wave": wave, "group": g, "member": m, "ttft": r["ttft"], "text": r["text"]})
        if ok:
            wave_seconds.append(max(r["end"] for r in results.values()) - sent)
            ttfts.extend(r["ttft"] for r in results.values())
        time.sleep(args.gap)
    after = metrics(args.url)
    if wave_seconds:
        print(f"waves {len(wave_seconds)} of {args.groups} x {args.members}: wave time p50 "
              f"{statistics.median(wave_seconds):.3f} s; TTFT p50 {1e3 * statistics.median(ttfts):.1f} ms, "
              f"p99 {1e3 * percentile(ttfts, 0.99):.1f} ms")
    else:
        print(f"waves 0 of {args.waves}: no wave completed without a failed request")
    for name in ("prefill_tokens_total", "shared_prefix_hit_tokens", "kv_preemptions_total"):
        if name in before and name in after:
            print(f"{name}: +{after[name] - before[name]:g}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
    if failures:
        print(f"{len(failures)} failed requests (their waves are left out; the run is not a measurement):")
        for wave, g, m, error in failures[:5]:
            print(f"  wave {wave} group {g} member {m}: {error}")
        return 2
    return 0


def diff(a: str, b: str) -> int:
    def load(path: str) -> dict:
        with open(path, encoding="utf-8") as handle:
            return {(r["wave"], r["group"], r["member"]): r for r in map(json.loads, handle)}
    left, right = load(a), load(b)
    keys = sorted(set(left) | set(right))
    failed = [k for k in keys if k not in left or k not in right or "error" in left[k] or "error" in right[k]]
    compared = [k for k in keys if k not in failed]
    differ = [k for k in compared if left[k]["text"] != right[k]["text"]]
    print(f"{len(differ)} of {len(compared)} texts differ")
    for key in differ[:5]:
        print(f"  wave {key[0]} group {key[1]} member {key[2]}")
    if failed:
        print(f"{len(failed)} requests failed or are missing on one side and were not compared")
    return 1 if differ or failed else 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "diff":
        if len(sys.argv) != 4:
            sys.exit("usage: serve_group_prefill.py diff A.jsonl B.jsonl")
        return diff(sys.argv[2], sys.argv[3])
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", default="bench")
    parser.add_argument("--groups", type=int, default=32)
    parser.add_argument("--members", type=int, default=8)
    parser.add_argument("--prompt-words", type=int, default=750)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--waves", type=int, default=3)
    parser.add_argument("--gap", type=float, default=2.0, help="idle seconds between waves")
    parser.add_argument("--stagger-ms", type=float, default=0.0,
                        help="milliseconds between the sends of a group's members (0: all at once)")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--out", default="")
    return run(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
