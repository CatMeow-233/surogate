"""Closed-loop chat clients against a running `surogate serve`, with chosen sampling and an optional JSON schema.

Upstream's surogate/serve/tools/bench/serve_http_bench.py always samples greedily and unconstrained. The fork's
serve switches T42 (SUROGATE_SERVE_SAMPLER_FP32, nucleus and wide sampling) and T43
(SUROGATE_SERVE_CONSTRAINT_THREADS, grammar masks) only act on stochastic and on constrained requests, so their A/B
runs need a client that sends those. This one keeps N streaming clients busy for a fixed window and reports output
tokens per second and the time per output token (TPOT: (last token - first token) / (tokens - 1), per request),
median and 99th percentile. Run the same command against the server started with and without the switch; nothing
else may change between the runs. fork/docs/performance.md (T42, T43) gives the server commands.

usage: python serve_sampling_http.py --url http://127.0.0.1:8080 --model bench --concurrency 8 \
           --temperature 0.6 --top-p 0.9 [--top-k 0] [--json-schema schema.json] [--max-tokens 256] [--seconds 60]

With --json-schema the request carries response_format {"type": "json_schema", ...}; generation then ends when the
document is complete, so request lengths vary and TPOT, not the request count, is the comparison. Without it the
request sets ignore_eos so that every request produces --max-tokens tokens. The prompt is fixed; start the server
with --no-prefix-reuse so that its prefill is repeated the same way in both runs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import aiohttp

PROMPT = (
    "You are filling in a structured record. Describe a fictional city: its name, population, three districts with "
    "a landmark each, the main industries, a short history and the weather in each season. Be detailed."
)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))]


async def run(args: argparse.Namespace) -> dict:
    schema = json.loads(Path(args.json_schema).read_text(encoding="utf-8")) if args.json_schema else None
    url = args.url.rstrip("/") + "/v1/chat/completions"
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    async with aiohttp.ClientSession(timeout=timeout) as session:

        async def request(seed: int) -> dict:
            body = {
                "model": args.model,
                "messages": [{"role": "user", "content": PROMPT}],
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "seed": seed,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if schema is not None:
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "record", "schema": schema, "strict": True},
                }
            else:
                body["ignore_eos"] = True
            started = time.perf_counter()
            first = last = None
            usage = None
            async with session.post(url, json=body) as response:
                response.raise_for_status()
                async for line in response.content:
                    if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                        continue
                    chunk = json.loads(line[6:])
                    if "error" in chunk:
                        raise RuntimeError(str(chunk["error"]))
                    for choice in chunk.get("choices", []):
                        delta = choice.get("delta") or {}
                        if delta.get("content") or delta.get("reasoning_content"):
                            now = time.perf_counter()
                            first = now if first is None else first
                            last = now
                    usage = chunk.get("usage") or usage
            if usage is None or first is None:
                raise RuntimeError("incomplete stream: no content or no usage")
            tokens = usage["completion_tokens"]
            tpot = (last - first) / (tokens - 1) if tokens > 1 else None
            return {"ended": time.perf_counter(), "tokens": tokens, "tpot": tpot, "ttft": first - started}

        seeds = iter(range(1, 1 << 30))
        await asyncio.gather(*(request(next(seeds)) for _ in range(args.concurrency)))  # warm every client once
        begin = time.perf_counter() + args.warmup
        end = begin + args.seconds
        records: list[dict] = []
        errors: list[str] = []

        async def worker(index: int) -> None:
            await asyncio.sleep(index * args.stagger / max(1, args.concurrency))
            while time.perf_counter() < end:
                try:
                    result = await request(next(seeds))
                except Exception as error:  # noqa: BLE001 - reported, the run continues with the other clients
                    errors.append(str(error))
                    return
                if begin <= result["ended"] < end:
                    records.append(result)

        await asyncio.gather(*(worker(i) for i in range(args.concurrency)))
    if not records:
        raise RuntimeError(f"no request completed in the window: {errors[:3]}")
    tpots = [r["tpot"] for r in records if r["tpot"] is not None]
    return {
        "label": args.label,
        "concurrency": args.concurrency,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "json_schema": args.json_schema,
        "window_s": args.seconds,
        "requests_ok": len(records),
        "requests_failed": len(errors),
        "errors": errors[:5],
        "output_tok_s": sum(r["tokens"] for r in records) / args.seconds,
        "mean_output_tokens": statistics.mean(r["tokens"] for r in records),
        "tpot_p50_ms": statistics.median(tpots) * 1000 if tpots else None,
        "tpot_p99_ms": percentile(tpots, 0.99) * 1000 if tpots else None,
        "ttft_p50_ms": statistics.median(r["ttft"] for r in records) * 1000,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", default="bench")
    parser.add_argument("--label", default="")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=0, help="0 leaves top-k unset (the nucleus route)")
    parser.add_argument("--json-schema", default=None, help="a JSON schema file for response_format")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--warmup", type=float, default=10)
    parser.add_argument("--stagger", type=float, default=3)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run(args)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
