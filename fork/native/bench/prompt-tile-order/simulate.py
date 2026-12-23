"""Tail model of the causal prompt kernel's dispatch order (ledger T129): an estimate, not a measurement.

    python3 -I fork/native/bench/prompt-tile-order/simulate.py [--sms 170] [--overhead 2]

gqa_attention_prefill_bf16_kernel runs one CTA per (64-row query tile, query head[, output slice]); tile q of a chunk
that starts at cached position `base` reads ceil((base + 64 (q + 1)) / Bc) key blocks (Bc = 32 up to a 256-wide head,
16 above). The model gives a CTA a time of `overhead + key blocks` units, starts CTAs in the order the GPU starts
them (linear block index, x fastest: upstream's ascending tiles head after head; with
SUROGATE_SERVE_GQA_PROMPT_ORDER=lpt, longest tiles first, heads next to each other) on the first free of
SMs x CTAs-per-SM slots, and prints the makespan of both orders. CTAs per SM come from the register count of the
compiled kernel (cuobjdump --dump-resource-usage; 191 registers at a 128-wide head and 249 at 256 in the sm_120a
build of this branch: 2 and 1 CTAs of 128 threads) and the shared memory (32 KiB at 128, 64 KiB at 256).

What it leaves out: per-SM bandwidth and L2 sharing between co-resident CTAs, the real block scheduler's policy, and
the e4m3 path's 2 CTAs per SM at 256. The card measurement is the bench in fork/card/experiments.toml (T129).
"""

from __future__ import annotations

import argparse
import heapq


def tiles(tokens: int, heads: int, base: int, bc: int, order: str) -> list[int]:
    blocks = (tokens + 63) // 64
    cost = [-(-(base + min(64 * (q + 1), tokens)) // bc) for q in range(blocks)]
    if order == "asc":
        return [cost[q] for h in range(heads) for q in range(blocks)]
    return [cost[q] for q in reversed(range(blocks)) for h in range(heads)]


def makespan(work: list[int], slots: int, overhead: float) -> float:
    free = [0.0] * slots
    heapq.heapify(free)
    end = 0.0
    for w in work:
        start = heapq.heappop(free)
        finish = start + overhead + w
        end = max(end, finish)
        heapq.heappush(free, finish)
    return end


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sms", type=int, default=170)
    parser.add_argument("--overhead", type=float, default=2.0, help="per-CTA fixed cost in key-block units")
    args = parser.parse_args()
    cases = [
        # name, query heads, head dim, CTAs per SM
        ("Qwen3-0.6B (16 q heads, d128)", 16, 128, 2),
        ("Qwen3-1.7B (16 q heads, d128)", 16, 128, 2),
        ("Qwen3-8B (32 q heads, d128)", 32, 128, 2),
        ("Gemma-like (8 q heads, d256)", 8, 256, 1),
    ]
    print(f"{'case':34} {'tokens':>6} {'base':>6} {'CTAs':>6} {'asc':>8} {'lpt':>8} {'lpt/asc':>8}")
    for name, heads, dim, per_sm in cases:
        bc = 32 if dim <= 256 else 16
        for tokens, base in ((2048, 0), (8192, 0), (2048, 2048), (512, 0)):
            a = makespan(tiles(tokens, heads, base, bc, "asc"), args.sms * per_sm, args.overhead)
            b = makespan(tiles(tokens, heads, base, bc, "lpt"), args.sms * per_sm, args.overhead)
            ctas = ((tokens + 63) // 64) * heads
            print(f"{name:34} {tokens:6d} {base:6d} {ctas:6d} {a:8.1f} {b:8.1f} {b / a:8.3f}")


if __name__ == "__main__":
    main()
