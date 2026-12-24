#!/usr/bin/env python3
"""The SM 12.0 NVFP4 tile table of ledger T98 (roadmap serve R4): derive it, or fill it from one bench run.

nvfp4_cutlass_tile_for (csrc/src/serve/ops/linear/nvfp4/nvfp4_cublaslt.cpp) asks
fork/native/include/surogate_fork/nvfp4_sm120_tile_rule.h for the tile of a 2-63 token NVFP4 W4A4 GEMM when
SUROGATE_SERVE_NVFP4_SM120_RULE=table, of a 2-255 token one when it is table255. The header derives the tile from the CTA count of each tile on the card's
SMs and lets measured rows override the derivation on a 170-SM card; this tool writes those rows.

  nvfp4_sm120_table.py derive N K [N K ...] [--sm 170] [--wide]
      the derived tile per shape and token count (--wide: table255's widths up to 255), the rows rule's tile, the CTA counts and an ESTIMATE of each
      tile's time (a model, not a measurement; the arithmetic is printed with it).

  nvfp4_sm120_table.py from-bench BENCH_LOG [--write PATH] [--tolerance 0.03]
      reads the stdout of `sinfer_nvfp4_route_bench bench N K ...` (one run, the widths it was given), takes for
      every (N, K) and measured width from 2 to 255 the fastest route, keeps the derived tile where it is within
      the tolerance of the fastest, widens each width to the band up to the next measured width inside its
      segment (2-63, the `table` band, and 64-255, which only table255 reads: the first width of a segment
      starts its band at the segment's start, the last ends it at the segment's end; a segment without a
      measured width gets no row and keeps the derivation, and so does 64-255 unless it has two or more measured
      widths, one of them above 128, where the 128-token tiles double), merges neighbouring bands with the same tile and prints (or writes to
      PATH, normally fork/native/include/surogate_fork/nvfp4_sm120_tile_rows.inc) the C++ rows. It also prints
      per shape the summed time over the measured widths of the rows rule, the derivation, the table and the
      best route per width ("SUMMARY ..."), so one run shows what the table buys on that card.

Only the standard library; Python 3.9 or newer.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

# Mirrors of surogate_fork/nvfp4_sm120_tile_rule.h (fork/patches/tests/native/test_nvfp4_sm120_table.py checks
# that the two agree on a grid of shapes).
MIN_TOKENS, MAX_TOKENS = 2, 63
MAX_TOKENS_WIDE = 255  # table255
SEGMENTS = ((MIN_TOKENS, MAX_TOKENS), (MAX_TOKENS + 1, MAX_TOKENS_WIDE))
# At 129 tokens the 128-token tiles double, so a 64-255 band read off widths up to 128 alone would carry their
# pick across that change; the wide segment is filled only from two or more widths with one of them above 128
# (a bench list that ended at 64 or 128 leaves the whole segment to the derivation).
WIDE_SEGMENT_MIN_WIDTHS = 2
WIDE_SEGMENT_ABOVE = 128
ROWS_RULE_MIN_ROWS = 4096
TABLE_SM_COUNT = 170
DATA_PARALLEL_MIN_BUSY = 0.85
TILE_ROWS = 128
TILE_K = 128
STREAM_K_MIN_KBLOCKS = 8
NO_CHOICE = -100

CUBLASLT, T128, T256, T256SK, T128SK, T256SWAP, T128SWAP = -1, 0, 1, 2, 3, 4, 5
TILE_NAMES = {
    CUBLASLT: "cublaslt",
    T128: "cutlass_128",
    T256: "cutlass_256",
    T256SK: "cutlass_256sk",
    T128SK: "cutlass_128sk",
    T256SWAP: "cutlass_256swap",
    T128SWAP: "cutlass_128swap",
}
TILES_BY_NAME = {name: tile for tile, name in TILE_NAMES.items()}


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def ctas(tile: int, rows: int, tokens: int) -> int:
    row_tiles = ceil_div(rows, 2 * TILE_ROWS) if tile == T256SWAP else ceil_div(rows, TILE_ROWS)
    token_tile = 2 * TILE_ROWS if tile in (T256, T256SK) else TILE_ROWS
    return row_tiles * ceil_div(max(tokens, 1), token_tile)


def busy(tiles: int, sm_count: int) -> float:
    if tiles <= 0 or sm_count <= 0:
        return 0.0
    return tiles / (ceil_div(tiles, sm_count) * sm_count)


def stream_k_spreads(tiles: int, kblocks: int, sm_count: int) -> bool:
    if tiles <= 0 or sm_count <= 0:
        return False
    full_waves = tiles // sm_count
    waves = ceil_div(tiles, sm_count)
    if full_waves == waves or kblocks <= STREAM_K_MIN_KBLOCKS:
        return False
    tail = tiles - full_waves * sm_count
    if 2 * tail >= sm_count:
        return False
    dp_waves = full_waves - 1 if full_waves > 1 else 0
    sk_tiles = tiles - dp_waves * sm_count
    return sk_tiles * kblocks // STREAM_K_MIN_KBLOCKS > 0


def derived_tile(rows: int, k: int, tokens: int, sm_count: int = TABLE_SM_COUNT, last: int = MAX_TOKENS) -> int:
    if (
        tokens < MIN_TOKENS
        or tokens > last
        or last > MAX_TOKENS_WIDE
        or rows < ROWS_RULE_MIN_ROWS
        or sm_count <= 0
    ):
        return NO_CHOICE
    tiles = ctas(T128SWAP, rows, tokens)
    if busy(tiles, sm_count) >= DATA_PARALLEL_MIN_BUSY:
        return T128SWAP
    return T128SK if stream_k_spreads(tiles, ceil_div(k, TILE_K), sm_count) else T128SWAP


def rows_rule_tile(rows: int) -> int:
    return T256 if rows >= ROWS_RULE_MIN_ROWS else CUBLASLT


def effective_tile(rows: int, k: int, tokens: int, sm_count: int = TABLE_SM_COUNT, last: int = MAX_TOKENS) -> int:
    """What nvfp4_cutlass_tile_for returns under the table (band 2..last) with no measured row."""
    tile = derived_tile(rows, k, tokens, sm_count, last)
    return rows_rule_tile(rows) if tile == NO_CHOICE else tile


# ---------------------------------------------------------------------------------------------------- estimate
# ESTIMATE (a model, not a measurement). Every k-block of a tile computes the whole 128- or 256-row token tile
# (ctas counts the token tiles from 129 tokens). Per-SM block-scaled FP4 rate: R / 170 with R = 813 TFLOP/s (the best the CUTLASS 128 tile
# reached on 4B prompt shapes, csrc/src/serve/PATCHES.md #25) or 1676 TFLOP/s (dense FP4 peak, RTX Blackwell
# whitepaper). Weight bytes: rows * k * (0.5 + 1/16), read at 1.509 TB/s (the bandwidth fitted on 5090 decode rows
# in the fork's calibration). A kernel takes the longer of its compute path and its weight read, plus 1.86 us of
# fixed cost per kernel inside a graph (same calibration). Stream-K adds one 64 KiB FP32 partial write and read
# per split tile (1 us assumed).
RATES = {"measured": 813e12, "peak": 1676e12}
BANDWIDTH = 1.509e12
FIXED_US = 1.86
FIXUP_US = 1.0


def estimate_us(tile: int, rows: int, k: int, sm_count: int, rate: float, tokens: int = 1) -> float:
    kblocks = ceil_div(k, TILE_K)
    per_sm = rate / TABLE_SM_COUNT
    token_tile = 256 if tile in (T256, T256SK) else 128
    t_kblock = 2.0 * token_tile * 128 * 128 / per_sm * 1e6  # one k-block of one tile, us
    weight_us = rows * k * (0.5 + 1.0 / 16) / BANDWIDTH * 1e6
    tiles = ctas(tile, rows, tokens)
    if tile in (T128SK, T256SK) and stream_k_spreads(tiles, kblocks, sm_count):
        full_waves = tiles // sm_count
        dp_waves = full_waves - 1 if full_waves > 1 else 0
        sk_tiles = tiles - dp_waves * sm_count
        units = min(sm_count, sk_tiles * kblocks // STREAM_K_MIN_KBLOCKS)
        compute = (dp_waves * kblocks + ceil_div(sk_tiles * kblocks, units)) * t_kblock + FIXUP_US
    else:
        tile_kblock = t_kblock * (2 if tile == T256SWAP else 1)
        compute = ceil_div(tiles, sm_count) * kblocks * tile_kblock
    return max(compute, weight_us) + FIXED_US


# ---------------------------------------------------------------------------------------------------- bench log
BENCH_LINE = re.compile(r"n=\s*(\d+) k=\s*(\d+) T=\s*(\d+)\s+(cublaslt|cutlass_\w+)\s+([\d.]+) us\s+[\d.]+ GB/s")


def parse_bench(text: str) -> dict[tuple[int, int], dict[int, dict[int, float]]]:
    """{(n, k): {tokens: {tile: us}}} from sinfer_nvfp4_route_bench's timing lines."""
    out: dict[tuple[int, int], dict[int, dict[int, float]]] = {}
    for line in text.splitlines():
        m = BENCH_LINE.search(line)
        if not m:
            continue
        n, k, t, name, us = int(m[1]), int(m[2]), int(m[3]), m[4], float(m[5])
        if name not in TILES_BY_NAME:
            continue
        out.setdefault((n, k), {}).setdefault(t, {})[TILES_BY_NAME[name]] = us
    return out


def choose(routes: dict[int, float], derived: int, tolerance: float) -> int:
    best = min(routes, key=lambda tile: (routes[tile], tile))
    if derived in routes and routes[derived] <= routes[best] * (1.0 + tolerance):
        return derived
    return best


def segment_is_covered(measured: list[int]) -> bool:
    """Whether the 64-255 widths of one shape may fill that segment (see WIDE_SEGMENT_ABOVE)."""
    return len(measured) >= WIDE_SEGMENT_MIN_WIDTHS and measured[-1] > WIDE_SEGMENT_ABOVE


def table_rows(bench: dict, tolerance: float) -> list[tuple[int, int, int, int, int]]:
    rows: list[tuple[int, int, int, int, int]] = []
    for (n, k), widths in sorted(bench.items()):
        for first, last in SEGMENTS:
            measured = sorted(t for t in widths if first <= t <= last)
            if first > MAX_TOKENS and not segment_is_covered(measured):
                continue
            bands: list[list[int]] = []
            for i, t in enumerate(measured):
                lo = first if i == 0 else t
                hi = measured[i + 1] - 1 if i + 1 < len(measured) else last
                tile = choose(widths[t], effective_tile(n, k, t, last=MAX_TOKENS_WIDE), tolerance)
                if bands and bands[-1][2] == tile:
                    bands[-1][1] = hi
                else:
                    bands.append([lo, hi, tile])
            rows.extend((n, k, lo, hi, tile) for lo, hi, tile in bands)
    return rows


def render_inc(rows: list[tuple[int, int, int, int, int]], source: str) -> str:
    head = [
        "// Measured rows of the SM 12.0 NVFP4 tile table (ledger T98), included by surogate_fork/nvfp4_sm120_tile_rule.h.",
        "// Generated by fork/tools/nvfp4_sm120_table.py from one sinfer_nvfp4_route_bench run on an RTX 5090; do not edit.",
        "// Each row: {rows, k, first token count, last token count, tile}; tile -1 is cuBLASLt.",
        f"// Source: {source}",
    ]
    body = [f"    {{{n}, {k}, {lo}, {hi}, {tile}}},  // {TILE_NAMES[tile]}" for n, k, lo, hi, tile in rows]
    return "\n".join(head + body) + "\n"


def summarize(bench: dict, rows: list[tuple[int, int, int, int, int]], first: int = MIN_TOKENS,
              last: int = MAX_TOKENS, label: str = "SUMMARY") -> list[str]:
    """Summed times over the measured widths first..last (the derivation of the table255 band)."""
    lines = []
    table = {}
    for n, k, lo, hi, tile in rows:
        for t in range(lo, hi + 1):
            table[(n, k, t)] = tile
    totals = {"rows": 0.0, "derived": 0.0, "table": 0.0, "best": 0.0}
    missing = 0
    for (n, k), widths in sorted(bench.items()):
        sums = {"rows": 0.0, "derived": 0.0, "table": 0.0, "best": 0.0}
        if not any(first <= t <= last for t in widths):
            continue
        for t, routes in sorted(widths.items()):
            if not first <= t <= last:
                continue
            derived = effective_tile(n, k, t, last=MAX_TOKENS_WIDE)
            # A width without a row (a 64-255 segment left to the derivation) takes the derived tile, as the header does.
            picks = {"rows": rows_rule_tile(n), "derived": derived, "table": table.get((n, k, t), derived)}
            for key, tile in picks.items():
                if tile in routes:
                    sums[key] += routes[tile]
                else:
                    missing += 1
                    sums[key] = math.nan
            sums["best"] += min(routes.values())
        for key in totals:
            totals[key] += sums[key]
        lines.append(
            f"SHAPE{'' if label == 'SUMMARY' else '_' + label.split('_', 1)[1]} n={n} k={k} rows_rule_us={sums['rows']:.1f} derived_us={sums['derived']:.1f} "
            f"table_us={sums['table']:.1f} best_us={sums['best']:.1f}"
        )
    if totals["derived"] == 0.0 or totals["table"] == 0.0:
        return lines
    lines.append(
        f"{label} rows_rule_us={totals['rows']:.1f} derived_us={totals['derived']:.1f} table_us={totals['table']:.1f} "
        f"best_us={totals['best']:.1f} derived_speedup={totals['rows'] / totals['derived']:.3f} "
        f"table_speedup={totals['rows'] / totals['table']:.3f} untimed_picks={missing}"
    )
    return lines


# ---------------------------------------------------------------------------------------------------- main
def pairs(values: list[str]) -> list[tuple[int, int]]:
    if len(values) % 2:
        raise SystemExit("shapes come in pairs: N K")
    return [(int(values[i]), int(values[i + 1])) for i in range(0, len(values), 2)]


def cmd_derive(args) -> int:
    widths = [2, 4, 8, 16, 32, 63] + ([64, 96, 128, 129, 160, 192, 255] if args.wide else [])
    last = MAX_TOKENS_WIDE if args.wide else MAX_TOKENS
    print("ESTIMATE: a model, not a measurement (see the comment above estimate_us in this file).")
    for n, k in pairs(args.shapes):
        for t in widths:
            tile = effective_tile(n, k, t, args.sm, last)
            rule = rows_rule_tile(n)
            # cuBLASLt has no model: its estimate is nan.
            est = {
                name: estimate_us(tile, n, k, args.sm, rate, t) if tile >= 0 else math.nan
                for name, rate in RATES.items()
            }
            est_rule = {
                name: estimate_us(rule, n, k, args.sm, rate, t) if rule >= 0 else math.nan
                for name, rate in RATES.items()
            }
            tiles128 = ctas(T128SWAP, n, t)
            print(
                f"DERIVE n={n} k={k} T={t} table={TILE_NAMES[tile]} rows_rule={TILE_NAMES[rule]} "
                f"ctas128={tiles128} busy128={busy(tiles128, args.sm):.3f} "
                f"est_us_measured_rate={est['measured']:.1f} est_rule_us_measured_rate={est_rule['measured']:.1f} "
                f"est_us_peak_rate={est['peak']:.1f} est_rule_us_peak_rate={est_rule['peak']:.1f}"
            )
    return 0


def cmd_from_bench(args) -> int:
    text = Path(args.log).read_text(errors="replace")
    bench = parse_bench(text)
    if not bench:
        print("from-bench: no timing lines in the log", file=sys.stderr)
        return 1
    rows = table_rows(bench, args.tolerance)
    for (n, k), widths in sorted(bench.items()):
        wide = sorted(t for t in widths if MAX_TOKENS < t <= MAX_TOKENS_WIDE)
        if wide and not segment_is_covered(wide):
            print(
                f"from-bench: n={n} k={k}: 64-255 measured only at {wide}; that band keeps the derivation "
                f"(it needs two or more widths, one above {WIDE_SEGMENT_ABOVE})",
                file=sys.stderr,
            )
    inc = render_inc(rows, f"{Path(args.log).name}, tolerance {args.tolerance}")
    if args.write:
        Path(args.write).write_text(inc)
        print(f"wrote {len(rows)} rows to {args.write}", file=sys.stderr)
    else:
        sys.stdout.write(inc)
    out = sys.stderr if not args.write else sys.stdout
    for line in summarize(bench, rows):
        print(line, file=out)
    # The table255 band, read only under SUROGATE_SERVE_NVFP4_SM120_RULE=table255.
    for line in summarize(bench, rows, MAX_TOKENS + 1, MAX_TOKENS_WIDE, "SUMMARY_64_255"):
        print(line, file=out)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("derive")
    d.add_argument("shapes", nargs="+")
    d.add_argument("--sm", type=int, default=TABLE_SM_COUNT)
    d.add_argument("--wide", action="store_true", help="table255: widths up to 255")
    d.set_defaults(func=cmd_derive)
    b = sub.add_parser("from-bench")
    b.add_argument("log")
    b.add_argument("--write")
    b.add_argument("--tolerance", type=float, default=0.03)
    b.set_defaults(func=cmd_from_bench)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
