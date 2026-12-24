"""Profiler runs of the card's measurement arms (fork/card/experiments.toml, rows ARM-nsys-* and ARM-ncu-*).

    python3 -I fork/card/src/surogate_card/profile_reads.py gaps --out PREFIX [--tail-ms MS] --nsys NSYS... -- CMD...
    python3 -I fork/card/src/surogate_card/profile_reads.py ncu --csv FILE --ncu NCU... -- CMD...

gaps: runs CMD under `nsys profile --trace=cuda --cuda-graph-trace=node` (every kernel of a CUDA graph is its own
record, so the gaps between the kernels of a captured decode round are visible; the default graph-level trace shows a
whole graph as one item), exports the kernel trace with `nsys stats --report cuda_gpu_trace --format csv`, keeps the
kernels that start in the last --tail-ms of the trace (the end of a single greedy request is its decode; model load
and prefill come first) and prints one line `GAPS {json}`: the timeline of fork/card's profile step
(utilization.timeline: busy and idle shares, the gap median, p90 and maximum, the shares of the idle time in gaps under
10 us and over 1 ms) plus the kernel count per millisecond and the median kernel duration. Node-level tracing adds
its own cost per kernel, so the idle share is an upper bound of the untraced run's; these numbers are never a speed
result.

ncu: runs CMD under NCU... (the caller gives the kernel filter and the metrics), writes ncu's CSV to FILE and prints one
line per (kernel, grid, metric) `NCU kernel=<short name> grid=<x,y,z> metric=<name> n=<launches> median=<value>
unit=<unit>`, times in ns. Numbers with thousands separators are read as numbers.

Both exit with the profiled command's code (or the profiler's, when it fails first); standard library only.
"""

from __future__ import annotations

import csv
import io
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from surogate_card import utilization as U  # noqa: E402


def split_argv(argv: list[str], flag: str) -> tuple[list[str], list[str], list[str]]:
    """[options..., flag, tool..., "--", cmd...] -> (options, tool, cmd)."""
    if flag not in argv or "--" not in argv[argv.index(flag) :]:
        raise SystemExit(f"profile_reads: expected {flag} TOOL... -- CMD...")
    i = argv.index(flag)
    j = argv.index("--", i)
    return argv[:i], argv[i + 1 : j], argv[j + 1 :]


def opt(options: list[str], name: str, default: str | None = None) -> str | None:
    return options[options.index(name) + 1] if name in options else default


def tail(kernels: list[tuple[int, int]], copies: list[tuple[int, int]], tail_ms: float):
    if not kernels:
        return kernels, copies
    end = max(b for _, b in kernels)
    start = end - int(tail_ms * 1e6)
    return [k for k in kernels if k[0] >= start], [c for c in copies if c[0] >= start]


def gaps(argv: list[str]) -> int:
    options, nsys, cmd = split_argv(argv, "--nsys")
    out = opt(options, "--out")
    if not out or not nsys or not cmd:
        raise SystemExit("profile_reads gaps: --out PREFIX --nsys NSYS... -- CMD...")
    tail_ms = float(opt(options, "--tail-ms", "2000"))
    prof = [
        *nsys,
        "profile",
        "--trace=cuda",
        "--cuda-graph-trace=node",
        "--sample=none",
        "--cpuctxsw=none",
        "--force-overwrite=true",
        "-o",
        out,
        *cmd,
    ]
    code = subprocess.call(prof)
    rep = Path(out + ".nsys-rep")
    if not rep.exists():
        print(f"profile_reads gaps: nsys wrote no report {rep} (exit {code})", file=sys.stderr)
        return code or 1
    stats = subprocess.run(
        [*nsys, "stats", "-q", "--report", "cuda_gpu_trace", "--format", "csv", "--force-export=true", "--output", "-",
         str(rep)],
        capture_output=True,
        text=True,
    )
    Path(out + ".kernels.csv").write_text(stats.stdout, encoding="utf-8")
    kernels, copies = U.read_kernel_trace(stats.stdout)
    kernels, copies = tail(kernels, copies, tail_ms)
    line = U.timeline(kernels, copies)
    if line is None:
        print(f"profile_reads gaps: no kernel in the trace (nsys stats exit {stats.returncode})", file=sys.stderr)
        return code or 1
    durations = [b - a for a, b in kernels]
    line["tail_ms"] = tail_ms
    line["kernels_per_ms"] = len(kernels) / line["span_ms"] if line["span_ms"] else None
    line["kernel_median_us"] = statistics.median(durations) / 1e3
    print("GAPS " + json.dumps(line, sort_keys=True), flush=True)
    return code


def number(text: str) -> float | None:
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def short_name(name: str) -> str:
    """A kernel's identifier without return type, template arguments and parameters."""
    base = re.split(r"[<(]", name, maxsplit=1)[0].strip()
    return base.split()[-1].split("::")[-1] if base else name


# ncu scales time units per value (nsecond, usecond, msecond, second): every time is printed in ns.
TIME_NS = {"nsecond": 1.0, "usecond": 1e3, "msecond": 1e6, "second": 1e9}


def read_ncu_csv(text: str) -> dict[tuple[str, str, str], dict]:
    """ncu --csv (details page) -> {(kernel short name, grid, metric): {"unit", "values"}}; times in ns."""
    lines = text.splitlines()
    head = next((i for i, ln in enumerate(lines) if ln.startswith('"ID"')), None)
    out: dict[tuple[str, str, str], dict] = {}
    if head is None:
        return out
    for row in csv.DictReader(io.StringIO("\n".join(lines[head:]))):
        name, metric = row.get("Kernel Name"), row.get("Metric Name")
        value = number(row.get("Metric Value") or "")
        if not name or not metric or value is None:
            continue
        unit = row.get("Metric Unit") or ""
        if unit in TIME_NS:
            value, unit = value * TIME_NS[unit], "ns"
        grid = re.sub(r"[\s()]", "", row.get("Grid Size") or "") or "-"
        cell = out.setdefault((short_name(name), grid, metric), {"unit": unit, "values": []})
        cell["values"].append(value)
    return out


def ncu(argv: list[str]) -> int:
    options, tool, cmd = split_argv(argv, "--ncu")
    path = opt(options, "--csv")
    if not path or not tool or not cmd:
        raise SystemExit("profile_reads ncu: --csv FILE --ncu NCU... -- CMD...")
    with open(path, "w", encoding="utf-8") as fh:
        code = subprocess.call([*tool, "--csv", *cmd], stdout=fh)
    cells = read_ncu_csv(Path(path).read_text(encoding="utf-8", errors="replace"))
    if not cells:
        print(f"profile_reads ncu: no metric rows in {path} (ncu exit {code}; permission: ERR_NVGPUCTRPERM?)",
              file=sys.stderr)
        return code or 1
    for (kernel, grid, metric), cell in sorted(cells.items()):
        vals = cell["values"]
        print(f"NCU kernel={kernel} grid={grid} metric={metric} n={len(vals)} median={statistics.median(vals):.6g} "
              f"unit={cell['unit'] or '-'}", flush=True)
    return code


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("gaps", "ncu"):
        print(__doc__, file=sys.stderr)
        return 2
    return gaps(argv[1:]) if argv[0] == "gaps" else ncu(argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
