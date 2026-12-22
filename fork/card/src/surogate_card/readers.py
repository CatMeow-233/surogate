"""Metric readers: turn the files of one run into numbers and series.

A run directory holds stdout.txt and stderr.txt (command workloads), server.log (serve workloads:
the server's stdout and stderr), client.out and client.err (the last client command), gpu.csv (the
nvidia-smi sampler: used MiB, SM clock, power, temperature) and run.json (exit code, wall time, ready).
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

UNIT_MIB = {"B": 1 / 2**20, "KiB": 1 / 1024, "MiB": 1.0, "GiB": 1024.0, "TiB": 2**20}
SOURCE_FILES = {"client": "client.out", "server": "server.log", "stdout": "stdout.txt", "stderr": "stderr.txt"}


class ReadError(ValueError):
    pass


def _text(run_dir: Path, spec: dict) -> str:
    if "file" in spec:
        p = Path(spec["file"])
        if not p.is_absolute():
            p = run_dir / p
        return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
    src = spec.get("source", "stdout")
    if src == "log":
        parts = [run_dir / n for n in ("stdout.txt", "stderr.txt", "server.log", "client.out", "client.err")]
        return "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in parts if p.exists())
    p = run_dir / SOURCE_FILES[src]
    return p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""


def aggregate(values: list, agg: str, skip: int = 0):
    values = values[skip:]
    if agg == "list":
        return values
    if not values:
        return None
    if agg == "ratio_of_sums":
        num = sum(v[0] for v in values)
        den = sum(v[1] for v in values)
        return num / den if den else None
    nums = [float(v) for v in values]
    return {
        "last": nums[-1],
        "first": nums[0],
        "median": statistics.median(nums),
        "max": max(nums),
        "min": min(nums),
        "sum": sum(nums),
        "count": float(len(nums)),
    }[agg]


def read_regex(run_dir: Path, spec: dict):
    pattern = re.compile(spec["pattern"], re.MULTILINE)
    agg = spec.get("agg", "last")
    vals = []
    for m in pattern.finditer(_text(run_dir, spec)):
        if agg == "ratio_of_sums":
            vals.append((float(m.group(1)), float(m.group(2))))
        elif agg == "count":
            vals.append(1.0)
        else:
            v = float(m.group(spec.get("group", 1)))
            if "unit_group" in spec:  # the engine prints bytes as "<x> MiB" or "<x> GiB"
                v *= UNIT_MIB.get(m.group(spec["unit_group"]), 1.0)
            vals.append(v)
    if agg == "count":
        return float(len(vals[spec.get("skip", 0) :]))
    out = aggregate(vals, agg, spec.get("skip", 0))
    if out is not None and agg != "list":
        out *= spec.get("scale", 1.0)
    return out


def _dig(obj, path: str):
    for part in path.split("."):
        if not isinstance(obj, dict) or part not in obj:
            return None
        obj = obj[part]
    return obj


def read_json(run_dir: Path, spec: dict):
    text = _text(run_dir, spec).strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        # The last JSON object printed on its own lines.
        start = text.rfind("\n{")
        obj = json.loads(text[start + 1 :] if start >= 0 else text[text.find("{") :])
    val = _dig(obj, spec["key"])
    return None if val is None else float(val) * spec.get("scale", 1.0)


def train_log_entries(path: Path) -> list[dict]:
    """The native trainer's JSON log ("[", one object per line, "]"), read even while it is incomplete."""
    entries = []
    if not path.exists():
        return entries
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip().rstrip(",")
        if line.startswith("{"):
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return entries


def read_train_log(run_dir: Path, spec: dict):
    path = Path(spec.get("file", "train-log.json"))
    if not path.is_absolute():
        path = run_dir / path
    entries = train_log_entries(path)
    steps = [e for e in entries if e.get("log") == "step"]
    evals = [e for e in entries if e.get("log") == "eval"]
    field = spec["field"]
    skip = spec.get("skip", 0)
    if field == "tok_s":
        s = steps[skip:]
        tok = sum(e["step_tokens"] for e in s)
        ms = sum(e["duration_ms"] for e in s)
        return 1000.0 * tok / ms if ms else None
    if field == "step_ms":
        return aggregate([e["duration_ms"] for e in steps], "median", skip)
    if field == "eval_ms":
        return float(sum(e["duration_ms"] for e in evals)) if evals else None
    if field in ("loss", "norm"):
        return [e.get(field) for e in steps]
    if field == "eval_loss":
        return [e.get("loss") for e in evals]
    if field.startswith("step."):
        return [e.get(field[5:]) for e in steps]
    raise ReadError(f"train_log: unknown field {field}")


def read_jsonl(run_dir: Path, spec: dict):
    path = Path(spec["file"])
    if not path.is_absolute():
        path = run_dir / path
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    where = spec.get("where", {})
    rows = [r for r in rows if all(_dig(r, k) == v for k, v in where.items())]
    agg = spec.get("agg", "median")
    if agg == "ratio_of_sums":
        pairs = [(_dig(r, spec["num"]) or 0, _dig(r, spec["den"]) or 0) for r in rows]
        return aggregate(pairs, agg, spec.get("skip", 0))
    vals = [_dig(r, spec["num"]) for r in rows]
    vals = [v for v in vals if v is not None]
    return aggregate(vals, agg, spec.get("skip", 0))


def gpu_samples(run_dir: Path) -> list[dict]:
    p = run_dir / "gpu.csv"
    out = []
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 4:
            continue

        def num(x):  # nvidia-smi prints "[N/A]" for fields a board does not report
            try:
                return float(x)
            except ValueError:
                return None

        sample = dict(zip(("mib", "sm_mhz", "watts", "temp_c"), map(num, parts[:4])))
        if sample["mib"] is not None:
            out.append(sample)
    return out


def read_gpu(run_dir: Path, spec: dict, run: dict):
    samples = gpu_samples(run_dir)
    if not samples:
        return None
    field = spec["field"]
    if field == "peak_mib":
        return max(s["mib"] for s in samples)
    if field == "peak_delta_mib":
        return max(s["mib"] for s in samples) - float(run.get("gpu_used_before_mib") or 0.0)

    def present(key):
        return [s[key] for s in samples if s[key] is not None]

    if field == "sm_mhz_median":
        return statistics.median(present("sm_mhz")) if present("sm_mhz") else None
    if field == "watts_median":
        return statistics.median(present("watts")) if present("watts") else None
    if field == "temp_max":
        return max(present("temp_c")) if present("temp_c") else None
    raise ReadError(f"gpu: unknown field {field}")


def read_run(run: dict, spec: dict):
    field = spec["field"]
    if field == "wall_s":
        return run.get("wall_s")
    if field == "ready":
        return 1.0 if run.get("ready") else 0.0
    if field == "ready_s":
        return run.get("ready_s")
    if field == "exit_code":
        return float(run.get("exit_code", -1))
    raise ReadError(f"run: unknown field {field}")


def read(run_dir: Path, spec: dict, run: dict):
    reader = spec["reader"]
    if reader == "regex":
        return read_regex(run_dir, spec)
    if reader == "json":
        return read_json(run_dir, spec)
    if reader == "train_log":
        return read_train_log(run_dir, spec)
    if reader == "jsonl":
        return read_jsonl(run_dir, spec)
    if reader == "gpu":
        return read_gpu(run_dir, spec, run)
    if reader == "run":
        return read_run(run, spec)
    raise ReadError(f"unknown reader {reader}")


def read_all(run_dir: Path, specs: dict, run: dict) -> tuple[dict, dict]:
    values, errors = {}, {}
    for name, spec in specs.items():
        try:
            values[name] = read(run_dir, spec, run)
        except (ReadError, OSError, ValueError, KeyError, IndexError, TypeError) as err:
            values[name] = None
            errors[name] = f"{type(err).__name__}: {err}"
    return values, errors
