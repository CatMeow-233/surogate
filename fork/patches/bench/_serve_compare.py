"""Validation and comparison shared by the greedy, sampled and lookup serve clients."""

from __future__ import annotations

import json
import math


def _index(rows) -> dict[str, dict]:
    """Validate before indexing so a duplicate key cannot hide an invalid reply."""
    indexed = {}
    for line, row in enumerate(rows, 1):
        key = row.get("key") if isinstance(row, dict) else None
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"line {line} has no request key")
        if key in indexed:
            raise ValueError(f"duplicate request key {key}")
        # Normalize optional OpenAI text fields without mutating the captured response.
        row = row.copy()
        for field in ("reasoning", "text"):
            if row.get(field) is None:
                row[field] = ""
            if not isinstance(row[field], str):
                raise ValueError(f"{key} has invalid {field}")
        if not (row["reasoning"].strip() or row["text"].strip()):
            raise ValueError(f"{key} has no generated text or reasoning")
        if type(row.get("tokens")) is not int or row["tokens"] <= 0:
            raise ValueError(f"{key} has invalid tokens {row.get('tokens')!r}")
        if row.get("finish") not in ("stop", "length"):
            raise ValueError(f"{key} has invalid finish {row.get('finish')!r}")
        variant = row.get("variant", {})
        if not isinstance(variant, dict):
            raise ValueError(f"{key} has invalid variant")
        values = row.get("logprobs")
        if variant.get("logprobs") or values is not None:
            if (not isinstance(values, list) or len(values) != row["tokens"]
                    or any(type(x) not in (float, int) or not math.isfinite(x) for x in values)):
                raise ValueError(f"{key} needs one finite logprob per completion token")
        indexed[key] = row
    if not indexed:
        raise ValueError("no requests")
    return indexed


def write_results(path, results: list[dict]) -> bool:
    """Keep the original capture for diagnosis even when a response is incomplete."""
    with open(path, "w", encoding="utf-8") as out:
        for row in results:
            out.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"{len(results)} requests written to {path}")
    try:
        _index(results)
    except ValueError as exc:
        print(f"{exc}: nothing to compare")
        return False
    return True


def _load(path):
    with open(path, encoding="utf-8") as f:
        try:
            return _index(map(json.loads, f))
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc


def compare(path_a, path_b, *, sampled: bool = False) -> int:
    try:
        a, b = _load(path_a), _load(path_b)
    except ValueError as exc:
        print(f"{exc}: nothing was compared")
        return 1
    if a.keys() != b.keys():
        print("the two runs hold different requests", sorted(a.keys() ^ b.keys())[:20])
        return 1

    # Lookup timing varies between runs. Only compare request settings and generated output.
    fields = ("prompt_sha256", "variant", "reasoning", "text", "tokens", "finish")
    if sampled:
        fields += ("seed", "logprobs")
    changed = 0
    for key in sorted(a):
        differences = [f for f in fields if a[key].get(f) != b[key].get(f)]
        if differences:
            if changed < 20:
                labels = ["log-probabilities" if f == "logprobs" else f for f in differences]
                details = [f"{f}={a[key][f]!r} vs {b[key][f]!r}" for f in differences if f in ("tokens", "finish")]
                print(f"{', '.join(labels)} differ: {key}", *details)
            changed += 1
    print(f"{len(a)} requests, {changed} differ")
    return int(changed != 0)
