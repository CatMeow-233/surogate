"""The resumable state of one card session: every finished step, written atomically after each step.

A step is done once its record is in state.json. An interrupted step (Ctrl-C, a crash, a power cut)
leaves no record and runs again on resume. Skips for missing inputs, builds or time are not stored:
they are re-evaluated by the next session, so a model added between sessions is picked up.
"""

from __future__ import annotations

import datetime
import json
import math
import os
from pathlib import Path

STATE = "state.json"


def now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def finite_json(obj):
    """obj with every float that is not finite written as the string "nan", "inf" or "-inf": the files stay
    strict JSON (a NaN loss of a broken run must not make results.json unreadable outside Python)."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return "nan" if math.isnan(obj) else ("inf" if obj > 0 else "-inf")
    if isinstance(obj, dict):
        return {k: finite_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite_json(v) for v in obj]
    return obj


def write_json(path: Path, data) -> None:
    """Write atomically; on an error (a full disk) the old file stays and the partial one is removed."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(
            json.dumps(finite_json(data), ensure_ascii=False, indent=1, sort_keys=False, allow_nan=False),
            encoding="utf-8",
        )
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


# Steps that record what they ran (Session.spec): a record of one of these without "spec" was written by a card
# older than that rule and is never reused (legacy_steps).
SPEC_PREFIXES = ("capture:", "compare:", "noise:", "warm:", "speed:", "record:", "profile:")


def legacy_steps(data: dict) -> dict:
    return {
        k: r
        for k, r in (data.get("steps") or {}).items()
        if k.startswith(SPEC_PREFIXES) and isinstance(r, dict) and "spec" not in r
    }


class Journal:
    def __init__(self, out: Path):
        self.out = out
        self.path = out / STATE
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.data = {"schema": 1, "created": now(), "sessions": [], "machine": None, "steps": {}}

    @property
    def steps(self) -> dict:
        return self.data["steps"]

    def done(self, key: str) -> dict | None:
        return self.steps.get(key)

    def record(self, key: str, rec: dict) -> None:
        rec = {**rec, "key": key, "finished": now()}
        self.steps[key] = rec
        self.save()

    def forget(self, prefix: str) -> None:
        for k in [k for k in self.steps if k.startswith(prefix)]:
            del self.steps[k]
        self.save()

    def save(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        write_json(self.path, self.data)
