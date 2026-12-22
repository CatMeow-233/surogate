"""The resumable state of one card session: every finished step, written atomically after each step.

A step is done once its record is in state.json. An interrupted step (Ctrl-C, a crash, a power cut)
leaves no record and runs again on resume. Skips for missing inputs, builds or time are not stored:
they are re-evaluated by the next session, so a model added between sessions is picked up.
"""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path

STATE = "state.json"


def now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)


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
