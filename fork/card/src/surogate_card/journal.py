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
import sys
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


def _fsync_dir(d: Path) -> None:
    try:
        fd = os.open(d, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def write_text(path: Path, text: str, backup: bool = False) -> None:
    """Write atomically and durably: a tmp file, fsync, rename, fsync of the directory. On an error (a full disk)
    the old file stays and the partial one is removed. backup keeps the previous file as <name>.bak (a hard link
    to its data, made before the rename), the fallback when a power cut leaves the new file empty."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        if backup and path.exists():
            bak, btmp = path.with_name(path.name + ".bak"), path.with_name(path.name + ".bak.tmp")
            try:
                btmp.unlink()
            except OSError:
                pass
            try:
                os.link(path, btmp)
                os.replace(btmp, bak)
            except OSError:
                pass  # a file system without hard links: no backup, the write itself goes on
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def write_json(path: Path, data, backup: bool = False) -> None:
    """write_text() of data as strict JSON."""
    write_text(
        path,
        json.dumps(finite_json(data), ensure_ascii=False, indent=1, sort_keys=False, allow_nan=False),
        backup,
    )


_ANNOUNCED: set[str] = set()


class JournalError(ValueError):
    """state.json and its backup cannot be read: the session stops and nothing is overwritten."""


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
        self.broken = False
        if self.path.exists():
            self.data = self._load()
        else:
            self.data = {"schema": 1, "created": now(), "sessions": [], "machine": None, "steps": {}}

    def _load(self) -> dict:
        """state.json, or its backup when it cannot be read (empty or cut short after a power cut). The unreadable
        file is kept as state.json.broken-<time> before anything is written again."""
        try:
            return self._parse(self.path)
        except (OSError, ValueError) as err:
            first = err
        bak = self.path.with_name(STATE + ".bak")
        try:
            data = self._parse(bak)
        except (OSError, ValueError):
            raise JournalError(
                f"{self.path} 读不出来（{first}），也没有能读的备份 {bak.name}；没有改动任何文件。"
                "把这个目录换个名字留着，用新的 --out 重新开始。"
            ) from None
        self.broken = True  # save() keeps the unreadable file before it writes a new one
        if str(self.path) not in _ANNOUNCED:
            _ANNOUNCED.add(str(self.path))
            print(
                f"fork/dev card: {self.path} 读不出来（{first}），改用备份 {bak.name}（可能少了最后一步，"
                f"续跑会重测它）；读不出的文件在下次写入前留作 {STATE}.broken-<时间>。",
                file=sys.stderr,
            )
        return data

    @staticmethod
    def _parse(path: Path) -> dict:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("steps"), dict):
            raise ValueError("不是 card 的 state.json")
        return data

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
        if self.broken and self.path.exists():
            os.replace(self.path, self.path.with_name(f"{STATE}.broken-{now().replace(':', '')}"))
        self.broken = False
        # The backup is the last good state: never the unreadable file that was just set aside.
        write_json(self.path, self.data, backup=True)
