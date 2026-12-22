"""Switch profiles: fork/card/profiles/<name>.env, the settings of the all-on rows (ALL-*) of the catalog.

A profile is a shell file the owner can also source by hand (set -a; . <file>; set +a). It is the one source of
the switches of an all-on row: the catalog reads it, so the row and the file cannot disagree. Format:

  - the first three lines are comments and say that nothing in the file has been measured on an RTX 5090 yet and
    that best.env from a finished session replaces it;
  - every variable is one line `export NAME=VALUE` (or `NAME=VALUE`) directly below one comment line
    `# <topic> <class>：<what it does>` (topic a ledger id such as T58, class identical, tolerance or different;
    an ASCII colon works too);
  - other lines are comments or blank.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

CLASSES = ("identical", "tolerance", "different")
ASSIGN = re.compile(r"^(?:export\s+)?([A-Z][A-Z0-9_]*)=(\S*)\s*$")
NOTE = re.compile(r"^#\s*(T\d+)\s+([a-z]+)\s*[：:]\s*(\S.*)$")
HEADER_LINES = 3


class ProfileError(ValueError):
    pass


@dataclass(frozen=True)
class Var:
    name: str
    value: str
    topic: str
    cls: str
    desc: str
    profile: str

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "value": self.value,
            "topic": self.topic,
            "class": self.cls,
            "desc": self.desc,
            "profile": self.profile,
        }


def parse(path: Path) -> list[Var]:
    path = Path(path)
    name = path.name.removesuffix(".env")
    lines = path.read_text(encoding="utf-8").splitlines()
    head = "\n".join(lines[:HEADER_LINES])
    if not all(ln.startswith("#") for ln in lines[:HEADER_LINES]) or "RTX 5090" not in head or "best.env" not in head:
        raise ProfileError(
            f"{path}: the first {HEADER_LINES} lines must be comments that say nothing here is measured on an "
            "RTX 5090 yet and that best.env from a finished session replaces the file"
        )
    out: list[Var] = []
    seen: set[str] = set()
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        m = ASSIGN.match(s)
        if not m:
            raise ProfileError(f"{path}:{i + 1}: expected `export NAME=VALUE`, got {ln!r}")
        note = NOTE.match(lines[i - 1].strip()) if i else None
        if not note:
            raise ProfileError(
                f"{path}:{i + 1}: {m.group(1)} needs the line `# <topic> <class>：<what it does>` above it"
            )
        if note.group(2) not in CLASSES:
            raise ProfileError(f"{path}:{i}: class must be one of {CLASSES}, got {note.group(2)!r}")
        if m.group(1) in seen:
            raise ProfileError(f"{path}:{i + 1}: {m.group(1)} is set twice")
        seen.add(m.group(1))
        out.append(Var(m.group(1), m.group(2), note.group(1), note.group(2), note.group(3).strip(), name))
    if not out:
        raise ProfileError(f"{path}: no variable")
    return out


def load(directory: Path, names: list[str]) -> list[Var]:
    """The variables of several profiles, in file order; a variable in two of them is an error."""
    out: list[Var] = []
    for n in names:
        p = Path(directory) / f"{n}.env"
        if not p.is_file():
            raise ProfileError(f"profile {n}: {p} does not exist")
        for v in parse(p):
            if any(o.name == v.name for o in out):
                raise ProfileError(f"profile {n}: {v.name} is also set by another profile of the same row")
            out.append(v)
    return out
