"""Escaping and number formatting for the results page. Every number on the page goes through here."""

from __future__ import annotations

import html
import math

MINUS = "\u2212"  # a real minus sign: same width as the plus in tabular figures

GIB_PER = {"MiB": 1 / 1024, "GiB": 1.0, "B": 1 / 2**30, "KiB": 1 / 2**20}


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def num(v, unit: str = "") -> str:
    """12,769 / 152 / 81.4 / 0.75; None and non-finite values are a dash."""
    if not finite(v):
        return "—"
    a = abs(v)
    if a >= 1000 or (float(v).is_integer() and a >= 100):
        s = f"{v:,.0f}"
    elif a >= 100:
        s = f"{v:.0f}"
    elif a >= 10:
        s = f"{v:.1f}"
    elif a == 0:
        s = "0"
    else:
        s = f"{v:.3g}"
    s = s.replace("-", MINUS)
    return f"{s} {unit}" if unit else s


def short(v) -> str:
    """Axis labels: 0, 50k, 1.2M, 250, 0.5."""
    if not finite(v):
        return "—"
    a = abs(v)
    if a >= 1e6:
        s = f"{v / 1e6:.3g}M"
    elif a >= 1e4:
        s = f"{v / 1e3:.3g}k"
    else:
        s = f"{v:,.4g}"
    return s.replace("-", MINUS)


def pct(g, sign: bool = True) -> str:
    """A relative change: +5.6%, −0.31%, +40%."""
    if not finite(g):
        return "—"
    if g == 0:
        return "0%"
    a = abs(g) * 100
    digits = 0 if a >= 99.5 else 1 if a >= 0.95 else 2
    s = f"{g * 100:{'+' if sign else ''}.{digits}f}%"
    return s.replace("-", MINUS)


def gib(v, unit: str):
    """A memory value in GiB, or None when the unit is not a size."""
    f = GIB_PER.get(unit)
    return v * f if f is not None and finite(v) else None


def value(v, unit: str) -> str:
    """A metric value as the page shows it: sizes in GiB, the rest in their own unit."""
    g = gib(v, unit)
    if g is not None:
        return f"{g:.2f} GiB" if g < 10 else f"{g:.1f} GiB"
    if unit == "" and finite(v) and 0 <= v <= 1 and not float(v).is_integer():
        return pct(v, sign=False)  # ratios such as the draft acceptance
    return num(v, unit)


def bare(v, unit: str) -> str:
    """value() without its unit (for the ends of a range)."""
    text = value(v, unit)
    for u in ("GiB", unit):
        if u and text.endswith(" " + u):
            return text[: -len(u) - 1]
    return text
