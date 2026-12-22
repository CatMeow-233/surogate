"""Medians, spreads, the A/A noise floor and the verdict of one A/B comparison.

Rules (also written in fork/docs/card.md):
- A side's value is the median of its repeats; its spread is the range [min, max] and the relative
  range (max - min) / |median|.
- The noise floor of a metric comes from an A/A run: the baseline measured 2n times in the ABBA order,
  split into its two pseudo-sides A1 and A2. floor = max(min_noise, |median(A1) - median(A2)| / |median(A)|,
  relative range of A1 / 2, relative range of A2 / 2). Without an A/A run, the floor is the larger of
  min_noise and half the relative range of the experiment's own A samples.
- d = (median(B) - median(A)) / |median(A)|, signed so that d > 0 is better (for "lower is better"
  metrics the sign is flipped). |d| <= floor: undecided ("in the noise"). Otherwise better (or worse)
  only when every B sample is better (worse) than every A sample; overlapping samples: undecided.
  A difference inside the noise is never called a gain.
- Fewer samples than the session's repeats on either side (a series that stopped at a failed run):
  undecided, whatever the numbers say.
"""

from __future__ import annotations

import statistics


def summary(values: list[float]) -> dict | None:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None
    med = statistics.median(vals)
    lo, hi = min(vals), max(vals)
    rel = (hi - lo) / abs(med) if med else (0.0 if hi == lo else float("inf"))
    return {"n": len(vals), "median": med, "min": lo, "max": hi, "rel_range": rel, "values": vals}


def noise_floor(a1: list[float], a2: list[float], min_noise: float) -> dict:
    s1, s2 = summary(a1), summary(a2)
    if not s1 or not s2:
        return {"floor": None, "reason": "A/A 样本不足"}
    both = summary(a1 + a2)
    base = abs(both["median"]) if both["median"] else 0.0
    diff = abs(s1["median"] - s2["median"]) / base if base else (0.0 if s1["median"] == s2["median"] else float("inf"))
    floor = max(min_noise, diff, s1["rel_range"] / 2, s2["rel_range"] / 2)
    return {"floor": floor, "aa_diff": diff, "a1": s1, "a2": s2, "min_noise": min_noise}


def own_floor(a: list[float], min_noise: float) -> float | None:
    s = summary(a)
    if not s:
        return None
    return max(min_noise, s["rel_range"] / 2)


def verdict(a: list[float], b: list[float], better: str, floor: float | None, min_n: int = 2) -> dict:
    """min_n: samples each side needs before better or worse can be said (the session passes its repeats).

    With one sample per side, "every B sample beats every A sample" holds by construction, so a series
    that stopped early (a failed run) must not decide anything.
    """
    sa, sb = summary(a), summary(b)
    out = {"a": sa, "b": sb, "floor": floor}
    if not sa or not sb:
        out.update(verdict="undecided", why="样本不足")
        return out
    if sa["n"] < min_n or sb["n"] < min_n:
        out.update(verdict="undecided", why=f"样本不足：A {sa['n']} 次、B {sb['n']} 次（每侧需要 {min_n} 次）")
        return out
    ma, mb = sa["median"], sb["median"]
    if ma == 0:
        d = 0.0 if mb == 0 else float("inf") * (1 if mb > 0 else -1)
    else:
        d = (mb - ma) / abs(ma)
    out["delta"] = d
    out["ratio"] = (mb / ma) if ma else None
    if better == "none":
        out.update(verdict="undecided", why="该指标没有优劣方向，只记录")
        return out
    good = d if better == "higher" else -d
    out["gain"] = good
    if floor is None:
        out.update(verdict="undecided", why="没有噪声底")
        return out
    if abs(good) <= floor:
        out.update(verdict="undecided", why=f"差异 {good:+.2%} 在噪声底 ±{floor:.2%} 内")
        return out
    if better == "higher":
        all_better = min(sb["values"]) > max(sa["values"])
        all_worse = max(sb["values"]) < min(sa["values"])
    else:
        all_better = max(sb["values"]) < min(sa["values"])
        all_worse = min(sb["values"]) > max(sa["values"])
    if good > 0 and all_better:
        out.update(verdict="better", why=f"{good:+.2%}，超出噪声底 ±{floor:.2%}，两侧样本不重叠")
    elif good < 0 and all_worse:
        out.update(verdict="worse", why=f"{good:+.2%}，超出噪声底 ±{floor:.2%}，两侧样本不重叠")
    else:
        out.update(verdict="undecided", why=f"{good:+.2%} 超出噪声底，但两侧样本重叠")
    return out


def abba(n: int) -> list[str]:
    """Interleaved order with n repeats per side: A B B A A B B A ..."""
    pattern = ["A", "B", "B", "A"]
    order = []
    i = 0
    while order.count("A") < n or order.count("B") < n:
        side = pattern[i % 4]
        if order.count(side) < n:
            order.append(side)
        i += 1
    return order


def apply_rule(rule: dict, a: dict | None, b: dict | None, v: dict | None) -> bool | None:
    """True/False when the rule can be evaluated on the medians, None when data is missing."""
    if b is None:
        return None
    mb = b["median"]
    ok = True
    if "b_min" in rule:
        ok = ok and mb >= rule["b_min"]
    if "b_max" in rule:
        ok = ok and mb <= rule["b_max"]
    if "min_ratio" in rule or "max_ratio" in rule:
        if a is None or not a["median"]:
            return None
        ratio = mb / a["median"]
        if "min_ratio" in rule:
            ok = ok and ratio >= rule["min_ratio"]
        if "max_ratio" in rule:
            ok = ok and ratio <= rule["max_ratio"]
    if "min_delta" in rule or "max_delta" in rule:
        if a is None:
            return None
        delta = mb - a["median"]
        if "min_delta" in rule:
            ok = ok and delta >= rule["min_delta"]
        if "max_delta" in rule:
            ok = ok and delta <= rule["max_delta"]
    if "verdict" in rule:
        if v is None:
            return None
        ok = ok and v.get("verdict") == rule["verdict"]
    return ok
