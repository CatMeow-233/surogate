"""Medians, spreads, the A/A noise floor and the verdict of one A/B comparison.

Rules (also written in fork/docs/card.md):
- A side's value is the median of its repeats; its spread is the range [min, max] and the relative
  range (max - min) / |median|. Values that are not finite numbers (a NaN or inf in a log) are left out,
  so such a run counts as a missing sample.
- The noise floor of a metric is the smallest change worth reporting. It comes from an A/A run: the
  baseline measured 2n times in the ABBA order, split into its two pseudo-sides A1 and A2.
  floor = max(min_noise, |median(A1) - median(A2)| / |median(A)|, relative range of A1 / 2, relative range
  of A2 / 2). Without an A/A run, the floor is the larger of min_noise and half the relative range of the
  experiment's own A samples.
- d = (median(B) - median(A)) / |median(A)|, signed so that d > 0 is better (for "lower is better"
  metrics the sign is flipped). |d| <= floor: undecided ("in the noise").
- Beyond the floor, better (or worse) needs a significance test as well: Welch's t statistic on the logarithms
  of the samples (relative effects; the raw values when one is not positive) against Student t with the
  conservative df = min(nA, nB) - 1 (it keeps the level when a switch changes the spread but not the mean;
  the Welch-Satterthwaite df does not at these alphas), two-sided p <= alpha, with
  the mean difference pointing the same way as d. Otherwise: undecided. The session sets alpha so that
  the chance of a false "better" (or "worse") in a session without real effects stays below its stated
  family rate: alpha = family_alpha / (rows * looks) (Bonferroni over the rows of the session and over the
  looks of the sequential plan, see plan()). Two sides without any spread can be tested only for a metric
  declared deterministic (min_noise = 0 or deterministic = true: counts such as the KV capacity), and then by
  the exact permutation test of complete separation: p = 2 / C(nA + nB, nB), which holds whatever the noise
  (a count that follows free device memory and sometimes moves by a page included), so two runs a side
  (p = 1/3) never decide; the A/A samples of the same baseline count as A samples (p = 1 when one of them is not
  on A's side of B). For any other metric (a sampled memory peak, a quantised timing) equal samples on each side say
  nothing about the spread, so the comparison stays undecided and the plan may add runs.
- Fewer samples than the session's repeats on either side, or any failed run in the series (a series that
  stopped at a failed run, also after a look that added runs): undecided, whatever the numbers say.
- A deterministic count whose exact test cannot reach alpha even at the last look of the plan (n_max: separation_p of
  n_max a side, the A/A samples included, is larger than alpha) is undecided and marked unreachable: more runs
  cannot decide it, so the plan adds none (wants_more).
A difference inside the noise is never called a gain, and neither is one the test cannot tell from noise.
"""

from __future__ import annotations

import math
import statistics

# Two-sided level for one test when the caller gives none (a single comparison outside a session).
DEFAULT_ALPHA = 0.01


def finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def clean(values) -> list[float]:
    return [float(v) for v in values if finite(v)]


def summary(values: list[float]) -> dict | None:
    vals = clean(values)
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


# -- Student t -------------------------------------------------------------------------------------
def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """The regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(ln) * _betacf(a, b, x) / a
    return 1.0 - math.exp(ln) * _betacf(b, a, 1.0 - x) / b


def t_two_sided(t: float, df: float) -> float:
    """P(|T| >= |t|) for Student's t with df degrees of freedom."""
    if not math.isfinite(t):
        return 0.0
    return betainc(df / 2.0, 0.5, df / (df + t * t))


def separation_p(na: int, nb: int) -> float:
    """Two-sided p of the exact permutation test when every B sample lies beyond every A sample."""
    return min(1.0, 2.0 / math.comb(na + nb, nb))


def conservative_df(na: int, nb: int) -> float:
    """Degrees of freedom of the Welch statistic: min(nA, nB) - 1 (Hsu; Banerjee), not Welch-Satterthwaite.

    The Satterthwaite df is liberal at the session's small alphas when the sides have different spreads (a switch
    that adds jitter but does not move the mean): with sigma 0.5 % on A and 3 % on B, 4 runs a side and alpha =
    0.0027 it rejects about twice as often as alpha. min(nA, nB) - 1 keeps the level for any ratio of the spreads
    (normal noise), at the cost of power when the spreads are equal."""
    return float(max(1, min(na, nb) - 1))


def welch(a: list[float], b: list[float], exact: bool = False, pool_a: list[float] | None = None) -> dict | None:
    """Welch's t statistic for mean(B) - mean(A), on logarithms when every value is positive, judged against
    Student t with the conservative df (conservative_df()).

    Returns {"t", "df", "p", "diff", "scale"} or None with fewer than two samples on a side. Two sides
    without spread: with exact (a deterministic count) p is the exact permutation p of complete separation
    (separation_p; the pool_a samples count as A samples), 1 when the sides are equal or a pool_a sample is not
    separated from B; without
    it p is None (no test is possible: the spread is unknown, not zero).
    """
    a, b = clean(a), clean(b)
    if len(a) < 2 or len(b) < 2:
        return None
    log = all(v > 0 for v in a + b)
    xa = [math.log(v) for v in a] if log else a
    xb = [math.log(v) for v in b] if log else b
    ma, mb = statistics.fmean(xa), statistics.fmean(xb)
    va, vb = statistics.variance(xa), statistics.variance(xb)
    diff = mb - ma
    se2 = va / len(xa) + vb / len(xb)
    scale = "log" if log else "raw"
    df = conservative_df(len(xa), len(xb))
    if se2 <= 0.0:
        # The A/A samples join A (a fixed choice: always, never only when they help); when one of them is not
        # beyond B's value on A's side, A and B are not separated and the test says nothing (p = 1).
        pool = clean(pool_a or [])
        sep = all((v < b[0]) if diff > 0 else (v > b[0]) for v in pool)
        na = len(a) + len(pool)
        return {
            "t": (math.copysign(math.inf, diff) if diff else 0.0) if exact else None,
            "df": None,
            "p": (separation_p(na, len(b)) if diff and sep else 1.0) if exact else None,
            "diff": diff,
            "scale": scale,
        }
    t = diff / math.sqrt(se2)
    return {"t": t, "df": df, "p": t_two_sided(t, df), "diff": diff, "scale": scale}


def plan(n0: int, looks: int, step: int = 2) -> list[int]:
    """The sample sizes per side at which a comparison is judged: n0, n0 + step, ... (looks of them)."""
    return [n0 + step * i for i in range(max(1, looks))]


def test_alpha(family_alpha: float, rows: int, looks: int) -> float:
    """The two-sided level of one test: Bonferroni over the rows of a session and the looks of the plan."""
    return family_alpha / (max(1, rows) * max(1, looks))


def t_critical(alpha: float, df: float) -> float:
    """The t with P(|T| >= t) = alpha (bisection on t_two_sided)."""
    lo, hi = 0.0, 1.0
    while t_two_sided(hi, df) > alpha and hi < 1e6:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        if t_two_sided(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


# More runs are spent only when the series, continued to the end of the plan with the same means and spreads,
# would reach at least this share of the critical t (a futility rule: it can only stop a series early, as
# undecided, so it never adds a false verdict).
FUTILITY = 0.5


def wants_more(v: dict, n: int, n_max: int) -> bool:
    """More runs can decide this comparison: it is undecided on a complete series, the change is beyond the
    noise floor (favourable or not), the plan has another look left, and the t statistic projected to the end
    of the plan (|t| * sqrt(n_max / n)) reaches FUTILITY times the critical t there. A change inside the floor
    stays undecided whatever the next runs say, so it gets none."""
    if n >= n_max or v.get("verdict") != "undecided" or v.get("floor") is None:
        return False
    if "gain" not in v or not finite(v["gain"]) or v.get("short") or v.get("unreachable"):
        return False
    if abs(v["gain"]) <= v["floor"]:
        return False
    t = v.get("t")
    if not finite(t):
        return True
    need = FUTILITY * t_critical(v.get("alpha", DEFAULT_ALPHA), conservative_df(n_max, n_max))
    return abs(t) * math.sqrt(n_max / n) >= need


def verdict(
    a: list[float],
    b: list[float],
    better: str,
    floor: float | None,
    min_n: int = 2,
    alpha: float | None = None,
    exact: bool = False,
    pool_a: list[float] | None = None,
    failed: int = 0,
    n_max: int | None = None,
) -> dict:
    """min_n: samples each side needs before better or worse can be said (the session passes its repeats).

    exact: the metric is deterministic (deterministic()): two sides without spread get the exact permutation
    test (welch()), with pool_a (A/A samples of the same baseline) as further A samples.

    alpha: the two-sided level of the test (the session's test_alpha()); DEFAULT_ALPHA when None.
    With one sample per side nothing can be said, so a series that stopped early (a failed run) must not
    decide anything.

    failed: failed runs of the series. Any of them makes the comparison undecided (the series stopped there, and a
    crash says nothing about the speed of the runs that finished).

    n_max: the samples per side at the last look of the plan. A deterministic count that the exact test could not
    decide even there is marked unreachable (see the module text).
    """
    alpha = DEFAULT_ALPHA if alpha is None else alpha
    sa, sb = summary(a), summary(b)
    out = {"a": sa, "b": sb, "floor": floor, "alpha": alpha}
    if not sa or not sb:
        out.update(verdict="undecided", why="样本不足", short=True)
        return out
    if sa["n"] < min_n or sb["n"] < min_n:
        out.update(
            verdict="undecided", why=f"样本不足：A {sa['n']} 次、B {sb['n']} 次（每侧需要 {min_n} 次）", short=True
        )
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
    if failed:
        out.update(
            verdict="undecided",
            why=f"速度运行失败 {failed} 次：这一串在失败处停下，不判定",
            short=True,
            failed=failed,
        )
        return out
    if floor is None:
        out.update(verdict="undecided", why="没有噪声底")
        return out
    if abs(good) <= floor:
        out.update(verdict="undecided", why=f"差异 {good:+.2%} 在噪声底 ±{floor:.2%} 内")
        return out
    w = welch(sa["values"], sb["values"], exact, pool_a)
    if w is None:
        out.update(verdict="undecided", why="样本不足，不能检验")
        return out
    if w["p"] is None:
        out.update(
            verdict="undecided",
            why=f"{good:+.2%} 超出噪声底，但两侧各次的值都相同，不能检验（这个指标不是确定性的计数）",
        )
        return out
    out["p"] = w["p"]
    if w["df"] is None and n_max is not None and w["p"] > alpha:
        reach = separation_p(n_max + len(clean(pool_a or [])), n_max)
        if reach > alpha:
            out.update(
                verdict="undecided",
                unreachable=True,
                why=(
                    f"{good:+.2%} 超出噪声底，但这个计数的精确检验即使测满计划的每侧 {n_max} 次，"
                    f"p 最小也只有 {reach:.2g}，达不到 ≤ {alpha:.2g}：这一层的检验判不出，不再加测"
                ),
            )
            return out
    if finite(w["t"]):
        out["t"] = w["t"]
    same_way = (w["diff"] > 0) == (d > 0) and w["diff"] != 0
    name = "t 检验" if w["df"] is not None else f"两侧各次都相同，精确置换检验（A {sa['n']} 次、B {sb['n']} 次）"
    test = f"{name} p={w['p']:.2g}，需要 ≤ {alpha:.2g}"
    if w["p"] <= alpha and same_way:
        word = "better" if good > 0 else "worse"
        out.update(verdict=word, why=f"{good:+.2%}，超出噪声底 ±{floor:.2%}，{test}")
    elif not same_way:
        out.update(verdict="undecided", why=f"{good:+.2%} 超出噪声底，但中位数与均值的方向不一致")
    else:
        out.update(verdict="undecided", why=f"{good:+.2%} 超出噪声底，但证据不够（{test}）")
    return out


def deterministic(spec: dict, default_min_noise: float) -> bool:
    """Whether a metric of the catalog is a deterministic count: deterministic = true, or min_noise = 0."""
    if "deterministic" in spec:
        return bool(spec["deterministic"])
    return float(spec.get("min_noise", default_min_noise)) == 0.0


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


def claims_gain(rule: dict, better: str | None) -> bool:
    """Whether a rule asks for an improvement in the metric's own direction (B faster, smaller or larger than
    A by a margin), as opposed to a bound that says "not worse than"."""
    if better not in ("higher", "lower"):
        return False
    up = better == "higher"
    return (
        ("min_ratio" in rule and rule["min_ratio"] > 1.0 and up)
        or ("max_ratio" in rule and rule["max_ratio"] < 1.0 and not up)
        or ("min_delta" in rule and rule["min_delta"] > 0 and up)
        or ("max_delta" in rule and rule["max_delta"] < 0 and not up)
    )


RELATIVE_KEYS = ("min_ratio", "max_ratio", "min_delta", "max_delta")


def tested_gain(rule: dict, better: str | None) -> bool:
    """A rule that holds only on a tested verdict: verdict = "better", or a margin that claims_gain()."""
    return rule.get("verdict") == "better" or claims_gain(rule, better)


def b_only(rule: dict) -> bool:
    """A bound on B alone (b_min, b_max): for rows whose A side cannot run, so no A/B test exists."""
    return any(k in rule for k in ("b_min", "b_max")) and not any(k in rule for k in RELATIVE_KEYS + ("verdict",))


def not_worse_bound(rule: dict, better: str | None) -> bool:
    """A median bound that says "not worse than" (min_ratio = 0.99 for a speed and the like): it holds only when the
    metric is not judged worse, and it can never confirm an experiment by itself."""
    return any(k in rule for k in RELATIVE_KEYS) and not claims_gain(rule, better)


def claimed_change(rule: dict) -> str | None:
    """The direction of the change a ratio or delta bound asserts: "up" (min_ratio > 1, min_delta > 0), "down"
    (max_ratio < 1, max_delta < 0), None when the bound also holds for no change at all (or asserts both ways)."""
    up = ("min_ratio" in rule and rule["min_ratio"] > 1.0) or ("min_delta" in rule and rule["min_delta"] > 0)
    down = ("max_ratio" in rule and rule["max_ratio"] < 1.0) or ("max_delta" in rule and rule["max_delta"] < 0)
    return "up" if up and not down else "down" if down and not up else None


def refute_tested(rule: dict, v: dict | None) -> bool:
    """Whether a refute rule that holds on the medians is backed by a test, so that it may refute the experiment.

    A rule on the verdict (verdict = "worse") is the test itself, and a bound on B alone (b_only) has no A/B test
    to wait for. A ratio or delta bound holds only when the metric's verdict is decided in the direction the bound
    asserts (B slower by more than x: the verdict must be worse); a bound that no change at all also satisfies
    ("B not more than 5 % faster") is never tested. Noise in the medians alone refutes nothing."""
    if "verdict" in rule or b_only(rule):
        return True
    if not any(k in rule for k in RELATIVE_KEYS) or not v:
        return False
    better = v.get("better")
    way = claimed_change(rule)
    if better not in ("higher", "lower") or way is None:
        return False
    need = "better" if (way == "up") == (better == "higher") else "worse"
    return v.get("verdict") == need


def apply_rule(rule: dict, a: dict | None, b: dict | None, v: dict | None, better: str | None = None) -> bool | None:
    """True/False when the rule can be evaluated on the medians, None when data is missing.

    better: the metric's direction. A rule that claims an improvement on the medians (claims_gain) holds
    only when the verdict is "better" as well, so that noise cannot confirm it; a "not worse" bound
    (not_worse_bound) does not hold when the verdict is "worse".
    """
    if b is None:
        return None
    if claims_gain(rule, better) and (v is None or v.get("verdict") != "better"):
        return False
    if (
        better in ("higher", "lower")
        and not_worse_bound(rule, better)
        and v is not None
        and v.get("verdict") == "worse"
    ):
        return False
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
