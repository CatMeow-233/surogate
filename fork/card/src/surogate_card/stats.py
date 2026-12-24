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
  Welch-Satterthwaite df, at the reduced level alpha * k(alpha, n) of K_TABLE (calibrated so that the false rate
  stays at or below alpha for ANY ratio of the two spreads: the Satterthwaite df alone is liberal at these alphas
  when a switch changes the spread but not the mean); where the table does not apply, the conservative
  df = min(nA, nB) - 1 at alpha (test_level). Two-sided p <= that level, with the mean difference pointing the
  same way as d. Otherwise: undecided. The session sets alpha so that the chance of a false "better" (or
  "worse") in a session stays below its stated family rate: alpha = family_alpha / (rows * deciding looks)
  (Bonferroni over the rows of the session and over the looks of the sequential plan that decide, see plan() and
  decision_looks(): a look of fewer than DECIDE_N = 4 runs a side only decides whether to add runs); the deciding
  looks of a row share its level unevenly, most of it at the last look (look_level, LOOK_WEIGHTS). Two sides
  without any spread can be tested only for a metric declared deterministic (min_noise = 0 or deterministic = true: counts such as
  the KV capacity), and then by the exact permutation test of complete separation: p = 2 / C(nA + nB, nB), which holds whatever the noise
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
    """min(nA, nB) - 1 (Hsu; Banerjee): with these df the Welch statistic keeps its level for any ratio of the two
    spreads (normal noise). Used where the calibrated level does not apply (k_factor() is None)."""
    return float(max(1, min(na, nb) - 1))


def satterthwaite_df(va: float, vb: float, na: int, nb: int) -> float:
    """The Welch-Satterthwaite degrees of freedom of the two sample variances."""
    qa, qb = va / na, vb / nb
    den = (qa * qa / (na - 1) if na > 1 else 0.0) + (qb * qb / (nb - 1) if nb > 1 else 0.0)
    return (qa + qb) ** 2 / den if den > 0 else float(max(1, min(na, nb) - 1))


# -- the calibrated level ----------------------------------------------------------------------------------------
# With the Satterthwaite df the Welch test is liberal at small levels when the two sides have different spreads (a
# switch that adds jitter but does not move the mean): at 4 runs a side and alpha = 0.0027 the worst ratio of the
# spreads (about 6) gives a false rate of 2.0 alpha. So a test that should hold alpha is run at the reduced level
# alpha * k(alpha, n): k is the largest factor whose false rate stays at or below alpha for every ratio of the
# spreads (normal noise on the log scale, n runs a side, no effect), computed by quadrature
# (simulate.false_rate, `python3 -m surogate_card.simulate --calibrate`), times the safety margin K_MARGIN and
# rounded down. It is a property of one test: every Bonferroni sum of the session (rows, looks, bisection nodes)
# stays what it says. Between the alphas of the grid k is interpolated from below (k_factor); n outside the table,
# alpha below the grid, unequal n and the cells with k = 0 (where the reduced Satterthwaite test would be stricter
# than the conservative one, uses_satterthwaite) use the conservative df at alpha itself. Two runs a side never
# decide: see decision_looks().
K_MARGIN = 0.97
K_ALPHAS = tuple(10 ** (-1 - i / 3) for i in range(13))  # 0.1, 0.046, 0.022, 0.01, ... 1e-5
# k(alpha, n): n runs a side (rows), the alphas of K_ALPHAS (columns). Regenerate with --calibrate.
K_TABLE: dict[int, tuple[float, ...]] = {
    3: (0.893, 0.779, 0.621, 0.451, 0.302, 0.189, 0.111, 0.0636, 0.035, 0.0188, 0.01, 0.00521, 0.00269),
    4: (0.926, 0.854, 0.74, 0.596, 0.444, 0.308, 0.199, 0.121, 0.071, 0.04, 0.0219, 0.0117, 0.00619),
    5: (0.942, 0.893, 0.814, 0.703, 0.572, 0.436, 0.312, 0.21, 0.134, 0.0815, 0.0474, 0.0268, 0.0147),
    6: (0.949, 0.916, 0.859, 0.774, 0.667, 0.546, 0.423, 0.311, 0.217, 0.143, 0.0906, 0.0549, 0.032),
    7: (0.955, 0.931, 0.887, 0.822, 0.736, 0.632, 0.52, 0.408, 0.306, 0.218, 0.149, 0.0975, 0.0612),
    8: (0.957, 0.939, 0.906, 0.854, 0.785, 0.698, 0.599, 0.494, 0.391, 0.298, 0.217, 0.151, 0.102),
    9: (0.96, 0.945, 0.919, 0.877, 0.821, 0.747, 0.661, 0.566, 0.468, 0.374, 0.288, 0.213, 0.152),
    10: (0.962, 0.95, 0.928, 0.895, 0.846, 0.785, 0.71, 0.626, 0.535, 0.443, 0.356, 0.276, 0.207),
    11: (0.963, 0.952, 0.935, 0.907, 0.867, 0.813, 0.75, 0.674, 0.592, 0.505, 0.419, 0.338, 0.264),
    12: (0.965, 0.955, 0.941, 0.917, 0.883, 0.837, 0.781, 0.714, 0.639, 0.559, 0.477, 0.396, 0.32),
    13: (0.965, 0.958, 0.945, 0.924, 0.895, 0.856, 0.806, 0.747, 0.679, 0.605, 0.528, 0.45, 0.374),
    14: (0.966, 0.959, 0.947, 0.93, 0.905, 0.871, 0.827, 0.773, 0.713, 0.645, 0.573, 0.498, 0.424),
}


def uses_satterthwaite(alpha: float, n: int, k: float) -> bool:
    """Whether the reduced Satterthwaite test is the better one at equal spreads: its critical t at the df of equal
    spreads (2n - 2) is below the conservative test's at alpha (n - 1 df)."""
    return k > 0 and t_critical(alpha * k, 2.0 * (n - 1)) < t_critical(alpha, float(n - 1))


def k_factor(alpha: float, n: int) -> float | None:
    """k(alpha, n) from K_TABLE, None where the table does not apply (n not in it, alpha below its grid, a cell 0).

    Between two alphas of the grid log k is interpolated linearly in log alpha. log k is concave in log alpha (the
    second differences of every row of the table are negative, test_robustness checks it), so the line between two
    cells lies below the curve: the interpolated factor is at most the calibrated one (about 0.96 of it at the
    midpoints, the safety margin included). Above the grid the factor of its largest alpha is used (k grows with
    alpha)."""
    row = K_TABLE.get(n)
    if row is None or not (alpha >= K_ALPHAS[-1] * (1 - 1e-9)):
        return None
    if alpha >= K_ALPHAS[0]:
        return row[0] or None
    f = (-math.log10(alpha) - 1) * 3  # position on the grid: K_ALPHAS[i] = 10^(-1 - i/3)
    i = min(len(K_ALPHAS) - 2, int(f))
    w = min(1.0, f - i)
    if not (row[i] and row[i + 1]):
        return None
    return math.exp(math.log(row[i]) * (1 - w) + math.log(row[i + 1]) * w)


def test_level(alpha: float, na: int, nb: int) -> tuple[str, float]:
    """("satterthwaite", alpha * k) where the calibration applies (equal n in the table), else ("conservative",
    alpha)."""
    k = k_factor(alpha, na) if na == nb else None
    return ("satterthwaite", alpha * k) if k else ("conservative", alpha)


def welch(
    a: list[float], b: list[float], exact: bool = False, pool_a: list[float] | None = None, alpha: float | None = None
) -> dict | None:
    """Welch's t statistic for mean(B) - mean(A), on logarithms when every value is positive.

    The test that keeps the two-sided level alpha (DEFAULT_ALPHA when None) for any ratio of the spreads: equal n in
    K_TABLE: Student t with the Welch-Satterthwaite df at the reduced level alpha * k_factor(); otherwise the
    conservative df at alpha (test_level). Returns {"t", "df", "rule", "level", "p", "diff", "scale"}: decided when
    p <= level. None with fewer than two samples on a side. Two sides without spread: with exact (a deterministic
    count) p is the exact permutation p of complete separation (separation_p; the pool_a samples count as A
    samples) at level alpha, 1 when the sides are equal or a pool_a sample is not separated from B; without it p is
    None (no test is possible: the spread is unknown, not zero).
    """
    alpha = DEFAULT_ALPHA if alpha is None else alpha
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
    if se2 <= 0.0:
        # The A/A samples join A (a fixed choice: always, never only when they help); when one of them is not
        # beyond B's value on A's side, A and B are not separated and the test says nothing (p = 1).
        pool = clean(pool_a or [])
        sep = all((v < b[0]) if diff > 0 else (v > b[0]) for v in pool)
        na = len(a) + len(pool)
        return {
            "t": (math.copysign(math.inf, diff) if diff else 0.0) if exact else None,
            "df": None,
            "rule": "exact" if exact else None,
            "level": alpha,
            "p": (separation_p(na, len(b)) if diff and sep else 1.0) if exact else None,
            "diff": diff,
            "scale": scale,
        }
    rule, level = test_level(alpha, len(xa), len(xb))
    ws = satterthwaite_df(va, vb, len(xa), len(xb))
    df = ws if rule == "satterthwaite" else conservative_df(len(xa), len(xb))
    t = diff / math.sqrt(se2)
    return {
        "t": t,
        "df": df,
        "rule": rule,
        "level": level,
        "p": t_two_sided(t, df),
        "diff": diff,
        "scale": scale,
        "shape": ws / max(1, min(len(xa), len(xb)) - 1),  # wants_more projects the Satterthwaite df with it
    }


def plan(n0: int, looks: int, step: int = 2) -> list[int]:
    """The sample sizes per side at which a comparison is judged: n0, n0 + step, ... (looks of them)."""
    return [n0 + step * i for i in range(max(1, looks))]


# The fewest runs a side at which a look of the plan decides. With two a side the t test has one or two degrees of
# freedom: it can hardly decide anything at the session's levels (a critical t of 25 or more), and the
# Satterthwaite df is far too liberal there (worst at spread ratios of 50 to 300). With three a side (the first look
# of a full session) the calibrated factor is small (k = 0.21 at alpha 0.0026: an effective level of about 5e-4 with
# 2 to 4 df), so that look decides only gains of 10 % or more, which the next look decides as well; its share of
# alpha is worth more on the later looks (simulated, full session at 1 % noise: a true 2 % gain found in 42 % of rows
# instead of 35 %, 2 % noise and +5 %: 68 % instead of 61 %, the same runs per row). So a look of fewer than four
# runs a side only decides whether to add runs (wants_more) and gets no share of the level.
DECIDE_N = 4


def decision_looks(plan_: list[int]) -> list[int]:
    """The looks of the plan that decide: those with at least DECIDE_N runs a side (all of them when none has)."""
    return [n for n in plan_ if n >= DECIDE_N] or list(plan_)


def test_alpha(family_alpha: float, rows: int, looks: int) -> float:
    """The two-sided level of one test averaged over the deciding looks of the plan (decision_looks): Bonferroni over
    the rows of a session and those looks. look_level() gives the level of each look: the shares of LOOK_WEIGHTS, so
    the looks of one row still add up to looks * test_alpha()."""
    return family_alpha / (max(1, rows) * max(1, looks))


# The shares of a row's level (looks * test_alpha) that its deciding looks get, first to last (a weighted Bonferroni:
# they add up to 1). An even split wastes level on the first deciding look: a change that it can decide is mostly a
# large one that the last look decides as well, while a small change is decided, if at all, at the last look.
# Simulated through the real code (simulate.py, quick session, 10 rows, plan 2, 4, 6, 1000 sessions a cell; even split
# -> 0.2 / 0.8): 1 % noise and a true +2 % gain found in 30 % -> 38 % of rows, +3 % 74 % -> 82 %, 2 % noise and +5 %
# 52 % -> 62 %; a row without effect gets 0.1 (2 % noise: 0.3) more runs, a row with a large gain, now mostly decided
# at the last look, about 1.2 more. Every look's test keeps its own level (K_TABLE), so the false rate of a row stays
# at most the sum, looks * test_alpha, however the shares are set. More than three deciding looks: the last gets 0.7,
# the others share 0.3 in proportion to 1, 2, 3, ...
LOOK_WEIGHTS: dict[int, tuple[float, ...]] = {1: (1.0,), 2: (0.2, 0.8), 3: (0.1, 0.2, 0.7)}


def look_weights(m: int) -> tuple[float, ...]:
    """The shares of the m deciding looks (LOOK_WEIGHTS), first to last; they add up to 1."""
    m = max(1, int(m))
    if m in LOOK_WEIGHTS:
        return LOOK_WEIGHTS[m]
    tot = m * (m - 1) / 2
    return tuple(0.3 * (i + 1) / tot for i in range(m - 1)) + (0.7,)


def look_level(alpha: float, plan_: list[int], n: int) -> float:
    """The two-sided level of the test at n runs a side, for a row (or node) whose average level is alpha
    (test_alpha, Session.bisect_alpha): alpha * m * the share of that deciding look (look_weights; m deciding looks),
    so that the looks of the plan add up to m * alpha. n between two looks (a series that stopped at a failed run: it
    is undecided anyway) gets the level of the last deciding look at or below n, n below the first deciding look
    (a look that only screens) that of the first."""
    looks = decision_looks(list(plan_))
    w = look_weights(len(looks))
    j = 0
    for i, x in enumerate(looks):
        if n >= x:
            j = i
    return alpha * len(looks) * w[j]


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


def wants_more(v: dict, n: int, n_max: int, judged: bool = True) -> bool:
    """More runs can decide this comparison: it is undecided on a complete series, the change is beyond the
    noise floor (favourable or not), the plan has another look left, and the t statistic projected to the end
    of the plan (|t| * sqrt(n_max / n), the Satterthwaite df scaled to n_max runs a side) reaches FUTILITY times the
    critical t of the test there. A change inside the floor stays undecided whatever the next runs say, so it gets
    none. An infinite change (A's median 0, B's not: a count such as a refusal line that only B prints) wants runs
    only where the exact test of two sides without spread judged it (rule "exact") with A and B separated (p < 1):
    that test decides with more runs whatever the size of the change, and the screen look of a plan with deciding
    looks must lead to one. judged=False (Session.primary_judged): nothing of the row reads the primary's tested
    verdict (its rules on the primary are bounds on B alone), so an infinite change, whose medians the next runs do
    not move, gets no runs."""
    if n >= n_max or v.get("verdict") != "undecided" or v.get("floor") is None:
        return False
    if "gain" not in v or v.get("short") or v.get("unreachable"):
        return False
    if not finite(v["gain"]):
        g = v["gain"]
        exact = v.get("rule") == "exact" and finite(v.get("p")) and v["p"] < 1.0
        return judged and isinstance(g, float) and math.isinf(g) and exact
    if abs(v["gain"]) <= v["floor"]:
        return False
    t = v.get("t")
    if not finite(t):
        return True
    alpha = v.get("alpha_end", v.get("alpha", DEFAULT_ALPHA))  # the level of the last look (look_level)
    rule, level = test_level(alpha, n_max, n_max)
    df = conservative_df(n_max, n_max)
    if rule == "satterthwaite":
        shape = v.get("df_shape")  # Satterthwaite df / (n - 1) of the series so far, between 1 and 2
        df = (n_max - 1) * (shape if finite(shape) else 2.0)
    need = FUTILITY * t_critical(level, df)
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
    alpha_end: float | None = None,
) -> dict:
    """min_n: samples each side needs before better or worse can be said (the session passes its repeats).

    exact: the metric is deterministic (deterministic()): two sides without spread get the exact permutation
    test (welch()), with pool_a (A/A samples of the same baseline) as further A samples.

    alpha: the two-sided level of the test at this look (the session's look_level()); DEFAULT_ALPHA when None.
    alpha_end: the level of the last look of the plan (default alpha): wants_more() projects the series to it, and a
    deterministic count is unreachable when the exact test cannot reach it.
    With one sample per side nothing can be said, so a series that stopped early (a failed run) must not
    decide anything.

    failed: failed runs of the series. Any of them makes the comparison undecided (the series stopped there, and a
    crash says nothing about the speed of the runs that finished).

    n_max: the samples per side at the last look of the plan. A deterministic count that the exact test could not
    decide even there is marked unreachable (see the module text).
    """
    alpha = DEFAULT_ALPHA if alpha is None else alpha
    alpha_end = alpha if alpha_end is None else alpha_end
    sa, sb = summary(a), summary(b)
    out = {"a": sa, "b": sb, "floor": floor, "alpha": alpha, "alpha_end": alpha_end}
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
    w = welch(sa["values"], sb["values"], exact, pool_a, alpha)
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
        if reach > alpha_end:
            out.update(
                verdict="undecided",
                unreachable=True,
                why=(
                    f"{good:+.2%} 超出噪声底，但这个计数的精确检验即使测满计划的每侧 {n_max} 次，"
                    f"p 最小也只有 {reach:.2g}，达不到 ≤ {alpha_end:.2g}：这一层的检验判不出，不再加测"
                ),
            )
            return out
    if finite(w["t"]):
        out["t"] = w["t"]
    if w.get("shape") is not None:
        out["df_shape"] = w["shape"]
    out["level"], out["rule"] = w["level"], w["rule"]
    same_way = (w["diff"] > 0) == (d > 0) and w["diff"] != 0
    if w["rule"] == "satterthwaite":
        name = f"t 检验（Welch–Satterthwaite 自由度 {w['df']:.1f}，水平 α × {w['level'] / alpha:.3g}）"
    elif w["rule"] == "conservative":
        name = f"t 检验（保守自由度 {w['df']:.0f}）"
    else:
        name = f"两侧各次都相同，精确置换检验（A {sa['n']} 次、B {sb['n']} 次）"
    test = f"{name} p={w['p']:.2g}，需要 ≤ {w['level']:.2g}"
    n = min(sa["n"], sb["n"])
    if n_max is not None and n_max >= DECIDE_N and n < DECIDE_N:
        out.update(
            verdict="undecided",
            screen=True,
            why=f"{good:+.2%} 超出噪声底；每侧 {n} 次的这一轮只决定是否加测，不判定（{test}）",
        )
        return out
    if w["p"] <= w["level"] and same_way:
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
