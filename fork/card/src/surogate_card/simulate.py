"""How often the card's verdicts are wrong for ordinary run-to-run noise: a simulation through the real code.

    PYTHONPATH=fork/card/src python3 -m surogate_card.simulate [--trials 2000] [--rows 10] [--quick|--full]
                                                              [--sigma 0.005,0.01,0.02,0.03] [--effect 0,0.02,0.05]
                                                              [--noise normal|t3] [--sigma-b 0.03]

Each trial is one session of `rows` A/B rows on a catalog of the same defaults as fork/card/experiments.toml
(repeats, quick_repeats, noise_repeats, min_noise, looks, family_alpha). The real Session runs every row's
speed phase (A/A noise in a full session, the A B B A series and the extra looks of the sequential plan) and
the real analysis judges its primary metric; only the runner is replaced by one that draws the metric:
A = 1000 * (1 + sigma * z), B = 1000 * (1 + effect) * (1 + sigma * z), z standard normal or Student t with 3
degrees of freedom scaled to unit variance (heavier tails: an occasional bad run). Two discrete cases: --noise
levels (a sampled peak: the value is 1000, or 1000 * (1 + sigma) with probability --spike, as when the 500 ms
nvidia-smi sampler catches or misses a short plateau) and --noise grid (normal noise rounded to a grid of
--grid, a coarse readout). --sigma-b gives B its own noise (a switch that adds jitter but does not move
the mean): A draws with --sigma, B with --sigma-b. Nothing is written to disk.

Printed per noise level and effect: the share of rows called better and worse, the share of sessions with at
least one false "better" (effect 0), and the mean runs per row against the runs of the plan's first look.

    ... -m surogate_card.simulate --bisect 2,3 [--slow 0,0.05] [--trials 600]

The bisection of a quick session: every row is an all-on row of k switches (k from --bisect) whose B side draws
with the same noise; with --slow s the first switch of every row makes B slower by s (a real culprit), the
others do nothing. The real Session measures each row, and the real bisection (bisection.bisect) splits the rows
it triggers on. Printed: the share of rows and of sessions that name a wrong culprit (a switch without effect),
the share of rows whose real culprit is named, and the rows' own false verdicts.

    ... -m surogate_card.simulate --calibrate [--n 4,6]

The reduced levels of stats.K_TABLE recomputed (no random draws: the false rate of one look is an integral, see
false_rate) and compared with the table; exit status 1 when a cell differs or a tabled level is liberal.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import tempfile
import tomllib
from dataclasses import replace
from pathlib import Path

from . import bisection as BI
from . import catalog as C
from . import execute as X
from . import journal as J
from . import session as SS
from . import stats as S

HERE = Path(__file__).resolve().parent
REPO_CATALOG = HERE.parents[1] / "experiments.toml"


class _Journal(J.Journal):
    def save(self) -> None:  # in memory only
        pass


class _Runner:
    def __init__(self, draw):
        self.draw = draw
        self.tools: dict = {}
        self.calls = 0

    def run(self, key, e, side, side_name, purpose, extra_env=None, timeout=None, profile=None):
        self.calls += 1
        b = side_name == "B"
        env = dict(side.env) if side is not None else {}
        return {"ok": True, "side": side_name, "purpose": purpose, "values": {"m": self.draw(e.id, b, env)}, "dir": ""}

    def mapping(self, e, side, out, port):
        return {}


def catalog_text(rows: int, defaults: dict, min_noise: float | None = None) -> str:
    keys = ("repeats", "quick_repeats", "noise_repeats", "min_noise", "looks", "family_alpha", "warmup_runs")
    lines = ["schema = 1", "[defaults]"]
    for k in keys:
        if k in defaults:
            lines.append(f"{k} = {defaults[k]!r}")
    lines += [
        "[workload.w]",
        'kind = "command"',
        'cmd = ["true"]',
        'desc = "simulated"',
        "compare = false",
        "warmup_runs = 0",
        "[workload.w.metrics]",
        'm = { reader = "run", field = "m", better = "higher", kind = "speed"'
        + (f", min_noise = {min_noise!r}" if min_noise is not None else "")
        + " }",
    ]
    for i in range(rows):
        lines += [
            "[[experiment]]",
            f'id = "r{i}"',
            f'topic = "S{i}"',
            'title = "simulated row"',
            'source = "simulate.py"',
            'workload = "w"',
            f'b = {{ env = {{ SIM_{i} = "1" }} }}',
            'primary = "m"',
            "compare = false",
        ]
    return "\n".join(lines) + "\n"


def draw_fn(
    sigma: float,
    effect: float,
    noise: str,
    rnd: random.Random,
    spike: float = 0.2,
    grid: float = 0.01,
    sigma_b: float | None = None,
):
    sb = sigma if sigma_b is None else sigma_b
    if noise == "levels":
        return lambda eid, b, env=None: (
            1000.0 * (1 + effect if b else 1.0) * (1 + (sigma if rnd.random() < spike else 0))
        )
    if noise == "grid":
        return lambda eid, b, env=None: (
            1000.0 * grid * round((1 + effect if b else 1.0) * (1 + (sb if b else sigma) * rnd.gauss(0, 1)) / grid)
        )

    def z() -> float:
        if noise == "t3":
            # Student t, 3 degrees of freedom, scaled to variance 1
            return rnd.gauss(0, 1) / math.sqrt(sum(rnd.gauss(0, 1) ** 2 for _ in range(3)) / 3) / math.sqrt(3.0)
        return rnd.gauss(0, 1)

    def draw(eid: str, b: bool, env: dict | None = None) -> float:
        return 1000.0 * (1 + effect if b else 1.0) * (1 + (sb if b else sigma) * z())

    return draw


def simulate(
    cat: C.Catalog,
    rows: int,
    quick: bool,
    sigma: float,
    effect: float,
    trials: int,
    noise: str,
    seed: int,
    spike: float = 0.2,
    grid: float = 0.01,
    sigma_b: float | None = None,
) -> dict:
    rnd = random.Random(seed)
    better = worse = sessions_with_false_better = runs = 0
    tmp = Path(tempfile.gettempdir()) / "surogate-card-simulate-unused"
    if quick:
        # The rows of a quick session are all-on rows that can be bisected: their tests get the rows' share of
        # family_alpha (Session.set_family), as on the card.
        cat = all_on_catalog(cat, 2)
    ids = [e.id for e in cat.experiments][:rows]
    for _ in range(trials):
        ctx = X.Context(root=HERE, out=tmp, gpu="", dry_run=False, fake_profile=None, inputs={})
        j = _Journal(tmp / "never-written")
        sess = SS.Session(cat, ctx, j, ids=ids, quick=quick)
        sess.runner = _Runner(draw_fn(sigma, effect, noise, rnd, spike, grid, sigma_b))
        any_better = False
        for e in sess.selected:
            sess.speed(e)
            v = sess.analyse(e)["metrics"]["m"]["verdict"]
            better += v == "better"
            worse += v == "worse"
            any_better |= v == "better"
        runs += sum(1 for k in j.steps if k.startswith("speed:"))
        sessions_with_false_better += any_better and effect == 0
    first = 2 * sess.repeats
    return {
        "sigma": sigma,
        "sigma_b": sigma if sigma_b is None else sigma_b,
        "effect": effect,
        "better": better / (trials * rows),
        "worse": worse / (trials * rows),
        "fwer_better": sessions_with_false_better / trials if effect == 0 else None,
        "runs_per_row": runs / (trials * rows),
        "first_look_runs": first,
        "alpha": sess.alpha,
    }


def all_on_catalog(cat: C.Catalog, k: int) -> C.Catalog:
    """The simulated rows as all-on rows of k switches each (SIM_<row>_<j>; the first is the slow one)."""
    from .profiles import Var

    rows = []
    for e in cat.experiments:
        pv = [Var(f"SIM_{e.id}_{j}", "1", f"S{j}", "identical", "simulated", "sim.env") for j in range(k)]
        rows.append(replace(e, id=f"ALL-{e.id}", b=C.Side(env={v.name: "1" for v in pv}), profile_vars=pv))
    return replace(cat, experiments=rows)


def simulate_bisect(cat: C.Catalog, rows: int, k: int, sigma: float, slow: float, trials: int, seed: int) -> dict:
    rnd = random.Random(seed)
    cat = all_on_catalog(cat, k)

    def draw(eid: str, b: bool, env: dict | None = None) -> float:
        f = 1.0 - slow if b and any(n.endswith("_0") for n in (env or {})) else 1.0
        return 1000.0 * f * (1 + sigma * rnd.gauss(0, 1))

    wrong_rows = wrong_sessions = found = row_better = row_worse = bisected = node_runs = 0
    tmp = Path(tempfile.gettempdir()) / "surogate-card-simulate-unused"
    for _ in range(trials):
        ctx = X.Context(root=HERE, out=tmp, gpu="", dry_run=False, fake_profile=None, inputs={})
        j = _Journal(tmp / "never-written")
        sess = SS.Session(cat, ctx, j, quick=True)
        sess.runner = _Runner(draw)
        wrong_here = False
        for e in sess.selected:
            sess.correctness(e)
            sess.speed(e)
            v = sess.analyse(e)["metrics"]["m"]["verdict"]
            row_better += v == "better"
            row_worse += v == "worse"
            res = BI.bisect(sess, e, run=True)
            bisected += res["kind"] is not None
            culprits = res["culprits"]
            real = [n for n in culprits if n.endswith("_0")] if slow else []
            wrong = [n for n in culprits if n not in real]
            wrong_rows += bool(wrong)
            wrong_here |= bool(wrong)
            found += bool(real)
        wrong_sessions += wrong_here
        node_runs += sum(1 for k in j.steps if ":bisect-" in k and k.split(":", 1)[0] in ("speed", "capture"))
    n = trials * rows
    return {
        "k": k,
        "sigma": sigma,
        "slow": slow,
        "wrong_rows": wrong_rows / n,
        "wrong_sessions": wrong_sessions / trials,
        "found": found / n if slow else None,
        "row_better": row_better / n,
        "row_worse": row_worse / n,
        "bisected": bisected / n,
        "node_runs": node_runs / n,
        "alpha": sess.alpha,
    }


# -- calibration of the reduced level (stats.K_TABLE) ----------------------------------------------------------
# The false rate of one look is computed, not drawn: with n runs a side (m = n - 1), normal noise of spreads 1 and
# rho on the log scale and no effect, X = m * var(A) and Y = m * var(B) / rho^2 are independent chi-square with m
# degrees of freedom. x = log(Y / X) has the density e^(a x) / (1 + e^x)^(2a) / B(a, a) with a = m / 2, and
# X + Y ~ chi-square(2m) is independent of x and of the mean difference. Given x the Satterthwaite df is fixed,
# and the chance that |t| >= c(df) is a Student t tail with 2m degrees of freedom; one integral over x (panels of
# Gauss-Legendre nodes on |x| <= 25 / a, outside of which the density has less than e^-25 of mass) gives the rate.
def _legendre(npts: int) -> tuple[list[float], list[float]]:
    xs, ws = [], []
    for i in range(1, npts + 1):
        x = math.cos(math.pi * (i - 0.25) / (npts + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, npts + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = npts * (x * p1 - p0) / (x * x - 1)
            dx = p1 / dp
            x -= dx
            if abs(dx) < 1e-15:
                break
        xs.append(x)
        ws.append(2 / ((1 - x * x) * dp * dp))
    return xs, ws


_GL = _legendre(10)
_PANEL = 1.5  # width of one panel in x


def _nodes(m: int) -> list[tuple[float, float]]:
    """(x, weight * density) over |x| <= 25 / a."""
    a = m / 2
    half = 25.0 / a
    panels = max(2, math.ceil(2 * half / _PANEL))
    width = 2 * half / panels
    lnorm = math.lgamma(2 * a) - 2 * math.lgamma(a)
    out = []
    for p in range(panels):
        mid = -half + (p + 0.5) * width
        for gx, gw in zip(*_GL):
            x = mid + gx * width / 2
            dens = math.exp(lnorm + a * x - 2 * a * (max(x, 0.0) + math.log1p(math.exp(-abs(x)))))
            out.append((x, gw * width / 2 * dens))
    return out


def _critical(level: float, m: int, pts: int = 17):
    """c(df) = S.t_critical(level, df) for df in [m, 2m], interpolated on 1/df (the Satterthwaite df of equal n)."""
    us = [1 / m - (1 / m - 1 / (2 * m)) * i / (pts - 1) for i in range(pts)]
    lc = [math.log(S.t_critical(level, 1 / u)) for u in us]

    def c(df: float) -> float:
        f = (1 / m - 1 / df) / (1 / m - 1 / (2 * m)) * (pts - 1)
        i = min(pts - 2, max(0, int(f)))
        w = f - i
        return math.exp(lc[i] * (1 - w) + lc[i + 1] * w)

    return c


def false_rate(level: float, n: int, rho: float, crit=None) -> float:
    """P(Welch p <= level) for one look of n runs a side, Satterthwaite df, no effect, spread ratio rho (exact up to
    the quadrature)."""
    m = n - 1
    crit = crit or _critical(level, m)
    r2 = rho * rho
    tot = 0.0
    for x, w in _nodes(m):
        q = r2 * math.exp(x)  # var(B) / var(A) of the samples
        df = m * (1 + q) ** 2 / (1 + q * q)
        # 2 se^2 / (its expectation) / (chi-square(2m) / 2m) = 2 (1 + q) / ((1 + e^x) (1 + rho^2))
        g = (1 + q) / ((1 + math.exp(x)) * (1 + r2))
        tot += w * S.t_two_sided(crit(df) * math.sqrt(2 * g), 2 * m)
    return tot


def worst_rate(level: float, n: int) -> tuple[float, float]:
    """The largest false_rate over the spread ratio (1 to 10^6; the test is symmetric in the two sides) and where."""
    crit = _critical(level, n - 1)
    grid = [math.log(1e6) * i / 24 for i in range(25)]
    rates = [false_rate(level, n, math.exp(x), crit) for x in grid]
    i = max(range(len(rates)), key=rates.__getitem__)
    lo, hi = grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)]
    for _ in range(12):
        p, q = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if false_rate(level, n, math.exp(p), crit) > false_rate(level, n, math.exp(q), crit):
            hi = q
        else:
            lo = p
    mid = (lo + hi) / 2
    best = false_rate(level, n, math.exp(mid), crit)
    return (best, math.exp(mid)) if best >= rates[i] else (rates[i], math.exp(grid[i]))


def calibrate(alpha: float, n: int) -> float:
    """The largest k (to 0.2 %) with worst_rate(alpha * k, n) <= alpha, before the safety margin."""
    if worst_rate(alpha, n)[0] <= alpha:
        return 1.0
    lo, hi = math.log(1e-4), 0.0
    flo = math.log(worst_rate(alpha * 1e-4, n)[0] / alpha)
    fhi = math.log(worst_rate(alpha, n)[0] / alpha)
    for _ in range(40):  # Illinois on log k
        x = hi - fhi * (hi - lo) / (fhi - flo)
        fx = math.log(worst_rate(alpha * math.exp(x), n)[0] / alpha)
        if fx <= 0 and fx > -2e-3:
            return math.exp(x)
        if fx > 0:
            hi, fhi = x, fx
            flo *= 0.5
        else:
            lo, flo = x, fx
            fhi *= 0.5
    return math.exp(lo)


def _round_down(k: float) -> float:
    if k >= 1.0:
        return 1.0
    e = 10 ** (2 - math.floor(math.log10(k)))
    return math.floor(k * e) / e


def calibration_table(ns=None, alphas=None) -> dict[int, list[float]]:
    """stats.K_TABLE recomputed: k(alpha, n) times stats.K_MARGIN, rounded down to three significant digits, 0 where
    the Satterthwaite test at that level is no better than the conservative one (S.uses_satterthwaite)."""
    ns = ns or sorted(S.K_TABLE)
    alphas = alphas or S.K_ALPHAS
    out = {}
    for n in ns:
        row = []
        for a in alphas:
            k = _round_down(calibrate(a, n) * S.K_MARGIN)
            row.append(k if S.uses_satterthwaite(a, n, k) else 0.0)
        out[n] = row
    return out


def calibration_main(a) -> int:
    ns = [int(x) for x in a.n.split(",")] if a.n else sorted(S.K_TABLE)
    print(f"按公式计算的校准（每格一个 n、一个 α；k 已乘安全系数 {S.K_MARGIN}，向下取三位有效数字）")
    print("| 每侧次数 n | " + " | ".join(f"{x:.2g}" for x in S.K_ALPHAS) + " |")
    print("|---|" + "---|" * len(S.K_ALPHAS))
    bad = 0
    for n in ns:
        row = calibration_table([n])[n]
        print(f"| {n} | " + " | ".join(f"{k:.3g}" for k in row) + " |", flush=True)
        if n in S.K_TABLE and tuple(row) != tuple(S.K_TABLE[n]):
            bad += 1
            print(f"  stats.K_TABLE[{n}] 不同：{S.K_TABLE[n]}")
    for n in ns:
        for a in S.K_ALPHAS:
            k = S.k_factor(a, n)
            if k:
                r, rho = worst_rate(a * k, n)
                if r > a:
                    bad += 1
                    print(f"  n={n} α={a:.2g}: 最坏的误判率 {r:.3g} > α（离散之比 {rho:.3g}）")
    print("与 stats.K_TABLE 一致" if not bad else f"{bad} 处与 stats.K_TABLE 不一致")
    return 1 if bad else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="surogate_card.simulate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--trials", type=int, default=2000)
    p.add_argument("--rows", type=int, default=10)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--quick", action="store_true", default=True)
    g.add_argument("--full", action="store_true")
    p.add_argument("--sigma", default="0.005,0.01,0.02,0.03")
    p.add_argument("--effect", default="0,0.02,0.05")
    p.add_argument("--sigma-b", default=None, help="B's own noise levels, e.g. 0.03 (default: the same as A's)")
    p.add_argument("--noise", choices=("normal", "t3", "levels", "grid"), default="normal")
    p.add_argument("--spike", type=float, default=0.2, help="--noise levels: the chance of the higher level")
    p.add_argument("--grid", type=float, default=0.01, help="--noise grid: the relative step of the readout")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--catalog", default=str(REPO_CATALOG), help="the catalog whose [defaults] the simulation uses")
    p.add_argument("--min-noise", type=float, default=None, help="the metric's min_noise (default: [defaults])")
    p.add_argument("--bisect", default=None, help="switches per all-on row, e.g. 2,3: simulate the bisection")
    p.add_argument("--slow", default="0", help="with --bisect: how much slower the first switch makes B, e.g. 0,0.05")
    p.add_argument("--calibrate", action="store_true", help="recompute stats.K_TABLE by quadrature and compare")
    p.add_argument(
        "--n", default=None, help="with --calibrate: runs a side, e.g. 4,6 (default: every row of the table)"
    )
    a = p.parse_args(argv)
    if a.calibrate:
        return calibration_main(a)
    quick = not a.full
    defaults = tomllib.loads(Path(a.catalog).read_text(encoding="utf-8")).get("defaults", {})
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "sim.toml"
        path.write_text(catalog_text(a.rows, defaults, a.min_noise), encoding="utf-8")
        cat = C.load(path)
    if a.bisect:
        print(f"快速会话的二分，{a.rows} 行，每格 {a.trials} 次会话，噪声 normal")
        print(
            "| 每行开关数 | 噪声 σ | 第一个开关变慢 | 点错原因的行 | 至少一行点错原因的会话 | 找到真正原因的行 | 行判为更差 | 二分的行 "
            "| 每行二分的运行次数 |"
        )
        print("|---|---|---|---|---|---|---|---|---|")
        for k in [int(x) for x in a.bisect.split(",")]:
            for sigma in [float(x) for x in a.sigma.split(",")]:
                for slow in [float(x) for x in a.slow.split(",")]:
                    r = simulate_bisect(cat, a.rows, k, sigma, slow, a.trials, a.seed)
                    fd = f"{r['found']:.2%}" if r["found"] is not None else "—"
                    print(
                        f"| {k} | {sigma:.1%} | {slow:.0%} | {r['wrong_rows']:.2%} | {r['wrong_sessions']:.2%} | {fd} | "
                        f"{r['row_worse']:.2%} | {r['bisected']:.0%} | {r['node_runs']:.1f} |",
                        flush=True,
                    )
        print(f"一行单次检验的双侧水平 α = {r['alpha']:.4g}")
        return 0
    mode = "快速会话" if quick else "完整会话"
    what = {"levels": f"levels（高一级的概率 {a.spike:g}）", "grid": f"grid（读数步长 {a.grid:.1%}）"}.get(
        a.noise, a.noise
    )
    print(f"{mode}，{a.rows} 行，每格 {a.trials} 次会话，噪声 {what}")
    head = "| 噪声 σ |" if a.sigma_b is None else "| A 的噪声 σ | B 的噪声 σ |"
    print(head + " 真实效果 | 判为更好 | 判为更差 | 至少一行误判更好的会话 | 每行运行次数（第一轮） |")
    print("|---|" + ("" if a.sigma_b is None else "---|") + "---|---|---|---|---|")
    sigmas_b = [None] if a.sigma_b is None else [float(x) for x in a.sigma_b.split(",")]
    for sigma in [float(x) for x in a.sigma.split(",")]:
        for sigma_b in sigmas_b:
            for effect in [float(x) for x in a.effect.split(",")]:
                r = simulate(cat, a.rows, quick, sigma, effect, a.trials, a.noise, a.seed, a.spike, a.grid, sigma_b)
                fw = f"{r['fwer_better']:.2%}" if r["fwer_better"] is not None else "—"
                sides = f"| {sigma:.1%} |" + ("" if sigma_b is None else f" {sigma_b:.1%} |")
                print(
                    f"{sides} {effect:+.0%} | {r['better']:.2%} | {r['worse']:.2%} | {fw} | "
                    f"{r['runs_per_row']:.1f}（{r['first_look_runs']}） |",
                    flush=True,
                )
    print(f"单次检验的双侧水平 α = {r['alpha']:.4g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
