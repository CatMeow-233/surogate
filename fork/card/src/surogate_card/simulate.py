"""How often the card's verdicts are wrong for ordinary run-to-run noise: a simulation through the real code.

    PYTHONPATH=fork/card/src python3 -m surogate_card.simulate [--trials 2000] [--rows 10] [--quick|--full]
                                                              [--sigma 0.005,0.01,0.02,0.03] [--effect 0,0.02,0.05]
                                                              [--noise normal|t3]

Each trial is one session of `rows` A/B rows on a catalog of the same defaults as fork/card/experiments.toml
(repeats, quick_repeats, noise_repeats, min_noise, looks, family_alpha). The real Session runs every row's
speed phase (A/A noise in a full session, the A B B A series and the extra looks of the sequential plan) and
the real analysis judges its primary metric; only the runner is replaced by one that draws the metric:
A = 1000 * (1 + sigma * z), B = 1000 * (1 + effect) * (1 + sigma * z), z standard normal or Student t with 3
degrees of freedom scaled to unit variance (heavier tails: an occasional bad run). Nothing is written to disk.

Printed per noise level and effect: the share of rows called better and worse, the share of sessions with at
least one false "better" (effect 0), and the mean runs per row against the runs of the plan's first look.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import tempfile
import tomllib
from pathlib import Path

from . import catalog as C
from . import execute as X
from . import journal as J
from . import session as SS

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
        return {"ok": True, "side": side_name, "purpose": purpose, "values": {"m": self.draw(e.id, b)}, "dir": ""}


def catalog_text(rows: int, defaults: dict) -> str:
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
        'm = { reader = "run", field = "m", better = "higher", kind = "speed" }',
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


def draw_fn(sigma: float, effect: float, noise: str, rnd: random.Random):
    def z() -> float:
        if noise == "t3":
            # Student t, 3 degrees of freedom, scaled to variance 1
            return rnd.gauss(0, 1) / math.sqrt(sum(rnd.gauss(0, 1) ** 2 for _ in range(3)) / 3) / math.sqrt(3.0)
        return rnd.gauss(0, 1)

    def draw(eid: str, b: bool) -> float:
        return 1000.0 * (1 + effect if b else 1.0) * (1 + sigma * z())

    return draw


def simulate(
    cat: C.Catalog, rows: int, quick: bool, sigma: float, effect: float, trials: int, noise: str, seed: int
) -> dict:
    rnd = random.Random(seed)
    better = worse = sessions_with_false_better = runs = 0
    tmp = Path(tempfile.gettempdir()) / "surogate-card-simulate-unused"
    for _ in range(trials):
        ctx = X.Context(root=HERE, out=tmp, gpu="", dry_run=False, fake_profile=None, inputs={})
        j = _Journal(tmp / "never-written")
        sess = SS.Session(cat, ctx, j, ids=[f"r{i}" for i in range(rows)], quick=quick)
        sess.runner = _Runner(draw_fn(sigma, effect, noise, rnd))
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
        "effect": effect,
        "better": better / (trials * rows),
        "worse": worse / (trials * rows),
        "fwer_better": sessions_with_false_better / trials if effect == 0 else None,
        "runs_per_row": runs / (trials * rows),
        "first_look_runs": first,
        "alpha": sess.alpha,
    }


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
    p.add_argument("--noise", choices=("normal", "t3"), default="normal")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--catalog", default=str(REPO_CATALOG), help="the catalog whose [defaults] the simulation uses")
    a = p.parse_args(argv)
    quick = not a.full
    defaults = tomllib.loads(Path(a.catalog).read_text(encoding="utf-8")).get("defaults", {})
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "sim.toml"
        path.write_text(catalog_text(a.rows, defaults), encoding="utf-8")
        cat = C.load(path)
    mode = "快速会话" if quick else "完整会话"
    print(f"{mode}，{a.rows} 行，每格 {a.trials} 次会话，噪声 {a.noise}")
    print("| 噪声 σ | 真实效果 | 判为更好 | 判为更差 | 至少一行误判更好的会话 | 每行运行次数（第一轮） |")
    print("|---|---|---|---|---|---|")
    for sigma in [float(x) for x in a.sigma.split(",")]:
        for effect in [float(x) for x in a.effect.split(",")]:
            r = simulate(cat, a.rows, quick, sigma, effect, a.trials, a.noise, a.seed)
            fw = f"{r['fwer_better']:.2%}" if r["fwer_better"] is not None else "—"
            print(
                f"| {sigma:.1%} | {effect:+.0%} | {r['better']:.2%} | {r['worse']:.2%} | {fw} | "
                f"{r['runs_per_row']:.1f}（{r['first_look_runs']}） |"
            )
    print(f"单次检验的双侧水平 α = {r['alpha']:.4g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
