"""Tests of fork/dev card against what goes wrong on a real host: the statistics of few runs, resume after the
catalog changed, report from the journal, NaN losses, signals, a second session, a full disk, a driver that
rejects a field, paths that need quoting, the environment scrub and the interpreter choices.

Most tests run real-mode sessions (no --dry-run) on a tiny catalog whose only workload is a Python script
(tests/data/realmode.py) that writes a trainer-style JSON log; what it does is steered by T_* variables of
the experiment's sides. Nothing here needs a GPU.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

CARD = Path(__file__).resolve().parents[1]
ROOT = CARD.parents[1]
sys.path.insert(0, str(CARD / "src"))

from surogate_card import __main__ as cli  # noqa: E402
from surogate_card import bisection as B  # noqa: E402
from surogate_card import catalog as C  # noqa: E402
from surogate_card import execute as X  # noqa: E402
from surogate_card import machine as M  # noqa: E402
from surogate_card import session as SS  # noqa: E402
from surogate_card import simulate as SIM  # noqa: E402
from surogate_card import stats as S  # noqa: E402

SCRIPT = CARD / "tests" / "data" / "realmode.py"


def catalog(tmp: Path, b_env: dict | None = None, extra: str = "", defaults: str = "") -> Path:
    """A real-mode catalog: experiment `fast` (B sets b_env, default T_SPEED=1.08) and `same` (B identical)."""
    b_env = {"T_SPEED": "1.08"} if b_env is None else b_env
    env = ", ".join(f'{k} = "{v}"' for k, v in b_env.items())
    text = f"""schema = 1
[defaults]
repeats = 3
noise_repeats = 2
warmup_runs = 0
min_noise = 0.01
port = 18680
run_timeout_s = 120
{defaults or "min_free_gib = 0"}
[tool.py]
candidates = [["{sys.executable}"]]
[input.art]
kind = "artifact"
desc = "a local artifact"
local = true
[workload.cmd]
kind = "command"
desc = "a script that writes a train log"
cmd = ["{{tool.py}}", "{SCRIPT}", "{{work}}", "{{model}}"]
compare = {{ kind = "series", series = ["loss"], rtol = 0.0 }}
warmup_runs = 0
est_s = 1
[workload.cmd.metrics]
tok_s = {{ reader = "train_log", field = "tok_s", file = "{{work}}/train-log.json", better = "higher", kind = "speed" }}
[workload.cmd.series]
loss = {{ reader = "train_log", field = "loss", file = "{{work}}/train-log.json" }}

[[experiment]]
id = "fast"
topic = "Y1"
title = "B is faster"
source = "test"
workload = "cmd"
model = "art"
b = {{ env = {{ {env} }} }}
primary = "tok_s"
priority = 1

[[experiment]]
id = "same"
topic = "Y2"
title = "B is the same"
source = "test"
workload = "cmd"
model = "art"
b = {{ env = {{ T_NOTHING = "1" }} }}
primary = "tok_s"
priority = 1
{extra}
"""
    p = tmp / "cat.toml"
    p.write_text(text, encoding="utf-8")
    return p


def inputs(tmp: Path) -> Path:
    art = tmp / "model.sinfer"
    art.write_text("weights", encoding="utf-8")
    p = tmp / "card-inputs.toml"
    p.write_text(f'art = "{art}"\n', encoding="utf-8")
    return p


def real(cat: Path, out: Path, *extra: str, cmd: str = "run") -> int:
    return cli.main(["--root", str(ROOT), "--catalog", str(cat), cmd, "--out", str(out), "--gpu", "", *extra])


def results(out: Path) -> dict:
    return json.loads((out / "results.json").read_text(encoding="utf-8"))


def exp(res: dict, eid: str) -> dict:
    return next(x for x in res["experiments"] if x["id"] == eid)


# -- statistics (X5-2) ---------------------------------------------------------------------------------------
def test_two_separated_runs_a_side_are_not_a_gain_by_themselves():
    """With two runs a side, B beating A every time happens by chance in 1 of 6 comparisons: no verdict."""
    alpha = S.test_alpha(0.10, 10, 3)
    v = S.verdict([100.0, 101.0], [102.5, 103.5], "higher", 0.01, min_n=2, alpha=alpha)
    assert v["verdict"] == "undecided" and "证据不够" in v["why"]
    v = S.verdict([100.0, 100.3, 99.8, 100.1], [105.0, 105.2, 104.9, 105.3], "higher", 0.01, min_n=2, alpha=alpha)
    assert v["verdict"] == "better" and v["p"] <= alpha


def test_more_runs_only_where_they_can_decide():
    floor = 0.01
    inside = S.verdict([100.0, 101.0], [100.5, 101.2], "higher", floor, alpha=0.003)
    beyond = S.verdict([100.0, 101.0], [103.0, 104.0], "higher", floor, alpha=0.003)
    assert not S.wants_more(inside, 2, 6)  # in the noise: more runs cannot make it a gain
    assert S.wants_more(beyond, 2, 6) and not S.wants_more(beyond, 6, 6)
    assert S.plan(2, 3) == [2, 4, 6] and S.plan(3, 3) == [3, 5, 7]


def test_an_infinite_change_of_a_count_runs_on_to_a_deciding_look():
    """A count that is 0 on A and 1 on B (a refusal line only B prints): its change is infinite, and with the full
    plan the 3-a-side look only screens, so more runs must follow where the exact test can decide."""
    kw = dict(min_n=3, alpha=0.01, exact=True, n_max=7, alpha_end=0.01)
    v = S.verdict([0.0] * 3, [1.0] * 3, "higher", 0.0, **kw)
    assert v["verdict"] == "undecided" and v.get("screen") and math.isinf(v["gain"])
    assert S.wants_more(v, 3, 7) and not S.wants_more(v, 7, 7)
    done = S.verdict([0.0] * 5, [1.0] * 5, "higher", 0.0, **kw)
    assert done["verdict"] == "better"
    # an A/A sample on B's side: the exact test says p = 1 whatever the runs, so no runs are added
    stuck = S.verdict([0.0] * 3, [1.0] * 3, "higher", 0.0, pool_a=[1.0, 0.0], **kw)
    assert stuck["p"] == 1.0 and not S.wants_more(stuck, 3, 7)
    # equal samples of a metric that is not a deterministic count cannot be tested: no runs for an infinite change
    sampled = S.verdict([0.0] * 3, [1.0] * 3, "higher", 0.0, min_n=3, alpha=0.01, n_max=7)
    assert sampled.get("p") is None and not S.wants_more(sampled, 3, 7)


def test_an_infinite_change_gets_no_runs_when_no_rule_reads_the_primary_verdict():
    """A row whose rules on the primary are bounds on B alone (T68-l128: A cannot start) cannot change its rules or its
    outcome with more runs of an infinite change, so the series stops at the screen look; rows that read the verdict
    (a verdict or margin rule on the primary, no expect rules, an all-on row) still run on."""
    kw = dict(min_n=3, alpha=0.01, exact=True, n_max=7, alpha_end=0.01)
    v = S.verdict([0.0] * 3, [1.0] * 3, "higher", 0.0, **kw)
    assert S.wants_more(v, 3, 7) and not S.wants_more(v, 3, 7, judged=False)
    by = {e.id: e for e in C.load(CARD / "experiments.toml").experiments}
    judged = SS.Session.primary_judged
    assert not judged(by["T68-l128"])
    assert judged(by["ARM-T153-refuses"])  # expect guard_refused verdict = "better"
    assert judged(by["P0-1-l128"])  # refute kv_tokens verdict = "worse"
    assert judged(by["ALL-kv-q8b-w8"])
    t68 = by["T68-l128"]
    assert judged(dataclasses.replace(t68, expect=[]))  # confirmed by the primary verdict alone
    assert judged(dataclasses.replace(t68, refute=[{"metric": t68.primary, "verdict": "better"}]))


def test_student_t_matches_tables():
    assert abs(S.t_two_sided(2.776, 4) - 0.05) < 1e-3
    assert abs(S.t_two_sided(12.706, 1) - 0.05) < 1e-3
    assert abs(S.t_two_sided(2.228, 10) - 0.05) < 1e-3


def test_a_median_rule_that_claims_a_gain_needs_the_verdict():
    a, b = {"median": 100.0}, {"median": 106.0}
    rule = {"metric": "m", "min_ratio": 1.05}
    assert S.apply_rule(rule, a, b, {"verdict": "undecided"}, "higher") is False
    assert S.apply_rule(rule, a, b, {"verdict": "better"}, "higher") is True
    assert S.apply_rule({"metric": "m", "min_ratio": 0.98}, a, b, {"verdict": "undecided"}, "higher") is True


def test_the_simulated_false_positive_rate_is_small_and_stated(tmp_path):
    """Through the real Session: 1% and 3% noise, no effect, ten quick rows. The old rule (two runs, no overlap)
    called about 11-16% of such rows better."""
    defaults = {"quick_repeats": 2, "looks": 3, "family_alpha": 0.10, "min_noise": 0.01}
    path = tmp_path / "sim.toml"
    path.write_text(SIM.catalog_text(10, defaults), encoding="utf-8")
    cat = C.load(path)
    for sigma in (0.01, 0.03):
        r = SIM.simulate(cat, 10, True, sigma, 0.0, 150, "normal", seed=3)
        assert r["better"] <= 0.01 and r["worse"] <= 0.01, r
        assert r["fwer_better"] <= 0.08, r
    r = SIM.simulate(cat, 10, True, 0.01, 0.10, 40, "normal", seed=3)
    assert r["better"] >= 0.95, r  # a real 10% gain is still found
    text = (ROOT / "fork/docs/card.md").read_text(encoding="utf-8")
    assert "python3 -m surogate_card.simulate" in text and "误判" in text


def test_the_t_test_keeps_its_level_when_only_the_spread_changes():
    """A switch that adds jitter but does not move the mean. With the Welch-Satterthwaite df at the level itself
    the test is liberal (about 2 alpha at 4 runs a side and the worst spread ratio, about 7); at the calibrated
    level alpha * k (stats.K_TABLE) it keeps alpha for every ratio. Checked twice: by the quadrature that made the
    table, at the levels a quick session uses (rows and bisection nodes), and by drawing through welch() itself."""
    import random

    for alpha, n in ((0.004, 4), (0.004, 6), (0.0009, 4), (0.0003, 6), (0.00025, 4)):
        rate, rho = SIM.worst_rate(S.test_level(alpha, n, n)[1], n)
        assert S.test_level(alpha, n, n)[0] == "satterthwaite"
        assert rate <= alpha, (alpha, n, rate, rho)
        assert SIM.worst_rate(alpha, n)[0] >= 1.3 * alpha, (alpha, n)  # k = 1 would not keep the level
    # draws: 4 runs a side, spreads 0.5 % and 3.5 % (ratio 7) on the log scale, no effect
    alpha, n, draws = 0.004, 4, 40000
    rnd = random.Random(5)
    hits = liberal = 0
    for _ in range(draws):
        a = [math.exp(0.005 * rnd.gauss(0, 1)) for _ in range(n)]
        b = [math.exp(0.035 * rnd.gauss(0, 1)) for _ in range(n)]
        w = S.welch(a, b, alpha=alpha)
        hits += w["p"] <= w["level"]
        liberal += w["p"] <= alpha  # the Satterthwaite df at alpha itself
    # expected about 0.97 alpha and 2.0 alpha: the bounds are four standard errors away from both
    assert hits / draws <= 1.3 * alpha, hits / draws
    assert liberal / draws >= 1.6 * alpha, liberal / draws
    # unequal n, a table without the cell, alpha below the grid: the conservative df at alpha itself
    assert S.welch([1.0, 1.1, 1.2], [1.0, 1.3, 1.5, 1.7])["df"] == 2.0
    assert S.test_level(0.004, 4, 5) == ("conservative", 0.004)
    assert S.test_level(1e-6, 4, 4) == ("conservative", 1e-6) and S.test_level(0.004, 40, 40)[0] == "conservative"


def test_the_calibration_table_is_what_the_quadrature_gives():
    """stats.K_TABLE is reproducible (simulate --calibrate), and its interpolation stays below the calibrated factor:
    log k is concave in log alpha, so the line between two cells lies under the curve."""
    for n, row in S.K_TABLE.items():
        logs = [math.log(k) for k in row]
        assert all(logs[i - 1] - 2 * logs[i] + logs[i + 1] <= 1e-9 for i in range(1, len(logs) - 1)), n
        assert all(x >= y for x, y in zip(row, row[1:])), n  # k grows with alpha
    for n, i in ((4, 4), (6, 9)):
        k = SIM.calibrate(S.K_ALPHAS[i], n)
        assert S.K_TABLE[n][i] == SIM._round_down(k * S.K_MARGIN), (n, i, k)
        mid = math.sqrt(S.K_ALPHAS[i] * S.K_ALPHAS[i + 1])
        assert S.k_factor(mid, n) <= SIM.calibrate(mid, n), (n, mid)
    # a look of two or three runs a side decides nothing when the plan goes further: the full session's first look
    # (three a side) only screens, like the quick session's first look (two a side)
    assert S.decision_looks([2, 4, 6]) == [4, 6] and S.decision_looks([3, 5, 7]) == [5, 7]
    assert S.decision_looks([2]) == [2] and S.decision_looks([3]) == [3] and S.decision_looks([4, 6]) == [4, 6]
    v = S.verdict([100.0, 100.1], [140.0, 140.1], "higher", 0.01, alpha=0.004, n_max=6)
    assert v["verdict"] == "undecided" and v.get("screen") and S.wants_more(v, 2, 6), v
    v = S.verdict([100.0, 100.1, 100.05], [140.0, 140.1, 140.05], "higher", 0.01, alpha=0.004, n_max=7)
    assert v["verdict"] == "undecided" and v.get("screen") and S.wants_more(v, 3, 7), v
    v = S.verdict([100.0, 100.1, 100.05], [140.0, 140.1, 140.05], "higher", 0.01, alpha=0.004, n_max=3)
    assert v["verdict"] == "better", v  # a plan of one look decides at its only look


def test_a_round_stopped_halfway_is_not_judged_until_it_is_complete(tmp_path):
    """A quick row stopped inside its third A B B A round (five runs a side recorded: budget, Ctrl-C, kill -9) is
    judged at its last complete look (four a side), never at five, a look the plan gives no share of alpha; the
    resumed session completes the round, and the verdict is then taken at six a side."""
    import random

    defaults = {"quick_repeats": 2, "looks": 3, "family_alpha": 0.10, "min_noise": 0.01}
    path = tmp_path / "sim.toml"
    path.write_text(SIM.catalog_text(1, defaults), encoding="utf-8")
    cat = C.load(path)
    ctx = X.Context(root=SIM.HERE, out=tmp_path, gpu="", dry_run=False, fake_profile=None, inputs={})
    for seed in range(40):  # the first seed whose row wants a third round (the stop needs one)
        rnd = random.Random(seed)
        runner = SIM._Runner(
            lambda eid, b, env=None, rnd=rnd: 1000.0 * (1.02 if b else 1.0) * (1 + 0.01 * rnd.gauss(0, 1))
        )
        j = SIM._Journal(tmp_path / f"j{seed}")
        sx = SS.Session(cat, ctx, j, quick=True, ids=["r0"], max_new_steps=10)
        sx.runner = runner
        try:
            sx.speed(sx.selected[0])
        except SS.Interrupted:
            break
    else:
        raise AssertionError("no seed reached the third round")
    e = sx.selected[0]
    an = sx.analyse(e)
    m = an["metrics"]["m"]
    assert m["a"]["n"] == 4 and m["b"]["n"] == 4 and an["partial_runs"] == 2 and an["runs"] == 8, m
    assert "没测完的一轮" in m["why"], m["why"]
    resumed = SS.Session(cat, ctx, j, quick=True, ids=["r0"])
    resumed.runner = runner
    calls = runner.calls
    resumed.speed(e)
    an = resumed.analyse(e)
    m = an["metrics"]["m"]
    assert m["a"]["n"] == 6 and m["b"]["n"] == 6 and an["partial_runs"] == 0 and "没测完" not in m["why"], m
    assert runner.calls == calls + 2  # only the two missing runs of the round


def test_a_noisier_b_side_without_a_mean_change_stays_within_the_stated_rate(tmp_path):
    """Through the real quick Session, sigma 0.5 % on A and 3 % on B, no effect: the share of rows judged better or
    worse stays at or below the Bonferroni share of the rows (0.08 over 10 rows, two-sided). The reviewer measured
    0.73 % better with the Satterthwaite df at the level itself; at the calibrated level about 0.55 % in all is
    expected (the bound is more than two standard errors away)."""
    defaults = {"quick_repeats": 2, "looks": 3, "family_alpha": 0.10, "min_noise": 0.01, "bisect_share": 0.2}
    path = tmp_path / "sim.toml"
    path.write_text(SIM.catalog_text(10, defaults), encoding="utf-8")
    cat = C.load(path)
    r = SIM.simulate(cat, 10, True, 0.005, 0.0, 600, "normal", seed=11, sigma_b=0.03)
    assert r["sigma_b"] == 0.03
    # The exact chance of a false verdict at each deciding look (quadrature at this ratio of the spreads, 6) adds up
    # to at most the Bonferroni share of a row; the simulated rate is within three standard errors of that sum.
    a = r["alpha"]
    plan = S.plan(2, 3)
    exact = sum(
        SIM.false_rate(S.look_level(a, plan, n) * S.k_factor(S.look_level(a, plan, n), n), n, 6.0) for n in (4, 6)
    )
    assert exact <= 0.08 / 10
    assert r["better"] + r["worse"] <= exact + 3 * math.sqrt(exact / 6000), (r, exact)
    text = (ROOT / "fork/docs/card.md").read_text(encoding="utf-8")
    assert "--sigma-b" in text


def test_a_row_bad_only_by_one_crashed_b_run_is_not_called_worse_or_slower(tmp_path):
    """A quick all-on row of two switches, no effect, 1 % noise; one B speed run of the row crashes, its halves
    never do. The row is undecided (a crashed series), so neither the bisection text nor the all-on tally may
    say it was judged worse or that a slowdown needs both halves."""
    import random

    from surogate_card.results_page import sections as SE
    from surogate_card.results_page import view as V

    defaults = {"quick_repeats": 2, "looks": 3, "family_alpha": 0.10, "min_noise": 0.01, "bisect_share": 0.2}
    path = tmp_path / "sim.toml"
    path.write_text(SIM.catalog_text(10, defaults), encoding="utf-8")
    cat = SIM.all_on_catalog(C.load(path), 2)
    rnd = random.Random(3)

    class Rn(SIM._Runner):
        def run(self, key, e, side, side_name, purpose, extra_env=None, timeout=None, profile=None):
            if key == "speed:ALL-r0:1:B":
                return {"ok": False, "side": side_name, "purpose": purpose, "error": "crash", "values": {}, "dir": ""}
            v = 1000 * (1 + 0.01 * rnd.gauss(0, 1))
            return {"ok": True, "side": side_name, "purpose": purpose, "values": {"m": v}, "dir": ""}

    ctx = X.Context(root=SIM.HERE, out=tmp_path, gpu="", dry_run=False, fake_profile=None, inputs={})
    s = SS.Session(cat, ctx, SIM._Journal(tmp_path / "j"), quick=True)
    s.runner = Rn(None)
    e = s.selected[0]
    s.correctness(e)
    s.speed(e)
    an = s.analyse(e)
    assert an["failed_runs"] == 1 and an["metrics"]["m"]["verdict"] == "undecided"
    b = B.bisect(s, e, run=True)
    assert b["row_bad"] and b["row_crashed"] and b["unexplained"], b
    row = {
        "id": e.id,
        "switches": [{"name": v.name, "topic": v.topic, "value": v.value} for v in e.profile_vars],
        "bisect": b,
        "state": "crashed",
    }
    text = V.bisect_view(row)["next"]
    assert "判为更差，但" not in text and "变慢" not in text and "失败" in text, text
    # the all-on tally of the same row: its own state, not counted as worse
    x = {
        "id": e.id,
        "mode": "ab",
        "class": "identical",
        "primary": "m",
        "all_on": True,
        "model": "m0",
        "speed": {"metrics": {"m": an["metrics"]["m"]}, "runs": an["runs"], "failed_runs": 1, "errors": ["crash"]},
        "correctness": {"status": "pass", "gate": True, "identical": True},
        "switches": row["switches"],
    }
    res = {"experiments": [x], "repeats": 2, "quick": True, "bisections": [b]}
    ao = V.all_on(res)
    assert ao["rows"][0]["state"] == "crashed"
    assert "更差" not in V.all_on_headline(res, ao)
    html = SE.all_on(res) + SE.field(res, V.hero(res))
    assert "速度运行失败" in html and "判为更差，但" not in html and "变慢要" not in html
    assert "0 更差" in html and "1 行速度运行失败" in html, html


def test_a_refute_bound_crossed_by_the_medians_alone_does_not_refute(tmp_path):
    """refute = max_ratio 0.97 on a higher-is-better metric ("B slower by more than 3 %"): B's medians are 4 %
    lower but the test cannot tell it from noise, so the outcome is not "refuted" and the page says the bound was
    crossed without a test. A slowdown that the test decides still refutes."""
    from surogate_card.results_page import sections as SE

    defaults = {"quick_repeats": 2, "looks": 3, "family_alpha": 0.10, "min_noise": 0.01}
    txt = SIM.catalog_text(1, defaults).replace(
        'primary = "m"', 'primary = "m"\nrefute = [{ metric = "m", max_ratio = 0.97 }]'
    )
    path = tmp_path / "sim.toml"
    path.write_text(txt, encoding="utf-8")
    cat = C.load(path)

    def session(a_vals, b_vals):
        it = {"A": iter(a_vals * 10), "B": iter(b_vals * 10)}
        ctx = X.Context(root=SIM.HERE, out=tmp_path, gpu="", dry_run=False, fake_profile=None, inputs={})
        sx = SS.Session(cat, ctx, SIM._Journal(tmp_path / "j"), quick=True, ids=["r0"])
        sx.runner = SIM._Runner(lambda eid, b, env=None: next(it["B" if b else "A"]))
        e = sx.selected[0]
        sx.speed(e)
        return sx.analyse(e)

    an = session([1000.0, 1080.0], [950.0, 1030.0])
    m = an["metrics"]["m"]
    assert m["verdict"] == "undecided" and m["ratio"] <= 0.97, m
    assert an["outcome"] != "refuted" and an["outcome"] == "refute_untested", an["outcome"]
    rule = [r for r in an["rules"] if r["kind"] == "refute"][0]
    assert rule["holds"] is False and rule["untested"] is True
    x = {"id": "r0", "mode": "ab", "primary": "m", "speed": {**an, "metrics": an["metrics"]}}
    body = SE._exp_body(x)
    assert "未经检验" in body and "规则结论</dt><dd>否定<" not in body, body
    an = session([1000.0, 1001.0], [900.0, 901.0])
    assert an["metrics"]["m"]["verdict"] == "worse" and an["outcome"] == "refuted"
    # an untested refute bound does not override a primary metric that the test judged better
    txt2 = txt.replace("max_ratio = 0.97", "min_ratio = 1.0")
    path.write_text(txt2, encoding="utf-8")
    cat = C.load(path)
    an = session([1000.0, 1001.0], [1100.0, 1101.0])
    assert an["metrics"]["m"]["verdict"] == "better" and an["outcome"] == "confirmed", an["outcome"]
    # a bound that no change at all satisfies ("not more than 5 % faster") is never a tested refutation
    assert not S.refute_tested({"metric": "m", "max_ratio": 1.05}, {"better": "higher", "verdict": "undecided"})
    assert not S.refute_tested({"metric": "m", "max_ratio": 1.05}, {"better": "higher", "verdict": "worse"})
    assert S.refute_tested({"metric": "t", "min_ratio": 1.03}, {"better": "lower", "verdict": "worse"})


# -- the bisection of a one-switch row (X5-3) ----------------------------------------------------------------
def test_a_lone_switch_that_is_only_not_better_is_not_named_the_cause(tmp_path):
    out = tmp_path / "q"
    code = cli.main(
        [
            "--root",
            str(ROOT),
            "run",
            "--quick",
            "--dry-run",
            "--ids",
            "ALL-qwen35-packed",
            "--out",
            str(out),
            "--gpu",
            "",
        ]
    )
    assert code == 0
    b = next(x for x in results(out)["bisections"] if x["row"] == "ALL-qwen35-packed")
    assert b["kind"] == "speed" and b["state"] == "done"
    assert b["culprits"] == [] and b["in_noise"] == ["SUROGATE_GDN_VARLEN"]
    text = (out / "index.html").read_text(encoding="utf-8")
    assert "让这一行变差的是" not in text and "不是这个开关拖慢了它" in text


def test_a_lone_switch_that_fails_correctness_is_the_cause():
    class Sess:
        def correct(self, row):
            return {"status": "fail", "gate": False, "why": "x"}

        def capture(self, row, name):
            return {"ok": True}

    row = type("R", (), {"mode": "ab", "profile_vars": [object()]})()
    kind, _ = B.trigger(Sess(), row)
    assert kind == "correctness" and B.row_is_bad(Sess(), row, kind)


# -- report from the journal (X5-4, X5-5) ---------------------------------------------------------------------
def test_report_without_inputs_judges_from_the_journal(tmp_path):
    cat = catalog(tmp_path)
    out = tmp_path / "o"
    assert real(cat, out, "--inputs", str(inputs(tmp_path))) == 0
    before = results(out)
    env_before = (out / "best.env").read_text(encoding="utf-8")
    assert "export T_SPEED=1.08" in env_before
    assert cli.main(["--root", str(ROOT), "report", "--out", str(out)]) == 0  # no --inputs, no --catalog
    after = results(out)
    assert after["not_measured"] == before["not_measured"] == []
    assert exp(after, "fast")["speed"]["metrics"]["tok_s"]["verdict"] == "better"
    assert "export T_SPEED=1.08" in (out / "best.env").read_text(encoding="utf-8")


def test_report_of_a_dry_run_directory_stays_a_dry_run(tmp_path):
    out = tmp_path / "d"
    mini, fake = CARD / "tests/data/mini.toml", CARD / "tests/data/fake.toml"
    args = ["--root", str(ROOT), "--catalog", str(mini), "run", "--dry-run", "--fake-profile", str(fake)]
    assert cli.main([*args, "--out", str(out), "--gpu", "", "--ids", "good,noisy"]) == 0
    before = results(out)
    assert cli.main(["--root", str(ROOT), "report", "--out", str(out)]) == 0
    after = results(out)
    assert after["synthetic"] and after["not_measured"] == before["not_measured"]
    assert [exp(after, i)["correctness"]["status"] for i in ("good", "noisy")] == ["pass", "pass"]


def test_report_keeps_the_end_state_of_the_last_session(tmp_path):
    cat = catalog(tmp_path)
    out = tmp_path / "o"
    assert real(cat, out, "--inputs", str(inputs(tmp_path)), "--max-new-steps", "9") == 3
    assert results(out)["state"] == "interrupted"
    assert cli.main(["--root", str(ROOT), "report", "--out", str(out)]) == 0
    res = results(out)
    assert res["state"] == "interrupted"
    reasons = " ".join(n["reason"] for n in res["not_measured"])
    assert "运行失败" not in reasons and "被中断" in reasons


# -- resume after a change (X5-7) --------------------------------------------------------------------------
def test_resume_reruns_an_experiment_whose_switch_changed(tmp_path, capsys):
    out = tmp_path / "o"
    inp = inputs(tmp_path)
    assert real(catalog(tmp_path), out, "--inputs", str(inp), "--ids", "fast") == 0
    assert exp(results(out), "fast")["speed"]["metrics"]["tok_s"]["verdict"] == "better"
    assert real(catalog(tmp_path, {"T_SPEED": "0.90"}), out, "--inputs", str(inp), "--ids", "fast") == 0
    m = exp(results(out), "fast")["speed"]["metrics"]["tok_s"]
    assert m["verdict"] == "worse" and m["b"]["median"] < m["a"]["median"]
    assert "运行的内容变了" in capsys.readouterr().err


# -- NaN in a series (X5-6) ------------------------------------------------------------------------------------
def test_a_nan_loss_fails_that_experiment_and_nothing_else(tmp_path):
    cat = catalog(tmp_path, {"T_NAN": "1"})
    out = tmp_path / "o"
    assert real(cat, out, "--inputs", str(inputs(tmp_path))) == 0
    res = results(out)
    f = exp(res, "fast")["correctness"]
    assert f["status"] == "fail" and "输出比较不通过" in f["why"]
    assert exp(res, "same")["correctness"]["status"] == "pass"
    json.loads((out / "results.json").read_text(encoding="utf-8"), parse_constant=lambda c: pytest.fail(c))
    assert cli.main(["--root", str(ROOT), "report", "--out", str(out)]) == 0


# -- one session per output directory (X5-8) -----------------------------------------------------------------
def test_a_second_session_on_the_same_out_is_refused(tmp_path, capsys):
    out = tmp_path / "o"
    assert real(catalog(tmp_path), out, "--inputs", str(inputs(tmp_path)), "--ids", "same") == 0
    held, _ = cli.lock_out(out)
    try:
        assert real(catalog(tmp_path), out, "--inputs", str(inputs(tmp_path))) == 4
        assert "另一个会话正在使用" in capsys.readouterr().err
        assert cli.main(["--root", str(ROOT), "report", "--out", str(out)]) == 4
    finally:
        held.close()
    assert real(catalog(tmp_path), out, "--inputs", str(inputs(tmp_path)), "--ids", "same") == 0


# -- signals and leftovers (X5-10) ------------------------------------------------------------------------------
def _card_process(tmp: Path, out: Path, piddir: Path, ignore_hup: bool = False) -> subprocess.Popen:
    cat = catalog(tmp, {"T_SPEED": "1.08", "T_SLEEP": "60"})
    env = {**os.environ, "PYTHONPATH": str(CARD / "src"), "T_PIDDIR": str(piddir)}
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "surogate_card",
        "--root",
        str(ROOT),
        "--catalog",
        str(cat),
        "run",
        "--out",
        str(out),
        "--gpu",
        "",
        "--ids",
        "fast",
        "--inputs",
        str(inputs(tmp)),
    ]
    pre = (lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN)) if ignore_hup else None  # as nohup does
    return subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, preexec_fn=pre)


def _wait_pid(piddir: Path, timeout: float = 60) -> int:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        files = sorted(piddir.glob("pid-*"))
        if files and files[0].read_text().strip():
            return int(files[0].read_text())
        time.sleep(0.1)
    raise AssertionError("the run never started")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    return stat.exists() and stat.read_text().rsplit(")", 1)[-1].split()[0] != "Z"


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])
def test_sigterm_and_sighup_stop_the_children(tmp_path, sig):
    piddir = tmp_path / "pids"
    piddir.mkdir()
    p = _card_process(tmp_path, tmp_path / "o", piddir)
    child = _wait_pid(piddir)
    p.send_signal(sig)
    assert p.wait(timeout=60) == 130
    time.sleep(0.2)
    assert not _alive(child)


def test_a_killed_session_leaves_nothing_running_after_the_next_start(tmp_path, capsys):
    piddir = tmp_path / "pids"
    piddir.mkdir()
    out = tmp_path / "o"
    p = _card_process(tmp_path, out, piddir)
    child = _wait_pid(piddir)
    p.kill()  # SIGKILL: no handler runs
    p.wait(timeout=30)
    assert _alive(child)
    try:
        assert real(catalog(tmp_path), out, "--inputs", str(inputs(tmp_path)), "--ids", "same") == 0
        assert not _alive(child) and "上一个会话留下" in capsys.readouterr().err
    finally:
        if _alive(child):
            os.killpg(child, signal.SIGKILL)


# -- a full disk (X5-13) -----------------------------------------------------------------------------------------
def test_a_full_disk_stops_the_session_without_recording(tmp_path, monkeypatch, capsys):
    out = tmp_path / "o"
    monkeypatch.setattr(SS.Session, "free_bytes", lambda self: 1024.0)
    cat = catalog(tmp_path, defaults="min_free_gib = 1")
    assert real(cat, out, "--inputs", str(inputs(tmp_path))) == 3
    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert state["steps"] == {} and state["sessions"][-1]["state"] == "disk_full"
    assert "磁盘空间不够" in capsys.readouterr().err


def test_a_run_that_failed_for_lack_of_space_is_not_journaled(tmp_path):
    out = tmp_path / "o"
    cat = catalog(tmp_path, {"T_SPEED": "1.08", "T_ENOSPC": "1"})
    assert real(cat, out, "--inputs", str(inputs(tmp_path)), "--ids", "fast") == 3
    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert "capture:fast:B" not in state["steps"] and "capture:fast:A" in state["steps"]


def test_write_json_leaves_no_partial_file(tmp_path, monkeypatch):
    from surogate_card import journal as J

    def boom(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(J.os, "replace", boom)
    with pytest.raises(OSError):
        J.write_json(tmp_path / "x.json", {"a": 1})
    monkeypatch.undo()
    assert list(tmp_path.iterdir()) == []


# -- the machine query (X5-11) -------------------------------------------------------------------------------
def test_a_rejected_field_does_not_lose_the_uuid(tmp_path):
    smi = tmp_path / "nvidia-smi"
    smi.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "q = next((a.split('=', 1)[1] for a in sys.argv if a.startswith('--query-gpu=')), None)\n"
        "if q is None:\n"
        "    sys.exit(0)\n"
        "if 'clocks_throttle_reasons.active' in q:\n"
        "    print('Field \"clocks_throttle_reasons.active\" is not a valid field to query.')\n"
        "    sys.exit(2)\n"
        "f = q.split(',')\n"
        "print(', '.join(f))\n"
        "print(', '.join('GPU-aaaa' if x == 'uuid' else 'v' for x in f))\n",
        encoding="utf-8",
    )
    smi.chmod(0o755)
    cat = C.load(catalog(tmp_path))
    ctx = X.Context(
        root=ROOT,
        out=tmp_path / "o",
        gpu="",
        dry_run=False,
        fake_profile=None,
        inputs={},
        tool_override={"nvidia_smi": [str(smi)]},
    )
    runner = X.Runner(ctx, cat)
    runner.tools["nvidia_smi"] = [str(smi)]
    m = M.record(runner, dict(os.environ))
    assert m.get("gpu", {}).get("uuid") == "GPU-aaaa", m
    assert m["gpu_fields_rejected"] == ["clocks_throttle_reasons.active"]


def test_machine_record_reads_a_driver_that_keeps_units_and_renames_headers(tmp_path):
    # R2-5-1, R2-5-2: without nounits the real tool prints "575.00 W"; R535+ heads the alias with the canonical name.
    from surogate_card import utilization as U
    from surogate_card.results_page import sections as SEC

    smi = tmp_path / "nvidia-smi"
    smi.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "q = next((a.split('=', 1)[1] for a in sys.argv if a.startswith('--query-gpu=')), None)\n"
        "if q is None:\n"
        "    sys.exit(0)\n"
        "nounits = any('nounits' in a for a in sys.argv)\n"
        "known = {'uuid': ('uuid', 'GPU-aaaa'), 'power.limit': ('power.limit [W]', '575.00 W'),\n"
        "         'clocks.max.sm': ('clocks.max.sm [MHz]', '3090 MHz'), 'memory.total': ('memory.total [MiB]', '32607 MiB'),\n"
        "         'clocks_throttle_reasons.active': ('clocks_event_reasons.active', '0x0000000000000004')}\n"
        "f = q.split(',')\n"
        "h = [known.get(x, (x, 'v'))[0] for x in f]\n"
        "v = [known.get(x, (x, 'v'))[1] for x in f]\n"
        "print(', '.join(h))\n"
        "print(', '.join(x.split(' ')[0] if nounits else x for x in v))\n",
        encoding="utf-8",
    )
    smi.chmod(0o755)
    cat = C.load(catalog(tmp_path))
    ctx = X.Context(
        root=ROOT,
        out=tmp_path / "o",
        gpu="",
        dry_run=False,
        fake_profile=None,
        inputs={},
        tool_override={"nvidia_smi": [str(smi)]},
    )
    runner = X.Runner(ctx, cat)
    runner.tools["nvidia_smi"] = [str(smi)]
    m = M.record(runner, dict(os.environ))
    s = U.summarize(tmp_path / "none", {}, m)
    assert s["power_limit_w"] == 575.0 and s["sm_max_mhz"] == 3090.0 and s["mem_total_mib"] == 32607.0
    assert U._num("575.00 W") == 575.0
    html = SEC.machine({"machine": m})
    assert "575.00 / " in html and "W W" not in html and "MiB MiB" not in html
    assert "0x0000000000000004" in html


# -- paths that need quoting (X5-12) -----------------------------------------------------------------------------
def test_yaml_values_that_need_quoting_are_quoted():
    assert X.yaml_set("a: 1\n", "log_file", "/x/测试 dir #1/log.json") == 'a: 1\nlog_file: "/x/测试 dir #1/log.json"\n'
    assert X.yaml_set("max_steps: 1\n", "max_steps", "20") == "max_steps: 20\n"
    assert X.yaml_set("", "lora", "true").strip() == "lora: true"
    assert X.yaml_set("", "model", "Qwen/Qwen3-0.6B").strip() == 'model: "Qwen/Qwen3-0.6B"'
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load(X.yaml_set("", "log_file", "/x/a dir #1/b: c"))
    assert cfg["log_file"] == "/x/a dir #1/b: c"


def test_the_documented_dry_run_works_in_a_directory_with_a_space(tmp_path):
    out = tmp_path / "测试 dir #1"
    code = cli.main(["--root", str(ROOT), "run", "--dry-run", "--ids", "T31-0.6b-bf16", "--out", str(out), "--gpu", ""])
    assert code == 0
    c = exp(results(out), "T31-0.6b-bf16")["correctness"]
    assert c["gate"] and c["status"] in ("pass", "pass_within_baseline"), c


# -- inputs (X4-1, X4-2) ---------------------------------------------------------------------------------------
def test_list_names_a_given_path_that_does_not_exist(tmp_path, capsys):
    p = tmp_path / "card-inputs.toml"
    p.write_text('art = "/no/such/model.sinfer"\nnot-an-input = "x"\n', encoding="utf-8")
    assert real(catalog(tmp_path), tmp_path / "o", "--inputs", str(p), cmd="list") == 0
    text = capsys.readouterr().out
    assert "给出的路径不存在：/no/such/model.sinfer" in text
    assert "not-an-input 不是目录表里的输入 id" in text


def test_a_cpu_training_row_is_skipped_on_a_small_host(tmp_path, capsys):
    fake = tmp_path / "fake.toml"
    fake.write_text("host_mem_gib = 64\n" + (CARD / "fake/profile.toml").read_text(encoding="utf-8"), "utf-8")
    out = tmp_path / "o"
    args = ["--root", str(ROOT), "list", "--quick", "--dry-run", "--fake-profile", str(fake), "--out", str(out)]
    assert cli.main([*args, "--ids", "ALL-cpu-8b,ALL-lora-bf16-06b"]) == 0
    listed = capsys.readouterr().out
    assert "主机内存不够：主机内存 64 GiB，需要约 100 GiB" in listed
    cat = C.load(CARD / "experiments.toml")
    ctx = X.Context(root=ROOT, out=out, gpu="", dry_run=True, fake_profile=fake, inputs={"qwen3-8b": "Qwen/Qwen3-8B"})
    import tomllib

    sess = SS.Session(
        cat,
        ctx,
        SS.J.Journal(out),
        ids=["ALL-cpu-8b", "ALL-lora-bf16-06b"],
        quick=True,
        fake_profile_data=tomllib.loads(fake.read_text(encoding="utf-8")),
    )
    need = sess.host_mem_need(cat.experiment("ALL-cpu-8b"))
    assert 95 <= need <= 105  # 12 bytes x 8.19B parameters + slack
    p = sess.prerequisites(cat.experiment("ALL-cpu-8b"))
    assert p["status"] == "missing_memory" and "主机内存 64 GiB" in p["why"]
    assert sess.host_mem_need(cat.experiment("ALL-lora-bf16-06b")) is None


def test_the_input_table_names_every_quick_and_first_session_input():
    cat = C.load(CARD / "experiments.toml")
    text = (ROOT / "fork/docs/card.md").read_text(encoding="utf-8")
    table = text.split("### 输入从哪里来", 1)[1].split("\n## ", 1)[0]
    for quick in (True, False):
        for e in SS.select(cat, None, 1, quick):
            for iid in C.required_inputs(cat, e):
                if not cat.inputs[iid].get("hub"):
                    assert f"`{iid}`" in table, iid
    assert "Qwen3.6-27B" not in cat.inputs["s27b-nvfp4"]["desc"]


def test_the_hub_models_and_datasets_of_the_quick_rows_are_downloaded_beforehand():
    """A Hub model or dataset is otherwise downloaded inside the first run that uses it, whose timeout is FIRST_FACTOR x
    est_s (ALL-cpu-8b: 1 h for about 16 GB of Qwen3-8B, the model load and the steps). card.md must give the download
    command of every Hub model and dataset a quick row uses, and say that a first run that times out on a new host is
    usually the download, before it suggests a larger est_s."""
    cat = C.load(CARD / "experiments.toml")
    text = (ROOT / "fork/docs/card.md").read_text(encoding="utf-8")
    section = text.split("### 输入从哪里来", 1)[1].split("\n## ", 1)[0]
    hubs, sets = set(), set()
    for e in SS.select(cat, None, 1, True):
        for iid in C.required_inputs(cat, e):
            if cat.inputs[iid].get("hub"):
                hubs.add(cat.inputs[iid]["hub"])
        base = C.merged_vars(cat, e).get("base_yaml")
        if base:
            body = (ROOT / base).read_text(encoding="utf-8").split("datasets:", 1)[-1]
            sets.update(re.findall(r'path:\s*"?([\w.-]+/[\w.-]+)"?', body.split("\n\n", 1)[0]))
    assert "Qwen/Qwen3-8B" in hubs and "OpenLLM-Ro/ro_gsm8k" in sets, (hubs, sets)
    for h in hubs:
        assert f".venv/bin/hf download {h}\n" in section, h
    for d in sets:
        assert f".venv/bin/hf download {d} --repo-type dataset" in section, d
    timeouts = next(line for line in text.splitlines() if line.startswith("- 超时："))
    assert timeouts.index("下载") < timeouts.index("改大"), timeouts


# -- the environment and the interpreters (X8-3, X4-4, X8-2) --------------------------------------------------
def test_the_scrub_keeps_paths_and_caches(monkeypatch):
    monkeypatch.setenv("SUROGATE_SERVE_CACHE", "/big/cache")
    monkeypatch.setenv("SUROGATE_SERVE_BIN", "/build/serve")
    monkeypatch.setenv("SUROGATE_FORK_SOMETHING", "1")
    ctx = X.Context(root=ROOT, out=Path("/nonexistent"), gpu="", dry_run=False, fake_profile=None, inputs={})
    env = ctx.base_env()
    assert env["SUROGATE_SERVE_CACHE"] == "/big/cache" and env["SUROGATE_SERVE_BIN"] == "/build/serve"
    assert "SUROGATE_FORK_SOMETHING" not in env and "SUROGATE_FORK_SOMETHING" in ctx.scrubbed
    assert "SUROGATE_SERVE_CACHE" in (ROOT / "fork/docs/card.md").read_text(encoding="utf-8")


def test_a_python_without_pytest_is_a_missing_tool(tmp_path):
    fake_py = tmp_path / "python"
    fake_py.write_text("#!/bin/sh\necho 'No module named pytest' >&2\nexit 1\n", encoding="utf-8")
    fake_py.chmod(0o755)
    p = tmp_path / "c.toml"
    p.write_text(
        f'schema = 1\n[tool.check_pytest]\ncandidates = [["{fake_py}", "-m", "pytest"]]\nprobe = ["--version"]\n',
        encoding="utf-8",
    )
    cat = C.load(p)
    ctx = X.Context(root=ROOT, out=tmp_path, gpu="", dry_run=False, fake_profile=None, inputs={})
    assert X.resolve_tool(ctx, cat, "check_pytest") is None
    repo = C.load(CARD / "experiments.toml")
    assert repo.probes.get("check_pytest") == ["--version"]


def test_exp_venv_replaces_a_cpu_torch_when_cuda_is_asked_for(tmp_path):
    root = tmp_path / "repo"
    (root / "fork/.venv-experimental/bin").mkdir(parents=True)
    (root / "fork/experimental").mkdir(parents=True)
    (root / "fork/experimental/requirements-ci.txt").write_text("", encoding="utf-8")
    (root / "fork/dev").write_text((ROOT / "fork/dev").read_text(encoding="utf-8"), encoding="utf-8")
    (root / "fork/dev").chmod(0o755)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "uv.log"
    (bindir / "uv").write_text(f'#!/bin/sh\necho "$@" >> {log}\n', encoding="utf-8")
    (bindir / "uv").chmod(0o755)
    py = root / "fork/.venv-experimental/bin/python"
    for version, reinstall in (("2.11.0+cpu", True), ("2.11.0", False)):
        py.write_text(
            "#!/bin/sh\n"
            f'case "$*" in *importlib.metadata*) case "{version}" in *+cpu) exit 0;; *) exit 1;; esac;; esac\n'
            "exit 0\n",
            encoding="utf-8",
        )
        py.chmod(0o755)
        log.write_text("", encoding="utf-8")
        env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "FORK_TORCH_INDEX": "pypi"}
        r = subprocess.run(
            ["bash", str(root / "fork/dev"), "exp-train", "x.yaml"],
            env=env,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert r.returncode == 0, r.stderr
        assert ("--reinstall-package torch" in log.read_text()) == reinstall


# -- catalog texts (T10-1, T16-2) and the first set-up (X4-3) -------------------------------------------------
def test_t94_rejects_the_explicit_lane_count_line():
    import re

    cat = C.load(CARD / "experiments.toml")
    line = "[colocate concurrency] serve path, 16 lanes, KV 98304 tokens: infer.max_num_seqs=16 is set and wins"
    src = (ROOT / "surogate/_fork/colocate_concurrency.py").read_text(encoding="utf-8")
    assert "is set and wins" in src
    rows = [e for e in cat.experiments if e.topic == "T94" and e.workload == "grpo"]
    assert rows
    for e in rows:
        assert any(re.search(p, line) for p in e.b_reject), e.id


def test_t98_one_user_greedy_runs_one_request_at_a_time_and_says_output_may_differ():
    e = C.load(CARD / "experiments.toml").experiment("T98-u1")
    assert e.vars.get("greedy_conc") == "1"
    assert "预期与 A 相同" not in e.reads_text and "2–63" in e.reads_text


def test_the_first_set_up_lists_the_packages_the_release_build_installs():
    import re

    script = (ROOT / "fork/native/release/build-wheel.sh").read_text(encoding="utf-8")
    block = script.split("apt-get install", 1)[1].split("echo", 1)[0]
    packages = [w for w in block.split() if re.fullmatch(r"[a-z0-9][a-z0-9.+\-]+", w)]
    readme = (ROOT / "fork/README.md").read_text(encoding="utf-8")
    section = readme.split("### 全新 Ubuntu 主机（RTX 5090）", 1)[1].split("\n## ", 1)[0]
    for pkg in packages:
        assert pkg in section, pkg
    for word in ("rustup", "cudnn", "SERVE_CUDA_ARCHS=120a", "card run --quick", "pytest"):
        assert word in section, word


# -- review CARD-r1 ------------------------------------------------------------------------------------------------
def test_equal_samples_of_a_sampled_metric_are_not_an_exact_difference():
    """A sampled memory peak takes two levels: two equal runs a side say nothing about its spread."""
    v = S.verdict([30600.0, 30600.0], [30000.0, 30000.0], "lower", 0.003, min_n=2, alpha=0.003)
    assert v["verdict"] == "undecided" and "不能检验" in v["why"]
    assert S.wants_more(v, 2, 6)  # more runs can still decide it
    # a deterministic count gets the exact permutation test: two runs a side (p = 1/3) do not decide, six do
    exact = S.verdict([30600.0, 30600.0], [30000.0, 30000.0], "lower", 0.0, min_n=2, alpha=0.003, exact=True)
    assert exact["verdict"] == "undecided" and abs(exact["p"] - 1 / 3) < 1e-12
    assert S.wants_more(exact, 2, 6)
    exact = S.verdict([30600.0] * 6, [30000.0] * 6, "lower", 0.0, min_n=2, alpha=0.003, exact=True)
    assert exact["verdict"] == "better" and abs(exact["p"] - 2 / 924) < 1e-12
    assert S.deterministic({"min_noise": 0.0}, 0.01) and not S.deterministic({"min_noise": 0.003}, 0.01)
    assert not S.deterministic({}, 0.01) and S.deterministic({"deterministic": True, "min_noise": 0.01}, 0.01)


def _sim_catalog(tmp_path: Path, min_noise: float | None = None) -> C.Catalog:
    import tomllib

    defaults = tomllib.loads(Path(SIM.REPO_CATALOG).read_text(encoding="utf-8")).get("defaults", {})
    p = tmp_path / "sim.toml"
    p.write_text(SIM.catalog_text(10, defaults, min_noise), encoding="utf-8")
    return C.load(p)


def test_a_sampled_peak_with_two_levels_is_rarely_called_better(tmp_path):
    """Through the real Session (simulate --noise levels, the floor of peak_mib): the reviewer found 6% of such
    rows called better."""
    cat = _sim_catalog(tmp_path, 0.003)
    r = SIM.simulate(cat, 10, True, 0.02, 0.0, 150, "levels", seed=5, spike=0.5)
    assert r["better"] <= 0.01 and r["worse"] <= 0.01, r


def _quick_session(tmp_path: Path, ids: list[str]) -> SS.Session:
    cat = C.load(CARD / "experiments.toml")
    ctx = X.Context(root=ROOT, out=tmp_path, gpu="", dry_run=True, fake_profile=None, inputs={})
    return SS.Session(cat, ctx, SIM._Journal(tmp_path / "j"), ids=ids, quick=True)


def test_the_bisection_has_its_own_share_of_the_family_rate(tmp_path):
    sess = _quick_session(tmp_path, ["ALL-*"])
    rows = [e for e in sess.selected if len(e.profile_vars) >= 2]
    assert sess.splits == len(rows) >= 2 and 0 < sess.bisect_share < 1
    # the rows and the bisections together spend family_alpha: Bonferroni over every verdict of the session
    assert sess.deciding == 2  # the plan 2, 4, 6 decides at 4 and 6 runs a side
    total = sess.alpha * sess.rows * sess.deciding
    for row in rows:
        k = len(row.profile_vars)
        h = k // 2
        halves = sess.bisect_alpha(row, h, "half") + sess.bisect_alpha(row, k - h, "half")
        total += (halves + sess.bisect_alpha(row, k - 1, "final")) * sess.deciding
    assert abs(total - sess.family_alpha) < 1e-12
    # a row judged worse: its tree may use the row's own level, weighted by the node's share of the switches
    row = rows[0]
    k = len(row.profile_vars)
    assert sess.bisect_alpha(row, 1, "half", row_worse=True) == max(sess.alpha / k, sess.bisect_alpha(row, 1, "half"))
    assert sess.bisect_alpha(row, k - 1, "final", row_worse=True) == sess.bisect_alpha(row, k - 1, "final")
    # a node is judged at its own level, not at the level of a row
    row = rows[0]
    n = B.node(row, row.profile_vars[:1])
    sess.node_alpha[n.id] = sess.bisect_alpha(row, 1, "half")
    assert sess.alpha_of(n) < sess.alpha and sess.alpha_of(row) == sess.alpha


def test_the_bisection_rarely_names_a_switch_without_effect(tmp_path):
    """The real bisection on ten quick rows of two switches and no effect: before, about 5% of such sessions named
    a wrong culprit (the halves were tested at the level of a row, outside the family)."""
    cat = _sim_catalog(tmp_path)
    r = SIM.simulate_bisect(cat, 10, 2, 0.01, 0.0, 120, seed=11)
    assert r["wrong_sessions"] <= 0.02, r
    r = SIM.simulate_bisect(cat, 10, 2, 0.01, 0.08, 20, seed=11)
    assert r["found"] >= 0.8 and r["wrong_rows"] == 0.0, r  # a real culprit is still found


def _row(culprits=(), unexplained=(), row_bad=True):
    sw = [{"name": f"V{i}", "topic": f"T{i}", "value": "1"} for i in range(2)]
    b = {
        "kind": "speed",
        "state": "done",
        "why": "x",
        "culprits": list(culprits),
        "unexplained": [list(u) for u in unexplained],
        "row_bad": row_bad,
        "steps": [],
    }
    return {"id": "ALL-x", "switches": sw, "bisect": b}


def test_the_page_says_may_slow_when_the_row_itself_was_not_worse():
    from surogate_card.results_page import view as V

    text = V.bisect_view(_row(["V0"], row_bad=False))["next"]
    assert "可能让这一行变慢" in text and "让这一行变差的是" not in text
    assert "让这一行变差的是" in V.bisect_view(_row(["V0"], row_bad=True))["next"]


def test_the_suggested_single_switch_command_carries_the_inputs_and_its_own_out():
    # Without --inputs the serving rows it suggests skip as missing inputs; the quick --out refuses a full session.
    from surogate_card.results_page import view as V

    text = V.bisect_view(_row(["V0"]), "/data/my inputs.toml")["next"]
    assert "--ids <topic> --inputs '/data/my inputs.toml' --out build/card/run" in text, text
    res = {"sessions": [{"inputs_file": "/data/in.toml"}, {"inputs_file": None}], "all_on": None}
    assert V.last_inputs_file(res) == "/data/in.toml"
    assert "--inputs card-inputs.toml" in V.bisect_view(_row(["V0"]))["next"]


def test_an_unexplained_slowdown_of_a_worse_row_is_not_a_gain_in_the_noise():
    from surogate_card.results_page import view as V

    text = V.bisect_view(_row(unexplained=[["V0", "V1"]], row_bad=True))["next"]
    assert "这一行判为更差" in text and "收益在噪声内" not in text
    text = V.bisect_view(_row(unexplained=[["V0", "V1"]], row_bad=False))["next"]
    assert "收益在噪声内" not in text and "没有找到拖慢这一行的单个开关" in text


def test_undecided_rows_are_not_said_to_overlap():
    from surogate_card.results_page import sections as SEC

    assert "重叠" not in SEC.SOURCE_TEXT["none"] and "检验分不出" in SEC.SOURCE_TEXT["none"]


def test_a_session_started_under_nohup_survives_sighup(tmp_path):
    piddir = tmp_path / "pids"
    piddir.mkdir()
    p = _card_process(tmp_path, tmp_path / "o", piddir, ignore_hup=True)
    child = _wait_pid(piddir)
    p.send_signal(signal.SIGHUP)
    time.sleep(1.0)
    assert p.poll() is None and _alive(child)  # still running
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=60) == 130


def test_report_after_kill_9_does_not_call_the_session_finished(tmp_path):
    piddir = tmp_path / "pids"
    piddir.mkdir()
    out = tmp_path / "o"
    p = _card_process(tmp_path, out, piddir)
    child = _wait_pid(piddir)
    p.kill()
    p.wait(timeout=30)
    try:
        assert cli.main(["--root", str(ROOT), "report", "--out", str(out)]) == 0
        res = results(out)
        assert res["state"] == "unfinished"
        assert "没有正常结束" in (out / "index.html").read_text(encoding="utf-8")
    finally:
        if _alive(child):
            os.killpg(child, signal.SIGKILL)


def test_steps_of_an_older_card_are_named_and_not_silently_dropped(tmp_path, capsys):
    cat = catalog(tmp_path)
    out = tmp_path / "o"
    inp = inputs(tmp_path)
    assert real(cat, out, "--inputs", str(inp)) == 0
    # the journal as the card before a16e1ee8 wrote it: no "spec" in any record
    st = json.loads((out / "state.json").read_text(encoding="utf-8"))
    for r in st["steps"].values():
        r.pop("spec", None)
    (out / "state.json").write_text(json.dumps(st), encoding="utf-8")
    env_before = (out / "best.env").read_text(encoding="utf-8")
    assert "export T_SPEED=1.08" in env_before
    capsys.readouterr()
    assert cli.main(["--root", str(ROOT), "report", "--out", str(out)]) == 4
    assert "旧版本" in capsys.readouterr().err
    assert (out / "best.env").read_text(encoding="utf-8") == env_before  # not replaced by an empty one
    assert real(cat, out, "--inputs", str(inp)) == 0
    assert "旧版本" in capsys.readouterr().err
    st = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert st["legacy_steps"] and all("spec" in r for k, r in st["steps"].items() if k.startswith("speed:"))
    assert "export T_SPEED=1.08" in (out / "best.env").read_text(encoding="utf-8")


def test_nan_on_both_sides_is_not_identical(tmp_path):
    extra = """
[[experiment]]
id = "diverge"
topic = "Y3"
title = "both sides diverge"
source = "test"
workload = "cmd"
model = "art"
a = { env = { T_NAN = "1" } }
b = { env = { T_NAN = "1", T_SPEED = "1.08" } }
primary = "tok_s"
priority = 1
"""
    cat = catalog(tmp_path, extra=extra)
    out = tmp_path / "o"
    assert real(cat, out, "--inputs", str(inputs(tmp_path)), "--ids", "diverge") == 0
    c = exp(results(out), "diverge")["correctness"]
    assert c["status"] == "fail" and "NaN" in c["why"] and not c.get("identical")
    assert "T_SPEED" not in (out / "best.env").read_text(encoding="utf-8")


def test_enospc_on_another_file_system_names_it_and_does_not_block_every_resume(tmp_path, capsys):
    out = tmp_path / "o"
    cat = catalog(tmp_path, {"T_SPEED": "1.08", "T_ENOSPC": "1"})
    inp = inputs(tmp_path)
    assert real(cat, out, "--inputs", str(inp), "--ids", "fast") == 3
    err = capsys.readouterr().err
    assert "不是 --out" in err and "No space left on device" in err
    assert real(cat, out, "--inputs", str(inp), "--ids", "fast") == 0  # the same failure again is recorded
    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    rec = state["steps"]["capture:fast:B"]
    assert not rec["ok"] and "No space left" in rec["enospc"]


def test_report_of_a_directory_without_a_session_writes_nothing(tmp_path, capsys):
    root = tmp_path / "root"
    quick = root / "build" / "card" / "quick"
    assert real(catalog(tmp_path), quick, "--inputs", str(inputs(tmp_path)), "--ids", "same") == 0
    capsys.readouterr()
    assert cli.main(["--root", str(root), "report"]) == 2
    err = capsys.readouterr().err
    assert "没有任何会话的结果" in err and str(quick) in err
    assert not (root / "build" / "card" / "run").exists()


# -- review CARD-r4 ------------------------------------------------------------------------------------------------
def _comparable(res: dict) -> dict:
    """results.json without what differs between two writes of the same journal: the time it was written and the
    catalog path (report reads the copy the session left in <out>/catalog/)."""
    return {k: v for k, v in res.items() if k not in ("generated", "catalog")}


def _env_lines(out) -> list[str]:
    """best.env without its first line, which carries the second it was written."""
    lines = (out / "best.env").read_text(encoding="utf-8").splitlines()
    assert "生成于" in lines[0]
    return lines[1:]


def test_a_session_with_ids_keeps_the_switches_of_earlier_sessions_and_matches_report(tmp_path):
    """Two sessions with disjoint --ids in one directory: the switch confirmed by the first must not vanish from
    best.env and the page of the second, and report on the same journal writes the same files as run."""
    cat = catalog(tmp_path)
    out = tmp_path / "o"
    inp = str(inputs(tmp_path))
    assert real(cat, out, "--inputs", inp, "--ids", "fast") == 0
    assert "export T_SPEED=1.08" in (out / "best.env").read_text(encoding="utf-8")
    assert real(cat, out, "--inputs", inp, "--ids", "same") == 0
    env_run = _env_lines(out)
    res_run = results(out)
    assert "export T_SPEED=1.08" in env_run, env_run
    assert {x["id"] for x in res_run["experiments"]} == {"fast", "same"}
    assert "fast" in (out / "index.html").read_text(encoding="utf-8")
    assert cli.main(["--root", str(ROOT), "report", "--out", str(out)]) == 0
    assert _env_lines(out) == env_run
    assert _comparable(results(out)) == _comparable(res_run)


def test_a_full_disk_while_writing_the_progress_page_stops_the_quick_session_resumably(tmp_path, monkeypatch, capsys):
    """The page of a quick session is written after every tier: ENOSPC there is a full disk (exit 3, state
    disk_full, no traceback), and any other error of the page does not stop the remaining rows."""
    import errno

    from surogate_card import journal as J
    from surogate_card import report as R

    orig = J.write_text
    seen = {"n": 0}

    def full(path, text, backup=False):
        if Path(path).name == "index.html":
            seen["n"] += 1
            if seen["n"] == 1:
                raise OSError(errno.ENOSPC, "No space left on device", str(path))
        return orig(path, text, backup)

    monkeypatch.setattr(J, "write_text", full)
    out = tmp_path / "q"
    args = ["--root", str(ROOT), "run", "--quick", "--dry-run", "--ids", "ALL-ring-06b,ALL-lora-bf16-06b"]
    assert cli.main([*args, "--out", str(out), "--gpu", ""]) == 3
    err = capsys.readouterr().err
    assert "磁盘空间不够" in err and "Traceback" not in err
    st = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert st["sessions"][-1]["state"] == "disk_full"
    monkeypatch.setattr(J, "write_text", orig)
    # a bug in the page of a session in progress: recorded, the session goes on and finishes both rows
    real_build = R.build

    def broken(sess, state):
        if state == "running":
            raise ValueError("page bug")
        return real_build(sess, state)

    monkeypatch.setattr(R, "build", broken)
    out2 = tmp_path / "q2"
    assert cli.main([*args, "--out", str(out2), "--gpu", ""]) == 0
    res = results(out2)
    assert "page bug" in res["errors"].get("page", "")
    st = json.loads((out2 / "state.json").read_text(encoding="utf-8"))
    assert {k.split(":")[1] for k in st["steps"] if k.startswith("speed:")} >= {"ALL-ring-06b", "ALL-lora-bf16-06b"}


def test_report_without_options_rewrites_the_dry_run_it_judged(tmp_path, capsys):
    """A dry-run session written to the default run directory: report without options rebuilds that directory and
    does not create build/card/dry-run."""
    root = tmp_path / "root"
    run = root / "build" / "card" / "run"
    code = cli.main(
        [
            "--root",
            str(root),
            "--catalog",
            str(ROOT / "fork/card/experiments.toml"),
            "run",
            "--dry-run",
            "--ids",
            "T31-0.6b-bf16",
            "--out",
            str(run),
            "--gpu",
            "",
        ]
    )
    assert code == 0
    (run / "index.html").unlink()
    capsys.readouterr()
    assert cli.main(["--root", str(root), "--catalog", str(ROOT / "fork/card/experiments.toml"), "report"]) == 0
    assert (run / "index.html").exists()
    assert not (root / "build" / "card" / "dry-run").exists()


# -- review CARD-r2 ------------------------------------------------------------------------------------------------
def test_a_count_that_sometimes_moves_by_a_page_is_rarely_called_better(tmp_path):
    """A deterministic count (min_noise = 0) that follows free device memory: before, two runs a side on two levels
    gave p = 0, and 4.3% of the rows of a quick session were called better at a 30% chance of the other level."""
    cat = _sim_catalog(tmp_path, 0.0)
    r = SIM.simulate(cat, 10, True, 0.001, 0.0, 100, "levels", seed=3, spike=0.3)
    assert r["better"] <= 0.005 and r["worse"] <= 0.005, r
    r = SIM.simulate(cat, 10, True, 0.001, 0.05, 10, "levels", seed=3, spike=0.1)
    assert r["better"] >= 0.95, r  # a real change of a count is still found, with more runs


def test_the_exact_test_counts_the_a_a_runs_and_stops_when_they_overlap():
    w = S.welch([100.0] * 2, [110.0] * 2, exact=True, pool_a=[100.0] * 4)
    assert abs(w["p"] - 2 / 28) < 1e-12  # C(8, 2) = 28
    assert S.welch([100.0] * 2, [110.0] * 2, exact=True, pool_a=[100.0, 110.0])["p"] == 1.0


class _ConstRunner:
    """Every run reads the same value for every metric: a switch that changes nothing."""

    def __init__(self, cat: C.Catalog):
        self.cat = cat
        self.tools: dict = {}

    def run(self, key, e, side, side_name, purpose, extra_env=None, timeout=None, profile=None):
        names = self.cat.workloads[e.workload].get("metrics", {})
        return {"ok": True, "side": side_name, "purpose": purpose, "values": {n: 1000.0 for n in names}, "dir": ""}

    def mapping(self, e, side, out, port):
        return {}


def test_median_bounds_alone_never_confirm_an_experiment(tmp_path):
    """P0-2 (KV capacity min_ratio = 1.0, decode min_ratio = 0.99) was 'confirmed' for a switch that changes
    nothing; T70 ('not slower than 1.03 times') likewise."""
    cat = C.load(CARD / "experiments.toml")
    ctx = X.Context(root=ROOT, out=tmp_path, gpu="", dry_run=False, fake_profile=None, inputs={})
    for eid, want in (("P0-2-q8b-w8", "undecided"), ("T70-speed", "within_bound")):
        sess = SS.Session(cat, ctx, SIM._Journal(tmp_path / eid), ids=[eid])
        sess.runner = _ConstRunner(cat)
        e = sess.selected[0]
        sess.speed(e)
        assert sess.analyse(e)["outcome"] == want, eid


def test_every_expected_gain_of_the_catalog_is_tested():
    """An expect rule that asks for a gain without a margin (min_ratio = 1.0 and the like) is a median comparison that
    also holds for an unchanged B; a row without a tested expect rule may only have B-only bounds (its A side cannot
    run) or 'not worse' bounds, which give 'within_bound', never 'confirmed'."""
    b_only_rows = {"P0-1-l128", "T68-l128", "T46-ctest"}
    cat = C.load(CARD / "experiments.toml")
    for e in cat.experiments:
        if e.mode != "ab" or not e.expect:
            continue
        ms = cat.workloads[e.workload].get("metrics", {})
        for r in e.expect:
            assert r.get("min_ratio", 0) != 1.0 and r.get("max_ratio", 0) != 1.0, (e.id, r)
            assert r.get("min_delta", 1) != 0 and r.get("max_delta", 1) != 0, (e.id, r)
        if any(S.tested_gain(r, ms.get(r["metric"], {}).get("better")) for r in e.expect):
            continue
        if all(S.b_only(r) for r in e.expect):
            assert e.id in b_only_rows, e.id
            continue
        for r in e.expect:
            better = ms.get(r["metric"], {}).get("better")
            # verdict = "worse": a tested side effect the row expects (T126-32x2048's TTFT); like a "not worse" bound
            # it gives "within_bound" at best, never "confirmed"
            assert S.not_worse_bound(r, better) or r.get("verdict") in ("undecided", "worse"), (e.id, r)


def test_a_sibling_row_is_never_the_big_number():
    from surogate_card.results_page import view as V

    def metric(gain):
        side = {"median": 100.0, "min": 99.0, "max": 101.0, "n": 3}
        b = {"median": 100.0 * (1 + gain), "min": 99.0 * (1 + gain), "max": 101.0 * (1 + gain), "n": 3}
        return {
            "a": side,
            "b": b,
            "gain": gain,
            "verdict": "better",
            "kind": "speed",
            "better": "higher",
            "label": "tok/s",
            "unit": "tok/s",
        }

    def x(eid):
        return {
            "id": eid,
            "domain": "train",
            "mode": "ab",
            "class": "identical",
            "primary": "tok_s",
            "a": {"env": {}},
            "b": {"env": {"V": "1"}},
            "correctness": {"status": "pass", "gate": True},
            "speed": {"metrics": {"tok_s": metric(0.02)}},
        }

    rounds = [
        {
            "confirmed": False,
            "members": ["W"],
            "groups": [
                {"experiment": "W", "role": "winner", "confirmed": False, "metric": metric(0.02)},
                {"experiment": "S", "role": "sibling", "confirmed": False, "metric": metric(0.30)},
            ],
        }
    ]
    res = {"experiments": [x("W"), x("S")], "combined": {"rounds": rounds, "final": None}}
    hv = V.hero(res)
    assert hv["source"] == "unconfirmed"
    fig = next(f for f in V.family_figures(res, hv) if f["family"] == "train")
    assert fig["big"] == V.pct(0.02) and "W" in fig["where"], fig


def test_kill_of_the_fork_dev_pid_stops_the_session(tmp_path):
    """card.md: nohup fork/dev card run ... & then kill $! must stop the session, not only a bash wrapper."""
    piddir = tmp_path / "pids"
    piddir.mkdir()
    out = tmp_path / "o"
    cat = catalog(tmp_path, {"T_SPEED": "1.08", "T_SLEEP": "60"})
    cmd = [
        "bash",
        str(ROOT / "fork/dev"),
        "card",
        "--catalog",
        str(cat),
        "run",
        "--out",
        str(out),
        "--gpu",
        "",
        "--ids",
        "fast",
        "--inputs",
        str(inputs(tmp_path)),
    ]
    env = {**os.environ, "T_PIDDIR": str(piddir)}
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    child = _wait_pid(piddir)
    session_pid = None
    try:
        lock = (out / "state.json.lock").read_text().split()
        session_pid = int(lock[1])
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=60) == 130
        time.sleep(0.3)
        assert not _alive(session_pid) and not _alive(child)
        assert "已中断（SIGTERM）" in p.stderr.read()
    finally:
        for pid in (session_pid, child):
            if pid and _alive(pid):
                os.kill(pid, signal.SIGKILL)


def test_a_rebuild_between_resumes_remeasures_the_unfinished_row(tmp_path, monkeypatch, capsys):
    out = tmp_path / "o"
    cat = catalog(tmp_path)
    inp = inputs(tmp_path)
    assert real(cat, out, "--inputs", str(inp), "--ids", "fast", "--max-new-steps", "4") == 3
    first = json.loads((out / "state.json").read_text(encoding="utf-8"))
    old = first["sessions"][0]["build"]["id"]
    assert all(r.get("build") == old for r in first["steps"].values())
    real_identity = M.build_identity

    def rebuilt(runner, env):
        b = real_identity(runner, env)
        return {**b, "git_head": "f" * 40, "id": "newbuild0000"}

    monkeypatch.setattr(M, "build_identity", rebuilt)
    capsys.readouterr()
    assert real(cat, out, "--inputs", str(inp), "--ids", "fast") == 0
    assert "另一个构建" in capsys.readouterr().err
    st = json.loads((out / "state.json").read_text(encoding="utf-8"))
    row = {k: r for k, r in st["steps"].items() if r.get("experiment") == "fast"}
    # the A/A runs of the old build stay under their key (finished rows of that build keep their floor)
    kept = {k for k, r in row.items() if k.startswith("noise:") and "@" not in k and r["build"] == old}
    assert any("@newbuild0000" in k for k in row)
    assert all(r["build"] == "newbuild0000" for k, r in row.items() if k not in kept), {
        k: r.get("build") for k, r in row.items()
    }
    res = results(out)
    assert [s["build"]["id"] for s in res["sessions"]] == [old, "newbuild0000"]
    assert "ffffffffffff" in exp(res, "fast")["build_text"]
    assert "ffffffffffff" in (out / "index.html").read_text(encoding="utf-8")


def test_a_full_disk_at_the_start_of_a_resume_is_exit_3_and_not_done(tmp_path, monkeypatch, capsys):
    from surogate_card import journal as J

    out = tmp_path / "o"
    cat = catalog(tmp_path)
    inp = inputs(tmp_path)
    assert real(cat, out, "--inputs", str(inp), "--ids", "same") == 0

    def full(self):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(J.Journal, "save", full)
    assert real(cat, out, "--inputs", str(inp), "--ids", "same") == 3
    res = results(out)
    assert res["state"] == "disk_full" and len(res["sessions"]) == 1
    assert "磁盘空间不够" in capsys.readouterr().err


def test_a_full_disk_never_cuts_best_env(tmp_path, monkeypatch):
    import builtins
    import io

    out = tmp_path / "o"
    cat = catalog(tmp_path)
    inp = inputs(tmp_path)
    assert real(cat, out, "--inputs", str(inp)) == 0
    before = (out / "best.env").read_text(encoding="utf-8")
    assert "export T_SPEED=1.08" in before
    real_open = builtins.open

    class Full(io.StringIO):
        def __init__(self, fh):
            super().__init__()
            self.fh = fh

        def write(self, text):
            self.fh.write(text[:10])
            self.fh.flush()
            raise OSError(28, "No space left on device")

        def __exit__(self, *a):
            self.fh.close()
            return False

    def opener(file, mode="r", *a, **kw):
        fh = real_open(file, mode, *a, **kw)
        if "w" in mode and Path(str(file)).name.startswith("best.env"):
            return Full(fh)
        return fh

    monkeypatch.setattr(builtins, "open", opener)
    monkeypatch.setattr(io, "open", opener)
    assert cli.main(["--root", str(ROOT), "report", "--out", str(out)]) == 3
    monkeypatch.undo()
    assert (out / "best.env").read_text(encoding="utf-8") == before


def test_braces_in_the_output_path_are_kept_as_typed(tmp_path):
    out = tmp_path / "we'ir\"d $HOME %s {x} {root}"
    assert real(catalog(tmp_path), out, "--inputs", str(inputs(tmp_path)), "--ids", "same") == 0
    c = exp(results(out), "same")["correctness"]
    assert c["gate"], c
    assert X.substitute("{work}/a", {"work": "/o/{x}"}) == "/o/{x}/a"
    assert X.substitute("{v}/b", {"v": "{root}/c", "root": "/r{y}"}) == "/r{y}/c/b"


def test_an_empty_state_json_falls_back_to_its_backup(tmp_path, capsys):
    out = tmp_path / "o"
    cat = catalog(tmp_path)
    inp = inputs(tmp_path)
    assert real(cat, out, "--inputs", str(inp), "--ids", "same") == 0
    assert (out / "state.json.bak").exists()
    (out / "state.json").write_text("", encoding="utf-8")  # a power cut after the rename, before the data
    capsys.readouterr()
    assert cli.main(["--root", str(ROOT), "report", "--out", str(out)]) == 0
    assert "改用备份" in capsys.readouterr().err
    assert real(cat, out, "--inputs", str(inp), "--ids", "same") == 0
    assert list(out.glob("state.json.broken-*")), "the unreadable file is kept"
    json.loads((out / "state.json").read_text(encoding="utf-8"))
    # neither file readable: a clear message, exit 4, nothing overwritten
    (out / "state.json").write_text("{", encoding="utf-8")
    (out / "state.json.bak").write_text("", encoding="utf-8")
    capsys.readouterr()
    assert real(cat, out, "--inputs", str(inp), "--ids", "same") == 4
    assert "读不出来" in capsys.readouterr().err
    assert (out / "state.json").read_text(encoding="utf-8") == "{"


def test_the_journal_is_written_durably(tmp_path, monkeypatch):
    from surogate_card import journal as J

    synced = []
    real_fsync = os.fsync
    monkeypatch.setattr(J.os, "fsync", lambda fd: (synced.append(fd), real_fsync(fd)))
    J.write_json(tmp_path / "x.json", {"a": 1})
    assert len(synced) >= 2  # the file and its directory


def test_the_first_set_up_can_be_followed_in_one_shell():
    readme = (ROOT / "fork/README.md").read_text(encoding="utf-8")
    section = readme.split("### 全新 Ubuntu 主机（RTX 5090）", 1)[1].split("\n## ", 1)[0]
    assert "git clone https://github.com/CatMeow-233/surogate" in section
    assert '. "$HOME/.cargo/env"' in section and "$HOME/.local/bin" in section
    assert "/usr/local/cuda/bin" in section
    assert section.index("git clone") < section.index("uv venv")


# -- review CARD-r3 ------------------------------------------------------------------------------------------------
def _sim_session(rows: int, k: int, runner, min_noise=None):
    import tempfile
    import tomllib

    defaults = tomllib.loads(Path(SIM.REPO_CATALOG).read_text(encoding="utf-8")).get("defaults", {})
    d = Path(tempfile.mkdtemp())
    p = d / "s.toml"
    p.write_text(SIM.catalog_text(rows, defaults, min_noise), encoding="utf-8")
    cat = SIM.all_on_catalog(C.load(p), k)
    ctx = X.Context(root=SIM.HERE, out=d, gpu="", dry_run=False, fake_profile=None, inputs={})
    s = SS.Session(cat, ctx, SIM._Journal(d / "j"), quick=True)
    s.runner = runner
    return s


def test_a_series_with_a_crashed_run_after_the_first_look_is_never_a_gain():
    """B 5% faster with 1% noise; the first B run of the second look crashes. Before the fix about one trial in ten
    judged the remaining 3 A and 2 B runs better, and the page headlined the crashed configuration as faster."""
    import random

    from surogate_card.results_page import view as V

    rnd = random.Random(5)

    class Crash(SIM._Runner):
        def run(self, key, e, side, side_name, purpose, extra_env=None, timeout=None, profile=None):
            self.calls += 1
            if purpose == "speed" and key == f"speed:{e.id}:5:B":
                return {
                    "ok": False,
                    "side": side_name,
                    "purpose": purpose,
                    "error": "B crashed",
                    "values": {},
                    "dir": "",
                }
            v = 1000.0 * (1.05 if side_name == "B" else 1.0) * (1 + 0.01 * rnd.gauss(0, 1))
            return {"ok": True, "side": side_name, "purpose": purpose, "values": {"m": v}, "dir": ""}

    crashed = 0
    for _ in range(120):
        s = _sim_session(10, 2, Crash(None))
        e = s.selected[0]
        s.speed(e)
        an = s.analyse(e)
        if not an["failed_runs"]:
            continue
        crashed += 1
        m = an["metrics"]["m"]
        assert m["verdict"] == "undecided" and "速度运行失败" in m["why"], m["why"]
    assert crashed >= 30  # the second look was reached often enough to test it
    # a results.json of the old code (a crashed series judged better) is not headlined either
    better = {
        "verdict": "better",
        "gain": 0.06,
        "better": "higher",
        "kind": "speed",
        "label": "m",
        "unit": "",
        "a": {"n": 3, "median": 1000.0, "min": 990.0, "max": 1010.0},
        "b": {"n": 2, "median": 1060.0, "min": 1050.0, "max": 1070.0},
    }
    x = {
        "id": "ALL-r0",
        "mode": "ab",
        "class": "identical",
        "primary": "m",
        "all_on": True,
        "model": "m0",
        "speed": {"metrics": {"m": better}, "runs": 6, "failed_runs": 1, "errors": ["B crashed"]},
        "correctness": {"status": "pass", "gate": True, "identical": True},
        "switches": [{"name": "SIM_0"}],
    }
    res = {"experiments": [x], "repeats": 2, "quick": True}
    assert V.is_all_on(x)
    ao = V.all_on(res)
    row = ao["rows"][0]
    assert row["state"] != "better" and "速度运行失败" in row["note"] and not row["drawable"]
    head = V.all_on_headline(res, ao)
    assert "快" not in head.split("：", 1)[1].split("；")[0] and "不更好" in head
    assert all(f["state"] != "gain" for f in V.all_on_figures(res, ao))
    assert not V._faster(x)


def test_a_count_row_is_not_bisected_when_no_half_can_reach_its_level():
    """The KV row: switch 0 lowers the count by exactly 5% on every run. In a session of 20 rows the row is worse,
    but the exact test of a half can never reach the level of a half's last look: before the fix the bisection spent
    18 runs and named nothing. In the quick session of 10 rows the last look of a half (most of the row's level,
    stats.look_level) is reached at 6 runs a side, and the bisection names switch 0."""

    def draw(eid, b, env=None):
        return 1000.0 * (0.95 if b and any(n.endswith("_0") for n in (env or {})) else 1.0)

    s = _sim_session(10, 2, SIM._Runner(draw), min_noise=0.0)
    e = s.selected[0]
    s.correctness(e)
    s.speed(e)
    res = B.bisect(s, e, run=True)
    assert res["culprits"] == [e.profile_vars[0].name] and not res.get("undecidable"), res
    s = _sim_session(20, 2, SIM._Runner(draw), min_noise=0.0)
    e = s.selected[0]
    s.correctness(e)
    s.speed(e)
    assert s.analyse(e)["metrics"]["m"]["verdict"] == "worse"
    n0 = s.runner.calls
    res = B.bisect(s, e, run=True)
    assert s.runner.calls == n0, "no runs for a bisection that cannot decide"
    assert res["state"] == "done" and not res["culprits"] and not res["unexplained"]
    assert "判不出" in res["undecidable"]
    from surogate_card.results_page import view as V

    bv = V.bisect_view({"id": e.id, "switches": [{"name": v.name} for v in e.profile_vars], "bisect": res})
    assert "判不出" in bv["next"] and "二分没有找到原因" not in bv["next"]
    # the row itself: a count whose exact test cannot reach alpha even at the end of the plan gets no further runs
    v = S.verdict([1000.0] * 2, [950.0] * 2, "higher", 0.0, alpha=1e-4, exact=True, n_max=6)
    assert v["verdict"] == "undecided" and v.get("unreachable") and not S.wants_more(v, 2, 6)
    v = S.verdict([1000.0] * 2, [950.0] * 2, "higher", 0.0, alpha=0.003, exact=True, n_max=6)
    assert not v.get("unreachable") and S.wants_more(v, 2, 6)


def test_a_bisection_never_explains_a_row_of_another_build(tmp_path, monkeypatch):
    """The cpu_training row fails on the old build (the planted crash of T14); the session stops before its
    bisection; the owner fixes the crash and rebuilds. The resume must re-measure the row on the new build before it
    bisects, never report a culprit or an interaction from the new build against the old failure."""
    out = tmp_path / "o"

    def quick(*extra):
        return cli.main(
            [
                "--root",
                str(ROOT),
                "run",
                "--quick",
                "--dry-run",
                "--out",
                str(out),
                "--gpu",
                "",
                "--ids",
                "ALL-cpu-8b",
                *extra,
            ]
        )

    assert quick("--max-new-steps", "3") == 3
    st = json.loads((out / "state.json").read_text(encoding="utf-8"))["steps"]
    assert not any("bisect-" in k for k in st) and not st["capture:ALL-cpu-8b:B"]["ok"]
    old = st["capture:ALL-cpu-8b:A"]["build"]
    fake = tmp_path / "fake.toml"
    text = (CARD / "fake/profile.toml").read_text(encoding="utf-8")
    crash = 'match = { SUROGATE_FORK_HOST_GRAD_ACCUM = "1" }\nfail = "run"'
    assert crash in text
    fake.write_text(text.replace(crash, crash.replace('"1"', '"fixed"')), encoding="utf-8")
    real_identity = M.build_identity
    monkeypatch.setattr(
        M,
        "build_identity",
        lambda runner, env: {**real_identity(runner, env), "git_head": "f" * 40, "id": "newbuild0000"},
    )
    assert quick("--fake-profile", str(fake)) == 0
    res = results(out)
    b = next(x for x in res["bisections"] if x["row"] == "ALL-cpu-8b")
    x = exp(res, "ALL-cpu-8b")
    assert x["build"] == "newbuild0000" and b["build"] == "newbuild0000" and b["build"] != old
    assert b["kind"] != "correctness" and not b["culprits"] and not b["dropped"] and not b["pairs"]
    st = json.loads((out / "state.json").read_text(encoding="utf-8"))["steps"]
    assert all(r["build"] == "newbuild0000" for k, r in st.items() if "ALL-cpu-8b" in k), {
        k: r["build"] for k, r in st.items() if "ALL-cpu-8b" in k
    }
    text = re.sub(r"<[^>]+>", "", (out / "index.html").read_text(encoding="utf-8"))
    assert "相互作用涉及两个以上的开关" not in text and "不含 T123" not in text


def test_a_shared_check_of_another_build_is_run_again_for_a_row_of_this_build(tmp_path, monkeypatch):
    extra = "".join(
        f"""
[[experiment]]
id = "{i}"
topic = "Y{n}"
title = "a row with a shared check"
source = "test"
workload = "cmd"
model = "art"
b = {{ env = {{ T_NOTHING = "1" }} }}
primary = "tok_s"
priority = 1
checks = [{{ name = "shared", cmd = ["{{tool.py}}", "-c", "print(1)"] }}]
"""
        for n, i in ((3, "c1"), (4, "c2"))
    )
    out = tmp_path / "o"
    cat = catalog(tmp_path, extra=extra)
    inp = inputs(tmp_path)
    assert real(cat, out, "--inputs", str(inp), "--ids", "c1") == 0
    old = json.loads((out / "state.json").read_text(encoding="utf-8"))["sessions"][0]["build"]["id"]
    real_identity = M.build_identity
    monkeypatch.setattr(
        M,
        "build_identity",
        lambda runner, env: {**real_identity(runner, env), "git_head": "f" * 40, "id": "newbuild0000"},
    )
    assert real(cat, out, "--inputs", str(inp), "--ids", "c2") == 0
    st = json.loads((out / "state.json").read_text(encoding="utf-8"))["steps"]
    checks = {k: r["build"] for k, r in st.items() if k.startswith("check:shared:")}
    assert sorted(checks.values()) == sorted([old, "newbuild0000"]), checks
    assert any(k.endswith("@newbuild0000") for k in checks)
    res = results(out)
    assert exp(res, "c2")["checks"]["shared"]["build"] == "newbuild0000"
    # the finished row of the old build keeps its own check and is not measured again
    before = set(st)
    assert real(cat, out, "--inputs", str(inp), "--ids", "c1") == 0
    assert set(json.loads((out / "state.json").read_text(encoding="utf-8"))["steps"]) == before
    assert exp(results(out), "c1")["checks"]["shared"]["build"] == old


def test_the_input_commands_can_be_followed_after_the_first_set_up():
    text = (ROOT / "fork/docs/card.md").read_text(encoding="utf-8")
    table = text.split("### 输入从哪里来", 1)[1].split("\n## ", 1)[0]
    fenced = re.findall(r"```[a-z]*\n(.*?)```", table, re.S)
    lines = [x for block in fenced for x in block.splitlines() if "hf download" in x]
    cmds = re.findall(r"`([^`]*\bhf download[^`]*)`", re.sub(r"```.*?```", "", table, flags=re.S)) + lines
    assert cmds and all(c.startswith(".venv/bin/hf ") for c in cmds), cmds
    readme = (ROOT / "fork/README.md").read_text(encoding="utf-8")
    section = readme.split("### 全新 Ubuntu 主机（RTX 5090）", 1)[1].split("\n## ", 1)[0]
    if "/models" in table:
        for t in (table, section):
            assert 'sudo mkdir -p /models && sudo chown "$USER" /models' in t


# -- failures inside a bisection, a lost card, hanging runs ---------------------------------------------------
def _two_switch_session(tmp_path, run, **kw):
    """A quick session over a simulated two-switch all-on row ALL-r0 whose runs come from run(key, e, side_name, env)."""
    defaults = {"quick_repeats": 2, "looks": 3, "family_alpha": 0.10, "min_noise": 0.01, "bisect_share": 0.2}
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "sim.toml"
    path.write_text(SIM.catalog_text(10, defaults), encoding="utf-8")
    cat = SIM.all_on_catalog(C.load(path), 2)

    class Rn(SIM._Runner):
        def run(self, key, e, side, side_name, purpose, extra_env=None, timeout=None, profile=None):
            self.calls += 1
            r = run(key, e, side_name, dict(side.env) if side is not None else {})
            return {"side": side_name, "purpose": purpose, "dir": "", **r}

    ctx = X.Context(root=SIM.HERE, out=tmp_path, gpu="", dry_run=False, fake_profile=None, inputs={})
    j = kw.pop("journal", None) or SIM._Journal(tmp_path / "j")
    s = SS.Session(cat, ctx, j, quick=True, ids=["ALL-r0"], **kw)
    s.runner = Rn(None)
    return s


def _bisect_text(s, b) -> str:
    from surogate_card.results_page import view as V

    e = s.selected[0]
    row = {"id": e.id, "switches": [{"name": v.name, "topic": v.topic, "value": v.value} for v in e.profile_vars]}
    return V.bisect_view({**row, "bisect": b, "state": ""})["next"]


def test_a_failed_default_run_of_a_bisection_node_names_no_culprit(tmp_path):
    """A 2-switch row without effect, 0.5 % noise; the default (A) side of the node {switch 0} fails at its first speed
    run. Its A is the row's default: the failure says nothing about the switch. A transient failure is run once more
    and the node is judged normally; a lasting one leaves the node open (no culprit) and the page names the default's
    failure and --retry-failed. Before, the node was "bad" and switch 0 was named the cause."""
    import random

    for lasting in (False, True):
        rnd = random.Random(1)
        seen = []

        def run(key, e, side, env, lasting=lasting, rnd=rnd, seen=seen):
            if e.id.startswith("bisect-") and key.endswith(":0:A") and list(e.b.env) == ["SIM_r0_0"]:
                seen.append(key)
                if lasting or len(seen) == 1:
                    return {"ok": False, "values": {}, "error": "transient: server did not start"}
            return {"ok": True, "values": {"m": 1000 * (1 + 0.005 * rnd.gauss(0, 1))}}

        s = _two_switch_session(tmp_path / str(lasting), run)
        e = s.selected[0]
        s.correctness(e)
        s.speed(e)
        assert s.analyse(e)["metrics"]["m"]["verdict"] == "undecided"
        b = B.bisect(s, e, run=True)
        assert b["culprits"] == [], b
        assert len(seen) == 2  # the failed default ran once more
        text = _bisect_text(s, b)
        assert "让这一行变差" not in text and "单独测出变差" not in text, text
        if lasting:
            assert b["state"] == "running" and b["baseline_failed"] == 1, b
            assert "默认设置（A 侧）运行失败" in text and "--retry-failed" in text, text
        else:
            assert b["state"] == "done" and not b["baseline_failed"], b
            assert all(not st["bad"] for st in b["steps"]), b["steps"]


def test_a_crash_of_a_node_is_named_a_crash_and_not_a_slowdown(tmp_path):
    """The B side of the node {switch 0} fails (a plain error, the card fine): switch 0 is named, as a switch that
    failed when on alone, never as measured slower."""
    import random

    rnd = random.Random(2)

    def run(key, e, side, env):
        # a lasting failure: the retry of the failed run (retry:<node>:B) fails as well
        if (
            e.id.startswith("bisect-")
            and side == "B"
            and key.startswith(("speed:", "retry:"))
            and list(env) == ["SIM_r0_0"]
        ):
            return {"ok": False, "values": {}, "error": "AssertionError: bad plan"}
        slow = 1.03 if side == "B" and "SIM_r0_0" in env else 1.0
        return {"ok": True, "values": {"m": 1000 / slow * (1 + 0.005 * rnd.gauss(0, 1))}}

    s = _two_switch_session(tmp_path, run)
    e = s.selected[0]
    s.correctness(e)
    s.speed(e)
    b = B.bisect(s, e, run=True)
    assert b["culprits"] == ["SIM_r0_0"] and b["culprit_reasons"] == {"SIM_r0_0": "crash"}, b
    text = _bisect_text(s, b)
    assert "单独打开时运行失败的是" in text and "SIM_r0_0" in text, text
    assert "单独测出变差" not in text and "让这一行变差" not in text, text


def test_a_lost_card_stops_the_session_and_a_plain_resume_measures_again(tmp_path):
    """The card is lost halfway through the night (driver error on every run). Either nvidia-smi stops answering, or
    it still answers and only the runs fail: the session stops as card_lost (exit code 3), records none of the failed
    steps, and a plain resume after the "reboot" gives the result of a session that never lost the card. Before, every
    switch of the bisections was named the cause and the session ended done."""
    import random

    def draw_for(seed):
        rnd = random.Random(seed)
        values = {}

        def draw(key, e, side, env):
            if key not in values:  # one value per step, whichever session asks first
                slow = 1.06 if side == "B" and "SIM_r0_1" in env else 1.0
                values[key] = 1000 / slow * (1 + 0.005 * rnd.gauss(0, 1))
            return values[key]

        return draw

    def session(tmp, draw, lost, smi_answers, journal=None):
        def run(key, e, side, env):
            if lost["now"]:
                return {
                    "ok": False,
                    "values": {},
                    "error": "RuntimeError: CUDA error: unknown error (cudaErrorUnknown)",
                }
            lost["runs"] += 1
            if lost["runs"] == lost["at"]:
                lost["now"] = True
            return {"ok": True, "values": {"m": draw(key, e, side, env)}}

        s = _two_switch_session(tmp, run, journal=journal)
        s.machine = lambda: None
        s.card = "GPU-1"
        if smi_answers:
            s.runner.card_uuid = lambda env: (0, "GPU-1\n")
        else:
            s.runner.card_uuid = lambda env: (
                (15, "Unable to determine the device handle for GPU0000:01:00.0: Unknown Error")
                if lost["now"]
                else (0, "GPU-1\n")
            )
        return s

    clean_state = {"now": False, "runs": 0, "at": -1}
    clean = session(tmp_path / "clean", draw_for(5), clean_state, True)
    assert clean.run() == "done"
    want = B.bisect(clean, clean.selected[0], run=False)
    assert want["culprits"] == ["SIM_r0_1"], want
    for smi_answers in (False, True):
        tmp = tmp_path / str(smi_answers)
        lost = {"now": False, "runs": 0, "at": clean_state["runs"] - 6}  # inside the bisection
        draw = draw_for(5)
        s = session(tmp, draw, lost, smi_answers)
        assert s.run() == "card_lost"
        assert not any(not r.get("ok", True) for r in s.j.steps.values()), "a failure of the lost card was recorded"
        assert s.j.data["void"] and "card" in s.skipped
        lost["now"] = False  # rebooted
        r = session(tmp, draw, lost, smi_answers, journal=s.j)
        assert r.run() == "done"
        got = B.bisect(r, r.selected[0], run=False)
        assert got["culprits"] == want["culprits"] and got["state"] == "done", got


def test_a_hanging_run_times_out_after_a_few_normal_runs(tmp_path, monkeypatch):
    """A run that hangs is stopped after TIMEOUT_FACTOR times the median wall time of the experiment's finished runs
    of the same kind (at least TIMEOUT_MIN_S, here lowered to 1 s), not after the catalog's run_timeout_s (120 s here,
    7200 s in experiments.toml), and never far past the time budget."""
    monkeypatch.setattr(SS, "TIMEOUT_MIN_S", 1.0)
    cat = catalog(tmp_path, {"T_SLEEP": "60", "T_PIDDIR": str(tmp_path)})
    out = tmp_path / "o"
    t0 = time.monotonic()
    real(cat, out, "--inputs", str(inputs(tmp_path)), "--ids", "fast")
    assert time.monotonic() - t0 < 40
    f = exp(results(out), "fast")["correctness"]
    assert f["status"] == "fail" and "超时" in f["why"], f
    # the rule itself
    s = SS.Session(
        C.load(cat),
        X.Context(root=ROOT, out=tmp_path, gpu="", dry_run=False, fake_profile=None, inputs={}),
        SIM._Journal(tmp_path / "j"),
        budget_s=None,
    )
    e = s.cat.experiment("fast")
    monkeypatch.setattr(SS, "TIMEOUT_MIN_S", 900.0)
    assert s.run_timeout(e, "speed") == 120.0  # nothing finished yet: the catalog's
    for i, w in enumerate((10.0, 20.0, 30.0)):
        s.j.steps[f"speed:fast:{i}:A"] = {"ok": True, "experiment": "fast", "purpose": "speed", "wall_s": w}
    s.cat.defaults["run_timeout_s"] = 7200
    assert s.run_timeout(e, "speed") == 900.0  # 3 x 20 s, at least 15 minutes
    for i in range(3, 9):
        s.j.steps[f"speed:fast:{i}:A"] = {"ok": True, "experiment": "fast", "purpose": "speed", "wall_s": 600.0}
    assert s.run_timeout(e, "speed") == 1800.0
    assert s.run_timeout(e, "capture") == 3600.0  # no capture finished: 6 x the other runs' median
    s.budget_s = 100.0
    assert s.run_timeout(e, "speed") <= 100.0 + SS.TIMEOUT_GRACE_S


def test_a_series_stopped_before_its_planned_look_is_not_concluded(tmp_path):
    """A row or a bisection node stopped between looks, or inside a round, by the budget or an interrupt, while more
    runs could still decide it (wants_more), is not finished: the row's bisection waits and the node stays open, so the
    page lists the bisection as unfinished instead of concluding from a look of two runs a side (which only screens).
    Before, any series with 2 x repeats runs counted as complete."""
    import random

    for stop in (4, 5):  # speed steps done: between the first and second look, inside the second round
        for seed in range(60):
            rnd = random.Random(seed)

            def run(key, e, side, env, rnd=rnd):
                slow = 1.04 if side == "B" and "SIM_r0_0" in env else 1.0
                return {"ok": True, "values": {"m": 1000 / slow * (1 + 0.01 * rnd.gauss(0, 1))}}

            s = _two_switch_session(tmp_path / f"{stop}-{seed}", run, max_new_steps=2 + stop)
            e = s.selected[0]
            s.correctness(e)
            try:
                s.speed(e)
            except SS.Interrupted:
                pass
            an = s.analyse(e)
            pm = an["metrics"]["m"]
            if an["runs"] == 4 and S.wants_more(pm, 2, s.plan()[-1]):
                break
        else:
            raise AssertionError("no seed wants a second look")
        assert an["partial_runs"] == stop - 4
        assert not s.series_done(e, an)
        assert B.trigger(s, e)[0] == "waiting"
    # a node: the row measured to its end, the node {switch 0} stopped after its first look
    for seed in range(200):
        rnd = random.Random(seed)

        def run(key, e, side, env, rnd=rnd):
            slow = 1.04 if side == "B" and "SIM_r0_0" in env else 1.0
            return {"ok": True, "values": {"m": 1000 / slow * (1 + 0.01 * rnd.gauss(0, 1))}}

        s = _two_switch_session(tmp_path / f"node-{seed}", run)
        e = s.selected[0]
        s.correctness(e)
        s.speed(e)
        if B.trigger(s, e)[0] != "speed":
            continue
        s.max_new_steps = s.new_steps + 1 + 4  # the node's capture and its first look
        try:
            B.bisect(s, e, run=True)
        except SS.Interrupted:
            pass
        n = B.node(e, e.profile_vars[:1])
        an = s.analyse(n)
        if an["runs"] == 4 and S.wants_more(an["metrics"]["m"], 2, s.plan()[-1]):
            break
    else:
        raise AssertionError("no seed stops a node that wants a second look")
    b = B.bisect(s, e, run=False)
    assert b["state"] == "running" and b["steps"][0]["state"] == "pending", b
    assert not b["culprits"] and not b["unexplained"], b
    assert "还没有做完" in _bisect_text(s, b)


def test_the_page_bounds_a_false_culprit_only_for_nodes_tested_at_the_share():
    """Nodes of a row judged worse use at least the row's own level (Session.bisect_alpha): they share that row's
    budget for a false "worse". So the 1 % bound of a false culprit holds only for the nodes tested at the share, and
    only the combined 5 % holds for any session; the page must say so, as card.md does."""
    from surogate_card.results_page import sections as SE

    text = SE._rate_text({"family_alpha": 0.10, "bisect_share": 0.2})
    assert "点错原因（误判一半更差）的概率不超过 1%" not in text, text
    assert "只用这份 α 检验的那一半误判为更差（点错原因）的概率不超过 1%" in text, text
    assert "共用这一行的那一份" in text and "不超过 5%" in text, text


def test_the_last_deciding_look_gets_most_of_the_level_and_finds_more(tmp_path):
    """The deciding looks of a row share its level unevenly (stats.LOOK_WEIGHTS): their sum is still looks * alpha,
    and the last look gets the most. Through the real Session (ten quick rows, 1 % noise, a true +2 % gain): an even
    split found about 31 % of such rows, the 0.2 / 0.8 split about 39 % (here 300 sessions, 3000 rows: the standard
    error is under 1 point); without effect the false rates stay within their bounds."""
    plan = S.plan(2, 3)
    a = 0.004
    levels = [S.look_level(a, plan, n) for n in (4, 6)]
    assert abs(sum(levels) - 2 * a) < 1e-15 and levels[1] > 3 * levels[0]
    assert S.look_level(a, plan, 2) == levels[0] and S.look_level(a, plan, 5) == levels[0]  # screen, between looks
    for m in range(1, 7):
        w = S.look_weights(m)
        assert len(w) == m and abs(sum(w) - 1) < 1e-12 and list(w) == sorted(w)
    full = S.plan(3, 4)  # 3, 5, 7, 9: three deciding looks
    assert [round(S.look_level(1.0, full, n) / 3, 12) for n in (5, 7, 9)] == [0.1, 0.2, 0.7]
    defaults = {"quick_repeats": 2, "looks": 3, "family_alpha": 0.10, "min_noise": 0.01}
    path = tmp_path / "sim.toml"
    path.write_text(SIM.catalog_text(10, defaults), encoding="utf-8")
    cat = C.load(path)
    r = SIM.simulate(cat, 10, True, 0.01, 0.02, 300, "normal", seed=7)
    assert r["better"] >= 0.35, r
    r = SIM.simulate(cat, 10, True, 0.01, 0.0, 300, "normal", seed=7)
    assert r["better"] <= 0.004 and r["worse"] <= 0.004, r


def test_a_hanging_default_costs_one_short_timeout_and_no_repeat(tmp_path, monkeypatch):
    """The first run of a row has no finished run of its kind. Before, its timeout was the catalog's run_timeout_s
    (7200 s) and a default (A) that timed out ran once more with the same timeout, then A2 and B ran as well: about
    4 h for one hanging default step, 8 h for a training row. Now the first run's timeout is FIRST_FACTOR times the
    other kind's finished runs, or times est_s; a timed-out default is not repeated (the card check follows at once),
    and after a failed A capture neither A2 nor B runs."""
    cat_path = catalog(tmp_path)
    s = SS.Session(
        C.load(cat_path),
        X.Context(root=ROOT, out=tmp_path, gpu="", dry_run=False, fake_profile=None, inputs={}),
        SIM._Journal(tmp_path / "j"),
    )
    s.cat.defaults["run_timeout_s"] = 7200
    e = replace_est(s.cat.experiment("fast"), 200)
    assert s.run_timeout(e, "capture") == 1200.0  # 6 x est_s, not 7200
    s.j.steps["capture:fast:A"] = {"ok": True, "experiment": "fast", "purpose": "capture", "wall_s": 300.0}
    assert s.run_timeout(e, "speed") == 1800.0  # 6 x the captures' median
    assert s.run_timeout(e, "capture") == 900.0  # 3 x 300 s
    # a timed-out default is not run again; A2 and B do not run after a failed A capture
    calls = []

    def run(key, e, side, env):
        calls.append(key)
        if key == "capture:ALL-r0:A":
            return {"ok": False, "values": {}, "timed_out": True, "error": "退出码 -9（超时，20 分钟）"}
        return {"ok": True, "values": {"m": 1000.0}}

    s = _two_switch_session(tmp_path / "q", run)
    row = s.selected[0]
    s.correctness(row)
    assert calls == ["capture:ALL-r0:A"], calls
    c = s.correct(row)
    assert c["status"] == "fail" and c["why"].startswith("A 侧运行失败"), c
    assert B.trigger(s, row)[0] == "baseline"


def replace_est(e, est):
    from dataclasses import replace

    return replace(e, est_s=est)


def test_a_timed_out_default_speed_run_goes_straight_to_the_card_check(tmp_path):
    """A speed run of the default hangs (timed out). It is not repeated before the card check (a hang costs its whole
    timeout); the check runs the latest default that worked, here the row's own capture of A. That check works, so the
    hang was transient: the step runs once more and the row is measured. Before, the row was dropped for the night
    (recorded as a failed default, no B, no bisection) although the same default had just run fine on this card. A
    hang that lasts is recorded after that one repeat, and the page then says the check passed and names
    --retry-failed instead of telling the owner to fix the default."""
    for lasting in (False, True):
        calls = []

        def run(key, e, side, env, calls=calls, lasting=lasting):
            calls.append(key)
            if key == "speed:ALL-r0:0:A" and (lasting or calls.count(key) == 1):
                return {"ok": False, "values": {}, "timed_out": True, "error": "退出码 -9（超时，15 分钟）"}
            return {"ok": True, "values": {"m": 1000.0 * (1 + 0.003 * (len(calls) % 3))}}

        s = _two_switch_session(tmp_path / str(lasting), run)
        s.runner.card_uuid = lambda env: None
        row = s.selected[0]
        s.correctness(row)
        s.speed(row)
        assert [k for k in calls if k.startswith("health:")] == ["health:ALL-r0:0"], calls  # one card check
        first = calls.index("speed:ALL-r0:0:A")
        assert calls[first + 1] == "health:ALL-r0:0" and calls[first + 2] == "speed:ALL-r0:0:A", calls
        assert calls.count("speed:ALL-r0:0:A") == 2, calls  # once more after the check, never a third time
        st = s.j.steps["speed:ALL-r0:0:A"]
        if not lasting:
            assert st["ok"] and "超时" in st["retried"], st
            assert any(k.startswith("speed:ALL-r0:") and k.endswith(":B") for k in calls), calls  # the row goes on
            continue
        assert not st["ok"] and st["card_ok_after"] == "health:ALL-r0:0", st
        b = B.bisect(s, row, run=False)
        assert b["kind"] == "baseline" and b["card_ok_after"], b
        text = _bisect_text(s, b)
        assert "--retry-failed" in text and "先让默认配置" not in text, text


def test_a_server_that_hangs_at_start_up_is_a_timed_out_run_bounded_like_the_others(tmp_path):
    """A server that never answers its health check but stays alive: before, its run waited the catalog's
    ready_timeout_s (20 min) whatever the budget, was not a timeout (so the default ran once more, another 20 min, and
    a B side got no card check). Now the start-up wait is TIMEOUT_FACTOR times the row's measured start-up time (at
    least TIMEOUT_MIN_S, the catalog's value before any start), capped by the budget, and a live server at that time is
    a timed-out run."""
    defaults = {"quick_repeats": 2, "looks": 3, "family_alpha": 0.10, "min_noise": 0.01}
    path = tmp_path / "sim.toml"
    text = SIM.catalog_text(2, defaults).replace("[defaults]\n", "[defaults]\nready_timeout_s = 1200\n", 1)
    path.write_text(text, encoding="utf-8")
    cat = C.load(path)
    ctx = X.Context(root=SIM.HERE, out=tmp_path, gpu="", dry_run=False, fake_profile=None, inputs={})
    s = SS.Session(cat, ctx, SIM._Journal(tmp_path / "j"), ids=["r0"])
    e = s.selected[0]
    assert s.ready_timeout(e) == 1200  # no server of the row started yet: the catalog's
    s.j.steps["capture:r0:A"] = {"experiment": "r0", "ok": True, "ready": True, "ready_s": 40.0, "purpose": "capture"}
    s.j.steps["capture:r0:B"] = {"experiment": "r0", "ok": True, "ready": True, "ready_s": 600.0, "purpose": "capture"}
    s.j.steps["speed:r0:0:A"] = {"experiment": "r0", "ok": True, "ready": True, "ready_s": 300.0, "purpose": "speed"}
    assert s.ready_timeout(e) == 900  # 3 x 300 s
    s.j.steps["speed:r0:0:A"]["ready_s"] = 60.0
    assert s.ready_timeout(e) == SS.TIMEOUT_MIN_S  # 3 x 60 s, at least the minimum
    s.budget_s, s.t0 = 100.0, time.monotonic()
    assert s.ready_timeout(e) <= 100 + SS.TIMEOUT_GRACE_S and s.ready_timeout(e, capped=False) == SS.TIMEOUT_MIN_S

    # the runner: a live server at the start-up timeout is a timed-out run, and the budget cut is a budget stop
    srv = tmp_path / "hang.py"
    srv.write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
    w = {"kind": "serve", "server": [sys.executable, str(srv)], "ready": "http://127.0.0.1:{port}/health", "client": []}
    r = X.Runner(ctx, cat)
    r.ready_timeout_for = lambda x: 0.5
    rec = {"side": "A", "purpose": "speed"}
    (tmp_path / "w").mkdir()
    r._serve(rec, w, e, e.a, {"port": "1"}, os.environ.copy(), tmp_path / "w", "speed", 60.0)
    assert rec["ok"] is False and rec["timed_out"] and rec["ready_timed_out"] and rec["ready_timeout_s"] == 0.5, rec
    assert SS.timed_out(rec) and "服务没有就绪" in rec["error"] and "超时" in rec["error"], rec
    assert s.budget_cut(e, {**rec, "ready_timeout_s": 0.5})  # shorter than the uncapped start-up timeout


def test_a_full_other_file_system_never_reads_as_a_lost_card(tmp_path):
    """Another file system fills up halfway through: every run fails with ENOSPC while --out has room. Each step stops
    the session once (exit code 3, unrecorded); when the same step fails that way again it is recorded and the session
    goes on. Before, the automatic repeat of the default and the card check failed on the same full disk, so every
    resume ended "card lost" at the same step and the journal never moved on."""
    full = {"now": False, "runs": 0}

    def run(key, e, side, env):
        full["runs"] += 1
        if full["runs"] >= 3:  # from the first speed run of the default on
            full["now"] = True
        if full["now"]:
            return {"ok": False, "values": {}, "error": "OSError: [Errno 28] No space left on device: '/tmp/x'"}
        return {"ok": True, "values": {"m": 1000.0 * (1 + 0.004 * (full["runs"] % 3))}}

    j = None
    states = []
    for _ in range(12):
        s = _two_switch_session(tmp_path, run, journal=j)
        s.machine = lambda: None
        s.runner.card_uuid = lambda env: None
        states.append(s.run())
        j = s.j
        assert not j.data.get("void"), j.data.get("void")
        if states[-1] == "done":
            break
    assert "card_lost" not in states and states[-1] == "done", states
    failed = [k for k, r in j.steps.items() if not r.get("ok", True)]
    assert failed and all(j.steps[k].get("enospc") for k in failed), failed


def test_a_run_cut_by_the_time_budget_is_a_budget_stop_and_not_a_failure(tmp_path, monkeypatch):
    """Near the end of --budget a run's timeout is cut to the time left plus TIMEOUT_GRACE_S. A run stopped by that
    cut is not the default's or the switch's failure: the step is not recorded, the session ends "budget" (exit 3)
    and a resume runs it. Before, it was recorded as failed (the default then "failed", the row was not measured
    again by a plain resume, and the session ended done)."""
    monkeypatch.setattr(SS, "TIMEOUT_GRACE_S", 1.0)
    holder = {}

    def run(key, e, side, env):
        s = holder["s"]
        if key == "speed:ALL-r0:0:A":
            t = s.run_timeout(e, "speed")
            return {
                "ok": False,
                "values": {},
                "timed_out": True,
                "timeout_s": t,
                "error": f"退出码 -9（超时，{t:.0f} 秒）",
            }
        return {"ok": True, "values": {"m": 1000.0}, "wall_s": 1.0}

    s = _two_switch_session(tmp_path, run, budget_s=3.0)
    holder["s"] = s
    s.machine = lambda: None
    s.runner.card_uuid = lambda env: None
    s.cat.workloads["w"]["est_s"] = 0.01
    assert s.run() == "budget"
    assert "speed:ALL-r0:0:A" not in s.j.steps and s.skipped.get("speed:ALL-r0:0:A") == "超出时间预算"
    assert not any(k.startswith("health:") for k in s.j.data.get("health", []))


def test_no_card_check_starts_once_the_budget_is_spent(tmp_path):
    """A B run fails with a CUDA error after the time budget ran out. The card check (a run of the default) would get
    only TIMEOUT_GRACE_S and could read as a lost card: it does not start, the step stays unrecorded and the session
    ends "budget"."""
    calls = []
    holder = {}

    def run(key, e, side, env):
        calls.append(key)
        if key == "speed:ALL-r0:1:B":
            holder["s"].t0 -= 10_000  # the run used up the budget
            return {"ok": False, "values": {}, "error": "RuntimeError: CUDA error: out of memory"}
        return {"ok": True, "values": {"m": 1000.0}}

    s = _two_switch_session(tmp_path, run, budget_s=5000.0)
    holder["s"] = s
    s.machine = lambda: None
    s.runner.card_uuid = lambda env: None
    s.cat.workloads["w"]["est_s"] = 1
    assert s.run() == "budget"
    assert not [k for k in calls if k.startswith("health:")], calls
    assert "speed:ALL-r0:1:B" not in s.j.steps
    # some budget left, but the card check is cut to it and times out: a budget stop, not a lost card
    calls.clear()

    def run2(key, e, side, env):
        calls.append(key)
        if key == "speed:ALL-r0:1:B":
            holder["s"].t0 -= 4990  # 10 s of budget left
            return {"ok": False, "values": {}, "error": "RuntimeError: CUDA error: out of memory"}
        if key.startswith("health:"):
            t = holder["s"].run_timeout(e, "speed")
            return {"ok": False, "values": {}, "timed_out": True, "timeout_s": t, "error": "退出码 -9（超时）"}
        return {"ok": True, "values": {"m": 1000.0}, "wall_s": 600.0}

    s = _two_switch_session(tmp_path / "2", run2, budget_s=5000.0)
    holder["s"] = s
    s.machine = lambda: None
    s.runner.card_uuid = lambda env: None
    s.cat.workloads["w"]["est_s"] = 1
    assert s.run() == "budget"
    assert [k for k in calls if k.startswith("health:")] == ["health:ALL-r0:0"], calls
    assert "speed:ALL-r0:1:B" not in s.j.steps and not s.j.data.get("void")


def test_bisections_of_bad_rows_run_before_those_of_rows_only_not_better(tmp_path):
    """Three two-switch rows, 0.5 % noise: ALL-r1's first switch makes it 15 % slower, the others do nothing. The
    bisection of the worse row runs first (it is the one that can find something); the undecided rows follow in
    priority order. Before, bisections ran in catalog order, so undecided rows could use the budget first."""
    import random

    defaults = {"quick_repeats": 2, "looks": 3, "family_alpha": 0.10, "min_noise": 0.01, "bisect_share": 0.2}
    path = tmp_path / "sim.toml"
    path.write_text(SIM.catalog_text(3, defaults), encoding="utf-8")
    cat = SIM.all_on_catalog(C.load(path), 2)
    rnd = random.Random(2)
    order = []

    class Rn(SIM._Runner):
        def run(self, key, e, side, side_name, purpose, extra_env=None, timeout=None, profile=None):
            env = dict(side.env) if side is not None else {}
            if e.id.startswith("bisect-"):
                row = e.id.split("-")[2]
                if row not in order:
                    order.append(row)
            slow = 0.85 if side_name == "B" and "SIM_r1_0" in env else 1.0
            m = 1000 * slow * (1 + 0.005 * rnd.gauss(0, 1))
            return {"ok": True, "side": side_name, "purpose": purpose, "dir": "", "values": {"m": m}}

    ctx = X.Context(root=SIM.HERE, out=tmp_path, gpu="", dry_run=False, fake_profile=None, inputs={})
    s = SS.Session(cat, ctx, SIM._Journal(tmp_path / "j"), quick=True)
    s.runner = Rn(None)
    s.machine = lambda: None
    s.run()
    assert order and order[0] == "r1", order
    assert [e.id for e in s.bisect_order()][0] == "ALL-r1"


def test_repeats_below_two_are_refused(tmp_path, capsys):
    with pytest.raises(SystemExit) as ex:
        cli.main(["--root", str(ROOT), "run", "--quick", "--dry-run", "--repeats", "1", "--out", str(tmp_path / "o")])
    assert ex.value.code == 2 and "--repeats 至少是 2" in capsys.readouterr().err


def test_a_half_that_looks_faster_is_not_offered_as_the_best_combination(tmp_path):
    """Switch 1 alone is 10 % faster, both together are as fast as the default (an interaction), 0.5 % noise. The row
    is not better, so it is bisected; no half is bad, so there is no final measurement. A half is tested against a
    false "worse" only, and its "better" is in no stated family bound: before, the page named that half the best
    combination tested."""
    import random

    rnd = random.Random(3)

    def run(key, e, side, env):
        fast = 1.10 if side == "B" and list(env) == ["SIM_r0_1"] else 1.0
        return {"ok": True, "values": {"m": 1000 * fast * (1 + 0.005 * rnd.gauss(0, 1))}}

    s = _two_switch_session(tmp_path, run)
    e = s.selected[0]
    s.correctness(e)
    s.speed(e)
    b = B.bisect(s, e, run=True)
    assert b["state"] == "done" and b["final"] is None, b
    assert any((st.get("metric") or {}).get("verdict") == "better" for st in b["steps"]), b["steps"]
    assert b["best"] is None, b["best"]
    assert "最好的是" not in _bisect_text(s, b)


def test_the_stated_bounds_count_the_rules_that_test_another_metric(tmp_path):
    """ALL-kv-q8b-w8 is refuted also when decode_tok_s is judged worse, a second test at the row's level, and its
    bisection nodes are bad on either metric. The page's bound of a false "worse" counts both (4.4 % for the rows, 5.6 %
    with the bisection, rounded up; "better" stays 4 % and 5 %). Before, the page stated 4 % and 5 %. The node levels
    are not split over the two metrics: the exact test of the KV capacity must stay within reach (card.md)."""
    from surogate_card.results_page import sections as SE

    sess = _quick_session(tmp_path, ["ALL-*"])
    kv = next(e for e in sess.selected if e.id == "ALL-kv-q8b-w8")
    assert sess.rule_directions(kv) == {"decode_tok_s": {"worse"}}
    assert sess.extra_tests == {"better": 0, "worse": 1, "nodes": 1}
    assert sess.node_tests(kv) == 2
    other = next(e for e in sess.selected if e.id == "ALL-gguf-9b-mtp1")
    assert sess.node_tests(other) == 1 and sess.rule_directions(other) == {}
    level = S.look_level(sess.bisect_alpha(kv, 1, "half", row_worse=True), sess.plan(), sess.plan()[-1])
    assert sess.exact_reach(kv) < level  # a KV capacity judged worse can still be bisected
    res = {
        "family_alpha": sess.family_alpha,
        "bisect_share": sess.bisect_share,
        "rows_tested": sess.rows,
        "extra_tests": sess.extra_tests,
        "splits": sess.splits,
    }
    text = SE._rate_text(res)
    assert "误判为更好的概率不超过 4%" in text and "误判为更差的不超过 4.4%" in text, text
    assert "不超过 1.2%" in text, text  # the nodes tested at the share: 1 % + one row's share of the bisection
    assert "一个原因）的概率不超过 5.6%" in text and "页面不把它当作收益）的不超过 5%" in text, text
    # without such rules the bounds are the round ones
    plain = SE._rate_text({**res, "extra_tests": {"better": 0, "worse": 0, "nodes": 0}})
    assert "不超过 4%，误判为更差的不超过 4%" in plain and "不超过 5%" in plain and "5.6%" not in plain, plain
    # a full session of the priority-1 rows: the T78 rows test extract_tok_s (better) and prose_tok_s (worse) too
    full = SS.Session(sess.cat, sess.ctx, SIM._Journal(tmp_path / "f"), ids=["T78-gguf-d1"], quick=False)
    assert full.extra_tests == {"better": 1, "worse": 1, "nodes": 0}
