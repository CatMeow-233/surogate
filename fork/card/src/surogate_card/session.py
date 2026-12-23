"""The order of one card session and the analysis of what it measured.

Order: (1) record the machine; (2) correctness of every selected experiment: its checks (ctest entries
and the like), one capture run per side and the output comparison of its class; (3) speed and memory,
only for experiments whose correctness passed: an A/A noise run per baseline configuration, warm-up,
then interleaved A B B A repeats; (4) the combined run of every switch that proved identical and faster
and that no other selected experiment of the same switch argues against (evidence()), against the
baseline once more, because gains do not add up; (5) results.json, the page and best.env.
Every step records the UUID of the card it ran on; a step from another card is never reused.
A quick session (--quick) runs only the all-on rows (ALL-*): every switch of one class that applies to a
workload, against the default, one row a tier; no A/A noise run, no warm-up, no combined run. A row that fails
its correctness or is not better on its primary metric is then bisected over its switches (bisect.py).
Steps (2) and (3) run per priority tier (all correctness of a tier, then its speed and memory), so a
time budget ends after measured tiers. Missing inputs, builds or tools and failing steps are recorded and
skipped; nothing is fatal.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

from . import bisection as B
from . import catalog as C
from . import execute as X
from . import journal as J
from . import machine as M
from . import stats as S


class Interrupted(Exception):
    pass


class BudgetExceeded(Exception):
    pass


def select(
    cat: C.Catalog, ids: list[str] | None, max_priority: int | None = None, quick: bool = False
) -> list[C.Experiment]:
    """Explicit ids (exact, topic or glob) win; otherwise every experiment up to max_priority.

    The all-on rows (ALL-*) are the quick session: without ids, --quick selects all of them and a normal
    session none of them.
    """
    if not ids:
        if quick:
            return [e for e in cat.experiments if e.all_on]
        return [e for e in cat.experiments if not e.all_on and (max_priority is None or e.priority <= max_priority)]
    out = []
    for e in cat.experiments:
        if any(e.id == i or e.topic == i or fnmatch.fnmatchcase(e.id, i) for i in ids):
            out.append(e)
    return out


def group_key(cat: C.Catalog, e: C.Experiment) -> str:
    """The baseline configuration of an experiment: experiments that share it share one A/A noise run."""
    blob = json.dumps(
        {
            "w": e.workload,
            "model": e.a.model or e.model,
            "vars": C.merged_vars(cat, e),
            "set": {**e.raw.get("set", {}), **e.a.set},
            "env": e.a.env,
            "args": e.raw.get("args", []) + e.a.args,
        },
        sort_keys=True,
    )
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


RUN_PURPOSES = ("capture", "noise", "warmup", "speed")
# Metric kinds whose "worse" verdict anywhere keeps a switch out of best.env (the goal is speed and memory).
EVIDENCE_KINDS = ("speed", "memory", "capacity")


def switched_on(e: C.Experiment) -> dict:
    """What the B side of an experiment turns on beyond its A side."""
    return {k: v for k, v in e.b.env.items() if e.a.env.get(k) != v}


def within(small: dict, big: dict) -> bool:
    return bool(small) and all(k in big and str(big[k]) == str(v) for k, v in small.items())


def overlaps(x: dict, y: dict) -> bool:
    return any(k in y and str(y[k]) == str(v) for k, v in x.items())


def env_hash(env: dict) -> str:
    return hashlib.sha1(json.dumps(env, sort_keys=True).encode()).hexdigest()[:8]


class Session:
    def __init__(
        self,
        cat: C.Catalog,
        ctx: X.Context,
        journal: J.Journal,
        *,
        ids=None,
        max_priority=None,
        budget_s=None,
        repeats=None,
        max_new_steps=None,
        retry_failed=False,
        fake_profile_data=None,
        quick=False,
        on_progress=None,
        profile=None,
    ):
        self.cat = cat
        self.ctx = ctx
        self.j = journal
        self.quick = quick
        self.profile = profile if quick and profile not in (None, "off") else None  # nsys runs of the quick rows
        self.on_progress = on_progress  # called after every tier (a quick session writes its page each time)
        self.selected = select(cat, ids, max_priority, quick)
        self.budget_s = budget_s
        default_repeats = cat.defaults.get("quick_repeats", 2) if quick else cat.defaults.get("repeats", 3)
        self.repeats = repeats or int(default_repeats)
        self.max_new_steps = max_new_steps
        self.retry_failed = retry_failed
        self.new_steps = 0
        self.runner = X.Runner(ctx, cat)
        self.t0 = time.monotonic()
        self.skipped: dict[str, str] = {}  # step key -> reason (not persisted)
        self.prereq: dict[str, dict] = {}
        self.fake = fake_profile_data or {}
        self.card: str | None = M.fingerprint(journal.data.get("machine"))  # UUID every new step records

    # -- bookkeeping ----------------------------------------------------------------------------
    def time_left(self) -> float:
        if self.budget_s is None:
            return float("inf")
        return self.budget_s - (time.monotonic() - self.t0)

    def estimate(self, e: C.Experiment) -> float:
        """The median wall time of this experiment's workload runs so far, else its est_s.

        Only runs count: a 5 s ctest check of the same experiment says nothing about a 15-minute run.
        """
        walls = [
            r.get("wall_s")
            for r in self.j.steps.values()
            if r.get("experiment") == e.id and r.get("purpose") in RUN_PURPOSES and r.get("wall_s")
        ]
        if walls:
            walls.sort()
            return walls[len(walls) // 2]
        w = self.cat.workloads.get(e.workload or "", {})
        return float(e.est_s or w.get("est_s") or self.cat.defaults.get("est_s", 600))

    def step(self, key: str, fn, est: float, e: C.Experiment | None = None) -> dict | None:
        """Run fn() once unless the journal already has key; record the result."""
        done = self.j.done(key)
        if done is not None and self.card and done.get("card") not in (None, self.card):
            done = None  # measured on another card: never reused
        if done is not None and not (self.retry_failed and not done.get("ok", True)):
            return done
        if self.max_new_steps is not None and self.new_steps >= self.max_new_steps:
            raise Interrupted(f"已执行 {self.new_steps} 个新步骤（--max-new-steps）")
        if est > self.time_left():
            self.skipped[key] = "超出时间预算"
            raise BudgetExceeded(key)
        rec = fn()
        if e is not None:
            rec["experiment"] = e.id
        if self.card:
            rec["card"] = self.card
        self.new_steps += 1
        self.j.record(key, rec)
        return self.j.done(key)

    # -- prerequisites --------------------------------------------------------------------------
    def prerequisites(self, e: C.Experiment) -> dict:
        if e.id in self.prereq:
            return self.prereq[e.id]
        p = {"ok": True, "missing": []}
        if e.mode == "manual":
            p = {"ok": False, "status": "manual", "missing": [], "why": e.manual_reason}
        else:
            for iid in sorted(C.required_inputs(self.cat, e)):
                if iid not in self.ctx.inputs:
                    p["missing"].append(("input", iid))
            w = self.cat.workloads[e.workload]
            tools = {ph[5:] for ph in C.placeholders([w, e.checks, e.compare]) if ph.startswith("tool.")}
            for t in sorted(tools):
                if self.runner.tools.get(t) is None:
                    p["missing"].append(("tool", t))
            mp = self.runner.mapping(e, None, self.ctx.out, self.ctx.port)
            for need in e.needs:
                try:
                    path = Path(X.substitute(need, mp))
                except KeyError:
                    p["missing"].append(("build", need))
                    continue
                if not path.is_absolute():
                    path = self.ctx.root / path
                gone = need in self.fake.get("missing_builds", []) if self.ctx.dry_run else not path.exists()
                if gone:
                    p["missing"].append(("build", need))
            if p["missing"]:
                kinds = {k for k, _ in p["missing"]}
                p["ok"] = False
                p["status"] = (
                    "missing_input" if "input" in kinds else "missing_tool" if "tool" in kinds else "missing_build"
                )
                p["why"] = "缺少 " + "、".join(f"{k} {v}" for k, v in p["missing"])
        self.prereq[e.id] = p
        return p

    # -- phases ---------------------------------------------------------------------------------
    def run(self) -> str:
        """Returns "done", "interrupted" or "budget"."""
        state = "done"
        try:
            self.machine()
            # Priority tiers: within a tier every correctness step runs before any speed step, and speed
            # runs only for what passed; a time budget therefore ends after whole tiers, not after a
            # correctness phase that never reached a measurement.
            for tier in sorted({e.priority for e in self.selected}):
                ordered = [e for e in self.selected if e.priority == tier]
                for e in ordered:
                    self.guard(self.correctness, e)
                for e in ordered:
                    if self.correct(e)["gate"]:
                        self.guard(self.speed, e)
                        if self.profile and e.all_on:
                            self.guard(self.profile_runs, e)
                self.progress()
            if self.quick:
                for e in self.selected:
                    if e.all_on:
                        self.guard(lambda e: B.bisect(self, e, run=True), e)
                        self.progress()
            else:
                self.guard(self.combined, None)
        except Interrupted:
            state = "interrupted"
        if any(v == "超出时间预算" for v in self.skipped.values()):
            state = "budget" if state == "done" else state
        return state

    def progress(self) -> None:
        if self.on_progress is not None:
            self.on_progress(self)

    def guard(self, fn, e):
        try:
            fn(e) if e is not None else fn()
        except BudgetExceeded:
            pass

    def machine(self) -> None:
        if self.j.data.get("machine") is None:
            env = self.ctx.base_env()
            self.j.data["machine"] = M.record(self.runner, env)
            self.j.data["machine"]["recorded"] = J.now()
            self.j.save()
        self.card = M.fingerprint(self.j.data.get("machine"))
        session = {
            "started": J.now(),
            "dry_run": self.ctx.dry_run,
            "budget_s": self.budget_s,
            "ids": [e.id for e in self.selected],
            "repeats": self.repeats,
            "quick": self.quick,
            "profile": self.profile,
            "counters": self.ctx.counters,
        }
        self.j.data["sessions"].append(session)
        self.j.data["dry_run"] = self.j.data.get("dry_run", False) or self.ctx.dry_run
        self.j.save()

    def correctness(self, e: C.Experiment) -> None:
        if not self.prerequisites(e)["ok"]:
            return
        est = self.estimate(e)
        for chk in e.checks:
            key = self.check_key(chk)
            self.step(key, lambda chk=chk, key=key: self.runner.check(key, e, chk), min(est, 600), e)
        if e.mode != "ab":
            return
        cmp = self.compare_spec(e)
        sides = [("A", e.a, None), ("B", e.b, e.check_env_b)]
        if isinstance(cmp, dict) and cmp.get("baseline_twice"):
            sides.insert(1, ("A2", e.a, None))
        for name, side, extra in sides:
            key = f"capture:{e.id}:{name}"
            self.step(
                key,
                lambda key=key, side=side, name=name, extra=extra: self.runner.run(
                    key, e, side, name[0], "capture", extra
                ),
                est,
                e,
            )
        if isinstance(cmp, dict) and cmp.get("kind") == "command":
            a, b = self.j.done(f"capture:{e.id}:A"), self.j.done(f"capture:{e.id}:B")
            if a and b and a.get("ok") and b.get("ok"):
                key = f"compare:{e.id}"
                self.step(
                    key,
                    lambda: self.runner.compare_command(
                        key, e, cmp["cmd"], self.ctx.out / a["dir"], self.ctx.out / b["dir"]
                    ),
                    300,
                    e,
                )

    @staticmethod
    def check_key(chk: dict) -> str:
        """Experiments that run the same check (one ctest regex for many models) share one step."""
        blob = json.dumps({k: chk.get(k) for k in ("cmd", "env", "expect", "reject")}, sort_keys=True)
        return f"check:{chk['name']}:{hashlib.sha1(blob.encode()).hexdigest()[:8]}"

    def compare_spec(self, e: C.Experiment):
        cmp = self.cat.workloads[e.workload].get("compare") if e.compare == "inherit" else e.compare
        return cmp or None

    def correct(self, e: C.Experiment) -> dict:
        """The correctness verdict, derived from the journal every time (never stored)."""
        p = self.prerequisites(e)
        if not p["ok"]:
            return {"gate": False, "status": p["status"], "why": p.get("why", "")}
        why, status = [], "pass"
        for chk in e.checks:
            r = self.j.done(self.check_key(chk))
            if r is None:
                return {"gate": False, "status": "pending", "why": f"检查 {chk['name']} 未运行"}
            if not r.get("ok"):
                return {
                    "gate": False,
                    "status": "fail",
                    "why": f"检查 {chk['name']} 失败：{r.get('why') or r.get('error')}",
                }
        if e.mode == "record":
            return {"gate": True, "status": "pass", "why": "只记录，没有 A/B 对照"}
        a, b = self.j.done(f"capture:{e.id}:A"), self.j.done(f"capture:{e.id}:B")
        if a is None or b is None:
            return {"gate": False, "status": "pending", "why": "对照运行未完成"}
        for name, r in (("A", a), ("B", b)):
            if not r.get("ok"):
                return {"gate": False, "status": "fail", "why": f"{name} 侧运行失败：{r.get('error', '')}"}
        text_b = X.logs_text(self.ctx.out, b)
        import re

        for pat in e.b_reject:
            if re.search(pat, text_b, re.MULTILINE):
                return {"gate": False, "status": "fail", "why": f"B 侧输出中出现 /{pat}/（开关可能没有生效）"}
        for pat in e.b_expect:
            if not re.search(pat, text_b, re.MULTILINE):
                return {"gate": False, "status": "fail", "why": f"B 侧输出中没有 /{pat}/（开关可能没有生效）"}
        cmp = self.compare_spec(e)
        detail = None
        if cmp is None:
            identical = None
            why.append("没有输出比较")
        elif cmp.get("kind") == "command":
            r = self.j.done(f"compare:{e.id}")
            if r is None:
                return {"gate": False, "status": "pending", "why": "输出比较未运行"}
            identical = bool(r.get("ok"))
            detail = r.get("output_tail", "")[-400:]
        else:
            identical, detail, status2 = self.series_compare(e, cmp, a, b)
            if status2:
                status = status2
        if identical is False:
            if e.cls == "different":
                why.append("输出与 A 不同（本类预期如此，只记录）")
            else:
                return {
                    "gate": False,
                    "status": "fail",
                    "why": f"输出比较不通过（{'容差' if e.cls == 'tolerance' else '逐位相同'}）",
                    "detail": detail,
                }
        if identical is None and e.cls != "different":
            status = "unproven"
        return {"gate": True, "status": status, "identical": identical, "why": "；".join(why), "detail": detail}

    def series_compare(self, e, cmp, a, b):
        rtol = float(cmp.get("rtol", 0.0))

        def maxrel(x, y):
            if x is None or y is None or len(x) != len(y) or not x:
                return None
            worst = 0.0
            for u, v in zip(x, y):
                if u is None or v is None:
                    return None
                if u == v:
                    continue
                worst = max(worst, abs(u - v) / abs(u) if u else float("inf"))
            return worst

        envelope = None
        status = None
        if cmp.get("baseline_twice"):
            a2 = self.j.done(f"capture:{e.id}:A2")
            if a2 and a2.get("ok"):
                diffs = [maxrel(a["values"].get(s), a2["values"].get(s)) for s in cmp["series"]]
                if any(d is None for d in diffs):
                    return False, "A 与 A2 的序列读不到或长度不同", None
                envelope = max(diffs)
        details = []
        ok = True
        for s in cmp["series"]:
            d = maxrel(a["values"].get(s), b["values"].get(s))
            if d is None:
                return False, f"序列 {s} 读不到或长度不同", None
            details.append(f"{s}: 最大相对差 {d:.3g}")
            limit = rtol
            if envelope:
                limit = max(rtol, envelope)
            if d > limit:
                ok = False
        if envelope:
            details.append(f"基线自身两次运行的最大相对差 {envelope:.3g}：逐位相同改为“在基线差异之内”")
            status = "pass_within_baseline" if ok else None
        elif ok and rtol > 0:
            status = "pass_tolerance"
        return ok, "；".join(details), status

    def speed(self, e: C.Experiment) -> None:
        w = self.cat.workloads[e.workload]
        est = self.estimate(e)
        if e.mode == "record":
            for i in range(int(e.raw.get("repeats", 1)) if "repeats" in e.raw else 1):
                key = f"record:{e.id}:{i}"
                self.step(key, lambda key=key: self.runner.run(key, e, e.a, "A", "speed"), est, e)
            return
        g = group_key(self.cat, e)
        n = self.repeats
        n_noise = 0 if self.quick else int(self.cat.defaults.get("noise_repeats", n))
        for i, side in enumerate(S.abba(n_noise)):
            key = f"noise:{g}:{i}"
            r = self.step(
                key,
                lambda key=key, side=side: {
                    **self.runner.run(key, e, e.a, "A", "noise"),
                    "group": g,
                    "pseudo": "A1" if side == "A" else "A2",
                },
                est,
                e,
            )
            if r and not r.get("ok"):
                break
        for i in range(0 if self.quick else int(w.get("warmup_runs", self.cat.defaults.get("warmup_runs", 1)))):
            key = f"warm:{e.id}:{i}"
            self.step(key, lambda key=key: self.runner.run(key, e, e.a, "A", "warmup"), est, e)
        for i, side in enumerate(S.abba(n)):
            key = f"speed:{e.id}:{i}:{side}"
            sd = e.a if side == "A" else e.b
            r = self.step(key, lambda key=key, sd=sd, side=side: self.runner.run(key, e, sd, side, "speed"), est, e)
            if r and not r.get("ok"):
                break

    def profile_runs(self, e: C.Experiment) -> None:
        """One run per side under nsys (--profile): the idle time and the gaps between kernels, never a speed result."""
        if e.mode != "ab":
            return
        if self.runner.tools.get("nsys") is None:
            self.skipped[f"profile:{e.id}"] = "缺少工具 nsys"
            return
        est = 1.5 * self.estimate(e)
        for side, sd in (("A", e.a), ("B", e.b)):
            key = f"profile:{e.id}:{side}"
            self.step(
                key,
                lambda key=key, sd=sd, side=side: self.runner.run(key, e, sd, side, "profile", profile=self.profile),
                est,
                e,
            )

    # -- analysis -------------------------------------------------------------------------------
    def metric_specs(self, e: C.Experiment) -> dict:
        w = self.cat.workloads[e.workload]
        ms = w.get("metrics", {})
        names = [m for m in (e.reads or list(ms)) if m in ms]
        if e.primary and e.primary not in names:
            names.insert(0, e.primary)
        return {n: ms[n] for n in names}

    def noise(self, g: str, specs: dict) -> dict:
        runs = [r for k, r in self.j.steps.items() if k.startswith(f"noise:{g}:") and r.get("ok")]
        out = {}
        for name, spec in specs.items():
            mn = float(spec.get("min_noise", self.cat.defaults.get("min_noise", 0.01)))
            a1 = [r["values"].get(name) for r in runs if r.get("pseudo") == "A1"]
            a2 = [r["values"].get(name) for r in runs if r.get("pseudo") == "A2"]
            a1 = [x for x in a1 if isinstance(x, (int, float))]
            a2 = [x for x in a2 if isinstance(x, (int, float))]
            out[name] = (
                S.noise_floor(a1, a2, mn) if a1 and a2 else {"floor": None, "reason": "没有 A/A 数据", "min_noise": mn}
            )
        return out

    def analyse(self, e: C.Experiment, runs_prefix: str | None = None, g: str | None = None) -> dict:
        prefix = runs_prefix or f"speed:{e.id}:"
        runs = [r for k, r in self.j.steps.items() if k.startswith(prefix)]
        ok_runs = [r for r in runs if r.get("ok")]
        failed = [r for r in runs if not r.get("ok")]
        specs = self.metric_specs(e)
        g = g or group_key(self.cat, e)
        noise = self.noise(g, specs)
        metrics = {}
        for name, spec in specs.items():
            a = [r["values"].get(name) for r in ok_runs if r.get("side") == "A"]
            b = [r["values"].get(name) for r in ok_runs if r.get("side") == "B"]
            a = [x for x in a if isinstance(x, (int, float))]
            b = [x for x in b if isinstance(x, (int, float))]
            floor = noise[name].get("floor")
            floor_src = "A/A"
            if floor is None:
                floor = S.own_floor(a, float(spec.get("min_noise", self.cat.defaults.get("min_noise", 0.01))))
                floor_src = "A 侧自身的离散"
            v = S.verdict(a, b, spec.get("better", "none"), floor, min_n=max(2, self.repeats))
            v.update(
                kind=spec.get("kind", "info"),
                better=spec.get("better", "none"),
                unit=spec.get("unit", ""),
                floor_source=floor_src,
                label=spec.get("label", name),
            )
            metrics[name] = v
        contended = sum(1 for r in ok_runs if r.get("contended"))
        rules = []
        for kind, lst in (("expect", e.expect), ("refute", e.refute)):
            for rule in lst:
                m = metrics.get(rule["metric"])
                res = S.apply_rule(rule, m and m.get("a"), m and m.get("b"), m)
                rules.append({"kind": kind, **rule, "holds": res})
        exp_ok = [r["holds"] for r in rules if r["kind"] == "expect"]
        ref = [r["holds"] for r in rules if r["kind"] == "refute"]
        if any(x is True for x in ref):
            outcome = "refuted"
        elif exp_ok and all(x is True for x in exp_ok):
            outcome = "confirmed"
        elif not exp_ok and e.primary and metrics.get(e.primary, {}).get("verdict") == "better":
            outcome = "confirmed"
        else:
            outcome = "undecided"
        return {
            "metrics": metrics,
            "runs": len(runs),
            "failed_runs": len(failed),
            "contended_runs": contended,
            "rules": rules,
            "outcome": outcome,
            "noise": noise,
            "group": g,
            "errors": [r.get("error") for r in failed][:3],
        }

    def evidence(self, env: dict) -> tuple[list[dict], list[dict]]:
        """Selected A/B experiments that turn on nothing outside env, sorted into (against, unmeasured).

        An experiment counts when what its B side turns on beyond its A side is a non-empty part of env:
        the same switch on another model, shape or recipe, or a combination of switches that env holds.
        best.env is one file for every workload, so one such experiment against a switch keeps it out.
        unmeasured lists the ones that could not run (manual, missing input, build or tool): they prove
        nothing either way and are only named.
        """
        against, unmeasured = [], []
        for s in self.selected:
            if s.all_on or s.mode != "ab" or not within(switched_on(s), env):
                continue
            c = self.correct(s)
            if c["status"] in ("manual", "missing_input", "missing_build", "missing_tool"):
                unmeasured.append({"id": s.id, "why": c.get("why", "")})
                continue
            why = self.against_one(s, c)
            if why:
                against.append({"id": s.id, "env": switched_on(s), "why": why})
        return against, unmeasured

    def against_one(self, s: C.Experiment, c: dict) -> str | None:
        """Why experiment s argues against exporting its switch, or None."""
        if c["status"] == "pending":
            return "正确性检查未完成"
        if not c["gate"]:
            return c.get("why") or "正确性不通过"
        if s.cls != "identical":
            return f"目录把这个实验归为“{s.cls}”类：结果不保证逐位相同"
        if c.get("identical") is not True:
            return "没有证明输出与 A 逐位相同"
        an = self.analyse(s)
        if an["failed_runs"]:
            return f"速度运行失败 {an['failed_runs']} 次"
        if an["runs"] < 2 * self.repeats:
            return f"速度只测了 {an['runs']} 次（需要 {2 * self.repeats} 次）"
        if an["outcome"] == "refuted":
            return "否定规则成立"
        worse = [n for n, m in an["metrics"].items() if m.get("kind") in EVIDENCE_KINDS and m.get("verdict") == "worse"]
        if worse:
            return "超出噪声地变差：" + "、".join(worse)
        return None

    def candidates(self) -> tuple[list[dict], list[dict]]:
        """(winners, blocked).

        A winner is identical (status pass, outputs equal), its primary metric is a speed judged better on
        a complete series without failed runs, both sides change only environment variables and its A side
        is the default. It is blocked, with the experiments named, when evidence() finds anything against
        its switch: itself included, so a failed run or a worse memory peak of its own also blocks it.
        """
        out, blocked = [], []
        for e in self.selected:
            if e.all_on or e.mode != "ab" or e.cls != "identical":
                continue
            c = self.correct(e)
            if not (c["gate"] and c["status"] == "pass" and c.get("identical")):
                continue
            an = self.analyse(e)
            pm = an["metrics"].get(e.primary)
            if not pm or pm.get("kind") != "speed" or pm.get("verdict") != "better" or an["outcome"] == "refuted":
                continue
            if not (e.a.is_env_only() and e.b.is_env_only()):
                continue
            if e.a.env and e.b.env:
                continue  # the baseline is not the default build: a gain against it is not a gain against defaults
            w = {"id": e.id, "env": dict(e.b.env), "gain": pm.get("gain", 0.0), "group": an["group"]}
            if w["env"]:
                against, unmeasured = self.evidence(w["env"])
                w["unmeasured"] = [u["id"] for u in unmeasured]
                if against:
                    blocked.append({**w, "against": against})
                    continue
            out.append(w)
        return out, blocked

    def winners(self) -> list[dict]:
        return self.candidates()[0]

    def combined(self) -> None:
        self.combine(run=True)

    def resolve_conflicts(self, wins: list[dict]) -> list[dict]:
        """Two winners that set one variable to different values: keep the one with the larger gain."""
        keep: list[dict] = []
        for w in sorted(wins, key=lambda w: -w["gain"]):
            clash = any(k in other["env"] and other["env"][k] != v for other in keep for k, v in w["env"].items())
            if not clash:
                keep.append(w)
        return keep

    def combined_experiment(self, e: C.Experiment, env: dict, g: str, h: str) -> C.Experiment:
        ce = replace(
            e,
            id=f"combined-{h}-{g}",
            b=C.Side(env=dict(env)),
            checks=[],
            check_env_b={},
            b_expect=[],
            b_reject=[],
            expect=[],
            refute=[],
            priority=0,
        )
        return ce

    def combine(self, run: bool, wins: list[dict] | None = None) -> dict:
        """The combined rounds; with run=True the missing steps are run, otherwise only judged.

        Each round measures the union of the current winners against the baseline on every group of a
        winner (which must be faster again) and on every other group where an identical experiment of a
        part of the union passed (which must stay identical and not get worse). It also asks evidence()
        about the union, which catches combinations measured on their own (for example T35+T34). A round
        that fails drops the smallest single gain among the switches that can explain the failure.
        """
        wins = self.winners() if wins is None else wins
        current = self.resolve_conflicts([w for w in wins if w["env"]])
        rounds = int(self.cat.defaults.get("combined_rounds", 2))
        history, final = [], None
        for rnd in range(rounds):
            if not current:
                break
            env = {}
            for w in current:
                env.update(w["env"])
            h = env_hash(env)
            groups: dict[str, tuple[str, str]] = {}
            for w in current:
                groups.setdefault(w["group"], (w["id"], "winner"))
            for s in self.selected:
                if not (
                    not s.all_on
                    and s.mode == "ab"
                    and s.cls == "identical"
                    and not s.a.env
                    and s.a.is_env_only()
                    and s.b.is_env_only()
                    and within(s.b.env, env)
                ):
                    continue
                g = group_key(self.cat, s)
                c = self.correct(s)
                if g not in groups and c["status"] == "pass" and c.get("identical"):
                    groups[g] = (s.id, "sibling")
            rows, complete, all_ok = [], True, True
            for g, (eid, role) in groups.items():
                ce = self.combined_experiment(self.cat.experiment(eid), env, g, h)
                if run:
                    self.correctness(ce)
                c = self.correct(ce)
                if run and c["gate"] and c.get("identical"):
                    self.speed(ce)
                an = self.analyse(ce, g=g) if c["gate"] else None
                pm = an["metrics"].get(ce.primary) if an else None
                worse = [
                    n
                    for n, m in (an["metrics"] if an else {}).items()
                    if m.get("kind") in EVIDENCE_KINDS and m.get("verdict") == "worse"
                ]
                measured = bool(an and not an["failed_runs"] and an["runs"] >= 2 * self.repeats)
                faster = bool(pm and pm.get("verdict") == "better")
                ok = bool(c["gate"] and c.get("identical") and measured and not worse and (faster or role == "sibling"))
                if c["status"] == "pending" or (
                    c["gate"] and an and an["runs"] < 2 * self.repeats and not an["failed_runs"]
                ):
                    complete = False
                rows.append(
                    {
                        "group": g,
                        "experiment": eid,
                        "role": role,
                        "correct": c,
                        "primary": ce.primary,
                        "metric": pm,
                        "worse": worse,
                        "confirmed": ok,
                        "metrics": an["metrics"] if an else {},
                    }
                )
                all_ok = all_ok and ok
            against, _ = self.evidence(env)
            confirmed = all_ok and complete and not against
            history.append(
                {
                    "round": rnd,
                    "env": env,
                    "members": [w["id"] for w in current],
                    "groups": rows,
                    "against": against,
                    "complete": complete,
                    "confirmed": confirmed,
                }
            )
            if confirmed:
                final = {"env": env, "members": [w["id"] for w in current]}
                break
            if not complete:
                break
            failed = {r["group"] for r in rows if not r["confirmed"]}
            if any(r["role"] == "sibling" and not r["confirmed"] for r in rows):
                losers = list(current)  # any member can break a workload none of them won on
            else:
                losers = [w for w in current if w["group"] in failed]
            losers += [w for w in current for a in against if overlaps(w["env"], a["env"])]
            drop = min(losers or current, key=lambda w: w["gain"])
            current = [w for w in current if w["id"] != drop["id"]]
        return {"rounds": history, "final": final}

    def combined_summary(self) -> dict:
        wins, blocked = self.candidates()
        out = self.combine(run=False, wins=wins)
        return {"winners": wins, "blocked": blocked, "default_kept": [w for w in wins if not w["env"]], **out}
