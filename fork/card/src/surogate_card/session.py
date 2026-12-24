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

import errno
import fnmatch
import hashlib
import json
import re
import shutil
import sys
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from . import bisection as B
from . import catalog as C
from . import execute as X
from . import journal as J
from . import machine as M
from . import stats as S

# What a full disk may delete and what it must keep: a crashed run can leave its exported model behind.
KEEP_RUNS = (
    "（可以删的：runs/*/out 里没删掉的导出模型；要留着的：runs/ 下其余的文件，如 greedy.jsonl 与日志，"
    "续跑与二分还要拿它们对照）"
)


class CardLost(Exception):
    """The card stopped answering (nvidia-smi fails or reports another card, or the default fails where it ran
    before): the session stops (exit code 3) and the failures since the card last worked are not recorded."""


class Interrupted(Exception):
    pass


class BudgetExceeded(Exception):
    pass


class RowRebuilt(Exception):
    """An experiment needs a new step, but its recorded steps ran on another build (commit, tools or built files):
    the whole row is measured again on this build, so that one comparison never mixes two builds."""


class DiskFull(Exception):
    """The output file system has too little space left: the session stops (exit code 3), nothing is recorded."""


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


def timed_out(rec: dict) -> bool:
    """Whether a failed run was stopped by its timeout (a command, or a client of a service)."""
    return bool(rec.get("timed_out")) or "超时" in str(rec.get("error", ""))


# A run's timeout once the experiment has runs of the same kind that finished: TIMEOUT_FACTOR times their median wall
# time, at least TIMEOUT_MIN_S, at most the catalog's run_timeout_s, and never more than TIMEOUT_GRACE_S past the time
# budget (Session.run_timeout). A hang then costs about three normal runs instead of two hours. Before any run of the
# same kind finished (the first capture, the first speed run of a row): FIRST_FACTOR times the median of the other
# kind's finished runs, else times the catalog's est_s (an estimate, so a wider factor).
TIMEOUT_FACTOR = 3.0
FIRST_FACTOR = 6.0
TIMEOUT_MIN_S = 900.0
TIMEOUT_GRACE_S = 900.0

# Lines of a failed run that point at the card or its driver rather than at a switch (Session.health): such a failure,
# or a timeout, is followed by one run of the default to see whether the card still works.
GPU_ERROR = re.compile(
    r"CUDA error|cudaError|CUDA_ERROR|CUBLAS_STATUS|NCCL error|device-side assert|illegal memory access"
    r"|unspecified launch failure|GPU is lost|fallen off the bus|Xid|device handle|no CUDA-capable device"
    r"|CUDA driver|driver/library version mismatch",
    re.IGNORECASE,
)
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


def blob_hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


NOT_MEASURABLE = ("manual", "missing_input", "missing_build", "missing_tool", "missing_memory")
# Free space (GiB) the output directory needs before a step starts; the catalog's defaults.min_free_gib overrides.
MIN_FREE_GIB = 2.0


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
        # The statistics (stats.py): looks of the sequential plan and the two-sided level of one test, Bonferroni
        # over the rows of every session of this output directory and over the deciding looks of the plan
        # (stats.decision_looks: a look of two runs a side only decides whether to add runs; stats.look_level shares a
        # row's level over its deciding looks, most of it at the last). A quick session with
        # rows of two or more switches gives bisect_share of family_alpha to the tests of their bisections
        # (bisect_alpha), the rest to the rows, so that the family rate covers the bisection's verdicts as well.
        self.looks = max(1, int(cat.defaults.get("looks", 3)))
        self.family_alpha = float(cat.defaults.get("family_alpha", 0.10))
        self.node_alpha: dict[str, float] = {}  # bisection node id -> the level of its tests (bisect_alpha)
        self.set_family()
        self.recorded_prereq: dict | None = None  # report: the prerequisites as the sessions found them
        self.errors: dict[str, str] = {}  # experiment id -> an error that stopped its analysis (not persisted)
        self.stale: set[str] = set()  # experiments whose recorded steps no longer match what they run
        self.build: dict | None = None  # machine.build_identity() of this session (machine())
        self.build_id: str | None = None
        self.rebuilt: set[str] = set()  # experiments measured again on this build (RowRebuilt)
        # bisection node id -> the id of its all-on row: a node is part of its row (one build, RowRebuilt)
        self.parent: dict[str, str] = {}
        # failed steps that run once more although they are recorded (bisection.rerun_b: a failure that did not recur
        # on its retry is replaced, so the series it stopped continues)
        self.redo: set[str] = set()
        self.runner.timeout_for = self.run_timeout
        self.runner.ready_timeout_for = self.ready_timeout
        self.unhealthy: list[str] = []  # failed steps recorded since the last run that worked (Session.health)
        self.canary: tuple[C.Experiment, str] | None = None  # the latest default that worked (last_default)

    def family_ids(self) -> set[str]:
        ids = {e.id for e in self.selected}
        for sx in self.j.data.get("sessions", []):
            ids.update(sx.get("ids", []))
        return ids

    def family(self) -> list[C.Experiment]:
        """The experiments of every session of this output directory, the current selection included, in catalog
        order: what the page, results.json, best.env and the combined round judge (report judges the same)."""
        ids = self.family_ids()
        return [e for e in self.cat.experiments if e.id in ids]

    @contextmanager
    def family_view(self):
        """Judge (or combine) the whole family for a while; the phases of this session keep its own selection."""
        keep = self.selected
        self.selected = self.family()
        try:
            yield self
        finally:
            self.selected = keep

    def family_rows(self) -> int:
        """The A/B rows judged in this output directory: the ones selected now and in every earlier session."""
        ids = self.family_ids()
        return max(1, sum(1 for e in self.cat.experiments if e.id in ids and e.mode == "ab" and e.primary))

    def split_rows(self) -> int:
        """The rows of the family that a quick session can bisect over two or more switches."""
        if not self.quick:
            return 0
        ids = self.family_ids()
        return sum(
            1
            for e in self.cat.experiments
            if e.id in ids and e.all_on and e.mode == "ab" and e.primary and len(e.profile_vars) >= 2
        )

    def set_family(self) -> None:
        """rows, splits, the share of the bisection and alpha, the level of one test of a row."""
        self.rows = self.family_rows()
        self.splits = self.split_rows()
        self.bisect_share = float(self.cat.defaults.get("bisect_share", 0.2)) if self.splits else 0.0
        self.deciding = len(S.decision_looks(self.plan()))
        self.alpha = S.test_alpha(self.family_alpha * (1.0 - self.bisect_share), self.rows, self.deciding)
        self.extra_tests = self.rule_tests()

    def rule_directions(self, e: C.Experiment) -> dict[str, set[str]]:
        """The metrics other than e's primary that a rule of e judges by a tested verdict, with the directions of
        that verdict that change e's outcome: "better" (an expect rule that claims a gain, a refute rule on a better
        verdict) or "worse" (a refute rule on a worse verdict or a bound that the test must find worse). Each is a test
        at e's level beside the primary's (refute_tested, tested_gain), so the stated family bounds count them."""
        specs = self.metric_specs(e) if e.workload in self.cat.workloads else {}
        out: dict[str, set[str]] = {}
        for kind, rules in (("expect", e.expect), ("refute", e.refute)):
            for rule in rules:
                m = rule.get("metric")
                if not m or m == e.primary or S.b_only(rule):
                    continue
                better = (specs.get(m) or {}).get("better")
                ways: set[str] = set()
                if rule.get("verdict") in ("better", "worse"):
                    ways.add(rule["verdict"])
                elif kind == "expect" and S.tested_gain(rule, better):
                    ways.add("better")
                elif kind == "refute" and better in ("higher", "lower") and S.claimed_change(rule):
                    up = S.claimed_change(rule) == "up"
                    ways.add("better" if up == (better == "higher") else "worse")
                if ways:
                    out.setdefault(m, set()).update(ways)
        return out

    def rule_tests(self) -> dict[str, int]:
        """The tests of the family's rows beyond their primary verdicts, per direction (rule_directions): the family
        bound of a false "better" (or "worse") grows by one row's share for each. "nodes": the further tests of the
        bisection nodes (node_tests - 1, summed over the rows that can be bisected); each adds one such row's share of
        the bisection to the bound of a false culprit."""
        n = {"better": 0, "worse": 0, "nodes": 0}
        ids = self.family_ids()
        for e in self.cat.experiments:
            if e.id in ids and e.mode == "ab" and e.primary:
                for ways in self.rule_directions(e).values():
                    for w in ways:
                        n[w] += 1
                if self.quick and e.all_on and len(e.profile_vars) >= 2:
                    n["nodes"] += self.node_tests(e) - 1
        return n

    def node_tests(self, row: C.Experiment) -> int:
        """The tests that can make a bisection node of row bad: its primary verdict and every other metric whose
        decided refute rule makes it bad (bisection.refuted_and_decided). A node's level is shared over them."""
        refuted = {
            r.get("metric") for r in row.refute if r.get("metric") not in (None, row.primary) and not S.b_only(r)
        }
        ways = self.rule_directions(row)
        return 1 + sum(1 for m in refuted if m in ways)

    def bisect_alpha(self, row: C.Experiment, size: int, role: str, row_worse: bool = False) -> float:
        """The two-sided level of one test of a bisection node of `row` (bisection.py).

        The bisection's share of family_alpha is split evenly over the rows that can be bisected; within a row,
        half of it goes to the halving tree and half to the final measurement of the remaining switches. A node
        of `size` of the row's k switches gets the tree's part times size / k (a weighted Bonferroni over the
        nodes; only bad halves are split further, so the true-null nodes whose parents were all rightly found
        bad are disjoint and their weights add up to at most 1); every level is divided by the deciding looks (the
        average of one look: stats.look_level shares it over the looks as for a row, most of it at the last).

        row_worse: the row itself was judged worse. Its tree then also may use the row's own level times size / k
        (hierarchical testing, Meinshausen 2008: a node is tested only after its parent, the row first, was found
        bad, so a false culprit needs a false verdict of the largest node without a real culprit, and those nodes
        are disjoint with weights adding up to at most 1; the row's level already counts the row's own false
        "worse"). The larger of the two levels is used: either way the chance of a false culprit stays inside the
        bound of its scheme. The final measurement always uses the share. A node of a row whose refute rules test
        other metrics as well (node_tests: the KV row also refutes on decode_tok_s) is tested at this level on each of
        them; the stated bounds count those tests (rule_tests) instead of splitting the level, which would put the
        exact test of the KV capacity out of reach.

        The nodes tested at the share falsely call a half worse with a chance of at most family_alpha *
        bisect_share / 2; a false culprit at a row's level shares that row's chance of a false "worse" (it needs either
        a false "worse" of the row itself or, in a row that really is slower, a false verdict of a node without the
        culprit). So in any session a false "worse" anywhere (a row or a culprit) has a chance of at most
        family_alpha / 2, and the same holds for a false "better" (a row or a final measurement)."""
        k = max(1, len(row.profile_vars))
        share = self.family_alpha * self.bisect_share / max(1, self.splits)
        weight = 0.5 if role == "final" else 0.5 * size / k
        level = share * weight / self.deciding
        if row_worse and role != "final":
            level = max(level, self.alpha * size / k)
        return level

    def exact_reach(self, e: C.Experiment, metric: str | None = None) -> float | None:
        """The smallest p the exact test of e's metric (default: its primary) can reach at the last look of the plan,
        the A/A samples of its group included; None when the metric is not a deterministic count (stats.py)."""
        name = metric or e.primary
        specs = self.metric_specs(e)
        spec = specs.get(name or "")
        if spec is None or not S.deterministic(spec, float(self.cat.defaults.get("min_noise", 0.01))):
            return None
        pool = self.noise(group_key(self.cat, e), {name: spec}, self.spec(e, e.a), self.row_build(e))[name]
        n_max = self.plan()[-1]
        return S.separation_p(n_max + len(pool.get("samples") or []), n_max)

    def alpha_of(self, e: C.Experiment) -> float:
        """The level of one test of e (a row, or a bisection node) averaged over the deciding looks."""
        return self.node_alpha.get(e.id, self.alpha)

    def look_alpha(self, e: C.Experiment, n: int) -> float:
        """The level of e's test at n runs a side: its share of the deciding looks (stats.look_level)."""
        return S.look_level(self.alpha_of(e), self.plan(), n)

    def plan(self) -> list[int]:
        return S.plan(self.repeats, self.looks)

    # -- what a step runs -------------------------------------------------------------------------
    def spec(self, e: C.Experiment, side: C.Side | None, extra: dict | None = None) -> str:
        """A hash of everything that decides what a run of this side does: the workload, the variables, the
        merged set, args and env, the model and the resolved inputs. A recorded step whose spec differs was
        measured on something else (the catalog, a profile or an input changed) and is never reused."""
        w = self.cat.workloads.get(e.workload or "", {})
        model = (side.model if side and side.model else None) or e.model
        material = [w, e.raw.get("set", {}), e.raw.get("args", []), list(C.merged_vars(self.cat, e).values())]
        if side is not None:
            material += [side.args, side.set, side.env]
        need = sorted(
            {ph[6:] for ph in C.placeholders(material) if ph.startswith("input.")} | ({model} if model else set())
        )
        return blob_hash(
            {
                "w": w,
                "vars": C.merged_vars(self.cat, e),
                "set": {**e.raw.get("set", {}), **(side.set if side else {})},
                "args": list(e.raw.get("args", [])) + list(side.args if side else []),
                "env": dict(side.env) if side else {},
                "extra": dict(extra or {}),
                "model": model,
                "inputs": {i: self.ctx.inputs.get(i) for i in need},
            }
        )

    def compare_spec_hash(self, e: C.Experiment) -> str:
        return blob_hash({"a": self.spec(e, e.a), "b": self.spec(e, e.b, e.check_env_b), "cmp": self.compare_spec(e)})

    def done(self, key: str, spec: str | None) -> dict | None:
        """The journal record of key when it was measured with this spec, else None."""
        r = self.j.done(key)
        if r is None or (spec is not None and r.get("spec") != spec):
            return None
        return r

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

    def step(self, key: str, fn, est: float, e: C.Experiment | None = None, spec: str | None = None) -> dict | None:
        """Run fn() once unless the journal already has key (with the same spec); record the result."""
        done = self.j.done(key)
        if done is not None and self.card and done.get("card") not in (None, self.card):
            done = None  # measured on another card: never reused
        if done is not None and spec is not None and done.get("spec") != spec:
            if e is not None and e.id not in self.stale:
                self.stale.add(e.id)
                print(
                    f"fork/dev card: {e.id} 运行的内容变了（目录表、profile 或输入），旧的步骤不再使用，重测。",
                    file=sys.stderr,
                )
            done = None
        owner = self.owner(e) if e is not None else None
        if (
            done is not None
            and owner is not None
            and owner in self.rebuilt
            and done.get("build") not in (None, self.build_id)
        ):
            done = None  # this row (and its bisection) is measured again on this build
        if done is not None and not ((self.retry_failed or key in self.redo) and not done.get("ok", True)):
            return done
        replaced = done if done is not None and key in self.redo else None
        if e is not None and self.build_id and owner not in self.rebuilt:
            other = self.other_build(e) or (self.other_build_id(owner) if owner != e.id else None)
            if other:
                self.rebuilt.add(owner)
                what = "这一行还没测完" if owner == e.id else "这一行的二分还没做完"
                print(
                    f"fork/dev card: {owner} 已有的步骤是另一个构建（{self.build_text(other)}）测的，"
                    f"{what}；整行（连同二分）用现在的构建（{self.build_text(self.build_id)}）重测，"
                    "不把两个构建混在一次比较里。",
                    file=sys.stderr,
                )
                raise RowRebuilt(owner)
        if self.max_new_steps is not None and self.new_steps >= self.max_new_steps:
            raise Interrupted(f"已执行 {self.new_steps} 个新步骤（--max-new-steps）")
        if est > self.time_left():
            self.skipped[key] = "超出时间预算"
            raise BudgetExceeded(key)
        self.check_space(key)
        rec = fn()
        if not rec.get("ok", True):
            if self.budget_cut(e, rec):
                self.budget_stop(key)
            self.space_failure(key, rec)
            rec = self.health(key, rec, fn, e, spec)
        if replaced is not None:
            # the failure this run replaces (set after health(), whose repeat is a new record)
            rec["redone"] = str(replaced.get("error", ""))[:300]
        if e is not None:
            rec["experiment"] = e.id
        if spec is not None:
            rec["spec"] = spec
        if self.card:
            rec["card"] = self.card
        if self.build_id:
            rec["build"] = self.build_id
        self.new_steps += 1
        if rec.get("ok", True) and rec.get("purpose") in RUN_PURPOSES:
            self.unhealthy = []
            if rec.get("side") == "A" and e is not None:
                self.canary = (e, rec["purpose"])
        elif not rec.get("ok", True):
            self.unhealthy.append(key)
        try:
            self.j.record(key, rec)
        except OSError as err:
            self.j.steps.pop(key, None)
            raise DiskFull(f"写 state.json 失败（{err}）") from None
        return self.j.done(key)

    def run_timeout(self, e: C.Experiment, purpose: str, capped: bool = True) -> float | None:
        """The timeout of one run of e (Runner.run), at most the catalog's (run_timeout_s or the workload's timeout_s).

        Once e, or the row of a bisection node, has runs of the same kind (captures, or the other runs) that
        finished, TIMEOUT_FACTOR times their median wall time; before that FIRST_FACTOR times the median of the other
        kind's finished runs, or times the catalog's est_s when none finished; at least TIMEOUT_MIN_S. capped: never
        more than TIMEOUT_GRACE_S past the time budget (a run stopped by that cap is a budget stop, see step()). A run
        that hangs then costs about three normal runs (six for the first run of a row), also at every level of a
        bisection, and a session never runs far past --budget."""
        w = self.cat.workloads.get(e.workload or "", {})
        full = float(w.get("timeout_s", self.cat.defaults.get("run_timeout_s", 3600)))
        runs = ("noise", "warmup", "speed", "health")
        group, other = (("capture",), runs) if purpose == "capture" else (runs, ("capture",))
        ids = {e.id, self.parent.get(e.id, e.id)}

        def walls(kinds) -> list[float]:
            return sorted(
                float(r["wall_s"])
                for r in self.j.steps.values()
                if r.get("experiment") in ids and r.get("ok") and r.get("purpose") in kinds and r.get("wall_s")
            )

        same, rest = walls(group), walls(other)
        if same:
            want = TIMEOUT_FACTOR * same[len(same) // 2]
        elif rest:
            want = FIRST_FACTOR * rest[len(rest) // 2]
        else:
            est = e.est_s or w.get("est_s") or self.cat.defaults.get("est_s")
            want = FIRST_FACTOR * float(est) if est else full
        t = min(full, max(want, TIMEOUT_MIN_S))
        left = self.time_left()
        if capped and left != float("inf"):
            t = min(t, max(left, 0.0) + TIMEOUT_GRACE_S)
        return t

    def ready_timeout(self, e: C.Experiment, capped: bool = True) -> float:
        """How long a server of e (or of a bisection node: its row's) may take to answer its health check
        (Runner._serve), as run_timeout does for the runs: TIMEOUT_FACTOR times the median start-up time (ready_s) of
        the row's servers that started, at least TIMEOUT_MIN_S; the catalog's ready_timeout_s before any started (the
        first start may convert a checkpoint) and at most that. capped: never more than TIMEOUT_GRACE_S past the time
        budget. A server still alive at this timeout has hung: the run is a timed-out run (Session.health)."""
        w = self.cat.workloads.get(e.workload or "", {})
        full = float(w.get("ready_timeout_s", self.cat.defaults.get("ready_timeout_s", 900)))
        ids = {e.id, self.parent.get(e.id, e.id)}
        starts = sorted(
            float(r["ready_s"])
            for r in self.j.steps.values()
            if r.get("experiment") in ids and r.get("ok") and r.get("ready") and isinstance(r.get("ready_s"), (int, float))
        )
        t = min(full, max(TIMEOUT_FACTOR * starts[len(starts) // 2], TIMEOUT_MIN_S)) if starts else full
        left = self.time_left()
        if capped and left != float("inf"):
            t = min(t, max(left, 0.0) + TIMEOUT_GRACE_S)
        return t

    def budget_cut(self, e: C.Experiment | None, rec: dict) -> bool:
        """Whether a failed run was stopped only because its timeout (or its server's start-up timeout) was cut to the
        time budget (run_timeout, ready_timeout): the run says nothing about the switch, the default or the card."""
        if e is None or rec.get("ok", True) or not timed_out(rec) or rec.get("purpose") not in RUN_PURPOSES:
            return False
        if rec.get("ready_timed_out"):
            t, full = rec.get("ready_timeout_s"), self.ready_timeout(e, capped=False)
        else:
            t, full = rec.get("timeout_s"), self.run_timeout(e, rec["purpose"], capped=False)
        return isinstance(t, (int, float)) and full is not None and t < full - 1e-6

    def budget_stop(self, key: str) -> None:
        """Stop at the time budget: key is not recorded, so a resume runs it."""
        self.skipped[key] = "超出时间预算"
        raise BudgetExceeded(key)

    def card_answers(self) -> str | None:
        """None when nvidia-smi answers with this session's card (or there is no nvidia-smi to ask); else why not."""
        ask = getattr(self.runner, "card_uuid", None)
        got = ask(self.ctx.base_env()) if ask is not None else None
        if got is None:
            return None
        code, text = got
        if code != 0:
            return f"nvidia-smi 不响应（退出码 {code}）：{text.strip()[-200:]}"
        lines = [x.strip() for x in text.splitlines() if x.strip()]
        uuid = lines[0] if lines else ""
        if self.card and uuid != self.card:
            return f"nvidia-smi 报告的卡变了（{self.card} → {uuid or '没有 UUID'}）"
        return None

    def last_default(self) -> tuple[C.Experiment, str] | None:
        """The experiment and purpose of the latest run of a default (A side) that worked on this card: the run
        Session.health repeats to see whether the card still works."""
        if self.canary is not None:
            return self.canary
        by_id = {x.id: x for x in self.cat.experiments}
        for r in reversed(list(self.j.steps.values())):
            x = by_id.get(r.get("experiment"))
            if x is not None and r.get("ok") and r.get("side") == "A" and r.get("purpose") in RUN_PURPOSES:
                if r.get("card") in (None, self.card) and r.get("spec") == self.spec(x, x.a):
                    return x, r["purpose"]
        return None

    def health(self, key: str, rec: dict, fn, e: C.Experiment | None, spec: str | None) -> dict:
        """After a failed step: is the card still there? A failure of a lost card (driver error, GPU off the bus)
        must not be recorded as a failure of the default or of the switches, or every later bisection names them.

          - nvidia-smi is asked for the card's UUID: no answer, or another card, stops the session (CardLost);
          - a failed run of the default (A side) runs once more: a passing repeat replaces it (a transient failure
            of the default says nothing about the switches, and whether it is repeated does not depend on any
            measured value); not one that timed out (a hang costs its full timeout again, the check below is
            cheaper);
          - a default that failed twice or timed out, or a B run that timed out or whose log points at the card or
            the driver (GPU_ERROR), is followed by one run of the latest default that worked on this card
            (last_default; not a step): when that fails too, the session stops. When that check ran the very default
            that timed out (the same default: same spec) and it worked, the hang was transient: the step runs once more
            (one normal run; its timeout still bounds a lasting hang). Otherwise the failed step records the passed
            check (card_ok_after) and the page points at --retry-failed.
        A failure for lack of space (space_failure: another file system is full) is recorded without either run:
        they would fail on the same full disk, and the card is not to blame. With the time budget spent, neither
        run starts: the step stays unrecorded (BudgetExceeded) and a resume runs it. A failure without such signs is
        the switch's, recorded as it is."""
        why = self.card_answers()
        if why:
            self.lose_card(key, why)
        if e is None or rec.get("purpose") not in RUN_PURPOSES or rec.get("enospc"):
            return rec
        if rec.get("side") == "A":
            if not timed_out(rec):
                if self.time_left() <= 0:
                    self.budget_stop(key)
                again = fn()
                again["retried"] = str(rec.get("error", ""))[:300]
                if again.get("ok"):
                    print(
                        f"fork/dev card: {key} 默认设置失败了一次（{rec.get('error', '')}），重跑通过。",
                        file=sys.stderr,
                    )
                    return again
                if self.budget_cut(e, again):
                    self.budget_stop(key)
                self.space_failure(key, again)  # the repeat failed for lack of space: as the first run would
                if again.get("enospc"):
                    return again
                rec = again
        else:
            text = str(rec.get("error", ""))
            if rec.get("dir"):
                text += "\n" + X.logs_text(self.ctx.out, rec)[-20000:]
            if not (rec.get("timed_out") or "超时" in str(rec.get("error", "")) or GPU_ERROR.search(text)):
                return rec
        known = self.last_default()
        if known is None:
            return rec
        if self.time_left() <= 0:
            self.budget_stop(key)
        ce, purpose = known
        hk = f"health:{ce.id}:{len(self.j.data.get('health', []))}"
        h = self.runner.run(hk, ce, ce.a, "A", purpose)
        self.j.data.setdefault("health", []).append(
            {"key": hk, "after": key, "ok": bool(h.get("ok")), "error": h.get("error"), "at": J.now()}
        )
        if h.get("ok"):
            self.unhealthy = []  # the card works: the failures so far are real
            rec["card_ok_after"] = hk
            if (
                rec.get("side") == "A"
                and timed_out(rec)
                and e is not None
                and self.spec(ce, ce.a) == self.spec(e, e.a)
            ):
                # The check ran this very default (the row's capture or speed run of A) and it worked: the hang was
                # transient, and one hang must not drop the row for the night. Run the step once more (its timeout
                # still bounds a lasting hang).
                if self.time_left() <= 0:
                    self.budget_stop(key)
                again = fn()
                again["retried"] = str(rec.get("error", ""))[:300]
                if again.get("ok"):
                    print(
                        f"fork/dev card: {key} 默认设置超时了一次，检查卡时同样的默认设置跑通，重跑也通过。",
                        file=sys.stderr,
                    )
                    return again
                if self.budget_cut(e, again):
                    self.budget_stop(key)
                self.space_failure(key, again)
                again["card_ok_after"] = hk
                return again
            return rec
        if self.budget_cut(ce, {**h, "purpose": purpose}):
            self.budget_stop(key)  # the check was cut by the budget: it says nothing about the card
        if self.out_of_space(h):
            # the check failed for lack of space, not for the card: stop as a full disk the first time (unrecorded),
            # record the failure when it happens again (space_failure), never "card lost"
            self.space_failure(key, h)
            rec["enospc"] = h.get("enospc")
            return rec
        self.lose_card(
            key, self.card_answers() or f"{key} 失败之后，之前跑通的默认设置（{ce.id}）也失败了（{h.get('error', '')}）"
        )
        return rec

    def lose_card(self, key: str, why: str) -> None:
        """Stop the session: the failed steps since the last run that worked (and this one) are not recorded, so
        that a plain resume after a reboot runs them again; results.json lists them under "void"."""
        void = self.j.data.setdefault("void", [])
        for k in self.unhealthy + [key]:
            r = self.j.steps.pop(k, None)
            void.append({"key": k, "error": (r or {}).get("error"), "why": why, "at": J.now()})
        self.unhealthy = []
        try:
            self.j.save()
        except OSError as err:
            raise DiskFull(f"写 state.json 失败（{err}）") from None
        raise CardLost(why)

    def other_build(self, e: C.Experiment) -> str | None:
        """The build id of a recorded step of e that ran on another build than this session's, or None."""
        return self.other_build_id(e.id)

    def other_build_id(self, eid: str) -> str | None:
        for r in self.j.steps.values():
            if r.get("experiment") == eid and r.get("build") not in (None, self.build_id):
                return r["build"]
        return None

    def owner(self, e: C.Experiment) -> str:
        """The row a step of e belongs to: e itself, or for a bisection node its all-on row."""
        return self.parent.get(e.id, e.id)

    def build_text(self, bid: str | None) -> str:
        for sx in self.j.data.get("sessions", []):
            b = sx.get("build") or {}
            if b.get("id") == bid:
                head = (b.get("git_head") or "?")[:12]
                dirty = f"，{b['git_dirty_files']} 个未提交的文件" if b.get("git_dirty_files") else ""
                return f"提交 {head}{dirty}，构建 {bid}"
        if self.build and self.build.get("id") == bid:
            return f"提交 {(self.build.get('git_head') or '?')[:12]}，构建 {bid}"
        return f"构建 {bid}"

    def row_build(self, e: C.Experiment) -> str | None:
        """The build the row is measured on: that of its capture of side A (None for steps of an older card); for a
        bisection node, its row's (a node is compared with the row's own A)."""
        rid = self.owner(e)
        r = self.j.done(f"capture:{rid}:A") or self.j.done(f"record:{rid}:0") or {}
        return r.get("build")

    def noise_key(self, g: str, i: int) -> str:
        """The A/A step of group g: a second set under noise:<g>@<build> when the first ran on another build, so
        that finished rows of the old build keep their floor."""
        base = f"noise:{g}:{i}"
        r = self.j.done(base)
        if r is None or r.get("build") in (None, self.build_id):
            return base
        return f"noise:{g}@{self.build_id}:{i}"

    def min_free(self) -> float:
        return float(self.cat.defaults.get("min_free_gib", MIN_FREE_GIB)) * 2**30

    def free_bytes(self) -> float | None:
        try:
            return float(shutil.disk_usage(self.ctx.out).free)
        except OSError:
            return None

    def check_space(self, key: str) -> None:
        free = self.free_bytes()
        if free is not None and free < self.min_free():
            raise DiskFull(
                f"输出目录 {self.ctx.out} 只剩 {free / 2**30:.1f} GiB（需要至少 {self.min_free() / 2**30:.1f} GiB）"
                f"，{key} 没有开始{KEEP_RUNS}"
            )

    def out_of_space(self, rec: dict) -> str | None:
        """Why a failed run failed for lack of space: "out" when the output file system is short now, the
        ENOSPC line of its error or logs when another file system ran out, None otherwise."""
        free = self.free_bytes()
        if free is not None and free < self.min_free():
            return "out"
        text = str(rec.get("error", ""))
        d = self.ctx.out / rec.get("dir", "") if rec.get("dir") else None
        if d is not None and d.is_dir():
            text += "\n" + X.logs_text(self.ctx.out, rec)[-20000:]
        for line in text.splitlines():
            if "No space left on device" in line or "ENOSPC" in line:
                return line.strip()[:300] or "ENOSPC"
        return None

    def space_failure(self, key: str, rec: dict) -> None:
        """A run that failed for lack of space stops the session, unrecorded, so that a resume after cleaning
        up runs it again. When --out has room, the full file system is another one (the .sinfer cache, /tmp):
        the message quotes the log line, and the same step failing that way again is recorded as a failure, so
        that one experiment cannot stop every resume of the session."""
        why = self.out_of_space(rec)
        if why is None:
            return
        out = self.ctx.out
        if why == "out":
            free = self.free_bytes() or 0.0
            raise DiskFull(
                f"{key} 失败时输出目录 {out} 只剩 {free / 2**30:.1f} GiB（需要至少 {self.min_free() / 2**30:.1f} GiB）"
                f"；这一步不记录，腾出空间后续跑{KEEP_RUNS}"
            )
        seen = self.j.data.setdefault("enospc", {})
        free = self.free_bytes()
        room = f"还有 {free / 2**30:.1f} GiB" if free is not None else "空间够"
        if not seen.get(key):
            seen[key] = J.now()
            try:
                self.j.save()
            except OSError:
                pass
            raise DiskFull(
                f"{key} 失败，日志里写着“{why}”，而输出目录 {out} {room}：写满的是别的文件系统"
                "（例如 ~/.cache/surogate/serve 里转换出的 .sinfer、Hugging Face 缓存或 /tmp），不是 --out。"
                "腾出空间后续跑；这一步再因此失败时记为失败，会话继续"
            )
        rec["enospc"] = why
        print(
            f"fork/dev card: {key} 又因为别的文件系统写满而失败（{why}），记为失败，会话继续；"
            "腾出空间后用 --retry-failed 重跑。",
            file=sys.stderr,
        )

    # -- prerequisites --------------------------------------------------------------------------
    def host_mem_need(self, e: C.Experiment) -> float | None:
        """GiB of host memory the experiment needs, or None when the catalog says nothing.

        An explicit host_mem_gib (experiment, then workload) wins. Otherwise a full-parameter cpu_training run
        (the training config has cpu_training: true and no lora: true) of a model input with params_b needs
        12 bytes a parameter (FP32 m and v of the CPU AdamW, BF16 master and BF16 gradients on the host,
        fork/docs/performance.md T38) plus the catalog's host_mem_slack_gib for pinned staging and the rest.
        """
        if e.mode == "manual":
            return None
        w = self.cat.workloads.get(e.workload or "", {})
        explicit = e.raw.get("host_mem_gib", w.get("host_mem_gib"))
        if explicit is not None:
            return float(explicit)
        cfg = w.get("config")
        cfg = cfg[0] if isinstance(cfg, list) and cfg else cfg  # the training YAML comes first
        model = self.cat.inputs.get(e.b.model or e.model or "", {})
        if not cfg or "params_b" not in model:
            return None
        mp = {"root": str(self.ctx.root), **C.merged_vars(self.cat, e)}
        try:
            text = Path(X.substitute(cfg["from"], mp)).read_text(encoding="utf-8")
        except (KeyError, OSError):
            return None
        sets = {**cfg.get("set", {}), **e.raw.get("set", {}), **e.a.set, **e.b.set}

        def flag(name: str) -> bool:
            if name in sets:
                return str(sets[name]).strip().lower() == "true"
            m = re.search(rf"^{name}:\s*(\S+)", text, re.MULTILINE)
            return bool(m) and m.group(1).lower() == "true"

        if not flag("cpu_training") or flag("lora"):
            return None
        slack = float(self.cat.defaults.get("host_mem_slack_gib", 8))
        return round(float(model["params_b"]) * 1e9 * 12 / 2**30 + slack, 1)

    def host_mem(self) -> float | None:
        """GiB of host memory (MemTotal); the fake profile's host_mem_gib in a dry run."""
        if self.ctx.dry_run:
            v = self.fake.get("host_mem_gib", 256)
            return float(v) if v is not None else None
        return M.host_mem_gib()

    def prerequisites(self, e: C.Experiment) -> dict:
        if e.id in self.prereq:
            return self.prereq[e.id]
        if self.recorded_prereq is not None and e.id in self.recorded_prereq:
            self.prereq[e.id] = self.recorded_prereq[e.id]
            return self.prereq[e.id]
        p = {"ok": True, "missing": []}
        if e.mode == "manual":
            p = {"ok": False, "status": "manual", "missing": [], "why": e.manual_reason}
        else:
            for iid in sorted(C.required_inputs(self.cat, e)):
                if iid not in self.ctx.inputs:
                    why = self.ctx.input_problems.get(iid)
                    p["missing"].append(("input", f"{iid}（{why}）" if why else iid))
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
            need, have = self.host_mem_need(e), self.host_mem()
            if need is not None and have is not None and have < need:
                p["missing"].append(("memory", f"主机内存 {have:.0f} GiB，需要约 {need:.0f} GiB"))
            if p["missing"]:
                kinds = {k for k, _ in p["missing"]}
                p["ok"] = False
                p["status"] = (
                    "missing_input"
                    if "input" in kinds
                    else "missing_tool"
                    if "tool" in kinds
                    else "missing_build"
                    if "build" in kinds
                    else "missing_memory"
                )
                lacking = [f"{k} {v}" for k, v in p["missing"] if k != "memory"]
                memory = [v for k, v in p["missing"] if k == "memory"]
                p["why"] = "；".join((["缺少 " + "、".join(lacking)] if lacking else []) + memory)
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
                    if e.id not in self.errors and self.correct(e)["gate"]:
                        self.guard(self.speed, e)
                        if self.profile and e.all_on:
                            self.guard(self.profile_runs, e)
                self.progress()
            if self.quick:
                for e in self.bisect_order():
                    self.guard(self.bisect_row, e)
                    self.progress()
            else:
                # The combined round covers the winners of every session of this directory, not only of this
                # selection: a session with --ids must not drop a switch an earlier session confirmed.
                with self.family_view():
                    self.guard(self.combined, None)
        except Interrupted:
            state = "interrupted"
        except CardLost as err:
            print(
                f"fork/dev card: 卡没有响应，会话停止：{err}。重启机器后先重新设置功率上限与时钟锁定"
                "（重启会恢复默认值，例如 sudo nvidia-smi -i 0 -pl 400），再用同样的命令续跑；"
                "这之后失败的步骤没有记录，续跑时重测。",
                file=sys.stderr,
            )
            self.skipped["card"] = f"卡没有响应：{err}"
            state = "card_lost"
        except DiskFull as err:
            print(f"fork/dev card: 磁盘空间不够，会话停止：{err}", file=sys.stderr)
            self.skipped["disk"] = f"磁盘空间不够：{err}"
            state = "disk_full"
        if any(v == "超出时间预算" for v in self.skipped.values()):
            state = "budget" if state == "done" else state
        if state == "budget":
            left = sum(1 for v in self.skipped.values() if v == "超出时间预算")
            print(
                f"fork/dev card: 时间预算用完，{left} 个步骤没有运行；用同样的命令再运行一次即可续跑"
                "（--budget 再给剩下要用的时间），已完成的步骤不会重测。",
                file=sys.stderr,
            )
        return state

    def bisect_order(self) -> list[C.Experiment]:
        """The all-on rows in the order their bisections run: first the rows that failed their correctness or were
        measured worse (or a decided refute rule holds), then rows with a failed B speed run, then the rows that are
        only not better (whose bisection seldom names anything), each group in priority order. The levels do not
        depend on the order (bisect_alpha); the time budget then goes first to what a bisection can find."""

        def group(e: C.Experiment) -> int:
            try:
                kind, _ = B.trigger(self, e)
                if kind == "correctness":
                    return 0
                if kind != "speed":
                    return 2
                an = self.analyse(e)
                pm = an["metrics"].get(e.primary) or {}
                if pm.get("verdict") == "worse" or B.refuted_and_decided(an):
                    return 0
                return 1 if an["failed_b"] else 2
            except Exception:  # noqa: BLE001 - the bisection itself reports what is wrong with the row
                return 2

        rows = [e for e in self.selected if e.all_on]
        return sorted(rows, key=group)  # sorted() is stable: priority order within a group

    def bisect_row(self, e: C.Experiment) -> dict:
        return B.bisect(self, e, run=True)

    def finish(self, state: str) -> None:
        """Record how the session ended and the prerequisites it found, for `report`."""
        if not self.j.data.get("sessions") or self.j.data["sessions"][-1].get("ended"):
            return
        last = self.j.data["sessions"][-1]
        last.update(state=state, ended=J.now(), skipped=dict(self.skipped), errors=dict(self.errors))
        self.j.data.setdefault("prereq", {}).update(self.prereq)
        try:
            self.j.save()
        except OSError as err:
            print(f"fork/dev card: 写 state.json 失败：{err}", file=sys.stderr)

    def progress(self) -> None:
        """The page of a session in progress (quick sessions). A write that fails for lack of space stops the session
        as a full disk (exit code 3, resumable); any other error of the page is recorded and the session goes on:
        the final write tries again."""
        if self.on_progress is None:
            return
        try:
            self.on_progress(self)
        except (Interrupted, DiskFull, CardLost, KeyboardInterrupt, BudgetExceeded):
            raise
        except OSError as err:
            if err.errno in (errno.ENOSPC, errno.EDQUOT):
                raise DiskFull(f"写进度页面失败（{err}）") from None
            self.errors["page"] = f"写进度页面失败：{err}"
            print(f"fork/dev card: {self.errors['page']}；会话继续", file=sys.stderr)
        except Exception as err:  # noqa: BLE001 - the page must not end an unattended session
            self.errors["page"] = f"进度页面出错：{type(err).__name__}: {err}"
            print(f"fork/dev card: {self.errors['page']}；会话继续", file=sys.stderr)

    def guard(self, fn, e):
        """Run one phase of one experiment. A budget stop ends it; any other error is recorded for this
        experiment (the page names it) and the session goes on with the next one. RowRebuilt (steps of another
        build): the row's correctness and speed run again on this build, then the phase."""
        try:
            fn(e) if e is not None else fn()
        except RowRebuilt:
            if e is None:
                self.guard(fn, None)
                return
            self.rebuilt.add(e.id)
            self.guard(self.correctness, e)
            if fn == self.correctness or e.id in self.errors:
                return
            gate = self.correct(e)["gate"]
            if gate:
                self.guard(self.speed, e)
            # the bisection of a row runs after its re-measurement whatever the row's correctness now says
            if fn != self.speed and (gate or fn == self.bisect_row):
                self.guard(fn, e)
        except BudgetExceeded:
            pass
        except (Interrupted, DiskFull, CardLost, KeyboardInterrupt):
            raise
        except Exception as err:  # noqa: BLE001 - one bad run or reading must not stop the session
            where = e.id if e is not None else "combined"
            self.errors[where] = f"{type(err).__name__}: {err}"
            print(f"fork/dev card: {where} 出错，跳过：{self.errors[where]}", file=sys.stderr)

    def save(self) -> None:
        """Journal writes outside step(): a full disk stops the session as DiskFull (exit code 3)."""
        try:
            self.j.save()
        except OSError as err:
            raise DiskFull(f"写 state.json 失败（{err}）") from None

    def machine(self) -> None:
        if self.j.data.get("machine") is None:
            env = self.ctx.base_env()
            self.j.data["machine"] = M.record(self.runner, env)
            self.j.data["machine"]["recorded"] = J.now()
            self.save()
        self.card = M.fingerprint(self.j.data.get("machine"))
        self.build = M.build_identity(self.runner, self.ctx.base_env())
        self.build_id = self.build["id"]
        session = {
            "build": self.build,  # commit, tools and built files of this session (every step records its id)
            "started": J.now(),
            "dry_run": self.ctx.dry_run,
            "budget_s": self.budget_s,
            "ids": [e.id for e in self.selected],
            "repeats": self.repeats,
            "quick": self.quick,
            "profile": self.profile,
            "counters": self.ctx.counters,
            # the power limit, application clocks and persistence mode at the start (a reboot resets them)
            "settings": getattr(self, "settings", None),
            "settings_changed": getattr(self, "settings_changed", None),
            # What `report` reuses: the resolved inputs and tools, the catalog and the fake profile of this session.
            "inputs": dict(self.ctx.inputs),
            "inputs_file": str(self.ctx.inputs_file) if self.ctx.inputs_file else None,
            "tools": dict(self.runner.tools),
            "catalog": str(self.cat.path),
            "fake_profile": str(self.ctx.fake_profile) if self.ctx.fake_profile else None,
            "rows": self.rows,
            "alpha": self.alpha,
            "bisect_share": self.bisect_share,
            "looks": self.looks,
            "deciding_looks": self.deciding,
        }
        self.j.data["sessions"].append(session)
        self.j.data["dry_run"] = self.j.data.get("dry_run", False) or self.ctx.dry_run
        try:
            self.save()
        except DiskFull:
            self.j.data["sessions"].pop()  # not recorded: results.json must not count a session that never ran
            raise

    def correctness(self, e: C.Experiment) -> None:
        if not self.prerequisites(e)["ok"]:
            return
        est = self.estimate(e)
        for chk in e.checks:
            key = self.check_step_key(chk, e)
            self.step(key, lambda chk=chk, key=key: self.runner.check(key, e, chk), min(est, 600), e)
        if e.mode != "ab":
            return
        cmp = self.compare_spec(e)
        sides = [("A", e.a, None), ("B", e.b, e.check_env_b)]
        if isinstance(cmp, dict) and cmp.get("baseline_twice"):
            sides.insert(1, ("A2", e.a, None))
        for name, side, extra in sides:
            key = f"capture:{e.id}:{name}"
            r = self.step(
                key,
                lambda key=key, side=side, name=name, extra=extra: self.runner.run(
                    key, e, side, name[0], "capture", extra
                ),
                est,
                e,
                self.spec(e, side, extra),
            )
            if name == "A" and r is not None and not r.get("ok", True):
                break  # the default failed (Session.health saw to it): nothing to compare with, A2 and B do not run
        if isinstance(cmp, dict) and cmp.get("kind") == "command":
            a, b = self.capture(e, "A"), self.capture(e, "B")
            if a and b and a.get("ok") and b.get("ok"):
                key = f"compare:{e.id}"
                self.step(
                    key,
                    lambda: self.runner.compare_command(
                        key, e, cmp["cmd"], self.ctx.out / a["dir"], self.ctx.out / b["dir"]
                    ),
                    300,
                    e,
                    self.compare_spec_hash(e),
                )

    def capture(self, e: C.Experiment, name: str) -> dict | None:
        """The capture run of side A, A2 or B, when it was measured with what the experiment runs now."""
        if name == "B":
            return self.done(f"capture:{e.id}:B", self.spec(e, e.b, e.check_env_b))
        return self.done(f"capture:{e.id}:{name}", self.spec(e, e.a))

    @staticmethod
    def check_key(chk: dict) -> str:
        """Experiments that run the same check (one ctest regex for many models) share one step."""
        blob = json.dumps({k: chk.get(k) for k in ("cmd", "env", "expect", "reject")}, sort_keys=True)
        return f"check:{chk['name']}:{hashlib.sha1(blob.encode()).hexdigest()[:8]}"

    def check_step_key(self, chk: dict, e: C.Experiment) -> str:
        """The step of a shared check for row e: check_key(), or check_key()@<build> when the shared step ran on
        another build than the one e is measured on (its captures' build, or this session's when e is measured anew),
        so that a row is never gated by a check of another build and the rows of the old build keep theirs."""
        base = self.check_key(chk)
        rb = None if self.owner(e) in self.rebuilt else self.row_build(e)
        target = rb or self.build_id
        r = self.j.done(base)
        if target is None or r is None or r.get("build") in (None, target):
            return base
        return f"{base}@{target}"

    def compare_spec(self, e: C.Experiment):
        cmp = self.cat.workloads[e.workload].get("compare") if e.compare == "inherit" else e.compare
        return cmp or None

    def correct(self, e: C.Experiment) -> dict:
        """The correctness verdict, derived from the journal every time (never stored). An error while judging
        (a log that cannot be read or compared) is this experiment's verdict, never the session's end."""
        if e.id in self.errors:
            return {"gate": False, "status": "error", "why": f"内部错误：{self.errors[e.id]}"}
        try:
            return self._correct(e)
        except Exception as err:  # noqa: BLE001
            self.errors[e.id] = f"{type(err).__name__}: {err}"
            return {"gate": False, "status": "error", "why": f"内部错误：{self.errors[e.id]}"}

    def _correct(self, e: C.Experiment) -> dict:
        p = self.prerequisites(e)
        if not p["ok"]:
            return {"gate": False, "status": p["status"], "why": p.get("why", "")}
        why, status = [], "pass"
        for chk in e.checks:
            r = self.j.done(self.check_step_key(chk, e))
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
        a, b = self.capture(e, "A"), self.capture(e, "B")
        if a is not None and not a.get("ok"):
            return {"gate": False, "status": "fail", "why": f"A 侧运行失败：{a.get('error', '')}"}
        if a is None or b is None:
            return {"gate": False, "status": "pending", "why": "对照运行未完成"}
        for name, r in (("A", a), ("B", b)):
            if not r.get("ok"):
                return {"gate": False, "status": "fail", "why": f"{name} 侧运行失败：{r.get('error', '')}"}
        why_effect = self.effect_failure(e, b)
        if why_effect:
            return {"gate": False, "status": "fail", "why": why_effect, "effect": True}
        cmp = self.compare_spec(e)
        detail = None
        if cmp is None:
            identical = None
            why.append("没有输出比较")
        elif cmp.get("kind") == "command":
            r = self.done(f"compare:{e.id}", self.compare_spec_hash(e))
            if r is None:
                return {"gate": False, "status": "pending", "why": "输出比较未运行"}
            identical = bool(r.get("ok"))
            detail = r.get("output_tail", "")[-400:]
        else:
            identical, detail, status2 = self.series_compare(e, cmp, a, b)
            if status2 in ("nonfinite", "nonfinite_a"):
                return {
                    "gate": False,
                    "status": "fail",
                    "why": f"输出比较不通过：{detail}",
                    "detail": detail,
                    "baseline": status2 == "nonfinite_a",
                }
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
        # Whether anything in B's log showed the switch took effect: an identical output of a switch that silently
        # did nothing passes the same gate, so the page says when nothing was looked for.
        effect = bool(e.b_expect or e.b_effect)
        if not effect and e.cls != "different" and e.mode == "ab":
            why.append("没有查开关生效的文字：开关静默地没有生效时同样通过")
        return {
            "gate": True,
            "status": status,
            "identical": identical,
            "why": "；".join(why),
            "detail": detail,
            "effect_checked": effect,
        }

    def effect_failure(self, e: C.Experiment, b: dict) -> str | None:
        """Why B's log shows that a switch did not take effect (b_reject, b_expect, b_effect), else None."""
        if not (e.b_reject or e.b_expect or e.b_effect):
            return None
        text_b = X.logs_text(self.ctx.out, b)
        for pat in e.b_reject:
            if re.search(pat, text_b, re.MULTILINE):
                return f"B 侧输出中出现 /{pat}/（开关可能没有生效）"
        for pat in e.b_expect:
            if not re.search(pat, text_b, re.MULTILINE):
                return f"B 侧输出中没有 /{pat}/（开关可能没有生效）"
        for eff in e.b_effect:
            on = {m.group(1) for m in re.finditer(eff["on"], text_b, re.MULTILINE)}
            off = {m.group(1) for m in re.finditer(eff["off"], text_b, re.MULTILINE)}
            if not on - off:
                return f"B 侧输出中 /{eff['on']}/ 的每一个都被 /{eff['off']}/ 撤回（{len(on)} 个），开关没有生效"
        return None

    def series_compare(self, e, cmp, a, b):
        rtol = float(cmp.get("rtol", 0.0))

        def maxrel(x, y):
            """The largest relative difference of two series; inf where they differ in a value that is not a
            finite number (a NaN or inf loss, written as a number or as the string "nan"), 0 where both hold
            the same such value (the caller fails such series first: nonfinite()). None when a series is missing
            or the lengths differ."""
            if x is None or y is None or not isinstance(x, list) or not isinstance(y, list) or len(x) != len(y):
                return None
            if not x:
                return None
            worst = 0.0
            for u, v in zip(x, y):
                if u is None or v is None:
                    return None
                if S.finite(u) and S.finite(v):
                    if u != v:
                        worst = max(worst, abs(u - v) / abs(u) if u else float("inf"))
                    continue
                if str(u).lower() == str(v).lower():
                    continue
                worst = float("inf")
            return worst

        def nonfinite(x) -> bool:
            return isinstance(x, list) and any(v is not None and not S.finite(v) for v in x)

        # A NaN or inf loss (or gradient norm) on any side fails the comparison, also when both sides diverge the
        # same way: a run whose default diverges proves nothing about the switch.
        a2 = self.capture(e, "A2") if cmp.get("baseline_twice") else None
        for name, r in (("A", a), ("A2", a2), ("B", b)):
            if not r or not r.get("ok"):
                continue
            bad = [s for s in cmp["series"] if nonfinite((r.get("values") or {}).get(s))]
            if bad:
                return (
                    False,
                    f"{name} 侧的序列 {'、'.join(bad)} 里有 NaN 或 inf",
                    ("nonfinite" if name == "B" else "nonfinite_a"),
                )

        envelope = None
        status = None
        if cmp.get("baseline_twice"):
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
        """Noise, warm-up and the A B B A series of one experiment.

        The series follows the sequential plan (stats.plan): repeats per side first; while the primary metric
        is undecided with a change beyond the noise floor (wants_more), one more A B B A block per side, up to
        `looks` judgements. A row whose change is inside the floor, or that is decided, gets no extra runs.
        """
        w = self.cat.workloads[e.workload]
        est = self.estimate(e)
        spec_a = self.spec(e, e.a)
        if e.mode == "record":
            for i in range(int(e.raw.get("repeats", 1)) if "repeats" in e.raw else 1):
                key = f"record:{e.id}:{i}"
                self.step(key, lambda key=key: self.runner.run(key, e, e.a, "A", "speed"), est, e, spec_a)
            return
        g = group_key(self.cat, e)
        n = self.repeats
        n_noise = 0 if self.quick else int(self.cat.defaults.get("noise_repeats", n))
        for i, side in enumerate(S.abba(n_noise)):
            key = self.noise_key(g, i)
            r = self.step(
                key,
                lambda key=key, side=side: {
                    **self.runner.run(key, e, e.a, "A", "noise"),
                    "group": g,
                    "pseudo": "A1" if side == "A" else "A2",
                },
                est,
                e,
                spec_a,
            )
            if r and not r.get("ok"):
                break
        for i in range(0 if self.quick else int(w.get("warmup_runs", self.cat.defaults.get("warmup_runs", 1)))):
            key = f"warm:{e.id}:{i}"
            self.step(key, lambda key=key: self.runner.run(key, e, e.a, "A", "warmup"), est, e, spec_a)
        specs = {"A": spec_a, "B": self.spec(e, e.b)}
        plan = self.plan()
        for look, n in enumerate(plan):
            for i, side in enumerate(S.abba(n)):
                key = f"speed:{e.id}:{i}:{side}"
                sd = e.a if side == "A" else e.b
                r = self.step(
                    key,
                    lambda key=key, sd=sd, side=side: self.runner.run(key, e, sd, side, "speed"),
                    est,
                    e,
                    specs[side],
                )
                if r and not r.get("ok"):
                    return
            if look == len(plan) - 1:
                return
            pm = self.analyse(e)["metrics"].get(e.primary)
            if not pm or not S.wants_more(pm, n, plan[-1], self.primary_judged(e)):
                return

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
                self.spec(e, sd),
            )

    # -- analysis -------------------------------------------------------------------------------
    def metric_specs(self, e: C.Experiment) -> dict:
        w = self.cat.workloads[e.workload]
        ms = w.get("metrics", {})
        names = [m for m in (e.reads or list(ms)) if m in ms]
        if e.primary and e.primary not in names:
            names.insert(0, e.primary)
        return {n: ms[n] for n in names}

    def noise(self, g: str, specs: dict, spec_a: str | None = None, build: str | None = None) -> dict:
        runs = [
            r
            for k, r in self.j.steps.items()
            if (k.startswith(f"noise:{g}:") or k.startswith(f"noise:{g}@"))
            and r.get("ok")
            and (spec_a is None or r.get("spec") == spec_a)
            and (build is None or r.get("build") in (None, build))
        ]
        out = {}
        for name, spec in specs.items():
            mn = float(spec.get("min_noise", self.cat.defaults.get("min_noise", 0.01)))
            a1 = [r["values"].get(name) for r in runs if r.get("pseudo") == "A1"]
            a2 = [r["values"].get(name) for r in runs if r.get("pseudo") == "A2"]
            a1 = S.clean(a1)
            a2 = S.clean(a2)
            out[name] = (
                S.noise_floor(a1, a2, mn) if a1 and a2 else {"floor": None, "reason": "没有 A/A 数据", "min_noise": mn}
            )
            out[name]["samples"] = a1 + a2
        return out

    def planned_runs(self, items: list[tuple[str, dict]], prefix: str) -> tuple[list[dict], int]:
        """The runs of a series up to its last complete look of the plan, and how many later runs are left out.

        speed() judges a series only after a look of the plan (stats.plan: n runs a side, the first 2n steps of the
        A B B A order). A session stopped inside a round (time budget, Ctrl-C, kill -9, power cut) leaves runs of a
        look that was never completed; judged with them the series would decide at a look the plan does not budget
        for (3 or 5 runs a side in a quick session, an extra share of alpha). So those runs wait until the round is
        complete. A series with a failed run, or with fewer runs than the first look, is returned whole: it is
        undecided anyway (stats.verdict)."""
        runs = [r for _, r in items]
        index = {}
        for k, r in items:
            head = k[len(prefix) :].split(":", 1)[0]
            if not head.isdigit():
                return runs, 0
            index[int(head)] = r
        if any(not r.get("ok") for r in runs):
            return runs, 0
        done = [n for n in self.plan() if all(i in index for i in range(2 * n))]
        if not done:
            return runs, 0
        keep = [r for i, r in sorted(index.items()) if i < 2 * done[-1]]
        return keep, len(runs) - len(keep)

    def analyse(self, e: C.Experiment, runs_prefix: str | None = None, g: str | None = None) -> dict:
        prefix = runs_prefix or f"speed:{e.id}:"
        want = {"A": self.spec(e, e.a), "B": self.spec(e, e.b)}
        rb = self.row_build(e)  # one comparison, one build: runs of another build are left out
        items = [
            (k, r)
            for k, r in self.j.steps.items()
            if k.startswith(prefix)
            and r.get("spec") == want.get(r.get("side"))
            and (rb is None or r.get("build") in (None, rb))
        ]
        runs, partial = self.planned_runs(items, prefix)
        ok_runs = [r for r in runs if r.get("ok")]
        failed = [r for r in runs if not r.get("ok")]
        specs = self.metric_specs(e)
        g = g or group_key(self.cat, e)
        noise = self.noise(g, specs, want["A"], rb)
        metrics = {}
        for name, spec in specs.items():
            a = S.clean(r["values"].get(name) for r in ok_runs if r.get("side") == "A")
            b = S.clean(r["values"].get(name) for r in ok_runs if r.get("side") == "B")
            floor = noise[name].get("floor")
            floor_src = "A/A"
            if floor is None:
                floor = S.own_floor(a, float(spec.get("min_noise", self.cat.defaults.get("min_noise", 0.01))))
                floor_src = "A 侧自身的离散"
            mn = float(self.cat.defaults.get("min_noise", 0.01))
            v = S.verdict(
                a,
                b,
                spec.get("better", "none"),
                floor,
                min_n=max(2, self.repeats),
                alpha=self.look_alpha(e, min(len(a), len(b))),
                exact=S.deterministic(spec, mn),
                pool_a=noise[name].get("samples"),
                failed=len(failed),
                n_max=self.plan()[-1],
                alpha_end=self.look_alpha(e, self.plan()[-1]),
            )
            v.update(
                kind=spec.get("kind", "info"),
                better=spec.get("better", "none"),
                unit=spec.get("unit", ""),
                floor_source=floor_src,
                label=spec.get("label", name),
            )
            if partial:
                v["why"] = (
                    f"{v.get('why', '')}（另有 {partial} 次运行属于没测完的一轮，不计入：只在计划的轮次判定，"
                    "续跑时补齐这一轮）"
                )
                v["partial_runs"] = partial
            metrics[name] = v
        contended = sum(1 for r in ok_runs if r.get("contended"))
        rules = []
        for kind, lst in (("expect", e.expect), ("refute", e.refute)):
            for rule in lst:
                m = metrics.get(rule["metric"])
                res = S.apply_rule(
                    rule, m and m.get("a"), m and m.get("b"), m, (m or {}).get("better") if kind == "expect" else None
                )
                decided = bool(m) and m.get("verdict") in ("better", "worse")
                untested = False
                if kind == "refute" and res is True and not S.refute_tested(rule, m):
                    # only the medians crossed the bound: like an expect bound, not a refutation without a test
                    res, untested = False, True
                rules.append({"kind": kind, **rule, "holds": res, "decided": decided, "untested": untested})
        exp_ok = [r["holds"] for r in rules if r["kind"] == "expect"]
        ref = [r["holds"] for r in rules if r["kind"] == "refute"]
        # Confirmed needs an expect rule that a test decided (or a bound on B alone, for rows whose A cannot run):
        # median bounds such as "not slower than 0.99 times" also hold for a switch that changes nothing.
        decisive = [
            r
            for r in rules
            if r["kind"] == "expect"
            and r["holds"] is True
            and (S.tested_gain(r, (metrics.get(r["metric"]) or {}).get("better")) or S.b_only(r))
        ]
        if any(x is True for x in ref):
            outcome = "refuted"
        elif exp_ok and all(x is True for x in exp_ok) and decisive:
            outcome = "confirmed"
        elif not exp_ok and e.primary and metrics.get(e.primary, {}).get("verdict") == "better":
            outcome = "confirmed"
        elif any(r["untested"] for r in rules):
            outcome = "refute_untested"  # a refute bound crossed by the medians alone: not a refutation
        elif exp_ok and all(x is True for x in exp_ok):
            outcome = "within_bound"  # only median bounds held: not a tested result
        else:
            outcome = "undecided"
        return {
            "metrics": metrics,
            "runs": len(runs),
            "failed_runs": len(failed),
            # failed runs of the A side (the default; a bisection node's A is its row's) and of the B side
            "failed_a": sum(1 for r in failed if r.get("side") == "A"),
            "failed_b": sum(1 for r in failed if r.get("side") != "A"),
            # runs that failed once, passed their retry and ran again in their place (bisection.rerun_b): counted
            # here so a failed start is not hidden by "failed 0 times"
            "recovered": sum(1 for r in ok_runs if "redone" in r),
            "recovered_errors": [r["redone"] for r in ok_runs if "redone" in r][:3],
            "partial_runs": partial,
            "contended_runs": contended,
            "rules": rules,
            "outcome": outcome,
            "noise": noise,
            "group": g,
            "errors": [r.get("error") for r in failed][:3],
        }

    def series_done(self, e: C.Experiment, an: dict | None = None) -> bool:
        """Whether e's speed series is finished as speed() plans it: a run failed (the series stops there), or no
        runs of an unfinished round are left out and the last look of the plan is reached, the primary metric is
        decided, or wants_more() says more runs cannot decide it. A series stopped between looks, or inside a
        round, by the budget or an interrupt is not finished: a resume continues it, and until then nothing may be
        concluded from its first look (a look of two runs a side only screens, stats.DECIDE_N)."""
        an = an if an is not None else self.analyse(e)
        if an["failed_runs"]:
            return True
        if an.get("partial_runs"):
            return False
        plan = self.plan()
        n = an["runs"] // 2
        if n < plan[0]:
            return False
        if n >= plan[-1]:
            return True
        pm = an["metrics"].get(e.primary)
        if not pm or pm.get("verdict") in ("better", "worse"):
            return True
        return not S.wants_more(pm, n, plan[-1], self.primary_judged(e))

    @staticmethod
    def primary_judged(e: C.Experiment) -> bool:
        """Whether anything reads the tested verdict of e's primary metric: a rule on it that is not a bound on B alone
        (a verdict, a margin, a median bound that a worse verdict breaks), a row without expect rules (confirmed by
        the primary's verdict alone), or an all-on row or bisection node (its trigger and its halves are judged by
        the primary's verdict). A row whose rules on the primary are all b_only (T68-l128: A cannot start, only B is
        judged) is not: more runs of an infinite change would only cost time (stats.wants_more)."""
        if e.all_on or e.profile_vars or not e.expect:
            return True
        return any(r.get("metric") == e.primary and not S.b_only(r) for r in list(e.expect) + list(e.refute))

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
            if c["status"] in NOT_MEASURABLE:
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
            b_effect=[],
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
