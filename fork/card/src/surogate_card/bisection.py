"""Bisection of an all-on row (ALL-*) that failed its correctness or was not better than the default.

The trigger: the row's correctness failed (B's outputs differ from A's, or a B run failed), or its correctness
passed and its speed series is complete but its primary metric is not judged better, a refute rule holds or a
speed run failed. A row whose A side (the default) failed is not bisected: the baseline has to work first.

The search halves the row's switches (in the order of the profile files):
  - a node is a subset of the switches, run against the row's own A: correctness first (one capture of B,
    compared with the row's A capture, or with A and A2 for training series), then, when the row was not
    better, its speed series (A B B A, the row's repeats);
  - a node is bad when its correctness fails, or when (speed) a B run fails (reason "crash": nothing was
    measured, the page says the switch failed when on), its primary metric is worse or a refute rule holds on a
    metric whose verdict passed the test (worse or better, see stats.py). A failed run of the node's A side (the
    row's default; Session.health has already run it once more) says nothing about the switches: the node stays
    open, without a split, until --retry-failed measures it again. A speed series is judged only once it is
    finished as planned (Session.series_done): one stopped between looks or inside a round stays open;
  - both halves of a bad set are evaluated and every bad half is halved again, down to single switches: the
    culprits. When neither half is bad:
      correctness: the switches fail only together, and a pair search follows (see pair()): the first half
      plus a growing prefix of the second names the switch x that completes the failure, then a growing
      prefix of the first half plus that prefix names its partner y, and {y, x} alone is checked. A pair that
      fails alone is recorded in `pairs`; otherwise the set stays in `unexplained` (more than two switches act
      together) with the switches found in `involved`. Either way x is dropped from the set to try next;
      speed: no half is measurably slower, so no single switch explains it; the set is recorded as unexplained;
    a row of a single switch is that switch's own measurement: the switch is the cause only when the row is bad
    (correctness, a failed B run, worse, a decided refute rule); a row that is only not better records it in
    `in_noise`;
  - last, the row's switches without the culprits and the dropped switches are measured once more
    (correctness and speed): the set to try next.

The tests of a node are judged at the node's own level (Session.bisect_alpha: the bisection's share of the
session's family rate, weighted by the node's share of the row's switches; in a row judged worse, at least the
row's own level weighted the same way, as in hierarchical testing), never at a whole row's: a culprit is a
verdict of the family as well. A culprit of a row that was itself only not better (row_bad false) is a switch
that may slow the row; the page says so.

Every node's steps are ordinary journal steps (capture:bisect-..., compare:..., speed:...), so a bisection
resumes, and the report recomputes it from the journal (run=False) without running anything. A step that
does not fit the time budget stops it; the result says what is still open.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from . import catalog as C
from . import stats as S

STATES = ("not_needed", "waiting", "baseline", "running", "done")


def node_id(row: C.Experiment, names: list[str]) -> str:
    h = hashlib.sha1(json.dumps(sorted(names)).encode()).hexdigest()[:8]
    return f"bisect-{row.id}-{h}"


def node(row: C.Experiment, subset: list) -> C.Experiment:
    """The row with only `subset` of its profile switches on its B side (anything else of B kept)."""
    names = {v.name for v in row.profile_vars}
    env = {k: v for k, v in row.b.env.items() if k not in names}
    env.update({v.name: v.value for v in subset})
    return replace(
        row,
        id=node_id(row, [v.name for v in subset]),
        b=C.Side(env=env, args=list(row.b.args), set=dict(row.b.set), model=row.b.model),
        checks=[],
        check_env_b={},
        b_expect=[],
        b_reject=[],
        b_effect=[],
        profile_vars=list(subset),
    )


def trigger(sess, row: C.Experiment) -> tuple[str | None, str]:
    """("correctness" | "speed" | "baseline" | "waiting" | None, why)."""
    if row.mode != "ab" or not row.profile_vars:
        return None, ""
    c = sess.correct(row)
    a = sess.capture(row, "A")
    if c["status"] == "fail":
        if (a is not None and not a.get("ok")) or c.get("baseline"):
            return "baseline", c.get("why", "")
        return "correctness", c.get("why", "")
    if not c["gate"]:
        return ("waiting", "") if c["status"] == "pending" else (None, "")
    an = sess.analyse(row)
    if an["failed_a"]:
        return "baseline", f"A 侧（默认）的速度运行失败 {an['failed_a']} 次"
    if an["failed_b"]:
        return "speed", f"B 侧的速度运行失败 {an['failed_b']} 次"
    if not sess.series_done(row, an):
        return "waiting", ""
    pm = an["metrics"].get(row.primary) or {}
    if an["outcome"] == "refuted":
        return "speed", "否定规则成立"
    if pm.get("verdict") != "better":
        word = {"worse": "更差", "undecided": "未定"}.get(pm.get("verdict"), "未定")
        return "speed", f"主指标（{pm.get('label', row.primary)}）{word}：{pm.get('why', '')}".rstrip("：")
    return None, ""


def same_build(r: dict, a: dict) -> bool:
    """Whether a node's step ran on the build of the row's A capture (steps without a build: an older card)."""
    return r.get("build") is None or a.get("build") is None or r.get("build") == a.get("build")


def _correct(sess, row: C.Experiment, n: C.Experiment, run: bool, repeat: bool = False) -> dict:
    """The node's correctness against the row's A capture (and A2 for series). repeat: the second capture of the
    set (capture:<node>:B:repeat), taken when its first B run failed or before a pair search."""
    a = sess.capture(row, "A")
    if a is None or not a.get("ok"):
        return {"gate": False, "status": "pending", "why": "A 侧的对照运行没有完成"}
    tag = ":repeat" if repeat else ""
    key = f"capture:{n.id}:B{tag}"
    spec_b = sess.spec(n, n.b)
    if run:
        sess.step(key, lambda: sess.runner.run(key, n, n.b, "B", "capture", None), sess.estimate(row), n, spec_b)
    b = sess.done(key, spec_b)
    if b is not None and not same_build(b, a):
        b = None  # measured on another build than the row's A: not compared with it
    if b is None:
        return {"gate": False, "status": "pending", "why": "对照运行未完成"}
    if not b.get("ok"):
        if not repeat:
            # One failed start (a port in use, a client timeout) must not name a switch: the set runs once more, and
            # only a second failure counts.
            again = _correct(sess, row, n, run, True)
            if again["status"] != "fail" or not again.get("crashed"):
                return {**again, "not_reproduced": again["status"] != "pending"} if again["gate"] else again
        return {"gate": False, "status": "fail", "why": f"B 侧运行失败：{b.get('error', '')}", "crashed": True}
    cmp = sess.compare_spec(row)
    if cmp is None:
        return {"gate": True, "status": "unproven", "identical": None, "why": "没有输出比较"}
    if cmp.get("kind") == "command":
        k2 = f"compare:{n.id}{tag}"
        spec_c = sess.compare_spec_hash(n)
        if run:
            sess.step(
                k2,
                lambda: sess.runner.compare_command(
                    k2, n, cmp["cmd"], sess.ctx.out / a["dir"], sess.ctx.out / b["dir"]
                ),
                300,
                n,
                spec_c,
            )
        r = sess.done(k2, spec_c)
        if r is not None and not same_build(r, a):
            r = None
        if r is None:
            return {"gate": False, "status": "pending", "why": "输出比较未运行"}
        identical, detail = bool(r.get("ok")), (r.get("output_tail") or "")[-400:]
    else:
        identical, detail, st = sess.series_compare(row, cmp, a, b)
        if st in ("nonfinite", "nonfinite_a"):
            return {"gate": False, "status": "fail", "why": f"输出比较不通过：{detail}", "detail": detail}
    if identical is False and row.cls != "different":
        return {"gate": False, "status": "fail", "why": "输出与默认不同", "detail": detail}
    return {"gate": True, "status": "pass", "identical": identical, "why": "", "detail": detail}


def retry_b(sess, row: C.Experiment, n: C.Experiment, run: bool) -> dict | None:
    """One more B speed run of a set whose B speed run failed (retry:<node>:B, outside the series): None while it is
    pending, else its record. A failure that does not happen again names no switch."""
    key = f"retry:{n.id}:B"
    spec_b = sess.spec(n, n.b)
    if run:
        sess.step(key, lambda: sess.runner.run(key, n, n.b, "B", "speed"), sess.estimate(row), n, spec_b)
    r = sess.done(key, spec_b)
    a = sess.capture(row, "A")
    if r is not None and a is not None and not same_build(r, a):
        return None
    return r


def _evaluate(
    sess,
    row: C.Experiment,
    subset: list,
    speed: bool,
    run: bool,
    role: str,
    row_worse: bool = False,
    repeat: bool = False,
) -> dict:
    n = node(row, subset)
    sess.parent[n.id] = row.id  # the node is part of the row: the row's build, the row's re-measurement
    a = sess.bisect_alpha(row, len(subset), role, row_worse)
    sess.node_alpha[n.id] = min(a, sess.node_alpha.get(n.id, a))  # a set measured twice keeps the stricter level
    out = {
        "id": n.id,
        "role": role,
        "vars": [v.name for v in subset],
        "topics": [v.topic for v in subset],
        "state": "done",
        "bad": False,
        "reason": "",
        "metric": None,
    }
    c = _correct(sess, row, n, run, repeat)
    out["correct"] = {k: c.get(k) for k in ("gate", "status", "why", "identical")}
    if c.get("not_reproduced"):
        out["not_reproduced"] = "capture"
    if c["status"] == "pending":
        out["state"] = "pending"
        return out
    if not c["gate"]:
        out.update(bad=True, reason="crash" if c.get("crashed") else "correctness")
        return out
    if not speed:
        return out
    if run:
        sess.speed(n)
    an = sess.analyse(n)
    pm = an["metrics"].get(row.primary)
    out["metric"] = pm
    out["runs"], out["failed_runs"], out["outcome"] = an["runs"], an["failed_runs"], an["outcome"]
    if an["failed_a"]:
        # The node's A is the row's default: its failure says nothing about the node's switches. The node stays
        # open (no split, no culprit); --retry-failed runs the failed step again.
        out.update(state="pending", baseline_failed=an["failed_a"])
    elif an["failed_b"]:
        again = retry_b(sess, row, n, run)
        if again is None:
            out["state"] = "pending"
        elif again.get("ok"):
            # failed once, ran on the retry: the series stopped at the failure, so the set is measured no further,
            # and it is not named a cause
            out["not_reproduced"] = "speed"
        else:
            out.update(bad=True, reason="crash")
    elif not sess.series_done(n, an):
        out["state"] = "pending"
    elif refuted_and_decided(an) or (pm or {}).get("verdict") == "worse":
        out.update(bad=True, reason="worse")
    return out


def refuted_and_decided(an: dict) -> bool:
    """A refute rule that holds on a metric whose verdict passed the test (stats.verdict): noise in the medians
    alone never makes a set bad."""
    return any(r["kind"] == "refute" and r["holds"] is True and r.get("decided") for r in an.get("rules", []))


def row_is_worse(sess, row: C.Experiment, kind: str) -> bool:
    """Whether the row's primary metric was judged worse (a speed bisection): its tree may use the row's own level
    (Session.bisect_alpha)."""
    if kind != "speed":
        return False
    return (sess.analyse(row)["metrics"].get(row.primary) or {}).get("verdict") == "worse"


def row_is_bad(sess, row: C.Experiment, kind: str) -> bool:
    """Whether the row itself was measured bad: its correctness failed, a B speed run failed, its primary metric
    is worse, or a decided refute rule holds. A row that is only not better (undecided) is not bad."""
    if kind == "correctness":
        return True
    an = sess.analyse(row)
    pm = an["metrics"].get(row.primary) or {}
    return bool(an["failed_runs"]) or pm.get("verdict") == "worse" or refuted_and_decided(an)


def pair(sess, row: C.Experiment, s: list, halves: list, run: bool, steps: list) -> dict | None:
    """The pair search in a set s that fails correctness while both of its halves pass (None: a step is
    pending). Sets known to fail (s itself) are not run again."""
    h1, h2 = halves

    def check(subset: list) -> dict | None:
        r = _evaluate(sess, row, subset, False, run, "pair")
        r["parent"] = [v.name for v in s]
        steps.append(r)
        return None if r["state"] == "pending" else r

    k = len(h2)
    for i in range(1, len(h2)):
        r = check(h1 + h2[:i])
        if r is None:
            return None
        if r["bad"]:
            k = i
            break
    x = h2[k - 1]
    j = len(h1)
    for i in range(1, len(h1)):
        r = check(h1[:i] + h2[:k])
        if r is None:
            return None
        if r["bad"]:
            j = i
            break
    y = h1[j - 1]
    involved = [v.name for v in h1[:j] + h2[:k]]
    confirmed = len(involved) == 2  # {y, x} is the failing set itself
    if not confirmed:
        r = check([y, x])
        if r is None:
            return None
        confirmed = r["bad"]
    return {"pair": [y.name, x.name], "confirmed": confirmed, "involved": involved, "drop": x.name}


def bisect(sess, row: C.Experiment, run: bool) -> dict:
    """The bisection of one all-on row; with run=True the missing steps are run (within the budget)."""
    from .session import BudgetExceeded  # session imports this module

    kind, why = trigger(sess, row)
    out = {
        "row": row.id,
        "kind": kind,
        "why": why,
        "state": "not_needed" if kind is None else kind if kind in ("waiting", "baseline") else "running",
        "steps": [],
        "culprits": [],
        "unexplained": [],
        "pairs": [],
        "involved": [],
        "dropped": [],
        "in_noise": [],
        # sets that failed once and passed when run again: no switch of them is named, none is dropped
        "not_reproduced": [],
        "final": None,
        "best": None,
        "switches": len(row.profile_vars),
        "row_bad": False,  # the row itself was measured bad (row_is_bad), not only not better
        "row_crashed": False,  # row_bad only because a B speed run failed: no slowdown was measured
        # culprit -> why it was named: "worse" (measured slower or a decided refute rule), "correctness" (outputs
        # differ) or "crash" (a B run with it failed: nothing was measured)
        "culprit_reasons": {},
        "baseline_failed": 0,  # failed A (default) runs in the nodes: those nodes stay open (--retry-failed)
        "alpha_half": None,  # the level of a test of one half of the row (Session.bisect_alpha)
    }
    if kind == "baseline":
        # a default that timed out while the card check right after it worked: most likely one transient hang
        out["card_ok_after"] = any(
            r.get("experiment") == row.id and r.get("side") == "A" and not r.get("ok", True) and r.get("card_ok_after")
            for r in sess.j.steps.values()
        )
    if kind not in ("correctness", "speed"):
        return out
    speed = kind == "speed"
    names = {v.name: v for v in row.profile_vars}
    out["build"] = sess.row_build(row)
    worse = row_is_worse(sess, row, kind)
    if speed and len(row.profile_vars) >= 2:
        # A deterministic count (the KV capacity) is judged by the exact test, whose smallest p at the last look of the
        # plan may be above the level of every node: such a bisection could never find anything, so it runs nothing.
        an = sess.analyse(row)
        reach = sess.exact_reach(row)
        k = len(row.profile_vars)
        level = sess.bisect_alpha(row, k - k // 2, "half", worse)  # the largest half has the loosest level of the tree
        level = S.look_level(level, sess.plan(), sess.plan()[-1])  # the level of its last look
        if reach is not None and reach > level and not an["failed_runs"] and an["outcome"] != "refuted":
            out.update(
                state="done",
                undecidable=(
                    f"主指标是确定性的计数，用精确检验判定；每侧测满 {sess.plan()[-1]} 次时 p 最小是 {reach:.2g}，"
                    f"二分里最宽的一层也要 ≤ {level:.2g}：哪一半都判不出，所以不二分，也不花运行次数"
                ),
                alpha_half=level,
            )
            out["culprit_topics"], out["pair_topics"] = [], []
            return out
    try:
        frontier = [list(row.profile_vars)]
        complete = True
        row_bad = row_is_bad(sess, row, kind)
        out["row_bad"] = row_bad
        if speed and row_bad:
            # bad only because a B speed run failed (no verdict worse, no decided refute rule): the page must not
            # describe it as a measured slowdown
            an = sess.analyse(row)
            pm = an["metrics"].get(row.primary) or {}
            out["row_crashed"] = pm.get("verdict") != "worse" and not refuted_and_decided(an)
            out["failed_runs"] = an["failed_runs"]
        out["alpha_half"] = sess.bisect_alpha(row, len(row.profile_vars) // 2 or 1, "half", worse)
        out["hierarchical"] = worse  # the tree uses the row's own level (Session.bisect_alpha)
        if kind == "correctness":
            c = sess.correct(row)
            row_reason = "crash" if str(c.get("why", "")).startswith("B 侧运行失败") else "correctness"
        else:
            row_reason = "crash" if out["row_crashed"] else "worse"
        reason_of = {tuple(v.name for v in row.profile_vars): row_reason}
        while frontier:
            s = frontier.pop(0)
            if len(s) == 1:
                # A single switch is the cause only when a measurement found it bad: every set put on the
                # frontier after a split was; the row itself only when it is bad, not merely not better.
                if len(row.profile_vars) == 1 and not row_bad:
                    out["in_noise"].append(s[0].name)
                elif len(row.profile_vars) == 1 and speed and out["row_crashed"]:
                    # the row's own B speed run failed: run it once more before naming its only switch
                    again = retry_b(sess, row, row, run)
                    if again is None:
                        complete = False
                        break
                    if again.get("ok"):
                        out["not_reproduced"].append([s[0].name])
                    else:
                        out["culprits"].append(s[0].name)
                        out["culprit_reasons"][s[0].name] = "crash"
                else:
                    out["culprits"].append(s[0].name)
                    out["culprit_reasons"][s[0].name] = reason_of.get((s[0].name,), row_reason)
                continue
            halves = [s[: len(s) // 2], s[len(s) // 2 :]]
            results = []
            for h in halves:
                r = _evaluate(sess, row, h, speed, run, "half", worse)
                r["parent"] = [v.name for v in s]
                results.append(r)
                out["steps"].append(r)
                out["baseline_failed"] += r.get("baseline_failed", 0)
                reason_of[tuple(r["vars"])] = r["reason"]
                if r["state"] == "pending":
                    break
            if any(r["state"] == "pending" for r in results):
                complete = False
                break
            bad = [h for h, r in zip(halves, results) if r["bad"]]
            if not bad and not speed:
                # Both halves pass: before naming an interaction, capture the whole set once more. A failure that
                # does not happen again (one flipped output, one failed start) names no switch and drops none.
                r = _evaluate(sess, row, s, False, run, "repeat", worse, repeat=True)
                r["parent"] = [v.name for v in s]
                out["steps"].append(r)
                if r["state"] == "pending":
                    complete = False
                    break
                if not r["bad"]:
                    out["not_reproduced"].append([v.name for v in s])
                    continue
                found = pair(sess, row, s, halves, run, out["steps"])
                if found is None:
                    complete = False
                    break
                out["dropped"].append(found["drop"])
                if found["confirmed"]:
                    out["pairs"].append(found["pair"])
                else:
                    out["unexplained"].append([v.name for v in s])
                    out["involved"].append(found["involved"])
                continue
            if not bad:
                out["unexplained"].append([v.name for v in s])
                continue
            frontier.extend(bad)
        if complete:
            out_ = set(out["culprits"]) | set(out["dropped"])
            rest = [v for v in row.profile_vars if v.name not in out_]
            # a correctness failure that did not happen again still leaves the row without a speed measurement
            again = kind == "correctness" and out["not_reproduced"]
            if (out_ or again) and rest:
                r = _evaluate(sess, row, rest, True, run, "final")
                out["final"] = r
                complete = r["state"] == "done"
        out["state"] = "done" if complete else "running"
    except BudgetExceeded:
        out["state"] = "running"
    # Only the final measurement may be reported as a gain: its "better" is tested at its own share of the family
    # rate (bisect_alpha). A half is tested against a false "worse" (a culprit); its "better" is in no family bound,
    # so a half that happened to look faster is never offered as the best combination.
    f = out["final"]
    if f and f.get("metric") and f["state"] == "done" and not f["bad"] and f["metric"].get("verdict") == "better":
        out["best"] = {"id": f["id"], "vars": f["vars"], "topics": f["topics"], "metric": f["metric"]}
    out["culprit_topics"] = [names[c].topic for c in out["culprits"]]
    out["pair_topics"] = [[names[n].topic for n in p] for p in out["pairs"]]
    return out
