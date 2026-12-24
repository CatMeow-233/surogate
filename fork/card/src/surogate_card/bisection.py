"""Bisection of an all-on row (ALL-*) that failed its correctness or was not better than the default.

The trigger: the row's correctness failed (B's outputs differ from A's, or a B run failed), or its correctness
passed and its speed series is complete but its primary metric is not judged better, a refute rule holds or a
speed run failed. A row whose A side (the default) failed is not bisected: the baseline has to work first.

The search halves the row's switches (in the order of the profile files):
  - a node is a subset of the switches, run against the row's own A: correctness first (one capture of B,
    compared with the row's A capture, or with A and A2 for training series), then, when the row was not
    better, its speed series (A B B A, the row's repeats);
  - a node checks the row's lines that show a switch took effect (b_expect, b_reject, b_effect) when it holds the
    switch they belong to (text_lines); a node is bad when its correctness fails (reason "effect" when only those
    lines fail), or when (speed) the same B run fails twice (reason "crash": nothing was measured, the page says the
    switch failed when on), its primary metric is worse or a refute rule holds on a metric whose verdict passed the
    test (worse or better, see stats.py). Each failed B run is retried once (retry:<node>:<i>:B); when the retry
    passes, the failed run runs again in its place and the series continues (rerun_b), so the node is judged on a
    complete series; the row's own failed B speed runs are handled the same way before anything is split. A failed
    run of the node's A side (the row's default; Session.health has already run it once more) says nothing about
    the switches: the node stays open, without a split, until --retry-failed measures it again. A speed series is
    judged only once it is finished as planned (Session.series_done): one stopped between looks or inside a round
    stays open;
  - both halves of a bad set are evaluated and every bad half is halved again, down to single switches: the
    culprits. When neither half is bad:
      correctness: the switches fail only together, and a pair search follows (see pair()): the first half
      plus a growing prefix of the second names the switch x that completes the failure, then a growing
      prefix of the first half plus that prefix names its partner y, and {y, x} alone is checked. A pair that
      fails alone is recorded in `pairs`; otherwise the set stays in `unexplained` (more than two switches act
      together) with the switches found in `involved`. Either way x is dropped from the set to try next;
      speed: no half is measurably slower, so no single switch explains it; the set is recorded as unexplained;
    a row of a single switch is that switch's own measurement: the switch is the cause only when the row is bad
    (correctness, captured once more and failing again; a failed B run, twice; worse, a decided refute rule); a row
    that is only not better records it in `in_noise`;
  - a correctness failure that does not recur when the set is captured once more names no switch and drops none
    (`not_reproduced`); when it was an output difference or an effect line, not a failed run, the set is also in
    `unstable`: B is not shown stable, which is not noise. The final step then measures all switches, and the row is
    reported from it (row_result);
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
import sys
from dataclasses import replace

from . import catalog as C
from . import stats as S

STATES = ("not_needed", "waiting", "baseline", "running", "done")


def node_id(row: C.Experiment, names: list[str]) -> str:
    h = hashlib.sha1(json.dumps(sorted(names)).encode()).hexdigest()[:8]
    return f"bisect-{row.id}-{h}"


def text_lines(row: C.Experiment, subset: list, cat: C.Catalog | None = None) -> dict:
    """The row's b_expect, b_reject and b_effect lines that a node with `subset` on must pass.

    A line belongs to the switch whose own catalog row (one switch on, the same value) has the same line: T113's
    lines in ALL-lora-fp8-8b are those of T113-fp8-8b. A line no such row has belongs to the switches the row's other
    lines belong to, or to all of the row's switches. A node checks a line only when it holds every switch the line
    belongs to: a node without the switch cannot print its line, and a decline of the switch must fail every set that
    holds it, or a lasting decline would pass the bisection as a failure that did not recur."""
    items = (
        [("b_expect", p, p) for p in row.b_expect]
        + [("b_reject", p, p) for p in row.b_reject]
        + [("b_effect", x, x["on"]) for x in row.b_effect]
    )
    owners = {}
    for _, _, pat in items:
        found = set()
        for e in cat.experiments if cat is not None else []:
            if e.all_on or e.profile_vars or e.mode != "ab":
                continue
            pats = set(e.b_expect) | set(e.b_reject) | {x["on"] for x in e.b_effect}
            if pat not in pats:
                continue
            found |= {v.name for v in row.profile_vars if e.b.env.get(v.name) == v.value != e.a.env.get(v.name)}
        owners[pat] = found
    known = set().union(*owners.values()) if owners else set()
    every = {v.name for v in row.profile_vars}
    held = {v.name for v in subset}
    out = {"b_expect": [], "b_reject": [], "b_effect": []}
    for kind, item, pat in items:
        if (owners[pat] or known or every) <= held:
            out[kind].append(item)
    return out


def node(row: C.Experiment, subset: list, cat: C.Catalog | None = None) -> C.Experiment:
    """The row with only `subset` of its profile switches on its B side (anything else of B kept), and the row's
    lines that show a switch took effect for the switches it holds (text_lines)."""
    names = {v.name for v in row.profile_vars}
    env = {k: v for k, v in row.b.env.items() if k not in names}
    env.update({v.name: v.value for v in subset})
    return replace(
        row,
        id=node_id(row, [v.name for v in subset]),
        b=C.Side(env=env, args=list(row.b.args), set=dict(row.b.set), model=row.b.model),
        checks=[],
        check_env_b={},
        **text_lines(row, subset, cat),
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


def _correct(
    sess, row: C.Experiment, n: C.Experiment, run: bool, repeat: bool = False, again: str | None = ":repeat"
) -> dict:
    """The node's correctness against the row's A capture (and A2 for series). repeat: the second capture of the
    set (capture:<node>:B<again>), taken when its first B run failed or before a pair search. The final step has its
    own second capture (":final-repeat"), never the record of the set's earlier repeat; again=None: a failed first
    capture is not captured once more (the set failed once already, this is its second failure)."""
    a = sess.capture(row, "A")
    if a is None or not a.get("ok"):
        return {"gate": False, "status": "pending", "why": "A 侧的对照运行没有完成"}
    tag = (again or ":repeat") if repeat else ""
    key = f"capture:{n.id}:B{tag}"
    spec_b = sess.spec(n, n.b)
    if run:
        sess.step(key, lambda: sess.runner.run(key, n, n.b, "B", "capture", None), sess.estimate(row), n, spec_b)
    b = sess.done(key, spec_b)
    if b is not None and not same_build(b, a):
        b = None  # measured on another build than the row's A: not compared with it
    if b is None:
        return {"gate": False, "status": "pending", "why": "对照运行未完成"}
    if b.get("ok"):
        why = sess.effect_failure(n, b)
        if why:
            return {"gate": False, "status": "fail", "why": why, "effect": True}
    if not b.get("ok"):
        if not repeat and again:
            # One failed start (a port in use, a client timeout) must not name a switch: the set runs once more, and
            # only a second failure counts.
            second = _correct(sess, row, n, run, True, again)
            if second["status"] != "fail" or not second.get("crashed"):
                return {**second, "not_reproduced": second["status"] != "pending"} if second["gate"] else second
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


def failed_b(sess, n: C.Experiment) -> list[tuple[str, dict]]:
    """The failed B runs of n's speed series (as analyse() counts them: this spec, the row's build)."""
    want = sess.spec(n, n.b)
    rb = sess.row_build(n)
    return [
        (k, r)
        for k, r in sess.j.steps.items()
        if k.startswith(f"speed:{n.id}:")
        and r.get("side") == "B"
        and not r.get("ok", True)
        and r.get("spec") == want
        and (rb is None or r.get("build") in (None, rb))
    ]


def rerun_b(sess, row: C.Experiment, n: C.Experiment, run: bool) -> str | None:
    """After a failed B speed run of n (a set, or the row itself): "crash" when a run failed again (on its retry, or
    when it ran again in its place), "pending" while a step is missing, None when no failed B run is left (each
    failure was replaced and the series continued).

    Each failed run is treated on its own: it is retried once outside the series (retry_b, its own key). When the
    retry passes, the failure did not recur: the failed run runs once more in its place (Session.redo, the same key
    and place in the A B B A order) and the series continues as planned, so the set is judged from a complete series
    like any other. Another run of the series that fails later gets its own retry; only the same run failing twice
    is a crash. Whether a run is repeated depends only on its failure, never on a measured value."""
    done: set[str] = set()  # the runs replaced in this call
    while True:
        if sess.analyse(n)["failed_a"]:
            return None  # the default failed: the caller keeps the node open
        fails = failed_b(sess, n)
        if not fails:
            return None
        if any("redone" in r or k in done for k, r in fails):
            return "crash"  # a run that replaced a failure failed as well: the same run failed twice
        for key, _ in fails:
            again = retry_b(sess, row, n, key, run)
            if again is None:
                return "pending"
            if not again.get("ok"):
                return "crash"
        if not run:
            return "pending"  # the failed run has not been replaced yet: a resume does it
        keys = {k for k, _ in fails}
        print(
            f"fork/dev card: {n.id} 的 B 侧速度运行 {'、'.join(sorted(keys))} 失败了一次，再跑一次通过；"
            "失败的那次在原位重跑，这一串接着测完。",
            file=sys.stderr,
        )
        done |= keys
        sess.redo |= keys
        try:
            sess.speed(n)
        finally:
            sess.redo -= keys


def recovered(sess, n: C.Experiment) -> int:
    """How many runs of n's speed series replaced a failure that did not recur (rerun_b)."""
    want = sess.spec(n, n.b)
    return sum(
        1
        for k, r in sess.j.steps.items()
        if k.startswith(f"speed:{n.id}:") and "redone" in r and r.get("ok", True) and r.get("spec") == want
    )


def retry_key(key: str) -> str:
    """The retry of the failed speed run `key` (speed:<id>:<i>:B -> retry:<id>:<i>:B): one per failed run."""
    return "retry:" + key.split(":", 1)[1]


def retry_b(sess, row: C.Experiment, n: C.Experiment, key: str, run: bool) -> dict | None:
    """One more B speed run of a set whose B speed run `key` failed (retry_key, outside the series): None while it is
    pending, else its record. A failure that does not happen again names no switch."""
    rk = retry_key(key)
    spec_b = sess.spec(n, n.b)
    if run:
        sess.step(rk, lambda: sess.runner.run(rk, n, n.b, "B", "speed"), sess.estimate(row), n, spec_b)
    r = sess.done(rk, spec_b)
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
    again: str | None = ":repeat",
) -> dict:
    n = node(row, subset, sess.cat)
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
    c = _correct(sess, row, n, run, repeat, again)
    out["correct"] = {k: c.get(k) for k in ("gate", "status", "why", "identical")}
    if c.get("not_reproduced"):
        out["not_reproduced"] = "capture"
    if c["status"] == "pending":
        out["state"] = "pending"
        return out
    if not c["gate"]:
        out.update(bad=True, reason="crash" if c.get("crashed") else "effect" if c.get("effect") else "correctness")
        return out
    if not speed:
        return out
    if run:
        sess.speed(n)
    an = sess.analyse(n)
    state = None
    if an["failed_b"] and not an["failed_a"]:
        # each failed run is retried; a failure that did not recur is replaced and the series continues (rerun_b)
        state = rerun_b(sess, row, n, run)
        an = sess.analyse(n)
    if state != "crash" and recovered(sess, n):
        out["not_reproduced"] = "speed"
        out["recovered"] = recovered(sess, n)
    pm = an["metrics"].get(row.primary)
    out["metric"] = pm
    out["runs"], out["failed_runs"], out["outcome"] = an["runs"], an["failed_runs"], an["outcome"]
    if an["failed_a"]:
        # The node's A is the row's default: its failure says nothing about the node's switches. The node stays
        # open (no split, no culprit); --retry-failed runs the failed step again.
        out.update(state="pending", baseline_failed=an["failed_a"])
    elif state == "pending":
        out["state"] = "pending"
    elif state == "crash":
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
        # of those, the sets whose outputs (or effect lines) differed once and not on the second capture: B is not
        # shown stable, which is not noise (a race a switch adds looks like this); only a failed start is transient
        "unstable": [],
        "final": None,
        # sets whose failure did not recur on the repeat but did again on the final step (two failures in three)
        "recurred": [],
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
            row_reason = (
                "crash"
                if str(c.get("why", "")).startswith("B 侧运行失败")
                else "effect"
                if c.get("effect")
                else "correctness"
            )
        else:
            row_reason = "crash" if out["row_crashed"] else "worse"
        reason_of = {tuple(v.name for v in row.profile_vars): row_reason}
        if speed and out["row_crashed"]:
            # The row's own B speed run failed: retried before anything is split or named. A failure that did not
            # recur is replaced and the row's series continues (rerun_b); the row is then judged anew.
            st = rerun_b(sess, row, row, run)
            if st is None and not sess.analyse(row)["failed_b"]:
                return bisect(sess, row, run)
            if st == "pending":
                frontier, complete = [], False

        def repeat(s: list) -> dict | None:
            """The whole set s captured once more (capture:<node>:B:repeat); None while it is pending."""
            r = _evaluate(sess, row, s, False, run, "repeat", worse, repeat=True)
            r["parent"] = [v.name for v in s]
            out["steps"].append(r)
            if r["state"] == "pending":
                return None
            if not r["bad"]:
                out["not_reproduced"].append([v.name for v in s])
                if reason_of.get(tuple(v.name for v in s), row_reason) != "crash":
                    out["unstable"].append([v.name for v in s])
            return r

        while frontier:
            s = frontier.pop(0)
            if len(s) == 1:
                # A single switch is the cause only when a measurement found it bad: every set put on the
                # frontier after a split was; the row itself only when it is bad, not merely not better.
                if len(row.profile_vars) == 1 and not row_bad:
                    out["in_noise"].append(s[0].name)
                elif len(row.profile_vars) == 1 and not speed:
                    # the row's only switch: its failed capture is the one measurement of it, so the row is captured
                    # once more first (as a set whose halves pass is); only a second failure names it
                    r = repeat(s)
                    if r is None:
                        complete = False
                        break
                    if r["bad"]:
                        out["culprits"].append(s[0].name)
                        out["culprit_reasons"][s[0].name] = r["reason"]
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
                r = repeat(s)
                if r is None:
                    complete = False
                    break
                if not r["bad"]:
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
                held = {v.name for v in rest}
                # The final step has its own captures (never the earlier repeat's record). A set that holds a set
                # whose failure did not recur is not given another chance: its failure here is that set's second.
                twice = [x for x in out["not_reproduced"] if set(x) <= held]
                r = _evaluate(sess, row, rest, True, run, "final", again=None if twice else ":final-repeat")
                out["final"] = r
                complete = r["state"] == "done"
                if complete and twice and kind == "correctness" and r["correct"]["gate"] and r["reason"] == "crash":
                    # The final capture passed but a B speed run failed again on its retry: B with these switches
                    # failed twice more, so a first failure that was a failed run (not an output difference) did
                    # recur. A final step that is only slower (or refuted) is a speed result, never a recurrence.
                    twice = [x for x in twice if x not in out["unstable"]]
                elif not (complete and not r["correct"]["gate"] and kind == "correctness"):
                    twice = []
                if twice:
                    # The final step failed again: the failure recurred, the sets are no longer "did not recur"; a
                    # row of one switch names it. Otherwise row_result reports the row from the final step.
                    out["not_reproduced"] = [x for x in out["not_reproduced"] if x not in twice]
                    out["unstable"] = [x for x in out["unstable"] if x not in twice]
                    out["recurred"] = twice
                    if len(row.profile_vars) == 1:
                        out["culprits"].append(rest[0].name)
                        out["culprit_reasons"][rest[0].name] = r["reason"]
        out["state"] = "done" if complete else "running"
    except BudgetExceeded:
        out["state"] = "running"
    # Only the final measurement may be reported as a gain: its "better" is tested at its own share of the family
    # rate (bisect_alpha). A half is tested against a false "worse" (a culprit); its "better" is in no family bound,
    # so a half that happened to look faster is never offered as the best combination.
    # A set whose outputs differed once (unstable) is not shown identical: nothing of it is offered as best.
    f = out["final"]
    if (
        f
        and f.get("metric")
        and f["state"] == "done"
        and not f["bad"]
        and f["metric"].get("verdict") == "better"
        and not out["unstable"]
    ):
        out["best"] = {"id": f["id"], "vars": f["vars"], "topics": f["topics"], "metric": f["metric"]}
    out["culprit_topics"] = [names[c].topic for c in out["culprits"]]
    out["pair_topics"] = [[names[n].topic for n in p] for p in out["pairs"]]
    return out


def row_result(sess, row: C.Experiment, b: dict | None) -> tuple[dict, dict | None] | None:
    """The correctness and speed of an all-on row whose correctness failure did not recur: its bisection captured the
    whole set again (it passed) and measured all of its switches once more (the final step, correctness and speed,
    with captures of its own; a failure there is the set's second, bisect() records it in `recurred` and this row is
    not cleared). "pass_rerun" when the first failure was a failed run: the row is reported from the final step,
    with the first failure kept as a note. "unstable" when B's outputs (or effect lines) failed once and passed the
    second time: B is not shown identical, so the row does not pass (gate false, no speed: the final step's speed is
    in the bisection only, as information). None for any other row."""
    if not b or b.get("kind") != "correctness" or b.get("state") != "done" or not b.get("not_reproduced"):
        return None
    f = b.get("final") or {}
    fc = f.get("correct") or {}
    if f.get("state") != "done" or not fc.get("gate") or set(f.get("vars") or []) != {v.name for v in row.profile_vars}:
        return None
    first = sess.correct(row)
    unstable = bool(b.get("unstable"))
    common = {
        "first": {k: first.get(k) for k in ("status", "why", "detail")},
        "measured_by": f.get("id"),
        "effect_checked": bool(row.b_expect or row.b_effect),
    }
    if unstable:
        why = (
            f"第一次不通过（{first.get('why', '')}），整组再对照一次与复测通过：B 侧不稳定，逐位相同没有得到证明，"
            "所以不测这一行的速度（二分里复测的速度只作参考）"
        )
        return {**fc, "gate": False, "status": "unstable", "why": why, **common}, None
    why = f"第一次 B 侧运行失败（{first.get('why', '')}），整组再测一次与复测都通过：失败没有重现"
    c = {**fc, "gate": True, "status": "pass_rerun", "why": why + "；速度来自二分里全部开关的复测", **common}
    return c, sess.analyse(node(row, list(row.profile_vars), sess.cat))
