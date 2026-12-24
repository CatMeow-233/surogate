"""results.json, best.env and the results page (drawn by the results_page package)."""

from __future__ import annotations

import re
from pathlib import Path

from . import bisection as B
from . import catalog as C
from . import journal as J
from . import utilization as U
from .results_page import render as page

STATUS_ZH = {
    "manual": "需手动",
    "missing_input": "缺少模型或输入",
    "missing_tool": "缺少工具",
    "missing_build": "缺少构建",
    "missing_memory": "主机内存不够",
    "error": "判定出错",
    "pending": "未运行",
    "fail": "正确性未通过",
    "pass": "通过",
    "pass_rerun": "通过（B 侧失败一次、再测通过）",
    "unstable": "B 侧不稳定（一次不通过、再测通过）",
    "unproven": "通过（没有输出比较）",
    "pass_tolerance": "在容差内",
    "pass_within_baseline": "在基线自身差异之内",
}


def build(session, state: str) -> dict:
    cat = session.cat
    exps = []
    not_measured = []
    all_on = [B.bisect(session, e, run=False) for e in session.selected if e.all_on and e.mode == "ab"]
    by_row = {b["row"]: b for b in all_on}
    for e in session.selected:
        c = session.correct(e)
        # an all-on row whose failure did not recur is reported from its bisection's re-measurement of all switches
        rerun = B.row_result(session, e, by_row.get(e.id)) if e.all_on else None
        if rerun:
            c = rerun[0]
        item = {
            "id": e.id,
            "topic": e.topic,
            "title": e.title,
            "source": e.source,
            "mode": e.mode,
            "class": e.cls,
            "workload": e.workload,
            "domain": (cat.workloads.get(e.workload) or {}).get("domain") if e.workload else None,
            "model": e.b.model or e.model,
            "args": list(e.raw.get("args", [])),
            "vars": dict(e.vars),
            "a": {**vars_side(e.a), "drafts": drafts(cat, e, e.a)},
            "b": {**vars_side(e.b), "drafts": drafts(cat, e, e.b)},
            "primary": e.primary,
            "pass": e.pass_text,
            "refute_text": e.refute_text,
            "reads_text": e.reads_text,
            "combines": e.combines,
            "correctness": c,
            "speed": None,
            "checks": {chk["name"]: session.j.done(session.check_step_key(chk, e)) for chk in e.checks},
            "build": session.row_build(e),
        }
        if c["gate"]:
            try:
                an = rerun[1] if rerun else session.analyse(e) if e.mode == "ab" else record_values(session, e)
            except Exception as err:  # noqa: BLE001 - one unreadable experiment must not lose the page
                c = item["correctness"] = {
                    "gate": False,
                    "status": "error",
                    "why": f"内部错误：{type(err).__name__}: {err}",
                }
                an = None
            item["speed"] = an
        reason = None
        if e.mode == "manual":
            reason = "需手动：" + e.manual_reason
        elif not c["gate"] and e.all_on and not (session.j.done(f"capture:{e.id}:A") or {"ok": True}).get("ok"):
            reason = f"默认设置失败，开关没有比较：{c.get('why', '')}"
        elif not c["gate"]:
            reason = f"{STATUS_ZH.get(c['status'], c['status'])}：{c.get('why', '')}"
        elif e.mode == "ab" and (item["speed"]["runs"] - item["speed"]["failed_runs"]) < 2 * session.repeats:
            reason = (
                f"速度与显存只测了 {item['speed']['runs']} 次（需要 {2 * session.repeats} 次）"
                + (
                    f"，失败 {item['speed']['failed_runs']} 次：{item['speed']['errors']}"
                    if item["speed"]["failed_runs"]
                    else ""
                )
                + "；"
                + (
                    "运行失败"
                    if item["speed"]["failed_runs"]
                    else {
                        "running": "会话还在进行",
                        "disk_full": "磁盘空间不够，会话停止",
                        "card_lost": "卡没有响应，会话停止",
                        "budget": "时间预算用完",
                        "interrupted": "被中断",
                        "unfinished": "会话没有正常结束（进程被杀或崩溃）",
                        "crashed": "会话出错停止",
                    }.get(state, "还没有测完")
                )
            )
        if reason:
            not_measured.append({"id": e.id, "reason": reason})
        if e.reads_text:
            item["manual_reads"] = e.reads_text
        if e.all_on:
            item["switches"] = [v.as_dict() for v in e.profile_vars]
            item["excluded"] = list(e.excluded)
            item["profiles"] = [str(n) for n in e.raw.get("profiles", [])]
        exps.append(item)
    from .results_page import view as V

    known = V.builds({"sessions": session.j.data.get("sessions", [])})
    if len(known) > 1:  # the sessions ran on more than one build: every row names the one it was measured on
        for item in exps:
            if item.get("build"):
                item["build_text"] = V.build_text(known.get(item["build"]), item["build"])
    comb = session.combined_summary()
    m = session.j.data.get("machine") or {}
    res = {
        "schema": 1,
        "generated": J.now(),
        "synthetic": bool(session.j.data.get("dry_run")),
        "state": state,
        "catalog": str(cat.path),
        "machine": m,
        "previous_cards": session.j.data.get("previous_cards", []),
        "sessions": session.j.data.get("sessions", []),
        "repeats": session.repeats,
        "budget_s": session.budget_s,
        "alpha": getattr(session, "alpha", None),
        "family_alpha": getattr(session, "family_alpha", None),
        "rows_tested": getattr(session, "rows", None),
        "looks": getattr(session, "looks", None),
        "deciding_looks": getattr(session, "deciding", None),
        "bisect_share": getattr(session, "bisect_share", 0.0),
        "extra_tests": dict(getattr(session, "extra_tests", None) or {}),
        "splits": getattr(session, "splits", None),
        "errors": dict(getattr(session, "errors", {})),
        "skipped_steps": session.skipped,
        "experiments": exps,
        "combined": comb,
        "not_measured": not_measured,
        "quick": bool(getattr(session, "quick", False)),
        "bisections": all_on,
        "utilization": U.collect(
            session.ctx.out,
            session.j.steps,
            session.selected,
            cat,
            m,
            getattr(session, "profile", None)
            or next((s.get("profile") for s in reversed(session.j.data.get("sessions", [])) if s.get("profile")), None),
        ),
    }
    res["best_env"] = best_env(res)
    return res


def vars_side(side) -> dict:
    return {"env": side.env, "args": side.args, "set": side.set, "model": side.model}


DRAFT_FLAGS = ("--draft-tokens", "--num-draft-tokens", "--spec-draft-tokens")


def drafts(cat, e, side) -> int | None:
    """The number of speculative drafts this side's server runs with, or None when it does not draft.

    The server command is the workload's template (its {vars} resolved from the workload, the experiment
    and its matrix values), then the experiment's args, then the side's args; the last flag wins.
    """
    w = cat.workloads.get(e.workload) if e.workload else None
    if not w:
        return None
    mp = {k: str(v) for k, v in {**w.get("vars", {}), **e.vars}.items()}
    argv = [*(w.get("server") or w.get("cmd") or []), *e.raw.get("args", []), *side.args]
    argv = [C.PLACEHOLDER.sub(lambda m: mp.get(m.group(1), m.group(0)), str(a)) for a in argv]
    found = None
    for i, a in enumerate(argv):
        for flag in DRAFT_FLAGS:
            v = (
                argv[i + 1]
                if a == flag and i + 1 < len(argv)
                else a.split("=", 1)[1]
                if a.startswith(flag + "=")
                else None
            )
            if v is not None and re.fullmatch(r"\d+", v):
                found = int(v)
    return found


def record_values(session, e) -> dict:
    spec = session.spec(e, e.a)
    runs = [r for k, r in session.j.steps.items() if k.startswith(f"record:{e.id}:") and r.get("spec") == spec]
    return {
        "record": True,
        "runs": len(runs),
        "failed_runs": sum(1 for r in runs if not r.get("ok")),
        "values": [r.get("values") for r in runs if r.get("ok")],
        "errors": [r.get("error") for r in runs if not r.get("ok")],
    }


def best_env(res: dict) -> str:
    m = res["machine"].get("gpu", {})
    lines = []
    if res["synthetic"]:
        lines.append("# 合成数据（dry-run，假的可执行文件）：这些数字不是显卡的测量，不要使用这份文件。")
    lines.append(f"# fork/dev card 生成于 {res['generated']}")
    lines.append(
        f"# 显卡：{m.get('name', '未知')} {m.get('uuid', '')}，驱动 {m.get('driver_version', '?')}，"
        f"功率上限 {m.get('power.limit [W]', m.get('power.limit', '?'))}"
    )
    lines.append("# 只含在这张卡上证明结果逐位相同且更快、并在合并运行中再次对基线确认过的开关。")
    if res.get("quick"):
        lines.append(
            "# 快速会话（--quick）：ALL-* 行只回答“全部开关一起打开”的总效果，不做单项与合并运行，所以这里不导出任何开关；"
            "手动使用的设置在 fork/card/profiles/*.env，一次完整会话（fork/dev card run）的 best.env 取代它们。"
        )
    comb = res["combined"]
    final = comb.get("final")
    if final:
        lines.append("# 合并运行确认：" + "、".join(final["members"]))
        for k, v in sorted(final["env"].items()):
            lines.append(f"export {k}={v}")
        unmeasured = sorted(
            {u for w in comb.get("winners", []) if w["id"] in final["members"] for u in w.get("unmeasured", [])}
        )
        if unmeasured:
            lines.append(
                "# 同一开关的这些实验没有运行（缺少输入、构建或只能手动），不是反证也不是证明：" + "、".join(unmeasured)
            )
    else:
        if comb.get("winners"):
            lines.append("# 合并运行没有确认任何组合（或尚未完成），因此不导出任何开关。")
        elif comb.get("blocked"):
            lines.append("# 更快的开关都被同一开关的其他实验否定（见下面的注释），因此不导出任何开关。")
        else:
            lines.append("# 没有开关同时满足：逐位相同、更快、对照组为默认设置。")
    for w in comb.get("blocked", []):
        why = "；".join(f"{a['id']}：{a['why']}" for a in w["against"])
        lines.append(f"# 不导出 {w['id']}（" + " ".join(f"{k}={v}" for k, v in w["env"].items()) + f"）：{why}")
    for w in comb.get("default_kept", []):
        lines.append(f"# 默认已开启并在这张卡上确认更快：{w['id']}（保持默认，不需要导出）")
    mem = [
        x
        for x in res["experiments"]
        if x.get("speed")
        and not x["speed"].get("record")
        and x["correctness"].get("status") == "pass"
        and x["correctness"].get("identical")
        and any(
            mv.get("kind") in ("memory", "capacity") and mv.get("verdict") == "better"
            for mv in x["speed"]["metrics"].values()
        )
    ]
    for x in mem:
        env = " ".join(f"{k}={v}" for k, v in x["b"]["env"].items())
        extra = " " + " ".join(x["b"]["args"]) if x["b"]["args"] else ""
        lines.append(f"# 结果相同、显存或容量更好（不因此导出）：{x['id']}：{env}{extra}")
    return "\n".join(lines) + "\n"


def write(out: Path, res: dict) -> None:
    """Every file atomically (a full disk keeps the old one whole); best.env last, after results.json and the page
    it belongs to were written, because the owner sources it."""
    J.write_json(out / "results.json", res)
    J.write_text(out / "index.html", page(res))
    J.write_text(out / "best.env", res["best_env"])
