"""What the results page says, derived from results.json. No HTML here: sections.py and charts.py draw it.

Every value the page shows is read from results.json or derived from its numbers (a ratio, a sign, a
count); nothing is assumed. The functions accept partial results (an interrupted session, an empty
selection, results.json of an older version without "domain").
"""

from __future__ import annotations

import math
import re
import shlex

from .fmt import bare, finite, gib, num, pct

FAMILIES = (("serve", "服务"), ("train", "训练"), ("other", "其他"))
FAMILY_ZH = dict(FAMILIES)
TRAIN_WORKLOADS = ("sft", "grpo", "exp-train")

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
# an all-on row reported from its bisection's re-measurement (bisection.row_result): what the row's state must add
RERUN_ZH = {"pass_rerun": "B 侧失败一次、再测通过", "unstable": "B 侧输出不稳定，逐位相同没有得到证明"}
NOT_RUN = ("manual", "missing_input", "missing_tool", "missing_build", "missing_memory", "pending")
VERDICT_WORDS = {
    "speed": ("更快", "更慢"),
    "memory": ("更省", "更费"),
    "capacity": ("更大", "更小"),
    "quality": ("更好", "更差"),
    "info": ("更高", "更低"),
}
OUTCOME_ZH = {
    "confirmed": "证实",
    "refuted": "否定",
    "undecided": "未定",
    "within_bound": "中位数在预期的界内（未经检验，不算证实）",
    "refute_untested": "中位数越过否定的界（未经检验，不算否定）",
}
CLASS_ZH = {"identical": "逐位相同", "tolerance": "容差内", "different": "结果不同"}
STATE_ZH = {
    "done": "完成",
    "interrupted": "被中断（可续跑）",
    "budget": "时间预算用完（可续跑）",
    "disk_full": "磁盘空间不够（腾出空间后可续跑）",
    "card_lost": "卡没有响应，会话停止（重启机器后先重新设置功率上限与时钟锁定，再用同样的命令续跑；之后失败的步骤没有记录，会重测）",
    "running": "进行中",
    "unfinished": "没有正常结束（进程被杀、崩溃或断电，可续跑）",
    "crashed": "出错停止（错误信息在终端或日志里，可续跑）",
    "unknown": "结束状态没有记录（旧版本的会话，可续跑）",
}
ALL_PREFIX = "ALL-"


# -- small accessors -----------------------------------------------------------------------------


def builds(res: dict) -> dict[str, dict]:
    """Build id -> the build identity a session recorded (machine.build_identity), in session order."""
    out: dict[str, dict] = {}
    for sx in res.get("sessions") or []:
        b = sx.get("build") or {}
        if b.get("id"):
            out.setdefault(b["id"], b)
    return out


def build_text(b: dict | None, bid: str | None = None) -> str:
    if not b:
        return f"构建 {bid}" if bid else "—"
    dirty = f"，{b['git_dirty_files']} 个未提交的已跟踪文件" if b.get("git_dirty_files") else ""
    return f"提交 {(b.get('git_head') or '?')[:12]}{dirty}（构建 {b.get('id')}）"


def family(x: dict) -> str:
    d = x.get("domain")
    if d in ("serve", "train"):
        return d
    if d:
        return "other"
    w = x.get("workload") or ""
    if w.startswith("serve") or w == "engine-cli":
        return "serve"
    return "train" if w in TRAIN_WORKLOADS else "other"


def is_ab(x: dict) -> bool:
    sp = x.get("speed")
    return bool(sp) and not sp.get("record") and isinstance(sp.get("metrics"), dict)


def primary(x: dict) -> dict | None:
    return x["speed"]["metrics"].get(x.get("primary")) if is_ab(x) else None


def verdict_word(m: dict | None) -> str:
    if not m:
        return "—"
    good, bad = VERDICT_WORDS.get(m.get("kind", "info"), ("更好", "更差"))
    return {"better": good, "worse": bad}.get(m.get("verdict"), "未定")


def verdict(m: dict | None) -> str:
    """better | worse | undecided; anything else (missing data) is undecided."""
    v = (m or {}).get("verdict")
    return v if v in ("better", "worse") else "undecided"


def gain_range(m: dict) -> tuple[float, float] | None:
    """B's min and max as gains against A's median (positive is better), or None."""
    a, b = m.get("a"), m.get("b")
    if not a or not b or not finite(a.get("median")) or not a["median"]:
        return None
    if not finite(b.get("min")) or not finite(b.get("max")):
        return None
    s = -1 if m.get("better") == "lower" else 1
    lo = s * (b["min"] - a["median"]) / abs(a["median"])
    hi = s * (b["max"] - a["median"]) / abs(a["median"])
    return (min(lo, hi), max(lo, hi)) if finite(lo) and finite(hi) else None


def comparable(m: dict | None) -> bool:
    return bool(m) and finite(m.get("gain")) and gain_range(m) is not None and m.get("better") != "none"


def why_not_comparable(m: dict | None) -> str:
    if not m:
        return "没有读到主指标"
    label = m.get("label", "")
    sp = " " if label[:1].isascii() else ""  # a space between Chinese and a Latin label
    if m.get("better") == "none":
        return "只记录，没有优劣方向"
    if not m.get("a") and not m.get("b"):
        return f"两侧都没有读到{sp}{label}"
    if not m.get("a"):
        return f"A 侧没有读到{sp}{label}"
    if not m.get("b"):
        return f"B 侧没有读到{sp}{label}"
    if "gain" not in m:
        return m.get("why") or "样本不足"
    if not finite(m.get("gain")):
        return f"A 的{label}为 0，变化不是有限的比例"
    return m.get("why", "")


def side_text(side: dict | None) -> str:
    side = side or {}
    parts = [f"{k}={v}" for k, v in (side.get("env") or {}).items()] + list(side.get("args") or [])
    parts += [f"{k}: {v}" for k, v in (side.get("set") or {}).items()]
    if side.get("model"):
        parts.append(f"模型 {side['model']}")
    return " ".join(parts) or "默认"


SPACE = ("memory", "capacity")


def is_host_metric(name: str) -> bool:
    """Host RAM (host_peak_mib under /usr/bin/time), not video memory: drawn apart, never a VRAM figure."""
    return name.startswith("host")


def count(v) -> int:
    """A run count from a file: anything but a non-negative integer is 0."""
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0


def start_runs(s: dict | None) -> tuple[int, int]:
    """(runs that started, runs) of one side of the metric "started" (1 started, 0 refused)."""
    if not s:
        return 0, 0
    vals = [v for v in (s.get("values") or []) if finite(v)]
    if not vals and finite(s.get("median")):
        vals = [s["median"]]
    return sum(1 for v in vals if v >= 1), count(s.get("n")) or len(vals)


def unstarted(x: dict) -> list[str]:
    """The sides ("A", "B") of an experiment that did not start in every run."""
    m = (x["speed"]["metrics"] or {}).get("started") if is_ab(x) else None
    out = []
    for side in ("a", "b"):
        s = (m or {}).get(side)
        if s:
            ok, n = start_runs(s)
            if ok < n:
                out.append(side.upper())
    return out


def start_text(m: dict) -> str:
    """A 0/3 → B 3/3: the metric "started" in words, never as a percentage (A = 0 has no ratio)."""
    (ao, an), (bo, bn) = start_runs(m.get("a")), start_runs(m.get("b"))
    return f"A {ao}/{an} 次启动 → B {bo}/{bn} 次启动"


def not_comparable_because(x: dict, name: str) -> str:
    """Why a metric of x cannot be compared although numbers exist: a side that did not start every run
    leaves the residue of a failed start (an nvidia-smi peak, no KV pool), not a measurement."""
    if name == "started":
        return ""
    sides = unstarted(x)
    if not sides:
        return ""
    return f"{'、'.join(sides)} 侧没有每次都启动，不可比"


def is_all_on(x: dict) -> bool:
    """An all-on row (ALL-*): every switch of a workload against the default; drawn in its own section."""
    return str(x.get("id", "")).startswith(ALL_PREFIX)


def experiments(res: dict) -> list[dict]:
    """The single-switch experiments; the all-on rows are left to all_on() (and the full table)."""
    return [x for x in res.get("experiments") or [] if not is_all_on(x)]


def all_experiments(res: dict) -> list[dict]:
    return list(res.get("experiments") or [])


def by_id(res: dict) -> dict[str, dict]:
    return {x["id"]: x for x in experiments(res)}


def exported(res: dict) -> list[str]:
    final = (res.get("combined") or {}).get("final")
    return list(final["members"]) if final else []


# -- counts and states --------------------------------------------------------------------------


def counts(res: dict) -> dict:
    xs = experiments(res)
    c = {"selected": len(xs), "ab": 0, "better": 0, "worse": 0, "undecided": 0, "fail": 0, "not_run": 0, "record": 0}
    for x in xs:
        st = (x.get("correctness") or {}).get("status")
        if st == "fail":
            c["fail"] += 1
        elif x.get("mode") == "manual" or st in NOT_RUN:
            c["not_run"] += 1
        elif is_ab(x):
            c["ab"] += 1
            c[verdict(primary(x))] += 1
        elif x.get("speed") and x["speed"].get("record"):
            c["record"] += 1
    c["not_measured"] = len(res.get("not_measured") or [])
    return c


def state_notes(res: dict) -> list[str]:
    """What an interrupted or budget-limited session is still missing (empty when the session is done)."""
    state = res.get("state", "done")
    xs = experiments(res)
    pending = [x["id"] for x in xs if (x.get("correctness") or {}).get("status") == "pending"]
    short_series = [
        x["id"]
        for x in xs
        if is_ab(x)
        and not count(x["speed"].get("failed_runs"))
        and count(x["speed"].get("runs")) < 2 * int(res.get("repeats") or 3)
        and (x.get("correctness") or {}).get("gate")
    ]
    rounds = (res.get("combined") or {}).get("rounds") or []
    combined_open = bool(rounds) and not rounds[-1].get("complete", True)
    notes = []
    if state == "running":
        notes.append("会话进行中：这一页在每一行测完之后重写，结束时再写一次。")
    elif state != "done":
        notes.append(f"会话{STATE_ZH.get(state, state)}：用同样的命令再运行一次即可续跑，已完成的步骤保留。")
    if pending:
        notes.append(
            f"{len(pending)} 个实验还没有跑正确性检查：" + "、".join(pending[:4]) + ("等" if len(pending) > 4 else "")
        )
    if short_series:
        notes.append(
            f"{len(short_series)} 个实验的速度与显存没有测完（少于每侧 {res.get('repeats') or 3} 次，判为未定）："
            + "、".join(short_series[:4])
            + ("等" if len(short_series) > 4 else "")
        )
    if combined_open:
        notes.append("合并运行没有完成，best.env 因此不导出任何开关。")
    elif state != "done" and not rounds and any(verdict(primary(x)) == "better" for x in xs if is_ab(x)):
        notes.append("合并运行还没有开始，best.env 因此不导出任何开关。")
    return notes


def problems(res: dict) -> dict:
    xs = experiments(res)
    comb = res.get("combined") or {}
    return {
        "fail": [
            {"id": x["id"], "title": x.get("title", ""), "why": (x.get("correctness") or {}).get("why", "")}
            for x in xs
            if (x.get("correctness") or {}).get("status") == "fail"
        ],
        "failed_runs": [
            {
                "id": x["id"],
                "n": count(x["speed"]["failed_runs"]),
                "errors": [e for e in x["speed"].get("errors") or [] if e],
            }
            for x in xs
            if x.get("speed") and count(x["speed"].get("failed_runs"))
        ],
        "blocked": [
            {"id": w["id"], "why": "；".join(f"{a['id']}：{a['why']}" for a in w.get("against", []))}
            for w in comb.get("blocked", [])
        ],
        "contended": [
            {"id": x["id"], "n": count(x["speed"]["contended_runs"])}
            for x in xs
            if is_ab(x) and count(x["speed"].get("contended_runs"))
        ],
    }


# -- the finding: hero rows, family figures, headline ------------------------------------------------


def hero(res: dict) -> dict:
    """The rows of the first chart: baseline against the best combination per workload.

    source: "combined" (the confirmed round), "unconfirmed" (the last round, not confirmed), "single"
    (no combined run: the single switches judged better) or "none" (nothing better: the largest changes).
    """
    comb = res.get("combined") or {}
    rounds = comb.get("rounds") or []
    ids = by_id(res)
    rows, source, members = [], "none", []
    pick = next((r for r in rounds if r.get("confirmed")), None) or (rounds[-1] if rounds else None)
    if pick is not None:
        source = "combined" if pick.get("confirmed") and comb.get("final") else "unconfirmed"
        members = list(pick.get("members") or [])
        for g in pick.get("groups") or []:
            m = g.get("metric")
            if not _drawable(m):
                continue
            x = ids.get(g.get("experiment"), {})
            rows.append(_hero_row(x, m, g.get("role", "winner"), g.get("confirmed"), combined=True))
    if not rows:
        singles = sorted((x for x in experiments(res) if _faster(x)), key=lambda x: -primary(x)["gain"])
        if singles:
            source, members = "single", []
            rows = [_hero_row(x, primary(x), "single", None) for x in singles[:8]]
        else:
            source = "none"
            biggest = sorted(
                (
                    x
                    for x in experiments(res)
                    if comparable(primary(x)) and primary(x).get("kind") == "speed" and _drawable(primary(x))
                ),
                key=lambda x: -abs(primary(x)["gain"]),
            )
            rows = [_hero_row(x, primary(x), "single", None) for x in biggest[:6]]
    units: dict[tuple, list] = {}
    order = {f: i for i, (f, _) in enumerate(FAMILIES)}
    for r in sorted(rows, key=lambda r: order.get(r["family"], 9)):
        units.setdefault((r["family"], r["unit"], r["better"]), []).append(r)
    blocks = []
    for (fam, unit, better), rs in units.items():
        top = max(max(s["max"] for s in (r["a"], r["b"]) if s) for r in rs)
        blocks.append({"family": fam, "unit": unit, "better": better, "rows": rs, "max": top})
    return {
        "source": source,
        "members": members,
        "blocks": blocks,
        "rows": rows,
        "a_default": all(r["a_default"] for r in rows),
    }


def _drawable(m: dict | None) -> bool:
    """A metric whose medians and ranges are numbers on both sides (a bar needs them)."""
    if not m:
        return False
    for s in (m.get("a"), m.get("b")):
        if not s or not all(finite(s.get(k)) for k in ("median", "min", "max")):
            return False
    return True


def _faster(x: dict) -> bool:
    """A single experiment whose primary metric is a speed judged better."""
    m = primary(x)
    if count((x.get("speed") or {}).get("failed_runs")):
        return False  # a series that stopped at a failed run is never a gain
    return comparable(m) and m.get("kind") == "speed" and verdict(m) == "better" and _drawable(m)


def _hero_row(x: dict, m: dict, role: str, confirmed, combined: bool = False) -> dict:
    a_text = "默认" if combined else side_text(x.get("a"))
    return {
        "id": x.get("id", ""),
        "model": x.get("model") or "",
        "family": family(x) if x else "other",
        "class": x.get("class", ""),
        "title": x.get("title", ""),
        "label": m.get("label", ""),
        "kind": m.get("kind", "speed"),
        "unit": m.get("unit", ""),
        "better": m.get("better", "higher"),
        "a": m.get("a"),
        "b": m.get("b"),
        "gain": m.get("gain"),
        "verdict": verdict(m),
        "word": verdict_word(m),
        "role": role,
        "confirmed": confirmed,
        "a_default": a_text == "默认",
        "a_text": a_text,
    }


# Figures come from results that keep the output: "different" changes what is computed (a quality switch),
# so its speed or memory is a trade, not a finding; "tolerance" is shown with its class named.
FIGURE_CLASSES = ("identical", "tolerance", "", None)


def _class_note(cls) -> str:
    return "" if cls in ("identical", "", None) else f"目录归为“{CLASS_ZH.get(cls, cls)}”"


def _join(*parts: str) -> str:
    return "；".join(p for p in parts if p)


def family_figures(res: dict, hero_view: dict | None = None) -> list[dict]:
    """One large figure per family: serving, training, memory. Every figure says where it comes from."""
    hv = hero_view or hero(res)
    final = set(exported(res))
    out = []
    for fam in ("serve", "train"):
        fam_xs = [x for x in experiments(res) if family(x) == fam and is_ab(x)]
        cands = [
            r
            for r in hv["rows"]
            if r["family"] == fam
            and r["kind"] == "speed"
            and r["verdict"] == "better"
            and finite(r["gain"])
            and r["class"] in FIGURE_CLASSES
        ]
        qualifier = {
            "combined": "合并运行确认（best.env）",
            "unconfirmed": "单项更快，合并运行未确认",
            "single": "单项最大收益，没有合并确认",
        }.get(hv["source"], "")
        if hv["source"] in ("combined", "unconfirmed"):
            # A sibling's row is the union run on a workload none of its switches won on: a fresh test outside the
            # family and not a single-switch result, so it never becomes the big number.
            cands = [r for r in cands if r["role"] == "winner"]
        if not cands:
            cands = [
                _hero_row(x, primary(x), "single", None)
                for x in fam_xs
                if _faster(x) and x.get("class") in FIGURE_CLASSES
            ]
            qualifier = "单项最大收益，没有合并确认" if hv["source"] == "single" else "单项最大收益，不在 best.env 中"
        fig = {"family": fam, "title": FAMILY_ZH[fam], "measured": len(fam_xs)}
        if cands:
            r = max(cands, key=lambda r: r["gain"])
            where = " · ".join(v for v in (r["model"], r["id"]) if v)
            if r["role"] == "single" and r["id"] in final:
                qualifier = _join(qualifier.replace("，不在 best.env 中", ""), "开关在 best.env 中")
            fig.update(
                state="gain",
                big=pct(r["gain"]),
                word=r["word"],
                what=r["label"],
                ab=_ab(r["a"], r["b"], r["unit"]),
                where=where,
                qualifier=_join(
                    qualifier, _class_note(r["class"]), "" if r["a_default"] else f"A 不是默认：{r['a_text']}"
                ),
            )
        elif fam_xs:
            fig.update(
                state="none",
                big="无",
                word="",
                what=f"测了 {len(fam_xs)} 项，没有超出噪声、结果不变的速度收益",
                where="",
                qualifier="",
            )
        else:
            fig.update(state="absent", big="—", word="", what="这次没有测", where="", qualifier="")
        out.append(fig)
    out.append(memory_figure(res))
    return out


def _ab(a: dict, b: dict, unit: str) -> dict:
    """Baseline and best medians as the figure prints them: the unit once, after the second number."""

    va, vb = a["median"], b["median"]
    top = max(abs(va), abs(vb))
    if gib(1.0, unit) is None and top < 100 and not (float(va).is_integer() and float(vb).is_integer()):
        d = 2 if top < 10 else 1  # one precision for both numbers: 6.76 → 6.50, not 6.5
        return {"a": f"{va:.{d}f}", "b": f"{vb:.{d}f}", "unit": unit}
    return {"a": bare(va, unit), "b": bare(vb, unit), "unit": "GiB" if gib(1.0, unit) else unit}


def memory_figure(res: dict) -> dict:
    """The largest video-memory or capacity result: a configuration that starts at all, then KV tokens,
    then the rest. Host RAM, results of the class "different" and metrics of a side that did not start
    every run are left out; the figure says it is a single result and whether the switch is in best.env."""
    best = None
    final = set(exported(res))
    for x in experiments(res):
        if not is_ab(x) or x.get("class") not in FIGURE_CLASSES:
            continue
        for name, m in x["speed"]["metrics"].items():
            if m.get("kind") not in SPACE or verdict(m) != "better" or is_host_metric(name):
                continue
            if not_comparable_because(x, name):
                continue
            if name == "started":
                (ao, an), (bo, bn) = start_runs(m.get("a")), start_runs(m.get("b"))
                if not (bn and bo == bn and ao < an):
                    continue
                score = (2, 0.0)  # a configuration that starts at all beats any percentage
            elif finite(m.get("gain")) and _drawable(m):
                score = (1 if m.get("unit") == "token" else 0, m["gain"])
            else:
                continue
            if best is None or score > best[0]:
                best = (score, x, name, m)
    n = sum(1 for x in experiments(res) if is_ab(x))
    if best is None:
        return {
            "family": "memory",
            "title": "显存与容量",
            "state": "none" if n else "absent",
            "big": "无" if n else "—",
            "word": "",
            "what": "没有超出噪声地省下显存或增大容量" if n else "这次没有测",
            "where": "",
            "qualifier": "",
            "measured": n,
        }
    _, x, name, m = best
    if name == "started":
        (ao, an), (bo, bn) = start_runs(m.get("a")), start_runs(m.get("b"))
        big, word = "能启动", ""
        what = "默认配置拒绝启动，打开开关后每次都能启动" if ao == 0 else "默认配置有时拒绝启动，打开开关后每次都能启动"
        ab = {"a": f"{ao}/{an}", "b": f"{bo}/{bn}", "unit": "次启动"}
    else:
        big, word = pct(m["gain"]), verdict_word(m)
        what = m.get("label", name)
        ab = _ab(m["a"], m["b"], m.get("unit", ""))
    status = "开关在 best.env 中（因为更快）" if x["id"] in final else "不在 best.env 中"
    return {
        "family": "memory",
        "title": "显存与容量",
        "state": "gain",
        "big": big,
        "word": word,
        "what": what,
        "where": " · ".join(v for v in (x.get("model"), x["id"]) if v),
        "qualifier": _join(f"单项结果，{status}", _class_note(x.get("class"))),
        "ab": ab,
        "measured": n,
    }


def headline(res: dict, hv: dict | None = None) -> str:
    """One sentence that states the finding, generated from the numbers; failed checks are always named."""
    hv = hv or hero(res)
    c = counts(res)
    text = _headline(res, hv, c)
    if c["fail"] and (c["ab"] or c["record"]):
        text += f"另有 {c['fail']} 个开关正确性未通过。"
    return text


def _headline(res: dict, hv: dict, c: dict) -> str:
    comb = res.get("combined") or {}
    gpu_error = (res.get("machine") or {}).get("gpu_error")
    if not c["selected"]:
        lead = "这次会话没有选中任何实验，所以没有结果。"
        return f"没有找到显卡（{gpu_error}）；{lead}" if gpu_error else lead
    if not c["ab"] and not c["record"]:
        if c["fail"]:
            return f"没有一个开关进入测量：{c['fail']} 个正确性未通过，{c['not_run']} 个没有运行。"
        lead = f"还没有任何测量：{c['not_run']} 个实验没有运行（缺少输入、构建，或只能手动）。"
        return f"没有找到显卡（{gpu_error}）。{lead}" if gpu_error else lead
    if hv["source"] == "combined":
        final = comb.get("final") or {}
        k, nv = len(hv["members"]), len(final.get("env") or {})
        best: dict[tuple, dict] = {}
        for r in hv["rows"]:
            if r["role"] == "winner" and r["verdict"] == "better" and finite(r["gain"]):
                key = (r["model"], r["family"])
                if key not in best or r["gain"] > best[key]["gain"]:
                    best[key] = r
        wins = sorted(best.values(), key=lambda r: -r["gain"])
        parts = [
            f"{_who(r)} {_spaced(_short_label(r['label']))}{_plain(r['word'])} {pct(r['gain'], sign=False)}"
            for r in wins[:2]
        ]
        lead = (
            f"打开 {hv['members'][0]} 的开关（{nv} 个变量）" if k == 1 else f"一起打开 {k} 个实验的开关（{nv} 个变量）"
        )
        if parts:
            return f"{lead}：{'，'.join(parts)}；合并运行再次确认，已写进 best.env。"
        return f"{lead}，合并运行再次确认，写进了 best.env。"
    better = c["better"]
    if hv["source"] == "unconfirmed":
        return (
            f"{len(comb.get('winners') or [])} 个开关单项更快，但合并后没有在基线上再次确认，best.env 不导出任何开关。"
        )
    if comb.get("blocked") and not comb.get("winners"):
        return f"{len(comb['blocked'])} 个开关单项更快，但同一开关的其他实验反对，best.env 不导出任何开关。"
    if better:
        x = max((x for x in experiments(res) if _faster(x)), key=lambda x: primary(x)["gain"], default=None)
        lead = f"{better} 项超出噪声地更好" + (
            f"，最大的是 {x['id']}：{_who(_hero_row(x, primary(x), 'single', None))} "
            f"{_spaced(_short_label(primary(x).get('label', '')))}{_plain(verdict_word(primary(x)))} {pct(primary(x)['gain'], sign=False)}"
            if x
            else ""
        )
        if res.get("state", "done") != "done":
            return lead + "；会话没有跑完，还没有合并运行，best.env 暂不导出。"
        return lead + "，但都不满足导出条件（逐位相同、只改环境变量、主指标是速度），best.env 不导出任何开关。"
    worse = f"，{c['worse']} 项更差" if c["worse"] else ""
    if not c["ab"]:
        return f"没有 A/B 比较，只有 {c['record']} 个只记录的测量；best.env 不导出任何开关。"
    return f"没有开关超出噪声：测完的 {c['ab']} 个 A/B 里 0 个更好{worse}，其余在噪声底内，或超出噪声底但检验分不出（p > α）。"


def _short_label(label: str) -> str:
    """A metric label without its parenthesised detail: 'rewrite 类 decode tok/s（首 token 之后）' -> 'rewrite 类 decode tok/s'."""
    return re.sub(r"（[^）]*）|\([^)]*\)", "", label or "").strip() or "主指标"


def _spaced(label: str) -> str:
    """A space between a label that ends in Latin letters and the Chinese word after it: 'tok/s 快'."""
    return label + " " if label and label[-1].isascii() and label[-1].isalnum() or label.endswith("/s") else label


def _plain(word: str) -> str:
    """更快 -> 快: the sentence already says how much."""
    return word[1:] if word.startswith("更") else word


def _who(r: dict) -> str:
    """The model, or the family when the experiment names none."""
    return r["model"] or {"serve": "服务", "train": "训练"}.get(r["family"], "") or r["id"]


def tokens(res: dict) -> list[str]:
    """Ids and model names that the headline must not break at their hyphens."""
    out = set()
    for x in all_experiments(res):
        out.update(v for v in (x.get("id"), x.get("model")) if v)
    return sorted(out, key=len, reverse=True)


# -- the effect of every switch ------------------------------------------------------------------

PARTS = (("speed", "速度"), ("space", "内存与容量"))


def effect_rows(res: dict) -> list[dict]:
    """One row per A/B experiment that reached a measurement or failed its correctness check.

    part: "speed" (speed, quality, info) or "space" (memory, capacity): the chart gives each part of a
    family its own axis, so +2 % of speed is not drawn on the scale of +100 % of KV capacity.
    """
    rows = []
    final = set(exported(res))
    blocked = {w.get("id") for w in (res.get("combined") or {}).get("blocked", [])}
    for x in experiments(res):
        st = (x.get("correctness") or {}).get("status")
        base = {
            "id": x["id"],
            "title": x.get("title", ""),
            "family": family(x),
            "model": x.get("model") or "",
            "class": x.get("class", ""),
            "exported": x["id"] in final,
            "blocked": x["id"] in blocked,
            "part": "speed",
        }
        if st == "fail" and x.get("mode") == "ab":
            rows.append({**base, "kind": "fail", "note": (x.get("correctness") or {}).get("why", "")})
            continue
        if not is_ab(x):
            continue
        m = primary(x)
        sp = x["speed"]
        base["part"] = "space" if (m or {}).get("kind") in SPACE else "speed"
        short_series = count(sp.get("runs")) - count(sp.get("failed_runs")) < 2 * int(res.get("repeats") or 3)
        started = sp["metrics"].get("started")
        if unstarted(x) and started:
            rows.append(
                {
                    **base,
                    "part": "space",
                    "kind": "start",
                    "verdict": verdict(started),
                    "word": {"better": "能启动", "worse": "启动变差"}.get(verdict(started), "未定"),
                    "note": start_text(started),
                    "label": (m or {}).get("label", "") + "：" + not_comparable_because(x, x.get("primary") or ""),
                }
            )
        elif comparable(m):
            lo, hi = gain_range(m)
            rows.append(
                {
                    **base,
                    "kind": "measured",
                    "gain": m["gain"],
                    "lo": lo,
                    "hi": hi,
                    "floor": m.get("floor") if finite(m.get("floor")) else None,
                    "verdict": verdict(m),
                    "word": verdict_word(m),
                    "label": m.get("label", x.get("primary", "")),
                    "outcome": sp.get("outcome"),
                    "note": "速度没有测完" if short_series else "",
                }
            )
        else:
            rows.append(
                {**base, "kind": "incomparable", "note": why_not_comparable(m), "label": (m or {}).get("label", "")}
            )
    order = {f: i for i, (f, _) in enumerate(FAMILIES)}
    part_order = {p: i for i, (p, _) in enumerate(PARTS)}
    kind_order = {"measured": 0, "start": 1, "incomparable": 2, "fail": 3}
    rows.sort(
        key=lambda r: (order[r["family"]], part_order[r["part"]], kind_order[r["kind"]], -(r.get("gain") or 0), r["id"])
    )
    return rows


def effect_blocks(rows: list[dict]) -> list[dict]:
    """The rows per family and part, each block with its own axis (see effect_scale)."""
    out = []
    for fam, title in FAMILIES:
        for part, ptitle in PARTS:
            rs = [r for r in rows if r["family"] == fam and r["part"] == part]
            if rs:
                out.append({"family": fam, "title": title, "part": part, "part_title": ptitle, "rows": rs})
    return out


LINEAR_UP_TO = 0.25  # a block whose effects stay within ±25 % (or have no small ones) gets a linear axis
SYMLOG_C = 0.05  # beyond that the axis is linear up to about ±5 % and logarithmic outside (labelled ticks)


def axis_t(g: float, sc: dict) -> float:
    """A gain on the effect axis: linear, or sign * log(1 + |g| / c) when the axis is compressed."""
    c = sc.get("c")
    if not c:
        return g
    return (1 if g >= 0 else -1) * math.log1p(abs(g) / c)


def effect_scale(rows: list[dict]) -> dict:
    """A shared axis for the rows of one block: covers the medians, the ranges and the noise bands.

    Returns lo and hi in axis units (see axis_t), ticks as gains, minor (ticks a phone leaves out, so
    labels never touch at 360 px) and c (None for a linear axis). Outliers beyond ±300 % are clipped.
    """
    ext = []
    for r in rows:
        if r["kind"] != "measured":
            continue
        ext += [r["lo"], r["hi"], r["gain"]]
        if r["floor"]:
            ext += [-r["floor"], r["floor"]]
    ext = [v for v in ext if finite(v)]
    if not ext:
        return {"lo": -0.05, "hi": 0.05, "ticks": [-0.05, 0, 0.05], "minor": [], "c": None}
    lo_g = max(min(min(ext), -0.01), -3.0)
    hi_g = min(max(max(ext), 0.01), 3.0)
    peak = max(-lo_g, hi_g)
    # Compress only when it helps: large effects next to small ones that a linear axis would squeeze.
    small = [abs(r["gain"]) for r in rows if r["kind"] == "measured" and 0.002 < abs(r["gain"]) < peak / 8]
    if peak <= LINEAR_UP_TO or not small:
        steps = (0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0)
        step = next(s for s in steps if (hi_g - lo_g) / s <= 6.5)
        lo = -step * _ceil(-lo_g / step)
        hi = step * _ceil(hi_g / step)
        ticks = [round(lo + i * step, 6) for i in range(int(round((hi - lo) / step)) + 1)]
        zero = min(range(len(ticks)), key=lambda i: abs(ticks[i]))
        minor = [t for i, t in enumerate(ticks) if (i - zero) % 2] if len(ticks) > 4 else []
        return {"lo": lo, "hi": hi, "ticks": ticks, "minor": minor, "c": None}
    sc = {"c": SYMLOG_C}
    marks = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0)
    lo_m = -next((m for m in marks if m >= -lo_g), 3.0)
    hi_m = next((m for m in marks if m >= hi_g), 3.0)
    sc["lo"], sc["hi"] = axis_t(lo_m, sc), axis_t(hi_m, sc)
    span = sc["hi"] - sc["lo"]
    cands = sorted({0.0, lo_m, hi_m} | {m for m in marks if m <= hi_m} | {-m for m in marks if m <= -lo_m})
    ticks: list[float] = []
    for t in sorted(cands, key=lambda t: (t not in (0.0, lo_m, hi_m), abs(t))):
        if all(abs(axis_t(t, sc) - axis_t(u, sc)) >= 0.15 * span for u in ticks):
            ticks.append(t)
    sc["ticks"] = sorted(ticks)
    sc["minor"] = [t for t in sc["ticks"] if t not in (0.0, lo_m, hi_m)] if len(sc["ticks"]) > 4 else []
    return sc


def _ceil(v: float) -> int:
    n = int(v)
    return n if abs(v - n) < 1e-9 else n + (1 if v > 0 else 0)


# -- memory and capacity -------------------------------------------------------------------------


def memory(res: dict) -> dict:
    """Paired bars in GiB (video memory, and host RAM apart) and in KV tokens, and whether each
    configuration starts at all. Metrics of an experiment with a side that did not start every run are
    not compared (the residue of a failed start is not a measurement); they are counted in "unstarted"."""
    gib_rows, host_rows, tok_rows, starts, hidden, unstarted_ids = [], [], [], [], 0, []
    for x in experiments(res):
        if not is_ab(x):
            continue
        blocked = bool(unstarted(x))
        for name, m in x["speed"]["metrics"].items():
            if m.get("kind") not in SPACE:
                continue
            a, b = m.get("a"), m.get("b")
            row = {
                "id": x["id"],
                "model": x.get("model") or "",
                "class": x.get("class", ""),
                "label": m.get("label", name),
                "metric": name,
                "verdict": verdict(m),
                "word": verdict_word(m),
                "gain": m.get("gain") if finite(m.get("gain")) else None,
                "a": a,
                "b": b,
                "unit": m.get("unit", ""),
                "primary": name == x.get("primary"),
            }
            if name == "started":
                starts.append(row)
                continue
            if blocked:
                if x["id"] not in unstarted_ids:
                    unstarted_ids.append(x["id"])
                continue
            if not _drawable(m):
                continue
            if m.get("unit") == "token":
                tok_rows.append(row)
            elif m.get("unit") in ("MiB", "GiB", "B", "KiB"):
                # the peak of nvidia-smi is recorded for every run: show it where it moved or is the point
                if name.startswith("peak") and row["verdict"] == "undecided" and not row["primary"]:
                    hidden += 1
                    continue
                f = gib(1.0, m["unit"])
                row["a"] = _scale(a, f)
                row["b"] = _scale(b, f)
                row["unit"] = "GiB"
                row["less"] = row["a"]["median"] - row["b"]["median"]
                (host_rows if is_host_metric(name) else gib_rows).append(row)
    moved = [r for r in starts if _start_changed(r)]

    def order(r):
        return (r["gain"] is None, -(r["gain"] or 0), r["id"])

    return {
        "gib": _bars(sorted(gib_rows, key=order)),
        "host": _bars(sorted(host_rows, key=order)),
        "tokens": _bars(sorted(tok_rows, key=order)),
        "starts": moved,
        "starts_same": len(starts) - len(moved),
        "hidden_peaks": hidden,
        "unstarted": unstarted_ids,
    }


def _start_changed(r: dict) -> bool:
    """A start row worth a line: a side that did not start every time, or a side without a value."""
    for s in (r["a"], r["b"]):
        ok, n = start_runs(s)
        if not n or ok < n:
            return True
    return False


def _scale(s: dict | None, f: float) -> dict | None:
    if not s:
        return None
    return {**s, **{k: s[k] * f for k in ("median", "min", "max")}, "values": [v * f for v in s.get("values", [])]}


def _bars(rows: list[dict]) -> dict:
    top = 0.0
    for r in rows:
        for s in (r["a"], r["b"]):
            if s and finite(s.get("max")):
                top = max(top, s["max"])
    return {"rows": rows, "max": top}


# -- speculative decoding ------------------------------------------------------------------------

DRAFT_ARGS = ("--draft-tokens", "--num-draft-tokens", "--spec-draft-tokens")


def _drafts_in(args) -> int | None:
    args = [str(a) for a in (args or [])]
    found = None
    for i, a in enumerate(args):
        for flag in DRAFT_ARGS:
            if a == flag and i + 1 < len(args) and args[i + 1].isdigit():
                found = int(args[i + 1])
            elif a.startswith(flag + "=") and a.split("=", 1)[1].isdigit():
                found = int(a.split("=", 1)[1])
    return found


def drafts_of(x: dict) -> tuple[int | None, int | None]:
    """(drafts of A, drafts of B). results.json records each side's resolved count ("drafts"); a file
    of an older version has only the side args, where a flag on B alone means A runs without drafts."""
    a, b = x.get("a") or {}, x.get("b") or {}
    if "drafts" in a or "drafts" in b:
        na, nb = a.get("drafts"), b.get("drafts")
        return (0 if na is None and nb is not None else na), nb  # None: that side's server does not draft
    nb = _drafts_in(b.get("args"))
    if nb is None:
        return None, None
    na = _drafts_in(a.get("args"))
    return (na if na is not None else 0), nb


def _setting(eid: str, n: int) -> str:
    """The experiment id without its draft token ("…-d2-…"): the other axes of the matrix name the line."""
    if re.search(rf"(^|[-_])d{n}([-_]|$)", eid):
        return re.sub(rf"(^|[-_])d{n}(?=[-_]|$)", "", eid)
    return eid


def speculative(res: dict) -> list[dict]:
    """Panels (one per model) of lines: tokens/s and acceptance against the number of drafts.

    A switch that changes the draft count (B drafts, A does not or drafts fewer) is one line through both
    sides. A switch at a fixed draft count (A and B draft the same number: T58, T78) is two lines, its A
    side and its B side, measured at the same counts. A point at 0 drafts exists only when it was measured.
    """
    panels: dict[str, dict] = {}
    for x in experiments(res):
        na, nb = drafts_of(x)
        if nb is None or not is_ab(x):
            continue
        ms = x["speed"]["metrics"]
        pm = ms.get(x.get("primary")) or {}
        tm = pm if pm.get("unit") == "tok/s" else ms.get("decode_tok_s")
        if not tm or not tm.get("b") or not finite(tm["b"].get("median")):
            continue
        acc = ms.get("acceptance") or {}
        setting = _setting(x["id"], nb)
        p = panels.setdefault(
            x.get("model") or "", {"model": x.get("model") or "", "lines": {}, "unit": tm.get("unit", "tok/s")}
        )

        def line(key, side, p=p):
            return p["lines"].setdefault(key, {"setting": key, "side": side, "points": {}})

        b_point = {
            "d": nb,
            "id": x["id"],
            "tok": tm["b"],
            "acc": acc["b"]["median"] if acc.get("b") and finite(acc["b"].get("median")) else None,
            "verdict": verdict(tm),
            "word": verdict_word(tm),
            "gain": tm.get("gain") if finite(tm.get("gain")) else None,
        }
        a_point = None
        if tm.get("a") and finite(tm["a"].get("median")) and na is not None:
            a_point = {
                "d": na or 0,
                "id": x["id"],
                "tok": tm["a"],
                "acc": acc["a"]["median"] if na and acc.get("a") and finite(acc["a"].get("median")) else None,
                "verdict": None,
                "word": "",
                "gain": None,
            }
        if na == nb:
            line(setting + " · B", "B")["points"][nb] = b_point
            if a_point:
                line(setting + " · A", "A")["points"][nb] = a_point
        else:
            ln = line(setting, "AB")
            ln["points"][nb] = b_point
            if a_point and a_point["d"] not in ln["points"]:
                ln["points"][a_point["d"]] = a_point
    out = []
    for p in panels.values():
        lines = [
            {
                "setting": ln["setting"],
                "side": ln["side"],
                "points": sorted(ln["points"].values(), key=lambda q: q["d"]),
            }
            for ln in p["lines"].values()
        ]
        names = [ln["setting"] for ln in lines]
        prefix = _common_prefix(names) if len(names) > 1 else ""
        for ln in lines:
            ln["name"] = ln["setting"][len(prefix) :].strip("-_ ·") or ln["setting"]
        lines.sort(key=lambda ln: ln["name"])
        drafts = sorted({q["d"] for ln in lines for q in ln["points"]})
        out.append(
            {
                "model": p["model"],
                "lines": lines,
                "drafts": drafts,
                "unit": p["unit"],
                "prefix": prefix.strip("-_ ·"),
                "same": _coinciding(lines),
            }
        )
    out.sort(key=lambda p: p["model"])
    return out


def _coinciding(lines: list[dict]) -> list[list[str]]:
    """Groups of lines whose tokens/s agree within 0.5 % at every draft count they share: drawn on top of
    each other, so the panel names them."""
    groups: list[list[dict]] = []

    def tok(ln):
        return {q["d"]: q["tok"]["median"] for q in ln["points"] if finite(q["tok"].get("median"))}

    for ln in lines:
        for g in groups:
            da, db = tok(g[0]), tok(ln)
            shared = da.keys() & db.keys()
            if shared and all(abs(da[d] - db[d]) <= 0.005 * max(abs(da[d]), 1e-9) for d in shared):
                g.append(ln)
                break
        else:
            groups.append([ln])
    return [[ln["name"] for ln in g] for g in groups if len(g) > 1]


def _common_prefix(names: list[str]) -> str:
    """The common prefix of the settings, cut at a separator so a line keeps whole axis tokens."""
    first, last = min(names), max(names)
    i = 0
    while i < len(first) and i < len(last) and first[i] == last[i]:
        i += 1
    cut = max(first.rfind("-", 0, i + 1), first.rfind("_", 0, i + 1))
    return first[: cut + 1] if cut >= 0 else ""


# -- the machine line ----------------------------------------------------------------------------


def machine_line(res: dict) -> list[str]:
    g = (res.get("machine") or {}).get("gpu") or {}
    power = g.get("power.limit [W]") or g.get("power.limit")
    err = (res.get("machine") or {}).get("gpu_error")
    parts = [g.get("name") or (f"没有找到显卡：{err}" if err else "显卡未知")]
    if power:
        p = str(power).strip()
        try:
            p = num(float(p)) + " W"
        except ValueError:
            pass
        parts.append(f"功率上限 {p}")
    gen = str(res.get("generated") or "")
    if gen:
        parts.append(gen[:10])
    return parts


# -- the all-on rows (fork/dev card run --quick) ------------------------------------------------------

BISECT_KIND_ZH = {"correctness": "正确性", "speed": "速度"}


def all_on(res: dict) -> dict:
    """The all-on rows (ALL-*): one per workload, every switch of one class against the default.

    Each row: its switches (from the profile files), what it leaves out, its state (better, worse,
    undecided, fail, pending, missing), the bar of its primary metric when both sides are numbers, and its
    bisection. blocks groups the bars by family, unit and direction as the first chart draws them.
    """
    bis = {b.get("row"): b for b in res.get("bisections") or []}
    reasons = {n.get("id"): n.get("reason", "") for n in res.get("not_measured") or []}
    rows, manual = [], []
    repeats = int(res.get("repeats") or 2)
    for x in all_experiments(res):
        if not is_all_on(x):
            continue
        if x.get("mode") == "manual":
            manual.append({"id": x["id"], "title": x.get("title", ""), "why": reasons.get(x["id"], "")})
            continue
        c = x.get("correctness") or {}
        st = c.get("status")
        m = primary(x)
        crashed = count((x.get("speed") or {}).get("failed_runs")) if is_ab(x) else 0
        drawable = bool(m) and comparable(m) and _drawable(m) and not unstarted(x) and not crashed
        if crashed and st != "fail":
            # a series that stopped at a failed run is never a result, whatever its finished runs say; it is not
            # "worse" either (no slowdown was measured), so it has its own state
            state, note = "crashed", f"速度运行失败 {crashed} 次"
        elif drawable:
            state, note = verdict(m), ""
        elif st in ("fail", "unstable"):  # unstable: B's outputs differed once, not shown identical
            state, note = "fail", c.get("why", "")
        elif st == "pending" or (c.get("gate") and not is_ab(x)):
            state, note = "pending", "还没有测"
        elif st in NOT_RUN:
            state, note = "missing", reasons.get(x["id"]) or STATUS_ZH.get(st, st)
        elif is_ab(x) and count(x["speed"].get("runs")) - count(x["speed"].get("failed_runs")) < 2 * repeats:
            state, note = (
                ("crashed" if count(x["speed"].get("failed_runs")) else "pending"),
                (
                    f"速度运行失败 {count(x['speed']['failed_runs'])} 次"
                    if count(x["speed"].get("failed_runs"))
                    else "速度没有测完"
                ),
            )
        else:
            state, note = "undecided", why_not_comparable(m)
        if (bis.get(x["id"]) or {}).get("kind") == "baseline":
            # the default itself failed: nothing is known about the switches yet
            state, note = "baseline", (bis[x["id"]].get("why") or "") or note
        # the row's other metrics that a test judged worse (a faster row that costs memory or TTFT must say so)
        worse_other = (
            [
                f"{_short_label(mm.get('label', n))}{verdict_word(mm)} {pct(mm.get('gain'), sign=False)}"
                for n, mm in ((x.get("speed") or {}).get("metrics") or {}).items()
                if is_ab(x)
                and n != x.get("primary")
                and mm.get("verdict") == "worse"
                and mm.get("kind") != "info"
                and finite(mm.get("gain"))
            ]
            if drawable
            else []
        )
        rows.append(
            {
                "id": x["id"],
                "title": x.get("title", ""),
                "model": x.get("model") or "",
                "family": family(x),
                "class": x.get("class", ""),
                "switches": list(x.get("switches") or []),
                "excluded": list(x.get("excluded") or []),
                "profiles": list(x.get("profiles") or []),
                "status": st,
                "metric": m,
                "drawable": drawable,
                "state": state,
                "note": note,
                "bar": _hero_row(x, m, "all", None, combined=True) if drawable else None,
                "bisect": bis.get(x["id"]),
                "pass": x.get("pass", ""),
                "worse_other": worse_other,
                # reported from the bisection's re-measurement of all switches: the first failure did not recur
                "caveat": RERUN_ZH.get(st, ""),
                # memory metrics a test judged, whatever the row's primary metric
                "memory_tested": [
                    mm
                    for n, mm in ((x.get("speed") or {}).get("metrics") or {}).items()
                    if is_ab(x) and mm.get("kind") in SPACE and not is_host_metric(n) and comparable(mm)
                ],
            }
        )
    units: dict[tuple, list] = {}
    order = {f: i for i, (f, _) in enumerate(FAMILIES)}
    for r in sorted((r for r in rows if r["bar"]), key=lambda r: order.get(r["family"], 9)):
        b = r["bar"]
        units.setdefault((r["family"], b["unit"], b["better"]), []).append({**b, "switches": len(r["switches"])})
    blocks = []
    for (fam, unit, better), rs in units.items():
        top = max(max(s["max"] for s in (q["a"], q["b"]) if s) for q in rs)
        blocks.append({"family": fam, "unit": unit, "better": better, "rows": rs, "max": top})
    return {
        "rows": rows,
        "manual": manual,
        "blocks": blocks,
        "switches": len({v.get("name") for r in rows for v in r["switches"]}),
    }


def all_on_headline(res: dict, ao: dict) -> str:
    rows = ao["rows"]
    lead = f"全部开关一起打开（{len(rows)} 个负载、共 {ao['switches']} 个开关，对默认设置）"
    done = [r for r in rows if r["drawable"]]
    better = sorted((r for r in done if r["state"] == "better"), key=lambda r: -(r["bar"]["gain"] or 0))
    bad = [r for r in rows if r["state"] in ("fail", "worse", "undecided", "crashed")]
    base = [r for r in rows if r["state"] == "baseline"]
    if not done and not bad and not base:
        return lead + "：还没有一行测完。"
    models = [r["model"] for r in rows]

    def who(r):  # the model, or the row's id when two rows serve or train the same model
        return r["id"] if not r["model"] or models.count(r["model"]) > 1 else r["model"]

    parts = [
        f"{who(r)} {_spaced(_short_label(r['bar']['label']))}{_plain(r['bar']['word'])} {pct(r['bar']['gain'], sign=False)}"
        + (f"（但{'、'.join(r['worse_other'])}）" if r["worse_other"] else "")
        + (f"（{r['caveat']}）" if r["caveat"] else "")
        for r in better[:2]
    ]
    text = lead + (
        "：" + "，".join(parts)
        if parts
        else f"：测完的 {len(done)} 行没有一行超出噪声地更好"
        if done
        else "：没有一行测完"
    )
    if len(better) > 2:
        text += f"，另有 {len(better) - 2} 行更好"
        costly = [r for r in better[2:] if r["worse_other"]]
        if costly:
            text += f"（其中 {len(costly)} 行别的指标测出更差）"
    if bad:
        open_ = any((r["bisect"] or {}).get("state") in ("running", "waiting") for r in bad)
        text += f"；{len(bad)} 行正确性未通过或不更好，" + ("二分还在进行，进展在下面" if open_ else "二分的结果在下面")
    if base:
        text += f"；{len(base)} 行默认设置自己失败，这些开关还没有比较"
    unstable = [r for r in rows if r["status"] == "unstable" and r not in better[:2]]
    if unstable:
        text += f"；{len(unstable)} 行 B 侧不稳定（一次不通过、再测通过），逐位相同没有得到证明"
    return text + "。"


def all_on_figures(res: dict, ao: dict) -> list[dict]:
    """The three large figures of the field for a session with all-on rows: serving and training speed,
    then memory or capacity, each the largest gain of an all-on row of that family."""
    out = []
    specs = (
        ("serve", "服务", lambda r: r["family"] == "serve" and r["bar"]["kind"] == "speed"),
        ("train", "训练", lambda r: r["family"] == "train" and r["bar"]["kind"] == "speed"),
        ("memory", "显存与容量", lambda r: r["bar"]["kind"] in SPACE),
    )
    for fam, title, pick in specs:
        cands = [r for r in ao["rows"] if r["bar"] and pick(r)]
        fig = {"family": fam, "title": title, "measured": len(cands)}
        good = [r for r in cands if r["state"] == "better" and finite(r["bar"]["gain"])]
        if good:
            r = max(good, key=lambda r: r["bar"]["gain"])
            b = r["bar"]
            fig.update(
                state="gain",
                big=pct(b["gain"]),
                word=b["word"],
                what=b["label"],
                ab=_ab(b["a"], b["b"], b["unit"]),
                where=" · ".join(v for v in (r["model"], r["id"]) if v),
                qualifier=f"全部 {len(r['switches'])} 个开关一起，对默认；单行测量，不在 best.env 中",
            )
        elif cands:
            fig.update(
                state="none",
                big="无",
                word="",
                what=f"测了 {len(cands)} 行，没有超出噪声的收益",
                where="",
                qualifier="",
            )
        elif fam == "memory" and any(r["memory_tested"] for r in ao["rows"]):
            worse = [r for r in ao["rows"] if any(verdict(m) == "worse" for m in r["memory_tested"])]
            fig.update(
                state="none",
                big="无",
                word="",
                what="没有以显存为主指标的行"
                + (f"；{len(worse)} 行的显存测出更差（见各行）" if worse else "；各行测了显存峰值，见完整结果"),
                where="",
                qualifier="",
            )
        else:
            fig.update(state="absent", big="—", word="", what="这次没有测", where="", qualifier="")
        out.append(fig)
    return out


def _switch_names(row: dict, names: list[str]) -> str:
    by = {v.get("name"): v for v in row["switches"]}
    return "、".join(f"{by[n]['topic']} {n}={by[n]['value']}" if n in by else n for n in names)


def _metric_text(m: dict | None) -> str:
    if not m or not finite(m.get("gain")):
        return "没有可比较的读数"
    return f"{_spaced(_short_label(m.get('label', '')))}{verdict_word(m)} {pct(m['gain'])}"


def single_cmd(inputs_file: str | None = None) -> str:
    """The command that runs single-switch rows: a full session needs its own --out (the quick directory refuses it)
    and the inputs file, or the serving rows skip for missing inputs."""
    inp = shlex.quote(inputs_file) if inputs_file else "card-inputs.toml"
    return f"fork/dev card run --ids <topic> --inputs {inp} --out build/card/run"


def last_inputs_file(res: dict) -> str | None:
    return next((s.get("inputs_file") for s in reversed(res.get("sessions") or []) if s.get("inputs_file")), None)


def bisect_view(row: dict, inputs_file: str | None = None) -> dict | None:
    """What the page says about the bisection of one all-on row: the cause, the next step, the steps."""
    cmd = single_cmd(inputs_file)
    b = row.get("bisect")
    if not b or b.get("kind") in (None, "waiting"):
        return None
    kind = b.get("kind")
    if kind == "baseline":
        return {
            "title": "没有二分：默认设置自己没有跑通",
            "next": f"A 侧（默认）失败：{b.get('why', '')}。"
            + (
                "失败之后检查卡的那次默认设置跑通了，这多半只是一次卡住：用同样的命令加 --retry-failed 重跑失败的步骤。"
                if b.get("card_ok_after")
                else "先让默认配置在这张卡上跑通，再看这些开关。"
            ),
            "tone": "bad",
            "steps": [],
            "why": b.get("why", ""),
        }
    culprits = b.get("culprits") or []
    pairs = b.get("pairs") or []
    dropped = b.get("dropped") or []
    final = b.get("final")
    lines = []
    if b.get("state") != "done":
        lines.append("二分还没有做完（时间预算用完、被中断或还在进行）；用同样的命令续跑会接着做。")
    row_bad = b.get("row_bad", True)
    # bad only because a B speed run of the row failed: no slowdown was measured, nothing about speed is known
    crashed = kind == "speed" and bool(b.get("row_crashed") or row.get("state") == "crashed")
    if crashed:
        n = b.get("failed_runs")
        lines.append(f"这一行 B 侧的速度运行失败了{f' {n} 次' if n else ''}（不是判为更差：失败的一串不判定速度）。")
    if b.get("baseline_failed"):
        lines.append(
            f"二分的步骤里默认设置（A 侧）运行失败了 {b['baseline_failed']} 次：这说明不了开关，那些步骤没有判定，"
            "也没有往下拆。下一步：用同样的命令加 --retry-failed 续跑，重测失败的步骤；runs/ 下有失败那次运行的日志。"
        )
    if culprits:
        reasons = b.get("culprit_reasons") or {}
        failed = [c for c in culprits if reasons.get(c) == "crash"]
        declined = [c for c in culprits if reasons.get(c) == "effect"]
        measured = [c for c in culprits if reasons.get(c) not in ("crash", "effect")]
        if failed:
            lines.append(
                f"单独打开时运行失败的是 {_switch_names(row, failed)}（运行失败，不是测出变差；"
                "runs/ 下有失败那次运行的日志）。"
            )
        for c in declined:
            leaf = next((s for s in b.get("steps") or [] if s.get("vars") == [c] and s.get("bad")), None)
            why = ((leaf or {}).get("correct") or {}).get("why") or b.get("why", "")
            lines.append(
                f"打开时 B 侧日志显示没有生效的是 {_switch_names(row, [c])}（{why}；查的是这一行的生效与退回的行，"
                "不是输出不同）。"
            )
        if measured:
            if kind == "correctness":
                lines.append(f"一起打开时不通过的是 {_switch_names(row, measured)}。")
            elif crashed:
                lines.append(f"单独打开时测出变差的是 {_switch_names(row, measured)}。")
            elif row_bad:
                lines.append(f"让这一行变差的是 {_switch_names(row, measured)}。")
            else:
                lines.append(
                    f"可能让这一行变慢的是 {_switch_names(row, measured)}：它所在的那一半单独测出变差，"
                    "这一行本身没有判为更差（其余开关的收益可能抵消了它）。"
                )
        lines.append(f"下一步：先不打开它，用单项的条目（{cmd}）查原因。")
    for pr in pairs:
        lines.append(
            f"{_switch_names(row, pr)} 各自通过、两个一起打开才不通过：这一对开关有相互作用"
            "（单项的条目各自只开一个，查不出来）。下一步：先不打开后一个；查原因要把这两个一起打开，对照默认设置。"
        )
    unexplained = b.get("unexplained") or []
    involved = b.get("involved") or []
    for i, s in enumerate(unexplained):
        if kind == "correctness":
            inv = involved[i] if i < len(involved) else s
            lines.append(
                f"{_switch_names(row, s)} 两半各自都通过、只有一起打开才不通过，而且找到的那一对单独打开时通过："
                f"相互作用涉及两个以上的开关（{_switch_names(row, inv)} 一起打开时不通过）。"
                "下一步：把这些开关两两、三三组合，对照默认设置查原因；单项的条目各自只开一个，查不出来。"
            )
        elif crashed:
            lines.append(
                f"这一行 B 侧有一次速度运行再跑也失败，而 {_switch_names(row, s)} 的两半单独都没有失败，"
                "也没有判为更差：没有找到单独失败的一半（两半一起打开才失败只是一种可能，没有测过），"
                "这一行的速度不知道（不能说哪个开关拖慢了它）。"
                "下一步：用同样的命令加 --retry-failed 再测这一行，看失败是否重现；runs/ 下有失败那几次运行的日志。"
            )
        elif row_bad:
            lines.append(
                f"这一行判为更差，但 {_switch_names(row, s)} 的两半单独都没有判为更差：变慢要两半的开关一起打开才出现，"
                "或者每一半的运行次数不够判定（二分的检验更严，见“怎么判定”）。"
                "下一步：用单项的条目或更多次数（--repeats）分别测这些开关。"
            )
        else:
            lines.append(
                f"{_switch_names(row, s)} 的两半单独都没有判为更差：没有找到拖慢这一行的单个开关；"
                "这一行不更快可能是收益太小或次数不够判定，不能说某一个开关拖慢了它。"
            )
    unstable = b.get("unstable") or []
    for s in b.get("not_reproduced") or []:
        if s in unstable:
            lines.append(
                f"{_switch_names(row, s)} 打开时 B 侧第一次不通过（{b.get('why', '')}），整组再对照一次却通过："
                "B 侧不稳定，不是噪声：开关可能带来了竞争或不确定性（例如提前启动的 kernel），逐位相同没有得到证明。"
                "没有点哪个开关，也没有去掉哪个；下一步：用单项的条目分别对照几次，看是哪个开关的输出会变。"
            )
        else:
            lines.append(
                f"{_switch_names(row, s)} 打开时 B 侧运行失败了一次，再测一次通过：失败没有重现，不说是哪个开关，"
                "也不去掉哪个（runs/ 下有失败那次运行的日志）。"
            )
    # the final step's capture passed and a B speed run failed again on its retry: the run failure recurred there
    final_crash = bool(final and (final.get("correct") or {}).get("gate") and final.get("reason") == "crash")
    for s in b.get("recurred") or []:
        if set(s) <= set(culprits):
            continue  # a row of one switch: named above as the cause
        again = (
            "最后复测的速度运行又失败、再跑也失败"
            if final_crash
            else f"最后复测的对照又不通过（{(final or {}).get('correct', {}).get('why') or ''}）"
        )
        lines.append(
            f"{_switch_names(row, s)} 打开时 B 侧第一次不通过，整组再对照一次通过，{again}："
            "失败重现了，这一行不算通过。下一步：用单项的条目分别对照几次，看是哪个开关；runs/ 下有失败那几次运行的日志。"
        )
    flaky = [s for s in b.get("steps") or [] if s.get("not_reproduced") and s.get("role") != "repeat"]
    if flaky:
        lines.append(
            "；".join(
                _switch_names(row, s.get("vars") or [])
                + (f"（{s['recovered']} 次不同的运行）" if count(s.get("recovered")) > 1 else "")
                for s in flaky
            )
            + " 的 B 侧运行失败，每次失败的那次再跑都通过：失败没有重现，不算原因"
            + (
                "；失败的那次速度运行在原位重跑，这一组的速度照常测完。"
                if any(s.get("not_reproduced") == "speed" for s in flaky)
                else "。"
            )
        )
    in_noise = b.get("in_noise") or []
    if in_noise:
        lines.append(
            f"{_switch_names(row, in_noise)} 是这一行唯一的开关，它没有被测出变差：这一行不更快是因为收益在噪声内"
            "（或没有达到判定标准），不是这个开关拖慢了它。"
        )
    if dropped and kind == "correctness":
        lines.append(f"下一次可以一起打开的组合不含 {_switch_names(row, dropped)}（相互作用里后加上的那个）。")
    if final and (culprits or dropped or b.get("not_reproduced") or b.get("recurred")):
        rest = len(final.get("vars") or [])
        fc = final.get("correct") or {}
        # whether the final step left switches out (a row of one switch whose failure recurred names it, keeps it)
        cut = rest < len(row["switches"]) if row.get("switches") else bool(culprits or dropped)
        head = f"去掉之后其余 {rest} 个开关" if cut else f"全部 {rest} 个开关再测（正确性与速度）"
        if not cut and unstable:
            head += "（B 侧不稳定：这次对照通过也不证明逐位相同，速度只作参考）"
        if final.get("state") != "done":
            lines.append(f"{head}的复测还没有做完。")
        elif not fc.get("gate"):
            lines.append(
                f"{head}仍不通过（{fc.get('why', '')}）"
                + ("。" if b.get("recurred") and not cut else "：还有别的原因或相互作用。")
            )
        elif final_crash:
            lines.append(f"{head}：对照通过，B 侧的速度运行失败、再跑也失败：没有测到速度。")
        else:
            lines.append(f"{head}：正确性通过，{_metric_text(final.get('metric'))}。")
    elif culprits and len(set(culprits) | set(dropped)) == len(row["switches"]):
        lines.append("这一行的开关都被判为原因，没有剩下可以一起打开的。")
    if b.get("undecidable"):
        lines.append(
            f"{b['undecidable']}。下一步：用单项的条目（{cmd}）分别测这些开关，"
            "或者在一次完整会话里测（有 A/A 运行，精确检验的 p 能更小）。"
        )
    elif (
        b.get("state") == "done"
        and not culprits
        and not pairs
        and not unexplained
        and not in_noise
        and not b.get("not_reproduced")
        and not b.get("recurred")
    ):
        lines.append("二分没有找到原因。")
    if b.get("build") and (b.get("steps") or final):
        lines.append(f"这一行与它的二分都只用构建 {b['build']} 的运行；别的构建的步骤不算。")
    # a repeat step only captured (its own key): a final step of the same set reuses none of it
    steps, seen = [], {s.get("id") for s in b.get("steps") or [] if s.get("role") != "repeat"}
    for s in (b.get("steps") or []) + ([final] if final else []):
        c = s.get("correct") or {}
        m = s.get("metric")
        if s.get("state") != "done":
            res_text, v = "未完成", "undecided"
        elif not c.get("gate"):
            res_text, v = "不通过：" + (c.get("why") or ""), "worse"
        elif m is None:
            res_text, v = "通过（这一步只查正确性）", "undecided"
        else:
            res_text, v = _metric_text(m), verdict(m)
        steps.append(
            {
                "role": (
                    (
                        (
                            "去掉原因后复测"
                            if len(s.get("vars") or []) < len(row.get("switches") or [])
                            else "全部开关再测"
                        )
                        + ("（同上面一步，结果复用）" if s.get("id") in seen else "")
                    )
                    if s.get("role") == "final"
                    else "找相互作用"
                    if s.get("role") == "pair"
                    else "再测一次整组"
                    if s.get("role") == "repeat"
                    else "一半"
                ),
                "switches": _switch_names(row, s.get("vars") or []),
                "n": len(s.get("vars") or []),
                "result": res_text + ("（B 侧失败过，再跑通过：不算原因）" if s.get("not_reproduced") else ""),
                "verdict": v,
                "bad": bool(s.get("bad")) and s.get("role") == "half",
            }
        )
    return {
        "title": f"二分（{BISECT_KIND_ZH.get(kind, kind)}）：{b.get('why', '')}",
        "next": "".join(lines),
        "tone": "bad" if culprits or pairs or unexplained or b.get("recurred") or b.get("state") != "done" else "ok",
        "steps": steps,
        "why": b.get("why", ""),
    }
