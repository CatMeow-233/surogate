"""results.json, the self-contained results page (Simplified Chinese, light and dark) and best.env."""

from __future__ import annotations

import html
import json
from pathlib import Path

from . import journal as J

STATUS_ZH = {
    "manual": "需手动",
    "missing_input": "缺少模型或输入",
    "missing_tool": "缺少工具",
    "missing_build": "缺少构建",
    "pending": "未运行",
    "fail": "正确性未通过",
    "pass": "通过",
    "unproven": "通过（没有输出比较）",
    "pass_tolerance": "在容差内",
    "pass_within_baseline": "在基线自身差异之内",
}
VERDICT_ZH = {"better": "更好", "worse": "更差", "undecided": "未定"}
KIND_BETTER_ZH = {
    "speed": ("更快", "更慢"),
    "memory": ("更省", "更费"),
    "capacity": ("更大", "更小"),
    "quality": ("更好", "更差"),
    "info": ("更高", "更低"),
}
OUTCOME_ZH = {"confirmed": "证实", "refuted": "否定", "undecided": "未定"}
CLASS_ZH = {"identical": "逐位相同", "tolerance": "容差内", "different": "结果不同"}


def build(session, state: str) -> dict:
    cat = session.cat
    exps = []
    not_measured = []
    for e in session.selected:
        c = session.correct(e)
        item = {
            "id": e.id,
            "topic": e.topic,
            "title": e.title,
            "source": e.source,
            "mode": e.mode,
            "class": e.cls,
            "workload": e.workload,
            "model": e.b.model or e.model,
            "a": vars_side(e.a),
            "b": vars_side(e.b),
            "primary": e.primary,
            "pass": e.pass_text,
            "refute_text": e.refute_text,
            "reads_text": e.reads_text,
            "combines": e.combines,
            "correctness": c,
            "speed": None,
            "checks": {chk["name"]: session.j.done(session.check_key(chk)) for chk in e.checks},
        }
        if c["gate"]:
            an = session.analyse(e) if e.mode == "ab" else record_values(session, e)
            item["speed"] = an
        reason = None
        if e.mode == "manual":
            reason = "需手动：" + e.manual_reason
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
                + ("时间预算用完或被中断" if state != "done" else "运行失败")
            )
        if reason:
            not_measured.append({"id": e.id, "reason": reason})
        if e.reads_text:
            item["manual_reads"] = e.reads_text
        exps.append(item)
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
        "skipped_steps": session.skipped,
        "experiments": exps,
        "combined": comb,
        "not_measured": not_measured,
    }
    res["best_env"] = best_env(res)
    return res


def vars_side(side) -> dict:
    return {"env": side.env, "args": side.args, "set": side.set, "model": side.model}


def record_values(session, e) -> dict:
    runs = [r for k, r in session.j.steps.items() if k.startswith(f"record:{e.id}:")]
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
    J.write_json(out / "results.json", res)
    (out / "best.env").write_text(res["best_env"], encoding="utf-8")
    (out / "index.html").write_text(page(res), encoding="utf-8")


# -- the page -----------------------------------------------------------------------------------

CSS = """
:root{--page:#f9f9f9;--surface:#ffffff;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;
--good:#0aac23;--goodtext:#006c10;--bad:#dc3c3d;--neutral:#8a8a8a;--band:#efefef;--warn:#fbb315;--ring:rgba(11,11,11,.10)}
@media (prefers-color-scheme: dark){:root:not([data-theme=light]){--page:#0b0b0b;--surface:#191919;--ink:#efefef;
--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--good:#0aac23;--goodtext:#53c556;--bad:#dc3c3d;--neutral:#9c9c9c;
--band:#383838;--ring:rgba(255,255,255,.10)}}
:root[data-theme=dark]{--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;
--goodtext:#53c556;--neutral:#9c9c9c;--band:#383838;--ring:rgba(255,255,255,.10)}
body{margin:0;background:var(--page);color:var(--ink);font:14px/1.55 system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif}
main{max-width:1180px;margin:0 auto;padding:20px}
h1{font-size:22px;margin:4px 0 8px}h2{font-size:17px;margin:28px 0 8px}
.card{background:var(--surface);border:1px solid var(--ring);border-radius:8px;padding:14px 16px;margin:10px 0}
.synthetic{background:var(--warn);color:#0b0b0b;font-weight:700;padding:12px 16px;border-radius:8px;font-size:16px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--ink2);font-weight:600}td.num{text-align:right;white-space:nowrap}
.muted{color:var(--ink2)}.good{color:var(--goodtext);font-weight:600}.bad{color:var(--bad);font-weight:600}
code,pre{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px}
pre{white-space:pre-wrap;background:var(--page);padding:10px;border-radius:6px;border:1px solid var(--ring)}
.tag{display:inline-block;padding:0 6px;border-radius:4px;border:1px solid var(--ring);font-size:12px}
button{font:inherit;background:var(--surface);color:var(--ink);border:1px solid var(--axis);border-radius:6px;padding:2px 10px;cursor:pointer}
svg text{fill:var(--ink2);font-size:11px}
details summary{cursor:pointer}
"""

JS = """
(function(){var b=document.getElementById('theme');var r=document.documentElement;
b.addEventListener('click',function(){var t=r.getAttribute('data-theme');
var dark=t?t==='dark':matchMedia('(prefers-color-scheme: dark)').matches;r.setAttribute('data-theme',dark?'light':'dark');});})();
"""


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def fmt(v, unit="") -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        a = abs(v)
        s = f"{v:,.0f}" if a >= 1000 else f"{v:.1f}" if a >= 10 else f"{v:.3g}"
    else:
        s = str(v)
    return s + (f" {unit}" if unit else "")


def side_text(side: dict) -> str:
    parts = [f"{k}={v}" for k, v in side["env"].items()] + side["args"] + [f"{k}: {v}" for k, v in side["set"].items()]
    if side.get("model"):
        parts.append(f"模型 {side['model']}")
    return " ".join(parts) or "默认"


def verdict_text(m: dict) -> tuple[str, str]:
    good, bad = KIND_BETTER_ZH.get(m.get("kind", "info"), ("更好", "更差"))
    v = m.get("verdict")
    if v == "better":
        return good, "good"
    if v == "worse":
        return bad, "bad"
    return "未定", "muted"


def summ(s: dict | None, unit="") -> str:
    if not s:
        return "—"
    return f"{fmt(s['median'], unit)} <span class=muted>[{fmt(s['min'])}–{fmt(s['max'])}, n={s['n']}]</span>"


def effect_chart(rows: list[dict]) -> str:
    """One row per switch: the primary metric's gain, B's range as a whisker, the noise floor as a band."""
    if not rows:
        return "<p class=muted>没有测到可比较的主指标。</p>"
    lim = 0.05
    for r in rows:
        lim = max(lim, abs(r["gain"]), abs(r["lo"]), abs(r["hi"]), r["floor"] or 0)
    lim = min(lim * 1.15, 3.0)
    width, left, right, rowh = 760, 200, 90, 22
    plot = width - left - right
    height = 30 + rowh * len(rows)

    def x(g):
        g = max(-lim, min(lim, g))
        return left + (g + lim) / (2 * lim) * plot

    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="各开关主指标的效果">']
    for t in (-lim, -lim / 2, 0, lim / 2, lim):
        parts.append(
            f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="18" y2="{height - 4}" stroke="var(--grid)" stroke-width="1"/>'
        )
        parts.append(f'<text x="{x(t):.1f}" y="12" text-anchor="middle">{t:+.0%}</text>')
    parts.append(
        f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="18" y2="{height - 4}" stroke="var(--axis)" stroke-width="1.5"/>'
    )
    for i, r in enumerate(rows):
        y = 30 + i * rowh
        color = {"better": "var(--good)", "worse": "var(--bad)"}.get(r["verdict"], "var(--neutral)")
        if r["floor"]:
            parts.append(
                f'<rect x="{x(-r["floor"]):.1f}" y="{y - 7}" width="{x(r["floor"]) - x(-r["floor"]):.1f}" height="14" '
                f'fill="var(--band)" rx="2"/>'
            )
        parts.append(
            f'<line x1="{x(r["lo"]):.1f}" x2="{x(r["hi"]):.1f}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="2"/>'
        )
        parts.append(
            f'<circle cx="{x(r["gain"]):.1f}" cy="{y}" r="4.5" fill="{color}" stroke="var(--surface)" stroke-width="2">'
            f"<title>{esc(r['id'])}：{r['gain']:+.2%}（B 的范围 {r['lo']:+.2%} 到 {r['hi']:+.2%}，噪声底 ±{(r['floor'] or 0):.2%}）{esc(r['vt'])}</title></circle>"
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4}" text-anchor="end" style="fill:var(--ink)">{esc(r["id"])}</text>'
        )
        parts.append(f'<text x="{width - right + 8}" y="{y + 4}">{r["gain"]:+.1%} {esc(r["vt"])}</text>')
    parts.append("</svg>")
    parts.append(
        "<p class=muted>点：B 相对 A 的中位数变化（向右为更好，已按“越大越好/越小越好”换算）；线：B 各次的范围；"
        "灰带：A/A 噪声底。灰色点是未定：差异在噪声内或两侧样本重叠，不算收益。</p>"
    )
    return "".join(parts)


def page(res: dict) -> str:
    m = res["machine"]
    g = m.get("gpu", {})
    out = [
        '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>RTX 5090 卡上实验结果{'（合成数据）' if res['synthetic'] else ''}</title>",
        f"<style>{CSS}</style></head><body><main>",
    ]
    if res["synthetic"]:
        out.append(
            '<div class="synthetic">合成数据：本页由 dry-run 用假的可执行文件生成，所有数字都是编造的，'
            "不是任何显卡上的测量。只用来检查流程与页面。</div>"
        )
    out.append(
        '<div style="display:flex;justify-content:space-between;align-items:center">'
        '<h1>卡上实验结果</h1><button id="theme" type="button">浅色 / 深色</button></div>'
    )
    state_zh = {"done": "完成", "interrupted": "被中断（可续跑）", "budget": "时间预算用完（可续跑）"}.get(
        res["state"], res["state"]
    )
    out.append(
        f"<p class=muted>生成于 {esc(res['generated'])}；状态：{esc(state_zh)}；每侧重复 {res['repeats']} 次，"
        f"A B B A 交替；目录表 <code>{esc(res['catalog'])}</code></p>"
    )
    # machine
    out.append("<h2>机器</h2><div class=card><table>")
    rows = [
        ("显卡", g.get("name")),
        ("UUID", g.get("uuid")),
        ("PCI", g.get("pci.bus_id")),
        ("驱动", g.get("driver_version")),
        ("功率上限", g.get("power.limit [W]")),
        ("默认功率上限", g.get("power.default_limit [W]")),
        ("SM 时钟（当前/最大）", f"{g.get('clocks.current.sm [MHz]', '?')} / {g.get('clocks.max.sm [MHz]', '?')}"),
        (
            "PCIe（当前/最大）",
            f"Gen{g.get('pcie.link.gen.current', '?')} x{g.get('pcie.link.width.current', '?')} / "
            f"Gen{g.get('pcie.link.gen.max', '?')} x{g.get('pcie.link.width.max', '?')}",
        ),
        ("显存", g.get("memory.total [MiB]")),
        ("持久模式", g.get("persistence_mode")),
        ("开始时卡上的其他进程", "；".join(m.get("other_processes", [])) or "无"),
        ("nvcc", m.get("nvcc")),
        ("复制引擎数（deviceQuery）", m.get("device_query")),
        ("提交", m.get("git_head")),
        ("未提交的已跟踪文件", m.get("git_dirty_files")),
        (
            "主机",
            f"{m.get('host', {}).get('cpu')}，{m.get('host', {}).get('cpus')} 个 CPU，{m.get('host', {}).get('mem_gib')} GiB",
        ),
        ("清除的环境变量", " ".join(m.get("scrubbed_env", [])) or "无"),
        ("缺少的工具", " ".join(m.get("missing_tools", [])) or "无"),
        (
            "换卡时丢掉的步骤",
            "；".join(f"{c['uuid']}：{c['steps_dropped']} 步" for c in res.get("previous_cards", [])) or "无",
        ),
    ]
    if m.get("gpu_error"):
        rows.insert(0, ("显卡信息错误", m["gpu_error"]))
    for k, v in rows:
        out.append(f"<tr><th>{esc(k)}</th><td>{esc(v if v is not None else '—')}</td></tr>")
    out.append("</table></div>")
    # baseline against best
    out.append("<h2>基线与最佳组合</h2><div class=card>")
    comb = res["combined"]
    if comb.get("rounds"):
        for rnd in comb["rounds"]:
            st = "确认" if rnd["confirmed"] else ("未完成" if not rnd["complete"] else "未确认")
            out.append(f"<p>第 {rnd['round'] + 1} 轮合并：{esc('、'.join(rnd['members']))}（{st}）</p>")
            out.append(
                "<table><tr><th>负载（代表实验）</th><th>主指标</th><th>基线 A</th><th>全部开关</th><th>变化</th>"
                "<th>单项收益之和</th><th>判定</th></tr>"
            )
            indiv = {w["id"]: w["gain"] for w in comb["winners"]}
            for row in rnd["groups"]:
                pm = row["metric"] or {}
                vt, cls = verdict_text(pm) if pm else ("—", "muted")
                members_here = [
                    mid
                    for mid in rnd["members"]
                    if any(w["id"] == mid and w["group"] == row["group"] for w in comb["winners"])
                ]
                total = sum(indiv.get(x, 0) for x in members_here)
                role = "" if row.get("role", "winner") == "winner" else "（同开关的其他负载：要求不变差）"
                out.append(
                    f"<tr><td>{esc(row['experiment'])}{esc(role)}</td><td>{esc(row['primary'])}</td>"
                    f"<td class=num>{summ(pm.get('a'), pm.get('unit', ''))}</td><td class=num>{summ(pm.get('b'), pm.get('unit', ''))}</td>"
                    f"<td class=num>{fmt_gain(pm)}</td><td class=num>{total:+.1%}</td><td class={cls}>{esc(vt)}</td></tr>"
                )
            out.append("</table>")
            for a in rnd.get("against", []):
                out.append(f"<p class=bad>合并被 {esc(a['id'])} 否定：{esc(a['why'])}</p>")
        out.append(
            "<p class=muted>收益不能相加：最佳组合在每个受影响的负载上重新对基线测一次；某一组没有确认时，"
            "去掉其中单项收益最小的开关再测。</p>"
        )
    else:
        out.append("<p>没有开关同时满足“逐位相同、更快、对照组为默认设置”，所以没有合并运行。</p>")
    for w in comb.get("blocked", []):
        why = "；".join(f"{a['id']}：{a['why']}" for a in w["against"])
        out.append(f"<p class=bad>{esc(w['id'])} 在本实验中更快，但不导出：{esc(why)}</p>")
    out.append("<p><b>best.env</b></p><pre>" + esc(res["best_env"]) + "</pre></div>")
    # effects
    ab = [x for x in res["experiments"] if x.get("speed") and not x["speed"].get("record")]
    chart_rows = []
    for x in ab:
        pm = x["speed"]["metrics"].get(x["primary"])
        if not pm or pm.get("gain") is None or not pm.get("a") or not pm.get("b"):
            continue
        a_med = pm["a"]["median"]
        sign = 1 if pm["better"] == "higher" else -1
        lo = sign * (pm["b"]["min"] - a_med) / abs(a_med) if a_med else 0
        hi = sign * (pm["b"]["max"] - a_med) / abs(a_med) if a_med else 0
        chart_rows.append(
            {
                "id": x["id"],
                "gain": pm["gain"],
                "lo": min(lo, hi),
                "hi": max(lo, hi),
                "floor": pm.get("floor"),
                "verdict": pm.get("verdict"),
                "vt": verdict_text(pm)[0],
            }
        )
    out.append("<h2>每个开关的效果（主指标）</h2><div class=card>" + effect_chart(chart_rows) + "</div>")
    out.append(
        "<div class=card style='overflow-x:auto'><table><tr><th style='width:24%'>实验、类别与正确性</th><th>指标</th><th>A</th><th>B</th>"
        "<th>变化</th><th>噪声底</th><th>判定</th><th style='width:18%'>规则</th></tr>"
    )
    for x in ab:
        c = x["correctness"]
        sp = x["speed"]
        first = True
        names = [x["primary"]] + [n for n in sp["metrics"] if n != x["primary"]]
        for n in names:
            mv = sp["metrics"].get(n)
            if not mv:
                continue
            vt, cls = verdict_text(mv)
            lead = ""
            if first:
                rs = len([k for k in names if sp["metrics"].get(k)])
                outcome = OUTCOME_ZH.get(sp["outcome"], sp["outcome"])
                lead = (
                    f"<td rowspan={rs}><b>{esc(x['id'])}</b><br><span class=muted>{esc(x['title'])}</span><br>"
                    f"<span class=muted>A：{esc(side_text(x['a']))}<br>B：{esc(side_text(x['b']))}</span>"
                    + (
                        f"<br><span class=tag>{sp['contended_runs']} 次运行时卡上有其他进程</span>"
                        if sp["contended_runs"]
                        else ""
                    )
                    + f"<br><span class=tag>{esc(CLASS_ZH[x['class']])}</span> 正确性：{esc(STATUS_ZH.get(c['status'], c['status']))}"
                    + (f"<br><span class=muted>{esc(c.get('why', ''))}</span>" if c.get("why") else "")
                    + "</td>"
                )
                rule = f"<td rowspan={rs}>{esc(outcome)}<br><span class=muted>{esc(x['pass'])}</span></td>"
            out.append(
                f"<tr>{lead}<td>{esc(mv.get('label', n))}{' ★' if n == x['primary'] else ''}</td>"
                f"<td class=num>{summ(mv.get('a'), mv.get('unit', ''))}</td><td class=num>{summ(mv.get('b'), mv.get('unit', ''))}</td>"
                f"<td class=num>{fmt_gain(mv)}</td><td class=num>{'±%.2f%%' % (mv['floor'] * 100) if mv.get('floor') is not None else '—'}"
                f"<br><span class=muted>{esc(mv.get('floor_source', ''))}</span></td>"
                f"<td class={cls}>{esc(vt)}<br><span class=muted>{esc(mv.get('why', ''))}</span></td>{rule if first else ''}</tr>"
            )
            first = False
    out.append(
        "</table><p class=muted>★ 主指标。“变化”是 B 的中位数相对 A 的中位数；方括号里是最小–最大与次数。</p></div>"
    )
    # memory
    memrows = []
    for x in ab:
        for n, mv in x["speed"]["metrics"].items():
            if mv.get("kind") in ("memory", "capacity"):
                memrows.append((x, n, mv))
    out.append("<h2>显存与容量</h2><div class=card>")
    if memrows:
        out.append("<table><tr><th>实验</th><th>指标</th><th>A</th><th>B</th><th>变化</th><th>判定</th></tr>")
        for x, n, mv in memrows:
            vt, cls = verdict_text(mv)
            out.append(
                f"<tr><td>{esc(x['id'])}</td><td>{esc(mv.get('label', n))}</td><td class=num>{summ(mv.get('a'), mv.get('unit', ''))}</td>"
                f"<td class=num>{summ(mv.get('b'), mv.get('unit', ''))}</td><td class=num>{fmt_gain(mv)}</td><td class={cls}>{esc(vt)}</td></tr>"
            )
        out.append("</table>")
    else:
        out.append("<p class=muted>没有测到显存或容量指标。</p>")
    out.append("</div>")
    # records
    recs = [x for x in res["experiments"] if x.get("speed") and x["speed"].get("record")]
    if recs:
        out.append("<h2>只记录的测量（没有 A/B）</h2><div class=card><table><tr><th>实验</th><th>读到的值</th></tr>")
        for x in recs:
            vals = x["speed"]["values"]
            out.append(
                f"<tr><td><b>{esc(x['id'])}</b><br><span class=muted>{esc(x['title'])}</span></td><td><code>"
                f"{esc(json.dumps(vals, ensure_ascii=False)[:600])}</code></td></tr>"
            )
        out.append("</table></div>")
    # not measured
    out.append("<h2>没有测量的</h2><div class=card><table><tr><th>实验</th><th>原因</th></tr>")
    for nm in res["not_measured"]:
        out.append(f"<tr><td>{esc(nm['id'])}</td><td>{esc(nm['reason'])}</td></tr>")
    manual_reads = [x for x in res["experiments"] if x.get("manual_reads")]
    out.append("</table>")
    if manual_reads:
        out.append(
            "<details><summary>每个实验中需要人工读的部分（nsys、ncu、日志里的计数等，本命令不自动判断）</summary><table>"
        )
        for x in manual_reads:
            out.append(f"<tr><td>{esc(x['id'])}</td><td>{esc(x['manual_reads'])}</td></tr>")
        out.append("</table></details>")
    out.append("</div>")
    out.append(
        "<h2>判定规则</h2><div class=card><p>每侧的值是重复次数的中位数，范围是最小到最大。噪声底来自同一基线配置的 A/A 运行"
        "（基线按 A B B A 的顺序测 2n 次，分成两个假的一侧）：取最小噪声（默认 1%）、两半中位数的相对差、两半各自相对范围的一半中的最大者。"
        "B 相对 A 的变化不超过噪声底时判为未定；超过时，只有 B 的每一次都好于（差于）A 的每一次才判为更好（更差），否则未定。"
        "噪声内的差异从不算作收益。best.env 只收逐位相同、主指标是速度且判为更快、对照组为默认设置、本次没有任何同开关的实验反对（失败、未测完、输出不同、变慢或显存与容量变差）、并在合并运行中再次确认的开关。</p></div>"
    )
    out.append(f"<script>{JS}</script></main></body></html>")
    return "\n".join(out)


def fmt_gain(mv: dict) -> str:
    d = mv.get("delta")
    if d is None or d != d or abs(d) == float("inf"):
        return "—"
    return f"{d:+.2%}"
