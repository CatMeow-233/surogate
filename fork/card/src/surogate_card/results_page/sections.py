"""The sections of the results page, in reading order. Each function returns escaped HTML."""

from __future__ import annotations

import json
import re

from . import charts as CH
from . import view as V
from .fmt import bare, esc, finite, pct, value

CONVENTION = (
    "百分比都写成改善：正数是变好（更快、更省、更大），负数是变差；越低越好的指标（毫秒、GiB）变小时也是正数，"
    "数值本身的变化写在完整结果的“改善（数值变化）”一栏。"
)

SOURCE_TEXT = {
    "combined": "合并运行：全部入选的开关一起打开，在每个受影响的负载上对基线重新测量（收益不能相加）。",
    "unconfirmed": "合并运行的最后一轮：没有在每个负载上再次确认，所以 best.env 不导出这些开关。",
    "single": "没有合并运行：这些是单项判为更好的开关，各自对自己的基线测量，没有一起确认过。",
    "none": "没有开关判为更好：这些是变化最大的几项，B 的变化在噪声底内，或超出噪声底但检验分不出（p > α）。",
}


def _recovered_text(sp: dict) -> str:
    """The B runs of a series that failed once and were run again in their place (Session.analyse "recovered")."""
    n = sp.get("recovered") or 0
    if not n:
        return ""
    errors = "；".join(str(e) for e in sp.get("recovered_errors") or [] if e)
    return f"；B 侧有 {n} 次运行失败，各自再跑通过，原位重跑" + (f"（{errors}）" if errors else "")


# -- the top: a synthetic warning, then the colour field with the finding ---------------------------------


def synthetic_strip(res: dict) -> str:
    if not res.get("synthetic"):
        return ""
    return (
        '<div class="synthetic" role="note"><div class="wrap"><b>合成数据</b>'
        "本页由 dry-run 用假的可执行文件生成，所有数字都是编造的，不是任何显卡上的测量；只用来检查流程与页面。</div></div>"
    )


def field(res: dict, hv: dict) -> str:
    c = V.counts(res)
    ao = V.all_on(res)
    tone = "gain" if hv["source"] == "combined" else "none"
    if ao["rows"]:
        tone = "gain" if any(r["state"] == "better" for r in ao["rows"]) else "none"
    if V.state_notes(res) and tone != "gain":
        tone = "open"
    meta = " · ".join(esc(p) for p in V.machine_line(res))
    tally = []
    if ao["rows"]:
        n = {
            k: sum(1 for r in ao["rows"] if r["state"] == k)
            for k in ("better", "undecided", "worse", "fail", "baseline", "crashed")
        }
        done = n["better"] + n["undecided"] + n["worse"]
        tally.append(
            f"全部开关一起：{len(ao['rows'])} 行，{done} 行测完（{n['better']} 更好 · {n['undecided']} 未定 · {n['worse']} 更差）"
            + (f"，{n['fail']} 行正确性未通过" if n["fail"] else "")
            + (f"，{n['crashed']} 行速度运行失败" if n["crashed"] else "")
            + (f"，{n['baseline']} 行默认设置失败" if n["baseline"] else "")
        )
    if c["ab"]:
        tally.append(f"{c['ab']} 个 A/B 测完主指标：{c['better']} 更好 · {c['undecided']} 未定 · {c['worse']} 更差")
    if c["fail"]:
        tally.append(f"{c['fail']} 个正确性未通过")
    if c["not_measured"]:
        tally.append(f"{c['not_measured']} 个没有测量")
    if c["record"]:
        tally.append(f"{c['record']} 个只记录")
    notes = "".join(f"<li>{esc(n)}</li>" for n in V.state_notes(res))
    out = [
        f'<header class="field tone-{tone}"><div class="wrap">',
        f'<div class="meta"><span>{meta}</span><button id="theme" type="button" aria-label="切换配色">配色：自动</button></div>',
        f"<h1>{nowrap(V.all_on_headline(res, ao) if ao['rows'] else V.headline(res, hv), V.tokens(res))}</h1>",
    ]
    if c["fail"]:
        out.append(
            f'<p class="fail-line"><a href="#problems">{c["fail"]} 个开关正确性未通过，不测速度、不进 best.env：看名单</a></p>'
        )
    if tally:
        out.append(f'<p class="tally">{esc("；".join(tally))}</p>')
    if notes:
        out.append(f'<ul class="open">{notes}</ul>')
    figures = V.all_on_figures(res, ao) if ao["rows"] else V.family_figures(res, hv) if c["ab"] else []
    out.append('<div class="figs">' if figures else "")
    for f in figures:
        syn = '<em class="syn">合成</em>' if res.get("synthetic") and f["state"] == "gain" else ""
        out.append(
            f'<div class="fig st-{f["state"]}"><div class="fig-t">{esc(f["title"])}</div>'
            f'<div class="fig-n"><span class="big">{esc(f["big"])}</span>'
            f'<span class="word">{esc(f["word"])}</span>{syn}</div>'
            + (
                f'<div class="fig-ab"><span>{esc(f["ab"]["a"])}</span><i>→</i><span>{esc(f["ab"]["b"])}</span>'
                f"<small>{esc(f['ab']['unit'])}</small></div>"
                if f.get("ab")
                else ""
            )
            + f'<div class="fig-w">{esc(f["what"])}</div>'
            + (f'<div class="fig-s">{esc(f["where"])}</div>' if f["where"] else "")
            + (f'<div class="fig-q">{esc(f["qualifier"])}</div>' if f["qualifier"] else "")
            + "</div>"
        )
    out.append("</div></div></header>" if figures else "</div></header>")
    return "".join(out)


def nowrap(text: str, tokens: list[str]) -> str:
    """Escapes text and keeps ids and model names whole (no line break at their hyphens)."""
    out = esc(text)
    if not tokens:
        return out
    pat = re.compile("|".join(re.escape(esc(t)) for t in tokens))
    # a token longer than a phone line may still break there (class "long": nowrap only on wide screens)
    return pat.sub(lambda m: f'<span class="nw{" long" if len(m.group(0)) > 18 else ""}">{m.group(0)}</span>', out)


def nothing_yet(res: dict) -> str:
    """The section that replaces the charts when nothing was measured at all."""
    n = len(res.get("not_measured") or [])
    what = (
        f"下面的“没有测量的”列出了这 {n} 个实验各缺什么（输入、构建或工具），补上之后用同样的命令续跑即可；"
        if n
        else "这次会话没有选中实验，或者还没有跑到任何一步；"
    )
    return (
        '<section class="sec" id="nothing"><h2>还没有数字</h2>'
        f'<p class="lede">{esc(what)}<code>fork/dev card list</code> 也会逐个列出能否运行。</p></section>'
    )


def all_on(res: dict) -> str:
    """The first chart of a session with all-on rows: default against every switch of the row together."""
    ao = V.all_on(res)
    if not ao["rows"] and not ao["manual"]:
        return ""
    out = [
        '<section class="sec" id="allon"><h2>全部开关一起打开</h2>',
        '<p class="lede">每个负载一行：A 是默认设置，B 一起打开这个负载适用的全部“逐位相同”开关（设置来自 '
        "<code>fork/card/profiles/*.env</code>，展开每行看是哪些、不含哪些、为什么）。先比较输出，只有逐位相同的行才测速度；"
        f"每侧先 {esc(res.get('repeats') or 2)} 次、按 A B B A 交替（未定而超出噪声底的行最多加到 3 倍），"
        "噪声底取 A 侧自身的离散（快速会话不做 A/A），更好与更差还要过 t 检验。"
        f"这是单行测量，不是合并运行，不进入 best.env。{esc(CONVENTION)}</p>",
    ]
    for blk in ao["blocks"]:

        def label(r):
            main = esc(r["model"] or r["id"])
            sub = f"{esc(r['id'])} · {esc(r['label'])} · {esc(r['switches'])} 个开关"
            return main, sub

        unit = " · ".join(v for v in (V.FAMILY_ZH.get(blk["family"], ""), blk["unit"]) if v)
        out.append(CH.paired_bars(blk["rows"], blk["max"], unit, blk["better"], "默认", "全部开", label))
    if ao["blocks"]:
        out.append(
            '<p class="legend"><span><i class="key a"></i>默认设置</span>'
            '<span><i class="key b"></i>全部开关一起：实心蓝色是超出噪声地更好，</span>'
            '<span><i class="key u"></i>空心灰色是未定，橙色是更差</span>'
            '<span><i class="key w"></i>细线：各次运行的最小到最大</span></p>'
        )
    others = [r for r in ao["rows"] if not r["bar"]]
    if others:
        word = {
            "fail": "正确性未通过",
            "baseline": "默认设置失败",
            "pending": "还没有测完",
            "missing": "没有测量",
            "worse": "更差",
            "undecided": "未定",
            "crashed": "速度运行失败",
        }
        out.append('<ul class="ao-other">')
        for r in others:
            out.append(
                f'<li class="st-{esc(r["state"])}"><b>{esc(r["id"])}</b> {esc(word.get(r["state"], r["state"]))}'
                f"<small>{esc(r['note'])}</small></li>"
            )
        out.append("</ul>")
    nexts = [(r, V.bisect_view(r, V.last_inputs_file(res))) for r in ao["rows"]]
    nexts = [(r, bv) for r, bv in nexts if bv]
    if nexts:
        out.append(
            '<h3 id="bisect">下一步：二分</h3><p class="hint">没有通过或不更好的行，按开关对半拆开再测（先查正确性，再测速度），'
            "直到单个开关；两半各自通过、只有一起才不通过时，再找出相互作用的一对。每一步对同一个默认设置。</p>"
        )
    for r, bv in nexts:
        out.append(
            f'<div class="ao-next {"bad" if bv["tone"] == "bad" else ""}"><h4>{esc(r["id"])}：{esc(bv["title"])}</h4>'
            f"<p>{esc(bv['next'])}</p>"
        )
        if bv["steps"]:
            out.append('<table class="mt"><thead><tr><th>步骤</th><th>打开的开关</th><th>结果</th></tr></thead><tbody>')
            for st in bv["steps"]:
                out.append(
                    f'<tr><td data-l="步骤">{esc(st["role"])}（{esc(st["n"])} 个）</td>'
                    f'<td data-l="开关">{esc(st["switches"])}</td>'
                    f'<td data-l="结果" class="{CH.VCLASS.get(st["verdict"], "v-undecided")}"><b>{esc(st["result"])}</b>'
                    + ("<small>这一半有问题：继续拆</small>" if st["bad"] else "")
                    + "</td></tr>"
                )
            out.append("</tbody></table>")
        out.append("</div>")
    for r in ao["rows"]:
        out.append(_all_on_switches(r))
    for m in ao["manual"]:
        out.append(
            f'<details class="block"><summary><h3>{esc(m["id"])}</h3><span>没有这一行</span></summary>'
            f'<p>{esc(m["title"])}</p><p class="hint">{esc(m["why"])}</p></details>'
        )
    out.append("</section>")
    return "".join(out)


def _all_on_switches(r: dict) -> str:
    state = {
        "better": "更好",
        "worse": "更差",
        "undecided": "未定",
        "fail": "正确性未通过",
        "baseline": "默认设置失败",
        "pending": "还没有测完",
        "missing": "没有测量",
        "crashed": "速度运行失败",
    }.get(r["state"], r["state"])
    if r.get("worse_other"):
        state += "，但" + "、".join(r["worse_other"])
    if r.get("caveat"):
        state += f"（{r['caveat']}）"
    out = [
        f'<details class="block"><summary><h3>{esc(r["id"])}</h3><span>{len(r["switches"])} 个开关 · {esc(state)}</span></summary>',
        f"<p>{esc(r['title'])}</p>",
        '<table class="mt"><thead><tr><th>变量</th><th>topic</th><th>作用</th></tr></thead><tbody>',
    ]
    for v in r["switches"]:
        out.append(
            f'<tr><td data-l="变量"><code>{esc(v.get("name"))}={esc(v.get("value"))}</code></td>'
            f'<td data-l="topic">{esc(v.get("topic"))}</td><td data-l="作用">{esc(v.get("desc"))}</td></tr>'
        )
    out.append("</tbody></table>")
    files = "、".join(f"fork/card/profiles/{p}.env" for p in r["profiles"])
    if files:
        out.append(
            f'<p class="hint">来源：<code>{esc(files)}</code>；手动使用：<code>set -a; . &lt;文件&gt;; set +a</code>。</p>'
        )
    if r["excluded"]:
        out.append(
            '<h4>不在这一行的开关</h4><ul class="ao-ex">'
            + "".join(f"<li>{esc(e)}</li>" for e in r["excluded"])
            + "</ul>"
        )
    if r["pass"]:
        out.append(f'<p class="hint">判据：{esc(r["pass"])}</p>')
    out.append("</details>")
    return "".join(out)


def hero_chart(res: dict, hv: dict) -> str:
    out = ['<section class="sec" id="best"><h2>基线与最佳组合</h2>']
    if not hv["blocks"]:
        out.append('<p class="empty">没有可比较的速度测量。</p>')
        out.append(problems(res))
        out.append("</section>")
        return "".join(out)
    out.append(f'<p class="lede">{esc(SOURCE_TEXT[hv["source"]])}{esc(CONVENTION)}</p>')
    b_name = {"combined": "合并后", "unconfirmed": "合并后"}.get(hv["source"], "开关 B")
    if hv["members"]:
        out.append(f'<p class="members">一起打开：{"".join(f"<code>{esc(m)}</code>" for m in hv["members"])}</p>')
    for blk in hv["blocks"]:

        def label(r):
            main = esc(r["model"] or r["id"])
            sub = esc(r["id"]) + (f" · {esc(r['label'])}" if r["label"] else "")
            if r["role"] == "sibling":
                sub += " · 同开关的其他负载：要求不变差"
            if not r["a_default"]:
                sub += f" · A：{esc(r['a_text'])}"
            return main, sub

        unit = " · ".join(v for v in (V.FAMILY_ZH.get(blk["family"], ""), blk["unit"]) if v)
        out.append(CH.paired_bars(blk["rows"], blk["max"], unit, blk["better"], "基线", b_name, label))
    out.append(
        '<p class="legend"><span><i class="key a"></i>'
        + ("基线：默认设置" if hv["a_default"] else "基线：各实验的 A 侧（不是默认设置的，在行下写出）")
        + "</span>"
        f'<span><i class="key b"></i>{esc(b_name)}：实心蓝色是超出噪声地更好，</span>'
        '<span><i class="key u"></i>空心灰色是未定，橙色是更差</span>'
        '<span><i class="key w"></i>细线：各次运行的最小到最大</span></p>'
    )
    out.append(problems(res))
    out.append("</section>")
    return "".join(out)


def problems(res: dict) -> str:
    p = V.problems(res)
    items = []
    if p["fail"]:
        li = "".join(
            f"<li><b>{esc(f['id'])}</b> {esc(f['title'])}<small>{esc(f['why'])}</small></li>" for f in p["fail"][:12]
        )
        more = f"<li>以及另外 {len(p['fail']) - 12} 个，见“完整结果”。</li>" if len(p["fail"]) > 12 else ""
        items.append(
            f'<div class="warn"><h3>正确性未通过：{len(p["fail"])} 个开关</h3><p>这些开关的输出与基线不符或检查失败，没有测速度，也不会进入 best.env。</p><ul>{li}{more}</ul></div>'
        )
    if p["failed_runs"]:
        li = "".join(
            f"<li><b>{esc(f['id'])}</b> 失败 {esc(f['n'])} 次<small>{esc('；'.join(map(str, f['errors'])))}</small></li>"
            for f in p["failed_runs"]
        )
        items.append(
            f'<div class="warn"><h3>速度运行失败</h3><p>失败之后这一串停下，结果判为未定。</p><ul>{li}</ul></div>'
        )
    if p["blocked"]:
        li = "".join(f"<li><b>{esc(b['id'])}</b><small>{esc(b['why'])}</small></li>" for b in p["blocked"])
        items.append(
            f'<div class="warn"><h3>单项更快但不导出</h3><p>同一开关的其他实验反对（best.env 对所有负载都生效）。</p><ul>{li}</ul></div>'
        )
    if p["contended"]:
        li = "".join(f"<li><b>{esc(c['id'])}</b> {esc(c['n'])} 次运行时卡上有其他进程</li>" for c in p["contended"])
        items.append(f'<div class="warn soft"><h3>卡上有其他进程</h3><ul>{li}</ul></div>')
    return f'<div class="problems" id="problems">{"".join(items)}</div>' if items else ""


# -- the effect of every switch ------------------------------------------------------------------------


def effects(res: dict) -> str:
    rows = V.effect_rows(res)
    skipped: dict[str, int] = {}
    for x in V.experiments(res):
        st = (x.get("correctness") or {}).get("status")
        if x.get("mode") == "manual" or st in V.NOT_RUN:
            skipped[V.family(x)] = skipped.get(V.family(x), 0) + 1
    out = [
        '<section class="sec" id="effects"><h2>每个开关的效果</h2>',
        '<p class="lede">每行一个实验的主指标：点是 B 相对 A 的中位数变化，向右是变好；横线是 B 各次运行的范围；'
        "灰带是 A/A 噪声底。蓝点超出噪声且通过检验；空心灰点是未定，不算收益；橙点是更差。"
        "每个类别里速度与内存、容量分开画，各有自己的横轴。"
        f"{esc(CONVENTION)}</p>",
        CH.effect_chart(rows, skipped),
        "</section>",
    ]
    return "".join(out)


# -- memory and capacity -------------------------------------------------------------------------------


def memory(res: dict) -> str:
    mv = V.memory(res)
    out = ['<section class="sec" id="memory"><h2>显存与容量</h2>']
    if not (mv["gib"]["rows"] or mv["host"]["rows"] or mv["tokens"]["rows"] or mv["starts"] or mv["starts_same"]):
        out.append('<p class="empty">没有测到显存或容量指标。</p></section>')
        return "".join(out)

    def label(r):
        tag = "" if r["class"] in ("identical", "") else f" · {esc(V.CLASS_ZH.get(r['class'], r['class']))}"
        return esc(r["id"]), esc(r["label"]) + (f" · {esc(r['model'])}" if r["model"] else "") + tag

    if mv["starts"]:
        out.append('<h3>能否启动</h3><div class="starts">')
        for r in mv["starts"]:
            out.append(
                f'<div class="start {CH.VCLASS[r["verdict"]]}"><b>{esc(r["id"])}</b>'
                f"{_start_cell('A', r['a'])}<span class=arrow>→</span>{_start_cell('B', r['b'])}</div>"
            )
        out.append("</div>")
    if mv["starts_same"]:
        out.append(f'<p class="fx-more">另有 {mv["starts_same"]} 个实验两侧每次都能启动。</p>')
    if mv["tokens"]["rows"]:
        out.append("<h3>KV 容量</h3>")
        out.append(CH.paired_bars(mv["tokens"]["rows"], mv["tokens"]["max"], "token", "higher", "A", "B", label))
    if mv["gib"]["rows"]:
        out.append("<h3>显存（预留与峰值）</h3>")
        out.append(CH.paired_bars(mv["gib"]["rows"], mv["gib"]["max"], "GiB", "lower", "A", "B", label))
    if mv["host"]["rows"]:
        out.append('<h3>主机内存</h3><p class="hint">进程的最大常驻内存（/usr/bin/time），不是显存，单独一个刻度。</p>')
        out.append(CH.paired_bars(mv["host"]["rows"], mv["host"]["max"], "GiB", "lower", "A", "B", label))
    if mv["unstarted"]:
        out.append(
            f'<p class="fx-more">{esc("、".join(mv["unstarted"]))}：有一侧没有每次都启动，'
            "它的显存与容量读数是启动失败留下的，不可比，不画出来。</p>"
        )
    if mv["hidden_peaks"]:
        out.append(
            f'<p class="fx-more">另有 {mv["hidden_peaks"]} 个实验的显存峰值在噪声内（未定），不画出来；数字在“完整结果”里。</p>'
        )
    out.append("</section>")
    return "".join(out)


def _start_cell(side: str, s: dict | None) -> str:
    if not s or not finite(s.get("median")):
        return f'<span class="cell">{side}：没有读到</span>'
    ok, n = V.start_runs(s)
    word = "能启动" if ok == n else ("拒绝启动" if ok == 0 else "有时拒绝启动")
    return (
        f'<span class="cell {"ok" if ok == n else "no"}">{side}：{word}'
        f"<small>{esc(f'{n} 次中 {ok} 次启动' if n else '')}</small></span>"
    )


# -- speculative decoding --------------------------------------------------------------------------------


def speculative(res: dict) -> str:
    # a chart against the number of drafts needs at least two of them; one count is in the effect chart
    panels = [CH.line_panel(p) for p in V.speculative(res) if len(p["drafts"]) >= 2]
    panels = [p for p in panels if p]
    if not panels:
        return ""
    return (
        '<section class="sec" id="spec"><h2>投机解码：草稿数</h2>'
        '<p class="lede">每个模型一组：横轴是草稿数，每条线是一种其余设置不变的配置，用线型与点的形状区分。'
        "开关改变草稿数时，一条线连起 A 与 B；草稿数固定、只改环境变量时（两侧草稿数相同），A 与 B 各一条线，"
        "灰色的线是 A。只有实际测过的草稿数才有点（“不投机”只在 A 侧不投机时出现）。"
        "实心蓝点：B 超出噪声地快于 A；空心点：未定；橙点：更慢；接受率用黑色。</p>"
        f'<div class="lcs">{"".join(panels)}</div></section>'
    )


# -- details ---------------------------------------------------------------------------------------------


UTIL_LEVEL = {"yes": "是", "partly": "部分", "no": "否", "unknown": "不能判断"}
UTIL_FREE_LEVEL = {"yes": "很多", "no": "不多", "unknown": "不能判断"}


def utilization(res: dict) -> str:
    """卡用得多满: per workload and side, the plain answers of utilization.rules() and what to try next."""
    u = res.get("utilization") or {}
    rows = u.get("rows") or []
    if not rows:
        return ""
    syn = ' <em class="syn">合成</em>' if res.get("synthetic") else ""
    prof = u.get("profile_mode") or "off"
    out = [
        f'<section class="sec" id="utilization"><h2>卡用得多满{syn}</h2>',
        '<p class="lede">每次速度运行都采样 nvidia-smi（每 0.5 s 一次；PCIe 用 dmon，每秒一次），只取工作阶段的采样'
        "（服务：客户端运行期间；训练：显存到峰值的 90% 之后、最后一次有 kernel 之前）。"
        "utilization.gpu 只说明有 kernel 在跑，不说明 SM 用满；utilization.memory 是显存在读写的时间比例，不是带宽占用，"
        "所以它低能说明带宽不是限制，高不能说明是。"
        + (
            "这次有 nsys 时间线（"
            + esc(prof)
            + "）：没有 kernel 的时间与 kernel 之间的空隙来自它，它的运行不算速度结果。"
            if prof != "off"
            else "没有 nsys 时间线（快速会话加 <code>--profile timeline</code> 或 <code>metrics</code>）。"
        )
        + "规则与阈值在 <code>fork/card/src/surogate_card/utilization.py</code>；数据不够时写“不能判断”。</p>",
    ]
    for r in rows:
        sides = r["sides"]
        names = [s for s in ("A", "B") if s in sides]
        head = "".join(f"<th>{'A（默认）' if s == 'A' else 'B'}</th>" for s in names)
        qs = []
        by_key = {s: {a["key"]: a for a in sides[s]["rules"].get("answers") or []} for s in names}
        # The rows are every question (utilization.QUESTIONS, written to results.json; older files: the questions
        # any side answered), so a side without samples cannot hide the other side's answers.
        questions: dict[str, str] = {k: q for k, q in u.get("questions") or []}
        for s in names:
            for a in sides[s]["rules"].get("answers") or []:
                questions.setdefault(a["key"], a["question"])
        if any(by_key.values()):
            for key, question in questions.items():
                cells = []
                for s in names:
                    ans = by_key[s].get(key)
                    if ans is None:
                        none = sides[s]["rules"].get("none") or "没有采样"
                        cells.append(f'<td><b class="lv lv-unknown">—</b><span>{esc(none)}</span></td>')
                        continue
                    words = UTIL_FREE_LEVEL if ans["key"] == "free" else UTIL_LEVEL
                    cells.append(
                        f'<td><b class="lv lv-{esc(ans["level"])}">{esc(words.get(ans["level"], ans["level"]))}</b>'
                        f"<span>{esc(ans['why'])}</span></td>"
                    )
                qs.append(f"<tr><th>{esc(question)}</th>{''.join(cells)}</tr>")
        first = sides[names[0]]["rules"]
        nxt = []
        for s in names:
            rr = sides[s]["rules"]
            items = rr.get("next") or []
            label = "A" if s == "A" else "B"
            if items:
                nxt.append(f"<li><b>{label}</b>：" + "；".join(esc(x) for x in items) + "</li>")
            else:
                nxt.append(f"<li><b>{label}</b>：{esc(rr.get('none') or '没有结论')}</li>")
        runs = "，".join(
            f"{s} {(sides[s]['summary'] or {}).get('runs', 0)} 次运行"
            + ("、nsys 1 次" if (sides[s].get("profile") or {}).get("timeline") else "")
            for s in names
        )
        out.append(
            f'<div class="block util"><h3>{esc(r["id"])}<span>{esc(r["title"])}</span></h3>'
            f'<p class="hint">{esc(runs)}</p>'
            + (
                f'<table class="util-t"><thead><tr><th></th>{head}</tr></thead><tbody>{"".join(qs)}</tbody></table>'
                if qs
                else f'<p class="empty">{esc(first.get("none") or "没有采样")}</p>'
            )
            + f'<h4>下一步试什么</h4><ul class="util-next">{"".join(nxt)}</ul></div>'
        )
    out.append("</section>")
    return "".join(out)


def details(res: dict) -> str:
    return "".join(
        [
            '<section class="sec" id="details"><h2>细节</h2>',
            full_table(res),
            records(res),
            combined(res),
            best_env(res),
            not_measured(res),
            rules(res),
            machine(res),
            "</section>",
        ]
    )


def _summary_state(x: dict, baseline_failed: frozenset = frozenset()) -> tuple[str, str]:
    st = (x.get("correctness") or {}).get("status")
    if x.get("id") in baseline_failed:
        return "默认设置失败", "v-fail"
    if st == "fail":
        return "正确性未通过", "v-fail"
    if x.get("mode") == "manual" or st in V.NOT_RUN:
        return V.STATUS_ZH.get(st, st or "没有运行"), "v-skip"
    if V.is_ab(x):
        m = V.primary(x)
        started = x["speed"]["metrics"].get("started")
        if V.unstarted(x) and started:
            return V.start_text(started), CH.VCLASS[V.verdict(started)]
        if V.comparable(m):
            return f"{pct(m['gain'])} {V.verdict_word(m)}", CH.VCLASS[V.verdict(m)]
        return "无法比较", "v-undecided"
    if x.get("speed") and x["speed"].get("record"):
        return "只记录", "v-skip"
    return "没有测量", "v-skip"


def full_table(res: dict) -> str:
    xs = V.all_experiments(res)
    out = [
        '<details class="block" id="all" open><summary><h3>完整结果</h3><span>',
        f"{len(xs)} 个实验；点开一行看全部指标</span></summary>",
    ]
    if not xs:
        out.append('<p class="empty">没有实验。</p></details>')
        return "".join(out)
    out.append(
        '<div class="tools"><input id="filter" type="search" placeholder="筛选：id、标题、模型或判定" aria-label="筛选实验">'
        '<button type="button" id="expand">全部展开</button></div>'
    )
    final = set(V.exported(res))
    # all-on rows whose default (A) failed: the switches were never compared
    base = frozenset(b.get("row") for b in res.get("bisections") or [] if b.get("kind") == "baseline")
    for fam, title in V.FAMILIES:
        fx = [x for x in xs if V.family(x) == fam]
        if not fx:
            continue
        out.append(f'<h4 class="fam">{esc(title)}<span>{len(fx)} 个</span></h4>')
        for x in fx:
            state, cls = _summary_state(x, base)
            search = " ".join(str(v) for v in (x["id"], x.get("title"), x.get("model"), state, x.get("topic")) if v)
            star = '<em class="tag best">best.env</em>' if x["id"] in final else ""
            out.append(
                f'<details class="exp" data-search="{esc(search.lower())}"><summary>'
                f'<b>{esc(x["id"])}</b>{star}<span class="t">{esc(x.get("title", ""))}</span>'
                f'<span class="s {cls}">{esc(state)}</span></summary><div class="exp-body">{_exp_body(x, x["id"] in base)}</div></details>'
            )
    out.append('<p class="none-left" hidden>没有符合筛选的实验。</p></details>')
    return "".join(out)


def _exp_body(x: dict, baseline_failed: bool = False) -> str:
    c = x.get("correctness") or {}
    sp = x.get("speed") or {}
    facts = [
        ("A", V.side_text(x.get("a"))),
        ("B", V.side_text(x.get("b"))),
        ("负载", " · ".join(v for v in (x.get("workload"), x.get("model")) if v) or "—"),
        ("类别", V.CLASS_ZH.get(x.get("class"), x.get("class") or "—")),
        (
            "正确性",
            (
                "默认设置失败，开关没有比较"
                if baseline_failed
                else V.STATUS_ZH.get(c.get("status"), c.get("status") or "—")
            )
            + (f"：{c['why']}" if c.get("why") else ""),
        ),
    ]
    if c.get("detail"):
        same = {True: "输出相同", False: "输出不同"}.get(c.get("identical"), "")
        facts.append(("比较工具的输出", _join_text(same, str(c["detail"]).strip())))
    if x.get("build_text"):
        facts.append(("测量用的构建", x["build_text"]))
    if V.is_ab(x):
        facts.append(("规则结论", V.OUTCOME_ZH.get(sp.get("outcome"), sp.get("outcome") or "—")))
        facts.append(
            (
                "运行",
                f"{sp.get('runs', 0)} 次，失败 {sp.get('failed_runs', 0)} 次"
                + _recovered_text(sp)
                + (f"，{sp['contended_runs']} 次卡上有其他进程" if sp.get("contended_runs") else ""),
            )
        )
    if sp.get("errors"):
        facts.append(("错误", "；".join(str(e) for e in sp["errors"] if e)))
    if x.get("pass"):
        facts.append(("判据", x["pass"]))
    if x.get("refute_text"):
        facts.append(("否定条件", x["refute_text"]))
    if x.get("manual_reads") or x.get("reads_text"):
        facts.append(("需要人工读", x.get("manual_reads") or x.get("reads_text")))
    if x.get("source"):
        facts.append(("出处", x["source"]))
    out = ['<dl class="facts">'] + [f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in facts] + ["</dl>"]
    if sp.get("rules"):
        out.append('<ul class="rules">')
        ms = sp.get("metrics") or {}
        for r in sp["rules"]:
            holds = (
                "中位数越过否定的界（未经检验，不算否定）"
                if r.get("untested")
                else {True: "成立", False: "不成立"}.get(r.get("holds"), "缺数据")
            )
            kind = "证实规则" if r.get("kind") == "expect" else "否定规则"
            m = ms.get(r.get("metric")) or {}
            out.append(
                f"<li>{kind}：{esc(rule_text(r, m))} — <b>{holds}</b>"
                f"<small>{esc(r.get('text') or raw_rule(r))}</small></li>"
            )
        out.append("</ul>")
    if V.is_ab(x):
        out.append(metrics_table(x))
    return "".join(out)


RULE_KEYS_ZH = {
    "min_ratio": "B/A ≥ {}",
    "max_ratio": "B/A ≤ {}",
    "min_delta": "B − A ≥ {}",
    "max_delta": "B − A ≤ {}",
    "b_min": "B ≥ {}",
    "b_max": "B ≤ {}",
}


def rule_text(r: dict, m: dict) -> str:
    """A rule of the catalog in words: '每 token 毫秒判为更快，B/A ≤ 1.05'."""
    parts = []
    if r.get("verdict"):
        if r["verdict"] == "undecided":
            parts.append("判为未定（在噪声内或检验分不出）")
        else:
            parts.append("判为" + V.verdict_word({"kind": m.get("kind", "info"), "verdict": r["verdict"]}))
    for k, fmt_ in RULE_KEYS_ZH.items():
        if k in r:
            parts.append(fmt_.format(r[k]))
    return f"{m.get('label') or r.get('metric', '')}" + ("，".join([""] + parts) if parts else "")


def raw_rule(r: dict) -> str:
    return " ".join(f"{k}={v}" for k, v in r.items() if k not in ("kind", "holds", "text", "decided", "untested"))


def _join_text(*parts: str) -> str:
    return "：".join(p for p in parts if p)


def metrics_table(x: dict) -> str:
    """Every metric of an A/B experiment. 改善 is the oriented change (positive is better), the raw
    change of the value is the small line under it; a side that did not start makes a metric not comparable."""
    ms = x["speed"]["metrics"]
    names = [x.get("primary")] + [n for n in ms if n != x.get("primary")]
    out = [
        '<table class="mt"><thead><tr><th class="w">指标</th><th>A 中位数（范围 · 次数）</th><th>B 中位数（范围 · 次数）</th>'
        "<th>改善（数值变化）</th><th>噪声底</th><th>判定</th></tr></thead><tbody>"
    ]
    for n in names:
        m = ms.get(n)
        if not m:
            continue
        unit = m.get("unit", "")
        d, g = m.get("delta"), m.get("gain")
        blocked = V.not_comparable_because(x, n)
        v = "undecided" if blocked else V.verdict(m)
        why = m.get("why", "")
        if n == "started":
            chg, sub, why = V.start_text(m), "", "按启动的次数比较，不算百分比"
        elif blocked:
            chg, sub, why = "不可比", "", blocked + "：读数是启动失败留下的"
        elif finite(g):
            chg, sub = pct(g), (f"数值 {pct(d)}" if finite(d) else "")
        elif finite(d):
            chg, sub = pct(d), ""
        elif m.get("a") and m.get("b"):
            chg, sub, why = "无法计算", "", "A 的中位数为 0，变化不是有限的比例"
        else:
            chg, sub = "—", ""
        why = re.sub(r"[+−-]?inf%", "无法计算", str(why))
        floor = ("0" if m["floor"] == 0 else f"±{pct(m['floor'], sign=False)}") if finite(m.get("floor")) else "—"
        if blocked:
            word = "不可比"
        elif m.get("better") == "none":
            word = "只记录"
        elif n == "started":
            word = {"better": "能启动", "worse": "启动变差"}.get(v, "未定")
        else:
            word = V.verdict_word(m)
        out.append(
            f'<tr class="{"pri" if n == x.get("primary") else ""}">'
            f'<td data-l="指标">{esc(m.get("label", n))}{" ★" if n == x.get("primary") else ""}<small>{esc(n)}</small></td>'
            f'<td data-l="A" class="num">{side_cell(m.get("a"), unit)}</td>'
            f'<td data-l="B" class="num">{side_cell(m.get("b"), unit)}</td>'
            f'<td data-l="改善" class="num">{esc(chg)}' + (f"<small>{esc(sub)}</small>" if sub else "") + "</td>"
            f'<td data-l="噪声底" class="num">{esc(floor)}<small>{esc(m.get("floor_source", ""))}</small></td>'
            f'<td data-l="判定" class="{CH.VCLASS[v]}"><b>{esc(word)}</b><small>{esc(why)}</small></td></tr>'
        )
    out.append("</tbody></table>")
    return "".join(out)


def side_cell(s: dict | None, unit: str) -> str:
    """The median large, the range and the count small under it."""
    if not s:
        return "—"
    return (
        f"{esc(value(s.get('median'), unit))}"
        f"<small>{esc(bare(s.get('min'), unit))}–{esc(bare(s.get('max'), unit))} · {V.count(s.get('n'))} 次</small>"
    )


def records(res: dict) -> str:
    recs = [x for x in V.experiments(res) if x.get("speed") and x["speed"].get("record")]
    if not recs:
        return ""
    out = [
        f'<details class="block"><summary><h3>只记录的测量</h3><span>{len(recs)} 个，没有 A/B</span></summary><dl class="facts wide">'
    ]
    for x in recs:
        vals = x["speed"].get("values") or []
        text = (
            "；".join(
                "，".join(f"{k} = {value(v, '') if isinstance(v, (int, float)) else v}" for k, v in (run or {}).items())
                for run in vals
            )
            or json.dumps(vals, ensure_ascii=False)[:600]
        )
        out.append(f"<dt>{esc(x['id'])}</dt><dd>{esc(x.get('title', ''))}<br><code>{esc(text)}</code></dd>")
    out.append("</dl></details>")
    return "".join(out)


def combined(res: dict) -> str:
    comb = res.get("combined") or {}
    rounds = comb.get("rounds") or []
    out = ['<details class="block"><summary><h3>合并运行的每一轮</h3><span>']
    out.append(f"{len(rounds)} 轮</span></summary>" if rounds else "没有合并运行</span></summary>")
    if not rounds:
        out.append(
            '<p class="empty">没有开关同时满足“逐位相同、主指标是速度且更快、对照组为默认设置、只改环境变量”，所以没有合并运行。</p>'
        )
    indiv = {w["id"]: w.get("gain", 0) for w in comb.get("winners", [])}
    groups = {w["id"]: w.get("group") for w in comb.get("winners", [])}
    for rnd in rounds:
        st = "确认" if rnd.get("confirmed") else ("没有完成" if not rnd.get("complete", True) else "没有确认")
        out.append(f"<h4>第 {rnd.get('round', 0) + 1} 轮（{st}）：{esc('、'.join(rnd.get('members', [])))}</h4>")
        out.append(
            '<table class="mt"><thead><tr><th>负载（代表实验）</th><th>主指标</th><th>基线 A</th><th>全部开关</th>'
            "<th>变化</th><th>单项收益之和</th><th>判定</th></tr></thead><tbody>"
        )
        for g in rnd.get("groups", []):
            m = g.get("metric") or {}
            unit = m.get("unit", "")
            here = [mid for mid in rnd.get("members", []) if groups.get(mid) == g.get("group")]
            total = sum(indiv.get(mid, 0) for mid in here)
            role = "" if g.get("role", "winner") == "winner" else "（同开关的其他负载：要求不变差）"
            v = V.verdict(m) if m else "undecided"
            ok = "确认" if g.get("confirmed") else "没有确认"
            out.append(
                f'<tr><td data-l="负载">{esc(g.get("experiment"))}{esc(role)}</td><td data-l="主指标">{esc(m.get("label", g.get("primary", "")))}</td>'
                f'<td data-l="基线 A" class="num">{side_cell(m.get("a"), unit)}</td>'
                f'<td data-l="全部开关" class="num">{side_cell(m.get("b"), unit)}</td>'
                f'<td data-l="变化" class="num">{esc(pct(m.get("gain")) if finite(m.get("gain")) else "—")}</td>'
                f'<td data-l="单项收益之和" class="num">{esc(pct(total) if here else "—")}</td>'
                f'<td data-l="判定" class="{CH.VCLASS[v]}"><b>{esc(ok)}</b><small>{esc(V.verdict_word(m) if m else "")}'
                + (f"；变差：{esc('、'.join(g['worse']))}" if g.get("worse") else "")
                + "</small></td></tr>"
            )
        out.append("</tbody></table>")
        for a in rnd.get("against", []):
            out.append(f'<p class="warn-line">合并被 {esc(a.get("id"))} 否定：{esc(a.get("why"))}</p>')
    out.append("</details>")
    return "".join(out)


def best_env(res: dict) -> str:
    text = res.get("best_env") or ""
    exports = sum(1 for ln in text.splitlines() if ln.startswith("export "))
    note = f"导出 {exports} 个变量" if exports else "不导出任何变量（只有注释）"
    return (
        f'<div class="block env" id="env"><div class="env-head"><h3>best.env</h3><span>{note}</span>'
        '<button type="button" id="copy" data-target="env-text">复制</button></div>'
        f'<pre id="env-text">{esc(text)}</pre>'
        '<p class="hint">用法：<code>set -a; . best.env; set +a</code>，再启动训练或服务。</p></div>'
    )


def not_measured(res: dict) -> str:
    nm = res.get("not_measured") or []
    reads = [x for x in V.experiments(res) if x.get("manual_reads")]
    out = [
        f'<details class="block"{" open" if nm and len(nm) <= 12 else ""}><summary><h3>没有测量的</h3><span>{len(nm)} 个</span></summary>'
    ]
    if nm:
        out.append('<dl class="facts wide">')
        for n in nm:
            out.append(f"<dt>{esc(n.get('id'))}</dt><dd>{esc(n.get('reason'))}</dd>")
        out.append("</dl>")
    else:
        out.append('<p class="empty">选中的实验都测了。</p>')
    if reads:
        out.append(
            '<h4>需要人工读的部分</h4><p class="hint">nsys、ncu、日志里的计数等，本命令不自动判断。</p><dl class="facts wide">'
            + "".join(f"<dt>{esc(x['id'])}</dt><dd>{esc(x['manual_reads'])}</dd>" for x in reads)
            + "</dl>"
        )
    out.append("</details>")
    return "".join(out)


def _alpha_text(res: dict | None) -> str:
    """The level of one test as the session set it (stats.test_alpha), in words."""
    r = res or {}
    a, fam, rows = r.get("alpha"), r.get("family_alpha"), r.get("rows_tested")
    looks = r.get("deciding_looks") or r.get("looks")  # results of an older card have only the looks
    share = r.get("bisect_share") or 0.0
    if not isinstance(a, (int, float)):
        return "family_alpha / (行数 × 判定次数)"
    if not (fam and rows and looks):
        return f"{a:.2g}"
    if share:
        return f"{fam:g} × (1 − {share:g}) / ({rows} 行 × {looks} 次判定) = {a:.2g}"
    return f"{fam:g} / ({rows} 行 × {looks} 次判定) = {a:.2g}"


def _shares_text(res: dict | None) -> str:
    """How the deciding looks share a row's level (stats.look_level), in words."""
    from .. import stats as S

    looks = (res or {}).get("deciding_looks")
    if not isinstance(looks, int) or looks < 2:
        return ""
    w = S.look_weights(looks)
    parts = "、".join(f"{x:.0%}" for x in w)
    return f"判定的 {looks} 轮不平分一行的 α（{looks} × α）：从前到后各占 {parts}，大部分留给最后一轮；"


def _rate_text(res: dict | None) -> str:
    """The false-verdict rates the levels promise (stats.py), in words, rounded up. Rules that test a metric other than
    a row's primary (Session.rule_tests) are tests at that row's level as well: each adds one row's share to its
    direction, and each further test of a bisection node one bisectable row's share of the bisection."""
    import math

    r = res or {}
    fam = r.get("family_alpha") if isinstance(r.get("family_alpha"), (int, float)) else 0.10
    share = r.get("bisect_share") or 0.0
    n = r.get("rows_tested") if isinstance(r.get("rows_tested"), int) and r.get("rows_tested") > 0 else None
    splits = r.get("splits") if isinstance(r.get("splits"), int) and r.get("splits") > 0 else None
    extra = r.get("extra_tests") or {}
    eb, ew = (int(extra.get(w) or 0) if n else 0 for w in ("better", "worse"))
    en = int(extra.get("nodes") or 0) if splits else 0
    rows = fam * (1 - share) / 2
    rb, rw = (rows * (n + x) / n if n else rows for x in (eb, ew))
    tree = fam * share / 2 * ((splits + en) / splits if splits else 1.0)
    fin = fam * share / 2

    def pct(x: float) -> str:
        return f"{math.ceil(x * 1000 - 1e-6) / 10:.1f}%".replace(".0%", "%")

    text = f"一次没有任何真实效果的会话里，至少一行被误判为更好的概率不超过 {pct(rb)}，误判为更差的不超过 {pct(rw)}"
    if eb or ew:
        parts = "、".join(f"{x} 个判{w}的" for x, w in ((eb, "更好"), (ew, "更差")) if x)
        text += f"（规则另外检验主指标以外的指标：{parts}检验，各自也用这一行的 α，所以各算一行的份额）"
    if share:
        text += (
            f"；二分的每一次检验另用自己的 α（family_alpha 的 {share:g} 按可二分的行、开关数与判定次数分下去；"
            "这一行自己判为更差时，至少是这一行的 α 乘以这一半的开关数占这一行的比例），"
            f"只用这份 α 检验的那一半误判为更差（点错原因）的概率不超过 {pct(tree)}"
            + ("（一半还要看别的指标的行，每个指标算一次）" if en else "")
            + "；用这一行自己的 α 检验的那一半与这一行自己误判为更差共用这一行的那一份；"
            f"合计起来，一次会话里任何误判为更差（一行或一个原因）的概率不超过 {pct(rw + tree)}，"
            f"误判为更好（一行或二分最后的复测；二分里的一半只检验是否更差，页面不把它当作收益）的不超过 {pct(rb + fin)}"
        )
    return text


def rules(res: dict | None = None) -> str:
    if (res or {}).get("quick"):
        return quick_rules(res)
    return (
        '<details class="block"><summary><h3>怎么判定</h3><span>噪声、更好与 best.env 的规则</span></summary><div class="prose">'
        "<p>每个开关的两侧交替运行（A B B A A B），每侧的值是几次运行的中位数，范围是最小到最大。</p>"
        "<p>噪声底来自同一基线测两遍（A/A）：基线按 A B B A 的顺序再测几次，分成两个假的一侧，看它们自己差多少。"
        "噪声底取最小噪声（通常 1%，确定性的计数如 KV 容量为 0）、两半中位数的相对差、两半各自相对范围的一半中最大的一个。</p>"
        "<p>B 相对 A 的变化不超过噪声底时是“未定”。</p>"
        "<p>超过时还要过检验：两侧取对数的 Welch t 统计量，按 Welch–Satterthwaite 自由度查 t 分布，但不是在 α 本身，而是在校准过的更严的水平 α × k 上判"
        "（k 按每侧次数与 α 查表，使两侧离散之比无论多大，误判率都不超过 α；页面的每个指标写出 p 与这个水平），"
        "双侧 p ≤ α × k 才是“更好”（“更差”），否则仍是“未定”。"
        f"α = {esc(_alpha_text(res))}：{esc(_rate_text(res))}"
        "（fork/docs/card.md 的“怎么判定”有模拟的误判率）。未定而变化超出噪声底的行再加 A B B A 再判，最多三轮；"
        "每侧少于 4 次的那一轮（快速会话的 2 次、完整会话的 3 次）只决定是否加测，不判定，也不占 α；"
        f"{esc(_shares_text(res))}"
        "没测完的一轮（会话在一轮中间停下）不计入，续跑时补齐再判。"
        "变化在噪声底以内的行不加测。少于规定次数的一串（中途失败或被中断）一律是“未定”。噪声内的、检验分不出的差异都不算收益。</p>"
        "<p>正确性先于速度：输出比较没有通过的开关不测速度。“逐位相同”的开关才可能进入 best.env；"
        "还要求只改环境变量、对照组是默认设置、主指标是速度且更快，并且同一开关的其他实验没有反对（失败、没测完、输出不同、某个指标变差）。"
        "最后所有入选的开关一起打开，在每个受影响的负载上对基线再测一次，因为收益不能相加；没有确认时去掉单项收益最小的开关再测。</p>"
        "</div></details>"
    )


def quick_rules(res: dict) -> str:
    """The rules of a quick session (--quick): fewer repeats, no A/A, no combined run, nothing in best.env."""
    n = esc(res.get("repeats") or 2)
    return (
        '<details class="block"><summary><h3>怎么判定</h3><span>快速会话的噪声、更好与二分规则</span></summary><div class="prose">'
        f"<p>这是快速会话（<code>--quick</code>）：只测 ALL-* 行。每行的两侧各运行 {n} 次，按 A B B A 交替，没有预热；"
        "每侧的值是这几次的中位数，范围是最小到最大。</p>"
        "<p>快速会话不做 A/A：噪声底取 A 侧自身的离散，即最小噪声（通常 1%，确定性的计数如 KV 容量为 0）"
        "与 A 侧相对范围的一半中较大的一个。次数少，所以噪声底比完整会话粗。</p>"
        "<p>B 相对 A 的变化不超过噪声底时是“未定”。</p>"
        "<p>超过时还要过检验：两侧取对数的 Welch t 统计量，按 Welch–Satterthwaite 自由度查 t 分布，但不是在 α 本身，而是在校准过的更严的水平 α × k 上判"
        "（k 按每侧次数与 α 查表，使两侧离散之比无论多大，误判率都不超过 α；页面的每个指标写出 p 与这个水平），"
        "双侧 p ≤ α × k 才是“更好”（“更差”），否则仍是“未定”。"
        f"α = {esc(_alpha_text(res))}：{esc(_rate_text(res))}"
        "（fork/docs/card.md 的“怎么判定”有模拟的误判率）。未定而变化超出噪声底的行再加 A B B A 再判，最多三轮；"
        "每侧少于 4 次的那一轮（快速会话的 2 次、完整会话的 3 次）只决定是否加测，不判定，也不占 α；"
        f"{esc(_shares_text(res))}"
        "没测完的一轮（会话在一轮中间停下）不计入，续跑时补齐再判。"
        "变化在噪声底以内的行不加测。少于规定次数的一串（中途失败或被中断）一律是“未定”。噪声内的、检验分不出的差异都不算收益。</p>"
        "<p>正确性先于速度：B 的输出与 A 不逐位相同的行不测速度。没有合并运行，best.env 不导出任何开关；"
        "要导出开关，跑一次完整会话（<code>fork/dev card run</code>）。</p>"
        "<p>二分：正确性不通过，或者主指标不是“更好”（未定、更差、否定规则成立、B 的速度运行失败）的行，"
        "把开关按 profile 文件的顺序对半拆开，每一半对同一个 A 先查正确性、（不更快时）再测速度；有问题的一半继续拆到单个开关。"
        "两半各自通过、只有一起才不通过时，先把整组再测一次（只有一个开关的行也一样；通过时不点、不去掉开关，再测全部开关：这次的对照又不通过是失败重现，第一次运行失败的行这次的速度运行再跑也失败也是，这一行不算通过，只是速度更差不算；通过时，第一次运行失败的行用这次复测，写“再测通过”，第一次输出不同的行写“B 侧输出不稳定”，不算通过、不报速度），仍不通过再找相互作用的一对："
        "前一半加上后一半逐个增加的前缀，找出补上失败的那个开关，"
        "再用前一半的前缀找出它的搭档，最后单独查这一对。最后去掉找到的原因（一对里去掉后加上的那个）再测一次其余的开关。"
        "一组的 B 侧运行失败时先再跑一次，再跑通过就不算原因，失败的那次速度运行在原位重跑，一串照常测完（每一次失败各自这样，同一次运行失败两次才算失败）；"
        "打开了 T102、T117、T113 的步骤也查它们生效与退回的行。A 侧（默认）自己失败的行不二分。</p>"
        "</div></details>"
    )


def _session_settings(res: dict) -> str | None:
    """The power limit, application clocks and persistence mode of every session that recorded them, when they
    changed between sessions (a reboot resets them): the steps after a change ran under other settings."""
    rec = [(i + 1, s.get("settings") or {}) for i, s in enumerate(res.get("sessions") or []) if s.get("settings")]
    if not rec:
        return None
    if len({tuple(sorted(x.items())) for _, x in rec}) < 2:
        return "各会话相同（功率上限、应用时钟、持久模式）"
    unit = {
        "power.limit": " W",
        "enforced.power.limit": " W",
        "clocks.applications.graphics": " MHz",
        "clocks.applications.memory": " MHz",
    }
    return (
        "；".join(f"会话 {i}：" + "，".join(f"{k} {v}{unit.get(k, '')}" for k, v in x.items()) for i, x in rec)
        + "（不同设置下测的步骤混在同一个比较里）"
    )


def machine(res: dict) -> str:
    m = res.get("machine") or {}
    g = m.get("gpu") or {}
    host = m.get("host") or {}
    rows = [
        ("显卡", g.get("name")),
        ("UUID", g.get("uuid")),
        ("PCI", g.get("pci.bus_id")),
        ("驱动", g.get("driver_version")),
        (
            "功率上限（当前 / 默认 / 最大）",
            f"{g.get('power.limit [W]', '?')} / {g.get('power.default_limit [W]', '?')} / {g.get('power.max_limit [W]', '?')} W",
        ),
        (
            "SM 时钟（当前 / 最大）",
            f"{g.get('clocks.current.sm [MHz]', '?')} / {g.get('clocks.max.sm [MHz]', '?')} MHz",
        ),
        (
            "显存时钟（当前 / 最大）",
            f"{g.get('clocks.current.memory [MHz]', '?')} / {g.get('clocks.max.memory [MHz]', '?')} MHz",
        ),
        (
            "PCIe（当前 / 最大）",
            f"Gen{g.get('pcie.link.gen.current', '?')} x{g.get('pcie.link.width.current', '?')} / "
            f"Gen{g.get('pcie.link.gen.max', '?')} x{g.get('pcie.link.width.max', '?')}",
        ),
        ("每个会话开始时的设置", _session_settings(res)),
        ("显存", f"{g['memory.total [MiB]']} MiB" if g.get("memory.total [MiB]") else None),
        ("持久模式", g.get("persistence_mode")),
        ("降频原因", g.get("clocks_event_reasons.active") or g.get("clocks_throttle_reasons.active")),
        ("开始时卡上的其他进程", "；".join(map(str, m.get("other_processes") or [])) or "无"),
        ("nvcc", m.get("nvcc")),
        ("复制引擎数（deviceQuery）", m.get("device_query")),
        ("第一个会话的提交", m.get("git_head")),
        ("第一个会话未提交的已跟踪文件", m.get("git_dirty_files")),
        (
            "主机",
            "，".join(
                str(v)
                for v in (
                    host.get("cpu"),
                    f"{host.get('cpus')} 个 CPU" if host.get("cpus") else None,
                    f"{host.get('mem_gib')} GiB" if host.get("mem_gib") else None,
                )
                if v
            )
            or None,
        ),
        ("清除的环境变量", " ".join(m.get("scrubbed_env") or []) or "无"),
        ("缺少的工具", " ".join(m.get("missing_tools") or []) or "无"),
        (
            "换卡时丢掉的步骤",
            "；".join(f"{c.get('uuid')}：{c.get('steps_dropped')} 步" for c in res.get("previous_cards") or []) or "无",
        ),
        (
            "会话",
            "；".join(
                f"{s.get('started', '')}，{len(s.get('ids') or [])} 个实验"
                + ("，dry-run" if s.get("dry_run") else "")
                + (f"，{V.build_text(s['build'])}" if s.get("build") else "")
                for s in res.get("sessions") or []
            )
            or "—",
        ),
        ("每侧重复", res.get("repeats")),
        ("状态", V.STATE_ZH.get(res.get("state"), res.get("state"))),
        ("生成于", res.get("generated")),
        ("目录表", res.get("catalog")),
    ]
    if m.get("gpu_error"):
        rows.insert(0, ("显卡信息错误", m["gpu_error"]))
    body = "".join(f"<dt>{esc(k)}</dt><dd>{esc(v if v not in (None, '') else '—')}</dd>" for k, v in rows)
    return (
        '<details class="block" id="machine"><summary><h3>机器</h3><span>功率上限、时钟与 PCIe 不同的数字不能比较</span></summary>'
        f'<dl class="facts wide">{body}</dl></details>'
    )
