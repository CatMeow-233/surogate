"""The charts of the results page, drawn as HTML with positions in percent.

The geometry is relative to the width of the element, so a chart is laid out again at the real width of
any screen (a 360 px phone or a 1280 px window) and its text keeps its size: nothing is a scaled image.
Lines are an SVG stretched over the plot with strokes that do not scale; points and labels are HTML.
Every chart prints its numbers as text beside or under the marks.
"""

from __future__ import annotations

import math

from .fmt import esc, finite, num, pct, short, value
from .view import CLASS_ZH, LINEAR_UP_TO, axis_t, count, effect_blocks, effect_scale


def _pos(v: float, lo: float, hi: float) -> float:
    v = max(lo, min(hi, v))
    return (v - lo) / (hi - lo) * 100 if hi > lo else 50.0


def _nice_max(v: float) -> float:
    if not finite(v) or v <= 0:
        return 1.0
    e = 10 ** math.floor(math.log10(v))
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if m * e >= v * 1.02:
            return m * e
    return 10 * e


def _ticks(top: float) -> list[float]:
    e = 10 ** math.floor(math.log10(top)) if top > 0 else 1
    for step in (e / 5, e / 4, e / 2, e, 2 * e, 5 * e):
        if top / step <= 4.01:
            return [i * step for i in range(int(round(top / step)) + 1) if i * step <= top * 1.0001]
    return [0, top]


VCLASS = {"better": "v-better", "worse": "v-worse", "undecided": "v-undecided"}


# -- paired bars: baseline against B, one scale per unit -----------------------------------------------


def paired_bars(rows: list[dict], top: float, unit: str, better: str, a_name: str, b_name: str, label) -> str:
    """rows: {a, b, verdict, word, gain, ...}; label(row) gives (main, sub) as escaped HTML.

    The B bar is filled in the accent (better) or the warning colour (worse) and only outlined when
    undecided, so it never looks like a gain and differs from the grey baseline by more than lightness.
    """
    shown = _same_precision(
        [s["median"] for r in rows for s in (r.get("a"), r.get("b")) if s and finite(s.get("median"))]
    )
    top = _nice_max(top)
    ticks = _ticks(top)
    direction = {"higher": "越高越好", "lower": "越低越好"}.get(better, "")
    out = [
        '<div class="pb">',
        f'<div class="pb-head"><span class="pb-unit">{esc(unit or "数值")}</span>'
        + (f'<span class="pb-dir">{direction}</span>' if direction else "")
        + "</div>",
        '<div class="pb-axis" aria-hidden="true"><div class="pb-lab"></div><div class="pb-track">'
        + "".join(f'<span class="tick" style="left:{_pos(t, 0, top):.2f}%">{short(t)}</span>' for t in ticks)
        + '</div><div class="pb-num"></div><div class="pb-chg"></div></div>',
    ]
    grid = "".join(f'<i style="left:{_pos(t, 0, top):.2f}%"></i>' for t in ticks)
    for r in rows:
        main, sub = label(r)
        v = VCLASS.get(r.get("verdict"), "v-undecided")
        out.append(f'<div class="pb-row {v}"><div class="pb-lab"><b>{main}</b><span>{sub}</span></div>')
        out.append('<div class="pb-pair">')
        for cls, name, s in (("a", a_name, r.get("a")), ("b", b_name, r.get("b"))):
            out.append(
                f'<div class="pb-line {cls}"><span class="pb-side">{esc(name)}</span><div class="pb-track">{grid}'
            )
            if s and finite(s.get("median")):
                w = _pos(s["median"], 0, top)
                out.append(f'<span class="bar" style="width:{w:.2f}%"></span>')
                if finite(s.get("max")) and finite(s.get("min")) and s["max"] > s["min"]:
                    out.append(
                        f'<span class="whisk" style="left:{_pos(s["min"], 0, top):.2f}%;'
                        f'width:{max(_pos(s["max"], 0, top) - _pos(s["min"], 0, top), 0.4):.2f}%"></span>'
                    )
                rng = f"{value(s.get('min'), unit)}–{value(s.get('max'), unit)}，{count(s.get('n'))} 次"
                out.append(
                    f'</div><span class="pb-num" title="{esc(rng)}">{esc(shown(s["median"]))}<small>{esc(rng)}</small></span></div>'
                )
            else:
                out.append('<span class="missing">没有读到</span></div><span class="pb-num">—</span></div>')
        out.append("</div>")
        g = r.get("gain")
        chg = esc(pct(g)) if finite(g) else "—"
        less = r.get("less")
        diff = ""
        if finite(less) and abs(less) >= 0.005:
            amount = f"{abs(less):.2f}" if abs(less) < 10 else f"{abs(less):.1f}"
            diff = f"<small>{'少' if less > 0 else '多'} {amount} GiB</small>"
        out.append(f'<div class="pb-chg"><b>{chg}</b><span>{esc(r.get("word", ""))}</span>{diff}</div></div>')
    out.append("</div>")
    return "".join(out)


def _same_precision(values: list[float]):
    """One number of decimals for every value of a chart (6.76 and 6.50, not 6.76 and 6.5)."""
    if not values or all(float(v).is_integer() for v in values) or max(abs(v) for v in values) >= 100:
        return num
    d = 2 if max(abs(v) for v in values) < 10 else 1
    return lambda v: f"{v:,.{d}f}" if finite(v) else "—"


# -- the effect of every switch ------------------------------------------------------------------------


def effect_chart(rows: list[dict], skipped: dict[str, int]) -> str:
    """rows from view.effect_rows; skipped: per family, how many experiments were not measured.

    One block per family and part (speed, then memory and capacity), each with its own axis; the axis
    row sticks to the top of the window while its block scrolls.
    """
    if not rows:
        return '<p class="empty">没有测到可以比较的主指标。</p>'
    longest = max(len(r["id"]) for r in rows)
    out = [f'<div class="fx" style="--idw:{min(max(longest, 8), 34)}ch">']
    blocks = effect_blocks(rows)
    for i, blk in enumerate(blocks):
        rs = blk["rows"]
        sc = effect_scale(rs)

        def px(g: float, sc=sc) -> float:
            return _pos(axis_t(g, sc), sc["lo"], sc["hi"])

        minor = set(sc.get("minor") or [])
        grid = "".join(
            f'<i class="{"zero" if abs(t) < 1e-12 else ""}" style="left:{px(t):.2f}%"></i>' for t in sc["ticks"]
        )
        axis = (
            '<div class="fx-axis" aria-hidden="true"><div class="fx-lab"></div><div class="fx-track">'
            + "".join(
                f'<span class="tick{" minor" if t in minor else ""}" style="left:{px(t):.2f}%">{_tick_pct(t, sc["ticks"])}</span>'
                for t in sc["ticks"]
            )
            + '</div><div class="fx-val"></div></div>'
        )
        nb = sum(1 for r in rs if r.get("verdict") == "better" and r["kind"] in ("measured", "start"))
        nw = sum(1 for r in rs if r.get("verdict") == "worse" and r["kind"] in ("measured", "start"))
        nf = sum(1 for r in rs if r["kind"] == "fail")
        tally = [f"{len(rs)} 项", f"{nb} 更好"]
        if nw:
            tally.append(f"{nw} 更差")
        if nf:
            tally.append(f"{nf} 正确性未通过")
        first_of_family = i == 0 or blocks[i - 1]["family"] != blk["family"]
        last_of_family = i == len(blocks) - 1 or blocks[i + 1]["family"] != blk["family"]
        if first_of_family:
            out.append(f'<h3 class="fx-fam">{esc(blk["title"])}</h3>')
        out.append(f'<section class="fx-group"><h4>{esc(blk["part_title"])}<span>{esc(" · ".join(tally))}</span></h4>')
        if sc["c"]:
            out.append(
                f'<p class="fx-scale">这一组既有超过 ±{pct(LINEAR_UP_TO, sign=False)} 的变化，也有小的变化：横轴在 '
                f"±{pct(sc['c'], sign=False)} 以内近似线性，以外按对数压缩，刻度与数字都是真实的变化。</p>"
            )
        if any(r["kind"] == "measured" for r in rs):
            out.append(axis)
        for r in rs:
            out.append(_effect_row(r, px, grid, sc))
        out.append("</section>")
        if last_of_family and skipped.get(blk["family"]):
            out.append(f'<p class="fx-more">另有 {skipped[blk["family"]]} 项没有测量，原因见下面的“没有测量的”。</p>')
    out.append("</div>")
    return "".join(out)


def _tick_pct(t: float, ticks: list[float]) -> str:
    if abs(t) < 1e-12:
        return "0"
    whole = all(abs(v * 100 - round(v * 100)) < 1e-6 for v in ticks)
    return f"{t * 100:+.{0 if whole else 1}f}%".replace("-", "\u2212")


def _effect_row(r: dict, px, grid: str, sc: dict) -> str:
    tags = ""
    if r.get("exported"):
        tags += '<em class="tag best">best.env</em>'
    if r.get("blocked"):
        tags += '<em class="tag warn">不导出</em>'
    if r.get("class") and r["class"] != "identical":
        tags += f'<em class="tag">{esc(CLASS_ZH.get(r["class"], r["class"]))}</em>'
    lab = f'<div class="fx-lab"><b class="fx-id">{esc(r["id"])}</b><span class="t">{esc(r["title"])}{tags}</span></div>'
    if r["kind"] == "fail":
        return (
            f'<div class="fx-row v-fail">{lab}<div class="fx-track fx-note">{grid}<span>正确性未通过，没有测速度</span></div>'
            f'<div class="fx-val"><b>未通过</b></div><div class="fx-sub">{esc(r["note"])}</div></div>'
        )
    if r["kind"] == "start":
        v = VCLASS[r["verdict"]]
        return (
            f'<div class="fx-row {v} is-start">{lab}<div class="fx-track fx-note">{grid}<span>{esc(r["note"])}</span></div>'
            f'<div class="fx-val"><b>{esc(r["word"])}</b></div><div class="fx-sub">{esc(r["label"])}</div></div>'
        )
    if r["kind"] == "incomparable":
        return (
            f'<div class="fx-row v-undecided">{lab}<div class="fx-track fx-note">{grid}<span>{esc(r["note"])}</span></div>'
            f'<div class="fx-val"><b>无法比较</b></div><div class="fx-sub">{esc(r.get("label", ""))}</div></div>'
        )
    v = VCLASS[r["verdict"]]
    parts = [f'<div class="fx-row {v}">{lab}<div class="fx-track">{grid}']
    if r["floor"]:
        a, b = px(-r["floor"]), px(r["floor"])
        parts.append(f'<span class="band" style="left:{a:.2f}%;width:{b - a:.2f}%"></span>')
    a, b = px(r["lo"]), px(r["hi"])
    parts.append(f'<span class="range" style="left:{a:.2f}%;width:{max(b - a, 0.3):.2f}%"></span>')
    g = r["gain"]
    t = axis_t(g, sc)
    clip = " clip-r" if t > sc["hi"] else " clip-l" if t < sc["lo"] else ""
    parts.append(f'<span class="dot{clip}" style="left:{px(g):.2f}%"></span></div>')
    if r["floor"] is None:
        noise = "没有噪声底"
    elif r["floor"] == 0:
        noise = "噪声底 0（确定的计数）"
    else:
        noise = f"噪声 ±{pct(r['floor'], sign=False)}"
    spread = f"B 各次都是 {pct(r['lo'])}" if abs(r["hi"] - r["lo"]) < 5e-5 else f"B {pct(r['lo'])} 到 {pct(r['hi'])}"
    detail = f"{r['label']} · {spread} · {noise}"
    if r.get("note"):
        detail = f"{r['note']} · {detail}"
    parts.append(
        f'<div class="fx-val"><b>{esc(pct(g))}</b><span class="word">{esc(r["word"])}</span></div>'
        f'<div class="fx-sub">{esc(detail)}</div></div>'
    )
    return "".join(parts)


# -- speculative decoding: values against the number of drafts ---------------------------------------

DASHES = ("", "7 4", "2 3", "9 3 2 3", "4 2", "1 3")
SHAPES = ("round", "square", "diamond")


def line_panel(p: dict) -> str:
    """Two plots for one model: tokens/s (log scale when the lines span more than 4x) and acceptance.

    Each line has its own dash and marker shape (named in the key under the plots), so lines that lie
    on top of each other stay countable; the panel says which ones coincide.
    """
    drafts = list(p["drafts"])
    vals = [q["tok"]["median"] for ln in p["lines"] for q in ln["points"] if finite(q["tok"].get("median"))]
    vals = [v for v in vals if v > 0]
    if not vals or not drafts:
        return ""
    for i, ln in enumerate(p["lines"]):
        ln["dash"], ln["shape"] = DASHES[i % len(DASHES)], SHAPES[i % len(SHAPES)]
    vmin, vmax = min(vals), max(vals)
    log = vmax / vmin > 4
    if log:
        lo, hi = math.log10(vmin) - 0.05, math.log10(vmax) + 0.05
        ticks = _log_ticks(vmin, vmax)

        def y(v):
            return 100 - _pos(math.log10(v), lo, hi)
    else:
        top = _nice_max(vmax)
        lo, hi = 0.0, top
        ticks = [t for t in _ticks(top) if t > 0]  # no "0" label: it would sit on the x labels

        def y(v):
            return 100 - _pos(v, lo, hi)

    def x(d):
        return 50.0 if len(drafts) == 1 else 6 + 0.88 * _pos(drafts.index(d), 0, len(drafts) - 1)

    longest = max(len(ln["name"]) for ln in p["lines"])
    # the line names at the right end: as wide as the longest (a phone hides them; the key names the lines)
    endw = min(max(92, longest * 8 + 12), 220)
    out = [f'<figure class="lc" style="--endw:{endw}px"><figcaption><b>{esc(p["model"] or "模型未知")}</b>']
    out.append(f"<span>{len(p['lines'])} 条线</span></figcaption>")
    out.append(_plot("生成 tok/s" + ("（对数刻度）" if log else ""), p, drafts, x, y, ticks, "tok"))
    if any(q["acc"] is not None for ln in p["lines"] for q in ln["points"]):
        out.append(_plot("草稿接受率", p, drafts, x, lambda v: 100 - _pos(v, 0, 1), [0.25, 0.5, 0.75, 1.0], "acc"))
    out.append(_key(p))
    out.append(_numbers(p, drafts))
    out.append("</figure>")
    return "".join(out)


def _line_cls(ln: dict) -> str:
    vs = [q["verdict"] for q in ln["points"] if q.get("verdict")]
    if ln["side"] == "A":
        return "side-a"
    return "best" if "better" in vs else ("worse" if "worse" in vs else "")


def _key(p: dict) -> str:
    items = []
    for ln in p["lines"]:
        dash = f' stroke-dasharray="{ln["dash"]}"' if ln["dash"] else ""
        items.append(
            f'<span class="lk {_line_cls(ln)}"><svg width="34" height="12" aria-hidden="true">'
            f'<line x1="1" y1="6" x2="33" y2="6"{dash}/></svg><i class="pt {ln["shape"]}"></i>{esc(ln["name"])}</span>'
        )
    same = "".join(
        f"<p>{esc(' 与 '.join(g))} 重合（共同的草稿数上相差不到 0.5%），画在同一处。</p>" for g in p.get("same") or []
    )
    return f'<div class="lc-key">{"".join(items)}</div>' + (f'<div class="lc-same">{same}</div>' if same else "")


def _log_ticks(vmin: float, vmax: float) -> list[float]:
    out = []
    e = 10 ** math.floor(math.log10(vmin))
    while e <= vmax * 10:
        for m in (1, 2, 3, 5):
            t = m * e
            if vmin / 1.12 <= t <= vmax * 1.12:
                out.append(t)
        e *= 10
    return out or [vmin, vmax]


def _plot(title: str, p: dict, drafts: list[int], x, y, ticks, what: str) -> str:
    out = [f'<div class="lc-title">{esc(title)}</div><div class="lc-body"><div class="lc-plot">']
    for t in ticks:
        lab = f"{t * 100:.0f}%" if what == "acc" else short(t)
        out.append(f'<i style="top:{y(t):.2f}%"></i><span class="ylab" style="top:{y(t):.2f}%">{lab}</span>')
    lines, points, ends = [], [], []
    for ln in p["lines"]:
        pts = []
        for q in ln["points"]:
            v = q["tok"]["median"] if what == "tok" else q["acc"]
            if finite(v) and (what != "tok" or v > 0):
                pts.append((q["d"], v, q))
        if not pts:
            continue
        cls = _line_cls(ln) if what == "tok" else "acc"
        dash = f' stroke-dasharray="{ln["dash"]}"' if ln["dash"] else ""
        coords = " ".join(f"{x(d):.2f},{y(v):.2f}" for d, v, _ in pts)
        lines.append(f'<polyline class="{cls}" points="{coords}"{dash}/>')
        for d, v, q in pts:
            if what == "tok" and q.get("verdict"):
                vc = VCLASS.get(q["verdict"], "v-undecided")
            else:
                vc = "v-base"
            if what == "tok":
                tip = f"{ln['name']}，{d} 个草稿：{num(v)} tok/s" + (
                    f"（{pct(q['gain'])}，{q['word']}）" if q.get("gain") is not None else ""
                )
            else:
                tip = f"{ln['name']}，{d} 个草稿：接受率 {pct(v, sign=False)}"
            points.append(
                f'<span class="pt {ln["shape"]} {vc}" style="left:{x(d):.2f}%;top:{y(v):.2f}%" title="{esc(tip)}"></span>'
            )
        ends.append((y(pts[-1][1]), ln["name"], cls))
    out.append('<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">' + "".join(lines) + "</svg>")
    out += points
    out.append('</div><div class="lc-ends">')
    for top, name, cls in _spread(ends):
        out.append(f'<span class="{cls}" style="top:{top:.2f}%">{esc(name)}</span>')
    out.append('</div></div><div class="lc-x">')
    for d in drafts:
        out.append(f'<span style="left:{x(d):.2f}%">{"不投机" if d == 0 else d}</span>')
    out.append("</div>")
    return "".join(out)


def _spread(ends: list[tuple[float, str, str]], gap: float = 12.5) -> list[tuple[float, str, str]]:
    """Moves the line-end labels apart so they do not overlap (positions in percent of the plot height)."""
    ends = sorted(ends)
    out = []
    for top, name, cls in ends:
        if out and top - out[-1][0] < gap:
            top = out[-1][0] + gap
        out.append((top, name, cls))
    if out and out[-1][0] > 100:
        shift = out[-1][0] - 100
        out = [(t - shift, n, c) for t, n, c in out]
    return out


def _numbers(p: dict, drafts: list[int]) -> str:
    head = "".join(f"<th>{'不投机' if d == 0 else f'{d} 个草稿'}</th>" for d in drafts)
    rows = []
    for ln in p["lines"]:
        by = {q["d"]: q for q in ln["points"]}
        cells = []
        for d in drafts:
            q = by.get(d)
            if not q:
                cells.append("<td>—</td>")
                continue
            acc = f"<small>接受 {pct(q['acc'], sign=False)}</small>" if q["acc"] is not None else ""
            g = f"<small>{esc(pct(q['gain']))} {esc(q['word'])}</small>" if q.get("gain") is not None else ""
            cls = VCLASS[q["verdict"]] if q.get("verdict") else ""
            cells.append(f'<td class="{cls}">{esc(num(q["tok"]["median"]))}{g}{acc}</td>')
        rows.append(f"<tr><th>{esc(ln['name'])}</th>{''.join(cells)}</tr>")
    return (
        f'<details class="lc-num"><summary>数字（{esc(p["unit"])}，各侧的中位数）</summary>'
        f'<div class="scroll"><table><tr><th>设置</th>{head}</tr>{"".join(rows)}</table></div></details>'
    )
