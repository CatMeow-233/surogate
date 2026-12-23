"""The results page of fork/dev card: one self-contained HTML file in Simplified Chinese.

render(res) turns results.json (report.build) into the page. The parts:
  view.py      what the page says, derived from results.json (no HTML)
  charts.py    the charts, as HTML with positions in percent (laid out again at any width)
  sections.py  the sections in reading order
  fmt.py       escaping and number formatting
  page.css     light, dark and automatic theme; layouts for 1280 px down to 360 px
  page.js      the theme switch, copying best.env, filtering the full table

The page loads nothing from the network (system fonts, inline style and script) and escapes every value
read from a file. A dry run says at the very top, and beside every headline figure, that it is synthetic.
"""

from __future__ import annotations

from pathlib import Path

from . import sections as S
from . import view as V
from .fmt import esc

HERE = Path(__file__).resolve().parent

# Applied in <head> so a chosen theme does not flash the automatic one first.
THEME_BOOT = (
    "try{var t=localStorage.getItem('surogate-card-theme');"
    "if(t==='light'||t==='dark')document.documentElement.setAttribute('data-theme',t)}catch(e){}"
)


def asset(name: str) -> str:
    return (HERE / name).read_text(encoding="utf-8")


def render(res: dict) -> str:
    hv = V.hero(res)
    title = "卡上实验结果" + ("（合成数据）" if res.get("synthetic") else "")
    head = (
        '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta name="color-scheme" content="light dark">'
        f"<title>{esc(title)}</title><script>{THEME_BOOT}</script><style>{asset('page.css')}</style></head><body>"
    )
    measured = V.counts(res)
    ao = V.all_on(res)
    if ao["rows"] or ao["manual"]:
        # a session with all-on rows leads with them; the single switches follow when there are any
        charts = [S.all_on(res)] + (
            [S.hero_chart(res, hv), S.effects(res), S.memory(res), S.speculative(res)]
            if measured["ab"] or measured["fail"]
            else []
        )
    else:
        charts = (
            [S.hero_chart(res, hv), S.effects(res), S.memory(res), S.speculative(res)]
            if measured["ab"] or measured["fail"]
            else [S.nothing_yet(res)]
        )
    body = [
        S.synthetic_strip(res),
        S.field(res, hv),
        "<main>",
        *charts,
        S.utilization(res),
        S.details(res),
        "</main>",
        f'<footer class="foot">fork/dev card · results.json 生成于 {esc(res.get("generated", ""))}'
        + ("。合成数据：本页的数字都是编造的。" if res.get("synthetic") else "")
        + "</footer>",
        f"<script>{asset('page.js')}</script></body></html>",
    ]
    return head + "\n".join(b for b in body if b)
