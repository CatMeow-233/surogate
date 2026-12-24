"""Tests of the results page (results_page): every state renders, says what it is, and escapes what it reads.

The documents come from tests/page_fixtures.py (synthetic, built with stats.verdict). The end-to-end dry
run in test_card.py renders the page from a real session as well.
"""

from __future__ import annotations

import copy
import html
import re

import page_fixtures as F
import pytest
from surogate_card.results_page import HERE, fmt, render
from surogate_card.results_page import sections as S
from surogate_card.results_page import view as V


@pytest.fixture(scope="module")
def pages():
    docs = {name: F.scenario(name) for name in F.SCENARIOS}
    return {name: (res, render(res)) for name, res in docs.items()}


def section(page: str, sec_id: str) -> str:
    start = page.index(f'id="{sec_id}"')
    nxt = page.find('<section class="sec"', start)
    return page[start : nxt if nxt > 0 else len(page)]


@pytest.mark.parametrize("name", list(F.SCENARIOS))
def test_every_state_renders_a_whole_offline_page(pages, name):
    res, page = pages[name]
    assert page.startswith("<!DOCTYPE html>") and page.rstrip().endswith("</html>")
    assert '<html lang="zh-CN">' in page and "<h1>" in page
    assert not re.search(r"<script[^>]+src=|<link\b|@import|url\(|https?://", page)  # nothing from the network
    assert page.count("<details") == page.count("</details>")
    assert page.count("<section") == page.count("</section>")


def test_a_dry_run_says_synthetic_at_the_top_and_beside_every_figure(pages):
    res, page = pages["rich"]
    top = page.split("<h1>")[0]
    assert '<div class="synthetic"' in top and "合成数据" in top
    gains = [f for f in V.family_figures(res) if f["state"] == "gain"]
    assert gains and page.count('<em class="syn">合成</em>') == len(gains)
    _, real = pages["nothing"]  # a document with synthetic=False
    assert "合成" not in real


def test_values_from_files_are_escaped(pages):
    res = copy.deepcopy(pages["rich"][0])
    evil = '<img src=x onerror="alert(1)">'
    x = res["experiments"][0]
    x["id"], x["title"], x["model"] = evil, evil, evil
    res["machine"]["gpu"]["name"] = evil
    res["best_env"] += f"# {evil}\n"
    res["not_measured"].append({"id": evil, "reason": evil})
    page = render(res)
    assert "<img" not in page
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in page


def test_the_headline_and_figures_come_from_the_combined_run(pages):
    res, page = pages["rich"]
    hv = V.hero(res)
    assert hv["source"] == "combined" and hv["members"] == res["combined"]["final"]["members"]
    head = V.headline(res, hv)
    best = max((r for r in hv["rows"] if r["role"] == "winner"), key=lambda r: r["gain"])
    n_vars = len(res["combined"]["final"]["env"])
    assert head.startswith(f"一起打开 3 个实验的开关（{n_vars} 个变量）") and fmt.pct(best["gain"], sign=False) in head
    assert V._short_label(best["label"]) in head  # the sentence says which metric the percentage is
    train = next(f for f in V.family_figures(res, hv) if f["family"] == "train")
    row = next(r for r in hv["rows"] if r["id"] == "T31-0.6b-bf16")
    assert train["big"] == fmt.pct(row["gain"]) and train["ab"]["a"] == fmt.bare(row["a"]["median"], "tok/s")
    assert 'class="field tone-gain"' in page


def test_undecided_is_never_drawn_as_a_gain(pages):
    res, page = pages["large"]
    rows = V.effect_rows(res)
    better = [r for r in rows if r["kind"] == "measured" and r["verdict"] == "better"]
    assert page.count('<div class="fx-row v-better">') == len(better)
    assert all(V.verdict(V.primary(x)) == "better" for x in res["experiments"] if x["id"] in {r["id"] for r in better})
    undecided = [r for r in rows if r["kind"] == "measured" and r["verdict"] == "undecided"]
    assert undecided and page.count('<div class="fx-row v-undecided">') >= len(undecided)
    for r in V.hero(res)["rows"]:
        assert r["verdict"] == V.verdict({"verdict": r["verdict"]})


def test_failed_correctness_is_prominent(pages):
    res, page = pages["rich"]
    fails = [x["id"] for x in res["experiments"] if x["correctness"]["status"] == "fail"]
    best = section(page, "best")
    assert f"正确性未通过：{len(fails)} 个开关" in best
    assert all(f in best for f in fails)
    assert page.index("正确性未通过：") < page.index('id="effects"')


def test_an_interrupted_session_says_what_is_missing(pages):
    res, page = pages["interrupted"]
    field = page.split("</header>")[0]
    assert "会话被中断（可续跑）" in field and "还没有跑正确性检查" in field and "没有测完" in field
    assert "合并运行还没有开始" in field
    assert 'class="field tone-open"' in field
    assert "best.env 暂不导出" in V.headline(res)


def test_nothing_better_and_empty_still_make_sense(pages):
    res, page = pages["nothing"]
    assert V.headline(res).startswith("没有开关超出噪声")
    assert V.hero(res)["source"] == "none" and 'class="field tone-none"' in page
    assert all(f["state"] != "gain" for f in V.family_figures(res))
    res, page = pages["empty"]
    assert "没有选中任何实验" in V.headline(res)
    assert 'id="nothing"' in page and 'class="figs"' not in page and 'id="effects"' not in page
    assert "nvidia-smi: command not found" in page  # the machine table still says why


def test_effect_axis_for_three_and_eighty_rows():
    for name in ("nothing", "large"):
        for blk in V.effect_blocks(V.effect_rows(F.scenario(name))):
            sc = V.effect_scale(blk["rows"])
            assert sc["lo"] < V.axis_t(0, sc) < sc["hi"] and 0.0 in sc["ticks"]
            assert sc["ticks"] == sorted(sc["ticks"]) and 3 <= len(sc["ticks"]) <= 8
            assert 0.0 not in sc["minor"] and len(sc["ticks"]) - len(sc["minor"]) <= 4  # what a phone keeps
    assert V.effect_scale(V.effect_rows(F.scenario("nothing")))["c"] is None  # small effects: a linear axis
    blocks = {(b["family"], b["part"]): b["rows"] for b in V.effect_blocks(V.effect_rows(F.scenario("large")))}
    assert V.effect_scale(blocks[("serve", "space")])["c"]  # +100 % KV beside +6.7 %: compressed
    assert V.effect_scale(blocks[("train", "speed")])["c"] is None  # speed has its own, linear axis
    assert all(r["part"] == "space" for r in blocks[("serve", "space")])


def test_speed_and_space_never_share_an_axis(pages):
    res, page = pages["rich"]
    for blk in V.effect_blocks(V.effect_rows(res)):
        kinds = {(V.primary(V.by_id(res)[r["id"]]) or {}).get("kind") for r in blk["rows"] if r["kind"] == "measured"}
        assert kinds <= ({"memory", "capacity"} if blk["part"] == "space" else {"speed", "quality", "info"})


def test_memory_and_speculative_views(pages):
    res, page = pages["rich"]
    mv = V.memory(res)
    assert [r["id"] for r in mv["starts"]] == ["P0-1-l128"] and mv["starts_same"] == 2
    assert mv["hidden_peaks"] > 0 and all(r["unit"] == "GiB" for r in mv["gib"]["rows"])
    panels = V.speculative(res)
    assert [p["model"] for p in panels] == ["q35-9b-q5km", "s27b-nvfp4"]
    for p in panels:
        # an older results.json: the flag on B alone means A runs without drafts (the point at 0)
        assert p["drafts"] == [0, 1, 2, 3] and len(p["lines"]) == 4
        assert all(len(ln["points"]) == 4 and ln["points"][0]["d"] == 0 for ln in p["lines"])
        assert {ln["name"] for ln in p["lines"]} == {"L1-u1", "L1-u8", "Lall-u1", "Lall-u8"}
        assert ["L1-u1", "Lall-u1"] in p["same"]  # coinciding lines are named
    assert 'id="spec"' in page and 'id="spec"' not in pages["nothing"][1]


def test_every_chart_has_its_numbers_as_text(pages):
    res, page = pages["rich"]
    for r in V.effect_rows(res):
        if r["kind"] == "measured":
            assert fmt.pct(r["gain"]) in page
    for r in V.hero(res)["rows"]:
        assert fmt.num(r["a"]["median"]) in section(page, "best")


def test_the_style_keeps_its_promises():
    css = (HERE / "page.css").read_text(encoding="utf-8")
    sizes = [float(v) for v in re.findall(r"font(?:-size)?:\s*(?:[^;]*?\s)?(\d+(?:\.\d+)?)px", css)]
    assert sizes and min(sizes) >= 13
    assert re.search(r"body \{[^}]*font: 16px", css) and "tabular-nums" in css
    dark = re.findall(r"color-scheme: dark;([^}]*)\}", css)
    assert len(dark) == 2 and dark[0].split() == dark[1].split()  # automatic and chosen dark agree
    assert "gradient" not in css and "max-width: 1240px" in css


def test_number_formatting():
    assert fmt.pct(-0.031) == "\u22123.1%" and fmt.pct(0.0563) == "+5.6%" and fmt.pct(1.02) == "+102%"
    assert fmt.pct(0) == "0%" and fmt.pct(float("inf")) == "—"
    assert fmt.num(12769.18) == "12,769" and fmt.num(81.37) == "81.4" and fmt.num(None) == "—"
    assert fmt.value(20480, "MiB") == "20.0 GiB" and fmt.value(0.75, "") == "75.0%"


# -- the findings of the review ------------------------------------------------------------------------


def _pct_back(text: str) -> float:
    return float(text.replace("\u2212", "-").rstrip("%")) / 100


def test_the_effect_chart_prints_the_numbers_of_results_json(pages):
    """Every measured row: the printed percent is the primary gain, the range is B's min and max against
    A's median, oriented so that positive is better."""
    res, page = pages["large"]
    ids = V.by_id(res)
    rows = re.findall(
        r'<div class="fx-row v-\w+"><div class="fx-lab"><b class="fx-id">([^<]+)</b>.*?<div class="fx-val"><b>([^<]+)</b>'
        r'.*?<div class="fx-sub">([^<]*)</div>',
        page,
    )
    checked = 0
    for eid, shown, sub in rows:
        x = ids[html.unescape(eid)]
        m = V.primary(x)
        if not V.comparable(m) or V.unstarted(x):
            continue
        assert shown == fmt.pct(m["gain"]), eid
        s = -1 if m["better"] == "lower" else 1
        a = m["a"]["median"]
        lo = s * (m["b"]["min"] - a) / abs(a)
        hi = s * (m["b"]["max"] - a) / abs(a)
        rng = re.search(r"B ([^ ]+) 到 ([^ ]+) ·|B 各次都是 ([^ ]+) ·", html.unescape(sub))
        assert rng, sub
        got = [v for v in rng.groups() if v]
        want = sorted((lo, hi))
        assert got == [fmt.pct(v) for v in want] or got == [fmt.pct(want[0])], (eid, got, want)
        checked += 1
    assert checked > 40


def test_every_figure_says_where_it_comes_from(pages):
    res = copy.deepcopy(pages["rich"][0])
    res["combined"] = {"winners": [], "blocked": [], "default_kept": [], "rounds": [], "final": None}
    figs = V.family_figures(res)
    ids = V.by_id(res)
    for f in figs:
        if f["state"] != "gain":
            continue
        assert f["qualifier"], f
        eid = f["where"].split(" · ")[-1]
        cls = ids[eid]["class"]
        assert cls != "different", f"{eid}: a result that changes the output is not a headline figure"
        if cls != "identical":
            assert V.CLASS_ZH[cls] in f["qualifier"]
    mem = figs[-1]
    assert "best.env" in mem["qualifier"] and mem["qualifier"].startswith("单项结果")
    train = figs[1]
    assert not train["where"].endswith("T20")  # +7.2 % but of the class "different": not the training figure
    for combined in (pages["rich"][0]["combined"], res["combined"]):
        quality = copy.deepcopy(pages["rich"][0])
        quality["combined"] = combined
        for x in quality["experiments"]:
            x["class"] = "different"
        assert all(f["state"] != "gain" for f in V.family_figures(quality))


def test_a_refused_start_is_not_a_memory_regression(pages):
    res, page = pages["rich"]
    x = V.by_id(res)["P0-1-l128"]
    assert V.unstarted(x) == ["A"]
    mv = V.memory(res)
    assert all(r["id"] != "P0-1-l128" for r in mv["gib"]["rows"] + mv["tokens"]["rows"])
    assert mv["unstarted"] == ["P0-1-l128"]
    row = next(r for r in V.effect_rows(res) if r["id"] == "P0-1-l128")
    assert row["kind"] == "start" and row["verdict"] == "better" and "A 0/6" in row["note"]
    table = S.metrics_table(x)
    assert "不可比" in table and "inf" not in table and "4918" not in table and "A 0/6 次启动 → B 6/6 次启动" in table
    assert "inf%" not in page and "−4918" not in page


def test_failed_correctness_is_in_the_headline_and_the_field(pages):
    for name in ("rich", "nothing"):
        res, page = pages[name]
        n = V.counts(res)["fail"]
        if not n:
            continue
        field = page.split("</header>")[0]
        assert f"另有 {n} 个开关正确性未通过" in V.headline(res)
        assert f'<a href="#problems">{n} 个开关正确性未通过' in field and 'id="problems"' in page


def test_the_hero_legend_names_a_baseline_that_is_not_the_default(pages):
    res = copy.deepcopy(pages["rich"][0])
    res["combined"] = {"winners": [], "blocked": [], "default_kept": [], "rounds": [], "final": None}
    top = V.hero(res)["rows"][0]["id"]
    x = next(x for x in res["experiments"] if x["id"] == top)
    x["a"]["env"] = {"SUROGATE_FORK_FORCE_GRAPH_WARMUP": "1"}
    hv = V.hero(res)
    assert hv["source"] == "single" and not hv["a_default"]
    best = S.hero_chart(res, hv)
    assert "基线：默认设置" not in best and "A：SUROGATE_FORK_FORCE_GRAPH_WARMUP=1" in best
    assert "基线：默认设置" in S.hero_chart(pages["rich"][0], V.hero(pages["rich"][0]))


def test_speculative_lines_follow_the_drafts_of_each_side(pages):
    res = copy.deepcopy(pages["rich"][0])
    for x in res["experiments"]:
        if x["id"].startswith("P0-3-s27b"):
            d = int(re.search(r"-d(\d)-", x["id"]).group(1))
            x["a"]["drafts"], x["b"]["drafts"] = d, d  # an env-only switch at a fixed draft count (T58, T78)
    p = next(p for p in V.speculative(res) if p["model"] == "s27b-nvfp4")
    assert p["drafts"] == [1, 2, 3]  # no point at 0: nothing ran without drafts
    sides = {ln["side"] for ln in p["lines"]}
    assert sides == {"A", "B"} and len(p["lines"]) == 8
    a_line = next(ln for ln in p["lines"] if ln["side"] == "A")
    assert all(q["verdict"] is None for q in a_line["points"])  # the A side is drawn, never judged


def test_host_memory_is_not_video_memory(pages):
    res = copy.deepcopy(pages["rich"][0])
    x = next(x for x in res["experiments"] if x["id"] == "T30")
    host = F.Gen(3).metric("peak_mib", 90328.0, 43969.0, 0.001, floor=0.003)
    host["label"] = "主机内存峰值（最大 RSS）"
    x["speed"]["metrics"]["host_peak_mib"] = host
    mv = V.memory(res)
    assert [r["metric"] for r in mv["host"]["rows"]] == ["host_peak_mib"]
    assert all(r["metric"] != "host_peak_mib" for r in mv["gib"]["rows"])
    assert "主机" not in V.memory_figure(res)["what"]
    assert "<h3>主机内存</h3>" in S.memory(res)


def test_rules_and_comparisons_are_written_in_words(pages):
    res, _ = pages["rich"]
    x = V.by_id(res)["T62"]
    body = S._exp_body(x)
    assert "证实规则：每 token 毫秒（1 lane），判为更快" in body
    assert "比较工具的输出" in body and "输出相同" in body
    assert "改善（数值变化）" in S.metrics_table(x)


def test_the_gpu_error_is_on_the_first_screen(pages):
    res, page = pages["empty"]
    field = page.split("</header>")[0]
    assert "nvidia-smi: command not found" in field


def test_inconsistent_metrics_do_not_break_the_page(pages):
    base = pages["rich"][0]
    for mutate in (
        lambda m, sp: m.update(a=None),
        lambda m, sp: m["b"].update(max=None),
        lambda m, sp: sp.update(failed_runs="two", runs="six", contended_runs=None),
    ):
        res = copy.deepcopy(base)
        for x in res["experiments"]:
            if V.is_ab(x):
                for m in x["speed"]["metrics"].values():
                    if m.get("b"):
                        mutate(m, x["speed"])
        page = render(res)
        assert page.rstrip().endswith("</html>")
    res = copy.deepcopy(base)
    x = next(x for x in res["experiments"] if V.is_ab(x))
    x["speed"]["failed_runs"] = "<b>"  # not a count: not listed, and never printed as markup
    assert x["id"] not in [f["id"] for f in V.problems(res)["failed_runs"]]
    assert "<b>次" not in S.problems(res)


def test_headline_ids_do_not_break_at_their_hyphens(pages):
    res, page = pages["rich"]
    h1 = page.split("<h1>")[1].split("</h1>")[0]
    assert '<span class="nw">q35-9b-q5km</span>' in h1 and '<span class="nw">qwen3-0_6b</span>' in h1
