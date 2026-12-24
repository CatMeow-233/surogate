"""Tests of the quick path: the switch profiles (fork/card/profiles/*.env), the all-on rows ALL-* of the catalog,
`fork/dev card run --quick` end to end on the fake tools (the bisection included) and its page."""

from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path

import pytest

CARD = Path(__file__).resolve().parents[1]
ROOT = CARD.parents[1]
PROFILES = CARD / "profiles"
sys.path.insert(0, str(CARD / "src"))

from surogate_card import __main__ as cli  # noqa: E402
from surogate_card import catalog as C  # noqa: E402
from surogate_card import profiles as P  # noqa: E402
from surogate_card import session as SS  # noqa: E402


def profile_files() -> list[Path]:
    return sorted(PROFILES.glob("*.env"))


def all_vars() -> list[P.Var]:
    return [v for p in profile_files() for v in P.parse(p)]


# -- the profiles --------------------------------------------------------------------------------


def test_every_profile_parses_and_says_it_is_unmeasured():
    files = profile_files()
    assert files
    for p in files:
        head = "\n".join(p.read_text(encoding="utf-8").splitlines()[:3])
        assert "RTX 5090" in head and "没有" in head and "测量" in head, p
        assert "best.env" in head, p
        assert P.parse(p)


def test_every_profile_variable_exists_in_the_code():
    blob = []
    for d in ("csrc/src", "surogate", "fork/native"):
        for f in (ROOT / d).rglob("*"):
            if f.suffix in (".cpp", ".h", ".cu", ".cuh", ".py") and f.is_file():
                blob.append(f.read_text(encoding="utf-8", errors="replace"))
    text = "\n".join(blob)
    missing = sorted({v.name for v in all_vars() if v.name not in text})
    assert not missing, f"profile variables read nowhere in the code: {missing}"


def ledger_blocks() -> dict[str, str]:
    """The raw text (switch and comments) of every ledger topic: the comments carry the evidence too."""
    text = (ROOT / "fork/patches/ledger.toml").read_text(encoding="utf-8")
    out = {}
    for block in text.split("\n[[topic]]\n")[1:]:
        m = re.search(r'^id = "(T\d+)"', block, re.MULTILINE)
        out[m.group(1)] = block
    return out


def ledger_switch(tid: str) -> str:
    return next(
        t.get("switch", "")
        for t in tomllib.loads((ROOT / "fork/patches/ledger.toml").read_text())["topic"]
        if t["id"] == tid
    )


# What a ledger topic must say for a profile to call its switch of a class. Identical: the topic states bit
# identity (in the switch field or its comments) and its switch field states no difference. The difference
# phrases are checked first, so a topic that says "results differ within tolerance" is never identical.
TOLERANCE = re.compile(r"within tolerance")
DIFFERENT = re.compile(
    r"results (?:with the switch on )?differ|a different loss|hence off|leave the baseline|batch composition"
)
# Identical only under a condition the ledger states (T78: greedy only); a profile must repeat the condition.
CONDITIONAL = re.compile(r"temperature > 0: a different sample")
IDENTICAL = re.compile(
    r"bit-identical|byte-identical|identical results|[Ss]ame bits|outputs unchanged|greedy tokens identical"
)


def ledger_class(tid: str) -> str | None:
    sw = ledger_switch(tid)
    if TOLERANCE.search(sw):
        return "tolerance"
    if DIFFERENT.search(sw):
        return "different"
    if IDENTICAL.search(ledger_blocks()[tid]):
        return "identical"
    return None


def test_profile_classes_and_topics_match_the_ledger_and_the_catalog():
    """Every profile line names the ledger topic whose switch field names the variable, the class that topic
    states, and the class of the catalog's own experiments of that topic that turn the variable on."""
    cat = C.load(CARD / "experiments.toml")
    for v in all_vars():
        assert v.name in ledger_switch(v.topic), f"{v.profile}: {v.name} is not in the switch field of {v.topic}"
        assert ledger_class(v.topic) == v.cls, (
            f"{v.profile}: {v.name} says {v.cls}, ledger {v.topic} says {ledger_class(v.topic)}"
        )
        own = [e for e in cat.experiments if e.topic == v.topic and not e.all_on and e.b.env.get(v.name) == v.value]
        own = own or [e for e in cat.experiments if e.topic == v.topic and not e.all_on and v.name in e.b.env]
        assert own, f"{v.profile}: no experiment of {v.topic} turns {v.name} on"
        assert any(e.cls == v.cls for e in own), f"{v.profile}: the experiments of {v.topic} are {[e.cls for e in own]}"


def test_a_conditionally_identical_switch_says_so_in_its_profile():
    """A switch that is identical only under a condition (T78: temperature 0) says so in its comment line and
    in the header of its file, because the owner may source the file for manual serving at temperature > 0."""
    found = 0
    for p in profile_files():
        text = p.read_text(encoding="utf-8")
        head = text.split("\nexport ", 1)[0]
        for v in P.parse(p):
            if v.cls == "identical" and CONDITIONAL.search(ledger_switch(v.topic)):
                found += 1
                assert "只在温度 0" in v.desc and "温度 > 0" in v.desc, f"{p.name}: {v.topic} {v.desc}"
                assert f"{v.topic} 只在温度 0" in head, f"{p.name}: the header must name the {v.topic} condition"
    assert found == 2  # T78 in serve-gguf and serve-nvfp4


def test_the_class_rule_tells_the_classes_apart():
    """The rule above on topics whose class is known: it must not call a quality or tolerance switch identical."""
    assert ledger_class("T86") == "tolerance"
    # T75 (rollouts leave the baseline and the batch) and T85 (admission, hence batch composition, changes)
    assert {ledger_class(t) for t in ("T38", "T68", "T70", "T94", "T46", "T75", "T85")} == {"different"}
    assert CONDITIONAL.search(ledger_switch("T78")) and not CONDITIONAL.search(ledger_switch("T58"))
    assert {ledger_class(t) for t in ("T58", "T62", "T63", "T82", "T89", "T14", "T15", "T39", "T66", "T67")} == {
        "identical"
    }


def test_all_rows_read_their_switches_from_the_profiles():
    cat = C.load(CARD / "experiments.toml")
    rows = [e for e in cat.experiments if e.all_on]
    measured = [e for e in rows if e.mode != "manual"]
    assert len(measured) >= 6 and all(e.topic == "ALL" for e in rows)
    used = set()
    for e in measured:
        vs = P.load(PROFILES, e.raw["profiles"])
        assert e.b.env == {v.name: v.value for v in vs}, e.id
        assert not e.a.env and e.a.is_env_only() and e.b.is_env_only(), f"{e.id}: A must be the default"
        assert e.excluded, f"{e.id}: say what the row leaves out and why"
        assert e.cls == "identical" and all(v.cls == "identical" for v in e.profile_vars)
        used.update(e.raw["profiles"])
    assert used == {p.stem for p in profile_files()}, "a profile no row reads"
    assert len({e.priority for e in measured}) == len(measured), "one tier a row: each row finishes before the next"
    # a normal session never selects them, --quick selects only them
    assert not any(e.all_on for e in SS.select(cat, None, 9))
    assert all(e.all_on for e in SS.select(cat, None, 1, quick=True))


def named_topics(texts: list[str]) -> set[str]:
    """The ledger ids an excluded list names: T36, and ranges such as T13–T15."""
    out = set()
    for m in re.finditer(r"T(\d+)(?:[–-]T(\d+))?", " ".join(texts)):
        lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
        out.update(f"T{i}" for i in range(lo, hi + 1))
    return out


def excluded_heads(texts: list[str]) -> set[str]:
    """The ledger ids each excluded line is about: the ids before the line's first '：' outside parentheses. An id
    that a line only mentions in its reason ('…，所以它在 profile 里') does not count as left out."""
    heads = []
    for text in texts:
        depth = 0
        for i, ch in enumerate(text):
            if ch in "（(":
                depth += 1
            elif ch in "）)":
                depth -= 1
            elif ch == "：" and depth == 0:
                heads.append(text[:i])
                break
        else:
            heads.append(text)
    return named_topics(heads)


def test_excluded_heads_ignore_ids_named_only_in_a_reason():
    lines = [
        "T58、T62：只作用于 GGUF（T89 不看权重格式，所以它在 profile 里）",
        "T13–T15（cpu）：只作用于 cpu_training",
    ]
    assert excluded_heads(lines) == {"T58", "T62", "T13", "T14", "T15"}
    assert "T89" in named_topics(lines)


def test_the_lora_row_names_every_opt_in_lora_switch():
    """Every default-off ledger switch about LoRA, and every topic with its own catalog entry on the row's config,
    is either in the LoRA row or heads a line of its excluded list, with a reason."""
    cat = C.load(CARD / "experiments.toml")
    row = next(e for e in cat.experiments if e.id == "ALL-lora-fp8-8b")
    on = {v.topic for v in row.profile_vars}
    left = excluded_heads(row.excluded)
    topics = tomllib.loads((ROOT / "fork/patches/ledger.toml").read_text())["topic"]
    lora = [t["id"] for t in topics if "lora" in t["title"].lower() and "default off" in t.get("switch", "")]
    assert "T2" in lora and "T36" in lora
    yaml = row.raw["vars"]["base_yaml"]
    own = {e.topic for e in cat.experiments if not e.all_on and e.raw.get("vars", {}).get("base_yaml") == yaml}
    own = sorted(t for t in own if re.fullmatch(r"T\d+", t))
    assert {"T110", "T113", "T114"} <= set(own)
    missing = [t for t in [*lora, *own] if t not in on and t not in left]
    assert not missing, f"ALL-lora-fp8-8b neither turns on nor excludes {missing}"


# The ledger's serving switches: the variable prefixes of the serve topics.
SERVE_SWITCH = re.compile(r"SUROGATE_(?:FORK_)?SERVE_|SUROGATE_FORK_GGML_|SUROGATE_NVFP4_GENERIC")


def test_the_serve_rows_name_every_serve_switch():
    """Every serving row of the quick path turns each ledger serving switch on (through its profile) or names it in
    its excluded list, so the row and its list read together are the whole set of serving switches."""
    cat = C.load(CARD / "experiments.toml")
    topics = tomllib.loads((ROOT / "fork/patches/ledger.toml").read_text())["topic"]
    serve = [t["id"] for t in topics if SERVE_SWITCH.search(t.get("switch", ""))]
    assert {"T58", "T89", "T96", "T124", "T127", "T129"} <= set(serve)
    rows = [e for e in cat.experiments if e.all_on and e.mode != "manual" and e.workload.startswith("serve")]
    assert len(rows) >= 5
    for e in rows:
        on = {v.topic for v in e.profile_vars}
        left = excluded_heads(e.excluded)
        missing = [t for t in serve if t not in on and t not in left]
        assert not missing, f"{e.id} neither turns on nor excludes {missing}"


def quick_table() -> list[dict]:
    """The rows of the quick-path table in fork/docs/card.md: id, profile, topics named before the profile, hours."""
    text = (ROOT / "fork/docs/card.md").read_text(encoding="utf-8")
    section = text.split("## 快速路径：全部开关一起打开", 1)[1].split("\n## ", 1)[0]
    out, last = [], None
    for ln in section.splitlines():
        m = re.match(r"^\| `(ALL-[^`]+)` \|.*\| (.*) \| ([\d.]+) h \|$", ln)
        if not m:
            continue
        cell = m.group(2)
        if cell == "同上":
            row = dict(last, id=m.group(1), hours=m.group(3))
        else:
            prof = re.search(r"（`([a-z0-9-]+)`", cell)
            assert prof, ln
            row = {"id": m.group(1), "profile": prof.group(1), "topics": named_topics([cell[: prof.start()]])}
            row["hours"] = m.group(3)
        out.append(row)
        last = row
    return out


def test_the_card_page_table_matches_the_catalog(tmp_path, capsys):
    """fork/docs/card.md lists every measured ALL row in run (priority) order, with the topics its profile turns
    on and the hours `card list --quick` prints for it."""
    cat = C.load(CARD / "experiments.toml")
    measured = sorted((e for e in cat.experiments if e.all_on and e.mode != "manual"), key=lambda e: e.priority)
    table = quick_table()
    assert [r["id"] for r in table] == [e.id for e in measured], "the card.md table: rows or their order"
    for r, e in zip(table, measured):
        assert [r["profile"]] == e.raw["profiles"], e.id
        assert r["topics"] == {v.topic for v in e.profile_vars}, f"{e.id}: card.md names {sorted(r['topics'])}"
    assert cli.main(["--root", str(ROOT), "list", "--quick", "--dry-run", "--out", str(tmp_path), "--gpu", ""]) == 0
    hours = {ln.split()[0]: ln.split()[4] for ln in capsys.readouterr().out.splitlines() if ln.startswith("ALL-")}
    for r in table:
        assert r["hours"] == hours[r["id"]], f"{r['id']}: card.md {r['hours']} h, card list {hours[r['id']]} h"


def test_the_documented_quick_budget_covers_the_rows_with_their_extra_looks(tmp_path):
    """card.md's quick command gives a budget that covers the ten rows on an average night: their first rounds
    (est_s, as card list --quick) plus the extra looks of the sequential plan, simulated through the real Session
    for rows without an effect at 1 % noise (about 1.1 more runs a row; real gains add more). fork/README.md gives the
    same budget."""
    from surogate_card import execute as X
    from surogate_card import simulate as SIM

    cat = C.load(CARD / "experiments.toml")
    ctx = X.Context(root=ROOT, out=tmp_path, gpu="", dry_run=False, fake_profile=None, inputs={})
    sess = SS.Session(cat, ctx, SIM._Journal(tmp_path / "j"), quick=True)
    first = one_run = 0.0
    for e in sess.selected:
        if e.mode != "ab":
            continue
        cmp = sess.compare_spec(e)
        runs = 2 + (1 if isinstance(cmp, dict) and cmp.get("baseline_twice") else 0) + 2 * sess.repeats
        first += runs * sess.estimate(e) + 60 * len(e.checks)
        one_run += sess.estimate(e)
    sim = tmp_path / "sim.toml"
    sim.write_text(SIM.catalog_text(10, cat.defaults), encoding="utf-8")
    r = SIM.simulate(C.load(sim), 10, True, 0.01, 0.0, 120, "normal", seed=2)
    expected_h = (first + (r["runs_per_row"] - r["first_look_runs"]) * one_run) / 3600
    assert 9.5 < expected_h < 10.5, expected_h
    text = (ROOT / "fork/docs/card.md").read_text(encoding="utf-8")
    budget = re.search(r"^fork/dev card run --quick --inputs card-inputs.toml --budget (\d+)h", text, re.MULTILINE)
    assert budget and int(budget.group(1)) >= expected_h, (budget and budget.group(0), expected_h)
    readme = (ROOT / "fork/README.md").read_text(encoding="utf-8")
    assert f"--budget {budget.group(1)}h > card-quick.log" in readme


def test_profile_and_catalog_errors(tmp_path):
    good = PROFILES / "serve-nvfp4.env"
    text = good.read_text(encoding="utf-8")
    bad = tmp_path / "x.env"
    bad.write_text("\n".join(text.splitlines()[3:]), encoding="utf-8")
    with pytest.raises(P.ProfileError, match="first 3 lines"):
        P.parse(bad)
    bad.write_text(text.replace("# T89 identical", "# T89 identica1"), encoding="utf-8")
    with pytest.raises(P.ProfileError):
        P.parse(bad)
    bad.write_text(re.sub(r"^# T78 .*\n", "", text, flags=re.MULTILINE), encoding="utf-8")
    with pytest.raises(P.ProfileError, match="SUROGATE_FORK_SERVE_LOOKUP_DRAFT needs"):
        P.parse(bad)
    # a row of the class identical that reads a tolerance switch is a catalog error
    (tmp_path / "profiles").mkdir()
    (tmp_path / "profiles" / "t.env").write_text(text.replace("# T89 identical", "# T89 tolerance"), encoding="utf-8")
    header = (CARD / "tests/data/mini.toml").read_text(encoding="utf-8").split("\n[[experiment]]", 1)[0]
    row = '\n[[experiment]]\nid = "ALL-x"\ntopic = "ALL"\ntitle = "t"\nsource = "s"\nworkload = "{w}"\nprofiles = ["t"]\nprimary = "{p}"\n'
    w = next(iter(tomllib.loads(header)["workload"]))
    p = next(iter(tomllib.loads(header)["workload"][w]["metrics"]))
    (tmp_path / "c.toml").write_text(header + row.format(w=w, p=p), encoding="utf-8")
    with pytest.raises(C.CatalogError, match="another class"):
        C.load(tmp_path / "c.toml")


# -- the quick session end to end -----------------------------------------------------------------

IDS = "ALL-nvfp4-27b-mtp1,ALL-cpu-8b,ALL-kv-q8b-w8,ALL-grpo"


def quick(out: Path, *extra: str) -> int:
    return cli.main(["--root", str(ROOT), "run", "--quick", "--dry-run", "--out", str(out), "--gpu", "", *extra])


@pytest.fixture(scope="module")
def quick_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("quick") / "q"
    return out, quick(out, "--ids", IDS)


def results(out: Path) -> dict:
    return json.loads((out / "results.json").read_text(encoding="utf-8"))


def test_quick_runs_the_rows_then_bisects_the_ones_that_fail(quick_run):
    out, code = quick_run
    assert code == 0
    res = results(out)
    assert res["quick"] and res["synthetic"] and res["state"] == "done"
    bis = {b["row"]: b for b in res["bisections"]}
    assert bis["ALL-kv-q8b-w8"]["state"] == "not_needed"
    # the fake profile: T89 slows the NVFP4 row down, the T14 accumulation crashes cpu_training
    assert bis["ALL-nvfp4-27b-mtp1"]["kind"] == "speed" and bis["ALL-nvfp4-27b-mtp1"]["culprits"] == [
        "SUROGATE_FORK_SERVE_DECODE_PDL"
    ]
    cpu = bis["ALL-cpu-8b"]
    assert cpu["kind"] == "correctness" and cpu["state"] == "done"
    assert cpu["culprits"] == ["SUROGATE_FORK_HOST_GRAD_ACCUM"] and cpu["culprit_topics"] == ["T14"]
    # every switch of the cpu_training profile but the culprit
    assert cpu["final"]["correct"]["gate"] and len(cpu["final"]["vars"]) == len(P.parse(PROFILES / "train-cpu.env")) - 1
    state = json.loads((out / "state.json").read_text(encoding="utf-8"))["steps"]
    assert not any(k.startswith(("noise:", "warm:")) for k in state), "a quick session has no A/A and no warm-up"
    sides = [k.split(":")[3] for k in state if k.startswith("speed:ALL-kv-q8b-w8:")]
    # its primary metric is a count without spread: the exact permutation test decides at six runs a side, not two
    assert sides == ["A", "B", "B", "A"] * 3
    # every row finished (correctness and speed) before the next one started
    order = [r["experiment"] for r in state.values() if r.get("experiment", "").startswith("ALL-")]
    firsts = [order.index(i) for i in ("ALL-nvfp4-27b-mtp1", "ALL-kv-q8b-w8", "ALL-cpu-8b")]
    assert firsts == sorted(firsts) and order.index("ALL-cpu-8b") > max(
        i for i, x in enumerate(order) if x == "ALL-kv-q8b-w8"
    )
    env = (out / "best.env").read_text(encoding="utf-8")
    assert "export " not in env and "--quick" in env


def test_quick_page_leads_with_the_all_on_rows(quick_run):
    out, _ = quick_run
    page = (out / "index.html").read_text(encoding="utf-8")
    h1 = re.search(r"<h1>(.*?)</h1>", page, re.S).group(1)
    assert "全部开关一起打开" in re.sub(r"<[^>]+>", "", h1)
    first_section = re.search(r'<section class="sec" id="([^"]+)"', page).group(1)
    assert first_section == "allon"
    assert 'id="best"' not in page  # no single switches in this session: no second hero chart
    assert "SUROGATE_FORK_HOST_GRAD_ACCUM" in page.split('id="bisect"', 1)[1]
    assert page.count('<details class="block"><summary><h3>ALL-') == 4  # three rows and the GRPO entry
    assert "fork/card/profiles/serve-nvfp4.env" in page


def test_a_bisection_resumes_after_the_budget(tmp_path):
    out = tmp_path / "b"
    assert quick(out, "--ids", "ALL-cpu-8b", "--max-new-steps", "6") == 3
    first = results(out)
    b = next(x for x in first["bisections"] if x["row"] == "ALL-cpu-8b")
    assert b["state"] == "running" and not b["culprits"]
    assert quick(out, "--ids", "ALL-cpu-8b") == 0
    b = next(x for x in results(out)["bisections"] if x["row"] == "ALL-cpu-8b")
    assert b["state"] == "done" and b["culprits"] == ["SUROGATE_FORK_HOST_GRAD_ACCUM"]


def test_quick_and_full_sessions_do_not_share_a_directory(tmp_path):
    out = tmp_path / "m"
    assert quick(out, "--ids", "ALL-grpo") == 0
    code = cli.main(["--root", str(ROOT), "run", "--dry-run", "--out", str(out), "--gpu", "", "--ids", "T21"])
    assert code == 4


def test_list_quick_names_the_rows(tmp_path, capsys):
    assert cli.main(["--root", str(ROOT), "list", "--quick", "--dry-run", "--out", str(tmp_path), "--gpu", ""]) == 0
    text = capsys.readouterr().out
    ids = [ln.split()[0] for ln in text.splitlines() if ln.startswith("ALL-")]
    assert ids[:6] == [
        "ALL-gguf-27b-mtp1",
        "ALL-gguf-9b-mtp1",
        "ALL-nvfp4-27b-mtp1",
        "ALL-kv-q8b-w8",
        "ALL-cpu-8b",
        "ALL-lora-fp8-8b",
    ]
    assert "不含加测与二分" in text


def test_the_quick_page_states_the_quick_rules(quick_run):
    """The '怎么判定' block of a quick page describes the quick session, not the full one."""
    out, _ = quick_run
    page = (out / "index.html").read_text(encoding="utf-8")
    block = page.split("<h3>怎么判定</h3>", 1)[1].split("</details>", 1)[0]
    assert "快速会话" in block and "A B B A" in block and "噪声底取 A 侧自身的离散" in block
    assert "best.env 不导出任何开关" in block and "相互作用的一对" in block
    for full in ("A B B A A B", "同一基线测两遍", "最后所有入选的开关一起打开"):
        assert full not in block, full


# -- planted faults on the GGUF row: a pair that fails only together, a failing default -----------------

COLUMNS = "SUROGATE_SERVE_GGML_DECODE_COLUMNS"  # T58, first of serve-gguf
GGUF_ROW = "ALL-gguf-27b-mtp1"


def planted(tmp_path: Path, effect: str) -> Path:
    p = tmp_path / "fake.toml"
    p.write_text((CARD / "fake/profile.toml").read_text(encoding="utf-8") + "\n" + effect, encoding="utf-8")
    return p


@pytest.mark.parametrize(
    "partner",
    [
        "SUROGATE_FORK_SERVE_LOOKUP_DRAFT",  # T78: the other half of the row
        "SUROGATE_FORK_GGML_NORM_Q8",  # T63: the same half as T58
    ],
)
def test_a_pair_that_fails_only_together_is_found_and_left_out(tmp_path, partner):
    fake = planted(
        tmp_path,
        f'[[effect]]\nexperiment = "*{GGUF_ROW}*"\nmatch = {{ {COLUMNS} = "1", {partner} = "1" }}\ndiffers = true\n',
    )
    out = tmp_path / "o"
    assert quick(out, "--ids", GGUF_ROW, "--fake-profile", str(fake)) == 0
    b = next(x for x in results(out)["bisections"] if x["row"] == GGUF_ROW)
    assert b["kind"] == "correctness" and b["state"] == "done"
    assert b["pairs"] == [[COLUMNS, partner]] and not b["unexplained"] and not b["culprits"]
    assert b["dropped"] == [partner]
    final = b["final"]
    assert final["state"] == "done" and final["correct"]["gate"] and final["metric"] is not None
    rest = len(P.parse(PROFILES / "serve-gguf.env")) - 1  # the row's switches but the dropped partner
    assert len(final["vars"]) == rest and partner not in final["vars"]
    page = (out / "index.html").read_text(encoding="utf-8")
    text = re.sub(r"<[^>]+>", "", page.split('id="bisect"', 1)[1])
    assert "这一对开关有相互作用" in text and f"去掉之后其余 {rest} 个开关：正确性通过" in text
    assert "要逐个对照单项条目" not in page


def test_a_row_whose_default_fails_says_so(tmp_path):
    fake = planted(tmp_path, f'[[effect]]\nexperiment = "*{GGUF_ROW}*"\nmatch = {{ CARD_SIDE = "A" }}\nfail = "run"\n')
    out = tmp_path / "o"
    assert quick(out, "--ids", GGUF_ROW, "--fake-profile", str(fake)) == 0
    res = results(out)
    assert next(x for x in res["bisections"] if x["row"] == GGUF_ROW)["kind"] == "baseline"
    page = (out / "index.html").read_text(encoding="utf-8")
    text = re.sub(r"<[^>]+>", " ", page)
    assert "正确性未通过" not in text
    switches = len(P.parse(PROFILES / "serve-gguf.env"))
    assert re.search(rf"{GGUF_ROW}\s+{switches} 个开关 · 默认设置失败", text)  # the row's own block
    assert "默认设置自己失败" in re.sub(r"<[^>]+>", "", re.search(r"<h1>(.*?)</h1>", page, re.S).group(1))
    assert any(n["reason"].startswith("默认设置失败") for n in res["not_measured"])


def test_three_switches_that_fail_only_together_are_named_as_a_group(tmp_path):
    rows, draft = "SUROGATE_FORK_GGML_DECODE_ROWS", "SUROGATE_FORK_SERVE_LOOKUP_DRAFT"
    fake = planted(
        tmp_path,
        f'[[effect]]\nexperiment = "*{GGUF_ROW}*"\n'
        f'match = {{ {COLUMNS} = "1", {rows} = "4", {draft} = "1" }}\ndiffers = true\n',
    )
    out = tmp_path / "o"
    assert quick(out, "--ids", GGUF_ROW, "--fake-profile", str(fake)) == 0
    b = next(x for x in results(out)["bisections"] if x["row"] == GGUF_ROW)
    assert b["state"] == "done" and not b["pairs"] and len(b["unexplained"]) == 1
    assert {COLUMNS, rows, draft} <= set(b["involved"][0]) and b["dropped"] == [draft]
    assert b["final"]["correct"]["gate"] and draft not in b["final"]["vars"]
    text = re.sub(r"<[^>]+>", "", (out / "index.html").read_text(encoding="utf-8"))
    assert "相互作用涉及两个以上的开关" in text


@pytest.mark.parametrize(
    "fault", ['fail = "start"\nmessage = "fake transient: address already in use"', "differs = true"]
)
def test_a_row_failure_that_does_not_happen_again_names_no_interaction(tmp_path, fault):
    """One failed start or one flipped output of the row's B capture: both halves pass, the whole set captured once
    more passes too. No interaction is named, no switch is dropped, and the row gets its speed series."""
    row = "ALL-gguf-9b-mtp1"
    fake = planted(tmp_path, f'[[effect]]\nmatch = {{ CARD_RUN_KEY = "capture:{row}:B" }}\n{fault}\n')
    out = tmp_path / "o"
    assert quick(out, "--ids", row, "--fake-profile", str(fake)) == 0
    b = next(x for x in results(out)["bisections"] if x["row"] == row)
    assert b["kind"] == "correctness" and b["state"] == "done"
    assert not b["culprits"] and not b["pairs"] and not b["unexplained"] and not b["dropped"]
    assert len(b["not_reproduced"]) == 1 and [s["role"] for s in b["steps"]] == ["half", "half", "repeat"]
    final = b["final"]
    assert final["state"] == "done" and final["correct"]["gate"] and final["metric"] is not None
    assert len(final["vars"]) == len(P.parse(PROFILES / "serve-gguf.env"))
    page = (out / "index.html").read_text(encoding="utf-8")
    text = re.sub(r"<[^>]+>", "", page)
    assert "相互作用涉及两个以上的开关" not in text
    # The final step measured all switches: it is the row's result. The row is not reported as failing correctness
    # nor as unmeasured, after one failed start (a failure that did not recur). One flipped output is "B unstable"
    # (not noise): B is not shown identical, so the row does not pass, gets no speed and is not counted as better;
    # the final step's speed is information in the bisection only, and is not offered as the best set.
    res = results(out)
    x = next(x for x in res["experiments"] if x["id"] == row)
    flip = fault == "differs = true"
    assert x["correctness"]["status"] == ("unstable" if flip else "pass_rerun")
    assert x["correctness"]["gate"] == (not flip)
    head = re.sub(r"<[^>]+>", "", re.search(r"<h1>(.*?)</h1>", page, re.S).group(1))
    assert ("B 侧不稳定" in head) == flip, head
    if flip:
        assert x["speed"] is None and any(n["id"] == row for n in res["not_measured"]), res["not_measured"]
        assert b["best"] is None and b["unstable"] == b["not_reproduced"]
        assert "没有一行测完" in head and "1 行测完" not in text, head
        assert "不是噪声" in text and "速度只作参考" in text and "可能与开关无关" not in text
        figures = re.sub(r"<[^>]+>", " ", page.split('id="bisect"', 1)[0])  # the cards and the row lists
        assert not re.search(r"\+\d+(\.\d+)?%\s*更快", figures), figures
    else:
        assert x["speed"]["metrics"][x["primary"]]["verdict"] == final["metric"]["verdict"]
        assert all(n["id"] != row for n in res["not_measured"]), res["not_measured"]
        assert "正确性未通过" not in head and "没有一行测完" not in head, head
        assert "1 行测完" in text and "1 行正确性未通过" not in text
        assert not b["unstable"] and "失败没有重现" in text


def slow_t89(tmp_path: Path, key: str) -> Path:
    """The profile's base numbers, T89 slowing the GGUF rows by 5 %, and one transient failed B start on `key`."""
    fake = tmp_path / "fake.toml"  # the profile's base numbers without its planted effects
    fake.write_text(
        (CARD / "fake/profile.toml").read_text(encoding="utf-8").split("\n[[effect]]", 1)[0]
        + '\n[[effect]]\nmatch = { SUROGATE_FORK_SERVE_DECODE_PDL = "1" }\nscale = { decode_tok_s = 0.95 }\n'
        f'[[effect]]\nmatch = {{ CARD_RUN_KEY = "{key}" }}\nonce = true\nfail = "start"\nmessage = "fake transient"\n',
        encoding="utf-8",
    )
    return fake


@pytest.mark.parametrize(
    "leaf",
    [
        "bisect-ALL-gguf-9b-mtp1-28dba9ce",  # the T82-only leaf (node_id hashes the switch names), not slow
        "bisect-ALL-gguf-9b-mtp1-2149ebfa",  # the T89-only leaf: the slow one
        "bisect-ALL-gguf-9b-mtp1-7a3996a9",  # the four-switch half that holds T89
    ],
)
def test_one_failed_speed_run_of_a_node_names_no_culprit_and_hides_none(tmp_path, leaf):
    """T89 really slows the row; one node fails one B start (transient: it passes on the retry and when run again).
    The failed run is run again in its place and the node's series is completed: T89 is named for being slower, the
    failing node is neither named nor cleared without a measurement."""
    row = "ALL-gguf-9b-mtp1"
    key = f"speed:{leaf}:1:B"
    out = tmp_path / "o"
    assert quick(out, "--ids", row, "--fake-profile", str(slow_t89(tmp_path, key))) == 0
    b = next(x for x in results(out)["bisections"] if x["row"] == row)
    assert b["kind"] == "speed" and b["state"] == "done"
    assert b["culprits"] == ["SUROGATE_FORK_SERVE_DECODE_PDL"], b
    assert b["culprit_reasons"] == {"SUROGATE_FORK_SERVE_DECODE_PDL": "worse"} and not b["unexplained"], b
    node = next(s for s in b["steps"] if s["id"] == leaf)
    assert node["not_reproduced"] == "speed" and node["failed_runs"] == 0 and node["runs"] >= 4, node
    steps = json.loads((out / "state.json").read_text(encoding="utf-8"))["steps"]
    assert steps[key]["ok"] and steps[key]["redone"] and steps[f"retry:{leaf}:1:B"]["ok"]
    text = re.sub(r"<[^>]+>", "", (out / "index.html").read_text(encoding="utf-8"))
    assert "这一组的速度照常测完" in text and "没有测完" not in text


def test_a_lasting_decline_of_a_switch_in_a_row_of_three_names_it(tmp_path):
    """T113 prints its decline line on every run of ALL-lora-fp8-8b. The nodes that hold T113 check the row's T113
    lines (text_lines), so the decline recurs in the bisection and T113 is named for it, never "did not recur"."""
    row = "ALL-lora-fp8-8b"
    fake = planted(
        tmp_path,
        '[[effect]]\nmatch = { SUROGATE_FORK_FROZEN_BASE_STORAGE = "quantized_resident" }\n'
        'message = "[fork frozen base] model.layers.3.mlp.down_proj.weight: an image was not built, the BF16 copy stays"\n',
    )
    out = tmp_path / "o"
    assert quick(out, "--ids", row, "--fake-profile", str(fake)) == 0
    b = next(x for x in results(out)["bisections"] if x["row"] == row)
    storage = "SUROGATE_FORK_FROZEN_BASE_STORAGE"
    assert b["kind"] == "correctness" and b["state"] == "done"
    assert b["culprits"] == [storage] and b["culprit_reasons"] == {storage: "effect"}, b
    assert not b["not_reproduced"] and storage not in b["final"]["vars"]
    page = (out / "index.html").read_text(encoding="utf-8")
    text = re.sub(r"<[^>]+>", "", page.split('id="bisect"', 1)[1])
    assert "打开时 B 侧日志显示没有生效的是 T113" in text and "失败没有重现" not in text


def test_the_lines_of_a_row_go_to_the_nodes_that_hold_their_switch():
    from surogate_card import bisection as B

    cat = C.load(CARD / "experiments.toml")
    row = next(e for e in cat.experiments if e.id == "ALL-lora-fp8-8b")
    t113 = [v for v in row.profile_vars if v.topic == "T113"]
    rest = [v for v in row.profile_vars if v.topic != "T113"]
    assert len(t113) == 1 and rest
    n = B.node(row, t113, cat)
    assert n.b_expect == row.b_expect and n.b_reject == row.b_reject  # T113-fp8-8b has the same lines
    n = B.node(row, rest, cat)
    assert not n.b_expect and not n.b_reject and not n.b_effect
    one = next(e for e in cat.experiments if e.id == "ALL-qwen35-packed")
    n = B.node(one, list(one.profile_vars), cat)
    assert n.b_expect == one.b_expect and n.b_reject == one.b_reject


@pytest.mark.parametrize(
    "fault",
    [
        'fail = "run"\nmessage = "fake transient: CUDA driver busy"',  # one failed run
        "differs = true",  # one flipped output
    ],
)
def test_one_failed_capture_of_a_one_switch_row_does_not_name_its_switch(tmp_path, fault):
    """ALL-qwen35-packed has one switch: a failed B capture is captured once more before T102 is named. It passes:
    T102 is not named, the row is measured (the final step), and a flipped output says B is unstable."""
    row = "ALL-qwen35-packed"
    fake = planted(tmp_path, f'[[effect]]\nmatch = {{ CARD_RUN_KEY = "capture:{row}:B" }}\n{fault}\n')
    out = tmp_path / "o"
    assert quick(out, "--ids", row, "--fake-profile", str(fake)) == 0
    res = results(out)
    b = next(x for x in res["bisections"] if x["row"] == row)
    assert b["kind"] == "correctness" and b["state"] == "done" and not b["culprits"], b
    assert b["not_reproduced"] == [["SUROGATE_GDN_VARLEN"]] and [s["role"] for s in b["steps"]] == ["repeat"]
    flip = fault == "differs = true"
    assert bool(b["unstable"]) == flip
    assert b["final"]["state"] == "done" and b["final"]["metric"] is not None
    x = next(x for x in res["experiments"] if x["id"] == row)
    assert x["correctness"]["gate"] == (not flip)  # a flipped output: B is not shown identical, the row not passed
    assert any(n["id"] == row for n in res["not_measured"]) == flip
    text = re.sub(r"<[^>]+>", "", (out / "index.html").read_text(encoding="utf-8"))
    assert "单独打开时运行失败的是" not in text and "这一行的开关都被判为原因" not in text


@pytest.mark.parametrize("once", [True, False])
def test_one_failed_speed_run_of_a_one_switch_row_continues_its_series(tmp_path, once):
    """One B speed run of ALL-qwen35-packed fails. It is retried; when that passes, the failed run is run again in its
    place and the row's series continues (the row is measured, nothing named); when it fails again there, T102 is."""
    row = "ALL-qwen35-packed"
    key = f"speed:{row}:1:B"
    fake = planted(
        tmp_path,
        f'[[effect]]\nmatch = {{ CARD_RUN_KEY = "{key}" }}\n'
        + ("once = true\n" if once else "")
        + 'fail = "run"\nmessage = "fake transient: address already in use"\n',
    )
    out = tmp_path / "o"
    assert quick(out, "--ids", row, "--fake-profile", str(fake)) == 0
    res = results(out)
    b = next(x for x in res["bisections"] if x["row"] == row)
    steps = json.loads((out / "state.json").read_text(encoding="utf-8"))["steps"]
    assert steps[f"retry:{row}:1:B"]["ok"] and steps[key]["redone"]
    x = next(x for x in res["experiments"] if x["id"] == row)
    if once:
        assert steps[key]["ok"] and x["speed"]["failed_runs"] == 0 and x["speed"]["runs"] >= 4
        assert not b["culprits"] and all(n["id"] != row for n in res["not_measured"])
    else:
        assert not steps[key]["ok"] and b["culprits"] == ["SUROGATE_GDN_VARLEN"]
        assert b["culprit_reasons"] == {"SUROGATE_GDN_VARLEN": "crash"}


@pytest.mark.parametrize(
    "row,node",
    [
        ("ALL-gguf-9b-mtp1", "bisect-ALL-gguf-9b-mtp1-28dba9ce"),  # the T82-only leaf, not slow (T89 is)
        ("ALL-qwen35-packed", "ALL-qwen35-packed"),  # a row of one switch: its own series
    ],
)
def test_two_different_one_off_speed_failures_in_one_series_are_each_retried(tmp_path, row, node):
    """Two different B speed runs of one series fail once each (a transient start failure; both pass when run again).
    Each failed run gets its own retry and is run again in its place: the series is completed, no switch is named
    for a crash, and the page counts the two failures."""
    keys = [f"speed:{node}:1:B", f"speed:{node}:2:B"]
    second = f'[[effect]]\nmatch = {{ CARD_RUN_KEY = "{keys[1]}" }}\nonce = true\nfail = "start"\nmessage = "fake transient"\n'
    if row == node:  # the profile as it is (its T102 lines), two transient failures
        second = second.replace('"start"', '"run"')  # a training row starts no server
        fake = planted(tmp_path, second.replace(keys[1], keys[0]) + second)
    else:
        fake = slow_t89(tmp_path, keys[0])
        fake.write_text(fake.read_text(encoding="utf-8") + second, encoding="utf-8")
    out = tmp_path / "o"
    assert quick(out, "--ids", row, "--fake-profile", str(fake)) == 0
    res = results(out)
    steps = json.loads((out / "state.json").read_text(encoding="utf-8"))["steps"]
    for k in keys:
        assert steps[k]["ok"] and steps[k]["redone"], (k, steps[k])
        assert steps["retry:" + k.split(":", 1)[1]]["ok"]
    b = next(x for x in res["bisections"] if x["row"] == row)
    assert "crash" not in b["culprit_reasons"].values(), b
    x = next(x for x in res["experiments"] if x["id"] == row)
    if row == node:
        assert not b["culprits"] and x["speed"]["failed_runs"] == 0 and x["speed"]["runs"] >= 4
        assert all(n["id"] != row for n in res["not_measured"]), res["not_measured"]
        # the row's own failed runs are not hidden by "failed 0 times"
        assert x["speed"]["recovered"] == 2, x["speed"]
        text = re.sub(r"<[^>]+>", "", (out / "index.html").read_text(encoding="utf-8"))
        assert "B 侧有 2 次运行失败，各自再跑通过，原位重跑" in text
    else:
        assert b["state"] == "done" and b["culprits"] == ["SUROGATE_FORK_SERVE_DECODE_PDL"], b
        leaf = next(s for s in b["steps"] if s["id"] == node)
        assert not leaf["bad"] and leaf["failed_runs"] == 0 and leaf["recovered"] == 2, leaf
        assert "SUROGATE_FORK_GGML_DECODE_ROWS" in b["final"]["vars"]
        text = re.sub(r"<[^>]+>", "", (out / "index.html").read_text(encoding="utf-8"))
        assert "2 次不同的运行" in text and "单独打开时运行失败的是" not in text


def test_a_failure_of_the_final_capture_is_the_second_failure_of_the_set(tmp_path):
    """ALL-qwen35-packed: the row's B capture fails once, the repeat of the set passes, and the final step's own capture
    fails as well. The final step does not reuse the repeat's passing record: the set failed two times of three, so
    the row is not cleared and its one switch is named for it."""
    row = "ALL-qwen35-packed"
    nid = "bisect-ALL-qwen35-packed-66a75719"  # the node of all switches (node_id hashes the switch names)
    fake = planted(
        tmp_path,
        f'[[effect]]\nmatch = {{ CARD_RUN_KEY = "capture:{row}:B" }}\nonce = true\nfail = "run"\n'
        'message = "fake transient: address already in use"\n'
        f'[[effect]]\nmatch = {{ CARD_RUN_KEY = "capture:{nid}:B" }}\nfail = "run"\nmessage = "fake: in use again"\n',
    )
    out = tmp_path / "o"
    assert quick(out, "--ids", row, "--fake-profile", str(fake)) == 0
    res = results(out)
    steps = json.loads((out / "state.json").read_text(encoding="utf-8"))["steps"]
    assert steps[f"capture:{nid}:B:repeat"]["ok"] and not steps[f"capture:{nid}:B"]["ok"]
    b = next(x for x in res["bisections"] if x["row"] == row)
    assert b["state"] == "done" and not b["final"]["correct"]["gate"], b["final"]
    assert not b["not_reproduced"] and b["recurred"] == [["SUROGATE_GDN_VARLEN"]] and b["best"] is None
    assert b["culprits"] == ["SUROGATE_GDN_VARLEN"] and b["culprit_reasons"] == {"SUROGATE_GDN_VARLEN": "crash"}
    x = next(x for x in res["experiments"] if x["id"] == row)
    assert not x["correctness"]["gate"] and x["correctness"]["status"] == "fail" and x["speed"] is None
    assert any(n["id"] == row for n in res["not_measured"])
    text = re.sub(r"<[^>]+>", "", (out / "index.html").read_text(encoding="utf-8").split('id="bisect"', 1)[1])
    text = text.split(f"{row}：二分", 1)[1].split("步骤打开的开关", 1)[0]  # the row's bisection, not the rules
    assert "失败没有重现" not in text and "再测通过" not in text and "失败重现了" not in text  # named once, above
    assert "单独打开时运行失败的是 T102" in text


def test_a_final_speed_run_that_fails_twice_is_a_recurrence_of_a_one_off_run_failure(tmp_path):
    """ALL-qwen35-packed: the row's B capture fails once, the repeat and the final step's own capture pass, but a B
    speed run of the final step fails and so does its retry. B with the switch failed twice more: the run failure
    recurred, the row is not cleared as pass_rerun, no speed is claimed and nothing says the failure did not recur."""
    row = "ALL-qwen35-packed"
    nid = "bisect-ALL-qwen35-packed-66a75719"  # the node of all switches
    fake = planted(
        tmp_path,
        f'[[effect]]\nmatch = {{ CARD_RUN_KEY = "capture:{row}:B" }}\nonce = true\nfail = "run"\n'
        'message = "fake transient: address already in use"\n'
        f'[[effect]]\nmatch = {{ CARD_RUN_KEY = "speed:{nid}:1:B" }}\nfail = "run"\nmessage = "fake crash: final"\n'
        f'[[effect]]\nmatch = {{ CARD_RUN_KEY = "retry:{nid}:1:B" }}\nfail = "run"\nmessage = "fake crash: retry"\n',
    )
    out = tmp_path / "o"
    assert quick(out, "--ids", f"{row},ALL-gguf-9b-mtp1", "--fake-profile", str(fake)) == 0
    res = results(out)
    b = next(x for x in res["bisections"] if x["row"] == row)
    assert b["state"] == "done" and b["final"]["correct"]["gate"] and b["final"]["reason"] == "crash", b["final"]
    assert not b["not_reproduced"] and b["recurred"] == [["SUROGATE_GDN_VARLEN"]] and b["best"] is None, b
    assert b["culprit_reasons"] == {"SUROGATE_GDN_VARLEN": "crash"}, b
    x = next(x for x in res["experiments"] if x["id"] == row)
    assert not x["correctness"]["gate"] and x["correctness"]["status"] != "pass_rerun", x["correctness"]
    assert x["speed"] is None
    page = re.sub(r"<[^>]+>", "", (out / "index.html").read_text(encoding="utf-8"))
    assert "速度来自二分里全部开关的复测" not in page and "B 侧失败一次、再测通过" not in page
    text = re.sub(r"<[^>]+>", "", (out / "index.html").read_text(encoding="utf-8").split('id="bisect"', 1)[1])
    text = text.split(f"{row}：二分", 1)[1].split("步骤打开的开关", 1)[0]
    assert "失败没有重现" not in text and "再测通过" not in text, text
    assert "单独打开时运行失败的是 T102" in text and "没有测到速度" in text, text


@pytest.mark.parametrize("row", ["ALL-qwen35-packed", "ALL-gguf-9b-mtp1"])
def test_a_slower_final_step_is_no_second_failure_of_a_one_off_capture_failure(tmp_path, row):
    """The row's B capture fails once (a transient start), the repeat and the final step's own capture pass, and a
    switch is really slower (T102 by 15 %, T89 by 5 %). The final step is bad only on speed: that is no recurrence
    of the correctness failure. The row is measured (pass_rerun) and its speed is worse; nothing says it failed."""
    if row == "ALL-qwen35-packed":
        fake = planted(
            tmp_path,
            f'[[effect]]\nmatch = {{ CARD_RUN_KEY = "capture:{row}:B" }}\nonce = true\nfail = "run"\n'
            'message = "fake transient: address already in use"\n'
            '[[effect]]\nmatch = { SUROGATE_GDN_VARLEN = "1" }\nscale = { tok_s = 0.85 }\n',
        )
        ids = f"{row},ALL-gguf-9b-mtp1"  # two rows: the final step is tested at a level above 0
    else:
        fake = slow_t89(tmp_path, f"capture:{row}:B")
        ids = row
    out = tmp_path / "o"
    assert quick(out, "--ids", ids, "--fake-profile", str(fake)) == 0
    res = results(out)
    b = next(x for x in res["bisections"] if x["row"] == row)
    assert b["kind"] == "correctness" and b["state"] == "done", b
    assert b["final"]["correct"]["gate"] and b["final"]["bad"] and b["final"]["reason"] == "worse", b["final"]
    assert not b["recurred"] and b["not_reproduced"] and not b["unstable"] and not b["culprits"], b
    x = next(x for x in res["experiments"] if x["id"] == row)
    assert x["correctness"]["gate"] and x["correctness"]["status"] == "pass_rerun", x["correctness"]
    assert x["speed"]["metrics"][x["primary"]]["verdict"] == "worse"
    assert all(n["id"] != row for n in res["not_measured"]), res["not_measured"]
    text = re.sub(r"<[^>]+>", "", (out / "index.html").read_text(encoding="utf-8"))
    assert not re.search("行正确性未通过(?!或)", text)  # the headline's count of correctness failures
    text = text.split("二分", 1)[1].split(f"{row}：二分", 1)[1].split("步骤打开的开关", 1)[0]  # the row's bisection
    assert "失败重现" not in text and "不通过" not in text, text


def test_greedy_captures_of_the_column_pool_rows_cannot_differ_by_batch_order():
    """T67's column pool queues the requests that need a column when more are in flight than it has columns, so B's
    batches differ from A's; without --batch-invariant the batch composition alone changes low logit bits. Such a
    greedy capture must send one request at a time (or run batch-invariant), or a flip names T67 a culprit."""
    cat = C.load(CARD / "experiments.toml")
    seen = []
    for e in cat.experiments:
        w = cat.workloads.get(e.workload) or {}
        if e.cls != "identical" or not any("{greedy_conc}" in c for cmd in w.get("capture", []) for c in cmd):
            continue
        env = {**e.b.env, **{v.name: v.value for v in e.profile_vars}}
        if "SUROGATE_FORK_SERVE_SAMPLING_ROW_POOL" not in env:
            continue
        seen.append(e.id)
        args = " ".join(e.a.args + e.b.args + [str(x) for x in e.raw.get("args", [])])
        assert C.merged_vars(cat, e).get("greedy_conc") == "1" or "--batch-invariant" in args, e.id
    assert {"ALL-kv-q8b-w8", "T67-q8b-w8", "T67-s27b-nvfp4"} <= set(seen), seen


def test_every_grpo_run_gets_its_own_output_dir_and_discards_it(tmp_path):
    """The owner's three GRPO configs are copied per run: train output_dir in the run directory, orch output_dir its
    run_default, no resume. Reused as given, every run after the first fails on (or resumes from) the same
    output_dir; the fake refuses that as surogate/grpo/native_checkpoint.py does."""
    out = tmp_path / "g"
    code = cli.main(["--root", str(ROOT), "run", "--dry-run", "--out", str(out), "--gpu", "", "--ids", "T94-06b"])
    assert code == 0
    steps = json.loads((out / "state.json").read_text(encoding="utf-8"))["steps"]
    runs = {k: r for k, r in steps.items() if r.get("purpose") in SS.RUN_PURPOSES}
    assert len(runs) >= 6 and all(r.get("ok") for r in runs.values()), {k: r.get("error") for k, r in runs.items()}
    for r in runs.values():
        work = out / r["dir"]
        train = (work / "train.yaml").read_text(encoding="utf-8")
        assert f'output_dir: "{work / "out"}"' in train and "resume_from_checkpoint: false" in train
        assert f'output_dir: "{work / "out" / "run_default"}"' in (work / "orch.yaml").read_text(encoding="utf-8")
        assert not (work / "out").exists() and r["discarded"] == ["out"]


def test_the_full_parameter_export_of_a_training_run_is_deleted(tmp_path):
    """trainer.py exports the whole model after every run (Qwen3-8B full-parameter: about 16 GB into runs/<step>/out);
    ALL-cpu-8b runs it 15 to 27 times a night. The runs keep their logs, the export is deleted once read."""
    out = tmp_path / "c"
    assert quick(out, "--ids", "ALL-cpu-8b", "--max-new-steps", "3") == 3
    dirs = [d for d in (out / "runs").iterdir() if (d / "train-log.json").exists()]
    assert dirs and all(not (d / "out").exists() for d in dirs)
    assert all(json.loads((d / "run.json").read_text(encoding="utf-8")).get("discarded") == ["out"] for d in dirs)


def test_a_faster_row_names_the_metrics_measured_worse(tmp_path):
    """Decode +8 % with the memory peak +10 % and TTFT +30 %: the row is better on its primary metric, and the
    headline and the row block say what got worse; without a memory row the memory figure does not say unmeasured."""
    row = "ALL-gguf-9b-mtp1"
    fake = tmp_path / "fake.toml"
    fake.write_text(
        (CARD / "fake/profile.toml").read_text(encoding="utf-8").split("\n[[effect]]", 1)[0]
        + '\n[[effect]]\nmatch = { SUROGATE_SERVE_GGML_DECODE_COLUMNS = "1" }\n'
        "scale = { decode_tok_s = 1.08, peak_mib = 1.10, ttft_p50_ms = 1.3 }\n",
        encoding="utf-8",
    )
    out = tmp_path / "o"
    assert quick(out, "--ids", row, "--fake-profile", str(fake)) == 0
    from surogate_card.results_page import view as V

    res = results(out)
    ao = V.all_on(res)
    r = next(x for x in ao["rows"] if x["id"] == row)
    assert r["state"] == "better" and any("更费" in w for w in r["worse_other"]), r["worse_other"]
    assert "但" in V.all_on_headline(res, ao)
    mem = next(f for f in V.all_on_figures(res, ao) if f["family"] == "memory")
    assert mem["what"] != "这次没有测" and "显存测出更差" in mem["what"], mem
    text = re.sub(r"<[^>]+>", "", (out / "index.html").read_text(encoding="utf-8"))
    assert re.search(r"个开关 · 更好，但[^。]*更费", text)


def test_the_fake_prints_the_recompute_decision_only_for_a_config_that_asks_for_it(tmp_path):
    """T93-4b's b_expect must be able to fail in the dry run: the decision line follows the copied YAML's recompute
    key, not the side the run is on."""
    from surogate_card import catalog as Cm

    cat = Cm.load(CARD / "experiments.toml")
    e = cat.experiment("T93-4b")
    noop = tmp_path / "experiments.toml"
    noop.write_text(
        (CARD / "experiments.toml")
        .read_text(encoding="utf-8")
        .replace(
            'b = { set = { recompute = "auto" } }\nb_expect = [\'\\[recompute: auto\\]',
            'b = { set = { recompute = "true" } }\nb_expect = [\'\\[recompute: auto\\]',
            1,
        ),
        encoding="utf-8",
    )
    (tmp_path / "profiles").symlink_to(CARD / "profiles")
    assert Cm.load(noop).experiment("T93-4b").b.set == {"recompute": "true"} and e.b.set == {"recompute": "auto"}
    out = tmp_path / "o"
    args = [
        "--root",
        str(ROOT),
        "--catalog",
        str(noop),
        "run",
        "--dry-run",
        "--out",
        str(out),
        "--gpu",
        "",
        "--ids",
        "T93-4b",
    ]
    assert cli.main(args) == 0
    c = next(x for x in results(out)["experiments"] if x["id"] == "T93-4b")["correctness"]
    assert c["status"] == "fail" and "recompute" in c["why"], c


@pytest.mark.parametrize(
    "row,single",
    [("ALL-qwen35-packed", "T102-0.8b"), ("ALL-lora-long-0.6b", "T117-long"), ("ALL-lora-fp8-8b", "T113-fp8-8b")],
)
def test_an_all_on_row_holds_the_decline_checks_of_its_single_rows(row, single):
    cat = C.load(CARD / "experiments.toml")
    a, s = cat.experiment(row), cat.experiment(single)
    assert set(s.b_reject) <= set(a.b_reject) and set(s.b_expect) <= set(a.b_expect), (a.b_reject, a.b_expect)


def test_a_declined_switch_fails_its_all_on_row_instead_of_reading_as_noise(tmp_path):
    """GDN varlen declines and the per-document loops run with the same bits: the quick row must not pass the
    identical gate and then call the switch's gain 'in the noise'."""
    row = "ALL-qwen35-packed"
    fake = planted(
        tmp_path,
        '[[effect]]\nmatch = { SUROGATE_GDN_VARLEN = "1" }\n'
        'message = "[gdn varlen] rows exceed the plan; this call and others like it run upstream\'s per-document loops"\n',
    )
    out = tmp_path / "o"
    assert quick(out, "--ids", row, "--fake-profile", str(fake)) == 0
    c = next(x for x in results(out)["experiments"] if x["id"] == row)["correctness"]
    assert c["status"] == "fail" and "per-document" in c["why"], c


def test_the_greedy_check_has_a_prompt_of_several_attention_tiles():
    """T129 reorders the 64-row query tiles of a prompt; prompts that fit in one tile run A's grid order exactly."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("sgd", ROOT / "fork/patches/bench/serve_greedy_diff.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert max(len(p.split()) for p in mod.PROMPTS) >= 300  # well above 64 tokens with any tokenizer
    assert len(mod.PROMPTS[-1]) < 4000  # fits max_len 2048 with the 128 output tokens


def test_t126_backlog_row_cannot_pass_with_a_rule_that_does_nothing():
    """B equal to A must not meet T126-32x2048's expectation: one of its expect rules needs a tested verdict."""
    from surogate_card import stats as S

    e = C.load(CARD / "experiments.toml").experiment("T126-32x2048")
    same = {"verdict": "undecided", "better": "lower"}
    held = [S.apply_rule(r, {"median": 100.0}, {"median": 100.0}, same, "lower") for r in e.expect]
    assert False in held, e.expect
    assert "一直在阈值之上" not in e.pass_text


def test_rows_under_kv_capacity_auto_do_not_judge_by_a_falling_runtime_reservation():
    """Under --kv-capacity auto runtime= holds the KV pages: savings become KV tokens and runtime= barely moves."""
    cat = C.load(CARD / "experiments.toml")
    for e in cat.experiments:
        if e.workload != "serve-board" or C.merged_vars(cat, e).get("kv") != "auto":
            continue
        if "--kv-capacity" in " ".join(str(x) for x in e.raw.get("args", []) + e.a.args + e.b.args):
            continue
        for text in (e.pass_text, e.refute_text):
            assert "runtime= 下降" not in text and "runtime= 不变：" not in text, e.id


@pytest.mark.parametrize(
    "args,what",
    [(["--max-priority", "2"], "`--max-priority 2` 约"), (["--max-priority", "999"], "（`--max-priority 999`）约")],
)
def test_card_md_states_the_catalog_totals_the_list_command_prints(tmp_path, monkeypatch, capsys, args, what):
    """card.md's run-time totals must follow the catalog (every prerequisite taken as met, as card.md says)."""
    orig = SS.Session.prerequisites

    def met(self, e):
        p = orig(self, e)
        return p if p.get("ok") or p.get("status") == "manual" else {"ok": True}

    monkeypatch.setattr(SS.Session, "prerequisites", met)
    assert cli.main(["--root", str(ROOT), "list", "--out", str(tmp_path), "--gpu", "", *args]) == 0
    total = float(re.search(r"可运行的实验合计约 ([\d.]+) 小时", capsys.readouterr().out).group(1))
    doc = (ROOT / "fork/docs/card.md").read_text(encoding="utf-8")
    assert f"{what} {round(total)} 小时" in doc, (what, total)
