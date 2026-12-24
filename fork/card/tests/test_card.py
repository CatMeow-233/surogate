"""Tests of fork/dev card: the catalog, the statistics, and end-to-end dry runs with the fake executables.

The dry runs use tests/data/mini.toml (one experiment per path the harness can take) and
tests/data/fake.toml (synthetic numbers). They check the order of the phases, resume after an
interruption (simulated and real Ctrl-C), failures that are recorded and skipped, missing inputs and
builds, the noise rule, the combined run, best.env and the synthetic banner of the page.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

CARD = Path(__file__).resolve().parents[1]
ROOT = CARD.parents[1]
sys.path.insert(0, str(CARD / "src"))

from surogate_card import __main__ as cli  # noqa: E402
from surogate_card import catalog as C  # noqa: E402
from surogate_card import readers as RD  # noqa: E402
from surogate_card import stats as S  # noqa: E402

MINI = CARD / "tests" / "data" / "mini.toml"
FAKE = CARD / "tests" / "data" / "fake.toml"


def run_cli(out: Path, *extra: str, catalog: Path = MINI, fake: Path = FAKE) -> int:
    return cli.main(
        [
            "--root",
            str(ROOT),
            "--catalog",
            str(catalog),
            "run",
            "--dry-run",
            "--fake-profile",
            str(fake),
            "--out",
            str(out),
            "--gpu",
            "",
            *extra,
        ]
    )


def results(out: Path) -> dict:
    return json.loads((out / "results.json").read_text(encoding="utf-8"))


def exp(res: dict, eid: str) -> dict:
    return next(e for e in res["experiments"] if e["id"] == eid)


# -- statistics ---------------------------------------------------------------------------------


def test_abba_interleaves_and_balances():
    assert S.abba(3) == ["A", "B", "B", "A", "A", "B"]
    assert S.abba(4) == ["A", "B", "B", "A", "A", "B", "B", "A"]


def test_a_difference_inside_the_noise_is_never_a_gain():
    v = S.verdict([100, 101, 99], [100.5, 101.5, 100.2], "higher", 0.01)
    assert v["verdict"] == "undecided" and "噪声" in v["why"]
    # Separated samples but a difference inside the floor: still not a gain.
    v = S.verdict([100, 100.1, 100.05], [100.5, 100.6, 100.55], "higher", 0.01)
    assert v["verdict"] == "undecided" and v["why"].startswith("差异")


def test_separated_samples_beyond_the_floor_decide():
    assert S.verdict([100, 101, 99], [110, 111, 109], "higher", 0.01)["verdict"] == "better"
    assert S.verdict([100, 101, 99], [110, 111, 109], "lower", 0.01)["verdict"] == "worse"
    # A median gain beyond the floor whose samples overlap stays undecided.
    assert S.verdict([100, 101, 120], [110, 111, 99], "higher", 0.01)["verdict"] == "undecided"


def test_noise_floor_from_an_aa_run():
    nf = S.noise_floor([100, 100.2, 99.9], [102, 102.1, 101.8], 0.005)
    assert nf["floor"] == pytest.approx(abs(100.0 - 102.0) / 101.0, rel=1e-6)
    assert S.noise_floor([1, 1], [1, 1], 0.01)["floor"] == 0.01


def test_rules_on_medians():
    a, b = S.summary([10, 11, 12]), S.summary([20, 21, 22])
    assert S.apply_rule({"metric": "m", "min_ratio": 1.8}, a, b, None) is True
    assert S.apply_rule({"metric": "m", "max_delta": -5}, a, b, None) is False
    assert S.apply_rule({"metric": "m", "verdict": "better"}, a, b, {"verdict": "better"}) is True
    assert S.apply_rule({"metric": "m", "b_min": 1}, None, None, None) is None


# -- catalog --------------------------------------------------------------------------------------


def test_the_repository_catalog_loads_and_covers_the_topics():
    cat = C.load(CARD / "experiments.toml")
    topics = {e.topic for e in cat.experiments}
    perf = (ROOT / "fork/docs/performance.md").read_text(encoding="utf-8")
    table = perf.split("## 找出受限资源")[0]
    for t in sorted(set(re.findall(r"T(\d+)", table)), key=int):
        if int(t) >= 13:
            assert f"T{t}" in topics, f"T{t} is in performance.md but has no card experiment"
    for t in ("T11", "T12", "T28", "T29", "T74", "T75", "P0-1", "P0-2", "P0-3", "P0-4", "P0-5"):
        assert t in topics
    for z in ("Z1", "Z2", "Z3", "Z4", "Z5", "Z6", "Z7", "Z8", "Z9", "Z10", "Z11"):
        assert z in topics, z


# Ledger topics whose switch text names a variable but that have no experiment of their own, and why.
SWITCH_TOPICS_WITHOUT_EXPERIMENT = {
    "T2": "上游自己的选项 SUROGATE_FUSE_LORA_DX 的 fork 修改；performance.md 的“LoRA 融合输入梯度”没有写卡上检查的"
    "负载与判据（只说要与 FP32 参考和非融合路径比较），先写出检查再加条目",
    "T24": "默认开启的缺陷修复；三个 LEGACY 开关只恢复有缺陷的上游 kernel，不是候选；GPU 检查在 errata，"
    "目录表以 T17-T27-fixes（manual）一条列出",
    "T26": "默认开启的缺陷修复，没有 fork 自己的开关（SUROGATE_FP8_MOE_WEIGHT_CACHE 是上游的选项）；"
    "GPU 检查在 errata，目录表以 T17-T27-fixes（manual）一条列出",
}

SWITCH_NAME = re.compile(r"\b(?:SUROGATE|JEV|SINFER)_[A-Z0-9_]+\b")


def ledger_topics() -> list[dict]:
    return tomllib.loads((ROOT / "fork/patches/ledger.toml").read_text(encoding="utf-8"))["topic"]


def test_every_ledger_topic_with_a_switch_has_an_experiment():
    """A topic whose switch field names a variable needs an experiment of that topic, or a listed reason."""
    topics = {e.topic for e in C.load(CARD / "experiments.toml").experiments}
    with_switch = {t["id"] for t in ledger_topics() if SWITCH_NAME.search(t.get("switch", ""))}
    missing = sorted(with_switch - topics - set(SWITCH_TOPICS_WITHOUT_EXPERIMENT), key=lambda t: int(t[1:]))
    assert not missing, f"ledger topics with a switch but no card experiment (add one or an exception): {missing}"
    stale = sorted(t for t in SWITCH_TOPICS_WITHOUT_EXPERIMENT if t in topics or t not in with_switch)
    assert not stale, f"exceptions that no longer apply (the topic has an experiment or no switch): {stale}"
    assert all(reason for reason in SWITCH_TOPICS_WITHOUT_EXPERIMENT.values())


def test_the_rule_counts_a_topic_without_an_experiment(tmp_path):
    """The rule above on a catalog without T39: it must report T39."""
    text = (CARD / "experiments.toml").read_text(encoding="utf-8")
    blocks = text.split("\n[[experiment]]\n")
    kept = [b for b in blocks if not re.search(r'^topic = "T39"$', b, re.MULTILINE)]
    assert len(kept) < len(blocks)
    cut = tmp_path / "experiments.toml"
    cut.write_text("\n[[experiment]]\n".join(kept), encoding="utf-8")
    (tmp_path / "profiles").symlink_to(CARD / "profiles")  # the all-on rows read their switches there
    topics = {e.topic for e in C.load(cut).experiments}
    with_switch = {t["id"] for t in ledger_topics() if SWITCH_NAME.search(t.get("switch", ""))}
    assert "T39" in with_switch - topics - set(SWITCH_TOPICS_WITHOUT_EXPERIMENT)


# Switches that change training results (quality): never exportable, so every experiment that sets one is "different".
QUALITY_SWITCHES = (
    "SUROGATE_FORK_CPU_ADAMW_8BIT",  # T38
    "SUROGATE_FORK_ADAMW8_SR_MASTER",  # T70
    "SUROGATE_FORK_KD_TAIL_BUCKET",  # T71
    "SUROGATE_GRPO_SAMPLE_EXCLUDE",  # T75
)


def test_training_quality_switches_are_of_the_class_different():
    cat = C.load(CARD / "experiments.toml")
    seen = set()
    for e in cat.experiments:
        names = set(e.a.env) | set(e.b.env)
        for q in QUALITY_SWITCHES:
            if q in names:
                seen.add(q)
                assert e.cls == "different", f"{e.id} sets {q} but is of the class {e.cls}"
        if e.topic in ("T38", "T70", "T71", "T75") and e.mode != "manual":
            assert e.cls == "different", f"{e.id} ({e.topic}) is a training-quality row but of the class {e.cls}"
    assert seen == set(QUALITY_SWITCHES)


def test_every_ctest_check_rejects_skipped_and_missing_tests():
    """The fork's ctest entries return 77 (skipped) without a card or a fixture, and ctest exits 0 for skips."""
    cat = C.load(CARD / "experiments.toml")
    n = 0
    for e in cat.experiments:
        for chk in e.checks:
            if "{tool.ctest}" not in chk["cmd"]:
                continue
            n += 1
            rej = re.compile(chk.get("reject") or r"(?!)")
            for out in (
                "No tests were found!!!",
                "  1/2 Test #1: x ....***Skipped   0.01 sec",
                "The following tests did not run:",
            ):
                assert rej.search(out), f"{e.id}: check {chk['name']} accepts {out!r}"
            assert not rej.search("100% tests passed, 0 tests failed out of 4"), f"{e.id}: {chk['name']} rejects a pass"
    assert n


def test_every_ctest_check_expects_what_ctest_prints_for_a_pass():
    """Without -V, ctest shows a test's own output only when it fails: an expect must match ctest's own summary."""
    cat = C.load(CARD / "experiments.toml")
    n = 0
    passing = (
        "Test project /x/csrc/build-serve\n"
        "    Start 1: sinfer_x_test\n"
        "1/1 Test #1: sinfer_x_test ....................   Passed    0.10 sec\n\n"
        "100% tests passed, 0 tests failed out of 1\n"
    )
    for e in cat.experiments:
        for chk in e.checks:
            if "{tool.ctest}" not in chk["cmd"] or "-V" in chk["cmd"] or "--verbose" in chk["cmd"]:
                continue
            expect = chk.get("expect")
            if not expect:  # the exit code alone decides
                continue
            n += 1
            assert re.search(expect, passing, re.MULTILINE), f"{e.id}: check {chk['name']} expects {expect!r}"
    assert n


# What `ctest --output-on-failure` prints when every selected test passes: the tests' own stdout is not shown.
CTEST_PASS_TRANSCRIPT = """\
Internal ctest changing into directory: /x/csrc/build-serve
Test project /x/csrc/build-serve
    Start 1: sinfer_sampler_sort_tile_test
1/1 Test #1: sinfer_sampler_sort_tile_test ....   Passed    2.31 sec

100% tests passed, 0 tests failed out of 1

Total Test time (real) =   2.32 sec
"""


def test_every_ctest_check_expects_what_a_passing_ctest_prints():
    """execute.py fails a check whose `expect` is not in its output; without -V ctest hides a passing test's stdout."""
    cat = C.load(CARD / "experiments.toml")
    n = 0
    for e in cat.experiments:
        for chk in e.checks:
            if "{tool.ctest}" not in chk["cmd"] or not chk.get("expect"):
                continue
            if {"-V", "--verbose", "-VV", "--extra-verbose"} & set(chk["cmd"]):
                continue
            n += 1
            assert re.search(chk["expect"], CTEST_PASS_TRANSCRIPT, re.MULTILINE), (
                f"{e.id}: check {chk['name']} expects /{chk['expect']}/, which a passing ctest does not print"
            )
    assert n


def _raw_catalog() -> dict:
    return tomllib.loads((CARD / "experiments.toml").read_text(encoding="utf-8"))


def _sampled_runs(raw: dict):
    """Each serve-sampled experiment with its effective vars (workload defaults, then the experiment's) and args."""
    base = raw["workload"]["serve-sampled"]["vars"]
    for e in raw["experiment"]:
        if e.get("workload") == "serve-sampled":
            yield e, {**base, **e.get("vars", {})}, list(e.get("args", []))


def test_a_concurrent_sampled_diff_runs_batch_invariant():
    """serve_sampled_diff.py: above one request at a time only --batch-invariant makes the two sides comparable."""
    n = 0
    for e, v, args in _sampled_runs(_raw_catalog()):
        if v["diff_conc"] != "1":
            n += 1
            assert "--batch-invariant" in args, f"{e['id']}: diff_conc {v['diff_conc']} without --batch-invariant"
    assert n


def test_t148_tiles_are_checked_at_serve_level():
    """sort_tile::launch() leaves calls of at most 16 columns (the minimum tile) to upstream: a serve-level diff of
    T148 must put more than 16 requests in flight on more than 16 lanes, or it never reaches launch_tiles."""
    tiled = [
        e["id"] for e, v, args in _sampled_runs(_raw_catalog())
        if e["topic"] == "T148" and int(v["diff_conc"]) > 16 and int(v["lanes"]) > 16 and "--batch-invariant" in args
    ]
    assert tiled, "no T148 sampled diff runs more than 16 columns a round"


def _sort_launches_per_tile(vocab: int) -> int:
    """sampling_sort_launch: one tile sort, then a merge per run from kSamplerSortTile doubling while run < domain;
    then the wide kernel. kSamplerSortTile = 256 * kSamplerSortItems, read from the source."""
    src = (ROOT / "csrc/src/serve/ops/common/sampling_workspace.h").read_text(encoding="utf-8")
    items = int(re.search(r"kSamplerSortItems\s*=\s*(\d+)", src).group(1))
    assert re.search(r"kSamplerSortTile\s*=\s*256\s*\*\s*kSamplerSortItems", src)
    # The schedule below is a copy of sampling_sort_launch: pin its one tile-sort launch and its merge loop, so an
    # upstream change of the merge schedule fails here instead of leaving the card's launch counts stale.
    sorted_src = (ROOT / "csrc/src/serve/ops/kernel/sampling_sorted.cuh").read_text(encoding="utf-8")
    launch = sorted_src[sorted_src.index("sampling_sort_launch("):]
    launch = launch[: launch.index("return input;")]
    assert len(re.findall(r"<<<", launch)) == 2, "sampling_sort_launch: expected one tile sort and one merge launch"
    assert "for (int64_t run = kSamplerSortTile; run < domain; run *= 2) {" in launch
    assert "if (domain <= kSamplerSortTile) { return nullptr; }" in launch
    run, merges = 256 * items, 0
    while run < vocab:
        merges, run = merges + 1, run * 2
    return 1 + merges + 1


def test_t148_launch_counts_in_the_card_text_follow_the_vocabulary():
    assert _sort_launches_per_tile(248_077) == 10 and _sort_launches_per_tile(128_256) == 9
    raw = _raw_catalog()
    llama = next(e for e in raw["experiment"] if e["id"] == "T148-sampled-llama-u{u}")
    # Llama-3 8B, V = 128,256, 32 columns at T = 16: one more tile.
    assert f"+{_sort_launches_per_tile(128_256)} 次" in llama["pass"]
    perf = (ROOT / "fork/docs/performance.md").read_text(encoding="utf-8")
    # 27B, V = 248,077, B = 128 at T = 16: 8 tiles against upstream's one call.
    per = _sort_launches_per_tile(248_077)
    assert f"{8 * per} 次启动，上游 {per} 次，多 {7 * per} 次" in perf


def test_t148_refute_in_performance_md_judges_by_resolved_as_the_catalog_does():
    """Under --kv-capacity auto the saved reserve becomes KV and runtime= barely moves: the confirm and the refute
    sentence of performance.md judge by resolved=, as the catalog's refute_text does."""
    perf = (ROOT / "fork/docs/performance.md").read_text(encoding="utf-8")
    para = next(
        line for line in perf.splitlines() if line.startswith("确认：") and "分块 2048 时 `resolved=` 增加" in line
    )
    refute = para[para.index("否定：") :]
    assert "分块 2048 时 `resolved=` 不增加" in refute and "`runtime=` 不变" not in refute
    raw = _raw_catalog()
    assert any("分块 2048 时 resolved= 不增加" in (e.get("refute_text") or "") for e in raw["experiment"])


def test_t148_b_expect_matches_the_line_the_switch_prints():
    """session.py runs re.search on b_expect: an unescaped '[fork T148]' is a one-character class and never matches.
    The line is rebuilt from the fprintf format of sort_tile::tile() at T = 16."""
    src = (ROOT / "fork/native/include/surogate_fork/sampler_sort_tile.h").read_text(encoding="utf-8")
    body = src[src.index("inline std::int32_t tile()"):]
    fmt = "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', body[body.index("std::fprintf(stderr,"):body.index("kSwitch, parsed")]))
    switch = re.search(r'kSwitch\s*=\s*"([^"]+)"', src).group(1)
    line = fmt.replace("\\n", "").replace("%s", switch, 1).replace("%d", "16")
    assert line.startswith("[fork T148] SUROGATE_FORK_SERVE_SORT_TILE=16: ")
    rows = [e for e in _raw_catalog()["experiment"] if e["topic"] == "T148"]
    assert rows
    for e in rows:
        assert e["b_expect"], e["id"]
        for pat in e["b_expect"]:
            assert re.search(pat, line, re.MULTILINE), f"{e['id']}: /{pat}/ does not match {line!r}"


def test_fork_b_expect_escapes_the_log_bracket():
    """Every fork log line starts with '[fork Tn]' or another bracket tag; a b_expect that starts with '[' is a
    character class, not the tag."""
    for e in _raw_catalog()["experiment"]:
        for key in ("a_expect", "b_expect"):
            for pat in e.get(key, []):
                assert not pat.startswith("["), f"{e['id']}: {key} /{pat}/ starts with an unescaped '['"


def test_t148_sampled_diff_counts_in_the_pass_text_follow_the_tool():
    """serve_sampled_diff.py run sends len(PROMPTS) x len(VARIANTS) x --repeat requests; the card passes no
    --repeat and no --penalties-only."""
    import ast

    tree = ast.parse((ROOT / "fork/patches/bench/serve_sampled_diff.py").read_text(encoding="utf-8"))
    sizes = {n.targets[0].id: len(n.value.elts) for n in tree.body
             if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
             and n.targets[0].id in ("PROMPTS", "VARIANTS")}
    repeat = next(c for c in ast.walk(tree) if isinstance(c, ast.Call) and c.args
                  and isinstance(c.args[0], ast.Constant) and c.args[0].value == "--repeat")
    default = next(k.value.value for k in repeat.keywords if k.arg == "default")
    raw = _raw_catalog()
    capture = " ".join(" ".join(c) for c in raw["workload"]["serve-sampled"]["capture"])
    assert "--repeat" not in capture and "--penalties-only" not in capture
    row = next(e for e in raw["experiment"] if e["id"] == "T148-sampled-q8b-bi")
    n = sizes["PROMPTS"] * sizes["VARIANTS"] * default
    assert f"{n} 个请求，{sizes['VARIANTS']} 种采样设置" in row["pass"]


EVAL_KEYS = ("eval_steps", "validation_datasets", "validation_split_ratio")


def _eval_config(cat, e) -> dict:
    """The keys that decide whether a training run evaluates: the base YAML with the row's sets applied."""
    import yaml

    w = cat.workloads[e.workload]
    base = {**w.get("vars", {}), **e.vars}.get("base_yaml")
    cfg = yaml.safe_load((ROOT / base).read_text(encoding="utf-8")) or {}
    sets = {**w.get("config", {}).get("set", {}), **e.raw.get("set", {}), **e.a.set, **e.b.set}
    for k in EVAL_KEYS:
        if k in sets:
            cfg[k] = yaml.safe_load(f"{k}: {sets[k]}")[k]
    return cfg


def test_every_row_that_reads_an_eval_loss_has_an_eval_set():
    """An eval metric needs eval rows in train-log.json: eval_steps > 0 and an eval split or eval files.

    Distillation turns the implicit validation_split_ratio off (sft_config.py), so a KD row needs
    validation_datasets; the default ratio is 0.1 elsewhere.
    """
    cat = C.load(CARD / "experiments.toml")
    seen = 0
    for e in cat.experiments:
        if not e.workload:
            continue
        ms = cat.workloads[e.workload].get("metrics", {})
        if not any('"log": "eval"' in str(ms.get(r, {}).get("pattern", "")) for r in e.reads):
            continue
        seen += 1
        cfg = _eval_config(cat, e)
        assert int(cfg.get("eval_steps", 100) or 0) > 0, f"{e.id}: eval_steps is 0"
        datasets = cfg.get("validation_datasets") or []
        ratio = cfg.get("validation_split_ratio", 0.0 if cfg.get("distillation") else 0.1)
        assert datasets or (ratio and ratio > 0), f"{e.id} reads an eval loss, but its config has no eval set"
        assert isinstance(datasets, list) and all(isinstance(d, dict) and d.get("path") for d in datasets)
    assert seen


def test_a_row_judged_only_by_a_refute_rule_cannot_confirm_on_its_primary_alone():
    """T42-mtp: the claim is an unchanged acceptance, so acceptance must be judged and must confirm the row."""
    cat = C.load(CARD / "experiments.toml")
    for eid in ("T42-mtp-p0.9", "T42-mtp-p1"):
        e = cat.experiment(eid)
        spec = cat.workloads[e.workload]["metrics"]["acceptance"]
        assert spec["better"] != "none", "a metric without a direction is never better or worse: refute cannot fire"
        assert [r["metric"] for r in e.expect] == ["acceptance"]
        good = {"a": {"median": 0.7}, "b": {"median": 0.7}}
        assert S.apply_rule(e.expect[0], good["a"], good["b"], {"verdict": "undecided"}) is True
        assert S.apply_rule(e.expect[0], None, good["b"], {"verdict": "undecided"}) is None  # A missing: not confirmed


# Rows whose one user comes from a matrix axis (users = "{u}" with u = 1, 2, 8, ...): the primary metric cannot
# change with the axis. They are of priority 4 to 6, in neither the quick session nor the first full one.
WINDOW_COUNT_ROWS = ("P0-3-", "P0-5-u1", "R4-")


def test_one_user_serve_rows_are_not_judged_on_a_throughput_counted_in_whole_requests(tmp_path):
    """serve_http_bench's decode_tok_s is completion tokens of the requests that END inside the window / window_s:
    every request has output_tokens tokens, so the reading moves in steps of output_tokens / window_s (128 / 45 s =
    2.8 tok/s, 3.4 % of the 27B GGUF row). With one user a run's count changes only when its speed crosses a step,
    each side mostly repeats one value and no test is possible. Those rows are judged on the server's per-request
    rate (serve_tok_s from requests.jsonl), which is not on a grid; decode_tok_s stays a read for BENCHMARKS.md."""
    cat = C.load(CARD / "experiments.toml")
    ms = cat.workloads["serve-board"]["metrics"]
    assert ms["serve_tok_s"]["reader"] == "jsonl" and ms["serve_tok_s"]["better"] == "higher"
    # every serve workload whose client counts whole requests in a window: serve_sampling_http.py's output_tok_s is
    # built the same way (ignore_eos without a schema: every request has max_tokens tokens, 256 / 60 s = 4.3 tok/s a step)
    window_metric = {"serve-board": "decode_tok_s", "serve-sampling": "output_tok_s", "serve-sampled": "output_tok_s"}
    for w in window_metric:
        sv = cat.workloads[w]["metrics"]["serve_tok_s"]
        assert sv == ms["serve_tok_s"], w
        assert "--request-log-jsonl" in cat.workloads[w]["server"], w
    one_user = []
    for e in cat.experiments:
        m = window_metric.get(e.workload or "")
        if m is None or e.mode != "ab" or C.merged_vars(cat, e).get("users") != "1":
            continue
        one_user.append(e.id)
        if e.id.startswith(WINDOW_COUNT_ROWS):
            continue
        assert e.primary != m, e.id
        assert all(r["metric"] != m for r in e.expect + e.refute), e.id
        assert m in e.reads, e.id
    for eid in ("ALL-gguf-27b-mtp1", "ALL-gguf-9b-mtp1", "ALL-nvfp4-27b-mtp1", "ALL-ring-06b", "T58-d1-m1"):
        assert eid in one_user and cat.experiment(eid).primary == "serve_tok_s", eid
    for eid in ("T42-llama3-8b-fp8-u1", "T42-llama32-1b-u1", "T127-gemma3-12b-u1", "T127-llama3-8b-fp8-u1"):
        assert eid in one_user and cat.experiment(eid).primary == "serve_tok_s", eid
    assert cat.experiment("T42-llama3-8b-fp8-u8").primary == "output_tok_s"  # many users: a fine grid
    # the reader: completion tokens over the requests' total seconds, the first two (warm-up) requests left out
    rows = [{"event": "request_start"}] + [
        {"event": "request_done", "result": {"completion_tokens": 128}, "timings_seconds": {"total": t}}
        for t in (9.0, 9.0, 1.0, 1.0, 2.0)
    ]
    (tmp_path / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    spec = {**ms["serve_tok_s"], "file": str(tmp_path / "requests.jsonl")}
    assert RD.read(tmp_path, spec, {}) == pytest.approx(3 * 128 / 4.0)


def test_priority_one_is_the_first_session_in_the_documented_order():
    """Priority 1 runs in catalog order: the 27B one-user rows, then serving memory at 128 lanes, then training."""
    cat = C.load(CARD / "experiments.toml")
    first = [e.id for e in cat.experiments if e.priority == 1 and not e.all_on]  # ALL-*: the quick session
    card_md = (ROOT / "fork/docs/card.md").read_text(encoding="utf-8")
    section = card_md.split("## 第一次会话", 1)[1].split("\n## ", 1)[0]
    assert re.findall(r"^\| `([^`]+)`", section, re.MULTILINE) == first, "card.md's first-session table is stale"
    serve_1user = [i for i in first if i.startswith(("T58-", "T78-"))]
    memory = ["P0-1-l128", "T68-l128"]
    assert first[: len(serve_1user)] == serve_1user and first[len(serve_1user) : len(serve_1user) + 2] == memory
    train = first[len(serve_1user) + 2 :]
    assert train and all(cat.experiment(i).workload in ("sft", "nvbandwidth") for i in train)


def test_every_switch_in_the_catalog_exists_in_the_code():
    text = (CARD / "experiments.toml").read_text(encoding="utf-8")
    names = set(re.findall(r"\b((?:SUROGATE|JEV)_[A-Z0-9_]+)\b", text))
    sources = []
    for d in ("csrc/src", "surogate", "fork/native"):
        for p in (ROOT / d).rglob("*"):
            if p.suffix in (".cpp", ".h", ".cu", ".cuh", ".py") and p.is_file():
                sources.append(p.read_text(encoding="utf-8", errors="replace"))
    blob = "\n".join(sources)
    missing = sorted(n for n in names if n not in blob)
    assert not missing, f"switches named in the catalog but read nowhere: {missing}"


def test_every_documented_path_exists():
    cat = C.load(CARD / "experiments.toml")
    for e in cat.experiments:
        if e.mode == "manual":
            continue
        base = C.merged_vars(cat, e).get("base_yaml")
        if base:
            assert (ROOT / base).exists(), f"{e.id}: {base}"
        assert (ROOT / e.source.split("#")[0]).exists(), f"{e.id}: {e.source}"


def test_matrix_expansion_and_unknown_placeholders(tmp_path):
    raw = {"id": "x", "matrix": {"u": [1, 2]}, "vars": {"users": "{u}"}, "b": {"args": ["--n", "{u}"]}}
    out = C.expand_matrix(raw)
    assert [e["id"] for e in out] == ["x-u1", "x-u2"]
    assert out[1]["vars"] == {"users": "2", "u": "2"} and out[1]["b"]["args"] == ["--n", "2"]
    bad = MINI.read_text(encoding="utf-8").replace('"{work}/config.yaml"]', '"{nowhere}"]', 1)
    p = tmp_path / "bad.toml"
    p.write_text(bad, encoding="utf-8")
    with pytest.raises(C.CatalogError, match="nowhere"):
        C.load(p)


def test_readers(tmp_path):
    (tmp_path / "server.log").write_text(
        "KV capacity auto resolved=104384 tokens pages=1/1 runtime=9.50 GiB x\n"
        "round-timing: decode 500ms/100\nround-timing: decode 500ms/100\n"
        "round-timing: decode 600ms/100\nround-timing: decode 400ms/100\n"
    )
    spec = {"reader": "regex", "source": "server", "pattern": r"runtime=([\d.]+) (MiB|GiB)", "unit_group": 2}
    assert RD.read(tmp_path, spec, {}) == pytest.approx(9.5 * 1024)
    spec = {
        "reader": "regex",
        "source": "server",
        "pattern": r"decode (\d+)ms/(\d+)",
        "agg": "ratio_of_sums",
        "skip": 2,
    }
    assert RD.read(tmp_path, spec, {}) == pytest.approx(5.0)
    (tmp_path / "train-log.json").write_text(
        '[\n  {"log": "step", "step": 0, "step_tokens": 1000, "duration_ms": 100, '
        '"loss": 2.0, "norm": 1.0},\n  {"log": "step", "step": 1, "step_tokens": 1000, '
        '"duration_ms": 50, "loss": 1.5, "norm": 1.0}\n]\n'
    )
    assert RD.read(tmp_path, {"reader": "train_log", "field": "tok_s", "skip": 1}, {}) == pytest.approx(20000)
    assert RD.read(tmp_path, {"reader": "train_log", "field": "loss"}, {}) == [2.0, 1.5]


# -- end to end ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("card") / "run"
    os.environ["CARD_TEST_GOOD"] = "1"  # leaks only if the harness forgets to scrub the environment
    try:
        code = run_cli(out, "--max-priority", "9")
    finally:
        del os.environ["CARD_TEST_GOOD"]
    return out, code


def test_the_dry_run_finishes_and_says_it_is_synthetic(full_run):
    out, code = full_run
    assert code == 0
    res = results(out)
    assert res["synthetic"] is True and res["state"] == "done"
    page = (out / "index.html").read_text(encoding="utf-8")
    assert '<html lang="zh-CN">' in page and "合成数据" in page.split("<h1>")[0]
    assert "prefers-color-scheme: dark" in page
    assert not re.search(r"<script[^>]+src=|<link\b|@import|https?://(?!127\.0\.0\.1)", page)  # no network
    assert (out / "best.env").read_text(encoding="utf-8").startswith("# 合成数据")
    assert "CARD_TEST_GOOD" in res["machine"]["scrubbed_env"]


def test_the_order_is_machine_then_correctness_then_speed_per_tier(full_run):
    out, _ = full_run
    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert state["machine"]["gpu"]["uuid"] == "GPU-test-card-1"
    prio = {e.id: e.priority for e in C.load(MINI).experiments}
    steps = [r for r in state["steps"].values() if r.get("experiment") in prio]  # journal order = run order
    tier = [prio[r["experiment"]] for r in steps]
    assert tier == sorted(tier), "a later tier started before an earlier one finished"
    for t in set(tier):
        kinds = [r["key"].split(":")[0] for r in steps if prio[r["experiment"]] == t]
        correctness = [i for i, k in enumerate(kinds) if k in ("check", "capture", "compare")]
        speed = [i for i, k in enumerate(kinds) if k in ("noise", "warm", "speed")]
        if correctness and speed:
            assert max(correctness) < min(speed), (t, kinds)


def test_passing_switches_are_measured_with_abba_and_a_noise_floor(full_run):
    out, _ = full_run
    res = results(out)
    good = exp(res, "good")
    assert good["correctness"]["status"] == "pass" and good["correctness"]["identical"] is True
    m = good["speed"]["metrics"]["tok_s"]
    # the first look (three a side) only screens: a clear gain is decided at the next look, five a side
    assert m["verdict"] == "better" and m["a"]["n"] == 5 and m["b"]["n"] == 5
    assert m["floor_source"] == "A/A" and m["floor"] >= 0.01
    assert m["a"]["median"] == pytest.approx(10000, rel=0.02)  # the leaked CARD_TEST_GOOD=1 did not reach A
    steps = json.loads((out / "state.json").read_text(encoding="utf-8"))["steps"]
    sides = [k.split(":")[3] for k in steps if k.startswith("speed:good:")]
    assert sides == ["A", "B", "B", "A", "A", "B", "B", "A", "A", "B"]
    assert any(k.startswith("warm:good:") for k in steps)


def test_noise_is_undecided_and_failures_are_recorded_not_fatal(full_run):
    out, _ = full_run
    res = results(out)
    assert exp(res, "noisy")["speed"]["metrics"]["tok_s"]["verdict"] == "undecided"
    d = exp(res, "differs")
    assert d["correctness"]["status"] == "fail" and d["speed"] is None
    c = exp(res, "crash")
    assert c["correctness"]["status"] == "fail" and "fake crash" in c["correctness"]["why"]
    assert exp(res, "ignored")["correctness"]["status"] == "fail"
    assert exp(res, "nomodel")["correctness"]["status"] == "missing_input"
    assert exp(res, "nobuild")["correctness"]["status"] == "missing_build"
    assert exp(res, "hand")["correctness"]["status"] == "manual"
    reasons = {x["id"]: x["reason"] for x in res["not_measured"]}
    assert set(reasons) >= {"differs", "crash", "ignored", "nomodel", "nobuild", "hand"}
    steps = json.loads((out / "state.json").read_text(encoding="utf-8"))["steps"]
    assert not any(k.startswith(("speed:differs", "speed:crash", "speed:ignored")) for k in steps)


def test_serve_paths(full_run):
    out, _ = full_run
    res = results(out)
    kv = exp(res, "kv")
    assert kv["correctness"]["identical"] is True
    assert kv["speed"]["metrics"]["kv_tokens"]["verdict"] == "better"
    assert kv["speed"]["metrics"]["runtime_mib"]["verdict"] == "better"
    assert kv["speed"]["outcome"] == "confirmed"
    assert kv["speed"]["metrics"]["kv_tokens"]["delta"] == pytest.approx(0.1)
    r = exp(res, "refuse")
    assert r["speed"]["metrics"]["started"]["a"]["median"] == 0 and r["speed"]["metrics"]["started"]["b"]["median"] == 1
    assert r["speed"]["outcome"] == "confirmed"


def test_best_env_holds_only_the_combined_and_reconfirmed_switches(full_run):
    out, _ = full_run
    res = results(out)
    comb = res["combined"]
    assert {w["id"] for w in comb["winners"]} == {"good", "good2"}
    assert comb["final"]["env"] == {"CARD_TEST_GOOD": "1", "CARD_TEST_GOOD2": "1"}
    row = comb["rounds"][0]["groups"][0]
    assert row["confirmed"] and row["metric"]["gain"] < 0.08 + 0.05 + 0.02  # measured, not summed
    env = (out / "best.env").read_text(encoding="utf-8")
    assert "export CARD_TEST_GOOD=1" in env and "export CARD_TEST_GOOD2=1" in env
    assert "CARD_TEST_NOISY" not in env and "CARD_TEST_DIFFERS" not in env
    assert "kv" in env  # listed as a memory switch, not exported
    assert "export CARD_TEST_KV" not in env


def test_report_rebuilds_from_the_journal(full_run, tmp_path):
    out, _ = full_run
    before = results(out)
    assert (
        cli.main(
            [
                "--root",
                str(ROOT),
                "--catalog",
                str(MINI),
                "report",
                "--dry-run",
                "--fake-profile",
                str(FAKE),
                "--out",
                str(out),
                "--gpu",
                "",
            ]
        )
        == 0
    )  # the experiments of the journal's sessions, not the default tier
    after = results(out)
    assert [e["id"] for e in before["experiments"]] == [e["id"] for e in after["experiments"]]
    assert after["best_env"].split("\n", 2)[2] == before["best_env"].split("\n", 2)[2]


def test_resume_after_a_simulated_interruption(tmp_path):
    out = tmp_path / "r"
    assert run_cli(out, "--ids", "good,noisy", "--max-new-steps", "7") == 3
    first = set(json.loads((out / "state.json").read_text(encoding="utf-8"))["steps"])
    assert len(first) == 7 and results(out)["state"] == "interrupted"
    stamps = {k: v["finished"] for k, v in json.loads((out / "state.json").read_text())["steps"].items()}
    assert run_cli(out, "--ids", "good,noisy") == 0
    steps = json.loads((out / "state.json").read_text(encoding="utf-8"))["steps"]
    assert all(steps[k]["finished"] == stamps[k] for k in first)  # finished steps are not run again
    assert results(out)["state"] == "done"
    assert exp(results(out), "good")["speed"]["metrics"]["tok_s"]["verdict"] == "better"


def test_a_time_budget_stops_cleanly_and_lists_what_was_not_measured(tmp_path, capsys):
    out = tmp_path / "b"
    assert run_cli(out, "--ids", "good", "--budget", "1") == 3
    assert "时间预算用完" in capsys.readouterr().err  # a nohup log must say why exit code 3 came, and how to resume
    res = results(out)
    assert res["state"] == "budget"
    assert any("good" == x["id"] for x in res["not_measured"])


def test_another_card_and_mixed_modes_are_refused(tmp_path):
    out = tmp_path / "c"
    assert run_cli(out, "--ids", "hand") == 0
    other = tmp_path / "other.toml"
    other.write_text(FAKE.read_text(encoding="utf-8").replace("GPU-test-card-1", "GPU-test-card-2"), encoding="utf-8")
    state = json.loads((out / "state.json").read_text())
    state["steps"]["x"] = {"ok": True, "key": "x", "finished": "t"}
    (out / "state.json").write_text(json.dumps(state))
    assert run_cli(out, "--ids", "good", fake=other) == 4
    assert (
        cli.main(["--root", str(ROOT), "--catalog", str(MINI), "run", "--out", str(out), "--gpu", "", "--ids", "good"])
        == 4
    )


def test_ctrl_c_kills_the_children_and_resume_finishes(tmp_path):
    out = tmp_path / "i"
    env = {**os.environ, "PYTHONPATH": str(CARD / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    cmd = [
        sys.executable,
        "-m",
        "surogate_card",
        "--root",
        str(ROOT),
        "--catalog",
        str(MINI),
        "run",
        "--dry-run",
        "--fake-profile",
        str(FAKE),
        "--out",
        str(out),
        "--gpu",
        "",
        "--ids",
        "kv",
    ]
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    deadline = time.monotonic() + 60
    state = out / "state.json"
    while time.monotonic() < deadline:
        if state.exists() and len(json.loads(state.read_text() or "{}").get("steps", {})) >= 2:
            break
        time.sleep(0.05)
    os.killpg(p.pid, signal.SIGINT)
    assert p.wait(timeout=60) == 130
    time.sleep(0.3)
    left = subprocess.run(["pgrep", "-f", f"surogate_card.fake surogate serve.*{out}"], capture_output=True, text=True)
    assert left.stdout.strip() == ""  # no fake server survives the interrupt
    assert results(out)["state"] == "interrupted"
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert exp(results(out), "kv")["speed"]["metrics"]["kv_tokens"]["verdict"] == "better"


def test_the_repository_catalog_runs_on_the_fake_tools(tmp_path):
    """A slice of the real catalog: one experiment per workload kind, with the default fake profile."""
    out = tmp_path / "real"
    ids = "T31-0.6b-bf16,T66-q8b-w8,P0-1-l128,T62-q35-9b-q5km,T46-ctest,T68-agentic,Z8,T21"
    code = cli.main(
        ["--root", str(ROOT), "run", "--dry-run", "--out", str(out), "--gpu", "", "--repeats", "2", "--ids", ids]
    )
    assert code == 0
    res = results(out)
    assert res["synthetic"]
    statuses = {e["id"]: e["correctness"]["status"] for e in res["experiments"]}
    assert statuses["T21"] == "manual"
    assert all(s != "fail" for s in statuses.values()), statuses
    assert exp(res, "T31-0.6b-bf16")["speed"]["metrics"]["tok_s"]["verdict"] == "better"
    assert "export SUROGATE_FORK_REPLAY_DCE=1" in (out / "best.env").read_text(encoding="utf-8")
    fake = tomllib.loads((CARD / "fake" / "profile.toml").read_text(encoding="utf-8"))
    assert fake["gpu_name"].endswith("(synthetic)")


def a_free_rule(rule: dict) -> bool:
    """A rule apply_rule can decide on B alone."""
    return not ({"min_ratio", "max_ratio", "min_delta", "max_delta", "verdict"} & set(rule))


def test_startup_memory_rules_can_hold():
    """Startup-memory cells judged on what they can show (a review of T67/T68, not a GPU result).

    runtime= includes the KV pages, so under --kv-capacity auto a smaller fixed reservation becomes KV and runtime=
    hardly moves: a runtime_mib bound needs an explicit --kv-capacity, and it cannot be larger than what T68 saves,
    (lanes - 1) x 76 MiB (performance.md T68). Where the fake profile refuses A (the default at 128 lanes), A has no
    numbers and every rule that compares with A stays undecided, so those cells judge B alone.
    """
    cat = C.load(CARD / "experiments.toml")
    fake = tomllib.loads((CARD / "fake" / "profile.toml").read_text(encoding="utf-8"))
    refused_a = {
        f["experiment"] for f in fake["effect"] if f.get("fail") == "start" and f.get("match") == {"CARD_SIDE": "A"}
    }
    assert {"P0-1-l128", "T68-l128"} <= refused_a
    for e in cat.experiments:
        if e.id in refused_a:
            assert e.expect and all(a_free_rule(r) for r in e.expect), e.id
        runtime = [r for r in e.expect if r["metric"] == "runtime_mib" and "max_delta" in r]
        if not runtime:
            continue
        assert C.merged_vars(cat, e).get("kv", "auto") != "auto", f"{e.id}: runtime= under --kv-capacity auto"
        if e.id.startswith("T68-l"):
            lanes = int(C.merged_vars(cat, e)["lanes"])
            assert runtime[0]["max_delta"] >= -(lanes - 1) * 76, f"{e.id}: asks for more than T68 can save"


def test_replay_dce_is_not_expected_to_act_under_fp8_hybrid():
    """fp8-hybrid always creates the FP8 delayed-scaling state, and T31's hook skips nothing then."""
    cat = C.load(CARD / "experiments.toml")
    seen = 0
    for e in cat.experiments:
        if e.b.env.get("SUROGATE_FORK_REPLAY_DCE") != "1" or e.a.env.get("SUROGATE_FORK_REPLAY_DCE") == "1":
            continue
        base = C.merged_vars(cat, e).get("base_yaml")
        if not base:
            continue
        recipe = re.search(r"^recipe:\s*(\S+)", (ROOT / base).read_text(encoding="utf-8"), re.MULTILINE)
        seen += 1
        assert recipe is None or recipe.group(1) not in ("fp8-hybrid", "fp8_hybrid"), (
            f"{e.id}: turns on T31 on an fp8-hybrid config ({base}), where it is inert"
        )
    assert seen >= 3


def test_memory_cells_decide_on_the_fake_tools(tmp_path):
    out = tmp_path / "mem"
    ids = "P0-1-l128,T68-l128,T68-l64,T68-l48,T67-q8b-w8,T66-s27b-nvfp4"
    code = cli.main(
        ["--root", str(ROOT), "run", "--dry-run", "--out", str(out), "--gpu", "", "--repeats", "2", "--ids", ids]
    )
    assert code == 0
    res = results(out)
    outcomes = {i: exp(res, i)["speed"]["outcome"] for i in ids.split(",")}
    # T66-s27b-nvfp4 is a control ("resolved= unchanged"): a median bound holds, which never confirms by itself
    assert outcomes.pop("T66-s27b-nvfp4") == "within_bound"
    assert set(outcomes.values()) == {"confirmed"}, outcomes


# -- the gates of best.env ------------------------------------------------------------------------

GATES = CARD / "tests" / "data" / "gates.toml"
GATES_FAKE = CARD / "tests" / "data" / "gates-fake.toml"


def scenario(tmp_path: Path, experiments: Path, effects: Path) -> tuple[Path, Path]:
    """mini.toml's header with other experiments, fake.toml with more effects and an exact memory peak."""
    header = MINI.read_text(encoding="utf-8").split("\n[[experiment]]", 1)[0]
    cat = tmp_path / "catalog.toml"
    cat.write_text(header + "\n\n" + experiments.read_text(encoding="utf-8"), encoding="utf-8")
    fake = tmp_path / "fake.toml"
    base = FAKE.read_text(encoding="utf-8").replace("exact = [", 'exact = ["peak_mib", ', 1)  # no chance "worse"
    fake.write_text(base + "\n" + effects.read_text(encoding="utf-8"), encoding="utf-8")
    return cat, fake


@pytest.fixture(scope="module")
def gates_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("gates")
    cat, fake = scenario(d, GATES, GATES_FAKE)
    out = d / "run"
    code = run_cli(out, "--max-priority", "9", "--repeats", "2", catalog=cat, fake=fake)
    return out, code


def exported(out: Path) -> dict:
    env = (out / "best.env").read_text(encoding="utf-8")
    return dict(re.findall(r"^export (\w+)=(\S+)$", env, re.MULTILINE))


def test_gates_best_env_holds_only_what_survived_every_gate(gates_run):
    out, code = gates_run
    assert code == 0
    assert exported(out) == {"CARD_C": "1", "CARD_Y": "1"}


def test_a_series_cut_short_by_a_failed_run_decides_nothing(gates_run):
    out, _ = gates_run
    f = exp(results(out), "flaky")
    m = f["speed"]["metrics"]["tok_s"]
    assert f["speed"]["failed_runs"] == 1 and m["b"]["n"] == 1
    assert m["verdict"] == "undecided" and "样本不足" in m["why"]
    assert S.verdict([100.0], [110.0], "higher", 0.01, min_n=3)["verdict"] == "undecided"
    assert S.verdict([100.0, 100.1, 99.9], [110.0, 110.1, 109.9], "higher", 0.01, min_n=3)["verdict"] == "better"


def test_the_same_switch_failing_or_worse_elsewhere_blocks_the_export(gates_run):
    out, _ = gates_run
    res = results(out)
    blocked = {w["id"]: w["against"] for w in res["combined"]["blocked"]}
    assert exp(res, "fastx")["speed"]["metrics"]["tok_s"]["verdict"] == "better"
    assert [a["id"] for a in blocked["fastx"]] == ["diffx"]  # failed the identity check on another shape
    assert exp(res, "worsew")["speed"]["metrics"]["tok_s"]["verdict"] == "worse"
    assert [a["id"] for a in blocked["fastw"]] == ["worsew"]  # slower on another shape
    mem = exp(res, "memw")["speed"]["metrics"]
    assert mem["tok_s"]["verdict"] == "better" and mem["eval_ms"]["verdict"] == "worse"
    assert [a["id"] for a in blocked["memw"]] == ["memw"] and "eval_ms" in blocked["memw"][0]["why"]
    env = (out / "best.env").read_text(encoding="utf-8")
    assert "# 不导出 fastx" in env and "# 不导出 memw" in env


def test_a_non_default_baseline_a_conflict_and_an_unrepeatable_baseline_are_not_exported(gates_run):
    out, _ = gates_run
    res = results(out)
    wins = {w["id"] for w in res["combined"]["winners"]}
    assert exp(res, "aenv")["speed"]["metrics"]["tok_s"]["verdict"] == "better" and "aenv" not in wins
    assert {"c1", "c2"} <= wins  # both faster; only the larger gain survives the conflict
    n = exp(res, "nrep")
    assert n["correctness"]["status"] == "pass_within_baseline" and "nrep" not in wins
    assert n["speed"]["metrics"]["tok_s"]["verdict"] == "better"


def test_a_combination_measured_on_its_own_drops_the_smaller_gain(gates_run):
    out, _ = gates_run
    rounds = results(out)["combined"]["rounds"]
    assert set(rounds[0]["members"]) == {"c1", "cy", "cz"}
    assert [a["id"] for a in rounds[0]["against"]] == ["cyz"] and not rounds[0]["confirmed"]
    assert set(rounds[1]["members"]) == {"c1", "cy"} and rounds[1]["confirmed"]


def test_new_card_drops_the_old_cards_steps(tmp_path):
    out = tmp_path / "nc"
    assert run_cli(out, "--ids", "good", "--max-new-steps", "6") == 3
    old = json.loads((out / "state.json").read_text(encoding="utf-8"))["steps"]
    assert old and all(r["card"] == "GPU-test-card-1" for r in old.values())
    other = tmp_path / "other.toml"
    other.write_text(FAKE.read_text(encoding="utf-8").replace("GPU-test-card-1", "GPU-test-card-2"), encoding="utf-8")
    assert run_cli(out, "--ids", "good", "--new-card", fake=other) == 0
    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert state["machine"]["gpu"]["uuid"] == "GPU-test-card-2"
    assert all(r["card"] == "GPU-test-card-2" for r in state["steps"].values())
    assert state["previous_cards"][0]["uuid"] == "GPU-test-card-1"
    assert state["previous_cards"][0]["steps_dropped"] == len(old)


def test_the_estimate_uses_runs_only(tmp_path):
    from surogate_card import execute as X
    from surogate_card import journal as J
    from surogate_card import session as SS

    cat = C.load(MINI)
    e = cat.experiment("good")
    ctx = X.Context(root=ROOT, out=tmp_path, gpu="", dry_run=True, fake_profile=FAKE, inputs={})
    j = J.Journal(tmp_path)
    j.steps["check:x:1"] = {"experiment": "good", "wall_s": 5.0, "ok": True}
    sess = SS.Session(cat, ctx, j, ids=["good"])
    fallback = sess.estimate(e)
    assert fallback != 5.0
    j.steps["capture:good:A"] = {"experiment": "good", "purpose": "capture", "wall_s": 900.0, "ok": True}
    assert sess.estimate(e) == 900.0


# ---- two sessions on one machine -----------------------------------------------------------------------------------
def test_a_picked_port_is_held_until_the_run_ends(tmp_path, monkeypatch):
    """The server binds its port only after loading: until then only the lock keeps a second session off it."""
    import tempfile

    from surogate_card import execute as X

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    first = X.pick_port(28080)
    second = X.pick_port(28080)
    assert second > first and X.port_free(first)  # nothing listens on it, and it is still not offered again
    other = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, tempfile\nsys.path.insert(0, sys.argv[1])\ntempfile.tempdir = sys.argv[2]\n"
            "from surogate_card import execute as X\nprint(X.pick_port(28080))",
            str(Path(X.__file__).parents[1]),
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert int(other.stdout) not in (first, second)  # another process sees both locks
    first.release()
    again = X.pick_port(28080)
    assert again == first
    again.release()
    second.release()


def test_a_run_gives_its_port_back(monkeypatch, tmp_path):
    from surogate_card import execute as X

    picked = []
    orig = X.pick_port
    monkeypatch.setattr(X, "pick_port", lambda start: picked.append(orig(start)) or picked[-1])
    out = tmp_path / "o"
    assert cli.main(["run", "--dry-run", "--out", str(out), "--ids", "ALL-ring-06b"]) == 0
    assert picked and all(p.lock is None for p in picked)


def test_t95_rows_are_judged_on_decode_time_alone():
    """T95 changes decode attention only. serve_tok_s divides by each request's total time, which includes the 32K
    (100K) prompt's prefill: an estimated 1.38x decode reads as about 1.21x there, on the 1.2 gate. The rows are judged
    on completion tokens over timings_seconds.decode (request_log.cpp writes it for every request_done)."""
    cat = C.load(CARD / "experiments.toml")
    m = cat.workloads["serve-board"]["metrics"]["decode_only_tok_s"]
    assert m["den"] == "timings_seconds.decode" and m["agg"] == "ratio_of_sums" and m["better"] == "higher"
    for eid in ("T95-gemma12b-32k", "T95-gemma12b-100k-long"):
        e = cat.experiment(eid)
        assert e.primary == "decode_only_tok_s", eid
        assert all(r["metric"] == "decode_only_tok_s" for r in e.expect), eid
        assert "serve_tok_s" in e.reads, eid
    assert '{"decode", outcome.metrics.decode_seconds}' in (ROOT / "csrc/src/serve/serve/request_log.cpp").read_text(
        encoding="utf-8"
    )


def test_a_resume_under_another_power_limit_is_refused_until_accepted(tmp_path, capsys):
    """A reboot resets the power limit and the clock locks; a resume must not mix runs at 400 W with runs at 575 W
    in one comparison without the owner saying so."""
    out = tmp_path / "pl"
    assert run_cli(out, "--ids", "good", "--max-new-steps", "3") == 3
    other = tmp_path / "575.toml"
    other.write_text("power_limit_w = 575\n" + FAKE.read_text(encoding="utf-8"), encoding="utf-8")
    capsys.readouterr()
    assert run_cli(out, "--ids", "good", fake=other) == 4
    err = capsys.readouterr().err
    assert "power.limit：第一个会话 400.00，现在 575.00" in err and "nvidia-smi -i 0 -pl" in err
    assert run_cli(out, "--ids", "good") == 0  # the limit set again: the resume goes on
    assert run_cli(out, "--ids", "good", "--accept-settings", fake=other) == 0
    sessions = results(out)["sessions"]
    assert sessions[-1]["settings_changed"] == {"power.limit": ["400.00", "575.00"], "enforced.power.limit": ["400.00", "575.00"]}
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "会话 1：power.limit 400.00 W" in page and "575.00 W" in page


def test_a_verdict_rule_on_a_metric_without_direction_is_a_catalog_error(tmp_path):
    """stats.verdict never judges better = "none": a refute rule on such a metric could never hold (T144-bench)."""
    text = (CARD / "experiments.toml").read_text(encoding="utf-8")
    rule = 'refute = [{ metric = "kernel_us", verdict = "worse" }]'
    assert text.count(rule) == 1
    bad = tmp_path / "experiments.toml"
    bad.write_text(text.replace(rule, 'refute = [{ metric = "wall_s", verdict = "worse" }]'), encoding="utf-8")
    for d in ("profiles",):
        (tmp_path / d).symlink_to(CARD / d)
    with pytest.raises(C.CatalogError, match="without a direction"):
        C.load(bad)


def test_the_t144_bench_reads_the_kernel_time_of_the_csv(tmp_path):
    from surogate_card import readers

    cat = C.load(CARD / "experiments.toml")
    spec = cat.workloads["gdn-chunked-bench"]["metrics"]["kernel_us"]
    (tmp_path / "stdout.txt").write_text(
        "state_form,normalization,implementation,dtype,state_dim,qk_heads,value_heads,tokens,...\n"
        "running,pre_normalized,public.chunked.qk_pre_normalized,BF16,128,16,32,4096,1,64,0,1048576,123,456,78,"
        "11,cold_l2,cuda_graph,5,20,812.345,800.000,830.000,1.234,2.345,,\n",
        encoding="utf-8",
    )
    values, _ = readers.read_all(tmp_path, {"kernel_us": spec}, {})
    assert values["kernel_us"] == pytest.approx(812.345)
    e = cat.experiment("T144-bench-h32")
    assert e.primary == "kernel_us" and spec["better"] == "lower"


def test_a_stream_k_pick_that_every_launch_declines_does_not_pass_t97(tmp_path):
    """T97's mode line is printed when the variable is read, and a pick line before the launcher may decline it:
    B passes only with a shape picked for stream-K and not declined."""
    from surogate_card import session as SS

    e = replace(C.load(CARD / "experiments.toml").experiment("T97-qwen3-8b-auto"), checks=[])
    pick = "[fork T97] FP4 GEMM M=4096 N=12288 K=4096: picks stream-K 256x128x128 (...)\n"
    decline = "[fork T97] FP4 GEMM M=4096 N=12288 K=4096: stream-K declined (workspace: needs 9 B, has 1 B), runs ...\n"
    mode = "[fork T97] SUROGATE_FORK_FP4_SCHED=auto: the SM120 NVFP4 training GEMM picks its kernel per shape\n"

    def gate(log: str) -> dict:
        class Fake(SS.Session):
            def __init__(self):
                self.ctx = type("Ctx", (), {"out": tmp_path})()

            def prerequisites(self, e):
                return {"ok": True}

            def capture(self, e, side):
                return {"ok": True, "dir": side}

            def compare_spec(self, e):
                return None

        for side, text in (("A", ""), ("B", log)):
            (tmp_path / side).mkdir(exist_ok=True)
            (tmp_path / side / "stderr.txt").write_text(text, encoding="utf-8")
        return SS.Session._correct(Fake(), e)

    assert gate(mode + pick)["gate"]
    r = gate(mode + pick + decline)
    assert not r["gate"] and "撤回" in r["why"], r


def test_a_pass_without_an_effect_line_says_nothing_showed_the_switch_ran(tmp_path):
    from surogate_card import session as SS

    cat = C.load(CARD / "experiments.toml")

    class Fake(SS.Session):
        def __init__(self):
            self.ctx = type("Ctx", (), {"out": tmp_path})()

        def prerequisites(self, e):
            return {"ok": True}

        def capture(self, e, side):
            return {"ok": True, "dir": side}

        def compare_spec(self, e):
            return None

    for side in ("A", "B"):
        (tmp_path / side).mkdir(exist_ok=True)
        (tmp_path / side / "stderr.txt").write_text("", encoding="utf-8")
    r = SS.Session._correct(Fake(), replace(cat.experiment("T89-nvfp4"), checks=[]))
    assert r["gate"] and r["effect_checked"] is False and "没有查开关生效的文字" in r["why"], r
