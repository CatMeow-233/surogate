"""Tests of the card's ARM-* rows (package P01: arms that need no new kernels, run after the quick session).

They check that the rows stay out of the quick path and the first session, that every A/B row has a rule a switch
without effect cannot meet, that the order card.md gives runs the rows that exist, that the new workloads run on the
fake tools end to end (one row per workload), and the profiler helper (profile_reads.py) against the fake nsys and an
ncu-shaped CSV.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

CARD = Path(__file__).resolve().parents[1]
ROOT = CARD.parents[1]
sys.path.insert(0, str(CARD / "src"))

from surogate_card import __main__ as cli  # noqa: E402
from surogate_card import catalog as C  # noqa: E402
from surogate_card import profile_reads as PR  # noqa: E402
from surogate_card import stats as S  # noqa: E402


def arms() -> tuple[C.Catalog, list[C.Experiment]]:
    cat = C.load(CARD / "experiments.toml")
    return cat, [e for e in cat.experiments if e.id.startswith("ARM-")]


def test_the_arms_are_rows_of_their_own_outside_the_quick_path_and_the_first_session():
    cat, rows = arms()
    assert len(rows) >= 20
    for e in rows:
        assert not e.all_on and e.topic in ("ARM", "T153"), e.id
        assert e.priority >= 2, f"{e.id}: priority 1 is the documented first session"
    # The quick path is the ALL-* rows and their profiles: none of them names an arm's model or workload change.
    quick = [e for e in cat.experiments if e.all_on]
    assert quick and not any(e.id.startswith("ARM-") for e in quick)


def test_every_arm_ab_row_has_a_rule_a_switch_without_effect_cannot_meet():
    """B equal to A (same medians, an undecided verdict) must fail one expect rule, unless B's log must show the
    switch acted (b_expect or b_effect)."""
    cat, rows = arms()
    for e in rows:
        if e.mode != "ab":
            continue
        assert e.expect, e.id
        if e.b_expect or e.b_effect:
            continue
        metrics = cat.workloads[e.workload]["metrics"]
        held = []
        for r in e.expect:
            better = metrics[r["metric"]].get("better", "none")
            same = {"verdict": "undecided", "better": better}
            held.append(S.apply_rule(r, {"median": 100.0}, {"median": 100.0}, same, better))
        assert False in held, f"{e.id}: a switch that does nothing meets every expect rule {e.expect}"


def list_hours(ids: str) -> float:
    """The total `fork/dev card list --dry-run --gpu '' --ids IDS` prints, in hours."""
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert cli.main(["--root", str(ROOT), "list", "--dry-run", "--gpu", "", "--ids", ids]) == 0
    return float(re.search(r"合计约 ([\d.]+) 小时", buf.getvalue()).group(1))


def certain_extra_hours(cat: C.Catalog, pattern: str) -> float:
    """The runs `card list` leaves out that a step needs whenever its switches act: an A/B row whose primary is a
    deterministic count judged by a test (the exact permutation test) cannot decide at a screen look (fewer than
    DECIDE_N runs a side), so it runs on to a deciding look of the full session's plan: the first one when the step
    runs alone, the last one when it shares the --out of the earlier steps (more rows, a smaller alpha; the dry run
    of all arms takes 7 a side). The bound counts the last one."""
    repeats, looks = int(cat.defaults.get("repeats", 3)), int(cat.defaults.get("looks", 3))
    plan = S.plan(repeats, looks)
    assert S.decision_looks(plan)[0] > repeats  # the first look only screens
    extra_a_side = plan[-1] - repeats
    mn = float(cat.defaults.get("min_noise", 0.01))
    rxs = [re.compile("^" + re.escape(p).replace(r"\*", ".*") + "$") for p in pattern.split(",")]
    total = 0.0
    for e in cat.experiments:
        if e.mode != "ab" or not e.primary or not any(rx.match(e.id) for rx in rxs):
            continue
        spec = cat.workloads[e.workload]["metrics"][e.primary]
        better = spec.get("better")
        tested = any(
            r["metric"] == e.primary and (r.get("verdict") in ("better", "worse") or S.tested_gain(r, better))
            for r in e.expect
        )
        if S.deterministic(spec, mn) and tested:
            est = float(e.est_s or cat.workloads[e.workload].get("est_s") or cat.defaults.get("est_s", 600))
            total += 2 * extra_a_side * est
    return total / 3600


def test_card_md_names_only_arms_that_exist_in_its_order():
    cat, rows = arms()
    ids = {e.id for e in rows}
    every = {e.id for e in cat.experiments}
    doc = (ROOT / "fork/docs/card.md").read_text(encoding="utf-8")
    section = doc.split("## 快速会话之后：不需要新 kernel 的 arm", 1)[1].split("\n## ", 1)[0]
    steps = re.findall(r"`--ids '([^']+)' --budget (\d+)h`（约 ([\d.]+) h", section)
    assert len(steps) == 5, steps
    for pat, budget, hours in steps:
        assert float(hours) <= float(budget), (pat, budget, hours)
        # the written hours are what `card list` estimates for exactly the listed ids
        listed = list_hours(pat)
        assert abs(listed - float(hours)) < 0.05, (pat, hours, listed)
        assert listed <= float(budget), (pat, budget, listed)
        # the runs that are certain beyond card list's first round must fit the budget as well, and be stated
        extra = certain_extra_hours(cat, pat)
        assert listed + extra <= float(budget), (pat, budget, listed, extra)
        if extra:
            step = section.split(f"`--ids '{pat}'", 1)[1].split("\n", 1)[0]
            assert f"合计约 {listed + extra:.1f} h" in step, (pat, listed + extra)
        for p in pat.split(","):
            rx = re.compile("^" + re.escape(p).replace(r"\*", ".*") + "$")
            assert any(rx.match(i) for i in every), p
            assert p.startswith("ARM-") or p in ("T111-probe", "T98w-u128-vs-128sk"), p
    for name in re.findall(r"`(ARM-[A-Za-z0-9_.{}*-]+)`", section):
        if "*" in name or "{" in name:
            continue
        assert name in ids, name
    assert "s27b-nvfp4-dflash" in section and "--dflash-model" in section


DRY_IDS = (
    "ARM-mtp-text-d3,ARM-dflash-board-d3,ARM-rounds-q8b-nvfp4-l32,ARM-nsys-gaps-nvfp4-mtp1,ARM-ncu-t115,"
    "ARM-host-stream,ARM-T153-refuses,ARM-T153-opt-out,ARM-offload-emb-u1-q8b-w8"
)


@pytest.fixture(scope="module")
def dry(tmp_path_factory) -> dict:
    out = tmp_path_factory.mktemp("arms") / "dry"
    code = cli.main(["--root", str(ROOT), "run", "--dry-run", "--out", str(out), "--gpu", "", "--repeats", "2",
                     "--ids", DRY_IDS])
    assert code == 0
    return json.loads((out / "results.json").read_text(encoding="utf-8"))


def row(res: dict, eid: str) -> dict:
    return next(e for e in res["experiments"] if e["id"] == eid)


def test_the_new_workloads_run_on_the_fake_tools(dry):
    assert dry["synthetic"]
    for eid in DRY_IDS.split(","):
        assert row(dry, eid)["correctness"]["status"] != "fail", (eid, row(dry, eid)["correctness"])


def test_the_record_arms_read_their_numbers(dry):
    text = json.dumps(dry)
    for eid, metric in (
        ("ARM-nsys-gaps-nvfp4-mtp1", "idle_share"),
        ("ARM-ncu-t115", "intgrid_ns"),
        ("ARM-ncu-t115", "upstream_bwd_ns"),
        ("ARM-host-stream", "triad_1t_gbs"),
        ("ARM-rounds-q8b-nvfp4-l32", "decode_ms_round"),
    ):
        assert metric in json.dumps(row(dry, eid)), (eid, metric)
    assert "ARM-host-stream" in text


def test_the_t153_rows_see_the_refusal_and_the_opt_out(dry):
    refuses = row(dry, "ARM-T153-refuses")
    assert refuses["correctness"]["status"] != "fail", refuses["correctness"]
    assert refuses["correctness"].get("effect_checked") is True
    assert row(dry, "ARM-T153-opt-out")["correctness"]["status"] != "fail"


def kv_cap(cat: C.Catalog, e: C.Experiment) -> tuple[int, int]:
    """(lanes, max_len) of a serve row: the automatic KV capacity is at most lanes x max_len tokens
    (layouts_impl.h: maximum pages = max_concurrency x pages of one context; one lane: minimum = maximum)."""
    v = {**cat.workloads[e.workload].get("vars", {}), **e.raw.get("vars", {})}
    return int(v["lanes"]), int(v["max_len"])


def test_no_arm_claims_more_kv_tokens_where_the_capacity_is_capped_on_both_sides():
    """At one lane the KV capacity is --max-model-len on both sides, so a kv_tokens gain can never hold; the rows
    whose switch frees device memory judge free-after-weights instead."""
    cat, rows = arms()
    for e in rows:
        if e.mode != "ab" or "lanes" not in {**cat.workloads[e.workload].get("vars", {}), **e.raw.get("vars", {})}:
            continue
        lanes, _ = kv_cap(cat, e)
        for r in e.expect:
            if r["metric"] == "kv_tokens" and lanes == 1:
                assert not S.claims_gain(r, "higher"), (e.id, r)
    for e in rows:
        if e.id.startswith("ARM-offload-emb-u1-") or e.id == "ARM-T153-opt-out":
            assert not any(r["metric"] == "kv_tokens" for r in e.expect), e.id
            rule = next(r for r in e.expect if r["metric"] == "free_weights_mib")
            assert rule.get("min_delta", 0) > 0, (e.id, rule)
            assert "KV token" not in e.raw["pass"].split("不变成 KV token")[0], e.id
            assert "上游没有把共享的表放进主机内存" not in e.raw.get("refute_text", ""), e.id
    assert kv_cap(cat, next(e for e in rows if e.id == "ARM-T153-opt-out")) == (8, 4096)


def test_free_after_weights_is_read_from_the_server_line_in_mib(tmp_path):
    cat = C.load(CARD / "experiments.toml")
    line = ("KV capacity auto resolved=4096 tokens pages=64/64 runtime=1.50 GiB free-after-weights=12.25 GiB "
            "free-after-startup=9.00 GiB headroom=1.00 GiB slack=0.10 GiB graphs=40.00 MiB/64.00 MiB")
    from surogate_card import readers as RD

    (tmp_path / "server.log").write_text(line + "\n", encoding="utf-8")
    for w in ("serve-board", "serve-startup-t153"):
        spec = cat.workloads[w]["metrics"]["free_weights_mib"]
        got = RD.read(tmp_path, spec, {})
        assert got == pytest.approx(12.25 * 1024), (w, got)


def test_the_t153_refusal_is_confirmed_with_the_full_session_plan(tmp_path):
    """guard_refused is 0 on A, so its change is infinite: with the full plan (3, 5, 7 a side) the 3-a-side look only
    screens, and the row must run on to a deciding look instead of stopping undecided there."""
    out = tmp_path / "dry"
    code = cli.main(
        ["--root", str(ROOT), "run", "--dry-run", "--out", str(out), "--gpu", "", "--ids", "ARM-T153-refuses"]
    )
    assert code == 0
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    sp = row(res, "ARM-T153-refuses")["speed"]
    assert sp["outcome"] == "confirmed", sp
    assert sp["metrics"]["guard_refused"]["verdict"] == "better", sp["metrics"]["guard_refused"]
    assert sp["runs"] > 6, sp["runs"]


def test_a_row_judged_on_b_alone_stops_at_the_screen_look(tmp_path):
    """T68-l128: A (the upstream default) cannot start at 128 lanes, so started is 0 on A and its change is infinite,
    but its rules are bounds on B alone: more runs cannot change them or the outcome, and the full plan's screen look
    (3 a side) ends the series."""
    out = tmp_path / "dry"
    code = cli.main(["--root", str(ROOT), "run", "--dry-run", "--out", str(out), "--gpu", "", "--ids", "T68-l128"])
    assert code == 0
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    sp = row(res, "T68-l128")["speed"]
    assert sp["outcome"] == "confirmed", sp
    assert sp["runs"] == 6, sp["runs"]
    assert all(r["holds"] is True for r in sp["rules"]), sp["rules"]


def test_the_freed_table_rows_are_confirmed_on_the_fake_tools(dry):
    for eid in ("ARM-T153-opt-out", "ARM-offload-emb-u1-q8b-w8"):
        r = row(dry, eid)
        assert r["speed"]["outcome"] == "confirmed", (eid, r["speed"])


def test_ncu_without_metric_rows_fails_the_run_and_the_docs_say_so(tmp_path):
    fake_ncu = tmp_path / "ncu.sh"
    fake_ncu.write_text("#!/bin/sh\necho '==ERROR== ERR_NVGPUCTRPERM'\n", encoding="utf-8")
    fake_ncu.chmod(0o755)
    script = CARD / "src/surogate_card/profile_reads.py"
    r = subprocess.run([sys.executable, "-I", str(script), "ncu", "--csv", str(tmp_path / "n.csv"), "--ncu",
                        str(fake_ncu), "--", "true"], capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "ERR_NVGPUCTRPERM?" in r.stderr, (r.returncode, r.stderr)
    cat = C.load(CARD / "experiments.toml")
    e = next(x for x in cat.experiments if x.id == "ARM-ncu-t115")
    assert "运行失败" in e.raw["refute_text"] and "rows 为 0" not in e.raw["refute_text"]
    doc = (ROOT / "fork/docs/card.md").read_text(encoding="utf-8")
    assert "rows 为 0" not in doc and "ERR_NVGPUCTRPERM?" in doc


def test_the_gaps_helper_reads_the_kernel_trace_of_the_fake_nsys(tmp_path):
    env_py = [sys.executable, "-m", "surogate_card.fake", "nsys"]
    script = CARD / "src/surogate_card/profile_reads.py"
    out = tmp_path / "g"
    env = {"PYTHONPATH": str(CARD / "src"), "PATH": "/usr/bin:/bin"}
    r = subprocess.run([sys.executable, "-I", str(script), "gaps", "--out", str(out), "--tail-ms", "1000", "--nsys",
                        *env_py, "--", "true"], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stderr
    line = next(ln for ln in r.stdout.splitlines() if ln.startswith("GAPS "))
    got = json.loads(line[5:])
    assert 0.0 <= got["idle_share"] <= 1.0 and got["kernels"] > 0 and got["tail_ms"] == 1000.0
    assert (tmp_path / "g.kernels.csv").exists()


def test_the_tail_keeps_the_kernels_of_the_last_milliseconds():
    k = [(0, 10), (5_000_000, 5_000_010), (9_000_000, 9_000_100)]
    kept, _ = PR.tail(k, [], 5.0)
    assert kept == [(5_000_000, 5_000_010), (9_000_000, 9_000_100)]


NCU_CSV = """==PROF== Connected to process 1
"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Block Size","Grid Size","Device","CC","Section Name","Metric Name","Metric Unit","Metric Value"
"0","1","it","h","void flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel<T, true>(P)","1","7","(256, 1, 1)","(128, 16, 1)","0","12.0","m","gpu__time_duration.sum","usecond","1,234.5"
"1","1","it","h","fork_intgrid_dq_dk_dv_kernel","1","7","(256, 1, 1)","(128, 16, 1)","0","12.0","m","gpu__time_duration.sum","msecond","0.25"
"2","1","it","h","fork_intgrid_dq_dk_dv_kernel","1","7","(256, 1, 1)","(128, 16, 1)","0","12.0","m","gpu__time_duration.sum","msecond","0.35"
"3","1","it","h","fork_intgrid_dq_dk_dv_kernel","1","7","(256, 1, 1)","(128, 32, 1)","0","12.0","m","sm__throughput.avg.pct_of_peak_sustained_elapsed","%","61.0"
"""


def test_the_ncu_reader_normalizes_times_and_keeps_grids_apart():
    cells = PR.read_ncu_csv(NCU_CSV)
    up = cells[("flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel", "128,16,1", "gpu__time_duration.sum")]
    assert up == {"unit": "ns", "values": [1_234_500.0]}
    ig = cells[("fork_intgrid_dq_dk_dv_kernel", "128,16,1", "gpu__time_duration.sum")]
    assert ig["values"] == [250_000.0, 350_000.0]
    assert cells[("fork_intgrid_dq_dk_dv_kernel", "128,32,1", "sm__throughput.avg.pct_of_peak_sustained_elapsed")]


def test_the_ncu_lines_match_the_catalog_patterns(tmp_path):
    fake_ncu = tmp_path / "ncu.sh"
    fake_ncu.write_text("#!/bin/sh\ncat <<'X'\n" + NCU_CSV + "X\n", encoding="utf-8")
    fake_ncu.chmod(0o755)
    script = CARD / "src/surogate_card/profile_reads.py"
    r = subprocess.run([sys.executable, "-I", str(script), "ncu", "--csv", str(tmp_path / "n.csv"), "--ncu",
                        str(fake_ncu), "--", "true"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    cat = C.load(CARD / "experiments.toml")
    m = cat.workloads["ncu-t115"]["metrics"]
    for name, want in (("upstream_bwd_ns", 1_234_500.0), ("intgrid_ns", 300_000.0)):
        got = [float(x.group(1)) for x in re.finditer(m[name]["pattern"], r.stdout, re.M)]
        assert got == [want], (name, got, r.stdout)


def test_the_host_stream_bench_builds_and_prints_both_lines(tmp_path):
    import shutil

    if not shutil.which("cc"):
        pytest.skip("no C compiler")
    r = subprocess.run([str(ROOT / "fork/native/bench/host-stream/run.sh"), str(tmp_path / "s")],
                       capture_output=True, text=True, timeout=300, env={"PATH": "/usr/bin:/bin", "STREAM_MIB": "16",
                                                                         "STREAM_REPS": "3"})
    if r.returncode != 0 and "fopenmp" in r.stderr:
        pytest.skip("no OpenMP: " + r.stderr[-200:])
    assert r.returncode == 0, r.stderr
    cat = C.load(CARD / "experiments.toml")
    m = cat.workloads["host-stream"]["metrics"]
    assert re.search(m["triad_gbs"]["pattern"], r.stdout, re.M)
    assert re.search(m["triad_1t_gbs"]["pattern"], r.stdout, re.M)
