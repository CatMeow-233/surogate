"""How fully a run used the card (utilization.py): the sampler's files, the window rule, the nsys timeline against a
brute-force oracle, the GPU-metrics reader, every rule and its thresholds, the page section, and the quick session
end to end on the fake tools with and without the profile step (resumed sessions included). All data here are
synthetic."""

from __future__ import annotations

import json
import random
import sqlite3
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

CARD = Path(__file__).resolve().parents[1]
ROOT = CARD.parents[1]
sys.path.insert(0, str(CARD / "src"))

from surogate_card import __main__ as cli  # noqa: E402
from surogate_card import utilization as U  # noqa: E402
from surogate_card.results_page import render  # noqa: E402
from surogate_card.results_page import sections as SEC  # noqa: E402


def write_run(d: Path, rows: list[dict], fields=None, pcie=None):
    d.mkdir(parents=True, exist_ok=True)
    fields = fields or U.query_fields(list(U.EXTRA_FIELDS))
    (d / U.FIELDS_FILE).write_text(" ".join(fields) + "\n")
    lines = []
    for r in rows:
        lines.append(", ".join(str(r.get(f, "[N/A]")) for f in fields))
    (d / "gpu.csv").write_text("\n".join(lines) + "\n")
    if pcie is not None:
        (d / U.PCIE_FILE).write_text(
            "# gpu  rxpci  txpci\n# Idx   MB/s   MB/s\n" + "".join(f"    0  {rx}  {tx}\n" for rx, tx in pcie)
        )


def stamp(t: float) -> str:
    return time.strftime("%Y/%m/%d %H:%M:%S", time.localtime(t)) + f".{int(round((t % 1) * 1000)):03d}"


def sample(t, mib, util, memu, watts=300.0, cap=False):
    return {
        "memory.used": mib,
        "clocks.sm": 2600,
        "power.draw": watts,
        "temperature.gpu": 60,
        "timestamp": stamp(t),
        "utilization.gpu": util,
        "utilization.memory": memu,
        "enforced.power.limit": 400.0,
        "power.limit": 400.0,
        "clocks.max.sm": 3090,
        "memory.total": 32607,
        "clocks_throttle_reasons.sw_power_cap": "Active" if cap else "Not Active",
        "clocks_throttle_reasons.hw_slowdown": "Not Active",
        "clocks_throttle_reasons.sw_thermal_slowdown": "[N/A]",
        "pcie.link.gen.current": 5,
        "pcie.link.width.current": 16,
    }


# -- probing and files -----------------------------------------------------------------------------------------


def test_probe_keeps_only_the_fields_this_nvidia_smi_accepts():
    refused = {"enforced.power.limit", "clocks_throttle_reasons.sw_power_cap"}

    def run(args):
        f = args[0].split("=", 1)[1]
        return (2, f'Field "{f}" is not a valid field to query.') if f in refused else (0, "1\n")

    got = U.probe_fields(run)
    assert set(got) == set(U.EXTRA_FIELDS) - refused
    assert U.query_fields(got)[:4] == list(U.BASE_FIELDS)  # readers.gpu_samples reads these by position


def test_an_old_run_directory_still_reads_and_gives_no_conclusion(tmp_path):
    d = tmp_path / "old"
    d.mkdir()
    (d / "gpu.csv").write_text("600, 2400, 395.0, 61\n20000, 2400, 395.0, 62\n")  # before this change: 4 columns
    s = U.summarize(d, {"gpu_used_before_mib": 600})
    assert s["samples"] == 2 and s["gpu_busy"] is None and s["mem_busy"] is None and s["pcie_samples"] == 0
    r = U.rules(s, None, "serve")
    levels = {a["key"]: a["level"] for a in r["answers"]}
    assert levels["host"] == levels["memory"] == levels["pcie"] == U.UNKNOWN
    assert levels["free"] == U.UNKNOWN  # no memory.total: no machine record given either
    assert U.summarize(d, {}, {"gpu": {"memory.total [MiB]": "32607"}})["mem_free_gib"] == pytest.approx(
        (32607 - 20000) / 1024
    )


def test_values_a_board_does_not_report_are_none(tmp_path):
    t = time.time()
    rows = [sample(t + i / 2, 20000, "[N/A]", "[N/A]") for i in range(8)]
    write_run(tmp_path, rows)
    s = U.summarize(tmp_path, {})
    assert s["gpu_busy"] is None and s["thermal_share"] is None and s["power_cap_share"] == 0.0


def test_pcie_rates_and_dmon_formats(tmp_path):
    assert U.pcie_gbps(5, 16) == pytest.approx(32 * 128 / 130 / 8 * 16)  # 63.0 GB/s
    assert U.pcie_gbps(3, 8) == pytest.approx(8 * 128 / 130)
    assert U.pcie_gbps(1, 1) == pytest.approx(0.25)
    assert U.pcie_gbps("[N/A]", 16) is None and U.pcie_gbps(7, 16) is None
    (tmp_path / U.PCIE_FILE).write_text(
        "#Date       Time        gpu  rxpci  txpci\n#YYYYMMDD   HH:MM:SS    Idx   MB/s   MB/s\n"
        " 20261223   10:00:00      0    100     20\n 20261223   10:00:01      0    300     40\n garbage\n"
    )
    assert U.read_pcie(tmp_path) == [{"rx": 100.0, "tx": 20.0}, {"rx": 300.0, "tx": 40.0}]


# -- the window ------------------------------------------------------------------------------------------------


def test_serve_window_is_the_client_time(tmp_path):
    t = 1_800_000_000.0
    rows = [sample(t + i, 20000 if i >= 2 else 600, 90 if 3 <= i <= 8 else 0, 50) for i in range(12)]
    write_run(tmp_path, rows)
    s = U.summarize(tmp_path, {"load_window": [t + 3, t + 8]})
    assert s["window_samples"] == 6 and s["gpu_busy"] == pytest.approx(0.9)
    assert s["window_rule"] == "客户端运行期间的采样"


def test_command_window_starts_at_90_percent_of_the_peak_and_ends_at_the_last_kernel(tmp_path):
    mib = [600, 5000, 15000, 19500, 20000, 20000, 20000, 20000, 2000]
    util = [0, 0, 10, 80, 100, 60, 0, 0, 0]
    write_run(tmp_path, [sample(1e9 + i, m, u, 20) for i, (m, u) in enumerate(zip(mib, util))])
    s = U.summarize(tmp_path, {"gpu_used_before_mib": 600})
    # 90% of the way from 600 to 20000 MiB is 18060 MiB: samples 3..5 (the last kernel is at 5)
    assert s["window_samples"] == 3
    assert s["gpu_busy"] == pytest.approx((80 + 100 + 60) / 300)
    assert s["mem_peak_mib"] == 20000


def test_summary_arithmetic(tmp_path):
    t = 1e9
    watts = [380, 390, 400, 398, 360, 395, 399, 401]
    caps = [False, True, True, False, False, True, True, True]
    rows = [sample(t + i, 30000, 100, 20 + i, watts[i], caps[i]) for i in range(8)]
    write_run(tmp_path, rows, pcie=[(1000, 200), (3000, 100), (2000, 50000)])
    s = U.summarize(tmp_path, {"load_window": [t, t + 10]})
    assert s["watts"] == sorted(watts)[3] / 2 + sorted(watts)[4] / 2
    assert s["power_ratio"] == pytest.approx(s["watts"] / 400)
    assert s["power_cap_share"] == pytest.approx(5 / 8)
    assert s["mem_busy"] == pytest.approx(sum(20 + i for i in range(8)) / 8 / 100)
    assert s["mem_free_share"] == pytest.approx((32607 - 30000) / 32607)
    assert (s["pcie_rx_mbs"], s["pcie_tx_mbs"], s["pcie_max_mbs"]) == (2000, 200, 50000)
    assert s["pcie_link"] == "Gen5 x16"


# -- the nsys timeline -----------------------------------------------------------------------------------------


def oracle(kernels, copies):
    """Brute force on a 1-ns grid: busy, idle and copy-only time, and the gaps between busy stretches."""
    t0, t1 = min(a for a, _ in kernels), max(b for _, b in kernels)
    busy = [False] * (t1 - t0)
    copy = [False] * (t1 - t0)
    for a, b in kernels:
        for i in range(a - t0, b - t0):
            busy[i] = True
    for a, b in copies:
        for i in range(max(a, t0) - t0, min(b, t1) - t0):
            copy[i] = True
    gaps, run = [], 0
    for x in busy:
        if x:
            if run:
                gaps.append(run)
            run = 0
        else:
            run += 1
    span = t1 - t0
    return {"busy": sum(busy) / span, "copy_only": sum(c and not k for c, k in zip(copy, busy)) / span, "gaps": gaps}


@pytest.mark.parametrize("seed", range(8))
def test_timeline_matches_the_oracle(seed):
    r = random.Random(seed)
    kernels, t = [], 0
    for _ in range(40):  # two streams: overlapping kernels
        t += r.choice([0, 3, 50, 400, 2000])
        d = r.randint(1, 300)
        kernels.append((t, t + d))
        if r.random() < 0.3:
            kernels.append((t + r.randint(0, d), t + d + r.randint(1, 100)))
        t += d
    copies = [(r.randint(-50, t), 0) for _ in range(10)]
    copies = [(a, a + r.randint(1, 500)) for a, _ in copies]
    got = U.timeline(kernels, copies)
    want = oracle(kernels, copies)
    assert got["busy_share"] == pytest.approx(want["busy"], abs=1e-12)
    assert got["idle_share"] == pytest.approx(1 - want["busy"], abs=1e-12)
    assert got["copy_only_share"] == pytest.approx(want["copy_only"], abs=1e-12)
    assert got["gaps"] == len(want["gaps"])
    if want["gaps"]:
        assert got["gap_max_ms"] == pytest.approx(max(want["gaps"]) / 1e6)


def test_kernel_trace_csv_with_and_without_quotes_and_a_preamble():
    text = (
        "Generating SQLite file profile.sqlite\nProcessing [profile.sqlite] with [cuda_gpu_trace.py]...\n"
        '"Start (ns)","Duration (ns)","CorrId","GrdX","Name"\n'
        '1000,500,1,1,"gemm_kernel"\n2000,100,2,,"[CUDA memcpy Host-to-Device]"\n3000,250,3,1,"rmsnorm"\n'
        'bad,row,4,1,"x"\n'
    )
    k, c = U.read_kernel_trace(text)
    assert k == [(1000, 1500), (3000, 3250)] and c == [(2000, 2100)]
    assert U.read_kernel_trace("no table here") == ([], [])
    assert U.timeline([], []) is None
    tl = U.timeline(k, c)
    assert tl["idle_share"] == pytest.approx(1500 / 2250) and tl["copy_only_share"] == pytest.approx(100 / 2250)


def test_gpu_metrics_from_an_nsys_sqlite_export(tmp_path):
    db = tmp_path / "profile.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE TARGET_INFO_GPU_METRICS (typeId INT, metricId INT, metricName TEXT)")
    con.execute("CREATE TABLE GPU_METRICS (typeId INT, timestamp INT, value INT, metricId INT)")
    con.executemany(
        "INSERT INTO TARGET_INFO_GPU_METRICS VALUES (1, ?, ?)",
        [
            (1, "DRAM Read Bandwidth [Throughput %]"),
            (2, "DRAM Write Bandwidth [Throughput %]"),
            (3, "SMs Active [Throughput %]"),
            (4, "PCIe RX Throughput [Throughput %]"),
        ],
    )
    con.executemany(
        "INSERT INTO GPU_METRICS VALUES (1, ?, ?, ?)",
        [(0, 60, 1), (1, 80, 1), (0, 10, 2), (1, 20, 2), (0, 90, 3), (0, 5, 4)],
    )
    con.commit()
    con.close()
    m = U.read_gpu_metrics(db)
    assert m["dram_read"] == pytest.approx(0.70) and m["dram_write"] == pytest.approx(0.15)
    # timestamp 1 has no SM activity: it counts in the window mean, not in the busy mean the rules use
    assert m["dram_window"] == pytest.approx(0.85) and m["dram"] == pytest.approx(0.70)
    assert m["busy_samples"] == pytest.approx(0.5) and m["dram_basis"] == "busy"
    assert m["sm_active"] == pytest.approx(0.90)
    assert U.read_gpu_metrics(tmp_path / "missing.sqlite") is None
    other = tmp_path / "other.sqlite"
    sqlite3.connect(other).close()
    assert U.read_gpu_metrics(other) is None  # an export without GPU metrics


def _metrics_db(path, rows, names):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE TARGET_INFO_GPU_METRICS (typeId INT, metricId INT, metricName TEXT)")
    con.execute("CREATE TABLE GPU_METRICS (typeId INT, timestamp INT, value INT, metricId INT)")
    con.executemany("INSERT INTO TARGET_INFO_GPU_METRICS VALUES (1, ?, ?)", names)
    con.executemany("INSERT INTO GPU_METRICS VALUES (1, ?, ?, ?)", rows)
    con.commit()
    con.close()
    return path


def test_dram_bandwidth_is_averaged_over_the_busy_samples_only(tmp_path):
    # A decode row: 90% of peak DRAM (read 80 + write 10) while kernels run, 25% of the window with no kernel.
    names = [
        (1, "DRAM Read Bandwidth [Throughput %]"),
        (2, "DRAM Write Bandwidth [Throughput %]"),
        (3, "GR Active [Throughput %]"),
        (4, "SMs Active [Throughput %]"),
    ]
    rows = []
    for ts in range(100):
        busy = ts % 4 != 3
        rows += [
            (ts, 80 if busy else 0, 1),
            (ts, 10 if busy else 0, 2),
            (ts, 100 if busy else 0, 3),
            (ts, 60 if busy else 0, 4),
        ]
    m = U.read_gpu_metrics(_metrics_db(tmp_path / "p.sqlite", rows, names))
    assert m["dram"] == pytest.approx(0.90) and m["dram_window"] == pytest.approx(0.675)
    assert m["busy_samples"] == pytest.approx(0.75)
    lv, why = U.memory_bound(base_summary(), {"metrics": m})
    assert lv == "yes" and "90%" in why and "整个窗口平均" in why  # the window mean (0.675) alone says "partly"
    r = U.rules(base_summary(), {"metrics": m}, "serve")
    assert U.NEXT[("memory", None)] in r["next"]
    # without an activity metric the window mean is used and the text says so
    no_act = [x for x in rows if x[2] in (1, 2)]
    m2 = U.read_gpu_metrics(_metrics_db(tmp_path / "q.sqlite", no_act, names[:2]))
    assert m2["dram_basis"] == "window" and m2["dram"] == pytest.approx(0.675)
    lv, why = U.memory_bound(base_summary(), {"metrics": m2})
    assert lv == "partly" and "整个采集窗口" in why
    # a collection without any kernel: 0 busy samples, DRAM 0
    idle = [(ts, 0, i) for ts in range(10) for i in (1, 2, 3)]
    m3 = U.read_gpu_metrics(_metrics_db(tmp_path / "r.sqlite", idle, names[:3]))
    assert m3["dram"] == 0.0 and m3["busy_samples"] == 0.0


def test_timeline_is_linear_in_kernels_and_copies():
    r = random.Random(7)
    kernels, t = [], 0
    for _ in range(200_000):
        t += r.randint(1000, 20000)
        d = r.randint(2000, 50000)
        kernels.append((t, t + d))
        t += d
    copies = sorted((a, a + 3000) for a in (r.randint(0, t) for _ in range(5000)))
    t0 = time.perf_counter()
    tl = U.timeline(kernels, copies)
    took = time.perf_counter() - t0
    assert took < 10.0, took  # the old per-copy scan over every busy interval: about 1e9 steps here, minutes
    assert 0.0 <= tl["copy_only_share"] <= tl["idle_share"]


@pytest.mark.parametrize("seed", range(8))
def test_copy_only_time_with_long_copies_matches_the_oracle(seed):
    # copies that span several kernels and gaps, overlap each other and stick out of the kernel span
    r = random.Random(100 + seed)
    kernels, t = [], 0
    for _ in range(30):
        t += r.choice([0, 5, 80, 600])
        d = r.randint(1, 200)
        kernels.append((t, t + d))
        if r.random() < 0.3:
            kernels.append((t + r.randint(0, d), t + d + r.randint(1, 100)))
        t += d
    copies = []
    for _ in range(25):
        a = r.randint(-300, t + 300)
        copies.append((a, a + r.randint(1, 1500)))
    got = U.timeline(kernels, copies)
    assert got["copy_only_share"] == pytest.approx(oracle(kernels, copies)["copy_only"], abs=1e-12)


# -- the rules -------------------------------------------------------------------------------------------------


def base_summary(**kw):
    s = {
        "samples": 20,
        "window_samples": 20,
        "gpu_busy": 0.99,
        "mem_busy": 0.10,
        "watts": 300.0,
        "power_limit_w": 400.0,
        "power_ratio": 0.75,
        "power_cap_share": 0.0,
        "sm_mhz": 2800,
        "sm_max_mhz": 3090,
        "mem_peak_mib": 30000,
        "mem_total_mib": 32607,
        "mem_free_gib": 2.5,
        "mem_free_share": 0.08,
        "pcie_samples": 10,
        "pcie_rx_mbs": 100,
        "pcie_tx_mbs": 50,
        "pcie_max_mbs": 200,
        "pcie_link_gbps": 63.0,
        "pcie_link": "Gen5 x16",
    }
    s.update(kw)
    return s


def level(r, key):
    return next(a["level"] for a in r["answers"] if a["key"] == key)


@pytest.mark.parametrize(
    "busy,want", [(0.99, "no"), (0.951, "no"), (0.95, "partly"), (0.81, "partly"), (0.80, "yes"), (0.3, "yes")]
)
def test_host_wait_thresholds_from_nvidia_smi(busy, want):
    assert level(U.rules(base_summary(gpu_busy=busy), None, "train"), "host") == want


def test_host_wait_prefers_the_timeline_and_needs_enough_samples():
    tl = {
        "idle_share": 0.3,
        "gaps": 10,
        "gap_median_us": 5.0,
        "gap_max_ms": 3.0,
        "long_gap_share": 0.8,
        "short_gap_share": 0.1,
    }
    r = U.rules(base_summary(gpu_busy=1.0), {"timeline": tl}, "grpo")
    assert level(r, "host") == "yes" and "nsys" in r["answers"][0]["why"]
    assert any("T104" in n for n in r["next"]) and any("长空隙" in n for n in r["next"])
    short = dict(tl, long_gap_share=0.1, short_gap_share=0.7)
    assert any("短空隙" in n for n in U.rules(base_summary(), {"timeline": short}, "serve")["next"])
    assert (
        level(U.rules(base_summary(window_samples=U.MIN_SAMPLES - 1, gpu_busy=0.1), None, "train"), "host") == "unknown"
    )


@pytest.mark.parametrize(
    "memu,metrics,want",
    [
        (0.10, None, "no"),
        (0.29, None, "no"),
        (0.30, None, "unknown"),
        (0.95, None, "unknown"),
        (None, None, "unknown"),
        (0.95, {"dram": 0.70}, "yes"),
        (0.95, {"dram": 0.55}, "partly"),
        (0.05, {"dram": 0.39}, "no"),
    ],
)
def test_memory_bus_is_concluded_only_from_bandwidth_or_a_low_busy_time(memu, metrics, want):
    prof = {"metrics": metrics} if metrics else None
    r = U.rules(base_summary(mem_busy=memu), prof, "serve")
    assert level(r, "memory") == want
    assert any("更多忙碌的 SM 帮不上" in n for n in r["next"]) == (want == "yes")


@pytest.mark.parametrize(
    "ratio,cap,want",
    [
        (0.75, 0.0, "no"),
        (0.84, 0.04, "no"),
        (0.90, 0.0, "partly"),
        (0.80, 0.10, "partly"),
        (0.95, 0.0, "yes"),
        (0.5, 0.2, "yes"),
        (None, None, "unknown"),
        (0.99, None, "yes"),
    ],
)
def test_power_limit_thresholds(ratio, cap, want):
    s = base_summary(power_ratio=ratio, power_cap_share=cap, watts=None if ratio is None else 400 * ratio)
    assert level(U.rules(s, None, "train"), "power") == want


@pytest.mark.parametrize("family,needle", [("serve", "--max-num-seqs"), ("train", "T93"), ("grpo", "T94")])
def test_empty_memory_suggests_the_family_setting(family, needle):
    r = U.rules(base_summary(mem_free_share=0.25, mem_free_gib=8.0), None, family)
    assert level(r, "free") == "yes" and any(needle in n for n in r["next"])
    assert level(U.rules(base_summary(mem_free_share=0.2499), None, family), "free") == "no"


def test_pcie_near_the_link_rate():
    s = base_summary(pcie_max_mbs=0.7 * 63.0 * 1000)
    assert level(U.rules(s, None, "train"), "pcie") == "yes"
    assert level(U.rules(base_summary(pcie_link_gbps=None), None, "train"), "pcie") == "unknown"


def test_no_rule_holding_is_no_conclusion_and_no_samples_say_so():
    r = U.rules(base_summary(), None, "train")
    assert r["next"] == [] and r["none"].startswith("没有结论")
    assert U.rules(None, None, "train")["answers"] == [] and U.rules({"samples": 0}, None, "x")["none"]


def test_aggregate_takes_medians():
    a = U.aggregate(
        [
            {"samples": 4, "gpu_busy": 0.5, "pcie_link": "Gen5 x16"},
            {"samples": 6, "gpu_busy": 0.9, "pcie_link": None},
            {"samples": 0},
            None,
        ]
    )
    assert a == {"runs": 2, "samples": 5, "gpu_busy": pytest.approx(0.7), "pcie_link": "Gen5 x16"}
    assert U.aggregate([None, {"samples": 0}]) is None


# -- the page --------------------------------------------------------------------------------------------------


def test_page_section_absent_without_rows_and_marked_synthetic():
    assert SEC.utilization({}) == "" and SEC.utilization({"utilization": {"rows": []}}) == ""
    s = base_summary(gpu_busy=0.5)
    row = {
        "id": "ALL-x",
        "title": "t <b>",
        "family": "train",
        "sides": {
            "A": {"summary": {**s, "runs": 2}, "profile": None, "rules": U.rules(s, None, "train")},
            "B": {"summary": None, "profile": None, "rules": U.rules(None, None, "train")},
        },
    }
    html = SEC.utilization({"synthetic": True, "utilization": {"rows": [row], "profile_mode": "off"}})
    assert "卡用得多满" in html and "合成" in html and "t &lt;b&gt;" in html
    assert "主机来不及发 kernel" in html and "没有采样" in html and "--profile timeline" in html


@pytest.mark.parametrize("questions", [True, False])  # results.json with the question list, and an older one
def test_page_shows_side_b_when_side_a_has_no_samples(questions):
    b = base_summary(gpu_busy=0.5, mem_free_gib=21.0, mem_free_share=0.69, runs=2)
    row = {
        "id": "ALL-x",
        "title": "t",
        "family": "train",
        "sides": {
            "A": {"summary": None, "profile": {"error": "nsys 没有写出报告"}, "rules": U.rules(None, None, "train")},
            "B": {"summary": b, "profile": None, "rules": U.rules(b, None, "train")},
        },
    }
    block = {"rows": [row], "profile_mode": "timeline"}
    if questions:
        block["questions"] = [list(q) for q in U.QUESTIONS]
    html = SEC.utilization({"utilization": block})
    assert "util-t" in html and html.count("<tr><th>") == 1 + len(U.QUESTIONS)  # the head row and one per question
    for _, q in U.QUESTIONS:
        assert q in html
    assert "50%" in html  # B's host-wait answer
    assert html.count('<b class="lv lv-unknown">—</b>') == len(U.QUESTIONS)  # A's cells say why they are empty


# -- end to end on the fake tools ------------------------------------------------------------------------------


PORT = str(random.Random().randint(20000, 40000))  # the fake servers of other card test runs use the default ports


def quick(out: Path, *extra: str) -> int:
    return cli.main(
        [
            "--root",
            str(ROOT),
            "run",
            "--quick",
            "--dry-run",
            "--out",
            str(out),
            "--gpu",
            "0",
            "--port",
            PORT,
            "--ids",
            "ALL-kv-q8b-w8",
            *extra,
        ]
    )


def test_quick_session_with_profile_and_resume(tmp_path):
    out = tmp_path / "q"
    assert quick(out) == 0
    res = json.loads((out / "results.json").read_text())
    (row,) = res["utilization"]["rows"]
    assert res["utilization"]["profile_mode"] == "off"
    assert set(row["sides"]) == {"A", "B"} and row["family"] == "serve"
    assert row["sides"]["A"]["summary"]["gpu_busy"] is not None and row["sides"]["A"]["profile"] is None
    assert not list((out / "runs").glob("profile_*"))
    speed = sorted(p.name for p in (out / "runs").glob("speed_*"))
    mtimes = {p: (out / "runs" / p / "run.json").stat().st_mtime for p in speed}
    # resumed with --profile: the measured runs are kept, only the profile runs are added
    assert quick(out, "--profile", "timeline") == 0
    assert {p: (out / "runs" / p / "run.json").stat().st_mtime for p in speed} == mtimes
    res = json.loads((out / "results.json").read_text())
    (row,) = res["utilization"]["rows"]
    assert res["utilization"]["profile_mode"] == "timeline"
    for side in "AB":
        tl = row["sides"][side]["profile"]["timeline"]
        assert tl["kernels"] == 400 and 0 < tl["idle_share"] < 1
        assert "nsys" in row["sides"][side]["rules"]["answers"][0]["why"]
    page = (out / "index.html").read_text()
    assert 'id="utilization"' in page and "合成" in page
    # the speed analysis did not take the profile runs
    exp = next(x for x in res["experiments"] if x["id"] == "ALL-kv-q8b-w8")
    # (its KV capacity is a count without spread, judged by the exact test, stats.separation_p: alone in its
    # session the row's level is 0.08 / 2 deciding looks = 0.04 a look on average; the look at four runs a side gets
    # 20 % of 0.08 = 0.016, which p = 2/70 does not reach, the last look 0.064, which six a side reach, p = 2/924)
    assert abs(res["alpha"] - 0.04) < 1e-12 and exp["speed"]["runs"] == len(speed) == 12


def test_counters_base_is_the_sampler_of_before(tmp_path):
    out = tmp_path / "b"
    assert quick(out, "--counters", "base") == 0
    runs = sorted((out / "runs").glob("speed_*"))
    assert runs
    for d in runs:
        assert (d / U.FIELDS_FILE).read_text().split() == list(U.BASE_FIELDS)  # the four columns, nothing probed
        assert not (d / U.PCIE_FILE).exists()  # no dmon process
        assert json.loads((d / "run.json").read_text())["counters"] == "base"
        assert all(len(line.split(",")) == 4 for line in (d / "gpu.csv").read_text().splitlines() if line.strip())
    journal = json.loads((out / "state.json").read_text())
    assert journal["sessions"][-1]["counters"] == "base"
    res = json.loads((out / "results.json").read_text())
    (row,) = res["utilization"]["rows"]
    lv = {a["key"]: a["level"] for a in row["sides"]["A"]["rules"]["answers"]}
    assert lv["host"] == "unknown" and lv["pcie"] == "unknown"  # what the extra fields answer is not guessed


def test_profile_without_nsys_is_skipped(tmp_path):
    from surogate_card import session as SS

    sess = SimpleNamespace(runner=SimpleNamespace(tools={"nsys": None}), skipped={})
    e = SimpleNamespace(mode="ab", id="ALL-x")
    SS.Session.profile_runs(sess, e)
    assert sess.skipped == {"profile:ALL-x": "缺少工具 nsys"}


def test_page_of_an_old_results_file_without_the_section_renders():
    res = json.loads(json.dumps({"experiments": [], "machine": {}, "combined": {}, "best_env": ""}))
    assert 'id="utilization"' not in render(res)


def test_full_session_has_the_section_and_ignores_profile(tmp_path):
    out = tmp_path / "full"
    code = cli.main(
        [
            "--root",
            str(ROOT),
            "run",
            "--dry-run",
            "--out",
            str(out),
            "--gpu",
            "0",
            "--port",
            PORT,
            "--repeats",
            "2",
            "--ids",
            "T67-q8b-w8",
            "--profile",
            "timeline",
        ]
    )
    assert code == 0
    res = json.loads((out / "results.json").read_text())
    (row,) = res["utilization"]["rows"]
    assert row["id"] == "T67-q8b-w8" and not row["all_on"]
    assert res["utilization"]["profile_mode"] == "off"  # the profile step belongs to the quick rows only
    assert not list((out / "runs").glob("profile_*"))
    assert row["sides"]["B"]["rules"]["answers"]
