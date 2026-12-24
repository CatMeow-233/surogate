"""How fully a run used the card: counters sampled during every run, an optional nsys timeline, and the rules
that turn them into answers (the "卡用得多满" section of the page).

What each counter really says (NVML, as nvidia-smi reports it):

- utilization.gpu: the share of the last sample period (1/6 s to 1 s, by product) in which at least one kernel was
  running. 100% means "some kernel was always on the card", not "the SMs were full": one small kernel on one SM
  counts the same as a full grid. 100 - utilization.gpu is therefore an estimate of the time with no kernel at all,
  at the resolution of the sample period.
- utilization.memory: the share of the sample period in which device memory was being read or written. It is a
  time share, not a share of the 1.79 TB/s: a kernel that streams at a tenth of the bandwidth all the time reads
  100%. A low value proves the bus was not the limit; a high one does not prove that it was.
- clocks.sm against clocks.max.sm, power.draw against enforced.power.limit and the clock event reasons
  (sw_power_cap: the driver lowered the clocks to stay under the power limit; hw_slowdown, sw_thermal_slowdown).
- memory.used against memory.total: what stayed empty at the peak.
- PCIe rx/tx (nvidia-smi dmon -s t, MB/s, one sample a second) against the link's raw rate.

Sampling cost (an estimate, not measured): the sampler of before already ran one `nvidia-smi --query-gpu ...
-lms 500` process with four fields; now the same process asks up to 16 fields per 0.5 s, and one more process,
`nvidia-smi dmon -s t -d 1`, reads PCIe once a second, plus a probe of 12 one-field queries once per `fork/dev card`
process. Every query is driver calls on a host CPU core, nothing is launched on the card, and both sides of every A/B
row run under the same sampler, so verdicts compare like with like. Whether the extra host work moves a host-bound
row (1-user decode, GRPO) is what the catalog entry CARD-counters measures; `fork/dev card run --counters base`
restores the sampler of before (four fields, no dmon, no probe; the page then answers only the power and memory
questions from what those fields give).

The optional profile (fork/dev card run --quick --profile timeline|metrics) is one more run per side of each
quick row under nsys (CUDA trace only; `metrics` adds nsys GPU metrics sampling for DRAM bandwidth). Its timeline
gives the share of the window without any kernel and the gaps between kernels; its numbers are never mixed into the
speed and memory results (the profiler slows the run).

Every function takes plain dicts and file paths; rules() is what the page shows, and its thresholds are the
constants below. A missing counter gives "不能判断", never a guess.
"""

from __future__ import annotations

import csv
import io
import re
import sqlite3
import statistics
from datetime import datetime
from pathlib import Path

# The sampler's first four columns stay as they always were (memory.used, clocks.sm, power.draw, temperature.gpu):
# readers.gpu_samples reads them by position. The extras follow, each only if this nvidia-smi accepts it; the
# accepted list is written next to the samples (gpu-fields.txt), so old run directories keep reading.
BASE_FIELDS = ("memory.used", "clocks.sm", "power.draw", "temperature.gpu")
EXTRA_FIELDS = (
    "timestamp",
    "utilization.gpu",
    "utilization.memory",
    "enforced.power.limit",
    "power.limit",
    "clocks.max.sm",
    "memory.total",
    "clocks_throttle_reasons.sw_power_cap",
    "clocks_throttle_reasons.hw_slowdown",
    "clocks_throttle_reasons.sw_thermal_slowdown",
    "pcie.link.gen.current",
    "pcie.link.width.current",
)
FIELDS_FILE = "gpu-fields.txt"
PCIE_FILE = "pcie.txt"
SAMPLE_MS = 500

# Thresholds of the rules (shares are 0..1).
HOST_WAIT_YES = 0.20  # at least this share of the window without a kernel: the card waited for the host
HOST_WAIT_NO = 0.05
MIN_SAMPLES = 6  # fewer samples in the window: no conclusion from nvidia-smi
MEM_BUSY_NO = 0.30  # memory read or written less than this share of the time: the bus was not the limit
DRAM_YES = 0.70  # nsys GPU metrics: DRAM bandwidth share (of peak), mean over the samples with the card busy
DRAM_NO = 0.40
POWER_CAP_YES = 0.20  # share of samples with sw_power_cap active
POWER_CAP_NO = 0.05
POWER_NEAR = 0.95  # median draw at this share of the limit or more counts as at the limit
POWER_FAR = 0.85
FREE_MUCH = 0.25  # this share of the card's memory empty at the peak
PCIE_HIGH = 0.70  # of the link's raw rate in one direction
LONG_GAP_NS = 1_000_000  # gaps of 1 ms or more: the host was busy elsewhere (Python, a sync, I/O)
SHORT_GAP_NS = 10_000  # gaps under 10 us: launch overhead between back-to-back kernels

PCIE_GTS = {1: 2.5, 2: 5.0, 3: 8.0, 4: 16.0, 5: 32.0, 6: 64.0}


def pcie_gbps(gen, width) -> float | None:
    """Raw rate of one direction of the link in GB/s (line encoding removed, no protocol overhead)."""
    try:
        g, w = int(float(gen)), int(float(width))
    except (TypeError, ValueError):
        return None
    if g not in PCIE_GTS or w <= 0:
        return None
    enc = 0.8 if g <= 2 else (242 / 256 if g >= 6 else 128 / 130)
    return PCIE_GTS[g] * enc / 8 * w


# -- probing and sampling ---------------------------------------------------------------------------------------


def probe_fields(run) -> list[str]:
    """The extra fields this nvidia-smi accepts; `run(args) -> (code, text)` runs nvidia-smi with args."""
    ok = []
    for f in EXTRA_FIELDS:
        code, text = run([f"--query-gpu={f}", "--format=csv,noheader,nounits"])
        if code == 0 and text.strip() and "not a valid field" not in text.lower():
            ok.append(f)
    return ok


def query_fields(extras: list[str]) -> list[str]:
    return list(BASE_FIELDS) + [f for f in extras if f in EXTRA_FIELDS]


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        pass
    # "575.00 W": a value recorded with its unit
    m = re.match(r"\s*(-?\d+(?:\.\d+)?)\s*[A-Za-z%]+\s*$", x) if isinstance(x, str) else None
    return float(m.group(1)) if m else None


def _when(x):
    for fmt in ("%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.strptime(x.strip(), fmt).timestamp()
        except (AttributeError, ValueError):
            continue
    return None


def read_samples(run_dir: Path) -> list[dict]:
    """Every sample of a run with every column the sampler wrote (old runs: the first four only)."""
    p = run_dir / "gpu.csv"
    if not p.exists():
        return []
    fp = run_dir / FIELDS_FILE
    names = fp.read_text(encoding="utf-8").split() if fp.exists() else list(BASE_FIELDS)
    out = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < len(BASE_FIELDS) or _num(parts[0]) is None:
            continue
        s = {}
        for name, raw in zip(names, parts):
            if name == "timestamp":
                s[name] = _when(raw)
            elif name.startswith("clocks_throttle_reasons."):
                s[name] = None if raw.startswith("[") or raw in ("N/A", "") else (raw.lower() == "active")
            else:
                s[name] = _num(raw)
        out.append(s)
    return out


def read_pcie(run_dir: Path) -> list[dict]:
    """nvidia-smi dmon -s t lines: '# gpu rxpci txpci' header, then 'idx rx tx' in MB/s (dmon may add a date/time)."""
    p = run_dir / PCIE_FILE
    if not p.exists():
        return []
    cols, out = None, []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("#"):
            words = line[1:].split()
            if "rxpci" in words:
                cols = words
            continue
        if cols is None:
            continue
        vals = line.split()
        if len(vals) != len(cols):
            continue
        row = dict(zip(cols, vals))
        rx, tx = _num(row.get("rxpci")), _num(row.get("txpci"))
        if rx is not None and tx is not None:
            out.append({"rx": rx, "tx": tx})
    return out


# -- one run ---------------------------------------------------------------------------------------------------


def window(samples: list[dict], rec: dict) -> tuple[list[dict], str]:
    """The samples of the run's working phase, and the rule that chose them.

    serve: the samples between the first client's start and the last client's end (rec["load_window"]).
    command: from the first sample with memory at 90% of the run's peak or more onwards, cut after the last sample
    with any kernel (utilization.gpu > 0): start-up and the tail are not part of the work.
    """
    lw = rec.get("load_window")
    if lw and samples and all(s.get("timestamp") is not None for s in samples):
        t0, t1 = lw
        return [s for s in samples if t0 <= s["timestamp"] <= t1], "客户端运行期间的采样"
    if not samples:
        return [], "没有采样"
    peak = max(s["memory.used"] for s in samples)
    base = float(rec.get("gpu_used_before_mib") or 0.0)
    level = base + 0.9 * (peak - base)
    start = next(i for i, s in enumerate(samples) if s["memory.used"] >= level)
    rest = samples[start:]
    if any(s.get("utilization.gpu") is not None for s in rest):
        busy = [i for i, s in enumerate(rest) if (s.get("utilization.gpu") or 0) > 0]
        rest = rest[: busy[-1] + 1] if busy else rest
    return rest, "显存达到峰值的 90% 之后、最后一次有 kernel 之前的采样"


def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _share(xs, pred):
    xs = [x for x in xs if x is not None]
    return sum(1 for x in xs if pred(x)) / len(xs) if xs else None


def summarize(run_dir: Path, rec: dict, machine: dict | None = None) -> dict:
    """The counters of one run over its working window (see window()); None for every counter not sampled."""
    samples = read_samples(run_dir)
    win, rule = window(samples, rec)
    g = (machine or {}).get("gpu") or {}
    s: dict = {"samples": len(samples), "window_samples": len(win), "window_rule": rule}
    util = [x.get("utilization.gpu") for x in win]
    memu = [x.get("utilization.memory") for x in win]
    s["gpu_busy"] = None if _mean(util) is None else _mean(util) / 100.0
    s["gpu_idle_samples"] = _share(util, lambda v: v == 0)
    s["mem_busy"] = None if _mean(memu) is None else _mean(memu) / 100.0
    s["sm_mhz"] = _median([x.get("clocks.sm") for x in win])
    s["sm_max_mhz"] = _median([x.get("clocks.max.sm") for x in win]) or _num(g.get("clocks.max.sm [MHz]"))
    s["watts"] = _median([x.get("power.draw") for x in win])
    limit = _median([x.get("enforced.power.limit") for x in win]) or _median([x.get("power.limit") for x in win])
    s["power_limit_w"] = limit or _num(g.get("power.limit [W]"))
    s["power_ratio"] = s["watts"] / s["power_limit_w"] if s["watts"] and s["power_limit_w"] else None
    s["power_cap_share"] = _share([x.get("clocks_throttle_reasons.sw_power_cap") for x in win], bool)
    s["hw_slowdown_share"] = _share([x.get("clocks_throttle_reasons.hw_slowdown") for x in win], bool)
    s["thermal_share"] = _share([x.get("clocks_throttle_reasons.sw_thermal_slowdown") for x in win], bool)
    s["mem_peak_mib"] = max((x["memory.used"] for x in samples), default=None)
    s["mem_total_mib"] = _median([x.get("memory.total") for x in samples]) or _num(g.get("memory.total [MiB]"))
    if s["mem_peak_mib"] is not None and s["mem_total_mib"]:
        s["mem_free_gib"] = (s["mem_total_mib"] - s["mem_peak_mib"]) / 1024.0
        s["mem_free_share"] = (s["mem_total_mib"] - s["mem_peak_mib"]) / s["mem_total_mib"]
    else:
        s["mem_free_gib"] = s["mem_free_share"] = None
    pcie = read_pcie(run_dir)
    s["pcie_samples"] = len(pcie)
    s["pcie_rx_mbs"] = _median([p["rx"] for p in pcie])
    s["pcie_tx_mbs"] = _median([p["tx"] for p in pcie])
    s["pcie_max_mbs"] = max((max(p["rx"], p["tx"]) for p in pcie), default=None)
    gen = _median([x.get("pcie.link.gen.current") for x in samples]) or g.get("pcie.link.gen.current")
    width = _median([x.get("pcie.link.width.current") for x in samples]) or g.get("pcie.link.width.current")
    s["pcie_link_gbps"] = pcie_gbps(gen, width)
    s["pcie_link"] = f"Gen{int(float(gen))} x{int(float(width))}" if s["pcie_link_gbps"] else None
    return s


# -- the nsys profile ------------------------------------------------------------------------------------------


def nsys_profile_args(kind: str, report: Path, metrics: bool, gpu: str, delay_s: float, duration_s: float) -> dict:
    """nsys arguments: `profile` in front of a command workload's argv; for a serve workload `launch` in front of
    the server and `start`/`stop` around its clients, so only the load is collected."""
    trace = ["--trace=cuda", "--sample=none", "--cpuctxsw=none"]
    output = ["--force-overwrite=true", "-o", str(report)]
    gm = [f"--gpu-metrics-devices={gpu or '0'}"] if metrics else []
    if kind == "command":
        return {
            "profile": [
                "profile",
                *trace,
                *output,
                *gm,
                f"--delay={int(delay_s)}",
                f"--duration={int(duration_s)}",
                "--kill=sigterm",
            ]
        }
    return {"launch": ["launch", *trace], "start": ["start", *output, *gm]}


def read_kernel_trace(text: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """`nsys stats --report cuda_gpu_trace --format csv` output -> (kernel intervals, copy/memset intervals) in ns."""
    lines = text.splitlines()
    head = next((i for i, ln in enumerate(lines) if ln.startswith('"Start') or ln.startswith("Start")), None)
    if head is None:
        return [], []
    kernels, copies = [], []
    for row in csv.DictReader(io.StringIO("\n".join(lines[head:]))):
        start = next((row[k] for k in row if k and k.startswith("Start")), None)
        dur = next((row[k] for k in row if k and k.startswith("Duration")), None)
        name = row.get("Name") or ""
        try:
            a, d = int(float(start)), int(float(dur))
        except (TypeError, ValueError):
            continue
        (copies if name.startswith("[CUDA mem") else kernels).append((a, a + d))
    return kernels, copies


def _union(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def timeline(kernels, copies) -> dict | None:
    """Busy and idle time of the card between the first and the last kernel; the gaps between kernels."""
    if not kernels:
        return None
    busy = _union(kernels)
    t0, t1 = busy[0][0], busy[-1][1]
    span = t1 - t0
    busy_ns = sum(b - a for a, b in busy)
    gaps = [busy[i + 1][0] - busy[i][1] for i in range(len(busy) - 1)]
    # Both lists are sorted, disjoint unions: one sweep, O(kernels + copies).
    copy_only, j = 0, 0
    for a, b in _union(copies):
        a, b = max(a, t0), min(b, t1)
        if b <= a:
            continue
        while j < len(busy) and busy[j][1] <= a:
            j += 1
        covered, k = 0, j
        while k < len(busy) and busy[k][0] < b:
            covered += min(b, busy[k][1]) - max(a, busy[k][0])
            k += 1
        copy_only += (b - a) - covered
    long_ns = sum(g for g in gaps if g >= LONG_GAP_NS)
    short_ns = sum(g for g in gaps if g < SHORT_GAP_NS)
    return {
        "kernels": len(kernels),
        "span_ms": span / 1e6,
        "busy_share": busy_ns / span if span else 1.0,
        "idle_share": 1 - busy_ns / span if span else 0.0,
        "copy_only_share": copy_only / span if span else 0.0,
        "gaps": len(gaps),
        "gap_median_us": statistics.median(gaps) / 1e3 if gaps else None,
        "gap_p90_us": sorted(gaps)[int(0.9 * (len(gaps) - 1))] / 1e3 if gaps else None,
        "gap_max_ms": max(gaps) / 1e6 if gaps else None,
        "long_gap_share": long_ns / (span - busy_ns) if span > busy_ns else 0.0,
        "short_gap_share": short_ns / (span - busy_ns) if span > busy_ns else 0.0,
    }


GPU_METRIC_PATTERNS = (
    ("dram_read", r"DRAM Read Bandwidth"),
    ("dram_write", r"DRAM Write Bandwidth"),
    ("sm_active", r"^SMs? Active"),
    ("gr_active", r"^GR Active"),
)


def read_gpu_metrics(sqlite_path: Path) -> dict | None:
    """DRAM bandwidth and SM activity (shares of peak) from an nsys sqlite export with GPU metrics, or None.

    GPU metrics are sampled over the whole collection, the time without any kernel included (0% DRAM there). The
    DRAM figure the rules use ("dram") is therefore the mean over the samples in which the card was busy (GR Active,
    else SMs Active, above 0 at that timestamp); "dram_window" is the plain mean over every sample and "busy_samples"
    the share of samples counted as busy. Without an activity metric "dram" falls back to the window mean and
    "dram_basis" says so.
    """
    if not sqlite_path.exists():
        return None
    try:
        con = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
        try:
            names = dict(con.execute("SELECT metricId, metricName FROM TARGET_INFO_GPU_METRICS").fetchall())
            series: dict[str, dict[int, float]] = {}
            for want, pat in GPU_METRIC_PATTERNS:
                ids = [i for i, n in names.items() if re.search(pat, n)]
                if not ids:
                    continue
                q = f"SELECT timestamp, value FROM GPU_METRICS WHERE metricId IN ({','.join('?' * len(ids))})"
                per_ts: dict[int, float] = {}
                for ts, v in con.execute(q, ids):
                    if v is not None:
                        per_ts[ts] = per_ts.get(ts, 0.0) + float(v) / 100.0
                if per_ts:
                    series[want] = per_ts
        finally:
            con.close()
    except sqlite3.Error:
        return None
    out: dict = {k: sum(v.values()) / len(v) for k, v in series.items()}
    dram_ts: dict[int, float] = {}
    for k in ("dram_read", "dram_write"):
        for ts, v in series.get(k, {}).items():
            dram_ts[ts] = dram_ts.get(ts, 0.0) + v
    if dram_ts:
        out["dram_window"] = sum(dram_ts.values()) / len(dram_ts)
        act = series.get("gr_active") or series.get("sm_active")
        busy = [v for ts, v in dram_ts.items() if act and act.get(ts, 0.0) > 0]
        if act and busy:
            out["dram"] = sum(busy) / len(busy)
            out["busy_samples"] = len(busy) / len(dram_ts)
            out["dram_basis"] = "busy"
        elif act:  # the card never ran a kernel in the collection
            out["dram"], out["busy_samples"], out["dram_basis"] = 0.0, 0.0, "busy"
        else:
            out["dram"], out["dram_basis"] = out["dram_window"], "window"
    return out or None


# -- the rules -------------------------------------------------------------------------------------------------

YES, PARTLY, NO, UNKNOWN = "yes", "partly", "no", "unknown"


def _pct(x) -> str:
    return f"{100 * x:.0f}%"


def host_wait(s: dict, prof: dict | None) -> tuple[str, str]:
    tl = (prof or {}).get("timeline")
    if tl:
        idle = round(tl["idle_share"], 9)
        why = (
            f"nsys：第一个到最后一个 kernel 之间 {_pct(idle)} 的时间卡上没有 kernel；空隙中位数 "
            f"{tl['gap_median_us']:.0f} µs，最长 {tl['gap_max_ms']:.1f} ms"
            if tl.get("gaps")
            else f"nsys：{_pct(idle)} 的时间卡上没有 kernel"
        )
    elif s.get("gpu_busy") is not None and s.get("window_samples", 0) >= MIN_SAMPLES:
        idle = round(1 - s["gpu_busy"], 9)
        why = (
            f"nvidia-smi：utilization.gpu 平均 {_pct(s['gpu_busy'])}，即约 {_pct(idle)} 的时间没有任何 kernel"
            "（采样周期 1/6–1 s 的粗估；100% 只说明一直有 kernel，不说明 SM 用满）"
        )
    else:
        return UNKNOWN, "不能判断：没有 utilization.gpu 或窗口内采样太少，也没有 nsys 时间线"
    level = YES if idle >= HOST_WAIT_YES else NO if idle < HOST_WAIT_NO else PARTLY
    return level, why


def memory_bound(s: dict, prof: dict | None) -> tuple[str, str]:
    m = (prof or {}).get("metrics") or {}
    if m.get("dram") is not None:
        d = m["dram"]
        level = YES if d >= DRAM_YES else NO if d < DRAM_NO else PARTLY
        if m.get("dram_basis") == "window":
            return level, (
                f"nsys GPU 指标：DRAM 读写带宽在整个采集窗口（空闲时间也算）平均为峰值的 {_pct(d)}"
                "；没有 GR/SM Active 指标，空闲时间把平均值拉低"
            )
        busy = m.get("busy_samples")
        return level, (
            f"nsys GPU 指标：卡上有 kernel 的采样中 DRAM 读写带宽平均为峰值的 {_pct(d)}"
            + (
                f"（占全部采样的 {_pct(busy)}；整个窗口平均 {_pct(m['dram_window'])}）"
                if busy is not None and m.get("dram_window") is not None
                else ""
            )
        )
    if s.get("mem_busy") is not None and s.get("window_samples", 0) >= MIN_SAMPLES and s["mem_busy"] < MEM_BUSY_NO:
        return NO, f"nvidia-smi：显存只有 {_pct(s['mem_busy'])} 的时间在读写，带宽不是限制"
    if s.get("mem_busy") is not None:
        return UNKNOWN, (
            f"不能判断：utilization.memory {_pct(s['mem_busy'])} 只是显存在读写的时间比例，不是带宽占用；"
            "要结论用 --profile metrics"
        )
    return UNKNOWN, "不能判断：没有 utilization.memory，也没有 GPU 指标"


def power_limited(s: dict) -> tuple[str, str]:
    cap, ratio = s.get("power_cap_share"), s.get("power_ratio")
    if cap is None and ratio is None:
        return UNKNOWN, "不能判断：没有功率读数"
    parts = []
    if ratio is not None:
        parts.append(f"功率中位数 {s['watts']:.0f} W，上限 {s['power_limit_w']:.0f} W（{_pct(ratio)}）")
    if cap is not None:
        parts.append(f"{_pct(cap)} 的采样中驱动因功率上限降频（sw_power_cap）")
    if s.get("sm_mhz") and s.get("sm_max_mhz"):
        parts.append(f"SM 时钟中位数 {s['sm_mhz']:.0f} / 最高 {s['sm_max_mhz']:.0f} MHz")
    yes = (cap is not None and cap >= POWER_CAP_YES) or (ratio is not None and ratio >= POWER_NEAR)
    no = (cap is None or cap < POWER_CAP_NO) and (ratio is None or ratio < POWER_FAR)
    return (YES if yes else NO if no else PARTLY), "；".join(parts)


def empty_memory(s: dict) -> tuple[str, str]:
    if s.get("mem_free_gib") is None:
        return UNKNOWN, "不能判断：没有显存总量或峰值"
    level = YES if s["mem_free_share"] >= FREE_MUCH else NO
    return level, (
        f"峰值 {s['mem_peak_mib'] / 1024:.1f} GiB / {s['mem_total_mib'] / 1024:.1f} GiB，"
        f"空着 {s['mem_free_gib']:.1f} GiB（{_pct(s['mem_free_share'])}）"
    )


def pcie(s: dict) -> tuple[str, str]:
    if not s.get("pcie_samples"):
        return UNKNOWN, "不能判断：没有 PCIe 采样（dmon）"
    text = (
        f"PCIe 收 {s['pcie_rx_mbs']:.0f} / 发 {s['pcie_tx_mbs']:.0f} MB/s（中位数），最高 {s['pcie_max_mbs']:.0f} MB/s"
    )
    if not s.get("pcie_link_gbps"):
        return UNKNOWN, text + "；链路速率未知"
    share = s["pcie_max_mbs"] / 1000.0 / s["pcie_link_gbps"]
    return (
        YES if share >= PCIE_HIGH else NO
    ), text + f"；{s['pcie_link']} 单向约 {s['pcie_link_gbps']:.0f} GB/s（最高时 {_pct(share)}）"


NEXT = {
    (
        "host",
        "serve",
    ): "主机来不及发 kernel：试更多并发（--max-num-seqs）；GGUF 解码试 T89（SUROGATE_FORK_SERVE_DECODE_PDL=1）",
    ("host", "train"): "主机来不及发 kernel：确认整步 CUDA graph 开着（use_cuda_graphs），试更大的 micro-batch",
    (
        "host",
        "grpo",
    ): "阶段之间卡在等：试 T104（SUROGATE_FORK_GRPO_HANDOFF=memory）、T105（SUROGATE_FORK_GRPO_STOP_SURPLUS=1）、"
    "T94（SUROGATE_FORK_COLOCATE_CONCURRENCY=auto）",
    ("long_gaps", None): "空隙多是 1 ms 以上的长空隙：主机在做别的事（Python、同步、读写文件），先看主机端",
    ("short_gaps", None): "空隙多是 10 µs 以下的短空隙：是启动开销，CUDA graph 或融合 kernel 能减少",
    ("memory", None): "显存带宽已满，更多忙碌的 SM 帮不上：只有少读写字节才更快（更低精度的权重或 KV、融合）",
    ("power", None): "功率上限压低了时钟：结果只对这个上限成立；试更高的上限（nvidia-smi -pl）再比较",
    ("free", "serve"): "显存空着很多：试更多 lane 或更大的 KV（--max-num-seqs、--kv-capacity）",
    ("free", "train"): "显存空着很多：试更大的 batch，或 recompute: auto（T93）少重算",
    ("free", "grpo"): "显存空着很多：试 T94（SUROGATE_FORK_COLOCATE_CONCURRENCY=auto）加 rollout 并发",
    ("pcie", None): "PCIe 接近上限：主机与卡之间的复制是限制（cpu_training、offload 一类）",
}

QUESTIONS = (
    ("host", "卡在等主机吗"),
    ("memory", "显存带宽是限制吗"),
    ("power", "到了功率上限吗"),
    ("free", "显存空着多少"),
    ("pcie", "PCIe 忙吗"),
)


def rules(s: dict | None, prof: dict | None, family: str) -> dict:
    """The answers for one side of one workload; family is serve, train or grpo."""
    if not s or not s.get("samples"):
        return {"answers": [], "next": [], "none": "没有采样：这次运行没有 nvidia-smi 读数（缺少工具或运行太短）"}
    answers = {
        "host": host_wait(s, prof),
        "memory": memory_bound(s, prof),
        "power": power_limited(s),
        "free": empty_memory(s),
        "pcie": pcie(s),
    }
    nxt = []
    if answers["host"][0] in (YES, PARTLY):
        nxt.append(NEXT[("host", family)])
        tl = (prof or {}).get("timeline") or {}
        if tl.get("long_gap_share", 0) >= 0.5:
            nxt.append(NEXT[("long_gaps", None)])
        elif tl.get("short_gap_share", 0) >= 0.5:
            nxt.append(NEXT[("short_gaps", None)])
    if answers["memory"][0] == YES:
        nxt.append(NEXT[("memory", None)])
    if answers["power"][0] == YES:
        nxt.append(NEXT[("power", None)])
    if answers["free"][0] == YES:
        nxt.append(NEXT[("free", family)])
    if answers["pcie"][0] == YES:
        nxt.append(NEXT[("pcie", None)])
    return {
        "answers": [{"key": k, "question": q, "level": answers[k][0], "why": answers[k][1]} for k, q in QUESTIONS],
        "next": nxt,
        "none": None if nxt else "没有结论：没有一条规则成立（或数据不够），不建议改设置",
    }


# -- the page's data -------------------------------------------------------------------------------------------


def aggregate(summaries: list[dict]) -> dict | None:
    """Several runs of one side: the median of every number, the first value of every other field."""
    summaries = [s for s in summaries if s and s.get("samples")]
    if not summaries:
        return None
    out: dict = {"runs": len(summaries)}
    for k in summaries[0]:
        vals = [s.get(k) for s in summaries if s.get(k) is not None]
        if not vals:
            out[k] = None
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            out[k] = statistics.median(vals)
        else:
            out[k] = vals[0]
    return out


def family_of(cat, e) -> str:
    if e.workload and "grpo" in e.workload:
        return "grpo"
    w = cat.workloads.get(e.workload or "") or {}
    return "serve" if w.get("domain") == "serve" else "train"


def collect(out: Path, steps: dict, selected: list, cat, machine: dict | None, profile_mode: str | None) -> dict:
    """The rows of the page's section: every selected experiment with sampled runs, both sides."""
    rows = []
    for e in selected:
        if e.mode not in ("ab", "record"):
            continue
        prefix = f"speed:{e.id}:" if e.mode == "ab" else f"record:{e.id}:"
        sides = {}
        for side in ("A", "B"):
            sums = []
            for k, r in steps.items():
                if k.startswith(prefix) and r.get("ok") and r.get("side") == side and r.get("dir"):
                    sums.append(summarize(out / r["dir"], r, machine))
            agg = aggregate(sums)
            prof = (steps.get(f"profile:{e.id}:{side}") or {}).get("profile")
            if agg is None and prof is None:
                continue
            fam = family_of(cat, e)
            sides[side] = {"summary": agg, "profile": prof, "rules": rules(agg, prof, fam)}
        if sides:
            rows.append(
                {
                    "id": e.id,
                    "title": e.title,
                    "workload": e.workload,
                    "family": family_of(cat, e),
                    "all_on": bool(e.all_on),
                    "sides": sides,
                }
            )
    return {"rows": rows, "profile_mode": profile_mode or "off", "questions": [list(q) for q in QUESTIONS]}
