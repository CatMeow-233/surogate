"""Record the machine before anything runs: card, driver, power limit, clocks, PCIe link, other processes.

Every command is optional; a missing tool is recorded as missing, never fatal. The raw outputs go to
<out>/machine/ next to the parsed values in results.json.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
from pathlib import Path

GPU_FIELDS = (
    "index,name,uuid,pci.bus_id,driver_version,power.limit,power.default_limit,power.max_limit,"
    "clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,pcie.link.gen.current,pcie.link.gen.max,"
    "pcie.link.width.current,pcie.link.width.max,memory.total,memory.used,temperature.gpu,"
    "persistence_mode,clocks_throttle_reasons.active"
)


def _run(cmd: list[str], env: dict, cwd: Path) -> tuple[int, str]:
    try:
        r = subprocess.run(cmd, env=env, cwd=str(cwd), capture_output=True, text=True, timeout=60)
        return r.returncode, r.stdout + r.stderr
    except (OSError, subprocess.TimeoutExpired) as err:
        return -1, str(err)


def record(runner, env: dict) -> dict:
    ctx = runner.ctx
    out = ctx.out / "machine"
    out.mkdir(parents=True, exist_ok=True)
    tools = runner.tools
    m: dict = {"missing_tools": [n for n, t in tools.items() if t is None], "scrubbed_env": list(ctx.scrubbed)}
    smi = tools.get("nvidia_smi")
    sel = ["-i", ctx.gpu] if ctx.gpu != "" else []
    if smi:
        code, text = _run(smi + sel + [f"--query-gpu={GPU_FIELDS}", "--format=csv"], env, ctx.root)
        (out / "gpu.csv").write_text(text, encoding="utf-8")
        gpu = _parse_csv(code, text)
        if gpu is None:
            # One field this driver rejects fails the whole query: ask field by field, so that the UUID (the
            # card-change guard) and the rest are still recorded, and name the fields it rejected.
            gpu, rejected = {}, []
            for f in GPU_FIELDS.split(","):
                c, t = _run(smi + sel + [f"--query-gpu={f}", "--format=csv"], env, ctx.root)
                one = _parse_csv(c, t)
                if one is None:
                    rejected.append(f)
                else:
                    gpu.update(one)
            if gpu:
                m["gpu_fields_rejected"] = rejected
                (out / "gpu.csv").write_text(",".join(gpu) + "\n" + ",".join(gpu.values()) + "\n", encoding="utf-8")
        if gpu:
            m["gpu"] = gpu
        else:
            m["gpu_error"] = text.strip()[-500:]
        code, text = _run(
            smi + sel + ["--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"], env, ctx.root
        )
        m["other_processes"] = [ln.strip() for ln in text.splitlines() if ln.strip()] if code == 0 else []
        code, text = _run(smi + sel + ["-q", "-d", "PERFORMANCE,CLOCK,POWER"], env, ctx.root)
        (out / "nvidia-smi-q.txt").write_text(text, encoding="utf-8")
    else:
        m["gpu_error"] = "没有 nvidia-smi"
    for name, cmd, pattern in (
        ("nvcc", ["--version"], r"release ([\d.]+)"),
        ("device_query", [], r"Concurrent copy and kernel execution:\s+Yes with (\d+) copy engine"),
    ):
        t = tools.get(name)
        if not t:
            continue
        code, text = _run(t + cmd, env, ctx.root)
        (out / f"{name}.txt").write_text(text, encoding="utf-8")
        mm = re.search(pattern, text)
        m[name] = mm.group(1) if mm else None
    git = tools.get("git")
    if git:
        _, head = _run(git + ["rev-parse", "HEAD"], env, ctx.root)
        _, status = _run(git + ["status", "--porcelain", "--untracked-files=no"], env, ctx.root)
        m["git_head"] = head.strip()
        m["git_dirty_files"] = len([x for x in status.splitlines() if x.strip()])
    m["host"] = {"platform": platform.platform(), "python": platform.python_version(), "cpus": os.cpu_count()}
    try:
        cpu = Path("/proc/cpuinfo").read_text()
        mm = re.search(r"model name\s*:\s*(.+)", cpu)
        m["host"]["cpu"] = mm.group(1).strip() if mm else None
        mem = re.search(r"MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text())
        m["host"]["mem_gib"] = round(int(mem.group(1)) / 2**20, 1) if mem else None
    except OSError:
        pass
    return m


def _parse_csv(code: int, text: str) -> dict | None:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if code != 0 or len(lines) < 2:
        return None
    keys = [k.strip() for k in lines[0].split(",")]
    vals = [v.strip() for v in lines[1].split(",")]
    if len(keys) != len(vals):
        return None
    return dict(zip(keys, vals))


def host_mem_gib() -> float | None:
    """MemTotal of this host in GiB, None when /proc/meminfo cannot be read."""
    try:
        mem = re.search(r"MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text())
    except OSError:
        return None
    return round(int(mem.group(1)) / 2**20, 1) if mem else None


def fingerprint(m: dict | None) -> str | None:
    if not m or "gpu" not in m:
        return None
    return m["gpu"].get("uuid")
