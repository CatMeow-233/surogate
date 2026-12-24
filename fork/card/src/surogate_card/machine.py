"""Record the machine before anything runs: card, driver, power limit, clocks, PCIe link, other processes.

Every command is optional; a missing tool is recorded as missing, never fatal. The raw outputs go to
<out>/machine/ next to the parsed values in results.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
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
        code, text = _run(smi + sel + [f"--query-gpu={GPU_FIELDS}", "--format=csv,nounits"], env, ctx.root)
        (out / "gpu.csv").write_text(text, encoding="utf-8")
        gpu = _parse_csv(code, text)
        if gpu is None:
            # One field this driver rejects fails the whole query: ask field by field, so that the UUID (the
            # card-change guard) and the rest are still recorded, and name the fields it rejected.
            gpu, rejected = {}, []
            for f in GPU_FIELDS.split(","):
                c, t = _run(smi + sel + [f"--query-gpu={f}", "--format=csv,nounits"], env, ctx.root)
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


# Built files a run can load (the training extension, libsinfer and the other .so files, the engine binaries): their
# size and modification time are part of the build identity. Paths relative to the repository root.
BUILD_PRODUCTS = ("surogate/*.so", "csrc/build-serve/surogate-engine-cli", "csrc/build-serve/*.so", "csrc/build/*.so")
BIN_ENV = ("SUROGATE_SERVE_BIN", "SUROGATE_ENGINE_CLI_BIN")


def _stat(p: Path) -> list[int] | None:
    try:
        st = p.stat()
    except OSError:
        return None
    return [st.st_size, st.st_mtime_ns]


def build_identity(runner, env: dict) -> dict:
    """What every step of this session runs on: the commit, a hash of the uncommitted changes of tracked files, the
    resolved tools and the size and time of the built files (BUILD_PRODUCTS, SUROGATE_SERVE_BIN and the like).
    "id" hashes all of it: two steps with different ids ran on different builds (Session.step)."""
    ctx = runner.ctx
    b: dict = {"git_head": None, "git_dirty_files": None, "git_diff": None}
    git = runner.tools.get("git")
    if git:
        c, head = _run(git + ["rev-parse", "HEAD"], env, ctx.root)
        if c == 0:
            b["git_head"] = head.strip()
            _, status = _run(git + ["status", "--porcelain", "--untracked-files=no"], env, ctx.root)
            b["git_dirty_files"] = len([x for x in status.splitlines() if x.strip()])
            _, diff = _run(git + ["diff", "HEAD"], env, ctx.root)
            b["git_diff"] = hashlib.sha1(diff.encode("utf-8", "replace")).hexdigest()[:12]
    products = {}
    for pattern in BUILD_PRODUCTS:
        for p in sorted(ctx.root.glob(pattern)):
            products[str(p.relative_to(ctx.root))] = _stat(p)
    for k in BIN_ENV:
        if env.get(k):
            products[f"${k}={env[k]}"] = _stat(Path(env[k]))
    b["products"] = products
    tools = {}
    for name, argv in sorted(runner.tools.items()):
        if not argv:
            tools[name] = None
            continue
        prog = argv[0] if "/" in argv[0] else (shutil.which(argv[0]) or argv[0])
        tools[name] = {"argv": list(argv), "stat": _stat(Path(prog))}
    b["tools"] = tools
    b["id"] = hashlib.sha1(json.dumps(b, sort_keys=True).encode()).hexdigest()[:12]
    return b


def _parse_csv(code: int, text: str) -> dict | None:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if code != 0 or len(lines) < 2:
        return None
    keys = [k.strip() for k in lines[0].split(",")]
    vals = [v.strip() for v in lines[1].split(",")]
    if len(keys) != len(vals):
        return None
    out = {}
    for k, v in zip(keys, vals):
        # The header names the unit ("power.limit [W]"); a driver that ignores nounits still appends it to the value.
        m = re.search(r"\[(.+)\]$", k)
        if m and v.endswith(" " + m.group(1)):
            v = v[: -len(m.group(1)) - 1].strip()
        out[k] = v
    return out


def throttle_reasons(g: dict) -> str | None:
    """The active clock-event mask: drivers from R535 name the header after clocks_event_reasons, the alias queried."""
    return g.get("clocks_event_reasons.active") or g.get("clocks_throttle_reasons.active")


def host_mem_gib() -> float | None:
    """MemTotal of this host in GiB, None when /proc/meminfo cannot be read."""
    try:
        mem = re.search(r"MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text())
    except OSError:
        return None
    return round(int(mem.group(1)) / 2**20, 1) if mem else None


# What the owner sets by hand for comparable numbers and a reboot resets: queried at the start of every session.
SETTING_FIELDS = (
    "power.limit",
    "enforced.power.limit",
    "clocks.applications.graphics",
    "clocks.applications.memory",
    "persistence_mode",
)


def settings(runner, env: dict) -> dict | None:
    """The card settings of SETTING_FIELDS now (field -> value without unit; a field this driver rejects is left
    out), None without nvidia-smi or an answer."""
    smi = runner.tools.get("nvidia_smi")
    if not smi:
        return None
    ctx = runner.ctx
    sel = ["-i", ctx.gpu] if ctx.gpu != "" else []
    out = {}
    for f in SETTING_FIELDS:
        code, text = _run(smi + sel + [f"--query-gpu={f}", "--format=csv,noheader,nounits"], env, ctx.root)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if code == 0 and lines and "not a valid field" not in text.lower():
            out[f] = lines[0]
    return out or None


def settings_changed(first: dict | None, now: dict | None) -> dict:
    """field -> [first, now] for the settings both sessions recorded and that differ."""
    if not first or not now:
        return {}
    return {
        f: [first[f], now[f]]
        for f in SETTING_FIELDS
        if f in first and f in now and str(first[f]).strip().lower() != str(now[f]).strip().lower()
    }


def fingerprint(m: dict | None) -> str | None:
    if not m or "gpu" not in m:
        return None
    return m["gpu"].get("uuid")
