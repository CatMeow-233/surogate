"""Run one step on the card: a command, or a server with its clients, under a GPU sampler.

Every child runs in its own process group; an interrupt, a timeout or an error kills the whole group
(a serve run's server included) before the exception propagates, so nothing keeps the card busy.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from . import catalog as C
from . import readers
from . import utilization as U

SCRUB_PREFIXES = ("SUROGATE_", "SINFER_", "JEV_", "CARD_")
# Settings with those prefixes that are not switches: where the engine binaries, the converted-artifact cache and
# the download cache are, and whether downloads are allowed. They pass the scrub, so that a run measures the build
# the owner pointed at and does not convert a model again into the home cache. None of them changes what a switch
# does; fork/docs/card.md lists them.
KEEP_ENV = (
    "SUROGATE_SERVE_BIN",
    "SUROGATE_ENGINE_CLI_BIN",
    "SUROGATE_SERVE_CACHE",
    "SUROGATE_CACHE_DIR",
    "SUROGATE_NO_DOWNLOAD",
    "SUROGATE_LLAMA_CPP",
)
UNSET = "@unset"
REAL_IN_DRY_RUN = ("git",)  # read-only: the page of a dry run still names the checked-out commit
_LIVE: set[subprocess.Popen] = set()
# <out>/children.json while a session runs: every live child (pid, start time, program), so that the next session
# of the same --out finds what a killed one left running (leftovers()).
PIDFILE: Path | None = None
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
# Tools the command itself uses beside the catalog's (the profile step); the catalog may override them.
BUILTIN_TOOLS = {"nsys": [["nsys"], ["/usr/local/cuda/bin/nsys"], ["/opt/nvidia/nsight-systems/bin/nsys"]]}


def kill_all() -> None:
    for p in list(_LIVE):
        _kill(p)


def _start_ticks(pid: int) -> str | None:
    """The start time of a process (field 22 of /proc/<pid>/stat), None when it is gone."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    return stat.rsplit(")", 1)[-1].split()[19] if ")" in stat else None


def _save_pids() -> None:
    if PIDFILE is None:
        return
    rows = [{"pid": p.pid, "start": _start_ticks(p.pid), "cmd": str(p.args[0] if p.args else "")} for p in _LIVE]
    try:
        tmp = PIDFILE.with_name(PIDFILE.name + ".tmp")
        tmp.write_text(json.dumps(rows), encoding="utf-8")
        os.replace(tmp, PIDFILE)
    except OSError:
        pass


def leftovers(pidfile: Path, kill: bool = True) -> list[dict]:
    """Children a previous session of this output directory left running (it was killed with SIGKILL, or the
    machine lost the card process): every recorded pid that still runs with the recorded start time. With
    kill=True their process groups are stopped (TERM, then KILL after 20 s)."""
    try:
        rows = json.loads(pidfile.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    alive = [r for r in rows if isinstance(r, dict) and r.get("start") and _start_ticks(int(r["pid"])) == r["start"]]
    if kill:
        for r in alive:
            try:
                os.killpg(int(r["pid"]), signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                continue
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and any(_start_ticks(int(r["pid"])) == r["start"] for r in alive):
            time.sleep(0.2)
        for r in alive:
            if _start_ticks(int(r["pid"])) == r["start"]:
                try:
                    os.killpg(int(r["pid"]), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
    return alive


def _kill(p: subprocess.Popen, grace: float = 20.0, signalled: bool = False) -> None:
    """Stop p's process group: TERM (unless the caller already sent it, signalled), KILL after grace seconds."""
    if p.poll() is None:
        if not signalled:
            _term(p)
        try:
            p.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            p.wait()
    _LIVE.discard(p)
    _save_pids()


def _term(p: subprocess.Popen) -> None:
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass


@dataclass
class Context:
    root: Path
    out: Path
    gpu: str
    dry_run: bool
    fake_profile: Path | None
    inputs: dict[str, str]  # input id -> resolved path or hub id
    keep_env: bool = False
    port: int = 18080
    tool_override: dict[str, list[str]] = field(default_factory=dict)
    counters: str = "full"  # full: probed extra nvidia-smi fields and dmon; base: the four fields of before, no dmon
    scrubbed: list[str] = field(default_factory=list)
    input_problems: dict[str, str] = field(default_factory=dict)  # input id -> why the given value is not used
    inputs_file: Path | None = None  # the --inputs file, recorded so that the page can print a complete command
    card_src: Path = Path(__file__).resolve().parents[1]

    def base_env(self) -> dict[str, str]:
        env = dict(os.environ)
        if not self.keep_env:
            for k in list(env):
                if k.startswith(SCRUB_PREFIXES) and k not in KEEP_ENV:
                    if k not in self.scrubbed:
                        self.scrubbed.append(k)
                    del env[k]
        if self.gpu != "":
            env["CUDA_VISIBLE_DEVICES"] = self.gpu
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if self.dry_run:
            env["CARD_FAKE_PROFILE"] = str(self.fake_profile or "")
            env["CARD_FAKE_STATE"] = str(self.out / "fake-state")
            env["PYTHONPATH"] = str(self.card_src) + os.pathsep + env.get("PYTHONPATH", "")
            (self.out / "fake-state").mkdir(parents=True, exist_ok=True)
        return env


def resolve_tool(ctx: Context, cat: C.Catalog, name: str) -> list[str] | None:
    """The first candidate whose program exists (and whose probe, when the catalog gives one, exits 0, for
    example a python that can import pytest); None when the tool is missing on this machine."""
    if ctx.dry_run and name not in REAL_IN_DRY_RUN:
        return [sys.executable, "-m", "surogate_card.fake", name]
    if name in ctx.tool_override:
        return ctx.tool_override[name]
    probe = getattr(cat, "probes", {}).get(name)
    for cand in cat.tools.get(name, BUILTIN_TOOLS.get(name, [])):
        cand = [c.replace("{root}", str(ctx.root)) for c in cand]
        prog = cand[0]
        if "/" in prog:
            p = Path(prog) if Path(prog).is_absolute() else ctx.root / prog
            if not p.exists():
                continue
            cand = [str(p)] + cand[1:]
        elif not shutil.which(prog):
            continue
        if probe and not _probe(cand + list(probe), ctx.root):
            continue
        return cand
    return None


def _probe(cmd: list[str], cwd: Path) -> bool:
    try:
        r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, timeout=120, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0


# Placeholders whose values are paths or other data from outside the catalog (--out, --root, input paths, the
# experiment id): substitute() fills them in once at the end and never scans them again, so that braces in such a
# path are kept as typed.
DATA_KEYS = ("root", "work", "out", "port", "gpu", "label", "python", "model")


def is_data_key(k: str) -> bool:
    return k in DATA_KEYS or k.startswith("input.")


def substitute(s: str, mapping: dict[str, str]) -> str:
    held: list[str] = []

    def rep(m):
        k = m.group(1)
        if k not in mapping:
            raise KeyError(f"no value for {{{k}}}")
        if is_data_key(k):
            held.append(mapping[k])
            return f"\0{len(held) - 1}\0"
        return mapping[k]

    # Up to three passes so that a catalog variable may refer to another variable or to {root}.
    for _ in range(3):
        new = C.PLACEHOLDER.sub(rep, s)
        if new == s:
            break
        s = new
    return re.sub("\0(\\d+)\0", lambda m: held[int(m.group(1))], s)


def argv(
    template: list[str], mapping: dict[str, str], tools: dict[str, list[str] | None], args: list[str]
) -> list[str]:
    out: list[str] = []
    for item in template:
        m = re.fullmatch(r"\{tool\.([A-Za-z0-9_\-]+)\}", item)
        if m:
            tool = tools.get(m.group(1))
            if tool is None:
                raise MissingTool(m.group(1))
            out.extend(tool)
        elif item == "{args}":
            out.extend(substitute(a, mapping) for a in args)
        else:
            value = substitute(item, mapping)
            r = re.fullmatch(r"\{read:(.+)\}", value)
            out.append(Path(r.group(1)).read_text(encoding="utf-8") if r else value)
    return out


class MissingTool(RuntimeError):
    pass


YAML_BARE = re.compile(
    r"-?\d+(\.\d*)?([eE][-+]?\d+)?|true|false|True|False|TRUE|FALSE|null|Null|NULL|~|yes|no|on|off|\[.*\]|\{.*\}"
)


def yaml_scalar(value: str) -> str:
    """A value as YAML: numbers, booleans, null and flow collections as written, every other string as a
    double-quoted scalar (JSON's escapes are valid YAML), so that a path with ' #', ': ' or a leading quote
    keeps its meaning."""
    if YAML_BARE.fullmatch(value):
        return value
    return json.dumps(value, ensure_ascii=False)


def yaml_set(text: str, key: str, value: str) -> str:
    """Set a top-level scalar key of a flat YAML config, as benchmarks/benchmark_sft.sh does with sed."""
    line = f"{key}: {yaml_scalar(value)}"
    pat = re.compile(rf"^{re.escape(key)}:.*$", re.MULTILINE)
    if pat.search(text):
        return pat.sub(lambda _: line, text, count=1)
    return text.rstrip("\n") + "\n" + line + "\n"


def gpu_used_and_procs(ctx: Context, smi: list[str] | None, env: dict) -> tuple[float | None, list[str]]:
    """The memory in use on the card and its compute processes: two nvidia-smi queries, run at the same time."""
    if smi is None:
        return None, []
    sel = ["-i", ctx.gpu] if ctx.gpu != "" else []
    queries = (
        ["--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        ["--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
    )
    procs_: list[subprocess.Popen] = []
    outs: list[str | None] = [None, None]
    try:
        for q in queries:
            procs_.append(
                subprocess.Popen(
                    smi + sel + q,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                )
            )
        deadline = time.monotonic() + 30
        for i, p in enumerate(procs_):
            outs[i] = p.communicate(timeout=max(0.1, deadline - time.monotonic()))[0]
    except (OSError, subprocess.TimeoutExpired):
        pass
    finally:
        for p in procs_:
            if p.poll() is None:
                p.kill()
                p.communicate()
    used = None
    try:
        used = float((outs[0] or "").strip().splitlines()[0])
    except (ValueError, IndexError):
        pass
    procs = [x.strip() for x in (outs[1] or "").splitlines() if x.strip()]
    return used, procs


class Sampler:
    """nvidia-smi in loop mode, one CSV line per sample, plus `nvidia-smi dmon -s t` for PCIe (utilization.py).

    The first four columns are memory.used, clocks.sm, power.draw, temperature.gpu, as they always were; the extra
    fields this nvidia-smi accepts follow, named in gpu-fields.txt. Two light processes: one NVML query every 0.5 s
    and one PCIe reading a second.
    """

    def __init__(self, smi: list[str] | None, ctx: Context, path: Path, env: dict, extras: list[str] | None = None):
        self.proc = None
        self.dmon = None
        if smi is None:
            return
        sel = ["-i", ctx.gpu] if ctx.gpu != "" else []
        fields = U.query_fields(extras or [])
        (path.parent / U.FIELDS_FILE).write_text(" ".join(fields) + "\n", encoding="utf-8")
        self.fh = open(path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            smi + sel + [f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits", "-lms", str(U.SAMPLE_MS)],
            stdout=self.fh,
            stderr=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
        _LIVE.add(self.proc)
        _save_pids()
        if extras is not None:  # probed: this nvidia-smi answers; dmon is tried, an unsupported one writes nothing
            self.dfh = open(path.parent / U.PCIE_FILE, "w", encoding="utf-8")
            self.dmon = subprocess.Popen(
                smi + ["dmon", "-s", "t", "-d", "1"] + sel,
                stdout=self.dfh,
                stderr=subprocess.DEVNULL,
                env=env,
                start_new_session=True,
            )
            _LIVE.add(self.dmon)
            _save_pids()

    def stop(self) -> None:
        # both are told to stop first, then both are waited for (each prints its last sample when it stops)
        procs = [p for p in (self.proc, self.dmon) if p is not None]
        running = [p for p in procs if p.poll() is None]
        for p in running:
            _term(p)
        for p in procs:
            _kill(p, grace=5, signalled=p in running)
        if self.proc is not None:
            self.fh.close()
        if self.dmon is not None:
            self.dfh.close()


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


class Port(int):
    """A port number that this process keeps for one run: `lock` is an flock on a file named after the port."""

    lock = None

    def release(self) -> None:
        if self.lock is not None:
            self.lock.close()
            self.lock = None


def pick_port(start: int) -> Port:
    """The first free port from `start` that no other session holds, held until release() or the process ends.

    A server binds its port only after it has loaded the model. Without the lock a second session finds the same port
    free in the meantime, and its clients measure whichever server binds first.
    """
    for p in range(start, start + 200):
        try:
            lock = open(Path(tempfile.gettempdir()) / f"surogate-card-port-{p}.lock", "a", encoding="utf-8")
        except OSError:  # another user's lock file
            continue
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            lock.close()
            continue
        if port_free(p):
            port = Port(p)
            port.lock = lock
            return port
        lock.close()
    raise RuntimeError("no free port")


def _spawn(cmd: list[str], env: dict, cwd: Path, stdout, stderr) -> subprocess.Popen:
    p = subprocess.Popen(
        cmd, env=env, cwd=str(cwd), stdout=stdout, stderr=stderr, stdin=subprocess.DEVNULL, start_new_session=True
    )
    _LIVE.add(p)
    _save_pids()
    return p


def run_command(cmd: list[str], env: dict, cwd: Path, out: Path, err: Path, timeout: float) -> tuple[int, bool]:
    with open(out, "w", encoding="utf-8") as fo, open(err, "w", encoding="utf-8") as fe:
        p = _spawn(cmd, env, cwd, fo, fe)
        try:
            code = p.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            _kill(p)
            code, timed_out = -9, True
        finally:
            _kill(p)
    return code, timed_out


def wait_ready(url: str, proc: subprocess.Popen, timeout: float) -> tuple[bool, float]:
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if proc.poll() is not None:
            return False, time.monotonic() - start
        try:
            with OPENER.open(url, timeout=5) as r:
                if r.status == 200:
                    return True, time.monotonic() - start
        except OSError:
            pass
        # A local server starts in well under a second when it starts quickly at all (the fakes of a dry run in
        # about 0.1 s): ask often at first, then every 0.2 s and, after 5 s, every second.
        waited = time.monotonic() - start
        time.sleep(0.02 if waited < 1 else 0.2 if waited < 5 else 1.0)
    return False, time.monotonic() - start


class Runner:
    def __init__(self, ctx: Context, cat: C.Catalog):
        self.ctx = ctx
        self.cat = cat
        self.tools = {name: resolve_tool(ctx, cat, name) for name in {**BUILTIN_TOOLS, **cat.tools}}
        self.smi = self.tools.get("nvidia_smi")
        self._extras: list[str] | None = None
        # (experiment, purpose) -> the timeout of a run in seconds, or None for the catalog's (Session.run_timeout)
        self.timeout_for = None
        # experiment -> how long its server may take to start, or None for the catalog's (Session.ready_timeout)
        self.ready_timeout_for = None

    def card_uuid(self, env: dict) -> tuple[int, str] | None:
        """(exit code, output) of an nvidia-smi query of the card's UUID; None without nvidia-smi (Session.health)."""
        if self.smi is None:
            return None
        sel = ["-i", self.ctx.gpu] if self.ctx.gpu != "" else []
        try:
            r = subprocess.run(
                self.smi + sel + ["--query-gpu=uuid", "--format=csv,noheader"],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            return r.returncode, r.stdout + r.stderr
        except (OSError, subprocess.TimeoutExpired) as err:
            return -1, str(err)

    def sampler_fields(self, env: dict) -> list[str] | None:
        """The extra nvidia-smi fields this machine answers (probed once per process); None without nvidia-smi and
        with --counters base (then the sampler is the one of before: four fields, no dmon, no probe)."""
        if self.smi is None or self.ctx.counters == "base":
            return None
        if self._extras is None:
            sel = ["-i", self.ctx.gpu] if self.ctx.gpu != "" else []

            def query(args):
                try:
                    r = subprocess.run(self.smi + sel + args, env=env, capture_output=True, text=True, timeout=30)
                    return r.returncode, r.stdout + r.stderr
                except (OSError, subprocess.TimeoutExpired) as err:
                    return -1, str(err)

            self._extras = U.probe_fields(query)
        return self._extras

    # -- mapping -------------------------------------------------------------------------------
    def mapping(self, e: C.Experiment, side: C.Side | None, work: Path, port: int) -> dict[str, str]:
        m = {"root": str(self.ctx.root), "work": str(work), "port": str(port), "gpu": self.ctx.gpu, "label": e.id}
        py = self.tools.get("python")
        m["python"] = py[0] if py else sys.executable
        for iid, path in self.ctx.inputs.items():
            m[f"input.{iid}"] = path
        model = (side.model if side and side.model else None) or e.model
        if model and model in self.ctx.inputs:
            m["model"] = self.ctx.inputs[model]
        for k, v in C.merged_vars(self.cat, e).items():
            m[k] = v
        return m

    def env_for(self, e: C.Experiment, side: C.Side | None, extra: dict | None, key: str, side_name: str) -> dict:
        env = self.ctx.base_env()
        w = self.cat.workloads.get(e.workload or "", {})
        layers = [w.get("env", {}), side.env if side else {}, extra or {}]
        for layer in layers:
            for k, v in layer.items():
                if v == UNSET:
                    env.pop(k, None)
                else:
                    env[k] = str(v)
        env["CARD_RUN_KEY"] = key
        env["CARD_SIDE"] = side_name
        env["CARD_EXPERIMENT"] = e.id
        return env

    # -- one run of a workload -----------------------------------------------------------------
    def run(
        self,
        key: str,
        e: C.Experiment,
        side: C.Side,
        side_name: str,
        purpose: str,
        extra_env: dict | None = None,
        timeout: float | None = None,
        profile: str | None = None,
    ) -> dict:
        """One run; profile ("timeline" or "metrics") runs it under nsys instead (a profile run is never measured)."""
        w = self.cat.workloads[e.workload]
        work = self.ctx.out / "runs" / safe(key)
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        port = pick_port(self.ctx.port)
        mp = self.mapping(e, side, work, port)
        env = self.env_for(e, side, extra_env, key, side_name)
        rec = {
            "dir": str(work.relative_to(self.ctx.out)),
            "side": side_name,
            "purpose": purpose,
            "started": time.time(),
        }
        env_shown = {k: v for k, v in {**w.get("env", {}), **side.env, **(extra_env or {})}.items()}
        rec["env"] = env_shown
        rec["counters"] = self.ctx.counters
        timeout = (
            timeout
            or (self.timeout_for(e, purpose) if self.timeout_for else None)
            or float(w.get("timeout_s", self.cat.defaults.get("run_timeout_s", 3600)))
        )
        rec["timeout_s"] = timeout
        used, procs = gpu_used_and_procs(self.ctx, self.smi, env)
        rec["gpu_used_before_mib"] = used
        rec["other_processes"] = procs
        rec["contended"] = bool(procs)
        try:
            cfgs = w.get("config")
            for i, cfg in enumerate([cfgs] if isinstance(cfgs, dict) else cfgs or []):
                text = Path(substitute(cfg["from"], mp)).read_text(encoding="utf-8")
                # the experiment's and the side's keys go into the first config (the training YAML)
                sets = {
                    **cfg.get("set", {}),
                    **(e.raw.get("set", {}) if i == 0 else {}),
                    **(side.set if i == 0 else {}),
                }
                # set_if: keys rewritten only when the copied file has them (a checkpoint_dir of the owner's config)
                sets.update(
                    {k: v for k, v in cfg.get("set_if", {}).items() if re.search(rf"^{re.escape(k)}:", text, re.M)}
                )
                for k, v in sets.items():
                    text = yaml_set(text, k, substitute(str(v), mp))
                (work / cfg["to"]).write_text(text, encoding="utf-8")
                rec.setdefault("config_set", {}).update({k: substitute(str(v), mp) for k, v in sets.items()})
            nsys = self._nsys(w, work, profile)
            sampler = Sampler(self.smi, self.ctx, work / "gpu.csv", env, self.sampler_fields(env))
            t0 = time.monotonic()
            try:
                if w["kind"] == "command":
                    tmpl = w.get("capture_cmd", w["cmd"]) if purpose == "capture" else w["cmd"]
                    cmd = argv(tmpl, mp, self.tools, e.raw.get("args", []) + side.args)
                    if nsys:
                        cmd = nsys["tool"] + nsys["args"]["profile"] + cmd
                    rec["argv"] = cmd
                    code, to = run_command(cmd, env, self.ctx.root, work / "stdout.txt", work / "stderr.txt", timeout)
                    rec.update(exit_code=code, timed_out=to, ready=code == 0)
                    rec["ok"] = (code == 0 or w.get("allow_exit", False)) and not to
                    if not rec["ok"]:
                        rec["error"] = f"退出码 {code}" + (timeout_text(timeout) if to else "") + "：" + last_line(work)
                else:
                    self._serve(rec, w, e, side, mp, env, work, purpose, timeout, nsys)
            finally:
                rec["wall_s"] = time.monotonic() - t0
                sampler.stop()
            if nsys:
                rec["profile"] = self._read_profile(nsys, env, work, profile)
        except MissingTool as t:
            rec.update(ok=False, error=f"缺少工具 {t}")
        except (OSError, KeyError) as err:
            rec.update(ok=False, error=f"{type(err).__name__}: {err}")
        finally:
            port.release()
        specs = {**w.get("metrics", {}), **w.get("series", {})}
        specs = {
            n: {k: (substitute(v, mp) if isinstance(v, str) and k == "file" else v) for k, v in s.items()}
            for n, s in specs.items()
        }
        rec["values"], rec["read_errors"] = readers.read_all(work, specs, rec)
        # What a run writes and nothing reads after its values (the final model a full-parameter sft exports, about
        # 16 GB for an 8B model; GRPO checkpoints): deleted, or a night of runs fills the disk.
        for d in w.get("discard", []):
            p = work / d
            if p.is_dir() and p.resolve().is_relative_to(work.resolve()):
                shutil.rmtree(p, ignore_errors=True)
                rec.setdefault("discarded", []).append(d)
        (work / "run.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        return rec

    def _serve(self, rec, w, e, side, mp, env, work, purpose, timeout, nsys=None) -> None:
        server = argv(w["server"], mp, self.tools, e.raw.get("args", []) + side.args)
        if nsys:  # nsys launch now, collection only around the clients (nsys start/stop)
            server = nsys["tool"] + nsys["args"]["launch"] + [f"--session-new={nsys['session']}"] + server
        rec["argv"] = server
        log = open(work / "server.log", "w", encoding="utf-8")
        proc = _spawn(server, env, self.ctx.root, log, subprocess.STDOUT)
        try:
            ready_to = (self.ready_timeout_for(e) if self.ready_timeout_for else None) or float(
                w.get("ready_timeout_s", self.cat.defaults.get("ready_timeout_s", 900))
            )
            rec["ready_timeout_s"] = ready_to
            ready, ready_s = wait_ready(substitute(w["ready"], mp), proc, ready_to)
            rec.update(ready=ready, ready_s=ready_s)
            if not ready:
                rec["exit_code"] = proc.poll()
                rec["ok"] = bool(w.get("allow_exit")) and proc.poll() is not None
                if not rec["ok"]:
                    if proc.poll() is None:
                        # still alive at its start-up timeout: a hang, handled as a timed-out run (Session.health)
                        rec.update(timed_out=True, ready_timed_out=True)
                        rec["error"] = "服务没有就绪" + timeout_text(ready_to) + "：" + last_line(work)
                    else:
                        rec["error"] = f"服务在就绪前退出（{proc.poll()}）：" + last_line(work)
                return
            clients = w.get("capture", []) if purpose == "capture" else w.get("client", [])
            ok = True
            rec["load_window"] = [time.time(), None]
            if nsys:
                self._nsys_call(nsys, env, work, nsys["args"]["start"] + [f"--session={nsys['session']}"])
            for i, tmpl in enumerate(clients):
                cmd = argv(tmpl, mp, self.tools, [])
                rec.setdefault("clients", []).append(cmd)
                code, to = run_command(cmd, env, self.ctx.root, work / "client.out", work / "client.err", timeout)
                shutil.copyfile(work / "client.out", work / f"client{i}.out")
                if code != 0 or to:
                    ok = False
                    rec["error"] = f"客户端 {i} 退出码 {code}" + (timeout_text(timeout) if to else "")
                    break
                if proc.poll() is not None:
                    ok = False
                    rec["error"] = f"服务在测量中退出（{proc.poll()}）"
                    break
            rec["load_window"][1] = time.time()
            if nsys:
                self._nsys_call(nsys, env, work, ["stop", f"--session={nsys['session']}"])
            rec["ok"] = ok
            rec["exit_code"] = 0 if ok else 1
        finally:
            _kill(proc, grace=120 if nsys else 30)
            log.close()

    # -- the profile step ----------------------------------------------------------------------------
    def _nsys(self, w: dict, work: Path, profile: str | None) -> dict | None:
        if not profile:
            return None
        tool = self.tools.get("nsys")
        if tool is None:
            raise MissingTool("nsys")
        prof = {**self.cat.defaults.get("profile", {}), **w.get("profile", {})}
        report = work / "profile"
        args = U.nsys_profile_args(
            w["kind"],
            report,
            profile == "metrics",
            self.ctx.gpu,
            float(prof.get("delay_s", 120)),
            float(prof.get("duration_s", 20)),
        )
        return {"tool": tool, "args": args, "report": report, "session": "card-" + work.name[-40:]}

    def _nsys_call(self, nsys: dict, env: dict, work: Path, args: list[str]) -> int:
        with open(work / "nsys.log", "a", encoding="utf-8") as fh:
            try:
                return subprocess.run(nsys["tool"] + args, env=env, stdout=fh, stderr=fh, timeout=600).returncode
            except (OSError, subprocess.TimeoutExpired) as err:
                fh.write(f"{err}\n")
                return -1

    def _read_profile(self, nsys: dict, env: dict, work: Path, mode: str) -> dict:
        rep = next(iter(sorted(work.glob("profile*.nsys-rep"))), None)
        if rep is None:
            return {"error": "nsys 没有写出报告（看 nsys.log）"}
        out = work / "kernels.csv"
        with open(out, "w", encoding="utf-8") as fo, open(work / "nsys.log", "a", encoding="utf-8") as fe:
            try:
                subprocess.run(
                    nsys["tool"]
                    + [
                        "stats",
                        "-q",
                        "--report",
                        "cuda_gpu_trace",
                        "--format",
                        "csv",
                        "--force-export=true",
                        "--output",
                        "-",
                        str(rep),
                    ],
                    env=env,
                    stdout=fo,
                    stderr=fe,
                    timeout=1800,
                )
            except (OSError, subprocess.TimeoutExpired) as err:
                return {"error": f"nsys stats：{err}"}
        kernels, copies = U.read_kernel_trace(out.read_text(encoding="utf-8", errors="replace"))
        res = {"mode": mode, "report": str(rep.relative_to(self.ctx.out)), "timeline": U.timeline(kernels, copies)}
        if mode == "metrics":
            res["metrics"] = U.read_gpu_metrics(rep.with_suffix(".sqlite"))
        if res["timeline"] is None:
            res["error"] = "报告里没有 kernel"
        return res

    # -- checks and comparisons ----------------------------------------------------------------
    def check(self, key: str, e: C.Experiment, chk: dict) -> dict:
        work = self.ctx.out / "runs" / safe(key)
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        mp = self.mapping(e, None, work, self.ctx.port)
        env = self.env_for(e, None, chk.get("env", {}), key, "check")
        rec = {"dir": str(work.relative_to(self.ctx.out)), "name": chk["name"]}
        try:
            cmd = argv(chk["cmd"], mp, self.tools, [])
        except MissingTool as t:
            return {**rec, "ok": False, "error": f"缺少工具 {t}", "missing_tool": True}
        except KeyError as err:
            return {**rec, "ok": False, "error": f"缺少输入 {err}", "missing_input": True}
        rec["argv"] = cmd
        t0 = time.monotonic()
        try:
            code, to = run_command(
                cmd, env, self.ctx.root, work / "stdout.txt", work / "stderr.txt", float(chk.get("timeout_s", 3600))
            )
        except OSError as err:
            return {**rec, "ok": False, "error": str(err)}
        text = (work / "stdout.txt").read_text(errors="replace") + (work / "stderr.txt").read_text(errors="replace")
        ok = code == 0 and not to
        why = [] if ok else [f"退出码 {code}" + ("（超时）" if to else "")]
        if chk.get("expect") and not re.search(chk["expect"], text, re.MULTILINE):
            ok = False
            why.append(f"输出中没有 /{chk['expect']}/")
        if chk.get("reject") and re.search(chk["reject"], text, re.MULTILINE):
            ok = False
            why.append(f"输出中出现 /{chk['reject']}/")
        return {**rec, "ok": ok, "exit_code": code, "wall_s": time.monotonic() - t0, "why": "；".join(why)}

    def compare_command(self, key: str, e: C.Experiment, tmpl: list[str], a_dir: Path, b_dir: Path) -> dict:
        work = self.ctx.out / "runs" / safe(key)
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        mp = self.mapping(e, None, work, self.ctx.port)
        mp["a"], mp["b"] = str(a_dir), str(b_dir)
        env = self.env_for(e, None, {}, key, "compare")
        try:
            cmd = argv(tmpl, mp, self.tools, [])
        except MissingTool as t:
            return {"ok": False, "error": f"缺少工具 {t}"}
        code, to = run_command(cmd, env, self.ctx.root, work / "stdout.txt", work / "stderr.txt", 1800)
        tail = (work / "stdout.txt").read_text(errors="replace")[-2000:]
        return {
            "ok": code == 0 and not to,
            "exit_code": code,
            "argv": cmd,
            "output_tail": tail,
            "dir": str(work.relative_to(self.ctx.out)),
        }


def timeout_text(timeout: float) -> str:
    return f"（超时，{timeout / 60:.0f} 分钟）" if timeout >= 60 else f"（超时，{timeout:.0f} 秒）"


def last_line(work: Path) -> str:
    for name in ("stderr.txt", "server.log", "stdout.txt"):
        p = work / name
        if p.exists():
            lines = [x for x in p.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
            if lines:
                return lines[-1][-300:]
    return ""


def safe(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-]+", "_", key)


def logs_text(out: Path, rec: dict) -> str:
    d = out / rec.get("dir", "")
    parts = []
    for n in ("stdout.txt", "stderr.txt", "server.log", "client.out", "client.err"):
        p = d / n
        if p.exists():
            parts.append(p.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(parts)
