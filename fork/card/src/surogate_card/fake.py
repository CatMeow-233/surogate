"""Fake executables for `fork/dev card run --dry-run`: every tool of the catalog becomes this module.

    python -m surogate_card.fake <tool name> [the tool's own arguments]

The numbers are synthetic. They come from the fake profile (CARD_FAKE_PROFILE, TOML): base values per
metric, effects that switch settings (environment variables) have on them, relative noise, and failure
injection. Noise is drawn from a generator seeded by the run's key (CARD_RUN_KEY), so a dry run repeats
exactly. Processes that "use the card" write their memory to CARD_FAKE_STATE; the fake nvidia-smi adds
those of live processes to its base, and those of its own run (CARD_RUN_KEY) even after they exited, so a
run shorter than the sampling interval still shows its memory. The sampler prints one last sample when it
is stopped. Without both, the peak of a short fake run depended on process start-up races.

Profile keys:
  seed, noise (relative sigma), exact = [metrics without noise], base_mib, uuid, gpu_name
  [base]        metric = value
  [[effect]]    match = {VAR = "value"} (all must hold), experiment = "glob" (optional),
                scale = {metric = factor}, add = {metric = delta}, noise = sigma, differs = true,
                fail = "run" | "start" | "check" | "nonzero", message = "printed to stderr",
                once = true (the failure happens on the first run of each CARD_RUN_KEY only: a transient one)
  other_processes = ["pid, name, MiB"] when contended = "<CARD_RUN_KEY glob>"
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import os
import random
import re
import signal
import sys
import time
import tomllib
from pathlib import Path

# http.server and subprocess are imported where they are used: every fake process starts Python, and most of them
# (nvidia-smi queries, clients) need neither, so a dry run spends less of its time starting tools.


def profile() -> dict:
    p = os.environ.get("CARD_FAKE_PROFILE")
    if not p:
        return {}
    return tomllib.loads(Path(p).read_text(encoding="utf-8"))


def matching(prof: dict) -> list[dict]:
    out = []
    exp = os.environ.get("CARD_EXPERIMENT", "")
    for eff in prof.get("effect", []):
        if "experiment" in eff and not fnmatch.fnmatchcase(exp, eff["experiment"]):
            continue
        if all(os.environ.get(k) == str(v) for k, v in eff.get("match", {}).items()):
            out.append(eff)
    return out


def rng(tag: str) -> random.Random:
    key = f"{profile().get('seed', 1)}|{os.environ.get('CARD_RUN_KEY', '')}|{tag}"
    return random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))


def value(name: str, prof: dict | None = None) -> float:
    prof = prof if prof is not None else profile()
    base = float(prof.get("base", {}).get(name, 100.0))
    sigma = float(prof.get("noise", 0.005))
    for eff in matching(prof):
        base *= float(eff.get("scale", {}).get(name, 1.0))
        base += float(eff.get("add", {}).get(name, 0.0))
        if "noise" in eff:
            sigma = float(eff["noise"])
    if name in prof.get("exact", []):
        return base
    return base * (1.0 + rng(name).gauss(0.0, sigma))


def failing(kind: str) -> str | None:
    for i, eff in enumerate(matching(profile())):
        if eff.get("fail") == kind:
            if eff.get("once") and not first_time(f"{i}|{kind}"):
                continue
            return eff.get("message", f"fake failure ({kind})")
    return None


def first_time(tag: str) -> bool:
    """Whether this run key reaches `tag` for the first time (a marker in CARD_FAKE_STATE): a run that runs again under
    the same key (a failed step repeated in place) does not fail again."""
    state = os.environ.get("CARD_FAKE_STATE")
    if not state:
        return True
    h = hashlib.sha256(f"{os.environ.get('CARD_RUN_KEY', '')}|{tag}".encode()).hexdigest()[:16]
    mark = Path(state) / f"once_{h}"
    Path(state).mkdir(parents=True, exist_ok=True)
    try:
        mark.touch(exist_ok=False)
    except FileExistsError:
        return False
    return True


def messages() -> None:
    for eff in matching(profile()):
        if eff.get("message") and not eff.get("fail"):
            print(eff["message"], file=sys.stderr)


def differs() -> bool:
    return any(eff.get("differs") for eff in matching(profile()))


def note_memory(mib: float) -> None:
    state = os.environ.get("CARD_FAKE_STATE")
    if state:
        Path(state).mkdir(parents=True, exist_ok=True)
        (Path(state) / f"mem_{os.getpid()}").write_text(f"{mib}\n{os.environ.get('CARD_RUN_KEY', '')}")


def live_memory() -> float:
    state = os.environ.get("CARD_FAKE_STATE")
    total = 0.0
    if not state or not Path(state).exists():
        return total
    own = os.environ.get("CARD_RUN_KEY", "")
    for f in Path(state).glob("mem_*"):
        pid = int(f.name[4:])
        try:
            mib, _, key = f.read_text().partition("\n")
        except OSError:
            continue
        try:
            os.kill(pid, 0)
        except OSError:
            if not (own and key == own):
                f.unlink(missing_ok=True)
                continue
        total += float(mib or 0)
    return total


class _Stop(Exception):
    pass


def _stop(signum, frame):
    raise _Stop()


def model_key() -> str:
    """Whose outputs a run produces: its experiment, or for a bisection node (bisect-<row>-<hash>) its row's,
    because a node runs the row's workload and model with part of the row's switches."""
    exp = os.environ.get("CARD_EXPERIMENT", "")
    m = re.fullmatch(r"bisect-(.+)-[0-9a-f]{8}", exp)
    return m.group(1) if m else exp


def signature() -> str:
    """What the "model" outputs: the same for both sides unless an effect says the outputs differ."""
    tag = model_key()
    if differs():
        tag += "|different"
    return hashlib.sha256(tag.encode()).hexdigest()[:16]


# -- tools ------------------------------------------------------------------------------------


def _dmon() -> int:
    """nvidia-smi dmon -s t: PCIe MB/s, one line per sample (synthetic, faster than the real 1 s)."""
    signal.signal(signal.SIGTERM, _stop)
    try:
        print("# gpu  rxpci  txpci\n# Idx   MB/s   MB/s", flush=True)
        while True:
            r = rng(str(time.time()))
            print(f"    0  {r.randint(800, 1600):5d}  {r.randint(100, 400):5d}", flush=True)
            time.sleep(0.05)
    except (_Stop, KeyboardInterrupt, BrokenPipeError):
        return 0


def _nsys_state(session: str) -> Path:
    return Path(os.environ.get("CARD_FAKE_STATE", ".")) / f"nsys-{re.sub(r'[^A-Za-z0-9_.-]', '_', session)}.txt"


def _nsys_report(out: str) -> None:
    """A synthetic report: the kernel list `nsys stats` prints later (start ns, duration ns, name)."""
    r = rng("nsys")
    t, rows = 0, []
    for i in range(400):
        t += r.choice((3_000, 8_000, 20_000, 2_500_000 if i % 50 == 0 else 6_000))
        d = r.randint(20_000, 120_000)
        rows.append(f"{t},{d},kernel_{i % 7}")
        t += d
        if i % 40 == 0:
            rows.append(f"{t},50000,[CUDA memcpy Host-to-Device]")
            t += 50_000
    Path(out + ".nsys-rep").write_text("\n".join(rows) + "\n", encoding="utf-8")


def nsys(args: list[str]) -> int:
    sub, rest = (args[0], args[1:]) if args else ("", [])
    opts, cmd, i = {}, [], 0
    while i < len(rest):
        a = rest[i]
        if a == "-o":
            opts["o"], i = rest[i + 1], i + 2
        elif a.startswith("-"):
            k, _, v = a.lstrip("-").partition("=")
            opts[k], i = v, i + 1
        else:
            cmd = rest[i:]
            break
    if sub == "profile":
        import subprocess

        code = subprocess.call(cmd)
        _nsys_report(opts["o"])
        return code
    if sub == "launch":
        os.execvp(cmd[0], cmd)
    if sub == "start":
        _nsys_state(opts["session"]).write_text(opts["o"], encoding="utf-8")
        return 0
    if sub == "stop":
        _nsys_report(_nsys_state(opts["session"]).read_text(encoding="utf-8"))
        return 0
    if sub == "stats":
        rep = Path(cmd[-1])
        print('"Start (ns)","Duration (ns)","CorrId","Name"')
        for n, line in enumerate(rep.read_text(encoding="utf-8").splitlines()):
            s, d, name = line.split(",", 2)
            print(f'{s},{d},{n},"{name}"')
        return 0
    return 0


def nvidia_smi(args: list[str]) -> int:
    prof = profile()
    q = next((a for a in args if a.startswith("--query-gpu=")), None)
    apps = next((a for a in args if a.startswith("--query-compute-apps=")), None)
    if apps:
        pat = prof.get("contended")
        if pat and fnmatch.fnmatchcase(os.environ.get("CARD_RUN_KEY", ""), pat):
            for p in prof.get("other_processes", ["4242, python3, 2048 MiB"]):
                print(p)
        return 0
    if args[:1] == ["dmon"]:
        return _dmon()
    if q is None:
        print("fake nvidia-smi -q: synthetic")
        return 0
    fields = q.split("=", 1)[1].split(",")
    if "-lms" in args:

        def sample():
            mib = float(prof.get("base_mib", 600)) + live_memory()
            r = rng(str(time.time()))
            live = {
                "memory.used": f"{mib:.0f}",
                "clocks.sm": f"{2400 + r.randint(-60, 60)}",
                "power.draw": "395.0",
                "temperature.gpu": "61",
                "timestamp": time.strftime("%Y/%m/%d %H:%M:%S", time.localtime())
                + f".{int(time.time() * 1000) % 1000:03d}",
                "utilization.gpu": f"{r.randint(70, 95) if live_memory() else 0}",
                "utilization.memory": f"{r.randint(25, 45) if live_memory() else 0}",
                "enforced.power.limit": f"{float(prof.get('power_limit_w', 400)):.2f}",
                "power.limit": f"{float(prof.get('power_limit_w', 400)):.2f}",
                "clocks.max.sm": "3090",
                "memory.total": "32607",
                "clocks_throttle_reasons.sw_power_cap": "Active" if r.random() < 0.3 else "Not Active",
                "clocks_throttle_reasons.hw_slowdown": "Not Active",
                "clocks_throttle_reasons.sw_thermal_slowdown": "Not Active",
                "pcie.link.gen.current": "5",
                "pcie.link.width.current": "16",
            }
            print(", ".join(live.get(f, "[N/A]") for f in fields), flush=True)

        signal.signal(signal.SIGTERM, _stop)
        try:
            while True:
                sample()
                time.sleep(0.05)
        except (_Stop, KeyboardInterrupt):
            try:
                print(flush=True)  # end a line the signal may have cut
                sample()
            except (BrokenPipeError, ValueError, RuntimeError):
                pass
            return 0
        except BrokenPipeError:
            return 0
    known = {
        "index": "0",
        "name": prof.get("gpu_name", "Fake RTX 5090 (synthetic)"),
        "uuid": prof.get("uuid", "GPU-fake-0000"),
        "pci.bus_id": "00000000:01:00.0",
        "driver_version": "000.00",
        "power.limit": f"{float(prof.get('power_limit_w', 400)):.2f} W",
        "power.default_limit": "575.00 W",
        "power.max_limit": "600.00 W",
        "clocks.sm": "2400 MHz",
        "clocks.max.sm": "3090 MHz",
        "clocks.mem": "14001 MHz",
        "clocks.max.mem": "14001 MHz",
        "pcie.link.gen.current": "5",
        "pcie.link.gen.max": "5",
        "pcie.link.width.current": "16",
        "pcie.link.width.max": "16",
        "memory.total": "32607 MiB",
        "memory.used": f"{float(prof.get('base_mib', 600)) + live_memory():.0f} MiB",
        "temperature.gpu": "40",
        "persistence_mode": "Enabled",
        "clocks_throttle_reasons.active": "0x0000000000000000",
        "timestamp": "2026/01/01 00:00:00.000",
        "utilization.gpu": "0 %",
        "utilization.memory": "0 %",
        "enforced.power.limit": f"{float(prof.get('power_limit_w', 400)):.2f} W",
        "clocks.applications.graphics": "2407 MHz",
        "clocks.applications.memory": "14001 MHz",
        "clocks_throttle_reasons.sw_power_cap": "Not Active",
        "clocks_throttle_reasons.hw_slowdown": "Not Active",
        "clocks_throttle_reasons.sw_thermal_slowdown": "Not Active",
    }
    unknown = [f for f in fields if f not in known]
    if unknown and len(fields) == 1:  # the real nvidia-smi refuses a field it does not know
        print(f'Field "{unknown[0]}" is not a valid field to query.', file=sys.stderr)
        return 2
    headers = {
        "power.limit": "power.limit [W]",
        "power.default_limit": "power.default_limit [W]",
        "power.max_limit": "power.max_limit [W]",
        "clocks.sm": "clocks.current.sm [MHz]",
        "clocks.max.sm": "clocks.max.sm [MHz]",
        "clocks.mem": "clocks.current.memory [MHz]",
        "clocks.max.mem": "clocks.max.memory [MHz]",
        "memory.total": "memory.total [MiB]",
        "memory.used": "memory.used [MiB]",
        # R535 and later name the header after the canonical field; the old name is an accepted alias
        "clocks_throttle_reasons.active": "clocks_event_reasons.active",
    }
    nounits = "nounits" in " ".join(args)
    vals = []
    for f in fields:
        v = known.get(f, "N/A")
        if nounits:
            v = v.split(" ")[0]
        vals.append(v)  # without nounits the real tool keeps the unit after the value
    if "noheader" not in " ".join(args):
        print(", ".join(headers.get(f, f) for f in fields))
    print(", ".join(vals))
    return 0


def arg(args: list[str], name: str, default=None):
    if name in args:
        return args[args.index(name) + 1]
    return default


def serve(args: list[str]) -> int:
    prof = profile()
    msg = failing("start")
    if msg:
        print(msg, file=sys.stderr)
        return 1
    messages()
    port = int(arg(args, "--port", "8080"))
    kv = value("kv_tokens", prof)
    runtime = value("runtime_mib", prof)
    print(
        f"KV capacity auto resolved={kv:.0f} tokens pages=1/1 runtime={runtime / 1024:.2f} GiB "
        f"free-after-weights={value('free_weights_mib', prof) / 1024:.2f} GiB free-after-startup=0.50 GiB headroom=1.00 GiB slack=0.10 GiB "
        f"graphs={value('graphs_mib', prof):.2f} MiB/64.00 MiB turn-checkpoints=1x76.00 MiB",
        flush=True,
    )
    note_memory(value("peak_mib", prof))
    log = arg(args, "--request-log-jsonl")
    if log:
        acc = value("acceptance", prof)
        # the per-request rate (serve_tok_s) is the client's decode_tok_s of the same run (same draw)
        total = 128 / value("decode_tok_s", prof)
        with open(log, "w", encoding="utf-8") as fh:
            for _ in range(6):
                fh.write(
                    json.dumps(
                        {
                            "event": "request_done",
                            "result": {"completion_tokens": 128},
                            "timings_seconds": {"total": total, "decode": 0.9 * total},
                            "speculative": {
                                "drafted_tokens": 1000,
                                "accepted_tokens": round(1000 * acc),
                                "rounds": 400,
                            },
                        }
                    )
                    + "\n"
                )
    if os.environ.get("SUROGATE_SERVE_ROUND_TIMING") == "1":
        ms = value("ms_per_token", prof)
        for _ in range(6):
            print(f"round-timing: boundary 0ms admit 0ms mixed 0ms/0 decode {ms * 500:.0f}ms/500", flush=True)
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class _Health(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), _Health)
    try:
        srv.serve_forever(poll_interval=0.05)
    except KeyboardInterrupt:
        pass
    return 0


def train(args: list[str], experimental: bool = False) -> int:
    cfg = Path(args[0]).read_text(encoding="utf-8") if args and Path(args[0]).exists() else ""
    # The top-level scalars of the config the run was given, for effects that match what the YAML says
    # (match = { CARD_CFG_RECOMPUTE = "auto" }).
    for k, v in re.findall(r'^([A-Za-z_][\w]*):[ \t]*"?([^"\n#]*?)"?[ \t]*(?:#.*)?$', cfg, re.MULTILINE):
        os.environ[f"CARD_CFG_{k.upper()}"] = v
    msg = failing("run")
    if msg:
        print(msg, file=sys.stderr)
        return 1
    messages()

    def key(k, d):
        m = re.search(rf'^{k}:[ \t]*("(?:[^"\\]|\\.)*"|[^\n#]*?)[ \t]*(?:#.*)?$', cfg, re.MULTILINE)
        if not m:
            return d
        v = m.group(1)
        return json.loads(v) if v.startswith('"') else v

    steps = int(key("max_steps", "10"))
    log = key("log_file", "train-log.json")
    note_memory(value("peak_mib"))
    tok_s = value("tok_s")
    base = random.Random(model_key())
    lines = []
    for s in range(steps):
        loss = 2.0 * math.exp(-s / 20) + base.random() * 0.01
        if differs() and s >= 3:
            loss += 1e-3
        step_tokens = 16384
        dur = int(1000 * step_tokens / (tok_s * (1 + rng(f"s{s}").gauss(0, 0.002))))
        lines.append(
            json.dumps(
                {
                    "log": "step",
                    "step": s,
                    "step_tokens": step_tokens,
                    "duration_ms": dur,
                    "loss": round(loss, 6),
                    "norm": round(1.0 + base.random(), 6),
                    "lr": 1e-4,
                }
            )
        )
        print(f":: step {s} loss {loss:.4f} | {tok_s / 1000:.1f}k tps | {dur} ms")
    lines.append(
        json.dumps(
            {
                "log": "eval",
                "step": steps,
                "eval_tokens": 1000,
                "duration_ms": int(value("eval_ms")),
                "loss": round(1.0 + (1e-4 if differs() else 0.0), 6),
            }
        )
    )
    if experimental:  # fork/experimental writes metrics.jsonl into output_dir
        out = Path(key("output_dir", "out"))
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "metrics.jsonl", "w", encoding="utf-8") as fh:
            for s in range(steps):
                sec = 16384 / (tok_s * (1 + rng(f"x{s}").gauss(0, 0.002)))
                fh.write(
                    json.dumps(
                        {
                            "step": s,
                            "step_seconds": sec,
                            "valid_tokens_per_second": 16384 / sec,
                            "peak_cuda_bytes": int(value("peak_mib") * 2**20),
                        }
                    )
                    + "\n"
                )
        return 0
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    Path(log).write_text("[\n" + ",\n".join("  " + x for x in lines) + "\n]\n", encoding="utf-8")
    # surogate/train/trainer.py always exports the final model (an adapter with lora: true) into output_dir
    out = Path(key("output_dir", "out"))
    if out.is_absolute():
        out.mkdir(parents=True, exist_ok=True)
        (out / ("adapter_model.safetensors" if key("lora", "true") == "true" else "model.safetensors")).write_bytes(
            b"0"
        )
    return 0


def _yaml_key(path: str | None, k: str) -> str | None:
    try:
        cfg = Path(path).read_text(encoding="utf-8") if path else ""
    except OSError:
        return None
    m = re.search(rf'^{k}:[ \t]*("(?:[^"\\]|\\.)*"|[^\n#]*?)[ \t]*(?:#.*)?$', cfg, re.MULTILINE)
    if not m:
        return None
    v = m.group(1)
    return json.loads(v) if v.startswith('"') else v


def grpo(args: list[str]) -> int:
    msg = failing("run")
    if msg:
        print(msg, file=sys.stderr)
        return 1
    # As surogate/grpo/native_colocate.py and native_checkpoint.py: orch.output_dir is a run_ directory inside
    # train.output_dir, and a train.output_dir that already holds a run is refused unless the config resumes.
    out = _yaml_key(arg(args, "--train"), "output_dir")
    run = _yaml_key(arg(args, "--orch"), "output_dir")
    if not out or not run or Path(run).resolve().parent != Path(out).resolve() or not Path(run).name.startswith("run_"):
        print("ValueError: orch.output_dir must be a run directory directly inside train.output_dir", file=sys.stderr)
        return 1
    if Path(out).exists() and any(Path(out).iterdir()):
        resume = str(_yaml_key(arg(args, "--train"), "resume_from_checkpoint")).lower() == "true"
        print(
            f"ValueError: {out} already holds a run"
            + ("; resuming from its checkpoint" if resume else "; set resume_from_checkpoint: true to resume it"),
            file=sys.stderr,
        )
        return 1
    Path(run).mkdir(parents=True, exist_ok=True)
    (Path(run) / "rollouts").mkdir(exist_ok=True)
    messages()
    note_memory(value("peak_mib"))
    for s in range(8):
        print(
            f"step={s} cycle={value('cycle_s') * (1 + rng(f'c{s}').gauss(0, 0.003)):.3f}s publish={value('publish_s'):.3f}s "
            f"pack={value('pack_s'):.3f}s batch_wait=0.010s receive=0.020s"
        )
        if s:
            print(f"Orchestrator resumed: checkpoint {s} ready (after {value('wait_ckpt_s'):.2f}s)")
    return 0


def http_bench(args: list[str]) -> int:
    msg = failing("run")
    if msg:
        print(msg, file=sys.stderr)
        return 1
    out = {
        "decode_tok_s": value("decode_tok_s"),
        "ttft_p50_ms": value("ttft_p50_ms"),
        "ttft_p99_ms": value("ttft_p99_ms"),
        "latency_p50_ms": value("latency_p50_ms"),
        "requests_ok": 50,
        "requests_failed": 0,
        "concurrency": int(arg(args, "--concurrency", "1")),
        "synthetic": True,
    }
    print(json.dumps(out, indent=2))
    return 0


def capture(args: list[str]) -> int:
    """greedy_diff / fusion_client / agentic_bench: `run ... --out F` writes outputs, `diff|compare A B` checks."""
    if args and args[0] in ("diff", "compare"):
        a = Path(args[1]).read_text() if Path(args[1]).exists() else None
        b = Path(args[2]).read_text() if Path(args[2]).exists() else None
        same = a is not None and a == b
        print("IDENTICAL" if same else "DIFFERENT")
        return 0 if same else 1
    msg = failing("run")
    if msg:
        print(msg, file=sys.stderr)
        return 1
    out = arg(args, "--out") or arg(args, "--jsonl")
    if out:
        Path(out).write_text(json.dumps({"signature": signature()}) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "decode_tok_s": value("decode_tok_s"),
                "ttft_p50_ms": value("ttft_p50_ms"),
                "warm_ttft_p50_ms": value("ttft_p50_ms"),
            }
        )
    )
    return 0


def check_tool(args: list[str]) -> int:
    msg = failing("check")
    if msg:
        print(msg)
        return 8
    print("100% tests passed, 0 tests failed (synthetic)")
    print("PASS ok IDENTICAL")
    return 0


def engine_cli(args: list[str]) -> int:
    msg = failing("run")
    if msg:
        print(msg, file=sys.stderr)
        return 1
    messages()
    print(f"summary     decode speed              {value('decode_tok_s'):.1f} tok/s", file=sys.stderr)
    print(f"summary     KV capacity               {value('kv_tokens'):.0f}", file=sys.stderr)
    print("generated ids " + signature(), file=sys.stderr)
    return 0


def bench(args: list[str]) -> int:
    msg = failing("run")
    if msg:
        print(msg, file=sys.stderr)
        return 1
    if "--chunked-only" in args and "--csv" in args:  # sinfer_gated_delta_net_bench --csv: header and one row
        t = arg(args, "--tokens", "1024")
        print("state_form,normalization,implementation,dtype,state_dim,qk_heads,value_heads,tokens,batch,...")
        print(
            f"running,pre_normalized,public.chunked.qk_pre_normalized,BF16,128,16,32,{t},1,32,0,0,0,0,0,9,"
            f"cold_l2,cuda_graph,5,20,{value('kernel_us'):.3f},1.0,2.0,1.0,1.0,,"
        )
    if "--bench" in args:  # sinfer_fp8bs_streamk_test --bench: one line a shape
        for case, k in (("8b-o-2048", 4096), ("8b-down-2048", 12288)):
            print(f"BENCH {case} T=2048 n=4096 k={k} mode=fake split=1 eager_us={value('split_us') / 2:.1f}")
    print(f"BENCH op=linear_add n=4096 k=4096 route=fake us={value('kernel_us'):.2f} gbps=1000.0 workspace=0 copies=1")
    print(f"synthetic value {value('decode_tok_s'):.2f}")
    return 0


def agentic(args: list[str]) -> int:
    msg = failing("run")
    if msg:
        print(msg, file=sys.stderr)
        return 1
    print(
        "SUMMARY "
        + json.dumps(
            {
                "warm_ttft_p50_s": value("ttft_p50_ms") / 1000.0,
                "warm_cache_misses": 1 if differs() else 0,
                "synthetic": True,
            }
        )
    )
    return 0


def sampling_client(args: list[str]) -> int:
    """serve_sampling_http.py: one JSON summary of a closed-loop window."""
    msg = failing("run")
    if msg:
        print(msg, file=sys.stderr)
        return 1
    out = {
        "output_tok_s": value("output_tok_s"),
        "tpot_p50_ms": value("tpot_p50_ms"),
        "tpot_p99_ms": value("tpot_p99_ms"),
        "ttft_p50_ms": value("ttft_p50_ms"),
        "requests_ok": 50,
        "requests_failed": 0,
        "concurrency": int(arg(args, "--concurrency", "1")),
        "synthetic": True,
    }
    print(json.dumps(out, indent=2))
    return 0


def lookup_client(args: list[str]) -> int:
    """serve_lookup_draft.py run: the outputs (for serve_greedy_diff.py diff) and one rate per kind of request."""
    msg = failing("run")
    if msg:
        print(msg, file=sys.stderr)
        return 1
    out = arg(args, "--out")
    if out:
        Path(out).write_text(
            json.dumps({"key": "fake:0", "variant": {}, "text": signature()}, sort_keys=True) + "\n", encoding="utf-8"
        )
    for kind in ("rewrite", "extract", "prose"):
        print(f"{kind}: 4 requests, 4000 decode tokens, {value(f'{kind}_tok_s'):.1f} tok/s after the first token")
    return 0


def burst_client(args: list[str]) -> int:
    """mtp_burst_ttft.py: the summary line, the packed round counter and the outputs file."""
    msg = failing("run")
    if msg:
        print(msg, file=sys.stderr)
        return 1
    n = int(arg(args, "--burst", "8"))
    top = value("burst_max_ttft_ms")
    print(
        f"burst {n} x 20 complete bursts: TTFT p50 {top * 0.6:.1f} ms, "
        f"per-burst max p50 {top:.1f} ms, max {top * 1.2:.1f} ms"
    )
    print(f"packed_prefill_rounds_total: +{value('packed_rounds'):.0f}")
    out = arg(args, "--out")
    if out:
        Path(out).write_text(json.dumps({"burst": 0, "index": 0, "text": signature()}) + "\n", encoding="utf-8")
    return 0


def hostmem(args: list[str]) -> int:
    """/usr/bin/time -v: run the wrapped (fake) command, then print its peak resident set as GNU time does."""
    rest = args
    if rest[1:3] == ["-m", "surogate_card.fake"]:  # the wrapped tool is itself a fake: [python, -m, module, name, ...]
        rest = rest[3:]
    code = main(rest) if rest else 0
    print(f"\tMaximum resident set size (kbytes): {value('host_peak_mib') * 1024:.0f}", file=sys.stderr)
    return code


def profile_reads(args: list[str]) -> int:
    """profile_reads.py gaps|ncu: the summary lines the real helper prints (synthetic)."""
    msg = failing("run")
    if msg:
        print(msg, file=sys.stderr)
        return 1
    if args[:1] == ["gaps"]:
        idle = min(0.9, max(0.0, value("idle_share")))
        line = {"busy_share": 1 - idle, "idle_share": idle, "gap_median_us": value("gap_median_us"),
                "gap_p90_us": value("gap_median_us") * 3, "kernels_per_ms": value("kernels_per_ms"),
                "kernel_median_us": value("kernel_us"), "short_gap_share": 0.6, "long_gap_share": 0.05,
                "synthetic": True}
        print("GAPS " + json.dumps(line, sort_keys=True))
        return 0
    for kernel in ("flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel", "fork_intgrid_dq_dk_dv_kernel"):
        for grid in ("128,16,1", "128,32,1"):
            head = f"NCU kernel={kernel} grid={grid}"
            print(f"{head} metric=gpu__time_duration.sum n=6 median={value('kernel_us') * 1000:.6g} unit=ns")
            print(f"{head} metric=dram__throughput.avg.pct_of_peak_sustained_elapsed n=6 median=41.5 unit=%")
            print(f"{head} metric=sm__throughput.avg.pct_of_peak_sustained_elapsed n=6 median=63.2 unit=%")
    return 0


def host_stream(args: list[str]) -> int:
    """fork/native/bench/host-stream/run.sh: one STREAM line with every thread, one with a single thread."""
    msg = failing("run")
    if msg:
        print(msg, file=sys.stderr)
        return 1
    for threads, share in ((16, 1.0), (1, 0.25)):
        gbs = value("host_triad_gbs") * share
        print(f"STREAM threads={threads} mib=1024 reps=10 copy_best_gbs={gbs:.1f} copy_median_gbs={gbs:.1f} "
              f"scale_best_gbs={gbs:.1f} scale_median_gbs={gbs:.1f} add_best_gbs={gbs:.1f} add_median_gbs={gbs:.1f} "
              f"triad_best_gbs={gbs:.1f} triad_median_gbs={gbs * 0.98:.1f} check=1.0")
    return 0


TOOLS = {
    "profile_reads": profile_reads,
    "host_stream_run": host_stream,
    "nvidia_smi": nvidia_smi,
    "nsys": nsys,
    "sampling_client": sampling_client,
    "lookup_client": lookup_client,
    "burst_client": burst_client,
    "hostmem": hostmem,
    "ctest": check_tool,
    "http_bench": http_bench,
    "greedy_diff": capture,
    "fusion_client": capture,
    "agentic_bench": agentic,
    "engine_cli": engine_cli,
}


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: python -m surogate_card.fake <tool> [args]", file=sys.stderr)
        return 2
    tool, args = argv[0], argv[1:]
    if tool == "surogate":
        sub = args[0] if args else ""
        if sub == "serve":
            return serve(args[1:])
        if sub == "sft":
            return train(args[1:])
        if sub.startswith("grpo"):
            return grpo(args[1:])
        return 0
    if tool == "exp_train":
        return train(args[1:] if args and args[0] == "exp-train" else args, experimental=True)
    if tool in TOOLS:
        return TOOLS[tool](args)
    if args[:1] == ["bench"]:
        return bench(args)
    if (tool.endswith("_test") and "--bench" not in args) or tool.startswith("check_"):
        return check_tool(args)
    return bench(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
