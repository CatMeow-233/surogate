"""Command line of `fork/dev card`.

    fork/dev card run    [--out DIR] [--ids ID,...|--max-priority N] [--budget 8h] [--inputs FILE] [--gpu N] [--repeats N]
                         [--dry-run [--fake-profile FILE]] [--retry-failed] [--keep-env] [--tool NAME=CMD]
    fork/dev card run --quick [--budget 9h] ...               the all-on rows (ALL-*): every switch of a workload
                                                              together against the default, then a bisection
                                                              of the rows that fail or are not better
    fork/dev card run --quick --profile timeline|metrics ...  plus one nsys run per side of each row (idle time,
                                                              gaps between kernels; metrics: DRAM bandwidth)
    fork/dev card run ... --counters base                    the nvidia-smi sampler of before (4 fields, no dmon)
    fork/dev card list   [--ids ID,...] [--inputs FILE]       what would run, and what is missing
    fork/dev card report --out DIR                            rebuild results.json, index.html, best.env
    fork/dev card check                                       validate the catalog

Running `run` again with the same --out resumes: finished steps are kept, the rest runs. `report` judges
from the journal: the inputs, tools, catalog snapshot (<out>/catalog/) and prerequisites a session used.
Exit codes: 0 finished; 3 stopped by the time budget, --max-new-steps or a full disk (resume to continue);
130 interrupted by Ctrl-C, SIGTERM or SIGHUP (resume to continue; a signal ignored at the start, as nohup
ignores SIGHUP, stays ignored); 2 usage or catalog error; 4 another card in
the journal, mixed modes, another session holding the output directory, or a state.json that cannot be read (nor
its backup state.json.bak).
"""

from __future__ import annotations

import argparse
import fcntl
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tomllib
from pathlib import Path

from . import catalog as C
from . import execute as X
from . import journal as J
from . import report as R
from . import session as S

HERE = Path(__file__).resolve().parent
CARD = HERE.parents[1]
DEFAULT_CATALOG = CARD / "experiments.toml"
DEFAULT_FAKE = CARD / "fake" / "profile.toml"


def parse_budget(text: str | None) -> float | None:
    if not text:
        return None
    m = re.fullmatch(r"\s*([\d.]+)\s*([smhd]?)\s*", text)
    if not m:
        raise argparse.ArgumentTypeError(f"bad budget {text!r}: use 3600, 90m, 8h or 2d")
    return float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]


def env_name(iid: str) -> str:
    return "CARD_INPUT_" + re.sub(r"[^A-Za-z0-9]", "_", iid).upper()


def resolve_inputs(
    cat: C.Catalog,
    root: Path,
    inputs_file: Path | None,
    dry_run: bool,
    out: Path,
    fake: dict,
    problems: dict[str, str] | None = None,
) -> dict[str, str]:
    """Input id -> path or hub id. problems (when given) collects what was given but cannot be used: a path
    that does not exist, or a key of the inputs file that names no input."""
    problems = {} if problems is None else problems
    given: dict[str, str] = {}
    if inputs_file:
        data = tomllib.loads(inputs_file.read_text(encoding="utf-8"))
        given.update({k: str(v) for k, v in data.get("inputs", data).items() if not isinstance(v, dict)})
        for k in given:
            if k not in cat.inputs:
                problems[k] = f"{inputs_file} 中的 {k} 不是目录表里的输入 id"
    resolved = {}
    for iid, spec in cat.inputs.items():
        val = os.environ.get(env_name(iid)) or given.get(iid)
        if dry_run:
            if iid in fake.get("missing_inputs", []):
                continue
            # Repository files are real; models resolve to their hub id; owner files become stand-ins.
            repo = Path(spec["path"].replace("{root}", str(root))) if "path" in spec else None
            if repo is not None and repo.exists():
                resolved[iid] = str(repo)
            elif spec.get("hub"):
                resolved[iid] = spec["hub"]
            else:
                fdir = out / "fake-inputs"
                fdir.mkdir(parents=True, exist_ok=True)
                p = fdir / iid
                if not p.exists():
                    p.write_text("model: fake/model\noutput_dir: ./unused\nmax_steps: 20\n", encoding="utf-8")
                resolved[iid] = str(p)
            continue
        if val is None and spec.get("hub"):
            val = spec["hub"]
        if val is None and "path" in spec:
            p = Path(spec["path"].replace("{root}", str(root)))
            if p.exists():
                val = str(p)
        if val is None:
            continue
        if not spec.get("hub") or val != spec.get("hub"):
            p = Path(val).expanduser()
            if not p.is_absolute():
                p = (inputs_file.parent if inputs_file else Path.cwd()) / p
            if not p.exists():
                src = env_name(iid) if os.environ.get(env_name(iid)) else str(inputs_file or "")
                problems[iid] = f"给出的路径不存在：{p}（{src}）"
                continue
            val = str(p)
        resolved[iid] = val
    return resolved


def current_uuid(runner: X.Runner, env: dict) -> str | None:
    smi = runner.tools.get("nvidia_smi")
    if not smi:
        return None
    sel = ["-i", runner.ctx.gpu] if runner.ctx.gpu != "" else []
    try:
        r = subprocess.run(
            smi + sel + ["--query-gpu=uuid", "--format=csv,noheader"],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else None
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return None


def out_dir(args) -> Path:
    root = Path(args.root).resolve()
    leaf = (
        ("quick-dry-run" if args.dry_run else "quick")
        if getattr(args, "quick", False)
        else ("dry-run" if args.dry_run else "run")
    )
    return Path(args.out or (root / "build" / "card" / leaf)).resolve()


SNAPSHOT = "catalog"  # <out>/catalog/: the catalog and its profiles as the last session ran them


def snapshot_catalog(cat: C.Catalog, out: Path) -> None:
    """Copy the catalog and its profiles into <out>/catalog/, so that `report` judges with what ran."""
    dest = out / SNAPSHOT
    tmp = out / (SNAPSHOT + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    shutil.copyfile(cat.path, tmp / "catalog.toml")
    prof = Path(cat.path).parent / "profiles"
    if prof.is_dir():
        shutil.copytree(prof, tmp / "profiles")
    if dest.exists():
        shutil.rmtree(dest)
    os.replace(tmp, dest)


def build(args) -> tuple[C.Catalog, X.Context, J.Journal, dict]:
    root = Path(args.root).resolve()
    out = out_dir(args)
    catalog = args.catalog
    if catalog is None and args.cmd == "report" and (out / SNAPSHOT / "catalog.toml").exists():
        catalog = out / SNAPSHOT / "catalog.toml"
    cat = C.load(Path(catalog or DEFAULT_CATALOG))
    out.mkdir(parents=True, exist_ok=True)
    fake = {}
    fake_path = None
    if args.dry_run:
        fake_path = Path(args.fake_profile or DEFAULT_FAKE).resolve()
        fake = tomllib.loads(fake_path.read_text(encoding="utf-8"))
    problems: dict[str, str] = {}
    inputs = resolve_inputs(
        cat, root, Path(args.inputs).resolve() if args.inputs else None, args.dry_run, out, fake, problems
    )
    overrides = {}
    for t in args.tool or []:
        name, _, cmd = t.partition("=")
        overrides[name] = shlex.split(cmd)
    ctx = X.Context(
        root=root,
        out=out,
        gpu=str(args.gpu),
        dry_run=args.dry_run,
        fake_profile=fake_path,
        inputs=inputs,
        keep_env=args.keep_env,
        port=int(args.port or cat.defaults.get("port", 18080)),
        tool_override=overrides,
        counters=getattr(args, "counters", None) or "full",
        input_problems=problems,
        inputs_file=Path(args.inputs).resolve() if args.inputs else None,
    )
    return cat, ctx, J.Journal(out), fake


def lock_out(out: Path):
    """An exclusive flock on <out>/state.json.lock for the life of this process (the kernel drops it when the
    process ends, also after a crash or SIGKILL). None, with the holder's line, when another session holds it."""
    out.mkdir(parents=True, exist_ok=True)
    fh = open(out / "state.json.lock", "a+", encoding="utf-8")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.seek(0)
        who = fh.read().strip()
        fh.close()
        return None, who
    fh.seek(0)
    fh.truncate()
    fh.write(f"pid {os.getpid()} {J.now()}\n")
    fh.flush()
    return fh, ""


def locked_message(out: Path, who: str) -> str:
    return (
        f"fork/dev card: 另一个会话正在使用 {out}（{who or '持有锁'}）；等它结束（或停掉它）再续跑，或者换一个 --out。"
    )


def _save(journal: J.Journal) -> bool:
    try:
        journal.save()
        return True
    except OSError as err:
        print(
            f"fork/dev card: 磁盘空间不够，写 state.json 失败（{err}）；腾出空间后用同样的命令续跑。", file=sys.stderr
        )
        return False


def _interrupt(signum, frame):
    raise KeyboardInterrupt(signal.Signals(signum).name)


def cmd_run(args) -> int:
    cat, ctx, journal, fake = build(args)
    lock, who = lock_out(ctx.out)
    if lock is None:
        print(locked_message(ctx.out, who), file=sys.stderr)
        return 4
    try:
        return _run_locked(args, cat, ctx, journal, fake)
    finally:
        lock.close()


def _run_locked(args, cat, ctx, journal, fake) -> int:
    journal = J.Journal(ctx.out)  # read again under the lock: another session may have written it meanwhile
    X.PIDFILE = ctx.out / "children.json"
    left = X.leftovers(X.PIDFILE)
    if left:
        print(
            f"fork/dev card: 上一个会话留下 {len(left)} 个进程还在运行，已停掉："
            + "、".join(f"{r['pid']}（{r.get('cmd', '')}）" for r in left),
            file=sys.stderr,
        )
    if (
        journal.data.get("dry_run") is not None
        and journal.data["steps"]
        and bool(journal.data.get("dry_run")) != args.dry_run
    ):
        print(
            "fork/dev card: 这个输出目录里的结果来自"
            + ("dry-run" if journal.data.get("dry_run") else "真实运行")
            + "，不能混在一起；换一个 --out。",
            file=sys.stderr,
        )
        return 4
    legacy = J.legacy_steps(journal.data)
    if legacy:
        # Written by a card that did not record what a step ran: they cannot be told apart from steps of a changed
        # catalog, so they are measured again. The records stay in state.json under legacy_steps.
        eids = sorted({str(r.get("experiment") or k.split(":")[1]) for k, r in legacy.items()})
        print(
            f"fork/dev card: {len(legacy)} 个步骤由旧版本的 card 写成（没有记下运行的内容），不再使用，重测："
            + "、".join(eids[:8])
            + ("等" if len(eids) > 8 else "")
            + "；原始记录留在 state.json 的 legacy_steps。",
            file=sys.stderr,
        )
        journal.data.setdefault("legacy_steps", {}).update(legacy)
        for k in legacy:
            del journal.data["steps"][k]
        if not _save(journal):
            return 3
    sess = S.Session(
        cat,
        ctx,
        journal,
        ids=args.ids.split(",") if args.ids else None,
        max_priority=args.max_priority,
        budget_s=parse_budget(args.budget),
        repeats=args.repeats,
        max_new_steps=args.max_new_steps,
        retry_failed=args.retry_failed,
        fake_profile_data=fake,
        quick=args.quick,
        on_progress=(lambda sx: _write_family(sx, ctx.out, "running")) if args.quick else None,
        profile=args.profile,
    )
    if args.quick and journal.data.get("sessions") and not journal.data["sessions"][-1].get("quick"):
        print(
            "fork/dev card: 这个输出目录里是完整会话的结果，快速会话换一个 --out（默认 build/card/quick）。",
            file=sys.stderr,
        )
        return 4
    if not args.quick and journal.data.get("sessions") and journal.data["sessions"][-1].get("quick"):
        print("fork/dev card: 这个输出目录里是快速会话（--quick）的结果，完整会话换一个 --out。", file=sys.stderr)
        return 4
    old = S.M.fingerprint(journal.data.get("machine"))
    if old:
        now = current_uuid(sess.runner, ctx.base_env())
        if now and now != old and not args.new_card:
            print(
                f"fork/dev card: {ctx.out} 中的结果来自另一张卡（{old}），现在是 {now}。不同的卡不能混在一次比较里；"
                "换一个 --out，或加 --new-card 丢掉旧卡的全部步骤，在这张卡上从头测。",
                file=sys.stderr,
            )
            return 4
        if now and now != old and args.new_card:
            # Every step was measured on the old card (checks included: they run on the GPU too), so none
            # is kept; the journal only remembers that they existed.
            journal.data.setdefault("previous_cards", []).append(
                {"uuid": old, "steps_dropped": len(journal.steps), "dropped": J.now()}
            )
            journal.data["steps"] = {}
            journal.data["machine"] = None
            if not _save(journal):
                return 3
            sess.card = None
    first = next((s.get("settings") for s in journal.data.get("sessions", []) if s.get("settings")), None)
    sess.settings = S.M.settings(sess.runner, ctx.base_env())
    changed = S.M.settings_changed(first, sess.settings)
    if changed:
        what = "；".join(f"{f}：第一个会话 {a}，现在 {b}" for f, (a, b) in changed.items())
        if not args.accept_settings:
            print(
                f"fork/dev card: 卡的设置与这个输出目录的第一个会话不同（{what}）。重启机器会把功率上限与时钟锁定"
                "恢复成默认值：先照第一个会话重新设置（例如 sudo nvidia-smi -i 0 -pl 400，锁过时钟的再锁一次），"
                "再用同样的命令续跑；有意改用新设置时加 --accept-settings（之后测的步骤与之前的混在同一个比较里）。",
                file=sys.stderr,
            )
            return 4
        sess.settings_changed = changed
        print(f"fork/dev card: 卡的设置与第一个会话不同（{what}），按 --accept-settings 继续。", file=sys.stderr)
    if not sess.selected:
        print("fork/dev card: --ids 没有选中任何实验", file=sys.stderr)
        return 2
    print(
        f"fork/dev card: {len(sess.selected)} 个实验，输出 {ctx.out}"
        + ("（dry-run，合成数据）" if ctx.dry_run else ""),
        file=sys.stderr,
    )
    try:
        snapshot_catalog(cat, ctx.out)
    except OSError as err:
        print(f"fork/dev card: 不能把目录表复制到 {ctx.out / SNAPSHOT}：{err}", file=sys.stderr)
        return 3
    state = "done"
    code = 0
    # A signal that the caller ignores (nohup ignores SIGHUP) stays ignored: an unattended session started under
    # nohup must survive the ssh logout it was started for.
    old = {
        sig: signal.signal(sig, _interrupt)
        for sig in (signal.SIGTERM, signal.SIGHUP)
        if signal.getsignal(sig) is not signal.SIG_IGN
    }
    try:
        state = "crashed"  # until run() returns: an error that escapes it must not leave a page that says done
        state = sess.run()
        code = 0 if state == "done" else 3
    except KeyboardInterrupt as err:
        for sig in old:
            signal.signal(sig, signal.SIG_IGN)  # a second signal must not cut the cleanup short
        X.kill_all()
        state = "interrupted"
        code = 130
        how = f"（{err}）" if str(err) else ""
        print(f"\nfork/dev card: 已中断{how}；用同样的命令再运行一次即可续跑。", file=sys.stderr)
    finally:
        for sig in old:
            signal.signal(sig, signal.SIG_IGN)
        X.kill_all()
        try:
            sess.finish(state)
            _write_family(sess, ctx.out, state)
            print(
                f"fork/dev card: {ctx.out / 'index.html'}  {ctx.out / 'results.json'}  {ctx.out / 'best.env'}",
                file=sys.stderr,
            )
        except OSError as err:
            print(
                f"fork/dev card: 写结果失败（{err}）；state.json 里已完成的步骤还在，腾出空间后用 report 或续跑重写。",
                file=sys.stderr,
            )
            code = code or 3
        for sig, h in old.items():
            signal.signal(sig, h)
    return code


def _write_family(sess, out: Path, state: str) -> None:
    """The page, results.json and best.env of every session of the directory (as report writes them)."""
    with sess.family_view():
        R.write(out, R.build(sess, state))


def cmd_list(args) -> int:
    cat, ctx, journal, fake = build(args)
    for iid, why in sorted(ctx.input_problems.items()):
        print(f"输入 {iid}：{why}")
    sess = S.Session(
        cat,
        ctx,
        journal,
        ids=args.ids.split(",") if args.ids else None,
        max_priority=args.max_priority,
        repeats=args.repeats,
        fake_profile_data=fake,
        quick=args.quick,
    )
    total, groups = 0.0, set()
    r = sess.repeats
    for e in sess.selected:
        p = sess.prerequisites(e)
        st = "可运行" if p["ok"] else R.STATUS_ZH.get(p["status"], p["status"]) + "：" + p.get("why", "")
        est = 0.0
        if p["ok"]:
            w = cat.workloads[e.workload]
            one = sess.estimate(e)
            runs = int(e.raw.get("repeats", 1))
            if e.mode == "ab":
                cmp = sess.compare_spec(e)
                runs = 2 + (1 if isinstance(cmp, dict) and cmp.get("baseline_twice") else 0)
                runs += (0 if args.quick else int(w.get("warmup_runs", cat.defaults.get("warmup_runs", 1)))) + 2 * r
                g = S.group_key(cat, e)
                if g not in groups and not args.quick:
                    groups.add(g)
                    runs += 2 * int(cat.defaults.get("noise_repeats", r))
            est = runs * one + 60 * len(e.checks)
            total += est
        print(f"{e.id:30s} {e.topic:12s} {e.mode:6s} {e.cls:10s} {est / 3600:5.1f} h  {st}")
    extra = "不含加测与二分" if args.quick else "不含加测与合并运行"
    print(f"可运行的实验合计约 {total / 3600:.1f} 小时（按目录表的 est_s 估计，{extra}；不是测量）")
    return 0


def result_dirs(root: Path) -> list[Path]:
    """The directories under build/card that hold at least one session."""
    found = []
    base = root / "build" / "card"
    for st in sorted(base.glob("*/" + J.STATE)) if base.is_dir() else []:
        try:
            if J.Journal(st.parent).data.get("sessions"):
                found.append(st.parent)
        except (OSError, ValueError):
            continue
    return found


def cmd_report(args) -> int:
    """Rebuild results.json, the page and best.env from the journal, with what the sessions used: their inputs,
    tools, catalog snapshot, prerequisites, dry-run flag and fake profile, and the last session's end state."""
    out = out_dir(args)
    journal = J.Journal(out) if (out / J.STATE).exists() else None
    sessions = (journal.data.get("sessions") or []) if journal else []
    if not sessions:
        # Nothing to judge: writing a page of live prerequisites here would look like a result.
        print(f"fork/dev card: {out} 里没有任何会话的结果，没有写页面。", file=sys.stderr)
        dirs = [d for d in result_dirs(Path(args.root).resolve()) if d != out]
        if dirs:
            print("有结果的目录：" + "  ".join(str(d) for d in dirs) + "（用 --out 指定）", file=sys.stderr)
        return 2
    legacy = J.legacy_steps(journal.data)
    if legacy:
        eids = sorted({str(r.get("experiment") or k.split(":")[1]) for k, r in legacy.items()})
        print(
            f"fork/dev card: {out} 里有 {len(legacy)} 个步骤由旧版本的 card 写成（没有记下运行的内容），"
            f"这个版本不能判定它们（{'、'.join(eids[:6])}{'等' if len(eids) > 6 else ''}）；没有改写页面与 best.env。"
            "用同样的 run 命令续跑会重测这些步骤，之后再 report。",
            file=sys.stderr,
        )
        return 4
    if journal.data.get("dry_run") and not args.dry_run:
        # The journal read from `out` is a dry run: judge it there (the default directory of a dry run is another
        # one, which may have no session at all).
        args.out = str(out)
        args.dry_run = True
        recorded = next((sx.get("fake_profile") for sx in reversed(sessions) if sx.get("fake_profile")), None)
        if args.fake_profile is None and recorded and Path(recorded).exists():
            args.fake_profile = recorded
    lock, who = lock_out(out)
    if lock is None:
        print(locked_message(out, who), file=sys.stderr)
        return 4
    try:
        return _report_locked(args)
    finally:
        lock.close()


def _report_locked(args) -> int:
    cat, ctx, journal, fake = build(args)
    sessions = journal.data.get("sessions") or []
    recorded_inputs: dict = {}
    recorded_tools: dict = {}
    for sx in sessions:
        recorded_inputs.update(sx.get("inputs") or {})
        recorded_tools.update(sx.get("tools") or {})
    if recorded_inputs and not args.inputs:
        ctx.inputs = recorded_inputs
    sess = S.Session(
        cat,
        ctx,
        journal,
        ids=args.ids.split(",") if args.ids else None,
        max_priority=args.max_priority,
        repeats=args.repeats or (journal.data["sessions"][-1].get("repeats") if journal.data.get("sessions") else None),
        fake_profile_data=fake,
        quick=args.quick or bool(journal.data.get("sessions") and journal.data["sessions"][-1].get("quick")),
    )
    if journal.data.get("sessions") and not args.ids:
        seen = {i for sx in journal.data["sessions"] for i in sx["ids"]}
        sess.selected = [e for e in cat.experiments if e.id in seen]
        sess.set_family()
    for name, tool in recorded_tools.items():
        sess.runner.tools[name] = tool
    if not args.inputs:
        sess.recorded_prereq = journal.data.get("prereq") or None
    last = sessions[-1] if sessions else {}
    sess.skipped = dict(last.get("skipped") or {})
    # A session ends through finish(), which records its state and end time. Without them it was killed (kill -9,
    # OOM, a crash, a power cut): it cannot still be running, because report holds the lock that run holds.
    # A session of a card older than that rule (no "catalog" either) recorded no end state at all.
    if last.get("ended"):
        state = last.get("state") or "done"
    else:
        state = "unfinished" if "catalog" in last else "unknown"
    try:
        res = R.build(sess, state)
        R.write(ctx.out, res)
    except OSError as err:
        print(f"fork/dev card: 写结果失败：{err}", file=sys.stderr)
        return 3
    print(ctx.out / "index.html")
    return 0


def cmd_check(args) -> int:
    args.catalog = args.catalog or str(DEFAULT_CATALOG)
    cat = C.load(Path(args.catalog))
    print(f"{args.catalog}: {len(cat.experiments)} 个实验，{len(cat.workloads)} 个负载，{len(cat.inputs)} 个输入")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="fork/dev card", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--root", default=str(CARD.parents[1]))
    p.add_argument(
        "--catalog", default=None, help="the catalog (default fork/card/experiments.toml; report: <out>/catalog/)"
    )
    sub = p.add_subparsers(dest="cmd")
    for name in ("run", "list", "report", "check"):
        s = sub.add_parser(name)
        s.add_argument("--out")
        s.add_argument("--ids")
        s.add_argument("--inputs", help='TOML file: <input id> = "<path>" (see fork/docs/card.md)')
        s.add_argument("--gpu", default="0")
        s.add_argument("--dry-run", action="store_true")
        s.add_argument("--fake-profile")
        s.add_argument("--keep-env", action="store_true")
        s.add_argument("--port")
        s.add_argument("--tool", action="append")
        s.add_argument("--repeats", type=int)
        s.add_argument(
            "--quick",
            action="store_true",
            help="the all-on rows ALL-* (every switch of a workload against the default; default out build/card/quick)",
        )
        s.add_argument(
            "--max-priority",
            type=int,
            default=1,
            help="without --ids: experiments up to this priority (default 1, the first session; 9 = all)",
        )
        if name == "run":
            s.add_argument(
                "--profile",
                choices=("off", "timeline", "metrics"),
                default="off",
                help="with --quick: one more run per side of each row under nsys (timeline: idle time and gaps "
                "between kernels; metrics: plus DRAM bandwidth from nsys GPU metrics); never a speed result",
            )
            s.add_argument(
                "--counters",
                choices=("full", "base"),
                default="full",
                help="full (default): nvidia-smi extra fields and dmon for the 卡用得多满 section; base: the sampler of "
                "before (memory.used, clocks.sm, power.draw, temperature.gpu; no dmon, no field probe)",
            )
            s.add_argument("--budget")
            s.add_argument("--retry-failed", action="store_true")
            s.add_argument("--new-card", action="store_true")
            s.add_argument(
                "--accept-settings",
                action="store_true",
                help="resume although the power limit, application clocks or persistence mode differ from the first "
                "session of --out (a reboot resets them)",
            )
            s.add_argument("--max-new-steps", type=int, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.cmd is None:
        p.print_help()
        return 2
    if args.cmd in ("run", "list", "report") and args.dry_run is False and getattr(args, "fake_profile", None):
        p.error("--fake-profile needs --dry-run")
    if getattr(args, "repeats", None) is not None and args.repeats < 2:
        p.error("--repeats 至少是 2：每侧 1 次时 t 检验没有自由度，计划的第一轮判不出任何一行")
    try:
        return {"run": cmd_run, "list": cmd_list, "report": cmd_report, "check": cmd_check}[args.cmd](args)
    except C.CatalogError as err:
        print(f"fork/dev card: 目录表错误：{err}", file=sys.stderr)
        return 2
    except J.JournalError as err:
        print(f"fork/dev card: {err}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    sys.exit(main())
