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

Running `run` again with the same --out resumes: finished steps are kept, the rest runs.
Exit codes: 0 finished; 3 stopped by the time budget or --max-new-steps (resume to continue);
130 interrupted by Ctrl-C (resume to continue); 2 usage or catalog error; 4 another card in the journal.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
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
    cat: C.Catalog, root: Path, inputs_file: Path | None, dry_run: bool, out: Path, fake: dict
) -> dict[str, str]:
    given: dict[str, str] = {}
    if inputs_file:
        data = tomllib.loads(inputs_file.read_text(encoding="utf-8"))
        given.update({k: str(v) for k, v in data.get("inputs", data).items() if not isinstance(v, dict)})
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


def build(args) -> tuple[C.Catalog, X.Context, J.Journal, dict]:
    root = Path(args.root).resolve()
    cat = C.load(Path(args.catalog))
    leaf = (
        ("quick-dry-run" if args.dry_run else "quick")
        if getattr(args, "quick", False)
        else ("dry-run" if args.dry_run else "run")
    )
    out = Path(args.out or (root / "build" / "card" / leaf)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    fake = {}
    fake_path = None
    if args.dry_run:
        fake_path = Path(args.fake_profile or DEFAULT_FAKE).resolve()
        fake = tomllib.loads(fake_path.read_text(encoding="utf-8"))
    inputs = resolve_inputs(cat, root, Path(args.inputs).resolve() if args.inputs else None, args.dry_run, out, fake)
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
    )
    return cat, ctx, J.Journal(out), fake


def cmd_run(args) -> int:
    cat, ctx, journal, fake = build(args)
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
        on_progress=(lambda sx: R.write(ctx.out, R.build(sx, "running"))) if args.quick else None,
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
            journal.save()
            sess.card = None
    if not sess.selected:
        print("fork/dev card: --ids 没有选中任何实验", file=sys.stderr)
        return 2
    print(
        f"fork/dev card: {len(sess.selected)} 个实验，输出 {ctx.out}"
        + ("（dry-run，合成数据）" if ctx.dry_run else ""),
        file=sys.stderr,
    )
    state = "done"
    code = 0
    try:
        state = sess.run()
        code = 0 if state == "done" else 3
    except KeyboardInterrupt:
        X.kill_all()
        state = "interrupted"
        code = 130
        print("\nfork/dev card: 已中断；用同样的命令再运行一次即可续跑。", file=sys.stderr)
    finally:
        X.kill_all()
        res = R.build(sess, state)
        R.write(ctx.out, res)
        print(
            f"fork/dev card: {ctx.out / 'index.html'}  {ctx.out / 'results.json'}  {ctx.out / 'best.env'}",
            file=sys.stderr,
        )
    return code


def cmd_list(args) -> int:
    cat, ctx, journal, fake = build(args)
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
    extra = "不含二分" if args.quick else "不含合并运行"
    print(f"可运行的实验合计约 {total / 3600:.1f} 小时（按目录表的 est_s 估计，{extra}；不是测量）")
    return 0


def cmd_report(args) -> int:
    cat, ctx, journal, fake = build(args)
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
    res = R.build(sess, "done" if not sess.skipped else "budget")
    R.write(ctx.out, res)
    print(ctx.out / "index.html")
    return 0


def cmd_check(args) -> int:
    cat = C.load(Path(args.catalog))
    print(f"{args.catalog}: {len(cat.experiments)} 个实验，{len(cat.workloads)} 个负载，{len(cat.inputs)} 个输入")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="fork/dev card", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--root", default=str(CARD.parents[1]))
    p.add_argument("--catalog", default=str(DEFAULT_CATALOG))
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
            s.add_argument("--max-new-steps", type=int, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.cmd is None:
        p.print_help()
        return 2
    if args.cmd in ("run", "list", "report") and args.dry_run is False and getattr(args, "fake_profile", None):
        p.error("--fake-profile needs --dry-run")
    try:
        return {"run": cmd_run, "list": cmd_list, "report": cmd_report, "check": cmd_check}[args.cmd](args)
    except C.CatalogError as err:
        print(f"fork/dev card: 目录表错误：{err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
