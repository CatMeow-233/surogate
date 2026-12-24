"""The experiment catalog: loading, validation, matrix expansion and placeholder substitution.

The catalog is data. A later package adds an [[experiment]] (and, when it needs a new kind of run, a
[workload.<name>]); it does not add code. Every string in a command may hold placeholders:

  {root} {work} {port} {gpu} {python}   values the harness supplies for each run
  {model}                               the resolved path of the side's model input
  {input.<id>}                          the resolved path of any other input (config, data, prompt)
  {a} {b}                               the work directories of the two capture runs (compare only)
  {<var>}                               a workload or experiment variable (vars tables, matrix axes)

An argv element that is exactly "{tool.<name>}" or "{args}" is replaced by several elements: the
tool's command, or the side's extra arguments. Unknown placeholders are errors at load time.

The all-on rows (ids ALL-*, topic "ALL") take their B environment from switch profiles
(fork/card/profiles/<name>.env next to the catalog, see profiles.py): `profiles = ["serve-gguf"]`. They list
what they leave out and why in `excluded`. `fork/dev card run --quick` runs them; other sessions only when
--ids names them.
"""

from __future__ import annotations

import copy
import itertools
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from . import SCHEMA
from . import profiles as P

CLASSES = ("identical", "tolerance", "different")
MODES = ("ab", "record", "manual")
METRIC_KINDS = ("speed", "memory", "capacity", "quality", "info")
BETTER = ("higher", "lower", "none")
READERS = ("json", "regex", "train_log", "jsonl", "gpu", "run")
SOURCES = ("client", "server", "stdout", "stderr", "log")
AGGS = ("last", "first", "median", "max", "min", "sum", "count", "ratio_of_sums", "list")
ALL_PREFIX = "ALL-"
RULE_KEYS = ("metric", "min_ratio", "max_ratio", "min_delta", "max_delta", "b_min", "b_max", "verdict", "text")

PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_.\-]*)\}")
HARNESS_VARS = ("root", "work", "port", "gpu", "python", "model", "a", "b", "label")


class CatalogError(ValueError):
    pass


@dataclass
class Side:
    env: dict[str, str] = field(default_factory=dict)
    args: list[str] = field(default_factory=list)
    set: dict[str, str] = field(default_factory=dict)
    model: str | None = None

    def is_env_only(self) -> bool:
        return not self.args and not self.set and self.model is None


@dataclass
class Experiment:
    id: str
    topic: str
    title: str
    source: str
    mode: str
    cls: str
    workload: str | None
    model: str | None
    vars: dict
    a: Side
    b: Side
    check_env_b: dict[str, str]
    checks: list[dict]
    b_expect: list[str]
    b_reject: list[str]
    compare: dict | None
    primary: str | None
    reads: list[str]
    expect: list[dict]
    refute: list[dict]
    pass_text: str
    refute_text: str
    reads_text: str
    needs: list[str]
    priority: int
    est_s: float | None
    manual_reason: str
    combines: str
    raw: dict
    profile_vars: list = field(default_factory=list)  # profiles.Var of an all-on row, in file order
    # [{on, off}]: B passes only when some key (group 1 of `on`) has no `off` line with the same key; a pick line
    # printed before a launcher can still decline it proves nothing alone
    b_effect: list = field(default_factory=list)
    excluded: list = field(default_factory=list)  # what an all-on row leaves out, and why

    @property
    def index_key(self) -> str:
        return self.id

    @property
    def all_on(self) -> bool:
        return self.id.startswith(ALL_PREFIX)


@dataclass
class Catalog:
    path: Path
    defaults: dict
    tools: dict[str, list[list[str]]]
    inputs: dict[str, dict]
    workloads: dict[str, dict]
    experiments: list[Experiment]
    probes: dict[str, list[str]] = field(default_factory=dict)  # tool -> arguments a candidate must accept (exit 0)

    def experiment(self, eid: str) -> Experiment:
        for e in self.experiments:
            if e.id == eid:
                return e
        raise KeyError(eid)


def _str_dict(value, where: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise CatalogError(f"{where}: expected a table")
    return {str(k): str(v) for k, v in value.items()}


def _side(value, where: str) -> Side:
    value = value or {}
    unknown = set(value) - {"env", "args", "set", "model"}
    if unknown:
        raise CatalogError(f"{where}: unknown keys {sorted(unknown)}")
    args = value.get("args", [])
    if not isinstance(args, list):
        raise CatalogError(f"{where}.args: expected a list")
    return Side(
        env=_str_dict(value.get("env"), where + ".env"),
        args=[str(a) for a in args],
        set=_str_dict(value.get("set"), where + ".set"),
        model=value.get("model"),
    )


def _substitute_obj(obj, mapping: dict):
    """Replace {axis} placeholders of matrix axes inside every string of a nested structure."""
    if isinstance(obj, str):
        return PLACEHOLDER.sub(lambda m: str(mapping[m.group(1)]) if m.group(1) in mapping else m.group(0), obj)
    if isinstance(obj, list):
        return [_substitute_obj(x, mapping) for x in obj]
    if isinstance(obj, dict):
        return {_substitute_obj(k, mapping): _substitute_obj(v, mapping) for k, v in obj.items()}
    return obj


def expand_matrix(raw: dict) -> list[dict]:
    """An experiment with `matrix = {axis = [values]}` becomes one experiment per combination.

    The id gets "-<axis><value>" per axis (or the `id_format` string, with {axis} placeholders), the
    combination is merged into vars, and every string in the entry is substituted with the axis values.
    """
    matrix = raw.get("matrix")
    if not matrix:
        return [raw]
    axes = list(matrix)
    out = []
    for combo in itertools.product(*(matrix[a] for a in axes)):
        mapping = dict(zip(axes, combo))
        entry = {k: copy.deepcopy(v) for k, v in raw.items() if k != "matrix"}
        fmt = entry.pop("id_format", None)
        entry = _substitute_obj(entry, mapping)
        if fmt:
            entry["id"] = _substitute_obj(fmt, mapping)
        else:
            entry["id"] = raw["id"] + "".join(f"-{a}{mapping[a]}" for a in axes)
        entry["vars"] = {**entry.get("vars", {}), **{a: str(v) for a, v in mapping.items()}}
        out.append(entry)
    return out


def _rules(value, where: str) -> list[dict]:
    rules = value or []
    if not isinstance(rules, list):
        raise CatalogError(f"{where}: expected a list of rules")
    for r in rules:
        unknown = set(r) - set(RULE_KEYS)
        if unknown or "metric" not in r:
            raise CatalogError(f"{where}: a rule needs 'metric' and only {RULE_KEYS}, got {sorted(r)}")
        if r.get("verdict") not in (None, "better", "worse", "undecided"):
            raise CatalogError(f"{where}: verdict must be better, worse or undecided")
    return rules


def _experiment(raw: dict, catalog_defaults: dict, profile_dir: Path | None = None) -> Experiment:
    where = f"experiment {raw.get('id', '?')}"
    known = {
        "id",
        "topic",
        "title",
        "source",
        "mode",
        "class",
        "workload",
        "model",
        "vars",
        "a",
        "b",
        "check_env_b",
        "checks",
        "b_expect",
        "b_reject",
        "b_effect",
        "compare",
        "primary",
        "reads",
        "expect",
        "refute",
        "pass",
        "refute_text",
        "reads_text",
        "needs",
        "priority",
        "est_s",
        "manual_reason",
        "combines",
        "set",
        "args",
        "repeats",
        "profiles",
        "excluded",
        "host_mem_gib",
    }
    unknown = set(raw) - known
    if unknown:
        raise CatalogError(f"{where}: unknown keys {sorted(unknown)}")
    for key in ("id", "topic", "title", "source"):
        if not isinstance(raw.get(key), str) or not raw[key]:
            raise CatalogError(f"{where}: '{key}' is required")
    mode = raw.get("mode", "ab")
    if mode not in MODES:
        raise CatalogError(f"{where}: mode must be one of {MODES}")
    cls = raw.get("class", "identical")
    if cls not in CLASSES:
        raise CatalogError(f"{where}: class must be one of {CLASSES}")
    if mode == "manual" and not raw.get("manual_reason"):
        raise CatalogError(f"{where}: a manual entry needs manual_reason")
    if mode != "manual" and not raw.get("workload"):
        raise CatalogError(f"{where}: workload is required")
    checks = raw.get("checks", [])
    for c in checks:
        if "name" not in c or "cmd" not in c:
            raise CatalogError(f"{where}: every check needs name and cmd")
        unknown = set(c) - {"name", "cmd", "expect", "reject", "env", "timeout_s"}
        if unknown:
            raise CatalogError(f"{where}: check {c['name']}: unknown keys {sorted(unknown)}")
    compare = raw.get("compare", "inherit")
    if compare is False:
        compare = None
    for key in ("b_expect", "b_reject", "reads", "needs", "profiles", "excluded"):
        if not isinstance(raw.get(key, []), list):
            raise CatalogError(f"{where}: {key} must be a list")
    effect = raw.get("b_effect", [])
    for x in effect if isinstance(effect, list) else [None]:
        if not isinstance(x, dict) or set(x) != {"on", "off"} or re.compile(str(x["on"])).groups < 1:
            raise CatalogError(f"{where}: b_effect entries are {{ on, off }}, on with a group that names the key")
    b = _side(raw.get("b"), where + ".b")
    pvars: list = []
    if raw["id"].startswith(ALL_PREFIX):
        if raw["topic"] != "ALL" or (mode != "manual" and not raw.get("profiles")):
            raise CatalogError(f'{where}: an all-on row needs topic = "ALL" and (unless manual) profiles = [...]')
        if mode != "manual":
            try:
                pvars = P.load(profile_dir or Path("."), [str(n) for n in raw["profiles"]])
            except (P.ProfileError, OSError) as err:
                raise CatalogError(f"{where}: {err}") from None
            bad = [v.name for v in pvars if v.cls != cls]
            if bad:
                raise CatalogError(f"{where}: a row of the class {cls} sets switches of another class: {bad}")
            b = Side(env={**{v.name: v.value for v in pvars}, **b.env}, args=b.args, set=b.set, model=b.model)
    elif raw.get("profiles"):
        raise CatalogError(f"{where}: only all-on rows ({ALL_PREFIX}*) read profiles")
    return Experiment(
        id=raw["id"],
        topic=raw["topic"],
        title=raw["title"],
        source=raw["source"],
        mode=mode,
        cls=cls,
        workload=raw.get("workload"),
        model=raw.get("model"),
        vars={k: str(v) for k, v in raw.get("vars", {}).items()},
        a=_side(raw.get("a"), where + ".a"),
        b=b,
        check_env_b=_str_dict(raw.get("check_env_b"), where + ".check_env_b"),
        checks=checks,
        b_expect=[str(x) for x in raw.get("b_expect", [])],
        b_reject=[str(x) for x in raw.get("b_reject", [])],
        b_effect=[{"on": str(x["on"]), "off": str(x["off"])} for x in effect],
        compare=compare,
        primary=raw.get("primary"),
        reads=list(raw.get("reads", [])),
        expect=_rules(raw.get("expect"), where + ".expect"),
        refute=_rules(raw.get("refute"), where + ".refute"),
        pass_text=raw.get("pass", ""),
        refute_text=raw.get("refute_text", ""),
        reads_text=raw.get("reads_text", ""),
        needs=[str(x) for x in raw.get("needs", [])],
        priority=int(raw.get("priority", 5)),
        est_s=raw.get("est_s"),
        manual_reason=raw.get("manual_reason", ""),
        combines=raw.get("combines", ""),
        raw=raw,
        profile_vars=pvars,
        excluded=[str(x) for x in raw.get("excluded", [])],
    )


def _validate_workload(name: str, w: dict) -> None:
    where = f"workload {name}"
    known = {
        "kind",
        "domain",
        "desc",
        "cmd",
        "capture_cmd",
        "server",
        "ready",
        "client",
        "capture",
        "compare",
        "config",
        "discard",
        "metrics",
        "series",
        "vars",
        "warmup_runs",
        "est_s",
        "allow_exit",
        "env",
        "timeout_s",
        "ready_timeout_s",
        "host_mem_gib",
    }
    unknown = set(w) - known
    if unknown:
        raise CatalogError(f"{where}: unknown keys {sorted(unknown)}")
    kind = w.get("kind")
    if kind not in ("command", "serve"):
        raise CatalogError(f"{where}: kind must be command or serve")
    if kind == "command" and "cmd" not in w:
        raise CatalogError(f"{where}: a command workload needs cmd")
    if kind == "serve" and ("server" not in w or "ready" not in w):
        raise CatalogError(f"{where}: a serve workload needs server and ready")
    for mname, m in {**w.get("metrics", {}), **w.get("series", {})}.items():
        if m.get("reader") not in READERS:
            raise CatalogError(f"{where}: metric {mname}: reader must be one of {READERS}")
        if m.get("kind", "info") not in METRIC_KINDS:
            raise CatalogError(f"{where}: metric {mname}: kind must be one of {METRIC_KINDS}")
        if m.get("better", "none") not in BETTER:
            raise CatalogError(f"{where}: metric {mname}: better must be one of {BETTER}")
        if m.get("agg", "last") not in AGGS:
            raise CatalogError(f"{where}: metric {mname}: agg must be one of {AGGS}")
        if m.get("source", "stdout") not in SOURCES and "file" not in m:
            raise CatalogError(f"{where}: metric {mname}: source must be one of {SOURCES}")
    cfg = w.get("config")
    for c in [cfg] if isinstance(cfg, dict) else cfg or []:
        if not isinstance(c, dict) or "from" not in c or "to" not in c:
            raise CatalogError(f"{where}: config needs from and to")
    for d in w.get("discard", []):
        if not isinstance(d, str) or not d or d.startswith("/") or ".." in Path(d).parts:
            raise CatalogError(f"{where}: discard lists directories inside the run directory")


def placeholders(obj) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, str):
        found.update(PLACEHOLDER.findall(obj))
    elif isinstance(obj, list):
        for x in obj:
            found |= placeholders(x)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            found |= placeholders(k) | placeholders(v)
    return found


def load(path: Path) -> Catalog:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise CatalogError(f"{path}: schema must be {SCHEMA}")
    defaults = data.get("defaults", {})
    tools, probes = {}, {}
    for name, spec in data.get("tool", {}).items():
        cands = spec.get("candidates")
        if not cands or not all(isinstance(c, list) and c for c in cands):
            raise CatalogError(f"tool {name}: candidates must be a list of non-empty argv lists")
        tools[name] = cands
        if "probe" in spec:
            if not isinstance(spec["probe"], list) or not all(isinstance(x, str) for x in spec["probe"]):
                raise CatalogError(f"tool {name}: probe must be a list of arguments")
            probes[name] = spec["probe"]
    inputs = data.get("input", {})
    for iid, spec in inputs.items():
        if spec.get("kind") not in ("model", "config", "data", "prompt", "artifact"):
            raise CatalogError(f"input {iid}: kind must be model, config, data, prompt or artifact")
        if not spec.get("desc"):
            raise CatalogError(f"input {iid}: desc is required")
    workloads = data.get("workload", {})
    for name, w in workloads.items():
        _validate_workload(name, w)
    experiments: list[Experiment] = []
    for raw in data.get("experiment", []):
        for entry in expand_matrix(raw):
            experiments.append(_experiment(entry, defaults, Path(path).parent / "profiles"))
    cat = Catalog(
        path=Path(path),
        defaults=defaults,
        tools=tools,
        inputs=inputs,
        workloads=workloads,
        experiments=experiments,
        probes=probes,
    )
    _cross_check(cat)
    return cat


def _cross_check(cat: Catalog) -> None:
    seen: set[str] = set()
    for e in cat.experiments:
        if e.id in seen:
            raise CatalogError(f"experiment {e.id}: duplicate id")
        seen.add(e.id)
        if e.mode == "manual":
            continue
        if e.workload not in cat.workloads:
            raise CatalogError(f"experiment {e.id}: unknown workload {e.workload}")
        w = cat.workloads[e.workload]
        for m in (e.model, e.a.model, e.b.model):
            if m is not None and m not in cat.inputs:
                raise CatalogError(f"experiment {e.id}: unknown model input {m}")
        names = set(w.get("metrics", {})) | set(w.get("series", {}))
        if e.primary is not None and e.primary not in w.get("metrics", {}):
            raise CatalogError(f"experiment {e.id}: primary {e.primary} is not a metric of {e.workload}")
        for r in e.reads:
            if r not in names:
                raise CatalogError(f"experiment {e.id}: read {r} is not a metric of {e.workload}")
        for rule in e.expect + e.refute:
            if rule["metric"] not in w.get("metrics", {}):
                raise CatalogError(f"experiment {e.id}: rule metric {rule['metric']} unknown")
            if "verdict" in rule and w["metrics"][rule["metric"]].get("better", "none") == "none":
                # stats.verdict never judges a metric without a direction: such a rule could never hold
                raise CatalogError(
                    f"experiment {e.id}: a verdict rule on {rule['metric']}, a metric without a direction (better = none)"
                )
        cmp = w.get("compare") if e.compare == "inherit" else e.compare
        if isinstance(cmp, dict) and cmp.get("kind") == "series":
            for s in cmp.get("series", []):
                if s not in w.get("series", {}):
                    raise CatalogError(f"experiment {e.id}: compare series {s} unknown")
        if e.mode == "ab" and e.primary is None:
            raise CatalogError(f"experiment {e.id}: an ab experiment needs primary")
        # Every placeholder must be known.
        variables = set(w.get("vars", {})) | set(e.vars) | set(HARNESS_VARS)
        material = [
            w.get(k)
            for k in (
                "cmd",
                "capture_cmd",
                "server",
                "ready",
                "client",
                "capture",
                "compare",
                "config",
                "metrics",
                "series",
                "env",
            )
        ]
        material += [
            e.raw.get("set", {}),
            e.raw.get("args", []),
            e.checks,
            e.a.args,
            e.b.args,
            e.a.env,
            e.b.env,
            e.a.set,
            e.b.set,
            e.compare,
            e.needs,
            list(e.vars.values()),
            list(w.get("vars", {}).values()),
        ]
        for ph in placeholders(material):
            if ph.startswith("tool."):
                if ph[5:] not in cat.tools:
                    raise CatalogError(f"experiment {e.id}: unknown tool {ph}")
            elif ph.startswith("input."):
                if ph[6:] not in cat.inputs:
                    raise CatalogError(f"experiment {e.id}: unknown input {ph}")
            elif ph != "args" and ph not in variables:
                raise CatalogError(f"experiment {e.id}: unknown placeholder {{{ph}}}")


def merged_vars(cat: Catalog, e: Experiment) -> dict[str, str]:
    w = cat.workloads.get(e.workload or "", {})
    return {**{k: str(v) for k, v in w.get("vars", {}).items()}, **e.vars}


def required_inputs(cat: Catalog, e: Experiment) -> set[str]:
    """Input ids an experiment needs: its models plus every {input.<id>} it or its workload mentions."""
    if e.mode == "manual":
        return set()
    w = cat.workloads[e.workload]
    material = [
        w,
        e.raw.get("set", {}),
        e.raw.get("args", []),
        e.checks,
        e.a.args,
        e.b.args,
        e.a.set,
        e.b.set,
        e.compare,
        list(merged_vars(cat, e).values()),
    ]
    need = {ph[6:] for ph in placeholders(material) if ph.startswith("input.")}
    for m in (e.model, e.a.model, e.b.model):
        if m:
            need.add(m)
    return need
