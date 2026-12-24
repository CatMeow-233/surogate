"""THOR's rollout protocol, loaded from the owner's checkout without copying it.

THOR's rollout code lives in `verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py`,
a module that imports vLLM, torch.distributed and the verl package, none of which the
GRPO orchestrator can or should import. So the pieces the port needs are taken out
of that file's syntax tree and executed on their own, as THOR's own regression tests
do (tests/thor_fixes/_loader.py): the function bodies run exactly as written there,
and an edit in the owner's checkout takes effect at the next start.

Taken verbatim (source executed as is):

- `OBS_START`, `OBS_END`, `extract_program`, `_detect_tool` (module level);
- `postproc_observation` and `_python_execution`, nested in `vLLMRollout._tir_generate`;
- `postproc`, nested in `vLLMRollout.code_interpreter_batch_call` (SandboxFusion
  result to `(output, report)`);
- `vLLMRollout.check_abnormal_boxed_response` (the "\\boxed in the last 100 tokens"
  filter), bound to an object that carries only `tokenizer`;
- the prompt template (`tir_base_0309` and its siblings) from
  `verl/utils/dataset/rl_dataset.py`.

Read as values from the same source (a literal, or the default in `self.config.get(key,
literal)`), so the defaults follow the checkout: the stop list of `_tir_generate`, the
HTTP timeout of `send_request`, the default `run_timeout`/`compile_timeout` and the
thread count of `code_interpreter_batch_call`, and `min_response_length` / `filter_ratio`
of `generate_sequences` (training branch).

The HTTP request itself is not taken: `send_request` reads `self.config`, and the
batch call wraps it in a thread pool for the whole batch. `surogate._fork.thor.rollout`
sends the same JSON body with the same timeout and maps any exception to THOR's
`{"error": "unknown"}`.

Imports these functions need at run time: `json5` (`_detect_tool`) and `torch`
(`check_abnormal_boxed_response`).
"""

from __future__ import annotations

import ast
import json
import re
import textwrap
import types
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROLLOUT_FILE = Path("verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py")
DATASET_FILE = Path("verl/utils/dataset/rl_dataset.py")
ROLLOUT_CLASS = "vLLMRollout"


def _segment(src: str, node: ast.AST) -> str:
    return textwrap.dedent(" " * node.col_offset + ast.get_source_segment(src, node))


def _top_level(tree: ast.Module, src: str, names: list[str]) -> str:
    pieces: dict[str, str] = {}
    for node in tree.body:
        targets = []
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            targets = [node.name]
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        for name in targets:
            if name in names:
                pieces[name] = _segment(src, node)
    missing = [n for n in names if n not in pieces]
    if missing:
        raise LookupError(f"THOR source has no top-level {missing}")
    return "\n\n".join(pieces[n] for n in names)


def _method(tree: ast.Module, cls: str, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return item
    raise LookupError(f"THOR source has no {cls}.{name}")


def _nested(method: ast.FunctionDef, name: str) -> ast.FunctionDef:
    for node in ast.walk(method):
        if isinstance(node, ast.FunctionDef) and node.name == name and node is not method:
            return node
    raise LookupError(f"THOR source has no function {name} inside {method.name}")


def _value(node: ast.AST) -> Any:
    """A literal, or the literal default of `self.config.get("<key>", <literal>)`.

    THOR reads the sandbox limits either way, depending on the revision. The value of a
    THOR launch configuration is not seen here; the environment's own arguments override it.
    """
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
            and ast.unparse(node.func.value) == "self.config" and len(node.args) == 2 and not node.keywords):
        node = node.args[1]
    try:
        return ast.literal_eval(node)
    except ValueError:
        raise LookupError(f"THOR source line {getattr(node, 'lineno', '?')}: expected a literal or "
                          f"self.config.get(key, literal), found {ast.unparse(node)!r}; re-check the port") from None


def _literals(node: ast.AST, name: str) -> list[Any]:
    """Values (see `_value`) assigned to `name` anywhere under `node`, in source order."""
    values = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in sub.targets):
            values.append(_value(sub.value))
    return values


def _keyword(node: ast.AST, func_attr: str, keyword: str) -> Any:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == func_attr:
            for kw in sub.keywords:
                if kw.arg == keyword:
                    return _value(kw.value)
    raise LookupError(f"THOR source has no call .{func_attr}(..., {keyword}=...)")


def _default(method: ast.FunctionDef, arg: str) -> Any:
    args = method.args.args
    defaults = method.args.defaults
    for a, d in zip(args[len(args) - len(defaults):], defaults):
        if a.arg == arg:
            return ast.literal_eval(d)
    raise LookupError(f"THOR source: {method.name} has no default for {arg}")


def _run_timeout(batch_call: ast.FunctionDef) -> int:
    """The program's time limit: the default of `timeout`, or what the body assigns when that is None."""
    value = _default(batch_call, "timeout")
    if value is None:
        assigned = _literals(batch_call, "timeout")
        if len(assigned) != 1:
            raise LookupError(f"THOR source: {batch_call.name} assigns timeout {len(assigned)} times; re-check the port")
        value = assigned[0]
    return int(value)


def _exec(code: str, namespace: dict[str, Any], filename: str) -> dict[str, Any]:
    exec(compile(code, filename, "exec"), namespace)  # noqa: S102 - the owner's own source, by design
    return namespace


@dataclass(frozen=True)
class ThorSource:
    """The protocol pieces of one THOR checkout."""

    root: Path
    obs_start: str
    obs_end: str
    extract_program: Callable[..., str]
    detect_tool: Callable[[str], tuple[bool, str, str, str]]
    postproc_observation: Callable[[Any], tuple[str, int]]
    python_execution: Callable[[Any, Any], bool]
    sandbox_postproc: Callable[[dict], tuple[str, str]]
    _boxed_check: Callable[..., bool]
    templates: dict[str, str]
    stop: tuple[str, ...]
    client_timeout: float
    run_timeout: int
    sandbox_threads: int
    min_response_length: int
    filter_ratio: float
    boxed_last_tokens: int

    def boxed_ok(self, tokenizer: Any, response_ids: list[int]) -> bool:
        """THOR's `check_abnormal_boxed_response` on a response's token ids."""
        import torch

        holder = types.SimpleNamespace(tokenizer=tokenizer)
        return bool(self._boxed_check(holder, torch.tensor(response_ids, dtype=torch.long),
                                      last_token_num=self.boxed_last_tokens))

    def template(self, name: str) -> str:
        if name not in self.templates:
            raise KeyError(f"THOR template {name!r} not in {sorted(self.templates)}")
        return self.templates[name]


#: Templates `RLHFDataset` fills with `str.replace("[PROMPT]", ...)`; "default" (the
#: tokenizer's chat template) is not a text template and is not offered.
TEMPLATE_NAMES = ("tir_base_0307", "tir_base_0309", "text_only", "qwen3_text_only", "long_cot_prompt")


def load(root: str | Path) -> ThorSource:
    root = Path(root).expanduser().resolve()
    rollout_path = root / ROLLOUT_FILE
    dataset_path = root / DATASET_FILE
    if not rollout_path.is_file() or not dataset_path.is_file():
        raise FileNotFoundError(f"{root} is not a THOR checkout: missing {ROLLOUT_FILE} or {DATASET_FILE}")
    src = rollout_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    import json5  # THOR's _detect_tool parses the program with it

    ns = _exec(_top_level(tree, src, ["OBS_START", "OBS_END", "extract_program", "_detect_tool"]),
               {"json": json, "json5": json5, "Tuple": tuple, "__name__": "thor_rollout_protocol"},
               str(rollout_path))
    tir = _method(tree, ROLLOUT_CLASS, "_tir_generate")
    batch_call = _method(tree, ROLLOUT_CLASS, "code_interpreter_batch_call")
    send = _method(tree, ROLLOUT_CLASS, "send_request")
    boxed = _method(tree, ROLLOUT_CLASS, "check_abnormal_boxed_response")
    _exec(_segment(src, _nested(tir, "postproc_observation")), ns, str(rollout_path))
    # _python_execution reads `stop_list` from the enclosing _tir_generate.
    ns["stop_list"] = _literals(tir, "stop_list")[0]
    _exec(_segment(src, _nested(tir, "_python_execution")), ns, str(rollout_path))
    post_ns = _exec(_segment(src, _nested(batch_call, "postproc")), {}, str(rollout_path))
    boxed_ns = _exec(_segment(src, boxed), {"re": re, "torch": __import__("torch")}, str(rollout_path))

    stops = _literals(tir, "stop_list")
    workers = _literals(batch_call, "max_workers")
    sequences = _method(tree, ROLLOUT_CLASS, "generate_sequences")
    min_len = _literals(sequences, "min_response_length")
    ratios = _literals(sequences, "filter_ratio")
    if len(stops) != 1 or len(workers) != 1 or not min_len or len(ratios) != 2:
        raise LookupError("THOR source: unexpected stop_list / max_workers / filter constants; re-check the port")

    dsrc = dataset_path.read_text(encoding="utf-8")
    dtree = ast.parse(dsrc)
    tns = _exec(_top_level(dtree, dsrc, list(TEMPLATE_NAMES)), {}, str(dataset_path))

    return ThorSource(
        root=root,
        obs_start=ns["OBS_START"],
        obs_end=ns["OBS_END"],
        extract_program=ns["extract_program"],
        detect_tool=ns["_detect_tool"],
        postproc_observation=ns["postproc_observation"],
        python_execution=ns["_python_execution"],
        sandbox_postproc=post_ns["postproc"],
        _boxed_check=boxed_ns["check_abnormal_boxed_response"],
        templates={name: tns[name] for name in TEMPLATE_NAMES},
        stop=tuple(stops[0]),
        client_timeout=float(_keyword(send, "post", "timeout")),
        run_timeout=_run_timeout(batch_call),
        sandbox_threads=int(workers[0]),
        min_response_length=int(min_len[-1]),
        # generate_sequences sets filter_ratio 0.0 under `if validate:` and 0.5 in the training branch.
        filter_ratio=float(ratios[-1]),
        boxed_last_tokens=int(_default(boxed, "last_token_num")),
    )
