"""CPU replay of lookup drafting (ledger T78) on token streams from this repository's own history.

    python3 -I fork/native/bench/lookup-draft/replay.py --tokenizer PATH/tokenizer.json [--commits 300] [--json OUT]

Builds four kinds of streams from the checkout (read-only git commands), tokenizes them, compiles
lookup_replay.cpp against fork/native/include/surogate_fork/lookup_draft.h (the engine's own drafter) and
replays every stream at 1, 2 and 3 drafts under three policies: the MTP head alone, lookup before the head
(the switch), and lookup alone. It prints accepted tokens per round, then the modelled speed with the round
costs measured on the RTX 5090 (surogate/serve/BENCHMARKS.md, 27B rows; see COSTS below).

The streams are proxies, not the owner's workloads: the output is the text the repository really has, taken
as what a model would emit, so acceptance is measured against that text, and a real model's output differs.
- edit-rewrite: prompt = a file before a commit, output = the whole file after it (a full-file code edit);
- edit-hunks: prompt = the file before, output = the changed hunks of the new side with three lines of context
  (a search-and-replace or diff-style edit);
- extract: prompt = a markdown document, output = its headings each followed by the first sentence under it
  (an extractive summary; quoting and retrieval answers copy the same way);
- continuation: prompt = the first half of a source file, output = the next part (a control: little to copy).
Tool calls are not covered: no recorded tool traffic is available here.

The head's acceptance cannot be measured on a CPU. lookup_replay models it per column (alpha while every
earlier column was right; alpha_copy where the text repeats), with alpha = 0.768, the 27B's measured rate at
one draft (csrc/src/serve/PATCHES.md, #85, RTX 5090). Three scenarios: alpha_copy = alpha (the head no better
on copies: an upper bound for lookup's gain), alpha_copy = 0.979 (the head's rate on repetitive greedy prose,
BENCHMARKS.md, DGX Spark), alpha_copy = 1 (the head always copies: lookup can then only add drafts where the
head has none, so at a fixed draft count its gain is near zero). Speeds are calculations, not measurements.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
INCLUDE = REPO / "fork/native/include"

ALPHA = 0.768
SCENARIOS = [("independent", ALPHA), ("copy-aware", 0.979), ("head-copies", 1.0)]
WINDOWS = [1, 2, 3]

# Round costs measured on the RTX 5090 (400 W), Qwen3.8-27B, one user, BENCHMARKS.md "Qwen3.8-27B" table.
COSTS = {
    # nvfp4-all artifact: 70.1 tok/s without the head, 107.3 with --draft-tokens 1 (2026-09-07).
    "nvfp4_no_head": 70.1,
    "nvfp4_d1": 107.3,
    # UD-Q4_K_M GGUF with the head at --draft-tokens 1/2/3: 83.3/76.9/69.9 (2026-09-04); no row without it.
    "gguf": {1: 83.3, 2: 76.9, 3: 69.9},
}

SOURCE_SUFFIXES = (".py", ".cpp", ".h", ".cu", ".cuh", ".cc", ".hpp", ".toml", ".sh")


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True, errors="replace"
    ).stdout


def edit_pairs(commits: int, limit: int):
    seen = 0
    for sha in git("log", "--no-merges", "--format=%H", "-n", str(commits)).split():
        for line in git("show", "--numstat", "--format=", sha).splitlines():
            parts = line.split("\t")
            if len(parts) != 3 or not parts[0].isdigit() or not parts[1].isdigit():
                continue
            added, removed, path = int(parts[0]), int(parts[1]), parts[2]
            if not path.endswith(SOURCE_SUFFIXES + (".md",)) or "=>" in path or added + removed == 0:
                continue
            try:
                old = git("show", f"{sha}^:{path}")
                new = git("show", f"{sha}:{path}")
            except subprocess.CalledProcessError:
                continue
            if not 1000 <= len(old) <= 30000 or not 1000 <= len(new) <= 30000:
                continue
            if added + removed > 0.3 * max(1, new.count("\n")):
                continue  # mostly rewritten: not an edit
            yield sha[:8], path, old, new
            seen += 1
            if seen >= limit:
                return


def hunks(old: str, new: str) -> str:
    a, b = old.splitlines(keepends=True), new.splitlines(keepends=True)
    out = []
    for group in difflib.SequenceMatcher(None, a, b, autojunk=False).get_grouped_opcodes(3):
        start, end = group[0][3], group[-1][4]
        out.append("".join(b[start:end]))
    return "\n...\n".join(out)


def extract(markdown: str) -> str:
    lines, out, want = markdown.splitlines(), [], False
    for line in lines:
        if line.startswith("#"):
            out.append(line)
            want = True
        elif want and line.strip() and not line.startswith(("|", "```", "-", "*")):
            out.append(re.split(r"(?<=[.!?。])\s", line.strip(), maxsplit=1)[0])
            want = False
    return "\n".join(out) + "\n"


def build_streams(commits: int, per_kind: int):
    streams = []
    for sha, path, old, new in edit_pairs(commits, per_kind):
        ask = f"Apply the change to {path} and reply with the result.\n\n"
        streams.append((f"edit-rewrite:{sha}:{path}", ask + old, new))
        streams.append((f"edit-hunks:{sha}:{path}", ask + old, hunks(old, new)))
    docs = [p for p in sorted(REPO.glob("fork/**/*.md")) if 4000 <= p.stat().st_size <= 60000][:per_kind]
    for p in docs:
        text = p.read_text(encoding="utf-8", errors="replace")
        streams.append((f"extract:{p.relative_to(REPO)}", "Summarise by quoting:\n\n" + text, extract(text)))
    sources = [
        p for p in sorted(REPO.glob("fork/**/*")) if p.suffix in SOURCE_SUFFIXES and 8000 <= p.stat().st_size <= 60000
    ][:per_kind]
    for p in sources:
        text = p.read_text(encoding="utf-8", errors="replace")
        half = len(text) // 2
        streams.append((f"continuation:{p.relative_to(REPO)}", text[:half], text[half : half + 6000]))
    return streams


class Tokenizer:
    def __init__(self, path: str | None):
        self.name = "regex words (no tokenizer given)"
        self.impl = None
        if path:
            from tokenizers import Tokenizer as HfTokenizer  # optional dependency

            self.impl = HfTokenizer.from_file(path)
            self.name = f"{Path(path).name}, vocabulary {self.impl.get_vocab_size()}"
        self.words: dict[str, int] = {}

    def encode(self, text: str) -> list[int]:
        if self.impl is not None:
            return self.impl.encode(text, add_special_tokens=False).ids
        return [self.words.setdefault(w, len(self.words)) for w in re.findall(r"\s*\w+|\s*[^\w\s]|\s+", text)]


def write_streams(path: Path, streams, tok: Tokenizer, max_output: int):
    kept = []
    with open(path, "wb") as f:
        encoded = []
        for name, prompt, output in streams:
            p, o = tok.encode(prompt), tok.encode(output)[:max_output]
            if len(o) >= 16:
                encoded.append((name, p, o))
        f.write(struct.pack("<I", len(encoded)))
        for name, p, o in encoded:
            raw = name.encode()
            f.write(struct.pack("<I", len(raw)) + raw + struct.pack("<II", len(p), len(o)))
            f.write(struct.pack(f"<{len(p)}i", *p) + struct.pack(f"<{len(o)}i", *o))
            kept.append((name, len(p), len(o)))
    return kept


def compile_driver(work: Path) -> Path:
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        sys.exit("a C++20 compiler is needed (set CXX)")
    exe = work / "lookup_replay"
    subprocess.run(
        [cxx, "-std=c++20", "-O2", f"-I{INCLUDE}", str(HERE / "lookup_replay.cpp"), "-o", str(exe)], check=True
    )
    return exe


def run_driver(exe: Path, data: Path, window: int, alpha_copy: float, min_match: int, long_match: int):
    out = subprocess.run(
        [str(exe), str(data), str(window), str(ALPHA), str(alpha_copy), str(min_match), str(long_match), "1"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [json.loads(line) for line in out.splitlines()]


def kind_of(stream: str) -> str:
    return stream.split(":", 1)[0]


def aggregate(rows):
    """Tokens per round per (kind, policy): total tokens / total rounds (long outputs weigh more)."""
    acc: dict[tuple[str, str], list[int]] = {}
    for r in rows:
        key = (kind_of(r["stream"]), r["policy"])
        t = acc.setdefault(key, [0, 0, 0, 0])
        t[0] += r["tokens"]
        t[1] += r["rounds"]
        t[2] += r["lookup_rounds"]
        t[3] += r["drafted"]
    return {
        k: {
            "tokens_per_round": v[0] / max(1, v[1]),
            "rounds": v[1],
            "tokens": v[0],
            "lookup_round_share": v[2] / max(1, v[1]),
        }
        for k, v in acc.items()
    }


def geometric(alpha: float, d: int) -> float:
    return sum(alpha**j for j in range(d + 1))


def cost_model():
    """Round cost in base steps (NVFP4, d = 1) and relative to the d = 1 round (GGUF), both derived."""
    nv = (1 + ALPHA) * COSTS["nvfp4_no_head"] / COSTS["nvfp4_d1"]
    g = COSTS["gguf"]
    rel = {d: geometric(ALPHA, d) / geometric(ALPHA, 1) * g[1] / g[d] for d in WINDOWS}
    return nv, rel


def report(results, kinds, scenario_names):
    nv_r1, gguf_rel = cost_model()
    print(f"\nRound costs (derived from measured tok/s with alpha {ALPHA}, geometric per column; calculation):")
    print(f"  27B nvfp4-all, d=1: {nv_r1:.3f} base steps")
    print("  27B GGUF, relative to its d=1 round: " + ", ".join(f"d={d} {gguf_rel[d]:.3f}" for d in WINDOWS))
    for scenario in scenario_names:
        print(f"\nScenario {scenario}: tokens per round (head / lookup+head / lookup alone), modelled speed")
        print("  kind           d  head   l+h    look   l+h/head  nvfp4 l+h/no-head  gguf l+h/head(d=1)")
        for kind in kinds:
            for d in WINDOWS:
                agg = results[(scenario, d)]
                h = agg.get((kind, "head"))
                lh = agg.get((kind, "lookup+head"))
                lo = agg.get((kind, "lookup"))
                if not h:
                    continue
                h1 = results[(scenario, 1)][(kind, "head")]["tokens_per_round"]
                gg = lh["tokens_per_round"] / gguf_rel[d] / h1
                nv = f"{lh['tokens_per_round'] / nv_r1:6.3f}" if d == 1 else "   n/a"
                print(
                    f"  {kind:13s} {d}  {h['tokens_per_round']:.3f}  {lh['tokens_per_round']:.3f}  "
                    f"{lo['tokens_per_round']:.3f}  {lh['tokens_per_round'] / h['tokens_per_round']:8.4f}  "
                    f"{nv:>17s}  {gg:18.4f}"
                )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokenizer", help="a tokenizer.json (Hugging Face tokenizers); default: regex words")
    parser.add_argument("--commits", type=int, default=300, help="commits of history to search for edits")
    parser.add_argument("--per-kind", type=int, default=24, help="streams per kind")
    parser.add_argument("--max-output", type=int, default=4096, help="output tokens kept per stream")
    parser.add_argument("--min-match", type=int, default=3)
    parser.add_argument("--long-match", type=int, default=8)
    parser.add_argument("--json", help="write every per-stream row here")
    args = parser.parse_args()

    tok = Tokenizer(args.tokenizer)
    streams = build_streams(args.commits, args.per_kind)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        kept = write_streams(work / "streams.bin", streams, tok, args.max_output)
        exe = compile_driver(work)
        print(
            f"revision {git('rev-parse', '--short', 'HEAD').strip()}, tokenizer {tok.name}, "
            f"min_match {args.min_match}, long_match {args.long_match}"
        )
        kinds = sorted({kind_of(n) for n, _, _ in kept})
        for kind in kinds:
            sel = [(p, o) for n, p, o in kept if kind_of(n) == kind]
            print(
                f"  {kind}: {len(sel)} streams, prompt {sum(p for p, _ in sel)} tokens, "
                f"output {sum(o for _, o in sel)} tokens"
            )
        results, rows_all = {}, []
        for scenario, alpha_copy in SCENARIOS:
            for d in WINDOWS:
                rows = run_driver(exe, work / "streams.bin", d, alpha_copy, args.min_match, args.long_match)
                for r in rows:
                    r["scenario"] = scenario
                rows_all.extend(rows)
                results[(scenario, d)] = aggregate(rows)
    report(results, kinds, [s for s, _ in SCENARIOS])
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            for r in rows_all:
                f.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
