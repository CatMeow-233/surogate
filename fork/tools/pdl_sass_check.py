#!/usr/bin/env python3
"""Check programmatic-dependent-launch kernels in compiled SASS (ledger T89).

A kernel launched with cudaLaunchAttributeProgrammaticStreamSerialization may start before the
kernel ahead of it in the stream has finished. griddepcontrol.wait (SASS ACQBULK) returns once that
kernel has completed and its writes are visible. The kernel is then as safe as a plain launch when,
in its machine code:

  R1  no global or generic memory instruction executes before the wait, on any path from the entry;
  R2  no EXIT is reachable without passing the wait, so the kernel cannot complete before the kernel
      it depends on (its own successors rely on that);
  R3  (--require-trigger) every path to an EXIT passes griddepcontrol.launch_dependents (PREEXIT).
      R3 is about speed, not safety: without it the next dependent is scheduled only at exit.

The check is a forward must-analysis over each function's control-flow graph: a predicated ACQBULK
or PREEXIT does not count (it may not execute), a predicated EXIT or branch also falls through,
a branch with a predicate operand (BRA.U !UP0, ...; BRA.DIV) is conditional, CALL continues at both
the callee and the next instruction, and an indirect branch (BRX, JMX)
fails the function, because its targets are unknown. Memory instructions are matched by opcode
prefix (LD, ST, ATOM, RED, SU, TEX, TLD, TMML, TXD, TXQ, UTMA, UBLK, CCTL), with the shared, local
and constant forms (LDS, LDSM, STS, STSM, LDL, STL, LDC, LDCU, ATOMS) and L2 prefetches (CCTL.*.PF1,
CCTL.*.PF2: no value reaches a register) allowed before the wait. LDG of a read-only weight is
rejected too: the rule has no notion of which buffers the previous kernel writes.

Usage:
  pdl_sass_check.py [--select REGEX] [--expect N] [--min-arch SM] [--expect-per-arch N]
                    [--require-trigger] [--rules R1,R2,R3] [--cuobjdump PATH] [--list] FILE...
FILE is an object, static archive, shared library or cubin (disassembled with cuobjdump -sass, from
--cuobjdump, CUDA_HOME/bin, CUDA_PATH/bin or PATH) or a text file of cuobjdump -sass output. A
fat binary holds one cubin per architecture; each function keeps the architecture of its cubin
(the "arch = sm_NN" line before it). --select picks the functions to check by mangled name
(default: every function containing ACQBULK or PREEXIT); --min-arch drops the functions of cubins
below sm_SM (below sm_90 griddepcontrol compiles to nothing, and the kernels launch plainly);
--expect fails unless exactly N functions were selected, --expect-per-arch unless exactly N were
selected for every architecture at or above --min-arch that the input holds (and the input holds
one), so a dependent instantiation that lost its wait, or one architecture's copy of it, cannot
drop out of the check unnoticed. Exit status 0 when every selected function passes, 1 otherwise,
2 on bad input.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field

WAIT = "ACQBULK"
TRIGGER = "PREEXIT"

_MEMORY_PREFIXES = ("LD", "ST", "ATOM", "RED", "SU", "TEX", "TLD", "TMML", "TXD", "TXQ", "UTMA", "UBLK", "CCTL")
_LOCAL_OR_SHARED = {"LDS", "LDSM", "STS", "STSM", "LDL", "STL", "LDC", "LDCU", "ATOMS", "ULDC"}

_FUNCTION = re.compile(r"^\s*Function\s*:\s*(\S+)")
_ARCH = re.compile(r"^\s*arch\s*=\s*sm_(\d+)")
_INSTRUCTION = re.compile(r"^\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;?\s*(?:/\*.*\*/)?\s*$")


@dataclass
class Instruction:
    address: int
    predicate: str  # "" when unpredicated
    opcode: str     # with modifiers, e.g. LDG.E.CONSTANT
    operands: str
    text: str

    @property
    def base(self) -> str:
        return self.opcode.split(".", 1)[0]

    @property
    def always(self) -> bool:
        return self.predicate in ("", "@PT")

    @property
    def never(self) -> bool:
        return self.predicate == "@!PT"


@dataclass
class Function:
    name: str
    instructions: list = field(default_factory=list)
    arch: int = 0  # the cubin's sm_NN (90 for sm_90a); 0 when the text names none


def parse_sass(text: str) -> list:
    """cuobjdump -sass text -> [Function], instructions in address order."""
    functions = []
    current = None
    arch = 0
    for line in text.splitlines():
        match = _ARCH.match(line)
        if match:
            arch = int(match.group(1))
            current = None
            continue
        match = _FUNCTION.match(line)
        if match:
            current = Function(match.group(1), arch=arch)
            functions.append(current)
            continue
        if current is None:
            continue
        match = _INSTRUCTION.match(line)
        if not match:
            continue
        body = match.group(2).strip().rstrip(";").strip()
        if not body:
            continue
        predicate = ""
        if body.startswith("@"):
            predicate, _, body = body.partition(" ")
            body = body.strip()
        opcode, _, operands = body.partition(" ")
        current.instructions.append(
            Instruction(int(match.group(1), 16), predicate, opcode, operands.strip(), match.group(2).strip()))
    return functions


def is_memory(ins: Instruction) -> bool:
    base = ins.base
    if base in _LOCAL_OR_SHARED:
        return False
    if base == "CCTL":
        mods = ins.opcode.split(".")[1:]
        return not any(m in ("PF1", "PF2") for m in mods)
    return base.startswith(_MEMORY_PREFIXES)


def _target(ins: Instruction):
    match = re.search(r"(?:^|[\s,`(])(0x[0-9a-f]+)\b", ins.operands)
    return int(match.group(1), 16) if match else None


def successors(function: Function) -> list:
    """Per instruction index, the indices control may go to next; None marks an unknown target."""
    index = {ins.address: i for i, ins in enumerate(function.instructions)}
    out = []
    count = len(function.instructions)
    for i, ins in enumerate(function.instructions):
        nxt = [i + 1] if i + 1 < count else []
        base = ins.base
        if ins.never:
            out.append(nxt)
            continue
        if base in ("EXIT", "RET", "KILL"):
            out.append([] if ins.always else nxt)
        elif base in ("BRA", "JMP", "CALL", "JMPP"):
            target = _target(ins)
            if target is None or target not in index:
                out.append(None)
                continue
            targets = [index[target]]
            # A predicate operand (BRA.U !UP0, 0x..; BRA.DIV UR4, 0x..) is a condition as well.
            conditional = not ins.always or "," in ins.operands
            if base == "CALL" or conditional:
                targets += nxt
            out.append(targets)
        elif base in ("BRX", "JMX", "RTT"):
            out.append(None)
        else:
            out.append(nxt)
    return out


@dataclass
class Result:
    name: str
    problems: list

    @property
    def ok(self) -> bool:
        return not self.problems


def check_function(function: Function, rules=("R1", "R2"), require_trigger=False) -> Result:
    """Run R1, R2 (and R3 with require_trigger) over one function."""
    ins = function.instructions
    problems = []
    if not ins:
        return Result(function.name, ["no instructions"])
    succ = successors(function)
    for i, s in enumerate(succ):
        if s is None:
            problems.append(f"{ins[i].address:#06x} {ins[i].text}: branch target unknown, cannot analyse")
    if problems:
        return Result(function.name, problems)
    # Must-analysis: waited[i] / triggered[i] = every path from the entry to i has passed an
    # unpredicated ACQBULK / PREEXIT before i. Start optimistic (True) and lower to a fixed point.
    n = len(ins)
    reachable = [False] * n
    reachable[0] = True
    work = [0]
    while work:
        i = work.pop()
        for j in succ[i]:
            if not reachable[j]:
                reachable[j] = True
                work.append(j)
    preds = [[] for _ in range(n)]
    for i in range(n):
        if reachable[i]:
            for j in succ[i]:
                preds[j].append(i)

    def must_pass(opcode: str):
        before = [True] * n
        before[0] = False
        changed = True
        while changed:
            changed = False
            for j in range(1, n):
                if not reachable[j]:
                    continue
                value = all(before[p] or (ins[p].opcode == opcode and ins[p].always) for p in preds[j])
                if not preds[j]:
                    value = False
                if value != before[j]:
                    before[j] = value
                    changed = True
        return before

    waited = must_pass(WAIT)
    if "R1" in rules:
        for i in range(n):
            if reachable[i] and not waited[i] and is_memory(ins[i]):
                problems.append(f"R1 {ins[i].address:#06x} {ins[i].text}: memory access before {WAIT}")
    if "R2" in rules:
        for i in range(n):
            if reachable[i] and ins[i].base == "EXIT" and not waited[i]:
                problems.append(f"R2 {ins[i].address:#06x} {ins[i].text}: exit reachable before {WAIT}")
    if require_trigger or "R3" in rules:
        triggered = must_pass(TRIGGER)
        for i in range(n):
            if reachable[i] and ins[i].base == "EXIT" and not triggered[i]:
                problems.append(f"R3 {ins[i].address:#06x} {ins[i].text}: exit reachable before {TRIGGER}")
    return Result(function.name, problems)


def cuobjdump(explicit: str = None) -> str:
    if explicit:
        if not os.path.isfile(explicit):
            raise FileNotFoundError(f"cuobjdump not found: {explicit}")
        return explicit
    for root in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH")):
        if root and os.path.isfile(os.path.join(root, "bin", "cuobjdump")):
            return os.path.join(root, "bin", "cuobjdump")
    found = shutil.which("cuobjdump")
    if not found:
        raise FileNotFoundError("cuobjdump not found (CUDA_HOME, CUDA_PATH, PATH)")
    return found


def read_sass(path: str, tool: str = None) -> str:
    with open(path, "rb") as handle:
        head = handle.read(8)
    if head[:4] == b"\x7fELF" or head == b"!<arch>\n":
        return subprocess.run([cuobjdump(tool), "-sass", path], check=True, capture_output=True, text=True).stdout
    with open(path, encoding="utf-8", errors="replace") as handle:
        return handle.read()


def select(functions: list, pattern) -> list:
    if pattern is not None:
        regex = re.compile(pattern)
        return [f for f in functions if regex.search(f.name)]
    return [f for f in functions if any(i.opcode in (WAIT, TRIGGER) for i in f.instructions)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--select", help="regex over mangled function names")
    parser.add_argument("--expect", type=int, help="exact number of functions --select must match")
    parser.add_argument("--require-trigger", action="store_true", help="also apply R3")
    parser.add_argument("--rules", default="R1,R2", help="comma-separated subset of R1,R2,R3")
    parser.add_argument("--min-arch", type=int, default=0, help="check only cubins of sm_SM and above")
    parser.add_argument("--expect-per-arch", type=int,
                        help="exact number of functions --select must match in each checked architecture")
    parser.add_argument("--cuobjdump", help="the cuobjdump to disassemble objects with")
    parser.add_argument("--list", action="store_true", help="print every checked function")
    args = parser.parse_args(argv)
    rules = tuple(r.strip() for r in args.rules.split(",") if r.strip())
    if any(r not in ("R1", "R2", "R3") for r in rules):
        print(f"pdl_sass_check: unknown rule in {args.rules}", file=sys.stderr)
        return 2
    functions = []
    for path in args.files:
        try:
            functions += parse_sass(read_sass(path, args.cuobjdump))
        except (OSError, subprocess.CalledProcessError) as error:
            print(f"pdl_sass_check: {path}: {error}", file=sys.stderr)
            return 2
    # Unknown architecture (0, a text dump without arch lines) stays in: the check is never weaker.
    functions = [f for f in functions if f.arch == 0 or f.arch >= args.min_arch]
    chosen = select(functions, args.select)
    failed = 0
    for function in chosen:
        result = check_function(function, rules, args.require_trigger)
        if not result.ok:
            failed += 1
            print(f"FAIL {result.name}")
            for problem in result.problems:
                print(f"  {problem}")
        elif args.list:
            print(f"ok   {result.name}")
    if args.expect is not None and len(chosen) != args.expect:
        print(f"FAIL selected {len(chosen)} functions, expected {args.expect}")
        failed += 1
    if args.expect_per_arch is not None:
        archs = sorted({f.arch for f in functions})
        if not archs:
            print("FAIL no function in the input")
            failed += 1
        for arch in archs:
            count = sum(f.arch == arch for f in chosen)
            label = f"sm_{arch}" if arch else "unknown architecture"
            if count != args.expect_per_arch:
                print(f"FAIL {label}: selected {count} functions, expected {args.expect_per_arch}")
                failed += 1
            elif args.list:
                print(f"ok   {label}: {count} functions")
    print(f"pdl_sass_check: {len(chosen)} functions checked, {failed} failures")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
