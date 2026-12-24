#!/usr/bin/env python3
"""Check the vendored TensorRT-LLM fused MoE's kernels for dependent launch in compiled SASS (ledger T146).

SUROGATE_FORK_SERVE_TRTLLM_MOE_CHAIN=1 passes enable_pdl = true to the runner, so every kernel of its
chain may start before the kernel ahead of it has finished. That is as safe as upstream's plain
launches when each kernel waits (griddepcontrol.wait, SASS ACQBULK) before it touches global memory
and before it can exit: pdl_sass_check.py's rules R1 and R2. This tool applies them to the chain's
kernels with the two exceptions that surogate_fork/trtllm_moe_chain.h argues are safe, and with a
prefix form of the rules for the CUTLASS grouped GEMMs, whose indirect branch (BRX) the CFG analysis
cannot follow:

  strict      R1 + R2: fusedBuildExpertMapsSortFirstToken, blockExpertPrefixSum, globalExpertPrefixSum
              (and its Large form), mergeExpertPrefixSum, expandInputRows, finalizeMoeRouting and
              finalizeMoeRoutingNoFilling (upstream's and the fold's Bf16Widened instantiations)
  strides     computeStridesTmaWarpSpecialized: R1; R2 is not required (threads past the expert count
              exit before the wait, touching nothing; expert 0's thread always waits)
  activation  doActivationKernel: R2; R1 allows exactly one memory instruction before the wait, a plain
              64-bit load (LDG.E.64, not .CONSTANT): expert_first_token_offset[num_experts]
  gemm        CUTLASS GemmUniversal device kernels: R1 + R2 by the CFG analysis, or else the prefix
              rule: before the first unpredicated ACQBULK there is no memory instruction, no EXIT, no
              PREEXIT, no indirect branch, CALL or RET, and every branch there targets an address at or
              before that ACQBULK, so every path from the entry reaches it first

Usage:
  trtllm_moe_chain_sass_check.py [--cuobjdump PATH] [--min-arch SM] [--expect KIND=N ...] [--list] FILE...
FILE: objects, archives (libsinfer_trtllm_moe.a) or cuobjdump -sass text. --expect fails unless exactly
N functions of KIND (strict, strides, activation, gemm, folded) were checked, so an instantiation cannot
drop out unnoticed; `folded` counts the strict functions whose name holds Bf16Widened. Exit status 0
when every checked function passes, 1 otherwise, 2 on bad input.
"""

import argparse
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("pdl_sass_check", _HERE / "pdl_sass_check.py")
pdl = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("pdl_sass_check", pdl)
_spec.loader.exec_module(pdl)

STRICT = re.compile(
    r"cutlass_kernels\d+(fusedBuildExpertMapsSortFirstTokenKernel|blockExpertPrefixSumKernel|"
    r"globalExpertPrefixSumLargeKernel|globalExpertPrefixSumKernel|mergeExpertPrefixSumKernel|"
    r"expandInputRowsKernel|finalizeMoeRoutingKernel|finalizeMoeRoutingNoFillingKernel)")
STRIDES = re.compile(r"computeStridesTmaWarpSpecializedKernel")
ACTIVATION = re.compile(r"cutlass_kernels\d+doActivationKernel")
GEMM = re.compile(r"^_ZN7cutlass13device_kernelINS_4gemm6kernel13GemmUniversal")
KINDS = ("strict", "strides", "activation", "gemm", "folded")


def kind_of(name: str):
    if STRIDES.search(name):
        return "strides"
    if ACTIVATION.search(name):
        return "activation"
    if STRICT.search(name):
        return "strict"
    if GEMM.search(name):
        return "gemm"
    return None


def prefix_rule(function) -> list:
    ins = function.instructions
    wait = next((i for i, x in enumerate(ins) if x.opcode == pdl.WAIT and x.always), None)
    if wait is None:
        return ["no unpredicated ACQBULK"]
    limit = ins[wait].address
    problems = []
    for x in ins[:wait]:
        if pdl.is_memory(x):
            problems.append(f"prefix {x.address:#06x} {x.text}: memory access before {pdl.WAIT}")
        elif x.base in ("EXIT", "BRX", "JMX", "CALL", "RET") or x.opcode == pdl.TRIGGER:
            problems.append(f"prefix {x.address:#06x} {x.text}: {x.base} before {pdl.WAIT}")
        elif x.base in ("BRA", "JMP"):
            target = pdl._target(x)
            if target is None or target > limit:
                problems.append(f"prefix {x.address:#06x} {x.text}: branch past {pdl.WAIT}")
    return problems


def check(function) -> list:
    kind = kind_of(function.name)
    if kind == "strict":
        return pdl.check_function(function, ("R1", "R2")).problems
    if kind == "strides":
        return pdl.check_function(function, ("R1",)).problems
    if kind == "activation":
        problems = pdl.check_function(function, ("R1", "R2")).problems
        early = [p for p in problems if p.startswith("R1")]
        rest = [p for p in problems if not p.startswith("R1")]
        if len(early) > 1 or any(" LDG.E.64 " not in p for p in early):
            rest += early
        return rest
    if kind == "gemm":
        problems = pdl.check_function(function, ("R1", "R2")).problems
        if not problems:
            return []
        if any("cannot analyse" in p for p in problems):
            return prefix_rule(function)
        return problems
    return []


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--cuobjdump")
    parser.add_argument("--min-arch", type=int, default=90)
    parser.add_argument("--expect", action="append", default=[], help="KIND=N")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)
    expected = {}
    for item in args.expect:
        kind, _, number = item.partition("=")
        if kind not in KINDS or not number.isdigit():
            print(f"trtllm_moe_chain_sass_check: bad --expect {item}", file=sys.stderr)
            return 2
        expected[kind] = int(number)
    functions = []
    for path in args.files:
        try:
            functions += pdl.parse_sass(pdl.read_sass(path, args.cuobjdump))
        except (OSError, subprocess.CalledProcessError) as error:
            print(f"trtllm_moe_chain_sass_check: {path}: {error}", file=sys.stderr)
            return 2
    functions = [f for f in functions if f.arch == 0 or f.arch >= args.min_arch]
    counts = dict.fromkeys(KINDS, 0)
    failed = 0
    for function in functions:
        kind = kind_of(function.name)
        if kind is None:
            continue
        counts[kind] += 1
        if kind == "strict" and "Bf16Widened" in function.name:
            counts["folded"] += 1
        problems = check(function)
        if problems:
            failed += 1
            print(f"FAIL [{kind}] {function.name}")
            for problem in problems:
                print(f"  {problem}")
        elif args.list:
            print(f"ok   [{kind}] {function.name}")
    for kind, number in expected.items():
        if counts[kind] != number:
            print(f"FAIL {counts[kind]} {kind} functions checked, expected {number}")
            failed += 1
    summary = ", ".join(f"{k} {counts[k]}" for k in KINDS)
    print(f"trtllm_moe_chain_sass_check: {summary}; {failed} failures")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
