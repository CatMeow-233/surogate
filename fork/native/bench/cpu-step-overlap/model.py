#!/usr/bin/env python3
# Copyright (c) 2026, Invergent SA
# SPDX-License-Identifier: Apache-2.0
"""Discrete-event model of one cpu_training optimizer step (full fine-tune, CPU AdamW), ledger T121-T123, T137, T138.

It answers one question with the byte and time figures the repository already states: which part of the time the
card waits for the host disappears when (a) block gradients accumulate on the card (T121), (b) the per-tensor gradient
norms are taken during the last backward (T123) and (c) the CPU update runs layer by layer into the next forward
(T122). Nothing here is a measurement: every rate is an input, printed with the result, and every figure the script
prints is an estimate until fork/card/experiments.toml's T121-T123 rows have run on an RTX 5090 host.

The model follows the code paths of csrc/src/runtime (cited by symbol, see fork/docs/performance.md "cpu_training 的
CPU 步与下一步重叠（T121–T123）"):
  * Streams are in-order lanes: `gpu` (MainStream compute), `h2d` (side_stream: gather_block, gather_non_block),
    `gs` (the grad store's D2H stream with SUROGATE_FORK_GRAD_D2H_STREAM=1: block-gradient D2H, the host addition
    host function of micro-steps after the first, and T123's norm host function), `rank` (the rank thread's CPU work:
    the serial optimizer step), `upd` (T122's update worker).
  * Two weight prefetch slots: gather(l+1) waits until compute(l-1) released its slot; the backward reuses the slots
    the forward left with layers L-1 and L-2 (gather_block's version hit). Two gradient slots: compute_b(l) waits for
    the D2H (or, with T121, the device addition) of layer l+2 (prepare_layer_grads, d2h_done).
  * Host DRAM is one shared resource (max-min fair, progressive filling); each PCIe direction is another one (copy
    engines, asyncEngineCount = 2); CPU loops are capped at the DRAM rate (T14/T15 are memory bound with a team).
  * T138's device kernels (lanes `t138_r` and `t138_w`): block l reads 4 B/param from host memory (H2D) and writes 2
    B/param back (D2H) after the norm; gather_block(l) of the next forward waits for block l's write. The rank
    thread's cudaDeviceSynchronize at the end of update_with_config waits for all of them, so they run before the
    next forward is enqueued and never share the SMs with it (T122's worker keeps running on the host meanwhile).
  * T122's host wait: gather_block(l+1) is called at handle_layer_start(l) before compute(l) is enqueued, and it now
    waits on the rank thread for layer l+1's update, so compute(l) of the first forward after a step also depends on
    the update of layer l+1 (one layer of lag). Non-block weights: embedding first, lm_head before the head.
  * Activation offload (offload_residual, offload_saved_tensors; examples/training/cpu-offload.yaml, the base of the
    card rows, turns both on) is left out by default (--act-bytes 0), so the default figures omit a PCIe and host
    DRAM flow that shares the forward window T122 overlaps. --act-bytes B adds, per layer and micro-step, a D2H of
    B x tokens bytes after the layer's forward (lane `act_d2h`; two buffers, so forward l waits for the D2H of l-2)
    and an H2D of the same bytes before the layer's backward (lane `act_h2d`, one layer ahead). B is an input: the
    residual stream alone is 2 x hidden bytes (BF16; 8192 for Qwen3-8B, 5120 for 4B); what offload_saved_tensors adds
    under recompute was not counted here. Optimistic in one respect: upstream restores saved tensors on MainStream
    (CompiledExecutor::handle_layer_start), which would also serialize them with the backward kernels.

usage: model.py [--json] [--dram GBPS] [--pcie GBPS] [--tflops TF] [--act-bytes B] [--sweep]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field

GB = 1e9


@dataclass(frozen=True)
class Model:
    name: str
    layers: int
    hidden: int
    inter: int
    q_dim: int
    kv_dim: int
    vocab: int
    tied: bool

    @property
    def layer_params(self) -> int:
        h = self.hidden
        attn = h * self.q_dim + 2 * h * self.kv_dim + self.q_dim * h
        mlp = 3 * h * self.inter
        norms = 2 * h + 2 * 128
        return attn + mlp + norms

    @property
    def emb_params(self) -> int:
        return self.vocab * self.hidden

    @property
    def head_params(self) -> int:
        return 0 if self.tied else self.vocab * self.hidden

    @property
    def total_params(self) -> int:
        return self.layers * self.layer_params + self.emb_params + self.head_params + self.hidden


# Qwen3 configs (config.json of the Hugging Face checkpoints): 4B ties the head to the embedding, 8B does not.
QWEN3_4B = Model("Qwen3-4B", 36, 2560, 9728, 32 * 128, 8 * 128, 151936, True)
QWEN3_8B = Model("Qwen3-8B", 36, 4096, 12288, 32 * 128, 8 * 128, 151936, False)


@dataclass
class Rates:
    tflops: float = 150.0  # achieved BF16 GEMM rate (python-rl roadmap: 120-150 achieved, 209 nominal)
    pcie: float = 45.0  # GB/s per direction, pinned (roadmaps: 40-50, to be measured)
    dram: float = 65.0  # host DRAM GB/s, dual-channel DDR5 desktop (roadmaps: 60-75, to be measured)
    cpu: float = 65.0  # cap of one CPU loop with a full team (T15 reached 61-66 GB/s on 4 vCPUs)
    dev: float = 1600.0  # achieved device DRAM GB/s for the T121 addition kernel (1.79 TB/s nominal)
    act: float = 0.0  # activation offload bytes per token and layer, each way (0: left out, see the docstring)


@dataclass
class Policy:
    name: str
    resident_layers: int = 0  # T121: block layers whose gradients accumulate on the card
    norm_in_backward: bool = False  # T123
    pipelined_update: bool = False  # T122
    adam_bytes: float = 22.0  # per parameter: BF16 master, FP32 moments (T15); 10.25 with T38's 8-bit state
    # T137 (with T122, untied embedding, FP32 moments): the fraction of embedding rows the next forward reads; those
    # are updated first and gathered row by row, the rest is updated after every other tensor and may run into the
    # next backward (it must finish before that backward's non-block gradient D2H). 0: no split.
    embed_split_rows: float = 0.0
    # T138 (with T122, FP32 moments): blocks 0..k-1 keep m and v on the card; their update is a device kernel that
    # reads the BF16 gradient and master from host memory (4 B/param over PCIe H2D) and writes the master back
    # (2 B/param D2H), instead of the worker's 22 B/param of host DRAM traffic. 0: none.
    state_resident_layers: int = 0


@dataclass
class Task:
    tid: int
    lane: str
    deps: list
    dur: float = 0.0  # fixed-duration task (GPU kernels, device copies)
    host_bytes: float = 0.0  # flow task: bytes through host DRAM
    pcie: str | None = None  # "h2d" / "d2h" when the flow crosses PCIe
    cap: float = 0.0  # GB/s cap of the flow
    tag: str = ""
    start: float = -1.0
    end: float = -1.0
    remaining: float = 0.0


@dataclass
class Program:
    tasks: list = field(default_factory=list)

    def add(self, lane, deps=(), tag="", **kw) -> int:
        t = Task(len(self.tasks), lane, [d for d in deps if d is not None], tag=tag, **kw)
        t.remaining = t.host_bytes
        self.tasks.append(t)
        return t.tid


def build(model: Model, pol: Policy, rates: Rates, tokens: int, ga: int, steps: int = 3) -> Program:
    p = Program()
    L = model.layers
    Pl = model.layer_params
    R = rates.tflops * 1e12
    attn_f = 4.0 * tokens * 1024 * model.q_dim  # causal over 2048-token rows: 2 GEMMs x 2 x T x T/2 x d
    t_fwd = (2.0 * Pl * tokens + attn_f) / R
    t_bwd = 3.0 * t_fwd  # recompute (one forward) plus backward (two)
    t_head = 6.0 * (model.emb_params if model.tied else model.head_params) * tokens / R
    w_bytes = 2.0 * Pl  # BF16 master and work copy
    emb_bytes = 2.0 * model.emb_params
    head_bytes = 2.0 * model.head_params
    pc = rates.pcie
    cpu = rates.cpu
    resident = set(range(min(pol.resident_layers, L)))
    act_bytes = rates.act * tokens

    upd_done: dict = {}  # name -> task id of the previous step's update of that tensor group
    serial_opt_done = None
    split = pol.embed_split_rows > 0 and pol.pipelined_update and not model.tied and pol.adam_bytes == 22.0
    rest_done = None  # T137: the deferred remainder of the previous step's embedding update
    for s in range(steps):
        last_gs = None
        last_gpu = None
        for m in range(ga):
            first_after_step = m == 0 and s > 0
            gate = serial_opt_done if first_after_step else None

            def upd(name, done=upd_done, first=first_after_step):
                return done.get(name) if first and pol.pipelined_update else None

            # forward: embedding (T92: tied -> once per step, untied -> once per micro-step); T137 copies only the
            # rows of the next forward after the step (a zero-copy kernel over the same bus)
            if m == 0 or not model.tied:
                rows_only = split and first_after_step
                emb = p.add(
                    "h2d",
                    [gate, upd("emb"), last_gpu],
                    host_bytes=emb_bytes * (pol.embed_split_rows if rows_only else 1.0),
                    pcie="h2d",
                    cap=pc,
                    tag="h2d",
                )
            else:
                emb = None
            gathers = {}
            comp_f = {}
            act_out = {}
            # (gathers of layers 0 and 1 after a micro-step: see below)
            for l in range(L):
                if m > 0 and l < 2:
                    g = None  # the backward left layers 1 and 0 in the slots at this version: gather_block hits
                else:
                    g = p.add(
                        "h2d",
                        [gate, comp_f.get(l - 2), upd(f"L{l}"), last_gpu if l < 2 else None],
                        host_bytes=w_bytes,
                        pcie="h2d",
                        cap=pc,
                        tag="h2d",
                    )
                gathers[l] = g
                lag = upd(f"L{l + 1}") if l + 1 < L else upd("head")
                comp_f[l] = p.add(
                    "gpu", [g, emb if l == 0 else None, lag, last_gpu, act_out.get(l - 2)], dur=t_fwd, tag="fwd"
                )
                if act_bytes > 0:
                    act_out[l] = p.add("act_d2h", [comp_f[l]], host_bytes=act_bytes, pcie="d2h", cap=pc, tag="act")
            # head: untied lm_head gathered per micro-step (fused loss forward and backward share it, T92)
            hd = None
            if not model.tied:
                hd = p.add("h2d", [comp_f[L - 1], upd("head")], host_bytes=head_bytes, pcie="h2d", cap=pc, tag="h2d")
            head = p.add("gpu", [comp_f[L - 1], hd], dur=t_head, tag="head")
            # backward
            comp_b = {}
            slot_free = {}
            last = m == ga - 1
            for l in range(L - 1, -1, -1):
                gb = None
                if l < L - 2:
                    gb = p.add("h2d", [comp_b.get(l + 2)], host_bytes=w_bytes, pcie="h2d", cap=pc, tag="h2d")
                act_in = None
                if act_bytes > 0:
                    act_in = p.add(
                        "act_h2d", [act_out[l], comp_b.get(l + 2)], host_bytes=act_bytes, pcie="h2d", cap=pc, tag="act"
                    )
                cb = p.add("gpu", [head, gb, slot_free.get(l + 2), act_in], dur=t_bwd, tag="bwd")
                comp_b[l] = cb
                if l in resident and ga > 1:
                    dev_dur = (4.0 if m == 0 else 6.0) * Pl / (rates.dev * GB)
                    k = p.add("gs", [cb], dur=dev_dur, tag="devadd")
                    slot_free[l] = k
                    if last:
                        d = p.add("gs", [k], host_bytes=w_bytes, pcie="d2h", cap=pc, tag="d2h")
                        last_gs = d
                    else:
                        last_gs = k
                else:
                    d = p.add("gs", [cb], host_bytes=w_bytes, pcie="d2h", cap=pc, tag="d2h")
                    slot_free[l] = d
                    last_gs = d
                    if m > 0:
                        last_gs = p.add("gs", [d], host_bytes=6.0 * Pl, cap=cpu, tag="hostadd")
                if last and pol.norm_in_backward:
                    last_gs = p.add("gs", [last_gs], host_bytes=2.0 * Pl, cap=cpu, tag="norm")
            last_gpu = comp_b[0]
            if rest_done is not None and m == 0 and not last:
                # T137: offload_non_block_grads waits for the remainder at the end of every backward (drain_all)
                last_gpu = p.add("gpu", [comp_b[0], rest_done], dur=0.0, tag="wait")
            if last:
                # non-block gradients: D2H on MainStream at the last micro-step (T92)
                last_gpu = p.add(
                    "gpu", [comp_b[0], rest_done], host_bytes=emb_bytes + head_bytes, pcie="d2h", cap=pc, tag="d2h"
                )
        # optimizer step
        nb_norm_bytes = 2.0 * (model.emb_params + model.head_params)
        all_norm_bytes = 2.0 * model.total_params
        norm = p.add(
            "rank",
            [last_gpu, last_gs],
            host_bytes=nb_norm_bytes if pol.norm_in_backward else all_norm_bytes,
            cap=cpu,
            tag="norm",
        )
        emb_first = model.emb_params * (pol.embed_split_rows if split else 1.0)
        on_card = min(pol.state_resident_layers, L) if pol.pipelined_update and pol.adam_bytes == 22.0 else 0
        groups = [("emb", emb_first)] + [(f"L{l}", Pl) for l in range(on_card, L)]
        if not model.tied:
            groups.append(("head", model.head_params))
        if pol.pipelined_update:
            prev = norm
            upd_done = {}
            for l in range(on_card):  # T138: the device kernel of block l, after the norm, in block order
                rd = p.add("t138_r", [norm], host_bytes=4.0 * Pl, pcie="h2d", cap=pc, tag="t138")
                upd_done[f"L{l}"] = p.add("t138_w", [rd], host_bytes=2.0 * Pl, pcie="d2h", cap=pc, tag="t138")
            for name, n in groups:
                prev = p.add("upd", [prev], host_bytes=pol.adam_bytes * n, cap=cpu, tag="adam")
                upd_done[name] = prev
            if split:
                rest_done = p.add(
                    "upd", [prev], host_bytes=pol.adam_bytes * (model.emb_params - emb_first), cap=cpu, tag="adam"
                )
            if model.tied:
                upd_done["head"] = upd_done["emb"]
            # the rank thread returns at once; the next forward only waits per tensor. With T138 it does not:
            # update_with_config (py_train.cpp) ends with cudaDeviceSynchronize, which also waits for T138's
            # non-blocking stream, so the next forward is enqueued only after every resident block's kernel.
            t138 = [upd_done[f"L{l}"] for l in range(on_card)]
            serial_opt_done = p.add("rank", [norm] + t138, dur=0.0, tag="sync") if t138 else norm
        else:
            serial_opt_done = p.add("rank", [norm], host_bytes=pol.adam_bytes * model.total_params, cap=cpu, tag="adam")
            upd_done = {}
    return p


def allocate(flows, rates: Rates):
    """Progressive filling: raise all unfrozen flows' rates together until a resource or a cap binds."""
    caps = {"dram": rates.dram, "h2d": rates.pcie, "d2h": rates.pcie}
    rate = {t.tid: 0.0 for t in flows}
    active = list(flows)
    used = {k: 0.0 for k in caps}
    while active:
        # the smallest increment that saturates something
        inc = min(t.cap - rate[t.tid] for t in active)
        for res, cap in caps.items():
            users = [t for t in active if res == "dram" or t.pcie == res]
            if users:
                inc = min(inc, (cap - used[res]) / len(users))
        inc = max(inc, 0.0)
        for t in active:
            rate[t.tid] += inc
            used["dram"] += inc
            if t.pcie:
                used[t.pcie] += inc
        frozen = set()
        for t in active:
            if rate[t.tid] >= t.cap - 1e-9:
                frozen.add(t.tid)
        for res, cap in caps.items():
            if used[res] >= cap - 1e-9:
                for t in active:
                    if res == "dram" or t.pcie == res:
                        frozen.add(t.tid)
        if not frozen:
            break
        active = [t for t in active if t.tid not in frozen]
    return rate


def simulate(p: Program, rates: Rates) -> float:
    lanes: dict = {}
    for t in p.tasks:
        lanes.setdefault(t.lane, []).append(t.tid)
    head = {k: 0 for k in lanes}
    done = [False] * len(p.tasks)
    running: dict = {}
    now = 0.0
    finished = 0
    n = len(p.tasks)
    while finished < n:
        for lane, order in lanes.items():
            if lane in running or head[lane] >= len(order):
                continue
            t = p.tasks[order[head[lane]]]
            if all(done[d] for d in t.deps):
                t.start = now
                running[lane] = t
        if not running:
            raise RuntimeError("deadlock in the task graph")
        flows = [t for t in running.values() if t.host_bytes > 0]
        rate = allocate(flows, rates)
        dt = float("inf")
        for t in running.values():
            if t.host_bytes > 0:
                r = rate[t.tid] * GB
                dt = min(dt, t.remaining / r if r > 0 else float("inf"))
            else:
                dt = min(dt, t.start + t.dur - now)
        dt = max(dt, 0.0)
        now += dt
        for lane in list(running):
            t = running[lane]
            if t.host_bytes > 0:
                t.remaining -= rate[t.tid] * GB * dt
                fin = t.remaining <= 1e-3
            else:
                fin = t.start + t.dur <= now + 1e-12
            if fin:
                t.end = now
                done[t.tid] = True
                finished += 1
                head[lane] += 1
                del running[lane]
    return now


def step_time(model, pol, rates, tokens, ga):
    """Steady-state step: the second step boundary to the third (first forward kernel to first forward kernel)."""
    p = build(model, pol, rates, tokens, ga, steps=3)
    simulate(p, rates)
    fwd = [t for t in p.tasks if t.tag == "fwd"]
    per_step = ga * model.layers
    starts = [fwd[i * per_step].start for i in range(3)]
    gpu = [t for t in p.tasks if t.lane == "gpu" and t.start >= starts[1] and t.start < starts[2]]
    busy = sum(t.end - t.start for t in gpu if t.tag in ("fwd", "bwd", "head"))
    # the card's wait for the host: last backward kernel of step 2 to first forward kernel of step 3
    bwd2 = [t for t in p.tasks if t.tag == "bwd" and t.start < starts[2]]
    gap = starts[2] - max(t.end for t in bwd2)
    return {"step_s": starts[2] - starts[1], "gpu_busy_s": busy, "gap_s": gap}


POLICIES = [
    Policy("base (T13-T15, T92 on; serial CPU step)"),
    Policy("T123 norm in last backward", norm_in_backward=True),
    Policy("T122 pipelined update", pipelined_update=True),
    Policy("T122+T123", norm_in_backward=True, pipelined_update=True),
    Policy("T122+T123+T137 (5% rows)", norm_in_backward=True, pipelined_update=True, embed_split_rows=0.05),
    # T138: as many blocks as fit in the free memory the hardware-limit study assumed (t138_layers)
    Policy("T122+T123+T137+T138", norm_in_backward=True, pipelined_update=True, embed_split_rows=0.05,
           state_resident_layers=-1),
    Policy("T121 resident (all layers)", resident_layers=10**6),
    Policy("T121+T122+T123", resident_layers=10**6, norm_in_backward=True, pipelined_update=True),
]


# T138's device memory: the free memory the 2026-12 hardware-limit study assumed left after one cpu_training step at
# GA=1 and 16384 tokens (16.8 GB for Qwen3-8B, 22 GB for Qwen3-4B; estimates, not measured), minus the 2 GiB default
# margin, at 8 B/param (two FP32 moments).
T138_FREE_GB = {"Qwen3-8B": 16.8, "Qwen3-4B": 22.0}


def t138_layers(model: Model, free_gb: float | None = None, margin_gb: float = 2.147) -> int:
    free = T138_FREE_GB.get(model.name, 0.0) if free_gb is None else free_gb
    return max(0, min(model.layers, int((free - margin_gb) * GB // (8 * model.layer_params))))


def run(rates: Rates, as_json: bool, sweep: bool):
    out = []
    configs = [
        (QWEN3_8B, 4096, 4, "C8: B=2 x T=2048, GA=4"),
        (QWEN3_4B, 4096, 4, "C4T: B=2 x T=2048, GA=4"),
        (QWEN3_8B, 16384, 1, "GA=1: B=8 x T=2048"),
        (QWEN3_4B, 16384, 1, "GA=1: B=8 x T=2048"),
    ]
    for model, tokens, ga, label in configs:
        for adam_bytes, codec in ((22.0, "FP32 moments"), (10.25, "T38 8-bit state")):
            rows = []
            for pol in POLICIES:
                if ga == 1 and pol.resident_layers:
                    continue  # T121 has nothing to accumulate at GA=1
                k = t138_layers(model) if pol.state_resident_layers < 0 else pol.state_resident_layers
                pol2 = Policy(
                    pol.name,
                    pol.resident_layers,
                    pol.norm_in_backward,
                    pol.pipelined_update,
                    adam_bytes,
                    pol.embed_split_rows,
                    k,
                )
                r = step_time(model, pol2, rates, tokens, ga)
                name = f"{pol.name} ({k} blocks)" if k and adam_bytes == 22.0 else pol.name
                rows.append((name, r))
            # lower bound: the card alone (no host work, same transfers)
            gpu_only = rows[0][1]["gpu_busy_s"]
            out.append(
                {
                    "model": model.name,
                    "config": label,
                    "codec": codec,
                    "gpu_busy_s": gpu_only,
                    "rows": [{"policy": n, **r} for n, r in rows],
                }
            )
    if sweep:
        for dram in (50.0, 65.0, 80.0):
            for pcie in (30.0, 45.0):
                r2 = Rates(rates.tflops, pcie, dram, dram, rates.dev, rates.act)
                for model in (QWEN3_8B, QWEN3_4B):
                    base = step_time(model, Policy("base"), r2, 4096, 4)
                    best = step_time(model, POLICIES[-1], r2, 4096, 4)
                    out.append(
                        {
                            "sweep": True,
                            "model": model.name,
                            "dram": dram,
                            "pcie": pcie,
                            "base_s": base["step_s"],
                            "all_s": best["step_s"],
                            "base_gap_s": base["gap_s"],
                            "all_gap_s": best["gap_s"],
                        }
                    )
    if as_json:
        json.dump({"rates": rates.__dict__, "results": out}, sys.stdout, indent=1)
        print()
        return
    print(
        f"rates (inputs, not measurements): GEMM {rates.tflops} TF, PCIe {rates.pcie} GB/s per direction, "
        f"host DRAM {rates.dram} GB/s, CPU loop cap {rates.cpu} GB/s, device {rates.dev} GB/s, "
        f"activation offload {rates.act:.0f} B per token and layer each way" + (" (left out)" if rates.act == 0 else "")
    )
    for blk in out:
        if blk.get("sweep"):
            continue
        print(f"\n{blk['model']} {blk['config']}, {blk['codec']} (card busy {blk['gpu_busy_s']:.2f} s/step)")
        base = blk["rows"][0]["step_s"]
        for r in blk["rows"]:
            print(
                f"  {r['policy']:<42} step {r['step_s']:6.2f} s  ({(r['step_s'] / base - 1) * 100:+6.1f}%)"
                f"  wait after backward {r['gap_s']:5.2f} s  card idle {r['step_s'] - r['gpu_busy_s']:5.2f} s"
            )
    sw = [b for b in out if b.get("sweep")]
    if sw:
        print("\nsensitivity, GA=4 x 4096 tokens, FP32 moments: base -> T121+T122+T123")
        for b in sw:
            print(
                f"  {b['model']} DRAM {b['dram']:.0f} PCIe {b['pcie']:.0f}: {b['base_s']:.2f} -> {b['all_s']:.2f} s"
                f" ({(b['all_s'] / b['base_s'] - 1) * 100:+.1f}%), wait {b['base_gap_s']:.2f} -> {b['all_gap_s']:.2f} s"
            )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--dram", type=float, default=65.0)
    ap.add_argument("--pcie", type=float, default=45.0)
    ap.add_argument("--tflops", type=float, default=150.0)
    ap.add_argument("--act-bytes", type=float, default=0.0, help="activation offload bytes per token and layer")
    a = ap.parse_args(argv)
    rates = Rates(tflops=a.tflops, pcie=a.pcie, dram=a.dram, cpu=a.dram, act=a.act_bytes)
    run(rates, a.json, a.sweep)


if __name__ == "__main__":
    main()
