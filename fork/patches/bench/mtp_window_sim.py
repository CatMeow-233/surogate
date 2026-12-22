#!/usr/bin/env python3
"""Replay of an MTP draft-count policy on measured round costs and acceptance (CPU only, no engine).

The question it answers before any engine code: how much would a per-session draft count that follows
the session's own acceptance gain over the best fixed --draft-tokens, on the round costs the repository
measured, and how much of that the engine can realise today.

Inputs (all from surogate/serve/BENCHMARKS.md; nothing here was measured by this script):
  q27-gguf   Qwen3.8-27B UD-Q4_K_M, one RTX 5090, 1 user: 83.3 / 76.9 / 69.9 tok/s at --draft-tokens
             1 / 2 / 3 (the 2026-09-04 22:03 row). Acceptance is not reported there; the profile below is
             the 35B's measured 71.6 / 55 / 45 % (an assumption), which gives round costs 20.6 / 27.3 /
             33.6 ms. No no-speculation row exists for this artifact, so T0 is a parameter (T1/T0 = 1.25
             or 1.45).
  q35-host   Qwen3.6-35B-A3B, experts in host RAM, one RTX 5090, 1 user: 32.6 tok/s without the head,
             35.2 / 34.6 / 32.6 at --draft-tokens 1 / 2 / 3 with 71.6 / 55 / 45 % accepted (the 2026-09-04
             row). Round costs follow exactly: 30.7 / 48.8 / 60.7 / 72.1 ms.
  spark      Flash-Next on one DGX Spark (not a 5090): MTP 2 / MTP 3 at 2.34 / 2.69 tokens a round on
             prose (third draft 35-37 %), 3.66 a round in agent runs (third draft 82 %), an MTP 3 round
             ~1.20x an MTP 2 round (59.5 / 57.1 tok/s). T0 and T1 are not measured: only arms 2 and 3.

Session kinds are profiles of P(accepted >= j) for j = 1..D, read off those rows. On the 27B and 35B rows
"agent" borrows the Spark agent profile (another model, an assumption) and "stale" is a
low-acceptance head (first draft 40 %), a case the repository has NOT measured for an MTP head (its
fine-tuned merge accepted 78-81 % of its own head's drafts, docs/inference/serving-models.md).

Engine facts the replay models (csrc/src/serve/family/impl/runtime/program_impl.h, mtp_impl.h):
  * a round at window k with acceptance outcome a licenses min(a, k) + 1 tokens, and the number of
    accepted drafts of a k-window round is exactly min(a, D) capped at k: MTP drafts are sequential head
    steps and the accept stops at the first rejection, so every round at window D also tells what any
    k < D would have licensed. The estimator uses that; the DFlash bandit (family/impl/adaptive_dflash.h)
    learns seconds per committed token for each arm only from rounds run at that arm, per (batch size,
    context band) and across sessions;
  * arm 0 is the narrow round (one column, the head aligned, nothing proposed), so the first wide round
    after it verifies nothing (extent 0) and licenses one token at the wide round's cost. The replay
    charges arm 0 the no-speculation round T0; a narrow round also runs the head's alignment step, which
    is not measured on a 5090, so arm 0 is optimistic here;
  * the MTP graphs are captured at one width, draft_window + 1; a smaller per-row extent does not shrink
    the round. Arms 1..D-1 therefore need MTP graph families per window, which the engine does not
    have. Arms {0, D} are realisable today (narrow and wide graphs both exist).

Run: python3 -B fork/patches/bench/mtp_window_sim.py [--rounds 400] [--sessions 400] [--seed 1]
Output: one table per workload, tok/s per policy, and the gain of each adaptive policy over the best
fixed draft count for that mix. Deterministic for a given seed.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Workload:
    name: str
    costs_ms: dict[int, float]          # window -> round cost
    kinds: dict[str, list[float]]       # kind -> P(accepted >= j), j = 1..D
    mix: list[tuple[str, float]]        # session mix by weight; a list entry "a>b" switches halfway


def profile_from_overall(rates: list[float]) -> list[float]:
    """P(acc >= j) from the overall accept rate measured at each draft count d (accepted / drafted)."""
    out, prev = [], 0.0
    for d, rate in enumerate(rates, 1):
        expected = d * rate
        out.append(max(0.0, expected - prev))
        prev = expected
    return out


Q35_PROFILE = profile_from_overall([0.716, 0.55, 0.45])      # 0.716, 0.384, 0.250


def scale(profile: list[float], first: float) -> list[float]:
    """A profile with the same per-position decay and a different first-draft acceptance."""
    ratio = first / profile[0]
    return [min(1.0, p * ratio) for p in profile]


def q27_costs(t1_over_t0: float) -> dict[int, float]:
    costs = {k: (1.0 + sum(Q35_PROFILE[:k])) / tps * 1e3 for k, tps in ((1, 83.3), (2, 76.9), (3, 69.9))}
    costs[0] = costs[1] / t1_over_t0
    return costs


def q35_costs() -> dict[int, float]:
    costs = {0: 1e3 / 32.6}
    for k, tps in ((1, 35.2), (2, 34.6), (3, 32.6)):
        costs[k] = (1.0 + sum(Q35_PROFILE[:k])) / tps * 1e3
    return costs


SPARK_PROSE = [0.70, 0.64, 0.35]          # P1 + P2 = 1.34 (2.34 a round at MTP 2), P3 = 0.35
SPARK_AGENT = [0.95, 0.89, 0.82]          # 3.66 a round at MTP 3, P3 = 0.82
SPARK_COSTS = {2: 2.34 / 59.5 * 1e3, 3: 2.69 / 57.1 * 1e3}


def workloads() -> list[Workload]:
    q27_kinds = {"measured": Q35_PROFILE, "agent": scale(SPARK_AGENT, 0.95), "stale": scale(Q35_PROFILE, 0.40)}
    mix = [("measured", 0.6), ("agent", 0.3), ("stale", 0.1)]
    out = []
    for ratio in (1.25, 1.45):
        out.append(Workload(f"q27-gguf T1/T0={ratio}", q27_costs(ratio), q27_kinds, mix))
    out.append(Workload("q35-host", q35_costs(), q27_kinds, mix))
    out.append(Workload("q35-host measured only", q35_costs(), q27_kinds, [("measured", 1.0)]))
    spark_kinds = {"prose": SPARK_PROSE, "agent": SPARK_AGENT}
    out.append(Workload("spark prose+agent", SPARK_COSTS, spark_kinds, [("prose", 0.5), ("agent", 0.5)]))
    out.append(Workload("spark drifting", SPARK_COSTS, spark_kinds, [("prose>agent", 0.5), ("agent>prose", 0.5)]))
    return out


def draw_accepts(profile: list[float], depth: int, rng: random.Random) -> int:
    accepted, prev = 0, 1.0
    for j in range(depth):
        conditional = profile[j] / prev if prev > 0 else 0.0
        if rng.random() >= conditional:
            break
        accepted, prev = j + 1, profile[j]
    return accepted


class Estimator:
    """Per-position counts for one session, s_j / n_j estimates P(acc >= j). A position forgets only
    when it is observed again (half-life in observations of that position), so a window that is only
    probed keeps the estimate its probes made instead of drifting back to the prior."""

    def __init__(self, depth: int, half_life: float, prior: float, prior_weight: float):
        self.depth = depth
        self.decay = 0.5 ** (1.0 / half_life)
        self.n = [0.0] * depth
        self.s = [0.0] * depth
        self.prior = [prior ** (j + 1) for j in range(depth)]
        self.w = prior_weight

    def observe(self, drafted: int, accepted: int) -> None:
        """A round that drafted `drafted` tokens: each position it reached forgets a little and counts it."""
        for j in range(drafted):
            self.n[j] = self.n[j] * self.decay + 1.0
            self.s[j] *= self.decay
            if accepted > j:
                self.s[j] += 1.0

    def expected(self, k: int) -> float:
        total, prev = 1.0, 1.0
        for j in range(k):
            p = (self.s[j] + self.w * self.prior[j]) / (self.n[j] + self.w)
            prev = min(prev, p)
            total += prev
        return total


def session_profiles(workload: Workload, kind: str, rounds: int) -> list[list[float]]:
    if ">" in kind:
        first, second = kind.split(">")
        return [workload.kinds[first]] * (rounds // 2) + [workload.kinds[second]] * (rounds - rounds // 2)
    return [workload.kinds[kind]] * rounds


def simulate(workload: Workload, policy, rounds: int, seed: int, sessions: int) -> float:
    rng = random.Random(seed)
    tokens = 0
    ms = 0.0
    kinds = [k for k, _ in workload.mix]
    weights = [w for _, w in workload.mix]
    for _ in range(sessions):
        kind = rng.choices(kinds, weights)[0]
        profiles = session_profiles(workload, kind, rounds)
        t, m = policy(workload, profiles, random.Random(rng.random()))
        tokens += t
        ms += m
    return tokens / ms * 1e3


def fixed(window: int):
    def run(workload: Workload, profiles: list[list[float]], rng: random.Random) -> tuple[int, float]:
        tokens, ms = 0, 0.0
        for profile in profiles:
            a = draw_accepts(profile, window, rng) if window else 0
            tokens += a + 1
            ms += workload.costs_ms[window]
        return tokens, ms
    return run


def oracle_per_session():
    """Each session's best fixed window, picked in advance from its first profile (not a policy).

    It is not an upper bound: a session whose profile changes mid-run (the drifting workloads) is held to
    the window its first profile favours, so it can fall below the best fixed count ("spark drifting").
    """
    def run(workload: Workload, profiles: list[list[float]], rng: random.Random) -> tuple[int, float]:
        best = None
        for window in workload.costs_ms:
            profile = profiles[0]
            rate = (1.0 + sum(profile[:window])) / workload.costs_ms[window]
            if best is None or rate > best[0]:
                best = (rate, window)
        return fixed(best[1])(workload, profiles, rng)
    return run


def adaptive(arms: list[int], probe_first: int = 16, probe_max: int = 64, half_life: float = 64.0,
             margin: float = 0.02, narrow_margin: float = 0.05):
    """Per-session choice among arms, by the session's decayed acceptance and the calibrated costs.

    Every wide round observes its own extent, which also answers for each smaller window. A window
    above the current one is probed every `probe_every` rounds; out of arm 0 a probe is two wide
    rounds, because the first wide round after a narrow one verifies nothing. The interval starts at
    `probe_first` and doubles after each probe that leaves the arm unchanged, up to `probe_max`; a
    switch resets it. The current arm is
    kept unless another is better by `margin` (`narrow_margin` to enter arm 0, whose way back costs
    a round that verifies nothing).
    """
    top = max(arms)

    def run(workload: Workload, profiles: list[list[float]], rng: random.Random) -> tuple[int, float]:
        est = Estimator(top, half_life, prior=0.7, prior_weight=4.0)
        rate = lambda k: est.expected(k) / workload.costs_ms[k]
        tokens, ms = 0, 0.0
        current = top
        previous = top
        since_probe = 0
        probe_left = 0
        interval = probe_first
        for profile in profiles:
            best = max(arms, key=rate)
            need = narrow_margin if best == 0 else margin
            if best != current and rate(best) > rate(current) * (1.0 + need):
                current, interval, since_probe = best, probe_first, 0
            choice = current
            if probe_left:
                choice, probe_left = top, probe_left - 1
            elif current != top:
                since_probe += 1
                if since_probe >= interval:
                    since_probe = 0
                    interval = min(probe_max, interval * 2)
                    choice = top
                    probe_left = 1 if current == 0 else 0
            # After a narrow round the head proposed nothing: this round verifies no draft.
            extent = 0 if previous == 0 else choice
            a = draw_accepts(profile, extent, rng) if extent else 0
            tokens += a + 1
            ms += workload.costs_ms[choice]
            if extent:
                est.observe(extent, a)
            previous = choice
        return tokens, ms
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rounds", type=int, default=400, help="rounds per session")
    parser.add_argument("--sessions", type=int, default=400)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    for workload in workloads():
        windows = sorted(workload.costs_ms)
        top = max(windows)
        rows = [(f"fixed {k}", fixed(k)) for k in windows]
        rows.append(("oracle per session", oracle_per_session()))
        rows.append((f"adaptive {{{','.join(map(str, windows))}}} (needs per-window graphs)", adaptive(windows)))
        if 0 in windows:
            rows.append((f"adaptive {{0,{top}}} (narrow or wide: realisable today)", adaptive([0, top])))
            rows.append(("adaptive {0,1} (realisable with --draft-tokens 1)", adaptive([0, 1])))
        results = [(label, simulate(workload, policy, args.rounds, args.seed, args.sessions)) for label, policy in rows]
        best_fixed = max(rate for label, rate in results if label.startswith("fixed"))
        by_label = dict(results)
        print(f"\n{workload.name}: costs ms " + ", ".join(f"T{k}={workload.costs_ms[k]:.1f}" for k in windows)
              + "; mix " + ", ".join(f"{k} {w:g}" for k, w in workload.mix))
        for label, rate in results:
            line = f"  {label:<58} {rate:7.2f} tok/s  {100.0 * (rate / best_fixed - 1.0):+6.2f}% vs best fixed"
            if label.startswith("adaptive {"):
                arm_top = max(int(k) for k in label[len("adaptive {"):label.index("}")].split(","))
                line += f"  {100.0 * (rate / by_label[f'fixed {arm_top}'] - 1.0):+6.2f}% vs fixed {arm_top}"
            print(line)


if __name__ == "__main__":
    main()
