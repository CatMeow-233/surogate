"""The MTP draft-count replay (fork/patches/bench/mtp_window_sim.py) reproduces the rows it is built from.

The replay decides whether a per-session MTP draft count is worth engine code (fork/docs/performance.md
records the decision: not built). Its inputs are measured rows of surogate/serve/BENCHMARKS.md; this checks that a fixed
draft count in the replay gives those rows back, so a later run with the owner's own figures starts from a
calibrated model, and that the estimator's counterfactual (a window-D round answers for every smaller window)
holds on its own draws.
"""

import importlib.util
import random
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
SIM = REPO / "fork/patches/bench/mtp_window_sim.py"


@pytest.fixture(scope="module")
def sim():
    spec = importlib.util.spec_from_file_location("mtp_window_sim", SIM)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def workload(sim, name):
    return next(w for w in sim.workloads() if w.name == name)


def rate(sim, w, policy, sessions=60):
    return sim.simulate(w, policy, rounds=400, seed=3, sessions=sessions)


@pytest.mark.parametrize("window,measured", [(0, 32.6), (1, 35.2), (2, 34.6), (3, 32.6)])
def test_q35_fixed_windows_give_back_the_measured_rows(sim, window, measured):
    w = workload(sim, "q35-host measured only")
    assert rate(sim, w, sim.fixed(window)) == pytest.approx(measured, rel=0.015)


@pytest.mark.parametrize("window,measured", [(1, 83.3), (2, 76.9), (3, 69.9)])
def test_q27_fixed_windows_give_back_the_measured_rows(sim, window, measured):
    w = workload(sim, "q27-gguf T1/T0=1.25")
    only_measured = sim.Workload(w.name, w.costs_ms, w.kinds, [("measured", 1.0)])
    assert rate(sim, only_measured, sim.fixed(window)) == pytest.approx(measured, rel=0.015)


def test_spark_round_costs(sim):
    w = workload(sim, "spark prose+agent")
    assert w.costs_ms[3] / w.costs_ms[2] == pytest.approx(1.20, abs=0.01)   # "~20% more"
    prose = sim.Workload(w.name, w.costs_ms, w.kinds, [("prose", 1.0)])
    assert rate(sim, prose, sim.fixed(2)) == pytest.approx(59.5, rel=0.015)
    assert rate(sim, prose, sim.fixed(3)) == pytest.approx(57.1, rel=0.015)


def test_a_wide_round_answers_for_every_smaller_window(sim):
    profile = sim.Q35_PROFILE
    for seed in range(200):
        wide = sim.draw_accepts(profile, 3, random.Random(seed))
        for k in (1, 2):
            assert sim.draw_accepts(profile, k, random.Random(seed)) == min(wide, k)


def test_on_measured_rows_alone_no_policy_beats_the_best_fixed_count(sim):
    # The finding performance.md records: the gain needs session populations nobody has measured.
    w = workload(sim, "q35-host measured only")
    best = max(rate(sim, w, sim.fixed(k)) for k in w.costs_ms)
    assert rate(sim, w, sim.adaptive(sorted(w.costs_ms))) <= best * 1.005
