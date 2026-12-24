"""CPU tests of the co-located in-flight check (ledger T28, surogate/_fork/colocate_inflight.py).

The configs are the real GRPOOrchestratorConfig / GRPOInferenceConfig, sized by upstream's own
size_pending_capacity, so the numbers are the ones grpo_native_colocate passes to the server.
"""

import ast
from pathlib import Path

import pytest

from surogate._fork import colocate_inflight
from surogate.core.config.grpo_inference_config import GRPOInferenceConfig
from surogate.core.config.grpo_orch_config import GRPOOrchestratorConfig
from surogate.grpo.utils.capacity import size_pending_capacity
from surogate.utils.dict import DictDefault

REPO = Path(__file__).resolve().parents[4]
ENV = colocate_inflight.ENV


def _log():
    log = type("L", (), {})()
    log.infos, log.warnings = [], []
    log.info = log.infos.append
    log.warning = log.warnings.append
    return log


def _sized(batch_size=2048, max_num_seqs=8, **orch):
    """The THOR section 4 shape: batch_size 2048, 16 per example, lanes from infer.max_num_seqs."""
    orch_config = GRPOOrchestratorConfig(DictDefault(dict(batch_size=batch_size, rollouts_per_example=16,
                                                          model=dict(name="m"), **orch)))
    infer_config = GRPOInferenceConfig(DictDefault(dict(max_num_seqs=max_num_seqs)))
    size_pending_capacity(infer_config, orch_config)
    return infer_config, orch_config


def test_documented_thor_shape_is_over_the_bound_and_default_only_warns():
    infer_config, orch_config = _sized()
    assert colocate_inflight.admission_bound(infer_config) == 520
    log = _log()
    assert colocate_inflight.check(infer_config, orch_config, log, env={}) == 2048
    assert orch_config.max_inflight_rollouts == 2048  # warn changes nothing
    assert len(log.warnings) == 1 and "at most 520" in log.warnings[0] and ENV in log.warnings[0]


def test_refuse_raises_before_anything_is_built():
    infer_config, orch_config = _sized()
    with pytest.raises(ValueError, match="at most 520"):
        colocate_inflight.check(infer_config, orch_config, _log(), env={ENV: "refuse"})
    assert orch_config.max_inflight_rollouts == 2048


def test_bound_lowers_inflight_to_the_bound():
    infer_config, orch_config = _sized()
    log = _log()
    assert colocate_inflight.check(infer_config, orch_config, log, env={ENV: "bound"}) == 520
    assert orch_config.max_inflight_rollouts == 520 and not log.warnings and len(log.infos) == 1


def test_documented_fix_fits_and_is_silent():
    # thor-grpo.md section 4 sets max_inflight_rollouts: 512, with 8 lanes or with the default min(16, batch).
    for lanes in (8, 16):
        infer_config, orch_config = _sized(max_num_seqs=lanes, max_inflight_rollouts=512)
        log = _log()
        for value in ("warn", "refuse", "bound"):
            assert colocate_inflight.check(infer_config, orch_config, log, env={ENV: value}) is None
        assert orch_config.max_inflight_rollouts == 512 and not log.warnings and not log.infos


def test_explicit_pending_below_demand_is_reported_too():
    # Upstream is silent here: an explicit max_pending_requests always wins.
    orch_config = GRPOOrchestratorConfig(DictDefault(dict(batch_size=256, rollouts_per_example=16, model=dict(name="m"))))
    infer_config = GRPOInferenceConfig(DictDefault(dict(max_num_seqs=8, max_pending_requests=64)))
    size_pending_capacity(infer_config, orch_config)
    log = _log()
    colocate_inflight.check(infer_config, orch_config, log, env={})
    assert len(log.warnings) == 1 and "at most 72" in log.warnings[0]


def test_eval_demand_is_kept_out_of_the_lowered_inflight():
    infer_config, orch_config = _sized(eval=dict(num_examples=10, rollouts_per_example=4))
    assert colocate_inflight.check(infer_config, orch_config, _log(), env={ENV: "bound"}) == 480


def test_bound_refuses_when_no_group_fits():
    infer_config, orch_config = _sized(eval=dict(num_examples=130, rollouts_per_example=4))
    with pytest.raises(ValueError, match="no max_inflight_rollouts"):
        colocate_inflight.check(infer_config, orch_config, _log(), env={ENV: "bound"})


@pytest.mark.parametrize("value", ["Bound", "1", "on", " warn"])
def test_unknown_value_is_refused(value):
    infer_config, orch_config = _sized(max_inflight_rollouts=512)
    with pytest.raises(ValueError, match=ENV):
        colocate_inflight.check(infer_config, orch_config, _log(), env={ENV: value})


def test_native_colocate_checks_right_after_sizing_and_before_the_trainer():
    source = (REPO / "surogate/grpo/native_colocate.py").read_text()
    body = next(node for node in ast.walk(ast.parse(source))
                if isinstance(node, ast.FunctionDef) and node.name == "grpo_native_colocate")
    calls = sorted((node.lineno, node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None))
                   for node in ast.walk(body) if isinstance(node, ast.Call))
    calls = [c for _, c in calls if c in ("size_pending_capacity", "fork_check_inflight", "GRPOTrainer")]
    assert calls[:3] == ["size_pending_capacity", "fork_check_inflight", "GRPOTrainer"]
    lines = source.splitlines()
    sized = next(i for i, line in enumerate(lines) if "size_pending_capacity(infer_config, orch_config)" in line)
    checked = next(i for i, line in enumerate(lines) if "fork_check_inflight(infer_config, orch_config, logger)" in line)
    passed = next(i for i, line in enumerate(lines) if 'settings["max_pending_requests"]' in line)
    assert sized < checked < passed
