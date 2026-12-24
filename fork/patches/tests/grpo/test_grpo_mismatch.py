"""Ledger topic T120 (mismatch measures of co-located GRPO: the ratio > 2 share and the [grpo mismatch] line).

The share is counted by the native dloss kernel in a twelfth metric slot; the slot count is spelled in five native
files (the kernel's enum, the executor's enum, the three metric buffer allocations, the binding's map and the kernel test's
mirror), and a mismatch between them would write past a buffer, so the test reads them all. The CUDA test
csrc/src/testing/kernels/test-grpo-dloss.cu checks the kernel against an fp64 reference on a GPU. Here: the log
line, the metrics row through the real ``GRPOTrainer._log_step``, the r3 stop after a step with replay shape
mismatches, and the hooks.
"""

import json
import logging
import re
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from surogate._fork import grpo_mismatch as gm
from surogate._fork import moe_rollout_policy as mp

REPO = gm.__file__.rsplit("/surogate/", 1)[0]


def read(path):
    with open(f"{REPO}/{path}", encoding="utf-8") as f:
        return f.read()


def test_metric_slot_count_agrees_across_the_native_files():
    kernel = read("csrc/src/kernels/fused_classifier.cu")
    executor = read("csrc/src/runtime/dsl/dsl_model_execution.cpp")
    test = read("csrc/src/testing/kernels/test-grpo-dloss.cu")
    for text in (kernel, executor):
        assert "    GRPO_METRIC_RATIO_GT2 = 11," in text and "    GRPO_METRIC_COUNT = 12," in text
    assert "    kRatioGt2 = 11," in test and "    kMetricCount = 12," in test
    run_state = read("csrc/src/runtime/dsl/dsl_run_state.cpp")
    assert '"grpo_metrics", EAllocationType::ON_DEVICE, {12});' in run_state
    assert '"grpo_sample_metrics", EAllocationType::ON_DEVICE, {BT_grpo * 12});' in run_state
    assert '"grpo_host_metrics", EAllocationType::PINNED, {12});' in run_state
    assert not re.search(r'"grpo_(sample_|host_)?metrics".*\b11\b', run_state)
    # The kernel counts r > 2 on every loss token, sums it per sample, and folds the per-sample mean once.
    assert "ratio_gt2_sum += importance_ratio > 2.0f ? 1.0f : 0.0f;" in kernel
    assert "reductions[GRPO_METRIC_RATIO_GT2][threadIdx.x] = ratio_gt2_sum;" in kernel
    assert "atomicAdd(metrics + GRPO_METRIC_RATIO_GT2, sample_sums[GRPO_METRIC_RATIO_GT2] / sample_total);" in kernel
    assert "metrics.ratio_gt2 = values[GRPO_METRIC_RATIO_GT2] / sample_count;" in executor
    assert '{"ratio_gt2", metrics.ratio_gt2},' in read("csrc/src/binding/py_train.cpp")
    assert "float ratio_gt2 = 0.0f;" in read("csrc/src/runtime/dsl/dsl_model.h")


def test_format_line():
    line = gm.format_line(3, {"mismatch_kl": 6.4123e-4, "ratio_gt2": 0.00125, "is_masked": 0.01},
                          {"train/r3_routable_tokens": 4096.0, "train/r3_unrouted_tokens": 2.0}, "r3_corrected", "fp8_e4m3")
    assert line == ("[grpo mismatch] step=3 mismatch_kl=0.0006412 ratio_gt2=0.001250 masked=0.010000 "
                    "r3_unrouted=2/4096 policy=r3_corrected kv=fp8_e4m3")
    assert "ratio_gt2=n/a" in gm.format_line(1, {}, {}, "exact", "engine-auto")
    assert "r3_unrouted=-" in gm.format_line(1, {}, {}, "exact", "engine-auto")
    assert gm.kv_label({}, "serve") == "engine-auto" and gm.kv_label({}, "training") == "trainer-pages"
    assert gm.kv_label({"kv_cache_dtype": "fp8_e4m3"}, "serve") == "fp8_e4m3"


def grpo_trainer(trainer_module, tmp_path, gate):
    trainer = trainer_module.GRPOTrainer.__new__(trainer_module.GRPOTrainer)
    trainer.config = SimpleNamespace(logging_steps=1)
    trainer._r3_step_summary = {"train/r3_replayed_tokens": 10.0}
    trainer.fork_r3_coverage = gate
    trainer.fork_mismatch = gm.MismatchLog(logging.getLogger("t120"), "r3_corrected" if gate else "exact", "x")
    return trainer


def log_step(trainer, metrics):
    trainer._log_step(step=1, orch_step=1, step_metrics=metrics, result={"norm": 1.0}, lr=0.01, n_mb=1,
                      expected_loss_scale=4, step_time=2.0, turn_acc=None)


def test_the_metrics_row_carries_the_share(trainer_module, tmp_path, caplog):
    from surogate.train.metrics_writer import MetricsWriter

    trainer = grpo_trainer(trainer_module, tmp_path, None)
    path = tmp_path / "metrics.jsonl"
    with MetricsWriter(str(path)) as writer, caplog.at_level(logging.INFO, logger="t120"):
        trainer.metrics_writer = writer
        log_step(trainer, {"mismatch_kl": 1e-3, "ratio_gt2": 0.02, "total_tokens": 4})
    (row,) = [json.loads(line) for line in path.read_text().splitlines()]
    assert row["train/ratio_gt2"] == pytest.approx(0.02) and row["train/r3_replayed_tokens"] == 10.0
    assert any(r.getMessage().startswith("[grpo mismatch] step=1 mismatch_kl=0.001 ratio_gt2=0.020000")
               for r in caplog.records)


def test_r3_stops_after_a_step_whose_forwards_ran_without_replay(trainer_module, tmp_path):
    trainer = grpo_trainer(trainer_module, tmp_path, mp.RoutingCoverage(0.01))
    trainer.metrics_writer = None
    log_step(trainer, {"mismatch_kl": 1e-3})
    trainer._r3_step_summary = {"train/r3_shape_mismatches": 1.0}
    with pytest.raises(RuntimeError, match="ran without replay"):
        log_step(trainer, {"mismatch_kl": 1e-3})


def test_without_the_hook_log_step_is_upstreams(trainer_module, tmp_path):
    trainer = grpo_trainer(trainer_module, tmp_path, None)
    trainer.fork_mismatch = None
    trainer.metrics_writer = None
    log_step(trainer, {"mismatch_kl": 1e-3, "ratio_gt2": 0.5})
    assert trainer._r3_step_summary == {"train/r3_replayed_tokens": 10.0}


def test_install_and_hooks():
    t = SimpleNamespace()
    log = gm.install(t, {"kv_cache_dtype": "fp8_e4m3"}, "serve", Mock(), "exact")
    assert t.fork_mismatch is log and log.kv == "fp8_e4m3" and log.policy == "exact"
    trainer = read("surogate/grpo/trainer.py")
    hook = ("        if getattr(self, \"fork_mismatch\", None) is not None:  # fork ledger T120: [grpo mismatch] line\n"
            "            self._r3_step_summary = self.fork_mismatch.log_step(self, step, step_metrics, self._r3_step_summary,\n"
            "                                                                config.logging_steps)\n")
    assert hook in trainer
    # Before the metrics row is written, which spreads _r3_step_summary into it.
    assert trainer.index(hook) < trainer.index("**self._r3_step_summary,")
    colocate = read("surogate/grpo/native_colocate.py")
    assert "grpo_mismatch.install(trainer, settings, execution, logger, moe_rollout_policy.applied_policy(config))" in colocate
