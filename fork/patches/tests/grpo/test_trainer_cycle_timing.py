"""Measure acquisition/publication separately without changing compute throughput semantics."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from surogate._fork import grpo_cycle_timing
from surogate.train.metrics_writer import MetricsWriter


class _Clock:
    def __init__(self):
        self.seconds = 0.0
        self.wall_offset = 0.0

    def advance(self, seconds, result=None):
        self.seconds += seconds
        return result

    def perf_counter(self):
        return 100.0 + self.seconds

    def time(self):
        return 1000.0 + self.seconds + self.wall_offset


@pytest.mark.parametrize("dispatch_pp", [False, True])
def test_cycle_records_stage_boundaries_and_excludes_checkpointing(
    trainer_module,
    monkeypatch,
    tmp_path,
    dispatch_pp,
):
    clock = _Clock()
    monkeypatch.setattr(trainer_module, "time", clock)
    trainer = trainer_module.GRPOTrainer.__new__(trainer_module.GRPOTrainer)
    trainer.config = SimpleNamespace(
        max_steps=2,
        model="test",
        gpus=1,
        sequence_len=4,
        learning_rate=0.01,
        lora=True,
        lora_rank=2,
        lora_alpha=4,
        recipe="bf16",
        optimizer="adamw",
        doc_masking=True,
        noise_scheduler=None,
        turn_diagnostics=False,
        logging_steps=1,
        weight_decay=0.0,
        max_grad_norm=1.0,
        adamw_beta1=0.9,
        adamw_beta2=0.99,
        adamw_epsilon=1e-8,
        save_steps=1,
        checkpoint_dir=str(tmp_path / "checkpoints"),
        output_dir=str(tmp_path),
        merge_adapter=False,
        loss=SimpleNamespace(
            kl_tau=0.1,
            adv_tau=1.0,
            teacher_tau=0.0,
            ipo_mask_low=0.2,
            ipo_mask_high=0.2,
            ratio_clip=7.0,
        ),
    )
    micro_batch = {
        "input_ids": np.array([[1, 2]], dtype=np.int32),
        "position_ids": np.array([[0, 1]], dtype=np.int32),
        "targets": np.array([[2, 0]], dtype=np.int32),
        "advantages": np.array([[0.0, 1.0]], dtype=np.float32),
        "inference_logprobs": np.array([[0.0, -0.5]], dtype=np.float32),
        "loss_mask": np.array([[False, True]]),
        "temperatures": np.ones((1, 2), dtype=np.float32),
        "teacher_logprobs": None,
    }
    metrics = {"total_tokens": 2, "policy_loss": 0.25}
    trainer.start_step = 1  # A resumed step publishes weights before acquisition.
    trainer.phase_controller = None
    trainer._setup_data = Mock()
    trainer.broadcast = SimpleNamespace(
        broadcast=lambda *_: clock.advance(2),
        cleanup=lambda *_: None,
    )

    def pack():
        clock.advance(3)
        clock.wall_offset -= 100  # A wall-clock correction must not affect cycle timings.

    trainer.packer = SimpleNamespace(pack=pack)
    trainer.data_loader = SimpleNamespace(
        wait_for_batch=lambda: clock.advance(5),
        get_batch=lambda: clock.advance(7, [micro_batch]),
    )
    trainer.lr_schedule = SimpleNamespace(get_lr=lambda _: 0.01)
    trainer._dispatch_pp = dispatch_pp
    trainer._r3_warned_pp = False
    trainer._r3_active = False
    trainer._r3_stats = {}
    trainer._r3_step_summary = {}
    trainer.trainer = SimpleNamespace(
        set_grad_accumulation=Mock(),
        step_grpo_native=lambda *args, **kwargs: clock.advance(11),
        update_with_config=lambda *_: clock.advance(13, {"norm": 1.0}),
        get_grpo_native_metrics=lambda: metrics,
        save_checkpoint=lambda *_: clock.advance(19),
        export_adapter=Mock(),
    )

    def dispatch_step(*_):
        trainer._diag_metrics = metrics
        return clock.advance(24, {"norm": 1.0})

    trainer._dispatch_pp_step = dispatch_step
    cycle_log = Mock()
    monkeypatch.setattr(grpo_cycle_timing, "logger", cycle_log)
    metrics_path = tmp_path / "metrics.jsonl"
    with MetricsWriter(str(metrics_path)) as writer:
        trainer.metrics_writer = writer
        trainer.train()

    (row,) = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    assert row["step"] == 1 and row["train/orch_step"] == 1
    assert row["train/publish_duration_ms"] == 2000
    assert row["train/pack_duration_ms"] == 3000
    assert row["train/batch_wait_duration_ms"] == 5000
    assert row["train/batch_receive_duration_ms"] == 7000
    assert row["train/cycle_duration_ms"] == 41000
    # Existing metrics still describe only the 11+13 seconds of training.
    assert row["train/duration_ms"] == 24000
    assert row["train/tokens_per_second"] == pytest.approx(2 / 24)
    # The cycle timings are printed as their own line on the logged step.
    cycle_log.info.assert_called_once_with(
        "step=1 cycle=41.000s publish=2.000s pack=3.000s batch_wait=5.000s receive=7.000s"
    )
    # The 19-second checkpoint and terminal publications happen after the
    # measured cycle; omitting them from cycle duration is intentional.
    assert clock.seconds > row["train/cycle_duration_ms"] / 1000 + 19
    trainer.trainer.set_grad_accumulation.assert_called_once_with(1)
    trainer.trainer.export_adapter.assert_called_once()


def test_both_train_loops_log_the_cycle_line_with_its_arguments_in_order(monkeypatch, source_block):
    """The two log_cycle_summary calls of GRPOTrainer.train (dispatch-PP and the micro-batch loop), executed from
    the checkout: (step, logging_steps, cycle_metrics), the order the summary gates its line on."""
    calls = []
    monkeypatch.setattr(grpo_cycle_timing, "log_cycle_summary", lambda *args: calls.append(args))
    metrics = {"train/cycle_duration_ms": 1.0}
    sites = None
    for occurrence in (0, 1):
        ns = dict(step=6, config=SimpleNamespace(logging_steps=3), cycle_metrics=metrics)
        _, sites = source_block("surogate/grpo/trainer.py", "train",
                                "from surogate._fork.grpo_cycle_timing import log_cycle_summary",
                                "log_cycle_summary(", ns, occurrence)
    assert sites == 2 and calls == [(6, 3, metrics)] * 2
