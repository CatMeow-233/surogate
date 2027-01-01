"""Disposable benchmarks must run real updates without writing model artifacts."""

import json
from pathlib import Path

import pytest
import torch

from surogate.experimental.train.benchmark import benchmark, main
from surogate.experimental.train.config import load_config


@pytest.fixture
def config(tmp_path):
    source = Path(__file__).resolve().parents[2] / "examples" / "experimental" / "smoke.yaml"
    config = load_config(source)
    config.output_dir = str(tmp_path / "training")
    config.shuffle = False
    config.selective_logits = True
    return config


def test_benchmark_times_only_measured_steps_without_checkpoint_or_export(config, tmp_path, monkeypatch, capsys):
    from transformers import PreTrainedModel

    def unexpected_save(*args, **kwargs):
        pytest.fail("a disposable trial must not save weights")

    monkeypatch.setattr(torch, "save", unexpected_save)
    monkeypatch.setattr(PreTrainedModel, "save_pretrained", unexpected_save)
    path = tmp_path / "trial.json"
    path.write_text(json.dumps(config.to_dict()))
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        assert main([str(path), "--warmup", "1", "--steps", "1"]) == 0
        trial = json.loads(capsys.readouterr().out)
        control = benchmark(config, warmup=1, steps=1, dense=True)
        batched = benchmark(config, warmup=1, steps=1, batch_size=2)
        config.train_jsonl = str(tmp_path / "missing.jsonl")
        synthetic = benchmark(config, warmup=0, steps=1, synthetic=True)
        dense = benchmark(config, warmup=0, steps=1, synthetic=True, dense=True, batch_size=2)
    finally:
        torch.set_num_threads(previous)
    assert not Path(config.output_dir).exists()
    assert trial["device"] == "cpu" and trial["peak_cuda_bytes"] == trial["peak_cuda_reserved_bytes"] == 0
    assert trial["valid_tokens"] == control["valid_tokens"] == batched["valid_tokens"] == 11
    assert trial["projected_rows"] == 12
    assert trial["dense_rows"] == control["projected_rows"] == 14
    assert trial["last_loss"] == pytest.approx(control["last_loss"], abs=1e-6)
    assert trial["valid_tokens_per_second"] == pytest.approx(11 / trial["step_seconds_mean"])
    assert batched["batch_size"] == 2 and batched["gradient_accumulation_steps"] == 1
    assert synthetic["data_fingerprint"] == dense["data_fingerprint"]
    assert synthetic["synthetic"] and synthetic["projected_rows"] == synthetic["valid_tokens"] == 16
    assert dense["projected_rows"] == 64 and dense["valid_tokens"] == 16
    assert config.batch_size == 1 and config.gradient_accumulation_steps == 2


@pytest.mark.parametrize("updates", [{"warmup": -1}, {"steps": 0}, {"batch_size": 0}, {"batch_size": 3}])
def test_benchmark_rejects_invalid_windows_or_batch_sizes(config, updates):
    with pytest.raises(ValueError):
        benchmark(config, **{"warmup": 0, "steps": 1, **updates})
