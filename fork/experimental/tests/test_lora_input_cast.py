"""lora_input_cast: disabled under BF16 autocast gives bitwise-equal results and keeps fewer copies."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from _saved_tensors import SavedTensorMeter
from peft import LoraConfig, get_peft_model
from peft.tuners.tuners_utils import BaseTunerLayer
from surogate.experimental.train.config import TrainConfig
from surogate.experimental.train.engine import _disable_lora_input_cast, run_training
from transformers import AutoConfig, AutoModelForCausalLM

QWEN3 = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    max_position_embeddings=64,
)
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
BATCH, TOKENS = 2, 12


@pytest.fixture(autouse=True, scope="module")
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def adapted_qwen3(cast: str, dropout: float = 0.0):
    """The trainer's LoRA setup: BF16 base weights, PEFT's FP32 adapters, nonzero lora_B."""
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(AutoConfig.for_model("qwen3", **QWEN3), dtype=torch.bfloat16)
    lora = LoraConfig(r=4, lora_alpha=8, lora_dropout=dropout, target_modules=TARGETS, task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    with torch.no_grad():
        for index, (name, parameter) in enumerate(model.named_parameters()):
            if "lora_B" in name:
                parameter.copy_(0.02 * torch.randn(parameter.shape, generator=torch.Generator().manual_seed(index)))
    if cast == "disabled":
        assert _disable_lora_input_cast(model) == len(TARGETS) * QWEN3["num_hidden_layers"]
    return model.train()


def step(model):
    ids = torch.randint(0, QWEN3["vocab_size"], (BATCH, TOKENS), generator=torch.Generator().manual_seed(1))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with SavedTensorMeter(model) as meter:
            logits = model(input_ids=ids).logits
        loss = logits.float().pow(2).mean()
    loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), logits.detach(), grads, meter.bytes


def test_adapters_stay_fp32_and_results_are_bitwise_equal_under_autocast():
    default, disabled = adapted_qwen3("peft_default"), adapted_qwen3("disabled")
    assert {p.dtype for p in disabled.parameters() if p.requires_grad} == {torch.float32}
    loss_a, logits_a, grads_a, bytes_a = step(default)
    loss_b, logits_b, grads_b, bytes_b = step(disabled)
    assert torch.equal(loss_a, loss_b) and torch.equal(logits_a, logits_b)
    assert grads_a.keys() == grads_b.keys() and len(grads_a) == 2 * len(TARGETS) * QWEN3["num_hidden_layers"]
    assert all(torch.equal(grads_a[name], grads_b[name]) for name in grads_a)
    # PEFT's cast makes each adapted module keep its own BF16 copy of its input for the adapter's
    # weight gradient (the frozen base weight keeps none). Without it the adapter keeps the input
    # itself, which k/v share with q, up with gate, and o_proj with attention's saved output, so
    # those copies disappear; down_proj's input has no other keeper and stays.
    tokens = BATCH * TOKENS
    per_layer = 2 * QWEN3["hidden_size"] + QWEN3["num_attention_heads"] * QWEN3["head_dim"] + QWEN3["hidden_size"]
    assert bytes_a - bytes_b == 2 * tokens * per_layer * QWEN3["num_hidden_layers"]


def test_with_lora_dropout_the_results_differ_which_is_why_the_config_refuses_it(tmp_path):
    """PEFT drops out the adapter input; without the cast the dropout runs on BF16 instead of FP32."""
    results = []
    for cast in ("peft_default", "disabled"):
        model = adapted_qwen3(cast, dropout=0.1)
        torch.manual_seed(123)  # the same dropout draws for both
        results.append(step(model))
    (loss_a, _, grads_a, _), (loss_b, _, grads_b, _) = results
    assert not torch.equal(loss_a, loss_b)
    assert not all(torch.equal(grads_a[name], grads_b[name]) for name in grads_a)
    with pytest.raises(ValueError, match="only with lora_dropout 0"):
        _config(tmp_path, "dropout", lora_input_cast="disabled", lora_dropout=0.1)
    assert _config(tmp_path, "no_dropout", lora_input_cast="disabled", lora_dropout=0.0).lora_dropout == 0.0
    assert _config(tmp_path, "cast", lora_dropout=0.1).lora_input_cast == "peft_default"


def test_disable_refuses_a_model_without_adapters():
    model = AutoModelForCausalLM.from_config(AutoConfig.for_model("qwen3", **QWEN3))
    with pytest.raises(ValueError, match="found no PEFT adapter layer"):
        _disable_lora_input_cast(model)


def _config(tmp_path: Path, name: str, **changes) -> TrainConfig:
    data = tmp_path / "tokens.jsonl"
    if not data.exists():
        rows = [{"input_ids": [1, 2, 3, 4, 5, 6], "labels": [-100, -100, 3, 4, 5, 6]}] * 2
        data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    values = dict(
        model_config={"model_type": "qwen3", **QWEN3},
        device="cpu",
        dtype="float32",
        train_jsonl=str(data),
        output_dir=str(tmp_path / name),
        gradient_checkpointing=False,
        max_sequence_length=16,
        max_steps=2,
        learning_rate=1e-3,
        optimizer="adamw",
        lora_rank=4,
        seed=5,
        shuffle=False,
        save_every=0,
    )
    values.update(changes)
    return TrainConfig(**values)


def test_trainer_sets_the_switch_on_every_adapter_layer(tmp_path, monkeypatch):
    seen = []
    original = _disable_lora_input_cast

    def spy(model):
        count = original(model)
        seen.append([m.cast_input_dtype_enabled for m in model.modules() if isinstance(m, BaseTunerLayer)])
        return count

    monkeypatch.setattr("surogate.experimental.train.engine._disable_lora_input_cast", spy)
    base = run_training(_config(tmp_path, "base"))
    off = run_training(_config(tmp_path, "off", lora_input_cast="disabled"))
    assert seen == [[False] * len(TARGETS) * QWEN3["num_hidden_layers"]]
    # FP32 on CPU: input and adapter dtypes already match, so the switch changes nothing at all.
    assert base["last_metrics"]["loss"] == off["last_metrics"]["loss"]


def test_config_refuses_the_switch_without_lora(tmp_path):
    with pytest.raises(ValueError, match="applies to LoRA adapters"):
        _config(tmp_path, "x", lora_rank=0, lora_input_cast="disabled")
    with pytest.raises(ValueError, match="peft_default or disabled"):
        _config(tmp_path, "y", lora_input_cast="bf16")
