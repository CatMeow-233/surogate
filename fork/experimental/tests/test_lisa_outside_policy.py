"""lisa_outside_policy: freeze truncates the backward pass at the lowest selected decoder block."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from _saved_tensors import SavedTensorMeter
from surogate.experimental.train.config import TrainConfig
from surogate.experimental.train.engine import run_training
from surogate.experimental.train.layers import LayerSampler, freeze_outside_layers
from transformers import AutoConfig, AutoModelForCausalLM

LLAMA = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=64,
    tie_word_embeddings=True,
)


@pytest.fixture(autouse=True, scope="module")
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def llama(checkpointing: bool):
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(AutoConfig.for_model("llama", **LLAMA))
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.train()


def select_only(model, active: int):
    for index, layer in enumerate(model.model.layers):
        for parameter in layer.parameters():
            parameter.requires_grad_(index == active)


def run(model):
    """Saved bytes, decoder blocks whose backward ran, and the gradients of one step."""
    reached = []
    handles = [
        layer.register_full_backward_hook(lambda module, grad_in, grad_out, i=i: reached.append(i))
        for i, layer in enumerate(model.model.layers)
    ]
    ids = torch.randint(0, LLAMA["vocab_size"], (2, 10), generator=torch.Generator().manual_seed(3))
    try:
        with SavedTensorMeter(model) as meter:
            logits = model(input_ids=ids).logits
        logits.pow(2).mean().backward()
    finally:
        for handle in handles:
            handle.remove()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return meter.bytes, sorted(set(reached)), grads


@pytest.mark.parametrize("checkpointing", [False, True])
def test_freeze_stops_the_backward_pass_at_the_lowest_selected_block(checkpointing):
    active = 2
    train = llama(checkpointing)
    select_only(train, active)
    train_bytes, train_reached, train_grads = run(train)
    frozen_model = llama(checkpointing)
    frozen = freeze_outside_layers(frozen_model)
    assert frozen == ["model.embed_tokens.weight", "model.norm.weight"]  # the LM head is the tied embedding
    select_only(frozen_model, active)
    frozen_bytes, frozen_reached, frozen_grads = run(frozen_model)
    # LISA's train policy runs the backward pass of every block down to the trainable embedding.
    assert train_reached == [0, 1, 2, 3] and frozen_reached == [2, 3]
    assert "model.embed_tokens.weight" in train_grads and "model.embed_tokens.weight" not in frozen_grads
    # The selected block's gradients do not depend on what lies below it.
    for name, grad in frozen_grads.items():
        assert torch.equal(grad, train_grads[name]), name
    assert set(frozen_grads) == {name for name in train_grads if name.startswith(f"model.layers.{active}.")}
    # Blocks below the lowest selected one keep no activations.
    assert frozen_bytes < train_bytes


def test_freeze_without_checkpointing_saves_nothing_below_the_lowest_selected_block():
    """With every block but the top one frozen, autograd keeps only that block's and the head's tensors."""
    measured = {}
    for active in (3, 1):
        model = llama(False)
        freeze_outside_layers(model)
        select_only(model, active)
        measured[active] = run(model)[0]
    # Selecting block 1 instead of 3 adds the activations of blocks 1 and 2 (top block is the same work).
    full = llama(False)
    full_bytes = run(full)[0]
    assert measured[3] < measured[1] < full_bytes


def test_freeze_removes_the_input_require_grads_hook():
    model = llama(True)
    assert model._require_grads_hooks
    freeze_outside_layers(model)
    assert not getattr(model, "_require_grads_hooks", None)
    ids = torch.zeros((1, 4), dtype=torch.long)
    assert not model.get_input_embeddings()(ids).requires_grad


def test_sampler_checks_the_freeze_and_records_the_policy():
    model = llama(False)
    with pytest.raises(ValueError, match="still trainable: model.embed_tokens.weight, model.norm.weight"):
        LayerSampler(model, 1, 1, outside_policy="freeze")
    freeze_outside_layers(model)
    sampler = LayerSampler(model, 1, 1, outside_policy="freeze")
    state = sampler.state_dict()
    assert state["outside_policy"] == "freeze"
    other = LayerSampler(model, 1, 1, outside_policy="train")
    with pytest.raises(ValueError, match="outside_policy"):
        other.load_state_dict(state)
    legacy = {key: value for key, value in other.state_dict().items() if key != "outside_policy"}
    other.load_state_dict(legacy)  # a state saved before the key existed counts as "train"
    with pytest.raises(ValueError, match="outside_policy must be one of"):
        LayerSampler(model, 1, 1, outside_policy="rotate")


def _config(tmp_path: Path, name: str, **changes) -> TrainConfig:
    data = tmp_path / "tokens.jsonl"
    if not data.exists():
        rows = [{"input_ids": [1, 2, 3, 4, 5, 6, 7], "labels": [-100, -100, 3, 4, 5, 6, 7]}] * 4
        data.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    values = dict(
        model_config={"model_type": "llama", **LLAMA},
        device="cpu",
        dtype="float32",
        train_jsonl=str(data),
        output_dir=str(tmp_path / name),
        gradient_checkpointing=True,
        max_sequence_length=16,
        max_steps=2,
        learning_rate=1e-2,
        lisa_layers=1,
        lisa_interval=1,
        seed=11,
        shuffle=False,
        save_every=1,
        projection_rank=1,
    )
    values.update(changes)
    return TrainConfig(**values)


def test_training_with_freeze_never_moves_the_embedding_and_resumes(tmp_path):
    config = _config(tmp_path, "freeze", lisa_outside_policy="freeze")
    result = run_training(config)
    manifest = json.loads(Path(result["manifest"]).read_text())
    assert manifest["lisa_outside_frozen_parameters"] == ["model.embed_tokens.weight", "model.norm.weight"]
    assert "model.embed_tokens.weight" not in [row["name"] for row in manifest["trainable_parameter_report"]]
    state = torch.load(result["checkpoint"], weights_only=True, map_location="cpu")
    values = dict(LLAMA)
    torch.manual_seed(config.seed)
    initial = AutoModelForCausalLM.from_config(AutoConfig.for_model("llama", **values)).state_dict()
    assert torch.equal(state["model_state"]["model.embed_tokens.weight"], initial["model.embed_tokens.weight"])
    assert torch.equal(state["model_state"]["model.norm.weight"], initial["model.norm.weight"])
    assert any(
        not torch.equal(state["model_state"][name], initial[name])
        for name in initial
        if name.startswith("model.layers.")
    )
    assert state["layer_state"]["outside_policy"] == "freeze"
    first = Path(result["checkpoint"]).parent / "step-00000001.pt"
    resumed = run_training(
        _config(tmp_path, "resumed", lisa_outside_policy="freeze", max_steps=3), resume_from=str(first)
    )
    full = run_training(_config(tmp_path, "full", lisa_outside_policy="freeze", max_steps=3))
    resumed_state = torch.load(resumed["checkpoint"], weights_only=True, map_location="cpu")["model_state"]
    full_state = torch.load(full["checkpoint"], weights_only=True, map_location="cpu")["model_state"]
    assert resumed["step"] == 3 and all(torch.equal(resumed_state[name], full_state[name]) for name in full_state)
    with pytest.raises(ValueError, match="lisa_outside_policy"):
        run_training(_config(tmp_path, "other", max_steps=3), resume_from=str(first))


def test_config_refuses_freeze_without_layer_sampling(tmp_path):
    with pytest.raises(ValueError, match="set lisa_layers"):
        _config(tmp_path, "x", lisa_layers=0, lisa_outside_policy="freeze")
    with pytest.raises(ValueError, match="train or freeze"):
        _config(tmp_path, "y", lisa_outside_policy="rotate")
