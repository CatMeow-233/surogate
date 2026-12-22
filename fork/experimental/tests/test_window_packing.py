"""``packing: window``: first-fit-decreasing packing of one accumulation window with varlen attention.

The model-level tests compare, in FP32 on the CPU, the loss and every gradient
of a window run unpacked (padded rows, SDPA with a padding mask) and packed
(one row per microbatch, per-document causal attention). They agree to FP32
rounding: packing changes the order of sums, not the objective.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from surogate.experimental.train import varlen_attention
from surogate.experimental.train.data import collate_batch
from surogate.experimental.train.engine import run_training
from surogate.experimental.train.packing import first_fit_decreasing, pack_window
from test_experimental_engine import tiny_config
from transformers import AutoConfig, AutoModelForCausalLM


@pytest.fixture(autouse=True, scope="module")
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _documents(lengths, seed=0, vocabulary=64):
    generator = torch.Generator().manual_seed(seed)
    documents = []
    for length in lengths:
        ids = torch.randint(1, vocabulary, (length,), generator=generator).tolist()
        labels = [token if torch.rand((), generator=generator) < 0.7 else -100 for token in ids]
        labels[1] = ids[1]  # at least one causal target
        documents.append({"input_ids": ids, "labels": labels})
    return documents


def _window(lengths, batch_size, seed=0):
    documents = _documents(lengths, seed)
    return [collate_batch(documents[i : i + batch_size], 0) for i in range(0, len(documents), batch_size)]


def test_first_fit_decreasing_is_deterministic_and_respects_capacity():
    lengths = [5, 9, 3, 9, 1, 7, 4, 4]
    bins = first_fit_decreasing(lengths, 10)
    assert bins == [[1, 4], [3], [5, 2], [0, 6], [7]]
    assert sorted(index for group in bins for index in group) == list(range(len(lengths)))
    assert all(sum(lengths[i] for i in group) <= 10 for group in bins)
    with pytest.raises(ValueError, match="exceeds the bin capacity"):
        first_fit_decreasing([11], 10)


def test_packed_rows_reset_positions_mask_document_starts_and_keep_every_target():
    window = _window([6, 3, 8, 2, 5, 7], batch_size=2)
    packed = pack_window(window, capacity=12, rows_per_microbatch=2)
    unpacked_targets = sum(int((batch["labels"][:, 1:] != -100).sum()) for batch in window)
    assert sum(int((row.labels[:, 1:] != -100).sum()) for row in packed) == unpacked_targets
    assert sum(row.input_ids.numel() for row in packed) == 6 + 3 + 8 + 2 + 5 + 7
    for row in packed:
        bounds = row.cu_seqlens.tolist()
        assert bounds[0] == 0 and bounds[-1] == row.input_ids.shape[1] and row.cu_seqlens.dtype == torch.int32
        assert row.documents == len(bounds) - 1
        assert row.input_ids.shape[1] <= 2 * 12
        for start, end in zip(bounds[:-1], bounds[1:], strict=True):
            assert row.position_ids[0, start:end].tolist() == list(range(end - start))
            assert row.labels[0, start] == -100
        assert row.max_seqlen == max(end - start for start, end in zip(bounds[:-1], bounds[1:], strict=True))
    assert len(packed) < len(window)


MODELS = {
    "llama-gqa": {
        "model_type": "llama",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 64,
        "attention_dropout": 0.0,
    },
    "qwen3": {
        "model_type": "qwen3",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 64,
        "attention_dropout": 0.0,
    },
}


def _models(name):
    values = dict(MODELS[name])
    model_type = values.pop("model_type")
    torch.manual_seed(5)
    padded = AutoModelForCausalLM.from_config(
        AutoConfig.for_model(model_type, **values), attn_implementation="sdpa", dtype=torch.float32
    )
    packed = AutoModelForCausalLM.from_config(
        AutoConfig.for_model(model_type, **values), attn_implementation=varlen_attention.register(), dtype=torch.float32
    )
    packed.load_state_dict(padded.state_dict())
    return padded, packed


def _token_losses(model, inputs, labels):
    logits = model(**inputs, use_cache=False).logits[:, :-1].float()
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), reduction="none")


@pytest.mark.parametrize("name", sorted(MODELS))
def test_packed_window_loss_and_gradients_match_the_unpacked_window(name):
    padded, packed = _models(name)
    masks = []
    original = varlen_attention.attention

    def spy(module, query, key, value, attention_mask, **kwargs):
        masks.append(attention_mask)
        return original(module, query, key, value, attention_mask, **kwargs)

    from transformers import AttentionInterface

    AttentionInterface.register(varlen_attention.NAME, spy)
    try:
        window = _window([9, 4, 13, 3, 6, 11, 2, 7], batch_size=2, seed=1)
        valid = sum(int((batch["labels"][:, 1:] != -100).sum()) for batch in window)
        per_document_unpacked = []
        for batch in window:
            losses = _token_losses(
                padded, {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}, batch["labels"]
            ).view(batch["input_ids"].shape[0], -1)
            per_document_unpacked += list(losses.sum(dim=1))
            (losses.sum() / valid).backward()
        rows = pack_window(window, capacity=16, rows_per_microbatch=2)
        per_document_packed = {}
        lengths = [9, 4, 13, 3, 6, 11, 2, 7]
        for row in rows:
            inputs = {
                "input_ids": row.input_ids,
                "position_ids": row.position_ids,
                "cu_seq_lens_q": row.cu_seqlens,
                "cu_seq_lens_k": row.cu_seqlens,
                "max_length_q": row.max_seqlen,
                "max_length_k": row.max_seqlen,
            }
            losses = _token_losses(packed, inputs, row.labels)
            (losses.sum() / valid).backward()
            bounds = row.cu_seqlens.tolist()
            for start, end in zip(bounds[:-1], bounds[1:], strict=True):
                # Token t's loss sits at index t - 1 of the shifted row: doc tokens start+1 .. end-1.
                per_document_packed.setdefault(end - start, []).append(losses[start : end - 1].sum())
    finally:
        AttentionInterface.register(varlen_attention.NAME, original)
    assert masks and all(mask is None for mask in masks), "transformers must not build a mask for packed rows"
    assert len(rows) < len(window)
    # Leakage: each document's loss is its unpacked loss (documents have distinct lengths here).
    for length, loss in zip(lengths, per_document_unpacked, strict=True):
        (packed_loss,) = per_document_packed[length]
        torch.testing.assert_close(packed_loss, loss, rtol=1e-5, atol=1e-5)
    for (parameter_name, reference), (_, candidate) in zip(
        padded.named_parameters(), packed.named_parameters(), strict=True
    ):
        torch.testing.assert_close(candidate.grad, reference.grad, rtol=1e-4, atol=1e-6, msg=parameter_name)


_TINY = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "max_position_embeddings": 64,
}
# Attention that per-document causal attention does not reproduce, each with the argument the
# attention interface receives. Packed rows of this window hold documents of up to 13 tokens.
UNSUPPORTED = {
    "mistral-sliding-window": ("mistral", {"sliding_window": 4}, "sliding"),
    "qwen3-sliding-window": (
        "qwen3",
        {"use_sliding_window": True, "sliding_window": 4, "max_window_layers": 0},
        "sliding",
    ),
    "gemma2-softcap": (
        "gemma2",
        {"sliding_window": 64, "attn_logit_softcapping": 1.0, "query_pre_attn_scalar": 8},
        "softcap",
    ),
}


def _config(model_type, extra):
    return AutoConfig.for_model(model_type, **_TINY, **extra)


def _packed_rows():
    window = _window([9, 4, 13, 3, 6, 11, 2, 7], batch_size=2, seed=1)
    return pack_window(window, capacity=16, rows_per_microbatch=2)


def _packed_inputs(row):
    return {
        "input_ids": row.input_ids,
        "position_ids": row.position_ids,
        "cu_seq_lens_q": row.cu_seqlens,
        "cu_seq_lens_k": row.cu_seqlens,
        "max_length_q": row.max_seqlen,
        "max_length_k": row.max_seqlen,
    }


@pytest.mark.parametrize("name", sorted(UNSUPPORTED))
def test_attention_that_packing_would_change_is_refused(name):
    """Without the refusal these models train a different objective when packed (relative loss error about 2e-3)."""
    model_type, extra, message = UNSUPPORTED[name]
    with pytest.raises(ValueError, match=message):
        varlen_attention.check_model_config(_config(model_type, extra), max_sequence_length=16)
    torch.manual_seed(5)
    model = AutoModelForCausalLM.from_config(
        _config(model_type, extra), attn_implementation=varlen_attention.register(), dtype=torch.float32
    )
    with pytest.raises(ValueError, match=message):
        model(**_packed_inputs(_packed_rows()[0]), use_cache=False)


def test_a_sliding_window_as_wide_as_the_longest_document_is_accepted_and_exact():
    config = _config("mistral", {"sliding_window": 16})
    varlen_attention.check_model_config(config, max_sequence_length=16)
    with pytest.raises(ValueError, match="sliding"):
        varlen_attention.check_model_config(config, max_sequence_length=17)
    # Plain Qwen3 keeps a sliding_window value but no sliding layers.
    varlen_attention.check_model_config(_config("qwen3", {"sliding_window": 4}), max_sequence_length=2048)
    torch.manual_seed(5)
    padded = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa", dtype=torch.float32)
    packed = AutoModelForCausalLM.from_config(
        _config("mistral", {"sliding_window": 16}), attn_implementation=varlen_attention.register(), dtype=torch.float32
    )
    packed.load_state_dict(padded.state_dict())
    window = _window([9, 4, 13, 3, 6, 11, 2, 7], batch_size=2, seed=1)
    with torch.no_grad():
        unpacked = sum(
            _token_losses(
                padded, {"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]}, b["labels"]
            ).sum()
            for b in window
        )
        total = sum(_token_losses(packed, _packed_inputs(row), row.labels).sum() for row in _packed_rows())
    torch.testing.assert_close(total, unpacked, rtol=1e-5, atol=1e-5)


def test_trainer_refuses_packing_for_a_sliding_window_model(tmp_path):
    data = tmp_path / "short.jsonl"
    _write_documents(data, [5, 3, 7, 4])
    config = tiny_config(tmp_path, "window", train_jsonl=str(data), packing="window", max_steps=1, save_every=0)
    config.model_config = {"model_type": "mistral", **_TINY, "sliding_window": 3}
    with pytest.raises(ValueError, match="sliding-window"):
        run_training(config)


def _write_documents(path: Path, lengths):
    rows = _documents(lengths, seed=3, vocabulary=32)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_trainer_packs_each_window_and_keeps_the_losses(tmp_path):
    data = tmp_path / "short.jsonl"
    _write_documents(data, [5, 3, 7, 4, 6, 2, 5, 3, 4, 6, 7, 2])
    base = tiny_config(
        tmp_path,
        "none",
        train_jsonl=str(data),
        gradient_accumulation_steps=4,
        batch_size=1,
        max_steps=3,
        save_every=0,
    )
    unpacked = run_training(base)
    packed = run_training(replace(base, output_dir=str(tmp_path / "window"), packing="window"))
    rows = {}
    for name, result in (("none", unpacked), ("window", packed)):
        rows[name] = [json.loads(line) for line in Path(result["metrics_path"]).read_text().splitlines()]
    assert [row["valid_tokens"] for row in rows["none"]] == [row["valid_tokens"] for row in rows["window"]]
    assert [row["microbatches"] for row in rows["none"]] == [4, 4, 4]
    assert all(row["microbatches"] < 4 for row in rows["window"])
    for left, right in zip(rows["none"], rows["window"], strict=True):
        assert right["loss"] == pytest.approx(left["loss"], rel=1e-5)
    manifest = json.loads(Path(packed["manifest"]).read_text())
    assert manifest["config"]["packing"] == "window"


@pytest.mark.parametrize(
    "switches",
    [
        {"fused_kernels": ["rms_norm", "swiglu"]},
        {"lora_rank": 2, "lora_dropout": 0.0, "lora_input_cast": "disabled"},
        {"lisa_layers": 1, "lisa_outside_policy": "freeze"},
        {"lisa_layers": 1, "lisa_outside_policy": "freeze", "fused_kernels": ["rms_norm", "swiglu"]},
    ],
    ids=["fused", "lora", "lisa", "lisa+fused"],
)
def test_packing_combines_with_the_other_opt_in_switches(tmp_path, switches):
    """Each switch was built and tested alone; together they must still train on the same objective."""
    data = tmp_path / "short.jsonl"
    _write_documents(data, [5, 3, 7, 4, 6, 2, 5, 3])
    base = tiny_config(
        tmp_path,
        "plain",
        train_jsonl=str(data),
        gradient_accumulation_steps=4,
        batch_size=1,
        max_steps=3,
        save_every=0,
        **switches,
    )
    losses = {}
    for name, packing in (("switches", "none"), ("switches+window", "window")):
        result = run_training(replace(base, output_dir=str(tmp_path / name), packing=packing))
        rows = [json.loads(line) for line in Path(result["metrics_path"]).read_text().splitlines()]
        losses[name] = [row["loss"] for row in rows]
    assert len(losses["switches"]) == 3
    assert losses["switches+window"] == pytest.approx(losses["switches"], rel=1e-5)


class _Heads(torch.nn.Module):
    pass


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("kv_heads", [8, 2])
def test_cuda_varlen_kernel_matches_per_document_sdpa(kv_heads):
    """The FlashAttention varlen path against the CPU path's per-document SDPA, forward and backward, in BF16."""
    generator = torch.Generator(device="cuda").manual_seed(0)
    lengths = [37, 300, 5, 128, 1]
    tokens = sum(lengths)
    cu_seqlens = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device="cuda")

    def tensor(heads):
        values = torch.randn(1, heads, tokens, 64, device="cuda", generator=generator, dtype=torch.bfloat16)
        return values.requires_grad_()

    query, key, value = tensor(8), tensor(kv_heads), tensor(kv_heads)
    kwargs = {"cu_seq_lens_q": cu_seqlens, "max_length_q": max(lengths)}
    fused, _ = varlen_attention.attention(_Heads(), query, key, value, None, scaling=0.125, **kwargs)
    upstream = torch.randn_like(fused)
    fused_grads = torch.autograd.grad(fused, (query, key, value), upstream)
    groups = 8 // kv_heads
    pieces = []
    for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist(), strict=True):
        k = key[:, :, start:end].repeat_interleave(groups, dim=1)
        v = value[:, :, start:end].repeat_interleave(groups, dim=1)
        q = query[:, :, start:end]
        pieces.append(F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True, scale=0.125))
    reference = torch.cat(pieces, dim=2).transpose(1, 2)
    reference_grads = torch.autograd.grad(reference, (query, key, value), upstream.float())
    torch.testing.assert_close(fused.float(), reference, rtol=2e-2, atol=2e-2)
    for got, expected in zip(fused_grads, reference_grads, strict=True):
        torch.testing.assert_close(got.float(), expected.float(), rtol=5e-2, atol=5e-2)
