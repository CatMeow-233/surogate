"""CPU checks of the fork's Qwen2ForCausalLM declaration (ledger topic T74).

The native runtime needs a GPU, so the logits parity here runs the compiled DSL IR
itself: a small fp64 interpreter walks the IR's forward operations in order, with
the weights of a random 2-layer transformers `Qwen2ForCausalLM` loaded through the
IR's own `hf_mapping` (the fused q|k|v weight and bias, the fused up|gate MLP weight).
It checks the declaration, the config mapping and the weight mapping against
transformers. It does not check the CUDA kernels; the operator semantics it assumes
are the ones the kernel sources state:

- `swiglu`: input `[up, gate]`, output `up * silu(gate)` (csrc/src/kernels/swiglu.cu).
- `rope`: rotate dimension pairs `(i, i + D/2)`, the transformers `rotate_half`
  layout (csrc/src/kernels/rope.cu), with theta from config.json as the native
  `PretrainedConfig` loader reads it.
- `fused_residual_rmsnorm(residual, x, w)`: `r = residual + x`, `y = rmsnorm(r) * w`.
- `flash_attention`: causal grouped-query attention with scale `1/sqrt(D)`.

The GPU half of the check (the native forward against transformers in bf16) is
`test_qwen2_onboarding_gpu.py`.
"""

from __future__ import annotations

import json
import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import surogate.dsl.models  # noqa: E402,F401 - registers the declarations
from surogate.dsl.py_compiler import compile_model_for_hf, get_model_spec, list_registered_models  # noqa: E402

#: config.json of Qwen/Qwen2.5-Math-7B (the base of the owner's THOR run), as published.
QWEN25_MATH_7B = {
    "architectures": ["Qwen2ForCausalLM"],
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "eos_token_id": 151643,
    "hidden_act": "silu",
    "hidden_size": 3584,
    "initializer_range": 0.02,
    "intermediate_size": 18944,
    "max_position_embeddings": 4096,
    "max_window_layers": 28,
    "model_type": "qwen2",
    "num_attention_heads": 28,
    "num_hidden_layers": 28,
    "num_key_value_heads": 4,
    "rms_norm_eps": 1e-06,
    "rope_theta": 10000,
    "sliding_window": 4096,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.44.0",
    "use_cache": True,
    "use_mrope": False,
    "use_sliding_window": False,
    "vocab_size": 152064,
}


def _compile(config: dict) -> dict:
    result = json.loads(compile_model_for_hf("Qwen2ForCausalLM", config))
    assert result["success"], result.get("errors")
    return result["modules"][0]


def _ops(ir: dict) -> list[dict]:
    return ir["forward"]["operations"]


def test_registered_under_architecture_and_model_type():
    names = [n for n in list_registered_models() if (s := get_model_spec(n)).hf_config
             and s.hf_config.architecture == "Qwen2ForCausalLM"]
    assert names == ["Qwen2Model"]
    assert get_model_spec("Qwen2Model").hf_config.model_type == "qwen2"


def test_math_7b_config_maps_to_bias_without_qk_norm():
    ir = _compile(QWEN25_MATH_7B)
    cfg = ir["config"]
    assert (cfg["d_model"], cfg["n_layers"], cfg["num_query_heads"], cfg["num_kv_heads"]) == (3584, 28, 28, 4)
    assert (cfg["d_ff"], cfg["vocab_size"], cfg["max_seq"]) == (18944, 152064, 4096)
    # No head_dim in the config: derived, 3584 / 28.
    assert cfg["head_size"] == 128 and cfg["D"] == 128 and cfg["rotary_dim"] == 128
    # The config has no attention_bias key; the bias is on anyway, and it is not a mapped key, so the
    # native mapping check (validate_config_mapping) never compares it with the C++ config's false.
    assert cfg["use_qkv_bias"] is True and cfg["use_qk_norm"] is False
    assert "use_qkv_bias" not in ir["hf_config"]["param_mapping"]
    assert ir["hf_config"]["architecture"] == "Qwen2ForCausalLM"
    kinds = [op["kernel_type"] for op in _ops(ir)]
    assert kinds.count("matmul_bias") == 28  # one q|k|v projection per layer, and nothing else
    assert "qkv_qk_norm_rope" not in kinds and kinds.count("rope") == 28
    params = {i for op in _ops(ir) for i in op["inputs"] if i.startswith("blocks[0].")}
    assert "blocks[0].qkv_bias" in params
    assert not {"blocks[0].out_bias", "blocks[0].q_norm_weight", "blocks[0].k_norm_weight"} & params
    mapping = ir["hf_mapping"]
    assert mapping["qkv_bias"]["sources"] == [
        f"model.layers.{{layer}}.self_attn.{p}_proj.bias" for p in ("q", "k", "v")]


def test_head_size_follows_the_config():
    small = dict(QWEN25_MATH_7B, hidden_size=896, num_attention_heads=14, num_key_value_heads=2,
                 intermediate_size=4864, num_hidden_layers=2, tie_word_embeddings=True)
    assert _compile(small)["config"]["head_size"] == 64  # Qwen2.5-0.5B geometry
    explicit = dict(small, head_dim=128)
    assert _compile(explicit)["config"]["head_size"] == 128


def test_windowed_layers_are_refused():
    windowed = dict(QWEN25_MATH_7B, use_sliding_window=True, max_window_layers=21)
    result = json.loads(compile_model_for_hf("Qwen2ForCausalLM", windowed))
    assert not result["success"]
    assert "use_sliding_window" in json.dumps(result["errors"])
    # Windowing switched on for no layer (max_window_layers == layers) is full attention.
    assert _compile(dict(QWEN25_MATH_7B, use_sliding_window=True))["config"]["use_qkv_bias"] is True


def test_no_serve_inventory():
    from surogate.serve.convert.common.declaration import model_class

    cls = model_class("Qwen2ForCausalLM")
    assert cls.__name__ == "Qwen2Model" and cls._serve_blocks_ == {} and cls._serve_objects_ == ()


def test_shared_grpo_routes_qwen2_to_the_training_server():
    shared_model = pytest.importorskip("surogate.grpo.shared_model")
    assert shared_model.shared_execution(QWEN25_MATH_7B) == "training"
    assert shared_model.shared_execution(dict(QWEN25_MATH_7B, architectures=["Qwen2ForCausalLM"]),
                                         targets=("q_proj", "v_proj")) == "training"


# ---------------------------------------------------------------------------
# fp64 parity of the compiled IR against transformers
# ---------------------------------------------------------------------------


def _hf_tensor(state: dict, entry, layer: int | None) -> torch.Tensor:
    def path(p: str) -> str:
        return p.format(layer=layer) if layer is not None else p

    if isinstance(entry, str):
        return state[path(entry)]
    assert entry["type"] == "fuse", entry
    return torch.cat([state[path(p)] for p in entry["sources"]], dim=int(entry.get("dim", 0)))


def _param(name: str, mapping: dict, state: dict) -> torch.Tensor:
    if name.startswith("blocks["):
        layer = int(name[len("blocks["):name.index("]")])
        return _hf_tensor(state, mapping[name.split(".", 1)[1]], layer)
    return _hf_tensor(state, mapping[name], None)


def _run_ir(ir: dict, state: dict, token_ids: torch.Tensor, theta: float) -> torch.Tensor:
    cfg = ir["config"]
    hq, hkv, d, c = cfg["num_query_heads"], cfg["num_kv_heads"], cfg["head_size"], cfg["d_model"]
    b, t = token_ids.shape
    mapping = ir["hf_mapping"]
    values: dict[str, torch.Tensor] = {"token_ids": token_ids}

    def get(name: str) -> torch.Tensor:
        if name not in values:
            values[name] = _param(name, mapping, state)
        return values[name]

    # transformers computes inv_freq, the angles and cos/sin in fp32 whatever the model dtype
    # (Qwen2RotaryEmbedding); do the same so the comparison measures the mapping, not that rounding.
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    angles = torch.arange(t, dtype=torch.float32)[:, None] * inv[None, :]
    cos, sin = angles.cos().double()[None, :, None, :], angles.sin().double()[None, :, None, :]
    logits = None
    for op in _ops(ir):
        kind, ins, outs, attrs = op["kernel_type"], op["inputs"], op["outputs"], op["attrs"]
        if kind == "embedding":
            values[outs[0]] = get(ins[1])[get(ins[0])]
        elif kind == "zeros":
            values[outs[0]] = torch.zeros(b, t, c, dtype=torch.float64)
        elif kind == "fused_residual_rmsnorm":
            r = get(ins[0]) + get(ins[1])
            rstd = torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + attrs["eps"])
            values[outs[0]], values[outs[1]], values[outs[2]] = r, r * rstd * get(ins[2]), rstd
        elif kind == "view":
            x = get(ins[0])
            shape = [b, t, -1] if len(attrs["shape"]) == 3 else [b * t, -1]
            if attrs["shape"][-1] == "D":
                shape = [b, t, -1, d]
            values[outs[0]] = x.reshape(shape)
        elif kind in ("matmul", "matmul_bias"):
            assert attrs["transpose"] == "NT" and not attrs["accumulate"]
            y = get(ins[0]) @ get(ins[1]).T
            values[outs[0]] = y + get(ins[2]) if kind == "matmul_bias" else y
        elif kind == "rope":
            x = get(ins[0]).clone()
            qk = x[:, :, : hq + hkv]
            x1, x2 = qk[..., : d // 2].clone(), qk[..., d // 2:].clone()
            qk[..., : d // 2] = x1 * cos - x2 * sin
            qk[..., d // 2:] = x2 * cos + x1 * sin
            values[outs[0]] = x
        elif kind == "flash_attention":
            assert attrs["causal"]
            x = get(ins[0])
            q = x[:, :, :hq].transpose(1, 2)
            k = x[:, :, hq:hq + hkv].transpose(1, 2).repeat_interleave(hq // hkv, dim=1)
            v = x[:, :, hq + hkv:].transpose(1, 2).repeat_interleave(hq // hkv, dim=1)
            scores = q @ k.transpose(-1, -2) / math.sqrt(d)
            scores = scores.masked_fill(torch.ones(t, t, dtype=torch.bool).triu(1), float("-inf"))
            values[outs[0]] = (scores.softmax(-1) @ v).transpose(1, 2)
        elif kind == "swiglu":
            x = get(ins[0])
            m = x.shape[-1] // 2
            values[outs[0]] = x[..., :m] * torch.nn.functional.silu(x[..., m:])
        elif kind == "fused_lm_head_loss":
            logits = (get(ins[0]) @ get(ins[1]).T).reshape(b, t, -1)
        else:
            raise AssertionError(f"operation {kind} not interpreted")
    assert logits is not None
    return logits


@pytest.mark.parametrize("tied", [False, True])
def test_ir_logits_match_transformers_fp64(tied, monkeypatch):
    from transformers.models.qwen2 import modeling_qwen2

    def rmsnorm_fp64(self, hidden_states):
        # transformers' Qwen2RMSNorm computes in fp32 whatever the dtype; keep the fp64 model in fp64.
        rstd = torch.rsqrt(hidden_states.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * (hidden_states * rstd)

    monkeypatch.setattr(modeling_qwen2.Qwen2RMSNorm, "forward", rmsnorm_fp64)
    torch.manual_seed(0)
    hf_cfg = transformers.Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        rope_theta=10000.0, rms_norm_eps=1e-6, tie_word_embeddings=tied,
    )
    hf_cfg.architectures = ["Qwen2ForCausalLM"]
    model = transformers.Qwen2ForCausalLM(hf_cfg).to(torch.float64).eval()
    with torch.no_grad():
        # Random init leaves the biases at zero and the norms at one, which would not test their mapping.
        for name, p in model.named_parameters():
            if name.endswith("bias") or name.endswith("norm.weight") or "layernorm" in name:
                p.copy_(torch.randn_like(p) * 0.5 + (1.0 if "norm" in name else 0.0))
    state = dict(model.state_dict())
    if tied:
        state.setdefault("lm_head.weight", state["model.embed_tokens.weight"])
    assert any(k.endswith("q_proj.bias") for k in state) and not any(k.endswith("o_proj.bias") for k in state)

    config = hf_cfg.to_dict()
    ir = _compile(config)
    token_ids = torch.randint(0, 128, (2, 9))
    with torch.no_grad():
        expected = model(input_ids=token_ids, use_cache=False).logits
    got = _run_ir(ir, state, token_ids, theta=10000.0)
    err = (got - expected).abs().max().item()
    assert err < 1e-10, err
    # The bias matters: dropping it moves the logits far beyond the fp64 bound.
    state_nobias = {k: (torch.zeros_like(v) if k.endswith("_proj.bias") else v) for k, v in state.items()}
    assert (_run_ir(ir, state_nobias, token_ids, theta=10000.0) - expected).abs().max().item() > 1e-3
