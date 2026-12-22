"""Qwen2 / Qwen2.5 dense causal LM (`Qwen2ForCausalLM`) for training and shared-model GRPO (ledger topic T74).

A Qwen2 layer is a Qwen3 layer without the per-head q/k RMSNorm and with a bias on
the q, k and v projections (transformers' `Qwen2Attention` builds q_proj, k_proj and
v_proj with `bias=True` and o_proj without one; the MLP has no biases). So the
declaration reuses `Qwen3Model` and `Qwen3Block` and only changes what the config
maps to:

- `use_qkv_bias` defaults to True and is not mapped from the config. Qwen2 configs
  carry no `attention_bias` key, and the bias is unconditional in transformers. Mapping
  it the way `Qwen3Model` does (`use_qkv_bias="attention_bias"`) would build a
  bias-free model, and the native config check (`DslModel::validate_config_mapping`)
  compares a mapped key against the C++ config, which reads a missing
  `attention_bias` as false.
- `use_qk_norm` is False.
- `head_size` is derived as `hidden_size // num_attention_heads` when the config has
  no `head_dim` (no Qwen2 or Qwen2.5 release states one; Qwen2.5-0.5B has 64-wide
  heads, so the Qwen3 default of 128 would be wrong there).
- `rope_theta`, `rms_norm_eps`, `tie_word_embeddings` and `rope_scaling` are read from
  config.json by the native `PretrainedConfig` loader, as for every dense declaration.
- Sliding-window attention is refused. A Qwen2 config always states `sliding_window`
  (4096 for Qwen2.5-Math-7B) together with `use_sliding_window: false`; the native
  runtime applies a window only to layers that `layer_types` marks as sliding, and a
  Qwen2 config has no `layer_types`, so no layer is windowed. A checkpoint with
  `use_sliding_window: true` and windowed layers (`max_window_layers` below the layer
  count) would need that schedule and is rejected rather than trained full-width.

Native serving (`surogate serve`) has no Qwen2 target. The declaration therefore
states no serve blocks, and the artifact converter refuses it ("declares no
_serve_blocks_") instead of deriving a Qwen3 inventory with q/k-norm objects that a
Qwen2 checkpoint does not have. GRPO rollouts for a Qwen2 policy run on the training
model (`shared_execution` returns "training" for every model type except qwen3 and
qwen3_5).
"""

from __future__ import annotations

from surogate.dsl import nn
from surogate.dsl.models.qwen3 import Qwen3Model


@nn.hf_config(
    architecture="Qwen2ForCausalLM",
    model_type="qwen2",
    d_model="hidden_size",
    n_layers="num_hidden_layers",
    num_query_heads="num_attention_heads",
    num_kv_heads="num_key_value_heads",
    d_ff="intermediate_size",
    vocab_size="vocab_size",
    max_seq="max_position_embeddings",
    head_size="head_dim",
    eps="rms_norm_eps",
    use_sliding_window="use_sliding_window",
    max_window_layers="max_window_layers",
)
class Qwen2Model(Qwen3Model):
    """Qwen2 model: Qwen3Block with a q/k/v projection bias and no q/k norm."""

    #: No serve target exists for Qwen2; see the module docstring.
    _serve_objects_ = ()
    _serve_blocks_ = {}

    def __init__(
        self,
        vocab_size: int = 151936,
        d_model: int = 896,
        n_layers: int = 24,
        num_query_heads: int = 14,
        num_kv_heads: int = 2,
        d_ff: int = 4864,
        max_seq: int = 32768,
        head_size: int = 0,
        eps: float = 1e-6,
        use_qkv_bias: bool = True,
        use_qk_norm: bool = False,
        use_sliding_window: bool = False,
        max_window_layers: int = 0,
    ):
        if use_sliding_window and 0 <= int(max_window_layers) < int(n_layers):
            raise ValueError(
                "Qwen2ForCausalLM with use_sliding_window: true and max_window_layers "
                f"{max_window_layers} < num_hidden_layers {n_layers} windows some layers; "
                "the Qwen2 declaration supports full attention only"
            )
        # Resolve the head width before the blocks are built: the serve contract and
        # the native config check read these attributes off the instance.
        head_size = int(head_size) if int(head_size) > 0 else int(d_model) // int(num_query_heads)
        super().__init__(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            num_query_heads=num_query_heads,
            num_kv_heads=num_kv_heads,
            d_ff=d_ff,
            max_seq=max_seq,
            head_size=head_size,
            eps=eps,
            use_qkv_bias=use_qkv_bias,
            use_qk_norm=use_qk_norm,
        )
        self.use_sliding_window = bool(use_sliding_window)
        self.max_window_layers = int(max_window_layers)
