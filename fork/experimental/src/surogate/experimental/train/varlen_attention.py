"""Variable-length causal attention for packed microbatches (``packing: window``).

Registers the transformers attention implementation ``surogate_varlen``. A
model built with it reads the document boundaries from the forward keyword
arguments ``cu_seq_lens_q`` / ``max_length_q`` (the names transformers uses for
its flash-attention kwargs; the decoder layers pass them through) and attends
only within each document:

- CUDA: ``torch.nn.attention.varlen.varlen_attn`` (PyTorch's FlashAttention
  varlen kernel) with a causal window. Grouped-query attention repeats the key
  and value heads first; whether the kernel accepts fewer key/value heads
  directly, which would save that copy, is to be measured on the card.
- CPU (tests and the CPU workflow check), and FP32 on CUDA, which the
  FlashAttention kernel does not take: one ``scaled_dot_product_attention``
  call per document with ``is_causal`` (on CUDA this reads the boundaries on
  the host once per layer).

The implementation has no attention-mask function registered, so transformers
builds no mask for it (``create_causal_mask`` returns None for implementations
outside its mask table) and does not inspect ``position_ids`` for packing on
the host. A mask, if one is passed anyway, is ignored: boundaries come only
from ``cu_seq_lens_q``.

Only plain causal attention within each document is implemented. Anything the
model would add on top changes the objective, so it is refused rather than
dropped: a sliding window narrower than a document, attention logit
softcapping, attention sinks, a position bias, non-causal attention and
attention dropout. ``check_model_config`` refuses such configurations when the
model is built; ``attention`` refuses the same arguments at every call, for
models whose configuration hides them. A sliding window at least as wide as the
longest document (``sliding_window >= max_sequence_length``) masks nothing and
is accepted. Final logit softcapping acts on each token's logits after the
decoder and is unaffected by packing.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

NAME = "surogate_varlen"
_registered = False


def _window_masks_nothing(sliding_window: object, longest_document: int) -> bool:
    """True when a transformers ``sliding_window`` leaves every pair of a document of this length visible.

    transformers keeps key ``k`` for query ``q`` when ``q - k < sliding_window``;
    within a document of ``n`` tokens ``q - k <= n - 1``.
    """
    if sliding_window is None:
        return True
    if isinstance(sliding_window, bool) or not isinstance(sliding_window, int):
        return False
    return longest_document <= sliding_window


def check_model_config(model_config: object, max_sequence_length: int) -> None:
    """Refuse model configurations whose attention ``packing: window`` would silently change.

    ``model_config`` is a transformers ``PretrainedConfig`` (its ``text_config``
    is checked as well); documents are at most ``max_sequence_length`` tokens.
    """
    configs = [model_config]
    text_config = getattr(model_config, "text_config", None)
    if text_config is not None and text_config is not model_config:
        configs.append(text_config)
    for config in configs:
        softcap = getattr(config, "attn_logit_softcapping", None)
        if softcap is not None:
            raise ValueError(f"packing: window does not implement attention logit softcapping ({softcap})")
        dropout = getattr(config, "attention_dropout", 0.0) or 0.0
        if dropout:
            raise ValueError(f"packing: window does not support attention dropout ({dropout})")
        layer_types = getattr(config, "layer_types", None)
        if layer_types is not None:
            other = sorted(set(layer_types) - {"full_attention", "sliding_attention"})
            if other:
                raise ValueError(f"packing: window implements full and sliding attention only, not {', '.join(other)}")
            sliding = "sliding_attention" in layer_types
        else:
            sliding = getattr(config, "use_sliding_window", True) is not False
        window = getattr(config, "sliding_window", None)
        if sliding and not _window_masks_nothing(window, max_sequence_length):
            raise ValueError(
                f"packing: window does not implement sliding-window attention (sliding_window {window} is narrower "
                f"than max_sequence_length {max_sequence_length}); use packing: none"
            )


def _check_arguments(module: torch.nn.Module, dropout: float, longest_document: int, kwargs: dict) -> None:
    if dropout:
        raise ValueError(f"attention implementation {NAME} does not support attention dropout")
    if not _window_masks_nothing(kwargs.get("sliding_window"), longest_document):
        raise ValueError(
            f"attention implementation {NAME} does not implement sliding_window {kwargs['sliding_window']!r}"
            f" for documents of {longest_document} tokens"
        )
    for name in ("softcap", "s_aux", "position_bias"):
        if kwargs.get(name) is not None:
            raise ValueError(f"attention implementation {NAME} does not implement {name}")
    if kwargs.get("is_causal") is False or getattr(module, "is_causal", True) is False:
        raise ValueError(f"attention implementation {NAME} is causal only")
    if kwargs.get("output_attentions"):
        raise ValueError(f"attention implementation {NAME} does not return attention weights")


def _repeat_heads(states: Tensor, groups: int) -> Tensor:
    return states if groups == 1 else states.repeat_interleave(groups, dim=1)


def attention(
    module: torch.nn.Module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    **kwargs,
) -> tuple[Tensor, None]:
    """``[1, heads, tokens, dim]`` query/key/value -> ``[1, tokens, heads, dim]`` output, as transformers expects."""
    cu_seqlens = kwargs.get("cu_seq_lens_q")
    max_length = kwargs.get("max_length_q")
    if cu_seqlens is None or max_length is None:
        raise ValueError(f"attention implementation {NAME} needs cu_seq_lens_q and max_length_q (packing: window)")
    _check_arguments(module, dropout, int(max_length), kwargs)
    if query.shape[0] != 1:
        raise ValueError(f"attention implementation {NAME} takes one packed row per microbatch")
    groups = query.shape[1] // key.shape[1]
    key, value = _repeat_heads(key, groups), _repeat_heads(value, groups)
    if query.is_cuda and query.dtype in (torch.float16, torch.bfloat16):
        from torch.nn.attention.varlen import varlen_attn

        q, k, v = (states[0].transpose(0, 1) for states in (query, key, value))  # [tokens, heads, dim]
        output = varlen_attn(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            cu_seqlens,
            cu_seqlens,
            max_length,
            max_length,
            scale=scaling,
            window_size=(-1, 0),
        )
        return output.unsqueeze(0), None
    bounds = cu_seqlens.tolist()
    pieces = [
        F.scaled_dot_product_attention(
            query[:, :, start:end], key[:, :, start:end], value[:, :, start:end], is_causal=True, scale=scaling
        )
        for start, end in zip(bounds[:-1], bounds[1:], strict=True)
    ]
    return torch.cat(pieces, dim=2).transpose(1, 2).contiguous(), None


def register() -> str:
    """Register ``surogate_varlen`` with transformers (idempotent) and return its name."""
    global _registered
    if not _registered:
        from transformers import AttentionInterface

        AttentionInterface.register(NAME, attention)
        _registered = True
    return NAME
