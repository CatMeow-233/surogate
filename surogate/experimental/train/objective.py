"""Causal cross-entropy with optional pre-projection selection for masked SFT."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def causal_loss_sum(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    *,
    selective_logits: bool,
) -> tuple[torch.Tensor, int]:
    """Return summed CE and the number of rows projected by the language model head.

    Decide which rows to keep on the CPU before transfer. HF applies the same
    positions to every sequence, so retain a column if *any* row needs it.
    The decoder always sees the complete prompt and original attention mask.
    """
    targets = batch["labels"][:, 1:]
    options = {}
    if selective_logits:
        positions = (targets != -100).any(dim=0).nonzero(as_tuple=True)[0]
        # For dense supervision, avoid a gather just to skip the final token.
        if positions.numel() < targets.shape[1]:
            targets = targets.index_select(1, positions)
            options["logits_to_keep"] = positions.to(device, non_blocking=True)

    inputs = batch["input_ids"].to(device, non_blocking=True)
    attention = batch["attention_mask"].to(device, non_blocking=True)
    labels = targets.reshape(-1).to(device, non_blocking=True)
    outputs = model(input_ids=inputs, attention_mask=attention, use_cache=False, **options)
    logits = outputs.logits
    projected_rows = logits.shape[0] * logits.shape[1]
    if not options:
        logits = logits[:, :-1, :]
    if logits.shape[:2] != targets.shape:
        raise ValueError("model returned incompatible causal logits; check logits_to_keep support")
    # Only the tensors saved by autograd survive this function, not the entire
    # model output or the additional FP32 cast.
    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels, ignore_index=-100, reduction="sum")
    return loss, projected_rows
