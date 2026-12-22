"""Packing inside one gradient-accumulation window (``packing: window``).

Without packing every microbatch row is one document padded to the longest in
its batch, so a window of short documents runs many small forward and backward
passes. With ``packing: window`` the trainer still reads exactly the same
documents per optimizer step (``gradient_accumulation_steps`` batches of
``batch_size`` documents from ``BatchStream``, so the data stream, its resume
state and the supervised-token count are unchanged), then:

1. bins the window's documents with first-fit decreasing (longest first, ties
   in stream order) into bins of at most ``max_sequence_length`` tokens;
2. concatenates every ``batch_size`` consecutive bins into one microbatch row
   without padding, with ``position_ids`` restarting at 0 for each document and
   ``cu_seqlens`` marking the document boundaries for variable-length attention
   (``varlen_attention``), so no token attends across a document boundary;
3. sets the label of each document's first token to -100: under the trainer's
   causal shift that label would be predicted from the previous document's last
   token. Unpacked, a document's first token is never a target, so the set of
   (context, target) pairs, and with it the window's loss, is the same.

The objective is the sum of the token losses over the window divided by the
window's supervised-token count, as without packing; only the number of
microbatches, the attention kernel and the order of floating-point sums change.
A microbatch holds at most ``batch_size * max_sequence_length`` tokens, the
size of one unpacked microbatch.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class PackedMicrobatch:
    """One packed row: ``[1, tokens]`` tensors on the CPU plus the document boundaries."""

    input_ids: Tensor
    labels: Tensor
    position_ids: Tensor
    cu_seqlens: Tensor  # int32, [documents + 1], starts at 0 and ends at tokens
    max_seqlen: int
    documents: int


def documents_from_batches(batches: list[dict[str, Tensor]]) -> list[tuple[Tensor, Tensor]]:
    """Recover the documents (input_ids, labels), in stream order, from right-padded collated batches."""
    documents = []
    for batch in batches:
        lengths = batch["attention_mask"].sum(dim=1).tolist()
        for row, length in enumerate(lengths):
            documents.append((batch["input_ids"][row, :length], batch["labels"][row, :length]))
    return documents


def first_fit_decreasing(lengths: list[int], capacity: int) -> list[list[int]]:
    """Bins of document indices, longest document first; each bin holds at most ``capacity`` tokens."""
    if capacity < 1:
        raise ValueError("bin capacity must be positive")
    bins: list[list[int]] = []
    free: list[int] = []
    for index in sorted(range(len(lengths)), key=lambda i: (-lengths[i], i)):
        length = lengths[index]
        if length > capacity:
            raise ValueError(f"a document of {length} tokens exceeds the bin capacity {capacity}")
        for slot, room in enumerate(free):
            if room >= length:
                bins[slot].append(index)
                free[slot] -= length
                break
        else:
            bins.append([index])
            free.append(capacity - length)
    return bins


def pack_window(batches: list[dict[str, Tensor]], capacity: int, rows_per_microbatch: int) -> list[PackedMicrobatch]:
    """Pack one accumulation window's collated batches into microbatches (see the module docstring)."""
    if rows_per_microbatch < 1:
        raise ValueError("rows_per_microbatch must be positive")
    documents = documents_from_batches(batches)
    if not documents:
        raise ValueError("cannot pack an empty window")
    bins = first_fit_decreasing([len(ids) for ids, _ in documents], capacity)
    packed = []
    for start in range(0, len(bins), rows_per_microbatch):
        order = [index for group in bins[start : start + rows_per_microbatch] for index in group]
        ids = [documents[index][0] for index in order]
        labels = []
        for index in order:
            document_labels = documents[index][1].clone()
            document_labels[0] = -100  # predicted from the previous document under the causal shift
            labels.append(document_labels)
        lengths = torch.tensor([len(piece) for piece in ids], dtype=torch.int32)
        cu_seqlens = torch.zeros(len(ids) + 1, dtype=torch.int32)
        cu_seqlens[1:] = torch.cumsum(lengths, dim=0)
        positions = torch.cat([torch.arange(len(piece), dtype=torch.long) for piece in ids])
        packed.append(
            PackedMicrobatch(
                input_ids=torch.cat(ids).unsqueeze(0),
                labels=torch.cat(labels).unsqueeze(0),
                position_ids=positions.unsqueeze(0),
                cu_seqlens=cu_seqlens,
                max_seqlen=int(lengths.max()),
                documents=len(ids),
            )
        )
    return packed
