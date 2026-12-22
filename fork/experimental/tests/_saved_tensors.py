"""Measure the memory autograd keeps for the backward pass, on CPU.

``SavedTensorMeter`` installs ``torch.autograd.graph.saved_tensors_hooks``
around a forward pass and records every tensor autograd saves. It counts each
underlying storage once, at its full size (a saved view keeps its whole storage
alive), and leaves out the model's parameters, which exist whether or not
autograd saves them. ``bytes`` is therefore the activation memory a forward
pass leaves for its backward pass. Non-reentrant activation checkpointing
installs its own hooks inside each checkpointed region, so with checkpointing on
the meter sees only what is saved outside those regions.
"""

from __future__ import annotations

import torch


class SavedTensorMeter:
    def __init__(self, model: torch.nn.Module | None = None):
        self._excluded = set()
        if model is not None:
            self._excluded = {parameter.untyped_storage().data_ptr() for parameter in model.parameters()}
        self.storages: dict[int, int] = {}
        self.saved = 0
        self._hooks = None

    def _pack(self, tensor: torch.Tensor) -> torch.Tensor:
        self.saved += 1
        storage = tensor.untyped_storage()
        pointer = storage.data_ptr()
        if pointer not in self._excluded and storage.nbytes():
            self.storages[pointer] = storage.nbytes()
        return tensor

    @staticmethod
    def _unpack(tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    @property
    def bytes(self) -> int:
        return sum(self.storages.values())

    def __enter__(self) -> SavedTensorMeter:
        self._hooks = torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack)
        self._hooks.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        self._hooks.__exit__(*exc)
