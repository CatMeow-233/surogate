"""Fused Triton kernels for stochastic-rounding updates (``optimizer_kernels: triton``).

``RankScaledAdamW`` with BF16 parameters and ``stochastic_rounding`` updates
each parameter in FP32 chunks of 2**20 elements with a dozen PyTorch
operations per chunk and a fresh ``torch.Generator`` per parameter and step.
This module replaces that path, on the same optimizer state, with:

- a vector/fallback parameter: one kernel (``_adamw_sr_kernel``): Adam moments,
  bias correction, decoupled decay and the stochastically rounded BF16 store;
- a projected matrix: three kernels.
  ``_sketch_right_kernel`` / ``_sketch_left_kernel`` read the BF16 gradient once
  and write split-K partial sketches ``G @ P`` or ``P^T @ G`` together with the
  sums the effective support needs (``sum |G|``, ``sum G^2``, ``nnz(G)``);
  ``_rank_adam_factor_kernel`` (one program per matrix) adds the partials,
  updates the sketch moments in place and writes the matrix's scale factor
  (``optim.RankScaledAdamW`` documents the formula) to a device buffer;
  ``_scaled_sr_kernel`` applies ``p <- SR(decay * p - lr * factor * G)``.

The arithmetic is the reference's, in FP32, with correctly rounded division
and square root; only the summation order of the sketch, the norms and the
support sums differs. The rounding noise comes from the counter-based stream
of ``counter_rounding`` instead of ``torch.Generator``: the kernels and that
module agree bit for bit (``tests/test_fused_optimizer.py``). No step reads a
device value on the host.

Every launch is counted in ``LAUNCHES`` (kernel name -> launches), so tests and
``fork/experimental/bench/optimizer_step.py`` can count kernels without a
profiler.

Block sizes and the split-K target are untuned starting points; their speed on
an RTX 5090 has not been measured.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
from collections import Counter
from typing import Any

import torch
from torch import Tensor

try:  # Triton ships with CUDA builds of PyTorch on Linux; CPU-only installs may lack it.
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - exercised only where Triton is absent
    triton = None
    tl = None

LAUNCHES: Counter[str] = Counter()
MAX_RANK = 32
_ROWS = 256  # elementwise kernels: 256 Philox calls x 4 lanes = 1,024 elements per program
_TARGET_SKETCH_PROGRAMS = 1024  # about six programs per RTX 5090 SM before split-K stops
_FACTOR_BLOCK = 1024
_STAT_BLOCK = 256


def available() -> bool:
    return triton is not None


def check_device(tensor: Tensor) -> None:
    """Raise unless Triton can launch on ``tensor``: CUDA, or CPU under ``TRITON_INTERPRET=1``."""
    if triton is None:
        raise RuntimeError("optimizer_kernels: triton requires the triton package (CUDA builds of PyTorch include it)")
    if tensor.device.type == "cuda":
        return
    if tensor.device.type == "cpu" and os.environ.get("TRITON_INTERPRET") == "1":
        return
    raise RuntimeError(
        "optimizer_kernels: triton runs on CUDA parameters; CPU parameters need TRITON_INTERPRET=1 (tests only)"
    )


def _device_guard(param: Tensor) -> contextlib.AbstractContextManager:
    """Make ``param``'s CUDA device current: Triton launches on the current device and its current stream."""
    return torch.cuda.device(param.device) if param.is_cuda else contextlib.nullcontext()


def _on_param_device(step):
    @functools.wraps(step)
    def guarded(param: Tensor, *args, **kwargs):
        with _device_guard(param):
            return step(param, *args, **kwargs)

    return guarded


if triton is not None:

    @triton.jit
    def _round_tile(x, blocks, lane, seed, step):
        """Stochastically round an FP32 tile of shape [rows, 4] (flat index ``blocks * 4 + lane``) to BF16."""
        step64 = step.to(tl.int64)
        c0 = (blocks & 0xFFFFFFFF).to(tl.uint32)
        c1 = (blocks >> 32).to(tl.uint32)
        zero = c0 * 0
        c2 = zero + (step64 & 0xFFFFFFFF).to(tl.uint32)
        c3 = zero + (step64 >> 32).to(tl.uint32)
        w0, w1, w2, w3 = tl.philox(seed, c0, c1, c2, c3)
        word = tl.where(lane == 0, w0, tl.where(lane == 1, w1, tl.where(lane == 2, w2, w3)))
        noise = word & 0xFFFF
        bits = x.to(tl.uint32, bitcast=True)
        magnitude = bits & 0x7FFFFFFF
        sign = bits & 0x80000000
        finite = magnitude < 0x7F800000
        saturated = tl.full(magnitude.shape, 0x7F7F0000, tl.uint32)
        magnitude = tl.where(finite & (magnitude > 0x7F7F0000), saturated, magnitude)
        rounded = (((sign | magnitude) + noise) >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        return tl.where(finite, rounded, x.to(tl.bfloat16))

    @triton.jit(do_not_specialize=["seed", "step"])
    def _adamw_sr_kernel(
        p_ptr,
        g_ptr,
        m_ptr,
        v_ptr,
        n,
        lr,
        decay,
        beta1,
        one_minus_beta1,
        beta2,
        one_minus_beta2,
        bias1,
        bias2,
        eps,
        seed,
        step,
        APPLY_DECAY: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        blocks = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS).to(tl.int64)
        lane = tl.arange(0, 4)
        offsets = blocks[:, None] * 4 + lane[None, :]
        mask = offsets < n
        gradient = tl.load(g_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        first = tl.load(m_ptr + offsets, mask=mask, other=0.0)
        second = tl.load(v_ptr + offsets, mask=mask, other=0.0)
        first = first * beta1 + one_minus_beta1 * gradient
        second = second * beta2 + one_minus_beta2 * (gradient * gradient)
        tl.store(m_ptr + offsets, first, mask=mask)
        tl.store(v_ptr + offsets, second, mask=mask)
        direction = tl.div_rn(tl.div_rn(first, bias1), tl.sqrt_rn(tl.div_rn(second, bias2)) + eps)
        value = tl.load(p_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        if APPLY_DECAY:
            value = value * decay
        value = value - lr * direction
        tl.store(p_ptr + offsets, _round_tile(value, blocks[:, None], lane[None, :], seed, step), mask=mask)

    @triton.jit(do_not_specialize=["seed", "step"])
    def _scaled_sr_kernel(
        p_ptr,
        g_ptr,
        factor_ptr,
        n,
        matrix_elements,
        lr,
        decay,
        seed,
        step,
        APPLY_DECAY: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        blocks = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS).to(tl.int64)
        lane = tl.arange(0, 4)
        offsets = blocks[:, None] * 4 + lane[None, :]
        mask = offsets < n
        factor = tl.load(factor_ptr + offsets // matrix_elements, mask=mask, other=0.0)
        direction = tl.load(g_ptr + offsets, mask=mask, other=0.0).to(tl.float32) * factor
        value = tl.load(p_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        if APPLY_DECAY:
            value = value * decay
        value = value - lr * direction
        tl.store(p_ptr + offsets, _round_tile(value, blocks[:, None], lane[None, :], seed, step), mask=mask)

    @triton.jit
    def _sketch_right_kernel(
        g_ptr,
        basis_ptr,
        partial_ptr,
        abs_ptr,
        sq_ptr,
        nnz_ptr,
        rows,
        columns,
        rank,
        columns_per_split,
        BM: tl.constexpr,
        BN: tl.constexpr,
        RP: tl.constexpr,
        STATS: tl.constexpr,
    ):
        # sketch[matrix, i, k] = sum_j G[matrix, i, j] * P[matrix, j, k]; this program: rows block x one column split.
        row_block = tl.program_id(0)
        split = tl.program_id(1)
        matrix = tl.program_id(2).to(tl.int64)
        row_blocks = tl.num_programs(0)
        splits = tl.num_programs(1)
        matrices = tl.num_programs(2)
        row_index = row_block.to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
        row_mask = row_index < rows
        k = tl.arange(0, RP)
        k_mask = k < rank
        g_base = g_ptr + matrix * rows * columns
        b_base = basis_ptr + matrix * columns * rank
        acc = tl.zeros((BM, RP), dtype=tl.float32)
        absolute = tl.zeros((BM,), dtype=tl.float32)
        squares = tl.zeros((BM,), dtype=tl.float32)
        nonzeros = tl.zeros((BM,), dtype=tl.int32)
        start = split * columns_per_split
        end = tl.minimum(start + columns_per_split, columns)
        for column in range(0, columns_per_split, BN):
            column_index = start + column + tl.arange(0, BN).to(tl.int64)
            column_mask = column_index < end
            block = tl.load(
                g_base + row_index[:, None] * columns + column_index[None, :],
                mask=row_mask[:, None] & column_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            basis = tl.load(
                b_base + column_index[:, None] * rank + k[None, :],
                mask=column_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc += tl.sum(block[:, :, None] * basis[None, :, :], axis=1)
            if STATS:
                absolute += tl.sum(tl.abs(block), axis=1)
                squares += tl.sum(block * block, axis=1)
                nonzeros += tl.sum((block != 0.0).to(tl.int32), axis=1)
        out = partial_ptr + (split * matrices + matrix) * rows * rank
        tl.store(out + row_index[:, None] * rank + k[None, :], acc, mask=row_mask[:, None] & k_mask[None, :])
        if STATS:
            slot = (matrix * splits + split) * row_blocks + row_block
            tl.store(abs_ptr + slot, tl.sum(absolute, axis=0))
            tl.store(sq_ptr + slot, tl.sum(squares, axis=0))
            tl.store(nnz_ptr + slot, tl.sum(nonzeros, axis=0))

    @triton.jit
    def _sketch_left_kernel(
        g_ptr,
        basis_ptr,
        partial_ptr,
        abs_ptr,
        sq_ptr,
        nnz_ptr,
        rows,
        columns,
        rank,
        rows_per_split,
        BM: tl.constexpr,
        BN: tl.constexpr,
        RP: tl.constexpr,
        STATS: tl.constexpr,
    ):
        # sketch[matrix, k, j] = sum_i P[matrix, i, k] * G[matrix, i, j]; this program: columns block x one row split.
        column_block = tl.program_id(0)
        split = tl.program_id(1)
        matrix = tl.program_id(2).to(tl.int64)
        column_blocks = tl.num_programs(0)
        splits = tl.num_programs(1)
        matrices = tl.num_programs(2)
        column_index = column_block.to(tl.int64) * BN + tl.arange(0, BN).to(tl.int64)
        column_mask = column_index < columns
        k = tl.arange(0, RP)
        k_mask = k < rank
        g_base = g_ptr + matrix * rows * columns
        b_base = basis_ptr + matrix * rows * rank
        acc = tl.zeros((RP, BN), dtype=tl.float32)
        absolute = tl.zeros((BN,), dtype=tl.float32)
        squares = tl.zeros((BN,), dtype=tl.float32)
        nonzeros = tl.zeros((BN,), dtype=tl.int32)
        start = split * rows_per_split
        end = tl.minimum(start + rows_per_split, rows)
        for row in range(0, rows_per_split, BM):
            row_index = start + row + tl.arange(0, BM).to(tl.int64)
            row_mask = row_index < end
            block = tl.load(
                g_base + row_index[:, None] * columns + column_index[None, :],
                mask=row_mask[:, None] & column_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            basis = tl.load(
                b_base + row_index[:, None] * rank + k[None, :],
                mask=row_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc += tl.sum(basis[:, :, None] * block[:, None, :], axis=0)
            if STATS:
                absolute += tl.sum(tl.abs(block), axis=0)
                squares += tl.sum(block * block, axis=0)
                nonzeros += tl.sum((block != 0.0).to(tl.int32), axis=0)
        out = partial_ptr + (split * matrices + matrix) * rank * columns
        tl.store(out + k[:, None] * columns + column_index[None, :], acc, mask=k_mask[:, None] & column_mask[None, :])
        if STATS:
            slot = (matrix * splits + split) * column_blocks + column_block
            tl.store(abs_ptr + slot, tl.sum(absolute, axis=0))
            tl.store(sq_ptr + slot, tl.sum(squares, axis=0))
            tl.store(nnz_ptr + slot, tl.sum(nonzeros, axis=0))

    @triton.jit
    def _rank_adam_factor_kernel(
        partial_ptr,
        m_ptr,
        v_ptr,
        abs_ptr,
        sq_ptr,
        nnz_ptr,
        factor_ptr,
        length,
        splits,
        stat_slots,
        beta1,
        one_minus_beta1,
        beta2,
        one_minus_beta2,
        bias1,
        bias2,
        eps,
        scale,
        BLOCK: tl.constexpr,
        STAT_BLOCK: tl.constexpr,
        RMS: tl.constexpr,
    ):
        matrix = tl.program_id(0).to(tl.int64)
        matrices = tl.num_programs(0)
        update_squares = tl.zeros((BLOCK,), dtype=tl.float32)
        sketch_squares = tl.zeros((BLOCK,), dtype=tl.float32)
        update_nonzeros = tl.zeros((BLOCK,), dtype=tl.int32)
        for offset in range(0, length, BLOCK):
            index = offset + tl.arange(0, BLOCK).to(tl.int64)
            mask = index < length
            sketch = tl.zeros((BLOCK,), dtype=tl.float32)
            for split in range(0, splits):
                sketch += tl.load(partial_ptr + (split * matrices + matrix) * length + index, mask=mask, other=0.0)
            first = tl.load(m_ptr + matrix * length + index, mask=mask, other=0.0)
            second = tl.load(v_ptr + matrix * length + index, mask=mask, other=0.0)
            first = first * beta1 + one_minus_beta1 * sketch
            second = second * beta2 + one_minus_beta2 * (sketch * sketch)
            tl.store(m_ptr + matrix * length + index, first, mask=mask)
            tl.store(v_ptr + matrix * length + index, second, mask=mask)
            update = tl.div_rn(tl.div_rn(first, bias1), tl.sqrt_rn(tl.div_rn(second, bias2)) + eps)
            update = tl.where(mask, update, 0.0)
            update_squares += update * update
            sketch_squares += sketch * sketch
            update_nonzeros += (update != 0.0).to(tl.int32)
        factor = tl.div_rn(tl.sqrt_rn(tl.sum(update_squares, axis=0)), tl.sqrt_rn(tl.sum(sketch_squares, axis=0)) + eps)
        factor = factor * scale
        if RMS:
            absolute = tl.zeros((STAT_BLOCK,), dtype=tl.float32)
            squares = tl.zeros((STAT_BLOCK,), dtype=tl.float32)
            nonzeros = tl.zeros((STAT_BLOCK,), dtype=tl.int64)
            for offset in range(0, stat_slots, STAT_BLOCK):
                index = offset + tl.arange(0, STAT_BLOCK).to(tl.int64)
                mask = index < stat_slots
                absolute += tl.load(abs_ptr + matrix * stat_slots + index, mask=mask, other=0.0)
                squares += tl.load(sq_ptr + matrix * stat_slots + index, mask=mask, other=0.0)
                nonzeros += tl.load(nnz_ptr + matrix * stat_slots + index, mask=mask, other=0).to(tl.int64)
            total_absolute = tl.sum(absolute, axis=0)
            count = tl.sum(nonzeros, axis=0).to(tl.float32)
            support = tl.div_rn(total_absolute * total_absolute, tl.sum(squares, axis=0)) * 1.5707963267948966
            # A nonzero gradient has a participation ratio of at least 1, so 0 means overflow.
            formed = (support == support) & (support < float("inf")) & (support > 0.0)
            support = tl.where(formed, tl.minimum(support, count), count)
            nonzero_updates = tl.maximum(tl.sum(update_nonzeros, axis=0), 1).to(tl.float32)
            factor = factor * tl.sqrt_rn(tl.div_rn(support, nonzero_updates))
        tl.store(factor_ptr + matrix, factor)


def _rounding_args(state: dict[str, Any]) -> tuple[int, int]:
    return int(state["seed"]), int(state["step"])


def _decay(group: dict[str, Any]) -> tuple[float, bool]:
    decay = 1 - group["lr"] * group["weight_decay"]
    # x * 1.0 == x exactly, so skipping the multiplication for zero decay is bitwise neutral.
    return decay, bool(group["weight_decay"])


def _bias(group: dict[str, Any], moment_step: int) -> dict[str, float]:
    beta1, beta2 = group["betas"]
    return {
        "beta1": beta1,
        "one_minus_beta1": 1 - beta1,
        "beta2": beta2,
        "one_minus_beta2": 1 - beta2,
        "bias1": 1 - beta1**moment_step,
        "bias2": 1 - beta2**moment_step,
        "eps": group["eps"],
    }


def _require_moments(*tensors: Tensor) -> None:
    for tensor in tensors:
        if tensor.dtype != torch.float32 or not tensor.is_contiguous():
            raise RuntimeError("fused optimizer kernels require contiguous FP32 optimizer moments")


@_on_param_device
def adamw_sr_step(param: Tensor, gradient: Tensor, state: dict[str, Any], group: dict[str, Any]) -> None:
    """Fused AdamW with stochastic BF16 rounding for one unprojected parameter (moment_step already advanced)."""
    first, second = state["exp_avg"], state["exp_avg_sq"]
    _require_moments(first, second)
    n = param.numel()
    if n == 0:
        return
    seed, step = _rounding_args(state)
    decay, apply_decay = _decay(group)
    grid = (triton.cdiv(n, _ROWS * 4),)
    _adamw_sr_kernel[grid](
        param,
        gradient,
        first,
        second,
        n,
        group["lr"],
        decay,
        seed=seed,
        step=step,
        APPLY_DECAY=apply_decay,
        ROWS=_ROWS,
        **_bias(group, state["moment_step"]),
    )
    LAUNCHES["adamw_sr"] += 1


def _sketch_geometry(side: str, rows: int, columns: int, matrices: int, rank: int) -> dict[str, int]:
    padded_rank = triton.next_power_of_2(rank)
    if side == "right":
        bm = 16
        bn = max(16, min(128, 4096 // (bm * padded_rank)))
        blocks = triton.cdiv(rows, bm)
        reduced, step = columns, bn
    else:
        bn = max(16, min(64, 4096 // (16 * padded_rank)))
        bm = max(16, min(32, 4096 // (bn * padded_rank)))
        blocks = triton.cdiv(columns, bn)
        reduced, step = rows, bm
    splits = max(1, min(triton.cdiv(_TARGET_SKETCH_PROGRAMS, blocks * matrices), triton.cdiv(reduced, step)))
    per_split = triton.cdiv(triton.cdiv(reduced, splits), step) * step
    splits = triton.cdiv(reduced, per_split)
    # The [BM, BN, RP] product lives in registers: past 4096 elements use 8 warps (sm_120 compile: rank 32
    # with 4 warps needed 255 registers and spilled).
    warps = 8 if bm * bn * padded_rank > 4096 else 4
    return {
        "BM": bm,
        "BN": bn,
        "RP": padded_rank,
        "blocks": blocks,
        "splits": splits,
        "per_split": per_split,
        "warps": warps,
    }


@_on_param_device
def projected_sr_step(param: Tensor, gradient: Tensor, state: dict[str, Any], group: dict[str, Any]) -> Tensor | None:
    """Fused rank-scaled update with stochastic BF16 rounding (projection refreshed, moment_step advanced).

    Returns the per-matrix scale factors (a device tensor; None for an empty parameter).
    """
    rank = group["rank"]
    if rank > MAX_RANK:
        raise ValueError(f"optimizer_kernels: triton supports projection ranks up to {MAX_RANK}")
    first, second, basis = state["exp_avg"], state["exp_avg_sq"], state["projector"]
    _require_moments(first, second, basis)
    rows, columns = param.shape[-2:]
    matrices = math.prod(param.shape[:-2])
    if param.numel() == 0:
        return None
    length = first.numel() // matrices
    side = state["projection_side"]
    geometry = _sketch_geometry(side, rows, columns, matrices, rank)
    rms = group["scale_rule"] == "rms"
    device = param.device
    partial = torch.empty((geometry["splits"], matrices, length), dtype=torch.float32, device=device)
    slots = geometry["splits"] * geometry["blocks"]
    if rms:
        absolute = torch.empty((matrices, slots), dtype=torch.float32, device=device)
        squares = torch.empty((matrices, slots), dtype=torch.float32, device=device)
        nonzeros = torch.empty((matrices, slots), dtype=torch.int32, device=device)
    else:
        absolute = squares = partial
        nonzeros = torch.empty((1,), dtype=torch.int32, device=device)
    kernel = _sketch_right_kernel if side == "right" else _sketch_left_kernel
    kernel[(geometry["blocks"], geometry["splits"], matrices)](
        gradient,
        basis,
        partial,
        absolute,
        squares,
        nonzeros,
        rows,
        columns,
        rank,
        geometry["per_split"],
        BM=geometry["BM"],
        BN=geometry["BN"],
        RP=geometry["RP"],
        STATS=rms,
        num_warps=geometry["warps"],
    )
    LAUNCHES[f"sketch_{side}"] += 1
    factor = torch.empty((matrices,), dtype=torch.float32, device=device)
    _rank_adam_factor_kernel[(matrices,)](
        partial,
        first,
        second,
        absolute,
        squares,
        nonzeros,
        factor,
        length,
        geometry["splits"],
        slots,
        scale=group["scale"],
        BLOCK=_FACTOR_BLOCK,
        STAT_BLOCK=_STAT_BLOCK,
        RMS=rms,
        **_bias(group, state["moment_step"]),
    )
    LAUNCHES["rank_adam_factor"] += 1
    seed, step = _rounding_args(state)
    decay, apply_decay = _decay(group)
    n = param.numel()
    _scaled_sr_kernel[(triton.cdiv(n, _ROWS * 4),)](
        param,
        gradient,
        factor,
        n,
        rows * columns,
        group["lr"],
        decay,
        seed=seed,
        step=step,
        APPLY_DECAY=apply_decay,
        ROWS=_ROWS,
    )
    LAUNCHES["scaled_sr"] += 1
    return factor
