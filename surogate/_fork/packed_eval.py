"""Packed evaluation for native SFT (ledger topic T50).

``SurogateTrainerWrapper.run_evaluation`` evaluates up to ``max_steps`` eval
batches. The eval split is always written padded, one example per
``sequence_len`` window (``surogate/train/tokenize.py``), so with short examples
most of every window is padding the forward pass still computes. Its loss is the
mean of the per-batch token means.

``SUROGATE_FORK_EVAL_PACKING`` (read at every evaluation) selects:

``off`` (default)
    Upstream's loop, unchanged.
``padded``
    The same batches, evaluated padded as upstream does, but the reported loss
    is token-weighted: the sum of every supervised token's loss over the number
    of supervised tokens, ``sum_i loss_i * n_i / sum_i n_i`` with ``loss_i`` the
    token mean ``validate`` returns for micro-step ``i`` and ``n_i`` its count of
    targets other than -100 in the rows ``validate`` reads (``engine_rows``).
    This is the reference for ``packed``.
``packed``
    The same rows (the rows of the same ``max_steps`` loader batches, read from
    the start of the eval split as upstream does), laid out with
    ``surogate.train.row_packing.RowPacker``: each row is cut after its last
    supervised position, rows are placed into as few windows as they fit, and
    each row starts its own document (its position ids restart at 0, which is
    the engine's document boundary for attention and for linear-attention
    layers). The loss is token-weighted as in ``padded`` and covers exactly the
    same supervised tokens; it differs from ``padded`` only by the arithmetic of
    other GEMM and attention shapes. ``batches`` (the third value, which the
    caller turns into ``eval_tokens``) is the number of packed micro-steps, so
    ``eval_tokens`` counts the windows actually computed.

``validate`` does not always read every row of the host batch: with
``ep_size`` > 1 the ranks of one expert-parallel group copy the same row block
(``host_batch_row_for_local_rank`` in ``csrc/src/binding/py_train.cpp``), so of
the ``gpus`` blocks only the first ``gpus / ep_size`` are evaluated, in this
module as in upstream's loop. ``execute_eval`` divides the CE sum by the
supervised count all-reduced over the ranks; the duplicated blocks appear the
same number of times (``ep_size``) in the sum and in the count, so ``loss_i`` is the token
mean over the blocks read, and ``n_i`` counts exactly those rows.

``padded`` and ``packed`` report a different statistic from ``off`` whenever
the batches hold different numbers of supervised tokens, which is why the switch
is off by default.

``packed`` falls back to ``padded`` for one evaluation, with a warning, when the
rows cannot be packed as isolated documents: more than one GPU (packing is
implemented for one GPU only), ``ep_size`` > 1, no explicit position ids (MRoPE
models), runtime ``doc_masking`` off, a token mixer that is not verified to
restart at a document boundary (``document_isolation_problem``), or a row whose first position id is
not 0 (an eval shard written as a continuous stream).

Every ``validate`` call is eager. After a full-step CUDA graph was captured
with documents, an eager call with more documents than the captured cap runs
exact geometry (ledger T18), so a packed micro-step is never truncated; one with
at most that many documents runs the captured cap-and-pad geometry, which is
correct and may be slower.
"""

from __future__ import annotations

import os
import time

import numpy as np

ENV = "SUROGATE_FORK_EVAL_PACKING"
MODES = ("off", "padded", "packed")


def eval_packing_mode() -> str:
    value = os.environ.get(ENV, "off").strip() or "off"
    if value not in MODES:
        raise ValueError(f"{ENV} must be one of {', '.join(MODES)}, not {value!r}")
    return value


def packing_problem(wrapper, pos_ids) -> str | None:
    """Why this run's eval rows cannot be packed as isolated documents, or None."""
    from surogate.train.row_packing import document_isolation_problem

    config = wrapper.config
    if int(getattr(config, "gpus", 1) or 1) != 1:
        return "packed evaluation is implemented for one GPU"
    if int(getattr(config, "ep_size", 1) or 1) != 1:
        return "packed evaluation does not support ep_size > 1"
    if pos_ids is None or getattr(pos_ids, "ndim", 0) != 2:
        return "the model takes no explicit [rows, T] position ids (MRoPE)"
    runtime = getattr(config, "runtime_config", None)
    if runtime is not None and not getattr(runtime, "doc_masking", True):
        return "doc_masking is off, so packed rows would attend to each other"
    return document_isolation_problem(getattr(runtime, "dsl_ir_json", None) if runtime is not None else None)


def rows_problem(batches) -> str | None:
    """Why the loaded rows are not separate examples starting at position 0, or None."""
    from surogate.train.row_packing import effective_length

    for _, targets, positions in batches:
        for row in range(targets.shape[0]):
            if effective_length(targets[row]) and positions[row, 0] != 0:
                return "an eval row does not start at position 0 (a continuous-stream eval shard)"
    return None


def useful_tokens(batches, rows_read: int | None = None) -> int:
    """Positions up to each row's last supervised one, in the rows ``validate`` reads: the only ones that can
    influence an eval loss."""
    from surogate.train.row_packing import effective_length

    return sum(
        effective_length(targets[row]) for _, targets, _ in batches for row in range(targets[:rows_read].shape[0])
    )


def pack_batches(batches, seq_len: int, slots: int, pad_token_id: int):
    """Lay out the rows of ``batches`` as packed micro-steps of ``slots`` windows; return (micro-steps, stats)."""
    from surogate.train.row_packing import RowPacker

    packer = RowPacker(seq_len, slots, pad_token_id=pad_token_id)
    for inputs, targets, positions in batches:
        packer.add_batch(inputs, targets, positions)
    packed = packer.build()
    steps = list(zip(packed.inputs, packed.targets, packed.positions, strict=True))
    return steps, {"rows": packed.rows, "packed_rows": packed.packed_rows, "real_tokens": packed.real_tokens}


def engine_rows(config, rows: int) -> int:
    """How many leading rows of a host batch of ``rows`` rows ``validate`` evaluates.

    ``MultiGPUPyTrainer::validate`` gives local rank ``i`` the row block
    ``host_batch_row_for_local_rank(i, ep_size)``: ``i`` without expert parallelism, ``i // ep_size``
    with it. The blocks read are therefore the first ``gpus // ep_size`` of the ``gpus`` blocks.
    """
    gpus = int(getattr(config, "gpus", 1) or 1)
    ep_size = int(getattr(config, "ep_size", 1) or 1)
    if gpus <= 1 or ep_size <= 1:
        return rows
    if rows % gpus or gpus % ep_size:
        raise ValueError(f"an eval batch of {rows} rows does not split into {gpus} GPUs with ep_size {ep_size}")
    return (gpus // ep_size) * (rows // gpus)


def weighted_loss(validate, micro_steps, rows_read: int | None = None) -> tuple[float, int]:
    """sum(loss_i * n_i) / sum(n_i) over the micro-steps, and sum(n_i).

    ``n_i`` counts the supervised targets in the first ``rows_read`` rows (all rows when None), the
    rows ``validate`` evaluates.
    """
    weighted, supervised = 0.0, 0
    for inputs, targets, positions in micro_steps:
        loss = validate(inputs, targets, positions) if positions is not None else validate(inputs, targets)
        count = int(np.count_nonzero(targets[:rows_read] != -100))
        weighted += float(loss) * count
        supervised += count
    return (weighted / supervised if supervised else 0.0), supervised


_warned: set[str] = set()


def run_evaluation(wrapper, in_tokens, out_tokens, pos_ids, max_steps: int):
    """The fork's evaluation, or None when ``SUROGATE_FORK_EVAL_PACKING`` is ``off``.

    Returns ``(loss, elapsed_ms, micro_steps)`` as ``run_evaluation`` does.
    """
    mode = eval_packing_mode()
    if mode == "off":
        return None
    from surogate.utils.logger import get_logger

    logger = get_logger()
    if max_steps == 0:
        return 0.0, 0, 0
    start = time.time()
    loader = wrapper.eval_loader
    loader.set_state(loader.seed, 0, 0, 0)
    batches = []
    while loader.has_next() and (max_steps < 0 or len(batches) < max_steps):
        if pos_ids is not None:
            loader.load_batch(in_tokens, out_tokens, pos_ids)
        else:
            loader.load_batch(in_tokens, out_tokens)
        batches.append((in_tokens.copy(), out_tokens.copy(), None if pos_ids is None else pos_ids.copy()))
    if not batches:
        logger.warning("Insufficient validation data")
        return 0.0, 0, 0
    used = mode
    stats = {"rows": sum(batch[1].shape[0] for batch in batches)}
    if mode == "packed":
        problem = packing_problem(wrapper, pos_ids) or rows_problem(batches)
        if problem is None:
            pad = wrapper.config.tokenizer.pad_token_id
            micro_steps, stats = pack_batches(
                batches, in_tokens.shape[1], in_tokens.shape[0], 0 if pad is None else int(pad)
            )
        else:
            used = "padded"
            if problem not in _warned:
                _warned.add(problem)
                logger.warning(f"{ENV}=packed: evaluating padded instead: {problem}")
            micro_steps = batches
    else:
        micro_steps = batches
    rows_read = engine_rows(wrapper.config, in_tokens.shape[0])
    if "real_tokens" not in stats:
        stats["real_tokens"] = useful_tokens(batches, rows_read)
    loss, supervised = weighted_loss(wrapper.trainer.validate, micro_steps, rows_read)
    elapsed_ms = int((time.time() - start) * 1000)
    computed = len(micro_steps) * in_tokens.shape[0] * in_tokens.shape[1]
    logger.info(
        f"eval ({ENV}={mode}, ran {used}): {len(batches)} loader batches, {stats['rows']} rows, "
        f"{len(micro_steps)} micro-steps of {in_tokens.shape[0]}x{in_tokens.shape[1]}, "
        f"{stats['real_tokens']} of {computed} computed positions can reach a loss "
        f"({100.0 * stats['real_tokens'] / computed:.1f}%), {supervised} supervised tokens, "
        f"token-weighted loss {loss:.6f}, {elapsed_ms} ms"
    )
    return loss, elapsed_ms, len(micro_steps)
