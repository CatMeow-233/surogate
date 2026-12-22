"""Rollout concurrency of native co-located GRPO from the free memory (ledger topic T94, python-rl R6).

``grpo_native_colocate`` serves rollouts with ``max_concurrency = infer.max_num_seqs or min(16, orch.batch_size)``
and a KV capacity of ``context * concurrency`` tokens, whatever the card has left after the trainer is built. On a
0.6B model the roadmap's analysis puts the rollout phase at 11.5 s with 16 lanes and 7.8 s with 64
(python-rl.md R6: an analytic estimate, not a measurement).

``SUROGATE_FORK_COLOCATE_CONCURRENCY=auto`` (read once, when the run starts; unset or any other value keeps upstream's
choice) sizes the lanes after ``GRPOTrainer()`` is built and before the server is created:

    lanes = (free - reserve) // (context * kv_bytes_per_token + lane_bytes)

clamped to ``[upstream_default, cap]``: auto never runs fewer lanes than upstream would, and never more than the
rollouts one step needs (``orch.batch_size``, at most ``orch.max_inflight_rollouts``) or
``SUROGATE_FORK_COLOCATE_MAX_SEQS`` (default 256). The KV capacity becomes ``context * lanes`` as upstream computes it.

- ``free`` is the smallest ``mem_free`` the trainer reports (``get_gpu_info``) at that point.
- ``kv_bytes_per_token`` is 2 (K and V) x layers x KV heads x head dim x 2 bytes (BF16; the co-located server is not
  given ``kv_cache_dtype``). It is computed only for configs whose every layer is full or sliding-window attention
  with ordinary KV heads; for linear-attention hybrids (``layer_types`` with other entries, Qwen3.5, Qwen3-Next), MLA
  (``kv_lora_rank``) and anything without the needed keys it is unknown, and auto keeps upstream's lanes. Sliding
  layers are charged the full context, which overestimates.
- ``lane_bytes`` = 8 x vocabulary + 1 MiB per lane: FP32 logits and probabilities of one row plus sampling state; an
  estimate of what the engine holds per lane besides KV, not read from the engine.
- ``reserve`` is ``SUROGATE_FORK_COLOCATE_RESERVE_MIB`` if set, else max(4 GiB, 12% of the card): the server's own
  workspaces and graph pools, and what the trainer allocates lazily at its first training phase (optimizer state,
  saved-tensor buffers, caches) after the server has taken its KV. A guess; the 5090 check in
  fork/docs/performance.md measures both.

The two execution paths of ``shared_execution`` hold KV differently, so the hook is told which one runs:

- ``serve`` (the optimized server): the server allocates ``kv_capacity`` tokens itself; only the bound above applies.
- ``training`` (the resident training model answers rollouts): KV lives in the trainer's decode page pool, whose
  budget is ``infer.decode_cache_bytes``, or a quarter of the free memory when that is 0
  (``MultiGPUPyTrainer::set_decode_cache_budget``). A session that cannot get a page fails with
  ``DecodeCapacityError`` and its rollout is lost, so the lanes are also bounded by
  ``budget // (context rounded up to whole 128-row pages x kv_bytes_per_token)``. Still never below upstream's lanes.

An explicit ``infer.max_num_seqs`` always wins: auto then changes nothing and says so. Every decision is printed
(``[colocate concurrency] ...``).

Results: more lanes change which rollouts run together and in what order, so sampled tokens, rewards and the training
batches differ from a 16-lane run (not bit-identical; the same distribution of the sampled policy). Hence off by
default. Not done here: the second half of R6, stopping surplus issue at the end of a batch.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

GIB = 1 << 30
MIB = 1 << 20
ENV = "SUROGATE_FORK_COLOCATE_CONCURRENCY"
ENV_RESERVE = "SUROGATE_FORK_COLOCATE_RESERVE_MIB"
ENV_CAP = "SUROGATE_FORK_COLOCATE_MAX_SEQS"
DEFAULT_CAP = 256
MIN_RESERVE = 4 * GIB
RESERVE_FRACTION = 0.12
PREFIX = "[colocate concurrency]"
ATTENTION_LAYERS = ("full_attention", "sliding_attention")
PAGE_ROWS = 128  # DecodePageRows in csrc/src/runtime/executor/paged_decode_cache.h
EXECUTIONS = ("serve", "training")


def enabled(value: str | None = None) -> bool:
    if value is None:
        value = os.environ.get(ENV)
    return value is not None and value.strip().lower() == "auto"


def upstream_default(orch_batch_size) -> int:
    """Upstream's lane count when infer.max_num_seqs is unset (native_colocate.py)."""
    return min(16, orch_batch_size or 16)


def kv_bytes_per_token(text: dict, dtype_bytes: int = 2) -> int | None:
    """KV bytes one token costs across the layers, or None when the config is not plain multi-head KV attention."""
    if text.get("kv_lora_rank") or text.get("q_lora_rank"):
        return None  # MLA
    layers = text.get("num_hidden_layers")
    heads = text.get("num_attention_heads")
    kv_heads = text.get("num_key_value_heads", heads)
    head_dim = text.get("head_dim") or (text.get("hidden_size", 0) // heads if heads else 0)
    if not layers or not kv_heads or not head_dim:
        return None
    types = text.get("layer_types")
    if types is not None and (len(types) != layers or any(t not in ATTENTION_LAYERS for t in types)):
        return None  # linear-attention or other mixers: their per-lane state is not KV
    if any(key in text for key in ("linear_num_key_heads", "linear_conv_kernel_dim", "full_attention_interval")):
        return None
    return 2 * int(layers) * int(kv_heads) * int(head_dim) * dtype_bytes


def reserve_bytes(total: int, env: str | None = None) -> int:
    if env is not None and env.strip() != "":
        value = int(env)
        if value < 0:
            raise ValueError(f"{ENV_RESERVE} must be a non-negative number of MiB, got {env!r}")
        return value * MIB
    return max(MIN_RESERVE, int(total * RESERVE_FRACTION))


def cap_lanes(orch_batch_size, max_inflight, env: str | None = None) -> int:
    cap = DEFAULT_CAP
    if env is not None and env.strip() != "":
        cap = int(env)
        if cap < 1:
            raise ValueError(f"{ENV_CAP} must be at least 1, got {env!r}")
    for bound in (orch_batch_size, max_inflight):
        if bound:
            cap = min(cap, int(bound))
    return cap


def page_pool_budget(settings: dict, free: int) -> int:
    """The training path's decode page pool budget, as SharedModelServer sets it (0 means a quarter of free)."""
    configured = int(settings.get("decode_cache_bytes", 0) or 0)
    return configured if configured > 0 else max(1, free // 4)


def page_pool_lanes(budget: int, context: int, per_token: int) -> int:
    """Full-context sessions the page pool holds: pages are allocated in whole 128-row pages."""
    rows = -(-int(context) // PAGE_ROWS) * PAGE_ROWS
    return budget // (rows * per_token)


@dataclass(frozen=True)
class Choice:
    lanes: int
    reason: str


def choose(*, free: int, total: int, context: int, per_token: int | None, vocab: int, floor: int, cap: int,
           reserve: int, pool: int | None = None) -> Choice:
    """The lane count for the numbers given (see the module docstring); ``pool`` is the page pool budget or None."""
    if per_token is None:
        return Choice(floor, "KV bytes per token unknown for this architecture; upstream's lanes kept")
    lane = context * per_token + 8 * vocab + MIB
    usable = free - reserve
    fit = max(0, usable) // lane
    pool_note = ""
    if pool is not None:
        pool_fit = page_pool_lanes(pool, context, per_token)
        fit = min(fit, pool_fit)
        pool_note = f", decode page pool {pool / GIB:.2f} GiB holds {pool_fit}"
    lanes = max(floor, min(cap, fit))
    why = (f"free {free / GIB:.2f} GiB of {total / GIB:.2f} GiB, reserve {reserve / GIB:.2f} GiB, "
           f"{lane / MIB:.1f} MiB per lane ({context} tokens x {per_token} B + logits){pool_note}, fits {fit}, "
           f"bounds [{floor}, {cap}]")
    return Choice(lanes, why)


def resize_concurrency(trainer, model_config: dict, settings: dict, infer_config, orch_config, explicit, logger,
                       env: dict | None = None, *, execution: str) -> Choice | None:
    """native_colocate hook, after GRPOTrainer() and before the server. None when the switch is off.

    ``execution`` is what ``shared_execution`` chose: "serve" or "training" (see the module docstring)."""
    env = os.environ if env is None else env
    if not enabled(env.get(ENV)):
        return None
    if execution not in EXECUTIONS:
        raise ValueError(f"unknown shared execution {execution!r}; expected one of {EXECUTIONS}")
    floor = settings["max_concurrency"]
    if explicit:
        choice = Choice(floor, f"infer.max_num_seqs={explicit} is set and wins")
    else:
        infos = trainer.get_gpu_info()
        free = min(int(i.mem_free) for i in infos)
        total = max(int(i.mem_total) for i in infos)
        text = model_config.get("text_config", model_config)
        context = int(settings["max_context"])
        choice = choose(free=free, total=total, context=context, per_token=kv_bytes_per_token(text),
                        vocab=int(text.get("vocab_size", 0)), floor=floor,
                        cap=max(floor, cap_lanes(orch_config.batch_size,
                                                 getattr(orch_config, "max_inflight_rollouts", None),
                                                 env.get(ENV_CAP))),
                        reserve=reserve_bytes(total, env.get(ENV_RESERVE)),
                        pool=page_pool_budget(settings, free) if execution == "training" else None)
        settings["max_concurrency"] = choice.lanes
        settings["kv_capacity"] = context * choice.lanes
        infer_config.max_num_seqs = choice.lanes
    logger.info(f"{PREFIX} {execution} path, {settings['max_concurrency']} lanes, KV {settings['kv_capacity']} tokens: {choice.reason}")
    return choice
