"""Rollout concurrency of native co-located GRPO from the free memory (ledger topic T94, python-rl R6).

``grpo_native_colocate`` serves rollouts with ``max_concurrency = infer.max_num_seqs or min(16, orch.batch_size)``
and a KV capacity of ``context * concurrency`` tokens, whatever the card has left after the trainer is built. On a
0.6B model the roadmap's analysis puts the rollout phase at 11.5 s with 16 lanes and 7.8 s with 64
(python-rl.md R6: an analytic estimate, not a measurement).

``SUROGATE_FORK_COLOCATE_CONCURRENCY=auto`` (read once, when the run starts; unset or any other value keeps upstream's
choice) sizes the lanes after ``GRPOTrainer()`` is built and before the server is created:

    lanes = (free - reserve - fp8_cache) // (context * kv_bytes_per_token + lane_bytes + graph_bytes)

clamped to ``[upstream_default, cap]``: auto never runs fewer lanes than upstream would, and never more than the
rollouts one step needs (``orch.batch_size``, at most ``orch.max_inflight_rollouts``) or
``SUROGATE_FORK_COLOCATE_MAX_SEQS`` (default 256). The KV capacity becomes ``context * lanes`` as upstream computes it.

- ``free`` is the smallest ``mem_free`` the trainer reports (``get_gpu_info``) at that point.
- ``kv_bytes_per_token`` is 2 (K and V) x layers x KV heads x head dim x 2 bytes (BF16), or x 1 byte when ledger
  T119 passes an e4m3 cache to the SharedServer (``SUROGATE_FORK_COLOCATE_KV_DTYPE``, read from
  ``settings['kv_cache_dtype']``, which native_colocate sets before this hook runs). It is computed only for configs
  whose every layer is full or sliding-window attention with ordinary KV heads; for linear-attention hybrids
  (``layer_types`` with other entries, Qwen3.5, Qwen3-Next), MLA (``kv_lora_rank``) and anything without the needed
  keys it is unknown, and auto keeps upstream's lanes. Sliding layers are charged the full context, which
  overestimates.
- ``lane_bytes`` = 8 x vocabulary + 1 MiB per lane: FP32 logits and probabilities of one row plus sampling state; an
  estimate of what the engine holds per lane besides KV, not read from the engine.
- ``graph_bytes`` (serve path only) is the SharedServer's ordinary CUDA-graph allowance, which the engine books in its
  device reservation beside the KV: the family's 12 MiB a lane (``ordinary_graph_allowance_per_lane_bytes`` in
  ``family/impl/runtime/residual_policy.h``; Qwen3, Llama and the other plain-KV targets do not declare more) for the
  first 128 lanes (``decode_batch_capacity``, ``kMaximumBatchColumns``), twice because the SharedServer is always armed
  for adapters (``enable_lora``) and so captures every ordinary family again as base rounds
  (``build_sequence_candidate`` in ``layouts_impl.h``). That is 24 MiB a lane up to 128 lanes, 3 GiB at 128; lanes
  past 128 cost no graph bytes. Left out, it took 3 of the 4 GiB reserve at 128 lanes and more. Under ledger T136
  (``SUROGATE_FORK_SERVE_GRAPH_LRU=K``) the engine books only min(K, 128) batch sizes, so only the first min(K, 128)
  lanes are charged; the value is checked here as the engine checks it (an integer in [1, 4096]).
- ``fp8_cache`` is the trainer's FP8 weight cache when it can still be allocated: recipe fp8-hybrid with LoRA and
  ``fp8_weight_cache`` not ``off`` (or ``SUROGATE_ENABLE_FP8_WEIGHT_CACHE`` set). The cache is decided at the
  trainer's first forward, inside a training phase, while the server sleeps and has released its KV; Auto then
  takes it when it fits and the T35 tiers fill the free memory with images up to all of it. Either way it can take
  up to 2 bytes per frozen element (forward image plus W^T, one FP8 byte each), and the next wake must map the KV
  again. So that amount is set aside here: 2 x the elements of every layer's attention and MLP projections. For a
  config whose projections are not plain dense ones (MoE experts, MLA, missing keys) the amount is unknown and auto
  keeps upstream's lanes. Deciding the cache before the server takes its KV would avoid the reservation; not done.
  Today the term is never taken: grpo_native_colocate's validate_configs refuses every recipe but bf16 before lanes
  are sized, so no FP8 learner reaches this function (``fp8_cache_applies``). When the floor wins (``fits`` at or
  below upstream's lanes) the reservation changes nothing either, although the reason still names it.
- ``reserve`` is ``SUROGATE_FORK_COLOCATE_RESERVE_MIB`` if set, else max(4 GiB, 12% of the card): the server's own
  workspaces and its startup prefill graphs, and what the trainer allocates lazily at its first training phase
  (optimizer state, saved-tensor buffers) after the server has taken its KV. It does not cover the graph allowance or
  the FP8 cache above, which are priced on their own. A guess; the 5090 check in fork/docs/performance.md measures it.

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
import re
from dataclasses import dataclass

GIB = 1 << 30
MIB = 1 << 20
ENV = "SUROGATE_FORK_COLOCATE_CONCURRENCY"
ENV_RESERVE = "SUROGATE_FORK_COLOCATE_RESERVE_MIB"
ENV_CAP = "SUROGATE_FORK_COLOCATE_MAX_SEQS"
ENV_GRAPH_LRU = "SUROGATE_FORK_SERVE_GRAPH_LRU"  # ledger T136, read by the engine (decode_graph_lru.h)
GRAPH_LRU_MAXIMUM = 4096  # kMaximum in fork/native/include/surogate_fork/decode_graph_lru.h
DEFAULT_CAP = 256
MIN_RESERVE = 4 * GIB
RESERVE_FRACTION = 0.12
PREFIX = "[colocate concurrency]"
ATTENTION_LAYERS = ("full_attention", "sliding_attention")
PAGE_ROWS = 128  # DecodePageRows in csrc/src/runtime/executor/paged_decode_cache.h
EXECUTIONS = ("serve", "training")
GRAPH_LANE_BYTES = 12 * (1 << 20)  # ordinary_graph_allowance_per_lane_bytes default, family/impl/runtime/residual_policy.h
GRAPH_FLAVORS = 2  # SharedServer sets enable_lora: base rounds capture every ordinary family twice
GRAPH_COLUMNS = 128  # kMaximumBatchColumns, csrc/src/serve/core/limits.h
FP8_RECIPES = ("fp8-hybrid", "fp8_hybrid")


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


def graph_lane_bytes(execution: str) -> int:
    """The SharedServer's ordinary graph allowance per lane (first 128 lanes); the training path has no SharedServer."""
    return GRAPH_LANE_BYTES * GRAPH_FLAVORS if execution == "serve" else 0


def graph_columns(value: str | None) -> int:
    """Lanes the engine books ordinary graphs for: the first GRAPH_COLUMNS, or min(K, GRAPH_COLUMNS) under ledger
    T136. A value the engine would refuse (anything but a decimal integer in [1, 4096]) is refused here, naming it."""
    if value is None:
        return GRAPH_COLUMNS
    if re.fullmatch(r"[0-9]{1,4}", value) is None or not 1 <= int(value) <= GRAPH_LRU_MAXIMUM:
        raise ValueError(f"{ENV_GRAPH_LRU}={value!r}: expected the number of batch sizes as an integer in "
                         f"[1, {GRAPH_LRU_MAXIMUM}]")
    return min(GRAPH_COLUMNS, int(value))


def frozen_projection_elements(text: dict) -> int | None:
    """Elements of the rank-2 projection weights of every layer (q, k, v, o, gate, up, down), or None when unknown."""
    if any(text.get(k) for k in ("num_experts", "num_local_experts", "n_routed_experts", "kv_lora_rank", "q_lora_rank")):
        return None
    layers = text.get("num_hidden_layers")
    hidden = text.get("hidden_size")
    heads = text.get("num_attention_heads")
    inter = text.get("intermediate_size")
    if not layers or not hidden or not heads or not inter:
        return None
    kv_heads = text.get("num_key_value_heads", heads)
    head_dim = text.get("head_dim") or hidden // heads
    q, kv = int(heads) * int(head_dim), int(kv_heads) * int(head_dim)
    hidden, inter = int(hidden), int(inter)
    return int(layers) * (hidden * q + 2 * hidden * kv + q * hidden + 3 * hidden * inter)


def fp8_cache_applies(train_config, env: dict) -> bool:
    """Whether the trainer may allocate its FP8 weight cache lazily (see the module docstring).

    Not reachable from grpo_native_colocate today: its validate_configs refuses every recipe but bf16 before the
    trainer is built, so this is False in every run that sizes lanes and the FP8 term stays 0. Kept for the day
    upstream lifts that restriction; the tests exercise it directly."""
    if train_config is None:
        return False
    recipe = str(getattr(train_config, "recipe", "") or "").lower()
    if recipe not in FP8_RECIPES or not getattr(train_config, "lora", False):
        return False
    if env.get("SUROGATE_ENABLE_FP8_WEIGHT_CACHE") is not None:
        return True
    return str(getattr(train_config, "fp8_weight_cache", "auto") or "auto").lower() != "off"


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


def lanes_that_fit(usable: int, lane: int, graph_lane: int, columns: int = GRAPH_COLUMNS) -> int:
    """Lanes in ``usable`` bytes when each costs ``lane``, and the first ``columns`` also ``graph_lane``."""
    if usable <= 0:
        return 0
    full = columns * (lane + graph_lane)
    if usable < full:
        return usable // (lane + graph_lane)
    return columns + (usable - full) // lane


def choose(*, free: int, total: int, context: int, per_token: int | None, vocab: int, floor: int, cap: int,
           reserve: int, pool: int | None = None, graph_lane: int = 0, fp8_cache: int | None = 0,
           columns: int = GRAPH_COLUMNS) -> Choice:
    """The lane count for the numbers given (see the module docstring); ``pool`` is the page pool budget or None.

    ``graph_lane`` is the server's graph allowance per lane (first ``columns`` lanes: 128, or K under ledger T136),
    ``fp8_cache`` the bytes the trainer's FP8 weight cache may still take (None: it may, but how much is unknown)."""
    if per_token is None:
        return Choice(floor, "KV bytes per token unknown for this architecture; upstream's lanes kept")
    if fp8_cache is None:
        return Choice(floor, "fp8-hybrid LoRA may allocate an FP8 weight cache while the server sleeps, and its size is "
                             "unknown for this architecture; upstream's lanes kept")
    lane = context * per_token + 8 * vocab + MIB
    usable = free - reserve - fp8_cache
    fit = lanes_that_fit(usable, lane, graph_lane, columns)
    pool_note = ""
    if pool is not None:
        pool_fit = page_pool_lanes(pool, context, per_token)
        fit = min(fit, pool_fit)
        pool_note = f", decode page pool {pool / GIB:.2f} GiB holds {pool_fit}"
    lanes = max(floor, min(cap, fit))
    graphs = graph_lane * min(lanes, columns)
    extra = f", FP8 weight cache {fp8_cache / GIB:.2f} GiB" if fp8_cache else ""
    why = (f"free {free / GIB:.2f} GiB of {total / GIB:.2f} GiB, reserve {reserve / GIB:.2f} GiB{extra}, "
           f"{lane / MIB:.1f} MiB per lane ({context} tokens x {per_token} B + logits)"
           f" + {graph_lane / MIB:.0f} MiB graphs for the first {columns}{pool_note}, fits {fit}, "
           f"bounds [{floor}, {cap}], graphs={graphs / GIB:.2f} GiB")
    return Choice(lanes, why)


def fp8_cache_reserve(text: dict, train_config, env: dict) -> int | None:
    """Bytes set aside for the trainer's FP8 weight cache: 0 when it cannot be allocated, None when unknown."""
    if not fp8_cache_applies(train_config, env):
        return 0
    elements = frozen_projection_elements(text)
    return None if elements is None else 2 * elements


def resize_concurrency(trainer, model_config: dict, settings: dict, infer_config, orch_config, explicit, logger,
                       env: dict | None = None, *, execution: str, train_config=None) -> Choice | None:
    """native_colocate hook, after GRPOTrainer() and before the server. None when the switch is off.

    ``execution`` is what ``shared_execution`` chose: "serve" or "training" (see the module docstring);
    ``train_config`` gives the recipe, LoRA and ``fp8_weight_cache`` that decide the FP8 cache reservation."""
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
        from surogate._fork.colocate_kv_dtype import kv_dtype_bytes

        per_token = kv_bytes_per_token(text, kv_dtype_bytes(settings) if execution == "serve" else 2)
        choice = choose(free=free, total=total, context=context, per_token=per_token,
                        vocab=int(text.get("vocab_size", 0)), floor=floor,
                        cap=max(floor, cap_lanes(orch_config.batch_size,
                                                 getattr(orch_config, "max_inflight_rollouts", None),
                                                 env.get(ENV_CAP))),
                        reserve=reserve_bytes(total, env.get(ENV_RESERVE)),
                        pool=page_pool_budget(settings, free) if execution == "training" else None,
                        graph_lane=graph_lane_bytes(execution),
                        columns=graph_columns(env.get(ENV_GRAPH_LRU)) if execution == "serve" else GRAPH_COLUMNS,
                        fp8_cache=fp8_cache_reserve(text, train_config, env))
        settings["max_concurrency"] = choice.lanes
        settings["kv_capacity"] = context * choice.lanes
        infer_config.max_num_seqs = choice.lanes
    logger.info(f"{PREFIX} {execution} path, {settings['max_concurrency']} lanes, KV {settings['kv_capacity']} tokens: {choice.reason}")
    return choice
