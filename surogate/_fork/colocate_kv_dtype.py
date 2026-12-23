"""KV cache dtype of the co-located SharedServer (ledger topic T119, python-rl R17).

``grpo_native_colocate`` builds the native ``SharedServer`` without a KV dtype, so the engine's ``Auto`` applies:
BF16 for a pure-attention stack (Qwen3 dense), e4m3 where gated-delta layers carry the stack (Qwen3.5;
``resolve_kv_storage`` in ``family/impl/runtime/layouts_impl.h``). ``infer.kv_cache_dtype`` exists, but only the
split-GPU engine reads it (``grpo/inference/surogate_engine.py``); in colocate it is ignored. For Qwen3-8B at 2048
tokens of context a BF16 lane costs 2 x 36 layers x 8 KV heads x 128 x 2 B x 2048 = 288 MiB of KV, an e4m3 lane
half of that (the e4m3 planes carry no scales: one byte per element), so the same free memory holds twice the
lanes (T94 prices it).

``SUROGATE_FORK_COLOCATE_KV_DTYPE`` (read when the run starts):

- unset or empty: upstream; nothing is passed (``infer.kv_cache_dtype`` stays ignored, as upstream does, and a set
  value is reported once in the log).
- ``infer``: pass ``infer.kv_cache_dtype`` (which must then be set).
- ``auto``, ``bf16``, ``fp8`` or ``fp8_e4m3``: pass that value (``fp8`` is the same format as ``fp8_e4m3``, as on
  the serve command line). ``int8`` and ``fp8_e5m2`` are refused: the engine has no e5m2 cache, and the int8 cache
  is a per-group-64 format the colocate path has never run.

Only the ``serve`` execution path has a SharedServer; on the ``training`` path (the resident trainer answers
rollouts from its own BF16 decode pages) a set switch is an error. The value goes to ``settings['kv_cache_dtype']``,
which ``SharedServer`` (``binding/py_serve_shared.cpp``) maps to ``ServeOptions::kv_cache``.

Results: an e4m3 cache rounds every K and V to three mantissa bits (about 2 % noise per element; the engine's own
gate measured +1.5 % to +2.6 % perplexity on Qwen3-0.6B, ``KvCacheStorage::Auto`` in ``api/types.h``), so sampled
tokens and the sampler's logprobs differ from a BF16 cache, and GRPO's importance ratio sees it. A
training-quality switch: off by default; the mismatch is logged per step by ``grpo_mismatch`` (T120). ``auto`` and
``bf16`` on a Qwen3 dense model select what upstream already runs (same storage, same results).
"""

from __future__ import annotations

import os

ENV = "SUROGATE_FORK_COLOCATE_KV_DTYPE"
PREFIX = "[colocate kv dtype]"
NAMES = {"auto": "auto", "bf16": "bf16", "fp8": "fp8_e4m3", "fp8_e4m3": "fp8_e4m3"}
BYTES = {"bf16": 2, "fp8_e4m3": 1}


def normalize(value: str) -> str:
    key = str(value).strip().lower()
    if key not in NAMES:
        raise ValueError(f"{ENV}: KV dtype must be one of {sorted(NAMES)} for the co-located server, got {value!r}")
    return NAMES[key]


def requested(infer_config, env: dict | None = None) -> str | None:
    """The normalized dtype to pass, or None for upstream's behaviour."""
    env = os.environ if env is None else env
    text = (env.get(ENV) or "").strip()
    if not text:
        return None
    if text.lower() == "infer":
        configured = getattr(infer_config, "kv_cache_dtype", None)
        if not configured:
            raise ValueError(f"{ENV}=infer needs infer.kv_cache_dtype to be set")
        return normalize(configured)
    return normalize(text)


def apply_kv_dtype(settings: dict, infer_config, execution: str, logger, env: dict | None = None) -> str | None:
    """native_colocate hook, before the lanes are sized: put the dtype into the SharedServer settings."""
    value = requested(infer_config, env)
    if value is None:
        configured = getattr(infer_config, "kv_cache_dtype", None)
        if configured:
            logger.info(f"{PREFIX} infer.kv_cache_dtype={configured} is not used by the co-located server "
                        f"(upstream); {ENV}=infer passes it")
        return None
    if execution != "serve":
        raise ValueError(f"{ENV}={value}: the {execution} execution path has no SharedServer; its rollouts use the "
                         "trainer's BF16 decode pages")
    settings["kv_cache_dtype"] = value
    logger.info(f"{PREFIX} SharedServer KV cache dtype {value}")
    return value


def kv_dtype_bytes(settings: dict) -> int:
    """Bytes per K or V element for T94's pricing: 1 for e4m3, else 2 (BF16, and auto on the plain-KV models
    T94 prices; hybrids, where auto means e4m3, are not priced at all)."""
    return BYTES.get(settings.get("kv_cache_dtype") or "bf16", 2)
