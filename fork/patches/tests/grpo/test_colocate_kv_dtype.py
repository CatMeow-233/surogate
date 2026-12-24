"""Ledger topic T119 (KV dtype of the co-located SharedServer, python-rl R17), without CUDA.

surogate/_fork/colocate_kv_dtype.py turns the switch into ``settings['kv_cache_dtype']``; the SharedServer binding
maps it to ``ServeOptions::kv_cache``; T94's lane sizing prices an e4m3 lane at half the KV bytes. The tests check
the values and refusals, that the names the Python side produces are exactly the ones the binding accepts and that
they mean the engine's storages, the doubled lanes for Qwen3-8B, and the hook. Whether e4m3 KV keeps GRPO's
mismatch acceptable is a GPU question: fork/docs/performance.md.
"""

import logging
import re
from types import SimpleNamespace

import pytest

from surogate._fork import colocate_concurrency as cc
from surogate._fork import colocate_kv_dtype as kd

REPO = kd.__file__.rsplit("/surogate/", 1)[0]
GIB, MIB = 1 << 30, 1 << 20
QWEN3_8B = dict(model_type="qwen3", num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8, head_dim=128,
                hidden_size=4096, vocab_size=151936)
LOG = logging.getLogger("t119")


def read(path):
    with open(f"{REPO}/{path}", encoding="utf-8") as f:
        return f.read()


def test_values():
    infer = SimpleNamespace(kv_cache_dtype="fp8")
    assert kd.requested(infer, {}) is None
    assert kd.requested(infer, {kd.ENV: "infer"}) == "fp8_e4m3"
    assert kd.requested(infer, {kd.ENV: "FP8"}) == "fp8_e4m3"
    assert kd.requested(infer, {kd.ENV: "bf16"}) == "bf16"
    assert kd.requested(infer, {kd.ENV: "auto"}) == "auto"
    for bad in ("int8", "fp8_e5m2", "fp16"):
        with pytest.raises(ValueError):
            kd.requested(infer, {kd.ENV: bad})
    with pytest.raises(ValueError, match="infer.kv_cache_dtype"):
        kd.requested(SimpleNamespace(kv_cache_dtype=None), {kd.ENV: "infer"})


def test_apply():
    infer = SimpleNamespace(kv_cache_dtype="fp8")
    settings = {}
    assert kd.apply_kv_dtype(settings, infer, "serve", LOG, {}) is None and settings == {}  # upstream
    assert kd.apply_kv_dtype(settings, infer, "serve", LOG, {kd.ENV: "infer"}) == "fp8_e4m3"
    assert settings == {"kv_cache_dtype": "fp8_e4m3"}
    with pytest.raises(ValueError, match="training execution path"):
        kd.apply_kv_dtype({}, infer, "training", LOG, {kd.ENV: "fp8"})
    assert kd.apply_kv_dtype({}, infer, "training", LOG, {}) is None


def test_binding_accepts_exactly_the_normalized_names():
    shared = read("csrc/src/binding/py_serve_shared.cpp")
    accepted = dict(re.findall(r'name == "(\w+)"\) \{ options\.kv_cache = sinfer::KvCacheStorage::(\w+); \}', shared))
    assert set(accepted) == set(kd.NAMES.values())
    assert accepted == {"auto": "Auto", "bf16": "BFloat16", "fp8_e4m3": "Fp8E4M3"}
    # The same storages the serve command line selects with these names.
    options = read("csrc/src/serve/serve/serve_options.cpp")
    assert 'if (value == "bf16") { return KvCacheStorage::BFloat16; }' in options
    assert 'if (value == "fp8" || value == "fp8_e4m3") { return KvCacheStorage::Fp8E4M3; }' in options
    assert "engine_options.kv_cache                 = options_.kv_cache;" in read(
        "csrc/src/serve/serve/generation_service.cpp")
    # e4m3 planes are one byte per element with no scale planes beside them.
    layouts = read("csrc/src/serve/family/impl/runtime/layouts_impl.h")
    assert "case KvCacheStorage::Fp8E4M3: return DType::FP8_E4M3FN;" in layouts
    assert kd.kv_dtype_bytes({"kv_cache_dtype": "fp8_e4m3"}) == 1
    assert kd.kv_dtype_bytes({}) == kd.kv_dtype_bytes({"kv_cache_dtype": "bf16"}) == 2
    assert kd.kv_dtype_bytes({"kv_cache_dtype": "auto"}) == 2


class Trainer:
    def __init__(self, free):
        self.free = free

    def get_gpu_info(self):
        return [SimpleNamespace(mem_free=self.free, mem_total=32 * GIB)]


def lanes(kv, execution="serve", free=12 * GIB):
    settings = dict(max_concurrency=16, max_context=2048, kv_capacity=2048 * 16, decode_cache_bytes=0)
    if kv:
        settings["kv_cache_dtype"] = kv
    infer = SimpleNamespace(max_num_seqs=16)
    orch = SimpleNamespace(batch_size=512, max_inflight_rollouts=None)
    cc.resize_concurrency(Trainer(free), QWEN3_8B, settings, infer, orch, None, LOG,
                          {cc.ENV: "auto", cc.ENV_RESERVE: "4096"}, execution=execution)
    return settings["max_concurrency"]


def test_t94_prices_an_e4m3_lane_at_half_the_kv():
    # Qwen3-8B, 2048 tokens: BF16 KV 288 MiB a lane, e4m3 144 MiB; plus 8 x vocab + 1 MiB and 24 MiB of graphs.
    assert cc.kv_bytes_per_token(QWEN3_8B, 2) * 2048 == 288 * MIB
    usable = 12 * GIB - 4 * GIB
    lane_bf16 = 288 * MIB + 8 * 151936 + MIB + 24 * MIB
    lane_fp8 = 144 * MIB + 8 * 151936 + MIB + 24 * MIB
    assert lanes(None) == lanes("bf16") == lanes("auto") == max(16, usable // lane_bf16) == 26
    assert lanes("fp8_e4m3") == usable // lane_fp8 == 48  # 1.85x the lanes: the graphs and logits do not shrink
    # The training path keeps BF16 pages whatever the settings say (the switch refuses that path anyway).
    assert lanes("fp8_e4m3", "training") == lanes(None, "training")


def test_hook_runs_before_the_lanes_are_sized():
    colocate = read("surogate/grpo/native_colocate.py")
    assert "    apply_kv_dtype(settings, infer_config, execution, logger)\n" in colocate
    assert colocate.index("execution = shared_execution(") < colocate.index("apply_kv_dtype(settings")
    assert colocate.index("apply_kv_dtype(settings") < colocate.index("trainer = GRPOTrainer(")
    assert colocate.index("apply_kv_dtype(settings") < colocate.index("resize_concurrency(trainer.trainer")
    shared = read("csrc/src/binding/py_serve_shared.cpp")
    assert shared.index('settings.contains("kv_cache_dtype")') < shared.index("GenerationService>(options)")


def test_without_env_it_reads_the_process_environment(monkeypatch):
    """grpo_native_colocate passes no env: the switch is read from os.environ."""
    infer = SimpleNamespace(kv_cache_dtype="fp8")
    monkeypatch.setenv(kd.ENV, "infer")
    settings = {}
    assert kd.apply_kv_dtype(settings, infer, "serve", LOG) == "fp8_e4m3" and settings == {"kv_cache_dtype": "fp8_e4m3"}
    monkeypatch.delenv(kd.ENV)
    assert kd.apply_kv_dtype({}, infer, "serve", LOG) is None
