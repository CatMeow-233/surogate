"""Ledger topic T94 (native co-located GRPO sizes its rollout lanes from the free memory, python-rl R6), without CUDA.

surogate/_fork/colocate_concurrency.py is driven with a stand-in trainer that reports a chosen free-memory figure.
The tests check the KV arithmetic against hand-computed values for published configs, the clamping (never below
upstream's lanes, never above the step's rollouts or the cap), the decode page pool bound of the 'training' execution
path, that an explicit ``max_num_seqs`` and the switch being off leave upstream's settings, and the two hooks in
native_colocate.py. Whether the reserve covers the server and the
trainer's lazy allocations is a GPU question: the 5090 check is in fork/docs/performance.md.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from surogate._fork import colocate_concurrency as cc  # noqa: E402

GIB, MIB = 1 << 30, 1 << 20

# The keys the arithmetic reads, as the published config.json files give them.
QWEN3_06B = dict(model_type="qwen3", num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8, head_dim=128,
                 hidden_size=1024, vocab_size=151936)
QWEN3_8B = dict(model_type="qwen3", num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8, head_dim=128,
                hidden_size=4096, vocab_size=151936)
LLAMA_1B = dict(model_type="llama", num_hidden_layers=16, num_attention_heads=32, num_key_value_heads=8,
                hidden_size=2048, vocab_size=128256)  # no head_dim key: hidden / heads = 64
QWEN35_HYBRID = dict(model_type="qwen3_5_text", num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
                     head_dim=256, hidden_size=1024, vocab_size=248320,
                     layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                     linear_num_key_heads=16)
MLA = dict(model_type="deepseek_v3", num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=8,
           kv_lora_rank=512, q_lora_rank=1536, hidden_size=1024, vocab_size=1000)


class Log:
    def __init__(self):
        self.lines = []

    def info(self, text):
        self.lines.append(text)


class Trainer:
    def __init__(self, free, total=32 * GIB):
        self.free, self.total = free, total

    def get_gpu_info(self):
        return [SimpleNamespace(mem_free=f, mem_total=self.total) for f in self.free]


def settings(lanes=16, context=2048):
    return dict(max_concurrency=lanes, max_context=context, kv_capacity=lanes * context)


def test_kv_bytes_per_token():
    assert cc.kv_bytes_per_token(QWEN3_06B) == 2 * 28 * 8 * 128 * 2 == 114688
    assert cc.kv_bytes_per_token(QWEN3_8B) == 2 * 36 * 8 * 128 * 2 == 147456
    assert cc.kv_bytes_per_token(LLAMA_1B) == 2 * 16 * 8 * 64 * 2
    assert cc.kv_bytes_per_token({**QWEN3_06B, "layer_types": ["full_attention"] * 28}) == 114688
    assert cc.kv_bytes_per_token({**QWEN3_06B, "layer_types": ["sliding_attention", "full_attention"] * 14}) == 114688
    assert cc.kv_bytes_per_token(QWEN35_HYBRID) is None
    assert cc.kv_bytes_per_token(MLA) is None
    assert cc.kv_bytes_per_token({"num_hidden_layers": 4}) is None
    assert cc.kv_bytes_per_token({**QWEN3_06B, "layer_types": ["full_attention"] * 27}) is None


def test_switch_value():
    assert cc.enabled("auto") and cc.enabled("AUTO") and cc.enabled(" auto ")
    for value in (None, "", "1", "on", "16"):
        assert not cc.enabled(value)


def test_reserve_and_cap():
    assert cc.reserve_bytes(32 * GIB) == 4 * GIB  # 12% of 32 GiB is 3.84 GiB: the floor applies
    assert cc.reserve_bytes(80 * GIB) == int(80 * GIB * 0.12)
    assert cc.reserve_bytes(16 * GIB) == 4 * GIB
    assert cc.reserve_bytes(32 * GIB, "1024") == GIB
    with pytest.raises(ValueError):
        cc.reserve_bytes(32 * GIB, "-5")
    assert cc.cap_lanes(128, 128) == 128 and cc.cap_lanes(512, None) == 256 and cc.cap_lanes(512, 100) == 100
    assert cc.cap_lanes(None, None, "32") == 32
    with pytest.raises(ValueError):
        cc.cap_lanes(8, 8, "0")


def test_choose_worked_example_qwen3_06b():
    # Arithmetic only: the free figure is an assumption, not a reading from a card.
    per_token = cc.kv_bytes_per_token(QWEN3_06B)
    lane = 2048 * per_token + 8 * 151936 + MIB
    assert round(lane / MIB, 1) == 226.2
    got = cc.choose(free=24 * GIB, total=32 * GIB, context=2048, per_token=per_token, vocab=151936, floor=16, cap=256,
                    reserve=4 * GIB)
    assert got.lanes == (20 * GIB) // lane == 90
    capped = cc.choose(free=24 * GIB, total=32 * GIB, context=2048, per_token=per_token, vocab=151936, floor=16,
                       cap=64, reserve=4 * GIB)
    assert capped.lanes == 64
    # Too little memory: never fewer lanes than upstream would run.
    low = cc.choose(free=5 * GIB, total=32 * GIB, context=2048, per_token=per_token, vocab=151936, floor=16, cap=256,
                    reserve=4 * GIB)
    assert low.lanes == 16
    assert cc.choose(free=GIB, total=32 * GIB, context=2048, per_token=per_token, vocab=151936, floor=16, cap=256,
                     reserve=4 * GIB).lanes == 16
    unknown = cc.choose(free=24 * GIB, total=32 * GIB, context=2048, per_token=None, vocab=1, floor=12, cap=256,
                        reserve=0)
    assert unknown.lanes == 12 and "unknown" in unknown.reason


def orch(batch_size=128, inflight=128):
    return SimpleNamespace(batch_size=batch_size, max_inflight_rollouts=inflight)


def test_resize_applies_the_choice():
    s, infer, log = settings(), SimpleNamespace(max_num_seqs=16), Log()
    env = {cc.ENV: "auto"}
    choice = cc.resize_concurrency(Trainer([24 * GIB]), QWEN3_06B, s, infer, orch(), None, log, env=env, execution="serve")
    lanes = min(128, (24 * GIB - 4 * GIB) // (2048 * 114688 + 8 * 151936 + MIB))
    assert choice.lanes == lanes == 90
    assert s["max_concurrency"] == 90 and s["kv_capacity"] == 90 * 2048 and infer.max_num_seqs == 90
    assert log.lines[0].startswith("[colocate concurrency] serve path, 90 lanes, KV 184320 tokens:")
    # A text_config wrapper (multimodal checkpoints) is read the same way.
    s2 = settings()
    cc.resize_concurrency(Trainer([24 * GIB]), {"text_config": QWEN3_06B}, s2, SimpleNamespace(max_num_seqs=16),
                          orch(), None, Log(), env=env, execution="serve")
    assert s2["max_concurrency"] == 90
    # The step's rollouts bound it.
    s3 = settings(lanes=8)
    cc.resize_concurrency(Trainer([24 * GIB]), QWEN3_06B, s3, SimpleNamespace(max_num_seqs=8), orch(batch_size=8),
                          None, Log(), env=env, execution="serve")
    assert s3["max_concurrency"] == 8


def test_explicit_value_and_switch_off_keep_upstream():
    for explicit, env in ((24, {cc.ENV: "auto"}), (None, {}), (None, {cc.ENV: "1"})):
        lanes = explicit or 16
        s, infer, log = settings(lanes=lanes), SimpleNamespace(max_num_seqs=lanes), Log()
        before = dict(s)
        choice = cc.resize_concurrency(Trainer([24 * GIB]), QWEN3_06B, s, infer, orch(), explicit, log, env=env,
                                       execution="serve")
        assert s == before and infer.max_num_seqs == lanes
        if env.get(cc.ENV) == "auto":
            assert choice.lanes == 24 and "wins" in log.lines[0]
        else:
            assert choice is None and log.lines == []


def test_hybrid_keeps_upstream_lanes():
    s, log = settings(), Log()
    cc.resize_concurrency(Trainer([24 * GIB]), QWEN35_HYBRID, s, SimpleNamespace(max_num_seqs=16), orch(), None, log,
                          env={cc.ENV: "auto"}, execution="serve")
    assert s["max_concurrency"] == 16 and "unknown" in log.lines[0]


def test_hooks_in_native_colocate():
    text = (REPO / "surogate/grpo/native_colocate.py").read_text(encoding="utf-8")
    first = ("    fork_explicit_seqs = infer_config.max_num_seqs  # fork ledger T94: an explicit value wins over auto sizing\n"
             "    concurrency = infer_config.max_num_seqs or min(16, orch_config.batch_size or 16)\n")
    assert first in text
    second = ("            trainer = GRPOTrainer(train_config, resume_checkpoint=checkpoints.trainer_resume)\n"
              "            # Fork ledger T94: SUROGATE_FORK_COLOCATE_CONCURRENCY=auto sizes the lanes from the memory left now.\n"
              "            from surogate._fork.colocate_concurrency import resize_concurrency\n\n"
              "            resize_concurrency(trainer.trainer, config, settings, infer_config, orch_config, "
              "fork_explicit_seqs, logger,\n"
              "                               execution=execution)\n")
    assert second in text
    # The execution path the hook is told about is the one chosen before the trainer is built.
    assert text.index("execution = shared_execution(config,") < text.index("resize_concurrency(trainer.trainer")
    # The settings are read by both servers after the hook; the upstream default is the floor auto starts from.
    assert text.index("resize_concurrency(trainer.trainer") < text.index("_surogate_serve.SharedServer(str(artifact)")
    assert text.index("resize_concurrency(trainer.trainer") < text.index("SharedModelServer(trainer.trainer")
    assert "max_concurrency=concurrency," in text and "kv_capacity=context * concurrency," in text
    assert "infer_config.max_num_seqs = concurrency" in text
    assert cc.upstream_default(128) == 16 and cc.upstream_default(8) == 8 and cc.upstream_default(None) == 16


def test_training_path_is_bounded_by_the_decode_page_pool():
    # The resident training model keeps KV in its page pool (a quarter of free when decode_cache_bytes is 0); a session
    # that cannot get a page fails its rollout, so auto must not size past the pool.
    env, per_token = {cc.ENV: "auto"}, 114688
    s, infer, log = settings(), SimpleNamespace(max_num_seqs=16), Log()
    s["decode_cache_bytes"] = 0
    choice = cc.resize_concurrency(Trainer([24 * GIB]), QWEN3_06B, s, infer, orch(), None, log, env=env,
                                   execution="training")
    assert cc.page_pool_lanes(6 * GIB, 2048, per_token) == (6 * GIB) // (2048 * per_token) == 27
    assert choice.lanes == 27 and s["max_concurrency"] == 27 and s["kv_capacity"] == 27 * 2048
    assert infer.max_num_seqs == 27
    assert log.lines[0].startswith("[colocate concurrency] training path, 27 lanes") and "page pool" in log.lines[0]
    # The serve path, same memory, is not bounded by the pool.
    s_serve = settings()
    assert cc.resize_concurrency(Trainer([24 * GIB]), QWEN3_06B, s_serve, SimpleNamespace(max_num_seqs=16), orch(),
                                 None, Log(), env=env, execution="serve").lanes == 90
    # An explicit page pool budget is used as given; below upstream's lanes upstream's lanes stay.
    for budget, lanes in ((12 * GIB, 54), (2 * GIB, 16)):
        s2 = settings()
        s2["decode_cache_bytes"] = budget
        assert cc.resize_concurrency(Trainer([24 * GIB]), QWEN3_06B, s2, SimpleNamespace(max_num_seqs=16), orch(),
                                     None, Log(), env=env, execution="training").lanes == lanes
    # Pages are whole 128-row pages: 2049 tokens cost 17 pages.
    assert cc.page_pool_lanes(17 * 128 * per_token * 3, 2049, per_token) == 3
    assert cc.page_pool_lanes(17 * 128 * per_token * 3 - 1, 2049, per_token) == 2
    with pytest.raises(ValueError):
        cc.resize_concurrency(Trainer([24 * GIB]), QWEN3_06B, settings(), SimpleNamespace(max_num_seqs=16), orch(),
                              None, Log(), env=env, execution="other")


def test_page_pool_budget_matches_set_decode_cache_budget():
    # MultiGPUPyTrainer::set_decode_cache_budget: 0 selects available / 4 (at least 1).
    text = (REPO / "csrc/src/binding/py_train.cpp").read_text(encoding="utf-8")
    assert "bytes = std::max<std::size_t>(1, available / 4);" in text
    shared = (REPO / "surogate/grpo/shared_model.py").read_text(encoding="utf-8")
    assert 'trainer.set_decode_cache_budget(settings.get("decode_cache_bytes", 0))' in shared
    pages = (REPO / "csrc/src/runtime/executor/paged_decode_cache.h").read_text(encoding="utf-8")
    assert f"inline constexpr int DecodePageRows = {cc.PAGE_ROWS};" in pages
    assert cc.page_pool_budget({"decode_cache_bytes": 0}, 10) == 2
    assert cc.page_pool_budget({}, 3) == 1
    assert cc.page_pool_budget({"decode_cache_bytes": 5 * GIB}, 24 * GIB) == 5 * GIB
