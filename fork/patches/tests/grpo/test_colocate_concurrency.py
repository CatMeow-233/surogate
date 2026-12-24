"""Ledger topic T94 (native co-located GRPO sizes its rollout lanes from the free memory, python-rl R6), without CUDA.

surogate/_fork/colocate_concurrency.py is driven with a stand-in trainer that reports a chosen free-memory figure.
The tests check the KV arithmetic against hand-computed values for published configs, the clamping (never below
upstream's lanes, never above the step's rollouts or the cap), the decode page pool bound of the 'training' execution
path, the SharedServer's per-lane graph allowance and the FP8 weight cache set aside on the 'serve' path (against the
engine and trainer sources they mirror), that an explicit ``max_num_seqs`` and the switch being off leave upstream's
settings, and the two hooks in native_colocate.py. Whether the reserve covers the server and the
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
    # Serve path: each of the first 128 lanes also costs the SharedServer's 2 x 12 MiB graph allowance.
    lanes = min(128, (24 * GIB - 4 * GIB) // (2048 * 114688 + 8 * 151936 + MIB + 24 * MIB))
    assert choice.lanes == lanes == 81
    assert s["max_concurrency"] == 81 and s["kv_capacity"] == 81 * 2048 and infer.max_num_seqs == 81
    assert log.lines[0].startswith("[colocate concurrency] serve path, 81 lanes, KV 165888 tokens:")
    assert "graphs=1.90 GiB" in log.lines[0]
    # A text_config wrapper (multimodal checkpoints) is read the same way.
    s2 = settings()
    cc.resize_concurrency(Trainer([24 * GIB]), {"text_config": QWEN3_06B}, s2, SimpleNamespace(max_num_seqs=16),
                          orch(), None, Log(), env=env, execution="serve")
    assert s2["max_concurrency"] == 81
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
              "                               execution=execution, train_config=train_config)\n")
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
                                 None, Log(), env=env, execution="serve").lanes == 81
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


def test_serve_path_prices_the_shared_servers_graph_allowance():
    """The engine books 2 x 12 MiB of ordinary graphs for each of the first 128 lanes beside the KV (review MEM-1)."""
    per_token, vocab = cc.kv_bytes_per_token(QWEN3_06B), 151936
    lane = 1024 * per_token + 8 * vocab + MIB
    common = dict(free=24 * GIB, total=32 * GIB, context=1024, per_token=per_token, vocab=vocab, floor=16, cap=256,
                  reserve=4 * GIB)
    assert cc.choose(**common).lanes == (20 * GIB) // lane == 179  # without the allowance
    got = cc.choose(**common, graph_lane=cc.graph_lane_bytes("serve"))
    # 128 lanes with graphs fit in 20 GiB; past them a lane costs only its KV and logits.
    assert got.lanes == 128 + (20 * GIB - 128 * (lane + 24 * MIB)) // lane == 152
    # What is left of the reserve after KV, logits and graphs is the whole reserve.
    assert 24 * GIB - got.lanes * lane - 128 * 24 * MIB >= 4 * GIB
    assert "graphs=3.00 GiB" in got.reason
    assert cc.lanes_that_fit(10 * (lane + 24 * MIB) + 5, lane, 24 * MIB) == 10
    assert cc.lanes_that_fit(-1, lane, 24 * MIB) == 0
    assert cc.graph_lane_bytes("training") == 0 and cc.graph_lane_bytes("serve") == 24 * MIB


def test_graph_lru_charges_only_k_lanes():
    """Ledger T136: with SUROGATE_FORK_SERVE_GRAPH_LRU=K the engine books min(K, 128) batch sizes of graphs."""
    per_token, vocab = cc.kv_bytes_per_token(QWEN3_06B), 151936
    lane = 1024 * per_token + 8 * vocab + MIB
    assert cc.graph_columns(None) == 128 and cc.graph_columns("32") == 32 and cc.graph_columns("4096") == 128
    for bad in ("", "0", "4097", " 32", "1e3", "abc", "\u0663"):
        with pytest.raises(ValueError, match=cc.ENV_GRAPH_LRU):
            cc.graph_columns(bad)
    common = dict(free=24 * GIB, total=32 * GIB, context=1024, per_token=per_token, vocab=vocab, floor=16, cap=256,
                  reserve=4 * GIB, graph_lane=cc.graph_lane_bytes("serve"))
    full, lru = cc.choose(**common), cc.choose(**common, columns=32)
    assert lru.lanes == 32 + (20 * GIB - 32 * (lane + 24 * MIB)) // lane > full.lanes == 152
    assert "graphs=0.75 GiB" in lru.reason and "for the first 32" in lru.reason
    # Through the hook: the switch in the environment reaches the sizing on the serve path only.
    s = settings(context=1024)
    got = cc.resize_concurrency(Trainer([24 * GIB]), QWEN3_06B, s, SimpleNamespace(max_num_seqs=16), orch(256, 256),
                                None, Log(), env={cc.ENV: "auto", cc.ENV_GRAPH_LRU: "32"}, execution="serve")
    assert got.lanes == lru.lanes
    with pytest.raises(ValueError, match=cc.ENV_GRAPH_LRU):
        cc.resize_concurrency(Trainer([24 * GIB]), QWEN3_06B, settings(context=1024), SimpleNamespace(max_num_seqs=16),
                              orch(), None, Log(), env={cc.ENV: "auto", cc.ENV_GRAPH_LRU: "0"}, execution="serve")
    header = (REPO / "fork/native/include/surogate_fork/decode_graph_lru.h").read_text(encoding="utf-8")
    assert f"kMaximum     = {cc.GRAPH_LRU_MAXIMUM};" in header and f'"{cc.ENV_GRAPH_LRU}"' in header


def test_graph_allowance_constants_match_the_engine():
    policy = (REPO / "csrc/src/serve/family/impl/runtime/residual_policy.h").read_text(encoding="utf-8")
    assert "return 12ULL * 1024ULL * 1024ULL;" in policy and cc.GRAPH_LANE_BYTES == 12 * MIB
    limits = (REPO / "csrc/src/serve/core/limits.h").read_text(encoding="utf-8")
    assert f"kMaximumBatchColumns = {cc.GRAPH_COLUMNS};" in limits
    layouts = (REPO / "csrc/src/serve/family/impl/runtime/layouts_impl.h").read_text(encoding="utf-8")
    assert "impl->base_rounds ? 2U : 1U" in layouts and "impl->base_rounds = inputs.lora_enabled" in layouts
    shared = (REPO / "csrc/src/binding/py_serve_shared.cpp").read_text(encoding="utf-8")
    assert "options.enable_lora = true;" in shared
    colocate = (REPO / "surogate/grpo/native_colocate.py").read_text(encoding="utf-8")
    assert "use_cuda_graph=True" in colocate


QWEN3_4B = dict(model_type="qwen3", num_hidden_layers=36, num_attention_heads=32, num_key_value_heads=8, head_dim=128,
                hidden_size=2560, intermediate_size=9728, vocab_size=151936)


def fp8_lora(cache="auto"):
    return SimpleNamespace(recipe="fp8-hybrid", lora=True, fp8_weight_cache=cache)


def test_fp8_weight_cache_is_set_aside_under_fp8_hybrid_lora():
    """The trainer's FP8 cache is decided while the server sleeps and could take the KV the lanes need (review)."""
    elements = cc.frozen_projection_elements(QWEN3_4B)
    q, kv = 32 * 128, 8 * 128
    assert elements == 36 * (2560 * q + 2 * 2560 * kv + q * 2560 + 3 * 2560 * 9728) == 3_633_315_840
    assert cc.fp8_cache_reserve(QWEN3_4B, fp8_lora(), {}) == 2 * elements  # about 6.77 GiB, more than the reserve
    assert cc.fp8_cache_reserve(QWEN3_4B, fp8_lora("off"), {}) == 0
    assert cc.fp8_cache_reserve(QWEN3_4B, fp8_lora("off"), {"SUROGATE_ENABLE_FP8_WEIGHT_CACHE": "1"}) == 2 * elements
    assert cc.fp8_cache_reserve(QWEN3_4B, fp8_lora("on"), {}) == 2 * elements
    for other in (SimpleNamespace(recipe="bf16", lora=True, fp8_weight_cache="auto"),
                  SimpleNamespace(recipe="fp8_hybrid", lora=False, fp8_weight_cache="auto"), None):
        assert cc.fp8_cache_reserve(QWEN3_4B, other, {}) == (2 * elements if other is not None and other.recipe ==
                                                             "fp8_hybrid" and other.lora else 0)
    moe = {**QWEN3_4B, "num_experts": 128}
    assert cc.fp8_cache_reserve(moe, fp8_lora(), {}) is None
    assert cc.fp8_cache_reserve(moe, SimpleNamespace(recipe="bf16", lora=True), {}) == 0

    env = {cc.ENV: "auto"}
    s, log = settings(context=1024), Log()
    choice = cc.resize_concurrency(Trainer([24 * GIB]), QWEN3_4B, s, SimpleNamespace(max_num_seqs=16), orch(), None,
                                   log, env=env, execution="serve", train_config=fp8_lora())
    per_token = cc.kv_bytes_per_token(QWEN3_4B)
    lane = 1024 * per_token + 8 * 151936 + MIB
    usable = 24 * GIB - 4 * GIB - 2 * elements
    assert choice.lanes == cc.lanes_that_fit(usable, lane, 24 * MIB) < cc.lanes_that_fit(20 * GIB, lane, 24 * MIB)
    assert "FP8 weight cache 6.77 GiB" in log.lines[0]
    # Without train_config (or bf16) nothing is set aside.
    s2 = settings(context=1024)
    assert cc.resize_concurrency(Trainer([24 * GIB]), QWEN3_4B, s2, SimpleNamespace(max_num_seqs=16), orch(), None,
                                 Log(), env=env, execution="serve").lanes == cc.lanes_that_fit(20 * GIB, lane, 24 * MIB)
    # Unknown cache size (MoE under fp8-hybrid LoRA): upstream's lanes.
    s3, log3 = settings(context=1024), Log()
    cc.resize_concurrency(Trainer([24 * GIB]), {**QWEN3_06B, "num_experts": 8, "intermediate_size": 3072}, s3,
                          SimpleNamespace(max_num_seqs=16), orch(), None, log3, env=env, execution="serve",
                          train_config=fp8_lora())
    assert s3["max_concurrency"] == 16 and "FP8 weight cache" in log3.lines[0]


def test_fp8_cache_figures_match_the_trainer():
    cache = (REPO / "csrc/src/runtime/executor/graph_executor_weight_cache.cpp").read_text(encoding="utf-8")
    assert "get_dtype_size(ETensorDType::FP8_E4M3)" in cache  # one byte per element per image
    assert "for_each_fp8_cacheable_weight(/*backward=*/true" in cache  # a W^T image besides the forward one
    assert "!mWeights.is_trainable(name)" in cache  # frozen weights only: LoRA's base
    config = (REPO / "surogate/core/config/sft_config.py").read_text(encoding="utf-8")
    assert 'fp8_weight_cache: Literal["auto", "on", "off"] | None = "auto"' in config


def test_native_colocate_refuses_the_fp8_recipes_before_lanes_are_sized():
    # The FP8 term cannot take effect in a run today: validate_configs, the first statement of grpo_native_colocate,
    # refuses every recipe but bf16 before the trainer is built and before resize_concurrency runs.
    text = (REPO / "surogate/grpo/native_colocate.py").read_text(encoding="utf-8")
    assert 'if not train.lora or train.recipe != "bf16" or train.qlora_config is not None:' in text
    body = text[text.index("def grpo_native_colocate(") :]
    assert body.index("validate_configs(train_config, infer_config, orch_config)") < body.index("resize_concurrency(")
    assert "Not reachable from grpo_native_colocate today" in (REPO / "surogate/_fork/colocate_concurrency.py").read_text(
        encoding="utf-8")
