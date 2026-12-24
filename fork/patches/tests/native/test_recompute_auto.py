"""Ledger topic T93 (``recompute: auto`` for the native SFT trainer, surogate/_fork/recompute_auto.py), without CUDA.

The planner is driven with a stand-in ``_surogate`` module: its trainer records the options it was built with and
the calls made on it, and reports a chosen free-memory figure after the probe steps. The tests check the decision
rule and its margin, that the probe runs with recompute off and leaves the shared options as they were, that every
failure and every uncovered setting chooses ``true``, that ``true`` and ``false`` never reach the planner, and the two
hooks in upstream files. Whether the probe's free memory predicts the real run is a GPU question: the 5090 check is in
fork/docs/performance.md.
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from surogate._fork import recompute_auto as ra  # noqa: E402

GIB = 1 << 30
CARD = 32 * GIB  # an RTX 5090 reports about 31.4 GiB; the rule is the same


class Options:
    def __init__(self):
        self._recompute = "true"
        self.offload_saved_tensors = False

    @property
    def recompute(self):
        return self._recompute

    @recompute.setter
    def recompute(self, value):
        assert value in ("true", "false")
        self._recompute = value


class FakeSurogate:
    """Stands in for surogate._surogate. `free` is what each GPU reports after the probe; `fail` raises in a call."""

    def __init__(self, free, total=CARD, fail=None):
        self.free, self.total, self.fail = free, total, fail
        self.built, self.calls, self.deleted = [], [], 0
        outer = self

        class PretrainedConfig:
            @staticmethod
            def from_pretrained(path, dtype):
                return ("pretrained", path, dtype)

            @staticmethod
            def from_name(name, dtype):
                return ("name", name, dtype)

        class OptimizerConfig:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class SurogateTrainer:
            def __init__(self, **kwargs):
                outer.maybe_fail("ctor")
                outer.built.append({**kwargs, "recompute": kwargs["options"].recompute})
                self.kwargs = kwargs

            def init_weights(self):
                outer.maybe_fail("init_weights")
                outer.calls.append("init_weights")

            def train_step_graphed(self, tokens, targets, positions, opt, step):
                outer.maybe_fail("step")
                rows = self.kwargs["ngpu"] * self.kwargs["batch_size"] * self.kwargs["grad_accum"]
                assert tokens.shape == targets.shape == positions.shape == (rows, outer.seq)
                assert (targets != -100).all() and positions[0, -1] == outer.seq - 1
                outer.calls.append(("step", step, opt.kwargs["optimizer"]))

            def get_gpu_info(self):
                return [SimpleNamespace(mem_free=f, mem_total=outer.total) for f in outer.free]

            def __del__(self):
                outer.deleted += 1

        self.PretrainedConfig, self.OptimizerConfig, self.SurogateTrainer = PretrainedConfig, OptimizerConfig, SurogateTrainer
        self.seq = 0

    def maybe_fail(self, where):
        if self.fail == where:
            raise RuntimeError(f"CUDA error: out of memory ({where})")


class Log:
    def __init__(self):
        self.lines = []

    def info(self, text):
        self.lines.append(text)


def config(**overrides):
    import torch

    base = dict(fork_recompute_auto=True, recompute=True, runtime_config=Options(), gpus=1,
                per_device_train_batch_size=2, gradient_accumulation_steps=4, sequence_len=64, trainer_seq_len=64,
                torch_dtype=torch.bfloat16, model_dir="/models/qwen3-4b", from_scratch=False,
                model_info=SimpleNamespace(model_name="qwen3-4b", quant_info=None), memcpy_all_gather=True,
                memcpy_send_recv=True, lora=True, lora_config="LORA", qlora_config=None, optimizer="adamw_8bit",
                learning_rate=2e-4, weight_decay=0.0, max_grad_norm=1.0, adamw_beta1=0.9, adamw_beta2=0.999,
                adamw_epsilon=1e-8, normuon_momentum=0.95, normuon_beta2=0.95, normuon_cautious_wd=False,
                parallelism=None, distillation=None, qlora_bnb=False, qlora_fp8=False, qlora_fp4=False,
                offload_saved_tensors=False, offload_residual=False, sequence_chunks=1, long_context=False,
                train_vision=False)
    base.update(overrides)
    return SimpleNamespace(**base)


def plan(cfg, fake, monkeypatch, **env):
    for name in (ra.ENV_MARGIN, ra.ENV_STEPS, ra.ENV_CACHE_STRICT):
        monkeypatch.setenv(name, "")  # so that a value the planner sets is taken back after the test
        monkeypatch.delenv(name)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    fake.seq = cfg.sequence_len
    log = Log()
    return ra.plan_recompute(cfg, log, surogate=fake), log


def test_take_auto():
    for raw, expect, flag in (("auto", True, True), ("AUTO", True, True), (" Auto ", True, True), (True, True, False),
                              (False, False, False), ("false", "false", False), ("none", "none", False)):
        cfg = SimpleNamespace()
        assert ra.take_auto(cfg, raw) == expect
        assert cfg.fork_recompute_auto is flag


def test_margin_and_steps():
    assert ra.margin_bytes(CARD) == 2 * GIB  # 6% of 32 GiB is 1.92 GiB: the floor applies
    assert ra.margin_bytes(16 * GIB) == 2 * GIB
    assert ra.margin_bytes(80 * GIB) == int(80 * GIB * 0.06)
    assert ra.margin_bytes(CARD, "512") == 512 << 20 and ra.margin_bytes(CARD, "0") == 0
    assert ra.margin_bytes(CARD, "") == ra.margin_bytes(CARD)
    with pytest.raises(ValueError):
        ra.margin_bytes(CARD, "-1")
    assert ra.probe_steps(None) == 2 and ra.probe_steps("3") == 3
    with pytest.raises(ValueError):
        ra.probe_steps("0")


def test_decide():
    m = 2 * GIB
    assert ra.decide([3 * GIB], CARD, m).recompute is False
    assert ra.decide([m], CARD, m).recompute is False  # exactly the margin fits
    assert ra.decide([m - 1], CARD, m).recompute is True
    d = ra.decide([5 * GIB, GIB], CARD, m)  # the smallest GPU decides
    assert d.recompute is True and "GPU 1" in d.reason
    assert ra.decide([], CARD, m).recompute is True


@pytest.mark.parametrize("free, expect", [(4 * GIB, False), (GIB, True)])
def test_probe_runs_recompute_off_and_the_decision_is_applied(monkeypatch, free, expect):
    cfg, fake = config(), FakeSurogate([free])
    decision, log = plan(cfg, fake, monkeypatch)
    assert decision.recompute is expect
    assert len(fake.built) == 1 and fake.built[0]["recompute"] == "false"
    assert fake.built[0]["lora_config"] == "LORA" and fake.built[0]["config"][0] == "pretrained"
    assert fake.calls == ["init_weights", ("step", 1, "adamw_8bit"), ("step", 2, "adamw_8bit")]
    assert fake.deleted == 1  # the probe is gone before the real trainer is built
    assert cfg.recompute is expect and cfg.runtime_config.recompute == ("true" if expect else "false")
    assert len(log.lines) == 1 and log.lines[0].startswith("[recompute: auto] recompute=")
    assert "margin 2.00 GiB" in log.lines[0] and "2 probe step(s)" in log.lines[0]


def test_margin_and_steps_from_the_environment(monkeypatch):
    cfg, fake = config(), FakeSurogate([GIB])
    decision, _ = plan(cfg, fake, monkeypatch, **{ra.ENV_MARGIN: "512", ra.ENV_STEPS: "1"})
    assert decision.recompute is False
    assert fake.calls == ["init_weights", ("step", 1, "adamw_8bit")]


@pytest.mark.parametrize("where", ["ctor", "init_weights", "step"])
def test_any_probe_failure_chooses_true(monkeypatch, where):
    cfg, fake = config(), FakeSurogate([20 * GIB], fail=where)
    decision, log = plan(cfg, fake, monkeypatch)
    assert decision.recompute is True and "probe failed" in decision.reason and "out of memory" in decision.reason
    assert cfg.runtime_config.recompute == "true" and cfg.recompute is True


@pytest.mark.parametrize("override", [dict(parallelism="dispatch_pp"), dict(distillation=object()),
                                      dict(qlora_fp8=True), dict(offload_saved_tensors=True),
                                      dict(offload_residual=True), dict(sequence_chunks=2), dict(long_context=True),
                                      dict(train_vision=True),
                                      dict(model_info=SimpleNamespace(model_name="x",
                                                                      quant_info={"quant_method": "prequant_fp8"}))])
def test_uncovered_settings_keep_true_without_probing(monkeypatch, override):
    cfg, fake = config(**override), FakeSurogate([20 * GIB])
    decision, log = plan(cfg, fake, monkeypatch)
    assert decision.recompute is True and decision.reason.startswith("not probed:")
    assert fake.built == [] and cfg.runtime_config.recompute == "true"


def test_a_probe_makes_the_evaluation_captures_keep_to_the_fp8_cache_decision(monkeypatch):
    # The probe only trains: upstream's first evaluation capture would build FP8 images its margin does not cover.
    plan(config(), FakeSurogate([20 * GIB]), monkeypatch)
    assert os.environ[ra.ENV_CACHE_STRICT] == "1"
    plan(config(), FakeSurogate([20 * GIB]), monkeypatch, **{ra.ENV_CACHE_STRICT: "0"})
    assert os.environ[ra.ENV_CACHE_STRICT] == "0"  # the user's value stays
    not_probed, fake = config(cpu_training=True), FakeSurogate([20 * GIB])
    plan(not_probed, fake, monkeypatch, SUROGATE_FORK_CPU_GRAD_RESIDENT="auto")
    assert fake.built == [] and ra.ENV_CACHE_STRICT not in os.environ


def test_cpu_training_with_resident_gradients_is_not_probed(monkeypatch):
    # T121 sizes its accumulators from the free memory at the probe's first GA > 1 step: the probe would measure them.
    for value in ("auto", "4"):
        monkeypatch.setenv("SUROGATE_FORK_CPU_GRAD_RESIDENT", value)
        cfg, fake = config(cpu_training=True), FakeSurogate([20 * GIB])
        decision, _ = plan(cfg, fake, monkeypatch)
        assert decision.recompute is True and "SUROGATE_FORK_CPU_GRAD_RESIDENT" in decision.reason and fake.built == []
    for env, cpu in (("0", True), ("auto", False)):
        monkeypatch.setenv("SUROGATE_FORK_CPU_GRAD_RESIDENT", env)
        cfg, fake = config(cpu_training=cpu), FakeSurogate([20 * GIB])
        assert plan(cfg, fake, monkeypatch)[0].recompute is False and len(fake.built) == 1
    monkeypatch.delenv("SUROGATE_FORK_CPU_GRAD_RESIDENT")
    cfg, fake = config(cpu_training=True), FakeSurogate([20 * GIB])
    assert plan(cfg, fake, monkeypatch)[0].recompute is False and len(fake.built) == 1


def test_kept_gdn_slots_with_lora_are_not_probed(monkeypatch):
    # T133 is on with recompute=false and fills free memory down to its margin at the probe's first training forward.
    for value in ("1", "on"):
        cfg, fake = config(), FakeSurogate([20 * GIB])
        decision, _ = plan(cfg, fake, monkeypatch, SUROGATE_FORK_GDN_KEEP=value, SUROGATE_GDN_VARLEN="1")
        assert decision.recompute is True and "SUROGATE_FORK_GDN_KEEP" in decision.reason and fake.built == []
    for env, lora in (({"SUROGATE_FORK_GDN_KEEP": "1", "SUROGATE_GDN_VARLEN": "0"}, True),
                      ({"SUROGATE_FORK_GDN_KEEP": "0", "SUROGATE_GDN_VARLEN": "1"}, True),
                      ({"SUROGATE_FORK_GDN_KEEP": "1", "SUROGATE_GDN_VARLEN": "1"}, False)):
        cfg, fake = config(lora=lora), FakeSurogate([20 * GIB])
        assert plan(cfg, fake, monkeypatch, **env)[0].recompute is False and len(fake.built) == 1, (env, lora)


def test_fp8_hybrid_lora_with_auto_weight_cache_is_not_probed(monkeypatch):
    # The FP8 weight cache is decided at the first step from the free memory; recompute=false could lose it.
    monkeypatch.delenv("SUROGATE_ENABLE_FP8_WEIGHT_CACHE", raising=False)
    for recipe in ("fp8_hybrid", "fp8-hybrid"):
        for cache in ("auto", None):
            cfg, fake = config(recipe=recipe, fp8_weight_cache=cache), FakeSurogate([20 * GIB])
            decision, _ = plan(cfg, fake, monkeypatch)
            assert decision.recompute is True and "fp8_weight_cache" in decision.reason and fake.built == []
    # The cache is the same under both settings: probe as usual.
    for overrides in (dict(recipe="fp8_hybrid", fp8_weight_cache="on"), dict(recipe="fp8_hybrid", fp8_weight_cache="off"),
                      dict(recipe="fp8_hybrid", fp8_weight_cache="auto", lora=False), dict(recipe="bf16"),
                      dict(recipe="nvfp4")):
        cfg, fake = config(**overrides), FakeSurogate([20 * GIB])
        decision, _ = plan(cfg, fake, monkeypatch)
        assert decision.recompute is False and len(fake.built) == 1, overrides
    monkeypatch.setenv("SUROGATE_ENABLE_FP8_WEIGHT_CACHE", "1")
    cfg, fake = config(recipe="fp8_hybrid", fp8_weight_cache="auto"), FakeSurogate([20 * GIB])
    assert plan(cfg, fake, monkeypatch)[0].recompute is False and len(fake.built) == 1


def test_fp8_weight_cache_decision_is_still_memory_based():
    # What the blocker rests on: 'auto' compares the free memory with the copies plus a margin, once.
    text = (REPO / "csrc/src/runtime/executor/graph_executor_weight_cache.cpp").read_text(encoding="utf-8")
    assert "enabled = fp8_weight_caches_fit(&needed);" in text
    assert "if (mFp8WeightCacheDecision.has_value()) {" in text
    assert 'std::getenv("SUROGATE_ENABLE_FP8_WEIGHT_CACHE")' in text


def test_entry_points_that_run_the_planner():
    # plan_recompute lives in SurogateTrainerWrapper: surogate sft and the debug tools build it; Ray does not.
    for rel in ("surogate/debug/diff.py", "surogate/debug/gradients.py", "surogate/train/sft.py"):
        assert "SurogateTrainerWrapper(config=" in (REPO / rel).read_text(encoding="utf-8"), rel
    ray = (REPO / "surogate/train/distributed.py").read_text(encoding="utf-8")
    assert "SurogateTrainerWrapper" not in ray and "plan_recompute" not in ray


@pytest.mark.parametrize("value", [True, False])
def test_explicit_values_never_reach_the_planner(monkeypatch, value):
    cfg, fake = config(fork_recompute_auto=False, recompute=value), FakeSurogate([20 * GIB])
    cfg.runtime_config.recompute = "true" if value else "false"
    decision, log = plan(cfg, fake, monkeypatch)
    assert decision is None and fake.built == [] and log.lines == []
    assert cfg.recompute is value and cfg.runtime_config.recompute == ("true" if value else "false")


def test_full_finetune_and_from_scratch_probe(monkeypatch):
    cfg, fake = config(lora=False, from_scratch=True, gpus=2), FakeSurogate([9 * GIB, 8 * GIB])
    decision, _ = plan(cfg, fake, monkeypatch)
    assert decision.recompute is False
    assert "lora_config" not in fake.built[0] and fake.built[0]["config"][0] == "name"
    assert fake.built[0]["ngpu"] == 2


def test_hooks_in_upstream_files():
    sft = (REPO / "surogate/core/config/sft_config.py").read_text(encoding="utf-8")
    hook = ('        recompute_raw = cfg.get("recompute", self.recompute)\n'
            "        # Fork ledger T93: `recompute: auto` is read as true here; the native SFT trainer may turn it off.\n"
            "        from surogate._fork.recompute_auto import take_auto\n\n"
            "        recompute_raw = take_auto(self, recompute_raw)\n"
            "        if isinstance(recompute_raw, bool):\n")
    assert hook in sft
    # Everything the config derives from recompute runs after the parse.
    assert sft.index("recompute_raw = take_auto(self, recompute_raw)") < sft.index("elif self.lora and self.recompute:")
    assert sft.index("def create_runtime_config(self):") > sft.index("recompute_raw = take_auto")
    assert 'recompute="true" if self.recompute else "false",' in sft
    trainer = (REPO / "surogate/train/trainer.py").read_text(encoding="utf-8")
    hook = ("        # Fork ledger T93: `recompute: auto` measures a disposable recompute-off trainer first.\n"
            "        from surogate._fork.recompute_auto import plan_recompute\n\n"
            "        plan_recompute(config, logger)\n\n"
            "        # Create trainer\n")
    assert hook in trainer
    # The planner runs once, after the runtime options exist and before the first SurogateTrainer.
    assert trainer.index("plan_recompute(config, logger)") < trainer.index("_surogate.SurogateTrainer(")
    assert trainer.count("plan_recompute(") == 1
    # The probe uses the binding's API as the training loop does.
    assert "self.trainer.train_step_graphed(in_tokens, out_tokens, pos_ids, opt_config, step + 1)" in trainer
    binding = (REPO / "csrc/src/binding/binding.cpp").read_text(encoding="utf-8")
    assert '.def("init_weights", &MultiGPUPyTrainer::init_weights' in binding
    assert 'self.Recompute = RuntimeOptions::parse_recompute_level(level);' in binding
    assert '.def_rw("mem_free", &GPUUtilInfo::mem_free' in binding
    py_train_h = (REPO / "csrc/src/binding/py_train.h").read_text(encoding="utf-8")
    assert "    RuntimeOptions mOptions;" in py_train_h  # the trainer keeps a copy: restoring the options is safe
