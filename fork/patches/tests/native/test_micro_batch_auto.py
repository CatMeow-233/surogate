"""Ledger topics T100 and T101 (a larger micro-batch at the same B x GA, surogate/_fork/micro_batch_auto.py), no CUDA.

- The planner with a stand-in ``_surogate``: its trainer reports a chosen step time and free memory per candidate
  (a fake clock advances by the step time), so the tests check the candidate order, the stops, the margin, the
  minimum gain, the joint decision with T93's ``recompute: auto``, that the shared options are restored after every
  probe and set for the chosen split, the fail-safe rules, the blockers, and another attempt with the same config
  (sft.py's out-of-memory recovery) going back to the configured values.
- The data path: ``load_rows`` issues the configured loop's loader calls one chunk at a time. The host program
  fork/native/tests/host/micro_batch_loader_check.cpp drives the production DataLoader through both call sequences
  (configured and planned) and compares every row and the loader state after every step; it needs a C++20
  compiler, the CUDA headers and libcudart, and the fmt and nlohmann_json headers, and is skipped without them.
- The loss scaling, from the code: source pins of the token normalisation and an fp64 model of the router
  aux/z-loss gradients of moe_losses.cu, which shows that scaling the z coefficient by k makes the z-loss gradient
  the same and that the aux gradient of another split is far from the configured one (why MoE needs aux 0).
- The hooks in surogate/train/trainer.py.

Whether a larger micro-batch is faster on a given model is a GPU question: fork/card/experiments.toml T100-*.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from surogate._fork import micro_batch_auto as mba  # noqa: E402
from surogate._fork import recompute_auto as ra  # noqa: E402

GIB = 1 << 30
CARD = 32 * GIB


class Options:
    """RuntimeOptions stand-in: only the fields the planners touch."""

    def __init__(self, lmhead_chunks=1, attn_bwd_chunks=1):
        self.recompute = "true"
        self.lmhead_chunks = lmhead_chunks
        self.attn_bwd_chunks = attn_bwd_chunks
        self.router_aux_loss_coef = -1.0
        self.router_z_loss_coef = -1.0

    def snapshot(self):
        return dict(vars(self))


class Clock:
    def __init__(self):
        self.now = 0.0

    def perf_counter(self):
        return self.now

    def monotonic(self):
        return self.now


class FakeSurogate:
    """``table[(batch, recompute)] = (step seconds, free bytes)``; a missing entry raises out of memory."""

    def __init__(self, table, clock, fail_at=None, total=CARD, first=5.0):
        self.table, self.clock, self.fail_at, self.total, self.first = table, clock, fail_at, total, first
        self.built, self.loaders = [], []
        outer = self

        class PretrainedConfig:
            @staticmethod
            def from_pretrained(path, dtype):
                return ("pretrained", path)

            @staticmethod
            def from_name(name, dtype):
                return ("name", name)

        class OptimizerConfig:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class SurogateTrainer:
            def __init__(self, **kwargs):
                options = kwargs["options"].snapshot()
                self.key = (kwargs["batch_size"], options["recompute"] == "true")
                outer.built.append({"batch": kwargs["batch_size"], "accum": kwargs["grad_accum"], **options})
                if outer.fail_at == self.key:
                    raise RuntimeError("illegal memory access in a probe")
                if self.key not in outer.table:
                    raise RuntimeError("CUDA error: out of memory")
                self.kwargs, self.steps = kwargs, 0

            def init_weights(self):
                pass

            def train_step_graphed(self, tokens, targets, positions, opt, step):
                rows = self.kwargs["ngpu"] * self.kwargs["batch_size"] * self.kwargs["grad_accum"]
                assert tokens.shape == (rows, 64) and tokens.max() < mba.PROBE_VOCAB
                self.steps += 1
                seconds = outer.table[self.key][0]
                outer.clock.now += seconds * (outer.first if step == 1 else 1)  # the first step: not timed

            def get_gpu_info(self):
                return [SimpleNamespace(mem_free=outer.table[self.key][1], mem_total=outer.total)]

        class DataLoader:
            def __init__(self, files, chunk, seed=42):
                outer.loaders.append((list(files), chunk, seed))

        self.PretrainedConfig, self.OptimizerConfig = PretrainedConfig, OptimizerConfig
        self.SurogateTrainer, self.DataLoader = SurogateTrainer, DataLoader


class Log:
    def __init__(self):
        self.lines = []

    def info(self, text):
        self.lines.append(text)

    warning = info


def config(**overrides):
    import torch

    base = dict(fork_recompute_auto=False, recompute=True, gpus=1, per_device_train_batch_size=2,
                gradient_accumulation_steps=8, sequence_len=64, trainer_seq_len=64, torch_dtype=torch.bfloat16,
                model_dir="/models/qwen3-4b", from_scratch=False,
                model_info=SimpleNamespace(model_name="qwen3-4b", quant_info=None, is_moe_model=False),
                memcpy_all_gather=True, memcpy_send_recv=True, lora=True, lora_config="LORA", qlora_config=None,
                optimizer="adamw_8bit", learning_rate=2e-4, weight_decay=0.0, max_grad_norm=1.0, adamw_beta1=0.9,
                adamw_beta2=0.999, adamw_epsilon=1e-8, normuon_momentum=0.95, normuon_beta2=0.95,
                normuon_cautious_wd=False, parallelism=None, distillation=None, qlora_bnb=False, qlora_fp8=False,
                qlora_fp4=False, offload_saved_tensors=False, offload_residual=False, sequence_chunks=1,
                long_context=False, train_vision=False, lmhead_chunks=1, attn_bwd_chunks=1, eval_seed=17,
                router_aux_loss_coef=None, router_z_loss_coef=None, cpu_training=False, recipe="bf16")
    base.update(overrides)
    cfg = SimpleNamespace(**base)
    cfg.runtime_config = Options(cfg.lmhead_chunks, cfg.attn_bwd_chunks)
    cfg.runtime_config.recompute = "true" if cfg.recompute else "false"
    return cfg


def wrapper(row_packer=None):
    return SimpleNamespace(eval_loader=object(), _row_packer=row_packer)


def plan(cfg, table, monkeypatch, wrap=None, eval_files=None, fail_at=None, first=5.0, **env):
    clock = Clock()
    monkeypatch.setattr(mba, "time", clock)
    fake = FakeSurogate(table, clock, fail_at=fail_at, first=first)
    log = Log()
    monkeypatch.setenv(ra.ENV_CACHE_STRICT, "")  # so that the value the planner sets is taken back after the test
    monkeypatch.delenv(ra.ENV_CACHE_STRICT)
    environment = {mba.ENV: "auto", **env}
    wrap = wrapper() if wrap is None else wrap
    decision = mba.plan_micro_batch(wrap, cfg, log, eval_files, surogate=fake, env=environment)
    return decision, fake, log, wrap


# -- pure rules -----------------------------------------------------------------------------------------------------


def test_switch_values():
    assert mba.enabled({}) is False and mba.enabled({mba.ENV: ""}) is False
    assert mba.enabled({mba.ENV: "off"}) is False and mba.enabled({mba.ENV: "0"}) is False
    assert mba.enabled({mba.ENV: "auto"}) is True and mba.enabled({mba.ENV: " AUTO "}) is True
    with pytest.raises(ValueError):
        mba.enabled({mba.ENV: "4"})
    assert mba.min_gain({}) == 0.03 and mba.min_gain({mba.ENV_MIN_GAIN: "0"}) == 0.0
    with pytest.raises(ValueError):
        mba.min_gain({mba.ENV_MIN_GAIN: "1"})


def test_splits_keep_the_product_and_chunks_keep_their_rows():
    assert mba.splits(2, 4) == [(1, 2, 4), (2, 4, 2), (4, 8, 1)]
    assert mba.splits(1, 6) == [(1, 1, 6), (2, 2, 3), (3, 3, 2), (6, 6, 1)]
    assert mba.splits(3, 1) == [(1, 3, 1)]
    assert all(b * a == 2 * 12 for _, b, a in mba.splits(2, 12))
    assert mba.scaled_chunks(1, 4) == 1 and mba.scaled_chunks(16, 4) == 64 and mba.scaled_chunks(None, 2) == 1


def candidate(k, recompute=True, batch=2, accum=8):
    return mba.Candidate(k, batch * k, accum // k, recompute)


def probe(k, ms, free_gib, recompute=True):
    return mba.Probe(candidate(k, recompute), free=int(free_gib * GIB), total=CARD, step_s=ms / 1000)


def test_choose():
    base = candidate(1)
    m = 2 * GIB
    probes = [probe(1, 1000, 20), probe(2, 900, 12), probe(4, 850, 1.5)]
    d = mba.choose(probes, base, m, 0.03)
    assert d.candidate == candidate(2) and "10.0% faster" in d.reason  # k=4 is below the margin
    d = mba.choose(probes, base, m, 0.15)
    assert d.candidate == base and "only 10.0% faster" in d.reason
    d = mba.choose([probe(1, 1000, 20), probe(2, 1010, 12)], base, m, 0.03)
    assert d.candidate == base and "fastest" in d.reason
    assert mba.choose([probe(2, 500, 20)], base, m, 0.0).candidate == base  # no configured figure: keep it
    assert mba.choose([probe(1, 1000, 1)], base, m, 0.0).reason == "no candidate keeps the margin"
    exact = mba.choose([probe(1, 1000, 20), probe(2, 970, 2)], base, m, 0.03)
    assert exact.candidate == candidate(2)  # exactly the margin and exactly the gain both count


# -- the planner ----------------------------------------------------------------------------------------------------


def test_probes_ascend_stop_at_the_first_misfit_and_apply_the_fastest(monkeypatch):
    cfg = config(lmhead_chunks=8, attn_bwd_chunks=2)
    table = {(2, True): (1.0, 20 * GIB), (4, True): (0.8, 12 * GIB), (8, True): (0.7, GIB), (16, True): (0.6, 9 * GIB)}
    packer = mba_packer = SimpleNamespace(seq_len=64, slots=2, pad_token_id=5, kd_top_k=None)
    decision, fake, log, wrap = plan(cfg, table, monkeypatch, wrap=wrapper(packer), eval_files=[])
    # k=1, 2, 4 probed; k=4 (B=8) is below the 2 GiB margin, so B=16 is never built.
    assert [(b["batch"], b["accum"]) for b in fake.built] == [(2, 8), (4, 4), (8, 2)]
    # Each probe saw its own split's chunking; the rows per chunk stay those of the configured split.
    assert [(b["lmhead_chunks"], b["attn_bwd_chunks"]) for b in fake.built] == [(8, 2), (16, 4), (32, 8)]
    assert decision.candidate == candidate(2) and decision.changed
    assert (cfg.per_device_train_batch_size, cfg.gradient_accumulation_steps) == (4, 4)
    assert cfg.runtime_config.lmhead_chunks == cfg.lmhead_chunks == 16
    assert cfg.runtime_config.attn_bwd_chunks == cfg.attn_bwd_chunks == 4
    assert cfg.runtime_config.recompute == "true" and cfg.recompute is True
    assert wrap._fork_loader_rows == 2  # the training loader's configured unit
    assert wrap.eval_loader is not None and fake.loaders == []  # no evaluation files: nothing rebuilt
    assert wrap._row_packer is not mba_packer and wrap._row_packer.slots == 4 and wrap._row_packer.pad_token_id == 5
    assert log.lines[-1].startswith("[micro-batch] B=4/GA=4 (configured B=2/GA=8): 20.0% faster")
    assert sum("probe B=" in line for line in log.lines) == 3


def test_the_evaluation_loader_is_rebuilt_with_the_planned_unit(monkeypatch, tmp_path):
    files = [str(write_tokens(tmp_path / "eval.bin", 64 * 16 * 3 + 1))]
    cfg = config()
    table = {(2, True): (1.0, 20 * GIB), (4, True): (0.5, 12 * GIB), (8, True): (0.4, 8 * GIB),
             (16, True): (0.3, 4 * GIB)}
    decision, fake, _, wrap = plan(cfg, table, monkeypatch, eval_files=files)
    assert decision.candidate.batch == 16
    assert fake.loaders == [(files, 16 * 64, 17)]


def write_tokens(path, n, non_overlapping=False):
    header = np.zeros(256, dtype=np.int32)
    header[:2] = np.frombuffer(b"BIN.TOK\n", dtype=np.int32)
    header[2:8] = [2, 4, n, 1000, 0, 1 if non_overlapping else 0]
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(np.arange(n, dtype=np.int32).tobytes())
    return path


def test_no_split_empties_an_evaluation_file(monkeypatch, tmp_path):
    # Two configured chunks (B=2 x T=64): k=2 still leaves one, k=4 none. Upstream's loader does not skip a file
    # without a chunk, and an evaluation set without one is not evaluated: k stops at 2.
    files = [str(write_tokens(tmp_path / "a.bin", 2 * 128 + 1)), str(write_tokens(tmp_path / "b.bin", 64 * 40))]
    assert mba.file_chunks(files[0], 128) == 2 and mba.file_chunks(files[0], 512) == 0
    assert mba.file_chunks(str(write_tokens(tmp_path / "p.bin", 256, True)), 128) == 2
    cfg = config()
    assert mba.evaluation_limit(cfg, files, [1, 2, 4, 8]) == (2, "k > 2 would leave an evaluation file without a chunk")
    assert mba.evaluation_limit(cfg, [], [1, 2, 4]) == (4, "")
    # A file that held no chunk under the configured unit does not limit anything.
    tiny = [str(write_tokens(tmp_path / "t.bin", 10)), files[1]]
    assert mba.evaluation_limit(cfg, tiny, [1, 2, 4, 8])[0] == 8
    table = {(b, True): (1.0 / b, 20 * GIB) for b in (2, 4, 8, 16)}
    decision, fake, log, _ = plan(cfg, table, monkeypatch, eval_files=files)
    assert [b["batch"] for b in fake.built] == [2, 4] and decision.candidate.batch == 4
    assert "would leave an evaluation file without a chunk" in log.lines[-1]
    cfg = config()
    decision, fake, log, _ = plan(cfg, table, monkeypatch, eval_files=[str(tmp_path / "missing.bin")])
    assert decision.candidate.k == 1 and "not readable" in log.lines[-1]


def test_the_minimum_gain_keeps_the_configured_split(monkeypatch):
    cfg = config()
    table = {(2, True): (1.0, 20 * GIB), (4, True): (0.98, 12 * GIB), (8, True): (0.975, 8 * GIB),
             (16, True): (0.99, 3 * GIB)}
    decision, fake, log, wrap = plan(cfg, table, monkeypatch)
    assert decision.candidate.k == 1 and not decision.changed and len(fake.built) == 4
    assert (cfg.per_device_train_batch_size, cfg.gradient_accumulation_steps) == (2, 8)
    assert cfg.runtime_config.snapshot() == config().runtime_config.snapshot()
    assert not hasattr(wrap, "_fork_loader_rows")
    decision, *_ = plan(config(), table, monkeypatch, **{mba.ENV_MIN_GAIN: "0.02"})
    assert decision.candidate.batch == 8


def test_out_of_memory_means_does_not_fit_and_other_failures_keep_the_configured_values(monkeypatch):
    table = {(2, True): (1.0, 20 * GIB), (4, True): (0.7, 10 * GIB)}  # B=8 raises out of memory
    decision, fake, log, _ = plan(config(), table, monkeypatch)
    assert decision.candidate.batch == 4 and [b["batch"] for b in fake.built] == [2, 4, 8]
    assert any("B=8/GA=2/recompute=on: out of memory" in line for line in log.lines)
    cfg = config()
    decision, fake, log, wrap = plan(cfg, table, monkeypatch, fail_at=(4, True))
    assert decision.failed and decision.candidate.k == 1 and "probe failed" in decision.reason
    assert cfg.per_device_train_batch_size == 2 and cfg.runtime_config.snapshot() == config().runtime_config.snapshot()
    decision, fake, _, _ = plan(config(), {}, monkeypatch)  # even the configured split does not fit
    assert decision.candidate.k == 1 and len(fake.built) == 1


def test_probe_steps_and_limits(monkeypatch):
    table = {(b, True): (1.0 / b, 20 * GIB) for b in (2, 4, 8, 16)}
    decision, fake, *_ = plan(config(), table, monkeypatch, **{mba.ENV_MAX_PROBES: "2"})
    assert len(fake.built) == 2 and decision.candidate.batch == 4
    with pytest.raises(ValueError):
        plan(config(), table, monkeypatch, **{mba.ENV_STEPS: "1"})  # one step is the untimed one
    decision, *_ = plan(config(), table, monkeypatch, **{mba.ENV_MARGIN: str(21 * 1024)})
    assert decision.candidate.k == 1 and decision.reason == "no candidate keeps the margin"


def test_the_switch_off_and_the_blockers_build_nothing(monkeypatch):
    cfg = config()
    clock = Clock()
    fake = FakeSurogate({}, clock)
    assert mba.plan_micro_batch(wrapper(), cfg, Log(), surogate=fake, env={}) is None and fake.built == []


def test_a_probe_makes_the_evaluation_captures_keep_to_the_fp8_cache_decision(monkeypatch):
    table = {(b, True): (1.0 / b, 20 * GIB) for b in (2, 4, 8, 16)}
    plan(config(), table, monkeypatch)
    assert os.environ[ra.ENV_CACHE_STRICT] == "1"
    plan(config(gradient_accumulation_steps=1), table, monkeypatch)
    assert ra.ENV_CACHE_STRICT not in os.environ  # nothing probed


def test_cpu_training_with_resident_gradients_keeps_the_split(monkeypatch):
    # T121 sizes its accumulators from the free memory at the first GA > 1 step, the probes' included.
    table = {(b, True): (1.0 / b, 20 * GIB) for b in (2, 4, 8, 16)}
    for value in ("auto", "4"):
        decision, fake, *_ = plan(config(cpu_training=True), table, monkeypatch, SUROGATE_FORK_CPU_GRAD_RESIDENT=value)
        assert decision.candidate.k == 1 and "SUROGATE_FORK_CPU_GRAD_RESIDENT" in decision.reason and fake.built == []
    for value, cpu in (("0", True), ("auto", False)):
        decision, fake, *_ = plan(config(cpu_training=cpu), table, monkeypatch, SUROGATE_FORK_CPU_GRAD_RESIDENT=value)
        assert decision.candidate.k > 1 and fake.built


def test_kept_attention_keeps_the_split(monkeypatch):
    # T117 keeps slots down to its margin (T100's default) where attention runs eagerly, and nothing in the probes'
    # captured forward (their rows have no document boundaries): the probes would not measure the run.
    table = {(b, True): (1.0 / b, 20 * GIB) for b in (2, 4, 8, 16)}
    for value, seq in (("auto", 8192), ("4096", 4096), ("64", 64)):
        decision, fake, *_ = plan(config(sequence_len=seq, trainer_seq_len=seq), table, monkeypatch,
                                  SUROGATE_FORK_KEEP_ATTENTION=value)
        assert decision.candidate.k == 1 and "SUROGATE_FORK_KEEP_ATTENTION" in decision.reason and fake.built == []
    # inert: off, rows shorter than the switch's length, recompute off, a full fine-tune (T117 keeps nothing there)
    for value, seq, recompute, lora in (("0", 8192, True, True), ("", 8192, True, True), ("auto", 4096, True, True),
                                        ("auto", 8192, False, True), ("auto", 8192, True, False)):
        cfg = config(sequence_len=seq, trainer_seq_len=seq, recompute=recompute, lora=lora)
        assert not any("KEEP_ATTENTION" in r for r in mba.blockers(cfg, {"SUROGATE_FORK_KEEP_ATTENTION": value}))


def test_an_explicit_document_cap_keeps_the_split_of_a_packed_graph_run(monkeypatch):
    # A k-fold micro-batch carries k times the documents of a packed micro-step; the probes' rows carry none, so
    # they cannot see train_step_graphed refuse an explicit SUROGATE_OUTER_CAPTURE_MAX_DOCS at the first step.
    table = {(b, True): (1.0 / b, 20 * GIB) for b in (2, 4, 8, 16)}
    for packing in (dict(sample_packing=True), dict(row_packing=True)):
        decision, fake, *_ = plan(config(use_cuda_graphs=True, **packing), table, monkeypatch,
                                  SUROGATE_OUTER_CAPTURE_MAX_DOCS="64")
        assert decision.candidate.k == 1 and "SUROGATE_OUTER_CAPTURE_MAX_DOCS" in decision.reason and fake.built == []
    # inert: no explicit cap, graphs off, no packing, doc_masking off
    for env, overrides in (({}, dict(use_cuda_graphs=True, sample_packing=True)),
                           ({"SUROGATE_OUTER_CAPTURE_MAX_DOCS": "64"}, dict(use_cuda_graphs=False, sample_packing=True)),
                           ({"SUROGATE_OUTER_CAPTURE_MAX_DOCS": "64"}, dict(use_cuda_graphs=True, sample_packing=False,
                                                                           row_packing=False)),
                           ({"SUROGATE_OUTER_CAPTURE_MAX_DOCS": "64"},
                            dict(use_cuda_graphs=True, sample_packing=True, doc_masking=False))):
        doc_masking = overrides.pop("doc_masking", True)
        cfg = config(**overrides)
        cfg.runtime_config.doc_masking = doc_masking
        assert not any("MAX_DOCS" in r for r in mba.blockers(cfg, env)), (env, overrides)


def test_kept_projections_keep_the_split(monkeypatch):
    # T130 plans and allocates its slots down to its margin (T100's default) before the probes' first forward.
    table = {(b, True): (1.0 / b, 20 * GIB) for b in (2, 4, 8, 16)}
    for value in ("1", "on"):
        decision, fake, *_ = plan(config(), table, monkeypatch, SUROGATE_FORK_KEEP_GEMM=value)
        assert decision.candidate.k == 1 and "SUROGATE_FORK_KEEP_GEMM" in decision.reason and fake.built == []
    # inert: off or unset, recompute off, a full fine-tune (T130 is off without LoRA)
    for value, recompute, lora in (("0", True, True), ("off", True, True), ("", True, True), ("1", False, True),
                                   ("1", True, False)):
        cfg = config(recompute=recompute, lora=lora)
        assert not any("KEEP_GEMM" in r for r in mba.blockers(cfg, {"SUROGATE_FORK_KEEP_GEMM": value}))
    # inert where keep_gemm.h RunFacts keep T130 off: FP8/FP4 forward recipes (fp8_hybrid also carries the delayed
    # scaling), a weight manager from offload_master or shard_weights; QLoRA builds no weight manager
    for override in (dict(recipe="fp8_hybrid"), dict(recipe="nvfp4"), dict(offload_master=True),
                     dict(shard_weights=True)):
        cfg = config(**override)
        assert not any("KEEP_GEMM" in r for r in mba.blockers(cfg, {"SUROGATE_FORK_KEEP_GEMM": "1"})), override
    for override in (dict(recipe=None), dict(qlora_fp8=True, offload_master=True)):
        cfg = config(**override)
        assert any("KEEP_GEMM" in r for r in mba.blockers(cfg, {"SUROGATE_FORK_KEEP_GEMM": "1"})), override


def test_kept_gdn_keeps_the_split(monkeypatch):
    # T133 allocates its slots down to its margin (T100's default) at the first training forward, a probe's included.
    table = {(b, True): (1.0 / b, 20 * GIB) for b in (2, 4, 8, 16)}
    for value in ("1", "on"):
        decision, fake, *_ = plan(config(), table, monkeypatch, SUROGATE_FORK_GDN_KEEP=value, SUROGATE_GDN_VARLEN="1")
        assert decision.candidate.k == 1 and "SUROGATE_FORK_GDN_KEEP" in decision.reason and fake.built == []
    # inert: off, T102 off (nothing is kept without its plan), a full fine-tune (T133 is off without LoRA)
    for value, varlen, lora in (("0", "1", True), ("", "1", True), ("1", "0", True), ("1", "", True), ("1", "1", False)):
        env = {"SUROGATE_FORK_GDN_KEEP": value, "SUROGATE_GDN_VARLEN": varlen}
        assert not any("GDN_KEEP" in r for r in mba.blockers(config(lora=lora), env))


@pytest.mark.parametrize("override, text", [
    (dict(gradient_accumulation_steps=1), "nothing to trade"),
    (dict(parallelism="dispatch_pp"), "dispatch_pp"),
    (dict(distillation=object()), "distillation"),
    (dict(train_vision=True), "train_vision"),
    (dict(sequence_chunks=2), "sequence_chunks"),
    (dict(long_context=True), "long_context"),
    (dict(model_info=SimpleNamespace(model_name="m", quant_info=None, is_moe_model=True)), "router_aux_loss_coef"),
    (dict(model_info=SimpleNamespace(model_name="m", quant_info=None, is_moe_model=True), router_aux_loss_coef=0.01,
          router_z_loss_coef=0.001), "router_aux_loss_coef not 0"),
    (dict(model_info=SimpleNamespace(model_name="m", quant_info=None, is_moe_model=True), router_aux_loss_coef=0.0),
     "router_z_loss_coef"),
])
def test_uncovered_settings_keep_the_configured_split(monkeypatch, override, text):
    cfg = config(**override)
    accum = cfg.gradient_accumulation_steps
    decision, fake, log, _ = plan(cfg, {(2, True): (1.0, 20 * GIB)}, monkeypatch)
    assert fake.built == [] and decision.candidate.k == 1 and text in decision.reason
    assert cfg.gradient_accumulation_steps == accum and log.lines[0].startswith("[micro-batch] keeps")


def moe_config(**overrides):
    moe = SimpleNamespace(model_name="m", quant_info=None, is_moe_model=True)
    cfg = config(model_info=moe, router_aux_loss_coef=0.0, router_z_loss_coef=0.001, **overrides)
    cfg.runtime_config.router_aux_loss_coef, cfg.runtime_config.router_z_loss_coef = 0.0, 0.001  # as sft_config sets
    return cfg


def test_moe_router_coefficients_follow_the_micro_step_count(monkeypatch):
    cfg = moe_config()
    table = {(2, True): (1.0, 20 * GIB), (4, True): (0.9, 20 * GIB), (8, True): (0.5, 20 * GIB),
             (16, True): (0.6, 20 * GIB)}
    decision, fake, _, _ = plan(cfg, table, monkeypatch)
    seen = [c for b in fake.built for c in (b["router_aux_loss_coef"], b["router_z_loss_coef"])]
    assert seen == pytest.approx([0.0, 0.001, 0.0, 0.002, 0.0, 0.004, 0.0, 0.008])
    assert decision.candidate.batch == 8
    assert (cfg.runtime_config.router_aux_loss_coef, cfg.runtime_config.router_z_loss_coef) == pytest.approx((0.0, 0.004))


def test_a_kept_split_runs_with_the_configured_options_after_larger_probes(monkeypatch):
    # The larger splits are probed (each writes its own chunk counts and coefficients), then lose on the gain: the run
    # must see the configured values, whatever the probes left behind.
    cfg = moe_config(lmhead_chunks=8, attn_bwd_chunks=2)
    before = cfg.runtime_config.snapshot()
    table = {(2, True): (1.00, 20 * GIB), (4, True): (0.99, 12 * GIB), (8, True): (0.98, 8 * GIB)}
    decision, fake, _, wrap = plan(cfg, table, monkeypatch)
    assert decision.candidate.k == 1 and [b["batch"] for b in fake.built] == [2, 4, 8, 16]
    assert [b["lmhead_chunks"] for b in fake.built][:3] == [8, 16, 32]
    assert cfg.runtime_config.snapshot() == before
    assert (cfg.lmhead_chunks, cfg.attn_bwd_chunks, cfg.per_device_train_batch_size) == (8, 2, 2)
    assert not hasattr(wrap, "_fork_loader_rows")


def test_every_probe_puts_the_shared_options_back(monkeypatch):
    # measure() itself, so this does not lean on apply() writing every field afterwards.
    cfg = moe_config(lmhead_chunks=8, attn_bwd_chunks=2)
    before = cfg.runtime_config.snapshot()
    clock = Clock()
    monkeypatch.setattr(mba, "time", clock)
    fake = FakeSurogate({(8, False): (0.5, 20 * GIB)}, clock)
    probe = mba.measure(fake, cfg, mba.Candidate(4, 8, 2, False), 3)
    assert probe.error is None and fake.built[0]["lmhead_chunks"] == 32 and fake.built[0]["recompute"] == "false"
    assert cfg.runtime_config.snapshot() == before
    failed = mba.measure(fake, cfg, mba.Candidate(2, 4, 4, True), 3)  # not in the table: out of memory
    assert failed.oom and cfg.runtime_config.snapshot() == before


def test_the_first_step_is_not_timed_even_when_it_is_the_fastest(monkeypatch):
    table = {(2, True): (1.0, 20 * GIB), (4, True): (0.9, 20 * GIB)}
    decision, *_ = plan(config(gradient_accumulation_steps=2), table, monkeypatch, first=0.1)
    assert [p.step_s for p in decision.probes] == pytest.approx([1.0, 0.9])


def test_the_margin_variable_is_named_in_its_error(monkeypatch):
    with pytest.raises(ValueError, match=mba.ENV_MARGIN):
        mba.margin_bytes(CARD, "-1")
    assert mba.margin_bytes(CARD, "512") == 512 << 20 and mba.margin_bytes(CARD, None) == ra.margin_bytes(CARD)
    table = {(2, True): (1.0, 20 * GIB)}
    with pytest.raises(ValueError, match=mba.ENV_MARGIN):
        plan(config(), table, monkeypatch, **{mba.ENV_MARGIN: "-1"})


# -- another attempt with the same config (surogate/train/sft.py train_with_oom_recovery) --------------------------


def oom_retry(cfg):
    """train_with_oom_recovery's adjustment of the config it reuses for the next attempt."""
    batch, accum = cfg.per_device_train_batch_size, cfg.gradient_accumulation_steps
    if accum < 16 and batch > 1:
        cfg.per_device_train_batch_size, cfg.gradient_accumulation_steps = max(1, batch // 2), min(32, accum * 2)
    elif batch > 1:
        cfg.per_device_train_batch_size = max(1, batch // 2)


def attempt(cfg, table, monkeypatch, **kwargs):
    """One SurogateTrainerWrapper construction: prepare_attempt first, plan_micro_batch after the loaders."""
    log = Log()
    mba.prepare_attempt(cfg, log)
    decision, fake, plan_log, wrap = plan(cfg, table, monkeypatch, **kwargs)
    return decision, fake, log.lines + plan_log.lines, wrap


def test_another_attempt_after_a_planned_split_goes_back_to_the_configured_values(monkeypatch):
    cfg = moe_config(per_device_train_batch_size=2, gradient_accumulation_steps=4, lmhead_chunks=8,
                     attn_bwd_chunks=2)
    before = cfg.runtime_config.snapshot()
    table = {(2, True): (1.0, 20 * GIB), (4, True): (0.8, 12 * GIB), (8, True): (0.7, 8 * GIB)}
    d1, fake, _, _ = attempt(cfg, table, monkeypatch)
    assert d1.candidate.batch == 8 and (cfg.lmhead_chunks, cfg.attn_bwd_chunks) == (32, 8)
    assert cfg.runtime_config.router_z_loss_coef == pytest.approx(0.004)
    oom_retry(cfg)  # the real run ran out of memory at B=8: sft.py asks for B=4/GA=2 from the planned values
    d2, fake, lines, wrap = attempt(cfg, table, monkeypatch)
    assert fake.built == [] and d2.candidate.k == 1 and "another attempt" in d2.reason
    assert (cfg.per_device_train_batch_size, cfg.gradient_accumulation_steps) == (2, 4)
    assert (cfg.lmhead_chunks, cfg.attn_bwd_chunks) == (8, 2) and cfg.runtime_config.snapshot() == before
    assert cfg.per_device_train_batch_size % cfg.runtime_config.attn_bwd_chunks == 0
    assert not hasattr(wrap, "_fork_loader_rows")
    assert lines[0].startswith("[micro-batch] another attempt with the same config (B=4/GA=2 asked): back to the "
                               "configured B=2/GA=4")
    # From here on it is upstream's recovery of the configured split.
    oom_retry(cfg)
    _, fake, lines, _ = attempt(cfg, table, monkeypatch)
    assert fake.built == [] and lines == []
    assert (cfg.per_device_train_batch_size, cfg.gradient_accumulation_steps) == (1, 8)
    assert cfg.runtime_config.snapshot() == before


def test_a_planned_run_that_keeps_running_out_of_memory_does_not_replan(monkeypatch):
    cfg = config(per_device_train_batch_size=2, gradient_accumulation_steps=4)
    table = {(2, True): (1.0, 20 * GIB), (4, True): (0.8, 12 * GIB), (8, True): (0.7, 8 * GIB)}
    used, probes = [], 0
    for _ in range(3):
        _, fake, _, _ = attempt(cfg, table, monkeypatch)
        probes += len(fake.built)
        used.append((cfg.per_device_train_batch_size, cfg.gradient_accumulation_steps))
        oom_retry(cfg)  # every real attempt runs out of memory
    assert used == [(8, 1), (2, 4), (1, 8)] and probes == 3


def test_another_attempt_after_a_kept_split_runs_upstreams_halving(monkeypatch):
    cfg = config(per_device_train_batch_size=4, gradient_accumulation_steps=4, lmhead_chunks=8)
    table = {(4, True): (1.0, 20 * GIB), (8, True): (0.99, 12 * GIB), (16, True): (0.98, 8 * GIB)}
    d1, *_ = attempt(cfg, table, monkeypatch)
    assert d1.candidate.k == 1
    oom_retry(cfg)
    d2, fake, lines, _ = attempt(cfg, table, monkeypatch)
    assert fake.built == [] and (cfg.per_device_train_batch_size, cfg.gradient_accumulation_steps) == (2, 8)
    assert cfg.lmhead_chunks == cfg.runtime_config.lmhead_chunks == 8
    assert lines[0] == ("[micro-batch] another attempt with the same config: B=2/GA=8 as asked; "
                        "SUROGATE_FORK_MICRO_BATCH stays off for this run")


def test_another_attempt_hands_recompute_auto_back_to_t93(monkeypatch):
    cfg = config(fork_recompute_auto=True, recompute=True)
    table = {(2, True): (1.00, 20 * GIB), (4, True): (0.92, 14 * GIB), (2, False): (0.78, 9 * GIB),
             (4, False): (0.74, 1.5 * GIB)}
    d1, *_ = attempt(cfg, table, monkeypatch)
    assert d1.candidate.recompute is False and cfg.fork_recompute_auto is False
    oom_retry(cfg)
    attempt(cfg, table, monkeypatch)
    assert cfg.fork_recompute_auto is True and cfg.recompute is True and cfg.runtime_config.recompute == "true"


def test_a_blocked_plan_still_stays_off_for_another_attempt(monkeypatch):
    # GA=1 blocks the first plan; sft.py's halving gives GA=2, which must not be planned back to the B that failed.
    cfg = config(per_device_train_batch_size=8, gradient_accumulation_steps=1)
    table = {(4, True): (1.0, 20 * GIB), (8, True): (0.5, 20 * GIB)}
    attempt(cfg, table, monkeypatch)
    oom_retry(cfg)
    _, fake, _, _ = attempt(cfg, table, monkeypatch)
    assert fake.built == [] and (cfg.per_device_train_batch_size, cfg.gradient_accumulation_steps) == (4, 2)


def test_the_attempt_state_is_not_an_attribute_of_the_config(monkeypatch):
    # reporter.py logs vars(config) as run options and distributed.py serialises config.__dict__.
    cfg = config()
    names = set(vars(cfg))
    attempt(cfg, {(2, True): (1.0, 20 * GIB), (4, True): (0.5, 20 * GIB)}, monkeypatch)
    assert set(vars(cfg)) == names



# -- together with T93's recompute: auto ---------------------------------------------------------------------------


def test_joint_decision_compares_by_time_not_memory(monkeypatch):
    # Recompute off at B=2 (fits, fastest) beats recompute on at B=8 (more rows, but replaying).
    cfg = config(fork_recompute_auto=True)
    table = {(2, True): (1.00, 20 * GIB), (4, True): (0.92, 14 * GIB), (8, True): (0.88, 8 * GIB),
             (16, True): (0.86, 1 * GIB), (2, False): (0.78, 9 * GIB), (4, False): (0.74, 1.5 * GIB)}
    decision, fake, log, _ = plan(cfg, table, monkeypatch)
    probed = [(b["batch"], b["recompute"]) for b in fake.built]
    # On: 2, 4, 8, 16 (16 misfits). Off: only up to the largest split that fit with recompute on, and it stops at
    # the first misfit (B=4 off is below the margin), so B=8 off is never built.
    assert probed == [(2, "true"), (4, "true"), (8, "true"), (16, "true"), (2, "false"), (4, "false")]
    assert decision.candidate == mba.Candidate(1, 2, 8, False)
    assert cfg.recompute is False and cfg.runtime_config.recompute == "false"
    assert cfg.per_device_train_batch_size == 2 and cfg.fork_recompute_auto is False
    assert log.lines[-1].startswith("[recompute: auto] recompute=false: decided with SUROGATE_FORK_MICRO_BATCH=auto")
    # T93's planner has nothing left to do and builds nothing.
    assert ra.plan_recompute(cfg, Log(), surogate=FakeSurogate({}, Clock())) is None


def test_joint_decision_takes_a_larger_split_with_recompute_when_that_is_faster(monkeypatch):
    cfg = config(fork_recompute_auto=True)
    table = {(2, True): (1.00, 20 * GIB), (4, True): (0.80, 14 * GIB), (8, True): (0.70, 8 * GIB),
             (2, False): (0.85, 9 * GIB), (4, False): (0.75, 4 * GIB), (8, False): (0.72, 3 * GIB)}
    decision, fake, _, _ = plan(cfg, table, monkeypatch)
    assert decision.candidate == mba.Candidate(4, 8, 2, True)
    assert cfg.recompute is True and cfg.runtime_config.recompute == "true"


def test_joint_decision_respects_t93_blockers(monkeypatch):
    cfg = config(fork_recompute_auto=True, offload_saved_tensors=True)
    table = {(2, True): (1.0, 20 * GIB), (4, True): (0.8, 14 * GIB), (2, False): (0.1, 20 * GIB)}
    decision, fake, log, _ = plan(cfg, table, monkeypatch)
    assert all(b["recompute"] == "true" for b in fake.built) and decision.candidate.recompute is True
    assert "recompute off not probed: offload_saved_tensors" in log.lines[-2]


def test_a_failed_joint_probe_keeps_the_split_and_chooses_recompute_true(monkeypatch):
    cfg = config(fork_recompute_auto=True)
    table = {(2, True): (1.0, 20 * GIB), (4, True): (0.8, 14 * GIB)}
    decision, _, _, _ = plan(cfg, table, monkeypatch, fail_at=(4, True))
    assert decision.failed and cfg.recompute is True and cfg.runtime_config.recompute == "true"
    assert cfg.fork_recompute_auto is False and cfg.per_device_train_batch_size == 2


def test_blocked_planner_leaves_recompute_auto_to_t93(monkeypatch):
    cfg = config(fork_recompute_auto=True, gradient_accumulation_steps=1)
    decision, fake, _, _ = plan(cfg, {}, monkeypatch)
    assert fake.built == [] and cfg.fork_recompute_auto is True


# -- the data path ---------------------------------------------------------------------------------------------------


class RecordingLoader:
    """Records the calls; ``has_next`` answers from a script (True when it runs out)."""

    def __init__(self, answers=()):
        self.calls, self.answers = [], list(answers)

    def has_next(self, n=1):
        self.calls.append(("has_next", n))
        return self.answers.pop(0) if self.answers else True

    def advance_epoch(self):
        self.calls.append(("advance_epoch",))

    def load_batch(self, inputs, targets, positions, *sidecars):
        assert inputs.shape == targets.shape == positions.shape
        self.calls.append(("load", inputs.shape[0], len(sidecars)))
        inputs[:] = len(self.calls)


def test_load_rows_reads_one_configured_chunk_at_a_time():
    arrays = [np.zeros((8, 4), dtype=np.int32) for _ in range(3)]
    loader = RecordingLoader()
    mba.load_rows(SimpleNamespace(train_loader=loader), *arrays)  # no plan: one upstream call
    assert loader.calls == [("load", 8, 0)]
    loader = RecordingLoader([True, False, True])
    mba.load_rows(SimpleNamespace(train_loader=loader, _fork_loader_rows=2), *arrays)
    # The caller's check covers the first chunk; each later chunk gets the configured loop's check.
    assert loader.calls == [("load", 2, 0), ("has_next", 1), ("load", 2, 0), ("has_next", 1), ("advance_epoch",),
                            ("load", 2, 0), ("has_next", 1), ("load", 2, 0)]
    assert [int(arrays[0][r, 0]) for r in range(0, 8, 2)] == [1, 3, 6, 8]  # each chunk landed in its own rows
    loader = RecordingLoader()
    mba.load_rows(SimpleNamespace(train_loader=loader, _fork_loader_rows=8), *arrays)
    assert loader.calls == [("load", 8, 0)]


def test_the_trainer_loop_issues_the_calls_the_host_check_models():
    """The host program's configured()/planned() loops are these statements of trainer.py."""
    text = (REPO / "surogate/train/trainer.py").read_text(encoding="utf-8")
    loop = text[text.index("    def run_training_loop(self"):]
    assert ("_batches_per_step = self._dpp_chunks if self._dispatch_pp else self.total_batch_size // self.chunk_size\n"
            "            if not self.train_loader.has_next(_batches_per_step):\n"
            "                self.train_loader.advance_epoch()\n") in loop
    full_step = ("                for micro_step in range(self.config.gradient_accumulation_steps):\n"
                 "                    if not self.train_loader.has_next():\n"
                 "                        self.train_loader.advance_epoch()\n"
                 "                    start = micro_step * chunk\n"
                 "                    end = start + chunk\n"
                 "                    self._load_training_microbatch(in_tokens[start:end], out_tokens[start:end], "
                 "pos_ids[start:end])\n")
    assert full_step in loop
    packed = text[text.index("    def _load_packed_step("):text.index("    def _kd_step(")]
    assert "            if not self.train_loader.has_next():\n                self.train_loader.advance_epoch()\n" \
           "            self._load_training_microbatch(in_tokens[:chunk]" in packed
    # The loaders are built before the planner with the configured unit; the chunk size is never recomputed.
    init = text[text.index("        self.chunk_size = "):text.index("plan_micro_batch(self, config, logger, eval_files)")]
    assert "self.chunk_size = config.per_device_train_batch_size * config.sequence_len * config.gpus" in init
    assert "_surogate.DataLoader(train_files, self.chunk_size, seed=config.train_seed)" in init
    assert text.count("self.chunk_size =") == 1
    # The binding's has_next() checks one chunk; load_batch reads nelem / chunk tokens chunks in a row.
    binding = (REPO / "csrc/src/binding/binding.cpp").read_text(encoding="utf-8")
    assert 'nb::arg("chunks") = 1,' in binding
    loader = (REPO / "csrc/src/runtime/training/dataloader.cpp").read_text(encoding="utf-8")
    assert "int batch_size = div_exact((int)inputs.nelem(), mSeqLen);" in loader


HOST = REPO / "fork/native/tests/host"
HOST_CHECKS = [
    "planned_split_reads_the_configured_rows_in_order_over_files_and_epochs",
    "resume_under_another_split_continues_at_the_same_row",
    "negative_control_one_load_per_micro_batch_runs_past_an_epoch_end",
    "negative_control_step_check_in_micro_steps_reads_other_rows",
    "negative_control_loader_with_the_planned_unit_reads_another_order",
]


@pytest.fixture(scope="module")
def host_checks(tmp_path_factory):
    from test_cpu_adamw_checkpoint import _cuda_home, _cudart_dir, _header_dirs

    cuda, headers = _cuda_home(), _header_dirs()
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    if cuda is None or headers is None or compiler is None:
        pytest.skip(f"the T100 host checks need a C++20 compiler, the CUDA headers and libcudart, and the fmt and "
                    f"nlohmann_json headers; found compiler={compiler}, CUDA_HOME={cuda}, headers={headers}")
    build = tmp_path_factory.mktemp("t100-host")
    flags = ["-std=c++20", "-O1", "-DFMT_HEADER_ONLY", f"-I{REPO / 'fork/native/include'}", f"-I{REPO / 'csrc/src'}",
             "-isystem", str(cuda / "include")]
    for directory in headers:
        flags += ["-isystem", str(directory)]
    sources = [HOST / "micro_batch_loader_check.cpp", HOST / "stubs.cpp",
               *(REPO / "csrc/src" / s for s in ("runtime/training/dataloader.cpp", "utilities/tensor.cpp",
                                                 "utilities/dtype.cpp", "utilities/utils.cpp"))]
    objects = []
    for source in sources:  # one at a time: the CPU lane runs other compiles beside this one
        obj = build / f"{source.stem}.o"
        result = subprocess.run([compiler, *flags, "-c", str(source), "-o", str(obj)], capture_output=True, text=True)
        assert result.returncode == 0, f"compiling {source.relative_to(REPO)} failed:\n{result.stderr[-4000:]}"
        objects.append(str(obj))
    lib = _cudart_dir(cuda)
    binary = build / "micro_batch_loader_check"
    result = subprocess.run([compiler, *objects, f"-L{lib}", "-lcudart", f"-Wl,-rpath,{lib}", "-o", str(binary)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-4000:]
    files = build / "files"
    files.mkdir()
    result = subprocess.run([str(binary), str(files)], capture_output=True, text=True, timeout=120)
    outcomes = {}
    for line in result.stdout.splitlines():
        if line.startswith("ok "):
            outcomes[line[3:]] = ""
        elif line.startswith("FAIL "):
            name, _, why = line[5:].partition(": ")
            outcomes[name] = why or "failed"
    assert result.returncode == sum(1 for why in outcomes.values() if why), (result.stdout, result.stderr)
    return outcomes


def test_the_host_program_runs_exactly_the_listed_checks(host_checks):
    assert list(host_checks) == HOST_CHECKS


@pytest.mark.parametrize("name", HOST_CHECKS)
def test_host_check(host_checks, name):
    assert host_checks.get(name) == "", host_checks.get(name, "not run")


# -- loss scaling, from the code ------------------------------------------------------------------------------------


def test_the_gradient_is_normalised_by_the_step_token_count():
    """Every split divides the summed gradient by the same count: ValidTokenCount, else B*T*GA*world."""
    norm = (REPO / "csrc/src/kernels/global_norm.cu").read_text(encoding="utf-8")
    assert "token_scale = reduction_scale / static_cast<float>(valid);" in norm
    head = (REPO / "csrc/src/runtime/ops/fused_lm_head_loss.cpp").read_text(encoding="utf-8")
    assert "// dloss = 1.0 means each valid token contributes equally to the gradient sum." in head
    model = (REPO / "csrc/src/runtime/dsl/dsl_model.cpp").read_text(encoding="utf-8")
    assert ("float total_tokens = static_cast<float>(rs.B) * static_cast<float>(rs.T) *\n"
            "                         static_cast<float>(std::max(1, rs.GradAccumSteps)) *") in model
    cpu = (REPO / "csrc/src/runtime/optimizers/adamw_8bit_optimizer.cpp").read_text(encoding="utf-8")
    assert "token_scale = 1.0f / static_cast<float>(valid_tokens);" in cpu
    assert ("static_cast<float>(rs.B) * static_cast<float>(rs.T) * static_cast<float>(std::max(1, rs.GradAccumSteps));"
            in cpu)
    executor = (REPO / "csrc/src/runtime/executor/graph_executor.cpp").read_text(encoding="utf-8")
    assert "rs.GradAccumSteps = std::max(1, request.grad_accum_steps);" in executor
    # B*T*GA is the same product for every split the planner considers.
    assert {b * 64 * a for _, b, a in mba.splits(2, 8)} == {2 * 64 * 8}


MOE = REPO / "csrc/src/kernels/moe/moe_losses.cu"


def router_grad(logits, experts, aux_coef, z_coef, top_k):
    """moe_router_regularization_logits_backward_kernel and moe_expert_fractions_kernel in fp64, one micro-step."""
    n, e = logits.shape
    fractions = np.bincount(experts.ravel(), minlength=e) / (n * top_k)
    z = logits - logits.max(axis=1, keepdims=True)
    prob = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    lse = logits.max(axis=1) + np.log(np.exp(z).sum(axis=1))
    aux_dot = (prob * fractions).sum(axis=1, keepdims=True)
    aux = aux_coef * e / n * prob * (fractions - aux_dot)
    zl = (z_coef * 2.0 * lse / n)[:, None] * prob
    return aux, zl


def test_router_loss_gradients_fp64():
    text = MOE.read_text(encoding="utf-8")
    for line in ("const float inv_tokens = num_tokens > 0 ? 1.0f / static_cast<float>(num_tokens) : 0.0f;",
                 "const float aux_scale = aux_loss_coef * static_cast<float>(num_experts) * inv_tokens;",
                 "const float z_scale = z_loss_coef * 2.0f * logsumexp * inv_tokens;",
                 "const float d_aux = aux_scale * prob * (expert_fractions[e] - aux_dot);",
                 "const float aux_dot = smem[1] / row_sum;",
                 "const int total_assignments = num_tokens * top_k;",
                 "const float inv_total = total_assignments > 0 ? 1.0f / static_cast<float>(total_assignments) : 0.0f;"):
        assert line in text, line
    rng = np.random.default_rng(3)
    n0, k, e, top_k = 96, 4, 16, 2
    logits = rng.normal(size=(n0 * k, e))
    experts = np.argsort(-logits + rng.normal(scale=2.0, size=logits.shape), axis=1)[:, :top_k]
    c_aux, c_z = 0.01, 0.001
    # Configured: k micro-steps of n0 tokens, the gradients summed (the optimizer then divides by the token count).
    parts = [router_grad(logits[i * n0:(i + 1) * n0], experts[i * n0:(i + 1) * n0], c_aux, c_z, top_k)
             for i in range(k)]
    aux_cfg = np.concatenate([p[0] for p in parts])
    z_cfg = np.concatenate([p[1] for p in parts])
    # Planned: one micro-step of k*n0 tokens with both coefficients times k (runtime_values).
    aux_plan, z_plan = router_grad(logits, experts, c_aux * k, c_z * k, top_k)
    np.testing.assert_allclose(z_plan, z_cfg, rtol=1e-12, atol=0)
    # Without the factor the z-loss would weigh 1/k as much.
    np.testing.assert_allclose(router_grad(logits, experts, c_aux, c_z, top_k)[1] * k, z_cfg, rtol=1e-12)
    # The aux gradient differs: the fractions are the larger micro-step's mean. Not a rounding-sized difference: the
    # planned gradient is about as far from the configured one as the configured one is from zero, so the planner
    # blocks MoE unless router_aux_loss_coef is 0.
    assert np.linalg.norm(aux_plan - aux_cfg) > 0.5 * np.linalg.norm(aux_cfg)
    # ... and is the same when every sub-batch has the same fractions (here: the same tokens k times).
    same = np.tile(logits[:n0], (k, 1)), np.tile(experts[:n0], (k, 1))
    parts = [router_grad(same[0][:n0], same[1][:n0], c_aux, c_z, top_k) for _ in range(k)]
    np.testing.assert_allclose(router_grad(*same, c_aux * k, c_z * k, top_k)[0],
                               np.concatenate([p[0] for p in parts]), rtol=1e-12, atol=1e-18)


@pytest.mark.parametrize("k, low, high", [(4, 0.85, 0.87), (2, 0.66, 0.68)])
def test_router_aux_gradient_of_another_split(k, low, high):
    """The figure performance.md gives: E=128, top-8, 4096 tokens per configured micro-step, GA=4, random logits."""
    e, top, n0, accum = 128, 8, 4096, 4
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(n0 * accum, e))
    experts = np.argsort(-logits, axis=1)[:, :top]
    configured = np.concatenate([router_grad(logits[i * n0:(i + 1) * n0], experts[i * n0:(i + 1) * n0], 0.01, 0.0, top)[0]
                                 for i in range(accum)])
    rows = n0 * k
    planned = np.concatenate([router_grad(logits[j * rows:(j + 1) * rows], experts[j * rows:(j + 1) * rows], 0.01 * k,
                                          0.0, top)[0] for j in range(accum // k)])
    ratio = np.linalg.norm(planned - configured) / np.linalg.norm(configured)
    assert low < ratio < high, ratio


def test_lora_dropout_masks_follow_the_micro_step():
    text = (REPO / "csrc/src/runtime/ops/moe_grouped_gemm_gate_up.cpp").read_text(encoding="utf-8")
    assert "static_cast<unsigned int>(mLoRARunState->micro_step) * 10000u;" in text


# -- T101 -----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("cpu, accum, free, env, warned", [
    (True, 4, 6 * GIB, {}, True),
    (True, 4, 1 * GIB, {}, False),  # below the margin: nothing to gain
    (True, 1, 20 * GIB, {}, False),
    (False, 4, 20 * GIB, {}, False),
    (True, 4, 20 * GIB, {mba.ENV: "auto"}, False),  # the planner already decided
    (True, 4, 1 * GIB, {mba.ENV_MARGIN: "512"}, True),
    # T121 holds the free memory down to about its margin and keeps the split under the planner: no advice
    (True, 4, 20 * GIB, {"SUROGATE_FORK_CPU_GRAD_RESIDENT": "auto"}, False),
    (True, 4, 20 * GIB, {"SUROGATE_FORK_CPU_GRAD_RESIDENT": "8"}, False),
    (True, 4, 6 * GIB, {"SUROGATE_FORK_CPU_GRAD_RESIDENT": "0"}, True),
])
def test_cpu_training_warning(cpu, accum, free, env, warned):
    trainer = SimpleNamespace(get_gpu_info=lambda: [SimpleNamespace(mem_free=free, mem_total=CARD)])
    wrap = SimpleNamespace(config=config(cpu_training=cpu, gradient_accumulation_steps=accum), trainer=trainer)
    log = Log()
    assert mba.warn_cpu_training_accumulation(wrap, log, env=env) is warned
    assert len(log.lines) == (1 if warned else 0)
    if warned:
        assert log.lines[0].startswith(f"[micro-batch] cpu_training with gradient_accumulation_steps={accum}:")
        assert "SUROGATE_FORK_MICRO_BATCH=auto" in log.lines[0]


@pytest.mark.parametrize("lora, says, not_says", [
    (True, "streams the base weights from the host again", "gradient"),
    (False, "repeats the weight and gradient transfers and adds its gradients to the host accumulation", "base weights"),
], ids=["lora", "full"])
def test_the_warning_names_what_repeats_in_each_mode(lora, says, not_says):
    # LoRA under cpu_training sets only offload_master (sft_config.py): no gradient D2H, no host accumulation.
    sft = (REPO / "surogate/core/config/sft_config.py").read_text(encoding="utf-8")
    assert "            if not self.lora:\n                # FFT: stream gradients to CPU + CPU optimizer\n" \
           "                self.offload_grads = True\n" in sft
    trainer = SimpleNamespace(get_gpu_info=lambda: [SimpleNamespace(mem_free=20 * GIB, mem_total=CARD)])
    wrap = SimpleNamespace(config=config(cpu_training=True, gradient_accumulation_steps=4, lora=lora), trainer=trainer)
    log = Log()
    assert mba.warn_cpu_training_accumulation(wrap, log, env={})
    text = log.lines[0].split("first step. ", 1)[1].split("; at the same", 1)[0]
    assert says in text and not_says not in text


def test_the_warning_never_recommends_a_planner_that_would_not_run():
    # whenever the warning fires, the planner it recommends would probe (blockers() says nothing for cpu_training)
    for env in ({}, {"SUROGATE_FORK_CPU_GRAD_RESIDENT": "auto"}, {"SUROGATE_FORK_CPU_GRAD_RESIDENT": "0"}):
        cfg = config(cpu_training=True, gradient_accumulation_steps=4)
        trainer = SimpleNamespace(get_gpu_info=lambda: [SimpleNamespace(mem_free=20 * GIB, mem_total=CARD)])
        warned = mba.warn_cpu_training_accumulation(SimpleNamespace(config=cfg, trainer=trainer), Log(), env=env)
        cpu_reasons = [r for r in mba.blockers(cfg, env) if "cpu_training" in r]
        assert warned != bool(cpu_reasons), env


def test_the_warning_survives_an_explicit_document_cap():
    # the T100 document-cap blocker belongs to blockers() alone; the warning once carried a copy that raised NameError
    cfg = config(cpu_training=True, gradient_accumulation_steps=2, use_cuda_graphs=True, sample_packing=True)
    cfg.runtime_config.doc_masking = True
    trainer = SimpleNamespace(get_gpu_info=lambda: [SimpleNamespace(mem_free=20 * GIB, mem_total=CARD)])
    env = {"SUROGATE_OUTER_CAPTURE_MAX_DOCS": "8"}
    assert mba.warn_cpu_training_accumulation(SimpleNamespace(config=cfg, trainer=trainer), Log(), env=env)
    assert any("SUROGATE_OUTER_CAPTURE_MAX_DOCS" in r for r in mba.blockers(cfg, env))


def test_the_warning_never_stops_training():
    def broken():
        raise RuntimeError("no GPU info")

    wrap = SimpleNamespace(config=config(cpu_training=True, gradient_accumulation_steps=4),
                           trainer=SimpleNamespace(get_gpu_info=broken))
    assert mba.warn_cpu_training_accumulation(wrap, Log(), env={}) is False


@pytest.mark.parametrize("margin", ["abc", "4GiB", "2048.5", "-1", "-5"])
def test_a_bad_margin_never_stops_training(margin):
    # Only the auto planner reads the margin at start-up; with it off, the first read is this hint after step 0.
    trainer = SimpleNamespace(get_gpu_info=lambda: [SimpleNamespace(mem_free=20 * GIB, mem_total=CARD)])
    wrap = SimpleNamespace(config=config(cpu_training=True, gradient_accumulation_steps=4), trainer=trainer)
    log = Log()
    assert mba.warn_cpu_training_accumulation(wrap, log, env={mba.ENV_MARGIN: margin}) is False
    assert len(log.lines) == 1 and mba.ENV_MARGIN in log.lines[0] and "no cpu_training accumulation hint" in log.lines[0]


# -- hooks ----------------------------------------------------------------------------------------------------------


def test_hooks_in_upstream_files():
    text = (REPO / "surogate/train/trainer.py").read_text(encoding="utf-8")
    hook = ("        # Fork ledger T100: SUROGATE_FORK_MICRO_BATCH=auto may trade accumulation for a larger micro-batch "
            "at the same\n"
            "        # B x GA (deciding recompute too when recompute: auto is on); the train loader keeps its configured "
            "unit.\n"
            "        from surogate._fork.micro_batch_auto import plan_micro_batch\n\n"
            "        plan_micro_batch(self, config, logger, eval_files)\n\n"
            "        # Fork ledger T93: `recompute: auto` measures a disposable recompute-off trainer first.\n")
    assert hook in text
    # After the loaders, the row packer and the step budget; before T93 and the first SurogateTrainer.
    at = text.index("plan_micro_batch(self, config, logger, eval_files)")
    assert text.index("self._row_packer = self._init_row_packing(train_files)") < at
    assert text.index("check_step_budget(") < at < text.index("plan_recompute(config, logger)")
    assert at < text.index("_surogate.SurogateTrainer(")
    assert text.count("plan_micro_batch(") == 1
    read = ("        # Fork ledger T100: a planned micro-batch is read in loader chunks of the configured size.\n"
            "        from surogate._fork.micro_batch_auto import load_rows\n\n"
            "        load_rows(self, inputs, targets, positions, *sidecars)\n")
    assert read in text and "self.train_loader.load_batch(" not in text
    warn = ("                self._maybe_shrink_stack_after_warmup()\n\n"
            "            # Build structured metrics for this step\n"
            "            step_time = time.time() - step_start\n"
            "            if step == self.start_step:\n"
            "                # Fork ledger T101: cpu_training accumulating while the card keeps memory free (after "
            "step_time).\n"
            "                from surogate._fork.micro_batch_auto import warn_cpu_training_accumulation\n\n"
            "                warn_cpu_training_accumulation(self, logger)\n")
    assert warn in text and text.count("warn_cpu_training_accumulation(self, logger)") == 1
    attempt_hook = ("    def __init__(self, config: SFTConfig, train_files: list[str], eval_files: list[str] | None = None):\n"
                    "        # Fork ledger T100: another attempt with the same config (sft.py's OOM recovery) undoes an "
                    "earlier plan.\n"
                    "        from surogate._fork.micro_batch_auto import prepare_attempt\n\n"
                    "        prepare_attempt(config, logger)\n"
                    "        self.config = config\n")
    assert attempt_hook in text and text.count("prepare_attempt(") == 1
    # sft.py retries with the config object the failed attempt used (what prepare_attempt undoes).
    sft = (REPO / "surogate/train/sft.py").read_text(encoding="utf-8")
    retry = sft[sft.index("    def train_with_oom_recovery("):]
    assert "trainer = SurogateTrainerWrapper(config=self.config, train_files=train_files, eval_files=eval_files)" in retry
    assert "                        new_batch_size = max(1, current_batch // 2)\n" \
           "                        new_grad_accum = min(32, current_grad_accum * 2)\n" in retry
    # The real trainers read the split from the config, which the planner has set by then.
    assert text.count("batch_size=config.per_device_train_batch_size,") >= 4
    assert text.count("grad_accum=config.gradient_accumulation_steps,") >= 4


def test_the_probe_api_matches_the_binding():
    binding = (REPO / "csrc/src/binding/binding.cpp").read_text(encoding="utf-8")
    assert re.search(r'\.def_rw\("lmhead_chunks", &RuntimeOptions::LMHeadChunks', binding)
    assert re.search(r'\.def_rw\("attn_bwd_chunks", &RuntimeOptions::AttBwdChunks', binding)
    assert re.search(r'\.def_rw\("router_aux_loss_coef",\s*&RuntimeOptions::RouterAuxLossCoef', binding)
    assert "const int rows = trainer->batch_size() * trainer->local_world_size() * trainer->grad_accumulation();" \
        in binding
    sft = (REPO / "surogate/core/config/sft_config.py").read_text(encoding="utf-8")
    assert "self.runtime_config.router_aux_loss_coef = float(self.router_aux_loss_coef)" in sft
    assert "if self.attn_bwd_chunks > 1 and batch_size % self.attn_bwd_chunks != 0:" in sft
    assert "if self.lmhead_chunks > 1 and total_tokens % self.lmhead_chunks != 0:" in sft
