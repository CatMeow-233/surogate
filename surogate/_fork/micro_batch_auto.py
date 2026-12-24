"""A larger micro-batch at the same tokens per optimizer step for the native SFT trainer (ledger T100, T101).

Train-native roadmap item #2. Many configurations train ``per_device_train_batch_size`` B with
``gradient_accumulation_steps`` GA (the shipped LoRA examples use 2 x 4) and leave much of the card empty. At the
same B x GA a larger micro-batch with less accumulation runs the same tokens in fewer, larger passes: fewer weight
reads and launches per token, fuller GEMM waves, and under ``cpu_training`` fewer repeated weight and gradient
transfers and none of the staged host gradient additions of micro-steps after the first (the roadmap calculates
1.6-1.9x for an 8B full fine-tune; not measured).

T100, the planner (opt-in: ``SUROGATE_FORK_MICRO_BATCH=auto``; unset, empty, ``0`` or ``off`` is upstream):

1. Candidates are the splits (k*B, GA/k) for every k dividing GA, so the product and therefore the tokens per step,
   the step count, the learning-rate schedule, the checkpoint steps and the loss denominator stay as configured.
   ``lmhead_chunks`` and ``attn_bwd_chunks`` above 1 are multiplied by k, so a chunk holds as many rows as before.
2. Each candidate is measured with a disposable trainer, as T93 (``recompute_auto.py``) does: the run's options and
   the candidate's split, ``init_weights``, ``SUROGATE_FORK_MICRO_BATCH_PROBE_STEPS`` (default 3, at least 2) full
   training steps on fixed pseudo-random tokens with the run's optimizer; the first step (captures, lazy
   allocations) is not timed, the fastest of the others is the candidate's step time, and the smallest ``mem_free``
   over the GPUs after the steps is its memory figure. Splits are probed from k=1 (the configured one) upwards and
   stop at the first that does not keep the margin (a larger micro-batch needs more memory).
3. With ``recompute: auto`` (T93) on as well, the planner decides both: every split is probed with recompute on and,
   unless T93's own blockers apply, with recompute off, and the candidates are compared by step time, not by memory,
   because recompute off at a small micro-batch can beat recompute on at a large one. T93's planner then has nothing
   left to do; a ``[recompute: auto]`` line still reports the choice.
4. The fastest candidate that keeps the margin (``SUROGATE_FORK_MICRO_BATCH_MARGIN_MIB``, else T93's rule
   max(2 GiB, 6% of the card)) is taken if it is at least ``SUROGATE_FORK_MICRO_BATCH_MIN_GAIN`` (default 0.03)
   faster per step than the configured split, else the configured values stay. ``SUROGATE_FORK_MICRO_BATCH_MAX_PROBES``
   (default 8) bounds the probes. An out-of-memory error in a probe means "does not fit"; any other exception keeps
   the configured values (and recompute true when T93's auto was pending, as T93 does on a failure).
5. Settings it does not cover keep the configured values without probing: accumulation 1, dispatch-PP,
   distillation, vision training, ``sequence_chunks`` > 1, ``long_context``, MoE models unless the config sets
   ``router_aux_loss_coef: 0`` and an explicit ``router_z_loss_coef`` (see "Results"), and ``cpu_training`` with
   ``SUROGATE_FORK_CPU_GRAD_RESIDENT`` (T121 takes the free memory the probes would measure), and
   ``SUROGATE_FORK_KEEP_ATTENTION`` with ``sequence_len`` at or above its row length and recompute on (T117: the
   probes' rows have no document boundaries, so under CUDA graphs their forward is one capture that keeps no slot,
   while a packed run keeps slots down to T117's margin, which is T100's default margin).
6. A retry: ``surogate sft`` recovers from an out-of-memory error by halving B, doubling GA and building a new
   trainer from the same config object (``train_with_oom_recovery``). ``prepare_attempt``, the first statement of
   ``SurogateTrainerWrapper.__init__``, puts back every value the plan wrote (the split when a larger one was taken,
   the chunk counts, the router coefficients, ``recompute`` and T93's ``auto`` flag) before the loaders are built, and
   the planner stays off for the rest of the run: the retry runs the configured split, the next one upstream's
   halving of it.

Data: the training ``DataLoader`` keeps the configured unit (gpus x B rows per chunk, built before the planner runs),
and a planned micro-batch reads its k chunks one at a time with the per-chunk epoch check the configured loop makes
(``load_rows``); the step-level check counts loader chunks (``total_batch_size // chunk_size``, which is GA for an
unplanned run). So every optimizer step sees the configured rows in the configured order, epoch boundaries fall
where they did, and a checkpoint's loader position means the same under any split: a resume may plan another split.
The evaluation loader is rebuilt with the planned unit (the evaluation buffers have the planned shape), so a periodic
evaluation (at most 100 batches) reads up to k times as many rows. Row packing gets a packer with the planned slots.

Results (proved from the code, see fork/docs/performance.md): the cross-entropy gradient is a sum over micro-steps
divided by the step's valid-token count (``ValidTokenCount``; B*T*GA*world when token scaling is off), identical in
exact arithmetic for every split; the summation order changes (larger GEMM reductions, fewer accumulations), so the
results agree only to rounding. Not identical by construction: LoRA dropout masks (seeded per micro-step and buffer
position), the MoE z-loss (its gradient is a mean over each micro-step's tokens; the planner multiplies the
coefficient by k, which makes the gradient the same in exact arithmetic), FP8 delayed scaling (one amax-history entry
per micro-step), the row-packing layout (``plan_windows`` spreads over more slots), the periodic evaluation, and under
NVFP4 with CUDA graphs the SR noise (the probes advance T24's counters, as T93's probe does). The MoE aux loss is
not among them because the planner does not run with it: its gradient uses the expert fractions of each micro-step,
and an fp64 model (the test) puts the planned gradient 0.5-0.9 of the configured one's norm away from it, which is a
different regularizer rather than a rounding difference. The class is "different"; the switch is off by default.

T101: under ``cpu_training`` with accumulation above 1 and the planner off, the first training step ends with a
warning when the smallest ``mem_free`` is at least the margin, naming the free memory and the switch.
"""

from __future__ import annotations

import gc
import os
import re
import time
import weakref
from dataclasses import dataclass, field

from surogate._fork import recompute_auto as ra
from surogate._fork.keep_attention import min_row_len
from surogate._fork import keep_gemm

ENV = "SUROGATE_FORK_MICRO_BATCH"
ENV_MARGIN = "SUROGATE_FORK_MICRO_BATCH_MARGIN_MIB"
ENV_STEPS = "SUROGATE_FORK_MICRO_BATCH_PROBE_STEPS"
ENV_MIN_GAIN = "SUROGATE_FORK_MICRO_BATCH_MIN_GAIN"
ENV_MAX_PROBES = "SUROGATE_FORK_MICRO_BATCH_MAX_PROBES"
DEFAULT_STEPS = 3
DEFAULT_MIN_GAIN = 0.03
DEFAULT_MAX_PROBES = 8
PROBE_VOCAB = 1000  # probe token ids are drawn below this; every supported tokenizer is larger
PREFIX = "[micro-batch]"
_OOM = re.compile(r"out of memory|\bOOM\b|cudaErrorMemoryAllocation|CUDA_ERROR_OUT_OF_MEMORY", re.IGNORECASE)


def enabled(env: dict | None = None) -> bool:
    value = (os.environ if env is None else env).get(ENV, "")
    value = value.strip().lower()
    if value in ("", "0", "off"):
        return False
    if value == "auto":
        return True
    raise ValueError(f"{ENV} must be auto, off, 0 or unset, got {value!r}")


def _int_env(env: dict, name: str, default: int, minimum: int) -> int:
    raw = env.get(name, "")
    if raw.strip() == "":
        return default
    value = int(raw)
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {raw!r}")
    return value


def min_gain(env: dict) -> float:
    raw = env.get(ENV_MIN_GAIN, "")
    if raw.strip() == "":
        return DEFAULT_MIN_GAIN
    value = float(raw)
    if not 0.0 <= value < 1.0:
        raise ValueError(f"{ENV_MIN_GAIN} must be in [0, 1), got {raw!r}")
    return value


def margin_bytes(total: int, raw: str | None) -> int:
    """T93's margin rule, with this module's variable named in the error."""
    if raw is not None and raw.strip() != "" and int(raw) < 0:
        raise ValueError(f"{ENV_MARGIN} must be a non-negative number of MiB, got {raw!r}")
    return ra.margin_bytes(total, raw)


def splits(batch: int, accum: int) -> list[tuple[int, int, int]]:
    """(k, micro-batch, accumulation) for every k dividing ``accum``, k ascending; k=1 is the configured split."""
    return [(k, batch * k, accum // k) for k in range(1, accum + 1) if accum % k == 0]


def scaled_chunks(chunks: int, k: int) -> int:
    """A row-chunking knob for a k-fold micro-batch: as many rows per chunk as before (1 stays 1)."""
    chunks = int(chunks or 1)
    return chunks * k if chunks > 1 else 1


def blockers(config, env: dict | None = None) -> list[str]:
    """Settings under which the planner keeps the configured split without probing."""
    env = os.environ if env is None else env
    reasons = []
    if int(config.gradient_accumulation_steps or 1) <= 1:
        reasons.append("gradient_accumulation_steps is 1 (nothing to trade)")
    if getattr(config, "parallelism", None) == "dispatch_pp":
        reasons.append("parallelism: dispatch_pp (it sets its own microbatches)")
    if getattr(config, "distillation", None) is not None:
        reasons.append("distillation")
    if getattr(config, "train_vision", False):
        reasons.append("train_vision")
    if int(getattr(config, "sequence_chunks", 1) or 1) > 1:
        reasons.append("sequence_chunks > 1")
    if getattr(config, "long_context", False):
        reasons.append("long_context")
    if bool(getattr(getattr(config, "model_info", None), "is_moe_model", False)):
        aux, z = getattr(config, "router_aux_loss_coef", None), getattr(config, "router_z_loss_coef", None)
        if aux is None or float(aux) != 0.0:
            reasons.append("MoE with router_aux_loss_coef not 0 (its gradient uses each micro-step's expert fractions, "
                           "so another split is another regularizer)")
        elif z is None:
            reasons.append("MoE with router_z_loss_coef left to the model's default (set it, 0 for none, so the "
                           "planner can keep its weight per step)")
    # Fork ledger T121: its device accumulators take the free memory down to their own margin at the first step with
    # GA > 1, the probes' included, so the free figure of every probe would be that margin (T93 stops the same way).
    # Fork ledger T117: with recompute on, its slots take free memory down to its own margin (the default is T100's)
    # wherever attention runs eagerly; the probes' rows carry no document boundaries, so under graphs their forward is
    # one capture and keeps nothing, while a packed run keeps slots: either way the probes do not measure the run.
    # A full fine-tune keeps no slots (keep_attention.h run_allows_slots: its optimizer state comes after them).
    keep = min_row_len(env.get("SUROGATE_FORK_KEEP_ATTENTION"))
    if (keep > 0 and getattr(config, "lora", False) and getattr(config, "recompute", True) is not False
            and int(config.sequence_len or 0) >= keep):
        reasons.append(f"SUROGATE_FORK_KEEP_ATTENTION with rows of {keep} tokens or more and recompute on (T117 keeps "
                       "attention slots down to its margin where the probes' forward would keep none or the same)")
    # Fork ledger T130: before the first training forward, the probes' warmup included, its slots take free memory
    # down to its own margin (T100's default); only where the run conditions let it keep slots (keep_gemm.applies:
    # LoRA, recompute on, a BF16 forward -- or fp8_hybrid with T152's SUROGATE_FORK_KEEP_GEMM_FP8 -- no weight manager
    # from offload_master or shard_weights).
    if keep_gemm.applies(config, env):
        reasons.append("SUROGATE_FORK_KEEP_GEMM with LoRA, a BF16 forward (or fp8_hybrid with SUROGATE_FORK_KEEP_GEMM_FP8, T152) "
                       "and recompute on (T130 keeps projection "
                       "outputs down to its margin before the first forward, so every probe would measure that margin)")
    # A packed micro-step of a k-fold micro-batch carries about k times the documents; the probes' rows carry none,
    # so they cannot see train_step_graphed refuse an explicit document cap ("outer capture doc cap exceeded", not an
    # OOM) at the real run's first step. Without the variable the cap rises to the next power of two by itself, a
    # larger pad-to-max capture the probes do not measure either (fork/docs/performance.md, T100).
    runtime = getattr(config, "runtime_config", None)
    if (env.get("SUROGATE_OUTER_CAPTURE_MAX_DOCS", "").strip() and getattr(config, "use_cuda_graphs", False)
            and (getattr(config, "sample_packing", False) or getattr(config, "row_packing", False))
            and getattr(runtime, "doc_masking", True)):
        reasons.append("SUROGATE_OUTER_CAPTURE_MAX_DOCS with packed rows and CUDA graphs (a k-fold micro-batch "
                       "carries k times the documents per micro-step, which the explicit cap would refuse)")
    # Fork ledger T133: at the first training forward (a probe's included) its GDN slots take free memory down to its
    # own margin (T100's default), so every later probe would measure that margin; it is on only with LoRA.
    if (env.get("SUROGATE_FORK_GDN_KEEP", "") in ("1", "on") and env.get("SUROGATE_GDN_VARLEN", "") == "1"
            and getattr(config, "lora", False)):
        reasons.append("SUROGATE_FORK_GDN_KEEP with SUROGATE_GDN_VARLEN=1 and LoRA (T133 keeps the gated delta "
                       "rule's o, H and VNew down to its margin at the first forward, so every probe would measure "
                       "that margin)")
    if cpu_grad_resident(config, env):
        reasons.append("cpu_training with SUROGATE_FORK_CPU_GRAD_RESIDENT (T121 sizes its device accumulators from "
                       "the free memory the probes would measure)")
    # Fork ledger T138: its device moments take the free memory down to their own margin at the probes' first
    # pipelined optimizer step, so every probe would measure that margin.
    if getattr(config, "cpu_training", False) and env.get("SUROGATE_FORK_CPU_RESIDENT_STATE", "") not in ("", "0"):
        reasons.append("cpu_training with SUROGATE_FORK_CPU_RESIDENT_STATE (T138 sizes its device AdamW moments from "
                       "the free memory the probes would measure)")
    return reasons


def cpu_grad_resident(config, env) -> bool:
    """cpu_training with T121's switch set (anything but empty or 0, as cpu_grad_resident.cu reads it)."""
    resident = env.get("SUROGATE_FORK_CPU_GRAD_RESIDENT", "").strip()
    return bool(getattr(config, "cpu_training", False)) and resident not in ("", "0")


def file_chunks(path: str, unit_tokens: int) -> int:
    """Chunks a BIN.TOK file holds for a loader unit, as DataLoader counts them (dataloader.cpp)."""
    import numpy as np

    header = np.fromfile(path, dtype=np.int32, count=256)
    tokens, non_overlapping = int(header[4]), int(header[7]) == 1
    return tokens // unit_tokens if non_overlapping else max(0, tokens - 1) // unit_tokens


def evaluation_limit(config, eval_files, ks: list[int]) -> tuple[int, str]:
    """The largest k whose evaluation unit leaves every evaluation file that held a chunk with one.

    The rebuilt evaluation loader reads k x the configured rows per chunk. DataLoader moves past an exhausted file
    once and does not skip a following file that holds no chunk (load_seq then indexes an empty chunk list), and an
    evaluation set that shrinks to no chunk is not evaluated at all; so a split must not empty a file.
    """
    if not eval_files:
        return max(ks), ""
    unit = config.gpus * config.per_device_train_batch_size * config.sequence_len
    best = 1
    for k in ks:
        if all(file_chunks(f, unit * k) > 0 for f in eval_files if file_chunks(f, unit) > 0):
            best = k
        else:
            return best, f"k > {best} would leave an evaluation file without a chunk"
    return best, ""


@dataclass(frozen=True)
class Candidate:
    k: int
    batch: int
    accum: int
    recompute: bool

    def label(self) -> str:
        return f"B={self.batch}/GA={self.accum}/recompute={'on' if self.recompute else 'off'}"


@dataclass
class Probe:
    candidate: Candidate
    free: int = 0  # smallest mem_free over the GPUs after the steps
    total: int = 0
    step_s: float | None = None  # fastest timed step
    error: str | None = None
    oom: bool = False

    def fits(self, margin: int) -> bool:
        return self.error is None and self.step_s is not None and self.free >= margin

    def describe(self, margin: int) -> str:
        if self.error is not None:
            return f"{self.candidate.label()}: {'out of memory' if self.oom else 'failed'} ({self.error})"
        verdict = "fits" if self.fits(margin) else "below the margin"
        return f"{self.candidate.label()}: {self.step_s * 1000:.0f} ms/step, min free {self.free / ra.GIB:.2f} GiB, {verdict}"


@dataclass
class Decision:
    candidate: Candidate  # what the run uses
    configured: Candidate
    reason: str
    probes: list = field(default_factory=list)
    failed: bool = False

    @property
    def changed(self) -> bool:
        return self.candidate.k != 1 or self.candidate.recompute != self.configured.recompute


def choose(probes: list[Probe], configured: Candidate, margin: int, gain: float) -> Decision:
    """The fastest probe that keeps the margin, if it beats the configured split by ``gain``; else the configured."""
    base = next((p for p in probes if p.candidate == configured), None)
    if base is None or base.step_s is None:
        return Decision(configured, configured, "the configured split was not measured", probes)
    fitting = [p for p in probes if p.fits(margin)]
    if not fitting:
        return Decision(configured, configured, "no candidate keeps the margin", probes)
    best = min(fitting, key=lambda p: (p.step_s, p.candidate.k, not p.candidate.recompute))
    if best.candidate == configured:
        return Decision(configured, configured, "the configured split is the fastest", probes)
    faster = 1.0 - best.step_s / base.step_s
    if faster < gain:
        return Decision(configured, configured,
                        f"{best.candidate.label()} is only {100 * faster:.1f}% faster (needs {100 * gain:.1f}%)", probes)
    return Decision(best.candidate, configured, f"{100 * faster:.1f}% faster per step than the configured split",
                    probes)


class _View:
    """The config with another split; everything else is read through."""

    def __init__(self, config, batch: int, accum: int):
        self._config, self.per_device_train_batch_size, self.gradient_accumulation_steps = config, batch, accum

    def __getattr__(self, name):
        return getattr(self._config, name)


def probe_batch(rows: int, seq: int):
    import numpy as np

    rng = np.random.default_rng(0x5EED)
    tokens = rng.integers(0, PROBE_VOCAB, size=(rows, seq), dtype=np.int32)
    targets = np.ones((rows, seq), dtype=np.int32)  # every position supervised: the whole LM head runs
    positions = np.tile(np.arange(seq, dtype=np.int32), (rows, 1))
    return tokens, targets, positions


class _Applied:
    """Sets the candidate's split-dependent options on the shared RuntimeOptions; ``restore`` puts them back."""

    FIELDS = ("recompute", "lmhead_chunks", "attn_bwd_chunks", "router_aux_loss_coef", "router_z_loss_coef")

    def __init__(self, config, candidate: Candidate):
        options = config.runtime_config
        self.options = options
        self.saved = {name: getattr(options, name) for name in self.FIELDS if hasattr(options, name)}
        for name, value in runtime_values(config, candidate).items():
            setattr(options, name, value)

    def restore(self):
        for name, value in self.saved.items():
            setattr(self.options, name, value)


def runtime_values(config, candidate: Candidate) -> dict:
    """The RuntimeOptions fields a candidate sets (relative to the configured values held in ``config``)."""
    k = candidate.k
    values = {"recompute": "true" if candidate.recompute else "false",
              "lmhead_chunks": scaled_chunks(getattr(config, "lmhead_chunks", 1), k),
              "attn_bwd_chunks": scaled_chunks(getattr(config, "attn_bwd_chunks", 1), k)}
    if bool(getattr(getattr(config, "model_info", None), "is_moe_model", False)):
        # Both are per-micro-step means (moe_losses.cu: inv_tokens); k times fewer, k times larger micro-steps.
        for name in ("router_aux_loss_coef", "router_z_loss_coef"):
            value = getattr(config, name, None)
            if value is not None:
                values[name] = float(value) * k
    return values


def measure(surogate, config, candidate: Candidate, steps: int) -> Probe:
    result = Probe(candidate)
    applied = _Applied(config, candidate)
    trainer = None
    try:
        view = _View(config, candidate.batch, candidate.accum)
        trainer = ra._probe_trainer(surogate, view, config.runtime_config)
        trainer.init_weights()
        rows = config.gpus * candidate.batch * candidate.accum
        tokens, targets, positions = probe_batch(rows, config.sequence_len)
        opt = ra._optimizer_config(surogate, config)
        times = []
        for step in range(steps):
            started = time.perf_counter()
            trainer.train_step_graphed(tokens, targets, positions, opt, step + 1)  # returns loss and norm: synced
            times.append(time.perf_counter() - started)
        infos = trainer.get_gpu_info()
        result.free = min((int(i.mem_free) for i in infos), default=0)
        result.total = max((int(i.mem_total) for i in infos), default=0)
        result.step_s = min(times[1:])
    except Exception as error:  # noqa: BLE001 - classified below; never escapes
        result.error = f"{type(error).__name__}: {error}"
        result.oom = bool(_OOM.search(str(error)))
    finally:
        applied.restore()
        del trainer
        gc.collect()
    return result


def search(surogate, config, configured: Candidate, recompute_options: list[bool], env: dict, logger,
           max_k: int | None = None) -> Decision:
    steps = _int_env(env, ENV_STEPS, DEFAULT_STEPS, 2)
    max_probes = _int_env(env, ENV_MAX_PROBES, DEFAULT_MAX_PROBES, 1)
    gain = min_gain(env)
    probes: list[Probe] = []
    margin = None
    fit_with_recompute = 0  # the largest k that kept the margin with recompute on
    for recompute in recompute_options:
        for k, batch, accum in splits(configured.batch, configured.accum):
            candidate = Candidate(k, batch, accum, recompute)
            if max_k is not None and k > max_k:
                break
            if not recompute and True in recompute_options and k > fit_with_recompute:
                break  # recompute off needs more memory than recompute on at the same split
            if len(probes) >= max_probes:
                break
            probe = measure(surogate, config, candidate, steps)
            probes.append(probe)
            if margin is None and probe.total:
                margin = margin_bytes(probe.total, env.get(ENV_MARGIN))
            logger.info(f"{PREFIX} probe {probe.describe(margin or 0)}")
            if probe.error is not None and not probe.oom:
                return Decision(configured, configured, f"probe failed ({probe.error})", probes, failed=True)
            if not probe.fits(margin or 0):
                break  # larger micro-batches need more memory
            if recompute:
                fit_with_recompute = k
    return choose(probes, configured, margin or 0, gain)


def apply(wrapper, config, decision: Decision, eval_files, surogate) -> None:
    """Make the run use ``decision.candidate``; the training loader keeps its configured unit."""
    candidate = decision.candidate
    config.recompute = candidate.recompute
    # Written for every decision, k == 1 included: the run must not depend on the probes having put them back.
    for name, value in runtime_values(config, candidate).items():
        setattr(config.runtime_config, name, value)
    state = _state(config)
    if state is not None:
        state.applied_k = candidate.k
    if candidate.k == 1:
        return
    config.lmhead_chunks = config.runtime_config.lmhead_chunks
    config.attn_bwd_chunks = config.runtime_config.attn_bwd_chunks
    wrapper._fork_loader_rows = config.gpus * config.per_device_train_batch_size  # the configured unit
    config.per_device_train_batch_size = candidate.batch
    config.gradient_accumulation_steps = candidate.accum
    if getattr(wrapper, "eval_loader", None) is not None and eval_files:
        wrapper.eval_loader = surogate.DataLoader(eval_files, candidate.batch * config.sequence_len * config.gpus,
                                                   seed=config.eval_seed)
    packer = getattr(wrapper, "_row_packer", None)
    if packer is not None:
        from surogate.train.row_packing import RowPacker

        wrapper._row_packer = RowPacker(packer.seq_len, config.gpus * candidate.batch,
                                        pad_token_id=packer.pad_token_id, kd_top_k=packer.kd_top_k)


@dataclass
class _Configured:
    """The config's values before the first plan; ``prepare_attempt`` writes them back for a retry."""

    batch: int
    accum: int
    config_values: dict
    runtime_values: dict
    applied_k: int = 0  # the k the last plan applied; 0 once restored
    retry: bool = False

    CONFIG_FIELDS = ("lmhead_chunks", "attn_bwd_chunks", "recompute", "fork_recompute_auto")

    @classmethod
    def of(cls, config) -> "_Configured":
        return cls(int(config.per_device_train_batch_size), int(config.gradient_accumulation_steps),
                   {name: getattr(config, name) for name in cls.CONFIG_FIELDS if hasattr(config, name)},
                   {name: getattr(config.runtime_config, name) for name in _Applied.FIELDS
                    if hasattr(config.runtime_config, name)})


# id(config) -> (reference to the config, its _Configured). Kept here rather than on the config, whose attributes are
# logged as run options (reporter.py) and serialised for the workers (distributed.py).
_STATES: dict = {}


def _state(config) -> _Configured | None:
    entry = _STATES.get(id(config))
    return entry[1] if entry is not None and entry[0]() is config else None


def _remember(config, state: _Configured) -> None:
    key = id(config)
    try:
        ref = weakref.ref(config, lambda _ref, key=key: _STATES.pop(key, None))
    except TypeError:  # objects without weak references (SimpleNamespace) are held
        ref = (lambda held: lambda: held)(config)
    _STATES[key] = (ref, state)


def prepare_attempt(config, logger) -> None:
    """Trainer hook (T100), first in ``SurogateTrainerWrapper.__init__``: undo an earlier attempt's plan.

    ``train_with_oom_recovery`` (surogate/train/sft.py) builds a new wrapper from the same config after an
    out-of-memory error, with B halved and GA doubled from what the failed attempt ran. When that attempt ran a planned
    split, those values are the plan's: go back to the configured split instead. Every other value the plan wrote is
    put back, and the planner stays off for the rest of the run (the retry is upstream's recovery from here on).
    """
    state = _state(config)
    if state is None:
        return
    current = (int(config.per_device_train_batch_size), int(config.gradient_accumulation_steps))
    for name, value in state.config_values.items():
        setattr(config, name, value)
    for name, value in state.runtime_values.items():
        setattr(config.runtime_config, name, value)
    if state.applied_k > 1:
        config.per_device_train_batch_size, config.gradient_accumulation_steps = state.batch, state.accum
        logger.info(f"{PREFIX} another attempt with the same config (B={current[0]}/GA={current[1]} asked): back to the "
                    f"configured B={state.batch}/GA={state.accum}; {ENV} stays off for this run")
    elif not state.retry:
        logger.info(f"{PREFIX} another attempt with the same config: B={current[0]}/GA={current[1]} as asked; {ENV} "
                    f"stays off for this run")
    state.applied_k, state.retry = 0, True


def plan_micro_batch(wrapper, config, logger, eval_files=None, surogate=None, env: dict | None = None):
    """Trainer hook (T100), before T93's ``plan_recompute``. Returns the Decision, or None when the switch is off."""
    env = dict(os.environ) if env is None else env
    if not enabled(env):
        return None
    if _state(config) is not None:
        configured = Candidate(1, int(config.per_device_train_batch_size), int(config.gradient_accumulation_steps),
                               bool(config.recompute))
        return Decision(configured, configured, "not probed: another attempt with the same config (prepare_attempt)")
    # Kept from here on, also when a blocker stops the plan: a retry must not plan from upstream's halved split.
    _remember(config, _Configured.of(config))
    joint = bool(getattr(config, "fork_recompute_auto", False))
    configured = Candidate(1, int(config.per_device_train_batch_size), int(config.gradient_accumulation_steps),
                           True if joint else bool(config.recompute))
    reasons = blockers(config, env)
    if reasons:
        logger.info(f"{PREFIX} keeps B={configured.batch}/GA={configured.accum}: not probed: {', '.join(reasons)}")
        return Decision(configured, configured, "not probed: " + ", ".join(reasons))
    if surogate is None:
        from surogate import _surogate as surogate
    recompute_options = [configured.recompute]
    note = ""
    if joint:
        off_blockers = ra.blockers(config, env)
        recompute_options = [True] if off_blockers else [True, False]
        if off_blockers:
            note = f"; recompute off not probed: {', '.join(off_blockers)}"
    try:
        max_k, limit = evaluation_limit(config, eval_files, [k for k, _, _ in splits(configured.batch, configured.accum)])
    except Exception as error:  # noqa: BLE001 - an unreadable header keeps the configured split
        max_k, limit = 1, f"evaluation files not readable ({type(error).__name__}: {error})"
    if limit:
        note += f"; {limit}"
    ra.hold_fp8_cache_decision()
    started = time.monotonic()
    decision = search(surogate, config, configured, recompute_options, env, logger, max_k)
    elapsed = time.monotonic() - started
    apply(wrapper, config, decision, eval_files, surogate)
    chosen = decision.candidate
    logger.info(f"{PREFIX} B={chosen.batch}/GA={chosen.accum} (configured B={configured.batch}/GA={configured.accum})"
                f": {decision.reason}; {len(decision.probes)} probe(s) in {elapsed:.1f} s{note}")
    if joint:
        config.fork_recompute_auto = False  # decided here; T93's plan_recompute returns at once
        logger.info(f"{ra.PREFIX} recompute={'true' if chosen.recompute else 'false'}: decided with {ENV}=auto "
                    f"by step time ({decision.reason})")
    return decision


def load_rows(wrapper, inputs, targets, positions, *sidecars) -> None:
    """``_load_training_microbatch``'s read: in loader chunks of the configured unit when a split was planned."""
    loader = wrapper.train_loader
    unit = getattr(wrapper, "_fork_loader_rows", None)
    rows = inputs.shape[0]
    if not unit or unit >= rows:
        loader.load_batch(inputs, targets, positions, *sidecars)
        return
    for start in range(0, rows, unit):
        if start and not loader.has_next():
            loader.advance_epoch()  # the check the configured loop makes before each of its micro-steps
        end = start + unit
        loader.load_batch(inputs[start:end], targets[start:end], positions[start:end],
                          *(s[start:end] for s in sidecars))


def warn_cpu_training_accumulation(wrapper, logger, env: dict | None = None) -> bool:
    """T101: after the first step, warn when cpu_training accumulates while the margin stays free. True if warned."""
    env = os.environ if env is None else env
    config = wrapper.config
    accum = int(config.gradient_accumulation_steps or 1)
    if not getattr(config, "cpu_training", False) or accum <= 1 or enabled(env):
        return False
    if cpu_grad_resident(config, env):
        # T121 keeps its device accumulators until about its margin stays free, its resident layers no longer send
        # gradients to the host per micro-step, and the planner this warning recommends keeps the split under it.
        return False
    try:
        infos = wrapper.trainer.get_gpu_info()
    except Exception:  # noqa: BLE001 - a warning must never stop training
        return False
    if not infos:
        return False
    free = min(int(i.mem_free) for i in infos)
    total = max(int(i.mem_total) for i in infos)
    try:
        margin = margin_bytes(total, env.get(ENV_MARGIN))
    except ValueError as error:
        # Only the planner (auto) refuses a bad margin; here it is a hint, so it says why it is silent and goes on.
        logger.warning(f"{PREFIX} no cpu_training accumulation hint: {ENV_MARGIN}={env.get(ENV_MARGIN)!r} is not a "
                       f"usable margin ({error})")
        return False
    if free < margin:
        return False
    batch = int(config.per_device_train_batch_size)
    if getattr(config, "lora", False):
        # LoRA under cpu_training sets only offload_master (sft_config.py): adapters, their gradients and the
        # optimizer stay on the GPU, so only the base-weight stream repeats.
        repeated = "streams the base weights from the host again"
    else:
        repeated = ("repeats the weight and gradient transfers and adds its gradients to the host accumulation "
                    "buffers")
    logger.warning(
        f"{PREFIX} cpu_training with gradient_accumulation_steps={accum}: {free / ra.GIB:.2f} GiB of "
        f"{total / ra.GIB:.2f} GiB stay free after the first step. Every micro-step after the first {repeated}; at the "
        f"same per_device_train_batch_size x gradient_accumulation_steps = {batch * accum} a larger micro-batch does "
        f"that fewer times if it fits. {ENV}=auto measures the splits and picks the fastest that fits.")
    return True
