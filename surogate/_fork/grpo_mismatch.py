"""Sampler/trainer mismatch measures of native co-located GRPO, one log line per logged step (ledger topic T120).

The two co-located switches that trade bitwise agreement between the rollout sampler and the trainer for speed,
``SUROGATE_FORK_MOE_ROLLOUT_POLICY=r3_corrected`` (T118) and ``SUROGATE_FORK_COLOCATE_KV_DTYPE`` with an FP8 cache
(T119), are judged by how far the trainer's logprobs move from the sampler's. Upstream's step line prints
``kl=`` with four decimals, so the dense-model level of about 6.4e-4 (roadmap train-native #3) reads as 0.0006 and a
doubling is barely visible. ``native_colocate`` installs ``MismatchLog`` on the trainer (every co-located run, both
switches off included, so the A side of an A/B prints the same line), and ``GRPOTrainer._log_step`` calls it:

    [grpo mismatch] step=<n> mismatch_kl=<k3, 4 significant digits> ratio_gt2=<share> masked=<share>
      r3_unrouted=<unrouted>/<routable> policy=<exact|r3_corrected> kv=<rollout KV storage>

- ``mismatch_kl``: the native metric, mean over samples of the per-sample mean of k3 = r - log r - 1, r = exp(trainer
  logprob - sampler logprob), over loss tokens.
- ``ratio_gt2``: the share of loss tokens with r > 2, averaged the same way. The native dloss kernel counts it in a
  twelfth metric slot (``GRPO_METRIC_RATIO_GT2``, fused_classifier.cu); results and gradients are unchanged.
  The diagnostic path (``turn_diagnostics``) computes its metrics in Python and has no such count: ``n/a`` there.
- ``masked``: upstream's ``is_masked`` (share of loss tokens outside the IPO probability band).
- ``kv``: the dtype passed to the SharedServer (T119); ``engine-auto`` when none is passed (upstream: the engine's
  Auto, BF16 for a pure-attention stack, e4m3 for GDN hybrids), ``trainer-pages`` on the training path (the
  trainer's BF16 decode pages).
- ``r3_unrouted``: positions without recorded routing among those that reach a loss token (T118's gate), summed
  over the step's micro-batches; ``-`` when the gate is not armed.

The returned summary adds ``train/ratio_gt2`` to the metrics row. Under r3_corrected the step also stops the run
when the native replay reported shape mismatches (``RoutingCoverage.check_step``).
"""

from __future__ import annotations

PREFIX = "[grpo mismatch]"


def format_line(step: int, metrics: dict, summary: dict, policy: str, kv: str) -> str:
    ratio = metrics.get("ratio_gt2")
    routable = summary.get("train/r3_routable_tokens")
    unrouted = summary.get("train/r3_unrouted_tokens", 0.0)
    r3 = "-" if routable is None else f"{int(unrouted)}/{int(routable)}"
    return (f"{PREFIX} step={step} mismatch_kl={float(metrics.get('mismatch_kl', 0.0)):.4g} "
            f"ratio_gt2={'n/a' if ratio is None else format(float(ratio), '.6f')} "
            f"masked={float(metrics.get('is_masked', 0.0)):.6f} r3_unrouted={r3} policy={policy} kv={kv}")


class MismatchLog:
    def __init__(self, logger, policy: str, kv: str):
        self.logger, self.policy, self.kv = logger, policy, kv

    def log_step(self, trainer, step: int, metrics: dict, summary: dict, logging_steps: int) -> dict:
        """GRPOTrainer._log_step hook: print the line on logged steps; return the step's metric summary."""
        gate = getattr(trainer, "fork_r3_coverage", None)
        if gate is not None:
            gate.check_step(summary)
        if logging_steps and step % logging_steps == 0:
            self.logger.info(format_line(step, metrics, summary, self.policy, self.kv))
        if "ratio_gt2" in metrics:
            summary = {**summary, "train/ratio_gt2": float(metrics["ratio_gt2"])}
        return summary


def kv_label(settings: dict, execution: str) -> str:
    """The rollout KV storage as configured: the dtype passed to the SharedServer (T119), else what upstream runs."""
    if settings.get("kv_cache_dtype"):
        return str(settings["kv_cache_dtype"])
    return "engine-auto" if execution == "serve" else "trainer-pages"


def install(trainer, settings: dict, execution: str, logger, policy: str) -> MismatchLog:
    """native_colocate hook after GRPOTrainer()."""
    log = MismatchLog(logger, policy, kv_label(settings, execution))
    trainer.fork_mismatch = log
    return log
