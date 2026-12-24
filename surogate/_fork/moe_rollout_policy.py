"""MoE rollout policy of native co-located GRPO: bitwise parity or replayed routing (ledger topic T118).

Roadmap train-native #3 and python-rl R13. Upstream ``grpo_native_colocate`` sets ``moe_rollout_parity`` for every
MoE model. Under parity every non-decode forward of the resident trainer, the scoring and training forward and its
recompute replay, runs CUDA-core ``page_attention`` + ``merge_pages`` instead of FlashAttention, every dense and
grouped GEMM goes through the fixed-reduction Triton kernels (``ScopedGlmMatmul``), and grouped MoE LoRA is off
(``moe_grouped_gemm_gate_up.cpp`` / ``_down.cpp``: ``mOptions.rollout_parity()``). The rollout decode on the training
path runs the same kernels, so it pays the same tax.

``SUROGATE_FORK_MOE_ROLLOUT_POLICY`` (read when the run starts):

- ``exact`` (default, also when unset): upstream; ``moe_rollout_parity`` is set as before.
- ``r3_corrected``: parity stays off for the whole run. The trainer replays the experts each rollout token chose
  (Rollout Routing Replay; ``orch.routing_replay: true`` is required and checked here), so the backward runs
  through the experts the sampler used, and the remaining arithmetic mismatch between sampler and trainer is
  corrected by the importance ratio GRPO already computes against ``inference_logprobs`` (capped at
  ``loss.ratio_clip``, e^2 by default, with the IPO probability mask). GLM (``glm5_next``) is refused: its own
  ``glm_rollout_parity`` keeps the fixed-reduction GEMMs on, so turning MoE parity off would keep most of the tax
  and still lose bitwise parity. Models whose top-k uses a correction bias or index sorting (``UNREPLAYED_TYPES``:
  Laguna, LFM2-MoE, Nemotron-H, DeepSeek-V4, GPT-OSS) are refused too: ``moe_topk.cpp`` skips the replay for them
  without counting it, so they would train on the trainer's own routing without parity.

What r3_corrected needs from the routing capture, and what this topic adds to make it complete:

- The training-path server captures every forward a decode session runs (``record_routing_capture``), but a state
  restored from a cached prompt prefix starts with an empty log (``GlmDecodeState::fork`` does not copy it), so
  the prompt rows of every group member after the first came back as -1 (no replay: the trainer keeps its own
  choice there). Under parity that was harmless (the trainer's choice equals the sampler's); without it a near tie
  can flip. ``surogate/_fork/prefix_routing.py`` keeps each cached prefix's rows and prepends them on release, so a
  restored session reports rows from position 0 (installed only under r3_corrected).
- A coverage gate (``RoutingCoverage``, called at the start of ``GRPOTrainer._r3_set_rows``): for every packed
  sample with a loss token, the positions that feed a loss token's logits (from the sample start up to its last
  loss token, exclusive) must carry recorded routing. A micro-batch whose share of such positions without rows
  exceeds ``SUROGATE_FORK_R3_MAX_UNROUTED`` (a fraction, default 0.01) stops the run before its forward; a
  micro-batch the replay cannot map (layer counts differ) counts as wholly unrouted. A step whose native replay
  reported shape mismatches (those forwards ran without replay) or rows with an out-of-range expert id (left on
  the trainer's choice) stops the run after that step. Counts go into the
  step metrics as ``train/r3_routable_tokens`` and ``train/r3_unrouted_tokens``.
- The mismatch measures are logged per step by ``surogate/_fork/grpo_mismatch.py`` (ledger T120).

Results: r3_corrected changes the arithmetic of rollouts, scoring and training (different kernels), so samples,
logprobs and updates differ from exact mode. It is a training-quality switch: off by default, never exported.
"""

from __future__ import annotations

import os

import numpy as np

ENV = "SUROGATE_FORK_MOE_ROLLOUT_POLICY"
ENV_MAX_UNROUTED = "SUROGATE_FORK_R3_MAX_UNROUTED"
POLICIES = ("exact", "r3_corrected")
DEFAULT_MAX_UNROUTED = 0.01
PREFIX = "[moe rollout policy]"
GLM_TYPES = ("glm5_next", "glm5_next_text")
# Model types whose top-k steers the selection (a correction bias: laguna, lfm2_moe, nemotron_h, deepseek_v4) or
# sorts it by index (gpt_oss). moe_topk.cpp applies the replay only without a correction bias, rounding or index
# sorting and skips it silently otherwise (no shape mismatch is counted), so r3_corrected would run those models on
# the trainer's own routing with parity off. A new DSL model with such routing belongs here
# (test_moe_rollout_policy.py checks the DSL model sources against this list).
UNREPLAYED_TYPES = ("laguna", "lfm2_moe", "nemotron_h", "deepseek_v4", "gpt_oss")


def policy(env: dict | None = None) -> str:
    """The configured policy; unset or empty is ``exact``."""
    env = os.environ if env is None else env
    value = (env.get(ENV) or "").strip().lower()
    if not value:
        return "exact"
    if value not in POLICIES:
        raise ValueError(f"{ENV} must be one of {POLICIES}, got {env.get(ENV)!r}")
    return value


def fills_generated(env: dict | None = None) -> bool:
    """routing_replay.SampleRouting hook: whether a later request's prefill fills generated positions left at -1.

    A turn's final sampled token is never run by the request that sampled it, so its row stays -1; the next turn's
    prefill runs it, and those experts produced the KV the later tokens' sampler logprobs saw. Upstream keeps -1
    there (harmless under parity); r3_corrected takes the later row, else every earlier turn of a multi-turn sample
    leaves one routable position unrouted."""
    return policy(env) == "r3_corrected"


def max_unrouted(env: dict | None = None) -> float:
    env = os.environ if env is None else env
    text = (env.get(ENV_MAX_UNROUTED) or "").strip()
    if not text:
        return DEFAULT_MAX_UNROUTED
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{ENV_MAX_UNROUTED} must be a fraction in [0, 1], got {text!r}")
    return value


def is_glm(model_config: dict) -> bool:
    text = model_config.get("text_config", model_config)
    return model_config.get("model_type") in GLM_TYPES or text.get("model_type") in GLM_TYPES


def unreplayed_routing(model_config: dict) -> str | None:
    """The model type when the native MoE top-k cannot replay this model's routing, else None."""
    text = model_config.get("text_config", model_config)
    for value in (model_config.get("model_type"), text.get("model_type")):
        if value in UNREPLAYED_TYPES:
            return value
    if text.get("topk_method") == "noaux_tc" or text.get("use_expert_bias"):
        return str(text.get("model_type") or model_config.get("model_type") or "?")
    return None


def parity_for(model_config: dict, orch_config, logger, env: dict | None = None) -> bool:
    """native_colocate hook for a MoE model: the value of ``moe_rollout_parity`` (upstream: always True)."""
    env = os.environ if env is None else env
    if policy(env) == "exact":
        return True
    if not getattr(orch_config, "routing_replay", False):
        raise ValueError(f"{ENV}=r3_corrected replays the rollout routing: set routing_replay: true in the orch config")
    if is_glm(model_config):
        raise ValueError(f"{ENV}=r3_corrected is not supported for GLM: glm_rollout_parity keeps the fixed-reduction "
                         "GEMMs on, so the run would keep most of the parity cost and still lose parity")
    unreplayed = unreplayed_routing(model_config)
    if unreplayed:
        raise ValueError(f"{ENV}=r3_corrected is not supported for {unreplayed}: its MoE top-k uses a correction bias "
                         "or index sorting, which the native routing replay skips, so the trainer would run its own "
                         "routing without parity")
    logger.info(f"{PREFIX} r3_corrected: moe_rollout_parity off, rollout routing replayed in every training forward; "
                f"a micro-batch stops the run when more than {max_unrouted(env):.2%} of its routable tokens have "
                f"no recorded routing ({ENV_MAX_UNROUTED})")
    return False


def sample_ranges(position_ids_flat: np.ndarray) -> list[tuple[int, int]]:
    """Packed sample boundaries, the rule of ``grpo/trainer.py::_find_sample_boundaries``."""
    starts = [0, *(np.flatnonzero(np.diff(position_ids_flat) != 1) + 1).tolist()]
    return list(zip(starts, starts[1:] + [len(position_ids_flat)]))


def coverage(routed: np.ndarray | None, position_ids: np.ndarray, loss_mask: np.ndarray) -> tuple[int, int]:
    """(routable, unrouted) positions of one micro-batch.

    A position is routable when its hidden state reaches a loss token's logits: from its sample's first position up
    to the sample's last loss token, exclusive (the logits at position p predict token p + 1, and attention is
    causal and per document). A routable position is unrouted when its row is missing or marked -1."""
    pos = np.asarray(position_ids).ravel()
    mask = np.asarray(loss_mask).ravel().astype(bool)
    rows = None if routed is None else np.asarray(routed)
    have = 0 if rows is None else rows.shape[0]
    routable = unrouted = 0
    for start, end in sample_ranges(pos):
        loss = np.flatnonzero(mask[start:end])
        if loss.size == 0:
            continue
        last = start + int(loss[-1])
        routable += last - start
        covered_end = min(last, have)
        missing = max(0, last - max(start, covered_end))
        if covered_end > start:
            missing += int((rows[start:covered_end, 0, 0] < 0).sum())
        unrouted += missing
    return routable, unrouted


def mappable(layers_in_rows: int, num_layers, moe_layers) -> bool:
    """Whether ``routing_replay.trainer_rows`` can map rows with this many layers (else the replay is skipped)."""
    if not num_layers:
        return False
    return layers_in_rows == num_layers or (moe_layers is not None and len(moe_layers) == layers_in_rows)


class RoutingCoverage:
    """The r3_corrected coverage gate, called by ``GRPOTrainer._r3_set_rows`` for every micro-batch."""

    def __init__(self, limit: float):
        self.limit = float(limit)

    def observe(self, trainer, mb) -> None:
        routed = mb.get("routed_experts")
        if routed is not None and not mappable(np.asarray(routed).shape[1], trainer._r3_num_layers,
                                               trainer._r3_moe_layers):
            routed = None  # trainer_rows will return None: this micro-batch runs on the trainer's own routing
        routable, unrouted = coverage(routed, mb["position_ids"], mb["loss_mask"])
        stats = trainer._r3_stats
        stats["train/r3_routable_tokens"] = stats.get("train/r3_routable_tokens", 0.0) + float(routable)
        stats["train/r3_unrouted_tokens"] = stats.get("train/r3_unrouted_tokens", 0.0) + float(unrouted)
        if routable and unrouted > self.limit * routable:
            raise RuntimeError(
                f"{PREFIX} r3_corrected: {unrouted} of {routable} routable tokens of a micro-batch have no recorded "
                f"routing (limit {self.limit:.2%}, {ENV_MAX_UNROUTED}); without parity the trainer's own routing "
                "there can differ from the sampler's. Check that orch.routing_replay is set and the rollout requests "
                f"are not streamed, or set {ENV}=exact")

    def check_step(self, summary: dict) -> None:
        """After a step: forwards or rows the native replay rejected ran on the trainer's own routing.

        ``train/r3_bad_rows`` counts (token, layer, forward) rows with an out-of-range expert id, which the replay
        kernel leaves on the trainer's choice. A valid payload never has one (it means wrong layer mapping or a
        payload from another model), so any count stops the run, like a shape mismatch."""
        if summary.get("train/r3_shape_mismatches"):
            raise RuntimeError(f"{PREFIX} r3_corrected: {int(summary['train/r3_shape_mismatches'])} forwards of the "
                               "last step did not match the replay rows and ran without replay")
        if summary.get("train/r3_bad_rows"):
            raise RuntimeError(f"{PREFIX} r3_corrected: {int(summary['train/r3_bad_rows'])} replay rows of the last "
                               "step had an out-of-range expert id and ran on the trainer's own routing")


def is_moe(model_config: dict) -> bool:
    """native_colocate's own test for a model with experts (the branch that calls ``parity_for``)."""
    text = model_config.get("text_config", model_config)
    return bool(text.get("num_experts", text.get("num_local_experts", text.get("n_routed_experts", 0))))


def applied_policy(model_config: dict, env: dict | None = None) -> str:
    """The policy the run applies: the configured one for a MoE model, ``exact`` for a dense one (nothing to replay).

    This is what T120's ``[grpo mismatch]`` line prints, so a dense run with the variable left set does not claim
    r3_corrected. An invalid value still raises."""
    configured = policy(env)
    return configured if is_moe(model_config) else "exact"


def install(trainer, model_config: dict, logger, env: dict | None = None) -> RoutingCoverage | None:
    """native_colocate hook after GRPOTrainer(): arm the coverage gate under r3_corrected for a MoE model.

    A dense model with r3_corrected set gets one warning that the switch does nothing there (no gate)."""
    env = os.environ if env is None else env
    moe = is_moe(model_config)
    configured = policy(env)
    if not moe and configured == "r3_corrected":
        logger.warning(f"{PREFIX} {ENV}=r3_corrected is ignored: the model has no experts, so the run is exact "
                       "(the [grpo mismatch] line says policy=exact)")
    gate = RoutingCoverage(max_unrouted(env)) if moe and configured == "r3_corrected" else None
    trainer.fork_r3_coverage = gate
    return gate
