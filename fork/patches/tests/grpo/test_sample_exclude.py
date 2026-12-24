"""Per-rollout exclusion from the GRPO baseline (ledger topic T75).

Off (the default) both hooks are identities. On, the kept masks and advantages must
be THOR's: the oracle is THOR's own filter block from `vLLMRollout.generate_sequences`
and its `compute_grpo_outcome_advantage`, both executed from the owner's checkout
(set THOR_ROOT to it; those cases skip without it), with THOR's flat-group rule
(ray_trainer.py: keep a prompt when np.std of its kept rewards is > 0 or it has one
kept sample). The surogate side runs `Buffer.update` and the orchestrator hook, with the
upstream `std_normalized_advantage` at eps 1e-6 through `advantage.type: custom`.
"""

from __future__ import annotations

import ast
import math
import os
import random
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("verifiers")

from surogate._fork import grpo_sample_exclude as exclusion  # noqa: E402
from surogate.core.config.grpo_orch_config import GRPOBufferConfig, GRPOCustomAdvantageConfig  # noqa: E402
from surogate.grpo.orchestrator.advantage import compute_advantages  # noqa: E402
from surogate.grpo.orchestrator.buffer import Buffer  # noqa: E402
from surogate.utils.dict import DictDefault  # noqa: E402

THOR_ROOT = os.environ.get("THOR_ROOT")
needs_thor = pytest.mark.skipif(not THOR_ROOT, reason="set THOR_ROOT to the owner's THOR checkout")
CUSTOM = GRPOCustomAdvantageConfig(DictDefault(dict(
    type="custom", import_path="surogate.grpo.orchestrator.advantage.std_normalized_advantage",
    kwargs=dict(eps=1e-6))))


def rollout(example_id, reward, excluded, length=10):
    tokens = dict(prompt_ids=[1, 2], completion_ids=[3] * length)
    return dict(example_id=example_id, reward=float(reward), task="thor-tir",
                metrics={exclusion.METRIC: float(excluded)}, trajectory=[dict(tokens=tokens)])


def make_buffer():
    config = GRPOBufferConfig(DictDefault(dict(flat_group_filtering=True)))
    dataset = SimpleNamespace(column_names=["example_id", "task"], __len__=lambda self: 0)
    buf = Buffer.__new__(Buffer)  # only update()'s state is needed
    buf.config = config
    buf.example_buffer = defaultdict(dict)
    buf.flat_examples, buf.easy_examples, buf.hard_examples = [], [], []
    buf.example_reward_ema, buf.example_std_ema = {}, {}
    buf.num_examples_per_step = defaultdict(lambda: defaultdict(int))
    buf.num_rollouts_per_step = defaultdict(lambda: defaultdict(int))
    buf.rollout_buffer = []
    buf._wal_path = None
    del dataset
    return buf


def test_off_is_the_identity(monkeypatch):
    monkeypatch.delenv(exclusion.SWITCH, raising=False)
    group = [rollout(0, r, x) for r, x in [(1, 1), (0, 0), (1, 0), (0, 1)]]
    rewards = [r["reward"] for r in group]
    assert exclusion.kept_group_rewards(group, rewards) is rewards
    advantages = compute_advantages(rewards, [10] * 4, 4, CUSTOM)
    out, excluded = exclusion.exclude_samples(group, advantages, 4, CUSTOM)
    assert out is advantages and excluded == [False] * 4


def test_switch_values_are_validated(monkeypatch):
    monkeypatch.setenv(exclusion.SWITCH, "yes")
    with pytest.raises(ValueError):
        exclusion.enabled()
    monkeypatch.setenv(exclusion.SWITCH, "1")
    monkeypatch.setenv(exclusion.MIN_KEPT, "2")
    with pytest.raises(ValueError):
        exclusion.min_kept(16)
    monkeypatch.setenv(exclusion.MIN_KEPT, "0.5")
    assert exclusion.min_kept(16) == 8 and exclusion.min_kept(15) == 8
    monkeypatch.setenv(exclusion.MIN_KEPT, "0")
    assert exclusion.min_kept(16) == 2  # never below 2: one kept rollout has no group to normalize by
    monkeypatch.setenv(exclusion.MIN_KEPT, "0.5")
    assert exclusion.min_kept(2) == 2 and exclusion.min_kept(3) == 2


@pytest.mark.parametrize("group_size, fraction", [(2, "0.5"), (16, "0.05"), (16, "0")])
def test_a_single_kept_rollout_drops_the_group(monkeypatch, group_size, fraction):
    """One kept rollout: std_normalized_advantage gives NaN (std of one value), so the group must not train."""
    monkeypatch.setenv(exclusion.SWITCH, "1")
    monkeypatch.setenv(exclusion.MIN_KEPT, fraction)
    assert math.isnan(compute_advantages([1.0], [10], 1, CUSTOM)[0])  # the reason for the floor of 2
    group = [rollout(3, 1.0, 0)] + [rollout(3, 0.0, 1) for _ in range(group_size - 1)]
    rewards = [r["reward"] for r in group]
    assert exclusion.kept_group_rewards(group, rewards) is None
    advantages = compute_advantages(rewards, [10] * group_size, group_size, CUSTOM)
    out, excluded = exclusion.exclude_samples(group, advantages, group_size, CUSTOM)
    assert out == [0.0] * group_size and excluded == [True] * group_size
    buf = make_buffer()
    buf.config.flat_group_filtering = False  # upstream's default: the flat check would not catch it either
    buf.update(group)
    assert buf.rollout_buffer == []
    # Two kept rollouts are enough.
    group[1] = rollout(3, 0.0, 0)
    out, excluded = exclusion.exclude_samples(group, advantages, group_size, CUSTOM)
    assert all(math.isfinite(a) for a in out) and excluded[:2] == [False, False] and all(excluded[2:])


def test_excluded_rollouts_make_no_training_samples(monkeypatch):
    results = [["a"], ["b1", "b2"], None, ["d"]]
    assert exclusion.drop_excluded(results, [False] * 4) is results
    assert exclusion.drop_excluded(results, [False, True, False, True]) == [["a"], None, None, None]
    with pytest.raises(ValueError):
        exclusion.drop_excluded(results, [True])


GATHER = "results = await asyncio.gather(*futures)"


def test_orchestrator_drops_excluded_samples_before_collecting():
    """grpo_orch.py: the interleave results pass through drop_excluded before the loop that packs them."""
    path = Path(__file__).resolve().parents[4] / "surogate/grpo/orchestrator/grpo_orch.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    orchestrate = next(n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == "orchestrate")
    body = None
    for node in ast.walk(orchestrate):
        stmts = getattr(node, "body", None)
        if isinstance(stmts, list) and any(ast.unparse(s) == GATHER for s in stmts):
            body = stmts
    assert body is not None, "the interleave gather moved"
    lines = [ast.unparse(s) for s in body]
    gather = lines.index(GATHER)
    collect = next(i for i, s in enumerate(body) if isinstance(s, ast.For)
                   and ast.unparse(s.iter) == "zip(train_rollouts, advantages, results)")
    assert lines[gather + 1] == "results = drop_excluded(results, excluded)" and gather + 1 < collect
    assert any(line.startswith("advantages, excluded = exclude_samples(") for line in lines[:gather])


def test_on_recomputes_over_kept_and_drops_small_groups(monkeypatch):
    monkeypatch.setenv(exclusion.SWITCH, "1")
    monkeypatch.setenv(exclusion.MIN_KEPT, "0.5")
    kept_ok = [rollout(7, r, x) for r, x in [(1, 0), (0, 0), (1, 1), (0, 1)]]
    too_few = [rollout(8, r, x) for r, x in [(1, 0), (0, 1), (1, 1), (0, 1)]]
    batch = kept_ok + too_few
    advantages = compute_advantages([r["reward"] for r in batch], [10] * 8, 4, CUSTOM)
    out, excluded = exclusion.exclude_samples(batch, advantages, 4, CUSTOM)
    expected = compute_advantages([1.0, 0.0], [10, 10], 2, CUSTOM)
    assert out[:2] == expected and out[2:] == [0.0] * 6
    assert excluded == [False, False, True, True, True, True, True, True]
    with pytest.raises(ValueError):
        exclusion.exclude_samples(kept_ok[:3] + too_few[:1], advantages[:4], 4, CUSTOM)

    buf = make_buffer()
    buf.update(batch)
    assert buf.rollout_buffer == kept_ok  # the 1-of-4 group is not accepted
    # Flat over the kept rewards: two kept 1.0s with excluded 0.0s is a flat group.
    buf = make_buffer()
    buf.update([rollout(9, r, x) for r, x in [(1, 0), (1, 0), (0, 1), (0, 1)]])
    assert buf.rollout_buffer == [] and len(buf.flat_examples) == 0  # popped only if buffered
    monkeypatch.setenv(exclusion.SWITCH, "0")
    buf = make_buffer()
    buf.update([rollout(9, r, x) for r, x in [(1, 0), (1, 0), (0, 1), (0, 1)]])
    assert len(buf.rollout_buffer) == 4  # upstream keeps it: the excluded zeros make it non-flat


# ---------------------------------------------------------------------------
# THOR as the oracle
# ---------------------------------------------------------------------------


class CharTokenizer:
    """One id per character; THOR's filter only decodes and counts."""

    pad_token = "\x01"  # pad == EOS, as in the Qwen2.5 tokenizers

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(int(i)) for i in ids)


def thor_filter(n, responses, execution_passes):
    """THOR's training-branch filter block, executed from the checkout."""
    from surogate._fork.thor import source as thor_source

    root = Path(THOR_ROOT)
    src = (root / thor_source.ROLLOUT_FILE).read_text(encoding="utf-8")
    tree = ast.parse(src)
    method = thor_source._method(tree, thor_source.ROLLOUT_CLASS, "generate_sequences")
    block = next(node for node in ast.walk(method) if isinstance(node, ast.If)
                 and "filter_abnormal_boxed_string" in ast.unparse(node.test) and node.orelse)
    boxed = thor_source._method(tree, thor_source.ROLLOUT_CLASS, "check_abnormal_boxed_response")
    tok = CharTokenizer()
    owner = SimpleNamespace(tokenizer=tok, sampling_params=SimpleNamespace(n=n))
    ns = {"re": __import__("re"), "torch": torch}
    exec(thor_source._segment(src, boxed), ns)
    owner.check_abnormal_boxed_response = lambda r, last_token_num=100: ns["check_abnormal_boxed_response"](
        owner, r, last_token_num)
    width = max(len(r) for r in responses)
    pad = tok.encode(tok.pad_token)[0]
    response = torch.tensor([r + [pad] * (width - len(r)) for r in responses])
    eos = 1
    is_eos = (response == eos).long()
    attention = torch.logical_not((torch.cumsum(is_eos, dim=1) - is_eos).bool()).int()  # get_eos_mask
    env = dict(math=math, self=owner, response=response, response_attention_mask=attention,
               execution_passes=torch.tensor(execution_passes, dtype=torch.long), validate=False,
               pass_rate_optimization=False, filter_code=True, filter_abnormal_length=True,
               filter_abnormal_boxed_string=True, filter_ratio=0.5, min_response_length=150)
    exec(compile(ast.Module(body=[block], type_ignores=[]), "thor_filter", "exec"), env)
    return env["kept_index"], attention.sum(-1).tolist()


def thor_advantages(rewards, uids):
    from surogate._fork.thor import source as thor_source

    src = (Path(THOR_ROOT) / "verl/trainer/ppo/core_algos.py").read_text(encoding="utf-8")
    ns = {"torch": torch, "defaultdict": defaultdict}
    exec(thor_source._top_level(ast.parse(src), src, ["compute_grpo_outcome_advantage"]), ns)
    scores = torch.zeros(len(rewards), 4)
    scores[:, -1] = torch.tensor(rewards)
    adv, _ = ns["compute_grpo_outcome_advantage"](scores, torch.ones(len(rewards), 4), np.array(uids), epsilon=1e-6)
    return adv[:, 0].tolist()


def synthetic_batch(seed, groups=24, n=16):
    """Responses as character ids (EOS = 1), with THOR's three filter inputs varied per sample."""
    rng = random.Random(seed)
    responses, passes, rewards = [], [], []
    for _ in range(groups):
        p_fail, p_short, p_nobox = rng.choice([(0.0, 0.0, 0.0), (0.2, 0.1, 0.1), (0.5, 0.3, 0.3), (0.9, 0.0, 0.0)])
        p_right = rng.random()
        for _ in range(n):
            body = "x" * (rng.randint(20, 140) if rng.random() < p_short else rng.randint(151, 400))
            tail = "" if rng.random() < p_nobox else "so \\boxed{" + str(rng.randint(0, 9)) + "}"
            ids = [ord(c) for c in body + tail]
            if rng.random() < 0.9:
                ids.append(1)  # EOS
            responses.append(ids)
            passes.append(0 if rng.random() < p_fail else 1)
            rewards.append(float(rng.random() < p_right))
    return responses, passes, rewards


def assert_matches_thor(responses, passes, rewards, n):
    """Kept set and advantages of Buffer.update + exclude_samples equal THOR's for these samples."""
    from surogate._fork.thor import source as thor_source
    from surogate._fork.thor.scoring import flags

    kept_index, _ = thor_filter(n, responses, passes)
    source = thor_source.load(THOR_ROOT)
    tok = CharTokenizer()
    batch = []
    for i, (ids, passed, reward) in enumerate(zip(responses, passes, rewards)):
        f = flags(source, tok, ids, [passed], {1}, source.min_response_length)
        batch.append(rollout(i // n, reward, f.excluded(True, True, True), length=len(ids)))

    # THOR: per-sample keep, group threshold, then flat groups (np.std of kept rewards) out.
    by_uid = defaultdict(list)
    for i, keep in enumerate(kept_index):
        if keep:
            by_uid[i // n].append(i)
    thor_kept = [i for uid, idx in by_uid.items()
                 if np.std([rewards[j] for j in idx]) > 0 or len(idx) == 1 for i in idx]
    thor_adv = dict(zip(thor_kept, thor_advantages([rewards[i] for i in thor_kept], [i // n for i in thor_kept])))

    buf = make_buffer()
    buf.update(batch)
    accepted = buf.rollout_buffer
    advantages = compute_advantages([r["reward"] for r in accepted], [10] * len(accepted), n, CUSTOM)
    out, excluded = exclusion.exclude_samples(accepted, advantages, n, CUSTOM)
    index = {id(r): i for i, r in enumerate(batch)}
    ours = {index[id(r)]: a for r, a, x in zip(accepted, out, excluded) if not x}

    assert sorted(ours) == sorted(thor_kept)
    assert len(thor_kept) > 0 and len(thor_kept) < len(batch)
    # Same eps (1e-6), same fp32 mean and unbiased std over the same kept rewards: bit for bit.
    assert [ours[i] for i in thor_kept] == [thor_adv[i] for i in thor_kept]
    return thor_kept


@needs_thor
@pytest.mark.parametrize("seed", range(6))
def test_kept_masks_and_advantages_match_thor(seed, monkeypatch):
    monkeypatch.setenv(exclusion.SWITCH, "1")
    monkeypatch.setenv(exclusion.MIN_KEPT, "0.5")
    n, groups = 16, 24
    responses, passes, rewards = synthetic_batch(seed, groups, n)
    assert_matches_thor(responses, passes, rewards, n)


def boundary_group():
    """One group of 16: six samples on the length and boxed-window boundaries, ten clearly kept."""
    def answer(length, eos=True):  # valid length `length` (EOS counted, as get_eos_mask does)
        tail = "so \\boxed{1}"
        body = "x" * (length - len(tail) - int(eos))
        return [ord(c) for c in body + tail] + ([1] if eos else [])

    def window(offset):  # the boxed answer starts `offset` tokens before the last non-EOS token's end
        box = "\\boxed{1}"
        return [ord(c) for c in "x" * 200 + box + "y" * (offset - len(box))] + [1]

    cases = [answer(149), answer(150), answer(151), answer(152, eos=False), window(100), window(101)]
    expected_kept = [False, False, True, True, True, False]
    clean = [answer(300) for _ in range(10)]
    return cases + clean, expected_kept + [True] * 10


@needs_thor
def test_filter_boundaries_match_thor(monkeypatch):
    """Valid length 150 is excluded and 151 kept (> 150); a boxed answer 100 tokens from the end is in the window."""
    monkeypatch.setenv(exclusion.SWITCH, "1")
    monkeypatch.setenv(exclusion.MIN_KEPT, "0.5")
    responses, expected = boundary_group()
    rewards = [float(i % 2) for i in range(len(responses))]
    kept = assert_matches_thor(responses, [1] * len(responses), rewards, len(responses))
    assert [i in kept for i in range(len(responses))] == expected


def test_orchestrate_computes_and_excludes_with_the_hook_as_written(monkeypatch, source_block):
    """The advantage block of orchestrate(), executed from the checkout with stand-ins for its inputs."""
    batch = [rollout(7, r, x) for r, x in [(1, 0), (0, 0), (1, 1), (0, 1)]]
    config = SimpleNamespace(rollouts_per_example=4, advantage=CUSTOM)
    expected = compute_advantages([r["reward"] for r in batch], [10] * 4, 4, CUSTOM)

    def run():
        ns = dict(train_rollouts=batch, config=config, compute_advantages=compute_advantages,
                  get_completion_len=lambda r: 10)
        ns, _ = source_block("surogate/grpo/orchestrator/grpo_orch.py", "orchestrate",
                             "example_ids = [r['example_id']", "advantages, excluded = exclude_samples(", ns)
        return ns["advantages"], ns["excluded"]

    monkeypatch.delenv(exclusion.SWITCH, raising=False)
    assert run() == (expected, [False] * 4)  # off: upstream's advantages
    monkeypatch.setenv(exclusion.SWITCH, "1")
    monkeypatch.setenv(exclusion.MIN_KEPT, "0.5")
    assert run() == exclusion.exclude_samples(batch, expected, 4, CUSTOM)
