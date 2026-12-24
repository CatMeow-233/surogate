"""Ledger topic T118 (MoE co-located GRPO: replayed routing instead of bitwise parity), without CUDA.

surogate/_fork/moe_rollout_policy.py decides ``moe_rollout_parity`` and gates the replay coverage;
surogate/_fork/prefix_routing.py carries routing rows across prefix restores. The tests check the switch values and
refusals, the coverage arithmetic against hand-counted cases, the gate inside the real ``GRPOTrainer._r3_set_rows``,
and the prefix rows end to end through the real ``DecodeScheduler`` with a stand-in trainer that logs routing the
way ``DslModel::record_routing_capture`` does (a forked state starts with an empty log). Whether r3_corrected trains
as well as exact mode, and how much faster it is, are GPU questions: fork/docs/performance.md.
"""

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from surogate._fork import moe_rollout_policy as mp
from surogate._fork import prefix_routing as pr

REPO = mp.__file__.rsplit("/surogate/", 1)[0]
MOE = dict(model_type="qwen3_moe", num_hidden_layers=4, num_experts=8)
GLM = dict(model_type="glm5_next", num_hidden_layers=4, n_routed_experts=8)


def read(path):
    with open(f"{REPO}/{path}", encoding="utf-8") as f:
        return f.read()


def test_policy_values():
    assert mp.policy({}) == "exact" and mp.policy({mp.ENV: ""}) == "exact"
    assert mp.policy({mp.ENV: " R3_Corrected "}) == "r3_corrected"
    with pytest.raises(ValueError):
        mp.policy({mp.ENV: "r3"})
    assert mp.max_unrouted({}) == mp.DEFAULT_MAX_UNROUTED == 0.01
    assert mp.max_unrouted({mp.ENV_MAX_UNROUTED: "0.25"}) == 0.25
    with pytest.raises(ValueError):
        mp.max_unrouted({mp.ENV_MAX_UNROUTED: "2"})


def test_parity_for():
    log = logging.getLogger("t118")
    replay = SimpleNamespace(routing_replay=True)
    assert mp.parity_for(MOE, replay, log, {}) is True  # exact: upstream
    assert mp.parity_for(MOE, replay, log, {mp.ENV: "r3_corrected"}) is False
    with pytest.raises(ValueError, match="routing_replay"):
        mp.parity_for(MOE, SimpleNamespace(routing_replay=False), log, {mp.ENV: "r3_corrected"})
    with pytest.raises(ValueError, match="GLM"):
        mp.parity_for(GLM, replay, log, {mp.ENV: "r3_corrected"})
    assert mp.parity_for(GLM, replay, log, {}) is True


def test_coverage_counts_positions_that_reach_a_loss_token():
    # Two packed samples: [0, 6) with loss tokens 3..5, [6, 10) with loss tokens 8..9; then 2 pad positions.
    pos = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 0, 1])
    mask = np.array([0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0])
    rows = np.zeros((12, 2, 2), dtype=np.int16)
    # Routable: [0, 5) and [6, 9) = 5 + 3 = 8 positions. The last token of each sample and the pad sample are not.
    assert mp.coverage(rows, pos, mask) == (8, 0)
    rows[5] = -1  # the final token of sample 0: not routable
    rows[10:] = -1  # the pad sample: no loss token
    assert mp.coverage(rows, pos, mask) == (8, 0)
    rows[1] = -1
    rows[7, 0, 0] = -1
    assert mp.coverage(rows, pos, mask) == (8, 2)
    assert mp.coverage(None, pos, mask) == (8, 8)  # no rows at all
    assert mp.coverage(rows[:7], pos, mask) == (8, 1 + 2)  # rows end at 7: positions 7 and 8 are missing


def test_mappable_mirrors_trainer_rows():
    from surogate.grpo.routing_replay import trainer_rows

    rows = np.zeros((3, 2, 1), dtype=np.int16)
    for num_layers, moe_layers in ((2, None), (4, [1, 3]), (4, [1, 2, 3]), (None, [0, 1]), (3, None)):
        expected = num_layers is not None and trainer_rows(rows, 3, num_layers, moe_layers) is not None
        assert mp.mappable(2, num_layers, moe_layers) == expected


class NativeStub:
    def __init__(self):
        self.calls = []

    def set_routing_replay(self, rows):
        self.calls.append(("set", rows.shape))

    def clear_routing_replay(self):
        self.calls.append(("clear",))


def grpo_trainer(trainer_module, gate):
    trainer = trainer_module.GRPOTrainer.__new__(trainer_module.GRPOTrainer)
    trainer.trainer = NativeStub()
    trainer._r3_num_layers, trainer._r3_moe_layers = 2, None
    trainer._r3_active, trainer._r3_stats = False, {}
    trainer.fork_r3_coverage = gate
    return trainer


def micro_batch(rows):
    return {"position_ids": np.array([[0, 1, 2, 3, 4, 5]]), "loss_mask": np.array([[0, 0, 1, 1, 1, 1]]),
            "routed_experts": rows}


def test_the_gate_runs_inside_r3_set_rows(trainer_module):
    gate = mp.RoutingCoverage(0.25)
    trainer = grpo_trainer(trainer_module, gate)
    rows = np.zeros((6, 2, 1), dtype=np.int16)
    trainer._r3_set_rows(micro_batch(rows), 8, 1)
    assert trainer.trainer.calls == [("set", (1, 2, 8, 1))]
    assert trainer._r3_stats["train/r3_routable_tokens"] == 5 and trainer._r3_stats["train/r3_unrouted_tokens"] == 0
    rows[:1] = -1  # 1 of 5: 20%, under the 25% limit
    trainer._r3_set_rows(micro_batch(rows), 8, 1)
    rows[:2] = -1  # 2 of 5: over it, the run stops before the forward
    with pytest.raises(RuntimeError, match="2 of 5 routable tokens"):
        trainer._r3_set_rows(micro_batch(rows), 8, 1)
    assert len([c for c in trainer.trainer.calls if c[0] == "set"]) == 2
    with pytest.raises(RuntimeError):
        trainer._r3_set_rows(micro_batch(np.zeros((6, 3, 1), dtype=np.int16)), 8, 1)  # layers do not map
    with pytest.raises(RuntimeError):
        trainer._r3_set_rows(micro_batch(None), 8, 1)


def test_exact_mode_leaves_r3_set_rows_alone(trainer_module):
    trainer = grpo_trainer(trainer_module, None)
    trainer._r3_set_rows(micro_batch(None), 8, 1)
    assert trainer._r3_stats == {} and trainer.trainer.calls == []


def test_check_step_and_install():
    gate = mp.RoutingCoverage(0.01)
    gate.check_step({"train/r3_replayed_tokens": 3.0})
    with pytest.raises(RuntimeError, match="did not match"):
        gate.check_step({"train/r3_shape_mismatches": 2.0})
    log = logging.getLogger("t118")
    t = SimpleNamespace()
    assert mp.install(t, MOE, log, {}) is None and t.fork_r3_coverage is None
    assert isinstance(mp.install(t, MOE, log, {mp.ENV: "r3_corrected"}), mp.RoutingCoverage)
    assert mp.install(t, dict(model_type="qwen3", num_hidden_layers=2), log, {mp.ENV: "r3_corrected"}) is None


def test_a_dense_model_reports_the_policy_it_runs():
    # T120's line prints applied_policy: a dense run with r3_corrected left set is exact, and says so once.
    dense = dict(model_type="qwen3", num_hidden_layers=2)
    assert mp.applied_policy(dense, {mp.ENV: "r3_corrected"}) == "exact"
    assert mp.applied_policy(dense, {}) == "exact"
    assert mp.applied_policy(MOE, {mp.ENV: "r3_corrected"}) == "r3_corrected"
    assert mp.applied_policy(MOE, {}) == "exact"
    with pytest.raises(ValueError, match=mp.ENV):
        mp.applied_policy(dense, {mp.ENV: "bogus"})
    lines = []
    log = SimpleNamespace(warning=lines.append, info=lines.append)
    mp.install(SimpleNamespace(), dense, log, {mp.ENV: "r3_corrected"})
    assert len(lines) == 1 and "ignored" in lines[0]
    mp.install(SimpleNamespace(), dense, log, {})
    mp.install(SimpleNamespace(), MOE, log, {mp.ENV: "r3_corrected"})
    assert len(lines) == 1


def test_hooks():
    colocate = read("surogate/grpo/native_colocate.py")
    assert "train_config.runtime_config.moe_rollout_parity = parity_for(config, orch_config, logger)" in colocate
    assert "train_config.runtime_config.moe_rollout_parity = True" not in colocate
    assert colocate.index("parity_for(config") < colocate.index("trainer = GRPOTrainer(")
    assert colocate.index("trainer = GRPOTrainer(") < colocate.index("moe_rollout_policy.install(trainer, config, logger)")
    trainer = read("surogate/grpo/trainer.py")
    hook = ("        if getattr(self, \"fork_r3_coverage\", None) is not None:  # fork ledger T118: r3_corrected coverage gate\n"
            "            self.fork_r3_coverage.observe(self, mb)\n"
            "        routed = mb.get(\"routed_experts\")\n")
    assert hook in trainer
    shared = read("surogate/grpo/shared_model.py")
    assert "                wrap(trainer), max_batch=self.capacity," in shared
    # The parity kernels this switch avoids, as named in the module docstring.
    assert "ScopedGlmMatmul matmul_scope(mGlmMatmulKernels, mOptions.rollout_parity());" in read(
        "csrc/src/runtime/executor/compiled_ops_execute_forward.cpp")
    assert "consistent_forward(false);" in read("csrc/src/runtime/attention/flash_attention.cpp")
    # A forked decode state starts with an empty routing log; that is what prefix_routing fills in.
    assert "fork() does not copy it" in read("csrc/src/runtime/executor/glm_decode_state.h")
    assert "state->routing_start = state->length;" in read("csrc/src/runtime/dsl/dsl_model_execution.cpp")


# -- prefix rows end to end ---------------------------------------------------------------------------------------

LAYERS, TOP_K = 3, 2


def expert_rows(tokens, start):
    """The routing a deterministic model would pick: a function of position and token."""
    pos = np.arange(start, start + len(tokens))[:, None, None]
    tok = np.asarray(tokens)[:, None, None]
    return ((pos * 7 + tok * 3 + np.arange(LAYERS)[None, :, None] * 5 + np.arange(TOP_K)[None, None, :]) % 64
            ).astype(np.int16)


class State:
    def __init__(self, length=0, tokens=()):
        self.length, self.tokens = length, list(tokens)
        self.routing, self.start = [], -1

    def fork(self):
        return State(self.length, self.tokens)  # like GlmDecodeState::fork: the routing log is not copied


class RoutingTrainer:
    """Decode sessions and prefixes with routing capture, mirroring record_routing_capture's contiguity rule."""

    batch_size, seq_length = 1, 256

    def __init__(self):
        self.sessions, self.prefixes = {}, {}

    def decode_batch_logits(self, ids, tokens, offsets, resets):
        for row, session in enumerate(ids.tolist()):
            chunk = tokens[offsets[row]:offsets[row + 1]].tolist()
            if resets[row] or session not in self.sessions:
                self.sessions[session] = State()
            state = self.sessions[session]
            logged = sum(len(r) for r in state.routing)
            if state.start < 0 or state.start + logged != state.length:
                state.routing, state.start = [], state.length
            state.routing.append(expert_rows(chunk, state.length))
            state.tokens += chunk
            state.length += len(chunk)
        return np.zeros((len(ids), 4), dtype=np.float32)

    def decode_session_routing(self, session):
        state = self.sessions.get(session)
        if state is None or state.start < 0:
            return None
        return state.start, np.concatenate(state.routing) if state.routing else np.zeros((0, LAYERS, TOP_K), np.int16)

    def cache_decode_prefix(self, session, prefix):
        self.prefixes[prefix] = self.sessions[session].fork()
        return True

    def restore_decode_prefix(self, prefix, session):
        if prefix not in self.prefixes:
            return False
        self.sessions[session] = self.prefixes[prefix].fork()
        return True

    def release_decode_sessions(self, ids):
        for session in ids:
            self.sessions.pop(session, None)

    def release_decode_prefixes(self, prefixes):
        for prefix in prefixes:
            self.prefixes.pop(prefix, None)


def run_group(env):
    from surogate.grpo.decode_scheduler import DecodeScheduler

    native = RoutingTrainer()
    sched = DecodeScheduler(pr.wrap(native, env), max_batch=4, prefill_chunk=64, token_budget=4096, prefix_entries=4)
    prompt = list(range(10, 22))
    try:
        results = []
        for completion in ([40, 41, 42], [50, 51]):
            session = sched.new_session()
            sched.step(session, prompt, reset=True)
            for token in completion:
                sched.step(session, [token])
            results.append((prompt + completion, sched.release(session, cache=True, routing=True)))
        return native, results, sched
    finally:
        sched.close()


def test_restored_sessions_report_rows_from_position_zero():
    native, results, sched = run_group({mp.ENV: "r3_corrected"})
    assert sched.summary()["prefix_cache_hits"] == 1  # the second session started from the first one's prefix
    for tokens, (start, rows) in results:
        assert start == 0
        # Every position the session ran (here every completion token was fed back, the last one included).
        assert np.array_equal(rows, expert_rows(tokens, 0))
    wrapper = sched.trainer
    assert wrapper.restored_rows == len(range(10, 22)) - 1
    assert wrapper._session_base == {}


def test_exact_mode_keeps_upstreams_rows():
    native, results, sched = run_group({})
    assert sched.trainer is native
    (_, (start0, _)), (tokens, (start1, rows1)) = results
    assert start0 == 0 and start1 == len(range(10, 22)) - 1  # upstream: the restored prefix has no rows
    assert np.array_equal(rows1, expert_rows(tokens[start1:], start1))


def test_compose_edge_cases():
    base = expert_rows([1, 2, 3], 0)
    own = (3, expert_rows([4], 3))
    assert pr.compose(None, own) is own
    assert pr.compose(base, None)[0] == 0 and np.array_equal(pr.compose(base, None)[1], base)
    start, rows = pr.compose(base, own)
    assert start == 0 and np.array_equal(rows, expert_rows([1, 2, 3, 4], 0))
    overlap = (2, expert_rows([9, 4], 2))  # the session's own rows win where both exist
    assert np.array_equal(pr.compose(base, overlap)[1][2:], overlap[1])
    gap = (5, expert_rows([4], 5))
    assert pr.compose(base, gap) is gap
    other_dims = (3, np.zeros((1, LAYERS + 1, TOP_K), np.int16))
    assert pr.compose(base, other_dims) is other_dims


def test_wrapper_forgets_released_prefixes_and_sessions():
    native = RoutingTrainer()
    w = pr.PrefixRoutingTrainer(native)
    ids = np.array([7], dtype=np.int64)
    w.decode_batch_logits(ids, np.array([1, 2, 3], dtype=np.int32), np.array([0, 3], dtype=np.int32),
                          np.array([1], dtype=np.int32))
    assert w.cache_decode_prefix(7, 100) and 100 in w._prefix_rows
    assert w.restore_decode_prefix(100, 8) and 8 in w._session_base
    w.release_decode_sessions([8])
    w.release_decode_prefixes([100])
    assert w._prefix_rows == {} and w._session_base == {} and native.prefixes == {}
    assert 8 not in native.sessions  # the release reached the native trainer, which frees the session there
    assert not w.restore_decode_prefix(100, 9) and 9 not in w._session_base


def test_forget_all_drops_restored_session_bases():
    native = RoutingTrainer()
    w = pr.PrefixRoutingTrainer(native)
    w.decode_batch_logits(np.array([7], dtype=np.int64), np.array([1, 2, 3], dtype=np.int32),
                          np.array([0, 3], dtype=np.int32), np.array([1], dtype=np.int32))
    assert w.cache_decode_prefix(7, 100) and w.restore_decode_prefix(100, 8) and 8 in w._session_base
    w.forget_all()
    assert w._prefix_rows == {} and w._session_base == {}


def test_begin_training_drops_the_rows_of_invalidated_prefixes():
    # DecodeScheduler.invalidate_prefixes (begin_training, every phase) forgets every prefix without calling the
    # trainer, and prefix ids only grow: without forget() the wrapper kept every phase's rows (host memory grew).
    from surogate.grpo.decode_scheduler import DecodeScheduler

    native = RoutingTrainer()
    sched = DecodeScheduler(pr.wrap(native, {mp.ENV: "r3_corrected"}), max_batch=4, prefill_chunk=64,
                            token_budget=1 << 20, prefix_entries=4)
    server = SimpleNamespace(persistent_decode=False, scheduler=sched, condition=__import__("threading").Condition(),
                             active=0, sleeping=False)
    from surogate.grpo.shared_model import SharedModelServer

    try:
        sizes = []
        for phase in range(4):
            for group in range(4):
                prompt = list(range(100 * phase + 10 * group, 100 * phase + 10 * group + 12))
                for completion in ([40, 41], [50, 51]):
                    session = sched.new_session()
                    sched.step(session, prompt, reset=True)
                    for token in completion:
                        sched.step(session, [token])
                    sched.release(session, cache=True, routing=True)
            assert len(sched.trainer._prefix_rows) <= 4  # never more than the scheduler holds
            SharedModelServer.begin_training(server)
            sizes.append((len(sched.prefixes), len(sched.trainer._prefix_rows), len(sched.trainer._session_base)))
        assert sizes == [(0, 0, 0)] * 4
    finally:
        sched.close()
    pr.forget(native)  # exact mode: the scheduler holds the trainer itself, forget is a no-op
    shared = read("surogate/grpo/shared_model.py")
    assert ("            self.scheduler.invalidate_prefixes()\n"
            "            from surogate._fork.prefix_routing import forget") in shared
    assert "            forget(self.scheduler.trainer)\n" in shared
    # The premise: upstream's invalidation does not tell the trainer.
    source = read("surogate/grpo/decode_scheduler.py")
    body = source[source.index("    def invalidate_prefixes(self):"):source.index("    def summary(self):")]
    assert "self.trainer" not in body


def test_models_whose_topk_the_replay_skips_are_refused():
    log = logging.getLogger("t118")
    replay = SimpleNamespace(routing_replay=True)
    env = {mp.ENV: "r3_corrected"}
    for model_type in mp.UNREPLAYED_TYPES:
        config = dict(model_type=model_type, num_hidden_layers=4, num_experts=8)
        with pytest.raises(ValueError, match="correction bias or index sorting"):
            mp.parity_for(config, replay, log, env)
        assert mp.parity_for(config, replay, log, {}) is True  # exact: upstream
    wrapped = dict(model_type="wrapper_vl", text_config=dict(model_type="laguna", num_experts=8))
    with pytest.raises(ValueError, match="laguna"):
        mp.parity_for(wrapped, replay, log, env)
    for keys in (dict(topk_method="noaux_tc"), dict(use_expert_bias=True)):
        with pytest.raises(ValueError, match="correction bias"):
            mp.parity_for(dict(MOE, **keys), replay, log, env)
    for ok in ("qwen3_moe", "qwen3_5_moe", "qwen4_exp", "gemma4"):
        assert mp.parity_for(dict(MOE, model_type=ok), replay, log, env) is False
    # The premise: moe_topk.cpp replays only without correction bias, rounding and index sorting, and counts nothing.
    topk = read("csrc/src/runtime/ops/moe_topk.cpp")
    assert "if (correction_bias == nullptr && rounding_scale <= 0.0f && !sort_by_index) {" in topk
    # Every DSL model whose MoE top-k gets a correction bias or index sorting is in the list (or is GLM).
    import glob
    import re

    steering = ("LagunaMoEExperts", "NemotronMoEExperts", "DeepseekV4MoEExperts", "GptOssMoEExperts")
    modules = read("surogate/dsl/modules/moe.py") + read("surogate/dsl/modules/deepseek_v4.py")
    for cls in steering:
        assert f"class {cls}(" in modules
    found = set()
    for path in sorted(glob.glob(f"{REPO}/surogate/dsl/blocks/*.py")):
        text = open(path, encoding="utf-8").read()
        name = path.rsplit("/", 1)[1][:-3]
        if any(cls in text for cls in steering) or "e_score_correction_bias" in text:
            found.add(name)
    for path in sorted(glob.glob(f"{REPO}/surogate/dsl/models/*.py")):
        text = open(path, encoding="utf-8").read()
        name = path.rsplit("/", 1)[1][:-3]
        if name in found or any(cls in text for cls in steering) or '"e_score_correction_bias"' in text:
            for model_type in re.findall(r'model_type="([a-z0-9_]+)"', text):
                assert model_type in mp.UNREPLAYED_TYPES or model_type in mp.GLM_TYPES, (path, model_type)
                found.add(model_type)
    assert set(mp.UNREPLAYED_TYPES) <= found


def payload(start, n, value=1):
    import base64

    arr = np.full((n, LAYERS, TOP_K), value, dtype=np.int16)
    return {"data": base64.b64encode(arr.tobytes()).decode(), "shape": [n, LAYERS, TOP_K], "start": start,
            "dtype": "int16"}


def two_turns(monkeypatch, env):
    from surogate.grpo.routing_replay import SampleRouting

    for key in (mp.ENV,):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    s = SampleRouting()
    s.add_step(10, 5, payload(0, 14, 1))  # turn 1 ran [0, 14): its final sampled token (14) never ran
    s.add_step(18, 4, payload(0, 21, 2))  # turn 2 ran [0, 21), position 14 included
    return np.frombuffer(s.result()[0], dtype="<i2").reshape(-1, LAYERS, TOP_K)


def test_multi_turn_samples_fill_each_earlier_turns_final_token(monkeypatch):
    pos = np.arange(22)
    mask = np.zeros(22, dtype=int)
    mask[10:15] = 1
    mask[18:22] = 1
    rows = two_turns(monkeypatch, {mp.ENV: "r3_corrected"})
    assert np.flatnonzero(rows[:, 0, 0] < 0).tolist() == [21]  # only the sample's own last token
    assert rows[14, 0, 0] == 2 and rows[13, 0, 0] == 1  # turn 2's prefill row; turn 1 keeps its completion rows
    assert rows[0, 0, 0] == 2 and rows[17, 0, 0] == 2  # prompt positions: the latest request (upstream rule)
    assert mp.coverage(rows, pos, mask) == (21, 0)
    gate = mp.RoutingCoverage(0.01)
    stub = SimpleNamespace(_r3_num_layers=LAYERS, _r3_moe_layers=None, _r3_stats={})
    gate.observe(stub, {"routed_experts": rows, "position_ids": pos, "loss_mask": mask})
    # exact: upstream's rows bit for bit, position 14 stays -1 (and the gate would trip at 1 of 21)
    upstream = two_turns(monkeypatch, {})
    assert np.flatnonzero(upstream[:, 0, 0] < 0).tolist() == [14, 21]
    assert np.array_equal(np.delete(upstream, 14, 0), np.delete(rows, 14, 0))
    assert mp.coverage(upstream, pos, mask) == (21, 1)
    with pytest.raises(RuntimeError, match="1 of 21"):
        gate.observe(stub, {"routed_experts": upstream, "position_ids": pos, "loss_mask": mask})
    source = read("surogate/grpo/routing_replay.py")
    assert ("                    take = ~self.generated[lo:hi]  # completion rows already owned by their generating"
            " request\n                    if self.fill_generated:\n"
            "                        take |= self.rows[lo:hi, 0, 0] < 0\n") in source


def test_expert_zero_is_a_recorded_row(monkeypatch):
    # Expert id 0 is valid: only a negative id marks a position without a row. Turn 1's completion rows (expert 0)
    # stay its own under r3_corrected; only its final sampled token, which never ran, takes turn 2's prefill row.
    from surogate.grpo.routing_replay import SampleRouting

    monkeypatch.setenv(mp.ENV, "r3_corrected")
    s = SampleRouting()
    s.add_step(10, 5, payload(0, 14, 0))
    s.add_step(18, 4, payload(0, 21, 2))
    rows = np.frombuffer(s.result()[0], dtype="<i2").reshape(-1, LAYERS, TOP_K)
    assert (rows[10:14] == 0).all() and rows[14, 0, 0] == 2 and rows[21, 0, 0] < 0


def test_the_gate_sums_its_counts_over_micro_batches(monkeypatch):
    pos = np.arange(22)
    mask = np.zeros(22, dtype=int)
    mask[10:15] = 1
    mask[18:22] = 1
    upstream = two_turns(monkeypatch, {})  # 1 of 21 routable tokens without a row
    gate = mp.RoutingCoverage(0.1)
    stub = SimpleNamespace(_r3_num_layers=LAYERS, _r3_moe_layers=None, _r3_stats={})
    for _ in range(2):
        gate.observe(stub, {"routed_experts": upstream, "position_ids": pos, "loss_mask": mask})
    assert stub._r3_stats == {"train/r3_routable_tokens": 42.0, "train/r3_unrouted_tokens": 2.0}


def test_check_step_stops_on_bad_rows():
    gate = mp.RoutingCoverage(0.01)
    gate.check_step({"train/r3_bad_rows": 0.0, "train/r3_shape_mismatches": 0.0})
    with pytest.raises(RuntimeError, match="out-of-range expert id"):
        gate.check_step({"train/r3_bad_rows": 3.0})
    # The premise: the replay kernel leaves such rows on the trainer's choice and only counts them.
    kernel = read("csrc/src/kernels/moe/moe_topk.cu")
    assert "if (bad_rows) atomicAdd(bad_rows, 1);" in kernel


def test_install_without_env_reads_the_process_environment(monkeypatch):
    """native_colocate calls install without env: the policy comes from os.environ."""
    log = logging.getLogger("t118")
    t = SimpleNamespace()
    monkeypatch.setenv(mp.ENV, "r3_corrected")
    assert isinstance(mp.install(t, MOE, log), mp.RoutingCoverage) and t.fork_r3_coverage is not None
    monkeypatch.delenv(mp.ENV)
    assert mp.install(t, MOE, log) is None and t.fork_r3_coverage is None
