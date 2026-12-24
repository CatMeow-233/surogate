"""Ledger topic T50 (packed evaluation for native SFT, surogate/_fork/packed_eval.py), runnable without CUDA.

The fork module is driven through a stand-in wrapper whose eval loader serves padded rows as the native DataLoader
does and whose ``validate`` is an FP64 oracle of one forward pass: a token's loss depends on every earlier token of
its document and on their position ids, where a document ends at a position that does not advance by one and at the
end of each row (the engine's document masking). Packed and padded evaluation must then give the same token-weighted
loss up to the float32 rounding of each ``validate`` result, and an oracle that lets rows attend to each other must
not. The pins check the engine code these premises rest on and the hook in ``SurogateTrainerWrapper.run_evaluation``.
"""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from surogate._fork import packed_eval  # noqa: E402

T, B = 64, 2


def row_terms(tokens_row, targets_row, positions_row, leaky=False):
    """FP64 (loss sum, supervised count) of one row: each target's loss depends on its document's prefix."""
    total, count, start = 0.0, 0, 0
    for t in range(T):
        if t and not leaky and positions_row[t] != positions_row[t - 1] + 1:
            start = t
        if targets_row[t] != -100:
            tokens = tokens_row[start : t + 1].astype(np.float64)
            pos = positions_row[start : t + 1].astype(np.float64)
            total += np.log1p(np.sum(np.sin(0.37 * tokens + 0.11 * pos)) ** 2 + 1e-3 * targets_row[t])
            count += 1
    return total, count


def oracle(leaky=False):
    """validate(inputs, targets, positions) -> float32 token mean; records the calls."""
    calls = []

    def validate(inputs, targets, positions=None):
        assert inputs.shape == targets.shape == (B, T) and inputs.dtype == np.int32
        total, count = 0.0, 0
        for b in range(B):
            row_total, row_count = row_terms(inputs[b], targets[b], positions[b], leaky)
            total += row_total
            count += row_count
        calls.append((total, count))
        return np.float32(total / count if count else 0.0)

    validate.calls = calls
    return validate


def engine_oracle(gpus, ep_size):
    """validate as MultiGPUPyTrainer::validate runs it on ``gpus`` ranks.

    Rank ``i`` copies host row block ``host_batch_row_for_local_rank(i, ep_size)`` (``i // ep_size`` with
    expert parallelism); ``execute_eval`` divides the CE sum over all ranks by the supervised count
    all-reduced over all ranks.
    """

    def validate(inputs, targets, positions=None):
        per_rank = inputs.shape[0] // gpus
        total, count = 0.0, 0
        for rank in range(gpus):
            block = rank // ep_size if ep_size > 1 else rank
            for b in range(block * per_rank, (block + 1) * per_rank):
                row_total, row_count = row_terms(inputs[b], targets[b], positions[b])
                total += row_total
                count += row_count
        return np.float32(total / count if count else 0.0)

    return validate


def padded_rows(seed=0, count=13):
    """Padded eval rows as _write_padded_vectorized writes them: prompt unsupervised, answer supervised."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(count):
        length = int(rng.integers(4, T + 1))
        tokens = np.zeros(T, np.int32)
        tokens[:length] = rng.integers(1, 500, length)
        targets = np.full(T, -100, np.int32)
        prompt = int(rng.integers(1, length))
        targets[prompt - 1 : length - 1] = tokens[prompt:length]
        rows.append((tokens, targets, np.arange(T, dtype=np.int32)))
    return rows


class Loader:
    """The calls run_evaluation makes on the native DataLoader, over a list of padded rows."""

    def __init__(self, rows):
        self.rows, self.index, self.seed = rows, 0, 7

    def set_state(self, seed, epoch, file_index, chunk_index):
        assert (seed, epoch, file_index, chunk_index) == (self.seed, 0, 0, 0)
        self.index = 0

    def has_next(self):
        return self.index + B <= len(self.rows)

    def load_batch(self, inputs, targets, positions=None):
        for b in range(B):
            tokens, labels, pos = self.rows[self.index + b]
            inputs[b], targets[b] = tokens, labels
            if positions is not None:
                positions[b] = pos
        self.index += B


def wrapper(rows, validate, **config):
    values = dict(
        gpus=1,
        runtime_config=SimpleNamespace(doc_masking=True, dsl_ir_json=None),
        tokenizer=SimpleNamespace(pad_token_id=0),
    )
    values.update(config)
    return SimpleNamespace(
        config=SimpleNamespace(**values), eval_loader=Loader(rows), trainer=SimpleNamespace(validate=validate)
    )


def buffers(positions=True):
    return np.zeros((B, T), np.int32), np.zeros((B, T), np.int32), np.zeros((B, T), np.int32) if positions else None


def evaluate(monkeypatch, mode, rows, validate, max_steps=100, positions=True, **config):
    monkeypatch.setenv(packed_eval.ENV, mode)
    return packed_eval.run_evaluation(wrapper(rows, validate, **config), *buffers(positions), max_steps)


def exact_token_mean(rows):
    """The FP64 token-weighted loss over every supervised token of the rows (the oracle, unrounded)."""
    validate = oracle()
    for i in range(0, len(rows) - B + 1, B):
        validate(*(np.stack(part) for part in zip(*rows[i : i + B], strict=True)))
    return supervised_total(validate) / supervised(validate), supervised(validate)


def supervised(validate):
    return sum(count for _, count in validate.calls)


def supervised_total(validate):
    return sum(total for total, _ in validate.calls)


def test_off_leaves_upstreams_loop(monkeypatch):
    monkeypatch.delenv(packed_eval.ENV, raising=False)
    assert packed_eval.run_evaluation(None, None, None, None, 100) is None
    monkeypatch.setenv(packed_eval.ENV, "off")
    assert packed_eval.run_evaluation(None, None, None, None, 100) is None
    monkeypatch.setenv(packed_eval.ENV, "1")
    with pytest.raises(ValueError, match="must be one of off, padded, packed"):
        packed_eval.run_evaluation(None, None, None, None, 100)


def test_packed_and_padded_give_the_same_token_weighted_loss(monkeypatch):
    rows = padded_rows()
    expected, count = exact_token_mean(rows)
    padded_validate, packed_validate = oracle(), oracle()
    padded = evaluate(monkeypatch, "padded", rows, padded_validate)
    packed = evaluate(monkeypatch, "packed", rows, packed_validate)
    # The same 12 rows (6 loader batches; the 13th row is in no full batch), the same supervised tokens.
    assert padded[2] == 6 and supervised(padded_validate) == count
    assert supervised(packed_validate) == count
    assert packed[2] < padded[2]
    assert abs(padded[0] - expected) <= 1e-6 * expected
    assert abs(packed[0] - expected) <= 1e-6 * expected


def test_the_oracle_sees_rows_attending_to_each_other(monkeypatch):
    """Without document boundaries the packed loss changes: the equality above is a real check."""
    rows = padded_rows()
    expected, _ = exact_token_mean(rows)
    leaky = evaluate(monkeypatch, "packed", rows, oracle(leaky=True))
    assert abs(leaky[0] - expected) > 1e-3 * expected


def test_upstreams_mean_of_batch_means_is_a_different_statistic(monkeypatch):
    rows = padded_rows()
    validate = oracle()
    weighted = evaluate(monkeypatch, "padded", rows, validate)[0]
    means = [float(validate(*(np.stack(p) for p in zip(*rows[i : i + B], strict=True)))) for i in range(0, 12, B)]
    assert abs(float(np.mean(means)) - weighted) > 1e-4 * weighted


def test_max_steps_bounds_the_rows_as_upstream_does(monkeypatch):
    rows = padded_rows(count=40)
    validate = oracle()
    evaluate(monkeypatch, "packed", rows, validate, max_steps=3)
    _, count = exact_token_mean(rows[: 3 * B])
    assert supervised(validate) == count


@pytest.mark.parametrize(("gpus", "ep_size"), [(2, 1), (2, 2)])
def test_padded_weights_by_the_rows_validate_reads(monkeypatch, gpus, ep_size):
    """With ep_size > 1 both ranks of an EP group evaluate the same host row block; the others are never read."""
    rows = padded_rows(count=12)
    read = [row for i, row in enumerate(rows) if i % B < (gpus // ep_size) * (B // gpus)]
    total = count = 0.0
    for tokens, targets, positions in read:
        row_total, row_count = row_terms(tokens, targets, positions)
        total, count = total + row_total, count + row_count
    loss = evaluate(monkeypatch, "padded", rows, engine_oracle(gpus, ep_size), gpus=gpus, ep_size=ep_size)[0]
    assert abs(loss - total / count) <= 1e-6 * total / count
    assert packed_eval.engine_rows(SimpleNamespace(gpus=gpus, ep_size=ep_size), B) == len(read) // (len(rows) // B)


def test_engine_rows_refuses_a_batch_that_does_not_split():
    with pytest.raises(ValueError, match="does not split"):
        packed_eval.engine_rows(SimpleNamespace(gpus=4, ep_size=2), 6)
    assert packed_eval.engine_rows(SimpleNamespace(gpus=4, ep_size=2), 8) == 4
    assert packed_eval.engine_rows(SimpleNamespace(gpus=1, ep_size=1), 3) == 3


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"gpus": 2}, "one GPU"),
        ({"ep_size": 2}, "ep_size > 1"),
        ({"runtime_config": SimpleNamespace(doc_masking=False, dsl_ir_json=None)}, "doc_masking is off"),
        ({"positions": False}, "MRoPE"),
        ({"stream": True}, "does not start at position 0"),
    ],
)
def test_packed_falls_back_to_padded_when_rows_cannot_be_isolated(monkeypatch, changes, reason):
    rows = padded_rows()
    if changes.pop("stream", False):
        tokens, targets, _ = rows[3]
        rows[3] = (tokens, targets, np.arange(5, 5 + T, dtype=np.int32))
    positions = changes.pop("positions", True)
    warnings = []
    monkeypatch.setattr(
        "surogate.utils.logger.get_logger", lambda: SimpleNamespace(warning=warnings.append, info=lambda _: None)
    )
    monkeypatch.setattr(packed_eval, "_warned", set())

    def validate(inputs, targets, positions=None):
        return oracle()(
            inputs, targets, np.tile(np.arange(T, dtype=np.int32), (B, 1)) if positions is None else positions
        )

    result = evaluate(monkeypatch, "packed", rows, validate, positions=positions, **changes)
    assert result[2] == 6 and len(warnings) == 1 and reason in warnings[0]


def test_unverified_token_mixers_fall_back(monkeypatch):
    monkeypatch.setattr(
        "surogate.train.row_packing.document_isolation_problem", lambda ir: "the model mixes tokens with x"
    )
    assert packed_eval.packing_problem(wrapper([], oracle()), np.zeros((B, T), np.int32)) == (
        "the model mixes tokens with x"
    )


def test_run_evaluation_calls_the_fork_first():
    tree = ast.parse((REPO / "surogate/train/trainer.py").read_text(encoding="utf-8"))
    method = next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "run_evaluation"
    )
    body = method.body[1:] if ast.get_docstring(method) is not None else method.body
    source = [ast.unparse(statement) for statement in body[:3]]
    assert source == [
        "from surogate._fork.packed_eval import run_evaluation as fork_evaluation",
        "forked = fork_evaluation(self, in_tokens, out_tokens, pos_ids, max_steps)",
        "if forked is not None:\n    return forked",
    ]
    assert ast.unparse(body[3]).startswith("if max_steps == 0:")
    # The fork reads the eval rows as upstream's loop does; a change there must be mirrored in packed_eval.py.
    upstream = "\n".join(ast.unparse(statement) for statement in body[3:])
    for call in (
        "self.eval_loader.set_state(self.eval_loader.seed, 0, 0, 0)",
        "while self.eval_loader.has_next() and (max_steps < 0 or batches < max_steps):",
        "self.eval_loader.load_batch(in_tokens, out_tokens, pos_ids)",
        "loss = self.trainer.validate(in_tokens, out_tokens, pos_ids)",
        "self.eval_loader.load_batch(in_tokens, out_tokens)",
        "loss = self.trainer.validate(in_tokens, out_tokens)",
        "return (total_loss / batches, int((time.time() - start_time) * 1000), batches)",
    ):
        assert call in upstream, call



def test_a_bad_value_fails_when_the_wrapper_is_built():
    # Checked at construction, right after T100's prepare_attempt, not first at step eval_steps (where the run
    # would end before that step's checkpoint); run_evaluation still reads the value at every evaluation.
    tree = ast.parse((REPO / "surogate/train/trainer.py").read_text(encoding="utf-8"))
    wrapper_class = next(node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
                         and node.name == "SurogateTrainerWrapper")
    init = next(node for node in wrapper_class.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    source = [ast.unparse(statement) for statement in init.body[:6]]
    assert source[2:6] == [
        "self.config = config",
        "from surogate._fork.packed_eval import eval_packing_mode",
        "eval_packing_mode()",
        "self._block_types = None",
    ]

def squashed(path: str) -> str:
    return " ".join((REPO / path).read_text(encoding="utf-8").split())


def test_engine_premises():
    # The eval split is always written padded, one example per window.
    assert '(val_dataset, "validation", False)' in squashed("surogate/train/tokenize.py")
    # validate() takes its document geometry from the position ids it is given.
    execution = squashed("csrc/src/runtime/dsl/dsl_model_execution.cpp")
    assert (
        "causal_lm_profile().apply_doc_masking(*mExecutor, mOptions, mModelConfig, inputs, position_ids, micro_step)"
        in execution
    )
    # The eval loss is the CE sum over the count of targets other than -100, all-reduced over the ranks.
    executor = squashed("csrc/src/runtime/executor/graph_executor.cpp")
    assert "*rs.LossHost /= avg_valid;" in executor and "rs.ValidTokenCount" in executor
    assert "comm.all_reduce_sum_int(rs.ValidTokenCount.template get<int>(), /*n=*/1, rs.MainStream);" in executor
    # The rows validate() reads (engine_rows): ranks of one EP group copy the same host row block.
    binding = squashed("csrc/src/binding/py_train.cpp")
    assert (
        "inline int host_batch_row_for_local_rank(int local_rank, int ep_size) {"
        " // Default EP behavior: ranks in the same EP group consume the same host row."
        " // This keeps non-expert forward/backward numerically aligned across EP ranks."
        " if (ep_size > 1) { return local_rank / ep_size; } return local_rank; }"
    ) in binding
    validate = binding[binding.index("float MultiGPUPyTrainer::validate(") :]
    validate = validate[: validate.index("float MultiGPUPyTrainer::validate_chunked(")]
    assert "const int src_row = host_batch_row_for_local_rank(i, ep_size);" in validate
    assert "std::memcpy(tb, targets + src_row * B * T, B * T * sizeof(std::int32_t));" in validate
    # T18: an eager call with more documents than the captured cap runs exact geometry.
    assert "mForkExactCuSeqlensCpu" in executor
    # RowPacker keeps the interface the module uses.
    from surogate.train.row_packing import PackedStep, RowPacker

    assert {"inputs", "targets", "positions", "rows", "packed_rows", "real_tokens"} <= set(
        PackedStep.__dataclass_fields__
    )
    assert callable(RowPacker.add_batch) and callable(RowPacker.build)


def test_the_runtime_ir_reaches_the_isolation_check(monkeypatch):
    """packing_problem hands document_isolation_problem the IR of runtime_config, as production configs carry it."""
    import json

    from surogate.train import row_packing

    monkeypatch.delenv("SUROGATE_ALLOW_UNVERIFIED_ROW_PACKING", raising=False)
    monkeypatch.setattr(row_packing, "linear_attention_doc_boundaries", lambda: False)
    positions = np.zeros((B, T), np.int32)
    for op in ("chunk_gated_delta_rule", "mamba_ssm_scan"):
        runtime = SimpleNamespace(doc_masking=True, dsl_ir_json=json.dumps({"ops": [{"op": "matmul"}, {"op": op}]}))
        problem = packed_eval.packing_problem(wrapper([], oracle(), runtime_config=runtime), positions)
        assert problem is not None and op in problem
    plain = SimpleNamespace(doc_masking=True, dsl_ir_json=json.dumps({"ops": [{"op": "matmul"}]}))
    assert packed_eval.packing_problem(wrapper([], oracle(), runtime_config=plain), positions) is None
