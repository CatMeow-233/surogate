"""Ledger topic T117 under native co-located GRPO, without CUDA.

On the serve path the trainer's first training forward runs while the SharedServer sleeps with its KV released, so
the kept attention slots would take that memory and the next wake could not map it again; on the training path every
training phase first trims the decode page pool, so the slots would take the pages the next rollout phase needs.
surogate/_fork/keep_attention.py turns the switch off on both paths, before the trainer is built, with one log line.
The tests check the native switch's reading, which paths turn it off, and the hook's place in grpo_native_colocate.
"""

import logging
import re

import pytest

from surogate._fork import keep_attention as kc

REPO = kc.__file__.rsplit("/surogate/", 1)[0]
LOG = logging.getLogger("t117-colocate")


def read(path):
    with open(f"{REPO}/{path}", encoding="utf-8") as f:
        return f.read()


@pytest.mark.parametrize(
    "value, n",
    [(None, 0), ("", 0), ("0", 0), ("auto", 8192), ("16384", 16384), ("1", 1), ("on", 0), ("-1", 0), ("8k", 0),
     ("\u0661\u0662", 0), (str((1 << 40) + 1), 0)],
)
def test_reads_the_switch_as_the_native_side_does(value, n):
    assert kc.min_row_len(value) == n
    # the header's parser, for the values both sides can be given
    header = read("fork/native/include/surogate_fork/keep_attention.h")
    assert "constexpr long kAutoMinRowLen = 8192;" in header
    assert 'if (v == "auto") return kAutoMinRowLen;' in header
    assert "if (n > (1L << 40)) return 0;" in header


@pytest.mark.parametrize("execution, what", [("serve", "KV memory the sleeping SharedServer released"),
                                             ("training", "decode pages every training phase frees")])
def test_both_paths_turn_it_off(execution, what, caplog):
    env = {kc.ENV: "auto", "OTHER": "1"}
    with caplog.at_level(logging.WARNING, logger="t117-colocate"):
        assert kc.disable_under_sleeping_server(execution, LOG, env)
    assert env == {"OTHER": "1"}
    assert len(caplog.records) == 1
    assert f"[fork T117] SUROGATE_FORK_KEEP_ATTENTION=auto is turned off for native co-located GRPO on the {execution} path" in caplog.text
    assert what in caplog.text


def test_the_training_path_trims_the_decode_pool_before_each_training_phase():
    """The premise of the training-path refusal: begin_training frees the decode pages before the training forward."""
    shared = read("surogate/grpo/shared_model.py")
    begin = shared[shared.index("def begin_training("):]
    begin = begin[: begin.index("\n    def ", 1)]
    assert "reset_decode_state()" in begin
    native = read("csrc/src/runtime/dsl/dsl_model_execution.cpp")
    reset = native[native.index("::reset_decode_state("):]
    assert "mDecodePagePool->trim()" in reset[: reset.index("\n}\n")]


@pytest.mark.parametrize("execution, value", [("training", "0"), ("serve", "0"), ("serve", None), ("serve", ""),
                                              ("training", "on")])
def test_off_values_keep_the_environment(execution, value, caplog):
    env = {} if value is None else {kc.ENV: value}
    before = dict(env)
    with caplog.at_level(logging.WARNING, logger="t117-colocate"):
        assert not kc.disable_under_sleeping_server(execution, LOG, env)
    assert env == before and not caplog.records


def test_the_hook_runs_before_the_trainer_is_built():
    text = read("surogate/grpo/native_colocate.py")
    body = text[text.index("def grpo_native_colocate(") :]
    hook = body.index("disable_under_sleeping_server(execution, logger)")
    assert body.index("execution = shared_execution(") < hook < body.index("trainer = GRPOTrainer(")
    assert len(re.findall(r"disable_under_sleeping_server\(", text)) == 1


def test_without_env_it_edits_the_process_environment(monkeypatch, caplog):
    """grpo_native_colocate passes no env: the switch is removed from os.environ itself."""
    import os

    # the call edits os.environ itself: keep T133's switch of the caller's environment out of its reach
    monkeypatch.delenv(kc.GDN_KEEP_ENV, raising=False)
    for execution in ("serve", "training"):
        monkeypatch.setenv(kc.ENV, "auto")
        with caplog.at_level(logging.WARNING, logger="t117-colocate"):
            assert kc.disable_under_sleeping_server(execution, LOG)
        assert kc.ENV not in os.environ
    monkeypatch.setenv(kc.ENV, "0")
    assert not kc.disable_under_sleeping_server("training", LOG)
    assert os.environ[kc.ENV] == "0"
