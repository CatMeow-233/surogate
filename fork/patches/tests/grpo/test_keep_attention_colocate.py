"""Ledger topic T117 under native co-located GRPO, without CUDA.

On the serve path the trainer's first training forward runs while the SharedServer sleeps with its KV released, so
the kept attention slots would take that memory and the next wake could not map it again;
surogate/_fork/keep_attention.py turns the switch off there, before the trainer is built, with one log line.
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


def test_the_serve_path_turns_it_off(caplog):
    env = {kc.ENV: "auto", "OTHER": "1"}
    with caplog.at_level(logging.WARNING, logger="t117-colocate"):
        assert kc.disable_under_sleeping_server("serve", LOG, env)
    assert env == {"OTHER": "1"}
    assert len(caplog.records) == 1 and "[fork T117] SUROGATE_FORK_KEEP_ATTENTION=auto is turned off" in caplog.text


@pytest.mark.parametrize("execution, value", [("training", "auto"), ("serve", "0"), ("serve", None), ("serve", "")])
def test_other_cases_keep_the_environment(execution, value, caplog):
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

    monkeypatch.setenv(kc.ENV, "auto")
    with caplog.at_level(logging.WARNING, logger="t117-colocate"):
        assert kc.disable_under_sleeping_server("serve", LOG)
    assert kc.ENV not in os.environ
    monkeypatch.setenv(kc.ENV, "auto")
    assert not kc.disable_under_sleeping_server("training", LOG)
    assert os.environ[kc.ENV] == "auto"
