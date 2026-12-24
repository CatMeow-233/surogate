"""Ledger topic T130 under native co-located GRPO, without CUDA.

On the serve path the trainer's first training forward runs while the SharedServer sleeps with its KV released;
on the training path it runs after begin_training has trimmed the decode page pool. fork_keep_gemm_prepare would plan
and allocate its projection slots from that free memory down to its margin (no row-length floor), and the next wake
or rollout phase could not map the memory again. surogate/_fork/keep_gemm.py turns the switch off on both paths,
before the trainer is built, with one log line (T117's twin, keep_attention.disable_under_sleeping_server).
The tests check the switch's reading against the native parser, which paths turn it off, and the hook's place.
"""

import logging
import re

import pytest

from surogate._fork import keep_gemm as kg

REPO = kg.__file__.rsplit("/surogate/", 1)[0]
LOG = logging.getLogger("t130-colocate")


def read(path):
    with open(f"{REPO}/{path}", encoding="utf-8") as f:
        return f.read()


@pytest.mark.parametrize("value, on", [(None, False), ("", False), ("0", False), ("off", False), ("1", True),
                                       ("on", True)])
def test_reads_the_switch_as_the_native_side_does(value, on):
    assert kg.enabled(value) is on
    header = read("fork/native/include/surogate_fork/keep_gemm.h")
    assert 'if (v.empty() || v == "0" || v == "off") return false;' in header
    assert 'if (v == "1" || v == "on") return true;' in header
    assert 'kSwitch = "SUROGATE_FORK_KEEP_GEMM"' in header and kg.ENV == "SUROGATE_FORK_KEEP_GEMM"


@pytest.mark.parametrize("execution, what", [("serve", "KV memory the sleeping SharedServer released"),
                                             ("training", "decode pages every training phase frees")])
@pytest.mark.parametrize("value", ["1", "on"])
def test_both_paths_turn_it_off(execution, what, value, caplog):
    env = {kg.ENV: value, "SUROGATE_FORK_KEEP_ATTENTION": "auto"}
    with caplog.at_level(logging.WARNING, logger="t130-colocate"):
        assert kg.turn_off_under_sleeping_server(execution, LOG, env)
    assert env == {"SUROGATE_FORK_KEEP_ATTENTION": "auto"}  # T117's variable is keep_attention.py's business
    assert len(caplog.records) == 1
    assert (f"[fork T130] SUROGATE_FORK_KEEP_GEMM={value} is turned off for native co-located GRPO on the "
            f"{execution} path") in caplog.text
    assert what in caplog.text


def test_the_training_path_trims_the_decode_pool_before_each_training_phase():
    """The premise of the training-path turn-off: begin_training frees the decode pages before the training forward."""
    shared = read("surogate/grpo/shared_model.py")
    begin = shared[shared.index("def begin_training("):]
    begin = begin[: begin.index("\n    def ", 1)]
    assert "reset_decode_state()" in begin
    native = read("csrc/src/runtime/dsl/dsl_model_execution.cpp")
    reset = native[native.index("::reset_decode_state("):]
    assert "mDecodePagePool->trim()" in reset[: reset.index("\n}\n")]


@pytest.mark.parametrize("execution, value", [("training", "0"), ("serve", "0"), ("serve", "off"), ("serve", None),
                                              ("serve", ""), ("serve", "yes"), ("training", "yes")])
def test_other_cases_keep_the_environment(execution, value, caplog):
    # "yes" stays for the native side to refuse at the first forward, naming the variable
    env = {} if value is None else {kg.ENV: value}
    before = dict(env)
    with caplog.at_level(logging.WARNING, logger="t130-colocate"):
        assert not kg.turn_off_under_sleeping_server(execution, LOG, env)
    assert env == before and not caplog.records


def test_the_hook_runs_before_the_trainer_is_built():
    text = read("surogate/grpo/native_colocate.py")
    body = text[text.index("def grpo_native_colocate(") :]
    hook = body.index("turn_off_under_sleeping_server(execution, logger)")
    assert body.index("execution = shared_execution(") < hook < body.index("trainer = GRPOTrainer(")
    assert len(re.findall(r"turn_off_under_sleeping_server\(", text)) == 1
