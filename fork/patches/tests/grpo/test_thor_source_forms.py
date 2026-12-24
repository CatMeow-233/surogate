"""T75: the sandbox limits are read from THOR's source in both forms it has had.

Runs without a THOR checkout. The two snippets are reduced copies of the methods
`surogate._fork.thor.source` reads, before and after THOR made the limits configurable.
"""

import ast
import textwrap

import pytest

from surogate._fork.thor import source

LITERAL = """
class vLLMRollout:
    def send_request(self, json_data):
        return requests.post(url, json=json_data, timeout=20)

    def code_interpreter_batch_call(self, tool_inputs, timeout=30):
        max_workers = 8
"""
CONFIGURABLE = """
class vLLMRollout:
    def send_request(self, json_data):
        return requests.post(url, json=json_data, timeout=self.config.get('sandbox_request_timeout', 21))

    def code_interpreter_batch_call(self, tool_inputs, timeout=None):
        if timeout is None:
            timeout = self.config.get('sandbox_run_timeout', 31)
        max_workers = self.config.get('sandbox_max_workers', 9)
"""


def limits(src):
    tree = ast.parse(textwrap.dedent(src))
    batch = source._method(tree, source.ROLLOUT_CLASS, "code_interpreter_batch_call")
    send = source._method(tree, source.ROLLOUT_CLASS, "send_request")
    return source._keyword(send, "post", "timeout"), source._run_timeout(batch), source._literals(batch, "max_workers")


@pytest.mark.parametrize("src, expected", [(LITERAL, (20, 30, [8])), (CONFIGURABLE, (21, 31, [9]))])
def test_limits_are_read_in_both_forms(src, expected):
    assert limits(src) == expected


@pytest.mark.parametrize("old, new", [
    ("self.config.get('sandbox_max_workers', 9)", "os.cpu_count()"),
    ("self.config.get('sandbox_max_workers', 9)", "self.config.get('sandbox_max_workers')"),
    ("self.config.get('sandbox_max_workers', 9)", "other.get('sandbox_max_workers', 9)"),
    ("self.config.get('sandbox_run_timeout', 31)", "self.config.sandbox_run_timeout"),
    ("            timeout = self.config.get('sandbox_run_timeout', 31)", "            pass"),
])
def test_an_unknown_form_is_refused_by_name(old, new):
    assert old in CONFIGURABLE
    with pytest.raises(LookupError, match="re-check the port"):
        limits(CONFIGURABLE.replace(old, new))
