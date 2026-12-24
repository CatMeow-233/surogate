"""The shared reading of fork switch values (fork/native/include/surogate_fork/switch_value.h) and its start-up mirror
(surogate/_fork/switch_values.py), ledger T34-T37, T70, T92, T117, T122.

The probe compiles the header as host C++ and reads each value with the rule the native reader of each variable
uses; the Python check must accept and refuse exactly the same values, with the same text. The pins check that the
native readers call the shared rules and that the check runs in SFTConfig.__post_init__, before any model is loaded.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from surogate._fork import switch_values as sv

REPO = Path(__file__).resolve().parents[4]
INCLUDE = REPO / "fork/native/include"

VALUES = ["", "0", "1", "01", "2", "true", "false", "off", "on", "ON", " 1", "1 ", "-1", "-0", "4G", "4GiB", "1.5",
          "0x800", "0X1f", "0x", "0xg", "010", "2048", "4294967295", "4294967296", "0xFFFFFFFF", "0x100000000",
          "1099511627776", "1099511627777", "17592186044416", "99999999999999999999", "gather", "grads", "GATHER",
          "abc", "+5"]

PROBE = r"""
#include <cstdio>
#include <stdexcept>
#include "surogate_fork/switch_value.h"
#include "surogate_fork/nonblock_reuse.h"
#include "surogate_fork/keep_attention.h"
namespace swv = surogate_fork::switch_value;
template <class F> void show(const char* var, const char* v, F f) {
    try { unsigned long long r = f(); std::printf("%s [%s] ok %llu\n", var, v, r); }
    catch (const std::invalid_argument& e) { std::printf("%s [%s] refused %s\n", var, v, e.what()); }
}
int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const char* v = argv[i];
        show("SUROGATE_FORK_FP8_CACHE_TIERS", v, [&] { return (unsigned long long)swv::flag("SUROGATE_FORK_FP8_CACHE_TIERS", v); });
        show("SUROGATE_FORK_ADAMW8_SR_SEED", v, [&] { return (unsigned long long)swv::uint32("SUROGATE_FORK_ADAMW8_SR_SEED", v, 0); });
        show("SUROGATE_FORK_KEEP_ATTENTION_MARGIN_MIB", v, [&] {
            return (unsigned long long)(surogate_fork::keep_attention::margin_bytes(std::size_t(32) << 30, v) >> 20); });
        show("SUROGATE_FORK_CPU_NONBLOCK_REUSE", v, [&] {
            auto m = surogate_fork::nonblock_reuse::parse_mode(v); return (unsigned long long)(m.gather * 2 + m.grads); });
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("no C++ compiler to build the switch-value probe")
    work = tmp_path_factory.mktemp("switch_values")
    (work / "probe.cpp").write_text(PROBE, encoding="utf-8")
    build = subprocess.run([cxx, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", f"-I{INCLUDE}",
                            str(work / "probe.cpp"), "-o", str(work / "probe")],
                           capture_output=True, text=True, timeout=120)
    assert build.returncode == 0, build.stderr[-3000:]
    out = subprocess.run([str(work / "probe"), *VALUES], capture_output=True, text=True, timeout=60, check=True).stdout
    got = {}
    for line in out.splitlines():
        var, rest = line.split(" [", 1)
        value, verdict = rest.split("] ", 1)
        got[(var, value)] = verdict
    return got


@pytest.mark.parametrize("var", ["SUROGATE_FORK_FP8_CACHE_TIERS", "SUROGATE_FORK_ADAMW8_SR_SEED",
                                 "SUROGATE_FORK_KEEP_ATTENTION_MARGIN_MIB", "SUROGATE_FORK_CPU_NONBLOCK_REUSE"])
def test_python_refuses_exactly_what_the_native_side_refuses(probe, var):
    for value in VALUES:
        native = probe[(var, value)]
        python = sv.refusal(var, value)
        if native.startswith("ok"):
            assert python is None, (var, value, python)
        else:
            assert python is not None and native == f"refused {python}", (var, value, native, python)


def test_the_values_the_findings_named(probe):
    margin = "SUROGATE_FORK_KEEP_ATTENTION_MARGIN_MIB"
    for value in ("4G", "1.5", "0x800", "-1", "17592186044416", "99999999999999999999"):
        assert probe[(margin, value)].startswith(f"refused {margin}={value} is not accepted: expected"), value
    assert probe[(margin, "2048")] == "ok 2048" and probe[(margin, "")] == "ok 2048"  # empty: default max(2 GiB, 6%)
    assert probe[(margin, "0")] == "ok 0"
    seed = "SUROGATE_FORK_ADAMW8_SR_SEED"
    for value in ("-1", "1 ", " 1", "4294967296", "abc", "-0", "0x"):
        assert probe[(seed, value)].startswith("refused"), value
    assert probe[(seed, "0X1f")] == "ok 31" and probe[(seed, "0xFFFFFFFF")] == "ok 4294967295"
    assert probe[(seed, "010")] == "ok 10"  # decimal, not octal
    tiers = "SUROGATE_FORK_FP8_CACHE_TIERS"
    for value in ("false", "off", "true", "on", "01", " 1"):
        assert probe[(tiers, value)].startswith("refused"), value
    assert probe[(tiers, "1")] == "ok 1" and probe[(tiers, "0")] == "ok 0" and probe[(tiers, "")] == "ok 0"
    reuse = "SUROGATE_FORK_CPU_NONBLOCK_REUSE"
    assert probe[(reuse, "")] == "ok 3" and probe[(reuse, "gather")] == "ok 2" and probe[(reuse, "grads")] == "ok 1"


def test_the_start_up_check_names_every_wrong_variable():
    env = {"SUROGATE_FORK_KEEP_ATTENTION_MARGIN_MIB": "4G", "SUROGATE_FORK_FP8_CACHE_TIERS": "false",
           "SUROGATE_FORK_CPU_STEP_PIPELINE": "on", "SUROGATE_FORK_ADAMW8_SR_SEED": "7", "UNRELATED": "x"}
    with pytest.raises(ValueError) as e:
        sv.check_native_switches(env)
    text = str(e.value)
    assert "SUROGATE_FORK_KEEP_ATTENTION_MARGIN_MIB=4G is not accepted: expected a whole number of MiB" in text
    assert "SUROGATE_FORK_FP8_CACHE_TIERS=false is not accepted: expected 0 or 1" in text
    assert "SUROGATE_FORK_CPU_STEP_PIPELINE=on is not accepted" in text
    assert "SEED" not in text and "UNRELATED" not in text
    sv.check_native_switches({"SUROGATE_FORK_FP8_CACHE_STRICT": "1", "SUROGATE_FORK_CPU_NONBLOCK_REUSE": ""})


def test_every_switch_is_read_with_the_shared_rules():
    def text(rel):
        return (REPO / rel).read_text(encoding="utf-8")

    frozen = text("fork/native/src/fp8_frozen_weights.cpp")
    assert "return surogate_fork::switch_value::flag(name, std::getenv(name));" in frozen
    for var in ("SUROGATE_FORK_FP8_FROZEN_AMAX", "SUROGATE_FORK_FP8_CACHE_TIERS", "SUROGATE_FORK_QLORA_RESOLVE_SKIP",
                "SUROGATE_FORK_QLORA_DIRECT_FP8", "SUROGATE_FORK_FP8_CACHE_STRICT"):
        assert f'env_on("{var}")' in frozen and var in sv.SWITCHES
    assert 'switch_value::uint32("SUROGATE_FORK_ADAMW8_SR_SEED"' in text(
        "fork/native/include/surogate_fork/bf16_sr_store.cuh")
    assert 'switch_value::count("SUROGATE_FORK_KEEP_ATTENTION_MARGIN_MIB"' in text(
        "fork/native/include/surogate_fork/keep_attention.h")
    assert "return switch_value::flag(kEnv, value);" in text("fork/native/src/cpu_step_pipeline.cpp")


def test_the_check_runs_when_the_configuration_is_built():
    src = (REPO / "surogate/core/config/sft_config.py").read_text(encoding="utf-8")
    hook = "from surogate._fork.switch_values import check_native_switches  # fork ledger T70"
    assert hook in src and "check_native_switches()" in src
    body = src[src.index("    def __post_init__(self):"):]
    assert body.index("check_native_switches()") < body.index("log_bf16_master_note(self, logger)")
