"""GPU check of the Qwen2ForCausalLM declaration (ledger topic T74): native forward vs transformers.

Runs upstream's Qwen3 onboarding test (tests/test_onboarding_qwen3.py) unchanged on a
2-layer slice of a Qwen2 checkpoint: the same mini-model builder, the same dumps of
`blocks[i].res_att`, `residual_final` and `xF`, and the same bf16 tolerances
(RMS_TOL, MASSIVE_ABS/MASSIVE_RTOL). Only the module constants that name the model
are replaced, for the duration of this module.

Needs the built extension and a GPU (the upstream module skips itself otherwise) and the
weights: set QWEN2_MODEL_PATH to a Qwen2 checkpoint directory (for THOR,
Qwen/Qwen2.5-Math-7B or the run's own checkpoint), or have Qwen/Qwen2.5-Math-7B in the
Hugging Face cache. Writes tmp/onboarding_qwen2_mini and tmp/onboarding_qwen2_dumps
under the working directory, as the upstream test does with its own names.

    QWEN2_MODEL_PATH=<checkpoint directory> .venv/bin/python -m pytest -q \
        fork/patches/tests/models/test_qwen2_onboarding_gpu.py
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

onboarding = importlib.import_module("tests.test_onboarding_qwen3")

pytestmark = [pytest.mark.gpu, pytest.mark.slow]


@pytest.fixture(scope="module")
def qwen2_onboarding():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(onboarding, "MODEL_ID", "Qwen/Qwen2.5-Math-7B")
        patch.setattr(onboarding, "ENV_VAR", "QWEN2_MODEL_PATH")
        patch.setattr(onboarding, "NUM_LAYERS", 2)
        patch.setattr(onboarding, "MINI_MODEL_DIR", Path("tmp/onboarding_qwen2_mini"))
        patch.setattr(onboarding, "DUMP_DIR", Path("tmp/onboarding_qwen2_dumps"))
        yield onboarding


@pytest.fixture(scope="module")
def model_dir(qwen2_onboarding):
    snapshot = qwen2_onboarding.resolve_model_path()
    if snapshot is None:
        pytest.skip("Qwen2 weights not found. Set QWEN2_MODEL_PATH or cache Qwen/Qwen2.5-Math-7B")
    config = json.loads((snapshot / "config.json").read_text())
    assert config.get("architectures") == ["Qwen2ForCausalLM"], config.get("architectures")
    return qwen2_onboarding.prepare_mini_model(snapshot)


@pytest.fixture(scope="module")
def forward_results(qwen2_onboarding, model_dir):
    config = json.loads((model_dir / "config.json").read_text())
    data = qwen2_onboarding.make_inputs(config["vocab_size"])
    qwen2_onboarding.run_surogate_forward(model_dir, data["inputs"], data["targets"])
    return qwen2_onboarding.run_hf_forward(model_dir, data["inputs"])


class TestQwen2Onboarding(onboarding.TestQwen3Onboarding):
    """The upstream Qwen3 comparisons, on the Qwen2 checkpoint."""
