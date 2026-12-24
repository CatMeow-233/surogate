"""GPU check of ledger topic T132: the rewritten backward compiles (no shape-rule refusal).

With SUROGATE_FORK_MOE_LEAN_SAVES=1 and recompute off, GraphExecutor rewrites the derived backward and the graph compiler
then compiles a fork_moe_remat op per routed-expert layer. Its two outputs are Mapped-slot refs; without the T132 shape
rule in GraphCompiler::compile they would take the {B,T,C} default, which check_shape_fallbacks refuses for a backward
output ("output(s) of the backward graph have no shape rule"). This builds a trainer for two MoE models cut to a few
layers (upstream's tests/test_graph_shape_fallbacks.py method: random weights, nothing runs), checks the one log line
reports every routed-expert layer rewritten, and that no output of either graph takes the default where the compiler
would refuse it.

Needs the built extension and a GPU; skips otherwise. Run the file alone (the switch is read once per process):

    .venv/bin/python -m pytest -q -s fork/patches/tests/native/test_moe_lean_saves_gpu.py
"""

from __future__ import annotations

import importlib
import json
import os
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

try:
    import surogate._surogate as _surogate
except ImportError:
    pytest.skip("surogate._surogate C++ extension not built", allow_module_level=True)

from surogate.dsl.ir_builder import build_dsl_ir_for_model  # noqa: E402

pytestmark = [pytest.mark.gpu]

# Read once per process: set before the first trainer of this process is built.
os.environ["SUROGATE_FORK_MOE_LEAN_SAVES"] = "1"

fallbacks = importlib.import_module("tests.test_graph_shape_fallbacks")

# LFM2-8B-A1B's layer kinds and router (the host test's LFM2_MOE), narrowed: 4 layers, the first dense, small vocabulary
# and 8 experts so the random weights fit any card.
LFM2_MOE = {
    "architectures": ["Lfm2MoeForCausalLM"], "model_type": "lfm2_moe", "hidden_size": 2048, "intermediate_size": 7168,
    "moe_intermediate_size": 1792, "num_hidden_layers": 4, "num_attention_heads": 32, "num_key_value_heads": 8,
    "vocab_size": 4096, "num_experts": 8, "num_experts_per_tok": 4, "num_dense_layers": 1, "norm_eps": 1e-5,
    "max_position_embeddings": 128000, "layer_types": ["conv", "conv", "full_attention", "conv"],
    "conv_L_cache": 3, "rope_theta": 1e6, "tie_word_embeddings": True, "routed_scaling_factor": 1.0,
    "norm_topk_prob": True, "use_expert_bias": True, "torch_dtype": "bfloat16",
}
CONFIGS = {"lfm2_moe": (LFM2_MOE, 3), "qwen3_moe": (None, fallbacks.LAYERS["qwen3_moe"])}


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_the_rewritten_backward_compiles_without_a_shape_default(name, tmp_path, monkeypatch, capfd):
    if not fallbacks.has_gpu():
        pytest.skip("needs a GPU")
    config, moe_layers = CONFIGS[name]
    if config is None:
        config = fallbacks.mini_config(name)
    # List every fallback of both graphs instead of throwing at the first graph.
    monkeypatch.setenv("SUROGATE_ALLOW_SHAPE_FALLBACK", "1")
    (tmp_path / "config.json").write_text(json.dumps(config))

    opts = _surogate.RuntimeOptions(recipe="bf16", use_cuda_graphs=False, recompute="false")
    opts.dsl_ir_json = build_dsl_ir_for_model(str(tmp_path))
    trainer = _surogate.SurogateTrainer(
        ngpu=1,
        config=_surogate.PretrainedConfig.from_pretrained(str(tmp_path), "bf16"),
        options=opts,
        batch_size=fallbacks.BATCH,
        seq_len=fallbacks.SEQ_LEN,
        grad_accum=1,
        memcpy_all_gather=False,
        memcpy_send_recv=False,
        lora_config=None,
        qlora_config=None,
    )
    try:
        found = trainer.get_debug_shape_fallbacks()
    finally:
        del trainer
    err = capfd.readouterr().err

    line = re.search(r"\[fork T132\] MoE lean saves: on, (\d+) of (\d+) routed-expert layers", err)
    assert line, "no [fork T132] line:\n" + err[-3000:]
    assert int(line.group(1)) == int(line.group(2)) == moe_layers, line.group(0)

    refused = [f for f in found if f["consumed"] or (f["graph"] == "backward" and f["output"])]
    assert not refused, "outputs without a shape rule:\n" + "\n".join(
        f"  {f['graph']} op {f['op_id']} ({f['op_type']}) output[{f['output_index']}] {f['output']}"
        + (" (read)" if f["consumed"] else "")
        for f in refused
    )
    assert not [f for f in found if "fork_remat_" in f["output"]]
