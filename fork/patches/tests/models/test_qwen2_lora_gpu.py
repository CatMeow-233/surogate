"""GPU check of LoRA training through the Qwen2 q/k/v-bias path (ledger topic T74).

The forward check (test_qwen2_onboarding_gpu.py) runs without adapters. THOR's route
trains LoRA adapters on the q/k/v projections, which in the Qwen2 declaration are
`matmul_bias` ops, so their backward is not covered by it. This test takes one
training step with a nonzero rank-8 adapter on every projection of a 2-layer slice of
the Qwen2 checkpoint and compares the adapter gradients with an fp32 transformers
reference (the adapters as forward hooks on Qwen2ForCausalLM, whose q/k/v carry
biases), the method and tolerances of upstream's tests/test_qwen3_5_gdn_lora.py: the
o_proj and MLP adapters are the calibration (relative L2 at most 0.2), and every
q/k/v adapter must reach cosine > 0.98 and a relative L2 at most max(0.1, 1.5 x the
worst calibration value).

Needs the built extension, a GPU and the weights (QWEN2_MODEL_PATH, or
Qwen/Qwen2.5-Math-7B in the Hugging Face cache); skips otherwise. Shares the 2-layer
slice tmp/onboarding_qwen2_mini with the forward check.

    QWEN2_MODEL_PATH=<checkpoint directory> .venv/bin/python -m pytest -q -s \
        fork/patches/tests/models/test_qwen2_lora_gpu.py
"""

from __future__ import annotations

import importlib
import json
import re
import tempfile
from pathlib import Path

import pytest

onboarding = importlib.import_module("tests.test_onboarding_qwen3")
lora = importlib.import_module("tests.test_qwen3_5_gdn_lora")

pytestmark = [pytest.mark.gpu, pytest.mark.slow]
NUM_LAYERS = 2
QKV = re.compile(r"\.self_attn\.[qkv]_proj$")


@pytest.fixture(scope="module")
def model_dir():
    lora._gpu_setup()  # skips without torch, transformers, the extension or a CUDA device
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(onboarding, "MODEL_ID", "Qwen/Qwen2.5-Math-7B")
        patch.setattr(onboarding, "ENV_VAR", "QWEN2_MODEL_PATH")
        patch.setattr(onboarding, "NUM_LAYERS", NUM_LAYERS)
        patch.setattr(onboarding, "MINI_MODEL_DIR", Path("tmp/onboarding_qwen2_mini"))
        snapshot = onboarding.resolve_model_path()
        if snapshot is None:
            pytest.skip("Qwen2 weights not found. Set QWEN2_MODEL_PATH or cache Qwen/Qwen2.5-Math-7B")
        config = json.loads((snapshot / "config.json").read_text())
        assert config.get("architectures") == ["Qwen2ForCausalLM"], config.get("architectures")
        yield onboarding.prepare_mini_model(snapshot)


def test_lora_gradients_through_the_qkv_bias_match_fp32_transformers(model_dir):
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM

    seq = 64
    vocab = json.loads((model_dir / "config.json").read_text())["vocab_size"]
    x, y = lora._tokens(seq, min(8000, vocab))
    valid = y[0] != -100
    tr = lora._trainer(model_dir, ["all"], seq)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        tr.export_adapter(str(tmp / "init"), str(model_dir))
        live = lora._random_adapter(load_file(str(tmp / "init" / "adapter_model.safetensors")))
        save_file(live, str(tmp / "live.safetensors"))
        tr.import_adapter(str(tmp / "live.safetensors"))
        tr.step(x, y)
        grads = {k: torch.from_dlpack(v).float().cpu() for k, v in tr.get_lora_gradients(0).items()}
    del tr
    torch.cuda.empty_cache()

    modules = sorted({k[: k.index(".lora_")] for k in live})
    qkv = [m for m in modules if QKV.search(m)]
    calibration = [m for m in modules if m not in qkv]
    assert len(qkv) == 3 * NUM_LAYERS and calibration, modules

    hf = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=torch.float32).cuda().eval()
    named = dict(hf.named_modules())
    params, hooks = {}, []
    for module in modules:
        target = named[module[len("base_model.model."):]]
        if QKV.search(module):
            assert target.bias is not None, module  # the path under test: q/k/v with bias
        a = live[module + ".lora_A.weight"].float().cuda().requires_grad_(True)
        b = live[module + ".lora_B.weight"].float().cuda().requires_grad_(True)
        params[module] = (a, b)
        hooks.append(target.register_forward_hook(lambda m, inp, out, a=a, b=b: out + (inp[0] @ a.t()) @ b.t()))
    logits = hf(input_ids=torch.from_numpy(x).long().cuda()).logits.float()
    labels = torch.from_numpy(y).long().cuda()
    loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.shape[-1]), labels.view(-1), ignore_index=-100)
    loss.backward()
    for h in hooks:
        h.remove()
    del hf
    torch.cuda.empty_cache()

    # get_lora_gradients returns the step's raw sums; the reference is the mean loss's gradient.
    n_valid = int(valid.sum())

    def rel(module):
        ours = torch.cat([grads[module + ".lora_A.weight"].flatten(), grads[module + ".lora_B.weight"].flatten()])
        ours = ours / n_valid
        ref = torch.cat([params[module][0].grad.flatten().cpu(), params[module][1].grad.flatten().cpu()])
        return float((ours - ref).norm() / ref.norm().clamp_min(1e-12)), float(
            torch.nn.functional.cosine_similarity(ours, ref, dim=0))

    floor = max(rel(m)[0] for m in calibration)
    report = {m: rel(m) for m in qkv}
    worst = max(v[0] for v in report.values())
    print(json.dumps({"calibration_worst_relL2": floor, "qkv_worst_relL2": worst,
                      "qkv_min_cosine": min(cos for _, cos in report.values())}, indent=1))
    assert floor <= 0.2, floor
    assert all(cos > 0.98 for _, cos in report.values()), report
    assert worst <= max(0.1, 1.5 * floor), (worst, floor, report)
