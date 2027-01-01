# Experimental single-GPU training

This is a separate **PyTorch research backend**, invoked explicitly with
`python -m surogate.experimental.train`. It does not replace `surogate sft`,
modify the native optimizer registry, or enable experiments by importing the
regular package. Its checkpoints and configuration schema are separate too.

The initial target is one RTX 5090 with 32 GB, dense 4–7B models and roughly 10B
total-parameter MoE models. The techniques trade optimizer fidelity, numerical
precision, or which layers are trained for lower memory use. Neither a 32 GB fit
nor faster training than the native engine is established for these models.
The release validates real tiny-model CPU training; GPU throughput and task
quality need measurements on the target card.

## Install the experimental release

The prerelease channel belongs only to
[CatMeow-233/surogate](https://github.com/CatMeow-233/surogate/releases).
For version `0.1.0a3`, download these assets from tag `experimental-v0.1.0a3`:

- `surogate_experimental-0.1.0a3-py3-none-any.whl`
- `experimental-examples.zip`
- `SHA256SUMS`

Keep the appropriate CUDA-enabled PyTorch installation in your GPU environment.
Install the wheel there using Python 3.12 or later:

```bash
python -m pip install ./surogate_experimental-0.1.0a3-py3-none-any.whl
python -m zipfile -e experimental-examples.zip experimental-examples
python -m surogate.experimental.train --help
python -m surogate.experimental.train experimental-examples/examples/experimental/smoke.yaml
```

Verify downloaded assets against `SHA256SUMS`; a complete downloaded asset set can
be checked with `sha256sum --check SHA256SUMS`. The tiny smoke example uses a
randomly initialized local Llama configuration and local token data: it requires
no model download or GPU. Its output is a workflow check, not a useful language
model.

The wheel contains only the experimental namespace. It does not ship native CUDA
binaries or turn the earlier native performance changes into a new binary build.
The existing native training installation and its release artifacts are separate.
When running from this checkout, use the development environment directly rather
than `uv run`, which can trigger the original project's CUDA build.

## Experiments

### Rank-scaled low-state AdamW

`optimizer: rank_scaled` is an independently implemented prototype inspired by
[APOLLO-Mini](https://arxiv.org/abs/2412.05270). It is **not the official APOLLO
implementation** and does not reproduce all its heuristics. No APOLLO source code
is vendored.

For each matrix gradient `G`, including each matrix in a batched MoE parameter:

1. Form a small random Gaussian sketch, `R = G P` or `P^T G`.
2. Maintain FP32 Adam moments in the sketch coordinates and obtain a
   bias-corrected sketch update `U`.
3. Update using the **original full gradient** multiplied by
   `projection_scale * norm(U) / (norm(R) + eps)` per matrix.

The projection side minimizes the projector plus two moment tensors. With rank
one, a 4096-by-4096 matrix stores 12,288 FP32 projector/moment elements instead
of 33,554,432 full Adam moment elements. This is an optimizer-state comparison,
not total training memory: weights, gradients, activations, working casts, and
attention workspaces remain.

Projection refreshes explicitly **reset the sketch moments and their bias
correction clock**, a prototype variation. The original-gradient direction and
per-matrix scale differ from coordinate-wise AdamW. Vectors/scalars and matrices
whose smaller dimension is no larger than the requested rank use ordinary AdamW
with FP32 moments. `projection_scale` applies to the projected path only.

The defaults are `projection_rank: 1`, `projection_interval: 200`, and
`projection_scale: 1`. There is no persistent FP32 master copy. With BF16
parameters, `stochastic_rounding: true` applies experimental stochastic rounding
to avoid systematically losing sub-ULP updates. FP32 update temporaries are
bounded in chunks; disable the option for round-to-nearest comparisons. This is
BF16 weight updating, **not NVFP4 training**.
The chunk limit bounds individual conversion/update inputs, not total allocator
peak: rounding and moment temporaries can coexist. The initial stochastic path
requires contiguous BF16 parameters/gradients. Values beyond BF16's finite range
saturate, where unbiased rounding is impossible. Chunking also adds Python loops
and kernel launches; it is not a measured GPU throughput optimization.

### LISA-style layer sampling

`lisa_layers: 2` samples two decoder layers at a time. The original
[LISA work](https://arxiv.org/abs/2403.17919) and
[LMFlow implementation](https://github.com/OptimalScale/LMFlow/blob/main/src/lmflow/pipeline/utils/lisa_trainer.py)
motivate selective layer optimization. This implementation offers explicit state
policies rather than assuming that freezing parameters releases history:

- `lisa_state_policy: drop` deletes inactive optimizer state. It saves state
  memory but resets momentum when that layer is selected again, making this a
  LISA-style variation.
- `lisa_state_policy: cpu` retains inactive state on the CPU. It requires the
  rank-scaled optimizer, which migrates state lazily when the parameter next has
  a gradient. GPU savings then require additional host RAM and transfers.

Selection changes only at completed optimizer-step boundaries, every
`lisa_interval` steps. Non-decoder parameters keep their original trainability.
The implementation changes parameter masks, not the forward graph: it does not
put frozen middle blocks under `no_grad`, which would cut gradients to earlier
active layers. Optimizer groups retain all initially eligible parameters so that
later-selected layers can actually update.

Layer discovery accepts common decoder `ModuleList` paths; `layer_path` specifies
one explicitly. Cross-block shared parameters or parameter storage are rejected. LoRA and LISA are
separate initial modes. Rotating layers is not equivalent to simultaneously
training every parameter, even if different subsets are visited over time.

### Optimizer in backward

`optimizer_in_backward: true` uses PyTorch's
[post-accumulate gradient hooks](https://pytorch.org/tutorials/intermediate/optimizer_step_in_backward_tutorial.html)
to update a parameter and release its gradient when accumulation completes. This
reduces simultaneous gradient residency, complementing low-state optimization.

The initial implementation requires:

- `optimizer: rank_scaled` and `gradient_accumulation_steps: 1`;
- `max_grad_norm: 0`, without a global clipping pass;
- no gradient checkpointing, compilation, or LISA;
- no trainable aliases by default; distinct trainable parameters sharing
  storage are always rejected.

The `5090-oib.yaml` example opts into `defer_tied_embeddings: true` because
[Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json) ties its
input embedding and output head. When these are the **same Parameter**, it
receives no update hook. Its joint gradient lives until backward finishes, then
the optimizer updates that weight once. Other parameters still release gradients
early. Budget for the retained gradient (about 742 MiB for 151936 × 2560 BF16
elements). Untied models have nothing to defer. This option is part of the resume
contract; leaving it off preserves earlier checkpoint fingerprints.

FP16 GradScaler is not implemented. Use FP32 or BF16. These constraints protect
the ordering of updates; accepting convergence risk does not make repeated or
premature updates a valid experiment. A backward failure can leave some
parameters updated, so recovery uses the preceding complete checkpoint.

## RTX 5090 starting configurations

The examples archive and `examples/experimental/` provide:

| File | Purpose |
| --- | --- |
| `smoke.yaml` | Offline CPU end-to-end test with local tiny weights and data. |
| `5090-lisa.yaml` | Rank-scaled state, two rotating layers, nonreentrant activation checkpointing, gradient accumulation. |
| `5090-oib.yaml` | All-parameter updates with early gradient release, no checkpointing or accumulation. |
| `5090-lora.yaml` | PEFT adapter control run with ordinary AdamW on this backend. |

Replace the model and `train_jsonl` path with your own compatible model and token
data. The defaults are editable experiments, not tuned hyperparameters or
validated capacity presets. Start with short sequences and inspect actual peak
memory and supervised tokens per second before increasing the token budget.

For 7B full fine-tuning, low-state optimization alone does not eliminate the
roughly 14 GB of BF16 weights and 14 GB of full BF16 gradients. OIB changes
gradient lifetime; LISA changes which weights receive gradients. MoE memory must
be budgeted against **total parameters**, including experts not selected for a
particular token. Fused three-dimensional expert parameters are eligible for
batched sketches, while PEFT `all-linear` does not guarantee those experts were
adapted. Inspect the manifest's actual trainable parameter report.

NVIDIA's [Transformer Engine training primer](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/examples/fp8_primer.ipynb)
is relevant to later FP8/NVFP4 experiments, but those require matching backward
kernels and numerical recipes. This module does not simulate an FP4 cast and
call it hardware-accelerated FP4 training.

### Skip masked output projections

The three 5090 presets enable `selective_logits: true` for Qwen3; this also
works with Llama. Use this checkout for the new options, not the older `0.1.0a3`
wheel. For another model family, or to resume a pre-option checkpoint, leave
`selective_logits` at its default `false`. The option is part of the resume
contract because a different projection shape can change floating-point rounding.

For masked sequences, the trainer passes the union of required prediction
positions to Transformers' tensor `logits_to_keep` **before** the language
model head. Position `t-1` predicts label `t`. All prompt tokens still contribute
to attention, and per-example `-100` masks still apply to the selected columns.
If every prediction column is needed, the dense path avoids a gather.

For one 2048-token record with 512 supervised targets and Qwen3-4B's 151936
vocabulary entries, the BF16 head output alone is 593.5 MiB dense vs 148.375 MiB
selected. This shape calculation excludes decoder activations, gradients and
FP32 CE intermediates; it is not a measured peak or speedup. Batch size, mask
overlap and the extra indexing work determine whether selection helps.

### Measure on the target card

From this checkout, use Python 3.12+ with a CUDA-enabled PyTorch ≥2.11 build
supporting the RTX 5090 (SM120), Transformers ≥5.5, PEFT, NumPy and PyYAML.
The preset loads Qwen3-4B, downloading the weights if not cached. Set `model`
to a local directory for offline runs. First check the actual device, then
compare the same workload in separate processes:

```bash
python -c 'import torch; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch.cuda.mem_get_info())'
cfg=examples/experimental/5090-lora.yaml
python -m surogate.experimental.train.benchmark "$cfg" --synthetic --dense
python -m surogate.experimental.train.benchmark "$cfg" --synthetic
python -m surogate.experimental.train.benchmark "$cfg" --synthetic --batch-size 2
```

This runs real optimization without saving weights or touching the configured
output directory. `--synthetic` replaces the dataset with a repeatable batch
of full-length sequences (IDs 0–31, last quarter supervised); use it for sizing,
not quality. Remove it to benchmark your token JSONL. The default `--warmup 2`
steps are excluded from throughput (`sum(valid_tokens) / sum(step_seconds)` over
`--steps 8`), but included in peak allocation and reservation. Timing excludes
model loading, dataset indexing, checkpointing and export.

Only increase `--batch-size` if there is memory headroom. It must divide the
nominal sequences per update; accumulation adjusts inversely (e.g. 1×8 → 2×4).
OIB still requires accumulation 1. Compare matching data fingerprints and
supervised counts: partial batches at epoch boundaries can change the workload.
Choose based on repeated throughput **and** memory headroom on representative
data. To train, put the chosen `batch_size` and `gradient_accumulation_steps`
in the YAML, set `train_jsonl`, then run `python -m surogate.experimental.train "$cfg"`.

## Data contract

Use local JSONL, one independent sequence per row. Valid forms include:

```json
{"input_ids":[1,7,8,9,2],"labels":[-100,-100,8,9,2]}
{"input_ids":[1,7,8,9,2],"loss_mask":[false,false,true,true,true]}
{"input_ids":[1,7,8,9,2]}
```

IDs must come from the selected model's tokenizer. Without `labels` or
`loss_mask`, all causal targets are supervised. `loss_mask[t]` says whether
**token `input_ids[t]` is a target**, unlike the native shard's input-aligned
mask. Labels and loss masks are mutually exclusive. The dataset rejects invalid
IDs, incompatible lengths, and sequences with no supervised target after the
causal shift. Attention masks always come from real lengths and padding, not
from supervision masks: prompts remain visible to attention.

No sample packing is implemented. Packed/segment/position-reset metadata is
rejected rather than silently permitting cross-document attention. Long examples
fail by default; `truncation: right` enables an explicit right cut. Check that the
remaining sequence still contains a supervised target.

Across gradient accumulation, loss is `sum(causal CE) / total supervised shifted
targets` for the whole update. Averaging per-microbatch means would change the
objective for unequal completion lengths. The current objective is causal CE
only: it does not add model-specific MoE router auxiliary or balancing losses.

Only line offsets are indexed; token lists are loaded on demand. A deterministic
private sampler records the consumed cursor, including partial final batches and
epoch transitions, without changing the global training RNG.

## Checkpoints and exports

```bash
python -m surogate.experimental.train experiment.yaml --validate-only
python -m surogate.experimental.train experiment.yaml
python -m surogate.experimental.train experiment.yaml --resume PATH_TO_CHECKPOINT.pt
```

Paths in YAML are relative to the YAML file. Checkpoints are written atomically
at complete optimizer steps. Their experimental format includes model weights,
optimizer/sketch state, selection state, dataset fingerprint and consumed cursor,
configuration contract, and CPU plus selected-device CUDA RNG state. CPU runs do
not require CUDA RNG state. A CPU-retained layer history is
not eagerly copied to GPU during restore. Ordinary native checkpoints are not
accepted.

You may increase `max_steps` or change `save_every` and `output_dir` on resume;
numerical/model configuration changes and different dataset contents are rejected.
Use a new output directory if its recorded metrics extend beyond the requested
checkpoint. The runner does not overwrite an existing unrelated training run.

`metrics.jsonl` reports supervised tokens, rows actually projected vs padded
input positions (`projected_rows` / `dense_rows`), current trainable parameters,
selected layers, optimizer-state bytes by device, and the step's peak allocated
and allocator-reserved CUDA bytes (`peak_cuda_bytes`, `peak_cuda_reserved_bytes`).
Reserved memory includes cached blocks; neither figure is total board usage. Its
`step_seconds` includes data acquisition, forward/backward and update, but excludes
checkpoint and final export IO; measure complete run wall time separately.

The `final/` directory contains a Hugging Face model or a PEFT adapter plus an
experimental export manifest. Adapters require the original base model/revision;
an adapter trained against randomly initialized smoke weights also requires that
exact base initialization, not an arbitrary pretrained model. Full experimental
checkpoints retain the base state needed for their own resume.

## Validation scope

CPU tests exercise actual tiny Transformers and PEFT training, sketch mathematics
and state budgets, stochastic rounding, selection state ownership, token-weighted
loss, early gradient release, and uninterrupted versus checkpoint/resume behavior.
The installed wheel also runs the offline smoke CLI outside the checkout.

These checks establish executable algorithms and packaging, not GPU speed,
large-model convergence, or a 32 GB capacity guarantee. Compare loss/task quality,
complete optimizer-step time, peak CUDA memory, host memory, and data transfer on
the actual 5090. Keep the native trainer as a separate control run.
