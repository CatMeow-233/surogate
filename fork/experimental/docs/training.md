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

0.1.0a3 is the latest release. This guide describes the unreleased trainer in
this repository, which differs from it; see
[Differences from 0.1.0a3](#differences-from-010a3).

Verify downloaded assets against `SHA256SUMS`; a complete downloaded asset set can
be checked with `sha256sum --check SHA256SUMS`. The tiny smoke example uses a
randomly initialized local Llama configuration and local token data: it requires
no model download or GPU. Its output is a workflow check, not a useful language
model.

The wheel contains only the experimental namespace. It does not ship native CUDA
binaries or turn the earlier native performance changes into a new binary build.
The existing native training installation and its release artifacts are separate.
From a checkout use `fork/dev test experimental` and `fork/dev exp-train <config>`.
They run in an isolated virtual environment, `.venv-experimental` under `fork/`,
because an installed native `surogate` hides this namespace. Never use
`uv run`/`uv sync` at the repository root.

### Differences from 0.1.0a3

The checkout's version is `0.1.0a4.dev0`; its builds are not the published
0.1.0a3 wheel. This guide describes the checkout; the guide in the 0.1.0a3
examples archive describes that release, which behaves differently:

- 0.1.0a3 has no `projection_scale_rule`: it always uses the `constant` rule
  and rejects the key as unknown. Delete that line to run this checkout's
  `5090-lisa.yaml` with 0.1.0a3.
- 0.1.0a3 has none of the [speed and memory switches](#speed-and-memory-switches)
  (`lisa_outside_policy`, `fused_kernels`, `fused_kernel_backend`,
  `lora_input_cast`) and rejects them as unknown keys.
- 0.1.0a3 rejects `optimizer_in_backward` for tied weights such as Qwen3-4B's
  embedding and LM head, so `5090-oib.yaml`, this checkout's and the one in the
  0.1.0a3 examples archive, fails at startup with it.
- 0.1.0a3 writes and resumes checkpoint format 2, the checkout format 3;
  neither resumes the other's checkpoints.
- 0.1.0a3 refuses a resume that changes `gradient_checkpointing` or `device`,
  and its refusal does not name the keys that differ.
- With `lisa_state_policy: drop`, 0.1.0a3 restarts a re-activated layer's step
  counter and projection index, so it replays that layer's earlier rounding
  noise and basis.
- 0.1.0a3 rejects only the `packed`, `segments` and `position_ids` record keys,
  accepts any other key, and ignores `attention_mask` values.
- 0.1.0a3 has no `optimizer_kernels` or `packing` and rejects both keys as
  unknown; their defaults (`reference`, `none`) are its behavior.
- `metrics.jsonl` rows gain `microbatches`, the number of forward and backward
  passes in the step.

## Experiments

### Rank-scaled low-state AdamW

`optimizer: rank_scaled` is an independently implemented prototype inspired by
[APOLLO-Mini](https://arxiv.org/abs/2412.05270). It is **not the official APOLLO
implementation** and does not reproduce all its heuristics. No APOLLO source code
is vendored.

For each matrix gradient `G`, including each matrix in a batched MoE parameter:

1. Form a small random Gaussian sketch, `R = G P` or `P^T G`, with basis
   entries drawn from `N(0, 1/r)` for rank `r`.
2. Maintain FP32 Adam moments in the sketch coordinates and obtain a
   bias-corrected sketch update `U`.
3. Update using the **original full gradient** multiplied by
   `projection_scale * d * norm(U) / (norm(R) + eps)` per matrix.

`d` brings matrix updates to AdamW's per-element scale. The basis preserves
`norm(G)` in expectation, so the update's norm is about `learning_rate *
projection_scale * d * norm(U)`, while the sketch update spreads `norm(U)` over
its `nnz(U)` entries. The default `projection_scale_rule: rms` uses
`d = sqrt(S(G) / nnz(U))` per matrix. `S(G)`, the gradient's effective support,
estimates how many entries carry its norm: `min(nnz(G), pi/2 *
(sum(abs(G)) / norm(G))^2)`, a participation ratio scaled so that a dense
gradient with Gaussian-like entries counts all of them. Those entries then move about
`learning_rate * projection_scale * rms(U)`, the counterpart of AdamW's
`learning_rate * rms(Adam direction)`: one learning rate suits matrices and
vectors, and `projection_scale: 1` matches AdamW's step size. For a dense
Gaussian-like gradient `d = sqrt(n / r)`, where `n` is the projected dimension
of that matrix (the larger one).

`S(G)` also covers gradients whose norm lies in a few rows. An untied
embedding's gradient is zero outside the rows of the batch's tokens. An LM
head's softmax gradient, and therefore that of a tied embedding and LM head such
as Qwen3-4B's, is nonzero in every vocabulary row, but its norm lies in the rows
of the batch's target tokens. Counting nonzeros there would move the target
rows about `sqrt(vocabulary / target rows)` times further than AdamW.

One scalar per matrix cannot reproduce AdamW's coordinate-wise steps: the update
follows the gradient, so each entry moves in proportion to its gradient, while
AdamW moves every entry by about the learning rate. A CPU emulation with a
softmax LM-head gradient (151,936-token vocabulary, Zipf-distributed targets,
2,048 tokens and about 1,200 distinct targets per batch) measured these per-step
movements relative to AdamW's:

| Rows | `rms` | nonzero count instead of `S(G)` |
| --- | --- | --- |
| All target rows | 0.6–1.4 | 6–10 |
| Tokens seen once in the batch | 0.5–1.1 | 6–8 |
| Tokens seen ten or more times | 3–7 | 38–46 |
| Other rows (AdamW moves them a full step) | 0.0002–0.04 | 0.002–0.3 |

A heavy-tailed dense gradient, for example one with a few outlier input
channels, has a smaller `S(G)`: in emulations its whole-matrix update RMS was
0.4–0.9 times AdamW's, with the outlier channels moving 4–6 times AdamW's step
(0.7–1.3 and 4–9 times with the nonzero count). In a 20-step CPU run of a tiny
Llama with the real trainer, the attention and MLP matrices moved 8–23% less in
total than with the nonzero count.

`projection_scale_rule: constant` uses `d = 1`, the rule of releases
0.1.0a1–a3, for comparisons with those runs. Matrix updates are then about
`sqrt(r / n)` times AdamW's: at Qwen3-4B shapes and rank one, 50–100 times
smaller for the attention and MLP matrices and about 390 times smaller for the
151,936-row embedding, while vectors and norms, which use plain AdamW, take full
steps at the same learning rate. CPU tests compare the per-step update RMS with
AdamW's for several dense shapes and ranks, with consistent and with noisy
gradients, on the touched rows of a row-sparse gradient, and on the target rows
of a softmax LM-head gradient.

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

The defaults are `projection_rank: 1`, `projection_interval: 200`,
`projection_scale: 1`, and `projection_scale_rule: rms`. There is no
persistent FP32 master copy. With BF16 parameters, `stochastic_rounding: true`
applies experimental stochastic rounding
to avoid systematically losing sub-ULP updates. Its noise is seeded per parameter
and per update from the parameter's step counter, which only increases, so no
update reuses another's noise. FP32 update temporaries are bounded in chunks;
disable the option for round-to-nearest comparisons. This is
BF16 weight updating, **not NVFP4 training**.
The chunk limit bounds individual conversion/update inputs, not total allocator
peak: rounding and moment temporaries can coexist. The initial stochastic path
requires contiguous BF16 parameters/gradients. Values beyond BF16's finite range
saturate, where unbiased rounding is impossible. Chunking also adds Python loops
and kernel launches; it is not a measured GPU throughput optimization.

### Fused stochastic-rounding kernels

`optimizer_kernels: triton` (default `reference`) runs the stochastic-rounding
update of `rank_scaled` in fused Triton kernels instead of the chunked PyTorch
path. It changes only BF16 parameters with `stochastic_rounding: true`; every
other parameter, and every run with FP32 weights (all CPU runs), takes the
reference path bit for bit. Per parameter and step:

| Parameter | `reference` | `triton` |
| --- | --- | --- |
| Vector, or matrix with `projection_rank` at least its smaller dimension | about a dozen PyTorch operations per 2**20-element chunk and a new `torch.Generator` | one kernel: Adam moments, bias correction, decay, rounded store |
| Projected matrix (each expert of a batched MoE parameter included) | chunked sketch, chunked support sums, sketch Adam, norms, and about a dozen operations per update chunk | three kernels: sketch plus support sums (split-K partials), sketch Adam plus the scale factor (one program per matrix), rounded update |

On the Qwen3-8B parameter shapes that is 907 launches per optimizer step and no
PyTorch arithmetic on the host side (`fork/experimental/bench/optimizer_step.py`
counts both). No step reads a device value on the host. The extra memory is the
split-K partial sketches and a few sums per matrix, kilobytes to a few megabytes;
the reference path's FP32 chunk temporaries are gone.

Results are not bitwise those of `reference`:

- The rounding noise comes from a counter-based Philox4x32-10 stream keyed by
  the parameter's seed and counted by its update step and each element's flat
  index, not from `torch.Generator`. The rounding rule is unchanged: away from
  zero with probability equal to the discarded fraction, exact values exact,
  saturation at the BF16 maximum, nonfinite classes kept. The draws do not
  depend on block sizes, chunking or launch geometry, so a resume continues the
  same stream.
- The arithmetic is the same FP32 formula with correctly rounded division and
  square root, but the sketch, the norms and the support sums are added in a
  different order: the moments and the scale factor agree to FP32 rounding
  (CPU tests, with split sketches on both sides: relative 1e-5 against a
  float64 evaluation, plus the error bound of an FP32 sum where the sketch sum
  cancels; the factor to relative 2e-5), and a compiled kernel may contract a
  multiply and an add into one FMA.

`optimizer_kernels` is part of the resume contract: a checkpoint resumes only
with the value that wrote it. The optimizer state format is the same in both
modes. The kernels support projection ranks up to 32, need the `triton` package
that CUDA builds of PyTorch include, and run on CUDA parameters only, each on its
parameter's device. Configuration validation refuses `triton` with `device: cpu`,
with `projection_rank` above 32, and without `dtype: bfloat16` and
`stochastic_rounding: true` (where it would change nothing but the resume
contract). Their speed
on an RTX 5090 has not been measured; the measurement is in
[performance.md](../../docs/performance.md#实验训练器融合的随机舍入更新与-ga-窗口打包).

### Window packing

`packing: window` (default `none`) packs each optimizer step's documents before
the forward passes. The trainer reads the same `gradient_accumulation_steps`
batches of `batch_size` documents as without packing, so the data stream, its
resume cursor and the supervised tokens per step are unchanged. It then:

1. bins the window's documents first-fit decreasing (longest first, ties in
   stream order) into bins of at most `max_sequence_length` tokens;
2. joins every `batch_size` consecutive bins into one microbatch row without
   padding: at most `batch_size * max_sequence_length` tokens, the size of one
   unpacked microbatch;
3. restarts `position_ids` at each document and attends only within each
   document through the variable-length attention implementation
   `surogate_varlen` (PyTorch's FlashAttention varlen kernel on CUDA in BF16,
   one causal SDPA call per document on the CPU and with FP32 weights);
4. drops the label of each document's first token, which under the causal shift
   would be predicted from the previous document. Unpacked, a document's first
   token is never a target either, so the loss is the same sum over the same
   (context, target) pairs divided by the same token count.

Packed and unpacked windows give the same loss and gradients up to the order of
floating-point sums: CPU tests on tiny Llama (grouped-query attention) and
Qwen3 (q/k norms) models compare each document's loss and every gradient in
FP32, and the trainer's per-step losses agree to relative 1e-5. Fewer and
fuller microbatches mean fewer launches and fewer host synchronizations per
step; packed rows also skip the padding mask and copy from pinned memory without
blocking. `metrics.jsonl` reports `microbatches` per step. The price is memory
on short documents: a packed row holds up to `batch_size * max_sequence_length`
tokens, so the activation and logits peak of a step rises from that of the
longest unpacked microbatch to about that of one microbatch of full-length
documents (it never exceeds what unpacked training already needs for such data).

`packing` is part of the resume contract. It replaces `attention_implementation`
for the run (the model is built with `surogate_varlen`), cannot be combined with
`compile_model`, and assumes models whose attention modules take
transformers' `cu_seq_lens_q` and `max_length_q` keyword arguments (tested on
Llama and Qwen3). `surogate_varlen` implements plain causal attention within
each document and nothing else, so packing refuses, when the model is built and
again at every attention call, models whose attention it would change: a
sliding window narrower than `max_sequence_length` (Mistral with
`sliding_window`, Qwen2/Qwen3 with `use_sliding_window`, Gemma2/Gemma3 sliding
layers), attention logit softcapping (Gemma2), attention sinks, position bias,
non-causal attention, attention types other than full and sliding, and nonzero
`attention_dropout`. Without the refusal such a model would train silently on
a different objective (tiny FP32 models: relative loss difference about 2e-3).
A sliding window at least `max_sequence_length` wide masks nothing and is
accepted; final logit softcapping acts per token and is unaffected.
Grouped-query attention repeats the key and value heads before the CUDA kernel. Throughput on an RTX
5090 has not been measured; see
[performance.md](../../docs/performance.md#实验训练器融合的随机舍入更新与-ga-窗口打包).

### LISA-style layer sampling

`lisa_layers: 2` samples two decoder layers at a time. The original
[LISA work](https://arxiv.org/abs/2403.17919) and
[LMFlow implementation](https://github.com/OptimalScale/LMFlow/blob/main/src/lmflow/pipeline/utils/lisa_trainer.py)
motivate selective layer optimization. This implementation offers explicit state
policies rather than assuming that freezing parameters releases history:

- `lisa_state_policy: drop` releases inactive optimizer state. It saves state
  memory but resets momentum when that layer is selected again, making this a
  LISA-style variation. With `rank_scaled` the step counter and projection index
  of each parameter survive the drop: a re-activated layer starts new moments
  with a new bias-correction clock and draws a **new** basis and new rounding
  noise. Replaying the first activation's draws would round the same elements on
  every activation and bias stochastic rounding. With `adamw` the state entry is
  deleted.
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
- no distinct trainable parameters that share storage.

Tied weights, one parameter reachable under two names such as the embedding and
LM head of Qwen3-4B (`tie_word_embeddings`), are supported. PyTorch sums the
gradients of both uses before that parameter's hook runs, so it is updated once
per step with its full gradient, exactly as the regular optimizer step would.
The cost is residency: that gradient stays allocated from the LM head's backward
until the embedding's, which is the whole backward pass.

FP16 GradScaler is not implemented. Use FP32 or BF16. These constraints protect
the ordering of updates; accepting convergence risk does not make repeated or
premature updates a valid experiment. A backward failure can leave some
parameters updated, so recovery uses the preceding complete checkpoint.

## Speed and memory switches

Four keys change how the same experiment runs. Each is off by default, keeps
the trainer's earlier behavior at its default, and is compared on resume (a
resume cannot toggle it). None has been measured on a GPU; the numbers below are
CPU measurements of what autograd keeps (saved-tensor hooks, `fork/experimental/tests/_saved_tensors.py`)
or arithmetic, labelled as such. The RTX 5090 runs that decide whether a switch
helps are at the end of this section.

| Key | Values (default first) | Results compared with the default | Why off by default |
| --- | --- | --- | --- |
| `lisa_outside_policy` | `train`, `freeze` | different: another algorithm | changes what is trained |
| `fused_kernels` | `[]`, any of `rms_norm`, `swiglu`, `rope` | forward bitwise equal (torch backend); `swiglu` gradients bitwise equal, `rms_norm` gradients equal within rounding; Liger: within rounding, unmeasured | not bitwise (`rms_norm`, Liger); no GPU speed measured |
| `fused_kernel_backend` | `torch`, `liger` | see `fused_kernels` | Liger needs the `liger-kernel` package and CUDA |
| `lora_input_cast` | `peft_default`, `disabled` | bitwise equal in the CPU BF16-autocast test, with `lora_dropout: 0` (the only setting the config accepts with `disabled`) | bitwise equality and the saving are shown on CPU only |

### Frozen embedding and head under layer sampling

`lisa_outside_policy: freeze` (needs `lisa_layers`) freezes every parameter
outside the decoder blocks before the optimizer is built: the embedding, the
final norm and the LM head (one parameter when they are tied, as in Qwen3-4B).
It also removes the `enable_input_require_grads` hook that Hugging Face's
`gradient_checkpointing_enable` installs on the embedding output; the trainer's
non-reentrant checkpointing does not need it. Nothing below the lowest selected
block then requires a gradient, so autograd neither keeps activations for the
blocks under it nor runs their backward pass. This is BAdam-style truncation,
not LISA, which keeps the embedding and head trainable by design.

The manifest lists the frozen names (`lisa_outside_frozen_parameters`), they
are left out of the optimizer and the trainable-parameter report, and the
sampler state records the policy. CPU tests (`fork/experimental/tests/test_lisa_outside_policy.py`,
tiny 4-block Llama with tied embeddings): with block 2 selected, backward runs
in blocks 2-3 instead of 0-3, the selected block's gradients are bitwise equal
to those under `train`, and autograd keeps 64,320 instead of 121,840 bytes
without checkpointing (10,320 instead of 18,160 with it); a resumed run matches
the uninterrupted one bitwise. With two of 36 blocks sampled uniformly, the
expected lowest selected index is 11.3, so about 31% of the blocks skip their
backward pass (arithmetic, not a measurement).

### Fused RMSNorm, SwiGLU and RoPE

`fused_kernels` names the operations to replace; `fused_kernel_backend`
chooses the implementation. Supported modules are the Llama, Mistral, Qwen2,
Qwen3 and Qwen3-MoE RMSNorm, MLP and attention classes; a probe checks each
RMSNorm module's arithmetic and each MLP's activation before replacing them, and
the first step fails if a requested kernel was never called. Not with
`compile_model`. The module docstring of
`fork/experimental/src/surogate/experimental/train/fusion.py` describes the mechanics.

- `torch` backend (`rms_norm`, `swiglu`): PyTorch autograd functions that run the
  Hugging Face forward operations unchanged and keep less for backward. RMSNorm
  keeps its input instead of an FP32 copy of it plus the normalized tensor;
  SwiGLU no longer keeps `silu(gate)`. CPU byte counts (exact, asserted in
  `fork/experimental/tests/test_fused_kernels.py`): RMSNorm saves 4 bytes per normalized element
  with a trainable norm weight, 2 bytes in BF16 with a frozen one (LoRA), and
  nothing in FP32 with a frozen one; SwiGLU saves one intermediate element (2
  bytes in BF16) per token and MLP channel. For Qwen3-4B in BF16 at 2,048 tokens
  without checkpointing that is about 4.1 GiB when every norm weight trains
  (full fine-tuning) and about 2.7 GiB when they are frozen (LoRA, and the
  unselected blocks under LISA) (arithmetic from these counts); with
  checkpointing only the block being recomputed benefits. It launches about as many kernels as
  Hugging Face's code: expect memory, not speed.
- `liger` backend (`rms_norm`, `swiglu`, `rope`; CUDA only): Liger Kernel's
  Triton functions (`LigerRMSNormFunction`, `LigerSiLUMulFunction`,
  `liger_rotary_pos_emb`), one kernel per operation and direction. Install
  `liger-kernel` (tested against the 0.8.7 API) in the training environment; it
  is not a dependency of this package. CPU tests cover only its wiring, through
  a stand-in module. The manifest records the backend and its version.

### LoRA input casting

With BF16 base weights PEFT keeps FP32 adapters and casts each adapted
module's input to FP32; the trainer's BF16 autocast then casts it back to BF16
for the adapter's first linear layer. `lora_input_cast: disabled` (needs
`lora_rank`) turns that cast off in every PEFT layer; the adapter weights stay
FP32. The round trip is exact, so with `lora_dropout: 0` the adapter computes the
same values. With `lora_dropout` above 0 it does not: PEFT applies the dropout to
the adapter input, which is then BF16 instead of an FP32 copy, so the rescaled
values round differently (CPU test: loss 0.012688188813626766 with the cast,
0.012690662406384945 without, dropout 0.1, the same random draws). The config
therefore refuses `disabled` with a nonzero `lora_dropout`. CPU test
(`fork/experimental/tests/test_lora_input_cast.py`, tiny Qwen3, BF16 base, CPU BF16 autocast):
loss, logits and every adapter gradient are bitwise equal, and autograd keeps one
BF16 copy fewer per token for k_proj, v_proj and up_proj (whose inputs q_proj and
gate_proj already keep) and for o_proj (whose input attention keeps): 2 × (3 ×
hidden + heads × head_dim) bytes per token and layer. For Qwen3-4B that is 23.0
KiB per token and layer, about 1.6 GiB at 2,048 tokens without checkpointing
(arithmetic); with checkpointing almost nothing is kept either way, and what
remains is the FP32 copies the cast writes and reads in every forward pass. With
FP32 weights there is no cast and the switch changes nothing.

### RTX 5090 measurements

Run each pair from the same checkout on the same card, 50 steps or more, and
compare the median `step_seconds` over steps 6-50 and the largest
`peak_cuda_bytes` in `metrics.jsonl` (standard protocol: three repeats). Copy the
example, change only the named keys, and use a new `output_dir` per run:

```bash
fork/dev exp-train my-5090-lisa-freeze.yaml
```

| Switch | Base config | Runs | Read | Confirms |
| --- | --- | --- | --- | --- |
| `lisa_outside_policy` | `5090-lisa.yaml`, `max_steps: 50` | `train`; `freeze`; both again with `lisa_interval: 1` and a fixed seed | `step_seconds`, `peak_cuda_bytes`, `loss` and `selected_layers` per step | median step at least 15% shorter with checkpointing on; the loss difference is a result to record, not a failure |
| `fused_kernels` | `5090-lisa.yaml` and `5090-lora.yaml` | `[]`; `[rms_norm, swiglu]` (torch); `[rms_norm, swiglu, rope]` with `fused_kernel_backend: liger`; each with `gradient_checkpointing` true and false | `step_seconds`, `peak_cuda_bytes`, 200-step loss curve; kernels per step from `nsys profile -o fused <command>` then `nsys stats -r cuda_gpu_kern_sum fused.nsys-rep` | torch backend: lower peak without checkpointing (about 2.7 GiB estimated for both configurations) and an unchanged step time; liger: at least 8% shorter steps, losses within run-to-run noise |
| `lora_input_cast` | `5090-lora.yaml` | `peft_default`; `disabled`; both with `gradient_checkpointing: false` | `step_seconds`, `peak_cuda_bytes`, `loss` per step | the losses of the two runs are bitwise equal at every step (if not, record by how much); with checkpointing off the peak drops by about 1.6 GiB; a step reduction of 6% or more would confirm the roadmap's estimate |

Record driver, CUDA, PyTorch, Transformers, PEFT and Liger versions with the
results. Until such runs exist, none of these switches has a measured speed or
memory effect on a GPU.

## RTX 5090 starting configurations

The examples archive and `fork/experimental/examples/` provide:

| File | Purpose |
| --- | --- |
| `smoke.yaml` | Offline CPU end-to-end test with local tiny weights and data. |
| `5090-lisa.yaml` | Rank-scaled state, two rotating layers, nonreentrant activation checkpointing, gradient accumulation. |
| `5090-oib.yaml` | All-parameter updates with early gradient release, no checkpointing or accumulation; the tied embedding/LM head is updated once per step. |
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

## Data contract

Use local JSONL, one independent sequence per row. Valid forms include:

```json
{"input_ids":[1,7,8,9,2],"labels":[-100,-100,8,9,2]}
{"input_ids":[1,7,8,9,2],"loss_mask":[false,false,true,true,true]}
{"input_ids":[1,7,8,9,2]}
{"input_ids":[1,7,8,9,2],"attention_mask":[1,1,1,1,1],"id":"doc-7","metadata":{"source":"x"}}
```

A record may contain only these keys: `input_ids`, `labels` or `loss_mask`,
`attention_mask`, `id`, and `metadata`. `id` and `metadata` are free-form and
never read. `attention_mask`, which tokenizers often emit, must be all ones. Any
other key is an error that names the line and suggests the intended key for a
near miss (`label`, `loss-mask`), because a misspelled `labels` would otherwise
supervise every token.

IDs must come from the selected model's tokenizer. Without `labels` or
`loss_mask`, all causal targets are supervised. `loss_mask[t]` says whether
**token `input_ids[t]` is a target**, unlike the native shard's input-aligned
mask. Labels and loss masks are mutually exclusive. The dataset rejects invalid
IDs, incompatible lengths, and sequences with no supervised target after the
causal shift. Attention masks always come from real lengths and padding, not
from supervision masks: prompts remain visible to attention.

Records are never packed by the data loader. Packed/segment/position-reset
metadata (`segment_ids`, `position_ids`, `cu_seqlens`, `seq_lengths`,
`document_ids`, and any other key) is rejected rather than silently permitting
cross-document attention. The trainer itself can pack the documents of one
optimizer step with per-document attention, `packing: window`
([Window packing](#window-packing)). Long examples fail by default; `truncation: right` enables an
explicit right cut. Check that the remaining sequence still contains a
supervised target.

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

On resume you may increase `max_steps`, change `save_every` and `output_dir`,
point `train_jsonl` at another file with the same bytes, and change the
performance-only keys `device` and, without `compile_model`,
`gradient_checkpointing`. `device` may change only within a device type (`cuda`,
`cuda:1` and, on a GPU host, `auto` are interchangeable): the device type and
dtype must stay the same. With `compile_model: true`, `gradient_checkpointing`
changes what the compiled graph saves or recomputes and how it fuses operations,
so it changes the results (on CPU, after 3 steps of a tiny Llama, 4 of its 21
weight tensors differ) and must stay the same. Any other configuration change,
and different dataset contents, are rejected; the error names each key that
differs, with its recorded and requested values. Without `compile_model`, a
resume on CPU that toggles `gradient_checkpointing` continues bitwise as the
uninterrupted run would. On a GPU this has not been measured yet; kernels whose
results vary between runs can make the two differ as much as two uninterrupted
runs differ from each other.

Checkpoints and `manifest.json` record their configuration, a resume-contract
version and a fingerprint; the checkout writes contract version 2. Format-3
checkpoints from earlier checkouts record no contract version and count as
version 1; the checkout resumes them under the rules above. A configuration key
added after a checkpoint was written is compared with its legacy value, the value
that reproduces the trainer's behavior from before the key existed: a format-3
checkpoint written before the checkout had `projection_scale_rule` resumes only
with `projection_scale_rule: constant`. Checkouts from before contract version 2
refuse version-2 checkpoints with the generic configuration error. The contract
covers configuration, not code: it does not notice two checkouts that run the
same configuration differently, such as the `rms` rule, whose computation changed
during 0.1.0a4 development without a new key.

The checkpoint format is version 3. The trainer refuses version-2 checkpoints,
written by 0.1.0a1–a3: their dropped LISA layers lost the step counters that
seed rounding noise and bases, and they predate `projection_scale_rule`. Finish
such a run with the release that started it, or start a new one.
Use a new output directory if its recorded metrics extend beyond the requested
checkpoint. The runner does not overwrite an existing unrelated training run.

`metrics.jsonl` reports supervised tokens, current trainable parameters, selected
layers, optimizer-state bytes by device, and peak allocated CUDA bytes. Its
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
The fused optimizer kernels run on CPU tensors in Triton's interpreter, where
they reproduce the counter-rounding oracle bit for bit (skipped when `triton` is
not installed, as with the CPU-only PyTorch wheels); packed windows are compared
with unpacked ones in FP32.
Each `5090-*.yaml` example also trains for two steps with its own settings on a
tiny Qwen3 stand-in that ties its embeddings like Qwen3-4B.
The installed wheel also runs the offline smoke CLI outside the checkout.

These checks establish executable algorithms and packaging, not GPU speed,
large-model convergence, or a 32 GB capacity guarantee. Compare loss/task quality,
complete optimizer-step time, peak CUDA memory, host memory, and data transfer on
the actual 5090. Keep the native trainer as a separate control run.
