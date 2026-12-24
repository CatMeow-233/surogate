# THOR 的工具推理 GRPO 在单张 RTX 5090 上的原生 co-locate 路线

本文说明 owner 的 THOR 训练项目（`thor_edit_exp`，分支 `rtx5090-launch-ready`）怎样在 surogate 的原生 co-locate GRPO 上运行：需要的两部分代码（ledger [T74](../patches/README.md) 与 [T75](../patches/README.md)）、配置、与 THOR 原方法的全部差异、已在 CPU 上做过的验证，以及要在显卡上做的测量。

**本文的任何内容都没有在 GPU 上运行过。** 下文的速度和显存数字都是估算，标明了出处；所有“相同”的结论都来自 CPU 测试，测试命令写在第 5 节。

## 1. 为什么不能照原样跑

THOR 的运行脚本 `thor_edit_exp/run_code_grpo.sh` 是 4 台 8 卡机器的配置：Qwen2.5-Math-7B 全参数微调（lr 1e-6，FSDP 加参数与优化器 offload），每轮 128 × 40 = 5,120 个 prompt、每个 16 条轨迹，即 81,920 条轨迹。单张 32 GB 的卡上：

- 全参数微调放不下：fp32 参数本身就是 7.62e9 × 4 B = 30.5 GB，更新时每参数至少 16 B（计算值）。co-locate 只支持 LoRA 加 BF16（`surogate/grpo/native_colocate.py`），一份 BF16 底座约 15.2 GB，LoRA r16 全部 7 个投影的权重、梯度和 Adam 状态约 0.65 GB（计算值）。
- 81,920 条轨迹一轮在单卡上估计超过 20 小时（按 Qwen3-8B LoRA BF16 SFT 实测 3.8k tok/s 推算，未测量）。按 128 × 16 = 2,048 条轨迹一步，估计约 32 分钟一步（同一假设，未测量）。
- surogate 原来没有 `Qwen2ForCausalLM`：`shared_execution` 对未注册的架构直接报错。

所以这条路线是**一个新的配置，不是 THOR 的复现**：模型更新方式（LoRA）、批大小和目标函数都不同，见第 3 节。

## 2. 两部分代码

### 2.1 Qwen2ForCausalLM（ledger T74）

声明在 `surogate/_fork/models/qwen2.py`，由 `surogate/dsl/models/__init__.py` 中的一行导入注册。它是 `Qwen3Model` 去掉 q/k RMSNorm、打开 q/k/v 偏置：

- `use_qkv_bias` 默认 True，并且**不从配置映射**。Qwen2 的 `config.json` 没有 `attention_bias` 键，而 transformers 的 Qwen2Attention 对 q/k/v 总带偏置、o_proj 不带。照 Qwen3 的写法映射 `attention_bias` 会建出无偏置的模型；而且映射过的键会被 `DslModel::validate_config_mapping` 拿去和 C++ 的 `PretrainedConfig` 比较，后者把缺失的 `attention_bias` 读成 false。
- `head_dim` 缺失时按 `hidden_size // num_attention_heads` 推导（Qwen2.5-0.5B 是 64，不是 Qwen3 的默认 128）。
- `rope_theta`、`rms_norm_eps`、tie、`rope_scaling` 和其他稠密声明一样由原生 `PretrainedConfig` 从 `config.json` 读取。
- Qwen2 的配置总写着 `sliding_window`（Qwen2.5-Math-7B 是 4096）和 `use_sliding_window: false`；运行时只对 `layer_types` 标为 sliding 的层开窗，Qwen2 配置没有 `layer_types`，所以不开窗。`use_sliding_window: true` 且确有开窗层（`max_window_layers` 小于层数）的检查点会被拒绝。
- 原生 serve（`surogate serve`）没有 Qwen2 目标。声明不给 serve block，所以 artifact 转换器会明确拒绝它，而不是按 Qwen3 推出一份带 q/k norm 对象的清单。co-locate 的 rollout 走训练模型服务（`shared_execution` 对 qwen3、qwen3_5 以外的类型都返回 `"training"`，无需修改）。

开关：不需要。这一行只给上游原本拒绝的架构增加声明，上游接受的每个架构编译出的 IR 不变。

### 2.2 THOR 环境与逐样本排除（ledger T75）

- `surogate/_fork/grpo_thor_env.py`：Verifiers 环境，入口 `load_environment`。按模块路径当作环境 id 使用。
- `surogate/_fork/thor/`：`source.py` 从 owner 的检出目录按语法树取出 THOR 的协议代码并原样执行（不复制）；`rollout.py` 是一条 rollout 的 token 级状态机；`scoring.py` 是奖励与三个过滤条件。
- `surogate/_fork/grpo_sample_exclude.py`：编排器一侧的排除，`surogate/grpo/orchestrator/buffer.py` 中一处、`surogate/grpo/orchestrator/grpo_orch.py` 中两处调用。

从 THOR 检出目录原样执行的代码（`thor_edit_exp/verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py`、`thor_edit_exp/verl/utils/dataset/rl_dataset.py`）：`OBS_START`、`OBS_END`、`extract_program`、`_detect_tool`、`_tir_generate` 内部的 `postproc_observation` 与 `_python_execution`、`code_interpreter_batch_call` 内部的 `postproc`、`check_abnormal_boxed_response`、提示模板（默认 `tir_base_0309`）。停止串、沙盒的 HTTP 超时（20 s）、`run_timeout`（30 s）、线程数（8）、`min_response_length`（150）也从同一份源码读出，所以 owner 改了 THOR 源码，下次启动就跟着变。沙盒的三个限制认两种写法：直接写的数，和 THOR 自 37ef826 起的 `self.config.get("sandbox_…", 默认值)`，后者取默认值；写成别的形式时，加载会报错并指出是哪一行。THOR 启动配置里改过的 `sandbox_request_timeout`、`sandbox_run_timeout`、`sandbox_max_workers` 这里读不到，要用环境参数 `sandbox_client_timeout`、`sandbox_run_timeout`、`sandbox_concurrency` 另外设置。`filter_ratio`（0.5，训练分支）同样读出，但**不会自动生效**：组阈值由编排器的 `SUROGATE_GRPO_SAMPLE_EXCLUDE_MIN_KEPT` 决定（默认 0.5）；两者不同时，环境在 `load_environment` 时打印一条警告，要跟随 THOR 就手动改这个环境变量。奖励由 `thor_edit_exp/verl/utils/reward_score/__init__.py` 的 `_default_compute_score` 计算（THOR 的数据源走 `math_verifier.compute_score`），在 `spawn` 进程池的工作进程主线程上调用。

移植时有两个陷阱，都已避开并有测试：

- **停止串被删掉**。训练路径的服务把消息内容截在停止串之前（`SharedModelServer._generate` 中的 `text[:min(matches)]`），而 `extract_program` 要看到闭合的 ``` 才返回程序；在内容上调用它永远找不到代码，整个 rollout 静默地不调用工具。环境改为对这一轮采样到的 token id 解码后再调用 `_detect_tool`。测试 `test_closing_fence_is_cut_from_the_server_content` 对真实的 `SharedModelServer` 证明了内容里没有闭合围栏、`_detect_tool` 在内容上返回 False、在解码的 id 上返回程序。
- **SIGALRM 不在主线程**。`math_verify` 用 `signal.alarm` 计时，离开主线程时 `parse()` 吞掉异常返回 `[]`，判定器退化为字符串比较。测试 `test_reward_runs_on_a_worker_main_thread` 在本机测得：`2\sqrt{3}` 对 `\sqrt{12}` 在进程池里得 1.0，在线程里得 0.0；`\frac{1}{2}` 对 `0.5` 得 1.0；`9^{9^{9^{9}}}` 对 `1` 在约 5 s 后超时得 0.0。

逐样本排除。THOR 在算奖励和优势之前去掉代码执行失败、回答不超过 150 个 token、最后 100 个 token 里没有非空 `\boxed{...}` 的样本；一组保留不足 ceil(0.5 × 16) = 8 个就整组丢弃（这里的阈值另有下限 2，见第 3 节）；全对或全错的判定和标准化优势都只用保留下来的样本。上游的过滤器只清掉 mask，奖励仍进入基线（`surogate/grpo/orchestrator/filters.py` 的说明）。环境把判定写成 `sample_exclude` 指标（权重 0 的 rubric 函数），T75 的两个钩子据此：

- `Buffer.update`：平组判断、奖励 EMA 和难易池只看保留样本的奖励；保留不足阈值的组不被接受，调度器继续生成，直到批次满（THOR 同样重新生成直到凑够 prompt）。
- 编排器循环：每组的优势用配置的优势函数只在保留样本上重算（`exclude_samples`；所以 `advantage.type: custom` 加 `import_path` 照常生效）；紧接着 `drop_excluded` 把被排除 rollout 的训练样本去掉，它们不进入打包批次，也不占训练 token，不计入 `progress/decode_tokens` 和 `progress/prefill_tokens`。`train_rollouts` 保留全部 rollout，因此该步的奖励、rollout 指标和 `progress/tokens` 仍描述生成的全部 rollout。

## 3. 与 THOR 原方法的差异

**模型与优化**

- LoRA 代替全参数微调，BF16 底座。THOR 的 lr 1e-6 是全参数微调的值，对 LoRA 不适用，需要另扫（例如 1e-5 到 1e-4，范围是猜测，未测量）。结果应报告为另一种方法。
- 规模：THOR 每轮 81,920 条轨迹、在同一批 rollout 上做 40 次优化器更新（`update_steps_per_round`）；这里建议 `batch_size: 2048`、`rollouts_per_example: 16`，每批一次更新。梯度噪声和有效更新次数都不同。

**目标函数中对不上的项**

- THOR：PPO 截断 0.2/0.28（clip-higher）、对 A<0 的 dual-clip c=3、token-mean，重要性比相对训练器重算的 old_log_prob；另加 `grpo_select_alpha` = 0.01 倍的 NLL，只作用于 A>0 的 token（`dp_actor.py`）。
- surogate：IPO 或 CISPO，重要性比相对推理时的 logprob，原生的融合 GRPO 步（一次前向一次反向）。最接近的设置是 `loss.variant: cispo` 加 `loss.ratio_clip: 1.28`；没有 dual-clip，没有 40 次小批更新，**没有 select-NLL 项**（`replay_tau` 路径把它的 token 从策略梯度里排除，不能代替“同一 token 上 PG 加 NLL”）。两边都没有 KL。
- 优势：THOR 用标准化优势、eps 1e-6、无偏 std。这里用上游的 `std_normalized_advantage` 加 `kwargs: {eps: 1e-6}`，在保留样本上与 THOR 逐位相同（第 5 节）。

**没有移植的部分**

- 步级 RL（`pass_rate_optimization`：从失败样本截掉最后一个代码块再减 100 个 token，派生 16 条续写，奖励为执行是否成功）。这需要编排器在同一步里派生新组，属于后续工作，也是质量改动。
- 验证分支（`validate=True` 时过滤全开、`filter_ratio` 0）。
- THOR 中与训练结果无关的两个缺陷不移植：`update_steps_per_round` 切小批时丢掉尾部样本（`dp_actor.py`），步级样本带的是前 k 个 prompt 的元数据（`ray_trainer.py`）。

**rollout 的差异（都来自保留采样 id 或按 rollout 而不是按批运行）**

- THOR 每轮把文本重新分词，训练用的是重新分词后的 id，不是采样出来的 id。这里训练采样到的 id，环境追加的观察文本单独编码，mask 按来源精确划分；THOR 按字符区间做 mask，跨越观察起点的那个 token 仍可训练（`_tokenize_and_find_mask_token_indices` 要求 token 起点不早于观察起点），这个问题在这里不存在。
  即使模型每一轮恰好采样出该轮文本的标准分词，两边也不同：用 Qwen2.5-Math-7B 的分词器，把“Let me compute this.\n```”、“python\nprint(1+1)\n```”、观察“\n```output\n2\n```\n”和“\nSo the answer is $\boxed{2}$.”逐段编码再接 EOS 得到 35 个 token，THOR 对拼接文本整体分词得到 34 个，在两处围栏与观察的交界不同（第一处逐段是“```”“\n”两个 token，整体是“``”“`\n”；第二处逐段是“`\n”“\n”，整体是一个“`\n\n”）。本机 CPU 上用 `AutoTokenizer.from_pretrained` 加载该模型的分词器文件，按上述四段 `encode(..., add_special_tokens=False)` 与 `tokenizer(拼接文本)` 比较即可复现。
- 带停止串的 token 后面的字符保留在上下文里。Qwen2.5 的分词器把 "```\n" 编成 `` 和 `\n 两个 token；模型在第二个 token 上停住时，这里的上下文是 "```\n" 再接观察的 "\n```output"，THOR 的文本在 "```" 处截断后再拼观察。
- 工具调用上限按 rollout 计：每条 rollout 自己执行 5 次后，下一次请求不再带停止串。THOR 的计数器 `num_llm_calls_available` 由整批共享，任何样本在某轮执行过代码就减一，所以 THOR 中一个样本可能不到 5 次自己的调用就进入无停止串的一轮。
- 长度，由环境参数 `generate_past_cut` 选择：
  - `false`（默认）：每次请求最多要剩余的 `max_response_length` 个 token，观察也截到剩余长度，到 3200 就结束。截断点之前的 token 与 THOR 相同。**保留集合可能与 THOR 不同**：THOR 不在 3200 处停，它只在整个序列超过 `prompt_length + response_length`（800 + 3200）时停（`_tir_generate` 每轮之后的检查），所以 prompt 短于 800 时，THOR 会在 3200 之后继续生成并执行代码；这些执行进入 `execution_passes`，代码过滤据此排除样本，尽管这些 token 随后被截掉。3200 之后才第一次执行失败的样本，THOR 排除，这里保留。指标 `thor_reached_cut`（回答达到 `max_response_length`）是可能受影响的 rollout 的比例，是上限。
  - `true`：THOR 的规则。生成直到序列达到 `max_prompt_length + max_response_length`，每轮的 `max_tokens` 是 `max_response_length`（THOR 的 vLLM `max_tokens`）且不超过剩余的序列长度；3200 之后的执行照样计入代码过滤；长度过滤、`\boxed` 检查和奖励只看前 `max_response_length` 个 token，训练轨迹也在那里截断（`cut_steps`）。代价是多生成的 token（不训练），指标 `thor_untrained_tokens` 记每条 rollout 多生成的数量；`thor_code_ok_changed_by_cut` 为 1 的 rollout 正是两种设置下代码过滤结果不同的那些。一个边界不同：序列恰好等于上限时这里结束，THOR 会再发一个长度等于 `max_model_len` 的请求。
  其余规则与 THOR 的差别（上面几条）两种设置相同。
- 执行失败后 THOR 在观察后面拼上 EOS 文本再结束；这里同样把 EOS 追加到用于过滤和计分的回答里，但失败后没有下一轮，这些 token 不进入任何训练样本（该样本本来就被排除）。
- 批级同步屏障（THOR 每个代码块两轮，每批最多 2 × 5 + 1 = 11 次 `generate`）不存在；rollout 各自推进，沙盒调用与解码重叠。不连续开代码块的轮数在 THOR 中没有上限，这里 `max_rounds` 默认 0 同样不设上限。
- 只剩 1 个保留样本的组：THOR 接受它（阈值低于 2 时才会出现，例如每组 2 条、比例 0.5，或很小的比例），优势为 r / (1 + eps)；这里阈值不低于 2，这样的组被丢弃，因为上游的 `std_normalized_advantage` 对单个样本的组给出 NaN。THOR 的配置（每组 16、比例 0.5，阈值 8）不受影响。
- 平组：surogate 的 `flat_group_filtering` 会把平组的题目移入冷却池（按 `recycle_flat_fraction` 回收），THOR 只在这一步丢弃。
- 批的计数：surogate 的 `batch_size` 数的是被接受组里的全部 rollout（含被排除的），THOR 数的是 prompt；排除之后每步实际训练的 rollout 数不固定。
- 奖励每条 rollout 只算一次（THOR 在 `ray_trainer.py` 中过滤前后各算一次）。

**保持不变（为了忠实，按 owner 的决定可以另改）**

- 沙盒：客户端超时 20 s 短于 `run_timeout` 30 s，20–30 s 才结束的程序被判为失败；退出码 0 但 stdout 为空也判为失败，观察写成超时信息（`vllm_rollout_spmd.py` 的 `send_request` 与 `postproc_observation`）。并发默认每个环境 worker 进程 8 个请求（THOR 每个 rank 8 个线程；编排器起几个环境 worker，总并发就乘几），可用 `sandbox_concurrency` 改，`sandbox_client_timeout` 可以改超时；两者都是改变奖励标签的质量改动。
- 判定器已知的边界（`1,2,3` 等于 `123`、`\sqrt[3]{8}` 不等于 2、模型自己写的 ```` ```output ```` 块绕过重复检测，见 `thor_edit_exp/5090_launch_pack/LAUNCH_5090.md` 第 2 节）随判定器保留。
- 隔离的 research_rl 结论（`thor_edit_exp/5090_launch_pack/QUARANTINED_CLAIMS.md`）不用来选择任何功能。

## 4. 用法

运行要求：owner 的 THOR 检出目录；编排器的 Python 环境里有 `json5`、`jsonlines`、`math_verify`（THOR 的 requirements 已列出）；SandboxFusion 在 `sandbox_url` 上运行；训练的 `sequence_len` 至少 4000（800 个 prompt token 加 3200 个回答 token）。

`orch.yaml` 中与 THOR 有关的部分（其余按 [rl-colocate 指南](../../docs/guides/rl-colocate.md)）：

```yaml
env:
  - id: surogate._fork.grpo_thor_env
    args:
      thor_root: <THOR 检出目录>
      model_path: <Qwen2.5-Math-7B 或 THOR 检查点目录>
      data_files: [<code_rl_train.parquet>]
      sandbox_url: http://127.0.0.1:8080/run_code
      reward_workers: 4        # 每个环境 worker 进程的奖励进程数
batch_size: 2048
rollouts_per_example: 16
max_inflight_rollouts: 512   # 不能省略，见下文“同时在途的 rollout”
sequence_len: 4000
sampling:
  max_tokens: 3200
  temperature: 1.0
  top_p: 1.0
advantage:
  type: custom
  import_path: surogate.grpo.orchestrator.advantage.std_normalized_advantage
  kwargs: {eps: 1.0e-6}
buffer:
  flat_group_filtering: true
```

`train.yaml` 中：`recipe: bf16`、`lora: true`，目标函数按第 3 节选 `loss: {variant: cispo, ratio_clip: 1.28}`（与 THOR 不同的目标）。

环境变量：`SUROGATE_GRPO_SAMPLE_EXCLUDE=1`（不设时 `sample_exclude` 只是指标，被排除的样本照常进入基线和训练）；THOR 的每个请求都带停止串，Qwen2 走训练模型服务，所以设 `SUROGATE_GRPO_DETOK=incremental`（ledger T11，CPU 模拟中每 token 主机开销从 361 µs 降到 8.6 µs，L=2048，见 [performance.md](performance.md)）。

同时在途的 rollout：`max_inflight_rollouts` 不写时等于 `batch_size`（2048）。co-located 的服务最多同时接纳 `max_num_seqs + max_pending_requests` 个请求，`max_pending_requests` 不写时由 `surogate/grpo/utils/capacity.py` 推出，最多 512（为了不让原生引擎的线程池超过容器的 pid 上限），所以 8 个 lane 时界是 520。超过这个界的请求立即得到 429，OpenAI SDK 重试约 48 s 后放弃，这条 rollout 就丢了；每组失败 16 次后组被丢弃（`Dropping group`），连续丢 8 组而中间没有一条 rollout 完成时运行以 `RolloutFailureLoop` 结束。7B 模型在 8–16 个 lane 上生成最多 3200 token、带几轮工具调用的 rollout，开头约 1500 个超出的请求在这个窗口内大多等不到 lane。因此写 `max_inflight_rollouts: 512`：8 或 16 个 lane 时它都在界内（推出的 `max_pending_requests` 为 504 或 496），解码速度由 lane 数决定，在途数从 2048 降到 512 不减少同时解码的请求（这是 capacity.py 中上游的论证，未在这个配置上测量）；代价是给平组过滤和排除留的备用组少了，整批被过滤时要多补几轮。不要同时写 `oversampling_factor`（两者都写时必须满足 `max_inflight_rollouts = batch_size × oversampling_factor`）。另一条路是显式写 `infer.max_pending_requests: 2048`：训练路径的 `SharedModelServer` 为每个等待的连接占一个线程，约 2048 个线程，在 `pids.max` 为 1024 的容器里会起不了线程，所以不推荐。界内的请求也还要在 `pending_timeout_ms` 之内等到一个 lane：它不写时是 0.9 × `client.timeout`，默认 1200 s 时为 1,080,000 ms（`surogate/grpo/utils/capacity.py`），等过了就被拒绝（429，计入 `admission_refused_timeout`），由客户端重试并重新排到队尾。按本文的吞吐估算 512 个在途请求能在这个时间内排空，但这没有测量过；lane 少时（例如照抄 `docs/guides/rl-colocate.md` 的 `max_num_seqs: 4`，约 508 个请求等 4 个 lane）更可能等不到，这时调大 `client.timeout` 或调小 `max_inflight_rollouts`。启动日志里出现 `This run can have … rollouts in flight, more than the … the engine will hold` 或 `[colocate inflight]` 的警告，就说明会丢 rollout。设 `SUROGATE_FORK_COLOCATE_INFLIGHT=refuse` 时这种配置在加载模型之前就被拒绝；`=bound` 时把 `max_inflight_rollouts` 自动降到界内（ledger T28，默认 `warn` 只打印一行）。

环境自己按剩余长度（第 3 节“长度”）设每次请求的 `max_tokens` 和停止串，`sampling` 中的 `max_tokens`、`stop` 被忽略；温度、top_p 等其余采样参数照常传给服务。环境参数的默认值就是 THOR 的值；`max_tool_calls`（5）、`max_response_length`（3200）、`max_prompt_length`（800）、`template_type`、`filter_code`、`filter_length`、`filter_boxed`、`min_response_length`、`max_rounds`、`generate_past_cut`（默认 false）、沙盒的三个参数都可以改。环境输出的指标：`sample_exclude`、`thor_code_ok`、`thor_length_ok`、`thor_boxed_ok`、`thor_tool_calls`、`thor_rounds`、`thor_response_tokens`、`thor_reached_cut`、`thor_untrained_tokens`、`thor_code_ok_changed_by_cut`。

开关一览：

| 开关 | 默认 | 结果类别 |
|---|---|---|
| T74（无开关） | 开 | 上游接受的架构逐位相同；Qwen2 原来无法运行 |
| `SUROGATE_GRPO_SAMPLE_EXCLUDE` | 0 | 0：与上游逐位相同。1：不同（基线、批内样本和训练 token 都变），这正是要的 THOR 行为 |
| `SUROGATE_GRPO_SAMPLE_EXCLUDE_MIN_KEPT` | 0.5 | 只在上一项为 1 时起作用；阈值 ceil(比例 × 组大小)，不低于 2 |
| 环境参数 `generate_past_cut` | false | false：到 `max_response_length` 停止，少生成 token，保留集合可能与 THOR 不同。true：THOR 的保留集合（与 false 相比结果不同），多生成的 token 不训练；两者的速度差未测量，见第 6 节第 8 项 |
| THOR 环境本身 | 只在配置里选用时 | 新环境，与 THOR 的差异见第 3 节 |

## 5. 已经做过的验证（CPU，无 GPU）

```bash
.venv/bin/python -m pytest -q fork/patches/tests/models/test_qwen2_spec.py
THOR_ROOT=<THOR 检出目录> .venv/bin/python -m pytest -q fork/patches/tests/grpo/test_sample_exclude.py fork/patches/tests/grpo/test_thor_env.py fork/patches/tests/grpo/test_thor_env_pool.py fork/patches/tests/grpo/test_thor_env_units.py
```

- Qwen2 声明：Qwen2.5-Math-7B 的配置映射为 128 宽的头、q/k/v 偏置、无 q/k norm，28 个 `matmul_bias`；编译出的 IR 由一个 fp64 解释器按顺序执行，权重经 IR 自己的 `hf_mapping` 从 transformers 的随机 2 层 `Qwen2ForCausalLM` 取得，logits 与 transformers 的差小于 1e-10（tie 与不 tie 两种）；把偏置置零，差超过 1e-3。这检查的是声明、配置映射和权重映射，不检查 CUDA kernel；解释器假定的算子语义来自 kernel 源码（`csrc/src/kernels/swiglu.cu` 的 `[up, gate]`、`csrc/src/kernels/rope.cu` 的 `(i, i + D/2)` 配对）。
- 排除：在合成的 THOR 批次上（6 个种子，每个 24 组 × 16，代码失败、长度、`\boxed` 结尾随机变化），保留集合与 THOR 自己的过滤代码（`generate_sequences` 中的过滤块，从检出目录执行）加平组规则完全相同，优势与 THOR 的 `compute_grpo_outcome_advantage` 逐位相同。关闭时两个钩子都返回原对象。
- 排除的边界：确定的一组 16 条，有效长度 149、150、151 和无 EOS 的 152，`\boxed` 起点距末尾 100 与 101 个 token；保留与否与 THOR 的过滤代码相同（150 排除、151 保留，100 在窗口内、101 不在）。只剩 1 个保留样本的组被两个钩子都丢弃，不产生 NaN；`drop_excluded` 去掉被排除 rollout 的样本，`grpo_orch.py` 的语法树检查确认它在打包循环之前调用。
- 环境：8 个场景（纯文本、先开围栏再写代码、工具次数用完、长度截断、预算截断观察、截断之后执行失败、执行失败、stdout 为空），`generate_past_cut` 两种设置各跑一次。THOR 的 `_tir_generate` 用脚本化引擎从检出目录执行，得到回答 id、观察 mask 和执行结果；移植版从 parquet 加载环境，经 Verifiers 的 `run_group`、HTTP、真实的 `SharedModelServer`（假训练器按位置重放 THOR 的模型 token）、本地沙盒、进程池奖励和编排器的 `interleave_rollout`，得到的训练样本 id 和 mask 与 THOR 逐 token 相同，奖励相同，沙盒请求体相同。“截断之后执行失败”场景中 THOR 的 `execution_pass` 为 0：`generate_past_cut: true` 时移植版的 `thor_code_ok` 也是 0，默认设置下是 1（第 3 节“长度”的差异）。奖励进程池：工作进程死掉后进程池被重建，调用重试一次（`fork/patches/tests/grpo/test_thor_env_pool.py`）。分词器是一字符一 token 的，所以 THOR 的重新分词是恒等的，比较是精确的；用 BPE 分词器时两边的差别就是第 3 节第一条。
- 上面的场景里，预算截断都发生在一步的开头（那一步整个被删掉），没有一个模型回合跨过 `max_response_length`，沙盒也总能连上。`fork/patches/tests/grpo/test_thor_env_units.py` 直接检查这些部分（几秒钟，大多不需要 THOR 检出目录）：`generate_past_cut: true` 时跨过截断点的回合只保留截断点之前的 token 并标记 `is_truncated`，截断点之前结束的回合不变，正好在截断点结束的回合完整保留、下一步删掉；服务端返回 `length` 时回合标记为截断，返回 `stop` 时不标记；沙盒拒绝连接时得到 `{"error": "unknown"}`，有 `THOR_ROOT` 时再确认 THOR 把它写成 `UnknownError` 观察并按执行失败结束样本；`rounds` 每次请求加一，`max_rounds` 和预算两种结束方式都生效。

## 6. 要在 RTX 5090 上做的测量

都未在 RTX 5090 上验证。

1. **Qwen2 前向与 transformers 对齐（T74）**。
   `QWEN2_MODEL_PATH=<Qwen2.5-Math-7B 目录> .venv/bin/python -m pytest -q fork/patches/tests/models/test_qwen2_onboarding_gpu.py`
   它在 2 层切片上运行上游的 Qwen3 onboarding 比较。四项都通过（`blocks[0].res_att`、`xF`、`residual_final` 的 RMS 小于 5e-2，大激活的相对误差小于 2^-6）即确认；任何一项失败即否定，先看 `tmp/onboarding_qwen2_dumps` 中哪一层开始偏离。
2. **7B 能否装下并生成**。按第 4 节配置、`max_steps: 2`、`batch_size: 32`、`rollouts_per_example: 16` 运行 `surogate grpo-colocate`。读启动日志的显存行和第一步的 `train/cycle_duration_ms`；能完成两步即确认可运行，OOM 即否定，记下 `decode_memory_bytes` 和 `sequence_len`。估算是底座 15.2 GB 加 LoRA 状态 0.65 GB（未测量）。
3. **工具调用真的发生**。同一次运行中 `thor_tool_calls` 的均值应大于 0，`sample_exclude` 的比例应接近 THOR 日志中被代码过滤掉的比例；均值为 0 说明程序没有被抽出来，否定。
4. **奖励在主线程**。在训练用的编排器环境里运行 `THOR_ROOT=<THOR 检出目录> .venv/bin/python -m pytest -q fork/patches/tests/grpo/test_thor_env.py -k main_thread`，通过即确认。
5. **排除的效果**。同一配置分别以 `SUROGATE_GRPO_SAMPLE_EXCLUDE=0` 和 `=1` 各跑 20 步，比较每步的 `progress/decode_tokens` 加 `progress/prefill_tokens`（进入训练批次的 token）、`train/cycle_duration_ms` 和 AIME/AMC 上的 Pass@1。不要用 `progress/tokens`：它按 `train_rollouts` 计算，两种设置都包含被排除的 rollout。=1 时每步的训练 token 应恰好少掉该步 `sample_exclude` 为 1 的 rollout 的样本 token（同一步的 rollout 指标里可以算出）；少得不对即否定。Pass@1 的差别是质量结果，不预测方向。
6. **一步的时间**。按第 4 节配置（`batch_size: 2048`、`max_inflight_rollouts: 512`）读 `time/generate_completions`、`train/cycle_duration_ms` 和 `time/step`。估算约 32 分钟一步（未测量），它假定 2048 条 rollout 都得到服务、没有一条被拒绝。只有在启动日志没有第 4 节“同时在途的 rollout”所说的两条警告、日志中没有 `Dropping group`、`RateLimitError` 和 `APITimeoutError`、`shared_weights.jsonl` 中 `admission_refused_capacity`、`admission_refused_timeout` 和 `admission_disconnected_waiting` 都保持 0 时，这一步的时间才算数。后两项不为 0 说明有请求在队列里等过了 `pending_timeout_ms`（被拒绝，得到 429）或等过了客户端的 `client.timeout`（客户端断开）；OpenAI SDK 会不打日志地重试这两种请求，重试排到队尾，所以只看前面几条时这种运行也会被当成合格；实测值替换本文第 1 节的估算。
7. **LoRA 经过 q/k/v 偏置的梯度（T74）**。
   `QWEN2_MODEL_PATH=<Qwen2.5-Math-7B 目录> .venv/bin/python -m pytest -q -s fork/patches/tests/models/test_qwen2_lora_gpu.py`
   在同一个 2 层切片上用非零的 rank-8 适配器训练一步，把适配器梯度与 fp32 transformers 参考（适配器作为前向 hook）比较，方法和容差取自上游的 `tests/test_qwen3_5_gdn_lora.py`。通过即确认：o_proj 与 MLP 的相对 L2 不超过 0.2（校准），每个 q/k/v 适配器的余弦大于 0.98、相对 L2 不超过 max(0.1, 1.5 × 校准最差值)。失败即否定；`-s` 打印的 JSON 给出最差值。第 2 项只确认能跑两步，梯度错了也会通过。
8. **`generate_past_cut` 的影响**。第 2 项的配置各跑 5 步，环境参数 `generate_past_cut` 分别为 false 和 true。读 `thor_reached_cut`、`thor_code_ok_changed_by_cut`、`thor_untrained_tokens` 的均值和 `time/generate_completions`。true 时 `thor_code_ok_changed_by_cut` 的均值就是默认设置与 THOR 的代码过滤结果不同的 rollout 比例；它接近 0 就说明默认设置的差别可以忽略，明显大于 0 就说明要用 true 才是 THOR 的保留集合。两者 `time/generate_completions` 之差就是多生成 token 的代价（目前没有估计值）。
