# Fork 性能说明

本文记录 fork 的性能改动、测量方法和开关。这些内容原先写在上游用户文档 `docs/guides/performance.md` 和 `docs/guides/metrics.md` 中；为让这两个文件与上游保持一致、同步时不产生冲突，现集中到这里。各节与 [ledger](../patches/ledger.toml) topic 的对应关系：

| 节 | ledger topic |
|---|---|
| [避免冗余工作与交接](#避免冗余工作与交接) | T1、T3、T4、T6、T7、T8、T19 |
| [不能捕获的整步只预热一次](#不能捕获的整步只预热一次) | T20 |
| [重计算回放的冗余工作](#重计算回放的冗余工作ledger-t30t31) | T30、T31 |
| [FP8 delayed scaling 下的回放掩码（T131）](#fp8-delayed-scaling-下的回放掩码t131) | T131 |
| [CPU 优化器并行](#cpu-优化器并行) | T5 |
| [cpu_training 主机端步](#cpu_training-主机端步) | T13、T14、T15、T39 |
| [LoRA 融合输入梯度](#lora-融合输入梯度) | T2 |
| [GRPO 周期计时](#grpo-周期计时) | T6 |
| [cpu_training 的 AdamW 状态 checkpoint](#cpu_training-的-adamw-状态-checkpoint) | T21 |
| [cpu_training 的 8-bit CPU AdamW 状态（T38）](#cpu_training-的-8-bit-cpu-adamw-状态t38) | T38 |
| [GPT-OSS 预量化 LoRA 的专家输入梯度](#gpt-oss-预量化-lora-的专家输入梯度) | T25 |
| [GRPO 训练路径 rollout 服务的主机开销](#grpo-训练路径-rollout-服务的主机开销) | T11、T12 |
| [服务端 GQA 形状注册](#服务端-gqa-形状注册) | T16 |
| [冻结权重的 FP8 操作数](#冻结权重的-fp8-操作数) | T34、T35、T36、T37 |
| [原生 SFT 的打包评估](#原生-sft-的打包评估ledger-t50) | T50 |
| [实验训练器的速度与显存开关](#实验训练器的速度与显存开关) | 无（fork 自有代码 `fork/experimental`） |
| [实验训练器：融合的随机舍入更新与 GA 窗口打包](#实验训练器融合的随机舍入更新与-ga-窗口打包) | 无（fork 自有代码 `fork/experimental`） |
| [服务端启动时的固定显存：嵌入投影、采样表与对话 checkpoint](#服务端启动时的固定显存嵌入投影采样表与对话-checkpoint) | T66、T67、T68 |
| [GGUF K-quant 多列解码](#gguf-k-quant-多列解码ledger-t58) | T58 |
| [服务端 nucleus 与宽采样的 FP32 归一化（ledger T42）](#服务端-nucleus-与宽采样的-fp32-归一化ledger-t42) | T42 |
| [服务端语法掩码的线程池填充与锁页上传（ledger T43）](#服务端语法掩码的线程池填充与锁页上传ledger-t43) | T43 |
| [8-bit AdamW 的 BF16 master 随机舍入](#8-bit-adamw-的-bf16-master-随机舍入) | T70 |
| [蒸馏损失的尾桶 KL](#蒸馏损失的尾桶-kl) | T71 |
| [GGUF 单列解码的多行 block](#gguf-单列解码的多行-blockledger-t82) | T82 |
| [cpu_training 的非块权重与梯度](#cpu_training-的非块权重与梯度ledger-t92) | T92 |
| [recompute: auto](#recompute-autoledger-t93) | T93 |
| [原生 co-located GRPO 的 rollout 并发](#原生-co-located-grpo-的-rollout-并发ledger-t94) | T94 |
| [服务端 SM 12.0 的 NVFP4 tile 表](#服务端-sm-120-的-nvfp4-tile-表ledger-t98)（含 [64–255 token：table255](#64255-tokentable255)） | T98 |
| [同样 B × GA 时更大的 micro-batch](#同样-b--ga-时更大的-micro-batchledger-t100t101) | T100、T101 |
| [打包文档的 varlen 门控 delta rule](#打包文档的-varlen-门控-delta-ruleledger-t102-与-t103) | T102、T103 |
| [co-located GRPO 阶段之间的空闲](#co-located-grpo-阶段之间的空闲ledger-t104t105) | T104、T105 |
| [MoE 的 r3_corrected 路由回放](#moe-的-r3_corrected-路由回放ledger-t118) | T118 |
| [SharedServer 的 KV 精度](#sharedserver-的-kv-精度ledger-t119) | T119 |
| [失配度量](#失配度量ledger-t120) | T120 |
| [cpu_training 的 CPU 步与下一步重叠（T121–T123）](#cpu_training-的-cpu-步与下一步重叠t121t123) | T121、T122、T123 |
| [cpu_training 的 embedding 更新拆成两半（T137）](#cpu_training-的-embedding-更新拆成两半t137) | T137 |
| [cpu_training 前几块的 AdamW 矩留在卡上（T138）](#cpu_training-前几块的-adamw-矩留在卡上t138) | T138 |
| [服务调度：成组 prompt 只 prefill 一次、批量收尾、按积压决定轮次窗口](#服务调度成组-prompt-只-prefill-一次批量收尾按积压决定轮次窗口ledger-t124t126) | T124、T125、T126 |
| [宽采样行的有界 top-128 与证书](#宽采样行的有界-top-128-与证书ledger-t127) | T127 |
| [不截断采样行拆到多个 CTA](#不截断采样行拆到多个-ctaledger-t128) | T128 |
| [prompt 注意力的 tile 从最长的开始](#prompt-注意力的-tile-从最长的开始ledger-t129) | T129 |
| [GDN 融合 prefill 按 value 行分成两条](#gdn-融合-prefill-按-value-行分成两条ledger-t144) | T144 |
| [FP8 块缩放 GEMM 的 stream-K](#fp8-块缩放-gemm-的-stream-kledger-t141) | T141 |
| [短 prompt chunk 的长 KV 历史拆到多个 CTA](#短-prompt-chunk-的长-kv-历史拆到多个-ctaledger-t142) | T142 |
| [可训练 LM 头的权重梯度也在前向里算](#可训练-lm-头的权重梯度也在前向里算t134) | T134 |
| [decode 图的 executable 只留 K 个批大小](#decode-图的-executable-只留-k-个批大小ledger-t136) | T136 |
| [回放直接用前向保留的 qkv、注意力输出投影与 gate/up](#回放直接用前向保留的-qkv注意力输出投影与-gateupledger-t130) | T130 |
| [可训练权重的 FP8 图像](#可训练权重的-fp8-图像t135) | T135 |
| [反向的 wgrad 放到第二条流](#反向的-wgrad-放到第二条流t147) | T147 |
| [GRPO 训练路径服务的排队与中止](#grpo-训练路径服务的排队与中止ledger-t28) | T28 |
| [原生 GRPO SharedServer 睡眠前释放保留的 KV](#原生-grpo-sharedserver-睡眠前释放保留的-kvledger-t29) | T29 |
| [服务端 NVFP4 通用形状的单 token GEMV](#服务端-nvfp4-通用形状的单-token-gemvledger-t46) | T46 |
| [服务端 block-FP8 的 5–16 token 用窄 tensor-core kernel](#服务端-block-fp8-的-516-token-用窄-tensor-core-kernel路线图-serve-r7未改代码) | 无（路线图 serve R7，未改代码） |
| [GGUF 解码的融合启动](#gguf-解码的融合启动) | T62、T63 |
| [MTP 轮的查找草稿](#mtp-轮的查找草稿ledger-t78) | T78 |
| [MTP 服务：长上下文的图预留与空闲引擎的 prompt 打包](#mtp-服务长上下文的图预留与空闲引擎的-prompt-打包ledger-t85t86以及没有实现的按会话草稿数) | T85、T86 |
| [GGUF 解码链的依赖启动](#gguf-解码链的依赖启动ledger-t89) | T89 |
| [NVFP4 单 token GEMV 的依赖启动](#nvfp4-单-token-gemv-的依赖启动ledger-t145) | T145 |
| [TensorRT-LLM 融合 MoE 的依赖启动与 widen 折叠](#tensorrt-llm-融合-moe-的依赖启动与-widen-折叠ledger-t146) | T146 |
| [解码注意力用满所有 SM](#解码注意力用满所有-smt95t96) | T95、T96 |
| [训练 NVFP4 GEMM 的按形状 stream-K](#训练-nvfp4-gemm-的按形状-stream-kledger-t97) | T97 |
| [常驻的量化冻结 base](#常驻的量化冻结-baset113t114) | T113、T114 |
| [rollout 期间释放训练器 arena](#rollout-期间释放训练器-arenapython-rl-r26没有实现) | 无（路线图 python-rl R26，没有实现） |
| [LM 头的 logits 复用与 forward_grad](#lm-头的-logits-复用与-forward_gradt107) | T107 |
| [温度为 1 的 pass 与训练前向的 accuracy](#温度为-1-的-pass-与训练前向的-accuracyt108) | T108 |
| [SFT 的 LM 头行压缩保留 CUDA graph](#sft-的-lm-头行压缩保留-cuda-grapht109) | T109 |
| [长行与打包行上的训练注意力](#长行与打包行上的训练注意力ledger-t115t116t117) | T115、T116、T117 |
| [FP8 矩阵指令的速率](#fp8-矩阵指令的速率ledger-t110t112) | T110、T111、T112 |

下文各节的 RTX 5090 检查都收进了 `fork/dev card` 的实验目录表（[card.md](card.md)）：一次会话按目录表跑正确性、速度与显存，写出结果页面与 `best.env`。
| [采样排序键只按一个列 tile 预留](#采样排序键只按一个列-tile-预留ledger-t148) | T148 |
| [不开重计算时 MoE 层在反向重建 X 与 A](#不开重计算时-moe-层在反向重建-x-与-aledger-t132) | T132 |
| [Qwen3.5 GDN 训练保留前向的 o、H 与 VNew](#qwen35-gdn-训练保留前向的-oh-与-vnewledger-t133) | T133 |
| [回放在 fp8-hybrid 下也用 T130 保留的投影输出](#回放在-fp8-hybrid-下也用-t130-保留的投影输出ledger-t152) | T152 |
| [冻结专家的输入梯度走 FP8](#冻结专家的输入梯度走-fp8t151) | T151 |

尚未实现的改进项、要先在 5090 上跑的零代码实验和研究中发现的缺陷见[性能路线图](perf-roadmap/README.md)（2026 年 10 月无 GPU 的效率研究，按收益排序，标出各项在本分支的状态）。

优化应针对完整的训练迭代，包括输入获取和通信。孤立的 kernel 改进只有在缩短关键路径时才有帮助。比较改动时，保持模型、recipe、序列长度、batch、硬件拓扑和质量目标不变。

## 找出受限资源

对于一个包含 `F` 次运算、`H` 字节 HBM 流量、`L` 字节跨设备链路传输的阶段，乐观下界是 `F / compute_rate`、`H / HBM_bandwidth` 与 `L / link_bandwidth` 三者中的最大值。依赖关系、启动开销、流水线气泡和不完全的重叠都会使实际时间变长。请使用目标 GPU 上实测的持续速率，仅凭规格峰值不够。现有的 SOL 估计衡量的是计算侧，并不能说明显存或通信已经饱和。

用 Nsight Systems 采集一段预热后的短训练区间，然后在不挂 profiler 的情况下重新做基准测试。在选择要优化的 kernel 之前，先检查 GPU 空闲间隙、CUDA API 等待、内存拷贝、集合通信和各 stage 之间的不均衡：

```bash
nsys profile -o train-trace <training-command>
nsys stats --report cuda_gpu_kern_sum train-trace.nsys-rep
nsys stats --report cuda_api_sum train-trace.nsys-rep
nsys stats --report cuda_gpu_mem_size_sum train-trace.nsys-rep
```

对已确定的 kernel，用 Nsight Compute 检查实际达到的显存带宽、tensor core 利用率、occupancy 和寄存器溢出。区分有效的模型计算与 checkpoint 重计算。对于 GRPO，还要把[周期计时](#grpo-周期计时)与计算步吞吐量对比，并按墙钟时间跟踪 policy lag、KL 和 reward。`turn_diagnostics` 有意使用较慢的诊断路径；比较的各次运行应使用相同设置。

## 避免冗余工作与交接

训练运行时无需修改配置即应用以下优化：

- FP8 反向使用缓存的转置权重，不再额外量化一份用不到的未转置副本。全参微调仍通过现有的 weight manager 刷新可变权重缓存。
- 在 recipe 驱动的 matmul 反向中，冻结或未请求的权重梯度不再需要一个权重大小的临时缓冲区。这降低了 stack/arena 需求；并不意味着每个 matmul 都少了一次 CUDA 分配调用。
- 已就绪的 GRPO batch 会被立即打包。接收为空时仍保留轮询退避和取消检查。
- 打包文档的边界改用 NumPy 运算检测，不再用 Python 逐 token 遍历。只读源数组使用 `ravel` 视图；填充后的原生输入保留独立的可写存储。按 rank 分配 batch 时保持顺序，不再反复从列表头部删除元素。
- GRPO trainer 中单 worker、单 run 的 packer 把打包好的 micro-batch 直接交给本地 loader。外部 orchestrator 的流量仍使用配置的文件系统或 ZMQ 传输。只有一个槽位的有界交接可防止覆盖尚未消费的 batch，现有的 NumPy 转换保留 mask、文档位置、teacher/turn 元数据和 routing replay 数据。独立或多 worker 的 packer 仍走传输路径。
- Dispatch-PP 把两个常驻的边界张量作为一批读取：先分配主机端目标缓冲区再排队拷贝，整批只等待一次。这去掉了一个多余的显式完成栅栏；传输仍使用现有的主机边界协议，不是 P2P 或零拷贝。
- 通用 FP8 MoE 反向不再分配只有前向 recipe 才使用的输入量化缓冲区。这节省了与 `routed_tokens * input_features` 成正比的对齐 scratch 及其统计量。它降低的是 stack 需求；已预留的 arena 不一定立即释放显存。
- 全参数 MoE 权重反向在每个 expert 都有 token、且每个目标元素都会被 beta 为零的 GEMM 覆盖时，跳过对整个 dW 的清零。覆盖步中，空 expert 的梯度仍保持为零；累加时从不清除已有梯度。冻结的 LoRA base 不走这条 base 权重路径。
- 重计算回放 MoE 层时，以及分块训练（`sequence_chunks > 1`）中 `train_step_graphed` 的 KV sweep 中，不再计算路由统计（每个回放或扫过的 MoE 层少一次单 CTA 的 kernel）。这同时修复了 `aux_loss` 与 `z_loss` 偏大的问题（重计算时为 2 倍；分块时第一个微步之后的每个微步再多计一次），见 [upstream-errata.md](upstream-errata.md#moe-路由统计在重计算回放和分块训练的-kv-sweep-中重复累加fork-已修复ledger-t19)。

## 不能捕获的整步只预热一次

`train_step_graphed` 在捕获整步 graph 之前，先 eager 跑一遍所有微步的前向和反向，再丢弃结果（`zero_grads`，恢复 RNG 状态），并按这一遍测得的高水位把 DSL stack 缩小一次。含捕获不安全 op 的模型（MoE 路由与 grouped GEMM、EP 的 dispatch/combine，见 `graph_executor.cpp` 的 `is_capture_unsafe_op_type`）从不捕获：每一步都走 eager 分支，`gs.captured` 一直为 false，所以上游每一步都多跑一遍被丢弃的前向+反向和一次流同步。受影响的是非 QLoRA、非预量化的 MoE SFT：`use_cuda_graphs` 默认开启，Python 侧没有为 MoE 关掉 graph 的规则。QLoRA、预量化、`offload_master`、`sequence_chunks > 1` 等已经关掉 graph 的配置不受影响（eager 分支不跑 warmup），`ep_size > 1` 保留 warmup（见下文）。发布的示例中受影响的是 GLM 的 BF16 dummy MoE 配置：`examples/sft/glm/dummy-full.yaml`、`dummy-lora.yaml` 与 `dummy-long-context.yaml`（模型由 `examples/sft/glm/create_dummy.py` 生成，4 个路由专家、每个 token 选 2 个；`recipe: bf16`、`sample_packing: true`、`ep_size` 为默认的 1，graph 保持开启）。其余 MoE 示例要么是 QLoRA 或预量化的 checkpoint，要么用 `sequence_chunks > 1` 或 `ep_size > 1`。

ledger T20：`has_capture_unsafe_ops()` 在第一次 warmup 之前就已知（graph 在 `allocate_run_state` 中编译），所以这类模型只在第一次执行的步跑 warmup，stack 照旧在那里缩小一次，之后的步跳过它。判断在 `fork/native/include/surogate_fork/full_step_warmup.h` 的 `run_warmup` 中。warmup 不留下 eager 分支会用到的状态：梯度在微步 0 清零，RNG（包括 executor 自己的状态）被恢复，loss 缓冲在微步 0 重新初始化，FP8 记录的 amax 在 `begin_step` 中清零、历史只由优化器滚动，MoE 统计在微步 0 清零。因此结果应逐位相同，这只是读代码的结论。例外是专家并行：warmup 会推进 sticky EP plan 的年龄（`ep_strategy.cpp`，`ep_plan_refresh_interval` 默认 16），跳过后 plan 按不同的节奏刷新，结果仍正确但不再逐位相同，所以 `ep_size > 1` 时每步仍跑 warmup。EP 也想跳过时，可以用上游的 `SUROGATE_DSL_GRAPH_SKIP_WARMUP=1`，它对所有模型都跳过 warmup，也不再缩小 stack。

开关：默认开启，因为它只去掉重复且被丢弃的工作。`SUROGATE_FORK_FORCE_GRAPH_WARMUP=1` 恢复上游行为，即每步都跑 warmup。

预期：设一遍前向+反向为 P、优化器为 U，一步从 2P+U（加一次同步）变为 P+U，加速 (2P+U)/(P+U)。roadmap 对 LoRA 估计为 1.9–2.0 倍 tok/s，MoE 全量微调的优化器占比更大，加速更少。峰值显存不变，因为两遍从不重叠；每遍的分配流量不变，每步减半。

尚未在 GPU 上验证。5090 检查：LFM2-8B-A1B 或 OLMoE-1B-7B 一类模型，BF16 LoRA，B=2，GA=4，至少 50 步，比较默认与 `SUROGATE_FORK_FORCE_GRAPH_WARMUP=1`：

- tok/s：期望至少 1.8 倍。
- `nsys stats --report cuda_gpu_kern_sum`：每个优化器步的 GemmGrouped kernel 数减半。
- 100 步的 loss 逐位相同，报告的 MoE 统计相同。
- allocator 峰值（`debug_memory_breakdown`）在 ±1% 内，stderr 中仍然有一次 “DSL stack shrunk before full-step capture”。

便宜的冒烟检查：用 `examples/sft/glm/create_dummy.py` 生成 dummy 模型（见 `examples/sft/glm/README.md`），以 `examples/sft/glm/dummy-lora.yaml` 跑默认与 `SUROGATE_FORK_FORCE_GRAPH_WARMUP=1` 各一次：10 步的 loss 与报告的 MoE 统计逐位相同。这只检查结果不变；dummy 模型太小，不用来测速。

零代码对照：上游的 `SUROGATE_DSL_GRAPH_SKIP_WARMUP=1` 跳过包括第 0 步在内的全部 warmup 和 stack 缩小，stack 因此会大一些。

## 重计算回放的冗余工作（ledger T30、T31）

`recompute: true`（默认）时，反向在每个块之前用 `replay_layer_forward`（`compiled_ops_execute.cpp`）重跑这个块的前向 op，再把保存列表中这个块的条目改指向重算出的张量。两处工作因此是多余的：前向把 MoE 中间张量复制进持久缓冲（反向读到的是回放的值），回放又跑了结果没人读的 op。两项都默认关闭：按读代码的结论梯度应逐位相同，但没有在 GPU 上验证过，所以等所有者实测后再决定默认值。不设开关时与上游完全相同。

### MoE 中间张量不再持久化（T30）

上游的 `save_moe_layer_tensors`（`compiled_ops_save.cpp`，由 `execute_forward` 的 `on_fwd_layer_end` 调用）没有重计算判断：每个 MoE 层结束时，它把这一层所有名字属于 MoE 的张量 D2D 复制进按名字分配的 `SavedTensorCache` 缓冲（先用 256 MiB 的 MoE-saved arena，之后 `cudaMalloc`），`prepare_saved_buffers_for_capture` 和 `save_tensors` 也对保存列表中的 MoE 名字强制持久化。前向回放开启时这些副本在反向读之前就被回放结果替换，缓冲却在整个运行期间保持分配，每个 micro-step 还要付一遍复制。

`SUROGATE_FORK_MOE_SKIP_REPLAYED_SAVES=1`（默认关闭，每个进程读一次）让这三处跳过满足下列条件的 MoE 张量：它只由某一层范围内的 op 产生，并且这一层之外没有 op 读它，也没有 op 通过别名 op（View、Narrow、Split、Transpose、Concat）读与它共享存储的张量。判断在 `fork/native/include/surogate_fork/moe_replay_saves.h` 的 `layer_local_owners`，按前向图缓存。下一个块通过 view `mlp_down` 读 `moe_out`，所以 `moe_out`（M10 形状下每层 16.8 MB）保留副本。只在前向回放开启、前向覆盖整个图（不是 dispatch-PP 的子范围）、`ep_size` 为 1、没有开 saved-tensor offload 时生效；`moe_topk` 在自己做 softmax 时用显式 `force_persist` 调用 `save_tensors` 保存它的输入（Qwen3-MoE 与 LFM2-MoE 的图中是 `moe_softmax`/`moe_sigmoid` 输出的 `router_probs`，top-k 自己做 softmax 时是 `router_logits`），这个副本在 eager 运行中照旧复制；但这个名字在保存列表中且被判定为层内张量时，`prepare_saved_buffers_for_capture` 不再为它预分配缓冲，GraphExecutor 内部的 CUDA graph 捕获中这次强制保存于是走上游已有的“捕获中不能分配则只存元数据”分支，没有副本。反向读的仍是回放重新绑定的值，结果不受影响。

估计（不是测量）：roadmap 的 M10 形状（C=2048、E=64、k=8、专家中间维 1024、4096 个 token、32 层）每层少持久化约 0.47 GB，32 层约 15.1 GB（含 `router_probs`，按 FP32 计；roadmap 的 15.6 GB 含 `moe_out`、不含 `router_probs`），每个 micro-step 少约 30 GB 的 D2D 读写。实际减少的只是 256 MiB arena 之外的 `cudaMalloc` 部分。真实图中的 MoE 张量集合以卡上的计数为准。

### 回放只运行反向会读的 op（T31）

稠密 SwiGLU 块中，down 投影的输出 `mlp_down` 只被下一个块的融合残差 norm 读，而那个 norm 的反向读的是它自己的 residual 与 rstd；down matmul 的反向读它的输入（swiglu）和权重，不读输出。上游的回放仍然跑 down GEMM、它的输入量化和两个 LoRA-down GEMM。

`SUROGATE_FORK_REPLAY_DCE=1`（默认关闭，每个进程读一次）在回放中跳过结果没人读的纯 op。按前向图、反向图和保存列表算一次每层的掩码（`fork/native/include/surogate_fork/replay_live_mask.h`）：根是反向可能读的每个前向张量（保存列表；反向 op 的每个非梯度输入，按 tensor id 和名字；以及与反向非梯度输入同层同 slot 的前向输出，这覆盖了 `<field>_flat` 一类别名）；然后在这一层的 op 上从后往前做活性传播。可以跳过的只有 MLP tile group 之外的 Matmul、MatmulBias 与 View，其余 op（路由、MoE、注意力、norm、EP、保存）一律照跑，所以 MoE 层与 Gemma 的 post-norm 块自动保留 down。被跳过的 matmul 像 `dispatch_matmul` 一样消耗 FP8 输入预量化标志（gate 投影除外），之后的 matmul 不会把这一层的缓冲当作已量化。FP8 delayed scaling 下不跳过任何 op（recipe 每次 matmul 都记录 amax；另开 T131 时例外，见下文）；fp8-hybrid 配方不论 `fp8_amax_history_len` 都建 FP8 scaling 状态（`dsl_run_state.cpp`，`has_fp8_delayed_scaling()` 因此为真），所以 T31 对每个 fp8-hybrid 运行（`qwen3-lora-fp8.yaml`，QLoRA 的 `qwen3-lora-qfp8.yaml`、`qwen3-lora-qfp4.yaml`、`qwen3-lora-qbnb.yaml`，以及同样是 `recipe: fp8-hybrid` 的 `qwen3-lora-nvfp4.yaml`）都不起作用、也不打印 trace 行，只在 bf16 与 nvfp4 配方下生效。`SUROGATE_FORK_REPLAY_DCE_TRACE=1` 在每次回放时向 stderr 打印 `[fork-replay-dce] layer=<L> skipped=<k> of <n> ops`。roadmap 附带的 LN1 回放改动（不超过 0.2%）没有做。

估计（不是测量）：Qwen3-0.6B 每 token 每层少 3.15M 次乘加（down GEMM，C=1024、C_ff=3072），Qwen3-8B 少 50.3M 次（C=4096、C_ff=12288），另加 rank 16 的 LoRA-down；roadmap 估计步 FLOPs 分别 −5.2% 与 −8.1%。每个回放层的 base GEMM 从 4 个变为 3 个。`dispatch_matmul` 在同一次调用里执行 down 投影的 LoRA（`apply_lora_forward_payload` → `apply_lora_contribution`），所以 LoRA 挂在 `down_proj` 上时，每个回放层还少两次 LoRA GEMM（x·A 与 (x·A)·B；设了 `SUROGATE_ENABLE_LORA_B_SMALL_RANK` 时第二次可能是小 rank 专用 kernel，`lora_dropout` 大于 0 时另少一个 dropout kernel）。

### FP8 delayed scaling 下的回放掩码（T131）

做什么：`SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED=1`（默认关闭，每个进程读一次，必须同时设 `SUROGATE_FORK_REPLAY_DCE=1`）让 T31 的掩码在 FP8 delayed scaling 下也生效，也就是在每个 fp8-hybrid 运行（`qwen3-lora-fp8.yaml` 及 QLoRA 的各配置）里。重计算开启时，回放不再跑稠密块中没人读的 down GEMM、它的 E4M3 输入量化、它的 view 和挂在 `down_proj` 上的两个 LoRA GEMM。

为什么以前不跳：delayed scaling 下 `FP8HybridRecipe::forward_matmul` 用历史 scale 量化 matmul 的输入，并把这次输入的 absmax 并入 `recorded_amaxes[q]`（q 是这一层这个投影的 quantizer 编号，down 投影是 `FWD_SWIGLU`）。跳过 matmul 就少了一次记录。为什么少这一次不改变结果（读代码的结论）：

- 记录是取最大值：`quantize_with_delayed_scale_kernel` 经 `handle_absmax_reduction` 对 float 的位做无符号 `atomicMax`，同一个值再并一次不变（max(a, a) = a）。
- `GraphExecutor::begin_step` 只在 micro step 0 把记录清零；只有优化器步里的 `delayed_scaling_update` 读这些记录并更新 scale。一个层的前向与它的回放之间，scale 不变、记录不被读。
- 回放量化的是前向的同一份数据（重计算的约定），所以它写的是前向已经写过的值。delayed scaling 下 SwiGLU、融合 gate/up 与融合残差 norm 都不预量化（它们的条件要求 `!has_fp8_delayed_scaling()`），量化在 down matmul 里面，随它一起去掉；反向不读 FP8 前向缓冲（`fp8_forward_quants()` 只在前向 op 里用）。

逐 op 的检查：每个可跳过的 op 先按 `fp8_quantizer_index` 算出它会记录的编号；只有同一层里在前向中运行过的某个 op 记录同一个编号时，它才可以跳过，否则它的记录会是这一步唯一的一次，它照跑（`replay_live_mask.h` 的 `delayed_prunable`，在活性传播之前生效，所以它读的输入也保持活着）。前向是否运行过一个 op 按前向的 `required_mask` 判断；前向只覆盖图的一段（dispatch-PP 的 `mFwdOpLo`/`mFwdOpHi`）时整层照跑。在今天的图上前向运行每个 op，这一检查不会留下任何 op，它防的是以后前向与回放运行的 op 不同。

是否逐位相同：按读代码的结论，loss、梯度、amax 历史与 scale 逐位相同，前提是回放的输入与前向逐位相同（T31 与 T130 依赖的同一个重计算约定）。如果某个配方下回放与前向不是逐位相同，上游的回放会把 max(a, a′) 并进记录，打开开关后记录变成 a，之后的 scale 可能变：那时就不是逐位相同类，开关保持关闭。

显存：不变（不分配东西）。速度：只少做事，不会变慢。

日志：第一次在 delayed scaling 下用掩码时向 stderr 打印一行 `[fork T131] replay DCE under FP8 delayed scaling: on (a skipped matmul's amax record repeats the forward's)`；`SUROGATE_FORK_REPLAY_DCE_TRACE=1` 照旧每层打印 `[fork-replay-dce] layer=<L> skipped=<k> of <n> ops`。错误的值在建 GraphExecutor 时（`init_compiled_execution` 的第一句，第一次前向之前）抛出 `std::invalid_argument`：不是 `0`、`1` 或空，或者设了 `1` 而没有设 `SUROGATE_FORK_REPLAY_DCE=1`。不开重计算、从不回放的运行也在这里被拒绝。两个变量都不设时与上游完全相同。

估计（不是测量，待 RTX 5090 实测）：Qwen3-8B（36 层，C=4096，C_ff=12288），每个 micro-step 4096 个 token，重计算开启。回放里的 down GEMM 是 2 × 4096 × 4096 × 12288 × 36 = 14.8 TFLOP，在 650–830 TFLOPS 的持续 FP8 速率下约 17.9–22.8 ms；再加上旁边的访存：down 输入的 E4M3 量化（每层读 100.7 MB BF16、写 50.3 MB）、LoRA-down 再读一遍同一个 BF16 输入（100.7 MB）、LoRA-B 累加进 4096 × 4096 的 BF16 输出（读写约 67 MB），每层约 320 MB，每个 micro-step 约 11.5 GB，按 1.5–1.6 TB/s 的有效带宽约 7–7.7 ms（量化约 3.4 ms，LoRA-down 读约 2.2 ms，LoRA-B 读改写约 1.5 ms），记作 6–8 ms。合计每个 micro-step 约少 24–31 ms，约 5–8%。没有 FP8 权重缓存、每次调用都量化冻结权重时，还少每层一次 down 权重的量化（约 0.25 GB 流量）。T130 在 FP8 配方下不起作用，所以 fp8-hybrid 下每个回放层都有这一项。

**本机检查**：`fork/dev test patches -k replay_dce_fp8_delayed`。探针把 fork 头文件编译成主机 C++，对一个 fp8-hybrid 的 Qwen3 稠密层（融合 gate/up + SwiGLU）打印回放的 op 表：只开 T31 时每个 op 都跑，开 T131 后 down 与它的 view 被跳过，被跳过的 op 的 quantizer 编号是前向记录的编号的子集；只有回放才会记录的编号让那个 op 和喂它的 view 照跑；开关的解析与报错。另一部分在 Python 里按位模拟记录（无符号最大值）与历史更新，按真实顺序（micro step 0 清零、前向各层、反向逆序回放、GA 个 micro step、优化器步）比较有无回放记录：amax 历史与 scale 逐位相同；回放输入与前向不同时则不同。其余是对上游代码的 pin，包括 `init_compiled_execution` 的第一句是开关检查；探针也确认只调用这个检查（不回放）时错误的值同样被拒绝。`compiled_ops_execute.cpp` 与 `graph_executor.cpp` 用 surogate-common 的编译命令编译通过；没有在 GPU 上运行过。

**在 RTX 5090 上验证（待做）**：`examples/sft/qwen3/qwen3-lora-fp8.yaml` 改为 `model: Qwen/Qwen3-8B`、`max_steps: 50`、`save_steps: 50`，`recompute` 保持默认。同一构建跑两次：A 设 `SUROGATE_FORK_REPLAY_DCE=1`，B 再加 `SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED=1`；B 先加 `SUROGATE_FORK_REPLAY_DCE_TRACE=1` 跑 2 步。

- 生效：B 的日志有 `[fork T131]` 那一行，每个回放层打印 `skipped=2`；A 不打印 trace 行。打印 `skipped=0` 说明这个模型的反向读了 `mlp_down`，记录下来。
- 数值：50 步的 loss 与梯度范数逐位相同，第 50 步 adapter 权重的 sha256 相同。不相同就否定“逐位相同”（最可能的原因是回放与前向不逐位相同，scale 因此变了），开关保持关闭。
- 速度：`nsys stats --report cuda_gpu_kern_sum` 中，B 每个 micro-step 少 36 次 FP8 GEMM、36 次 `quantize_with_delayed_scale_kernel` 和挂在 `down_proj` 上的 72 次 LoRA GEMM；50 步 tok/s 中位数快 4% 以上，步时间每个 micro-step 少 25 ms 上下。变慢则否定；快得少于 2% 说明 FP8 GEMM 在这张卡上比估计的快很多或回放不在关键路径上，记录下来。
- 显存：`debug_memory_breakdown` 的峰值在 ±1% 内。

### 本机检查

```bash
fork/dev test patches -k "moe_replay_saves or replay_live_mask"
```

两个测试把 fork 头文件编译成主机 C++（需要 C++17 编译器，没有时跳过），用 Qwen3-MoE 与稠密 Qwen3 块的图模型检查哪些张量保留副本、哪些 op 被跳过（每个回放层 4 个 base GEMM 变 3 个；post-norm、反向按 slot 读 `mlp_down`、tile group 时一个也不跳），按探针的判断把上面的字节数与乘加数重新算一遍（这只是重算 roadmap 的估计：尺寸与形状写在测试里，哪些张量、哪些 matmul 算进去由 fork 头文件决定；它不是独立的参照，也不是测量），并固定 `compiled_ops_save.cpp` 与 `compiled_ops_execute.cpp` 中的调用点。两个上游文件用 surogate-common 的包含路径编译通过；没有在 GPU 上运行过。

### 在 RTX 5090 上验证（待做）

T30，M10 一类模型：在 `examples/sft/lfm2/lfm25-lora-bf16.yaml` 的基础上改 `model: LiquidAI/LFM2-8B-A1B`、`sequence_len: 2048`、`per_device_train_batch_size: 2`（BT=4096）、`gradient_accumulation_steps: 4`、`max_steps: 20`、`save_steps: 20`、`debug_memory_breakdown: true`，`recompute` 保持默认。同一构建跑两次：不设开关，以及 `SUROGATE_FORK_MOE_SKIP_REPLAYED_SAVES=1`；两次都设 `JEV_SAVED_OFFLOAD_TRACE=1`。

- 显存：`[saved-trace] preallocate_exit` 一行的 `bytes=` 与 `count=`，以及 `nvidia-smi --query-gpu=memory.used --format=csv -lms 200` 的峰值。开关打开时 `bytes=` 应少约 0.47 GB × 层数（LFM2-8B-A1B 的层数与形状不同，按它的配置换算），峰值至少少 12 GB 才算达到 roadmap 的目标；低于 1 GB 说明真实图中的 MoE 张量大多被判定为跨层读取，记录下来。
- 数值：20 步的 loss 与梯度范数逐位相同，第 20 步 adapter 权重文件的 sha256 相同。任何差异都否定“逐位相同”，开关保持关闭。
- 速度：`nsys profile` 一个预热后的 micro-step，`nsys stats --report cuda_gpu_mem_size_sum`：Device-to-Device 字节数应少约 2 × 0.47 GB × 层数；步时不得变慢（50 步 tok/s 中位数，在 ±1% 内或更快）。
- 原来放不下的形状：默认 OOM 的 BT 在打开开关后能否跑完 20 步。

T31，稠密 LoRA：`examples/sft/qwen3/qwen3-lora-bf16.yaml`（Qwen3-0.6B）与改为 `model: Qwen/Qwen3-8B` 的同一配置，再加 `qwen3-lora-fp4.yaml`（`recipe: nvfp4`）；fp8-hybrid 的配置（`qwen3-lora-fp8.yaml`、`qwen3-lora-qfp8.yaml`）不在其中，T31 单独在那里不起作用（见上；那里的检查见 T131）；每个配置 `max_steps: 50`、`save_steps: 50`，同一构建不设与设 `SUROGATE_FORK_REPLAY_DCE=1` 各跑一次。

- 生效：先设 `SUROGATE_FORK_REPLAY_DCE=1 SUROGATE_FORK_REPLAY_DCE_TRACE=1` 跑 2 步，每个回放层应打印 `skipped=2`（down matmul 与它的 view）；打印 `skipped=0` 说明反向确实读了 `mlp_down`，这一项对该模型没有收益，记录下来。
- 数值：50 步的 loss 与梯度范数逐位相同，第 50 步 adapter 权重的 sha256 相同（fp4 也要求逐位相同；不相同就否定该配置下的“逐位相同”）。
- 速度：`nsys stats --report cuda_gpu_kern_sum` 中，把 cuBLASLt 的 GEMM kernel 与 rank 16 的 LoRA GEMM（以及小 rank 专用 kernel）分开计数。所列配置都把 LoRA 挂在 `down_proj` 上（`lora_target_modules` 含 `down_proj`），所以每步应少约 3 × 层数 × micro-step 数次 GEMM 启动（1 次 base、2 次 LoRA）；`lora_target_modules` 不含 `down_proj` 的配置只少 1 × 层数 × micro-step 数。FP4 配置中 base GEMM 是低精度 GEMM，它的输入量化 kernel 仍然运行；50 步 tok/s 中位数，roadmap 的目标是 8B 至少快 4%、0.6B 至少快 2.5%；变慢则否定。
- 显存：`debug_memory_breakdown` 的峰值在 ±1% 内。

## CPU 优化器并行

训练库直接链接 `OpenMP::OpenMP_CXX`，因此其现有的 CPU AdamW、梯度范数和向量加法 pragma 的启用与服务端 encoder 无关。该 imported target 只对 C++ 源文件施加主机编译选项，不会把 `-fopenmp` 直接传给 nvcc。安装匹配的编译器运行库，例如 GCC 的 `libgomp` 或 Clang 的 `libomp`。

### 每个并行区的线程数

`cpu_training` 的全参微调在每个 rank 线程上执行 CPU 优化器步（`AdamW8BitOptimizer::step_cpu_streaming`）：先对所有主机梯度求范数，再对每个参数调用一次 AdamW，每个张量各开一个并行区，每步两轮。rank 线程启动时用 `nvmlDeviceSetCpuAffinity` 把自己绑定到 GPU 所在 NUMA 节点的 CPU 上（`set_cpu_affinity()`，只作用于调用线程），team 线程继承这个掩码；libgomp 的默认线程数却在库加载时按整个进程的掩码算出。于是在多路或多 NUMA 主机上，默认 team 的线程比它能用的 CPU 多，并在每个 barrier 上空转。上游在 `cudaSetDevice` 之前调用 `set_cpu_affinity()`（`comm.cpp` 的 rank 线程先绑定、再构造通信器），新线程的当前设备是 0，所以每个 rank 都绑定到 GPU 0 的 CPU 上，多个 rank 共用同一组 CPU；fork 没有改这一点。

因此 `cpu_adamw.cpp` 的每个并行区都由 `fork/native/include/surogate_fork/omp_team.h` 的 `OmpTeam` 决定线程数（ledger T5）：

- 元素数少于 `kOmpMinParallelElems` = 65536 时用 1 个线程：并行区的 `if` 子句为假，循环在调用线程上执行。
- 否则用调用线程当前掩码中的 CPU 数（每次进入这样的并行区都重新读取，一次 `sched_getaffinity` 系统调用），除以掩码与它重叠、且正在并行区中或离开并行区还不超过自己共享窗口的调用线程数（含它自己），至少 1，至多 `omp_get_max_threads()`。一个调用线程的共享窗口是它两次并行区之间最长空闲间隔的 2 倍，至少 1 秒（`kOmpSharerGapFactor`、`kOmpSharerWindowNs`）。同一个 serial group 中的调用线程（rank 线程与它排队的主机函数，ledger T14，见[主机梯度加法](#主机梯度加法t14)）合起来只算一个。

team 因而不超过调用线程掩码中的 CPU 数；同一组 CPU 上的几个 rank 平分这些 CPU，绑在不相交 CPU 上的 rank 互不影响。rank 线程两步之间的空闲是一次前向/反向加梯度卸载，它的共享窗口随之变长，所以从第 3 步起，无论前向/反向多长，同一组 CPU 上的 rank 在步与步之间仍互相计入。前两步例外：第 1 步时各 rank 还没有登记，第 2 步时它们还没有步间间隔可参考，窗口只有 1 秒；前向/反向超过 1 秒时，这一步最先进入的 rank 在其他 rank 的第一个并行区之前用满整组 CPU。之后某次步间空闲超过此前最长间隔的 2 倍时（例如中途保存 checkpoint），那一步也是如此。用满整组 CPU 时，libgomp 为该 rank 创建的 worker 在并行区结束后先空转一段时间（`GOMP_SPINCOUNT`）再睡眠；每个 rank 只分到 1 个 CPU 时，它与其他 rank 争用 CPU（见下文 R=2 共用 2 个 CPU 的几行）。线程退出时注销；只连续调用过几次优化器就停下的线程（例如 Python 线程通过 `AsyncStaleAdamW` 调试接口以 `overlap=False` 运行）空闲 1 秒后不再计入，不会长期占用份额。

环境变量：

- `OMP_NUM_THREADS` 是上限，只能把线程数调低。在设置了 CPU 配额（cgroup `cpu.max`）的容器中设置它：libgomp 和 `OmpTeam` 都不读取配额。
- `OMP_WAIT_POLICY=PASSIVE` 让 team 线程在两个并行区之间睡眠而不是空转，把 CPU 让给同一组 CPU 上的 CUDA 与 NCCL 线程，代价是每个并行区多一次唤醒。阈值按 worker 已睡眠的情况选取（见下文阈值测量中“冷”的两列），在本机上 PASSIVE 与默认等待策略的步耗时相同（23.2–24.5 ms 对 24.2–28.1 ms，8M + 64×4096，R=1，绑定 2 个 CPU）。
- 不要设置 `OMP_PROC_BIND` 或 `OMP_PLACES`：libgomp 按进程的掩码计算 place，会把 team 线程绑到 rank 的掩码之外。

### 数值

逐元素的 AdamW 更新与串行构建逐位相同，与线程数无关：每个元素由一个线程按同样的算术计算。梯度范数不再用 `reduction(+)`：`ordered_block_sum` 把每个张量分成 `kOrderedSumBlock` = 16384 个元素的块，块内按下标顺序求和，块和再按块的顺序相加。结果与线程数、绑定、阈值以及是否启用 OpenMP 都无关。不超过一块的张量与上游的串行循环逐位相同；更大的张量与上游从左到右的单个累加器在 double 的末几位不同。在下表的 8M + 64×4096 负载上，相对于精确和（`math.fsum`），上游顺序的误差是 −7.9e-12，分块顺序是 −1.2e-14；裁剪用的 float 范数在上游顺序、分块顺序和修复前的 OpenMP 结果之间都相同，但在舍入边界上不能保证。

修复前的 `reduction(+)` 结果随 team 大小变化，线程多于 2 个时还取决于各线程完成的先后：在下表的 toy 负载上，同一进程中两个 rank 对相同的梯度求得的范数在 12 次 R=2 运行中有 9 次相差 1 ulp（Llama 形状的 6 次运行中没有出现），单 rank 的重复运行也在两个值之间变化。修复后每个 team 大小、每次运行、每个 rank 的结果都相同。请在目标主机上验证梯度裁剪与数值容差，以及实际的优化器步耗时。

### 测量

主机：4 vCPU 的 KVM 虚拟机（Intel Xeon，family 6 model 207，2.1 GHz，1 个 socket，无 SMT，16 GB 内存），没有 GPU，测量时与其他会话共用。“两个 socket”用两组不相交的 2-CPU 掩码模拟：rank 线程像 NVML 那样只绑定自己。代码：`cpu_adamw.cpp` 用训练库的编译命令（GCC 13.3，`-O3 -fopenmp`，libgomp）编译，链接进 `fork/native/bench/cpu-optimizer/pinbench.cpp`；该程序在每个 rank 线程上执行 `step_cpu_streaming` 的 CPU 部分（范数，然后每个参数一次 `cpu_adamw_step_bf16`，FP32 master、BF16 梯度）。负载：toy 是一个 8M 元素的张量加 64 个 4096 元素的张量；Llama 形状是 L=8、h=896、im=4864、V=32000（embedding、`lm_head` 与各层矩阵，共 75 个张量、1.78 亿元素，近似 Qwen 0.5B 但词表较小）。每格是 3 轮的中位数，每轮取最慢 rank 的步耗时中位数（toy 6 步，Llama 4 步，均不含预热步）；只在机器其余进程占用低于 0.25 个 CPU 时计时，否则重测。“每步前空闲 1.2 s”的两行在每步之前让所有 rank 先睡 1.2 秒（`pinbench` 的 `GAP_MS`），代替 GPU 上超过 1 秒的前向/反向。R=2 共用 2 个 CPU 的 4 行是共享窗口改为随步间间隔放大之后重测的（同一台虚拟机，toy 9 轮，Llama 形状 3 轮）；其余各行只有一个调用线程或掩码不相交，不受共享窗口影响，沿用第一次测量。

| 配置 | 负载 | 串行（T5 之前） | OpenMP 默认（修复前） | 修复后 |
|---|---|---:|---:|---:|
| R=1，绑定 2/4 个 CPU | toy | 43.6 ms | 1056 ms | 27.3 ms |
| R=2，两个“socket”各 2 个 CPU | toy | 46.9 ms | 32.0 ms | 25.7 ms |
| R=2，共用 2 个 CPU（上游的 GPU 0 绑定） | toy | 47.1 ms | 56.2 ms | 50.1 ms |
| R=2，共用 2 个 CPU，每步前空闲 1.2 s | toy | 49.1 ms | 56.1 ms | 51.8 ms |
| R=1，不绑定（对照） | toy | 44.5 ms | 13.1 ms | 13.3 ms |
| R=1，绑定 2/4 个 CPU | Llama 形状 | 945 ms | 1540 ms | 479 ms |
| R=2，两个“socket”各 2 个 CPU | Llama 形状 | 949 ms | 554 ms | 504 ms |
| R=2，共用 2 个 CPU | Llama 形状 | 997 ms | 1010 ms | 1007 ms |
| R=2，共用 2 个 CPU，每步前空闲 1.2 s | Llama 形状 | 1008 ms | 1057 ms | 1022 ms |
| R=1，不绑定（对照） | Llama 形状 | 925 ms | 279 ms | 255 ms |

- 修复前，绑定 2 个 CPU 的单 rank 开 4 个线程（`/proc/<pid>/task` 中 4 个线程的掩码是 0-1），两个 rank 共用 2 个 CPU 时开 8 个；修复后分别是 2 个和 3 个（第 3 个是一步开始时短暂用满 2 个 CPU 时创建的 worker，之后在 libgomp 的线程池中睡眠）。修复前在该配置下设 `OMP_NUM_THREADS=2` 得 21.1–24.3 ms，`OMP_WAIT_POLICY=PASSIVE` 得 28.0–30.9 ms；修复后设 `OMP_NUM_THREADS=1` 得 44.8–48.6 ms，与串行相同。
- 两个 rank 共用 2 个 CPU 时没有可并行的 CPU，修复前的 8 个线程比串行慢。修复后从第 3 步起每个 rank 的每个并行区都只有 1 个线程（在测量程序中逐个并行区记录线程数核对过），但仍比串行慢约 3 ms（toy 约 6%，9 轮分别是 47.8–58.2 对 46.5–48.7 ms；Llama 形状约 1%）。这个差距不来自线程数，具体来源没有单独测量。
- 每步前空闲 1.2 s 时，第一版修复的固定 1 秒共享窗口每步都会过期：每步最先进入的 rank 都用满 2 个 CPU，并留下一个空转的 worker，toy 为 57.9 ms（9 轮 55.5–60.1 ms），Llama 形状为 1060 ms，与修复前相当。共享窗口随步间间隔放大后，这种情况只出现在前两步（计时的只有第 2 步），toy 为 51.8 ms，Llama 形状为 1022 ms。
- 不绑定时 toy 修复后略慢（13.3 对 13.1 ms，3 轮分别是 11.9–14.4 对 11.8–15.3 ms）：64 个 4096 元素的张量在阈值以下串行执行。
- 修复前 toy 负载的两个 R=2 格是 5 次有效运行的中位数：第一版测量程序在 rank 的结果不同时中止，第 2 轮的这两次因此没有计时，之后又补测了 3 轮。
- 所有配置中，更新后的 master 与两份矩逐位相同（FNV 哈希一致）。

阈值的测量：K 个 N 元素的张量（共约 4M 元素），串行构建对比总是开 team 的构建（`-DSUROGATE_FORK_OMP_MIN_PARALLEL_ELEMS=0`，team 按上面的规则确定）；“热”是 libgomp 默认的等待（worker 在并行区之间空转），“冷”是 `GOMP_SPINCOUNT=0`（worker 每次都要唤醒）。每格是一次运行（6 步的中位数），串行 → 并行，单位 ms。先是 AdamW 更新的耗时：

| N | 2 个 CPU，热 | 2 个 CPU，冷 | 4 个 CPU，热 | 4 个 CPU，冷 |
|---:|---:|---:|---:|---:|
| 4096 | 17.5 → 12.9 | 16.8 → 37.0 | 16.5 → 7.7 | 18.2 → 71.0 |
| 16384 | 17.0 → 9.7 | 16.5 → 15.6 | 17.4 → 11.8 | 18.1 → 23.9 |
| 32768 | 18.5 → 9.4 | 17.5 → 12.2 | 16.3 → 6.3 | 17.5 → 14.1 |
| 65536 | 17.8 → 11.3 | 17.2 → 10.4 | 16.9 → 9.3 | 17.5 → 8.2 |
| 131072 | 17.7 → 11.4 | 17.6 → 12.1 | 17.6 → 6.0 | 18.7 → 7.6 |

再是整步（范数 + 更新）的耗时：

| N | 2 个 CPU，热 | 2 个 CPU，冷 | 4 个 CPU，热 | 4 个 CPU，冷 |
|---:|---:|---:|---:|---:|
| 4096 | 21.7 → 18.8 | 20.9 → 41.8 | 20.6 → 12.6 | 23.0 → 78.2 |
| 16384 | 21.0 → 14.0 | 20.4 → 19.7 | 22.0 → 17.4 | 22.5 → 28.5 |
| 32768 | 23.1 → 11.8 | 21.4 → 16.9 | 20.2 → 11.0 | 22.1 → 26.6 |
| 65536 | 21.9 → 14.6 | 21.4 → 13.9 | 20.9 → 11.6 | 21.6 → 12.9 |
| 131072 | 22.0 → 14.8 | 21.7 → 16.6 | 21.6 → 8.0 | 24.8 → 11.7 |

阈值按整步选取：65536 是 4 种条件下整步都快于串行的最小 2 的幂。只看更新，32768 在 4 种条件下已经都更快；但在 32768 元素、4 个 CPU、冷的情况下，范数从 4.00 ms 变成 10.97 ms，整步反而更慢（22.1 → 26.6 ms）。每格只测了一次，32768 与 65536 的差别在这台共享虚拟机的噪声范围内，选 65536 偏保守。更小的张量在 worker 已睡眠时并行反而更慢（4096 元素时更新慢 2–4 倍）。范数每个元素的计算量更小：65536 元素时，热的情况下并行更快（2 个 CPU 4.2 → 3.3 ms，4 个 CPU 4.0 → 2.3 ms），冷的情况下相对串行在 −9%（2 个 CPU，4.09 → 3.73 ms）到 +13.5%（4 个 CPU，4.08 → 4.63 ms）之间。

复现：`run.sh` 读取构建目录中的 `compile_commands.json`，`make configure` 不生成它，因此先运行 `make configure`，再运行 `cmake -S csrc -B csrc/build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON`。`fork/native/bench/cpu-optimizer/run.sh csrc/build` 用其中 `cpu_adamw.cpp` 的编译命令，把同一份源码编译成带 OpenMP（`openmp`）和去掉 `-fopenmp`（`serial`）的两份对象，并运行上表的配置。用检出的源码时，`openmp` 是“修复后”，`serial` 是这份源码的串行构建（范数仍按分块顺序求和）；加上 `CPU_ADAMW_SRC=<(git show 9a6018f2:csrc/src/runtime/optimizers/cpu_adamw.cpp)` 则编译修复前的源码（T5 只链接了 OpenMP，没有改这个文件），这时 `serial` 是“串行（T5 之前）”，`openmp` 是“OpenMP 默认（修复前）”。`CONFIGS` 换成其他配置（例如阈值测量用的 `flat:N:K` 形状）。尚未在真实的多路主机上测量；GPU 主机上的端到端优化器步耗时也未测量。

### OpenMP 测试

独立的回归测试用 `fork/dev test openmp` 运行，需要 C++ 编译器和 OpenMP，但不需要 GPU 或 CUDA 头文件。`training-openmp-contract` 检查训练用的 OpenMP 辅助函数能让一个真实的双 worker 主机库生效，并得到精确的整数输出；运行时的线程数限制可能导致显式跳过。`training-openmp-team` 用同一个 OpenMP 辅助函数（`surogate_enable_training_openmp()`）编译 `omp_team.h`（该测试不设构建类型，优化级别与训练库的 `-O3` 不同），检查阈值、绑定线程的线程数及其 team 线程的掩码、共用与不相交掩码的分配规则和共享窗口，以及 `ordered_block_sum` 在 1–4 个线程下与串行分块顺序逐位相同。这两个测试都不编译 CUDA 训练库；`cpu_adamw.cpp` 中的并行区由源码 pin `fork/patches/tests/native/test_cpu_adamw_openmp.py`（`fork/dev test patches`）检查。

## cpu_training 主机端步

`cpu_training` 全参微调的主机在每个优化器步上做三件事：micro-step 0 开始时准备主机梯度；梯度累积步数 GA>1 时，从 micro-step 1 起把每层暂存到主机的 BF16 梯度加到主机梯度上；最后一个 micro-step 之后在 rank 线程上求范数并执行 CPU AdamW（线程数与范数的求和顺序见上节）。

| 改动 | ledger | 开关 | 数值 |
|---|---|---|---|
| 删去 micro-step 0 对每个主机梯度的 memset | T13 | 默认开启（去掉的是冗余工作）；`SUROGATE_FORK_HOST_GRAD_MEMSET=1` 恢复上游的 memset | 主机梯度逐字节相同 |
| 主机梯度加法向量化，并在 `OmpTeam` 的 team 上并行 | T14 | `SUROGATE_FORK_HOST_GRAD_ACCUM=1` | BF16 逐位相同；FP32 除 NaN 的 payload 外逐位相同 |
| 块梯度的 D2H 与主机加法移到 grad store 自己的 stream | T14 | `SUROGATE_FORK_GRAD_D2H_STREAM=1` | 不改变数值，只改变排队的 stream |
| CPU AdamW 向量化 | T15 | `SUROGATE_FORK_CPU_ADAMW_SIMD=1` | 基线 ISA 没有 FMA 的构建（上游的 x86-64 wheel）中除 NaN 的 payload 外逐位相同；基线 ISA 有 FMA 时开关被忽略（见“数值”） |
| 梯度范数的块交错 | T39 | `SUROGATE_FORK_CPU_NORM_ILP=1` | 范数逐位相同（见[下文](#梯度范数的块交错t39)） |
| CPU AdamW 的 8-bit 状态 | T38 | `SUROGATE_FORK_CPU_ADAMW_8BIT=1` | 与 FP32 矩不同（矩被量化），见[单独一节](#cpu_training-的-8-bit-cpu-adamw-状态t38) |

T13 默认开启，`SUROGATE_FORK_HOST_GRAD_MEMSET=1` 恢复上游的做法；T14、T15、T38、T39 的开关默认关闭，关闭时行为与上游相同。这些开关都在进程中第一次用到时读取一次环境变量，只有值恰好为 `1` 时生效。

### 步开始的清零（T13）

上游在 `DslGradStore::start_micro_step(0)` 中、micro-step 0 的反向排队之前，在 rank 线程上逐个 `std::memset` 全部主机梯度：Qwen3-8B 是 16.4 GB，桌面 CPU 的单核约 0.55–0.8 s；本机单线程 memset 约 8.5 GB/s（见下文测量），16.4 GB 约 1.9 s。这段时间里 rank 线程不排队反向，只有已经排队的前向能遮住它。而 micro-step 0 的 D2H（块梯度的 `offload_layer_grads`、其余梯度的 `offload_non_block_grads`）在任何读取之前就整块覆盖了这些缓冲。

grad store 在排队每次写入主机梯度的拷贝之前，调用 `fork/native/include/surogate_fork/host_grad_overwrites.h` 中 `HostGradOverwrites` 的 `before_copy()`，传入与拷贝相同的目标地址和字节数；`zero_rest()` 每步至多一次，只清零这一步没有任何拷贝写过的缓冲，调用点在第一个读者之前：micro-step 1 起的 `start_micro_step`，以及只有一个 micro-step 时的 `wait_all_offloads`。全参微调中没有这样的缓冲；没有设备存储的非块梯度、或某层在 micro-step 0 没有卸载时才会有。如果某个缓冲这一步的第一次拷贝只覆盖它的一部分（比缓冲短，或从缓冲中间开始），`before_copy()` 在这次拷贝排队之前就把整个缓冲清零，与上游先 memset 再拷贝的顺序相同。现在的三处拷贝都按分配主机缓冲时所用张量的 `bytes()` 整块拷贝，不会走到这一步；这条规则保证以后新增的部分拷贝结果也正确。主机梯度因此与 memset 路径逐字节相同：整块覆盖的缓冲，两种做法都是拷贝来的字节；部分覆盖的缓冲，两种做法都是在零上叠加各次拷贝；其余缓冲，两种做法在第一次被读之前都是零。清零不会与 GPU 竞争：`zero_rest()` 只清零这一步没有拷贝写过的缓冲；`before_copy()` 只在这一步还没有拷贝写过该缓冲时清零，并且在它对应的拷贝排队之前完成；上一步的拷贝已在上一步的 `wait_all_offloads` 中完成；读这些缓冲的主机函数和优化器都在清零之后才排队或运行。主机梯度唯一的读者是 `step_cpu_streaming`，它在 `wait_all_offloads` 之后读；源码 pin `fork/patches/tests/native/test_cpu_step_hooks.py` 检查这一点，并检查 grad store 中写入主机梯度的三处拷贝都先调用 `before_copy()`。`fork/dev test openmp` 中的 `cpu-step-contract` 在随机的 GA（1–4）、覆盖缺口、比缓冲短或从中间开始的拷贝、共用的 tied 缓冲和没有设备拷贝的缓冲上重放这个协议，与 memset 路径逐字节比较。

开关 `SUROGATE_FORK_HOST_GRAD_MEMSET=1`（`host_grad_memset_enabled()`）恢复上游的 memset，用于在同一个构建上做 A/B，也是怀疑 T13 时的退路。`allocate_streaming_buffers` 以 `upstream_memset` 构建 `HostGradOverwrites`：`add()` 只按 `mCpuGrads` 的遍历顺序记下每一项的 `Data` 与 `bytes()`（不合并共用的缓冲，也不检查重叠，与上游一样不会因此抛异常）；`begin_step()` 仍在 `start_micro_step(0)` 中、`zero_all` 之后，即上游循环原来的位置，逐项 memset，与上游的循环相同；`before_copy()` 与 `zero_rest()` 不清零任何字节。上游文件中只有构建记录器的那一行多了这个参数，调用点不变。`cpu-step-contract` 在开关打开时同样重放上面的协议，与 memset 路径逐字节比较，并确认记录器没有清零任何字节；它还检查只有恰好为 `1` 的值生效、进程中只读取一次（读过之后再改环境变量不起作用）。源码 pin 检查 grad store 构建记录器时传入开关、登记的是 `mCpuGrads` 的每一项，以及头文件中开关打开时的提前返回。

### 主机梯度加法（T14）

GA>1 时，从 micro-step 1 起，每层梯度先 D2H 到所有层共用的暂存缓冲，再由 `cudaLaunchHostFunc` 排队的主机函数 `accumulate_staged_layer` 加到主机梯度上。上游是单线程的标量循环，在执行器传入的 copy stream（`side_stream`）上占住这条 stream 直到返回；同一条 stream 还承载 `gather_block` 的权重预取和残差的取回。GPU 梯度槽只有 2 个，所以反向大约每层要等一次主机加法加一次 H2D。

- `SUROGATE_FORK_HOST_GRAD_ACCUM=1`：主机函数改为调用 `fork/native/src/cpu_step_kernels.cpp` 的 `host_grad_add_bf16`/`host_grad_add_f32`：表达式与上游相同，BF16 舍入改为不含分支的位运算（就近舍入到偶数，NaN 一律为 `0x7fff`，与 `cuda_bf16.hpp` 的主机实现相同），循环向量化（`target_clones`：x86-64-v4、AVX2、基线），每个张量一个 `OmpTeam` 并行区（少于 65536 个元素时串行）。
- 线程数：主机函数在 CUDA 的回调线程上运行，与 rank 线程是两个调用线程。按上节的规则，它们在共享窗口内互相计入，各自只得到一半 CPU，而它们的并行区从不同时运行（rank 线程在 `wait_all_offloads` 等完所有主机函数之后才执行优化器）。`omp_team.h` 因此增加了 serial group：开关打开时，`start_micro_step` 用 `set_omp_serial_group(this)` 把 rank 线程放进以 grad store 地址为键的组，每个 `HostAccumTask` 带着同一个键，主机函数用 `OmpTeam(n, OmpHostFunction{key})`。同组的调用线程互不计入；组外的调用线程（例如另一个 rank）把整个组算作一个。但主机函数运行时 rank 线程并不空闲，只是不在并行区里：它在排队反向的 kernel，等 GPU 时 CUDA 默认的调度方式（`cudaDeviceScheduleAuto`；`csrc/src` 中训练部分没有调用 `cudaSetDeviceFlags`）在进程的 CUDA 上下文数不超过 CPU 数时自旋。所以分组的主机函数给 rank 线程留一个 CPU：team 是组分到的 CPU 数减 1，至少为 1（rank 线程自己的并行区不减）。team 线程继承回调线程的 CPU 掩码，team 大小按回调线程自己的掩码计算；回调线程的掩码由 CUDA 驱动决定，没有验证。
- `SUROGATE_FORK_GRAD_D2H_STREAM=1`：`create_streaming_events` 另建一条 stream（与 `side_stream` 一样用 `cudaStreamCreate`），`offload_layer_grads` 把块梯度的 D2H、`d2h_done`、主机函数和 `accum_done` 都排在这条 stream 上，不再排在调用方传入的 copy stream 上，权重预取和残差取回不再排在主机函数之后。顺序仍由事件保证（`compute_done`、`reduce_done`、`d2h_done`，以及 `wait_all_offloads` 等待的事件）；一步中所有拷贝与加法仍在同一条 stream 上，`start_micro_step` 每个 micro-step 清空待等事件列表依赖这一点。只换 stream 不够：`prepare_layer_grads(L)` 等第 L+2 层的 `d2h_done`，它排在第 L+3 层的主机函数之后，所以两个开关应一起打开。这条 stream 与槽的事件一样不会销毁（`DslGradStore` 没有析构函数）。
- 没有做：把前向的残差写回（`compiled_ops.cpp`）也移到这条 stream（先要确认 5090 的 `asyncEngineCount`）；K 个暂存槽加专用累加线程（python-rl R2 的第二步）；GPU 上逐层的梯度范数（只在 GA=1 时成立）。主机加法每个元素至少 6 字节的内存流量（读两个 BF16、写一个），GA>1 时这一项不会消失；能用 GA=1 和更大 micro-batch 的配置（train-native #2）完全不走这条路径。

### CPU AdamW（T15）

`cpu_adamw.cpp` 的三个逐元素函数（`step_cpu_streaming` 对每个参数调用其中一个；Dispatch-PP 的异步优化器调试接口 `AsyncStaleAdamW` 在它的工作线程上也调用 `cpu_adamw_step`，开关同样作用于它，结果与上游逐位相同）都不向量化：`std::sqrt` 保留 errno；BF16 master 的循环中主机 `__float2bfloat16` 的舍入分支依赖被丢掉的低 16 位，更新后的权重让它频繁预测失败，本机单核上这个循环比 FP32 master 的慢约 4 倍（见下文）。`examples/training/cpu-offload.yaml` 没有设 `master_dtype`，用的正是 BF16 master。`SUROGATE_FORK_CPU_ADAMW_SIMD=1` 时，每个函数照旧算出 `bc1`、`bc2`、`wd_factor`，再调用 `cpu_step_kernels.cpp` 中对应的 `adamw_step_*`：同样的表达式与运算顺序，向量化，在调用线程的 `OmpTeam` team 上执行。源码 pin 比较 fork 循环与上游循环的表达式，上游改动 AdamW 的算术时 pin 失败，而不会悄悄分叉。用 8-bit CPU 状态替换这条路径（python-rl R19、train-native #9）是另一项工作，那时这条路径作为 FP32 状态的后备保留。

### 数值

- 每个元素由一个线程按上游的表达式计算，team 大小和分块不影响结果。`cpu_step_kernels.cpp` 单独使用 `-fno-math-errno`（让 `std::sqrt` 向量化；IEEE 的 sqrt 在各种宽度下都正确舍入）和 `-ffp-contract=off`（`fork/native/cmake/cpu_step_kernels.cmake`）。上游的 x86-64 构建按 x86-64 基线 ISA 编译，没有 FMA；不加后者时 GCC 13 在 x86-64-v4 克隆中融合 57 处乘加，`cpu-step-contract` 的 AdamW 检查在本机全部失败。
- 上面的论证只在构建的基线 ISA 没有 FMA 时成立。aarch64（上游的 DGX Spark wheel）的基线 ISA 总有 FMA；x86-64 的 CXXFLAGS 选了 FMA（`-mfma`、`-march=x86-64-v3` 及以上、`-march=native`）时也有。这时 `surogate-common` 按编译器默认的收缩规则编译 `cpu_adamw.cpp`（GCC 是 `-ffp-contract=fast`，Clang 是 `on`），上游的循环融合乘加，fork 的循环不融合，结果不同：本机以 `-march=x86-64-v3` 模拟，2^20 个元素中 p 有 559 个、m 有 267946 个、v 有 239611 个不同。所以目标 ISA 有 FMA 时（`__FP_FAST_FMAF`、`__FMA__`、`__FMA4__` 或 `__ARM_FEATURE_FMA`，与 `-ffp-contract` 无关，两个文件看到的相同），`cpu_adamw_simd_supported()` 返回 false，`SUROGATE_FORK_CPU_ADAMW_SIMD=1` 被忽略，并在 stderr 上提示一次。`cpu-step-contract` 的参考循环与生产中的 `cpu_adamw.cpp` 一样按 `-O3`、默认收缩编译，在有 FMA 的基线上与上游一样融合：本机以 `-march=x86-64-v3` 构建时，强制打开开关（`-DSUROGATE_FORK_UPSTREAM_FMA=0`）后 AdamW 检查失败；不强制时它确认开关被拒绝，并跳过 AdamW 的逐位比较。之前按 `-O0` 编译的参考循环看不到这种融合，在同样的构建上照样通过。没有在 aarch64 上构建过（这里没有交叉工具链）。主机梯度加法不做乘法，在所有 ISA 上都逐位相同。
- BF16 结果与上游逐位相同：主机梯度加法在全部 2^32 个 BF16 操作数对上与上游的循环比较过（`step.sh`，带克隆的构建以及基线、AVX2、x86-64-v4 各一份不带克隆的构建）。FP32 结果除 NaN 的 payload 外逐位相同：两个 NaN 参与一次运算时返回哪一个没有规定（IEEE 754 不规定，GCC 也会交换 `+` 和 `*` 的操作数），向量化的循环可能保留另一个 NaN 的 payload。BF16 输出把所有 NaN 映射为 `0x7fff`，不受影响。
- 浮点环境（例如 FTZ/DAZ）由各线程从创建它的线程继承，与上游的 OpenMP 区域相同。

### 测量

主机：与上节相同的 4 vCPU KVM 虚拟机（Intel Xeon，family 6 model 207，2.1 GHz，1 个 socket，无 SMT，L3 260 MB，16 GB 内存，有 AVX-512，运行时选中 x86-64-v4 克隆），没有 GPU。机器与其他会话共用：每行只在其余进程平均占用不超过 0.25 个 CPU 时计时，否则重测。作为参照（一次单独的测量，不在 `step.sh` 中），本机单线程 memset 约 8.5 GB/s，4 线程对 1 GiB 数组做 64 位整数加法（读两个数组、写一个）约 56 GB/s。代码：`step.sh` 从构建目录的 `compile_commands.json` 取出 `cpu_adamw.cpp` 与 `cpu_step_kernels.cpp` 的编译命令（GCC 13.3，`-O3 -fopenmp`，后者另加上述两个选项），链接进 `stepbench.cpp`；“上游”是 `cpu_adamw.cpp` 中开关关闭时的循环，以及 `stepbench.cpp` 中逐字复制的 `accumulate_staged_layer` 的 BF16 循环（源码 pin 检查两者一致）。负载：小模型与 `run.sh` 的 Llama 形状相同（L=8、h=896、im=4864、V=32000，1.78 亿个参数，其中块梯度 1.21 亿个元素）；8B 层是两个 Qwen3-8B 块（h=4096、im=12288，k/v 为 h×h/4，每层 1.93 亿个元素）。PIN 是 rank 线程（以及模拟回调线程的线程）掩码中的 CPU 数，即 team 的上限。每格是 3 轮的中位数，括号中是每个元素的耗时；所有行中 T14、T15 的结果与上游逐位相同（FNV 哈希一致）。

步开始的清零（T13）：

| 负载 | 主机梯度 | 上游 memset | T13 |
|---|---:|---:|---:|
| 小模型 | 356 MB | 43.0 ms（8.3 GB/s） | 2.7 µs |
| 8B 层 | 772 MB | 84.7 ms（9.1 GB/s） | 1.1 µs |

T13 在两种负载上都清零 0 字节（micro-step 0 的拷贝覆盖了所有缓冲），只剩登记的开销（几微秒）。按本机的速度，Qwen3-8B 的 16.4 GB 要约 1.9 s；在桌面 CPU 上约 0.55–0.8 s。

micro-step 1 起的主机梯度加法，每层耗时（T14，`SUROGATE_FORK_HOST_GRAD_ACCUM=1`；上游的循环是单线程的，不随 PIN 变化）：

| 负载 | PIN | 上游 | T14 | 加速 | T14 的内存流量 |
|---|---:|---:|---:|---:|---:|
| 小模型 | 1 | 18.1 ms（1.20 ns） | 7.6 ms（0.50 ns） | 2.4× | 11.9 GB/s |
| 小模型 | 2 | 18.9 ms（1.26 ns） | 4.2 ms（0.28 ns） | 4.6× | 21.8 GB/s |
| 小模型 | 4 | 19.1 ms（1.26 ns） | 2.7 ms（0.18 ns） | 7.1× | 33.8 GB/s |
| 8B 层 | 1 | 250.1 ms（1.30 ns） | 95.5 ms（0.49 ns） | 2.6× | 12.1 GB/s |
| 8B 层 | 2 | 252.2 ms（1.31 ns） | 53.7 ms（0.28 ns） | 4.7× | 21.6 GB/s |
| 8B 层 | 4 | 242.2 ms（1.25 ns） | 29.1 ms（0.15 ns） | 8.3× | 39.8 GB/s |

CPU AdamW 一整步（T15，`SUROGATE_FORK_CPU_ADAMW_SIMD=1`），小模型的全部 1.78 亿个参数，FP32 矩：

| master | PIN | 上游 | T15 | 加速 | T15 的内存流量 |
|---|---:|---:|---:|---:|---:|
| BF16 | 1 | 3512 ms（19.73 ns） | 228 ms（1.28 ns） | 15.4× | 17.2 GB/s |
| BF16 | 2 | 1806 ms（10.14 ns） | 115 ms（0.65 ns） | 15.7× | 34.1 GB/s |
| BF16 | 4 | 972 ms（5.46 ns） | 64 ms（0.36 ns） | 15.1× | 61.0 GB/s |
| FP32 | 1 | 851 ms（4.78 ns） | 242 ms（1.36 ns） | 3.5× | 19.1 GB/s |
| FP32 | 2 | 450 ms（2.53 ns） | 129 ms（0.72 ns） | 3.5× | 35.9 GB/s |
| FP32 | 4 | 243 ms（1.37 ns） | 75 ms（0.42 ns） | 3.2× | 61.5 GB/s |

内存流量按每个元素的字节数计：加法 6 B（读两个 BF16、写一个），AdamW 的 BF16 master 22 B、FP32 master 26 B（读写 master、m、v，读 BF16 梯度）；FP32 一行的 GB/s 按 26 B 从测得的时间重新算过（测量时 `stepbench` 按 28 B 打印）。

线程数与 serial group（`stepbench group`，PIN=0，即进程的全部 4 个 CPU）：一个常驻线程模拟 CUDA 回调线程，每步先做 3 个 micro-step 的主机加法；这期间 rank 线程或者阻塞等待，或者自旋（模拟反向期间的 rank 线程：它在排队 kernel，等 GPU 时按 CUDA 默认的调度方式自旋）；然后 rank 线程对全部参数运行一次 AdamW（BF16 master，T15 的 `adamw_step_bf16_param`，每 2^24 个元素一个并行区）。两者都按 `OmpTeam` 确定线程数。“之前”是这一项修正之前的规则（`ce939c53`：分组的主机函数得到整个份额），用同一个 `stepbench.cpp` 与那一版的 `omp_team.h`、`cpu_step_kernels.cpp` 构建；“现在”给 rank 线程留一个 CPU。这里的 8B 层是一个 Qwen3-8B 块（`llama:1:4096:12288:0`，1.93 亿个元素），不是上面两张表的两个块。每格是 3 轮的中位数；AdamW 一列取自“现在”的构建，两种构建的 rank 线程 team 相同。

| 负载 | serial group | rank 线程 | 回调线程的 team（之前 → 现在） | 3 个 micro-step 的加法：之前 | 现在 | rank 线程的 team | AdamW |
|---|---|---|---:|---:|---:|---:|---:|
| 小模型 | 无 | 阻塞 | 2 → 2 | 94.5 ms | 95.7 ms | 2 | 115.8 ms |
| 小模型 | 无 | 自旋 | 2 → 2 | 99.1 ms | 98.3 ms | 2 | 113.9 ms |
| 小模型 | 有 | 阻塞 | 4 → 3 | 67.0 ms | 72.0 ms | 4 | 64.2 ms |
| 小模型 | 有 | 自旋 | 4 → 3 | 104.3 ms | 78.6 ms | 4 | 63.0 ms |
| 8B 层 | 无 | 阻塞 | 2 → 2 | 150.9 ms | 154.9 ms | 2 | 123.7 ms |
| 8B 层 | 无 | 自旋 | 2 → 2 | 153.3 ms | 152.1 ms | 2 | 125.8 ms |
| 8B 层 | 有 | 阻塞 | 4 → 3 | 83.8 ms | 112.0 ms | 4 | 72.1 ms |
| 8B 层 | 有 | 自旋 | 4 → 3 | 143.8 ms | 117.5 ms | 4 | 75.7 ms |

没有 serial group 时，按上节的共享规则，两个并行区从不同时运行的调用线程互相计入，各自只得到 2 个线程；有了它，rank 线程的 AdamW 得到 4 个。rank 线程自旋时，主机函数用整个份额（4 个线程）反而比留一个 CPU（3 个）慢 1.2–1.3 倍，8B 层上与不分组的 2 个线程差不多（144 对 153 ms）：team 按 static 分块，与 rank 线程共用一个 CPU 的那个线程拖住整个并行区。rank 线程阻塞时，留出的 CPU 闲着，加法慢 1.07–1.34 倍（8B 层 84 对 112 ms）。反向期间 rank 线程在排队 kernel，等 GPU 时按 `cudaDeviceScheduleAuto` 自旋，所以按自旋的情形取掩码减 1。CPU 更多的主机上，留一个 CPU 的代价约为掩码大小分之一（16 个 CPU 时约 6%）。5090 主机上主机函数运行期间 rank 线程是否一直占着 CPU，没有验证（下文第 2 项检查）。

逐位检查（`step.sh` 的最后一段）：带克隆的构建以及基线（`-march=x86-64`）、AVX2（`-mavx2`）、x86-64-v4（`-march=x86-64-v4`）三份不带克隆的构建（只有 `cpu_step_kernels.cpp` 按该 ISA 编译，`cpu_adamw.cpp` 仍是基线构建，所以这三份定义 `SUROGATE_FORK_UPSTREAM_FMA=0`，不按自身 ISA 的 FMA 拒绝开关），全部 4294967296 个 BF16 操作数对的加法结果都与上游的循环相同；AdamW 在小模型上开与不开 `SUROGATE_FORK_CPU_ADAMW_SIMD` 的哈希在四份构建中都相同。

解读与限制：

- 上游的两个循环受计算限制：加法单线程约 1.2 ns/元素，不随 PIN 变化（各格之间的差异是这台共用虚拟机的波动）；BF16 master 的 AdamW 单线程约 20 ns/元素，是 FP32 master 的约 4 倍，原因是舍入分支的预测失败。T15 在 4 个线程时达到约 61–66 GB/s，不低于上面的 4 线程流式参照（56 GB/s），即已受内存带宽限制；T14 的加法在 4 个线程时约 34–40 GB/s。桌面主机的核更快、内存带宽更高（双通道 DDR5 约 60–75 GB/s），上游循环在那里会快一些，但加法仍是单线程，BF16 master 的 AdamW 仍受分支预测失败拖累。
- 换算到 Qwen3-8B（每层 1.93 亿个元素，GA=4）：本机上游的主机加法每层约 240–250 ms，T14 用 4 个线程约 29 ms；在 16 核、约 60 GB/s 的桌面主机上，6 B/元素的下限约 19 ms，低于每层约 26 ms 的反向，但只有在加法不再挡住权重预取（`SUROGATE_FORK_GRAD_D2H_STREAM=1`）时才能藏在反向之下。这些换算没有在 GPU 主机上测过。
- AdamW 的换算：按上表 4 个线程的每元素耗时，BF16 master 的 8.19B 个参数约 3.0 s（上游约 45 s；本机内存放不下 8B 的状态，这只是换算）；桌面主机上 T15 受内存带宽限制（22 B/参数，180 GB，60–70 GB/s 时约 2.6–3 s）。

### 梯度范数的块交错（T39）

T5 的 `ordered_block_sum` 把每个 16384 个元素的块按下标顺序加进一个 double，块和再按块的顺序相加（见[数值](#数值)）。一个块内每个元素的加法都要等前一次加法的结果，每个 team 线程因此每个元素等一次 double 加法的延迟（约 4 个周期），与内存带宽无关。路线图把 8B 上的这一遍估计为 0.25–0.5 s（train-native #7，估计）。

`SUROGATE_FORK_CPU_NORM_ILP=1` 时（`fork/native/include/surogate_fork/omp_team.h`，默认关闭），每个 team 线程同时计算至多 8 个相邻整块的和，每块一个累加器，交错执行它们的加法。每块仍按下标顺序加进自己的 double，块和仍按块的顺序相加，所以结果与不设开关时逐位相同；变的只是同时在途的依赖链数。lane 数取块数除以线程数，限制在 1–8 之间，使 lane 组不少于线程数；最后一个不完整的块和未凑满一组的整块逐块计算。`training-openmp-team`（`fork/dev test openmp`）在 1–4 个线程、lane 数 1–8 的每一种上检查开与不开的结果都等于串行的块顺序。没有改上游文件：`cpu_adamw.cpp` 的 `cpu_gradient_norm_squared` 经 T5 的调用用到它。

默认关闭的原因：结果相同，但在本机上多线程时更慢（下文的成对测量）。lane 组比块粗，静态划分下一个 team 线程分到的整组更大，块数只比线程数多几块的张量上可能有线程分到的块更多，一个被抢占的线程拖住整个 team 的时间也更长。

本机测量（4 vCPU KVM 虚拟机，Intel Xeon 2.1 GHz，有 AVX-512，与其他会话共用；测量期间 1 分钟负载在 8 到 90 之间变化，没有挑选空闲时段，所以只报告 3 轮的范围），`adam8bench norm`，小模型形状（L=8、h=896、im=4864、V=32000，1.78 亿个 BF16 梯度元素，下同）：

| PIN | 不设开关 | `SUROGATE_FORK_CPU_NORM_ILP=1` |
|---:|---:|---:|
| 1 | 302–381 ms（1.70–2.14 ns/元素） | 161–315 ms（0.91–1.77 ns/元素） |
| 2 | 944–1247 ms | 720–1528 ms |
| 4 | 485–3098 ms | 1314–4865 ms |

各行的范数位模式都相同（`4207e99609f0c709`）。上表三轮的范围在各 PIN 下都重叠，所以又做了成对测量：同一个 `adam8bench`，每轮按 PIN=1、2、4 依次先不设、再设开关运行 `adam8bench norm llama:8:896:4864:32000 <PIN> 5`，共 5 轮（同一主机，测量期间 1 分钟负载从 171 降到 11）：

| PIN | 不设开关 | `SUROGATE_FORK_CPU_NORM_ILP=1` | 开关更快的轮数 |
|---:|---:|---:|---:|
| 1 | 297–523 ms | 207–349 ms | 5 / 5 |
| 2 | 153–631 ms | 123–1128 ms | 3 / 5 |
| 4 | 509–2040 ms | 1256–3128 ms | 0 / 5 |

`adam8.sh` 的三轮中 PIN=4 的一行也是开关打开时更慢。结论（只对这台繁忙的 4 vCPU 虚拟机）：单线程时开关在每一对中都更快；2 个线程时结果不一致；4 个线程时每一对都更慢。所以开关保持关闭；5090 主机上的检查（[下文](#尚未在-gpu-上验证的部分)第 5 项）要求在主机实际的线程数下没有一个 PIN 更慢才考虑默认打开。复现：`fork/native/bench/cpu-optimizer/adam8.sh BUILD_DIR`（见 [8-bit 状态一节的复现](#t38-的复现)），成对测量是把它构建的 `adam8bench` 按上面的顺序交替运行。

### 尚未在 GPU 上验证的部分

没有 GPU：GPU 上的行为由代码阅读确定；`dsl_grad_store.cpp`、`graph_executor.cpp`、`py_train.cpp`、`adamw_8bit_optimizer.cpp`、`cpu_adamw.cpp` 与 `cpu_step_kernels.cpp` 只按 sm_120a 构建的编译命令编译检查过。在 RTX 5090 主机上依次检查下列各项，配置都是 `examples/training/cpu-offload.yaml` 改为 `model: Qwen/Qwen3-8B`、`max_steps: 20`（下称 C8），用 `surogate sft C8` 运行：

1. T13：在同一个构建（当前 HEAD）上运行 C8，一次设 `SUROGATE_FORK_HOST_GRAD_MEMSET=1`（上游的 memset），一次不设（T13）；两次只有 T13 不同。先设开关连跑两次，确认这个配置本身可复现。每步记录的 loss 与梯度范数应逐位相同；不设开关的一次 `step_seconds` 应更短，至多短 memset 的时间（16.4 GB 除以主机单核的 memset 带宽），实际减少量取决于已排队的前向遮住了多少。不要比较 T13 的提交与它的父提交：本分支落地时把各 topic 依次放到一条线上，796fdfa0 的父提交是 1bba063b，而 488e5f00 与 796fdfa0 之间还有 T17–T29 等提交，比较这两个提交分不出 T13；796fdfa0 与 1bba063b 只差 T13 的第一版，没有 e2f56d21 的 `before_copy()`。
2. T14 的加法：C8 分别不设与设置 `SUROGATE_FORK_HOST_GRAD_ACCUM=1`。两者每步的梯度范数与 loss 应逐位相同（主机梯度逐位相同）。训练时先用 `grep -H Cpus_allowed_list /proc/<pid>/task/*/status` 记下 rank 线程、回调线程和 team 线程的掩码（主机函数的 team 应是回调线程掩码中的 CPU 数减 1，`OMP_NUM_THREADS` 更小时取它）。再用 `nsys profile -t cuda,osrt -s cpu -o t14 surogate sft C8` 比较 micro-step 1–3 与 micro-step 0 的每层反向耗时（目标：不超过 1.3 倍）和回调线程上主机函数的时长，并看主机函数运行期间 rank 线程是否占着一个 CPU（CPU 采样，或训练时 `top -H -p <pid>`）。然后按 team 大小比较 micro-step 1–3 的每层反向耗时：默认（掩码减 1）、`OMP_NUM_THREADS` 设为掩码的一半，以及本项修正之前的 `ce939c53`（54954e9b 的父提交，主机函数得到整个掩码）。这一项没有开关，所以要换构建；但 `ce939c53` 与 HEAD 之间有 174 个提交，C8 走到的原生代码也变了（默认打开的 T92、T107、T108，以及 T38、T121–T123 等的代码）。HEAD 一侧设 `SUROGATE_FORK_CPU_NONBLOCK_REUSE=0`、`SUROGATE_FORK_LMHEAD_GRAD=recompute`、`SUROGATE_FORK_LMHEAD_SKIP_NOOP=0`，关掉其中默认打开的三个；剩下的差别仍不止这条规则，读这一组数字时要记住。默认应不慢于另外两种；如果整个掩码更快（rank 线程这时并不占 CPU），把三组数字记在 ledger T14 的 `conflict_history` 中，再决定是否去掉这一个 CPU 的预留。
3. T14 的 stream：再加 `SUROGATE_FORK_GRAD_D2H_STREAM=1`。nsys 中块梯度的 D2H 应出现在一条与权重预取的 H2D 不同的 stream 上，权重预取不再排在主机函数之后；梯度范数与 loss 与第 2 项逐位相同。先用 `deviceQuery` 记下 `asyncEngineCount`（为 2 时 D2H 与 H2D 可以同时进行）。有两张卡时加 `world_size: 2` 再跑一次，检查 NCCL 归约（`reduce_done`）之后的 D2H。
4. T15：C8 改为 `max_steps: 5`、`save_steps: 5`，分别不设与设置 `SUROGATE_FORK_CPU_ADAMW_SIMD=1`。5090 主机是 x86-64：用 fork 的 x86-64 wheel，或不在 CXXFLAGS 中选 FMA 的本地构建；第二次的日志中不应出现 `SUROGATE_FORK_CPU_ADAMW_SIMD=1 is ignored`。两次的 loss 应逐位相同，checkpoint 中权重分片的 sha256 应相同；nsys 中最后一个反向 kernel 到下一步第一个前向 kernel 之间的空隙（CPU 优化器步）应缩短。
5. T39：C8 分别不设与设置 `SUROGATE_FORK_CPU_NORM_ILP=1`。每步的梯度范数与 loss 应逐位相同（范数的求和顺序不变）。用 `nsys profile -s cpu` 的 CPU 采样比较 `cpu_gradient_norm_squared` 的时长；再在这台主机上运行 `fork/native/bench/cpu-optimizer/adam8.sh csrc/build`，`PINS` 包含 rank 线程掩码中的 CPU 数，并按上文的成对方式交替运行 `adam8bench norm`。只有在每个 PIN 下开关都不更慢、C8 中范数的时长缩短时，才考虑默认打开；本机 4 个线程时它每次都更慢，那样的结果就保持关闭。
6. `fork/dev test gpu` 照常通过（fork 的 C++ 用例不经过这些路径）。

第 2–5 项的逐位比较同样以第 1 项确认的可复现性为前提：同一提交连跑两次结果就不同时，改为比较各步梯度范数的相对差（主机梯度相同，差异只来自 GPU 的不确定性）。结果记在 ledger 中 T13–T15 与 T39 各自的 `conflict_history` 末尾。

### 复现

`step.sh` 与 `run.sh` 一样读取构建目录中的 `compile_commands.json`：先运行 `make configure`，再运行 `cmake -S csrc -B csrc/build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON`，然后 `fork/native/bench/cpu-optimizer/step.sh csrc/build`。它用 `cpu_adamw.cpp` 与 `cpu_step_kernels.cpp` 各自的编译命令编译这两个文件，链接进 `stepbench.cpp`，按 `ROUNDS` 轮运行上表各行，最后按 ISA 做逐位检查（`ISA=0` 跳过）。`SMALL`、`LARGE` 替换两种形状。各行在机器上其他进程活跃时会偏慢；上表各行的计时都满足上文的空闲条件。

## RTX 5090 32 GB：稠密与 MoE 微调

单张 RTX 5090 应使用 SM120 kernel 和现有的 CUDA 13 工具链。SM100 kernel 或只支持 NVLink 的通信后端并不自动适用于这张卡。

规划 4–7B 稠密或约 10B MoE 训练时，把容量与计算分开考虑：

- BF16 冻结 base 权重每个参数约 2 字节，这还不包括 adapter、激活、量化/转置缓存和工作区。LoRA 和 QLoRA 可以让优化器状态只与 adapter 成正比，而不是与整个 base 成正比。
- BF16 可训练权重和梯度加上两份 FP32 Adam 矩，每个参数已约 12 字节。FP32 master/梯度和单独的工作副本还会增加开销。即使是 BF16 权重/梯度加两份 8-bit 矩缓冲，在计入 scale 元数据和激活之前，每个参数也约需 6 字节：7B 参数约 42 GB，超出这张 GPU 的容量。
- MoE 的激活参数决定了大部分计算量，但所有可训练 expert 的权重和优化器状态仍需存储。按总参数量而不只是激活参数量来规划 offload。

训练 adapter 时，base 权重放得下就先让它常驻显存；在相同的有效 batch 和质量目标下比较 BF16 与受支持的 FP8/NVFP4 recipe，并在激活预算内提高 micro-batch/token 占用率。把缓存的打包/转置权重明确计入预算；如果某个缓存迫使额外的 offload，省下的量化 kernel 并不是免费的。

全参微调放不下时，使用现有的 CPU 训练/offload 路径，并在 GPU 计算之外同时测量 CPU 优化器耗时、主机内存需求和 PCIe 流量。可以从 [CPU offload](../../examples/training/cpu-offload.yaml) 和[全参微调示例](../../examples/training/full-finetune.yaml)入手；这些示例是配置参考，不是经过验证的 5090 性能预设。梯度累积能摊薄优化器发布/更新的开销，但不能消除每个 micro-batch 的权重传输或 checkpoint 重计算。如果只 offload 状态/激活就足够，就不要把权重移出设备。

检查配置最终解析出的行为：`cpu_training: true` 会启用 master 权重流式传输，对全参微调还会启用梯度 offload 并在 CPU 上执行优化器。`use_zero_copy` 为 false 时，单独设置 `offload_optimizer: true` 并不会把状态移出设备。不要因为各个 offload 开关分别能节省不同的缓冲区，就假定它们组合起来是经过验证的配置。

[NVIDIA TensorRT-LLM 硬件表](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/quantization.md)区分了 SM120 与 SM100/103，并列出 SM120 上对 NVFP4、MXFP4、per-tensor FP8 和 FP8 KV 的推理支持。推理支持并不代表训练反向支持或数值等价：请验证实际使用的 Surogate recipe。关于训练专用的低精度设计，NVIDIA 的 [Transformer Engine primer](https://github.com/NVIDIA/TransformerEngine/blob/main/docs/examples/fp8_primer.ipynb) 和 [NVFP4 预训练论文](https://arxiv.org/abs/2509.25149v1)讨论了随机舍入、双向权重缩放和离群值处理。这些数值选择属于训练 recipe 的一部分，不能当作透明的推理替换。SM120 支持需要单独核实：某个库提供 MXFP8 recipe，并不意味着它在 RTX 5090 上实现了完整的训练布局。

## 研究来源与兼容性

以下实现为优化方向提供参考。它们不是新的必需依赖，也不是可互换的后端：

| 来源 | 与训练相关的机制 | 约束 |
| --- | --- | --- |
| [NVIDIA TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) / [TensorRT](https://github.com/NVIDIA/TensorRT) | 融合下游算子，按实际形状选择 tactic，复用有效的布局和有界工作区，降低主机端启动开销。 | 这些是推理框架。训练必须保留保存的激活、权重版本和反向语义；本运行时不把它们用作训练后端。 |
| [DeepInfer, V4.1 source](https://github.com/deepseek-ai/DeepInfer/tree/9bd9cf243fc53ef9afbf8f04d391d989117d6ab9) | 异步调度与按负载执行；rollout 效率对 GRPO 很重要。 | 其推理和投机解码收益并不衡量主模型的训练更新。 |
| [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM/tree/5081f8513af57e61696de4f4f04b0e707ffb503e) | 分组的前向和权重梯度 GEMM；除 GEMM 时间外，还要计入布局/scale 准备。 | 该版本面向 SM90/SM100，不能直接用作 SM120 后端。 |
| [DeepEP](https://github.com/deepseek-ai/DeepEP/tree/f6aa38fe06cd4a0489e7730365d4e0114970a2f3) | 复用 routing handle，减少主机端计数同步，让 expert 数据移动与计算重叠。 | 该版本需要 CUDA 13.1+、NCCL 2.32.3+ 和 NVLink；跨节点执行还需要合适的 RDMA 网络。 |
| [DualPipe](https://github.com/deepseek-ai/DualPipe/tree/030ce4325f4ebeb437da4ebc6d00a70469dd58ae) | 以显式依赖调度 forward、dgrad、wgrad 和通信，使其相互重叠。 | 需要兼容的多 stage 调度以及额外的权重/激活容量。给流水线调度改名并不会产生重叠。 |

运行时已经有分组 MoE kernel、routing/重计算计划复用、控制流、graph capture 和预取。应扩大这些机制的覆盖范围，而不是假定它们不存在。未来的原生 GRPO dispatch-PP loss 路径在替换当前的 logprob/梯度路径之前，还必须保留打包位置重置和温度，并保证 token 归一化只应用一次。同样，要保留现有的 offload/capture 限制：当 `offload_master` 跨 stream 流式传输权重时，Surogate 会禁用 graph capture。NVIDIA 的 [TensorRT runtime contract](https://github.com/NVIDIA/TensorRT/blob/16ed0636df41e4a27d46f82d9028fc50fadc7200/include/NvInferRuntime.h) 也对权重流式传输和 capture 做了限制。增加辅助 stream 会占用激活/工作区容量，并不会消除生命周期依赖。

原生优化需要编译、数值测试、graph replay 检查，以及在目标 GPU 上的端到端测量。仅靠 CPU 测试无法确定 GPU 吞吐量，也无法判断离物理极限有多近。

在目标 GPU 主机上先运行 `fork/dev test native`（构建目录 `csrc/build`），再做模型基准。只想重跑与上述优化相关的用例时，按 Catch2 标签过滤：

```bash
csrc/build/integration-tests '[fp8][recipe]'
csrc/build/integration-tests '[lora][fused-dx]'
csrc/build/integration-tests '[wgrad-zero]'
csrc/build/dsl-run-state-tests '[dispatch-pp][host-copy]'
```

然后用同一个预热后的训练负载，对比启用与不启用 `SUROGATE_FUSE_LORA_DX=1` 的梯度/loss、峰值显存和优化器步耗时。kernel 测试通过本身并不能说明训练变快了。

## LoRA 融合输入梯度

稠密的共享输入 LoRA 反向有一条实验性的合并输入梯度路径：

```bash
SUROGATE_FUSE_LORA_DX=1 <training-command>
```

对两个或三个兼容的投影，每个 adapter 的 dA/dB 计算保持不变。运行时把它们缩放后的中间梯度和 A 矩阵打包到现有 scratch 中，然后用一次 GEMM 算出对 dX 的合并贡献，而不是反复读取并更新整个 dX 矩阵。这是用少量打包拷贝换取更少的 GEMM 启动和 dX 读-改-写；当 token 维度和输入特征维度相对 adapter rank 较大时，最有可能获益。

在目标硬件上完成数值和性能验证之前，该路径默认关闭。它要求兼容的 BF16 操作数、受支持的小 rank、互不重叠的输出切片与存储、足够的现有 scratch，并且没有启用输入 dropout。遇到不支持的布局或 dtype、缺少 dX，或处于转置 A 的调试模式时，会在启动融合计算之前回退到现有的逐切片实现。满足这些条件时，Q/K/V 输出宽度可以不相等。热路径上没有新增分配或 stream。

合并后的归约只对 dX 舍入一次，而不是在每次 BF16 切片更新后都舍入，因此不应期望 dX 按位一致。请以合适的误差界与 FP32 参考和非融合路径比较，检查 adapter 梯度和 loss，再测量完整的步耗时和 scratch 用量。如果打包开销或数值上的取舍超过收益，就保持该选项关闭。

## GRPO 周期计时

GRPO 在现有训练指标之外，还记录获取和发布的耗时。trainer 每隔 `logging_steps` 打印并写出这些指标：写出的指标与该步其他训练指标在同一条记录中；打印的是单独一行 `step=<n> cycle=<秒>s publish=<秒>s pack=<秒>s batch_wait=<秒>s receive=<秒>s`，位于该步常规日志行之前。日志行由 `surogate/_fork/grpo_cycle_timing.py` 生成。

| 指标 | 说明 |
| --- | --- |
| `train/publish_duration_ms` | 发布并清理上一次策略更新；初始步没有发布。 |
| `train/pack_duration_ms` | 等待 rollout 并打包下一个 batch。 |
| `train/batch_wait_duration_ms` | 等待打包好的 micro-batch 传输就绪。 |
| `train/batch_receive_duration_ms` | 接收并解码打包好的 micro-batch。 |
| `train/cycle_duration_ms` | 从开始发布策略到优化器更新完成，包括 batch 的获取和准备。 |

周期计时使用单调时钟，不包括步日志、checkpoint 和最后一次权重发布。它衡量的是一次 trainer 迭代，而不是整个运行的墙钟时间。空 batch 重试不会产生完整的周期指标。`train/duration_ms` 和 `train/tokens_per_second` 保持原有的训练步范围，因此获取延迟不会改变历史吞吐图表的含义。诊断输入饥饿或策略发布开销时，对比周期耗时与训练耗时。原生、诊断和 dispatch-PP 路径使用相同的计时边界。

## cpu_training 的 AdamW 状态 checkpoint

`cpu_training` 的全量训练（`lora: false`，`optimizer: adamw_8bit`）在主机上用 FP32 的一阶矩和二阶矩做 AdamW（`step_cpu_streaming`）。上游不把它们写进 checkpoint，恢复时矩从零开始，同时在 GPU 上分配一份不用的 8-bit 状态；现象、证据与 5090 上的检查见 [upstream-errata.md](upstream-errata.md#cpu_training-的全量训练不保存-cpu-adamw-的矩fork-已修复ledger-t21)。T21 修复这个缺陷，默认开启：checkpoint 带上矩，恢复时读回，不再分配设备状态。代码在 `fork/native/src/cpu_adamw_checkpoint.cpp`（布局、容器、加载检查）与 `fork/native/include/surogate_fork/pageable_host.h`（写入器的主机分支），上游文件中只有调用点。GPU 训练、LoRA 与新训练的 CPU 步都不变。`cpu_training` 配 `adamw` 或 `normuon` 的恢复变了：它们的 checkpoint 没有优化器状态，恢复时被拒绝，除非设 `SUROGATE_FORK_CPU_ADAMW_ALLOW_MISSING_STATE=1`，并且恢复时先分配主机上的矩（8 字节/参数），第一步换成配置的优化器时释放（见 errata 的“未修复”段）。

格式 v1（`adam.m.shard_<rank>_of_<n>.safetensors` 与 `adam.v.shard_...`）：

| 张量 | dtype 与形状 | 内容 |
|---|---|---|
| `cpu_adamw.m.<参数名>` | FP32，形状同 master | 一阶矩 |
| `cpu_adamw.v.<参数名>` | FP32，形状同 master | 二阶矩 |
| `cpu_adamw.format` | INT32 `[1]`，值为 1 | 格式版本，两个文件各有一份 |

`<参数名>` 是 CPU 步更新的每个 master 在 `DslGradStore::param_names()` 中的名字，按这个顺序；两个名字共用的 master（tied 的 `lm_head` 就是 embedding 的 master，T10）只出现一次，用先出现的名字。第一次 CPU 步与恢复用同一个布局函数（`build_layout`），所以读回的矩落在 CPU 步读取的位置。偏差校正的步数不在 checkpoint 中：trainer 按恢复的步数传入 `step + 1`。

开关（环境变量，在保存或加载时读取）：

| 变量 | 默认 | 作用 |
|---|---|---|
| `SUROGATE_FORK_CPU_ADAMW_SAVE_STATE` | 保存 | 设为 `0` 时 checkpoint 不写矩（与上游相同，`adam.m`/`adam.v` 只有文件头），省下下面的磁盘开销；用这样的 checkpoint 恢复需要下一个开关 |
| `SUROGATE_FORK_CPU_ADAMW_ALLOW_MISSING_STATE` | 拒绝 | 设为非 `0` 的值时，从缺少矩的 checkpoint 恢复只打印警告（`[surogate fork T21] WARNING`），缺少的矩从零开始（与上游相同）；格式版本不同时仍然拒绝 |

开销：

- 磁盘：每个 checkpoint、每个本地 rank 8 字节/参数。Qwen3-8B（8.19B 参数）为 65.5 GB，默认 `save_total_limit: 5` 时共 328 GB，另加原有的权重 shard 与导出（约 32.8 GB/checkpoint）。磁盘不够时设 `SUROGATE_FORK_CPU_ADAMW_SAVE_STATE=0`。
- 保存与恢复的时间：多写、多读 65.5 GB（8B）。写入器对 pageable 内存直接 memcpy 进 mmap，没有上游写入器那份零初始化的中转缓冲；没有测过耗时。
- 主机内存：不变。CPU 步本来就持有这两份矩，恢复时只是在加载之前分配（同样大小，零初始化）。
- 显存：恢复时不再分配 2.125 字节/参数的 8-bit 状态（8B 约 17.4 GB，16.2 GiB）。

兼容规则：

1. 名字与 GPU 路径的 `adamw8bit.state1`/`scales1`/`state2`/`scales2`（BYTE 与 FP16）不相交。只有 `cpu_training` 的恢复检查文件：`cpu_training` 从 GPU 训练的 checkpoint 恢复时，文件里没有任何应有的名字，被拒绝，不会悄悄归零。反方向不检查：GPU 训练从 `cpu_training` 的 checkpoint 恢复时，读取器跳过 `cpu_adamw.*`，8-bit 状态从零开始，没有警告，与上游相同。
2. 每个 master 一个张量：参数集变化（换了模型，或可训练参数不同）表现为缺少名字（拒绝，报错写明缺少的名字）或形状不符；dtype 或形状不符由读取器报错（`allow_cast` 为 false）。
3. 上游与不带 T21 的 fork 写出的 `cpu_training` checkpoint 没有矩（没有张量，或者是此后每次保存写下的无用 8-bit 状态），`adamw` 与 `normuon` 的 checkpoint 也没有优化器状态。以 `cpu_training` 恢复它们被拒绝，除非设 `SUROGATE_FORK_CPU_ADAMW_ALLOW_MISSING_STATE=1`。
4. `cpu_adamw.format` 不是 1 时总是拒绝。
5. 数据并行的各 rank 持有相同的矩，每个本地 rank 写、读自己的一份（N 个本地 rank 占 N 倍磁盘），与权重 shard 相同；shard 数由 `checkpoint.json` 的 `world` 检查。只有第一个节点写文件。
6. 以后的格式用新的名字或新的版本号，并转换或拒绝 v1 文件。如果改用 `adamw8bit.*` 名字，必须与 `init_state` 的槽位布局一致（每个槽位按 32 对齐的 `state_offset`，int8 softsign 的 m，uint8 sqrt 的 v，每 32 个元素一个 FP16 scale），并保留同样的完整性检查：`require_complete` 只检查 T21 的容器。路线图 #9 的 8-bit CPU 状态（T38）用的是格式 v2 与新的名字，拒绝 v1 文件，见[下一节](#cpu_training-的-8-bit-cpu-adamw-状态t38)；第 4 条因此改为：`cpu_adamw.format` 与本次运行的格式（不设 `SUROGATE_FORK_CPU_ADAMW_8BIT` 时为 1，设为 `1` 时为 2）不同时总是拒绝。

## cpu_training 的 8-bit CPU AdamW 状态（T38）

ledger T38，开关 `SUROGATE_FORK_CPU_ADAMW_8BIT=1`，默认关闭（路线图 train-native #9、python-rl R19）。

`cpu_training` 的全参微调选了 `optimizer: adamw_8bit`，`step_cpu_streaming` 在主机上却仍用 FP32 的 m 与 v（`CPUAdamWState`，每个参数 8 字节，Qwen3-8B 的 8.19B 个参数共 65.5 GB）。开关打开时，T21 的 `CpuAdamWCheckpoint` 改为按 master 布置 GPU 路径 `flash_adamw_8bit` 的状态，FP32 的两个 vector 留空：

| 每个 master（n 个元素） | 类型 | 内容 |
|---|---|---|
| m 的编码 | int8 [n] | m 除以所在 32 元素组的 absmax(\|m\|) 之后的 softsign 编码，在 [-127, 127] |
| v 的编码 | uint8 [n] | sqrt(v) 除以组内 absmax(sqrt(v)) 之后的线性编码，在 [0, 255] |
| 两组 scale | FP16，每组一个 | 两个 absmax（至少 1e-12，再舍入到 FP16） |

组从每个 master 的第一个元素数起，与设备 kernel 相同。每个参数 2 + 4/32 = 2.125 字节。

### 内存与流量

- 主机内存（算术，不是测量）：8.19B 个参数时矩从 65.5 GB 降到 17.4 GB，少 48.1 GB（路线图的估计是约 49 GB）。主机上另有 BF16 master 与 BF16 梯度（各 2 字节/参数），这部分不变。
- 每步的内存流量（算术）：BF16 master、BF16 梯度时每个元素读写 master 4 字节、读梯度 2 字节、读写编码与 scale 4.25 字节，共 10.25 字节，FP32 矩时是 22 字节；FP32 master 时分别是 14.25 与 26 字节。
- checkpoint 的磁盘：每个 checkpoint、每个本地 rank 2.125 字节/参数（8B 约 17.4 GB，格式 v1 是 65.5 GB）。
- 显存：不变（状态只在主机上；恢复时同样不分配设备上的 8-bit 状态）。

本机测得的主机状态（`adam8bench`，小模型形状 1.78 亿个参数，状态分配并初始化前后的 VmRSS 之差，与负载无关，3 轮相同）：FP32 矩 1,424,088,064 字节，RSS 增加 1,390,764 kB；8-bit 状态 378,273,392 字节，RSS 增加 369,468 kB，少 73.4%。

### 一步的算术

逐元素与设备上的 `kFlashAdamW8bitKernel`（`csrc/src/runtime/optimizers/flash_adamw_8bit.cu`）相同：梯度乘以 `grad_scale`；梯度（缩放之前）不是有限数时，该元素的 g、m、v 都置 0；m、v 由解码值按 beta 更新；g 与 m 不全为 0 时 p -= lr·(m/bc1)/(sqrt(v/bc2)+eps)，再在 weight decay 大于 0 时乘以 1 − lr·wd；更新用未量化的新 m、v，之后用组内新的 absmax 重新编码。偏差校正 bc1、bc2 按 `cpu_adamw.cpp` 的方式计算（`std::pow` 的 float 版本）。

与设备 kernel 的差别：kernel 中除以本次调用或本组内不变的值（127、255、bc1、bc2、两个组 absmax）的地方，fork 的循环改为乘以预先算好的倒数，每个元素剩 3 次除法（解码的反 softsign、Adam 更新、编码的 softsign），kernel 是 9 次。这些商可能与 IEEE 除法差最后一位，编码在舍入边界上可能差 1。GPU 构建本身也不完全按主机的顺序：nvcc 融合乘加（`surogate-common` 没有 `--use_fast_math`，除法与平方根是 IEEE），kernel 用 `__powf` 算偏差校正。所以 CPU 与 GPU 的状态只在这些近似之内一致，从一边换到另一边不会逐位相同（也没有实现这种换用）。

与上游 FP32 矩的 CPU 循环的差别，除了量化之外：weight decay 在 Adam 项之后乘（上游在之前，两者差 lr²·wd·更新量）；g 与 m 都为 0 的元素不衰减；梯度不是有限数的元素清零自己的状态（上游的循环会让 m、v 与 master 变成 NaN）。

开关打开时 T15 的 `SUROGATE_FORK_CPU_ADAMW_SIMD` 对这条路径不起作用（8-bit 的循环本来就是向量化的）；GPU 训练、LoRA（`update_lora_adamw_8bit`）与 `AsyncStaleAdamW` 不经过它。

### 数值检查

- 逐位：`cpu-adamw8bit-contract`（`fork/dev test openmp`）把库中的循环（生产源码与它的编译选项，向量化的克隆，`OmpTeam` 的 team）与 `cpu_adamw8bit_check.cpp` 中按 `-O1 -ffp-contract=off` 编译的标量参照比较：FP32 master/FP32 梯度、FP32 master/BF16 梯度、BF16 master/BF16 梯度三种，n = 1、31、32、33、1000、65553、300000，1–4 个线程，梯度与 master 中有 NaN、无穷、±0、非规格化数和平方溢出的值，连续 4 步，编码、scale 与 master 全部逐位相同（FP32 master 的 NaN 只比较是否为 NaN）。同一程序检查 FP16 转换：全部 65536 个 FP16 值转 float 精确，float 转 FP16 在每个舍入决策点（相邻 FP16 值、它们的中点及两侧的 float，正负号）和 2^24 个分布在整个范围的位模式上与 `_Float16` 相同；第一步与 float64 的同一公式相比 master 在 2.3 个 float ulp 之内（ulp 按相减两项中较大的一项计），编码差 0。带克隆的库只运行本机 CPU 选中的克隆（有 AVX-512 时是 x86-64-v4），所以 x86-64 上另有 `cpu-adamw8bit-contract-baseline`、`-avx2`、`-x86-64-v4` 三项：同一程序链接按 `-march=x86-64`、`-march=x86-64 -mavx2`、`-march=x86-64-v4` 编译、不带克隆的库（与 `step.sh` 为 T15 分 ISA 构建的方式相同），CPU 没有该 ISA 时以 77 退出（跳过）。本机（有 AVX-512）三项都运行并通过。
- 与设备 kernel：`test_cpu_adamw8bit_device.py`（`fork/dev test patches`）把上游的 `kFlashAdamW8bitKernel` 截取出来编译成主机 C++（一个 block 是一个主机线程上的 256 个纤程，`__syncthreads` 是它们的 barrier，`-ffp-contract=off` 的 IEEE 运算），与 fork 的循环在同一状态与梯度上比较。本机的结果：

| 情形 | master 与 kernel 不同的元素 | 最大差（相对该元素的更新量，至少按 lr 计） | 编码差 1 的个数 | scale 差超过 1 个 FP16 ulp | 解码后的矩之差（相对最大值） |
|---|---:|---:|---:|---:|---:|
| FP32，随机状态上一步，65541 个元素 | 5737 | 3.7e-5 | 20 / 131082 | 0 | m 0.10%，v 0.64% |
| BF16，随机状态上一步，40000 个元素 | 0 | 0 | 11 / 80000 | 0 | m 0，v 0.09% |
| FP32，从初始状态各自走 200 步，16391 个元素 | 3346 | 2.5e-3（按 lr 计） | 1 / 32782 | 0 | m 0，v 0.17%；master 之差为最大总更新量的 0.30% |
| BF16，从初始状态各自走 200 步 | 2 | 8.5e-3（按 lr 计） | 1 / 32782 | 0 | m 0，v 0.13%；master 之差为最大总更新量的 0.19% |

  上表中“v 0.64%”一类的差来自差 1 的编码（v 的一个编码步长是组 scale 的 1/255）。上表的界限挡不住公式或运算顺序的小改动：weight decay 在 Adam 项之前乘只差 lr·wd 量级，BF16 master 差一个 ulp 也在界限内。所以同一个测试还把 `cpu_adamw8bit.cpp` 按 `-DSUROGATE_FORK_FLASH8_EXACT_DIVISION` 编译（与 kernel 一样做除法，生产构建不定义它），在上表四种情形和两种 lr 1e-2、weight decay 0.5、组 absmax 从约 1e-4 降到 1e-12 以下的 50 步情形（FP32、BF16 master）上要求 master、编码与 scale 和 kernel 逐位相同。本机上六种情形都逐位相同（0 个元素、0 个编码、0 个 scale 不同）。在源码副本上植入的变异都使这一项失败：fork 循环中 `(1 − beta2)·g·g` 改为 `(1 − beta2)·(g·g)`、weight decay 移到 Adam 项之前、m 的 absmax 下限 1e-12 改为 1e-6，kernel 中同样的 `g·g` 改动与 v 的 absmax 下限改为 1e-6（模拟上游的改动）。weight decay 移位的变异只跑按界限比较的 8 项时全部通过。
- checkpoint：`test_cpu_adamw_checkpoint.py` 中 `flash8_` 开头的 7 项主机检查（生产的写入器与读取器，需要 CUDA 头文件与 libcudart，没有时跳过）：布局（FP32 vector 为空，组在每个 master 处重新开始）、文件内容（名字、dtype、形状、格式 2）、保存后恢复逐位相同、两种格式互相拒绝（设了 `SUROGATE_FORK_CPU_ADAMW_ALLOW_MISSING_STATE=1` 也拒绝）、无状态的旧文件被拒绝、`step_8bit` 按 dtype 分派，结果与直接调用 fork 的循环（`flash8_step_*`）逐位相同（循环与设备 kernel 的比较见上一项）、BF16 master 配 FP32 梯度被拒绝。

### 编码在玩具问题上的表现

`adam8bench quality` 在一个带噪声的二次函数上从同一起点分别用 FP32 矩（`cpu_adamw_step_bf16`）和 8-bit 状态训练 1000 步：32768 个参数，曲率 a_i 在 1 附近按对数均匀分布，FP32 master，BF16 梯度，lr 1e-3，不加 weight decay（两者只差矩的存法）。表中是 8-bit 的 loss 除以 FP32 的 loss：

| 曲率的跨度 | 第 100 步 | 第 300 步 | 第 1000 步 |
|---|---:|---:|---:|
| 每个元素一个，跨 1 个数量级 | 1.0016 | 1.0019 | 0.9931 |
| 每个元素一个，跨 2 个数量级 | 1.0015 | 1.1623 | 1.2597 |
| 每个元素一个，跨 4 个数量级 | 1.0017 | 1.9031 | 9.1478（发散） |
| 每 32 个元素一个，跨 4 个数量级 | 1.0029 | 1.0026 | 0.9908 |

这是编码本身的性质，GPU 路径的 kernel 也一样：v 是 sqrt(v) 相对组内最大值的线性编码，组内 sqrt(v) 比最大值小 k 倍的元素的编码约为 255/k。跨 2 个数量级（k 约 100）时编码只有 2–3，sqrt(v) 舍入到最近的编码，相对误差可到约 ±20%，v 约 ±40%，更新量随之偏差，损失变差；k 超过约 510 时编码舍入为 0，解码出的 v 为 0，下一步的 v 只剩 (1−beta2)·g²，m/sqrt(v) 偏大，更新过大，跨 4 个数量级的一行因此发散。组内量级接近时（最后一行）与 FP32 矩没有区别。这只是玩具，不说明真实模型的收敛；真实梯度在 32 个相邻元素中的量级分布没有在本机测过，要在 5090 上用下面的第 3 项检查。

### 速度（本机，未在 GPU 主机上测）

`adam8.sh`（`adam8bench`，小模型形状，每次运行先跑一步预热，再取 3 步的中位数，3 轮）。主机与上节相同，测量期间 1 分钟负载在 8 到 90 之间变化，表中是 3 轮的范围。

| master | PIN | 上游（FP32 矩） | T15（FP32 矩） | T38（8-bit 状态） |
|---|---:|---:|---:|---:|
| BF16 | 1 | 3808–5097 ms（21.4–28.6 ns/元素） | 236–467 ms（1.32–2.63 ns） | 536–791 ms（3.01–4.45 ns） |
| BF16 | 2 | 4297–5451 ms | 636–1053 ms | 1206–1488 ms |
| BF16 | 4 | 6152–11040 ms | 665–3470 ms | 608–3122 ms |
| FP32 | 1 | — | 235–333 ms（1.32–1.87 ns） | 646–686 ms（3.63–3.85 ns） |
| FP32 | 2 | — | 430–900 ms | 1006–1697 ms |
| FP32 | 4 | — | 520–3408 ms | 999–2968 ms |

（FP32 master 一行的“上游”没有测：`adam8.sh` 只对 BF16 master 运行开关关闭的上游循环。）每种配置在各轮、各 PIN 下的哈希都相同。

解读：

- 只有 PIN=1 的行可比。那里 8-bit 状态的循环比 T15 慢（按最好的一次是 2.3 倍，FP32 master 2.7 倍），比上游的标量循环快 4.8–9.5 倍（两组范围的极值之比）：单线程时两者都受计算限制，8-bit 每个元素多两次除法和一次平方根，还有编码与解码。8-bit 循环在本机单线程约 3.0–4.5 ns/元素，按 10.25 字节/元素只用了 2.3–3.4 GB/s 的带宽，远低于本机 4 线程约 56 GB/s 的流式带宽（上一节的参照），所以本机上它受计算限制。
- PIN=2、4 的行被其他会话的负载支配（同一配置相差到 5 倍），不能用来比较。
- 换算到 5090 主机（估计，不是测量）：路线图假设 AdamW 受内存带宽限制，22 → 10.25 字节/元素在 60–70 GB/s 时把 8B 的一遍从约 2.6–3.0 s 降到约 1.2–1.4 s。这需要主机的核足够让 8-bit 循环也达到带宽上限：按本机单线程最好的 3.0 ns/元素（约 6.3 个 2.1 GHz 周期）按频率换算，5 GHz 的核约要 8 个才能达到 65 GB/s；核更少或更慢时，8-bit 状态省内存但不一定省时间。要在 5090 主机上实测（下面第 2 项）。

### 在 RTX 5090 主机上检查

配置 C8 与上文相同（`examples/training/cpu-offload.yaml` 改为 `model: Qwen/Qwen3-8B`、`max_steps: 20`，`optimizer: adamw_8bit`），用 `surogate sft C8` 运行。

1. 内存：一次不设、一次设 `SUROGATE_FORK_CPU_ADAMW_8BIT=1`，各运行到第 3 步，用 `grep VmHWM /proc/<pid>/status` 记下主机峰值内存。成立的标准：设开关的一次少至少 45 GB（算术值 48.1 GB）。不到 40 GB 说明还有别处分配 FP32 矩，查 `CPUAdamWState` 的使用者。
2. 速度：同上两次，比较第 5–20 步的 `step_seconds` 中位数，并用 `nsys profile -t cuda,osrt -s cpu` 看最后一个反向 kernel 到下一步第一个前向 kernel 之间的空隙（CPU 优化器步）。不设开关的一次也设 `SUROGATE_FORK_CPU_ADAMW_SIMD=1`（T15），这样比较的是两种 SIMD 循环。先在主机上运行 `fork/native/bench/cpu-optimizer/adam8.sh csrc/build`（见下文复现），记下 `PINS` 设为 rank 线程掩码中 CPU 数时两种状态的 ns/元素。空隙缩短即证实速度收益；空隙变长说明这台主机上 8-bit 循环受计算限制，只用它省内存。
3. 质量：两种状态各训练 1000 步（同一数据顺序与种子；T15 开着），比较每步 loss。成立的标准：最后 200 步的平均 loss 之差不超过不设开关时连跑两次的差的 2 倍，且没有发散。发散或明显变差时不要打开这个开关，并把结果记在 ledger T38 的 `conflict_history` 中（上面的玩具说明组内梯度量级差过大时编码会失效）。
4. checkpoint：设开关，`max_steps: 30`、`save_steps: 10`，从第 10 步的 checkpoint 的副本恢复，与不中断的运行比较第 11–30 步的 loss（应逐位相同，恢复不改变状态；前提与上文 T13–T15 的检查相同：同一配置连跑两次可复现）；`adam.m` 文件约为 `adam.v` 的大小，每个都约 8.7 GB（8B，每个参数 1 + 1/16 字节）。再不设开关从这个 checkpoint 恢复，应以提到 `SUROGATE_FORK_CPU_ADAMW_8BIT=1` 的消息拒绝。
5. `fork/dev test gpu` 照常通过（GPU 用例不经过这条路径）。

### T38 的复现

`adam8.sh` 与 `step.sh` 一样读取构建目录中的 `compile_commands.json`（`make configure`，再 `cmake -S csrc -B csrc/build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON`），然后 `fork/native/bench/cpu-optimizer/adam8.sh csrc/build`。它用 `cpu_adamw.cpp`、`cpu_step_kernels.cpp` 与 `cpu_adamw8bit.cpp` 各自的编译命令编译这三个文件，链接进 `adam8bench.cpp`，按 `ROUNDS` 轮运行上面的 AdamW 与范数各行（`PINS`、`SHAPE`、`REPS` 可改），最后运行玩具问题（`QUALITY=0` 跳过）。本机没有完整的 CMake 配置（缺 cuDNN、cuBLAS 库与 NCCL），上面的数字用的是按 `csrc/CMakeLists.txt` 中 `surogate-common` 的编译选项重建的命令（GCC 13，`-O3 -fopenmp`，两个 fork 源文件另加 `-fno-math-errno -ffp-contract=off`）。

## GPT-OSS 预量化 LoRA 的专家输入梯度

ledger T25，开关 `SUROGATE_GPT_OSS_PREQUANT_SKIP_EXPERT_DGRAD=1`，默认关闭。

这是缺陷修复，不是优化：上游在预量化的 GPT-OSS checkpoint 上做 LoRA 训练时省掉 MoE 专家 gate_up 与 down 的输入梯度（dgrad）GEMM，梯度因此是错的（见 [upstream-errata.md](upstream-errata.md#gpt-oss-预量化-checkpoint-的-lora-训练跳过冻结专家的输入梯度fork-已修复ledger-t25)）。fork 默认计算它；开关打开时恢复上游的做法，每个 MoE 层少两个 BF16 分组 GEMM，但专家 gate_up LoRA 和更早的层得到的梯度是错的，只适合复现上游的吞吐或对照实验。开关每个进程只读一次，打开时 stderr 有一行说明。

代价没有在 GPU 上测量。按路线图的估计（GPT-OSS-20B 前向加重放的专家时间 10.9 ms/层），多出的 dgrad 约 +5 ms/层；`docs/reference/benchmarks.md` 中 gpt-oss-20B 的吞吐是带着跳过测的，与 fork 的默认设置不可直接比较。测量方法：在 5090 上用 `examples/sft/gpt-oss/gptoss-lora-mxfp4.yaml`（改为单卡，`ep_size: 1`）分别不设和设置开关，各跑 20 步，比较稳定后的步时间，并用 nsys 统计每层分组 GEMM 的个数与耗时（开关打开时每个 MoE 层少两个）。

## GRPO 训练路径服务的排队与中止（ledger T28）

训练路径的 `SharedModelServer`（MoE、GLM、非 Qwen 模型，以及 LoRA 目标或工具模板不标准的 Qwen3/3.5）原先在 lane 全忙时回 429，rollout 在 OpenAI SDK 的退避中丢失，补发的请求抢先拿到 lane；这是缺陷，记在 [upstream-errata.md](upstream-errata.md#训练路径的-sharedmodelserver-在满载时拒绝-rolloutfork-已修复ledger-t28)。修复在 `surogate/_fork/shared_admission.py`，默认打开：

| 开关 | 取值 | 作用 |
| --- | --- | --- |
| `SUROGATE_SHARED_SERVER_QUEUE` | `fifo`（默认）、`reject` | `fifo`：lane 全忙时按到达顺序排队，上限 `max_pending_requests` 加每个 lane 一个，等待超过 `pending_timeout_ms` 回 429；`reject`：上游的接纳方式，不做任何连接检查 |
| `SUROGATE_SHARED_SERVER_ABORT` | `1`（默认）、`0` | `1`：已接纳的请求在客户端关闭连接后的下一次 token 检查（最多每 50 ms 一次）停止；`0`：照样解码到结束（上游行为）。排队中的请求在客户端离开后总是被跳过，否则批末取消的请求会在打包间隙中拿到 lane。`reject` 下不起作用 |

两个变量在服务构建时读取并检查，任一取值不合法时构建报错（`reject` 下 `SUROGATE_SHARED_SERVER_ABORT` 也检查）。`max_pending_requests` 与 `pending_timeout_ms` 由 `surogate/grpo/utils/capacity.py` 按本次运行的在途数算出（至少 16 个等待者，`native_colocate.py` 传入），也可以在 `infer` 配置中显式设置为正数；配置不接受 0，运行中关掉排队只能用 `SUROGATE_SHARED_SERVER_QUEUE=reject`。每个阶段写入 `shared_weights.jsonl` 的服务摘要多了累计计数：`admission_refused_capacity`（因 lane 与队列都满回的 429，`reject` 模式下就是全部满载 429）、`admission_refused_timeout`、`admission_refused_training`（训练期间与关闭后的 429）、`admission_queued`、`admission_max_queued`、`admission_disconnected_waiting`（客户端离开、没有被接纳的等待者）和 `admission_aborted_running`（客户端离开后停止的请求）。

CPU 测量（`fork/patches/bench/grpo_shared_admission.py`，复现参数见 errata；前三行各 2 个种子，SDK 的退避常数与每 token 的时间缩为一半，后两行不缩放、种子 0）：

| 模式 | 一批的时间 | 满载 429 | 丢失的原始 rollout | 丢弃的组 | batch 中的原始组 | `begin_training()` 等待 | 取消后解码的 token |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `reject` | 82-106 s | 4383-5601 | 256-295 | 0-1 | 1/16 | 5.2-8.5 s | 5.8k-8.0k |
| `fifo` | 36.5-38.6 s | 0 | 0 | 0 | 15-16/16 | 0.01-0.02 s | 3-13 |
| `fifo` + `ABORT=0` | 38.2-38.6 s | 0 | 0 | 0 | 16/16 | 7.3-8.7 s | 7.0k-9.3k |
| `reject`，不缩放 | 155.6 s | 4269 | 252 | 4 | 0/16 | 16.4 s | 6.7k |
| `fifo`，不缩放 | 74.1 s | 0 | 0 | 0 | 16/16 | 0.02 s | 10 |

队列最多有 113 个等待者，比 `max_pending_requests`（112）多一个：没有每 lane 一个的余量时，每批有 4-9 个请求在交接的瞬间看到队列已满而得到 429（重试后成功）。CPU 上的数字只说明调度行为：解码是 sleep，没有 GIL 下的真实解码开销，也没有 MoE 低并发轮次读专家的成本。没有改动、留作后续的：`ThreadingHTTPServer` 的 listen backlog 是 5，一批开始时上百个连接同时到达，可能有连接等 SYN 重传（约 1 s），未测量。

5090 检查（未验证）：W-MoE-GRPO（约 10B 的 qwen3_moe LoRA，16 题 × 8，`max_tokens` 1536，`batch_size` 128，`max_num_seqs` 16）各跑 20 步 `fifo` 与 `SUROGATE_SHARED_SERVER_QUEUE=reject`（再加一组 `fifo` + `SUROGATE_SHARED_SERVER_ABORT=0`）。每步记录：`shared_weights.jsonl` 中 `admission_*` 计数的增量；orchestrator 日志中 “Rollout error … RateLimitError” 与 “Dropping group” 的条数；`scheduler/cancelled_rollouts`；`last_batch_generation_time`；`begin_training()` 的耗时，即 `train/cycle_duration_ms` 减去 `train/publish_duration_ms`、`train/pack_duration_ms`、`train/batch_wait_duration_ms`、`train/batch_receive_duration_ms` 与 `train/duration_ms`（余下的就是 `begin_training()` 和几行簿记）。期望 `fifo` 下没有满载 429、没有 RateLimitError 与丢组，`begin_training()` 在一轮解码之内返回。

在途数超过接纳界（`SUROGATE_FORK_COLOCATE_INFLIGHT`，默认 `warn`）：两种服务的接纳界都是 `max_num_seqs + max_pending_requests`（训练路径的队列另有每 lane 一个的余量），而 `capacity.py` 推出的 `max_pending_requests` 最多 512；`max_inflight_rollouts` 不写时等于 `batch_size`，`batch_size` 为 2048、8 个 lane 时有约 1500 个请求在每步开头就超出界，SDK 重试约 48 s 后放弃，rollout 丢失、组被丢弃，连续丢 8 组时运行结束。上游只在推出的值被 512 截断时打印一行警告，显式写了较小的 `max_pending_requests` 时什么也不说。`surogate/_fork/colocate_inflight.py` 在 `grpo_native_colocate` 里紧接 `size_pending_capacity` 之后、建训练器和服务之前比较需求（在途 rollout 加上与它重叠的在线评估和共用这个服务的 judge）与这个界：

| 取值 | 需求超过界时 | 与上游相比 |
| --- | --- | --- |
| `warn`（默认）或不设 | 打印一行 `[colocate inflight]`，给出放得下的 `max_inflight_rollouts` | 逐位相同，只多一行日志 |
| `refuse` | 加载模型之前抛 ValueError | 这种配置不再运行 |
| `bound` | 把 `orch.max_inflight_rollouts` 降到界减去评估和 judge 的需求；不足 `rollouts_per_example` 时拒绝 | 同时在途的 rollout 变少，批的组成可以不同；lane 数不变，解码速度由 lane 决定（capacity.py 中上游的论证，未测量） |

需求在界内时三种取值都什么也不做。检查用的是 `size_pending_capacity` 之后的 lane 数；T94 的 auto 之后只会增加 lane，所以服务实际的界不小于检查的界。测试：`fork/patches/tests/grpo/test_colocate_inflight.py`（CPU，用真实的配置类和上游的 `size_pending_capacity`；`batch_size` 2048、8 lane 时界为 520，THOR 文档的 `max_inflight_rollouts: 512` 在 8 或 16 lane 时都在界内）。丢失多少 rollout 取决于真实的解码速度，没有在 GPU 上测量；[thor-grpo.md](thor-grpo.md) 第 4 节的配置因此写了 `max_inflight_rollouts: 512`。

## 原生 GRPO SharedServer 睡眠前释放保留的 KV（ledger T29）

dense Qwen3/Qwen3.5 的 `grpo-colocate` 用原生 SharedServer。每步进入训练时，`GenerationService::begin_shared_training` 等 rollout 排空后让引擎睡眠；上游睡眠时已完成 lane 的前缀 KV 仍被保留，`ElasticKvRegion::sleep` 为每个还有页的 granule、每个 plane 分配一块新的锁页内存（`cudaMallocHost`，Qwen3 一块 2 MiB）并同步拷到主机；发布新 adapter 时 `publish_shared_adapter` 唤醒引擎，逐块映射、拷回、`cudaFreeHost`，然后立即 `shrink_kv()` 把它们全部驱逐。两者之间不接纳任何请求（`acquire_request_lifetime` 与 `wake_up` 在训练阶段拒绝），所以备份和恢复的字节没有人读。T29 在 `sleep()` 之前调用 `shrink_kv()`，驱逐的正是发布时会驱逐的那些前缀，结果不变，默认打开；`SUROGATE_SHARED_SLEEP_KEEP_KV=1`（每个进程读一次）恢复上游顺序，用于 A/B。

预期（按代码与 CPU 上的锁页代理估算，未在 GPU 上测）：备份量是保留的上下文按 1024 token 一个 granule 取整，Qwen3-0.6B 每 token 112 KiB、Qwen3-8B 144 KiB，上限是 KV 池（上下文 × `max_num_seqs`，2048 × 16 时 0.6B 3.76 GB、8B 4.83 GB）；约 1k token 的上下文、16 个 lane 时约 1.8-2.3 GB。省下的是首次锁页（约 2-3.5 GB/s，0.6-2.4 s）、两次拷贝（0.1-0.4 s）和 `cudaFreeHost`（0.2-0.5 s），每步约 0.8-3 s，随上下文和 `max_num_seqs` 增长。`SUROGATE_SLEEP_DEBUG` 的锁页与拷贝计时只覆盖 dense Offload 区域，不含 elastic KV 的钩子，看不到这部分；`engine: asleep, released …`/`engine: awake, restored … GiB` 两行总会打印，按映射的字节计。

验证（没有 GPU）：源码 pin `fork/patches/tests/native/test_shared_sleep_kv.py`（`fork/dev test patches`）在改动前失败，并检查上面论证所依据的上游代码；改动在 upstream/main `82d42c72` 上同样适用，pin 也通过；`generation_service.cpp`（`sinfer_serve` 的主机翻译单元，按 sm_120a 配置）编译通过，`-Wall -Wextra` 下改动的几行没有警告。

5090 检查（未验证）：W-0.6B-GRPO（Qwen3-0.6B LoRA colocate，`max_num_seqs` 16，`max_tokens` 1536）与 W-8B-GRPO 各跑 20 步，带与不带 `SUROGATE_SHARED_SLEEP_KEEP_KV=1`。每步记录：发布耗时 `train/publish_duration_ms`；`begin_training()` 耗时（同上一节的差值）；`engine: awake, restored X GiB` 一行，T29 下应少掉保留 KV 的那部分；`nsys profile --cuda-memory-usage=true` 后 `nsys stats -r cuda_api_sum` 中每步的 `cudaMallocHost`/`cudaFreeHost` 次数，应从约（有页的 granule 数 × 层数 × 2）降到约 0；主机锁页内存的峰值；发布后第一轮的前缀命中与 rollout token 应不变。成功标准：0.6B、C=16 时每步至少省 1 s。

## 原生 SFT 的打包评估（ledger T50）

评估集总是按每行一个样本、补齐到 `sequence_len` 写出（`surogate/train/tokenize.py` 写 validation 时 packing 为 False），短样本时每个窗口的大部分位置是 padding，前向照样计算它们。`SurogateTrainerWrapper.run_evaluation` 最多评估 `max_steps`（周期评估为 100）个 loader batch，报告各 batch token 平均 loss 的平均。T50 在它开头调用 `surogate/_fork/packed_eval.py`，由 `SUROGATE_FORK_EVAL_PACKING` 选择（每次评估时读取；`SurogateTrainerWrapper` 构造时先检查一次，`Packed`、`on` 这类不合法的值在训练开始之前报错，而不是到第一次周期评估、当步的 checkpoint 之前才结束运行）：

| 取值 | 评估的行 | 报告的 loss | 与默认相比 |
| --- | --- | --- | --- |
| `off`（默认） | 上游的循环，不变 | 各 batch 均值的平均 | 相同 |
| `padded` | 同样的 batch，同样补齐 | 按 token 加权：Σ lossᵢ·nᵢ / Σ nᵢ，nᵢ 为第 i 次 `validate` 读取的那些行中不为 -100 的 target 数（`execute_eval` 除的就是它；见表下） | 统计量不同（各 batch 的监督 token 数不同时） |
| `packed` | 同样那些 loader batch 的行，用 `surogate/train/row_packing.py` 的 `RowPacker` 排进尽量少的窗口：每行在最后一个监督位置之后截断，各自是一个文档（位置从 0 重新开始，这就是引擎注意力与线性注意力层的文档边界） | 同 `padded`，覆盖完全相同的监督 token | 与 `padded` 只差其他 GEMM 与注意力形状带来的舍入 |

`validate` 不一定读取主机 batch 的每一行：`ep_size > 1` 时同一个专家并行组的各 rank 复制同一个行块（`csrc/src/binding/py_train.cpp` 的 `host_batch_row_for_local_rank`），`gpus` 个行块中只有前 `gpus / ep_size` 个被评估，上游的循环也是这样。`execute_eval` 用各 rank all-reduce 后的监督 token 数除 CE 之和，重复的行块在和与计数中出现的次数相同，所以 lossᵢ 是被读取的行块上的 token 均值，nᵢ 也只数这些行（`packed_eval.engine_rows`）。多卡的这一推导只来自读代码，没有在多卡上运行过。

`packed` 返回的批数是打包后的微步数，调用方据此算出的 `eval_tokens` 就是实际计算的窗口 token 数。不能把行打包成相互隔离的文档时，`packed` 在这一次评估中改用 `padded` 并打印一次警告：多于一张 GPU（打包只为单卡实现）、`ep_size > 1`、没有显式 `[rows, T]` 位置（MRoPE 模型）、`doc_masking` 关闭、模型含有未验证文档边界的 token mixer（`document_isolation_problem`），或某行的第一个位置不是 0（连续流写出的评估 shard）。每次 `validate` 都是 eager 的；捕获过带文档的整步 graph 之后，文档数超过 cap 的 eager 调用按精确几何运行（T18），所以打包的微步不会被截断；不超过 cap 的按捕获时的 cap-and-pad 几何运行，结果正确，可能较慢。GDN 混合模型在 eager 下按文档逐段运行 GDN，收益会小一些。每次评估打印一行：loader batch 数、行数、微步数、实际计算的位置中能影响 loss 的比例、监督 token 数、加权 loss 与耗时；这就是对自己数据的 padding 比例检查。

为什么默认关闭：`padded` 与 `packed` 报告的统计量与上游不同（早停与 eval 曲线都按它判断）；速度只在 GPU 上才能确认。

验证（没有 GPU）：`fork/patches/tests/native/test_packed_eval.py`（`fork/dev test patches`）用一个替身 wrapper 驱动该模块：eval loader 像原生 DataLoader 一样提供补齐的行，`validate` 是一次前向的 FP64 oracle，每个 token 的 loss 取决于本文档内此前所有 token 及其位置（文档在位置不按 1 递增处与每行末尾结束，即引擎的文档掩码）。`packed` 与 `padded` 的加权 loss 都在 1e-6 相对误差内等于 oracle 对全部监督 token 的精确均值，覆盖的监督 token 数相同，微步更少；让行之间互相可见的 oracle 使 `packed` 偏离超过 1e-3，说明这个相等是真检查；上游的 batch 均值平均是另一个统计量；`max_steps` 照上游限制行数；`padded` 在 2 卡与 2 卡 `ep_size: 2` 时按 `validate` 读取的行加权（替身 `validate` 照 `MultiGPUPyTrainer::validate` 的行块分配与 `execute_eval` 的全局计数计算），结果在 1e-6 相对误差内等于被读取行的精确 token 均值；多卡、`ep_size > 1`、无位置、`doc_masking` 关闭与非 0 起始位置五种回退各打印一次警告，未验证的 token mixer 同样被识别为不能打包。pin 检查 `run_evaluation` 开头的挂接，以及前提所依赖的上游代码（评估集补齐写出、`validate` 从位置取文档几何、eval loss 除以 all-reduce 后的有效 token 数、`validate` 按 `host_batch_row_for_local_rank` 选行块、T18 的精确几何、`RowPacker` 的接口）。

预期（roadmap R12 的估计，未测）：GSM8K 一类数据的评估行有 85-90% 是 padding；W-0.6B-SFT 每次评估约 5.3 s，每 100 步训练约 54 s，默认 `eval_steps=100` 时墙钟约 -8%，`eval_steps: 25` 的示例配置约 -20%。

5090 检查（未验证）：W-0.6B-SFT，即 `examples/sft/qwen3/qwen3-lora-bf16.yaml`（Qwen3-0.6B LoRA，B=2，GA=4，`sequence_len` 2048，`eval_steps: 25`，100 步），每次用新的 `output_dir` 运行三次 `surogate sft <配置>`：不设 `SUROGATE_FORK_EVAL_PACKING`、设为 `padded`、设为 `packed`。读每次评估的 `log_eval` 记录（`duration_ms` 与 loss）和 T50 打印的那一行，以及整个运行的墙钟。确认标准：`packed` 的 `duration_ms` 不超过 `padded` 的 20%；`packed` 与 `padded` 的 loss 在 bf16 舍入内相等（这里取相对差 1e-3 为界，是估计的界，不是测得的），且两者的监督 token 数相同；`off` 与 `padded` 的训练 loss 逐位相同（评估不改变训练）；墙钟按上面的估计缩短。再在 8B LoRA 上做同样的 `padded`/`packed` 对照。若 `packed` 与 `padded` 的 loss 差得更多，先用 `use_cuda_graphs: false` 重跑两者，区分是 graph 的 cap-and-pad 几何还是打包本身。

## 实验训练器的速度与显存开关

实验训练器（`fork/experimental`）有四个开关，都默认关闭，恢复训练时都要求相同：`lisa_outside_policy: freeze`（LISA 时冻结 embedding、最终 norm 与 LM head，反向在被选中的最低一层截断）、`fused_kernels` 与 `fused_kernel_backend`（torch 后端的 RMSNorm 与 SwiGLU 前向逐位相同、为反向保存的更少；Liger 后端是 Triton kernel）、`lora_input_cast: disabled`（去掉 PEFT 对每个 adapter 输入的 FP32 转换，CPU 上 BF16 autocast 下结果逐位相同；`lora_dropout` 大于 0 时结果不同，配置因此拒绝这一组合）。CPU 上测得的保存字节数、数值性质与 5090 上的测量方法见 [实验训练指南的 “Speed and memory switches”](../experimental/docs/training.md#speed-and-memory-switches)；这些开关都还没有 GPU 上的速度或显存结果。

## GRPO 训练路径 rollout 服务的主机开销

`shared_execution()`（`surogate/grpo/shared_model.py`）返回 `"training"` 的模型由 Python 的 `SharedModelServer` 生成 rollout：全部 MoE 与 GLM 模型、Qwen3/Qwen3.5 以外的稠密模型，以及 LoRA 目标或工具协议不标准的 Qwen。每个请求在一个 HTTP 处理线程中逐 token 运行 `_generate`，与 decode 调度线程和同进程的 orchestrator 共用一个 GIL；一个请求处理完自己这一步的 token 之后，才能把下一步交给调度器，所以每个 token 的主机工作直接落在 decode 轮次之间。

### 非流式请求只在结束的那一步构造文本（T11）

上游 `_generate` 每生成一个 token，都把整个 completion 重新解码一次、在全文中查找停止字符串、再对全文运行 `protocol.parse`：每个 token O(n)，每个请求 O(n²)。非流式请求（GRPO orchestrator 的请求都是非流式的）只用得到最后一步的结果：`message` 每步重建，只返回最后一个；`delta` 和 `emitted_fields` 只供流式回调使用；不结束的步上 `parse(final=False)` 只做字符串查找和切片，工具定义已由 `request_tools` 校验，不会抛异常。

`surogate/_fork/grpo_detok.py` 的 `CompletionEnd.ends()` 判断一步是否结束 completion：这一步的 token 是停止 token，或这是允许的最后一步，或（与上游相同，从第 `minimum - 1` 步起）`tokenizer.decode(ids)` 中出现了停止字符串。不结束的步跳过文本块；结束的那一步照常运行上游的文本块（一次完整解码、停止截断、一次 `parse(final=True)`、构造 message），返回的就是上游自己的计算结果。

| `SUROGATE_GRPO_DETOK` | 行为 |
|---|---|
| `final`（默认） | 如上。请求有停止字符串时，从第 `minimum - 1` 步起每步仍对全文解码一次来检查（解码开销与上游相同，但不再 parse）；没有停止字符串时，一步不做任何文本工作 |
| `incremental` | 同 `final`；另外，tokenizer 是未改动的 transformers fast tokenizer 且 decoder 是 ByteLevel（Qwen、Llama 3、GLM、DeepSeek、GPT-OSS 等）时，停止字符串检查只解码最近一个完整字符之后的 token，只扫描一个与最长停止字符串等长的窗口。其他 tokenizer 用 `final` 的检查 |
| `per_token` | 上游的逐 token 循环 |

每个请求读取一次该变量，非法值使请求以 400 失败。流式请求（有回调）始终走上游循环。

`final` 默认开启，因为它只去掉结果被丢弃的主机工作：对同一个 token 序列，上游能完成的每个请求得到的文本、message、logprobs 和 finish reason 都与上游相同。唯一的差别出现在失败的情况：如果某个 tokenizer 的 `decode` 对 completion 的某个前缀抛异常、对完整的 completion 不抛，上游会在那一步失败，这里不会。HF fast tokenizer 不会出现这种情况：未知 id 被丢弃，非法 UTF-8 被替换。

这个等价是对单个请求、给定的 token 序列而言的，并不是说 GPU 收到的调用不变。trainer 没有 `decode_batch_logits` 时没有调度器，请求在 `compute_lock` 下逐个执行，GPU 收到的调用与上游相同。有调度器时（连续批处理；`binding.cpp` 总是为 `SurogateTrainer` 绑定这个方法，所以用当前原生扩展的训练路径都走这里），每一步经 `DecodeScheduler.step` 与其他 session 的步合成一轮，交给 `decode_batch_sample` 或 `decode_batch_logits`，哪些 session 同处一轮取决于各 session 交出下一步的时刻。T11 缩短了一个 session 拿到这一步的结果到交出下一步之间的主机时间（下文每个 token 143–626 µs 降到约 7 µs），因此与任何主机加速（更快的 CPU、更低的负载）一样，改变了轮次的数目、大小和组成：下文 rollout 模拟中 2.8 ms、等长的一行，`per_token` 为 1176 轮、平均每轮 13.93 个 session，`final` 为 1074 轮、15.26 个（`grpo_rollout_host.py rollout` 输出的 `rounds` 与 `mean_batch`）。批量 decode kernel 对不同 batch 不保证逐位相同的结果（上游 `tests/grpo/test_batched_decode_gpu.py` 比较批量与逐个 decode 时，GLM 以外的模型只要求 `atol=0.1`），所以并发高于 1 时，采样出的 token 只在上游自身的时序不确定性范围内与上游一致，不能逐位比较。上游的轮次组成本来就取决于主机时序，同样的配置跑两次也可能不同；T11 没有引入新的不确定来源，这是它默认开启的依据。

`incremental` 的结果等于上游的依据（tokenizers 0.23.3 的 Rust 源码与 transformers 5.21，推导写在 `_ByteLevelTail` 的 docstring 中）：`decode` 把每个 id 映射成 token 字符串后交给 decoder；ByteLevel decoder 把每个 token 各自转成字节，对整串字节做一次 `from_utf8_lossy`；一段字节的 lossy 解码若不以 U+FFFD 结尾，就停在完整字符的边界上，之后的字节与它无关。因此已提交部分的文本是之后每一步文本的前缀，而上一步文本中没有停止字符串，新出现的匹配只能从已提交文本的最后 `len(stop) - 1` 个字符或更晚处开始。窗口文本以 U+FFFD 结尾时（字符还没写完）继续累积 token；超过 16 个 token（一个不完整字符最多 4 个字节 token，只有连续的非法字节会到这里）时，这个请求改用全文检查。是否使用窗口由 `byte_level_backend()` 判断：类上与实例上都没有覆盖 `decode`/`_decode`，decoder 的类型恰好是 `tokenizers.decoders.ByteLevel`，transformers 不会对全文做 `clean_up_tokenization`，并用一段包含全部清理模式的探针文本确认 `tokenizer.decode` 与后端 `decode` 一致。这个论证依赖已安装的 tokenizers 与 transformers 的内部实现，而检查只看类和探针、看不到 Rust 代码，所以 `incremental` 默认关闭。

### 按存活 session 决定 decode 轮次的大小（T12）

`DecodeScheduler._run` 最多等 1 ms，直到有 `max_batch` 个待执行的步。存活的 session 少于 `max_batch` 时（每个 rollout 阶段的尾部，或 `max_concurrency` 高于实际并发时）这个数永远凑不够，每一轮都等满 1 ms。session 从 `new_session` 到 `release` 之间是存活的，每个 session 同时最多有一个待执行的步。`SUROGATE_GRPO_LIVE_DISPATCH=1` 时，所有存活 session 都交了一步（`min(max_batch, 存活数)`，至少 1）就开始一轮；截止时间以及遇到 release 或关闭时提前结束等待的规则不变，所以一轮等待的时间不会比上游长。等待期间新建的 session 交的步进入下一轮。

该开关默认关闭，调度器在构造时读取一次。它对结果的影响与 T11 在连续批处理路径上的影响属于同一类：轮次形成的时刻不同，各轮的 batch 组成也就不同，而批量 decode kernel 对不同 batch 不保证逐位相同的结果；上游的轮次组成本来就取决于时序，同样的配置跑两次也可能不同。两者的区别在改动的性质：T11 只去掉结果被丢弃的工作，轮次时刻的变化是任何主机加速都有的副作用；T12 改的是调度器决定一轮何时开始的规则本身，这样的调度策略改动在 5090 上测出收益之前不默认开启。

### 测量

主机与上文 CPU 优化器的测量相同（4 vCPU KVM 虚拟机，Intel Xeon family 6 model 207，2.1 GHz，没有 GPU，与其他会话共用，测量期间 load average 0.3–2.5）。Python 3.12、tokenizers 0.23.3、transformers 5.21.0。tokenizer 由 `fork/patches/bench/grpo_rollout_host.py tokenizer <目录>` 生成：在检出目录的 markdown 和 `surogate/` 源码上训练的 32k ByteLevel BPE，使用 Qwen2 的切分正则和聊天、工具特殊 token；completion 是同一批文件（中英文 markdown 与 Python 代码）编码后的前 L 个 token。

每个 token 的主机开销：`grpo_rollout_host.py per-token <目录>`，直接调用 `_generate`，采样器按脚本返回 token（没有调度器、没有 GPU），5 次的中位数，`logprobs=True`。“有停止字符串”的请求带 `["</answer>", "\n\n\n\n"]`，两者都不出现，所以每一步都要检查。三种模式在同一 L 下的响应摘要相同。

| L（token） | 改动前的代码 | `per_token` | `final`，无停止字符串 | `final`，有停止字符串 | `incremental`，有停止字符串 |
|---:|---:|---:|---:|---:|---:|
| 1024 | 143 µs | 145 µs | 7.3 µs | 142 µs | 9.0 µs |
| 2048 | 336 µs | 306 µs | 11.4 µs | 361 µs | 8.6 µs |
| 4096 | 626 µs | 587 µs | 7.0 µs | 653 µs | 8.7 µs |

“改动前的代码”是在 T11 所基于的 `488e5f00` 上用同样的输入测得的（T11 当时在单独的分支上）。本分支落地后 T11 的父提交是 `6450868b`，其中的 `_generate` 还有 T28 每步一次的 `check_client()`。复现这一列可以在当前代码上设 `SUROGATE_GRPO_DETOK=per_token` 运行 `grpo_rollout_host.py per-token <目录>`（即表中 `per_token` 一列）：这个模式跑上游的逐 token 循环，每步另有 T28 的 `check_client()` 和 T11 的一次 `view is not None` 判断；脚本不经构造函数建服务端，给它的 admission 对象没有记录连接，`check_client()` 立即返回。也可以把当前的脚本放到 `488e5f00` 检出目录的同一路径下运行：那里还没有这个脚本，代码也不读 `SUROGATE_GRPO_DETOK`，输出中的 `mode=` 没有意义；completion 取自所在检出目录中的文件，所以两处的 token 序列和响应摘要不同。另两次重复测量中 `final` 无停止字符串为 6.6–10.6 µs，`incremental` 有停止字符串为 8.4–14.3 µs（load average 到 3.5）；同一列不同 L 之间的差别是虚拟机的噪声，剩下的开销与 L 无关。`incremental` 第一次用到窗口时检查 tokenizer 一次（约 0.5 ms），结果按 tokenizer 缓存。剩余的约 7 µs 中，每个 token 的 `tokenizer.decode([token])`（logprob 条目里的 token 文本）约 2.9 µs，其余是采样参数字典、score 字典和脚本采样器本身。

整个 rollout 路径：`grpo_rollout_host.py rollout <目录> <毫秒>`，16 个请求在真实线程上经 `generate()` 和真实的 `DecodeScheduler` 运行，一轮 GPU 计算用释放 GIL 的 `time.sleep` 代替（原生 decode 调用同样释放 GIL），每轮耗时固定：2.8 ms 是对 1B 稠密模型 B=16 一轮的估计，12.3 ms 是为每轮读取全部专家的约 10B 总参数 MoE 设定的一轮时间；按 20 GB 权重 / 1.53 TB/s，只读权重就要 13.1 ms，再加 KV，所以 12.3 ms 偏小，这两行的理想 tok/s 偏高。“等长”是 16 个请求都生成 1024 个 token；“不等长”是 256–1024 之间的固定随机长度，模拟 rollout 阶段的尾部。理想值假设每轮都包含全部存活请求。3 次的中位数：

| 一轮 | 长度 | `per_token` | `final` | `final` + `SUROGATE_GRPO_LIVE_DISPATCH=1` |
|---|---|---:|---:|---:|
| 2.8 ms | 等长（理想 5714 tok/s） | 1704（29.8%） | 2938（51.4%） | 2860（50.0%） |
| 2.8 ms | 不等长（理想 3669 tok/s） | 1393（38.0%） | 2005（54.6%） | 2158（58.8%） |
| 12.3 ms | 等长（理想 1301 tok/s） | 759（58.3%） | 1042（80.1%） | 1056（81.2%） |
| 12.3 ms | 不等长（理想 835 tok/s） | 576（68.9%） | 692（82.8%） | 706（84.5%） |

文本改动使稠密模型的 rollout 快 1.4–1.7 倍，MoE 快 1.2–1.4 倍（不等长 / 等长）；剩下的差距主要是每个 token 一次的线程交接：每一步一个 `Future`、一次 `Condition` 通知和一次处理线程的唤醒（`DecodeScheduler.step`），这里没有改动它。存活 session 调度只在长度不等时起作用（等长一行的差别在噪声范围内），这一组数据中不等长时稠密 +7.6%、MoE +2.0%。同一模拟的另一组测量（同一台虚拟机，早些时候）得到稠密等长 1659 → 3022、不等长 1444 → 2070 → 2267，MoE 等长 781 → 1031、不等长 598 → 694 → 719 tok/s。

### 在 RTX 5090 上尚未验证

以上吞吐量都来自 CPU 模拟。对给定的 token 序列，每个请求的响应与上游相同，这一点由 CPU 测试覆盖（`fork/patches/tests/grpo/test_shared_model_detok.py` 用随机生成的 completion 逐字段比较三种模式，包括拆开的多字节字符、非法 UTF-8、U+FFFD、特殊 token、跨 token 的停止字符串、`min_tokens`、停止 token、工具调用与 Harmony，并覆盖 SentencePiece 风格、WordPiece 和强制清理的 tokenizer）。token 序列本身在连续批处理路径上随轮次组成变化（见 T11 一节），CPU 测试不覆盖这部分：并发为 1 时每轮只有一个 session，轮次组成与主机耗时无关，GPU 上应与上游逐位相同；并发高于 1 时只能比较分布。下面各项都没有在 5090 上运行过：

1. 在一个走训练路径的模型上（例如约 10B 总参数的 qwen3_moe LoRA，`max_tokens` 1536，16 个 prompt × 8 个 rollout），用同一份配置运行 `surogate grpo-colocate --train <train.yaml> --infer <infer.yaml> --orch <orch.yaml>` 至少 50 步三次：一次设 `SUROGATE_GRPO_DETOK=per_token`，一次不设，一次不设并设 `SUROGATE_GRPO_LIVE_DISPATCH=1`。比较 `train/pack_duration_ms`（colocate 下主要是等 rollout）和 `train/cycle_duration_ms` 的中位数，以及有效 batch：每步生成的 completion token 数除以 `<output_dir>/shared_weights.jsonl` 中相邻两条 `rollouts` 记录的 `decode_rounds` 之差（含 prefill 轮次）。预期 MoE 的 rollout 至少快 1.15 倍、尾部的有效 batch 接近 `min(16, 存活数)`；1B 左右的非 Qwen 稠密模型至少快 1.5 倍。
2. rollout 期间对服务进程运行 `py-spy dump --native --pid <pid>`：默认模式下处理线程的栈中不应出现 `tokenizer.decode` 解码整个 completion 或 `parse_output`。
3. 第 1 项的三次运行中 orchestrator 的请求不固定 seed，token 不可逐位比较，比较分布：每步 reward 均值和 completion 长度在三次之间应无系统差异。
4. 并发为 1 时与上游逐位相同：用一个走训练路径的真实 checkpoint（例如 qwen3_moe）和它的 tokenizer，按 `tests/grpo/test_shared_model_gpu.py` 中 `_check_policy` 的方式建 trainer 和 `SharedModelServer`，但 `max_concurrency=1`；对同一组 prompt（至少 8 个，`max_tokens` 不少于 256，其中一半带 `stop` 和 `tools`）用固定的 `seed`、`temperature=1`、`logprobs=True`、`top_logprobs=5` 逐个请求 `/v1/chat/completions`，一次设 `SUROGATE_GRPO_DETOK=per_token`、一次不设（模式按请求读取，可以在同一个进程中两次请求之间切换），要求 `token_ids`、`logprobs`、`message` 和 `finish_reason` 完全相同。
5. 默认模式（不设 `SUROGATE_GRPO_DETOK`）下运行经过 `SharedModelServer` 的上游 GPU 测试：`SUROGATE_SHARED_CASES=all .venv/bin/python -m pytest -q --slow tests/grpo/test_shared_model_gpu.py tests/grpo/test_tool_protocol_gpu.py tests/grpo/test_routing_capture_gpu.py`，再设 `SUROGATE_GRPO_LIVE_DISPATCH=1` 运行一次 `tests/grpo/test_shared_model_gpu.py`。其中 `_check_policy` 要求两个并发的生成与单独一次生成的 `token_ids` 相同、`max_decode_batch >= 2`，并且 rollout 的 logprobs 与打包打分一致。这些测试标记为 `slow`，`fork/dev test gpu` 中的 `make test-py` 不带 `--slow`，不会运行它们。

## 服务端 GQA 形状注册

ledger T16，开关 `SUROGATE_SERVE_GQA_FORK_SHAPES=1`，默认关闭。

上游的 GQA 形状注册表（`csrc/src/serve/ops/kernel/gqa_attention_geometry.cuh` 的 `SINFER_GQA_FOR_EACH_GEOMETRY`）没有收录 128 宽的 32q/8kv 与 40q/8kv。在 Hopper 以外的 GPU（RTX 5090、GB10）上，这两种形状的解码、验证（MTP/DFlash 最多 16 列）和 7–63 列的 prompt 段都走通用 CUDA-core kernel（`gqa_attention_generic.cu` 的 `gqa_generic_split_kernel`）：每个 (列, query head, split) 一个 CTA，同一个 KV head 的 K/V 按 query head 各读一遍（G=4 时 L2 到 SM 的流量是 KV 本身的 4 倍），用 FP32 FMA 计算，且 `q_heads × 列数` 达到 2 × SM 数（5090 上 340）后不再切分历史。64 列及以上的 prompt 已经走 tensor-core prompt kernel，不受影响。128 宽的 MHA 32q/32kv（Llama-2-7B 一类）此前没有任何 128 宽的注册形状带 32 个 KV head，直接报“unregistered head geometry”。

fork 按上游的注册方式加入三个形状：在 `Gqa128_32q4` 之后加 `using` 与 `X()` 行，每个形状一个 small-T 解码翻译单元。翻译单元放在 `fork/native/serve/`，由 `fork/native/cmake/fork_native.cmake` 的 `_surogate_fork_attach_serve()` 加入 `sinfer_ops`（`csrc/CMakeLists.txt` 不改）。路由由 `fork/native/include/surogate_fork/gqa_fork_shapes.h` 决定，上游按“是否注册”分路由的三处都读它：`wrapper/gqa_attention.cpp` 的 `optimized_decode_shape` 与 `generic_takes`，以及 `launcher/gqa_attention_prefill.cu` 的 `dispatch_prompt_geometry`。

接受也由它决定。`X(Gqa128_32q32)` 让 (128 宽, 32 个 KV head) 成为注册过的 KV 对，上游的 KV 接受检查（`gqa_kv_shape_is_registered`）因此会对落在这个 KV 对上的任何 query group 放行。开关关闭时，`gqa_fork_kv_pair_withheld` 扣下只有 fork 的行才带的 KV 对；它由注册表推出，上游以后注册同一 KV 对的形状时不会被扣下。wrapper 的四处 KV 检查都同时看它：`supported_attention_shape`（它也决定 workspace 规划和 `gqa_attention_packs_prompt`）、`require_kv_heads`、`validate_cache` 与 `validate_batch_cache`。所以开关关闭时，128 宽 MHA 模型与注册前一样在 workspace 规划处就被拒绝。上游 `test_gqa_attention.cpp` 的 `verify_geometry_registration_contract` 要求每个注册形状都被接受，fork 让它跳过被扣下的 KV 对（一个条件，加上对 fork 头文件的 include）。

| 形状 | 模型 | 开关关闭（默认） | 开关打开，BF16 或 e4m3 KV | 开关打开，int8 KV |
|---|---|---|---|---|
| `Gqa128_32q8` | Qwen3-4B、Qwen3-8B、Llama-3-8B、Mistral-7B | 与注册前相同：通用 kernel；64 列起用 KV 几何 `Gqa128_16q8` 的 prompt kernel | small-T tensor-core kernel（GQA 组装进 MMA 的行，KV 每个 head 只读一次；固定的 key 分区与 reducer），7–63 列走 split-KV tile，多 prompt 的轮次可以打包；64 列起仍是 prompt kernel | 与关闭相同 |
| `Gqa128_40q8` | Qwen3-14B | 同上 | 同上；组大小 5，small-T 直接服务宽度 1–6 和 8，更宽的验证轮按 6 列分块或拆成 prompt tile | 与关闭相同 |
| `Gqa128_32q32` | Llama-2-7B 一类的 128 宽 MHA | 与注册前相同：拒绝（workspace 规划、KV 追加与注意力调用都抛 `std::invalid_argument`，报 head geometry 不受支持） | 同第一行 | 通用 kernel；64 列起是 KV 几何的 prompt kernel，即 `Gqa128_32q32` 自己的实例 |

- int8 KV 无论开关都留在通用 kernel：int8 的 small-T 解码 kernel 只服务 256 宽、组大小 4–8 的形状（`gqa_attention_decode_launch.cuh` 的 `kGqaI8DecodeRegistered`），否则会抛异常；通用 kernel 在 128 宽上服务 int8。按代码阅读，上游自己的 128 宽注册形状（Qwen3-0.6B 的 16q8、Qwen3-30B-A3B 的 32q4 等）在 int8 KV 的第一步解码就会抛这个异常；fork 没有改动这一点。
- 数值：开关打开后输出的低位会变化。通用 kernel 的 P 保持 FP32，tensor-core kernel 在 P·V 之前把 P 舍入为 BF16。key 分区按绝对位置固定（与已注册形状相同），所以 batch 不变性保持；`--batch-invariant` 下通用 kernel 不切分历史，注册路线照常按这些固定分区切分。
- Hopper：BF16 KV 的解码与验证行仍走 FA3（`fa3_takes_rows` 不看注册表），FA3 能接的 prompt 也仍走 FA3；开关改变的是 e4m3 KV 的行、FA3 不接的窄 prompt 段和带 mask 的段，以及 `--batch-invariant` 下的所有宽度。
- 不在范围内：其他未注册的组（例如 Qwen2.5-7B 的 28q/4kv、Qwen3-32B 的 64q/8kv）照旧走通用 kernel。开关打开时，落在 (128, 32) 这个 KV 对上的其他组（例如 64q/32kv）也被接受，按未注册的组走通用 kernel；开关关闭时与注册前一样被拒绝。

预期收益来自代码阅读和计数（路线图 serve R1，未在 GPU 上测量）：Qwen3-8B、BF16 KV、16 条 4K rollout 时每步注意力约 7–14 ms 降到约 5.5–6 ms，解码约 1.1–1.6 倍；在 30K 历史上追加 40 个 token 的一轮约 30–180 ms 降到 3–5 ms。

内存的四个方面：

- 分配：运行时没有新的分配调用。开关打开后，注意力 workspace 按已注册形状的公式预留，与其他已注册形状相同，而不是通用 kernel 的公式。引擎用 `gqa_attention_history_workspace_capacity_bytes` 规划（`family/impl/runtime/attention_workspace.h` 与 `layouts_impl.h`），开关打开后它对这些形状不再提前返回。下面的数字都是代码算术，未在 GPU 上核对；S 是 envelope 最大可见 key 处的固定分区数，默认分区表（Hopper 以外）下 4K 为 32、32K 为 64、128K 为 112。
  - 解码与验证（small-T 分支）：FP32 partial 约为 4·D·H_q·W·S·B 字节。通用 kernel 只在 `q_heads × 列数` 小于 2 × SM 数时才切分，B·W 较大时不需要 partial。Qwen3-8B（D=128，H_q=32）在 32K 上下文、16 条 lane 的解码约 17 MB，验证宽度 4 时约 67 MB。
  - 单序列的 prompt 规划（预填充、prompt 分块，batch 为 1、宽度跨过 7–63 列）多出两项，取二者中较大的一个，不相加：7–63 列 prompt 段的 tile partial（`exact_prompt_capacity`，tile 宽度与 lane 数由 `prompt_query_capacity` 按 32 MiB 封顶选出），Qwen3-8B 与 MHA 在 32K 上是 16 列一个 tile、约 17 MB，Qwen3-14B 是 8 列 × 3 个 lane、约 32 MB；以及 `gqa_attention_history_workspace_capacity_bytes` 为较短历史预留的区间载荷，min(32 MiB, (D+2)·H_q·S·4 × min(tiled_max, 128)) + 2 KiB，其中规划的最大宽度由 prompt kernel 接时 tiled_max 是 63，三个形状在 32K 上都到达 32 MiB 的上限，即 32 MiB + 2 KiB。开关关闭时这些形状的单序列规划只有通用 kernel 切分时的 partial（Hopper 上另有 FA3 的 scratch，两种设置相同）。
  - 以引擎启动时报告的内存摘要为准：在 GPU 上对解码规划和预填充规划各记录开关 0/1 两个值（见下文的 5090 检查）。
- 存活时间、峰值：运行时不变（workspace 预留在启动时确定）。
- 构建：每个 `X()` 行除了解码单元，还会让 `gqa_attention_prefill.cu` 与 `gqa_attention_decode.cu` 为该形状实例化一套 kernel；本机的编译时间与目标文件大小见下文“本机编译检查”。
- 吞吐：解码 tok/s，见下文的 5090 检查。

### 验证

无 GPU 时：`fork/dev test patches` 中的 `fork/patches/tests/native/test_gqa_fork_shapes.py` 从上游源码中截取 `supported_attention_shape`、`require_kv_heads`、`optimized_decode_shape`、`generic_takes`、`gqa_generic_attention_serves` 和 `dispatch_prompt_geometry` 的原文，与真实的注册表头文件和 fork 头文件一起用主机编译器编译成探针，在开关未设置、为 `0` 及其他值、为 `1` 时运行：注册表含这三个形状且 `(128, 8)` 的第一个匹配仍是 `Gqa128_16q8`；开关关闭时 32q8 与 40q8 的路线与未注册的组相同，MHA 与落在 (128, 32) 上的其他组被拒绝；打开时三个形状都被接受，BF16/e4m3 走注册路线、int8 不走；其他形状两种设置下接受与路线都相同。它还检查 `validate_cache` 与 `validate_batch_cache` 的 KV 检查和上游注册契约的豁免（按源码文本）、`csrc/src` 中注册表谓词与分发函数的全部调用点没有增减（上游新增调用点时失败，见 [sync.md](sync.md) 的 T16）、每个 `X()` 行在某个 CMake 源列表中恰好有一个解码单元、下面三个 ctest 条目的接线，以及本节写有开关与 GPU 检查命令。这些 kernel 与受影响的翻译单元已为 sm_120a 编译（见下文），没有在 GPU 上运行。

GPU 测试。上游的 `sinfer_gqa_attention_test` 只覆盖 32q/8kv（qwen3_8b 的几组用例，e4m3 缓存的参考对照是 `verify_fp8_wide_prompts` 中的三组：200 列的 prompt 和宽度 1、3 的行），不覆盖 40q/8kv 和 128 宽 MHA。`fork/native/tests/test-fork-gqa-shapes.cpp` 把上游的测试源文件原样编译进来（只把它的 `main` 改名），对三个形状跑同类用例：解码与验证宽度（追加 A1、读缓存 A3）、7–63 列与 64 列以上的 prompt、跨页和跨分区的历史、滑动窗口、带 mask 列与重排 table row 的 batch，以及 int8 的 batch 行（两种设置下都走通用 kernel），对照该文件的双精度参考（BF16 与 int8 缓存）。e4m3 缓存另有一组参考对照（`verify_fork_shape_fp8_against_reference`，仿照上游的 `verify_fp8_wide_prompts`）：用 `gqa_kv_append` 写入分散页上的 e4m3 缓存，按缓存中实际存放的 code 以双精度计算参考，宽度 1、3、6、17、66，历史约 2000 个 key，有无 300 的窗口，默认与 `--batch-invariant` 各一次（66 列再加 prompt kernel 的 FP8 query-key 积，参考同样舍入 query），界限与上游相同；另外 e4m3 的追加与读缓存逐位相同。仿照上游的 `verify_packed_prompt_invariance` 检查多 prompt 打包：开关打开时打包的输出和缓存与各段单独调用逐位相同，关闭时不打包。开关关闭时 MHA 不跑这些用例，而是检查它被拒绝：两种 workspace 规划、`gqa_kv_append` 和 `gqa_attention_cached` 都抛带“geometry”字样的 `std::invalid_argument`，也不打包。`fork_native.cmake` 把它构建为 `sinfer_gqa_fork_shapes_test`（与上游测试同目录，属于 `serve-tests`），并登记三个 ctest 条目：`sinfer_gqa_fork_shapes_test`（开关为 0）、`sinfer_gqa_fork_shapes_on_test` 与 `sinfer_gqa_attention_fork_shapes_on_test`（上游测试，开关为 1）。

### 本机编译检查

2026-10-31，4 vCPU 虚拟机，无 GPU，nvcc 13.1.115，GCC 13.3，`SUROGATE_SERVE_CUDA_ARCHS=120a`（只编 sm_120a；默认的 `89;90a;120a` 大约是三倍），与其他会话共用机器。在仓库外配置一个临时构建目录（`cmake -S csrc`，打开 `SUROGATE_BUILD_SERVE`、`SUROGATE_SERVE_TESTS` 与 `SUROGATE_SERVE_BENCH`），只编译受影响的翻译单元，之后删除。

| 翻译单元 | 注册前 | 注册后 |
|---|---|---|
| `gqa_attention_prefill.cu` | user 15 分 39 秒，17.32 MB | user 17 分 16 秒（+10%），18.92 MB（+9%） |
| `gqa_attention_decode.cu` | user 5.2 秒，136 KB | 约 7 秒，150 KB |
| `fork/native/serve/` 三个解码单元 | — | 各约 200 秒（3 个并行），4.35–4.59 MB |
| `wrapper/gqa_attention.cpp`、`gqa_attention_generic.cu`、`test_gqa_attention.cpp`、`test-fork-gqa-shapes.cpp` | | 编译通过 |

ptxas（`--resource-usage`）给新解码单元中 small-T kernel 的寄存器是 244–255，spill store 最多 80 B（40q8；32q8 为 76 B，32q32 为 40 B），上游已注册的 `Gqa128_32q4` 单元是 244–255 与 76 B。`fork_native.cmake` 的接线在该构建目录中确认：三个解码单元在 `sinfer_ops` 的编译命令中，`sinfer_gqa_fork_shapes_test` 属于 `serve-tests`，三个 ctest 条目带各自的环境变量。没有链接，也没有在 GPU 上运行。

同日第二轮（开关关闭时扣下 MHA 的 KV 对、加入 e4m3 参考用例之后；fork 头文件现在包含注册表头文件），同样的配置在一个新的临时构建目录中重新编译了 `wrapper/gqa_attention.cpp`、`gqa_attention_prefill.cu`（user 约 16 分钟，与另外两个单元并行）、三个 fork 解码单元、`test_gqa_attention.cpp` 与 `test-fork-gqa-shapes.cpp`，全部通过；`sinfer_gqa_attention_test` 的编译命令带 fork 头文件目录。同样没有链接，也没有在 GPU 上运行。

RTX 5090 上（`make serve-test-build` 的构建目录 `csrc/build-serve`，`SERVE_TEST_CUDA_ARCH=120a`）：

```bash
make serve-test-build
# 正确性：四个条目都应通过（上游测试开关关闭的一次就是它原有的条目）。
cd csrc/build-serve && ctest -R '^sinfer_gqa_(attention|attention_fork_shapes_on|fork_shapes|fork_shapes_on)_test$' --output-on-failure && cd -
# 等价的手动运行，每次都应打印 PASS：
csrc/build-serve/serve_tests/sinfer_gqa_attention_test
SUROGATE_SERVE_GQA_FORK_SHAPES=1 csrc/build-serve/serve_tests/sinfer_gqa_attention_test
SUROGATE_SERVE_GQA_FORK_SHAPES=0 csrc/build-serve/serve_tests/sinfer_gqa_fork_shapes_test
SUROGATE_SERVE_GQA_FORK_SHAPES=1 csrc/build-serve/serve_tests/sinfer_gqa_fork_shapes_test

# 速度：同一构建，只切换开关；锁定或记录 SM 时钟，每组至少 3 次，冷缓存。
# B>1 时 bench 只接受 W<=16，所以解码行与 40 token 的一轮分两条命令。
cmake -S csrc -B csrc/build-serve -DSUROGATE_SERVE_BENCH=ON
cmake --build csrc/build-serve --target sinfer_causal_softmax_attention_bench
B=csrc/build-serve/serve_bench/sinfer_causal_softmax_attention_bench
for s in 0 1; do
  SUROGATE_SERVE_GQA_FORK_SHAPES=$s $B --entry append --geometry d128-h32-kv8 --kv-dtype bf16 \
    --tokens 1 --batch 1,16,32 --context 4096,32768 --execution graph --cache cold \
    --csv-out gqa_fork_shapes_decode_$s.csv
  SUROGATE_SERVE_GQA_FORK_SHAPES=$s $B --entry append --geometry d128-h32-kv8 --kv-dtype bf16 \
    --tokens 40 --batch 1 --context 32768 --execution graph --cache cold \
    --csv-out gqa_fork_shapes_turn_$s.csv
  # int8 留在通用 kernel：两种设置的时间应在噪声内相同。
  SUROGATE_SERVE_GQA_FORK_SHAPES=$s $B --entry append --geometry d128-h32-kv8 --kv-dtype int8 \
    --tokens 1 --batch 16 --context 4096 --execution graph --cache cold \
    --csv-out gqa_fork_shapes_int8_$s.csv
done
```

bench 只有 32q/8kv 这一个 128 宽的组（`d128-h32-kv8`）；40q/8kv 与 MHA 的速度在端到端运行中测量。在同一张卡上还应记录：

- ncu 对 `gqa_generic_split_kernel` 与 small-T kernel 的 `lts__t_sectors_srcunit_tex.sum`（相对于 KV 本身的字节数，预期由约 4 倍降到约 1 倍）、`dram__bytes_read.sum`、`smsp__pcsamp_warps_issue_stalled_long_scoreboard` 的采样占比和 `sm__pipe_tensor_op_hmma_cycles_active`。
- 端到端：Qwen3-8B，16 条并发 4K rollout，开关 0/1 各一次，记录解码 tok/s、nsys 中注意力 kernel 的时间占比，以及 rollout 与 trainer 的平均 |Δ logprob|；Qwen3-14B 做一次开关 0/1 的解码 tok/s，一个 128 宽 MHA 模型在开关 1 下做一次（开关 0 时它应在启动时被拒绝）。
- 内存：Qwen3-8B 与 Qwen3-14B 在 32K 上下文下，开关 0/1 各启动一次，记录引擎启动时报告的内存摘要中解码规划（16 条 lane，以及验证宽度 4）和预填充规划的注意力 workspace，与上文“分配”中的估计对照。
- 成功标准（路线图 R1）：16 × 4K、BF16 KV 下解码 tok/s ≥ 1.15 倍；L2 到 SM 的 sector ≤ KV 本身的 1.3 倍；30K 历史上 40 token 一轮的注意力 ≤ 10 ms；int8 KV 照常服务。

## 冻结权重的 FP8 操作数

ledger T34–T37，路线图 train-native #8 与 #10。四个开关都默认关闭，每个进程只读一次；不设或设为 `0` 时走上游的路径，打开任意一个时 stderr 有一行 `[fork fp8 frozen weights] amax=… tiers=… resolve_skip=… direct=…`。代码在 `fork/native/src/fp8_frozen_weights.cpp`（amax 存储与操作数构建）、`fork/native/src/fp8_frozen_direct.cu`（T37 的 kernel，设备代码在 `fork/native/include/surogate_fork/fp8_frozen_direct_kernels.cuh`）和 `fork/native/src/fp8_frozen_dispatch.cpp`（`CompiledExecutor` 的三个成员，`matmul.cpp` 只保留调用点）；决定逻辑是 `fork/native/include/surogate_fork/fp8_frozen_policy.h` 中的纯函数。

### 改了什么

fp8-hybrid 下，一个冻结权重（LoRA/QLoRA 的 base、冻结的 head）在 FP8 权重缓存里没有图像时，`FP8HybridRecipe` 每次调用都现场量化它：前向和重计算回放各做一次 abs_max 加量化（每参数读 2+2、写 1 字节，下面记作 5 B/param），dgrad 做 abs_max、量化到 (N,K) 临时张量、`transpose()` 到 (K,N) 临时张量、再 D2D 拷贝一次比例（7 B/param，两个权重大小的临时张量同时存在）。`fp8_weight_cache: auto` 要同时放下前向与 W^T 两份图像外加 max(2 GiB, 显存/10) 的余量，Qwen3-8B 约需 13.9 GB，在 32 GB 的卡上通常放不下，于是一份也不缓存。QLoRA 还要先把存储格式反量化成 BF16（4 个缓冲的池，每层的前向和它的重计算回放各反量化一次该层的权重），而缓存命中时这份 BF16 根本不用。

| topic | 开关 | 做法 |
|---|---|---|
| T34 | `SUROGATE_FORK_FP8_FROZEN_AMAX=1` | 每个冻结权重的 amax 在第一次 eager 访问时用 recipe 自己的 abs_max kernel 算一次，存成一个设备 float；之后前向用它直接 `quantize_with_abs_max`，dgrad 用它一次 `quantize_and_transpose_with_abs_max` 写出 (K,N) 图像（上游 W^T 缓存用的同一个 kernel）。每遍 3 B/param，dgrad 只占一个临时张量 |
| T35 | `SUROGATE_FORK_FP8_CACHE_TIERS=1` | `fp8_weight_cache: auto` 放不下全部时不再一份不缓存：在“空闲显存减上游同样的余量”内先缓存前向图像、再缓存 W^T 图像，各自从大到小（MLP 权重先），放不下的跳过；stderr 打印 `[fp8 weight cache] tiered: forward X of Y MiB, W^T Z of Y MiB`。没有 W^T 图像的非方阵权重的 dgrad 改用前向图像，recipe 已有的 (N,K) 分支每次转置（2 B/param）；方阵权重（如 o_proj）不这样做，见“数值” |
| T36 | `SUROGATE_FORK_QLORA_RESOLVE_SKIP=1` | QLoRA 权重的 FP8 图像已缓存时不再反量化它：matmul 绑定参数的模板（形状与类型，无数据），GEMM 读的仍是同一份缓存图像 |
| T37 | `SUROGATE_FORK_QLORA_DIRECT_FP8=1` | 没有缓存图像的 QLoRA 权重（FP8 per-block，块 64/128/256；BnB NF4，有无 double quant）从存储格式直接写成 E4M3 图像（(N,K) 或 (K,N)），用缓存的 amax，不经过 BF16：s+1 B/param（s 是每参数的存储字节） |

T34 与 T37 的图像通过 `ctx.cached_weight` 交给 recipe，recipe 原有的缓存分支不变；正在被捕获的 matmul 如果还没经过第一次 eager 访问，这个权重在图中走上游的路径。T36、T37 跳过反量化之前，`fork_fp8_forward_decision` / `fork_fp8_dgrad_decision` 按 recipe 的进入条件（`fp8_hybrid_recipe.cpp` 的 descriptor 判断、`dispatch_matmul_backward` 的 recipe 入口与 E5M2 缓冲）确认 recipe 会走 FP8 GEMM 并读图像；最后没有拿到图像时调用点照上游解析权重。唯一剩下会读 BF16 权重的是 cuBLASLt 拒绝 FP8 前向 GEMM 后的 BF16 回退：这时 recipe 抛出异常并提示关掉 T36/T37，而不是用空指针算。有效性规则与上游只量化一次的 FP8 权重缓存相同（那个缓存也从不失效）：不可训练的权重在整个运行中不变。

### 数值

四项都应与上游逐位相同，理由与证据：

- T34：冻结权重每次的 amax 相同（同一个 kernel、同一份输入，max 与顺序无关），量化 kernel 也相同；融合的量化转置与“量化后转置、拷贝比例”逐元素是同一个表达式 `cvt(scale * x)`，转置只搬字节。CPU 测试把上游的两个量化 kernel 与 `apply_and_transpose_helper` 从源码截出、在主机上逐线程运行，四种形状、power-of-two 比例开关两种设置下字节与比例都相同。
- T35：缓存图像就是现场量化得到的图像；dgrad 用前向图像时 recipe 的转置与比例拷贝与它现场量化后的步骤相同。recipe 只按形状区分缓存图像：(K,N) 当作 W^T 直接用（先判断），(N,K) 当作 W 每次转置。方阵权重的 (N,K) 前向图像两种形状都对得上，会被当成 W^T 而不转置，dgrad 就算成 W·dout 而不是 W^T·dout。所以 matmul.cpp 只把非方阵权重的前向图像交给 dgrad（`forward_image_serves_dgrad`），方阵权重没有 W^T 图像时走 dgrad 的其他来源（T34/T37 的 (K,N) 图像，或上游的现场量化）；`decide_dgrad` 对它也不因前向图像而跳过解析。主机检查 `recipe_dgrad_layout` 按 recipe 的形状判断（Python 测试 pin 住这两行）检查每种来源都得到 W^T·dout，包括 8B 计划在 10 GiB 预算下的 36 个 o_proj（这个计划给它们都没有留 W^T 图像）。GraphExecutor 自己的前向与反向 graph 捕获分支（评估的前向，或训练退回执行器内部 graph 时）在上游不问决定就建立全部块图像，所以 `fp8_weight_cache: off`、或 Auto 没放下时，第一次评估的前向捕获照样占去 8B 的 3.1–6.5 GiB。`SUROGATE_FORK_FP8_CACHE_STRICT=1`（默认关；T35 的分层打开时自动成立；T93 与 T100 在第一次探测之前自动设上，用户设过的值不动）让两个捕获分支与即时分支一样先问 `fp8_weight_cache_enabled()`：决定不缓存时 matmul 找不到缓存条目、即时量化（训练的整步捕获一直这样运行），图像与缓存的相同，结果不变，省下这些显存，但这些 graph 里每次都要量化，可能更慢，所以不设开关时保持上游；速度待 RTX 5090 实测。
- T36：GEMM 读的是同一份缓存图像，只是少做一次没人读的反量化。
- T37：每个元素先按上游反量化 kernel 的表达式算出值并舍入到 BF16（`fork/native/include/surogate_fork/fp8_frozen_arith.h` 逐条照抄，CPU 测试 pin 住上游的这些行），再用上游量化器的比例与转换。CPU 测试把上游的反量化 kernel（per-block 的向量化 kernel；NF4 与 double quant NF4 的向量化与简单 kernel）和量化 kernel 截出、在主机上运行，与 fork 的两个 kernel 逐字节比较：FP8 per-block 5 种形状（含 7×13 这种不整齐的）、NF4 与 double quant NF4 各 4 种，(N,K) 与 (K,N) 图像、比例全部相同；把 fork kernel 改错一处（去掉 BF16 舍入、交换半字节、转置下标、double quant 的 128 改 127）或把上游融合 kernel 的比例减半，相应的检查都失败。nvcc 默认把 `a*b+c` 收缩成 FMA，double quant 的 absmax 表达式因此依赖两边被同样收缩（主机检查按不收缩编译两边）：本机用 nvcc 13.5 为 sm_120a 编译 `bnb_quant.cu` 与 `fp8_frozen_direct.cu` 后用 `cuobjdump -sass` 查看，两边都是 `FADD …, -128` 接 `FFMA`。此外 `Store::prepare` 在卡上对每个权重第一次访问时把两份直接图像与反量化再量化的图像逐字节比较（两个权重大小的 `cudaMalloc` 缓冲，不占 DSL stack，同步一次），不同的权重保留反量化路径并在 stderr 打印 `[fork fp8 direct] <权重> …: N of M bytes differ…`。

### 为什么默认关闭

结果相同，但四项都没有在 GPU 上测过，而且各有可能的代价：T34 用一个融合 kernel 换掉“量化 + 转置”两个 kernel，它的速度没测过，另外每个冻结权重多一个常驻的设备 float（1024 个一组分配）；T35 把空闲显存中余量以外的部分变成常驻的 FP8 图像，可能挤掉别的用途；T36 打开后 BF16 回退不可用；T37 的 kernel 是简单的 grid-stride 与 8×8 分块循环，速度未知，第一次访问每个权重同步一次。

### 估计（未测量）

以下是按字节数推算的估计，不是测量结果。D8 指 Qwen3-8B LoRA，rank 16，全部线性层，seq 2048，B=2，GA=4，打包；块内可量化权重约 6.95e9 参数（qkv 6144×4096、out 4096×4096、gate+up 24576×4096、down 4096×12288，36 层）。

| 配置 | 上游每 micro-step 的权重量化流量 | 开关后 | 路线图的时间估计 |
|---|---|---|---|
| D8 FP8，auto 缓存放不下 | 前向 5 + 回放 5 + dgrad 7 = 17 B/param，约 118 GB | T34：3+3+3 = 9 B/param；T35 全部前向图像（约 6.5 GiB）：约 0+0+2.4 B/param（非方阵 2；方阵的 o_proj 约占 8.7% 的参数，没有 W^T 图像时 dgrad 仍是 7，开 T34 时是 3） | (A) −37 ms，(B) −70 ms（759 ms 的步） |
| D8 QoFP8 / QoNF4，FP8 缓存已填好 | 前向与回放各反量化一次：2(s+2) B/param | T36：0 | −23–28 ms |
| D8 QoFP8 / QoNF4，无缓存 | 前向与回放各 (s+2)+5，dgrad 7（回放后池中命中） | T34+T37：前向与回放各 s+1，dgrad s+1 | −75–80 ms（路线图对“无缓存”的估计，含 T34） |

0.6B 一类小模型的权重放得进 96 MB 的 L2，按 DRAM 字节推算的收益可能高估约 10 倍（路线图 §0）。只开 T36 而 W^T 未缓存、也不开 T34/T37 时，前向不再反量化，dgrad 就不再能在池中命中回放留下的 BF16，于是改由 dgrad 反量化：每层仍省一次反量化。

### 在 RTX 5090 上测量

都未做。用同一个构建，每组只切换开关，每个设置至少跑 2 次（先确认不开开关的两次结果彼此逐位相同；不相同时下面的“逐位相同”改为“在两次基线的差异之内”）。`benchmarks/benchmark_sft.sh MODEL RECIPE` 用 `examples/sft/qwen3/qwen3-lora-<recipe>.yaml` 并替换模型；要改 `fp8_weight_cache` 时复制该配置自己改。

```bash
# 基线与 T34（D8 FP8；先看 auto 的决定，路线图 Z6）
benchmarks/benchmark_sft.sh Qwen/Qwen3-8B fp8 2>&1 | tee d8-base.log
SUROGATE_FORK_FP8_FROZEN_AMAX=1 benchmarks/benchmark_sft.sh Qwen/Qwen3-8B fp8 2>&1 | tee d8-t34.log
grep -h "fp8 weight cache\|fork fp8" d8-*.log
# T35，以及 T35+T34
SUROGATE_FORK_FP8_CACHE_TIERS=1 benchmarks/benchmark_sft.sh Qwen/Qwen3-8B fp8 2>&1 | tee d8-t35.log
SUROGATE_FORK_FP8_CACHE_TIERS=1 SUROGATE_FORK_FP8_FROZEN_AMAX=1 benchmarks/benchmark_sft.sh Qwen/Qwen3-8B fp8 2>&1 | tee d8-t35-t34.log
# QLoRA：T36 要有缓存图像（配置里 fp8_weight_cache: on，或 T35），T37 在无缓存时起作用
for r in qfp8 qbnb; do
  benchmarks/benchmark_sft.sh Qwen/Qwen3-8B $r 2>&1 | tee d8-$r-base.log
  SUROGATE_FORK_QLORA_RESOLVE_SKIP=1 SUROGATE_FORK_FP8_CACHE_TIERS=1 benchmarks/benchmark_sft.sh Qwen/Qwen3-8B $r 2>&1 | tee d8-$r-t36.log
  SUROGATE_FORK_QLORA_DIRECT_FP8=1 SUROGATE_FORK_FP8_FROZEN_AMAX=1 benchmarks/benchmark_sft.sh Qwen/Qwen3-8B $r 2>&1 | tee d8-$r-t37.log
done
# kernel 统计：每个设置跑一次 nsys，取预热之后的一段
nsys profile --delay 120 --duration 20 -o d8-t34 env SUROGATE_FORK_FP8_FROZEN_AMAX=1 benchmarks/benchmark_sft.sh Qwen/Qwen3-8B fp8
nsys stats --report cuda_gpu_kern_sum d8-t34.nsys-rep | grep -E \
  "reduce_abs_max_kernel|quantize_with_abs_max_kernel|quantize_and_transpose_with_abs_max_kernel|transpose_kernel|dequantize_per_block_vec_kernel|kDequantizeBnBNF4|direct_rowmajor_kernel|direct_transposed_kernel|count_diff_kernel"
```

读什么、什么结果算确认：

- 结果：每组前 100 步的 loss 与梯度范数和基线逐位相同（日志打印的全部位数）。T37 的日志中没有 `[fork fp8 direct] … differ` 行；如果有，记下权重名与格式，那些权重走的是反量化路径，结果仍应相同。开 T34 或 T37 时，进程结束时 stderr 有一行 `[fork fp8 frozen] amax store: N weights; direct images checked for C, (N,K) matched A, (K,N) matched B`：开 T37 的 QLoRA 运行中 A 与 B 应等于 C。T36 的日志中没有 “the FP8 GEMM failed and the BF16 weight was not resolved”。
- T34：nsys 中每个 micro-step 的 `reduce_abs_max_kernel<bf16>` 次数减少约“未缓存的冻结权重数 × 3”（前向、回放、dgrad），`transpose_kernel` 中权重大小的那部分消失，`quantize_and_transpose_with_abs_max_kernel` 出现；步时间至少 −25 ms/micro-step（路线图 #8 (A) 的成功标准）。没有变化或变慢时，比较 `quantize_and_transpose_with_abs_max_kernel` 与它替换掉的 `quantize_with_abs_max_kernel` + `transpose_kernel` 的总时间。
- T35：`[fp8 weight cache] tiered:` 一行给出缓存了多少；allocator 峰值（`debug_memory_breakdown`）大约多出前向那部分；缓存覆盖的权重不再有前向量化 kernel，非方阵权重的 dgrad 只剩 `transpose_kernel`，没有 W^T 图像的方阵权重（o_proj）的 dgrad 仍有现场量化；loss 与梯度范数逐位相同正是检查方阵权重的 dgrad 没有用错图像的那一项；1000 步内不 OOM；步时间至少 −50 ms/micro-step（#8 (B)）。
- T36：QLoRA 配置中 `dequantize_per_block_vec_kernel`（QoFP8）或 `kDequantizeBnBNF4*`（QoNF4）的次数降到约 0（W^T 也缓存时）或减半；步时间至少 −15 ms/micro-step（#10）。
- T37：预热后反量化 kernel 次数降到约 0，`direct_rowmajor_kernel` 与 `direct_transposed_kernel` 出现，`count_diff_kernel` 只在第一步出现；无缓存时步时间至少 −50 ms/micro-step（#10）；第一步的耗时增加（逐权重同步）记下来。
- 所有项：DSL stack 高水位与 allocator 峰值不应变大（T34/T37 的 dgrad 只占一个临时张量，上游占两个），T35 除外。

本机（无 GPU）做过的：受影响的翻译单元按 `surogate-common` 的编译参数编译通过（`matmul.cpp`、`graph_executor_weight_cache.cpp`、`fp8_hybrid_recipe.cpp`、三个 fork 源文件，`.cu` 用 nvcc 13.5 的 sm_120a），`fork/dev test patches` 中的 `test_fp8_frozen_weights.py` 通过。这个测试也覆盖 `fp8_frozen_dispatch.cpp` 收集决策输入的部分：输入怎样组合（`forward_facts` / `dgrad_facts`，在策略头文件中）由主机检查 `facts_forward`、`facts_dgrad` 对照上游条件穷举检查，每一处读取由 `test_the_dispatch_reads_are_pinned` 逐行 pin 住；把“不可训练”改成“总是冻结”、去掉方阵判断或去掉 matmul.cpp 中的方阵保护，都有检查失败。

## 实验训练器：融合的随机舍入更新与 GA 窗口打包

两项都在 fork 自有的实验训练器 `fork/experimental` 中，不改上游文件，没有 ledger topic；用法与数值约定见 [experimental/docs/training.md](../experimental/docs/training.md#fused-stochastic-rounding-kernels)。两个开关都是 `TrainConfig` 的字段、都进入 resume 契约（`contract.py` 的 `LEGACY_VALUES`，旧值 `reference` 与 `none`，旧 checkpoint 的指纹不变），默认关闭：结果与旧行为不逐位相同，速度也还没有在显卡上测过。

### 融合的随机舍入更新（`optimizer_kernels: triton`，python-rl R1）

`rank_scaled` 在 BF16 参数、`stochastic_rounding: true` 时，参考路径每个 2^20 元素的块发十几个 PyTorch 操作，每个参数每步新建一个 `torch.Generator`。`optimizer_kernels: triton` 用 `fork/experimental/src/surogate/experimental/train/triton_optim.py` 的 Triton kernel 做同一个更新：向量（以及 rank 不小于较小维的矩阵）每个参数 1 次 launch；投影矩阵（批量 MoE 参数中的每个专家都算）每个参数 3 次：读一遍梯度同时得到 split-K 的部分 sketch 和有效支撑需要的三个和，每个矩阵一个 program 做 sketch 的 Adam 并把缩放因子写进设备缓冲，最后一次做 `p ← SR(decay·p − lr·factor·G)`。主机端只有缓冲分配（每个矩阵 5 次 `torch.empty`），没有 `.item()`。其他参数（FP32、关闭随机舍入）两种模式都走参考路径，逐位相同。

数值：不逐位相同，原因有两个。（1）舍入噪声来自 `counter_rounding.py` 的计数器式 Philox4x32-10（key 是参数种子，计数器是更新步与元素的扁平下标，每次调用给 4 个元素各 16 位），不再来自 `torch.Generator`；舍入规则不变。（2）sketch、范数与支撑和的求和顺序不同，编译后的 kernel 还可能把乘加合成 FMA：矩与缩放因子在 FP32 舍入范围内一致。CPU 测试（`fork/experimental/tests/test_counter_rounding.py`、`test_fused_optimizer.py`，`fork/dev test experimental`；后者在没有 `triton` 包时跳过）的结论：Philox 与 Random123 的三组已知答案一致；kernel 在 Triton 解释器中与 PyTorch 写的同一随机流逐位相同（含 2^32 以上的计数器字、NaN/无穷/饱和），给定 kernel 的因子时更新后的权重也逐位相同；矩与 float64 公式的相对误差在 1e-5 以内（加上 FP32 求和的误差界，sketch 和接近抵消的元素用它判断），缩放因子在 2e-5 以内，右侧与左侧都有 split-K 的形状（右侧 3、9、4 个 split，左侧 10 个；Qwen3 的 q/k/v/o 与 down 投影走右侧 split-K）；向上舍入的概率等于被丢弃的分数（5 个标准差的二项检验，两种符号、5 个分数），均值无偏；相邻元素、相邻步、相邻参数之间的舍入相关在 5/√n 以内；改 block 大小与 split 数不改变噪声；checkpoint 恢复后继续同一随机流。把右侧 split-K 的列起点或支撑和的槽位写错的两个变异体都会让这些测试失败。kernel 在参数所在的设备上 launch（Triton 用当前设备与当前流，`triton_optim` 先把参数的设备设为当前设备）。配置校验在加载模型之前拒绝 `triton` 与 `device: cpu`、`projection_rank` 大于 32、以及缺少 `dtype: bfloat16` 或 `stochastic_rounding: true`（那时开关什么也不改，只改 resume 指纹）的组合。

参考路径的一处小改动（没有开关）：`weight_decay` 为 0 时不再对每个 FP32 块做 `mul_(1.0)`。FP32 中 x × 1.0 = x，结果逐位相同（`test_counter_rounding.py` 连同 ±0、无穷、NaN、饱和值逐位比较新旧写法，并确认少了这次 `aten.mul_`），每个 2^20 元素的块少一次逐元素 kernel，不可能变慢，所以直接生效。

本机测量（4 核 CPU 虚拟机，torch 2.11.0+cpu，Triton 3.6.0 解释器；不是 GPU 结果）：`OMP_NUM_THREADS=1 python fork/experimental/bench/optimizer_step.py --model qwen3-8b --shrink 64 --kernels both --device cpu --steps 1` 对 Qwen3-8B 的参数结构（399 个张量：145 个向量、254 个矩阵）数出 triton 模式每步 907 次 launch（145 × 1 + 254 × 3），PyTorch 计算操作 0 个；同一缩小结构上参考路径是 19,917 个计算操作。完整尺寸（`OMP_NUM_THREADS=2 python fork/experimental/bench/optimizer_step.py --model qwen3-8b --kernels reference --device cpu --steps 0`，8,190,735,360 个参数）的参考路径每步分派 342,817 个 PyTorch 操作，其中 236,003 个是计算操作（不计分配与视图；最多的是 `add_` 47,996、`_to_copy` 47,742、`mul` 16,531、`linalg_vector_norm` 16,132），两个 151,936 × 4096 的矩阵各占 17,261 个。分派数不等于 CUDA kernel 数（路线图按 kernel 估计的是约 16.4 万），显卡上的 kernel 数由下面第 2 步的 `kernels` 给出。CPU 上的耗时没有意义（解释器），不作为加速依据。没有 GPU 也能做的编译检查：`python fork/experimental/bench/optimizer_step.py --compile-sm120`（`test_fused_optimizer.py` 也跑它）用 Triton 3.6 为 sm_120 编译 Qwen3 形状会选到的全部 18 个变体，本机全部通过；CUDA 13.5 的 `cuobjdump` 显示每个变体 38–128 个寄存器、没有 stack 与 local 内存（第一版 rank 1 的左 sketch 用 64×64 的块时有 8 字节 stack，已缩小为 32×64）。

5090 检查（未做）：

0. 环境（R1 与 R7 的所有检查都用它）。`fork/dev` 默认装 CPU 版 torch（`torch==2.11.0+cpu`），`requirements-ci.txt` 也没有 `triton`，在那样的环境里融合 kernel 的测试整体跳过、CUDA 测试也跳过，"没有失败"不说明任何事。在显卡主机上先删掉 `fork/.venv-experimental`，之后每次调用 `fork/dev` 都带 `FORK_TORCH_INDEX=pypi`（PyPI 的 Linux 版 torch 2.11.0 带 CUDA 并依赖 `triton`）：已有的 `2.11.0+cpu` 满足 `==2.11.0`，uv 不会替换它；反过来，不带这个变量调用 `fork/dev` 会把 CUDA 版换回 CPU 版。建好后确认：`fork/.venv-experimental/bin/python -c "import torch, triton; print(torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_arch_list(), triton.__version__)"` 显示 `True` 且列表里有 `sm_120`。下面的 `python` 都指 `fork/.venv-experimental/bin/python`，`fork/dev exp-train` 用的也是它。
1. 编译后的 kernel 与独立公式一致：`python fork/experimental/bench/optimizer_step.py --check`。每个形状一行，跑两步；每行要有 `"ok": true`，退出码 0。每行比较三件事：FP32 矩与 float64 公式（`moment_excess` ≤ 0：相对 1e-5 加上 FP32 sketch 和的误差界）、每个矩阵的缩放因子与 float64 公式（`factor_excess` ≤ 0：相对 1e-4；向量为 null）、给定 kernel 的因子时 BF16 权重与计数器舍入预言机（`max_bf16_steps` 至多 1、`fraction_differing` 小于 1e-3：FMA 只可能让个别元素差一个 BF16 步）。形状包括 Qwen3 的 k/v 投影 1024 × 4096（右侧 split-K，rank 1 与 rank 8）、它的转置 4096 × 1024（左侧 split-K）和 rank 32 的 512 × 2048；每行的 `side` 与 `splits` 说明走的是哪条路径，标为 split-K 的形状没有被切分时该行也判失败。再按节点运行 GPU 上的三项测试并要求都是 `passed`（不是 skipped）：`cd fork/experimental && ../.venv-experimental/bin/python -m pytest -rs -v tests/test_fused_optimizer.py::test_cuda_kernels_reproduce_the_oracle tests/test_counter_rounding.py::test_triton_is_installed_where_cuda_is tests/test_window_packing.py::test_cuda_varlen_kernel_matches_per_document_sdpa`。
2. 微基准：`python fork/experimental/bench/optimizer_step.py --model qwen3-8b --kernels both --steps 10 --json r1-8b.json`，再用 `--model qwen3-4b` 跑一次。读每个模式的 `kernels`（torch.profiler 数到的 CUDA kernel 与内存操作）、`seconds`（CUDA event，整模型一步）、`peak_extra_bytes`、`allocated_bytes`。成立：8B 上 triton 的 `seconds` ≤ 0.060、`kernels` ≤ 5000、`peak_extra_bytes` 不高于 reference、`allocated_bytes` 远小于 reference；不成立：`reference_seconds_over_triton_seconds` < 2。
3. 端到端 W-EXP-OIB-8B：把 `fork/experimental/examples/5090-oib.yaml` 复制两份，`model` 改为不 tie 的 Qwen3-8B，`max_sequence_length: 1024`，一份加 `optimizer_kernels: triton`；每份 `fork/dev exp-train <配置>` 跑 60 步、3 次。读 `metrics.jsonl` 第 11 步起 `step_seconds` 与 `valid_tokens_per_second` 的中位数，以及 `peak_cuda_bytes`。成立：步时间至少快 2.3 倍（路线图估计 2.7–3.7 倍，为估计值），峰值不升高。`nsys profile` 一步：反向期间的 GPU 空闲间隙应基本消失。
4. 收敛：两份配置各跑 200 步，再用 reference 换一个 `seed` 跑一次作为噪声带；triton 的 loss 曲线应落在两条 reference 曲线之间的差异范围内。结果作为记录，不作为阻断条件。

### GA 窗口打包（`packing: window`，python-rl R7）

不打包时每个 microbatch 行是一个补齐的文档，短文档的数据每个优化器步要跑 `gradient_accumulation_steps × ⌈1/batch_size⌉` 次小的前向与反向，每次还有三次阻塞的 pageable 拷贝和 transformers 掩码检查里的一次主机读。`packing: window` 用 `fork/experimental/src/surogate/experimental/train/packing.py` 在一个累积窗口内做 first-fit decreasing 装箱（箱容量 `max_sequence_length`），每 `batch_size` 个箱拼成一行、不补齐，`position_ids` 按文档重置，`varlen_attention.py` 注册的 `surogate_varlen` 只在文档内做因果注意力（CUDA 的 BF16 下是 PyTorch 的 FlashAttention varlen kernel，CPU 上与 FP32 权重时逐文档调用 SDPA），每个文档首 token 的标签设为 −100。读到的文档、resume 游标与每步的监督 token 数都不变（引擎检查后者）；打包行从锁页内存非阻塞拷贝，不传注意力掩码。

`surogate_varlen` 只实现文档内的普通因果注意力。会被它改掉的注意力在建模型时和每次注意力调用时都会被拒绝，而不是悄悄丢掉：比 `max_sequence_length` 窄的滑动窗口（Mistral 的 `sliding_window`、Qwen2/Qwen3 的 `use_sliding_window`、Gemma2/Gemma3 的滑动层）、注意力 logit softcapping（Gemma2）、attention sink、position bias、非因果注意力、full 与 sliding 以外的注意力类型、非零的 `attention_dropout`。不拒绝时这类模型会悄悄训练另一个目标（tiny FP32 模型上 loss 相对差约 2e-3）。不窄于 `max_sequence_length` 的滑动窗口什么也不遮，照常接受；最终 logit 的 softcapping 逐 token 作用，与打包无关。

数值：与不打包相比只差浮点求和顺序（microbatch 数、注意力 kernel 不同），不逐位相同。CPU 测试 `fork/experimental/tests/test_window_packing.py`：tiny Llama（GQA）与 tiny Qwen3（q/k norm）上，FP32 中每个文档的 loss（rtol 1e-5）与每个梯度（rtol 1e-4、atol 1e-6）与不打包的窗口一致；transformers 没有为打包行构造掩码；训练器每步 loss 的相对差在 1e-5 以内、监督 token 数相同。把注意力换成整行因果（跨文档泄漏）时该测试失败。

本机测量（同一台 CPU 虚拟机，不是 GPU 结果）：`OMP_NUM_THREADS=1 python fork/experimental/bench/window_packing.py --mean 300 --documents 600 --seq 1024 --batch 1 --ga 8 --steps 12`（两层 tiny Qwen3，FP32）每步 microbatch 从 8 降到平均 3.17，最后一步 loss 6.250979 与 6.250978；CPU 上打包反而慢（`window_over_none_tokens_per_second` 0.80：CPU 不受 launch 限制，CPU 的注意力是逐文档的 Python 循环）。这只说明流程与数值，不说明显卡上的速度。

5090 检查（未做）：

环境同上面 R1 的第 0 步。

1. 先看数据：`python fork/experimental/bench/window_packing.py --data <token JSONL> --model <Qwen3-4B 目录> --device cuda --dtype bfloat16 --seq 2048 --batch 1 --ga 8 --steps 30 --gradient-checkpointing` 的第一行给出长度分位数和短文档的 token 占比；随后两行是两种模式的 `valid_tokens_per_second_median`、`microbatches_mean` 与 `peak_cuda_bytes_max`。峰值的参照另跑一次：同样的命令把 `--data <token JSONL>` 换成 `--mean 2048 --spread 0 --documents 400 --out full2048`（每个文档正好 2048 token，一个 microbatch 就是一整行；数据留在 `full2048/documents.jsonl`），读 `none` 行的 `peak_cuda_bytes_max`，这是这个 bench 配置的整行峰值；打包行的 `peak_cuda_bytes_max` 不应高于它的 1.05 倍。
2. 真实负载 W-EXP-LoRA：`fork/experimental/examples/5090-lora.yaml` 复制两份，一份加 `packing: window`，`train_jsonl` 指向同一份数据，各跑 60 步、3 次；读 `metrics.jsonl` 第 3 步起的 `valid_tokens_per_second` 中位数、`microbatches` 与 `peak_cuda_bytes`。成立：平均长度 ≤ 600 token 的数据上至少 1.3 倍（路线图估计 1.3–2 倍，为估计值）；`peak_cuda_bytes` 不高于整行峰值的 1.05 倍（整行峰值：同一份 LoRA 配置不打包、`train_jsonl` 换成第 1 步的 `full2048/documents.jsonl`，跑 5 步的最大 `peak_cuda_bytes`）；每步 loss 在 BF16 噪声内（两次不打包运行之间的差作噪声带）；长文档数据上应约为 1 倍。预期（估计，未测）：短文档数据上打包的峰值高于不打包时，因为一个 microbatch 的峰值随它的 token 数增长（主要是 `[token, 151936]` 的 logits 和它的 FP32 副本：Qwen3-4B、2048 token 的一行约 1.24 GB，300 token 的不打包 microbatch 约 0.18 GB）；打包把它推到整行的水平，不会更高。所以"不高于不打包"不是判据。
3. `nsys profile` 两种模式各一步：`nsys stats -r cuda_api_sum` 中每步的 `cudaStreamSynchronize` 次数应随 microbatch 数下降，microbatch 之间的 SM 空闲应缩短。
4. 按节点运行 `test_window_packing.py::test_cuda_varlen_kernel_matches_per_document_sdpa`（varlen kernel 与逐文档 SDPA 的前向与梯度，BF16 容差），命令见 R1 的第 1 步；结果必须是 `passed`，`-rs` 列出的 skipped 说明环境不对（第 0 步）。GQA：`varlen_attention.py` 在调用 varlen kernel 前复制 key/value 头。另做一次把复制去掉的本地试验（FA2 本身支持 GQA，但 `varlen_attn` 是否接受较少的 key/value 头未验证），比较输出与梯度后再决定是否去掉；去掉能省的只有这次复制。

## 服务端 NVFP4 通用形状的单 token GEMV（ledger T46）

ledger T46，开关 `SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED=1`，默认关闭；路线图 serve R2。

通用 NVFP4 形状（不在五个注册几何和 hidden-2560 家族之内的形状，`nvfp4_config.h` 的 `is_nvfp4_generic_problem`）没有自己的 A16 kernel。上游的 `linear` 在一个 token 时已经让它们走通用 K 的解码 GEMV（`nvfp4_dispatch.cpp`，上游开关 `SUROGATE_NVFP4_GENERIC_GEMV`，默认开启），但三个融合 op 不走：`linear_add`（o 与 down，带残差加法）、`attn_input_proj`（一个 q|k|gate|v 父矩阵）和 `gdn_input_proj`（一个 qkv|z 父矩阵）先把激活量化为 NVFP4，再经 `nvfp4_cublaslt_gemm` 做 W4A4 GEMM；4096 行及以上时它选 256×128 的 CUTLASS tile（`nvfp4_cutlass_tile_for`），一个 token 占一个 256 行的 tile，4096 行的权重只有 32 个 CTA（tile 的 128 边沿权重行）。在 Qwen3.5-9B 上受影响的是 o（4096×4096）、down（4096×12288）、注意力父矩阵（10240×4096）与 GDN 父矩阵（12288×4096）；gate/up 在一个 token 时本来就经 `linear` 走 GEMV，GDN 与注意力按两个矩阵分开导出（split/pair payload）的 artifact 也经 `linear` 投影，不受影响。

开关是进程级的，不按模型区分：它改变每一个一个 token 的通用 NVFP4 形状，不只是 9B 的。以 NVFP4 权重调用这三个 op 的 target 是 `qwen3_5`（各尺寸的 Qwen3.5 稠密模型）和 `qwen3_5_moe`（Qwen3.5-MoE 的注意力、GDN 与 `linear_add`）；`qwen3`、`llama`、`lfm2`、`qwen3_moe` 只有 W8 的导出 profile，NVFP4 到不了这里，Gemma 系列不调用这三个 op。受影响的还有 4096 行以下的形状，例如 Qwen3.5-2B 的 down（2048×6144）与 GDN 父矩阵（8192×2048）、Qwen3.5-0.8B 的 down（1024×3584）：在这些形状上上游的 W4A4 路线走 cuBLASLt，而不是 256 行的 CUTLASS tile（`nvfp4_cutlass_tile_for` 只对 4096 行及以上选它），所以路线图“去掉填充 tile”的收益论证对它们不成立，是否更快只能实测。hidden-2560 家族（Qwen3.5-4B）不受影响。

开关打开时，三个 plan 把恰好一个 token 的这类形状（且 K 是通用 GEMV 实例化过的，`nvfp4_generic_gemv_k`）交给 `fork/native/serve/nvfp4_generic_gemv_fused.cu`。它按上游 `nvfp4_gemv.cu` 的 `launch_generic` 启动同一个 `nvfp4_gemv_kernel`（`Nvfp4GemvKGeometry`、`Nvfp4GenericDecodeSchedule`），只换输出形式：残差加法用上游的 `Nvfp4AddResidualEpilogue` 原地写回；父矩阵的连续行段用 fork 的 `Nvfp4GemvSegmentOutput`（`fork/native/include/surogate_fork/nvfp4_generic_gemv_outputs.cuh`），一次 launch 读一遍权重，写进 2 或 4 个输出。hidden-2560 家族的五个几何不受影响，仍走各自的精确几何 GEMV；K=2112 仍走 cuBLASLt；两个 token 及以上的轮次不变。

- 数值：与 W4A4 路线不同。GEMV 读 BF16 激活，W4A4 读按权重的 input divisor 量化成 NVFP4 的激活；GEMV 的数值就是 `linear` 在一个 token 时已经服务的 A16 数值。行段输出与同一父矩阵上 `ops::linear` 的输出逐位相同（同一个 kernel，GPU 测试检查）。残差加法与 W4A4 路线一样只在最后舍入一次到 BF16。因为结果不同、速度未测，开关默认关闭。
- 开关：`SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED=1` 打开；未设置、`0` 或其他值都是上游路线；上游的 `SUROGATE_NVFP4_GENERIC_GEMV=0` 同样让这三个 op 留在 cuBLASLt。两个开关每个进程只读一次，workspace 规划、之后的每次 dispatch 与捕获的解码 graph 看到同一条路线。

预期收益来自路线图的建模（未在 GPU 上测量）：Qwen3.5-9B NVFP4、1 个用户、MTP 关闭时，线性层每 token 约 6.3 ms 降到约 2.5 ms，约 1.5–2 倍 tok/s；o 在一个 token 时约 27 µs 降到接近 5.3 µs 的带宽下限，down 约 82 µs 降到接近约 16 µs。这些是估计。

内存与 launch 的几个方面（代码计数，未在 GPU 上核对）：

- launch：每个受影响的 op 在一个 token 时由“量化 + GEMM”（注意力父矩阵是量化 + 4 个 GEMM，GDN 父矩阵是量化 + 2 个 GEMM）变成一个 GEMV。Qwen3.5-9B 每层 3 个受影响的 op（注意力层：attn_input、o、down；GDN 层：gdn_input、out、down），32 层每 token 少 96 次量化 launch，GEMM 的 launch 数由 4·8 + 2·24 + 2·32 = 144 降到 96。
- 分配：运行时没有新的分配调用。一个 token 时这三个 op 不再取 W4A4 的激活 scratch。`linear_add` 与 `gdn_input_proj` 的 plan 对 [1, 1] 的区间规划 0 字节；区间更宽时 plan 仍按最宽的轮次预留，不变。`attn_input_proj` 的 plan 与上游一样对所有路线预留通用 W4A4 scratch，不变。
- 存活时间、峰值：引擎的 workspace 在启动时按区间规划，区间包含多 token 轮次时不变。
- 吞吐：单用户解码 tok/s，见下文。

### 验证

无 GPU 时：`fork/dev test patches` 中的 `fork/patches/tests/native/test_nvfp4_generic_gemv_fused.py`。

- 路由探针：从三个 plan 的源码截取 `resolve_route`、`launch_a16`、workspace 容量函数与 dispatch 的原文，与真实的 `nvfp4_config.h`、`core/tensor.h` 和 fork 头文件一起用主机编译器编译，launcher 与 W4A4 workspace 换成记录调用的替身，在开关未设置、`0`、空串、`true`、`on`、`10`、`1 `、` 1`、`01`、`1`，以及 `1` 加上游 `SUROGATE_NVFP4_GENERIC_GEMV=0` 或 `0x` 时运行 82 个形状与宽度的组合（每个两种 policy）。开关关闭时每个组合都走上游的 launcher，一个 token 的通用形状走 W4A4 且 plan 与 dispatch 的 scratch 相等；打开时只有一个 token、通用、K 可用的组合改走 fork launcher，行段按权重顺序（注意力 q、k、gate、v，GDN qkv、z），`linear_add` 与 GDN 的 plan 为 0 且与 dispatch 相等；hidden-2560 家族、注册形状、K=2112 和所有多 token 组合两种设置下完全相同。
- 输出探针：截取 `nvfp4_gemv_kernel` 中 CTA、warp 与行到父矩阵行的映射原文，按通用 schedule（来自真实头文件）遍历 fork launcher 的整个 grid，经 fork 的行段输出和上游的残差 epilogue（主机编译）写出：每个行段的每个元素恰好写一次、值为该行的值，输出两侧的保护区不变，残差和只舍入一次。覆盖 K=4096、12288、3840（每 lane 8 个值的 schedule）、6144、2560、5376、2048、1024 与 2、3、4 段的切分。
- 参数检查探针：从 fork 单元截取 `one_column_bf16`、`require_problem` 与两个 launcher 的原文，`launch_by_k` 换成记录行段终点的替身，在主机上运行：行数之和不等于父矩阵行数（少一段或多一段）、超过四个或没有输出、非 BF16 或多列的输出、注册形状、行数不对或两个 token 的残差都在 launch 之前抛出 `std::invalid_argument`；恰好覆盖的切分以累计行终点 launch。
- 源码 pin：fork 单元与上游 `launch_generic` 用同样的 geometry、schedule、grid 与 divisor；三个 plan 各有一处 include 与调用；通用 W4A4 路线切分注意力父矩阵的顺序；上游开关的读法；`fork_native.cmake` 的接线；ledger 与本节。

本机编译检查（2026-12-22，4 vCPU，无 GPU，nvcc 13.5，GCC 13，与其他会话共用机器；按 CMake 的选项手工组成命令，`--generate-code=arch=compute_120a,code=[compute_120a,sm_120a]`，`-O3 -std=c++20 --expt-relaxed-constexpr --expt-extended-lambda`）：`fork/native/serve/nvfp4_generic_gemv_fused.cu` 编译通过，共 40 个 kernel 实例（20 个 K × 两种输出形式），没有 spill，也没有栈帧；K=4096 时残差形式 127 个寄存器，行段形式 122 个，上游 `linear` 的同一 kernel（`nvfp4_gemv.cu`）为 122 个，launch bound（256 线程、每 SM 2 个 CTA）允许 128 个；静态共享内存与上游相同（K=4096 时 4096 B）。三个改动的 plan（g++ `-Wall -Wextra`，无警告）与 GPU 测试源文件（语法检查）也编译通过。没有链接，也没有在 GPU 上运行。

RTX 5090 上（`make serve-test-build` 的构建目录 `csrc/build-serve`，`SERVE_TEST_CUDA_ARCH=120a`）：

```bash
make serve-test-build
# 正确性：两个条目都应通过（开关 0 是上游的 W4A4 路线，按 A4 的界限；开关 1 是 fork 的 GEMV，按 A16 的界限，
# 并检查行段与 ops::linear 逐位相同、plan 与 dispatch 的 workspace 相等）。
cd csrc/build-serve && ctest -R '^sinfer_nvfp4_generic_gemv_fused' --output-on-failure && cd -
# 误差：两种路线对 float64 参考的 rel_l2 并排打印（OP_ERROR_STATS 行）。
T=csrc/build-serve/serve_tests/sinfer_nvfp4_generic_gemv_fused_test
for s in 0 1; do SINFER_OP_REPORT_STATS=1 SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED=$s $T; done

# kernel 速度：同一构建只切换开关；锁定或记录 SM 时钟（nvidia-smi --query-gpu=clocks.sm --format=csv），每组 3 次。
for r in 1 2 3; do for s in 0 1; do
  SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED=$s $T bench | grep '^BENCH' | tee -a t46_bench.txt
done; done

# 端到端：Qwen3.5-9B NVFP4 的 artifact（GDN 与注意力输入为融合父矩阵的导出），1 个用户，MTP 关闭（不加 --spec），
# 约 512 token 的 prompt，512 个新 token，greedy；每种设置 3 次，交替进行。开关对所有模型生效，所以再用一个
# 4096 行以下形状的模型（Qwen3.5-2B 或 0.8B 的 NVFP4 artifact，有 Qwen3.5-MoE 的 NVFP4 artifact 时也跑它）重复一遍。
M=<Qwen3.5-9B NVFP4 的 .sinfer>
M2=<Qwen3.5-2B 或 0.8B NVFP4 的 .sinfer>
for m in 9b:$M small:$M2; do tag=${m%%:*}; art=${m#*:}
for r in 1 2 3; do for s in 0 1; do
  SUROGATE_SERVE_RAW_PROMPT=1 SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED=$s csrc/build-serve/surogate-engine-cli $art \
    --raw-output --prompt "$(cat prompt512.txt)" --max-new 512 --greedy --print-token-ids \
    > t46_out_${tag}_${s}_$r.txt 2> t46_e2e_${tag}_${s}_$r.log
done; done; done
grep -H 'decode speed' t46_e2e_*.log
# 解码路线的质量（替代路线图的 WikiText PPL 窗口，见下文“精度”）：把每种设置生成的续写接在 prompt 后面，
# 用预填充（不受开关影响，两次都用开关 0）打分，比较续写部分的平均 NLL。prompt512.txt 取 WikiText-2 test 的一段。
for tag in 9b small; do art=$M; [ $tag = small ] && art=$M2
for s in 0 1; do
  rm -f t46_nll_${tag}_$s.txt
  SUROGATE_SERVE_NLL_DUMP=t46_nll_${tag}_$s.txt SUROGATE_SERVE_RAW_PROMPT=1 SUROGATE_SERVE_PREFILL_GRAPH=0 \
    SUROGATE_SERVE_NO_MIXED_GRAPH=1 SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED=0 \
    csrc/build-serve/surogate-engine-cli $art --raw-output --max-new 1 --greedy \
    --prompt "$(cat prompt512.txt t46_out_${tag}_${s}_1.txt)" > /dev/null 2>&1
  # 只算最后 480 个有后继的位置（续写的大部分，避开 prompt 与续写的交界）。
  grep -v '^#' t46_nll_${tag}_$s.txt | grep -v ' nan ' | tail -n 480 \
    | awk -v t="$tag" -v s="$s" '{n++; x+=$3} END {printf "NLL %s switch=%s mean=%.4f n=%d\n", t, s, x/n, n}'
done; done
# kernel 的构成：每种设置一次。
for s in 0 1; do
  SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED=$s nsys profile -o t46_$s --cuda-graph-trace=node \
    csrc/build-serve/surogate-engine-cli $M --prompt "$(cat prompt512.txt)" --max-new 128 --greedy
  nsys stats --report cuda_gpu_kern_sum t46_$s.nsys-rep > t46_kern_$s.txt
done
```

怎么读：

- `BENCH` 行给每次调用的微秒数（CUDA graph 中 50 次调用的中位数，权重轮换，L2 冷）和权重流的 GB/s。确认：开关 1 时 o（`linear_add n=4096 k=4096`）不超过 8 µs，down（`n=4096 k=12288`）的 `gbps` 至少约 1250（1.79 TB/s 的 70%）；两个父矩阵同样比开关 0 快。否定：开关 1 的某一行不快于开关 0。若某一行变慢，记录它，这一开关不应打开。
- 4096 行以下的三行（`n=2048 k=6144`、`n=1024 k=3584`、GDN `n=8192 k=2048`）单独判断：上游在这里走 cuBLASLt，收益没有建模依据。任一行开关 1 不快于开关 0，这一开关就不应整体打开；那时需要先给路由加行数下限（新的改动，另开 ledger topic），而不是只看 9B 的结果就打开。
- 端到端：`decode speed`（tok/s），开关 1 的三次中位数除以开关 0 的，9B 与小模型分别算。路线图的成功标准是 ≥ 1.4 倍；在 1.05 倍以内算没有收益。`t46_kern_1.txt` 中 NVFP4 激活量化 kernel 的实例数每 token 应少 96 个（每层 3 个），`nvfp4_gemv_kernel` 的实例数相应增加。
- 精度：`t46_e2e_<模型>_0_*.log` 与 `t46_e2e_<模型>_1_*.log` 中 `generated ids` 行的 token id 序列（`--print-token-ids` 写到 stderr；stdout 的 `t46_out_*` 是续写的文本）从第一处分歧起就不同，这是预期的（两种路线的数值不同）；记录第一处分歧的位置。路线图要求的 WikiText PPL 窗口在这里测不到改动：`perplexity.py` 与 `SUROGATE_SERVE_NLL_DUMP` 只在预填充上打分，预填充按至少 128 token 的块执行（`--prefill-chunk` 必须是 128 的倍数），从不经过开关改变的一个 token 的轮次；引擎没有逐 token 强制输入（teacher forcing）的打分方式。所以用两个替代指标：上面的 `OP_ERROR_STATS` 行给两种路线对 float64 的 rel_l2，开关 1 的应不大于开关 0 的；`NLL` 行给各自 greedy 续写在同一预填充打分下的平均 NLL，开关 1 的不应比开关 0 的高出 0.02 nat 以上（这个界限是估计，没有测量依据；一次 greedy 续写的方差未知，超出时每种设置多换几个 prompt 再比）。续写 NLL 衡量的是模型对自己输出的置信度，不是对参考文本的困惑度，只能发现明显的退化。
- 开关打开后，若 `ctest` 的开关 1 条目或端到端运行报 “fork GEMV” 的 `std::invalid_argument`，说明某个调用方的输出不是 [rows, 1] 的连续 BF16，记下调用栈。

## 服务端 block-FP8 的 5–16 token 用窄 tensor-core kernel（路线图 serve R7，未改代码）

路线图 serve R7 建议在 SM120 上让 5–16 token 的 block-FP8 轮次走 `fp8_block.cu` 的 `mma_kernel`，现在它只在 Hopper 上默认开启（`mma_enabled()` 是 `device_cc() == 90`，除非设置 `SUROGATE_SERVE_FP8_BLOCK_MMA`）。按当前代码重新核对：在 5090 上，没有设置开关时 `gemv_always_tokens()` 为 4，1–4 token 走 GEMV；5–32 token 先把激活量化成 FP8，再走 sm_12x CUTLASS 的 Narrow-32 tile（`fp8_block_sm120_gemm.cu` 的 `choose_tile`），每 128 行一个 CTA，4096 行的权重只有 32 个 CTA。这些与路线图一致。

本分支没有为它改代码，原因是这个实验已经在一个设置之外：

- `SUROGATE_SERVE_FP8_BLOCK_MMA=1 SUROGATE_SERVE_FP8_BLOCK_GEMV_TOKENS=4` 正好是路线图要的组合：1–4 token 仍走 GEMV（`gemv_serves` 先看 `gemv_always_tokens()`），5–16 token 走 `mma_kernel`（`mma_serves`），17 token 起仍是 CUTLASS。只设 `SUROGATE_SERVE_FP8_BLOCK_MMA=1` 时 `gemv_always_tokens()` 变成 1，2–4 token 也会改走 `mma_kernel`，那是另一个实验。
- 路线图要的代码改动（按架构的 token 表取代 `device_cc() == 90`）只改变默认值；`mma_kernel` 读精确的 BF16 激活，结果与量化后的 tile 不同，在测量之前默认值必须保持不变，所以这个表在测量之前与上面的环境变量组合等价。测量证明它更快之后，再在 `fp8_block.cu` 中加按架构的范围（一个新的 ledger topic），默认打开前还要确认数值差异可以接受。
- 17–32 token 的 swapped 128×16 CUTLASS tile（路线图 R7 的第二部分）需要把 fork 的单元挂到 `sinfer_fp8_block_sm120`，且只能在 GPU 上验证，没有做。

本机编译检查（同上一节的机器与命令）：`csrc/src/serve/ops/linear/fp8_block/fp8_block.cu` 为 sm_120a 编译通过；ptxas 给 `mma_kernel` 的 16 个实例 90–145 个寄存器、静态共享内存 2304–8704 B、没有 spill（56 B 栈帧，所有实例相同）。路线图说它的共享内存只有几 KB、99 KB 的上限不起作用，这一点成立；8 warp 与 4 warp 的选择由 `launch_mma_split` 按 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 在运行时决定，寄存器数决定每 SM 的 CTA 数，要在卡上看实际选了哪一个（nsys 中 kernel 名的第二个模板参数）。

RTX 5090 上：

```bash
make serve-test-build
# 正确性：上游已登记 MMA 开关 0/1 两个条目；再加上路线图的组合。
cd csrc/build-serve && ctest -R '^sinfer_linear_fp8_block' --output-on-failure && cd -
SUROGATE_SERVE_FP8_BLOCK_MMA=1 SUROGATE_SERVE_FP8_BLOCK_GEMV_TOKENS=4 \
  csrc/build-serve/serve_tests/sinfer_linear_fp8_block_test
# kernel 速度：Qwen3-8B 的 o、down、gate/up 形状，5–32 token；三种设置，同一构建，各 3 次。
B=csrc/build-serve/serve_tests/sinfer_fp8_block_linear_bench
ARGS="4096 4096 5 4096 4096 8 4096 4096 16 4096 12288 5 4096 12288 8 4096 12288 16 24576 4096 8 24576 4096 16 4096 4096 32"
for r in 1 2 3; do
  $B $ARGS > r7_default_$r.txt
  SUROGATE_SERVE_FP8_BLOCK_MMA=1 SUROGATE_SERVE_FP8_BLOCK_GEMV_TOKENS=4 $B $ARGS > r7_mma_$r.txt
  SUROGATE_SERVE_FP8_BLOCK_SM120_TILE=p32 $B $ARGS > r7_p32_$r.txt
done
# 端到端：Qwen3-8B-FP8（block 128×128），4、8、16 个并发用户，默认与组合各一次，记录解码 tok/s 与 nsys 每轮的 GEMM 时间。
```

`sinfer_fp8_block_linear_bench` 的路径以 `ninja -C csrc/build-serve -t targets all | grep fp8_block_linear_bench` 为准。怎么读：组合一行的 o、down 在 5–16 token 应不超过流式下限的 1.3 倍（FP8 权重在 1.79 TB/s 下的下限：o 约 9.4 µs、down 约 28 µs，按字节数算的估计），8–16 个用户的解码 tok/s 至少 +8% 才算有收益（路线图的成功标准）。端到端时注意：在 5–16 token 上，组合让 `quantizes_activations` 为假，`linear_swiglu_down_add` 的融合 SwiGLU-down 路线因此不再接这些轮次，down 改为单独的 SwiGLU 加 `linear_add`；端到端比较的是整条路线。logprob 与默认设置不同是预期的（激活是精确的 BF16）。

## 服务端启动时的固定显存：嵌入投影、采样表与对话 checkpoint

三个开关都减少引擎在确定 KV 容量之前扣掉的字节，默认全部关闭（与上游相同），各自独立。省下的字节都落到 KV 容量上（`--kv-capacity auto` 时）或留作空闲显存。下面的字节数都是按代码算的，没有在 GPU 上测过。

“逐位相同”指同一个请求在同样的批组成下得到同样的 logit 与 token。KV 变大（T66）或采样列排队（T67）会改变 KV 或采样列不足时请求被接纳的时机，从而改变批的组成；没有 `--batch-invariant` 时，批的组成本身就可能改变低位，这与开关无关。贪心对照因此用固定的请求集合，并在 KV 与列都不紧张的并发下比较。

| topic | 开关 | 结果 | 默认 | 为什么默认关闭 |
|---|---|---|---|---|
| T66 | `SUROGATE_FORK_SERVE_SKIP_EMBED_PROJECTION=1` | 每个请求的输出逐位相同；KV 容量、banked expert 目标的自动 expert 池大小与 `--host-moe-layers auto` 选出的层数都可能改变（投影的每个调用者都看到更小的数） | 关闭 | 按代码阅读不会多用显存，但 KV 变大以后，按需派生的平面在 5090 上是否放得下要由 owner 先测过；expert 放置的变化也要先测 |
| T67 | `SUROGATE_FORK_SERVE_SAMPLING_ROW_POOL=K` | 每个请求的采样值逐位相同；接纳仍是先来先服务，池满时队首等列，**它后面的所有请求一起等**（包括不需要列的），批的组成与接纳时间因此不同 | 关闭（每个 lane 一列） | 池满会阻塞整个队列；服务端或 `generation_config.json` 的默认 penalty 让每个请求都需要列，并发被限制为 K |
| T68 | `SUROGATE_FORK_SERVE_ELASTIC_CHECKPOINTS=1` | 不同：拿不到 checkpoint 的对话下一轮重新 prefill，NVFP4/FP8 上接近平局的 token 可能变化；派生平面的预留不给 checkpoint，所以一张卡上只有一个引擎时 W8 GEMM 的路径不受影响（按代码，待 5090 实测）；同卡多个引擎时预留可能不够，见下文 | 关闭 | 改变多轮对话的复用率与 TTFT；只适用于单 stage 引擎 |

### 派生平面的投影不算只做 gather 的 W8 token embedding（T66）

`targets::projected_derived_residency_bytes`（`csrc/src/serve/targets/registry.cpp`）在确定 KV 容量之前，按每个 W8G32_F16S 设备对象字节数的 1.5 倍预留 FP8/FP4 与 Marlin 派生平面。token embedding 只被 gather 读取（`ops::embedding` → `embed_gather_w8_launch`），没有 GEMM 收到它，也就不会从它派生平面；只有 LM head 绑在 embedding 上（tied）时例外，而 tied 的 artifact 没有 `text/output_head` 对象（`Binder::offloads` 用的也是这个判断）。开关打开且 artifact 有自己的 `text/output_head` 时，`text/token_embedding` 与 `mtp/token_embedding` 不再计入投影（`fork/native/include/surogate_fork/serve_derived_projection.h`）。

同一个函数还供给 `--host-moe-layers auto` 的探测预算与每个 stage 的拟合（`registry.cpp`），以及 banked expert 目标的 `ExpertCache::configure_derived_reserve`（`banked_experts.cpp`、qwen4exp 与 glm5_next 的 `package.cpp`）。开关打开时这些地方都看到更小的投影：自动 expert 池可能变大，`--host-moe-layers auto` 可能选出更少的层，expert 的放置与速度因此可能改变，每个请求的输出不变。

预期（计算）：W8 词表的 Qwen3-8B，embedding 151936 × 4096 × 34/32 B = 661 MB，KV 多 0.92 GiB（BF16 KV 约 6.7k token）；Qwen3.6-27B 的 W8 词表 profile（GROUPWISE_INT、NVFP4_UNIFORM 等），248320 × 5120 × 34/32 B = 1.35 GB，多 1.89 GiB（FP8 KV 约 62k token）；词表为 FP8 或 NVFP4 的 artifact（nvfp4-all）为 0。

### 采样表改为按需分配的列池（T67）

`persistent_layout`（`family/impl/runtime/layouts_impl.h`）为每个 lane 留一列 `sampling token counts`（I32）与一列 `sampling logit bias`（FP32），覆盖整个词表：每个 lane 8 B × token_domain。请求只有在 penalty 非零时才读 counts 列（否则 `install_sampling` 给采样器空指针），只有带 logit_bias 时才读 bias 列，而 penalty 的默认值为 0。`SUROGATE_FORK_SERVE_SAMPLING_ROW_POOL=K` 时两张表只有 min(K, lane 数) 列，只分给需要的请求，请求结束（完成、abort、抢占、驱逐）时归还；需要列而池已满的请求在 `can_admit_lane` 被拒绝，和 KV 页不足一样留在队列里，下一轮边界重试，不会失败。分到的列在交出时清零（counts）或整列覆盖（bias），与上游每个 lane 的做法相同。允许的 token bitmask 和每个 lane 的 `SamplingConfig` 不变。

| 模型（token_domain） | 每个 lane | 128 lane，上游 | 128 lane，K = 8 | 省下 |
|---|---|---|---|---|
| Qwen3.6-27B（248077） | 1.89 MiB | 242 MiB | 15.1 MiB | 227 MiB（FP8 KV 约 7.3k token） |
| Qwen3-8B（151669） | 1.16 MiB | 148 MiB | 9.3 MiB | 139 MiB |

另外，池化后不需要表的请求不再在接纳时清零 1-2 MB 的 counts 列。

池满的代价。接纳是先来先服务：队首需要列而 K 列都被占用时，它拿不到 lane；默认的 `--kv-admission ondemand` 下“它后面的请求都不会先走”（`concurrent_executor.h` 的 `try_admit_one`），reserve 模式下保护账本只按 lane 与页推理，也不做 backfill。所以池满时整个队列一起等，不需要列的请求也一样；接纳顺序不变，接纳时间改变。服务端的 `--presence-penalty`、`--frequency-penalty`、`--repetition-penalty` 或 artifact 的 `generation_config.json` 里的 penalty 会让每个请求都需要列，这时同时运行的请求最多 K 个。引擎启动时打印池的列数与 lane 数（`sampling row pool (SUROGATE_FORK_SERVE_SAMPLING_ROW_POOL): …`），第一次因为没有空列而拒绝请求时打印一次警告（`sampling row pool: all K columns are held; …`）。让不需要列的请求越过被池挡住的队首需要改执行器，这里没有做。

### 对话 checkpoint 按使用计费（T68）

#115 为每个 lane 留一个对话 checkpoint：`layouts_impl.h` 把 `checkpoints.capacity` 设为 `max_concurrency`，把 slot × capacity 计入 `device_reservation_bytes`；`decoder_state.cpp` 把同样的字节作为 checkpoint 区域的 cap 记入 elastic 账本。一个 slot 与 lane 的循环状态一样大：Qwen3.6-27B 为 48 × 48 × 128 × 128 × 2 B + 48 × 10240 × 3 × 2 B = 74.8 MiB，按 2 MiB 取整为 76 MiB，128 lane 共 9.5 GiB。按计算，这会让 27B 的 128 lane、`--max-model-len 2304`、`--kv-capacity auto` 配置在启动时以 `minimum Engine runtime reservation requires` 拒绝（未观察到）。

`SUROGATE_FORK_SERVE_ELASTIC_CHECKPOINTS=1` 时，区域只承诺一个 slot（`ElasticKvRegion` 的 `cap_pages = 0` 表示“全部”，不能表达零），以 overcommit 方式运行，网关的 headroom 用引擎的 `SUROGATE_SERVE_ELASTIC_KV_HEADROOM_MIB`（默认 1 GiB）；`device_reservation_bytes` 只计这一个 slot（128 lane 少 9652 MiB）。超出这一个 slot 的 checkpoint 只在网关允许时映射：其他 elastic 区域未映射的承诺、这次增长与 headroom 之和不超过当前空闲显存。fork 先按 `try_entitle` 的同一公式自己判断，拒绝时不调用 `try_entitle`，因为后者的每次拒绝都会标记设备压力，让同卡所有执行器放弃保留的 lane。拒绝和映射时的显存不足都让 `try_acquire_checkpoint` 返回 false，这就是上游“没有空闲 slot”的已有路径（先回收最久未用的保留 lane 的 checkpoint，再不行就延后捕获）。从归档恢复 checkpoint 的请求在接纳前由 `can_acquire_checkpoint` 经同一网关确认，并保留它批准的一个 slot 的配额，随后的恢复在配额内映射。

派生平面的预留：`registry.cpp` 在确定 KV 容量之前扣掉 `projected_derived_residency_bytes`，留给从 W8 权重按需派生的 FP8/FP4 与 Marlin 平面，但这笔预留不在任何 elastic 账本里。`--enforce-eager` 时 `prepare_graphs` 直接返回，没有预热去派生平面，平面在服务中第一次用到时才分配；平面注册表发现空闲显存不到平面字节的两倍时记下一个空条目，此后整个进程都用 W8 kernel 计算这个权重（`w8fp8_plane.cu`、`marlin_plane.cu`）。如果网关只看 elastic 账本，一批对话就可能先把 checkpoint 映射进这笔预留。因此 `registry.cpp` 在投影之后、KV 曲线之前按设备记下投影（`note_derived_projection`），网关把“投影减去 `w8_derived_plane_bytes() + marlin_plane_bytes()`”（不小于 0，`derived_outstanding`）也算作已承诺。投影本身偏大（W8 字节的 1.5 倍，平面只部分采用），预热之后仍有一部分被保留：checkpoint 只能用 KV 定容没有预留出去的显存。

执行器不需要改动：默认的 elastic（非 overcommit）KV 池的整段 cap 都算作已承诺，所以 checkpoint 拿不到 KV 页需要的显存。`--elastic-kv-overcommit` 配合默认的 `--kv-admission ondemand` 时，增长过程中的 `release_idle`（`release_idle_kv`）在抢占之前先驱逐保留的 lane，连同它们的 checkpoint；`--kv-admission reserve` 下它不运行，它也从不释放活跃 lane 持有的 checkpoint（上游整个进程都占着每个 slot，所以不会比上游多占）。

派生平面的预留每张卡只有一份：每个设备只记最后一个确定 KV 容量的引擎的投影，而“已分配”读的是调用线程当前引擎自己的平面。所以一个进程在同一张卡上跑几个引擎（`--model` 的额外模型、副本）时，一个引擎的网关用别的引擎的投影减自己的平面，也不算其他引擎还没分配的平面，预留可能不够（最后确定的是投影为 0 的 NVFP4/FP8 引擎时就是 0），checkpoint 可能占掉按需派生的平面需要的显存，`--enforce-eager` 下那些权重就一直走 W8 kernel。同一张卡第二次确定容量时启动日志有一行 `device N was sized again`；计数从不减少，所以同一个引擎在进程里重建一次（或构造在这一步之后失败又重试）也会打印，那时只有一个引擎持有预留，预留没有问题。要保证 W8 路径不受影响，开关打开时一张卡只放一个引擎。

只适用于单 stage 引擎：流水线并行时每个 stage 按自己设备的空闲显存判断，一个 stage 捕获、另一个延后时，下一轮各 stage 的计划不一致，`PipelineInstance::plan_request_for_lane` 会驱逐所有 stage 的归档前缀与这个 lane 的保留状态。单张 5090 不受影响。

预期：`--kv-capacity auto` 时 KV cap、派生平面的预留与 1 GiB headroom 之外几乎没有空闲，checkpoint 大约就是承诺的那一个（与 `SUROGATE_SERVE_CONVERSATION_CHECKPOINTS=1` 相当），启动收益相同；显式设置较小的 KV 容量时，余下的空闲显存按需提供 checkpoint。

### 验证（无 GPU）

2026-12-22，4 vCPU 虚拟机，无 GPU，GCC 13：

- `fork/dev test patches` 中的三个测试：`fork/patches/tests/native/test_serve_derived_projection.py` 把 `projected_derived_residency_bytes` 原样截取编译，开关关闭时等于上游的和，打开时恰好少 1.5 × embedding 字节，tied 时不变；pin 检查服务端源码中每处 token embedding 的用法都是 gather、绑定、LoRA 登记或只在没有 `text/output_head` 时才走的 tied 回退。`test_sampling_row_pool.py` 检查池的分配、归还与耗尽，并把 `sampling_device.cuh` 的 `sampling_suppressed` 与 `sampling_adjusted_logit` 原样截取，在同一组请求（有无 bias、各种 penalty、lane 复用、池满排队）上分别经上游的每 lane 表和 3 列的池运行，所有 adjusted logit 逐位相同（10658 步）。`test_elastic_checkpoints.py` 把 `elastic_kv_region.cu` 的承诺账本、`try_entitle` 与 `set_entitled_pages` 原样截取作为参照：随机的 20 万个账本状态下 fork 网关与 `try_entitle` 的结论相同，fork 拒绝时没有压力标记；27B、128 lane 的启动扣除从 9728 MiB 降到 76 MiB；派生平面的预留尚未分配时（`--enforce-eager` 的 W8 场景，3000 MiB 投影），不算预留的网关给出 39 个 checkpoint，算上预留只给承诺的 1 个，平面分配之后预留随之消失；有预留时网关的结论与把空闲显存减去预留后的 `try_entitle` 相同。去掉预留的变体在第一个随机状态就失败。
- 编译：`registry.cpp`、`decoder_state.cpp` 与 qwen3_5 的 `variant.cpp`（实例化 `layouts_impl.h` 与 `program_impl.h`）按 `sinfer_engine` 的头文件目录和 `-O3 -DNDEBUG` 编译通过；llama、qwen3_5_moe、gemma4_e、qwen4exp 的 `variant.cpp` 语法检查通过。没有链接，也没有在 GPU 上运行。

### RTX 5090 检查（未验证）

每组只切换一个开关，其余参数相同；读启动日志中的 `KV capacity … resolved=<tokens> … runtime=<bytes> … turn-checkpoints=…` 一行。`SUROGATE_SERVE_MEM_TRACE=1` 另外打印各阶段的显存。

读 `runtime=` 时注意：它是 `MemorySummary.runtime_reservation_bytes`，即 KV 曲线在解析出的页数上的预留（`curve.reservation_bytes(pages)`，`kv_capacity.cpp`），包含 KV 页。`--kv-capacity auto` 下解析器把预算都花在 KV 页上，直到每个 lane 都有 `max_len` 的页为止，所以一个开关省下的固定预留在 auto 下变成更多的 KV token，`runtime=` 几乎不动（差别不到一个页组）；“`runtime=` 变小”与“`resolved=` 增加”不会同时出现。因此 auto 下的启动显存开关（T66、T67、P0-1、T68）按 `resolved=` 判断；要看固定预留本身，就在两侧用同一个显式的 `--kv-capacity`（显式容量下两侧的 KV 页数相同，`runtime=` 之差就是固定预留之差），卡上目录的 T68-l64、T68-l48 就是这样做的。审查时把 `kv_capacity.cpp` 的解析器编译成主机程序，用替身的预算与页组大小算过（不是测量）：8B、128 lane、BF16 KV（每 token 144 KiB）时，T67 省下的 139 MiB 让 `resolved=` 多 1024 token，`runtime=` 反而多 5 MiB。

```bash
# T66：W8 词表的 Qwen3-8B 与一个 27B GROUPWISE_INT 或 NVFP4_UNIFORM artifact，各启动两次。
surogate serve <artifact> --max-num-seqs 32 --max-model-len 4096 --kv-capacity auto 2>&1 | grep 'KV capacity'
SUROGATE_FORK_SERVE_SKIP_EMBED_PROJECTION=1 surogate serve <artifact> --max-num-seqs 32 --max-model-len 4096 --kv-capacity auto 2>&1 | grep 'KV capacity'
# 两种设置下各跑一次贪心输出，结果应逐字相同：
python3 -I fork/patches/bench/serve_greedy_diff.py run --url http://127.0.0.1:8080 --model <name> --out off.jsonl
python3 -I fork/patches/bench/serve_greedy_diff.py run --url http://127.0.0.1:8080 --model <name> --out on.jsonl
python3 -I fork/patches/bench/serve_greedy_diff.py diff off.jsonl on.jsonl

# T67：128 lane，不设与 K=8 各启动一次；再用 K=1 跑上游的 logit_bias 测试（需要列的请求会排队）。
# 27B 的 128 lane 在默认设置下按 T68 的计算会拒绝启动（9.5 GiB 的 checkpoint），T67 省的 227 MiB 不够：
# 两侧都加 SUROGATE_SERVE_CONVERSATION_CHECKPOINTS=1（或都开 T68），8B 不需要。
SUROGATE_SERVE_CONVERSATION_CHECKPOINTS=1 surogate serve <27B artifact> --max-num-seqs 128 --max-model-len 2304 --kv-capacity auto 2>&1 | grep 'KV capacity'
SUROGATE_SERVE_CONVERSATION_CHECKPOINTS=1 SUROGATE_FORK_SERVE_SAMPLING_ROW_POOL=8 surogate serve <27B artifact> --max-num-seqs 128 --max-model-len 2304 --kv-capacity auto
SUROGATE_FORK_SERVE_SAMPLING_ROW_POOL=1 SUROGATE_SAMPLING_TEST_ARTIFACT=<artifact> .venv/bin/python -m pytest -q tests/serve/test_sampling_constraints.py
# 贪心对照同上（serve_greedy_diff.py 的请求里有 bias、penalty 与两者都有的变体，并发 32）：不设开关与 K=32 比较，
# 应逐字相同；再跑一次 K=2，列满时排队，输出可能因批的组成不同而在低位不同，记录差异的条数。
# 贪心和采样都按请求核对推理内容、正文、tokens 与 finish。采样还核对 seed 与 logprobs。请求 logprobs 时，每个生成 token 都必须有一个有限值。
# 任一请求的推理和正文同时为空、缺少有效的 tokens 或 finish，采集和 diff 都返回 1。JSONL 会保留以便定位。
# 贪心的行取原始 logit 加 bias 的最大值，从不读 penalty 与计数列，所以这一组只核对 bias 列。
# 计数列要用带 penalty 的随机采样核对：两侧都加 --batch-invariant（输出与同批的请求无关），不设开关与 K=4 比较：
surogate serve <artifact> --batch-invariant --max-num-seqs 32
python3 -I fork/patches/bench/serve_sampled_diff.py run --url http://127.0.0.1:8080 --model <name> --out off.jsonl --concurrency 32 --penalties-only
SUROGATE_FORK_SERVE_SAMPLING_ROW_POOL=4 surogate serve <artifact> --batch-invariant --max-num-seqs 32
python3 -I fork/patches/bench/serve_sampled_diff.py run --url http://127.0.0.1:8080 --model <name> --out on.jsonl --concurrency 32 --penalties-only
python3 -I fork/patches/bench/serve_sampled_diff.py diff off.jsonl on.jsonl

# T68：27B nvfp4-all，FP8 KV，128 lane（先确认默认设置是否以 "minimum Engine runtime reservation requires" 拒绝），
# 再在 64 与 48 lane 上对照默认、SUROGATE_SERVE_CONVERSATION_CHECKPOINTS=1 与 T68：auto 下读 resolved=，
# 再用同一个显式 --kv-capacity 65536 各启动一次读 runtime=（之差应约为 (lane 数 − 1) × 76 MiB）。
SUROGATE_FORK_SERVE_ELASTIC_CHECKPOINTS=1 surogate serve <27B artifact> --served-model-name bench --max-num-seqs 128 --max-model-len 2304 --kv-capacity auto 2>&1 | grep 'KV capacity'
# bench 的请求固定用模型名 bench；默认长度（--start 100000）超出 2304，所以显式给出能放进 2304 的长度。
# --tools 的请求不是流式的：TTFT 与重算的轮数读服务端的请求日志与 checkpoint 日志。
python3 surogate/serve/tools/bench/agentic_long_bench.py <url> <tokenizer> <label> --corpus <corpus> --tools --jsonl t68.jsonl \
  --system 200 --start 700 --max 1600 --tool-min 100 --tool-max 300 --out 64 --agents 16,48,128
# T68 与按需派生的平面：W8 权重的混合 GDN 模型（例如 Qwen3.5-4B 或 9B 的 W8 artifact），--enforce-eager，
# 开关关闭与打开各启动一次；启动后立刻发 16 条并发多轮对话，再读 mem-trace 与 prefill 速度。
SUROGATE_SERVE_MEM_TRACE=1 surogate serve <W8 artifact> --enforce-eager --kv-capacity auto --max-num-seqs 16
SUROGATE_FORK_SERVE_ELASTIC_CHECKPOINTS=1 SUROGATE_SERVE_MEM_TRACE=1 surogate serve <W8 artifact> --enforce-eager --kv-capacity auto --max-num-seqs 16

# T66 与 expert 放置：一个 banked expert 或 host MoE 模型，--host-moe-layers auto，开关关闭与打开各启动一次，
# 读启动日志中的 "host MoE offload auto-resolved to N layers" 与 expert 池大小。

# T67 的队首阻塞：K=2、--presence-penalty 0.5、32 条并发普通请求，读 /metrics 的运行请求数；
# 再用 K=1：一条带 frequency_penalty 的长请求，接着一条带 logit_bias 的请求，再接 10 条普通请求。
SUROGATE_FORK_SERVE_SAMPLING_ROW_POOL=2 surogate serve <artifact> --max-num-seqs 32 --presence-penalty 0.5
```

判断标准：

- T66：开关打开时 `resolved=` 增加，增加的字节约为 1.5 × embedding 字节（8B 约 0.92 GiB、27B W8 词表约 1.89 GiB），nvfp4-all 不变（卡上目录把它作为对照 `T66-s27b-nvfp4`：两侧之差不超过 2048 token）；`serve_greedy_diff.py diff` 退出码为 0；`SUROGATE_SERVE_MEM_TRACE=1` 的 `mem-trace startup: … derived planes w8 X MiB, marlin Y MiB` 一行（图预热之后）中 X + Y 不超过开关打开时的投影（1.5 × 不含 embedding 的 W8 字节），跑满并发与长 prompt 时没有显存不足。任何一项不成立就推翻 T66。
- T66（expert 放置）：记录开关关闭与打开时的 host MoE 层数与 expert 池大小；两者不同不推翻 T66，但要连同速度一起记下，再决定默认值。
- T67：K=8 时 `resolved=` 增加约 227 MiB（27B）或 139 MiB（8B）换算的 KV token（`--kv-capacity auto` 下 `runtime=` 基本不变，见上；27B 两侧都设 `SUROGATE_SERVE_CONVERSATION_CHECKPOINTS=1`）；`test_sampling_constraints.py` 在 K=1 下全部通过；K=32 的贪心对照逐字相同（bias 列），K=4 的 `serve_sampled_diff.py` 对照为 0 处不同（计数列；卡上目录的 `T67-sampled`），K=2 时没有请求失败（只有排队）。启动日志里有 `sampling row pool` 一行。`--presence-penalty 0.5` 且 K=2 时，运行请求数不超过 2，并且出现一次 `all 2 columns are held` 警告：这证实并发上限是 K，而不是“只有带 penalty 的请求排队”。K=1 的第二组里，10 条普通请求要等第一条请求结束才开始：这证实队首阻塞。若普通请求先开始，说明执行器的行为与这里的代码阅读不符，要回头查。
- T68：128 lane 能启动（默认拒绝启动，没有可比的 `runtime=`）；64 与 48 lane 上同一个显式 `--kv-capacity` 下 `runtime=` 比默认少约 (N − 1) × 76 MiB（64 lane 4788 MiB、48 lane 3572 MiB，计算）；多轮 agent 基准中记录 checkpoint 命中、重算的轮数与 warm-turn TTFT p50，对照默认（在默认仍能启动的 lane 数上）与 `SUROGATE_SERVE_CONVERSATION_CHECKPOINTS=1`。T68 的重算轮数不应多于 `=1`；若 `--kv-capacity auto` 下与 `=1` 没有区别，记录这一点，再用一个较小的显式 KV 容量复测。`--enforce-eager` 的 W8 组：开关打开时 `derived planes w8 X MiB, marlin Y MiB` 的 X + Y 与开关关闭时相同（差别在一个平面的大小以内），prefill tok/s 不低于关闭时的 98%，开关关闭时的贪心输出与打开时在没有重新 prefill 的轮次上逐字相同；X + Y 变小或 prefill 变慢就推翻这一修正。

## GGUF 解码的融合启动

ledger T62 与 T63，开关 `SUROGATE_FORK_GGML_FUSED_PROJECTIONS=1`（T62）与 `SUROGATE_FORK_GGML_NORM_Q8=1`（T63），都默认关闭，每个进程读一次。两个开关按构造与关闭时逐位相同（每行运行同样的设备代码、sm_120a SASS 的浮点指令数相同、量化在主机上逐位比较），但还没有在 GPU 上确认：确认要靠 `sinfer_fork_ggml_decode_fusion_test` 与下文的端到端比较。默认关闭是因为速度还没有在 GPU 上测量（T62 的混合格式启动寄存器更多，T63 在非 GGUF 模型上也会运行，见下文）。

### 每层的启动数（按代码计数）

单路解码（T=1），GGUF K-quant，CUDA graph 中的 kernel 节点；“之后”是两个开关都打开。

| 层 | 上游 | 之后 | 去掉的启动 |
|---|---|---|---|
| Llama-3、Qwen3 的注意力层，SwiGLU 对不超过 64 MiB | 15 | 11 | q/k/v 3 → 1（T62），两次量化（T63） |
| 同上，SwiGLU 对超过 64 MiB（T=1 时 `swiglu_decode_admits` 拒绝：Llama-3-8B 的 Q5_K 及以上、27B） | 17 | 12 | 另有 gate/up 2 → 1（T62） |
| Qwen3.5 的注意力层（q、k、gate、v 四个投影，或原生 GGUF 的 q·gate、k、v 三个），SwiGLU 对不超过 64 MiB | 17（四个投影）或 18（三个投影，另有把 q·gate 拆开的两次拷贝） | 12 或 14 | 4 → 1 或 3 → 1（T62），两次量化（T63）；超过 64 MiB 时上游多 2、融合后多 1 |
| Qwen3.5 的 GDN 层 | — | 少 1，SwiGLU 对超过 64 MiB 时少 2 | MLP 前的量化（T63），gate/up 2 → 1（T62）；GDN 输入投影用自己的 `block_q8_1` 量化（`ggml_gdn_input.cu`），不在范围内 |

上游的 15 个：输入 rmsnorm、量化、q、k、v（`dense_decode_kernel`）、rope（Qwen3 是融合的 `qk_norm_rope`）、注意力 partial（KV 追加已融合在其中）与 reduce、o 的量化与 o（`linear_add` 的累加把残差加法融合在 GEMV 里）、post rmsnorm、量化、`swiglu_decode_kernel`（gate、up 与 SiLU·up 一个 kernel）、down 的量化与 down（同样累加进残差）。上游已有的融合因此是：KV 追加进注意力、qk-norm 与 rope、残差加法进 o 与 down、gate/up/激活、q/k/v 共用一次量化、每轮共享的注意力元数据、GDN 的输入投影与卷积。

没有做的（每层还剩的 11 个中可以再去掉的），都需要跨 CTA 的依赖或修改上游的注意力与 SwiGLU kernel，留给以后的 topic：

- o 的量化并入注意力 reduce：reduce 的一个 CTA 写一个 head 的 64 个连续值，即两个完整的 32 值组，可以逐位相同地在其中量化；但要改上游的 reduce kernel（含 fork T16 的形状），而且 Qwen3.5 在注意力与 o 之间还有 gate 乘法。
- down 的量化并入 SwiGLU：一个 32 值组跨 32 个 CTA（每个 CTA 一行），需要“最后到达的 CTA 量化”的计数器或重排 kernel 的行分配；也可以逐位相同，没有做。
- rope 并入 q/k 投影：一对旋转的两行（i 与 i+half）在不同的 block 里。
- 残差加法后的 norm：down 的累加分布在所有 CTA 上，norm 需要整行，是全网格依赖。

所以 S1 的 5–7 个目标在这两个 topic 之后还没有达到（11–12 个）。这些融合都不需要改变输出位；本节两项按构造不改变输出位（GPU 上待确认）。

### T62：一次读同一激活的投影合成一个网格

`ggml_linear_projections` 把同一个输入的 q、k、v（和 gate）在一次量化之后各启动一次 `dense_decode_kernel<Codec>`；`ggml_swiglu` 在 SwiGLU 对超过 64 MiB 时把 gate 与 up 各启动一次。开关打开时，连续几个各自会走行 kernel 的投影（`range_takes_row_kernel` 与 `run_dense` 的条件相同：Q4_K/Q5_K/Q6_K，T≤2，或 T≤4 且行数 ≤4096）合成一个网格（最多 4 段），每段保留自己的格式（Q4_K_M 的 q/k 是 Q4_K、v 是 Q6_K）。每个 block 是一个 warp 算一行，用 `dense_k_dot<Codec>` 和 `dense_decode_kernel` 的同一个存储表达式，所以逐位相同。kernel 按一次启动中出现的格式集合实例化：单一格式时寄存器与上游同级（Q4_K 51 对 45，Q6_K 80 对 74，每个 SM 驻留的 block 数相同）；Q4_K 与 Q6_K 混合时是 80 个寄存器。block 只有一个 warp，sm_120 每个 SM 至多驻留 24 个 block，所以混合启动（80 个寄存器）与上游 Q4_K（45 个）都是每 SM 24 个 warp，驻留数相同（不开 T82 时；T82 的多行 block 另算）。默认关闭只因为速度还没有在 GPU 上测量。

与 T58（[GGUF K-quant 多列解码](#gguf-k-quant-多列解码ledger-t58)）同时打开时 T58 优先：一组投影里只要有一个会走 T58 的列 kernel，`dense_decode_ranges_launch` 就返回 false，这一组改为各自启动，由 T58 对每个权重只读一次。T62 的网格仍是每个 (行, 列) 一个 warp，列数大于 1 时会重复读权重。两条路线的输出逐位相同，所以这条规则只影响速度；单列（T=1）时 T58 从不接手，T62 照常生效。规则在 `ranges::columns_own`，主机检查的 `columns_go_first` 覆盖它。

### T63：解码的 rmsnorm 同时写出 q8_1 平面

GGUF 的投影在 rmsnorm 之后再量化一次（`quantize_q8_1_planes_kernel`）。开关打开时，`residual_policy.h` 默认的 `attention_norm` 与 `post_mixer_norm` 先调用 `rmsnorm_q8`：在 `NormQ8Window` 内（`text_context_impl.h` 的 `attn_mix` 与 `mlp_tail` 在非 prefill 阶段打开，紧接着 `Variant::attention_projection` 或 `Variant::post_mixer` 之后关闭），它运行 `launch_rmsnorm` 会选的那个 norm kernel 的副本（block 128/256/512 的 `rmsnorm_cta_bf16x2_kernel`，或 plain 2048 的 `rmsnorm_d2048_bf16x2_kernel`），在它存储的 BF16 值上加一段量化，写进每个引擎、每个设备一块的平面缓冲，并把平面与输出指针绑定。`ggml_linear_projections`、`ggml_swiglu` 的非融合路线和 `swiglu_decode_launch` 遇到指针、宽度、token 数都相同的输入时读这些平面，不再量化。超出范围的情况（FP32 残差、宽度 ≤256、通用 kernel 的宽度、超过 8 个 token、自带 norm 的 variant、带列组映射的输入、需要在 graph capture 中增长的缓冲）都退回上游的代码。

窗口不看权重格式：开关打开时，只要 norm 在上面的范围内，融合 norm 就会运行并写平面，不管后面的投影会不会读。BF16、FP8、NVFP4 的检查点，以及不经过上面三个消费方的 GGUF 投影（例如 GDN 的输入投影 `ggml_gdn_input.cu`，它有自己的 `block_q8_1` 量化），都会多付量化段的代价（每个值一次 IEEE 除法、更多寄存器）和那块平面缓冲，结果没人读。

平面缓冲与图预留：缓冲在 `prepare_graphs` 的预热轮里第一次增长（`cudaMalloc`，按 64 KiB 取整），正在 `footprint_before` 与 `footprint_after` 两次采样之间。为了不让它被算成图内存（T85 打开时图预留是硬上限，无法归属时也会拒绝启动），`planes_bytes()`（`ggml_decode_fusion.cu`，现有与退役的缓冲之和）由 `ggml::scratch_bytes()` 一起报告，`program_impl.h` 从图的数字里减去的正是它。审查发现早先的版本没有减（数额至少 64 KiB，驱动为小块 `cudaMalloc` 实际提交多少没有量过）；`mem-trace startup` 一行的 `ggml scratch` 因此也包含平面缓冲。输出位不变，代价未测量；所以测量计划里有一个非 GGUF 模型。只在 GGUF 层打开窗口需要从各 variant 的权重类型取一个标志（`FullAttentionProjectionWeights` 与 `MlpWeights` 按 variant 不同），没有做。

逐位相同的依据：norm 的加载、求和、规约、倒数和存储是上游的原行（去掉量化段后，sm_120a SASS 的浮点指令数与上游相同，测试检查）；量化与访问顺序无关（`fmaxf`、逐值的 IEEE 除法与 `roundf`、整数求和），在主机上与上游 kernel 的转写逐位比较（`ggml_q8_planes_arith.h`）。

### 内存与代价

- 分配：T63 每个引擎、每个设备一块平面缓冲，按 64 KiB 取整（宽度 5120、8 个 token 时需要 46 KB，即 64 KiB），只在 graph capture 之外增长，旧的缓冲留给捕获过它的 graph。增长时一次按 8 个 token（`kNormQ8MaxTokens`）的平面分配（`norm_q8_planes_reserve`）：预热里会融合的 eager 轮只有 1 lane 的那一轮（批上限那一轮超过 8 个 token，不融合），只按 1 lane 分配时，宽度超过 7281 的模型（例如 8192，8 个 token 要 73728 B）在之后捕获的 2–8 列 graph 里拿不到平面，静默地走未融合的 norm。仍然在捕获中不够时 stderr 打印一次 `ggml norm-q8 (T63): planes buffer … short of … under a graph capture`。T62 没有新的分配。消费方仍按原样预留自己的平面（未用），workspace 规划不变。缓冲大小是 8 个 token 的平面（9 × d 字节）按 64 KiB 取整：d ≤ 7281 时为 64 KiB，以上更大（例如 d = 8192 时 73728 B，即 128 KiB）。它经 `planes_bytes()` 计入 `ops::detail::ggml::scratch_bytes()`（`ggml_dispatch.cpp`），所以 `program_impl.h` 在预热解码中量 graph 内存时把它从 graph 的数字里减去，不算作 graph 内存（见上面“平面缓冲与图预留”）；`registry.cpp` 的 mem-trace 不单列它，它包含在 `ggml scratch` 里。
- 存活时间与峰值：不变（缓冲存活到引擎结束；64 KiB）。
- 寄存器：融合 norm 在 block 512 时 50 个（上游 40），block 256/128 时 43 个（上游 40），d2048 26 个（上游 22），每个 SM 驻留的 block 数不变；它多做了量化（每个值一次 IEEE 除法）。T62 见上。
- 吞吐：未测量。按代码计数，Qwen3.5-9B Q5_K_M（8 个注意力层、24 个 GDN 层；gate/up 对 69 MB，超过 64 MiB，走非融合路线）每个 token 少 88–96 个启动：注意力层的投影 16–24、各层的 gate/up 32（T62），量化 40（T63）。32 层全注意力的 8B Q4_K_M（gate/up 对 66 MB，走融合 SwiGLU）少 128 个，Q5_K_M 少 160 个。按每个 graph 节点约 1.86 us（此前在 RTX 5090 上校准时拟合出的值，不是对这些 kernel 的测量）估计，9B 约 0.16–0.18 ms，8B 约 0.24–0.30 ms。9B 的基数是实测数据推出的 5.68 ms/token（`surogate/serve/tools/bench/results/2026-09-11-local-models.json` 的 `qwen9`：RTX 5090，物理 GPU 7，512 个提示 token、128 个输出 token、单路，(p50 延迟 797.9 ms − TTFT 76.5 ms) / 127），节省的估计约为它的 3%。节省的数字都是估计，以下面的测量为准。

### 本机检查

2026-12-22，4 vCPU 虚拟机，无 GPU，nvcc 13.5（只编 sm_120a），GCC 13，与其他会话共用机器：

- `fork/native/serve/ggml/ggml_decode_fusion.cu` 与改过的 `ggml_swiglu.cu` 用 `sinfer_ops` 的选项编译通过；`ggml_dispatch.cpp`、`targets/{llama,qwen3_5,gemma3}/impl/variant.cpp`（展开 `text_context_impl.h` 与 `residual_policy.h`）和 GPU 测试做了语法检查。没有链接，也没有在 GPU 上运行。
- ptxas：所有新 kernel 0 字节栈、无 spill、无本地内存。
- `fork/patches/tests/native/test_ggml_decode_fusion.py`：主机检查、上游代码的摘要 pin、上游改动处的 pin，以及找到 nvcc 时的 SASS 浮点指令数比较。
- 主机检查编译的是 kernel 与调用处实际使用的三个不依赖 CUDA 的头文件，不是它们的转写：`ggml_q8_planes_arith.h`（量化算术与融合 norm 的 lane 布局：每 lane 两个值、`kPairLanes` 宽的 shuffle 段、code 与 ds 的下标）、`ggml_decode_ranges.h`（T62 的准入、启动表和每个 block 的行选择）、`ggml_norm_q8.h`（窗口、每线程的绑定、norm 的 kernel 选择）。它逐 lane 模拟整行的量化并与上游 kernel 的转写逐位比较（覆盖融合 norm 接受的每个宽度），用真实的 `ranges::build` 与 `ranges::pick` 检查每一行选中正确的段与指针，把 `ranges::admits` 与从 `ggml_linear.cu` 的 `run_dense` 中取出的条件原文比较，检查窗口只给一个 norm 上膛、关闭或析构后解除绑定、绑定不跨线程。pytest 另外 pin 住 kernel 使用这些头文件（`q8_store_pair` 里没有自己的 lane 宽度或下标）。
- 主机检查覆盖不到的是这些头文件周围的设备代码（shuffle、加载与存储、K-quant 点积）以及三个上游调用处的接线（例如 `ggml_swiglu` 中 gate 与 up 输出的顺序），这些只有 GPU 测试检查。
- 变异检查（在副本中每次植入一处改动，跑整个 pytest 文件，nvcc 在 PATH 上）：段选择差一、段起点错位、组宽改成 32 lane、ds 下标改成 `>> 5`（头文件中或 kernel 中）、`pair_amax` 漏掉绝对值、`close()` 不清除绑定、按指针查找时不比较 token 数、准入条件 `rows <= 4096` 改成 `<`、norm 选择的 `d <= 256` 改成 `<` 或 d2048 不看偏移，都至少让一项失败。`ds_lane` 改成每段两个 lane 存储不会失败：两个 lane 存同一个值，结果不变。交换 `ggml_swiglu` 中 gate/up 输出的变异只有 GPU 测试能发现。

### RTX 5090 上的测量

```bash
make serve-test-build
# 正确性：应打印 ok。它比较融合启动与上游启动（逐位），并以子进程在 00 10 01 11 四种设置下
# 运行三个上游调用处（ggml_linear_projections、ggml_swiglu 的 gate/up 路线、swiglu_decode），
# 每种设置的全部输出都应与 00 逐位相同，且打开的开关确实产生了融合启动（stderr 打印次数）。
cd csrc/build-serve && ctest -R '^sinfer_fork_ggml_decode_fusion_test$' --output-on-failure && cd -

# 每个 token 的时间：同一张卡、同一构建，四种设置 00 10 01 11（T62 T63），每种至少 3 次。
# 记录 GPU 序号、PCIe 宽度、功率上限（400 W 与 575 W 各一组）与采样到的 SM 时钟。
nvidia-smi --query-gpu=index,pci.bus_id,power.limit,clocks.sm --format=csv
for s in 00 10 01 11; do
  SUROGATE_SERVE_ROUND_TIMING=1 SUROGATE_FORK_GGML_FUSED_PROJECTIONS=${s%?} SUROGATE_FORK_GGML_NORM_Q8=${s#?} \
    surogate serve models/Qwen_Qwen3.5-9B-Q5_K_M.gguf --port 8000 --served-model-name bench --no-thinking \
      --max-model-len 4096 --max-num-seqs 1 --no-prefix-reuse 2> serve_$s.log &
  # 等待服务就绪后：
  python fork/patches/bench/ggml_decode_fusion_client.py run --model bench --seconds 90 --out fusion_$s.json
  kill %1; wait
done
# 读法：serve_$s.log 中每 5 秒一行 "round-timing: ... decode <ms>ms/<rounds>"；
# 丢掉前两行（预热），其余行的 ms 之和除以 rounds 之和是每轮的毫秒数。一个 lane 时一轮是最多 8 个 token 的链式 burst
# （SUROGATE_SERVE_BURST_CAP 默认 8），所以它只用于设置之间的比较；每个 token 的毫秒数取 90 秒除以客户端打印的
# completion_tokens（含 prefill 与请求之间的间隔，偏大）。
# 输出：四个文件两两比较都应打印 IDENTICAL。
python fork/patches/bench/ggml_decode_fusion_client.py compare fusion_00.json fusion_11.json
python fork/patches/bench/ggml_decode_fusion_client.py compare fusion_00.json fusion_10.json
python fork/patches/bench/ggml_decode_fusion_client.py compare fusion_00.json fusion_01.json

# 启动数：每种设置在解码中段录 10 秒，按 kernel 名统计每个解码轮的实例数。
nsys profile --cuda-graph-trace=node --delay 30 --duration 10 -o fusion_$s \
  surogate serve models/Qwen_Qwen3.5-9B-Q5_K_M.gguf ...   # 同上，另开 client
nsys stats -r cuda_gpu_kern_sum fusion_$s.nsys-rep
```

同样的四种设置还应在 TinyLlama-1.1B Q5_K_M、Qwen3.5-0.8B Q4_K_M、一个 Llama-3-8B 或 Qwen3-8B 的 Q4_K_M 和 27B UD-Q4_K_M 上各跑一次：小模型受启动约束最强，27B 走 T62 的 gate/up 路线。另外在一个非 GGUF 模型（例如 Qwen3-8B 的 BF16 或 NVFP4 检查点）上只比较 00 与 01：T63 在那里只有代价（norm 多写平面，没人读），ms/token 不应变慢，nsys 中的 norm kernel 换成 `rmsnorm_q8_*`、量化实例数不变。

判定：

- 证实：比较全部 IDENTICAL；nsys 中每个解码轮的 `quantize_q8_1_planes_kernel` 实例数按上表减少（Llama/Qwen3 每层少 2，Qwen3.5 每个注意力层少 2、每个 GDN 层少 1），`dense_decode_kernel` 换成 `dense_decode_ranges_kernel`；ms/token 在 3 次运行的离散之外下降。只有 T62 或 T63 单独达到时，只打开那一个。
- 否定：任何一次比较 DIFFERENT（停用并报告，这是缺陷）；或者 ms/token 没有下降、变慢。T62 在 Q4_K + Q6_K 混合的层上变慢时，看 nsys 中 `dense_decode_ranges_kernel<5, false>` 与原来三个 `dense_decode_kernel` 的时间之和。
- 否定（T63）：非 GGUF 模型在 01 下比 00 慢超出 3 次运行的离散。那时要先只在 GGUF 层打开窗口，再考虑默认打开。
- 两项都证实且在所有模型上（包括非 GGUF 模型）都不变慢时，可以考虑默认打开。

## GGUF K-quant 多列解码（ledger T58）

开关 `SUROGATE_SERVE_GGML_DECODE_COLUMNS`，默认关闭（`0`）。只影响 GGUF/GGML 的 Q4_K、Q5_K、Q6_K 权重在 2–8 列（MTP 或 DFlash 的验证轮、几个用户的解码轮）的 decode；T=1、其他格式（IQ4_XS、Q8_0 等）和所有 prefill 路线不变。

| 变量 | 取值 | 输出 |
|---|---|---|
| `SUROGATE_SERVE_GGML_DECODE_COLUMNS` | `0` 或不设：上游路线（默认）；`1`：lean kernel；`2`：plain kernel（上游 `dense_k_dots` 放宽到 batch 的列数） | 三个取值逐位相同 |
| `SUROGATE_SERVE_GGML_DECODE_COLUMNS_MAX` | 2–8，默认 4：最宽接管的列数 | 逐位相同 |
| `SUROGATE_SERVE_GGML_DECODE_COLUMNS_MIN_ROWS` | 默认 4096：从 T=3 起，行数不超过它的矩阵留在上游路线；T=2 不论大小都接管 | 逐位相同 |
| `SUROGATE_SERVE_GGML_DECODE_COLUMNS_ROWS_PER_BLOCK` | `1`（默认，一个 warp 一个 block，与上游相同）或 `4`（四行一个 block，至多 64 个寄存器） | 逐位相同 |

四个变量在进程第一次走 K-quant decode 时读取一次。开关打开（`1`、`2`）时非法值抛 `std::invalid_argument` 并写出变量名；开关关闭（`0` 或不设）时另外三个变量不读，残留的非法值也不影响运行。因为结果逐位相同、但速度未在卡上测量，开关保持默认关闭，等 owner 用下面的测量决定。

### 问题

在一张 RTX 5090 上（`surogate/serve/BENCHMARKS.md` 第 676 行，2026-09-04，GPU 0），`unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_M 在 1 个用户、`--spec mtp` 下 `--draft-tokens 1/2/3` 分别是 83.3 / 76.9 / 69.9 tok/s：多一个草稿 token 反而更慢。按代码阅读，原因在 K-quant 的验证宽度：

- `ggml_linear.cu` 的 `run_dense`：T≤2（以及行数 ≤4096 时 T≤4）用 `dense_decode_kernel`，grid 是 (行, 列)，每个 warp 只算一行一列，所以每多一列就把整个权重再读一遍。1.04 GB 的 Q6_K 词表头（248320×5120）一定放不进 96 MB 的 L2，第二列只能再从 DRAM 读。73 MB 的 Q6_K down projection（5120×17408，5120 × 68 × 210 B）和 5120×6144 的 o projection 比 L2 小：同一次 launch 里第二列的读有多少由 L2 供给是未知数，要由下面 bench 的 cold/warm 对照与 `dram__bytes_read.sum` 回答。
- T=3–8 且行数 >4096 时走 int8 tile `<16, 8>`：32 个线程负责 16 行，5120 行的矩阵在 170 个 SM 上只有约 1.9 个 warp/SM。
- 融合的 SwiGLU（`ggml_swiglu.cu`）同样：T=2 用 `swiglu_k_dual_kernel`（一次两列），T≥3 用 `swiglu_k_tile_kernel`（32 线程 16 行）。
- 本机用 ptxas 确认：sm_120a 与 sm_89 每个 SM 至多驻留 24 个 block（`__launch_bounds__(32, 25)` 被 ptxas 忽略并告警）。一个 warp 一个 block 的 kernel（上游的 `dense_decode_kernel` 也是）因此每个 SM 最多 24 个 warp，5120 行的投影（170 个 SM 上 30.1 个 warp/SM）要跑两波。

### 做法

fork 的 kernel（`fork/native/serve/ggml_columns_kernels.cuh`）一个 warp 算一行权重的所有列，每次 launch 每行权重只读一次。上游只保留两个钩子：`run_dense` 的 K-quant 分支和 `swiglu_decode_launch` 在量化 activation 平面之后调用 `surogate_fork::ggml_decode_columns_linear` / `ggml_decode_columns_swiglu`，返回 true 就结束（开关关闭、T=1、其他格式、四列以上的混合 gate/up 时返回 false，不 launch 任何东西）。`run_dense` 覆盖普通 linear、`linear_add`、共用一次量化的注意力投影（`ggml_linear_projections`）、`ggml_project_rows` 和 LM head。SwiGLU 的接纳仍由上游的 `swiglu_decode_admits` 决定。

- plain kernel（`=2`）直接调用上游的 `dense_k_dots<Codec, T>`（只把它的 `static_assert` 从 1、2 放宽到 1..8）。每列的代码就是 `dense_k_dot` 的代码。
- lean kernel（`=1`，`fork/native/include/surogate_fork/ggml_columns_dot.cuh`）做同样的浮点运算，顺序也相同，但减少 shuffle。上游在每个 group 的所有 lane 里算 dot 与 sum（各两次 xor shuffle），再把每个 group 的 s、v 广播给全部 32 个 lane（每个 group 两次 shuffle），所以 32 个 lane 重复跑两条 FMA 链。lean 先把精确的整数和在一个 group 的 lane 之间做 reduce-scatter（Q4_K/Q5_K 把 dot 与 sum 打包成一个字：dot·2^13 + sum，在 |sum| ≤ 32·128、|dot| ≤ 32·31·128 内精确），每个 lane 拿到一列的总和并按上游的表达式算出 v（Q6_K 也算 s）。每条链 (列, 奇偶) 只在一个 lane 里跑：Q4_K/Q5_K 每个 group 拉一个字（v），s 由链 lane 自己读；Q6_K 拉两个字（s、v）。FMA 链、顺序和最后的加法都是上游的。
- 输出写法与 `dense_decode_kernel` 相同（`__float2bfloat16_rn(acc + (accumulate ? out : 0.0f))`）；SwiGLU 先把 gate 与 up 各自舍入为 BF16，再与 `swiglu_k_dual_kernel` 一样做激活。
- 默认路线表（开关打开、默认值）：T=2 全部接管；T=3、4 接管行数 >4096 的矩阵，行数 ≤4096 的留在上游的重读路线（那里每列多出的 warp 可能比省下的读更有用，未测量）；T≥5 留在上游的 tile。

### 数值

所有开关取值的输出都与 T=1 的 launch 逐位相同，这也是上游 batch-invariance 测试的要求（`test_ggml_k.cpp` 的 `run_consistent_columns` 把 T=1–8、9、17、… 与一次 300 列的 launch 逐位比较，`run_swiglu` 把融合 SwiGLU 与分开的投影逐位比较）。因此开关不影响 greedy 输出，也不影响 MTP 的接受率。

无 GPU 的证据（`fork/patches/tests/native/test_ggml_decode_columns.py`，`fork/dev test patches`）：从上游源码截取 `dense_k_dots` 和它调用的 codec 成员，与 lean kernel 一起编译成主机 C++，每个 warp 以 32 个 lane 在 ucontext 上锁步运行（每次 shuffle 都等全部 lane 到达），FMA 用 `std::fmaf`，`-ffp-contract=off`。Q4_K、Q5_K、Q6_K，T=2–8，K = 1、3、5 个 superblock，随机和极端的权重与 activation：lean 与 plain 的每一列都与该列单独的 `dense_k_dots<Codec, 1>` 逐位相同（2026-12-22，本机 1890 列，0 处不同，约 8 秒）。故意改坏 lean kernel 的三种方式（把链中的 FMA 换成乘加、倒转 Q6_K 的 group 顺序、改动最后的加法）都会让它失败。设备端：本机 SASS 中 lean 与 plain 的 FFMA/FMUL 数量与上述表达式一一对应（没有额外收缩出的 FFMA），设备上的逐位结果由下面的 GPU 测试确认。

### 资源与本机编译

2026-12-22，4 vCPU 无 GPU 的虚拟机，nvcc 13.5，按 `sinfer_ops` 的编译选项（`-std=c++20 -O3 -lineinfo --compress-mode=size`，无 fast-math）。

- 编译时间：`ggml_dense_columns.cu`（84 个 kernel）约 1 分钟、`ggml_swiglu_columns.cu`（156 个 kernel）约 3 分钟，各为 sm_120a 单一架构；默认的 `89;90a;120a` 约为三倍。
- 寄存器与 spill（ptxas `--resource-usage`，sm_120a）：线性投影在 T≤4 的全部 36 个 kernel（三种格式 × 三种列数 × 两种 kernel × 两种 block）都是 0 spill；一行一个 block 时 62–80 个寄存器（每 SM 24 个 warp，受 block 数限制），四行一个 block 时 ≤64（每 SM 32 个 warp）。spill 只出现在 Q6_K 的 5–8 列四行 block 上（12–48 B）。SwiGLU：Q4_K/Q4_K 与 Q5_K/Q5_K 在 T≤4 为 0 spill；Q6_K/Q6_K 与含 Q6_K 的混合对在 T=3、4 有 4–16 B 的 spill store；T≥5 spill 较多（plain 最多 388 B，lean 最多 152 B）。
- 每个 superblock 的指令（`cuobjdump -sass` 中主循环的计数除以展开的 2，sm_120a；2、4 列取一行一个 block 的 kernel，8 列取四行一个 block 的）：

| kernel | 列数 | 指令 | SHFL |
|---|---:|---:|---:|
| 上游 `dense_decode_kernel`，Q4_K（每列一次 launch） | 1 | 72 | 12 |
| 上游 `dense_decode_kernel`，Q6_K（每列一次 launch） | 1 | 101 | 17 |
| Q4_K plain | 2 / 4 / 8 | 99 / 164 / 303 | 24 / 48 / 96 |
| Q4_K lean | 2 / 4 / 8 | 89 / 109 / 188 | 6 / 7 / 14 |
| Q6_K plain | 2 / 4 / 8 | 131 / 202 / 366 | 34 / 68 / 136 |
| Q6_K lean | 2 / 4 / 8 | 104 / 148 / 247 | 17 / 34 / 68 |

估算（未测量）：在 1.79 TB/s、170 个 SM、2.4 GHz 下，每个 SM 每个时钟分到约 4.4 B，一个 Q4_K superblock 行（144 B）约 33 个时钟、Q6_K（210 B）约 48 个时钟；4 个调度器每时钟发射 4 条 warp 指令，shuffle 每时钟 1 条。按这个估算，plain kernel 在 T≥3 受 shuffle 限制（Q4_K 4 列 48 条 > 33 个时钟），lean kernel 到 T=4 仍在带宽之内（Q4_K 109 条指令 ≤ 132、7 条 shuffle），T=8 时两者都受发射限制。400 W 下时钟约 2.0 GHz，余量更小。这些只是估计，以下面的测量为准。

- 内存：没有新的分配。kernel 读的是上游已经量化好的 activation 平面（workspace 公式不变）；SwiGLU kernel 每个 block 只有 2·行数·列数·2 B 的静态 shared memory。

### RTX 5090 上的测量

构建目录用 `make serve-test-build` 的 `csrc/build-serve`（`SERVE_TEST_CUDA_ARCH=120a`）。

```bash
# 1. 正确性：上游的条目加 fork 登记的三个开关条目（lean、plain、lean 四行一个 block；
#    每个都设 MAX=8、MIN_ROWS=0，让 2-8 列的每个 K-quant batch 都走 fork kernel）。
python csrc/src/testing/serve/ops/linear/ggml/gen_fixture.py   # 测试 fixture，写到 /tmp/surogate_ggml_test
make serve-test-build
cd csrc/build-serve && ctest -R '^sinfer_linear_ggml_k(_columns_.*)?_test$' --output-on-failure && cd -

# 2. 列数扩展：27B 的形状，T=1,2,3,4,8，上游、dense（上游 dense_decode_kernel 在每个 T 直接 launch）、
#    lean1/lean4、plain1/plain4、mmvq。上游的 tile 在 T≤2 不计时（ggml_linear.cu 不对外暴露它）。
#    先锁定时钟或记下功耗上限；同一张卡上跑完整组。NCU=1 另外记录每个 kernel 的 DRAM 字节。
fork/native/bench/ggml-columns/run.sh csrc/build-serve --repeat 31
NCU=1 fork/native/bench/ggml-columns/run.sh csrc/build-serve --repeat 1 --cache cold --tokens 1,2,4

# 3. 端到端：同一个 GGUF 文件（BENCHMARKS.md 那一行的 unsloth/Qwen3.8-27B-GGUF UD-Q4_K_M）、1 个用户，
#    草稿数 1/2/3，开关 0、1、2 各起一次服务，用该文件测 83.3 / 76.9 / 69.9 时的同一个 1 用户客户端
#    测 decode tok/s；再以 --spec none 起一次，比较 greedy 输出。
for mode in 0 1 2; do for d in 1 2 3; do
  SUROGATE_SERVE_GGML_DECODE_COLUMNS=$mode surogate serve <Qwen3.8-27B-UD-Q4_K_M.gguf> \
    --spec mtp --draft-tokens $d --max-num-seqs 1
done; done
```

怎么读：

- 第 1 步四个条目都要通过。任何一个失败都说明某一列与 T=1 不再逐位相同，必须当作缺陷处理，不能放宽。fixture 目录（`SINFER_GGML_FIXTURE_DIR`，默认 `/tmp/surogate_ggml_test`）里没有 `gen_fixture.py` 的文件时，测试只跑零权重的用例（输出与 lane 算的是哪一列无关）并在 stderr 写“Only built-in zero-weight cases ran”；fork 的三个条目因此判为失败（`FAIL_REGULAR_EXPRESSION`），上游自己的条目仍判为通过。
- 第 2 步的 `columns.csv`：`bitwise` 列，上游、dense、lean、plain 的每一行都应为 1；mmvq 的这一列回答“mmvq 是否与 `dense_k_dot` 逐位相同”（按代码阅读不会相同：它的 K 划分随列数变化，用的是 `block_q8_1` 的 activation）。`vs_upstream_T1` 是相对于上游 T=1 的时间。证实：lean 或 plain 在 down（5120×17408 Q6_K）和 head（248320×5120 Q6_K）上 T=2 不超过 T=1 的约 1.1 倍，且明显低于同一 T 的上游；在 gate_up 与 gate（17408×5120 Q4_K）上 T=3、4 低于上游的 tile。`dense` 行在 T=3、4 给出这些行数 >4096 的形状上重读路线的时间，与 `upstream`（tile）对照，就是上游自己的分界（T≤2，或行数 ≤4096 时 T≤4）在 27B 形状上的测量，也是 `MIN_ROWS` 默认值的依据。证伪：fork 的行在 T=2–4 不快于上游，或 cold 与 warm 一样快（说明权重本来就由 L2 供给，重读不是瓶颈）。`blocks_per_sm` 与 `waves` 给出 fork kernel 的驻留，按 kind 不同：`linear` 一行一个 block（1 个 warp）应为 24（受每 SM 24 个 block 的上限），四行一个 block（4 个 warp）应为 8；`swiglu` 每行有 gate、up 两个 warp，一行一个 block（2 个 warp）应为 16，四行一个 block（8 个 warp）应为 4。四种情形都是每 SM 32 个 warp；swiglu 的 16 与 4 来自 64 个寄存器的上限（本机 ptxas 显示这些 kernel 都用到 62–64 个），若卡上读到更大的值，说明寄存器更少，不是错误。`ncu.csv`：fork kernel 的 `dram__bytes_read.sum` 应在每个 T 都约等于权重字节，上游的 `dense_decode_kernel` 在 T=2 应约为两倍（除非矩阵留在 L2）。
- 第 3 步：开关 1 或 2 时 `--draft-tokens 1` 应高于 83.3 tok/s；若 2、3 个草稿超过 1 个草稿，说明验证宽度确实是之前变慢的原因。greedy token 必须与 `--spec none` 完全相同。9B Q5_K_M 的 MTP 1 行（BENCHMARKS.md 221.9 tok/s）做同样的对照。只有这些结果都在同一张卡、同一功耗上限下测得之后，才能讨论改变默认值。
- 收益的预期只是计算（未测量）：27B GGUF 的 MTP 1 约 +5% 到 +30%，其中确定的部分是 Q6_K 词表头每多一列约 0.58 ms 的重读；UD-Q4_K_M 中的 IQ4_XS 与 Q8_0 对象不受影响。

## 服务端 nucleus 与宽采样的 FP32 归一化（ledger T42）

ledger T42，开关 `SUROGATE_SERVE_SAMPLER_FP32=1`，默认关闭（每个进程读一次）。路线图 serve R6 的第一阶段。

上游的两条全词表采样路线逐个 token 用 FP64 计算概率质量：`sampling_untruncated_exact`（`csrc/src/serve/ops/kernel/sampling_exact.cuh`，不截断的投机验证列）与 `sampling_sorted`（`sampling_sorted.cuh`，`top_k` 未设或大于 20 的 nucleus 行和宽验证列）每个 token 做一次 `exp((double(x) - max) / T)`，在 double 中求和；`sampling_sorted` 之后还由持有 nucleus 边界的那一个线程用 FP64 串行重扫它的连续分段（support / 256 个 token，128,256 词表时约 501 个）。RTX 5090 的 FP64 吞吐是 FP32 的 1/64。受影响的是 Llama 3.x 的默认采样（`top_p` < 1、`top_k` 未设）的每一轮解码与每一次 DFlash/MTP 验证列，以及客户端把 `top_k` 设为 0 或大于 20 的请求；Qwen 的默认 `top_k=20` 走有界候选路线，不受影响。

fork 的改动：两个启动点（`ops/launcher/sampling.cu` 与 `ops/launcher/speculative_round.cu`）各多一行 include，启动行改成 `surogate_fork::sampler::select(<上游 kernel>)<<<...>>>(...)`：开关为 1 时返回 fork 的 kernel（grid、block、参数相同），否则返回上游的 kernel。fork 的 kernel（`fork/native/include/surogate_fork/sampler_fp32.cuh` 与 `sampler_fp32_speculative.cuh`）是上游两个 kernel 的副本，只把两个设备函数换成 `sampling_untruncated_fp32` 与 `sampling_sorted_fp32`：

- 每个 token 的质量项在 FP32 中计算，参数无误差地带进 `exp2f`：`x - max` 用 TwoSum 拆成两个 float，`log2(e) / T` 每行在 double 中算一次再拆成两个 float，乘积的舍入误差由 FMA 精确取回，最后用一次 FMA 乘上 `1 + b_lo·ln2`（`surogate_fork/sampler_fp32.h` 的 `mass_term`）。剩下的只有 `exp2f` 自身的误差（CUDA 文档为 2 ulp）和最后一次 FMA。
- 每个线程用 Neumaier 补偿求和，把（和，补偿）作为一个 double 交给上游的 256 路 double 归约（`exact_sum`）和 256 项 double 扫描；这些是每个线程几次 double 加法，不是每个 token。
- nucleus 边界：整个 block 以每次 256 个元素重扫边界所在的分段，用 double 的 block 内前缀和，取第一个累积质量达到 `top_p × total` 的元素；保留上游的回退：舍入使得到分段末尾仍未达到目标时，support 在分段末尾结束，归一化常数是重扫的累积质量。
- 其余（support 的二分查找与 `min_p` 下限、Gumbel 键、RNG purpose、并列时的顺序、候选判断）与上游逐行相同，由 pin 检查。

结果：采样出的 token 是同一个 support 上同一次 Gumbel-max 抽取，所以只要 nucleus 边界相同就逐位相同；边界只可能在“判决带”内不同，即精确的累积质量与 `top_p × total` 之差在 6e-7 × total 以内时。在边界与精确边界相同（不截断路线和 `top_p` ≥ 1 时总是如此）的前提下，候选概率（投机接受用它与 24 位均匀数比较）与精确值之差不超过 1.1e-6。边界不同时 support 多出或少掉整个 token，归一化常数至少差一项，处在边界上的候选会进入或离开 support（概率从 p 变成 0，或从 0 变成 p），概率之差可以远大于这个界限。因此每列的接受判决不同的概率至多为 1.1e-6 加上这一行的 `top_p × total` 落入判决带的概率。不是逐位相同，速度也没有在卡上量过，所以默认关闭。

不在范围内：路线图 R6 的列并行验证（grid 为 (chunks, k+1, rows) 的归一化 kernel；接受 kernel 仍是每行一个 CTA、逐列串行）和第二阶段（只在第一次拒绝时抽残差，需要新的 RNG purpose）都没有做。R17 的有界 top-128 与证书是另一个改进项。

内存的四个方面：分配不变（没有新的 workspace，没有运行时分配）；存活时间不变；峰值：每个 CTA 的共享内存多 16 字节（`SortedFp32Scratch` 比上游的 scratch 多一个 double 和两个 int）；吞吐见下文的 5090 测量。

### 本机检查

2026-12-22，4 vCPU 虚拟机（与其他会话共用），无 GPU，GCC 13.3、clang 18，nvcc 13.5.79。

- `fork/patches/tests/native/test_sampler_fp32.py`（`fork/dev test patches`）编译并运行 `fork/native/tests/host/sampler_fp32_check.cpp`：kernel 调用的算术（`sampler_fp32.h`）用主机编译器和 `-ffp-contract=off` 编译，逐线程重放两个 fork kernel 和上游 FP64 代码的 block 结构，与 long double 参照（64 位尾数，升序 Kahan 求和）比较。分布：151,936 与 32,000 词表上的平坦、带噪声的平坦、单峰加长尾、σ = 1/3/10 的高斯、Zipf、[-80, 20] 宽范围、大量并列、质量集中在深处、双峰、绝对值约 2000 的 logit，全部舍入为 BF16；温度 0.05、0.6、1.0、1.7；`min_p` 0 与 0.05；`top_p` 取 0.5、0.9、0.95、0.999，另外取恰好落在累积质量台阶上的值（对抗情形）；设备 `exp2f` 按每次调用 −2、0、+2 ulp 和每次调用随机 [−2, 2] ulp 建模。结果（`MEASURED` 行）：

| 量 | fork FP32 | 上游 FP64 | 界限 |
|---|---|---|---|
| 单个质量项的最大相对误差 | 3.53e-7 | — | 3.58e-7 |
| 不截断路线全词表质量的最大相对误差 | 2.38e-7 | 1.5e-14 | 6e-7 |
| 不截断路线候选概率的最大绝对误差 | 3.66e-7 | 3.0e-8 | 1.1e-6 |
| nucleus 归一化常数的最大相对误差（边界相同时） | 2.38e-7 | — | 6e-7 |
| nucleus 候选概率（最可能的 token 与边界 token）的最大绝对误差（边界相同时） | 3.86e-7 | — | 1.1e-6 |
| `top_p` 取 0.5/0.9/0.95/0.999 时边界与精确边界不同 | 3072 次中 15 次（都来自 ±2 ulp 建模；精确 exp 下与上游 768 次中 0 次不同） | 768 次中 0 次 | 全部在判决带内 |
| `top_p` 落在累积台阶上时边界与精确边界不同 | 2764 次中 473 次（精确 exp 下与上游 691 次中 29 次不同） | 691 次中 0 次 | 全部在判决带内 |
| 接受判决，10^6 次 24 位均匀数（12 种分布 × 83,333） | 0 次与精确概率的判决不同 | — | 期望不同次数 + 5σ + 1 |

负对照：同样的路线改用普通的 FP32 `exp((x - m) / T)`（不做无误差参数），在一个构造的两级分布上（深层 logit 8.9375、T = 0.9，商的 FP32 舍入误差 4.75e-7，深层占质量的 87% 以上）总质量相对误差为 5.67e-7，超过单项界限；fork 的是 2.0e-7。这说明界限依赖无误差参数，也说明在常见分布上普通 FP32 的误差与 fork 的同一量级，无误差参数只把最坏情况压低约 3 倍。

- 同一测试还编译并运行 `fork/native/tests/host/sampler_fp32_device_check.cpp`：上面的重放是另写的主机代码，这一项运行源码里的设备函数本身。测试从源码中截取上游的 `sampling_sorted`、`sampling_untruncated_exact` 及它们调用的辅助函数（RNG、Gumbel、排序键、调整后的 logit、`exact_sum`、`exact_max`、`SamplingConfig`）和 fork 的 `sampling_sorted_fp32`、`sampling_untruncated_fp32`，用一个主机线程上的 256 个纤程运行一个 block（`fork/native/tests/host/probe_fibers.h`，`__syncthreads` 是它们的 barrier，`atomicMin` 用 `std::atomic_ref`）。四项检查：
  1. 在 151,936 与 128,256 词表的近平坦行（以及 `top_k` 70,000）上，用 long double 参照把 `top_p` 放在两个累积质量的正中间，使边界落在线程分段的第 0、1、255、256、257、400、511、512、550 和最后一个元素（分段长 594、501、274，即第一、第二、第三个 256 元素块）。fork 与上游都必须给出恰好的 support，fork 的归一化常数与候选概率在界限内，token 与上游相同；exp2f 按精确、+2、−2 ulp 和随机建模。
  2. 未达到目标的回退：第一遍的项 +2 ulp、重扫的项 −2 ulp，`top_p` 放在两者之间，support 必须在第一个分段末尾结束，归一化常数等于重扫的累积质量。
  3. 32,000 与 4,099 词表的普通行（含 `min_p`、`top_k`、`top_p` = 1 带候选）：边界只在判决带内不同，相同时归一化常数、概率与 token 一致。
  4. 不截断路线（151,936 词表）：token 与上游相同，概率在界限内。

  另有四个变异测试：把重扫中的 `running += scratch.mass[kSamplerBlock - 1];` 删掉、命中时把 support 少算一个、回退时把 support 少算一个、删掉回退分支，每一个都必须让这项检查失败。加这项检查之前，前两个变异在原有的全部测试下都通过（`19 passed`）；现在四个变异都被检出（第一个由第 1、2 项检出，第二个由第 1、3 项检出，后两个由第 2 项检出）。结果（`MEASURED` 行，同一台机器，GCC 13.3）：边界放在正中间的 92 个用例（44 个在第二块，12 个在第三块）全部与精确边界相同，归一化常数最大相对误差 1.50e-7，候选概率最大绝对误差 2.5e-11；普通行 28 个用例边界都与精确边界相同，归一化常数 1.41e-7，概率 2.8e-8；不截断路线 36 个用例概率最大绝对误差 2.1e-11。设备端真实的 `exp2f` 不在其中，卡上的 `sinfer_sampler_fp32_wide_test` 补上这一点（见下文）。
- 同一测试的 pin：两个启动点只改了 include 和启动行；fork 的两个 kernel 等于上游 kernel 经过所列替换后的文本；fork 改写的三个上游设备函数（`sampling_untruncated_exact`、`exact_sum`、`sampling_sorted`）与 282f9901 的摘要相同（上游改动它们时失败，见 [sync.md](sync.md) 的 T42）；改写后的函数保留上游的筛选、Gumbel 键和候选判断，且不再含 `exp(`。
- 用真实编译命令的等价参数（`-std=c++20 -O3 --expt-relaxed-constexpr -lineinfo`，`-gencode arch=compute_120a,code=sm_120a`，serve 根目录、vendor 目录与 fork 头文件目录）为 sm_120a 编译了 `ops/launcher/sampling.cu` 与 `ops/launcher/speculative_round.cu`，用 `nvdisasm -g` 按源码行统计 FP64 流水线指令（DFMA、DADD、DMUL、DSETP、F64 转换、MUFU.RCP64H 等，静态条数）：

| kernel | 上游 FP64 指令 | 其中每个 token 的质量循环 | fork FP64 指令 | 其中每个 token 的质量循环 |
|---|---|---|---|---|
| `sampling_wide_kernel` / `sampling_wide_fp32_kernel` | 155 | 92（`sampling_sorted` 的分段求和）+ 30（串行重扫） | 57 | 0（重扫中每个元素 1 条 F2F，其余是每线程的扫描与每行一次的 `exp_scale`） |
| `speculative_accept_wide_kernel` / `speculative_accept_wide_fp32_kernel` | 267 | 30（`sampling_untruncated_exact`）+ 91（`sampling_sorted` 的分段求和）+ 30（串行重扫），另有每列一次的候选概率 40 + 40 | 86 | 0（每列一次的概率除法 22 条） |

这些是静态计数，不是运行时条数，也不说明速度。没有链接，没有在 GPU 上运行。

### RTX 5090 测量

先确认正确性，再测速度；同一构建只切换开关，锁定或记录 SM 时钟，每组至少 3 次。`make serve-test-build` 的构建目录为 `csrc/build-serve`。

```bash
make serve-test-build
# 正确性：上游测试（开关未设）与 fork 登记的开关为 1 的条目都应通过；
# 两者都运行 wide_speculative_distribution_case 等宽路线用例。
cd csrc/build-serve && ctest -R '^sinfer_speculative_round(_sampler_fp32)?_test$' --output-on-failure && cd -
# 大词表用例（fork/native/tests/test-fork-sampler-fp32.cu）：上游测试的词表只有 257 与 4099，
# 到不了多块重扫。这两个条目在 128,256 与 151,936 词表上运行设备函数（边界在分段的第二、第三块），
# 并在 151,936 词表的全零行上调用公开的 sample()（top_p 0.75，support 恰为前 113,952 个 token）。
cd csrc/build-serve && ctest -R '^sinfer_sampler_fp32_wide(_on)?_test$' --output-on-failure && cd -

# kernel 时间与运行时 FP64 指令数：引擎在 ncu 下运行，客户端发 Llama 默认采样。
# 两次只差 SUROGATE_SERVE_SAMPLER_FP32；B 取 1、8、32（--concurrency）。
for s in 0 1; do
  SUROGATE_SERVE_SAMPLER_FP32=$s ncu --target-processes all \
    --kernel-name regex:'sampling_wide|speculative_accept_wide' --launch-skip 200 --launch-count 100 \
    --metrics gpu__time_duration.sum,sm__inst_executed_pipe_fp64.sum -o sampler_fp32_$s \
    surogate serve <Llama-3-8B FP8 或 Llama-3.2-1B 目录> --served-model-name bench --no-prefix-reuse \
    --max-num-seqs 32 &
  # 服务就绪后：
  python fork/patches/bench/serve_sampling_http.py --url http://127.0.0.1:8080 --model bench \
    --concurrency 8 --temperature 0.6 --top-p 0.9 --top-k 0 --max-tokens 256 --seconds 60
  # 停止服务，然后：
  ncu -i sampler_fp32_$s.ncu-rep --page raw --csv \
    --metrics gpu__time_duration.sum,sm__inst_executed_pipe_fp64.sum > sampler_fp32_$s.csv
done

# 吞吐：不挂 ncu，Llama-3-8B FP8 与 Llama-3.2-1B，--concurrency 1、8、32，开关 0/1 各 3 次。
SUROGATE_SERVE_SAMPLER_FP32=<0|1> surogate serve <模型> --served-model-name bench --no-prefix-reuse --max-num-seqs 32
python fork/patches/bench/serve_sampling_http.py --url http://127.0.0.1:8080 --model bench \
  --concurrency <1|8|32> --temperature 0.6 --top-p 0.9 --top-k 0 --max-tokens 256 --seconds 60
```

读什么，什么算确认、什么算否定：

- `sinfer_sampler_fp32_wide_test` 与 `_on_test` 的输出：`sorted device-function cases: N (M past the first chunk), 0 failures`、`untruncated device-function cases: 12, 0 failures`、`public sample(): 2048 draws, 0 outside the support of 113952`，最后一行 `OK T42 wide-vocabulary cases`；`_on_test` 的 route 应为 `fork FP32`，另一个为 `upstream FP64`。任何 failures 不为 0、有 token 落在 support 之外，或 route 与开关不符，都是否定，开关保持关闭。
- `sm__inst_executed_pipe_fp64.sum`：开关 1 时应接近 0（只剩每线程与每行的几条，量级是每行几百到几千条，而开关 0 时每个 token 有数十条：静态 92 条，路线图按 SASS 估计动态约 26 条）。开关 1 仍有每 token 量级的 FP64 指令即否定本机的 SASS 结论。
- `gpu__time_duration.sum` 的 `sampling_wide_fp32_kernel`：路线图的目标是 B ≤ 32 时每轮 ≤ 50 µs；预计（未测量的估计，路线图）开关 0 时每行约 0.67 ms（128,256 词表）。
- `output_tok_s` 与 `tpot_p50_ms`：路线图的成功标准是 Llama-3-8B ≥ 1.12 倍 tok/s、Llama-3.2-1B ≥ 1.3 倍（路线图估计 Llama-3-8B FP8 每轮少 0.67–0.8 ms，约 +15–18%，未测量）。低于 1.05 倍说明这条路线不是这些负载的瓶颈，开关保持关闭。
- 投机解码（MTP 或 DFlash 模型）：同样的客户端，`--top-p 0.9 --top-k 0` 与 `--top-p 1 --top-k 0`（不截断的验证列），记录每轮接受的 token 数（引擎的投机统计）与 tok/s；开关 0/1 的平均接受长度之差应在两次运行的统计误差内。
- 统计检查（路线图）：固定 logits 下 10^6 次抽样的卡方，FP32 与 FP64 之间 p > 0.01。本机的主机检查对接受判决做了等价的检查（见上表），卡上用同一个 seed 序列重跑即可：同一个 seed 下两种设置产生的 token 序列，在边界不落入判决带时应逐位相同，不同的序列所占比例应与 `top_p` 网格上的边界不同率同一量级。

## 服务端语法掩码的线程池填充与锁页上传（ledger T43）

ledger T43，开关 `SUROGATE_SERVE_CONSTRAINT_THREADS=N`，默认未设（等于 0，上游的串行循环）。引擎绑定采样张量时读取并校验一次（0–64 的十进制整数，其他值让引擎构造失败）。路线图 serve R10 的第一阶段。

上游每一轮解码在逐行的准备循环中通过 `staged_sampling` 调用 `ProgramImplCore::update_constraint`（`csrc/src/serve/family/impl/runtime/program_impl.h`）：受约束的行依次在 worker 线程上让语法匹配器接受新 token、计算下一步的允许 token 位图（JSON schema 用 llguidance，工具调用用 xgrammar），再对这一行的位图（151,936 词表时 4,748 个字、约 19 KB）发一次 pageable 的 `cudaMemcpyAsync`。受约束的轮次 burst 固定为 1，这段主机时间夹在上一轮同步读取结果与下一轮启动之间。

开关 N ≥ 1 时，普通轮、混合轮（只在它的循环会运行时，即 `!speculative_decode`）、MTP 轮与 DFlash 轮的逐行循环之前各调用一次 `stage_constraint_masks(lanes)`：`surogate_fork::constraint::ConstraintMaskStage`（`fork/native/include/surogate_fork/constraint_stage.h`）先等待上一次上传的 event，再在 N 个线程（worker 自己加 N − 1 个线程池线程，用上游的 `sinfer::HostWorkerPool`）上为这一轮所有受约束的行做接受与填充，写进一块与设备位图张量布局相同的锁页内存，然后每段连续的 lane 发一次 `cudaMemcpyAsync`，并按 lane 记下（语法状态，ledger 长度）。`update_constraint` 在空检查之后先查这条记录：匹配时直接取上游本来会算出的设备行指针并返回；任何不匹配（新请求的 `install_sampling`、没有经过准备的 lane）都照常走上游代码。N = 1 时填充仍是串行的，只改变拷贝。

结果逐位相同：每一行的匹配器以相同的顺序接受相同的 token、算出相同的位图，只是线程与时刻不同；采样读到的设备行与上游相同。某一行失败时所有行都会运行，重新抛出的是行号最小的那一行的异常（上游的串行循环最先抛出的也是它），这一轮不上传也不记录任何东西。线程安全依赖于每个请求各有自己的匹配器：llguidance 为每个状态克隆匹配器，并要求它的分词回调线程安全；xgrammar 的匹配器共享一个不可变的已编译语法。默认关闭：结果相同，但唤醒线程有固定开销，下面的主机测量（共用且超载的 4 核主机）中线程池在每一个有效设置下都比串行慢，收益没有被证明。

不在范围内：第二阶段（受约束的轮次拆成“前向到 logits”与“采样尾部”两个 graph，让掩码计算与前向重叠）没有做；MTP/DFlash 轮的投机掩码（`SpeculativeConstraintRound` 在 host callback 中逐行逐列计算）没有改动。

内存的四个方面：分配：一次性分配 lanes × 字数 × 4 字节的锁页内存（`max_concurrency` 为 128、151,936 词表时 2.4 MB），每轮的 pageable 拷贝从每个受约束的行一次变为每段连续 lane 一次；存活时间：锁页区域与引擎同寿命；峰值：主机锁页内存多上述大小，显存不变；吞吐：TPOT，见下文。

### 本机检查与测量

2026-12-22，4 vCPU 虚拟机（Intel Xeon @ 2.10 GHz，与其他会话共用），无 GPU，GCC 13.3、clang 18。

- `fork/patches/tests/native/test_constraint_stage.py`（`fork/dev test patches`；需要 C++20 编译器与 CUDA 头文件，没有时跳过）编译并运行 `fork/native/tests/host/constraint_stage_check.cpp`：两个 fork 头文件按生产代码的方式包含，加上上游的 `core/host_worker_pool.cpp`；CUDA 运行时调用换成记录用的桩（拷贝只在流排空时执行，因此能发现拷贝未完成时改写锁页区的情况）。200 轮随机 lane 集合（4 个线程，64 条 lane，3/4 受约束）中，设备位图行与采样指针都与上游循环的模拟逐位相同；上游 5,905 次拷贝（每个受约束的行一次），fork 3,269 次，恰好是连续 lane 段数，字节数等于受约束的行数 × 19 KB；本轮没有填充的行保持原有字节；还检查了 `consume()` 的匹配规则、失败行的异常与不上传、开关解析和线程池确实使用多个线程。测试的 pin 检查四个调用点、`update_constraint` 中的位置、引擎只在 N ≥ 1 时构造它，以及只有 `sinfer_engine` 编译 `program.h` 且有 fork 头文件目录。
- 用 g++ `-fsyntax-only` 编译了经过 `program_impl.h` 的 `targets/qwen3/impl/variant.cpp`（包含路径同 `sinfer_engine`），没有错误。
- 真实语法的主机时间：`fork/native/bench/constraint-fill/run.sh` 用引擎自己的 `runtime/contract/constraint.cpp`、上游固定版本的 llguidance v1.8.0 与 xgrammar v0.2.6（含 `csrc/cmake/patches/xgrammar-muse-atem.patch`）和 Qwen3-8B 的 tokenizer.json（151,936 的 token 域），每行一个请求、四种工具参数 schema（每行的取值不同），轨迹是按语法分词的参数文档（JSON 20–49 个 token，工具调用 34–63 个），对比上游的串行循环与 fork 的线程池（每轮所有行：接受一个 token，再填充）。测量方法：
  - 各臂按轮交错：每一遍（pass）所有臂从同样的新状态开始，每一轮每个臂各跑一次，顺序随轮次与遍数轮换，主机负载的变化对所有臂相同。线程池臂的比值按轮配对：同一遍同一轮的线程池时间除以串行时间，报告这些比值的中位数（`fraction_of_serial`）与 10、90 百分位。
  - 零对照：第二个串行臂 `serial_control` 做与串行臂完全相同的工作，它对串行臂的比值就是这次测量的噪声底。零对照的中位数比值在 1 ± 10% 以内时这一行判为 `verdict=VALID`，否则为 `NOISY`，那一行的线程池比值不说明任何事。
  - JSON 编译器拿到一个编码回调，与生产中 `Frontend::compile_json_constraint` 传入模型分词器的 `encode` 一样（llguidance 于是通过它分词，而不是用自己的近似贪心分词器）。这里的回调是按词表字节串的贪心最长匹配，不是模型的 BPE 合并：它逐字节可还原（llguidance 对回调的要求），但分词结果可能与模型的不同。回调的调用次数被计数，其中在主线程之外（线程池线程上）的次数单独计数。
  - `TSAN=1` 时另外用 `-fsanitize=thread` 构建并运行一次（16 行、4 个线程）。llguidance 与 xgrammar 没有插桩，它们内部的竞争看不到。

  2026-12-22 在上述主机上运行 `REPEATS=3 PASSES=5`（每个设置每次 100 个 JSON 轮、170 个工具调用轮），运行期间 1 分钟负载 109–138（4 个 vCPU 与其他会话共用，严重超载）。18 个（语法，行数）行全部是 `VALID`，位图全部逐位相同（`MASKS identical`）。三次运行的范围：

| 语法 | 行数 | 串行每轮中位数（ms） | 零对照 | N=1 | N=2 | N=4 |
|---|---|---|---|---|---|---|
| JSON schema（llguidance） | 16 | 0.47–0.54 | 0.94–0.95 | 0.92–0.95 | 1.51–5.99 | 1.30–1.56 |
| | 32 | 0.97–1.19 | 0.95–1.00 | 0.93–1.00 | 1.10–4.43 | 1.09–2.33 |
| | 64 | 2.04–2.31 | 0.99–1.02 | 0.99–1.07 | 1.12–1.45 | 1.07–1.40 |
| 工具调用（xgrammar） | 16 | 0.07–0.10 | 0.91–0.94 | 0.93–0.97 | 1.27–2.48 | 1.34–2.17 |
| | 32 | 0.17–0.22 | 0.94–0.96 | 0.97–0.99 | 1.19–1.38 | 1.17–1.40 |
| | 64 | 0.43–0.53 | 0.99–1.01 | 0.99–1.05 | 1.19–1.32 | 1.20–1.24 |

  （零对照与 N 列是按轮配对比值的中位数。）读法：在这台超载的主机上，线程池在每一个有效的设置下都比串行慢（N ≥ 2 时 1.07–6.0 倍）；N = 1（没有辅助线程，只多了线程池的包装）与零对照无法区分。llguidance 每行约 29–37 µs（带编码回调），xgrammar 约 4–8 µs，仍比路线图引用的 250 µs–1 ms 低一到两个数量级。编码回调：JSON 的接受与填充平均每行每轮调用它 0.5 次，其中 29–33% 发生在线程池线程上，所以生产中依赖的回调线程安全确实被并发地用到；编译四个 schema 与生成轨迹时另有 960 次。TSAN 运行没有报告（0 条 `WARNING: ThreadSanitizer`），期间有 160 次回调发生在线程池线程上。

  这一节的上一版用旧的测量方法（各臂先后整段运行、没有零对照）在负载约 3 时报告过 64 行 JSON 的 N=4 为串行的 0.49–0.54 倍。同一天用同一个旧程序复测：负载 15–16 时四次运行中 N=4 为串行的 0.56–3.53 倍，而做相同工作的 N=1 为 0.51–1.03 倍；负载 139–149 时三次运行中 N=4 为 1.09–1.36 倍，N=1 为 0.75–1.41 倍。旧方法单是臂与臂之间的漂移就能让比值变化约 2 倍。那些数字因此撤回，不作为线程池有收益的证据。线程池在空闲 CPU 多的主机上是否更快没有测量；路线图第一阶段的成功标准（每轮主机掩码时间 ≤ 串行的 25%）没有达到。开关保持关闭，只应在 worker 线程之外有空闲核、并且在那台主机上用本程序得到 `VALID` 且 `fraction_of_serial` < 1 的结果之后才打开。

### RTX 5090 测量

`max_concurrency` 应 ≥ 测试的并发数；同一构建只切换开关，每组 3 次。主机部分先在那台机器上重跑（它的 CPU 与这里不同）：

```bash
# 主机时间（不需要 GPU）：在 serve 构建目录中先构建两个语法库。
cmake --build csrc/build-serve --target surogate_xgrammar surogate_llguidance_build
fork/native/bench/constraint-fill/run.sh csrc/build-serve <Qwen3-8B 的 tokenizer.json>
# 先看每个 (语法, rows) 的 verdict 行：只有 VALID（零对照 serial_control 在串行的 1 ± 10% 以内）的行才算数；
# 再读 VALID 行中各线程池臂的 fraction_of_serial（按轮配对比值的中位数）与 ratio_p10/ratio_p90，
# 以及 encode_calls 行（off_main_thread > 0 表示回调在线程池线程上运行）；最后一行必须是 MASKS identical。
# 想减少干扰时用 CPUS=<cpu 列表> 绑核；TSAN=1 另外跑一次 ThreadSanitizer。

# 端到端：Qwen3-8B，JSON schema 与无约束各一组；N 取 0（上游）、1、4、8。
SUROGATE_SERVE_CONSTRAINT_THREADS=<N> nsys profile --trace=cuda,nvtx,osrt -o constraint_$N \
  surogate serve <Qwen3-8B 目录> --served-model-name bench --no-prefix-reuse --max-num-seqs 64 &
python fork/patches/bench/serve_sampling_http.py --url http://127.0.0.1:8080 --model bench \
  --concurrency <16|32|64> --temperature 0.6 --top-p 0.95 --top-k 20 \
  --json-schema <schema.json> --max-tokens 512 --seconds 60
# 对照：同一服务不带 --json-schema（无约束；客户端此时设 ignore_eos）。
nsys stats --report cuda_api_sum constraint_$N.nsys-rep   # cudaMemcpyAsync 的调用次数
```

读什么，什么算确认、什么算否定：

- `cuda_api_sum` 中 `cudaMemcpyAsync` 的次数：N ≥ 1 时每个受约束的轮次应从“受约束的行数”次降到“连续 lane 段数”次（lane 连续分配时通常是 1）；不降即否定。
- `tpot_p50_ms`、`tpot_p99_ms`：受约束相对无约束的 TPOT 差值，在 N = 0 与 N ≥ 1 之间比较。N ≥ 1 时差值缩小即确认；差值不变说明这段主机时间不在关键路径上，开关保持关闭。路线图估计 16–64 用户时每轮遮住 0.4–16 ms 主机时间（+5–30%，未测量）；本机测得的串行掩码时间在 64 行时约 2 ms，因此卡上能看到的收益大约以此为上限，再加上省去的 pageable 拷贝的主机时间（未测量）。
- nsys 的 worker 线程时间线：第一阶段的目标是每轮主机掩码时间 ≤ 串行的 25%，第二阶段（未实现）的目标是受约束的 TPOT 在无约束的 10% 以内。

## 8-bit AdamW 的 BF16 master 随机舍入

ledger T70，开关 `SUROGATE_FORK_ADAMW8_SR_MASTER=1`，默认关闭（每个进程读一次）。关闭时运行上游的 kernel 实例，sm_120a 的 SASS 与改动前逐条指令相同；打开时结果与上游不同（质量类改动），尚未用 loss 曲线测过。

**问题。** 全参微调用 `optimizer: adamw_8bit`（默认）且不设 `master_dtype` 时，master 就是 BF16 的模型权重（`dsl_model.cpp`：master 默认取模型 dtype；FP32 master 要求 FP32 梯度，`adamw_8bit_optimizer.cpp`）。`flash_adamw_8bit.cu` 用 `p[idx] = T(param)` 存回，即舍入到最近：小于半个 BF16 ulp 的更新全部丢失。|w| ≈ 0.02 时 ulp 是 1.2e-4，lr 1e-6 的一步 Adam 只移动约 1e-6。

**改动。** 两个 kernel 多一个模板参数 `bool kSrMaster = false` 和一个结尾的噪声 key；`kSrMaster` 的实例（只有 BF16）存 `bits(SR(x)) = (bits(x) + r) >> 16`，`r` 是 16 位哈希（`fork/native/include/surogate_fork/bf16_sr_store.cuh`）。对均匀的 `r` 它严格无偏：`bits(x) = 65536 h + l` 时进位概率为 `l / 65536`，相邻两个 BF16 值相差一个 ulp（跨 binade 时也是），所以期望恰好是 `x`；BF16 可表示的值永不移动。噪声只由（种子 `SUROGATE_FORK_ADAMW8_SR_SEED`，默认 0，十进制或 `0x` 十六进制的 uint32，配置构建时检查，见“开关值的检查”；参数名的 FNV-1a；优化器步号；元素在整个 master 中的下标）决定，没有状态：eager 时步号来自主机，graph 下来自每次重放前重写的 `opt_step`，所以每次重放的噪声都不同，恢复训练后与不中断的运行抽到相同的噪声，checkpoint 不需要存任何东西（因此没有用 T24 不进 checkpoint 的 graph 代数计数器）。ZeRO-1 切片传 `elem_offset`，ZeRO-3 分片传 `shard_idx * n`，噪声与 GPU 数无关。LoRA 的 multi-tensor kernel 按张量下标加盐（`lora_dtype: bf16` 时起作用）。`surogate/_fork/adamw8_sr_master.py` 在启动时提示：开关关闭、BF16 master、全参 `adamw_8bit`、lr < 1e-4 时给出警告；开关打开但不起作用时（`adamw`、`normuon`、`cpu_training`、FP32 master）也给出警告。不覆盖：FP16 master（优化器拒绝）、`cpu_training` 的 CPU AdamW。

**本机证据（没有 GPU；nvcc 13.5，sm_120a）。** `cuobjdump -sass` 对比改动前后的 `flash_adamw_8bit.cu`：上游的 6 个实例和初始化 kernel 指令相同。单张量 SR 实例用 `__launch_bounds__(256, 4)`：63 个寄存器、无溢出，与上游实例（60 个）一样每个 SM 4 个 block；multi-tensor SR 实例 68 个寄存器、无溢出（每 SM 3 个 block，上游 64 个寄存器时是 4 个）。每个元素多约 20 条整数指令，LDG/STG 数不变，没有 local memory。主机检查 `fork/native/tests/host/bf16_sr_store_check.cpp`（`fork/patches/tests/native/test_adamw8_sr_master.py`，`fork/dev test patches`）：对 2.9 万个各类浮点数穷举 65536 个噪声值，期望恰好等于 x；噪声的高低字节卡方、跨步/元素/张量/种子的相关、哈希噪声下的均值偏差都在 6 个标准差内；切片与整体抽到相同噪声；模拟的恢复训练逐位相同（以启动计数器为 key 的对照组不相同）。

**CPU 模拟（只模拟 master 的存储，FP32 矩，不是训练）。** `bf16_sr_store_check sim 200000 200 1e-6 1e-5 2e-5 1e-4 1e-3`：20 万个 N(0, 0.02) 权重，200 步 AdamW，梯度 = 固定偏置 + N(0, 1)：

| lr | RN 实现的位移 | SR 实现的位移 | RN 相对误差 | SR 相对误差 | 移动过的权重 RN / SR |
|---|---|---|---|---|---|
| 1e-6 | 0.012 | 0.998 | 0.99 | 0.84 | 1.9 % / 70.7 % |
| 1e-5 | 0.129 | 1.000 | 0.93 | 0.26 | 15.4 % / 97.8 % |
| 2e-5 | 0.255 | 1.000 | 0.86 | 0.17 | 30.2 % / 99.1 % |
| 1e-4 | 0.823 | 1.000 | 0.42 | 0.06 | 87.8 % / 99.8 % |
| 1e-3 | 1.036 | 1.000 | 0.06 | 0.02 | 100.0 % / 100.0 % |

“实现的位移”是位移在 FP32 master 位移上的投影 `<d, d32> / <d32, d32>`，“相对误差”是 `||d - d32|| / ||d32||`。SR 的期望位移等于 FP32 的，代价是每个权重至多一个 ulp 的零均值噪声：lr 1e-6、200 步时噪声仍是位移的 0.84 倍（1000 步时 0.38）。

**显存（算术，未测）。** BF16 master 时每参数 2（权重）+ 2（梯度）+ 2（8-bit 矩）+ 0.125（scale）= 6.1 B；`adamw_8bit` + FP32 master 是 12.1 B，`adamw` + FP32 是 18 B。4B 模型的状态约 24.4 GB / 48 GB / 72 GB（不含激活），32 GB 卡上只有 BF16 master 放得下。开关本身不改变显存；它让 6.1 B 的配置不再丢更新。

**5090 检查（未验证）。**

1. 正确性：`fork/dev test native`，或 `csrc/build/integration-tests '[adamw8-sr]'`。三个用例：BF16 存储与同一 kernel 的 FP32 实例结果的主机舍入逐位相同，8-bit 状态相同；graph 重放以设备上的 `opt_step` 为 key（重放 5、6 步与 eager 的 5、6 步逐位相同）；LoRA 按张量加盐。若只有数值比较失败而状态相同，说明 FP32 与 BF16 实例的浮点运算不一致，报告第一个不同的元素。
2. 速度：同一个全参 BF16 配置，开关 0/1 各跑 50 步，`nsys profile` 后 `nsys stats --report cuda_gpu_kern_sum`，比较 `kFlashAdamW8bitKernel<__nv_bfloat16, true>` 与 `<__nv_bfloat16, false>` 的总时间。估计（未测）：访存受限，±3 % 内；超出则看 ncu 的 `dram__throughput` 与 issue stall。
3. 质量 A/B：Qwen3-1.7B 全参 SFT，`examples/training/full-finetune.yaml` 改 `model`、`learning_rate: 1e-5`、`max_steps: 500`，三组：(a) `optimizer: adamw_8bit`、不设 `master_dtype`/`gradient_dtype`、`SUROGATE_FORK_ADAMW8_SR_MASTER=1`；(b) 同 (a) 但开关为 0；(c) `adamw_8bit` 加 `master_dtype: fp32`、`gradient_dtype: fp32`。记录 train loss、eval loss、峰值显存与步时。支持的结果：(a) 的 loss 曲线在 (c) 的种子间波动内，(b) 明显更高；推翻的结果：(a) 偏离 (c)，或 (a) 与 (b) 没有差别（说明这个停滞在真实训练里不重要）。再用 Qwen3-4B 只跑 (a) 50 步，记录 allocator 峰值（`debug_memory_breakdown`）是否在 32 GB 内。
4. 恢复：(a) 设 `save_steps: 10` 跑 20 步，再从第 10 步恢复跑到 20 步，比较两次第 20 步的权重。开关 0 时也做一次：两次都逐位相同说明 SR 没有破坏恢复；开关 0 时就不相同，则不确定性来自别处（反向中的 atomic 等），SR 的恢复性只能由主机检查说明。

## 蒸馏损失的尾桶 KL

ledger T71，开关 `SUROGATE_FORK_KD_TAIL_BUCKET=1`，默认关闭（每个进程读一次）；`SUROGATE_FORK_KD_TAIL_MIN_MASS` 默认 1e-3。关闭时使用重新归一化的 KD 损失。无论开关状态如何，融合与分块反向 kernel 都只对 `qk > 0` 的条目写入稀疏梯度修正。

**定义。** 上游把 teacher 存下的 top-K logprob 在 K 个条目上重新归一化（“zero” 策略，[docs/guides/distillation.md](../../docs/guides/distillation.md)）。存下的是全词表 log-softmax（`surogate/distill/capture.py` 的 `topk(logits) - logsumexp(logits)`；vLLM 的 `prompt_logprobs` 也是），所以 teacher 落在 top-K 之外的质量 `Q_T = 1 - Σ exp(lp)` 是已知的，sidecar 格式不用改。开关打开时，`Q_T >= min_mass` 的行最小化

`KL_bucket = Σ_k Q_k log(Q_k / p_k) + Q_T log(Q_T / P_T)`，`Q_k = exp(lp_k)`，`P_T = 1 - Σ_k p_k`

即把 teacher 与 student 都合并成 K+1 个结果（K 个保留的 token 加一个尾桶）之后的精确 KL。它是全词表 KL 的**下界**（数据处理不等式），只有 student 在尾部的分布与 teacher 成比例时才相等；不是完整的 KL。对 logit 的梯度：保留的 id 为 `p - Q`，其余为 `p (1 - r)`，`r = Q_T / P_T`；KD 部分对整个词表求和为 0。`P_T` 小于 `min_mass` 时的形式见下面的边界情况。

**边界情况。** K 覆盖整个词表、teacher 尾部小于 `min_mass`（fp16 舍入使其为负时也一样）和被 mask 的行，按 zero 策略计算，与开关关闭时逐位相同（主机探针验证）。`min_mass` 默认 1e-3：sidecar 的 fp16 logprob 每个误差至多 `|lp| 2^-11`，使 `Q_T` 有约 4.9e-4 × 保留部分熵的误差，更小的尾部从 sidecar 中分辨不出。student 尾部小于 `m = min_mass` 时，`-log P_T` 沿它在 `m` 处的切线延伸：尾项为 `Q_T (log(Q_T / m) + 1 - P_T / m)`，损失连续、梯度连续，切线在曲线下方，所以仍是下界。此时 `r = Q_T / m`，`c = 1 - Q_T + r P_T`，梯度在保留的 id 上为 `c p - Q`，其余为 `(c - r) p`：有界，求和为 0，并且继续把尾部往上推。2026-12-24 之前这些行的梯度是 `p - Q` 与 `p (1 - Q_T / m)`，和为 `Q_T (1 - P_T / m)` 而不是 0，不对应任何损失。teacher 词表大于 student 时，超出范围的 id 不保留，它们的质量算进尾桶。`expf(lp) = 0` 的条目也不保留：capture 把 student 词表之外的 teacher token 写成 id 0、logprob `-inf`（`surogate/distill/capture.py`），一行里可能有几个，也可能与真正保留的 id 0 并存；这些占位条目不计入 student 的保留质量，反向 kernel 也跳过它们，id 0 只按真正的条目（或作为尾部 id）计算。其余保留条目的 id 假定互不相同（top-K 就是这样写的）。要求 `temperature: 1`，否则在第一次反向时报错：升温后 teacher 的尾部质量不能由 top-K logprob 确定。`candidate_only` 不受影响。`kd_loss` 指标在尾桶行报告尾桶 KL，因此两种开关下的 `kd_loss` 不可直接比较；eval loss 只有 CE，可以比较。

**实现。** `fork/native/src/kd_tail_bucket.cu` 在每个 LM-head 分块的 KD 反向之前每行跑一个 block：用 double 求和，写 `r` 与 `c`，把尾项加进 `kd_loss_accum`，尾桶行的 q 改写为 `exp(lp)`。`KdBackwardArgs::tail_ratio`（`kernels.h`）为空时走上游；两个 KD 反向 kernel 的 `kTail` 实例把稠密 KD 项乘以 `c - r`（`P_T >= min_mass` 时 `c = 1`），并整体改写尾桶行保留 id 的梯度（含 CE 部分，因为那里 `p (c - r)` 可能远离 `c p - q`，而稠密值已经按 floatX 舍入过）。

**占位条目与梯度写入。** `r = 0` 时，如果第 0 项是真实 id 0，第 63 项是 `(0, -inf)`，两个 warp 可能同时读写同一位置。占位项即使只减去零，也可能把较早读到的稠密梯度写回，覆盖真实修正，而 KL 仍然正确。主机 BF16 探针对每个位置计数，要求一次稠密写入，只有真实保留项再写一次。GPU 用例分别对比两个开关状态下的梯度和 float64 参考值，包括只有占位项时 id 0 的背景梯度。

**本机证据（没有 GPU）。** 主机探针 `fork/patches/tests/native/test_kd_tail_bucket.py`（`fork/dev test patches`）把这些 kernel 按源码原样编译成主机 C++：梯度与 KD loss 和 float64 的 torch autograd 一致（FP32 logits 2e-5，BF16 4e-3，融合与分块两种 kernel，有无 softcap）；尾桶行的 KD 梯度求和为 0；student 尾部从 `2e-3` 到 `1e-12`（跨过 `min_mass`）的行与切线形式的 oracle 一致（2e-3，`P_T` 带着 FP32 logsumexp 约 1e-6 的误差）；无尾部的行逐位等于 zero 策略；capture 的 `-inf` 占位条目（含与真 id 0 并存）与 oracle 一致；行 pass 以 256 线程的 block 运行（OS 线程模拟 `__syncthreads` 与 warp shuffle，K = 96 与 300）时与单线程和 oracle 一致；200 个随机分布上尾桶 KL 不超过全词表 KL，尾部成比例时相等。

**5090 检查（未验证）。**

1. 正确性：`csrc/build/integration-tests '[kd-tail-bucket]'`：V = 32000（融合 kernel）与 151936（分块 kernel）上的梯度与 float64 一致（2e-5），无尾部的行的 dlogits 逐位等于开关关闭的结果（`kd_loss` 由各行 block 用 atomicAdd 累加，顺序不定，只比到 1e-6 相对误差）；带 capture 占位条目的行同样与 float64 一致；student 尾部小于 `min_mass` 的行与切线形式一致（2e-3）。
2. 速度：`examples/distillation/qwen3-kd.yaml`（Qwen3-1.7B → 0.6B，`top_k: 64`）开关 0/1 各 50 步，比较步时与 `nsys stats --report cuda_gpu_kern_sum` 中 `prepare_rows_kernel` 的时间。估计（未测）：每行读 K 个 logit，相对 LM-head 反向可忽略（< 0.5 % 步时）。
3. 质量 A/B：同一配置，`top_k` 取 64 与 8（8 时尾部更大），开关 0/1，各 500 步，记录 eval loss（只有 CE，两组可比）。支持的结果：开关 1 的 eval loss 更低，`top_k: 8` 时差距更大；推翻的结果：没有差别或更差。效果未测过，不要事先假定有收益。

## GGUF 单列解码的多行 block（ledger T82）

开关 `SUROGATE_FORK_GGML_DECODE_ROWS`，默认关闭（`0`）。只影响 GGUF/GGML 的 Q4_K、Q5_K、Q6_K 权重在一列（一个用户、不带草稿的解码步，以及 MTP 草稿头的一列投影）走 `dense_decode_kernel` 的那些 launch；2 列及以上、其他格式、prefill、融合的 SwiGLU 都不变。

| 变量 | 取值 | 输出 |
|---|---|---|
| `SUROGATE_FORK_GGML_DECODE_ROWS` | `0` 或不设：上游的一行一个 block（默认）；`2`、`4`、`8`：一个 block 放几行（几个 warp） | 逐位相同 |
| `SUROGATE_FORK_GGML_DECODE_ROWS_WARPS` | `32`（默认，launch bounds 要求每 SM 驻留 32 个 warp，至多 64 个寄存器）或 `48`（至多 40 个寄存器；含 Q6_K 的 4 行、8 行 block 改为 40 个 warp、至多 48 个寄存器，因为 40 个寄存器时 ptxas 给它 8 B spill） | 逐位相同 |

两个变量在进程第一次走一列 K-quant decode 时读取一次；非法值抛 `std::invalid_argument` 并写出变量名；开关关闭时第二个变量不读。结果逐位相同，但速度没有在卡上测过，而且可能变慢（48 warp 的版本，以及 Q6_K 在 4、8 行、32 warp 时，每个 warp 在第一条点积之前发出的 load 比上游少，见下面的表），所以默认关闭。

### 问题

sm_120 每个 SM 至多驻留 24 个 block、48 个 warp（本机 ptxas：`__launch_bounds__(32, 25)` 与 `(32, 32)` 都告警 “minnctapersm ... out of range” 并被忽略）。上游的 `dense_decode_kernel` 一行一个 32 线程 block，所以不管寄存器（sm_120a 上 Q4_K 45、Q5_K 56、Q6_K 74 个）多少，每个 SM 最多 24 个 warp，170 个 SM 上一波是 4080 行：27B 的 5120 行投影（down、o、GDN out）要 1.25 波，最后一波每个 SM 只剩约 6 个 warp；9B 与 8B 的 4096 行投影是 1.004 波，最后 16 行单独跑一波。

### 做法

- kernel：`fork/native/serve/ggml_decode_rows.cu` 的 `dense_decode_rows_kernel<Codec, Rows, Warps>`。block 有 `Rows` 个 warp，第 b 个 block 的第 w 个 warp 算第 b·Rows+w 行，函数体是 `dense_decode_kernel` 在 token 0 的函数体（同一个 `dense_k_dot<Codec>` 调用、同样的指针、同样的写回表达式）。block 几何与 launch bounds 在 `fork/native/include/surogate_fork/ggml_decode_rows_policy.h`，主机检查编译的就是这个头文件。
- 没有改上游文件：上游的 `run_dense`（`ggml_linear.cu`）在量化 activation 平面之后对每个 K-quant launch 都调用 T58 的 `ggml_decode_columns_linear`，T82 在那里把一列的调用交给 `ggml_decode_rows_linear`（开关关闭时返回 false，上游 kernel 照常运行）。因此覆盖普通 linear、`linear_add`、共用一次量化的注意力投影、`ggml_project_rows` 与 LM head。
- T62 的融合投影网格（`SUROGATE_FORK_GGML_FUSED_PROJECTIONS=1`）在一列时也按同一个开关用多行 block（`dense_decode_ranges_rows_kernel<Codecs, Rows>`），每个 warp 自己选 range，一个 block 可以跨两个 range。它总是按 32 个 warp 约束（至多 64 个寄存器），不看 `_WARPS`：40 个寄存器时，除只含 Q4_K 的格式集合外，ptxas 都把 8–48 B 放到栈上。原来的一行一个 block 的 kernel 只是把三个格式的分派提成一个共用函数，sm_120a SASS 逐条相同（改动前后对比）。
- 没做的部分：融合的 SwiGLU 在一列时（`swiglu_decode_kernel<G, U, 2>`，一个 block 两个 warp）本来就能驻留 48 个 warp（Q4_K、Q5_K 对 40 个寄存器）或 40 个（含 Q6_K 的对 48 个寄存器），多行 block 不能提高驻留，所以没有做。四个文件中只有 8B 与 0.8B 的 gate/up 在一列时走融合 SwiGLU（27B、9B 的 K-quant 对超过 64 MiB，走两个 linear 或 T62 网格，已经覆盖）。

### 数值

每个 warp 跑的是 `dense_decode_kernel` 的同一段代码，所以每个输出都与上游逐位相同；开关不影响 greedy 输出，也不影响 MTP 的接受率。无 GPU 的证据（`fork/patches/tests/native/test_ggml_decode_rows.py`）：

- 主机检查（`fork/native/tests/host/ggml_decode_rows_check.cpp`）：开关的解析；对 2、4、8 行与 1 到 248320 的各种行数，每一行恰好由一个 warp 算一次，写到上游 block (row, 0) 写的位置，空闲 warp 只出现在最后一个 block；T62 的表（`ggml_decode_ranges.h`）在多行网格下每个 warp 选中的 range、局部行、格式与指针都与按行数累加独立求出的一致，每个 range 的每一行恰好算一次。把 `warp_row` 故意改错时这两项都失败。
- 源码固定：fork kernel 的函数体等于上游 `dense_decode_kernel` 在 `const float acc` 之后的文本（上游函数体的摘要与 T62 测试固定的相同）。
- 有 nvcc 时：sm_120a SASS 中，18 个 `dense_decode_rows_kernel` 与 9 个单一格式的 `dense_decode_ranges_rows_kernel` 的浮点与转换指令数都等于同一格式的 `dense_decode_kernel`，没有 local memory，寄存器不超过 launch bounds 规定的上限。设备上的逐位结果由下面的 GPU 测试确认。

### 资源与本机编译

2026-12-22，4 vCPU 无 GPU 的虚拟机（与其他会话共用），nvcc 13.5，`sinfer_ops` 的编译选项（`-std=c++20 -O3 -lineinfo --compress-mode=size`），sm_120a。`ggml_decode_rows.cu`（18 个 kernel）约 8 s；`ggml_decode_fusion.cu` 从约 12 s 变为约 17 s（多 21 个 kernel）；`ggml_dense_columns.cu` 约 32 s。

| kernel（sm_120a） | 寄存器 | 每 SM 驻留 warp | 主循环每 superblock 指令 | 主循环中第一条 dp4a 之前发出的 load |
|---|---:|---:|---:|---:|
| 上游 `dense_decode_kernel` Q4_K / Q5_K / Q6_K | 45 / 56 / 74 | 24 / 24 / 24（block 上限） | 71.5 / 80 / 100.5 | 18/18、22/22、10/10 |
| T82 Q4_K，32 warp，2/4/8 行 | 48 | 40 / 40 / 40 | 64.5 | 18/18 |
| T82 Q5_K，32 warp，2/4/8 行 | 55 / 56 / 56 | 36 / 36 / 32 | 73.5 | 22/22 |
| T82 Q6_K，32 warp，2 行 / 4、8 行 | 64 / 61 | 32 | 95.5 / 93.5 | 9/10 / 5/10 |
| T82 Q4_K，48 warp，2 行 / 4、8 行 | 40 | 48 | 64.5 | 15/18 / 17/18 |
| T82 Q5_K，48 warp，2 行 / 4、8 行 | 40 | 48 | 76 / 75.5 | 11/22 / 18/22 |
| T82 Q6_K，48 warp，2 行 / 4、8 行 | 40 / 46 | 48 / 40 | 105 / 101.5 | 8/10 |
| T62 多行网格（32 warp），单一格式 Q4_K / Q5_K / Q6_K，2/4/8 行 | 55 / 56 / 63 | 36 / 36 / 32（8 行时都是 32） | 65 / 73.5 / 95.5 | 18/18、22/22、8/10 |
| T62 多行网格（32 warp），混合格式，2/4/8 行 | 64 | 32 | — | — |

“每 SM 驻留 warp” 是 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 对这些寄存器数给出的值，不是 launch bounds 的目标：按 `cuda_occupancy.h`（`cudaOccMaxBlocksPerSMRegsLimit`），每个 warp 占寄存器数 ×32、向上取整到 256，从 SM 的 4 个 16 K 寄存器的子分区里分配，再受每 SM 24 个 block、48 个 warp 的限制。launch bounds 只是下限：ptxas 用的寄存器比它允许的少时（Q4_K、Q5_K 在 32 warp 时），驻留的 warp 更多。例如 48 个寄存器：16384 / 1536 = 10 个 warp 一个子分区，共 40 个；56 个：16384 / 1792 = 9，共 36 个，8 行一个 block 时只能放 4 个 block（32 个 warp）。

全部 0 spill、没有 local memory。浮点指令数与上游相同（见上）；主循环更短是因为不再按 token 算偏移。要注意最后一列：Q6_K 在 4、8 行、32 warp 时，第二个 superblock 的权重字（`ql`/`qh`）与 scale 在第一条 dp4a 之后才发出，每个 warp 在飞行中的权重字节约为上游的一半，32 个 warp 合起来比上游 24 个 warp 还少；2 行（9/10）和 48 warp 的版本（8/10）没有这个问题。所以 Q6_K 上 4、8 行可能比上游慢，卡上的测量要把 `rows2` 与 `rows4` 分开看。T62 的混合格式多行网格的代码比单行的长（2024 对 1072 条），多出的是循环尾部的外置副本，主循环与单一格式的相同。

### 每个形状的模型（估计，不是测量）

`fork/native/bench/ggml-columns/occupancy_model.py` 按 GGUF 文件头里的张量表（内置四个文件：`unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_M、`bartowski/Qwen_Qwen3.5-9B-GGUF` Q5_K_M、`bartowski/Meta-Llama-3-8B-Instruct-GGUF` Q4_K_M、`unsloth/Qwen3.5-0.8B-GGUF` Q4_K_M；`--gguf <文件>` 读任意文件）列出一步解码的每个投影走哪条路线，并对走 `dense_decode_kernel` 的投影给出波数、第一波与最后一波每 SM 的 warp 数、每 SM 飞行中的字节和两个模型时间：波模型（同一波的 warp 进度相同，所以不满的最后一波单独跑，是尾部代价的上界）与流体模型（没有尾部，只看稳态飞行中的字节，是下界）。默认用 5090 上测过的 1674.5 GB/s 读带宽和假设的 700 ns 负载延迟；700 ns 时每 SM 要有约 6.7 KB 在飞行中才能吃满它那一份带宽，上游 24 个 warp 时 Q4_K 6.8 KB、Q5_K 8.2 KB、Q6_K 9.8 KB。

```bash
python3 -I fork/native/bench/ggml-columns/occupancy_model.py                     # 四个文件
python3 -I fork/native/bench/ggml-columns/occupancy_model.py --gguf <file.gguf> --latency-ns 900
```

结果（700 ns；括号里是 500 / 900 ns）：

| 文件 | 每 token 读的权重 | 走 `dense_decode` 的份额 | T82（4 行，32 warp）可省的时间，占权重时间 |
|---|---:|---:|---|
| 27B UD-Q4_K_M | 14.70 GiB | 48 % | 0–12.1 %（0–7.2 %；4.0–20.2 %） |
| 9B Q5_K_M | 5.90 GiB | 75 % | 0–18 %（0–13.0 %；1.8–24.8 %） |
| 8B Q4_K_M | 4.30 GiB | 54 % | 0–36 %（0–25 %；0.1–46 %） |
| 0.8B Q4_K_M | 0.48 GiB | 62 % | 0–2.7 %（0–1.9 %；0–3.5 %） |

上界来自 1.25 波（27B 的 5120 行：down、o、GDN out_proj，每 token 91 次 launch）和 1.004 波（9B、8B 的 4096 行）的形状，它假设一波的 warp 同时结束，所以偏大；下界为 0，因为 700 ns 时 24 个 warp 已经足够吃满带宽。每个几何按它的寄存器在卡上的驻留计算（脚本里的 `T82_REGISTERS` 与 `register_warps`，即上表的驻留列；有 nvcc 时 pytest 检查本机编译出的寄存器仍给出同样的驻留），所以 32 warp 的几何在 Q4_K 上是 40 个 warp、Q5_K 上 36 个（8 行 32 个）。真实值由下面的测量决定。按模型看，下面这些形状不会有收益：

- 词表头（27B 248320×5120 Q6_K、9B 248320×4096、8B 128256×4096、0.8B 的 tied 248320×1024）：31–61 波，24 个 warp 时每 SM 9.8 KB 在飞行中，带宽已满，最后一波占比不到 2 %。
- 17408 行的 gate/up（27B 中不融合的 K-quant 对）与 9B 的 12288 行 gate/up：上游 4.27 与 3.01 波，Q4_K、Q5_K 在 24 个 warp 时带宽已满，所以流体模型（下界）为 0。波模型（上界）给出 +10–15 %（27B：Q4_K 40 个 warp 2.56 波、Q5_K 36 个 2.84 波、Q6_K 2.56 波）与 +27 %（9B，48 warp，1.51 波），但这只是波数取整的差别，在这里特别偏大；预期接近 0。
- 1024 行及以下的 k、v（各文件）与 0.8B 的所有投影：一波都不到，每 SM 3–6 个 warp，受延迟与 launch 约束，多行 block 不增加飞行中的字节。
- 融合的 SwiGLU（8B、0.8B）：本来就是 48 个 warp，没有改。

27B 中这一路线以外的大头：IQ4_XS（每 token 5.3 GiB，最大的格式）的一列走 `dense_affine_decode_kernel`，一个 warp 一个 block、一个 warp 算 4 行，5120 行的 down 每 SM 只有 7.5 个 warp；GDN 的输入投影（attn_qkv 10240 行、attn_gate 6144 行，Q4_K/Q5_K/IQ4_XS）走 `ggml_gdn_input` 的 `mul_mat_vec_q`。两者都不在 T82 的范围内，模型只列出它们。

### 其他格式在 2–4 列是否只读一次权重

27B UD-Q4_K_M 还有 IQ4_XS、IQ4_NL、Q8_0、Q3_K、IQ3_S（文件头的张量表，见上面的模型脚本）。按 `ggml_linear.cu` 的 `run_dense`：

- IQ4_XS、Q3_K、IQ3_S（以及 rows > 4096 时的 Q8_0、IQ4_NL）在 T≤4 走 `dense_affine_decode_kernel<Type, Columns, ...>`，`Columns` 在 T=2 时为 2、T=3、4 时为 4，grid 的 y 维是 ⌈T/Columns⌉ = 1：每个 lane 先把权重解到寄存器（`lo`/`hi`），再对每一列做点积，一次 launch 只读一次权重。
- Q8_0、IQ4_NL 在 rows ≤ 4096（或满足 `tensor_decode` 的条件）时走 `dense_block32_decode_mma_kernel`，一个 block 16 行、8 个 warp，T≤8 的所有列在同一个 tile 里，也只读一次。
- 融合的 SwiGLU：Q8_0/IQ4_NL 对在 T≥2 走 `swiglu_decode_mma_kernel`（所有列在一个 tile 中）；IQ4_XS 不进融合 SwiGLU，走上面的单独投影。
- 逐位：上游的 `test_ggml_k.cpp`（`run_consistent_columns`）对每种格式都把 T=1–8、9、17、… 与一次 300 列的 launch 逐位比较，所以这些路线的每一列本来就与一列的结果相同。

因此不需要把 T58 的做法扩到这些格式，没有写代码。T58 的 bench 加了这些形状（只跑上游路线），在卡上回答两件事：每多一列的时间，以及 `NCU=1` 时 `dram__bytes_read.sum` 是否在每个 T 都约等于权重字节。

### 与已有开关的组合

- T58（`SUROGATE_SERVE_GGML_DECODE_COLUMNS`）：T58 只管 2–8 列，T82 只管 1 列，互不影响；T82 经过 T58 的钩子函数，T58 的开关关着时也一样。
- T62（`SUROGATE_FORK_GGML_FUSED_PROJECTIONS=1`）：一列的融合网格也用多行 block（32 个 warp）。T62 原来的单行混合格式网格（例如 Q4_K + Q6_K 80 个寄存器，24 个 warp）在多行下是 32 个 warp。
- T63（`SUROGATE_FORK_GGML_NORM_Q8=1`）：平面从哪来不影响 T82，两者独立。
- 三个开关的任何组合都逐位相同（每个都逐位相同，作用于不同的 launch 或同一 launch 的不同方面）。
- T89（`SUROGATE_FORK_SERVE_DECODE_PDL=1`）：多行 block 的 kernel（单独的 GEMV 和 T62 网格里的 `dense_decode_ranges_rows_kernel`）没有依赖形式，T82 接手的单列调用（MTP 草稿头的轮、一个 token 的解码）用普通启动，T89 在这些 launch 上不起作用；norm、量化与 SwiGLU 的 twin 照常。输出逐位相同。`serve-gguf.env` 同时打开 T82 与 T89，所以在卡上二分时“T89 不更快”可能只是这些单列 launch 被 T82 接走了：分开看 T89 时把 T82 关掉。

### RTX 5090 上的测量

构建目录用 `make serve-test-build` 的 `csrc/build-serve`（`SERVE_TEST_CUDA_ARCH=120a`）。

```bash
# 1. 正确性：上游 batch-invariance 测试在 2、4、8 行的 32 warp 与 48 warp 下各跑一次（每次都把一列与
#    300 列的 launch 逐位比较）；T62 的融合测试在 4 行下再跑一次（融合网格对各 range 单独的 launch，
#    含一个长度为 1027、513、259 的一列用例：block 跨 range、最后一个 block 有空闲 warp，输出之后的
#    保护字节不得被写）。
python csrc/src/testing/serve/ops/linear/ggml/gen_fixture.py
make serve-test-build
cd csrc/build-serve && ctest -R '^sinfer_linear_ggml_k_rows|^sinfer_fork_ggml_decode_fusion' --output-on-failure && cd -

# 2. kernel：T=1 的上游、dense 与 T82 的五种几何，加上其他格式在 1-4 列的上游路线。
#    先锁定时钟或记下功耗上限；同一张卡上跑完整组。
fork/native/bench/ggml-columns/run.sh csrc/build-serve --repeat 31 --tokens 1,2,3,4 \
  --variants upstream,dense,rows2,rows4,rows8,rows4w48,rows8w48
NCU=1 fork/native/bench/ggml-columns/run.sh csrc/build-serve --repeat 1 --cache cold --tokens 1,2,4 \
  --variants upstream,dense,rows4,rows4w48

# 3. 端到端：一个用户、不带草稿（T82 只影响一列的步），开关 0、4、8、4+48 各起一次服务，
#    每种至少 3 次，同一张卡；27B UD-Q4_K_M、9B Q5_K_M、Llama-3-8B Q4_K_M、0.8B Q4_K_M。
for s in 0 4 8 4w48; do
  rows=${s%w48}; warps=32; [ "$s" != "$rows" ] && warps=48
  SUROGATE_SERVE_ROUND_TIMING=1 SUROGATE_FORK_GGML_DECODE_ROWS=$rows SUROGATE_FORK_GGML_DECODE_ROWS_WARPS=$warps \
    surogate serve <model.gguf> --port 8000 --served-model-name bench --no-thinking \
      --max-model-len 4096 --max-num-seqs 1 --no-prefix-reuse --spec none 2> serve_$s.log &
  # 等待服务就绪后：
  python fork/patches/bench/ggml_decode_fusion_client.py run --model bench --seconds 90 --out rows_$s.json
  kill %1; wait
done
python fork/patches/bench/ggml_decode_fusion_client.py compare rows_0.json rows_4.json   # 每一对都应 IDENTICAL
# 再在 27B 上用 --spec mtp --draft-tokens 1 跑 0 与 4（对照 BENCHMARKS.md 的 83.3 tok/s），并与 T58、T62 一起打开各跑一次。
```

怎么读：

- 第 1 步全部通过。失败说明多行 block 改变了某个输出，按缺陷处理，不能放宽。fixture 缺失时 fork 的条目判为失败（同 T58）。
- 第 2 步的 `columns.csv`：所有行 `bitwise` 为 1。`blocks_per_sm`：`dense` 在 T=1 应为 24（block 上限）；`rows2/4/8` 在 Q4_K 上应为 20/10/5（40 个 warp，48 个寄存器）、Q5_K 上 18/9/4（36/36/32 个 warp，55–56 个寄存器）、Q6_K 上 16/8/4（32 个 warp）；`rows4w48`、`rows8w48` 在 Q4_K、Q5_K 上应为 12、6，Q6_K 上为 10、5（数值按上面的驻留规则从本机 ptxas 的寄存器算出，见 `occupancy_model.py` 的 `t82_occupancy_warps`）。卡上读到的值不同说明卡上的寄存器与本机 ptxas 不同（更大的值是寄存器更少，不是错误；比 launch bounds 的 16/8/4、12/6、10/5 更小才是错误），记下来并按读到的值重跑模型。证实：`rows*` 在 down（5120×17408）、o（5120×6144）、`down_q5`、`ssm_out_q5`、`down_9b`、`o_8b` 上的 `vs_upstream_T1` 明显小于 1，在 head 与 gate 上约为 1。证伪：所有形状都在 1 的 ±2 % 内（说明尾波不是瓶颈），或者变慢（48 warp 的版本若在 Q6_K 上变慢，就是 load 提前得少的代价）。`ncu.csv` 的 `sm__warps_active` 与 `launch__waves_per_multiprocessor` 应显示多行版本的驻留更高、波数小于 1（5120 行）。其他格式：`down_iq4xs` 等在 T=2–4 的 `dram__bytes_read.sum` 约等于 T=1 的，`bitwise` 为 1，即已经只读一次。
- 第 3 步：每轮的 decode 毫秒数（`round-timing` 行的 decode ms 之和除以 rounds 之和，丢掉前两行；一轮最多 8 个 token，见 T62/T63 一节）在 3 次运行的离散之外下降才算证实；比较全部 IDENTICAL。模型给出的范围（4 行、32 warp：27B 0–12.1 %、9B 0–18 %、8B 0–36 %、0.8B 0–2.7 % 的权重时间）只是估计。
- 只有所有文件都不变慢、某个几何在所有文件上最快时，才讨论把它设为默认。

## MTP 轮的查找草稿（ledger T78）

开关 `SUROGATE_FORK_SERVE_LOOKUP_DRAFT=1`，默认不设（关闭）。只影响 `--spec mtp` 的宽验证轮（一个 lane 的 MTP 轮在 `--spec-max-lanes` 之内时）：每一行要验证的草稿 token 先从这个序列自己已有的文字（prompt 加已生成的输出）里找，找不到才用 MTP head 的提议。窄轮、`--spec dflash`、`--spec none` 和流水线的各 stage 不受影响。

| 变量 | 取值 | 输出 |
|---|---|---|
| `SUROGATE_FORK_SERVE_LOOKUP_DRAFT` | 不设或不是 `1`：head 的草稿（上游行为，默认）；`1`：查找草稿 | 温度 0：greedy token 与关闭时相同（按构造；待 5090 确认）；温度 > 0：同一分布的另一份样本；接受率与速度不同，未测量 |
| `..._MIN_MATCH` | 1–64，默认 3：能提出草稿的最短后缀 | 同上 |
| `..._LONG_MATCH` | 0 或大于 `_MIN_MATCH`，至多 64，默认 8：先查的较长后缀；0 只用一张表。不大于 `_MIN_MATCH` 的值（包括 `_MIN_MATCH` 设为 8 以上而 `_LONG_MATCH` 不设时的默认 8）关掉第二张表，不回到默认值；启动日志写 `long table off (_LONG_MATCH not above _MIN_MATCH)` | 同上 |
| `..._TABLE_LOG2` | 10–24，默认 18：每张表的槽数 | 同上 |
| `..._LANES` | 1–1024，默认 4：同时保留索引的 lane 数；所有 lane 的表合计不超过 256 MiB，超过时自动减少 lane 数（启动日志注明）。宽轮中的 lane 多于这个数时，多出的 lane 用 head 的草稿（见“资源”） | 同上 |
| `..._TRACE` | `1`：每 256 轮和进程退出时在 stderr 打印计数 | 不影响输出 |

六个变量在进程中第一次构造 program 时读取一次；非法值（格式错误或超出范围）回到默认值，`_LONG_MATCH` 不大于 `_MIN_MATCH` 时按上表关掉长表。开关打开时启动日志有一行 `lookup draft (ledger T78): on; ...`。

### 依据与核查

服务端此前没有查找（prompt / suffix n-gram）草稿；路线图只在 GRPO rollout 上否定过 n-gram 草稿（[serve.md](perf-roadmap/serve.md)、[python-rl.md](perf-roadmap/python-rl.md)），没有否定单用户服务。需要确认的前提是：host 替换草稿之后，head 的 KV 与下一轮提议仍与原来一致。按代码逐项核对（`fork/patches/tests/native/test_lookup_draft.py` 的 pin 检查这些前提）：

- 目标模型的验证与接受：`speculative_accept_greedy_drafts_kernel` 在温度 0 只接受与目标 argmax 相同的草稿；温度 > 0 以 p(d) 接受、拒绝时从去掉 d 的 p 重新抽样，对任何只依赖历史的确定性草稿都是精确的。测试用 fp64 枚举检查这条接受规则（教科书形式，词表 3、7 个输出 token、草稿数 1–4，用索引给出的草稿，输出分布与直接抽样相差 < 1e-12）；这对任何只依赖历史的草稿都成立，不论草稿对错，所以它检查的是接受规则，不是查找本身；CUDA kernel 的规则只由源码 pin 与它对应。查找给出的草稿是否正确由索引测试（与 Python 暴力搜索逐一对照）和 greedy 玩具模型（查找轮的草稿必须全部被接受）检查。查找草稿只依赖已提交的 token，所以精确性的条件成立。
- MTP head：`mtp_decode_batch_body` 只在 `speculative_prepare_verify_inputs` 和接受这两处读本轮的草稿。接受之后 head 在被许可的列上重新对齐：`mtp_prepare_next_round_kernel` 的对齐 id 是 `j < a ? verify_ids[j + 1] : next_anchors`，也就是被许可的 token，配上目标模型在这些列的 hidden，再由 `mtp_forward_decode_batch` 写 head 的 KV；下一轮的提议从这个对齐后的状态出发。所以 head 的 KV 与下一轮提议与“谁提出了本轮草稿”无关，这和 head 自己的草稿被拒绝时已经依赖的机制相同。head 的自回归提议步写在新前沿之后的位置，下一轮对齐会先覆盖它们。
- 线性注意力（GDN）：验证轮记录每列状态，只折叠被接受的列（ReplaySSM 记录，延后折叠也只计接受数），与草稿来源无关。
- 语法约束：`SpeculativeConstraintRound::enqueue` 从本轮实际验证的草稿填 mask；违反语法的查找草稿只会被拒绝。
- 惩罚与 logit_bias：接受 kernel 对第 i 列叠加前 i 个草稿的计数，与来源无关。停止字符串、预算与上下文上限在 host 处理，extent 仍按原来的 `max_by_budget` 与 `capacity` 截断。
- ingress：`current_drafts` 是任意 token id；查找只给出 ledger 里已有、并且在 `[0, token_domain)` 之内的 token。
- 流水线：没有 head 的 stage 按自己的 host 状态建 ingress，看不到替换，所以开关在 `pipeline_stage()` 上不起作用。
- 没有 MTP head 的模型：现有的验证轮只有 MTP 与 DFlash 两种（`launch_mtp_round` 要求 MTP backend 和 head 的 cache），没有只用目标模型的验证轮，所以这些模型用不了查找草稿。要支持它们，需要一个新的轮次：目标模型验证 + 接受 + GDN 记录与折叠，没有 head 的对齐与提议，并有自己的 graph 族；这超出本项“最小钩子”的范围，没有做。

### 做法

- `fork/native/include/surogate_fork/lookup_draft.h`（只有头文件，`sinfer_engine` 已有 fork include 目录，CMake 不变）：每个 lane 两张哈希表，键是以位置 t 结尾的 n 个 token 的哈希（n = `_LONG_MATCH` 与 `_MIN_MATCH`），值是 t + 1；每个 token 插入一次（每 token 常数工作），最近的出现覆盖旧的；查找时先核对 token 再信任槽位，所以哈希碰撞只会少一个草稿，不会给出错的。ledger 本身就是 token 存储，表里只有位置。ledger 变短、最后插入的 token 变了、或前 16 个 token 的哈希变了（回退、lane 换给别的序列、前缀缓存的 fork），就重建索引。
- 每轮的选择：没有匹配就用 head 的草稿（回退；head 也没有草稿时是普通的一列轮）；head 没有草稿就用查找的；两者在共同前缀上一致时取较长的；第一次不同的列上，取这个 lane 最近“在不同处是被许可 token”的比率较高的一方（指数平均，权重 1/8，相同时取查找）。验证后被许可 token 能告诉两方谁对，所以两边的比率每次都能学到。
- 草稿数不裁短：这个引擎的验证宽度由 `--draft-tokens` 固定（graph 总是跑 `--draft-tokens + 1` 列，head 的提议步也总是跑）。温度 0 时少放草稿不省时间，只会少接受。温度 > 0 时不同：`speculative_sampling_partial_topk_kernel` 与 `speculative_sampling_group_finalize_kernel` 跳过超出该行 extent 的列，全词表的采样工作与 extent 成正比，所以那里少放草稿能省采样时间；按最近接受率裁短没有实现，要先在卡上量过才值得做。所谓“按最近接受率调整”在这里落在来源选择上；回放工具里的“lookup”策略给出了可变宽度时的每轮 token 数。
- 传给 `choose` 的草稿上限就是该行最终的上限（`draft_window`、预算 `max_by_budget`、上下文 `capacity - execution_frontier - 1` 三者取小），所以选择按验证真正携带的草稿做，trace 里的草稿数也是被验证的数，不是提议的数；开关打开时 extent 的 `std::min` 结果就是 `choose` 的返回值。
- 钩子：`program.h` 一个成员与 include；`program_impl.h` 的 `launch_mtp_round` 行循环里一段（关闭时 `drafts` 就是 `sequence.mtp_drafts` 的拷贝，`proposed` 就是 `mtp_draft_count`，ingress 与上游相同），`consume_mtp_round` 有 head 的路径里一处 `observe`。

### CPU 回放（第一步的测量）

```bash
python3 -I fork/native/bench/lookup-draft/replay.py --tokenizer <tokenizer.json> --json rows.jsonl
```

它用本仓库的历史（只读的 git 命令）造四类 token 流：一次提交前后的整个文件（edit-rewrite），只输出改动的 hunk 加三行上下文（edit-hunks），markdown 文档的标题各接其下第一句（extract，抽取式摘要的代理），源文件的前一半作 prompt、后面作输出（continuation，几乎没有可复制的对照）。这些是代理，不是 owner 的负载：输出取仓库里真实的文字，当作模型会写出的文字，真实模型的输出不同；没有工具调用的记录，所以没有覆盖。回放把引擎的 `Drafter` 编进 `lookup_replay.cpp`，按 `launch_mtp_round`/`consume_mtp_round` 的流程逐轮运行（温度 0）。CPU 上没有 head，它的草稿按列建模：前面各列都对时以 alpha 的概率对（alpha = 0.768，27B 在 1 个草稿时实测的接受率，`csrc/src/serve/PATCHES.md` #85，RTX 5090），在查找续写恰好是输出的列上改用 alpha_copy；每个流、位置与列抽一次，三种策略共用。

2026-12-22，本机（无 GPU），修订 `5425ca66`，Qwen3 tokenizer（词表 151669；27B 的词表是 248k，切分不同），min 3 / long 8，每类约 24 个流（edit 两类各 24 个，共约 13 万 prompt token、8.4 万与 1.7 万输出 token；extract 22 个；continuation 24 个），约 18 秒。每轮 token 数（head / 查找 + head / 只用查找）与查找 + head 相对 head 的变化：

| 流 | 草稿 1 | 草稿 2 | 草稿 3 |
|---|---|---|---|
| alpha_copy = alpha（head 在复制处不更好：查找收益的上界） | | | |
| edit-rewrite | 1.77 / 1.94 / 1.91（+9.8%） | 2.36 / 2.84 / 2.76（+20.7%） | 2.81 / 3.70 / 3.54（+31.8%） |
| edit-hunks | 1.77 / 1.90 / 1.70（+7.1%） | 2.36 / 2.71 / 2.22（+15.1%） | 2.82 / 3.44 / 2.62（+21.8%） |
| extract | 1.77 / 1.93 / 1.83（+9.0%） | 2.35 / 2.78 / 2.52（+18.5%） | 2.80 / 3.58 / 3.12（+27.9%） |
| continuation | 1.77 / 1.76 / 1.13（−0.1%） | 2.36 / 2.35 / 1.18（−0.2%） | 2.82 / 2.81 / 1.21（−0.1%） |
| alpha_copy = 0.979（head 在复制处的接受率取重复 greedy 散文的 97.9%，BENCHMARKS.md，DGX Spark） | | | |
| edit-rewrite | 1.96 / 1.96 / 1.91（−0.1%） | 2.89 / 2.88 / 2.76（−0.1%） | 3.76 / 3.76 / 3.54（0.0%） |
| edit-hunks | 1.93 / 1.93 / 1.70（−0.1%） | 2.81 / 2.80 / 2.22（−0.1%） | 3.61 / 3.61 / 2.62（0.0%） |
| extract | 1.95 / 1.95 / 1.83（−0.2%） | 2.86 / 2.86 / 2.52（0.0%） | 3.69 / 3.67 / 3.12（−0.5%） |
| continuation | 1.80 / 1.80 / 1.13（−0.1%） | 2.45 / 2.45 / 1.18（−0.1%） | 2.96 / 2.96 / 1.21（−0.1%） |

读法：在这个引擎里同一草稿数的一轮成本不变，所以“查找 + head 相对 head”就是同一 `--draft-tokens` 下的建模速度比。它完全取决于 head 在可复制的位置上本来就能对多少：head 在那里与别处一样（上表上半）时，编辑与摘要类 +7% 到 +32%；head 本来就复制得很好（下半）时约为 0，最坏 −0.5%。真实情形在两者之间，只能在卡上量；`_TRACE=1` 打印的“at the difference lookup right X, head right Y”正是决定它的数（回放里 edit-rewrite 草稿 3：13173 次不同处，查找对 11003 次、head 对 1657 次；continuation：3362 次，查找对 981 次、head 对 1799 次）。后缀长度：只用 3-gram 一张表（`_LONG_MATCH=0`）时编辑类的收益降到 +2% 到 +12%，`_LONG_MATCH=16` 与 8 相差 1.5% 以内，`_MIN_MATCH` 取 2 或 4 相差 1% 以内。工具也打印按 BENCHMARKS.md 27B 行推出的轮成本（nvfp4-all 1 个草稿 1.155 个基础步；GGUF 2、3 个草稿是 1 个草稿的 1.445 与 1.895 倍，都用 alpha 0.768 的几何接受推出，且早于 T58，是计算不是测量），以及据此算的 GGUF 不同草稿数之间的比较。

### 与已有开关的组合

- T58、T62、T63（GGUF 解码）：它们逐位不改变列的结果，与本开关独立；T58 若降低多列验证的成本，2、3 个草稿更便宜，查找的收益在那里最大（估计）。
- T66–T68（服务显存）：独立。T67 的采样表列池：惩罚的计数由接受 kernel 按列叠加，与草稿来源无关。
- `--spec-max-lanes` 与窄轮、`SUROGATE_SERVE_MTP_FORCE_NARROW=1`：窄轮不查找，开关不起作用。
- 语法约束、logit_bias、惩罚、停止字符串、温度 > 0、多个 lane、保留的对话：都按上面的核查工作；每个 lane 有自己的索引与比率（比率在同一 lane 的下一个序列沿用）。
- T42（FP32 采样）与 T43（语法 mask 的线程池填充）：都已在本分支（379bf8f7），早于本开关合入。按代码阅读两者一致：本开关只改 ingress 中的草稿 token（`program_impl.h` 写入 `mtp_host_ingress->current_drafts`）；推测的接受 kernel（T42 的选择）与 `SpeculativeConstraintRound` 读的都是上传后的 `current_drafts`（`mtp_impl.h` 的 `frame.current_drafts`）；T43 的填充阶段在 `launch_mtp_round` 的行循环之前运行。没有在卡上一起运行过。

### 资源与本机检查

- host 内存：每个有索引的 lane 2 × 4 × 2^`_TABLE_LOG2` 字节（默认 2 MiB），最多 `_LANES` 个（默认 8 MiB），合计上限 256 MiB（`_TABLE_LOG2=24` 时每 lane 128 MiB，lane 数降为 2）；表在 lane 第一次拿到槽位时分配，分配失败时该 lane 用 head 的草稿，不抛出；没有显存。
- lane 池：lane 拿空槽，或拿“整整上一轮都没有运行”的 lane 的槽（序列结束或空闲）；拿到槽时按 ledger 长度建一次索引。所有槽都属于上一轮或本轮运行过的 lane 时，这个 lane 本轮用 head 的草稿（trace 的 `no slot`），不驱逐。所以宽轮中的 lane 多于 `_LANES` 时，池里保持一组固定的 lane，其余 lane 没有查找，不会每轮重建。
- 每轮 host 工作：新 token 各插入两张表，一次查找核对至多 8 个 token；建索引只在 lane 拿到槽、换序列、回退时按 ledger 长度一次（trace 的 `index builds`）。本机（4 vCPU、无 GPU、机器很忙）用头文件写的 host 基准：32k token 的 ledger、每轮每 lane 追加 2 个 token，1、4、5、8 个 lane 的稳态每轮（所有 lane 合计）都约 0.001 ms，`index builds` 分别为 1、4、4、4；若改成按最久未用驱逐，5 与 8 个 lane 每轮每个 lane 都要重建，同一基准是每轮 6.0 与 9.0 ms。100k token 的 ledger 第一次建索引 5.8–14 ms（三次，含 2 MiB 表的缺页）。这些是本机 CPU 的数，不是卡上的测量。
- 编译：`qwen3_5` 的 variant TU 用 g++ 13 `-O3 -DNDEBUG -std=c++20` 编出目标文件（约 40 秒，含 `launch_mtp_round`、`consume_mtp_round` 与 `Drafter<int>::choose`），`llama`、`qwen3`、`qwen3_5_moe`、`gemma4_e`、`qwen4exp` 做了语法检查；没有新的 CUDA kernel。
- 测试（`fork/dev test patches`，不需要 GPU）：索引与 Python 暴力搜索逐一相同（四组参数，每组 1500 个位置），小表时每个草稿都是核对过的续写；回退与换 ledger 后与新建索引相同；选择规则与比率学习；用确定性的玩具模型验证温度 0 时逐轮结果与普通 greedy 完全相同（草稿数 1–5）；温度 > 0 的 fp64 精确分布；回放驱动在纯复制流与无复制流上的结果；钩子与前提的 pin。改坏头文件的五种方式（去掉 token 核对、短后缀先查、一致时总取 head、不重建、token domain 的比较差一）都会让测试失败；另外十四种也会：`head right` 计成“不等于查找 token”、去掉前 16 个 token 的哈希检查、lane 上限加 100、比率权重改成 0.9、驱逐时比率不复位、查找草稿全错、去掉或放宽 lane 池的空闲条件、不计轮次、去掉内存上限、不计 `no slot`、驱逐不计 `index builds`、没有槽位时仍查找、草稿数多计。lane 池的测试：5 个 lane、2 个槽，三种行序交替 40 轮，`index builds` 保持 2，`no slot` 为 3 × 40；离开的 lane 在整整空闲一轮之后让出槽位。

### RTX 5090 上的测量

同一张卡、同一构建、同一功耗上限，`--max-num-seqs 1`。模型取 BENCHMARKS.md 的两个 27B 文件（`qwen3_8_27b_nvfp4_all.sinfer` 与 `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_M）。

```bash
# 1. 每种设置起一次服务：开关关/开 × 草稿数 1/2/3（GGUF 也要 1/2/3；nvfp4-all 至少 1 与 2）。
for lk in 0 1; do for d in 1 2 3; do
  SUROGATE_FORK_SERVE_LOOKUP_DRAFT=$lk SUROGATE_FORK_SERVE_LOOKUP_DRAFT_TRACE=1 \
    surogate serve <model> --no-thinking --spec mtp --draft-tokens $d --max-num-seqs 1 2> serve_${lk}_${d}.log &
  # 等服务就绪后：
  python3 -I fork/patches/bench/serve_lookup_draft.py run --url http://127.0.0.1:8080 --model <name> \
    --out lk${lk}_d${d}.jsonl
  kill %1; wait
done; done
# 2. 查找草稿只从 Git 跟踪的文件取样，流必须收到 [DONE]。每个草稿数分别核对请求摘要、
# 推理内容、正文、tokens 与 finish。计时字段不参与比较。请重新采集两侧数据。
for d in 1 2 3; do python3 -I fork/patches/bench/serve_greedy_diff.py diff lk0_d$d.jsonl lk1_d$d.jsonl || exit 1; done
# 3. 温度 > 0 只看速度与分布是否合理：同样两次运行加 --temperature 0.7。
```

怎么读：

- 第 2 步必须打印 `0 differ`。不同说明某处在替换草稿后不再精确（例如 head 或 GDN 状态），这是缺陷，不能放宽；先用 `--spec none` 的输出确认关闭时本来就与无草稿相同。
- 两侧都用 `--no-thinking`：Qwen 的模板默认先思考，思考里几乎没有可复制的内容。没有关掉时，摘要会写明有多少条回答带思考；速度按思考加正文一起计时。
- 第 1 步的 `serve_lookup_draft.py` 摘要按类给出首 token 之后的 decode tok/s；`serve_1_*.log` 最后一行 `lookup draft (ledger T78) final: ...` 给出各来源的轮数、草稿接受数与“不同处谁对”的计数。证实：rewrite 与 extract 类在同一草稿数下 tok/s 高于关闭时，`lookup right` 明显多于 `head right`；若某个草稿数（2 或 3）开着查找超过了关闭时最好的草稿数，说明查找让更宽的验证划算。证伪：rewrite/extract 的 tok/s 与关闭时相差在重复误差（BENCHMARKS.md：同一构建同一张卡约 0.6%）之内，或 `head right` 与 `lookup right` 相当（head 本来就会复制）。prose 类应与关闭时相差在误差之内；明显变慢说明 host 端的工作（索引、选择）进入了关键路径，用 `SUROGATE_SERVE_ROUND_TIMING=1` 对照轮时间。
- 多个 lane（可选）：`--max-num-seqs 8 --spec-max-lanes 8`，8 个并发的长上下文 rewrite 请求，开关打开、`_TRACE=1`。读 `serve_1_*.log` 的 `index builds` 与 `no slot`：`index builds` 应约等于请求数（每个请求的 lane 建一次），不随轮数增长；`no slot` 约为（并发 lane 数 − `_LANES`）× 轮数。`index builds` 随轮数增长说明 lane 池在抖动，是缺陷。
- 只有这些在卡上测得之后才能讨论默认值；目前默认关闭，因为结果虽在温度 0 时应逐位相同，速度可能变慢（不同处选错时），且没有测量。

## MTP 服务：长上下文的图预留与空闲引擎的 prompt 打包（ledger T85、T86），以及没有实现的按会话草稿数

两个开关都默认关闭（与上游相同），互相独立，只对 `--spec mtp` 的引擎起作用。下面的收益都是按代码与 BENCHMARKS.md 已有的行计算的，没有在 GPU 上测过。

| topic | 开关 | 结果 | 默认 | 为什么默认关闭 |
|---|---|---|---|---|
| T85 | `SUROGATE_FORK_SERVE_MTP_GRAPH_MIB=N` | 只在它降低预留的计划上起作用（容量超过 4096 且 N < 82）；没有算术改变，批的调度相同时每个请求的输出逐位相同，但 `--kv-capacity auto` 解析出的 KV 容量变大，在显存压力下准入、抢占可能不同，批的组成与数值也就可能不同；值太小时引擎拒绝启动；`--enable-lora` 时 KV 按分配 bank 之后的显存计算；启动时不能与同卡上另一个进程的分配重叠（见下文） | 关闭（每 lane 82 MiB） | 没有任何目标在 5090 上测过 MTP 图的每 lane 字节，N 要由 owner 先量出来 |
| T86 | `SUROGATE_FORK_SERVE_MTP_PACKED_PREFILL=1` | 不同（容差）：打包的 prompt 按轮内剩余窗口切块，循环状态（GDN）与 GEMM 形状与单独 prefill 不同，贪心 token 可能在接近平局处改变 | 关闭 | 改变数值；TTFT 收益与草稿头的接受率都要在卡上确认 |

与 base 中已有开关的组合：T85 与 T66–T68 都只改启动时扣掉的字节，彼此相加；T68 的 checkpoint 网关看的是空闲显存，T85 让 KV 拿走更多，`--kv-capacity auto` 下 checkpoint 仍大约是承诺的那一个。T86 与 `SUROGATE_SERVE_DFLASH_PACKED_PREFILL` 作用于不同后端；`SUROGATE_SERVE_MTP_STAGE_TOGETHER=0` 时 T86 关闭（fork 头文件按执行器的读法读这个变量：只有 `0` 是关）。这一条不是自然成立的：该设置下准入每次仍以推迟首块的方式暂存一个 prompt，比一个窗口长的 prompt 会跨轮累积，不关闭的话空闲时仍会打包；`SUROGATE_SERVE_MTP_MIXED_VERIFY` 只管有 decode lane 的轮，T86 的轮没有 decode lane；流水线引擎在这个分支之前就离开循环，不受影响。T58、T62、T63（GGUF decode）不经过 prompt 轮，与 T86 无关。

### T85：MTP 图预留按开关给出

`build_sequence_plan`（`family/impl/runtime/layouts_impl.h`）为 MTP 计划按每个确切批大小预留图内存：各拓扑类中最大的 profile 数，profile 的最终窗口（`profile.max + 2 × draft_window`，不超过容量）不超过 4096 时 12 MiB，超过时 82 MiB。所有目标的 `mtp_graph_profiles` 都只有类 0，所以容量超过 4096 的 MTP 计划每 lane 预留 82 MiB：32 lane、容量 8192 时 2.56 GiB，而 PATCHES.md #153 记下的实际捕获是 289–301 MiB（Qwen3.6-35B-A3B，MTP 2，32 lane，文中没写 GPU）。这笔预留计入 `device_reservation_bytes`，自动 KV 容量为它让出空间，整个进程都不归还。

`SUROGATE_FORK_SERVE_MTP_GRAPH_MIB=N` 把超过 4096 的 profile 改为每 lane N MiB（`fork/native/include/surogate_fork/mtp_graph_allowance.h`）。短 profile 的 12 MiB 不变，同一类取较大者，所以 N < 12 等于 12。不是 1–65536 的整数时，第一个引擎开始构造时（`registry.cpp` 的 `construct_registered` 先调用 `validate()`，在加载权重之前，不论 `--spec` 是什么）抛出异常。启动时打印一行 `SUROGATE_FORK_SERVE_MTP_GRAPH_MIB=N: MTP graphs past 4096 tokens booked at N MiB …`。开关只在它确实降低预留的计划上起作用（`lowers(capacity)`：容量超过 4096，且 N < 82；所有目标的 `mtp_graph_profiles` 都以 `capacity - 1` 结束，`program_impl.h` 的 `validate_graph_profiles` 也强制这一点，所以最后一个 profile 的最终窗口就是容量）。容量不超过 4096（2304 的 board）或 N ≥ 82 时预留与上游相同或更大，下面两处耦合（无法归属时拒绝、LoRA bank 计入）都不打开，行为与上游相同。`lowers` 不看图开关：`--enforce-eager` 下不预留图显存，但容量超过 4096、N < 82 的 MTP 计划同样按分配 bank 之后的显存计算 KV（KV 小一些，别的不变）。

N 要按权重格式分开取：开关是每个进程一个值，而 qwen3_5 的 `variant.h` 记下原生 GGUF（GroupwiseInt）路线的普通 decode 图每 lane 约 18 MiB，其他格式在 12 MiB 以内，并把 GroupwiseInt 的普通图预留提到 24 MiB。从 nvfp4-all 的扫描得到的 N 用在 GGUF 的 27B（上下文超过 4096 的 `--spec mtp`，即 T58/T62/T63/T82/T89 的解码路线）上可能不够，开关打开时就在启动时拒绝。卡上目录因此另有 `T85-graphs-gguf-d{d}-l{lanes}` 的六格，GGUF 用它们的最大值（代码阅读，未在卡上确认）。

值太小不会悄悄通过：上游在图捕获之后，若本进程（NVML 归属）的占用超过预留就拒绝启动，无法归属时只警告；开关降低了预留的 MTP 计划在无法归属时也拒绝，异常信息写出所设的值、实际预留的每 lane MiB（N < 12 时为 12）、捕获每 lane 用了多少 MiB，以及“调大或取消开关”。代价：无法归属的数字包含同一张卡上所有进程，上游正因为另一个引擎在这段时间里加载权重曾让启动失败才改为只警告。开关打开时，启动（图捕获）不能与同卡上另一个进程的分配重叠；在 NVML 无法按进程归属的主机或容器里，每次启动都是无法归属的，此时另一个进程的分配会让启动失败，失败信息会注明数字可能包含其他进程。

LoRA：有草稿头时，上游的自动 KV 容量按分配 `--enable-lora` 适配器 bank 之前的空闲显存计算（`runtime::kv_sizing_free_bytes`），#153 靠 82 MiB 的余量容纳 bank。开关降低了预留时 `registry.cpp` 把 MTP 计划当作没有草稿头的计划，按分配 bank 之后的空闲显存计算（`mem-trace sizing` 一行显示 `counted`），所以 `--enable-lora` 时 KV 比只算省下的图预留要小。容量不超过 4096 或 N ≥ 82 时不计入（显示 `not counted`，与上游相同）：`runtime/engine/kv_capacity.h` 记录过在 MTP 计划上计入 bank 会拒绝本来能服务的计划。

预期（计算，未测量）：取 N = 16（#153 的 9.0–9.4 MiB/lane 的约 1.7 倍），32 lane 时多出 2.06 GiB，27B 的 FP8 KV（每 token 32 KiB）约 67.6k token；64 lane 约 4.1 GiB。`--max-model-len 2304` 的 board 配置为 0（不超过 4096）。

### T86：空闲 MTP 引擎上的 prompt-only 打包

没有 lane 在 decode 时，执行器只在没有草稿头、或 DFlash 打开 `SUROGATE_SERVE_DFLASH_PACKED_PREFILL=1` 时把暂存的 prompt 打包进一个只含 prompt 的轮（`concurrent_executor.h`，`can_pack_prefill_only`，PATCHES.md #95）；MTP 引擎虽然把同时到达的 prompt 一起暂存（`SUROGATE_SERVE_MTP_STAGE_TOGETHER`，默认打开），但仍一个一个 `run_prefill_step`。程序端早已支持：`launch_mixed_round` 接受空的 decode 集合（流水线 stage 在用），每个 prompt 段带自己的草稿头 KV 行、视图与右移一位的 id，所以草稿头在每段上对齐，与有 decode lane 时的混合轮相同；decode 行的工作都在 `rows > 0` 之下。开关打开后 `can_pack_prefill_only` 的新参数 `pack_mtp`（默认 false，上游的测试与其他调用者不变）让 MTP 也走这个分支。MTP 的 prompt 轮在上游本来就不用 CUDA graph，打包不会失去 prefill 图。

预期（计算，未测量）：#95 在 5090 上（没有草稿头，Rune Q4_K_M）测得约 2,048 token 的打包轮约 10,300 tok/s，单独一个 200 token 的 prompt 约 5,400 tok/s；照此，空闲 MTP 引擎上同时到达 4–8 个 200 token 的 prompt，最大 TTFT 约低 35–45%；稳态 decode 不变。未验证：零 lane 轮按段写入的草稿头 KV 不改变下一轮验证的接受率（需要设备上的轮，CPU 测试只 pin 了每段的字段）。

### 按会话的草稿数（计划 P3-4 a）：没有实现

想法是每个会话按自己测到的接受率选草稿数 0..D（0 即不推测），让推测永远不比不推测慢。先在 CPU 上回放了策略（`fork/patches/bench/mtp_window_sim.py`，输入全部来自 BENCHMARKS.md）：

- 27B UD-Q4_K_M GGUF（5090，1 用户，草稿 1/2/3 为 83.3/76.9/69.9 tok/s，接受率没有报告，借用 35B 测到的 71.6/55/45%，没有不推测的行，T1/T0 取 1.25 或 1.45）；
- 35B-A3B（5090，专家在主机内存，不推测 32.6，草稿 1/2/3 为 35.2/34.6/32.6，接受率 71.6/55/45%，轮的代价由此精确得出）；
- Flash-Next（DGX Spark，不是 5090）：MTP 2/3 在散文上每轮 2.34/2.69 token，agent 运行中第三个草稿 82% 被接受，MTP 3 的轮比 MTP 2 贵约 20%。

策略：每个会话按位置记 P(接受 ≥ j)（只在该位置被观测时衰减，半衰期 64 次），用标定的轮代价选 E(k)/T(k) 最大的 k；比当前好 2% 才换（换到 0 要 5%，因为从窄轮回来的第一轮不验证草稿）；比当前更宽的窗口每 16 轮探测一次，确认不换时间隔加倍到 64。一个宽度 D 的轮同时给出所有更小窗口本来会接受的个数（MTP 草稿是逐个生成的，接受停在第一个拒绝），所以只有更宽的窗口需要探测。

`python3 -B fork/patches/bench/mtp_window_sim.py`（400 个会话，每个 400 轮，seed 1）的结果。每一格都相对于该混合下最好的固定草稿数（括号里写出是哪一个）；括号后是相对于同宽度固定草稿数的第二个数字：

| 工作负载（会话组成；最好的固定草稿数） | 全部窗口 {0..D}（需要每个窗口一组 MTP 图） | {0, D}（今天可实现：窄轮或宽轮） | {0, 1}（`--draft-tokens 1`） |
|---|---|---|---|
| 27B GGUF，T1/T0 = 1.25（60% 实测接受率，30% agent，10% 低接受率；固定 1） | +3.9%（比固定 3 高 10.4%） | −3.9%（比固定 3 高 2.1%） | −0.01% |
| 同上，T1/T0 = 1.45（固定 1） | +4.4%（比固定 3 高 10.9%） | +1.5%（比固定 3 高 7.9%） | +0.4% |
| 35B，同样的组成（固定 2） | +6.7%（比固定 3 高 7.2%） | +6.9%（比固定 3 高 7.4%） | −3.2%（比固定 1 高 1.0%） |
| 35B，只有实测的接受率（固定 1） | −1.2%（比固定 3 高 6.7%） | −8.5%（比固定 3 低 1.2%） | −0.6% |
| Spark，一半散文一半 agent（固定 3） | −0.2%（只有 {2, 3}） | — | — |
| Spark，会话中途散文与 agent 互换（固定 3） | −2.1% | — | — |

表里的“按会话最优”（`oracle per session`，脚本的另一行）是按每个会话第一个 profile 预先选的固定窗口，不是上界：会话中途变化时它可以低于最好的固定值（Spark 互换：−0.96%）。

结论：只用实测的行时，没有一个策略比最好的固定草稿数快：全部窗口 −0.2% 到 −2.1%，今天可实现的 {0, D} 与 {0, 1} 为 −8.5% 与 −0.6%（35B），与 DFlash 的经验一致（serving-models.md：微调过的 26B-A4B 上固定 7 个草稿比 `--spec-adaptive` 快）。收益只出现在会话之间接受率差别很大的混合里，而这些混合中的 agent 会话与低接受率的会话是假设的，5090 上没有测过（仓库测到的微调合并模型对自己的 MTP 头接受 78–81%）。在这样的假设混合里，今天可实现的 {0, 3} 在 35B 上是 +6.9%，超过下面重新考虑的约 4% 门槛；在 27B GGUF 上是 −3.9% 或 +1.5%（取决于没有测过的 T0），{0, 1} 不到 0.5%。所以不写引擎代码的决定只依赖一点：那些混合没有被测到。全部窗口的版本还要为每个窗口捕获一组 MTP 图（`mtp_impl.h` 的 frame 张量按 D 的宽度布局，主机 ingress/egress 的步长也是 D），改动大，这里无法验证。

和 DFlash 自适应的区别：`family/impl/adaptive_dflash.h` 按（批大小、上下文段）在所有会话之间学习每个窗口的“每个提交 token 的秒数”，只从在该窗口上跑过的轮学习，每 32 次决定探测最久没用的窗口，好 10% 才换。这里的策略按会话学习接受率、按批大小标定轮代价，一个宽轮就给出所有更小窗口的答案。回放显示这能减少探测的损失，但没有改变结论：工作负载均匀时，任何自适应策略都只能追平最好的固定值，并付出探测的代价。

重新考虑的条件（卡上）：用 `--request-log-jsonl` 记录真实会话的 `accepted_per_position`，如果同一个引擎上会话之间的接受率分布像上表的混合那样分散（一部分会话第一个草稿的接受率低于不推测的平衡点，27B GGUF 上约为 T1/T0 − 1），再把这些分布和量到的 T0–T3 填进 `mtp_window_sim.py` 的 `workloads()` 重跑；{0, D} 相对于最好的固定草稿数超过约 4% 时值得实现 {0, D}（不需要新的图），全部窗口比 {0, D} 再高约 4% 时才值得做每窗口的图。

### 验证（无 GPU）

2026-12-22，4 vCPU 虚拟机，无 GPU，GCC 13：

- `fork/patches/tests/native/test_mtp_graph_allowance.py`（43 项）：把 `layouts_impl.h` 中 MTP 分支的原文、`graph_topology_allowance`、`checked_mul`/`checked_add`，`target_support.h` 的 `graph_profiles_through`，`api/types.h` 的 `decode_batch_capacity` 与 qwen3_5 的 `mtp_graph_profiles` 截取出来编译：不设开关时 32 lane、容量 8192 为 32 × 82 MiB（2.56 GiB），2304 的 board 为 128 × 12 MiB；设为 N 时为每 lane N MiB，不超过 4096 的计划不变，N < 12 等于 12；非法值抛出异常；拒绝信息只在开关降低预留的 MTP 计划上追加，并写出实际预留的 MiB；KV 定容的后端与无法归属时的拒绝只在开关降低预留时改变，且 `lowers(capacity)` 在一组容量、窗口、lane 数与 N 上恰好等于“规划器的 MTP 分支预留得比上游少”（容量 ≤ 4096 或 N ≥ 82 时与上游相同）。pin 检查三处 hook、`registry.cpp` 传入的 `effective.max_context` 就是规划器的容量，并检查所有目标的 `mtp_graph_profiles` 都不设拓扑类、都以 `capacity - 1` 结束。
- `fork/patches/tests/native/test_mtp_packed_prefill.py`（18 项）：把 `readout_policy.h` 的 `can_pack_prefill_only` 原文与上游的函数体（作为参照）一起编译，在全部 3 × 16 种输入上，`pack_mtp` 为 false 或省略时与上游相同；为 true 时只有 MTP 改变，且恰好在没有 decode lane 时打包；开关只认 `1`，且 `SUROGATE_SERVE_MTP_STAGE_TOGETHER=0` 时关闭。pin 检查执行器的调用、打包分支（`packable >= 2` 时 `run_mixed_round(RoundMembership{})`）、流水线在此之前离开、MTP 的一起暂存，以及零 lane 混合轮对 MTP prompt 的前提。
- `fork/patches/tests/native/test_mtp_burst_ttft.py`（4 项）：卡上测量用的客户端对本机的假服务器（其中一个请求返回 HTTP 429）运行：失败的请求被记录而不是让整次运行崩溃，所在的 burst 不进统计，退出码 2，`--out` 仍然写出；`diff` 把失败的请求与不同的文本分开计数。
- `fork/patches/tests/native/test_mtp_window_sim.py`（10 项）：回放的固定草稿数还原它所依据的行（35B 的 32.6/35.2/34.6/32.6，27B 的 83.3/76.9/69.9，Spark 的 59.5/57.1，误差 1.5% 以内）；宽轮对更小窗口的反事实在同一组随机数上成立。
- 编译：`registry.cpp`、`engine.cpp`（包含 `concurrent_executor.h`）与 qwen3_5 的 `variant.cpp`（实例化 `layouts_impl.h` 与 `program_impl.h`）按 `sinfer_engine` 的头文件目录与 `-O3 -DNDEBUG` 编译通过，目标文件里有 fork 函数的符号；qwen3_5_moe 的 `variant.cpp`、上游的 `test_readout_policy.cpp` 与 `test_executor_failure_lock.cpp`（加 fork 头文件目录）语法检查通过。没有链接，也没有在 GPU 上运行。

### RTX 5090 测量（未验证）

```bash
# T85 第 1 步：量出每 lane 的 MTP 图字节（不设开关）。27B nvfp4-all、27B UD-Q4_K_M GGUF 与 35B-A3B，草稿 1/2/3，
# 32 与 64 lane；N 按权重格式分开取（GGUF 的图更大）。
for d in 1 2 3; do for lanes in 32 64; do
  SUROGATE_SERVE_MEM_TRACE=1 surogate serve <artifact> --spec mtp --draft-tokens $d --spec-max-lanes all \
    --max-num-seqs $lanes --max-model-len 32768 --kv-capacity auto 2>&1 | grep -E 'KV capacity|decode graphs captured'
done; done
# T85 第 2 步：N = ceil(1.5 × 第 1 步里最大的 observed/lanes)，同样的组合再启动一次。
SUROGATE_FORK_SERVE_MTP_GRAPH_MIB=<N> SUROGATE_SERVE_MEM_TRACE=1 surogate serve <artifact> --spec mtp --draft-tokens 3 \
  --spec-max-lanes all --max-num-seqs 64 --max-model-len 32768 --kv-capacity auto 2>&1 | grep -E 'KV capacity|MTP_GRAPH_MIB'
# T85 第 3 步：LoRA 与草稿头一起：--enable-lora --max-loras 1 --max-lora-rank 16，开关打开，读 mem-trace sizing 一行。
# T85 第 4 步：开关打开时的贪心输出与不设开关时比较（同一并发、同一请求集合，KV 不成为瓶颈）。
python3 -I fork/patches/bench/serve_greedy_diff.py run --url http://127.0.0.1:8080 --model <name> --out off.jsonl
python3 -I fork/patches/bench/serve_greedy_diff.py run --url http://127.0.0.1:8080 --model <name> --out on.jsonl
python3 -I fork/patches/bench/serve_greedy_diff.py diff off.jsonl on.jsonl

# T86：27B nvfp4-all（与 9B）--spec mtp --draft-tokens 1 --max-num-seqs 8，空闲引擎上 4 与 8 个同时到达的约 200 token prompt。
surogate serve <artifact> --spec mtp --draft-tokens 1 --max-num-seqs 8
python3 -I fork/patches/bench/mtp_burst_ttft.py --url http://127.0.0.1:8080 --model <name> --burst 4 --bursts 20 --out off4.jsonl
python3 -I fork/patches/bench/mtp_burst_ttft.py --url http://127.0.0.1:8080 --model <name> --burst 8 --bursts 20 --out off8.jsonl
SUROGATE_FORK_SERVE_MTP_PACKED_PREFILL=1 SUROGATE_SERVE_PACK_TRACE=1 surogate serve <artifact> --spec mtp --draft-tokens 1 \
  --max-num-seqs 8 --request-log-jsonl on.log.jsonl
python3 -I fork/patches/bench/mtp_burst_ttft.py --url http://127.0.0.1:8080 --model <name> --burst 4 --bursts 20 --out on4.jsonl
python3 -I fork/patches/bench/mtp_burst_ttft.py --url http://127.0.0.1:8080 --model <name> --burst 8 --bursts 20 --out on8.jsonl
python3 -I fork/patches/bench/mtp_burst_ttft.py diff off8.jsonl on8.jsonl
# 稳态 decode 与接受率：开关关闭与打开各跑一次 1 用户 decode（同一客户端），比较 tok/s 与请求日志的 accepted_per_position。
```

怎么读：

- T85 第 1 步：`KV capacity … graphs=<observed>/<allowance>` 中 observed 除以 lane 数就是每 lane 的字节；`allowance` 应为 lane × 82 MiB。第 2 步：`resolved=` 增加约 lane × (82 − N) MiB 换算的 token 数（27B FP8 KV 每 token 32 KiB），`graphs=` 的 observed 与第 1 步相同，引擎正常启动并服务；第 4 步 `diff` 退出码为 0。证伪：observed/lane 超过约 55 MiB（收益不到三分之一），或 N 按 1.5 倍设置仍被拒绝（说明图字节随上下文或批的组成变化，单一的每 lane 值不够）。若 observed/lane 大于 12 MiB，把 N 设成 12 再启动一次：应在图捕获后以 `CUDA Graph preparation consumed … SUROGATE_FORK_SERVE_MTP_GRAPH_MIB=12 booked 12 MiB a lane` 拒绝，这证实“太小时大声失败”。第 3 步应显示 `adapter banks … (counted)`，并能启动和服务一个带适配器的请求；同样的命令改用 `--max-model-len 2304` 时应显示 `(not counted)`，与不设开关相同（开关在那里不降低预留）。第 4 步只证明批的调度相同时输出相同；KV 成为瓶颈的负载下调度可能不同，不在这一步的范围内。
- T86：开关关闭时 `packed_prefill_rounds_total` 不增加；打开时增加，`pack-trace: staged=… packable=…` 中 packable ≥ 2。证实：8 个同时到达时每次 burst 最大 TTFT 的 p50 比关闭时低 15% 以上（预期 35–45%），4 个时也更低；1 用户 decode tok/s 与 `accepted_per_position` 在 2% 以内不变。证伪：最大 TTFT 不降低，或接受率下降（说明零 lane 轮写入的草稿头 KV 有问题，按缺陷处理）。`diff` 报告的不同文本条数要记下（容差：接近平局处的 token 可能变化）；全部不同或输出明显错误按缺陷处理。`mtp_burst_ttft.py` 以退出码 2 结束时（有请求失败，例如 429 或超时）那次运行不算测量，失败的请求会列出，重跑之前先查明原因。

## GGUF 解码链的依赖启动（ledger T89）

开关 `SUROGATE_FORK_SERVE_DECODE_PDL=1`，默认关闭，每个进程读一次；设了 `SUROGATE_SERVE_NO_PDL` 或设备低于 sm_90 时也保持关闭（它要求上游的 `sinfer::pdl::pdl_supported()`）。路线图计划 P3-1。按构造与关闭时逐位相同，还没有在 GPU 上确认；速度没有测量，所以默认关闭。

### 做了什么

单路解码时 CUDA graph 里每个 kernel 节点都要等前一个 grid 全部结束、写回之后才开始启动。开关打开时，下面这些 kernel 改为以 programmatic dependent launch（`cudaLaunchAttributeProgrammaticStreamSerialization`，经上游的 `sinfer::pdl::launch_dependent`）启动，范围是 1–8 列（解码、MTP 验证、窄轮；prefill 不变）：

| kernel | 上游启动处 | 范围 |
|---|---|---|
| `rmsnorm_cta_bf16x2_kernel` | `launch_rmsnorm_cta`（`ops/launcher/rmsnorm.cu`） | Plain 与 Offset，block 128/256/512 |
| `rmsnorm_d2048_bf16x2_kernel` | `launch_rmsnorm` 的 d2048 分支 | Plain |
| `quantize_q8_1_planes_kernel` | `quantize_q8_1_planes_launch`（`ggml_q8_1.cu`） | 全部 |
| `dense_decode_kernel<Codec>` | `run_dense` 的行 kernel 分支（`ggml_linear.cu`），`linear` 与 `linear_add` 都经过它 | Q4_K、Q5_K、Q6_K |
| `swiglu_decode_kernel<G, U, 2>` | `swiglu_decode_launch` 的 `scalar`（`ggml_swiglu.cu`） | gate 与 up 都是 K-quant |
| T62 的 `dense_decode_ranges_kernel`、T63 的 `rmsnorm_q8_*` | `ggml_decode_fusion.cu` | 它们各自的开关打开时 |

每个 twin（`fork/native/serve/decode_pdl.cu`）是上游 kernel 的主体原样复制，在第一条语句之前加上 `griddepcontrol.wait` 和 `griddepcontrol.launch_dependents`（`decode_pdl::enter<true>()`，`surogate_fork/decode_pdl.cuh`）。T62/T63 的 kernel 多一个 `Dependent` 模板参数，`false` 的实例与改动前的 SASS 逐条相同。没有做权重的 L2 预取：它会和前一个 kernel 的尾部抢带宽，要单独测量，留给以后。

### 为什么不会读到旧数据

规则（`fork/tools/pdl_sass_check.py` 检查：pytest 在 sm_120a 与 sm_90a 的 SASS 上查；serve 构建中 ctest 的 `sinfer_fork_decode_pdl_sass_test` 查实际构建出的 `decode_pdl.cu`、`ggml_decode_fusion.cu` 目标文件里 sm_90 及以上的每个 cubin，每个架构恰好 34 个依赖实例；sm_89 上 `griddepcontrol` 编译为空、开关也不会打开，不查）：

- R1：等待（SASS `ACQBULK`）之前，任何路径上都没有全局或通用内存指令（只有常量区的参数加载 `LDC`/`LDCU` 与 `S2R`/`S2UR`）。L2 预取 `CCTL.*.PF*` 允许，`LDG.E.CONSTANT` 读只读权重也不允许，因为规则不知道前一个 kernel 写哪些缓冲。
- R2：任何路径都不能在等待之前到达 `EXIT`。
- R3（只关系速度）：每条到达 `EXIT` 的路径都经过触发（SASS `PREEXIT`）。

等待在“它依赖的 kernel 全部完成且写入可见”之后返回。依赖启动依赖的是同一流中紧挨着它的前一个 kernel（graph 捕获后是同一条边，只是边的类型变为 programmatic）。归纳：twin 的等待返回时，前一个 kernel P 已完成；P 若是普通启动，它在自己的前一个完成之后才开始；P 若是 twin，它在自己的等待返回之后才能完成（R2）。所以等待返回时，流中它之前的全部工作都已完成，这正是普通启动开始时的状态；而 twin 只在此之后访问内存（R1），读后写、写后读的关系都与普通启动相同。触发不排序任何内存：后继要等的是完成，不是触发，所以生产者在触发之后写什么都无关紧要（twin 的触发紧跟等待，它的全部写入都在触发之后）。从不触发的前驱（cuBLASLt、CUTLASS、T46、T58、所有没转换的 kernel）只是让 twin 在它的 block 全部退出后才被调度，等待照样保证可见。memcpy、memset、host 与 event 节点之后的 twin 是普通边；twin 之后普通启动的 kernel 照常等 twin 完成；两次 graph launch 之间是完全的依赖。`test_decode_pdl.py` 用一个 happens-before 模型把这段论证跑了一遍：只含 R1/R2 kernel 的链没有竞争，违反 R1 或 R2 的植入都被发现（R2 的情形是：前一个依赖 kernel 不等待就先完成，后面 twin 的等待本身没错，却读到再前一个 kernel 的旧数据）。

逐对的结论（消费者在等待前读什么、生产者在触发后写什么）：

| 消费者（twin） | 常见的前驱 | 消费者等待前读 | 前驱触发后写 | 依据 |
|---|---|---|---|---|
| norm | 上一层 down 的 `dense_decode`（累加进残差 h）、`linear_add` 的其他格式、embedding、注意力 | 无（参数） | h | 等待在 h 写完之后返回 |
| q8 量化 | norm twin、T63 norm、GDN 输出 | 无 | norm 输出 | 同上；平面暂存区的写后读由归纳保证（上一个读平面的投影已完成） |
| `dense_decode`（q/k/v、o、down） | q8 twin、前一个 `dense_decode` twin、T62 的网格 | 无 | 前一个投影的输出，或残差 | 累加读写 h 也在等待之后 |
| swiglu | q8 twin、T63 norm | 无 | 平面 | 同上 |
| T62 网格 / T63 norm | q8 twin / down 或 o 的 twin | 无 | 平面 / 残差 | 同上 |
| norm（GGUF K-quant MoE 层之后） | sparse_moe decode 的 D4（上游的依赖启动，前面是普通启动的 D1/D2 与依赖启动的 D3） | 无 | 残差 | 等待 = D4 已完成；D4 的每个 block 先等待，所以 D3、D2 也已完成，与普通启动开始时相同 |
| q8 量化（o 投影，sm_90） | FA3 的 split combine（上游的依赖启动，前面是普通启动的 forward） | 无 | 注意力输出 | 等待 = combine 已完成；combine 的最后一个 block 总要等待（它重置的 tile 计数器指针总是设了），所以 forward 也已完成 |

上游已有的 PDL 用户都是第一个 kernel 用普通启动、后面的 kernel 依赖它：`ops/gdn_input_proj/q4_q5`；`sparse_moe` 的 decode（D3、D4，按 `SINFER_GGML_FOR_EACH_TYPE` 为每种 GGUF 格式实例化，GGUF K-quant MoE 模型会走到）与 small_t（S2）；sm_90 上 FA3 的 split combine。`q4_q5` 的依赖 kernel 在等待之前读同一个激活（它的主 kernel 之前写好的数据），在结尾等待：它们在检查器下 R1 全部不通过（这是它们的设计），16 个 small-T 实例的 R2 也不通过（行越界的 block 在等待之前退出）。这不影响正确性：一个 grid 只要有一个 block 等待，它的完成就意味着主 kernel 已完成。twin 可以跟在其中两类后面（上表最后两行）：下一层的 norm twin 跟在 sparse_moe 的 D4 后面，o 投影的 q8 twin 跟在 combine 后面；按同一条理由，等待返回时它们之前的工作都已完成。`q4_q5` 后面是 GDN 递推（普通启动），没有 twin。

### 与其他开关的组合

- `SUROGATE_SERVE_NO_PDL=1`：本开关一起关闭。
- T58（`SUROGATE_SERVE_GGML_DECODE_COLUMNS`）：T58 的钩子在前，接手的调用用 T58 的普通启动；T89 只在 T58 不接手时生效。输出都逐位相同。
- T62、T63：两个开关打开时，融合 kernel 以各自的 `Dependent` 实例启动。
- T82（`SUROGATE_FORK_GGML_DECODE_ROWS`）：一块多行的 kernel（单独的和 T62 网格里的）没有依赖形式，T82 接手的单列调用用普通启动；norm、量化与 SwiGLU 的 twin 照常。两个开关一起打开时输出仍逐位相同，但 T89 能藏住的边变少。
- T46 与其他 NVFP4、W8、BF16、FP8 的 GEMV：没有转换，普通启动；这些模型上只有 norm twin 生效，前后都是不触发的 kernel，预计没有收益。
- T145（`SUROGATE_FORK_SERVE_NVFP4_DECODE_PDL`）：NVFP4 的单 token GEMV 有自己的 twin（下一节）；两个开关一起打开时，norm twin 后面的 GEMV 也是依赖启动。
- graph 捕获、链式 graph（每轮最多 8 次 graph launch）与 `cudaGraphExecUpdate`：开关每个进程固定，捕获的拓扑与边类型每次相同。

没转换的：rope、注意力、GDN（路线图 R31）、采样器；T=2 的 `swiglu_k_dual_kernel`、mixed 与 tile 路线、`dense_i8_kernel`（T≥3 的大矩阵）、Q8_0/IQ4_NL/F16 的路线、T58 的列 kernel、Gated/Add/d128/warp 的 norm。它们保持普通启动，与相邻 twin 的边就是普通的串行边。

### 每层的依赖边（按代码计数）

单路解码（T=1），Llama/Qwen3 类的 GGUF K-quant 层，其他开关关闭：上游 15 个 kernel 中 12 个是 twin，两端都是 twin 的边 11 条（norm→量化→q→k→v，o 量化→o→post norm→量化→swiglu→down 量化→down→下一层 norm），另有注意力 reduce→o 量化 1 条（前驱不触发）。T62 与 T63 都打开时 11 个 kernel 中 8 个是依赖启动，两端都是的边 7 条。Qwen3.5 的 GDN 层只有 MLP 一段（post norm 到下一层 norm）。

### 本机检查

2026-12-22，4 vCPU 虚拟机，无 GPU，nvcc 13.5（sm_120a），GCC 13：

- 编译：`decode_pdl.cu`、`ggml_decode_fusion.cu` 与改过的四个上游 TU（`rmsnorm.cu`、`ggml_q8_1.cu`、`ggml_swiglu.cu`、`ggml_linear.cu`）用 serve 归档的选项编译通过；GPU 测试 `test-fork-decode-pdl.cpp` 只做了语法检查，没有链接，也没有在 GPU 上运行。
- 检查器：20 个 twin 与 T62/T63 的 14 个 `Dependent` 实例 R1、R2、R3 全部通过；`Dependent = false` 的实例里没有 `ACQBULK`/`PREEXIT`。植入错误的 15 个 kernel（`fork/patches/tests/native/pdl_fixtures/planted.cu`：等待前加载、存储、原子操作、读只读权重、cp.async、循环、只有一个线程等待、等待前退出、没有等待、没有触发、只在一个分支触发）中 11 个按名字预期失败，4 个正确的通过。
- 与上游相同的证据：去掉 `ACQBULK`/`PREEXIT`、把代码地址换成指令序号后，20 个 twin 中 15 个的 SASS 与上游 kernel 逐条相同；其余 5 个（`swiglu_decode_twin` 的部分格式组合）只是寄存器分配与调度不同。20 个的 PTX 去掉两条 `griddepcontrol` 后都与上游相同，算术指令的计数相同，寄存器数相同（例如 `dense_decode` Q4_K/Q5_K/Q6_K 为 45/56/74），0 字节栈、无 spill。改过的四个上游 TU 中全部 627 个 kernel 与合并基点的 SASS 逐条相同，T62/T63 的 14 个普通实例也与改动前相同：开关关闭时设备代码没有变化，主机上每次启动多一次返回 false 的函数调用（graph 捕获之后没有）。
- 构建出的机器码：`decode_pdl.cu` 与 `ggml_decode_fusion.cu` 按 serve 归档的选项（`--expt-extended-lambda`、`-Xcompiler=-fPIC`、`--compress-mode=size`）为 sm_89、sm_90a、sm_120a 编译并打成一个静态库，用 ctest `sinfer_fork_decode_pdl_sass_test` 的参数检查：sm_90 与 sm_120 各 34 个依赖实例，68 个全部通过 R1、R2、R3；不加 `--min-arch 90` 时 sm_89 的 34 个副本（`griddepcontrol` 在那里编译为空）按预期失败。H100 上运行的 sm_90a twin 因此也查过了。`test_decode_pdl.py` 每次都重做这项检查（`test_sass_checker_run_of_the_serve_build`）。GPU 测试新增的部分（T=4、T=8 的情形，经过 T62/T63 调用点的链，四种设置）只做了 g++ 13 与 clang 18 的语法检查。
- pytest：`test_decode_pdl.py`（主机检查、启动模型、检查器、源码 pin，找到 nvcc 时的 SASS/PTX 比较）；`test_ggml_decode_fusion.py` 跟着改了三处 pin（`run_dense` 去掉 T89 的钩子后再取条件、`launch_rmsnorm` 的摘要、`Dependent = false` 的名字），`test_ggml_decode_columns.py` 不变。

收益只是估计：每条边能藏住多少没有在 RTX 5090 上测过，也没有人单独测过一条边。0.45 us 这个数是从 PATCHES.md 的一对运行推出来的：H100 上 Qwen3-8B-FP8 单路，注意力 combine 带 PDL 221.1 tok/s、不带 220.3 tok/s，每次各一次运行，没有给出离散；(1/220.3 − 1/221.1) s ≈ 16.4 us/token，除以 36 层约 0.456 us，相差 0.36%，可能在运行间的波动之内。它是估计，不是测量。按这个数，1B 级的 16 层模型约 180 条边、约 0.08 ms/token，8B 级 32 层约 0.16 ms/token；与小模型约 1.1 ms/token（本卡上最好的小型 dense GGUF 约 864–912 tok/s）相比是几个百分点。计划给出的修正值是单路 +1% 到 +5%。两者都不是测量，以下面的测量为准。

### RTX 5090 上的测量

```bash
make serve-test-build
# 0. 机器码（不需要 GPU）：检查器查构建出的两个目标文件，应以 "68 functions checked, 0 failures"
#    结束（默认架构 89;90a;120a 时 sm_90 与 sm_120 各 34 个；架构不同时是 34 × sm_90 及以上的架构数）。
cd csrc/build-serve && ctest -R '^sinfer_fork_decode_pdl_sass_test$' --output-on-failure && cd -
# 1. 正确性：两项都应打印 ok。第一项以子进程在 T89 与 T62+T63 的四种设置（0/0、1/0、0/1、1/1）下
#    各跑两条链：解码链（10 种宽度与 token 数，1–4、8 列）和经过 T62/T63 调用点的同一条链
#    （NormQ8Window、ggml_linear_projections、ggml_swiglu；3 种）。每个子进程对每种情形先即时执行，
#    再捕获 graph，重放 16 次、每次都与即时执行的输出比较，然后连续重放 16 次、最后比较一次；
#    父进程要求每个子进程的全部输出与 0/0 的逐位相同，并检查次数（stderr 每种设置打印一行）：
#    T89 为 1 时五种 twin 都 > 0；T89 与 T62+T63 都为 1 时 k5（FusedRanges）、k6（FusedNormQ8）> 0，
#    其他设置下为 0；T62+T63 为 1 时 ranges、norms > 0。第二项是 T62/T63 的用例在 T89 为 1 时再跑
#    一次（只比较输出，不读 T89 的次数）。
cd csrc/build-serve && ctest -R '^sinfer_fork_(decode_pdl|ggml_decode_fusion_pdl)_test$' --output-on-failure && cd -

# 2. 端到端：同一张卡、同一构建，开关 0 与 1 各至少 3 次；再在 T62、T63 都打开时比较 0 与 1。
#    记录 GPU 序号、PCIe 宽度、功率上限（400 W 与 575 W 各一组）与采样到的 SM 时钟。
nvidia-smi --query-gpu=index,pci.bus_id,power.limit,clocks.sm --format=csv
for p in 0 1; do
  SUROGATE_SERVE_ROUND_TIMING=1 SUROGATE_FORK_SERVE_DECODE_PDL=$p \
    surogate serve models/<model>.gguf --port 8000 --served-model-name bench --no-thinking \
      --max-model-len 4096 --max-num-seqs 1 --no-prefix-reuse 2> serve_pdl$p.log &
  # 等待服务就绪后：
  python fork/patches/bench/ggml_decode_fusion_client.py run --model bench --seconds 90 --out pdl_$p.json
  kill %1; wait
done
python fork/patches/bench/ggml_decode_fusion_client.py compare pdl_0.json pdl_1.json   # 应打印 IDENTICAL

# 3. 节点间隙：解码中段录 10 秒，看相邻 twin 之间的间隙（开关 1 时后一个 kernel 可以在前一个结束前开始）。
SUROGATE_FORK_SERVE_DECODE_PDL=$p nsys profile --cuda-graph-trace=node --delay 30 --duration 10 -o pdl_$p \
  surogate serve models/<model>.gguf ...   # 同上，另开 client
nsys stats -r cuda_gpu_trace pdl_$p.nsys-rep > trace_$p.csv
```

模型：TinyLlama-1.1B Q5_K_M、Llama-3.2-1B Q4_K_M（2048 宽的 Plain norm 走 d2048 twin）、Qwen3.5-0.8B Q4_K_M、Qwen3.5-9B Q5_K_M、27B UD-Q4_K_M；小模型受启动约束最强。`serve_pdl$p.log` 的读法与 T62/T63 一节相同：每 5 秒一行 `round-timing: ... decode <ms>ms/<rounds>`，丢掉前两行，ms 之和除以 rounds 之和是每轮（最多 8 个 token）的毫秒数，每 token 的时间按 T62/T63 一节从客户端的 completion_tokens 算。`trace_$p.csv` 中 twin 的名字含 `_twin`，T62/T63 的依赖实例是最后一个模板参数为 `true` 的实例（`nsys stats` 默认打印 demangled 名字，例如 `dense_decode_ranges_kernel<5, true>`；`Lb1E` 只出现在 mangled 名字里）；比较每对相邻 twin 的“后一个开始 − 前一个结束”。`compute-sanitizer --tool racecheck` 只查共享内存的竞争，查不到这里的跨 kernel 竞争；这里的判据是逐位比较。

判定：

- 证实：第 0 步通过，第 1 步两项 ok，第 2 步 IDENTICAL，开关 1 的 ms/token 在 3 次运行的离散之外下降，第 3 步相邻 twin 的间隙缩小或为负。所有模型（包括一个 NVFP4 或 BF16 模型，那里只有 norm twin）都不变慢时，才考虑默认打开。
- 否定：第 0 步失败（这个编译器把内存访问或退出放到了等待之前：不要打开开关，报告编译器版本与检查器的输出）；任何一次比较不同（停用并报告，这是缺陷）；或者 ms/token 没有下降、变慢。变慢时看第 3 步：等待中的 block 占住了 SM，或依赖 kernel 被提前调度后拖慢了前一个 kernel 的尾部。

## NVFP4 单 token GEMV 的依赖启动（ledger T145）

开关 `SUROGATE_FORK_SERVE_NVFP4_DECODE_PDL`，默认关闭（未设置、空或 `0`），每个进程读一次：`1` 打开依赖启动，`2` 打开依赖启动并在等待之前把权重预取到 L2；其他值在第一次单 token NVFP4 GEMV 启动时（引擎预热或捕获第一个解码 graph 时，在服务请求之前）抛出 `std::invalid_argument`，报错里写出变量名。设了 `SUROGATE_SERVE_NO_PDL` 或设备低于 sm_90 时保持关闭。设为 `1` 或 `2` 时 stderr 打印一行 `[fork T145] ...`，写明模式以及 T89 的 norm twin 是否打开（PDL 不可用时写明被忽略）。按构造与关闭时逐位相同，还没有在 GPU 上确认；不分配显存；速度没有测量，所以默认关闭。这是 P13 包里 S1i-4 一半中单 token 的部分。

### 做了什么

T89 只把 GGUF 解码链和共用的 rmsnorm 改成依赖启动；NVFP4 模型上 norm twin 后面的 GEMV 仍是普通启动，要等 norm 的 grid 全部结束才开始调度。开关打开时，单 token（解码）的 NVFP4 A16 GEMV 改成 twin，以 programmatic dependent launch（`sinfer::pdl::launch_dependent`）启动：

| kernel | 上游启动处 | 说明 |
|---|---|---|
| `nvfp4_gemv_kernel<G, S, E, O>` | `nvfp4_gemv.cu` 的 `launch_exact`、`launch_generic` | 注册形状与 hidden 2560 形状、通用 K 的单 token GEMV（`launch_nvfp4_decode`） |
| 同上 | `nvfp4_attn_input_decode.cu` | 注意力输入投影（q、k、gate、v 四段输出） |
| 同上 | `nvfp4_gdn_input_decode.cu`、`nvfp4_gdn_snapshot_decode.cu` | GDN 输入投影（含带卷积状态的快照输出） |
| 同上 | `nvfp4_linear_add_decode.cu` | o 与 down 投影，累加进残差 |
| `nvfp4_linear_swiglu_decode_kernel` | `nvfp4_linear_swiglu_decode.cu` | 27B 的 gate|up，输出 SiLU(gate)·up |

twin（`fork/native/include/surogate_fork/nvfp4_decode_pdl.cuh`）是上游 kernel 的主体原样复制，前面加一个序言：模式 2 时每个 warp 先对它要读的那几行权重的编码字节发 `prefetch.global.L2`（每个 lane 隔 32 步取一个 128 字节的位置，lane 0 再取行的最后一个字节，所以不管行怎样对齐，每条 L2 行都被点到；行号按上游 kernel 的算法从 `blockIdx`、`threadIdx` 重新算），然后是 T89 的 `decode_pdl::enter<true>()`（`griddepcontrol.wait`，再 `griddepcontrol.launch_dependents`）。twin 是模板，在上游的六个 TU 里与普通 kernel 并排实例化，因为其中三个 Output 类型是那些文件里的局部类型。每个上游文件加一行 include，每次启动之前加一个钩子，参数与网格就是那次普通启动的。

### 为什么不会读到旧数据

沿用 T89 的规则与论证（见上一节）：R1 等待之前没有全局或通用内存指令，R2 等待之前不能退出，R3 每条到达退出的路径都触发。R1 原本就允许 L2 预取（SASS `CCTL.*.PF*`）出现在等待之前：预取不把任何值送进寄存器，也不写内存；L2 是设备内存的一致点，前驱在完成之前写的内容都在 L2 里，等待之后的加载照样读到它们；等待之前也没有任何东西进入 L1。源码层面再把预取限制在权重编码上：twin 比上游 kernel 多一个参数 `prefetch_codes`，钩子把同一个 `codes` 指针再传一次，预取只用这个副本。权重在服务期间不被写，所以预取也不会去拉前驱正在写的行。用副本而不用 `codes` 本身，是因为从 `codes` 派生的指针一进入内联汇编，nvcc 13.5 就不再把主体里的权重加载编成只读形式（`LDG.E.64.CONSTANT` 变成 `LDG.E.64`），这样模式 2 读权重的方式就和上游不同了；用副本后两种模式的加载指令与上游逐类相同。`test_nvfp4_decode_pdl.py` 检查每个预取的来源只有 `codes`，并且植入的“预取激活”会被发现。

在不触发的前驱（cuBLASLt、CUTLASS、gated norm、注意力、所有没转换的 kernel）后面，twin 只是在前驱的 block 全部退出后才被调度，和 T89 一样。

### 能藏住什么

- 有收益的位置是 T89 的 norm twin 后面（`SUROGATE_FORK_SERVE_DECODE_PDL=1`）：norm twin 的第一条语句就触发，norm 只有一个或几个 block，GEMV 的 block 可以在 norm 运行时就驻留在其他 SM 上；模式 2 时这些 block 的权重行同时流进 L2。这样的边（按代码计数，27B nvfp4-all，64 层中 16 层注意力、48 层 GDN）：注意力层的输入 norm → 注意力输入投影（16 条），post norm → gate|up（64 条），共 80 条。GDN 层没有这条边：nvfp4-all 的 GDN 层先调 `gdn_norm_control_projection`，即 `ops::gdn_norm_gating_proj`，它以 bf16 的 gating 投影 kernel 结束（普通启动，不触发），GDN 输入投影的 twin 紧跟在它后面，和 T89 一节“GDN 层只有 MLP 一段”一致。
- 反方向的新边：T145 的 GEMV twin 也在第一条语句之后触发，所以后面的 norm twin 可以提前被调度（只能挤进 GEMV 的尾部，藏住的是启动间隙）：o 或 GDN 输出投影 → post norm（64 条），down → 下一层注意力层的输入 norm（16 条），共 80 条。down → GDN 层的输入 norm（48 条）没有收益，因为那个 norm 就是上面那个不等待的 gating kernel。
- GEMV twin 后面的 GEMV twin（gate|up → down）：后者的 block 只能挤进前者的尾部，预取还会和前者抢带宽，预计收益很小。
- T89 关闭时 GEMV twin 的 norm 前驱是普通启动、不触发，基本没有可藏的；日志那一行会提示这一点。
- 模式 2 的预取：每个 block 都发（序言没有按 block 区分）。只有在前驱运行时就驻留的第一批 block 能把预取和前驱重叠；之后的 block 的等待立即返回，它们的预取只是在主体再读同样的字节之前多出一份 L1 → L2 请求（27B 的 gate|up 有 2176 个 block，每个 warp 约 42 条行预取）。p2 对 p1 的比较因此同时检验这些多余的请求有没有代价。
- 估计（未测量）：每条 norm → GEMV 边 0.5–1.5 us，27B 的 80 条约 0.04–0.12 ms/token；GEMV → norm 的 80 条每条最多同样多，合计上限约 0.24 ms/token。不带草稿时约 13–14 ms/token，约 0.3–1.8%。待 RTX 5090 实测。

### 没有做的

- small-T（T = 2..7，MTP-1 的验证轮主要走这里）的 kernel：`nvfp4_small_t_kernel` 与 `nvfp4_linear_swiglu_small_t` 的 twin 没有做；因此 MTP-1 下只有草稿步受益。按同样的写法可以加，留给下一步。
- W4A4 与 CUTLASS GEMM（P13 的 S2i-3）：要给 `sinfer_nvfp4_cutlass` 打开 `CUTLASS_ENABLE_GDC_FOR_SM100`，这会改变开关关闭时上游 GEMM 的机器码；而在 fork 的 TU 里另编一份带 GDC 的实例，会和上游的 CUTLASS kernel 有相同的 mangled 名字、不同的主体（ODR 冲突）。两条路都不满足“关闭时上游机器码不变”，所以没有做。
- T46 的融合通用 GEMV（`SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED=1` 接手的调用）保持普通启动。

### 与其他开关的组合

- T89（`SUROGATE_FORK_SERVE_DECODE_PDL=1`）：建议一起打开，见上面。两者都只改启动方式，输出逐位相同。
- `SUROGATE_SERVE_NO_PDL=1`：本开关一起关闭。
- T46：接手的调用不经过本开关的钩子。
- graph 捕获与重放：开关每个进程固定，捕获的拓扑与边类型每次相同。

### 本机检查

2026-12-24，4 vCPU 虚拟机，无 GPU，nvcc 13.5，GCC 13：

- 编译：改过的六个上游 TU 与 `fork/native/serve/nvfp4_decode_pdl.cu` 用 serve 归档的选项（`-O3 -std=c++20 -Xcompiler=-fPIC --compress-mode=size -lineinfo`，没有 `--expt-relaxed-constexpr`）为 sm_120a 编译通过，六个上游 TU 另为 sm_90a 编译通过；GPU 测试 `test-fork-nvfp4-decode-pdl.cpp` 只做了 g++ 13 与 clang 的语法检查，没有链接，也没有在 GPU 上运行。
- 开关关闭时上游的机器码：六个 TU 里上游自己的 40 个 kernel（`nvfp4_gemv.cu` 30 个、注意力输入 2 个、GDN 输入 2 个、GDN 快照 1 个、linear_add 4 个、SwiGLU 1 个）的 sm_120a SASS 与合并基点（同一提交、没有本改动的构建）逐条相同（只把 `.reuse` 标记与结尾的 NOP 填充归一化，匿名命名空间的名字按路径不同）。主机上每次启动多一次返回 false 的函数调用（graph 捕获之后没有）。
- 检查器：sm_90a 与 sm_120a 各 80 个 twin（40 个 kernel 的等待形式与预取形式），用 ctest 的参数检查，160 个全部通过 R1、R2、R3；上游的 kernel 里没有 `ACQBULK`、`PREEXIT` 或 `CCTL`；等待形式里没有 `CCTL`，预取形式的 `CCTL` 都是 `CCTL.E.PF2`，都在等待之前；把激活的加载放到序言之前的变体，检查器报 R1 失败。
- 与上游相同的证据：两种形式的算术、转换、加载与存储指令按操作码计数都与对应的上游 kernel 相同（包括 `LDG.E.64.CONSTANT` 这类只读加载；第一版直接把 `codes` 传给预取的汇编，预取形式的权重加载变成了 `LDG.E.64`，这项检查发现了它，于是改成多传一个指针副本）；没有栈，没有 local memory。等待形式去掉两条 `griddepcontrol` 与多出的参数 `prefetch_codes` 的声明后，PTX 与上游相同（linear_add 与 SwiGLU 两个 TU 上比较）。sm_120a 上 `nvfp4_gemv.cu` 的 30 个等待形式中 16 个的 SASS 去掉 `ACQBULK`/`PREEXIT` 后与上游逐条相同，其余只是指令顺序不同。
- 主机检查（`nvfp4_decode_pdl_check.cpp`）：开关取值；每种行宽、每种 16 字节对齐下预取都点到行的每条 128 字节 L2 行、不越过行；预取的行号与上游 kernel 的行号相同，整个网格每行恰好一次（gemv 两种调度、五种行数；SwiGLU 的 gate 与 up 行）。
- pytest：`test_nvfp4_decode_pdl.py`（主机检查、源码 pin、钩子参数、预取来源、找到 nvcc 时的 SASS/PTX 检查）。

### RTX 5090 上的测量

```bash
make serve-test-build
# 0. 机器码（不需要 GPU）：应以 "160 functions checked, 0 failures" 结束（默认架构 89;90a;120a 时 sm_90 与
#    sm_120 各 80 个）。
cd csrc/build-serve && ctest -R '^sinfer_fork_nvfp4_decode_pdl_sass_test$' --output-on-failure && cd -
# 1. 正确性：应打印 ok。子进程在 T89 / T145 的六种设置（0/0、0/1、0/2、1/0、1/1、1/2）下各跑两条链
#    （hidden 2560 的注意力输入、o、GDN 输入、gate、down、通用 K；27B 的 gate|up 与 down），先即时执行，
#    再捕获 graph 重放 8 次、每次比较，再连续重放 8 次比较一次；父进程要求全部输出与 0/0 逐位相同，
#    T145 为 1 或 2 时两种 kernel 在对应模式下的依赖启动次数 > 0、另一模式为 0，T145 为 0 时都为 0。
cd csrc/build-serve && ctest -R '^sinfer_fork_nvfp4_decode_pdl_test$' --output-on-failure && cd -

# 2. 端到端：同一张卡、同一构建，T89 打开，T145 取 0、1、2 各至少 3 次；不带草稿（--spec none），1 lane。
#    记录 GPU 序号、PCIe 宽度、功率上限与采样到的 SM 时钟。
nvidia-smi --query-gpu=index,pci.bus_id,power.limit,clocks.sm --format=csv
for p in 0 1 2; do
  SUROGATE_SERVE_ROUND_TIMING=1 SUROGATE_FORK_SERVE_DECODE_PDL=1 SUROGATE_FORK_SERVE_NVFP4_DECODE_PDL=$p \
    surogate serve <qwen3_8_27b_nvfp4_all.sinfer> --port 8000 --served-model-name bench --no-thinking \
      --max-model-len 4096 --max-num-seqs 1 --no-prefix-reuse --spec none 2> serve_t145_$p.log &
  # 等待服务就绪后：
  python fork/patches/bench/ggml_decode_fusion_client.py run --model bench --seconds 90 --out t145_$p.json
  kill %1; wait
done
python fork/patches/bench/ggml_decode_fusion_client.py compare t145_0.json t145_1.json   # 应打印 IDENTICAL
python fork/patches/bench/ggml_decode_fusion_client.py compare t145_0.json t145_2.json   # 应打印 IDENTICAL
grep -h '\[fork T145\]' serve_t145_1.log serve_t145_2.log                               # 各一行，"T89's norm twins are on"

# 3. 节点间隙：解码中段录 10 秒，看 norm twin（名字含 rmsnorm_cta_twin）结束到下一个 nvfp4_gemv_twin /
#    nvfp4_swiglu_gemv_twin 开始的间隙，以及 GEMV twin 结束到下一个 norm twin 开始的间隙。GDN 输入投影的
#    GEMV twin 跟在 gating kernel（名字含 bf16_gdn_gating_proj）后面，它的间隙应没有变化。
SUROGATE_FORK_SERVE_DECODE_PDL=1 SUROGATE_FORK_SERVE_NVFP4_DECODE_PDL=$p nsys profile --cuda-graph-trace=node \
  --delay 30 --duration 10 -o t145_$p surogate serve ...   # 同上，另开 client
nsys stats -r cuda_gpu_trace t145_$p.nsys-rep > trace_t145_$p.csv
```

模型：27B nvfp4-all（hidden 5120，注册形状）与 Qwen3.5-4B NVFP4（hidden 2560，单 token 的每条路线都是解码 GEMV）。其他通用形状在 T=1 时大多不经过本开关：`linear_add` 与融合的注意力、GDN 输入投影走 W4A4（`nvfp4_linear_add_plan.cpp` 的 `resolve_route`、`nvfp4_attn_input_plan.cpp`），只有普通的 `ops::linear` 调用到 `launch_generic`；Qwen3-8B 的 NVFP4 导出连加载都不行（`targets/qwen3/impl/package.cpp` 只接受 `groupwise-int`），所以不用它。`serve_t145_$p.log` 的读法与 T62/T63 一节相同（`round-timing: ... decode <ms>ms/<rounds>`，丢掉前两行）。

判定：

- 证实：第 0 步通过，第 1 步 ok，第 2 步两次 IDENTICAL，模式 1 或 2 的 ms/token 在 3 次运行的离散之外比 0 低，第 3 步 norm → GEMV 的间隙缩小或为负。模式 2 不慢于模式 1 时预取（包括后面 block 多余的请求）没有净代价，快于模式 1 时预取有用；两种模式都在所有模型上不变慢时，才考虑默认打开。
- 否定：第 0 步失败（这个编译器把内存访问或退出放到了等待之前：不要打开开关，报告编译器版本与检查器输出）；任何一次比较不同（停用并报告，这是缺陷）；ms/token 没有下降或变慢（等待中的 block 占住了 SM，或模式 2 的预取拖慢了前一个 kernel 的尾部，或后面 block 多余的 L2 请求有代价）；第 3 步间隙没有变化（GEMV 的 block 在 norm 运行时没能驻留）。

## TensorRT-LLM 融合 MoE 的依赖启动与 widen 折叠（ledger T146）

开关 `SUROGATE_FORK_SERVE_TRTLLM_MOE_CHAIN`，默认关闭（未设置、空或 `0`），每个进程读一次：`1` 让 `trtllm_moe::run` 给内置的 TensorRT-LLM 融合 MoE 传 `enable_pdl = true`；`2` 让它的 finalize 直接把路由和写进 FP32 的 `routed_sum`，不再启动 widen kernel；`3` 两者都开。其他值在第一次服务轮（引擎预热或捕获第一个 graph 时，在服务请求之前）抛出 `std::invalid_argument`，报错里写出变量名。设了 `SUROGATE_SERVE_NO_PDL` 或设备低于 sm_90 时第 1 位关闭。设置后 stderr 打印一行 `[fork T146] fused MoE chain (...)`，写明两部分各自是否生效。按构造与关闭时逐位相同（下面的 SASS 检查），还没有在 GPU 上确认；不分配显存；速度没有测量，所以默认关闭。这是 P19 包（想法 S2i-4）。

### 做了什么

35B-A3B（Qwen3.6-35B-A3B NVFP4，40 层，hidden 2048，256 个专家，top-8，intermediate 512）从 2 个 token 起（`kSparseMoeTrtllmMinTokens`）由内置的 TensorRT-LLM CUTLASS 融合 MoE 计算路由专家，32 与 128 lane 的解码轮都走这里。上游以 `enable_pdl = false` 调用 `runMoe`，于是每层的七个 kernel 都是普通启动：`fusedBuildExpertMapsSortFirstToken`（一个 block 放不下时是三步的前序）、`expandInputRows`、`computeStridesTmaWarpSpecialized`、fc1 grouped GEMM、`doActivation`、fc2 grouped GEMM、`finalizeMoeRouting`；之后包装层再启动一个 `widen_kernel`，把 BF16 的结果转成 FP32 的 `routed_sum`。

- 第 1 位（pdl）：`launch()` 多一个默认为 `false` 的参数 `enable_pdl`，直接传给 `runMoe`；只有 `run()` 传开关的值。tactic 计时（`prepare()` 与轮中补调的 `time_candidate`）照旧是普通启动，所以选出的 tactic 与磁盘缓存和开关无关。这份 kernel 是 FlashInfer 的副本，用 `CUTLASS_ENABLE_GDC_FOR_SM100=1` 编译（它的条件包括 sm_120），`enable_pdl` 已经接到每个 kernel 的启动（moe_kernels 的各个 launcher，CUTLASS GEMM 通过 `tma_ws_input.enable_pdl`）；FlashInfer 自己在 sm_90 以上默认打开。
- 第 2 位（fold）：未融合的 finalize（默认；`SUROGATE_SERVE_MOE_TRTLLM_FUSED_FINALIZE=1` 时折叠不生效，widen 照旧）用同一个模板 `finalizeMoeRoutingKernelLauncher` 实例化，输出元素换成 `surogate_fork::trtllm_moe_chain::Bf16Widened`（`fork/native/include/surogate_fork/trtllm_moe_fold.cuh`），输出指针就是 `routed_sum`。它的转换先用上游 finalize 用的 `cutlass::NumericArrayConverter<__nv_bfloat16, float, 8>` 舍入到 BF16，再用 widen kernel 用的 `__bfloat162float` 展开，以 32 位存储。`run()` 用 `FoldOffer` 把 `routed_sum` 交给这一次 `runMoe`（线程局部，任何退出都撤回），vendored 的 `gemm2()` 只在 `OutputType == __nv_bfloat16` 且走未融合 TMA-WS finalize 的分支里取走它；没有被取走时 `run()` 照旧启动 widen。BF16 暂存块不再被写，但仍然保留，显存不变。

上游文件的改动：`trtllm_moe.cu` 一行 include、`launch()` 的参数、`run()` 末尾的一段；`cutlass_fused_moe_kernels.cuh` 一行 include 与 `gemm2()` 里的一个分支，分支的 finalize 调用除输出外参数与上游那次逐个相同（`test_trtllm_moe_chain.py` 检查）。

### 为什么输出不变

- fold：同一个 kernel 模板，同样的加载、同样顺序的 FP32 求和、同一个 float → BF16 转换，然后是 widen kernel 的那一步展开；元素宽 32 位而 GEMM 输出是 BF16，所以 `FINALIZE_ELEM_PER_THREAD` 仍是 128 / 16 = 8，网格与循环不变（头文件里有 `static_assert`）。SASS：折叠的四个实例（finalize 与 NoFilling，两种 scale 模式）与上游对应实例的算术指令序列逐条相同（FADD/FFMA/F2F.BF16.F32 的顺序），加载、等待、触发相同，32 位存储是两倍。主机上对全部 2^32 个 FP32 位型比较折叠的转换器与上游的两步，逐位相同。
- pdl：依赖启动只改调度，不改计算；需要的是每个 kernel 在等待（SASS `ACQBULK`）之前不访问全局内存、不能退出（T89 的 R1、R2）。`fork/tools/trtllm_moe_chain_sass_check.py` 对整个运行器检查：224 个严格的 kernel（前序、展开、finalize 及其折叠形式）通过 R1+R2；88 个 grouped GEMM（11 个 TU）因为有间接跳转（BRX）不能做 CFG 分析，改用前缀规则：第一条无谓词的 `ACQBULK` 之前没有内存指令、`EXIT`、`PREEXIT`、间接跳转，所有跳转都不越过它，所以每条路径先到等待。两个上游自己的例外，都在 `surogate_fork/trtllm_moe_chain.h` 里论证：
  - `computeStridesTmaWarpSpecialized` 中专家号超出专家数的线程在等待之前退出；它们不访问内存，专家 0 的线程总会等待，所以 grid 仍然只在前驱完成之后完成。
  - `doActivation` 在等待之前读 `expert_first_token_offset[num_experts]`（本轮展开后的行数，所有专家都在本卡时就是 tokens × top-k），由链的第一个 kernel 写。它的前驱 fc1 GEMM 的每个 CTA 都在自己的等待之后才触发或退出（上面的前缀规则），那次等待返回时 computeStrides 已完成；computeStrides 在自己的等待之后才完成，而那次等待在 expandInputRows 完成之后返回，expandInputRows 又在等第一个 kernel 完成之后。所以这次读在写完成之后。这是 TensorRT-LLM 自己的顺序，不是 fork 加的；硬件如果不这样保证，GPU 测试（每轮宽度都与上一轮不同）与卡上的贪心比较会发现。
- 链前面的 kernel（共享专家的 gate|up 或路由的选择 kernel）是普通启动；链的第一个 kernel 在它退出时才被调度，并且在访问内存之前等待。链后面的 kernel（widen、共享专家的 down 或 combine）是普通启动，等整条链完成。

### 能省多少（估计，未测量）

- pdl：每层 6 个内部边界（加上链首在前驱退出时就被调度），40 层，共 240 个，每个 0.5–1 us，约 0.12–0.24 ms/轮。
- fold：每层少一个 widen 节点（40 × 2–3 us = 0.08–0.12 ms），以及它的流量。widen 每元素读 2 B、写 4 B，共 6 B；折叠后 finalize 每元素写 4 B 而不是 2 B，多 2 B，所以净省 4 B：128 lane 时 128 × 2048 × 4 B × 40 = 42 MB，按约 1.5 TB/s 约 0.03 ms；32 lane 时 10.5 MB，约 0.007 ms。
- 合计：32 lane 约 0.21–0.37 ms/轮（0.12 + 0.08 + 0.007 到 0.24 + 0.12 + 0.007），约 12.5–15 ms 一轮的 1.4–2.9%；128 lane 约 0.23–0.39 ms，约 30–35 ms 一轮的 0.6–1.3%，接近噪声。待 RTX 5090 实测。

### 没有做的

- 融合 finalize 的 epilogue（`SUROGATE_SERVE_MOE_TRTLLM_FUSED_FINALIZE=1`）不折叠：它用 `red.global.add` 按完成顺序累加进 BF16，本来就不逐位确定；这时 widen 照旧。
- 链后面的 kernel 不改成依赖启动（它们是 sparse_moe prefill 族的上游 kernel）。
- tactic 计时不打开 PDL：计时结果与开关无关，代价是打开后选出的 tactic 不一定是 PDL 下最快的。

### 与其他开关的组合

- `SUROGATE_SERVE_NO_PDL=1`：第 1 位一起关闭，第 2 位不受影响。
- T89、T145：不同的 kernel，互不影响。
- graph 捕获与重放：开关每个进程固定，捕获的节点与边类型每次相同；折叠时 graph 里少了 widen 节点。

### 本机检查

2026-12-24，4 vCPU 虚拟机，无 GPU，nvcc 13.5，GCC 13：

- 编译：改过的 `cutlass_fused_moe_instantiation.cu`、`trtllm_moe.cu` 与 `fork/native/serve/trtllm_moe_chain.cu` 用 `sinfer_trtllm_moe` 的真实编译命令（多一个 fork include 目录）为 sm_120a 编译通过；GPU 测试 `test-fork-trtllm-moe-chain.cpp` 与新的归档、`libsinfer_core.a` 链接通过，在没有 GPU 的机器上返回 77（跳过），没有在 GPU 上运行。
- 开关关闭时上游的机器码：`cutlass_fused_moe_instantiation.cu` 的 427 个上游 kernel 与 `trtllm_moe.cu` 的 3 个 kernel 的 sm_120a SASS 与合并基点逐条相同（`trtllm_moe.cu` 只有按路径生成的匿名命名空间名字不同）；新增的只有折叠的 4 个 finalize 实例。主机上每轮多一次读开关、一次线程局部的交接。
- 检查器：上面的 224 + 1 + 190 + 88 个 kernel 全部通过；植入的违规（doActivation 多一个等待前的加载、只读形式的加载，GEMM 前缀里的加载或越过等待的跳转，computeStrides 等待前的加载，严格 kernel 等待前的退出）都被发现。
- pytest：`test_trtllm_moe_chain.py`（主机检查、全部 FP32 位型的转换器比较、源码 pin、检查器的植入违规、找到 nvcc 与 CUTLASS 时的 SASS 比较与检查器）。

### RTX 5090 上的测量

```bash
make serve-test-build
# 0. 机器码（不需要 GPU）：一个 FP4 架构时应以 "strict 224, strides 1, activation 190, gemm 88, folded 4; 0 failures"
#    结束（sm_120a 一个架构，这个提交构建出的目标文件上的输出）；N 个 FP4 架构时每个数乘 N。
cd csrc/build-serve && ctest -R '^sinfer_fork_trtllm_moe_chain_sass_test$' --output-on-failure && cd -
# 1. 正确性：应打印 ok。子进程在开关 0、1、2、3 下各跑 35B-A3B 一层的路由部分（两层共用工作区，32、7、128、2
#    token 的轮背靠背、不同步），先即时执行，再捕获 graph 重放 4 次、每次比较；父进程要求全部 routed_sum 与 0
#    逐位相同，第 1 位置位时每次 run() 都带 enable_pdl，第 2 位置位时每次都折叠，否则都为 0。
cd csrc/build-serve && ctest -R '^sinfer_fork_trtllm_moe_chain_test$' --output-on-failure && cd -

# 2. 端到端：同一张卡、同一构建，开关取 0 与 3（再分别取 1、2 看两部分各自的贡献）各至少 3 次；32 与 128 lane。
#    记录 GPU 序号、PCIe 宽度、功率上限与采样到的 SM 时钟。
nvidia-smi --query-gpu=index,pci.bus_id,power.limit,clocks.sm --format=csv
for v in 0 1 2 3; do
  SUROGATE_FORK_SERVE_TRTLLM_MOE_CHAIN=$v surogate serve <qwen3_6_35b_a3b_nvfp4.sinfer> --port 8000 \
    --served-model-name bench --no-prefix-reuse --max-num-seqs 32 --max-model-len 4096 2> serve_t146_$v.log &
  # 等待服务就绪后：
  python -m surogate.serve.tools.bench.serve_http_bench --url http://127.0.0.1:8000 --model bench --label t146_$v \
    --concurrency 32 --prompt-tokens 512 --output-tokens 128 --warmup 15 --seconds 60 > bench_t146_$v.json
  python -I fork/patches/bench/serve_greedy_diff.py run --url http://127.0.0.1:8000 --model bench \
    --out greedy_t146_$v.jsonl --concurrency 32
  kill %1; wait
done
python -I fork/patches/bench/serve_greedy_diff.py diff greedy_t146_0.jsonl greedy_t146_3.jsonl   # 应完全相同
grep -h '\[fork T146\]' serve_t146_3.log                             # 一行，"dependent launch on; finalize stores the FP32 routed sum"

# 3. 节点间隙：解码中段录 10 秒，看每层 expandInputRows → … → finalizeMoeRouting 之间的间隙（应缩小或为负），
#    以及 widen_kernel 是否从 trace 里消失（开关 2、3）。
SUROGATE_FORK_SERVE_TRTLLM_MOE_CHAIN=$v nsys profile --cuda-graph-trace=node --delay 30 --duration 10 -o t146_$v \
  surogate serve ...   # 同上，另开 client
nsys stats -r cuda_gpu_trace t146_$v.nsys-rep > trace_t146_$v.csv
```

判定：

- 证实：第 0 步通过，第 1 步 ok，第 2 步贪心输出完全相同，开关 3 的生成 tok/s 在 3 次运行的离散之外高于 0（32 lane 预计 +1.4–2.9%，128 lane 约 +0.6–1.3%），第 3 步链内间隙缩小、widen 消失。开关 1、2 都不变慢且没有其他代价时，可以考虑默认打开第 2 位（它逐位相同，省一个节点）。
- 否定：第 0 步失败（这个编译器把内存访问或退出放到了等待之前：不要打开第 1 位，报告编译器版本与检查器输出）；第 1 步或第 2 步有任何不同（停用并报告，这是缺陷，先分别试 1 与 2 找出是哪一部分）；tok/s 没有上升或下降（等待中的 block 占住了 SM，或者这些 kernel 的尾部本来就没有间隙）；显存峰值变大（不应该：没有新分配）。

## 开关值的检查（ledger T34–T37、T70、T92、T117、T122）

下面这些变量的原生读取都晚于模型加载：T34–T37 的 FP8 冻结权重开关在第一次前向，T117 的余量在第一次记录槽时，T70 的种子在第一次优化器步（CUDA graph 下在整步捕获里面），T92、T122 在 cpu_training 的第一次前向或反向（之前是整个主机加载）。其中几处还只读了一部分：`SUROGATE_FORK_KEEP_ATTENTION_MARGIN_MIB=4G` 是 4 MiB 的余量、`0x800` 是 0；T34–T37 与 `SUROGATE_FORK_FP8_CACHE_STRICT` 把除 `0` 之外的任何值都当作开，`false` 也是；T70 的种子接受前导空格和八进制；T92 把空值当作错误，而它的兄弟开关都把空值当作未设置。

现在原生代码用同一个读取规则（`fork/native/include/surogate_fork/switch_value.h`）：开关（flag）只接受未设置、空、`0`（关）与 `1`（开）；MiB 数只接受十进制数字（没有符号、空格或后缀，上限 2^40）；uint32 接受十进制或 `0x` 十六进制；T92 接受 `1`、`0`、`gather`、`grads`，空值同未设置（两部分都开）。其他值抛出 `std::invalid_argument("<变量>=<值> is not accepted: expected <接受的值>")`。`surogate/_fork/switch_values.py` 在 `SFTConfig.__post_init__`（SFT、DPO、GRPO 的配置都经过这里）对同样的变量用同样的规则检查，所以错误的值在加载模型之前就被拒绝，报错里写出变量和接受的值。cpu_training 下 `DslGradStore::fork_init_streaming` 也读一次 T92（在多 GPU 的返回之前），不从这份配置启动的进程也在第一步之前失败。行为变化：以前被当作“开”的 `true`、`on`、`2` 等值，以及被部分读取的余量，现在都会报错，而不是悄悄换成另一个设置；八进制样子的种子 `010` 现在是十进制 10。检查：`fork/patches/tests/native/test_switch_values.py` 编译这个头文件，对 36 个值逐个比较原生与 Python 的结果和报错文本。

## cpu_training 的非块权重与梯度（ledger T92）

路线图 train-native #12。全参 `cpu_training`（不是 LoRA，`resident_nonblock` 关闭）中，embedding 与 lm_head 共用一块设备暂存缓冲（`embedding_lm_head_work_shared`），上游的 `gather_non_block` 在 `cpu_training` 下一律不按版本跳过。于是每个 micro-step 依次转换 embedding、final norm（前向前）、lm_head（前向的融合 loss）、final norm 和 lm_head（反向前的组，`lmhead_chunks` > 1 时由反向的融合 loss 取），第二次 lm_head 把同一个锁页 master 再转换进已经装着它的缓冲；tied head（T10）的 lm_head 就是 embedding 的 master，两次都在重复。反向结束时 `offload_non_block_grads` 在主 stream 上把每个非块梯度 D2H 到主机，而设备上的副本跨 micro-step 累加，只有最后一次拷贝到达 CPU 优化器；tied head 的两个名字还把同一块缓冲拷两次。

`SUROGATE_FORK_CPU_NONBLOCK_REUSE`（每个进程读一次）：不设或 `1` 两部分都开（默认）；`0` 恢复上游；`gather`、`grads` 只开一部分；其他值抛出 `std::invalid_argument` 并写出变量名。

- 转换部分（`dsl_weight_manager.{h,cpp}`）：`fork/native/include/surogate_fork/nonblock_reuse.h` 的 `StagingContents` 按设备缓冲记下写入它的 master（指针、dtype、元素数）、管理器版本和那次转换的事件。缓冲仍装着同一个 master、版本也相同时，`gather_non_block` 跳过转换，只让 stream 等那个事件。版本递增（每个优化器步的 `invalidate()`）、对该 master 的 `get_master`/`synchronize_master`、`iterate_tensors`（加载）、`reset_gathers`，以及 arena 的释放、恢复与重绑都会忘掉记录。正在捕获的 stream、分片的 master 和 `resident_nonblock`（LoRA）走上游路径。上游自己在非 `cpu_training` 的 offload 下按版本跳过，依赖的是同一个前提：计算只读工作缓冲。结果：不 tied 时 embedding 与 lm_head 每个 micro-step 各转换一次，final norm 每步一次；tied 时共用缓冲每个优化器步只转换一次。
- 梯度部分（`dsl_grad_store.{h,cpp}`，只在单 GPU 上）：最后一个 micro-step 之前不排队任何非块拷贝，但照样对每块主机缓冲调用 T13 的 `before_copy()`，所以 `zero_rest()` 不会去 memset 最后一次拷贝会整块覆盖的缓冲；最后一个 micro-step 照上游拷贝，同一次调用中重复的（目标、源、字节数）只拷一次；一步没有走到最后一个 micro-step 就进入优化器时，`wait_all_offloads` 在同步之前补上这些拷贝。

数值：两部分都逐位相同。转换部分跳过的是把同一份 master 再转换进已经装着它的缓冲；梯度部分让 CPU 优化器读到的主机梯度仍是最后一次反向之后的设备副本，字节相同。`fork/patches/tests/native/test_cpu_nonblock_reuse.py` 把头文件和 T13 的记录器编译成主机程序，在 GA 1/2/4、tied 与不 tied、`lmhead_chunks` 1/4、T13 的 memset 开与关下重放 micro-step、评估、优化器步、checkpoint 加载、`init_weights`、一次捕获和提前结束的一步。每次读取都检查缓冲装的是所读 master 的当前写入代（这个检查不依赖版本逻辑）；优化器读到的主机梯度与上游的序列逐字节比较；T13 清零的字节不比上游多。把版本比较、master 比较、`forget_master`、`forget_all`、延后时的 `before_copy()` 或 `wait_all_offloads` 中的补拷各去掉一处时，这些检查都会失败（变异检查在本机运行过，不在测试中）。`dsl_weight_manager.cpp`、`dsl_grad_store.cpp`、`dsl_model.cpp` 与 `compiled_ops_execute_backward.cpp` 用训练库的编译命令编译通过；GPU 上没有运行过。

估计（未测量，按 PCIe 带宽假设计算）：Qwen3-8B 不 tied（V=151936，C=4096，BF16 工作副本与梯度）每个 micro-step 少一次 1.245 GB 的 lm_head H2D；除最后一个 micro-step 外，每个 micro-step 少 2.49 GB 的梯度 D2H。GA=4 时每步少 4.98 GB H2D 与 7.47 GB D2H，按假设的 50 GB/s 锁页带宽约 0.25 s/步，按 32 GB/s 约 0.39 s/步（路线图按每个 micro-step 117 ms 估计）。FP32 master 时 H2D 部分翻倍。Qwen3-4B（tied，C=2560，0.778 GB）每步的 H2D 从 GA×3 次降到 1 次，D2H 从 GA×2 次降到 1 次。这些拷贝都在主 stream 上，与计算串行，所以省下的时间预计会直接体现在步耗时上，但这一点没有测量。

在 RTX 5090 上测量（C8 与上文“cpu_training 主机端步”相同：`examples/training/cpu-offload.yaml` 改为 `model: Qwen/Qwen3-8B`、`max_steps: 20`；C4T 是同样的配置换成 tied 的 `Qwen/Qwen3-4B`）：

1. 逐位：同一构建上运行 `SUROGATE_FORK_CPU_NONBLOCK_REUSE=0 surogate sft C8` 与 `surogate sft C8`，再对 C4T 各运行一次。每步记录的 loss 与梯度范数应逐位相同（先用 `=0` 连跑两次，确认配置本身可复现）。再给两种设置都加 `eval_steps: 5`、`save_steps: 10`，跑到第 10 步后用 `resume_from_checkpoint: true` 续跑到第 20 步：第 11–20 步的 loss 也应逐位相同。任何一位不同都否定 T92，回退用 `=0`。
2. 字节：`nsys profile -t cuda --cuda-memory-usage=true -o t92_off`（设 `=0`）与 `-o t92_on`，都用 `max_steps: 5`；`nsys stats -r cuda_gpu_mem_size_sum` 中，开启后每步 H2D 应少约 GA×1.245 GB（C8，外加 final norm），D2H 应少约 (GA−1)×2.49 GB；C4T 上 H2D 少 (3·GA−1)×0.778 GB，D2H 少 (2·GA−1)×0.778 GB。字节数没有按此减少，说明有路径没有走到 hook。
3. 时间：C8 每种设置 3 次，取第 5–20 步 `step_seconds` 的中位数。开启后应更短；少于上面字节数按实测 PCIe 带宽折算的时间的一半时，用 nsys 看主 stream 上被省掉的拷贝是否原本就与别的工作重叠。分别用 `gather` 与 `grads` 各跑一次，记下两部分各自的贡献。
4. 显存：开启前后 `log_gpu_util: 1` 记录的空闲显存应相同（两部分都不分配设备内存）。

## recompute: auto（ledger T93）

路线图 train-native #6 的第 2 步。上游的 recompute 只有开和关：`recompute: true`（默认）在反向中重放每个 block 的前向，`recompute: false` 保留激活；路线图按代码计算，重放约占每 token MAC 的 27%（0.6B）到 31%（8B），32 GB 上 4B 不重算也放得下。放不放得下取决于这次运行的其他占用，所以 T93 用测量代替估计。

`recompute: auto` 只在构建 `SurogateTrainerWrapper` 的地方起作用：单机的 `surogate sft`，以及构建同一个包装器的调试工具（`surogate/debug/diff.py`、`surogate/debug/gradients.py`，它们同样会探测）。`SFTConfig` 把它读作 `true`，配置中所有依据 recompute 的决定（QLoRA、LoRA 的 `lmhead_chunks` 自动分块、saved-tensor offload、dispatch-PP）都按 `true` 做；GRPO、DPO 和设了 `distributed:` 的 Ray 多机路径不调用它，那里它就是 `true`，只打印配置里那一行 `read as recompute=true`。训练器在构建之前调用 `surogate/_fork/recompute_auto.py` 的 `plan_recompute`：用这次运行的选项（只把 recompute 改为 false）构建一个一次性的探测训练器，`init_weights()` 随机初始化（不导入权重），用常数 token 和这次运行的优化器跑 `SUROGATE_FORK_RECOMPUTE_AUTO_PROBE_STEPS`（默认 2）个完整训练步，让 arena、保存的激活、延迟建立的缓存、CUDA graph 和优化器状态都分配出来；读取每张卡的 `mem_free`，删除探测训练器；最小值不低于余量时选 false，否则选 true。余量是 `SUROGATE_FORK_RECOMPUTE_AUTO_MARGIN_MIB`，不设时为 max(2 GiB, 卡的 6%)，32 GB 卡上是 2 GiB；这是猜测，留给探测步看不到的增长（更多文档的 batch、评估、checkpoint 暂存、卡上的其他进程）。探测失败（OOM 或随机初始化、常数 batch 不适合的模型抛出的任何异常）一律选 true 并打印异常；dispatch-PP、蒸馏、QLoRA 或预量化权重、`offload_saved_tensors`、`offload_residual`、`sequence_chunks` > 1、`long_context`、`train_vision`，以及 `fp8_weight_cache: auto` 下 fp8-hybrid 的 LoRA 不探测，直接选 true。最后一项的原因：执行器在第一步按当时的空闲显存决定一次是否建立 FP8 权重缓存（副本大小 + max(2 GiB, 卡的 10%)），recompute=false 保存的激活可能让它关掉，而 true 会保留它，探测的空闲数字看不出哪种更快；把 `fp8_weight_cache` 显式设为 `on` 或 `off`（或设 `SUROGATE_ENABLE_FP8_WEIGHT_CACHE`）后两种设置下缓存相同，auto 照常探测。决定打印为一行 `[recompute: auto] recompute=…: …`，带上所用的数字和探测耗时。显式的 `true` 与 `false` 不经过它。

数值：选 true 时就是 `recompute: true` 的运行，只有一个例外：NVFP4 配方且训练步用 CUDA graph 时不逐位相同。T24 给每个 SR 编译单元一个整个进程共用的设备计数器（`fork/native/include/surogate_fork/sr_graph_generation.cuh`），捕获的 graph 每次重放都推进它，没有任何地方重置；探测的 `train_step_graphed` 捕获并启动了自己的 graph，真正的训练器于是从另一个计数开始，SR 噪声与没有探测的运行不同（同分布，不同的样本）。所以 NVFP4 加 graph 时，auto 与显式 true/false 只在 SR 噪声之内相同；eager 运行与 bf16、fp8 不受影响（计数器只在捕获中读写）。选 false 时是带着 `true` 的配置决定的 `recompute: false` 运行（LoRA 保留 LoRA+recompute 的 `lmhead_chunks` 分块），所以应与同一 `lmhead_chunks` 的 `recompute: true` 比较；上游运行时的约定（`runtime_options.h`）是两者梯度相同，这里没有验证。代价：多一次训练器构建和探测步，权重只由真正的训练器导入一次。没有做：路线图中按层决定的重算（M–L 的工作量）和按编译计划估计保存字节数的规划头文件。

在 RTX 5090 上测量（D4：`Qwen/Qwen3-4B` LoRA，`recipe: bf16`，`sequence_len: 2048`，`per_device_train_batch_size: 2`，`gradient_accumulation_steps: 4`，`log_gpu_util: 1`，`max_steps: 100`）：

1. 运行 `recompute: auto`，记下 `[recompute: auto]` 一行（决定、最小空闲、余量、探测耗时）和它用的 `lmhead_chunks`（启动日志中的 `Auto-setting lmhead_chunks=`）。再运行 `recompute: true` 与 `recompute: false`（后者显式设为同一个 `lmhead_chunks`）。
2. 逐位：auto 选了 false 时，它的每步 loss 与显式 false 的那次应逐位相同（同一 `lmhead_chunks`；不同时先检查探测是否改动了随机数状态）。D4 是 bf16，适用；NVFP4 配方（`qwen3-lora-fp4.yaml`）加 graph 时按上面的说明不要求逐位相同，只要求 loss 曲线在 SR 噪声之内；与 `recompute: true` 的比较检验的是上游的约定，结果记下即可。
3. 速度：三种设置第 10–100 步 tok/s 的中位数，各 3 次。路线图的估计是 4B 上 false 比 true 快 1.15–1.3 倍（未测量）；auto 选 false 时应与显式 false 相同，并比 true 快。auto 选了 true 而显式 false 能跑完 100 步时，记下探测读到的空闲与 false 运行中 `log_gpu_util` 的最小空闲，用来校正余量。
4. 安全：auto 选 false 时，100 步内不应 OOM，`log_gpu_util` 记录的最小空闲应大于 0；再用 `Qwen/Qwen3-8B` LoRA 运行一次 auto，按路线图估计应选 true（放不下），探测过程中的 OOM 应被捕获并选 true。
5. 探测本身：`nvidia-smi --query-gpu=memory.used --format=csv -l 1` 记录启动过程，删除探测训练器之后、真正的训练器构建之前，已用显存应回到探测之前的水平；不回落说明析构没有释放全部内存，决定仍然有效，但真正的训练器少了这部分显存。
6. FP8 权重缓存：D4 改 `recipe: fp8-hybrid`，`fp8_weight_cache` 不设（auto）时 auto 一行应写 `not probed: fp8_hybrid LoRA with fp8_weight_cache: auto`；再设 `fp8_weight_cache: on` 跑 auto、true 与 false，比较启动日志的 `[fp8 weight cache] device 0: ...` 一行与 tok/s。auto 选 false 时缓存应与 true 一样打开且 tok/s 不低于 true；`fp8_weight_cache: auto` 下显式 false 若关掉了缓存并比 true 慢，就证实这个排除是对的。

## 原生 co-located GRPO 的 rollout 并发（ledger T94）

路线图 python-rl R6 的前一半。`grpo_native_colocate` 的 rollout lane 数是 `infer.max_num_seqs`，不设时为 `min(16, orch.batch_size)`，KV 容量为 `context × lane 数`，与构建训练器之后卡上还剩多少显存无关。路线图的分析估计是 0.6B 上从 16 个 lane 到 64 个，rollout 阶段从 11.5 s 降到 7.8 s，周期快 13–20%（解析估计，未测量）。

`SUROGATE_FORK_COLOCATE_CONCURRENCY=auto`（运行开始时读取；不设或其他值保持上游）：在 `GRPOTrainer()` 之后、服务构建之前，`surogate/_fork/colocate_concurrency.py` 取训练器报告的最小 `mem_free`，按 `(空闲 − 预留 − FP8 权重缓存) // (context × 每 token KV 字节 + 8 × 词表 + 1 MiB + 图预留)` 算 lane 数（前 128 个 lane 才有图预留，见下），夹在 `[上游的 lane 数, min(orch.batch_size, orch.max_inflight_rollouts, SUROGATE_FORK_COLOCATE_MAX_SEQS)]` 之间（上限默认 256），KV 容量随之为 `context × lane 数`。每 token KV 字节为 2 × 层数 × KV 头数 × head dim × 2（BF16；T119 给 SharedServer 传入 e4m3 时乘 1），只对每层都是 full 或 sliding attention 的配置计算；线性注意力混合模型（Qwen3.5、Qwen3-Next）、MLA 和缺少这些键的配置保持上游的 lane 数。每个 lane 另计 8 × 词表 + 1 MiB（一行 FP32 logits 与概率加采样状态，是估计，不是从引擎读出的）。图预留（只在 `serve` 路径）：SharedServer 把普通 decode 图的预留与 KV 一起计入 `device_reservation_bytes`（`layouts_impl.h` 的 `build_sequence_candidate`）：每个 lane 12 MiB（`residual_policy.h` 的 `ordinary_graph_allowance_per_lane_bytes` 的默认值，Qwen3、Llama 等普通 KV 目标没有声明更大的），只算前 128 个 lane（`decode_batch_capacity`，`kMaximumBatchColumns`），又因为 SharedServer 总是打开 `enable_lora`、每个普通图族都再捕获一次 base 轮而乘 2：每个 lane 24 MiB，128 lane 共 3 GiB。早先的版本没有算它，审查按代码算出 context 1024 时它会占掉 4 GiB 预留中的 3 GiB（计算，未在卡上看到失败）。FP8 权重缓存：配方是 fp8-hybrid、用 LoRA、`fp8_weight_cache` 不是 `off`（或设了 `SUROGATE_ENABLE_FP8_WEIGHT_CACHE`）时，训练器在第一次前向（一个训练阶段里，服务正睡着、已经释放了 KV）按当时的空闲显存决定 FP8 权重缓存：Auto 放得下就整个建立，T35 的分层缓存把空闲显存填到上游的余量为止；两者最多都是每个冻结元素 2 字节（前向图像与 W^T 各 1 字节），而下一次唤醒必须重新映射 KV（`sleep.cu` 的 `map_region` 在显存不足时抛出）。所以 auto 先把 2 × 每层注意力与 MLP 投影的元素数留出来（Qwen3-4B 约 6.77 GiB）；MoE、MLA 或缺少键的配置算不出这个数，保持上游的 lane 数。更好的做法是在服务分配 KV 之前决定缓存，没有做。目前这一项在运行里不会生效：`grpo_native_colocate` 第一句的 `validate_configs` 要求 `recipe: bf16`，fp8-hybrid 或 nvfp4 的学习者在训练器构建之前就被拒绝，所以 lane 数算到这里时 FP8 项总是 0（代码与测试保留，等上游放开这条限制）；同理 T35、T113/T114、T110、T97 的懒分配图像在 co-located GRPO 里都不存在，`train-lora-fp8.env`（`SUROGATE_FORK_FROZEN_BASE_STORAGE`）也不要在 GRPO 运行里导出（T113 对 bf16 配方会拒绝启动）。夹到下界（`fits` 不超过上游的 lane 数）时预留同样不改变结果，原因里仍会写出它。预留是 `SUROGATE_FORK_COLOCATE_RESERVE_MIB`，不设时为 max(4 GiB, 卡的 12%)：服务自己的工作区与启动时的 prefill 图，以及训练器第一次训练阶段才分配的内存（优化器状态、保存的张量），后者在服务拿走 KV 之后才出现；图预留与 FP8 缓存另算，不在其中。这同样是猜测。两条执行路径（`shared_execution` 的选择，在训练器构建之前定下，传给 hook）的 KV 放法不同：`serve`（原生 SharedServer，Qwen3/Qwen3.5 标准 LoRA 目标）自己按 `kv_capacity` 分配 KV，只受上面的界；`training`（常驻训练模型回答 rollout，其他模型都走这条）的 KV 在训练器的 decode 页池里，预算是 `infer.decode_cache_bytes`，为 0 时是当时空闲的四分之一（`MultiGPUPyTrainer::set_decode_cache_budget`），拿不到页的会话以 `DecodeCapacityError` 失败、丢掉这个 rollout，所以这条路径的 lane 数还不超过 `预算 // (context 向上取整到 128 行的页 × 每 token KV 字节)`，同样不低于上游的 lane 数。例：Qwen3-0.6B、context 2048、空闲 24 GiB（假设值）时 `serve` 得 81 个 lane（不算图预留时是 90），`training` 得 27 个（页池 6 GiB）；context 1024 时 `serve` 得 152 个（不算图预留时是 179）。显式的 `infer.max_num_seqs` 永远优先，auto 这时什么也不改并打印原因。决定打印为一行 `[colocate concurrency] <serve|training> path, N lanes, KV … tokens: …`。

数值：lane 数改变哪些 rollout 一起运行以及完成的顺序，采样的 token、奖励和训练 batch 都与 16 个 lane 的运行不同（不是逐位相同；采样分布相同），所以默认关闭。与 T29（睡眠前释放保留的 KV，默认开启）一起使用：保留的前缀 KV 随 lane 数增长，T29 让它不在睡眠时备份。没有做：R6 的后一半（批末停止多余的发放）。FP8 KV（R17）见 [T119](#sharedserver-的-kv-精度ledger-t119)。

在 RTX 5090 上测量（W-0.6B-GRPO：Qwen3-0.6B LoRA colocate，`max_tokens` 1536；`surogate grpo-colocate --train <train.yaml> --infer <infer.yaml> --orch <orch.yaml>`，每种设置 50 步）：

1. 不设开关（16 个 lane）；设 `SUROGATE_FORK_COLOCATE_CONCURRENCY=auto`；再在 `infer.yaml` 中显式设 `max_num_seqs: 32` 与 `64` 各跑一次（显式值优先，日志应写明）。记下 auto 的那一行（lane 数、空闲、预留、FP8 缓存、每 lane 字节、`graphs=` 图预留），以及服务启动日志的 `KV capacity … graphs=<实测>/<预留>`：预留应等于 auto 一行的 `graphs=`（不超过 128 lane 时为 24 MiB × lane 数）。
2. 每步读 `train/cycle_duration_ms` 与 `train/pack_duration_ms` 的中位数、rollout 墙钟、`<output_dir>/shared_weights.jsonl` 中的 `decode_rounds`、`cancelled_rollouts_count`。auto 的周期应短于 16 个 lane，并接近手动扫描中最好的一档；路线图估计周期快 13–20%，比 16 个 lane 慢就否定 T94 在这个负载上的价值。
3. 显存：`log_gpu_util: 1` 的最小空闲与服务启动日志中的 KV 行；50 步内不应 OOM，也不应出现 wake 失败。训练阶段之后服务唤醒时最小空闲低于 1 GiB，说明预留不够，提高 `SUROGATE_FORK_COLOCATE_RESERVE_MIB` 再测，并把结果记进 T94 的 `conflict_history`。T117（`SUROGATE_FORK_KEEP_ATTENTION`，例如同一个 shell 里 source 过 `train-lora-long.env`）在两条执行路径上都会被关掉并打印 `[fork T117] ... is turned off`。所以 wake 失败或 decode 显存不足不会来自 T117：有这一行时它已关掉，没有这一行时它本来就没有打开；wake 失败时提高 `SUROGATE_FORK_COLOCATE_RESERVE_MIB`。只有将来重新允许 T117 时，才需要把它列为原因来查。
4. W-8B-GRPO（Qwen3-8B）再跑一次 auto：lane 数应少于 0.6B 的结果，同样不应 OOM。（早先这里还要求用 fp8-hybrid 的 LoRA 跑 auto；native colocate 只接受 `recipe: bf16`，那样的运行在 `validate_configs` 就以 ValueError 停下，量不到东西，已删去。）
5. 训练路径：一个走 `training` 的稠密模型（例如 Llama-3.2-1B LoRA，或 Qwen3-0.6B 加一个非标准 LoRA 目标；启动日志有 `Shared-model rollouts use the resident training model.`），`orch.batch_size` ≥ 64、`max_tokens` 1536，不设开关与 auto 各 50 步。auto 那一行应写 `training path` 并给出页池能装的 lane 数；`cancelled_rollouts_count` 与 rollout 失败数不应比 16 个 lane 多，`shared_weights.jsonl` 的 `max_decode_batch` 应升到接近 auto 的 lane 数。有新增的失败就否定这个界，退回不设开关。

## 解码注意力用满所有 SM（T95、T96）

路线图 serve R9。两个开关，都默认关闭，每个进程读一次：

- `SUROGATE_SERVE_GQA_FINE_PARTITIONS=1 | long`（T95）：cc 12.x（sm_120、sm_121）的 split-KV small-T 解码 kernel 改用 Hopper 的细分区表（`1`），或细分区表加上 64K 以后的 512 键分区（`long`）。Hopper 照旧用它的细分区表，其他设备不变。结果与默认表不同（另一种合并顺序），所以默认关闭。
- `SUROGATE_SERVE_GQA_DECODE_RING=1`（T96）：BF16 KV 的解码 tile 用两个 K/V 槽，下一个 tile 的 cp.async 在当前 tile 计算时就发出。按构造逐位相同；它让 256 宽的 kernel 每个 SM 少放一个 CTA，所以只在整个网格一次装得下时启用，速度没有测量，默认关闭。

都没有在 GPU 上运行过。下面的数字除了标明“ptxas”“本机”的，都是估计。

### 依据（代码核查）

- `gqa_attention_decode.cuh` 的分区表：默认表 4K 以内 128 键、到 16K 是 512 键、之后 2048 键；Hopper 表 16K 以内 128、到 64K 是 256、之后 2048。设备端只在 `__CUDA_ARCH__ == 900` 时用 Hopper 表，主机端只在 cc 9.0 时用。sm_120 因此在 16K 以后一直是 2048 键的分区。
- BF16 cache 的 tile 是同步 staging：`kPrefetch = QResident && kFp8Cache`，只有 e4m3 cache 提前一个 tile 装入寄存器；BF16 的 cp.async 发出后立刻 `cp_wait<0>`。
- 每个分区是一个 CTA，从分区的第一个键开始 staging（`split_start = gqa_key_partition_begin(...)`，不是窗口的起点）。所以窗口层（Gemma 的窗口层走同一条 small-T 路径，`text_context_impl.h` 把 `sliding_window` 写进 envelope）在长上下文时，一个 KV 头只有一两个 2048 键的分区，每个 CTA staging 最多 64 个 tile，其中一半以上被窗口遮掉。路线图的 R9 只写了全局层；窗口层是这次核查新发现的，也是同一个开关的作用对象。
- BF16/e4m3 的分区数不随批大小改变（BF16 不做 I8 那种按批收紧的 clamp），所以每一行的分区只由它自己的位置决定。

### 做法

T95：分区表改成带表号的函数 `gqa_key_partition_in(key, table)` 与 `gqa_key_partition_begin_in(partition, table)`（表 0、1 是上游原文，表 2 在两个函数里各多一行）。主机端 `detail::gqa_host_partition_table()` 按设备缓存一次 `device_table(major, minor, fine_switch())`（`surogate_fork/gqa_decode_partitions.h`）。partial kernel 与 reducer 多一个参数 `partition_table`，只用 `_in` 形式；启动器把 `gqa_partition_table()` 传给五处启动（QSA、resident、环、dense、reducer），split 容量也用同一张表（`gqa_small_t_partition_capacity`）。表号是 kernel 参数，所以主机与设备在任何架构上一致；上游的单参数形式在主机上读同一张表，在设备上保持 Hopper 的常量（已经没有设备代码调用它们）。开关打开时 stderr 每个设备打印一行 `gqa decode partitions (ledger T95): device <n> cc <x.y> uses the <fine|long> table`。

T96：partial kernel 多一个模板参数 `Ring`（最后一个，默认 false）。槽 1 接在原布局之后；`ring_stage(kb, slot)` 发出普通循环对 tile kb 的同样加载（本次调用自己的 token 从输入读，其余从 cache 读，分区之外写零）并 commit；tile 0 在循环前发出，tile kb + 1 在第 kb 轮开头发出（那时第 kb − 1 轮读这个槽之后的 barrier 已经过了），再 `cp_wait<1>`，最后一个 tile `cp_wait<0>`。同步 staging 的循环由 `staged = true` 跳过，它的 commit 与 wait 由 `if constexpr (!Ring)` 跳过。启动器只在这些条件都成立时用环：BF16 cache，dense 启动（没有 QSA 选择、没有打包的 prompt lane），1–2 列，head 不超过 256，两个槽都在 99 KB 之内，并且 `cooperative_capacity_per_device` 说设备能同时放下整个网格。开关打开时 stderr 打印一行 `gqa decode ring (ledger T96): on`。

### 分区数与 split 缓冲

本机 host check（`fork/native/tests/host/gqa_decode_partitions_check.cu capacity`）打印的 split 容量（envelope 的最大可见键数下）：

| 最大可见键 | 默认表 | fine | long |
|---|---|---|---|
| 4K | 32 | 32 | 32 |
| 8K | 40 | 64 | 64 |
| 16K | 56 | 128 | 128 |
| 32K | 64 | 192 | 192 |
| 64K | 80 | 320 | 320 |
| 128K | 112 | 352 | 448 |

split 缓冲 = 分区数 × 批 × 列数 × query 头 × (head dim + 2) × 4 字节，计划时按最大可见键数一次分配，各层共用。计算（不是测量），1 列，默认 / fine / long：

| 形状 | 每分区每列 | 32K、B=1 | 32K、B=32 | 128K、B=1 | 128K、B=32 | 1M、B=32 |
|---|---|---|---|---|---|---|
| Gemma 4 12B 全局（512/16q1） | 32,896 B | 2.0 / 6.0 / 6.0 MiB | 64 / 193 / 193 MiB | 3.5 / 11.0 / 14.1 MiB | 112 / 353 / 450 MiB | 562 / 803 / 2249 MiB |
| Gemma 4 31B 全局（512/32q4） | 65,792 B | 4.0 / 12.0 / 12.0 MiB | 129 / 386 / 386 MiB | 7.0 / 22.1 / 28.1 MiB | 225 / 707 / 900 MiB | 1124 / 1606 / 4498 MiB |
| Qwen3-8B（128/32q8） | 16,640 B | 1.0 / 3.0 / 3.0 MiB | 33 / 98 / 98 MiB | 1.8 / 5.6 / 7.1 MiB | 57 / 179 / 228 MiB | 284 / 406 / 1138 MiB |

窗口层的容量还受 `div_up(窗口 + 列数 − 1 + 127, 128)` 限制（1024 键的窗口是 9），不是计划的最大值。路线图的成功标准是“最大批下增长不超过卡的 2%”：32K 与 128K 时上表都在这以内（Gemma 4 31B 128K、B=32 的 long 是 900 MiB，2.7%，超过）；1M 上下文的 long 表不满足。prompt 的后备路径（`prompt_query_capacity`，32 MiB 上限）一次能放的 query 按分区数成比例减少，这条路径只在 prompt kernel 不接手的窄 prompt 段上用到。

### 每个形状的模型（估计，不是测量）

估计的算法：每个分区一个 CTA，时间 = tile 数 × 每 tile 时间（路线图 R9 的修正值：128 宽约 1.6 µs，512 宽 resident 约 2.9 µs；256 宽取 2.2 µs、64 宽 1.3 µs，是插值），CTA 按“最宽的先发”排进 SM × 每 SM 的 CTA 数个槽（512 宽 resident 80 KB，每 SM 1 个；256 宽 resident 41 KB，每 SM 2 个），一层的时间取这个排程与 DRAM 下限（KV 字节 ÷ 1.79 TB/s）的较大者，再加一次部分和写回（部分和 ÷ 1.79 TB/s）。reducer 的读回：部分和不超过 L2（96 MB）的一半时按从 L2 读回、不计；超过时（K/V 同时在流过 L2，部分和留不住）再按 DRAM 计一次（部分和 ÷ 1.79 TB/s）。本节表中按 DRAM 读回计的格：Gqa512_16q1 B=8 的 32K 与 128K 的 fine/long、Gqa512_64q1 B=1 128K 的 long、Gqa128_32q8 B=8 128K 的 long。饱和总线所需的在途字节约 1.25 MB（Little 定律，路线图）。

B=1 与 B=8、W=1、BF16 KV、全局（不带窗口）层，µs，默认 / fine / long（DRAM 下限）：

| 形状 | B | 8K | 32K | 128K |
|---|---|---|---|---|
| Gqa512_16q1（Gemma 4 12B 全局） | 1 | 47 / 13 / 13（9） | 187 / 41 / 41（37） | 188 / 192 / 158（150） |
| Gqa512_16q1 | 8 | 81 / 84 / 84（75） | 309 / 356 / 356（300） | 1216 / 1303 / 1332（1200） |
| Gqa512_16q2（Gemma 4 26B-A4B 全局） | 1 | 47 / 20 / 20（19） | 187 / 79 / 79（75） | 302 / 306 / 308（300） |
| Gqa512_32q4（Gemma 4 31B 全局） | 1 | 48 / 40 / 40（37） | 188 / 157 / 157（150） | 604 / 613 / 616（600） |
| Gqa512_64q1（GLM-5.3-Flash 吸收形式） | 1 | 49 / 16 / 16（9） | 190 / 61 / 61（37） | 194 / 211 / 217（150） |
| Gqa256_8q1（Gemma 4 E2B 窗口层的形状，不带窗口时） | 1 | 35 / 9 / 9（5） | 141 / 20 / 20（19） | 141 / 142 / 77（75） |
| Gqa256_16q2（Qwen3.6-35B-A3B） | 1 | 36 / 10 / 10（9） | 141 / 39 / 39（37） | 151 / 153 / 154（150） |
| Gqa256_24q4（Qwen3.8-27B） | 1 | 36 / 20 / 20（19） | 142 / 78 / 78（75） | 301 / 305 / 306（300） |
| Gqa256_16q8（不带窗口时） | 1 | 38 / 38 / 38（37） | 151 / 152 / 152（150） | 601 / 603 / 604（600） |
| Gqa128_32q8（Qwen3-8B，T16） | 1 | 26 / 19 / 19（19） | 103 / 77 / 77（75） | 301 / 303 / 304（300） |
| Gqa128_32q8 | 8 | 153 / 155 / 155（150） | 605 / 614 / 614（600） | 2408 / 2426 / 2466（2399） |

例：Gemma 4 12B 全局层 32K、B=1。默认表 64 个 CTA；最后 8 个各 2048 键 = 64 个 64 KB 的 tile，64 × 2.9 ≈ 186 µs，这时只有 8 × 64 KB ≈ 0.5 MB 在途，远低于 1.25 MB。fine 表 192 个 CTA（128 个 128 键、64 个 256 键），170 个槽，最长 8 个 tile ≈ 23 µs，在途约 170 × 64 KB ≈ 11 MB，受总线限制：64 MB ÷ 1.79 TB/s ≈ 37.5 µs，加上 6 MB 部分和约 41 µs。128K 时 fine 表又是 2048 键（32 个 CTA 各 64 个 tile ≈ 186 µs），long 表的 448 个分区让最长的 CTA 只有 16 个 tile，回到下限附近。

窗口层（1024 键窗口，对窗口前 2048 个位置取平均），µs，默认 / fine / long：

| 形状 | 8K | 32K | ~97K | DRAM 下限 |
|---|---|---|---|---|
| Gqa256_16q8（Gemma 4 12B 窗口层） | 35 / 9 / 9 | 123 / 18 / 18 | 124 / 124 / 35 | 4.7 |
| Gqa256_8q4（Gemma 3 4B） | 35 / 9 / 9 | 123 / 18 / 18 | 124 / 124 / 35 | 2.3 |
| Gqa256_32q16（Gemma 4 31B 窗口层） | 35 / 9 / 9 | 123 / 18 / 18 | 124 / 124 / 35 | 9.4 |
| Gqa128_32q16（Gemma 3 27B） | 26 / 6 / 6 | 90 / 13 / 13 | 90 / 90 / 26 | 4.7 |
| Gqa256_8q1（Gemma 4 E2B，512 键窗口） | 35 / 9 / 9 | 101 / 18 / 18 | 103 / 103 / 35 | 0.3 |

实际窗口以模型配置为准（这里取 1024 与 512 是假设）。窗口层的 CTA 是按分区的大小 staging 被遮掉的键，fine 表把每个 CTA 限制在 256 键以内；剩下的差距（18 µs 对 5 µs 的下限）是每个 CTA 8 个 tile 的串行时间，这是 T96 想缩短的部分。

不帮忙的地方（总线已满，更多的 CTA 没有用）：

- B ≥ 8 时，8 个 KV 头以上的形状和 512 宽的全局层：默认表已经超过一个 wave、受 DRAM 限制（例：Gqa512_16q1 B=8 32K 是 309 µs 对 300 µs 下限）。fine 表在这里只多出部分和的写回与读回：估计慢 1–15%（Gqa512_16q1 B=8 32K 的 fine 表部分和 50 MB，超过 L2 的一半，读回也走 DRAM：309 → 356 µs；Gqa128_32q8 B=8 只有 1–2%）。Gqa512_64q1（GLM 吸收形式）的 64 个 query 头每分区每行写 128 KB：B=8 32K 默认表的部分和已有 67 MB，fine 表 202 MB，写回加读回估计 375 → 526 µs，慢约 40%。
- 8K 以内的 Qwen3 一类（8 个 KV 头）：默认表已经在下限（Gqa128_32q8 B=1 8K：26 → 19 µs 是估计里的最好情形，下限 19 µs）。
- 128K 时 fine（`1`）不帮全局层：64K 以后它也是 2048 键。long 在 Gqa512_64q1 B=1 128K 也不帮：448 个分区的部分和 59 MB 要从 DRAM 读回（估计 217 µs，默认表 194 µs）。

所以 fine 与 long 适合一个到几个用户的长上下文（Gemma 一类：全局层 KV 头少、窗口层多），多用户的高批量服务应保持关闭。表是进程级的（批不变性要求它不随批变化），不能按批自动切换。

端到端的粗算（估计）：路线图按 Gemma 4 12B 的 8 个全局层算出 1.25–1.5 倍 tok/s（全局层每层省约 145 µs，每个 token 约 1.2 ms）；再加上 40 个窗口层每层约 105 µs（上表 32K），每个 token 还能再省约 4 ms。这个数字比 NVFP4 权重时一个 token 的权重读取（约 7 GB ÷ 1.79 TB/s ≈ 4 ms）还大，说明窗口层的估计很可能偏高（每 tile 时间在只有十几个 CTA 时未必是 2.2 µs），要在卡上测。层数与窗口是按 Gemma 3 的 5:1 配置推的，没有核对 Gemma 4 的配置文件。

### T96：环的占用与估计

ptxas sm_120a（nvcc 13.5，本机）：

| kernel（W=1） | 普通：寄存器 / 栈 / 共享内存 | 环：寄存器 / 栈 / 共享内存 | 每 SM 的 CTA（普通 → 环） |
|---|---|---|---|
| 256 宽 resident（Gqa256_8q1，2 warp） | 248 / 0 / 41,216 B | 255 / 0 / 73,984 B | 2 → 1（共享内存） |
| 128 宽（Gqa128_16q8，2 warp） | 254 / 0 / 19,712 B | 255 / 0 / 36,096 B | 4 → 2（寄存器 64K ÷ 16K，共享内存 100 KB ÷ 37 KB） |
| 512 宽 resident | — | 放不下（82 KB + 64 KB） | — |

环的 SASS（Gqa256_8q1 W=1）：两个 `LDGDEPBAR`、`DEPBAR.LE SB0, 0x1` 与 `0x0`、96 条 HMMA（与普通 kernel 相同）、没有 local memory。3–4 列的 append 环溢出 8 字节（溢出在 SASS 里的位置当时没有记下，这些实例现在也不再构建），所以环只给 1–2 列。1–2 列的环也不是都不溢出：Gqa256_24q2 的 2 列 append 环（MultiBatch、resident）是 255 个寄存器、8 字节栈（不带环的同一 kernel 是 248 个、没有栈），SASS 里一条 STL 和两条 LDL，都在 key 循环（0x6170–0xa4f0）之外，循环里没有 local memory；sm_120a 构建的 `cuobjdump --dump-resource-usage` 与 `-sass`，没有在卡上测过它的代价。其余 decode 单元的 resident 环与不带环的对应 kernel 一样没有栈。这只是观察，不是规则：2 列环的溢出在 key 循环之外，3–4 列环的溢出在哪里不知道，所以不能用“key 循环里不溢出”来解释 2 列的上限；上限照旧是 2 列。

启用条件是“整个网格同时驻留”：256 宽每 SM 1 个、170 个 CTA 以内；128 宽每 SM 2 个、340 个以内（估计，卡上以 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` 为准）。本机 host check 的 `ring` 用例按 bench 的精确 envelope（split 数 = 该上下文的容量）打印每种几何启用环的列（`ring grids` 行），B=1：

| bench 几何 | 默认表 | fine 表 |
|---|---|---|
| d256-h16-kv2（Gqa256_16q2） | 2K–64K（2 × 16 = 32 到 2 × 80 = 160 个 CTA；128K 是 224） | 2K–8K（16K 是 256） |
| d256-h24-kv4（Gqa256_24q4） | 2K–8K（4 × 40 = 160；16K 是 224） | 2K–4K |
| d128-h32-kv8（Gqa128_32q8，要 T16） | 2K–8K（8 × 40 = 320；16K 是 448） | 2K–4K |
| d128-h16-kv8（Gqa128_16q8，Qwen3-0.6B） | 2K–8K | 2K–4K |

B=8 的网格在这四种几何上从 2K 起就超过一个 wave，都走原来的 kernel。所以 Gqa256_16q2 的 32K B=1 是环（默认表 128 个 CTA），fine 表 32K 的 384 个不启用（这时总线已满，见上表）。Gemma 4 12B 窗口层 32K 的 fine 表约 40 个 CTA，启用。

估计：同步 staging 的一个 tile 是“加载 L + 计算 C”，环让它接近 max(L, C)。路线图的每 tile 时间（128 宽 1.5–1.7 µs）里 L 与 C 各占多少没有测量；若 C 占三分之一，tile 时间降约三分之一，一层降 10–30%（只在 CTA 少、总线没满时）。这是估计，判据在卡上。

### 批不变与逐位

- 批不变（按构造）：分区锚定在绝对键位置，每一行的分区数只由它自己的位置决定，与批、列数、split 容量无关；表在进程内不变。本机 host check 的 `merge` 用例用 kernel 的分区与 reducer 的合并顺序建模，同一行在 B=1（精确的容量）和 B=8（envelope 到两倍长的容量）里逐位相同，三张表都是。
- 与默认表：4096 键以内三张表的分区相同，逐位相同；之后分区不同，合并顺序不同，结果在 fp32 舍入内不同。本机 `merge` 用例（head dim 64，单位方差的 Q/K/V，fp64 对照）：各表对 fp64 的最大误差 2e-5 到 7e-4，彼此差在第 5 位有效数字；9000 键时 64 个 BF16 输出中有 1 个与默认表不同。卡上 greedy 的 token 可能因此改变，所以 T95 归为“结果不同”。
- T96：同样的字节进同样的位置，同样的运算，逐位相同；只有下一个 tile 的加载何时发出变了。本机能查的是调度：host check 的 `ring` 用例按 `ring_slot` 与 `ring_outstanding`（`surogate_fork/gqa_decode_partitions.h`，kernel 的 `ring_slot_k` 用同一个规则）重放 0–66 个 tile，每一轮读的必须是本轮的 tile、已经落地、在它被写入的槽里，写入不能盖掉还没读的槽；pytest 把 kernel 的写法钉在这两个规则上。卡上的逐位只由 T96-ctest（上游的精度与批不变测试在环打开时）与 ALL-ring-06b（greedy 逐字相同）检查。

### 与已有开关的组合

- T95 与 T96 互不依赖：T95 决定每个 CTA 的键，T96 决定 CTA 内何时加载。两个都开时，fine 表的 CTA 更多，环启用的范围更小（见上）。
- T16（`SUROGATE_SERVE_GQA_FORK_SHAPES=1`）：fork 注册的 128 宽形状走同一个 kernel，两个开关对它们同样起作用；关闭时这些形状走 generic kernel，两个开关都不起作用。所以 `d128-h32-kv8` 的 bench 条目（`T95-bench-d128-h32-kv8-*`、`T96-bench-d128-h32-kv8`）两侧都设 `SUROGATE_SERVE_GQA_FORK_SHAPES=1`，下面的命令也一样。
- `SUROGATE_SERVE_GQA_RESIDENT_Q=0`（上游）：256 宽改走 dense kernel（35 KB，环 67 KB），环仍可用。
- e4m3 KV（`--kv-cache-dtype fp8`）：T95 起作用（同一张表）；T96 不起作用（e4m3 的 resident kernel 已经提前一个 tile）。int8 KV：两个都不起作用（它有自己的分区策略）。
- QSA 稀疏选择：T95 起作用（2048 键以内的分区仍然装得下 512 个块的列表）；T96 不起作用。
- Hopper：T95 不改变它（它一直用 fine 表；`long` 也不给它）；T96 的规则同样适用。
- T89（`SUROGATE_FORK_SERVE_DECODE_PDL=1`）与 T129（`SUROGATE_SERVE_GQA_PROMPT_ORDER=lpt`）：作用于别的 kernel（解码宽度的 BF16 rmsnorm、prompt 注意力），与环互不影响，三个一起仍逐位相同。`fork/card/profiles/serve-bf16kv.env` 把三个一起打开，所以 `ALL-ring-06b` 的生成 tok/s 是 T96 与 T89 一起的效果（T129 只改 prefill，读 TTFT）；单看 T96 的端到端效果用 `T96-ring-06b`（同一负载与参数，只开 T96）；`T96-bench-*` 只计一个解码注意力 kernel 的时间，`T96-ctest` 只跑检查。

### 资源与本机编译

- 编译（nvcc 13.5，sm_120a，本机，一次一个）：`gqa_attention_decode_gqa256_8q1.cu` 4 分 44 秒 → 5 分 14 秒（多了环的实例）；`gqa128_16q8` 2 分 24 秒、`gqa512_16q1` 5 分 57 秒（没有环的实例）、`gqa_attention_decode.cu` 4 秒，都编译通过。prefill 与 wrapper 的翻译单元没有重新编译（它们不调用改过的 kernel 与启动器）。
- `fork/patches/tests/native/test_gqa_decode_partitions.py`：host check 的五个用例（`ring` 含调度重放与 bench 几何的 `ring grids`）、源码 pin（包括每一轮读写哪个槽）、ledger、bench 条目对 T16 形状的设置，以及一个小翻译单元的 SASS（环两个 cp.async 组、HMMA 与 barrier 数相同、无 local memory）。把槽的选择收进 `ring_slot_k` 之后，这个翻译单元四个 kernel 的 SASS 与之前逐条相同（本机 cuobjdump 比较）。

### RTX 5090 上的测量

```bash
make serve-test-build
cmake -S csrc -B csrc/build-serve -DSUROGATE_SERVE_BENCH=ON   # bench 不在 serve-test-build 里
cmake --build csrc/build-serve --target sinfer_causal_softmax_attention_bench
cd csrc/build-serve
# 0. 正确性：上游的 GQA 测试（精度、query 与打包 prompt 的批不变、256K 以上）在三种设置下。
ctest -R '^sinfer_gqa_(attention|long_context)_(fine|long)_partitions_on_test$|^sinfer_gqa_(attention|long_context)_decode_ring_on_test$' --output-on-failure
# 1. kernel：每种设置一次，同一张卡；B=1 与 8，2K–128K。
for t in 0 1 long; do for g in d512-h16-kv2 d256-h16-kv2 d128-h32-kv8; do for k in bf16 fp8; do
  # d128-h32-kv8 是 T16 的形状：不开 T16 时它走 generic kernel，分区表不起作用。--kv-dtype 只接受一个值（或 all）。
  SUROGATE_SERVE_GQA_FORK_SHAPES=1 SUROGATE_SERVE_GQA_FINE_PARTITIONS=$t serve_bench/sinfer_causal_softmax_attention_bench --entry append \
    --geometry $g --kv-dtype $k --tokens 1 --batch 1,8 --context 2048,4096,8192,16384,32768,65536,131072 \
    --execution graph --cache cold --csv-out fine_${t}_${g}_$k.csv
done; done; done
for r in 0 1; do SUROGATE_SERVE_GQA_DECODE_RING=$r serve_bench/sinfer_causal_softmax_attention_bench --entry append \
  --geometry d256-h16-kv2 --kv-dtype bf16 --tokens 1 --batch 1,8 --context 1024,2048,4096,8192,32768,65536,131072 \
  --execution graph --cache cold --csv-out ring_$r.csv; done
# ncu（32K、B=1、d512-h16-kv2）：dram__throughput.avg.pct_of_peak_sustained_elapsed 与 sm__warps_active.avg.pct_of_peak_sustained_active，三种表各一次。
cd -
# 2. 端到端：Gemma 4 12B、1 用户、32K（与 100K 的 long 对 fine），fork/dev card 的 T95-gemma12b-32k 与 T95-gemma12b-100k-long。
fork/dev card run --inputs card-inputs.toml --ids T95-ctest,T96-ctest,T95-bench-d512-h16-kv2-1,T96-bench-d256-h16-kv2,T95-gemma12b-32k,T95-gemma12b-100k-long
```

判定：

- 证实 T95：第 0 步通过；d512-h16-kv2 B=1 32K 至少快 20%（估计 187 → 79 µs），2K 不变；Gemma 4 12B 32K 的 tok/s 至少 1.2 倍（路线图的标准），显存峰值的增加不超过上面的表。
- 否定 T95：32K 不快（每 tile 时间或在途字节的估计错了）；或 B=8 慢了 7% 以上，这时只在一个用户的长上下文服务中打开。
- 证实 T96：0 步通过、ALL-ring-06b 与 T96-ring-06b 的 greedy 逐字相同，d256-h16-kv2 B=1 2K–8K 变快（端到端的份额读 T96-ring-06b 的生成 tok/s）。否定：任何比较不同（缺陷，停用并报告），或变慢（每 SM 少一个 CTA 的代价更大）。

## 训练 NVFP4 GEMM 的按形状 stream-K（ledger T97）

路线图 train-native #15。NVFP4 配方的每个量化矩阵乘（前向、输入梯度、权重梯度）在 SM 12.x 上调用 `matmul_cutlass_fp4_sm120_alpha`：M ≥ 512 时是 256×128×128 tile、每 SM 一个 CTA（`StageCountAutoCarveout` 占满共享内存）、cooperative schedule 与 `void` scheduler（SM120 上是 `PersistentTileSchedulerSm100`，数据并行）。tile 数 = ⌈M/256⌉·⌈N/128⌉，按 170 个 SM 一波：512 个 tile 要 4 波，最后一波只有 2 个 tile，SM 时间只用了 512/680 = 75.3%。核对代码后这一条成立；Qwen3 的各形状见下表。

`SUROGATE_FORK_FP4_SCHED`（进程内读一次）：

- `dp`（默认；不设或其他值相同）：上游的 kernel，逐位相同，不多一次检查以外的任何工作。
- `sk`：M ≥ 512 的每个形状改用 fork 的 stream-K kernel（`fork/native/src/nvfp4_sm120_streamk.cu`）：上游 `alpha_ptr::large` 的同一 tile、mainloop 与 epilogue，只换两个模板参数（mainloop schedule 写成 `KernelTmaWarpSpecializedCooperative`，即上游 `KernelScheduleAuto` 在这个 builder 中解析成的那个；scheduler 换成 `cutlass::gemm::StreamKScheduler`，SM120 上是 `PersistentTileSchedulerSm100StreamK`）。分解写明 `StreamK`：CUTLASS 的默认启发式在最后一波过半时一律退回数据并行（`get_num_sk_tiles`），128 个 tile 的单个不满波就属于这种，指定 `StreamK` 后它把最后一到两波的 tile 的 k-block 分给全部 SM，整波或每个 tile 不超过 8 个 k-block 时仍是数据并行。归约是确定的（`Deterministic`，写明）。
- `auto`：只在 256×128 网格的 SM 忙碌比例不超过 85%、且估计（见下）按 5 个 k-block 的 fixup 计仍快至少 5% 时用 stream-K，否则上游的 kernel。
- `dp128`：每个形状都用上游的 128×128×128 kernel（M < 512 时上游用的那个），只为测量这个 tile；auto 不会选它。

M < 512 在每个设置下都是上游的小 kernel。stream-K 用调用者的工作区（`CuBlasWorkspace`，SM 12.x 上 128 MiB，与同一 stream 上的 cuBLASLt 共用）；CUTLASS 要的工作区大于它或 `can_implement` 拒绝时，这次调用回到上游的 kernel。非默认设置下进程打印一行 `[fork T97] SUROGATE_FORK_FP4_SCHED=…`，每个不同的 (M, N, K) 再打印一行所选的 kernel 与网格（`picks …`）；选了 stream-K 而启动器拒绝时，同一形状再打印一行 `stream-K declined (原因…), runs data-parallel 256x128x128`（工作区不够时写出需要与现有的字节数，例如 `SUROGATE_CUBLAS_WS_MB` 调小时）。所以判断某个形状实际跑了什么，要看这两种行，不能只看 `picks`。

### 结果是否相同

- `dp`：逐位相同（同一个 kernel）。
- `sk`、`auto`：被分割的 tile 由 2 到 4 个单元的 FP32 部分和按固定顺序相加（CUTLASS 的分解：例如 0.6B o wgrad 每个 tile 32 个 k-block、每个单元 12 个，一个 tile 最多跨 4 个单元），与数据并行的结果在 FP32 重结合的误差内不同（输出 BF16）；同一形状在同样的 SM 数上每次运行逐位相同（确定的归约）。没有分割的形状（整波、短 K）与 `dp` 的累加顺序相同，但走的是另一个 kernel，未验证逐位相同。所以默认关闭。
- `dp128`：每个输出元素按同样顺序累加同样的 k-block，预期与 `dp` 逐位相同，未在卡上验证（T97-dp128 与 bench 的 `dp128_bit_identical` 检查它）。

### 每个形状的预测（估计，不是测量）

`fork/native/bench/fp4-streamk/run.sh probe <构建目录> 2048 4096 8192`（不需要 GPU）用 CUTLASS v4.6.1 自己的调度参数给出每个形状的分解与工作区，并检查 `surogate_fork/nvfp4_fp4_sched.h` 的分解模型与它一致（本机：Qwen3 0.6B/1.7B/4B/8B 在 2048、4096、8192、16384 token 下 48×4 个形状全部一致）。时间模型以一个 CTA 的一个 256×128×128 k-block 为单位：数据并行 = 波数 × 每 tile 的 k-block；stream-K = 数据并行的那几波 + 最大的 stream-K 单元 + 分割 tile 的 fixup（256×128 的 FP32 部分和 128 KiB，一个单元写、收尾的单元读，记作 2 到 5 个 k-block）。模型不计 tile 内效率、L2 与 DRAM、每次调用 `initialize()` 清零屏障标志的那个 memset（graph 中多一个节点，约 1–2 µs；0.6B 的 GEMM 只有几十 µs，这一项可达几个百分点）。

4096 token（`qwen3-lora-fp4.yaml` 的 `per_device_train_batch_size: 2` × `sequence_len: 2048`），auto 选 stream-K 的形状（数据并行时间 ÷ stream-K 时间，fixup 2 / 5 个 k-block）：

| 模型 | 形状（pass） | 忙碌比例 | 预测加速 |
|---|---|---|---|
| 0.6B | qkv dgrad、qkv wgrad（128 个 tile，K = 4096） | 0.753 | 1.19 / 1.07 |
| 0.6B | o wgrad（64 个 tile） | 0.376 | 2.13 / 1.78 |
| 0.6B | gate_up dgrad（K = 6144）；gate_up wgrad、down wgrad（192、96 个 tile） | 0.753；0.565 | 1.23 / 1.14；1.64 / 1.52、1.52 / 1.33 |
| 1.7B | qkv 三个 pass、o 三个 pass、gate_up dgrad、down fwd 与 wgrad | 0.753 | 1.19–1.31 / 1.07–1.28 |
| 4B | o dgrad（512 个 tile） | 0.753 | 1.27 / 1.21 |
| 8B | qkv dgrad、o 三个 pass、gate_up dgrad、down fwd（都是 512 个 tile） | 0.753 | 1.29–1.32 / 1.26–1.32 |

其余形状 auto 保持上游：忙碌比例 0.90–0.99（例如 8B gate_up fwd 3072 个 tile、19 波，0.951），或每个 tile 只有 8 个 k-block（K = 1024 的 0.6B qkv fwd、o dgrad、gate_up fwd、down dgrad，CUTLASS 本来就不分割）。按模型合计的 NVFP4 GEMM 时间（auto ÷ dp，fixup 2 个 k-block；括号里是 `sk` 全开、fixup 5 个 k-block）：

| token | 0.6B | 1.7B | 4B | 8B |
|---|---|---|---|---|
| 2048，全参（三个 pass） | 0.686（0.773） | 0.884（0.926） | 0.980（0.986） | 0.890（0.872） |
| 4096，全参 | 0.816（0.867） | 0.868（0.873） | 0.991（0.970） | 0.895（0.869） |
| 4096，LoRA（前向 + 输入梯度） | 0.940（0.974） | 0.858（0.867） | 0.986（0.960） | 0.858（0.842） |
| 8192，全参 | 0.771（0.802） | 0.868（0.854） | 1.000（0.967） | 0.992（0.915） |

结论：4B 在 auto 下几乎不变（4096 token 时只有 o dgrad，GEMM 时间约 −1%，在“最好情况不到约 1%”的边上），收益集中在 8B、1.7B 与小 batch；8192 token 时 8B 的形状都在 0.90 以上，auto 不再选 stream-K，`sk` 的估计 −9% 来自 0.90–0.95 忙碌的形状，其中 fixup 的真实代价决定输赢，只有实测能定。步时间中 NVFP4 GEMM 的份额没有在这里测，所以不给步时间的预测；路线图写的 D8 FP4 −3–10% 是它的估计。

### 资源与本机编译

- 工作区：探针给出的最大值是 43,256,448 字节（4B gate_up wgrad，1520 个 tile，330 个 stream-K tile），在 128 MiB 之内；512 个 tile 的形状是 22,545,792 字节。不另外分配显存。
- 编译（nvcc 13.5.79，`-gencode arch=compute_120a,code=sm_120a -O3`，与 surogate-common 相同的 include 与 CUTLASS 4.6.1，一个任务）：fork 的单元两次 67 s 与 76 s、峰值 RSS 6.1 GB，一个 kernel；上游的 `matmul_cutlass_fp4_sm120.cu`（4 个 kernel，BF16 存储与 alpha 共用同一个实例）两次 76 s 与 82 s、7.1 GB（4 核主机上与其他任务共用，墙钟有波动）。整个构建多一个约同样耗时的单元，可与其他单元并行。
- 大小：fork 单元的 cubin 1.10 MB（`-lineinfo`），其中 kernel 的 SASS 段 0x21c00 = 138 KB；上游 256 tile BF16 kernel 的 SASS 段 0xdb00 = 56 KB，上游整个单元的 cubin 2.05 MB。
- SASS：168 个寄存器（与上游的 256 tile kernel 相同），栈 40 B（上游 8 B），128 条 `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`，14 条本地内存读写，全部在第一条与最后一条 MMA 之外（上游的 256 tile kernel 有 20 条）；归约路径用 `STG`/`LDG.E.STRONG.GPU` 与标志的 `REDG`，同一个 kernel 里也编进了 CUTLASS 的原子归约路径（`ATOMG.E.ADD.F32`），确定模式下不走它。

### 与已有开关的组合

- T24（4/6 量化与 SR 的修正）、T70、T71：只改操作数或优化器，与 GEMM 的调度无关，组合后各自的结论不变。
- T93（`recompute: auto`）：探测训练器同样走这里，`sk`/`auto` 下探测的 GEMM 也会打印 `[fork T97]` 行；探测与真正的训练器用同一个工作区大小，没有新的显存。
- CUDA graph：stream-K 的 `initialize()` 在捕获中记录一个清零屏障标志的 memset 节点，工作区指针在整个运行中不变，重放时每次都先清零。
- LoRA 的 BF16 GEMM、cuBLASLt 与 MoE 的 grouped GEMM 不经过这里。

### RTX 5090 上的测量

1. kernel：`fork/native/bench/fp4-streamk/run.sh bench csrc/build`（训练构建之后；目录卡上的 T97-bench）。先看 dp 的 4096×4096×24576（512 个 tile）对 4096×3840×24576（480 个 tile）：数据并行预测 1.33 倍时间对 1.067 倍工作量；只有约 1.07 倍时说明尾波不是瓶颈，T97 没有意义。再看每个 VERDICT 行：`sk_speedup` 在 512 tile 的形状上应至少 1.10（路线图标准），auto 不选的形状上 `sk` 慢不超过 2%；`stream_k_ok` 必须是 1（两次 stream-K 逐位相同，与 dp 的相对误差 ≤ 1e-2）；`dp128_bit_identical` 记下。
2. 训练：`Qwen/Qwen3-8B` 与 `Qwen/Qwen3-0.6B` 的 `qwen3-lora-fp4.yaml`，50 步，A 不设开关，B 分别为 `auto` 与 `sk`（T97-qwen3-8b-auto 等）。8B 的步时间应至少短 3%；0.6B 不应变慢。loss 与 A 不逐位相同，在 SR 噪声内即可。
3. `dp128`：T97-dp128-qwen3-0_6b 检查 loss 序列是否与上游逐位相同；相同且某些形状更快时，可以另做一个逐位相同、默认可开的选项（没有做）。
4. 否定：512 tile 上 `sk` 快不到 3%，或 8B 步时间不变，就说明 fixup 与 memset 吃掉了尾波的收益，T97 保持关闭。

## 服务端 SM 12.0 的 NVFP4 tile 表（ledger T98）

路线图 serve R4。通用 NVFP4 形状（`is_nvfp4_generic_problem`：没有注册 geometry 的权重，例如 Qwen3.5-9B 的 o、down、融合的 q|k|gate|v 与 qkv|z，Gemma 3/4 的投影）从 2 个 token 起走 W4A4 的 `nvfp4_cublaslt_gemm`（融合的两个输入投影按分段各调用一次：`nvfp4_attn_input_w4a4_launch` 与 `nvfp4_gdn_input_w4a4_launch` 的通用分支，所以 9B 问表的是 q 与 gate 的 4096 行、k 与 v 的 1024 行、qkv 的 8192 行与 z 的 4096 行，不是 10240 或 12288 行的父矩阵），由 `nvfp4_cutlass_tile_for` 选 CUTLASS tile 或 cuBLASLt。核对代码：GB10（12.1）有自己实测的规则，其他卡（5090 是 12.0）是 `rows >= 4096 ? 256 tile : cuBLASLt`，这条规则只在 prompt 轮上测过。

由 CTA 数推出（不是照搬 GB10 的表）：不到 128 个 token 时 `nvfp4_cutlass_gemm` 的每个 tile 都只有一个 token tile，网格只是权重的行 tile 数：128、256、128swap 是 ⌈行/128⌉ 个 CTA，256swap 是 ⌈行/256⌉ 个，128sk 与 256sk 是 ⌈行/128⌉ 个输出 tile、k-block 可能由 CUTLASS 的 stream-K 分给所有 SM（它的默认启发式：最后一波不到一半、每个 tile 多于 8 个 k-block 时）。每 SM 一个 CTA。于是 4096 行的权重在 170 个 SM 上只有 32 个 CTA（19%），而且每个 k-block 都算满 128 或 256 行的 token tile（最多 63 个真 token）：256 tile 每个 k-block 的 MMA 是 128 tile 的两倍。GB10 只有 48 个 SM，同样的 16 到 32 个 CTA 占了三分之一以上，所以它的表（256swap 用于中等权重）在 5090 上不成立。

`SUROGATE_SERVE_NVFP4_SM120_RULE=table`（进程内读一次；默认 `rows`；不设、空值与 `rows` 都是行规则；`table255` 见下面的 [64–255 token](#64255-tokentable255)；其他值被拒绝：`nvfp4_cublaslt_prewarm`（引擎绑定程序状态时、每次捕获之前都调用）或第一次 NVFP4 GEMM 抛出 `std::invalid_argument`，以后每次调用都一样）：SM 12.0 的卡、`SUROGATE_SERVE_NVFP4_CUTLASS` 不设、2–63 个 token 时，`nvfp4_cutlass_tile_for` 用 `surogate_fork/nvfp4_sm120_tile_rule.h` 的答案：

- 实测行（`nvfp4_sm120_tile_rows.inc`，按 (行, K, token 区间)，只在 170 个 SM 的卡上用）优先；现在是空的。
- 否则推导：行数小于 4096 的权重保持 cuBLASLt（行规则本来就给它 cuBLASLt）；4096 行以上，128 行 tile 的网格占满波次的 85% 以上时用 128swap（数据并行，MMA 是 256 tile 的一半），否则 CUTLASS 的启发式会分割时用 128sk，不会分割时用 128swap。
- 1 个 token 与 64 个以上 token（`table255`：256 个以上）保持行规则：1 个 token 是 T46 的 GEMV（开关打开时）或上游的路由，两者都不经过表；prompt 轮维持已测过的规则。

`SUROGATE_SERVE_NVFP4_CUTLASS=<tile>|off|rows` 照旧优先于表。表打开时 `nvfp4_cublaslt_prewarm`（每次捕获之前调用）另外为调用线程建立 stream-K 工作区（64 MiB，`w4fp4_cutlass_gemm.cu` 的 `streamk_workspace`）；没有它，捕获中的第一次 stream-K 启动拿不到工作区，会退回 cuBLASLt。打开后进程打印一行 `[fork T98] SUROGATE_SERVE_NVFP4_SM120_RULE=table: …`（卡、SM 数、是否用实测行）。

数值：换 tile 改变累加顺序，stream-K tile 还分割 K，结果与行规则不同（不是逐位相同），所以默认关闭。

### 推导的结果与估计

`python3 -I fork/tools/nvfp4_sm120_table.py derive <N K ...>` 打印每个形状与 token 数的选择和一个估计（模型，不是测量：每 SM 的 FP4 速率取 813 TFLOP/s ÷ 170（CUTLASS 128 tile 在 4B prompt 形状上的实测最好值）或 1676 TFLOP/s ÷ 170（稠密峰值）；权重按 1.509 TB/s 读（fork 对 5090 解码行的拟合）；每个 kernel 加 1.86 µs 的固定开销；stream-K 加 1 µs fixup）。2–63 个 token 时（与 token 数无关，因为 token tile 只有一个）：

| 形状（行 × K） | 表 | 128 行 tile 的 CTA（忙碌） | 估计 µs：表 / 256 tile（813 速率） | 同上（峰值速率） |
|---|---|---|---|---|
| 4096 × 4096（9B o，注意力的 q、gate 段，GDN 的 z 段） | 128sk | 32（0.188） | 9.9 / 58.0 | 8.1 / 29.1 |
| 4096 × 12288（9B down） | 128sk | 32（0.188） | 20.6 / 170.3 | 20.6 / 83.5 |
| 8192 × 4096（9B GDN 的 qkv 段） | 128sk | 64（0.376） | 14.4 / 58.0 | 14.4 / 29.1 |
| 24576 × 4096（9B gate/up） | 128sk | 192（0.565） | 39.4 / 114.1 | 39.4 / 56.3 |
| 4096 × 3840（Gemma 3 12B q） | 128sk | 32（0.188） | 9.9 / 54.5 | 7.7 / 27.4 |
| 30720 × 3840（Gemma 3 12B gate/up） | 128sk | 240（0.706） | 45.8 / 107.1 | 45.8 / 52.9 |
| 1024 行（9B 注意力的 k、v 段）；2048、3840 行（Gemma 3 12B k/v、o、down） | cuBLASLt（不变） | — | — | — |

估计里 256 tile 在 o 与 down 上慢 4–8 倍，主要是它对 63 个以下 token 仍算 256 行、又只有 32 个 CTA；但 cuBLASLt 没有模型，GB10 上它在这一区间比 256 tile 快约 1.9 倍，所以真正的对手可能是 cuBLASLt 而不是 256 tile，只有 route bench 能定。引擎级的预测是路线图的 +20–40%（GB10 的类比实测 +32%），这里没有更好的数字。

### 一次运行填满表

`sinfer_nvfp4_route_bench bench <形状>`（卡上目录的 T98-route-bench，`SUROGATE_NVFP4_BENCH_T=2,3,4,6,8,12,16,24,32,48,63,64,96,128,160,192,255,256`）在 Qwen3.5-9B、Gemma 3 12B 与 Qwen3-8B 引擎实际调用的 GEMM（4096×4096、4096×12288、8192×4096、1024×4096、24576×4096、4096×3840、2048×3840、3840×4096、30720×3840、3840×15360、6144×4096；注意力与 GDN 按分段）上为每个宽度计时 cuBLASLt 与六个 CUTLASS tile。它只在 T = 8、32、128 对 cuBLASLt 检查结果，其余宽度只计时；所以卡上目录的这一项先跑 fork 的 `sinfer_fork_nvfp4_sm120_widths_test`（`fork/native/tests/test-fork-nvfp4-sm120-widths.cpp`，serve 测试，ctest 同名）：同样的十一个形状、2–128 的每个宽度与 129–255 的 9 个宽度，六个 tile 以两种形式（存储，beta 0；原地残差，C == D、beta 1，残差按输出的量级随机取，即存储形式参考的最大 |W x|，丢掉、加倍或放错 C 的误差约等于输出本身的大小）都与 cuBLASLt 比较（相对误差 ≤ 1e-2，与 route bench 相同的界），表（`table255`；2–63 上与 `table` 相同）在这张卡上选的 tile 标为 `<- table` 并再跑一次逐位比较，有 `WRONG` 时退出码 1，这一项就失败。另外，route bench 的计时循环不在 graph 里，每次直接调用 `nvfp4_cutlass_gemm`：每次都在主机上做 `can_implement`/`initialize`，stream-K tile 还要取工作区并排一个清零屏障标志的 memset。引擎在捕获的解码 graph 里只重放 kernel 与 memset 节点，不付主机那一份。主机这一份比 kernel 短时被异步队列盖住，比 kernel 长时算进了每格的 µs（没有在这里测）；所以只差几微秒的格（尤其 128sk 对 128swap）以引擎 A/B 为准。然后：

```sh
python3 -I fork/tools/nvfp4_sm120_table.py from-bench <运行目录>/stdout.txt \
    --write fork/native/include/surogate_fork/nvfp4_sm120_tile_rows.inc
```

工具对每个 (形状, 宽度) 取最快的路由（推导的 tile 在 3% 之内时保留它），把宽度扩成到下一个测量宽度之前的区间（2–63 与 64–255 分开填：每段第一个从段首开始，最后一个到段尾；没有测量宽度的段不写行；64–255 段只在有两个以上测量宽度、其中至少一个大于 128 时才写行，因为 129 起 128 token 的 tile 数翻倍，只测到 64 或 128 的旧宽度列表的运行会把那里的选择带到 255，工具不写这一段并在 stderr 打印 `from-bench: … 64-255 measured only at […]`，这一段保持推导），合并相邻的相同选择，写出 C++ 行，并打印每个形状在所测宽度上行规则、推导、表与逐格最优的时间和（`SUMMARY … derived_speedup=… table_speedup=…`）。bench 反复计时同一个权重，这些权重都小于 96 MB 的 L2，所以是 L2 热的数字，引擎里会更慢；重新编译 serve 后用引擎 A/B 定论。

### 与已有开关的组合

- T46（`SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED=1`）：只管 1 个 token，表从 2 个 token 起，两者不重叠；一起打开时 1 个 token 走 GEMV、2–63 个 token 走表。
- `SUROGATE_SERVE_NVFP4_CUBLASLT_MIN_TOKENS` 调低时，注册形状在 64 个 token 以下也会进入 `nvfp4_cublaslt_gemm`，表同样作用于它们（推导只按行数与 K）；`SUROGATE_SERVE_NVFP4_CUBLASLT=0` 只关掉注册形状的这条路由，通用形状照旧经过表。
- MTP 验证轮（2–4 个 token）与多用户解码都在表的区间里；prompt 轮（`table`：≥ 64 个 token；`table255`：≥ 256 个 token）与 GB10 不受影响；`table255` 下 64–255 token 的 prompt 块也经过表。

### 64–255 token（table255）

`SUROGATE_SERVE_NVFP4_SM120_RULE=table255`：同一张表的区间从 2–63 扩到 2–255 token，为 64–255 路的多用户解码（例如 Qwen3-8B 的 128 路）。`table` 的 2–63 不变，两个值在 2–63 上的选择相同；256 个 token 以上（prompt 轮、带 prompt 块的混合轮）仍是行规则，所以 prefill 不变。打开后进程打印 `[fork T98] SUROGATE_SERVE_NVFP4_SM120_RULE=table255: 2-255 token NVFP4 GEMMs take the SM 12.0 tile table (…)`。

为什么：64 个 token 以上表不回答时，`nvfp4_cutlass_tile_for` 落到上游的 `rows >= 4096 ? 1 : -1`，4096 行以上的权重用 256 tile（256×128×128，token 是 M）。Qwen3-8B 的形状（hidden 4096）不在注册的 geometry 里，所以每个宽度都走 `nvfp4_cublaslt_gemm`。128 路时 256 tile 在 170 个 SM 上只有 32–192 个 CTA，每个 k-block 算 256 行 token，其中只有 128 行是真的。推导照旧，只是 `ctas()` 现在数 token tile：256 与 256sk 的 token tile 是 256，其他是 128，所以 129 个 token 起 128 行 tile 的个数翻倍（权重的行 tile 数 × ⌈token/128⌉）。表选出的 tile 与行规则相比：≤ 128 token 时 CTA 数相同，每个 k-block 的 MMA 是一半；129–255 时总 MMA 相同，CTA 多一倍。

推导的结果（`python3 -I fork/tools/nvfp4_sm120_table.py derive --wide <N K>`；估计是模型，不是测量，参数同上；µs 是一次 GEMM）：

| 形状（行 × K） | 64–128 token | 129–255 token | 估计 µs，T = 128：表 / 256 tile（813 速率） | 估计 µs，T = 192：表 / 256 tile（813 速率） |
|---|---|---|---|---|
| 6144 × 4096（8B 融合的 q\|k\|v，若整体调用） | 128sk（48 个 tile） | 128swap（96 个，超过半波，数据并行） | 11.6 / 58.0 | 29.9 / 58.0 |
| 4096 × 4096（8B o 与 q 段） | 128sk（32） | 128sk（64） | 9.9 / 58.0 | 14.3 / 58.0 |
| 24576 × 4096（8B gate\|up） | 128sk（192，尾波 22） | 128sk（384，尾波 44） | 39.4 / 114.1 | 66.9 / 114.1 |
| 4096 × 12288（8B down） | 128sk（32，96 个 k-block） | 128sk（64） | 20.6 / 170.3 | 35.3 / 170.3 |
| 8192 × 4096（9B GDN 的 qkv 段） | 128sk（64） | 128swap（128） | — | — |
| 1024 行（k、v 段） | cuBLASLt（不变） | cuBLASLt（不变） | — | — |

收益（估计，待 RTX 5090 实测）：8B 一轮 128 路纯解码的 FP4 线性层读 3.91 GB 权重，按字节约 2.44 ms；行规则的 256 tile 按每 CTA 的计算估计约 7–10 ms（这个基线没有实测锚点：上游 27B 的 128 路一行是在 256 tile 成为默认之前测的，用的是 cuBLASLt）。表的 tile 估计约 3.0–4.2 ms（含 stream-K 的 fixup：每个多出的 unit 写读一个 64 KiB 的 FP32 部分和，一轮约 0.3–1.0 ms）。一轮约从 16–24 ms 降到 13–17 ms，纯解码轮约 1.2–1.4 倍 tok/s；64–127 路按比例相同。持续到达的负载里带 prompt 块的轮（≥ 256 token）不变，所以整体倍数更小。32 路以下与 MoE 不受影响。上游的全局开关 `SUROGATE_SERVE_NVFP4_CUTLASS=128sk` 在 ≤ 128 token 的解码轮上给出同样的 tile，但也改变 ≥ 256 token 的 prompt 轮；table255 不改 prompt 轮。

数值：与行规则不同（另一个 tile、另一个累加顺序，stream-K 分割 K），与 `table` 同属一类改变，所以默认关闭。≤ 128 token 时 stream-K 的分解只取决于权重的行数（输出 tile 数不随 token 数变），129–255 时换一个分解，6144 与 8192 行换成 128swap：同一个请求在不同宽度的轮里算出的位可以不同。stream-K 的归约本身是否每次相同由 GPU 测试检查（下面）。

显存：stream-K 的部分和最多是 stream-K tile 数 × 64 KiB；启发式最多留不到两波（< 340 个）tile 给 stream-K，即不到 21.25 MiB，在已有的每线程 64 MiB 工作区内（主机检查 `streamk_workspace_bound` 对 4096–65536 行、2–255 token 逐个验证）；工作区在捕获之前预热，和 `table` 一样多约 64 MiB。其他不变。

检查（不需要 GPU）：`fork/patches/tests/native/test_nvfp4_sm120_table.py` 编译 `nvfp4_sm120_tile_rule_check.cpp`（新的 `ctas_token_tiles`、`wide_band`、`streamk_workspace_bound`）与 `nvfp4_sm120_tile_rule_device_check.cpp`：后者把真的 `nvfp4_sm120_tile_rule_device.h` 和一个 CUDA 替身编在一起，每个开关值一个进程：不设、空值与 `rows` 时既不问设备也不回答（`QUERIES 0`，全部 kNoChoice，默认与上游相同），`table` 只答 2–63，`table255` 答 2–255、256 起不答，GB10 不答，其他值两次都被拒绝。工具的 Python 推导在两个区间上与头文件逐项比较。GPU 测试 `sinfer_fork_nvfp4_sm120_widths_test` 现在检查 2–128 的每个宽度（覆盖 128 token tile 的每个余数）与 129–255 的 9 个宽度，形状多了 6144×4096；表选的 tile 跑两次并逐位比较，不同就是 `WRONG (second run differs)`。

RTX 5090 上的检查（卡上目录）：

1. T98w-route-bench（与 T98-route-bench 是同一次 `sinfer_nvfp4_route_bench` 运行，宽度加了 96、128、160、192、255）：先过 widths 检查；然后 `python3 -I fork/tools/nvfp4_sm120_table.py from-bench <运行目录>/stdout.txt --write fork/native/include/surogate_fork/nvfp4_sm120_tile_rows.inc` 写出两个区间的实测行（64–255 的行只由 `table255` 读），记下 `SUMMARY_64_255`。`cutlass_128sk` 一格就是全局 128sk 开关的时间。否定：64–255 上 256 tile 在多数格上最快（`best_256_wide` 多于 `best_128_wide`）。
2. 重新编译 serve，跑 T98w-u64、T98w-u96、T98w-u128（Qwen3-8B NVFP4，128 条 lane，A 不设开关，B 为 `table255`）：生成 tok/s 至少 1.1 倍；TTFT 不变差。否定：不快，或 TTFT 变差。
3. T98w-u128-vs-128sk（A 为全局 `SUROGATE_SERVE_NVFP4_CUTLASS=128sk`）：生成 tok/s 相差不到 3%；比它慢 5% 以上就否定表在 64–255 上的选择。
4. T98w-det-u128（A 与 B 都是 `table255`，class identical）：128 路的 greedy 输出两次运行逐位相同。不同时先看分歧处两次的轮宽是否相同（129–255 token 换分解）；轮宽相同仍不同，就是 stream-K 的归约不确定。

### RTX 5090 上的测量

1. T98-route-bench（先过 widths 检查：2–63 每个宽度上没有 `WRONG`），然后用上面的命令写出实测行，记下 SUMMARY（行规则对表的时间和）。否定：256 tile 在多数格上最快，或 cuBLASLt 在所有 4096 行以上的格上都最快（推导不成立，表只应放实测行）。
2. 重新编译 serve，跑 T98-u1 到 T98-u16（Qwen3.5-9B NVFP4，A 不设开关，B 为 `table`）：4–16 用户生成 tok/s 至少 1.2 倍（路线图标准），1 用户与 A 相同（不经过表），512 token prompt 的 TTFT 不变；显存峰值多约 64 MiB（每个捕获线程一份 stream-K 工作区）。
3. nsys：一轮内 CUTLASS kernel 的个数与 memset 节点（stream-K 每次调用清零屏障标志）；memset 节点使小形状变慢时，把那些形状的实测行改成 128swap 或 cuBLASLt。

## 同样 B × GA 时更大的 micro-batch（ledger T100、T101）

路线图 train-native #2，从 `cpu_training` 全参推广到所有原生 SFT 运行。很多配置用 `per_device_train_batch_size` B 加 `gradient_accumulation_steps` GA（上游的 LoRA 示例是 2 × 4），卡上留着大片空闲显存。B × GA 不变时，更大的 micro-batch 配更少的累加，用更少、更大的前向与反向跑同样的 token。

### 依据与核查（按当前代码）

- `cpu_training`：micro-step 1 起每层的主机 BF16 加法仍在 `dsl_grad_store.cpp` 的 `cudaLaunchHostFunc(copy_stream, &DslGradStore::accumulate_staged_layer, ...)`（`mMicroStep == 0` 才不走它）；权重流与梯度 D2H 每个 micro-step 重复一次。路线图按代码算出 F8 在 GA=4 时 H2D 每步 111 GB、D2H 55.6 GB，GA=1 时约 26 GB 与 13.9 GB，步时间约快 1.6–1.9 倍（估计，未测量）。T13–T15、T39、T92 只减轻这部分，不去掉它。这里瓶颈是 PCIe 与主机，更大的 micro-batch 减少总线上的字节，不需要更多带宽。
- 显卡上常驻的 LoRA（估计，算式如下，未测量）：D8（Qwen3-8B，B=2、T=2048）每个 micro-step 4096 token；上游基准表的 3.8k tok/s 对应约 1.08 s。冻结权重约 16.4 GB（BF16），前向、重算回放与反向各读一遍，约 49 GB ÷ 1.79 TB/s ≈ 27 ms，即 2.5%，而且大多与计算重叠；k=4 时最多省下其中的四分之三，约 2%。D0.6（Qwen3-0.6B，30.1k tok/s，每 micro-step 约 136 ms）：权重 1.2 GB × 3 ≈ 2 ms（1.5%）；MLP GEMM 4096 × 3072 按 128 × 128 的 tile 是 768 个 tile、170 个 SM 上 4.5 波（向上取整 5 波，90%），16384 行时 3072 个 tile、18.1 波（19 波，95%）；每个 micro-step 约 1100 个 kernel，每个约 3 µs 的固定开销约 3.4 ms（2.5%）。合计估计 0.6B 约 3–7%，8B 约 2% 以内；cuBLAS 自己选 tile，波数只是量级。所以显卡常驻的运行多半只有几个百分点，门槛（默认 3%）以下规划保留配置；收益主要在 `cpu_training`，以及和 T93 一起决定重算的时候。
- 损失的缩放（`fork/patches/tests/native/test_micro_batch_auto.py` 用源码 pin 检查）：LM head 的 dloss 每个有效 token 为 1（求和语义），优化器把所有 micro-step 的梯度之和乘以 1/ValidTokenCount（`global_norm.cu` 的 `token_scale = reduction_scale / valid`；CPU 优化器同样），不按 token 缩放时用 B × T × GA × world。两者在每种切分下都一样，梯度在精确算术下相同，只是求和顺序变了（更大的 GEMM 归约、更少的累加）。

### 做法

`SUROGATE_FORK_MICRO_BATCH=auto`（不设、空、`0` 或 `off` 与上游相同）。`surogate/_fork/micro_batch_auto.py` 的 `plan_micro_batch` 在 T93 的 `plan_recompute` 之前、第一个 `SurogateTrainer` 之前运行：

1. 候选是 GA 的每个因子 k 给出的 (k × B, GA / k)；`lmhead_chunks` 与 `attn_bwd_chunks` 大于 1 时乘以 k，每块的行数不变。
2. 每个候选用 T93 的一次性探测训练器测量：这次运行的选项加上候选的切分，`init_weights`，固定的伪随机 token（低于 1000 的 id），`SUROGATE_FORK_MICRO_BATCH_PROBE_STEPS`（默认 3，至少 2）个完整训练步；第一步（捕获、延迟分配）不计时，其余步里最快的一步是它的步时间，步后各卡最小的 `mem_free` 是它的显存数字。从 k=1（配置的切分）往上测，第一个留不下余量（`SUROGATE_FORK_MICRO_BATCH_MARGIN_MIB`，不设时用 T93 的 max(2 GiB, 卡的 6%)）或显存不足的候选之后不再测更大的。
3. 留得下余量的候选中步时间最短的那个，比配置的切分快至少 `SUROGATE_FORK_MICRO_BATCH_MIN_GAIN`（默认 0.03）时采用，否则保留配置。最多测 `SUROGATE_FORK_MICRO_BATCH_MAX_PROBES`（默认 8）个。探测中的显存不足算作“放不下”；其他任何异常保留配置（T93 的 auto 也在等时，重算选 true，与 T93 失败时相同）。
4. 同时开着 `recompute: auto`（T93）时一起决定：每个切分都测重算开，T93 的 `blockers()` 不拦时再测重算关（只测到重算开时放得下的最大 k），按步时间比较，因为小 micro-batch 不重算可能比大 micro-batch 重算更快。T93 的规划于是不再探测，另打印一行 `[recompute: auto] recompute=…: decided with SUROGATE_FORK_MICRO_BATCH=auto …`。这时重算的选择按时间、而不是 T93 单独时的“放得下就关”，两者可能不同。
5. 不探测、保留配置：GA 为 1、dispatch-PP、蒸馏、`train_vision`、`sequence_chunks` > 1、`long_context`，以及 MoE，除非配置里写了 `router_aux_loss_coef: 0` 并明确写出 `router_z_loss_coef`（见“数值”），`cpu_training` 加 `SUROGATE_FORK_CPU_GRAD_RESIDENT`（非 0；T121 会占去探测要量的空闲显存），`SUROGATE_FORK_KEEP_ATTENTION` 开着、有 LoRA、`sequence_len` 不小于它的行长、recompute 不是 false（T117：探测行没有文档边界，开着 graph 时探测的前向整段捕获、一个槽也不留，打包的运行却留槽，注意力即时运行的探测里又压到与 T100 相同的余量）；显式设了 `SUROGATE_OUTER_CAPTURE_MAX_DOCS`、打包（`sample_packing` 或 `row_packing`，`doc_masking` 开着）且开着 CUDA graph（k 倍的 micro-batch 每个 micro-step 装约 k 倍的文档，探测行没有文档边界、看不到这个上限；真实运行会在第一步报 `outer capture doc cap exceeded`，那不是 OOM，不会重试。不设这个变量时上限自己升到下一个 2 的幂，那块更大的 pad 捕获也是探测没量到的显存）；会让某个评估文件一个块都没有的 k 也不测（见下）。
6. 决定打印为 `[micro-batch] probe …` 各行（切分、ms/step、最小空闲）和一行 `[micro-batch] B=…/GA=… (configured B=…/GA=…): …`。
7. 再试一次：`surogate sft` 遇到显存不足时（`sft.py` 的 `train_with_oom_recovery`）把同一个 config 的 B 减半、GA 加倍，再建一个新的 wrapper。规划过的运行里这两个数是规划写进去的。`SurogateTrainerWrapper.__init__` 的第一条语句 `prepare_attempt` 在建加载器之前把规划写过的值全部放回（采用了更大切分时连切分一起回到配置的 B/GA；还有两个分块数、路由系数、`recompute` 与 T93 的 `auto` 标志），之后这次运行不再规划：第一次重试跑配置的切分，再往后是上游对它的减半。日志里 `sft.py` 先打印它按规划值算出的新 B/GA，接着一行 `[micro-batch] another attempt with the same config (B=…/GA=… asked): back to the configured B=…/GA=…`。规划的运行成功结束时，`sft.py` 的 “Training completed with adjusted batch size” 一行写的是配置值到规划值（例如 2 → 8），那就是这次运行实际用的切分。
8. 代价：每个候选一次训练器构建（权重随机初始化，不导入）加上探测步，决定行写出总耗时。`cpu_training` 的 8B 全参每次构建还要分配与释放主机上的 master 与优化器状态，每个探测步含 CPU 的优化器步；按路线图的步时间（GPU 约 6 s、CPU 步 2.6–4.3 s）估计每个候选约 1 分钟，三个候选约 3 分钟（估计，未测量），`T100-cpu-8b` 的 `wall_s` 记录它。

数据：训练 `DataLoader` 在规划之前按配置的单位（gpus × B 行一块）建好，规划不重建它。`_load_training_microbatch` 改为调用 `load_rows`：规划了更大的 micro-batch 时，k 个块一次读一块，每块之前做配置的循环在每个 micro-step 之前做的 `has_next()`/`advance_epoch()`；步开始的检查改数加载器的块（`total_batch_size // chunk_size`，没有规划时就是 GA）。所以每个优化器步读到的行和顺序、epoch 在哪里结束（步开始时丢掉的尾巴、步中间的 epoch 结束）、checkpoint 里加载器的位置都与配置的切分相同，从 checkpoint 恢复时可以换另一种切分。主机检查 `fork/native/tests/host/micro_batch_loader_check.cpp` 用生产的 `dataloader.cpp` 按两种调用顺序读三个文件、十二个 epoch（文件比一步短、epoch 在步中间结束、尾巴被丢掉都出现），每一行与每步之后的加载器状态都相同；三个反例说明每一处都需要：整个 micro-batch 一次读会在 epoch 末尾读过最后一个文件，步检查数 micro-step 会读进本该丢掉的尾巴，按新单位建的加载器换了行的顺序。评估加载器按规划的单位重建（评估缓冲是规划的形状），所以周期评估（最多 100 批）读到最多 k 倍的行。写主机检查时发现上游的 `DataLoader` 在用完一个文件后只前进一次，不跳过下一个一个块都没有的文件（`load_seq` 这时按空的块列表取下标）；规划因此不让任何一个原本有块的评估文件在新单位下变成没有块。行打包换成规划的 slot 数的打包器。

T101：`cpu_training`、GA > 1、规划没开时，第一个执行的训练步之后，最小 `mem_free` 不低于余量就打印一行警告（空闲显存、B × GA 与这个开关）。警告按模式写重复的是什么：全参时是权重与梯度的传输和主机上的梯度加法；LoRA 的 `cpu_training` 只设 `offload_master`（`sft_config.py`：LoRA 的梯度与优化器留在显卡上），重复的只有基础权重的流式传输。只多一行日志和一次 `get_gpu_info`，结果逐位相同；读不到显存信息时什么也不做；`SUROGATE_FORK_MICRO_BATCH_MARGIN_MIB` 不是非负整数（如 `abc`、`4GiB`、`-1`）时只打印一行说明这个值不能用，不再提示（以前在第一步之后抛 ValueError、结束运行；规划器 `auto` 照旧拒绝这样的值）。调用在第一步的 `step_time` 算出之后，第一步报告的时间不含这次 `get_gpu_info`。`SUROGATE_FORK_CPU_GRAD_RESIDENT`（T121，非 0）开着时不打印：T121 留下的空闲本来就在它的余量附近，常驻层不再每个 micro-step 把梯度送去主机，而它建议的规划器在 T121 下不探测。放在第一步之后而不是 `sft_config.py`，因为那时的空闲显存才说明更大的 micro-batch 有没有可能放得下。

### 数值

结果不同类，默认关闭。保留配置时（包括失败）运行就是配置的运行，只有一个例外：NVFP4 加 CUDA graph 时探测推进 T24 的进程级 SR 计数器，与 T93 的探测相同，SR 噪声与没有探测的运行不同。采用了更大的 micro-batch 时：

- 交叉熵的梯度：同样的 token、同样的分母，求和顺序不同，只在舍入内相同；报告的 loss 同样。
- LoRA dropout：掩码按 micro-step 与缓冲位置取种子（`moe_grouped_gemm_gate_up.cpp` 的 `micro_step * 10000u` 等），换切分就换掩码（同分布）。
- MoE 路由损失：aux 与 z-loss 的梯度在每个 micro-step 内按 token 平均（`moe_losses.cu` 的 `inv_tokens`），再与交叉熵一起除以有效 token 数，所以每 token 的权重随 micro-step 数缩小。规划把 z 的系数乘以 k：fp64 模型（同一个测试）表明 z-loss 的梯度因此与配置的切分在精确算术下相同。aux 的梯度不能这样补：它用每个 micro-step 自己的专家占比 f，近乎均匀的路由下 f_e 与 Σ p·f 几乎相等，两者之差主要是每个 micro-step 的抽样噪声。按 `moe_losses.cu` 写的独立 fp64 模型（E=128、top-8、每个配置的 micro-step 4096 token、GA=4、k=4、随机路由 logits）里，规划的 aux 梯度与配置的之差的范数是配置梯度范数的 0.86 倍，k=2 时 0.67（`test_router_aux_gradient_of_another_split` 复现这两个数）。这是另一个正则项，不是舍入误差，所以 aux 系数不为 0 的 MoE 不规划。配置里没写 z 的系数（用模型的默认值）时同样不规划，因为不知道要乘的数。
- FP8 delayed scaling：每个 micro-step 记一次 amax 历史，步数不同历史就不同。
- 行打包：`plan_windows` 在更多的 slot 上分配，窗口布局不同（同样的行、文档仍互相隔离）。
- 周期评估读更多的行，值不同；训练结束的完整评估读同样的文件，尾巴按新单位丢。
- 步数、学习率计划、warmup、checkpoint 的步都不变（只依赖 B × GA）；不开行打包时 `tokens` 记录也不变。开行打包时 `tokens_processed` 是规划的 B × T × 波数（每波 k 倍的行），`Row packing step` 一行里的 “(N padded)” 按规划的 GA 计 micro-step，两者都与配置的切分不同。

### 与已有开关的组合

- T93：见“做法”第 4 条；本开关关着时 T93 不变。
- T13–T15、T39、T92（`cpu_training`）：GA 变小后主机加法与 D2H 的次数变少，这些开关照常作用于剩下的 micro-step；GA=1 时 T14 的加法不再运行。
- T35（FP8 缓存分层，按第一步的空闲显存填满）与 fp8-hybrid 的 `fp8_weight_cache: auto`：更大的 micro-batch 留下的空闲更少，缓存可能更小；探测按真实运行的方式做同样的决定，步时间里已经包含它的影响。
- T50（打包评估）与行打包：都读重建后的评估加载器或打包器，照常工作。
- T24（NVFP4 SR）：见上面的例外。
- 蒸馏（T71）与 dispatch-PP：不探测。
- T107 的 `forward_grad`（`train-lora-bf16.env`）：每个探测训练器在第一次即时反向时分配一块 B·T × C 的缓冲。第一版直到进程结束都不释放，探测的 micro-batch 越来越大，后面的探测和真实运行读到的空闲显存就少了前面各探测的缓冲（8B、4096 行时 micro-batch 8 是 256 MiB），偏向较小的候选；现在训练器销毁时由 worker 线程在退出前释放（`surogate_fork::lmhead::release`，见 T107），探测因 OOM 失败时也一样。T93 的单个探测同理。
- T117：不探测，见“做法”第 5 条。
- FP8 权重缓存与评估：fp8-hybrid、`fp8_weight_cache: off`（或 Auto 没放下、T35 关着）时，GraphExecutor 自己的 graph 捕获（第一次评估的前向捕获，或训练退回执行器内部 graph 时的反向捕获）在上游不看缓存的决定、照样建立全部 FP8 图像（8B 3.1–6.5 GiB），而探测只跑训练步、不评估，探测留的余量盖不住它，第一次评估可能 OOM。所以 T93 与 T100 在第一次探测之前设上 `SUROGATE_FORK_FP8_CACHE_STRICT=1`（T35 一节；用户设过的值不动），捕获分支同样先问 `fp8_weight_cache_enabled()`，关着就像训练的整步捕获一样即时量化；这次运行的评估因此可能慢一点。

### RTX 5090 上的测量

目录表 `fork/card/experiments.toml` 的 `T100-cpu-8b`、`T100-lora-{0.6B,4B,8B}`、`T100-joint-4b`、`T101-cpu-8b`：

1. `T100-cpu-8b`：`examples/training/cpu-offload.yaml` 改 Qwen3-8B，B=2/GA=4，20 步，不设与设 `SUROGATE_FORK_MICRO_BATCH=auto`。记下各 probe 行与决定行。选了更大的 micro-batch 时第 6 步起的步时间应短于默认，路线图估计 1.6–1.9 倍（未测量），并接近 Z4 的显式 B=8/GA=1；慢了或中途 OOM 就否定探测或余量。主机内存峰值用 `sft-hostmem` 负载另测。
2. `T100-lora-*`：`qwen3-lora-bf16.yaml`（B=2/GA=4），50 步。规划不应让 tok/s 变差；按上面的估计，0.6B 可能选更大的 micro-batch（约 3–7%），8B 多半保留配置。选了却更慢就提高门槛。
3. `T100-joint-4b`：两侧都 `recompute: auto`，B 侧再加本开关；B 不应比 A 慢，probe 各行给出“小 batch 不重算对大 batch 重算”的实测排序。
4. 正确性（不同类，只记录）：同一配置设开关跑两次 200 步，两次的决定相同时每步 loss 应逐位相同（探测不改变训练的随机数；NVFP4 加 graph 除外，见“数值”）。显式写成同一 B/GA 的运行不是对照：它的训练加载器按新单位建，读的行顺序不同。再与不设开关的 B=2/GA=4 比较 loss 曲线，差应在 bf16 的运行间噪声内（先跑两次不设开关的运行定噪声）。
5. 恢复：B 侧在第 10 步保存 checkpoint，用不设开关的配置恢复，日志的加载器位置（epoch、file、chunk）应与不规划的运行在同一步相同。
6. `T101-cpu-8b`：默认配置的日志在第一步之后应有一行 `[micro-batch] cpu_training with gradient_accumulation_steps=4`（空闲显存不少于余量时）。

## 打包文档的 varlen 门控 delta rule（ledger T102 与 T103）

路线图 serve R8 与 python-rl R28。Qwen3.5 混合模型打包训练时，上游的 `gated_delta_rule.cpp` 在主机上按文档循环：每个文档、每层前向 6 个 kernel，反向 9 个 kernel 加 1 次拷贝、NK−1 次 axpy 和 1 次反向 cumsum，每个 kernel 约 H 个 CTA；文档布局从主机的 `cu_seqlens` 读，所以这个 op 不能捕获，`row_packing` 因此给打包运行关掉 CUDA graph。

**T102（`SUROGATE_GDN_VARLEN=1`，默认关闭）**：`compile_jit_kernels` 在上游的 `gdr_*` kernel 之后再编译 `gdr_vl_*`。它们由 `surogate/_fork/gdn_varlen_kernels.py` 从上游 kernel 的源码生成：只替换序言（精确的文本替换，必须匹配，上游改了序言时生成器报错；kernel 体的改动照样流入），一个 CTA 从 chunk 表（−1 表示空位）读出自己的（文档，chunk），从 `cu_seqlens` 读 bos 与长度，从每文档的 chunk 偏移读第一个 h 槽；每个 varlen kernel 用对应的逐文档 kernel 自动调优选中的常量、warp 与 stage 编译（从逐文档 manifest 读）。执行计划在 `fork/native/include/surogate_fork/gdn_varlen.h`：前向 8 次启动（2 个元数据 kernel 加 6 个），反向 12 次启动加 3 次 memset、2 次拷贝和 NK 次 axpy，与文档数无关；布局只从设备读，所以计划在 CUDA graph 中对至多 N 个文档的任何布局都能重放。每行的最终状态只由结束这一行的文档写（上游按顺序写，最后一个文档胜出）；上游写到暂存区的 dh0 不再写。元数据 kernel 检查 `cu[0] = 0`、`cu[N] = B·T`（文档多于执行器的文档数时不成立）、不递减、文档不跨行、chunk 数不超过容量，不成立时 `trap`（一个粘滞的启动错误，在重放的 graph 中也让这一步失败），不会悄悄混合文档。序列分块、初始状态和最终状态梯度保持上游的整行路径（与不开开关时一样带警告）。

结果：与上游逐文档路径逐位相同（同样的 kernel 体、tile 与缓冲区偏移）。按 T102 的定义它在 eager 下运行，CUDA graph 仍按上游的规则关掉。代价：h 与 dh 按容量 `NT_cap = min(tokens, ceil(tokens/64) + N − 1)` 个 chunk 槽分配，比这个布局的 Σceil(len/64) 至多多 N − 1 个槽，每槽 H·K·V·2 字节（0.8B：16·128·128·2 = 512 KiB；33 个文档时每个缓冲至多多 16 MiB，T17 的 pad 模式 N = 64 时至多 31.5 MiB；都是 op 内的栈上临时，按代码计算）；dg 的每个 K 块部分和是 [NK, tokens, H] FP32（2 × 8192 × 16 × 4 = 1 MiB），上游是一个文档的长度。开关打开时，这个 op 的栈上界（`cgr_backward_stack_bound`，决定预留的栈大小）按 `SUROGATE_OUTER_CAPTURE_MAX_DOCS` 个文档（默认 64）加上多出的 h/dh 槽和三个元数据缓冲（`gdn_varlen.h` 的 `stack_bytes_over_whole_row`；0.8B、2 × 4096 token、64 个文档：2 × 63 × 512 KiB + 3 × 4 KiB ≈ 63 MiB，按代码计算）。文档更多时（eager 的批次，或 graph 自己把上限调高），每次调用先比较临时缓冲与栈的剩余；放不下，或者文档数 × 头数超过网格的 y 上限 65535、32 位偏移会溢出时，eager 下这次调用改走上游的逐文档循环（逐位相同，日志说一次原因），在 CUDA graph 捕获中则抛出带原因的异常（上游在捕获中会退回整行路径、跨文档混合状态）。这个异常只出现在整步捕获里，捕获之前预热已经把栈收缩到高水位加 `SUROGATE_FULLSTEP_STACK_SHRINK_SAFETY_MB`（默认 512），收缩不看 `SUROGATE_MIN_STACK_MB`（它只定初始大小，调大只会让收缩多减），所以报错建议的是降低 `SUROGATE_OUTER_CAPTURE_MAX_DOCS`、调大 `SUROGATE_FULLSTEP_STACK_SHRINK_SAFETY_MB` 或设 `SUROGATE_DISABLE_STACK_SHRINK=1`；第一版的报错让人调大 `SUROGATE_MIN_STACK_MB`，在默认设置下没有作用。所以默认关闭，等卡上的测量。

**T103（`SUROGATE_GDN_VARLEN_GRAPHS=1` 加 `SUROGATE_GDN_VARLEN=1`，默认关闭）**：`row_packing.cuda_graphs_for_gated_delta_rule` 在两个变量都设、扩展有 `FORK_GDN_VARLEN` 时不再关掉打包运行的 CUDA graph，`train_step_graphed` 按 T17/T18 的 cap-and-pad 捕获整步。单独一个变量是因为整步捕获还改变注意力和卷积的执行几何（pad 到文档上限），逐位相同还没有在卡上看到，所以 T103 记为容差类。GRPO 照旧不开 graph。

与其他开关一起：T17/T18 是 T103 的前提（文档上限与 pad 的 `cu_seqlens` 槽；空槽在 varlen kernel 里立即返回），文档数超过捕获上限时 T17 重新捕获；T93 的探测训练器同样走 varlen；T20 的整步 warmup 不受影响；MoE rollout parity 的路径在前面已经返回，不受影响。

按代码计数（0.8B 例子 `examples/sft/qwen35/qwen35-text-lora-bf16.yaml`：每个 micro-step 2 × 4096 token，路线图估计约 33 个文档，路线图写的 18 个 GDN 层，NK = 2，重算开着）：上游每层每个 micro-step 前向 198 次、重放前向 198 次、反向 33 × 12 + 2 = 398 次启动，共约 800，18 层约 14.4k；varlen 每层 10 + 10 + 19 = 39，约 700。每次启动的 CTA：上游每个 chunk 并行的 kernel 约 4.4 × 16 ≈ 70 个（170 个 SM 的 0.41 个 wave），两个递推 kernel 4 × 16 = 64 个；varlen 的 chunk 并行 kernel 约 145 × 16 ≈ 2300 个有效 CTA，递推 kernel 4 × 33 × 16 = 2112 个（pad 模式 N = 64 时 4096 个，其中空槽立即返回）。估计（不是测量）：每次启动的主机开销按 3.5 µs 算（假设），上游每个 micro-step 约 50 ms 的启动时间，varlen 约 2.5 ms；路线图用 FlashQLA 的 5090 FLA 数字（graph 重放、代理形状）估计每个 micro-step 从约 45–60 ms 到约 34 ms，0.8B 例子 tok/s 提高 7–13%（T102 加 T103）。

本机检查（无 GPU，`fork/patches/tests/native/test_gdn_varlen.py`）：`gdn_varlen_plan.cpp` 打印的计划逐步执行，与上游循环的逐行转写在 Triton 解释器里（BF16 经 FP32 计算并按就近偶数舍入，见 `gdn_varlen_interp.py`）对同样的输入给出逐位相同的 O、最终状态、dq、dk、dv、dg、dβ：1 token 的文档、恰好 64 的倍数、不是倍数的长度、中间的空文档、末尾 pad 的空槽、K = 64 与 128，以及用为第一个布局建的计划重放另外两个布局；第二次运行重复同样的位；两者与 FP64 autograd 参照的相对误差（范数）约 1–1.4%。解释器按顺序运行 CTA，看不到并发写，所以最终状态的写入条件单独检查（只有结束一行的文档写）。用 Triton 3.6 为 sm_120 编译（不需要 GPU，Blackwell 的 `safe_dot`，0.8B 的形状 H = 16、K = V = 128，每个 kernel 取一种配置）：每个 varlen kernel 的 LLVM IR 浮点运算与逐文档 kernel 顺序相同，PTX 的浮点指令多重集相同（fwd_o 重排了无依赖的指令），共享内存与 HMMA 数相同；`cuobjdump` 显示新的溢出：fwd_h 48 B 栈（LDL 9、STL 7），fwd_o 24 B，wy_fwd 64 B，bwd_wy +88 B，bwd_dhu +16 B，bwd_dqkwg 反而少 136 B；原因是原来在参数常量区的基址变成了寄存器。卡上自动调优选的配置可能不同。

在 RTX 5090 上测量（目录表 T102-*、T103-*、ALL-qwen35-packed）：

1. 正确性：`.venv/bin/python -m pytest -q -p no:cacheprovider fork/patches/tests/native/test_gdn_varlen.py`，有 GPU 时多一项 `test_gpu_bits_qwen35_shapes`（Triton JIT、张量核心、两个 1024 token 的行、8 个 pad 槽和一次重放）：应全部通过，没有跳过。
2. T102：0.8B 例子 50 步，不设开关与 `SUROGATE_GDN_VARLEN=1`，各 3 次；每步 loss 与梯度范数应逐位相同，日志有 `[gdn varlen]` 一行。读 tok/s、步时间与显存峰值；路线图的 +7–13% 包括 T103 的 graph，T102 单独（eager）的收益没有估计。
3. T103：再加 `SUROGATE_GDN_VARLEN_GRAPHS=1`，日志应写 `CUDA graphs stay on for this packed run`；loss 在 1e-3 之内（逐位相同时记下，T103 可以改为逐位相同类）。再跑一次 `sample_packing: false`（同样的 token 数）作参照。
4. nsys：`nsys profile -t cuda --stats=true` 跑 20 步，`cuda_gpu_kern_sum` 中 `gdr_` 开头的 kernel 次数与时间、`cuda_api_sum` 的启动时间、GPU 空闲；每个 micro-step 的 gdr 启动应从约 14.4k 降到约 700（路线图的成功线是 1.5k 以下）。`cuobjdump --dump-resource-usage` 读 kernel 缓存（`~/.cache/surogate/kernels/gdn_varlen_*`）中 varlen cubin 的寄存器与栈，与同一目录的逐文档 cubin 比较。
5. 失败要响：`SUROGATE_OUTER_CAPTURE_MAX_DOCS` 设得比一个 micro-step 的文档数小时，上游抛出 `outer capture doc cap exceeded`。捕获中的溢出（T18 的 OverflowInCapture）从训练设置走不到：`train_step_graphed` 按同一次扫描定捕获上限，文档更多时重新捕获（`doc_mask_staging.h` 的 `plan_captured_step`）；varlen 元数据 kernel 对这种输入置状态位 2 并 `trap`，只由主机测试 `fork/patches/tests/native/test_gdn_varlen.py::test_metadata_status` 核对。

## co-located GRPO 阶段之间的空闲（ledger T104、T105）

原生 co-located GRPO 在一个进程里交替做 rollout 与训练。两处空闲与卡的用法无关，只来自交接与发放的方式（python-rl R23 与 R6 的后一半）。两个开关都默认关闭，都没有在 RTX 5090 上测量过。

**T104：阶段交接（`SUROGATE_FORK_GRPO_HANDOFF=memory`，默认 `fs`）。** 上游的编排器每 1 s 查一次 `broadcasts/step_<n>/STABLE`（`Scheduler._apply_policy_update` 里的 `wait_for_path`），packer 每 0.2 s 查一次 `rollouts/step_<n>/rollouts.bin`（`SinglePacker.pack`），然后读文件、解码。等待的期望值是轮询周期的一半：每步约 0.5 + 0.1 = 0.6 s，最坏 1.2 s，这段时间卡上没有工作（估计；路线图按 0.6B 的周期约 20 s 估为 −3%）。开关打开时（`surogate/_fork/grpo_phase_handoff.py`）：

- 训练线程发布策略之后（上游的 `SharedPolicy.broadcast` 返回之后，STABLE 照样写），版本号经进程内的事件交给编排器，它的等待立刻返回；超时与上游相同，STABLE 已经存在时也立刻返回。
- 编排器把 batch 按文件发送器的方式编码，字节交给进程内的邮箱并唤醒 packer；同样的字节由一个后台线程按步的顺序写进 `rollouts.bin`，所以运行目录与上游相同（resume 照旧把它移到 `recovery`）。后台写失败时，下一次 `send` 或 `close` 抛出。
- packer 从邮箱取它要的那一步的字节，用同一个解码器解码：它拿到的就是文件里的字节，打包出的 micro-batch 与文件交接逐位相同、顺序相同。没有这一步时它阻塞等待；每 0.5 s 醒一次看运行是否停止（`stop_event`），停止比 0.2 s 的轮询最多晚 0.5 s 被发现。

结果类别：逐位相同（CPU 测试证明，见下）。默认关闭的原因只是后台写文件与训练步在同一个进程里同时进行，这部分的代价在卡上没有测过。

**T105：批末不再发放多余的组（`SUROGATE_FORK_GRPO_STOP_SURPLUS=1`，默认关闭）。** 上游的 `_fill_inflight_requests` 始终保持 `max_inflight_rollouts` 个 rollout 在跑：一个 rollout 结束就开新的组，即使正在跑的组与已接受的 rollout 已经够这个 batch。co-located（`prefetch_batches` 关闭）在 batch 满时取消所有还在跑的组（`cancel_inflight_rollouts`），它们的 prefill 与 decode 白做了，而且在尾部与原有的 rollout 挤在同一轮 decode 里。路线图的模拟估计它占 0.6B rollout 阶段的 7.7–11.9%、8B 的 3–4%（模拟，未测量）。开关打开时（`surogate/_fork/grpo_stop_surplus.py`）只在 `rollouts_per_example × (在跑的组 + 等延迟打分的组) + 已接受的 rollout < batch_size` 时开新组：一个组丢掉（rollout 抛异常、失败次数用完、打分失败、buffer 不接受）的那一刻，正好空出一个补发的位置；组内失败的 rollout 照上游在组内重排，不算新组。下列情况开关不起作用并打印一行警告：`prefetch_batches` 打开（多余的 rollout 会进下一个 batch）、按 token 计 batch（`token_batch_size`）、`buffer.online_difficulty_filtering` 或 `buffer.flat_group_filtering` 打开、`SUROGATE_GRPO_SAMPLE_EXCLUDE=1`（T75）——这些会整组丢掉，需要提前跑着替补。

结果类别：不同。上游的 batch 是最先完成的组，可能包含超过慢的原有组的多余组（偏向短的完成）；开关打开后 batch 是为它开始的组，被取消的多余组也不再消耗 buffer 的抽样（`sample_without_replacement` 时还消耗样本）。所以 batch、buffer 状态与训练结果都不同。

**组合。** T104 与 T105 作用于周期的不同部分（交接的等待、rollout 的尾部），互不影响。T94（按空闲显存加 lane）加大并发时，上游的多余组也随之变多，T105 正好把它们去掉。T104 与 T7（进程内 micro-batch 交接，默认开启）是两段不同的交接：T7 在 packer 与 loader 之间，T104 在编排器与 packer 之间、以及策略发布处。

**CPU 上的证据（本仓库的 CPU 机器，4 个 vCPU，与其他任务共用；不是显卡的结果）。** `fork/patches/tests/grpo/test_phase_handoff.py` 用真实的 `SharedPolicy`、`SharedInferencePool`、`Scheduler.maybe_update_policy`、训练器的 `_setup_data`、`SinglePacker` 与 `GRPODataLoader` 跑 4 步（从 0 开始与从第 6 步 resume 各一次），模拟的训练每步 30 ms：两种交接收到的 micro-batch 逐位相同、每步一次、顺序相同，`rollouts.bin` 逐字节相同；编排器等策略的时间，文件交接每步 1.001 s（轮询周期），内存交接每步 0.031 s（就是模拟的训练时间）。同一文件还测失败的后台写、停止时等待中的 packer 退出、超时与取消。`fork/patches/tests/grpo/test_stop_surplus.py` 用真实的 `generate_batch` 与一个 FIFO 的模拟服务（8 个 lane）：一个慢组时上游开了 7 个组、取消的组在 lane 上的时间与有用的一样多（0.33 s 对 0.33 s，模拟的时长，只说明机制），batch 是 `[0, 2, 3, 4]`（多余的组 4 顶替了慢组 1）；开关打开时只开 4 个组、取消 0 个、batch 是 `[0, 1, 2, 3]`；丢组、组内失败、打分失败、buffer 拒收时各补发正好一个组，不起作用的五种情况各打印警告。

**在 RTX 5090 上测量**（目录表条目 `T104-06b`、`T104-8b`、`T105-06b`、`T105-8b`、`T104-T105-06b`，负载 `grpo-phase`；手动时 `surogate grpo-colocate --train <train.yaml> --infer <infer.yaml> --orch <orch.yaml>`，每种设置 50 步，A B B A 交替）：

1. T104：每步的 `cycle=`（T6 的周期行）中位数应至少短 0.3 s（估计 0.6 s），`Orchestrator resumed: checkpoint N ready (after X s)` 的 X 应从“训练时间加上最多 1 s”降到接近训练时间本身；B 侧日志有 `[grpo handoff] …` 一行，`rollouts/step_*/rollouts.bin` 每步都在。周期不变短或变长就否定（后台写与训练争 GIL 或磁盘），这时它不该默认打开。
2. T105：`pack=`（等 rollout）的中位数应变短，0.6B 估计 7.7–11.9%、8B 3–4%；指标中的 `scheduler/cancelled_rollouts` 应接近 0；B 侧日志有 `[grpo stop surplus] …: no new rollout group …`，不能出现 `is ignored`。rollout 阶段不变短就否定。
3. 两个一起（`T104-T105-06b`）：周期的缩短应接近两者单独的和。
4. `fork/dev card run --quick --profile timeline` 不包括 GRPO（没有 ALL-grpo 行）；要看阶段之间卡空着多久，对上面的条目手动跑一次 `nsys profile --trace=cuda --sample=none -o grpo <命令>`，或看结果页面“卡用得多满”一节里这些条目的 utilization.gpu。


## MoE 的 r3_corrected 路由回放（ledger T118）

路线图 train-native #3 与 python-rl R13。上游的 `grpo_native_colocate` 对每个 MoE 模型都设 `moe_rollout_parity`：常驻训练器的每一次非 decode 前向（打分、训练前向和它的重计算回放）走 CUDA core 的 `page_attention` + `merge_pages` 而不是 FlashAttention（`flash_attention.cpp` 的 `consistent_forward`），每个稠密与分组 GEMM 走固定归约的 Triton kernel（`ScopedGlmMatmul`），分组的 MoE LoRA 关闭（`moe_grouped_gemm_gate_up.cpp`、`_down.cpp` 中的 `mOptions.rollout_parity()`）；训练路径上 rollout 的解码也走这些 kernel。路线图估计 r3_corrected 的学习步至少快 1.5 倍（注意力约占 parity 步的 25–50%，GEMM 的代价未测量）；这是估计，不是测量。

`SUROGATE_FORK_MOE_ROLLOUT_POLICY`（运行开始时读取，不合法的值在加载模型之前报错；只对有专家的模型起作用，dense 模型上设 `r3_corrected` 只打印一行警告，运行就是 `exact`）：

- `exact`（默认，不设也是）：上游，照旧设 `moe_rollout_parity`。
- `r3_corrected`：整个运行不设 parity。训练器在每一次训练前向里回放 rollout 时每个 token 选的专家（Rollout Routing Replay，要求 orch 配置 `routing_replay: true`，否则启动时报错），反向因此经过采样时用的那些专家；采样器与训练器之间剩下的算术差异由 GRPO 已有的重要性比修正（对 `inference_logprobs`，`loss.ratio_clip` 默认 e^2 截断，加 IPO 概率掩码）。GLM（`glm5_next`）被拒绝：它自己的 `glm_rollout_parity` 让固定归约的 GEMM 继续打开，关掉 MoE parity 只会丢掉逐位一致，却省不下多少。top-k 带修正偏置或按下标排序的模型（`UNREPLAYED_TYPES`：Laguna、LFM2-MoE、Nemotron-H、DeepSeek-V4、GPT-OSS，以及 HF 配置里 `topk_method: noaux_tc` 或 `use_expert_bias` 的模型）也被拒绝：`moe_topk.cpp` 只在没有修正偏置、取整与下标排序时回放，否则不计数地跳过，这些模型会在没有 parity 的情况下用训练器自己的路由训练，闸门也看不出来。

在代码里核对过的前提，以及 T118 补上的部分：

- 回放覆盖重计算：`moe_topk.cpp` 读 `routing_replay_rows` 时不看 `mInReplay`，所以重计算回放的前向用同一组行；没有 parity 时这一点也让前向与它的回放选同样的专家（T30 不保存会被回放重算的 MoE 中间张量，正依赖两者一致）。
- 前缀缓存丢掉了 prompt 的行：训练路径的服务把一组 rollout 的公共 prompt 前缀缓存起来，后来的会话从 `restore_decode_prefix` 开始；路由日志存在 decode 状态里，而 `GlmDecodeState::fork` 不复制它，`record_routing_capture` 在恢复的长度处重新开始记录，于是除了第一个会话，其他会话的 prompt 行都是 -1（训练器在那里用自己的选择）。有 parity 时这无害（训练器的选择与采样器相同），没有 parity 时接近平局的选择可能翻转。`surogate/_fork/prefix_routing.py` 包装交给 `DecodeScheduler` 的训练器：缓存前缀时记下这个前缀的行（产生被缓存 KV 的正是这些专家，所以补上是精确的，不是近似），恢复的会话释放时把它们接在自己的行前面。`DecodeScheduler.invalidate_prefixes`（`SharedModelServer.begin_training` 在每个训练阶段前调用）丢掉所有前缀却不通知训练器，前缀编号又只增不减，所以 `begin_training` 随后调用 `prefix_routing.forget`，把包装里的行一起丢掉；否则每个阶段都会留下最多 `decode_prefix_entries` 个前缀的行（32 个前缀 × 2048 位置 × 48 个 MoE 层 × top-8 × 2 B = 48 MiB 一个阶段，300 步约 14 GiB 主机内存；计算）。只在 r3_corrected 下安装；内存为每个前缀位置每个记录层 top_k 个 int16，2048 位置 × 48 层 × 8 个专家为 1.5 MiB，最多为调度器当时持有的前缀数（`decode_prefix_entries`，默认 32）。
- 覆盖闸门（`GRPOTrainer._r3_set_rows` 开头）：每个有 loss token 的打包样本中，从样本开头到最后一个 loss token（不含）的位置都会影响某个 loss token 的 logits；这些位置里没有记录路由的比例超过 `SUROGATE_FORK_R3_MAX_UNROUTED`（比例，默认 0.01）的 micro-batch 在前向之前停止运行，层数对不上、回放会被跳过的 micro-batch 算作全部没有路由。样本最后一个采样的 token 从不经过模型，也不在这些位置里。多轮样本中前面每一轮的最后一个采样 token 由那一轮的请求采出却没有运行（行为 -1），下一轮的 prefill 才运行它；上游的 `SampleRouting` 不让后面的请求填已生成的位置，所以它一直是 -1，却在后面的 loss token 之前，算作可回放、无路由（每轮平均不到约 100 个 token 时就超过 1%）。r3_corrected 下 `SampleRouting`（`surogate/grpo/routing_replay.py`）让后面请求的 prefill 行填这些仍为 -1 的已生成位置（`moe_rollout_policy.fills_generated`；那些专家产生了后面 token 的采样 logprob 看到的 KV），exact 下照上游。原生回放报告形状不符（那些前向没有回放）或专家编号越界的行（`train/r3_bad_rows`，那些行用训练器自己的选择；合法的载荷不会有）的一步结束后停止运行。计数记进 `train/r3_routable_tokens` 与 `train/r3_unrouted_tokens`，也在 T120 的 `[grpo mismatch]` 一行里。
- 流式请求不返回路由（`SharedModelServer.generate` 只对非流式请求附上 `routed_experts`）：这样的运行会被闸门在第一步停下，而不是悄悄地不回放。

数值：r3_corrected 让 rollout、打分和训练都换了 kernel，采样、logprob 与更新都与 exact 不同；这是训练质量类开关，默认关闭，不进入 `best.env`。与已有开关：T94 auto（训练路径的页池界照旧）、T11/T12（训练路径服务的主机开销）、T28（接纳）、T19/T30/T31（重计算回放）都与它独立；T120 的一行在两种策略下都打印。没有做：路线图给 exact 用户的另一个选项（decode.cu 中按查询 tile 决定 `np`，逐位相同），以及 TIS 之外的序列拒绝（VeXact）。

在 RTX 5090 上测量（W-MoE-GRPO：约 10B 的 qwen3_moe LoRA colocate，16 题 × 8，`max_tokens` 1536；orch 配置加 `routing_replay: true`，两侧相同，A 就是上游的 parity 加回放）：

1. 不设开关与 `SUROGATE_FORK_MOE_ROLLOUT_POLICY=r3_corrected` 各跑 300 步。B 的启动日志应有 `[moe rollout policy] r3_corrected` 一行，每个记录步有 `[grpo mismatch] … policy=r3_corrected`，`r3_unrouted=` 的分子应为 0（不为 0 时看是哪一步、哪种请求）。
2. 速度：学习步（步日志的 `time=`，即 `train/duration_ms`）第 3 步起的中位数，B 应至少快 1.5 倍；周期与 pack（rollout）各记一次。nsys 一步：`page_attention` + `merge_pages`、`glm_matmul*`、分组 GEMM 与 `flash_fwd` 的时间，B 中前两项应消失。
3. 显存：页分区的临时空间（每个 tile 约 136 MB，路线图）应消失，峰值不应更高。
4. 质量：两侧 `train/mismatch_kl`（k3）、`train/ratio_gt2` 与奖励曲线。成功的判据（路线图）：mismatch_kl 不超过稠密水平（约 6.4e-4）的 2 倍，奖励相对 exact 不塌；否则记为负结果，保持 exact。目录表：`T118-moe`。

## SharedServer 的 KV 精度（ledger T119）

路线图 python-rl R17。`grpo_native_colocate` 构建原生 `SharedServer` 时不给 KV 精度，引擎的 `Auto` 生效：每层都是注意力的栈（Qwen3 稠密）为 BF16，GDN 层承担的栈（Qwen3.5）为 e4m3（`layouts_impl.h` 的 `resolve_kv_storage`）。`infer.kv_cache_dtype` 存在，但只有分卡 GRPO 的引擎读它（`grpo/inference/surogate_engine.py`），colocate 忽略。Qwen3-8B、2048 token 的上下文，一个 BF16 lane 的 KV 是 2 × 36 层 × 8 个 KV 头 × 128 × 2 B × 2048 = 288 MiB，e4m3 一半（e4m3 平面没有 scale，每个元素一个字节），所以同样的显存放得下更多 lane。

`SUROGATE_FORK_COLOCATE_KV_DTYPE`（运行开始时读取）：不设时什么都不传（上游；`infer.kv_cache_dtype` 设了也照旧忽略，日志说明一次）；`infer` 传 `infer.kv_cache_dtype`（必须设了）；`auto`、`bf16`、`fp8`、`fp8_e4m3` 传这个值（`fp8` 与 `fp8_e4m3` 是同一种格式，与服务命令行相同）。`int8` 与 `fp8_e5m2` 被拒绝（引擎没有 e5m2 缓存，int8 是按 64 一组的格式，colocate 从没跑过）。只有 `serve` 执行路径有 SharedServer；`training` 路径（常驻训练器用自己的 BF16 decode 页回答 rollout）设了这个开关就在构建训练器之前报错。值写进 `settings['kv_cache_dtype']`，`binding/py_serve_shared.cpp` 把它映射到 `ServeOptions::kv_cache`，与 `--kv-cache-dtype` 进入的是同一个字段。T94 的 auto 按每个 K/V 元素 1 字节给 e4m3 的 lane 定价。

估计（计算，不是测量）：Qwen3-8B、2048 token、T94 auto 在假设的 12 GiB 空闲与 4 GiB 预留下，一个 lane 是 288 MiB KV + 24 MiB 图预留 + 2.2 MiB logits = 314 MiB，e4m3 为 170 MiB，lane 数从 26 到 48（1.85 倍，图预留与 logits 不随 KV 精度减半；`test_colocate_kv_dtype.py` 用同样的数字）。每个 lane 的解码不会更快：服务日志记录 FP8 KV 在 H100 上解码慢 2–7%，别处慢 2–5%（5090 上没有测过）；收益只来自同时运行的 lane 更多，lane 数受 `orch.batch_size` 限制的运行（0.6B 常见）得不到它。

数值：e4m3 把每个 K 与 V 舍入到 3 位尾数（每个元素约 2% 的噪声；引擎自己的检查在 Qwen3-0.6B 上测到困惑度 +1.5% 到 +2.6%，`api/types.h` 的 `KvCacheStorage::Auto`），采样的 token 与采样器的 logprob 都与 BF16 缓存不同，GRPO 的重要性比看得到它。训练质量类开关，默认关闭。Qwen3 稠密上的 `auto` 与 `bf16` 选的就是上游的 BF16（相同）；Qwen3.5 上 `auto` 就是上游的 e4m3，`bf16` 则是反方向的实验（更多显存，更少失配）。与已有开关：T94 auto 给它定价（不设 T94 时 lane 数不变，只省显存）；T29 睡眠前释放保留的 KV 不受影响；服务引擎的开关在 SharedServer 上与 `surogate serve` 一样起作用。LoRA 加 e4m3 KV 在 SharedServer 上没有在 5090 上跑过。

在 RTX 5090 上测量（W-8B-GRPO 与 W-0.6B-GRPO，两侧都设 `SUROGATE_FORK_COLOCATE_CONCURRENCY=auto`，B 另设 `SUROGATE_FORK_COLOCATE_KV_DTYPE=fp8`，各 50 步）：

1. B 的日志应有 `[colocate kv dtype] SharedServer KV cache dtype fp8_e4m3`，`[colocate concurrency]` 一行的每 lane 字节应约为 A 的一半加图预留，服务启动的 KV 一行应写 fp8-e4m3。
2. 容量与速度：8B 的 lane 数应至少是 A 的 1.6 倍，pack（rollout）时间应至少短 15%（路线图的估计）；更短的周期才算收益。
3. 失配：两侧 `[grpo mismatch]` 的 mismatch_kl 与 ratio_gt2，以及奖励曲线；B 的增量记下来。目录表：`T119-8b`、`T119-06b`。

## 失配度量（ledger T120）

T118 与 T119 都用“采样器与训练器之间差多少”来判断。上游的步日志以四位小数打印 `kl=`，稠密模型约 6.4e-4 的水平显示为 0.0006，翻一倍也几乎看不出来；原生指标里也没有路线图要的“重要性比 > 2 的 token 比例”。

- 原生 dloss kernel（`fused_classifier.cu` 的 `grpo_custom_dloss_kernel`）在第 12 个指标槽 `GRPO_METRIC_RATIO_GT2` 中数出 r > 2 的 loss token，按样本求平均，与 `is_masked` 一样再在样本间平均；`get_grpo_native_metrics()` 返回 `ratio_gt2`。梯度种子与其他每个指标都不变。槽数写在五个原生文件里（kernel 的枚举、执行器的枚举、三个暂存分配、绑定的字典、CUDA 测试的镜像），任何一处没跟上都会越界写，`test_grpo_mismatch.py` 把它们都读一遍；`test-grpo-dloss.cu` 的 fp64 参考也数这个量（需要 GPU）。资源（nvcc 13.5，sm_120a）：这个 kernel 从 648 条 SASS 指令变为 688（含 NOP 填充；以前写的 1298 → 1378 是 `cuobjdump -sass` 的行数），寄存器 40 不变，没有 local memory，共享内存 12288 → 13312 B；同一文件的其他 40 个 kernel 指令完全相同。`grpo_sample_metrics` 每个样本槽多 4 字节（2048 token 时 8 KiB）。
- `native_colocate` 在每次 co-located 运行（两个开关都关时也一样，A/B 的两侧都打印）给训练器装上 `[grpo mismatch] step=<n> mismatch_kl=<4 位有效数字> ratio_gt2=<比例> masked=<比例> r3_unrouted=<无路由>/<可回放> policy=<策略> kv=<rollout 的 KV 存储>` 一行，在记录步打印，`train/ratio_gt2` 进入 metrics 行。`policy=` 是运行实际用的策略：没有专家的 dense 模型上总是 `exact`，即使设了 `SUROGATE_FORK_MOE_ROLLOUT_POLICY=r3_corrected`（这时启动日志另有一行警告说开关被忽略；以前这一行照抄环境变量，dense 模型的 A/B 两侧会显示不同的策略而运行其实相同）。`kv=` 是传给 SharedServer 的精度，没有传时为 `engine-auto`（引擎的 Auto）或 `trainer-pages`（训练路径）。诊断路径（`turn_diagnostics`）在 Python 中算指标，没有这个计数，打印 `n/a`。

数值：结果逐位相同（只多一个计数），总是打开；多一行日志。检查：目录表 `T120-dloss`（integration-tests `[grpo][dloss]`）。

## rollout 期间释放训练器 arena（python-rl R26，没有实现）

R26 的设想：rollout 期间训练器不需要它的激活、重计算、工作区与 logits 缓冲，把它们换成 VMM 映射，rollout 时解除映射，让 SharedServer 用这部分显存放更多 KV。按代码核对后没有实现，原因如下。

在 recompute 开着（默认）时能还回来多少（Qwen3-8B LoRA、`sequence_len` 2048、B=1，按代码计算，不是测量）：

| 缓冲 | 出处 | 大小 |
|---|---|---|
| 每层 residual 加 final residual | `residual_manager.h`，不 offload 时每层一个 B×T×C | 37 × 2048 × 4096 × 2 B = 592 MiB |
| LM head 输出 | `dsl_run_state.cpp` 的 `output`，LoRA + recompute 自动 `lmhead_chunks` = 8 | 256 × 151936 × 2 B = 74 MiB |
| DSL 栈 | `required_stack_bytes`：LoRA 的下限 512 MiB，`use_cuda_graphs`（默认开）时 1 GiB，启发式另加 512 MiB 图余量与 256 MiB 余量 | 约 1.0–2.0 GiB |
| 阶段 arena 的 fwd/bwd 栈 | `allocate_phase_arenas`；recompute 下保存集为空 | 约 0.2–0.5 GiB（估计） |

合计约 1.9–3.2 GiB，即 BF16 KV 约 13.8k–23.3k token、2k 上下文的 6–10 个 lane（每个 314 MiB）；路线图写的 +28–42k token 高于这个估计（它没有写序列长度；4096 token 时 residual 与栈大约翻倍）。可能过了 2 GB 的门槛，但重新映射在现在的代码里不安全：

1. 一个分配器管所有东西：权重、LoRA、优化器状态与运行状态都来自模型的同一个 `TensorAllocator`（`dsl_model.cpp` 的 `mAllocator`），所以只能按张量逐个列出可以释放的。运行状态里有分配时只写一次的内容：RoPE 表 `freq_cis` 在分配时从主机拷入（`dsl_run_state.cpp` 的 `allocate_non_block_state`），激活梯度清零用的指针表 `dsl_act_grad_zero_ptrs` 只在数量变化时重写。列错一个，恢复映射后的新物理页就是错的 RoPE 或错的清零，结果是错误的梯度而不是崩溃，而这在没有显卡的地方查不出来。
2. 地址会变：栈在运行中按高水位重新分配（`resize_stack_to` 先 `cudaFree` 再 `cudaMalloc`），阶段 arena 是普通的 `cudaMalloc`（`graph_compiler.cpp`）。VMM 版本要先按最大尺寸保留虚拟地址，涉及分配器、栈与阶段 arena 三处上游代码。
3. 有跨阶段的内容：Persistent arena 放 LoRA/QLoRA 权重（`graph_compiler.h` 中 `PhaseArenas` 的说明），MoE-saved arena 跨步单调增长，都必须一直映射。
4. 服务端也要改：SharedServer 的 KV 容量在构建时固定（`KvCapacityPolicy::explicit_capacity`），唤醒时映射整个 KV 区域，显存不足就抛出（T94 一节的 `sleep.cu` `map_region`）。要用训练器释放的显存，引擎必须在构建时接受高于当时空闲的容量，并在 rollout 中途映射失败时只拒绝新的会话——这是 `csrc/src/serve` 里的工作。

同一个目标更便宜的路是 T119：8B、2k 上下文时 e4m3 KV 在同样的空闲显存下给出约 1.85 倍的 lane（上面的估计是 26 → 48），不需要重新映射，代价是失配（由 T120 度量）。先在卡上量出训练器在 rollout 期间实际占着多少：目录表 `R26-arenas`（`SUROGATE_DEBUG_LAYOUT=1` 打印各 arena 的 MiB，训练配置设 `debug_memory_breakdown: true` 打印按名字的分配，`[colocate concurrency]` 一行给出训练器之后的空闲）。可释放的部分在 8B 上明显超过 3 GiB、而 T119 的失配不可接受时，再按上面四点重新评估 R26。

## 常驻的量化冻结 base（T113、T114）

路线图 train-native #16。量化配方上的 LoRA 里，每个冻结的块权重在卡上有 BF16 副本，旁边是 FP8 或 NVFP4 图像；图像建好之后 GEMM 不再读 BF16。Qwen3-8B 的块内矩阵权重（qkv 6144×4096、o 4096×4096、gate+up 24576×4096、down 4096×12288，36 层，6.946e9 参数）的 BF16 是 13.89 GB（`skip_quant_last_layers: 4` 时转换的 32 层是 12.35 GB）。nvfp4 下上游总是建 NVFP4 的前向与 W^T 图像（7.81 GB），BF16 白白留着；fp8-hybrid 下上游的 Auto 规则要两份 FP8 图像加 max(2 GiB, 卡的 10%) 的余量，8B 上放不下，于是一份图像也不建，每个 micro-step 现场量化约 118 GB（见“冻结权重的 FP8 操作数”）。

`SUROGATE_FORK_FROZEN_BASE_STORAGE`（每个进程读一次；不设或 `bf16` 是上游，其他值抛出 `std::invalid_argument` 并写出变量名）：

| 值 | topic | 做法 | 结果 |
|---|---|---|---|
| `quantized_resident` | T113 | 每个合格的冻结块权重只留它的图像（FP8：前向 (N,K) 与 W^T (K,N)；NVFP4：前向与 W^T），由执行器自己的 `get_fp8_cached_weight(_transposed)` / `get_fp4_cached_weight(_transposed)` 建；它的 BF16 存储不与激活 arena 同时在卡上（见下面的“存储在哪一步、在哪里”） | 与上游两份缓存都建好时逐位相同（GEMM 读同一份图像）；上游 Auto 一份不建的地方，按 T34/T35 的等价关系与现场量化逐位相同 |
| `quantized_resident_lean` | T114 | 同上，但只给方阵权重建 W^T；其他权重的 dgrad 读前向图像，由 `FP8HybridRecipe::backward_matmul` 每次转置（T35 用的那条查找，这些权重不设 `SUROGATE_FORK_FP8_CACHE_TIERS` 也走）。只用于 fp8-hybrid | 逐位相同（T35 的等价关系；方阵权重保留 W^T，因为 recipe 会把它的前向图像当作 W^T 而不转置） |

代码：`fork/native/include/surogate_fork/frozen_base_policy.h`（全部决定，纯 C++）、`fork/native/include/surogate_fork/frozen_base_storage.h` 与 `fork/native/src/frozen_base_storage.cpp`（`defer_storage`、`GraphExecutor::fork_frozen_base_convert`、`fork_frozen_base_fill`、`Filler`、守卫与导出时的重读）。上游文件只有调用点：`dsl_param_store.cpp`（构造时不给候选权重存储）、`graph_executor.cpp`（参数不进持久 arena、第一次编译时在分配 arena 之前转换、第一次前向时的后备）、`graph_executor.h`（成员声明）、`dsl_param_store.h`（读出 store 已有的“内容已写入”标志）、`graph_executor_weight_cache.cpp`（FP8 priming 循环跳过已释放的权重）、`matmul.cpp`（守卫与 T114 的条件）、`dsl_model_weights.cpp`（导入与初始化经过 `Filler`、导出、GRPO 共享 base）、`fp8_hybrid_recipe.cpp`（T36 守卫的报错文字加上这个开关）。

路线图写的“直接在原地读 stream_fp8/stream_fp4 的 blob”没有做：`cudaMalloc` 的分配不能缩小，持久 arena 里的一个参数也不能单独释放，所以把 blob 写进 BF16 存储省不下显存；图像就是执行器原有的缓存条目。为了能逐个释放，开关打开时参数各自分配（候选权重在构造时没有分配，见下一节），不再搬进持久 arena 的 base 区（`base_persistent_bytes` 为 0，跳过参数的 rebind；weight manager、LoRA 与 extras 的区不变）。顺带：参数的 rebind 在 base 区为 0 时仍会把偏移落在 arena 之内的参数拷进 LoRA 区所在的位置（QLoRA 的配置就是这样），开关打开时这一步不执行。

### 存储在哪一步、在哪里

训练器的调用顺序（`py_train.cpp` 的 `main_loop`）：先建模型与它的 `DslParamStore`，再 `allocate_run_state`，其中 `ensure_graphs_compiled` 编译前向与反向图并分配激活 arena（`persistent_activation`、`fwd_stack`、`bwd_stack`、`save_for_bwd`、`unified_stack`，`recompute: false` 时含全部保存的激活）；构造函数返回之后 Python 才调用 `import_weights`（`surogate/train/trainer.py`、GRPO、DPO、多机路径）或 `init_weights`（T93、T100 的探测训练器）。所以第一次编译时权重总是还没写入。上游自己也按这个顺序：`release_storage_for_persistent_arena` 在编译时释放参数的存储，再分配包含它们的 arena。开关打开时：

1. 构造：store 不给候选权重存储（`defer_storage`；`frozen_base_policy.h` 的 `deferred_at_construction`：LoRA 冻结、本地、rank 2 的 BF16 块内矩阵权重，不是 router gate、不是 shared expert）。候选是合格权重的超集（是否合格要看编译后的图），主机检查穷举验证每个合格权重都是候选。
2. 第一次编译，两张图编译之后、arena 分配之前（`fork_frozen_base_convert_at_compile`，`convert_point` 为 `ReleaseBeforeFill`）：按图判定每个权重（`compile_action`）；不合格的候选（skip_quant 的层、有专家的模型的 QKV、没有被量化 GEMM 读到的）这时拿到存储，合格的保持没有存储。随后分配 arena。卡上从构造起就没有合格权重的 BF16。
3. 导入或初始化（`Filler`）：每个已释放的权重先写进一个临时 BF16 缓冲（导入用原来的 loader 与叠加 adapter 的合并，初始化用原来的填充 kernel），同步写入的 stream，再由 `GraphExecutor::fork_frozen_base_fill` 从缓冲建图像、同步，然后释放缓冲。同一时间只有一个缓冲。缓存代码拒绝某个图像时（它自己的形状规则），缓冲直接成为这个权重的 BF16 存储，不再释放。结束时打印一行 `[fork frozen base] import_weights: images of N released weights built from one transient BF16 buffer at a time (largest X MiB, …)`。

其他顺序：权重在第一次编译之前就写入时（训练器之外的用法），`Filler` 让候选拿回存储写入，第一次编译时从 BF16 建图像再释放（`AtCompile`），仍在 arena 之前。只有编译时的 hook 没有转换时才退到第一次前向（`AtFirstForward`，arena 已在 BF16 旁边），训练器的顺序里不会发生。`[fork frozen base]` 一行写出是哪一种（`at the first compile, before the arenas` 或 `at the first forward, beside the arenas`），编译时那一行还写出其中有多少个“not yet written”。

导入本身的峰值（按代码算，`frozen_base_check` 的 `trainer_order` 用调用顺序驱动的显存账目，未测量）：设备上最多是转换后的状态加一个权重的缓冲与它的图像，8B 最大的缓冲是 gate+up 的 0.20 GB（192 MiB）；loader 自己的临时张量（转置、类型转换）与上游相同。主机内存与上游相同：同样的 loader 调用、同样一次一个张量，缓冲在设备上。导入中途失败时：缓冲由 `Filler` 的析构释放，已建的图像留着，后面的权重仍没有存储也没有图像；store 记着这次写入没有完成，之后的前向在 `execute_forward` 的 hook 处抛出（第一次编译之后、写入之前的前向也一样），不会让 priming 去量化没有存储的权重；再导入一次会把全部图像重建一遍（`fork_frozen_base_fill` 先把条目标为未初始化，写进原来的缓冲，捕获的图里的指针不变），不会重复分配。

### 合格的权重

本地参数（不是 QLoRA provider 的、不是 tied 的 lm_head），不可训练，rank 2 的 BF16，块内矩阵权重（`matmul_op_from_weight` 有值且层号 ≥ 0），不是 router gate、不是 shared expert、不是有专家的模型的 QKV（`disable_frozen_moe_qkv_recipe` 让它冻结时的 dgrad 走 BF16 GEMM），所在层没有被 `skip_quant_first/last_layers` 排除，编译后的前向与反向图中读它的每个 op 都是以它为权重操作数的量化 NT matmul（前向 `Matmul`/`MatmulBias` 的输入 1，反向 `MatmulBackward` 的输入 2，`allow_quant`、有 `matmul_op`，不在 tiled MLP 的范围内），存储是它自己的分配；NVFP4 还要两个维度都是偶数。其他权重保留 BF16，stderr 的一行按原因计数。

### 读 BF16 的地方，逐处

释放后的权重是数据指针为空的本地参数（store 的 `get` 返回它自己的条目，执行器每次前向与反向都从 store 重新解析参数，`mTensors` 每遍清空），所以每个读取者都会看见；每一处的处理如下。

| 读取者（代码位置） | 处理 |
|---|---|
| 前向 recipe 调用没有图像可用：FP8 的 `allow_fp8`、descriptor、E4M3 输入缓冲或缓存图像任一不成立（`fp8_hybrid_recipe.cpp` 的 BF16 回退或现场量化）；NVFP4 的 `allow_fp4`、descriptor、CUTLASS 后端或缓存的 data/scales/amax 任一不成立（BF16 回退、cuDNN 路径、现场量化） | `matmul.cpp` 在调用 recipe 之前 `require_forward_served`：抛出，写出权重名 |
| dgrad 同上（E5M2 缓冲、W^T 或可用的前向图像） | `require_dgrad_served`，在 E5M2 缓冲检查与 FP4 缓存查找之后 |
| 不走 recipe 的 BF16 GEMM：行数不是 B·T（解码、生成、tiled MLP）、非 NT、没有 `allow_quant`、shared expert；反向的 FP32 router 分支与 BF16 回退 | `require_bf16`：抛出 |
| cuBLASLt 拒绝 FP8 前向 GEMM 后的 BF16 回退 | T36 的守卫（`!ctx.weight->Data`）抛出，报错文字写出这个开关 |
| `fp8_weight_caches_fit`、`prime_fp8_weight_cache(_transposed)`、T35 的分层计划（都经过 `for_each_fp8_cacheable_weight`） | 跳过已释放的权重：它们的图像已在，或者（T114）有意不建 |
| `prime_fp4_weight_cache`、`prefetch_layer_weights`、执行器反向入口的 W^T priming | 图像已初始化，直接返回，不读权重 |
| T34 的 amax 存储（第一次 eager 访问时从 BF16 算 amax） | 缓存命中时不准备（`decide_forward` / `decide_dgrad`）；T114 的 dgrad 在 T34 之前拿到前向图像 |
| T36、T37（QLoRA） | QLoRA 被拒绝，组合不存在 |
| `import_weights`、`init_weights` | 经过 `Filler`：已释放的权重写进临时缓冲，从它建图像（再次写入时重建）；`before_fill` 记下 base 来自哪个文件 |
| `export_weights` | 逐个参数从导入时的文件重读（导入的 loader 与叠加 adapter 的合并），写完即释放；权重来自 `init_weights`、或还没有 `import_weights` 时抛出 |
| GRPO 的进程内共享 base（`shared_base_weights`，服务读训练器的 BF16） | 开关不是 bf16 时一律抛出（合格权重从 store 构造起就没有 BF16） |
| LoRA checkpoint 的保存与加载、续训、`import_adapter`/`export_adapter`、LoRA 合并、优化器 | 不读：checkpoint 只有 adapter（续训先 `import_weights` 再加载 adapter 与优化器状态），`surogate/utils/adapter_merge.py` 从磁盘读 base，优化器只碰可训练参数；全量模型的 checkpoint（`write_safetensors(model.weights())`）只在非 LoRA 时写，开关拒绝非 LoRA |
| Python 读权重的接口 | 读 base 的只有 `get_shared_base_weights`（拒绝）；`get_lora_weights` 读 adapter；调试用的权重读出跳过空指针 |
| 调试用的 watch tensor、dispatch-PP 的权重读出 | 跳过空指针（调试）；dispatch-PP 有 weight manager，被拒绝 |

拒绝（转换时，训练器的顺序里就是第一次编译，即训练器构造时，抛出 `std::invalid_argument`，提示不设或设 bf16）：没有 LoRA、QLoRA、有 weight manager（`offload_master`、`cpu_training`、分片权重、master 与模型 dtype 不同）、配方不是 fp8-hybrid 或 CUTLASS 的 nvfp4、`fp8_weight_cache: off`、`SUROGATE_DISABLE_FP4_WEIGHT_CACHE_T`、tiled MLP、转换会落在捕获之中（只在编译时的 hook 没有转换、第一次前向又被捕获时）、T114 用于 nvfp4。训练器的顺序里转换在编译时、图像在导入时建好，第一次前向被捕获也没关系（`SUROGATE_DSL_GRAPH_SKIP_WARMUP` 不再被拒绝）：priming 跳过已释放的权重，不再分配。

### 显存（按代码计算，未测量）

主机检查 `frozen_base_check` 按形状计算（`info` 行）；8B 的数字：

| 配置（Qwen3-8B LoRA，块内权重；embedding 与 lm_head 另有 2.49 GB BF16） | 上游 | T113 | T114 |
|---|---|---|---|
| fp8-hybrid | BF16 13.89 GB，无图像（Auto 放不下） | 图像 13.89 GB，常驻不变，两份缓存都有 | 图像 7.55 GB（o_proj 保留 W^T 0.60 GB），少 6.34 GB |
| fp8-hybrid，`fp8_weight_cache: on` | BF16 + 图像 27.79 GB | 13.89 GB，少 13.89 GB | 7.55 GB |
| nvfp4（`qwen3-lora-fp4.yaml`，skip 最后 4 层） | BF16 13.89 + 图像 6.95 GB | 图像 6.95 + 保留的 BF16 1.54 GB，少 12.35 GB | 拒绝 |
| nvfp4，不 skip | 13.89 + 7.81 GB | 7.81 GB，少 13.89 GB | 拒绝 |

合格权重的 BF16 从 store 构造起就不在卡上，导入时一次只有一个临时缓冲（见“存储在哪一步、在哪里”），所以表中“少”的部分也是第一步显存峰值的减少；第一步自己的分配（优化器状态、工作区）小于最大的缓冲（8B 0.20 GB）时，少的量再减去两者之差。上游在第一次前向才建的 NVFP4 图像与 T113 的图像一样大，所以 nvfp4 的峰值少的就是表中的数。`trainer_order` 的算术（Qwen3-8B，arena 与第一步的分配是假设值）：nvfp4 skip 4、arena 11.2 GB、第一步另 2 GB：上游 16.38 + 11.2 + 6.95 + 2 = 36.53 GB，开关 2.49（构造）→ 15.23（编译后：embedding/head 2.49、保留的 BF16 1.54、arena 11.2）→ 22.18（导入后）→ 24.18 GB，少 12.35 GB；导入时最多比编译后多 7.09 GB（6.95 的图像加一个缓冲的瞬时量）。同样的 nvfp4，按 `qwen3-lora-fp4.yaml` 原样（B=2 × 2048、重计算，arena 1.84 GB）：上游 16.38 + 1.84 + 6.95 + 2 = 27.17 GB，开关 2.49 + 1.54 + 1.84 + 6.95 + 2 = 14.82 GB，同样少 12.35 GB（少的量与 arena 大小无关）。fp8 lean、arena 1.84 GB（B=2 × 2048，重计算）、第一步另 2 GB：上游 20.22 GB，T114 13.88 GB，少 6.34 GB；T113 fp8 两边都是 20.22 GB。参数各自分配（不进 arena）多出的分配粒度没有算进去，卡上看两行 `[fork frozen base]` 的 device free 前后之差。

32 GiB（34.36 GB）的卡上 8B 因此能做什么（估计，算术如下，未在卡上运行）：路线图 #6 给出 8B 关掉重计算时保存的激活约 22.4 GB / 4096 token，即约 5.47 MB/token；T93 的余量是 2 GiB（2.15 GB）。记其他占用（LoRA 权重、梯度与优化器状态、cuBLAS 工作区、LM head 分块、stack）为 O（未知，估计 1–3 GB）。

- nvfp4，micro-batch 2048 token、`recompute: false`：上游 23.33 + 11.2 = 34.5 GB，加 O 和余量放不下（上游先分配 arena，第一次前向 priming NVFP4 图像时超出）；T113 10.98 + 11.2 = 22.2 GB，加 O 与余量约 25–27 GB，放得下。这里用的是转换后的状态：合格权重的 BF16 从构造起就不在卡上，arena 分配时只有 embedding/head 与保留的 BF16（见上面的 `trainer_order`）；导入时多出的只是一个 0.20 GB 的缓冲。关掉重计算每 token 少约 31% 的 MAC（7.0G / 22.3G，路线图 #6），GEMM 受限时的上界约 1.45 倍，实际收益待测（`T113-fp4-8b-recompute`）。在 4096 token 上 T113 是 10.98 + 22.4 = 33.4 GB，仍放不下。T113 下不重算能放的 token 数约 (34.36 − 2.15 − 10.98 − O) / 5.47 MB ≈ 3300–3700。
- fp8-hybrid：T113 不改常驻显存，换来两份 FP8 缓存（每 micro-step 少约 118 GB 的现场量化流量，按 1.79 TB/s 约 66 ms；路线图估计 −79 ms）。T114 再让出 6.34 GB（arena 分配时就不在卡上，可以用来放激活），代价是非方阵权重每次 dgrad 一次转置：读 1 B、写 1 B，约 12.7 GB、约 7 ms 每 micro-step。
- `recompute: true` 时腾出的显存可以放更大的 micro-batch（每 token 约 0.45 MB：36 层的残差 295 KB 加一层的重放工作集，估计），但 4096 行时 GEMM 已经是很多个 wave（gate+up 在 128×128 的 tile 下 6144 个 tile / 170 个 SM ≈ 36 个 wave），更大的 micro-batch 只能摊薄每个 micro-step 的固定开销；显存更该用在关掉重计算或 FP8 缓存上。

### 与已有开关的组合

- T34、T35：被释放的权重的图像已在，两者在这些权重上不做事；T35 的计划只给保留 BF16 的权重排图像。结果仍逐位相同。T114 用 T35 的前向图像查找，不需要设 T35。
- T36、T37：只作用于 QLoRA，T113 拒绝 QLoRA，组合不存在。
- T93（`recompute: auto`）：探测训练器也按同样的顺序（构造时不给存储，编译时释放，`init_weights` 经缓冲建图像；它的权重不导出），所以它步后读到的空闲显存就是开关下的状态，真正的训练器导入时只比它多一个 0.20 GB 的缓冲、且在第一步的分配之前。fp8-hybrid 的 LoRA 在 `fp8_weight_cache: auto` 时 T93 不探测；T113 下图像不再取决于空闲显存，设 `fp8_weight_cache: on` 就能探测。T93/T100 设的 `SUROGATE_FORK_FP8_CACHE_STRICT`（T35，评估的捕获只按决定 priming）对已释放的权重不起作用：它们的图像总是在，priming 循环跳过它们。
- T100（自动最大 micro-batch）：每个候选都是一个新构造的探测训练器，`init_weights` 之后跑几步再读空闲显存；构造时就不给合格权重存储、编译在构造之内，所以读数已经是开关下的状态，不需要另外加上释放量。
- T94 与 GRPO 的共享 base：T113 拒绝。T20 与 `SUROGATE_DSL_GRAPH_SKIP_WARMUP`：释放在第一次编译时、图像在导入时，都不在捕获里；第一次前向的 hook 已经无事可做，被捕获也不拒绝。
- 同一进程里的第二个训练器（T93/T100 的探测之后的真正训练器、DPO 的两个模型）：每个 store 与执行器各自走一遍；导出用的来源按 store 的地址记录，每次写入覆盖；新 store 构造时（`defer_storage`）先删掉同一地址上已销毁的 store 留下的记录，所以导入之前导出会抛出，不会读到别的训练器导入的文件。
- tied head、MoE：tied 的 lm_head 是 embedding 的存储，不是候选；routed experts 是 rank 3，不是候选（T151 的 `SUROGATE_FORK_MOE_FP8_DGRAD=release` 例外，见[那一节](#冻结专家的输入梯度走-fp8t151)）；有专家的模型的 QKV 是候选但不合格，编译时拿到存储。
- 多卡 DDP：每张卡各自转换。`cpu_training` 与 offload：有 weight manager，拒绝（那里已有 `stream_fp8`/`stream_fp4` 与 `SUROGATE_RESIDENT_LAYERS`）。

### 为什么默认关闭

结果逐位相同（按代码与 CPU 检查），但没有在 GPU 上测过：参数不进持久 arena，各自分配的粒度没有量过；fp8-hybrid 上 T113 把图像常驻（上游在 8B 上不建），步时间应变短但没有测；T114 用每次 dgrad 的转置换显存。

### 在 RTX 5090 上测量

都未做。`fork/card/experiments.toml` 中的 `T113-fp8-8b`、`T113-fp4-8b`、`T114-fp8-8b`、`T113-fp4-8b-norecompute`、`T113-fp4-8b-recompute`；快速路径的 `train-lora-fp8` profile 也打开了 T113。手动：

```bash
# D8 fp8-hybrid：基线、T113、T114（各至少两次，先确认基线两次逐位相同）
benchmarks/benchmark_sft.sh Qwen/Qwen3-8B fp8 2>&1 | tee d8-fp8-base.log
SUROGATE_FORK_FROZEN_BASE_STORAGE=quantized_resident benchmarks/benchmark_sft.sh Qwen/Qwen3-8B fp8 2>&1 | tee d8-fp8-t113.log
SUROGATE_FORK_FROZEN_BASE_STORAGE=quantized_resident_lean benchmarks/benchmark_sft.sh Qwen/Qwen3-8B fp8 2>&1 | tee d8-fp8-t114.log
# D8 nvfp4
benchmarks/benchmark_sft.sh Qwen/Qwen3-8B fp4 2>&1 | tee d8-fp4-base.log
SUROGATE_FORK_FROZEN_BASE_STORAGE=quantized_resident benchmarks/benchmark_sft.sh Qwen/Qwen3-8B fp4 2>&1 | tee d8-fp4-t113.log
grep -h "fork frozen base\|fp8 weight cache\|FP4 cache\] Primed\|released the BF16 copy" d8-*.log
```

读什么、什么结果算确认：

- 结果：每组前 100 步（含评估）的 loss 与梯度范数与基线逐位相同。没有 `released the BF16 copy of` 的报错（有则说明表中漏了一个读取者：记下报错里的读取者与权重，回退 bf16）。
- `[fork frozen base] <模式> at the first compile, before the arenas: released N BF16 weights (X MiB), N of them not yet written (…), new images 0 MiB; kept BF16: … (K given their storage now, Z MiB), …`（写 `at the first forward, beside the arenas` 时转换晚于 arena，峰值的判据不适用）：8B fp8 的 N 是 144、X 约 13246 MiB、K 是 0；nvfp4（skip 4）的 N 是 128、X 约 11778 MiB、K 是 16、Z 约 1472 MiB。随后一行 `[fork frozen base] import_weights: images of N released weights built from one transient BF16 buffer at a time (largest 192 MiB, …), new images Y MiB; …; device free A -> B MiB`：A − B 应约为 Y（8B fp8 约 13246 MiB，lean 约 7200 MiB，nvfp4 skip 4 约 6630 MiB）。
- 显存峰值（`debug_memory_breakdown: true` 或 nvidia-smi）：nvfp4 至少少 11000 MiB；T114 至少少 5500 MiB；T113 fp8 在 ±1 GiB 内。
- 速度：T113 fp8 每 micro-step 至少 −50 ms（估计 −66 到 −79 ms），nsys 中 `reduce_abs_max_kernel<bf16>`、权重的 `quantize_with_abs_max_kernel` 与权重大小的 `transpose_kernel` 降到约 0；T114 比 T113 慢约 7 ms/micro-step（多出的 `transpose_kernel`）；nvfp4 的 tok/s 在 ±1% 内。
- 导出：一个短的 fp8 运行（`max_steps: 2`）后调用 `trainer.export_model(<dir>)`，与 bf16 设置下导出的 `model.safetensors` 逐字节比较：应相同（重读的是同一个文件、同样合并了叠加的 adapter）。
- 新近可行：`T113-fp4-8b-norecompute` 中上游一侧按算术应显存不足，T113 一侧跑完。

本机（无 GPU）做过的：受影响的翻译单元（`dsl_param_store.cpp`、`dsl_model_weights.cpp`、`dsl_model_execution.cpp`、`graph_executor.cpp`、`graph_executor_weight_cache.cpp`、`matmul.cpp` 与 `frozen_base_storage.cpp`）按构建目录 `compile_commands.json` 里的原命令编译通过、没有错误与警告，新增的调用都能在 `frozen_base_storage.o` 中找到定义；`fork/patches/tests/native/test_frozen_base_storage.py` 通过（主机检查 15 项，g++ 与 clang++：决定表有限处穷举，`trainer_order` 用训练器的调用顺序驱动显存账目（构造、编译与 arena、导入、第一次前向；另测先导入的顺序、导入中途失败后再导入、bf16 与上游逐字节相同）；pin 住这个调用顺序（`main_loop`、`allocate_run_state`、各个 Python 训练器与探测器）、策略复述或依赖的每一处上游代码、释放与建图像之前同步 stream）。

## LM 头的 logits 复用与 forward_grad（T107）

路线图 train-native #17。融合 LM 头（`fused_lm_head_loss.cpp`）的反向按块重算 logits GEMM（每块 2 × 块行数 × C × V flops），`recompute: false` 时也一样；而前向结束时 logits 缓冲（`rs.non_block_activations().output`，常驻，只有 LM 头的 dispatch 写它）里还放着最后一块的 logits。

`SUROGATE_FORK_LMHEAD_GRAD`（每个进程读一次；其他值抛出 `std::invalid_argument` 并写出变量名）：

- `reuse`（不设时就是它，默认开启）：反向先算最后一块，跳过它的 logits GEMM 和交叉熵反向之前的温度缩放，再按顺序算其余各块。缓冲里正是反向的 GEMM、未融合的 softcap 与温度缩放会写出的内容，前提是同一形状的 GEMM 结果可复现——上游的反向从 scratch 读前向的 logsumexp，依赖的也是这个前提。各块写 d_xF 互不相交的行，所以顺序不改变任何一位。不用于：可训练的 head（dW 按块顺序累加：全参训练、T10 的 tied head）、蒸馏（KD 路径）、softcap 加逐 token 温度（反向要缩放之前的 capped logits，缓冲里已经没有了）。
- `recompute`：上游。
- `forward_grad`（需要显式打开）：前向在每块的交叉熵之后接着做反向的那部分：`d_loss = 1` 的交叉熵反向（原地）和输入梯度 GEMM，写进一块 B·T × C 的 fork 缓冲（dtype 取上一次反向的 d_xF 的 dtype）；反向只把它拷进 d_xF，不再有 LM 头的 GEMM。只在结果确定相同的地方用：SFT 的常数 d_loss（`fill_constant(1)`，没有自定义 d_loss）、冻结的 head、没有逐 token 温度、没有 FP8 LM 头（它的转置缓存由反向准备），以及这个缓冲之前已经跑过一次反向（第一个 micro-step 学到 d_xF 的 dtype，graph 捕获之前的预热步就是这一次）。事实不符时反向照常重算，所以 GRPO、DPO 下打开它只会白做前向的那部分工作。多占 B·T × C × 2 字节（4096 行时 0.6B 为 8 MiB、8B 为 32 MiB），因此默认关闭。

  forward_grad 只在 `train_step_graphed` 的整步捕获里用（流正在捕获、而且不是 GraphExecutor 自己的前向或反向 graph：`CompiledExecutor::mCapturing` 为假），反向也只在与前向同一次捕获里拷贝（比较两边的捕获 id）。整步捕获把前向和它的反向录进同一个 graph，重放时两边一起重复捕获时的决定。GraphExecutor 自己的反向 graph 却是在第一次反向时单独捕获的，重放时不跑任何主机代码：前向照常（例如 ZeRO-3 的块 gather 让前向 graph 关着）而反向重放时，反向重复的是捕获那一刻的 reuse，前向若改成 forward_grad 把缓冲换成了梯度，重放就在梯度上做交叉熵反向，结果是错的（多机 `surogate/train/distributed.py` 的 train_vision 路径就是这样：`step()`、graph 开着）。所以 eager 前向与执行器自己的 graph 一律只做 reuse；eager 前向总是留下最后一块的 logits，正是重放的 reuse 或 recompute 所需要的。前向从不分配，缓冲只由捕获之外的反向分配。

fork 缓冲由捕获之外的反向按 d_xF 的大小分配（前向和捕获中都不分配，太小就只做 reuse），一直保留到训练器销毁：每个 worker 线程在 `main_loop` 的每一种退出时调用 `surogate_fork::lmhead::release`（`py_train.cpp` 的 `fork_release_lmhead_buffers`，尽力而为、忽略 CUDA 错误）：正常退出的末尾（设备同步、barrier 和整步 graph 的 reset 之后，紧接在它重置自己拥有的 `ctx.Model` 之前，这时运行状态和 logits 还在）；别的 worker 崩溃时的清理分支；以及自己的工作项抛出异常、重新抛出之前（T93/T100 的探测训练器按设计会 OOM，第一版这两条路径都不释放，崩溃的探测留下的 rows × C × 2 字节在整个进程里都占着，后面的探测和真实运行读到的空闲显存就少了）；析构函数只通知线程退出，不读 `ctx.Model`（线程会同时重置它，在析构里读会有数据竞争），释放这块缓冲和它长大时换下的旧缓冲，并删掉这条记录（连同学到的 dtype）；`SUROGATE_DSL_GRAPH_SKIP_WARMUP=1` 让 graph 在第一次反向之前就捕获，这样的运行只得到 reuse。第一版不释放：T93 与 T100 的每个探测训练器都留下一块（8B、4096 行的 micro-batch 8 是 256 MiB），后面的探测与真实运行读到的空闲显存少了这些，T100 的较大候选因此吃亏；在旧地址上建起的下一个训练器还会继承旧记录。上面 +8/+32 MiB 的数字是每个活着的训练器的。

记录按 logits 缓冲区分，比较 targets 指针、行数、块行数、V、C、softcap 和逆温度指针；xF 的指针故意不比较（xF 被强制持久化，反向读的可能是副本）。每个 LM 头前向的 dispatch 先忘掉缓冲里原来的东西，所以反向只与最近一次 LM 头前向配对，与上游的 logsumexp scratch 相同。每个进程第一次复用、第一次拷贝与第一次退回重算各打印一行 `[fork lmhead] SUROGATE_FORK_LMHEAD_GRAD=…`（三类各自只打一次：forward_grad 下预热步是 reuse，之后捕获的步才是拷贝）。

数值：三个值都按构造逐位相同（上面的前提）。forward_grad 的输入梯度 GEMM 写进另一块缓冲：cuBLASLt 若因输出指针的对齐选了别的算法，结果可能不同；两块缓冲都至少 256 字节对齐，这一点要在卡上确认（下面第 2 步）。

估计（按 FLOP 计算，未测量；GEMM 速率按 BF16 150–222 TF/s，222 是在 RTX 5090 上量到的 BF16 cuBLASLt 速率（n=34816、k=5120、T=2048），LM 头的 K=1024 更小，实际多半在它之下；FP8 的 400–500 TF/s 是假设，没有量过；步时间用路线图引用的已发布数字：0.6B bf16 LoRA 每 4096 token 的 micro-step 136 ms、fp8 114 ms，8B bf16 1078 ms、fp8 759 ms、nvfp4 594 ms）：

| 负载 | LM 头分块 | reuse 省下的 | forward_grad 省下的 |
|---|---|---|---|
| 0.6B bf16 LoRA，recompute | 8 块 × 512 行 | 159 GF，0.72–1.06 ms，0.5–0.8% | 1.27 TF，5.7–8.5 ms，4.2–6.2% |
| 0.6B fp8-hybrid LoRA | 2 块 × 2048 行 | 637 GF（FP8，约 400–500 TF/s），1.3–1.6 ms，1.1–1.4% | 不适用（FP8 LM 头） |
| 0.6B bf16 LoRA，recompute: false | 1 块（不自动分块） | 整个重算 1.27 TF，5.7–8.5 ms，4–7%（不重算时步时间短于 136 ms） | 同 reuse |
| 8B bf16 LoRA | 8 块 × 512 行 | 637 GF，2.9–4.2 ms，0.27–0.39% | 5.1 TF，23–34 ms，2.1–3.2% |
| 8B nvfp4 LoRA（LM 头 BF16） | 8 块 | 同上，0.48–0.72% | 23–34 ms，3.9–5.7% |
| W-0.6B-GRPO（压缩到约 1434 行） | 256 行一块 | 最后一块 154 行，48 GF，0.2–0.3 ms | 不适用（自定义 d_loss） |

forward_grad 一栏包含 reuse 已省下的那一块。

本机检查（没有 GPU）：`fork/patches/tests/native/test_lmhead_passes.py` 把头文件、真实的 `src/lmhead_passes.cpp` 与 `src/lmhead_dispatch.cpp`（CUDA runtime、Tensor、cuBLASLt 与 kernel 的声明用桩，交叉熵反向与 GEMM 由测试按模型实现并检查参数）与从源码中取出的上游 kernel（分块交叉熵的前向与反向、温度缩放、softcap、有序压缩、gather、scatter）编译成主机程序，按 dispatch 的步骤建模（GEMM 用固定求和顺序代替 cuBLASLt 的确定性）。在 1–4 块 × softcap 0/5 × 温度（无、全 1、混合）× 不压缩、上游压缩、T109 的定行压缩 × T108 开与关下，三个值给出相同的 d_xF、loss 和 logsumexp 比特；反向的 logits GEMM 数分别是块数、块数 − 1 和 0（forward_grad 的输入梯度 GEMM 全在前向）；可训练的 head、蒸馏、中间插入一次评估前向或第二次反向时退回重算；d_xF 与 float64 的参照相差小于最大分量的 2.5e-2。模型按三种时间表跑：`train_step_graphed`（eager 预热、整步捕获、重放）、全部 eager、执行器自己捕获反向 graph（之后前向 eager、反向重放）；后两种下 forward_grad 只做 reuse，比特与 recompute 相同。挂钩里每个 fork 调用的完整文本都钉住（模型用同样的参数调用同一批函数），每块是否复用由挂钩与模型共用的 `reused_chunk`、`reused_compact_chunk` 判断。本机做过的变异检查（每次植入一处错，测试都失败，20 处）：反向复用第 0 块、压缩时复用起点为 0 的块（在共用函数里和在挂钩里）、太小的捕获缓冲仍声称持有梯度、只拷贝一半的 d_xF、forward_grad 的 softcap 传 0（挂钩里和 dispatch 里）、dX GEMM 写到第 0 行、拷贝的日志与复用共用一个标志、恢复原来的前向（eager 也做 forward_grad 并在前向里分配）、把执行器的捕获当作整步捕获、不比较捕获 id、在已失效的捕获中分配缓冲、清计划的函数什么也不做、挂钩里去掉清计划或栈余量、每行余量少算。`fused_lm_head_loss.cpp`、`py_train.cpp`、`src/lmhead_passes.cpp`、`src/lmhead_dispatch.cpp` 用训练库的编译命令编译通过；GPU 上没有运行过。

在 RTX 5090 上测量（目录表 `fork/card/experiments.toml` 的 T107-*）：

1. 逐位：`examples/sft/qwen3/qwen3-lora-fp8.yaml`（Qwen3-0.6B，fp8-hybrid，2 块）与 `qwen3-lora-bf16.yaml` 加 `recompute: false`（1 块）各跑 50 步：`SUROGATE_FORK_LMHEAD_GRAD=recompute` 与不设，每步 loss 与梯度范数逐位相同；B 侧日志有 `the backward reuses the logits of the last forward chunk`。
2. forward_grad：`qwen3-lora-bf16.yaml`（0.6B，8 块）、`qwen3-lora-fp4.yaml`（nvfp4）与 8B 的 bf16，不设与 `=forward_grad`（CUDA graph 开着，走整步捕获）：逐位相同，日志先有预热步的 `the backward reuses the logits of the last forward chunk`、再有 `the backward copies the input gradient the forward computed`，没有 `the backward recomputes`。有一位不同时设 `SUROGATE_DEBUG_MATMUL_HEURISTICS=1` 看两次 dX GEMM 选的算法。
3. 速度：第 6 步起步时间的中位数，每侧 3 次；`nsys stats --report cuda_gpu_kern_sum` 中反向的 LM 头 GEMM 数应为块数 − 1（reuse）或 0（forward_grad）。省下的时间明显少于上表时，用 ncu 看这块 GEMM 实际的速率。
4. 显存：forward_grad 的峰值多出 B·T × C × 2 字节，reuse 不变。

与已有开关的组合：`use_cuda_graphs: false`（以及关掉 graph 的配置：QLoRA、offload、dispatch_pp、sequence_chunks 等）时 forward_grad 只做 reuse；T71（KD 尾桶）与蒸馏不复用；T10 的 tied head 在全参训练中有梯度，不复用；T92（cpu_training）是全参训练，不复用，LoRA 的 cpu_training 照常复用；T23 的 64 位下标不受影响；T35 的 FP8 缓存分层：前向与反向的 logits GEMM 用同一个 FP8 前向图像，复用照常；T109 压缩时复用最后一个压缩块，forward_grad 写压缩的行，由上游的 scatter 放回；T108 把全 1 的温度去掉之后，softcap 加温度的排除不再适用（没有温度了）。

## 温度为 1 的 pass 与训练前向的 accuracy（T108）

路线图 train-native #19（python-rl KL3）。rollout 默认 T = 1，但只要 rollout 带着温度，训练器就按 token 上传 1/t（`dsl_model_execution.cpp` 的 `upload_inv_temperature_scratch` 与 `grpo_native_upload_full`），于是每块有三遍 `scale_logits_rows`（前向一遍，反向在交叉熵前后各一遍），全是 `x * 1.0f`。`compute_accuracy` 在 LM 头的 DSL 模块里写死为 True（`embedding.py`），每次前向都跑一遍 argmax（`argmax_correct_kernel`），而 CorrectCount 只在 `execute_eval` 的 loss 规约里到达主机，训练前向的结果没有人读。

`SUROGATE_FORK_LMHEAD_SKIP_NOOP`（每个进程读一次）：不设或 `1` 两部分都开（默认）；`0` 恢复上游；其他值抛出 `std::invalid_argument`。

- 温度：两处上传在 `cudaMemcpyAsync` 之后各加一行，在主机上记下这次写入的设备区间里的值是否全是 1.0f（任何重叠的新上传替换旧记录，所以记录跟着设备内容走）。LM 头的前向与反向 dispatch 开一个作用域：读的区间落在全 1 的上传里、且没有 softcap 时，这次 dispatch 期间把 `mInvTemperatureGpu` 置空，返回时恢复；压缩路径在同一个作用域里。有 softcap 时保留：空的温度会让 softcap 融进交叉熵（FP32，不经过 BF16 的舍入），结果不同，这一种没有做。
- accuracy：请求没有 `reduce_loss_on_completion`（训练前向：SFT、GRPO、DPO）时五处调用都传空指针；评估保留。

数值：逐位相同。`surogate-common` 不用 `--use_fast_math` 编译（`csrc/CMakeLists.txt` 里它只在 Hopper 的 `sinfer_gqa_sm90` 上；构建的 `compile_commands.json` 中没有 fast-math 或 ftz，`scale_logits_rows_kernel` 的 SASS 是不带 `.FTZ` 的 `FMUL`），所以 `x * 1.0f` 对每个有限的 x（包括次正规数）都精确等于 x，BF16 值转 float 再转回也精确。于是 loss、梯度、logprob 和评估的 accuracy 都不变；只有 NaN 的 payload 可能不同，而这时 loss 已经是 NaN。

估计（按字节计算，未测量）：W-0.6B-GRPO（`examples/grpo/train.yaml`：2048 行，压缩到约 70% 的有效行，1434 行）每遍缩放读写 1434 × 151936 × 2 B = 436 MB，三遍 2.6 GB，按 1.6 TB/s 约 1.6 ms（256 行一块是 78 MB，刚写完时还在 96 MB 的 L2 里，实际可能更少）；argmax 读 436 MB，约 0.27 ms；合计约为一个学习器 micro-step（2048 token，按已发布的约 30k tok/s 约 68 ms）的 2.9%。SFT（D0.6，4096 行，没有温度）只省 argmax：1.24 GB，约 0.75 ms / 136 ms，0.55%，是上限。

accuracy 的 argmax 单独算在每个负载里都低于 1%（SFT 0.55% 是上限；GRPO 0.27 ms / 68 ms，约 0.4%），按本批的规则不该单独做。它保留在 T108 里，因为它与温度部分共用同一个开关和同一处判断（`want_accuracy`），不增加要量的路径；`SUROGATE_FORK_LMHEAD_SKIP_NOOP=0` 把两部分一起恢复成上游。卡上量不出它的收益时，可以把这一部分删掉（五处 `fork_accuracy` 换回 `op.attrs.compute_accuracy`），温度部分不受影响。

本机检查：同一个测试（见 T107）检查上传记录（区间内的窗口、越过末尾、重叠的上传、0.99999994、NaN）、作用域、accuracy 规则的全部输入组合，以及模型中全 1 温度在开关开与关时比特相同、每块的缩放从 3 遍变成 0 遍。

在 RTX 5090 上测量：

1. SFT（`qwen3-lora-bf16.yaml`，50 步）：`SUROGATE_FORK_LMHEAD_SKIP_NOOP=0` 与 `=1`，每步 loss、梯度范数与评估 loss 逐位相同；nsys 中训练前向没有 `argmax_correct_kernel`，评估中仍有。
2. GRPO（W-0.6B-GRPO 的三个配置，`surogate grpo-colocate`）：两种设置各 30 步，读周期与训练阶段的 `train/duration_ms`；nsys 中训练阶段的 `scale_logits_rows_kernel` 与 `argmax_correct_kernel` 次数在 `=1` 时为 0。逐位：GRPO 负载没有自动的输出比较，用同一批 rollout 人工比较：固定种子跑第 1 步，比较 `forward_for_grpo` 返回的 logprob 与梯度范数。

## SFT 的 LM 头行压缩保留 CUDA graph（T109）

路线图 train-native #18、python-rl R21。上游的 `lmhead_drop_ignored_rows` 跳过 target 为 −100 的行（提示 token）的 LM 头 GEMM 与交叉熵，但在前向中途把有效行数读回主机（一次 stream 同步），所以 SFT 打开它时会关掉 CUDA graph（`sft_config.py`），默认就不压缩。主机在启动 graph 之前就有每个 micro-step 的 targets（锁页内存）。

`SUROGATE_FORK_LMHEAD_COMPACT=graph_safe`（默认不设或 `off`：上游）与 `lmhead_drop_ignored_rows: true` 一起用；`SUROGATE_FORK_LMHEAD_COMPACT_GRANULE`（默认 256 行）、`SUROGATE_FORK_LMHEAD_COMPACT_ROWS`（默认 0：按数据；> 0：固定行数）。

- `sft_config.py`：关掉 graph 的那个条件多问一句 `surogate/_fork/lmhead_compact.py`，`graph_safe` 时 graph 保持打开并打印一行。
- `py_train.cpp` 的 `train_step_graphed` 在决定是否捕获之前调用一次 `plan_graph_step_tensors`：数每个 micro-step 的有效 targets（graph 中的 H2D 拷贝读的就是这些锁页缓冲），把最大的数按粒度向上取整（至少一个粒度，至多 B·T）；graph 已经捕获、而这一步需要更多行时重新捕获（`gs.reset_capture()`）。没有设 `lmhead_drop_ignored_rows`，或捕获时 LM 头没有走压缩路径（隐藏状态或权重不是 BF16）时，graph 本来就跑全部行，不计划也不重新捕获（2026-12-24 之前这两种情况每一步都重新捕获）。行数只增不减，每次计划捕获打印一行 `[fork lmhead] SUROGATE_FORK_LMHEAD_COMPACT=graph_safe: capture with M of B·T LM-head rows (…)`。
- 捕获中的压缩前向保留上游的有序压缩 `compact_valid_indices`，用 `pad_compact_indices`（`fork/native/src/lmhead_passes.cu`，一个 1024 线程的 block）代替读回：有效行之后到 M 为止的槽位都指向第一个 target 为 −100 的行，它的 loss 不动、梯度行为零，上游的 scatter 本来就把它清零；前向与反向 gather xF 之后，`zero_pad_rows_bf16` 把这些槽位的隐藏状态置零（FP8 LM 头按块取 amax，不让它们参与）。之后的一切都按 M 行运行。没有计划的捕获（评估、执行器内部的 graph）用全部 B·T 行，不会溢出。
- 一次启动的有效行多于 M（主机的计数与设备不一致；只要 graph 拷贝的就是主机数过的 targets，就不会发生）时，kernel 设置一个映射的锁页标志，下一次 `plan_graph_step` 抛出 `std::runtime_error`。
- 栈：预热步之后栈只收缩一次（高水位加 `SUROGATE_FULLSTEP_STACK_SHRINK_SAFETY_MB`，默认 512 MiB）。预热按这一步最大的有效行数跑压缩的 LM 头，之后的重新捕获不再预热，却可能用到 B·T 行。所以 `graph_safe` 加 `lmhead_drop_ignored_rows` 时收缩多留 (B·T − 预热的最大有效行数) × (6C + 16) 字节（每行：gather 的 BF16 隐藏行、至多 FP32 的压缩输入梯度、三个 4 字节的值），再加上一个分块里每行 V 大小的临时缓冲按 min(B·T, max_nano) − min(预热的最大有效行数, max_nano) 行计（max_nano = B·T / LMHeadChunks；同一时间只有一个分块的临时缓冲活着）：softcap 的 logits 副本每行 V × logits 的字节数，FP8 LM 头（fp8-hybrid、LMHeadChunks ≤ 1 时 lm_head 进了反向的 FP8 缓存）的 E5M2 dlogits 每行 V 字节。这两项由预热的压缩反向在分配时报告（`note_row_temporary`），所以只算这次运行真的用到的。第一版只算前一项，却称它为上限：FP8 头时每行 V 字节（V = 151936 时约是 6C + 16 = 6160 的 25 倍）没有算进去，预热有效行少、之后的捕获有效行多时可能从收缩后的栈里 OOM（按代码阅读，未在卡上运行）。现在两项合起来是压缩反向增长的上限，多留只会让栈少收缩一些。打印一行 `the stack keeps N MiB more after the warmup`。例：0.6B（C 1024）4096 行、第一步 30% 有效时约 17 MiB；8B（C 4096）4096 行时约 67 MiB，32768 行时约 538 MiB。
- 行计划按 run state 的地址记，`train_step_graphed` 新建整步 graph 状态时清掉这个地址上的计划：T93 的 `recompute: auto` 探测训练器在同一进程里按全部有效行计划过，真正的训练器的 run state 若恰好落在同一地址，不会从它的 B·T 行起步。

数值：与不压缩的 LM 头在容差内（GEMM 的 M 不同，cuBLASLt 可能选别的算法），与上游的压缩一样。GRPO、DPO 自己关掉 graph，开关到不了那里；它们的配置先跑 `SFTConfig.__post_init__`，那里在 `graph_safe` 下会打印“CUDA graphs stay on”，随后关掉 graph 时再打印一行 `[lmhead_drop_ignored_rows]: GRPO turns CUDA graphs off, so SUROGATE_FORK_LMHEAD_COMPACT=graph_safe has no effect in this run`（DPO 同样），免得前一行误导。与 T107 组合：reuse 复用最后一个压缩块，forward_grad 写压缩的行；与 T108 无关。

估计（未测量，GEMM 速率同 T107，150–222 TF/s）：0.6B 每个 micro-step 的三个 LM 头 GEMM 是 3 × 2 × 4096 × 1024 × 151936 = 3.8 TF，约 17–25 ms / 136 ms；最大的 micro-step 有 75% 有效行（加上粒度取整）时省下四分之一的 GEMM 与交叉熵流量：3.1–4.7%；按路线图 GSM8K 类数据 34.6% 被忽略、且最大的 micro-step 也是 65% 时为 4.4–6.5%。8B：15.3 TF，69–102 ms / 1078 ms，1.6–3.3%。收益取决于最大的 micro-step，不是平均值；路线图的 Z12（数据中被忽略的 target 的比例）先要量。

本机检查：同一个测试（见 T107）检查行数规则、计划（只增不减、只在需要更多行时重新捕获、评估与没有计划的捕获用全部行、溢出标志抛出、开关关闭时什么也不做）、pad kernel（32、64、1024 线程；行数等于、多一行、多一个粒度、全部、少于有效行时标记溢出且不写）、zero kernel 的 16 字节与标量两条路径，以及模型中定行压缩与上游压缩比特相同（卡上 GEMM 的 M 不同，只在容差内）。nvcc 13.5、sm_120a：`pad_compact_indices_kernel` 22 个寄存器、`zero_pad_rows_kernel` 10 个，没有溢出，没有调用（`cuobjdump -sass`）。`fork/native/tests/test-fork-lmhead-passes.cu`（integration-tests 的 `[lmhead-passes]`，需要 GPU）在上游压缩之后运行两个 launcher，也在 CUDA graph 中捕获后换 targets 重放。

在 RTX 5090 上测量（`qwen3-lora-bf16.yaml` 的数据是 `OpenLLM-Ro/ro_gsm8k`，`type: auto`，提示 token 被忽略）：

1. 先量 Z12：B 侧日志的 capture 一行给出这一步最大的有效行数；`fork/card` 的 T109-06b-bf16 与 T109-8b-bf16 跑 50 步。
2. 正确性：loss 曲线在 5e-3 相对误差内；日志有 `CUDA graphs stay on`，没有 `disabling CUDA graphs (n_valid varies`；recapture 行的次数（只增不减，应只有几次）。
3. 速度：对照默认（不压缩、graph 开）与 T109-eager-06b（上游压缩、graph 关）。三者一起说明压缩省下的和关掉 graph 损失的各是多少；比默认慢时看 capture 一行的 M 是否接近 B·T。
4. GPU 测试：`csrc/build/integration-tests "[lmhead-passes]"`。

## 可训练 LM 头的权重梯度也在前向里算（T134）

做什么：全参训练（以及 T10 的 tied head）的 LM 头有梯度，T107 的 reuse 与 forward_grad 都不适用，反向把每一块的 logits GEMM 再算一遍（每块 2 × 块行数 × C × V flops）。`SUROGATE_FORK_LMHEAD_HEAD_DW=1` 让 forward_grad 也处理可训练的 head：前向在每块的交叉熵之后，除了 T107 已有的交叉熵反向（`d_loss = 1`）和输入梯度 GEMM，再算这一块的权重梯度 GEMM（`forward_weight_grad_chunk`，调用与反向循环里的 `matmul` 完全相同）；反向只把 d_xF 拷过来，不再有任何 LM 头的 GEMM。LM 头的四遍 GEMM（前向 logits、反向重算的 logits、dW、dX）少了重算那一遍。

为什么结果不变：上游的反向按 0..n−1 的顺序走各块（可训练的 head 不复用），每块的 dW 用 `accumulate = d_weight_accumulate || nano_step != 0` 累加到同一块梯度缓冲。前向也按 0..n−1 走，用同样的累加规则发出同样的调用，所以 dW 经历的 BF16（或 FP32）累加序列相同；tied head 的梯度缓冲下一个写入者是反向末尾的 embedding scatter，在两种做法里都排在所有 dW 之后。有两处上游的事实不成立，开关打开时把它们挪开：

- 上游在反向开头才开始 micro-step（`DslGradStore::start_micro_step`，micro-step 0 时 `zero_all`），那是在前向之后，会把前向写的 dW 清掉。开关打开时，整步捕获里 micro-step 0 的开始挪到前向的入口（`GraphExecutor::execute_forward`），反向不再重复。两点之间没有任何东西读写 base 梯度（前向的 op 只解析梯度张量；`mAccumulate`、`mMicroStep` 和块状态都只在反向里读），所以清零提前不改变任何一位，工作量也一样。
- 反向的累加标志来自 `mAccumulateTensors`，那是前向之后才按 `mAccumulate` 填的；前向改用请求的 `micro_step`（梯度既不流式、也不是块梯度时，`micro_step > 0` 正是 `mAccumulate`）。

前向一旦把 dW 加进去就无法撤回，所以之后任何配不上的情况都抛出 `std::logic_error`，而不是退回重算（那会把 dW 加两次）：反向写的是另一块梯度缓冲、累加标志不同、不在同一次捕获、d_xF 的 dtype 不同、蒸馏或自定义 d_loss、形状不同，或者同一次捕获里反向之前又来了一次 LM 头前向。捕获在前向与反向之间被放弃（捕获中的反向抛出了异常；`surogate/_fork/micro_batch_auto.py` 之后会在同一进程里重建训练器）时，那次捕获记下的东西一样也没有运行，所以下一次在别的捕获或 eager 里的 LM 头前向把这条记录丢掉并打印一次 `[fork lmhead] SUROGATE_FORK_LMHEAD_HEAD_DW=1: dropped the record of a captured forward whose capture ended before its backward (nothing it recorded ran)`，而不是让之后每次前向都抛出。

提前开始时前向的请求不带步数（`grad_accum_steps` 是默认的 1），`start_micro_step` 于是把 `mIsLastMicroStep` 设成真；反向在跳过自己的 `start_micro_step` 时用反向请求的步数把它改回上游会设的值（`DslGradStore::fork_set_last_micro_step`），所以从反向开始它与上游相同。前向期间它是真，上游这时是上一步最后一个 micro-step 留下的值，也是真（只有进程里第一步不同）；前向里没有任何代码读它。

适用范围：T107 forward_grad 的全部条件（`train_step_graphed` 的整步捕获、SFT 的常数 d_loss、没有逐 token 温度、没有 FP8 LM 头（fp8-hybrid 下除非设 `SUROGATE_DISABLE_FP8_LMHEAD=1`，见下）、之前跑过一次 eager 反向），另加：一张 GPU、梯度不流式也不 offload（`cpu_training` 不适用，保持上游）、不是只训 LoRA、不是 `SUROGATE_FULLSTEP_GRAPH_MODE=fwd`。分析里提到的 cpu_training 的 eager 门控没有做。

精确与否：按构造逐位相同，前提与 T107 相同（同一形状的 GEMM 结果可复现；dW 的输出缓冲是同一块，A 是同一 xF 的行，可能是持久化的副本，地址不同但对齐相同）。没有在 GPU 上确认。

内存：只有 T107 forward_grad 的 B·T × C × 2 字节缓冲（4096 行时 0.6B 8 MiB、1.7B 16 MiB）；head 的梯度缓冲本来就有。

开关：`SUROGATE_FORK_LMHEAD_HEAD_DW=1`，必须同时设 `SUROGATE_FORK_LMHEAD_GRAD=forward_grad`；不设或 `0` 为上游；`1` 而没有 forward_grad、`SUROGATE_FULLSTEP_GRAPH_MODE=fwd`、或其他值都抛出 `std::invalid_argument` 并写出变量名，在第一个前向请求时读一次。打开且第一次有前向加了 dW 时打印一行 `[fork lmhead] SUROGATE_FORK_LMHEAD_HEAD_DW=1: the forward adds the trainable head's weight gradient (micro-step 0 starts at the forward's entry)`。默认关闭，因为它挪动了上游 micro-step 0 的清零，要先在卡上量过。

估计（按 FLOP 计算，未测量；按标定的 176 TF/s）：省下的是 2 × V × C × T：

| 负载 | 省下的 FLOP（每 4096 token） | 时间 | 占步时间 |
|---|---|---|---|
| Qwen3-0.6B 全参 bf16（V·C = 155.6M） | 1.27e12 | 约 7.2 ms | 约 5.4%（133 ms） |
| Qwen3-1.7B 全参 bf16（V·C = 311.2M） | 2.55e12 | 约 14.5 ms | 约 4.6%（315 ms） |

8192 token 的行是两倍。fp8-hybrid recipe 下什么也省不下：`fp8_lm_head_enabled()` 只看 recipe（不看 FP8 权重缓存里有没有 head 的图像），对 fp8-hybrid 总是真，T107 的 forward_grad 因此不适用，T134 也就不适用，反向照常重算；除非同时设 `SUROGATE_DISABLE_FP8_LMHEAD=1`（那会让 head 的 GEMM 全用 BF16，本身就改变结果与速度，不在这里的估计之内）。

本机检查（没有 GPU）：`fork/patches/tests/native/test_lmhead_head_dw.py` 把真实的 `src/lmhead_passes.cpp` 与 `src/lmhead_dispatch.cpp` 和 T107 测试的桩编译成主机程序（GEMM 用固定求和顺序并记录每次调用），按上游顺序（反向开头清零、反向逐块重算 logits、dW、dX）和开关打开的顺序（前向入口清零、前向逐块 dW、反向拷贝）各跑一遍整步捕获：1–4 块 × GA 1–3 × 融合与分块交叉熵，tied head 的梯度（含每个反向之后的 embedding scatter）和 d_xF 逐位相同，dW 的调用序列（输出缓冲、该块的行、dlogits、M N K、模式、累加标志）相同，每块少一次 logits GEMM，反向没有 GEMM；上一步留下的梯度只能被 micro-step 0 的清零去掉。上面列的每种配不上的情况都抛出；提前开始只在 micro-step 0、训练前向、捕获中、一张卡、梯度不流式不 offload、非 LoRA 时发生；开关的非法值都抛出。numpy 的 BF16 模型说明顺序为什么要紧（同一顺序同样的位，T107 reuse 的“最后一块先算”顺序 20 次里至少 15 次不同）。pin 检查上游反向的块顺序、累加规则与 `matmul` 调用，以及两处挂钩的位置。本机变异检查：把前向的累加标志恒为真、去掉前向入口的清零，测试都失败。`fused_lm_head_loss.cpp`、`graph_executor.cpp`、`src/lmhead_passes.cpp`、`src/lmhead_dispatch.cpp` 用训练库的编译命令编译通过；GPU 上没有运行过。

在 RTX 5090 上检查（未验证；目录表 `fork/card/experiments.toml` 的 T134-*）：

```bash
# A：forward_grad（T107，可训练的 head 照常重算）；B：再加 T134。CUDA graph 开着（整步捕获），GA=4。
SUROGATE_FORK_LMHEAD_GRAD=forward_grad surogate sft examples/training/full-finetune.yaml   # A
SUROGATE_FORK_LMHEAD_GRAD=forward_grad SUROGATE_FORK_LMHEAD_HEAD_DW=1 surogate sft examples/training/full-finetune.yaml   # B
fork/dev card run --ids T134-fft-06b,T134-fft-17b   # 50 步，每侧 3 次
```

这份配置本身不能逐位复现：`gradient_dtype: fp32` 让参数梯度是 FP32，而 `d_embeddings` 是 BF16，`dispatch_embedding_backward` 于是走 `encoder_backward_atomic`，按 token 用 float `atomicAdd` 把行加进 tied head 的梯度；4096 行里有重复的 token，相加的顺序每次运行都可能不同，所以开关关着时两次 A 的范数和之后的 loss 也可能差几位（按代码判断，没有在 GPU 上看到）。目录表的比较因此是“在 A 与 A2 自身的差异之内”，它不能证明逐位相同。要查逐位相同，用把 `gradient_dtype` 改成 `bf16` 的配置副本（按代码看走确定性的 `encoder_backward`，固定种子）各跑一次 A 与 B 比较 loss 与范数；或者在 head 的反向之后、embedding scatter 之前比较 head 的 dW。

确认：在 `gradient_dtype: bf16` 的副本上每步 loss 与梯度范数逐位相同（先确认两次 A 自己逐位相同，否则这一条不能用），原配置上 B 与 A 的差别不超出两次 A 之间的差别；B 的日志有上面那一行和 `the backward copies the input gradient the forward computed`；预热步（eager，没有捕获）照常打印一次 `the backward recomputes (the head is trainable …)`，之后捕获的步才拷贝；没有 `dropped the record`；第 6 步起的步时间中位数短于 A，约为上表的量；`nsys stats --report cuda_gpu_kern_sum` 中反向不再有 LM 头的 GEMM，前向每块多一次 dW GEMM；显存峰值不变（在噪声之内）。否定：在两次 A 逐位相同的 `bf16` 副本上 B 有一位不同（先设 `SUROGATE_DEBUG_MATMUL_HEURISTICS=1` 看前向与反向的 dW GEMM 是否选了不同的算法；不同就要固定算法，否则关掉开关），出现 `std::logic_error`，或步时间不变短。

## 可训练权重的 FP8 图像（T135）

做什么：fp8-hybrid 下，块里的每个矩阵乘都要把 BF16 权重量化成 E4M3。冻结的权重（LoRA 的 base）由执行器的 FP8 权重缓存量化一次；可训练的权重（全参训练）被这两个缓存拒绝（`get_fp8_cached_weight(_transposed)` 对 `is_trainable` 返回空，因为缓存建好后从不失效），于是每次使用都重新量化：前向（以及重计算回放）里 `abs_max` + `quantize_with_abs_max`，dgrad 里再一次 `abs_max` + `quantize_with_abs_max`，然后 `transpose` 和一次 scale 拷贝（`fp8_hybrid_recipe.cpp`）。每个权重、每个 micro-step 要 6 次（重计算开着时 8 次）小 kernel，约 12（17）字节/参数的显存流量。`SUROGATE_FORK_FP8_TRAINABLE_CACHE=1` 让 `GraphExecutor` 在每个优化器步里只做一次：用同样的两个 kernel 写前向图像 (N, K)，再把它转置、拷贝 scale 得到 W^T (K, N)，写进 `mFP8WeightCache` / `mFP8WeightCacheT`（矩阵乘的分派本来就在那里查，只读 initialized 的条目）。每步每个权重 4 次 kernel，约 7 字节/参数。

为什么结果不变：权重的 scale 是 JIT 的（就是该权重自己的 amax，delayed scaling 只用于输入和梯度），两次写权重之间每次量化得到的字节和 scale 都相同。图像由同样的 kernel 从同一个权重值算出，W^T 正是 dgrad 每次自己做的“量化后转置、拷贝 scale”，所以 GEMM 读到的操作数和 scale 与上游逐字节相同，GEMM 的调用参数也相同。

什么时候重建（`fork/native/include/surogate_fork/fp8_trainable_images.h` 的 `Contract`）：只用主机端的决定，这样捕获的图（整步 graph、执行器自己的前向与反向 graph、评估的捕获）在 eager 运行做决定的地方记下重建，图重放不依赖主机状态。分析原计划的“每个张量一个版本号、优化器写完加一”做不到这一点：整步 graph 重放优化器和前向时不运行任何主机代码。

- 训练前向（保存激活、不是评估、不是解码）在 micro-step 0：两个图像都无条件重建。surogate 里所有写权重的地方（优化器更新与 work 副本的刷新、checkpoint 与权重导入、学习率为 0 的步）都发生在一步的最后一个反向之后、下一个 micro-step 0 之前，所以不需要版本号，也不会漏掉哪个写入者。
- 训练前向在 micro-step k > 0：在同一个累加窗口里（最后一个反向关闭窗口）沿用图像；窗口已关闭（比如上一步的请求带的 micro-step 数比实际跑的多，或一步只做了前向就被放弃）则重建两个图像。
- 其他前向（评估、打分、只前向的请求）：重建前向图像。它可能紧跟在一次写权重之后、中间没有训练前向；而且训练时捕获的执行器前向 graph 可能被重放给它，图里记着图像的地址。
- 不支持：在一个累加窗口中间（micro-step 0 的前向与最后一个反向之间）写权重；surogate 里没有这样的代码。

主流正在捕获时不分配任何图像。第一个需要图像的前向就在捕获中时（`SUROGATE_DSL_GRAPH_SKIP_WARMUP=1`，整步 graph 不做 eager 预热就捕获），这个图在整次运行里都保持上游的逐次量化，之后再分配图像只会给评估用，所以这时整次运行拒绝（打印一行 `not applied, the first forward that needs the images is being captured …`），不分配图像，之后的评估也不分配；结果与上游相同，没有收益。捕获之前有过一次 eager 的评估时，图像已经由它分配，捕获的训练步照常使用。流式的权重（`offload_master`、ZeRO-3、`cpu_training`）照上游规则不缓存。只缓存块的权重（`for_each_fp8_cacheable_weight` 枚举的、冻结时上游也会缓存的那些；不含 gate 的一半、跳过量化的层和 T113 释放的权重），所以 `find_cached_lm_head` 永远找不到可训练的 LM 头：分析里的第二项（N1i-5，可训练的 LM 头走 FP8）没有做，它改变数值，要先在卡上做 loss 曲线的 A/B，而且 LM 头的路径是 T107/T134 在改的。

适用范围：fp8-hybrid，一张 GPU。下列情况在第一个前向打印一行 `[fork T135] SUROGATE_FORK_FP8_TRAINABLE_CACHE=1: not applied, …` 并保持上游：不是 fp8-hybrid、多于一张 GPU（跨卡的权重刷新与主流上重建的先后没有核查）、没有可缓存的可训练 BF16 块权重（例如 LoRA）、第一个需要图像的前向在捕获中（见上）、图像放不下（空闲显存小于图像大小加上游 Auto 的余量 max(2 GiB, 卡的 10%)）。

精确与否：按构造逐位相同。没有在 GPU 上确认。前提：cuBLASLt 对同一形状、同一对齐（缓存分配与栈临时张量都按 256 字节以上对齐）选同一个算法。

内存：每个块参数多 2 字节常驻（前向图像与 W^T 各 1 字节）：Qwen3-0.6B（块参数 4.40 亿）约 0.88 GB，Qwen3-1.7B（14.1 亿）约 2.8 GB；逐次量化的栈临时张量不再需要，但那只是瞬时的。T93 的 `recompute: auto` 用这次运行的环境跑两个完整的探测步，会看到这些图像；放不下时它选重算开（而不是丢掉图像）。图像在第一个前向分配，显存检查只看得到那时已经分配的东西，看不到优化器状态：它在整步 graph 捕获之前（`prepare_optimizer_state_for_graph`，预热之后）或 eager 路径的第一次更新时才分配。普通 AdamW（`optimizer: adamw`，`examples/training/full-finetune.yaml` 的设置）是两个 FP32 状态，8 字节/参数：Qwen3-0.6B 约 4.8 GB，1.7B 约 13.8 GB，都比 32 GB 卡上 3.2 GB 的余量大；8-bit AdamW 约 2 字节/参数。所以检查通过之后仍可能在分配优化器状态时显存不足，而不是打印 `not applied`；这是这种情况下预期的失败方式，也是默认关闭的原因之一。按静态估计（未测量），1.7B 用普通 AdamW 时 A 已经常驻约 27.5 GB（BF16 work 3.4、FP32 master 6.9、BF16 梯度 3.4、AdamW 13.8），B 再加 2.8 GB 图像，加上激活多半放不下；所以卡上的 1.7B 一行用 8-bit AdamW（约 3.4 GB 状态）。

开关：`SUROGATE_FORK_FP8_TRAINABLE_CACHE=1`；不设、空或 `0` 为上游；其他值在第一个前向请求时抛出 `std::invalid_argument` 并写出变量名。打开且第一次由训练前向建好两个图像时打印一行 `[fork T135] SUROGATE_FORK_FP8_TRAINABLE_CACHE=1: FP8 images of N trainable block weights (forward and W^T, M MiB), rebuilt at every training micro-step 0`（训练之前的评估也会建前向图像，但不打印这一行）。默认关闭：多占显存，而且在前向多于优化器步的负载（GRPO 打分，每个非训练前向重建前向图像，约 5 字节/参数，与逐次量化相当）上可能不更快。

估计（按字节与 kernel 数，未测量；fp8-hybrid 全参，每 4096 token 的 micro-step）：

| 负载 | 逐次量化（每 micro-step） | 图像（每步，GA=4 时摊到每 micro-step） | 估计收益 |
|---|---|---|---|
| Qwen3-0.6B，重算关，GA=4 | 672 次 kernel，约 5.3 GB | 448 次 / 4，约 0.8 GB | 约 −2 到 −5 ms（约 1.5–4%，按约 118 ms 的 fp8 步） |
| Qwen3-1.7B，重算关，GA=4 | 672 次 kernel，约 16.9 GB | 448 次 / 4，约 2.5 GB | 约 −4 到 −12 ms（约 1.5–4.5%，按约 263 ms） |

（0.6B 与 1.7B 都是 28 层，每层 4 个参与 FP8 的块权重；字节按 12 字节/参数（逐次）与 7 字节/参数（每步）算。）单个块权重最多约 50 MB，能放进 96 MB 的 L2，第二次读和 GEMM 读的 FP8 图像多半命中 L2，所以实际的显存流量节省可能只有名义值的四分之一到一半，上表的范围已按这一点放宽。GA=1 时每步的重建不摊薄，节省约 5 字节/参数；重算开着（上游默认）时回放多一次前向量化，收益更大。

本机检查（没有 GPU）：`fork/patches/tests/native/test_fp8_trainable_images.py` 把真实的 `fp8_trainable_images.h` 编译成主机程序，按 `GraphExecutor` 的调用方式驱动它（每个前向请求之前调用重建决定，每个反向请求之后关闭窗口）。设备是一个可以捕获的主机模型：捕获时记下设备工作（图像重建、优化器更新、GEMM 读操作数），图启动时按当时的权重值重放。每一次 GEMM 读到的操作数（前向、重算回放、dgrad）都与上游逐次量化在那一刻从当前权重算出的操作数逐字节比较（含 scale），调用顺序包括：带梯度累加与重算的 eager 步、训练前与步之间的评估、学习率为 0 的步、步之间载入 checkpoint、比实际 micro-step 多的窗口、只做了前向就放弃的步、整步 graph（eager 预热、捕获、图内带优化器更新的重放、重放之间的评估）、在 micro-step 0 捕获并被后续 micro-step 和评估重放的执行器前向 graph、不预热直接捕获（捕获中不分配图像，整次运行在那里拒绝，之后的 eager 评估也不分配、不打印那一行）、先有 eager 评估再不预热捕获（捕获的训练步读图像）。对头文件做四种变异（micro-step 0 不重建、评估沿用旧图像、捕获中的第一次需要不拒绝、评估打印那一行），测试都失败。每步每个权重的 kernel 数从操作日志得出：上游 GA × (2 × (1 + 重算) + 4)，开关打开时 4。pin 检查上游逐次量化的调用、分派只读 initialized 的条目、上游缓存继续拒绝可训练权重、只枚举块权重，以及两处挂钩的位置。`fp8_trainable_images.cpp` 与 `graph_executor.cpp` 用训练库的编译命令编译通过；GPU 上没有运行过。

在 RTX 5090 上检查（未验证；目录表 `fork/card/experiments.toml` 的 T135-*）：

```bash
# A：上游；B：再加 T135。fp8-hybrid 全参，gradient_dtype bf16（tied embedding 的梯度走确定性的 encoder_backward），GA=4。
# 重算开（full-finetune.yaml 不设 recompute，默认开）：kernel 数按下面“重算开”的式子数；收益估计表是重算关的，只是下界。
# 0.6B 用配置里的普通 AdamW；1.7B 用 adamw_8bit（普通 AdamW 的 13.8 GB 状态加图像多半放不下，见“内存”）。
fork/dev card run --ids T135-fft-06b,T135-fft-17b   # 50 步，每侧 3 次
# 手动：nsys profile -o t135 surogate sft <配置>，然后
nsys stats --report cuda_gpu_kern_sum t135.nsys-rep | grep -E 'quantize_with_abs_max|abs_max|transpose'
```

确认：先确认两次 A 自己逐位相同；然后 B 每步的 loss 与梯度范数与 A 逐位相同；B 的日志有上面那一行，没有 `not applied`；`quantize_with_abs_max_kernel` 每步少 28 × 4 × (2 × GA − 1) 次（重算开时 28 × 4 × (3 × GA − 1)；输入与梯度的量化次数不变），`reduce_abs_max_kernel` 少同样的次数，`transpose_kernel` 少 28 × 4 × (GA − 1) 次；第 6 步起的步时间中位数短于 A；显存峰值多出约 2 字节/块参数（0.6B 约 0.9 GB，1.7B 约 2.8 GB），没有更多；峰值里包括第一个前向之后才分配的优化器状态，必须仍低于卡的容量。否定：在两次 A 逐位相同时 B 有一位不同（先设 `SUROGATE_DEBUG_MATMUL_HEURISTICS=1` 看 GEMM 的算法是否因图像地址而不同；不同就要固定算法，否则关掉开关），评估 loss 与 A 不同，B 显存不足而 A 不会，或步时间不变短。

## 反向的 wgrad 放到第二条流（T147）

做什么：一个线性层的反向是一条流上先后两个 GEMM：dgrad dX = dY W 与 wgrad dW = X^T dY。两者互不读对方的结果。在 4096 token 的 micro-step 上，块里的 GEMM 多数在 170 个 SM 上以不满的最后一波结束；开关打开后，wgrad 这一半放到第二条流（“lane”）上，与 dgrad 并行，让它的 CTA 填进 dgrad 的尾波（反过来也一样）。fp8-hybrid 下随 wgrad 一起过去的还有它的准备工作：激活的量化转置（`quantize_and_transpose_with_abs_max`，没有前向 amax 时先 `abs_max`）、E5M2 dY 的转置与 scale 拷贝、bias 的归约；它们是延迟受限的小 kernel，现在与 dgrad 的权重量化和 GEMM 重叠。覆盖三处：`Recipe::backward_matmul`（BF16 配方用的默认反向）、`FP8HybridRecipe::backward_matmul` 的 FP8 路径与它的 BF16 回退（不量化的层）。

协议（`fork/native/include/surogate_fork/wgrad_lane.h` 的 `BasicPair`，每次要算 dW 的调用一个）：构造时在调用方的流上记录 fork 事件（fp8-hybrid 在 E5M2 量化 dY 之后，两半都读它），lane 等这个事件；wgrad 一半在 lane 上、用 lane 自己的 cuBLASLt 工作区；dgrad 一半在栈上的临时张量（`weight_e4m3`、`weight_tp` 与各自的 stats）由 `hold()` 留到 join 之后再释放，因为栈是严格 LIFO、在主机上释放，提前释放的临时张量会被 wgrad 一半紧接着分配到同一段字节上，而 dgrad 的 GEMM 可能还在读；函数末尾 `join()` 在 lane 上记录 join 事件、调用方的流等它，再按顺序释放留下的临时张量。所以调用返回时，调用方的流排在两半之后，与上游串行的顺序留下的状态一样：之后的激活反向、LoRA、反向 hook 与逐层归约、优化器都看到同样的东西。CUDA 图捕获时这两个事件变成图里的边（lane 在 fork 处加入捕获、在 join 处离开），所以捕获与即时运行发出同样的工作，T31/T117 等逐层图也一样。

为什么结果不变：每个 kernel 的输入、算法与 beta 都与上游相同；lane 的工作区与运行状态的 `CuBlasWorkspace` 一样大，所以 cuBLASLt 启发式的最大工作区偏好与 fork 的 autotune 键（含工作区 MiB 数）都不变，选到同一个算法；两个并发的 GEMM 不共用 split-K 的工作区；每个 dW 每次调用只有一个写者，按上游的调用顺序（第二个 micro-step 的累加在第一个之后）。dgrad 一半不读 wgrad 一半写的东西，反过来也一样（如果 dX 与 X、dY 或 dW 重叠，上游串行的顺序本身就已经错了）。按构造逐位相同；没有在 GPU 上确认。

没有做的：分析里的“整层解耦”（wgrad 落后一层、只在优化器之前 join 一次）和 rmsnorm/qk-norm 的 dweight 归约挪到 lane。两者都要知道 dY 与保存的激活在下一层里何时被覆盖（激活梯度的缓冲按层复用、重算会就地写回激活），也就是一个按缓冲的生命周期分析和支持流的栈分配器；没有它，延后 join 是静默的数据竞争。这里只做每次调用内的成对并行，收益按分析里成对的那一档估计。多卡的即时路径不受影响：每次调用返回前已经 join，`reduce_layer_grads` 读到的 dW 已经算完。

内存：每个运行状态多一个 cuBLASLt 工作区（与上游的同样大：sm_120 上 128 MiB，其他 32 MiB，或 `SUROGATE_CUBLAS_WS_MB`），由运行状态的分配器分配、计入显存统计。BF16 的栈不变。fp8-hybrid 的栈峰值可能变高：wgrad 的临时张量（`activation_tp` K·M 字节、`grad_tp` N·M 字节）与 dgrad 留下的临时张量同时存在。留下的是：逐次量化时 `weight_e4m3` 与 `weight_tp`，共 2·N·K 字节；用 (N, K) 的 FP8 缓存或 FP8 权重（仍要转置）时只有 `weight_tp`，N·K 字节；用 W^T 的 FP8 缓存时什么都不留，栈峰值不变。上游的峰值是 max(留下的, K·M+N·M)，lane 下是两者之和，所以每次调用多 min(留下的, K·M+N·M) 字节。4096 token、逐次量化（T135 关闭时默认的 fp8-hybrid 全参）下最大的一次是融合的 gate_up（`matmul_swiglu` 的 N 是两倍的中间维）：Qwen3-0.6B 的 N=6144、K=1024，约 12 MiB；1.7B 的 N=12288、K=2048，约 48 MiB（两者的 K·M+N·M 都更大）。0.6B 的 qkv 约 8 MiB、down 约 6 MiB。按源码的形状与分配顺序计算，未测量；栈在开着开关的预热之后按高水位收缩时会量到它。

开关：`SUROGATE_FORK_BWD_WGRAD_STREAM=1`；不设、空或 `0` 为上游；其他值在第一个运行状态构造时（训练开始之前）抛出 `std::invalid_argument` 并写出变量名；每个进程读一次。打开时每个进程打印一行 `[fork T147] SUROGATE_FORK_BWD_WGRAD_STREAM=1: weight gradients of the BF16 and FP8-hybrid matmul backward on a second stream beside dgrad; second cuBLASLt workspace N MiB per run state`。关着时每次 `backward_matmul` 只多一次原子读（没有 lane），发出的工作与上游相同。默认关闭：两个共处的 GEMM 会互相抢 L2 与显存带宽，cuBLASLt 对 CTA 少的 wgrad 可能已经选了 split-K，即时运行每次调用还多四个 CUDA API 调用（约 8 µs 主机时间），每次调用还在设备上多两个跨流依赖（见下面的估计），所以可能不更快，要实测。

估计（未测量；每 4096 token 的 micro-step，按分析的 CTA 列表调度模拟，并按复核的修正：波内速率约 200 TF，176 TF 的拟合里波的损失约 12%，成对并行收回其中 31%（0.6B）或 59%（1.7B）；再减去跨流依赖的设备延迟）。每次调用在 fork 与 join 处各多一个跨流依赖（即时运行是事件等待，图里是每个菱形多两条边）：join 之后主流上的下一个 kernel 要等另一条流上的 kernel，而不是紧跟在同一条流上。0.6B 与 1.7B 都是 28 层 × 4 次调用（qkv、o、经过 `matmul_swiglu` 的 gate_up、down）= 112 对，每个 micro-step 约 224 个依赖；按每个约 1–5 µs（没有测量，是常见的跨流事件解析时间）算是约 0.2–1.1 ms，下表已经减去。CUDA 图默认打开（`use_cuda_graphs=True`），主机时间大多被藏住，这部分设备延迟仍在。0.6B BF16 每对只有约 13–27 µs 的收益，所以它的下限可能是零：

| 负载 | 反向 GEMM 时间（176 TF） | 估计收益 |
|---|---|---|
| Qwen3-0.6B，BF16 | 约 41 ms | 约 0 到 −3 ms（约 0–2%；依赖延迟可能吃掉大部分） |
| Qwen3-1.7B，BF16 | 约 131 ms | 约 −4 到 −10 ms（约 1.5–3%） |
| Qwen3-0.6B，fp8-hybrid | GEMM 短 2–3 倍，尾波占比更大 | 约 −1 到 −5 ms（含 wgrad 的量化转置 2–4 ms 中重叠的部分） |
| Qwen3-1.7B，fp8-hybrid | | 约 −5 到 −14 ms（量化转置 4–7 ms 中重叠的部分） |

上限不可靠：模拟假定每个 SM 一个 128×128 的 CTA、CTA 时间与 K 成正比、没有 split-K，真实的 tile 形状要等卡上 `SUROGATE_DEBUG_MATMUL_HEURISTICS=1` 的日志；共处的 kernel 只会让收益更小。

本机检查（没有 GPU）：`fork/patches/tests/native/test_wgrad_lane.py` 构建 `fork/native/tests/host/wgrad_lane_check.cpp`：它把真实的 `wgrad_lane.h` 与从源码截出的 `Recipe::backward_matmul`、`FP8HybridRecipe::backward_matmul` 编译成主机程序，在一个设备模型上运行：流与事件用向量时钟（`cudaEventRecord`/`cudaStreamWaitEvent` 的语义），每个 kernel 记下读写的字节范围（操作数、Stats、工作区），栈是上游的严格 LIFO 栈、放在假地址上。调用顺序是真实的：两层的 down、gate_up、o、qkv 反向，每次调用前后有分派器自己的临时张量，两个 micro-step（第二个累加进 dW），E5M2 缓冲按投影种类共用，最后一个读全部 dW 的主流 op；BF16、FP8 的四种权重来源（逐次量化、(N, K) 缓存、W^T 缓存、FP8 权重）× 有无前向 amax × 有无 bias、FP8 的 BF16 回退、LoRA 冻结权重、lane 属于别的流。检查：任何构建都没有数据竞争；有 lane 时每次调用的 wgrad GEMM（FP8 还有量化转置）都与 dgrad GEMM 不排序（重叠存在）；每次读到的生产者（kernel、张量、调用）都与上游的顺序相同；没有 lane 时整个记录（流、kernel、地址）与上游逐项相同；栈的峰值：上游每次调用是 max(D, W)（D、W 是 dgrad 与 wgrad 两段的临时张量），有 lane 时正好是 D + W，只在逐次量化、(N, K) 缓存与 FP8 权重下变高、W^T 缓存下不变；`test_the_stated_stack_peak_is_the_largest_call` 再按 Qwen3 的形状算出上面写的 12 MiB 与 48 MiB。上游的文本由测试从 fork 的文本删去 T147 的行得到。四个植入的错误各让检查报告数据竞争：join 不等待、lane 不等 fork、两半共用工作区、dgrad 的临时张量在 join 之前释放。

在 RTX 5090 上检查（未验证；目录表 `fork/card/experiments.toml` 的 T147-*）：

```bash
# GPU 用例：BF16 与 FP8 反向在有无 lane、即时与图重放（含 dW 累加）下逐位相同
csrc/build/integration-tests '[wgrad_lane]'
# A：上游；B：再加 T147。全参，GA=4；1.7B 用 adamw_8bit。
fork/dev card run --ids T147-bf16-06b,T147-bf16-17b,T147-fp8-06b,T147-fp8-17b   # 50 步，每侧 3 次
# 手动看重叠：
SUROGATE_FORK_BWD_WGRAD_STREAM=1 nsys profile --cuda-graph-trace=node -o t147 surogate sft <配置>
# 同时读 dgrad 或 wgrad 结束（取较晚的）到主流上下一个 kernel 开始的间隔，与 A 里 wgrad 结束到下一个 kernel 的间隔比较
SUROGATE_DEBUG_MATMUL_HEURISTICS=1 surogate sft <配置> 2>&1 | grep MATMUL-HEUR   # 真实的 tile 与 split-K
```

确认：`[wgrad_lane]` 通过；两次 A 自己逐位相同，B 每步的 loss 与梯度范数与 A 逐位相同；B 的日志有上面那一行；nsys 里同一层的 dgrad 与 wgrad 在时间上重叠，join 之后主流上下一个 kernel 的等待比 A 多出的部分（跨流依赖的延迟，乘以每步约 224 个依赖）小于重叠收回的时间；第 6 步起的步时间中位数短于 A；显存峰值多出一个工作区（fp8-hybrid 再加上面的栈增量），不更多。否定：B 与 A 有一位不同（先用 `SUROGATE_DEBUG_MATMUL_HEURISTICS=1` 比较两侧 wgrad 的算法与 split-K 数；不同就说明工作区大小以外还有东西影响算法选择）；步时间不变短或变长（共处的 GEMM 互相减速，或 split-K 已经填满了尾波），否定这里的估计；fp8-hybrid 下 B 栈不够而 A 不会。

## 长行与打包行上的训练注意力（ledger T115、T116、T117）

路线图 train-native #5、#24、#26、#31 与 python-rl R24、R32。三个开关都只改 FlashAttention-2 varlen（`flash_varlen` 后端）与重计算回放中的注意力；没有一个在 GPU 上运行过，下面的数字除注明“本机”的以外都是按代码与字节、FLOP 的估计。

| 开关 | 默认 | 类别 | 作用 |
|---|---|---|---|
| `SUROGATE_FORK_FLASH_DQ_INTGRID=1\|auto`（T115） | 关 | 容差（dQ 换了求和方式；对运行、打包、网格逐位不变） | 确定性反向在满网格上用整数原子累加 dQ |
| `SUROGATE_FORK_DOCMASK_ROW_BOUND=0`（T116） | 开（`0` 恢复上游） | 逐位相同 | cap-and-pad 捕获时 max_seqlen 用行长 T 而不是 B·T |
| `SUROGATE_FORK_KEEP_ATTENTION=<最小行长>\|auto`（T117，auto = 8192） | 关 | 逐位相同（在重计算的约定之内，见下） | 回放直接用前向保留的注意力输出与 LSE |

### 整数网格 dQ（T115）

上游的确定性反向（训练的默认）给 S 个 split 各一份完整的 fp32 dQ 副本，再按顺序相加；S = clamp(⌈170 / (行数 × Hq)⌉, 1, min(4, ⌊512 MiB / 一份副本⌋))（`attention_backend.h`），只取决于稠密几何，所以一个文档单独放与和别的文档打包得到相同的位。代价在长行上：一行 32768 token、Hq 16、Hs 128 时一份副本 (32768 + 128) × 16 × 128 × 4 B = 257 MiB，S = 1，网格是 S × 文档数 × Hq。路线图的 24k+8k 行因此只有 1 × 2 × 16 = 32 个线程块，8k 的文档做完以后只剩 16 个在 170 个 SM 上运行（Hq 32 时 32 个）；16k 的行 S = 3，48 个。

`flash_varlen_intgrid` 后端（优先级比 `flash_varlen` 高 1；开关不设时 `supports()` 拒绝，注册表选的就是以前的后端）在 FA2 自己的满网格上运行它的序列并行 kernel：每 64 个 key 一个线程块，24k+8k 行是 384 × 2 × 16 = 12288 个（其中 (384 + 128) × 16 = 8192 个有 key）。kernel 来自 configure 时写进构建目录的 `flash_bwd_kernel.h` 副本（`fork/native/cmake/flash_intgrid.cmake`），唯一的改动是 dQ 收尾的 fp32 `atomicAdd` 循环改为调用 `fork_intgrid_red`：每个 key 块的 fp32 部分和 x 乘以本行的 2^e 后按就近舍入取整，用 int32 原子加。整数加法满足结合律，所以结果与加的顺序无关：每次运行、任何打包、任何网格大小和 SM 数都是同一组位。一次调用的五步（`fork/native/src/flash_intgrid/flash_intgrid_bwd.cuh`）：清零每个文档每个 K/V 头的最大值；`kv_bound` 求 max |K| 与 max ‖V‖²（无符号最大值作用于非负浮点数的位，与顺序无关）；`row_scale` 求每行每头的 ‖dO‖² 与 2^e，Q 或前向的 LSE 不是有限数时为 NaN；FA2 自己的 `dot_do_o`（带 `Clear_dQaccum`，正好清零主 kernel 要加的那些 tile，所以不再需要 dQ 累加器的 memset）；主 kernel；`convert` 把整数和乘 2^-e 与 softmax 缩放写成 bf16。dK/dV 的代码与 split 路径相同，GQA 的归约是上游的 `reduce_scatter_dkv`。

FA2 的 dQ 累加器里一个 tile 是**打乱**存放的：收尾把线程片段的第 i 个元素 acc_dq(i)（MMA C 布局的坐标）加到 tdQgdQaccum(i)（8 × 32 线程、每线程一个值的原子复制布局的坐标），两者对几乎每个元素都不是同一个位置（hdim 128 的 8192 个元素里 8128 个），FA2 的 `convert_dQ` 按原子复制布局读、按 MMA 布局放回来还原。`fork/native/src/flash_intgrid/flash_intgrid_tile.h` 给出这两个坐标，kernel 与主机检查共用：收尾按值自己的 MMA 行取 2^e，地址仍是 FA2 的；`convert` 每个线程块用 kernel traits 的线程数，按原子复制布局读、按值的行缩放、经共享内存按行写出。**这个后端的第一版把累加器当作按行存放**：比例按地址行取，转换按行读，所以 dQ 的元素被放到别的行与列，比例也作用在别的行的部分和上（dO 为零的行 e = 126，收到别的行的部分和就饱和）；那一版的 dQ 是错的，在卡上 `[flash-intgrid]` 会失败。修正后由下面的 tile 检查用 FA2 真实的 kernel traits 逐元素核对。

整块清零 `d_qkv` 只在不在捕获中的调用、而且文档覆盖全部 B·T 行时（稠密合成，或主机上的 cu_seqlens 从 0 到 B·T）才省掉：这时 Q、K、V 的每个元素都会被写到（路线图 #31 的前一半，只在这个后端里做）。捕获中照上游清零：cap-and-pad 的捕获里文档多于 cap 时，cap 之后的文档被丢掉而 total_doc_tokens 仍是 B·T（`graph_executor.cpp` 的 `set_doc_masking`，OverflowInCapture），而且那时主机上的 cu_seqlens 不是这个 micro-step 的切片。head dim 只接受 kernel 单元的 tile 宽度等于累加器行宽（`rounded_head_dim`）的：收尾不加谓词地写满 kBlockM × kHeadDim 的 tile，行宽更窄（Hs ≤ 32 是 32，136–192 是 192，FA2 自己用 hdim 32 或 192 的 kernel）就会写进下一个头的列，所以这些 head dim 交给上游。

**界与溢出**（`fork/native/include/surogate_fork/flash_intgrid_arith.h` 写出推导）：设 a = ‖dO_i‖、b = 文档内 max ‖V_j‖、c = 文档内 max |K_jd|，一行所有部分和的绝对值之和不超过 (1 + 2^-8)·Σ_j P_ij(|dP_ij| + |D_i|)·c ≤ 2.04·abc（精确算术下最大是 abc：P 加权的平均绝对偏差）。界取 4abc，e 只由 a²、b²、c 的指数位按整数算出（主机与设备逐位一致，与舍入模式无关），使 2^e·4abc < 2^30，于是每次加的值不超过 2^30/1.96，C 个 key 块的和不超过 2^30/1.96 + C/2 < 2^31：按构造不会溢出。整数和与这些 fp32 部分和的精确和相差不超过 C/2 个网格步，即 C·abc·2^-26；C = 512（32k 个 key，kBlockN 64）时是 abc·2^-17，小于被替换的 fp32 原子和的最坏情况 (C − 1)·2^-24·Σ|x|。hdim 256 的 kBlockN 是 32，所以 32k 个 key 时 C = 1024，64k 时 2048。这只是和 fp32 和的最坏情况比；实际误差见下面“长文档”一条。dO、K、V、Q 或 LSE 中有 NaN/Inf 的行、界超过 2^156 的行写 NaN（fp32 路径同样得到 NaN 或 Inf）。

本机（`fork/patches/tests/native/test_flash_intgrid.py` 编译运行 `fork/native/tests/host/flash_intgrid_check.cpp`，按 FA2 的分解在 CPU 上模拟一个文档一个头的 dQ，4 个随机问题的全部行、一个 16384 token 文档的 4 行（C 到 256），加一个构造的最坏情况）：

- 构造的最坏行（P 均匀、dP = ±ab、K 的符号与 dS 一致）用掉 2^30 的 0.094，达到 1.003·abc（推导允许 2.04，界取 4）；没有任何一次加超出 int32。
- 整数和与部分和精确和之差最多是 C/2 个网格步（比值 1.000）；转换后的值（kernel 的公式 `convert_value`）与“精确部分和 × softmax 缩放”之差不超过 C/2 个网格步加它自己的 fp32 舍入（比值 1.000）。约束整数路径输出的是这一项：在转换前把整数和改动 ±64 个网格步，这项检查就失败（测试里有这个植入的错误）；只看对 fp64 的误差时改动 1024 步也看不出来。
- 随机打乱加的顺序：整数和从不变化，fp32 和在约三分之一的打乱中变化（215680 个元素各打乱 3 次，共 647040 次中 217049 次）。
- 网格是绝对的（步长约 abc·2^-26 量级），K 有离群值时 c 很大，行里小的元素就只占很少的网格步：bf16 的 dQ 与“精确部分和的 bf16”在 215680 个元素中 185774 个相同、13186 个差一个 ulp、16720 个差得更多（几乎都在 0.2% 的 K 元素放大 30 倍的两个问题里），按顺序的 fp32 和只有 1 个差得更多。
- 对 fp64 参照（同样的 bf16 输入，没有任何舍入）：最差一行的 max|dQ − 参照| / abc，整数网格与按顺序的 fp32 和都是 2.34e-4；所有元素的平均 |dQ − 参照| 是 2.229e-7 对 2.224e-7（比值 1.0019）。误差由两者共有的部分（D_i 中 bf16 的 O、bf16 的 dS）决定，所以这项比较分辨不出网格的对错；它只说明在这些问题上（至多 1100 token，加上 16384 token、D = 64 文档的 4 行，C ≤ 256）网格多出的误差远小于 FA2 自己的舍入。长文档上不是这样，见下一条。
- 长文档（同一个检查的第 7 部分，测量而不是通过与否的检查，测试读这些行）：网格步长是绝对的，跟着 abc 走（c 是整个文档、所有 head dim 上最大的 |K|），而不是这一行 dQ 的大小。注意力分散时真实的元素按 1/√L 变小，K 有离群通道时 c 远大于典型的 |K|，于是 C 次加法的舍入成了主要误差。一个文档最后 4 行、K 的两个通道放大 20 倍（Qwen 式 K 的 RoPE/bias 通道）时，平均 |dQ − fp64 参照| 与按顺序的 fp32 和之比：hdim 128 时 4k token 为 1.08，16k 为 1.53，32k 为 3.52（平均 |dQ| 的 0.75%，fp32 和 0.21%），64k 为 8.25（1.7% 对 0.20%）；hdim 256（kBlockN 32，同样长度加法次数翻倍，64k 时 C = 2048）时 16k 为 4.29（0.92% 对 0.21%），32k 为 7.70，64k 为 17.9（3.9% 对 0.22%）；32k、hdim 128 没有离群通道时为 1.05。误差同时随长度和 head dim 变大：同样 16k，hdim 256 的模型（如 Gemma）约是 hdim 128 的 3 倍。不会溢出由第 1 部分的界保证；这些情况下量到的最大 |整数和| 不到 2^31 的 4.1e-5（检查打印 `largest |int sum| … of 2^31`）。命令：`fork/patches/tests/native/test_flash_intgrid.py::test_host_check_against_fp64_oracle`（g++ 编译运行检查，读 `long document …` 行）。这是主机上的模拟，不是卡上的结果。`auto` 正好在长行上选这个后端，所以长文档、注意力分散、K 有离群通道时，dQ 的误差是 split 路径的数倍；在卡上测过之前，长行上的 `auto` 与 `1` 只当作“换了精度的实验”看待。把累加器换成 int64（误差与 L、离群比都无关，代价是累加器加倍）或按列取 c（只去掉离群通道的那部分）都没有做。
- tile 检查（`fork/native/tests/host/flash_intgrid_tile_check.cpp`，用取回的 FA2 与 CUTLASS 头文件在主机上实例化八个单元的 kernel traits）：对 block 里每个线程、片段里每个元素运行收尾（按值的 MMA 行缩放、加到 FA2 的地址，两个头中的第二个，最后一个 tile 不满）与转换，四种 head dim 的每个 dQ 元素都与逐元素的直接计算逐位相同，两种划分都恰好覆盖 tile 一次；第一版的映射在 hdim 64/96/128/256 上分别错 11178/11424、17564/17952、24011/24480、49625/50592 个元素，并有超出 int32 范围的加。

**机器码**（本机，nvcc 13.5，`-gencode arch=compute_120a,code=sm_120a -O3`，`ptxas -v` 与 `cuobjdump -sass`，与 FA2 自己的同 traits kernel 对照编译；修正后的版本）：八个 head-dim 单元都编译通过。主 kernel 的 fp32 `REDG.E.ADD.F32.FTZ.RN.STRONG.GPU` 全部变成 int32 的 `REDG.E.ADD.STRONG.GPU`（hdim 128：32 条），没有调用。按 MMA 坐标取比例后一个线程只有 2 × MMA_M 个不同的行：片段不超过 32 个元素（hdim 64、96、128）时所有比例在第一次原子加之前读（原子加对编译器可能与比例别名，读在中间就每个元素重读一次），hdim 128 的主 kernel 是 46 条 `LDG`，FA2 的同 traits kernel 是 42 条；hdim 256 的 64 个元素在每次加之前读（提前读时 ptxas 溢出 36 字节）。寄存器 253–255 个（FA2 的同 traits kernel：hdim 128 为 254）。溢出：hdim 64、128 的各变体与 hdim 96 local 都是 0 字节；hdim 96 causal 一个变体 4 字节；hdim 256 causal 0 与 8 字节、local 8 与 12 字节；FA2 自己的 hdim 256 kernel 在同样的编译下溢出 32–52 字节（四个变体中三个）。转换 kernel：40–88 个寄存器、8–32 KB 共享内存、没有溢出。每个单元在这台 4 核、负载很高的机器上编译约 35–45 s。

**估计（未测量）**：24k+8k 行（Qwen3-0.6B 的头，Hq 16、Hs 128）的注意力反向约 6.87e12 FLOP（前向 2·Hs·Hq·ΣL² = 2.75e12 的 2.5 倍）；24k 文档做的时候 split 路径只用 16 个 SM，满网格的上限是 170/16 = 10.6 倍（Hq 32：5.3 倍），路线图估计注意力反向快 4.8–9.6 倍（0.6B 一步约 12–14 s 变为 1.4–1.8 s）。新增的读：`kv_bound` 读 K、V 134 MB，`row_scale` 读 dO 与 Q 268 MB，共约 0.22 ms（1.79 TB/s）；省掉的写：dQ 累加器的 memset 269 MB 与 `d_qkv` 的清零 268 MB，约 0.3 ms。按 100–150 TFLOP/s 计，满网格的反向每层 46–69 ms，所以这些附加的 kernel 约占 0.3–0.5%。显存：累加器一份（S = 1 时与 split 路径相同，S = 4 时是它的四分之一），另加与 dsoftmax 一样大的行比例（32k 行 2.1 MB）。2k 的打包行（D0.6：2 × 2048、整步 graph、cap 32）上 split 路径每层每个 micro-step 清零 4 份副本共 138 MB（每份 (4096 + 128) × 16 × 128 × 4 B，`flash_varlen_dense_dq_stride_bytes`）、转换时再读 138 MB，整数网格清零并读回一份（约 36 MB，`test_flash_intgrid.py` 的计划探针）；扣掉预处理（约 50 MB 的读），112 个层与 micro-step 共约 17 GB，约 10 ms。再扣掉 cap-and-pad 下多出的空线程块（打开 T116 时主 kernel 是 32 × cap × Hq = 16384 个，split 路径 2048 个；每步多 14336 × 112 个，8 warp 的主 kernel 每个 SM 只放一个块，170 个槽位，按每个 0.2–1 µs，约 2–9 ms；`d_qkv` 的清零在捕获中两条路径都照旧，不算在内），估计每步省约 0.2–8 ms，约 0.05–2%，可能低于也可能高于卡上目录 1.5% 的门槛（python-rl R24 对原子路径的估计是约 −5%）。`auto` 只在 split 路径被 512 MiB 预算卡住时（`flash_varlen_max_dq_splits` < 4，长行）选它，所以 D0.6 上 `auto` 与默认相同，那里的收益要用 `1` 测。

### cap-and-pad 下 max_seqlen 用行长（T116）

整步 graph 捕获打包文档时（`graph_executor.cpp` 的 `set_doc_masking`，pad 模式）kernel 参数被固定为 num_docs = cap、max_seqlen = B·T（“一个跨越全部 token 的文档”）。文档不跨行（`compute_doc_masking` 在每行开头重新开始；T17 的每行列表），所以 T 界住每次重放的每个文档。FA2 按 max_seqlen 定网格：前向是 ⌈max_seqlen / 128⌉ × cap × Hq（hdim 128 在 sm_120 上是 128×64 的 tile），`dot_do_o` 与 `convert_dQ` 是 ⌈max_seqlen / 64⌉ × cap × Hq，原子路径与 T115 是 ⌈max_seqlen / kBlockN⌉ × cap × Hq；B·T 时其中 (B − 1)/B 的线程块找不到行就返回。`surogate_fork::docmask_row_bound::launch_max_seqlen` 在 `flash_attention.cpp` 的前向与反向分派中把这个占位值换成 T（只在 varlen、非 chunk 模式、值等于 B·T 时；高于 T 又不等于 B·T 的值原样传下去并警告一次）。每个启动的线程块做的事不变（偏移来自 cu_seqlens，seqlen_q 只界定网格和 split 路径的 key 块循环，多出的迭代本来就立即返回），所以结果逐位相同，也不会更慢或多占显存，因此默认开启。第一次生效时打印 `[fork T116] cap-and-pad flash attention: max_seqlen … (B*T) launched as the row length …`。

估计：D0.6（B = 2、cap 32、Hq 16）每层每个 micro-step 少启动 2 × 8192（前向与回放的前向）+ 2 × 16384（`dot_do_o`、`convert_dQ`）= 49152 个线程块，每步 112 次；按每个空线程块 0.2–1 µs 的 SM 槽位和每个 SM 2（前向）到 8（其余）个常驻块，每步 1.6–8 ms，约 0.4–2%。B = 8、GA 1（cap 约 64）时每层少约 69 万个，估计 1.4–7%。路线图的估计是 B = 2 时 1.5–3%、B = 8 时 2–4%（`ncu` 的 grid 大小与时长会给出每个空块的真实代价）。

### 回放保留注意力输出与 LSE（T117）

`att` 与 `lse` 的共享策略是 `always_recompute`（`surogate/dsl/modules/attention.py`），所以重计算开启时 `replay_layer_forward` 在每层反向之前重跑 `flash_attention`。`SUROGATE_FORK_KEEP_ATTENTION` 设为最小行长（`auto` = 8192）时，行长 T 不小于它的训练前向（`ExecutionMode::Forward`、保存开着、配置了 LoRA 时 LoRA 运行状态接着，也就是后面跟着反向的前向）在注意力 op 之后把这一层的 `out` 与 `lse` 复制进这一层的槽，回放时注意力 op 把它们复制回自己的输出缓冲，不再调用后端（`fork/native/src/keep_attention_dispatch.cpp`，槽的记账在 `keep_attention.h`）；下游读的仍是它们一直读的缓冲。槽在第一次不在捕获中的训练前向时 `cudaMalloc`，前提是分配之后空闲显存仍不少于余量（`SUROGATE_FORK_KEEP_ATTENTION_MARGIN_MIB`，整数 MiB，默认 max(2 GiB, 卡的 6%)，T93 的规则；`4G`、`1.5`、`0x800`、`-1` 这样的值在配置构建时就被拒绝，见“开关值的检查”）；放不下的层照旧重算（日志写 `not kept`，之后不再尝试）；执行器存在期间槽不释放（捕获的 graph 可能引用它），几何变大时另分配一块。Eval 前向和后面不跟反向的前向（评分与 prefill 关掉了保存；`compute_ref_logprobs` 为 DPO 参考前向卸下 LoRA 状态）使这一层的记录失效，不复制。`GraphExecutor::execute_eval` 把 Eval 请求复制一份、把 mode 改成 Forward 再交给 `execute_forward`，所以只看 mode 认不出评估；第一版因此在每次评估前向里都复制（32k 行的 0.6B 每个评估 micro-step 约 3.8 GB 的设备内复制，评估的几何比训练大时还另分配一块、永不释放）。现在用评估请求才有的 `reduce_loss_on_completion` 认出它（`keep_attention.h` 的 `is_training_forward`，`fused_lm_head_loss.cpp` 也这样认）。评估前向只让槽失效，在捕获里也一样（`is_eval_forward`、`Book::eval_forward`），不标记这一层：评估 graph 的重放既不记录也不恢复，后面不跟反向，下一次恢复之前总有一次训练前向重新记录。修正第一版的这一处之后曾经把捕获中的评估当作其他不记录的前向处理而标记所有层；打包的行每当 micro-step 数改变都重新捕获整步 graph，第一次评估之后捕获的每个训练 graph 就都失去了 T117。

graph：槽里是不是当前前向的字节只是主机上的标记，捕获的 graph 重放时不运行主机代码。捕获的前向只有在捕获时槽已经存在才会在每次重放里记录，捕获的恢复读的是捕获时的那块显存。所以捕获走到一层的记录点却没有记录（还没有槽、余量拒绝过、或是之后可能跟反向却不记录的前向，例如 DPO 参考前向；评估除外，见上）时，这一层在这次运行里不再保留（`Book` 的 poisoned，日志打印一次）；被捕获用过的块需要变大时同样处理，块不搬家。没有被这样标记的层，每次训练前向（即时运行的记录、重放的捕获记录）都写恢复要读的那块；被标记的层仍写放得下的块，所以标记之前捕获的恢复也读到最新的前向。实际效果：注意力 op 即时运行时（不用执行器 graph，或文档遮罩下的 split-attention 模式）T117 起作用；第一次训练前向就是整段前向捕获时还没有槽，所有层都被标记，T117 不起作用。第一版没有这条规则：前向 graph 在没有槽时捕获、之后即时的前向记录、再重放前向 graph（不记录）并捕获反向 graph 时，反向 graph 会一直恢复旧的字节，梯度是错的。不起作用的情况：`recompute: false`（没有回放）、sequence chunk、decode、带 sinks 的层（GPT-OSS 的 sinks 在 kernel 之后原地改 out/lse）、MoE rollout parity。

位：回放的注意力前向用回放出的 qkv 重算 out/lse，重计算的约定是回放的 qkv 与前向的相同，前向 kernel 是确定的，所以保留的字节就是回放会算出的字节。回放的 qkv 与前向不逐位相同的配方上，反向读到的是前向真正用过的注意力输出，而不是重算的那个（这时结果不同，卡上的条目会看出来）。FP8/FP4 配方：没有任何 producer 设置 `FP8Ready_Att`，o_proj 自己量化它的输入，读的就是复制回来的字节。

显存（每 token 每层 Hq·Hs·2 + Hq·4 字节，B = 1 的一行）与按 FLOP 的估计（LoRA，冻结底座：线性层前向、回放、dgrad 共 3 × 2N，注意力前向、回放、反向（2.5 倍）共 4.5 倍前向；`test_keep_attention.py` 打印；假设两类 kernel 的效率相同，未测量）：

| 模型 | T | 每 token 每层 | 一行的显存 | 回放的注意力占步 FLOPs |
|---|---|---|---|---|
| Qwen3-0.6B（28 层，Hq 16） | 8192 | 4160 B | 0.89 GiB | 13.7% |
| Qwen3-0.6B | 32768 | 4160 B | 3.55 GiB | 19.2% |
| Qwen3-8B（36 层，Hq 32） | 8192 | 8320 B | 2.29 GiB | 4.6% |
| Qwen3-8B | 32768 | 8320 B | 9.14 GiB | 11.3% |

路线图的估计是 0.6B 在 8–32k 时步时间 −12–17%。代价还有每层每个 micro-step 两次设备内复制（32k 的 0.6B 每次 136 MB，读写约 0.15 ms，对比约 23 ms 的注意力前向）。槽是在第一次前向时按当时的空闲显存分配的，反向的峰值在那之后才出现，所以余量要留够；默认关闭直到所有者量过。

### 与已有开关的组合

- T115 与 T116：T116 同样缩小 T115 的主 kernel 网格；两者独立。T115 与 T117：一个在反向，一个在回放的前向，独立。
- T115 与 MoE rollout parity：parity 下 LSE 是 [B,H,T]，`flash_attention.cpp` 对所有名字以 `flash_varlen` 开头的后端（包括 `flash_varlen_intgrid`）在反向前重排成 [H,B·T]；第一版只对 `flash_varlen` 重排，parity 下 T115 读错布局的 LSE。
- T115 与 `SUROGATE_FLASH_ATTN_VARLEN_BWD_NONDETERMINISTIC=1`：后者优先（后端只接确定性的调用），得到上游的原子路径。T115 与 `SUROGATE_FLASH_ATTN_DQ_SPLITS`：后者只作用于 split 路径。
- T115 与栈规划（T93、T100 的探测）：`flash_attention_backward_stack_bound` 只在 split 路径为 1 个 split 时多算行比例与 K/V 最大值；更多 split 时 T115 用的少于 split 路径。
- T116 与 T17、T18：它们的切片与路由不变，T116 只改启动参数。
- T117 与 T93：auto 选 false 时没有回放，T117 不起作用；选 true 时 T117 至多加上 recompute false 本来就会保存的 att/lse。T93 的探测用 recompute false，T117 在探测里不起作用。T117 与 T31：T31 从不跳过注意力 op，打开 T117 时这个 op 只做复制；T31 在 fp8-hybrid 下本来就不起作用。T117 与 T30：无关（MoE 保存）。
- T117 与 T100：T100 的探测行的位置是 `arange(seq)`，没有文档边界，开着 CUDA graph 时探测的前向是整段捕获，T117 一层也不保留；打包的真实运行走 split-attention，T117 保留槽。注意力即时运行的探测里 T117 又把空闲显存压到它的余量，而它的默认余量就是 T100 的，探测之后的任何分配都让 k = 1 不合格。两种情况下探测量的都不是真实运行，所以 `SUROGATE_FORK_KEEP_ATTENTION` 生效（有 LoRA、`sequence_len` 不小于它的行长、recompute 不是 false）时 T100 保持配置的切分，原因写进 `[micro-batch]` 那一行（`micro_batch_auto.blockers`，与 T121 相同）。
- T117 与 T121（cpu_training）：T117 在 micro-step 0 的前向分配槽，压到它的余量；T121 在 micro-step 1 读空闲显存定常驻层，看到的约是它自己的 2 GiB 余量，可能一层也不常驻。没有分配份额；T121 的计划行之后多打一行，写出 T117 的槽占了多少 MiB（`keep_attention::kept_bytes_total()`），要给 T121 留地方就调大 `SUROGATE_FORK_KEEP_ATTENTION_MARGIN_MIB`。
- T117 与 FP8 权重缓存（fp8-hybrid，Auto 放得下、`on`，或 T35 的分层）：前向图像在前向之前分配，W^T 图像上游在第一次反向时才分配，那时 T117 已经把空闲显存压到 2 GiB 的余量，W^T（8B 全部缓存时 6.47 GiB）就会在第一次反向里 OOM。现在 T117 可能保留槽时（`may_keep`：开关开着、行长够、recompute 开着），即时前向分支在分配前向图像之后紧接着分配已决定的 W^T 图像，T117 的余量检查看得到它们；字节相同（冻结权重的同一个量化），只是提前分配。上游 Auto 余量里的 10%（graph 实例化、优化器状态）仍然只剩 T117 的余量；未在卡上测。
- T117 与原生 co-located GRPO：serve 路径上训练阶段 `begin_shared_training` 先让 SharedServer 睡下、释放 KV，训练前向时 T117 的 `cudaMemGetInfo` 把这块 KV 也算成空闲，分配的槽（8B 一行 8192 token 2.29 GiB，32k 9.14 GiB）占在里面且不释放；下一次 `publish_shared_adapter` 的 wake 要重新映射 KV，T94 的 reserve 没有算这些槽，wake 可能失败、运行在第一步之后停下。training 路径上服务器不睡，但每个训练阶段的 `begin_training`（`surogate/grpo/shared_model.py`）都调用 `reset_decode_state`，`DecodePagePool::trim` 释放所有缓存的 decode 页；随后的训练前向把这块也算成空闲、把槽分配到余量，下一个 rollout 阶段懒增长的页池只剩余量，报 `DecodeCapacityError`（"Insufficient free VRAM for decode execution workspace"）或只能容纳少得多的会话；T94 的 `auto` 在任何槽存在之前按空闲显存定 lane 数，也就高估了。训练端既不知道睡着的服务器、也不知道下一阶段的页池要多少字节，所以 `grpo_native_colocate` 在构建 trainer 之前对两条路径都删掉这个变量并打印一行 `[fork T117] ... is turned off for native co-located GRPO on the <路径> path`（`surogate/_fork/keep_attention.py`）。第一版只关 serve 路径、文档写“training 路径不睡，不受影响”，那是错的（按代码阅读，未在卡上运行）。T130 在 training 路径上按同样的空闲显存规划槽，现在也在两条路径上关掉（见 T130 一节）。
- T117 与全量微调（没有 LoRA）：AdamW 的 fp32 m/v（每参数 8 字节，0.6B 约 4.8 GB；8-bit 约 2 字节）在第一次优化器步才分配（`AdamWOptimizer::init_state`，整步 graph 下是预热之后的 `prepare_optimizer_state_for_graph`），晚于第一次训练前向分配的槽；只要“空闲减去槽”介于 2 GiB 与优化器状态之间，槽放得下、第一步却 OOM，而上游放得下。所以没有 LoRA 时 T117 不保留任何槽，打印一次 `[fork T117] keep attention: off in this run: no LoRA ...`（与 T130 相同，`keep_attention.h` 的 `run_allows_slots`），T100 在全量微调时也不再因为 T117 保持切分。
- T102（并行构建的打包行 varlen 线性注意力）：作用于另一类 op，与三者无关。

### 没有做的

- 路线图 #31 的另外两部分：在上游的 `flash_varlen` 后端里也跳过 `d_qkv` 清零，D0.6 每层每个 micro-step 写 33.5 MB（约 22 µs），每步 112 次约 2.5 ms，约 0.6%；把 `reduce_scatter_d{k,v}` 改为向量化，每层约 50 MB 的读写，按能省一半的带宽估计每步约 1.3 ms（0.3%）。两项都低于 1%，只在 T115 的后端里顺带做了清零的那一项。
- 提高 512 MiB 的 split 预算（让长行有 4 个 split）是不写 kernel 的替代：32k 行要多 0.75 GiB 的副本，网格仍只有 64–128 个线程块；没有做，T115 的满网格只要一份副本。
- T117 的 offload 变体（路线图的 `offload`）没有做。

### 本机检查

```bash
fork/dev test patches -k "flash_intgrid or docmask_row_bound or keep_attention"
```

- `test_flash_intgrid.py`：上面的主机检查与植入 ±64 网格步的变体（必须失败）；tile 检查（需要取回的 FA2 与 CUTLASS 源码和 CUDA 头文件：`CUDA_HOME` 或 `nvcc` 所在的工具链，没有就跳过）；head dim 的范围；计划头文件（哪些几何 `auto` 会选、scratch 字节、24k+8k 行的启动数）；在取回的 FA2 源码（`FORK_FC_DEPS` 或 `csrc/build*/_deps`）上用 `cmake -P` 运行 configure 的补丁：恰好一处锚点、副本只在那里与 FA2 不同、重复运行不改文件，没有锚点时失败；后端的注册与条件、五步的顺序、栈界与 CMake 接线的固定。
- `test_docmask_row_bound.py`：在按 T17 的扫描器生成、按 cap 补齐的 400 个随机打包上，B·T 与 T 下有工作的线程块集合相同（前向、`dot_do_o`、`convert_dQ` 的 tile，原子与 T115 的 key 块，split 路径的 key 块循环），启动的块少 B 倍；两处分派的固定。
- `test_keep_attention.py`：开关、余量、路由表；槽的记账（前向记录、回放恢复、Eval 失效、捕获中没有槽时不记录并标记这一层、余量拒绝后不再尝试、几何变大另分配并保留旧块、被捕获用过的块不搬家、被标记的层仍记录但不再恢复，以及上面那个前向 graph / 即时前向 / 反向 graph 的顺序）；哪些前向算训练前向的固定；上表的显存与估计。

`flash_attention.cpp`、`backend_flash_intgrid.cpp`、`keep_attention_dispatch.cpp` 用 surogate-common 的包含路径编译通过（`-fsyntax-only`）；八个 kernel 单元、`flash_intgrid_api.cu` 与 GPU 测试 `fork/native/tests/test-fork-flash-intgrid.cu` 用 nvcc 为 sm_120a 编译通过。都没有链接成扩展，也没有在 GPU 上运行过。

### 在 RTX 5090 上测量

先 `fork/dev build train`（`surogate-common` 多了静态库 `surogate_fork_flash_intgrid`），再 `fork/dev test native`。

1. 正确性与 kernel 速度（T115）：`csrc/build/integration-tests "[flash-intgrid]"` 应通过：两次运行与打包前后的 dQKV 逐位相同，dK/dV 与 split 路径逐位相同（按代码预期，未在卡上运行过），dQ 对 fp64 参照的误差不大于 split 路径的 1.25 倍加 1e-3·max|dQ|。然后 `csrc/build/integration-tests "[.flash-intgrid-bench]"` 打印 Hq 16 与 32 两行 `[fork T115 bench] … split … ms, atomic … ms, intgrid … ms; split/intgrid …x, atomic/intgrid …x; intgrid bits stable=1`。证实：Hq 16 时 split/intgrid ≥ 4.8、Hq 32 时 ≥ 2.6（估计的下端），intgrid 不比 atomic 慢 10% 以上；否定：intgrid 比 split 慢。`ncu --kernel-name regex:"dq_dk_dv" --metrics gpu__time_duration,sm__cycles_active.avg` 对三条路径各一次。
2. 端到端（T115、T117）：所有者准备 `longdoc-sft`（Qwen3-0.6B LoRA，`sample_packing: true`、`sequence_len: 32768`，每行装入 4k–32k token 的若干文档，所以有行内边界；`recompute` 默认）。`fork/dev card run --ids T115-long-auto,T115-long-1,T117-long --inputs card-inputs.toml`：T115 每步 loss 在 1% 内、tok/s 至少快 30% 才算证实；T117 loss 与梯度范数逐位相同、`kept_layers` 等于 28、tok/s 至少快 10%、显存峰值多约 3.55 GiB。T117 的 loss 不逐位相同就否定它在这个配方上的“逐位相同”。
3. 短文档（T115、T116、R24）：`fork/dev card run --ids T116-d06-b2,T116-d06-b8,T115-d06,R24-d06`。T116：loss 与梯度范数逐位相同（A 侧是 `SUROGATE_FORK_DOCMASK_ROW_BOUND=0`），B 侧日志有 `[fork T116]` 一行，B = 2 快至少 1%、B = 8 至少 2%；没有那一行说明这次没有走 cap-and-pad，结论无效。T115-d06：loss 在 1% 内，快至少 1.5%；变慢就说明空线程块比省下的清零贵，这个负载用 `auto`。R24-d06 是上游原子路径的参考（结果不同类）。
4. 全部逐位相同的开关一起：`fork/dev card run --quick --ids ALL-lora-long-0.6b --inputs card-inputs.toml`（profile `fork/card/profiles/train-lora-long.env`）。

## FP8 矩阵指令的速率（ledger T110–T112）

路线图 train-native #13、#14（零代码实验 Z7）。依据：GeForce Blackwell（RTX 5090，sm_120a）上普通 FP8 矩阵指令加 f32 累加（`mma.sync … kind::f8f6f4 … .f32`，SASS `QMMA.16832.F32.<A>.<B>`）的速率是 block-scaled 形式（`kind::mxf8f6f4.block_scale … .ue8m0`，SASS `QMMA.SF.16832.F32.<A>.<B>.E8`）的一半，而 block-scaled 形式在 UE8M0 scale 全是 0x7F（2^0）时乘的是同一组编码乘 1，给出普通指令的位（路线图第 0 节的表：QuACK、FlashInfer #5963 量到约 507–510 TFLOP/s 对约 1005–1014，CUTLASS issue 3732 在 RTX 5080 上 7e8 个累加寄存器没有一个不同；都不是这个仓库量的）。

### 依据与核查

- 调用链（按代码核对）：fp8-hybrid 的前向（E4M3×E4M3→BF16）、输入梯度与权重梯度（E4M3×E5M2→BF16，权重梯度累加）都经 `matmul(Tensor&, …, bool accumulate, stream)`（`csrc/src/kernels/kernels.cpp`）进入 `matmul_cublaslt`：`CUBLAS_COMPUTE_32F`、标量的 A/B scale 指针、TN（两个操作数都按 K 连续）、SM120 上 128 MiB 的 workspace 上限，取启发式中第一个成功的算法，默认的 autotune 只在与它逐位相同的算法中挑最快的。
- 这张卡上已有的测量：`csrc/src/serve/PATCHES.md` #78 记录 cuBLASLt 的 E4M3×E4M3（标量 scale，FP32 输出）在 27B 形状（n 14336–16384，k 5120，最多 4096 token）上达到 651–750 TFLOP/s（引擎里的 Nsight Compute），高于普通指令约 510 的上限。所以在那些形状和那个 cuBLASLt 版本上，cuBLASLt 并不只用普通指令。训练的前向是同一种类型组合（输出换成 BF16）；E4M3×E5M2（两个梯度）在这张卡上没有任何测量。路线图的门槛（cuBLASLt 在 8192³ 上低于约 600 TFLOP/s 才值得做）对前向大概率不成立，对梯度未知。
- 本机的静态检查（没有显卡）：pip 的 `nvidia-cublas` 13.8.2.12 中，cuobjdump 能列出的 1608 个 sm_120 cubin 里，FP8 GEMM 只有 1500 个 `sm89_xmma_gemm_*`（e4m3/e5m2 的各种组合）实例，把全部 1608 个 cubin 反汇编，矩阵指令是 5104 条 `QMMA.16832.F32.E4M3.E4M3`、3248 条 `.E4M3.E5M2`、3248 条 `.E5M2.E4M3`（都是普通形式）和 1024 条 `HMMA.16816.F32.BF16`，block-scaled 的 `QMMA.SF`/`OMMA` 一条也没有；这些 cubin 里也没有任何 NVFP4 GEMM，而 cuBLASLt 在 5090 上跑 NVFP4（同一文件 #87），BF16 GEMM 的指令也少得不可能是主力 kernel。所以 cuBLASLt 的 sm_120 主力 kernel 放在 cuobjdump 列不出的地方，静态看法定不了它用哪种指令，只说明慢的形式作为后备存在。决定靠 T111 在卡上的速率。
- 算术（估计，不是测量）：Qwen3-8B 的稠密投影每层 192.9M 参数，36 层 6.946e9；LoRA 的一个 micro-step（4096 token）前向 2×6.946e9×4096 = 5.69e13 FLOP，输入梯度相同，重计算再加一次前向，共 1.71e14 FLOP（不重算 1.14e14）。按 510 TFLOP/s 是 335 ms（223 ms），700 是 244 ms（163 ms），850（单位 scale 上限的约 84%，假设）是 201 ms（134 ms）。cuBLASLt 若是普通形式（510→850），D8 FP8 的 759 ms micro-step 少约 134 ms（18%，重计算）；若已在 700，只少约 43 ms（6%）；若已在 850 以上，什么也不少。
- 128×128×128 tile 的数据量（估计）：每个 K 块读 128×128 + 128×128 字节、算 2×128³ FLOP，即 128 FLOP/字节；在 1014 TFLOP/s 时 SM 要从 L2 拿约 7.9 TB/s，850 时约 6.6 TB/s。这张卡的 L2 带宽仓库里没有量过，所以这个 tile 可能喂不饱 block-scaled 的上限；探针同时测 128×128×64（5 级流水）与 128×64×128 ping-pong。8B 形状上的波次（170 个 SM，每 SM 一个 CTA）：前向 qkv 1536 个 tile（10 波，90%），o 与 down 1024 个（7 波，86%），gate_up 6144 个（37 波，98%）。

### 做法

- T111（`fork/native/bench/fp8-rate/run.sh BUILD_DIR`，只是工具）：用配置好的 csrc 构建的 nvcc 命令编译 `fp8_rate_probe.cu`，链接 cuBLASLt 并运行。四种指令从寄存器测速率上限（普通 FP8/f32 累加、单位 scale、普通 FP8/f16 累加、BF16）；Qwen3 0.6B/1.7B/4B/8B 的 fused QKV、o、fused gate/up、down 加 8192³，前向、输入梯度、权重梯度各一次，每次启动前冲掉 L2（cold）与连续启动（hot）：cuBLASLt 三行（参考算法、autotune 会选的逐位相同的最快算法、全部算法中最快的），CUTLASS 四个变体（T110 的配置、换成普通指令的同一 kernel、K=64 的 tile、128×64 ping-pong）；每个 cuBLASLt 速率对普通指令上限写一行判定（超过 1.05 倍就不可能只用普通指令）；单位 scale 与普通指令逐位比较（只比较这两个孪生 kernel：普通指令那一个跑完就立刻比较，后面两个变体还没有覆盖第一个的输出）；CUTLASS 与 cuBLASLt 对 fp64 oracle 抽样检查（界：BF16 半个 ulp 加 (K+1)×2^-21 的 Σ|ab|，FP8 tensor core 的累加器约保留 21–22 位）；8B 的 micro-step GEMM 时间按 kernel 计时相加（估计行）；T112 的分组 kernel 在 W-A（128 专家，hidden 2048，宽 768）与 M10（32 专家，hidden 2048，宽 1792）上 8k/16k/32k 行、不均匀路由，16k 行再加一种每四个专家空一个的路由（`routing=empty4`，零行的组）；链接到 `libsurogate-common.so` 时还测上游的 BF16 分组 GEMM（`moe_grouped_gemm`，现在所有配方跑的那个），以及 T112 每次调用实际发出的整个 FP8 op：上游的 `abs_max` 与 `quantize_with_abs_max` 量化 BF16 行，再接分组 GEMM（`backend=fp8_bs_with_quant`，`quant_ms_cold` 与 `fp8_bs_op_speedup_cold`）。有 nsys 时再在 nsys 下跑一次只含 cuBLASLt 的 8B 形状，从 sqlite 读出 kernel 的 mangled 名字；有 cuobjdump 时从探针实际加载的 libcublasLt 中反汇编这些 kernel，数 `QMMA` 的形式（不在可见 cubin 里的写 `not_in_visible_cubins`）。
- T110（`SUROGATE_FORK_FP8_GEMM=cublaslt|cutlass_bs`，默认 `cublaslt`；每个进程读一次；其他值警告一次并保持 cuBLASLt）：`kernels.cpp` 的 `matmul(Tensor&, …)` 开头调用 `surogate_fork::fp8_bs::try_tensor_matmul`。符合条件时（TN、没有 bias、K 是 16 的倍数、M 是输出 16 字节向量的倍数、指针 16 字节对齐、E4M3×E4M3→BF16/FP32 或 E4M3×E5M2→BF16、设备是 12.x）运行 CUTLASS 4.6 的 sm_120 TMA warp-specialized GEMM（`fork/native/include/surogate_fork/fp8_bs_gemm_kernel.cuh`）：128×128×128 tile、cooperative（两个消费者 warp group 共做一个 tile，一个 TMA 生产者 warp group）、persistent 数据并行调度、不要 workspace。MMA atom（`fp8_unit_scale_mma.cuh`）是 block-scaled 指令，两个 scale 寄存器都是常数 0x7F7F7F7F，所以不需要任何 scale 张量，mainloop 就是 CUTLASS 普通 FP8 的那个。epilogue：D = (scale_a × scale_b) × acc + beta × C（`Sm90ScalarBroadcast` 带两个指针相乘；beta 为 0 时不读源）。不符合的调用返回 false，下面的 cuBLASLt 链原样运行。可以被 CUDA graph 捕获（不分配、不同步；TMA 描述符每次在主机上编码）。作用于经过这个分派函数的每个 FP8×FP8 矩阵乘，不只 fp8-hybrid 的（类型组合相同）。`SUROGATE_FORK_FP8_GEMM_TRACE=1` 对每个运行过的形状和每个留给 cuBLASLt 的原因各打印一次。启动时那一行只说开关选了这个后端；编译器为 12.8 及以上时 CUTLASS 在每一遍都定义 sm_120 的宏，所以它不能说明映像里有没有真正的 kernel（第一版在那里写 `(built)`，没有 sm_120a/sm_120f 映像的构建也这样写，之后每次调用都悄悄留在 cuBLASLt，只有 TRACE 时才说）。现在第一次矩阵乘查询映像后不论 TRACE 都打印一行：`device N runs the sm_120 kernels`，或 `no sm_120a/sm_120f image of the kernels for device N ...; cuBLASLt stays for this process`；设备不是 12.x 时根本不查询映像，改为每个设备打印一次 `device N is sm_XY, not 12.x; cuBLASLt stays for this process`（第二版漏了这一行，sm_89/sm_90 上启动行说“第一次矩阵乘会说”，之后却什么也不打印）。T112 的 `SUROGATE_FORK_MOE_EXPERT_GEMM=fp8_bs` 用同一个检查（`fp8_bs_arch.cuh` 的 `device_is_sm12x`），回退写 `BF16 experts`。查询本身失败、又不是“没有可加载的映像”那一类错误时（例如懒加载模块时显存不够，T93/T100 的探测训练器接近余量时可能发生）只对这一次调用留在 cuBLASLt、打印一次原因，不缓存，之后的训练器会重新查询；第一版把任何失败都按设备缓存成“没有映像”，一个探测的失败就会让同一进程里的真实运行一直不用这个 kernel。
- T112（`SUROGATE_FORK_MOE_EXPERT_GEMM=bf16|fp8_bs`，默认 `bf16`）：gate_up/down 的前向构造 `MoeMatmulContext` 时不设 `inp_quant`，所以 `FP8HybridRecipe::forward_moe_matmul` 的 FP8 路径走不到，所有配方都跑 BF16 分组 GEMM。两个 op 的配方分支在 `attach_moe_fp8_cache` 之后先调用 `surogate_fork::moe_fp8::try_forward`，它算出 `ctx.out` 时跳过配方的 `forward_moe_matmul`。它用上游的 MoE FP8 图像（`SUROGATE_FP8_MOE_WEIGHT_CACHE=1`，预算 `SUROGATE_FP8_MOE_CACHE_BUDGET_MB`，默认 1024；T26 拒绝可训练的权重，QLoRA 刷新时重置），第一次用时按 `ensure_moe_fp8_weight_cache` 的算法填（每个专家 abs_max 加 quantize_with_abs_max），把排好序的行按整个张量一个 scale 量化成 E4M3，在设备上从 `expert_offsets` 写出每个专家的形状、指针与步长（不需要主机端的 offsets，不同步），再发一次 CUTLASS sm_120 ptr-array 分组 GEMM（128×128×128 cooperative，T110 的 atom，epilogue (scale_w[e] × scale_in) × acc 舍入到 BF16）。留给 BF16 的情况：没有图像（没设环境变量、可训练、超出预算）、专家被压缩（按活动槽位索引）、设了只含权重的 FP8/FP4 图像、op 描述没有 `FP8GroupedEligible`、K 不是 16 的倍数、N 不是 8 的倍数、没有行、设备不是 12.x，或这个设备加载的映像里没有真正的 sm_120 kernel（见下一条；在填图像与量化之前就判断）。输入梯度仍是 BF16（路线图：先做 BF16 dgrad），重计算的回放走同一个前向。`SUROGATE_FORK_MOE_EXPERT_GEMM_TRACE=1` 打印运行了什么和为什么没有。映像查询的结果与 T110 一样不论 TRACE 都打印一次，只缓存确定的答案。
- 两个 kernel 都先确认这个设备真的拿到了 sm_120 的映像（`fork/native/include/surogate_fork/fp8_bs_arch.cuh`）。CUTLASS 的 sm_120 kernel 只在 sm_120a/sm_120f 的设备编译里有正文，其他编译里是打印后 trap 的桩；`CUTLASS_ARCH_MMA_SM120_SUPPORTED` 在 CUDA 12.8 以上的每一遍编译里都有定义，所以它不能区分。一个只带较旧 PTX 的构建（例如 `CMAKE_CUDA_ARCHITECTURES=89`，`csrc/CMakeLists.txt` 接受）在 5090 上由驱动 JIT 编译那份 PTX，启动成功，然后 trap，整个 context 失效，而不是回退。本机把 `fp8_bs_gemm.cu` 编成 compute_89 的 PTX：三个 `GemmUniversal` 入口都是没有 `mma` 的 `brkpt` 桩。做法：同一编译单元里放一个从不启动的标记 kernel，只在 CUTLASS 自己的条件（`ENABLE_SM90_KERNEL_LEVEL` 中 sm_120/sm_121 的部分）加上 atom 的条件成立时声明 128 字节静态共享内存，另放一个任何编译里都不用共享内存的对照 kernel；每个设备第一次用时 `cudaFuncGetAttributes` 读两者（不是流操作，捕获中也可以），标记比对照多 128 字节才启动，否则 T110 留给 cuBLASLt、T112 留给 BF16，`_TRACE=1` 时打印原因。sm_120a 与 sm_120f 的目标文件里标记是 1152 字节（含 sm_120 的 1 KiB 保留），对照 0；compute_89 的 PTX 用 `ptxas -arch=sm_120` 汇编（驱动 JIT 做的事）后两者都是 0。

### 数值

- T110：在容差内，不逐位相同。scale 的算术与 cuBLASLt 相同（两个 scale 先相乘，再乘累加值，加 beta × C，一次舍入到输出类型），但 tile 形状与 K 的分段不同，累加顺序不同。CUTLASS kernel 没有 split-K、不做 autotune，同一形状每次运行逐位相同，捕获与否也相同。单位 scale 指令与普通指令逐位相同是 CUTLASS issue 3732 在 RTX 5080 上的结果，这里没有验证，T111 的 bits 行在卡上检查。所以默认关闭。
- T112：结果不同（BF16 的专家前向换成 E4M3 的激活与权重，激活按张量、权重按专家各一个 scale），默认关闭。
- T111 不改任何训练。

### 资源与本机编译

本机（nvcc 13.5，`-gencode arch=compute_120a,code=sm_120a`，CUTLASS 4.6.1，CPU 不是卡）：`fp8_bs_gemm.cu` 54 s，`moe_fp8_bs_gemm.cu` 40 s，探针 79 s，一次一个编译。反汇编：库里的三个稠密 kernel 与一个分组 kernel 只发 `QMMA.SF.16832.F32.E4M3.E4M3.E8` 或 `.E4M3.E5M2.E8`，scale 寄存器由 `MOV R0, 0x7f7f7f7f` 装入（一个寄存器同时给 A 与 B），没有调用；每个 168 个寄存器（384 线程 × 168 = 64512，在 64K 寄存器之内）；稠密 kernel 没有局部内存，分组 kernel 有 16 字节的栈，25 处 LDL/STL 都在 K 循环之外（每个 tile 的调度变量）。流水级数：128×128×128 的稠密与分组 kernel 都是 2 级（每级 32 KiB，epilogue 占去其余共享内存），128×128×64 是 5 级。探针的四个上限 kernel 分别只发 `QMMA.16832.F32`、`QMMA.SF…E8`、`QMMA.16832.F16`、`HMMA.16816.F32.BF16`；128×128×128 的 ping-pong 会溢出寄存器（每线程 128 个累加值），所以探针用 128×64×128。显存：T110 不分配；T112 的图像每个专家权重是 专家数 × N × K 字节加每个专家 8 字节，整个运行常驻；每次调用从运行状态的栈借 total_tokens × K 字节（E4M3 的行）、不到 64 KiB 的参数数组和 CUTLASS 的 tensor map workspace，发射之后归还。W-A 一层（gate_up 加 down）是 576 MiB；LFM2-8B-A1B 一类（32 专家 × 3 × 1792 × 2048）每个 MoE 层 336 MiB，全模型约 8 GB（路线图 #14 的 +8 GB）：与约 20 GB 的 BF16 base 一起放在 32 GB 卡上很紧，可能需要路线图 #16（常驻量化 base）。

`fork/patches/tests/native/test_fp8_matrix_rate.py`：主机检查（`fork/native/tests/host/fp8_bs_check.cpp`：开关取值、所有回退规则、CuTe 对布局标签的解读与调用方约定一致、分组参数的预算、oracle 的 FP8 解码对 `cuda_fp8.h` 的每个编码）、三处 hook 与 CMake 的 pin、atom 的 PTX 与单位 scale 字、kernel 只从受检查的 helper 取步长、启动前先查映像、标记的条件与 CUTLASS kernel 自己的条件相同、ledger 与本节的开关名；找到 nvcc 与 CUTLASS 时：用 nvcc 编译并在主机上运行 `fork/native/tests/host/fp8_bs_layout_check.cu`（取 kernel 自己的 `DenseGemm::strides` 与 `GroupedGemm::expert_args`，当作 CuTe layout 逐元素对照 cuBLASLt TN 的寻址与 MoE 的缓冲，含空专家；把 D 改成行主序、把分组 D 的步长改成 K、把 A 改成列主序、把专家权重偏移改错，这四种改动都会让它失败），编译两个库文件检查上面的 SASS 结论与标记，再把 `fp8_bs_gemm.cu` 编成 compute_89 PTX 检查桩与标记。本机全部通过；GPU 上没有运行过。

### 与已有开关的组合

- T34、T35（冻结权重的 FP8 操作数）、T36、T37（QLoRA 直接转 E4M3）：它们给出的仍是 E4M3 张量加标量 scale，经同一个分派函数进入矩阵乘，T110 照样接手；两者结果类别不变（T110 自身是容差类）。
- T4、T31、T93：与矩阵乘的后端无关，可以同时打开。CUDA graph：两个 kernel 都可捕获。`SUROGATE_DISABLE_MATMUL_AUTOTUNE`：只影响仍走 cuBLASLt 的调用。
- T97（NVFP4 Stream-K）、T98（sm_120 tile 表）：是 NVFP4 的 kernel，与这里不重叠；T110 的 tile 是模板参数，以后可以接进一个 tile 表。
- T112 与 T26（拒绝可训练的专家）、T30（回放不复制 MoE 中间张量）、T19（路由统计）互不影响；T25 的 GPT-OSS 预量化专家权重不是 BF16，走不到配方分支，T112 不起作用；fp8-hybrid 配方下专家原来也是 BF16，打开 T112 后专家前向与稠密层一样是 FP8。
- 顺带发现（未改代码）：`csrc/src/runtime/training/model.cpp` 在 compute capability 12.x 上总是分配 128 MiB 的 `cutlass_ws`（`CutlassWorkspace`），仓库里没有任何代码读它；上游已有的 `SUROGATE_CUTLASS_WS_MB=1` 能把它降到 1 MiB，省 127 MiB。没有放进快速 profile。

### 没有做

路线图 #21（BF16 分组 GEMM 的第二个 tile，128×64×32 四级或 128×128×32 三级，48 KiB 共享内存，每 SM 两个 CTA）：按代码核对前提仍成立（`moe_grouped_gemm_cutlass.cu` 是 128×128×32、4 级、64 KiB，每 SM 一个 CTA）。路线图自己的上限是每个专家约 64 行时 15–20%、W-A 上 ≤10%（Gemma-4 gate_up 在 8k 行读 1.01 GB 权重，约 0.6 ms 的带宽下限对 0.77 ms 的实测）。打开 T112 后冻结专家的前向离开 BF16 kernel，#21 只剩输入梯度和可训练专家的部分；它要改上游的 `moe_grouped_gemm_cutlass.cu`，需要一个新的 ledger topic，这个包的 T110–T112 已用完，所以没有做。MoE 的 FP8 输入梯度后来由 T151 做了（[冻结专家的输入梯度走 FP8](#冻结专家的输入梯度走-fp8t151)）。

### RTX 5090 上的测量

1. 探针（卡上目录 `T111-probe`）：`fork/native/bench/fp8-rate/run.sh csrc/build`（csrc 构建用 `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON` 配置，并在 T110 之后；要和训练用同一个 cuBLASLt 时设 `CUBLASLT_DIR`，脚本会打印实际加载的库）。编译几分钟，运行本身估计不到一分钟（`PROBE_ARGS=--quick` 只测 8B 形状与 8192³）。
   - `ceiling_ratio unit_scale_over_plain` 约 2：这张卡上普通 FP8 指令确是半速。接近 1 时 #13 的前提不成立，T110 不会更快。
   - `verdict … form=not_plain_only` 的形状上 cuBLASLt 不可能只用普通指令；`consistent_with_plain` 的形状再看 `sass` 行（kernel 名字与 QMMA 形式）。cuBLASLt 的 8192³ 前向或输入梯度低于约 600 TFLOP/s，且 `cutlass_bs_*` 行明显更快，才去跑第 2 步。
   - `bits … compare=unit_scale_vs_plain identical=1` 应出现在每个形状上（单位 scale 给出普通指令的位；比较的是只差 MMA atom 的两个孪生 kernel，`status=not_run` 表示其中一个没有运行）；`accuracy` 行两个后端的 `violations` 都应是 0。
   - `estimate model=8b` 各行给出每种后端的 GEMM 时间（kernel 计时之和，不是步时间），用来估第 2 步的上限。
   - `moe … fp8_bs_speedup_cold`：T112 的分组 kernel 对上游 BF16 分组 GEMM 的倍数，只算 GEMM（路线图的目标：16k 行时至少 2.5 倍）。`fp8_bs_op_speedup_cold` 是 T112 实际替换的整个 op，含每次调用的激活量化（每个 MoE 层两次，重计算回放再两次）。估计（未测量）：W-A gate_up 16k 行的 BF16 GEMM 是 2×16384×1536×2048 = 1.03e11 FLOP，按约 110 TFLOP/s（路线图 #14 量到 8k 行 77–84、约 35k 行 141–153，16k 取中间）约 0.94 ms；量化读 64 MiB（abs_max）再读 64 MiB、写 32 MiB，约 160 MiB，按 1.79 TB/s 约 0.09 ms；GEMM 本身 2.5 倍（0.375 ms）时整个 op 约 0.94 / (0.375 + 0.09) ≈ 2.0 倍。所以第 3 步看 `fp8_bs_op_speedup_cold`；低于 1.3 倍时第 3 步大概率看不出。`routing=empty4` 的行检查零行的组（oracle 与逐位比较同样要通过）。
2. T110（`T110-8b-lora`）：Qwen3-8B 的 `qwen3-lora-fp8.yaml`，50 步，A 不设开关，B 设 `SUROGATE_FORK_FP8_GEMM=cutlass_bs` 与 `SUROGATE_FORK_FP8_GEMM_TRACE=1`。B 的日志要有 `[fp8 gemm] cutlass_bs ran`，不应有 `the kernel declined` 或 `no sm_120a/sm_120f image`（后者说明构建没有 sm_120a 或 sm_120f 目标）。loss 曲线在 1e-2 的相对容差内（估计的界）。步时间中位数更短才算证实；估计见上（普通形式时约 −18%，cuBLASLt 已在 700 时约 −6%）。峰值显存应不变。
3. T112（`T112-moe`）：LFM2-8B-A1B 的 `lfm25-lora-bf16.yaml`，B=2、GA=4，50 步；B 设 `SUROGATE_FORK_MOE_EXPERT_GEMM=fp8_bs`、`SUROGATE_FP8_MOE_WEIGHT_CACHE=1`、`SUROGATE_FP8_MOE_CACHE_BUDGET_MB=12288`、`SUROGATE_FORK_MOE_EXPERT_GEMM_TRACE=1`。日志要有 `[moe fp8] fp8_bs ran`，不应有 `BF16 kept`；峰值显存多出约 8 GB 的图像（放不下也是结果）；步时间更短才算证实（路线图估计约 −60 ms/micro-batch，未测量）；loss 只记录（结果不同类）。再用 `lfm25-lora-fp8.yaml` 跑同一对，看 fp8-hybrid 下的同一效果。

## cpu_training 的 CPU 步与下一步重叠（T121–T123）

路线图 python-rl R16、R27 与 train-native #22。全参 `cpu_training` 的一步在卡上做完全部 micro-step 的前向与反向之后，rank 线程在主机上先对全部主机梯度求范数，再对每个 master 调用一次 CPU AdamW，然后 binding 才返回、下一步的前向才开始（`AdamW8BitOptimizer::step_cpu_streaming`）。这段时间卡什么也不做。Qwen3-8B（8.19B 个参数，BF16 master，FP32 矩）每步的主机 DRAM 流量：范数 2 B/参数（16.4 GB），AdamW 22 B/参数（180 GB）；按 60–70 GB/s 是 2.6–3 s，按 50 GB/s 约 4 s。GA>1 时反向本身还给主机 DRAM 加上每个 micro-step 的块梯度 D2H（2 B/参数）和 micro-step 1 起的主机加法（6 B/参数）：8B、GA=4 时每步 55.6 GB D2H、125 GB 加法，与权重的 H2D 共用同一个主机 DRAM。

三个开关都默认关闭，结果都与关闭时逐位相同（见下文“数值”），各在每个进程中第一次用到时读一次环境变量；三者都只在一张卡上起作用（`world_size` 1，没有 ZeRO 分片）：

| 开关 | ledger | 作用 | 默认关闭的原因 |
|---|---|---|---|
| `SUROGATE_FORK_CPU_GRAD_RESIDENT=auto` 或 `<N>` | T121 | 选中的层的块梯度在卡上累加，每个优化器步只在最后一个 micro-step 拷一次到主机 | 占显存（8B 全部 36 层 13.9 GB，4B 7.3 GB） |
| `SUROGATE_FORK_CPU_STEP_PIPELINE=1` | T122 | CPU AdamW 在一个 worker 线程上按张量运行，rank 线程同时排下一步的前向；每次读 master 只等它自己的更新 | 更新的 DRAM 流量与 OpenMP team 会与前向的权重 gather 和 kernel 排队重叠，可能更慢；没有测量 |
| `SUROGATE_FORK_CPU_NORM_IN_BACKWARD=1` | T123 | 每个块梯度张量的平方和在最后一个反向中、它的主机梯度定下来之后就求，优化器步只把各张量的和加起来 | 这遍读取挪进了最后一个反向的拷贝 stream，主机 DRAM 已满时可能拖住下一层的梯度拷贝；没有测量 |

其他值抛出 `std::invalid_argument` 并写出变量名。`SUROGATE_FORK_CPU_GRAD_RESIDENT_MARGIN_MIB`（默认 2048）是 T121 留给卡的余量。

### 范数知道之前能开始什么

精确裁剪要求每个元素的更新读 `grad_scale = token_scale × clip_scale`，`clip_scale = min(1, grad_clip / (范数 × token_scale))`，所以在全局范数知道之前，更新本身的任何一部分都不能开始而不改变结果。能提前的只有范数自己的组成部分：`cpu_gradient_norm_squared` 对每个张量按 T5 的固定块顺序求一个 double，再按名字顺序把张量的和加起来，各张量的和互不依赖，一个张量的主机梯度在最后一个 micro-step 写完之后就能求（T123）。之后更新必须等范数，但更新之间互不依赖，下一步的前向只需要它正在读的那个 master 已经更新（T122）。

没有做的两种：先按不裁剪推测更新、裁剪时回滚（2509.21271 的做法），在 `clip_scale = 1` 的步上逐位相同，但回滚需要被推测的层的旧 master 与矩（BF16 master、FP32 矩每参数 10 字节，8B 全部推测要多 82 GB 主机内存，或者每层读写各一遍、比更新本身还多的流量），而 SFT 的裁剪触发率没有量过（train-native Z11）；用上一步的裁剪系数（stale clip）改变结果，不满足精确裁剪。

### T121：块梯度在卡上累加

上游 `cpu_training` 不给块梯度分配设备存储（`DslGradStore` 构造函数）；每层的梯度写进两个轮换的设备槽之一（`accumulate = false`），每个 micro-step 都 D2H，micro-step 1 起由主机函数加进主机梯度（`accumulate_staged_layer`，T14 是同一表达式的向量化）。

开关打开后，`fork_plan_resident` 在第一个 GA>1 的优化器步的 micro-step 1 开始时选层（这时一次完整的前向与反向已经分配了运行中会惰性分配的 arena 与缓存，`cudaMemGetInfo` 看得到）：按层号顺序，只要这一层的 BF16/FP32 梯度装得进“空闲减余量”且没超过 N 层就选它，第一层装不下就停；为每个选中的梯度在卡上分配一份累加缓冲，打印一行 `[surogate fork T121] resident block gradients: k of L layers, … MiB`。选层的那一步照上游流式，下一步起累加。对一个选中的层，`offload_layer_grads` 在上游 D2H 所用的同一条 stream 上、在同样的 `compute_done`（多卡时 `reduce_done`）等待之后：

- micro-step 0：设备到设备拷贝 槽 → 累加缓冲，并调用 T13 的 `before_copy()` 记下最后一次拷贝会整块覆盖主机缓冲，`zero_rest()` 不会 memset 它；
- 之后的 micro-step：`resident_grad_add` 把槽加进累加缓冲；
- 最后一个 micro-step：加完后把累加缓冲 D2H 到主机梯度；
- 槽的 `d2h_done` 记在设备上的读取之后，槽读完才复用；一步没有走到最后一个 micro-step 就进入优化器时，`wait_all_offloads` 在等待之后、同步之前把所有累加缓冲拷到主机（与 T92 的非块补拷相同）。
- 只有一个 micro-step 的步照上游流式（没有可累加的）。

字节数（8B、GA=4，主机检查中的算术）：D2H 55.6 → 13.9 GB，主机加法 125 → 0 GB，卡上多 152.8 GB 的读写（按 1.6 TB/s 约 96 ms，放在拷贝 stream 上，与反向的计算重叠）。kernel（sm_120a，nvcc 13.5）：每线程 8 个 BF16、128 位读写，34 个寄存器，没有局部内存与调用，SASS 中的 `FADD` 不带 `.FTZ`。

### T122：CPU 更新流水进下一步的前向

`step_cpu_streaming` 照上游求范数、裁剪系数与 `grad_scale`，再调用 `fork/native/src/cpu_step_slot.cpp` 的 `start_step`：按槽的顺序、用上游循环的调用（`get_master`、`get_cpu_grad`、大小检查、按 dtype 与编码选 kernel：FP32 矩时 `prepare_fp32` 是上游的三个分支，测试逐句 pin；T38 的 8-bit 状态时 `CpuAdamWCheckpoint::prepare_8bit`，`step_8bit` 就是 `prepare_8bit()()`）准备好每个槽的调用。准备第 k 个槽时抛出的错误（大小不符、不支持的 dtype）先在 rank 线程上运行准备好的前 k 个槽再抛出，状态与异常都与上游的循环相同（上游更新前 k 个后在第 k 个抛出）。否则每个 master 成为 `UpdatePipeline` 的一个任务，`step_cpu_streaming` 照上游做 `invalidate()`、`sync_work_from_master()`、记录 `OptimizerDone` 后返回。

worker 线程由 rank 线程创建（继承它的 CPU 掩码），OpenMP 并行区加入 grad store 的 serial group（与 T14 的主机函数相同；T122 或 T123 打开时 rank 线程从 micro-step 0 起也加入），三者的并行区从不同时运行。worker 一次运行一个任务：有读者在等的任务先运行，否则按下一步前向的顺序（embedding、`blocks[0]`、`blocks[1]`、…，其余最后；槽本身是 `DslParamStore` 的名字排序，`blocks[0]`、`blocks[10]`、…）。读者：`DslWeightManager` 在 `gather_block` 与 `gather_non_block` 的每次转换之前（捕获中的 stream 改为等全部）、在 `get_master`、`synchronize_master`、`gather_full_master`、`sync_work_from_master` 与 `iterate_tensors`（checkpoint 的保存与加载、导出）中先调用 `wait_master`，`get` 交出 master 本身时（cpu_training 下 Gemma4 的 PLI embedding 没有 work 副本，embedding kernel 直接读映射的 pinned master，也从不 gather）同样先等；T21 的矩容器 `MomentContainer::iterate_tensors` 与 `DslGradStore::start_micro_step(0)`（下一步第一次写主机梯度之前）调用 `drain_all`。`handle_layer_start(l)` 在排队第 l 层的计算之前先调用预取的 `gather_block(l+1)`，所以 rank 线程在第 l+1 层的更新上阻塞时，第 l 层的计算也还没排队：滞后一层（模型中计入了）。

生命周期与异常：`Impl` 的成员 `fork_pipeline` 声明在 `cpu_state` 与 `cpu_checkpoint` 之后，先析构（析构时等任务做完）；`DslModel` 先析构 `mOptimizer`，再析构 `mWeightManager` 与 `mGrads`。rank 线程上的异常（下一步前向中的 OOM、KeyboardInterrupt）不影响 worker，之后任何读状态的地方都先等待，看到的是完整的更新，与串行步之后相同。任务内部的异常（AdamW 循环里没有会抛出的操作，能抛出的检查都在准备阶段）会让 worker 停下，在下一次等待或 drain 时抛出一次；这时已更新的槽不是上游的槽前缀，这是唯一与串行不同的情形。

### T123：最后一个反向中求各张量的范数

最后一个 micro-step 中，grad store 在一层的主机梯度最后一次写入之后（GA=1 时 micro-step 0 的 D2H，否则 T14 的主机加法，T121 的层是累加缓冲的 D2H），在同一条 stream 上排一个主机函数 `NormPartials::run_layer`，之后记录 `wait_all_offloads` 等待的 `accum_done`。主机函数对每个张量调用上游的 `cpu_gradient_norm_squared`（只给它这一个张量，返回 0.0 + 该张量的和 = 该和），所以由同一段编译后的代码、同样的开关（T39）求和。`step_cpu_streaming` 改为调用 `combine()`：按上游的方式访问名字（顺序相同，缺失或空的跳过，见过的指针跳过），这一步（`begin_step()` 的代）求过的张量取存下的和，其余（非块梯度、提前结束的步、失败的主机函数）当场调用上游函数。打开时打印一行 `[surogate fork T123] block gradient norms taken during the last backward`。

### 数值

- T121：BF16 梯度逐位相同。上游第 k 个 micro-step 之后的主机梯度是 h_k = bf16(float(h_{k−1}) + float(s_k))，h_0 = s_0；卡上是 acc_k = bf16_add(acc_{k−1}, s_k)，acc_0 = s_0；`bf16_add` 是主机函数的表达式（单精度加法就近舍入，设备上用编译器不收缩的 `__fadd_rn`；`surogate-common` 的 CUDA 选项没有 `--use_fast_math`，次正规数保留，主机上没有 FTZ/DAZ 时也一样；就近舍入到偶数，NaN 一律 0x7fff），主机检查在全部 2^32 个操作数对上与上游的转换和 T14 的循环逐位比较，并比较主机梯度：`cpu_grad_resident_protocol_check.cpp` 运行 grad store 实际调用的协议函数（`cpu_grad_resident.h` 中的 `begin_step`、`should_plan`、`layer_plan_inputs`、`layer_entries`、`all_entries`、`offload_layer`、`flush`；grad store 的成员只查张量并把请求转给 CUDA，源码 pin 检查），对照上游主机路径的模型（真实的 T13 记录器，BF16 与 FP32 张量，memset 模式开与关，提前结束与 GA=1 的步），另查每层的字节数与 dtype 资格、提前结束的步把每个常驻层都拷回主机，并对头文件的八个植入变异各编译运行一次，每个都必须失败。FP32 梯度除 NaN 的 payload 外相同（设备返回规范 NaN，x86 传播操作数的 payload），与 T14 对 FP32 的说明相同。
- T122：masters、两种编码的矩、范数与 checkpoint 文件都与串行逐位相同：每个任务是一次上游 AdamW 调用，写自己的 master 与矩（T21 布局中互不重叠），读到 `drain_all` 之前没人写的梯度；循环中每个元素由一个线程按自己的输入计算，任务顺序与 team 大小都不改变任何一位（T5、T15、T38）。worker 的写入在 `wait_master` 返回之前完成（互斥锁的 release/acquire），读者的转换在返回之后才排队，它的 H2D 读到的是更新后的字节。主机检查对照上游循环的副本（Python 测试逐句 pin），覆盖两种编码、BF16 与 FP32 master、tied 与不 tied、1、3、4 个线程（模型的隐藏维是 192，qkv 与 down 的槽超过 65536 个元素的并行阈值，有 team；embedding、lm_head 与 norm 低于阈值；线程数同时设在参照所在的线程和 worker 线程上；检查确认 worker 大槽的 team 不超过要的线程数，并在 min(要的线程数, worker 掩码中的 CPU 数 / 2) ≥ 2 时（即 4 个以上 CPU）确实有多于一个线程：`OmpTeam` 把掩码中的 CPU 分给刚运行过并行区的线程（参照所在的线程可能算一个），所以 2 或 3 个 CPU 时 team 可以是 1），一个读者在每次等待返回时立即比较字节，以及 checkpoint 读矩、三种异常（含第一个任务失败时正在等它的读者收到异常）与忙时析构。
- T123：范数逐位相同（同样的 double 按同样的顺序相加）；对照上游函数检查 tied 与不 tied、BF16 与 FP32、缺失与空的名字、特殊值、1–4 个线程，以及上一步的旧和不被读到。

### 与已有开关的组合

- T13：T121 在 micro-step 0 为累加的层调用 `before_copy()`，`zero_rest()` 不清零它们（模型检查 T13 清零的字节不多于上游）；`SUROGATE_FORK_HOST_GRAD_MEMSET=1` 时照旧在步开始 memset，结果相同。
- T14：未选中的层照旧走主机加法；`SUROGATE_FORK_GRAD_D2H_STREAM=1` 时 T121 的拷贝与加法、T123 的主机函数都在 grad store 自己的 stream 上，否则在 `side_stream` 上（与权重预取同一条）。T122 的 worker 与 T14 的主机函数在同一个 serial group 中，并行区从不同时运行；但 rank 线程在这些并行区之外仍在运行（排 kernel 或自旋），所以 T14 的主机函数和 T123 的主机函数都留一个 CPU 给它。T122 的 worker 仍拿满份额（rank 线程在 `wait_master` 中睡在互斥锁上，排前向时却在运行），留不留待第 5 步实测，没有改。
- T15、T38、T39：T122 的任务调用的就是这些开关选中的循环（T15 的向量化、T38 的 8-bit 编码），T123 调用的就是 T39 作用的求和；结果的类别不变（T38 仍是结果不同类，与它自己关闭时比较）。
- T10、T21、T92：tied head 的 master 只有一个任务，读 lm_head 时等的就是 embedding 的那个；T21 的保存与恢复先等待；T92 的跳过路径不读 master，不等待，第一次转换前等待。
- 多卡、ZeRO 与 CUDA graph：三者都不起作用（`cpu_training` 的配置本来就关闭 graph；T122 在捕获中的 stream 上不启动）。T93、T100 的探测训练器各有自己的优化器与流水线，析构时等完。
- T121 的显存：`auto` 在第一个 GA>1 的优化器步的 micro-step 1 读一次 `cudaMemGetInfo`，取到只剩 `SUROGATE_FORK_CPU_GRAD_RESIDENT_MARGIN_MIB`（默认 2048）为止，直到 grad store 析构才释放。之后才分配显存的东西只剩这个余量：另一种形状的评估、晚分配的 arena 与缓存、同一张卡上的其他进程。要给它们留地方时调大余量，或写层数 `<N>` 让占用有上限。
- T93（`recompute: auto`）：探测训练器跑的是本次运行的 GA，T121 打开时它自己的 grad store 会在探测的第一个 GA>1 步占去空闲显存，探测量到的就只是 T121 的余量，所以 `cpu_training` 加 `SUROGATE_FORK_CPU_GRAD_RESIDENT`（非 0）时 auto 不探测、直接选 true（`surogate/_fork/recompute_auto.py` 的 `blockers`，`test_cpu_training_with_resident_gradients_is_not_probed`）。C8 的配置开着 `offload_saved_tensors` 与 `offload_residual`，本来就不探测。
- T94（按空闲显存定 rollout lane）：组合不会出现，原生 co-located GRPO 拒绝 `cpu_training`（`surogate/grpo/native_colocate.py` 的 `validate_configs`）。
- T100（自动最大 micro-batch）：同 T93，它的探测若带着 T121 跑，量到的也是 T121 的余量，所以 `cpu_training` 加 `SUROGATE_FORK_CPU_GRAD_RESIDENT`（非 0）时它不探测，保持配置里的划分（`surogate/_fork/micro_batch_auto.py` 的 `blockers`，`test_cpu_training_with_resident_gradients_keeps_the_split`）。同理 T101 在第一步之后的提示（`cpu_training` 下空闲显存还多、建议 `SUROGATE_FORK_MICRO_BATCH=auto`）在 T121 打开时不打印：T121 把空闲显存留在它的余量附近，常驻层的梯度不再每个 micro-step 去主机，而它建议的规划器在这里什么也不做（`test_the_warning_never_recommends_a_planner_that_would_not_run`）。
- T117（`SUROGATE_FORK_KEEP_ATTENTION`）：它在 micro-step 0 的前向就把空闲显存压到它的余量（默认 max(2 GiB, 6%)），T121 在 micro-step 1 才读空闲显存，可能一层也不常驻。没有分配份额；T117 有槽时 T121 的计划行之后多打一行，写出槽占的 MiB，要给 T121 留地方就调大 `SUROGATE_FORK_KEEP_ATTENTION_MARGIN_MIB`。

### 一步的离散事件模型（估计，不是测量）

`python3 fork/native/bench/cpu-step-overlap/model.py`（只用标准库，0.4 s）按代码路径搭出一步的任务图：MainStream、`side_stream` 的 H2D、grad store 的 D2H stream、rank 线程与 T122 的 worker 是按序执行的通道；主机 DRAM 与 PCIe 的两个方向是共享资源（按 max-min 公平分配，每个 CPU 循环以 DRAM 速率为上限，拷贝以 PCIe 速率为上限）；两个预取槽、两个梯度槽、反向复用前向留下的两层、T92 的非块拷贝、T122 的一层滞后都按代码计入。输入（全部是假设，打印在输出第一行）：GEMM 150 TF，PCIe 每个方向 45 GB/s，主机 DRAM 65 GB/s，卡上 1.6 TB/s；Qwen3 的形状来自 Hugging Face 的 config（4B tied，8B 不 tied）。“等待”是最后一个反向 kernel 到下一步第一个前向 kernel 的空隙，“卡空闲”是一步中卡上没有前向、反向与 head kernel 的时间。

| 配置（FP32 矩） | 基线（T13–T15、T92 开） | T123 | T122 | T122+T123 | T121（全部层） | T121+T122+T123 |
|---|---:|---:|---:|---:|---:|---:|
| 8B，GA=4，每个 micro-step 4096 token | 10.09 s（等待 3.13 s） | −0.7% | −1.9%（等待 0.69 s） | −2.5% | −0.3% | −4.3%（等待 0.47 s） |
| 4B，同上 | 5.23 s（等待 1.53 s） | −1.0% | −2.0% | −3.0% | −0.1% | −4.2% |
| 8B，GA=1，每个 micro-step 16384 token | 9.89 s（等待 3.12 s） | −2.1% | −13.6% | −15.7% | — | — |
| 4B，同上 | 5.22 s（等待 1.53 s） | −2.1% | −13.7% | −15.8% | — | — |

T38 的 8-bit 状态（10.25 B/参数）时：8B GA=4 基线 8.61 s，T121+T122+T123 −5.0%。主机 DRAM 带宽的敏感性（8B，GA=4，基线 → 三者一起）：50 GB/s 时 11.63 → 10.58 s（−9.1%），40 GB/s 时 13.64 → 11.60 s（−15.0%，其中 T121 单独 −12.1%），80 GB/s 时 9.50 → 9.09 s（−4.4%）；PCIe 30 GB/s 与 45 GB/s 差别不大（`model.py --sweep`、`--dram 40`）。

上表没有计入激活的卸载：卡上各行的基础配置 `examples/training/cpu-offload.yaml` 打开了 `offload_residual` 与 `offload_saved_tensors`，它们在前向中 D2H、在反向中 H2D，与 T122 重叠的那段前向共用 PCIe 与主机 DRAM。`model.py --act-bytes B` 把它加进来：每层每个 micro-step 前向之后 D2H B × token 字节（两个缓冲，第 l 层的前向等第 l−2 层的 D2H），反向之前提前一层 H2D 同样的字节。只算 residual 时 B = 2 × hidden（BF16；8B 是 8192，4B 是 5120）；`offload_saved_tensors` 在 recompute 下另外卸载多少，这里没有数过。8B、GA=4、FP32 矩：B = 8192 时 T122 −1.7%、T122+T123 −2.2%、三者一起 −4.1%（不计时 −1.9%、−2.5%、−4.3%）；B = 32768（residual 的 4 倍，假设）时分别是 −1.1%、−1.1%、−3.6%。GA=1、16384 token：B = 8192 时 T122 −12.8%、T122+T123 −15.0%（不计时 −13.6%、−15.7%）。这在一个方面仍偏乐观：上游在 MainStream 上恢复 saved tensors（`CompiledExecutor::handle_layer_start`），恢复还会与反向 kernel 串行，模型没有算这一点。

哪一部分等待消失了：

- 精确裁剪下，更新只能与下一步第一个 micro-step 的前向重叠（后面每个 micro-step 也要读更新后的权重）。8B 每层的更新约 4.25 GB、65 ms，每层前向（4096 token）约 10.5 ms：GA=4 时前向一共约 0.4 s，只盖住约 2.8 s 更新中的一小段，等待从 3.13 s 降到 0.69 s，但卡在前向中逐层等更新，一步只短 1.9%。GA=1、16384 token 时前向约 1.5 s，一步短 13.6%。所以 T122 的收益取决于“下一步第一个前向”的长度，不取决于 GA 的 token 总数。
- T123 去掉的是块梯度那一遍范数（8B 13.9 GB、约 0.21 s）中没被反向盖住的部分；非块的 2.5 GB 仍在步末。
- T121 在主机 DRAM 充足（65 GB/s）时几乎没有作用：8B 每层反向约 31.6 ms，GA>1 时每层 1.93 GB 的主机流量（H2D 0.39 + D2H 0.39 + 加法 1.16 GB）约 61 GB/s，刚好藏在反向下面；DRAM 越慢收益越大（50 GB/s 时 −5.7%，40 GB/s 时 −12.1%）。与 T122 一起时它还给更新腾出 DRAM，三者一起比 T122+T123 多 1.8 个百分点。
- 模型没有计入：CPU 线程之间的争用（worker 的 team 与 rank 线程排 kernel、等待 GPU 时的自旋），PCIe 的实际带宽与 `asyncEngineCount`，L3 缓存，以及反向中 kernel 的实际速率。

### 在 RTX 5090 上测量（未验证）

配置 C8 与上文“cpu_training 主机端步”相同（`examples/training/cpu-offload.yaml` 改为 `model: Qwen/Qwen3-8B`、`max_steps: 20`），C4T 换成 `Qwen/Qwen3-4B`。目录表中的行是 `T121`、`T122`、`T122-ga1`、`T123`、`T121-T123-{qwen3-8b,qwen3-4b}`（`fork/card/experiments.toml`）。

1. 先量机器：`nvbandwidth` 的主机–设备双向带宽与 `deviceQuery` 的 `asyncEngineCount`（train-native Z8），主机 DRAM 带宽（Intel PCM 或 AMD uProf）。用量到的数重跑 `model.py --dram <GB/s> --pcie <GB/s>`，把预期写进结果。
2. 逐位：每个开关单独与三者一起，各跑 C8 20 步（基线先连跑两次确认可复现）；每步 loss 与梯度范数应逐位相同。再加 `save_steps: 10` 跑到第 10 步，用 `resume_from_checkpoint: true` 续跑到 20 步，第 11–20 步也应逐位相同；checkpoint 中权重与矩分片的 sha256 应与基线相同（T122 的保存在更新做完之后）。任何一位不同就否定对应的 topic，回退是不设开关。
3. 时间：C8 与 C4T 每种设置 3 次，取第 6–20 步 `step_ms` 的中位数；`T122-ga1` 用 `per_device_train_batch_size: 8`、`gradient_accumulation_steps: 1`（放不下时降到 4，记下 token 数）。与模型的预期对照：GA=4 时 T122 应只快约 2%，GA=1 时约 14%；差得多时用 nsys（`-t cuda,osrt -s cpu`）看最后一个反向到下一个前向的空隙、前向中各层之间的等待，以及 worker 线程的 CPU 占用。
4. 显存：T121 的一行写出的层数与 MiB；`log_gpu_util: 1` 的最小空闲应大于 0，20 步内不应 OOM。T122、T123 不分配显存，最小空闲应与基线相同。
5. 线程：训练时 `top -H -p <pid>` 与 `grep -H Cpus_allowed_list /proc/<pid>/task/*/status`，worker 与它的 team 线程应在 rank 线程的掩码内；rank 线程排前向时 worker 的 team 是否与它争同一个 CPU（与 T14 第 2 项的检查相同），争的话记下，作为把 worker 的 team 减 1 的依据（`set_omp_serial_group_beside`，T123 的主机函数已经这样做）。T123 的主机函数在最后一个反向中运行，rank 线程同时在排反向或自旋等待，与 T14 的主机加法相同，所以它的 team 留一个 CPU 给 rank 线程（`NormPartials::run` 用 `set_omp_serial_group_beside`；第一版用 `set_omp_serial_group`，拿满组的份额）；team 大小不改变 `ordered_block_sum` 的任何一位。这里也看它是否真的比满份额快：4 vCPU 虚拟机上的依据只是 T14 的测量（rank 线程自旋时 team 3 比 4 快），对 T123 未测。
6. 没有 work 副本的 master（T122）：有逐层输入的 Gemma4 模型（PLI embedding 在 `cpu_training` 下由 embedding kernel 直接读映射的 pinned master，`DslWeightManager::get` 交出它之前等更新），全参 `cpu_training`、GA=1 与 GA=4 各跑 5 步，开与不开 `SUROGATE_FORK_CPU_STEP_PIPELINE=1`，每步 loss 与梯度范数应逐位相同，两次重复也相同；有一位不同就否定 T122。

### 复现（本机）

`fork/dev test patches` 中的 `fork/patches/tests/native/test_cpu_step_overlap.py`（需要 T21 主机检查所需的 CUDA 头文件、libcudart 与 fmt/json 头文件，没有时跳过；不需要 GPU）。本机（4 vCPU KVM 虚拟机，与其他会话共用）上 37 项全部通过，主机程序约 15 s，其中 2^32 个操作数对的比较占大部分。四个改动的上游编译单元（`dsl_grad_store.cpp`、`dsl_weight_manager.cpp`、`adamw_8bit_optimizer.cpp`）与 fork 的 `cpu_grad_store_fork.cpp`、`cpu_step_pipeline.cpp`、`cpu_step_slot.cpp`、`cpu_norm_partials.cpp`、`cpu_adamw_checkpoint.cpp` 用 `surogate-common` 的编译命令（g++ 13，`-O3 -std=gnu++20 -fopenmp`）编译通过，`cpu_grad_resident.cu` 用 nvcc 13.5 按 sm_120a 编译并读过 SASS；没有链接整个训练库，GPU 上没有运行过。

## cpu_training 的 embedding 更新拆成两半（T137）

建立在 T122 之上。T122 把 CPU AdamW 按张量流水进下一步的前向，顺序是下一步前向的读取顺序：embedding 第一。不 tied 的 embedding 整张表的更新（Qwen3-8B：151936 × 4096 个参数，BF16 master、FP32 矩时每个参数 22 B，主机 DRAM 流量 13.7 GB，65 GB/s 下约 0.21 s）排在 `blocks[0]` 之前；而 `DslGradStore::start_micro_step(0)` 在下一步的反向开始前要等全部任务做完，所以只要更新总时间长于前向，这 0.21 s 就整段算在卡的等待里。下一步的前向只读它的 token id 那几行（16384 个 token 最多 16384 行，通常只占 151936 行的几个百分点）。每一行这一步都要更新（矩的衰减、weight decay），但其余各行在下一步反向把 embedding 梯度拷回主机之前没有人读。

| 开关 | ledger | 作用 | 默认关闭的原因 |
|---|---|---|---|
| `SUROGATE_FORK_CPU_EMBED_SPLIT=1`（要与 `SUROGATE_FORK_CPU_STEP_PIPELINE=1` 一起） | T137 | embedding 的更新拆成两个任务：下一步前向读的行先做、只拷这些行；其余的行推迟，可以在下一步的反向中做 | 剩下那半与反向的梯度 D2H、T123 的范数争主机 DRAM；按行拷贝改由一个读映射主机内存的 kernel 做；都没有在卡上测过 |

只读一次；空、`0` 关闭，`1` 打开，其他值抛出 `std::invalid_argument` 并写出变量名。cpu_training 下 grad store 建流式缓冲时就读它（不论 T122 开没开），所以错值在第一步之前就被拒绝。第一次拆分时 stderr 打印一行 `[surogate fork T137] embedding update split: ...`。开着却什么也不做时也打印一行说明原因（每个原因一次）：T122 没打开（`... does nothing: it splits T122's pipelined update ...`，建缓冲时）；构建的基线 ISA 带 FMA（上游 AdamW 循环在那里可能按起点不同而收缩出不同的位，`... is ignored ...`）；T38 的 8-bit 状态（`... does nothing: the CPU AdamW state is 8-bit (T38) ...`）；第一步之前没有前向按行 gather 过未绑定的 embedding，例如 LM head 与 embedding 绑定的模型（Qwen3-4B）、`resident_nonblock`、分片的 master 或被捕获的前向（`... split nothing in the first step ...`）。

### 做了什么

1. 权重管理器第一次为主 embedding（不 tied、`cpu_training`、不分片、不在捕获中）走 `gather_non_block` 时，把它的 master 登记为“可按行收集”（`cpu_embed_split::declare`）；权重管理器析构时撤回登记（`undeclare`），所以同一进程里后来的训练器（T93、T100 先建的探测训练器之后）分到同一个 pinned 地址的 master 不会被拆。之后每一步 `start_step` 遇到这个槽，若是 FP32 矩（T38 的 8-bit 状态按组量化，组会跨行，不拆）、二维、且循环满足上面的 ISA 条件，就做两个任务，调用的仍是上游为这个槽选的那个函数（`prepare_fp32_range`：同样的 dtype 分支，只是带元素偏移）：
   - 行任务：不在默认顺序里，只有读者等它时才运行；
   - 余下任务：标为“推迟”，排在默认顺序的最后，而且行任务没跑之前不会被默认顺序选中（除非有读者等它）。
2. 前向的 `gather_forward_non_block_weights` 从请求的 `token_ids` 拷贝（主机 → 设备、int32、大小相同）取出这一步前向的主机 id 与设备 id，在它的 gather 期间放在本线程上（`ForwardIds`）。embedding 的 gather 先把主机 id 交给拆分（`post_ids`）：行任务还没开始时这些 id 并入行集合 S 并被接受；之后只有全部 id 都已在 S 中才接受。接受后只等行任务（`wait_master_but_deferred`），行任务按升序更新 S 的每一行；然后一个 kernel 按设备 id 从映射的 pinned master 读这些行写进 work 缓冲（dtype 转换与 `convert_dtype` 是同一个表达式 `static_cast<Dst>(src)`）。被拒的 id、没有主机 id 的前向（例如 decode）、master 不是映射内存，以及其他读者（`get_master`、checkpoint、tied head、导出），都走原来的路：等两个任务都做完再整表转换。
3. 余下任务更新 S 之外的每一行。它在 worker 做完其他所有任务与行任务之后运行，即前向的后段或下一步的反向中：`start_micro_step(0)` 改调 `drain_for_micro_step(0)`，不等推迟的任务（打开 T13 的上游 memset `SUROGATE_FORK_HOST_GRAD_MEMSET=1` 时仍等全部，因为它紧接着把所有主机梯度清零）；会写主机梯度的 `offload_non_block_grads`（反向末尾 embedding 梯度的 D2H）与 `wait_all_offloads`（T13 的 `zero_rest`）开头 `drain_all`；之后的 micro-step 也等全部。余下任务在反向中运行时与 T123 的主机函数同时跑，所以它的 OpenMP 并行区临时离开 grad store 的 serial group，两边互相算作共享者（`omp_team.h`）。

### 数值：逐位相同

每一行每一步正好更新一次，调用的是上游循环为这个槽调用的同一个函数，参数相同，只是范围是行的区间；每个元素只由它自己的 master、梯度和矩算出。条件是元素的结果不依赖调用从哪里开始：基线 ISA 没有 FMA 时，上游循环与 T15 的循环都只做单独舍入的 IEEE 运算（T5 的 team 切分本来就依赖这一点）；ISA 带 FMA 时不拆（见上）。前向拷的行在拷贝排队之前已经更新（等待在 worker 写完之后返回，互斥锁的 release/acquire）；余下任务只写 S 之外的行，kernel 只读 S 中的行，因为设备 id 就是建出 S 的那些主机 id 的字节（同一个 `token_ids` 拷贝，在同一条 stream 上排在 gather 之前）。重复的 id 与 [0, V) 之外的 id 两边都忽略（上游的查表 kernel 对后者本来就越界读）。work 缓冲中 S 之外的行是旧字节；`cpu_training` 下这块缓冲与 lm_head 共用，lm_head 的 gather 本来就会覆盖它，之后没有读者不经重新 gather 就用 embedding 的 work 副本（T92 的复用记录在按行拷贝后丢掉，`forget_work`）。masters、矩、范数、checkpoint 与串行步逐位相同。

### 内存

主机：每个拆分一个 V 字节的行标记（Qwen3 是 152 KB）；不需要第二块 embedding 梯度缓冲，因为写那块缓冲的 D2H 之前先等余下任务做完。显存：没有新的分配。

### 估计（不是测量）

`fork/native/bench/cpu-step-overlap/model.py` 加了一行策略“T122+T123+T137 (5% rows)”：行的那部分（行的比例是输入）先更新、前向只拷这些行，余下的排在 lm_head 之后，必须在下一步非块梯度的 D2H 之前做完。GA=1、16384 token、FP32 矩、PCIe 45 GB/s：

| 配置 | T122+T123 | 加上 T137（5% 行） |
|---|---:|---:|
| 8B，GEMM 150 TF，DRAM 65 GB/s | 8.34 s | 8.13 s（−0.21 s，−2.5%） |
| 8B，GEMM 180 TF，DRAM 65 GB/s | 7.47 s | 7.27 s（−0.21 s，−2.8%） |
| 8B，180 TF，DRAM 55 / 75 GB/s | 8.03 / 7.07 s | −0.24 / −0.18 s |
| 4B（tied） | 4.40 s | 不变 |

行的比例取 2% 或 11% 时差别在 0.03 s 以内（8B，180 TF，65 GB/s：−0.215、−0.194 s）。GA=4（C8）时同样约 −0.21 s（9.84 → 9.63 s，150 TF），但 micro-step 1 起的前向要读其他 id，要等余下任务做完。8-bit 状态（T38）与 tied 的 4B 没有收益：前者不拆，后者的 head 在前向末尾读整张表，等两个任务。模型没有计入：映射内存读取的实际速率、余下任务在反向中与梯度 D2H 和 T123 争 DRAM 时反向本身是否变慢。

### 同一工作包中没有实现的两项

- T138（前几块的优化器状态常驻显存、在卡上做逐位相同的 AdamW）：后来做了，做法与这里原先设想的不同：只把矩放到卡上（8 B/参数），master 与梯度留在主机、由 kernel 经映射指针读写，见 [T138](#cpu_training-前几块的-adamw-矩留在卡上t138)。
- T139（预期不裁剪时在反向中先做更新，写进第二套状态，范数确定不裁剪再切换）：需要每个推测的张量多一套 master 与矩（10 B/参数，8B 全部推测时约 +76 GB 主机内存），并且在提交时原子地切换所有读者用的指针：T122 的登记表与预取源以 `master.Data` 为键，`gather_block`、`gather_non_block`、`iterate_tensors`、T21 与 checkpoint 都直接持有这些指针。不裁剪的步占多少（p）也还没从日志里量过。这一轮没有做。

### 在 RTX 5090 上检查（未验证）

目录表中的行是 `T137-ga1`（`fork/card/experiments.toml`）：与 `T122-ga1` 相同的配置（`examples/training/cpu-offload.yaml`，Qwen3-8B，`per_device_train_batch_size: 8`、`gradient_accumulation_steps: 1`，20 步），A 侧 `SUROGATE_FORK_CPU_STEP_PIPELINE=1 SUROGATE_FORK_CPU_NORM_IN_BACKWARD=1`，B 侧再加 `SUROGATE_FORK_CPU_EMBED_SPLIT=1`。

1. 正确性：`csrc/build/integration-tests '[embed-split]'`（按行拷贝的行与整表 `convert_to_work` 逐位相同，其余行不动，只等行任务）。再跑 A、B 两侧各 20 步，每步 loss 与梯度范数应逐位相同；加 `save_steps: 10` 时第 10 步 checkpoint 中权重与矩分片的 sha256 应相同。有一位不同就否定 T137。
2. 时间：每侧 3 次，第 6–20 步 `step_ms` 的中位数。估计 B 比 A 短约 0.2 s（约 2.5%）；在噪声之内不算否定，B 更慢就否定（看 nsys 中 embedding 的拷贝 kernel 的时间、余下任务落在反向中时反向各层是否变慢）。
3. B 侧日志里应有 `[surogate fork T137] embedding update split`；没有就说明没拆，这一行不算数，日志里另一行 `[surogate fork T137] ...` 会写出原因（T122 没开、ISA 带 FMA、T38 的 8-bit 状态，或第一步之前没有按行 gather）。
4. 显存：B 与 A 的最小空闲应相同。

### 复现（本机）

`fork/patches/tests/native/test_cpu_step_overlap.py`：主机程序加了 12 项（开关解析、按需与推迟任务的等待语义、拆分接受 id 的规则、BF16/FP32 master 与 1–4 个线程下拆分与上游循环逐位相同、没有前向时等两个任务、余下任务之后的 id 被拒、后一个槽出错时的上游前缀、只拆登记过的 master），另有 pin 检查上游的四处 hook 与 `gather_rows` 的顺序。三个改动的上游编译单元（`dsl_grad_store.cpp`、`dsl_weight_manager.cpp`、`compiled_ops_execute_forward.cpp`）与 fork 的 `cpu_embed_split.cpp`、`cpu_step_slot.cpp`、`cpu_step_pipeline.cpp` 用 `surogate-common` 的编译命令编译通过，`cpu_embed_split.cu` 用 nvcc 13.5 按 sm_120a 编译并读过 SASS；GPU 上没有运行过。

## cpu_training 前几块的 AdamW 矩留在卡上（T138）

建立在 T122 之上。T122 让 worker 按下一步前向的读取顺序（embedding、`blocks[0]`、`blocks[1]`、……）在主机上逐张量做 AdamW，`gather_block(l)` 等块 l 的更新做完。每个块参数要 22 B 主机 DRAM 流量（BF16 master 读写 4 B、FP32 m 与 v 读写 16 B、BF16 梯度读 2 B）。卡的等待是 max_l（块 0..l 的主机更新时间之和 − l × 每层前向时间）：队列最前面的块决定它。把前 k 块的更新从主机队列里拿掉，后面每一块的累计时间都少 k 块的更新时间。

| 开关 | ledger | 作用 | 默认关闭的原因 |
|---|---|---|---|
| `SUROGATE_FORK_CPU_RESIDENT_STATE=auto` 或 `=<N>`（要与 `SUROGATE_FORK_CPU_STEP_PIPELINE=1` 一起）；`SUROGATE_FORK_CPU_RESIDENT_STATE_MARGIN_MIB`（默认 2048） | T138 | 块 0、1、2、…… 的 FP32 矩放在显存里（每参数 8 B），由一个设备 kernel 按上游的表达式逐位相同地更新；梯度与 master 仍在主机的 pinned 内存里，kernel 经映射指针读写 | 占去第一步之后的空闲显存（只留余量）；kernel 读写映射主机内存的速率、它们在优化器步与下一步前向之间单独占用的时间都没有在卡上测过 |

只读一次。空、`0` 关闭；`auto` 能放下的块都放；正整数 N 最多放 N 块；其他值（`-1`、`1x`、`00`、`on`）抛出 `std::invalid_argument` 并写出变量名。cpu_training 下 grad store 建流式缓冲时就读两个变量，`SFTConfig` 建配置时 `surogate/_fork/switch_values.py` 也按同样的规则拒绝错值，都在第一步之前。打开时第一步打印一行 `[surogate fork T138] AdamW moments of blocks 0-<k-1> resident on the card: <k> of <L> blocks, ...`（显存、空闲、余量和选择在哪里停下）。开着却什么也不做时打印一行说明原因（每个原因一次）：T122 没打开或不止一张卡（建缓冲时）；T38 的 8-bit 状态；构建的基线 ISA 带 FMA；空闲显存不超过余量、块 0 的某个张量 dtype 组合不受支持、某个 master 没有映射指针；以及后来某个槽与计划不符、矩已交还主机（见下）。

### 做了什么

1. 计划：第一个流水的优化器步（`step_cpu_streaming` 的 T122 分支，此时已经跑过一次前向与反向，`cudaMemGetInfo` 看得到各 arena）里，`plan_layers` 从块 0 开始依次取块，条件是块的每个张量都是受支持的 dtype 组合（FP32 master + FP32 或 BF16 梯度、BF16 master + BF16 梯度，即上游三个 FP32 矩分支），矩（每张量两个 FP32 数组，各按 256 B 对齐）放得进“空闲 − 余量”，且没超过 N。第一个不满足的块结束选择：只有前向顺序的前缀能缩短主机队列的前端。选中的块的矩先从主机数组拷上卡（第一步是零，续训时是读进来的值），之后卡上的副本是最新的。
2. 每一步：`step_resident`（`cpu_step_slot.cpp`）在 `start_step` 之前运行。它先按 `start_step` 的检查核对每个槽（大小、dtype 组合）；然后在 MainStream 上记一个事件，在自己的 stream 上等它，按块的顺序（块 0、1、2、……；不是 T21 的槽顺序，那是排序后的名字，`blocks[10]` 排在 `blocks[1]` 之前）给每个常驻张量发一个 kernel，每块之后记一个事件。kernel 的网格最多 32 个块、每块 256 线程（RTX 5090 有 170 个 SM）。kernel 经 `cudaHostAllocMapped` 的映射指针读主机的梯度与 master（cpu_training 的 master 与主机梯度都是这样分配的），读写卡上的矩，把新 master 写回主机的 pinned master。之后 `start_step` 跳过这些槽（`owns_slot`，按优化器的 checkpoint 对象区分，避免同名的探测训练器混淆），其余照 T122 进 worker。这些 kernel 不与下一步前向重叠：`MultiGPUPyTrainer::update_with_config`（`py_train.cpp`，trainer 与 distributed 的每条路径都走它；cpu_training 下 `UseCudaGraphs` 被强制关闭，没有别的路径）在优化器之后调用 `cudaDeviceSynchronize`，它也等 T138 的 non-blocking stream，所以 rank 线程要等所有常驻块的 kernel 做完才返回、才开始排下一步的前向。kernel 在优化器步与第一个前向 kernel 之间单独在卡上运行，不与前向的 GEMM 共用 SM；T122 的 worker 在这段时间里照旧在主机上更新块 k 及以后的块，收益来自这条主机队列变短。
3. 读者：主机上的 master 仍是所有人读的那一份。`gather_block` 的 T122 那一行改调 `wait_master_for_copy(master, stream)`：T122 的任务照旧在主机上等，常驻块只让拷贝的 stream 等这块的事件（rank 线程不阻塞；stream 正在被捕获时改为主机等）。其他主机读者（`get_master`、权重的 `iterate_tensors`、`synchronize_master`……）经 `wait_master` 在主机上等这块的事件；每个 drain（`start_micro_step`、`offload_non_block_grads`、`wait_all_offloads`、T21 的容器）等 T138 的 stream。这些都是 T122 已经调用的入口，T138 只是在 `cpu_step_pipeline` 里登记了外部等待（`set_external_waits`）。下一步反向里块 l 梯度的 D2H 排在块 l 的前向之后，而前向等过 kernel。
4. checkpoint：T21 的 `MomentContainer::iterate_tensors` 在交出张量之前先把常驻槽的矩从卡上拷回它的主机数组（`moments_to_host`）；`begin_load`/`finish_load` 先拷回、再把主机数组标成较新的一份，下一步重新上传。一个槽后来与计划不符（大小或 dtype 变了）时，矩先拷回主机、释放显存，这个优化器之后全部走主机，`start_step` 抛出上游的错误、留下上游的前缀。

### 数值：逐位相同（FP32 结果为 NaN 时 payload 可能不同）

kernel 对每个元素做 `adamw_elem`：上游 `cpu_adamw.cpp` 三个循环的循环体，一个运算一个运算地照抄，每个运算单独舍入一次（`__fmul_rn`、`__fadd_rn`、`__fsub_rn`、`__fdiv_rn`、`__fsqrt_rn`，nvcc 不会把它们合成 FMA；surogate-common 的 CUDA 选项没有 `--use_fast_math`、没有 `-ftz`，所以不清零次正规数）。标量（`std::pow` 的偏差校正、weight decay 系数）在主机上用 `cpu_adamw.cpp` 自己的表达式算。BF16 转换是整数运算，与 `cuda_bf16.hpp` 的主机路径相同：展宽是移位，收窄是就近舍入到偶数、所有 NaN 映成 `0x7fff`。上游主机循环只在构建的基线 ISA 没有 FMA 时（上游的 x86-64 wheel）给出这些位（T15 的循环在那里也一样）；带 FMA 时 T138 不起作用并说明原因。剩下一个差别，与 T14、T121 对 FP32 路径说的相同：结果是 NaN 的 FP32 值（m、v 或 FP32 master）的 payload 可能不同，因为设备返回规范 NaN，x86 传播一个操作数的 payload。BF16 master 完全相同。PTX 里只有 `mul.rn`、`add.rn`、`sub.rn`、`div.rn`、`sqrt.rn`（f32），没有 `fma`、`.ftz`、近似运算（`test_the_kernel_rounds_every_operation_and_fuses_none` 用 nvcc 检查）。

### 内存与流量

显存：常驻块每参数 8 B（Qwen3-8B 一块 1.93 亿参数，1.55 GB；Qwen3-4B 一块 1.01 亿参数，0.81 GB），另加每块一个事件与一条 stream。没有梯度的设备副本：kernel 读主机的梯度（工作包原计划每参数 12 B，含保留到裁剪为止的 BF16 梯度与设备 master；这里梯度与 master 留在主机，所以每参数只要 8 B，同样的显存能放更多块，也不用改 `DslWeightManager` 的 master 放置与 `DslGradStore` 的 D2H）。主机内存不减少（T21 的布局不变，主机数组仍在）。主机 DRAM：每个常驻参数每步 6 B（梯度与 master 读 4 B、master 写 2 B，全部经 PCIe），原来是 22 B；PCIe 上每个常驻参数多 4 B H2D 与 2 B D2H（`gather_block` 的 2 B H2D 不变）。

### 与其他开关

- T122：必需（只在它的分支里运行）。T123（反向中求范数）：不变，范数仍由主机的梯度求，kernel 在范数之后运行。T137（embedding 拆分）：不同的张量，互不影响；它余下的任务在 drain 时也照旧。T121（块梯度在卡上累加，GA>1）：它在第一个 GA>1 步的 micro-step 1 先按空闲显存分配，T138 在之后的第一个优化器步再从剩下的空闲里取。两个余量不相加：T121 一层一层地分配，直到剩下的不到它的余量加一层，所以留给 T138 的只有 T121 的余量（默认 2 GiB）加不到一层 T121 的梯度（Qwen3-8B 的 BF16 梯度约 386 MB、4B 约 202 MB），而 T138 在它自己的余量（默认也是 2 GiB）之上要放下至少一块的矩（8B 1.55 GB、4B 约 0.81 GB）。因此 GA>1 时两者都用 `auto`，T138 总是打印 nothing is resident 的那一行，一块也不常驻。要两者一起起作用，用 `SUROGATE_FORK_CPU_GRAD_RESIDENT=<N>` 限制 T121 的层数，或者把 `SUROGATE_FORK_CPU_GRAD_RESIDENT_MARGIN_MIB` 调大到 T138 的余量加上想常驻的块的矩；GA = 1 时 T121 不定计划，不影响 T138。主机梯度在 `wait_all_offloads` 之后完整，T138 读的就是它。T38：8-bit 状态时 T138 不起作用。T13（主机梯度清零）：`zero_rest` 与 memset 之前的 drain 等 T138 的 stream。T92：只涉及非块张量。
- 显存：T117、T130、T133 的槽在第一个前向之前或之中按空闲显存分配，T138 在它们之后取剩下的（T117、T130、T133 只在 LoRA 下留槽，全参的 cpu_training 本来就不留）；T132 在不重算的 MoE 上省显存，同样在 T138 计划之前。T113、T114 只作用于 LoRA 的冻结权重；T135 不作用于流式的权重，而 cpu_training 的块权重是流式的。T131 只省回放的计算，T136 只在服务里，都与 T138 无关。T93（recompute: auto）与 T100（micro-batch auto）的探测会在探测步里看到 T138 占去的显存，所以设了 T138 的 cpu_training 运行两者都不探测（`recompute_auto.blockers`、`micro_batch_auto.blockers` 各加一条原因）。T107、T134 只涉及 LM 头的计算。co-located GRPO 要求 LoRA 且不允许 cpu_training（`native_colocate.py`），所以与 T138 不会同时出现。
- 没有做的同一工作包中的 T139（推测的不裁剪更新）与 T138 可以分开：T138 常驻前几块，T139 推测最后几块。

### 估计（不是测量）

`fork/native/bench/cpu-step-overlap/model.py` 加了策略“T122+T123+T137+T138”：块 0..k−1 的更新在范数之后变成两段 PCIe 流（4 B/参数 H2D，2 B/参数 D2H，经主机 DRAM），下一步 `gather_block(l)` 等块 l 的写回；rank 线程的 `cudaDeviceSynchronize` 也在模型里：下一步的前向在所有常驻块的写回之后才开始。k 取 hardware-limit 研究假设的一步之后的空闲显存（8B 16.8 GB、4B 22 GB，未测）减去 2 GiB 余量：8B 9 块、4B 24 块。GA=1、16384 token、FP32 矩、PCIe 45 GB/s：

| 配置 | T122+T123+T137 | 加上 T138 |
|---|---:|---:|
| 8B，GEMM 180 TF，DRAM 65 GB/s（9 块） | 7.27 s | 6.84 s（−0.43 s，−5.9%） |
| 8B，150 TF，65 GB/s | 8.13 s | 7.71 s（−0.42 s） |
| 8B，180 TF，DRAM 55 / 75 GB/s | 7.79 / 6.88 s | 7.28 / 6.51 s（−0.51 / −0.37 s） |
| 8B，180 TF，65 GB/s，PCIe 30 GB/s | 7.30 s | 6.87 s（−0.43 s） |
| 4B（tied），180 TF，65 GB/s（24 块） | 3.92 s | 3.52 s（−0.40 s，−10%） |
| 4B，150 TF，65 GB/s | 4.40 s | 4.14 s（−0.26 s） |
| 4B，180 TF，DRAM 55 / 75 GB/s | 4.19 / 3.72 s | 3.60 / 3.46 s（−0.59 / −0.26 s） |

GA=4（C8，150 TF）：8B 9.63 → 9.20 s，4B 5.07 → 4.48 s。工作包的估计是 8B −0.34 s、4B −0.57 s（12 B/参数，放得下的参数少些）。8-bit 状态（T38）没有收益（不起作用）。“反向之后的等待”（最后一个反向 kernel 到下一步第一个前向 kernel）在 B 侧比 A 长（8B GA=1、180 TF：0.25 → 0.39 s；4B：0.25 → 0.44 s），因为前向要等 `cudaDeviceSynchronize` 等到的全部常驻 kernel；步时间仍短，因为之后的前向第 k 层起等主机队列的时间少了。没有 SM 的代价：kernel 运行时卡上没有别的工作。模型没有计入：kernel 读映射主机内存能达到的速率（模型按 PCIe 的满速算，这段时间直接加在下一步前向之前）、实际的空闲显存（决定 k）。

### 在 RTX 5090 上检查（未验证）

目录表中的行是 `T138-ga1-8b` 与 `T138-ga1-4b`（`fork/card/experiments.toml`）：与 `T137-ga1` 相同的配置（`examples/training/cpu-offload.yaml`，`per_device_train_batch_size: 8`、`gradient_accumulation_steps: 1`，20 步），A 侧 `SUROGATE_FORK_CPU_STEP_PIPELINE=1 SUROGATE_FORK_CPU_NORM_IN_BACKWARD=1 SUROGATE_FORK_CPU_EMBED_SPLIT=1`，B 侧再加 `SUROGATE_FORK_CPU_RESIDENT_STATE=auto`。

1. 正确性：`csrc/build/integration-tests '[resident-state]'`（设备 kernel 对映射的 pinned master 与梯度、三种 dtype 组合、向量与逐元素两条路径（测试用 `vector_path` 要求对齐的一例确实走向量路径、错开一个元素的一例走逐元素路径，两个矩数组都从 16 字节边界开始）、三步，与上游 CPU 循环逐位相同；另一条 stream 经 `wait_layer_on` 之后的拷贝看到更新过的 master）。再跑 A、B 两侧各 20 步，每步 loss 与梯度范数应逐位相同；加 `save_steps: 10` 时第 10 步 checkpoint 中权重与矩分片的 sha256 应相同，从它续训的第 11–12 步也应逐位相同。有一位不同（FP32 NaN 的 payload 除外）就否定 T138。
2. 时间：每侧 3 次，第 6–20 步 `step_ms` 的中位数。估计 8B 的 B 比 A 短约 0.4 s（约 6%），4B 短约 0.3–0.4 s；B 不更快就否定（用 nsys 量 T138 的 stream 上全部 kernel 的总时长、最后一个 T138 kernel 结束到下一步第一个前向 kernel 的间隔（应只有 `cudaDeviceSynchronize` 返回与排队的主机开销，约 1 ms 以内），T138 kernel 的总时长在模型里（GA=1、180 TF、65 GB/s、PCIe 45 GB/s）从范数结束算起 8B 9 块约 0.27 s、4B 24 块约 0.38 s，明显更长就说明映射访问慢于 PCIe 满速；用实测的主机 DRAM 与 PCIe 带宽重跑 model.py）。
3. B 侧日志里应有 `[surogate fork T138] AdamW moments of blocks 0-`；没有就说明没有常驻，这一行不算数，另一行 `[surogate fork T138] ...` 写出原因。记下行里的块数与空闲显存，用它们重跑 model.py。
4. 显存：B 的最小空闲应约为余量（2 GiB）；评估或 checkpoint 时 OOM 就把 `SUROGATE_FORK_CPU_RESIDENT_STATE_MARGIN_MIB` 调大再测。

### 复现（本机）

`fork/patches/tests/native/test_cpu_resident_state.py`：主机程序 `fork/native/tests/host/cpu_resident_state_check.cpp` 15 项（开关、计划、向量路径只在四个指针都 16 字节对齐时选用（`vector_path`，CUDA 设备用它选路径）、元素函数与上游三个循环在随机与特殊值上逐位相同、BF16/FP32 master 下 5 块中 2 块常驻与全部常驻时连续三步与上游串行循环逐位相同（每个 master 在等待之后立即比较，checkpoint 保存的矩也比较）、24 块按排序后的名字排列（`blocks[10]` 在 `blocks[1]` 之前）时 12 块与 24 块常驻、每个常驻槽每步恰好发一次 kernel 且与上游串行循环逐位相同、续训、放不下、只有所属优化器跳过槽、槽不再匹配时交还矩并抛出上游的错误、8-bit 状态、等待只到达常驻 master），模拟设备的工作只在被等待时才执行，所以漏掉的上传、等待或拷回会让某一位不同；10 个植入变异（不上传、不拷回、续训后不重新上传、常驻槽又按槽顺序排序、槽被更新两次、拷贝不等 kernel、主机读者不等、两处结合顺序、BF16 截断）各编译一次，都必须失败；nvcc 生成 kernel 的 PTX 检查运算；Python 的开关检查与本机读取逐值一致；另有 pin 检查上游的 hook、GPU 测试的对齐布局与它对两条路径的要求（`test_the_gpu_test_runs_the_vector_path_and_the_element_path`），以及 `update_with_config` 在优化器之后的 `cudaDeviceSynchronize` 与 model.py 里同一个屏障（`test_the_kernels_finish_before_the_next_forward`：每步第一个前向 kernel 在全部常驻块的写回之后开始）。改动的上游编译单元（`adamw_8bit_optimizer.cpp`、`dsl_weight_manager.cpp`）与 fork 的 `cpu_resident_state.cpp`、`cpu_step_slot.cpp`、`cpu_step_pipeline.cpp`、`cpu_adamw_checkpoint.cpp`、`cpu_grad_store_fork.cpp` 用 surogate-common 的编译命令编译通过，`cpu_resident_state.cu` 与 `test-fork-resident-state.cu` 用 nvcc 13.5 按 sm_120a 编译通过；`cuobjdump -sass` 中 kernel 的 FFMA 与 MUFU.RCP/RSQ 只出现在 `div.rn`、`sqrt.rn` 的展开里（带 FCHK 与慢路径调用的正确舍入序列），每个 kernel 至多 64 个寄存器、没有栈与溢出；GPU 上没有运行过。

## 服务调度：成组 prompt 只 prefill 一次、批量收尾、按积压决定轮次窗口（ledger T124–T126）

路线图 serve 的 R12、R23、R11 三项，以及 R20 的核对（没有改代码，原因见下）。三个开关都默认关闭，都不是逐位相同；下面的收益除注明“主机上测得”的以外都是按代码计算的估计，没有在 GPU 上测过。

| topic | 开关 | 结果 | 默认 | 为什么默认关闭 |
|---|---|---|---|---|
| T124 | `SUROGATE_FORK_SERVE_PREFIX_HOLD=1`（调参：`_MIN_TOKENS` 默认 128、`_MS` 默认 5000、`_SCAN` 默认 64）；`SUROGATE_FORK_SERVE_SHARED_PREFIX_PAGE_FRACTION=f` | 不同（容差）：follower 从 leader 截下的 KV 与循环状态续算，剩下的 prompt 切块不同，贪心 token 可能在接近平局处改变（与上游任何共享前缀 fork 相同）；准入顺序改变（被扣住的 follower 被越过） | 关闭；页预算不设时为上游的 capacity/8 | 改变准入与数值；等待的代价与省下的 prefill 要在卡上比 |
| T125 | `SUROGATE_FORK_SERVE_BATCHED_FINISH=1` | 不同（容差）：n 列的 LM head 可能走另一个 GEMM kernel，logit 的末位可能不同，token 可能在接近平局处改变；采样的随机数按行的 seed、位置与用途取，与行号无关 | 关闭 | 改变数值；收尾的节省要在卡上确认 |
| T126 | `SUROGATE_FORK_SERVE_ROUND_BUDGET=backlog`（`_BASE` 默认窗口的一半，`_BACKLOG` 默认窗口的两倍） | 不同（容差）：prompt 的切块与哪一轮结束哪个 prompt 都改变，与改 `--max-num-batched-tokens` 一样 | 关闭（`fixed`） | 是 TTFT 与 TPOT 之间的取舍，要按负载在卡上选 |

与 base 中已有开关的组合：

- T124 只在上游的共享前缀缓存打开时起作用（`SUROGATE_SERVE_SHARED_PREFIX_SLOTS`，默认 4；DFlash、`--batch-invariant` 与流水线引擎上没有这个缓存，T124 不起作用），需要前缀复用（`--no-prefix-reuse` 或请求关闭复用时没有页哈希，什么也不扣）。leader 只在空槽够用时才被接受（在途的截取加上仍为 follower 保留的条目少于槽数），所以要按同时在途的组数设槽数（32 组设 32 到 64）；GDN 混合模型每个槽存一份循环状态快照（估计几十 MB），所有槽的存储在第一次截取时一次分配、不在显存计划里，分配失败时上游整场关掉缓存，槽数的显存代价在 Qwen3.5 上要计入（`SUROGATE_SERVE_SHARED_PREFIX_TRACE=1` 时 `shared-prefix: state storage …` 一行给出大小或失败）。LoRA：页哈希以适配器槽为种子，不同适配器之间不共享，co-located GRPO（一个适配器）的组照常共享。MTP（含 T78、T85、T86）：上游的截取在 MTP 下也取草稿头的 KV 与边界的 hidden（PATCHES.md #150），T124 只决定在哪里截、让谁等；T86 打包的零 lane 轮里截取照常发生（`launch_mixed_round` 按段检查截取点）。T67 的列池与 T68 的 checkpoint 只影响 `can_admit_lane`，被扣住的请求还没有计划 lane；但它们与 T94 按 context × lane 定的 KV 一样增加 KV 压力，压力路径（`evict_retained_lane`、`release_idle_kv`）会把保留的条目连同其余条目一起清掉（见下文“保留”），所以这些组合下要同时看 preemptions 与 reserved_dropped。T94 让 lane 更多，同时在途的组更多，槽数要跟着调大。T12 与 T28 是训练路径的服务（SharedModelServer / DecodeScheduler），不经过这个执行器，与 T124 无关；co-located 的 `serve` 路径（原生 SharedServer）经过它。
- T125 只处理没有草稿头、没有 LoRA、不是流水线 stage、不要 top/prompt logprobs、没有语法掩码、不是 readout、图像或决策候选的 prompt；其余（包括 GRPO 的 rollout：它们要 logprob 且在带 LoRA 的服务里）走上游的单个步。与 T124 叠加时，fork 出来的 follower 只剩几十个 token，常常同一轮结束，正是 T125 合并的情形。T42（FP32 采样归一化）与 T43（语法掩码）作用于采样器与掩码本身，T125 用同一个采样器，带语法掩码的请求不合并。
- T126 只改有 decode 行的混合轮的窗口；零 lane 轮（T86 的打包轮与上游没有草稿头时的打包轮）、`--batch-invariant`、流水线 stage 与投机解码的 verify 轮（MTP 的 `launch_mtp_round` 与 DFlash 的 `launch_dflash_round`，两者都带着 verify 帧回到 `launch_mixed_round`）不变：verify 轮的 decode 列是 lane 数 ×（草稿数 + 1），可以达到 `BASE`（窗口 2048、128 lane、7 个草稿时是 1024，正是默认的 `BASE`），按规则算 prompt 每轮只剩 1 个 token，所以这些轮保持配置的窗口。`SUROGATE_SERVE_DECODE_SHARE`（默认 0.25）按混合轮的时长给 decode 让出时间，窗口变小时它让出的也变少。

### T124：成组同时到达的同一 prompt 只 prefill 一次

上游的共享前缀缓存（`prefix_cache_impl.h`，PATCHES.md #150）只为“更早的请求的页哈希已经带过”、且至少 1024 token（`SUROGATE_SERVE_SHARED_PREFIX_MIN_TOKENS`）的前缀计划截取，请求只在为 lane 做计划时才与已截下的条目匹配。一个 GRPO 组的 G 个成员一起排队时，推迟首块的准入（#30）在一次准入中把它们都暂存：第一个不计划截取（之前没见过），其余每个都计划一次，第一个截下的赢，其余被拒（`shared_prefixes.contains(hash)`），G 个成员都 prefill 整个 prompt；不到 1024 token 时根本不共享。

打开开关后执行器做三件事（`fork/native/include/surogate_fork/prefix_hold.h`）：

- leader：准入一个请求时，看在它之后到达的请求（最多 `SCAN` 个，请求 id 随到达递增），用链式页哈希二分求出各自与它共有几页，选使“页数 × 至少共有这么多页的请求数”最大的深度（至少 `MIN_TOKENS`），请程序在 leader 的暂存 prefill 上截取（`Program::plan_shared_prefix_leader`）。程序在缓存关闭、槽会被在途截取与仍为 follower 保留的条目占满、或页数超过预算时拒绝，这时什么也不扣。
- 迟到的 leader：一组的成员是一个个 HTTP 请求，空闲的引擎往往在其余成员排队之前就准入了第一个。准入时没有截取的 lane 在 prefill 期间保持“开放”；之后到达的请求与某个开放 lane 共有至少 `MIN_TOKENS` 的页时，对这个 lane 按它后面的队列重新做同样的决定（`elect_late`）。lane 的游标已经过了共享深度时程序拒绝，这时照上游。
- 扣住：有截取在途时（某个 prefill lane 的游标还没到它计划的截取点，而且 `capture_shared_prefix` 到时会收下它：自己拥有的页不超过页预算，`lane_capture`；会被拒的截取不扣任何人，`Program::shared_prefix_captures_in_flight`），页哈希包含这个前缀的排队请求被准入跳过：它留在队列里、不做计划，排在它后面的请求照常准入。leader 的那一块到达边界后条目就存在，下一次准入为 follower 做计划时它 fork 这个前缀，只 prefill 剩下的部分。leader 被取消、抢占、失败或截取被拒时没有在途的截取，follower 立即按上游准入。一个 follower 总共最多被扣 `MS` 毫秒（之后照常准入），队列的超时照旧。不会死锁：扣住只等一个已经准入、正在 prefill 的 lane，它的进度不依赖任何被扣的请求，时间上限兜住其他情况。

保留：T124 计划的截取得到的条目被“保留”，直到它计划的 follower 都 fork 过，或截取之后 `MS` 毫秒（`Reservations`）。保留的条目计入 leader 的槽规则，并且在 `capture_shared_prefix` 腾位置时排在所有未保留的条目之后才被逐出（`evict_first`；没有保留时与上游的顺序相同：没命中过的先走，再按最久没用）。这个顺序只管截取时的腾位置：KV 紧张时上游的 `drop_shared_prefixes`（准入时逐出保留 lane 的 `evict_retained_lane`，以及 lane 增长不了时的 `release_idle_kv`）与失效（`evict_archived_prefixes`）一次清掉全部条目，保留的也在内；此后没有在途的截取，follower 立即被准入并各自整段 prefill（输出仍然正确，只是省下的 prefill 没了）。T124 不改这条路径：留下保留条目就要让 `release_idle_kv` 在没腾出内存时报告失败，调用方随之抢占一条运行中的 lane，重新 prefill 的代价多半大于保住的那部分。清除之后，已经落地的保留随条目一起结束，只有截取还在途的保留留下（`Reservations::entries_dropped`）；一个计划的截取落地后，同一哈希的第二次截取（例如清除之后上游按自己的规则重新截取）不再重新计时（`captured` 只记计划还在等的那一次），所以上游的截取不会变成保留条目。`SUROGATE_SERVE_SHARED_PREFIX_TRACE=1` 时每次清除打印 `shared-prefix: dropped N entries, R reserved by the hold (累计 reserved so far) on program P`，累计数按 program（每个引擎各自）计，卡上目录的 reserved_dropped 读它。没有这一条时，缓存被已 fork 过的条目占满后，同一轮落地的两个截取中后一个会把前一个刚截下、follower 还没来得及 fork 的条目逐出：上一版只在 leader 的槽规则里数“没被 fork 过的条目”、逐出时不看它们，同一模拟里从没被命中过的条目被逐出 9 次（64 lane、8 个槽）与 26 次（32 lane、4 个槽）。从没被 fork 过、也不再保留的条目（follower 被取消或超时、follower 用了别的 lane、上游自己的截取）不计入槽规则，所以不会让扣住永久失效。执行器只从已经存在的 base plan 读排队请求的页哈希；它为最新到达的请求（每次准入最多 `SCAN` 个，不含 GPU prefix 请求，它们的 base plan 会分配状态存储）与 leader 后面的 `SCAN` 个请求做 base plan，与 backfill 扫描相同。

页预算：`SUROGATE_FORK_SERVE_SHARED_PREFIX_PAGE_FRACTION=f` 把共享前缀能占的页从上游写死的 capacity/8 改为 f × capacity（不设时与上游相同，关着 T124 时也可以用）。32 组 × 15 页（1000 token）= 480 页；Qwen3-8B 的 BF16 KV 每 token 147,456 字节，64 token 的页 9.4 MB，20 GB 的 KV 约 2,100 页，capacity/8 约 265 页，只够 17 组，所以卡上的检查用 0.5。条目在最后一个 fork 结束之后仍占着页，直到被逐出（最久没用的先走）或 KV 压力让上游释放它们。

主机上的证据（`fork/patches/tests/native/prefix_hold_sim.cpp`，由 `test_prefix_hold.py` 编译运行；对页哈希二分、深度选择、在途视图、保留、逐出顺序、leader 决定、迟到的 leader、扣住时钟的穷举/随机 oracle 检查，以及一个按轮的准入模拟：128 lane、每轮 2048 token 的窗口、64 个槽；模拟的执行器与缓存调用的正是执行器和程序调用的那些头文件函数，缓存的拒绝条件与逐出照 `prefix_cache_impl.h`。除注明的行以外，一组的成员在第 0 轮同时排队，这是最好的情形）：

| 负载（每组 8 个） | 关闭：prefill token | 打开：prefill token | 首 token 的平均轮次（关/开） |
|---|---|---|---|
| 32 组 × 1000 token | 256,000 | 40,960（32 × 1000 + 224 × 40） | 62.2 / 29.7 |
| 32 组 × 300 token | 76,800 | 19,456（32 × 300 + 224 × 44） | 24.5 / 20.1 |
| 32 组 × 2048 token（上游会截取，但成员都已准入） | 524,288 | 79,872 | 128.4 / 44.4 |
| 32 组 × 1000、上游默认 4 个槽 | 256,000 | 182,080 | 62.2 / 53.7 |
| 32 组 × 1000、成员每隔一轮到达一个 | 256,000 | 42,880（32 个迟到的 leader）；只在准入时决定：163,840 | 62.2 / 30.4 |
| 32 组 × 1000、64 lane、8 个槽（各组陆续到达，缓存被 fork 过的条目占满） | 256,000 | 88,000（被逐出的保留条目 0） | 62.4 / 62.1 |
| 32 组 × 1000、64 个槽里先有 64 个从没 fork 过的旧条目 | 256,000 | 40,960（与空缓存相同） | 62.2 / 29.7 |
| 8 组 × 4000、页预算 40 页（截取会在边界被拒） | 256,000 | 256,000，没有人被扣 | 63.8 / 63.8 |
| 4 组 × 4000、第一组的 leader 在第 1 轮被取消 | — | 第一组另选 leader，其余 27 个 follower 都 fork | — |
| 4 组 × 1000、每次截取都在边界被拒 | 32,000 | 32,000（没有多算一个 token） | 7.50 / 8.38 |
| 64 个互不相同的 prompt | 64,000 | 64,000（逐项相同） | 23.0 / 23.0 |

模拟的“轮”不随每轮的 token 数变短，所以首 token 的轮次只说明顺序，不是时间；截取被拒的那一行是扣住的代价：follower 白等了一轮左右。主机上还测了扣住本身的开销（本机 4 核虚拟机，`-O3`）：256 个排队请求、32 个在途截取时一次过滤约 10 µs（含队列快照的拷贝），leader 扫描 64 个请求 0.44 µs；一个 step 开头约 128 次准入，合计约 1.3 ms。

预期（计算，未测量）：路线图的 step 模型（Qwen3-8B、Q=32、G=8、P=1000、每 step 约 128 s、prefill 8–15k tok/s）下省下的 215k token 是 14–27 s，即一个 step 的 11–22%；P=300 时 3–6%。prompt 的 KV 每组从 8 × 16 页降到 16 + 7 页（共享 15 页，leader 与每个 follower 各有自己的最后一页），prompt 的 KV 约除以 G（这里 128/23 = 5.6）。

### T125：同一轮结束的 prompt 一次收尾

混合轮从不为 prompt 采样（`launch_mixed_round` 的每段都是 `.finalize = false`）：最后一块跑完的 prompt 要等自己的零后缀步（执行器的 `staged_prompt_at_end` → `run_prefill_step`），每个 prompt 一步、每次一个 worker 循环。每步把一列送过整个 LM head（`sample_from_hidden` 的 `logits_from_hidden`，[hidden, 1]），采样，把 token 拷回主机，同步一次设备。开关打开后，至少两个符合条件的 prompt 同时处在末尾时（条件见上），`Program::finish_staged_prompts`（`fork/native/include/surogate_fork/batched_finish_impl.h`）把它们的 tail hidden 收进普通轮的 hidden 帧，一次 n 列的 head GEMM，一次按各 lane 自己配置的采样，一次 `sampled_logprob`，一次拷回、一次同步；其余每个 prompt 之后的记账照 `advance_prefill` 同步之后的那段逐个做（测试按摘要 pin 住上游的那段与 `sample_from_hidden`，上游改了就要重新对照）。普通轮的 workspace 计划本来就覆盖 n 列的 head 与 n 行的采样；配置、位置、token 与 logprob 用自己的 25 KB 缓冲。

预期（计算，未测量）：Qwen3-8B 的 BF16 head 是 151,936 × 4,096 × 2 B = 1.245 GB，1.79 TB/s 下读一次 0.70 ms（按 1.5 TB/s 的实际带宽 0.83 ms），上游每个结束的 prompt 读一次；一轮 2048 token 里有 10 个约 200 token 的 prompt 结束时，省下约 9 × 0.7–0.83 ms 加 9 次同步。Qwen3-0.6B 的 head 311 MB，每个约 0.17–0.2 ms。小模型的 burst 阶段占比最大（0.6B 一轮 2048 token 约 20 ms 时 10 个收尾约 2–3 ms），8B 的一轮更长，占比约 3%（估计）。GRPO 的 rollout 走上游的步（见上）；路线图估计它在 GRPO step 里不到 0.4%。没有做：在轮内收尾（路线图的第二阶段）。

### T126：按积压决定轮次窗口

上游每个混合轮都拿整个窗口（`mixed_chunk_cap` = `--max-num-batched-tokens` 减去 decode 列）。路线图 R11 的闭环恒等式：32 用户 × 2048/16 时 TTFT = L − 15 τ，L = 32 × 2048 / 52.5k = 1.248 s 由 prefill 吞吐决定，τ = 39 ms；窗口变大使每轮变长，TTFT 少 15 × Δτ，TPOT 多 Δτ，吞吐不变。开关打开后（`fork/native/include/surogate_fork/round_budget.h`），有 decode 行的轮只在暂存的 prompt 还剩至少 `BACKLOG` token 时拿整个窗口，否则最多 `BASE`，但不少于这一轮的 decode 行数加 128（不超过窗口）：`BASE` 不大于 decode 行数时（例如 `BASE` 128 配 `--max-num-seqs 128`，或 `--max-num-batched-tokens 256` 用默认的 `BASE` 配 128 行 decode），否则 prompt 只剩 `launch_mixed_round` 的 1 token 兜底上限，单 prompt 的图也规划不了，一个 300 token 的 prompt 要 300 轮。所以有 decode 行时一轮是 max(`BASE`, decode 行 + 128) 个 token，TPOT 的上界也就是这个数而不总是 `BASE`；文档的 4096/2048、32 行的设置不受影响。只有一个暂存 prompt 时混合轮常走 CUDA 图，图的块上限也按这一轮的窗口算（`graph_chunk_cap`，向下取整到 128）：按配置的窗口算时，`--max-num-batched-tokens 4096`、`BASE 2048`、32 行 decode、还剩 3000 token 的那一轮会跑 3000 token 而不是 2016。用法是配一个更大的 `--max-num-batched-tokens`（例如 4096，`BASE` 2048）：积压大时得到 4096 的轮（TTFT 低），积压小时保持 2048 的轮（TPOT 与固定 2048 相同）；显存代价是 4096 的 activation workspace 与混合轮图（按配置的窗口计划）。先跑零代码的扫描（目录表 `T126-sweep-3072`、`T126-sweep-4096`），再看规则是否值得。

### R20（每行每轮的主机开销）：核对后没有改

路线图估计 B=128 时每轮 25–35 µs（+0.5–2%）。在本机（4 核虚拟机，g++ 13 `-O3`，独立的计时程序）测得：`getenv("SUROGATE_SERVE_LORA_DEBUG")` 每次 120 ns（196 个环境变量）到 154 ns（276 个），环境只有 1 个变量时 2.8 ns，即与环境的大小成正比；B=128 时每轮 15–20 µs。`preview_state = state`（前端的 `DecoderState`，含 2 个 marker id）每行 14 ns，128 行 1.8 µs；前缀里 `std::find` 的去重检查每轮 1.8 µs。合计约 19–24 µs。普通 decode 的逐行循环在一次 burst（满 lane 时最多 8 轮串在设备上）之前只运行一次，所以满 lane 时摊到每轮只有 2–3 µs。Qwen3-0.6B、B=128、平均上下文 1000 时一轮的 KV 读取是 128 × 1000 × 114,688 B = 14.7 GB，8.2 ms，加上权重约 9 ms；20 µs 是 0.2%，上下文 300 时（约 3.2 ms）是 0.6%，摊到 burst 后不到 0.1%。都低于约 1%，按本批的规则没有做。

### 本机检查

- `fork/dev test patches`：`test_prefix_hold.py`（29 项，含上面的模拟与执行器、程序调用这些头文件函数的 pin）、`test_serve_group_prefill.py`（客户端对假服务器，含 `--stagger-ms`）、`test_batched_finish.py`（资格规则对 1024 种输入；`batched_finish_probe.cpp` 在主机缓冲上跑程序调用的选 lane、Candidate、收集与结果映射，lane 乱序、帧带步长，对照 oracle，并检查行缓冲的布局（configs、positions、tokens、logprobs 四段的偏移与总字节数，1–40 行，逐字节写入不重叠、无空隙）与重新分配的条件；开关、上游 body 的摘要与前提）、`test_round_budget.py`（窗口规则对 Python oracle、环境变量、积压求和、单 prompt 混合图的块上限、hook）。
- 变异检查：在一份拷贝里逐一植入 23 个单行错误（采样位置差一、所有行报第 0 行的 token、配置都取 lane 0、忽略语法掩码、积压按整个 prompt 算、图的块上限按配置的窗口算、逐出不看保留、保留永不过期、没有迟到的 leader、超预算的截取算在途等），每个都让对应的测试失败。
- 编译（没有 GPU）：`engine.cpp` 用 g++ 13 与 clang 18 做语法检查（执行器的 14 个非流水线实例都打开了 T124/T125 的分支），每个目标的 `variant.cpp` 用 g++ 13 做语法检查，qwen3 的 `variant.cpp` 也用 clang 18，`test_executor_failure_lock.cpp` 语法检查。

### 在 RTX 5090 上测量（未验证）

目录表的 `T124-*`、`T125-*`、`T126-*`（`fork/dev card run --ids …`）：

1. T124：`serve-groups` 负载（`fork/patches/bench/serve_group_prefill.py`，每波 32 组 × 8 个、约 1000 token 的 prompt、256 token 输出、温度 1，两侧都设 `SUROGATE_SERVE_SHARED_PREFIX_TRACE=1`；Qwen3-8B W8 两侧 64 个槽，Qwen3.5 W8 两侧 32 个槽，因为每个槽是一份循环状态快照）。先看 `storage_failed`：大于 0 时槽的状态存储没有分配成，整场没有缓存，这次运行无效。证实：B 侧 `prefill_tokens_total` 的增量不到 A 侧的 30%（模拟 16%），`prefix_cache_hit_tokens_total{tier="shared_prefix"}` 与截取次数大于 0，一波用时在噪声之外变短。证伪：prefill token 不减（看 `prefix-hold:` 一行是否写 `not planned`），或一波更慢。`T124-stagger-q8b-w8` 让一组的成员每隔 20 ms 发出一个：证实是 prefill token 不到 A 侧的 35% 并且有 `(late)` 的 `capture planned`；只在准入时决定 leader 时模拟是 64%。输出比较：温度改为 0 再跑一次，`serve_group_prefill.py diff` 比较两侧的 `groups.jsonl`，个别不同是容差，大量不同按缺陷处理。`T124-p300`（约 300 token）检查上游 1024 token 下限之下的情形。还要记下 `kv_preemptions_total` 与显存峰值。
2. T125：`serve-burst-plain`（没有草稿头的引擎上 32 个约 200 token 的 prompt 同时到达，`SUROGATE_SERVE_ROUND_TIMING=1`），Qwen3-8B W8 与 Qwen3.5 小模型 NVFP4。证实：`round-timing` 一行的 `finish ms/count`（开关打开时 count 是结束的 prompt 数）的比值下降，burst 的最大 TTFT 变短；`T125-steady`（32 用户 × 256/32 的闭环）TTFT p50 下降且生成 tok/s 不降超过 2%。证伪：收尾不变快或 TTFT 变长。
3. T126：先 `T126-sweep-{3072,4096}`（固定窗口 2048 对 3072/4096，32 用户 × 2048/16），检查 TTFT ≈ L − 15 τ，TTFT、TPOT（(latency − TTFT)/15）与吞吐一起记；再 `T126-32x2048` 与 `T126-100x512`（4096 的窗口，固定对 backlog BASE 2048）：前者按恒等式估计（不是测量）：固定 4096 时 τ 约 78 ms，TTFT ≈ 1.248 − 15 × 0.078 ≈ 0.08 s，大约一轮，等待的积压只有那一轮的两个 prompt 左右（约 4096 token），低于 8192 的阈值，所以 B 多数轮次用 2048，TTFT p50 应明显高于 A（向固定 2048 的约 0.66 s 靠近），吞吐在 2% 以内；TTFT 不变说明规则没有生效（或积压的计算与这里不同），两侧相同不算通过。后者 B 的请求延迟应低于固定 4096、TTFT 不高于固定 2048。

## 宽采样行的有界 top-128 与证书（ledger T127）

ledger T127，开关 `SUROGATE_SERVE_SAMPLER_BOUNDED=1`，默认关闭（每个进程读一次）。路线图 serve R17。

### 依据与核查

`sample_batch_launch`（`csrc/src/serve/ops/launcher/sampling.cu`）把每个“过滤的宽行”（温度 > 0，且 `top_k` > 20，或 `top_k` 不设而 `top_p` < 1：Gemma 3/4 的默认 `top_k` 64、`top_p` 0.95，Llama 3.x 的默认 `top_p` 0.9）交给 `sampling_sort_launch`：整行以 64 位（值，id）键做 1024 个键的 tile 排序，再做 ⌈log2(V / 1024)⌉ 次整行归并（Gemma 262,144 与 Qwen 151,936 个 token 时 8 次，Llama 128,256 时 7 次），最后 `sampling_wide_kernel` 只读排好的前缀中 support 那一段。按当前代码核实：路线图 R17 的证据成立，`kSamplerFastCandidates` 仍是 20（`ops/common/sampling_workspace.h`），宽行没有别的路线。

估计（不是测量）：Gemma、B = 32 时一份键是 262,144 × 32 × 8 B = 67 MB，排序的两份共 134 MB，大于 96 MB 的 L2；每次归并读写各一份，8 次约 1.07 GB，按 1.5 TB/s 约 0.7 ms，加上 tile 排序（路线图估计 0.1–0.2 ms），一轮约 0.8–1.0 ms。Gemma 12B 一轮解码读一遍权重：NVFP4 约 6.5 GB 时约 4–5 ms，BF16 约 24 GB 时约 13 ms，所以排序约占一轮的 6–20%。Qwen3 的默认 `top_k` 20 走有界候选路线，不受影响。

### 做法

开关打开时，排序之前多四个 kernel（`fork/native/include/surogate_fork/sampler_bounded.cuh`），之后多一个；每一个无论这一轮的行要什么都会启动，捕获的 graph 节点不变：

1. `bounded_maxima_kernel`：常驻网格（上游的 `sampling_for_each_unit`，只接纳宽行的单元）遍历（行，2048 个 token 的 tile）单元，求每 256 个 token 一组的最大键（一个 warp，每个 lane 8 个 token）。键与排序 tile 的表达式相同：`isfinite(x) ? sampling_sort_key(x, v) : 0`，`x` 是 `sampling_adjusted_logit`（logit_bias、语法掩码、三种惩罚都在其中）。
2. `bounded_threshold_kernel`：每行一个 CTA，把组最大值排序，取行最大值 M 和阈值 L = 第 128 大的组最大值（有限 token 的组不足 128 个时 L = 0，即所有有限 token 都留下）。128 个不同的 token 不小于 L，所以整行最大的 128 个键都不小于 L。同时求上游 `min_p` 下限 `maximum + temperature × logf(min_p)` 的两种舍入（融合与不融合）。
3. `bounded_collect_kernel`：同样的单元，把键不小于 L 的 token 追加到这一行的幸存者表（最多留 2048 个，计数照常增加，溢出看得出）；每个 tile 还数出不低于下限的有限 token、落在两种舍入之间的 token，并对不是幸存者的 token 用 T42 的 `mass_term` 求 FP32 尾部质量。
4. `bounded_finish_kernel`：每行一个 CTA，把幸存者排序；前 128 个正是整行排序的前 128 项（有限 token 之后补 0，与排序相同）。然后选路线（`sampler_bounded.h` 的 `route_of`）：
   - 前缀：`top_k` 在 (0, 128] 内，或不低于下限的 token 不超过 128 个：support 落在前 128 项内，直接在这 128 项上以 domain 128 调用上游的 `sampling_sorted`（开 T42 时调用 `sampling_sorted_fp32`）。它只读 support 以内的项，与上游读的是同样的项，所以按构造逐位相同。
   - nucleus：`top_p` < 1 且超过 128 个 token（`top_k` 不设，或不小于这个数）：用 128 个头部项（按参照路线的写法计算：FP64 路线是 `exp((double(x) - M) / T)`，T42 路线是 `mass_term`）的 block 前缀和 c(i) 与总质量 t = 头部 + 尾部找边界 b，只在带余量时接受（证书，见下）；然后以 `top_k = b`、`top_p = 1` 在 128 项上调用同一个函数，即在同样的 b 个 token 上做同一次 Gumbel-max。
   - 其余（`top_k` > 128 而没有 nucleus，或 `top_k` 小于这个数；幸存者超过 2048；两种下限舍入对某个 token 的判断不同；目标落在余量内）走排序。
   被接受的行在排序和 `sampling_wide_kernel` 读的那份 config 里温度写成 0（于是 `sampling_filtered_wide` 为假，两者都跳过它），其余行原样复制。
5. `bounded_commit_kernel`：在 `sampling_wide_kernel` 之后写出被接受的行的 token 并给它的 `token_counts` 加 1，位置与那个 kernel 相同，所以后面的 kernel 读到的计数与上游相同。

证书：上游的边界是第一个累积质量达到 `top_p × total` 的下标，C 与 total 按上游自己的顺序求和（每段 support / 256 项、double 扫描、串行或 block 重扫）。这里的 c(i) 与 t 是同样的头部项按另一个顺序求和再加尾部：|C(i) − c(i)| ≤ e_c = 1e-9 t（相同项的重新结合；FP64 至多 2nu·t ≈ 2.3e-10 t，T42 再加上它的 float 补偿求和，小于 1e-11 t）；|total − t| ≤ e_t = e_c +（FP64 路线时）6.06e-7 × 尾部（FP32 尾部相对于 FP64 项的界，T42 的 `kTotalRelBound` 加 1%）。当 c(b − 1) + e_c < top_p (t − e_t)(1 − 2^-50) 且 c(b) − e_c ≥ top_p (t + e_t)(1 + 2^-50) 时接受 b：这时上游在 b 之前的每个前缀都低于它的目标、b 处的达到目标，它的段拥有者、重扫和 support 都是 b。只有当精确的累积质量与目标之差在约 2 (e_c + top_p e_t) 以内时才拒绝，这样的行走排序，所以无论哪种情况 token 都与现在相同。

结果：被接受的行与排序路线是同一个 support 上的同一次抽取，token 与 `token_counts` 逐位相同；没被接受的行就是排序路线。以 `SUROGATE_SERVE_SAMPLER_FP32=1` 运行时参照是 T42 的路线，抽取用 T42 的函数，同样逐位相同。默认关闭的原因不是数值：五个额外的启动（排序之前四个，宽 kernel 之后的提交一个）在没有宽行的轮里也要各花一个 wave（估计每轮 10 µs 左右），速度没有在卡上量过。

### 与已有开关的组合

- T42：头部项、抽取函数和余量都跟随它（见上），两个开关一起打开时与只开 T42 逐位相同。
- T43（语法掩码）、logit_bias、惩罚：都经过 `sampling_adjusted_logit`，与排序相同。掩掉大部分词表的行：有限组不足 128 个时 L = 0，幸存者就是允许的 token，不超过 2048 个时由有界路线服务。
- T67（采样表列池）：`token_counts` 是每行自己的列；提交的位置与 `sampling_wide_kernel` 相同。
- T78（查找草稿）、MTP 与 DFlash 的验证列：走 `speculative_round.cu`，T127 不改它们，那里的宽列照旧排序。
- T128：两者处理的行不相交（宽行与不截断行），工作区相邻。
- logprobs（`sampled_logprob`、`score_logprobs`）读同样的 token，结果相同。

### 内存的四个方面

- 分配：工作区多一段（只在开关打开时，由 `sampling_workspace_exact_bytes` 计入）：每列 64 B 的行状态、组最大值 8 × ceil(V/2048) × 8 B、幸存者 2048 × 8 B、每 tile 16 B、一份 config；Gemma 262,144 个 token、128 列 3,428,352 B（约 3.4 MB，按 `layout()` 算）。没有运行时分配。
- 存活时间：一次 `sample()` 调用。
- 峰值：普通采样器 +约 3.4 MB（Gemma 262,144 个 token、128 列）。另外，推测验证的接受工作区（`speculative_accept_greedy_drafts_workspace_capacity_bytes`）按每个 batch 行一份 `sampling_workspace_capacity_bytes(V, d + 1, d + 1)` 预留，这个数里也含 fork 的区域，而推测验证不走有界路线，这些字节预留了却从不使用：248,320 个 token、3 个草稿（4 列）时每个 batch 行 105,472 B（T128 再加 6,400 B），64 行约 7.2 MB（两个开关都打开，按 `layout()` 算，未在卡上看）。开关关闭时为 0。路线图说的“释放 311–537 MB 的排序工作区”没有做：没被接受的行仍要整行排序，而捕获的 graph 不能按这一轮有几行没被接受来改变排序的大小（排序工作区是 2 × V × 列数 × 8 B，Gemma 128 列 537 MB）。要省下它，排序 kernel 需要按槽位重映射行，并处理超过槽位数的轮，没有做。
- 吞吐：见下文的卡上测量。

### 本机检查

2026-12-23，4 vCPU 虚拟机（与其他会话共用），无 GPU，GCC 13.3、nvcc 13.5。

- `fork/patches/tests/native/test_sampler_bounded.py` 编译并运行 `fork/native/tests/host/sampler_bounded_device_check.cpp`：头文件里的设备函数（`maxima_unit`、`threshold_row`、`collect_unit`、`finish_row`）原样在一个主机线程上的 256 个纤程里运行（`fork/native/tests/host/sampler_block_probe.h`：`__syncthreads` 是它们的 barrier，warp 原语换成共享状态上的等价实现），参照是上游自己的路线：每个 token 的键按排序 tile 的写法，整行排序，再在整行上调用上游的 `sampling_sorted`（或 T42 的 `sampling_sorted_fp32`，从源码中截取）。被接受的行必须与参照的 token 和 support 都相同；设备 `exp2f` 按每次调用 +2 ulp 建模（FP32 尾部与 FP64 项之差最大的情形）。行：262,144、151,936、128,256 个 token，以及支持范围的两端 32,768 与 524,288；高斯（σ 1、2、4）、Zipf、尖峰、聚集、恰好 128 个组各有一个大 token（阈值没有余地）、大量并列、非有限值、语法掩码、logit_bias 加三种惩罚、全平坦（幸存者溢出）；Gemma 与 Llama 的默认、`min_p`、`top_k` 21/64/128/200/300/1000；还有把 `top_p` 取为某个累积台阶附近的 81 个相邻 float 值的对抗情形；以及两种必须留在排序上的构造行：`top_k` 在 (128, 计数) 之间且 `top_p` < 1（100 个 5.0、28 个 4.5、72 个 0.0、其余 −5.0，`top_k` 200、`top_p` 0.9：上游的 support 是 110，按所有 token 的总和算会得到 120），以及一个 token（经 `logit_bias`）恰好落在 min_p 下限两种舍入中较低的那个上（主机上上游的下限是不收缩的那种舍入，上游的 support 为 129，按较高的舍入数只有 128）。去掉 `top_k` 低于计数的回退、去掉下限舍入不一致的回退、或从较低的舍入开始计数，这三个变体都会让检查失败（`test_sampler_bounded.py` 的 MUTANTS）。结果（2026-12-23，完整模式，`DONE 11/11`）：前缀路线在 FP64 与 T42 两种参照下各 1188 次抽取，全部被接受、token 与 support 全部相同；nucleus 路线各 1584 次，被接受 672 与 660 次（合成分布大多很平，nucleus 超过 128 个 token 的行回到排序），被接受的全部相同；应走排序的行各 144 次（含构造行 6 次，都没被接受），被接受的 12 次都是语法掩码行（允许的 token 不超过 128 个，前缀路线）；对抗情形各 648 次，被接受 615 与 641 次，全部相同；支持范围两端的 12 次中 6 次被接受、全部相同。被接受的比例是合成分布上的，不代表真实对话流量。
- 同一测试的变异：阈值取第 126 大的组最大值、前缀路线放宽到 `top_k` ≤ 256、去掉余量、丢掉 128 名以后的幸存者的尾部，每一个都必须让检查失败（都被检出：分别由“幸存者包含前 128”、“`top_k` 200/300 应走排序”、对抗情形的 support 不同、nucleus 行的 support 不同检出）。
- pin：启动点的顺序（prepare、排序、宽 kernel、commit），开关名与只认 `1`，上游 `sampling_sorted`、`sampling_filtered_wide`、`sampling_sort_tiles_kernel`、`sampling_wide_kernel`、`sampling_wide` 的摘要（282f9901）。
- 用真实编译参数为 sm_120a 编译 `ops/launcher/sampling.cu`（`-Xptxas -warn-spills`）：`cuobjdump --dump-resource-usage` 读到 maxima 48、threshold 24（共享内存 17 KB）、collect 48、finish 48 与 43（共享内存 42 KB）、commit 12 个寄存器，全部没有溢出、没有局部内存（LOCAL 0）；maxima 与 collect 有 96 B 的栈帧（STACK:96，是 96 B 的 `SamplingConfig` 副本的大小），上游的 `sampling_full_vocab_kernel` 与 `sampling_wide_kernel` 也是 STACK:96，threshold、finish 与 commit 为 0。finish 第一版把 128 个头部项和整个 `SamplingConfig` 放在寄存器里（255 个寄存器、64 B 溢出），改成共享内存中的 block 前缀和与原地读取 config 之后没有了。`fork/native/tests/test-fork-sampler-bounded.cu`（卡上的测试，见下）编译通过，没有链接、没有运行。

### RTX 5090 上的测量

```bash
make serve-test-build
# 正确性：上游路线（开关不设）、T42 路线与两个开关都打开（经过启动点的 hook）三种情况，
# 262,144 与 151,936 个 token、32 列、8 次调用，token 与 token_counts 必须逐位相同；
# 输出里有“the bounded route served N of 256 wide draws”。
cd csrc/build-serve && ctest -R '^sinfer_sampler_bounded(_fp32|_on)?_test$' --output-on-failure && cd -

# 端到端输出：同一服务、同一请求集（带 seed 的随机采样），开关 0/1 各一次，diff 必须为 0。
SUROGATE_SERVE_SAMPLER_BOUNDED=<0|1> surogate serve <Gemma 3 12B 或 Llama-3-8B> --served-model-name bench \
  --no-prefix-reuse --max-num-seqs 32
python3 -I fork/patches/bench/serve_sampled_diff.py run --url http://127.0.0.1:8080 --model bench --out <0|1>.jsonl
python3 -I fork/patches/bench/serve_sampled_diff.py diff 0.jsonl 1.jsonl

# kernel 时间：nsys，Gemma 默认（--top-k 64 --top-p 0.95）与 top_k 20 对照，B = 1、8、32。
SUROGATE_SERVE_SAMPLER_BOUNDED=<0|1> nsys profile -o t127_<0|1> surogate serve <模型> ... &
python fork/patches/bench/serve_sampling_http.py --url http://127.0.0.1:8080 --model bench \
  --concurrency <1|8|32> --temperature 1.0 --top-p 0.95 --top-k 64 --max-tokens 256 --seconds 60
nsys stats --report cuda_gpu_kern_sum t127_<0|1>.nsys-rep   # sampling_sort_tiles/merge_keys/wide 与 bounded_* 的总时间
```

读什么，什么算确认、什么算否定：

- 正确性：三个 ctest 条目通过，`serve_sampled_diff.py diff` 为 0。任何一处不同都否定逐位相同，开关不能用。`run` 默认一次只发一个请求（`--concurrency 1`）：没有 `--batch-invariant` 时同一轮里有哪些请求会改变 logit 的低位，而并发时的批组成取决于 HTTP 时序和两侧各自的速度，所以并发下的 logprob 差异不能归给开关。一次一个请求让两侧的批组成相同，这时的任何差异都是开关造成的；同一次调用里被接住的行与留在排序上的行并存的情况由 ctest 检查，不由这个工具检查。
- 速度：B = 32、Gemma 默认时排序加归并加宽 kernel 每轮的时间（开关 0）与 `bounded_*` 加排序（此时多为空的 wave）的时间（开关 1）；路线图的成功标准是采样每轮 ≤ 60 µs、tok/s ≥ 1.1 倍（估计）。被接受的比例看 ctest 的输出，真实对话流量上的比例是记录项（目标 ≥ 95%）。tok/s 不高于开关 0 时，这条路线在这个负载上没有价值，保持关闭。
- 代价：Qwen3 默认（`top_k` 20）或贪心请求上，开关 1 的 tok/s 与开关 0 相比的变化就是五个额外启动的代价；超出噪声的变慢要写进结果。

## 不截断采样行拆到多个 CTA（ledger T128）

ledger T128，开关 `SUROGATE_SERVE_SAMPLER_SPLIT_ROW=1`，默认关闭（每个进程读一次）。路线图 serve R22 的第一阶段，不含融合的 log-sum-exp。

### 依据与核查

`sampling_full_vocab_kernel`（`ops/kernel/sampling.cuh`）对每个不截断的行（温度 > 0、`top_k` 不设、`top_p` ≥ 1；GRPO rollout 就是这样采样的）在整个词表上做 Gumbel-max，每行一个 256 线程的 CTA：151,936 个 token 时每个线程 594 次迭代，每次一个 2 字节的加载和约一百条指令（两轮 splitmix64、`log1pf`、`__logf`）；有 `min_p` 时先多一整遍求最大值。按当前代码核实成立。

估计（不是测量）：一行在一个 SM 上 8 个 warp × 594 次 × 约 110 条 = 52 万条 warp 指令，每周期最多 4 条时至少 13 万周期，约 55 µs（2.4 GHz），延迟藏不住时路线图估计 70–150 µs；B 行就是 B 个这样的 CTA，B ≤ 170 时整轮的时间就是一行的时间。拆开之后工作量不变，按整卡的发射率：B = 128 时 128 × 151,936 × 110 / 32 = 6,700 万条 warp 指令，170 个 SM 每周期 4 条约 41 µs（满发射，实际估计 50–60 µs）；B = 64 约 25–30 µs；B ≤ 16 在 10 µs 以内。所以每轮省下的估计是：B = 128 时 20–90 µs，B = 64 时 45–120 µs，B ≤ 16 时 60–140 µs；Qwen3-0.6B 的 GRPO rollout 一轮约 1–3 ms（估计），约 1–5%。

### 做法

`sample_batch_launch` 中原来启动 `sampling_full_vocab_kernel` 的地方先调用 `surogate_fork::split_row::launch()`；开关关闭时它返回 false，上游的启动照旧执行。打开时启动两个常驻网格的 kernel（`fork/native/include/surogate_fork/sampler_split_row.cuh`），总是两个都启动：

- `split_row_max_kernel`：只接纳有 `min_p` 的行，每个（行，块）单元求 `adjusted × (1 / T)` 的块最大值（`fmaxf`，与顺序无关，只有最大值为零时的符号可能不同，而下限 `maximum + __logf(min_p)` 看不出它）。它的第一个 CTA 把每行的计数器清零，和上游 `sampling_partial_topk_kernel` 清 `group_done` 一样。
- `split_row_draw_kernel`：所有不截断的行；每个单元从块最大值求出下限，用上游的循环体（`draw_token`：乘 `inv_temp`、下限判断、按 token id 取 Gumbel、`sampling_better`）走完自己的块（对齐时 16 字节加载），把块内的胜者写成 `sampling_sort_key(z, v)`（与 `sampling_better` 的顺序相同），这一行最后完成的单元取最大键，写出 token 和 `token_counts`，和上游的 0 号线程一样。

块大小：[2048, 16384] 中最大的 2 的幂，使单元数不少于常驻 CTA 数的两倍（只取决于形状与设备，捕获的 graph 不变；只改变怎么分工，不改变 token）。

结果：token 与 `token_counts` 逐位相同。这还依赖 nvcc 对两个 kernel 的逐 token 表达式做同样的收缩：sm_120a 的 SASS 中两者都把缩放写成 FMUL、Gumbel 的加法融合成 FFMA(lg2, −ln2, x)（fork 有 9 处：8 个向量化的展开加 1 个标量循环）、下限写成 FFMA(lg2(min_p), ln2, max)、频率惩罚融合成 FFMA(−fp, cnt, x)，指令形态一致。这一比较是手工做的一次，没有主机测试重复它；换了工具链之后由卡上的 ctest `sinfer_sampler_bounded_test`（开关不设，直接调用拆分路线并与上游 kernel 逐位比较 token 与 `token_counts`）发现收缩方式的变化。默认关闭的原因是速度没有量过，而且没有不截断行的轮里两个启动各花一个 wave。

### 与已有开关的组合

T127 处理宽行，T128 处理不截断行，互不相交；T42 只改宽行和投机验证，与 T128 无关；logit_bias、语法掩码、惩罚经过同一个 `sampling_adjusted_logit`；`sampled_logprob` 与 `score_logprobs` 读同样的 token。

### 内存的四个方面

分配：工作区多 行数 × ceil(V / 2048) × 12 B 加每行 4 B（开关打开时；151,936 个 token、128 列 115,712 B，约 0.12 MB，按 `layout()` 算）；存活时间一次调用；峰值约 +0.12 MB；推测验证的接受工作区也按每个 batch 行多预留一份（248,320 个 token、4 列 6,400 B，64 行约 0.4 MB，从不使用，见 T127 的内存一段）；吞吐见下。

### 本机检查

- `fork/patches/tests/native/test_sampler_split_row.py` 编译并运行 `fork/native/tests/host/sampler_split_row_device_check.cpp`：头文件里的 `max_unit` 与 `draw_unit` 以 256 个纤程按打乱的单元顺序运行，参照是从源码截取的上游 `sampling_full_vocab_kernel` 本身（`__shared__` 数组成为函数内的 static，256 个纤程共享它们，和一个 CTA 的线程共享共享内存一样）。结果（2026-12-23，完整模式，`DONE 4/4`）：4,096、128,256、262,144 个 token（物理行宽多 5 个填充），高斯、并列、全平坦、非有限值、全 −inf、语法掩码、logit_bias 加惩罚七种行，五种配置（温度 0.5–1.4、`min_p` 0、0.05、0.3、1，`top_k` 0 与 −1），每种两个 seed，块大小 2048、4096、16384，向量路径开与关，共 1260 次抽取：token 与 `token_counts` 全部与上游 kernel 相同；块数规则对 4,096 到 2^21 个 token、1 到 128 行都落在布局之内。 三个变异（最后的归约漏掉第一块、下限只用第一块的最大值、向量路径每次少读一个 token）都必须让它失败。
- pin：逐 token 的表达式与上游循环体的文本一致，上游 kernel 的摘要（282f9901），启动点在上游启动之前。
- sm_120a 编译：`split_row_draw_kernel` 64 个寄存器、`split_row_max_kernel` 40 个，没有溢出、LOCAL 0，栈帧 96 B（STACK:96，与上游的 `sampling_full_vocab_kernel` 相同）；上游的 `sampling_full_vocab_kernel` 36 个寄存器。

### RTX 5090 上的测量

```bash
make serve-test-build
cd csrc/build-serve && ctest -R '^sinfer_sampler_bounded(_fp32|_on)?_test$' --output-on-failure && cd -   # 与 T127 同一个测试

# 端到端输出与 T127 相同的做法：serve_sampled_diff.py 的请求集里有不截断（带与不带 min_p、带 logprobs）的变体。
SUROGATE_SERVE_SAMPLER_SPLIT_ROW=<0|1> surogate serve <Qwen3-0.6B 或 1.7B> --served-model-name bench --no-prefix-reuse --max-num-seqs 128
python3 -I fork/patches/bench/serve_sampled_diff.py run --url http://127.0.0.1:8080 --model bench --out <0|1>.jsonl

# 速度：GRPO 的采样参数（T 1、top_k -1、top_p 1），B = 64 与 128，nsys 的每轮采样 kernel 时间与 tok/s。
python fork/patches/bench/serve_sampling_http.py --url http://127.0.0.1:8080 --model bench \
  --concurrency <64|128> --temperature 1.0 --top-p 1.0 --top-k -1 --max-tokens 256 --seconds 60
```

确认：ctest 与 diff 都为 0 差异；B = 64 时 `split_row_*` 两个 kernel 每轮的时间之和明显低于 `sampling_full_vocab_kernel`（估计见上），tok/s 高于开关 0。否定：tok/s 不高于开关 0，或贪心与 `top_k` 20 的负载上变慢超出噪声。

## prompt 注意力的 tile 从最长的开始（ledger T129）

ledger T129，开关 `SUROGATE_SERVE_GQA_PROMPT_ORDER=lpt`，默认不设（`asc`，上游的顺序；每个进程读一次）。路线图 serve R21。

### 依据与核查

`gqa_attention_prefill_bf16_kernel`（`ops/kernel/gqa_attention_prefill_bf16.cuh`，BF16 与 e4m3 缓存的 prompt kernel）每个 CTA 算一个（64 行的 query tile，query 头，输出列切片），grid 是 (ceil(tokens / 64), q_heads, out_split)，tile 取 `blockIdx.x`、头取 `blockIdx.y`。GPU 按线性块号、x 最快的顺序启动 CTA，所以每个头的 tile 都从最短的开始，最后启动的是最后一个头的最长的 tile：因果掩码下 tile q 读 base + 64 (q + 1) 个键，从位置 0 开始的 prompt 把最贵的工作留在最后一个 wave。核实成立。

CTA/SM：本分支 sm_120a 构建（`-Xptxas -warn-spills`，`cuobjdump --dump-resource-usage`）中 128 宽头、BF16 缓存、不带掩码元数据的稠密 kernel 是 191 个寄存器（改动之后 189），按 4 个 warp 一个 CTA，寄存器只容得下 2 个 CTA/SM（共享内存 32 KB 能容 3 个；3 个需要不超过 168 个寄存器）；256 宽头 240–251 个寄存器，共享内存 64 KB，1 个 CTA/SM。路线图的“170–172 个寄存器”来自 clang 的 PTX，与 nvcc 的结果不同。

尾部模型（`fork/native/bench/prompt-tile-order/simulate.py`，估计，不是测量）：一个 CTA 的时间取 2 + 键块数，按启动顺序放进 170 × CTA/SM 个槽中最早空出的一个：

| 情形 | CTA 数 | 上游顺序 | 最长优先 | 比值 |
|---|---|---|---|---|
| Qwen3-0.6B（16 头，d128，2 CTA/SM），2,048 个新 token、无缓存 | 512 | 96 | 66 | 0.69 |
| 同上，8,192 个新 token | 2048 | 952 | 792 | 0.83 |
| 同上，2,048 个新 token、缓存 2,048 | 512 | 228 | 178 | 0.78 |
| Qwen3-8B（32 头，d128），2,048 个新 token | 1024 | 148 | 114 | 0.77 |
| 512 个新 token（只有一个 wave） | 128 | 18 | 18 | 1.00 |

模型不计同一 SM 上两个 CTA 之间的带宽与 tensor 吞吐的分享（只剩一个 CTA 时它不会快一倍），所以真实收益会小于这里的比值；FA4 论文 2603.05451 §3.3 在 H200 上量到 4–14%。prompt 注意力约占 2K prompt prefill 的四分之一（Qwen3-0.6B，按 FLOP 估计），所以 prefill 的估计收益是 0–5%。

### 做法

开关为 `lpt` 时，`surogate_fork::prompt_order::tile_of()`（`fork/native/include/surogate_fork/prompt_tile_order.h`）把每个 z 平面内的线性块号 i = x + y × gridDim.x 映射为头 i % gridDim.y、tile gridDim.x − 1 − i / gridDim.y：所有头的最长 tile 先启动，短的填尾部，同一个 tile 的各个头相邻（一个 KV 组的 query 头差不多同时读同样的键）。改动：kernel 最后加一个参数 `int tile_order = 0` 和两行取下标；三个 bf16 kernel 的启动点传 `tile_order()`。只对稠密实例生效：QSA 的实例（`Sparse`，长上下文的选择块）保持上游的顺序（见下文的编译检查）。int8 缓存的 prompt kernel、通用 CUDA-core kernel、解码 kernel 与 Hopper 的 FA3 路线不变。

结果：映射是 grid 到自身的双射，CTA 只依赖自己的（tile，头，切片），所以输出逐位相同；只改变启动顺序。默认关闭的原因是启动顺序也会改变 L2 的局部性，速度没有量过。

与已有开关的组合：T16（fork 注册的 GQA 形状）与 e4m3 的 Q·Kᵀ、P·V（上游的 `SUROGATE_SERVE_PROMPT_ATTENTION_FP8_*`）走同一个稠密 kernel，映射对它们一样适用；QSA 的选择（包括 gather 路线）不受开关影响；滑动窗口的层 tile 长度相同，顺序没有影响。`fork/card/profiles/` 的 `serve-gguf.env`、`serve-nvfp4.env` 与 `serve-bf16kv.env` 都打开它；打开它的快速路径行里，只有 `ALL-ring-06b`（`--kv-cache-dtype bf16`、4K prompt）走 BF16 缓存的 prompt kernel（其余是 e4m3），那一行看 TTFT（主指标是生成 tok/s，不受它影响）。

内存：没有变化。

### 本机检查

- `fork/patches/tests/native/test_prompt_tile_order.py`：用主机编译器编译头文件，检查 gridDim.x ≤ 70、gridDim.y ≤ 40 的每个 grid 上映射是双射、按启动顺序 tile 号不增、同一 tile 的头相邻、未知取值退回上游顺序，以及开关只认 `lpt`；kernel 中除了这两行不再读 `blockIdx.x`/`blockIdx.y`；三个 bf16 启动点传了顺序、int8 的没有；尾部模型对每种情形都不偏向上游顺序。另一项检查目录 `fork/card/experiments.toml` 中 T129 的 bench 几何、以及本节命令里出现的几何，都是 `causal_softmax_attention_bench.cu` 的 `--geometry` 解析器接受的值（其他值会让 bench 以退出码 2 结束）。
- sm_120a 编译 `ops/launcher/gqa_attention_prefill.cu`（`-Xptxas -warn-spills`，改动前后各一次，每次 12–14 分钟），`cuobjdump --dump-resource-usage` 比较 801 个 `gqa_attention_prefill_bf16_kernel` 实例：
  - QSA 的 507 个（`Sparse` = true）：映射只对稠密 kernel 生效（`tile_of(Sparse ? 0 : tile_order, ...)`），寄存器全部与改动之前相同，ptxas 的溢出报告（119 条，都是改动之前就有的）逐条相同。第一版对所有实例生效时，QSA 的 256/512 宽实例多出 25 条溢出、103 条溢出变大，所以改成只对稠密 kernel 生效。
  - 稠密的 294 个：寄存器变化 −10 到 +12，没有一个有溢出（之前之后都没有）；按寄存器算的 CTA/SM 只有 64 宽头的两个实例变了（130 → 128，3 → 4 个）。+12 的是 256 宽头的 e4m3 Q·Kᵀ 加 P·V 实例（239 → 251，`__launch_bounds__(128, 2)` 的上限 255 以内，仍是 2 个 CTA/SM）。

### RTX 5090 上的测量

```bash
make serve-test-build
# 上游的注意力用例（prompt、缓存的 prompt、打包 prompt、query batch 不变性）在开关下再跑一次。
# 这些用例按容差与参考实现比较（test_gqa_attention.cpp），不检查逐位相同；逐位相同靠映射是双射（主机测试）加贪心输出逐字相同。
cd csrc/build-serve && ctest -R '^sinfer_gqa_attention(_prompt_lpt)?_test$' --output-on-failure && cd -
cmake -S csrc -B csrc/build-serve -DSUROGATE_SERVE_BENCH=ON   # bench 不在 serve-test-build 里
cmake --build csrc/build-serve --target sinfer_causal_softmax_attention_bench
# kernel 时间：同一构建只换开关；bench 只认它注册的几何（没有 d128 的 16 个 query 头、8 个 KV 头）。
for g in d128-h32-kv8 d256-h16-kv2; do for o in asc lpt; do
  SUROGATE_SERVE_GQA_PROMPT_ORDER=$o csrc/build-serve/serve_bench/sinfer_causal_softmax_attention_bench \
    --entry append --geometry $g --kv-dtype bf16 --tokens 2048,8192 --batch 1 --context 0,2048 \
    --execution graph --cache cold --csv-out prompt_${g}_$o.csv
done; done
# 端到端：贪心输出逐字相同（serve_greedy_diff.py），2K prompt 的 TTFT。
```

确认：ctest 通过；d128-h32-kv8 与 d256-h16-kv2（尾部模型都估计为 0.77 倍）在 2,048 个新 token、无缓存时 kernel 时间至少快 5%（路线图的成功标准），缓存 2,048 的续写块不变慢；贪心输出逐字相同。否定：无缓存时快不到 2%，或续写块变慢超出噪声。

## GDN 融合 prefill 按 value 行分成两条（ledger T144）

ledger T144，开关 `SUROGATE_FORK_SERVE_GDN_FUSED_STRIPS=2`，默认不设（或空、`1`：上游的融合 kernel；其他值在第一次 chunked prefill 时抛出 `std::invalid_argument`，消息里有变量名；每个进程读一次）。5090 极限研究的工作包 P12（想法 S3i-D1，按审查者的修正改成 2 条 × 4 个 warp），是路线图 serve R19 的延伸。

### 依据与核查

上游的一 kernel prefill（`csrc/src/serve/ops/linear_attention/gated_delta_net/chunked/fused.cuh`）一个 CTA 走完一个 value 头的整个 prompt：8 个 warp，warp w 拥有 128 × 128 状态的 value 行 [16w, 16w + 16)，S Qᵀ、S Kᵀ、T X、A delta 与状态更新都只用自己的行；与状态无关的部分（K Kᵀ、Q Kᵀ、T 的三角求解）由 warp 0–3（T）与 warp 4–7（Q Kᵀ）分担。核实成立：`static_assert(kWarps * 16 == kStateDim)`，共享内存 88,576 B，sm_120a 构建里 255 个寄存器（`cuobjdump --dump-resource-usage`，B 构建的 `chunked/fused.cu.o`），所以一个 SM 一个 CTA。9B 有 32 个 value 头：融合路线在 170 个 SM 上只用 32 个，每个 sub-partition 两个 warp。

每个 chunk（64 个 token）、每个头实际执行的运算量（按 fused.cuh 的循环数，`test_gdn_fused_strips.py` 里同样算一遍）：`block_gram<RB>` 只算 j ≤ RB 的块，K Kᵀ 与 Q Kᵀ 各算 16 个 16 × 16 块中的 10 个；T X 与 A delta 只算 j ≤ n，64 个 m16n8 tile 中的 36 个。共享部分约 1.48 M FLOP（K Kᵀ 与 Q Kᵀ 各 0.66 M，求解约 0.17 M，其中 tensor 部分 0.13 M），依赖 S 行的部分约 7.5 M FLOP。

做法：每个 value 头两个 CTA，CTA 2h + s 拥有头 h 的 value 行 [64s, 64s + 64)，4 个 warp。每个 warp 仍是自己的 16 行，依赖 S 的工作量和寄存器占用与上游的一个 warp 相同；共享部分每个 CTA 重算一遍。

按 MMA 指令数比较（bf16 m16n8k16 算一个；tf32 m16n8k8 速率减半、FLOP 也减半，也算一个）。假设通常的 warp 到 sub-partition 的映射（warp % 4），上游的 sub-partition s 上是 warp s 与 s + 4；每个阶段都以 CTA 屏障结束，所以每个阶段由最忙的 sub-partition 决定。上游最忙的是 sub-partition 3（warp 3 的 T 第 3 块连同求解、warp 7 的 Q Kᵀ 第 3 块，加上两份 S Qᵀ/S Kᵀ）：第一阶段 420，第二、三阶段 144 + 128，合计 692。孪生 kernel 每个 sub-partition 一个 warp，最忙的 warp 3：第一阶段 244，后面 72 + 64，合计 380。吞吐受限时最好是上游的 0.55（不计求解里的 tf32 MMA 是 344 对 656，0.52）。

- 如果融合 kernel 受每个 SM 的 tensor 吞吐限制（研究的判断，来自 Spark 上的 169 ns/token/层），chunk 时间最好降到 0.55 倍。一个 warp 一个 sub-partition 藏延迟更差，能保住多少数不出来；下面的估计取 0.55–0.88 倍（0.88 是猜的，不是数出来的）。
- 如果每个 warp 受自己依赖链的延迟限制，就没有收益：第一阶段最长的 warp 链从上游 warp 3 的 228 个 MMA 增加到孪生 warp 3 的 244 个（+7%；不计求解是 192 对 208，+8%），可能还更慢。所以默认关闭。
- 4 条 × 2 个 warp 的版本没有做：一个 CTA 只用到 4 个 sub-partition 中的 2 个，上限约 1.2 倍（审查者的修正）。

估计（不是测量，待 RTX 5090 实测）：9B 走融合路线时每 token 少 0.5–1.8 µs（24 个 GDN 层 × 169 ns 的 0.12–0.45），8K 冷 prompt 少 4–15 ms，32K 少 16–60 ms，1K 与续写不到 2 ms。注意 5090 上默认走 staged 路线（上游规则 2 × H_v ≥ SM 数，64 < 170），这个开关只作用于融合路线：先跑 R19 的融合对 staged（`R19-gdn-prefill`），融合更快时这一项才有意义。

### 做法

`fork/native/serve/gdn_fused_strips.cu` 的 `strips_kernel` 是上游 `fused_kernel` 加上下面这些改动，此外不改一个字（`test_gdn_fused_strips.py` 在去掉注释、合并空白之后逐项替换并比较全文）：

- 4 个 warp（128 个线程）；头与条号由 `blockIdx.x` 经 `head_of`、`strip_of` 得出，同一个头的两条相邻，一起启动，Q、K 与门控在 L2 里共用；
- lane 的 value 行与 V tile 的列加上条的偏移（`value_row0`、`v_column`，在 `surogate_fork/gdn_fused_strips.h`）；
- Q、K tile 按 128 个线程的步长加载；V tile 只加载本条的 64 列，放在上游整行加载时的位置（另一半不读；下一个 chunk 那块 tile 换成 K 时整块重载）；
- 第一阶段：每个 warp 先算 Q Kᵀ 的第 3 − w 块（上游 warp 4 + (3 − w) 的工作），再算 S Qᵀ 与 S Kᵀ，再算 T 的第 w 块（上游 warp w 的工作，命名屏障与 scratch 按 warp 号，和上游一样）。这样每个 warp 在求解的第一道屏障之前都做 5 个 16 行的 Gram 块。

其余的设备函数（`tile_off`、`load_gates`、`scan_gates`、`block_gram`、`inverse_role`、`qk_role`、`tf32_a_from_acc`、共享内存布局）是从上游 fused.cuh 逐字复制到 namespace `fz` 里的，不是 include：include fused.cuh 会把 `fused_kernel` 的主机端 stub 定义两次。`test_gdn_fused_strips.py` 把这份副本与上游的原文逐字比较，上游的 `fused_kernel`、这些函数与 `launch_fused` 还按摘要 pin 住：上游改了它们，测试就失败，要手工重新复制，改动不会自动带进来。

挂接（`chunked/launch.cu`）：一行 include；`launch_chunked` 开头 `check_switch()`（解析开关，拒绝错误的值）；融合分支的启动改成 `selected(H_v) ? 孪生 : 上游的 launch_fused`。`selected` 在开关为 2 且 2 × H_v ≤ SM 数（两条在一个 wave 内）时为真；否则（例如 Spark 的 48 个 SM 上 32 个头）仍是上游的 kernel。开关为 2 时，第一次 chunked prefill 由 `check_switch()` 打印一行 `gdn fused strips (ledger T144): SUROGATE_FORK_SERVE_GDN_FUSED_STRIPS=2 acts only on the fused GDN prefill route (...)`（不管走哪条路线，每个进程一次），这样在 5090 默认的 staged 路线上开关不起作用时也看得出来；走融合路线时再打印一行决定：`gdn fused strips (ledger T144): on, 2 CTAs of 4 warps a value head (...)`，或者说明 CTA 数超过 SM 数、仍用上游 kernel。staged 路线不看这个开关，只有第一行。

结果：逐位相同。value 行在任何乘积里都不混合；T 与 Q Kᵀ 由上游的同一组设备函数按同样的顺序算出，每条算出的是同样的位；每个 warp 的 S 相关指令序列与上游 warp 的相同。主机上的 float64 模型（固定顺序，含 chunk 边界上状态的 bf16 舍入与 delta 的 bf16 舍入）分两条与不分得到逐位相同的输出与终态；卡上由 `sinfer_gdn_fused_strips_test` 逐字比较。

内存：没有变化（同样的共享内存，没有工作区）。HBM 读量：两条各读一遍 Q、K 与门控（多半在 L2 中命中），V 只读本条的一半。

### 本机检查

- `fork/patches/tests/native/test_gdn_fused_strips.py`：用主机编译器编译 `gdn_fused_strips.h`，检查每个头的每个状态字恰好属于一个（条，warp，lane，寄存器），每条加载的 V 列恰好是它的 warp 用 ldmatrix 读的列，也就是这些 warp 自己的行；T 与 Q Kᵀ 的块分配是双射、每个 warp 5 个 Gram 块；开关的取值与一个 wave 的规则。孪生 kernel 与上游 kernel 的全文比较、摘要 pin、挂接点、构建与 GPU 条目、ledger、文档与卡上条目。float64 模型：分两条与不分逐位相同；改动一条的状态不影响另一条的行；模型与逐 token 的门控 delta rule 一致（只差 bf16 舍入）；本节的 FLOP 数。
- sm_120a 编译（nvcc 13.5，`chunked/fused.cu` 的真实编译命令换成本文件，`-Xptxas -warn-spills`；`chunked/launch.cu` 带挂接点也照它的真实命令编译通过）：`strips_kernel` 255 个寄存器、STACK 0、LOCAL 0，ptxas 没有溢出报告（上游的 `fused_kernel` 是 255 个寄存器、STACK 8，有 8 B 的溢出）；共享内存同为 88,576 B（动态），所以一个 SM 一个 CTA。SASS 指令计数（`cuobjdump -sass`）：FFMA 781、FMUL 641、FADD 443、MUFU 177、SHFL 40、BAR 21，与上游 kernel 完全相同，说明 nvcc 对逐元素表达式的收缩与上游一致；HMMA 648 对 776、LDSM 324 对 388，差的正是上游两个分支里各一份的 S Qᵀ/S Kᵀ（128 个 HMMA、64 个 LDSM），孪生 kernel 只有一份。这是编译结果，不是在卡上运行的结果。

### RTX 5090 上的测量

```bash
make serve-test-build
# 孪生 kernel 与上游融合 kernel 逐字比较；上游的 GDN 用例在融合路线加开关下再跑一次。
# 第二个条目失败时，先只设 SUROGATE_SERVE_GDN_PREFILL=fused 跑 sinfer_gated_delta_net_test：那时是上游融合路线自己的问题。
cd csrc/build-serve && ctest -R '^sinfer_(gdn_fused_strips|gated_delta_net_fused_strips_on)_test$' --output-on-failure && cd -
# kernel 时间：同一构建，两侧都走融合路线，只换开关；先看 R19 的融合对 staged（去掉第一个变量）。
for h in 16 32 48; do for s in 1 2; do
  SUROGATE_SERVE_GDN_PREFILL=fused SUROGATE_FORK_SERVE_GDN_FUSED_STRIPS=$s \
    csrc/build-serve/serve_bench/sinfer_gated_delta_net_bench --chunked-only --qk-heads 16 --value-heads $h \
    --tokens 4096 --csv > gdn_h${h}_s$s.csv
done; done
# 端到端：Qwen3.5-9B 8K 与 32K 冷 prompt 的 TTFT，贪心输出逐字相同（card T144-ttft-p8192、T144-ttft-p32768）。
```

确认：两个 ctest 条目通过；h32 在 4,096 个 token 时 B 至少快 15%，h16 与 h48 不变慢；9B 的 TTFT 下降。否定：快不到 5%，或任何一个头数变慢超出噪声（每个 sub-partition 一个 warp 藏不住延迟），开关保持关闭；ctest 的逐字比较不通过时孪生 kernel 有缺陷。卡上实验见 `fork/card/experiments.toml` 的 `T144-bench-h*` 与 `T144-ttft-p*`。

## FP8 块缩放 GEMM 的 stream-K（ledger T141）

ledger T141，开关 `SUROGATE_FORK_SERVE_FP8BS_STREAMK`：不设、空或 `0` 是上游；`1` 用 CUTLASS 自己的启发式分解；`force` 强制 stream-K 分解；其他值在第一次 sm_12x 块缩放 FP8 GEMM 时抛出 `std::invalid_argument`，消息里有变量名（不管那次走哪个 tile；每个进程读一次）。打开时 stderr 打印一行 `fp8 block stream-K (ledger T141): on (heuristic|force), ...`。5090 极限研究的工作包 P11，想法 S3i-G2，按审查者的修正。

### 做什么，为什么

服务端块缩放 FP8 权重（Qwen3-8B-FP8 这类 128 × 128 块缩放的 checkpoint）在 SM 12.x 上走 CUTLASS 的 sm_120 blockwise 协作 kernel（`csrc/src/serve/ops/linear/fp8_block/fp8_block_sm120_gemm*.cu`）。prompt 轮多半选 128 token × 128 行 × 128 k 的 Wide tile：168 个寄存器 × 384 个线程，一个 SM 一个 CTA，用 CUTLASS 的持久数据并行调度器。170 个 SM 上，8B 的输出 tile 数常常让最后一波几乎是空的：

| chunk | qkv（6144 × 4096） | o（4096 × 4096） | gate_up（24576 × 4096） | down（4096 × 12288） |
|---|---|---|---|---|
| 4096 | 1536 个 tile，90.4% | 1024 个，6.02 波跑成 7 波，86.1% | 6144 个，97.7% | 1024 个，86.1% |
| 2048（默认） | 768 个，90.4% | 512 个，3.01 波跑成 4 波，75.3% | 3072 个，95.1% | 512 个，75.3% |

（百分比是 tile 数 ÷（波数 × 170），即 SM 时间里有活的比例。）

开关打开时，上游 `choose_tile` 选了 Wide、权重是块缩放（不是每行一个 scale）、本轮至少 512 个 token、k 与 n 是 128 的倍数、所在 stream 已有工作区（见下面的 graph capture）、而且 CUTLASS 的 stream-K 分解确实会切开 k 的调用，改用同一个 kernel 配 `StreamKScheduler`（确定性归约）：最后一到两波的 tile 把 k-block 分给全部 SM，一个单元把前面单元的 FP32 部分和加起来再做 epilogue。其他调用、以及孪生 kernel 拒绝时（工作区不够、`can_implement` 不通过）都走上游的 kernel。开关打开、调用也该走孪生（CUTLASS 会切开它的形状）却没有走时，stderr 每个原因打印一次 `fp8 block stream-K (ledger T141): declined, <原因>, first at <tokens> x <n> x <k> (tokens x n x k); ...`，原因是 capture 时 stream 没有工作区、stream 数到了上限、工作区分配失败，或 CUTLASS 拒绝了被切的形状（`can_implement`、超过 32 MiB 的工作区、`initialize`、`run`）；CUTLASS 不切的形状不管有没有工作区都走上游的 kernel，所以前两个原因只算会被切的调用，行里的形状也是这样一次调用（工作区分配失败时那个 stream 之后都走上游，不论形状）；card 的 `T141-ttft-p*` 看到这一行就不算数。`1` 与 `force` 的差别只在最后一波超过半满的形状：`1` 照 CUTLASS 的启发式不切（例如 chunk 2048 的 qkv、1K prompt 的 o 与 down），`force` 也切。

### 结果是否相同

不逐位相同。被切开的 tile，k 方向的 FP32 和分几段算、再按固定顺序相加，与上游从头到尾顺序累加的舍入不同；同一次启动里不切的 tile 算的正是上游的和。确定性：同一个形状每次运行位都相同。差别是 FP32 的重新结合，上界是 2 ×（k-block 数）× 2⁻²⁴ × S（S 是各 k-block 带缩放的部分和的绝对值之和），再加 BF16 舍入的两个 ulp。多数差别是一个 BF16 ulp，但输出因抵消而远小于部分和时，可以差很多个 ulp：按输出自己的 ulp 给不出上界。主机上的模型（每个 k-block 一次 FP32 FMA `accum += tmp × scale`，按 CUTLASS 单元的切分点分段，`test_fp8bs_streamk.py`，每个形状约 10⁶ 个输出）：o（4096 tile，k-block 32）与 qkv（1024）各有 79 与 52 个输出差一个 ulp，没有超过一个 ulp 的；down（2048，k-block 96）有 196 个不同，其中 22 个超过两个 ulp，最多 24 个 ulp，全部在上面的上界之内。对 float64 的误差与上游相同。这是模型，不是卡上的测量。

graph capture：每个 stream 在它第一次在 capture 之外、以至少 512 个 token 走 Wide 的调用时分配工作区（不管这个形状切不切）。之后这个 stream 上被捕获的调用也走孪生：工作区的地址进了图，工作区与引擎同寿命、不移动，CUTLASS 清 flag 的 memset 在图里是一个节点。从没有过这种 eager 调用的 stream 上捕获时，没有工作区，用上游的 kernel（capture 里不分配）。服务端的 prompt chunk 默认是回放 prefill 图的（上游 PATCHES #27，`csrc/src/serve/family/impl/runtime/prefill_graph.h`，`SUROGATE_SERVE_PREFILL_GRAPH=0` 才关）：启动时先在 `device.stream` 上 eager 跑一个整 chunk（`warm_prefill`），再在同一个 stream 上捕获 128、256、…直到 chunk 的每个桶（`precapture_prefill_graphs`）。warm-up 那一轮就分配了工作区，所以捕获的 prompt GEMM、之后按需捕获的混合轮和它们的 eager 回退，同一个形状走同一个 kernel，位相同。512 个 token 的下限只看本轮 GEMM 的列数，不分 prompt 与 decode：至少 512 个 lane 的 decode 轮（`--max-num-seqs` 至少 512 时才会有）与至少 512 列的推测解码 verify 轮（lane 数 ×（k+1））也走孪生，结果同样不逐位相同；lane 数远小于 512 的常见设定里 decode 轮不走孪生。这些轮最宽的 warm-up 在 decode 图捕获之前 eager 跑（`csrc/src/serve/family/impl/runtime/program_impl.h` 的 `warm_ordinary`，MTP 是 `warm_wide`），工作区在捕获之前就有，eager 与 graph 照样一致。（这一版之前，capture 里一律不用孪生：服务端回放的 prompt 图里全是上游的 kernel，开关在服务端几乎不起作用。）主机检查 `capture_after_warmup` 按这个真实顺序验证规则。

### 内存

每个（设备，stream）一块 32 MiB 的工作区（partial 与 flag），在这个 stream 第一次在 capture 之外以至少 512 个 token 走 Wide 时分配（服务端是启动时的 warm-up chunk），最多 8 个 stream；需要更多的调用走上游的 kernel。CUTLASS 对 170 个 SM 上 Qwen3 8B 与 4B 的 prompt 形状要 5–21 MB（probe 打印的数）。每次被切的调用多一次 flag 的 memset。

### 时间（估计，未在 RTX 5090 上测量）

按 k-block 计时的模型（每个 k-block 同样的时间，fixup 1–3 个 k-block；`surogate_fork/fp8bs_streamk.h` 的 `estimate`，probe 每行打印）：8B 四个 GEMM 合计，chunk 4096 少 7.0–7.4%，chunk 2048 少 11.3–12.9%，1K prompt 少 7.3%（`1`）或 15.9%（`force`）。审查者扣掉 fixup 与 memset 之后的净值：chunk 4096 约为 8B GEMM 时间的 4–5%，8K 冷 prompt 少 8–13 ms，32K 少 30–55 ms；默认的 chunk 2048 大约翻倍。都是估计，待 RTX 5090 实测。这些估计要求 prompt 图里是孪生：服务端默认的 prefill 图现在满足（见上面的 graph capture）。9B（NVFP4）不走这条路线（它的 CUTLASS 路线已有上游的 stream-K tile）。

### 没有做的部分

同一个工作包的另一个想法 S3i-E1（把 SwiGLU 与 down 投影的 1×128 FP8 量化并进 gate_up 的 epilogue，原定 T140）核查后没有做：1×128 的组要一个 token 的 128 个 gate 列与 128 个 up 列在同一个 CTA 里，也就是 128 × 256 的 tile；CUTLASS 的 sm_120 blockwise collective 加上默认 epilogue 的共享内存预留只剩一个 stage，编译时 `Stages >= 2` 的 static_assert 失败（nvcc 13.5，sm_120a，实际编译过）；两份 FP32 累加器在 128 × 256 时每线程要 256 个寄存器；gate 第 j 行与 up 第 I + j 行配进同一个 tile，在 GemmUniversal 的平坦权重步长里表达不出来，只能自写 mainloop 或在 bind 时交错存储的行，而 decode GEMV、窄与中 tile、q/k/v 分段和 LoRA 都按原来的行序读。没有找到安全的做法，树里没有它的任何部分。

### 做法

- `surogate_fork/fp8bs_streamk.h`（纯主机）：开关、512 token 下限、CUTLASS v4.6.1 `get_num_sk_tiles`/`get_num_sk_units` 的分解模型和估计。
- `surogate_fork/fp8bs_streamk_kernel.cuh`：`WideStreamK` 是上游 `Wide<WithResidual, false>` 的定义，只把 `StreamKScheduler` 填进 `BlockwiseGemm` 新加的调度器参数；`static_assert` 确认 mainloop 与 epilogue 的类型与上游的 Wide 相同。`fork_run` 设分解方式与确定性归约，然后照上游的顺序 `can_implement`、工作区、`initialize`、`run`。
- `fork/native/serve/fp8bs_streamk_wide.cu`：开关的读取、每个 stream 的工作区、`launch_wide_streamk`；由 `fork_native.cmake` 加进 `sinfer_fp8_block_sm120`（只在有 sm_12x 目标时；否则那里是上游的 stub）。
- 上游的挂接点：`fp8_block_sm120_gemm.cuh` 里 `BlockwiseGemm` 多一个默认 `void` 的 `TileScheduler` 参数（`void` 就是上游的类型）、`launch_blockwise` 在参数建好之后把它交给 `Def::fork_run`（只有孪生的 Def 有 `ForkStreamK`，其他实例化里这个分支被丢弃）、孪生的声明；`fp8_block_sm120_gemm.cu` 在上游的 `choose_tile` 之后先 `mode()`，再试孪生。开关关闭时，`fp8_block_sm120_gemm.cu` 与 `fp8_block_sm120_gemm_wide.cu` 的设备代码（sm_120a，真实编译命令，`cuobjdump -sass`）与改动前的构建完全相同。

### 本机检查

- `fork/patches/tests/native/test_fp8bs_streamk.py`：主机编译 `fp8bs_streamk_check.cpp`（开关取值、下限、与 T98 同一启发式的模型一致、对 CUTLASS 的已知答案、估计）；有 nvcc 与 CUTLASS 时编译 probe（上游的 `launch_blockwise` 对孪生的类型，读 CUTLASS 自己的调度参数：80 个形状，0 处不一致，归约确定，工作区不超过 32 MiB）；挂接点、运行顺序、构建与 GPU 条目、ledger、文档与卡上条目；float64 模型。
- sm_120a 编译（nvcc 13.5，`fp8_block_sm120_gemm_wide.cu` 的真实编译命令换成孪生的源文件）：孪生 kernel 168 个寄存器，STACK 0，LOCAL 0，与上游的 Wide 相同。这是编译结果，不是在卡上运行的结果。

### RTX 5090 上的检查

```bash
make serve-test-build
# eager（开关打开时走孪生）对同一 stream 上的 graph（必须逐位相同）、对另一个没有工作区的 stream 上的 graph（上游的 kernel）与 float64 参考；0 时全部逐位相同。
# 每行还打印孪生的启动计数（twin ran … want …）：被切的形状必须 eager 4 次、graph 2 次、参考 0 次，否则失败（孪生被拒绝时位检查本身发现不了）。
cd csrc/build-serve && ctest -R '^sinfer_fp8bs_streamk_(0|1|force)_test$' --output-on-failure && cd -
# kernel 时间：同一个二进制，开关 0 对 1（再对 force），比较每个形状的 eager_us。
for s in 0 1 force; do
  SUROGATE_FORK_SERVE_FP8BS_STREAMK=$s csrc/build-serve/serve_tests/sinfer_fp8bs_streamk_test --bench | grep '^BENCH' > fp8bs_$s.txt
done
# 端到端：Qwen3-8B-FP8 8K 与 32K 冷 prompt 的 TTFT（card T141-ttft-p*，默认 prefill 图开着），贪心输出允许个别 token 不同。
```

确认：三个 ctest 条目通过；`split=1` 的形状 eager_us 在 B 侧至少少 4%（o 与 down 在 chunk 2048 时估计少 20% 以上），`split=0` 的形状不变；8B 的 TTFT 下降。否定：`split=1` 的形状没有变快或变慢（fixup 与 memset 吃掉了收益），或 TTFT 不降，开关保持关闭；ctest 不通过（差别超出重新结合的上界、两次 eager 不同、同一 stream 的 graph 与 eager 不同、误差变大、被切的形状孪生启动计数不对）则孪生有缺陷或没有接上，不能用。ctest 输出里超过两个 ulp 的差别本身不是缺陷，只要在上界之内。卡上实验见 `fork/card/experiments.toml` 的 `T141-*`。

## 短 prompt chunk 的长 KV 历史拆到多个 CTA（ledger T142）

ledger T142，开关 `SUROGATE_FORK_SERVE_GQA_PROMPT_KV_SPLIT`：不设、空或 `0` 是上游；`1` 按下面的波数规则决定拆几段；`2` 到 `8` 固定拆成这么多段（给卡上的 A/B 用）；其他值在服务引擎构造时（`engine.cpp`，加载权重之前）抛出 `std::invalid_argument`，消息里有变量名，不论 KV 缓存类型与走哪条 prompt 路线；引擎之外（op 测试）在第一次走 e4m3 Q·Kᵀ 路线的稠密 prompt 启动时抛出（每个进程读一次）。stderr 上每种各一行、每个进程最多一次：开关打开时 `gqa prompt KV split (ledger T142): on (...)`；第一次 eager 发出拆分网格时 `... first split grid enqueued eagerly (N pieces, T tiles on S slots; ...)`，第一次把拆分网格捕获进图时 `... first split grid captured into a graph (...)`（各一次）；符合条件的启动因为形状以外的原因退回上游时（capture 时这个 stream 还没有工作区、stream 数已满、64 MiB 工作区分配失败、设属性失败、驻留数不同）`... an eligible launch runs unsplit: <原因>`。只有 `on` 一行不说明拆过；`first split grid` 一行也只说明主机选了拆分网格，不说明设备真的拆了：设备按每次启动或回放的历史决定（见下），服务端在启动时（warm-up 与历史为 0 的 prefill 图预捕获）就会打印这一行。设备真的拆了，由 GPU 测试证明（应拆的历史上输出与上游的位不同）。5090 极限研究的工作包 P16，想法 S3i-A1，按审查者的修正（段数比计划少）。

### 做什么，为什么

张量核 prompt 注意力 kernel（`gqa_attention_prefill_bf16.cuh`）一个 CTA 负责一个（64 行 query tile，query 头），从头到尾走完全部历史 key。短 chunk 接在很长的缓存历史后面（warm prompt：32K 共享前缀之后新来 512 个 token）时，CTA 很少，每个都要走 32K 个 key：

| 模型 | 512 token 的 CTA 数 | 170 个 SM × 每 SM 2 个 = 340 个位置 |
|---|---|---|
| Qwen3-8B（32 个 query 头，128 宽） | 8 × 32 = 256 | 86 个 SM 有两个，84 个只有一个 |
| Qwen3.5-9B（16 个头，256 宽） | 8 × 16 = 128 | 只占 38%，42 个 SM 空闲 |

（每 SM 2 个 CTA：sm_120a 构建里这些实例化是 180–188 个寄存器（128 宽）与 238–254 个（256 宽），`__launch_bounds__(128, 2)`；256 宽的 e4m3 Q·Kᵀ arena 49,408 B，kernel 申请最大共享内存 carveout。来自 `cuobjdump -res-usage`，不是卡上的测量。）

开关打开时，这样的启动改在 (tile, 头, 段) 的网格上跑：第 z 段走历史 key 块的第 z 份（最后一段还包括 chunk 自己的因果块），把未归一化的 FP32 输出行、行最大值与行和写进工作区；之后一个合并 kernel 用 log-sum-exp 的重缩放把各段合起来写 BF16 输出。

- 切法：历史中所有 query 都能看到的块 [0, base / 32) 均分成若干段（差不超过一块），最后一段再加上到 tile 最后一个 key 为止的块。所以每一段都以 tile 里每一行都可见的块开头，行最大值在第一块之后就是有限值，与不拆时相同。
- 主机端（每次启动，只看形状；CUDA graph 下主机不知道历史长度，所以这部分每个图桶固定）：比较不拆时的波数与拆成 s 段时的 ⌈tiles × s / slots⌉ / s，取最小的 s（2 到 8，相同时取小的），而且要不超过一段时间的 0.9 倍、工作区不超过 64 MiB。8B 512 token 得 5 段（模型 0.8，理想 0.753），1024 token 得 3 段。这条规则不看历史：8B 的 128–512 宽拆成 5–7 段，768–1024 宽 3–5 段，1408–1664 宽 2 段；9B 一直拆到 1920 宽。只有 2048 与 4096 宽的 chunk 因为 64 MiB 工作区保持一段。
- 设备端（每次启动或图回放，看 `positions[0]`）：历史至少 max(4096, 4 × width) 个 key、每段至少一块才真的拆。不满足时第 0 段走上游的整个范围、自己写输出（与上游逐位相同），其他段与合并 kernel 立即返回。用第 0 段而不是最后一段：硬件大致按 blockIdx 的顺序（x、y、z）分发 CTA，干活的 CTA 先拿到位置，空闲的只填剩下的位置。这不是免费的：约 1.7K token 以内的冷 chunk 或短历史 chunk 每个注意力层多出 (段数 − 1) × tiles 个只读 `positions[0]` 就返回的 CTA（8B 384 宽：6 × 192 = 1152 个，每个占 49 KB 共享内存）和 width × 头数个同样立即返回的合并 CTA（8B 384 宽 12,288 个），没有部分结果的读写。
- 补齐行（图桶把宽度向上取到 128 的倍数，超出有效 token 的输出行要写零）：拆分网格里每一段的输出列都从 0 开始，所以只由第 0 段写零，拆没拆都一样（`zeroes_pad_rows`）；补齐 tile 的其他段不读 `positions[0]`，直接返回。审查前每一段都写同样的零行：300 token 的冷 chunk 落在 384 的桶、7 段时，补齐 tile 写 7 次零，8B 每层约多 3 MB 的写（审查者的估计，没有测过）。主机检查按 kernel 的顺序走每个 CTA 的路径，数每一行被写几次：补齐行恰好一次，零行由几个 CTA 写与上游的网格相同。卡上的 `T142-cold-*` 用 512 token（512 的桶没有补齐行），看不到这一项。

不拆的情况：QSA 选择（Sparse）、滑动窗口、图像块、512 宽的头（它们的 z 维是输出列拆分）、int8 缓存、e4m3 缓存上的 bf16 Q·Kᵀ 路线与 bf16 缓存（这些 kernel 没有拆分的实例化；e4m3 缓存的服务端默认是 e4m3 Q·Kᵀ，`SUROGATE_SERVE_PROMPT_ATTENTION_FP8_QK`）。拆分实例化的每 SM 驻留 CTA 数与不拆的不同时也不拆（波数规则假设两者相同）。

### 结果是否相同

拆开时不逐位相同：FP32 的和分段形成再合并，属于重新结合；e4m3 P·V 路线里 P 按每段自己的运行最大值舍入成 e4m3。结果确定，每次运行位都相同。主机检查按 kernel 的顺序模拟（每段 32 key 一块的 FP32 在线 softmax，exp2，重缩放，然后 `merge_weights` 与合并的和），与 float64 比：拆开后的误差不超过不拆的 FP32 顺序误差的 2 倍加输出量级的 2⁻²⁰；四组例子里拆开的误差是 1.5e-8 到 2.0e-7，不拆的是 3.7e-8 到 1.9e-7。这是主机模型，不含 e4m3 的 Q 与 P，不是卡上的结果。设备端不拆的历史（见上）与上游逐位相同。

graph capture：每个 stream 在 capture 之外第一次走到这个启动时分配工作区（不管这次拆不拆）。之后这个 stream 上捕获的启动也拆：工作区地址进图，工作区与引擎同寿命、不移动。从没有 eager 走过的 stream 上捕获时没有工作区，用上游的启动（capture 里不分配）。服务端启动时先在 `device.stream` 上 eager 跑一个 warm-up chunk 再捕获 prefill 图（见 T141 一节），所以捕获的图里是拆分版本；段数在捕获时按桶的宽度定下，真正拆不拆由每次回放的历史决定。

### 内存

每个（设备，stream）一块 64 MiB 的工作区，最多 8 个 stream，不在引擎的 arena 里（与 T141 的做法相同）。实际用到：8B 512 token 5 段 42.6 MB，9B 512 token 5 段 42.3 MB，8B 1024 token 3 段 51.1 MB。开关关闭时不分配。

### 时间（估计，未在 RTX 5090 上测量）

波数模型加上部分结果的读写：8B warm 32K、512 个新 token，注意力约 9.8 TFLOP，现在 29–47 ms；5 段让它按模型少约 20%，扣掉每层约 85 MB 的部分结果读写与 36 次合并启动，约少 4–8 ms（warm TTFT 47–74 ms 中）。9B 少 1.5–3.5 ms（28–40 ms 中）；这取决于一个 SM 上两个 CTA 比一个快多少，没有测过。冷 prompt 不是不变：约 1.7K token 以内的 chunk 也用拆分网格（见上），每个注意力层多出空闲 CTA 与一次立即返回的合并启动；审查者的粗估是改成第 0 段干活之前每层约 10 µs，8B 300 token 的冷 prompt 36 层约 0.4 ms；改成第 0 段之后空闲 CTA 不再排在干活的前面，剩下的主要是合并启动，没有估过。卡上由 `T142-cold-*`（512 token 冷 prompt 的 TTFT）判断。都是估计，待 RTX 5090 实测。

### 没有做的部分

同一个工作包的另一个想法 S3i-E2（prefill 里 norm 直接写 GEMM 用的量化码，注意力 epilogue 直接写 o_proj 的 1×128 FP8 码，原定 T143）没有做。它只有在 amax 之前先舍入到 BF16 时才逐位相同；要在每个“唯一消费者是 A8/A4 GEMM”的 norm 处加融合版本（Qwen3 每层两处，Qwen3.5 的 `gdn_norm_gating_proj`；LoRA、logprob 与原生存储的层仍读 BF16），再加注意力 epilogue 的变体与 fp8_block 的 prepared planes 接法；审查者修正后的收益只有 8K 与 32K 的 1–2%（normed 张量的读多半命中 L2）。工作量与收益不相称，树里没有它的任何部分。

### 做法

- `surogate_fork/prompt_kv_split.h`（主机与设备都能用）：开关、波数规则 `choose_splits`、设备规则 `live`、切段 `piece_of`、工作区下标、合并权重 `merge_weights`、kernel 的部分结果写出 `store_partial`、统计 `split_launches` 与按原因的 `declines`、两种日志行（`note_launched`、`note_decline`）与测试钩子。
- `surogate_fork/prompt_kv_split_launch.cuh`（只被 launcher 包含）：每个 stream 的工作区、驻留数查询、合并 kernel（每个（token，头）一个 CTA，HeadDim / 2 个线程）与 `try_launch`。
- 上游的挂接点：kernel 多一个默认 `false` 的模板参数 `KvSplit`、最后多一个参数 `Args kv_split = {}`、`KvSplit` 时 `d_out0 = 0`、`[n_block_min, n_block_max)` 经过 `piece_of<KvSplit>`（`false` 时原样返回）、空闲段提前返回、行和定下之后写部分结果；launcher 多一行 include，在 e4m3 Q·Kᵀ 的稠密启动（头宽不超过 256）之前试 `try_launch`，上游自己的启动经函数指针调用，所以多传一个 `Args{}`；`engine.cpp` 多一行 include，`Engine::Impl` 的构造函数开头调用一次 `mode()`，让错误的值在加载之前就报错。

### 本机检查

- `fork/patches/tests/native/test_prompt_kv_split.py`：主机编译 `fork/native/tests/host/prompt_kv_split_check.cpp`（开关与环境变量、退回与第一次拆分的日志行各只打印一次（拆分行分 eager 与捕获）且按原因计数、不拆的历史只有第 0 段干活、波数规则对 8B 与 9B 形状的固定答案、切段的覆盖、按 kernel 顺序的 FP32 模拟对 float64，含因果对角 tile 与补齐行）；kernel、launcher 与引擎构造函数的挂接点；GPU 测试的构建条目与它的计数检查（与按本卡算出的 expected 比，不是只读计数）；ledger、本节与卡上条目。
- sm_120a 编译（nvcc 13.5，`gqa_attention_prefill.cu` 的真实编译命令，`cuobjdump`）：开关关闭时走的全部 1138 个函数（801 个 prompt kernel 实例化和这个文件里的其他 kernel）的 SASS 与改动前的构建逐条相同。第一版把 `n_block_min`/`n_block_max` 直接从 `fork_piece` 读出，63 个 QSA gather 实例化的 SASS 因此变了（指令数相同，选择不同）；改成 `KvSplit ? fork_piece.lo : n_block_min_all` 这样的三元式之后完全相同。新增 114 个拆分实例化：128 宽 182–194 个寄存器，256 宽 240–254 个，STACK 0，LOCAL 0（都在每 SM 2 个 CTA 的 256 个寄存器之内，与不拆的实例化相同的驻留数要在卡上由 `try_launch` 的检查确认）；合并 kernel 40–48 个寄存器，STACK 32（权重数组）。这些是编译结果，不是在卡上运行的结果。

### RTX 5090 上的检查

```bash
make serve-test-build
# 同一进程里开关关与开（测试钩子）：设备规则不拆的历史与上游逐位相同；拆开的历史对 float64 的最大误差不超过上游的 1.5 倍加 4e-3、
# RMS 不超过 1.1 倍加 1e-3；统计计数等于按本卡 SM 数 × 2 与波数规则算出的 expected（规则取的形状 eager 与捕获各 1 次，
# 不取的 0 次；170 个 SM 上两个模型的 32768/512 必须是 1），declines 为 0；短历史捕获、长历史回放的图与 eager 逐位相同。
# 每行打印 pieces、tiles、slots、expected、eager、captured 与 declines。
cd csrc/build-serve && ctest -R '^sinfer_prompt_kv_split_test$' --output-on-failure && cd -
# kernel 时间：每个例子 20 次 eager，关对开。
csrc/build-serve/serve_tests/sinfer_prompt_kv_split_test --bench | grep '^BENCH'
# 端到端：Qwen3-8B-FP8 与 Qwen3.5-9B，多轮 agent 负载的 warm TTFT（card T142-warm-*），与 512 token 冷 prompt 的 TTFT（card T142-cold-*）。
```

确认：ctest 通过；`--bench` 里 8B `history=32768 width=512` 的 `on_us` 比 `off_us` 至少少 10%，9B 的同一行至少少 15%，`history=1000`、`history=2048` 与 `width=4096` 的行不变慢超过 2%；warm TTFT 下降。否定：拆开的行没有变快（部分结果的读写或合并吃掉了收益，或两个 CTA 共用一个 SM 并不比一个快），或不拆的行明显变慢（两个近乎空的启动比估计贵），开关保持关闭；冷 prompt 的 TTFT 变差（`T142-cold-*`：空闲 CTA 与合并启动比估计贵），开关也保持关闭；ctest 不通过（误差超界、应拆的历史与上游的位完全相同即设备没有拆、统计计数与 expected 不同或 declines 不为 0、回放与 eager 不同、短历史的位与上游不同）则实现有缺陷，不能用，stderr 的 `an eligible launch runs unsplit` 一行说明是哪一步拒绝了拆分。端到端的比较只在 B 侧日志有 `first split grid` 一行、没有 `an eligible launch runs unsplit` 时才算数；那一行只说明主机发出或捕获了拆分网格，不说明 warm 回放在设备上真的拆了（ctest 证明设备会拆，服务端的回放拆没拆看不到）。卡上实验见 `fork/card/experiments.toml` 的 `T142-*`。

## decode 图的 executable 只留 K 个批大小（ledger T136）

ledger T136，开关 `SUROGATE_FORK_SERVE_GRAPH_LRU=K`（1 到 4096 的整数），默认不设（上游）；每个进程读一次，打开时启动日志有一行 `SUROGATE_FORK_SERVE_GRAPH_LRU=K: ordinary decode graph executables kept for at most K batch sizes …`。其他值（`0`、空串、带空格、超过 4096）在建计划时就报错退出；`SUROGATE_FORK_SERVE_GRAPH_LRU_TRACE` 只接受 `1`（不设为关），`0`、空串等其他值同样在建计划时报错。只作用于没有草稿头的引擎，并且 K 小于 decode 批容量（`lowers()`）；MTP、DFlash 引擎与 K 不小于批容量的引擎完全照上游。

### 做什么、为什么

没有草稿头的引擎在 `prepare_graphs` 里为每个（批大小 b，frontier 段）捕获一个普通 decode 图和一个串联（chained）图的定义，`instantiate_graph_family` 在启动时为每个（b，拓扑类）实例化、上传并运行一次 executable。定义（`cudaGraph_t`）在主机内存里；占显存的是 executable。`build_sequence_plan`（`layouts_impl.h`）为它们预留 `ordinary_graph_allowance_per_lane_bytes` × decode 批容量（有 base round 时再 × 2）：qwen3_5 每 lane 12 MiB（GGUF 路线 24 MiB），128 lane 时 1.5 GiB，`--kv-capacity auto` 把这部分永远让给图。负载里同一时间真正用到的批大小只是其中一部分。

开关打开后，定义全部保留，executable 只给最近用过的 K 个批大小留着（每个 round flavor 各 K 个）。一个条目是一个 b，包括这个 b 在普通与串联两个 family 里的所有拓扑类：上游的每 lane 预留本来就同时覆盖两个 family，所以一个条目仍在每 lane 的界内。计划改为预留 min(K, 批容量) 个批大小。

- 启动：`Cache::qualify` 对每个定义做与 `instantiate_graph_family` 相同的检验调用（实例化类里第一个 profile、上传、在代表状态上运行一次、其余 profile 逐个 update 并上传、最后装回第一个；主机测试检查调用的序列与上游相同），但每个 b 在实例化之前先进入 LRU，所以任何时候最多 K 个条目持有 executable。`fill()` 再把留下的 K 个条目（最大的 K 个 b）在两个 family 的所有类都实例化，于是 `prepare_graphs` 里的显存检查量的是 K 个完整条目，对比的是 K 个条目的预留。若 executable 的大小随 b 增大，这正好是最坏的组合。
- 每一轮（`launch_ordinary_round`）：`admit` 把这一轮的 b 设为最近使用，被挤出的条目在两个 family 里一起释放；然后 `ensure` 对不在显存里的 executable 实例化并在发射流上上传，再交给上游的 `install_graph_profile`。先释放、后实例化，所以未命中用的是被挤出者还回来的显存。若实例化或上传仍然失败（新的比被挤出的大，或别的分配拿走了空闲显存），就再释放别的条目（先同一 flavor，再另一个）重试；只有什么都不剩时错误才传到这一轮，与上游在 profile 切换时重建失败一样。
- `SUROGATE_FORK_SERVE_GRAPH_LRU_TRACE=1` 时，一轮每实例化一个 executable 就打印一行 `graph-lru: miss flavor=… b=… class=… family=ordinary|chained entry=new|held <ms> ms (entry misses N, instantiations M, evictions E)`。计时前后各同步一次流（`cudaGraphUpload` 只把上传排进流里就返回），所以 ms 包括主机上的实例化和 upload 在设备上的时间；这些同步让开着 trace 的轮变慢，tok/s 只在不开 trace 的运行里比较。`entry=new` 表示这一轮的 b 进入 LRU 时不在里面（条目未命中，模拟计数的单位），`entry=held` 是已在 LRU 里的 b 换到另一个拓扑类。一个条目未命中最多打印 2 × 类数 行（有 burst 时还有串联 family），所以条目未命中数要数 `family=ordinary entry=new` 的行（或看最后一行的 `entry misses`），不能数全部行。

### 结果是否相同

逐位相同：每个 b 仍然重放从它自己捕获的定义实例化出来的 executable，kernel、参数与 b 都不变；上游在每次 profile 切换时本来就从定义重新实例化（`install_graph_profile`，2026-08-29 的修复），这里用的是同一条路。变化的是时间（未命中的那一轮先实例化、上传）和 `--kv-capacity auto` 解析出的 KV 容量：KV 变大会改变显存压力下的准入与抢占，所以负载让 KV 成为瓶颈时，批的组成可能不同；批的调度相同时每个请求的输出逐位相同。

### 内存

- 预留（估计，不是测量）：K = 32、128 lane 时 1.5 GiB → 384 MiB，省下 96 × 12 MiB = 1.125 GiB（有 base round 时 2.25 GiB）。27B 的 FP8 KV 每 token 32 KiB，约 36,864 个 token；35B-A3B 每 token 10 KiB，约 118k token；8B BF16 每 token 144 KiB，约 8.2k token。实际省下的会少一些：每 lane 的 12 MiB 里有一部分是驱动与模块状态，不随 executable 的个数变化（`layouts_impl.h` 的注释），这部分有多大没有量过。
- 启动的峰值：任何时候最多 K 个条目，所以不超过上游。
- 主机内存：不变（定义上游本来就全部保留）。
- 预留太小时会大声失败：开关降低预留时，即使驱动无法把占用归到本进程，图超过预留也拒绝启动（T85 的做法），信息末尾写出开关的值和批容量。代价与 T85 相同：启动时不能与同卡上另一个进程的分配重叠。

### 时间（估计）

`poisson_batch_sizes`（测试里的模拟，开环 Poisson 到达，平均输出 512 token，上限 128，40,000 轮）：平均 100 个活跃 lane 时 K = 32 有 0.9% 的轮未命中，K = 24 有 1.3%；平均 64 个时 K = 32 有 0.45%。一次未命中要实例化并上传一个 b 的普通与串联 executable，假定 6–20 ms（未测量；节点多的串联图可能更久），对 20 ms 的一轮平均代价约 0.3–0.9%，尾部是每次未命中多一轮慢轮。在 RTX 5090 上测量之前不能说它不变慢；所以默认关闭。

### 与已有开关的组合

T85 只管 MTP 计划，T136 只管没有草稿头的计划，不会同时起作用。T66–T68 也只改启动时扣掉的字节，与 T136 相加；T68 的 checkpoint 网关与 elastic KV 的 overcommit 网关看的是空闲显存，它们的余量（`SUROGATE_SERVE_ELASTIC_KV_HEADROOM_MIB`，默认 1 GiB）远大于一个条目，未命中先释放再实例化，不需要额外的空闲显存。上游的 `SUROGATE_SERVE_GRAPH_UPDATE_INPLACE=1` 下，被释放的 executable 由 `ensure` 先重新实例化，原地 update 只用于已在显存里的 executable。混合轮（prefill 与 decode 同轮）的图属于 prefill 图族，不受影响。流水线 stage 没有串联 family，条目只有普通图。T94（`SUROGATE_FORK_COLOCATE_CONCURRENCY=auto`）在 serve 路线上给 lane 定数量时扣掉图的预留：开关设为 K 时只给前 min(K, 128) 个 lane 扣（引擎也只预留这么多），K 的值按引擎的规则检查，不合法时同样报错。

### 本机检查

- `fork/patches/tests/native/test_decode_graph_lru.py`：把 `program_impl.h` 里上游的 `select_graph_profile`、`select_graph_topology`、`install_graph_profile` 与 `instantiate_graph_family`，`program.h` 里的三个结构体，以及 fork 头文件编译成主机 C++，用记账显存字节的假 executable 按 `prepare_graphs` 与 `launch_ordinary_round` 的调用顺序驱动：检验调用与上游逐条相同；每一轮发射的 executable 已上传、来自所请求 profile 的定义，序列与上游相同；每个 flavor 持有 executable 的批大小不超过 K，普通与串联一起离开；活着的字节不超过 K 个完整条目（预留的界）；空闲显存被别人拿走时再释放别的条目恢复，什么都不剩时错误传到这一轮。计划的算术从 `layouts_impl.h` 的 None 分支截出编译（不设：128 × 12 MiB；K = 32：32 × 12 MiB，base round 时 × 2）。LRU 与模拟里的 `OrderedDict` 逐个比较未命中数。去掉挤出时的释放、只释放普通 family、启动时不先进入 LRU、失败时不重试，这四个变体各自让测试失败。trace：只有 `1` 打开、`0` 与空串报错；每个实例化前后各有一次同步；`family=ordinary entry=new` 的行数等于按每轮 b 逐个模拟的 `OrderedDict` 未命中数；不开 trace 时轮里没有同步。`fork/patches/tests/grpo/test_colocate_concurrency.py`：开关为 K 时 T94 只给前 min(K, 128) 个 lane 扣图的预留，不合法的值报错。
- 编译：qwen3_5 的 `variant.cpp`（实例化 `layouts_impl.h` 与 `program_impl.h`）按真实的编译命令编译通过，目标文件里有开关的字符串。没有链接，也没有在 GPU 上运行。

### RTX 5090 上的测量（未验证）

```bash
# 第 1 步：启动时的预留与实测（27B nvfp4-all，128 lane，2304 上下文）；不设与 K = 32 各一次。两侧都用卡片
# T136-k32-s27b 的设置：对话 checkpoint 降到 1 个、FP8 KV（默认设置下 27B 128 lane 预计拒绝启动，与 T67-s27b-nvfp4 相同）。
SUROGATE_SERVE_CONVERSATION_CHECKPOINTS=1 SUROGATE_SERVE_MEM_TRACE=1 surogate serve <artifact> --max-num-seqs 128 \
  --max-model-len 2304 --kv-capacity auto --kv-cache-dtype fp8 \
  2>&1 | grep -E 'KV capacity|graphs instantiated|decode graphs captured'
SUROGATE_SERVE_CONVERSATION_CHECKPOINTS=1 SUROGATE_FORK_SERVE_GRAPH_LRU=32 SUROGATE_SERVE_MEM_TRACE=1 surogate serve \
  <artifact> --max-num-seqs 128 --max-model-len 2304 --kv-capacity auto --kv-cache-dtype fp8 \
  2>&1 | grep -E 'KV capacity|GRAPH_LRU|graphs instantiated|decode graphs captured'
# 第 2 步：未命中的代价与次数：用第 1 步 B 侧的服务端设置，再加 SUROGATE_FORK_SERVE_GRAPH_LRU_TRACE=1，
# 跑 100 个用户的 decode 负载（第 3、4 步的服务端也用第 1 步的设置，第 4 步不开 trace）。
python3 -m surogate.serve.tools.bench.serve_http_bench --url http://127.0.0.1:8080 --model <name> --concurrency 100 \
  --prompt-tokens 512 --output-tokens 512 --warmup 15 --seconds 120
# 服务端日志：grep 'graph-lru: miss'，看每行的 ms（含 upload）；条目未命中数 = grep -c 'family=ordinary entry=new'。
# 第 3 步：贪心输出与不设开关时比较（同一并发、同一请求集合，KV 不成为瓶颈）。
python3 -I fork/patches/bench/serve_greedy_diff.py run --url http://127.0.0.1:8080 --model <name> --out off.jsonl
python3 -I fork/patches/bench/serve_greedy_diff.py run --url http://127.0.0.1:8080 --model <name> --out on.jsonl
python3 -I fork/patches/bench/serve_greedy_diff.py diff off.jsonl on.jsonl
# 第 4 步：第 2 步的负载在两侧各跑一次，比较生成 tok/s、TTFT 与 ITL 的 p99。
```

确认：第 1 步 `KV capacity … resolved=` 增加约 1.125 GiB 换算的 token（27B FP8 KV 约 36k），`graphs=` 的实测不超过预留，引擎正常启动；第 2 步每行的 ms 在 30 ms 以内，条目未命中占轮数的比例与模拟同一量级（模拟是开环 Poisson 负载，0.9%；这里是 100 个用户的闭环负载，只比较量级）；第 3 步 `diff` 退出码为 0；第 4 步生成 tok/s 下降不超过 1%。A 侧（不设开关）在这些设置下仍拒绝启动时，那是默认预留本身的问题，不是 T136 的结果，比较不成立，先查 T67-s27b-nvfp4。否定：B 侧 K = 32 时拒绝启动而 A 侧能启动（每 lane 预留里不随个数变化的部分很大，单个条目的界不够，要先量出那部分再决定）、未命中超过 30 ms 或 tok/s 下降超过 1%（把 K 调大或不用）、`diff` 不为 0（缺陷）。

## 回放直接用前向保留的 qkv、注意力输出投影与 gate/up（ledger T130）

ledger T130，开关 `SUROGATE_FORK_KEEP_GEMM=1`（也认 `on`），默认不设（`0`、`off` 同样是关，上游的路径；每个进程读一次；别的取值在第一次前向开始时（`fork_keep_gemm_prepare` 里）抛出 `std::invalid_argument`，消息里写出变量名）。余量 `SUROGATE_FORK_KEEP_GEMM_MARGIN_MIB`，默认 max(2 GiB, 卡的 6%)（T93、T117 的规则），不是 MiB 整数时在定计划时抛出；不定计划的运行（没有 LoRA、FP8 配方等不起作用的情况）不会读它，写错也不报。来源：性能分析的工作包 P04（想法 N3i-1，以及 N2i-1 的一部分，见下面“没有做的部分”）。

### 做什么，为什么

重计算开启时，`qkv`、`att_out` 与融合 gate/up 的输出 `up` 的共享策略是 `when_recomputed`（`surogate/dsl/modules/attention.py`、`mlp.py`，测试 pin 住），所以 `replay_layer_forward` 在每层反向之前重跑稠密层四个冻结 GEMM 中的三个（T31 已经去掉了没人读的 down GEMM），连同它们的 LoRA 前向。Qwen3-0.6B 一行 32k：2 × 12.58M 参数 × 28 层 × 32,768 token = 2.31e13 FLOP/行（估计）。T117 只保留注意力输出与 LSE，T31 只去掉死的 GEMM，这三个 GEMM 的输出是活的，两者都不处理。

开关打开时，第一次训练前向开始之前、在任何捕获之外（`GraphExecutor::execute_forward` 在权重缓存预热之后调用 `fork_keep_gemm_prepare`）先定一个保留计划（`fork/native/include/surogate_fork/keep_gemm.h`）：前向图中每个可以保留的 matmul（普通的 qkv、att_out、up matmul，以及生产融合 `matmul_swiglu` 的 `up` 输出）是一个候选，按“每保留一字节省下的 GEMM FLOP”（2 × 输入特征数 ÷ 元素字节）从大到小贪心地放进预算，相同时按层、再按投影的顺序；放不下的跳过，较小的仍然试。预算 = 当时的空闲显存 − 余量 − T117 可以保留时它的槽 − T133 可以保留时它的槽（注意力前向与 GDN 前向每字节值得更多，先留给它们；两者都在前向中、计划的块之后分配）。T133 的预留每个 GDN 层是 `gdn_keep::slot_bytes`，按这次前向的文档数（不超过 graph 上限时就是槽的最终大小，超过时是下限），没有文档边界的前向不给 T133 预留（T133 本来也不保留）。GDN op 的层号按 GDN op 自己的方式取（`op_layer_idx`：输入的层号与 `blocks.N.*` 名字；编译器只给 matmul 设 `attrs.layer_idx`，GDN op 那里是 −1，以前按它判断时预留一直是 0）。这一预留只按源码与结构测试核对过，未在 RTX 5090 上验证，日志里 `for T133` 是否非零要在卡上看。Qwen3-0.6B 一行 32k、预算 16.75 GiB 时：28 层的 att_out 全部（输入 2048，每层 64 MiB，共 1.75 GiB），再是第 0–23 层的 qkv 与 gate/up（输入 1024，每层 256 + 384 MiB，共 15 GiB），去掉回放 GEMM FLOP 的 88%（2.03e13）。日志打印一行计划：`[fork T130] keep GEMM: plan keeps N of M projection outputs, X MiB (free …, margin …, reserved for T117 …, for T133 …, T=…)`。

计划中的每个槽也在这一步 `cudaMalloc`，前提是分配之后空闲显存仍不少于余量（不够时打印 `not kept`，照旧重算，之后不再尝试）；之后每次即时的训练前向之前，这一步只给变大了的形状换块（被捕获用过的块不换），已经放得下的块不碰（`prepare_needs_block`）：交给 `Book::slot_for_record` 会把记录标成无效，而之后被捕获的 split-attention 分段重放时只在显卡上复制、不经过主机的记录，没有人再把它标回有效，从第二步起每个恢复都会落空（结果仍然相同，收益却没了，日志也不说）。之后 `dispatch_matmul` 与 `dispatch_matmul_swiglu` 在 GEMM 与 LoRA slice 之后把计划中的输出复制进它自己的槽。槽按（层，投影，序号）区分：序号是这个 op 在同一层、同一投影类型的可保留 matmul 中按图顺序的位置。Qwen3.5/3.6 的全注意力层有分开的 q、k、v 三个投影，线性注意力层有 `lin_in_proj_qkv` 与 `lin_in_proj_z`，它们都标成 `MatmulOp::QKV`；每个都有自己的槽，回放时每个 op 拿到的是它自己前向写的块（以前按（层，投影）只有一个槽时，k 与 v 大小相同，回放会把 V 当成 K，梯度错而不报错）。回放时 `replay_layer_forward` 在每个 op 之前调用 `fork_keep_gemm_restore`：槽里是这一层这次前向的记录时，把指向槽的张量存为这个 op 的输出（零复制：回放后面的 op 与反向都直接读槽），并像 `dispatch_matmul` 那样把这一层的 block 激活槽指过去，然后跳过这个 op（不跑 GEMM，也不跑 LoRA 前向）。融合的 `matmul_swiglu` 只保留 `up`，激活用 `dispatch_matmul_swiglu` 里同一个 `swiglu_forward` 调用、同样的形状从槽重建。回放的 persist 一步不再复制指向槽的已保存张量（`fork_keep_gemm_owns`）：槽只会被下一次训练前向改写，那时这一层的反向早已结束。

槽的记账与 graph 规则就是 T117 的 `Book`（`keep_attention.h`），索引是（层 × 3 + 投影）× 8 + 序号：评估前向只让记录失效（下一次训练前向怎样让它重新有效见下一段）；捕获走到记录点却没有记录（包括计划还不存在时的捕获）的输出在这次运行里不再保留（日志打印一次）；捕获里写进已有的块是允许的，捕获用过的块不搬家。因为槽在前向开始之前就已分配，matmul 在捕获中运行也能记录：打包长文档（行内有文档边界）且开着 CUDA graph 时，`train_step_graphed` 的预热前向走 split-attention 模式，matmul 所在的分段在第一次执行时就被捕获（只有 FlashAttention 与捕获不安全的 op 即时运行），之后的整步捕获也在捕获中运行这些 matmul；两者都写进准备好的槽。以前计划与分配放在第一次记录时，这种配置下第一次记录就在捕获中，所有输出都被标成不再保留，开关不起作用。仍然一个也不保留的情况：第一次训练前向本身就在整步捕获里（之前没有即时的前向）；行长在捕获过的块之上变大时，那些输出在这次运行里不再保留。

评估与打分前向夹在训练前向之间：split-attention 模式下训练前向的 matmul 在被捕获的分段里重放，不经过主机的记录，反向却是即时的，每个恢复都在主机上查 `valid`。一次没有文档边界的评估（不分段，主机的记录照常运行，`eval_forward`）或一次关掉保存的打分前向（`compute_logprobs`，即时，`forward_without_record`）会把 `valid` 清掉；以前之后没有任何主机代码再把它设回去，这次运行剩下的每个恢复都落空（结果相同，收益没了，日志也不说）。现在 `Store` 按 graph 缓存（split-attention 分段、整段前向 graph）记下每个槽的 op 最近一次被捕获时做了什么（`Captures`）：训练前向的记录复制进了槽（Writes），或者没有复制（Skips，例如评估捕获了这些分段）。捕获总会运行主机代码，graph 只在捕获之后重放，所以这份记录总是最新的。准备步骤在每次训练前向之前按这次前向要走的缓存（`mSplitAttentionGraphs`）处理放得下的块（`keep_gemm.h` 的 `rearm`）：Writes 且块被捕获用过、没有被标成不再保留、上次记录的字节数相同时，把记录标成有效（这次前向的重放会在反向之前改写它）；Skips 时标成无效（重放不复制，块里是更早的前向；以前这种情况下恢复会读到上一步的块）；否则不动。这次前向若即时运行或重新捕获，主机的记录随后照常设 `valid`。Skips 本身不会自己消失：这些 graph 由训练与评估共用，只在不存在时捕获，`GraphExecutor` 只在 B 或 T 变化时重置（`mGraphB` 从 0 开始，所以第一次没有文档边界的前向会把所有 graph 重置一次）。如果评估先于训练碰到第一行没有文档边界的数据，这次重置会毁掉训练捕获的分段，评估随后捕获整段前向 graph 与新的分段（Skips），训练从此重放它们，这次运行剩下的每个恢复都落空（结果仍然相同，收益没了）。所以训练前向在 `GraphExecutor` 决定是否捕获之前（在 B/T 的重置检查之前、准备步骤之前）先调用 `fork_keep_gemm_recapture`：这次前向要重放的缓存（分段；或整段 graph 已存在时的整段前向）被评估捕获过（`Captures` 的 foreign 标记，只有不记录的前向在捕获中设它），并且有一个计划保留的槽在那里是 Skips 时（`keep_gemm.h` 的 `wants_recapture`），返回真，`GraphExecutor` 调用上游的 `reset_cuda_graphs()`（与 B/T 变化时的重置相同），`Captures` 全部清空，这次训练前向带着记录重新捕获。代价是一次重新捕获（前向与反向的 graph），每次对应一次评估的捕获；训练前向自己的捕获从不设 foreign，所以不会每步都重捕获。日志打印一次 `[fork T130] keep GEMM: the … graph this training forward would replay was captured by an evaluation …; its CUDA graphs are dropped and captured again by this forward (logged once)`。之后仍遇到 Skips 时（只剩没有重放的情况）日志打印一次 `[fork T130] keep GEMM: layer N …: the forward graph this training forward replays was captured by a forward that does not record …`，这些输出在这次前向里重算。dispatch-PP 的分段执行（`force_linear`）不做这两步。

在 LoRA 运行里用基座模型打分（`compute_logprobs` 且 `use_lora=false`）时，这一次前向会把 LoRA 状态摘掉；准备步骤先按请求判断是不是训练前向，不是就直接返回，所以不会打印 `off in this run: no LoRA` 一行。

### 结果是否相同

逐位相同，前提与 T117 相同（重计算的约定）：回放的 GEMM 用前向的输入、同样的 kernel 重新算这些输出，保留的字节就是它会算出的字节；LoRA 的反向从保存的输入重新算 x·A（`backward_lora_layer`），跳过的 LoRA 前向没有留下后面要读的东西；dropout 的种子只取决于层、目标与 micro-step。cuBLASLt 在前向与回放中为同一形状选了不同算法时，回放本来就不逐位重现前向，这时反向读到的是前向自己的字节。

不起作用（上游路径）：`recompute: false`、sequence chunk、MoE rollout parity、FP8 或 FP4 的前向配方（它们在 GEMM 里量化并记录 amax，所以 fp8-hybrid 的 Qwen3-8B 不受影响；fp8-hybrid 可以用 T152 的开关打开，见[那一节](#回放在-fp8-hybrid-下也用-t130-保留的投影输出ledger-t152)）、FP8 delayed scaling、有权重管理器（offload、streaming、分片）、tiled MLP、带 bias 的 matmul、单独的 gate 投影、分组（MoE）LoRA slice、后面不跟反向的前向。没有 LoRA 的全量微调也不起作用（日志打印一行 `[fork T130] keep GEMM: off in this run: no LoRA …`）：优化器状态（AdamW 每个参数 8 字节，Qwen3-0.6B 约 4.5 GiB）在第一个优化器步才分配（即时路径在 `step()` 里，`train_step_graphed` 在预热之后），反向的跨层缓冲也在第一次反向时才定大小，都在 T130 分配槽之后；槽把空闲显存填到余量（默认 2 GiB），全量微调会在第一个优化器步 OOM。LoRA 的优化器状态很小，分析与卡上实验也都是 LoRA。

其他条件让它不起作用的 LoRA 运行（FP8/FP4 配方、FP8 delayed scaling、权重管理器、tiled MLP）在第一次训练前向时打印一行 `[fork T130] keep GEMM: off in this run: <原因> …`，并且在 matmul 的记录点不建 `Store`：以前这种运行里被捕获的训练前向（例如 fp8-hybrid 的整段前向 graph）会把槽标成不再保留，打印 `ran inside a CUDA graph capture` 那一行，而卡上实验把那一行读成“T130 丢了槽”。那一行现在每个 `Store`（每个执行器）打印一次，另一个执行器先打印不会盖掉训练执行器的那一行。

原生 co-located GRPO 的两条执行路径上开关都被关掉（与 T117 相同的理由）。serve 路径：训练阶段的第一次训练前向在 `begin_shared_training` 让 `SharedServer` 睡下、释放 KV 之后运行，准备步骤按那时的空闲显存把槽分配到余量为止（T130 没有行长下限，所以这条路线在 bf16 LoRA 上总是打开的），下一次 `publish_shared_adapter` 唤醒时要重新映射 KV，T94 的预留不包括这些槽，运行可能在第一步之后停下。training 路径：每个训练阶段的 `begin_training` 调用 `reset_decode_state`，`DecodePagePool::trim` 释放所有缓存的 decode 页，随后的训练前向把这块也算成空闲、把槽分配到余量，下一个 rollout 阶段的页池只剩余量。`grpo_native_colocate` 在建 `GRPOTrainer` 之前紧接着 T117 的检查调用 `surogate/_fork/keep_gemm.py` 的 `turn_off_under_sleeping_server`：删掉这个变量并打印一行 `[fork T130] SUROGATE_FORK_KEEP_GEMM=… is turned off for native co-located GRPO on the <路径> path …`（原生侧在之后的第一次准备或记录时才读它）。第一版只关 serve 路径、training 路径保留开关，那是错的（按代码阅读，未在卡上运行）。没有在 GPU 上验证。

### 显存与收益（估计，未在 RTX 5090 上测量）

显存：多出保留的输出（上面的 16.75 GiB 是 0.6B 一行 32k 时的上限；实际按空闲显存与余量定）。这些槽在第一次前向之前分配，比 T121 按空闲显存决定常驻梯度层数要早；T121 的日志会写出 T130 的槽占了多少 MiB，要给常驻梯度留地方时调大 `SUROGATE_FORK_KEEP_GEMM_MARGIN_MIB`。第一次前向之后才分配的东西（LoRA 的优化器状态、反向的跨层缓冲）要放进余量里；全量微调的优化器状态放不下，所以没有 LoRA 时开关不起作用（见上）。T100 的 micro-batch 规划在开关打开、有 LoRA、重计算开着、前向配方是 bf16 且没有 `offload_master`/`shard_weights` 的权重管理器时（`keep_gemm.applies`，配置看得到的 RunFacts）保持配置的拆分而不探测（fp8-hybrid、NVFP4 下开关不起作用，照常探测）：探测的预热前向也会先把槽分配到余量，每个候选量到的空闲显存只是这个余量。分析给的配置 B（T117 + T115 + T31 + T107）峰值约 10.5–11 GiB，加上之后约 27–27.5 GiB。回放的临时显存不变：恢复时仍按原样为保留的输出取一次输出张量（随后指向槽），融合 op 的 SwiGLU 激活也照样分配并从槽重建，所以这里不省回放的临时缓冲。

时间：去掉的 2.03e13 FLOP 在 190–215 TF/s 下约 0.095–0.107 s/行，加上 rank-16 LoRA 前向的 slice 约 0.01–0.02 s；前向一侧的复制（16.75 GiB 读一次写一次，约 36 GB）在 1.5–1.6 TB/s 下约 0.022–0.024 s 要扣掉（让 GEMM 直接写进槽需要缓冲计划里按层的共享策略，没有做）。净收益约 0.07–0.10 s/行，是配置 B（2.31–3.35 s/行）的 2–4%。这是按 FLOP 与带宽的估计，待 RTX 5090 实测。

### 没有做的部分

工作包里 N2 的部分（fp8-hybrid 的 Qwen3-8B LoRA：按层选“回放 / 精简保存 / 完整保存”、精简集合在反向里用前向的 kernel 重建两个 RMSNorm 与 SwiGLU、计划在第一次捕获之前写进缓冲计划）没有做：它需要在上游的缓冲计划里引入按层的共享策略、在反向中加 norm 与 SwiGLU 的重建 op，并且要在 FP8 配方上逐配方核对量化与 amax，改动面远大于这里，没有 GPU 无法验证。按 FLOP 的估计（−65 到 −115 ms/micro-step，分析的数字）记在这里供以后参考。

### 本机检查

- `fork/patches/tests/native/test_keep_gemm.py`（`fork/dev test patches`，不需要 GPU）：用主机编译器编译 `keep_gemm.h` 与 T117 的 `keep_attention.h`，检查开关与余量拒绝错误取值；哪些 op 可以保留；贪心计划在一组预算上从不超出预算、预算变大不会保留得更少、att_out 先于 qkv/up；0.6B 一行 32k、16.75 GiB 时恰好是 28 层 att_out 加 24 层 qkv + gate/up、去掉 88% 的 2.31e13 FLOP；按真实顺序的一次运行（前向按图的顺序记录、回放按反向顺序恰好恢复计划中的输出、评估使记录失效、下一次前向重新记录、计划之前的捕获使之不再保留、被拒绝的分配不再尝试）；一层里同一投影类型的几个 matmul（Qwen3.5 的 q、k、v 与 `lin_in_proj_qkv`/`lin_in_proj_z`）各有一个槽，回放时每个 op 读到的是它自己前向写的块（用带标记的主机块检查）；打包长文档开着 CUDA graph 时的真实顺序（前向之前的准备步骤在捕获之外分配，第一次记录在被捕获的分段里，回放也在捕获里，两步），以及没有准备步骤时同样的顺序使所有输出不再保留；之后两步在每次前向之前跑准备步骤、分段只在显卡上重放（不调用主机的记录），恢复仍然成功（准备步骤若把放得下的块交给 Book，这里失败）；评估与打分前向夹在分段重放的训练前向之间的真实顺序（有 `rearm` 时之后每个恢复都命中并读到这一步的块，没有时一个也不命中；训练前向重放评估捕获的分段时不恢复，没有 `rearm` 时恢复的是上一步的块）；`GraphExecutor` 共用 graph 的真实规则（`mGraphB` 从 0 开始的第一次重置、只在不存在时捕获）下训练与评估交替的顺序：评估先碰到没有文档边界的一行（`Td Td Td Ed En Ed Td×6`）时，没有重新捕获只有前 3 步命中，有时 9 步全部命中、只重置一次；4000 个随机顺序里从不恢复过期的块，有重新捕获时每个训练前向都恢复全部保留的输出，重置次数不超过评估捕获的次数；以及 `graph_executor.cpp` 里重新捕获调用的位置（在两条路径的决定之后、B/T 重置、捕获决定与准备步骤之前）；全量微调时 `run_allows` 为假；准备步骤先按请求返回，再查 LoRA。`test_micro_batch_auto.py::test_kept_projections_keep_the_split` 检查 T100 在开关打开时保持拆分，关、重计算关、全量微调、FP8/FP4 配方、`offload_master`/`shard_weights` 时不受影响。探针还检查 `off_reason`、`record_needs_store`（不起作用的运行不建 `Store`）与每个 `Store` 一次的 `poison_note_due`，pin 住记录点在建 `Store` 之前返回。`fork/patches/tests/grpo/test_keep_gemm_colocate.py` 检查两条路径都删掉开关（以及 training 路径的前提：`begin_training` 先修剪 decode 页池）、其他情况不动、调用在 `GRPOTrainer` 之前。另外 pin 住 `matmul.cpp`、`matmul_swiglu.cpp`、`compiled_ops_execute.cpp`、`compiled_ops.h`、`graph_executor.cpp`（准备调用在即时分支的预热之后、op 运行或被捕获之前）与 CMake 中的改动位置，三个输出的共享策略，Qwen3.5 投影都映射到 `MatmulOp::QKV` 这一前提，以及 T121 的空闲显存提示里写出 T130 的槽。
- 用 `compile_commands.json` 的真实命令编译了 `keep_gemm_dispatch.cpp`、`matmul.cpp`、`matmul_swiglu.cpp`、`compiled_ops_execute.cpp`，修正之后又编译了 `keep_gemm_dispatch.cpp`、`graph_executor.cpp` 与 `cpu_grad_store_fork.cpp`（都通过）；加上重新捕获之后再用真实命令对 `keep_gemm_dispatch.cpp` 与 `graph_executor.cpp` 做了语法检查（`-fsyntax-only`）。没有链接整个库，也没有在 GPU 上运行。

### RTX 5090 上的测量

```bash
# 长文档 LoRA（与 T117-long 相同的 longdoc-sft 配置：Qwen3-0.6B，sequence_len 32768，recompute 默认），两侧都开 T117。
fork/dev card run --ids T130-long --inputs card-inputs.toml
# 手动：同一配置跑两次，只差 SUROGATE_FORK_KEEP_GEMM。
SUROGATE_FORK_KEEP_ATTENTION=auto surogate sft config.yaml
SUROGATE_FORK_KEEP_ATTENTION=auto SUROGATE_FORK_KEEP_GEMM=1 surogate sft config.yaml
```

确认：30 步的 loss 与梯度范数逐位相同；日志有 `[fork T130] keep GEMM: plan keeps` 一行（在第一个 split-attention 分段被捕获之前打印），没有 `ran inside a CUDA graph capture` 一行、`off in this run` 一行与 `captured by a forward that does not record` 一行（卡上实验用 `b_reject` 自动检查；`captured again by this forward` 一行可以出现，表示评估捕获的 graph 被训练重新捕获了一次）；步时间在噪声之外短于只开 T117（估计 2–4%）；显存峰值多出计划的 MiB 而不 OOM。否定：loss 不逐位相同（回放没有重现前向的 GEMM，或这一配方不该开）；或步时间不变短、变长（复制的代价超过省下的 GEMM）。日志有捕获那一行时开关在这次运行里没有起作用，结论无效而不是否定。

## 采样排序键只按一个列 tile 预留（ledger T148）

ledger T148，开关 `SUROGATE_FORK_SERVE_SORT_TILE=16|32|64`，默认不设（上游）；每个进程读一次，打开时打印一行 `[fork T148] SUROGATE_FORK_SERVE_SORT_TILE=16: sampler sort keys booked for 16 columns; wider calls sort in tiles of 16 columns`。其他值（`0`、`8`、`128`、空串、带空格）在建计划时第一次计算采样工作区就报错退出。

### 做什么、为什么

`sample_batch_launch`（`csrc/src/serve/ops/launcher/sampling.cu`）把每个“过滤的宽行”（温度 > 0，`top_k` > 20，或 `top_k` 不设而 `top_p` < 1）整行排序：`sampling_sort_launch` 把 1024 个 64 位（值，id）键一组排好写进 `sort_keys_a`，再在 `sort_keys_a` 与 `sort_keys_b` 之间归并 log2(V / 1024) 次，`sampling_wide_kernel` 读每行排好的前缀。`make_sampling_workspace_layout`（`ops/common/sampling_workspace.h`）把这两份键各按 I64 [V × 列数] 预留，每列 2 × V × 8 B：V = 248,077（27B、35B）、128 列时 484.5 MiB，V = 151,669（8B）时 296 MiB。普通 decode 轮按批大小 b（最大到批容量）预留，prompt 分块按 `mixed_sample_rows`（不少于批容量）预留；捕获的 graph 不能按这一轮有几个宽行改变大小，所以无论这一轮的行要什么都预留。

每一列的排序只读自己的 logits 与 config、只写自己的键，`sampling_wide_kernel` 的第 b 个 block 只读第 b 列。开关打开后，两份键只按 T 列预留（`sort_columns()`）；一次调用超过 T 列时，按 T 列一个 tile（最后一个可能更短）依次运行上游的 `sampling_sort_launch` 与 `sampling_wide_kernel`，logits、config、位置与输出的指针移到 tile 的第一列，键的缓冲区由下一个 tile 复用（`fork/native/include/surogate_fork/sampler_sort_tile.cuh`）。tile 的个数只取决于批大小，所以每个批大小的 graph 节点集合固定，照常捕获。T127 打开时 tile 读的是它的 `wide_configs`（被接受的行不排序），T42 的 `select()` 照常选宽 kernel。

推测验证（`speculative_round.cu` 的 `speculative_accept_greedy_drafts_launch`）按每个 batch 行绑定不分 tile 的 `make_sampling_workspace_layout(V, draft_count + 1)`，每一列都排序，以它的字节数作行跨度；它的容量（`ops/wrapper/speculative_round.cpp` 的 `speculative_accept_greedy_drafts_workspace_capacity_bytes`）却取自同一个 `sampling_workspace_capacity_bytes`。所以这个函数在调用前开一个 `surogate_fork::sort_tile::UntiledScope`：在它里面 `sort_columns(c) == c`，预留的行跨度对任何草稿数都是上游的。没有它时，开关为 16、草稿数 ≥ 16 的直接调用会少预留（V = 248,077、k = 16 时每行少约 3.8 MiB），排序写出工作区之外（审查用真实的布局代码在主机上复现过）。已登记目标的草稿上限是 15（DFlash）、5（MTP）、8（T78 的查找草稿），即最多 16 列，本来就不会被 tile 缩小；修正针对的是公开的 op。T ≥ 16 仍保留，也仍 pin 住各目标的上限。

### 结果是否相同

逐位相同：同样的 kernel 在同样的输入上算出每一列同样的键，support 与抽出的 token 都相同（主机检查逐列比较每个 tile 抽取时读到的键与整批排序的键）。前提是同一次调用里两列不共用一份 `token_counts`：tile 0 的宽 kernel 给自己的列加计数，tile 1 的排序再读它自己的列；每列的计数是自己 lane 的一列（或 T67 池化的一列，每个带惩罚的请求一列）。上游本来也在宽 kernel 加过计数之后才运行不截断与候选路线，同样依赖这一点。

### 内存

- 工作区的采样器区域（主机上用真实的 `sampling_workspace.h` 与 `core/layout.cpp` 算出，128 列）：V = 248,077 时 518,425,856 B → 73,872,128 B（T = 16，省 424.0 MiB；T = 32 省 363.4 MiB；T = 64 省 242.3 MiB）；V = 151,669 时 316,968,192 B → 45,177,600 B（T = 16，省 259.2 MiB）。T127、T128 的区域与候选路线的部分不变（它们按列数算，不受影响）。
- 整个工作区省多少（估计，不是测量）：采样器在一个 scope 里，与层的 scratch 重叠，工作区是各阶段（`text_prefill`、`ordinary_round`、MTP 各阶段）的最大值，所以只省掉采样器高出最大的另一个阶段的那部分。128 lane 的普通轮层体很小，这一轮约降 0.4 GiB；整体降到 prompt 分块的层峰值为止。27B 分块 2048（层体估计 0.25–0.35 GiB）约 0.06–0.22 GiB，FP8 KV 每 token 32 KiB 约 +2k–7k token；分块 4096 约 0。35B（MoE 层体估计 0.1–0.25 GiB，未核实）约 0.16–0.37 GiB，约 +17k–39k token，到需求上限为止。8B 约 0.05–0.1 GiB，+0.4k–0.7k token，接近噪声。开 MTP 时推测接受的工作区按每个 batch 行另算，可能比这两个阶段都大，那时省不下。
- 存活时间、主机内存：不变。没有运行时分配。

### 时间（估计）

排序与归并的总字节不变，只是分成 ceil(B / T) 次。代价有两部分。

一是启动：每个 tile 一次排序、log2(V / 1024) 次归并（V = 248,077 时 8 次）、一次宽 kernel（V = 128,256 的 Llama-3 是 7 次归并，一个 tile 9 次启动），B = 128、T = 16 时每次采样调用 80 次启动，上游 10 次，多 70 次。这些启动在 graph 里，每个 B > T 的轮都要付，与这一轮有没有宽行无关（分析包里“只在超过 T 个宽行的轮”的说法不对）：没有宽行的 tile，排序与归并的常驻网格读完 config 就返回，上游的注释估计这样的启动是一个 wave；宽 kernel 的 block 立即返回。按每次 2–5 µs 估计每轮多 0.15–0.35 ms：27B 128 lane 一轮约 40–55 ms（已发表的 2,345 tok/s），约 0.4–0.8%。T = 32、64 时多 30、10 次。这些是 128 列的数；ordinary 轮按确切的 b 选 graph（`select_graph_profile`），100 个用户的闭环一轮最多 100 列，T = 16 时最多 7 个 tile，比上游多 6 个，即最多多 60 次（V = 248,077），约 0.12–0.30 ms（卡片实验 `T148-s27b-c{2048,4096}` 用这个数）。每个 b > T 的 graph 多 70 个节点，executable 稍大，仍由每 lane 的图预留计入；启动时的显存检查超出时会拒绝。贪心的轮与只有小 support 宽行的轮（例如 `top_k` 64）只付这一部分。

二是宽 kernel 不再一次跑完所有列（之前的版本漏写了这一部分）。`sampling_wide_kernel` 每列一个 256 线程的 block（`sampling_sorted.cuh`）。上游启动一次，B = 128 个 block 在 170 个 SM 上一个 wave 同时跑；开关打开后按 tile 在同一个 stream 上一个接一个启动，每次只有 T 个 block，所以每个 tile 都要付一次它最慢那一行的延迟，一次调用最多是上游的 ceil(B / T) 倍。宽行的 support 大时这是主要代价：`top_p` < 1 而 `top_k` 不设（Llama 的默认，`serve_sampled_diff.py` 的第 3、4、8 种设置），`sampling_sorted` 对整个 support（即全部 V）做双精度的概率质量累加；T42 一节的估计是 V = 128,256、T42 关时每行约 0.67 ms。按模型分开算（都是估计）：Llama-3 8B（V = 128,256），B = 128、T = 16 时一轮约 8 × 0.67 ≈ 5.4 ms，上游约 0.67 ms，多约 4.7 ms；27B（V = 248,077）行延迟约加倍，多约 9 ms，相对 27B 128 lane 一轮约 40–55 ms 约慢 16–23%，而不是 0.4–0.8%。B = 32、T = 16 时多一次行延迟（约 0.67 ms）。能减小这部分的办法（都是估计）：T = 64（128 列只分 2 个 tile，多一次行延迟）；T42（宽 kernel 改用 FP32，行延迟变短）；T127（被证书接受的行不排序，一个 tile 的宽行全部被接受时那个 tile 的宽 kernel 立即返回，没有全部接受时仍要付）。

都没有在卡上量过，所以默认关闭。在 `T148-sampled-llama-nucleus-u{32,64}`（`top_p` 0.95、`top_k` 不设、温度 1.0、开着 CUDA graph）量过之前，不要在只设 `top_p` 的负载上打开这个开关。

### 与已有开关的组合

T127：`prepare` 在 tile 之前、`commit` 在所有 tile 之后，位置不变（也能减小上面第二部分的代价，见“时间”）；T127 在“内存的四个方面”里写的“释放排序工作区”没有做，T148 用另一种办法做到了（不按槽位重映射行，而是按列分 tile，没被接受的行仍整行排序）。T128 与候选路线、贪心路线不经过排序，不受影响。T42：tile 里的宽 kernel 同样经过 `select()`。T67（采样表列池）与 T136（graph LRU）：前者只改计数的列，后者只改 executable 的个数，与 T148 相加；T136 打开时每个条目的 executable 也多 70 个节点。推测验证（T78、MTP、DFlash）不走这条路线，它的容量在 `UntiledScope` 里计算，布局与行跨度不变。

### 本机检查

2026-12-24，4 vCPU 虚拟机（与其他会话共用），无 GPU，GCC 13.3、nvcc 13.5。

- `fork/patches/tests/native/test_sampler_sort_tile.py`：`sampler_sort_tile_layout_check.cpp` 用真实的 `sampling_workspace.h`、`core/layout.cpp`、`tensor.cpp`、`dtype.cpp`，对 12 个词表大小、33 个列数、3 个 tile 建 1188 个布局：排序键是 V × min(列数, T) × 8 B，其余区域与上游相同，每个区域 256 B 对齐，总字节（推测验证复制的行跨度）是 256 的倍数并等于独立公式的值；不超过 16 列的布局与上游逐字节相同；开关只接受 16、32、64。`sampler_sort_tile_device_check.cpp` 把上游的 `sampling_stage_rows`、`sampling_for_each_unit`、`sampling_sort_tiles_kernel`、`sampling_merge_keys_kernel`、`sampling_sort_launch`、`sampling_wide_kernel` 与 fork 的 tile 循环从源码截出，把每个 `<<<...>>>` 改写成主机上的启动（一个 block 是一个主机线程上的 256 个纤程，`probe_fibers.h`；常驻网格 3 个 CTA，网格跨步的循环照常走），与上游的两个启动（整批排序进 B 列的键，再 B 个 block 的宽 kernel）比较；参照本身先与主机上的 oracle 比较（每个宽列按排序 tile 的写法求键，再用 `std::sort` 排序），每个宽列都必须抽出 token，比较不会落在没写过的输出上：4,099 到 248,077 个 token、17 到 128 列、T = 16/32/64，Gemma 与 Llama 的默认、`min_p` 加 `top_k` 300、惩罚、并列、非有限值、贪心、`top_k` 20、不截断的列，以及一个全是贪心列的 tile。token 与 `token_counts` 逐位相同；每个 tile 抽取时读到的键与整批排序的键逐列相同（每个宽列都比较）；启动序列是按列的顺序 ceil(B / T) 组（排序、归并、宽 kernel）；键的缓冲区在 T 列之后放了哨兵字，没有一个被改写。开关为 16 时经过 `launch()` 的路径同样逐位相同，16 列以内与 1024 个 token 以内留给上游。tile 循环的六个变体（位置、输出、排序的 config、排序读的 logits 不随 tile 移动，排序宽度取剩下的整批，最后一个 tile 被丢掉）各自让检查失败。`sampler_sort_tile_speculative_check.cpp` 把 `sampling_workspace_exact_bytes`（`sampling.cu`）、`sampling_workspace_capacity_bytes`（`wrapper/sampling.cpp`）与 `speculative_accept_greedy_drafts_workspace_capacity_bytes`（`wrapper/speculative_round.cpp`）从源码截出，开关不设、16、32、64 各跑一次：8 个词表（1,500 到 262,144）、草稿数 0–63，推测的行跨度等于上游的（不分 tile 的布局加 T127、T128 的区域），不小于启动器绑定的布局，batch 8 时是 8 倍；`sample()` 的容量仍按 tile 计算，在推测的调用之前与之后相同。去掉 wrapper 里的 `UntiledScope` 后，开关为 16 时检查在 V = 1,500、k = 16 失败（测试里的变体）。pin：`sampling.cu` 的 hook 包住的正是上游的两个启动、在 `prepare` 之后 `commit` 之前；`speculative_round.cpp` 的 scope 在容量计算之前；各目标的草稿上限加 1 不超过 16。
- 用真实编译参数编译 `ops/wrapper/speculative_round.cpp`（g++）：通过。用真实编译参数为 sm_120a 编译 `ops/launcher/sampling.cu`：通过；`cuobjdump` 比较开关的改动前后，各 kernel 的资源占用与 SASS 不变（tile 循环只在主机代码里）。`fork/native/tests/test-fork-sampler-bounded.cu`（卡上的测试，见下）编译通过，没有链接、没有运行。

### RTX 5090 上的测量（未验证）

```bash
make serve-test-build
# 正确性：ops::sample() 分两个 tile（32 列，T = 16）与整批排序、与 T127 的直接路线比较，262,144 与 151,936 个 token。
cd csrc/build-serve && ctest -R '^sinfer_sampler_sort_tile_test$' --output-on-failure && cd -
# 显存：27B nvfp4-all，128 lane，prompt 分块 2048 与 4096，开关不设与 16 各一次。两侧都用 T136-k32-s27b 的设置。
SUROGATE_SERVE_CONVERSATION_CHECKPOINTS=1 [SUROGATE_FORK_SERVE_SORT_TILE=16] surogate serve <artifact> --max-num-seqs 128 \
  --max-model-len 2304 --kv-capacity auto --kv-cache-dtype fp8 --max-num-batched-tokens <2048|4096> \
  2>&1 | grep -E 'KV capacity|fork T148'
# 速度与输出：100 个用户的 decode 负载（贪心，空启动的代价）与带温度的采样（宽行走排序）。
python3 -m surogate.serve.tools.bench.serve_http_bench --url http://127.0.0.1:8080 --model <name> --concurrency 100 \
  --prompt-tokens 512 --output-tokens 512 --warmup 15 --seconds 120
python3 -I fork/patches/bench/serve_greedy_diff.py run --url http://127.0.0.1:8080 --model <name> --out <0|16>.jsonl
SUROGATE_FORK_SERVE_SORT_TILE=<不设|16> surogate serve <Llama-3-8B> --served-model-name bench --no-prefix-reuse --max-num-seqs 32
python fork/patches/bench/serve_sampling_http.py --url http://127.0.0.1:8080 --model bench --concurrency 32 \
  --temperature 1.0 --top-p 0.95 --top-k 64 --max-tokens 256 --seconds 60
# 大 support 的宽行（上面“时间”的第二部分）：top_p 0.95、top_k 不设，32 与 64 个 lane 各一次，开着 CUDA graph。
SUROGATE_FORK_SERVE_SORT_TILE=<不设|16> surogate serve <Llama-3-8B> --served-model-name bench --no-prefix-reuse \
  --max-num-seqs <32|64> --max-model-len 2048
python fork/patches/bench/serve_sampling_http.py --url http://127.0.0.1:8080 --model bench --concurrency <32|64> \
  --temperature 1.0 --top-p 0.95 --top-k 0 --max-tokens 256 --seconds 60
python3 -I fork/patches/bench/serve_sampled_diff.py run --url http://127.0.0.1:8080 --model bench --out <0|16>.jsonl
# 上面的 diff 一次一个请求，每次采样只有 1 列，不经过 tile。tile 的端到端输出：BF16 模型加 --batch-invariant，并发 32。
SUROGATE_FORK_SERVE_SORT_TILE=<不设|16> surogate serve <Qwen3-8B BF16> --served-model-name bench --no-prefix-reuse \
  --max-num-seqs 32 --batch-invariant --no-thinking
python3 -I fork/patches/bench/serve_sampled_diff.py run --url http://127.0.0.1:8080 --model bench --out bi-<0|16>.jsonl \
  --concurrency 32
python3 -I fork/patches/bench/serve_sampled_diff.py diff bi-0.jsonl bi-16.jsonl
```

确认：ctest 通过，两种 diff 都为 0；分块 2048 时 `resolved=` 增加（`--kv-capacity auto` 下省下的预留变成 KV，`runtime=` 基本不动；估计 0.06–0.22 GiB，FP8 KV 约 +2k–7k token），分块 4096 时变化接近 0（预期，那里只检查不变差）；100 个用户的生成 tok/s 下降不超过 1%，`top_k` 64 的采样 tok/s 在 2% 以内；`top_k` 不设的采样按上面的估计预计 32 lane 慢几个百分点、64 lane 更多，下降超过 1% 就说明这类负载不该开。卡片实验 `T148-s27b-c2048`、`T148-s27b-c4096`、`T148-sampled-llama-u32`、`T148-sampled-llama-nucleus-u32`、`T148-sampled-llama-nucleus-u64`、`T148-sampled-q8b-bi`。Llama 的 sampled diff 在 B = 1 下跑，不能否定 tile；tile 的正确性由 ctest 与 `--batch-invariant` 并发 32 的 diff（一轮 17–32 列，估计，没有按轮列数的日志）检查。否定：分块 2048 时 `resolved=` 不增加（工作区的最大值不是采样器定的，这个模型上开关没有用）、分块 4096 时 `resolved=` 变少（缺陷）、贪心负载 tok/s 下降超过 1%（空启动比估计贵，改用 T = 32 或 64，或不用）、`top_k` 不设的采样 tok/s 下降超过 1%（宽 kernel 的串行代价，这类负载不开，或先试 T = 64、T42、T127）、任何 diff 或 ctest 不同（缺陷）。35B 没有卡片输入；有这个模型时用同样的命令，那里预计省得最多。

## 不开重计算时 MoE 层在反向重建 X 与 A（ledger T132）

ledger T132，开关 `SUROGATE_FORK_MOE_LEAN_SAVES=1`，默认不设（空或 `0` 同样是关，上游的路径；每个进程读一次）。别的取值在 `GraphExecutor::init` 里抛出 `std::invalid_argument`，消息里写出变量名，发生在第一次前向之前：推导反向图时（被 GraphExecutor 包进它的 `autodiff failed` 异常），模块自带反向图时在选用它的地方（`fork_moe_lean_module_backward`，不包装；开关为 1 时打印一行 off for this run）。来源：性能分析的工作包 P03（想法 N5i-1）。

### 做什么，为什么

`recompute: false` 时，每个路由专家层的保存列表里有 X（`permuted_input`，`moe_permute` 按专家排好的输入，[B·T·K, C]）和 A（`expert_act`，SwiGLU 的输出，[B·T·K, M]），因为 gate/up 与 down 两个分组 GEMM 的反向规则读 `saved_ref(inp)`（`moe_grouped_gemm_gate_up.cpp`、`moe_grouped_gemm_down.cpp`）。`save_moe_layer_tensors` 还会在每层结束时把这一层所有 MoE 名字的张量 D2D 复制进保存缓存，不看保存列表。反向里只有专家 LoRA（全量微调时还有专家权重梯度）读 X 和 A；冻结专家的输入梯度不读。LFM2-8B-A1B（C=2048，M=1792，top-4）在 B·T=4096 时，X 是 67.1 MB，A 是 58.7 MB，22 个 MoE 层一共 2.77 GB。

这两个张量从反向本来就保存的东西就能重建：X 是路由器 matmul 的输入 x（路由器的反向本来就保存它）按这一层的 gather 下标取行（`dispatch_moe_permute` 把下标存进保存缓存，`moe_permute_backward` 也读它）；A = swiglu(H)（H 本来就为 SwiGLU 的反向保存）。

开关打开、并且不开重计算时，GraphExecutor 在推导出反向图之后改写一次（`fork/native/include/surogate_fork/moe_lean_saves.h` 的 `find_chains` 与 `rewrite_backward`，调用在 `fork/native/src/moe_lean_saves_dispatch.cpp`）：前向恰好是 permute → gate_up → swiglu → down、并且 X、H、A 各自只被下一个 op 读、SwiGLU 没有 `limit` 的层，在 down 的反向之前插入一个 `fork_moe_remat(saved.x, saved.scatter, saved.H) -> (X′, A′)`，down 的反向改读 A′，gate/up 的反向改读 X′；然后按改写后的图重算保存列表，于是 X 和 A 离开保存列表（另有别的反向 op 读它们时，这一层不改）。`save_moe_layer_tensors` 对被改写过、不在保存列表里、又只在本层被读的 X 或 A（`remat_candidates`，用 T30 的 `layer_local_owners` 判断有没有被本层以外读到，包括经过 view；“被改写过”按名字记在进程内，所以模块自带反向图、没有改写的运行照旧复制）不再复制。

`fork_moe_remat` 是一个新的 op 类型（`CompiledOpType::ForkMoERemat`，放在 `Unknown` 之后，上游的枚举值都不变），在 fork 文件里注册反向 dispatch 和栈上界，并像周围的 MoE op 一样标成不能捕获（即时执行）。`GraphCompiler::compile` 里有它的输出形状规则（一个 hunk，`remat_output_shape`）：X′ 是 [行数, C]、x 的 dtype，A′ 是 [行数, H 的列数 / 2]、H 的 dtype，行数取保存的 H 的行数（没有时取 scatter 下标的个数），也就是保存的 X 与 A 原来带的形状。没有这条规则时，这两个 Mapped 输出会落到 {B,T,C} 默认形状，`check_shape_fallbacks` 对反向图的输出一律拒绝（除非设 `SUROGATE_ALLOW_SHAPE_FALLBACK=1`），开关打开后编译反向图就会抛出；有了形状，读它们的 down 与 gate/up 反向也看到和上游相同的输入形状。有形状的输出由编译图按 Mapped 输出计入反向栈，栈上界只补没有形状的输出。之所以要新类型：前向 op 不能直接放进反向图，`swiglu` 没有反向 dispatch（`op_registrations.cpp`）。

不起作用（日志写出原因）：开着重计算（回放本来就重算 X 和 A，T30 在那里跳过复制）、专家并行（gate/up 的输入来自 `ep_dispatch`）、glm5_next（它的路由 FFN tile group 会把反向 GEMM 的输入切成行块）、模块自带反向图。

### 结果是否相同

按读代码的结论逐位相同（待 RTX 5090 实测）：X′ 用前向自己的 `moe_permute_tokens`、同一组 gather 下标、同样的参数，是逐元素复制；A′ 用 `dispatch_swiglu` 二维路径同样的调用 `swiglu_forward(out, H, nullptr, 1, rows, M)`，没有 amax 指针时 kernel 是逐元素的，没有原子操作，启动形状不影响结果。反向读到的字节与上游读保存副本时相同。注意不能重新跑整个 `moe_permute`：它用 atomicAdd 安排专家内的顺序，重跑可能得到另一种顺序，和保存的 H 对不上（测试里的 oracle 展示了这一点）。

### 显存与时间（估计，未在 RTX 5090 上测量）

显存：LFM2-8B-A1B LoRA，B=2、sequence_len 2048（B·T=4096），每个 micro-step 少保存 2.77 GB（22 层 × 125.8 MB）。反向时多出当层的 X′ 与 A′（125.8 MB，在栈上，层结束时释放；它们的输出引用带形状，按 Mapped 输出计入反向栈的峰值）。路由器的反向本来就保存 x，所以没有新增的保存（若某个模型的路由器反向不保存 x，x 会加入保存列表，每层 B·T × C × 2 字节）。

时间：前向少了 X 和 A 的 D2D 复制（每个 micro-step 读写共 5.54 GB），反向多了 gather（读 x 16.8 MB 与下标，写 X 67.1 MB）和 SwiGLU（读 H 117.4 MB，写 A 58.7 MB），共 5.72 GB；按 1.5–1.7 TB/s 两者都是 3.3–3.8 ms，所以本来就能 `recompute: false` 的运行速度基本不变、显存少 2.77 GB。收益在放不下的情况。分析估计这个配置下完整保存集约 29.8–32.2 GB，T93 的界约 32.05 GB（卡的总显存约 34.2 GB，减去 max(2 GiB, 6%) ≈ 2.15 GB），所以今天的 `recompute: auto` 只在这个范围的最上端（约 0.15 GB）才会选 true、多跑整个回放（分析估计每个 micro-step 80–110 ms）；范围的大部分里它已经选 false，T132 只省显存。只有探测在开关关闭时量到的余量不够、开关打开后够了，才有时间上的收益：每个 micro-step 约少 75–105 ms（255–385 ms 变成约 175–290 ms）。这些都是估计，是哪一种情况要看探测量到的空闲显存（待 RTX 5090 实测）。T93 不需要改：它的探测 trainer 在同一个进程里，开关同样生效，量到的就是精简后的显存。

### 没有做的部分

- 想法 N5i-2（开着重计算时保留 H、在回放中绑定）没有做。
- 只保留 H、连 Y 也不存（路线图 #20 的 d_w = <dA′, A> 写进 SwiGLU 反向）会改变路由梯度的求和顺序（容差类），没有做；这里 Y（`expert_down`）照旧保存。
- 让 gate/up 直接把 H 写进按层的槽、省掉 H 的 D2D 复制，没有做。

### 本机检查

- `fork/patches/tests/native/test_moe_lean_saves.py`（`fork/dev test patches -k moe_lean_saves`，不需要 GPU）：用主机编译器编译 `moe_lean_saves.h`，在 DSL 当场生成的 LFM2-MoE 前向 IR（6 层，前 2 层稠密）和按上游反向规则的输入顺序搭出的反向图上运行：4 个 MoE 层都被改写，保存列表恰好少了每层的 `permuted_input` 与 `expert_act`、没有新增；remat op 在 down 反向的正前方，down 与 gate/up 反向读 X′、A′；SwiGLU 有 `limit`、X 被别的 op 读、专家并行、别的反向 op 读保存的 X、down 用另一个 scatter 张量、X 或 A 是图的输出、gate/up 反向在别的输入位置读保存的 X（输入 1 不被改写）、gate/up 反向排在 down 反向之前时那一层不改；按编译图布局的复制跳过候选恰好是每层的 X 与 A（不是 H、Y、路由张量和被下一层读的 `moe_out`）；开关取值、运行条件与字节数；`remat_output_shape` 在 LFM2-8B-A1B 的形状上给出 [16384, 2048] 与 [16384, 1792]，输入不够时给出空形状。torch 的 oracle 按 kernel 的公式逐位比较重建与前向（BF16 位相同，LoRA 梯度的 float64 结果相同），并显示重跑排列会得到不同的 X。其余是对上游代码的 pin（反向规则的输入顺序、前向调用的参数、kernel 中没有原子操作、hunk 的位置、编译器的形状规则在 Mapped 链里默认分支之前、dispatch 按改写写出的名字顺序存 X′ 与 A′、模块自带反向图的分支读开关）。卡上实验的几项：float64 的决定模型在文档的范围（完整保存集 29.8–32.2 GB、卡 34.2 GB、默认余量）里，A 只在约 6% 的位置选 true、B 处处选 false，固定余量 F + 1400 MiB 时两边都翻转；`auto_true` 读数按真实顺序（`take_auto` 再 `plan_recompute`）数决定那一行、不数配置的 read as 那一行；T132-auto 没有时间规则，T132-replay 两侧写死 true 与 false。没有这些改动时测试失败；把改写的各项防御检查（down 的 scatter、图输出、输入位置、反向顺序）、形状规则或两个 `store_tensor` 的顺序逐一改坏，各有一项失败。
- `fork/patches/tests/native/test_moe_lean_saves_gpu.py`（需要 GPU 和构建好的扩展，单独运行）：照上游 `tests/test_graph_shape_fallbacks.py` 的做法，为 LFM2-MoE（4 层，1 层稠密）与 Qwen3-MoE（4 层）的切片在开关打开、`recompute: false` 下建 trainer，确认 `[fork T132]` 一行写出每个路由专家层都被改写，两张图里没有被拒绝的默认形状。本机没有 GPU，只确认了它能被收集（跳过）。
- 用 `compile_commands.json` 的真实命令编译了 `moe_lean_saves_dispatch.cpp`（借用另一个 fork 源文件的命令）、`compiled_ops_save.cpp`、`graph_executor.cpp`、`graph_compiler.cpp`，都通过，没有警告。没有链接整个库，也没有在 GPU 上运行。

### RTX 5090 上的检查

```bash
fork/dev card run --ids T132-compile,T132-lfm2,T132-replay,T132-auto --inputs card-inputs.toml
# 手动：examples/sft/lfm2/lfm25-lora-bf16.yaml 改 model: LiquidAI/LFM2-8B-A1B、sequence_len: 2048、
# per_device_train_batch_size: 2、gradient_accumulation_steps: 4、recompute: false、max_steps: 20，同一构建跑两次：
surogate sft config.yaml
SUROGATE_FORK_MOE_LEAN_SAVES=1 surogate sft config.yaml
```

确认：先跑 T132-compile（`test_moe_lean_saves_gpu.py` 两项通过、没有跳过）；第二次的日志有 `[fork T132] MoE lean saves: on, 22 of 22 routed-expert layers ...` 一行；20 步的 loss 与梯度范数逐位相同；显存峰值少 2 GB 以上（估计 2.77 GB）；步时间在 ±2% 内。时间收益用 T132-replay 量：A 写死 `recompute: true`、B 写死 `recompute: false` 并打开开关，这正是 auto 翻转时两边跑的东西，不靠探测的结果；每步应短 200 ms 以上（GA=4，估计每个 micro-step 少 75–105 ms）。T132-auto 两侧都用 `recompute: auto`，只检查 B 的 `[recompute: auto]` 一行选 false，并用 `auto_true` 记下 A 的决定，不判断时间，也不会记为“确认”：按上面的估计，通常 A 也选 false，这时收益只有显存，不是否定。要在卡上看到翻转本身，把 A 那一行的 min free 记为 F（MiB），两侧都设 `SUROGATE_FORK_RECOMPUTE_AUTO_MARGIN_MIB` 为 F 加约 1400（省下的 2.77 GB 的一半）再跑一次 T132-auto，A 应选 true、B 应选 false（手动，两步）。

否定：T132-compile 列出没有形状规则的输出（开关打开时编译会抛出）；loss 或梯度范数不逐位相同（重建没有写出前向的字节：gather 下标被覆盖、或这个配方的 SwiGLU 不走二维路径）；显存峰值不降（保存列表之外还有别处保留 X 和 A，例如 SaveForBwd 的区域没有跟着缩小）；步时间变长超过 2%（重建比省下的复制贵）；T132-replay 的步时间不变短（否定回放时间的估计）；auto 仍选 true（省下的 2.77 GB 不够，记录探测写出的空闲显存；开关关闭时 auto 已经选 false 不算否定，只是收益只有显存）；日志写 `0 of 22`（真实的反向图与测试里的模型不同，需要重新看反向规则）。

## Qwen3.5 GDN 训练保留前向的 o、H 与 VNew（ledger T133）

ledger T133，开关 `SUROGATE_FORK_GDN_KEEP=1`（也认 `on`），默认不设（空、`0`、`off` 同样是关，走 T102 原来的路径；每个进程读一次；别的取值在建执行器时（`GraphExecutor::init_compiled_execution`）抛出 `std::invalid_argument`，消息里写出变量名）。余量 `SUROGATE_FORK_GDN_KEEP_MARGIN_MIB`，默认 max(2 GiB, 卡的 6%)（T93、T117 的规则），不是十进制的 MiB 整数时同样在建执行器时抛出。只在 T102 的 varlen 计划运行时起作用（`SUROGATE_GDN_VARLEN=1`、有文档边界、没有 sequence chunk、没有初始状态与最终状态梯度、不是 MoE rollout parity、不是 decode），并且要有 LoRA（全量微调的优化器状态在第一次前向之后才分配，会落进槽占掉的显存；没有 LoRA 时日志写一行 `[fork T133] keep GDN: off in this run: no LoRA`）。来源：性能分析的工作包 P18（想法 N3i-2，按审查的更正：除了 H 还要保留 VNew）。

### 做什么，为什么

T102 打开、重计算开启时，`chunk_gated_delta_rule` 的前向 6 个 kernel（cumsum、kkt、solve_tril、wy、fwd_h、fwd_o）在前向跑一次，在回放里再跑一次（这个 op 不在 T31 可以跳过的列表里；模块保存的每层 `out` 是 out_proj 之后的混合器输出，不是核心的 o）；反向 op 又先重算 cumsum、kkt、solve_tril、wy_fwd 与串行的 fwd_h（`gdn_varlen.h` 的 `plan_backward`）。所以前向的中间结果每个 micro-step 算三次，沿全部 chunk 的串行递推跑三次（再加反向自己的 dh 递推）。

开关打开时（代码在 `fork/native/include/surogate_fork/gdn_keep.h` 与 `fork/native/src/gdn_keep_dispatch.cpp`）：

- 训练前向（`ExecutionMode::Forward`、保存开着、LoRA 运行状态接着，也就是后面跟着反向的前向；与 T117 的判断相同）：T102 的执行器把计划里的 H 与 VNew 直接绑到这一层的槽上（零复制；栈上的临时缓冲照样分配、只是不用，所以 T20 预热量到的栈与 T102 按剩余栈的判断都和不开开关时一样），计划跑完再把 o（只在重计算开启时）与最终状态 Ht 复制进槽。
- 回放：`dispatch_gated_delta_rule_common` 在 L2 norm 之前调用 `fork_gdn_keep_restore`，槽里有这一层这次前向的记录时把 o 与 Ht 复制回 op 的输出并返回，一个 GDN kernel 也不启动（L2 norm 的临时缓冲也不分配）。
- 反向：反向 op 在 T102 的调用之前告诉执行器这是哪一层（`fork_gdn_keep_backward_layer`），T102 的反向计划用 `plan_backward(kept_h)`：前缀里去掉 `gdr_vl_fwd_h`，H 与 VNew 绑到槽上；chunk 并行、便宜的 cumsum、kkt、solve_tril、wy_fwd 照旧重算（反向要读 GCum、Ai 与 W）。

结果：每个 micro-step 少一次完整的 GDN 前向（回放）与反向里的一次串行 fwd_h；串行递推从 4 次变成 2 次（前向的 h、反向的 dh）。重计算关闭时没有回放，只剩反向的那一半，o 不保留。

槽：每个 GDN 层一块 `[o | Ht | H | VNew]`（每段 256 字节对齐），在第一次不在捕获中的训练前向（`train_step_graphed` 的即时预热，或 split-attention 前向里即时运行的 GDN op）`cudaMalloc`，前提是分配之后空闲显存仍不少于余量；放不下的层照旧重算（日志写 `not kept`，之后不再尝试）。H 按 max(N, `bound_documents()`) 个文档的 chunk 容量分配（T102 的公式 `min(tokens, ceil(tokens/64) + N − 1)`，默认上限 64 个文档，跟着 `SUROGATE_OUTER_CAPTURE_MAX_DOCS`），所以文档数不超过 graph 上限时槽的大小不随 micro-step 变化。文档更多时（split-attention 的即时前向传的是每个 micro-step 准确的文档数，GSM8K 一类的 32k 行有 100 多个文档），文档数向上取到 2 的幂再分配，这正是不设 `SUROGATE_OUTER_CAPTURE_MAX_DOCS` 时整步 graph 自己把上限调到的值（`py_train.cpp` 的 `round_up_pow2_int`），所以即时预热分配的槽放得下随后按这个上限补齐的捕获（以前取到 64 的倍数，130–192 或 260–448 个文档时捕获要的槽更大、捕获里又不能分配，每层都被标记）：先 `cudaFree` 旧块（它会等正在读它的反向做完；没有捕获用过它），再分配新块，所以文档数上升时每层只在文档数越过 2 的幂时重新分配一次（32k、H 16、K = V 128 时每个文档 0.5 MiB 的 H），显存里不会同时留着新旧两块；这时日志写 `slot grown`，`kept` 一行每层只在第一次分配时出现。捕获用过的块不搬家，这时按 T117 的规则这一层不再保留。文档数事先知道时把 `SUROGATE_OUTER_CAPTURE_MAX_DOCS` 设到它，槽从第一步起就是最终的大小。槽的记账就是 T117 的 `Book`，另加每次记录的几何（B、T、H、K、V、N）：评估只让记录失效；捕获走到记录点却没有槽、或之后可能跟反向却不记录的前向（DPO 参考前向）在捕获里出现时，这一层在这次运行里不再保留（日志一行 `ran inside a CUDA graph capture`）；每次训练前向都写它放得下的那块，所以捕获的恢复与反向读到的总是最新的前向。

### 结果是否相同

逐位相同（在回放重现前向输入的配方上，T117 依赖的同一个重计算约定）。理由：保留的 H 与 VNew 是训练前向的 `gdr_vl_fwd_h` 写的；反向去掉的那次启动是同一个 kernel、同样的网格与参数，只差最终状态的指针与 `ht_row`，二者只控制 Ht 的写入（`gdn_varlen_kernels.py` 里用 `K_ht` 屏蔽，不是分支），输入来自同样的张量、经同样的确定性 kernel（L2 norm、cumsum、kkt、solve_tril、wy_fwd，没有原子操作）。回放恢复的 o 就是回放的 `fwd_o` 会写出的字节。回放不逐位重现前向输入时，反向读到的是前向真正用过的 o、H 与 VNew（这时结果与不开开关不同，卡上的条目会看出来）。

### 显存与收益（估计，未在 RTX 5090 上测量）

| 配置 | 每层的槽 | 18 个 GDN 层 |
|---|---|---|
| Qwen3.5-0.8B，一行 32k（B = 1），重计算开 | o 128 + Ht 1 + H 287.5（575 个 chunk 槽）+ VNew 128 = 544.5 MiB | 9.57 GiB |
| 同上，重计算关 | 416.5 MiB | 7.32 GiB |
| 0.8B 例子（2 × 4096 token），重计算开 | 32 + 2 + 95.5（191 个 chunk 槽）+ 32 = 161.5 MiB | 2.84 GiB |

（按代码计算，`test_gdn_keep.py` 检查。）代价还有每层每个 micro-step 两次 128 MiB 的设备内复制（记录 o、恢复 o），18 层约 9 GB 读写，在 1.5–1.6 TB/s 下约 6 ms/行。

时间（性能分析用 L-N3 的 q35 模型、审查更正后的数字，都是估计）：一次 GDN 前向约 0.028–0.057 s 的 FLOP（1.70e12，按 60–30 TF/s）、加上约 0.025–0.044 s 的字节，长文档时再加上串行递推。`gdr_vl_fwd_h` 的网格是 (ceil(V/BV), N × H)，每个块只沿自己那个文档的 chunk 串行，所以串行项按最长的文档算，分两种情况：

- 一行只有一个（或几个）长文档：串行递推 18 × 384 × 2–4 µs = 0.014–0.028 s。跳过回放省一次完整的前向，跳过反向的 fwd_h 约省半次前向的 FLOP 与字节加一次串行递推。合计约 −0.10 到 −0.20 s 每个 32k 行，是 Qwen3.5-0.8B 在配置 B（1.72–2.36 s/行）的 6–9%；重计算关闭时约 −0.035 到 −0.075 s。串行步时间 2–4 µs 是最不确定的输入。
- 打包的短文档（卡上 T133-0.8b-32k 测的情况，GSM8K 的 32k 行约 100 多个文档，每条链约 5 个 chunk、约 6400 个块）：串行项几乎没有，只剩 FLOP 与字节。回放一次 0.053–0.101 s，反向的 fwd_h 约 37% 的 FLOP（0.010–0.021 s）加每层约 0.83 GB 的 H/VNew/k/u/w 读写（约 0.010 s），减去 o 的复制 0.006 s：约 −0.07 到 −0.13 s 每个 32k 行（3–7%），GA = 4 时每步 −0.27 到 −0.50 s；重计算关闭时约 −0.02 到 −0.03 s。

0.8B 例子（打包，每个 micro-step 8192 token）：GDN 的工作按 token 线性，约为打包 32k 一行的四分之一。待 RTX 5090 实测。

### 与已有开关的组合

- T102：前提。T103（整步 CUDA graph）：预热是即时的，槽在那里分配，整步捕获记录进已有的块（不设 `SUROGATE_OUTER_CAPTURE_MAX_DOCS` 而文档数超过 64 时，捕获按 2 的幂的上限补齐，预热的槽也按 2 的幂分配，所以放得下）；`SUROGATE_DSL_GRAPH_SKIP_WARMUP=1` 时第一次训练前向就是捕获，所有层都被标记，T133 不起作用（日志一行）。
- T117（注意力的槽）与 T130（投影输出的槽）：三者都按自己的余量用空闲显存。T130 在第一次前向之前定计划、先分配，计划的预算先扣掉 T117 与 T133 的槽（T133 每层按 `gdn_keep::slot_bytes`、这次前向的文档数，层号取 `op_layer_idx`；以前只扣 T117 的，T130 与 T133 一起时 T130 把空闲显存压到余量，T133 一层也保留不了；这一预留未在 RTX 5090 上验证，要在卡上看计划那行的 `for T133` 不是 0、GDN 层不再 `not kept`）；T117 与 T133 在前向中按层的顺序分配，先到先得，文档数超过上限、T133 的槽长大时后面的层仍可能 `not kept`。三者一起时把余量调大或缩短行。
- T100：开关、T102 与 LoRA 都开着时 micro-batch 规划保持配置的切分（探测会量到槽压下来的余量；`micro_batch_auto.blockers`）。
- 原生 co-located GRPO 的两条执行路径（serve 与 training）：与 T117、T130 一样在构建 trainer 之前删掉这个变量并打印一行 `[fork T133] ... is turned off`（`surogate/_fork/keep_attention.py`）。serve 路径上槽会占住睡着的 SharedServer 释放的 KV；training 路径上每个训练阶段的 `begin_training` 先清空解码页池，槽会占住下一个 rollout 阶段要重新分配的页。
- T31：从不跳过 GDN op；打开 T133 时回放里这个 op 只做复制。
- T93（`recompute: auto`）：T133 在 recompute=false 时也开着（不保留 o），探测的第一次训练前向会把空闲显存压到 T133 的余量（与 T93 的默认余量相同），探测量到的就只是这个余量；开关每个进程只读一次，探测里关不掉，所以开关、T102 与 LoRA 都开着时 auto 不探测、直接选 true（`surogate/_fork/recompute_auto.py` 的 `blockers`，`test_kept_gdn_slots_with_lora_are_not_probed`）。要 recompute=false 时直接写 `recompute: false`。
- T35（FP8 的 W^T 缓存，`fp8-hybrid` + LoRA）：W^T 图像在上游第一次反向时才分配。T133 的槽在第一次训练前向里把空闲显存压到余量，所以与 T117 一样，开关、T102 与 LoRA 都开着、前向要保存时，GraphExecutor 在前向之前先建好决定要建的 W^T 图像（`gdn_keep::may_keep`，`graph_executor.cpp` 里 T117 的那两行），槽只用剩下的显存。

### 没有做的部分

- 再保留 W 与 U、跳过整个反向前缀：多 4.5 GiB，省下的是 chunk 并行、便宜的 kernel，没有做。
- 回放里 GDN op 之前的 op（q、k、v、g、β 的投影与卷积）照旧重算：它们是反向 op 的输入。

### 本机检查

- `fork/patches/tests/native/test_gdn_varlen.py`：Triton 解释器里在每个已有的布局上，先跑前向、再跑重算的反向，然后把除了 op 输入与 `cu_seqlens` 之外的缓冲全部重新填成 NaN/−7、只放回前向的 H 与 VNew，跑 `plan_backward(kept_h)`：dq、dk、dv、dg、dβ 与重算的反向逐位相同（启动数 8 / 12 / 11）；Qwen3.5-0.8B 形状下 kept 计划恰好是反向计划去掉 `gdr_vl_fwd_h` 那一步，被去掉的那次与前向的 fwd_h 只差第 7、10 个参数（Ht 指针、`ht_row`），去掉之后只有 `gdr_vl_bwd_dqkwg` 读 H 与 VNew。有 GPU 时 `test_gpu_bits_qwen35_shapes` 在张量核心上做同样的比较。
- `fork/patches/tests/native/test_gdn_keep.py`：主机编译器编译 `gdn_keep.h`（探针 `fork/native/tests/host/gdn_keep_probe.cpp`）：开关与余量的取值与拒绝；上表的槽字节（与按公式的计算比较）、各段对齐且不重叠、chunk 容量覆盖 T102 的 NT_cap；路由表与 Python 的 oracle 相同；按执行器真实顺序驱动 `Keeper`（前向记录、回放恢复、反向读取，评估、不记录的前向、CUDA graph 捕获与重放；捕获的模型是“决定在捕获时定下、重放时不运行主机代码”）：即时的步每层都恢复并走 kept 反向，预热之后的整步捕获每层都保留，没有预热的捕获标记所有层；路由给了 Record 而 T102 随后不跑计划（栈不够，走上游的循环）时，这一层不恢复、不走 kept 反向（去掉 `forward_begin` 里的 `invalidate` 这一项就失败）；18 层、一行 32k、文档数 90、100、…、200 再降回 33、20 GiB 预算时每层一直保留，显存里始终只有每层一块（共 18 × 当时最大的槽），每层只分配三次、释放两次；150 个随机顺序（含 T102 不跑计划的步）里从不读到不是最近一次训练前向写的块；hook 的位置与声明的固定。`test_micro_batch_auto.py` 与 `test_keep_attention_colocate.py` 覆盖 Python 一侧。
- 用 `compile_commands.json` 的真实命令编译了 `gdn_keep_dispatch.cpp`、`gdn_varlen.cpp`、`gated_delta_rule.cpp` 与 `graph_executor.cpp`（都通过）。没有链接整个库，也没有在 GPU 上运行。

### RTX 5090 上的检查

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider fork/patches/tests/native/test_gdn_varlen.py fork/patches/tests/native/test_gdn_keep.py
fork/dev card run --ids T133-0.8b,T133-0.8b-32k
# 手动：同一配置跑两次，只差 SUROGATE_FORK_GDN_KEEP（两侧都开 T102）。
SUROGATE_GDN_VARLEN=1 surogate sft config.yaml
SUROGATE_GDN_VARLEN=1 SUROGATE_FORK_GDN_KEEP=1 surogate sft config.yaml
nsys profile -t cuda --stats=true ...   # 两侧各一次：gdr_vl_* 的次数与时间
```

确认：两个 pytest 文件全部通过、没有跳过（含 GPU 上的 kept 一项）；loss 与梯度范数逐位相同；日志有 `[fork T133] keep GDN: layer N kept` 的行，数目等于 GDN 层数（18；文档数超过上限后槽变大时写的是 `slot grown`，不算在内），没有 `ran inside a CUDA graph capture`、`not kept` 与 `off in this run` 的行；nsys 中每个 micro-step 的 `gdr_vl_fwd_h` 从每层 3 次变成 1 次、`gdr_vl_fwd_o` 从 2 次变成 1 次；步时间在噪声之外变短（打包的 32k 一行估计 −0.07 到 −0.13 s，GA = 4 每步 −0.27 到 −0.50 s；只有一个长文档的 32k 行 −0.10 到 −0.20 s；例子配置约为打包 32k 一行的四分之一）；显存峰值多出上表的量而不 OOM。否定：loss 或梯度范数不逐位相同（回放没有重现 GDN 的输入，或前向与反向的 fwd_h 在卡上不确定：先看 `test_gpu_bits_qwen35_shapes` 的 kept 一项）；步时间不变短或变长（复制与额外显存压力抵掉了省下的 kernel，否定这里的估计）；nsys 里 fwd_h 的次数没有变（槽没有被用上，看日志里的 `not kept` 与捕获那一行）。日志有捕获那一行时结论无效而不是否定（第一次训练前向就被捕获了）。

## 回放在 fp8-hybrid 下也用 T130 保留的投影输出（ledger T152）

ledger T152，开关 `SUROGATE_FORK_KEEP_GEMM_FP8=1`（也认 `on`），默认不设（空、`0`、`off` 同样是关：T130 在 FP8 配方下照旧不起作用，走上游的回放）。它只在 T130 打开时（`SUROGATE_FORK_KEEP_GEMM=1`）起作用；每个进程读一次；别的取值在第一次前向开始时（`fork_keep_gemm_prepare` 里，T130 关着也读）抛出 `std::invalid_argument`，消息里写出变量名，建配置时 `surogate/_fork/switch_values.py` 已经先拒绝。来源：性能分析的工作包 P04，想法 N2i-1 里 T130 没有做的那部分（fp8-hybrid 的 Qwen3-8B LoRA r16）。

### 做什么，为什么

fp8-hybrid、LoRA、重计算开启时，每层反向之前的回放要重跑 qkv、注意力输出投影、融合 gate/up 三个冻结 FP8 GEMM（T31/T131 去掉 down），连同它们输入的 E4M3 量化和 LoRA 前向。分析里这是 fp8-hybrid 8B LoRA 剩下的最大一项。原来的想法是一个按层的“精简保存集合”，在上游的缓冲计划里按层改共享策略、在反向里重建 norm 与 SwiGLU。这里没有这样做，因为那样就多了一个和 T117、T130、T133 抢同一块空闲显存的消费者。这里直接用 T130 的计划器、槽、余量和 graph 规则（第一次训练前向之前在捕获之外定计划并分配，前向复制进槽，回放零复制地绑定），只在 fp8-hybrid 配方上去掉 T130 的两条 FP8 运行条件（`keep_gemm.h` 的 `RunFacts::fp8_hybrid_lifted`，由 `keep_gemm_fp8.h` 的 `lifts` 决定：开关打开、配方是 fp8-hybrid、前向没有 FP4）。NVFP4 照旧重算。

Qwen3-8B 在 B=2、T=2048（每个 micro-step 4096 个 token）时，每层保留 qkv 输出 48 MiB、注意力输出投影 32 MiB、gate/up 192 MiB，共 272 MiB；36 层共 9.56 GiB。三种投影的输入都是 4096 维，每字节省下的 FLOP 一样多，所以 T130 的贪心计划按层顺序保留整层，剩下的预算放不下整层时再放更小的投影（预算 8 GiB 时保留 30 整层，再加第 30 层的注意力输出）。T117 与 T133 的槽仍然先预留。

和 BF16 路径相比多做两件事。（1）恢复的 matmul 会消费 `dispatch_matmul` 本来要消费的 FP8 预量化输入标志（与 T31 跳过 matmul 时的规则相同，`restore_consumes_ready_flag`）。否则在 JIT scaling 下，后面一个前面是普通 RMSNorm 的 qkv 会把另一层量化好的 ln1 当成自己已经准备好的输入。fp8-hybrid 总是建 delayed scaling 的状态，所以这个配方下根本不设标志，这一步只是防御。（2）上游在第一次反向时才预热反向用的 FP8 W^T 图像，那时 T130 的槽已经把空闲显存占到余量。所以 T152 让 T130 定计划之前，`GraphExecutor::execute_forward` 先预热这些图像（`fork_keep_gemm_fp8_primes`，条件与 `execute_backward` 预热它们的条件相同：权重缓存打开，或者 GraphExecutor 自己捕获反向且 T35 的 `captures_follow_decision` 关着。反向捕不捕获由 `backward_captures` 按反向自己的条件判断：`mBackwardGraphsEnabled`、`mBackwardGraphCapturable`（反向图里有 `embedding_backward` 这类不能捕获的算子时为假）和 `needs_split_bwd`；不用前向的 `use_graphs`，因为前向捕获时反向可能照样即时执行，上游那时从不建 W^T 图像）。T117 对它的槽也是这样做的。

日志：开关起作用时，和 T130 的计划行一起打印一行 `[fork T152] keep GEMM FP8: T130 keeps N projection outputs (X MiB) under the fp8-hybrid recipe; …`。开关开着却不起作用时，打印一次 `[fork T152] keep GEMM FP8: on but cannot act: <原因>`，原因有：T130 关着、NVFP4、配方不是 fp8-hybrid（BF16 下 T130 自己就会保留）、重计算关着、T130 的计划一个输出也没保留（空闲显存减去余量放不下一个槽；这时不打印起作用的那一行）。T130 自己的其他条件（权重管理器、tiled MLP 等）照旧打印 T130 的 `off in this run` 一行。

### 结果是否相同

按读代码的结论（没有在 GPU 上运行），预期逐位相同：loss、梯度、amax 历史、scale 都相同。前提是回放能重现前向的 FP8 GEMM 输出，这正是 T117、T130、T131 依赖的同一个重计算约定。理由如下。

- 投影量化用的 delayed scale 只在优化器步的 `delayed_scaling_update` 里改，一层的前向和它的回放之间不会变。
- 回放记录的 amax（`quantize_with_delayed_scale` → `handle_absmax_reduction`）是按 float 位做的无符号 atomicMax，写进每层自己的槽（FWD_LN1、FWD_ATT、FWD_LN2）。前向已经把同一个值并了进去，max(a, a) = a。这个记录由 `begin_step` 每步清零一次，只有优化器步的历史更新读它。所以跳过回放的记录，不会改变任何记录、历史或之后的 scale。T131 对死掉的 down GEMM 用的是同一个论证。
- 反向从不读 `fp8_forward_quants()`：`dispatch_matmul_backward` 不传 `inp_quant`；冻结的 base 没有权重梯度，而只有权重梯度会读前向 FP8 缓冲的统计量。
- 融合 matmul+SwiGLU 的恢复不重复 SwiGLU 的预量化。down matmul 要么被 T31/T131 去掉，要么照常运行；运行时它用同样两个 kernel（`abs_max` + `quantize_with_abs_max`）量化同样的输入。delayed scaling 下这种预量化本来就不做。

不逐位相同的情况：cuBLASLt 在捕获里拒绝 FP8 GEMM、退回 BF16（日志 `[WARNING] FP8 forward matmul failed`），而即时运行的回放走 FP8。这时上游的回放本来就重现不了前向，反向读到的是前向自己的字节，结果与上游不同。

### 显存与收益（估计，未在 RTX 5090 上测量）

显存：多出 T130 的槽，最多是上面的 9.56 GiB，实际按空闲显存减去余量（默认 max(2 GiB, 6%)）来定。FP8 W^T 图像（如果用）在槽之前分配，大小与上游相同，只是分配得更早。第一次前向之后才分配的 LoRA 优化器状态（8B、r16 约 0.7 GB）和反向的跨层缓冲要放进余量里。T113（best-now）之后约剩 6.8–9.6 GiB 预算，能保留 25–36 层；T114 之后约 12–15 GiB，36 层全部放得下。峰值显存会升到接近卡的容量减去余量，这就是用显存换时间。

时间：每层 4096 个 token 时，去掉的 FP8 GEMM 是 2 × 4096 × 4096 × (6144 + 4096 + 24576) = 1.17 TFLOP，在 650–830 TFLOPS 下约 1.4–1.8 ms；加上三次 E4M3 输入量化（约 151 MB，约 0.1 ms）和六个 LoRA 前向 slice（约 0.3–0.5 ms）；减去前向一侧的复制（272 MiB 读一次写一次，约 570 MB，0.36–0.38 ms）。每保留一层约省 1.4–2.0 ms。36 层全保留时每个 micro-step 约 −50 到 −73 ms（分析给的 best-now 是 360–520 ms）；用 T113 的预算时约 −35 到 −73 ms。GA = 4 时每步约 −0.14 到 −0.29 s。这是按 FLOP 和带宽的估计，待 RTX 5090 实测。

### 和其他开关的组合

- T130：T152 只是放宽 T130 的条件。槽、计划、余量、评估与捕获的规则都是 T130 的，开关、日志、卡上的判断都以 T130 打开为前提。
- T117、T133：它们的槽在 T130 的计划里先预留，不变。
- T31、T131：down GEMM 照旧由它们去掉；T131 的记录索引 FWD_SWIGLU 不受影响。两者与 T152 一起时，三个活的投影和死的 down 都不再在回放里运行。
- T113、T114：它们改变 GEMM 拿权重的方式，不改变输出；它们的图像在导入时建好，计划看到的是之后的空闲显存。
- T93：`recompute: auto` 选 false 时没有回放，T152 打印不起作用的那一行；选 true 时 T152 照常起作用。
- T100：开关起作用时（`keep_gemm.applies` 现在在 fp8_hybrid 且有 `SUROGATE_FORK_KEEP_GEMM_FP8` 时也为真）保持配置的拆分，不做探测，理由与 T130 相同。
- T107、T134：只涉及 LM 头，不相关。T135、T132：分别要求没有 LoRA、没有重计算，这两种情况下 T130 都不起作用。T121、T122、T137（cpu_training）：有权重管理器，T130 不起作用。
- 原生 co-located GRPO：T130 的开关在两条路径上都被删掉，T152 只打印不起作用的那一行（而且 GRPO 本来就只接受 bf16 配方）。

### 没有做的部分

精简保存集合的其余部分没有做：保存残差、rstd、qk-norm 前的 q/k，在反向里用前向的 kernel 重建两个 RMSNorm 与 SwiGLU，让回放整层消失。这些需要上游缓冲计划里按层的共享策略，并且要在第一次捕获之前定下来。回放仍然运行 norm、qk-norm、RoPE、SwiGLU，以及（没有 T117 时的）注意力前向，前向一侧的复制也还在。

### 本机检查

- `fork/patches/tests/native/test_keep_gemm_fp8.py`（不需要 GPU）：编译 `keep_gemm.h`、`keep_gemm_fp8.h` 和 T117 的 `keep_attention.h`，检查以下各项。开关的取值与 `switch_values.py` 逐个一致。只有开关打开时，fp8-hybrid（FP8 前向与 delayed scaling）才被放行；NVFP4 从不放行，T130 的其他条件仍然生效，T130 原来的行为不变。不起作用的原因、标志规则、W^T 预热规则。Qwen3-8B 4096 token 的计划：每层 272 MiB，9792 MiB 放下 36 层，8 GiB 放下 30 整层加一个注意力输出；一组预算下从不超出预算，预算变大时不会保留得更少；回放 GEMM 共 4.2e13 FLOP。按真实顺序模拟 JIT scaling 下的标志：恢复消费标志时，每个运行的 matmul 看到的标志与上游相同；不消费时，下一层的 qkv 或下一次前向的第一个 qkv 读到过期的缓冲。按真实顺序逐位模拟 amax 记录（每步清零、GA 个 micro-step、前向按层、回放倒序、优化器步更新历史）：跳过三个保留投影的记录后，历史与 scale 逐位相同；回放输入有偏差时则不同。pin 住的代码：恢复里的标志消费、run facts、`graph_executor.cpp` 的预热（在 T130 的 prepare 之前、捕获之外）、`compiled_ops.h` 的声明，以及论证所依赖的上游代码（反向没有 `inp_quant`、norm 与 SwiGLU 的预量化只在 JIT 下做、fp8-hybrid 总是建 scaling 状态、两处量化用同样两个 kernel）。Python 一侧：T100 的阻断条件、启动时的取值检查。
- 用 `compile_commands.json` 里的真实命令编译了 `keep_gemm_dispatch.cpp` 和 `graph_executor.cpp`（都通过）；没有链接整个库，也没有在 GPU 上运行。

### RTX 5090 上的测量

```bash
fork/dev card run --ids T152-8b --inputs card-inputs.toml
# 手动：同一配置（examples/sft/qwen3/qwen3-lora-fp8.yaml，model 换成 Qwen3-8B）跑两次，两侧都开 T130。
SUROGATE_FORK_KEEP_GEMM=1 surogate sft config.yaml
SUROGATE_FORK_KEEP_GEMM=1 SUROGATE_FORK_KEEP_GEMM_FP8=1 surogate sft config.yaml
nsys profile -t cuda --stats=true ...   # 两侧各一次：FP8 GEMM、quantize_with_delayed_scale_kernel、LoRA GEMM 的次数
```

确认需要同时满足：30 步的 loss 与梯度范数逐位相同；B 侧日志有 `[fork T152] keep GEMM FP8: T130 keeps N projection outputs`（N > 0），并且没有 `on but cannot act`、T130 的 `off in this run` 和 `ran inside a CUDA graph capture` 这几行；步时间在噪声之外变短（估计 GA = 4 时每步 −0.14 到 −0.29 s）；显存峰值多出计划行写的 MiB 而不 OOM。nsys 里每个 micro-step 少了 N 次 FP8 GEMM、N 次 `quantize_with_delayed_scale_kernel`（N 是计划行 `T130 keeps N projection outputs` 的 N，部分保留时不是 3 × 保留层数：8 GiB 预算保留 30 整层加一个 att_out，N = 91）和 2 × （保留输出上的 LoRA slice 数）次 LoRA GEMM（每个 slice 两次 GEMM，x·Aᵀ 与乘 B；整层保留是 q、k、v、o、gate、up 六个 slice 即 12 次，单独的 att_out 是 2 次）。

否定：loss 或梯度不逐位相同（回放没有重现前向的 FP8 GEMM，或者 amax 记录变了；记下 cuBLASLt 版本与有没有 FP8 退回 BF16 的警告），这时 T152 不是逐位相同类，开关保持关闭；或者步时间不变或变长（复制和更大的显存压力抵掉了省下的 GEMM，否定这里的估计）。在第一个优化器步或反向时 OOM，说明余量装不下之后的分配，调大 `SUROGATE_FORK_KEEP_GEMM_MARGIN_MIB` 再测，结论记为显存不够而不是否定逐位相同。日志有捕获那一行或 `on but cannot act` 一行时，开关在这次运行里没有起作用，结论无效而不是否定。

## 冻结专家的输入梯度走 FP8（T151）

包 P23 的 N5i-4。T112 让冻结的路由专家前向走 E4M3（激活按张量、权重按专家各一个 scale），但输入梯度 dX = dH·W_e 仍是上游的 BF16 分组 GEMM（`moe_grouped_gemm_{gate_up,down}_backward`），所以 BF16 专家一直留在卡上，旁边再放一份 FP8 前向图像。LFM2-8B-A1B（22 个 MoE 层 × 32 专家，gate_up 3584×2048、down 2048×1792，7.75e9 参数）：BF16 15.50 GB，T112 之后 23.25 GB。

### 做法

`SUROGATE_FORK_MOE_FP8_DGRAD`（每个进程读一次；不设、空或 `0` 是上游；其他值在建配置时由 `surogate/_fork/switch_values.py` 拒绝，原生端再抛出 `std::invalid_argument` 并写出变量名）：

| 值 | 做法 | 每个冻结专家权重（E×N×K）常驻 |
|---|---|---|
| `0` | 上游：BF16 dgrad | BF16 2ENK（T112 打开时再加前向图像，3ENK） |
| `1` | gate_up 与 down 的反向先问 `CompiledExecutor::fork_moe_fp8_dgrad`：在执行器的 MoE FP8 缓存里再挂一份 W^T 图像（E×K×N，键为 `<权重名>#fork_T151_wT`），第一次用时把每个专家的前向图像逐字节转置（上游的 `transpose` kernel；E4M3 的舍入与转置可交换，码与每专家的 scale 都不变）；dH 按整个张量一个 scale 量化成 E4M3（上游的 `abs_max` + `quantize_with_abs_max`，与 T112 量化前向的行相同）；再调用 T112 的 `grouped_forward`，形状对调（输出宽度是前向的 K，收缩维是前向的 N）：D_e = s_w[e]·s_dh·dH_e·(W^T_e)^T，舍入一次到 BF16，覆盖 d_input（BF16 路径的 beta 也是 0） | BF16 + 两份图像，4ENK |
| `release` | 同 `1`，另外在常驻量化冻结 base（T113/T114）之下不留冻结专家的 BF16：store 构造时不给存储，第一次编译时判定，导入时从一个临时 BF16 缓冲建好两份图像再释放缓冲 | 两份图像，2ENK（与上游只有 BF16 时一样大，比 T112 少 1ENK） |

没有新 kernel：用的就是 T112 编译出的那一个 CUTLASS 实例（`moe_fp8_bs_gemm.cu` 没有改），布局检查用对调后的形状核对它的步长。上游文件里只有三处：`compiled_ops.h` 的成员声明，两个反向 op 在 QLoRA 刷新、权重梯度和 skip/compact 置零分支之后、BF16 dgrad 之前的一个分支。其余在 `fork/native/include/surogate_fork/moe_fp8_dgrad.h`（全部决定，纯 C++）、`moe_fp8_dgrad_dispatch.h`、`fork/native/src/moe_fp8_dgrad_dispatch.cpp`，以及 `frozen_base_storage.cpp` 的专家分支和 `moe_fp8_bs_dispatch.cpp`（T112）的两处。

留给 BF16 dgrad 的情况（每个原因打印一次 `[fork T151] BF16 dgrad kept: …`）：T112 没开、不是 BF16、专家被压缩、EP 或 LLEP、有 QLoRA provider（它的刷新会重写前向图像，W^T 就过期了）、没有图像条目或预算放不下 W^T、N 或 K 不是 16 的倍数、没有行、设备没有 sm_120 的 kernel 映像。钩子先只按调用本身的事实判断（`call_rules`：除图像以外的全部条件，再加梯度缓冲与 kernel 映像），都满足之后才取前向图像的缓存条目：取条目时缺的条目会被分配，所以在 LLEP 或 FP32 权重下（前向不建图像）被拒绝的调用不会在 `SUROGATE_FP8_MOE_CACHE_BUDGET_MB` 里留下一份没填过的图像。跑过的每个形状打印一次 `[fork T151] fp8 dgrad ran: experts=… n=… k=…`。

`release` 的要求：`SUROGATE_FORK_FROZEN_BASE_STORAGE=quantized_resident` 或 `quantized_resident_lean`（因此要 LoRA，以及 fp8-hybrid 或 CUTLASS 的 nvfp4 配方）、`SUROGATE_FORK_MOE_EXPERT_GEMM=fp8_bs`、`SUROGATE_FP8_MOE_WEIGHT_CACHE=1`，没有 EP、没有 rollout parity，设备映像里有真正的 sm_120 分组 kernel。合格的权重：冻结、BF16、rank 3、每个专家一个槽位、两个维度都是 16 的倍数，编译后的图里只作为 gate_up/down 分组 GEMM 的权重操作数被读（前向的输入 1 要有 FP8 grouped 能力，反向的输入 2）。第一次编译时打印一行：`[fork T151] release: N stacked expert weights without BF16 (… MiB), FP8 forward and W^T images … MiB; kept BF16: …`，或 `[fork T151] release cannot act: <原因>; the BF16 experts stay`；没有打开冻结 base 存储（不设或 `bf16`）时同样打印这一行，原因是 `release needs SUROGATE_FORK_FROZEN_BASE_STORAGE=quantized_resident or quantized_resident_lean`。开关的启动行只说存储“可能”释放 BF16 专家，是否释放看这一行。不合格的专家在 arena 分配之前拿到存储，与 T113 的不合格权重一样。

读 BF16 专家的地方，`release` 之下逐处：前向的配方分支（T112 的 `try_forward` 在图像已建好时不再需要 `ctx.weights`；它拒绝一个已释放的权重时抛出，不回退）；反向 dgrad（`fork_moe_fp8_dgrad` 拒绝时抛出）；GLM/MoE rollout parity 的分组 kernel、EP 与 LLEP 的切片（转换时拒绝 release）；QLoRA 的选择性反量化（T113 拒绝 QLoRA）；可训练专家的权重梯度（冻结的不算）；导出（按 `import_weights` 的步骤从文件重读：逐专家合并 adapter、gate-first 的两半换回运行时的顺序，导出代码再换回去）；GRPO 的共享 base（T113 一律拒绝）。

### 结果不同：误差

不是逐位相同：dH 与 W 都换成 3 位尾数的 E4M3。`moe_fp8_dgrad.h` 写出一个最坏情况的界：每个元素的舍入误差 ≤ 2^-4|x|（缩放后 ≥ 2^-6 时）或 ≤ 2^-10·s（次正规），按 |h|·|w| 累加，再加累加器 (N+1)·2^-21·Σ|h||w| 与一次 BF16 输出舍入 2^-8。主机上的 float64 oracle（`test_moe_fp8_dgrad.py`，按 GPU 路径的顺序：整张量的 dH scale、每专家的 W scale、转置后的码、不均匀路由加一个空专家、epilogue (s_w·s_dh)·acc 舍入到 BF16；E4M3 的舍入与 `cuda_fp8.h` 的主机转换逐值比较过）：

| 形状（LFM2-8B-A1B，8 专家、384 行） | dH | FP8 相对误差（Frobenius） | BF16 路径 | 最大误差 / 界 |
|---|---|---|---|---|
| gate_up（N 3584，K 2048） | 高斯 | 3.75% | 0.166% | 0.039 |
| gate_up | 行范数跨约 1e6、1% 的元素 30 倍尖峰 | 3.55% | 0.166% | 0.093 |
| down（N 2048，K 1792） | 高斯 | 3.75% | 0.166% | 0.047 |
| down | 同上的重尾 | 3.64% | 0.164% | 0.122 |

命令：`PYTHONPATH=. $FORK_PY -m pytest -q -s -p no:cacheprovider fork/patches/tests/native/test_moe_fp8_dgrad.py -k "bound or carried"`。每个元素都在界内；但这个界对随机符号的数据很松（界的中位数是 |y| 的 5.6–7.4 倍，因为 |y| 有抵消而界是绝对值之和），所以它不能单独发现布局错误：测试用相对误差（错的专家图像约 1.4，对的 0.04）。误差经过 SwiGLU 反向带进 gate_up 的 LoRA B 梯度，相对大小不变（线性，< 6%）。

按张量一个 scale 的代价：token 行范数的跨度到约 1e4 时每行的量化误差仍约 2.7%（99 分位 < 3%）；跨度超过约 1e5（σ = 2.5 的对数正态）时小的行落进次正规或变成 0（512 行里有 20 行误差超过 50%）。dH 在 22 层里真实的跨度没有量过：卡上的 loss 对齐实验才是判据。按块（1×32 UE8M0）或按行的 scale 要新的分组 kernel 或一次按行缩放 dX 的额外 pass，没有做。

### 显存（按代码计算，未测量）

主机检查 `moe_fp8_dgrad_check` 的 `info` 行（LFM2-8B-A1B 的全部专家权重）：上游 15.50 GB；T112 23.25 GB；`1` 31.00 GB；`release` 15.50 GB（只多每专家 16 字节的 scale），比 T112 少 7.75 GB。`1` 在 32 GB 卡上放不下这个模型（只用于专家小得多的模型或检查 dgrad 本身），`release` 才是这个模型的用法。`1` 的 W^T 在第一次反向时分配并计入 `SUROGATE_FP8_MOE_CACHE_BUDGET_MB`（两份图像都要放得下：LFM2 约 14800 MiB），与 T112 的前向图像一样要求第一步不在捕获之中（T20 的预热是 eager 的）；`release` 的两份图像在导入时建好，不经过预算检查。每次调用另从运行状态的栈借 rows × N 字节的 E4M3 dH、一个 stats 块与 T112 的参数数组和 tensor map workspace，发射之后归还。

### 速度（估计，未测量）

分析给出的数（包 P23 的账目，没有在卡上测过）：专家 dgrad 在 BF16 的 120–175 TF 下是 45–66 ms 每个 micro-step（4096 token、top-4、16k 行），FP8 若达到 T112 假设的 380–410 TF 是 19–21 ms。dH 的量化没有融合：读两次（abs_max 与 quantize）、写一次 E4M3，每个元素 5 字节，16k 行时 gate_up 0.29 GB、down 0.17 GB，22 层 10.1 GB，按 1.79 TB/s 约 5.7 ms。合计每个 micro-step −18 到 −41 ms；分组 FP8 的速率本身还没有测（T111 的 `moe … fp8_bs_speedup_cold` 先看）。`release` 不再有 BF16 副本，显存的 7.75 GB 可以给激活。

### 与其他开关

- T112：必需；回放走 T112 的同一前向。T113/T114：`release` 必需；稠密权重的分支不变，专家的图像在 MoE 缓存里，不在 `mFP8WeightCache`，T114 的 lean 规则不作用于专家（两份图像都留）。T35 的分层计划只排稠密权重。
- T93（`recompute: auto`）与 T100（自动 micro-batch）：探测训练器同样构造、编译、`init_weights`，所以 `release` 下读到的空闲显存已是释放后的状态；`1` 的 W^T 在第一次反向时分配，探测训练器跑过几步，也已计入。
- T117、T130、T133（按余量分配的保留槽位）：`release` 的图像在导入时就有，槽位计划看得到；`1` 的 W^T 在第一次反向才分配，而这些计划在第一次前向之前按空闲显存定，可能因此 OOM（T112 的前向图像也是第一次前向时才分配，问题相同）。与它们一起时用 `release`。
- T132（不重算时反向重建 X 与 A）：重建在 down 反向之前，钩子在它之后、只读 dH 与权重，互不影响；T30/T31 的回放只涉及前向。
- T107、T108、T109、T134（LM 头）、T131、T135（可训练稠密权重）、T136（解码图）：不接触专家。T121、T122、T137（cpu_training）：有 weight manager，T113 拒绝，所以 `release` 不能用；`1` 与 T112 一样在每次调用时读当时的权重。
- T26：可训练的专家没有图像，dgrad 留在 BF16。T25（GPT-OSS 预量化）：skip 分支在钩子之前，权重也不是 BF16。T3：只给可训练专家，与此无关。
- co-located GRPO：T113 拒绝共享 base，所以 `release` 不行；`1` 时服务读的 BF16 仍在。
- 卡片的组合行（`ALL-*`）都不是 MoE 模型，没有一行涉及 T151。

### 没有做的：N5i-3

把专家 LoRA 的增量折进 swiglu、combine 与 permute 反向（同一个包的 N5i-3，估计 −8 到 −10 ms 每个 micro-step）没有做：它要把通用的 elementwise swiglu 改写成按专家行分块的 kernel，是另一项大工作，与这里的 dgrad 不共用代码，T151 之后收益不变，留给单独的 topic。

### 在 RTX 5090 上检查

都未做。`fork/card/experiments.toml` 的 `T151-lfm2-release`（速度与显存）和 `T151-lfm2-quality`（500 步 loss 对齐），两行都先跑 GPU 用例 `integration-tests '[t151]'`（`fork/native/tests/test-fork-moe-fp8-dgrad.cpp`）：它用钩子里同样的函数按同样的顺序（`fill_forward_image`、`build_transposed_image`、`run_dgrad`）在 LFM2 的 gate_up 与 down 形状上算 dgrad（8 个专家、不均匀路由加一个空专家、每个专家的权重 scale 不同），与上游的 BF16 dgrad 比较：总的与每个专家的相对误差都要在 8% 以内（主机 oracle 是 3.5–3.8%），总的要大于 0.5%（FP8 路径真的跑了）。W^T 图像的 scale 错了（例如拿 amax 当 scale，差 448 倍）、专家的码对错了或没有转置，误差都超过 0.5，这一项就失败；这种错误在 loss 对齐的 2% 容差里可能看不出来。手动：

```bash
csrc/build/integration-tests "[t151]"                                                # 先过这一项
# A：fp8-hybrid + T112 + T113；B：再加 T151 release。examples/sft/lfm2/lfm25-lora-fp8.yaml 本身是稠密的
# LFM2.5-350M（没有路由专家，开关不会起作用）：复制它，改 model: LiquidAI/LFM2-8B-A1B，max_steps 设 50（速度与
# 显存）或 500（loss 对齐），B=2、GA=4 保持 YAML 原样，与卡片的两行相同。
sed -e 's|^model: .*|model: LiquidAI/LFM2-8B-A1B|' -e 's|^max_steps: .*|max_steps: 50|' \
    examples/sft/lfm2/lfm25-lora-fp8.yaml > config.yaml
grep -q '^max_steps: 50' config.yaml || echo 'max_steps: 50' >> config.yaml
export SUROGATE_FORK_MOE_EXPERT_GEMM=fp8_bs SUROGATE_FP8_MOE_WEIGHT_CACHE=1 SUROGATE_FP8_MOE_CACHE_BUDGET_MB=16384
export SUROGATE_FORK_FROZEN_BASE_STORAGE=quantized_resident
surogate sft config.yaml                                       # A
SUROGATE_FORK_MOE_FP8_DGRAD=release surogate sft config.yaml   # B
```

证实：B 的日志有 `[fork T151] release: 44 stacked expert weights without BF16` 与两行 `fp8 dgrad ran`（gate_up 与 down 各一个形状），没有 `BF16 dgrad kept` 与 `release cannot act`；显存峰值比 A 低约 7 GiB（释放 15.5 GB 的 BF16 专家，多出 7.75 GB 的 W^T 图像：约 −7.75 GB，即 7.2 GiB）；步时间更短；500 步的 loss 与 A 的曲线在 A 两次运行的波动之内。否定：峰值不降（专家没有被释放：看那一行的原因）；步时间不变或更长（看 T111 的 `moe` 行：分组 FP8 kernel 本身是否比 BF16 快，以及 nsys 里每层反向的 GemmGrouped 是否换成了 FP8）；loss 明显高于 A（per-tensor 的 dH scale 不够，dH 的行范数跨度超出约 1e4，需要按块或按行的 scale）。
