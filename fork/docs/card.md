# 卡上实验：`fork/dev card`

一条命令把一次无人值守的 RTX 5090 会话变成结论：先记录机器，再跑每个开关的正确性检查，只对通过的开关测速度与显存，最后写出 `results.json`、一个结果页面和 `best.env`。代码在 [fork/card](../card/README.md)，实验目录表是 [fork/card/experiments.toml](../card/experiments.toml)。

这份说明与命令本身（快速路径也一样）都没有在显卡上运行过：命令只在本仓库的 CPU 机器上用假的可执行文件（dry-run）端到端测试过。下面所有的时长都是按目录表中 `est_s` 的估计，不是测量。

## 快速路径：全部开关一起打开

在卡上先做这一步。所有者想先看到总效果：每个负载一行，A 是默认设置，B 一起打开 ledger 中这个负载适用的全部“逐位相同”开关；不通过或不更好的行自动二分。完整会话（下面的 `fork/dev card run`）之后再跑。

```bash
fork/dev card list --quick --inputs card-inputs.toml                 # 每一行能否运行、缺什么、估计几小时
fork/dev card run --quick --inputs card-inputs.toml --budget 9h      # 输出默认在 build/card/quick
fork/dev card report --out build/card/quick                          # 用已有的结果重写页面
```

前提与输入文件和完整会话相同（下面两节）。行（目录表中的 `ALL-*`，按这个顺序运行，即 `priority` 1–11 的顺序；`fork/dev card list --quick` 按文件中的顺序列出）：

| 行 | 负载 | 一起打开的开关（profile） | 估计 |
|---|---|---|---|
| `ALL-gguf-27b-mtp1` | 27B UD-Q4_K_M GGUF（`q38-27b-udq4km`），1 用户，`--spec mtp --draft-tokens 1`，生成 tok/s；公开的对照行 83.3 tok/s | T58、T62、T63、T82、T89、T78、T129（`serve-gguf`） | 0.4 h |
| `ALL-gguf-9b-mtp1` | Qwen3.5-9B Q5_K_M GGUF（`q35-9b-q5km`），同上；对照行 221.9 tok/s | 同上 | 0.3 h |
| `ALL-nvfp4-27b-mtp1` | 27B nvfp4-all（`s27b-nvfp4`），1 用户，MTP 1 个草稿，固定 fp8 KV；对照行 107.3 tok/s | T78、T89、T129（`serve-nvfp4`） | 0.4 h |
| `ALL-kv-q8b-w8` | Qwen3-8B W8（`q8b-w8`），128 lane，启动时的 KV 容量 | T66、T67（`serve-memory`） | 0.4 h |
| `ALL-cpu-8b` | cpu_training，Qwen3-8B 全参（`examples/training/cpu-offload.yaml`，8 步），步时间 | T14 的两个开关、T15、T39、T122、T123（`train-cpu`；T13、T92 默认已开，T121 有自己的一行） | 1.2 h |
| `ALL-lora-fp8-8b` | fp8-hybrid LoRA，Qwen3-8B（`qwen3-lora-fp8.yaml`，30 步），步时间 | T34、T35、T113（`train-lora-fp8`；T31 单独在 fp8-hybrid 下不起作用，加上 T131 要先过 `T131-8b-fp8`，都不在这一行） | 0.9 h |
| `ALL-ring-06b` | Qwen3-0.6B，BF16 KV，1 用户，4K prompt，生成 tok/s（T129 看 TTFT） | T96、T89、T129（`serve-bf16kv`） | 0.4 h |
| `ALL-lora-bf16-06b` | bf16 LoRA，Qwen3-0.6B（`qwen3-lora-bf16.yaml`，30 步），步时间 | T31、T107（forward_grad）、T108（`train-lora-bf16`；T108 与 T107 的 reuse 默认已开） | 0.9 h |
| `ALL-qwen35-packed` | 打包的 Qwen3.5-0.8B LoRA bf16（`qwen35-text-lora-bf16.yaml`，30 步），步时间 | T102（`train-qwen35-packed`；容差类的 T103 不在这一行） | 0.8 h |
| `ALL-lora-long-0.6b` | 长文档打包的 LoRA，Qwen3-0.6B（所有者给的 `longdoc-sft` 配置，32k 行，30 步；缺少这个输入时跳过），步时间 | T117（`train-lora-long`；T116 默认已开，容差类的 T115 不在这一行） | 2.9 h |

三个对照行都在 [surogate/serve/BENCHMARKS.md](../../surogate/serve/BENCHMARKS.md)：83.3 与 107.3 tok/s 在 “Earlier comparisons” 的 Board of record、Qwen3.8-27B 表（RTX 5090，512/128，`--spec mtp --draft-tokens 1`；107.3 那一行还有 `--max-num-seqs 1`，2026-09-07 15:56），221.9 tok/s 在 “Local models”（2026-09-11，RTX 5090，400 W 功率上限）的 Generation 表。各行的 A 侧用那些行写明的设置；它们没有写的由本目录表选定：三行都是 1 个 lane、`--max-model-len 4096`（serve-board 的值），83.3 与 221.9 两行的 KV 精度用默认的 auto，107.3 一行用 `--kv-cache-dtype fp8` 固定。那一行没有写 KV 精度，fp8 是推断：同一文件 2026-09-04 起默认 `auto`，对 GDN 3:1 的层组选 e4m3。A 与公开数字的差说明这次的卡、构建、时钟或这些设置与那次不同，不是开关的效果。

- 时长是目录表 `est_s` 的估计（`fork/dev card list --quick` 的数字），不是测量：十行合计约 8.5 小时（服务的五行约 1.9 小时；长文档一行约 2.9 小时，排在最后，缺输入时跳过，其余九行约 5.6 小时），之后是二分。`--budget 6h` 大约够到 `ALL-qwen35-packed`（优先级 1–10），长文档一行留到续跑。每一行单独一层（`fork/dev test card` 检查优先级互不相同）：一行的正确性与速度都测完才开始下一行，**页面在每一行测完后重写**，所以第一行的结论大约半小时后就在 `build/card/quick/index.html` 里，前四个服务行约 1.5 小时后都在。
- 与完整会话的区别：每侧 2 次（A B B A，`--repeats` 可改），没有 A/A 噪声运行与预热（噪声底取 A 侧自身的离散，页面写明），没有合并运行；ALL-* 行不进 `best.env`。快速会话与完整会话不能共用一个输出目录（退出码 4）。
- 每一行先比较输出（服务是 `serve_greedy_diff.py`，训练是每步 loss 与梯度范数，基线先跑两次），只有逐位相同的行才测速度。
- **二分**：一行的正确性不通过（输出不同或运行失败），或者主指标不是“更好”（未定、更差、否定规则成立、B 的速度运行失败），就把它的开关按 profile 文件里的顺序对半拆开，每一半对同一个默认设置先查正确性、（不更快时）再测速度；有问题的一半继续拆，直到单个开关。正确性不通过、而两半各自都通过时（只有一起打开才不同），接着找相互作用的一对：前一半加上后一半逐个增加的前缀，找出补上失败的那个开关 x，再用前一半逐个增加的前缀找出它的搭档 y，最后单独查 {y, x}；这一对单独也不通过就记为相互作用的一对，否则记为两个以上开关的相互作用，并列出找到的那组。最后去掉找到的原因（单个的原因，以及每一对里的 x）再测一次其余的开关，正确性与速度都测：这是下一次可以一起打开的组合。结果在页面“全部开关一起打开”一节的“下一步：二分”：哪个开关或哪一对是原因、去掉之后其余的是否通过、快多少；速度上两半都没有变差时的结论是收益都在噪声内，不是某个开关拖慢。单项的条目各自只开一个开关，查不出一对开关的相互作用。二分在时间预算之内进行，用不完的部分续跑时接着做；A 侧（默认）自己失败的行不二分，页面上标为“默认设置失败”（不是“正确性未通过”）。快速会话页面上“怎么判定”一节写的是快速会话的规则（每侧次数、没有 A/A、没有合并运行、best.env 不导出、二分）。
- 没有容差类的第二行：容差类的开关（训练的 T93、T103、T109、T110、T115，服务的 T42、T86、T124、T125、T126）在这些负载上要么不起作用，要么因为类别不放进来、由自己的单项条目测量。不起作用的（贪心、不受约束的请求，一个用户不会打包、不会有同时到达或同一轮结束的 prompt，serve-board 用 `--no-prefix-reuse`，`recompute: auto` 在这两个训练配置上直接选 true；`ALL-kv-q8b-w8` 的 32 个用户上 T125、T126 会起作用，但那一行只判启动时的 KV 容量）；逐位相同的 T127、T128 只作用于温度 > 0 的宽采样与不截断的行，这些行的客户端是贪心的，所以也不在 profile 里；起作用、因类别不放进来的是 T103（打包的 Qwen3.5 保留整步 CUDA graph，`ALL-qwen35-packed` 的负载，条目 `T103-0.8b`）、T109（行压缩保留 graph，`ALL-lora-bf16-06b`，条目 `T109-*`）、T110（FP8 矩阵乘走 CUTLASS，`ALL-lora-fp8-8b`，条目 `T110-8b-lora`）与 T115（整数网格 dQ，`ALL-lora-long-0.6b`，条目 `T115-*`）。逐位相同、但与 profile 里的 T113 共用一个变量的 T114 也不在 `ALL-lora-fp8-8b`（条目 `T114-fp8-8b`）。每一行的 `excluded` 写出不放进来的开关与原因，页面在每行的展开里列出。GRPO 没有一行：作用于它的去冗余开关（T11 的 final、T29）已默认开启，默认关闭的 T12、T94 是结果不同类（`ALL-grpo` 条目写明）。

手动使用同样的设置：[fork/card/profiles/](../card/profiles) 下的 `*.env` 是这些行的唯一来源（目录表读它们），每个变量上面一行写出 topic、类别与作用；`set -a; . fork/card/profiles/serve-gguf.env; set +a` 之后再启动服务或训练。文件开头写明：其中的开关还没有一个在 RTX 5090 上测量过，完整会话的 `best.env` 取代它们。`fork/dev test card` 检查每个变量在代码里存在、类别与 ledger 中那个 topic 写的一致、目录表中这个 topic 的条目有同类的一行，以及 ALL-* 行的 B 侧与文件一致。

## 前提

- 一台有 RTX 5090 的主机，卡尽量空闲：命令在开始时和每次运行前记录卡上的其他进程，有其他进程时那次运行在页面上标为“卡上有其他进程”，但不会等待。
- 服务实验：`fork/dev build serve`（服务引擎），以及 `make serve-test-build`（`csrc/build-serve`，ctest 条目与测试目录里的 bench 所在的目录）。注意力 bench（T16、T95、T96、T129 的 `*-bench` 条目）不在这个目标里，再运行 `cmake -S csrc -B csrc/build-serve -DSUROGATE_SERVE_BENCH=ON` 与 `cmake --build csrc/build-serve --target sinfer_causal_softmax_attention_bench`；快速路径不需要它。训练实验：按 [fork/README.md 的“首次准备环境”](../README.md#首次准备环境) 在 GPU 主机上建好的 `.venv`，其中有 `surogate` 命令。HTTP 客户端 `serve_http_bench` 需要 `aiohttp`（[surogate/serve/tools/bench/requirements.txt](../../surogate/serve/tools/bench/requirements.txt)）。实验训练器的几条需要 `fork/.venv-experimental` 的 CUDA 版 torch，命令自动带 `FORK_TORCH_INDEX=pypi`（见 [performance.md 的 R1 第 0 步](performance.md#融合的随机舍入更新optimizer_kernels-tritonpython-rl-r1)）。
- `python3` 3.11 或更新（只用标准库），`nvidia-smi`。`deviceQuery`、`nvbandwidth`、`nvcc` 有就用，没有就记为缺少。
- 个别实验另有要求，缺少时那些实验记为“缺少构建”或“缺少工具”并跳过：T70、T71 的检查要训练构建的 `csrc/build/integration-tests`，T38、T39 的主机基准要 `csrc/build/compile_commands.json`（`-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`），T43 的主机基准要 `csrc/build-serve` 中构建好的语法库（`cmake --build csrc/build-serve --target surogate_xgrammar surogate_llguidance_build`），T82 的 fixture 由 `gen_fixture.py` 生成（`.venv` 里要有 `numpy` 与 `gguf`）。T38 的主机内存峰值用 `/usr/bin/time -v`，没有时用同格式的 Python 包装（`getrusage` 的最大子进程 RSS）。T74、T75 要 THOR 的检出目录、Qwen2.5-Math-7B 与 [thor-grpo.md](thor-grpo.md) 第 4 节的配置（输入 `thor-*`，`fork/dev card list` 列出）。
- 本地模型与配置的路径写进一个输入文件（下一节）。Hub 上的模型（Qwen3-0.6B/1.7B/4B/8B、LFM2-8B-A1B、gpt-oss-20b）不需要写，训练时按 Hub 名下载。
- 磁盘：每次运行的日志与输出都在 `--out` 目录下；训练实验默认不存 checkpoint（`save_steps` 设得很大）。
- 想让结果可比，开始前固定功率上限（例如 `sudo nvidia-smi -i 0 -pl 400`，与 `surogate/serve/BENCHMARKS.md` 的 400 W 一致），能锁时钟就锁。命令不改这些设置，只记录它们。

## 输入文件

一个 TOML 文件，键是目录表中 `[input.<id>]` 的 id，值是路径（相对路径相对于这个文件）。`fork/dev card list` 列出每个实验缺什么。例如：

```toml
q38-27b-udq4km = "/models/Qwen3.8-27B-UD-Q4_K_M.gguf"
s27b-nvfp4 = "/models/qwen3_6_27b_nvfp4_all.sinfer"
q8b-w8 = "/models/qwen3_8b_w8.sinfer"
q35-9b-q5km = "/models/Qwen_Qwen3.5-9B-Q5_K_M.gguf"
prompt512 = "prompts/wikitext_512.txt"
grpo-06b-train = "grpo/w06b/train.yaml"
```

也可以用环境变量 `CARD_INPUT_<ID>`（id 转大写，非字母数字换成 `_`），它优先于文件。缺少的输入不是错误：用到它的实验记为“缺少模型或输入”并跳过。

## 命令

先在任何机器上跑一次 dry-run，确认流程与页面（大约几分钟，数字是编造的，页面顶部会写明）：

```bash
fork/dev card run --dry-run --ids T31-0.6b-bf16,T66-q8b-w8,P0-1-l128
```

在显卡主机上：

```bash
fork/dev card list --inputs card-inputs.toml                       # 每个实验能否运行、缺什么、估计几小时
fork/dev card run --inputs card-inputs.toml --budget 14h           # 第一次会话：优先级 1
fork/dev card run --inputs card-inputs.toml --max-priority 2 --budget 36h   # 之后扩大范围
fork/dev card run --inputs card-inputs.toml --ids 'T62*,T63*'      # 只跑选中的（id、topic 或通配）
fork/dev card report                                                # 用已有的结果重写页面
```

- 输出目录默认是 `build/card/run`（dry-run 是 `build/card/dry-run`），不在版本控制里；`--out` 换一个目录。
- 续跑：用同样的命令再运行一次。已完成的步骤保留，中断时正在跑的那一步重跑。Ctrl-C 先停掉所有子进程（包括服务），退出码 130；时间预算用完退出码 3。缺少的输入、构建或工具不存档，下一次会重新检查，所以中途补上模型再续跑即可。
- 同一个输出目录只能用于一张卡：续跑时卡的 UUID 不同会被拒绝（退出码 4）；dry-run 与真实运行也不能混在一个目录里。每个步骤都记下测它的卡的 UUID。`--new-card` 丢掉旧卡的全部步骤（检查命令也在显卡上跑，同样丢掉），在新卡上从头测；`state.json` 的 `previous_cards` 记下丢掉了哪张卡的多少步骤。
- `--gpu N` 选卡（设 `CUDA_VISIBLE_DEVICES`，`nvidia-smi -i N`）。`--repeats N` 改每侧的重复次数（默认 3）。`--retry-failed` 重跑失败过的步骤。
- 命令会清除外层环境中以 `SUROGATE_`、`SINFER_`、`JEV_`、`CARD_` 开头的变量（页面列出清除了哪些），只用目录表写明的设置，避免外层导出的开关混进对照组；`--keep-env` 关掉这一点。

## 要多久

`fork/dev card list` 按目录表的 `est_s` 给出每个实验和合计的小时数（估计，所有输入都在时；不含合并运行）。用当前目录表：优先级 1（默认，下一节）约 13.6 小时，`--max-priority 2` 约 72 小时，全部约 440 小时（P0-3 的 72 格 MTP 扫描就占约 100 小时，T38 的两条 1000 步质量运行约 25 小时）。会话里实测过的运行时长会替代估计，用来决定下一步是否还放得进时间预算。

## 第一次会话

优先级 1 是第一次会话（`--budget 14h`）。同一优先级内按目录表的顺序运行，所以条目的顺序就是回答问题的顺序：先回答一张卡上预期收益最大的问题，27B 一个用户、1–3 个草稿（GGUF 与 NVFP4），再是 128 lane 的服务显存，最后是训练。时间预算不够时，排在后面的步骤先被跳过（续跑时补上）。注意每个优先级都先跑完全部正确性检查再测速度：T20 的三次对照运行（估计约 45 分钟）排在 27B 各行的速度测量之前。

| 实验 | 问题 | 需要的输入 | 估计 |
|---|---|---|---|
| `T58-d1-m1` | GGUF 27B、1 用户、MTP 1 个草稿：多列验证（lean kernel）是否逐位相同且更快（对照 BENCHMARKS.md 的 83.3 tok/s） | `q38-27b-udq4km` | 1.0 h |
| `T58-d2-m1` | 同上，2 个草稿（76.9 tok/s 那一格） | 同上 | 1.0 h |
| `T58-d3-m1` | 同上，3 个草稿（69.9 tok/s 那一格） | 同上 | 1.0 h |
| `T78-gguf-d1` | GGUF 27B、1 用户：查找草稿在复制为主的请求上是否更快、温度 0 输出是否相同 | 同上 | 1.0 h |
| `T78-gguf-d2` | 同上，2 个草稿 | 同上 | 1.0 h |
| `T78-gguf-d3` | 同上，3 个草稿 | 同上 | 1.0 h |
| `T78-T58-d2` | 查找草稿加多列验证，2 个草稿（两者一起是否比单项更好） | 同上 | 0.7 h |
| `T78-T58-d3` | 同上，3 个草稿 | 同上 | 0.7 h |
| `T78-nvfp4-d1` | NVFP4 27B、1 用户：查找草稿，1 个草稿 | `s27b-nvfp4` | 0.8 h |
| `T78-nvfp4-d2` | 同上，2 个草稿 | 同上 | 0.8 h |
| `P0-1-l128` | 27B 128 lane：默认是否拒绝启动，对话 checkpoint 降到 1 个时能否启动 | `s27b-nvfp4` | 0.8 h |
| `T68-l128` | 27B 128 lane：checkpoint 按使用计费时 runtime 是否少约 9.4 GiB（计算） | `s27b-nvfp4` | 0.5 h |
| `Z8` | 主机-设备带宽（训练行的背景） | 无（`nvbandwidth`） | 0.1 h |
| `T20` | LFM2-8B-A1B MoE LoRA：只预热一次的整步是否至少 1.8 倍 tok/s（估计）且逐位相同 | 无（Hub） | 3.2 h |

时长是 `fork/dev card list` 按 `est_s` 的估计，不是测量。原来在优先级 1 的 P0-1 与 T68 的 64、48 lane，T66（32 lane），T20 的冒烟与 T30 移到了优先级 2；T58 的 plain kernel（mode 2）在优先级 3，T78 的 NVFP4 3 个草稿与四个 GGUF 开关一起的组合（`T58-T62-T63-T82-d1..3`）在优先级 2。

## 它怎么跑

1. 记录机器：卡名、UUID、PCI 地址、驱动、功率上限（当前与默认）、SM 与显存时钟、PCIe 代数与宽度、显存、持久模式、卡上的其他进程，以及 `nvcc` 版本、复制引擎数（`deviceQuery`）、检出的提交与未提交的文件数、CPU 与内存。原始输出在 `<out>/machine/`。
2. 按优先级分层，每一层先跑全部正确性检查，再测这一层中通过的开关：
   - 正确性：实验的 ctest 条目等检查命令；每侧一次对照运行（训练实验的基线跑两次，先确认基线自己可复现；不可复现时“逐位相同”改为“在基线两次的差异之内”，这样的开关不进 `best.env`）；然后按类别比较输出：逐位相同（训练的每步 loss 与梯度范数，服务的 `serve_greedy_diff.py` 逐字比较，GGUF 解码的 `ggml_decode_fusion_client.py compare`）、容差内（写明的相对误差），或结果不同（只记录）。还检查 B 侧日志中确认开关生效的文字（例如 `skipped=2`）和不该出现的文字（例如 `is ignored`）。
   - 速度与显存：同一基线配置先做一次 A/A（基线按 A B B A 的顺序测 4 次，分成两个假的一侧）得到噪声底；然后预热，再按 A B B A A B 交替各测 3 次。某一次失败时这一串停下，少于每侧 `--repeats` 次的结果一律是“未定”。
3. 合并运行：所有“逐位相同、主指标是速度且更快、对照组是默认设置”的开关一起打开，在每个受影响的负载上对基线再测一次（正确性与速度都重做），因为收益不能相加。受影响的负载是每个入选开关的负载，加上这些开关（或其中一部分）在别的模型、形状或配方上通过了逐位相同检查的负载；前者要再次更快，后者要保持逐位相同且速度、显存、容量都不变差。某个负载上没有确认时，去掉能解释失败的开关中单项收益最小的那个再测一轮（默认最多两轮）。
4. 写出结果。

记录的指标：训练是训练器 JSON 日志中的 tok/s 与步时间、评估耗时、墙钟、`nvidia-smi` 采样的显存峰值与 SM 时钟；服务是上游闭环客户端 `serve_http_bench` 的生成 tok/s、TTFT p50/p99、请求延迟，启动日志的 KV 容量与 runtime 预留，显存峰值，以及投机解码的草稿接受率（服务的 `--request-log-jsonl` 中 accepted/drafted）。

## 怎么读结果

`<out>/index.html` 是一个单独的文件：不联网（系统字体，样式与脚本都在文件里），手机上也能读，可以直接发给别人。右上角的按钮在自动、浅色、深色三种配色之间切换。页面上的每个数字都来自 `results.json`；dry-run 的页面在最顶上和每个大数字旁边写明“合成”。从上往下：

- **顶部色块**：一句由数据生成的结论（例如“一起打开 3 个实验的开关（2 个变量）：某模型 训练吞吐快 5.9%……”，写出是哪个指标；或“没有开关超出噪声”；有开关正确性未通过时句末写出个数，色块里另有一行链接到名单；找不到显卡时写出 nvidia-smi 的错误），各判定的个数，然后按服务、训练、显存与容量各一个大数字：基线 → 最佳的中位数与变化，下面一行写出来源（合并运行确认，或单项结果、是否在 `best.env` 中、目录类别不是“逐位相同”时写出类别）。大数字只取结果不变的实验（“逐位相同”或写明的“容差内”）：“结果不同”的开关（质量类，例如 T38、T70）的速度或内存不当作结论；显存与容量的大数字不取主机内存。色块是蓝色只当合并运行确认了收益；否则是深灰。会话被中断或预算用完时，色块里列出还缺什么（没跑正确性的、没测完的、没开始的合并运行）。卡名、功率上限与日期在最上面一行。
- **基线与最佳组合**：合并运行每个负载的基线与全部开关一起的中位数，成对的横条，同一个单位（同一族负载）共用一个刻度，细线是各次运行的最小到最大；B 的横条只在超出噪声时填色（蓝色更好、橙色更差），未定的只画轮廓。没有合并运行时画单项判为更快的开关，什么都没有超出噪声时画变化最大的几项；对照组不是默认设置时，图例与行下写出 A 的设置。下面醒目地列出正确性未通过、速度运行失败、单项更快却被同开关的其他实验否定的开关，以及运行时卡上有其他进程的实验。
- **每个开关的效果**：按服务、训练、其他分组，每组再分成速度（主指标是速度或质量）与内存与容量（主指标是显存、主机内存或容量）两块，各有自己的横轴，块内按效果排序。每行左边是实验 id 与标题（标题换行，不截断），中间是图：点是 B 相对 A 的中位数变化（向右更好），横线是 B 各次的范围，灰带是噪声底；右边是变化与判定，图下面一行写指标、范围与噪声底。蓝色是超出噪声且两侧样本不重叠；空心灰点是未定，不算收益；橙色是更差。一块里既有超过 ±25% 的变化又有小的变化时，横轴在 ±5% 以外按对数压缩，页面会写明；否则是线性的。手机上刻度只留一半，标签不会挤在一起；刻度行在滚动时停在窗口顶上。一侧没有每次都启动的实验写成“A 0/3 次启动 → B 3/3 次启动”，它的其他读数不比较。正确性未通过的开关在各块末尾。页面上的百分比都写成改善：正数是变好（更快、更省、更大），数值本身的变化在完整结果里。
- **显存与容量**：能否启动（只列至少一侧没有每次都启动的），KV 容量（token）、显存（GiB，runtime 预留与有变化的峰值，右边写出少或多多少 GiB）与主机内存（最大常驻内存，单独一个刻度），都是 A 与 B 的成对横条。一侧没有每次都启动时，它的显存与容量读数是启动失败留下的，不画，只写一句。
- **投机解码：草稿数**：有投机解码的实验、且一个模型至少有两个草稿数时出现。`results.json` 记下每侧服务实际用的草稿数（`a.drafts`、`b.drafts`，由负载的命令模板、实验与矩阵的变量和两侧的参数得出）。每个模型一组，横轴是草稿数，每条线是其余设置相同的一种配置，线型与点的形状各不相同（下面有图例），重合的线写明。开关改变草稿数时（B 投机、A 不投机）一条线连起 A 与 B，“不投机”的点是 A；草稿数固定、只改环境变量时（T58、T78）A 与 B 各一条线，A 是灰色。上图生成 tok/s（数值跨度大时用对数刻度），下图草稿接受率（黑色）；展开“数字”看表格。
- **细节**（可以展开）：完整结果（每个实验的设置、正确性、规则、每个指标的 A 与 B 的中位数、范围与次数、改善与数值变化、噪声底及其来源、判定；规则用文字写出、原样的规则在下面一行；可以筛选；手机上每行竖排）、只记录的测量、合并运行的每一轮（含单项收益之和，两者不同说明收益不能相加）、`best.env` 的内容与复制按钮、没有测量的实验与原因以及需要人工读的部分、判定规则、最后是机器（先确认功率上限、时钟、PCIe 宽度与“开始时卡上的其他进程”：不同功率上限或不同卡上的数字不能比较）。

页面的代码在 `fork/card/src/surogate_card/results_page/`（`view.py` 决定页面说什么，`charts.py` 画图，`sections.py` 按阅读顺序拼出各节，`page.css` 与 `page.js`）。`fork/card/tests/page_fixtures.py` 生成各种状态的合成 `results.json`（约 60 个实验、80 行、被中断、什么都没超出噪声、空的）；`python3 -B fork/card/tests/page_fixtures.py <目录>` 把它们和页面写到一个目录里，改页面时可以在浏览器里看。

判定规则：B 相对 A 的变化不超过噪声底时是“未定”；超过时，只有 B 的每一次都好于（差于）A 的每一次才是“更好”（“更差”），否则仍是“未定”。噪声底取最小噪声（默认 1%，确定性的计数如 KV 容量为 0）、A/A 两半中位数的相对差、两半各自相对范围的一半中的最大者。噪声内的差异从不算收益。

`best.env` 只导出在这张卡上证明了逐位相同、更快、并在合并运行中再次确认的开关。`best.env` 对所有负载都生效，所以只要本次选中的实验里有一个只打开这个开关（或其中一部分）的实验没通过正确性、没测完、输出与 A 不同、属于容差或结果不同类、有失败的运行、被否定规则否定，或者任何速度、显存、容量指标超出噪声地变差（开关自己的实验也算，例如显存峰值变大），这个开关就不导出；`best.env` 的注释与页面写明是哪个实验、什么原因。因为缺少输入、构建或只能手动而没跑的同开关实验不算反证，只在注释里列出。另外，默认已开启且被确认的开关（例如 T13）写成注释；结果相同、只省显存或增大容量的开关也写成注释，不导出。用法：`set -a; . build/card/run/best.env; set +a`，再启动训练或服务。`results.json` 有页面上的全部数字和每次运行的目录（`runs/` 下有每次运行的完整日志）。

## 卡用得多满

每次运行（快速与完整会话都一样，续跑时旧的运行目录照样读）都在后台采样卡的计数器，结果页面“卡用得多满”一节按负载与两侧回答：卡是不是在等主机、显存带宽是不是限制、到没到功率上限、显存空着多少、PCIe 忙不忙，以及下一步该试哪个开关或设置。规则与阈值写在 `fork/card/src/surogate_card/utilization.py` 开头，由 `fork/card/tests/test_utilization.py` 检查；数据不够得出结论时写“不能判断”，没有一条规则成立时写“没有结论”。dry-run 的这一节标“合成”。

- 采样：`nvidia-smi --query-gpu=… -lms 500`（原来的显存、SM 时钟、功率、温度四列不变，后面加上这台机器的 nvidia-smi 接受的字段：时间戳、utilization.gpu、utilization.memory、enforced.power.limit、clocks.max.sm、memory.total、三个降频原因、PCIe 代数与宽度；每个会话第一次运行前逐个探测，不接受的字段不采，列名写在每个运行目录的 `gpu-fields.txt`），以及 `nvidia-smi dmon -s t -d 1`（PCIe 收发 MB/s，写进 `pcie.txt`）。代价（估计，没有量过）：原来就有的那个 nvidia-smi 进程每 0.5 s 一次查询从 4 个字段变成最多 16 个，另加一个每秒查询一次的 dmon 进程，以及每个 `fork/dev card` 进程一次 12 个单字段的探测；都是主机 CPU 上的驱动调用，卡上没有工作，A/B 两侧在同一个采样下运行。它会不会拖慢主机受限的行（1 用户解码、GRPO）由目录表的 `CARD-counters` 条目在卡上量。`fork/dev card run --counters base` 恢复原来的采样（四个字段，没有 dmon，不探测；页面这一节就只能从这四个字段回答功率与显存的问题），默认 `full`；每次运行的 `run.json` 与会话记录写明用的是哪一种。
- 计数器的意思：utilization.gpu 是采样周期（按型号 1/6 s 到 1 s）里至少有一个 kernel 在跑的时间比例，100% 不说明 SM 用满，`1 − utilization.gpu` 是“卡上没有任何 kernel”的粗估；utilization.memory 是显存在读写的时间比例，不是带宽占用，所以它低（< 30%）能说明带宽不是限制，高不能说明是；功率与 `sw_power_cap` 说明驱动是否为了功率上限降频；显存峰值对总量给出空着多少；PCIe 对链路的原始速率（Gen5 x16 单向约 63 GB/s）。
- 窗口：服务只取客户端运行期间的采样；训练取显存到峰值的 90% 之后、最后一次有 kernel 之前的采样，启动与收尾不算。
- nsys（可选，只给快速会话的 ALL-* 行）：`fork/dev card run --quick --profile timeline` 在每行测完速度之后，每侧再跑一次 nsys（只追踪 CUDA；训练行 `nsys profile --delay 120 --duration 20`，服务行 `nsys launch` 启动服务、客户端前后 `nsys start` 与 `nsys stop`），从 `nsys stats --report cuda_gpu_trace` 算出第一个到最后一个 kernel 之间没有 kernel 的时间比例、只有复制的时间、kernel 之间空隙的中位数与最大值、1 ms 以上的长空隙（主机在做别的事）与 10 µs 以下的短空隙（启动开销）各占空闲的多少。`--profile metrics` 另加 nsys 的 GPU 指标采样（`--gpu-metrics-devices`），从导出的 sqlite 读 DRAM 读写带宽占峰值的比例（只平均卡上有 kernel 的采样，即同一时刻 GR Active、没有它时 SMs Active 大于 0 的采样；没有 kernel 的时间 DRAM 为 0，算进去会把带宽已满的解码行压到阈值以下；没有这两个指标时退回整个窗口的平均并在页面上注明）：≥ 70% 是“带宽已满，更多忙碌的 SM 帮不上”，< 40% 是否。profile 运行另算，不进速度与显存的结果；没有 nsys 时这一步跳过。延迟与时长可以在目录表的 `[defaults] profile = { delay_s, duration_s }` 或负载的 `profile` 中改。这些 nsys 的用法只在假的可执行文件上测过，没有在显卡上运行过。
- 阈值：没有 kernel 的时间 ≥ 20% 为“是”、< 5% 为“否”，中间为“部分”（nvidia-smi 窗口内少于 6 个采样时不判断）；`sw_power_cap` 出现在 ≥ 20% 的采样或功率中位数 ≥ 上限的 95% 为“到了”，< 5% 且 < 85% 为“没到”；空着 ≥ 25% 为“很多”；PCIe 最高 ≥ 链路的 70% 为“忙”。下一步的建议按负载的种类（服务、训练、co-located GRPO）给出，例如 GRPO 在等时试 T104、T105、T94，服务在等时试更多并发或 T89，显存空着很多时服务试更多 lane、训练试更大的 batch 或 `recompute: auto`（T93）。

在卡上确认这一节的做法是目录表的 `CARD-util` 条目（手动）：`fork/dev card run --quick --inputs card-inputs.toml --profile metrics --out build/card/quick-util`。采样本身的代价由 `CARD-counters` 条目（手动）量：同一个快速行用 `--counters base` 与 `--counters full` 各跑一次。

## 目录表

[fork/card/experiments.toml](../card/experiments.toml) 开头的注释列出全部字段。要点：

- `[[experiment]]` 的 `mode` 是 `ab`（A/B）、`record`（只记录一次运行）或 `manual`（写明原因，只出现在“没有测量的”里）。`class` 是 `identical`、`tolerance` 或 `different`。
- `a`、`b` 是两侧的设置：`env`、追加的命令行参数 `args`、训练配置的顶层键 `set`、换模型的 `model`。A 是对照组；只有 A 为默认设置、B 只改环境变量的开关才可能进入 `best.env`。
- `primary` 是主指标；`expect` 与 `refute` 是按中位数写的规则（`min_ratio`、`max_ratio`、`min_delta`、`max_delta`、`b_min`、`b_max`、`verdict`）；`pass`、`refute_text`、`reads_text` 是给人看的判据。
- `matrix = { 轴 = [值] }` 展开成每个组合一条（`id_format` 给出 id），轴的值替换条目中所有的 `{轴}`。
- `[workload.<名字>]` 是一种运行方式：`command`（一条命令）或 `serve`（起服务、等 `/health`、跑客户端、停服务），指标由读取器从日志中取出（`regex`、`json`、`jsonl`、`train_log`、`gpu`、`run`）。

新的改动只加一条 `[[experiment]]`（需要新的运行方式时加一个 workload；新的工具要在 `fake.py` 里有一个假的版本，dry-run 才有数字），不改代码。`fork/dev test card` 检查目录表能加载、`performance.md` 表中 T13 起的每个 topic 都有条目、ledger 中开关一栏写了变量名的每个 topic 都有条目（例外列在 `fork/card/tests/test_card.py` 的 `SWITCH_TOPICS_WITHOUT_EXPERIMENT` 中，各带理由：现在是 T2、T24、T26）、改变训练结果的开关（T38、T70、T71、T75）的条目都是 `different` 类、上面“第一次会话”的表与优先级 1 的条目及其顺序一致、目录表里写的每个开关名都能在代码里找到、每个 ctest 检查都拒绝跳过的测试（fork 的 ctest 条目没有卡或 fixture 时返回 77，ctest 把它算作通过）与没找到测试的输出、读评估 loss 的条目的训练配置有评估集（蒸馏默认不切分评估集，要写 `validation_datasets`）、只靠否定规则判断的接受率有方向并且由证实规则把关（T42-mtp）。

训练质量的开关（T38 的 8-bit 状态、T70 的随机舍入、T71 的尾桶 KL、T75 的逐 rollout 排除）是 `different` 类，永远不进入 `best.env`。长的质量运行是成对的 `record`（每种设置一条，基线一条跑两次给出运行间的差），页面列出最后 200 步 loss 的中位数或最后一次评估的 loss，曲线在各运行目录的 `train-log.json`；结论由所有者按条目的判据判断。尾桶 KL 是 K+1 个结果上的精确 KL，是全词表 KL 的下界，不是完整的 KL。
