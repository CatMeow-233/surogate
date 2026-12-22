# 卡上实验：`fork/dev card`

一条命令把一次无人值守的 RTX 5090 会话变成结论：先记录机器，再跑每个开关的正确性检查，只对通过的开关测速度与显存，最后写出 `results.json`、一个结果页面和 `best.env`。代码在 [fork/card](../card/README.md)，实验目录表是 [fork/card/experiments.toml](../card/experiments.toml)。

这份说明与命令本身都没有在显卡上运行过：命令只在本仓库的 CPU 机器上用假的可执行文件（dry-run）端到端测试过。下面所有的时长都是按目录表中 `est_s` 的估计，不是测量。

## 前提

- 一台有 RTX 5090 的主机，卡尽量空闲：命令在开始时和每次运行前记录卡上的其他进程，有其他进程时那次运行在页面上标为“卡上有其他进程”，但不会等待。
- 服务实验：`fork/dev build serve`（服务引擎），以及 `make serve-test-build`（`csrc/build-serve`，ctest 条目与 bench 程序所在的目录）。训练实验：按 [fork/README.md 的“首次准备环境”](../README.md#首次准备环境) 在 GPU 主机上建好的 `.venv`，其中有 `surogate` 命令。HTTP 客户端 `serve_http_bench` 需要 `aiohttp`（[surogate/serve/tools/bench/requirements.txt](../../surogate/serve/tools/bench/requirements.txt)）。实验训练器的几条需要 `fork/.venv-experimental` 的 CUDA 版 torch，命令自动带 `FORK_TORCH_INDEX=pypi`（见 [performance.md 的 R1 第 0 步](performance.md#融合的随机舍入更新optimizer_kernels-tritonpython-rl-r1)）。
- `python3` 3.11 或更新（只用标准库），`nvidia-smi`。`deviceQuery`、`nvbandwidth`、`nvcc` 有就用，没有就记为缺少。
- 本地模型与配置的路径写进一个输入文件（下一节）。Hub 上的模型（Qwen3-0.6B/1.7B/4B/8B、LFM2-8B-A1B、gpt-oss-20b）不需要写，训练时按 Hub 名下载。
- 磁盘：每次运行的日志与输出都在 `--out` 目录下；训练实验默认不存 checkpoint（`save_steps` 设得很大）。
- 想让结果可比，开始前固定功率上限（例如 `sudo nvidia-smi -i 0 -pl 400`，与 `surogate/serve/BENCHMARKS.md` 的 400 W 一致），能锁时钟就锁。命令不改这些设置，只记录它们。

## 输入文件

一个 TOML 文件，键是目录表中 `[input.<id>]` 的 id，值是路径（相对路径相对于这个文件）。`fork/dev card list` 列出每个实验缺什么。例如：

```toml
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

`fork/dev card list` 按目录表的 `est_s` 给出每个实验和合计的小时数（估计）。用当前目录表：优先级 1（默认）约 14 小时，优先级 2 及以下约 48 小时，全部约 370 小时（P0-3 的 72 格 MTP 扫描就占约 100 小时）。会话里实测过的运行时长会替代估计，用来决定下一步是否还放得进时间预算。

## 它怎么跑

1. 记录机器：卡名、UUID、PCI 地址、驱动、功率上限（当前与默认）、SM 与显存时钟、PCIe 代数与宽度、显存、持久模式、卡上的其他进程，以及 `nvcc` 版本、复制引擎数（`deviceQuery`）、检出的提交与未提交的文件数、CPU 与内存。原始输出在 `<out>/machine/`。
2. 按优先级分层，每一层先跑全部正确性检查，再测这一层中通过的开关：
   - 正确性：实验的 ctest 条目等检查命令；每侧一次对照运行（训练实验的基线跑两次，先确认基线自己可复现；不可复现时“逐位相同”改为“在基线两次的差异之内”，这样的开关不进 `best.env`）；然后按类别比较输出：逐位相同（训练的每步 loss 与梯度范数，服务的 `serve_greedy_diff.py` 逐字比较，GGUF 解码的 `ggml_decode_fusion_client.py compare`）、容差内（写明的相对误差），或结果不同（只记录）。还检查 B 侧日志中确认开关生效的文字（例如 `skipped=2`）和不该出现的文字（例如 `is ignored`）。
   - 速度与显存：同一基线配置先做一次 A/A（基线按 A B B A 的顺序测 4 次，分成两个假的一侧）得到噪声底；然后预热，再按 A B B A A B 交替各测 3 次。某一次失败时这一串停下，少于每侧 `--repeats` 次的结果一律是“未定”。
3. 合并运行：所有“逐位相同、主指标是速度且更快、对照组是默认设置”的开关一起打开，在每个受影响的负载上对基线再测一次（正确性与速度都重做），因为收益不能相加。受影响的负载是每个入选开关的负载，加上这些开关（或其中一部分）在别的模型、形状或配方上通过了逐位相同检查的负载；前者要再次更快，后者要保持逐位相同且速度、显存、容量都不变差。某个负载上没有确认时，去掉能解释失败的开关中单项收益最小的那个再测一轮（默认最多两轮）。
4. 写出结果。

记录的指标：训练是训练器 JSON 日志中的 tok/s 与步时间、评估耗时、墙钟、`nvidia-smi` 采样的显存峰值与 SM 时钟；服务是上游闭环客户端 `serve_http_bench` 的生成 tok/s、TTFT p50/p99、请求延迟，启动日志的 KV 容量与 runtime 预留，显存峰值，以及投机解码的草稿接受率（服务的 `--request-log-jsonl` 中 accepted/drafted）。

## 怎么读结果

`<out>/index.html` 是一个单独的文件（不联网，浅色与深色两种配色，右上角可以切换）：

- **机器**：先确认功率上限、时钟、PCIe 宽度与“开始时卡上的其他进程”。不同功率上限或不同卡上的数字不能比较。
- **基线与最佳组合**：合并运行每个负载的基线 A 与全部开关一起的中位数、范围与次数，变化，以及单项收益之和（两者不同正说明收益不能相加），下面是 `best.env` 的内容。
- **每个开关的效果**：每行一个点是 B 相对 A 的中位数变化（已换算成“向右更好”），线是 B 各次的范围，灰带是噪声底。灰色点是“未定”。下面的表列出每个指标的 A、B（中位数 [最小–最大, 次数]）、变化、噪声底及其来源、判定，以及目录表中的判据与规则的结论（证实、否定、未定）。
- **显存与容量**：只看显存峰值、runtime 预留与 KV 容量的那些行。
- **没有测量的**：缺少输入、构建或工具，正确性没通过，只能手动，或时间不够的实验与原因；展开的列表是每个实验需要人工看的部分（nsys 的 kernel 计数、日志中的计数等），本命令不自动判断它们。

判定规则：B 相对 A 的变化不超过噪声底时是“未定”；超过时，只有 B 的每一次都好于（差于）A 的每一次才是“更好”（“更差”），否则仍是“未定”。噪声底取最小噪声（默认 1%，确定性的计数如 KV 容量为 0）、A/A 两半中位数的相对差、两半各自相对范围的一半中的最大者。噪声内的差异从不算收益。

`best.env` 只导出在这张卡上证明了逐位相同、更快、并在合并运行中再次确认的开关。`best.env` 对所有负载都生效，所以只要本次选中的实验里有一个只打开这个开关（或其中一部分）的实验没通过正确性、没测完、输出与 A 不同、属于容差或结果不同类、有失败的运行、被否定规则否定，或者任何速度、显存、容量指标超出噪声地变差（开关自己的实验也算，例如显存峰值变大），这个开关就不导出；`best.env` 的注释与页面写明是哪个实验、什么原因。因为缺少输入、构建或只能手动而没跑的同开关实验不算反证，只在注释里列出。另外，默认已开启且被确认的开关（例如 T13）写成注释；结果相同、只省显存或增大容量的开关也写成注释，不导出。用法：`set -a; . build/card/run/best.env; set +a`，再启动训练或服务。`results.json` 有页面上的全部数字和每次运行的目录（`runs/` 下有每次运行的完整日志）。

## 目录表

[fork/card/experiments.toml](../card/experiments.toml) 开头的注释列出全部字段。要点：

- `[[experiment]]` 的 `mode` 是 `ab`（A/B）、`record`（只记录一次运行）或 `manual`（写明原因，只出现在“没有测量的”里）。`class` 是 `identical`、`tolerance` 或 `different`。
- `a`、`b` 是两侧的设置：`env`、追加的命令行参数 `args`、训练配置的顶层键 `set`、换模型的 `model`。A 是对照组；只有 A 为默认设置、B 只改环境变量的开关才可能进入 `best.env`。
- `primary` 是主指标；`expect` 与 `refute` 是按中位数写的规则（`min_ratio`、`max_ratio`、`min_delta`、`max_delta`、`b_min`、`b_max`、`verdict`）；`pass`、`refute_text`、`reads_text` 是给人看的判据。
- `matrix = { 轴 = [值] }` 展开成每个组合一条（`id_format` 给出 id），轴的值替换条目中所有的 `{轴}`。
- `[workload.<名字>]` 是一种运行方式：`command`（一条命令）或 `serve`（起服务、等 `/health`、跑客户端、停服务），指标由读取器从日志中取出（`regex`、`json`、`jsonl`、`train_log`、`gpu`、`run`）。

新的改动只加一条 `[[experiment]]`（需要新的运行方式时加一个 workload），不改代码。`fork/dev test card` 检查目录表能加载、`performance.md` 中 T13–T68 的每个 topic 都有条目、目录表里写的每个开关名都能在代码里找到。
