# Fork 维护入口

本仓库 `CatMeow-233/surogate` 是 [invergent-ai/surogate](https://github.com/invergent-ai/surogate) 的 fork。上游代码保持原有目录布局；fork 自有内容集中在 `fork/` 下，对上游文件的每一处修改都登记在 [patches/ledger.toml](patches/ledger.toml) 中。开发准则见 [AGENTS.md](../AGENTS.md)。

第一次在本地使用时运行 `fork/dev setup`（配置上游远程和合并选项，并打印需要在 GitHub 上完成的设置），再按下文“首次准备环境”创建 Python 环境，之后从 `fork/dev help` 开始。

## 常用命令

所有维护操作都通过 `fork/dev` 完成；它会先打印底层命令再执行，可以在任意目录下运行，参数中的相对路径相对于当前目录。

| 要做的事 | 命令 |
|---|---|
| 查看全部命令和产物 | `fork/dev help` |
| 提交前检查 | `fork/dev map`（重新生成地图和 ledger 表格），然后 `fork/dev check`（ledger、地图、文档链接和 make 目标） |
| 构建训练扩展或服务引擎 | `fork/dev build train`、`fork/dev build serve` |
| 测试 | `fork/dev test cpu`、`patches`、`experimental`、`tlc`、`bilingual`、`corpora`、`tokstudy`、`tools`、`card`、`openmp` 不需要 GPU；`native`、`gpu` 在 GPU 主机上运行。各自的内容和所需环境见 [测试命令](docs/build-and-release.md#测试命令) |
| 从检出目录运行实验训练器 | `fork/dev exp-train <配置>` |
| 发布实验版本 | 按 [发布实验版本](docs/build-and-release.md#发布实验版本) 的清单操作 |
| 发布原生 wheel（RTX 50 系列） | 在 GitHub 上手动运行：Actions → Native Wheel Release → Run workflow，选 `main` 并勾选 `publish`；推送不会发布。见 [发布原生版本](docs/build-and-release.md#发布原生版本) |
| 在 RTX 5090 上先看全部开关一起的总效果（估计：每行第一轮约 8.5 小时，加上加测的轮次平均约 10 小时，不含二分；不通过的行自动二分） | `fork/dev card run --quick`，见 [docs/card.md 的快速路径](docs/card.md#快速路径全部开关一起打开) |
| 在 RTX 5090 上跑全部卡上检查，得到结果页面与 `best.env` | `fork/dev card run`，见 [docs/card.md](docs/card.md) |
| 同步上游（每周一次） | `fork/dev sync --dry-run` 查看报告，`fork/dev sync` 合并并开 PR，见 [docs/sync.md](docs/sync.md) |

每条命令对应的产物、构建目录和发布方式见 [docs/build-and-release.md](docs/build-and-release.md)。fork CI（`.github/workflows/fork-ci.yml`）在每次推送时运行同样的 `fork/dev` 命令。

## 首次准备环境

各环境的用途：

| 环境 | 用途 |
|---|---|
| `fork/.venv-experimental` | 实验训练器 `fork/experimental`（不含原生扩展），由 `fork/dev test experimental` 和 `fork/dev exp-train` 自己创建，只需要 uv；TLC 的纯 PyTorch 原型 `fork/tlc/prototypes`（不打包）也可以在这里运行 |
| `fork/.venv-tlc` | GPU 主机上的 TLC 包 `fork/tlc`：以 editable 方式装入，需要原生训练器，见 [tlc/docs/runbook.md 的 G0](tlc/docs/runbook.md#g0-环境)；GPU 主机上的 TLC 原型（运行手册 G1 的 goldens）也在这里运行 |
| `fork/.venv-bilingual` | 双语独立专家包 `fork/bilingual`（纯 PyTorch，不用原生训练器）的全部包命令（`python -m surogate_bilingual …`，生成数据、训练、评测）都在这里运行：torch、`fork/bilingual/requirements-gpu.txt`，再以 editable 方式装入本包。GPU 主机装 CUDA 版 torch，见 [bilingual/docs/runbook.md 的 G0](bilingual/docs/runbook.md#g0-环境与-gpu-不变量)；只有 CPU 的机器装 CPU 版 torch，见 [bilingual/README.md 的“环境”](bilingual/README.md#环境) |
| `fork/.venv-corpora` | 语料适配器包 `fork/corpora` 的全部包命令（`python -m surogate_corpora …`：按固定 revision 从 Hugging Face Hub 按 HTTP Range 读取 UltraData 与 UN PC 的 row group、过滤并导出为各项目的语料格式）：Python 3.12、`fork/corpora/requirements.txt`（pyarrow），再以 editable 方式装入本包，见 [corpora/README.md 的“环境”](corpora/README.md#环境)；备料在 owner 主机上运行，需要网络 |
| `fork/.venv-tokstudy` | 分词器研究包 `fork/tokstudy` 的全部包命令（`python -m surogate_tokstudy …`）：torch（GPU 主机装 sm_120 的 CUDA 版，只有 CPU 的机器装 CPU 版）、`fork/tokstudy/requirements-gpu.txt`，再以 editable 方式装入本包与 `fork/tlc`、`fork/bilingual`（`--no-deps`），见 [tokstudy/README.md 的“环境”](tokstudy/README.md#环境) |
| 仓库根目录的 `.venv`（或 `FORK_PY`） | 其余 Python 命令：`fork/dev test cpu`、`fork/dev test patches`、`fork/dev test tlc`、`fork/dev test bilingual`、`fork/dev test corpora`、`fork/dev test tokstudy`、`fork/dev test tools`、同步的检查步骤；都需要 `fork/tools/requirements-cpu-lane.txt` 中的 pytest 和 pytest-timeout（`corpora` 用到的 pyarrow 由其中的 `datasets` 带入）。TLC、双语、语料适配器与分词器研究包的 CPU 测试只从检出目录导入 `fork/tlc/src`、`fork/bilingual/src`、`fork/corpora/src`、`fork/tokstudy/src`，不在这里安装这些包，也不需要原生扩展；这些包的命令不在这里运行（AGENTS.md 第 4 条） |

- GPU 主机：按上游 [README.md](../README.md) 中 “For development” 的步骤创建 `.venv`（`uv venv --python 3.12`，然后 `uv pip install -e .`，会完整构建原生扩展）。之后修改训练侧 C++ 时用 `fork/dev build train`，它只重建 `_surogate` 并把 `.so` 复制进 `.venv`。
- 只用 CPU：与 fork CI 相同，不构建原生扩展。无法访问 download.pytorch.org 时改装 PyPI 的 `torch==2.11.0`，并在运行 `fork/dev test experimental` 时设置 `FORK_TORCH_INDEX=pypi`。

```bash
python3.12 -m venv .venv
.venv/bin/pip install 'torch==2.11.0+cpu' --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r fork/tools/requirements-cpu-lane.txt
```

### 全新 Ubuntu 主机（RTX 5090）

Ubuntu 24.04、一张 RTX 5090，从零到 `fork/dev card run --quick`。这些步骤是从构建脚本与文档整理的，没有在一台全新的 GPU 主机上从头走过一遍。

0. 取代码：`git clone https://github.com/CatMeow-233/surogate && cd surogate`。下面的命令都在这个检出的根目录里运行。
1. 驱动与 CUDA：NVIDIA 驱动 580 或更新（CUDA 13 需要），从 NVIDIA 的 apt 源装 CUDA Toolkit 13.x 与 cuDNN 9（`cuda-toolkit-13-1`、`cudnn9-cuda-13`；发布的 wheel 用 `nvidia/cuda:13.1.1-cudnn-devel-ubuntu24.04` 构建）。apt 装的 toolkit 在 `/usr/local/cuda-13.1/bin`（`/usr/local/cuda` 指向它），不在 PATH 上：先 `export PATH=/usr/local/cuda/bin:$PATH`（写进 `~/.bashrc`）。`nvidia-smi` 能看到卡，`nvcc --version` 是 13.x。
2. 系统包（与 [native/release/build-wheel.sh](native/release/build-wheel.sh) 相同；服务引擎的配置要 cargo、ICU 与 cuDNN，缺一个 cmake 就停）：
   ```bash
   sudo apt-get install -y git wget curl build-essential cmake ninja-build python3-dev ccache zstd \
     libopenmpi-dev libdw-dev libelf-dev libicu-dev patch libnccl2 libnccl-dev g++-13 pkg-config \
     libcurl4-openssl-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev libswresample-dev libnuma-dev
   curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.90.0
   curl -LsSf https://astral.sh/uv/install.sh | sh
   . "$HOME/.cargo/env"                                   # cargo 在 ~/.cargo/bin
   export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"  # uv 在 ~/.local/bin；或者开一个新的 shell
   ```
3. `.venv` 与训练扩展：`uv venv --python 3.12`，然后 `CUDAARCHS=120a uv pip install -e .`（`CUDAARCHS` 只决定训练扩展的架构；同一次安装里的服务引擎仍按 `89;90a;120a` 编），再 `uv pip install pytest aiohttp`（卡上的 pytest 检查与 HTTP 客户端要它们）。
4. 服务引擎：`make serve-build SERVE_CUDA_ARCHS=120a`（默认 `89;90a;120a`），再 `make serve-test-build`（ctest 条目与 bench）。`fork/dev build train` 以后只在改了训练侧 C++ 时用。
5. 先在这台机器上跑 `fork/dev card run --dry-run --ids T31-0.6b-bf16`（几分钟，假的可执行文件）确认命令本身能跑，然后 `sudo mkdir -p /models && sudo chown "$USER" /models`（输入的默认位置），按 [docs/card.md 的“输入从哪里来”](docs/card.md#输入从哪里来) 准备输入（下载命令是 `.venv/bin/hf`），`fork/dev card list --quick --inputs card-inputs.toml` 看缺什么，最后 `nohup fork/dev card run --quick --inputs card-inputs.toml --budget 11h > card-quick.log 2>&1 &`（`nohup` 让它在退出 ssh 之后继续运行；也可以在 tmux 里不带 `nohup` 运行）。

磁盘与时间：只编 120a 的一次服务引擎构建在这里是 4.0 GB（`csrc/build-serve` 之外，editable 安装在 `build/` 下还有一份训练构建，`make serve-build` 是第二份引擎构建）；快速路径与优先级 1 的输入估计 60 GB 以上，加上 Hub 模型（Qwen3-8B 约 16 GB）与转换出的 `.sinfer`。全部构建要几个小时，这里没有在 GPU 主机上计时。主机内存少于约 100 GiB 时，Qwen3-8B 全参 cpu_training 的行会被跳过（docs/card.md 的“前提”）。

## 代码在哪里

| 领域 | 原生代码（C++/CUDA） | Python | 入口 |
|---|---|---|---|
| 训练 | `csrc/src/{runtime,kernels,recipes,utilities,config,shims}`，绑定 `csrc/src/binding/binding.cpp` 与 `csrc/src/binding/py_train.cpp` | `surogate/{train,dsl,core,grpo,dpo,distill}` | 扩展模块 `_surogate`：`csrc/src/binding/binding.cpp` 中的 `NB_MODULE(_surogate, m)` |
| 服务 | `csrc/src/serve`（CMake 中是 `csrc/CMakeLists.txt` 里 `if(SUROGATE_BUILD_SERVE)` 开始的段落），绑定 `csrc/src/binding/py_serve*.cpp` | `surogate/serve` | 扩展模块 `_surogate_serve`：`csrc/src/binding/py_serve.cpp` 中的 `NB_MODULE(_surogate_serve, m)`；引擎可执行文件见 [maps/native.md](docs/maps/native.md) 的“产物入口” |
| 共享 | `csrc/src/tokenizer`（训练与服务各编译一次），`csrc/src/serve/core/unified_memory.h`（训练侧也包含它，文件列表见 [maps/native.md](docs/maps/native.md) 的“接缝”） | | |
| 命令行 | | `surogate/cli` | 命令 `surogate` = `surogate.cli.main:cli_main`（根目录 `pyproject.toml` 的 `[project]` 表中的 `scripts`），子命令表 `COMMAND_MAPPING` 在 `surogate/cli/main.py` |
| fork：Python 补丁调用的代码 | | `surogate/_fork`（随原生 wheel 发布） | 由 `surogate/grpo/trainer.py`（ledger T6、T7、T10）、`surogate/train/trainer.py`（T10、T50）、`surogate/grpo/shared_model.py`（T11、T28）、`surogate/grpo/decode_scheduler.py`（T12）和 `surogate/core/config/sft_config.py`（T70）和 `surogate/grpo/orchestrator/{buffer,grpo_orch}.py`（T75）在函数内导入；唯一的例外是 `surogate/dsl/models/__init__.py`（T74）在模块顶层导入 `surogate._fork.models`，因为 `@nn.hf_config` 的注册必须在导入时完成 |
| fork：原生代码 | `fork/native`：CMake 挂接、头文件、C++ 测试，以及上游代码调用、编译进 `surogate-common`（随原生 wheel 发布）的源文件 `fork/native/src`（ledger T3、T14、T15、T21、T24、T34–T37、T38）和编译进服务引擎 `sinfer_ops` 的 `fork/native/serve`（ledger T16、T46）；服务端的 T42（采样 FP32 归一化）与 T43（语法掩码准备）只有头文件，在 `fork/native/include/surogate_fork` | | `csrc/CMakeLists.txt` 中紧跟 `surogate-common` 的 `target_link_libraries` 之后的两行挂接点，见 [native/README.md](native/README.md) |
| TLC 实验 | 无 | 独立 fork 包 `fork/tlc`：代码 `fork/tlc/src/surogate_tlc`，测试 `fork/tlc/tests/cpu` 与 `fork/tlc/tests/gpu`，纯 PyTorch 原型 `fork/tlc/prototypes`（不打包），打包 `fork/tlc/pyproject.toml`（不发布，也不进原生 wheel） | editable 安装进 `fork/.venv-tlc` 后运行 `python -m surogate_tlc <命令>`（模型目录、训练与评测）和 `python -m surogate_tlc.data.<工具>`（数据），运行配置为 `fork/tlc/examples/p0.yaml`；CPU 测试 `fork/dev test tlc`；说明见 [tlc/README.md](tlc/README.md)，GPU 运行手册见 [tlc/docs/runbook.md](tlc/docs/runbook.md) |
| 双语独立专家实验 | 无 | 独立的纯 PyTorch 包 `fork/bilingual`：代码 `fork/bilingual/src/surogate_bilingual`，CPU 测试 `fork/bilingual/tests/cpu`，GPU 测试 `fork/bilingual/tests/gpu`（运行手册 G0 第 3 步），owner 的 v1.0 代码原样存放在 `fork/bilingual/reference`（不打包、不被导入），打包 `fork/bilingual/pyproject.toml`（不发布，也不进任何 wheel）；不使用原生训练器（决定 B-D1） | editable 安装进 `fork/.venv-bilingual` 后运行 `python -m surogate_bilingual <命令>`；CPU 测试 `fork/dev test bilingual`；说明见 [bilingual/README.md](bilingual/README.md)，决定与数据契约见 [bilingual/docs/spec.md](bilingual/docs/spec.md) |
| 语料适配器 | 无 | 独立的叶子数据包 `fork/corpora`：代码 `fork/corpora/src/surogate_corpora`，CPU 测试 `fork/corpora/tests/cpu`，打包 `fork/corpora/pyproject.toml`（不发布，也不进任何 wheel）；不导入任何项目，项目也不导入它，数据只经它写出的文件（JSONL、spec 片段、provenance）流向项目 | editable 安装进 `fork/.venv-corpora` 后运行 `python -m surogate_corpora <命令>`；CPU 测试 `fork/dev test corpora`；说明见 [corpora/README.md](corpora/README.md) |
| 分词器研究 | 无 | 独立的纯 PyTorch 研究包 `fork/tokstudy`：代码 `fork/tokstudy/src/surogate_tokstudy`，CPU 测试 `fork/tokstudy/tests/cpu`，打包 `fork/tokstudy/pyproject.toml`（不发布，也不进任何 wheel）；导入 TLC 的语料读取器 `surogate_tlc.data.corpus`、双语的文档与 manifest 读取器 `surogate_bilingual.data.docs`、`surogate_bilingual.data.manifest`，以及双语模型 `surogate_bilingual.model.lm.RoutedLM`（经 `forward_hidden`/`logits` 训练它，并用它的 `config` 档位），完整的表见 [tokstudy/README.md 的“导入边界”](tokstudy/README.md#导入边界)：改动这些模块的人要跑 `fork/dev test tokstudy`；两个项目都不导入它 | editable 安装进 `fork/.venv-tokstudy` 后运行 `python -m surogate_tokstudy <命令>`；CPU 测试 `fork/dev test tokstudy`；说明见 [tokstudy/README.md](tokstudy/README.md) |
| 实验训练 | 无 | 独立项目 `fork/experimental`：代码 `fork/experimental/src/surogate/experimental`，测试 `fork/experimental/tests`，文档 `fork/experimental/docs`，示例 `fork/experimental/examples`，打包 `fork/experimental/pyproject.toml` 与 `fork/experimental/build_release.py` | `python -m surogate.experimental.train` 或脚本 `surogate-experimental-train`（`fork/experimental/pyproject.toml` 的 `[project.scripts]`）；从检出目录运行用 `fork/dev exp-train`；发布工作流 `.github/workflows/experimental-release.yml` |

更细的位置由 `fork/tools/gen_maps.py` 从当前代码生成：

- [maps/python.md](docs/maps/python.md)：各子包的文件数与作用、命令行子命令到模块的对应、`python -m` 入口、子包之间的导入关系、动态导入、依赖目录深度的路径。
- [maps/native.md](docs/maps/native.md)：`csrc/src` 各目录属于哪个引擎、全部 CMake 目标及其 `OUTPUT_NAME` 和所在文件、头文件根目录、训练与服务之间的接缝、一个服务模型目标分布的 8 处位置。
- [maps/tests.md](docs/maps/tests.md)：三棵测试树、pytest 标记、`tests/` 各目录的测试文件数与 GPU/slow 标记、`csrc/src/testing/serve` 中的 Python 文件。
- [maps/docs.md](docs/maps/docs.md)：每个 markdown 文件的分类。

地图记录有什么、在哪里（文件、导入、入口、标记、CMake 目标、分类），不含行号和行数，所以大多数只改函数体或注释的编辑不会让它们过期；新增、删除或移动文件，增删导入、`__main__` 入口、命令行子命令、按 `__file__` 定位目录的代码、pytest 标记或 CMake 目标，以及修改 ledger，都可能让它们过期，因此提交前照常运行 `fork/dev map`，过期的地图文件会让 `fork/dev check` 失败。同步时刷新提交会自动重新生成它们。

上游新增 `surogate/` 或 `csrc/src` 下的顶层目录、或新增无法归类的 markdown 文件时，`fork/dev check` 会失败，提示在 `fork/tools/gen_maps.py` 的分类表中补一条规则；脚本按固定路径读取的上游文件（例如 `surogate/cli/main.py`、`csrc/CMakeLists.txt`）被移动或删除时，它同样失败并提示修改脚本中的路径。

## 文档分类

仓库中的 markdown 文件分为四类（逐个文件的归类见 [maps/docs.md](docs/maps/docs.md)）：

- **U 上游用户与开发者文档**：`README.md`、`docs/` 下的指南与参考（目录页 `docs/index.md`）、`examples/` 的说明。fork 不修改它们。
- **N 上游工程笔记**：开发日志、跟踪清单、设计稿和测量记录，例如 `csrc/src/serve/PATCHES.md`、`surogate/serve/BENCHMARKS.md`。原先在仓库根目录的笔记已原样移到 `docs/upstream-notes/`，见 [其说明](../docs/upstream-notes/README.md)。
- **P 来源与授权说明**：vendored 代码和 NOTICE 文件，不移动、不修改。
- **F fork 自有文档**：`fork/` 下的文档、`AGENTS.md`、`docs/experimental/training.md`（指向新位置的跳转页）和 `docs/upstream-notes/README.md`。

`fork/tools/check_doc_links.py` 对 F 类文档做严格检查：链接、反引号中的仓库路径和代码块中的路径都必须存在。其他文档只在出现 [doc_links_baseline.txt](tools/doc_links_baseline.txt) 之外的新失效链接时失败；上游已有的失效链接记录在 [docs/upstream-errata.md](docs/upstream-errata.md)。

fork 文档引用上游代码时写文件和符号名（函数、CMake 目标或 `if()` 段落、配置表），不写行号：上游的每次修改都会让行号漂移，而检查只能确认文件存在。确实需要行号的文档（例如 [upstream-errata.md](docs/upstream-errata.md)）要写明行号对应的上游提交。

## Fork 改了什么

`git diff -M --name-status $(git merge-base HEAD upstream/main) HEAD` 中的每一条都必须能在 ledger 中找到：

- **A（新增）**：fork 自有路径，列在 `[owned]` 中（`fork/` 及少数必须放在其他位置的 fork 文件）。
- **M（修改上游文件）**：归属某个 `[[topic]]`（编号 T1、T2……，现有的 topic 见 [patches/README.md](patches/README.md)），每个 topic 记录提交、开关、涉及文件、测试和冲突历史。
- **D（删除）/ R（重命名）**：分别列在 `[[deletion]]` 与 `[[relocation]]` 中；重命名必须是 100% 相似度。

ledger 的表格形式见 [patches/README.md](patches/README.md)（由 ledger 生成）。检查命令（只用标准库，比较 merge base 与工作区，已暂存和未暂存的改动都算，未跟踪的文件在 `git add` 之前不计；`fork/dev check` 会运行它）：

```bash
python3 -I fork/tools/check_divergence.py --strict
```

未登记的改动会使其以退出码 1 失败并列出路径；`--strict` 还会报告过期条目（topic 文件已与上游一致、登记路径已不存在等）。实现见 [tools/check_divergence.py](tools/check_divergence.py)。

GRPO 补丁（T6–T8、T11、T12、T28）和 T10 的 dispatch-PP 拒绝调用的 fork 代码位于 `surogate/_fork`，上游文件中只保留调用它的几行；T3 同样如此，MoE 基础专家权重梯度的计算位于 `fork/native/src/moe_weight_grad.cpp`，`csrc/src/runtime/ops/moe_grouped_gemm.cpp` 的 `backward_moe_base_weights()` 只调用它；T21 的 `cpu_training` AdamW 矩的布局、checkpoint 容器与加载检查位于 `fork/native/src/cpu_adamw_checkpoint.cpp`，三个上游文件中只有调用点；T24 的 NVFP4 Four Over Six kernel 位于 `fork/native/src/nvfp4_4o6.cu`，`quant_nvfp4_4o6.cu` 的启动函数只转发给它。T71 的尾桶 KL 每行处理位于 `fork/native/src/kd_tail_bucket.cu`，`fused_lm_head_loss.cpp` 只调用它。GRPO 补丁的 CPU 测试位于 `fork/patches/tests/grpo`，T3、T5、T10（tied 的 LM head 在全量训练时共用 embedding）和 T29（原生 GRPO SharedServer 睡眠前释放保留的 KV）的源码 pin、T10 dispatch-PP 拒绝的测试、T21 的源码 pin 与主机检查（构建 `fork/native/tests/host` 中的程序，需要 CUDA 工具包，没有时跳过）、T22（cuDNN 注意力使用 op 的 softmax_scale）的源码 pin 与其 GPU 检查用的转储比较脚本 `t22_attention_dump_check.py`、T23 的两个 CPU 探针（`test_cross_entropy_row_offsets.py` 与 `test_fp8_quant_grid_stride.py`，把上游 kernel 编译成主机 C++，需要 C++ 编译器，没有时跳过）、T24 的 CPU 模拟、主机检查（构建 `fork/native/tests/host` 中的程序，需要 C++17 编译器，没有时跳过）与源码 pin，T25–T27（GPT-OSS 预量化 LoRA 的专家 dgrad、MoE FP8 权重缓存、FP8 producer 预量化的 amax）从源码截取并编译的探针，以及 T30、T31（回放会重算的 MoE 中间张量不再持久化、回放只运行反向会读的 op）把 fork 头文件编译成主机 C++ 的探针（需要 C++17 编译器，没有时跳过），以及 T34–T37（冻结权重的 FP8 操作数）的决定表、分层缓存计划与截出的上游 kernel 对照（构建 `fork/native/tests/host` 中的程序，需要 C++17 编译器，没有时跳过），以及 T42 与 T43 的主机检查（构建 `fork/native/tests/host` 中的程序；T42 只需要 C++17 编译器，T43 还需要 CUDA 头文件，没有时跳过）与源码 pin ，以及 T70（BF16 master 随机舍入）的主机检查与 T71（蒸馏尾桶 KL）的主机探针位于 `fork/patches/tests/native`，测试都用 `fork/dev test patches` 运行；`tests/` 与上游逐字节一致。

## 文档

- [docs/sync.md](docs/sync.md)：同步上游的步骤、GitHub 设置清单（仓库所有者操作）、按 topic 的冲突处理方法，以及冲突面的测量依据。
- [docs/build-and-release.md](docs/build-and-release.md)：每个产物的构建命令、输出位置和发布工作流，`fork/dev` 的测试命令，版本号和依赖版本固定在哪里，以及发布实验版本的清单。
- [patches/README.md](patches/README.md)：ledger 的表格形式，包括每个 topic 的文件、测试和冲突记录。
- [docs/thor-grpo.md](docs/thor-grpo.md)：owner 的 THOR 工具推理 GRPO 在单张 RTX 5090 上的原生 co-locate 路线（Qwen2 声明 T74、THOR 环境与逐样本排除 T75）：配置、与 THOR 原方法的差异和显卡上的测量。
- [docs/performance.md](docs/performance.md)：fork 的性能改动、测量方法和开关，包括 LoRA 融合输入梯度和 GRPO 周期计时指标。
- [docs/perf-roadmap/README.md](docs/perf-roadmap/README.md)：单张 RTX 5090 的性能路线图（2026 年 10 月无 GPU 的效率研究，train-native、serve、python-rl 三组，各有英文全文）：按收益排序的改进项、先跑的零代码实验、发现的正确性缺陷与已实现的改动在本分支的状态。
- [docs/card.md](docs/card.md)：`fork/dev card`，一次无人值守的 RTX 5090 会话：机器记录、各开关的正确性检查、通过者的速度与显存（A/A 噪声底、ABBA 交替）、合并运行、结果页面与 `best.env`；实验目录表在 [card/experiments.toml](card/experiments.toml)。
- [native/README.md](native/README.md)：fork 原生代码（C++ 与 CMake）的目录、`csrc/CMakeLists.txt` 中两行挂接点的约定，以及 OpenMP 接线测试的运行方法。
- [docs/upstream-errata.md](docs/upstream-errata.md)：上游已知的失效引用、过时配置和测试缺陷；fork 不修改这些上游文件，只记录绕行方法。
- [tlc/README.md](tlc/README.md)：TLC 包的目录、环境、命令行与 P0 的行；[tlc/docs/](tlc/docs/) 中是模型目录与 checkpoint 契约、初始化与 Mamba-2 数值参照（model.md），语料、去污染、合成绑定任务、tokenizer 与数据 shard（data.md），训练驱动与评测（training.md），RTX 5090 运行手册与 GPU 预算（runbook.md），以及实测记录（measurements.md）。
- [bilingual/README.md](bilingual/README.md)：双语独立专家包的目录、环境、命令行与实现步骤；[bilingual/docs/](bilingual/docs/) 中是决定记录与数据契约（spec.md）、RTX 5090 运行手册（runbook.md）和实测记录（measurements.md）。
- [corpora/README.md](corpora/README.md)：语料适配器包的目录、环境、命令行、固定来源与 profile、导出格式、由几个导出合成项目语料 spec 的 `compose`，以及不提交真实数据的规则。
- [tokstudy/README.md](tokstudy/README.md)：分词器研究包的目录、环境、导入边界、tokenizer 交接（两张表的臂登记在 [tokstudy/arms/](tokstudy/arms/)）与实现步骤的状态；[tokstudy/docs/runbook.md](tokstudy/docs/runbook.md) 是备料、交接与 RTX 5090 上分词器比较的运行手册，[tokstudy/docs/measurements.md](tokstudy/docs/measurements.md) 是实测记录。
- [experimental/README.md](experimental/README.md) 与 [experimental/docs/training.md](experimental/docs/training.md)：实验训练器的安装、配置和发布产物。

## 规则

1. fork 自有文件放在 `fork/` 下，例外只能是 ledger `[owned]` 中列出的路径。
2. 对上游文件的每一处修改都属于一个 ledger topic；新增或删除修改时在同一个提交里更新 ledger。提交前运行 `fork/dev map` 和 `fork/dev check`。
3. 同步上游只用 `fork/dev sync`：merge，不 rebase，也不用 GitHub 的 “Sync fork”。
4. 实验代码只在 `fork/` 下的隔离虚拟环境中运行（各环境见上文“首次准备环境”）；只从检出目录导入、不安装任何包的 CPU 测试可以用 `FORK_PY` 指定的解释器（默认根目录的 `.venv`）。不要在仓库根目录执行 `uv run` 或 `uv sync`。
5. 提交、推送和 Release 只面向 `CatMeow-233/surogate`，不向上游推送或创建 PR。
