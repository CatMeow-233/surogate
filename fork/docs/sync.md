# 同步上游

本文说明如何把上游 `invergent-ai/surogate` 的 `main` 合入本 fork：一次性设置、每次同步做什么、遇到冲突或检查失败时怎么处理，以及这套做法的测量依据。同步由 `fork/tools/sync_upstream.py` 完成，入口是 `fork/dev sync`，可以在仓库内任意目录运行。

## 速查

```bash
fork/dev sync --dry-run    # 只报告，不改动任何东西
fork/dev sync              # 合并到同步分支，归位笔记，刷新 ledger 和地图，检查，推送分支并开 PR
fork/dev sync --continue   # 解决冲突或修复检查失败并提交之后，从归位步骤继续
fork/dev sync --finish     # 同步分支当前提交（即 PR 的 head）上四个必需检查都通过后，把 main 快进到这个提交并推送
```

退出码：0 完成；2 需要手动解决冲突；3 预检失败；4 检查失败；1 其他错误（例如某条 git 命令失败）。

节奏：每周一次。上游最近 30 天有 78 次合入，约每周 18 次；按下文“测量依据”，每周同步预计不会遇到内容冲突。

## 规则

- 只用 merge，不 rebase。`experimental-v0.1.0a1`、`a2`、`a3` 三个 tag 指向 `main` 上的 `5341277f`、`1b61b74f`、`20026e80`，rebase 会让它们脱离 `main` 的历史。合并提交保留上游父提交，下一次同步的 merge base 因此始终准确。
- 不用 GitHub 的 “Sync fork”：它直接更新 `main`，不经过同步分支和 fork CI；有冲突时它只提供丢弃 fork 提交的选项。
- 同步 PR 不用 squash 或 rebase 合并（仓库设置中应关闭这两种方式），否则会丢掉上游父提交。PR 通过检查后用 `fork/dev sync --finish` 快进 `main`。
- 不推送 `v*` 或 `jackalope-v*` tag，不执行 `git push --tags`：这些 tag 会触发上游的发布工作流。fork 的工具获取上游时一律带 `--no-tags`。
- `merge.directoryRenames` 保持未设置（git 默认为 `conflict`）。上游重命名一个目录、而 fork 直接在其中添加过文件时，合并报告 `CONFLICT (file location)` 并停下，而不是悄悄移动 fork 文件。fork 自有的子目录（例如 `surogate/_fork`）git 检测不到，由同步脚本检查，见“目录重命名”。
- `rerere.enabled=true`，`rerere.autoUpdate=false`：git 记住以前的冲突解决方式，再次遇到同样的冲突时写回工作区，但不自动暂存，每次都要人工确认。

## 一次性设置

每个本地克隆运行一次 `fork/dev setup`。它添加 `upstream` 远程（如果没有），把 upstream 的推送地址设为 `DISABLED-see-AGENTS.md`，开启 rerere、关闭 rerere 自动暂存，取消 `merge.directoryRenames`，执行 `git fetch --no-tags upstream main`，最后打印下面的 GitHub 设置清单；`gh` 已登录时还会显示仓库当前的合并设置和工作流状态。

检查本地设置：

```bash
git push --dry-run upstream HEAD            # 必须失败
git config --get rerere.enabled             # true
git config --get rerere.autoUpdate          # false
git config --get merge.directoryRenames     # 无输出
```

### GitHub 设置（仓库所有者操作）

fork 的工具不修改 GitHub 设置，以下各项由仓库所有者完成。

1. 禁用上游的三个发布工作流。它们使用 fork 没有的 Blacksmith runner，并向写死的 `ghcr.io/invergent-ai/surogate` 和上游 Release 发布（详见 [build-and-release.md](build-and-release.md)）。fork 不修改这些工作流文件，所以禁用只能在设置中完成。

   ```bash
   gh workflow disable "Build Wheels" -R CatMeow-233/surogate
   gh workflow disable "Build Docker Images" -R CatMeow-233/surogate
   gh workflow disable "jackalope" -R CatMeow-233/surogate
   gh workflow list -R CatMeow-233/surogate --all
   ```

   最后一条命令应显示这三个为 `disabled_manually`，“Experimental Trainer Release”、“Native Wheel Release” 和 “Fork CI” 为 `active`。

2. 关闭 squash 与 rebase 合并，保留 merge commit，并把仓库描述指向维护入口：

   ```bash
   gh repo edit CatMeow-233/surogate --enable-squash-merge=false --enable-rebase-merge=false --enable-merge-commit \
     --description "Fork of invergent-ai/surogate. Maintainers: start at fork/README.md"
   gh repo view CatMeow-233/surogate --json squashMergeAllowed,rebaseMergeAllowed,description
   ```

3. fork CI 在 `main` 上第一次全部通过后，把 `check`、`experimental`、`fork-tests`、`openmp-contract` 设为 `main` 的必需检查：

   ```bash
   cat > protect.json <<'EOF'
   {"required_status_checks":{"strict":false,"contexts":["check","experimental","fork-tests","openmp-contract"]},"enforce_admins":false,"required_pull_request_reviews":null,"restrictions":null}
   EOF
   gh api -X PUT repos/CatMeow-233/surogate/branches/main/protection --input protect.json
   ```

   `fork/dev sync --finish` 用 `gh api repos/CatMeow-233/surogate/commits/<sha>/check-runs` 检查同样的四个 job（`fork/tools/sync_upstream.py` 中的 `REQUIRED_CHECKS`）在要推送的那个提交上是否通过，所以设置分支保护之前也能完成同步，而且 `enforce_admins` 为 `false` 时所有者推送的也只能是检查过的提交；修改必需检查时两处一起改。`upstream-cpu-lane` 暂不设为必需：它在工作流中是 `continue-on-error: true`。`fork/tools/known_failures.txt` 是在没有 GPU 的容器中生成的；等 CI 上两次相同的运行确认它（或按 CI 上传的 JUnit 结果重新生成）之后，去掉 `continue-on-error` 并把它加入必需检查。

fork CI（`.github/workflows/fork-ci.yml`）在每个分支的每次推送时运行，各 job 执行的都是 `fork/dev` 命令：`check` 运行 `fork/dev check`（先获取上游 `main`）和 `fork/dev test release`，`experimental` 运行 `fork/dev test experimental` 和 `fork/dev release experimental`（只构建，不发布），`fork-tests` 运行 `fork/dev test patches`、`fork/dev test tlc`、`fork/dev test bilingual`、`fork/dev test corpora`、`fork/dev test tokstudy`、`fork/dev test tools` 和 `fork/dev test card`（每个用例最多 120 秒，卡住的用例按名字报告失败，而不是等到 job 超时），`openmp-contract` 运行 `fork/dev test openmp`，`upstream-cpu-lane` 运行 `fork/tools/test_cpu.sh` 并上传 JUnit 结果。

## 每次同步做什么

| 步骤 | 内容 | 失败时 |
|---|---|---|
| 1. 预检 | 当前分支是 `main`，工作区干净，并且与 `origin/main` 一致（先执行 `git fetch --no-tags origin main`）；upstream 推送地址已禁用；rerere 已开启，`merge.directoryRenames` 未设置；`check_divergence.py --strict` 通过；`origin` 上没有 `v*` 或 `jackalope-v*` tag；`gh api` 读到的工作流状态中，上游的 `wheel.yml`、`docker.yml`、`jackalope.yml` 都不是 `active`（`jackalope.yml` 在推送到 `main` 时就会发布 Release）。`--dry-run` 不要求在 `main` 上，也不访问 `origin` 和 GitHub；`--local` 同样不访问。 | 退出码 3，列出每一项问题 |
| 2. 获取 | `git fetch --no-tags upstream main:refs/remotes/upstream/main`。给出 `--to <提交>` 时不获取，直接合并该提交；它必须是已获取的 `upstream/main` 的祖先，否则退出码 3（只同步到上游某个较早的提交时，先手动获取上游，再 `fork/dev sync --to <sha>`）。 | 退出码 1 |
| 3. 报告 | 新提交数；用 `git merge-tree` 预演的冲突路径及其所属 ledger 条目；触及 ledger 中文件的上游提交，按 topic 分组；上游新增的根目录 `.md` 及其去向；`csrc/src` 与 `surogate/` 下新增的顶层目录；上游新增的工作流（检查它的触发条件，会发布的就在 GitHub 上禁用）。`--dry-run` 到此结束；否则报告写入 `.git/fork-sync-report.md`，作为 PR 正文的开头。 | — |
| 4. 分支与合并 | `git switch -c sync/<yyyymmdd>-<sha 前 8 位>`，然后 `git merge --no-ff -m "sync: merge upstream/main <sha> (<n> commits)"`。 | — |
| 5. 自动解决 | 只自动处理一种冲突：上游删除了一个已移到 `docs/upstream-notes/` 的笔记（索引中有 base 与 ours 两个 stage，没有上游 stage）。脚本 `git rm` 该文件，并删除 ledger 中对应的 `[[relocation]]`。另外检查 `[owned]` 中每个路径所在的上游目录在合并后是否还存在（见“目录重命名”）。 | 其他冲突或目录消失时停下：退出码 2，列出文件及其 ledger topic |
| 6. 归位提交 | 提交 “sync: re-home upstream root notes”。本次合并新增到根目录的 `.md` 文件，如果匹配 ledger `[root_rehome]` 的 `patterns`、不匹配 `never`，文件名没有出现在 `tooling_refs` 所列的文件中（出现即说明工具按路径引用它），没有其他 `.md`/`.mdx` 文件用链接指向它，它自己的相对链接从 `docs/upstream-notes/` 出发也仍然到达原来的文件（链接按 `check_doc_links.py` 的语法解析；指向已移动笔记或指向笔记自身的链接移动后不变，其余相对链接都会失效，或者到达别的文件，例如 `README.md` 会指向 fork 的 `docs/upstream-notes/README.md`；fork 不改上游文档，无法修复这些链接），就 `git mv` 到 `docs/upstream-notes/` 并登记 `[[relocation]]`；其余的留在根目录并在报告中写明原因，由你决定：留在根目录的文件要在 `fork/tools/gen_maps.py` 的 `DOC_RULES` 中分类（例如 `("N", "RELEASE_v1.6.0.md")`）并运行 `fork/dev map`，否则第 8 步的 `fork/dev check` 报告 “unclassified markdown file”。归位是单独的提交，合并提交保持纯合并；下一次同步时 merge base 已含根目录路径，上游对该文件的修改会跟随重命名合入。 | — |
| 7. 刷新提交 | 提交 “sync: refresh ledger and maps”：`[sync].last_synced` 设为合并的上游提交；`gen_maps.py --write` 重新生成地图；`check_doc_links.py --update-baseline` 把上游文档中新出现的失效链接加入基线、删去上游已修复的条目，变化逐条写在提交说明里。新的失效链接由 fork 造成时不自动加入基线：链接指向 fork 移动（`[[relocation]]` 的 `from`）或删除（`[[deletion]]`）的上游路径，或者链接写在 fork 移动过的笔记中、从笔记的上游位置出发能到达一个存在的路径。这时刷新撤销自己的改动并停下，见“移动过的上游笔记与删除的文件”。 | 新的失效链接由 fork 造成时退出码 4 |
| 8. 检查 | `fork/dev check`；不带 `--fast` 时还运行 `fork/dev test patches`、`fork/dev test experimental`、`fork/dev test tlc`、`fork/dev test bilingual`、`fork/dev test corpora`、`fork/dev test tokstudy`、`fork/dev test tools` 和 `fork/dev test cpu`，它们需要准备好的 `.venv`（或 `FORK_PY`）、uv，以及 download.pytorch.org（无法访问时设 `FORK_TORCH_INDEX=pypi`），见 [fork/README.md 的“首次准备环境”](../README.md#首次准备环境)。 | 退出码 4 |
| 9. 发布 | `git push -u origin <同步分支>`；PR 还没有打开时 `gh pr create -R CatMeow-233/surogate --base main`，正文（`.git/fork-sync-pr.md`）是第 3 步的报告加上同步分支的提交列表；PR 已经打开时（例如 `--continue` 之后）推送就更新了它，不再新建。`--local` 跳过此步。 | 退出码 1 |
| 10. 完成 | PR 的检查通过后运行 `fork/dev sync --finish`。它先 `git fetch origin main <同步分支>`，要求本地 `HEAD` 等于 `origin/<同步分支>` 和 PR 的 head（`gh pr view --json headRefOid`），并且包含 `origin/main`；再用 `gh api .../commits/<HEAD>/check-runs` 确认 `check`、`experimental`、`fork-tests`、`openmp-contract` 在这个提交上都已通过（同名检查重跑过时以最新一次为准）；然后 `git switch main`、`git merge --ff-only <HEAD>`、`git push origin <HEAD>:refs/heads/main`。推送的总是检查过的那个提交：本地还没推送的提交、比 PR head 旧的本地分支都不会进入 `main`。 | 任一条件不满足时退出码 4，列出原因或未通过的 job，`main` 不变 |
| 11. GPU 复测 | 报告中出现 T1–T5、T6–T8、T10、T11、T12 或 T16 的上游提交时，在 GPU 主机上运行 `fork/dev test gpu`（设 `SUROGATE_TEST_MODEL`，否则 `make grpo-test` 的两个用例都跳过；单卡主机上端到端的 `tests/grpo/test_grpo_run_smoke.py` 需要两张卡，命令会说明并跳过它，只运行 rollout 契约用例，见 [build-and-release.md](build-and-release.md)）。T16 的 GPU 用例在其中的 `make serve-check` 里；只复测 T16 时，`make serve-test-build` 之后在 `csrc/build-serve` 中运行 `ctest -R '^sinfer_gqa_(attention\|attention_fork_shapes_on\|fork_shapes\|fork_shapes_on)_test$'`。T11 与 T12 还要运行经过 `SharedModelServer` 的 slow GPU 测试（`fork/dev test gpu` 中的 `make test-py` 不带 `--slow`，不运行它们）：不设 `SUROGATE_GRPO_DETOK`，运行 `SUROGATE_SHARED_CASES=all .venv/bin/python -m pytest -q --slow tests/grpo/test_shared_model_gpu.py tests/grpo/test_tool_protocol_gpu.py tests/grpo/test_routing_capture_gpu.py`；再设 `SUROGATE_GRPO_LIVE_DISPATCH=1` 运行一次 `tests/grpo/test_shared_model_gpu.py`。然后在该 topic 的 `conflict_history` 末尾记一行（日期、上游 sha、结果）。出现 T13 或 T14 的上游提交时，再做 [performance.md](performance.md#尚未在-gpu-上验证的部分) 中的 `cpu_training` 检查；出现 T38 的，再做 [performance.md](performance.md#cpu_training-的-8-bit-cpu-adamw-状态t38) 中 T38 的检查。出现 T17–T19 的上游提交时，再做 [errata](upstream-errata.md) 中对应一节的 GPU 检查；出现 T20 的，再做 [performance.md](performance.md#不能捕获的整步只预热一次) 中的检查。出现 T22 的上游提交时，再做 [errata](upstream-errata.md#cudnn-注意力忽略-softmax_scalegemma3-27b-的全局层按-1sqrt128-训练fork-已修复ledger-t22) 中 T22 一节的 GPU 检查。出现 T23 的上游提交时，再做 errata 中 T23 两节（[交叉熵](upstream-errata.md#交叉熵-kernel-按-int-计算行偏移一个-lm-head-分块超过-231-个-logits-时越界读写fork-已修复ledger-t23)、[量化](upstream-errata.md#fp8-abs_max-与量化-kernel-的循环下标是-int一次处理约-231-个元素时越界读写fork-已修复ledger-t23)）的 GPU 检查，结果同样记在 T23 的 `conflict_history` 中。出现 T24 的上游提交、第 8 步中 T24 的上游 pin 失败过，或第 3 步之后的 `git log`（见 [T24](#t24-nvfp4-four-over-six-的-sr存储比例编码与图重放的-sr-噪声)）列出了上游对 fork kernel 所依赖代码的改动时，再做 [errata](upstream-errata.md#nvfp4-随机舍入与-four-over-six-块比例的缺陷fork-已修复ledger-t24) 中 T24 一节的 GPU 检查。出现 T25–T27 的上游提交时，再做 [errata](upstream-errata.md) 中对应一节的 GPU 检查（[T25](upstream-errata.md#gpt-oss-预量化-checkpoint-的-lora-训练跳过冻结专家的输入梯度fork-已修复ledger-t25)、[T26](upstream-errata.md#moe-的-fp8-权重缓存不拒绝可训练的专家权重fork-已修复ledger-t26)、[T27](upstream-errata.md#fp8-的生产者侧预量化使用没有计算过的-amax潜在缺陷fork-已加-guardledger-t27)）。`fork/dev test gpu` 不覆盖 T28 与 T29（`make test-py` 不带 `--slow`），报告中出现它们的上游提交时改做下面的检查，结果同样记在该 topic 的 `conflict_history`：T28 先在默认设置与 `SUROGATE_SHARED_SERVER_QUEUE=reject` 下各运行一次 `SUROGATE_SHARED_CASES=all .venv/bin/python -m pytest -q --slow tests/grpo/test_shared_model_gpu.py`，再做 [performance.md](performance.md#grpo-训练路径服务的排队与中止ledger-t28) 的 W-MoE-GRPO `fifo`/`reject` 对照；T29 做 [performance.md](performance.md#原生-grpo-sharedserver-睡眠前释放保留的-kvledger-t29) 的 W-0.6B-GRPO 带与不带 `SUROGATE_SHARED_SLEEP_KEEP_KV=1` 的对照。出现 T50 的上游提交时，做 [performance.md](performance.md#原生-sft-的打包评估ledger-t50) 中 W-0.6B-SFT 的 `off`/`padded`/`packed` 对照，结果记在 T50 的 `conflict_history`。出现 T62 或 T63 的上游提交时，`make serve-test-build` 之后在 `csrc/build-serve` 中运行 `ctest -R '^sinfer_fork_ggml_decode_fusion_test$'`。报告中出现 T42 或 T43 的上游提交（或第 8 步中它们的 pin 失败过）时，T42 在 `make serve-test-build` 之后运行 `cd csrc/build-serve && ctest -R '^sinfer_(speculative_round(_sampler_fp32)?|sampler_fp32_wide(_on)?)_test$'`，并做 [performance.md](performance.md#服务端-nucleus-与宽采样的-fp32-归一化ledger-t42) 中开关 0/1 的 tok/s 对照；T43 做 [performance.md](performance.md#服务端语法掩码的线程池填充与锁页上传ledger-t43) 中的主机测量与受约束 TPOT 对照，结果同样记在该 topic 的 `conflict_history`。 | — |

`--continue` 在同步分支上重新执行第 6–9 步，已经完成的部分会跳过，所以修复之后可以反复运行。它按分支名 `sync/<日期>-<sha 前 8 位>` 找同步合并：同步分支第一父链上第二父提交以这 8 位开头、并且是 `upstream/main` 祖先的最新合并；找不到（例如 `git merge --abort` 之后）或该提交不在上游历史中时停下，不会把别的合并当作同步合并。

同步期间 `main` 有了新提交（例如合并了别的 PR）时，在同步分支上 `git merge origin/main`，提交后运行 `fork/dev sync --continue`，等新的检查通过后再 `--finish`；`--finish` 在 `origin/main` 不是同步分支祖先时拒绝推送。`--local` 与 `--fast` 用于演练：前者不访问 `origin`、不推送也不开 PR（之后用 `fork/dev sync --finish --local` 在本地快进），后者跳过第 8 步中的测试套件。

放弃一次同步：

```bash
git merge --abort                       # 仍处于冲突状态时
git switch main
git branch -D sync/<yyyymmdd>-<sha>
```

在移动更多上游路径（新增 `[[relocation]]`）之前：用 `git log --diff-filter=R -M --since='60 days ago' upstream/main -- <目录>` 确认上游近期没有重命名，用 `git grep` 确认没有代码按字符串引用该路径，再按下文的正向演练方法演练一遍。

## 冲突处理手册

通用做法：以上游版本为基础，把 fork 的改动按下面各节重新加上。

```bash
git diff $(git merge-base HEAD MERGE_HEAD) HEAD -- <文件>   # fork 对该文件做了什么
git log --oneline HEAD..MERGE_HEAD -- <文件>                # 上游改了什么
```

解决后运行该 topic 的测试，在 ledger 中该 topic 的 `conflict_history` 末尾记一行（日期、上游 sha、冲突位置、做法），然后 `git add`、`git commit --no-edit`、`fork/dev sync --continue`。如果上游已经实现了同样的改动，就删去 fork 的版本，并把该文件从 topic 的 `files` 中移除（文件不再是 M 时，`check_divergence.py --strict` 会报告过期条目）。

各 topic 的文件、提交和测试以 [ledger](../patches/ledger.toml) 为准（表格形式见 [patches/README.md](../patches/README.md)）。下面的“反向回放”是把 fork 与上游 90、30、14 天前的提交做三方合并预演时的冲突块数（见“测量依据”）。

### T1 dispatch-PP 批量读取边界张量

- 文件：`csrc/src/binding/py_train.cpp`、`csrc/src/runtime/executor/graph_executor.{h,cpp}`、`csrc/src/runtime/executor/graph_executor_utils.{h,cpp}`。
- 改动：graph executor 增加 `read_named_bytes_batch()`；`py_train.cpp` 的 dispatch-PP 函数中 5 处成对的 `read_named_bytes()` 调用改为一次批量调用。
- 反向回放：`py_train.cpp` 1/0/0。
- 解决：保留上游代码，再把相邻成对读取边界张量的两次 `read_named_bytes()` 合并为一次 `read_named_bytes_batch()`。上游修改 `read_named_bytes()` 的签名或语义时，同步修改批量版本。
- 测试：`fork/native/tests/test-fork-dispatch-pp-host-copy.cpp`（Catch2 标签 `[dispatch-pp]`，编译进 `dsl-run-state-tests`），在 GPU 主机上运行 `fork/dev test native`。

### T2 LoRA 融合输入梯度（`SUROGATE_FUSE_LORA_DX=1`，默认关闭）

- 文件：`csrc/src/runtime/lora/lora_model_utils.h`（约 150 行新增，位于文件中部）、`csrc/src/runtime/lora/lora_slice_dispatch.h`。
- 反向回放：无冲突。
- 解决：开关关闭时走的路径必须与上游一致。上游改写 LoRA 反向分发时，先采用上游版本，再把融合分支接回开关判断之后；不满足融合条件时仍回退到上游的逐切片实现。
- 测试：`fork/native/tests/test-fork-lora-fused-dx.cu`（`[fused-dx]`，在 `integration-tests` 中）；性能验证方法见 [performance.md](performance.md)。

### T3 MoE backward scratch 与条件清零

- 文件：`csrc/src/runtime/ops/moe_grouped_gemm.cpp`。
- 改动：包含 `fork/native/include/surogate_fork/moe_weight_grad.h`（写作 `#include "surogate_fork/moe_weight_grad.h"`）；`CompiledExecutor::backward_moe_base_weights()` 从形状检查开始的部分（dtype 映射、清零、逐 expert 的 `cublasGemmEx` 循环）移到 `fork/native/src/moe_weight_grad.cpp` 的 `dsl::moe_base_weight_grad()`，由 `fork_native.cmake` 编译进 `surogate-common`，原处只留一次调用；其中清零改为只在 `moe_weight_grad_needs_zero()` 判定需要时执行（上游在不累加时总是清零）；backward 不再分配未使用的 FP8 输入量化缓冲。
- 反向回放：2/0/0（移动循环前后相同）。
- 解决：保留上游，重新加上 include 行，再把 `ensure_output_tensor()` 与 `store_tensor()` 之间的代码换回 `accumulate` 的计算和对 `moe_base_weight_grad()` 的调用。上游修改了移走的那些行（形状检查、dtype、GEMM 参数或循环）时，冲突出现在这个 hunk：把上游的修改移植到 `fork/native/src/moe_weight_grad.cpp`，并确认每个有 token 的 expert 仍由一次 beta 为零的 GEMM 写满整个 rows×cols 块；做不到时把清零条件改回上游的 `!accumulate`。只有在上游 backward 仍不使用 `ctx.inp_quant` 时才删去那段缓冲分配。
- 测试：`fork/patches/tests/native/test_moe_weight_grad.py`（CPU，`fork/dev test patches`）确认 `backward_moe_base_weights()` 只通过 `moe_base_weight_grad()` 写 dW、fork 源文件编译进库、GPU 测试调用的正是这个函数。`fork/native/tests/test-fork-moe-grouped-gemm.cu`（`[wgrad-zero]`，在 `integration-tests` 中，GPU 主机上运行 `fork/dev test native`）直接调用 `moe_base_weight_grad()`，覆盖：dW 预填 NaN、每个 expert 都有 token 且不累加（相当于 `cpu_training` 流式模式下不清零就复用的梯度槽）；BF16 输入配 BF16 或 FP32 的 dW；dY 全为零的 expert；跨层复用同一个梯度槽；按 tile 截断的 offsets。上游修改 `moe_grouped_gemm.cpp` 后（第 11 步），这些用例检查的就是生产代码。

### T4 FP8 与 matmul 临时张量

- 文件：`csrc/src/recipes/fp8_hybrid/fp8_hybrid_recipe.cpp`、`csrc/src/runtime/ops/matmul.cpp`。
- 改动：已缓存转置权重时，FP8 backward 不再在线量化一份未转置的权重；matmul backward 不再为跳过的权重梯度分配临时张量，传给 recipe 的 `dweight` 可以为空。
- 反向回放：`matmul.cpp` 1/0/0。
- 解决：保留上游，重新应用这两处。如果上游的 recipe 不再接受空的 `dweight`，就恢复上游的临时张量写法，并在 `conflict_history` 中记录。
- 测试：`fork/native/tests/test-fork-fp8-quant.cpp`（`[recipe]`）。

### T5 OpenMP、原生挂接点与 CPU 优化器的线程数

- 文件：`csrc/CMakeLists.txt` 中的两行挂接（`include(.../fork_native.cmake)` 和 `surogate_fork_configure_common(surogate-common)`），紧跟在 `surogate-common` 的 `target_link_libraries` 之后。约定见 [native/README.md](../native/README.md)。`csrc/src/runtime/optimizers/cpu_adamw.cpp`：包含 `surogate_fork/omp_team.h`；5 个逐元素循环的 pragma 前一行是 `const surogate_fork::OmpTeam team(n);`，pragma 末尾加 `num_threads(team.threads) if (team.threads > 1)`；`cpu_gradient_norm_squared` 的两个 `reduction(+ : param_norm)` 循环改为调用 `surogate_fork::ordered_block_sum`。原因与测量见 [performance.md](performance.md#cpu-优化器并行)。
- 反向回放：无冲突。`csrc/CMakeLists.txt` 90 天内有 147 次上游提交，但挂接点所在区域没有改动；上游最后一次修改 `cpu_adamw.cpp` 是 2026-04-19（`a7ebaa56`），早于 90 天窗口。
- 解决：上游移动挂接区域时，把两行放回 `surogate-common` 定义之后。上游改名 `surogate-common` 时，同时修改挂接行的参数和 ledger `[[exact_diff]]` 的 `lines`；`fork/native/openmp-contract/hook_contract.cmake` 从挂接行读取目标名，不需要修改。上游自己为训练库链接 OpenMP 时，从 `fork/native/cmake/fork_native.cmake` 删去 `surogate_enable_training_openmp()` 调用，同时删去 `hook_contract.cmake` 中检查 `OpenMP::OpenMP_CXX` 的那一段（替身目标只执行挂接行，看不到上游自己的链接，所以这一段会一直要求恢复 fork 的调用），并更新 T5。`cpu_adamw.cpp` 以上游为准，再重新加上 include、每个区域前的 `OmpTeam` 和两个子句；上游新增的 `#pragma omp parallel` 区域同样处理（pin 会因区域个数变化而失败）。上游改写范数循环时，保留它跳过非有限值和指针去重的逻辑（T10 依赖去重，T5 的 pin 检查去重这一行），只把求和换回 `ordered_block_sum`。上游自己为这些区域确定线程数时，比较两种做法，再决定是否删去 fork 的版本。
- 测试：`fork/dev test openmp`（`hook_contract.cmake` 的 configure 检查、`training-openmp-contract` 和线程数契约 `training-openmp-team`）；`fork/dev test tools`（`fork/tools/tests/test_native_hook_contract.py` 用改过的副本测试 `hook_contract.cmake`）；`fork/dev test patches`（源码 pin `fork/patches/tests/native/test_cpu_adamw_openmp.py`）；GPU 主机上 `fork/dev test native`（确认 fork 的测试仍编进上游目标）。

### T6–T8 GRPO

三个 topic 共用 `surogate/grpo/trainer.py`（T10 在其中也有一处调用，见 T10）。反向回放：`trainer.py` 6/0/0，`packer.py` 1/0/0，`data.py` 与 `batch.py` 无冲突。90 天窗口中 `trainer.py` 的 6 处是：T8 的 `_find_sample_boundaries`；`_log_step` 的指标字典（fork 只在其中保留 `**getattr(self, "_fork_cycle_metrics", {})` 一行）；`train()` 中 T6 的 3 处计时点；1 处 `.ravel()`。fork 的逻辑放在 `surogate/_fork`，上游文件中只保留调用它的几行；fork 的 import 写在函数内部，不要移到模块顶部的 import 区，上游经常修改那里。

- T6 周期计时（`trainer.py`、`packer.py`）：`train()` 记录 publish、pack、batch_wait、batch_receive 各阶段的耗时；每次调用 `_log_step` 前设置 `self._fork_cycle_metrics`，并调用 `surogate/_fork/grpo_cycle_timing.py` 中的 `log_cycle_summary()` 打印单独一行；`packer.py` 的等待循环只在没有批次时 sleep。上游改写主循环时以上游为准，再把计时点放回对应阶段。测试：`fork/patches/tests/grpo/test_trainer_cycle_timing.py`、`fork/patches/tests/grpo/test_packer_wait.py`。
- T7 进程内 micro-batch 传递（`data.py`、`packer.py`、`trainer.py`）：`GRPODataLoader` 的关键字参数 `micro_batch_receiver`（注解写成字符串，不导入该名字），`packer.py` 中 `BasePacker`、`SinglePacker` 与 `setup_grpo_packer` 的关键字参数 `micro_batch_sender`，以及 `trainer.py` 的 `_setup_data` 中对 `surogate/_fork/grpo_handoff.py` 的局部导入。不要为注解在 `data.py` 的 import 区加导入：整理前唯一一处 1/1/1 冲突就在那里。测试：`fork/patches/tests/grpo/test_inprocess_micro_batches.py`。
- T8 向量化批次准备（`batch.py`、`trainer.py`）：`prepare_batch` 用切片代替逐个 `pop(0)`；`_find_sample_boundaries` 向量化；14 处 `.flatten()` 改为 `.ravel()`。这些只影响性能；上游重写了这些函数时可以直接采用上游版本、去掉 fork 的这部分，并在 `conflict_history` 中记录。测试：`fork/patches/tests/grpo/test_batch_distribution.py`、`fork/patches/tests/grpo/test_microbatch_preparation.py`。
- 以上测试都用 `fork/dev test patches` 运行。GPU 主机上 `fork/dev test gpu` 包含 `make grpo-test`，指标 JSONL 中应有 `train/cycle_duration_ms` 等计时字段。

### T9 setuptools_scm 只认 `v*` tag

- 文件：`pyproject.toml` 的 `[tool.setuptools_scm]` 中一行 `git_describe_command`（`--match v[0-9]*`）。
- 解决：上游修改该表时保留这一行；没有它，`experimental-v*` tag 会成为原生包的版本来源。
- 测试：`fork/experimental/tests/test_release_version.py`（`fork/dev test experimental`）。

### T10 tied 的 LM head 在全量训练时共用 embedding

- 文件：`csrc/src/runtime/dsl/dsl_param_store.{h,cpp}`（`storage_alias` 的条件不再要求 `freeze_base`；无法共用的可训练 tied head 报错；`iterate_tensors` 跳过别名；`set_weight_manager` 核对两边一致）、`csrc/src/runtime/dsl/dsl_weight_manager.{h,cpp}`（`DslWeightManagerConfig::tie_lm_head`、`DslWeightEntry::tied_alias`、`allocate_weights` 中 `lm_head` 取 embedding 的 master 与 work、`iterate_tensors` 跳过）、`csrc/src/runtime/dsl/dsl_model_weights.cpp`（导出与 `resolve_tied_params` 跳过别名）、`csrc/src/runtime/dsl/dsl_grad_store.cpp`（`allocate_streaming_buffers` 中共用设备梯度的名字共用主机副本）、`csrc/src/runtime/optimizers/adamw_8bit_optimizer.cpp`（`step_cpu_streaming` 每个 master 只更新一次；T21 之后去重在 `fork/native/src/cpu_adamw_checkpoint.cpp` 的 `build_layout` 中，这个文件也列在 T10 的 `fork_files` 中）、`surogate/dsl/models/gemma3.py`（`_build_gemma3_model` 中一行 `tie_word_embeddings = True`：官方 Gemma 3 config 不写这个键，没有这行时原生训练把它读成不 tie，T10 不生效）、`surogate/train/trainer.py` 与 `surogate/grpo/trainer.py`（`__init__` 中构建 IR 之后的一处局部导入和对 `surogate/_fork/dispatch_pp_tied_head.py` 中 `refuse_lost_tied_gradient(config, ir_json)` 的调用：dispatch-PP 全量训练在阶段 0 与损失阶段不在同一块 GPU 上时拒绝 tied 模型）。缺陷与证据见 [upstream-errata.md](upstream-errata.md#全量训练时-tied-的-lm-head-停在初始值fork-已修复ledger-t10)。
- 解决：每处改动都很小，上游改写这些函数时以上游为准，再把对应的几行放回；源码 pin 按函数体定位，会指出缺了哪一处。上游自己修好 tied head（例如在 IR 中让 head 直接读 embedding，或让参数存储在全量训练时也共用存储）时，删掉 fork 的对应改动和 pin，从 ledger 删除 T10。dispatch-PP 全量训练在阶段 0 与损失阶段不在同一块 GPU 上时，tied 矩阵只得到 LM head 的梯度（上游已有，见 errata）；fork 没有修原生代码，而是由 `refuse_lost_tied_gradient` 拒绝这些配置。两个 trainer 的调用必须留在构建 IR 之后、创建原生 trainer 之前（pin 检查这个顺序）。`test_dispatch_pp_tied_head.py` 还 pin 住 `py_train.cpp` 中 `dispatch_pp_train_step_multigpu` 的梯度收集与 `dsl_model_execution.cpp` 中的 `dispatch_pp_read_block_grads`、`dispatch_pp_write_grads`：上游改了这些函数时这个 pin 失败，按新代码检查测试中的重放；上游把各 GPU 的部分相加后，删掉拒绝、调用和这个测试。
- 依赖：T10 还依赖 fork 没有改动的上游代码，pin 同样检查。`lm_head` 的梯度就是 embedding 的梯度缓冲；各个 GPU 优化器、设备上的梯度范数和 `cpu_training` 的梯度范数对同一个梯度指针只处理一次（T10 让两个名字共用一份主机梯度后，CPU 范数靠它只算一次）；config 不写 `tie_word_embeddings` 时取声明的值；`lm_head.weight` 缺失时从 embedding 加载（T10 的导出没有 `lm_head.weight`，QLoRA 和带 weight manager 的 LoRA 不共用 head 的存储，靠这个回退加载这些导出）；dispatch-PP 的拒绝按原生的梯度收集方式判断。上游去掉去重时，共用的矩阵会被更新两次，或 tied 梯度在裁剪用的范数中算两次。这些代码按同步报告能否发现分两类（pin 失败，或报告中出现 T10 的上游提交时，按第 11 步做 GPU 复测）：
  - 在 T10 的 `files` 中、fork 没有改动的函数：`dsl_grad_store.cpp` 的 `DslGradStore` 构造函数（梯度别名）、`adamw_8bit_optimizer.cpp` 的 `init_state`（指针去重）。第 3 步的报告把上游对这两个文件的提交归到 T10。
  - 不在 T10 的 `files` 中：`adamw_optimizer.cpp` 与 `normuon_optimizer.cpp` 的 `step`/`step_graph`，`dsl_model.cpp` 的 `calculate_gradient_norm` 与 `apply_declared_config_defaults`，`cpu_adamw.cpp` 的 `cpu_gradient_norm_squared`，`pretrained_config.cpp` 的 `load_pretrained_config`，`ir.cpp` 的 `load_ir_from_json`，`dsl_weight_loader.cpp` 中 `DslWeightLoader::load_direct` 的 tied 回退，`dsl_model_execution.cpp` 的 `dispatch_pp_read_block_grads` 与 `dispatch_pp_write_grads`，以及 `py_train.cpp` 的 `dispatch_pp_train_step_multigpu`。报告不把上游对它们的提交归到 T10，第 8 步的 `fork/dev test patches` 中 pin 失败才是 T10 的信号。其中两个文件属于别的 topic，报告把对它们的上游提交归到那里：`cpu_adamw.cpp` 归到 T5，`py_train.cpp` 归到 T1；在这两组中看到它们时，也对照这里检查 T10 依赖的函数。
- 测试：`fork/patches/tests/native/test_tied_lm_head.py` 与 `fork/patches/tests/native/test_dispatch_pp_tied_head.py`（`fork/dev test patches`，不需要 GPU）；GPU 主机上 `fork/dev test native`（`dsl-run-state-tests '[tied-head]'`）和 TLC 运行手册 G2 的 `test_g2_tied_head_trains_as_the_embedding`。这两个测试不经过 Gemma 3 的路径；第 11 步的 GPU 复测还要做 [errata](upstream-errata.md#全量训练时-tied-的-lm-head-停在初始值fork-已修复ledger-t10) 验证段中 Gemma 3 的全量训练检查。

### T11 GRPO 训练路径服务只为结束的一步构造文本（`SUROGATE_GRPO_DETOK`，默认 `final`）

- 文件：`surogate/grpo/shared_model.py`，`SharedModelServer._generate` 中三处：函数开头对 `surogate/_fork/grpo_detok.py` 中 `completion_view` 的局部导入；token 循环之前的 `view = completion_view(self.tokenizer, request, callback)`；循环中 `stopped = token in eos` 之后的 `if view is not None and not view.ends(ids, step, stopped): continue`。原因、模式与测量见 [performance.md](performance.md#非流式请求只在结束的那一步构造文本t11)。
- 反向回放：90 天前该文件还不存在（上游 2026-09-09 新增），30 天与 14 天 0/0。
- 解决：以上游为准，再把三处放回。`continue` 紧跟在 `stopped` 的赋值之后、上游的文本块（从 `protocol = request["protocol"]` 到 `if stopped: ... break`）之前；文本块本身保持与上游逐字节相同，结束的那一步运行的就是它。fork 的 import 留在函数内部，与 T6–T8 一样不要移到模块顶部。`CompletionEnd.ends()` 复现的是上游判断最后一步的规则：`final = stopped or step + 1 == request["maximum"]`，停止字符串从 `step + 1 >= request["minimum"]` 起在 `tokenizer.decode(text_ids)` 中查找，不结束的步上 `text_ids` 就是 `ids`。跳过不结束的步还依赖一个前提：没有回调时，这些步只重建下一步会覆盖的值（`text`、`fields`、`delta`、`emitted_fields`、`message`），`parse(final=False)` 不会抛异常。上游修改了这条规则、停止截断或 `text_ids` 的取法（例如终止 token 的去留），或者在不结束的步上增加了别的副作用（写入返回值或计数、日志、可能抛异常的检查），先按新代码核对 `ends()` 和这个前提；暂时做不到时让 `completion_view` 总是返回 `None`（等于 `per_token`），并在 `conflict_history` 中记录。上游自己去掉了逐 token 的文本工作时，删去这三处和 `grpo_detok.py`，从 ledger 删除 T11。
- 测试：`fork/patches/tests/grpo/test_shared_model_detok.py`（`fork/dev test patches`），它在上游的 `_generate` 上逐字段比较三种模式与 `per_token`；GPU 复测见第 11 步。

### T12 按存活 session 决定 decode 轮次的大小（`SUROGATE_GRPO_LIVE_DISPATCH=1`，默认关闭）

- 文件：`surogate/grpo/decode_scheduler.py`，`DecodeScheduler` 中四处：`__init__` 中对 `surogate/_fork/grpo_live_dispatch.py` 中 `LiveSessions` 的局部导入和 `self.live = LiveSessions()`；`new_session` 中的 `self.live.opened()`；`release` 中加锁后的 `self.live.released()`（在 `closed` 检查之前）；`_run` 的 1 ms 收集循环中用 `self.live.round_size(self.max_batch)` 代替 `self.max_batch`。原因与测量见 [performance.md](performance.md#按存活-session-决定-decode-轮次的大小t12)。
- 反向回放：90 天前该文件还不存在（上游 2026-09-10 新增），30 天与 14 天 0/0。
- 解决：以上游为准，再把四处放回；import 留在 `__init__` 内部。开关关闭时 `round_size` 返回 `max_batch`，收集循环与上游相同，所以上游改写 `_run` 时只要把 `round_size` 放回收集循环的条件中。计数正确依赖三点：每个 session 由 `new_session` 创建、由 `release` 释放各恰好一次（`generate()` 用 `try/finally` 保证），每个 session 同时最多有一个待执行的步，`opened()`、`released()` 都在 `self.condition` 的锁内调用。上游新增创建或释放 session 的路径、允许一个 session 同时提交多步，或者改变收集循环的提前退出条件时，按新代码检查这三点。
- 测试：`fork/patches/tests/grpo/test_decode_live_dispatch.py`（`fork/dev test patches`）；GPU 复测见第 11 步。

### T13–T15 `cpu_training` 的主机端步

- 文件：`csrc/src/runtime/dsl/dsl_grad_store.{h,cpp}`（T13：`start_micro_step` 不再 memset 主机梯度，改为 `mHostOverwrites->begin_step()`，micro-step 1 起与 `wait_all_offloads` 中调用 `zero_rest()`；`allocate_streaming_buffers` 以 `surogate_fork::host_grad_memset_enabled()`（开关 `SUROGATE_FORK_HOST_GRAD_MEMSET`）构建记录器并登记每个主机梯度；`offload_layer_grads` 与 `offload_non_block_grads` 在每次写入主机梯度的 D2H 排队之前调用 `before_copy()`。T14：`accumulate_staged_layer` 开头按 `SUROGATE_FORK_HOST_GRAD_ACCUM` 分派到 fork 的加法，上游的循环留在后面；`HostAccumTask` 多一个 `serial_group` 字段，建任务时填 `this`；`start_micro_step` 在开关打开时调用 `set_omp_serial_group(this)`；`create_streaming_events` 在 `SUROGATE_FORK_GRAD_D2H_STREAM` 打开时创建 `mForkD2HStream`，`offload_layer_grads` 开头用它替换调用方传入的 copy stream）。`csrc/src/runtime/optimizers/cpu_adamw.cpp`（T15：三个逐元素函数在算出 `bc1`、`bc2`、`wd_factor` 之后、`OmpTeam` 之前按 `SUROGATE_FORK_CPU_ADAMW_SIMD` 分派；这个文件也属于 T5）。原因与测量见 [performance.md](performance.md#cpu_training-主机端步)。
- 反向回放：T13 的几处 0/0/0。加上 T14 后 `dsl_grad_store.cpp` 3/3/0、`dsl_grad_store.h` 1/1/0，都来自 T14 的几处与上游 2026-10-04 的 `00aef092`（#282）：它引入了 `HostAccumTask` 与每层的主机加法。`cpu_adamw.cpp` 0/0/0。
- 解决：以上游为准，再把上面各处放回。上游改写 `start_micro_step` 时，不要恢复对 `mCpuGrads` 的 memset（需要上游的 memset 时设 `SUROGATE_FORK_HOST_GRAD_MEMSET=1`：它由 `begin_step()` 执行，所以 `begin_step()` 要留在上游 memset 原来的位置，即 micro-step 0、`zero_all` 之后，登记也要覆盖 `mCpuGrads` 的每一项）：只要每个读者都在 `wait_all_offloads` 之后读、每次写入主机梯度的拷贝在排队之前都以相同的目标地址和字节数调用了 `before_copy()`（只覆盖缓冲一部分的拷贝也是如此：`before_copy()` 会先把缓冲清零），结果就与 memset 相同。上游新增写入主机梯度的拷贝或新的读者时（pin 检查读者只有 `step_cpu_streaming`、拷贝只有三处），按同样的规则补上调用，或在新读者之前调用 `zero_rest()`。上游自己去掉这个 memset 时，删去 T13。上游改写 `accumulate_staged_layer` 或 AdamW 的算术（例如跳过 NaN）时，fork 的循环必须跟着改：`test_cpu_step_hooks.py` 比较上游循环与 `fork/native/src/cpu_step_kernels.cpp` 中的循环，不一致时失败（`accumulate_staged_layer` 中 fork 分支之后的上游部分整段固定，包括按 dtype 分派的结构：新增 dtype 或改动 FP32、BF16 任一循环都会失败，因为 fork 分支以 `return;` 结束，不会落到上游的循环）；改完运行 `fork/dev test openmp`，`cpu-step-contract` 逐位比较两者。上游改为别的暂存方式（例如每层一个暂存缓冲，或不再用主机函数）时，按新代码重新决定 T14 是否还需要。上游自己把这些循环向量化或并行化时，比较两种做法后决定是否删去 T14、T15（删去 T14 时保留 T15 仍需要的 `cpu_step_kernels.{h,cpp}`、`cpu_step_kernels.cmake` 和 `fork_native.cmake` 中编译它的一行）。上游改变 `cpu_adamw.cpp` 或 `surogate-common` 的浮点编译选项（例如加上 `-ffp-contract`、`-march`）时，重新确认 `cpu_adamw_simd_supported()` 的条件：fork 的 AdamW 循环不融合乘加，只在上游的循环也不融合时才与它逐位相同（见 [performance.md](performance.md#cpu_training-主机端步) 的“数值”）。
- 测试：`fork/dev test openmp`（`cpu-step-contract`：主机梯度覆盖协议与 memset 路径的比较，开关打开时同样比较并确认记录器不清零、主机梯度加法与 AdamW 和上游循环的逐位比较、serial group 的线程数；`training-openmp-team` 中 serial group 的规则，包括主机函数给 rank 线程留一个 CPU）；`fork/dev test patches`（源码 pin `fork/patches/tests/native/test_cpu_step_hooks.py`）；`fork/native/bench/cpu-optimizer/step.sh`（需要 CUDA 头文件，不需要 GPU：在全部 BF16 操作数对上并按每种 ISA 逐位比较）。T13 与 T14 的 GPU 行为只按 sm_120a 编译检查过，GPU 主机上的检查见 [performance.md](performance.md#尚未在-gpu-上验证的部分)。

### T16 服务端 GQA 形状注册（`SUROGATE_SERVE_GQA_FORK_SHAPES=1`，默认关闭）

- 文件：`csrc/src/serve/ops/kernel/gqa_attention_geometry.cuh`（`Gqa128_32q4` 之后的注释、三行 `using` 与 `SINFER_GQA_FOR_EACH_GEOMETRY` 中的三行 `X()`）；`csrc/src/serve/ops/wrapper/gqa_attention.cpp`（include `surogate_fork/gqa_fork_shapes.h`；`optimized_decode_shape` 与 `generic_takes` 读 `gqa_fork_shape_keeps_generic_route`；`supported_attention_shape`、`require_kv_heads`、`validate_cache`、`validate_batch_cache` 的 KV 检查读 `gqa_fork_kv_pair_withheld`）；`csrc/src/serve/ops/launcher/gqa_attention_prefill.cu`（include；`dispatch_prompt_geometry` 多一个 `DType` 参数并读 `gqa_fork_shape_keeps_generic_route`，三处调用传 `cache.dtype`）；`csrc/src/testing/serve/ops/test_gqa_attention.cpp`（include；`verify_geometry_registration_contract` 跳过被扣下的 KV 对）。fork 自有：`fork/native/include/surogate_fork/gqa_fork_shapes.h`、`fork/native/serve/` 的三个解码单元、`fork_native.cmake` 的 `_surogate_fork_attach_serve()`。原因与路线见 [performance.md](performance.md#服务端-gqa-形状注册)。
- 反向回放：`gqa_attention_geometry.cuh` 0/0、`gqa_attention_prefill.cu` 0/0、`test_gqa_attention.cpp` 0/0、`gqa_attention.cpp` 1/0（30 天前上游还没有 `generic_takes` 周围的 FA3 与通用路线函数）；90 天前这四个文件都不存在。这几个文件上游改得很频繁。
- 解决：以上游为准，再把上面各处放回。三行 `X()` 必须留在 `Gqa128_32q4` 之后：`Gqa128_16q8` 必须仍是第一个 (128, 8) 条目，KV 追加 kernel 才保持原来的实例（`test_gqa_fork_shapes.py` 检查）。上游自己注册了某个 fork 形状时（`gqa_shapes_are_distinct` 的 static_assert 或重复的显式实例化会让编译失败），一起删去 fork 的 `using` 与 `X()` 行、它的解码单元（以及 `_surogate_fork_attach_serve()` 中的那一行）、`kGqaForkShapes` 中的条目和对应的开关判断，并更新 T16；上游注册的形状按上游的路线走，不再受开关控制。上游新增按注册表分路由或判断接受的调用点（`gqa_shape_is_registered`、`gqa_kv_shape_is_registered`、`gqa_dispatch_geometry` 等）时，`test_no_registry_site_was_added_or_removed_upstream` 失败：逐个读新的调用点，它决定路线时用 `gqa_fork_shape_keeps_generic_route` 让开关关闭的 fork 形状走原来的路线，决定接受时用 `gqa_fork_kv_pair_withheld`，然后更新测试中的调用点表。上游改写 `verify_geometry_registration_contract` 时，保留对被扣下 KV 对的豁免；fork 的 `test-fork-gqa-shapes.cpp` 编译上游整个测试文件，上游改名其中的辅助函数时它会编译失败，按新名字改。
- 测试：`fork/dev test patches`（`fork/patches/tests/native/test_gqa_fork_shapes.py`：用截取的上游函数编译的路由与接受探针、KV 检查与契约豁免的源码 pin、调用点表、解码单元与 ctest 接线）；GPU 主机上 `make serve-test-build`，再在 `csrc/build-serve` 中运行 `ctest -R '^sinfer_gqa_(attention|attention_fork_shapes_on|fork_shapes|fork_shapes_on)_test$'`（`fork/dev test gpu` 的 `make serve-check` 也运行它们；`fork/dev test native` 不运行）。

### T17、T18 整步 graph 的文档掩码（cap-and-pad）

- 文件：`csrc/src/binding/py_train.cpp`（`train_step_graphed` 中四处：文档扫描换成 `scan_micro_step_documents`；`gs.captured` 时的决定换成 `plan_captured_step`，不再合成 `{0, B*T}`；捕获前不带文档时调用 `enable_doc_masking_pad_to_max(0, micro_steps)`；删去两处 `cu.size() <= 1` 的死分支。另有一行 include。这个文件也属于 T1、T20）、`csrc/src/runtime/executor/graph_executor.{h,cpp}`（T17：`IGraphExecutor::set_row_doc_masking_for_capture` 及其实现，`enable_doc_masking_pad_to_max` 对 0 关闭 pad 模式、在捕获前扩大 `mCuSeqlensGpu`；T18：`set_doc_masking` 开头按 `pad_mode_route` 分派、`set_doc_masking_exact_outside_capture` 与它的两个缓冲、`stage_cu_seqlens_for_micro_step` 的超限异常、析构函数释放 fork 的设备缓冲。这两个文件也属于 T1）、`csrc/src/runtime/executor/causal_lm_execution_profile.cpp`（T17：`apply_doc_masking` 在 `compute_doc_masking` 返回空时先调用 `set_row_doc_masking_for_capture`）。逻辑在 `fork/native/include/surogate_fork/doc_mask_staging.h`。缺陷与证据见 [upstream-errata.md](upstream-errata.md#打包-sft-的整步-cuda-graph-在没有行内边界的微步上跨行或跨文档注意fork-已修复ledger-t17)。
- 反向回放：`py_train.cpp` 1/1/0，是 include 行与上游 `7026ba31`（#302，2026-10-07）新增的 `serve/core/unified_memory.h` include 相邻；`graph_executor.{h,cpp}` 与 `causal_lm_execution_profile.cpp` 无冲突。
- 解决：以上游为准，再把上面各处放回。上游改写 cap-and-pad 时（例如按 T 而不是 B*T 固定 `max_seqlen`，或换成按 cap 分桶的 graph），检查三条规则仍然成立：带文档的 graph 在没有行内重置的步上读按行列表；捕获中没有行内重置的微步按 varlen 捕获；捕获中不分配设备缓冲。eager 调用超过 cap 时不得改写或重新分配 graph 引用的段与 `mCuSeqlensGpu`。`test_doc_mask_staging.py` 编译上游的函数原文，函数改名或签名变化时它在提取或编译时失败，按新代码调整测试中的桩。上游自己修好这些缺陷时，删去 fork 的对应部分；`fork_native.cmake` 的 `_surogate_fork_attach_binding` 例外，T20 的 include 也依赖它，T20 仍在时保留。
- 测试：`fork/patches/tests/native/test_doc_mask_staging.py`（`fork/dev test patches`，不需要 GPU）；`fork/native/tests/test-fork-doc-mask-staging.cpp`（`[doc-mask]`，在 `dsl-run-state-tests` 中，只用主机）；GPU 检查见 errata。

### T19 MoE 路由统计不在重计算回放和分块训练的 KV sweep 中累加

- 文件：`csrc/src/runtime/ops/moe_topk.cpp`（`dispatch_moe_topk` 统计块的条件加上 `(mInReplay || sequence_chunk_kv_sweep()) ? nullptr :`）。
- 反向回放：无冲突。
- 解决：保留这个条件。上游新增别的统计点，改变回放方式（例如回放跳过 MoETopK），或改写分块调度（阶段 A 不再设 `kv_sweep`，或清零不再只在序号 0）时，按 `test_moe_stats_replay.py` 的 pin 和其中的计数模型重新判断；上游给 `step_chunked` 的阶段 A 也设 `kv_sweep` 时，`test_step_chunked_does_not_mark_its_kv_sweep` 失败，删去这个 pin，并更新 errata 中“未修复”一段。上游自己加了判断时删去 T19。
- 测试：`fork/patches/tests/native/test_moe_stats_replay.py`；GPU 检查见 [errata](upstream-errata.md#moe-路由统计在重计算回放和分块训练的-kv-sweep-中重复累加fork-已修复ledger-t19)。

### T20 不能捕获的整步只预热一次（`SUROGATE_FORK_FORCE_GRAPH_WARMUP=1` 恢复上游）

- 文件：`csrc/src/binding/py_train.cpp`（`train_step_graphed` 中 `warmup_full_graph` 改由 `run_warmup` 决定；warmup 块在流同步之后设置 `gs.fork_warmup_done`；一行 include）、`csrc/src/binding/py_train.h`（`sFullStepGraphState::fork_warmup_done`，`reset_capture` 不清它）。逻辑在 `fork/native/include/surogate_fork/full_step_warmup.h`。这个 include 能找到，是因为 `fork/native/cmake/fork_native.cmake` 的 `_surogate_fork_attach_binding` 给 `_surogate` 加上 fork 的 include 根目录；这个挂接由 T17 与 T20 共用，两者中任一仍在时都要保留。
- 反向回放：与 T17 一起回放，`py_train.cpp` 1/1/0，与 T17 是同一个 include 块；`py_train.h` 无冲突。
- 解决：以上游为准，再放回这几行。stack 缩小必须仍在 warmup 块中（第一次执行的步）；warmup 之后对 `has_capture_unsafe_ops()` 的检查保留，作为编译图为空时的后备。上游让 warmup 留下 eager 分支会用到的状态时（例如新的每步计数器），重新判断跳过是否仍逐位相同，不相同就像 EP 那样保留 warmup。上游自己去掉这次重复时删去 T20。
- 测试：`fork/patches/tests/native/test_full_step_warmup.py`；GPU 检查见 [performance.md](performance.md#不能捕获的整步只预热一次)。

### T21 cpu_training 的 CPU AdamW 矩写进 checkpoint

- 文件：`csrc/src/runtime/optimizers/adamw_8bit_optimizer.cpp`（与 T10 共用：`Impl` 中的 `cpu_checkpoint` 成员与 `ensure_cpu_streaming_state()`；`momentum_container()`/`variance_container()` 在 CPU 状态存在时返回它的容器；`on_restore_checkpoint()` 开头调用 `finish_load()`；`prepare_for_checkpoint_load()` 在 `is_streaming_grads()` 时布置主机状态并在 `init_state` 之前返回；`step_cpu_streaming()` 按 `cpu_checkpoint.slots()` 遍历）、`csrc/src/runtime/training/checkpoint.cpp`（`load_checkpoint` 中读 `adam.m`/`adam.v` 之前各一处 `require_complete` 调用和一行 include）、`csrc/src/utilities/safetensors.cpp`（`write_tensor` 与 `write_raw` 中 `is_pageable_host` 的分支和一行 include）。逻辑在 `fork/native/src/cpu_adamw_checkpoint.cpp` 与 `fork/native/include/surogate_fork/`，由 `fork_native.cmake` 编译进 `surogate-common`。
- 解决：上游改写这些函数时以上游为准，再把调用点放回；pin 按函数体定位。上游改了 `checkpoint.cpp` 中优化器文件的文件名时，`require_complete` 的文件名要跟着改（pin 检查两者相同）。上游自己把 CPU 矩交给容器时，删去 T21 的容器与布局，但要保留缺少矩时的拒绝（上游的读取器跳过缺少的名字），或者确认上游已经这样做。`build_layout` 同时带着 T10 的 tied 去重（T21 把它从 `step_cpu_streaming` 移到这里）：删去布局时，步循环必须继续跳过已见过的 master，否则 tied 的 `lm_head`/embedding master 每步更新两次（T10 的缺陷）；`test_tied_lm_head.py` 的 pin 这时改为检查步循环。上游改变 `SafeTensorsReader::load_tensors` 跳过缺少名字的行为、主机目标的 pread 路径、`allocate_run_state` 中打开流式梯度的时机，或 trainer 传入的 `step + 1` 时，pin 会失败，按失败信息核对 T21 的假设。
- 测试：`fork/patches/tests/native/test_cpu_adamw_checkpoint.py`（`fork/dev test patches`）；其中的主机检查需要 CUDA 工具包与 fmt、nlohmann_json 头文件，没有时跳过。GPU 上的检查见 [upstream-errata.md](upstream-errata.md#cpu_training-的全量训练不保存-cpu-adamw-的矩fork-已修复ledger-t21) 的验证段。

### T22 cuDNN SDPA 使用 op 的 softmax_scale

- 文件：`csrc/src/runtime/attention/attention_kernels.h`（`attention_forward_cudnn` 与 `attention_backward_cudnn` 的 5 个声明末尾加 `float scale`）、`attention_cudnn.cpp`（BF16 前向与反向的签名，`attn_scale_cpu` 取 `scale != 0.0f ? scale : 1.f / sqrtf(HS)`）、`attention_custom.cu`（FP32 前向与反向的签名和传给 `attention_gpu_forward`/`attention_gpu_backward` 的比例；Tensor 重载的签名，两个分支都传 `scale`）、`backend_cudnn.cpp`（`forward()`、`backward()` 的三处调用传 `p.softmax_scale`）。缺陷与证据见 [upstream-errata.md](upstream-errata.md#cudnn-注意力忽略-softmax_scalegemma3-27b-的全局层按-1sqrt128-训练fork-已修复ledger-t22)。
- 反向回放：4 个文件都是 0/0/0。90 天内上游只改过 `attention_kernels.h`（2 次，flash_varlen 与 kvprefix 反向声明的 `dq_splits`）和 `backend_cudnn.cpp`（1 次，`supports()` 拒绝非因果），都不在 T22 的行附近；`attention_cudnn.cpp` 与 `attention_custom.cu` 上游最后一次修改在 2026-04。
- 解决：以上游为准，再把 `scale` 参数和这几处传递放回。上游新增 cuDNN 封装的调用方时，同样传入 op 的比例。上游让 `attn_scale` 不再是 pass-by-value，或把比例放进图缓存的键时，按新代码重新判断（pin 会失败）。上游自己传递了比例时，删去 T22。`flash_attention.cpp` 中 `MoeRolloutParity` 置空 `cudnn_handle` 的做法 fork 没有改动。
- 测试：`fork/patches/tests/native/test_cudnn_softmax_scale.py`（`fork/dev test patches`，不需要 GPU；探针按源码原样编译 `CuDNNAttention` 与各封装，函数改名或签名变化时它在提取或编译时失败，按新代码调整测试中的桩）；GPU 检查见 errata，它用同一目录的 `t22_attention_dump_check.py` 比较 `flash_attention.cpp` 转储的第 5 层 attention 张量。上游改了转储的名字、格式或位置时，同一个测试文件中的 pin 失败，按新代码改脚本。

### T23 交叉熵 kernel 与 FP8 量化循环的 64 位下标

- 文件：`csrc/src/kernels/fused_classifier.cu`（`cross_entropy_forward_kernel`、`cross_entropy_backward_kernel`、`chunked_cross_entropy_forward_kernel`、`chunked_cross_entropy_backward_kernel` 中 7 处 logits/dlogits 下标写成 `static_cast<int64_t>(行号) * P + i`）；`csrc/src/recipes/fp8_hybrid/kernels/quant.cu`（`reduce_abs_max_kernel` 与三个 `quantize_with_abs_max_kernel` 的 grid-stride 循环下标由 `int` 改为 `long`，共 4 行）。缺陷与证据见 upstream-errata.md 的[交叉熵一节](upstream-errata.md#交叉熵-kernel-按-int-计算行偏移一个-lm-head-分块超过-231-个-logits-时越界读写fork-已修复ledger-t23)与[量化一节](upstream-errata.md#fp8-abs_max-与量化-kernel-的循环下标是-int一次处理约-231-个元素时越界读写fork-已修复ledger-t23)。
- 反向回放：0/0/0。90 天内上游改过 `fused_classifier.cu` 4 次（`c58d8b6c` 分块 GRPO 引擎，`87d55b15` 与 `9cd58353` 候选集目标，`26b2dec1` GRPO 按 loss_scale 归一化），都不在 T23 的 7 行附近（最近的是 `87d55b15` 紧接在分块反向 kernel 之后插入的候选集 kernel，离 `:788` 约 15 行）；30 天内 1 次（`26b2dec1`），14 天内没有。`quant.cu` 也是 0/0/0：90 天和 30 天内上游改过它 2 次（`5bd574f6` 与 `8b2aaee6`，2026-09-24，2 的幂 FP8 scale），其中 `5bd574f6` 给三个量化 kernel 的参数表加了 `bool pow2`，并改了 FP8 版本的 scale 计算，离 T23 改的循环行 3 到 7 行，`8b2aaee6` 只改注释与 `fp8_scale_from_amax`；14 天内没有。
- 解决：以上游为准，再把这几处的 `static_cast<int64_t>` 放回；上游新增按行索引 logits 的 kernel，或改写这四个 kernel 时，同样在乘法前转成 64 位。`quant.cu` 中再把这四个循环的下标改为 `long`；上游新增以 `long N` 为界的 grid-stride 循环时，同样用 `long` 下标。上游自己改成 64 位时删去对应的部分，两部分都改了时删去 T23。
- 测试：`fork/patches/tests/native/test_cross_entropy_row_offsets.py` 与 `fork/patches/tests/native/test_fp8_quant_grid_stride.py`（`fork/dev test patches`，不需要 GPU；探针按源码原样编译这四个交叉熵 kernel、`prepare_softmax_blockwide3` 与 `kernels.h` 的分块常量，以及 `reduce_abs_max_kernel`、FP8 的 `quantize_with_abs_max_kernel`、`fp8_scale_from_amax`、两个启动函数中计算 block 与 grid 的两行和 `utils.h` 的 FP8 常量；函数改名、签名或启动配置变化时它在提取或编译时失败，按新代码调整探针）；GPU 检查见 errata 的两节。

### T24 NVFP4 Four Over Six 的 SR、存储比例编码与图重放的 SR 噪声

- 文件：`csrc/src/recipes/nvfp4/kernels/quant_nvfp4_4o6.cu`（一行 `#include`；`quantize_nvfp4_4o6_cutlass_auto_scale` 与 `_from_amax` 在 `switch (error_metric)` 之前转给 `surogate_fork::nvfp4::quantize_4o6`，`quantize_nvfp4_4o6_stochastic_cutlass_auto_scale` 转给 `quantize_4o6_stochastic`，各自在 `*_LEGACY` 开关之后）、`quant_nvfp4_cutlass.cu`（一行 `#include`；`quantize_nvfp4_stochastic_cutlass_kernel` 与 `_auto_kernel` 末尾加 `bool graph_generation`，`curand_init` 的 offset 取 `surogate_fork::sr_graph::curand_offset(graph_generation)`；启动它们的三个函数在启动前取 `use_generation(stream)`，之后调用 `advance`）。kernel 本身在 `fork/native/src/nvfp4_4o6.cu`，算术在 `fork/native/include/surogate_fork/nvfp4_4o6_arith.h`。缺陷与证据见 [upstream-errata.md](upstream-errata.md#nvfp4-随机舍入与-four-over-six-块比例的缺陷fork-已修复ledger-t24)。
- 反向回放：`quant_nvfp4_4o6.cu` 1/0/0，90 天的冲突块来自上游 `9f7d3705`（2026-08-02，新增 `quantize_nvfp4_4o6_cutlass_from_amax`，T24 在其中放了一处转发）；`quant_nvfp4_cutlass.cu` 0/0/0，上游最后一次修改在 2026-04。`quant_nvfp4_4o6_sm100.cu`（legacy 路径，fork 未改）上游最后一次修改也在 2026-04。
- 解决：以上游为准，再把转发和代数参数放回；pin 按函数体定位，会指出缺了哪一处。上游自己修好 SR 的无偏性、编码比例或图中的种子时，删去 fork 的对应部分。上游给 SR kernel 增加启动函数时，同样传入代数并调用 `advance`。
- `files` 之外的依赖：fork kernel 从 `quant_nvfp4_4o6_sm100.cu`（fork 未改，是 legacy 路径，测试中的模拟按它建模）复制了 4/6 张量比例 1536、线程布局、CUTLASS 比例布局（`cutlass_scale_index`）、误差度量、PTX 转换和 4/6 选择，还必须与 `quant_fp4.cu` 中 `compute_fp4_alpha_4o6` 的 1536·1536、`nvfp4_recipe.cpp` 对 4/6 操作数调用它的两处，以及 `matmul.cpp` 中 `derive_streamed_nvfp4_wt` 的 `1536.0f` 一致。第 3 步的报告只按各 topic 的 `files` 归组上游提交，这些文件的提交不会出现在 T24 下（`matmul.cpp` 的出现在 T4 下）。信号是第 8 步 `fork/dev test patches` 中的两个 pin：`test_upstream_code_the_fork_kernels_copied_is_unchanged` 对 `quant_nvfp4_4o6_sm100.cu` 去掉注释、合并空白后的代码取 sha256（只改注释不触发），并逐行检查上面的 1536 与两处调用；`test_upstream_kernels_are_what_the_emulation_models` 指出模拟依据的哪一行变了。失败时用 `git diff <SM100_CODE_AT> HEAD -- <文件>`（`SM100_CODE_AT` 是测试中记录摘要时的上游提交）看上游改了什么，判断 fork kernel 和模拟是否跟进，再在测试中记下新的摘要和提交。pin 看不到的变化，例如 recipe 改了何时使用 4/6 的量化与 alpha，或 CUTLASS 升级（`csrc/CMakeLists.txt`，提交出现在 T5 下）改了 `Sm1xxBlkScaledConfig`，要在第 3 步之后用 `git log HEAD..upstream/main -- csrc/src/recipes/nvfp4/ csrc/src/runtime/ops/matmul.cpp` 自己看一遍。
- 测试：`fork/patches/tests/native/test_nvfp4_4o6.py`（`fork/dev test patches`，不需要 GPU；主机检查需要 C++17 编译器，找到 CUDA 头文件时多两项对照）；GPU 主机上 `fork/dev test native`（`integration-tests '[nvfp4-4o6]'`）与 errata 中的训练 A/B。

### T25 GPT-OSS 预量化 LoRA 计算冻结专家的输入梯度

- 文件：`csrc/src/runtime/ops/moe_grouped_gemm_gate_up.cpp` 与 `moe_grouped_gemm_down.cpp`（各一行 `#include "surogate_fork/gpt_oss_prequant_dgrad.h"`；`dispatch_moe_grouped_gemm_gate_up_backward` 与 `dispatch_moe_grouped_gemm_down_backward` 中 `skip_base_backward` 的条件末尾加 `&& surogate_fork::gpt_oss_prequant_skip_expert_dgrad_requested()`）。开关 `SUROGATE_GPT_OSS_PREQUANT_SKIP_EXPERT_DGRAD` 默认关闭，打开时恢复上游的跳过。缺陷与证据见 [upstream-errata.md](upstream-errata.md#gpt-oss-预量化-checkpoint-的-lora-训练跳过冻结专家的输入梯度fork-已修复ledger-t25)。
- 反向回放：0/0/0。90 天内上游改过这两个文件各 7 次（同一组提交：`820c0071`、`c4e174e6`、`cb11e489`、`5c5a6e6e`、`5b6e6f06`、`b05de03e`、`735b8e8f`），30 天内 2 次（`820c0071`、`c4e174e6`），14 天内没有；都不在 `skip_base_backward` 的两行和 include 区附近。
- 解决：以上游为准，再把条件末尾的开关调用和 `#include` 放回。上游改写这两个反向函数时，确认冻结专家的 dgrad 在 LoRA + 预量化 + GPT-OSS 时仍然执行（探针会提取 `skip_base_backward` 的定义；变量改名或不再只控制清零分支时测试失败，按新代码调整）。上游自己去掉这个跳过时，删去 T25 和开关头文件。
- 测试：`fork/patches/tests/native/test_gpt_oss_prequant_dgrad.py`（`fork/dev test patches`，不需要 GPU）；GPU 检查见 errata。

### T26 MoE 的 FP8 权重缓存拒绝可训练的专家权重

- 文件：`csrc/src/runtime/executor/compiled_ops.cpp`（`CompiledExecutor::attach_moe_fp8_cache` 中环境变量与形状检查之后、查找缓存之前的 `if (mWeights.is_trainable(weight_name)) return;` 及两行注释）。缺陷与证据见 [upstream-errata.md](upstream-errata.md#moe-的-fp8-权重缓存不拒绝可训练的专家权重fork-已修复ledger-t26)。
- 反向回放：0/0/0。90 天内上游改过 `compiled_ops.cpp` 7 次（`cb11e489`、`582946b6`、`5c5a6e6e`、`5b6e6f06`、`b05de03e`、`735b8e8f`、`c6a099f9`），都不在 `attach_moe_fp8_cache` 中；30 天与 14 天内没有。
- 解决：以上游为准，再把这个 guard 放回查找与分配之前。上游给缓存加上优化器步之后的失效（或自己拒绝可训练权重）时，删去 T26。上游让通用 `moe_grouped_gemm` 产生权重梯度（errata 中未修复的那一处）时，T26 必须保留。
- 测试：`fork/patches/tests/native/test_moe_fp8_cache_trainable.py`（`fork/dev test patches`，不需要 GPU；探针按源码原样编译函数体，函数改名或用到新的成员时它在编译时失败，按新代码补桩）；GPU 检查见 errata。

### T27 FP8 生产者侧预量化自己计算 amax

- 文件：`csrc/src/runtime/ops/fused_residual_rmsnorm.cpp`（`dispatch_fused_residual_rmsnorm`）、`csrc/src/runtime/ops/swiglu.cpp`（`dispatch_swiglu` 的 3D 分支）、`csrc/src/runtime/ops/matmul_swiglu.cpp`（`dispatch_matmul_swiglu`）：预量化块中 `quantize_with_abs_max` 之前各加一行 `abs_max(...)` 和两行注释。这些块目前不可达，当前运行逐位不变。缺陷与证据见 [upstream-errata.md](upstream-errata.md#fp8-的生产者侧预量化使用没有计算过的-amax潜在缺陷fork-已加-guardledger-t27)。
- 反向回放：0/0/0。90 天内上游改过 `fused_residual_rmsnorm.cpp` 2 次（`582946b6`、`282c6412`）、`matmul_swiglu.cpp` 1 次（`9f7d3705`），`swiglu.cpp` 没有改过，都不在预量化块中；30 天与 14 天内三个文件都没有改动。
- 解决：以上游为准，再把每处的 `abs_max(...)` 放回量化之前。上游让生产者 kernel 自己写 amax（传入非空的 `abs_max_ptr` 并先清零）时，删去对应的一行；上游改为 delayed scaling 下也做预量化时，按新代码重新判断（那时 amax 应记录到 scaling state）。上游开始包含 `fp8_matmul.h` 或 `bf16_matmul.h` 时，测试失败，在它们的 JIT 分支补上同样的 `abs_max`。
- 测试：`fork/patches/tests/native/test_fp8_prequant_amax.py`（`fork/dev test patches`，不需要 GPU；探针按源码原样提取三个预量化块，条件或缓冲的写法变了时它在提取或编译时失败，按新代码调整桩）；GPU 检查见 errata。

### T28 训练路径 SharedModelServer 的 FIFO 接纳与客户端离开时中止

- 文件：`surogate/grpo/shared_model.py`，五处：`__init__` 中局部导入 `surogate/_fork/shared_admission.py` 并建 `self.admission = Admission(settings)`；`do_POST` 调用 `owner.admit(body.get("model"), self.connection)`；`admit()` 多一个参数 `connection=None`，在 `with self.condition:` 内、上游的拒绝检查之前调用 `self.admission.wait(self, model, connection)`；`summary()` 加 `**self.admission.summary()`；`_generate` 的 token 循环在每步解码前调用 `self.admission.check_client()`。开关 `SUROGATE_SHARED_SERVER_QUEUE`、`SUROGATE_SHARED_SERVER_ABORT`。另有 `surogate/grpo/native_colocate.py` 一处：紧接 `size_pending_capacity(infer_config, orch_config)` 之后局部导入 `surogate/_fork/colocate_inflight.py` 并调用 `check(infer_config, orch_config, logger)`（开关 `SUROGATE_FORK_COLOCATE_INFLIGHT`，默认 `warn`，两条执行路径都检查在途数是否超过 `max_num_seqs + max_pending_requests`）。缺陷与证据见 [upstream-errata.md](upstream-errata.md#训练路径的-sharedmodelserver-在满载时拒绝-rolloutfork-已修复ledger-t28)。
- 反向回放：90 天前还没有 `shared_model.py`（2026-09-09 加入），30 天与 14 天 0/0。30 天与 14 天内上游都只改过它 1 次（同一个提交 `3debae46`，Rollout Routing Replay），不在 fork 的几行附近；upstream/main `82d42c72` 上没有变化。
- 解决：以上游为准，再把这五处放回。`wait()` 依赖上游 `admit()` 在它之后仍按 `sleeping`、`closed`、`active >= capacity` 回 `Busy`，并在离开时 `notify_all()`；依赖 `begin_training()` 与 `close()` 设置 `sleeping` 并通知同一个 condition；依赖 `do_POST` 把 `ConnectionResetError` 当作客户端离开、不写响应（`ClientDisconnected` 是它的子类）。上游改动其中任何一点时按新代码调整 `shared_admission.py`，测试会指出哪一点。上游自己给这个服务加上排队时，比较两种做法，再决定是否删去 T28。
- 测试：`fork/patches/tests/grpo/test_shared_admission.py`、`fork/patches/tests/grpo/test_colocate_inflight.py`（`fork/dev test patches`，不需要 GPU；后者在上游改动 `capacity.py` 的推导或 `size_pending_capacity` 的调用位置时指出），以及上游的 `tests/grpo/test_shared_model.py` 等在两种模式下都应通过。真实模型与满载下的行为只能在 GPU 上确认，见第 11 步。

### T29 原生 GRPO SharedServer 睡眠前释放保留的 KV

- 文件：`csrc/src/serve/serve/generation_service.cpp`，`GenerationService::begin_shared_training` 中排空循环之后、`engine_->sleep();` 之前的一段：读取 `SUROGATE_SHARED_SLEEP_KEEP_KV` 的静态 `keep_kv`，以及 `if (!keep_kv) { engine_->shrink_kv(); }`。原因与 5090 检查见 [performance.md](performance.md#原生-grpo-sharedserver-睡眠前释放保留的-kvledger-t29)。
- 反向回放：0/0/0。90、30、14 天内上游分别改过 `generation_service.cpp` 76、18、8 次，都不在 `begin_shared_training` 中；upstream/main `82d42c72` 又有 2 次（`53cff5a2`、`82d42c72`），也不涉及共享训练的几个函数，T29 的改动在其上同样适用。
- 解决：以上游为准，再把这一段放回 `sleep()` 之前、`try` 之内。这一改动成立的前提由 pin 检查：训练阶段 `acquire_request_lifetime` 与 `wake_up` 拒绝请求；`publish_shared_adapter` 在 `wake()` 之后、清除 `shared_training_` 之前调用 `shrink_kv()`；`ConcurrentExecutor::shrink_kv` 驱逐归档前缀与每个空闲的保留 lane；`ElasticKvRegion::sleep` 只备份仍有页的 granule。上游让 KV 跨过训练阶段保留（例如发布不再驱逐前缀）时，删去 T29；上游自己在睡眠前驱逐时，也删去 T29。
- 测试：`fork/patches/tests/native/test_shared_sleep_kv.py`（`fork/dev test patches`，不需要 GPU）；行为只能在 GPU 上确认，见 performance.md 与第 11 步。

### T30 重计算回放会重算的 MoE 中间张量不再持久化（`SUROGATE_FORK_MOE_SKIP_REPLAYED_SAVES=1`，默认关闭）

- 文件：`csrc/src/runtime/executor/compiled_ops_save.cpp`：一行 include；匿名命名空间中的 `fork_moe_replay_regenerates`；`save_moe_layer_tensors` 中的 `fork_t30` 运行条件与 MoE 判断之后的 `continue`；`prepare_saved_buffers_for_capture` 与 `save_tensors` 中 `force_persist` 的计算（加上 `!fork_moe_replay_regenerates(...)`）及各自的 `fork_t30`。逻辑在 `fork/native/include/surogate_fork/moe_replay_saves.h`；`surogate-common` 本来就有 fork 的 include 根目录。
- 反向回放：0/0/0。90 天内上游改过 `compiled_ops_save.cpp` 4 次，30、14 天内没有改过。
- 解决：以上游为准，再放回这几处。上游改了 MoE 保存的方式（例如自己加上重计算判断、改为按 slot 保存，或回放不再重新绑定保存列表）时，按 `test_moe_replay_saves.py` 的前提 pin 重新判断；上游自己在回放时跳过这些复制时删去 T30。
- 测试：`fork/patches/tests/native/test_moe_replay_saves.py`；GPU 检查见 [performance.md](performance.md#moe-中间张量不再持久化t30)。

### T31 重计算回放只运行反向会读的 op（`SUROGATE_FORK_REPLAY_DCE=1`，默认关闭）

- 文件：`csrc/src/runtime/executor/compiled_ops_execute.cpp`：一行 include；匿名命名空间中的 `fork_replay_live_mask`；`replay_layer_forward` 中 op 循环之前的 `fork_live`（与 trace）以及循环中跳过 loss op 之后的跳过块（含 FP8 输入预量化标志的消耗）。逻辑在 `fork/native/include/surogate_fork/replay_live_mask.h`。
- 反向回放：0/0/0。90 天内上游改过 `compiled_ops_execute.cpp` 1 次，30、14 天内没有改过。
- 解决：以上游为准，再放回这几处。上游给 matmul 或 view 的前向加上别的副作用（新的就绪标志、按调用计数的状态、回放时的 slot 绑定被反向读取），或改变回放的 op 范围时，按 `test_replay_live_mask.py` 的 pin 重新判断可跳过的 op 类型；上游自己做了回放的活性分析时删去 T31。T31 在 FP8 delayed scaling 下不跳任何 op（除非另开 T131，见下文），而 fp8-hybrid 总是建 FP8 scaling 状态（`dsl_run_state.cpp`），所以它单独只在 bf16 与 nvfp4 下生效；上游改为只在 `fp8_amax_history_len` 需要时才建这个状态时，T31 在 fp8-hybrid 下也会生效，卡上目录的 T31 矩阵（现在只有 bf16 与 fp4）与 `fork/card/profiles/train-lora-fp8.env` 要跟着改（`test_replay_dce_is_not_expected_to_act_under_fp8_hybrid`）。
- 测试：`fork/patches/tests/native/test_replay_live_mask.py`；GPU 检查见 [performance.md](performance.md#回放只运行反向会读的-opt31)。

### T34–T37 冻结权重的 FP8 操作数（四个开关，都默认关闭）

- 文件与改动：`csrc/src/runtime/ops/matmul.cpp` 包含 `surogate_fork/fp8_frozen_weights.h`；`dispatch_matmul` 的 FP8 块先设 `ctx.inp_quant`，再调用 `fork_fp8_forward_decision`，按它的 `skip_resolve` 绑定 `b_template` 或 `resolve_weight()`，缓存查找之后若无图像调用 `fork_fp8_image(..., false, fork_temps)`，`forward_matmul` 之后若 `fork_temps.owns(ctx.cached_weight)` 清空它；`dispatch_matmul_backward` 在解析权重前调用 `fork_fp8_dgrad_decision`，W^T 缓存查找之后加上 T35 的前向图像查找（只对 `forward_image_serves_dgrad` 允许的非方阵权重）、`fork_fp8_image(..., true, fork_temps)` 与“没有图像就照上游解析”的一行；`fork_temps`（`ScopedTemps`）在两处 recipe 调用所在的块里。`csrc/src/runtime/executor/compiled_ops.h` 在 `namespace dsl` 之前前置声明三个 fork 类型，在缓存指针之后声明 `mForkFp8Frozen` 与三个成员（定义在 `fork/native/src/fp8_frozen_dispatch.cpp`）。`csrc/src/runtime/executor/graph_executor.h` 前置声明 `CachePlan` 并加 `mForkFp8CachePlan`；`graph_executor_weight_cache.cpp` 包含同一个 fork 头文件，`fp8_weight_cache_enabled()` 的 Auto 分支在放不下时生成计划，两个 priming 循环各一行过滤（T35）。`csrc/src/recipes/fp8_hybrid/fp8_hybrid_recipe.cpp` 的 `bf16_fallback` 开头在权重没有数据时抛出（T36/T37）。
- 冲突面（不是反向回放，是只读统计）：`git log --since=<日期> 282f99012a78 -- <文件>` 在 merge base 之前 90/30/14 天内的上游提交数为 `matmul.cpp` 5/0/0、`fp8_hybrid_recipe.cpp` 1/0/0、`graph_executor_weight_cache.cpp` 5/2/0、`compiled_ops.h` 10/1/0、`graph_executor.h` 7/2/0。这四个 topic 还没有提交，反向回放要在提交后做，结果记进 ledger 的 `conflict_history`。
- 解决：以上游为准，再把上面的调用点放回原处。`fork_fp8_dgrad_decision` 与 `fork_fp8_forward_decision` 照抄了 recipe 的进入条件：上游改了 `dispatch_matmul_backward` 进入 recipe 的条件、FP32 router 分支、`ctx.allow_fp8` 与 E5M2 缓冲的判断，或 `FP8HybridRecipe` 的 descriptor 判断与分支顺序时，`test_the_dispatch_restates_the_recipe_conditions` 失败，要同步修改 `fork/native/include/surogate_fork/fp8_frozen_policy.h` 的 `forward_facts` / `dgrad_facts`（与主机检查 `facts_*` 中照写的上游条件）以及 `fp8_frozen_dispatch.cpp` 的读取（`test_the_dispatch_reads_are_pinned`），否则 T36/T37 可能在 recipe 还要读 BF16 权重时跳过了解析。上游改了 `backward_matmul` 区分缓存图像布局的形状判断（`cached_is_transposed` 与 (N,K) 分支）时，同一个测试失败：按新的判断重新确定哪些前向图像可以交给 dgrad（`forward_image_serves_dgrad` 与主机检查 `recipe_dgrad_layout`）。上游改了反量化或 FP8 量化 kernel 的表达式（`block_quant.cu`、`bnb_quant.cu`、`quant.cu` 的 `fp8_scale_from_amax`）时，`test_the_arith_header_copies_the_upstream_expressions` 或主机检查失败，要同步修改 `fork/native/include/surogate_fork/fp8_frozen_arith.h` 与 `fp8_frozen_direct_kernels.cuh`。上游改了 Auto 规则（`fp8_weight_caches_fit` 的候选或余量）时，T35 的候选收集要跟着改。上游自己加了 amax 缓存、分层缓存或跳过反量化时，比较两种做法，再决定是否删去对应的 topic。
- 测试：`fork/patches/tests/native/test_fp8_frozen_weights.py`（`fork/dev test patches`，需要 C++17 编译器，找得到 CUDA 头文件时多一项与 `cuda_fp8.h` 的对照；不需要 GPU）；GPU 上的行为与速度见 [performance.md](performance.md#冻结权重的-fp8-操作数)。

### T50 原生 SFT 的打包评估（`SUROGATE_FORK_EVAL_PACKING`，默认 `off`）

- 文件：`surogate/train/trainer.py`，两处：`SurogateTrainerWrapper.__init__` 中 `self.config = config` 之后局部导入并调用一次 `eval_packing_mode()`（只检查取值，不合法时在训练开始之前报错）；`SurogateTrainerWrapper.run_evaluation` 的 docstring 之后、`if max_steps == 0` 之前，局部导入 `surogate/_fork/packed_eval.py` 的 `run_evaluation` 并调用 `fork_evaluation(self, in_tokens, out_tokens, pos_ids, max_steps)`，结果不是 `None` 时返回它（`off` 时总是 `None`）。与 T10 共用这个文件，互不相邻；构造函数中的一处紧跟 T100 的 `prepare_attempt`。原因与 5090 检查见 [performance.md](performance.md#原生-sft-的打包评估ledger-t50)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T50 的 `conflict_history`。
- 解决：以上游为准，再把这几行放回 `run_evaluation` 开头，把检查放回构造函数。模块依赖的前提由测试 pin 检查：评估集按每行一个样本补齐写出；`DslModel::validate` 从传入的位置取文档几何；`execute_eval` 用 all-reduce 后的有效 token 数除 loss；`MultiGPUPyTrainer::validate` 按 `host_batch_row_for_local_rank` 选行块（`engine_rows` 照它计数）；T18 的精确几何；`RowPacker` 的 `add_batch`/`build` 与 `PackedStep` 的字段；`run_evaluation` 对 loader 的 `set_state`/`has_next`/`load_batch` 调用方式。上游改动其中任何一点时按新代码调整 `packed_eval.py`。上游自己打包评估或改成按 token 加权时，比较两种做法，再决定是否删去 T50。
- 测试：`fork/patches/tests/native/test_packed_eval.py`（`fork/dev test patches`，不需要 GPU）；速度与 GPU 上的 loss 一致性见第 11 步。

### T46 服务端 NVFP4 通用形状的单 token GEMV（`SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED=1`，默认关闭）

- 文件：`csrc/src/serve/ops/linear_add/nvfp4/nvfp4_linear_add_plan.cpp`（include `surogate_fork/nvfp4_generic_gemv_fused.h`；`resolve_route` 在 hidden-2560 的 GEMV 判断之后对 fork 路线答 `A16`；`nvfp4_linear_add_dispatch` 开头调用 `nvfp4_generic_gemv_add_residual`）；`csrc/src/serve/ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_plan.cpp`（include；`nvfp4_gdn_input_workspace_capacity_bytes` 的通用形状分支在 fork 路线时返回 0；`nvfp4_gdn_input_dispatch` 在 2560 的 GEMV 之后以 qkv、z 两段调用 `nvfp4_generic_gemv_segments`）；`csrc/src/serve/ops/attn_input_proj/nvfp4/nvfp4_attn_input_plan.cpp`（include；`nvfp4_attn_input_dispatch` 在 2560 的 GEMV 之后以 q、k、gate、v 四段调用它）。fork 自有：`fork/native/include/surogate_fork/nvfp4_generic_gemv_fused.h`、`nvfp4_generic_gemv_outputs.cuh`、`fork/native/serve/nvfp4_generic_gemv_fused.cu`，以及 `fork_native.cmake` 的 `_surogate_fork_attach_serve()` 中的一行源文件与 GPU 测试的接线。原因与 5090 检查见 [performance.md](performance.md#服务端-nvfp4-通用形状的单-token-gemvledger-t46)。
- 反向回放：90 天前这三个文件都不存在；30 天与 14 天前 0/0。
- 解决：以上游为准，再把上面各处放回，位置都在 hidden-2560 的 GEMV 判断之后、通用形状的 W4A4 路线之前。fork 单元按上游 `nvfp4_gemv.cu` 的 `launch_generic` 启动同一个 kernel（`Nvfp4GemvKGeometry`、`Nvfp4GenericDecodeSchedule`、grid 为 `weight.n / kRowsPerCta`），只换输出形式；上游改动 `launch_generic`、`nvfp4_gemv_kernel` 的行映射或 store、`Nvfp4AddResidualEpilogue`、`nvfp4_generic_gemv_k` 或通用 W4A4 路线切分注意力父矩阵的顺序时，`test_nvfp4_generic_gemv_fused.py` 的 pin 或探针失败，按新代码调整 fork 单元。上游自己让这三个 op 在一个 token 时走通用 GEMV 时，比较两种做法，再决定是否删去 T46。
- 测试：`fork/dev test patches`（`fork/patches/tests/native/test_nvfp4_generic_gemv_fused.py`：用截取的三个 plan 的路由函数编译的路由探针、用截取的 kernel 行映射编译的输出探针、源码 pin，不需要 GPU）；GPU 主机上 `make serve-test-build` 后在 `csrc/build-serve` 中运行 `ctest -R '^sinfer_nvfp4_generic_gemv_fused'`。

### T66 派生平面投影不算只做 gather 的 token embedding（`SUROGATE_FORK_SERVE_SKIP_EMBED_PROJECTION=1`，默认关闭）

- 文件：`csrc/src/serve/targets/registry.cpp`，`projected_derived_residency_bytes` 中三行（读开关、判断 `binder.has("text/output_head")`、循环条件中的 `surogate_fork::serve_derived_projection::excluded`）和对 `surogate_fork/serve_derived_projection.h` 的 include（同一个文件里还有 T68 的一处 hook 与 include）。fork 头文件目录由 `fork_native.cmake` 的 `_surogate_fork_attach_serve()` 加到 `sinfer_engine`。原因与 5090 检查见 [performance.md](performance.md#服务端启动时的固定显存嵌入投影采样表与对话-checkpoint)。
- 反向回放：90 天前没有这个路径；30 天（`52349be1`）与 14 天（`7076a14a`）0/0，这两段时间上游改过它 8 次与 4 次。
- 解决：以上游为准，再把三行放回循环。上游给投影加名字过滤或按 consumer 计算时，比较两种做法，再决定是否删去 T66。前提由 pin 检查：服务端源码中 token embedding 的每处用法都是 gather、绑定、LoRA 登记或只在没有 `text/output_head` 时才走的 tied 回退；上游新增一种用法（例如在它上面跑 GEMM）时 `test_every_token_embedding_use_is_a_gather_a_binding_or_the_tied_fallback` 失败，读新的用法再决定。
- 测试：`fork/patches/tests/native/test_serve_derived_projection.py`（`fork/dev test patches`，不需要 GPU）；KV 容量的变化只能在 GPU 上确认。

### T67 采样表的列池（`SUROGATE_FORK_SERVE_SAMPLING_ROW_POOL=K`，默认每个 lane 一列）

- 文件：`layouts_impl.h`（`persistent_layout` 中 `sampling token counts` 与 `sampling logit bias` 的列数，与 T68 共用这个文件）；`program.h`（`sampling_rows` 成员与 include）；`program_impl.h`：绑定后 `sampling_rows.reset`，绑定后打印池的 `startup_note`，`can_admit_lane` 与 `can_admit_lane_after_retained_eviction` 各一行（`admits_or_warn`：池满第一次拒绝时警告一次），`start_prefill_lane` 的 `try` 内的 `assign` 与 bias 列，`install_sampling` 的列与清零条件，两处变为 `Complete` 的地方与 `clear_lane` 的 `release`，以及 `needs_sampling_row`。
- 反向回放：90 天前没有这些路径；30 天与 14 天三个文件都是 0/0，这两段时间上游分别改过它们 11/4、10/7、20/9 次。
- 解决：以上游为准，再把各处放回。上游新增请求在 lane 上结束的地方（新的 `Lifecycle::Complete` 或 `Empty` 赋值）时，`test_program_hooks` 的计数失败：在那里加 `sampling_rows.release`。上游改动 `install_sampling` 的 penalty 判断、新增按 lane 下标读这两张表的代码，或 kernel 不再经 `SamplingConfig` 的可空指针读它们时，`test_penalty_test_matches_install_sampling` 或 `test_tables_are_read_only_through_nullable_config_pointers` 失败，按新代码调整 `sampling_row_pool.h`。
- 测试：`fork/patches/tests/native/test_sampling_row_pool.py`；开关打开时上游的 `tests/serve/test_sampling_constraints.py`（GPU）也应通过。

### T68 对话 checkpoint 按使用计费（`SUROGATE_FORK_SERVE_ELASTIC_CHECKPOINTS=1`，默认关闭）

- 文件：`layouts_impl.h`（`device_reservation_bytes` 中 checkpoint 一项改为 `elastic_checkpoints::device_charge_bytes`）；`decoder_state.cpp`（`DecoderCheckpointStore` 的成员、区域的 `cap_pages`/`overcommit`/`headroom_bytes`、`try_acquire_checkpoint` 的网关与显存不足时的回退、`can_acquire_checkpoint` 的网关、`release_checkpoint` 的配额归还，网关的派生平面预留 `derived_outstanding`）；`registry.cpp`（`construct_registered` 中 `elastic_kv` 一行之后的 `note_derived_projection` 与 include，与 T66 共用这个文件）。
- 反向回放：90 天前没有这些路径；30 天与 14 天 0/0，这两段时间上游改过 `decoder_state.cpp` 1 次与 0 次。
- 解决：以上游为准，再把各处放回。pin 检查这一改动依赖的上游行为：`cap_pages = 0` 表示全部页；`try_entitle` 每次拒绝都标记设备压力（所以 fork 先自己判断）；拿不到 slot 时捕获延后、恢复路径只在 `can_acquire_checkpoint` 之后接纳；`try_acquire_checkpoint` 的调用者只有四处；`--enforce-eager` 时 `prepare_graphs` 不预热平面、平面注册表拒绝后不再重试、图准备把 `w8_derived_plane_bytes() + marlin_plane_bytes()` 当作平面字节（`test_derived_plane_premises`）。上游把派生平面的预留放进 elastic 账本、或改为启动时就派生全部平面时，删去 `derived_outstanding` 这一项与 `registry.cpp` 的 hook。上游改动 `try_entitle` 的公式时，`test_gate_matches_try_entitle_and_the_27b_scenario` 失败（它把上游的函数原样编译作参照），按新公式改 `elastic_checkpoints::gate_admits`。上游自己不再按 lane 全额计费 checkpoint 时，删去 T68。
- 测试：`fork/patches/tests/native/test_elastic_checkpoints.py`；上游的 `sinfer_conversation_checkpoints_test`（GPU）在开关打开时也应通过（它的 capacity 为 1，承诺与上游相同）。

### T62、T63 GGUF 解码的融合启动（`SUROGATE_FORK_GGML_FUSED_PROJECTIONS=1`、`SUROGATE_FORK_GGML_NORM_Q8=1`，默认关闭）

- 文件：`csrc/src/serve/ops/linear/ggml/ggml_dispatch.cpp`（T62 与 T63：include 一行；T63：`scratch_bytes()` 的返回值加上 `planes_bytes()`，让 `prepare_graphs` 把融合 norm 的平面缓冲从图的数字里减去；`ggml_linear_projections` 中取绑定的平面、改为下标循环并在逐个 `linear_prequantized_launch` 之前尝试 `dense_decode_ranges_launch`；`ggml_swiglu` 的非融合路线取绑定的平面并把 gate/up 合成一次启动）、`ggml_swiglu.cu`（T63：`swiglu_decode_launch` 有绑定的平面时不量化）、`family/impl/runtime/residual_policy.h`（T63：默认的 `attention_norm` 与 `post_mixer_norm` 先调用 `rmsnorm_q8`）、`family/impl/runtime/text_context_impl.h`（T63：`attn_mix` 与 `mlp_tail` 各开一个 `NormQ8Window`，紧接着投影或 post-mixer 之后 `close()`）。kernel 在 `fork/native/serve/ggml/ggml_decode_fusion.cu`，主机可测的逻辑在 `fork/native/include/surogate_fork/` 的 `ggml_decode_ranges.h`（T62）、`ggml_norm_q8.h` 与 `ggml_q8_planes_arith.h`（T63）。原因与 5090 检查见 [performance.md](performance.md#gguf-解码的融合启动)。
- 反向回放：90 天前四个文件都不存在；30 天与 14 天 `ggml_dispatch.cpp`、`ggml_swiglu.cu`、`residual_policy.h` 0/0，`text_context_impl.h` 1/1（`mlp_tail` 的 `close()` 紧跟在上游后来加入的 Rollout Routing Replay 块之后）。
- 解决：以上游为准，再把这几处放回；窗口必须只包住 norm 和读它的投影（测试检查两次 `close()` 的位置）。fork 的 kernel 复制了上游的 `dense_decode_kernel` 存储、`rmsnorm_cta_bf16x2_kernel` 与 `rmsnorm_d2048_bf16x2_kernel` 的主体（在 `ggml_decode_fusion.cu`），`ggml_norm_q8.h` 复制了 `rmsnorm_cta_block` 与 `kRmsCtaMaxPairs` 并镜像 `launch_rmsnorm` 的路由，`ggml_decode_ranges.h` 镜像 `run_dense` 的行 kernel 条件（主机检查把它与从 `ggml_linear.cu` 取出的条件原文比较）。测试对这些上游代码做摘要 pin：同步后 pin 失败时，把上游的改动搬进对应的文件（新的规约顺序、新的 kernel 路由），再更新摘要；上游自己合并了这些启动时，删去对应的 topic。
- 测试：`fork/patches/tests/native/test_ggml_decode_fusion.py`（`fork/dev test patches`，不需要 GPU；找到 nvcc 时比较 SASS 的浮点指令数）；GPU 主机上 `ctest -R '^sinfer_fork_ggml_decode_fusion_test$'`（`make serve-test-build` 之后，在 `csrc/build-serve` 中）。

### T58 GGUF K-quant 多列解码（`SUROGATE_SERVE_GGML_DECODE_COLUMNS`，默认关闭）

- 文件：`csrc/src/serve/ops/linear/ggml/ggml_dense_decode.cuh`（`dense_k_dots` 的 `static_assert` 从 `Columns == 1 || Columns == 2` 放宽到 1..8，只此一行）；`csrc/src/serve/ops/linear/ggml/ggml_linear.cu`（紧跟自身头文件的 include `surogate_fork/ggml_decode_columns.h`；`run_dense` 的 K-quant 分支在 `quantize_q8_1_planes_launch` 之后、`const auto launch = [&]<class Codec>()` 之前调用 `surogate_fork::ggml_decode_columns_linear`，返回 true 时 `CUDA_CHECK(cudaGetLastError()); return;`）；`csrc/src/serve/ops/linear/ggml/ggml_swiglu.cu`（同样的 include；`swiglu_decode_launch` 在量化之后调用 `surogate_fork::ggml_decode_columns_swiglu`，同样返回）。kernel 在 `fork/native/serve/`，原因与 5090 检查见 [performance.md](performance.md#gguf-k-quant-多列解码ledger-t58)。
- 反向回放：用 `patch --dry-run` 把三个文件的改动放到 `282f9901` 及其前 14 天（`7076a14a`）、30 天（`9cde91c4`）的版本上，全部可以应用（两处 include 带 fuzz 1）；90 天前 `ops/linear/ggml/` 还不存在。上游最近一次改 `ggml_linear.cu` 是 2026-10-21，另外两个文件是 2026-09-12。
- 解决：以上游为准，再把三处放回。上游改了 `dense_k_dots` 的算术（分区、归约树、activation 平面的布局）时，`fork/native/include/surogate_fork/ggml_columns_dot.cuh` 的 lean kernel 必须同样修改：`test_ggml_decode_columns.py` 从上游源码截取 `dense_k_dots` 与 codec 成员编译探针，两者不再逐位相同时失败。上游把 K-quant 的 decode 路线（`dense_decode_kernel` 的条件、tile 的宽度）或 `swiglu_decode_admits` 改动时，钩子的位置不变（仍在量化之后、上游路线之前），但要重新确认 `ggml_decode_columns_policy.h` 的默认值（T=2 全部行、T≥3 行数大于 4096）仍然只接管会重读权重或占用不足的路线。上游自己做了一权重多列的 K-quant decode 时，删去 T58 的三处与 fork 文件并更新 ledger。
- 测试：`fork/dev test patches`（`fork/patches/tests/native/test_ggml_decode_columns.py`：路由策略、与上游 `dense_k_dots` 的逐位对照、钩子与接线的源码 pin）；GPU 主机上 `make serve-test-build`，再在 `csrc/build-serve` 中运行 `ctest -R '^sinfer_linear_ggml_k(_columns_.*)?_test$'`（上游条目加 fork 登记的三个开关条目）。

### T42 服务端 nucleus 与宽采样的 FP32 归一化（`SUROGATE_SERVE_SAMPLER_FP32=1`，默认关闭）

- 文件：`csrc/src/serve/ops/launcher/sampling.cu` 与 `csrc/src/serve/ops/launcher/speculative_round.cu`，各一行 include（`surogate_fork/sampler_fp32.cuh`、`surogate_fork/sampler_fp32_speculative.cuh`）和一行启动：`surogate_fork::sampler::select(sampling_wide_kernel)<<<...>>>(...)`、`surogate_fork::sampler::select(speculative_accept_wide_kernel)<<<...>>>(...)`。原因与 5090 检查见 [performance.md](performance.md#服务端-nucleus-与宽采样的-fp32-归一化ledger-t42)。
- 反向回放：两个文件 90 天前不存在，30、14 天为 0/0。
- 解决：以上游为准，再放回 include 和 `select(...)` 包裹的启动行。fork 的两个 kernel 是上游 `sampling_wide_kernel`（`ops/kernel/sampling_sorted.cuh`）与 `speculative_accept_wide_kernel`（`ops/kernel/speculative_round.cuh`）的副本，fork 改写了上游的 `sampling_untruncated_exact`、`exact_sum`（`sampling_exact.cuh`）与 `sampling_sorted`。这些上游文件不在 T42 的 `files` 中，同步报告不会把它们的提交列在 T42 下，信号是 `fork/patches/tests/native/test_sampler_fp32.py`：上游改了两个 kernel 时，“fork kernel 等于上游 kernel 加所列替换”的检查失败，把上游的改动照搬到 fork 的副本；上游改了三个函数时摘要检查失败，比较 `git diff 282f9901 HEAD -- csrc/src/serve/ops/kernel/`，把新的筛选、并列顺序或 RNG purpose 带进 `sampling_untruncated_fp32` / `sampling_sorted_fp32`，重跑主机检查，再更新摘要。上游改变 kernel 签名时编译在 `select()` 处失败。上游自己把这些路线改成 FP32 时，删去 T42。
- 测试：`fork/patches/tests/native/test_sampler_fp32.py`（`fork/dev test patches`，不需要 GPU；其中的设备代码检查从上游的 `sampling_device.cuh`、`sampling_exact.cuh`、`sampling_sorted.cuh`、`sampling_workspace.h`、`math.h` 与 `api/ops/sampling.h` 截取定义，上游改名或改签名时截取失败，按报错把新名字写进 `device_extract()`）；GPU 上的 `ctest -R '^sinfer_(speculative_round(_sampler_fp32)?|sampler_fp32_wide(_on)?)_test$'` 见第 11 步。

### T43 服务端语法掩码的线程池填充与锁页上传（`SUROGATE_SERVE_CONSTRAINT_THREADS=N`，默认 0）

- 文件：`csrc/src/serve/family/impl/runtime/program.h`（include `surogate_fork/constraint_stage.h`、成员 `constraint_stage`、声明 `stage_constraint_masks`）与 `csrc/src/serve/family/impl/runtime/program_impl.h`（绑定 `token_bitmask` 之后构造 stage；`update_constraint` 空检查之后的 `consume`；`update_constraint` 之后的 `stage_constraint_masks` 定义；普通、混合、MTP 与 DFlash 四个逐行循环之前的调用）。原因与 5090 检查见 [performance.md](performance.md#服务端语法掩码的线程池填充与锁页上传ledger-t43)。
- 反向回放：两个文件 90 天前不存在；`program.h` 0/0，`program_impl.h` 1/1（混合轮的那一行调用紧挨着循环头，上游在 282f9901 之前把它写作 `!flash && row < lanes.size()`）。
- 解决：以上游为准，再放回这几处。前提由 `fork/patches/tests/native/test_constraint_stage.py` 检查：调用 `staged_sampling` 的循环恰好四个，每个之前一行是准备调用，混合轮的调用带与循环相同的条件；`update_constraint` 仍是“接受新 token、填充、一次 pageable 拷贝、设置指针”；设备位图张量仍是 [字数, lane]。上游新增调用 `staged_sampling` 的循环时，在它之前加一行同样的调用；上游改变 `update_constraint` 的工作（例如自己并行化或换成锁页内存）时，相应修改 `stage_constraint_masks` 中的填充，或者删去 T43；上游让 `program.h` 被 `sinfer_engine` 以外的目标编译时，在 `_surogate_fork_attach_serve()` 中给那个目标加 fork 头文件目录（pin 会失败并列出文件）。
- 测试：`fork/patches/tests/native/test_constraint_stage.py`（`fork/dev test patches`，需要 CUDA 头文件，没有时跳过主机检查）；主机时间 `fork/native/bench/constraint-fill/run.sh`；GPU 上的检查见 performance.md。

### T38 cpu_training 的 8-bit CPU AdamW 状态（`SUROGATE_FORK_CPU_ADAMW_8BIT=1`，默认关闭）

- 文件：`csrc/src/runtime/optimizers/adamw_8bit_optimizer.cpp`（与 T10、T21 共用：`step_cpu_streaming()` 的槽位循环中、槽位大小检查之后、上游按 dtype 分派的 FP32 矩分支之前的一段：`if (mImpl->cpu_checkpoint.eight_bit()) { mImpl->cpu_checkpoint.step_8bit(...); continue; }`）。状态、布局、格式 v2 与步的分派在 `fork/native/src/cpu_adamw_checkpoint.cpp`，逐元素的循环在 `fork/native/src/cpu_adamw8bit.cpp`。原因、数值与 5090 检查见 [performance.md](performance.md#cpu_training-的-8-bit-cpu-adamw-状态t38)。
- 反向回放：没有做（做这项改动的检出没有 upstream 远程）。合并时按下面的规则检查。
- 解决：以上游为准，再把这一段放回槽位检查之后、上游第一个 `cpu_adamw_step*` 调用之前；pin 检查它的位置。上游改写 GPU 路径的 `kFlashAdamW8bitKernel`（编码、group 大小、更新规则、非有限梯度的处理）时，`fork/native/src/cpu_adamw8bit.cpp` 要跟着改：`test_cpu_adamw8bit_device.py` 把上游 kernel 截取出来编译成 IEEE 的主机 C++，与 fork 的循环比较两次。生产构建（倒数乘法）只按界限比较，公式或运算顺序的小改动（例如 weight decay 移到 Adam 项之前，差 lr·wd 量级；absmax 的下限 1e-12 改成别的值）可能仍在界限之内；按 `SUROGATE_FORK_FLASH8_EXACT_DIVISION` 编译的同一源文件（与 kernel 一样做除法，只用于测试）要求 master、编码与 scale 与截取出的 kernel 逐位相同，上游改了公式或顺序时这一项失败。它只检查截取的 kernel 在 IEEE 运算下的公式，不检查 GPU 构建（融合乘加与 `__powf`）的位。改完运行 `fork/dev test openmp`（`cpu-adamw8bit-contract` 与每个 ISA 一项的 `cpu-adamw8bit-contract-<isa>` 检查 fork 循环与它的标量参照逐位相同）。上游自己把 CPU 步改成 8-bit 状态时，比较两者后决定是否删去 T38；删去时 checkpoint 格式 v2 的文件只能在仍带 T38 的构建上恢复。
- 测试：`fork/patches/tests/native/test_cpu_adamw8bit_device.py` 与 `test_cpu_adamw_checkpoint.py` 中 `flash8_` 开头的主机检查（`fork/dev test patches`），`fork/native/openmp-contract/cpu_adamw8bit_check.cpp`（`fork/dev test openmp`）。

### T39 梯度范数的块交错（`SUROGATE_FORK_CPU_NORM_ILP=1`，默认关闭）

- 文件：没有上游文件的改动。`fork/native/include/surogate_fork/omp_team.h` 的 `ordered_block_sum()` 在开关打开时交错计算几个块的和；上游 `cpu_adamw.cpp` 的 `cpu_gradient_norm_squared()` 通过 T5 的调用使用它。
- 解决：只有上游改写 `cpu_gradient_norm_squared()`、不再调用 `ordered_block_sum()` 时才需要处理（那是 T5 的冲突）；T39 跟着 T5 的调用走。
- 测试：`fork/native/openmp-contract/team_check.cpp`（`fork/dev test openmp` 的 `training-openmp-team`）在每种 lane 数、1–4 个线程下检查开与不开的结果与串行块顺序逐位相同。

### T70 8-bit AdamW 的 BF16 master 随机舍入（`SUROGATE_FORK_ADAMW8_SR_MASTER=1`，默认关闭）

- 文件：`csrc/src/runtime/optimizers/flash_adamw_8bit.cu`（一行 `#include "surogate_fork/adamw8_sr_master.h"` 与 `<type_traits>`；`kFlashAdamW8bitKernel` 与 `kFlashAdamW8bitMultiTensorKernel` 加模板参数 `bool kSrMaster = false` 与结尾参数 `MasterSrKey sr_key`，`if constexpr (kSrMaster)` 的噪声字与存储，`else` 中是上游的 `p[idx] = T(param);`；单张量 kernel 的 `__launch_bounds__` 第二个参数为 `kSrMaster ? 4 : 3`；两个静态启动函数多一个 `sr_key` 参数，BF16 且有 key 时启动 `<T, true>`；上游 BF16 的 multi-tensor 重载传 `lora_key()`；文件末尾 `surogate_fork::bf16_sr::update_bf16` 与 `update_bf16_multi_tensor` 两个启动函数）、`adamw_8bit_optimizer.cpp`（一行 `#include`；BF16 master 的调用改为 `surogate_fork::bf16_sr::update_bf16(..., sr_key.get())`，`sr_key = master_key(slot.name, ...)`）、`surogate/core/config/sft_config.py`（`__post_init__` 中学习率检查之后的局部导入与 `log_bf16_master_note(self, logger)`）。原因与 5090 检查见 [performance.md](performance.md#8-bit-adamw-的-bf16-master-随机舍入)。
- 反向回放（工作区改动，base `282f9901`）：`flash_adamw_8bit.cu` 0/0/0（上游最后一次修改在 2026-04-17）；`adamw_8bit_optimizer.cpp` 1/1/0，不带这个改动时 0/0/0，冲突块是 `7ff79100`（#281，2026-10-04，ZeRO 切分 8-bit 状态）改写的 BF16 调用点；`sft_config.py` 0/0/0。
- 解决：以上游为准，再把模板参数、`if constexpr` 分支和调用点放回。上游改了 kernel 的参数表时，`sr_key` 仍放在最后；上游改了步号的来源（`step_val`、`opt_step`）时，确认噪声仍以真实的优化器步为 key（graph 重放要换噪声，恢复要复现噪声）；上游改了切分（`slot.elem_offset`、`wm_sharded`）时，按新布局给出元素在整个 master 中的下标。上游自己加上随机舍入时，比较做法后删去 T70。
- 测试：`fork/patches/tests/native/test_adamw8_sr_master.py`（`fork/dev test patches`，不需要 GPU；主机检查需要 C++17 编译器）；GPU 主机上 `fork/dev test native`（`integration-tests '[adamw8-sr]'`）。默认实例的 SASS 不变是在本机用 nvcc 对比的，pin 只检查源码；上游改动这两个 kernel 后，在有 nvcc 的机器上按 ledger 中的方法重新对比一次。

### T71 蒸馏损失的尾桶 KL（`SUROGATE_FORK_KD_TAIL_BUCKET=1`，默认关闭）

- 文件：`csrc/src/kernels/kernels.h`（`KdBackwardArgs` 末尾的 `tail_ratio`，长度 2 BT：先是每行的 `r`，再是 `c`）、`csrc/src/kernels/fused_classifier.cu`（一行 `#include`；`kd_cross_entropy_backward_kernel` 与 `kd_chunked_cross_entropy_backward_kernel` 加模板参数 `bool kTail = false`：行首读 `tail_r` 与 `tail_c`，稠密循环中 `if constexpr (kTail) prob_tau *= tail_keep;`，保留 id 的循环中 `r != 0` 时跳过 `q` 为 0 的条目（capture 的 `-inf` 占位），其余调用 `surogate_fork::kd_tail::kept_dlogit` 整体改写；两个启动函数在 `kd->tail_ratio` 非空时启动 `<Type, true>`）、`csrc/src/runtime/ops/fused_lm_head_loss.cpp`（一行 `#include`；`kd_ptr = &kd_args;` 之后在开关打开且不是 `candidate_only` 时检查温度、分配 `kd_tail_ratio`、调用 `prepare_rows` 并设置 `kd_args.tail_ratio`；反向之后、释放 `kd_lse_*` 之前释放它）。行处理在 `fork/native/src/kd_tail_bucket.cu`。原因与 5090 检查见 [performance.md](performance.md#蒸馏损失的尾桶-kl)。
- 反向回放（工作区改动，base `282f9901`）：`fused_classifier.cu` 3/0/0，不带这个改动时 0/0/0，90 天的冲突块来自 `87d55b15` 与 `9cd58353`（2026-09-19/20，候选集目标，改了 KD kernel 的启动分支）；`kernels.h` 0/0/0；`fused_lm_head_loss.cpp` 0/0/0。
- 解决：以上游为准，再把模板参数、两处 `if constexpr (kTail)` 和启动分支放回。上游改了 KD 梯度的稠密表达式或保留 id 的修正时，`kept_dlogit` 与 `prob_tau *= tail_keep` 要跟着改，`fork/native/src/kd_tail_bucket.cu` 中 p 的表达式（`softcap_value(...) * inv_tau - lse_tau`）必须与反向 kernel 的 `prob_tau` 相同；上游改了 `maybe_softcap_value` 时 pin 会失败，同步复制到 `softcap_value`。上游自己加上缺失质量的其他策略时，比较后决定是否删去 T71。
- 测试：`fork/patches/tests/native/test_kd_tail_bucket.py`（`fork/dev test patches`，不需要 GPU；探针需要 C++ 编译器，oracle 需要 torch，没有时跳过）；GPU 主机上 `integration-tests '[kd-tail-bucket]'`。

### T82 GGUF 单列解码的多行 block（`SUROGATE_FORK_GGML_DECODE_ROWS`，默认关闭）

- 文件：没有上游文件。T82 经过 T58 留在 `run_dense`（`ggml_linear.cu`）里的钩子：fork 的 `ggml_decode_columns_linear`（`fork/native/serve/ggml_dense_columns.cu`）把一列的调用交给 `fork/native/serve/ggml_decode_rows.cu`；T62 的融合网格在 `fork/native/serve/ggml/ggml_decode_fusion.cu` 中按同一个开关选多行 kernel。原因与 5090 检查见 [performance.md](performance.md#gguf-单列解码的多行-blockledger-t82)。
- 解决：T58 的钩子冲突时按 T58 一节处理，T82 随之恢复。上游改了 `dense_decode_kernel` 的函数体时（`test_ggml_decode_rows.py` 与 T62 的测试固定同一个摘要），把新的函数体抄进 `dense_decode_rows_kernel`；上游自己改了一列 decode 的 block 形状（例如一个 block 多行）时，比较两者再决定是否删去 T82。函数体或 nvcc 改变了寄存器数、因而改变了驻留时，有 nvcc 的 pytest 会失败：按 ptxas 的新值更新 `occupancy_model.py` 的 `T82_REGISTERS`、performance.md 资源表的驻留列和卡上 `blocks_per_sm` 的预期值。
- 测试：`fork/patches/tests/native/test_ggml_decode_rows.py`（`fork/dev test patches`，不需要 GPU；找到 nvcc 时比较 SASS 的浮点指令数与寄存器）；GPU 主机上 `ctest -R '^sinfer_linear_ggml_k_rows|^sinfer_fork_ggml_decode_fusion_rows4_test$'`（`make serve-test-build` 之后，在 `csrc/build-serve` 中）。

### T78 MTP 轮的查找草稿（`SUROGATE_FORK_SERVE_LOOKUP_DRAFT=1`，默认关闭）

- 文件：`csrc/src/serve/family/impl/runtime/program.h`（`lookup_drafter` 成员与 `surogate_fork/lookup_draft.h` 的 include，紧跟 T67 的 include）；`csrc/src/serve/family/impl/runtime/program_impl.h`：`launch_mtp_round` 的行循环里 `drafts`/`proposed` 两个局部量与 `lookup_drafter.choose`（只在非窄轮、开关打开、不是流水线 stage 时；参数里有行号 `row`，以及 `draft_window`、`max_by_budget`、`capacity - execution_frontier - 1` 三者的最小值），extent 的 `std::min` 用 `proposed`，`current_drafts` 从 `drafts[j]` 填；`consume_mtp_round` 有 head 的路径里 `validate_licensed_tokens(row_tokens)` 之后的 `lookup_drafter.observe`。两个文件与 T67 共用。原因与 5090 检查见 [performance.md](performance.md#mtp-轮的查找草稿ledger-t78)。
- 反向回放：用 `patch --dry-run` 把改动放到 `282f9901` 及其前 14 天（`7076a14a`）、30 天（`52349be1`）的版本上：`launch_mtp_round` 的两处三个版本都能应用；`consume_mtp_round` 的一处在 `282f9901` 能应用，14 天与 30 天前失败（上游后来改写了 `validate_licensed_tokens` 周围的行循环）；`program.h` 的成员带 fuzz 1 可以应用，include 紧跟 fork 自己的 T67 include，没有上游上下文。
- 解决：以上游为准，再把各处放回。前提由 pin 检查：MTP 轮的主体只在验证输入与接受两处读本轮草稿、head 的对齐 id 是被许可的 token、接受 kernel 的温度 0 与温度 > 0 规则、语法 mask 由本轮草稿填写。上游让 head 读本轮草稿（例如让 head 在草稿列上对齐）、改动接受规则，或新增别的 MTP 轮入口时，`test_premises_the_head_never_reads_the_drafts` 或 `test_hooks_in_the_round` 失败：重新核对一致性再放回钩子。上游自己做了查找草稿或只用目标模型的验证轮时，比较两者再决定是否删去 T78。
- 测试：`fork/patches/tests/native/test_lookup_draft.py`（`fork/dev test patches`，不需要 GPU）；GPU 上的 greedy 对照见 performance.md 的“RTX 5090 上的测量”。

### T74 Qwen2ForCausalLM 声明

- 文件：`surogate/dsl/models/__init__.py`，`from .qwen3 import Qwen3Model` 之后一行，导入 `surogate/_fork/models/qwen2.py` 以注册声明。说明与 5090 检查见 [thor-grpo.md](thor-grpo.md)。
- 反向回放：没有做三方合并预演。merge base `282f9901` 到 upstream/main `33fc9573` 之间上游改过这个文件 2 次（`a3980954`、`1a566772`），改动在 `lfm2_vl` 之后和 `qwen4_exp` 处，与这一行之间隔着不变的行。
- 解决：以上游为准，再把这一行放回 `Qwen3Model` 的导入之后。`Qwen2Model` 继承 `Qwen3Model` 和 `Qwen3Block`：上游改了它们的构造参数（`use_qkv_bias`、`use_qk_norm`、`head_size`）或 HF 映射时，按新签名调整 `qwen2.py`，`test_qwen2_spec.py` 的 fp64 对齐会指出差别。上游自己加入 Qwen2 声明时，删去 T74（两个声明会同时匹配 `Qwen2ForCausalLM`）。
- 测试：`fork/patches/tests/models/test_qwen2_spec.py`（`fork/dev test patches`，不需要 GPU）；GPU 主机上 `fork/patches/tests/models/test_qwen2_onboarding_gpu.py` 与 `fork/patches/tests/models/test_qwen2_lora_gpu.py`。

### T75 GRPO 逐 rollout 排除出组基线

- 文件：`surogate/grpo/orchestrator/buffer.py` 的 `Buffer.update` 一处（局部导入；`rewards = kept_group_rewards(...)`；返回 None 时 `continue`）；`surogate/grpo/orchestrator/grpo_orch.py` 的步循环两处（`compute_advantages` 之后局部导入并调用 `exclude_samples`；`asyncio.gather(*futures)` 之后 `results = drop_excluded(results, excluded)`，把被排除 rollout 的结果换成 None）。开关 `SUROGATE_GRPO_SAMPLE_EXCLUDE`、`SUROGATE_GRPO_SAMPLE_EXCLUDE_MIN_KEPT`，说明见 [thor-grpo.md](thor-grpo.md)。
- 反向回放：没有做三方合并预演。merge base 到 upstream/main `33fc9573` 之间上游没有改 `buffer.py`，改过 `grpo_orch.py` 3 次（`17a82d18`、`a3980954`、`81f9cedc`），三处挂接点所在的行（`def update`、`advantages = compute_advantages(`、`results = await asyncio.gather(*futures)`）在 upstream/main 上仍然存在。
- 解决：以上游为准，再把三处放回。前提：`Buffer.update` 仍按 `example_id` 分组、由平组判断决定一组是否进入 `rollout_buffer`；`compute_advantages` 仍按连续的 `rollouts_per_example` 个 rollout 分组；`results` 仍与 `train_rollouts` 一一对应，值为 None 时该 rollout 不产生样本。上游改了其中任何一点时按新代码调整 `grpo_sample_exclude.py`。上游自己提供“排除出基线”的过滤器时，比较两种做法，再决定是否删去 T75。
- 测试：`fork/patches/tests/grpo/test_sample_exclude.py`（其中一个用例按语法树检查 `grpo_orch.py` 的挂接位置，挂接点移动后它会失败；另一个从检出目录执行 `orchestrate()` 中从 `compute_advantages` 到 `exclude_samples` 的语句，开关关闭时必须得到上游的优势，参数顺序错了就失败）、`fork/patches/tests/grpo/test_thor_env.py`、`fork/patches/tests/grpo/test_thor_env_pool.py` 与 `fork/patches/tests/grpo/test_thor_env_units.py`（`fork/dev test patches`；与 THOR 比较的用例需要 `THOR_ROOT` 指向 owner 的 THOR 检出目录，没有时跳过），以及上游的 `tests/grpo/test_buffer.py`。

### T85 长上下文的 MTP 图预留（`SUROGATE_FORK_SERVE_MTP_GRAPH_MIB=N`，默认关闭）

- 文件：`layouts_impl.h`（`build_sequence_plan` 的 MTP 分支中超过 4096 的 82 MiB 改为 `surogate_fork::mtp_graph_allowance::long_context_bytes(82 MiB)`，与 T67、T68 共用这个文件）；`program_impl.h`（`prepare_graphs` 的图预留检查：`mtp_plan`、无法归属时的 `refuse_unattributed`、异常信息后的 `refusal_note`，与 T67 共用）；`registry.cpp`（`kv_sizing_free_bytes` 的后端参数改为 `kv_sizing_backend(...)`；`construct_registered` 开头一行 `validate()`，让格式错误的值在加载权重之前报错；与 T66、T68 共用）；三个文件各一行 include。原因与 5090 检查见 [performance.md](performance.md#mtp-服务长上下文的图预留与空闲引擎的-prompt-打包ledger-t85t86以及没有实现的按会话草稿数)。
- 反向回放：90 天前三个文件都不存在；14 天（`7076a14a`）与 30 天（`52349be1`）`layouts_impl.h`、`program_impl.h` 0/0，`registry.cpp` 1/1：它改的 `kv_sizing_free_bytes` 调用是 2026-10-22 的 #153 才加的。
- 解决：以上游为准，再把各处放回。上游自己标定 MTP 的每 lane 预留（像 qwen3_5 `variant.h` 的 `ordinary_graph_allowance_per_lane_bytes` 那样）或在捕获后归还余量时，比较两种做法，再决定是否删去 T85。上游给 MTP profile 加拓扑类时，`test_every_mtp_profile_list_is_one_topology_class` 失败，拒绝信息里的“每 lane”要改为按类计算。上游改了 `kv_sizing_free_bytes` 的规则（例如有草稿头时也计 bank）时，删去 `registry.cpp` 的 hook。N 是每个进程一个值，要按权重格式分开标定（GGUF 的图更大，卡上目录有 `T85-graphs-gguf-*`）；上游改了 qwen3_5 `variant.h` 按格式的图预留时，重新看 performance.md T85 的说明。两处耦合（无法归属时拒绝、计入 bank）只在 `lowers(capacity)` 时打开，它假定 MTP profile 以 `capacity - 1` 结束：上游改动 `validate_graph_profiles` 的端点或某个目标的 `mtp_graph_profiles` 不再以 `graph_profiles_through(capacity - 1, …)` 结束时，`test_every_mtp_profile_list_ends_at_capacity_minus_one` 失败，`lowers` 要改为按规划器实际预留的数判断。
- 测试：`fork/patches/tests/native/test_mtp_graph_allowance.py`（`fork/dev test patches`，不需要 GPU）。

### T86 空闲 MTP 引擎的 prompt-only 打包（`SUROGATE_FORK_SERVE_MTP_PACKED_PREFILL=1`，默认关闭）

- 文件：`runtime/generation/readout_policy.h`（`can_pack_prefill_only` 末尾加默认为 false 的 `pack_mtp` 参数与 `enabled` 中的一项）；`runtime/engine/concurrent_executor.h`（include 一行；打包分支的调用多传 `surogate_fork::mtp_packed_prefill::enabled()`）。`fork_native.cmake` 给上游的 `sinfer_executor_failure_lock_test` 加 fork 头文件目录（它在 `sinfer_engine` 之外编译 `concurrent_executor.h`）。
- 反向回放：90 天前两个文件都不存在；14 天 0/0；30 天 `readout_policy.h` 不存在，`concurrent_executor.h` 有 2 个冲突块（这期间打包分支为 DFlash 的候选读出改写过）。
- 解决：以上游为准，再把参数与调用放回。上游自己让 MTP 打包时删去 T86。`mtp_packed_prefill.h` 按执行器的读法读 `SUROGATE_SERVE_MTP_STAGE_TOGETHER`（只有 `0` 是关）：上游改名或改读法时一起改，`test_mtp_engine_stages_several_prompts` 与 `test_header_reads_staging_like_the_executor` pin 着两边。pin 检查零 lane 混合轮对 MTP prompt 的前提（空的 decode 集合不被拒绝、每段带草稿头的 KV 行与视图、decode 行的工作在 `rows > 0` 之下）：上游改动这些时 `test_zero_lane_mixed_round_takes_mtp_prompts` 失败，先确认零 lane 的 MTP 轮仍然对齐每段的草稿头，再更新 pin。
- 测试：`fork/patches/tests/native/test_mtp_packed_prefill.py`；GPU 主机上开关打开时上游的 `sinfer_executor_failure_lock_test` 也应通过。

### T89 GGUF 解码链的依赖启动（`SUROGATE_FORK_SERVE_DECODE_PDL=1`，默认关闭）

- 文件：`csrc/src/serve/ops/launcher/rmsnorm.cu`（include 一行；`launch_rmsnorm_cta` 在 Plain/Offset 时先调用 `surogate_fork::decode_pdl::rmsnorm_cta`，`launch_rmsnorm` 的 d2048 分支在 Plain 时先调用 `rmsnorm_d2048`）、`ggml_q8_1.cu`（`quantize_q8_1_planes_launch` 在参数检查之后调用 `q8_planes`）、`ggml_linear.cu`（`run_dense` 的行 kernel 分支在 `dense_decode_kernel` 启动之前调用 `dense_decode`）、`ggml_swiglu.cu`（`swiglu_decode_launch` 的 `scalar` 在两个 K-quant 时调用 `swiglu_decode`）。每处返回 true 时跳过上游的那次启动。twin kernel 在 `fork/native/serve/decode_pdl.cu`，T62/T63 的 kernel 在 `ggml_decode_fusion.cu` 中多一个 `Dependent` 实例。原因与 5090 检查见 [performance.md](performance.md#gguf-解码链的依赖启动ledger-t89)。
- 解决：以上游为准，再把四处放回，位置都在上游那次启动之前、它所在的分支之内。twin 复制了上游 `rmsnorm_cta_bf16x2_kernel`、`rmsnorm_d2048_bf16x2_kernel`、`quantize_q8_1_planes_kernel`、`dense_decode_kernel`、`swiglu_decode_kernel` 的主体：`test_decode_pdl.py` 对它们做摘要 pin，并检查 twin 去掉开头的 `enter<true>()` 后与上游主体逐字相同。pin 失败时把上游的新主体搬进 twin，再更新摘要。上游改动启动的网格或 block（`kRmsCtaMaxPairs`、`kThreads`、`warps`）时 `test_twin_launch_geometry_is_upstreams` 失败，twin 的启动跟着改。上游自己给这些 kernel 加 PDL 时，删去 T89。
- 依赖启动的安全性不靠 pin，而靠 SASS：找到 nvcc 时 `test_decode_pdl.py` 用 `fork/tools/pdl_sass_check.py` 检查每个依赖实例（等待之前没有全局或通用内存指令、等待之前不能退出、每条路径都触发），sm_120a 与 sm_90a 都查；serve 构建里 ctest 的 `sinfer_fork_decode_pdl_sass_test` 用同一个检查器查 `sinfer_ops` 中 `decode_pdl.cu` 与 `ggml_decode_fusion.cu` 两个目标文件里 sm_90 及以上的每个 cubin（每个架构恰好 34 个依赖实例）。上游新增的 kernel 不会自动变成依赖启动；新加 twin 时也要加进这项检查，并改 34 这个数。
- 测试：`fork/dev test patches`（`fork/patches/tests/native/test_decode_pdl.py`）；serve 构建之后在 `csrc/build-serve` 中运行 `ctest -R '^sinfer_fork_decode_pdl_sass_test$'`（不需要 GPU）；GPU 主机上 `make serve-test-build` 之后运行 `ctest -R '^sinfer_fork_(decode_pdl|ggml_decode_fusion_pdl)_test$'`。

### T92 cpu_training 的非块权重与梯度（`SUROGATE_FORK_CPU_NONBLOCK_REUSE`，默认开启，`0` 恢复上游）

- 文件：`csrc/src/runtime/dsl/dsl_weight_manager.h`（`surogate_fork::nonblock_reuse::StagingContents` 的前置声明与成员 `mForkStaging`）；`dsl_weight_manager.cpp`（include；`gather_non_block` 中紧跟 `const bool capturing` 的 `fork_track` 块与转换之后的 `record`；`get_master`、`synchronize_master` 的 `forget_master`；`reset_gathers`、`iterate_tensors`、`release_storage_for_persistent_arena`、`restore_released_storage`、`rebind_to_persistent_arena` 开头的 `forget_all`）；`dsl_grad_store.h`（`offload_non_block_grads` 的默认参数 `fork_last` 与成员 `mForkNonBlockD2HPending`）；`dsl_grad_store.cpp`（include；`offload_non_block_grads` 开头的延后与去重；`wait_all_offloads` 开头的补拷）。与 T10、T13、T14 共用 grad store 的文件，hook 互不相邻。原因与 5090 检查见 [performance.md](performance.md#cpu_training-的非块权重与梯度ledger-t92)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T92 的 `conflict_history`。
- 解决：以上游为准，再把各处放回。前提由 `test_cpu_nonblock_reuse.py` 的 pin 检查：`cpu_training` 下 embedding 与 lm_head 共用暂存缓冲、上游不按版本跳过；一个 micro-step 的 gather 顺序（`causal_lm_execution_profile.cpp` 与 `fused_lm_head_loss.cpp` 的四处 `gather_lm_head`）；`cpu_training` 不用 CUDA graph；`offload_non_block_grads` 只在反向末尾调用，CPU 步在读梯度之前调用 `wait_all_offloads`。上游新增写 master 或工作缓冲的路径时，在那里调用 `forget_master`/`forget_all`；上游自己按内容跳过非块转换或只在最后一个 micro-step 拷梯度时，比较两种做法，再决定是否删去 T92。
- 测试：`fork/patches/tests/native/test_cpu_nonblock_reuse.py`（`fork/dev test patches`，不需要 GPU）；GPU 上的逐位与字节检查见 performance.md。

### T93 原生 SFT 的 `recompute: auto`（只在配置写 `auto` 时起作用）

- 文件：`surogate/core/config/sft_config.py`，一处：`recompute_raw = cfg.get("recompute", ...)` 之后局部导入 `take_auto` 并调用；`surogate/train/trainer.py`，一处：`# Create trainer` 之前局部导入并调用 `plan_recompute(config, logger)`（与 T10、T50 共用这个文件，互不相邻）。代码在 `surogate/_fork/recompute_auto.py`，原因与 5090 检查见 [performance.md](performance.md#recompute-autoledger-t93)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T93 的 `conflict_history`。
- 解决：以上游为准，再把两处放回；`take_auto` 必须在上游解析 `recompute` 之前，`plan_recompute` 必须在第一个 `SurogateTrainer(` 之前。探测依赖的接口由 pin 检查：`init_weights`、`train_step_graphed`、`RuntimeOptions.recompute` 的 setter、`GPUUtilInfo.mem_free`，以及训练器按值保存选项。上游给 `recompute` 增加取值或自己做了按显存决定的重算时，比较两种做法，再决定是否删去 T93。上游改了 FP8 权重缓存 `auto` 的决定方式（`fp8_weight_cache_enabled`、`fp8_weight_caches_fit`，由 `test_recompute_auto.py` pin 住）时，重新判断 `blockers()` 里 fp8-hybrid 那一项是否还需要。
- 数值：NVFP4 加 CUDA graph 时探测的 graph 启动推进 T24 的进程级 SR 计数器（`sr_graph_generation.cuh`），auto 与显式 true/false 只在 SR 噪声内相同（performance.md T93）；上游或 T24 改为按训练器重置计数器时，这条说明与 ledger 中的同一句一起去掉。
- 测试：`fork/patches/tests/native/test_recompute_auto.py`（`fork/dev test patches`，不需要 GPU）。

### T94 原生 co-located GRPO 的 rollout 并发（`SUROGATE_FORK_COLOCATE_CONCURRENCY=auto`，默认关闭）

- 文件：`surogate/grpo/native_colocate.py`，两处：上游算 `concurrency` 之前记下 `fork_explicit_seqs = infer_config.max_num_seqs`；`GRPOTrainer(...)` 之后、两种服务构建之前局部导入并调用 `resize_concurrency(..., execution=execution, train_config=train_config)`（`execution` 是训练器构建之前 `shared_execution()` 的选择，`train_config` 给出配方、LoRA 与 `fp8_weight_cache`，决定要不要为 FP8 权重缓存留出显存）。代码在 `surogate/_fork/colocate_concurrency.py`，原因与 5090 检查见 [performance.md](performance.md#原生-co-located-grpo-的-rollout-并发ledger-t94)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T94 的 `conflict_history`。
- 解决：以上游为准，再把两处放回；第二处必须在 `settings` 交给 `SharedServer` 或 `SharedModelServer` 之前。上游改了默认 lane 数、`kv_capacity` 的算法、训练路径 decode 页池的默认预算（`set_decode_cache_budget` 的 `available / 4`）或页大小 `DecodePageRows`，或给 co-located 服务传入 `kv_cache_dtype` 时，按新代码调整 `colocate_concurrency.py`（`test_colocate_concurrency.py` 的 pin 会失败）。上游自己按显存决定 lane 数时，比较两种做法，再决定是否删去 T94。lane 的价格还包括 SharedServer 的普通图预留（每个 lane 2 × 12 MiB，前 128 个）与 fp8-hybrid LoRA 的 FP8 权重缓存：上游改了 `ordinary_graph_allowance_per_lane_bytes` 的默认值、`kMaximumBatchColumns`、base 轮的倍数、SharedServer 的 `enable_lora`，或 FP8 缓存的字节与决定时机（`graph_executor_weight_cache.cpp`）时，`test_graph_allowance_constants_match_the_engine` 与 `test_fp8_cache_figures_match_the_trainer` 失败，按新代码改常数。
- 测试：`fork/patches/tests/grpo/test_colocate_concurrency.py`（`fork/dev test patches`，不需要 GPU）。

### T95、T96 解码注意力的细分区与 K/V 双槽环（`SUROGATE_SERVE_GQA_FINE_PARTITIONS=1|long`、`SUROGATE_SERVE_GQA_DECODE_RING=1`，默认关闭）

- 文件：`csrc/src/serve/ops/kernel/gqa_attention_decode.cuh`（T95：include 一行；`gqa_host_partition_table()` 取代 `gqa_host_device_uses_fine_partitions()` 的主体并保留后者；两个分区函数改名为 `_in(…, table)` 形式，表 2 各多一行，单参数形式改为调用它们；`gqa_small_t_partition_capacity`；reducer 多参数 `partition_table`，`active_split_count` 用 `_in` 形式）；`gqa_attention_decode_bf16.cuh`（T95：partial kernel 多参数 `partition_table`，三处分区调用改为 `_in`；T96：模板参数 `Ring`、`static_assert`、槽指针与 `ring_slot_k`、`ring_stage` 与循环开头的环分支、`if constexpr (!Ring)` 包住 commit 与 wait）；`gqa_attention_decode_launch.cuh`（两者：`<type_traits>`、五处启动传 `gqa_partition_table()`、容量调用 `gqa_small_t_partition_capacity`、`launch_ring` 与 resident、dense 两个分支开头的尝试）。原因与 5090 检查见 [performance.md](performance.md#解码注意力用满所有-smt95t96)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T95、T96 的 `conflict_history`。
- 解决：以上游为准，再把各处放回。上游改了分区表（任何一张）时，把新表放进 `_in` 形式，表 2 仍是“表 1 到 64K、之后 512 键”，并改 `test_upstream_tables_unchanged` 与 host check 里引用的数值；上游在设备代码里新增对单参数 `gqa_key_partition` 的调用时，改成 `_in(…, partition_table)` 并把表传进去（`test_kernels_read_only_the_table_they_are_given` 只查这两个 kernel）。上游给 partial kernel 或 reducer 加参数、改 staging 循环（`stage_cache_pair`、`from_new` 的条件、零填充）或共享内存布局（`GqaSmallTTcSmem`、`GqaSmallTTcResidentSmem`）时，`ring_stage` 跟着改成同样的加载，`test_ring_issues_the_plain_loads_and_skips_only_the_synchronous_stage` 的 pin 会失败；循环的槽与等待仍按 `ring_slot_k` 与 `kb + 1 < key_blocks` 写（pin 与 host check 的调度重放检查这两处）。上游自己让 sm_120 用细分区或给 BF16 tile 做多级流水时，比较两种做法，再决定是否删去 T95 或 T96。
- 测试：`fork/patches/tests/native/test_gqa_decode_partitions.py`（host check 与 SASS 需要 nvcc，不需要 GPU）；GPU 主机上 `ctest -R '^sinfer_gqa_(attention|long_context)_((fine|long)_partitions|decode_ring)_on_test$'`。

### T97 训练 SM120 NVFP4 GEMM 的按形状 stream-K（`SUROGATE_FORK_FP4_SCHED`，默认 `dp`）

- 文件：`csrc/src/recipes/nvfp4/kernels/matmul_cutlass_fp4_sm120.cu`，两处：`cute/tensor.hpp` 之后 include `surogate_fork/nvfp4_sm120_streamk.h`；`matmul_cutlass_fp4_sm120_alpha` 开头调用 `kernel_for(M, N, K)`，答 `Sk256` 且 fork 的启动成功时返回，`M < 512` 或答 `Dp128` 时走上游的小 kernel。BF16 存储与 FP32 的入口不动。kernel 在 `fork/native/src/nvfp4_sm120_streamk.cu`（类型在 `nvfp4_sm120_streamk_kernel.cuh`），原因与 5090 检查见 [performance.md](performance.md#训练-nvfp4-gemm-的按形状-stream-kledger-t97)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T97 的 `conflict_history`。
- 解决：以上游为准，再把两处放回。fork 的 kernel 复制了上游 `alpha_ptr::large` 的构建参数：`test_fp4_sched.py` 对上游 `namespace alpha_ptr` 做摘要 pin，并逐项比较元素类型、布局、对齐与两个 builder 的参数（只允许 schedule 与 scheduler 不同）。pin 失败时按上游的新参数改 `nvfp4_sm120_streamk_kernel.cuh`，再更新摘要。头文件里 stream-K 分解的模型照 CUTLASS v4.6.1（`tile_scheduler_params.h` 的 `get_num_sk_tiles`、`get_num_sk_units`）写成：上游升级 CUTLASS 时在有 nvcc 的主机上跑 `fork/native/bench/fp4-streamk/run.sh probe <构建目录>`，`header_mismatches` 不为 0 就按新版改头文件与主机检查里的已知答案。上游自己给 SM120 NVFP4 GEMM 加 stream-K 或按形状选 tile 时，比较两种做法，再决定是否删去 T97。
- 测试：`fork/patches/tests/native/test_fp4_sched.py`（`fork/dev test patches`，不需要 GPU；找到 nvcc 与 CUTLASS 时还跑探针）；GPU 上 `fork/native/bench/fp4-streamk/run.sh bench csrc/build`。

### T98 服务端 SM 12.0 的 2–63 token NVFP4 tile 表（`SUROGATE_SERVE_NVFP4_SM120_RULE=table`，2–255 为 `table255`，默认 `rows`）

- 文件：`csrc/src/serve/ops/linear/nvfp4/nvfp4_cublaslt.cpp`，三处：include `surogate_fork/nvfp4_sm120_tile_rule_device.h`；`nvfp4_cublaslt_prewarm` 在表打开时调用 `nvfp4_cutlass_streamk_prewarm`；`nvfp4_cutlass_tile_for` 在 GB10 的规则之后、行规则之前问表（`table255` 的扩展只改了这一处的注释）。`csrc/src/serve/ops/linear/w8a8/w4fp4_cutlass_gemm.h` 与 `.cu` 各一处：声明与定义 `nvfp4_cutlass_streamk_prewarm()`（为调用线程建立 stream-K 工作区）。表在 `fork/native/include/surogate_fork/nvfp4_sm120_tile_rule.h`，实测行在 `nvfp4_sm120_tile_rows.inc`（由 `fork/tools/nvfp4_sm120_table.py` 生成），原因与 5090 检查见 [performance.md](performance.md#服务端-sm-120-的-nvfp4-tile-表ledger-t98)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T98 的 `conflict_history`。
- 解决：以上游为准，再把各处放回；表必须排在显式的 `SUROGATE_SERVE_NVFP4_CUTLASS` 与 GB10 规则之后。`test_nvfp4_sm120_table.py` pin 住上游的 tile 编号（`cutlass_tile_setting` 的解析与 `bench_nvfp4_routes.cpp` 的表）、stream-K tile 用 CUTLASS 的默认分解（头文件的 `stream_k_spreads` 照它写成）与 `streamk_workspace` 的存在。上游改 tile 编号、增加 tile、改 stream-K 的分解或工作区时，按新代码改头文件与工具；`table255` 的 `ctas()` 假设 256 与 256sk 的 token tile 是 256、其他是 128（`w4fp4_cutlass_gemm.cu` 的 `Wide`/`Narrow` 与 `SwapAB`），stream-K 部分和的上界假设工作区仍是每线程 64 MiB（`kStreamKWorkspaceBytes`）：上游改 tile 形状或工作区大小时，按新值改 `ctas()` 与主机检查的 `ctas_token_tiles`、`streamk_workspace_bound`；上游让 `rows >= 4096 ? 1 : -1` 在 64–255 token 上换了 tile 时，比较两种做法，再决定是否删去 `table255`。上游自己给 SM 12.0 做了按形状的小 token 规则时，比较两种做法，再决定是否删去 T98。实测行与上游无关，但 tile 编号变了要重新跑一次 route bench。
- 测试：`fork/patches/tests/native/test_nvfp4_sm120_table.py`（`fork/dev test patches`，不需要 GPU；含 `nvfp4_sm120_tile_rule_device_check.cpp`：真的设备胶水头文件配 `nvfp4_sm120_cuda_stub/cuda_runtime.h` 替身，每个开关值一个进程）；GPU 上 ctest `sinfer_fork_nvfp4_sm120_widths_test`（`fork/native/tests/test-fork-nvfp4-sm120-widths.cpp`，serve 测试：六个 tile 在 2–128 的每个宽度与 129–255 的 9 个宽度上对 cuBLASLt，表选的 tile 跑两次逐位比较）。它沿用 route bench 的 `Operands` 写法与 `linear_test_common.cpp` 的权重生成；上游改了这两处或让 route bench 自己检查所有宽度时（pin 住的是 `{8, 32, 128}` 那一行），按新代码改它或删去它。

### T99 `test_dflash_admission.cpp` 在重载了 `cudaMemcpyAsync` 的 CUDA 上编译（始终开启，只改测试）

- 冲突文件：`csrc/src/testing/serve/test_dflash_admission.cpp` 的拦截函数，一处：函数类型写明，不再用 `decltype(&cudaMemcpyAsync)`。
- 解决：上游自己改掉了这一行，或删掉了这个拦截函数，就取上游的并删去 T99；否则放回这一处。`test_serve_tests_compile.py` 把拦截函数截取出来，对有无重载的两种声明各编译一次。

### T100、T101 原生 SFT 的 micro-batch 规划（`SUROGATE_FORK_MICRO_BATCH=auto`，默认关闭）与 `cpu_training` 的累加提示

- 文件：`surogate/train/trainer.py`，T100 四处、T101 一处：`SurogateTrainerWrapper.__init__` 的第一条语句是局部导入并调用 `prepare_attempt(config, logger)`（必须在任何读取 config 的语句之前：`sft.py` 的显存不足重试用同一个 config 再建一次 wrapper）；T93 的 `plan_recompute` 调用之前局部导入并调用 `plan_micro_batch(self, config, logger, eval_files)`（必须在加载器、行打包器与 `check_step_budget` 之后，第一个 `SurogateTrainer(` 之前）；`run_training_loop` 里 `_batches_per_step` 的非 dispatch 分支改为 `self.total_batch_size // self.chunk_size`；`_load_training_microbatch` 的 `self.train_loader.load_batch(...)` 改为 `load_rows(self, ...)`；T101 在训练步之后、`step_time = time.time() - step_start` 那一行后面，`step == self.start_step` 时调用 `warn_cpu_training_accumulation`。代码在 `surogate/_fork/micro_batch_auto.py`，原因与 5090 检查见 [performance.md](performance.md#同样-b--ga-时更大的-micro-batchledger-t100t101)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T100 的 `conflict_history`。
- 解决：以上游为准，再把五处放回。上游改了训练循环读加载器的方式（步开始的 `has_next(n)`、每个 micro-step 之前的 `has_next()`、`chunk_size` 作为加载器单位）时，`test_the_trainer_loop_issues_the_calls_the_host_check_models` 失败：按新循环改 `load_rows` 与主机检查 `micro_batch_loader_check.cpp` 的两个循环。上游改了损失的归一化（`global_norm.cu` 的 `token_scale`、`dsl_model.cpp` 的 `total_tokens`）或路由损失（`moe_losses.cu` 的 `inv_tokens`）时，`test_the_gradient_is_normalised_by_the_step_token_count` 或 `test_router_loss_gradients_fp64` 失败，重新判断 `runtime_values` 里的乘数。上游改了 `surogate/train/sft.py` 的 `train_with_oom_recovery`（不再复用同一个 config、改了减半的规则）时，`test_hooks_in_upstream_files` 的 pin 失败：按新做法重新判断 `prepare_attempt`。上游修好 `DataLoader` 跳过没有块的文件之后，`evaluation_limit` 可以删去。上游自己做了按显存选 micro-batch 时，比较两种做法，再决定是否删去 T100。
- 测试：`fork/patches/tests/native/test_micro_batch_auto.py`（`fork/dev test patches`，不需要 GPU；主机检查需要 C++20 编译器、CUDA 头文件与 libcudart、fmt 与 nlohmann_json 头文件，没有时跳过）。

### T102 打包文档的 varlen 门控 delta rule（`SUROGATE_GDN_VARLEN=1`，默认关闭）

- 文件：`csrc/src/runtime/ops/gated_delta_rule.cpp` 两处（前向：上游 `const bool documents` 之前调用 `fork_gdn_varlen_forward`，返回 true 就存输出并返回；反向：`const bool documents` 之前算 `fork_varlen`，`documents` 加上 `!fork_varlen`，分支链以 `if (fork_varlen) fill_zero(*d_initial)` 开头）；`csrc/src/runtime/executor/compiled_ops.h`（前置声明、`mForkGdnVarlen` 与四个成员）；`compiled_ops.cpp`（一个 include，构造函数里与上游 GDN kernel 一起加载 `gdr_vl_*`）；`surogate/kernels/jit_compile.py`（`_compile_gated_delta_rule` 之后调用 `compile_if_enabled`）。代码在 `fork/native/src/gdn_varlen.cpp`、`fork/native/include/surogate_fork/gdn_varlen.h`、`surogate/_fork/gdn_varlen.py` 与 `surogate/_fork/gdn_varlen_kernels.py`，原因与 5090 检查见 [performance.md](performance.md#打包文档的-varlen-门控-delta-ruleledger-t102-与-t103)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T102 的 `conflict_history`。
- 解决：以上游为准，再把各处放回。上游改了某个 `gdr_*` kernel 的序言（`program_id` 的解码、`bos`、`T`、`h0`/`ht`/`dht`/`dh0` 的偏移）或参数表时，`gdn_varlen_kernels.py` 的替换不再匹配，生成器报错，`test_gdn_varlen.py` 失败：按新的序言改 `VARLEN_SPECS`，再跑测试（逐位比较与 sm_120 的浮点运算比较）。上游改了逐文档循环的步骤（新的 kernel、缓冲区、dg 的归约顺序）时，同步 `gdn_varlen.h` 的计划与 `gdn_varlen_oracle.py` 里那段循环的转写；`test_gdn_varlen.py` 按 `gdn_varlen_oracle.py` 的 `UPSTREAM_DIGESTS`（`GdnDocument`、`gdn_documents` 与两个逐文档分支的代码，去掉注释、合并空白后的 sha256）发现这类改动，同步完再把新的摘要写进表里（失败信息会给出）。上游改了 `cgr_backward_stack_bound` 里 h/dh 的大小时，同步 `stack_bytes_over_whole_row`。上游自己做了 varlen 的 GDN 时，比较两种做法，再决定是否删去 T102。
- 测试：`fork/patches/tests/native/test_gdn_varlen.py`（`fork/dev test patches`，需要 Triton、CPU 的 torch 与 C++ 编译器，不需要 GPU；有 GPU 时多一项 GPU 上的逐位检查）。

### T103 打包运行保留 CUDA graph（`SUROGATE_GDN_VARLEN_GRAPHS=1` 加 T102，默认关闭）

- 文件：`surogate/train/row_packing.py` 一处（`cuda_graphs_for_gated_delta_rule` 在 `if packed:` 之前询问 `keeps_graphs_for_packing()`）；`csrc/src/binding/binding.cpp` 一处（`m.attr("FORK_GDN_VARLEN") = true`，在上游的 `LINEAR_ATTENTION_DOC_BOUNDARIES` 之后）。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T103 的 `conflict_history`。
- 解决：以上游为准，再把两处放回。上游改了打包运行关掉 graph 的规则或 `train_step_graphed` 的 cap-and-pad 时，重新判断整步捕获是否还能重放 varlen 计划（T17、T18 的条目）。
- 测试：同 T102。

### T104 co-located GRPO 的事件驱动阶段交接（`SUROGATE_FORK_GRPO_HANDOFF=memory`，默认 `fs`）

- 文件与位置，五处都是对 `surogate/_fork/grpo_phase_handoff.py` 的局部导入：`surogate/grpo/native_colocate.py` 中 `grpo_native_colocate` 开头的 `validate_configs(...)` 之后调用 `check_switches()`（拼错的 T104 或 T105 取值在建 trainer 与服务之前就报错；同样提前检查的还有 T75 的 `SUROGATE_GRPO_SAMPLE_EXCLUDE`（为 1 时连同 `_MIN_KEPT`）、T11 的 `SUROGATE_GRPO_DETOK`、T12 的 `SUROGATE_GRPO_LIVE_DISPATCH`（这两个只有训练路径读，两条路径都检查）、T28 的 `SUROGATE_SHARED_SERVER_QUEUE`、`SUROGATE_SHARED_SERVER_ABORT` 与 `SUROGATE_FORK_COLOCATE_INFLIGHT`、T118 的 `SUROGATE_FORK_MOE_ROLLOUT_POLICY`（dense 模型上也检查），以及 `SUROGATE_FORK_COLOCATE_CONCURRENCY=auto` 时 T94 的 `_RESERVE_MIB` 与 `_MAX_SEQS`；以前这些要到模型加载之后或第一批 rollout 才报错，拼错的 `SUROGATE_GRPO_DETOK` 让每个请求得到 400、以丢失的 rollout 出现），以及 `policy = SharedPolicy(...)` 之后、第一次 `policy.broadcast` 之前调用 `install_handoff`；`surogate/grpo/orchestrator/scheduler.py` 的 `_apply_policy_update` 里，`policy_waiter(self.inference_pool)` 不为 None 时等它，否则照上游 `wait_for_path`（与 T105 共用这个文件，互不相邻）；`surogate/grpo/orchestrator/grpo_orch.py` 中 `setup_training_batch_sender(...)` 之后用 `batch_sender(inference_pool, ...)` 包一层；`surogate/grpo/trainer.py` 的 `_setup_data` 里，上游设 `check_cancelled` 之后调用 `attach_receiver`（与 T6、T7、T10 共用这个文件）。原因与 5090 检查见 [performance.md](performance.md#co-located-grpo-阶段之间的空闲ledger-t104t105)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T104 的 `conflict_history`。
- 解决：以上游为准，再把五处放回。上游改了 `rollouts.bin` 的路径或编码（`FileSystemTrainingBatchSender`、`BATCH_FILE_NAME`）、`SharedPolicy.broadcast` 写 STABLE 的方式、`SinglePacker.pack` 的等待循环或 `FileSystemTrainingBatchReceiver` 的起始步时，`test_phase_handoff.py` 的逐位比较会失败，按新代码改 fork 模块。上游自己改成事件驱动的交接时，比较两种做法，再决定是否删去 T104。
- 测试：`fork/patches/tests/grpo/test_phase_handoff.py`（`fork/dev test patches`，不需要 GPU；其中一个用例从检出目录执行 `grpo_orch.py` 中建立发送器的语句，`memory` 下批次必须进入打包器等待的信箱，挂接被删或参数换了位置时失败）。

### T105 批末不再发放多余的 rollout 组（`SUROGATE_FORK_GRPO_STOP_SURPLUS=1`，默认关闭）

- 文件：`surogate/grpo/orchestrator/scheduler.py`，三处：`__init__` 末尾局部导入 `SurplusGate` 并 `from_env`；`_schedule_next_request` 中开新组的 `sample_examples` 之前检查 `may_start_group`（用 `getattr`，不经 `__init__` 构造的测试桩保持上游规则）；`generate_batch` 循环里每次 `_fill_inflight_requests` 之前记下 `self._fork_batch_progress`。代码在 `surogate/_fork/grpo_stop_surplus.py`，原因见 [performance.md](performance.md#co-located-grpo-阶段之间的空闲ledger-t104t105)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T105 的 `conflict_history`。
- 解决：以上游为准，再把三处放回；第三处必须在每次循环的 fill 之前。上游改了 batch 进度的计法（`get_batch_progress_increment`）、组的生命周期（`groups`、`scoring_tasks`、`drop_group`）或增加了新的整组过滤器时，在 `refusal()` 里补上，`test_stop_surplus.py` 会指出不对的地方。上游自己停止批末的多余发放时，删去 T105。
- 测试：`fork/patches/tests/grpo/test_stop_surplus.py`（`fork/dev test patches`，不需要 GPU）。

### T118 MoE co-located GRPO 的路由回放（`SUROGATE_FORK_MOE_ROLLOUT_POLICY=r3_corrected`，默认 `exact`）

- 文件：`surogate/grpo/native_colocate.py` 两处（`moe_rollout_parity = parity_for(config, orch_config, logger)` 代替上游的 `= True`；T94 调用之后的 `moe_rollout_policy.install(...)`，与 T120 的 install 同一处），`surogate/grpo/trainer.py` 一处（`_r3_set_rows` 开头的覆盖闸门），`surogate/grpo/shared_model.py` 两处（`DecodeScheduler(wrap(trainer), ...)`；`begin_training` 中 `invalidate_prefixes()` 之后的 `forget(self.scheduler.trainer)`），`surogate/grpo/routing_replay.py` 两处（`SampleRouting.__init__` 的 `fill_generated` 与 `add_step` 中对它的使用，exact 下照上游的 `take`）。代码在 `surogate/_fork/moe_rollout_policy.py` 与 `surogate/_fork/prefix_routing.py`，原因与 5090 检查见 [performance.md](performance.md#moe-的-r3_corrected-路由回放ledger-t118)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T118 的 `conflict_history`。
- 解决：以上游为准，再把各处放回；`parity_for` 必须在 `GRPOTrainer(` 之前（parity 在构建时编译进 JIT kernel）。前提由 pin 检查：前缀恢复的 decode 状态不带路由日志（`GlmDecodeState::fork`、`record_routing_capture` 的重新开始）、回放在重计算中也生效、`DecodeScheduler` 调用的五个训练器方法、`invalidate_prefixes` 不调用训练器（所以需要 `forget`）、`moe_topk.cpp` 只在没有修正偏置、取整与下标排序时回放（`UNREPLAYED_TYPES` 与 DSL 模型源码对照）。上游让 `invalidate_prefixes` 通知训练器、让 `SampleRouting` 自己填已生成的 -1 位置、或让带偏置的 top-k 也能回放时，删去对应的部分。上游让 fork 复制路由日志、改了 `decode_session_routing` 的含义、或自己做了回放加重要性修正的策略时，比较后决定是否删去 `prefix_routing.py` 或整个 T118。
- 测试：`fork/patches/tests/grpo/test_moe_rollout_policy.py`（不需要 GPU）。

### T119 co-located SharedServer 的 KV 精度（`SUROGATE_FORK_COLOCATE_KV_DTYPE`，默认不设）

- 文件：`surogate/grpo/native_colocate.py` 一处（`shared_execution()` 之后、构建训练器之前的 `apply_kv_dtype(...)`），`csrc/src/binding/py_serve_shared.cpp` 一处（`use_cuda_graph` 之后把三个名字映射到 `KvCacheStorage`）；T94 的 `colocate_concurrency.py` 经 `kv_dtype_bytes` 读它。原因与 5090 检查见 [performance.md](performance.md#sharedserver-的-kv-精度ledger-t119)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T119 的 `conflict_history`。
- 解决：以上游为准，再把两处放回。上游自己给 co-located 服务传入 `infer.kv_cache_dtype` 时，删去 T119（保留 T94 的定价，改为读上游的设置）；上游改了 `KvCacheStorage` 的成员或 `--kv-cache-dtype` 接受的名字时，`test_colocate_kv_dtype.py` 的 pin 会失败，按新代码改映射。
- 测试：`fork/patches/tests/grpo/test_colocate_kv_dtype.py`（不需要 GPU）。

### T120 原生 GRPO 的重要性比 > 2 比例与每步失配行（总是打开，结果不变）

- 文件：`csrc/src/kernels/fused_classifier.cu`（枚举的第 12 个槽、计数、归约行与一次 `atomicAdd`）、`csrc/src/runtime/dsl/dsl_model_execution.cpp`（枚举与读出）、`dsl_model.h`（字段）、`dsl_run_state.cpp`（三个暂存分配 11 → 12）、`run_state_types.h`（注释）、`binding/py_train.cpp`（字典的一项）、`csrc/src/testing/kernels/test-grpo-dloss.cu`（镜像与 fp64 参考）、`surogate/grpo/trainer.py` 一处（`_log_step` 中 `# 6. Logging` 之前）与 `native_colocate.py` 的 install。代码在 `surogate/_fork/grpo_mismatch.py`，说明见 [performance.md](performance.md#失配度量ledger-t120)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T120 的 `conflict_history`。
- 解决：以上游为准，再把各处放回。上游新增 GRPO 指标时，两边的槽号都要排开：fork 的槽总是最后一个，`GRPO_METRIC_COUNT` 与三个分配一起改；`test_grpo_mismatch.py` 读全部五个文件，任何一处没跟上就失败。
- 测试：`fork/patches/tests/grpo/test_grpo_mismatch.py`（不需要 GPU）；`integration-tests "[grpo][dloss]"`（需要 GPU）。

### T113、T114 常驻的量化冻结 base（`SUROGATE_FORK_FROZEN_BASE_STORAGE`，默认 `bf16`）

- 文件：`csrc/src/runtime/dsl/dsl_param_store.cpp`（include；构造函数里给参数分配存储的 `else` 换成 `else if (!defer_storage(...))`，候选权重不分配）；`csrc/src/runtime/executor/graph_executor.cpp`（include；`compile_graphs` 中 `rebindable_persistent_bytes` 之后一行把 `base_persistent_bytes` 置 0，参数的 `rebind_to_persistent_arena` 前加条件；`compile_graphs` 中 `dsl::release_phase_arenas(mPhaseArenas)` 之前调用 `fork_frozen_base_convert_at_compile`；`execute_forward` 中 `in_capture` 之后调用 `fork_frozen_base_convert`，编译时没有转换时的后备）；`graph_executor.h`（`reset_cuda_graphs` 之后的两个公开声明 `fork_frozen_base_converted`、`fork_frozen_base_fill`；`mForkFp8CachePlan` 之后两个私有成员函数的声明与 `mForkFrozenBaseDone`）；`csrc/src/runtime/dsl/dsl_param_store.h`（`mark_contents_valid` 之后的 `contents_valid()` 读取器）；`graph_executor_weight_cache.cpp`（include；`for_each_fp8_cacheable_weight` 在 `fn(...)` 之前跳过已释放的权重）；`csrc/src/runtime/ops/matmul.cpp`（include；`forward_matmul` 与 `backward_matmul` 调用之前各一个 `require_*_served`，两个不走 recipe 的分支与 FP32 router 反向各一个 `require_bf16`，T35 前向图像查找的条件加上 `lean_dgrad_reads_forward_image`，T114）；`csrc/src/runtime/dsl/dsl_model_weights.cpp`（include；`init_weights` 与 `import_weights` 开头的 `before_fill`；两者的参数循环前构造一个 `Filler`，循环里 `Tensor& param = fork_fill.target(name, …)`，循环后 `fork_fill.finish(…)`（`import_weights` 在 shared master 的完成循环与 `resolve_tied_params` 之前）；`export_weights` 写入循环中的 `Reloader`，`shared_base_weights` 的 `refuse_shared_base`）；`fp8_hybrid_recipe.cpp`（T36 守卫的报错文字）。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T113 的 `conflict_history`。
- 解决：以上游为准，再把各处放回；第一次编译时的转换必须在两张图编译之后、激活 arena 分配之前（否则第一步同时持有 BF16 base 与 arena，峰值的说法不成立），第一次前向的那一处必须在 `execute_forward` 的任何 priming 与捕获之前。整套做法依赖训练器的调用顺序（构造函数里编译并分配 arena，Python 之后才导入）与“第一次编译之前没有人读写参数的字节”，`test_frozen_base_storage.py` pin 住这两点；上游改了顺序（例如先导入再编译），`Filler` 会让候选拿回存储、编译时走 `AtCompile`，仍然正确，但要重新看显存的说法。`frozen_base_policy.h` 的 `served()` 复述了 `FP8HybridRecipe` 与 `NVFP4Recipe` 的进入条件与图像用法，`ineligible_reason` 依赖“参数只经过 store 解析、`mTensors` 每遍清空、allocator 的 `free` 清空 `Data`”：这些由 `test_frozen_base_storage.py` pin 住，上游改了其中任何一处时测试失败，按新的代码修改策略头文件。上游新增读权重字节的地方（新的 op、新的 GEMM 回退、新的 priming 路径）时，在那里加 `require_bf16` 或跳过已释放的权重，并补进 performance.md 的读取者表。上游自己做了释放冻结 base 时，比较两种做法，再决定是否删去 T113、T114。
- 测试：`fork/patches/tests/native/test_frozen_base_storage.py`（`fork/dev test patches`，不需要 GPU）。

### T115 确定性 FA2 varlen 反向的整数网格 dQ（`SUROGATE_FORK_FLASH_DQ_INTGRID=1|auto`，默认关闭）

- 文件：`csrc/src/runtime/attention/flash_attention.cpp`，一个 include、`flash_attention_backward_stack_bound` 中 dsoftmax 那一行之后的一处，以及 `dispatch_flash_attention_backward` 中 MoE rollout parity 重排 LSE 的条件（后端名按前缀 `flash_varlen` 匹配，让 `flash_varlen_intgrid` 也拿到 [H,B·T] 的 LSE）（与 T116、T117 共用这个文件，互不相邻）。后端、kernel 与 configure 步骤都在 fork 目录：`fork/native/src/flash_intgrid/`、`fork/native/cmake/flash_intgrid.cmake`，说明见 [performance.md](performance.md#长行与打包行上的训练注意力ledger-t115t116t117)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T115 的 `conflict_history`。
- 解决：以上游为准，再放回这两处。FlashAttention 的 tag（`csrc/CMakeLists.txt` 的 `FetchContent_Declare(flash_attn ...)`）变化时，configure 在锚点不是恰好一处时失败（`flash_intgrid.cmake`），按新的 `flash_bwd_kernel.h` 改锚点与替换的调用；`test_flash_intgrid.py` 用取回的源码检查锚点、FA2 的 kernel traits（`flash_bwd_launch_template.h` 中小共享内存的分支）与 `dot_do_o` 的 `Clear_dQaccum`，它们变了就同步 `flash_intgrid_bwd_hdim*.cu` 与 `flash_intgrid_tile_check.cpp` 的 traits；dQ 累加器的 tile 布局（MMA C 布局对原子复制布局）由 tile 检查用取回的源码核对，FA2 改了 `TiledMmadQ` 或 `GmemTiledCopydQaccumAtomicAdd` 时它会失败。上游改了 split 的规则（`attention_backend.h` 的 `flash_varlen_dq_splits`）、`AttentionParams` 或 `flash_varlen` 后端的条件时，按 pin 调整后端；上游自己做了确定性的满网格反向时，比较两种做法，再决定是否删去 T115。
- 测试：`fork/patches/tests/native/test_flash_intgrid.py`（不需要 GPU）；GPU 上 `integration-tests "[flash-intgrid]"`。

### T116 cap-and-pad 下 FlashAttention 的 max_seqlen 用行长（默认开启，`SUROGATE_FORK_DOCMASK_ROW_BOUND=0` 恢复上游）

- 文件：`csrc/src/runtime/attention/flash_attention.cpp`，一个 include 与前向、反向分派中 `params.max_doc_seqlen = …` 两处。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T116 的 `conflict_history`。
- 解决：以上游为准，再放回两处。逐位相同依赖两个上游事实（`test_docmask_row_bound.py` pin 住）：pad 模式把 max_seqlen 与 total_q 都设为 B·T（`graph_executor.cpp` 的 `set_doc_masking`），文档在每行开头重新开始（`causal_lm_execution_profile.cpp` 的 `compute_doc_masking`）。上游让文档跨行、或改用别的占位值时，重新判断这个界；上游自己改为行长时删去 T116。
- 测试：`fork/patches/tests/native/test_docmask_row_bound.py`（不需要 GPU）。

### T117 回放保留注意力输出与 LSE（`SUROGATE_FORK_KEEP_ATTENTION=<最小行长>|auto`，默认关闭）

- 文件：`csrc/src/runtime/attention/flash_attention.cpp`，`dispatch_flash_attention` 中两处（`backend.forward(params)` 之前的 `fork_keep_attention_restore` 条件与 `store_tensor` 之前的 `fork_keep_attention_record`）；`csrc/src/runtime/executor/compiled_ops.h`，一个前向声明、存储成员与两个成员声明（与 T34–T37 的成员相邻）。成员定义在 `fork/native/src/keep_attention_dispatch.cpp`。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T117 的 `conflict_history`。
- 解决：以上游为准，再放回这些位置；restore 只能替换非 parity 分支的 `backend.forward`，record 必须在 sinks 之后（sinks 层本来就不保留）。上游改了 `att`/`lse` 的共享策略（`surogate/dsl/modules/attention.py`，pin 住）、让回放跳过注意力 op、或让某个 producer 设置 `FP8Ready_Att` 时，重新判断逐位相同；上游自己保留注意力输出时删去 T117。
- 测试：`fork/patches/tests/native/test_keep_attention.py`（不需要 GPU）。

### T110 FP8 矩阵乘走单位 scale 的 block-scaled 指令（`SUROGATE_FORK_FP8_GEMM=cutlass_bs`，默认关闭）

- 文件：`csrc/src/kernels/kernels.cpp`，两处：include `surogate_fork/fp8_bs_dispatch.h`；`matmul(Tensor&, …, bool accumulate, cudaStream_t)` 的第一条语句调用 `surogate_fork::fp8_bs::try_tensor_matmul`，返回 true 时直接返回。kernel 在 `fork/native/src/fp8_bs_gemm.cu` 与 `fork/native/include/surogate_fork/fp8_bs_gemm_kernel.cuh`，atom 在 `fp8_unit_scale_mma.cuh`。原因与 5090 检查见 [performance.md](performance.md#fp8-矩阵指令的速率ledger-t110t112)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T110 的 `conflict_history`。
- 解决：以上游为准，再把这一处放回函数开头（在任何 cuBLASLt 调用之前）。`test_fp8_matrix_rate.py` 固定这条语句和函数签名：上游改了分派函数的参数时，hook 跟着改，`fp8_bs::Problem` 的映射（TN、lda = k、ldb = k、ldc = m）由 `fork/native/tests/host/fp8_bs_layout_check.cu` 检查：它用 nvcc 编译，取 kernel 自己的 `DenseGemm::strides` 与 `GroupedGemm::expert_args`，当作 CuTe layout 逐元素对照调用方的寻址。上游在 `matmul_cublaslt` 中加了别的 FP8 epilogue（例如 amax 或 FP8 输出）或新的 FP8 类型组合时，`eligibility()` 要把它们留给 cuBLASLt。CUTLASS 升级时有 nvcc 的 pytest 重新检查 SASS（只有 `QMMA.SF…E8`、scale 寄存器为 0x7f7f7f7f、稠密 kernel 没有局部内存），并检查 `fp8_bs_arch.cuh` 的标记条件仍是 CUTLASS kernel 自己的 arch 条件（`ENABLE_SM90_KERNEL_LEVEL` 的那一行）：CUTLASS 改了这个条件时照着改标记；sm_120 的 mainloop 或 builder 的 helper（`sm120_rr_smem_selector`、`sm120_rr_smem_copy_selector_A/B`、`sm100_compute_stage_count_or_override`）改名时照新的 `sm120_mma_builder.inl` 改 `fp8_bs_gemm_kernel.cuh`。
- 测试：`fork/patches/tests/native/test_fp8_matrix_rate.py`（`fork/dev test patches`，不需要 GPU；需要 CUTLASS 头文件：`CUTLASS_DIR` 或配置过的 `csrc/build*/_deps/cutlass-src`）。

### T111 FP8 矩阵速率探针（只是工具，没有上游文件）

- 文件：没有上游文件。`fork/native/bench/fp8-rate/run.sh` 从 `compile_commands.json` 取 `fork/native/src/fp8_bs_gemm.cu` 的编译命令；上游改构建方式时这里跟着改。上游改了 `matmul_cublaslt` 的描述符（计算类型、scale 模式、workspace 上限、启发式个数）时，`fp8_rate_probe.cu` 的 `make_lt_call` 要照着改，否则探针测的不是训练调用的东西。
- 测试：`test_fp8_matrix_rate.py`（主机部分检查探针的 oracle 与形状表）。

### T112 冻结专家的前向走 FP8 分组 GEMM（`SUROGATE_FORK_MOE_EXPERT_GEMM=fp8_bs`，默认关闭）

- 文件：`csrc/src/runtime/ops/moe_grouped_gemm_gate_up.cpp` 与 `moe_grouped_gemm_down.cpp`，各两处：include `surogate_fork/moe_fp8_bs_dispatch.h`；配方分支中 `attach_moe_fp8_cache(ctx, op.inputs[1].name);` 之后，`mRecipe->forward_moe_matmul(ctx);` 改为只在 `surogate_fork::moe_fp8::try_forward(ctx)` 返回 false 时调用。与 T25 共用这两个文件，hook 不相邻。代码在 `fork/native/src/moe_fp8_bs_gemm.cu`、`moe_fp8_bs_dispatch.cpp`。原因与 5090 检查见 [performance.md](performance.md#fp8-矩阵指令的速率ledger-t110t112)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T112 的 `conflict_history`。
- 解决：以上游为准，再把两处放回配方分支里、`attach_moe_fp8_cache` 之后。图像的填法照抄 `fp8_hybrid_recipe.cpp` 的 `ensure_moe_fp8_weight_cache`（pytest 对两边的调用做 pin）：上游改了那里的量化（例如按块 scale）时一起改。上游自己让 gate_up/down 设 `inp_quant`、走 FP8 分组路径，或给 BF16 配方加了专家的 FP8 前向时，比较两种做法，再决定是否删去 T112。上游改了 MoE FP8 缓存的结构（`MoEFP8WeightCacheEntry`、`moe_fp8_cache_entry_bytes`）时，`moe_fp8_image_bytes` 与主机检查一起改。
- 测试：`fork/patches/tests/native/test_fp8_matrix_rate.py`。

### T121 cpu_training 的块梯度在卡上累加（`SUROGATE_FORK_CPU_GRAD_RESIDENT=auto`，默认关闭）

- 文件：`csrc/src/runtime/dsl/dsl_grad_store.h`（include `surogate_fork/cpu_grad_resident.h`，T123 的前置声明，`fork_*` 成员函数与状态 `mForkResident`、`mForkResidentState`）；`dsl_grad_store.cpp`（`start_micro_step` 中 `begin_step()` 之后的 `fork_begin_step` 与 `zero_rest()` 之后的 `fork_plan_resident`；`allocate_streaming_buffers` 末尾的 `fork_init_streaming`；`offload_layer_grads` 中拷贝 stream 等完 `compute_done`/`reduce_done` 之后、上游 D2H 之前的 `fork_offload_resident`；`wait_all_offloads` 中等待事件之后、同步之前的 `fork_flush_resident`）。成员函数定义在 `fork/native/src/cpu_grad_store_fork.cpp`。与 T13、T14、T92 共用这两个文件，hook 互不相邻。原因与 5090 检查见 [performance.md](performance.md#cpu_training-的-cpu-步与下一步重叠t121t123)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T121 的 `conflict_history`。
- 解决：以上游为准，再把各处放回。前提由 `test_cpu_step_overlap.py` 的 pin 检查：块梯度每个 micro-step 写进两个轮换槽之一（`accumulate = false`）、micro-step 0 直接 D2H、之后由主机函数按 `bf16(float + float)` 相加；协议的每个判断都在 `cpu_grad_resident.h`（`begin_step`、`should_plan`、`layer_plan_inputs`、`layer_entries`、`all_entries`、`offload_layer`、`flush`），`cpu_grad_store_fork.cpp` 的成员只查张量并把请求原样转给 CUDA（pin 检查）；`cpu_grad_resident_protocol_check.cpp` 运行的就是这些函数，并对头文件的八个植入变异各编译一次，每个都必须失败。上游改了主机加法的表达式（`accumulate_staged_layer`）时，`bf16_add` 跟着改，全部操作数对的检查会失败；上游自己给 `cpu_training` 的块梯度分配设备存储时，比较两种做法，再决定是否删去 T121。
- 测试：`fork/patches/tests/native/test_cpu_step_overlap.py`（`fork/dev test patches`，不需要 GPU）。

### T122 cpu_training 的 CPU 更新流水进下一步前向（`SUROGATE_FORK_CPU_STEP_PIPELINE=1`，默认关闭）

- 文件：`csrc/src/runtime/optimizers/adamw_8bit_optimizer.cpp`（include；`Impl` 中声明在 `cpu_checkpoint` 之后的 `fork_pipeline`；`step_cpu_streaming` 的参数名 `comm`，以及 `// 5. Per-parameter CPU optimizer step` 之前的流水分支）；`dsl_weight_manager.cpp`（include；`get_master`、`synchronize_master`、`sync_work_from_master`、`gather_full_master`、`gather_block`、`gather_non_block`、`iterate_tensors` 中读写 master 之前的 `wait_master`；两个 `get` 交出 master 本身之前的 `wait_master`，上游的 `if (work.Data)` 改成 work 不是 master 的别名时才直接返回）；`dsl_grad_store.cpp`（include；`start_micro_step` 开头 micro-step 0 的 `drain_all`，T137 起这一行改调 `drain_for_micro_step(micro_step)`）。fork 的 `cpu_adamw_checkpoint.cpp` 的矩容器也先 `drain_all`。T138 起 `gather_block` 的那一行改调 `wait_master_for_copy(entry.master.Data, stream)`，流水分支在 `start_step` 之前多一个 `step_resident`。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T122 的 `conflict_history`。
- 解决：以上游为准，再把各处放回。`fork/native/tests/host/cpu_step_overlap_check.cpp` 的 `reference_step` 是上游每个槽的循环的副本，`test_the_reference_is_upstreams_per_slot_loop` 逐句比较；上游改了这个循环（新的 dtype 分支、新的编码、调用顺序）时测试失败：把改动同时搬进副本与 `cpu_step_slot.cpp` 的 `prepare_fp32`（或 T38 的 `prepare_8bit`）。上游新增读写 master 的路径（另一个 `convert_to_work`、新的 accessor）时 `test_every_master_access_of_the_weight_manager_waits` 的计数失败，在那里加 `wait_master`；`get` 的形状变了时 `test_get_waits_whenever_it_hands_out_the_master` 失败。上游自己把 CPU 更新与前向重叠时，比较两种做法，再决定是否删去 T122。
- 测试：同上；`test_cpu_adamw_checkpoint.py` 也链接 `cpu_step_pipeline.cpp`。

### T123 cpu_training 的梯度范数在最后一个反向中求（`SUROGATE_FORK_CPU_NORM_IN_BACKWARD=1`，默认关闭）

- 文件：`adamw_8bit_optimizer.cpp`（include；`step_cpu_streaming` 第 3 步的三目表达式）；`dsl_grad_store.h`（`fork_norm_partials()` 与成员 `mForkNormPartials`）；`dsl_grad_store.cpp`（`offload_layer_grads` 中上游 `push_back(slot.accum_done)` 之后的 `fork_after_final_host_write`）。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T123 的 `conflict_history`。
- 解决：以上游为准，再把各处放回。`combine()` 重复上游 `cpu_gradient_norm_squared` 访问名字的方式（`test_the_norm_hook` pin 住其中三句）；上游改了范数（顺序、去重、跳过的条件、FP32/BF16 之外的 dtype）时，按新代码改 `combine()`，主机检查的逐位比较会失败。
- 测试：同上。

### T137 cpu_training 的 embedding 更新拆成两半（`SUROGATE_FORK_CPU_EMBED_SPLIT=1`，默认关闭）

- 文件：`csrc/src/runtime/dsl/dsl_weight_manager.cpp`（include 一行；`gather_non_block` 中 T92 的跳过之后、T122 的 `wait_master` 之前的 `cpu_embed_split::gather_rows` 分支，成功时丢掉 T92 的记录、设好 `status` 并返回；析构函数开头一行 `cpu_embed_split::undeclare`，撤回 embedding master 的登记）；`dsl_grad_store.cpp`（T122 在 `start_micro_step` 开头的那一行改调 `drain_for_micro_step(micro_step)`；`offload_non_block_grads` 与 `wait_all_offloads` 开头各一行 `drain_all`）；`csrc/src/runtime/executor/compiled_ops_execute_forward.cpp`（include 一行；`gather_forward_non_block_weights` 在 gather 循环之前的 `ForwardIds` 作用域）。逻辑在 fork 的 `cpu_embed_split.{h,cpp,cu}`、`cpu_step_pipeline.cpp`（按需与推迟的任务）、`cpu_step_slot.cpp`（`prepare_fp32_range` 与拆分，第一步没拆时说明原因）、`cpu_grad_store_fork.cpp`（`fork_init_streaming` 开头检查开关的值，T122 没开时说一行）。原因与 5090 检查见 [performance.md](performance.md#cpu_training-的-embedding-更新拆成两半t137)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T137 的 `conflict_history`。
- 解决：以上游为准，再把各处放回。前提由 `test_cpu_step_overlap.py` 的 pin 检查：前向的 `token_ids` 拷贝在 gather 之前排在 MainStream 上（`copy_runtime_inputs(request, rs.MainStream)`）；embedding 梯度的主机写入只有反向末尾的 `offload_non_block_grads` 与 T13 的记录器；`gather_rows` 的顺序（登记、有任务待做、映射指针、`post_ids`、只等行任务、等 `done`、kernel、记录 `done`）；kernel 的转换与 `convert.cu` 的 `static_cast<Dst>(source[tid])` 相同。上游改了 `convert_dtype` 的转换、embedding 的 work 缓冲（不再与 lm_head 共用、或常驻）、embedding 查表读权重的方式（例如反向也读）、或在别处写主机的 embedding 梯度时，先确认拆分仍只让前向读到更新过的行，必要时去掉对应的情况（让它走等两个任务的老路）。上游自己只更新被读的行（稀疏更新）时，比较两种做法，再决定是否删去 T137。
- 测试：`fork/patches/tests/native/test_cpu_step_overlap.py`（`fork/dev test patches`，不需要 GPU）；卡上 `integration-tests '[embed-split]'`。

### T138 cpu_training 前几块的 AdamW 矩留在卡上（`SUROGATE_FORK_CPU_RESIDENT_STATE=auto`，默认关闭）

- 文件：`csrc/src/runtime/optimizers/adamw_8bit_optimizer.cpp`（`Impl` 中声明在 `fork_pipeline` 之后的 `fork_resident`；T122 的流水分支里把两个查找函数与 `Hyper` 先建成局部变量，在 `start_step` 之前调用 `step_resident`，与 T122 共用这个分支）；`dsl_weight_manager.cpp`（`gather_block` 中 T122 的 `wait_master` 一行改为 `wait_master_for_copy(entry.master.Data, stream)`）。逻辑在 fork 的 `cpu_resident_state.{h,cpp,cu}`；`cpu_step_slot.cpp`（`step_resident`，`start_step` 循环开头跳过常驻的槽）；`cpu_step_pipeline.cpp`（外部等待 `set_external_waits` 与 `wait_master_for_copy`）；`cpu_adamw_checkpoint.cpp`（矩容器交出张量之前 `moments_to_host`，`begin_load`/`finish_load` 的 `host_moments_changed`）；`cpu_grad_store_fork.cpp`（`fork_init_streaming` 读开关）；`surogate/_fork/switch_values.py`、`recompute_auto.py`、`micro_batch_auto.py`。原因与 5090 检查见 [performance.md](performance.md#cpu_training-前几块的-adamw-矩留在卡上t138)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T138 的 `conflict_history`。
- 解决：以上游为准，再把两处放回。前提由 `test_cpu_resident_state.py` 的 pin 检查：设备 kernel 的元素函数 `adamw_elem` 是 `cpu_adamw.cpp` 循环体的逐运算照抄（`test_the_element_function_is_upstreams_loop_body` 逐句 pin 住上游三行与 `bc1`、`wd_factor`），标量由 `scalars()` 用上游的表达式算；上游改了循环体、偏差校正或 dtype 分支时测试失败：把改动同时搬进 `adamw_elem`、`scalars` 与 `kind_of`，主机检查对随机与特殊值逐位比较。T21 的槽顺序是 `DslParamStore` 排序后的名字（`blocks[10]` 在 `blocks[1]` 之前），`plan_layers` 把常驻槽按块分组、发 kernel 的循环依赖这个分组（`resident_state_more_than_ten_blocks_step_every_resident_slot_once` 用 24 块检查）；上游改了参数名或排序时照样成立。上游给 `cpu_training` 的 master 或主机梯度换成没有映射指针的分配时 T138 什么也不做并说明原因。上游改了 `gather_block` 的等待位置时，先确认拷贝仍排在 `wait_master_for_copy` 之后。性能说明假定 `MultiGPUPyTrainer::update_with_config`（`py_train.cpp`）在优化器之后 `cudaDeviceSynchronize`，所以 kernel 不与下一步前向重叠（`test_the_kernels_finish_before_the_next_forward` pin 住）；上游去掉这一步同步时，kernel 会与前向第 0..k−1 层共用 SM：重新估计这个代价、改写 performance.md 与卡片行的 nsys 读法。上游自己把优化器状态放到卡上时，比较两种做法，再决定是否删去 T138。
- 测试：`fork/patches/tests/native/test_cpu_resident_state.py`（`fork/dev test patches`，不需要 GPU；PTX 检查需要 nvcc）；卡上 `integration-tests '[resident-state]'`。`test_cpu_step_overlap.py` 与 `test_cpu_adamw_checkpoint.py` 也链接 `cpu_resident_state.cpp`。

### T124 成组 prompt 的共享前缀扣住（`SUROGATE_FORK_SERVE_PREFIX_HOLD=1`，默认关闭）

- 文件：`runtime/engine/concurrent_executor.h`（include 一行；`kPrefixHoldCapable`；`try_admit_one` 的快照去掉 `const` 并调用 `prefix_hold_followers(queued)`；`admit_planned_request` 在 `release_planning_state` 之前算 `fork_leader`、在 `start_prefill_lane` 之后调用 `prefix_hold_plan_leader`；`SegmentTimer` 之前带 `ledger T124` 标记的成员（开放 lane、迟到的 leader、只读已有 base plan 的页哈希），与 T86、T125 共用这个文件）；`api/family/runtime.h`（`Program` 的三个调用与 `<utility>`、`<vector>`）与 `family/impl/runtime/api_impl.h`（转发，与 T125 共用）；`program.h`（include 两行、声明、`hold_lane_capture`、`prefix_hold_reservations` 与 trace 的计数 `prefix_hold_reserved_dropped`，与 T43、T67、T78、T125 共用）；`prefix_cache_impl.h`（include 一行；`drop_shared_prefixes` 之前的三个定义；`drop_shared_prefixes` 里的 trace 与 `clear()` 之后的 `entries_dropped`；`capture_shared_prefix` 里逐出的比较换成 `evict_first`、插入条目后一行 `captured`、状态存储分配的两行 trace）；`program_impl.h`（include 一行与 `shared_prefix_page_budget` 一行改为 `page_budget(...)`）。原因与 5090 检查见 [performance.md](performance.md#服务调度成组-prompt-只-prefill-一次批量收尾按积压决定轮次窗口ledger-t124t126)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T124 的 `conflict_history`。
- 解决：以上游为准，再把各处放回。前提由 `test_prefix_hold.py` 的 pin 检查：页哈希的链式写法（模拟按同样的写法造哈希，二分依赖链式）、只有缓存打开时才有页哈希、`capture_shared_prefix` 在任何拒绝之前先清掉计划（被拒的截取因此放开 follower）、截取点同时是单独 prefill 与混合轮的切块边界、推迟首块的 leader 在 `start_prefill_lane` 返回时已是 `Prefilling`、请求 id 随到达递增、`capture_shared_prefix` 的两个拒绝条件（借来的页、页预算；`lane_capture` 照它们判断截取是否在途）与逐出顺序（`evict_first` 在没有保留时就是上游的比较）。上游改了其中任何一项时先看扣住是否仍然只等在途的截取，改了逐出或拒绝条件时把 `lane_capture` 与 `evict_first` 跟着改。上游自己在同时到达的请求之间共享前缀（例如 n>1 的 fork 或按组标签）时，比较两种做法，再决定是否删去 T124。
- 测试：`fork/patches/tests/native/test_prefix_hold.py`、`test_serve_group_prefill.py`（`fork/dev test patches`，不需要 GPU）。

### T125 同一轮结束的 prompt 一次收尾（`SUROGATE_FORK_SERVE_BATCHED_FINISH=1`，默认关闭）

- 文件：`runtime/engine/concurrent_executor.h`（include 一行；eager finish 分支的 `run_prefill_step(*finishing)` 改为 `if (!finish_staged_together()) { run_prefill_step(*finishing); }`；`kBatchedFinishCapable` 与 `finish_staged_together()`，与 T86、T124 共用）；`api/family/runtime.h`、`api_impl.h`（`finish_staged_prompts`，与 T124 共用）；`program.h`（两个声明与六个缓冲成员）；`program_impl.h` 末尾 include `surogate_fork/batched_finish_impl.h`（定义在 fork 文件里；选 lane、Candidate、收集、行缓冲的布局与结果映射是 `batched_finish.h` 的函数，`batched_finish_probe.cpp` 在主机上检查它们）。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T125 的 `conflict_history`。
- 解决：以上游为准，再把各处放回。`batched_finish_impl.h` 复制了 `advance_prefill` 同步之后的记账与 `sample_from_hidden` 的设备部分：`test_batched_finish.py` 按摘要 pin 住这两段上游代码，上游改了其中任何一段时测试失败，把改动搬进 twin（新的字段、检查或分支要么照做，要么加进 `batched_finish.h` 的排除条件），再更新摘要。上游让混合轮在轮内为 prompt 采样（去掉 `.finalize = false`）时，T125 没有用处，删去。
- 测试：`fork/patches/tests/native/test_batched_finish.py`。

### T126 按积压决定轮次窗口（`SUROGATE_FORK_SERVE_ROUND_BUDGET=backlog`，默认 `fixed`）

- 文件：`program_impl.h`（include 一行；`launch_mixed_round` 中 `mixed_chunk_cap` 之前求暂存 prompt 的积压，`prefill_chunk` 换成 `round_window`（`window_for` 也拿这一轮的 `decode_columns`，让 prompt 至少留 128 token）；单 prompt 混合图的 `graph_cap` 改为 `graph_chunk_cap(round_window, batch_bucket)`，固定窗口时与上游的式子相同）。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T126 的 `conflict_history`。
- 解决：以上游为准，再把这两处放回，第一处在逐个检查 prefill lane 之后；上游改了 `graph_cap` 的式子时把 `graph_chunk_cap` 跟着改（`test_round_budget.py` 检查它与上游的式子在固定窗口下相同）。上游自己有了轮次预算策略（例如 `RoundBudgetPolicy`）时比较两种做法，再决定是否删去 T126。
- 测试：`fork/patches/tests/native/test_round_budget.py`。

### T127 宽采样行的有界 top-128 与证书（`SUROGATE_SERVE_SAMPLER_BOUNDED=1`，默认关闭）

- 文件：`csrc/src/serve/ops/launcher/sampling.cu`（与 T42、T128 共用）：一行 include（`surogate_fork/sampler_bounded.cuh`）；`sampling_workspace_exact_bytes` 加上 `surogate_fork::bounded::workspace_bytes(...)`；`sample_batch_launch` 中排序之前的 `prepare(...)`（返回 `wide_configs`），排序与 `select(sampling_wide_kernel)` 改读 `wide_configs`，宽 kernel 之后的 `commit(...)`。原因与 5090 检查见 [performance.md](performance.md#宽采样行的有界-top-128-与证书ledger-t127)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T127 的 `conflict_history`。
- 解决：以上游为准，再放回这几处；`prepare` 必须在 `sampling_sort_launch` 之前，`commit` 必须紧跟宽 kernel、在 `sampling_full_vocab_kernel`（或 T128 的启动）之前。路线复现的是上游 `sampling_sorted`、`sampling_filtered_wide`、`sampling_sort_tiles_kernel` 的键、`sampling_wide_kernel` 与 `sampling_wide` 的语义，`test_sampler_bounded.py` pin 住它们的摘要：上游改了其中之一（新的筛选、并列顺序、support 规则、`kSamplerFastCandidates`）时，比较 `git diff 282f9901 HEAD -- csrc/src/serve/ops/kernel/`，把改动带进 `sampler_bounded.h`（`route_of`、余量）与 `.cuh`（键、下限、抽取前的 config），重跑主机检查，再更新摘要。上游改了 `SamplingWorkspaceLayout` 的绑定方式或工作区大小的查询（`sampling_workspace_capacity_bytes`）时，确认 fork 的区域仍在上游布局之后、由同一个查询计入。上游自己做了有界的宽路线时，比较两者，再决定是否删去 T127。
- 测试：`fork/patches/tests/native/test_sampler_bounded.py`（`fork/dev test patches`，不需要 GPU；设备代码检查沿用 T42 的截取，另截 `SamplePurpose`、`SampleKey`、`sample_key`）；GPU 上的 `ctest -R '^sinfer_sampler_bounded(_fp32|_on)?_test$'`。

### T128 不截断采样行拆到多个 CTA（`SUROGATE_SERVE_SAMPLER_SPLIT_ROW=1`，默认关闭）

- 文件：`csrc/src/serve/ops/launcher/sampling.cu`（与 T42、T127 共用）：一行 include（`surogate_fork/sampler_split_row.cuh`）；`sampling_workspace_exact_bytes` 加上 `surogate_fork::split_row::workspace_bytes(...)`；`sampling_full_vocab_kernel` 的启动包在 `if (!surogate_fork::split_row::launch(...)) { ... }` 里（工作区偏移在 T127 的区域之后）。原因与 5090 检查见 [performance.md](performance.md#不截断采样行拆到多个-ctaledger-t128)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T128 的 `conflict_history`。
- 解决：以上游为准，再把 include、工作区一项与包住上游启动的 `if` 放回。`draw_token` 是上游 `sampling_full_vocab_kernel` 的循环体，`test_sampler_split_row.py` pin 住上游 kernel 的摘要和逐 token 的表达式：上游改了这个 kernel（新的下限、并列顺序、RNG 键或 `token_counts` 的处理）时，把改动带进 `draw_token`、`draw_unit` 与 `max_unit`，重跑主机检查，再更新摘要；在新的构建里比较两个 kernel 的逐 token SASS（缩放 FMUL、Gumbel 加法 FFMA(lg2, −ln2, x)、下限 FFMA）。上游自己把这一路线拆到多个 CTA 时，删去 T128。
- 测试：`fork/patches/tests/native/test_sampler_split_row.py`（`fork/dev test patches`，不需要 GPU）；GPU 上的条目与 T127 相同。

### T129 prompt 注意力的 tile 从最长的开始（`SUROGATE_SERVE_GQA_PROMPT_ORDER=lpt`，默认 `asc`）

- 文件：`csrc/src/serve/ops/kernel/gqa_attention_prefill_bf16.cuh`：一行 include（`surogate_fork/prompt_tile_order.h`），kernel 最后的参数 `int tile_order = 0`，取 `q_block`、`q_head` 的两行改为经过 `tile_of()`；`csrc/src/serve/ops/launcher/gqa_attention_prefill.cu`：三个 bf16 kernel 的启动多传一个 `tile_order()`。原因与 5090 检查见 [performance.md](performance.md#prompt-注意力的-tile-从最长的开始ledger-t129)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T129 的 `conflict_history`。
- 解决：以上游为准，再放回这几处。kernel 中除了那两行不得再读 `blockIdx.x`/`blockIdx.y`（`test_prompt_tile_order.py` 检查）：上游新增读它们的地方时，改成读 `q_block`/`q_head`；上游新增 bf16 kernel 的启动点时，也传 `tile_order()`；上游改变 grid 的维度含义（例如把头放到 x）时，相应修改 `tile_of()`。上游自己改了启动顺序时，删去 T129。
- 测试：`fork/patches/tests/native/test_prompt_tile_order.py`（`fork/dev test patches`，不需要 GPU）；GPU 上的 `ctest -R '^sinfer_gqa_attention(_prompt_lpt)?_test$'`。

### T144 GDN 融合 prefill 按 value 行分成两条（`SUROGATE_FORK_SERVE_GDN_FUSED_STRIPS=2`，默认关闭）

- 文件：`csrc/src/serve/ops/linear_attention/gated_delta_net/chunked/launch.cu`：一行 include（`surogate_fork/gdn_fused_strips_launch.h`）；`launch_chunked` 开头的 `check_switch()`；融合分支的 `CUDA_CHECK(chunked::launch_fused(fused))` 改成 `CUDA_CHECK(selected(fused.H_v) ? launch(fused) : chunked::launch_fused(fused))`。原因与 5090 检查见 [performance.md](performance.md#gdn-融合-prefill-按-value-行分成两条ledger-t144)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T144 的 `conflict_history`。
- 解决：以上游为准，再把这三处放回；上游改了融合分支的启动方式（例如新的 config 字段或第二个融合 kernel）时，让孪生的 `launch` 跟着改。`fork/native/serve/gdn_fused_strips.cu` 的 `strips_kernel` 是上游 `fused_kernel` 的副本，`test_gdn_fused_strips.py` pin 住上游的 `fused_kernel`、它之前的设备函数与 `launch_fused` 的摘要，并按列出的替换比较两份全文：上游改了其中之一时，比较 `git diff 35ef8825 HEAD -- csrc/src/serve/ops/linear_attention/gated_delta_net/chunked/`，把改动带进孪生 kernel（替换表随之更新），在卡上重跑 `sinfer_gdn_fused_strips_test`，再更新摘要。上游改变 warp 数、行归属（`kWarps * 16 == kStateDim`）或共享内存布局时，重新检查 `gdn_fused_strips.h` 的下标映射。上游自己把融合 kernel 拆到多个 CTA 一个头时，删去 T144。
- 测试：`fork/patches/tests/native/test_gdn_fused_strips.py`（`fork/dev test patches`，不需要 GPU）；GPU 上的 `ctest -R '^sinfer_(gdn_fused_strips|gated_delta_net_fused_strips_on)_test$'`。

### T141 FP8 块缩放 GEMM 的 stream-K（`SUROGATE_FORK_SERVE_FP8BS_STREAMK=1|force`，默认关闭）

- 文件：`csrc/src/serve/ops/linear/fp8_block/fp8_block_sm120_gemm.cuh`：`BlockwiseGemm` 末尾多一个默认 `void` 的模板参数 `TileScheduler`，作为 `GemmUniversal` 的第四个参数；`launch_blockwise` 在 `typename Gemm::Arguments args{...}` 之后、上游的 `static thread_local Gemm gemm;` 之前一行 `if constexpr (requires { typename Def::ForkStreamK; }) { return Def::fork_run(args, o.stream); }`；`launch_wide` 的声明之后多一个 `launch_wide_streamk` 的声明。`csrc/src/serve/ops/linear/fp8_block/fp8_block_sm120_gemm.cu`：一行 include（`surogate_fork/fp8bs_streamk_launch.h`）；`sm120_gemm` 里 `choose_tile` 之后、`run_tile` 之前读 `mode()` 并试孪生（Wide、块缩放、`takes()`）。原因与 5090 检查见 [performance.md](performance.md#fp8-块缩放-gemm-的-stream-kledger-t141)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T141 的 `conflict_history`。
- 解决：以上游为准，再把这几处放回。孪生 kernel 不是副本：`fp8bs_streamk_kernel.cuh` 的 `WideStreamK` 直接用上游的 `BlockwiseGemm`，只换调度器，`static_assert` 确认 mainloop 与 epilogue 与上游的 `Wide` 相同；上游改了 `Wide` 的模板实参（tile、调度方式、`SwapAB`）时，`test_fp8bs_streamk.py` 的 Wide pin 失败，照着改 `WideStreamK` 的基类。上游给 `BlockwiseGemm` 加了模板参数时，把 `TileScheduler` 留在最后、默认 `void`。上游改了 `launch_blockwise` 建参数的方式或开始自己分配工作区时，确认交接点仍在参数建好之后、`fork_run` 的运行顺序（`can_implement`、工作区、`initialize`、`run`）仍与上游一致。上游改了 `choose_tile`、`run_tile` 或 `sm120_gemm` 的回退顺序时，把挂接点放在选定 tile 之后、上游启动之前。上游改了 prefill 图的启动顺序（`program_impl.h` 里先 eager 的 `warm_prefill` 再 `precapture_prefill_graphs`）、换了捕获或回放的 stream 时，确认捕获前那个 stream 上已有一次至少 512 token 的 eager Wide 调用（它分配工作区；没有时捕获的 prompt 图里是上游的 kernel，开关在服务端不起作用），`test_serve_warms_up_eagerly_before_capturing_prefill_graphs` 钉着这个顺序。上游升级 CUTLASS 时，重跑 `fork/native/bench/fp8bs-streamk/run.sh`（probe 对 CUTLASS 自己的分解），更新 `fp8bs_streamk_check.cpp` 的已知答案；上游自己给块缩放 FP8 加了 stream-K 时，删去 T141。
- 测试：`fork/patches/tests/native/test_fp8bs_streamk.py`（`fork/dev test patches`，不需要 GPU；probe 需要 nvcc 与 CUTLASS，没有时跳过）；GPU 上的 `ctest -R '^sinfer_fp8bs_streamk_(0|1|force)_test$'`。

### T145 NVFP4 单 token GEMV 的依赖启动（`SUROGATE_FORK_SERVE_NVFP4_DECODE_PDL=1|2`，默认关闭）

- 文件：`csrc/src/serve/ops/linear/nvfp4/nvfp4_gemv.cu`（`launch_exact` 与 `launch_generic` 各一个钩子）、`ops/attn_input_proj/nvfp4/nvfp4_attn_input_decode.cu`、`ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_decode.cu`、`ops/gdn_input_proj/nvfp4/nvfp4_gdn_snapshot_decode.cu`、`ops/linear_add/nvfp4/nvfp4_linear_add_decode.cu`、`ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_decode.cu`：每个文件在 `nvfp4_gemv.cuh` 的 include 之后加一行 `#include "surogate_fork/nvfp4_decode_pdl.cuh" // fork ledger T145`，每次 `nvfp4_gemv_kernel<Geometry, Schedule><<<...>>>`（SwiGLU 文件是 `nvfp4_linear_swiglu_decode_kernel<<<...>>>`）之前加一段 `if (surogate_fork::nvfp4_decode_pdl::gemv<Geometry, Schedule>(网格, 普通启动的参数..., stream)) { return; }`（SwiGLU 是 `swiglu_gemv<Geometry, Schedule, kIntermediate>`）。返回 true 时跳过上游的那次启动。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T145 的 `conflict_history`。
- 解决：以上游为准，再把各处放回，位置都在上游那次启动之前，参数逐个照抄那次启动的。`fork/native/include/surogate_fork/nvfp4_decode_pdl.cuh` 的 `nvfp4_gemv_twin`、`nvfp4_swiglu_gemv_twin` 复制了上游 `nvfp4_gemv_kernel`（`nvfp4_gemv.cuh`）与 `nvfp4_linear_swiglu_decode_kernel` 的主体：`test_nvfp4_decode_pdl.py` 对它们做摘要 pin，检查 twin 去掉开头的 using 与序言调用后与上游主体逐字相同、参数相同，并检查每个钩子的参数与它后面那次普通启动的参数逐个相同。pin 失败时把上游的新主体搬进 twin，再更新摘要；上游改了行的分配（`parent_rows`、`gate_row` 的算法）时，同时改 `nvfp4_decode_pdl_policy.h` 的 `gemv_row`、`swiglu_row`（主机检查会失败）。上游在这些目录里新增单 token GEMV 的启动时，`test_every_one_token_gemv_launch_is_hooked` 失败：加钩子，或在测试里写明不转换。上游自己给这些 kernel 加 PDL 时，删去 T145。
- 依赖启动的安全性不靠 pin，而靠 SASS：找到 nvcc 时 `test_nvfp4_decode_pdl.py` 用 `fork/tools/pdl_sass_check.py` 检查六个 TU 在 sm_90a 与 sm_120a 上的每个 twin（每个架构恰好 80 个；R1、R2、R3），serve 构建里 ctest 的 `sinfer_fork_nvfp4_decode_pdl_sass_test` 用同样的参数查 `sinfer_ops` 里这六个目标文件。
- 测试：`fork/dev test patches`（`fork/patches/tests/native/test_nvfp4_decode_pdl.py`）；serve 构建之后在 `csrc/build-serve` 中运行 `ctest -R '^sinfer_fork_nvfp4_decode_pdl_sass_test$'`（不需要 GPU）；GPU 主机上 `make serve-test-build` 之后运行 `ctest -R '^sinfer_fork_nvfp4_decode_pdl_test$'`。

### T146 TensorRT-LLM 融合 MoE 的依赖启动与 widen 折叠（`SUROGATE_FORK_SERVE_TRTLLM_MOE_CHAIN=1|2|3`，默认关闭）

- 文件：`csrc/src/serve/ops/sparse_moe/trtllm/trtllm_moe.cu`：一行 `#include "surogate_fork/trtllm_moe_chain.h" // fork ledger T146`；`launch()` 末尾的参数 `bool enable_pdl = false`，`runMoe` 的倒数第二个实参由 `false` 改成它；`run()` 末尾读开关、构造 `FoldOffer`、把 `fork_chain.pdl` 传给 `launch()`、`count_round`，以及 `if (fold.taken()) { return; }`（之后是上游的 `widen`）。`csrc/src/third_party/trtllm_moe/fused_moe/cutlass_backend/cutlass_fused_moe_kernels.cuh`：`quantization.cuh` 之后一行 `#include "surogate_fork/trtllm_moe_fold.cuh"  // fork ledger T146`；`gemm2()` 里 `has_different_output_type_tma_ws` 之后、上游 finalize 启动之前的 `if constexpr (std::is_same_v<OutputType, __nv_bfloat16>)` 分支。原因与 5090 检查见 [performance.md](performance.md#tensorrt-llm-融合-moe-的依赖启动与-widen-折叠ledger-t146)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T146 的 `conflict_history`。
- 解决：以上游为准，再放回这几处。`gemm2()` 分支里的 `finalizeMoeRoutingKernelLauncher<Folded, UnfusedGemmOutputType>(...)` 照抄它后面上游那次启动的实参，只换输出（`test_trtllm_moe_chain.py` 逐个比较）：上游改了那次启动时照着改。上游换了 vendored 的 FlashInfer 版本时：先跑 `fork/tools/trtllm_moe_chain_sass_check.py`（或 ctest `sinfer_fork_trtllm_moe_chain_sass_test`），新 kernel 在等待之前访问内存或退出时，确认是否仍能按 `surogate_fork/trtllm_moe_chain.h` 的论证成立，不成立就不要打开第 1 位；finalize 的元素数公式或转换器变了时，改 `trtllm_moe_fold.cuh` 的 `static_assert` 与转换器（主机检查与 SASS 比较会失败）。上游自己打开 `enable_pdl` 或去掉 widen 时，删去对应的那一位，两者都做了就删去 T146。
- 测试：`fork/patches/tests/native/test_trtllm_moe_chain.py`（`fork/dev test patches`，不需要 GPU；找到 nvcc 与 CUTLASS 时还编译 finalize 的两种实例并比较 SASS）；serve 构建之后 `ctest -R '^sinfer_fork_trtllm_moe_chain_sass_test$'`（不需要 GPU）；GPU 主机上 `ctest -R '^sinfer_fork_trtllm_moe_chain_test$'`。

### T142 短 prompt chunk 的长 KV 历史拆到多个 CTA（`SUROGATE_FORK_SERVE_GQA_PROMPT_KV_SPLIT=1|2..8`，默认关闭）

- 文件：`csrc/src/serve/ops/kernel/gqa_attention_prefill_bf16.cuh`（与 T129 共用）：一行 include（`surogate_fork/prompt_kv_split.h`）；`gqa_attention_prefill_bf16_kernel` 的模板参数在 `PvFp8` 之后多一个 `bool KvSplit = false`，最后的参数在 T129 的 `tile_order` 之后多一个 `surogate_fork::prompt_kv_split::Args kv_split = {}`；`d_out0` 在 `KvSplit` 时为 0；`n_block_max`、`n_block_min` 改名为 `n_block_max_all`、`n_block_min_all`，其后 `piece_of<KvSplit>(...)` 给出本 CTA 的 `n_block_min`/`n_block_max`，空闲段提前返回；`l0`/`l1` 定下（含 e4m3 P·V 的缩放）之后、写输出之前的 `if constexpr (KvSplit)` 块写部分结果。`csrc/src/serve/ops/launcher/gqa_attention_prefill.cu`（与 T16、T129 共用）：一行 include（`surogate_fork/prompt_kv_split_launch.cuh`）；e4m3 缓存 `launch` lambda 里、上游 `kernel<<<...>>>` 之前的 `if constexpr (!Sparse && QkFp8 && kGqaPrefillOutSplit<...> == 1)` 块（`try_launch`，成功就返回）；上游那次启动是经函数指针调用的，没有默认实参，所以多传一个 `surogate_fork::prompt_kv_split::Args{}`。`csrc/src/serve/runtime/engine/engine.cpp`：一行 include（`surogate_fork/prompt_kv_split.h`）；`Engine::Impl` 构造函数开头一行 `(void)surogate_fork::prompt_kv_split::mode();`（错误的值在加载之前报错，不论缓存类型）。原因与 5090 检查见 [performance.md](performance.md#短-prompt-chunk-的长-kv-历史拆到多个-ctaledger-t142)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T142 的 `conflict_history`。
- 解决：以上游为准，再放回这几处。切段假设 key 块从 `n_block_min_all` 连续走到 `n_block_max_all`、行最大值 `m0`/`m1` 与行和 `l0`/`l1` 在 epilogue 之前是整行的值（`m` 以缩放后的分数为单位，权重是 `exp2((s − m) log2 e)`）：上游改了 softmax 的单位（例如把 `Log2E` 并进 `scale`）、`l` 的缩放或 epilogue 的写法时，改 `merge_weights` 与 `store_partial`；上游新增按 `blockIdx.z` 取别的东西、或让 512 宽以下的头也用 z 维时，重新检查 `d_out0` 与 `piece_of` 的段号；上游开始对 key 块做非连续的遍历（例如 dense 也走 gather）时，`piece_of` 只能用于连续的范围，拆分要关掉或改写。上游给 kernel 加了参数时，把 `kv_split` 留在最后，并在 `try_launch` 的调用里补上。上游改了 prefill 图的 warm-up 顺序时，与 T141 一样确认捕获前那个 stream 上已有一次 eager 的 prompt 启动。上游自己做了 split-KV 的 prompt kernel 时，删去 T142。上游改了 `Engine::Impl` 的构造函数时，把 `mode()` 那一行留在最前面（在任何加载之前）。上游改了 `kGqaPrefillBr`（64）时，同时改 GPU 测试的 `kQueryTile`（测试用它算 expected）。上游改了补齐行（超出有效 token 的输出行）写零的位置或写法时，拆分实例里仍只让第 0 段写（`zeroes_pad_rows<KvSplit>`），并同步主机检查里 `check_pad_rows` 对 kernel 路径的模拟。
- 测试：`fork/patches/tests/native/test_prompt_kv_split.py`（`fork/dev test patches`，不需要 GPU），`test_prompt_tile_order.py` 也读到 T142 多出的参数；GPU 上的 `ctest -R '^sinfer_prompt_kv_split_test$'`。

### T134 可训练 LM 头的权重梯度在前向里算（`SUROGATE_FORK_LMHEAD_HEAD_DW=1` 加 T107 的 `forward_grad`，默认关闭）

- 文件：`csrc/src/runtime/ops/fused_lm_head_loss.cpp`（与 T71、T107、T108、T109 共用）：未压缩前向的 T107 块把 head 的梯度留在 `fork_head_grad` 里，并把它、`&mGrads` 与请求的 `micro_step` 传给 `forward_gradient_buffer`；每块 `forward_grad_chunk` 之后的 `forward_weight_grad_chunk`；反向的 `backward_plan_for` 多传 `d_weight_ptr->Data` 与 `d_weight_accumulate`。`csrc/src/runtime/executor/graph_executor.cpp`：一行 include（`surogate_fork/lmhead_passes.h`）；`execute_forward(const ExecutionRequest&)` 中 `begin_step()` 之后的 `start_micro_step_early`；`execute_backward(const ExecutionRequest&)` 中上游 micro-step 开始之前的 `micro_step_started_early` 分支，分支里用反向请求的步数调用 `grads.fork_set_last_micro_step(...)`（前向请求不带步数）。`csrc/src/runtime/dsl/dsl_grad_store.h`：`is_last_micro_step()` 之后的一个 setter `fork_set_last_micro_step`。`fused_lm_head_loss.cpp` 开头 T107 的 `forget` 调用多传 `mRunState.MainStream`（T134 用它判断记录是否属于当前捕获）。原因与 5090 检查见 [performance.md](performance.md#可训练-lm-头的权重梯度也在前向里算t134)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T134 的 `conflict_history`。
- 解决：以上游为准，再放回这几处。前提由 `test_lmhead_head_dw.py` 的 pin 检查：反向对可训练的 head 按 0..n−1 走块（`chunk_order` 不复用）、累加规则 `d_weight_accumulate || (nano_step != 0)` 与 dW 的 `matmul` 调用（`forward_weight_grad_chunk` 发出同样的调用）、`d_weight_accumulate` 来自 `mAccumulateTensors`，而它由 `bind_param_gradient_tensors_for_backward` 按 `mAccumulate` 填、`mAccumulate = micro_step > 0` 且 micro-step 0 时 `zero_all`；`execute_backward` 里只有那一处开始 micro-step，`start_micro_step` 里 `mIsLastMicroStep = (micro_step == total_steps - 1)`，`make_forward_request` 不设 `grad_accum_steps`。上游开始在前向里读 `is_last_micro_step()`，或让 `start_micro_step` 按 `total_steps` 做别的事时，要让提前开始拿到真实步数；上游改了其中任何一项（例如反向改变块顺序、在前向与反向之间写梯度、换了累加标志的来源、把清零挪到别处）时，先确认前向的 dW 仍与反向的调用序列相同，再改 `forward_dw_accumulate` 或提前开始的条件；做不到就删去 T134。上游自己让可训练的 head 不再重算 logits 时，比较两种做法，再决定是否删去 T134。
- 测试：`fork/patches/tests/native/test_lmhead_head_dw.py`、`test_lmhead_passes.py`（`fork/dev test patches`，不需要 GPU）。

### T136 decode 图的 executable 只留 K 个批大小（`SUROGATE_FORK_SERVE_GRAPH_LRU=K`，默认关闭）

- 文件：`csrc/src/serve/family/impl/runtime/layouts_impl.h`：一行 include，建计划时读一次开关（`setting()`），None 分支的批容量改为经过 `booked_batches()`；`csrc/src/serve/family/impl/runtime/program.h`：一行 include 与成员 `ordinary_graph_lru`；`csrc/src/serve/family/impl/runtime/program_impl.h`：`prepare_graphs` 里打开缓存、两个普通 family 改由 `qualify()` 检验、`fill()`、显存检查的拒绝条件与信息，`launch_ordinary_round` 里 `install_graph_profile` 之前的 `admit`/`ensure`（普通）与 `ensure`（串联）。逻辑都在 `fork/native/include/surogate_fork/decode_graph_lru.h`；`surogate/_fork/colocate_concurrency.py`（T94 的模块）在开关设为 K 时只给前 min(K, 128) 个 lane 扣图的预留。原因与 5090 检查见 [performance.md](performance.md#decode-图的-executable-只留-k-个批大小ledger-t136)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T136 的 `conflict_history`。
- 解决：以上游为准，再放回这几处。`qualify()` 照抄 `instantiate_graph_family` 的检验调用，`test_decode_graph_lru.py` 把两者的调用序列逐条比较：上游改了检验步骤（多一次 launch、改用 instantiate 代替 update 等）时测试失败，照着改 `qualify()`。上游改了 `DecodeGraphProfile`/`DecodeGraphTopology`/`DecodeGraphFamily` 的字段、`topology_class` 的编码（测试的假引擎按 `class × limit + (b − 1)` 捕获）、`install_graph_profile` 的重建条件，或在别处使用普通 family 的 executable 时，看 `release()` 与 `ensure()` 是否仍对。上游改了 `launch_ordinary_round` 里 `DeviceContext::synchronize` 的含义或名字时，改两处 `ensure` 的同步参数（只有 trace 调用它）。上游改了普通图的每 lane 预留（qwen3_5 `variant.h`）或开始按需实例化、把 executable 在批大小之间共享时，重新评估 T136，可能删去。
- 测试：`fork/patches/tests/native/test_decode_graph_lru.py` 与 `fork/patches/tests/grpo/test_colocate_concurrency.py`（`fork/dev test patches`，不需要 GPU）。

### T130 回放直接用前向保留的 qkv、注意力输出投影与 gate/up（`SUROGATE_FORK_KEEP_GEMM=1`，默认关闭）

- 文件：`csrc/src/runtime/ops/matmul.cpp`，`dispatch_matmul` 末尾、LoRA slice 之后一行 `fork_keep_gemm_record(op, out)`；`csrc/src/runtime/ops/matmul_swiglu.cpp`，`dispatch_matmul_swiglu` 末尾一行 `fork_keep_gemm_record(op, up_out)`；`csrc/src/runtime/executor/compiled_ops_execute.cpp`，`replay_layer_forward` 的 op 循环中 T31 跳过死 op 之后、tiled MLP 之前一行 `if (fork_keep_gemm_restore(op)) continue;`，以及 persist 循环开头一行 `fork_keep_gemm_owns`；`csrc/src/runtime/executor/compiled_ops.h`，一个前向声明、存储成员与三个成员声明（紧跟 T117 的成员），以及 `set_recompute_enabled` 之后一个公开的 `fork_keep_gemm_prepare` 声明；`csrc/src/runtime/executor/graph_executor.cpp`，`execute_forward` 里预热权重缓存的 if/else 链之后、`auto run_ops` 之前一行 `if (!in_capture) mCompiledExecutor->fork_keep_gemm_prepare(*mCompiledForward, T);`。`surogate/grpo/native_colocate.py`，`grpo_native_colocate` 里紧跟 T117 的 `disable_under_sleeping_server(execution, logger)` 之后的 T130 一段（import 与 `turn_off_under_sleeping_server(execution, logger)`，在 `GRPOTrainer` 建立之前）。成员定义在 `fork/native/src/keep_gemm_dispatch.cpp`。原因与 5090 检查见 [performance.md](performance.md#回放直接用前向保留的-qkv注意力输出投影与-gateupledger-t130)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T130 的 `conflict_history`。
- 解决：以上游为准，再放回这几处。record 必须在 LoRA slice 之后（保留的是加上 LoRA 的输出）；restore 必须在 T31 的死 op 跳过之后、tiled MLP 与 `op.fn` 之前。上游改了 `qkv`、`att_out`、`up` 的共享策略（`attention.py`、`mlp.py`，pin 住）、改了 `dispatch_matmul_swiglu` 里 `swiglu_forward` 的调用（pin 住；restore 要用同一个调用重建激活）、改了 block 激活槽的重新指向（`forward_hook_point` 的 switch），或让回放的 persist 一步之外的地方复制已保存张量时，重新判断逐位相同与零复制。prepare 必须在任何捕获之外、在 op 运行或被捕获（整段 graph、split-attention 分段）之前；上游把这些 matmul 挪进别的捕获路径、或在 prepare 之后才分配保存缓冲时，重新核对计划读到的空闲显存。上游改了 `matmul_op_from_weight` 里哪些权重映射到同一个 `MatmulOp`（pin 住 Qwen3.5 的那一组）时，槽按（层，投影，序号）区分仍然成立，但要核对 `keepable_kind`。上游改了优化器状态或反向跨层缓冲的分配时机（现在都在第一次前向之后），重新核对“没有 LoRA 时不起作用”与余量的说法；`prepare_needs_block` 跳过放得下的块这一条不能去掉（探针模拟分段重放时会失败）。上游改了 split-attention 分段或整段前向 graph 的缓存方式（`mFwdSegGraphs`、`mForwardGraph`，例如按请求类型分开缓存、或在评估前后重置）、`mSplitAttentionGraphs`/`mCapturing` 的设置时机，或让反向在 split 模式下也被捕获时，重新核对 `Captures` 与 `rearm`：准备步骤按这次前向要走的缓存把记录标成有效，前提是那个缓存里的 graph 正是最近一次被捕获、并且由训练前向复制进槽的那个。`graph_executor.cpp` 里 `fork_keep_gemm_recapture` 的调用必须在 `use_split_attention`/`use_graphs` 决定之后、B/T 重置检查与 `capturing` 决定之前（它调用上游的 `reset_cuda_graphs()`，让这次训练前向重新捕获评估捕获的 graph）；上游改了 `reset_cuda_graphs()` 的范围、或让 graph 在别处被重置时，重新核对 `Captures::forget` 的时机。上游自己保留这些输出时删去 T130。
- 测试：`fork/patches/tests/native/test_keep_gemm.py`、`fork/patches/tests/grpo/test_keep_gemm_colocate.py`（`fork/dev test patches`，不需要 GPU）。上游改了 `grpo_native_colocate` 里 `shared_execution` 与 `GRPOTrainer` 的顺序、或让 serve 路径的训练不再让 `SharedServer` 释放 KV、`begin_training` 不再调用 `reset_decode_state` 修剪 decode 页池时，重新判断两条路径上关掉开关这一条。

### T131 FP8 delayed scaling 下的回放掩码（`SUROGATE_FORK_REPLAY_DCE_FP8_DELAYED=1`，默认关闭，需要 T31）

- 文件：`csrc/src/runtime/executor/compiled_ops_execute.cpp`，与 T31 同一处：匿名命名空间里 `fork_replay_live_mask` 多一个模板参数 `recorded_by` 和一个只给 delayed scaling 用的缓存；`replay_layer_forward` 中 op 循环之前，T31 的条件改为 `replay_live_mask::active(mRunState.has_fp8_delayed_scaling())`，delayed scaling 下按 `fp8_quantizer_index` 给出每个 op 的记录编号，前向不覆盖整张图（`mFwdOpLo`/`mFwdOpHi`）时不用掩码。`csrc/src/runtime/executor/graph_executor.cpp`：多一行 include，`init_compiled_execution` 的第一句调用 `replay_live_mask::validate_switches()`，让错误的值在建执行器时就被拒绝（不开重计算时没有回放，否则永远不检查）。逻辑在 `fork/native/include/surogate_fork/replay_live_mask.h`（`active`、`validate_switches`、`parse_fp8_delayed_switch`、`delayed_prunable`）。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T131 的 `conflict_history`。
- 解决：以上游为准，再放回这几处（先放 T31）。逐位相同的论证依赖这些上游事实，`test_replay_dce_fp8_delayed.py` 把它们 pin 住：记录是对 float 位的无符号 `atomicMax`（`handle_absmax_reduction`）；`begin_step` 只在 micro step 0 清零记录；只有优化器步里的 `delayed_scaling_update` 读记录；delayed scaling 下 SwiGLU、融合 gate/up 与融合残差 norm 不预量化；down 投影记录 `FWD_SWIGLU`。上游让记录变成覆盖写或求和、在前向与回放之间更新 scale、按调用计数、让反向读 FP8 前向缓冲，或改了 `fp8_quantizer_index` 的映射时，T131 不再成立，先关掉再重新判断；上游自己在回放中跳过这些 op 时删去 T131。
- 测试：`fork/patches/tests/native/test_replay_dce_fp8_delayed.py`；GPU 检查见 [performance.md](performance.md#fp8-delayed-scaling-下的回放掩码t131)。

### T135 可训练权重的 FP8 图像（`SUROGATE_FORK_FP8_TRAINABLE_CACHE=1`，默认关闭）

- 文件：`csrc/src/runtime/executor/graph_executor.h`（`surogate_fork::fp8_trainable::State` 的前置声明；`mForkFrozenBaseDone` 之后两个成员函数声明与 `mForkFp8Trainable`）；`csrc/src/runtime/executor/graph_executor.cpp`（一行 include；`execute_forward(const ExecutionRequest&)` 中解码分支之后、`try {` 的第一句、`execute_forward(request.batch, ...)` 之前的 `fork_fp8_trainable_forward(request, comm.world_size())`（在 try 里面，钩子抛出时 catch 照样恢复保存清单、请求上下文与绑定）；`execute_backward(const ExecutionRequest&)` 中反向之后、`mActiveExecutionRequest = nullptr;` 之后的 `fork_fp8_trainable_backward_done(request)`）。逻辑在 `fork/native/include/surogate_fork/fp8_trainable_images.h` 与 `fork/native/src/fp8_trainable_images.cpp`。原因与 5090 检查见 [performance.md](performance.md#可训练权重的-fp8-图像t135)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T135 的 `conflict_history`。
- 解决：以上游为准，再把这三处放回；前向那一行必须在前向运行之前、在执行器自己的图捕获之外（`execute_forward(B, T, ...)` 里的 `trace_or_execute_cuda_graph_with_stack` 之前），反向那一行在反向之后。`test_fp8_trainable_images.py` 的 pin 检查图像要复现的上游代码：recipe 前向与 dgrad 的逐次量化（`abs_max`、`quantize_with_abs_max`、`transpose`、scale 拷贝、只对 BF16 权重、(K, N) 缓存当作 W^T）、分派只读 initialized 的缓存条目、`get_fp8_cached_weight(_transposed)` 继续拒绝可训练权重、`for_each_fp8_cacheable_weight` 只枚举块权重、评估请求设 `reduce_loss_on_completion` 而训练前向不设。上游改了其中任何一项（例如权重改用 delayed scaling、dgrad 改用融合的量化转置、缓存开始接受可训练权重或有了自己的失效机制、新增一个在累加窗口中间写权重的地方）时，先确认图像仍与逐次量化逐字节相同、重建时机仍覆盖每个写入者，再改头文件的 `Contract` 或 `rebuild`；上游自己缓存了可训练权重的图像时，比较两种做法，再决定是否删去 T135。
- 上游的整步 graph 预热或优化器状态的分配时机变了时（`py_train.cpp` 的 `run_warmup`、`prepare_optimizer_state_for_graph`），重新核对 `fp8_trainable_images.h` 的 `admission`（捕获中第一次需要图像时拒绝）与 performance.md 里“检查看不到优化器状态”的说明。
- 测试：`fork/patches/tests/native/test_fp8_trainable_images.py`（`fork/dev test patches`，需要 C++17 编译器，不需要 GPU）。

### T147 反向的 wgrad 放到第二条流（`SUROGATE_FORK_BWD_WGRAD_STREAM=1`，默认关闭）

- 文件：`csrc/src/recipes/recipe.cpp`（一行 include；`Recipe::backward_matmul` 里 dgrad 之前构造 `surogate_fork::wgrad_lane::Pair fork_wgrad`，wgrad 的 `matmul` 用 `fork_wgrad.workspace(rs.CuBlasWorkspace)` 与 `fork_wgrad.stream()`，函数末尾 `fork_wgrad.join(rs)`）；`csrc/src/recipes/fp8_hybrid/fp8_hybrid_recipe.cpp`（一行 include；`FP8HybridRecipe::backward_matmul` 的 BF16 回退同上，bias 归约也在 `fork_wgrad.stream()` 上；FP8 路径在 E5M2 量化 dY 之后构造 `Pair`，第 3 步两处释放改成 `if (!fork_wgrad.hold(...))`，第 4 步的七处 `ctx.stream` 改成 `fork_wgrad.stream()`、工作区改成 `fork_wgrad.workspace(...)`，函数末尾 `join`）；`csrc/src/runtime/training/model.cpp`（一行 include；`IRunState` 构造函数里事件预热之后 `surogate_fork::wgrad_lane::attach(*this)`，析构函数里 `destroy_stream(MainStream)` 之前 `detach(MainStream)`）。fork 文件：`wgrad_lane.h`（协议，主机可测）、`wgrad_lane_runtime.h` 与 `fork/native/src/wgrad_lane.cpp`（CUDA 一侧），`fork_native.cmake` 把它加入 `surogate-common`，GPU 用例 `fork/native/tests/test-fork-wgrad-lane.cpp` 加入 `integration-tests`。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T147 的 `conflict_history`。
- 解决：以上游为准，再放回这几处。`test_wgrad_lane.py` 从源码截出两个 `backward_matmul` 的函数体，删去 T147 的行得到上游的文本，在设备模型上比较；上游改了这两个函数（多了 kernel、改了临时张量的分配或释放顺序、换了流或工作区）时，先让检查重新通过：新的 dgrad 临时张量如果在 wgrad 分配之前释放，要用 `hold()` 留到 join；新的 wgrad 准备工作放到 `fork_wgrad.stream()` 上；一次调用要留的临时张量超过四个时改 `BasicPair::kMaxHeld`。上游给 wgrad 用了别的 GEMM 入口（不经过 `matmul(..., workspace, ...)`）时，确认它的工作区仍是 lane 自己的。上游的 `matmul` 让算法选择依赖工作区地址（而不只是大小）、或开始在捕获的流上调优时，`test_the_algorithm_choice_depends_on_the_workspace_size_only` 失败：重新论证逐位相同，必要时删去 T147。上游自己把 dgrad 与 wgrad 放到不同的流时，比较两种做法再决定是否删去。
- 测试：`fork/patches/tests/native/test_wgrad_lane.py`（`fork/dev test patches`，需要 C++17 编译器，不需要 GPU）；GPU 上 `integration-tests '[wgrad_lane]'`，见 [performance.md](performance.md#反向的-wgrad-放到第二条流t147)。

### T148 采样排序键只按一个列 tile 预留（`SUROGATE_FORK_SERVE_SORT_TILE=16|32|64`，默认关闭）

- 文件：`csrc/src/serve/ops/common/sampling_workspace.h`：`make_sampling_workspace_layout` 多一个默认为 0 的参数 `sort_columns`，两份排序键按 `sorted = min(sort_columns, columns)` 列预留（参数为 0 时就是 `columns`）；`csrc/src/serve/ops/launcher/sampling.cu`（与 T42、T127、T128 共用）：一行 include（`surogate_fork/sampler_sort_tile.cuh`），`sampling_workspace_exact_bytes` 与 `sample_batch_launch` 建布局时传 `surogate_fork::sort_tile::sort_columns(...)`，上游的排序与 `select(sampling_wide_kernel)` 两个启动包在 `if (!surogate_fork::sort_tile::launch(...)) { ... }` 里（在 T127 的 `prepare` 之后、`commit` 之前）；`csrc/src/serve/ops/wrapper/speculative_round.cpp`：一行 include（`surogate_fork/sampler_sort_tile.h`），`speculative_accept_greedy_drafts_workspace_capacity_bytes` 在调用 `sampling_workspace_capacity_bytes` 之前开一个 `surogate_fork::sort_tile::UntiledScope`（启动器按每个 batch 行绑定不分 tile 的布局，行跨度必须是上游的）。逻辑都在 `fork/native/include/surogate_fork/sampler_sort_tile.h` 与 `.cuh`。原因与 5090 检查见 [performance.md](performance.md#采样排序键只按一个列-tile-预留ledger-t148)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T148 的 `conflict_history`。
- 解决：以上游为准，再放回这几处。tile 循环调用的是上游的 `sampling_sort_launch` 与 `sampling_wide_kernel`，只把指针移到 tile 的第一列，所以上游改这两者的内部时不用改 fork；`test_sampler_sort_tile.py` 的设备代码检查把它们从源码截出来运行，会跟着检查。要看的是：上游改了 `sampling_sort_launch` 的参数或行跨度（`row_stride`）、`sampling_wide_kernel` 的参数，或让一列的排序读别的列（跨列的 config、共享的 `token_counts`）时，按新写法改 `launch_tiles`，必要时删去 T148；上游改了 `make_sampling_workspace_layout` 的区域顺序或对齐时，重跑布局检查；上游改了推测接受的容量函数或它的启动器（`speculative_round.cu` 不再用 `make_sampling_workspace_layout(token_domain, cols)`，或容量不再经过 `sampling_workspace_capacity_bytes`）时，`test_the_speculative_stride_is_upstreams` 与 `test_the_layout_hunk` 会失败：重新确认启动器绑定的布局与容量预留的行跨度一致，把 `UntiledScope` 放到新的容量计算之前。上游让已登记目标一次验证超过 16 列（`kMaximumMtpDraftTokens`、`kMaximumDFlashDraftTokens` 加 1，或 T78 的 `kMaxDrafts` 加 1）时，测试 `test_no_speculative_round_verifies_more_than_the_minimum_tile` 失败：推测路线本身由 `UntiledScope` 保护，这个测试只确认文档里“已登记目标不受 tile 影响”的说法，按新上限改文字即可。上游自己缩小了排序工作区时，删去 T148。
- 测试：`fork/patches/tests/native/test_sampler_sort_tile.py`（`fork/dev test patches`，不需要 GPU；布局检查与推测跨度检查需要 CUDA 头文件，没有时跳过）；`fork/patches/tests/native/test_sampler_bounded.py` 的启动点 pin 也计入 T148 的 hook。`fork/card/tests/test_card.py` 的 T148 测试从 `sampling_workspace.h` 读排序 tile 的大小，在 `sampling_sorted.cuh` 里钉住 `sampling_sort_launch` 的一次排序启动与归并循环（`for (int64_t run = kSamplerSortTile; run < domain; run *= 2)`），按它们核对卡片文字里的启动次数；还要求有一个并发超过 16、带 `--batch-invariant` 的 sampled diff，`b_expect` 能匹配 `sort_tile::tile()` 打印的那一行，pass 文字里的请求数与采样设置数等于 `serve_sampled_diff.py` 的 PROMPTS × VARIANTS × `--repeat` 默认值。上游改 `kSamplerSortTile`、`sampling_sort_launch` 的启动或归并循环时它们会失败，按新写法重算启动次数，再改 performance.md 与卡片文字。

### T132 不开重计算时 MoE 层在反向重建 X 与 A（`SUROGATE_FORK_MOE_LEAN_SAVES=1`，默认关闭）

- 文件：`csrc/src/runtime/executor/graph_executor.cpp`，`GraphExecutor::init` 中 `derive_backward_graph` 之后、合并保存列表之前一行 `fork_moe_lean_rewrite(...)`，以及选用模块自带反向图的分支里一行 `fork_moe_lean_module_backward(...)`（让错误的开关值在那里也被拒绝）；`csrc/src/runtime/executor/compiled_ops_save.cpp`，一行 include、匿名命名空间里的 `fork_moe_lean_skips`，以及 `save_moe_layer_tensors` 中紧跟 T30 跳过之后的一个跳过；`csrc/src/runtime/executor/compiled_ops.h`，`fork_moe_lean_rewrite` 与 `fork_moe_lean_module_backward` 的声明与成员 `fork_dispatch_moe_remat`；`csrc/src/runtime/dsl/graph_compiler.h`，`Unknown` 之后的 `ForkMoERemat`；`csrc/src/runtime/dsl/graph_compiler.cpp`，一行 include、`op_type_from_string` 的一项、`is_capture_unsafe_op_type` 的一个 case，以及 `GraphCompiler::compile` 的 Mapped 输出链里、`{B,T,C}` 默认分支之前的一个 `ForkMoERemat` 分支（输出的 dtype 与 `remat_output_shape` 给出的形状）。原因与 5090 检查见 [performance.md](performance.md#不开重计算时-moe-层在反向重建-x-与-aledger-t132)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T132 的 `conflict_history`。
- 解决：以上游为准，再放回这几处。改写依赖这些上游事实，`test_moe_lean_saves.py` 把它们 pin 住：gate/up 与 down 的反向规则把激活放在输入 1 并读 `saved_ref(inp)`；路由器 matmul 的反向保存它的输入 x；`dispatch_moe_permute` 用 `moe_saved_key(layer, "moe_gather_indices")` 持久化 gather 下标并用 `moe_permute_tokens` 取行；`dispatch_swiglu` 的二维路径调用 `swiglu_forward(out, inp, nullptr, 1, N, D, ...)`；gather 与 SwiGLU kernel 没有原子操作；`save_moe_layer_tensors` 复制每个 MoE 名字的张量、不看保存列表；`swiglu` 没有反向 dispatch；`GraphCompiler::compile` 对没有形状规则的反向输出抛出（`check_shape_fallbacks`），Mapped 输出带形状时计入反向栈。上游重排输出形状链或改了默认分支时，`ForkMoERemat` 分支仍放在默认分支之前；上游改了这些调用或参数时，`fork_dispatch_moe_remat` 要跟着用同样的调用，否则不再逐位相同；上游让 `moe_permute` 的下标不再持久化、或改由别的 op 产生 gate/up 的输入时，改写会找不到链（日志写 `0 of N`）或 remat 抛出异常，先关掉再重新判断。上游给 `CompiledOpType` 加了新值时，`ForkMoERemat` 仍放在 `Unknown` 之后。上游自己不保存 X、A 或做了同样的重建时删去 T132。
- 测试：`fork/patches/tests/native/test_moe_lean_saves.py` 与 `test_moe_replay_saves.py`（`fork/dev test patches`，不需要 GPU）；`test_moe_lean_saves_gpu.py`（GPU，开关打开时反向图能编译）；GPU 检查见 [performance.md](performance.md#不开重计算时-moe-层在反向重建-x-与-aledger-t132)。卡上的 `auto_true` 读数（`fork/card/experiments.toml` 的 sft 指标，T132-auto 用）数 T93 的 `[recompute: auto] recompute=true:` 一行；T93 改了这一行的写法时跟着改，`test_moe_lean_saves.py` 的卡片测试会失败。

### T133 Qwen3.5 GDN 训练保留前向的 o、H 与 VNew（`SUROGATE_FORK_GDN_KEEP=1`，默认关闭，需要 T102）

- 文件：`csrc/src/runtime/ops/gated_delta_rule.cpp` 两处：前向 `dispatch_gated_delta_rule_common` 里 `cudaStream_t stream` 之后、L2 norm（`const bool use_l2norm`）之前的 `fork_gdn_keep_restore(...)` 条件（返回 true 就存两个输出并返回）；反向里 T102 的 `const bool fork_varlen` 之前一行 `fork_gdn_keep_backward_layer(op_layer_idx(op));`。`csrc/src/runtime/executor/compiled_ops.h`：一个前向声明、存储成员、两个层号成员与五个成员声明（紧跟 T130 的成员）。`csrc/src/runtime/executor/graph_executor.cpp`：一行 include，`init_compiled_execution` 的第二句（T131 那一句之后）`surogate_fork::gdn_keep::validate_switches();`。成员定义在 `fork/native/src/gdn_keep_dispatch.cpp`，记账在 `fork/native/include/surogate_fork/gdn_keep.h`；T102 的 `gdn_varlen.h`（`plan_backward(kept_h)`）与 `gdn_varlen.cpp`（槽的绑定）是 fork 自有文件。原因与 5090 检查见 [performance.md](performance.md#qwen35-gdn-训练保留前向的-oh-与-vnewledger-t133)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T133 的 `conflict_history`。
- 解决：以上游为准，再放回这几处。restore 必须在输出分配（`out_val`、`state_val`、`out_ptr`、`final_state_ptr`）之后、L2 norm 与 decode/parity 分支之前；反向那一行必须紧挨在 T102 的调用之前（`test_gdn_keep.py` pin 住）。上游改了 GDN 前向 kernel 的序言或逐文档循环时先按 T102 的条目处理，再跑 `test_gdn_varlen.py` 的 kept 比较：上游让 fwd_h 的 H/VNew 依赖最终状态的写入、加入原子操作或让前向与反向用不同的 tile 时，保留的字节不再等于反向重算的字节，先关掉再重新判断。上游改了 GDN op 的共享策略（让回放不再运行这个 op，或保存了核心的 o）时，回放一半的收益已经由上游拿到，只剩反向的 fwd_h；上游自己保留 H/VNew 时删去 T133。上游改了 `init_compiled_execution` 的开头时，检查仍在建执行器时、任何前向之前运行。`graph_executor.cpp` 里 T117 在前向之前建 W^T 图像的两行同时问 `gdn_keep::may_keep`：上游改了 FP8 缓存的建立时机（例如在第一次前向之前全部建好）时，两处一起删掉。T93 的 `blockers`（`surogate/_fork/recompute_auto.py`）与 T100 的一样有一项 T133 的条件，开关改名时一起改。
- 测试：`fork/patches/tests/native/test_gdn_keep.py` 与 `test_gdn_varlen.py`（`fork/dev test patches`，不需要 GPU；后者需要 Triton 与 CPU 的 torch，有 GPU 时多一项 GPU 上的逐位检查）；`test_micro_batch_auto.py`、`fork/patches/tests/grpo/test_keep_attention_colocate.py`。

### T152 回放在 fp8-hybrid 下也用 T130 保留的投影输出（`SUROGATE_FORK_KEEP_GEMM_FP8=1`，默认关闭，需要 T130）

- 文件：`csrc/src/runtime/executor/compiled_ops.h`，紧跟 T130 的 `fork_keep_gemm_recapture` 声明之后一行 `fork_keep_gemm_fp8_primes` 声明；`csrc/src/runtime/executor/graph_executor.cpp`，T117 的 include 之后一行 `#include "surogate_fork/keep_gemm_fp8.h"`，以及 `execute_forward` 里 T130 的 `fork_keep_gemm_prepare` 调用之前的一段：`fork_keep_gemm_fp8_primes` 为真、并且 `primes_transposed_before_forward` 为真时调用 `prime_fp8_weight_cache_transposed({})`。其余都在 fork 自有文件里：`keep_gemm_fp8.h`、T130 的 `keep_gemm.h`（`RunFacts::fp8_hybrid_lifted`）与 `keep_gemm_dispatch.cpp`。原因与 5090 检查见 [performance.md](performance.md#回放在-fp8-hybrid-下也用-t130-保留的投影输出ledger-t152)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T152 的 `conflict_history`。
- 解决：以上游为准，再放回这两处。预热必须在 T130 的 prepare 之前、捕获之外；条件里用的是 `fp8_weight_cache_enabled()`、T35 的 `captures_follow_decision()` 和 `backward_captures`（反向自己的捕获条件：`mBackwardGraphsEnabled`、`mBackwardGraphCapturable`、`doc_masking_active`、`has_capture_unsafe_ops` 与反向图的 `mlp_tile_groups`，即 `execute_backward` 的 `use_graphs` 去掉 `in_capture`；不是前向的 `use_graphs`），与 `execute_backward` 预热 W^T 的条件一致（`test_keep_gemm_fp8.py` pin 住两处，并逐个输入对照上游的两个分支）。上游改了反向预热 W^T 的条件或时机、或者改了 `needs_split_bwd`/`use_graphs` 的组成时，跟着改 `backward_captures` 与 `primes_transposed_before_forward`。逐位相同的论证依赖上游的以下几点，`test_keep_gemm_fp8.py` 都 pin 住了：delayed scale 只在优化器步更新；amax 记录是 atomicMax，每步清零一次；`dispatch_matmul_backward` 不读 `inp_quant`；冻结权重没有权重梯度；norm 与 SwiGLU 的预量化只在 JIT scaling 下做；fp8-hybrid 总是建 scaling 状态。上游改了其中任何一点（例如每个 micro-step 更新 scale、反向用前向的 FP8 缓冲、回放用不同的量化路径），重新判断逐位相同；判断不了就让 `lifts` 返回假。上游自己在 FP8 下保留这些输出时删去 T152。
- 测试：`fork/patches/tests/native/test_keep_gemm_fp8.py`，以及 T130 的 `test_keep_gemm.py` 与 `test_micro_batch_auto.py`（`fork/dev test patches`，不需要 GPU）。

### T151 冻结专家的输入梯度走 FP8（`SUROGATE_FORK_MOE_FP8_DGRAD=1|release`，默认关闭，需要 T112；`release` 还需要 T113/T114）

- 文件：`csrc/src/runtime/ops/moe_grouped_gemm_down.cpp` 与 `moe_grouped_gemm_gate_up.cpp` 各一处：反向里 `zero_d_input();` 那个分支之后、BF16 的 `moe_grouped_gemm_*_backward` 之前加一个 `else if (fork_moe_fp8_dgrad(...))` 空分支（注释 `fork ledger T151`）；`csrc/src/runtime/executor/compiled_ops.h` 一处成员声明（T133 的成员之后）。与 T112 共用这两个 op 文件，hook 不相邻。代码在 `fork/native/src/moe_fp8_dgrad_dispatch.cpp`、`fork/native/include/surogate_fork/moe_fp8_dgrad.h`，`frozen_base_storage.cpp` 的专家分支（T113/T114 的文件）与 `moe_fp8_bs_dispatch.cpp`（T112 的文件）。原因与 5090 检查见 [performance.md](performance.md#冻结专家的输入梯度走-fp8t151)。
- 反向回放：还没有做；照“测量依据”的方法补上，记进 T151 的 `conflict_history`。
- 解决：以上游为准，再把分支放回 `zero_d_input()` 分支之后、BF16 dgrad 之前，并保持在 QLoRA 刷新（`refresh_moe_experts_if_needed`）与 `backward_moe_base_weights` 之后（`test_moe_fp8_dgrad.py` pin 住顺序）。down 反向传 `expert_offsets_ptr`（`const int*`），gate_up 反向传 `expert_offsets_ptr->get<int>()`：上游改了这两个变量的类型时跟着改。上游的 BF16 dgrad 是 beta = 0 的覆盖写；上游改成累加进 d_input（例如与 LoRA 的输入梯度合并）时，FP8 路径也要改成累加，否则结果错。上游改了 `transpose(dst, src, rows, cols)` 的约定、`MoEFP8WeightCacheEntry` 或 `attach_moe_fp8_cache` 的预算规则时，W^T 图像的建法与键一起改。上游自己给专家加了 FP8 dgrad 或释放 BF16 专家的路径时，比较两种做法，再决定是否删去 T151。
- 测试：`fork/patches/tests/native/test_moe_fp8_dgrad.py`（`fork/dev test patches`，不需要 GPU；nvcc 与 CUTLASS 在时多一项布局检查，CUDA 头文件在时多一项 E4M3 舍入的比较）。`fork/native/tests/test-fork-moe-fp8-dgrad.cpp`（`[t151]`，在 `integration-tests` 中，GPU 主机上运行 `fork/dev test native`）调用钩子用的 `fill_forward_image`、`build_transposed_image`、`run_dgrad`，与上游的 `moe_grouped_gemm_{gate_up,down}_backward` 比较；上游改了这两个函数的签名或 (n, k) 的含义时跟着改。

### 移动过的上游笔记与删除的文件

- 上游修改已移动的笔记：没有冲突，修改合入 `docs/upstream-notes/` 中的文件。
- 上游删除已移动的笔记：rename/delete 冲突，第 5 步自动处理。
- 上游把已移动的笔记改名到别处：rename/rename 冲突，需要手动处理。通常接受上游的新位置：`git rm` fork 的副本，`git add` 上游的新路径，并删去对应的 `[[relocation]]`；新位置仍在根目录时，第 6 步会再次归位。
- 上游重新修改 fork 已删除的 `RELEASE_v1.4.0.md`：modify/delete 冲突。确认仍没有引用后 `git rm`；如果上游重新启用了它，就保留文件并删去 `[[deletion]]`。
- 上游文档新增指向已移动笔记（或已删除文件）旧路径的链接，或者上游在已移动的笔记中新增相对链接（链接从 `docs/upstream-notes/` 解析，因而失效）：第 7 步以退出码 4 停下并列出这些链接。通常把笔记移回根目录：`git mv docs/upstream-notes/<文件> <文件>`，删去 ledger 中对应的 `[[relocation]]`（已删除的文件则恢复它并删去 `[[deletion]]`），在 `fork/tools/gen_maps.py` 的 `DOC_RULES` 中给根目录的这个文件分类，运行 `fork/dev map`。确实要接受失效链接时，自己把第 7 步列出的行（`<文档>\t<链接目标>`）加入 `fork/tools/doc_links_baseline.txt`。然后提交并 `fork/dev sync --continue`。第 6 步不会移动有链接指向、或者自己带相对链接的新笔记，所以这种情况只发生在以前移动或删除的路径上。
- 上游在已移动的笔记中新增的相对链接从 `docs/upstream-notes/` 出发恰好到达另一个存在的文件时（例如 `README.md` 到达 fork 的 `docs/upstream-notes/README.md`），链接没有失效，第 7 步发现不了。第 3 步的报告在“relocated or deleted upstream notes”下列出修改已移动笔记的上游提交，检查它们新增的链接；处理方法同上。

### 目录重命名

上游重命名或删除一个含有 fork 文件的目录时，分两种情况：

- fork 文件直接位于该目录中（例如 `.github/workflows/` 下的两个 fork 工作流）：git 报告 `CONFLICT (file location)` 并给出建议的新位置，第 5 步停下。
- fork 自有的子目录位于该目录中（`surogate/_fork/`、`docs/upstream-notes/`、`docs/experimental/`）：git 不报告冲突，而是把子目录留在旧位置（在 git 2.43 上验证，`merge.directoryRenames` 设为 `conflict` 或 `true` 都一样）。因此同步脚本对 `[owned]` 中的每个路径找出它所在的上游目录（例如 `surogate/_fork/` 所在的 `surogate/`），该目录在上游消失时，报告中列为需要手动处理，合并后以退出码 2 停下。

处理方法相同：把 fork 文件 `git mv` 到上游的新位置，更新 ledger 的 `[owned]`、topic 中的路径、引用这些路径的 fork 文档和 `fork/tools/gen_maps.py` 的分类表，运行 `fork/dev map`，提交，再 `fork/dev sync --continue`。fork 改过的上游文件会随 git 的重命名检测移到新位置，但 ledger 中登记的路径要一起改，否则 `check_divergence.py` 会失败。

### 检查失败（退出码 4）

- `gen_maps.py` 报告 “unclassified directory”、“unclassified subpackage” 或 “unclassified markdown file”：在 `fork/tools/gen_maps.py` 的 `CSRC_ENGINES`、`PY_ROLES` 或 `DOC_RULES` 中补一条规则，再运行 `fork/dev map`。
- `gen_maps.py` 报告 “not found; upstream moved or deleted it” 或 “no COMMAND_MAPPING”：上游移动或改写了脚本按固定路径解析的文件（例如 `surogate/cli/main.py`、`csrc/CMakeLists.txt`）。把 `fork/tools/gen_maps.py` 中的路径或解析方式改成上游的新写法，再运行 `fork/dev map`。
- `check_doc_links.py` 报告 fork 文档中的问题：引用的上游路径已不存在。按上游的新内容更新 fork 文档。上游文档中新出现的失效链接已由刷新提交加入基线。
- `check_divergence.py --strict` 报告 “is not modified (M)”：上游已经包含了该改动，从 topic 中删去该文件。报告 “not owned” 或 “outside the ledger”：合并结果带入了未登记的差异（通常是解决冲突时留下的改动），登记它或撤销它。
- `check_divergence.py` 报告 “is not exactly the [[exact_diff]] lines”：该文件与上游的差异必须恰好是 ledger 中 `[[exact_diff]]` 列出的行（目前是 `csrc/CMakeLists.txt` 的两行挂接），按文件检查的 M 条目发现不了丢失的一行。按输出中的 missing/extra 恢复挂接行；有意修改挂接行时（例如上游改名 `surogate-common` 后修改参数），同时更新 `[[exact_diff]]` 的 `lines`。`fork/dev test openmp` 在 configure 时也会检查挂接点（报错以 “fork hook contract” 开头）：目标名取自挂接行，改名不需要修改它；上游自己链接 OpenMP 时按上文 T5 的做法修改它。见 [native/README.md 的挂接约定](../native/README.md#挂接约定)。
- `check_divergence.py` 报告 “[sync].last_synced ... is not an upstream commit”：`last_synced` 只能是上游提交。改成本次同步合并的上游提交（同步合并的第二父提交）。
- `make -n` 探测失败：上游改名或删除了 `fork/dev` 调用的 make 目标，更新 `fork/dev` 和 [build-and-release.md](build-and-release.md)。
- 测试失败：如果上游测试在上游提交本身也失败，就把它加入 `fork/tools/known_failures.txt` 并注明该 sha；由 fork 造成的失败必须先修复，同步才能继续。

修复后在同步分支上提交，再运行 `fork/dev sync --continue`。

## 测量依据

整理 fork 时用两种方法测量了冲突面：把 fork 与上游 90、30、14 天前的提交做三方合并预演（反向回放），以及从 `558ab695`（2026-09-11）起逐个同步上游的 295 次 first-parent 合入（正向演练，全部没有手动冲突，两个新的根目录笔记被自动归位）。结论：每周同步一次，预计不会遇到内容冲突；拖到 90 天才同步，预计要手动解决约 11 个冲突块。各 topic 的数字记在 ledger 的 `conflict_history` 中，表格见 [patches/README.md](../patches/README.md)。

### 正向演练方法

新增 `[[relocation]]` 或修改同步脚本之前，在一个共享克隆中重演一段上游历史：

```bash
git clone -q --shared . ../rehearse && cd ../rehearse
git remote add upstream /nonexistent && git remote set-url --push upstream DISABLED-see-AGENTS.md
git config rerere.enabled true && git config rerere.autoUpdate false
git fetch -q <原仓库路径> refs/remotes/upstream/main:refs/remotes/upstream/main
git checkout -B main <起点>
# 在起点上重做要验证的移动，复制 fork 自有文件，ledger 的 last_synced 设为起点、
# 删去起点上不成立的条目，然后提交
for L in $(git rev-list --first-parent --reverse <起点>..upstream/main); do
    python3 -I fork/tools/sync_upstream.py --local --fast --to "$L"; rc=$?
    [ "$rc" -eq 0 ] || [ "$rc" -eq 4 ] || break    # 2：需要手动解决
    python3 -I fork/tools/sync_upstream.py --finish --local
    python3 -I fork/tools/check_divergence.py --strict || break
done
```

复制到起点上的 fork 文档描述的是今天的代码，所以演练中第 8 步的 `fork/dev check` 可能以退出码 4 结束（例如引用了起点上还不存在的文件）；循环把它当作可以继续的结果，只在需要手动解决冲突时停下。
