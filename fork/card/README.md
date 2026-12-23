# fork/card：一次 RTX 5090 会话的实验命令

`fork/dev card` 的代码与数据。所有者指南见 [docs/card.md](../docs/card.md)。

| 路径 | 内容 |
|---|---|
| [experiments.toml](experiments.toml) | 实验目录表：工具、输入、负载与每个实验（数据，后来的改动只加条目） |
| [profiles/](profiles) | 快速路径（`fork/dev card run --quick`）各行一起打开的开关，所有者也可以手动 `set -a; . <文件>; set +a`；每个变量上面一行写 topic、类别与作用 |
| [data/](data) | 目录表引用的数据文件（T43 受约束生成用的 JSON schema） |
| `src/surogate_card/catalog.py` | 加载与校验目录表，展开 `matrix`，占位符 |
| `src/surogate_card/execute.py` | 运行一步：命令或服务加客户端，`nvidia-smi` 与 `dmon` 采样，可选的 nsys 运行，进程组与中断 |
| `src/surogate_card/readers.py` | 从日志中读出指标 |
| `src/surogate_card/utilization.py` | 卡用得多满：采样的字段与探测、工作窗口、nsys 时间线与 GPU 指标、回答与下一步的规则 |
| `src/surogate_card/stats.py` | 中位数、范围、A/A 噪声底、判定、规则 |
| `src/surogate_card/session.py` | 顺序（机器、正确性、速度与显存、合并运行）与分析 |
| `src/surogate_card/profiles.py` | 读 `profiles/*.env`（ALL-* 行的 B 侧） |
| `src/surogate_card/bisection.py` | 快速路径中不通过或不更好的 ALL-* 行的二分 |
| `src/surogate_card/journal.py` | 可续跑的状态（每步之后原子写入） |
| `src/surogate_card/report.py` | `results.json` 与 `best.env`，调用页面 |
| `src/surogate_card/results_page/` | 结果页面：`view.py`（页面说什么，从 `results.json` 推出）、`charts.py`（图）、`sections.py`（各节）、`fmt.py`（转义与数字格式）、`page.css`、`page.js` |
| `src/surogate_card/fake.py`、[fake/profile.toml](fake/profile.toml) | dry-run 用的假可执行文件与合成数字 |
| `tests/` | `fork/dev test card`：`test_page.py` 用 `page_fixtures.py` 生成的合成结果检查页面的各种状态；`test_quick.py` 检查 profile 与 ledger、目录表的一致和快速路径的端到端 dry-run（含二分）；统计、目录表与假可执行文件下的端到端 dry-run（续跑、中断、失败、噪声、换卡）；`tests/data/gates.toml` 是 `best.env` 各道关卡的场景（失败的运行、同一开关在别处失败或变差、非默认对照组、冲突、基线不可复现、单独测过的组合） |

只用 Python 标准库（3.11 起），不导入 `surogate`。
