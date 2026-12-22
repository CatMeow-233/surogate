# fork/card：一次 RTX 5090 会话的实验命令

`fork/dev card` 的代码与数据。所有者指南见 [docs/card.md](../docs/card.md)。

| 路径 | 内容 |
|---|---|
| [experiments.toml](experiments.toml) | 实验目录表：工具、输入、负载与每个实验（数据，后来的改动只加条目） |
| `src/surogate_card/catalog.py` | 加载与校验目录表，展开 `matrix`，占位符 |
| `src/surogate_card/execute.py` | 运行一步：命令或服务加客户端，`nvidia-smi` 采样，进程组与中断 |
| `src/surogate_card/readers.py` | 从日志中读出指标 |
| `src/surogate_card/stats.py` | 中位数、范围、A/A 噪声底、判定、规则 |
| `src/surogate_card/session.py` | 顺序（机器、正确性、速度与显存、合并运行）与分析 |
| `src/surogate_card/journal.py` | 可续跑的状态（每步之后原子写入） |
| `src/surogate_card/report.py` | `results.json`、页面与 `best.env` |
| `src/surogate_card/fake.py`、[fake/profile.toml](fake/profile.toml) | dry-run 用的假可执行文件与合成数字 |
| `tests/` | `fork/dev test card`：统计、目录表与假可执行文件下的端到端 dry-run（续跑、中断、失败、噪声、换卡）；`tests/data/gates.toml` 是 `best.env` 各道关卡的场景（失败的运行、同一开关在别处失败或变差、非默认对照组、冲突、基线不可复现、单独测过的组合） |

只用 Python 标准库（3.11 起），不导入 `surogate`。
