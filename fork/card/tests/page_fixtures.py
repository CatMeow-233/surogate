"""Synthetic results.json documents for the results page: every state the page has to show.

The numbers are invented (every document says synthetic=True unless a test asks otherwise); the metric
dicts come from stats.verdict, so medians, ranges, floors and verdicts agree as in a real session.
scenario(name) returns one of: rich (about 60 experiments of all kinds), large (80 rows in the effect
chart), interrupted, nothing (a first run where nothing beat the noise, three rows), empty.
"""

from __future__ import annotations

import copy
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # run as a script it imports the package from the checkout
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surogate_card import report as R  # noqa: E402
from surogate_card import stats as S  # noqa: E402

UNITS = {
    "tok_s": ("speed", "higher", "tok/s", "训练吞吐（第 6 步起）"),
    "step_ms": ("speed", "lower", "ms", "步时间中位数"),
    "peak_mib": ("memory", "lower", "MiB", "显存峰值（nvidia-smi）"),
    "saved_mib": ("memory", "lower", "MiB", "saved-trace 持久缓冲"),
    "cycle_s": ("speed", "lower", "s", "周期中位数（第 3 步起）"),
    "decode_tok_s": ("speed", "higher", "tok/s", "生成 tok/s（窗口内）"),
    "ttft_p50_ms": ("speed", "lower", "ms", "TTFT p50"),
    "ms_per_token": ("speed", "lower", "ms", "每 token 毫秒（1 lane）"),
    "kv_tokens": ("capacity", "higher", "token", "KV 容量"),
    "runtime_mib": ("memory", "lower", "MiB", "runtime 预留"),
    "started": ("capacity", "higher", "", "能否启动（1/0）"),
    "acceptance": ("quality", "higher", "", "草稿接受率（accepted/drafted）"),
    "sm_mhz": ("info", "none", "MHz", "SM 时钟中位数"),
}
DOMAIN = {"sft": "train", "grpo": "train", "exp-train": "train", "nvbandwidth": "machine"}


class Gen:
    def __init__(self, seed: int = 7):
        self.rnd = random.Random(seed)

    def values(self, med: float | None, spread: float, n: int = 3) -> list[float]:
        if med is None:
            return []
        if spread == 0:
            return [med] * n
        return sorted(med * (1 + self.rnd.uniform(-spread, spread)) for _ in range(n))

    def metric(self, name, a, b, spread=0.004, floor=0.01, n=3, nb=None):
        kind, better, unit, label = UNITS[name]
        av = self.values(a, spread, n)
        bv = self.values(b, spread, nb or n)
        if kind == "capacity" or name == "runtime_mib":
            # a count without spread: the exact permutation test needs six runs a side (stats.separation_p)
            n = nb = 6
            floor, av, bv = 0.0, ([a] * n if a is not None else []), ([b] * nb if b is not None else [])
        v = S.verdict(av, bv, better, floor, min_n=3, exact=floor == 0.0)  # deterministic counts
        v.update(kind=kind, better=better, unit=unit, floor_source="A/A", label=label)
        return v

    def ab(
        self,
        eid,
        title,
        workload,
        model,
        primary,
        metrics,
        *,
        cls="identical",
        env=None,
        args=None,
        bmodel=None,
        runs=6,
        failed=0,
        contended=0,
        errors=None,
        outcome=None,
        status="pass",
        why="",
        a_env=None,
        reads="",
    ):
        pm = metrics.get(primary) or {}
        out = outcome or ("confirmed" if pm.get("verdict") == "better" else "undecided")
        return {
            "id": eid,
            "topic": eid.split("-")[0],
            "title": title,
            "source": "fork/docs/performance.md",
            "mode": "ab",
            "class": cls,
            "workload": workload,
            "domain": DOMAIN.get(workload, "serve"),
            "model": bmodel or model,
            "a": {"env": a_env or {}, "args": [], "set": {}, "model": None},
            "b": {"env": env or {}, "args": args or [], "set": {}, "model": bmodel},
            "primary": primary,
            "pass": f"{title}：主指标超出噪声地更好，结果不变。",
            "refute_text": "",
            "reads_text": reads,
            "combines": "",
            "correctness": {
                "gate": True,
                "status": status,
                "identical": cls == "identical" or None,
                "why": why,
                "detail": "IDENTICAL",
            },
            "speed": {
                "metrics": metrics,
                "runs": runs,
                "failed_runs": failed,
                "contended_runs": contended,
                "rules": [
                    {"kind": "expect", "metric": primary, "verdict": "better", "holds": pm.get("verdict") == "better"}
                ],
                "outcome": out,
                "noise": {},
                "group": "g-" + eid,
                "errors": errors or [],
            },
            "checks": {},
            **({"manual_reads": reads} if reads else {}),
        }

    def skipped(self, eid, title, workload, status, why, domain=None, mode="ab"):
        return {
            "id": eid,
            "topic": eid.split("-")[0],
            "title": title,
            "source": "fork/docs/performance.md",
            "mode": mode,
            "class": "identical",
            "workload": workload,
            "domain": domain or DOMAIN.get(workload, "serve"),
            "model": None,
            "a": {"env": {}, "args": [], "set": {}, "model": None},
            "b": {"env": {}, "args": [], "set": {}, "model": None},
            "primary": None,
            "pass": "",
            "refute_text": "",
            "reads_text": "",
            "combines": "",
            "correctness": {"gate": False, "status": status, "why": why},
            "speed": None,
            "checks": {},
        }


def set_primary(x: dict, name: str, outcome: str | None = None) -> dict:
    """Moves the primary metric (and its rule) of a built experiment to another metric."""
    m = x["speed"]["metrics"][name]
    x["primary"] = name
    x["speed"]["rules"] = [
        {"kind": "expect", "metric": name, "verdict": "better", "holds": m.get("verdict") == "better"}
    ]
    x["speed"]["outcome"] = outcome or ("confirmed" if m.get("verdict") == "better" else "undecided")
    return x


def sft(g, eid, title, model, gain, *, spread=0.004, mem=0.0, env=None, **kw):
    base = {"qwen3-0_6b": 12000.0, "qwen3-1_7b": 6100.0, "qwen3-4b": 2900.0, "qwen3-8b": 1480.0}[model]
    step = 1360.0 * 12000.0 / base
    peak = {"qwen3-0_6b": 20600.0, "qwen3-1_7b": 23100.0, "qwen3-4b": 26800.0, "qwen3-8b": 30100.0}[model]
    ms = {
        "tok_s": g.metric("tok_s", base, base * (1 + gain), spread),
        "step_ms": g.metric("step_ms", step, step / (1 + gain), spread),
        "peak_mib": g.metric("peak_mib", peak, peak * (1 + mem), 0.001, floor=0.003),
        "sm_mhz": g.metric("sm_mhz", 2400.0, 2400.0, 0.002),
    }
    return g.ab(eid, title, "sft", model, "tok_s", ms, env=env or {"SUROGATE_FORK_" + eid.split("-")[0]: "1"}, **kw)


def serve(g, eid, title, model, gain, *, users=8, kv=None, spread=0.003, env=None, args=None, **kw):
    base = {"s27b-nvfp4": 62.0, "q8b-w8": 150.0, "q35-9b-q5km": 148.0, "q35-9b-nvfp4": 171.0, "q38-27b-udq4km": 83.0}[
        model
    ]
    base *= {1: 1.0, 2: 1.85, 8: 6.1, 16: 9.8}.get(users, 6.1)
    ms = {
        "decode_tok_s": g.metric("decode_tok_s", base, base * (1 + gain), spread),
        "ttft_p50_ms": g.metric("ttft_p50_ms", 80.0, 80.0 * (1 - gain * 0.3), 0.004),
        "peak_mib": g.metric("peak_mib", 30100.0, 30100.0, 0.001, floor=0.003),
    }
    if kv:
        ms["kv_tokens"] = g.metric("kv_tokens", kv[0], kv[1])
        ms["runtime_mib"] = g.metric("runtime_mib", 4003.8, 4003.8 - (kv[1] - kv[0]) / 64.0)
    return g.ab(eid, title, "serve-board", model, "decode_tok_s", ms, env=env, args=args, **kw)


def rich(synthetic: bool = True) -> dict:
    g = Gen()
    X = []
    # -- training ---------------------------------------------------------------------------------
    X.append(
        sft(
            g,
            "T31-0.6b-bf16",
            "回放只运行反向会读的 op（Qwen3-0.6B）",
            "qwen3-0_6b",
            0.056,
            env={"SUROGATE_FORK_REPLAY_DCE": "1"},
        )
    )
    X.append(
        sft(
            g,
            "T31-0.6b-fp8",
            "回放只运行反向会读的 op（FP8 配方）",
            "qwen3-0_6b",
            0.034,
            env={"SUROGATE_FORK_REPLAY_DCE": "1"},
        )
    )
    X.append(
        sft(
            g,
            "T31-0.6b-fp4",
            "回放只运行反向会读的 op（FP4 配方）",
            "qwen3-0_6b",
            0.004,
            env={"SUROGATE_FORK_REPLAY_DCE": "1"},
        )
    )
    X.append(
        sft(
            g,
            "T31-0.6b-qfp8",
            "回放只运行反向会读的 op（QLoRA FP8）",
            "qwen3-0_6b",
            0.012,
            spread=0.02,
            env={"SUROGATE_FORK_REPLAY_DCE": "1"},
        )
    )
    X.append(
        sft(
            g,
            "T31-8b-bf16",
            "回放只运行反向会读的 op（Qwen3-8B）",
            "qwen3-8b",
            0.029,
            env={"SUROGATE_FORK_REPLAY_DCE": "1"},
        )
    )
    X.append(sft(g, "T34", "LoRA 前向融合 A·B 的小矩阵乘", "qwen3-0_6b", 0.021, env={"SUROGATE_FORK_LORA_FUSE": "1"}))
    X.append(
        sft(
            g,
            "T35",
            "RMSNorm 与残差相加的融合核",
            "qwen3-0_6b",
            0.014,
            spread=0.012,
            env={"SUROGATE_FORK_NORM_FUSE": "1"},
        )
    )
    X.append(
        sft(
            g,
            "T30",
            "优化器状态放到固定的主机内存",
            "qwen3-8b",
            -0.031,
            mem=-0.21,
            env={"SUROGATE_FORK_OPT_PINNED": "1"},
        )
    )
    for r, mem in (("qfp8", -0.06), ("qbnb", -0.04)):
        x = sft(
            g,
            f"T36-{r}",
            f"QLoRA 的 saved-trace 只保留反向需要的缓冲（{r}）",
            "qwen3-4b",
            0.002,
            mem=mem,
            env={"SUROGATE_FORK_SAVED_TRIM": "1"},
        )
        x["speed"]["metrics"]["saved_mib"] = g.metric("saved_mib", 2210.0, 2210.0 * (1 + mem * 6), 0.0, floor=0.0)
        X.append(set_primary(x, "saved_mib"))
    X.append(
        g.skipped(
            "T37-qfp8",
            "反向中提前释放量化权重的反量化缓冲（qfp8）",
            "sft",
            "fail",
            "loss 从第 3 步起不同：最大相对差 2.1e-3（要求逐位相同）",
        )
    )
    X.append(
        sft(
            g,
            "T37-qbnb",
            "反向中提前释放量化权重的反量化缓冲（qbnb）",
            "qwen3-4b",
            -0.006,
            mem=-0.03,
            env={"SUROGATE_FORK_DEQ_FREE": "1"},
        )
    )
    X.append(
        sft(
            g,
            "T50-padded",
            "按长度分桶的填充批（padded）",
            "qwen3-1_7b",
            0.082,
            cls="tolerance",
            env={"SUROGATE_FORK_BUCKET": "padded"},
        )
    )
    X.append(
        sft(
            g,
            "T50-packed",
            "按长度分桶的打包批（packed）",
            "qwen3-1_7b",
            -0.045,
            cls="tolerance",
            env={"SUROGATE_FORK_BUCKET": "packed"},
        )
    )
    grpo = {
        "cycle_s": g.metric("cycle_s", 41.2, 38.3, 0.006),
        "peak_mib": g.metric("peak_mib", 29800.0, 29900.0, 0.001, floor=0.003),
    }
    X.append(
        g.ab(
            "T20",
            "GRPO：rollout 与训练重叠一个周期",
            "grpo",
            "qwen3-0_6b",
            "cycle_s",
            grpo,
            env={"SUROGATE_FORK_GRPO_OVERLAP": "1"},
            cls="different",
        )
    )
    grpo2 = {"cycle_s": g.metric("cycle_s", 41.2, 40.1, 0.006, nb=1)}
    X.append(
        g.ab(
            "T20-smoke",
            "GRPO 重叠：0.6B 冒烟（20 步）",
            "grpo",
            "qwen3-0_6b",
            "cycle_s",
            grpo2,
            env={"SUROGATE_FORK_GRPO_OVERLAP": "1"},
            runs=4,
            failed=1,
            errors=["B 第 2 次：退出码 137（显存不足，被系统终止）"],
        )
    )
    exp = {
        "tok_s": g.metric("tok_s", 8300.0, 9300.0, 0.01),
        "peak_mib": g.metric("peak_mib", 27000.0, 26100.0, 0.001, floor=0.003),
    }
    exp["tok_s"]["label"] = "valid tokens/s 中位数（第 3 步起）"
    X.append(
        g.ab(
            "R1",
            "融合的随机舍入更新（实验训练器）",
            "exp-train",
            "qwen3-0_6b",
            "tok_s",
            exp,
            cls="tolerance",
            env={"FORK_SR_FUSED": "1"},
        )
    )
    # -- serving ----------------------------------------------------------------------------------
    X.append(
        serve(
            g,
            "T66-q8b-w8",
            "派生平面的投影不算只做 gather 的 W8 token embedding",
            "q8b-w8",
            0.0003,
            kv=(100000, 106700),
            env={"SUROGATE_FORK_SERVE_SKIP_EMBED_PROJECTION": "1"},
        )
    )
    set_primary(X[-1], "kv_tokens")
    X.append(
        serve(
            g,
            "T66-s27b",
            "派生平面的投影不算只做 gather 的 W8 token embedding（27B）",
            "s27b-nvfp4",
            -0.002,
            kv=(104384, 104384),
            env={"SUROGATE_FORK_SERVE_SKIP_EMBED_PROJECTION": "1"},
        )
    )
    set_primary(X[-1], "kv_tokens")
    X.append(
        serve(
            g,
            "T58-d2-m1",
            "GGUF K-quant 多列解码：27B UD-Q4_K_M、1 用户、MTP",
            "q38-27b-udq4km",
            0.0006,
            users=1,
            env={"SUROGATE_SERVE_GGML_DECODE_COLUMNS": "1"},
        )
    )
    for eid, title, model, gain, cont in (
        ("T62", "GGUF 解码融合 RMSNorm 与量化", "q35-9b-q5km", 0.043, 0),
        ("T63", "GGUF 解码融合 SwiGLU 与下投影", "q35-9b-q5km", 0.021, 2),
    ):
        ms = {
            "ms_per_token": g.metric("ms_per_token", 6.76, 6.76 / (1 + gain), 0.003),
            "peak_mib": g.metric("peak_mib", 9100.0, 9100.0, 0.001, floor=0.003),
        }
        X.append(
            g.ab(
                eid,
                title,
                "serve-fusion",
                model,
                "ms_per_token",
                ms,
                env={f"SUROGATE_FORK_{eid}_FUSE": "1"},
                contended=cont,
            )
        )
    X.append(
        g.skipped(
            "T63-27b",
            "GGUF 解码融合 SwiGLU 与下投影（27B）",
            "serve-fusion",
            "fail",
            "fusion_client compare：第 41 个 token 不同（要求逐字相同）",
        )
    )
    X[-1]["b"]["env"] = {"SUROGATE_FORK_T63_FUSE": "1"}
    eng = {"decode_tok_s": g.metric("decode_tok_s", 171.0, 176.2, 0.002)}
    eng["decode_tok_s"]["label"] = "decode speed"
    X.append(
        g.ab(
            "T46",
            "NVFP4 通用 GEMV 融合加法（引擎命令行）",
            "engine-cli",
            "q35-9b-nvfp4",
            "decode_tok_s",
            eng,
            env={"SUROGATE_FORK_GEMV_ADD": "1"},
        )
    )
    X.append(
        g.skipped("T44", "共享前缀的 KV 页面去重", "serve-board", "fail", "serve_greedy_diff：第 17 个请求的输出不同")
    )
    # P0-1: three lane counts
    st = {
        "started": g.metric("started", 0.0, 1.0),
        "kv_tokens": g.metric("kv_tokens", None, 250000),
        "runtime_mib": g.metric("runtime_mib", None, 3100.0),
        "peak_mib": g.metric("peak_mib", 600.0, 30106.0, 0.0, floor=0.003),
    }
    X.append(
        g.ab(
            "P0-1-l128",
            "对话 checkpoint 降到 1 个（128 lane）",
            "serve-startup",
            "s27b-nvfp4",
            "kv_tokens",
            st,
            env={"SUROGATE_SERVE_CONVERSATION_CHECKPOINTS": "1"},
            outcome="confirmed",
        )
    )
    for lanes, a, b in ((64, 152000, 307000), (48, 198000, 316000)):
        ms = {
            "started": g.metric("started", 1.0, 1.0),
            "kv_tokens": g.metric("kv_tokens", a, b),
            "runtime_mib": g.metric("runtime_mib", 9728.0, 9728.0 - (lanes - 1) * 76),
            "peak_mib": g.metric("peak_mib", 31200.0, 31210.0, 0.0005, floor=0.003),
        }
        X.append(
            g.ab(
                f"P0-1-l{lanes}",
                f"对话 checkpoint 降到 1 个（{lanes} lane）",
                "serve-startup",
                "s27b-nvfp4",
                "kv_tokens",
                ms,
                env={"SUROGATE_SERVE_CONVERSATION_CHECKPOINTS": "1"},
            )
        )
    for m, kv in (("s27b-nvfp4", (104384, 142900)), ("q8b-w8", (68000, 105100))):
        X.append(
            serve(
                g,
                f"P0-2-{m}",
                "--offload-embeddings 把 token embedding 放进映射的主机内存",
                m,
                -0.004,
                users=8,
                kv=kv,
                args=["--offload-embeddings"],
            )
        )
        set_primary(X[-1], "kv_tokens")
    X.append(
        serve(
            g,
            "P0-4",
            "单引擎 --elastic-kv-overcommit（配合 P0-1）",
            "s27b-nvfp4",
            0.006,
            users=16,
            spread=0.01,
            args=["--elastic-kv-overcommit"],
            a_env={"SUROGATE_SERVE_CONVERSATION_CHECKPOINTS": "1"},
            env={"SUROGATE_SERVE_CONVERSATION_CHECKPOINTS": "1"},
        )
    )
    for u, gain in ((1, 0.31), (16, -0.07)):
        X.append(
            serve(
                g,
                f"P0-5-u{u}",
                "Qwen3-8B 的 artifact：FP8 导出代替默认 W8",
                "q8b-w8",
                gain,
                users=u,
                cls="different",
                bmodel="q8b-fp8",
                kv=(68000, 145000),
            )
        )
    # P0-3: the draft sweep
    for m in ("s27b-nvfp4", "q35-9b-q5km"):
        for sl in ("1", "all"):
            for u in (1, 8):
                for d in (1, 2, 3):
                    if u == 1:
                        gain = {1: 0.24, 2: 0.37, 3: 0.41}[d] * (0.8 if m == "q35-9b-q5km" else 1)
                    elif sl == "all":
                        gain = {1: 0.05, 2: -0.03, 3: -0.09}[d]
                    else:
                        gain = {1: 0.004, 2: 0.002, 3: -0.003}[d]
                    x = serve(
                        g,
                        f"P0-3-{m}-d{d}-L{sl}-u{u}",
                        "稠密模型的 MTP lane 扫描",
                        m,
                        gain,
                        users=u,
                        cls="tolerance",
                        args=["--spec", "mtp", "--draft-tokens", str(d), "--spec-max-lanes", sl],
                    )
                    acc = {1: 0.78, 2: 0.66, 3: 0.55}[d] * (0.95 if m == "q35-9b-q5km" else 1)
                    x["speed"]["metrics"]["acceptance"] = g.metric("acceptance", None, acc, 0.0)
                    X.append(x)
    # -- not run, records -----------------------------------------------------------------------
    X.append(g.skipped("Z4", "nsys 中 GEMM 启动计数", "sft", "manual", "", mode="manual"))
    X[-1]["manual_reason"] = "需要 nsys 图形界面"
    X.append(g.skipped("T19", "CUDA graph 的捕获边界", "sft", "manual", "", mode="manual"))
    X.append(
        g.skipped(
            "T68-agentic",
            "对话 checkpoint 按使用计费（agentic）",
            "serve-agentic",
            "missing_input",
            "缺少 input agentic-corpus、tokenizer-27b",
        )
    )
    X.append(g.skipped("T25", "GRPO 的权重发布走 IPC 句柄", "grpo", "missing_input", "缺少 input grpo-06b-train"))
    X.append(
        g.skipped("T15", "CPU 训练：Qwen3-8B 20 步", "sft", "missing_build", "缺少构建 csrc/build（make wheel-dev）")
    )
    X.append(
        g.skipped("T16", "attention bench（cold L2）", "attention-bench", "missing_tool", "缺少工具 attention_bench")
    )
    rec = g.skipped("NB-1", "nvbandwidth 主机-设备带宽", "nvbandwidth", "pass", "", domain="machine", mode="record")
    rec["correctness"] = {"gate": True, "status": "pass", "why": ""}
    rec["speed"] = {
        "record": True,
        "runs": 1,
        "failed_runs": 0,
        "values": [{"h2d_gbs": 55.1, "d2h_gbs": 54.8}],
        "errors": [],
    }
    X.append(rec)
    return finish(X, synthetic, combined_rich(X))


def combined_rich(X: list[dict]) -> dict:
    ids = {x["id"]: x for x in X}

    def win(eid):
        x = ids[eid]
        return {
            "id": eid,
            "env": x["b"]["env"],
            "gain": x["speed"]["metrics"][x["primary"]]["gain"],
            "group": "g-" + eid,
            "unmeasured": [],
        }

    def row(eid, role="winner", scale=1.0, confirmed=True):
        x = ids[eid]
        m = copy.deepcopy(x["speed"]["metrics"][x["primary"]])
        if scale != 1.0:
            g = Gen(11)
            kind_better = m["better"]
            a = m["a"]["median"]
            b = a * (1 + m["gain"] * scale) if kind_better == "higher" else a / (1 + m["gain"] * scale)
            m = g.metric(x["primary"], a, b, 0.004)
            m["label"] = x["speed"]["metrics"][x["primary"]]["label"]
        return {
            "group": "g-" + eid,
            "experiment": eid,
            "role": role,
            "correct": x["correctness"],
            "primary": x["primary"],
            "metric": m,
            "worse": [],
            "confirmed": confirmed and (role == "sibling" or m["verdict"] == "better"),
            "metrics": {x["primary"]: m},
        }

    wins = [win(e) for e in ("T31-0.6b-bf16", "T34", "T62", "T46")]
    r0 = [row("T31-0.6b-bf16", scale=1.1), row("T34", scale=0.3), row("T62"), row("T46"), row("T31-8b-bf16", "sibling")]
    r1 = [
        row("T31-0.6b-bf16", scale=1.05),
        row("T62", scale=0.95),
        row("T46", scale=1.02),
        row("T31-8b-bf16", "sibling"),
    ]
    env0 = {k: v for w in wins for k, v in w["env"].items()}
    env1 = {k: v for w in wins if w["id"] != "T34" for k, v in w["env"].items()}
    m0 = [w["id"] for w in wins]
    m1 = [w for w in m0 if w != "T34"]
    blocked = [
        {
            **win("T63"),
            "against": [
                {
                    "id": "T63-27b",
                    "env": {"SUROGATE_FORK_T63_FUSE": "1"},
                    "why": "正确性不通过：fusion_client compare 第 41 个 token 不同",
                }
            ],
        }
    ]
    return {
        "winners": wins,
        "blocked": blocked,
        "default_kept": [],
        "rounds": [
            {"round": 0, "env": env0, "members": m0, "groups": r0, "against": [], "complete": True, "confirmed": False},
            {"round": 1, "env": env1, "members": m1, "groups": r1, "against": [], "complete": True, "confirmed": True},
        ],
        "final": {"env": env1, "members": m1},
    }


def machine() -> dict:
    return {
        "missing_tools": ["nvbandwidth"],
        "scrubbed_env": ["SUROGATE_SERVE_MEM_TRACE"],
        "gpu": {
            "index": "0",
            "name": "Fake RTX 5090 (synthetic)",
            "uuid": "GPU-00000000-fake-0000-0000-000000000000",
            "pci.bus_id": "00000000:01:00.0",
            "driver_version": "000.00",
            "power.limit [W]": "400.00",
            "power.default_limit [W]": "575.00",
            "power.max_limit [W]": "600.00",
            "clocks.current.sm [MHz]": "2400",
            "clocks.max.sm [MHz]": "3090",
            "clocks.current.memory [MHz]": "14001",
            "clocks.max.memory [MHz]": "14001",
            "pcie.link.gen.current": "5",
            "pcie.link.gen.max": "5",
            "pcie.link.width.current": "16",
            "pcie.link.width.max": "16",
            "memory.total [MiB]": "32607",
            "persistence_mode": "Enabled",
            "clocks_throttle_reasons.active": "0x0000000000000000",
        },
        "other_processes": [],
        "nvcc": None,
        "device_query": None,
        "git_head": "0" * 40,
        "git_dirty_files": 0,
        "host": {"cpus": 16, "cpu": "Synthetic CPU", "mem_gib": 62.7},
        "recorded": "2026-12-22T22:00:00+00:00",
    }


def finish(X: list[dict], synthetic: bool, comb: dict, state: str = "done") -> dict:
    nm = []
    for x in X:
        c = x["correctness"]
        if x["mode"] == "manual":
            nm.append({"id": x["id"], "reason": "需手动：" + x.get("manual_reason", "只能人工检查")})
        elif not c["gate"]:
            nm.append({"id": x["id"], "reason": f"{R.STATUS_ZH.get(c['status'], c['status'])}：{c.get('why', '')}"})
        elif x["mode"] == "ab" and x["speed"] and x["speed"]["runs"] - x["speed"]["failed_runs"] < 6:
            nm.append(
                {
                    "id": x["id"],
                    "reason": f"速度与显存只测了 {x['speed']['runs']} 次（需要 6 次）；"
                    + ("运行失败" if state == "done" else "时间预算用完或被中断"),
                }
            )
    res = {
        "schema": 1,
        "generated": "2026-12-23T06:12:40+00:00",
        "synthetic": synthetic,
        "state": state,
        "catalog": "fork/card/experiments.toml",
        "machine": machine(),
        "previous_cards": [],
        "sessions": [
            {
                "started": "2026-12-22T22:00:00+00:00",
                "dry_run": synthetic,
                "budget_s": 50400,
                "ids": [x["id"] for x in X],
                "repeats": 3,
            }
        ],
        "repeats": 3,
        "budget_s": 50400,
        "skipped_steps": {},
        "experiments": X,
        "combined": comb,
        "not_measured": nm,
    }
    res["best_env"] = R.best_env(res)
    return res


def large() -> dict:
    res = rich()
    g = Gen(3)
    extra = []
    for m in ("qwen3-0_6b", "qwen3-4b", "qwen3-8b"):
        for r in ("bf16", "fp8", "fp4", "qfp8"):
            for k in ("a", "b"):
                gain = g.rnd.choice([0.0, 0.002, -0.004, 0.018, -0.022, 0.006])
                extra.append(
                    sft(
                        g,
                        f"Z1-{m}-{r}-{k}",
                        f"配方矩阵 {m} {r} 变体 {k}",
                        m,
                        gain,
                        spread=0.006,
                        env={"SUROGATE_FORK_Z1": k},
                    )
                )
    X = res["experiments"] + extra
    return finish(X, True, res["combined"])


def interrupted() -> dict:
    res = rich()
    X = []
    for x in res["experiments"]:
        x = copy.deepcopy(x)
        if x["id"].startswith("P0-3") and "u8" in x["id"]:
            x["correctness"] = {"gate": True, "status": "pending", "why": ""}
            x["speed"] = None
        elif x["id"] in ("T46", "T62"):
            for name, m in list(x["speed"]["metrics"].items()):
                a, b = m["a"]["values"][:2] if m["a"] else [], m["b"]["values"][:1] if m["b"] else []
                v = S.verdict(a, b, m["better"], m["floor"], min_n=3)
                v.update({k: m[k] for k in ("kind", "better", "unit", "floor_source", "label")})
                x["speed"]["metrics"][name] = v
            x["speed"]["runs"] = 3
        X.append(x)
    comb = {
        "winners": [w for w in res["combined"]["winners"] if w["id"] not in ("T46", "T62")],
        "blocked": res["combined"]["blocked"],
        "default_kept": [],
        "rounds": [],
        "final": None,
    }
    return finish(X, True, comb, state="interrupted")


def nothing(synthetic: bool = False) -> dict:
    g = Gen(5)
    X = [
        sft(
            g,
            "T31-0.6b-bf16",
            "回放只运行反向会读的 op（Qwen3-0.6B）",
            "qwen3-0_6b",
            0.004,
            env={"SUROGATE_FORK_REPLAY_DCE": "1"},
        ),
        serve(
            g,
            "T58-d2-m1",
            "GGUF K-quant 多列解码：27B UD-Q4_K_M、1 用户、MTP",
            "q38-27b-udq4km",
            -0.002,
            users=1,
            env={"SUROGATE_SERVE_GGML_DECODE_COLUMNS": "1"},
        ),
        sft(g, "T35", "RMSNorm 与残差相加的融合核", "qwen3-0_6b", -0.032, env={"SUROGATE_FORK_NORM_FUSE": "1"}),
    ]
    return finish(X, synthetic, {"winners": [], "blocked": [], "default_kept": [], "rounds": [], "final": None})


def empty() -> dict:
    res = finish([], True, {"winners": [], "blocked": [], "default_kept": [], "rounds": [], "final": None})
    res["machine"] = {"gpu_error": "nvidia-smi: command not found", "gpu": {}, "missing_tools": ["nvidia-smi"]}
    res["best_env"] = R.best_env(res)
    return res


SCENARIOS = {"rich": rich, "large": large, "interrupted": interrupted, "nothing": nothing, "empty": empty}


def scenario(name: str) -> dict:
    return SCENARIOS[name]()


if __name__ == "__main__":  # writes every scenario as results.json + index.html under the given directory
    import json

    from surogate_card.results_page import render

    out = Path(sys.argv[1])
    for name in SCENARIOS:
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        res = scenario(name)
        (d / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        (d / "index.html").write_text(render(res), encoding="utf-8")
        print(d / "index.html", len(res["experiments"]))
