"""Unpacked versus ``packing: window`` training throughput of the experimental trainer.

    python fork/experimental/bench/window_packing.py [--model PATH|tiny-qwen3] [--device cuda] [--dtype bfloat16]
        [--mean 450] [--spread 0.6] [--documents 4000] [--seq 2048] [--batch 1] [--ga 8] [--steps 30]
        [--data PATH] [--out DIR] [--json PATH]

Without ``--data`` it writes a synthetic token file (log-normal document lengths with the given
mean and spread, clipped to [8, seq]) in ``--out`` (default: a new temporary
directory); ``--data`` uses an existing token JSONL instead (its documents
longer than ``--seq`` are cut on the right). It prints the length distribution
(quantiles and the share of tokens in documents up to 256, 512, 1024 tokens),
then runs the trainer twice with the same configuration except
``packing``, and prints per mode the median ``step_seconds`` and
``valid_tokens_per_second`` over the steps after the first two, the mean
``microbatches`` per step and the largest ``peak_cuda_bytes``. Both runs read
the same documents in the same order, so the supervised tokens per step are the
same; the script checks it. ``tiny-qwen3`` is a randomly initialised two-layer
Qwen3 for CPU runs; ``--model`` takes a local Hugging Face model directory.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from _experimental_checkout import use_checkout_portion  # noqa: E402

use_checkout_portion(Path(__file__).resolve().parents[1] / "src")

from surogate.experimental.train.config import TrainConfig  # noqa: E402
from surogate.experimental.train.engine import run_training  # noqa: E402

TINY_QWEN3 = {
    "model_type": "qwen3",
    "vocab_size": 512,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "max_position_embeddings": 4096,
    "attention_dropout": 0.0,
}


def write_documents(path: Path, args, vocabulary: int) -> list[int]:
    rng = random.Random(0)
    sigma = args.spread
    mu = math.log(args.mean) - sigma**2 / 2
    lengths = [min(args.seq, max(8, round(rng.lognormvariate(mu, sigma)))) for _ in range(args.documents)]
    with path.open("w", encoding="utf-8") as handle:
        for length in lengths:
            ids = [rng.randrange(1, vocabulary) for _ in range(length)]
            handle.write(json.dumps({"input_ids": ids}) + "\n")
    return lengths


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="tiny-qwen3")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--mean", type=float, default=450)
    parser.add_argument("--spread", type=float, default=0.6)
    parser.add_argument("--documents", type=int, default=4000)
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--ga", type=int, default=8)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--data", default=None, help="an existing token JSONL (default: synthetic documents)")
    parser.add_argument("--out", default=None)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="window-packing-"))
    out.mkdir(parents=True, exist_ok=True)
    tiny = args.model == "tiny-qwen3"
    vocabulary = TINY_QWEN3["vocab_size"] if tiny else 32000
    if args.data:
        data = Path(args.data).resolve()
        with data.open(encoding="utf-8") as handle:
            lengths = [min(args.seq, len(json.loads(line)["input_ids"])) for line in handle if line.strip()]
    else:
        data = out / "documents.jsonl"
        lengths = write_documents(data, args, vocabulary)
    ordered = sorted(lengths)
    histogram = {
        "documents": len(lengths),
        "quantiles": {
            q: ordered[min(len(ordered) - 1, int(q * len(ordered)))] for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
        },
        "token_share_up_to": {
            limit: sum(n for n in lengths if n <= limit) / sum(lengths) for limit in (256, 512, 1024)
        },
    }
    print(json.dumps({"lengths": histogram}), flush=True)
    base = TrainConfig(
        model=None if tiny else args.model,
        model_config=dict(TINY_QWEN3) if tiny else None,
        device=args.device,
        dtype=args.dtype,
        train_jsonl=str(data),
        output_dir=str(out / "none"),
        max_sequence_length=args.seq,
        batch_size=args.batch,
        gradient_accumulation_steps=args.ga,
        max_steps=args.steps,
        save_every=0,
        shuffle=False,
        truncation="right",
        gradient_checkpointing=args.gradient_checkpointing,
    )
    report = {
        "model": args.model,
        "device": args.device,
        "dtype": args.dtype,
        "lengths": histogram,
        "document_tokens_mean": statistics.mean(lengths),
        "modes": {},
    }
    tokens = {}
    for mode in ("none", "window"):
        result = run_training(replace(base, packing=mode, output_dir=str(out / mode)))
        rows = [json.loads(line) for line in Path(result["metrics_path"]).read_text().splitlines()]
        tokens[mode] = [row["valid_tokens"] for row in rows]
        measured = rows[2:] if len(rows) > 2 else rows
        report["modes"][mode] = {
            "step_seconds_median": statistics.median(row["step_seconds"] for row in measured),
            "valid_tokens_per_second_median": statistics.median(row["valid_tokens_per_second"] for row in measured),
            "microbatches_mean": statistics.mean(row["microbatches"] for row in rows),
            "peak_cuda_bytes_max": max(row["peak_cuda_bytes"] for row in rows),
            "loss_last": rows[-1]["loss"],
        }
        print(json.dumps({"mode": mode, **report["modes"][mode]}), flush=True)
    if tokens["none"] != tokens["window"]:
        print("supervised tokens per step differ between the modes", file=sys.stderr)
        return 1
    report["tokens_per_second_ratio"] = (
        report["modes"]["window"]["valid_tokens_per_second_median"]
        / report["modes"]["none"]["valid_tokens_per_second_median"]
    )
    print(json.dumps({"window_over_none_tokens_per_second": report["tokens_per_second_ratio"], "out": str(out)}))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
