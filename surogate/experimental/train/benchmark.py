"""Measure a single training configuration without exporting model weights."""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from .config import TrainConfig, load_config


def benchmark(
    config: TrainConfig,
    *,
    warmup: int,
    steps: int,
    batch_size: int | None = None,
    dense: bool = False,
    synthetic: bool = False,
) -> dict:
    """Measure real optimizer steps; hold nominal sequences per update fixed."""
    if steps < 1 or warmup < 0:
        raise ValueError("steps must be positive and warmup must be nonnegative")
    effective = config.batch_size * config.gradient_accumulation_steps
    batch_size = config.batch_size if batch_size is None else batch_size
    if batch_size < 1 or effective % batch_size:
        raise ValueError(f"batch size must be a positive divisor of {effective} sequences per update")

    from .engine import run_training

    with TemporaryDirectory(prefix="surogate-benchmark-") as directory:
        data = config.train_jsonl
        if synthetic:
            # One complete nominal batch per epoch, independent of microbatch size.
            data = str(Path(directory) / "synthetic.jsonl")
            length = config.max_sequence_length
            targets = max(1, length // 4)
            mask = [0] * (length - targets) + [1] * targets
            rng = random.Random(config.seed)
            with open(data, "w", encoding="utf-8") as handle:
                for _ in range(effective):
                    ids = [rng.randrange(32) for _ in range(length)]
                    handle.write(json.dumps({"input_ids": ids, "loss_mask": mask}) + "\n")
        trial = replace(
            config,
            output_dir=directory,
            train_jsonl=data,
            max_steps=warmup + steps,
            batch_size=batch_size,
            gradient_accumulation_steps=effective // batch_size,
            selective_logits=config.selective_logits and not dense,
        )
        result = run_training(trial, benchmark_only=True)
        manifest = json.loads(Path(result["manifest"]).read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in Path(result["metrics_path"]).read_text(encoding="utf-8").splitlines()]

    measured = rows[warmup:]
    seconds = sum(row["step_seconds"] for row in measured)
    tokens = sum(row["valid_tokens"] for row in measured)
    return {
        "model": trial.model or trial.model_config["model_type"],
        "synthetic": synthetic,
        "max_sequence_length": trial.max_sequence_length,
        "data_fingerprint": manifest["data_fingerprint"],
        "device": manifest["cuda_device"] or "cpu",
        "torch_version": manifest["torch_version"],
        "dtype": trial.dtype,
        "batch_size": trial.batch_size,
        "gradient_accumulation_steps": trial.gradient_accumulation_steps,
        "selective_logits": trial.selective_logits,
        "warmup": warmup,
        "steps": steps,
        "step_seconds_mean": seconds / steps,
        "valid_tokens": tokens,
        "valid_tokens_per_second": tokens / seconds,
        "dense_rows": sum(row["dense_rows"] for row in measured),
        "projected_rows": sum(row["projected_rows"] for row in measured),
        "last_loss": rows[-1]["loss"],
        # Include first-step allocations when sizing a run for a finite card.
        "peak_cuda_bytes": max(row["peak_cuda_bytes"] for row in rows),
        "peak_cuda_reserved_bytes": max(row["peak_cuda_reserved_bytes"] for row in rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="experimental YAML or JSON training configuration")
    parser.add_argument("--warmup", type=int, default=2, help="untimed initial training steps")
    parser.add_argument("--steps", type=int, default=8, help="measured training steps")
    parser.add_argument("--batch-size", type=int, help="adjust accumulation to preserve nominal batch per update")
    parser.add_argument("--dense", action="store_true", help="disable selective logits for a control run")
    parser.add_argument("--synthetic", action="store_true", help="use fixed-length synthetic data, last quarter supervised")
    args = parser.parse_args(argv)
    try:
        summary = benchmark(
            load_config(args.config),
            warmup=args.warmup,
            steps=args.steps,
            batch_size=args.batch_size,
            dense=args.dense,
            synthetic=args.synthetic,
        )
        print(json.dumps(summary, allow_nan=False))
        return 0
    except (ValueError, OSError, RuntimeError) as error:
        print(f"experimental benchmark: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
