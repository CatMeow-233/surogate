"""A stand-in trainer for the real-mode tests of fork/dev card (tests/test_robustness.py).

    python3 realmode.py <work dir> <model path>

Writes <work>/train-log.json in the native trainer's format: six steps of 16384 tokens. What it does is steered
by variables the experiment's sides set: T_SPEED (tok/s factor), T_NAN (B writes the loss "nan" from step 2),
T_SLEEP (seconds to sleep first, writing its pid to $T_PIDDIR/pid-<side>), T_ENOSPC (fail like a full disk).
Every run's speed carries a jitter of up to 0.2% (T_JITTER overrides): a timing is never exactly repeatable, and
the card does not test two sides without any spread (stats.verdict).
"""

import json
import os
import random
import sys
import time
from pathlib import Path

work, model = Path(sys.argv[1]), Path(sys.argv[2])
if not model.exists():
    sys.exit(f"no model {model}")
side = os.environ.get("CARD_SIDE", "?")
if os.environ.get("T_SLEEP"):
    piddir = Path(os.environ["T_PIDDIR"])
    (piddir / f"pid-{side}-{os.getpid()}").write_text(str(os.getpid()))
    time.sleep(float(os.environ["T_SLEEP"]))
if os.environ.get("T_ENOSPC"):
    print("OSError: [Errno 28] No space left on device: 'train-log.json'", file=sys.stderr)
    sys.exit(1)
speed = float(os.environ.get("T_SPEED", "1")) * (
    1 + float(os.environ.get("T_JITTER", "0.002")) * (2 * random.random() - 1)
)
lines = []
for s in range(6):
    loss = "nan" if os.environ.get("T_NAN") and s >= 2 else round(2.0 - 0.1 * s, 6)
    lines.append(
        json.dumps(
            {"log": "step", "step": s, "step_tokens": 16384, "duration_ms": 1000.0 / speed, "loss": loss, "norm": 1.0}
        )
    )
(work / "train-log.json").write_text("[\n" + ",\n".join(lines) + "\n]\n", encoding="utf-8")
print(f"done {side}")
