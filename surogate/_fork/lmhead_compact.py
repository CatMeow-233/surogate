"""LM-head row compaction with CUDA graphs kept on, for native SFT (ledger topic T109, train-native #18, python-rl R21).

Upstream's ``lmhead_drop_ignored_rows`` skips the LM-head GEMMs and the cross-entropy on rows whose target is -100
(prompt tokens), but reads the valid-row count back to the host in the middle of the forward, so ``SFTConfig`` turns
CUDA graphs off when it is on. With ``SUROGATE_FORK_LMHEAD_COMPACT=graph_safe`` the native side fixes the row count
before each launch from the host copy of the targets (surogate_fork/lmhead_passes.h), so the config keeps graphs on.
Results are within tolerance of the uncompacted head (its GEMMs run with another row count), like upstream's eager
compaction; the switch is off by default.
"""

from __future__ import annotations

import os

ENV = "SUROGATE_FORK_LMHEAD_COMPACT"


def mode() -> str:
    """``off`` (unset) or ``graph_safe``; any other value raises, as the native reader does."""
    value = os.environ.get(ENV, "")
    if value in ("", "off"):
        return "off"
    if value == "graph_safe":
        return "graph_safe"
    raise ValueError(f"{ENV}={value}: expected off or graph_safe")


def graphs_stay_on(logger) -> bool:
    """True when ``lmhead_drop_ignored_rows`` may keep CUDA graphs (the switch is ``graph_safe``); says so once."""
    if mode() != "graph_safe":
        return False
    logger.info(
        f"[lmhead_drop_ignored_rows]: CUDA graphs stay on ({ENV}=graph_safe: the LM-head row count of each "
        "capture is planned from the host targets, fork ledger T109)."
    )
    return True
