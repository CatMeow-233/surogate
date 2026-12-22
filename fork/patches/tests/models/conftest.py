"""Shared setup for the CPU tests of the fork's DSL model declarations (ledger topic T74)."""

import sys
from pathlib import Path

# This directory is not a package: put the checkout first so `surogate` resolves to it.
REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))
