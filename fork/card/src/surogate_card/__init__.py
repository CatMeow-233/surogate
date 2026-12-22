"""One unattended RTX 5090 session that turns the fork's card checks into decisions.

`fork/dev card` reads the experiment catalog (fork/card/experiments.toml), records the machine, runs
the correctness checks of every selected switch, then measures speed and memory only for the switches
that passed, and writes results.json, a self-contained results page and best.env. Standard library only.
The owner guide is fork/docs/card.md.
"""

SCHEMA = 1
