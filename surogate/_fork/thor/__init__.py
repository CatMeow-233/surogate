"""THOR tool-integrated GRPO rollout on surogate's native co-located GRPO (fork/docs/thor-grpo.md).

- `source`: loads THOR's protocol code from the owner's checkout (a configured path), unmodified.
- `rollout`: the token-level state machine of one THOR rollout.
- `scoring`: THOR's reward in spawned worker processes, and the per-sample exclusion flags.

The Verifiers environment that ties them together is `surogate._fork.grpo_thor_env`;
the orchestrator side of the exclusion is `surogate._fork.grpo_sample_exclude` (ledger T75).
"""
