"""The training package: the SFT stage and the GRPO stage.

* :mod:`nl2mp.training.grpo` -- the Dr. GRPO loss and the advantage
  computation (section 9).
* :mod:`nl2mp.training.grpo_tokens` -- the tokenization, the completion mask
  and the policy / reference scoring (section 9.3).
* :mod:`nl2mp.training.policy` -- the SFT-base / RL-adapter relationship and
  the reference-freezing checks (section 3.3).
* :mod:`nl2mp.training.scheduler` -- the balanced multi-task rollout quotas
  and the group validation (section 9.5).
* :mod:`nl2mp.training.manifest` -- the RunManifest (section 16.2).
"""

from __future__ import annotations

__all__ = ["grpo", "grpo_tokens", "policy", "scheduler", "manifest"]
