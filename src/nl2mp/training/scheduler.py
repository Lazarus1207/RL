"""Balanced multi-task rollout scheduling (section 9.5).

One logical update consumes a fixed quota of problems per task -- by default
two LP, two ODE and two PDE -- and every problem gets ``G`` candidates,
forming six independent groups.

The scheduler enforces the framework's rules:

* **A group is always one problem.**  Candidates of different problems are
  never mixed, and the membership is carried by explicit ``group_id``s
  rather than by the order of the rows, because asynchronous verification
  can reorder them (section 9.1).
* **A group is quarantined when it contains an unresolved UNKNOWN or
  ERROR.**  The whole group is skipped, not the individual candidate: the
  framework requires the *group* to be postponed (section 8.3).
* **A missing quota is refilled from the same task**, with the same
  behaviour policy, up to a fixed budget.  If the quota still cannot be
  met, the whole logical update is skipped and the reason is logged.
* **The tasks are balanced by problem count, not by tokens.**  The generated
  tokens and the verification cost are recorded per task, because the
  balance of the problems does not imply a balance of the compute.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..verify.report import Verdict

#: The default per-task quota of one logical update.
DEFAULT_TASK_QUOTAS: Mapping[str, int] = {"LP": 2, "ODE": 2, "PDE": 2}


@dataclass
class GroupQuarantine:
    """A group that could not be used for an update."""

    group_id: str
    problem_id: str
    task_id: str
    reason: str
    verdicts: Tuple[str, ...] = ()
    generated_tokens: int = 0
    verification_ms: float = 0.0
    refilled: bool = False
    """Whether this group was produced by a refill round."""


@dataclass
class RolloutBatchResult:
    """The outcome of one logical rollout (one quota of problems)."""

    accepted_groups: List[Any] = field(default_factory=list)
    quarantined: List[GroupQuarantine] = field(default_factory=list)
    refill_rounds: int = 0
    refilled_groups: int = 0
    generated_tokens: int = 0
    verification_ms: float = 0.0
    per_task_problems: Dict[str, int] = field(default_factory=dict)
    per_task_tokens: Dict[str, int] = field(default_factory=dict)
    per_task_groups: Dict[str, int] = field(default_factory=dict)
    per_task_quarantined: Dict[str, int] = field(default_factory=dict)
    truncated_candidates: int = 0
    """The candidates that hit the token limit instead of a stop string."""
    skipped: bool = False
    """Whether the whole logical update had to be skipped."""
    skip_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "accepted_groups": len(self.accepted_groups),
            "quarantined": len(self.quarantined),
            "refill_rounds": self.refill_rounds,
            "refilled_groups": self.refilled_groups,
            "generated_tokens": self.generated_tokens,
            "verification_ms": round(self.verification_ms, 3),
            "per_task_problems": dict(self.per_task_problems),
            "per_task_tokens": dict(self.per_task_tokens),
            "per_task_groups": dict(self.per_task_groups),
            "per_task_quarantined": dict(self.per_task_quarantined),
            "truncated_candidates": self.truncated_candidates,
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
        }


def sample_balanced(
    records: Sequence[Any],
    quotas: Mapping[str, int],
    *,
    rng: random.Random,
    exclude: Optional[Iterable[str]] = None,
) -> List[Any]:
    """Sample one problem per task slot.

    The function returns exactly ``sum(quotas.values())`` records when the
    pool allows it; when a task's pool is too small it returns fewer for that
    task, and the caller decides what to do about the missing quota.
    """
    excluded = set(exclude or ())
    by_task: Dict[str, List[Any]] = {}
    for record in records:
        if record.problem_id in excluded:
            continue
        by_task.setdefault(record.task_id, []).append(record)

    chosen: List[Any] = []
    for task, quota in quotas.items():
        pool = by_task.get(task, [])
        if not pool or quota <= 0:
            continue
        take = min(int(quota), len(pool))
        chosen.extend(rng.sample(pool, take))
    return chosen


def validate_group(
    group: Any,
    *,
    expected_problem_id: str,
    expected_task_id: str,
    expected_group_size: int,
    expected_revision: str = "",
) -> Optional[str]:
    """Check the integrity of one group.

    Returns ``None`` when the group is valid, and a human-readable reason
    otherwise.  The framework (section 11.2, "分组") requires that a group
    spanning several problems, several behaviour revisions or a missing
    candidate is *rejected*.
    """
    records = getattr(group, "reports", None)
    if records is None:
        return "the group has no verification reports"

    if len(records) != expected_group_size:
        return (
            f"the group has {len(records)} candidates but {expected_group_size} "
            "were expected"
        )

    for record in records:
        if record.problem_id != expected_problem_id:
            return (
                f"a candidate belongs to problem {record.problem_id!r} but the "
                f"group is for {expected_problem_id!r}"
            )
        if record.task_id != expected_task_id:
            return (
                f"a candidate has task {record.task_id!r} but the group is "
                f"for {expected_task_id!r}"
            )

    revision = getattr(group, "behavior_revision", "") or ""
    if expected_revision and revision and revision != expected_revision:
        return (
            f"the group was produced by behaviour revision {revision!r} but "
            f"{expected_revision!r} was expected"
        )
    return None


def group_is_decidable(group: Any) -> Tuple[bool, str]:
    """Whether every candidate of the group has a definite verdict.

    A group with an unresolved ``UNKNOWN`` or ``ERROR`` is postponed as a
    whole (section 8.3).
    """
    reasons: List[str] = []
    for record in getattr(group, "reports", []):
        if record.verdict is Verdict.UNKNOWN:
            reasons.append(
                f"{record.candidate_id}: {record.unknown_reason or 'unknown'}"
            )
        elif record.verdict is Verdict.ERROR:
            reasons.append(
                f"{record.candidate_id}: {record.error_detail or 'verifier error'}"
            )
    if reasons:
        return False, "; ".join(reasons)
    return True, ""


def group_stats(group: Any) -> Dict[str, Any]:
    """The statistics of one group that the trainer and the logs need."""
    reports = list(getattr(group, "reports", []))
    candidates = list(getattr(group, "candidates", []))
    rewards = list(getattr(group, "rewards", []))
    values = [r.reward for r in rewards]
    mean = sum(values) / len(values) if values else 0.0
    variance = sum((v - mean) ** 2 for v in values) / len(values) if values else 0.0
    verdicts: Dict[str, int] = {}
    for report in reports:
        verdicts[report.verdict.value] = verdicts.get(report.verdict.value, 0) + 1
    tokens = sum(int(getattr(c, "tokens", 0) or 0) for c in candidates)
    return {
        "problem_id": getattr(group, "problem_id", ""),
        "task_id": getattr(group, "task_id", ""),
        "num_candidates": len(reports),
        "mean_reward": mean,
        "reward_variance": variance,
        "zero_variance": variance < 1e-12,
        "verdicts": verdicts,
        "generated_tokens": tokens,
        "has_pass": verdicts.get("PASS", 0) > 0,
        "has_fail": verdicts.get("FAIL", 0) > 0,
    }


__all__ = [
    "DEFAULT_TASK_QUOTAS",
    "GroupQuarantine",
    "RolloutBatchResult",
    "sample_balanced",
    "validate_group",
    "group_is_decidable",
    "group_stats",
]
