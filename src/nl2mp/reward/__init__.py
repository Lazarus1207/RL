"""Reward shaping and grouping (M12, section 8).

The reward is the bridge between the verifier and the RL algorithm.  The
framework prescribes an exact shape for it (section 8.2)::

    R(M) = 0                                              if parsing fails / forbidden content
         = 1                                              if the full reference verification PASSes
         = 0.05*I_schema + 0.05*I_typed + 0.30*S_model   if the verdict is a definite FAIL
         = unavailable                                    if the verdict is UNKNOWN or ERROR

The three properties that matter:

1. **Gated.**  A complete pass is worth ``1.0``; a *definite* failure can
   never exceed ``0.40``.  The gap is deliberate: a candidate that only
   stacks format bonuses and partial component scores must not be able to
   approach the score of a fully correct model.
2. **Auditable.**  The reward is not an opaque number.  It is a weighted
   sum of four named component scores, and every component score is written
   into the reward record with a human-readable explanation.
3. **Never punishes an undecidable case.**  ``UNKNOWN`` and ``ERROR`` are
   excluded from the training signal rather than mapped onto a low reward.
   A candidate that could not be checked is *not* evidence of a wrong
   answer, and turning it into a zero reward would teach the model that a
   correct answer was wrong.

The component weights sum to ``0.30`` so that the maximum FAIL reward is
``0.05 + 0.05 + 0.30 = 0.40``, exactly as the framework requires.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence

from ..specs.registry import REWARD_VERSION
from ..verify.report import (
    ALL_COMPONENTS,
    COMPONENT_COND,
    COMPONENT_CORE,
    COMPONENT_DECL,
    COMPONENT_PARAM,
    EvidenceLevel,
    FailureClass,
    VerificationReport,
    Verdict,
)

#: The bonus for a candidate that satisfies the output contract at all.
#: It is paid only in the definite-FAIL branch, so it can never lift a
#: failing candidate above the ``0.40`` ceiling.
SCHEMA_BONUS = 0.05
TYPED_BONUS = 0.05

#: The weight of the model-quality score inside the definite-FAIL branch.
MODEL_SCORE_WEIGHT = 0.30

#: The maximum reward a definite FAIL can receive.
MAX_FAIL_REWARD = SCHEMA_BONUS + TYPED_BONUS + MODEL_SCORE_WEIGHT

#: The reward of a fully verified candidate.
PASS_REWARD = 1.0


@dataclass(frozen=True)
class RewardWeights:
    """The weights of the reward function (section 8.2).

    The defaults reproduce the framework's formula exactly::

        S_model = 0.15*c_decl + 0.45*c_core + 0.25*c_cond + 0.15*c_param

    and the component weights below multiply those contributions.  The
    four *component* weights are relative to each other and are normalized
    by :attr:`component_scale`, so that the sum of the weighted components
    never exceeds :attr:`MODEL_SCORE_WEIGHT`.

    The component scores are reported *separately* in the reward record even
    when their weight is zero, so that a researcher can see which part of the
    model failed.
    """

    # The relative weights of the four components inside ``S_model``.
    declarations: float = 0.15
    core_relations: float = 0.45
    conditions: float = 0.25
    parameter_domain: float = 0.15

    # The scale of the whole model score inside the FAIL branch.
    model_score_weight: float = MODEL_SCORE_WEIGHT

    # The protocol bonuses.
    schema_bonus: float = SCHEMA_BONUS
    typed_bonus: float = TYPED_BONUS

    # The reward of a full pass.
    pass_reward: float = PASS_REWARD

    def component_weight(self, name: str) -> float:
        """The weight of one component inside ``S_model``."""
        return {
            COMPONENT_DECL: self.declarations,
            COMPONENT_CORE: self.core_relations,
            COMPONENT_COND: self.conditions,
            COMPONENT_PARAM: self.parameter_domain,
        }.get(name, 0.0)

    def model_score(self, scores: Mapping[str, float]) -> float:
        """The weighted model score ``S_model`` in ``[0, 1]``.

        The component weights are normalized by their sum, so that the score
        is a genuine convex combination even when the weights are changed.
        """
        total_weight = sum(self.component_weight(name) for name in ALL_COMPONENTS)
        if total_weight <= 0.0:
            return 0.0
        total = 0.0
        for name in ALL_COMPONENTS:
            value = max(0.0, min(1.0, float(scores.get(name, 0.0))))
            total += self.component_weight(name) * value
        return total / total_weight

    def to_dict(self) -> Dict[str, float]:
        return {
            "declarations": self.declarations,
            "core_relations": self.core_relations,
            "conditions": self.conditions,
            "parameter_domain": self.parameter_domain,
            "model_score_weight": self.model_score_weight,
            "schema_bonus": self.schema_bonus,
            "typed_bonus": self.typed_bonus,
            "pass_reward": self.pass_reward,
        }


@dataclass(frozen=True)
class RewardRecord:
    """One auditable reward record.

    ``reward`` is the scalar handed to the RL algorithm.  The rest is the
    evidence for it.
    """

    problem_id: str
    candidate_id: str
    task_id: str
    reward: float
    verdict: Verdict
    failure_class: FailureClass
    evidence_level: EvidenceLevel
    component_scores: Mapping[str, float]
    component_details: Mapping[str, str]
    weighted_components: Mapping[str, float]
    pass_bonus: float
    group_key: str
    trainable: bool
    reason: str = ""
    reward_version: str = REWARD_VERSION
    #: ``True`` when the reward could not be computed (UNKNOWN / ERROR).
    #: Such a record never enters the training signal.
    unavailable: bool = False
    #: The schema/typed bonuses that were paid (only in the FAIL branch).
    protocol_bonus: float = 0.0
    #: The weighted model score ``S_model`` in ``[0, 1]``.
    model_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "candidate_id": self.candidate_id,
            "task_id": self.task_id,
            "reward": round(float(self.reward), 6),
            "verdict": self.verdict.value,
            "failure_class": self.failure_class.value,
            "evidence_level": self.evidence_level.value,
            "component_scores": {
                k: round(float(v), 6) for k, v in sorted(self.component_scores.items())
            },
            "component_details": dict(sorted(self.component_details.items())),
            "weighted_components": {
                k: round(float(v), 6) for k, v in sorted(self.weighted_components.items())
            },
            "pass_bonus": round(float(self.pass_bonus), 6),
            "protocol_bonus": round(float(self.protocol_bonus), 6),
            "model_score": round(float(self.model_score), 6),
            "group_key": self.group_key,
            "trainable": self.trainable,
            "unavailable": self.unavailable,
            "reason": self.reason,
            "reward_version": self.reward_version,
        }


class RewardAdapter:
    """Turns verification reports into rewards (section 8.1 / 8.2).

    The adapter is the *only* place where a report becomes a scalar.  The
    task verifiers must not normalize anything, and the trainer must not
    normalize the reward a second time; section 9.4 requires the
    normalization to happen in exactly one place, which is the
    :class:`~nl2mp.training.grpo.AdvantageComputer`.
    """

    def __init__(
        self,
        weights: Optional[RewardWeights] = None,
        *,
        train_on_unknown: bool = False,
    ) -> None:
        self.weights = weights or RewardWeights()
        self.train_on_unknown = train_on_unknown

    def compute(self, report: VerificationReport) -> RewardRecord:
        """Compute the reward for one verification report."""
        scores = report.component_scores()
        details = {c.name: c.detail for c in report.components}

        # Missing components count as zero: a candidate that never declared
        # its constraints has not partially satisfied them.
        for name in ALL_COMPONENTS:
            scores.setdefault(name, 0.0)
            details.setdefault(name, "not evaluated")

        model_score = self.weights.model_score(scores)
        weighted: Dict[str, float] = {}
        for name in ALL_COMPONENTS:
            weight = self.weights.component_weight(name)
            total_weight = sum(
                self.weights.component_weight(n) for n in ALL_COMPONENTS
            ) or 1.0
            weighted[name] = (
                self.weights.model_score_weight * weight / total_weight
            ) * max(0.0, min(1.0, float(scores[name])))

        if report.verdict is Verdict.PASS:
            pass_bonus = self.weights.pass_reward
            protocol_bonus = 0.0
            reward = pass_bonus
            trainable = True
            unavailable = False
            reason = "the candidate matches the reference specification"

        elif report.verdict is Verdict.FAIL:
            pass_bonus = 0.0
            # The protocol bonuses are paid only when the failure is about
            # the *mathematics*, not about the output contract.  A candidate
            # that cannot even be parsed has not earned a format bonus.
            if report.failure_class is FailureClass.PROTOCOL:
                protocol_bonus = 0.0
            else:
                protocol_bonus = (
                    self.weights.schema_bonus + self.weights.typed_bonus
                )
            reward = protocol_bonus + self.weights.model_score_weight * model_score
            # The ceiling of the FAIL branch: a definite failure can never
            # reach the score of a complete pass.
            reward = min(reward, MAX_FAIL_REWARD)
            trainable = True
            unavailable = False
            reason = (
                "the candidate violates the reference specification"
                if report.failure_class is FailureClass.SPECIFICATION
                else "the candidate violates the output contract"
            )

        elif report.verdict is Verdict.UNKNOWN:
            pass_bonus = 0.0
            protocol_bonus = 0.0
            weighted = {name: 0.0 for name in ALL_COMPONENTS}
            reward = 0.0
            trainable = self.train_on_unknown
            unavailable = True
            reason = (
                "the candidate could not be checked against the reference, so it "
                "is excluded from the training signal"
            )

        else:  # ERROR
            pass_bonus = 0.0
            protocol_bonus = 0.0
            weighted = {name: 0.0 for name in ALL_COMPONENTS}
            reward = 0.0
            trainable = False
            unavailable = True
            reason = (
                "the verifier failed; this is an infrastructure problem, not a "
                "mathematical judgement, so the sample is dropped"
            )

        return RewardRecord(
            problem_id=report.problem_id,
            candidate_id=report.candidate_id,
            task_id=report.task_id,
            reward=float(reward),
            verdict=report.verdict,
            failure_class=report.failure_class,
            evidence_level=report.evidence_level,
            component_scores=dict(scores),
            component_details=dict(details),
            weighted_components=weighted,
            pass_bonus=pass_bonus,
            group_key=report.problem_id,
            trainable=trainable,
            reason=reason,
            unavailable=unavailable,
            protocol_bonus=protocol_bonus,
            model_score=model_score,
        )


# --- grouping ---------------------------------------------------------------


@dataclass
class Group:
    """A group of candidates that belong to the same problem."""

    group_key: str
    rewards: list
    reports: list

    @property
    def size(self) -> int:
        return len(self.rewards)

    @property
    def all_same(self) -> bool:
        """Whether every candidate in the group got the same reward.

        GRPO normalizes the advantage within a group; a group whose rewards
        are all identical has zero variance and therefore no gradient.  The
        trainer skips such groups.
        """
        if not self.rewards:
            return True
        first = self.rewards[0]
        return all(abs(r - first) < 1e-12 for r in self.rewards)

    @property
    def mean_reward(self) -> float:
        if not self.rewards:
            return 0.0
        return sum(self.rewards) / len(self.rewards)

    def advantages(self) -> list:
        """Group-normalized advantages (mean-centred, variance-scaled).

        This is the *original* GRPO normalization.  The main implementation
        uses the Dr. GRPO variant (mean-centring only); see
        :func:`nl2mp.training.grpo.compute_group_advantages`.
        """
        if not self.rewards:
            return []
        mean = self.mean_reward
        if len(self.rewards) == 1:
            return [0.0]
        variance = sum((r - mean) ** 2 for r in self.rewards) / len(self.rewards)
        std = variance**0.5
        if std < 1e-12:
            return [0.0] * len(self.rewards)
        return [(r - mean) / std for r in self.rewards]


def group_by_problem(
    records: Sequence[RewardRecord],
) -> Dict[str, Group]:
    """Group reward records by their problem id.

    This is the grouping that GRPO uses: the advantage of a candidate is
    computed relative to the other candidates for the *same* problem, so the
    model learns "which of these formulations is better" rather than "which
    answer is globally good".
    """
    groups: Dict[str, Group] = {}
    for record in records:
        group = groups.setdefault(record.group_key, Group(record.group_key, [], []))
        group.rewards.append(record.reward)
        group.reports.append(record)
    return groups


def summarize(records: Sequence[RewardRecord]) -> Dict[str, Any]:
    """Aggregate statistics for a batch of reward records."""
    total = len(records)
    if total == 0:
        return {"count": 0}
    by_verdict: Dict[str, int] = {}
    for record in records:
        key = record.verdict.value
        by_verdict[key] = by_verdict.get(key, 0) + 1
    rewards = [r.reward for r in records]
    trainable = [r for r in records if r.trainable]
    unavailable = [r for r in records if r.unavailable]
    return {
        "count": total,
        "trainable_count": len(trainable),
        "unavailable_count": len(unavailable),
        "by_verdict": by_verdict,
        "mean_reward": sum(rewards) / total,
        "min_reward": min(rewards),
        "max_reward": max(rewards),
        "mean_component_scores": {
            name: sum(r.component_scores.get(name, 0.0) for r in records) / total
            for name in ALL_COMPONENTS
        },
    }


__all__ = [
    "RewardWeights",
    "RewardRecord",
    "RewardAdapter",
    "Group",
    "group_by_problem",
    "summarize",
    "SCHEMA_BONUS",
    "TYPED_BONUS",
    "MODEL_SCORE_WEIGHT",
    "MAX_FAIL_REWARD",
    "PASS_REWARD",
]
