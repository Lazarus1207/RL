"""The rollout -> verify -> reward pipeline.

This module wires the three stages together and needs no GPU: the generator
may be a stub, and everything else (parsing, exact verification, reward
shaping) runs on the CPU.

The pipeline is deliberately *stateless* with respect to the model.  It only
moves data between the generator, the verification runtime and the reward
adapter, and it never interprets a candidate itself: the verdict always
comes from the trusted runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..reward import RewardAdapter, RewardRecord
from ..verify.report import VerificationReport, Verdict
from ..verify.runtime import ProblemContext, VerificationRuntime
from . import BaseGenerator, Candidate, ProblemPrompt, RolloutConfig


@dataclass
class RolloutOutcome:
    """The result of one problem's rollout.

    Attributes
    ----------
    problem_id:
        The id of the problem.
    candidates:
        The generated candidates.
    reports:
        The verification report of every candidate, in the same order.
    rewards:
        The reward of every candidate, in the same order.
    """

    problem_id: str
    candidates: List[Candidate] = field(default_factory=list)
    reports: List[VerificationReport] = field(default_factory=list)
    rewards: List[RewardRecord] = field(default_factory=list)

    @property
    def size(self) -> int:
        """The number of candidates in the group."""
        return len(self.candidates)

    def mean_reward(self) -> float:
        """The mean reward of the group."""
        if not self.rewards:
            return 0.0
        return sum(r.reward for r in self.rewards) / len(self.rewards)

    def reward_variance(self) -> float:
        """The (population) variance of the rewards in the group.

        GRPO normalizes the advantage inside the group, so a group whose
        rewards are all equal carries no gradient signal.
        """
        if not self.rewards:
            return 0.0
        mean = self.mean_reward()
        return sum((r.reward - mean) ** 2 for r in self.rewards) / len(self.rewards)

    def has_zero_variance(self) -> bool:
        """Whether every candidate in the group received the same reward."""
        return self.reward_variance() < 1e-12

    def verdict_counts(self) -> Dict[str, int]:
        """The number of candidates per verdict."""
        counts: Dict[str, int] = {}
        for report in self.reports:
            key = report.verdict.value
            counts[key] = counts.get(key, 0) + 1
        return counts

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly view of the outcome."""
        return {
            "problem_id": self.problem_id,
            "num_candidates": len(self.candidates),
            "candidates": [c.to_dict() for c in self.candidates],
            "reports": [r.to_dict() for r in self.reports],
            "rewards": [r.to_dict() for r in self.rewards],
        }


def run_rollout(
    generator: BaseGenerator,
    problems: Sequence[ProblemContext],
    prompts: Sequence[Any],
    config: RolloutConfig,
    runtime: VerificationRuntime,
    reward_adapter: RewardAdapter,
    *,
    reference_lookup: Optional[Mapping[str, Any]] = None,
) -> List[RolloutOutcome]:
    """Run the rollout -> verify -> reward pipeline.

    For every problem the candidates are generated, each candidate is
    verified against the trusted reference, and the verification report is
    turned into an auditable reward.

    Parameters
    ----------
    generator:
        The generator that produces the candidates.
    problems:
        The trusted problem contexts.
    prompts:
        The prompts, one per problem and in the same order.
    config:
        The rollout configuration.
    runtime:
        The verification runtime.
    reward_adapter:
        The reward adapter.
    reference_lookup:
        An optional ``problem_id -> reference`` mapping, handed to the
        generator when it supports one (the :class:`EchoGenerator` does).

    Returns
    -------
    One :class:`RolloutOutcome` per problem.
    """
    if len(problems) != len(prompts):
        raise ValueError(
            f"got {len(problems)} problems but {len(prompts)} prompts; they must "
            "correspond one to one"
        )

    if reference_lookup:
        attach = getattr(generator, "reference_lookup", None)
        if attach is not None and isinstance(attach, dict):
            attach.update(reference_lookup)

    # The generator may want the problem id, which the plain prompt does not
    # carry, so the prompts are enriched before they are handed over.
    generator_prompts: List[Any] = []
    for problem, prompt in zip(problems, prompts):
        if getattr(prompt, "problem_id", None):
            generator_prompts.append(prompt)
        else:
            generator_prompts.append(
                ProblemPrompt(
                    system=prompt.system,
                    user=prompt.user,
                    task_id=prompt.task_id,
                    problem_id=problem.problem_id,
                )
            )

    generated = generator.generate(generator_prompts, config)

    outcomes: List[RolloutOutcome] = []
    for problem, prompt, candidates in zip(problems, prompts, generated):
        candidates = list(candidates)
        reports: List[VerificationReport] = []
        rewards: List[RewardRecord] = []
        for index, candidate in enumerate(candidates):
            problem_id = problem.problem_id or getattr(prompt, "problem_id", "")
            candidate.problem_id = problem_id
            if not candidate.candidate_id:
                candidate.candidate_id = f"cand-{index}"
            report = runtime.verify(problem, candidate.text, candidate.candidate_id)
            reports.append(report)
            rewards.append(reward_adapter.compute(report))
        outcomes.append(
            RolloutOutcome(
                problem_id=problem.problem_id,
                candidates=candidates,
                reports=reports,
                rewards=rewards,
            )
        )
    return outcomes


def summarize_rollout(outcomes: Sequence[RolloutOutcome]) -> Dict[str, Any]:
    """Summarize a rollout.

    The summary reports the verdict counts, the mean reward, the pass rate
    and the group statistics.  ``zero_variance_groups`` counts the groups
    whose rewards are all identical; the GRPO trainer must skip them,
    because a group with zero variance produces a zero advantage and
    therefore no gradient.
    """
    total_candidates = 0
    total_rewards = 0.0
    total_pass = 0
    by_verdict: Dict[str, int] = {}
    variances: List[float] = []
    zero_variance_groups = 0
    trainable_candidates = 0

    for outcome in outcomes:
        variances.append(outcome.reward_variance())
        if outcome.has_zero_variance():
            zero_variance_groups += 1
        for report in outcome.reports:
            key = report.verdict.value
            by_verdict[key] = by_verdict.get(key, 0) + 1
            total_candidates += 1
            if report.verdict is Verdict.PASS:
                total_pass += 1
        for reward in outcome.rewards:
            total_rewards += reward.reward
            if reward.trainable:
                trainable_candidates += 1

    mean_variance = sum(variances) / len(variances) if variances else 0.0
    return {
        "num_groups": len(outcomes),
        "num_candidates": total_candidates,
        "trainable_candidates": trainable_candidates,
        "by_verdict": by_verdict,
        "pass_count": total_pass,
        "pass_rate": (total_pass / total_candidates) if total_candidates else 0.0,
        "mean_reward": (total_rewards / total_candidates) if total_candidates else 0.0,
        "mean_group_reward_variance": mean_variance,
        "zero_variance_groups": zero_variance_groups,
        "usable_groups": len(outcomes) - zero_variance_groups,
    }


__all__ = [
    "RolloutOutcome",
    "run_rollout",
    "summarize_rollout",
]
