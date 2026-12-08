"""The GRPO training loop (section 14.3).

This module implements the *main training loop* of the framework, end to
end::

    for rollout_step in fixed_budget:
        behavior_revision = snapshot_current_policy_revision()
        quota = {LP: 2, ODE: 2, PDE: 2}
        groups = generate_G_candidates(problems, G, behavior_revision)
        reports = verify_all_candidates(group)
        quarantine the groups with an unresolved UNKNOWN / ERROR
        refill the missing quotas from the *same* task, bounded
        if the quotas are still not met: log NO_UPDATE and continue
        rewards = reward_adapter(reports)
        advantages = rewards - mean(rewards within the group)
        ref_logp = score_tokens(reference_forward, batch)
        one configured optimization pass
        synchronize the rollout weights and increment the revision
        log per-task rewards, VMA samples, tokens, truncations, KL and costs

The loop is written so that the *decision logic* -- the quota, the
quarantine, the refill, the group validation -- is testable on CPU without a
GPU.  The GPU work is confined to the generator and to the trainer's token
backend.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

from ..prompts import Prompt
from ..reward import RewardAdapter, RewardRecord
from ..rollout import BaseGenerator, Candidate, RolloutConfig
from ..verify.report import Verdict
from ..verify.runtime import ProblemContext, VerificationRuntime
from .grpo import GrpoConfig, GroupBatch, build_group_batch
from .scheduler import (
    DEFAULT_TASK_QUOTAS,
    GroupQuarantine,
    RolloutBatchResult,
    group_is_decidable,
    group_stats,
    sample_balanced,
    validate_group,
)


@dataclass
class RolloutGroup:
    """One group of candidates for one problem, with its verification."""

    group_id: str
    problem_id: str
    task_id: str
    candidates: List[Candidate] = field(default_factory=list)
    reports: List[Any] = field(default_factory=list)
    rewards: List[RewardRecord] = field(default_factory=list)
    prompt: Optional[Prompt] = None
    behavior_revision: str = ""
    verification_ms: float = 0.0

    @property
    def size(self) -> int:
        return len(self.reports)

    @property
    def texts(self) -> List[str]:
        """The raw text of every candidate, in order.

        The token backend needs the completion text of every candidate; it
        is taken from the candidates themselves, so that the order of the
        texts is the order of the candidates.
        """
        return [getattr(candidate, "text", "") for candidate in self.candidates]

    @property
    def prompt_texts(self) -> List[str]:
        """The prompt text of the group.

        The group has one prompt, so the list has one entry; the token
        backend falls back to an empty prompt when it is missing.
        """
        prompt = self.prompt
        if prompt is None:
            return []
        as_plain = getattr(prompt, "as_plain", None)
        if callable(as_plain):
            return [as_plain()]
        return [str(prompt)]

    @property
    def advantages(self) -> List[float]:
        """The group advantages, computed from the rewards.

        The token backend needs the advantage of every candidate; it is
        computed here with exactly the rule of the trainer, so that the two
        cannot drift apart.
        """
        from nl2mp.training.grpo import compute_group_advantages

        if not self.rewards:
            return []
        advantages, _ = compute_group_advantages(
            [float(r.reward) for r in self.rewards],
            mask_undecidable=[
                str(getattr(r.verdict, "value", r.verdict)).upper()
                in ("UNKNOWN", "ERROR")
                or bool(getattr(r, "unavailable", False))
                for r in self.rewards
            ],
        )
        return advantages

    @property
    def masked(self) -> List[bool]:
        """The candidates that are excluded from the update."""
        from nl2mp.training.grpo import compute_group_advantages

        if not self.rewards:
            return []
        _, mask = compute_group_advantages(
            [float(r.reward) for r in self.rewards],
            mask_undecidable=[
                str(getattr(r.verdict, "value", r.verdict)).upper()
                in ("UNKNOWN", "ERROR")
                or bool(getattr(r, "unavailable", False))
                for r in self.rewards
            ],
        )
        return mask


@dataclass
class StepDiagnostics:
    """The per-step diagnostics that the framework asks to be logged."""

    step: int
    behavior_revision: str
    accepted_groups: int = 0
    quarantined_groups: int = 0
    refilled_groups: int = 0
    skipped: bool = False
    skip_reason: str = ""
    loss: float = 0.0
    mean_reward: float = 0.0
    mean_advantage: float = 0.0
    clip_fraction: float = 0.0
    kl: float = 0.0
    generated_tokens: int = 0
    verification_ms: float = 0.0
    per_task: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    zero_variance_groups: int = 0
    all_pass_groups: int = 0
    all_fail_groups: int = 0
    mixed_groups: int = 0
    truncated_candidates: int = 0
    wall_time_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "behavior_revision": self.behavior_revision,
            "accepted_groups": self.accepted_groups,
            "quarantined_groups": self.quarantined_groups,
            "refilled_groups": self.refilled_groups,
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
            "loss": round(self.loss, 6),
            "mean_reward": round(self.mean_reward, 6),
            "mean_advantage": round(self.mean_advantage, 6),
            "clip_fraction": round(self.clip_fraction, 6),
            "kl": round(self.kl, 6),
            "generated_tokens": self.generated_tokens,
            "verification_ms": round(self.verification_ms, 3),
            "per_task": self.per_task,
            "zero_variance_groups": self.zero_variance_groups,
            "all_pass_groups": self.all_pass_groups,
            "all_fail_groups": self.all_fail_groups,
            "mixed_groups": self.mixed_groups,
            "truncated_candidates": self.truncated_candidates,
            "wall_time_seconds": round(self.wall_time_seconds, 3),
        }


def policy_revision(step: int) -> str:
    """The revision string of the behaviour policy at a given step.

    Every group carries the revision that produced it, so that a group
    produced by an older policy can be detected and rejected.
    """
    return f"policy-step-{step:06d}"


def build_problem_contexts(records: Sequence[Any]) -> List[ProblemContext]:
    """Build the trusted problem contexts of a list of records."""
    contexts: List[ProblemContext] = []
    for record in records:
        contexts.append(
            ProblemContext(
                problem_id=record.problem_id,
                task_id=record.task_id,
                text=record.text,
                reference_ir=record.reference_ir(),
                allowed_renames=record.allowed_renames,
                unit_labels=record.unit_labels,
                requirements=tuple(record.requirements),
            )
        )
    return contexts


def run_rollout_batch(
    generator: BaseGenerator,
    records: Sequence[Any],
    problems: Sequence[ProblemContext],
    prompts: Sequence[Prompt],
    config: GrpoConfig,
    runtime: VerificationRuntime,
    adapter: RewardAdapter,
    rollout_config: RolloutConfig,
    *,
    rng: random.Random,
    quotas: Optional[Mapping[str, int]] = None,
    max_refill_groups: int = 2,
    behavior_revision: str = "",
    used_problem_ids: Optional[Set[str]] = None,
) -> RolloutBatchResult:
    """Run one logical rollout: sample, verify, quarantine, refill.

    Parameters
    ----------
    generator:
        The sampler.
    records:
        The training pool of the whole run.
    problems / prompts:
        The trusted contexts and the prompts of ``records``, in the same
        order.
    quotas:
        The per-task quota of this logical update.  Defaults to
        ``{LP: 2, ODE: 2, PDE: 2}``.
    max_refill_groups:
        How many extra groups may be sampled from a task whose quota could
        not be met.

    Returns
    -------
    A :class:`RolloutBatchResult` with the accepted groups, the quarantined
    groups and the per-task accounting.
    """
    quotas = dict(quotas or DEFAULT_TASK_QUOTAS)
    result = RolloutBatchResult()

    # The problems and the prompts are aligned with the records by index:
    # they are built from the same records in the same order.
    if len(problems) != len(records) or len(prompts) != len(records):
        raise ValueError(
            "the records, the problems and the prompts must have the same "
            f"length, got {len(records)}, {len(problems)} and {len(prompts)}"
        )
    context_by_id = {p.problem_id: p for p in problems}
    prompt_by_index = {index: p for index, p in enumerate(prompts)}
    index_by_id = {r.problem_id: i for i, r in enumerate(records)}

    used: Set[str] = set(used_problem_ids or ())
    accepted: List[RolloutGroup] = []
    quarantined: List[GroupQuarantine] = []
    per_task_tokens: Dict[str, int] = {}
    per_task_problems: Dict[str, int] = {}
    per_task_groups: Dict[str, int] = {}
    per_task_quarantined: Dict[str, int] = {}
    truncated = 0

    def _sample_and_verify(subset: Sequence[Any]) -> List[RolloutGroup]:
        """Sample and verify one batch of problems."""
        if not subset:
            return []
        sub_problems = [context_by_id[r.problem_id] for r in subset]
        sub_prompts = [prompt_by_index[index_by_id[r.problem_id]] for r in subset]
        generated = generator.generate(sub_prompts, rollout_config)

        groups: List[RolloutGroup] = []
        for record, problem, prompt, candidates in zip(
            subset, sub_problems, sub_prompts, generated
        ):
            candidates = list(candidates)
            for index, candidate in enumerate(candidates):
                candidate.problem_id = record.problem_id
                if not candidate.candidate_id:
                    candidate.candidate_id = f"cand-{index}"
            group = RolloutGroup(
                group_id=f"{record.problem_id}@{behavior_revision}",
                problem_id=record.problem_id,
                task_id=record.task_id,
                candidates=candidates,
                prompt=prompt,
                behavior_revision=behavior_revision,
            )
            groups.append(group)
        return groups

    def _process(groups: Sequence[RolloutGroup], *, refilled: bool) -> None:
        """Verify, validate and quarantine a batch of groups."""
        nonlocal truncated
        for group in groups:
            problem = context_by_id[group.problem_id]
            started = time.perf_counter()
            for candidate in group.candidates:
                report = runtime.verify(
                    problem, candidate.text, candidate.candidate_id
                )
                group.reports.append(report)
                group.rewards.append(adapter.compute(report))
                if candidate.finish_reason == "length":
                    truncated += 1
            group.verification_ms = (time.perf_counter() - started) * 1000.0

            task = group.task_id
            per_task_problems[task] = per_task_problems.get(task, 0) + 1
            stats = group_stats(group)
            per_task_tokens[task] = per_task_tokens.get(task, 0) + int(
                stats["generated_tokens"]
            )
            result.generated_tokens += int(stats["generated_tokens"])
            result.verification_ms += group.verification_ms

            # 1. The group must be intact.
            reason = validate_group(
                group,
                expected_problem_id=group.problem_id,
                expected_task_id=group.task_id,
                expected_group_size=int(config.num_generations),
                expected_revision=behavior_revision,
            )
            if reason is None:
                # 2. Every candidate must have a definite verdict.
                decidable, why = group_is_decidable(group)
                if not decidable:
                    reason = why

            if reason is not None:
                quarantined.append(
                    GroupQuarantine(
                        group_id=group.group_id,
                        problem_id=group.problem_id,
                        task_id=group.task_id,
                        reason=reason,
                        verdicts=tuple(r.verdict.value for r in group.reports),
                        generated_tokens=int(stats["generated_tokens"]),
                        verification_ms=group.verification_ms,
                        refilled=refilled,
                    )
                )
                per_task_quarantined[task] = per_task_quarantined.get(task, 0) + 1
                continue

            accepted.append(group)
            per_task_groups[task] = per_task_groups.get(task, 0) + 1

    # --- the first round --------------------------------------------------
    first = sample_balanced(records, quotas, rng=rng, exclude=used)
    _process(_sample_and_verify(first), refilled=False)

    # --- the refill rounds ------------------------------------------------
    # A missing quota is refilled from the *same* task, with the same
    # behaviour policy, up to a fixed budget.
    refill_round = 0
    while refill_round < max_refill_groups:
        missing = {
            task: quota - per_task_groups.get(task, 0)
            for task, quota in quotas.items()
            if per_task_groups.get(task, 0) < quota
        }
        missing = {t: n for t, n in missing.items() if n > 0}
        if not missing:
            break
        refill_round += 1
        result.refill_rounds = refill_round
        extra = sample_balanced(
            records,
            missing,
            rng=rng,
            exclude=used | {g.problem_id for g in accepted},
        )
        if not extra:
            break
        for record in extra:
            used.add(record.problem_id)
        _process(_sample_and_verify(extra), refilled=True)
        result.refilled_groups += len(extra)

    result.accepted_groups = accepted
    result.quarantined = quarantined
    result.per_task_problems = per_task_problems
    result.per_task_tokens = per_task_tokens
    result.per_task_groups = per_task_groups
    result.per_task_quarantined = per_task_quarantined
    result.truncated_candidates = truncated

    # --- the quota check --------------------------------------------------
    short = {
        task: quota - per_task_groups.get(task, 0)
        for task, quota in quotas.items()
        if per_task_groups.get(task, 0) < quota
    }
    short = {t: n for t, n in short.items() if n > 0}
    if short:
        result.skipped = True
        result.skip_reason = (
            "the task quota could not be restored: "
            + ", ".join(f"{task} short by {n}" for task, n in sorted(short.items()))
        )

    return result


def groups_to_batches(
    groups: Sequence[RolloutGroup],
    config: GrpoConfig,
) -> List[GroupBatch]:
    """Turn the accepted groups into the trainer's group batches.

    The prompt is attached to every candidate, so that the token backend can
    build the prompt/completion split without re-deriving it.
    """
    batches: List[GroupBatch] = []
    for group in groups:
        batch = build_group_batch(
            group.problem_id,
            group.rewards,
            [c.text for c in group.candidates],
            loss_type=config.loss_type,
            length_constant=config.length_constant,
            epsilon=config.epsilon,
            task_id=group.task_id,
            behavior_revision=group.behavior_revision,
        )
        if group.prompt is not None:
            batch.prompt_texts = [group.prompt.as_plain()] * len(group.candidates)
        batches.append(batch)
    return batches


def diagnose_groups(groups: Sequence[RolloutGroup]) -> Dict[str, int]:
    """The group-signal statistics of section 9.6.

    The framework asks for the counts of the all-correct groups, the
    all-wrong groups with a partial difference, the all-equal groups and the
    groups with both a correct and a wrong candidate.
    """
    stats = {
        "all_pass_groups": 0,
        "all_fail_groups": 0,
        "all_same_groups": 0,
        "mixed_groups": 0,
    }
    for group in groups:
        verdicts = [r.verdict for r in group.reports]
        has_pass = Verdict.PASS in verdicts
        has_fail = Verdict.FAIL in verdicts
        rewards = [r.reward for r in group.rewards]
        if has_pass and has_fail:
            stats["mixed_groups"] += 1
        elif has_pass and not has_fail:
            stats["all_pass_groups"] += 1
        elif has_fail and not has_pass:
            stats["all_fail_groups"] += 1
        if rewards:
            first = rewards[0]
            if all(abs(r - first) < 1e-12 for r in rewards):
                stats["all_same_groups"] += 1
    return stats


__all__ = [
    "RolloutGroup",
    "StepDiagnostics",
    "policy_revision",
    "build_problem_contexts",
    "run_rollout_batch",
    "groups_to_batches",
    "diagnose_groups",
]
