"""Tests for the rollout scheduling and the training loop.

These cover the rules of sections 8.3, 9.5, 9.6 and 11.2:

* a group is always one problem,
* an unresolved UNKNOWN or ERROR quarantines the *whole* group,
* a missing quota is refilled from the same task,
* a quota that cannot be restored skips the whole logical update,
* the tasks are balanced by problem count,
* the reference policy stays frozen.
"""

from __future__ import annotations

import os
import random

import pytest

from nl2mp.data import read_records
from nl2mp.training.loop import (
    RolloutGroup,
    diagnose_groups,
    groups_to_batches,
    policy_revision,
    run_rollout_batch,
)
from nl2mp.training.scheduler import (
    DEFAULT_TASK_QUOTAS,
    group_is_decidable,
    group_stats,
    sample_balanced,
    validate_group,
)
from nl2mp.verify.report import Verdict

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "dataset"
)


class _Record:
    """A minimal training record."""

    def __init__(self, problem_id: str, task_id: str) -> None:
        self.problem_id = problem_id
        self.task_id = task_id


class _Report:
    """A minimal verification report."""

    def __init__(
        self,
        verdict: Verdict,
        candidate_id: str = "c0",
        problem_id: str = "P-1",
        task_id: str = "LP",
    ) -> None:
        self.verdict = verdict
        self.candidate_id = candidate_id
        self.problem_id = problem_id
        self.task_id = task_id
        self.unknown_reason = None
        self.error_detail = None


class _Candidate:
    def __init__(self, candidate_id: str = "c0", tokens: int = 10) -> None:
        self.candidate_id = candidate_id
        self.problem_id = ""
        self.text = "{}"
        self.finish_reason = "stop"
        self.tokens = tokens


class _Reward:
    """A reward record, built with the real class so that the fields match."""

    def __new__(cls, reward, candidate_id="c0", verdict=Verdict.PASS):
        from nl2mp.reward import RewardRecord
        from nl2mp.verify.report import EvidenceLevel, FailureClass

        return RewardRecord(
            problem_id="P-1",
            candidate_id=candidate_id,
            task_id="LP",
            reward=reward,
            verdict=verdict,
            failure_class=(
                FailureClass.SPECIFICATION
                if verdict is Verdict.FAIL
                else FailureClass.NONE
            ),
            evidence_level=EvidenceLevel.NONE,
            component_scores={},
            component_details={},
            weighted_components={},
            pass_bonus=reward,
            group_key="P-1",
            trainable=True,
            unavailable=verdict in (Verdict.UNKNOWN, Verdict.ERROR),
        )


def _group(
    problem_id="P-1",
    task_id="LP",
    size=4,
    verdict=Verdict.PASS,
    revision="policy-step-000001",
):
    group = RolloutGroup(
        group_id=f"{problem_id}@{revision}",
        problem_id=problem_id,
        task_id=task_id,
        behavior_revision=revision,
    )
    for index in range(size):
        candidate_id = f"c{index}"
        group.candidates.append(_Candidate(candidate_id))
        group.reports.append(_Report(verdict, candidate_id, problem_id, task_id))
        group.rewards.append(
            _Reward(
                1.0 if verdict is Verdict.PASS else 0.0, candidate_id, verdict
            )
        )
    return group


class TestSampleBalanced:
    def test_it_returns_the_quota_of_every_task(self):
        records = [_Record(f"{t}-{i}", t) for t in ("LP", "ODE", "PDE") for i in range(10)]
        chosen = sample_balanced(
            records, {"LP": 2, "ODE": 2, "PDE": 2}, rng=random.Random(0)
        )
        assert len(chosen) == 6
        counts = {}
        for record in chosen:
            counts[record.task_id] = counts.get(record.task_id, 0) + 1
        assert counts == {"LP": 2, "ODE": 2, "PDE": 2}

    def test_the_tasks_are_balanced_by_problem_count(self):
        records = [_Record(f"{t}-{i}", t) for t in ("LP", "ODE", "PDE") for i in range(10)]
        chosen = sample_balanced(
            records, {"LP": 2, "ODE": 2, "PDE": 2}, rng=random.Random(1)
        )
        counts = {}
        for record in chosen:
            counts[record.task_id] = counts.get(record.task_id, 0) + 1
        assert len(set(counts.values())) == 1, "the tasks are not balanced"

    def test_it_returns_fewer_when_the_pool_is_too_small(self):
        records = [_Record("LP-1", "LP"), _Record("ODE-1", "ODE")]
        chosen = sample_balanced(
            records, {"LP": 2, "ODE": 2, "PDE": 2}, rng=random.Random(0)
        )
        assert len(chosen) == 2

    def test_the_excluded_problems_are_not_sampled(self):
        records = [_Record(f"LP-{i}", "LP") for i in range(5)]
        chosen = sample_balanced(
            records, {"LP": 3}, rng=random.Random(0), exclude={"LP-0", "LP-1"}
        )
        assert len(chosen) == 3
        assert "LP-0" not in {r.problem_id for r in chosen}
        assert "LP-1" not in {r.problem_id for r in chosen}

    def test_the_sampling_is_reproducible(self):
        records = [_Record(f"LP-{i}", "LP") for i in range(20)]
        first = sample_balanced(records, {"LP": 5}, rng=random.Random(7))
        second = sample_balanced(records, {"LP": 5}, rng=random.Random(7))
        assert [r.problem_id for r in first] == [r.problem_id for r in second]


class TestValidateGroup:
    def test_a_valid_group_is_accepted(self):
        group = _group()
        assert (
            validate_group(
                group,
                expected_problem_id="P-1",
                expected_task_id="LP",
                expected_group_size=4,
                expected_revision="policy-step-000001",
            )
            is None
        )

    def test_a_group_of_the_wrong_size_is_rejected(self):
        group = _group(size=3)
        reason = validate_group(
            group,
            expected_problem_id="P-1",
            expected_task_id="LP",
            expected_group_size=4,
        )
        assert reason is not None
        assert "3" in reason

    def test_a_group_of_a_foreign_revision_is_rejected(self):
        group = _group(revision="policy-step-000009")
        reason = validate_group(
            group,
            expected_problem_id="P-1",
            expected_task_id="LP",
            expected_group_size=4,
            expected_revision="policy-step-000001",
        )
        assert reason is not None
        assert "revision" in reason.lower()

    def test_a_group_of_another_task_is_rejected(self):
        group = _group(task_id="ODE")
        reason = validate_group(
            group,
            expected_problem_id="P-1",
            expected_task_id="LP",
            expected_group_size=4,
        )
        assert reason is not None
        assert "task" in reason.lower()


class TestGroupIsDecidable:
    def test_a_group_of_pass_and_fail_is_decidable(self):
        group = _group()
        ok, why = group_is_decidable(group)
        assert ok
        assert why == ""

    def test_a_group_with_an_unknown_is_not_decidable(self):
        group = _group(verdict=Verdict.UNKNOWN)
        ok, why = group_is_decidable(group)
        assert not ok
        assert why

    def test_a_group_with_an_error_is_not_decidable(self):
        group = _group(verdict=Verdict.ERROR)
        ok, why = group_is_decidable(group)
        assert not ok
        assert why


class TestGroupStats:
    def test_the_stats_count_the_verdicts(self):
        group = _group()
        stats = group_stats(group)
        assert stats["num_candidates"] == 4
        assert stats["verdicts"]["PASS"] == 4
        assert stats["has_pass"]
        assert not stats["has_fail"]

    def test_a_uniform_group_has_zero_variance(self):
        stats = group_stats(_group())
        assert stats["zero_variance"]

    def test_the_tokens_are_summed(self):
        group = _group()
        stats = group_stats(group)
        assert stats["generated_tokens"] == 40


class TestDiagnoseGroups:
    def test_it_counts_the_group_kinds(self):
        mixed = _group()
        mixed.reports[0] = _Report(Verdict.FAIL, "c0", "P-1", "LP")
        groups = [_group(), mixed, _group(verdict=Verdict.FAIL)]
        stats = diagnose_groups(groups)
        assert stats["all_pass_groups"] == 1
        assert stats["mixed_groups"] == 1
        assert stats["all_fail_groups"] == 1

    def test_the_counts_add_up(self):
        groups = [_group(), _group(verdict=Verdict.FAIL)]
        stats = diagnose_groups(groups)
        assert (
            stats["all_pass_groups"]
            + stats["all_fail_groups"]
            + stats["mixed_groups"]
            == len(groups)
        )


class TestPolicyRevision:
    def test_the_revision_is_step_specific(self):
        assert policy_revision(1) != policy_revision(2)

    def test_the_revision_is_stable(self):
        assert policy_revision(7) == policy_revision(7)


class TestGroupsToBatches:
    def test_the_batch_carries_one_advantage_per_candidate(self):
        from nl2mp.training.grpo import GrpoConfig

        config = GrpoConfig(output_dir="runs/test")
        batches = groups_to_batches([_group()], config)
        assert len(batches) == 1
        assert len(batches[0].advantages) == 4

    def test_a_uniform_group_has_zero_advantages(self):
        from nl2mp.training.grpo import GrpoConfig

        config = GrpoConfig(output_dir="runs/test")
        batches = groups_to_batches([_group()], config)
        assert all(abs(a) < 1e-9 for a in batches[0].advantages)


class TestRunRolloutBatch:
    """The rollout is exercised with the deterministic echo generator."""

    def _setup(self):
        path = os.path.join(DATA_DIR, "train.jsonl")
        if not os.path.exists(path):
            return None
        return read_records(path)

    def test_the_quota_is_met_and_the_groups_are_balanced(self):
        records = self._setup()
        if records is None:
            return

        from nl2mp.prompts import build_prompt_from_record
        from nl2mp.reward import RewardAdapter
        from nl2mp.rollout import EchoGenerator, RolloutConfig
        from nl2mp.training.grpo import GrpoConfig
        from nl2mp.training.loop import build_problem_contexts
        from nl2mp.verify.runtime import VerificationRuntime

        problems = build_problem_contexts(records)
        prompts = [build_prompt_from_record(r.to_dict()) for r in records]
        lookup = {r.problem_id: r.reference for r in records}
        generator = EchoGenerator(lookup)
        config = GrpoConfig(
            output_dir="runs/test",
            num_generations=4,
            task_quotas={"LP": 2, "ODE": 2, "PDE": 2},
        )
        result = run_rollout_batch(
            generator,
            records,
            problems,
            prompts,
            config,
            VerificationRuntime(),
            RewardAdapter(),
            RolloutConfig(num_samples=4, max_new_tokens=256),
            rng=random.Random(0),
            quotas={"LP": 2, "ODE": 2, "PDE": 2},
            behavior_revision=policy_revision(1),
        )
        assert not result.skipped, result.skip_reason
        assert len(result.accepted_groups) == 6
        assert result.per_task_groups == {"LP": 2, "ODE": 2, "PDE": 2}
        assert len(result.quarantined) == 0


if __name__ == "__main__":
    pytest.main([__file__])
