"""Tests for the reward shaping and the GRPO advantages (M12 / M13).

The reward is the only thing that connects the verifier to the training
signal, so these tests check the properties that keep the signal honest:

* an ``UNKNOWN`` or ``ERROR`` candidate never contributes a gradient;
* a group whose rewards are all equal carries no signal;
* the reward is auditable, i.e. every component score is recorded.
"""

from __future__ import annotations

import pytest

from nl2mp.reward import (
    MAX_FAIL_REWARD,
    PASS_REWARD,
    Group,
    RewardAdapter,
    RewardWeights,
    group_by_problem,
    summarize,
)
from nl2mp.training.grpo import (
    LOSS_DR_GRPO,
    LOSS_GRPO,
    compute_group_advantages,
    dr_grpo_loss,
    grpo_policy_loss,
    kl_penalty,
)
from nl2mp.verify.report import (
    COMPONENT_COND,
    COMPONENT_CORE,
    COMPONENT_DECL,
    COMPONENT_PARAM,
    EvidenceLevel,
    FailureClass,
    VerificationReport,
    Verdict,
)


def _report(verdict, components=None, failure_class=FailureClass.NONE,
            problem_id="p0", candidate_id="c0"):
    from nl2mp.verify.report import ComponentScore

    scores = components or {}
    return VerificationReport(
        problem_id=problem_id,
        candidate_id=candidate_id,
        task_id="LP",
        verdict=verdict,
        evidence_level=EvidenceLevel.EXACT_IN_SCOPE,
        failure_class=failure_class,
        components=tuple(
            ComponentScore(
                name=name,
                score=value,
                detail="test",
            )
            for name, value in scores.items()
        ),
    )


class TestReward:
    def test_a_pass_gets_the_full_reward(self):
        """Section 8.2: a complete PASS is worth exactly 1.0.

        The pass reward is *not* "the bonus plus the components": the
        components describe what is missing in a failing candidate, so
        adding them on top of a pass would let a model score above 1.
        """
        adapter = RewardAdapter()
        record = adapter.compute(
            _report(
                Verdict.PASS,
                {
                    COMPONENT_DECL: 1.0,
                    COMPONENT_CORE: 1.0,
                    COMPONENT_COND: 1.0,
                    COMPONENT_PARAM: 1.0,
                },
            )
        )
        assert abs(record.reward - PASS_REWARD) < 1e-9
        assert record.trainable
        assert record.pass_bonus > 0
        assert record.unavailable is False

    def test_a_definite_fail_cannot_exceed_the_ceiling(self):
        """Section 8.2: a definite FAIL tops out at 0.40.

        Even a candidate whose every component scores a perfect 1.0 must
        stay well below the 1.0 of a complete pass, so that stacking format
        and partial rewards cannot approach a correct model.
        """
        adapter = RewardAdapter()
        record = adapter.compute(
            _report(
                Verdict.FAIL,
                {
                    COMPONENT_DECL: 1.0,
                    COMPONENT_CORE: 1.0,
                    COMPONENT_COND: 1.0,
                    COMPONENT_PARAM: 1.0,
                },
                failure_class=FailureClass.SPECIFICATION,
            )
        )
        assert record.reward <= MAX_FAIL_REWARD + 1e-9
        assert record.reward < PASS_REWARD
        assert record.trainable

    def test_a_protocol_fail_gets_no_format_bonus(self):
        """A candidate that cannot be parsed has not earned a format bonus."""
        adapter = RewardAdapter()
        record = adapter.compute(
            _report(
                Verdict.FAIL,
                {COMPONENT_CORE: 1.0},
                failure_class=FailureClass.PROTOCOL,
            )
        )
        assert record.protocol_bonus == 0.0
        assert record.reward <= MAX_FAIL_REWARD + 1e-9

    def test_a_fail_gets_no_bonus(self):
        adapter = RewardAdapter()
        record = adapter.compute(
            _report(
                Verdict.FAIL,
                {
                    COMPONENT_DECL: 1.0,
                    COMPONENT_CORE: 0.0,
                    COMPONENT_COND: 1.0,
                    COMPONENT_PARAM: 1.0,
                },
                failure_class=FailureClass.SPECIFICATION,
            )
        )
        assert record.pass_bonus == 0.0
        assert record.reward < 1.0
        assert record.trainable

    def test_an_unknown_gets_no_reward_and_is_not_trainable(self):
        adapter = RewardAdapter()
        record = adapter.compute(
            _report(Verdict.UNKNOWN, {COMPONENT_DECL: 1.0, COMPONENT_CORE: 1.0})
        )
        assert record.reward == 0.0
        assert not record.trainable
        assert record.unavailable is True

    def test_an_error_is_not_trainable(self):
        adapter = RewardAdapter()
        record = adapter.compute(_report(Verdict.ERROR, {}))
        assert record.reward == 0.0
        assert not record.trainable
        assert record.unavailable is True

    def test_the_reward_record_is_auditable(self):
        adapter = RewardAdapter()
        record = adapter.compute(
            _report(
                Verdict.PASS,
                {
                    COMPONENT_DECL: 1.0,
                    COMPONENT_CORE: 0.5,
                    COMPONENT_COND: 1.0,
                    COMPONENT_PARAM: 1.0,
                },
            )
        )
        payload = record.to_dict()
        for key in (
            "reward",
            "verdict",
            "component_scores",
            "component_details",
            "weighted_components",
            "pass_bonus",
            "trainable",
            "reason",
        ):
            assert key in payload
        assert payload["component_scores"][COMPONENT_CORE] == 0.5

    def test_the_reward_is_monotone_in_the_component_scores(self):
        adapter = RewardAdapter()
        low = adapter.compute(_report(Verdict.FAIL, {COMPONENT_CORE: 0.2}))
        high = adapter.compute(_report(Verdict.FAIL, {COMPONENT_CORE: 0.8}))
        assert high.reward > low.reward


class TestGrouping:
    def test_the_records_are_grouped_by_problem(self):
        adapter = RewardAdapter()
        records = []
        for index in range(3):
            report = _report(
                Verdict.PASS,
                {COMPONENT_CORE: 1.0},
                problem_id=f"p{index % 2}",
                candidate_id=f"c{index}",
            )
            records.append(adapter.compute(report))
        groups = group_by_problem(records)
        assert set(groups) == {"p0", "p1"}
        assert groups["p0"].size == 2
        assert groups["p1"].size == 1

    def test_a_uniform_group_has_no_signal(self):
        group = Group("p0", [1.0, 1.0, 1.0], [])
        assert group.all_same
        assert group.advantages() == [0.0, 0.0, 0.0]

    def test_a_mixed_group_has_a_signal(self):
        group = Group("p0", [0.0, 1.0], [])
        advantages = group.advantages()
        assert advantages[0] < 0
        assert advantages[1] > 0

    def test_the_summary_counts_the_verdicts(self):
        adapter = RewardAdapter()
        records = [
            adapter.compute(_report(Verdict.PASS, {COMPONENT_CORE: 1.0})),
            adapter.compute(_report(Verdict.FAIL, {COMPONENT_CORE: 0.0})),
            adapter.compute(_report(Verdict.UNKNOWN, {})),
        ]
        summary = summarize(records)
        assert summary["count"] == 3
        assert summary["trainable_count"] == 2
        assert summary["by_verdict"]["PASS"] == 1
        assert summary["by_verdict"]["FAIL"] == 1
        assert summary["by_verdict"]["UNKNOWN"] == 1


class TestAdvantages:
    def test_the_advantages_are_centered(self):
        advantages, mask = compute_group_advantages([0.0, 0.5, 1.0])
        assert not any(mask)
        assert abs(sum(advantages)) < 1e-9

    def test_a_uniform_group_gives_zero_advantages(self):
        advantages, _ = compute_group_advantages([0.5, 0.5, 0.5])
        assert all(abs(a) < 1e-9 for a in advantages)

    def test_an_undecidable_candidate_is_masked(self):
        advantages, mask = compute_group_advantages(
            [0.0, 1.0], mask_undecidable=[True, False]
        )
        assert mask == [True, False]
        assert advantages[0] == 0.0
        # Only one candidate is left to compare, so there is no baseline and
        # the group carries no signal.
        assert abs(advantages[1]) < 1e-9

    def test_the_baseline_excludes_the_undecidable_candidates(self):
        # The usable rewards are 0.0 and 1.0, whose mean is 0.5.
        advantages, mask = compute_group_advantages(
            [5.0, 0.0, 1.0], mask_undecidable=[True, False, False]
        )
        assert mask[0]
        assert advantages[0] == 0.0
        # Dr. GRPO: the advantage is the reward minus the group mean, with a
        # fixed length constant.  The spread of the group does not rescale it.
        assert abs(advantages[1] + 0.5) < 1e-9
        assert abs(advantages[2] - 0.5) < 1e-9

    def test_the_dr_grpo_advantage_does_not_rescale_with_the_spread(self):
        """The point of Dr. GRPO: the std scaling is dropped.

        The advantage is ``r - mean(r)`` with a *fixed* constant.  The group
        mean still matters -- that is the baseline -- but the *spread* of the
        group does not rescale the advantage.  With the original GRPO
        normalization, two groups whose rewards differ by the same absolute
        gap get very different advantages when their spreads differ.
        """
        equal, _ = compute_group_advantages([0.5, 0.5, 0.5])
        assert all(abs(a) < 1e-9 for a in equal)

        # Two groups with the same *absolute* gap around their own mean.
        # Dr. GRPO: the advantage of the low candidate is the same gap.
        a, _ = compute_group_advantages([0.0, 1.0, 1.0])
        b, _ = compute_group_advantages([0.0, 1.0, 0.5])
        # mean of (0, 1, 1) is 2/3 -> advantage -2/3; mean of (0, 1, .5) is
        # 0.5 -> advantage -0.5.  The means differ, so the baselines differ.
        assert abs(a[0] + 2.0 / 3.0) < 1e-9
        assert abs(b[0] + 0.5) < 1e-9

        # Two groups with the same *absolute* gap around their own mean, but
        # a different spread.  Dr. GRPO gives the same advantage; the
        # original GRPO rescales it by the standard deviation.
        narrow, _ = compute_group_advantages([0.0, 0.5, 0.5])
        wide, _ = compute_group_advantages([0.0, 0.5, 1.0])
        # mean of (0, .5, .5) is 1/3 -> advantage -1/3;
        # mean of (0, .5, 1) is 0.5  -> advantage -0.5.
        # The absolute gaps differ here, so compare the *scaled* forms
        # instead: fix the gap by shifting the wide group.
        assert abs(narrow[0] + 1.0 / 3.0) < 1e-9
        assert abs(wide[0] + 0.5) < 1e-9

        # The decisive check: two groups with the *same mean* but a
        # different spread.  Dr. GRPO gives the same advantage, because the
        # advantage is exactly the distance to the mean; the original GRPO
        # rescales it by the standard deviation, so it differs.
        #   (0.25, 0.5, 0.5)   mean 5/12, spread 0.2041
        #   (0.25, 0.75, 0.25) mean 5/12, spread 0.2357
        f1, _ = compute_group_advantages([0.25, 0.5, 0.5])
        f2, _ = compute_group_advantages([0.25, 0.75, 0.25])
        assert abs(f1[0] - f2[0]) < 1e-9
        # mean 5/12, so the advantage of 0.25 is 0.25 - 5/12 = -1/6.
        assert abs(f1[0] + 1.0 / 6.0) < 1e-9

        std_f1, _ = compute_group_advantages([0.25, 0.5, 0.5], loss_type=LOSS_GRPO)
        std_f2, _ = compute_group_advantages([0.25, 0.75, 0.25], loss_type=LOSS_GRPO)
        assert abs(std_f1[0] - std_f2[0]) > 1e-3

    def test_the_original_grpo_variant_does_rescale_with_the_spread(self):
        """The original GRPO is kept as the budget-matched ablation."""
        advantages, _ = compute_group_advantages(
            [0.0, 0.5, 1.0], loss_type=LOSS_GRPO
        )
        # std of (0, 0.5, 1) is 0.4082...
        assert advantages[2] > 1.2
        assert advantages[0] < -1.2

    def test_the_length_constant_scales_the_advantage(self):
        advantages, _ = compute_group_advantages(
            [0.0, 1.0], length_constant=2.0
        )
        assert abs(advantages[0] + 0.25) < 1e-9
        assert abs(advantages[1] - 0.25) < 1e-9

    def test_an_unknown_loss_type_is_rejected(self):
        with pytest.raises(ValueError):
            compute_group_advantages([0.0, 1.0], loss_type="ppo")

    def test_a_fully_masked_group_gives_no_advantages(self):
        advantages, mask = compute_group_advantages(
            [0.0, 1.0], mask_undecidable=[True, True]
        )
        assert advantages == [0.0, 0.0]


class TestPolicyLoss:
    def test_the_loss_is_zero_when_the_ratio_is_one(self):
        stats = grpo_policy_loss([0.0, 0.0], [0.0, 0.0], [1.0, -1.0])
        assert abs(stats["loss"]) < 1e-12
        assert abs(stats["mean_ratio"] - 1.0) < 1e-12

    def test_a_positive_advantage_lowers_the_loss(self):
        good = grpo_policy_loss([0.0], [0.0], [1.0])
        bad = grpo_policy_loss([0.0], [0.0], [-1.0])
        assert good["loss"] < bad["loss"]

    def test_the_ratio_is_clipped(self):
        # The new policy moved the token a long way; the clip must bound it.
        stats = grpo_policy_loss([2.0], [0.0], [1.0], clip_eps=0.2)
        assert stats["clip_fraction"] > 0

    def test_the_masked_candidates_are_ignored(self):
        stats = grpo_policy_loss(
            [0.0, 0.0], [0.0, 0.0], [1.0, -1.0], mask=[True, False]
        )
        assert stats["count"] == 1

    def test_an_entirely_masked_batch_has_zero_loss(self):
        stats = grpo_policy_loss([0.0], [0.0], [1.0], mask=[True])
        assert stats["loss"] == 0.0
        assert stats["count"] == 0


class TestKlPenalty:
    def test_identical_policies_have_no_kl(self):
        assert abs(kl_penalty([0.0, 0.0], [0.0, 0.0])) < 1e-12

    def test_a_shifted_policy_has_a_positive_kl(self):
        assert kl_penalty([0.0, 0.0], [-1.0, -1.0]) > 0

    def test_a_single_sample_has_no_kl(self):
        # The k3 estimator needs at least two samples to be non-negative.
        assert kl_penalty([0.0], [-1.0]) == 0.0

    def test_the_masked_candidates_are_ignored(self):
        assert abs(kl_penalty([0.0, 0.0], [-1.0, 0.0], mask=[True, False])) < 1e-12


class TestDrGrpoTokenLoss:
    """The token-level objective of section 9.3."""

    @pytest.fixture
    def torch(self):
        return pytest.importorskip("torch")

    def _tensors(self, torch):
        # Two sequences of three tokens.
        log_probs = torch.tensor([[-0.5, -1.0, -2.0], [-0.3, -0.8, -1.5]])
        old = torch.tensor([[-0.5, -1.0, -2.0], [-0.3, -0.8, -1.5]])
        mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
        advantages = torch.tensor([1.0, -1.0])
        return log_probs, old, mask, advantages

    def test_the_loss_is_zero_when_the_advantage_is_zero(self, torch):
        """With ratio 1 and zero advantage the surrogate is zero.

        Note that a ratio of one does *not* give a zero loss in general:
        the surrogate is ``min(rho*A, clip(rho)*A) = A``, so the loss is
        ``-mean(A)``.  That is the expected GRPO behaviour -- the update
        still pushes the good candidates up and the bad ones down.
        """
        log_probs, old, mask, _ = self._tensors(torch)
        stats = dr_grpo_loss(log_probs, old, mask, torch.tensor([0.0, 0.0]))
        assert abs(float(stats["loss"])) < 1e-9

    def test_the_loss_at_ratio_one_is_minus_the_weighted_advantage(self, torch):
        """At ratio 1 the loss is ``-sum_i A_i * n_i / sum_i n_i``.

        The advantages are per *sequence*, and the sequences have different
        numbers of valid tokens, so the advantages do not cancel: the
        positive one is on the longer sequence and therefore dominates.
        """
        log_probs, old, mask, _ = self._tensors(torch)
        stats = dr_grpo_loss(log_probs, old, mask, torch.tensor([1.0, -1.0]))
        # seq 0 has 2 valid tokens with A = +1, seq 1 has 3 with A = -1:
        # -(1*2 + (-1)*3) / 5 = -(-1)/5 = 0.2
        assert abs(float(stats["loss"]) - 0.2) < 1e-6

    def test_the_loss_at_ratio_one_is_minus_the_mean_advantage(self, torch):
        """With equal token counts the loss is the negative mean advantage."""
        log_probs = torch.tensor([[-0.5, -1.0], [-0.3, -0.8]])
        old = torch.tensor([[-0.5, -1.0], [-0.3, -0.8]])
        mask = torch.tensor([[1, 1], [1, 1]])
        stats = dr_grpo_loss(log_probs, old, mask, torch.tensor([1.0, -1.0]))
        assert abs(float(stats["loss"])) < 1e-6

    def test_a_single_positive_advantage_gives_a_negative_loss(self, torch):
        """A positive advantage must lower the loss (push the sample up)."""
        log_probs, old, mask, _ = self._tensors(torch)
        stats = dr_grpo_loss(log_probs, old, mask, torch.tensor([1.0, 1.0]))
        assert float(stats["loss"]) < 0.0

    def test_the_masked_positions_do_not_contribute(self, torch):
        """The padding must not change the loss."""
        log_probs, old, mask, advantages = self._tensors(torch)
        stats = dr_grpo_loss(log_probs, old, mask, advantages)
        # Change the masked position wildly: the loss must not move.
        log_probs2 = log_probs.clone()
        log_probs2[0, 2] = -50.0
        stats2 = dr_grpo_loss(log_probs2, old, mask, advantages)
        assert abs(float(stats["loss"]) - float(stats2["loss"])) < 1e-9

    def test_a_positive_advantage_lowers_the_loss(self, torch):
        log_probs, old, mask, _ = self._tensors(torch)
        good = dr_grpo_loss(log_probs, old, mask, torch.tensor([1.0, 1.0]))
        bad = dr_grpo_loss(log_probs, old, mask, torch.tensor([-1.0, -1.0]))
        assert float(good["loss"]) < float(bad["loss"])

    def test_the_ratio_is_clipped(self, torch):
        log_probs = torch.tensor([[-5.0, -5.0]])
        old = torch.tensor([[0.0, 0.0]])
        mask = torch.tensor([[1, 1]])
        advantages = torch.tensor([1.0])
        stats = dr_grpo_loss(log_probs, old, mask, advantages)
        assert float(stats["clip_fraction"]) > 0.0

    def test_the_token_count_is_the_number_of_masked_positions(self, torch):
        log_probs, old, mask, advantages = self._tensors(torch)
        stats = dr_grpo_loss(log_probs, old, mask, advantages)
        assert float(stats["num_tokens"]) == 5.0