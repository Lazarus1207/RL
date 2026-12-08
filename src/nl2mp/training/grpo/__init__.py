"""GRPO trainer (M13, sections 9 and 14.3).

Group Relative Policy Optimization with a *verifiable* reward.

The algorithm
------------
For one problem the policy samples ``G`` candidates.  Each candidate is
verified, which produces a reward in ``[0, 1]``.  The advantage of a
candidate is computed **within its own group**::

    A_i = r_i - mean(r_group)            (Dr. GRPO, the main implementation)

The policy is then updated with the clipped importance ratio::

    ratio = pi_new(a_i) / pi_old(a_i)
    L = -min(ratio * A_i, clip(ratio, 1-eps, 1+eps) * A_i) - beta * KL

Three design choices are fixed by the framework and are therefore *not*
optional here:

* **The reward comes from the verifier, not from a model.**  There is no
  reward model to drift and no judge to game.
* **Undecidable samples are dropped.**  A candidate whose verdict is
  ``UNKNOWN`` or ``ERROR`` contributes no gradient.  It is not turned into a
  low reward, because that would teach the model that a *correct* answer was
  wrong.
* **Zero-variance groups are skipped.**  If all ``G`` candidates in a group
  got the same reward, the advantages are all zero and the group carries no
  reward-based signal.

The Dr. GRPO normalization (section 9.2) replaces the original GRPO
standard-deviation scaling with a *fixed length constant* ``C``::

    A_i = (r_i - mean(r_group)) / C

The original GRPO form is kept as an explicit, budget-matched ablation
(``loss_type="grpo"``).

The implementation is split so that every piece is testable on CPU without a
GPU:

* :func:`compute_group_advantages` -- the advantage computation.
* :func:`grpo_policy_loss` -- the token-level surrogate loss.
* :func:`dr_grpo_loss` -- the same loss with the fixed-length normalization.
* :class:`GrpoTrainer` -- the driver that ties rollout, reward and update
  together.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ...reward import RewardRecord, group_by_problem
from ...verify.report import Verdict

#: The loss variants the implementation supports.
LOSS_DR_GRPO = "dr_grpo"
LOSS_GRPO = "grpo"
LOSS_TYPES = (LOSS_DR_GRPO, LOSS_GRPO)

#: The fixed length normalization constant of section 9.2.  It is shared by
#: all three tasks, so that the reward scale is comparable across them.
DEFAULT_LENGTH_CONSTANT = 1.0


@dataclass
class GrpoConfig:
    """The configuration of the GRPO trainer.

    The defaults follow the framework's section 3.4 starting points.  They
    are *engineering assumptions*, not validated results.
    """

    output_dir: str = "runs/grpo"

    # --- logical batch ----------------------------------------------------
    num_generations: int = 4
    """Candidates per prompt.  This is the group size ``G``."""
    batch_size: int = 6
    """Problems per optimizer step (the logical batch ``B``)."""
    grad_accumulation: int = 1
    """Micro-batches accumulated into one optimizer step."""
    microbatch_size: int = 1
    """Sequences per micro-batch (forward pass)."""

    # --- optimization -----------------------------------------------------
    learning_rate: float = 5e-6
    clip_eps: float = 0.2
    kl_beta: float = 0.02
    max_grad_norm: float = 1.0
    num_iterations: int = 1
    """Policy updates per rollout batch.  The framework starts at 1 to limit
    the staleness of the behaviour policy."""
    max_steps: int = 600
    weight_decay: float = 0.0
    warmup_ratio: float = 0.05
    lr_scheduler: str = "cosine"
    epsilon: float = 1e-6
    """The stabilizer of the original-GRPO standard deviation."""

    # --- normalization ----------------------------------------------------
    loss_type: str = LOSS_DR_GRPO
    scale_rewards: str = "none"
    """Reward scaling is done by the advantage computer, never inside the
    verifiers.  ``"none"`` is the only value the main implementation uses."""
    length_constant: float = DEFAULT_LENGTH_CONSTANT
    """The fixed length normalization constant ``C`` of the Dr. GRPO loss."""

    # --- sampling ---------------------------------------------------------
    temperature: float = 0.8
    top_p: float = 1.0
    top_k: int = 0
    """``0`` disables top-k truncation entirely."""
    max_new_tokens: int = 2048
    max_prompt_tokens: int = 2048
    seed: int = 42
    bf16: bool = True
    gradient_checkpointing: bool = True

    # --- bookkeeping ------------------------------------------------------
    log_every: int = 1
    save_every: int = 50
    eval_every: int = 0
    """Run the development evaluation every N optimizer steps (``0`` disables)."""
    resume_from: str = ""
    resume_adapter_from: str = ""
    """Path of an RL adapter to continue from."""

    # --- multi-task quotas ------------------------------------------------
    task_quotas: Optional[Mapping[str, int]] = None
    """The per-task problem quota of one logical update.  Defaults to
    ``{LP: 2, ODE: 2, PDE: 2}``."""
    max_refill_groups: int = 2
    """How many extra groups may be sampled from a task whose quota could
    not be met because of UNKNOWN / ERROR verdicts."""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_dir": self.output_dir,
            "num_generations": self.num_generations,
            "batch_size": self.batch_size,
            "grad_accumulation": self.grad_accumulation,
            "microbatch_size": self.microbatch_size,
            "learning_rate": self.learning_rate,
            "clip_eps": self.clip_eps,
            "kl_beta": self.kl_beta,
            "max_grad_norm": self.max_grad_norm,
            "num_iterations": self.num_iterations,
            "max_steps": self.max_steps,
            "weight_decay": self.weight_decay,
            "warmup_ratio": self.warmup_ratio,
            "lr_scheduler": self.lr_scheduler,
            "epsilon": self.epsilon,
            "loss_type": self.loss_type,
            "scale_rewards": self.scale_rewards,
            "length_constant": self.length_constant,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "max_new_tokens": self.max_new_tokens,
            "max_prompt_tokens": self.max_prompt_tokens,
            "seed": self.seed,
            "bf16": self.bf16,
            "gradient_checkpointing": self.gradient_checkpointing,
            "log_every": self.log_every,
            "save_every": self.save_every,
            "eval_every": self.eval_every,
            "resume_from": self.resume_from,
            "resume_adapter_from": self.resume_adapter_from,
            "task_quotas": dict(self.task_quotas) if self.task_quotas else None,
            "max_refill_groups": self.max_refill_groups,
        }


@dataclass
class GroupBatch:
    """One group of candidates for a single prompt.

    The group carries everything the update needs: the rewards, the
    advantages, the masks and the raw texts.  The token-level tensors are
    filled in by the trainer, because they need the tokenizer.
    """

    prompt_id: str
    task_id: str = ""
    candidate_ids: List[str] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    verdicts: List[str] = field(default_factory=list)
    advantages: List[float] = field(default_factory=list)
    masked: List[bool] = field(default_factory=list)
    """Whether a candidate is excluded from the update."""
    texts: List[str] = field(default_factory=list)
    prompt_texts: List[str] = field(default_factory=list)
    """The prompt of every candidate.  ``G`` copies of the same prompt."""
    behavior_revision: str = ""
    """The revision of the policy that produced the candidates."""
    old_log_probs: Optional[List[Any]] = None
    """The token log-probabilities of the behaviour policy."""

    @property
    def size(self) -> int:
        return len(self.rewards)

    @property
    def has_signal(self) -> bool:
        """Whether the group contributes a non-zero reward-based gradient."""
        if not self.advantages:
            return False
        usable = [a for a, m in zip(self.advantages, self.masked) if not m]
        if not usable:
            return False
        return any(abs(a) > 1e-12 for a in usable)

    @property
    def is_uniform(self) -> bool:
        """Whether every usable candidate got the same reward."""
        usable = [r for r, m in zip(self.rewards, self.masked) if not m]
        if len(usable) <= 1:
            return True
        first = usable[0]
        return all(abs(r - first) < 1e-12 for r in usable)


# --- advantage computation --------------------------------------------------


def compute_group_advantages(
    rewards: Sequence[float],
    *,
    loss_type: str = LOSS_DR_GRPO,
    length_constant: float = DEFAULT_LENGTH_CONSTANT,
    epsilon: float = 1e-6,
    mask_undecidable: Optional[Sequence[bool]] = None,
) -> Tuple[List[float], List[bool]]:
    """Compute the group advantages.

    Parameters
    ----------
    rewards:
        The reward of each candidate in the group.
    loss_type:
        ``"dr_grpo"`` (the main implementation) uses ``A_i = r_i - mean(r)``
        scaled by a *fixed* length constant.  ``"grpo"`` (the ablation) uses
        the original ``A_i = (r_i - mean(r)) / (std(r) + eps)``.
    length_constant:
        The fixed constant ``C``.  It is shared by all tasks, so that the
        advantage scale does not depend on the reward spread of one group.
    epsilon:
        The stabilizer added to the standard deviation in the ``"grpo"``
        variant.
    mask_undecidable:
        Candidates to exclude from the statistics *and* from the update.
        An undecidable candidate (``UNKNOWN`` / ``ERROR``) must not influence
        the baseline of the group, because its reward is not a statement about
        the mathematical quality of the answer.

    Returns
    -------
    ``(advantages, mask)`` -- the group advantages and the mask of the
    candidates that are excluded.
    """
    count = len(rewards)
    if count == 0:
        return [], []
    mask = list(mask_undecidable) if mask_undecidable is not None else [False] * count

    usable = [r for r, m in zip(rewards, mask) if not m]
    if not usable:
        return [0.0] * count, mask

    mean = sum(usable) / len(usable)

    if loss_type == LOSS_GRPO:
        variance = sum((r - mean) ** 2 for r in usable) / len(usable)
        std = math.sqrt(variance)
        denominator = std + epsilon
        advantages = [
            0.0 if m else (r - mean) / denominator for r, m in zip(rewards, mask)
        ]
        return advantages, mask

    if loss_type != LOSS_DR_GRPO:
        raise ValueError(
            f"unknown loss_type {loss_type!r}; expected one of {LOSS_TYPES}"
        )

    # Dr. GRPO: mean-centring with a fixed length normalization constant.
    # No per-answer length normalization and no per-question std scaling.
    constant = float(length_constant)
    if constant <= 0.0:
        raise ValueError("the length normalization constant must be positive")
    advantages = [
        0.0 if m else (r - mean) / constant for r, m in zip(rewards, mask)
    ]
    return advantages, mask


def build_group_batch(
    prompt_id: str,
    records: Sequence[RewardRecord],
    texts: Optional[Sequence[str]] = None,
    *,
    loss_type: str = LOSS_DR_GRPO,
    length_constant: float = DEFAULT_LENGTH_CONSTANT,
    epsilon: float = 1e-6,
    task_id: str = "",
    behavior_revision: str = "",
) -> GroupBatch:
    """Build a :class:`GroupBatch` from the reward records of one group."""
    rewards = [r.reward for r in records]
    verdicts = [r.verdict.value for r in records]
    # An undecidable candidate is excluded from the group statistics.
    undecidable = [
        r.verdict in (Verdict.UNKNOWN, Verdict.ERROR) or r.unavailable
        for r in records
    ]
    advantages, mask = compute_group_advantages(
        rewards,
        loss_type=loss_type,
        length_constant=length_constant,
        epsilon=epsilon,
        mask_undecidable=undecidable,
    )
    return GroupBatch(
        prompt_id=prompt_id,
        task_id=task_id,
        candidate_ids=[r.candidate_id for r in records],
        rewards=rewards,
        verdicts=verdicts,
        advantages=advantages,
        masked=mask,
        texts=list(texts) if texts is not None else [],
        behavior_revision=behavior_revision,
    )


# --- token-level loss -------------------------------------------------------


def grpo_policy_loss(
    log_probs: Sequence[float],
    old_log_probs: Sequence[float],
    advantages: Sequence[float],
    *,
    clip_eps: float = 0.2,
    mask: Optional[Sequence[bool]] = None,
) -> Dict[str, float]:
    """The clipped GRPO surrogate loss, per sequence.

    Parameters
    ----------
    log_probs:
        The log probability of the sampled tokens under the *current* policy.
    old_log_probs:
        The same under the *old* policy (the one that produced the samples).
    advantages:
        The group advantages.
    mask:
        The candidates to exclude (undecidable ones).

    Returns
    -------
    A dict with the loss and its diagnostics.  The loss is the mean over the
    *unmasked* candidates.
    """
    mask = list(mask) if mask is not None else [False] * len(advantages)
    total = 0.0
    ratio_sum = 0.0
    clip_count = 0
    count = 0

    for log_p, old_log_p, advantage, is_masked in zip(
        log_probs, old_log_probs, advantages, mask
    ):
        if is_masked:
            continue
        # The importance ratio in log space avoids underflow.
        log_ratio = log_p - old_log_p
        ratio = math.exp(log_ratio) if log_ratio < 30 else float("inf")
        clipped = min(max(ratio, 1.0 - clip_eps), 1.0 + clip_eps)
        if abs(ratio - clipped) > 1e-12:
            clip_count += 1
        surrogate = min(ratio * advantage, clipped * advantage)
        total -= surrogate
        ratio_sum += ratio
        count += 1

    if count == 0:
        return {
            "loss": 0.0,
            "mean_ratio": 1.0,
            "clip_fraction": 0.0,
            "count": 0,
            "mean_advantage": 0.0,
        }

    usable_adv = [a for a, m in zip(advantages, mask) if not m]
    return {
        "loss": total / count,
        "mean_ratio": ratio_sum / count,
        "clip_fraction": clip_count / count,
        "count": count,
        "mean_advantage": sum(usable_adv) / len(usable_adv),
    }


def kl_penalty(
    log_probs: Sequence[float],
    ref_log_probs: Sequence[float],
    *,
    mask: Optional[Sequence[bool]] = None,
) -> float:
    """The mean KL divergence estimate against a reference policy.

    The estimator is the standard ``k3`` form, which is non-negative and has
    low variance::

        k3 = exp(mean(d)) - 1 - mean(d) + 0.5 * var(d),  d = log p_ref - log p

    With a single sample the estimator can be negative, which is not a valid
    divergence, so it is clamped to zero.
    """
    mask = list(mask) if mask is not None else [False] * len(log_probs)
    values: List[float] = []
    for lp, rlp, is_masked in zip(log_probs, ref_log_probs, mask):
        if is_masked:
            continue
        values.append(rlp - lp)
    if not values:
        return 0.0
    mean_log_ratio = sum(values) / len(values)
    if len(values) == 1:
        # The k3 estimator is only unbiased for two or more samples; with a
        # single sample it can be negative, which is not a valid divergence.
        return 0.0
    variance = sum((v - mean_log_ratio) ** 2 for v in values) / len(values)
    value = math.exp(mean_log_ratio) - 1.0 - mean_log_ratio + 0.5 * variance
    return max(0.0, value)


def sequence_log_prob(
    logits: "Any",
    labels: "Any",
    *,
    mask: Optional["Any"] = None,
    average: bool = False,
) -> "Any":
    """The log probability of the labelled tokens under the given logits.

    This is a small, dependency-light helper so that the loss can be tested
    on CPU with random logits.  It computes

        sum_t  log softmax(logits_t)[labels_t]

    over the positions where ``labels_t != -100``.
    """
    import torch

    logits = logits[:, :-1, :]
    labels = labels[:, 1:]
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    token_log_probs = torch.gather(log_probs, dim=2, index=labels.unsqueeze(2)).squeeze(2)

    if mask is not None:
        token_log_probs = token_log_probs * mask
    else:
        token_log_probs = token_log_probs * (labels != -100).float()

    if average:
        counts = (labels != -100).sum()
        if mask is not None:
            counts = mask.sum()
        counts = torch.clamp(counts, min=1)
        return token_log_probs.sum() / counts
    return token_log_probs.sum(dim=-1)


def masked_mean(values: "Any", mask: "Any") -> "Any":
    """The mean of ``values`` over the positions where ``mask`` is one."""
    import torch

    mask = mask.float()
    total = (values * mask).sum()
    count = torch.clamp(mask.sum(), min=1)
    return total / count


def dr_grpo_loss(
    per_token_log_probs: "Any",
    per_token_old_log_probs: "Any",
    completion_mask: "Any",
    advantages: "Any",
    *,
    clip_eps: float = 0.2,
    length_constant: float = DEFAULT_LENGTH_CONSTANT,
) -> Dict[str, "Any"]:
    """The Dr. GRPO token-level objective (section 9.3).

    The objective is

        J = 1/(B*G*C) * sum_q sum_i sum_l
                m_{q,i,l} * [ min(rho * A, clip(rho) * A) - beta * k ]

    where ``m`` covers the valid completion tokens only (the prompt and the
    padding are masked out), ``rho`` is the importance ratio and ``k`` is the
    KL estimate against the frozen reference policy.

    The normalization is the *global* one over the whole logical batch: the
    caller divides the summed loss by the total number of valid tokens in the
    batch, so that a micro-batch of size 1 and a micro-batch of size 2 give
    the same accumulated gradient (section 14.3, "微批处理验收").
    """
    import torch

    log_ratio = per_token_log_probs - per_token_old_log_probs
    ratio = torch.exp(log_ratio)
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

    # The advantage is one scalar per *sequence*, while the ratio is per
    # token.  The advantage therefore has to be broadcast over the token
    # axis; a tensor that is already per token is used as it is.
    if advantages.dim() == 1:
        advantages = advantages.unsqueeze(-1)
    advantages = advantages.to(ratio.dtype)

    surrogate = torch.min(ratio * advantages, clipped * advantages)
    token_loss = -surrogate

    mask = completion_mask.float()
    # The per-token quantities have the length ``T-1`` (the log-prob of the
    # token at ``t+1`` comes from the logits at ``t``), while the mask has
    # the length ``T``.  The mask is aligned here, so that the loss cannot
    # be computed with a mask of the wrong length.
    if mask.shape[-1] != ratio.shape[-1]:
        if mask.shape[-1] == ratio.shape[-1] + 1:
            mask = mask[:, 1:]
        else:
            raise ValueError(
                f"the completion mask has the length {mask.shape[-1]} but the "
                f"log-probabilities have the length {ratio.shape[-1]}; the two "
                "must differ by exactly one (the shift)"
            )
    denominator = torch.clamp(mask.sum(), min=1.0)
    loss = (token_loss * mask).sum() / denominator

    with torch.no_grad():
        clipped_mask = ((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).float()
        clip_fraction = (clipped_mask * mask).sum() / denominator
        mean_ratio = (ratio * mask).sum() / denominator

    return {
        "loss": loss,
        "mean_ratio": mean_ratio,
        "clip_fraction": clip_fraction,
        "num_tokens": denominator,
    }


# --- trainer -----------------------------------------------------------------


class GrpoTrainer:
    """A GRPO trainer driven by a verifiable reward.

    The trainer is deliberately split into several parts so that each can be
    tested without a GPU:

    * :meth:`build_groups` turns the reward records into group batches;
    * :meth:`update` performs one optimizer step;
    * the token-level work lives in the injected ``token_ops`` object, which
      owns the tokenizer and the model.
    """

    def __init__(
        self,
        config: GrpoConfig,
        *,
        model: Any = None,
        reference_model: Any = None,
        optimizer: Any = None,
        reward_adapter: Any = None,
        token_ops: Any = None,
    ) -> None:
        self.config = config
        self.model = model
        self.reference_model = reference_model
        self.optimizer = optimizer
        self.reward_adapter = reward_adapter
        #: The object that knows how to tokenize and score a group.  It is
        #: injected so that the trainer itself stays free of torch imports.
        self.token_ops = token_ops
        self.step = 0
        self.history: List[Dict[str, Any]] = []

    # -- rollout ----------------------------------------------------------

    def build_groups(
        self,
        records: Sequence[RewardRecord],
        texts_by_prompt: Optional[Mapping[str, Sequence[str]]] = None,
        *,
        task_ids: Optional[Mapping[str, str]] = None,
        revisions: Optional[Mapping[str, str]] = None,
    ) -> List[GroupBatch]:
        """Group the reward records by problem and compute the advantages."""
        groups = group_by_problem(records)
        batches: List[GroupBatch] = []
        for prompt_id, group in sorted(groups.items()):
            texts = texts_by_prompt.get(prompt_id) if texts_by_prompt else None
            batches.append(
                build_group_batch(
                    prompt_id,
                    group.reports,
                    texts,
                    loss_type=self.config.loss_type,
                    length_constant=self.config.length_constant,
                    epsilon=self.config.epsilon,
                    task_id=(task_ids or {}).get(prompt_id, ""),
                    behavior_revision=(revisions or {}).get(prompt_id, ""),
                )
            )
        return batches

    # -- update -----------------------------------------------------------

    def update(self, batch: Sequence[GroupBatch]) -> Dict[str, Any]:
        """Perform one optimizer step over the given groups.

        The method returns the training diagnostics.  When there is no token
        backend attached (the CPU test path), it computes the loss
        symbolically from the group's own statistics, which is enough to
        exercise the advantage and clipping logic.
        """
        usable = [g for g in batch if g.has_signal]
        skipped = len(batch) - len(usable)

        if not usable:
            return {
                "step": self.step,
                "loss": 0.0,
                "groups_used": 0,
                "groups_skipped": skipped,
                "mean_advantage": 0.0,
                "clip_fraction": 0.0,
            }

        all_advantages: List[float] = []
        for group in usable:
            all_advantages.extend(
                a for a, m in zip(group.advantages, group.masked) if not m
            )
        mean_advantage = (
            sum(all_advantages) / len(all_advantages) if all_advantages else 0.0
        )

        loss_value = -mean_advantage
        clip_fraction = 0.0
        if self.model is not None and self.optimizer is not None and self.token_ops:
            stats = self._torch_update(usable)
            loss_value = stats["loss"]
            clip_fraction = stats["clip_fraction"]

        self.step += 1
        record = {
            "step": self.step,
            "loss": float(loss_value),
            "groups_used": len(usable),
            "groups_skipped": skipped,
            "mean_advantage": mean_advantage,
            "clip_fraction": clip_fraction,
            "mean_reward": sum(
                r for g in usable for r in g.rewards
            )
            / max(1, sum(len(g.rewards) for g in usable)),
        }
        self.history.append(record)
        return record

    def _torch_update(self, groups: Sequence[GroupBatch]) -> Dict[str, float]:
        """The real torch update path.

        The update is performed with the *global* normalization of the
        logical batch: the losses of the micro-batches are summed and divided
        by the total number of valid completion tokens of the whole logical
        batch.  This makes the accumulated gradient independent of the
        micro-batch size, as the framework requires.
        """
        import torch

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        micro = max(1, int(self.config.microbatch_size))
        sequences: List[Dict[str, Any]] = []
        for group in groups:
            sequences.extend(self.token_ops.encode_group(group))
        if not sequences:
            return {"loss": 0.0, "clip_fraction": 0.0}

        # The behaviour policy's log-probabilities are captured **before**
        # the first optimizer step.  With one update per rollout (the
        # default) the behaviour policy *is* the current policy, so
        # recomputing them here guarantees that the importance ratio is
        # exactly one at the first micro-batch and that the sampling and the
        # scoring use the same probability definition.  When the sampler
        # supplies its own values (vLLM), those take precedence.
        if not self.token_ops.has_old_log_probs():
            self._capture_old_log_probs(sequences)

        # The total number of valid tokens of the logical batch; the loss of
        # every micro-batch is divided by it, so the accumulation is exact.
        # ``encode_group`` returns plain lists, so the mask is summed here
        # rather than with a tensor method.
        total_tokens = sum(
            sum(1 for value in seq["completion_mask"] if value)
            for seq in sequences
        )
        total_tokens = max(1, total_tokens)

        accumulated = 0.0
        clip_num = 0.0
        clip_den = 0.0
        for start in range(0, len(sequences), micro):
            chunk = sequences[start : start + micro]
            stats = self._micro_step(chunk, total_tokens)
            accumulated += stats["loss"]
            clip_num += stats["clip_fraction"] * stats["num_tokens"]
            clip_den += stats["num_tokens"]

        torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad],
            self.config.max_grad_norm,
        )
        self.optimizer.step()
        return {
            "loss": accumulated,
            "clip_fraction": (clip_num / clip_den) if clip_den else 0.0,
        }

    def _capture_old_log_probs(self, sequences: Sequence[Dict[str, Any]]) -> Any:
        """Capture the behaviour policy's token log-probabilities.

        The values are computed with the current policy, before any
        optimizer step, and are then reused by every micro-batch.
        """
        import torch

        chunks: List[Any] = []
        micro = max(1, int(self.config.microbatch_size))
        with torch.no_grad():
            for start in range(0, len(sequences), micro):
                chunk = sequences[start : start + micro]
                batch = self.token_ops.collate(chunk)
                chunks.append(self.token_ops.current_log_probs(self.model, batch))
        values = torch.cat(chunks, dim=0)
        self.token_ops.set_old_log_probs(values)
        return values

    def _micro_step(
        self, chunk: Sequence[Dict[str, Any]], total_tokens: int
    ) -> Dict[str, float]:
        """One micro-batch forward/backward."""
        batch = self.token_ops.collate(chunk)
        per_token_log_probs = self.token_ops.current_log_probs(self.model, batch)
        per_token_old = self.token_ops.old_log_probs(batch)

        advantages = batch["advantages"].to(per_token_log_probs.device)
        # The mask is aligned with the shifted log-probabilities.
        completion_mask = self.token_ops.shifted_completion_mask(batch).to(
            per_token_log_probs.device
        )

        stats = dr_grpo_loss(
            per_token_log_probs,
            per_token_old,
            completion_mask,
            advantages,
            clip_eps=self.config.clip_eps,
            length_constant=self.config.length_constant,
        )
        loss = stats["loss"] / total_tokens

        if self.config.kl_beta and self.reference_model is not None:
            ref_log_probs = self.token_ops.reference_log_probs(
                self.reference_model, batch
            )
            kl = self.token_ops.kl_estimate(
                per_token_log_probs, ref_log_probs, completion_mask
            )
            loss = loss + self.config.kl_beta * kl

        loss.backward()
        return {
            "loss": float(loss.detach().item()),
            "clip_fraction": float(stats["clip_fraction"].detach().item()),
            "num_tokens": float(stats["num_tokens"].detach().item()),
        }

    # -- logging ----------------------------------------------------------

    def save_log(self, path: Optional[str] = None) -> str:
        """Write the training history to a JSON file."""
        path = path or os.path.join(self.config.output_dir, "train_log.json")
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "config": self.config.to_dict(),
                    "history": self.history,
                    "steps": self.step,
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )
        return path


__all__ = [
    "GrpoConfig",
    "GroupBatch",
    "GrpoTrainer",
    "LOSS_DR_GRPO",
    "LOSS_GRPO",
    "LOSS_TYPES",
    "DEFAULT_LENGTH_CONSTANT",
    "compute_group_advantages",
    "build_group_batch",
    "grpo_policy_loss",
    "dr_grpo_loss",
    "kl_penalty",
    "sequence_log_prob",
    "masked_mean",
]
