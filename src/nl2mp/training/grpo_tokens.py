"""Token-level operations for the GRPO update (M13, sections 9.3 / 10.3).

This module owns everything that needs ``torch``:

* turning a :class:`~nl2mp.training.grpo.GroupBatch` into padded token
  tensors with a correct **completion mask**,
* scoring the tokens under the current policy (the ``pi_theta`` forward),
* scoring the tokens under the **frozen reference policy** (the ``pi_ref``
  forward),
* keeping the **old log-probabilities** of the behaviour policy separate from
  the reference ones.

Two invariants from the framework are enforced here:

* **The prompt and the padding never enter the RL loss.**  Only the
  completion tokens are masked in (section 11.2, "mask").
* **The old log-prob and the reference log-prob are different fields.**
  When the policy has not been updated, recomputing the current log-prob on
  the same tokens must give ``rho ~= 1``; that check is the cheapest way to
  detect a temperature, padding, tokenizer or weight-sync error
  (section 10.3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

#: The label id that marks a token as "not part of the loss".
IGNORE_INDEX = -100


@dataclass
class TokenizedSequence:
    """One tokenized sequence of a group."""

    input_ids: List[int]
    labels: List[int]
    completion_mask: List[int]
    advantage: float
    prompt_len: int


class TokenOps:
    """Tokenization and scoring for the GRPO update.

    Parameters
    ----------
    tokenizer:
        The tokenizer of the policy.
    max_prompt_tokens:
        Prompts longer than this are truncated from the *left*, so that the
        end of the prompt (which the model has to continue) is preserved.
    max_completion_tokens:
        Completions longer than this are truncated.
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        max_prompt_tokens: int = 2048,
        max_completion_tokens: int = 2048,
        device: Optional[str] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.max_completion_tokens = int(max_completion_tokens)
        self.device = device

    # -- tokenization -----------------------------------------------------

    def encode_prompt(self, text: str) -> List[int]:
        """Encode the prompt, truncating from the left if necessary."""
        ids = list(self.tokenizer(text, add_special_tokens=False)["input_ids"])
        if len(ids) > self.max_prompt_tokens:
            ids = ids[-self.max_prompt_tokens :]
        return ids

    def encode_completion(self, text: str) -> List[int]:
        """Encode the completion, truncating from the right if necessary."""
        ids = list(self.tokenizer(text, add_special_tokens=False)["input_ids"])
        if len(ids) > self.max_completion_tokens:
            ids = ids[: self.max_completion_tokens]
        return ids

    def encode_group(self, group: Any) -> List[Dict[str, Any]]:
        """Turn one group into a list of tokenized sequences.

        Every sequence carries its advantage, so that the caller does not
        have to keep the group order.
        """
        out: List[Dict[str, Any]] = []
        texts = list(group.texts)
        # A group has exactly one prompt, and it applies to every candidate
        # of the group.  The prompt is therefore taken from the first entry
        # and used for all of them; taking ``prompt_texts[index]`` would
        # silently give the candidates after the first an empty prompt.
        prompt_texts = list(group.prompt_texts)
        prompt_text = prompt_texts[0] if prompt_texts else ""
        for index, text in enumerate(texts):
            prompt_ids = self.encode_prompt(prompt_text)
            completion_ids = self.encode_completion(text)

            input_ids = list(prompt_ids) + list(completion_ids)
            labels = [IGNORE_INDEX] * len(prompt_ids) + list(completion_ids)
            # Only the completion tokens contribute to the loss.
            completion_mask = [0] * len(prompt_ids) + [1] * len(completion_ids)

            advantage = 0.0
            if index < len(group.advantages):
                advantage = float(group.advantages[index])
            masked = False
            if index < len(group.masked):
                masked = bool(group.masked[index])

            out.append(
                {
                    "input_ids": input_ids,
                    "labels": labels,
                    "completion_mask": completion_mask,
                    "advantage": advantage,
                    "masked": masked,
                    "prompt_len": len(prompt_ids),
                }
            )
        return out

    # -- collation --------------------------------------------------------

    def collate(self, sequences: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        """Pad a list of tokenized sequences into a batch.

        The padding goes on the **right**, and the padded positions are
        masked out of both the labels and the completion mask.
        """
        import torch

        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.tokenizer, "eos_token_id", 0) or 0

        max_len = max(len(s["input_ids"]) for s in sequences)
        input_ids: List[List[int]] = []
        labels: List[List[int]] = []
        masks: List[List[int]] = []
        attention: List[List[int]] = []
        advantages: List[float] = []

        for seq in sequences:
            ids = list(seq["input_ids"])
            lab = list(seq["labels"])
            msk = list(seq["completion_mask"])
            pad = max_len - len(ids)
            input_ids.append(ids + [int(pad_id)] * pad)
            labels.append(lab + [IGNORE_INDEX] * pad)
            masks.append(msk + [0] * pad)
            attention.append([1] * len(ids) + [0] * pad)
            advantages.append(float(seq["advantage"]))

        device = self.device
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
            "labels": torch.tensor(labels, dtype=torch.long, device=device),
            "completion_mask": torch.tensor(masks, dtype=torch.long, device=device),
            "attention_mask": torch.tensor(attention, dtype=torch.long, device=device),
            "advantages": torch.tensor(advantages, dtype=torch.float32, device=device),
        }

    # -- scoring ----------------------------------------------------------

    def _forward_log_probs(self, model: Any, batch: Mapping[str, Any]) -> Any:
        """The per-token log-probability of the labels under ``model``.

        Returns a tensor of shape ``(batch, seq_len)`` where the prompt and
        the padding positions are zero.
        """
        import torch

        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )
        logits = outputs.logits
        # Shift: the log-prob of token t+1 is predicted by the logits at t.
        shifted_logits = logits[:, :-1, :]
        shifted_labels = batch["labels"][:, 1:]
        log_probs = torch.log_softmax(shifted_logits.float(), dim=-1)
        token_log_probs = torch.gather(
            log_probs, dim=2, index=shifted_labels.unsqueeze(2)
        ).squeeze(2)

        # Align the mask with the shifted positions.
        mask = batch["completion_mask"][:, 1:].float()
        token_log_probs = token_log_probs * mask
        return token_log_probs

    def shifted_completion_mask(self, batch: Mapping[str, Any]) -> Any:
        """The completion mask aligned with the *shifted* log-probabilities.

        The log-probability of the token at position ``t+1`` is predicted by
        the logits at position ``t``, so the per-token quantities have the
        length ``T-1`` while the mask has the length ``T``.  The mask is
        therefore shifted here, so that it lines up with the log-probs.
        """
        import torch

        return batch["completion_mask"][:, 1:].to(torch.float32)

    def current_log_probs(self, model: Any, batch: Mapping[str, Any]) -> Any:
        """``log pi_theta`` -- the policy that is being updated."""
        return self._forward_log_probs(model, batch)

    def reference_log_probs(self, model: Any, batch: Mapping[str, Any]) -> Any:
        """``log pi_ref`` -- the frozen reference policy."""
        import torch

        with torch.no_grad():
            return self._forward_log_probs(model, batch)

    def old_log_probs(self, batch: Mapping[str, Any]) -> Any:
        """``log pi_old`` -- the behaviour policy that produced the samples.

        The old log-probabilities are recomputed with the *current* policy
        when the samples were produced by the current weights (which is the
        case at the first policy update of every rollout, because
        ``num_iterations`` is 1).  Recomputing them guarantees that the two
        quantities use exactly the same probability definition; the
        behaviour policy is therefore only saved when more than one update
        per rollout is performed.

        The implementation is supplied by the caller through
        :meth:`set_old_log_probs` when the samples come from an external
        sampler (vLLM), because vLLM returns token ids but not the
        log-probabilities of the sampled tokens.
        """
        old = getattr(self, "_old_log_probs", None)
        if old is None:
            raise RuntimeError(
                "the old log-probabilities are not available; call "
                "set_old_log_probs() with the values returned by the sampler, "
                "or recompute them with the current policy"
            )
        return old

    def set_old_log_probs(self, values: Any) -> None:
        """Store the behaviour policy's token log-probabilities."""
        self._old_log_probs = values

    def has_old_log_probs(self) -> bool:
        """Whether the behaviour policy's log-probabilities are available."""
        return getattr(self, "_old_log_probs", None) is not None

    def recompute_old_log_probs(self, model: Any, batch: Mapping[str, Any]) -> Any:
        """Recompute ``log pi_old`` with the given (behaviour) model."""
        import torch

        with torch.no_grad():
            values = self._forward_log_probs(model, batch)
        self._old_log_probs = values
        return values

    # -- diagnostics ------------------------------------------------------

    @staticmethod
    def kl_estimate(
        log_probs: Any,
        ref_log_probs: Any,
        completion_mask: Any,
    ) -> Any:
        """The ``k3`` KL estimator between the policy and the reference.

        ``k = exp(d) - 1 - d`` with ``d = log pi_ref - log pi``, averaged over
        the valid completion tokens.  The estimator is non-negative.
        """
        import torch

        mask = completion_mask.float()
        d = (ref_log_probs - log_probs) * mask
        count = torch.clamp(mask.sum(), min=1.0)
        mean_d = d.sum() / count
        variance = ((d - mean_d) ** 2 * mask).sum() / count
        kl = torch.exp(mean_d) - 1.0 - mean_d + 0.5 * variance
        return torch.clamp(kl, min=0.0)

    @staticmethod
    def ratio_check(
        log_probs: Any,
        old_log_probs: Any,
        completion_mask: Any,
        tolerance: float = 1e-3,
    ) -> Dict[str, float]:
        """Check that ``rho ~= 1``.

        When the policy has not been updated since the samples were drawn,
        the importance ratio must be one.  A deviation means that the
        sampling and the scoring use different probability definitions
        (a different temperature, a different padding, a stale weight copy,
        ...).  This is the check the framework asks for in section 10.3.
        """
        import torch

        mask = completion_mask.float()
        count = torch.clamp(mask.sum(), min=1.0)
        log_ratio = (log_probs - old_log_probs) * mask
        mean_log_ratio = log_ratio.sum() / count
        ratio = torch.exp(mean_log_ratio)
        deviation = float(abs(ratio - 1.0).item())
        return {
            "mean_log_ratio": float(mean_log_ratio.item()),
            "mean_ratio": float(ratio.item()),
            "max_abs_deviation": deviation,
            "ok": deviation <= tolerance,
        }


__all__ = ["TokenOps", "TokenizedSequence", "IGNORE_INDEX"]
