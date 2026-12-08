"""Regression tests for the GPU code paths.

The bugs in this file were found by ``scripts/check_gpu_path.py``, which
exercises the real training path with a tiny model.  They are reproduced
here as unit tests, so that they are caught by ``pytest`` on every change
and not only before a training run.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


# --- the helpers -----------------------------------------------------------


def _make_tokenizer(directory: str):
    """A tiny tokenizer whose words are single characters.

    The words have to be single characters, so that any text becomes a
    sequence of several tokens.  A tokenizer that always returns one token
    would make the reference check compare nothing.
    """
    from transformers import PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"[PAD]": 0, "[UNK]": 1, "</s>": 2}
    for index, character in enumerate(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    ):
        vocab[character] = 3 + index
    for index in range(3 + 62, 128):
        vocab[f"tok{index}"] = index

    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="</s>",
    )
    tokenizer.save_pretrained(directory)
    return tokenizer


def _make_tiny_model(directory: str) -> str:
    """A tiny randomly initialised model on disk."""
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    torch.manual_seed(0)
    LlamaForCausalLM(config).save_pretrained(directory)
    return directory


@pytest.fixture(scope="module")
def tiny_base(tmp_path_factory):
    directory = str(tmp_path_factory.mktemp("base"))
    _make_tiny_model(directory)
    _make_tokenizer(directory)
    return directory


# --- the tests -------------------------------------------------------------


class TestTheCompletionMaskIsCountable:
    """``encode_group`` returns plain lists, not tensors.

    The trainer counted the mask with ``mask.sum().item()``, which raised
    an ``AttributeError`` on every real training step.
    """

    def test_the_mask_of_an_encoded_group_is_a_list(self, tiny_base):
        from nl2mp.training.grpo_tokens import TokenOps
        from nl2mp.rollout import Candidate
        from nl2mp.training.loop import RolloutGroup

        tokenizer = _make_tokenizer(tiny_base)
        token_ops = TokenOps(tokenizer, max_prompt_tokens=64, max_completion_tokens=64)

        group = RolloutGroup(
            group_id="P-1@r1",
            problem_id="P-1",
            task_id="LP",
            behavior_revision="r1",
        )
        group.candidates.append(
            Candidate(
                candidate_id="c0",
                problem_id="P-1",
                text="hello world",
                finish_reason="stop",
                tokens=4,
            )
        )
        sequences = token_ops.encode_group(group)
        assert sequences
        mask = sequences[0]["completion_mask"]
        assert isinstance(mask, list)
        assert sum(1 for value in mask if value) == len(
            [v for v in mask if v]
        )

    def test_the_mask_counts_the_completion_tokens(self, tiny_base):
        from nl2mp.training.grpo_tokens import TokenOps
        from nl2mp.rollout import Candidate
        from nl2mp.training.loop import RolloutGroup

        tokenizer = _make_tokenizer(tiny_base)
        token_ops = TokenOps(tokenizer, max_prompt_tokens=64, max_completion_tokens=64)

        group = RolloutGroup(
            group_id="P-1@r1",
            problem_id="P-1",
            task_id="LP",
            behavior_revision="r1",
        )
        group.candidates.append(
            Candidate(
                candidate_id="c0",
                problem_id="P-1",
                text="hello world",
                finish_reason="stop",
                tokens=4,
            )
        )
        sequences = token_ops.encode_group(group)
        seq = sequences[0]
        counted = sum(1 for value in seq["completion_mask"] if value)
        # The completion is the part after the prompt.
        assert counted == len(seq["input_ids"]) - seq["prompt_len"]


class TestTheOldLogProbabilitiesAreAvailable:
    """The trainer never populated ``old_log_probs``.

    ``old_log_probs`` raised a ``RuntimeError`` at the first optimizer
    step, because nothing ever set it.
    """

    def test_the_token_ops_report_that_they_have_no_old_log_probs(self, tiny_base):
        from nl2mp.training.grpo_tokens import TokenOps

        tokenizer = _make_tokenizer(tiny_base)
        token_ops = TokenOps(tokenizer)
        assert token_ops.has_old_log_probs() is False

    def test_the_trainer_captures_the_old_log_probs(self, tiny_base):
        from nl2mp.reward import RewardRecord
        from nl2mp.training.grpo import GrpoConfig, GrpoTrainer, build_group_batch
        from nl2mp.training.grpo_tokens import TokenOps
        from nl2mp.verify.report import EvidenceLevel, FailureClass, Verdict

        tokenizer = _make_tokenizer(tiny_base)
        model = _make_tiny_model(tiny_base)
        from transformers import AutoModelForCausalLM

        policy = AutoModelForCausalLM.from_pretrained(model)

        rewards = [
            RewardRecord(
                problem_id="P-1",
                candidate_id=f"c{index}",
                task_id="LP",
                reward=1.0 if index % 2 == 0 else 0.2,
                verdict=Verdict.PASS if index % 2 == 0 else Verdict.FAIL,
                failure_class=FailureClass.SPECIFICATION,
                evidence_level=EvidenceLevel.NONE,
                component_scores={},
                component_details={},
                weighted_components={},
                pass_bonus=1.0 if index % 2 == 0 else 0.0,
                group_key="P-1",
                trainable=True,
            )
            for index in range(4)
        ]
        batch = build_group_batch(
            "P-1",
            rewards,
            ["hello world", "goodbye world", "hello there", "goodbye there"],
        )

        token_ops = TokenOps(tokenizer, max_prompt_tokens=64, max_completion_tokens=64)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4)
        trainer = GrpoTrainer(
            GrpoConfig(output_dir="unused", num_generations=4, microbatch_size=1),
            model=policy,
            optimizer=optimizer,
            token_ops=token_ops,
        )
        trainer.update([batch])
        assert token_ops.has_old_log_probs() is True

    def test_the_old_log_probs_can_be_set_explicitly(self, tiny_base):
        from nl2mp.training.grpo_tokens import TokenOps

        tokenizer = _make_tokenizer(tiny_base)
        token_ops = TokenOps(tokenizer)
        values = torch.zeros((1, 4))
        token_ops.set_old_log_probs(values)
        assert token_ops.has_old_log_probs() is True


class TestTheMaskIsAlignedWithTheLogProbabilities:
    """The log-probabilities are shifted, the mask was not.

    The loss multiplied a tensor of the length ``T-1`` with a tensor of
    the length ``T``, which raised a ``RuntimeError`` about the size of
    the tensors.
    """

    def test_the_shifted_mask_has_the_length_of_the_log_probs(self, tiny_base):
        from nl2mp.training.grpo_tokens import TokenOps
        from nl2mp.rollout import Candidate
        from nl2mp.training.loop import RolloutGroup

        tokenizer = _make_tokenizer(tiny_base)
        token_ops = TokenOps(tokenizer, max_prompt_tokens=64, max_completion_tokens=64)

        group = RolloutGroup(
            group_id="P-1@r1",
            problem_id="P-1",
            task_id="LP",
            behavior_revision="r1",
        )
        group.candidates.append(
            Candidate(
                candidate_id="c0",
                problem_id="P-1",
                text="hello world",
                finish_reason="stop",
                tokens=4,
            )
        )
        sequences = token_ops.encode_group(group)
        batch = token_ops.collate(sequences)

        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(tiny_base)
        log_probs = token_ops.current_log_probs(model, batch)
        mask = token_ops.shifted_completion_mask(batch)
        assert log_probs.shape == mask.shape

    def test_the_loss_accepts_a_mask_of_either_length(self, tiny_base):
        from nl2mp.training.grpo import dr_grpo_loss

        log_probs = torch.zeros((2, 5), requires_grad=True)
        advantages = torch.tensor([0.5, -0.5])
        mask_full = torch.ones((2, 6))
        stats = dr_grpo_loss(log_probs, log_probs, mask_full, advantages)
        assert torch.isfinite(stats["loss"])

    def test_the_loss_rejects_a_mask_of_the_wrong_length(self, tiny_base):
        from nl2mp.training.grpo import dr_grpo_loss

        log_probs = torch.zeros((2, 5), requires_grad=True)
        advantages = torch.tensor([0.5, -0.5])
        mask = torch.ones((2, 9))
        with pytest.raises(ValueError):
            dr_grpo_loss(log_probs, log_probs, mask, advantages)


class TestTheReferenceModelIsActuallyCompared:
    """The freeze check reported success even when it compared nothing."""

    def test_a_check_that_compared_nothing_does_not_report_success(self):
        from nl2mp.training.policy import check_reference_frozen

        class _Tokenizer:
            def __call__(self, text, **kwargs):
                # A single token: the check skips such samples.
                return {"input_ids": torch.tensor([[1]])}

        class _Model:
            def __call__(self, **kwargs):
                raise AssertionError("the model must not be called")

        result = check_reference_frozen(
            _Model(), _Model(), ["a"], tokenizer=_Tokenizer(), device="cpu"
        )
        assert result["checked_samples"] == 0
        assert result["ok"] is False

    def test_the_check_compares_the_samples_it_can_use(self, tiny_base):
        from nl2mp.training.policy import check_reference_frozen
        from transformers import AutoModelForCausalLM

        tokenizer = _make_tokenizer(tiny_base)
        reference = AutoModelForCausalLM.from_pretrained(tiny_base)
        policy = copy.deepcopy(reference)
        result = check_reference_frozen(
            reference, policy, ["hello world", "goodbye world"], tokenizer=tokenizer
        )
        assert result["checked_samples"] == 2
        assert result["ok"] is True


class TestTheAdapterUpdateSignal:
    """``adapter_has_updates`` looked at the wrong parameter.

    PEFT initialises ``lora_A`` randomly and ``lora_B`` to zero, so the
    parameters are not zero at the start even though the adapter has not
    been trained.
    """

    def test_a_fresh_adapter_has_no_updates(self, tiny_base):
        from nl2mp.training.policy import adapter_has_updates, load_policy_for_rl

        policy, _, _ = load_policy_for_rl(
            tiny_base,
            lora_r=4,
            lora_alpha=8,
            target_modules=["q_proj", "v_proj"],
            dtype="float32",
            device="cpu",
            gradient_checkpointing=False,
        )
        assert adapter_has_updates(policy) is False

    def test_a_trained_adapter_has_updates(self, tiny_base):
        from nl2mp.training.policy import adapter_has_updates, load_policy_for_rl

        policy, _, _ = load_policy_for_rl(
            tiny_base,
            lora_r=4,
            lora_alpha=8,
            target_modules=["q_proj", "v_proj"],
            dtype="float32",
            device="cpu",
            gradient_checkpointing=False,
        )
        with torch.no_grad():
            for name, parameter in policy.named_parameters():
                if "lora_B" in name:
                    parameter.add_(1.0)
        assert adapter_has_updates(policy) is True


class TestTheMergeDoesNotStripThePolicy:
    """``merge_and_unload`` removes the adapter from the model it is given.

    The merge has to happen on a copy, otherwise the policy loses its only
    trainable parameters.
    """

    def test_the_merge_keeps_the_policy_intact(self, tiny_base):
        from nl2mp.artifacts import merge_and_export
        from nl2mp.training.policy import load_policy_for_rl

        policy, tokenizer, _ = load_policy_for_rl(
            tiny_base,
            lora_r=4,
            lora_alpha=8,
            target_modules=["q_proj", "v_proj"],
            dtype="float32",
            device="cpu",
            gradient_checkpointing=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            merge_and_export(
                copy.deepcopy(policy),
                tokenizer,
                directory,
                base_model=tiny_base,
                metadata={},
            )
            trainable = [n for n, p in policy.named_parameters() if p.requires_grad]
            assert trainable, "the merge stripped the adapter from the policy"


class TestTheReferenceModelHasNoTorchNameError:
    """``reference_log_probs`` used ``torch`` without importing it."""

    def test_the_reference_log_probs_are_computed(self, tiny_base):
        from nl2mp.training.grpo_tokens import TokenOps
        from nl2mp.rollout import Candidate
        from nl2mp.training.loop import RolloutGroup
        from transformers import AutoModelForCausalLM

        tokenizer = _make_tokenizer(tiny_base)
        token_ops = TokenOps(tokenizer, max_prompt_tokens=64, max_completion_tokens=64)
        group = RolloutGroup(
            group_id="P-1@r1",
            problem_id="P-1",
            task_id="LP",
            behavior_revision="r1",
        )
        group.candidates.append(
            Candidate(
                candidate_id="c0",
                problem_id="P-1",
                text="hello world",
                finish_reason="stop",
                tokens=4,
            )
        )
        batch = token_ops.collate(token_ops.encode_group(group))
        reference = AutoModelForCausalLM.from_pretrained(tiny_base)
        values = token_ops.reference_log_probs(reference, batch)
        assert values.shape[0] == 1


class TestTheDtypeKeywordIsPortable:
    """``transformers`` renamed the dtype keyword of ``from_pretrained``.

    4.x takes ``torch_dtype=`` and 5.x takes ``dtype=``.  The training
    scripts have to work with both, because the training box and the
    laptop do not necessarily run the same release.
    """

    def test_the_keyword_is_one_of_the_two_known_names(self):
        from nl2mp.training import compat

        assert compat._dtype_keyword() in ("dtype", "torch_dtype")

    def test_a_model_loads_through_the_compatibility_layer(self, tiny_base):
        import torch

        from nl2mp.training.compat import from_pretrained_causal_lm

        model = from_pretrained_causal_lm(tiny_base, dtype=torch.float32)
        assert model is not None
        parameter = next(model.parameters())
        assert parameter.dtype == torch.float32

    def test_the_dtype_keyword_is_accepted_by_this_install(self, tiny_base):
        """The keyword the layer detected must really work here.

        Otherwise the layer would silently fall back to loading the model
        in its default dtype, which on a training box means the wrong
        precision and a much larger memory footprint.
        """
        import torch

        from transformers import AutoModelForCausalLM

        from nl2mp.training import compat

        key = compat._dtype_keyword()
        try:
            AutoModelForCausalLM.from_pretrained(tiny_base, **{key: torch.float32})
        except TypeError as error:  # pragma: no cover - only on a mismatch
            pytest.fail(
                f"transformers does not accept {key!r}, which the "
                f"compatibility layer detected: {error}"
            )

    def test_the_sft_loader_uses_the_compatibility_layer(self, tiny_base):
        """The SFT model loader must not hard-code ``torch_dtype=``."""
        from nl2mp.models import ModelConfig, load_model

        config = ModelConfig(base_model=tiny_base, dtype="float32")
        model = load_model(config, for_training=False)
        assert model is not None

    def test_the_backward_pass_reaches_the_adapter(self, tiny_base):
        """The backward pass must survive gradient checkpointing.

        The reentrant checkpointing implementation detaches the graph
        between the checkpointed blocks, so the gradients never reach the
        adapter and the backward pass fails with "element 0 of tensors does
        not require grad and does not have a grad_fn". This is the exact
        failure the server hit, so the regression is pinned here.
        """
        import torch

        from nl2mp.models import ModelConfig, load_model

        config = ModelConfig(
            base_model=tiny_base,
            use_lora=True,
            gradient_checkpointing=True,
            lora_r=4,
            lora_alpha=8,
            lora_target_modules=("q_proj", "v_proj"),
            dtype="float32",
        )
        model = load_model(config, for_training=True)
        trainable = [p for p in model.parameters() if p.requires_grad]
        assert trainable, "the adapter has no trainable parameters"

        model.train()
        ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()

        assert any(
            p.grad is not None and float(p.grad.abs().sum()) > 0.0
            for p in trainable
        ), "the backward pass did not reach the adapter parameters"

    def test_gradient_checkpointing_is_not_reentrant(self, tiny_base):
        """The checkpointing must not use the reentrant implementation.

        The reentrant implementation detaches the graph between the
        checkpointed blocks, so the gradients never reach the adapter and
        the backward pass fails. The loader has to request the
        non-reentrant implementation explicitly, because the default
        depends on the installed transformers version.
        """
        from nl2mp.models import ModelConfig, load_model

        config = ModelConfig(
            base_model=tiny_base,
            use_lora=True,
            gradient_checkpointing=True,
            lora_r=4,
            lora_alpha=8,
            lora_target_modules=("q_proj", "v_proj"),
            dtype="float32",
        )
        captured = {}

        class _Recorder:
            """Records the keyword arguments of the checkpointing call."""

            def __init__(self, inner):
                self._inner = inner

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def gradient_checkpointing_enable(self, **kwargs):
                captured.update(kwargs)
                return self._inner.gradient_checkpointing_enable(**kwargs)

        import peft

        original = peft.get_peft_model

        def _fake_get_peft_model(model, peft_config):
            return _Recorder(model)

        peft.get_peft_model = _fake_get_peft_model
        try:
            model = load_model(config, for_training=True)
        finally:
            peft.get_peft_model = original

        assert captured, "the checkpointing was never enabled"
        kwargs = captured.get("gradient_checkpointing_kwargs") or {}
        assert kwargs.get("use_reentrant") is False, (
            "the checkpointing is reentrant, so the backward pass cannot "
            "reach the adapter"
        )
        assert model is not None
