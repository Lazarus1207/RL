"""Tests for the policy and the reference model (section 3.3, section 11.2).

The framework's checkpoint relationship is:

    SFT adapter -> merged SFT-base  ->  + RL adapter  ->  the RL policy
                                        \\->  the frozen reference

The reference must be the *merged SFT-base*, and it must not move.  These
tests use a tiny model so that they run on CPU in a second.
"""

from __future__ import annotations

import os

import pytest

from nl2mp.training.policy import (
    adapter_has_updates,
    attach_reference_model,
    check_reference_frozen,
)

TINY_CONFIG = {
    "vocab_size": 64,
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "max_position_embeddings": 64,
}


def _transformers_or_skip():
    """Import transformers, or skip the test that needs it."""
    return pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tiny_model():
    """A tiny causal LM and its tokenizer, saved to disk."""
    transformers = _transformers_or_skip()
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    directory = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "runs",
        "_test_tiny",
    )
    os.makedirs(directory, exist_ok=True)
    config = LlamaConfig(**TINY_CONFIG)
    model = LlamaForCausalLM(config)
    model.save_pretrained(directory)

    try:
        tokenizer = AutoTokenizer.from_pretrained(directory)
    except Exception:
        # No tokenizer is available offline: a stub is enough for the check.
        class _Stub:
            pad_token_id = 0

            def __call__(self, text, add_special_tokens=False, **kwargs):
                return {"input_ids": [[1, 2, 3]]}

        tokenizer = _Stub()
    return directory, model, tokenizer


class TestReferenceFrozen:
    def test_the_check_passes_when_the_adapter_is_untouched(self, tiny_model):
        import torch

        directory, _, tokenizer = tiny_model
        policy = _load_policy(directory)
        reference = attach_reference_model(policy, directory, device="cpu")

        samples = ["hello world", "a b c"]
        result = check_reference_frozen(
            reference, policy, samples, tokenizer=tokenizer, device="cpu"
        )
        assert result["ok"], result
        assert result["max_abs_log_prob_deviation"] < 1e-3
        # The check must have compared something; a check that compared
        # nothing must not report success.
        assert result["checked_samples"] > 0, result

    def test_the_reference_has_no_gradients(self, tiny_model):
        directory, _, _ = tiny_model
        policy = _load_policy(directory)
        reference = attach_reference_model(policy, directory, device="cpu")
        for parameter in reference.parameters():
            assert not parameter.requires_grad

    def test_the_reference_does_not_move_with_the_policy(self, tiny_model):
        import torch

        directory, _, _ = tiny_model
        policy = _load_policy(directory)
        reference = attach_reference_model(policy, directory, device="cpu")

        before = [p.detach().clone() for p in reference.parameters()]

        # A step on the policy must not touch the reference.
        optimizer = torch.optim.AdamW(
            [p for p in policy.parameters() if p.requires_grad], lr=1e-3
        )
        loss = sum(p.float().pow(2).sum() for p in policy.parameters())
        loss.backward()
        optimizer.step()

        for old, new in zip(before, reference.parameters()):
            assert torch.allclose(old, new.detach(), atol=1e-6)


class TestAdapterHasUpdates:
    def test_a_fresh_adapter_has_no_updates(self, tiny_model):
        directory, _, _ = tiny_model
        policy = _load_policy(directory)
        assert not adapter_has_updates(policy)

    def test_an_updated_adapter_is_detected(self, tiny_model):
        import torch

        directory, _, _ = tiny_model
        policy = _load_policy(directory)
        # Only ``lora_B`` carries the information about the updates: PEFT
        # initialises ``lora_A`` randomly and ``lora_B`` to zero, so the
        # *product* is zero at the start even though the parameters are not.
        for name, parameter in policy.named_parameters():
            if "lora_B" in name:
                with torch.no_grad():
                    parameter.add_(1.0)
                break
        assert adapter_has_updates(policy)

    def test_a_random_lora_a_does_not_count_as_an_update(self, tiny_model):
        """The freshly initialised ``lora_A`` must not be mistaken for one."""
        directory, _, _ = tiny_model
        policy = _load_policy(directory)
        lora_a = [
            p
            for n, p in policy.named_parameters()
            if "lora_A" in n and p.detach().abs().max().item() > 0
        ]
        assert lora_a, "the test needs a non-zero lora_A to be meaningful"
        assert not adapter_has_updates(policy)


class TestFreezeLogicWithoutTransformers:
    """The freeze logic, exercised with plain torch modules.

    These run everywhere torch is installed, so a bug in the freeze check
    is caught on a laptop and not only on the training box.
    """

    def test_a_model_without_lora_parameters_has_no_updates(self):
        torch = pytest.importorskip("torch")
        model = torch.nn.Linear(4, 4)
        assert not adapter_has_updates(model)

    def test_a_lora_parameter_with_a_non_zero_value_is_detected(self):
        torch = pytest.importorskip("torch")
        model = torch.nn.Linear(4, 4)
        with torch.no_grad():
            model.weight.add_(1.0)
        # The parameter is not a LoRA parameter, so it is not an update.
        assert not adapter_has_updates(model)

        class _WithLora(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lora_A = torch.nn.Parameter(torch.zeros(2, 2))

        model = _WithLora()
        assert not adapter_has_updates(model)
        with torch.no_grad():
            model.lora_A.add_(0.5)
        assert adapter_has_updates(model)

    def test_the_reference_and_the_policy_are_separate_objects(self):
        torch = pytest.importorskip("torch")
        base = torch.nn.Linear(4, 4)

        policy = torch.nn.Linear(4, 4)
        policy.load_state_dict(base.state_dict())

        reference = torch.nn.Linear(4, 4)
        reference.load_state_dict(base.state_dict())
        for parameter in reference.parameters():
            parameter.requires_grad_(False)

        before = [p.detach().clone() for p in reference.parameters()]

        optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-2)
        policy(torch.randn(2, 4)).sum().backward()
        optimizer.step()

        for old, new in zip(before, reference.parameters()):
            assert torch.allclose(old, new.detach(), atol=1e-7)


def _load_policy(directory):
    """Load the policy with a LoRA adapter, as the training script does."""
    from transformers import AutoModelForCausalLM

    from nl2mp.training.policy import DEFAULT_LORA_TARGET_MODULES

    model = AutoModelForCausalLM.from_pretrained(
        directory, dtype="float32"
    )
    try:
        from peft import LoraConfig, get_peft_model

        lora = LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=list(DEFAULT_LORA_TARGET_MODULES),
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora)
    except ImportError:
        # peft is not installed: the base model is used as it is.
        pass
    return model


if __name__ == "__main__":
    pytest.main([__file__])
