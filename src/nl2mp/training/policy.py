"""Policy construction for the RL stage (section 3.3).

The framework prescribes a very specific checkpoint relationship, and it is
easy to get subtly wrong:

1. Train a LoRA adapter on the Instruct model (the SFT stage).
2. **Merge** the SFT adapter into an immutable **SFT-base**.
3. Verify that the merged model reproduces the adapter's token log-probabilities.
4. Attach a **fresh RL adapter** on top of the SFT-base.
5. The current policy is ``SFT-base + RL adapter``; the KL reference is the
   frozen ``SFT-base``.

The consequence is important: **disabling the RL adapter returns the SFT
reference**.  If the reference were computed on the unmerged pretrained base
with all adapters disabled, it would be the *pretrained* model, which is not
an SFT reference at all.

This module implements exactly that relationship, and it ships the
verification helpers the framework demands:

* :func:`merge_sft_adapter` -- merge and save the immutable SFT-base.
* :func:`verify_merged_matches_adapter` -- check the merge against the
  adapter's outputs on fixed samples.
* :class:`PolicyAdapterSwitch` -- a context manager that disables *only* the
  RL adapter and restores the state afterwards, even on an exception.
* :func:`check_reference_frozen` -- assert that the reference forward still
  agrees with the saved SFT checkpoint, also *after* the RL adapter has
  non-zero updates.
"""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from nl2mp.training.compat import from_pretrained_causal_lm

#: The default LoRA target modules for a Qwen-style causal language model.
DEFAULT_LORA_TARGET_MODULES: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def lora_target_modules_for(model: Any) -> List[str]:
    """Find the linear modules that a LoRA adapter should target.

    The names are derived from the actual module tree, so that the manifest
    records the real module names rather than a guess.
    """
    candidates = [
        name
        for name, module in model.named_modules()
        if isinstance(module, torch_nn_linear())
    ]
    wanted = [name for name in candidates if name.endswith(tuple(DEFAULT_LORA_TARGET_MODULES))]
    # Deduplicate while keeping the order stable.
    seen: List[str] = []
    for name in wanted:
        if name not in seen:
            seen.append(name)
    return seen


def torch_nn_linear() -> Any:
    """Return ``torch.nn.Linear`` without importing torch at module level."""
    import torch

    return torch.nn.Linear


# --- policy construction ----------------------------------------------------


def load_policy_for_rl(
    sft_base_path: str,
    *,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.0,
    target_modules: Optional[Sequence[str]] = None,
    dtype: str = "bfloat16",
    device: str = "cuda",
    gradient_checkpointing: bool = True,
    resume_adapter_from: str = "",
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Build the RL policy: ``SFT-base`` plus a fresh RL adapter.

    Parameters
    ----------
    sft_base_path:
        The directory of the merged, immutable SFT-base checkpoint.
    resume_adapter_from:
        An optional RL adapter directory to continue from.

    Returns
    -------
    ``(model, tokenizer, info)`` where ``info`` records the adapter
    configuration and the trainable parameter names, as the RunManifest
    requires.
    """
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(sft_base_path)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map.get(str(dtype).lower(), torch.bfloat16)

    model = from_pretrained_causal_lm(
        sft_base_path, dtype=torch_dtype
    )

    modules = list(target_modules) if target_modules else None
    if not modules:
        modules = lora_target_modules_for(model)
    if not modules:
        raise RuntimeError(
            "no LoRA target modules were found in the model; pass "
            "target_modules explicitly"
        )

    lora_config = LoraConfig(
        r=int(lora_r),
        lora_alpha=int(lora_alpha),
        lora_dropout=float(lora_dropout),
        target_modules=modules,
        task_type=TaskType.CAUSAL_LM,
        bias="none",
    )

    if resume_adapter_from:
        model = PeftModel.from_pretrained(model, resume_adapter_from, is_trainable=True)
    else:
        model = get_peft_model(model, lora_config)

    # Everything except the RL adapter is frozen.
    for name, parameter in model.named_parameters():
        parameter.requires_grad = "lora_" in name

    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        # The reentrant implementation detaches the graph between the
        # checkpointed blocks, so the gradients never reach the adapter and
        # the backward pass fails.  The non-reentrant implementation is
        # requested explicitly.
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        # The embedding output does not require grad on its own, so the
        # first checkpointed block would still start from a detached
        # tensor.  This hook makes the embedding layer emit a tensor that
        # requires grad, which is what PEFT asks for.
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    try:
        model.config.use_cache = False
    except AttributeError:  # pragma: no cover - exotic wrappers
        pass

    model.to(device)

    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    info = {
        "sft_base_path": os.path.abspath(sft_base_path),
        "lora_r": int(lora_r),
        "lora_alpha": int(lora_alpha),
        "lora_dropout": float(lora_dropout),
        "target_modules": modules,
        "trainable_parameter_names": trainable,
        "trainable_parameter_count": int(
            sum(p.numel() for p in model.parameters() if p.requires_grad)
        ),
        "resumed_from": resume_adapter_from,
    }
    return model, tokenizer, info


def attach_reference_model(
    policy: Any,
    sft_base_path: str,
    *,
    dtype: str = "",
    device: str = "cuda",
) -> Any:
    """Build the frozen reference model.

    The reference is the *merged SFT-base*, loaded separately and with
    ``requires_grad = False``.  It is deliberately **not** the policy with
    the adapter disabled: the policy's base is the same SFT-base, so the two
    agree, but keeping them as separate objects removes any chance of the
    reference being accidentally updated together with the policy.

    When no ``dtype`` is given, the dtype of the *policy* is used.  The
    reference and the policy have to be in the same precision, otherwise the
    freeze check compares two different numbers and reports a deviation
    that has nothing to do with the freeze.
    """
    import torch
    from transformers import AutoModelForCausalLM

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}

    if dtype:
        torch_dtype = dtype_map.get(str(dtype).lower(), torch.bfloat16)
    else:
        torch_dtype = None
        for parameter in policy.parameters():
            if parameter.is_floating_point():
                torch_dtype = parameter.dtype
                break
        if torch_dtype is None:
            torch_dtype = torch.bfloat16

    reference = from_pretrained_causal_lm(
        sft_base_path, dtype=torch_dtype
    )
    for parameter in reference.parameters():
        parameter.requires_grad = False
    reference.eval()
    reference.to(device)
    return reference


# --- merging ----------------------------------------------------------------


def merge_sft_adapter(
    adapter_path: str,
    base_model_path: str,
    output_dir: str,
    *,
    tokenizer: Any = None,
    dtype: str = "bfloat16",
    metadata: Optional[Mapping[str, Any]] = None,
) -> str:
    """Merge an SFT adapter into the base weights and save the SFT-base.

    The output directory is the *immutable* checkpoint that both the RL
    policy and the KL reference are built from.  A hash of the merged
    weights is written next to it, so that the identity of the reference can
    be checked later.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map.get(str(dtype).lower(), torch.bfloat16)

    base = from_pretrained_causal_lm(
        base_model_path, dtype=torch_dtype
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    merged = model.merge_and_unload()

    os.makedirs(output_dir, exist_ok=True)
    merged.save_pretrained(output_dir, safe_serialization=True)

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.save_pretrained(output_dir)

    card = {
        "base_model": base_model_path,
        "sft_adapter": os.path.abspath(adapter_path),
        "merged": True,
        "dtype": dtype,
        "checkpoint_hash": hash_checkpoint(output_dir),
        "metadata": dict(metadata or {}),
    }
    with open(os.path.join(output_dir, "nl2mp_model_card.json"), "w", encoding="utf-8") as handle:
        json.dump(card, handle, ensure_ascii=False, indent=2)
    return output_dir


def hash_checkpoint(directory: str) -> str:
    """A stable hash of the weights of a checkpoint directory."""
    import glob

    digest = hashlib.sha256()
    files = sorted(
        p
        for p in glob.glob(os.path.join(directory, "**", "*"), recursive=True)
        if os.path.isfile(p)
        and not p.endswith(".json")
        and "nl2mp_model_card" not in os.path.basename(p)
    )
    for path in files:
        digest.update(os.path.basename(path).encode("utf-8"))
        with open(path, "rb") as handle:
            while True:
                chunk = handle.read(1 << 20)
                if not chunk:
                    break
                digest.update(chunk)
    return digest.hexdigest()


# --- adapter switching ------------------------------------------------------


class PolicyAdapterSwitch:
    """Enable / disable *only* the RL adapter.

    The framework (section 3.3) requires that disabling the RL adapter
    returns the SFT reference.  Because the policy is ``SFT-base + RL
    adapter``, the switch has to touch the RL adapter alone and must restore
    the previous state afterwards -- including when an exception is raised
    inside the ``with`` block.
    """

    def __init__(self, model: Any) -> None:
        self.model = model
        self._previous: Optional[bool] = None
        self._handle: Any = None

    def _adapters(self) -> List[Any]:
        """The PEFT adapter list of the model, if any."""
        get_adapter = getattr(self.model, "get_adapter", None)
        if callable(get_adapter):
            try:
                return list(get_adapter().values())
            except Exception:  # pragma: no cover - exotic wrappers
                return []
        return []

    def disable(self) -> None:
        """Disable the RL adapter."""
        self._previous = True
        for adapter in self._adapters():
            setattr(adapter, "disable_adapter", True)

    def enable(self) -> None:
        """Enable the RL adapter."""
        self._previous = False
        for adapter in self._adapters():
            setattr(adapter, "disable_adapter", False)

    def restore(self) -> None:
        """Restore the previous state."""
        if self._previous is None:
            return
        for adapter in self._adapters():
            setattr(adapter, "disable_adapter", self._previous)
        self._previous = None

    def __enter__(self) -> "PolicyAdapterSwitch":
        self.disable()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.restore()
        return False


@contextmanager
def reference_forward(model: Any):
    """A context manager that runs a forward pass as the SFT reference.

    The RL adapter is disabled inside the block and restored afterwards, even
    when an exception propagates.
    """
    switch = PolicyAdapterSwitch(model)
    switch.disable()
    try:
        yield model
    finally:
        switch.restore()


# --- verification -----------------------------------------------------------


def verify_merged_matches_adapter(
    adapter_path: str,
    base_model_path: str,
    merged_path: str,
    samples: Sequence[str],
    *,
    tokenizer: Any = None,
    dtype: str = "bfloat16",
    tolerance: float = 1e-3,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Check that the merged checkpoint reproduces the adapter's outputs.

    The framework asks for this check (section 3.3, step 3): "验证合并前后在
    固定样本上的 token log-prob 和输出一致性，允许已声明的浮点容差".

    The comparison is done on the *token log-probabilities* of the samples,
    which is a much sharper test than comparing the decoded strings.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map.get(str(dtype).lower(), torch.float32)

    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = from_pretrained_causal_lm(base_model_path, dtype=torch_dtype)
    with_adapter = PeftModel.from_pretrained(base, adapter_path).to(device).eval()
    merged = from_pretrained_causal_lm(merged_path, dtype=torch_dtype).to(device).eval()

    max_deviation = 0.0
    checked = 0
    with torch.no_grad():
        for text in samples:
            ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)[
                "input_ids"
            ]
            # A simple tokenizer may return a plain list instead of a
            # tensor; the check works with both.
            if not hasattr(ids, "to"):
                ids = torch.tensor(ids, dtype=torch.long)
            ids = ids.to(device)
            if ids.dim() == 1:
                ids = ids.unsqueeze(0)
            if ids.shape[1] < 2:
                continue
            logits_a = with_adapter(input_ids=ids).logits
            logits_b = merged(input_ids=ids).logits
            log_a = torch.log_softmax(logits_a.float(), dim=-1)
            log_b = torch.log_softmax(logits_b.float(), dim=-1)
            deviation = float((log_a - log_b).abs().max().item())
            max_deviation = max(max_deviation, deviation)
            checked += 1

    return {
        "checked_samples": checked,
        "max_abs_log_prob_deviation": max_deviation,
        "tolerance": tolerance,
        "ok": checked > 0 and max_deviation <= tolerance,
    }


def check_reference_frozen(
    reference_model: Any,
    policy_model: Any,
    samples: Sequence[str],
    *,
    tokenizer: Any,
    tolerance: float = 1e-3,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Assert that the reference forward still matches the policy's base.

    This check is run **twice**: once at the start (before the RL adapter has
    any update, which could hide a misconfiguration behind a zero adapter)
    and once after the adapter has non-zero updates.  It compares the
    reference model's output with the policy's output while the RL adapter is
    disabled.
    """
    import torch

    max_deviation = 0.0
    checked = 0
    with torch.no_grad():
        for text in samples:
            ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)[
                "input_ids"
            ]
            # A simple tokenizer may return a plain list instead of a
            # tensor; the check works with both.
            if not hasattr(ids, "to"):
                ids = torch.tensor(ids, dtype=torch.long)
            ids = ids.to(device)
            if ids.dim() == 1:
                ids = ids.unsqueeze(0)
            if ids.shape[1] < 2:
                continue
            with reference_forward(policy_model):
                logits_policy = policy_model(input_ids=ids).logits
            logits_ref = reference_model(input_ids=ids).logits
            log_a = torch.log_softmax(logits_policy.float(), dim=-1)
            log_b = torch.log_softmax(logits_ref.float(), dim=-1)
            deviation = float((log_a - log_b).abs().max().item())
            max_deviation = max(max_deviation, deviation)
            checked += 1

    return {
        "checked_samples": checked,
        "max_abs_log_prob_deviation": max_deviation,
        "tolerance": tolerance,
        "ok": checked > 0 and max_deviation <= tolerance,
    }


def adapter_has_updates(model: Any, *, min_norm: float = 1e-12) -> bool:
    """Whether the RL adapter already has non-zero updates.

    The framework asks for the reference check to be repeated once the
    adapter is non-zero, so that an initial zero adapter cannot mask a
    configuration error.

    PEFT initialises ``lora_A`` randomly and ``lora_B`` to zero, so the
    *product* of the two is zero at the start even though the parameters
    are not.  The signal that the adapter has actually been trained is
    therefore that ``lora_B`` has moved away from zero; the ``lora_A``
    parameters carry no information about the updates.
    """
    import torch

    saw_lora_b = False
    for name, parameter in model.named_parameters():
        if "lora_B" not in name:
            continue
        saw_lora_b = True
        if parameter.detach().abs().max().item() > min_norm:
            return True
    if not saw_lora_b:
        # No ``lora_B`` at all: fall back to any LoRA parameter, so that a
        # differently named adapter is still detected.
        for name, parameter in model.named_parameters():
            if "lora_" not in name:
                continue
            if parameter.detach().abs().max().item() > min_norm:
                return True
    return False


__all__ = [
    "DEFAULT_LORA_TARGET_MODULES",
    "lora_target_modules_for",
    "load_policy_for_rl",
    "attach_reference_model",
    "merge_sft_adapter",
    "hash_checkpoint",
    "PolicyAdapterSwitch",
    "reference_forward",
    "verify_merged_matches_adapter",
    "check_reference_frozen",
    "adapter_has_updates",
]
