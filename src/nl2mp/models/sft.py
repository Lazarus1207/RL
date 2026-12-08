"""Supervised fine-tuning of the causal language model.

The trainer is deliberately **self-contained**: the optimisation loop is
implemented with plain ``torch`` (AdamW, linear warmup + decay, gradient
accumulation, gradient clipping), so the module works on a machine that has
``torch`` but no ``trl``.  ``trl`` is used only when the caller explicitly
asks for it *and* it is importable.

The target of every example is the canonical JSON of the reference
specification, so the loss is the cross-entropy on the model output the
verifier will actually see.
"""

from __future__ import annotations

import math
import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import (
    ModelConfig,
    as_example_list,
    build_sft_dataset,
    load_model,
    load_tokenizer,
    save_model,
)

#: The label id that marks a token as "not part of the loss".
IGNORE_INDEX = -100


@dataclass
class SftConfig:
    """Configuration of the supervised fine-tuning run.

    Attributes
    ----------
    output_dir:
        Where the trained model is saved.
    num_train_epochs:
        The number of passes over the dataset.
    per_device_train_batch_size:
        The number of examples per optimiser micro-step.
    gradient_accumulation_steps:
        How many micro-steps are accumulated into one optimiser step.
    learning_rate:
        The peak learning rate.
    warmup_ratio:
        The fraction of the total steps used for the linear warmup.
    logging_steps:
        How often the running loss is recorded.
    save_strategy:
        ``"epoch"``, ``"steps"`` or ``"no"``.
    max_grad_norm:
        The gradient-norm clipping threshold.
    bf16:
        Whether mixed precision in bfloat16 is used.
    seed:
        The random seed.
    use_lora:
        Whether a LoRA adapter is attached to the base model.
    max_seq_length:
        The longest sequence, in tokens, that is trained on.  The examples
        are truncated to this length before they are batched.
    """

    output_dir: str
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.05
    logging_steps: int = 10
    save_strategy: str = "epoch"
    max_grad_norm: float = 1.0
    bf16: bool = True
    seed: int = 42
    use_lora: bool = True
    max_seq_length: int = 2048

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly view of the configuration."""
        return asdict(self)


def _set_seed(seed: int) -> None:
    """Seed python, numpy and torch."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy is a hard dependency
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover - torch is optional at import time
        pass


def _device() -> Any:
    """Return the best available device.

    When several GPUs are visible, the first one is used.  Pinning a
    specific GPU is done with the standard ``CUDA_VISIBLE_DEVICES``
    environment variable, which every script honours through torch.
    """
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _autocast_context(device: Any, enabled: bool) -> Any:
    """Return the autocast context used for the forward pass."""
    import torch

    dtype = torch.bfloat16
    if not enabled or device.type != "cuda":
        return torch.autocast(device_type=device.type, dtype=dtype, enabled=False)
    return torch.autocast(device_type="cuda", dtype=dtype, enabled=True)


def _build_scheduler(optimizer: Any, num_warmup_steps: int, num_training_steps: int) -> Any:
    """Build the linear warmup + linear decay scheduler."""
    from torch.optim.lr_scheduler import LambdaLR

    def lr_lambda(step: int) -> float:
        if num_warmup_steps > 0 and step < num_warmup_steps:
            return float(step) / float(max(1, num_warmup_steps))
        remaining = num_training_steps - num_warmup_steps
        if remaining <= 0:
            return 1.0
        return max(0.0, float(num_training_steps - step) / float(remaining))

    return LambdaLR(optimizer, lr_lambda)


def _length_keyword(config_class: Any) -> str:
    """Return the name that this version of ``trl`` uses for the length.

    ``trl`` renamed ``max_seq_length`` to ``max_length`` in 0.16.0 and
    removed the old name in 0.20.0, so the name has to be chosen from the
    class that is actually installed.
    """
    import inspect

    try:
        params = inspect.signature(config_class.__init__).parameters
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return "max_length"
    if "max_length" in params:
        return "max_length"
    if "max_seq_length" in params:
        return "max_seq_length"
    return "max_length"


def _filter_config_kwargs(config_class: Any, wanted: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep only the keyword arguments that ``config_class`` accepts.

    The configuration classes of ``trl`` and ``transformers`` grow and
    shrink their keyword arguments between releases.  Passing an argument
    that the installed version does not know about is a hard error, and a
    training run that dies on the first step because of a renamed
    keyword wastes an hour of machine time.  Anything that is not accepted
    is dropped, and the caller is told which ones were dropped.
    """
    import inspect

    try:
        params = inspect.signature(config_class.__init__).parameters
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return dict(wanted)

    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        # The class takes **kwargs; everything is allowed.
        return dict(wanted)

    accepted = {name for name in params if name != "self"}
    dropped = sorted(set(wanted) - accepted)
    if dropped:
        print(
            f"    (the installed trl does not accept {', '.join(dropped)}; "
            f"those settings are left at their defaults)"
        )
    return {name: value for name, value in wanted.items() if name in accepted}


def _collate(examples: Sequence[Mapping[str, Any]], pad_token_id: int) -> Dict[str, Any]:
    """Pad a batch of examples to the longest sequence in the batch."""
    import torch

    max_len = max(len(ex["input_ids"]) for ex in examples)
    input_ids: List[List[int]] = []
    labels: List[List[int]] = []
    attention: List[List[int]] = []
    for ex in examples:
        ids = list(ex["input_ids"])
        lab = list(ex["labels"])
        pad = max_len - len(ids)
        input_ids.append(ids + [pad_token_id] * pad)
        labels.append(lab + [IGNORE_INDEX] * pad)
        attention.append([1] * len(ids) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention, dtype=torch.long),
    }


def _batch_metrics(loss: Any) -> Dict[str, float]:
    """Turn a loss tensor into a plain float dict."""
    return {"loss": float(loss.detach().item())}


def train_sft(
    records: Sequence[Any],
    config: SftConfig,
    model_config: Optional[ModelConfig] = None,
    *,
    use_trl: bool = False,
) -> Dict[str, Any]:
    """Fine-tune the model on ``records``.

    The training loop is implemented directly with ``torch``: AdamW with a
    linear warmup and linear decay, gradient accumulation and gradient-norm
    clipping.  ``trl`` is used only when ``use_trl`` is True *and* the
    package is importable.

    Parameters
    ----------
    records:
        The training records.
    config:
        The training configuration.
    model_config:
        The model configuration; a default one is built from the base model
        name when omitted.
    use_trl:
        Whether to delegate to ``trl`` when it is available.

    Returns
    -------
    A dict of metrics: the final loss, the number of steps, the number of
    examples and the output directory.
    """
    _set_seed(config.seed)

    if model_config is None:
        raise ValueError("train_sft needs a model_config (with a base_model)")
    model_config = ModelConfig(**{**model_config.to_dict(),
                                   "lora_target_modules": tuple(model_config.lora_target_modules),
                                   "use_lora": config.use_lora and model_config.use_lora})

    tokenizer = load_tokenizer(model_config)
    dataset = build_sft_dataset(records, tokenizer, model_config)
    examples = as_example_list(dataset)
    if not examples:
        raise ValueError("train_sft received no training examples")

    if use_trl:
        result = _train_with_trl(examples, records, config, model_config)
        if result is not None:
            return result

    return _train_with_torch(examples, tokenizer, config, model_config)


def _train_with_torch(
    examples: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    config: SftConfig,
    model_config: ModelConfig,
) -> Dict[str, Any]:
    """The manual training loop."""
    import torch

    device = _device()
    model = load_model(model_config, for_training=True)
    model.to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("the model has no trainable parameters")

    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate)

    batch_size = max(1, int(config.per_device_train_batch_size))
    accum = max(1, int(config.gradient_accumulation_steps))
    steps_per_epoch = max(1, math.ceil(len(examples) / batch_size))
    num_epochs = max(1, int(math.ceil(config.num_train_epochs)))
    total_micro_steps = steps_per_epoch * num_epochs
    total_optimizer_steps = max(1, total_micro_steps // accum)
    warmup_steps = int(config.warmup_ratio * total_optimizer_steps)
    scheduler = _build_scheduler(optimizer, warmup_steps, total_optimizer_steps)

    pad_token_id = getattr(tokenizer, "pad_token_id", 0)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", 0)

    use_amp = bool(config.bf16) and device.type == "cuda"
    history: List[Dict[str, float]] = []
    running_loss = 0.0
    running_steps = 0
    optimizer_steps = 0
    started = time.perf_counter()

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(num_epochs):
        order = list(range(len(examples)))
        random.Random(config.seed + epoch).shuffle(order)
        micro_step = 0
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            batch = _collate([examples[i] for i in indices], int(pad_token_id))
            batch = {k: v.to(device) for k, v in batch.items()}

            with _autocast_context(device, use_amp):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                loss = outputs.loss
            if loss is None:
                raise RuntimeError("the model did not return a loss")

            (loss / accum).backward()
            running_loss += float(loss.detach().item())
            running_steps += 1
            micro_step += 1

            if micro_step % accum == 0 or start + batch_size >= len(order):
                torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1

                if optimizer_steps % max(1, int(config.logging_steps)) == 0:
                    mean_loss = running_loss / max(1, running_steps)
                    history.append(
                        {
                            "step": float(optimizer_steps),
                            "epoch": float(epoch + 1),
                            "loss": mean_loss,
                            "lr": float(scheduler.get_last_lr()[0]),
                        }
                    )
                    running_loss = 0.0
                    running_steps = 0

            if config.save_strategy == "steps" and optimizer_steps % max(1, int(config.logging_steps)) == 0:
                save_model(model, tokenizer, os.path.join(config.output_dir, f"step-{optimizer_steps}"))

    final_loss = history[-1]["loss"] if history else float("nan")
    save_model(model, tokenizer, config.output_dir)

    return {
        "final_loss": final_loss,
        "num_examples": len(examples),
        "num_epochs": num_epochs,
        "optimizer_steps": optimizer_steps,
        "warmup_steps": warmup_steps,
        "output_dir": config.output_dir,
        "runtime_seconds": time.perf_counter() - started,
        "history": history,
    }


def _train_with_trl(
    examples: Sequence[Mapping[str, Any]],
    records: Sequence[Any],
    config: SftConfig,
    model_config: ModelConfig,
) -> Optional[Dict[str, Any]]:
    """Delegate to ``trl`` when it is available; otherwise return None."""
    try:
        from trl import SFTConfig as TrlSftConfig
        from trl import SFTTrainer
    except ImportError:
        return None

    tokenizer = load_tokenizer(model_config)
    model = load_model(model_config, for_training=True)

    # The keyword arguments of ``SFTConfig`` differ between the versions of
    # trl: the truncation length is ``max_seq_length`` up to trl 0.15.2,
    # ``max_length`` from trl 0.16.0, and the old name was removed in
    # trl 0.20.0.  Only the arguments that this version really accepts are
    # passed, so that the stage starts on every box.
    wanted: Dict[str, Any] = {
        "output_dir": config.output_dir,
        "num_train_epochs": config.num_train_epochs,
        "per_device_train_batch_size": config.per_device_train_batch_size,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "learning_rate": config.learning_rate,
        "warmup_ratio": config.warmup_ratio,
        "logging_steps": config.logging_steps,
        "save_strategy": config.save_strategy,
        "max_grad_norm": config.max_grad_norm,
        "bf16": config.bf16,
        "seed": config.seed,
    }
    length = getattr(config, "max_seq_length", None) or getattr(
        model_config, "max_seq_length", None
    )
    if length:
        # The examples were built with this bound, so trl has to use the
        # same one.  The name of the argument depends on the version.
        wanted[_length_keyword(TrlSftConfig)] = length

    trl_config = TrlSftConfig(**_filter_config_kwargs(TrlSftConfig, wanted))

    # Newer versions of trl want a ``datasets.Dataset``; the older ones
    # accept a plain list.  A list of dicts is turned into a Dataset when
    # the package is there, and the list is kept otherwise.
    train_dataset: Any = list(examples)
    try:
        import datasets as _datasets

        train_dataset = _datasets.Dataset.from_list(train_dataset)
    except Exception:  # pragma: no cover - datasets is optional
        pass

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": trl_config,
        "train_dataset": train_dataset,
    }
    # Newer trl versions renamed `tokenizer` to `processing_class`.
    try:
        trainer = SFTTrainer(processing_class=tokenizer, **trainer_kwargs)
    except TypeError:
        trainer = SFTTrainer(tokenizer=tokenizer, **trainer_kwargs)
    train_result = trainer.train()
    trainer.save_model(config.output_dir)
    save_model(model, tokenizer, config.output_dir)

    metrics = dict(getattr(train_result, "metrics", {}) or {})
    metrics.setdefault("num_examples", len(examples))
    metrics["output_dir"] = config.output_dir
    return metrics


def evaluate_sft_loss(
    records: Sequence[Any],
    model: Any,
    tokenizer: Any,
    model_config: Optional[ModelConfig] = None,
) -> Dict[str, Any]:
    """Compute the mean token-level cross-entropy on the assistant tokens.

    The evaluation is done without gradients and in ``eval`` mode, so the
    model state is not modified.  The returned dict has the keys ``loss`` and
    ``num_examples``.
    """
    import torch

    if model_config is None:
        raise ValueError("evaluate_sft_loss needs a model_config")
    dataset = build_sft_dataset(records, tokenizer, model_config)
    examples = as_example_list(dataset)
    if not examples:
        return {"loss": 0.0, "num_examples": 0}

    device = _device()
    was_training = bool(getattr(model, "training", False))
    model.eval()
    model.to(device)

    pad_token_id = getattr(tokenizer, "pad_token_id", 0)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", 0)

    total_loss = 0.0
    total_tokens = 0
    try:
        with torch.no_grad():
            for ex in examples:
                ids = list(ex["input_ids"])
                labels = list(ex["labels"])
                if not any(label != IGNORE_INDEX for label in labels):
                    continue
                input_ids = torch.tensor([ids], dtype=torch.long, device=device)
                label_ids = torch.tensor([labels], dtype=torch.long, device=device)
                outputs = model(input_ids=input_ids, labels=label_ids)
                loss = outputs.loss
                if loss is None:
                    continue
                num_target = sum(1 for label in labels if label != IGNORE_INDEX)
                if num_target == 0:
                    continue
                total_loss += float(loss.detach().item()) * num_target
                total_tokens += num_target
    finally:
        if was_training:
            model.train()

    mean_loss = total_loss / total_tokens if total_tokens else 0.0
    return {"loss": mean_loss, "num_examples": len(examples)}


__all__ = [
    "SftConfig",
    "train_sft",
    "evaluate_sft_loss",
    "IGNORE_INDEX",
]
