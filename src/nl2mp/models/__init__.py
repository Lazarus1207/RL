"""Model loading, LoRA configuration and SFT dataset construction.

This module is the thin, dependency-light layer between the ``nl2mp`` data
pipeline and a Hugging Face causal language model.  Two properties matter:

* **Import safety.**  ``transformers``, ``peft``, ``trl`` and ``datasets`` are
  *optional* dependencies of this project.  Every one of them is imported
  lazily inside a function, so ``import nl2mp.models`` succeeds on a machine
  that has no training stack at all.
* **Canonical targets.**  The supervised target of an example is the
  canonical JSON of the reference specification, in exactly the form that
  :func:`nl2mp.ir.parser.parse_model_ir` accepts.  A model trained on
  anything else learns a format the verifier will reject.

The canonical JSON is produced by :func:`nl2mp.ir.serialize.ir_to_dict`, which
emits a fixed key order, and is then filtered against the registered task
scope: sections that do not belong to the task (for example ``equations`` for
an LP problem) are removed, because the parser rejects unknown top-level
fields.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..ir.model import ModelIR
from ..ir.serialize import ir_to_dict
from ..prompts import Prompt, build_prompt_from_record
from ..specs.registry import get_scope

#: The default LoRA target modules for causal language models.
DEFAULT_LORA_TARGET_MODULES: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


@dataclass
class ModelConfig:
    """Configuration of the base model and of the LoRA adapter.

    Attributes
    ----------
    base_model:
        The Hugging Face model id (or local path) to load.
    max_seq_length:
        The maximum number of tokens of one training example.
    lora_r, lora_alpha, lora_dropout:
        The rank, the scaling and the dropout of the LoRA adapter.
    lora_target_modules:
        The linear modules the adapter is attached to.
    dtype:
        The torch dtype name, e.g. ``"bfloat16"`` or ``"float16"``.
    attn_implementation:
        The attention implementation passed to ``from_pretrained``.
    trust_remote_code:
        Whether remote code execution is allowed for custom architectures.
    use_lora:
        Whether the model is wrapped in a LoRA adapter for training.
    gradient_checkpointing:
        Whether gradient checkpointing is enabled for training.
    device:
        Where the model is loaded.  An empty string means "stay where
        ``from_pretrained`` put the model", which is the CPU.  The callers
        that want the GPU pass ``"cuda"`` explicitly.

        This is deliberately not automatic: ``from_pretrained`` always
        loads on the CPU, and a generation that silently stays on the CPU
        is one to two orders of magnitude slower than the same generation
        on the GPU.  The callers that matter (the rollout, the training
        loop and the evaluation) all pass a device explicitly.
    """

    base_model: str
    max_seq_length: int = 4096
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: Tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    trust_remote_code: bool = True
    use_lora: bool = True
    gradient_checkpointing: bool = True
    device: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly view of the configuration."""
        data = asdict(self)
        data["lora_target_modules"] = list(self.lora_target_modules)
        return data


# --- dtype helpers ----------------------------------------------------------


def resolve_dtype(dtype: str) -> Any:
    """Map a dtype name onto a ``torch.dtype``.

    ``torch`` is imported lazily so that this module stays importable
    without the training stack.
    """
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "float": torch.float32,
    }
    try:
        return mapping[str(dtype).strip().lower()]
    except KeyError:
        raise ValueError(
            f"unsupported dtype {dtype!r}; expected one of {sorted(set(mapping))}"
        ) from None


def resolve_device(device: str = "") -> Any:
    """Map a device name onto a ``torch.device``.

    An empty string, ``"auto"`` or ``"cuda"`` means "use the GPU when one is
    available".  ``"cpu"`` is honoured literally.  ``None`` is returned when
    no device can be determined, so that the caller can leave the model
    where it is.

    The mapping is intentionally forgiving: a machine that has no CUDA
    build of ``torch`` must not fail at load time, it must simply keep
    running on the CPU.
    """
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is optional
        return None

    name = str(device or "").strip().lower()
    if name in ("", "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and (
            torch.backends.mps.is_available()
        ):
            return torch.device("mps")
        return torch.device("cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        return torch.device(name)
    except (RuntimeError, ValueError):
        return torch.device("cpu")


# --- loading ----------------------------------------------------------------


def load_tokenizer(config: ModelConfig) -> Any:
    """Load the tokenizer of ``config.base_model``.

    The pad token falls back to the end-of-sequence token and the padding
    side is set to ``"right"``, which is what the training loop expects.  The
    padding side is switched to ``"left"`` by the generators, which need the
    continuation to start at the last position.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config.base_model,
        trust_remote_code=config.trust_remote_code,
    )
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_model(config: ModelConfig, *, for_training: bool) -> Any:
    """Load the causal language model described by ``config``.

    Parameters
    ----------
    config:
        The model configuration.
    for_training:
        When True the model is prepared for supervised fine-tuning: a LoRA
        adapter is attached (when ``config.use_lora``), gradient
        checkpointing is enabled and the KV cache is switched off.

    Returns
    -------
    The model (possibly wrapped in a PEFT adapter).
    """
    import torch
    from nl2mp.training.compat import from_pretrained_causal_lm

    kwargs: Dict[str, Any] = {
        "trust_remote_code": config.trust_remote_code,
    }
    if config.attn_implementation:
        kwargs["attn_implementation"] = config.attn_implementation

    # The dtype keyword differs between the versions of transformers, so the
    # loader takes care of it.
    model = from_pretrained_causal_lm(
        config.base_model, dtype=resolve_dtype(config.dtype), **kwargs
    )

    # The model is loaded on the CPU by ``from_pretrained``.  When a device
    # is requested it is moved there here, so that every consumer (the
    # trainer, the rollout and the evaluation) samples on the GPU and not
    # on the CPU.  Without this the generation would silently run on the
    # CPU, which is one to two orders of magnitude slower.
    if config.device:
        target_device = resolve_device(config.device)
        if target_device is not None:
            try:
                model = model.to(target_device)
            except (RuntimeError, ValueError):  # pragma: no cover - exotic backends
                pass

    if for_training and config.use_lora:
        from peft import LoraConfig, TaskType, get_peft_model

        lora_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=list(config.lora_target_modules),
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)

    if for_training:
        if config.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            # The reentrant checkpointing implementation detaches the graph
            # between the checkpointed blocks, so the gradients never reach
            # the adapter and the backward pass fails with "element 0 of
            # tensors does not require grad and does not have a grad_fn". The
            # non-reentrant implementation keeps the graph connected, so it
            # is requested explicitly.
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            # The embedding output does not require grad on its own, so the
            # first checkpointed block would still start from a detached
            # tensor. This hook makes the embedding layer emit a tensor that
            # requires grad, which is what PEFT asks for.
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        try:
            model.config.use_cache = False
        except AttributeError:  # pragma: no cover - exotic model wrappers
            pass
        model.train()
    else:
        model.eval()

    return model


# --- canonical targets ------------------------------------------------------


def _as_mapping(record: Any) -> Mapping[str, Any]:
    """Return a mapping view of a record, be it a dataclass or a dict."""
    if isinstance(record, Mapping):
        return record
    to_dict = getattr(record, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    raise TypeError(f"cannot interpret {type(record).__name__} as a data record")


def reference_ir_of(record: Any) -> ModelIR:
    """Rebuild the reference specification of a data record."""
    if hasattr(record, "reference_ir") and callable(record.reference_ir):
        return record.reference_ir()
    mapping = _as_mapping(record)
    return ModelIR.from_dict(mapping["reference"])


def canonical_target_json(record: Any) -> str:
    """Return the canonical JSON target of a data record.

    The result is the compact, deterministic JSON of the reference
    specification, restricted to the sections that the task scope allows, so
    that it is *exactly* what
    :func:`nl2mp.ir.parser.parse_model_ir` accepts.
    """
    ir = reference_ir_of(record)
    scope = get_scope(ir.task_type)
    data = ir_to_dict(ir)
    filtered: Dict[str, Any] = {}
    for key, value in data.items():
        if key not in scope.allowed_top_level:
            continue
        if isinstance(value, (list, dict)) and len(value) == 0:
            # An empty section is optional; leaving it out keeps the target
            # minimal and the parser happy.
            continue
        filtered[key] = value
    return json.dumps(filtered, ensure_ascii=False, indent=None, sort_keys=False)


def build_prompt_for(record: Any) -> Prompt:
    """Build the prompt of a data record."""
    return build_prompt_from_record(_as_mapping(record))


# --- dataset construction ---------------------------------------------------


def _render_prompt_text(tokenizer: Any, messages: Sequence[Mapping[str, str]]) -> str:
    """Render the prompt part as text.

    The tokenizer's chat template is used when it has one; otherwise a plain
    ``<|role|>`` layout is used, which every causal tokenizer can encode.
    """
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=True
        )
    parts: List[str] = []
    for message in messages:
        parts.append(f"<|{message['role']}|>\n{message['content']}\n")
    parts.append("<|assistant|>\n")
    return "".join(parts)


def _encode(tokenizer: Any, text: str) -> List[int]:
    """Encode a string into token ids without adding special tokens."""
    encoded = tokenizer(text, add_special_tokens=False)
    return list(encoded["input_ids"])


def build_sft_dataset(
    records: Sequence[Any],
    tokenizer: Any,
    config: ModelConfig,
) -> Any:
    """Build the supervised fine-tuning dataset.

    Each example is a dict with the keys ``input_ids``, ``labels`` and
    ``prompt_len``.  The prompt tokens are masked out with ``-100``, so the
    loss is computed on the assistant tokens only.

    Parameters
    ----------
    records:
        The data records; each must expose ``text``, ``task_id`` and a
        reference specification.
    tokenizer:
        The tokenizer of the base model.
    config:
        The model configuration; ``max_seq_length`` bounds the examples.

    Returns
    -------
    A ``datasets.Dataset`` when the optional ``datasets`` package is
    installed, otherwise a plain list of dicts (which the caller can wrap
    with ``datasets.Dataset.from_list``).
    """
    examples: List[Dict[str, Any]] = []
    max_len = int(config.max_seq_length)
    eos_id = getattr(tokenizer, "eos_token_id", None)

    for record in records:
        prompt = build_prompt_for(record)
        target = canonical_target_json(record)

        prompt_ids = _encode(tokenizer, _render_prompt_text(tokenizer, prompt.as_messages()))
        target_ids = _encode(tokenizer, target)
        if eos_id is not None:
            target_ids = target_ids + [int(eos_id)]

        # Truncate so that the example fits the budget.  The target is kept
        # in full if possible, because it carries the learning signal.
        if len(prompt_ids) + len(target_ids) > max_len:
            if len(target_ids) >= max_len:
                prompt_ids = []
                target_ids = target_ids[:max_len]
            else:
                keep = max_len - len(target_ids)
                prompt_ids = prompt_ids[:keep]
                target_ids = target_ids[: max_len - len(prompt_ids)]

        input_ids = prompt_ids + target_ids
        labels = [-100] * len(prompt_ids) + list(target_ids)
        examples.append(
            {
                "input_ids": input_ids,
                "labels": labels,
                "prompt_len": len(prompt_ids),
            }
        )

    try:  # pragma: no cover - depends on the optional dependency
        import datasets as _datasets
    except ImportError:
        return examples
    return _datasets.Dataset.from_list(examples)


def as_example_list(dataset: Any) -> List[Dict[str, Any]]:
    """Normalise a dataset object into a list of example dicts."""
    if isinstance(dataset, list):
        return dataset
    to_list = getattr(dataset, "to_list", None)
    if callable(to_list):
        return list(to_list())
    return list(dataset)


# --- saving -----------------------------------------------------------------


def save_model(model: Any, tokenizer: Any, output_dir: str) -> str:
    """Save the model and its tokenizer, plus a small model card.

    The card records the model name, the configuration and a timestamp, so
    that a saved checkpoint can be traced back to the run that produced it.
    """
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(output_dir)

    model_config = getattr(model, "config", None)
    base_model = getattr(model, "name_or_path", None) or getattr(
        model_config, "_name_or_path", ""
    )
    card: Dict[str, Any] = {
        "base_model": base_model,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model_config": {
            key: value
            for key, value in vars(model_config).items()
            if isinstance(value, (str, int, float, bool, list, tuple, type(None)))
        }
        if model_config is not None
        else {},
        "torch_dtype": str(getattr(model_config, "dtype", "")) if model_config else "",
    }
    with open(os.path.join(output_dir, "nl2mp_model_card.json"), "w", encoding="utf-8") as handle:
        json.dump(card, handle, ensure_ascii=False, indent=2)
    return output_dir


__all__ = [
    "ModelConfig",
    "DEFAULT_LORA_TARGET_MODULES",
    "resolve_dtype",
    "load_tokenizer",
    "load_model",
    "canonical_target_json",
    "reference_ir_of",
    "build_prompt_for",
    "build_sft_dataset",
    "as_example_list",
    "save_model",
]
