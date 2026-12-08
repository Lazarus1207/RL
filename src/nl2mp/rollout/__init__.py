"""Candidate generation for the rollout stage.

The rollout stage turns a prompt into *several* candidate model outputs per
problem.  The candidates are the samples that the verifier scores and that
the GRPO trainer contrasts against each other, so the generator must be
pluggable: the same pipeline has to run with vLLM on a GPU box and with a
dependency-free stub on a laptop.

Three generators are provided:

``HuggingFaceGenerator``
    Uses ``transformers``' ``generate`` with sampling.  This is the default
    on a single GPU.
``VLLMGenerator``
    Uses vLLM for high-throughput sampling.  It raises a clear
    ``RuntimeError`` when vLLM is not installed.
``EchoGenerator``
    A deterministic, dependency-free generator used by the tests and by the
    smoke test of the pipeline.  It needs no torch at all.

Every module in this package keeps its heavy imports *inside* the functions,
so ``import nl2mp.rollout`` works on a machine without a training stack.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..prompts import ProblemPrompt, Prompt


@dataclass
class RolloutConfig:
    """Configuration of one rollout.

    Attributes
    ----------
    num_samples:
        How many candidates are drawn per problem.
    max_new_tokens:
        The maximum number of generated tokens per candidate.
    temperature, top_p:
        The sampling parameters.
    seed:
        The seed of the sampling; the same seed gives the same candidates.
    stop_strings:
        The strings that end the generation.
    batch_size:
        How many prompts are generated in one batch.
    """

    num_samples: int = 8
    max_new_tokens: int = 2048
    temperature: float = 1.0
    top_p: float = 0.95
    seed: int = 0
    stop_strings: Tuple[str, ...] = ("```",)
    batch_size: int = 8

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly view of the configuration."""
        return {
            "num_samples": self.num_samples,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "seed": self.seed,
            "stop_strings": list(self.stop_strings),
            "batch_size": self.batch_size,
        }


@dataclass
class Candidate:
    """One generated candidate for one problem.

    Attributes
    ----------
    candidate_id:
        A unique id, unique within one problem.
    problem_id:
        The id of the problem the candidate belongs to.
    text:
        The raw text of the candidate.
    finish_reason:
        ``"stop"`` when a stop string was hit, ``"length"`` when the token
        budget ran out.
    tokens:
        The number of generated tokens.
    """

    candidate_id: str
    problem_id: str
    text: str
    finish_reason: str = "stop"
    tokens: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly view of the candidate."""
        return {
            "candidate_id": self.candidate_id,
            "problem_id": self.problem_id,
            "text": self.text,
            "finish_reason": self.finish_reason,
            "tokens": self.tokens,
        }


class BaseGenerator(ABC):
    """The interface every generator implements."""

    @abstractmethod
    def generate(
        self, prompts: Sequence[Prompt], config: RolloutConfig
    ) -> List[List[Candidate]]:
        """Generate ``config.num_samples`` candidates for every prompt.

        Returns
        -------
        One list of candidates per prompt, in the order of the prompts.
        """
        raise NotImplementedError


# --- helpers ----------------------------------------------------------------


def _render_prompt_text(tokenizer: Any, prompt: Prompt) -> str:
    """Render a prompt as text, using the chat template when there is one."""
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            prompt.as_messages(), tokenize=False, add_generation_prompt=True
        )
    return (
        f"<|system|>\n{prompt.system}\n"
        f"<|user|>\n{prompt.user}\n"
        "<|assistant|>\n"
    )


def _truncate_at_stop(text: str, stop_strings: Sequence[str]) -> str:
    """Cut the text at the first stop string."""
    cut = len(text)
    for stop in stop_strings:
        if not stop:
            continue
        index = text.find(stop)
        if index != -1:
            cut = min(cut, index)
    return text[:cut]


# --- Hugging Face -----------------------------------------------------------


class HuggingFaceGenerator(BaseGenerator):
    """Sample candidates with ``transformers``.

    The generator owns the model and the tokenizer.  Both are loaded lazily,
    so constructing the generator does not need ``transformers`` to be
    installed.
    """

    def __init__(
        self,
        model: Any = None,
        tokenizer: Any = None,
        model_config: Any = None,
        *,
        base_model: str = "",
        adapter_path: str = "",
        device: str = "",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_config = model_config
        self.base_model = base_model
        self.adapter_path = adapter_path
        self.device = device

    # --- loading ---------------------------------------------------------

    def _ensure_loaded(self) -> Tuple[Any, Any]:
        """Load the model and the tokenizer if they are not set yet.

        The model may be given as a path, in which case a
        :class:`ModelConfig` is built for it.  When an ``adapter_path`` is
        given, the adapter is loaded on top of the base model, so that the
        RL checkpoint can be sampled without a separate merge step.
        """
        if self.model is None or self.tokenizer is None:
            path = self.base_model or (
                self.model if isinstance(self.model, str) else ""
            )
            if self.model_config is None and path:
                from ..models import ModelConfig

                self.model_config = ModelConfig(base_model=path)
            if self.model_config is None:
                raise ValueError(
                    "HuggingFaceGenerator needs either a model/tokenizer or a "
                    "model_config to load them from"
                )
            if self.device:
                # The loader has to know where to put the model, because
                # ``from_pretrained`` always loads on the CPU.
                self.model_config.device = self.device
            else:
                # No device was requested, so the GPU is used when there is
                # one.  Generating on the CPU is one to two orders of
                # magnitude slower, which would make the evaluation
                # unbearable.
                self.model_config.device = "auto"
            from ..models import load_model, load_tokenizer

            self.tokenizer = load_tokenizer(self.model_config)
            self.model = load_model(self.model_config, for_training=False)
            if self.adapter_path:
                self._attach_adapter(self.adapter_path)
        return self.model, self.tokenizer

    def _prepare_for_sampling(self, model: Any) -> None:
        """Put the shared policy model into the sampling state.

        The RL policy is trained with gradient checkpointing and with the
        KV cache switched off, because the training step needs both.  The
        rollout needs the opposite: the KV cache on, so that the sampling
        is not quadratic in the number of generated tokens, and the model in
        evaluation mode, so that dropout is off.  The switch is undone when
        the training step runs again.
        """
        try:
            model.config.use_cache = True
        except AttributeError:  # pragma: no cover - exotic model wrappers
            pass
        model.eval()

    def _restore_after_sampling(self, model: Any) -> None:
        """Undo :meth:`_prepare_for_sampling` before the training step."""
        try:
            model.config.use_cache = False
        except AttributeError:  # pragma: no cover - exotic model wrappers
            pass
        model.train()

    def _attach_adapter(self, adapter_path: str) -> None:
        """Load a LoRA adapter on top of the loaded model."""
        from peft import PeftModel

        self.model = PeftModel.from_pretrained(self.model, adapter_path)
        self.model.eval()

    # --- generation ------------------------------------------------------

    def generate(
        self, prompts: Sequence[Prompt], config: RolloutConfig
    ) -> List[List[Candidate]]:
        """Sample ``config.num_samples`` candidates for every prompt."""
        import torch

        model, tokenizer = self._ensure_loaded()
        device = next(model.parameters()).device
        # Generation needs the continuation at the end of the sequence, so the
        # padding must be on the left.
        previous_side = getattr(tokenizer, "padding_side", "right")
        tokenizer.padding_side = "left"
        # The policy is shared with the trainer, so the sampling state has to
        # be set before the first token is generated.
        self._prepare_for_sampling(model)
        try:
            return self._generate(prompts, config, model, tokenizer, device, torch)
        finally:
            tokenizer.padding_side = previous_side
            self._restore_after_sampling(model)

    def _generate(
        self,
        prompts: Sequence[Prompt],
        config: RolloutConfig,
        model: Any,
        tokenizer: Any,
        device: Any,
        torch: Any,
    ) -> List[List[Candidate]]:
        """The batching loop of the generation."""
        results: List[List[Candidate]] = []
        batch_size = max(1, int(config.batch_size))
        for start in range(0, len(prompts), batch_size):
            chunk = list(prompts[start : start + batch_size])
            for prompt, candidates in zip(chunk, self._generate_batch(chunk, config, model, tokenizer, device, torch)):
                results.append(candidates)
        return results

    def _generate_batch(
        self,
        prompts: Sequence[Prompt],
        config: RolloutConfig,
        model: Any,
        tokenizer: Any,
        device: Any,
        torch: Any,
    ) -> List[List[Candidate]]:
        """Sample the candidates of one batch of prompts."""
        texts = [_render_prompt_text(tokenizer, prompt) for prompt in prompts]
        encoded = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        encoded = {k: v.to(device) for k, v in encoded.items()}

        num_samples = max(1, int(config.num_samples))
        all_outputs: List[List[Candidate]] = [[] for _ in prompts]
        for sample_index in range(num_samples):
            # A per-call seed keeps the run reproducible while still drawing
            # different samples inside one group.
            torch.manual_seed(int(config.seed) + sample_index)
            generated = model.generate(
                **encoded,
                do_sample=True,
                temperature=float(config.temperature),
                top_p=float(config.top_p),
                max_new_tokens=int(config.max_new_tokens),
                pad_token_id=getattr(tokenizer, "pad_token_id", None),
                eos_token_id=getattr(tokenizer, "eos_token_id", None),
            )
            prompt_length = encoded["input_ids"].shape[1]
            for prompt_index, sequence in enumerate(generated):
                new_tokens = sequence[prompt_length:]
                text = tokenizer.decode(new_tokens, skip_special_tokens=True)
                finish_reason = "length"
                if int(new_tokens.shape[0]) < int(config.max_new_tokens):
                    finish_reason = "stop"
                text = _truncate_at_stop(text, config.stop_strings)
                candidate = Candidate(
                    candidate_id=f"cand-{sample_index}",
                    problem_id="",
                    text=text,
                    finish_reason=finish_reason,
                    tokens=int(new_tokens.shape[0]),
                )
                all_outputs[prompt_index].append(candidate)
        return all_outputs


# --- vLLM -------------------------------------------------------------------


class VLLMGenerator(BaseGenerator):
    """Sample candidates with vLLM.

    vLLM is an optional dependency; the import happens inside
    :meth:`generate` so that the module stays importable without it.
    """

    def __init__(
        self,
        model: Any = None,
        tokenizer: Any = None,
        model_config: Any = None,
        *,
        lora_path: Optional[str] = "",
        base_model: str = "",
        **engine_kwargs: Any,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_config = model_config
        self.lora_path = lora_path
        self.base_model = base_model
        self.engine_kwargs = engine_kwargs
        self._llm: Any = None

    def _ensure_loaded(self) -> Any:
        """Load the vLLM engine on first use."""
        if self._llm is not None:
            return self._llm
        try:
            from vllm import LLM
        except ImportError as exc:
            raise RuntimeError(
                "vLLM is not installed. Install it with "
                "`pip install vllm` (or `pip install vllm-cpu` on a CPU-only "
                "machine) to use VLLMGenerator, or use HuggingFaceGenerator "
                "instead."
            ) from exc

        base_model = ""
        if self.model_config is not None:
            base_model = getattr(self.model_config, "base_model", "") or ""
        if not base_model:
            base_model = self.base_model
        if not base_model:
            raise ValueError(
                "VLLMGenerator needs the base model: pass base_model=... or a "
                "model_config with a base_model"
            )
        kwargs = dict(self.engine_kwargs)
        if self.lora_path:
            kwargs["enable_lora"] = True
        self._llm = LLM(model=base_model, **kwargs)
        return self._llm

    def generate(
        self, prompts: Sequence[Prompt], config: RolloutConfig
    ) -> List[List[Candidate]]:
        """Sample candidates with the vLLM engine."""
        llm = self._ensure_loaded()
        try:
            from vllm import SamplingParams
        except ImportError as exc:  # pragma: no cover - guarded above
            raise RuntimeError(
                "vLLM is installed but `SamplingParams` could not be imported; "
                "please reinstall vLLM."
            ) from exc

        params = SamplingParams(
            n=max(1, int(config.num_samples)),
            temperature=float(config.temperature),
            top_p=float(config.top_p),
            max_tokens=int(config.max_new_tokens),
            stop=list(config.stop_strings) or None,
            seed=int(config.seed),
        )

        request_texts = []
        for prompt in prompts:
            if self.tokenizer is not None:
                request_texts.append(_render_prompt_text(self.tokenizer, prompt))
            else:
                request_texts.append(prompt.as_plain())

        outputs = llm.generate(request_texts, params)
        results: List[List[Candidate]] = []
        for index, output in enumerate(outputs):
            candidates: List[Candidate] = []
            for sample_index, completion in enumerate(output.outputs):
                text = completion.text
                finish_reason = "stop"
                if getattr(completion, "finish_reason", None) == "length":
                    finish_reason = "length"
                token_ids = getattr(completion, "token_ids", None) or []
                candidates.append(
                    Candidate(
                        candidate_id=f"cand-{sample_index}",
                        problem_id="",
                        text=text,
                        finish_reason=finish_reason,
                        tokens=len(token_ids),
                    )
                )
            results.append(candidates)
        return results


# --- echo -------------------------------------------------------------------


#: The deliberately malformed output of the echo generator.
MALFORMED_OUTPUT = "{not valid json: the model produced prose instead of a model"


class EchoGenerator(BaseGenerator):
    """A deterministic, dependency-free generator.

    Given a lookup from ``problem_id`` to the reference specification, the
    generator returns the canonical JSON of that reference, which the
    verifier accepts.  Without a lookup entry it returns a deliberately
    malformed string, which the verifier rejects.  This makes it possible to
    smoke-test the whole rollout -> verify -> reward pipeline without a GPU,
    a model or even torch.

    The lookup is consulted with the ``problem_id`` carried by the prompt;
    a prompt without an id is matched by its user text.
    """

    def __init__(
        self,
        reference_lookup: Optional[Mapping[str, Any]] = None,
        *,
        texts: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.reference_lookup: Dict[str, Any] = dict(reference_lookup or {})
        self.texts: Dict[str, str] = dict(texts or {})

    def _lookup(self, prompt: Prompt) -> Optional[Any]:
        """Find the reference of a prompt, by id or by text."""
        problem_id = getattr(prompt, "problem_id", None)
        if problem_id and problem_id in self.reference_lookup:
            return self.reference_lookup[problem_id]
        if prompt.user in self.texts:
            return self.texts[prompt.user]
        return None

    def generate(
        self, prompts: Sequence[Prompt], config: RolloutConfig
    ) -> List[List[Candidate]]:
        """Return the deterministic candidates of every prompt."""
        results: List[List[Candidate]] = []
        for prompt in prompts:
            reference = self._lookup(prompt)
            if reference is None:
                text = MALFORMED_OUTPUT
            else:
                text = _canonical_json(reference)
            tokens = max(1, len(text) // 4)
            problem_id = getattr(prompt, "problem_id", "") or ""
            candidates = [
                Candidate(
                    candidate_id=f"cand-{index}",
                    problem_id=problem_id,
                    text=text,
                    finish_reason="stop",
                    tokens=tokens,
                )
                for index in range(max(1, int(config.num_samples)))
            ]
            results.append(candidates)
        return results


def _canonical_json(reference: Any) -> str:
    """Render a reference specification as the canonical JSON text."""
    if isinstance(reference, str):
        return reference
    from ..ir.model import ModelIR
    from ..ir.serialize import ir_to_dict
    from ..specs.registry import get_scope

    if isinstance(reference, ModelIR):
        ir = reference
    else:
        ir = ModelIR.from_dict(reference)
    scope = get_scope(ir.task_type)
    data = ir_to_dict(ir)
    filtered: Dict[str, Any] = {}
    for key, value in data.items():
        if key not in scope.allowed_top_level:
            continue
        if isinstance(value, (list, dict)) and len(value) == 0:
            continue
        filtered[key] = value
    return json.dumps(filtered, ensure_ascii=False, indent=None, sort_keys=False)


__all__ = [
    "RolloutConfig",
    "ProblemPrompt",
    "Candidate",
    "BaseGenerator",
    "HuggingFaceGenerator",
    "VLLMGenerator",
    "EchoGenerator",
    "MALFORMED_OUTPUT",
]
