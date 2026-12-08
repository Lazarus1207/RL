"""The RunManifest (section 16.2).

The manifest is the reproducibility record of one run.  It lists every
version, every hash and every budget that could change a result, so that a
later reader can tell *what exactly* was run.

The fields are grouped as in the framework:

    run_id, experiment_id
    base_model_id, base_model_revision
    tokenizer_revision, chat_template_hash, output_mode
    sft_checkpoint_hash, reference_checkpoint_hash
    adapter_config, trainable_parameter_names, trainable_parameter_count
    schema_version, normalizer_version, verifier_version, reward_version
    train_manifest_hash, dev_manifest_hash, test_manifest_hash
    training_framework_version, model_library_version, inference_backend_version
    symbolic_library_version, numerical_backend_version, CUDA / driver information
    sampling_config, logical_batch, microbatch, accumulation, G, length_limits
    loss_type, reward_scaling, beta, clip, optimizer, learning_rate_schedule
    random_seeds, selected_checkpoint_rule
    generated_tokens, verifier_calls, refill_cost, wall_time, peak_memory
    known_limitations, deviations_from_plan

The manifest is written as JSON next to the checkpoints it describes.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..specs.registry import (
    COMPILER_VERSION,
    DATA_VERSION,
    NORMALIZER_VERSION,
    PROMPT_VERSION,
    REWARD_VERSION,
    SCHEMA_VERSION,
    VERIFIER_VERSION,
)


def _library_version(name: str) -> str:
    """The version of an installed library, or ``"not installed"``."""
    try:
        module = __import__(name)
    except Exception:
        return "not installed"
    version = getattr(module, "__version__", "unknown")
    return str(version)


def _cuda_info() -> Dict[str, Any]:
    """The CUDA / driver information of the machine."""
    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    try:
        import torch

        info["torch"] = str(torch.__version__)
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = str(torch.version.cuda)
        if torch.cuda.is_available():
            info["gpu_count"] = int(torch.cuda.device_count())
            info["gpus"] = [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ]
            info["gpu_total_memory_gb"] = [
                round(
                    torch.cuda.get_device_properties(i).total_memory / (1024**3), 2
                )
                for i in range(torch.cuda.device_count())
            ]
    except Exception:
        info["torch"] = "not installed"
    return info


def hash_manifest_file(path: str) -> str:
    """The sha256 of a split file, or ``""`` when it does not exist."""
    if not path or not os.path.isfile(path):
        return ""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def hash_chat_template(tokenizer: Any) -> str:
    """A hash of the chat template, so that a template change is visible."""
    template = getattr(tokenizer, "chat_template", None)
    if not template:
        return ""
    return hashlib.sha256(str(template).encode("utf-8")).hexdigest()


def _git_revision() -> str:
    """The git revision of the working directory, when there is one."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return ""


@dataclass
class RunManifest:
    """The reproducibility record of one run."""

    run_id: str
    experiment_id: str

    # --- models ----------------------------------------------------------
    base_model_id: str = ""
    base_model_revision: str = ""
    tokenizer_revision: str = ""
    chat_template_hash: str = ""
    output_mode: str = "json"

    sft_checkpoint_hash: str = ""
    reference_checkpoint_hash: str = ""
    sft_adapter_path: str = ""
    sft_base_path: str = ""
    rl_adapter_path: str = ""

    adapter_config: Dict[str, Any] = field(default_factory=dict)
    trainable_parameter_names: List[str] = field(default_factory=list)
    trainable_parameter_count: int = 0

    # --- versions --------------------------------------------------------
    schema_version: str = SCHEMA_VERSION
    normalizer_version: str = NORMALIZER_VERSION
    verifier_version: str = VERIFIER_VERSION
    reward_version: str = REWARD_VERSION
    compiler_version: str = COMPILER_VERSION
    data_version: str = DATA_VERSION
    prompt_version: str = PROMPT_VERSION

    # --- data ------------------------------------------------------------
    train_manifest_hash: str = ""
    dev_manifest_hash: str = ""
    test_manifest_hash: str = ""
    train_count: int = 0
    dev_count: int = 0
    test_count: int = 0

    # --- libraries -------------------------------------------------------
    training_framework_version: str = "nl2mp-0.1.0"
    model_library_version: str = ""
    inference_backend_version: str = ""
    symbolic_library_version: str = ""
    numerical_backend_version: str = ""
    environment: Dict[str, Any] = field(default_factory=_cuda_info)
    git_revision: str = ""

    # --- sampling and batching -------------------------------------------
    sampling_config: Dict[str, Any] = field(default_factory=dict)
    logical_batch: int = 0
    microbatch: int = 0
    accumulation: int = 0
    num_generations: int = 0
    length_limits: Dict[str, Any] = field(default_factory=dict)

    # --- optimization ----------------------------------------------------
    loss_type: str = ""
    reward_scaling: str = "none"
    beta: float = 0.0
    clip: float = 0.0
    optimizer: str = ""
    learning_rate_schedule: str = ""
    learning_rate: float = 0.0
    task_quotas: Dict[str, int] = field(default_factory=dict)
    length_constant: float = 1.0

    # --- bookkeeping -----------------------------------------------------
    random_seeds: Dict[str, int] = field(default_factory=dict)
    selected_checkpoint_rule: str = ""

    generated_tokens: int = 0
    verifier_calls: int = 0
    refill_cost: int = 0
    wall_time_seconds: float = 0.0
    peak_memory_gb: float = 0.0

    known_limitations: List[str] = field(default_factory=list)
    deviations_from_plan: List[str] = field(default_factory=list)

    created_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "experiment_id": self.experiment_id,
            "created_at": self.created_at or datetime.now(timezone.utc).isoformat(),
            "base_model_id": self.base_model_id,
            "base_model_revision": self.base_model_revision,
            "tokenizer_revision": self.tokenizer_revision,
            "chat_template_hash": self.chat_template_hash,
            "output_mode": self.output_mode,
            "sft_checkpoint_hash": self.sft_checkpoint_hash,
            "reference_checkpoint_hash": self.reference_checkpoint_hash,
            "sft_adapter_path": self.sft_adapter_path,
            "sft_base_path": self.sft_base_path,
            "rl_adapter_path": self.rl_adapter_path,
            "adapter_config": dict(self.adapter_config),
            "trainable_parameter_names": list(self.trainable_parameter_names),
            "trainable_parameter_count": self.trainable_parameter_count,
            "schema_version": self.schema_version,
            "normalizer_version": self.normalizer_version,
            "verifier_version": self.verifier_version,
            "reward_version": self.reward_version,
            "compiler_version": self.compiler_version,
            "data_version": self.data_version,
            "prompt_version": self.prompt_version,
            "train_manifest_hash": self.train_manifest_hash,
            "dev_manifest_hash": self.dev_manifest_hash,
            "test_manifest_hash": self.test_manifest_hash,
            "train_count": self.train_count,
            "dev_count": self.dev_count,
            "test_count": self.test_count,
            "training_framework_version": self.training_framework_version,
            "model_library_version": self.model_library_version,
            "inference_backend_version": self.inference_backend_version,
            "symbolic_library_version": self.symbolic_library_version,
            "numerical_backend_version": self.numerical_backend_version,
            "environment": dict(self.environment),
            "git_revision": self.git_revision,
            "sampling_config": dict(self.sampling_config),
            "logical_batch": self.logical_batch,
            "microbatch": self.microbatch,
            "accumulation": self.accumulation,
            "num_generations": self.num_generations,
            "length_limits": dict(self.length_limits),
            "loss_type": self.loss_type,
            "reward_scaling": self.reward_scaling,
            "beta": self.beta,
            "clip": self.clip,
            "optimizer": self.optimizer,
            "learning_rate_schedule": self.learning_rate_schedule,
            "learning_rate": self.learning_rate,
            "task_quotas": dict(self.task_quotas),
            "length_constant": self.length_constant,
            "random_seeds": dict(self.random_seeds),
            "selected_checkpoint_rule": self.selected_checkpoint_rule,
            "generated_tokens": self.generated_tokens,
            "verifier_calls": self.verifier_calls,
            "refill_cost": self.refill_cost,
            "wall_time_seconds": round(float(self.wall_time_seconds), 3),
            "peak_memory_gb": round(float(self.peak_memory_gb), 3),
            "known_limitations": list(self.known_limitations),
            "deviations_from_plan": list(self.deviations_from_plan),
        }

    def save(self, path: str) -> str:
        """Write the manifest as JSON."""
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)
        return path

    @staticmethod
    def load(path: str) -> Dict[str, Any]:
        """Read a manifest back."""
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def collect_library_versions() -> Dict[str, str]:
        """The versions of the libraries that can change a result."""
        return {
            "transformers": _library_version("transformers"),
            "peft": _library_version("peft"),
            "trl": _library_version("trl"),
            "torch": _library_version("torch"),
            "vllm": _library_version("vllm"),
            "sympy": _library_version("sympy"),
            "numpy": _library_version("numpy"),
            "scipy": _library_version("scipy"),
            "pulp": _library_version("pulp"),
        }


__all__ = [
    "RunManifest",
    "hash_manifest_file",
    "hash_chat_template",
]
