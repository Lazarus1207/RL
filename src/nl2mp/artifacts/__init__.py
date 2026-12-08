"""Model export and artifact registry (M15, section 10).

Two deliverables:

**The exporter.**  It merges the LoRA adapters into the base weights and
writes a *self-contained* model directory that can be loaded with a plain
``AutoModelForCausalLM.from_pretrained`` call, with no PEFT dependency at
inference time.

**The artifact registry.**  Every exported model, dataset and evaluation run
is recorded with the hashes of its inputs, the versions of the components that
produced it, and the scores it achieved.  Section 10 requires that a result
can be traced back to exactly the code and data that produced it, so the
registry stores the schema, normalizer, verifier, compiler and reward
versions alongside the file hashes.

The registry is append-only: an existing entry is never silently overwritten.
Re-exporting the same directory with different content is recorded as a new
entry and flagged as a conflict.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..specs.registry import (
    COMPILER_VERSION,
    DATA_VERSION,
    NORMALIZER_VERSION,
    PROMPT_VERSION,
    REWARD_VERSION,
    SCHEMA_VERSION,
    VERIFIER_VERSION,
)


# --- hashing ----------------------------------------------------------------


def hash_file(path: str, *, chunk_size: int = 1 << 20) -> str:
    """The SHA-256 hash of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def hash_directory(path: str) -> str:
    """The SHA-256 hash of a directory's contents.

    The hash covers the relative path and the content of every file, sorted
    by path, so that the result does not depend on the file system order.
    """
    digest = hashlib.sha256()
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for name in sorted(files):
            full = os.path.join(root, name)
            relative = os.path.relpath(full, path).replace(os.sep, "/")
            digest.update(relative.encode("utf-8"))
            digest.update(b"\0")
            digest.update(hash_file(full).encode("ascii"))
            digest.update(b"\0")
    return digest.hexdigest()


def hash_json(data: Any) -> str:
    """The SHA-256 hash of a JSON-serializable object."""
    blob = json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def hash_text(text: str) -> str:
    """The SHA-256 hash of a string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- artifact entries -------------------------------------------------------


@dataclass
class ArtifactEntry:
    """One registry entry."""

    artifact_id: str
    kind: str
    """One of ``model``, ``dataset``, ``evaluation``, ``report``."""
    path: str
    created_at: str
    content_hash: str
    versions: Dict[str, str] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(data: Mapping[str, Any]) -> "ArtifactEntry":
        return ArtifactEntry(
            artifact_id=str(data["artifact_id"]),
            kind=str(data["kind"]),
            path=str(data["path"]),
            created_at=str(data.get("created_at", "")),
            content_hash=str(data.get("content_hash", "")),
            versions=dict(data.get("versions", {})),
            metadata=dict(data.get("metadata", {})),
            metrics=dict(data.get("metrics", {})),
            notes=str(data.get("notes", "")),
        )


def current_versions() -> Dict[str, str]:
    """The component versions that produced an artifact."""
    return {
        "schema": SCHEMA_VERSION,
        "normalizer": NORMALIZER_VERSION,
        "verifier": VERIFIER_VERSION,
        "compiler": COMPILER_VERSION,
        "reward": REWARD_VERSION,
        "data": DATA_VERSION,
        "prompt": PROMPT_VERSION,
    }


class ArtifactRegistry:
    """An append-only registry of produced artifacts."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.entries: List[ArtifactEntry] = []
        if os.path.exists(path):
            self.load()

    def load(self) -> None:
        """Read the registry from disk."""
        self.entries = []
        if not os.path.exists(self.path):
            return
        with open(self.path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    self.entries.append(ArtifactEntry.from_dict(json.loads(line)))
                except (json.JSONDecodeError, KeyError):
                    continue

    def save(self) -> None:
        """Write the registry to disk."""
        directory = os.path.dirname(os.path.abspath(self.path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as handle:
            for entry in self.entries:
                handle.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")

    def register(
        self,
        kind: str,
        path: str,
        *,
        artifact_id: Optional[str] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        metrics: Optional[Mapping[str, Any]] = None,
        notes: str = "",
        versions: Optional[Mapping[str, str]] = None,
    ) -> ArtifactEntry:
        """Register an artifact and return its entry.

        If an entry with the same id and the same content hash already exists,
        it is returned unchanged.  If the id exists with a *different* hash,
        the conflict is recorded in the entry's notes so that a silently
        overwritten artifact cannot go unnoticed.
        """
        if os.path.isdir(path):
            content_hash = hash_directory(path)
        elif os.path.isfile(path):
            content_hash = hash_file(path)
        else:
            content_hash = ""

        if artifact_id is None:
            artifact_id = f"{kind}-{content_hash[:12]}"

        existing = self.find(artifact_id)
        if existing is not None:
            if existing.content_hash == content_hash:
                return existing
            notes = (
                f"{notes} | WARNING: artifact id {artifact_id!r} already exists "
                f"with a different content hash ({existing.content_hash[:12]} vs "
                f"{content_hash[:12]})"
            )

        entry = ArtifactEntry(
            artifact_id=artifact_id,
            kind=kind,
            path=os.path.abspath(path),
            created_at=datetime.now(timezone.utc).isoformat(),
            content_hash=content_hash,
            versions=dict(versions or current_versions()),
            metadata=dict(metadata or {}),
            metrics=dict(metrics or {}),
            notes=notes,
        )
        self.entries.append(entry)
        self.save()
        return entry

    def find(self, artifact_id: str) -> Optional[ArtifactEntry]:
        """Look up an entry by id."""
        for entry in self.entries:
            if entry.artifact_id == artifact_id:
                return entry
        return None

    def list(self, kind: Optional[str] = None) -> List[ArtifactEntry]:
        """List the entries, optionally filtered by kind."""
        if kind is None:
            return list(self.entries)
        return [e for e in self.entries if e.kind == kind]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "versions": current_versions(),
            "entries": [e.to_dict() for e in self.entries],
        }


# --- exporter ----------------------------------------------------------------


def _verify_exported_model(output_dir: str) -> None:
    """Check that the exported directory really holds a usable model.

    An export that is incomplete, or that mixes the files of two different
    models, loads without an error and then behaves like a model that
    nobody trained.  That failure mode is invisible from the outside: the
    training curve looks fine and only the final score is wrong.  The check
    is therefore done here, before the directory is registered as a
    checkpoint.
    """
    config_path = os.path.join(output_dir, "config.json")
    if not os.path.exists(config_path):
        raise RuntimeError(
            f"the export to {output_dir} did not write a config.json; "
            "the checkpoint would not be loadable"
        )

    index_path = os.path.join(output_dir, "model.safetensors.index.json")
    weight_files: List[str] = []
    if os.path.exists(index_path):
        try:
            with open(index_path, "r", encoding="utf-8") as handle:
                index = json.load(handle)
            weight_files = sorted(set(index.get("weight_map", {}).values()))
        except (OSError, ValueError):  # pragma: no cover - defensive
            weight_files = []
    else:
        for name in sorted(os.listdir(output_dir)):
            if name.endswith(".safetensors") or name.endswith(".bin"):
                weight_files.append(name)

    if not weight_files:
        raise RuntimeError(
            f"the export to {output_dir} holds no weight file; "
            "the checkpoint would be randomly initialised"
        )

    missing = [
        name for name in weight_files if not os.path.exists(os.path.join(output_dir, name))
    ]
    if missing:
        raise RuntimeError(
            f"the export to {output_dir} is incomplete: "
            f"{len(missing)} of {len(weight_files)} weight files are missing "
            f"(for example {missing[0]})"
        )

    empty = [
        name
        for name in weight_files
        if os.path.getsize(os.path.join(output_dir, name)) == 0
    ]
    if empty:
        raise RuntimeError(
            f"the export to {output_dir} holds an empty weight file "
            f"({empty[0]}); the checkpoint would be unusable"
        )


def merge_and_export(
    model,
    tokenizer,
    output_dir: str,
    *,
    base_model: str = "",
    metadata: Optional[Mapping[str, Any]] = None,
    registry: Optional[ArtifactRegistry] = None,
) -> ArtifactEntry:
    """Merge the LoRA adapters and write a self-contained model directory.

    When the model carries PEFT adapters, they are merged into the base
    weights first so that the exported directory loads with a plain
    ``AutoModelForCausalLM.from_pretrained`` and no PEFT at inference time.

    Returns the registry entry for the exported model.
    """
    os.makedirs(output_dir, exist_ok=True)

    # A previous export may have left files behind: a stale ``config.json``
    # or a set of weight shards of a *different* model.  ``save_pretrained``
    # overwrites the files it writes but never removes the ones it does
    # not, so a directory can end up holding a mixture of two models.
    # That mixture loads without an error and then behaves like a model
    # that nobody trained, which is very hard to see from the outside.
    # The directory is therefore emptied first.
    for name in sorted(os.listdir(output_dir)):
        path = os.path.join(output_dir, name)
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path, ignore_errors=True)
        else:
            try:
                os.remove(path)
            except OSError:  # pragma: no cover - defensive
                pass

    model_to_save = model
    merged = False
    if hasattr(model, "merge_and_unload"):
        try:
            model_to_save = model.merge_and_unload()
            merged = True
        except Exception:
            # Some PEFT versions refuse to merge a quantized model; in that
            # case the adapters are saved separately and the note records it.
            model_to_save = model

    model_to_save.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # The export is checked before it is registered: a directory that holds
    # an incomplete model would otherwise be registered as a valid
    # checkpoint, and the next stage would silently train on random
    # weights.
    _verify_exported_model(output_dir)

    card: Dict[str, Any] = {
        "base_model": base_model,
        "merged_adapters": merged,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "versions": current_versions(),
        "metadata": dict(metadata or {}),
    }
    with open(
        os.path.join(output_dir, "nl2mp_model_card.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(card, handle, ensure_ascii=False, indent=2)

    if registry is not None:
        return registry.register(
            "model",
            output_dir,
            artifact_id=f"model-{os.path.basename(os.path.abspath(output_dir))}",
            metadata=card,
        )

    return ArtifactEntry(
        artifact_id=f"model-{os.path.basename(os.path.abspath(output_dir))}",
        kind="model",
        path=os.path.abspath(output_dir),
        created_at=card["created_at"],
        content_hash=hash_directory(output_dir),
        versions=current_versions(),
        metadata=card,
    )


def export_dataset(
    records: Sequence[Any],
    output_dir: str,
    *,
    registry: Optional[ArtifactRegistry] = None,
) -> ArtifactEntry:
    """Write a dataset split to disk and register it."""
    from ..data import write_records

    os.makedirs(output_dir, exist_ok=True)
    for split, items in records.items():
        write_records(items, os.path.join(output_dir, f"{split}.jsonl"))
    manifest = {
        "splits": {
            name: {
                "count": len(items),
                "templates": sorted({r.template_id for r in items}),
            }
            for name, items in records.items()
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
        "versions": current_versions(),
    }
    with open(
        os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    if registry is not None:
        return registry.register(
            "dataset",
            output_dir,
            artifact_id=f"dataset-{os.path.basename(os.path.abspath(output_dir))}",
            metadata=manifest,
        )
    return ArtifactEntry(
        artifact_id=f"dataset-{os.path.basename(os.path.abspath(output_dir))}",
        kind="dataset",
        path=os.path.abspath(output_dir),
        created_at=manifest["created_at"],
        content_hash=hash_directory(output_dir),
        versions=current_versions(),
        metadata=manifest,
    )


__all__ = [
    "ArtifactEntry",
    "ArtifactRegistry",
    "current_versions",
    "hash_file",
    "hash_directory",
    "hash_json",
    "hash_text",
    "merge_and_export",
    "export_dataset",
]
