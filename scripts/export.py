"""Export the models in the external formats (M12, section 12).

The script exports a dataset split -- or the models that a run produced --
into the formats that an independent tool can read:

* **LP**: the CPLEX LP format.
* **ODE**: the right-hand side as a Python function.
* **PDE**: the differential operator with its LaTeX rendering.

Usage::

    python -m scripts.export --data data/dataset --split dev --output exports/dev

The exports are registered in the artifact registry, so that a report can
point at the exact file that was checked.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

from nl2mp.artifacts import ArtifactRegistry
from nl2mp.artifacts.exporters import export_model
from nl2mp.ir.model import ModelIR


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Export models to external formats.")
    parser.add_argument("--data", default="data/dataset", help="dataset directory")
    parser.add_argument("--split", default="dev", help="the split to export")
    parser.add_argument("--output", default="exports", help="the output directory")
    parser.add_argument("--limit", type=int, default=0, help="export only the first N")
    parser.add_argument(
        "--registry", default="artifacts/registry.jsonl", help="registry path"
    )
    parser.add_argument(
        "--from-file",
        default="",
        help="export the models of a JSON file instead of a dataset split",
    )
    args = parser.parse_args(argv)

    models: List[Dict[str, Any]] = []

    if args.from_file:
        with open(args.from_file, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        records = payload if isinstance(payload, list) else payload.get("models", [])
        for record in records:
            reference = record.get("reference", record)
            models.append(
                {
                    "problem_id": record.get("problem_id", "model"),
                    "reference": reference,
                }
            )
    else:
        from nl2mp.data import read_records

        path = os.path.join(args.data, f"{args.split}.jsonl")
        if not os.path.exists(path):
            print(f"The dataset {path} does not exist.")
            return 1
        for record in read_records(path):
            models.append(
                {
                    "problem_id": record.problem_id,
                    "task_id": record.task_id,
                    "reference": record.reference,
                }
            )

    if args.limit:
        models = models[: args.limit]

    output_dir = os.path.join(args.output, args.split)
    os.makedirs(output_dir, exist_ok=True)

    registry = ArtifactRegistry(args.registry)
    counts: Dict[str, int] = {}
    written = 0

    for model in models:
        problem_id = model["problem_id"]
        try:
            ir = ModelIR.from_dict(model["reference"])
        except Exception as exc:  # a broken model must not stop the export
            print(f"{problem_id}: the reference does not parse ({exc})")
            continue
        try:
            files = export_model(ir, output_dir=output_dir, name=problem_id)
        except Exception as exc:
            print(f"{problem_id}: the export failed ({exc})")
            continue
        for kind, path in files.items():
            counts[kind] = counts.get(kind, 0) + 1
            registry.register(
                "report",
                path,
                artifact_id=f"{kind}-{problem_id}",
                metadata={"problem_id": problem_id, "format": kind},
            )
        written += 1

    print(f"Exported {written} models to {output_dir}")
    for kind in sorted(counts):
        print(f"  {kind}: {counts[kind]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
