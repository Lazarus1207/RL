"""Build the dataset, verify it, and write it to disk.

This is the first step of the pipeline.  It generates the problems from the
templates, checks every reference specification against the verifier, and
writes the three splits.

Usage::

    python -m scripts.build_data --output data/dataset --instances 50
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from nl2mp.artifacts import ArtifactRegistry, export_dataset
from nl2mp.data import build_dataset, dataset_summary
from nl2mp.data.templates import ALL_TEMPLATES
from nl2mp.verify.runtime import ProblemContext, VerificationRuntime


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the nl2mp dataset.")
    parser.add_argument("--output", default="data/dataset", help="output directory")
    parser.add_argument(
        "--instances", type=int, default=50, help="instances per template"
    )
    parser.add_argument("--seed", type=int, default=13, help="random seed")
    parser.add_argument(
        "--registry",
        default="artifacts/registry.jsonl",
        help="artifact registry path",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="skip the self-verification of the references (not recommended)",
    )
    args = parser.parse_args(argv)

    print(f"Generating {args.instances} instances per template ...")
    splits = build_dataset(
        ALL_TEMPLATES, instances_per_template=args.instances, seed=args.seed
    )

    summary = dataset_summary(splits)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if not args.no_verify:
        runtime = VerificationRuntime()
        total = 0
        bad = 0
        for split_name, records in splits.items():
            for record in records:
                total += 1
                problem = ProblemContext(
                    problem_id=record.problem_id,
                    task_id=record.task_id,
                    text=record.text,
                    reference_ir=record.reference_ir(),
                )
                report = runtime.verify(
                    problem,
                    json.dumps(record.reference, ensure_ascii=False),
                    candidate_id="reference",
                )
                if report.verdict.value != "PASS":
                    bad += 1
                    print(
                        f"  [BAD] {record.problem_id} ({record.template_id}): "
                        f"{report.verdict.value} - "
                        f"{report.error_detail or report.unknown_reason}"
                    )
        print(f"Self-verification: {total - bad}/{total} references verified.")
        if bad:
            print("Refusing to write a dataset with broken references.")
            return 1

    registry = ArtifactRegistry(args.registry)
    entry = export_dataset(splits, args.output, registry=registry)
    print(f"Wrote the dataset to {entry.path} (hash {entry.content_hash[:16]}...)")

    manifest_path = os.path.join(args.output, "manifest.json")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())