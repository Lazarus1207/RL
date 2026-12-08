"""Run the frozen evaluation on a saved model.

Usage::

    python -m scripts.evaluate --model runs/sft/model --data data/dataset
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from nl2mp.artifacts import ArtifactRegistry
from nl2mp.data import read_records
from nl2mp.evaluation import (
    EvalConfig,
    ProblemResult,
    assert_frozen_test_set,
    build_eval_report,
    format_report,
)
from nl2mp.prompts import build_prompt_from_record
from nl2mp.reward import RewardAdapter
from nl2mp.verify.runtime import ProblemContext, VerificationRuntime


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a model on the frozen set.")
    parser.add_argument("--model", required=True, help="model directory or name")
    parser.add_argument("--data", default="data/dataset", help="dataset directory")
    parser.add_argument("--split", default="test", help="split to evaluate")
    parser.add_argument("--output", default="runs/eval", help="output directory")
    parser.add_argument("--run-name", default="eval", help="name of this run")
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--registry", default="artifacts/registry.jsonl", help="registry path"
    )
    parser.add_argument(
        "--adapter", default="", help="a LoRA adapter to load on top of --model"
    )
    parser.add_argument(
        "--generator",
        choices=("hf", "echo"),
        default="hf",
        help="'echo' returns the reference, so the path can be checked without a GPU",
    )
    parser.add_argument(
        "--device",
        default="",
        help="where the model is loaded; empty means the GPU when one is available",
    )
    args = parser.parse_args(argv)

    test_path = os.path.join(args.data, f"{args.split}.jsonl")
    train_path = os.path.join(args.data, "train.jsonl")
    test_records = read_records(test_path)
    if os.path.exists(train_path):
        assert_frozen_test_set(test_records, read_records(train_path))
        print("The test set is disjoint from the training set.")

    config = EvalConfig(
        output_dir=args.output,
        num_samples=args.num_samples,
        temperature=args.temperature,
        seed=args.seed,
        run_name=args.run_name,
    )

    from nl2mp.rollout import EchoGenerator, HuggingFaceGenerator, RolloutConfig

    if args.generator == "echo":
        # The deterministic generator: it returns the reference, so the
        # evaluation path can be exercised without a GPU.
        generator = EchoGenerator(
            {record.problem_id: record.reference for record in test_records}
        )
    else:
        generator = HuggingFaceGenerator(
            args.model, base_model=args.model, adapter_path=args.adapter
        )
        # The generator loads the model itself, so it has to be told where
        # to put it.  Without this the evaluation would sample on the CPU.
        if args.device:
            generator.device = args.device
    runtime = VerificationRuntime()
    adapter = RewardAdapter()

    results = []
    for record in test_records:
        prompt = build_prompt_from_record(record.to_dict())
        problem = ProblemContext(
            problem_id=record.problem_id,
            task_id=record.task_id,
            text=record.text,
            reference_ir=record.reference_ir(),
        )
        rollout_config = RolloutConfig(
            num_samples=config.num_samples,
            temperature=config.temperature,
            top_p=config.top_p,
            max_new_tokens=config.max_new_tokens,
            seed=config.seed,
        )
        candidates = generator.generate([prompt], rollout_config)[0]
        result = ProblemResult(
            problem_id=record.problem_id,
            task_id=record.task_id,
            template_id=record.template_id,
        )
        for index, candidate in enumerate(candidates):
            report = runtime.verify(
                problem, candidate.text, candidate_id=candidate.candidate_id
            )
            result.reports.append(report)
            result.rewards.append(adapter.compute(report))
        results.append(result)

    report = build_eval_report(args.run_name, config.to_dict(), results, test_records)
    print(format_report(report))

    os.makedirs(args.output, exist_ok=True)
    report_path = os.path.join(args.output, f"{args.run_name}.json")
    report.save(report_path)
    print(f"Wrote the report to {report_path}")

    registry = ArtifactRegistry(args.registry)
    entry = registry.register(
        "evaluation",
        report_path,
        artifact_id=f"eval-{args.run_name}",
        metadata={"model": args.model, "split": args.split},
        metrics=report.overall,
    )
    print(f"Registered as {entry.artifact_id} (hash {entry.content_hash[:16]}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())