"""Tests for the data pipeline (M01 / M02).

The data pipeline is where a *silent* failure would be most costly: a
template that leaks across the split would inflate the test score without
anyone noticing, and a broken reference would poison the training signal.
These tests guard both.
"""

from __future__ import annotations

import json

from nl2mp.data import (
    assert_no_template_leakage,
    build_dataset,
    read_records,
    split_by_template,
    write_records,
)
from nl2mp.data.templates import ALL_TEMPLATES, templates_for_task
from nl2mp.verify.runtime import ProblemContext, VerificationRuntime


class TestTemplates:
    def test_every_task_has_templates(self):
        for task in ("LP", "ODE", "PDE"):
            assert templates_for_task(task), f"no template for {task}"

    def test_the_template_ids_are_unique(self):
        ids = [t.template_id for t in ALL_TEMPLATES]
        assert len(ids) == len(set(ids))

    def test_a_template_generates_consistent_instances(self):
        template = ALL_TEMPLATES[0]
        instances = template.instances(3, seed=1)
        assert len(instances) == 3
        for text, reference in instances:
            assert text.strip()
            assert reference["task_type"] == template.task_id
            assert reference["symbols"]

    def test_the_generation_is_deterministic(self):
        template = ALL_TEMPLATES[0]
        first = template.instances(3, seed=7)
        second = template.instances(3, seed=7)
        assert first == second


class TestDataset:
    def test_the_split_covers_every_record(self):
        splits = build_dataset(ALL_TEMPLATES, instances_per_template=2, seed=1)
        total = sum(len(records) for records in splits.values())
        assert total == len(ALL_TEMPLATES) * 2

    def test_no_template_appears_in_two_splits(self):
        splits = build_dataset(ALL_TEMPLATES, instances_per_template=2, seed=1)
        assert_no_template_leakage(splits)
        seen = {}
        for name, records in splits.items():
            for record in records:
                assert (
                    record.template_id not in seen
                    or seen[record.template_id] == name
                )
                seen[record.template_id] = name

    def test_the_leakage_check_actually_catches_a_leak(self):
        splits = build_dataset(ALL_TEMPLATES, instances_per_template=1, seed=1)
        names = list(splits)
        if len(names) >= 2 and splits[names[0]]:
            splits[names[1]].append(splits[names[0]][0])
            try:
                assert_no_template_leakage(splits)
            except ValueError:
                return
            raise AssertionError("the leakage check did not detect the leak")

    def test_the_split_is_reproducible(self):
        first = build_dataset(ALL_TEMPLATES, instances_per_template=2, seed=5)
        second = build_dataset(ALL_TEMPLATES, instances_per_template=2, seed=5)
        for name in first:
            assert [r.problem_id for r in first[name]] == [
                r.problem_id for r in second[name]
            ]

    def test_the_records_round_trip_through_jsonl(self):
        import os
        import tempfile

        splits = build_dataset(ALL_TEMPLATES, instances_per_template=1, seed=1)
        records = splits["train"]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "train.jsonl")
            write_records(records, path)
            restored = read_records(path)
        assert len(restored) == len(records)
        for original, loaded in zip(records, restored):
            assert original.problem_id == loaded.problem_id
            assert original.reference == loaded.reference


class TestReferenceQuality:
    def test_every_reference_verifies_against_itself(self):
        """The most important property of the data pipeline.

        A reference that does not verify against itself would send a wrong
        signal to the trainer, and the model would learn to imitate a model
        that the verifier rejects.
        """
        splits = build_dataset(ALL_TEMPLATES, instances_per_template=3, seed=13)
        runtime = VerificationRuntime()
        failures = []
        for records in splits.values():
            for record in records:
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
                    failures.append(
                        (
                            record.problem_id,
                            record.template_id,
                            report.verdict.value,
                            report.error_detail or report.unknown_reason,
                        )
                    )
        assert not failures, f"broken references: {failures}"