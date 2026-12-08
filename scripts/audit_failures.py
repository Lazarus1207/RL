"""List the audit cases that disagree with the expectation."""
from __future__ import annotations

import collections
import json
import sys

sys.path.insert(0, ".")

from nl2mp.data import read_records
from nl2mp.verify.runtime import VerificationRuntime, VerifierConfig
from scripts.build_audit import _problem_context, build_cases


def main() -> int:
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    records = read_records(f"data/dataset/{split}.jsonl")
    runtime = VerificationRuntime(VerifierConfig(cache_enabled=False))
    cases = build_cases(records)
    by_problem = {record.problem_id: record for record in records}

    counts: "collections.Counter" = collections.Counter()
    examples: "collections.defaultdict[str, list]" = collections.defaultdict(list)
    for index, case in enumerate(cases):
        record = by_problem[case["problem_id"]]
        report = runtime.verify(
            _problem_context(record),
            json.dumps(case["reference"], ensure_ascii=False),
            f"audit-{index}",
        )
        if report.verdict is case["expected"]:
            continue
        key = f"{case['defect_type']}/{record.task_id}/{case['expected'].value}->{report.verdict.value}"
        counts[key] += 1
        if len(examples[key]) < 2:
            examples[key].append((case["problem_id"], report))

    for key in sorted(counts):
        print(f"{key}  x{counts[key]}")
        for problem_id, report in examples[key]:
            print(f"    {problem_id}: {report.unknown_reason or report.error_detail or ''}")
            for component in report.components:
                print(f"        {component.name:<16} {component.score} :: {component.detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
