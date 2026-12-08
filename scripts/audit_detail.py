"""Show the detailed reason for one defect type."""
from __future__ import annotations

import json
import sys

sys.path.insert(0, ".")

from nl2mp.data import read_records
from nl2mp.verify.runtime import VerificationRuntime, VerifierConfig
from scripts.build_audit import _problem_context, build_cases


def main() -> int:
    defect = sys.argv[1]
    split = sys.argv[2] if len(sys.argv) > 2 else "dev"
    records = read_records(f"data/dataset/{split}.jsonl")
    runtime = VerificationRuntime(VerifierConfig(cache_enabled=False))
    cases = build_cases(records)
    by_problem = {record.problem_id: record for record in records}

    shown = 0
    for index, case in enumerate(cases):
        if case["defect_type"] != defect:
            continue
        record = by_problem[case["problem_id"]]
        report = runtime.verify(
            _problem_context(record),
            json.dumps(case["reference"], ensure_ascii=False),
            f"audit-{index}",
        )
        print(f"--- {case['problem_id']} ({record.task_id}) ---")
        print(f"    expected={case['expected'].value} actual={report.verdict.value}")
        for component in report.components:
            print(f"    {component.name:<16} {component.score} :: {component.detail}")
        shown += 1
        if shown >= 3:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
