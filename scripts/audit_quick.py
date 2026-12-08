"""Run the verifier audit and print a compact per-defect summary."""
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

    table: "collections.defaultdict[str, collections.Counter]" = collections.defaultdict(
        collections.Counter
    )
    for index, case in enumerate(cases):
        record = by_problem[case["problem_id"]]
        report = runtime.verify(
            _problem_context(record),
            json.dumps(case["reference"], ensure_ascii=False),
            f"audit-{index}",
        )
        table[case["defect_type"]][(case["expected"].value, report.verdict.value)] += 1

    lines: list[str] = []
    for key in sorted(table):
        lines.append(key)
        for (expected, actual), count in sorted(table[key].items()):
            mark = "ok " if expected == actual else "BAD"
            lines.append(f"    {mark} expected={expected:<7} actual={actual:<7} x{count}")

    positives = [c for c in table["none"].items()]
    total = sum(sum(c.values()) for c in table.values())
    wrong = sum(
        count
        for counter in table.values()
        for (expected, actual), count in counter.items()
        if expected != actual
    )
    lines.append("")
    lines.append(f"total cases : {total}")
    lines.append(f"disagreements: {wrong}")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
