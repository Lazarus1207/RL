"""Frozen evaluation (M14, section 9).

The evaluation harness has one job: produce a *trustworthy* number.

Three properties matter, and the framework states them explicitly:

* **The test set is frozen.**  It is never used for training or for model
  selection.  The harness verifies that the evaluation split is disjoint from
  the training split at the template level before it runs.
* **The task mixture is fixed.**  A model must not be able to score well on
  LP while being terrible on ODE, so the reported number is a *macro* average
  over the three tasks, not a micro average over problems.  Otherwise a task
  with many problems would dominate.
* **The protocol failures are reported separately.**  A model that emits
  invalid JSON has not solved the problem; counting those as wrong answers is
  right, but hiding them makes the score unreadable.  The report therefore
  breaks the numbers down by verdict.

The three headline numbers are:

``pass@1``        the fraction of problems whose best-of-one candidate is
                  verified correct.  This is the main metric.
``protocol_rate`` the fraction of candidates that satisfy the output
                  contract.  It measures format compliance, not mathematics.
``component_*``   the four auditable component scores, averaged.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..data import ProblemRecord
from ..reward import RewardRecord
from ..verify.report import ALL_COMPONENTS, FailureClass, Verdict, VerificationReport

#: The tasks that the macro average is taken over.
EVAL_TASKS = ("LP", "ODE", "PDE")


@dataclass(frozen=True)
class EvalConfig:
    """The configuration of a frozen evaluation run."""

    output_dir: str
    num_samples: int = 1
    """Candidates per problem.  ``pass@1`` uses one; ``pass@k`` uses more."""
    temperature: float = 0.0
    """Greedy decoding for the headline number."""
    top_p: float = 1.0
    max_new_tokens: int = 2048
    seed: int = 0
    run_name: str = "eval"
    batch_size: int = 8
    save_reports: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_dir": self.output_dir,
            "num_samples": self.num_samples,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_new_tokens": self.max_new_tokens,
            "seed": self.seed,
            "run_name": self.run_name,
            "batch_size": self.batch_size,
        }


@dataclass
class ProblemResult:
    """The evaluation outcome for one problem."""

    problem_id: str
    task_id: str
    template_id: str
    reports: List[VerificationReport] = field(default_factory=list)
    rewards: List[RewardRecord] = field(default_factory=list)

    @property
    def best_verdict(self) -> Verdict:
        """The verdict of the best candidate.

        The ordering is ``PASS`` > ``FAIL`` > ``UNKNOWN`` > ``ERROR``.  Only a
        ``PASS`` counts towards ``pass@k``.
        """
        order = {
            Verdict.PASS: 3,
            Verdict.FAIL: 2,
            Verdict.UNKNOWN: 1,
            Verdict.ERROR: 0,
        }
        if not self.reports:
            return Verdict.ERROR
        return max((r.verdict for r in self.reports), key=lambda v: order[v])

    @property
    def passed(self) -> bool:
        return self.best_verdict is Verdict.PASS

    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "task_id": self.task_id,
            "template_id": self.template_id,
            "passed": self.passed,
            "best_verdict": self.best_verdict.value,
            "reports": [r.to_dict() for r in self.reports],
            "rewards": [r.to_dict() for r in self.rewards],
        }


@dataclass
class EvalReport:
    """The full evaluation report."""

    run_name: str
    config: Dict[str, Any]
    results: List[ProblemResult] = field(default_factory=list)
    per_task: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    overall: Dict[str, Any] = field(default_factory=dict)
    test_split_fingerprint: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_name": self.run_name,
            "config": self.config,
            "test_split_fingerprint": self.test_split_fingerprint,
            "per_task": self.per_task,
            "overall": self.overall,
            "results": [r.to_dict() for r in self.results],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def save(self, path: str) -> None:
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self.to_json())


# --- split integrity --------------------------------------------------------


def split_fingerprint(records: Sequence[ProblemRecord]) -> str:
    """A stable fingerprint of a split.

    The fingerprint covers the problem ids *and* the template ids, so a change
    in either is detected.  It is recorded with every evaluation run, which
    makes it possible to prove later that the held-out set did not change
    between two runs.
    """
    import hashlib

    payload = "\n".join(
        f"{r.problem_id}|{r.template_id}|{r.task_id}"
        for r in sorted(records, key=lambda r: r.problem_id)
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def assert_frozen_test_set(
    test_records: Sequence[ProblemRecord],
    train_records: Sequence[ProblemRecord],
) -> None:
    """Raise if the test set is not disjoint from the training set.

    The check is at the *template* level, because two instances of the same
    template would share the formulation.
    """
    train_templates = {r.template_id for r in train_records}
    test_templates = {r.template_id for r in test_records}
    overlap = train_templates & test_templates
    if overlap:
        raise ValueError(
            f"the test set shares templates with the training set: {sorted(overlap)}; "
            "the held-out evaluation would not measure generalization"
        )
    train_ids = {r.problem_id for r in train_records}
    test_ids = {r.problem_id for r in test_records}
    id_overlap = train_ids & test_ids
    if id_overlap:
        raise ValueError(
            f"the test set shares problem ids with the training set: "
            f"{sorted(id_overlap)}"
        )


# --- aggregation ------------------------------------------------------------


def aggregate(results: Sequence[ProblemResult]) -> Dict[str, Any]:
    """Aggregate the per-problem results into the headline numbers."""
    if not results:
        return {"count": 0, "pass_at_1": 0.0, "protocol_rate": 0.0}

    total = len(results)
    passed = sum(1 for r in results if r.passed)

    verdict_counts: Dict[str, int] = {}
    for result in results:
        key = result.best_verdict.value
        verdict_counts[key] = verdict_counts.get(key, 0) + 1

    # The protocol rate is measured over *candidates*, not problems, because
    # it describes the model's format compliance.
    candidate_total = 0
    candidate_valid = 0
    component_totals: Dict[str, float] = {name: 0.0 for name in ALL_COMPONENTS}
    for result in results:
        for report in result.reports:
            candidate_total += 1
            if report.failure_class is not FailureClass.PROTOCOL:
                candidate_valid += 1
            for name, score in report.component_scores().items():
                if name in component_totals:
                    component_totals[name] += score

    reward_values = [r.reward for result in results for r in result.rewards]

    summary: Dict[str, Any] = {
        "count": total,
        "pass_at_1": passed / total,
        "protocol_rate": (candidate_valid / candidate_total) if candidate_total else 0.0,
        "verdict_counts": verdict_counts,
        "candidate_count": candidate_total,
        "mean_reward": (
            sum(reward_values) / len(reward_values) if reward_values else 0.0
        ),
    }
    for name, total_score in component_totals.items():
        summary[f"component_{name}"] = (
            total_score / candidate_total if candidate_total else 0.0
        )
    return summary


def build_eval_report(
    run_name: str,
    config: Mapping[str, Any],
    results: Sequence[ProblemResult],
    test_records: Sequence[ProblemRecord],
) -> EvalReport:
    """Build the full evaluation report with the per-task breakdown.

    The headline number is the **macro** average over the tasks, so that a
    task with more problems cannot dominate the score.
    """
    by_task: Dict[str, List[ProblemResult]] = {}
    for result in results:
        by_task.setdefault(result.task_id, []).append(result)

    per_task: Dict[str, Dict[str, Any]] = {}
    for task in sorted(by_task):
        per_task[task] = aggregate(by_task[task])

    overall = aggregate(results)
    if per_task:
        overall["macro_pass_at_1"] = sum(
            stats["pass_at_1"] for stats in per_task.values()
        ) / len(per_task)
        overall["macro_protocol_rate"] = sum(
            stats["protocol_rate"] for stats in per_task.values()
        ) / len(per_task)
    else:
        overall["macro_pass_at_1"] = 0.0
        overall["macro_protocol_rate"] = 0.0

    return EvalReport(
        run_name=run_name,
        config=dict(config),
        results=list(results),
        per_task=per_task,
        overall=overall,
        test_split_fingerprint=split_fingerprint(test_records),
    )


def format_report(report: EvalReport) -> str:
    """Render the evaluation report as a readable table."""
    lines = []
    lines.append(f"Evaluation run: {report.run_name}")
    lines.append(f"Test split fingerprint: {report.test_split_fingerprint[:16]}...")
    lines.append("")
    header = (
        f"{'task':<6}{'n':>6}{'pass@1':>10}{'protocol':>10}{'reward':>10}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for task, stats in sorted(report.per_task.items()):
        lines.append(
            f"{task:<6}{stats['count']:>6}{stats['pass_at_1']:>10.3f}"
            f"{stats['protocol_rate']:>10.3f}{stats['mean_reward']:>10.3f}"
        )
    lines.append("-" * len(header))
    overall = report.overall
    lines.append(
        f"{'ALL':<6}{overall['count']:>6}{overall['pass_at_1']:>10.3f}"
        f"{overall['protocol_rate']:>10.3f}{overall['mean_reward']:>10.3f}"
    )
    lines.append("")
    lines.append(
        f"macro pass@1 (over {len(report.per_task)} tasks): "
        f"{overall.get('macro_pass_at_1', 0.0):.3f}"
    )
    lines.append(f"verdict counts: {overall.get('verdict_counts', {})}")
    return "\n".join(lines)


__all__ = [
    "EVAL_TASKS",
    "EvalConfig",
    "ProblemResult",
    "EvalReport",
    "split_fingerprint",
    "assert_frozen_test_set",
    "aggregate",
    "build_eval_report",
    "format_report",
]
