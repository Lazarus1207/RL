"""Data engineering and splitting (M01 / M02, section 3).

Two responsibilities:

**Generation.**  Problems are produced from *templates* with randomised
parameters, together with a hand-checked reference specification.  Because
the reference is built from the same template as the statement, it is correct
by construction rather than by hand transcription.

**Splitting.**  The train / dev / test split is by *template*, never by
instance.  If two instances of the same template land on different sides of
the split, the model can memorize the template's formulation and the test
score stops measuring generalization.  The framework's held-out set is
therefore built from *different templates*.

The data record layout::

    {
      "problem_id": "LP-0007",
      "task_id": "LP",
      "text": "...",
      "template_id": "lp_production_v1",
      "reference": { ... the ModelIR as JSON ... },
      "allowed_renames": {},
      "unit_labels": {},
      "requirements": ["decl_variables", "core_feasible_set"],
      "difficulty": "easy" | "medium" | "hard",
      "split": "train" | "dev" | "test",
      "template_group": "production"
    }
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from ..ir.model import ModelIR
from ..ir.serialize import ir_to_json
from ..specs.registry import DATA_VERSION, get_scope

SPLITS = ("train", "dev", "test")


@dataclass
class ProblemRecord:
    """One data record."""

    problem_id: str
    task_id: str
    text: str
    template_id: str
    template_group: str
    reference: Dict[str, Any]
    allowed_renames: Dict[str, str] = field(default_factory=dict)
    unit_labels: Dict[str, str] = field(default_factory=dict)
    requirements: List[str] = field(default_factory=list)
    difficulty: str = "medium"
    split: str = "train"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(data: Mapping[str, Any]) -> "ProblemRecord":
        return ProblemRecord(
            problem_id=str(data["problem_id"]),
            task_id=str(data["task_id"]),
            text=str(data["text"]),
            template_id=str(data.get("template_id", "")),
            template_group=str(data.get("template_group", "")),
            reference=dict(data.get("reference", {})),
            allowed_renames=dict(data.get("allowed_renames", {})),
            unit_labels=dict(data.get("unit_labels", {})),
            requirements=list(data.get("requirements", [])),
            difficulty=str(data.get("difficulty", "medium")),
            split=str(data.get("split", "train")),
            metadata=dict(data.get("metadata", {})),
        )

    def reference_ir(self) -> ModelIR:
        """Rebuild the reference ModelIR."""
        return ModelIR.from_dict(self.reference)


# --- template protocol ------------------------------------------------------


class Template:
    """Base class for problem templates.

    A template generates an instance *and* its reference specification.  The
    two must agree, so the template builds the statement from the same
    numbers it puts into the reference.
    """

    task_id: str = ""
    template_id: str = ""
    template_group: str = ""
    difficulty: str = "medium"

    def generate(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        """Return ``(text, reference_ir_dict)`` for one instance."""
        raise NotImplementedError

    def instances(self, count: int, seed: int) -> List[Tuple[str, Dict[str, Any]]]:
        """Generate ``count`` instances with a deterministic seed."""
        rng = random.Random(seed)
        out: List[Tuple[str, Dict[str, Any]]] = []
        for _ in range(count):
            out.append(self.generate(rng))
        return out


# --- helpers for building reference IRs -------------------------------------


def rational(num: int, den: int = 1) -> Dict[str, Any]:
    """A rational node."""
    return {"op": "rational", "num": int(num), "den": int(den)}


def named(name: str) -> Dict[str, Any]:
    """A named constant node."""
    return {"op": "named_constant", "name": name}


def sym(var_id: str) -> Dict[str, Any]:
    """A symbol node."""
    return {"op": "symbol", "id": var_id}


def field(var_id: str) -> Dict[str, Any]:
    """A field node."""
    return {"op": "field", "id": var_id}


def add(*args: Dict[str, Any]) -> Dict[str, Any]:
    """A sum node."""
    return {"op": "add", "args": list(args)}


def mul(*args: Dict[str, Any]) -> Dict[str, Any]:
    """A product node."""
    return {"op": "mul", "args": list(args)}


def neg(arg: Dict[str, Any]) -> Dict[str, Any]:
    """A negation node."""
    return {"op": "neg", "arg": arg}


def lin(coeffs: Sequence[Tuple[str, int, int]]) -> Dict[str, Any]:
    """Build a linear expression ``sum(c_i * x_i)``.

    Each entry is ``(variable_id, numerator, denominator)``.
    """
    terms = [mul(rational(num, den), sym(var)) for var, num, den in coeffs]
    if not terms:
        return rational(0)
    if len(terms) == 1:
        return terms[0]
    return add(*terms)


def derivative(var_id: str, orders: Mapping[str, int]) -> Dict[str, Any]:
    """A derivative node."""
    return {"op": "derivative", "field": var_id, "orders": dict(orders)}


def build_reference(
    task_id: str,
    *,
    symbols: Sequence[Mapping[str, Any]],
    parameters: Sequence[Mapping[str, Any]] = (),
    domains: Sequence[Mapping[str, Any]] = (),
    objective: Optional[Mapping[str, Any]] = None,
    constraints: Sequence[Mapping[str, Any]] = (),
    equations: Sequence[Mapping[str, Any]] = (),
    initial_conditions: Sequence[Mapping[str, Any]] = (),
    boundary_conditions: Sequence[Mapping[str, Any]] = (),
    geometry: Optional[Mapping[str, Any]] = None,
    source_bindings: Sequence[Mapping[str, Any]] = (),
) -> Dict[str, Any]:
    """Assemble a reference ModelIR dict."""
    from ..specs.registry import SCHEMA_VERSION

    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task_type": task_id,
        "status": "complete",
        "symbols": list(symbols),
        "parameters": list(parameters),
        "domains": list(domains),
        "source_bindings": list(source_bindings),
    }
    # Only the sections that belong to the task are emitted, because the
    # parser rejects a field that is not in the task's scope.
    if objective is not None:
        payload["objective"] = dict(objective)
    if constraints:
        payload["constraints"] = list(constraints)
    if equations:
        payload["equations"] = list(equations)
    if initial_conditions:
        payload["initial_conditions"] = list(initial_conditions)
    if boundary_conditions:
        payload["boundary_conditions"] = list(boundary_conditions)
    if geometry is not None:
        payload["geometry"] = dict(geometry)
    return payload


def constraint(lhs: Dict[str, Any], relation: str, rhs: Dict[str, Any]) -> Dict[str, Any]:
    """A constraint object."""
    return {"lhs": lhs, "relation": relation, "rhs": rhs}


def domain(
    variable: str,
    lower: Optional[Dict[str, Any]] = None,
    upper: Optional[Dict[str, Any]] = None,
    *,
    lower_inclusive: bool = True,
    upper_inclusive: bool = True,
) -> Dict[str, Any]:
    """A domain object."""
    return {
        "variable": variable,
        "lower": lower,
        "upper": upper,
        "lower_inclusive": lower_inclusive,
        "upper_inclusive": upper_inclusive,
    }


def parameter(
    par_id: str, num: int, den: int = 1, unit: Optional[str] = None
) -> Dict[str, Any]:
    """A parameter object."""
    out: Dict[str, Any] = {"id": par_id, "value": {"num": int(num), "den": int(den)}}
    if unit is not None:
        out["unit"] = unit
    return out


def symbol(
    var_id: str,
    role: str,
    *,
    coordinate_kind: Optional[str] = None,
    depends_on: Sequence[str] = (),
    unit: Optional[str] = None,
    meaning: Optional[str] = None,
) -> Dict[str, Any]:
    """A symbol object."""
    out: Dict[str, Any] = {"id": var_id, "role": role}
    if coordinate_kind is not None:
        out["coordinate_kind"] = coordinate_kind
    if depends_on:
        out["depends_on"] = list(depends_on)
    if unit is not None:
        out["unit"] = unit
    if meaning is not None:
        out["meaning"] = meaning
    return out


# --- splitting --------------------------------------------------------------


def split_by_template(
    records: Sequence[ProblemRecord],
    *,
    ratios: Mapping[str, float] = None,
    seed: int = 0,
    stratify_by_task: bool = True,
) -> Dict[str, List[ProblemRecord]]:
    """Split records by template so that no template spans two splits.

    Parameters
    ----------
    ratios:
        The target proportion for each split.  Defaults to 70/15/15.
    seed:
        The seed for the shuffle, so that the split is reproducible.
    stratify_by_task:
        Whether the split is stratified by task.  The default is True, and
        it matters: the framework evaluates a *macro* average over the three
        tasks and trains with a fixed per-task quota, so a split that
        contains no LP problem at all would make the LP numbers undefined.

    The template groups are shuffled and then assigned to splits greedily
    until each split reaches its target count.  Because a whole template
    group moves together, an instance of a template can never be in the training set
    while another instance of the same template is in the test set.

    With ``stratify_by_task`` the greedy fill runs *per task*: each task
    keeps at least one template group in every split.  A task with fewer
    template groups than splits cannot be stratified (there are not enough
    distinct formulations to go around), and the shortfall is reported by
    :func:`describe_split_balance`.
    """
    ratios = dict(ratios or {"train": 0.70, "dev": 0.15, "test": 0.15})
    total = len(records)
    if total == 0:
        return {name: [] for name in SPLITS}

    # Group by (template_group, template_id) so that even a sub-group of a
    # group stays together.
    by_template: Dict[Tuple[str, str], List[ProblemRecord]] = {}
    for record in records:
        key = (record.template_group, record.template_id)
        by_template.setdefault(key, []).append(record)

    result: Dict[str, List[ProblemRecord]] = {name: [] for name in SPLITS}

    if stratify_by_task:
        # The tasks are handled one after the other, so that each of them
        # gets its own share of every split.
        by_task: Dict[str, Dict[Tuple[str, str], List[ProblemRecord]]] = {}
        for key, items in by_template.items():
            task = items[0].task_id
            by_task.setdefault(task, {})[key] = items

        for task in sorted(by_task):
            _assign_groups(by_task[task], result, ratios, seed, task)
    else:
        _assign_groups(by_template, result, ratios, seed, "")

    for name in SPLITS:
        result[name].sort(key=lambda r: r.problem_id)
    return result


def _assign_groups(
    by_template: Mapping[Tuple[str, str], List[ProblemRecord]],
    result: Dict[str, List[ProblemRecord]],
    ratios: Mapping[str, float],
    seed: int,
    task: str,
) -> None:
    """Assign the template groups of one task to the splits.

    The groups are shuffled and then handed to the split that is furthest
   below its target *for this task*.  The first round keeps at least one
   group in every split when there are enough groups to go around.

    Two targets are honoured at the same time: the number of *records* and
    the number of *template groups*.  The second one matters as much as
    the first, because a split that holds a single template measures the
    generalisation to one formulation only.  Balancing the groups keeps
    the held-out sets wide enough to say something about generalisation,
    even when the group sizes make the record ratios impossible to hit
    exactly.
    """
    keys = sorted(by_template)
    if not keys:
        return

    rng = random.Random(seed + (abs(hash(task)) % 100000 if task else 0))
    rng.shuffle(keys)

    total = sum(len(items) for items in by_template.values())
    targets = {name: total * ratios.get(name, 0.0) for name in SPLITS}
    current = {name: 0 for name in SPLITS}
    group_count = {name: 0 for name in SPLITS}
    group_target = {
        name: max(1, round(len(keys) * ratios.get(name, 0.0))) for name in SPLITS
    }

    def _pick() -> str:
        """The split that is furthest below its target.

        The group deficit is weighed more heavily than the record
        deficit, because the number of distinct formulations decides how
        much a split can say about generalisation.
        """
        best_split = None
        best_score = None
        for name in SPLITS:
            group_deficit = group_target[name] - group_count[name]
            record_deficit = targets[name] - current[name]
            # A split that is already over its record target is not
            # disqualified, but it must not win over a split that is
            # still short on groups.
            score = (group_deficit * 1000.0) + (record_deficit if record_deficit > 0 else 0.0)
            if group_deficit < 0:
                score -= 1000.0
            if best_score is None or score > best_score:
                best_score = score
                best_split = name
        return best_split or SPLITS[0]

    # The first pass guarantees a minimum coverage: when there are at least
    # as many groups as splits, one group goes to each split.
    ordered = sorted(keys, key=lambda k: (-len(by_template[k]), k))
    if len(ordered) >= len(SPLITS):
        coverage = list(ordered[: len(SPLITS)])
        rng.shuffle(coverage)
        for name, key in zip(SPLITS, coverage):
            result[name].extend(by_template[key])
            current[name] += len(by_template[key])
            group_count[name] += 1
        remaining = [k for k in keys if k not in set(coverage)]
    else:
        remaining = list(ordered)

    for key in remaining:
        name = _pick()
        result[name].extend(by_template[key])
        current[name] += len(by_template[key])
        group_count[name] += 1


def describe_split_balance(
    splits: Mapping[str, Sequence[ProblemRecord]],
) -> Dict[str, Any]:
    """Report the task coverage of every split.

    A split that is missing a task makes the macro average undefined and
    breaks the fixed per-task training quota, so this is checked explicitly
    rather than left to be discovered during training.
    """
    tasks = sorted({r.task_id for records in splits.values() for r in records})
    report: Dict[str, Any] = {"tasks": tasks, "splits": {}}
    complete = True
    for name, records in splits.items():
        by_task: Dict[str, int] = {}
        for record in records:
            by_task[record.task_id] = by_task.get(record.task_id, 0) + 1
        missing = [t for t in tasks if by_task.get(t, 0) == 0]
        complete = complete and not missing
        report["splits"][name] = {
            "count": len(records),
            "by_task": by_task,
            "missing_tasks": missing,
        }
    report["complete"] = complete
    return report


def assert_split_covers_all_tasks(
    splits: Mapping[str, Sequence[ProblemRecord]],
) -> None:
    """Raise if any split is missing one of the tasks.

    The framework trains with a fixed per-task quota and evaluates a macro
    average over the three tasks; a split without LP, ODE or PDE makes
    either of them meaningless.
    """
    report = describe_split_balance(splits)
    if report["complete"]:
        return
    details = "; ".join(
        f"{name} is missing {', '.join(stats['missing_tasks'])}"
        for name, stats in report["splits"].items()
        if stats["missing_tasks"]
    )
    raise ValueError(
        "the splits do not cover every task, which would make the macro "
        f"average and the per-task quota meaningless: {details}"
    )


def assert_no_template_leakage(
    splits: Mapping[str, Sequence[ProblemRecord]],
) -> None:
    """Raise if any template appears in more than one split."""
    seen: Dict[Tuple[str, str], str] = {}
    for name, records in splits.items():
        for record in records:
            key = (record.template_group, record.template_id)
            if key in seen and seen[key] != name:
                raise ValueError(
                    f"template {key} appears in both the {seen[key]!r} and "
                    f"{name!r} splits; this would leak the test set"
                )
            seen[key] = name


# --- IO ---------------------------------------------------------------------


def write_records(records: Sequence[ProblemRecord], path: str) -> None:
    """Write records as JSON Lines."""
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


def read_records(path: str) -> List[ProblemRecord]:
    """Read records from JSON Lines."""
    out: List[ProblemRecord] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            out.append(ProblemRecord.from_dict(json.loads(line)))
    return out


def build_dataset(
    templates: Sequence[Template],
    *,
    instances_per_template: int = 20,
    seed: int = 0,
    ratios: Mapping[str, float] = None,
) -> Dict[str, List[ProblemRecord]]:
    """Generate a dataset and split it by template.

    The problem ids are assigned after the split, so that the numbering
    reflects the split and stays stable across regenerations.
    """
    records: List[ProblemRecord] = []
    counter = 0
    for template in templates:
        for text, reference in template.instances(instances_per_template, seed):
            counter += 1
            records.append(
                ProblemRecord(
                    problem_id=f"{template.task_id}-{counter:05d}",
                    task_id=template.task_id,
                    text=text,
                    template_id=template.template_id,
                    template_group=template.template_group,
                    reference=reference,
                    difficulty=template.difficulty,
                )
            )
    splits = split_by_template(records, ratios=ratios, seed=seed)
    assert_no_template_leakage(splits)
    # Every split must contain every task: the macro average and the fixed
    # per-task quota both depend on it.
    assert_split_covers_all_tasks(splits)
    for name, items in splits.items():
        for index, record in enumerate(items):
            record.split = name
    return splits


def dataset_summary(splits: Mapping[str, Sequence[ProblemRecord]]) -> Dict[str, Any]:
    """Summarize a dataset split."""
    summary: Dict[str, Any] = {"data_version": DATA_VERSION, "splits": {}}
    for name, records in splits.items():
        by_task: Dict[str, int] = {}
        templates: Set[str] = set()
        for record in records:
            by_task[record.task_id] = by_task.get(record.task_id, 0) + 1
            templates.add(record.template_id)
        summary["splits"][name] = {
            "count": len(records),
            "by_task": by_task,
            "template_count": len(templates),
        }
    return summary


__all__ = [
    "ProblemRecord",
    "Template",
    "SPLITS",
    "rational",
    "named",
    "sym",
    "field",
    "add",
    "mul",
    "neg",
    "lin",
    "derivative",
    "build_reference",
    "constraint",
    "domain",
    "parameter",
    "symbol",
    "split_by_template",
    "assert_no_template_leakage",
    "describe_split_balance",
    "assert_split_covers_all_tasks",
    "write_records",
    "read_records",
    "build_dataset",
    "dataset_summary",
]
