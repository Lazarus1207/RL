"""Build the verifier audit set and produce the discrimination matrix.

The unit tests check that *correct* answers are accepted.  They do not
check that *wrong* answers are rejected, which is the property that
matters most for a verifiable reward: a false acceptance is a wrong
reward, and a wrong reward is a wrong gradient.

This script builds an audit set for every task, with three kinds of
cases:

* **positive** -- the reference itself; it must be accepted;
* **equivalent** -- a legal rewriting of the reference (a renaming, a
  positive scalar multiple, the two sides of a constraint swapped, ...);
  it must be accepted;
* **defective** -- a targeted defect (a wrong coefficient, a dropped
  constraint, a flipped inequality, ...); it must be rejected.

The result is the discrimination matrix of section B.8: the false
acceptance rate, the false rejection rate and the undecidable rate.

Usage::

    python -m scripts.build_audit --data data/dataset --output runs/audit
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

from nl2mp.data import read_records
from nl2mp.verify.report import Verdict
from nl2mp.verify.runtime import ProblemContext, VerificationRuntime


# --- the expression helpers -------------------------------------------------


def _rational(numerator: int, denominator: int = 1) -> Dict[str, Any]:
    return {"op": "rational", "num": numerator, "den": denominator}


def _symbol(name: str) -> Dict[str, Any]:
    return {"op": "symbol", "id": name}


def _field(name: str) -> Dict[str, Any]:
    return {"op": "field", "id": name}


def _mul(*args: Dict[str, Any]) -> Dict[str, Any]:
    return {"op": "mul", "args": list(args)}


def _neg(arg: Dict[str, Any]) -> Dict[str, Any]:
    return {"op": "neg", "arg": arg}


def _scale(expr: Dict[str, Any], factor: int) -> Dict[str, Any]:
    """Multiply an expression by a positive integer."""
    return _mul(_rational(factor), expr)


# --- the mutators -----------------------------------------------------------
#
# Every mutator takes the reference IR (a plain dict) and returns a
# modified copy.  A mutator that cannot apply to a given reference returns
# None, and the case is skipped.


def _rename_symbols(reference: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Rename every state variable to a fresh name."""
    out = copy.deepcopy(reference)
    mapping: Dict[str, str] = {}
    for symbol in out.get("symbols", []):
        if symbol.get("role") in ("state", "decision", "unknown"):
            old = symbol.get("id")
            if old:
                mapping[old] = f"zz_{old}"
                symbol["id"] = f"zz_{old}"

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("op") in ("symbol", "field"):
                name = node.get("id")
                if name in mapping:
                    node["id"] = mapping[name]
            elif node.get("op") == "derivative":
                # A derivative refers to its variable by a plain string.
                name = node.get("field")
                if name in mapping:
                    node["field"] = mapping[name]
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(out)

    # The source bindings refer to the symbols by id, so they have to be
    # renamed as well.  A renamed answer keeps its bindings consistent.
    for binding in out.get("source_bindings", []) or []:
        symbol_id = binding.get("symbol_id")
        if symbol_id in mapping:
            binding["symbol_id"] = mapping[symbol_id]
    return out


def _scale_objective(reference: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Multiply the objective by a positive integer."""
    out = copy.deepcopy(reference)
    objective = out.get("objective")
    if not objective or not objective.get("expression"):
        return None
    objective["expression"] = _scale(objective["expression"], 3)
    return out


def _swap_constraint_sides(reference: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Swap the two sides of the first constraint.

    Writing ``a <= b`` as ``b >= a`` describes the same constraint.  The
    relation is flipped and the two sides are exchanged, but nothing is
    negated: negating the sides as well would turn the constraint into its
    opposite.
    """
    out = copy.deepcopy(reference)
    constraints = out.get("constraints") or []
    if not constraints:
        return None
    constraint = constraints[0]
    lhs, rhs = constraint.get("lhs"), constraint.get("rhs")
    if lhs is None or rhs is None:
        return None
    constraint["lhs"] = rhs
    constraint["rhs"] = lhs
    if constraint.get("relation") == "<=":
        constraint["relation"] = ">="
    elif constraint.get("relation") == ">=":
        constraint["relation"] = "<="
    return out


def _flip_constraint_relation(reference: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Flip the relation of the first constraint."""
    out = copy.deepcopy(reference)
    constraints = out.get("constraints") or []
    if not constraints:
        return None
    constraint = constraints[0]
    if constraint.get("relation") == "<=":
        constraint["relation"] = ">="
    elif constraint.get("relation") == ">=":
        constraint["relation"] = "<="
    else:
        return None
    return out


def _scale_constraint(reference: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Multiply the first constraint by a positive integer."""
    out = copy.deepcopy(reference)
    constraints = out.get("constraints") or []
    if not constraints:
        return None
    constraint = constraints[0]
    constraint["lhs"] = _scale(constraint["lhs"], 2)
    constraint["rhs"] = _scale(constraint["rhs"], 2)
    return out


def _drop_constraint(reference: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Remove one constraint."""
    out = copy.deepcopy(reference)
    constraints = out.get("constraints") or []
    if len(constraints) < 2:
        return None
    constraints.pop()
    return out


def _add_constraint(reference: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Add a redundant constraint."""
    out = copy.deepcopy(reference)
    constraints = out.get("constraints") or []
    if not constraints:
        return None
    constraints.append(copy.deepcopy(constraints[0]))
    return out


def _scale_equation(reference: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Multiply the first equation by a positive integer."""
    out = copy.deepcopy(reference)
    equations = out.get("equations") or []
    if not equations:
        return None
    equation = equations[0]
    equation["lhs"] = _scale(equation["lhs"], 2)
    equation["rhs"] = _scale(equation["rhs"], 2)
    return out


def _move_negation(reference: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Rewrite ``-(a * b)`` as ``a * (-b)``.

    This is the transformation that the ``neg`` bug used to break.
    """
    out = copy.deepcopy(reference)
    equations = out.get("equations") or []
    if not equations:
        return None
    rhs = equations[0].get("rhs") or {}
    if rhs.get("op") != "neg":
        return None
    inner = rhs.get("arg") or {}
    if inner.get("op") != "mul":
        return None
    args = list(inner.get("args") or [])
    if len(args) != 2:
        return None
    equations[0]["rhs"] = _mul(args[0], _neg(args[1]))
    return out


def _break_coefficient(reference: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Double a coefficient in the first equation."""
    out = copy.deepcopy(reference)
    equations = out.get("equations") or []
    if not equations:
        return None
    rhs = equations[0].get("rhs") or {}
    if rhs.get("op") != "mul":
        return None
    args = list(rhs.get("args") or [])
    if not args:
        return None
    for index, arg in enumerate(args):
        if arg.get("op") == "symbol":
            args[index] = _mul(_rational(2), arg)
            break
    else:
        return None
    rhs["args"] = args
    return out


def _drop_initial_condition(reference: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Remove one initial condition."""
    out = copy.deepcopy(reference)
    conditions = out.get("initial_conditions") or []
    if not conditions:
        return None
    conditions.pop()
    return out


def _drop_boundary_condition(reference: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Remove one boundary condition."""
    out = copy.deepcopy(reference)
    conditions = out.get("boundary_conditions") or []
    if not conditions:
        return None
    conditions.pop()
    return out


def _flip_objective_sense(reference: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Turn a maximization into a minimization."""
    out = copy.deepcopy(reference)
    objective = out.get("objective")
    if not objective:
        return None
    sense = str(objective.get("sense", "")).lower()
    if sense in ("max", "maximize", "maximise"):
        objective["sense"] = "min"
    elif sense in ("min", "minimize", "minimise"):
        objective["sense"] = "max"
    else:
        return None
    return out


# --- the case table ---------------------------------------------------------


EQUIVALENT_CASES: List[Tuple[str, str, Callable, str]] = [
    ("rename", "variable_rename", _rename_symbols, "the state variables are renamed"),
    (
        "equivalent",
        "objective_scaled",
        _scale_objective,
        "the objective is multiplied by a positive constant",
    ),
    (
        "equivalent",
        "constraint_sides_swapped",
        _swap_constraint_sides,
        "the two sides of a constraint are swapped",
    ),
    (
        "equivalent",
        "constraint_scaled",
        _scale_constraint,
        "a constraint is multiplied by a positive constant",
    ),
    (
        "equivalent",
        "equation_scaled",
        _scale_equation,
        "an equation is multiplied by a positive constant",
    ),
    (
        "equivalent",
        "negation_moved",
        _move_negation,
        "the negation is moved inside the product",
    ),
]

DEFECTIVE_CASES: List[Tuple[str, str, Callable, str]] = [
    (
        "defective",
        "constraint_relation_flipped",
        _flip_constraint_relation,
        "the relation of a constraint is flipped",
    ),
    (
        "defective",
        "constraint_dropped",
        _drop_constraint,
        "one constraint is missing",
    ),
    (
        "defective",
        "constraint_added",
        _add_constraint,
        "a redundant constraint is added",
    ),
    (
        "defective",
        "objective_sense_flipped",
        _flip_objective_sense,
        "the optimisation direction is reversed",
    ),
    (
        "defective",
        "coefficient_wrong",
        _break_coefficient,
        "a coefficient in an equation is wrong",
    ),
    (
        "defective",
        "initial_condition_dropped",
        _drop_initial_condition,
        "an initial condition is missing",
    ),
    (
        "defective",
        "boundary_condition_dropped",
        _drop_boundary_condition,
        "a boundary condition is missing",
    ),
]


# --- the audit --------------------------------------------------------------


def _problem_context(record: Any) -> ProblemContext:
    return ProblemContext(
        problem_id=record.problem_id,
        task_id=record.task_id,
        text=record.text,
        reference_ir=record.reference_ir(),
        allowed_renames=record.allowed_renames,
        unit_labels=record.unit_labels,
        requirements=tuple(record.requirements),
    )


def build_cases(records: List[Any]) -> List[Dict[str, Any]]:
    """Build the audit cases for the given records."""
    cases: List[Dict[str, Any]] = []
    for record in records:
        reference = record.reference
        base = {
            "problem_id": record.problem_id,
            "task_id": record.task_id,
            "template_id": record.template_id,
        }

        # The positive case.
        cases.append(
            {
                **base,
                "kind": "positive",
                "defect_type": "none",
                "description": "the reference itself",
                "reference": reference,
                "expected": Verdict.PASS,
            }
        )

        for kind, defect_type, mutator, description in EQUIVALENT_CASES:
            mutated = mutator(reference)
            if mutated is None:
                continue
            cases.append(
                {
                    **base,
                    "kind": kind,
                    "defect_type": defect_type,
                    "description": description,
                    "reference": mutated,
                    "expected": Verdict.PASS,
                }
            )

        for kind, defect_type, mutator, description in DEFECTIVE_CASES:
            mutated = mutator(reference)
            if mutated is None:
                continue
            cases.append(
                {
                    **base,
                    "kind": kind,
                    "defect_type": defect_type,
                    "description": description,
                    "reference": mutated,
                    "expected": Verdict.FAIL,
                }
            )
    return cases


def run_audit(
    records: List[Any], runtime: VerificationRuntime
) -> Dict[str, Any]:
    """Run the audit and return the discrimination matrix."""
    cases = build_cases(records)
    by_problem = {record.problem_id: record for record in records}
    rows: List[Dict[str, Any]] = []

    for index, case in enumerate(cases):
        record = by_problem[case["problem_id"]]
        context = _problem_context(record)
        text = json.dumps(case["reference"], ensure_ascii=False)
        report = runtime.verify(context, text, f"audit-{index}")

        expected = case["expected"]
        actual = report.verdict
        agrees = actual is expected

        rows.append(
            {
                "problem_id": case["problem_id"],
                "task_id": case["task_id"],
                "template_id": case["template_id"],
                "kind": case["kind"],
                "defect_type": case["defect_type"],
                "description": case["description"],
                "expected": expected.value,
                "actual": actual.value,
                "agrees": agrees,
                "failure_class": getattr(
                    getattr(report, "failure_class", None), "value", None
                ),
                "unknown_reason": getattr(report, "unknown_reason", None),
            }
        )

    # --- the three indicators ---
    positives = [r for r in rows if r["kind"] == "positive"]
    equivalents = [r for r in rows if r["kind"] == "equivalent"]
    defectives = [r for r in rows if r["kind"] == "defective"]

    def _rate(subset: List[Dict[str, Any]], wrong: str) -> float:
        if not subset:
            return 0.0
        return sum(1 for r in subset if r["actual"] == wrong) / len(subset)

    false_accepts = [r for r in defectives if r["actual"] == "PASS"]
    false_rejects = [r for r in equivalents if r["actual"] == "FAIL"]
    undecidable = [r for r in positives if r["actual"] == "UNKNOWN"]

    by_defect: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        entry = by_defect.setdefault(
            row["defect_type"],
            {
                "kind": row["kind"],
                "total": 0,
                "agrees": 0,
                "false_accept": 0,
                "false_reject": 0,
                "undecidable": 0,
            },
        )
        entry["total"] += 1
        if row["agrees"]:
            entry["agrees"] += 1
        if row["actual"] == "PASS" and row["expected"] == "FAIL":
            entry["false_accept"] += 1
        if row["actual"] == "FAIL" and row["expected"] == "PASS":
            entry["false_reject"] += 1
        if row["actual"] == "UNKNOWN":
            entry["undecidable"] += 1

    return {
        "totals": {
            "cases": len(rows),
            "positive": len(positives),
            "equivalent": len(equivalents),
            "defective": len(defectives),
            "agree": sum(1 for r in rows if r["agrees"]),
        },
        "indicators": {
            "false_acceptance_rate": _rate(defectives, "PASS"),
            "false_rejection_rate": _rate(equivalents, "FAIL"),
            "undecidable_rate": _rate(positives, "UNKNOWN"),
            "overall_agreement": (
                sum(1 for r in rows if r["agrees"]) / len(rows) if rows else 0.0
            ),
        },
        "by_defect_type": by_defect,
        "false_accepts": false_accepts,
        "false_rejects": false_rejects,
        "undecidables": undecidable,
        "rows": rows,
        "verifier_stats": dict(runtime.stats),
    }


def format_matrix(matrix: Dict[str, Any]) -> str:
    """Render the matrix as a readable table."""
    lines = []
    totals = matrix["totals"]
    indicators = matrix["indicators"]

    lines.append("The verifier audit")
    lines.append("=" * 78)
    lines.append(
        f"cases: {totals['cases']}  "
        f"(positive {totals['positive']}, "
        f"equivalent {totals['equivalent']}, "
        f"defective {totals['defective']})"
    )
    lines.append("")
    lines.append(
        f"  the false acceptance rate : {indicators['false_acceptance_rate']:.3f}"
        "   (a defective answer that was accepted)"
    )
    lines.append(
        f"  the false rejection rate  : {indicators['false_rejection_rate']:.3f}"
        "   (an equivalent answer that was rejected)"
    )
    lines.append(
        f"  the undecidable rate      : {indicators['undecidable_rate']:.3f}"
        "   (a correct answer the verifier could not decide)"
    )
    lines.append(f"  the overall agreement     : {indicators['overall_agreement']:.3f}")
    lines.append("")
    lines.append("by defect type")
    lines.append("-" * 78)
    lines.append(
        f"{'defect type':<32}{'cases':>6}{'ok':>6}{'accept':>8}{'reject':>8}{'unk':>6}"
    )
    for name in sorted(matrix["by_defect_type"]):
        entry = matrix["by_defect_type"][name]
        lines.append(
            f"{name:<32}{entry['total']:>6}{entry['agrees']:>6}"
            f"{entry['false_accept']:>8}{entry['false_reject']:>8}"
            f"{entry['undecidable']:>6}"
        )

    for label, key in (
        ("the false accepts", "false_accepts"),
        ("the false rejects", "false_rejects"),
        ("the undecidables", "undecidables"),
    ):
        entries = matrix[key]
        if entries:
            lines.append("")
            lines.append(f"{label} ({len(entries)})")
            for entry in entries[:10]:
                lines.append(
                    f"  {entry['problem_id']:<12}{entry['task_id']:<5}"
                    f"{entry['defect_type']:<32}"
                    f"expected {entry['expected']}, got {entry['actual']}"
                )
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Audit the verifier.")
    parser.add_argument("--data", default="data/dataset", help="dataset directory")
    parser.add_argument("--split", default="dev", help="split to audit")
    parser.add_argument("--output", default="runs/audit", help="output directory")
    parser.add_argument("--limit", type=int, default=0, help="only audit the first N")
    args = parser.parse_args(argv)

    path = os.path.join(args.data, f"{args.split}.jsonl")
    if not os.path.exists(path):
        print(f"the dataset {path} does not exist; run scripts.build_data first.")
        return 1

    records = read_records(path)
    if args.limit:
        records = records[: args.limit]
    if not records:
        print("there are no records to audit.")
        return 1

    print(f"Auditing {len(records)} records of the {args.split} split...")
    runtime = VerificationRuntime()
    matrix = run_audit(records, runtime)
    print()
    print(format_matrix(matrix))

    os.makedirs(args.output, exist_ok=True)
    path_out = os.path.join(args.output, "audit_matrix.json")
    with open(path_out, "w", encoding="utf-8") as handle:
        json.dump(matrix, handle, ensure_ascii=False, indent=2)
    print()
    print(f"Wrote the matrix to {path_out}")

    indicators = matrix["indicators"]
    if indicators["false_acceptance_rate"] > 0:
        print()
        print("WARNING: the verifier accepts defective answers.  The reward")
        print("would be wrong, and the training signal would be wrong with it.")
        return 1
    print()
    print("The verifier rejects every defective case in this audit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
