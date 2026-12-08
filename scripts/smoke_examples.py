"""Smoke test of the verification stack on the three framework examples.

Run with:  python -m scripts.smoke_examples
"""

from __future__ import annotations

import json
import sys

from nl2mp.ir.model import ModelIR
from nl2mp.ir.normalize import (
    align_variables,
    canonicalize_lp,
    canonicalize_ode,
    canonicalize_pde,
)
from nl2mp.ir.parser import parse_model_ir
from nl2mp.verify.runtime import ProblemContext, VerificationRuntime

# --- LP example (section 1.4) ----------------------------------------------

LP_REFERENCE = {
    "schema_version": "mir-v1",
    "task_type": "LP",
    "status": "complete",
    "symbols": [
        {"id": "x1", "role": "decision", "meaning": "产量 of product 1"},
        {"id": "x2", "role": "decision", "meaning": "产量 of product 2"},
    ],
    "objective": {
        "sense": "maximize",
        "expression": {
            "op": "add",
            "args": [
                {
                    "op": "mul",
                    "args": [
                        {"op": "rational", "num": 3, "den": 1},
                        {"op": "symbol", "id": "x1"},
                    ],
                },
                {
                    "op": "mul",
                    "args": [
                        {"op": "rational", "num": 5, "den": 1},
                        {"op": "symbol", "id": "x2"},
                    ],
                },
            ],
        },
    },
    "constraints": [
        {
            "lhs": {
                "op": "add",
                "args": [
                    {"op": "symbol", "id": "x1"},
                    {
                        "op": "mul",
                        "args": [
                            {"op": "rational", "num": 2, "den": 1},
                            {"op": "symbol", "id": "x2"},
                        ],
                    },
                ],
            },
            "relation": "<=",
            "rhs": {"op": "rational", "num": 10, "den": 1},
        },
        {
            "lhs": {
                "op": "add",
                "args": [
                    {
                        "op": "mul",
                        "args": [
                            {"op": "rational", "num": 2, "den": 1},
                            {"op": "symbol", "id": "x1"},
                        ],
                    },
                    {"op": "symbol", "id": "x2"},
                ],
            },
            "relation": "<=",
            "rhs": {"op": "rational", "num": 12, "den": 1},
        },
    ],
    "domains": [
        {
            "variable": "x1",
            "lower": {"op": "rational", "num": 0, "den": 1},
            "upper": None,
            "lower_inclusive": True,
            "upper_inclusive": True,
        },
        {
            "variable": "x2",
            "lower": {"op": "rational", "num": 0, "den": 1},
            "upper": None,
            "lower_inclusive": True,
            "upper_inclusive": True,
        },
    ],
    "source_bindings": [
        {"symbol_id": "x1", "entity": "产品一", "quantity": "产量"},
        {"symbol_id": "x2", "entity": "产品二", "quantity": "产量"},
    ],
}


def _lp_candidate(drop_constraint: bool = False, wrong_rhs: bool = False) -> dict:
    data = json.loads(json.dumps(LP_REFERENCE))
    if drop_constraint:
        data["constraints"] = data["constraints"][:1]
    if wrong_rhs:
        data["constraints"][1]["rhs"] = {"op": "rational", "num": 11, "den": 1}
    return data


# --- ODE example (section 1.4) ---------------------------------------------

ODE_REFERENCE = {
    "schema_version": "mir-v1",
    "task_type": "ODE",
    "status": "complete",
    "symbols": [
        {
            "id": "t",
            "role": "independent",
            "coordinate_kind": "time",
            "unit": "hour",
            "meaning": "elapsed time",
        },
        {
            "id": "M",
            "role": "state",
            "depends_on": ["t"],
            "unit": "gram",
            "meaning": "remaining mass",
        },
    ],
    "parameters": [
        {"id": "k", "value": {"num": 1, "den": 5}, "unit": "1/hour"},
        {"id": "M0", "value": {"num": 10, "den": 1}, "unit": "gram"},
    ],
    "domains": [
        {
            "variable": "t",
            "lower": {"op": "rational", "num": 0, "den": 1},
            "upper": {"op": "rational", "num": 5, "den": 1},
            "lower_inclusive": True,
            "upper_inclusive": True,
        }
    ],
    "equations": [
        {
            "lhs": {"op": "derivative", "field": "M", "orders": {"t": 1}},
            "rhs": {
                "op": "neg",
                "arg": {
                    "op": "mul",
                    "args": [
                        {"op": "symbol", "id": "k"},
                        {"op": "field", "id": "M"},
                    ],
                },
            },
        }
    ],
    "initial_conditions": [
        {
            "at": {"t": {"op": "rational", "num": 0, "den": 1}},
            "lhs": {"op": "field", "id": "M"},
            "rhs": {"op": "symbol", "id": "M0"},
        }
    ],
    "source_bindings": [
        {"symbol_id": "M", "entity": "物质", "quantity": "质量"}
    ],
}


# --- PDE example (section 1.4) ---------------------------------------------

PDE_REFERENCE = {
    "schema_version": "mir-v1",
    "task_type": "PDE",
    "status": "complete",
    "symbols": [
        {
            "id": "x",
            "role": "independent",
            "coordinate_kind": "space",
            "unit": "meter",
            "meaning": "position along the rod",
        },
        {
            "id": "t",
            "role": "independent",
            "coordinate_kind": "time",
            "unit": "second",
            "meaning": "elapsed time",
        },
        {
            "id": "u",
            "role": "state",
            "depends_on": ["x", "t"],
            "unit": "kelvin",
            "meaning": "temperature deviation",
        },
    ],
    "parameters": [
        {"id": "kappa", "value": {"num": 1, "den": 10}, "unit": "m^2/second"},
        {"id": "L", "value": {"num": 1, "den": 1}, "unit": "meter"},
        {"id": "T", "value": {"num": 2, "den": 1}, "unit": "second"},
    ],
    "domains": [
        {
            "variable": "x",
            "lower": {"op": "rational", "num": 0, "den": 1},
            "upper": {"op": "symbol", "id": "L"},
            "lower_inclusive": False,
            "upper_inclusive": False,
        },
        {
            "variable": "t",
            "lower": {"op": "rational", "num": 0, "den": 1},
            "upper": {"op": "symbol", "id": "T"},
            "lower_inclusive": False,
            "upper_inclusive": True,
        },
    ],
    "geometry": {
        "kind": "interval",
        "spatial_coordinates": ["x"],
        "length": {"op": "symbol", "id": "L"},
    },
    "equations": [
        {
            "lhs": {"op": "derivative", "field": "u", "orders": {"t": 1}},
            "rhs": {
                "op": "mul",
                "args": [
                    {"op": "symbol", "id": "kappa"},
                    {"op": "derivative", "field": "u", "orders": {"x": 2}},
                ],
            },
        }
    ],
    "initial_conditions": [
        {
            "at": {"t": {"op": "rational", "num": 0, "den": 1}},
            "lhs": {"op": "field", "id": "u"},
            "rhs": {
                "op": "mul",
                "args": [
                    {"op": "rational", "num": 10, "den": 1},
                    {
                        "op": "function",
                        "name": "sin",
                        "arg": {
                            "op": "mul",
                            "args": [
                                {
                                    "op": "mul",
                                    "args": [
                                        {"op": "rational", "num": 3, "den": 1},
                                        {"op": "symbol", "id": "pi"},
                                    ],
                                },
                                {
                                    "op": "mul",
                                    "args": [
                                        {
                                            "op": "mul",
                                            "args": [
                                                {"op": "rational", "num": 1, "den": 1},
                                                {"op": "symbol", "id": "x"},
                                            ],
                                        },
                                        {
                                            "op": "mul",
                                            "args": [
                                                {"op": "rational", "num": 1, "den": 1},
                                                {"op": "symbol", "id": "L"},
                                            ],
                                        },
                                    ],
                                },
                            ],
                        },
                    },
                ],
            },
        }
    ],
    "boundary_conditions": [
        {
            "boundary_id": "x_lower",
            "operator": {"op": "field", "id": "u"},
            "rhs": {"op": "rational", "num": 0, "den": 1},
        },
        {
            "boundary_id": "x_upper",
            "operator": {"op": "field", "id": "u"},
            "rhs": {"op": "rational", "num": 0, "den": 1},
        },
    ],
    "source_bindings": [
        {"symbol_id": "u", "entity": "温度偏差", "quantity": "温度"}
    ],
}


def main() -> int:
    runtime = VerificationRuntime()
    failures = 0

    cases = [
        ("LP exact", "LP", LP_REFERENCE, LP_REFERENCE, VerdictExpected("PASS")),
        ("LP dropped constraint", "LP", _lp_candidate(drop_constraint=True), LP_REFERENCE, "FAIL"),
        ("LP wrong rhs", "LP", _lp_candidate(wrong_rhs=True), LP_REFERENCE, "FAIL"),
        ("ODE exact", "ODE", ODE_REFERENCE, ODE_REFERENCE, "PASS"),
        ("PDE exact", "PDE", PDE_REFERENCE, PDE_REFERENCE, "PASS"),
    ]

    for name, task, candidate, reference, expected in cases:
        ref_ir = ModelIR.from_dict(reference)
        problem = ProblemContext(
            problem_id=name,
            task_id=task,
            text="(demo)",
            reference_ir=ref_ir,
        )
        text = json.dumps(candidate, ensure_ascii=False)
        report = runtime.verify(problem, text, candidate_id=name)
        ok = report.verdict.value == expected
        status = "OK " if ok else "BAD"
        if not ok:
            failures += 1
        print(
            f"[{status}] {name}: verdict={report.verdict.value} "
            f"(expected {expected}) evidence={report.evidence_level.value}"
        )
        if report.error_detail:
            print(f"        detail: {report.error_detail}")
        for comp in report.components:
            print(f"        component {comp.name}={comp.score:.2f}  {comp.detail}")

    print()
    print("stats:", runtime.stats)
    return 1 if failures else 0


class VerdictExpected(str):
    """Tiny helper so the case table can hold plain strings."""


if __name__ == "__main__":
    sys.exit(main())
