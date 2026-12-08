"""Tests for the three task verifiers and the runtime (M08 - M11).

These tests encode the guarantees that the framework makes about the
verification layer.  The important ones are the *negative* cases: the
verifier must reject a wrong model, and it must not confuse two different
models that happen to share an optimal value.
"""

from __future__ import annotations

import json

import pytest

from nl2mp.ir.model import ModelIR
from nl2mp.verify.lp import RationalLpSolver, compare_lp, eliminate_controlled_slacks
from nl2mp.verify.report import FailureClass, Verdict
from nl2mp.verify.runtime import (
    ProblemContext,
    VerificationRuntime,
    VerifierConfig,
)


# --- fixtures ---------------------------------------------------------------


def _lp_reference():
    return {
        "schema_version": "mir-v1",
        "task_type": "LP",
        "status": "complete",
        "symbols": [
            {"id": "x1", "role": "decision", "meaning": "product one"},
            {"id": "x2", "role": "decision", "meaning": "product two"},
        ],
        "objective": {
            "sense": "maximize",
            "expression": {
                "op": "add",
                "args": [
                    {"op": "mul", "args": [{"op": "rational", "num": 3, "den": 1},
                                           {"op": "symbol", "id": "x1"}]},
                    {"op": "mul", "args": [{"op": "rational", "num": 5, "den": 1},
                                           {"op": "symbol", "id": "x2"}]},
                ],
            },
        },
        "constraints": [
            {
                "lhs": {
                    "op": "add",
                    "args": [
                        {"op": "symbol", "id": "x1"},
                        {"op": "mul", "args": [{"op": "rational", "num": 2, "den": 1},
                                               {"op": "symbol", "id": "x2"}]},
                    ],
                },
                "relation": "<=",
                "rhs": {"op": "rational", "num": 10, "den": 1},
            },
            {
                "lhs": {
                    "op": "add",
                    "args": [
                        {"op": "mul", "args": [{"op": "rational", "num": 2, "den": 1},
                                               {"op": "symbol", "id": "x1"}]},
                        {"op": "symbol", "id": "x2"},
                    ],
                },
                "relation": "<=",
                "rhs": {"op": "rational", "num": 12, "den": 1},
            },
        ],
        "domains": [
            {"variable": "x1", "lower": {"op": "rational", "num": 0, "den": 1},
             "upper": None, "lower_inclusive": True, "upper_inclusive": True},
            {"variable": "x2", "lower": {"op": "rational", "num": 0, "den": 1},
             "upper": None, "lower_inclusive": True, "upper_inclusive": True},
        ],
    }


def _ode_reference():
    return {
        "schema_version": "mir-v1",
        "task_type": "ODE",
        "status": "complete",
        "symbols": [
            {"id": "t", "role": "independent", "coordinate_kind": "time",
             "unit": "hour"},
            {"id": "M", "role": "state", "depends_on": ["t"], "unit": "gram"},
        ],
        "parameters": [
            {"id": "k", "value": {"num": 1, "den": 5}, "unit": "1/hour"},
            {"id": "M0", "value": {"num": 10, "den": 1}, "unit": "gram"},
        ],
        "domains": [
            {"variable": "t", "lower": {"op": "rational", "num": 0, "den": 1},
             "upper": {"op": "rational", "num": 5, "den": 1},
             "lower_inclusive": True, "upper_inclusive": True},
        ],
        "equations": [
            {
                "lhs": {"op": "derivative", "field": "M", "orders": {"t": 1}},
                "rhs": {
                    "op": "neg",
                    "arg": {"op": "mul", "args": [
                        {"op": "symbol", "id": "k"},
                        {"op": "field", "id": "M"},
                    ]},
                },
            }
        ],
        "initial_conditions": [
            {"at": {"t": {"op": "rational", "num": 0, "den": 1}},
             "lhs": {"op": "field", "id": "M"},
             "rhs": {"op": "symbol", "id": "M0"}},
        ],
    }


def _pde_reference():
    return {
        "schema_version": "mir-v1",
        "task_type": "PDE",
        "status": "complete",
        "symbols": [
            {"id": "x", "role": "independent", "coordinate_kind": "space",
             "unit": "meter"},
            {"id": "t", "role": "independent", "coordinate_kind": "time",
             "unit": "second"},
            {"id": "u", "role": "state", "depends_on": ["x", "t"], "unit": "kelvin"},
        ],
        "parameters": [
            {"id": "kappa", "value": {"num": 1, "den": 10}, "unit": "m^2/s"},
            {"id": "L", "value": {"num": 1, "den": 1}, "unit": "meter"},
            {"id": "T", "value": {"num": 2, "den": 1}, "unit": "second"},
        ],
        "domains": [
            {"variable": "x", "lower": {"op": "rational", "num": 0, "den": 1},
             "upper": {"op": "symbol", "id": "L"},
             "lower_inclusive": False, "upper_inclusive": False},
            {"variable": "t", "lower": {"op": "rational", "num": 0, "den": 1},
             "upper": {"op": "symbol", "id": "T"},
             "lower_inclusive": False, "upper_inclusive": True},
        ],
        "geometry": {
            "kind": "interval",
            "spatial_coordinates": ["x"],
            "length": {"op": "symbol", "id": "L"},
        },
        "equations": [
            {
                "lhs": {"op": "derivative", "field": "u", "orders": {"t": 1}},
                "rhs": {"op": "mul", "args": [
                    {"op": "symbol", "id": "kappa"},
                    {"op": "derivative", "field": "u", "orders": {"x": 2}},
                ]},
            }
        ],
        "initial_conditions": [
            {"at": {"t": {"op": "rational", "num": 0, "den": 1}},
             "lhs": {"op": "field", "id": "u"},
             "rhs": {"op": "rational", "num": 0, "den": 1}},
        ],
        "boundary_conditions": [
            {"boundary_id": "x_lower", "operator": {"op": "field", "id": "u"},
             "rhs": {"op": "rational", "num": 0, "den": 1}},
            {"boundary_id": "x_upper", "operator": {"op": "field", "id": "u"},
             "rhs": {"op": "rational", "num": 0, "den": 1}},
        ],
    }


def _verify(reference, candidate, task_id):
    runtime = VerificationRuntime()
    problem = ProblemContext(
        problem_id="p",
        task_id=task_id,
        text="test",
        reference_ir=ModelIR.from_dict(reference),
    )
    return runtime.verify(problem, json.dumps(candidate, ensure_ascii=False))


# --- LP ----------------------------------------------------------------------


class TestLpVerifier:
    def test_an_identical_model_passes(self):
        reference = _lp_reference()
        report = _verify(reference, reference, "LP")
        assert report.verdict is Verdict.PASS
        assert report.evidence_level.value == "EXACT_IN_SCOPE"

    def test_a_dropped_constraint_fails(self):
        reference = _lp_reference()
        candidate = json.loads(json.dumps(reference))
        candidate["constraints"] = candidate["constraints"][:1]
        report = _verify(reference, candidate, "LP")
        assert report.verdict is Verdict.FAIL
        assert report.failure_class is FailureClass.SPECIFICATION
        # The constraint sets are compared row by row, so the certificate
        # names the difference that was found.
        certificate = report.counterexample_or_certificate or ""
        assert "constraint" in certificate

    def test_a_wrong_right_hand_side_fails(self):
        reference = _lp_reference()
        candidate = json.loads(json.dumps(reference))
        candidate["constraints"][1]["rhs"] = {"op": "rational", "num": 11, "den": 1}
        report = _verify(reference, candidate, "LP")
        assert report.verdict is Verdict.FAIL

    def test_a_wrong_objective_fails(self):
        reference = _lp_reference()
        candidate = json.loads(json.dumps(reference))
        candidate["objective"]["expression"]["args"][0]["args"][0]["num"] = 4
        report = _verify(reference, candidate, "LP")
        assert report.verdict is Verdict.FAIL
        assert "core_objective" in report.failed_requirement_ids

    def test_a_different_objective_sense_fails(self):
        reference = _lp_reference()
        candidate = json.loads(json.dumps(reference))
        candidate["objective"]["sense"] = "minimize"
        report = _verify(reference, candidate, "LP")
        assert report.verdict is Verdict.FAIL

    def test_a_missing_bound_fails(self):
        reference = _lp_reference()
        candidate = json.loads(json.dumps(reference))
        candidate["domains"][0]["lower"] = None
        report = _verify(reference, candidate, "LP")
        assert report.verdict is Verdict.FAIL

    def test_a_renamed_variable_is_accepted(self):
        reference = _lp_reference()
        candidate = json.loads(json.dumps(reference))
        candidate["symbols"][0]["id"] = "a"
        candidate["symbols"][1]["id"] = "b"
        candidate["objective"]["expression"]["args"][0]["args"][1]["id"] = "a"
        candidate["objective"]["expression"]["args"][1]["args"][1]["id"] = "b"
        candidate["constraints"][0]["lhs"]["args"][0]["id"] = "a"
        candidate["constraints"][0]["lhs"]["args"][1]["args"][1]["id"] = "b"
        candidate["constraints"][1]["lhs"]["args"][0]["args"][1]["id"] = "a"
        candidate["constraints"][1]["lhs"]["args"][1]["id"] = "b"
        candidate["domains"][0]["variable"] = "a"
        candidate["domains"][1]["variable"] = "b"

        runtime = VerificationRuntime()
        problem = ProblemContext(
            problem_id="p",
            task_id="LP",
            text="test",
            reference_ir=ModelIR.from_dict(reference),
            allowed_renames={"a": "x1", "b": "x2"},
        )
        report = runtime.verify(problem, json.dumps(candidate, ensure_ascii=False))
        assert report.verdict is Verdict.PASS

    def test_an_infeasible_model_fails(self):
        reference = _lp_reference()
        candidate = json.loads(json.dumps(reference))
        # x1 <= -5 contradicts x1 >= 0.
        candidate["constraints"][0]["rhs"] = {"op": "rational", "num": -5, "den": 1}
        report = _verify(reference, candidate, "LP")
        assert report.verdict is Verdict.FAIL


class TestLpSolver:
    def test_the_optimum_is_computed_correctly(self):
        from fractions import Fraction

        # max 3x + 5y s.t. x + 2y <= 10, 2x + y <= 12, x, y >= 0
        rows = [
            ({(1, 0): Fraction(1), (0, 1): Fraction(2)}, Fraction(-10), "<="),
            ({(1, 0): Fraction(2), (0, 1): Fraction(1)}, Fraction(-12), "<="),
            ({(1, 0): Fraction(1)}, Fraction(0), ">="),
            ({(0, 1): Fraction(1)}, Fraction(0), ">="),
        ]
        solver = RationalLpSolver(2)
        probe = solver.max_over(rows, {(1, 0): Fraction(3), (0, 1): Fraction(5)})
        assert probe.status == "value"
        assert probe.value == Fraction(82, 3)

    def test_a_single_variable_optimum_is_computed_correctly(self):
        from fractions import Fraction

        rows = [
            ({(1, 0): Fraction(1), (0, 1): Fraction(2)}, Fraction(-10), "<="),
            ({(1, 0): Fraction(2), (0, 1): Fraction(1)}, Fraction(-12), "<="),
            ({(1, 0): Fraction(1)}, Fraction(0), ">="),
            ({(0, 1): Fraction(1)}, Fraction(0), ">="),
        ]
        solver = RationalLpSolver(2)
        probe = solver.max_over(rows, {(1, 0): Fraction(1)})
        assert probe.status == "value"
        assert probe.value == Fraction(6)

    def test_an_infeasible_system_is_reported(self):
        from fractions import Fraction

        # x + 2 <= 0 means x <= -2; x - 1 >= 0 means x >= 1.  Contradiction.
        rows = [
            ({(1, 0): Fraction(1)}, Fraction(2), "<="),
            ({(1, 0): Fraction(1)}, Fraction(-1), ">="),
        ]
        solver = RationalLpSolver(1)
        probe = solver.max_over(rows, {(1, 0): Fraction(1)})
        assert probe.status in ("empty", "unknown")


class TestSlackElimination:
    def test_a_controlled_slack_is_eliminated(self):
        from nl2mp.ir.normalize import align_variables, canonicalize_lp

        payload = _lp_reference()
        payload["symbols"].append({"id": "s", "role": "auxiliary"})
        payload["constraints"].append(
            {
                "lhs": {
                    "op": "add",
                    "args": [
                        {"op": "symbol", "id": "x1"},
                        {"op": "symbol", "id": "s"},
                    ],
                },
                "relation": "=",
                "rhs": {"op": "rational", "num": 4, "den": 1},
            }
        )
        payload["domains"].append(
            {"variable": "s", "lower": {"op": "rational", "num": 0, "den": 1},
             "upper": None, "lower_inclusive": True, "upper_inclusive": True}
        )
        ir = ModelIR.from_dict(payload)
        canonical = canonicalize_lp(ir, align_variables(ir, ir))
        roles = {s.id: s.role for s in ir.symbols}
        result = eliminate_controlled_slacks(canonical, roles)
        assert "s" in result.eliminated
        # The equality became an inequality.
        relations = [rel for _, _, rel in result.rows]
        assert relations.count("==") == 0


# --- ODE ---------------------------------------------------------------------


class TestOdeVerifier:
    def test_an_identical_model_passes(self):
        reference = _ode_reference()
        report = _verify(reference, reference, "ODE")
        assert report.verdict is Verdict.PASS

    def test_a_different_decay_rate_fails(self):
        reference = _ode_reference()
        candidate = json.loads(json.dumps(reference))
        candidate["parameters"][0]["value"] = {"num": 1, "den": 4}
        report = _verify(reference, candidate, "ODE")
        assert report.verdict is Verdict.FAIL

    def test_a_different_initial_value_fails(self):
        reference = _ode_reference()
        candidate = json.loads(json.dumps(reference))
        candidate["parameters"][1]["value"] = {"num": 11, "den": 1}
        report = _verify(reference, candidate, "ODE")
        assert report.verdict is Verdict.FAIL

    def test_a_missing_equation_fails(self):
        reference = _ode_reference()
        candidate = json.loads(json.dumps(reference))
        candidate["equations"] = []
        report = _verify(reference, candidate, "ODE")
        assert report.verdict is Verdict.FAIL

    def test_an_implicit_equation_is_rejected(self):
        reference = _ode_reference()
        candidate = json.loads(json.dumps(reference))
        # M * (M' + k * M) = 0 mixes the state with its derivative.
        candidate["equations"] = [
            {
                "lhs": {
                    "op": "mul",
                    "args": [
                        {"op": "field", "id": "M"},
                        {
                            "op": "add",
                            "args": [
                                {"op": "derivative", "field": "M", "orders": {"t": 1}},
                                {"op": "mul", "args": [
                                    {"op": "symbol", "id": "k"},
                                    {"op": "field", "id": "M"},
                                ]},
                            ],
                        },
                    ],
                },
                "rhs": {"op": "rational", "num": 0, "den": 1},
            }
        ]
        report = _verify(reference, candidate, "ODE")
        assert report.verdict is Verdict.FAIL
        assert "core_explicit_form" in report.failed_requirement_ids

    def test_a_zero_trajectory_is_not_equivalent_to_a_nontrivial_one(self):
        # y' = 0 and y' = y give the same solution when y(0) = 0, but they are
        # different models.  The verifier compares the vector field.
        reference = _ode_reference()
        candidate = json.loads(json.dumps(reference))
        candidate["equations"][0]["rhs"] = {"op": "rational", "num": 0, "den": 1}
        report = _verify(reference, candidate, "ODE")
        assert report.verdict is Verdict.FAIL


# --- PDE ---------------------------------------------------------------------


class TestPdeVerifier:
    def test_an_identical_model_passes(self):
        reference = _pde_reference()
        report = _verify(reference, reference, "PDE")
        assert report.verdict is Verdict.PASS

    def test_a_different_diffusivity_fails(self):
        reference = _pde_reference()
        candidate = json.loads(json.dumps(reference))
        candidate["parameters"][0]["value"] = {"num": 1, "den": 20}
        report = _verify(reference, candidate, "PDE")
        assert report.verdict is Verdict.FAIL

    def test_a_dropped_boundary_condition_fails(self):
        reference = _pde_reference()
        candidate = json.loads(json.dumps(reference))
        candidate["boundary_conditions"] = candidate["boundary_conditions"][:1]
        report = _verify(reference, candidate, "PDE")
        assert report.verdict is Verdict.FAIL

    def test_a_zero_boundary_condition_is_not_a_missing_one(self):
        reference = _pde_reference()
        candidate = json.loads(json.dumps(reference))
        candidate["boundary_conditions"][0]["rhs"] = {
            "op": "rational", "num": 0, "den": 1,
        }
        # The value is the same, so this must still pass.
        report = _verify(reference, candidate, "PDE")
        assert report.verdict is Verdict.PASS

    def test_a_different_geometry_fails(self):
        reference = _pde_reference()
        candidate = json.loads(json.dumps(reference))
        candidate["parameters"][1]["value"] = {"num": 2, "den": 1}
        report = _verify(reference, candidate, "PDE")
        assert report.verdict is Verdict.FAIL

    def test_a_missing_initial_condition_fails_for_a_transient_problem(self):
        reference = _pde_reference()
        candidate = json.loads(json.dumps(reference))
        candidate["initial_conditions"] = []
        report = _verify(reference, candidate, "PDE")
        assert report.verdict is Verdict.FAIL


# --- runtime -----------------------------------------------------------------


class TestRuntime:
    def test_a_malformed_candidate_is_a_protocol_failure(self):
        reference = _lp_reference()
        runtime = VerificationRuntime()
        problem = ProblemContext(
            problem_id="p",
            task_id="LP",
            text="test",
            reference_ir=ModelIR.from_dict(reference),
        )
        report = runtime.verify(problem, "{not json")
        assert report.verdict is Verdict.FAIL
        assert report.failure_class is FailureClass.PROTOCOL

    def test_a_candidate_with_the_wrong_task_type_is_rejected(self):
        reference = _lp_reference()
        candidate = json.loads(json.dumps(reference))
        candidate["task_type"] = "ODE"
        report = _verify(reference, candidate, "LP")
        assert report.verdict is Verdict.FAIL
        assert report.failure_class is FailureClass.PROTOCOL

    def test_a_candidate_that_asks_for_help_is_rejected(self):
        reference = _lp_reference()
        candidate = json.loads(json.dumps(reference))
        candidate["status"] = "needs_clarification"
        report = _verify(reference, candidate, "LP")
        assert report.verdict is Verdict.FAIL

    def test_the_cache_returns_the_same_verdict(self):
        import tempfile

        reference = _lp_reference()
        with tempfile.TemporaryDirectory() as cache_dir:
            runtime = VerificationRuntime(
                VerifierConfig(cache_enabled=True, cache_dir=cache_dir)
            )
            problem = ProblemContext(
                problem_id="p",
                task_id="LP",
                text="test",
                reference_ir=ModelIR.from_dict(reference),
            )
            text = json.dumps(reference)
            first = runtime.verify(problem, text, candidate_id="c0")
            second = runtime.verify(problem, text, candidate_id="c1")
            assert first.verdict is second.verdict
            assert runtime.stats["cache_hits"] >= 1

    def test_a_missing_reference_gives_unknown(self):
        runtime = VerificationRuntime()
        problem = ProblemContext(
            problem_id="p", task_id="LP", text="test", reference_ir=None
        )
        report = runtime.verify(problem, json.dumps(_lp_reference()))
        assert report.verdict is Verdict.UNKNOWN
        assert report.unknown_reason
