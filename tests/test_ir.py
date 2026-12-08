"""Tests for the parser, the normalizer and the alignment (M06 / M07)."""

from __future__ import annotations

import json
from fractions import Fraction

import pytest

from nl2mp.ir.model import ModelIR
from nl2mp.ir.normalize import align_variables, canonicalize_lp
from nl2mp.ir.parser import parse_model_ir
from nl2mp.specs.registry import ProtocolError


def _lp_payload(**overrides):
    payload = {
        "schema_version": "mir-v1",
        "task_type": "LP",
        "status": "complete",
        "symbols": [
            {"id": "x1", "role": "decision"},
            {"id": "x2", "role": "decision"},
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
            }
        ],
        "domains": [
            {"variable": "x1", "lower": {"op": "rational", "num": 0, "den": 1},
             "upper": None, "lower_inclusive": True, "upper_inclusive": True},
            {"variable": "x2", "lower": {"op": "rational", "num": 0, "den": 1},
             "upper": None, "lower_inclusive": True, "upper_inclusive": True},
        ],
    }
    payload.update(overrides)
    return payload


class TestParser:
    def test_parses_a_valid_lp(self):
        parsed = parse_model_ir(json.dumps(_lp_payload()), expected_task_type="LP")
        assert parsed.status == "complete"
        assert parsed.objective is not None
        assert parsed.objective.sense == "maximize"
        assert len(parsed.constraints) == 1

    def test_rejects_an_unknown_task_type(self):
        with pytest.raises(ProtocolError):
            parse_model_ir(json.dumps(_lp_payload()), expected_task_type="ODE")

    def test_rejects_a_task_type_mismatch(self):
        payload = _lp_payload()
        payload["task_type"] = "ODE"
        with pytest.raises(ProtocolError):
            parse_model_ir(json.dumps(payload), expected_task_type="LP")

    def test_rejects_invalid_json(self):
        with pytest.raises(ProtocolError):
            parse_model_ir("{not json", expected_task_type="LP")

    def test_rejects_a_missing_objective_for_lp(self):
        payload = _lp_payload()
        del payload["objective"]
        with pytest.raises(ProtocolError):
            parse_model_ir(json.dumps(payload), expected_task_type="LP")

    def test_rejects_an_unknown_expression_op(self):
        payload = _lp_payload()
        payload["objective"]["expression"] = {"op": "sin", "arg": {"op": "rational",
                                                                  "num": 1, "den": 1}}
        with pytest.raises(ProtocolError):
            parse_model_ir(json.dumps(payload), expected_task_type="LP")

    def test_rejects_an_undeclared_symbol(self):
        payload = _lp_payload()
        payload["objective"]["expression"] = {"op": "symbol", "id": "ghost"}
        with pytest.raises(ProtocolError):
            parse_model_ir(json.dumps(payload), expected_task_type="LP")

    def test_rejects_a_derivative_in_an_lp(self):
        payload = _lp_payload()
        payload["objective"]["expression"] = {
            "op": "derivative",
            "field": "x1",
            "orders": {"t": 1},
        }
        with pytest.raises(ProtocolError):
            parse_model_ir(json.dumps(payload), expected_task_type="LP")

    def test_rejects_an_out_of_scope_top_level_field(self):
        payload = _lp_payload()
        payload["equations"] = []
        with pytest.raises(ProtocolError):
            parse_model_ir(json.dumps(payload), expected_task_type="LP")

    def test_rejects_a_non_rational_constant(self):
        payload = _lp_payload()
        payload["constraints"][0]["rhs"] = {"op": "rational", "num": 0, "den": 0}
        with pytest.raises(ProtocolError):
            parse_model_ir(json.dumps(payload), expected_task_type="LP")


class TestAlignment:
    def test_identical_models_align_exactly(self):
        ir = ModelIR.from_dict(_lp_payload())
        alignment = align_variables(ir, ir)
        assert alignment.confidence == "EXACT"
        assert alignment.mapping == {"x1": "x1", "x2": "x2"}

    def test_a_rename_is_accepted_when_registered(self):
        candidate = _lp_payload()
        candidate["symbols"] = [{"id": "a", "role": "decision"},
                                {"id": "b", "role": "decision"}]
        candidate["objective"] = {
            "sense": "maximize",
            "expression": {
                "op": "add",
                "args": [
                    {"op": "mul", "args": [{"op": "rational", "num": 3, "den": 1},
                                           {"op": "symbol", "id": "a"}]},
                    {"op": "mul", "args": [{"op": "rational", "num": 5, "den": 1},
                                           {"op": "symbol", "id": "b"}]},
                ],
            },
        }
        candidate["constraints"][0]["lhs"] = {
            "op": "add",
            "args": [
                {"op": "symbol", "id": "a"},
                {"op": "mul", "args": [{"op": "rational", "num": 2, "den": 1},
                                       {"op": "symbol", "id": "b"}]},
            ],
        }
        candidate["domains"][0]["variable"] = "a"
        candidate["domains"][1]["variable"] = "b"

        cand_ir = ModelIR.from_dict(candidate)
        ref_ir = ModelIR.from_dict(_lp_payload())
        alignment = align_variables(
            cand_ir, ref_ir, allowed_renames={"a": "x1", "b": "x2"}
        )
        assert alignment.confidence == "EXACT"
        assert alignment.mapping == {"a": "x1", "b": "x2"}

    def test_an_unaligned_model_is_ambiguous(self):
        candidate = _lp_payload()
        candidate["symbols"] = [{"id": "p", "role": "decision"},
                                {"id": "q", "role": "decision"}]
        candidate["objective"]["expression"] = {
            "op": "add",
            "args": [
                {"op": "mul", "args": [{"op": "rational", "num": 3, "den": 1},
                                       {"op": "symbol", "id": "p"}]},
                {"op": "mul", "args": [{"op": "rational", "num": 5, "den": 1},
                                       {"op": "symbol", "id": "q"}]},
            ],
        }
        cand_ir = ModelIR.from_dict(candidate)
        ref_ir = ModelIR.from_dict(_lp_payload())
        alignment = align_variables(cand_ir, ref_ir)
        assert alignment.confidence == "AMBIGUOUS"


class TestNormalizer:
    def test_bounds_become_explicit_rows(self):
        ir = ModelIR.from_dict(_lp_payload())
        alignment = align_variables(ir, ir)
        canonical = canonicalize_lp(ir, alignment)
        # One constraint plus two lower bounds.
        assert len(canonical.rows) == 3
        relations = sorted(rel for _, _, rel in canonical.rows)
        assert relations == [">=", ">=", ">="]

    def test_the_lower_bound_row_points_the_right_way(self):
        ir = ModelIR.from_dict(_lp_payload())
        canonical = canonicalize_lp(ir, align_variables(ir, ir))
        lower_bounds = [row for row in canonical.rows if row[2] == ">="]
        assert len(lower_bounds) == 3
        # The two explicit lower bounds are ``x >= 0`` and ``y >= 0``.
        unit_rows = [row for row in lower_bounds if sum(abs(c) for c in row[0].values()) == 1]
        assert len(unit_rows) == 2
        for coeffs, const, _rel in unit_rows:
            assert const == 0
            assert list(coeffs.values()) == [1]

    def test_the_row_sign_is_fixed_by_the_constant_term(self):
        # The canonical form makes the constant term positive, which fixes
        # the sign of the row.  A constraint written as ``x + 2y >= 10``
        # keeps that relation, while the same constraint written as
        # ``-x - 2y <= -10`` normalises to the very same row.
        ir = ModelIR.from_dict(_lp_payload())
        canonical = canonicalize_lp(ir, align_variables(ir, ir))
        constraint = canonical.rows[0]
        assert constraint[2] == ">="
        assert constraint[1] == 10
        assert constraint[0] == {(1, 0): Fraction(-1), (0, 1): Fraction(-2)}

    def test_the_objective_keeps_its_coefficients(self):
        ir = ModelIR.from_dict(_lp_payload())
        canonical = canonicalize_lp(ir, align_variables(ir, ir))
        assert canonical.objective == {(1, 0): 3, (0, 1): 5}
        assert canonical.sense == "maximize"
