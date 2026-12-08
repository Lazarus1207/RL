"""Tests for the artifact exporters (M12, section 12)."""

from __future__ import annotations

import os
import tempfile

import pytest

from nl2mp.artifacts.exporters import (
    export_lp,
    export_model,
    export_ode_python,
    export_ode_rhs,
    export_pde_latex,
    export_pde_operator,
    expression_to_latex,
    expression_to_text,
)
from nl2mp.data import read_records
from nl2mp.ir.model import ModelIR
from nl2mp.ir.serialize import ir_to_dict

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "dataset"
)


def _records():
    path = os.path.join(DATA_DIR, "dev.jsonl")
    if not os.path.exists(path):
        return []
    return read_records(path)


def _by_task(task_id):
    return [r for r in _records() if r.task_id == task_id]


class TestExpressionPrinter:
    def test_a_rational_is_rendered_as_a_fraction_or_an_integer(self):
        assert expression_to_text({"op": "rational", "num": 3, "den": 1}) == "3"
        assert expression_to_text({"op": "rational", "num": 3, "den": 2}) == "3/2"

    def test_a_symbol_is_rendered_by_its_id(self):
        assert expression_to_text({"op": "symbol", "id": "x1"}) == "x1"

    def test_an_add_joins_its_terms(self):
        expr = {
            "op": "add",
            "args": [
                {"op": "symbol", "id": "x"},
                {"op": "symbol", "id": "y"},
            ],
        }
        assert expression_to_text(expr) == "x + y"

    def test_a_derivative_names_the_variable_and_the_orders(self):
        expr = {"op": "derivative", "field": "u", "orders": {"x": 2}}
        text = expression_to_text(expr)
        assert "u" in text
        assert "x" in text

    def test_an_empty_expression_is_zero(self):
        assert expression_to_text(None) == "0"

    def test_a_negation_is_rendered(self):
        expr = {
            "op": "neg",
            "arg": {
                "op": "mul",
                "args": [
                    {"op": "symbol", "id": "k"},
                    {"op": "field", "id": "M"},
                ],
            },
        }
        text = expression_to_text(expr)
        assert text.startswith("-")
        assert "k" in text and "M" in text

    def test_a_negation_is_rendered_in_latex(self):
        latex = expression_to_latex(
            {"op": "neg", "arg": {"op": "symbol", "id": "k"}}
        )
        assert latex.startswith("-")

    def test_the_latex_printer_uses_frac_for_a_rational(self):
        latex = expression_to_latex({"op": "rational", "num": 3, "den": 2})
        assert r"\frac{3}{2}" in latex

    def test_the_latex_printer_uses_partial_for_a_derivative(self):
        latex = expression_to_latex(
            {"op": "derivative", "field": "u", "orders": {"x": 2}}
        )
        assert r"\partial" in latex


class TestLpExport:
    def test_the_export_has_the_cplex_sections(self):
        records = _by_task("LP")
        if not records:
            return
        ir = ModelIR.from_dict(records[0].reference)
        text = export_lp(ir, name="m")
        assert "MAXIMIZE" in text or "MINIMIZE" in text
        assert "Subject To" in text
        assert "Bounds" in text
        assert text.rstrip().endswith("END")

    def test_a_linear_term_has_no_multiplication_sign(self):
        records = _by_task("LP")
        if not records:
            return
        ir = ModelIR.from_dict(records[0].reference)
        text = export_lp(ir, name="m")
        for line in text.splitlines():
            if line.startswith(" c") or line.startswith(" c1"):
                assert " * " not in line, f"the LP line is not linear: {line!r}"

    def test_the_objective_is_not_empty(self):
        records = _by_task("LP")
        if not records:
            return
        ir = ModelIR.from_dict(records[0].reference)
        text = export_lp(ir, name="m")
        lines = text.splitlines()
        sense_index = next(
            i for i, line in enumerate(lines) if line in ("MAXIMIZE", "MINIMIZE")
        )
        assert lines[sense_index + 1].strip() != "0"


class TestOdeExport:
    def test_the_right_hand_side_is_not_zero(self):
        records = _by_task("ODE")
        if not records:
            return
        ir = ModelIR.from_dict(records[0].reference)
        rhs = export_ode_rhs(ir)
        assert rhs
        for state, expression in rhs.items():
            assert expression != "0", f"the RHS of {state} is zero"

    def test_the_python_function_takes_the_state(self):
        records = _by_task("ODE")
        if not records:
            return
        ir = ModelIR.from_dict(records[0].reference)
        code = export_ode_python(ir, name="rhs")
        assert code.startswith("def rhs(")
        assert "return" in code

    def test_the_python_function_compiles(self):
        records = _by_task("ODE")
        if not records:
            return
        ir = ModelIR.from_dict(records[0].reference)
        code = export_ode_python(ir, name="rhs")
        compile(code, "<export>", "exec")

    def test_the_exported_function_name_is_a_valid_identifier(self):
        records = _by_task("ODE")
        if not records:
            return
        ir = ModelIR.from_dict(records[0].reference)
        code = export_ode_python(ir, name="rhs_ODE-00081")
        # A hyphen in the name would make the file unimportable.
        compile(code, "<export>", "exec")
        assert "rhs_ODE_00081" in code

    def test_the_exported_right_hand_side_integrates_to_the_analytic_solution(self):
        """The export is checked against the closed-form solution.

        This is the strongest check available: the exported function is
        handed to an independent integrator, and the result is compared with
        the analytic solution of the model.
        """
        import importlib.util
        import tempfile

        scipy = pytest.importorskip("scipy.integrate")
        numpy = pytest.importorskip("numpy")

        records = _by_task("ODE")
        if not records:
            return

        # The decay template has the closed-form solution M(t) = M0 e^{-kt}.
        record = next((r for r in records if r.template_id == "ode_decay_v1"), None)
        if record is None:
            return

        ir = ModelIR.from_dict(record.reference)
        with tempfile.TemporaryDirectory() as directory:
            written = export_model(
                ir, output_dir=directory, name=record.problem_id
            )
            path = written["ode_rhs"]
            spec = importlib.util.spec_from_file_location("exported_rhs", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)  # this must not raise

            function = getattr(module, f"rhs_{record.problem_id.replace('-', '_')}")

            # The parameters of the model.
            parameters = {}
            for parameter in ir.parameters:
                value = parameter.value
                if hasattr(value, "numerator"):
                    parameters[parameter.id] = (
                        float(value.numerator) / float(value.denominator)
                    )
                else:
                    parameters[parameter.id] = float(value)
            k = parameters.get("k", 1.0)
            m0 = parameters.get("M0", 1.0)

            times = [0.0, 1.0, 2.0]
            # The exported function takes the parameters as arguments.
            parameter_values = [
                parameters[p.get("id", "")]
                for p in ir_to_dict(ir).get("parameters", [])
                if p.get("id")
            ]
            solution = scipy.solve_ivp(
                lambda t, y: function(t, *y, *parameter_values),
                (times[0], times[-1]),
                [m0],
                t_eval=times,
                # The default tolerance is too loose for a 1e-4 comparison.
                rtol=1e-10,
                atol=1e-12,
            )
            expected = [m0 * numpy.exp(-k * t) for t in times]
            for got, want in zip(solution.y[0], expected):
                assert abs(got - want) <= 1e-6 * max(1.0, abs(want)), (
                    f"the exported right-hand side does not integrate to the "
                    f"analytic solution: {got} vs {want}"
                )


class TestPdeExport:
    def test_the_operator_carries_the_equations(self):
        records = _by_task("PDE")
        if not records:
            return
        ir = ModelIR.from_dict(records[0].reference)
        operator = export_pde_operator(ir)
        assert operator["equations"]
        for equation in operator["equations"]:
            # A homogeneous PDE has a right-hand side of zero, which is a
            # perfectly valid equation: the source term is simply absent.
            # What must not happen is that the equation as a whole is
            # empty, because that means the model carries no equation at
            # all.  The check therefore looks at the left-hand side, and
            # only insists that the right-hand side is present as a
            # rendered expression.
            assert equation["lhs"] != "0", "the equation is empty"
            assert "rhs" in equation and equation["rhs"] is not None
            assert equation["latex"]

    def test_every_pde_equation_is_not_empty(self):
        """Every PDE of the whole split carries a non-empty equation.

        The check is made over the whole split and not over the first
        record only, because the templates differ in whether they carry
        a source term.  A test that only looks at one record passes by
        accident when the data happens to be arranged in a particular
        order.
        """
        records = _by_task("PDE")
        if not records:
            return
        for record in records:
            ir = ModelIR.from_dict(record.reference)
            operator = export_pde_operator(ir)
            assert operator["equations"], f"{record.problem_id} has no equation"
            for equation in operator["equations"]:
                assert equation["lhs"] != "0", (
                    f"{record.problem_id} carries an empty equation"
                )

    def test_the_homogeneous_pde_is_exported_correctly(self):
        """A PDE without a source term is exported as a zero right-hand side.

        The homogeneous families exist on purpose, so the exporter must
        render them and must not confuse them with a missing equation.
        """
        records = _by_task("PDE")
        if not records:
            return
        homogeneous = []
        for record in records:
            ir = ModelIR.from_dict(record.reference)
            operator = export_pde_operator(ir)
            for equation in operator["equations"]:
                if equation["rhs"] == "0":
                    homogeneous.append((record.problem_id, equation))
        if not homogeneous:
            return
        problem_id, equation = homogeneous[0]
        assert equation["lhs"] != "0", f"{problem_id} lost its operator"
        assert equation["latex"]

    def test_the_operator_carries_the_boundary_conditions(self):
        records = _by_task("PDE")
        if not records:
            return
        ir = ModelIR.from_dict(records[0].reference)
        operator = export_pde_operator(ir)
        assert operator["boundary_conditions"]

    def test_the_latex_export_is_not_empty(self):
        records = _by_task("PDE")
        if not records:
            return
        ir = ModelIR.from_dict(records[0].reference)
        latex = export_pde_latex(ir, name="m")
        assert r"\partial" in latex or r"\frac" in latex


class TestEveryOpIsHandled:
    """No op of the IR may be silently rendered as zero.

    An op that the printer does not know falls through to ``"0"``, which
    would turn a real right-hand side into a meaningless one.  This test
    walks the whole dataset and checks every expression.
    """

    def _all_expressions(self):
        from nl2mp.data import read_records

        expressions = []
        for split in ("train", "dev", "test"):
            path = os.path.join(DATA_DIR, f"{split}.jsonl")
            if not os.path.exists(path):
                continue
            for record in read_records(path):
                expressions.extend(_walk(record.reference))
        return expressions

    def test_no_expression_renders_to_zero(self):
        expressions = self._all_expressions()
        if not expressions:
            return
        offenders = []
        for expr in expressions:
            op = expr.get("op")
            if op in ("rational",):
                continue
            text = expression_to_text(expr)
            if text.strip() in ("0", "-0"):
                offenders.append((op, text))
        assert not offenders, f"these expressions render as zero: {offenders[:5]}"

    def test_every_expression_renders_to_latex(self):
        expressions = self._all_expressions()
        if not expressions:
            return
        for expr in expressions:
            latex = expression_to_latex(expr)
            assert latex, f"the latex of {expr.get('op')} is empty"


def _walk(node):
    """Yield every expression node of a nested structure."""
    if isinstance(node, dict):
        if "op" in node:
            yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


class TestExportModel:
    def test_the_export_writes_the_file_of_the_task(self):
        records = _records()
        if not records:
            return
        with tempfile.TemporaryDirectory() as directory:
            record = records[0]
            ir = ModelIR.from_dict(record.reference)
            written = export_model(ir, output_dir=directory, name=record.problem_id)
            assert written
            for path in written.values():
                assert os.path.exists(path)
                assert os.path.getsize(path) > 0

    def test_every_task_produces_a_file(self):
        records = _records()
        if not records:
            return
        with tempfile.TemporaryDirectory() as directory:
            for record in records:
                ir = ModelIR.from_dict(record.reference)
                written = export_model(
                    ir, output_dir=directory, name=record.problem_id
                )
                assert written


if __name__ == "__main__":
    pytest.main([__file__])
