"""Exporters from the ModelIR to the external formats (M12, section 12).

The framework asks for three families of export, one per task:

* **LP**: the CPLEX LP format, so that the model can be checked by an
  independent solver.
* **ODE**: the right-hand side as a plain function, so that the model can
  be integrated by an independent numerical library.
* **PDE**: the differential operator together with the domain and the
  boundary conditions.

Every export also comes with a LaTeX rendering, because the report has to
be readable by a human.

The exporters work on the *normalized* IR, so they see the same model that
the verifier saw.  An exporter never re-parses the natural-language text.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..ir.model import ModelIR
from ..ir.serialize import ir_to_dict


# --- the expression printer --------------------------------------------------


def _is_number(expr: Optional[Dict[str, Any]]) -> bool:
    return bool(expr) and expr.get("op") in ("rational", "quantity")


def _number_text(expr: Dict[str, Any]) -> str:
    """Render a rational or a quantity."""
    op = expr.get("op")
    if op == "rational":
        num = int(expr.get("num", 0))
        den = int(expr.get("den", 1))
        if den == 1:
            return str(num)
        return f"{num}/{den}"
    if op == "quantity":
        value = expr.get("value", {})
        num = int(value.get("num", 0))
        den = int(value.get("den", 1))
        unit = expr.get("unit", "")
        body = str(num) if den == 1 else f"{num}/{den}"
        return f"{body} [{unit}]" if unit else body
    if op == "named_constant":
        return str(expr.get("name", ""))
    return ""


def _symbol_text(expr: Dict[str, Any]) -> str:
    """Render a symbol, a field or a named constant."""
    op = expr.get("op")
    if op == "symbol":
        return str(expr.get("id", ""))
    if op == "field":
        return str(expr.get("id", ""))
    if op == "named_constant":
        return str(expr.get("name", ""))
    return ""


def expression_to_text(expr: Optional[Dict[str, Any]]) -> str:
    """Render an expression in a plain, readable infix notation."""
    if not expr:
        return "0"
    op = expr.get("op")
    if op in ("rational", "quantity", "named_constant"):
        return _number_text(expr) if op != "named_constant" else _symbol_text(expr)
    if op in ("symbol", "field"):
        return _symbol_text(expr)
    if op == "add":
        args = expr.get("args", [])
        parts = [expression_to_text(a) for a in args]
        parts = [p for p in parts if p]
        if not parts:
            return "0"
        # Drop the leading "+" of a positive term.
        if parts[0].startswith("+"):
            parts[0] = parts[0][1:].strip()
        return " + ".join(p for p in parts if p)
    if op == "mul":
        args = expr.get("args", [])
        parts = [expression_to_text(a) for a in args]
        parts = [p for p in parts if p]
        if not parts:
            return "0"
        # A leading number keeps its sign; the rest is parenthesized.
        if len(parts) > 1:
            parts = [parts[0]] + [f"({p})" for p in parts[1:]]
        return " * ".join(parts)
    if op == "pow":
        args = expr.get("args", [])
        if len(args) == 2:
            return f"({expression_to_text(args[0])}) ** {expression_to_text(args[1])}"
        return "0"
    if op == "function":
        name = expr.get("name", "")
        arg = expr.get("arg")
        if arg is None:
            args = expr.get("args", [])
            inner = ", ".join(expression_to_text(a) for a in args)
        else:
            inner = expression_to_text(arg)
        return f"{name}({inner})"
    if op == "derivative":
        target = expr.get("field") or expr.get("id") or ""
        orders = expr.get("orders") or {}
        if not orders:
            return f"d{target}/dt"
        parts = []
        for variable in sorted(orders):
            order = int(orders[variable])
            parts.append(f"d{target}/d{variable}" + ("" if order == 1 else f"^{order}"))
        return " ".join(parts)
    if op == "neg":
        return f"-({expression_to_text(expr.get('arg'))})"
    if op == "div":
        args = expr.get("args", [])
        if len(args) == 2:
            return f"({expression_to_text(args[0])}) / ({expression_to_text(args[1])})"
        return "0"
    return "0"


# --- the LaTeX printer -------------------------------------------------------


def expression_to_latex(expr: Optional[Dict[str, Any]]) -> str:
    """Render an expression in LaTeX."""
    if not expr:
        return "0"
    op = expr.get("op")
    if op == "rational":
        num = int(expr.get("num", 0))
        den = int(expr.get("den", 1))
        return str(num) if den == 1 else rf"\frac{{{num}}}{{{den}}}"
    if op == "quantity":
        value = expr.get("value", {})
        num = int(value.get("num", 0))
        den = int(value.get("den", 1))
        unit = expr.get("unit", "")
        body = str(num) if den == 1 else rf"\frac{{{num}}}{{{den}}}"
        return f"{body}\\,\\mathrm{{{unit}}}" if unit else body
    if op in ("symbol", "field"):
        return rf"\mathit{{{expr.get('id', '')}}}"
    if op == "named_constant":
        return rf"\mathrm{{{expr.get('name', '')}}}"
    if op == "add":
        args = expr.get("args", [])
        parts = [expression_to_latex(a) for a in args]
        parts = [p for p in parts if p and p != "0"]
        if not parts:
            return "0"
        if parts[0].startswith("+"):
            parts[0] = parts[0][1:].strip()
        return " + ".join(parts)
    if op == "mul":
        args = expr.get("args", [])
        parts = [expression_to_latex(a) for a in args]
        parts = [p for p in parts if p]
        if not parts:
            return "0"
        if len(parts) > 1:
            parts = [parts[0]] + [f"\\left({p}\\right)" for p in parts[1:]]
        return " ".join(parts)
    if op == "pow":
        args = expr.get("args", [])
        if len(args) == 2:
            return rf"\left({expression_to_latex(args[0])}\right)^{{{expression_to_latex(args[1])}}}"
        return "0"
    if op == "function":
        name = expr.get("name", "")
        arg = expr.get("arg")
        if arg is None:
            args = expr.get("args", [])
            inner = ", ".join(expression_to_latex(a) for a in args)
        else:
            inner = expression_to_latex(arg)
        return rf"\mathrm{{{name}}}\left({inner}\right)"
    if op == "derivative":
        target = expr.get("field") or expr.get("id") or ""
        orders = expr.get("orders") or {}
        if not orders:
            return rf"\frac{{d\mathit{{{target}}}}}{{dt}}"
        parts = []
        for variable in sorted(orders):
            order = int(orders[variable])
            parts.append(
                rf"\frac{{\partial^{{{order}}} \mathit{{{target}}}}}"
                rf"{{\partial \mathit{{{variable}}}^{{{order}}}}}"
            )
        return " ".join(parts)
    if op == "neg":
        return rf"-{expression_to_latex(expr.get('arg'))}"
    if op == "div":
        args = expr.get("args", [])
        if len(args) == 2:
            return (
                rf"\frac{{{expression_to_latex(args[0])}}}"
                rf"{{{expression_to_latex(args[1])}}}"
            )
        return "0"
    return "0"


# --- the LP exporter ---------------------------------------------------------


def _lp_sense(sense: str) -> str:
    return "MAXIMIZE" if str(sense).lower().startswith("max") else "MINIMIZE"


def _lp_relation(relation: str) -> str:
    mapping = {
        "<=": "<=",
        "<": "<=",
        ">=": ">=",
        ">": ">=",
        "=": "=",
        "==": "=",
    }
    return mapping.get(str(relation), "<=")


def _lp_variable_line(symbol: Dict[str, Any], domain: Optional[Dict[str, Any]]) -> str:
    """The ``name`` line of a CPLEX LP section."""
    name = symbol.get("id", "x")
    lower = ""
    upper = ""
    if domain:
        low = domain.get("lower")
        high = domain.get("upper")
        if low:
            lower = f" >= {_number_text(low) if isinstance(low, dict) else low}"
        if high:
            upper = f" <= {_number_text(high) if isinstance(high, dict) else high}"
    return f" {name}{lower}{upper}"


def export_lp(ir: ModelIR, *, name: str = "model") -> str:
    """Render an LP model in the CPLEX LP format.

    The format is::

        \\ problem name
        MAXIMIZE
         obj: 3 x + 4 y
        Subject To
         c1: 2 x + 3 y <= 12
        Bounds
         x >= 0
        END
    """
    data = ir_to_dict(ir)
    objective = data.get("objective") or {}
    expression = objective.get("expression") or {}
    sense = _lp_sense(objective.get("sense", "maximize"))

    domains = {d.get("variable"): d for d in data.get("domains", [])}
    decisions = [
        s
        for s in data.get("symbols", [])
        if s.get("role") in ("decision", "auxiliary")
    ]
    lines: List[str] = [f"\\ {name}"]

    # --- the objective ---------------------------------------------------
    lines.append(sense)
    terms = _objective_terms(expression)
    lines.append(" " + " + ".join(terms) if terms else " 0")
    # --- the constraints --------------------------------------------------
    constraints = data.get("constraints", [])
    if constraints:
        lines.append("Subject To")
        for index, constraint in enumerate(constraints, start=1):
            lhs = _lp_expression(constraint.get("lhs"))
            relation = _lp_relation(constraint.get("relation", "<="))
            rhs = _lp_expression(constraint.get("rhs"))
            label = constraint.get("id") or f"c{index}"
            lines.append(f" {label}: {lhs} {relation} {rhs}")

    # --- the bounds -------------------------------------------------------
    if decisions:
        lines.append("Bounds")
        for symbol in decisions:
            lines.append(_lp_variable_line(symbol, domains.get(symbol.get("id"))))

    lines.append("END")
    return "\n".join(lines) + "\n"


def _objective_terms(expression: Dict[str, Any]) -> List[str]:
    """The objective as a list of ``coefficient variable`` terms."""
    if not expression:
        return []
    op = expression.get("op")
    if op == "add":
        terms: List[str] = []
        for arg in expression.get("args", []):
            terms.extend(_objective_terms(arg))
        return terms
    if op == "mul":
        args = expression.get("args", [])
        coefficient = None
        variable = None
        for arg in args:
            if _is_number(arg) and coefficient is None:
                coefficient = arg
            elif arg.get("op") in ("symbol", "field"):
                variable = arg
        if variable is None:
            return [expression_to_text(expression)]
        value = _number_text(coefficient) if coefficient else "1"
        name = variable.get("id", "")
        if value.startswith("-"):
            return [f"- {value[1:].strip()} {name}"]
        return [f"{value} {name}"]
    if op in ("symbol", "field"):
        return [f"1 {expression.get('id', '')}"]
    if op == "neg":
        # A negated term: the sign goes on the coefficient.
        inner = _objective_terms(expr.get("arg"))
        negated: List[str] = []
        for term in inner:
            parts = term.split(" ", 1)
            if len(parts) == 2 and parts[0].lstrip("-").isdigit():
                negated.append(f"- {parts[0].lstrip('-')} {parts[1]}")
            else:
                negated.append(f"- ({term})")
        return negated
    return []


def _lp_expression(expr: Optional[Dict[str, Any]]) -> str:
    """Render an expression in the linear LP syntax.

    The CPLEX LP format writes a linear term as ``<coefficient> <variable>``
    without a multiplication sign, and a right-hand side as a plain number.
    A general expression is not linear, so it is rendered with the general
    printer instead -- which keeps the file readable, and the LP scope
    rejects a non-linear model anyway.
    """
    if not expr:
        return "0"
    op = expr.get("op")
    if op == "add":
        args = expr.get("args", [])
        parts: List[str] = []
        for arg in args:
            term = _lp_expression(arg)
            if not term or term == "0":
                continue
            if term.startswith("-"):
                parts.append(f"- {term[1:].strip()}")
            elif parts:
                parts.append(f"+ {term}")
            else:
                parts.append(term)
        return " ".join(parts) if parts else "0"
    if op == "mul":
        args = expr.get("args", [])
        coefficient = None
        variable = None
        others: List[Dict[str, Any]] = []
        for arg in args:
            if _is_number(arg) and coefficient is None and variable is None:
                coefficient = arg
            elif arg.get("op") in ("symbol", "field") and variable is None:
                variable = arg
            else:
                others.append(arg)
        if variable is not None and not others:
            value = _number_text(coefficient) if coefficient else "1"
            name = variable.get("id", "")
            if value.startswith("-"):
                return f"- {value[1:].strip()} {name}"
            return f"{value} {name}"
        # Not a linear term: fall back to the general printer.
        return expression_to_text(expr)
    if op in ("rational", "quantity"):
        return _number_text(expr)
    if op in ("symbol", "field"):
        return f"1 {expr.get('id', '')}"
    if op == "neg":
        return f"- ({_lp_expression(expr.get('arg'))})"
    return expression_to_text(expr)


# --- the ODE exporter --------------------------------------------------------


def export_ode_rhs(ir: ModelIR) -> Dict[str, str]:
    """Render the right-hand sides of an ODE model.

    Returns a mapping from the state variable to its right-hand side, in
    plain Python-like syntax.
    """
    data = ir_to_dict(ir)
    states = [s.get("id") for s in data.get("symbols", []) if s.get("role") == "state"]
    result: Dict[str, str] = {}
    for equation in data.get("equations", []):
        lhs = equation.get("lhs") or {}
        rhs = expression_to_text(equation.get("rhs"))
        # The derivative carries the state variable under the key "field".
        if lhs.get("op") == "derivative":
            target = lhs.get("field") or lhs.get("id") or ""
            if target:
                result[str(target)] = rhs
        elif lhs.get("op") in ("symbol", "field"):
            result[str(lhs.get("id") or lhs.get("field"))] = rhs
    # A model whose equations are written the other way round.
    for state in states:
        result.setdefault(str(state), "0")
    return result


def _python_identifier(name: str) -> str:
    """Turn a name into a valid Python identifier.

    The problem ids contain hyphens (``ODE-00081``), which are not legal in
    a Python identifier, so the exported function would not even be
    importable.
    """
    cleaned = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in name)
    if not cleaned or not (cleaned[0].isalpha() or cleaned[0] == "_"):
        cleaned = f"m_{cleaned}"
    return cleaned


def export_ode_python(ir: ModelIR, *, name: str = "rhs") -> str:
    """Render an ODE model as a Python function.

    The parameters of the model are **arguments** of the function, so that
    the exported file is self-contained and can be handed to an integrator
    without any further preparation.
    """
    data = ir_to_dict(ir)
    rhs_map = export_ode_rhs(ir)
    states = [s.get("id") for s in data.get("symbols", []) if s.get("role") == "state"]
    independents = [
        s.get("id") for s in data.get("symbols", []) if s.get("role") == "independent"
    ]
    parameters = [
        _python_identifier(str(p.get("id", "")))
        for p in data.get("parameters", [])
        if p.get("id")
    ]

    args = list(independents) + list(states) + parameters
    lines = [f"def {_python_identifier(name)}({', '.join(args)}):"]
    lines.append('    """The right-hand side of the model."""')
    lines.append("    # The parameters are arguments, so the function is self-contained.")
    for state in states:
        lines.append(
            f"    d{_python_identifier(str(state))} = "
            f"{rhs_map.get(str(state), '0')}"
        )
    lines.append(
        f"    return ({', '.join('d' + _python_identifier(str(s)) for s in states)})"
    )
    return "\n".join(lines) + "\n"


# --- the PDE exporter --------------------------------------------------------


def export_pde_operator(ir: ModelIR) -> Dict[str, Any]:
    """Render the differential operator of a PDE model.

    The result carries the equations, the domain, the geometry, the initial
    conditions and the boundary conditions, each in both plain and LaTeX
    form.
    """
    data = ir_to_dict(ir)
    equations = []
    for equation in data.get("equations", []):
        equations.append(
            {
                "lhs": expression_to_text(equation.get("lhs")),
                "rhs": expression_to_text(equation.get("rhs")),
                "latex": (
                    f"{expression_to_latex(equation.get('lhs'))} = "
                    f"{expression_to_latex(equation.get('rhs'))}"
                ),
            }
        )

    domains = {}
    for domain in data.get("domains", []):
        variable = domain.get("variable")
        lower = domain.get("lower")
        upper = domain.get("upper")
        domains[str(variable)] = {
            "lower": expression_to_text(lower) if lower else None,
            "upper": expression_to_text(upper) if upper else None,
        }

    boundary_conditions = []
    for condition in data.get("boundary_conditions", []):
        boundary_conditions.append(
            {
                "boundary_id": condition.get("boundary_id", ""),
                "operator": expression_to_text(condition.get("operator")),
                "rhs": expression_to_text(condition.get("rhs")),
                "latex": (
                    f"{expression_to_latex(condition.get('operator'))} = "
                    f"{expression_to_latex(condition.get('rhs'))}"
                ),
            }
        )

    initial_conditions = []
    for condition in data.get("initial_conditions", []):
        initial_conditions.append(
            {
                "at": condition.get("at", {}),
                "lhs": expression_to_text(condition.get("lhs")),
                "rhs": expression_to_text(condition.get("rhs")),
                "latex": (
                    f"{expression_to_latex(condition.get('lhs'))} = "
                    f"{expression_to_latex(condition.get('rhs'))}"
                ),
            }
        )

    return {
        "equations": equations,
        "domains": domains,
        "geometry": data.get("geometry"),
        "initial_conditions": initial_conditions,
        "boundary_conditions": boundary_conditions,
    }


def export_pde_latex(ir: ModelIR, *, name: str = "model") -> str:
    """Render a PDE model as a LaTeX document fragment."""
    data = ir_to_dict(ir)
    parts = export_pde_operator(ir)
    lines = [rf"\paragraph{{{name}}}"]
    for equation in parts["equations"]:
        lines.append(rf"\[ {equation['latex']} \]")
    if parts["initial_conditions"]:
        lines.append("Initial conditions:")
        for condition in parts["initial_conditions"]:
            lines.append(rf"\[ {condition['latex']} \]")
    if parts["boundary_conditions"]:
        lines.append("Boundary conditions:")
        for condition in parts["boundary_conditions"]:
            lines.append(rf"\[ {condition['latex']} \]")
    return "\n".join(lines) + "\n"


# --- the dispatcher ----------------------------------------------------------


def export_model(ir: ModelIR, *, output_dir: str, name: str) -> Dict[str, str]:
    """Export a model in the format of its task.

    Returns a mapping from the format name to the file that was written.
    """
    os.makedirs(output_dir, exist_ok=True)
    data = ir_to_dict(ir)
    task = data.get("task_type", "")
    written: Dict[str, str] = {}

    if task == "LP":
        path = os.path.join(output_dir, f"{name}.lp")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(export_lp(ir, name=name))
        written["lp"] = path
    elif task == "ODE":
        # The file name has to be importable as a Python module, so the
        # hyphen of the problem id becomes an underscore.
        stem = _python_identifier(name)
        path = os.path.join(output_dir, f"{stem}_rhs.py")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(export_ode_python(ir, name=f"rhs_{stem}"))
        written["ode_rhs"] = path
    elif task == "PDE":
        path = os.path.join(output_dir, f"{name}.tex")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(export_pde_latex(ir, name=name))
        written["pde"] = path
    else:
        path = os.path.join(output_dir, f"{name}.json")
        import json

        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
        written["json"] = path

    return written


__all__ = [
    "expression_to_text",
    "expression_to_latex",
    "export_lp",
    "export_ode_rhs",
    "export_ode_python",
    "export_pde_operator",
    "export_pde_latex",
    "export_model",
]
