"""JSON (de)serialization for :class:`~nl2mp.ir.model.ModelIR`.

This module is the only place that knows how the in-memory dataclasses map onto
the JSON wire format described in section 5.1 of the framework.  The wire
format is what the model emits and what the parser consumes.

Two invariants matter here:

1. **Round-trip stability.** ``ir_from_dict(ir_to_dict(ir)) == ir`` for every
   well-formed IR.  This is what lets a reference specification be cached as
   JSON and later re-used for verification.
2. **Deterministic ordering.** Dictionaries are emitted in a fixed key order so
   that two semantically identical IRs produce byte-identical JSON.  That makes
   hashing stable, which the cache keys in section 10.2 depend on.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

from .ast import (
    Add,
    Derivative,
    Expr,
    Field,
    Function,
    Mul,
    NamedConstant,
    Neg,
    Pow,
    Quantity,
    Rational,
    Symbol,
)
from .model import (
    BoundaryCondition,
    Constraint,
    Domain,
    Equation,
    Geometry,
    InitialCondition,
    ModelIR,
    Objective,
    Parameter,
    SourceBinding,
    Symbol as IRSymbol,
)

# --- expression ------------------------------------------------------------

OP_RATIONAL = "rational"
OP_NAMED_CONSTANT = "named_constant"
OP_QUANTITY = "quantity"
OP_SYMBOL = "symbol"
OP_FIELD = "field"
OP_ADD = "add"
OP_MUL = "mul"
OP_NEG = "neg"
OP_POW = "pow"
OP_DERIVATIVE = "derivative"
OP_FUNCTION = "function"


def _rational_to_json(value: Rational) -> Dict[str, Any]:
    return {"num": value.numerator, "den": value.denominator}


def expr_to_dict(expr: Expr) -> Dict[str, Any]:
    """Serialize one expression node."""
    if isinstance(expr, Rational):
        return {"op": OP_RATIONAL, "num": expr.numerator, "den": expr.denominator}
    if isinstance(expr, NamedConstant):
        return {"op": OP_NAMED_CONSTANT, "name": expr.name}
    if isinstance(expr, Quantity):
        return {
            "op": OP_QUANTITY,
            "value": _rational_to_json(expr.value),
            "unit": expr.unit,
        }
    if isinstance(expr, Symbol):
        return {"op": OP_SYMBOL, "id": expr.id}
    if isinstance(expr, Field):
        return {"op": OP_FIELD, "id": expr.id}
    if isinstance(expr, Add):
        return {"op": OP_ADD, "args": [expr_to_dict(a) for a in expr.args]}
    if isinstance(expr, Mul):
        return {"op": OP_MUL, "args": [expr_to_dict(a) for a in expr.args]}
    if isinstance(expr, Neg):
        return {"op": OP_NEG, "arg": expr_to_dict(expr.arg)}
    if isinstance(expr, Pow):
        return {"op": OP_POW, "base": expr_to_dict(expr.base), "exponent": expr.exponent}
    if isinstance(expr, Derivative):
        return {
            "op": OP_DERIVATIVE,
            "field": expr.field_id,
            "orders": {k: int(v) for k, v in sorted(expr.orders.items())},
        }
    if isinstance(expr, Function):
        return {"op": OP_FUNCTION, "name": expr.name, "arg": expr_to_dict(expr.arg)}
    raise TypeError(f"unknown expression node: {type(expr).__name__}")


# --- ModelIR ---------------------------------------------------------------


def _symbol_to_json(sym: IRSymbol) -> Dict[str, Any]:
    out: Dict[str, Any] = {"id": sym.id, "role": sym.role}
    if sym.coordinate_kind is not None:
        out["coordinate_kind"] = sym.coordinate_kind
    if sym.depends_on:
        out["depends_on"] = list(sym.depends_on)
    if sym.unit is not None:
        out["unit"] = sym.unit
    if sym.meaning is not None:
        out["meaning"] = sym.meaning
    return out


def _parameter_to_json(par: Parameter) -> Dict[str, Any]:
    out: Dict[str, Any] = {"id": par.id, "value": _rational_to_json(par.value)}
    if par.unit is not None:
        out["unit"] = par.unit
    if par.assumptions:
        out["assumptions"] = list(par.assumptions)
    return out


def _domain_to_json(dom: Domain) -> Dict[str, Any]:
    out: Dict[str, Any] = {"variable": dom.variable}
    if dom.lower is not None:
        out["lower"] = expr_to_dict(dom.lower)
    if dom.upper is not None:
        out["upper"] = expr_to_dict(dom.upper)
    out["lower_inclusive"] = bool(dom.lower_inclusive)
    out["upper_inclusive"] = bool(dom.upper_inclusive)
    return out


def _objective_to_json(obj: Objective) -> Dict[str, Any]:
    return {"sense": obj.sense, "expression": expr_to_dict(obj.expression)}


def _constraint_to_json(con: Constraint) -> Dict[str, Any]:
    return {
        "lhs": expr_to_dict(con.lhs),
        "relation": con.relation,
        "rhs": expr_to_dict(con.rhs),
    }


def _equation_to_json(eq: Equation) -> Dict[str, Any]:
    return {"lhs": expr_to_dict(eq.lhs), "rhs": expr_to_dict(eq.rhs)}


def _initial_condition_to_json(ic: InitialCondition) -> Dict[str, Any]:
    return {
        "at": {k: expr_to_dict(v) for k, v in sorted(ic.at.items())},
        "lhs": expr_to_dict(ic.lhs),
        "rhs": expr_to_dict(ic.rhs),
    }


def _boundary_condition_to_json(bc: BoundaryCondition) -> Dict[str, Any]:
    return {
        "boundary_id": bc.boundary_id,
        "operator": expr_to_dict(bc.operator),
        "rhs": expr_to_dict(bc.rhs),
    }


def _geometry_to_json(geo: Geometry) -> Dict[str, Any]:
    out: Dict[str, Any] = {"kind": geo.kind}
    if geo.spatial_coordinates:
        out["spatial_coordinates"] = list(geo.spatial_coordinates)
    if geo.length is not None:
        out["length"] = expr_to_dict(geo.length)
    if geo.lengths:
        out["lengths"] = {k: expr_to_dict(v) for k, v in sorted(geo.lengths.items())}
    return out


def _source_binding_to_json(sb: SourceBinding) -> Dict[str, Any]:
    out: Dict[str, Any] = {"symbol_id": sb.symbol_id, "entity": sb.entity}
    if sb.quantity is not None:
        out["quantity"] = sb.quantity
    return out


#: Fixed top-level key order for the canonical JSON form.
_TOP_LEVEL_ORDER = (
    "schema_version",
    "task_type",
    "status",
    "symbols",
    "parameters",
    "domains",
    "geometry",
    "objective",
    "constraints",
    "equations",
    "initial_conditions",
    "boundary_conditions",
    "source_bindings",
    "missing_information",
)


def ir_to_dict(ir: ModelIR) -> Dict[str, Any]:
    """Serialize a ModelIR into the canonical JSON-compatible dict."""
    raw: Dict[str, Any] = {
        "schema_version": ir.schema_version,
        "task_type": ir.task_type,
        "status": ir.status,
        "symbols": [_symbol_to_json(s) for s in ir.symbols],
        "parameters": [_parameter_to_json(p) for p in ir.parameters],
        "domains": [_domain_to_json(d) for d in ir.domains],
        "objective": _objective_to_json(ir.objective) if ir.objective else None,
        "constraints": [_constraint_to_json(c) for c in ir.constraints],
        "equations": [_equation_to_json(e) for e in ir.equations],
        "initial_conditions": [_initial_condition_to_json(c) for c in ir.initial_conditions],
        "boundary_conditions": [_boundary_condition_to_json(c) for c in ir.boundary_conditions],
        "source_bindings": [_source_binding_to_json(s) for s in ir.source_bindings],
        "missing_information": list(ir.missing_information),
    }
    if ir.geometry is not None:
        raw["geometry"] = _geometry_to_json(ir.geometry)
    else:
        raw.pop("geometry", None)

    out: Dict[str, Any] = {}
    for key in _TOP_LEVEL_ORDER:
        if key in raw:
            value = raw[key]
            if value is None and key not in ("schema_version",):
                continue
            out[key] = value
    return out


def ir_to_json(ir: ModelIR, indent: Optional[int] = 2) -> str:
    """Serialize a ModelIR to a JSON string with deterministic key order."""
    import json

    return json.dumps(ir_to_dict(ir), ensure_ascii=False, indent=indent, sort_keys=False)


# --- deserialization --------------------------------------------------------


def expr_from_dict(data: Mapping[str, Any]) -> Expr:
    """Rebuild an expression node from its JSON form.

    This is the trusted counterpart of the parser: it assumes ``data`` has
    already been validated by :mod:`nl2mp.ir.parser`, so it only checks
    structural consistency.
    """
    op = data.get("op")
    if op == OP_RATIONAL:
        return Rational(int(data["num"]), int(data["den"]))
    if op == OP_NAMED_CONSTANT:
        return NamedConstant(str(data["name"]))
    if op == OP_QUANTITY:
        val = data["value"]
        return Quantity(Rational(int(val["num"]), int(val["den"])), str(data["unit"]))
    if op == OP_SYMBOL:
        return Symbol(str(data["id"]))
    if op == OP_FIELD:
        return Field(str(data["id"]))
    if op == OP_ADD:
        return Add(tuple(expr_from_dict(a) for a in data["args"]))
    if op == OP_MUL:
        return Mul(tuple(expr_from_dict(a) for a in data["args"]))
    if op == OP_NEG:
        return Neg(expr_from_dict(data["arg"]))
    if op == OP_POW:
        return Pow(expr_from_dict(data["base"]), int(data["exponent"]))
    if op == OP_DERIVATIVE:
        orders = {str(k): int(v) for k, v in data["orders"].items()}
        return Derivative(str(data["field"]), orders)
    if op == OP_FUNCTION:
        return Function(str(data["name"]), expr_from_dict(data["arg"]))
    raise ValueError(f"unknown expression op: {op!r}")


def ir_from_dict(data: Mapping[str, Any]) -> ModelIR:
    """Rebuild a ModelIR from its JSON form."""
    symbols = tuple(
        IRSymbol(
            id=str(s["id"]),
            role=str(s["role"]),
            coordinate_kind=s.get("coordinate_kind"),
            depends_on=tuple(s.get("depends_on", ()) or ()),
            unit=s.get("unit"),
            meaning=s.get("meaning"),
        )
        for s in data.get("symbols", []) or []
    )
    parameters = tuple(
        Parameter(
            id=str(p["id"]),
            value=Rational(int(p["value"]["num"]), int(p["value"]["den"])),
            unit=p.get("unit"),
            assumptions=tuple(p.get("assumptions", ()) or ()),
        )
        for p in data.get("parameters", []) or []
    )
    domains = tuple(
        Domain(
            variable=str(d["variable"]),
            lower=expr_from_dict(d["lower"]) if d.get("lower") is not None else None,
            upper=expr_from_dict(d["upper"]) if d.get("upper") is not None else None,
            lower_inclusive=bool(d.get("lower_inclusive", True)),
            upper_inclusive=bool(d.get("upper_inclusive", True)),
        )
        for d in data.get("domains", []) or []
    )
    objective = None
    if data.get("objective") is not None:
        obj = data["objective"]
        objective = Objective(
            sense=str(obj["sense"]), expression=expr_from_dict(obj["expression"])
        )
    constraints = tuple(
        Constraint(
            lhs=expr_from_dict(c["lhs"]),
            relation=str(c["relation"]),
            rhs=expr_from_dict(c["rhs"]),
        )
        for c in data.get("constraints", []) or []
    )
    equations = tuple(
        Equation(lhs=expr_from_dict(e["lhs"]), rhs=expr_from_dict(e["rhs"]))
        for e in data.get("equations", []) or []
    )
    initial_conditions = tuple(
        InitialCondition(
            at={str(k): expr_from_dict(v) for k, v in (c.get("at") or {}).items()},
            lhs=expr_from_dict(c["lhs"]),
            rhs=expr_from_dict(c["rhs"]),
        )
        for c in data.get("initial_conditions", []) or []
    )
    boundary_conditions = tuple(
        BoundaryCondition(
            boundary_id=str(c["boundary_id"]),
            operator=expr_from_dict(c["operator"]),
            rhs=expr_from_dict(c["rhs"]),
        )
        for c in data.get("boundary_conditions", []) or []
    )
    geometry = None
    if data.get("geometry") is not None:
        geo = data["geometry"]
        length = expr_from_dict(geo["length"]) if geo.get("length") is not None else None
        lengths = {
            str(k): expr_from_dict(v) for k, v in (geo.get("lengths") or {}).items()
        }
        geometry = Geometry(
            kind=str(geo["kind"]),
            spatial_coordinates=tuple(geo.get("spatial_coordinates", ()) or ()),
            length=length,
            lengths=lengths,
        )
    source_bindings = tuple(
        SourceBinding(
            symbol_id=str(s["symbol_id"]),
            entity=str(s["entity"]),
            quantity=s.get("quantity"),
        )
        for s in data.get("source_bindings", []) or []
    )
    return ModelIR(
        task_type=str(data["task_type"]),
        status=str(data["status"]),
        symbols=symbols,
        parameters=parameters,
        domains=domains,
        objective=objective,
        constraints=constraints,
        equations=equations,
        initial_conditions=initial_conditions,
        boundary_conditions=boundary_conditions,
        geometry=geometry,
        source_bindings=source_bindings,
        missing_information=tuple(data.get("missing_information", ()) or ()),
        schema_version=data.get("schema_version"),
    )


__all__ = [
    "expr_to_dict",
    "expr_from_dict",
    "ir_to_dict",
    "ir_to_json",
    "ir_from_dict",
]
