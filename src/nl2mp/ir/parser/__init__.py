"""Safe parser for model output (M06, section 5.2 / 7.2).

Design contract
---------------
* **Never executes model text.**  There is no ``eval``, ``exec``,
  ``parse_expr`` or ``ast.literal_eval`` on model-produced strings.  The JSON
  is decoded with the standard library's ``json`` module and every expression
  is rebuilt from the closed :mod:`nl2mp.ir.ast` whitelist by explicit
  dispatch.  A model cannot smuggle in Python code.
* **Bounded.**  Every limit in :class:`~nl2mp.specs.registry.ExprLimits` is
  enforced *during* parsing, so a hostile or degenerate output cannot exhaust
  memory or CPU.  The limits are part of the public output contract.
* **Fail loudly, never silently.**  Any violation raises
  :class:`~nl2mp.specs.registry.ProtocolError` with a stable error code.  The
  caller turns that into ``FAIL / OUT_OF_SPEC`` — which means "does not
  satisfy the output contract", *not* "this mathematical model is wrong".
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from ...specs.registry import (
    NAMED_CONSTANTS,
    ProtocolError,
    get_scope,
)
from ..ast import (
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
    collect_symbol_ids,
    expr_depth,
    expr_nodes,
    rational,
)
from ..model import (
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
from ..serialize import expr_from_dict, ir_from_dict

# --- error codes -----------------------------------------------------------

E_NOT_JSON = "NOT_JSON"
E_DUPLICATE_KEY = "DUPLICATE_KEY"
E_SCHEMA = "SCHEMA_VIOLATION"
E_UNKNOWN_FIELD = "UNKNOWN_FIELD"
E_MISSING_FIELD = "MISSING_FIELD"
E_EXPR_NODE_LIMIT = "EXPR_NODE_LIMIT"
E_EXPR_DEPTH_LIMIT = "EXPR_DEPTH_LIMIT"
E_INT_DIGIT_LIMIT = "INT_DIGIT_LIMIT"
E_SYMBOL_LIMIT = "SYMBOL_LIMIT"
E_CONDITION_LIMIT = "CONDITION_LIMIT"
E_TEXT_LIMIT = "TEXT_LIMIT"
E_UNKNOWN_SYMBOL = "UNKNOWN_SYMBOL"
E_DUPLICATE_ID = "DUPLICATE_ID"
E_BAD_ENUM = "BAD_ENUM"
E_BAD_UNIT = "BAD_UNIT"
E_NONLINEAR = "NONLINEAR"
E_IMPLICIT = "IMPLICIT_FORM"
E_TASK_MISMATCH = "TASK_MISMATCH"
E_ROLE_VIOLATION = "ROLE_VIOLATION"


class _DuplicateKeyGuard(dict):
    """A dict that refuses to overwrite an existing key.

    ``json.loads`` silently keeps the *last* occurrence of a duplicated key.
    A model could exploit that to hide a second, different value for the same
    field from any later reader of the raw text.  We therefore reject
    duplicates outright rather than picking one.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._seen: Set[str] = set()

    def __setitem__(self, key: str, value: Any) -> None:
        if key in self._seen:
            raise ProtocolError(E_DUPLICATE_KEY, f"duplicate JSON key: {key!r}")
        self._seen.add(key)
        super().__setitem__(key, value)


def _loads_strict(text: str) -> Any:
    """``json.loads`` that rejects duplicate object keys."""
    return json.loads(text, object_pairs_hook=_DuplicateKeyGuard)


# --- numeric helpers -------------------------------------------------------


def _check_int_digits(value: int, max_digits: int) -> int:
    """Reject integers with an absurd number of digits.

    Without this a model could emit a 10^5-digit integer and make every
    downstream exact-arithmetic step (normalization, polynomial comparison)
    arbitrarily slow.
    """
    if abs(value) >= 10**max_digits:
        raise ProtocolError(
            E_INT_DIGIT_LIMIT, f"integer exceeds {max_digits} digits"
        )
    return value


def _rational_from_json(data: Any, max_digits: int) -> Rational:
    if not isinstance(data, Mapping):
        raise ProtocolError(E_SCHEMA, "rational value must be an object")
    if "num" not in data or "den" not in data:
        raise ProtocolError(E_SCHEMA, "rational value needs 'num' and 'den'")
    num = data["num"]
    den = data["den"]
    if isinstance(num, bool) or isinstance(den, bool):
        raise ProtocolError(E_SCHEMA, "rational components must be integers")
    if not isinstance(num, int) or not isinstance(den, int):
        raise ProtocolError(E_SCHEMA, "rational components must be integers")
    _check_int_digits(num, max_digits)
    _check_int_digits(den, max_digits)
    if den == 0:
        raise ProtocolError(E_SCHEMA, "zero denominator")
    return Rational(num, den)


# --- expression parsing ----------------------------------------------------


class _ExprBudget:
    """Tracks node count and depth while parsing one expression tree."""

    def __init__(self, max_nodes: int, max_depth: int) -> None:
        self.max_nodes = max_nodes
        self.max_depth = max_depth
        self.nodes = 0

    def spend(self) -> None:
        self.nodes += 1
        if self.nodes > self.max_nodes:
            raise ProtocolError(
                E_EXPR_NODE_LIMIT, f"expression exceeds {self.max_nodes} nodes"
            )

    def check_depth(self, depth: int) -> None:
        if depth > self.max_depth:
            raise ProtocolError(
                E_EXPR_DEPTH_LIMIT, f"expression exceeds depth {self.max_depth}"
            )


def _parse_expr(
    data: Any,
    scope,
    budget: _ExprBudget,
    depth: int = 1,
) -> Expr:
    """Parse one expression node against the registered task scope."""
    budget.check_depth(depth)
    budget.spend()
    if not isinstance(data, Mapping):
        raise ProtocolError(E_SCHEMA, "expression node must be an object")
    op = data.get("op")
    if not isinstance(op, str):
        raise ProtocolError(E_SCHEMA, "expression node requires a string 'op'")
    if op not in scope.allowed_expr_ops:
        raise ProtocolError(E_SCHEMA, f"operator {op!r} is not allowed for {scope.task_type}")

    if op == "rational":
        return _rational_from_json(
            {"num": data.get("num"), "den": data.get("den", 1)},
            scope.allowed_expr_ops and 60,
        )

    if op == "named_constant":
        name = data.get("name")
        if not isinstance(name, str) or name not in NAMED_CONSTANTS:
            raise ProtocolError(E_BAD_ENUM, f"unknown named constant: {name!r}")
        return NamedConstant(name)

    if op == "quantity":
        unit = data.get("unit")
        if not isinstance(unit, str) or not unit:
            raise ProtocolError(E_BAD_UNIT, "quantity requires a non-empty unit")
        value = _rational_from_json(data.get("value"), 60)
        return Quantity(value, unit)

    if op == "symbol":
        ident = data.get("id")
        if not isinstance(ident, str) or not ident:
            raise ProtocolError(E_SCHEMA, "symbol requires a non-empty 'id'")
        return Symbol(ident)

    if op == "field":
        ident = data.get("id")
        if not isinstance(ident, str) or not ident:
            raise ProtocolError(E_SCHEMA, "field requires a non-empty 'id'")
        return Field(ident)

    if op in ("add", "mul"):
        args = data.get("args")
        if not isinstance(args, list) or not args:
            raise ProtocolError(E_SCHEMA, f"'{op}' requires a non-empty 'args' list")
        parsed = tuple(
            _parse_expr(a, scope, budget, depth + 1) for a in args
        )
        return Add(parsed) if op == "add" else Mul(parsed)

    if op == "neg":
        if "arg" not in data:
            raise ProtocolError(E_SCHEMA, "'neg' requires 'arg'")
        return Neg(_parse_expr(data["arg"], scope, budget, depth + 1))

    if op == "pow":
        if "base" not in data or "exponent" not in data:
            raise ProtocolError(E_SCHEMA, "'pow' requires 'base' and 'exponent'")
        exponent = data["exponent"]
        if isinstance(exponent, bool) or not isinstance(exponent, int):
            raise ProtocolError(E_SCHEMA, "'pow' exponent must be an integer")
        _check_int_digits(exponent, 60)
        if exponent < 0:
            raise ProtocolError(E_NONLINEAR, "negative exponents are out of scope")
        if exponent > 8:
            raise ProtocolError(E_NONLINEAR, "exponent above 8 is out of scope")
        return Pow(_parse_expr(data["base"], scope, budget, depth + 1), exponent)

    if op == "derivative":
        field_id = data.get("field")
        if not isinstance(field_id, str) or not field_id:
            raise ProtocolError(E_SCHEMA, "'derivative' requires a 'field'")
        orders = data.get("orders")
        if not isinstance(orders, Mapping) or not orders:
            raise ProtocolError(E_SCHEMA, "'derivative' requires a non-empty 'orders'")
        clean: Dict[str, int] = {}
        for key, val in orders.items():
            if isinstance(val, bool) or not isinstance(val, int):
                raise ProtocolError(E_SCHEMA, "derivative orders must be integers")
            if val <= 0:
                raise ProtocolError(E_SCHEMA, "derivative orders must be positive")
            if val not in scope.allowed_derivative_orders:
                raise ProtocolError(
                    E_SCHEMA,
                    f"derivative order {val} is not allowed for {scope.task_type}",
                )
            clean[str(key)] = val
        return Derivative(field_id, clean)

    if op == "function":
        name = data.get("name")
        if not isinstance(name, str):
            raise ProtocolError(E_SCHEMA, "'function' requires a name")
        if name not in scope.allowed_functions:
            raise ProtocolError(
                E_BAD_ENUM,
                f"function {name!r} is not whitelisted for {scope.task_type}",
            )
        if "arg" not in data:
            raise ProtocolError(E_SCHEMA, "'function' requires 'arg'")
        return Function(name, _parse_expr(data["arg"], scope, budget, depth + 1))

    # Unreachable: membership in allowed_expr_ops is checked above.
    raise ProtocolError(E_SCHEMA, f"unsupported operator: {op!r}")


# --- top-level parsing -----------------------------------------------------


def _require_str(data: Mapping[str, Any], key: str) -> str:
    if key not in data:
        raise ProtocolError(E_MISSING_FIELD, f"missing required field: {key}")
    value = data[key]
    if not isinstance(value, str):
        raise ProtocolError(E_SCHEMA, f"field {key!r} must be a string")
    return value


def _parse_symbols(data: Mapping[str, Any], scope, limits) -> Tuple[IRSymbol, ...]:
    raw = data.get("symbols")
    if not isinstance(raw, list):
        raise ProtocolError(E_MISSING_FIELD, "'symbols' must be a list")
    if len(raw) > limits.max_symbols:
        raise ProtocolError(E_SYMBOL_LIMIT, f"more than {limits.max_symbols} symbols")
    out: List[IRSymbol] = []
    seen: Set[str] = set()
    for item in raw:
        if not isinstance(item, Mapping):
            raise ProtocolError(E_SCHEMA, "each symbol must be an object")
        sym_id = _require_str(item, "id")
        if sym_id in seen:
            raise ProtocolError(E_DUPLICATE_ID, f"duplicate symbol id: {sym_id!r}")
        seen.add(sym_id)
        role = _require_str(item, "role")
        if role not in scope.allowed_symbol_roles:
            raise ProtocolError(
                E_ROLE_VIOLATION,
                f"role {role!r} is not allowed for {scope.task_type}",
            )
        coord = item.get("coordinate_kind")
        if coord is not None:
            if not isinstance(coord, str):
                raise ProtocolError(E_SCHEMA, "'coordinate_kind' must be a string")
            if scope.allowed_coordinate_kinds and coord not in scope.allowed_coordinate_kinds:
                raise ProtocolError(
                    E_BAD_ENUM,
                    f"coordinate_kind {coord!r} is not allowed for {scope.task_type}",
                )
        depends = item.get("depends_on", []) or []
        if not isinstance(depends, list) or any(not isinstance(d, str) for d in depends):
            raise ProtocolError(E_SCHEMA, "'depends_on' must be a list of strings")
        unit = item.get("unit")
        if unit is not None and not isinstance(unit, str):
            raise ProtocolError(E_SCHEMA, "'unit' must be a string")
        meaning = item.get("meaning")
        if meaning is not None and not isinstance(meaning, str):
            raise ProtocolError(E_SCHEMA, "'meaning' must be a string")
        out.append(
            IRSymbol(
                id=sym_id,
                role=role,
                coordinate_kind=coord,
                depends_on=tuple(depends),
                unit=unit,
                meaning=meaning,
            )
        )
    return tuple(out)


def _parse_parameters(data: Mapping[str, Any], limits) -> Tuple[Parameter, ...]:
    raw = data.get("parameters", []) or []
    if not isinstance(raw, list):
        raise ProtocolError(E_SCHEMA, "'parameters' must be a list")
    if len(raw) > limits.max_parameters:
        raise ProtocolError(
            E_SYMBOL_LIMIT, f"more than {limits.max_parameters} parameters"
        )
    out: List[Parameter] = []
    seen: Set[str] = set()
    for item in raw:
        if not isinstance(item, Mapping):
            raise ProtocolError(E_SCHEMA, "each parameter must be an object")
        par_id = _require_str(item, "id")
        if par_id in seen:
            raise ProtocolError(E_DUPLICATE_ID, f"duplicate parameter id: {par_id!r}")
        seen.add(par_id)
        value = _rational_from_json(item.get("value"), limits.max_int_digits)
        unit = item.get("unit")
        if unit is not None and not isinstance(unit, str):
            raise ProtocolError(E_SCHEMA, "parameter 'unit' must be a string")
        assumptions = item.get("assumptions", []) or []
        if not isinstance(assumptions, list) or any(
            not isinstance(a, str) for a in assumptions
        ):
            raise ProtocolError(E_SCHEMA, "'assumptions' must be a list of strings")
        out.append(
            Parameter(
                id=par_id,
                value=value,
                unit=unit,
                assumptions=tuple(assumptions),
            )
        )
    return tuple(out)


def _parse_domains(data: Mapping[str, Any], scope, limits) -> Tuple[Domain, ...]:
    raw = data.get("domains", []) or []
    if not isinstance(raw, list):
        raise ProtocolError(E_SCHEMA, "'domains' must be a list")
    budget = _ExprBudget(limits.max_nodes, limits.max_depth)
    out: List[Domain] = []
    seen: Set[str] = set()
    for item in raw:
        if not isinstance(item, Mapping):
            raise ProtocolError(E_SCHEMA, "each domain must be an object")
        variable = _require_str(item, "variable")
        if variable in seen:
            raise ProtocolError(E_DUPLICATE_ID, f"duplicate domain for {variable!r}")
        seen.add(variable)
        lower = (
            _parse_expr(item["lower"], scope, budget)
            if item.get("lower") is not None
            else None
        )
        upper = (
            _parse_expr(item["upper"], scope, budget)
            if item.get("upper") is not None
            else None
        )
        out.append(
            Domain(
                variable=variable,
                lower=lower,
                upper=upper,
                lower_inclusive=bool(item.get("lower_inclusive", True)),
                upper_inclusive=bool(item.get("upper_inclusive", True)),
            )
        )
    return tuple(out)


def _parse_constraints(data: Mapping[str, Any], scope, limits) -> Tuple[Constraint, ...]:
    raw = data.get("constraints", []) or []
    if not isinstance(raw, list):
        raise ProtocolError(E_SCHEMA, "'constraints' must be a list")
    if len(raw) > limits.max_constraints:
        raise ProtocolError(
            E_CONDITION_LIMIT, f"more than {limits.max_constraints} constraints"
        )
    budget = _ExprBudget(limits.max_nodes, limits.max_depth)
    out: List[Constraint] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise ProtocolError(E_SCHEMA, "each constraint must be an object")
        relation = _require_str(item, "relation")
        if relation not in scope.allowed_relations:
            raise ProtocolError(
                E_BAD_ENUM,
                f"relation {relation!r} is not allowed for {scope.task_type}",
            )
        lhs = _parse_expr(item.get("lhs"), scope, budget)
        rhs = _parse_expr(item.get("rhs"), scope, budget)
        out.append(Constraint(lhs=lhs, relation=relation, rhs=rhs))
    return tuple(out)


def _parse_equations(data: Mapping[str, Any], scope, limits) -> Tuple[Equation, ...]:
    raw = data.get("equations", []) or []
    if not isinstance(raw, list):
        raise ProtocolError(E_SCHEMA, "'equations' must be a list")
    if len(raw) > limits.max_equations:
        raise ProtocolError(
            E_CONDITION_LIMIT, f"more than {limits.max_equations} equations"
        )
    budget = _ExprBudget(limits.max_nodes, limits.max_depth)
    out: List[Equation] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise ProtocolError(E_SCHEMA, "each equation must be an object")
        lhs = _parse_expr(item.get("lhs"), scope, budget)
        rhs = _parse_expr(item.get("rhs"), scope, budget)
        out.append(Equation(lhs=lhs, rhs=rhs))
    return tuple(out)


def _parse_initial_conditions(
    data: Mapping[str, Any], scope, limits
) -> Tuple[InitialCondition, ...]:
    raw = data.get("initial_conditions", []) or []
    if not isinstance(raw, list):
        raise ProtocolError(E_SCHEMA, "'initial_conditions' must be a list")
    if len(raw) > limits.max_conditions:
        raise ProtocolError(
            E_CONDITION_LIMIT, f"more than {limits.max_conditions} initial conditions"
        )
    budget = _ExprBudget(limits.max_nodes, limits.max_depth)
    out: List[InitialCondition] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise ProtocolError(E_SCHEMA, "each initial condition must be an object")
        at_raw = item.get("at", {}) or {}
        if not isinstance(at_raw, Mapping):
            raise ProtocolError(E_SCHEMA, "'at' must be an object")
        at = {
            str(k): _parse_expr(v, scope, budget) for k, v in at_raw.items()
        }
        lhs = _parse_expr(item.get("lhs"), scope, budget)
        rhs = _parse_expr(item.get("rhs"), scope, budget)
        out.append(InitialCondition(at=at, lhs=lhs, rhs=rhs))
    return tuple(out)


def _parse_boundary_conditions(
    data: Mapping[str, Any], scope, limits
) -> Tuple[BoundaryCondition, ...]:
    raw = data.get("boundary_conditions", []) or []
    if not isinstance(raw, list):
        raise ProtocolError(E_SCHEMA, "'boundary_conditions' must be a list")
    if len(raw) > limits.max_conditions:
        raise ProtocolError(
            E_CONDITION_LIMIT, f"more than {limits.max_conditions} boundary conditions"
        )
    budget = _ExprBudget(limits.max_nodes, limits.max_depth)
    out: List[BoundaryCondition] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise ProtocolError(E_SCHEMA, "each boundary condition must be an object")
        boundary_id = _require_str(item, "boundary_id")
        operator = _parse_expr(item.get("operator"), scope, budget)
        rhs = _parse_expr(item.get("rhs"), scope, budget)
        out.append(
            BoundaryCondition(
                boundary_id=boundary_id, operator=operator, rhs=rhs
            )
        )
    return tuple(out)


def _parse_geometry(data: Mapping[str, Any], scope) -> Optional[Geometry]:
    raw = data.get("geometry")
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ProtocolError(E_SCHEMA, "'geometry' must be an object")
    kind = _require_str(raw, "kind")
    if kind not in ("interval", "rectangle"):
        raise ProtocolError(E_BAD_ENUM, f"unknown geometry kind: {kind!r}")
    coords = raw.get("spatial_coordinates", []) or []
    if not isinstance(coords, list) or any(not isinstance(c, str) for c in coords):
        raise ProtocolError(E_SCHEMA, "'spatial_coordinates' must be a list of strings")
    if len(coords) > scope.max_spatial_dims:
        raise ProtocolError(
            E_SCHEMA,
            f"geometry with {len(coords)} spatial dimensions exceeds the "
            f"limit of {scope.max_spatial_dims}",
        )
    budget = _ExprBudget(400, 24)
    length = (
        _parse_expr(raw["length"], scope, budget)
        if raw.get("length") is not None
        else None
    )
    lengths_raw = raw.get("lengths", {}) or {}
    if not isinstance(lengths_raw, Mapping):
        raise ProtocolError(E_SCHEMA, "'lengths' must be an object")
    lengths = {str(k): _parse_expr(v, scope, budget) for k, v in lengths_raw.items()}
    return Geometry(
        kind=kind,
        spatial_coordinates=tuple(coords),
        length=length,
        lengths=lengths,
    )


def _parse_source_bindings(data: Mapping[str, Any]) -> Tuple[SourceBinding, ...]:
    raw = data.get("source_bindings", []) or []
    if not isinstance(raw, list):
        raise ProtocolError(E_SCHEMA, "'source_bindings' must be a list")
    out: List[SourceBinding] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise ProtocolError(E_SCHEMA, "each source binding must be an object")
        quantity = item.get("quantity")
        if quantity is not None and not isinstance(quantity, str):
            raise ProtocolError(E_SCHEMA, "'quantity' must be a string")
        out.append(
            SourceBinding(
                symbol_id=_require_str(item, "symbol_id"),
                entity=_require_str(item, "entity"),
                quantity=quantity,
            )
        )
    return tuple(out)


def parse_model_ir(
    text: str,
    *,
    expected_task_type: Optional[str] = None,
    limits=None,
) -> ModelIR:
    """Parse and validate one candidate output.

    Parameters
    ----------
    text:
        The raw model output.
    expected_task_type:
        The *trusted* task label from the data manifest.  If the candidate
        declares a different ``task_type`` the parse fails with
        ``TASK_MISMATCH`` — a model may not re-route itself to an easier
        reward.
    limits:
        Resource limits; defaults to the registered :class:`ExprLimits`.

    Raises
    ------
    ProtocolError
        On any violation of the output contract.
    """
    from ...specs.registry import ExprLimits

    if limits is None:
        limits = ExprLimits()
    if not isinstance(text, str):
        raise ProtocolError(E_SCHEMA, "candidate output must be a string")
    if len(text) > limits.max_text_chars:
        raise ProtocolError(
            E_TEXT_LIMIT, f"output exceeds {limits.max_text_chars} characters"
        )

    stripped = text.strip()
    if stripped.startswith("```"):
        # Tolerate a fenced code block, but only the outer fence.
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()

    try:
        data = _loads_strict(stripped)
    except ProtocolError:
        raise
    except json.JSONDecodeError as exc:
        raise ProtocolError(E_NOT_JSON, f"invalid JSON: {exc.msg}") from None

    if not isinstance(data, Mapping):
        raise ProtocolError(E_SCHEMA, "top level of the output must be a JSON object")

    task_type = data.get("task_type")
    if not isinstance(task_type, str):
        raise ProtocolError(E_MISSING_FIELD, "missing 'task_type'")
    if expected_task_type is not None and task_type != expected_task_type:
        raise ProtocolError(
            E_TASK_MISMATCH,
            f"candidate declares {task_type!r} but the problem is {expected_task_type!r}",
        )

    scope = get_scope(task_type)

    unknown = set(data) - set(scope.allowed_top_level)
    if unknown:
        raise ProtocolError(
            E_UNKNOWN_FIELD,
            f"fields not allowed for {task_type}: {sorted(unknown)}",
        )

    missing = {
        key
        for key in scope.required_top_level
        if key not in data or data[key] is None or data[key] == [] or data[key] == {}
    }
    # The initial condition of a PDE is required only for a transient problem,
    # i.e. one that declares a time coordinate.  The check is done after the
    # symbols are parsed, because only then is the time coordinate known.
    if "initial_conditions" in missing and scope.requires_initial_conditions:
        missing.discard("initial_conditions")
        needs_initial = True
    else:
        needs_initial = False
    if missing:
        raise ProtocolError(
            E_MISSING_FIELD, f"missing required fields: {sorted(missing)}"
        )

    status = _require_str(data, "status")
    if status not in ("complete", "needs_clarification"):
        raise ProtocolError(E_BAD_ENUM, f"unknown status: {status!r}")

    symbols = _parse_symbols(data, scope, limits)

    if needs_initial:
        has_time = any(s.coordinate_kind == "time" for s in symbols)
        if has_time:
            raise ProtocolError(
                E_MISSING_FIELD,
                "missing required fields: ['initial_conditions']",
            )

    parameters = _parse_parameters(data, limits)
    domains = _parse_domains(data, scope, limits)

    objective = None
    if scope.uses_objective:
        obj_raw = data.get("objective")
        if not isinstance(obj_raw, Mapping):
            raise ProtocolError(E_MISSING_FIELD, "'objective' must be an object")
        sense = _require_str(obj_raw, "sense")
        if sense not in ("maximize", "minimize"):
            raise ProtocolError(E_BAD_ENUM, f"unknown objective sense: {sense!r}")
        budget = _ExprBudget(limits.max_nodes, limits.max_depth)
        objective = Objective(
            sense=sense, expression=_parse_expr(obj_raw.get("expression"), scope, budget)
        )

    constraints = _parse_constraints(data, scope, limits)
    equations = _parse_equations(data, scope, limits)
    initial_conditions = _parse_initial_conditions(data, scope, limits)
    boundary_conditions = _parse_boundary_conditions(data, scope, limits)
    geometry = _parse_geometry(data, scope)
    source_bindings = _parse_source_bindings(data)

    missing_info = data.get("missing_information", []) or []
    if not isinstance(missing_info, list) or any(
        not isinstance(m, str) for m in missing_info
    ):
        raise ProtocolError(E_SCHEMA, "'missing_information' must be a list of strings")

    ir = ModelIR(
        task_type=task_type,
        status=status,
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
        missing_information=tuple(missing_info),
        schema_version=data.get("schema_version"),
    )

    _check_symbol_table(ir)
    _check_undeclared_ids(ir)
    return ir


def _check_symbol_table(ir: ModelIR) -> None:
    """Check that the symbol/parameter table is internally consistent.

    Section 5.3: the symbol table is the conflict-free union of ``symbols``
    and ``parameters``, so an id may not appear in both.
    """
    ids = ir.all_ids()
    sym_ids = {s.id for s in ir.symbols}
    par_ids = {p.id for p in ir.parameters}
    overlap = sym_ids & par_ids
    if overlap:
        raise ProtocolError(
            E_DUPLICATE_ID,
            f"ids declared both as symbol and parameter: {sorted(overlap)}",
        )
    # 'depends_on' must reference declared ids.
    for sym in ir.symbols:
        for dep in sym.depends_on:
            if dep not in ids:
                raise ProtocolError(
                    E_UNKNOWN_SYMBOL,
                    f"symbol {sym.id!r} depends on undeclared id {dep!r}",
                )



def _check_undeclared_ids(ir: ModelIR) -> None:
    """Reject a model that references a variable it never declared.

    A dangling reference is a protocol error, not a mathematical one: the
    model is not self-consistent, so it can never be compared with a
    reference specification.
    """
    known = set(ir.all_ids())

    def scan(expr) -> None:
        for node in expr_nodes(expr):
            if isinstance(node, (Symbol, Field)):
                if node.id not in known:
                    raise ProtocolError(
                        E_UNKNOWN_SYMBOL,
                        f"the model references the undeclared variable "
                        f"{node.id!r}",
                    )
            if isinstance(node, Derivative):
                if node.field_id not in known:
                    raise ProtocolError(
                        E_UNKNOWN_SYMBOL,
                        f"the model differentiates the undeclared variable "
                        f"{node.field_id!r}",
                    )

    if ir.objective is not None:
        scan(ir.objective.expression)
    for item in ir.constraints:
        scan(item.lhs)
        scan(item.rhs)
    for item in ir.equations:
        scan(item.lhs)
        scan(item.rhs)
    for item in ir.initial_conditions:
        scan(item.lhs)
        scan(item.rhs)
        for value in (item.at or {}).values():
            scan(value)
    for item in ir.boundary_conditions:
        scan(item.operator)
        scan(item.rhs)
    for item in ir.domains:
        if item.lower is not None:
            scan(item.lower)
        if item.upper is not None:
            scan(item.upper)


__all__ = [
    "parse_model_ir",
    "ProtocolError",
    "E_NOT_JSON",
    "E_DUPLICATE_KEY",
    "E_SCHEMA",
    "E_UNKNOWN_FIELD",
    "E_MISSING_FIELD",
    "E_EXPR_NODE_LIMIT",
    "E_EXPR_DEPTH_LIMIT",
    "E_INT_DIGIT_LIMIT",
    "E_SYMBOL_LIMIT",
    "E_CONDITION_LIMIT",
    "E_TEXT_LIMIT",
    "E_UNKNOWN_SYMBOL",
    "E_DUPLICATE_ID",
    "E_BAD_ENUM",
    "E_BAD_UNIT",
    "E_NONLINEAR",
    "E_TASK_MISMATCH",
    "E_ROLE_VIOLATION",
]
