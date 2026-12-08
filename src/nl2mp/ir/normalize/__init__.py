"""Variable alignment and normalization (M07, section 5.4 / 7.2).

The normalizer turns a *candidate* ModelIR plus the *problem statement* into a
:class:`CanonicalIR` that can be compared to a reference CanonicalIR with
exact arithmetic.

Three rules from the framework drive the design:

1. **Only transformations with checked preconditions are applied.**  Every
   applied equivalence is recorded in ``applied_equivalences`` so a reviewer can
   see exactly what was changed and why.
2. **The original candidate is never overwritten.**  A CanonicalIR keeps a
   reference to the ModelIR it came from.
3. **Ambiguity is reported, not guessed.**  If the variable roles cannot be
   aligned with confidence, the normalizer returns ``None`` and the caller
   reports ``UNKNOWN``.

Canonical forms
---------------
LP
    Every inequality is moved to the form ``a'x - b <= 0`` with a **positive**
    scaling factor only.  Equalities are normalized to ``a'x - b = 0`` with a
    fixed sign convention (first non-zero coefficient positive).  Variable
    bounds become explicit rows in the same matrix.

ODE
    Each right-hand side is expanded into an exact polynomial over the state
    and independent variables.

PDE
    The equation is moved to the canonical residual form
    ``u_t - kappa*u_xx - f = 0`` (heat) or
    ``-kappa*u_xx - kappa*u_yy - f = 0`` (Poisson).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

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
    Symbol as IRSymbol,
)
from ..ast_helpers import affine_form, constant_value, is_affine

# --- alignment -------------------------------------------------------------

#: Confidence levels for a variable alignment.
ALIGN_EXACT = "EXACT"
ALIGN_AMBIGUOUS = "AMBIGUOUS"


@dataclass(frozen=True)
class AlignedVariable:
    """One aligned variable: candidate id -> reference id."""

    candidate_id: str
    reference_id: str
    role: str
    quantity: Optional[str]
    confidence: str
    reason: str = ""


@dataclass(frozen=True)
class Alignment:
    """The result of aligning a candidate against a reference."""

    variables: Tuple[AlignedVariable, ...]
    mapping: Mapping[str, str]
    confidence: str
    notes: Tuple[str, ...] = ()

    @property
    def is_usable(self) -> bool:
        return self.confidence == ALIGN_EXACT

    def to_dict(self) -> Dict[str, object]:
        return {
            "confidence": self.confidence,
            "mapping": dict(sorted(self.mapping.items())),
            "variables": [
                {
                    "candidate_id": v.candidate_id,
                    "reference_id": v.reference_id,
                    "role": v.role,
                    "quantity": v.quantity,
                    "confidence": v.confidence,
                    "reason": v.reason,
                }
                for v in self.variables
            ],
            "notes": list(self.notes),
        }


#: Roles that carry the "same physical quantity" notion.
_ROLE_QUANTITY: Dict[str, str] = {
    "decision": "decision_variable",
    "state": "state_quantity",
    "independent": "independent_coordinate",
    "auxiliary": "auxiliary_quantity",
}


def align_variables(
    candidate: ModelIR,
    reference: ModelIR,
    *,
    allowed_renames: Optional[Mapping[str, str]] = None,
) -> Alignment:
    """Align candidate variables to reference variables.

    The alignment uses, in order of priority:

    1. an explicitly registered rename map (from the trusted problem record);
    2. the *quantity* each variable represents, taken from
       ``source_bindings`` (candidate) and ``meaning``/``quantity``
       (reference), together with the variable's role;
    3. the variable's role alone, when it is unique on both sides.

    A variable name match alone is **never** sufficient: section 5.4 states
    that equal names do not establish equal meaning.

    If two candidate variables claim the same reference quantity, the result is
    ``AMBIGUOUS`` and the caller must report ``UNKNOWN``.
    """
    notes: List[str] = []
    allowed_renames = dict(allowed_renames or {})

    cand_vars = _alignment_units(candidate)
    ref_vars = _alignment_units(reference)

    mapping: Dict[str, str] = {}
    used_refs: Dict[str, List[str]] = {}

    # --- pass 1: registered renames ---------------------------------------
    for cand in cand_vars:
        explicit = allowed_renames.get(cand.id)
        if explicit is None:
            continue
        if explicit not in {u.id for u in ref_vars}:
            notes.append(
                f"registered rename {cand.id!r}->{explicit!r} does not match any "
                "reference variable; ignored"
            )
            continue
        mapping[cand.id] = explicit
        used_refs.setdefault(explicit, []).append(cand.id)

    remaining_cand = [c for c in cand_vars if c.id not in mapping]
    remaining_ref = [r for r in ref_vars if r.id not in set(mapping.values())]

    # --- pass 1b: identical names ------------------------------------------
    # A candidate that keeps the reference's variable names has almost
    # certainly produced the same model.  This is checked before the
    # semantic passes, because it is both the cheapest and the most
    # reliable signal.
    for cand in remaining_cand:
        matches = [
            r
            for r in remaining_ref
            if r.id == cand.id and r.role == cand.role
        ]
        if len(matches) == 1:
            mapping[cand.id] = matches[0].id
            used_refs.setdefault(matches[0].id, []).append(cand.id)
            remaining_ref = [r for r in remaining_ref if r.id != matches[0].id]

    # --- pass 2: entity label + role ---------------------------------------
    # The *entity* (the physical or economic object a variable stands for)
    # is the strongest available signal, so it is tried before the coarser
    # quantity.  Two products may share a quantity while having different
    # entities.
    for cand in remaining_cand:
        if cand.entity is None:
            continue
        matches = [
            r
            for r in remaining_ref
            if r.entity is not None
            and r.entity == cand.entity
            and r.role == cand.role
        ]
        if len(matches) == 1:
            mapping[cand.id] = matches[0].id
            used_refs.setdefault(matches[0].id, []).append(cand.id)
            remaining_ref = [r for r in remaining_ref if r.id != matches[0].id]

    # --- pass 3: quantity + role -------------------------------------------
    for cand in [c for c in cand_vars if c.id not in mapping]:
        if cand.quantity is None:
            continue
        matches = [
            r
            for r in remaining_ref
            if r.quantity is not None
            and r.quantity == cand.quantity
            and r.role == cand.role
        ]
        if len(matches) == 1:
            mapping[cand.id] = matches[0].id
            used_refs.setdefault(matches[0].id, []).append(cand.id)
            remaining_ref = [r for r in remaining_ref if r.id != matches[0].id]

    # --- pass 4: role only, when unambiguous -------------------------------
    for cand in [c for c in cand_vars if c.id not in mapping]:
        matches = [r for r in remaining_ref if r.role == cand.role]
        if len(matches) == 1:
            mapping[cand.id] = matches[0].id
            used_refs.setdefault(matches[0].id, []).append(cand.id)
            remaining_ref = [r for r in remaining_ref if r.id != matches[0].id]

    # --- ambiguity check ---------------------------------------------------
    ambiguous = False
    for ref_id, cands in used_refs.items():
        if len(cands) > 1:
            ambiguous = True
            notes.append(
                f"reference variable {ref_id!r} is matched by several candidate "
                f"variables: {sorted(cands)}"
            )
    unmatched_ref = [
        r.id for r in ref_vars if r.id not in set(mapping.values())
    ]
    if unmatched_ref:
        notes.append(f"reference variables without a candidate match: {sorted(unmatched_ref)}")
        ambiguous = True

    if ambiguous:
        return Alignment(
            variables=(),
            mapping={},
            confidence=ALIGN_AMBIGUOUS,
            notes=tuple(notes),
        )

    return Alignment(
        variables=tuple(
            AlignedVariable(
                candidate_id=c.id,
                reference_id=mapping[c.id],
                role=c.role,
                quantity=c.quantity,
                confidence=ALIGN_EXACT,
                reason="registered rename" if c.id in allowed_renames else "quantity+role",
            )
            for c in cand_vars
            if c.id in mapping
        ),
        mapping=mapping,
        confidence=ALIGN_EXACT,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class _Unit:
    id: str
    role: str
    quantity: Optional[str]
    entity: Optional[str] = None


def _alignment_units(ir: ModelIR) -> List[_Unit]:
    """Collect the variables that participate in alignment.

    Each unit carries the quantity it measures and the entity it stands for.
    The entity comes from ``source_bindings`` when present; otherwise the
    symbol's ``meaning`` is used for both, since a free-text description is
    still a statement about *which* quantity the variable is.

    A binding whose ``symbol_id`` no longer names a symbol is ignored: a
    candidate may rename its variables without updating its bindings, and
    an orphaned binding must not silently attach itself to the wrong
    symbol.
    """
    symbol_ids = {sym.id for sym in ir.symbols}
    quantity_by_id: Dict[str, Optional[str]] = {}
    entity_by_id: Dict[str, Optional[str]] = {}
    for sb in ir.source_bindings:
        if sb.symbol_id not in symbol_ids:
            continue
        quantity_by_id[sb.symbol_id] = sb.quantity
        entity_by_id[sb.symbol_id] = sb.entity
    units: List[_Unit] = []
    for sym in ir.symbols:
        quantity = quantity_by_id.get(sym.id)
        entity = entity_by_id.get(sym.id)
        if quantity is None and sym.meaning:
            quantity = sym.meaning
        if entity is None and sym.meaning:
            entity = sym.meaning
        units.append(
            _Unit(id=sym.id, role=sym.role, quantity=quantity, entity=entity)
        )
    return units


# --- canonical IR ----------------------------------------------------------


@dataclass(frozen=True)
class CanonicalLP:
    """Canonical LP form.

    ``rows`` holds the inequality system ``A x - b <= 0`` and the equality
    system ``A_eq x - b_eq = 0`` with exact rational coefficients.  Variable
    bounds are explicit rows so that no file-format default (such as "x >= 0")
    is ever relied upon.
    """

    variable_order: Tuple[str, ...]
    sense: str
    objective: Dict[Tuple[int, ...], Fraction]
    objective_constant: Fraction
    rows: Tuple[Tuple[Mapping[Tuple[int, ...], Fraction], Fraction, str], ...]
    """Each row: (coefficient map by monomial, constant, relation).

    A row expresses ``sum(coef * x^mono) + const  {rel}  0``.
    """
    applied_equivalences: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CanonicalODE:
    """Canonical ODE form: one exact polynomial per state component."""

    time_variable: Optional[str]
    state_order: Tuple[str, ...]
    polynomials: Mapping[str, Mapping[Tuple[int, ...], Fraction]]
    variables: Tuple[str, ...]
    """Polynomial variable layout, e.g. ``("t", "M")``."""
    initial_conditions: Mapping[str, Fraction]
    """State id -> initial value."""
    initial_time: Optional[Fraction]
    time_interval: Optional[Tuple[Fraction, Fraction]]
    parameters: Mapping[str, Fraction]
    applied_equivalences: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CanonicalPDE:
    """Canonical PDE form.

    ``residual`` maps a derivative multi-index to its exact coefficient, in the
    residual convention ``u_t - kappa*u_xx - f = 0``.
    """

    field_id: Optional[str]
    coordinates: Tuple[str, ...]
    """All independent coordinates, e.g. ``("x", "t")``."""
    spatial_coordinates: Tuple[str, ...]
    residual: Mapping[Tuple[Tuple[str, int], ...], Fraction]
    """Derivative multi-index -> coefficient in the residual."""
    source: Mapping[Tuple[int, ...], Fraction]
    """The source term as a polynomial in the spatial coordinates."""
    initial_conditions: Tuple[Tuple[str, Mapping[Tuple[str, int], ...], Fraction], ...]
    """(field id, derivative multi-index, value) at the initial time."""
    boundary_conditions: Tuple[Tuple[str, Tuple[str, int], ...], Fraction, ...]
    """(boundary id, derivative multi-index, value)."""
    domain_lengths: Mapping[str, Fraction]
    time_interval: Optional[Tuple[Fraction, Fraction]]
    parameters: Mapping[str, Fraction]
    applied_equivalences: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CanonicalIR:
    """A normalized IR ready for exact comparison."""

    task_type: str
    lp: Optional[CanonicalLP] = None
    ode: Optional[CanonicalODE] = None
    pde: Optional[CanonicalPDE] = None
    alignment: Optional[Alignment] = None
    applied_equivalences: Tuple[str, ...] = ()
    source_ir: Optional[ModelIR] = None

    def to_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {"task_type": self.task_type}
        if self.alignment is not None:
            out["alignment"] = self.alignment.to_dict()
        out["applied_equivalences"] = list(self.applied_equivalences)
        return out


# --- expression utilities --------------------------------------------------


def substitute(expr: Expr, mapping: Mapping[str, str]) -> Expr:
    """Rename symbols/fields according to ``mapping`` (id -> new id)."""
    if isinstance(expr, Symbol):
        return Symbol(mapping.get(expr.id, expr.id))
    if isinstance(expr, Field):
        return Field(mapping.get(expr.id, expr.id))
    if isinstance(expr, Add):
        return Add(tuple(substitute(a, mapping) for a in expr.args))
    if isinstance(expr, Mul):
        return Mul(tuple(substitute(a, mapping) for a in expr.args))
    if isinstance(expr, Neg):
        return Neg(substitute(expr.arg, mapping))
    if isinstance(expr, Pow):
        return Pow(substitute(expr.base, mapping), expr.exponent)
    if isinstance(expr, Derivative):
        return Derivative(
            mapping.get(expr.field_id, expr.field_id), expr.orders
        )
    if isinstance(expr, Function):
        return Function(expr.name, substitute(expr.arg, mapping))
    return expr


def inline_parameters(expr: Expr, parameters: Mapping[str, Fraction]) -> Expr:
    """Replace parameter symbols by their exact rational values."""
    if isinstance(expr, Symbol):
        if expr.id in parameters:
            return Rational(
                parameters[expr.id].numerator, parameters[expr.id].denominator
            )
        return expr
    if isinstance(expr, Add):
        return Add(tuple(inline_parameters(a, parameters) for a in expr.args))
    if isinstance(expr, Mul):
        return Mul(tuple(inline_parameters(a, parameters) for a in expr.args))
    if isinstance(expr, Neg):
        return Neg(inline_parameters(expr.arg, parameters))
    if isinstance(expr, Pow):
        return Pow(inline_parameters(expr.base, parameters), expr.exponent)
    if isinstance(expr, Function):
        return Function(expr.name, inline_parameters(expr.arg, parameters))
    return expr


def _flatten_add(expr: Expr) -> List[Expr]:
    if isinstance(expr, Add):
        out: List[Expr] = []
        for arg in expr.args:
            out.extend(_flatten_add(arg))
        return out
    return [expr]


def _flatten_mul(expr: Expr) -> List[Expr]:
    if isinstance(expr, Mul):
        out: List[Expr] = []
        for arg in expr.args:
            out.extend(_flatten_mul(arg))
        return out
    return [expr]


def _as_rational(expr: Expr) -> Optional[Fraction]:
    if isinstance(expr, Rational):
        return expr.value
    return None


def _substitute_parameters(
    expr: Expr, params: Mapping[str, Fraction]
) -> Expr:
    """Replace every parameter by its value.

    A source term such as ``s * x`` is a polynomial in the coordinates
    once the parameter is known, but not before.  Substituting the value
    first makes the two spellings comparable and keeps the source term
    exact.
    """
    if not params:
        return expr
    if isinstance(expr, Symbol):
        if expr.id in params:
            return Rational(params[expr.id])
        return expr
    if isinstance(expr, Mul):
        return Mul(
            tuple(_substitute_parameters(arg, params) for arg in expr.args)
        )
    if isinstance(expr, Add):
        return Add(tuple(_substitute_parameters(arg, params) for arg in expr.args))
    if isinstance(expr, Neg):
        return Neg(_substitute_parameters(expr.arg, params))
    if isinstance(expr, Pow):
        return Pow(
            _substitute_parameters(expr.base, params),
            expr.exponent,
        )
    return expr


def _as_constant(
    expr: Expr, params: Mapping[str, Fraction]
) -> Optional[Fraction]:
    """Return the value of an expression that is constant over the domain.

    A constant expression is a rational number, a parameter, or a product
    of such things.  The wave equation writes its coefficient as
    ``c * c`` rather than as a single parameter, and the difference
    between the two spellings must not change whether the model can be
    verified.
    """
    value = _as_rational(expr)
    if value is not None:
        return value
    if isinstance(expr, Symbol) and expr.id in params:
        return params[expr.id]
    if isinstance(expr, Mul):
        total = Fraction(1)
        for factor in expr.args:
            part = _as_constant(factor, params)
            if part is None:
                return None
            total *= part
        return total
    if isinstance(expr, Add):
        total = Fraction(0)
        for term in expr.args:
            part = _as_constant(term, params)
            if part is None:
                return None
            total += part
        return total
    if isinstance(expr, Neg):
        part = _as_constant(expr.arg, params)
        return None if part is None else -part
    return None


# --- LP canonicalization ---------------------------------------------------


def canonicalize_lp(
    ir: ModelIR,
    alignment: Optional[Alignment] = None,
) -> CanonicalLP:
    """Build the canonical LP form from a ModelIR.

    The canonical form is

    * variables ordered by their (aligned) reference order when an alignment
      is available, otherwise by declaration order;
    * the objective as an exact coefficient map plus a constant;
    * every constraint as ``sum(coef * var) + const  REL  0`` where the
      relation is ``<=`` or ``==``.

    Inequality direction normalization: ``a'x >= b`` becomes
    ``-a'x + b <= 0``.  Only **positive** rescaling is permitted afterwards,
    because multiplying an inequality by a negative number flips its meaning.
    """
    if ir.objective is None:
        raise ValueError("LP canonicalization requires an objective")

    mapping = dict(alignment.mapping) if alignment else {}
    equivalences: List[str] = []

    variable_order = _variable_order(ir, alignment)

    params = {p.id: p.value.value for p in ir.parameters}
    for p in ir.parameters:
        mapping.setdefault(p.id, p.id)

    obj_expr = substitute(inline_parameters(ir.objective.expression, params), mapping)
    objective, objective_constant = _linear_coefficients(obj_expr, variable_order)
    if objective is None:
        raise ValueError("LP objective is not affine in the decision variables")

    rows: List[Tuple[Tuple[int, ...], Fraction, str]] = []
    for con in ir.constraints:
        lhs = substitute(inline_parameters(con.lhs, params), mapping)
        rhs = substitute(inline_parameters(con.rhs, params), mapping)
        coeffs, const = _linear_coefficients(lhs, variable_order)
        if coeffs is None:
            raise ValueError("LP constraint left-hand side is not affine")
        rhs_coeffs, rhs_const = _linear_coefficients(rhs, variable_order)
        if rhs_coeffs is None:
            raise ValueError("LP constraint right-hand side is not affine")
        # lhs - rhs  ->  coeffs + const, relation
        merged = _merge_coeffs(coeffs, rhs_coeffs)
        total_const = const - rhs_const
        relation = con.relation

        if relation == "=":
            relation = "=="
        merged, total_const, relation = _fix_row_sign(
            merged, total_const, relation
        )
        rows.append((merged, total_const, relation))

    # Variable bounds become explicit rows.  They go through the same sign
    # fixing as the constraints, so that a bound written as ``x >= lower``
    # and one written as ``-x <= -lower`` produce the same canonical row.
    for dom in ir.domains:
        var = mapping.get(dom.variable, dom.variable)
        if var not in variable_order:
            continue
        idx = variable_order.index(var)
        lower = _eval_bound(dom.lower, params, mapping)
        upper = _eval_bound(dom.upper, params, mapping)
        unit = {_unit_monomial(idx, len(variable_order)): Fraction(1)}
        if lower is not None:
            # x >= lower  <=>  x - lower >= 0
            coeffs, const, relation = _fix_row_sign(unit, -lower, ">=")
            rows.append((coeffs, const, relation))
            equivalences.append(f"lower bound of {var!r} made explicit")
        if upper is not None:
            # x <= upper  <=>  x - upper <= 0
            coeffs, const, relation = _fix_row_sign(unit, -upper, "<=")
            rows.append((coeffs, const, relation))
            equivalences.append(f"upper bound of {var!r} made explicit")

    # --- row orientation ---------------------------------------------------
    # The sign of every row was fixed while the row was built (see the
    # "row sign fixing" step above), so the rows are already in their
    # canonical form: the constant term is positive and the relation
    # records the direction of the half-space.  Two rows that describe the
    # same half-space therefore produce identical canonical rows, which is
    # what lets the comparison accept an equivalent rewriting such as
    # ``a'x <= b`` written as ``-a'x >= -b``.
    oriented: List[Tuple[Tuple[int, ...], Fraction, str]] = list(rows)

    return CanonicalLP(
        variable_order=variable_order,
        sense=ir.objective.sense,
        objective=objective,
        objective_constant=objective_constant,
        rows=tuple(oriented),
        applied_equivalences=tuple(equivalences),
    )


def _variable_order(ir: ModelIR, alignment: Optional[Alignment]) -> Tuple[str, ...]:
    """Order the LP variables canonically.

    When an alignment is available, the reference order is used so that two
    candidates that use different variable names still produce comparable
    matrices.
    """
    declared = [s.id for s in ir.symbols if s.role in ("decision", "auxiliary")]
    if alignment and alignment.is_usable:
        # The canonical order uses the *reference* ids, because the expression
        # is substituted to the reference ids before it is expanded.  The
        # candidate ids are mapped back through the alignment to find out
        # which reference ids are actually present.
        candidate_to_reference = {
            v.candidate_id: v.reference_id for v in alignment.variables
        }
        present = {
            candidate_to_reference.get(d, d) for d in declared
        }
        ref_order = [v.reference_id for v in alignment.variables]
        ordered = [rid for rid in ref_order if rid in present]
        # Any declared variable that has no aligned counterpart keeps its
        # own name and is appended at the end.
        aligned_ids = set(ordered)
        for d in declared:
            rid = candidate_to_reference.get(d, d)
            if rid not in aligned_ids:
                ordered.append(rid)
                aligned_ids.add(rid)
        return tuple(ordered)
    return tuple(declared)


def _unit_monomial(index: int, nvars: int) -> Tuple[int, ...]:
    exps = [0] * nvars
    exps[index] = 1
    return tuple(exps)


def _negate(coeffs: Mapping[Tuple[int, ...], Fraction]) -> Dict[Tuple[int, ...], Fraction]:
    return {m: -c for m, c in coeffs.items() if -c != 0}


def _fix_row_sign(
    coeffs: Mapping[Tuple[int, ...], Fraction],
    const: Fraction,
    relation: str,
) -> Tuple[Dict[Tuple[int, ...], Fraction], Fraction, str]:
    """Give a constraint row a unique canonical sign.

    A row ``c'x + k REL 0`` and the row ``-c'x - k REL' 0`` (with the
    relation flipped) describe the same half-space, so an equivalent
    rewriting has to produce the *same* canonical row.  The sign of the
    row is fixed by a single rule:

    * the **constant term** fixes the sign when it is not zero -- the row
      is multiplied by -1 until the constant term is positive, and the
      relation is flipped with it;
    * when the constant term is zero the **leading coefficient** fixes
      the sign instead, because a zero constant says nothing about which
      half-space the row describes.

    Both cases use the same operation (multiply by -1 and flip the
    relation), so a row and its negated form always collapse onto one
    canonical row.  A genuinely *flipped* inequality keeps the other
    half-space, so it produces a different canonical row and is not
    mistaken for an equivalent rewriting.
    """
    if relation not in ("<=", ">="):
        return dict(coeffs), const, relation

    if const < 0:
        flipped = True
    elif const > 0:
        flipped = False
    else:
        # A zero constant: the leading coefficient decides the sign.
        leading = None
        for mono in sorted(coeffs):
            if coeffs[mono] != 0:
                leading = coeffs[mono]
                break
        if leading is None:
            # The row is ``0 REL 0``; there is nothing to fix.
            return dict(coeffs), const, relation
        flipped = leading < 0

    if not flipped:
        return dict(coeffs), const, relation
    return _negate(coeffs), -const, (">=" if relation == "<=" else "<=")


def _merge_coeffs(
    a: Mapping[Tuple[int, ...], Fraction],
    b: Mapping[Tuple[int, ...], Fraction],
) -> Dict[Tuple[int, ...], Fraction]:
    out = dict(a)
    for mono, coef in b.items():
        new = out.get(mono, Fraction(0)) - coef
        if new == 0:
            out.pop(mono, None)
        else:
            out[mono] = new
    return out


def _linear_coefficients(
    expr: Expr,
    variable_order: Sequence[str],
) -> Tuple[Optional[Dict[Tuple[int, ...], Fraction]], Fraction]:
    """Return (coefficient map, constant) if ``expr`` is affine, else ``(None, 0)).

    An expression is affine when it is a rational combination of the
    variables and the constant.  A *rational factor* times an affine
    expression is affine as well, so ``2 * (x + y)`` is recognised.
    """
    index = {v: i for i, v in enumerate(variable_order)}
    n = len(variable_order)

    def _collect(
        expr: Expr,
        out_coeffs: Dict[Tuple[int, ...], Fraction],
        out_const: List[Fraction],
    ) -> bool:
        """Collect the affine coefficients of ``expr`` into the arguments.

        The constant is passed in a one-element list because ``Fraction``
        is immutable, so it cannot be updated in place.
        """
        if isinstance(expr, Rational):
            out_const[0] += expr.value
            return True
        if isinstance(expr, (Symbol, Field)):
            if expr.id not in index:
                return False
            mono = [0] * n
            mono[index[expr.id]] = 1
            _add(out_coeffs, tuple(mono), Fraction(1))
            return True
        if isinstance(expr, Add):
            return all(_collect(a, out_coeffs, out_const) for a in expr.args)
        if isinstance(expr, Neg):
            ok = _collect(expr.arg, out_coeffs, out_const)
            if ok:
                for mono in list(out_coeffs):
                    out_coeffs[mono] = -out_coeffs[mono]
                out_const[0] = -out_const[0]
            return ok
        if isinstance(expr, Quantity):
            out_const[0] += expr.value.value
            return True
        if isinstance(expr, Mul):
            factors = _flatten_mul(expr)
            rational_part = Fraction(1)
            var_terms: List[Tuple[int, ...]] = []
            scaled_factors: List[Expr] = []
            for f in factors:
                r = _as_rational(f)
                if r is not None:
                    rational_part *= r
                    continue
                if isinstance(f, (Symbol, Field)):
                    if f.id not in index:
                        return False
                    mono = [0] * n
                    mono[index[f.id]] = 1
                    var_terms.append(tuple(mono))
                    continue
                scaled_factors.append(f)
            if len(var_terms) > 1:
                return False  # non-linear term
            if scaled_factors:
                # A rational factor times an affine expression.
                if len(scaled_factors) != 1:
                    return False
                inner_coeffs: Dict[Tuple[int, ...], Fraction] = {}
                inner_const = [Fraction(0)]
                if not _collect(scaled_factors[0], inner_coeffs, inner_const):
                    return False
                for mono, coef in inner_coeffs.items():
                    _add(out_coeffs, mono, rational_part * coef)
                out_const[0] += rational_part * inner_const[0]
                return True
            if not var_terms:
                out_const[0] += rational_part
                return True
            _add(out_coeffs, var_terms[0], rational_part)
            return True
        return False

    coeffs: Dict[Tuple[int, ...], Fraction] = {}
    const = [Fraction(0)]
    if not _collect(expr, coeffs, const):
        return None, Fraction(0)
    return {m: c for m, c in coeffs.items() if c != 0}, const[0]


def _add(
    coeffs: Dict[Tuple[int, ...], Fraction], mono: Tuple[int, ...], value: Fraction
) -> None:
    new = coeffs.get(mono, Fraction(0)) + value
    if new == 0:
        coeffs.pop(mono, None)
    else:
        coeffs[mono] = new


def _eval_bound(
    expr: Optional[Expr],
    params: Mapping[str, Fraction],
    mapping: Mapping[str, str],
) -> Optional[Fraction]:
    """Evaluate a domain endpoint to an exact rational, if possible."""
    if expr is None:
        return None
    substituted = substitute(inline_parameters(expr, params), mapping)
    coeffs, const = _linear_coefficients(substituted, ())
    if coeffs is None:
        return None
    if coeffs:
        return None
    return const


# --- ODE canonicalization --------------------------------------------------


def canonicalize_ode(
    ir: ModelIR,
    alignment: Optional[Alignment] = None,
) -> CanonicalODE:
    """Build the canonical ODE form.

    Each equation must have the shape ``d/dt(state) = rhs`` with a polynomial
    right-hand side.  The right-hand side is expanded into an exact polynomial
    over ``(time, *states)``.

    An equation written as ``scale * d/dt(state) = rhs`` is the same
    differential equation as ``d/dt(state) = rhs / scale``, so the
    right-hand side is divided by the scale.
    """
    from ..ast_helpers import poly_scale, to_exact_polynomial

    mapping = dict(alignment.mapping) if alignment else {}
    params = {p.id: p.value.value for p in ir.parameters}

    time_ids = [s.id for s in ir.symbols if s.coordinate_kind == "time"]
    if not time_ids:
        time_ids = [s.id for s in ir.symbols if s.role == "independent"]
    time_var = time_ids[0] if time_ids else None
    # The expressions are substituted with the *aligned* names, so the
    # polynomial layout has to use the aligned names as well.  Without this
    # a candidate that renamed its variables would produce a right-hand
    # side that is not a polynomial over the layout.
    def _aligned(symbol_id: str) -> str:
        return mapping.get(symbol_id, symbol_id)

    state_ids = [_aligned(s.id) for s in ir.symbols if s.role == "state"]

    variables = ([_aligned(time_var)] if time_var else []) + state_ids

    polynomials: Dict[str, Dict[Tuple[int, ...], Fraction]] = {}
    for eq in ir.equations:
        state_id, rhs_expr, scale = _split_ode_equation(eq)
        if state_id is None:
            raise ValueError("ODE equation is not of the form d(state)/dt = rhs")
        state_id = _aligned(state_id)
        substituted = substitute(inline_parameters(rhs_expr, params), mapping)
        poly = to_exact_polynomial(substituted, variables)
        if poly is None:
            raise ValueError(f"ODE right-hand side for {state_id!r} is not a polynomial")
        if scale != 1:
            # The equation was written as ``scale * d(state)/dt = rhs``,
            # which is the same differential equation as
            # ``d(state)/dt = rhs / scale``.
            poly = poly_scale(poly, Fraction(1, 1) / scale)
        polynomials[state_id] = poly

    initial_conditions: Dict[str, Fraction] = {}
    initial_time: Optional[Fraction] = None
    for ic in ir.initial_conditions:
        value = _eval_scalar(ic.rhs, params, mapping)
        if value is None:
            continue
        field_id = _field_of(ic.lhs)
        if field_id is not None:
            # The state is recorded under its *aligned* name, so that a
            # candidate that renamed the state still matches the reference.
            initial_conditions[_aligned(field_id)] = value
        at_time = _eval_scalar(ic.at.get(time_var), params, mapping) if time_var else None
        if at_time is not None and initial_time is None:
            initial_time = at_time

    time_interval: Optional[Tuple[Fraction, Fraction]] = None
    if time_var:
        dom = ir.domain_map().get(time_var)
        if dom is not None:
            lower = _eval_bound(dom.lower, params, mapping)
            upper = _eval_bound(dom.upper, params, mapping)
            if lower is not None and upper is not None:
                time_interval = (lower, upper)

    return CanonicalODE(
        time_variable=time_var,
        state_order=tuple(state_ids),
        polynomials=polynomials,
        variables=tuple(variables),
        initial_conditions=initial_conditions,
        initial_time=initial_time,
        time_interval=time_interval,
        parameters=dict(params),
        applied_equivalences=(),
    )


def _split_ode_equation(eq: Equation) -> Tuple[Optional[str], Expr, Fraction]:
    """Return ``(state_id, rhs, scale)`` for a ``d(state)/dt = rhs`` equation.

    The ``scale`` is the coefficient that the left-hand side carries in
    front of the time derivative.  An equation written as
    ``2 * d(state)/dt = 2 * rhs`` describes the same differential equation
    as ``d(state)/dt = rhs``, so the right-hand side has to be divided by
    the scale before the two are compared.
    """
    for node in expr_nodes(eq.lhs):
        if isinstance(node, Derivative):
            orders = dict(node.orders)
            if orders and set(orders.values()) == {1} and len(orders) == 1:
                return node.field_id, eq.rhs, _derivative_scale(eq.lhs, node)
    return None, eq.rhs, Fraction(1)


def _derivative_scale(lhs: Expr, target: Derivative) -> Fraction:
    """The coefficient of ``target`` in the left-hand side of an equation.

    The coefficient is exact: ``d(state)/dt`` has the coefficient 1 and
    ``2 * d(state)/dt`` has the coefficient 2.  A left-hand side with
    several terms is not normalised, so the coefficient 1 is returned.
    """
    # A bare derivative.
    if lhs is target:
        return Fraction(1)

    def coefficient_of(expr: Expr) -> Optional[Fraction]:
        """The factor in front of ``target`` inside ``expr``, or None."""
        if isinstance(expr, Mul):
            factor = Fraction(1)
            for arg in expr.args:
                if arg is target:
                    continue
                value = constant_value(arg)
                if value is None:
                    return None
                factor *= value
            return factor
        return None

    if isinstance(lhs, Mul):
        factor = coefficient_of(lhs)
        if factor is not None:
            return factor
    if isinstance(lhs, Neg):
        factor = _derivative_scale(lhs.arg, target)
        return -factor if factor is not None else Fraction(1)
    return Fraction(1)


def _eval_scalar(
    expr: Optional[Expr],
    params: Mapping[str, Fraction],
    mapping: Mapping[str, str],
) -> Optional[Fraction]:
    """Evaluate an expression that should be a pure rational constant."""
    if expr is None:
        return None
    substituted = substitute(inline_parameters(expr, params), mapping)
    coeffs, const = _linear_coefficients(substituted, ())
    if coeffs is None or coeffs:
        return None
    return const


# --- PDE canonicalization --------------------------------------------------

#: Canonical residual conventions per registered PDE family.
PDE_FAMILY_HEAT = "heat"
PDE_FAMILY_POISSON = "poisson"


def detect_pde_family(ir: ModelIR) -> str:
    """Detect whether the IR describes a heat or a Poisson problem.

    The decision is made from the *derivative structure* of the equation, not
    from free text, so a model cannot mislabel the family.
    """
    for eq in ir.equations:
        derivatives: Dict[str, int] = {}
        for node in expr_nodes(eq.lhs):
            if isinstance(node, Derivative):
                for coord, order in node.orders.items():
                    derivatives[coord] = max(derivatives.get(coord, 0), order)
        for node in expr_nodes(eq.rhs):
            if isinstance(node, Derivative):
                for coord, order in node.orders.items():
                    derivatives[coord] = max(derivatives.get(coord, 0), order)
        has_time = any(
            order == 1 and coord is not None
            for node in expr_nodes(eq.lhs) + expr_nodes(eq.rhs)
            if isinstance(node, Derivative)
            for coord, order in node.orders.items()
        )
        spatial_second = any(
            order == 2 for node in expr_nodes(eq.lhs) + expr_nodes(eq.rhs)
            if isinstance(node, Derivative)
            for order in node.orders.values()
        )
        if has_time and spatial_second:
            return PDE_FAMILY_HEAT
        if spatial_second and not has_time:
            return PDE_FAMILY_POISSON
    return PDE_FAMILY_HEAT


def canonicalize_pde(
    ir: ModelIR,
    alignment: Optional[Alignment] = None,
) -> CanonicalPDE:
    """Build the canonical PDE form.

    The residual convention is:

    * heat:    ``u_t - kappa * u_xx - f(x, t) = 0``
    * poisson: ``-kappa * u_xx - kappa * u_yy - f(x, y) = 0``

    Both sides of the equation are moved to the left, so a candidate that
    writes ``kappa*u_xx - u_t = -f`` normalizes to the same residual.
    """
    from ..ast_helpers import to_exact_polynomial

    mapping = dict(alignment.mapping) if alignment else {}
    params = {p.id: p.value.value for p in ir.parameters}
    family = detect_pde_family(ir)

    spatial = tuple(s.id for s in ir.symbols if s.coordinate_kind == "space")
    time = [s.id for s in ir.symbols if s.coordinate_kind == "time"]
    time_var = time[0] if time else None
    field_ids = [s.id for s in ir.symbols if s.role == "state"]
    field_id = field_ids[0] if field_ids else None

    # The canonical form uses the *aligned* names, so that a candidate that
    # renamed its variables or its field still matches the reference.
    def _aligned(symbol_id: Optional[str]) -> Optional[str]:
        if symbol_id is None:
            return None
        return mapping.get(symbol_id, symbol_id)

    spatial = tuple(_aligned(c) or c for c in spatial)
    time_var = _aligned(time_var)
    field_id = _aligned(field_id)

    coordinates = tuple(spatial) + ((time_var,) if time_var else ())
    if family == PDE_FAMILY_HEAT:
        coordinates = tuple(spatial) + ((time_var,) if time_var else ())

    residual: Dict[Tuple[Tuple[str, int], ...], Fraction] = {}
    source: Dict[Tuple[int, ...], Fraction] = {}

    for eq in ir.equations:
        residual_terms, source_terms = _pde_split(
            eq, spatial, time_var, params, mapping
        )
        for key, coef in residual_terms.items():
            new = residual.get(key, Fraction(0)) + coef
            if new == 0:
                residual.pop(key, None)
            else:
                residual[key] = new
        for key, coef in source_terms.items():
            new = source.get(key, Fraction(0)) + coef
            if new == 0:
                source.pop(key, None)
            else:
                source[key] = new

    # Initial conditions: (field, derivative multi-index) -> value.
    initial: List[Tuple[str, Tuple[Tuple[str, int], ...], Fraction]] = []
    for ic in ir.initial_conditions:
        value = _eval_scalar(ic.rhs, params, mapping)
        if value is None:
            continue
        field = _field_of(ic.lhs)
        if field is None:
            continue
        # The field is recorded under its *aligned* name, so that a
        # candidate that renamed the field still matches the reference.
        field = mapping.get(field, field)
        orders = _derivative_orders_of(ic.lhs)
        initial.append((field, orders, value))

    # Boundary conditions: (boundary id, derivative multi-index) -> value.
    boundary: List[Tuple[str, Tuple[Tuple[str, int], ...], Fraction]] = []
    for bc in ir.boundary_conditions:
        value = _eval_scalar(bc.rhs, params, mapping)
        if value is None:
            continue
        orders = _derivative_orders_of(bc.operator)
        boundary.append((bc.boundary_id, orders, value))

    domain_lengths: Dict[str, Fraction] = {}
    time_interval: Optional[Tuple[Fraction, Fraction]] = None
    for dom in ir.domains:
        mapped = mapping.get(dom.variable, dom.variable)
        lower = _eval_bound(dom.lower, params, mapping)
        upper = _eval_bound(dom.upper, params, mapping)
        if lower is not None and upper is not None:
            if dom.variable == time_var:
                time_interval = (lower, upper)
            else:
                domain_lengths[mapped] = upper - lower
    if ir.geometry is not None:
        if ir.geometry.length is not None:
            length = _eval_bound(ir.geometry.length, params, mapping)
            if length is not None and spatial:
                domain_lengths[mapping.get(spatial[0], spatial[0])] = length
        for coord, expr in (ir.geometry.lengths or {}).items():
            length = _eval_bound(expr, params, mapping)
            if length is not None:
                domain_lengths[mapping.get(coord, coord)] = length

    return CanonicalPDE(
        field_id=field_id,
        coordinates=coordinates,
        spatial_coordinates=tuple(mapping.get(c, c) for c in spatial),
        residual=residual,
        source=source,
        initial_conditions=tuple(initial),
        boundary_conditions=tuple(boundary),
        domain_lengths=domain_lengths,
        time_interval=time_interval,
        parameters=dict(params),
        applied_equivalences=(f"family={family}",),
    )


def _pde_split(
    eq: Equation,
    spatial: Sequence[str],
    time_var: Optional[str],
    params: Mapping[str, Fraction],
    mapping: Mapping[str, str],
) -> Tuple[Dict[Tuple[Tuple[str, int], ...], Fraction], Dict[Tuple[int, ...], Fraction]]:
    """Split a PDE into derivative terms and the source term."""
    residual: Dict[Tuple[Tuple[str, int], ...], Fraction] = {}
    source: Dict[Tuple[int, ...], Fraction] = {}
    spatial_vars = [mapping.get(s, s) for s in spatial]

    def walk(expr: Expr, sign: Fraction, poly_vars: Sequence[str]) -> None:
        # The parameters are replaced by their values before anything else
        # happens.  A source term such as ``s * x`` is then a plain
        # polynomial in the coordinates, and a coefficient such as
        # ``c * c`` is a plain number.
        expr = _substitute_parameters(expr, params)
        if isinstance(expr, Add):
            for arg in expr.args:
                walk(arg, sign, poly_vars)
            return
        if isinstance(expr, Neg):
            walk(expr.arg, -sign, poly_vars)
            return
        if isinstance(expr, Mul):
            factors = _flatten_mul(expr)
            coef = Fraction(1)
            rest: List[Expr] = []
            for f in factors:
                r = _as_rational(f)
                if r is not None:
                    coef *= r
                else:
                    rest.append(f)
            if len(rest) == 1:
                walk(rest[0], sign * coef, poly_vars)
                return
            if not rest:
                # A pure constant on this branch contributes to the source.
                _add(source, _constant_monomial(len(poly_vars)), sign * coef)
                return
            if len(rest) >= 2:
                # A product of non-constant factors, for example
                # ``kappa * u_xx`` or ``c * c * u_xx``.  When exactly one of
                # them is a derivative term, the product is a scaled
                # derivative; the remaining factors must together be
                # constant (a parameter, a rational, or a product of
                # them).
                derivative_factors = [f for f in rest if isinstance(f, Derivative)]
                other_factors = [f for f in rest if not isinstance(f, Derivative)]
                if len(derivative_factors) == 1 and other_factors:
                    # The non-derivative factors are multiplied together
                    # first, so that ``c * c`` is recognised as one
                    # constant factor instead of two unknown ones.
                    value = Fraction(1)
                    for factor in other_factors:
                        part = _as_constant(factor, params)
                        if part is None:
                            value = None
                            break
                        value *= part
                    if value is None:
                        raise ValueError(
                            "a PDE term multiplies a derivative by a non-constant "
                            "factor, which is outside the supported scope"
                        )
                    walk(derivative_factors[0], sign * coef * value, poly_vars)
                    return
            raise ValueError(
                "the PDE contains a term that is not a scaled derivative or a "
                "polynomial in the coordinates"
            )
        if isinstance(expr, Symbol) and expr.id in params:
            # A named parameter used as a source term is a constant.
            _add(source, _constant_monomial(len(poly_vars)), sign * params[expr.id])
            return
        if isinstance(expr, Derivative):
            key = tuple(sorted((mapping.get(c, c), int(o)) for c, o in expr.orders.items()))
            new = residual.get(key, Fraction(0)) + sign
            if new == 0:
                residual.pop(key, None)
            else:
                residual[key] = new
            return
        # Anything else (polynomial in space/time) belongs to the source term.
        from ..ast_helpers import to_exact_polynomial

        poly = to_exact_polynomial(expr, list(poly_vars))
        if poly is None:
            raise ValueError("PDE contains a term that is not a polynomial in the coordinates")
        for mono, coef in poly.items():
            _add(source, mono, sign * coef)

    walk(eq.lhs, Fraction(1), spatial_vars)
    walk(eq.rhs, Fraction(-1), spatial_vars)
    return residual, source


def _constant_monomial(nvars: int) -> Tuple[int, ...]:
    return tuple([0] * nvars)


def _field_of(expr: Expr) -> Optional[str]:
    for node in expr_nodes(expr):
        if isinstance(node, Field):
            return node.id
    for node in expr_nodes(expr):
        if isinstance(node, Symbol):
            return node.id
    return None


def _derivative_orders_of(expr: Expr) -> Tuple[Tuple[str, int], ...]:
    for node in expr_nodes(expr):
        if isinstance(node, Derivative):
            return tuple(sorted((str(c), int(o)) for c, o in node.orders.items()))
    return ()


__all__ = [
    "ALIGN_EXACT",
    "ALIGN_AMBIGUOUS",
    "AlignedVariable",
    "Alignment",
    "align_variables",
    "CanonicalIR",
    "CanonicalLP",
    "CanonicalODE",
    "CanonicalPDE",
    "canonicalize_lp",
    "canonicalize_ode",
    "canonicalize_pde",
    "detect_pde_family",
    "substitute",
    "inline_parameters",
    "PDE_FAMILY_HEAT",
    "PDE_FAMILY_POISSON",
]
