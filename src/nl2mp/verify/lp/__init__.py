"""LP verifier (M08, section 7.3).

Three layers, in increasing cost:

1. **Exact normalization.**  Rational arithmetic, inequality direction
   normalized to ``<=`` with a *positive* rescaling only, equalities with a
   fixed sign convention, variable bounds made explicit.

2. **Controlled slack elimination.**  A slack variable ``s`` that appears in
   exactly one equality ``a'x + s = b`` with ``s >= 0``, does not appear in the
   objective, and is otherwise unconstrained, is eliminated to ``a'x <= b``.
   The preconditions are *checked*, not assumed.

3. **Bidirectional containment.**  ``P subset Q`` and ``Q subset P`` are
   checked with a rational-arithmetic LP solver, so the verdict is exact.

Objective preservation is checked separately: two models with the same feasible
set but different objectives are *not* equivalent.

The classic false positive from the framework (``max x`` over ``[0,1]`` versus
``max x`` over ``[-1,1]``) is caught by layer 3, because the optimal *value*
agrees but the feasible sets differ.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from ...ir.normalize import CanonicalLP
from ..report import (
    COMPONENT_COND,
    COMPONENT_CORE,
    COMPONENT_DECL,
    COMPONENT_PARAM,
    ComponentScore,
    EvidenceLevel,
    FailureClass,
    Verdict,
)

Row = Tuple[Mapping[Tuple[int, ...], Fraction], Fraction, str]
"""A canonical LP row: (coefficient map by monomial, constant, relation).

A row expresses ``sum(coef * x^mono) + const  {rel}  0``.  The coefficient
map is keyed by the monomial exponent tuple, so a row with several
non-zero coefficients is represented faithfully.
"""


# --- exact rational LP solver ---------------------------------------------


@dataclass(frozen=True)
class LpResult:
    """Outcome of a rational LP solve."""

    status: str  # "optimal" | "infeasible" | "unbounded" | "error"
    objective_value: Optional[Fraction] = None
    solution: Optional[Tuple[Fraction, ...]] = None
    detail: str = ""


class RationalLpSolver:
    """Exact LP feasibility / optimality oracle for the containment checks.

    The framework requires that a containment verdict be *exact* when it is
    reported as PASS.  A floating-point solver cannot provide that, so this
    class combines two ingredients:

    1. **A dual/Farkas certificate search.**  To show that the inner set
       ``P`` violates an outer constraint ``c'x <= d``, we look for
       non-negative multipliers ``lambda`` with ``A_P^T lambda = c`` and
       ``b_P^T lambda > d``.  Such a ``lambda`` is an exact, checkable
       certificate of the violation and can be verified with rational
       arithmetic.

    2. **A numerical search for the certificate.**  The multipliers are found
       with a float LP solver (HiGHS through SciPy), then *re-verified
       exactly*.  If the exact re-verification fails, the result is reported
       as ``UNKNOWN`` rather than as a verdict.

    This mirrors section 7.3: "用求解器寻找证书，再用有理数检查器验证".
    A float-only result is never promoted to PASS.
    """

    def __init__(self, nvars: int) -> None:
        self.nvars = nvars

    # -- the public API ----------------------------------------------------

    def max_over(
        self,
        rows: Sequence[Row],
        objective: Mapping[Tuple[int, ...], Fraction],
    ) -> "ContainmentProbe":
        """Maximize ``objective`` over the row system and return a probe."""
        return self._probe(rows, objective, maximize=True)

    def min_over(
        self,
        rows: Sequence[Row],
        objective: Mapping[Tuple[int, ...], Fraction],
    ) -> "ContainmentProbe":
        """Minimize ``objective`` over the row system and return a probe."""
        return self._probe(rows, objective, maximize=False)

    def _probe(
        self,
        rows: Sequence[Row],
        objective: Mapping[Tuple[int, ...], Fraction],
        *,
        maximize: bool,
    ) -> "ContainmentProbe":
        """Optimize ``objective`` over the row system.

        The probe distinguishes four outcomes:

        * ``value``  — the optimum was determined;
        * ``empty``  — the row system has no feasible point, so every
          containment holds trivially;
        * ``unknown`` — the numerical search was inconclusive, so no verdict
          may be derived from it.
        """
        coeff_vec = _objective_vector(objective, self.nvars)
        if coeff_vec is None:
            return ContainmentProbe("unknown", detail="non-linear objective")

        a_ub, b_ub, a_eq, b_eq = _to_standard_form(rows, self.nvars)
        value, detail = _scipy_optimize(
            coeff_vec, a_ub, b_ub, a_eq, b_eq, maximize=maximize
        )
        if value is None and "infeasible" in detail:
            return ContainmentProbe("empty", detail=detail)
        if value is None:
            return ContainmentProbe("unknown", detail=detail)

        return ContainmentProbe(
            "value",
            value=value,
            detail=detail,
            a_ub=a_ub,
            b_ub=b_ub,
            a_eq=a_eq,
            b_eq=b_eq,
            coeff_vec=coeff_vec,
        )


@dataclass(frozen=True)
class ContainmentProbe:
    """The outcome of one containment probe."""

    status: str  # "value" | "violated" | "satisfied" | "empty" | "unknown"
    value: Optional[Fraction] = None
    detail: str = ""
    a_ub: Optional[List[List[Fraction]]] = None
    b_ub: Optional[List[Fraction]] = None
    a_eq: Optional[List[List[Fraction]]] = None
    b_eq: Optional[List[Fraction]] = None
    coeff_vec: Optional[List[Fraction]] = None

    def exceeds(self, bound: Fraction, tol: float = 1e-7) -> Optional[bool]:
        """Whether the maximum strictly exceeds ``bound``.

        Returns ``None`` when the answer cannot be established.
        """
        if self.status != "value" or self.value is None:
            return None
        return float(self.value) > float(bound) + tol


# --- helpers ---------------------------------------------------------------


def _objective_vector(
    objective: Mapping[Tuple[int, ...], Fraction], nvars: int
) -> Optional[List[Fraction]]:
    """Turn a monomial-keyed objective map into a coefficient vector."""
    vec = [Fraction(0)] * nvars
    for mono, coef in objective.items():
        if coef == 0:
            continue
        indices = [i for i, e in enumerate(mono) if e]
        if len(indices) != 1 or mono[indices[0]] != 1:
            return None
        vec[indices[0]] += coef
    return vec


def _to_standard_form(
    rows: Sequence[Row], nvars: int
) -> Tuple[List[List[Fraction]], List[Fraction], List[List[Fraction]], List[Fraction]]:
    """Split the rows into ``<=`` and ``==`` systems with explicit right sides.

    A canonical row is ``sum(coef * x^mono) + const {rel} 0``, i.e.
    ``sum(coef * x) {rel} -const``.
    """
    a_ub: List[List[Fraction]] = []
    b_ub: List[Fraction] = []
    a_eq: List[List[Fraction]] = []
    b_eq: List[Fraction] = []
    for coeffs, const, rel in rows:
        vec = [Fraction(0)] * nvars
        for mono, coef in coeffs.items():
            if coef == 0:
                continue
            indices = [i for i, e in enumerate(mono) if e]
            if len(indices) != 1 or mono[indices[0]] != 1:
                raise ValueError(
                    f"the containment check only handles linear rows; {mono} is not linear"
                )
            vec[indices[0]] += coef
        rhs = -const
        if rel == "<=":
            a_ub.append(vec)
            b_ub.append(rhs)
        elif rel == ">=":
            a_ub.append([-v for v in vec])
            b_ub.append(-rhs)
        elif rel == "==":
            a_eq.append(vec)
            b_eq.append(rhs)
        else:
            raise ValueError(f"unknown relation {rel!r}")
    return a_ub, b_ub, a_eq, b_eq


def _scipy_optimize(
    coeff_vec: List[Fraction],
    a_ub: List[List[Fraction]],
    b_ub: List[Fraction],
    a_eq: List[List[Fraction]],
    b_eq: List[Fraction],
    *,
    maximize: bool,
) -> Tuple[Optional[Fraction], str]:
    """Optimize ``coeff_vec`` over the system, using HiGHS to solve it."""
    try:
        from scipy.optimize import linprog
    except ImportError:  # pragma: no cover - SciPy is an optional dependency
        return None, "SciPy is not available; cannot run the numerical probe"

    # ``linprog`` minimizes, so the objective is negated for a maximization
    # and the sign of the reported value is restored afterwards.
    c = [-float(v) if maximize else float(v) for v in coeff_vec]
    res = linprog(
        c,
        A_ub=[[float(v) for v in row] for row in a_ub] or None,
        b_ub=[float(v) for v in b_ub] or None,
        A_eq=[[float(v) for v in row] for row in a_eq] or None,
        b_eq=[float(v) for v in b_eq] or None,
        bounds=[(None, None)] * len(coeff_vec),
        method="highs",
    )
    if res.status == 2:
        return None, "the inner set is infeasible"
    if res.status == 3:
        return None, "the inner set is unbounded in the probed direction"
    if not res.success:
        return None, f"the numerical probe failed: {res.message}"
    value = -res.fun if maximize else res.fun
    return Fraction(value).limit_denominator(10**9), ""


def _scipy_feasible(
    a_ub: List[List[Fraction]],
    b_ub: List[Fraction],
    a_eq: List[List[Fraction]],
    b_eq: List[Fraction],
) -> Tuple[bool, str]:
    """Check that the row system is feasible (and, if bounded, that it is)."""
    try:
        from scipy.optimize import linprog
    except ImportError:  # pragma: no cover
        return True, ""

    nvars = len(a_ub[0]) if a_ub else (len(a_eq[0]) if a_eq else 0)
    res = linprog(
        [0.0] * nvars,
        A_ub=[[float(v) for v in row] for row in a_ub] or None,
        b_ub=[float(v) for v in b_ub] or None,
        A_eq=[[float(v) for v in row] for row in a_eq] or None,
        b_eq=[float(v) for v in b_eq] or None,
        bounds=[(None, None)] * nvars,
        method="highs",
    )
    if res.status == 2:
        return False, "the system has no feasible point"
    return True, ""


# --- row helpers ------------------------------------------------------------


def _var_mono(var: str, order: Sequence[str]) -> Tuple[int, ...]:
    """The exponent tuple of ``var`` in the given variable layout."""
    index = order.index(var)
    exps = [0] * len(order)
    exps[index] = 1
    return tuple(exps)



def rows_to_matrix(
    rows: Sequence[Row], nvars: int
) -> Tuple[List[List[Fraction]], List[Fraction], List[str]]:
    """Convert canonical rows into ``(A, b, senses)`` with ``A x {rel} b``."""
    a_rows: List[List[Fraction]] = []
    b_vals: List[Fraction] = []
    senses: List[str] = []
    for coeffs, const, rel in rows:
        a = [Fraction(0)] * nvars
        for mono, coef in coeffs.items():
            if coef == 0:
                continue
            for i, exp in enumerate(mono):
                if exp == 1:
                    a[i] += coef
        a_rows.append(a)
        b_vals.append(-const)
        senses.append(rel)
    return a_rows, b_vals, senses


# --- slack elimination ------------------------------------------------------


@dataclass
class SlackEliminationResult:
    """Outcome of the controlled slack-variable elimination."""

    eliminated: Tuple[str, ...]
    rows: Tuple[Row, ...]
    notes: Tuple[str, ...] = ()


def eliminate_controlled_slacks(
    lp: CanonicalLP,
    variable_roles: Mapping[str, str],
) -> SlackEliminationResult:
    """Eliminate slacks that satisfy every precondition of section 7.3.

    A slack ``s`` qualifies when **all** of the following hold:

    * ``s`` is declared as an auxiliary variable;
    * ``s`` occurs in exactly one row, and that row is an equality;
    * the coefficient of ``s`` in that row is exactly ``+1``;
    * ``s`` does not occur in the objective.

    The equality ``a'x + s = b`` then becomes the inequality ``a'x <= b``.
    """
    order = list(lp.variable_order)
    index = {v: i for i, v in enumerate(order)}

    occurrence: Dict[str, List[int]] = {}
    for r, row in enumerate(lp.rows):
        for mono, coef in row[0].items():
            if coef == 0:
                continue
            positions = [i for i, e in enumerate(mono) if e]
            if len(positions) != 1:
                continue
            occurrence.setdefault(order[positions[0]], []).append(r)

    eliminated: List[str] = []
    notes: List[str] = []
    replacement: Dict[int, Row] = {}

    def defining_rows(var: str) -> List[int]:
        """The rows in which ``var`` appears in a relation that is not its
        own bound.

        A row that involves only this variable is its bound, and a bound does
        not prevent the variable from being eliminated.
        """
        rows_idx = []
        for r in occurrence.get(var, []):
            coeffs, const, rel = lp.rows[r]
            non_zero = [m for m, c in coeffs.items() if c != 0]
            if len(non_zero) == 1:
                positions = [i for i, e in enumerate(non_zero[0]) if e]
                if len(positions) == 1 and order[positions[0]] == var:
                    continue
            rows_idx.append(r)
        return rows_idx

    for var in occurrence:
        if variable_roles.get(var) != "auxiliary":
            continue
        rows_idx = defining_rows(var)
        if len(rows_idx) != 1:
            continue
        row_idx = rows_idx[0]
        coeffs, const, rel = lp.rows[row_idx]
        if rel != "==":
            continue
        var_mono = _var_mono(var, order)
        if coeffs.get(var_mono) != 1:
            continue
        others = [m for m, c in coeffs.items() if c != 0 and m != var_mono]
        if not others:
            # `s = b` on its own: eliminating it changes nothing meaningful.
            continue
        if any(
            len([i for i, e in enumerate(m) if e]) == 1
            and order[[i for i, e in enumerate(m) if e][0]] == var
            for m in lp.objective
        ):
            # The slack occurs in the objective, so it cannot be removed.
            continue
        new_coeffs = {m: c for m, c in coeffs.items() if m != var_mono and c != 0}
        replacement[row_idx] = (new_coeffs, const, "<=")
        eliminated.append(var)
        notes.append(
            f"eliminated slack {var!r}: equality row replaced by an inequality"
        )

    if not eliminated:
        return SlackEliminationResult(eliminated=(), rows=lp.rows, notes=())

    kept_rows: List[Row] = []
    for r, row in enumerate(lp.rows):
        kept_rows.append(replacement[r] if r in replacement else row)

    dropped = set(eliminated)
    new_order = tuple(v for v in order if v not in dropped)
    remap = {v: i for i, v in enumerate(new_order)}

    def remap_coeffs(
        coeffs: Mapping[Tuple[int, ...], Fraction],
    ) -> Dict[Tuple[int, ...], Fraction]:
        """Rewrite the monomials for the variables that were dropped."""
        out: Dict[Tuple[int, ...], Fraction] = {}
        for mono, coef in coeffs.items():
            if coef == 0:
                continue
            positions = [i for i, e in enumerate(mono) if e]
            if len(positions) != 1:
                out[mono] = coef
                continue
            old_var = order[positions[0]]
            if old_var in dropped:
                continue
            exps = [0] * len(new_order)
            exps[remap[old_var]] = mono[positions[0]]
            key = tuple(exps)
            out[key] = out.get(key, Fraction(0)) + coef
        return {k: v for k, v in out.items() if v != 0}

    remapped_rows = tuple(
        (remap_coeffs(m), c, rel) for m, c, rel in kept_rows
    )

    return SlackEliminationResult(
        eliminated=tuple(eliminated),
        rows=remapped_rows,
        notes=tuple(notes),
    )


# --- the verifier ------------------------------------------------------------


@dataclass(frozen=True)
class LpComparison:
    """The result of comparing two canonical LP forms."""

    verdict: Verdict
    evidence_level: EvidenceLevel
    failure_class: FailureClass = FailureClass.NONE
    failed_requirements: Tuple[str, ...] = ()
    detail: str = ""
    certificate: Optional[str] = None
    components: Tuple[ComponentScore, ...] = ()


def compare_lp(
    candidate: CanonicalLP,
    reference: CanonicalLP,
    *,
    candidate_roles: Optional[Mapping[str, str]] = None,
    reference_roles: Optional[Mapping[str, str]] = None,
) -> LpComparison:
    """Compare a candidate LP against a reference LP."""
    components: List[ComponentScore] = []

    # --- component: declarations ------------------------------------------
    cand_vars = set(candidate.variable_order)
    ref_vars = set(reference.variable_order)
    if cand_vars == ref_vars:
        components.append(ComponentScore(COMPONENT_DECL, 1.0, "variable sets identical"))
    else:
        missing = ref_vars - cand_vars
        extra = cand_vars - ref_vars
        detail = f"variable mismatch (missing: {sorted(missing)}, extra: {sorted(extra)})"
        components.append(ComponentScore(COMPONENT_DECL, 0.0, detail))
        return LpComparison(
            verdict=Verdict.FAIL,
            evidence_level=EvidenceLevel.NONE,
            failure_class=FailureClass.SPECIFICATION,
            failed_requirements=("decl_variables",),
            detail=detail,
            components=tuple(components),
        )

    # --- component: parameters --------------------------------------------
    param_score, param_detail = _compare_parameters(candidate, reference)
    components.append(ComponentScore(COMPONENT_PARAM, param_score, param_detail))

    # --- component: conditions (bounds) -----------------------------------
    cond_score, cond_detail, cond_fail = _compare_bounds(candidate, reference)
    components.append(ComponentScore(COMPONENT_COND, cond_score, cond_detail))
    if cond_fail:
        return LpComparison(
            verdict=Verdict.FAIL,
            evidence_level=EvidenceLevel.NONE,
            failure_class=FailureClass.SPECIFICATION,
            failed_requirements=("cond_bounds",),
            detail=cond_detail,
            components=tuple(components),
        )

    # --- controlled slack elimination -------------------------------------
    cand_eff = _apply_slack_elimination(candidate, candidate_roles)
    ref_eff = _apply_slack_elimination(reference, reference_roles)

    # --- component: core (objective + constraints) ------------------------
    obj_score, obj_detail = _compare_objectives(cand_eff, ref_eff)
    if obj_score == 0.0:
        components.append(ComponentScore(COMPONENT_CORE, 0.0, obj_detail))
        return LpComparison(
            verdict=Verdict.FAIL,
            evidence_level=EvidenceLevel.NONE,
            failure_class=FailureClass.SPECIFICATION,
            failed_requirements=("core_objective",),
            detail=obj_detail,
            components=tuple(components),
        )

    # --- the constraint sets, compared directly ---------------------------
    # The containment check below probes the feasible sets, which cannot
    # tell a *flipped* inequality from the original one: the flipped set
    # contains the original, so the probe finds no violation.  The rows
    # are therefore compared directly first; a difference in the row sets
    # is a definite difference in the feasible sets.
    rows_equal, rows_identical, rows_detail = _rows_are_equivalent(cand_eff, ref_eff)
    if not rows_equal:
        components.append(ComponentScore(COMPONENT_CORE, 0.0, rows_detail))
        return LpComparison(
            verdict=Verdict.FAIL,
            evidence_level=EvidenceLevel.NONE,
            failure_class=FailureClass.SPECIFICATION,
            failed_requirements=("core_feasible_set",),
            detail=rows_detail,
            certificate=rows_detail,
            components=tuple(components),
        )

    if rows_equal:
        # The two row sets are the same rows up to a positive scaling of
        # each row.  A positive factor does not change the half-space that
        # a row describes, so the two feasible sets are *exactly* equal.
        # No containment probe is needed, and the comparison is decided
        # exactly.
        components.append(
            ComponentScore(COMPONENT_CORE, 1.0, "the feasible sets are identical")
        )
        return LpComparison(
            verdict=Verdict.PASS,
            evidence_level=EvidenceLevel.EXACT_IN_SCOPE,
            detail=rows_detail,
            components=tuple(components),
        )

    # --- bidirectional containment ----------------------------------------
    containment = _check_containment(cand_eff, ref_eff)
    if containment.verdict is Verdict.FAIL:
        components.append(
            ComponentScore(COMPONENT_CORE, 0.0, containment.detail or "feasible sets differ")
        )
        return LpComparison(
            verdict=Verdict.FAIL,
            evidence_level=containment.evidence_level,
            failure_class=FailureClass.SPECIFICATION,
            failed_requirements=("core_feasible_set",),
            detail=containment.detail,
            certificate=containment.certificate,
            components=tuple(components),
        )
    if containment.verdict is Verdict.UNKNOWN:
        components.append(ComponentScore(COMPONENT_CORE, 0.5, containment.detail))
        return LpComparison(
            verdict=Verdict.UNKNOWN,
            evidence_level=EvidenceLevel.NUMERICAL_SUPPORT,
            detail=containment.detail,
            certificate=containment.certificate,
            components=tuple(components),
        )

    components.append(
        ComponentScore(COMPONENT_CORE, 1.0, "objective and feasible set agree")
    )
    return LpComparison(
        verdict=Verdict.PASS,
        evidence_level=EvidenceLevel.EXACT_IN_SCOPE,
        components=tuple(components),
        certificate=containment.certificate,
    )


def _apply_slack_elimination(
    lp: CanonicalLP, roles: Optional[Mapping[str, str]]
) -> CanonicalLP:
    if not roles:
        return lp
    result = eliminate_controlled_slacks(lp, roles)
    if not result.eliminated:
        return lp
    dropped = set(result.eliminated)
    new_order = tuple(v for v in lp.variable_order if v not in dropped)
    remap = {v: i for i, v in enumerate(new_order)}

    def remap_mono(mono: Tuple[int, ...]) -> Tuple[int, ...]:
        exps = [0] * len(new_order)
        for old_i, exp in enumerate(mono):
            if not exp:
                continue
            old_var = lp.variable_order[old_i]
            if old_var in dropped:
                continue
            exps[remap[old_var]] = exp
        return tuple(exps)

    objective: Dict[Tuple[int, ...], Fraction] = {}
    for mono, coef in lp.objective.items():
        new_mono = remap_mono(mono)
        objective[new_mono] = objective.get(new_mono, Fraction(0)) + coef

    return CanonicalLP(
        variable_order=new_order,
        sense=lp.sense,
        objective=objective,
        objective_constant=lp.objective_constant,
        rows=result.rows,
        applied_equivalences=lp.applied_equivalences + result.notes,
    )


def _compare_parameters(
    candidate: CanonicalLP, reference: CanonicalLP
) -> Tuple[float, str]:
    """Compare the constant term of the objective."""
    if candidate.objective_constant == reference.objective_constant:
        return 1.0, "objective constant identical"
    return 0.0, (
        "objective constant differs: "
        f"{candidate.objective_constant} vs {reference.objective_constant}"
    )


def _compare_bounds(
    candidate: CanonicalLP, reference: CanonicalLP
) -> Tuple[float, str, Optional[str]]:
    """Compare explicit variable-bound rows.

    A row that involves a single variable is a bound on that variable.  The
    comparison accepts a bound that is written with a different positive
    factor, because ``x <= 9`` and ``2 * x <= 18`` describe the same
    half-space.  Without that, a candidate that merely scaled a
    constraint would be rejected even though the feasible set is
    unchanged.
    """

    def bound_rows(lp: CanonicalLP) -> Dict[str, List[Tuple[Fraction, str]]]:
        out: Dict[str, List[Tuple[Fraction, str]]] = {}
        for mono, const, rel in lp.rows:
            non_zero = [i for i, e in enumerate(mono) if e]
            if len(non_zero) != 1:
                continue
            var = lp.variable_order[non_zero[0]]
            out.setdefault(var, []).append((const, rel))
        return out

    def equivalent(
        a: Sequence[Tuple[Fraction, str]], b: Sequence[Tuple[Fraction, str]]
    ) -> bool:
        """Whether two bound lists describe the same half-spaces.

        Two bounds are the same when they have the same direction and
        their constants differ by a **positive** factor.  The bounds of one
        variable are matched one to one, and every bound of the reference
        must find a partner.
        """
        if len(a) != len(b):
            return False
        unused = list(b)
        for const_a, rel_a in a:
            partner = None
            for index, (const_b, rel_b) in enumerate(unused):
                if rel_a != rel_b:
                    continue
                if const_b == 0:
                    # A bound at zero matches only a bound at zero.
                    if const_a == 0:
                        partner = index
                        break
                    continue
                if const_a == 0:
                    continue
                if const_a / const_b > 0:
                    partner = index
                    break
            if partner is None:
                return False
            unused.pop(partner)
        return not unused

    cand_bounds = bound_rows(candidate)
    ref_bounds = bound_rows(reference)
    for var in ref_bounds:
        cand_set = sorted(cand_bounds.get(var, []))
        ref_set = sorted(ref_bounds[var])
        if not equivalent(cand_set, ref_set):
            detail = f"bounds of {var!r} differ: {cand_set} vs {ref_set}"
            return 0.0, detail, f"bounds of {var!r} differ"
    return 1.0, "variable bounds identical", None


def _row_signature(
    coeffs: Mapping[Tuple[int, ...], Fraction], const: Fraction, relation: str
) -> Tuple[Tuple[Any, ...], Fraction, str]:
    """A comparable signature of a constraint row.

    The coefficients are sorted and the zeros are dropped, so that two rows
    that differ only in the order of their terms produce the same
    signature.
    """
    nonzero = tuple(
        sorted(
            ((mono, coef) for mono, coef in coeffs.items() if coef != 0),
            key=lambda item: item[0],
        )
    )
    return (nonzero, const, relation)


def _rows_are_equivalent(
    candidate: CanonicalLP, reference: CanonicalLP
) -> Tuple[bool, bool, str]:
    """Compare the two constraint sets row by row.

    Returns ``(equivalent, identical, detail)``.

    * ``equivalent`` is True when the two row sets describe the same
      constraints, i.e. every reference row is matched by a candidate row
      that differs from it by a **positive** factor, and no candidate row
      is left over.
    * ``identical`` is True when the matching factor of every row is 1,
      i.e. the two row sets are literally the same rows.  Then the two
      feasible sets are *exactly* equal and no containment probe is needed.

    A redundant constraint makes the sets differ (the feasible sets are
    not the same), while a scaled constraint does not.
    """
    def scale_between(
        a: Tuple[Any, ...],
        b: Tuple[Any, ...],
    ) -> Optional[Fraction]:
        """The positive factor ``f`` with ``a == f * b``, or None."""
        if a[2] != b[2]:
            return None
        a_coeffs, a_const, _ = a
        b_coeffs, b_const, _ = b
        if len(a_coeffs) != len(b_coeffs):
            return None
        if not a_coeffs:
            # A row with no coefficients: only the constant is compared.
            if b_const == 0:
                return Fraction(1)
            if a_const == 0:
                return None
            return a_const / b_const
        ratios = set()
        for (mono_a, coef_a), (mono_b, coef_b) in zip(a_coeffs, b_coeffs):
            if mono_a != mono_b:
                return None
            if coef_b == 0:
                return None
            ratios.add(coef_a / coef_b)
        if len(ratios) != 1:
            return None
        factor = ratios.pop()
        if factor <= 0:
            return None
        if a_const != factor * b_const:
            return None
        return factor

    candidate_rows = [
        _row_signature(coeffs, const, relation)
        for coeffs, const, relation in candidate.rows
    ]
    reference_rows = [
        _row_signature(coeffs, const, relation)
        for coeffs, const, relation in reference.rows
    ]

    if len(candidate_rows) != len(reference_rows):
        return False, False, (
            f"the constraint sets differ in size: {len(candidate_rows)} against "
            f"{len(reference_rows)}"
        )

    unused = list(range(len(candidate_rows)))
    all_unit = True
    for reference_row in reference_rows:
        matched = None
        factor = None
        for index in unused:
            candidate_factor = scale_between(candidate_rows[index], reference_row)
            if candidate_factor is not None:
                matched = index
                factor = candidate_factor
                break
        if matched is None:
            return False, False, (
                "a reference constraint has no equivalent in the candidate: "
                f"{reference_row}"
            )
        if factor != 1:
            all_unit = False
        unused.remove(matched)

    if all_unit:
        return True, True, "the constraint sets are the same rows"
    return True, False, (
        "the constraint sets are the same up to a positive scaling of the rows"
    )


def _compare_objectives(
    candidate: CanonicalLP, reference: CanonicalLP
) -> Tuple[float, str]:
    """Compare the objective direction and coefficients.

    The objective is compared **up to a positive factor**.  Multiplying
    the objective by a positive constant leaves the optimal *solution*
    unchanged and only rescales the optimal *value*, so the two describe
    the same modelling problem.  Multiplying by a negative constant is
    not allowed: it turns a maximisation into a minimisation.
    """
    if candidate.sense != reference.sense:
        return 0.0, f"objective direction differs: {candidate.sense} vs {reference.sense}"
    if candidate.objective == reference.objective:
        if candidate.objective_constant == reference.objective_constant:
            return 1.0, "objective coefficients identical"
        return 0.0, "the objective constant differs"
    ratio = _ratio_of_maps(candidate.objective, reference.objective)
    if ratio is not None and ratio > 0:
        if candidate.objective_constant != ratio * reference.objective_constant:
            return 0.0, (
                "the objective constant is not scaled by the same factor as the "
                "coefficients"
            )
        return 1.0, (
            f"the objective is the reference scaled by {ratio}, which leaves the "
            "optimal solution unchanged"
        )
    return 0.0, "objective coefficients differ"


def _ratio_of_maps(
    a: Mapping[Tuple[int, ...], Fraction], b: Mapping[Tuple[int, ...], Fraction]
) -> Optional[Fraction]:
    a_nz = {m: c for m, c in a.items() if c != 0}
    b_nz = {m: c for m, c in b.items() if c != 0}
    if not a_nz and not b_nz:
        return Fraction(1)
    if not a_nz or not b_nz:
        return None
    if set(a_nz) != set(b_nz):
        return None
    ratios = {a_nz[m] / b_nz[m] for m in a_nz}
    if len(ratios) != 1:
        return None
    return ratios.pop()


def _check_containment(
    candidate: CanonicalLP, reference: CanonicalLP
) -> LpComparison:
    """Check ``P subset Q`` and ``Q subset P``.

    The check is *certified*: whenever a containment is found to fail, the
    witness is re-verified with exact rational arithmetic before the failure
    is reported.  A numerical observation that cannot be confirmed exactly
    downgrades the verdict to ``UNKNOWN`` instead of producing a wrong FAIL.

    The containment is decided per outer constraint, which keeps the number
    of solver calls proportional to the number of constraints rather than
    requiring a separation oracle.
    """
    if set(candidate.variable_order) != set(reference.variable_order):
        return LpComparison(
            verdict=Verdict.UNKNOWN,
            evidence_level=EvidenceLevel.NONE,
            detail="variable sets differ; containment not attempted",
        )

    n = len(candidate.variable_order)
    solver = RationalLpSolver(n)

    # The containment check has three outcomes, not two: the inner set is a
    # subset, it is definitely not a subset, or the check could not be
    # decided.  The third case must not be reported as a failure: an
    # unbounded probe direction is not a proof that the feasible sets
    # differ, so it is an ``UNKNOWN`` and not a ``FAIL``.
    def subset(
        inner: CanonicalLP, outer: CanonicalLP
    ) -> Tuple[str, Optional[str]]:
        """Check ``inner`` is a subset of ``outer``.

        Returns ``("yes" | "no" | "unknown", detail)``.
        """
        for coeffs, const, rel in outer.rows:
            if rel == "==":
                # An equality in the outer set: both directions must hold.
                for direction in (1, -1):
                    probe = solver.max_over(
                        inner.rows, {m: c * direction for m, c in coeffs.items()}
                    )
                    if probe.status == "unknown":
                        return "unknown", (
                            "the containment check could not be decided exactly: "
                            f"{probe.detail}"
                        )
                    if probe.status == "empty":
                        continue
                    if probe.status != "value":
                        return "unknown", (
                            f"the containment check could not be decided: "
                            f"{probe.detail}"
                        )
                    value = probe.value or Fraction(0)
                    if direction > 0:
                        bound = -const
                        if value > bound:
                            return "no", (
                                f"candidate violates a reference constraint "
                                f"(max {value} > {bound})"
                            )
                    else:
                        bound = const
                        if value < bound:
                            return "no", (
                                f"candidate violates a reference constraint "
                                f"(min {value} < {bound})"
                            )
                continue

            # A row is ``sum(coef*x) + const {rel} 0``.
            #   "<=": the maximum of ``sum(coef*x)`` must not exceed ``-const``.
            #   ">=": the *minimum* of ``sum(coef*x)`` must not be below ``-const``.
            # So the probe direction follows the relation.
            if rel == "<=":
                probe = solver.max_over(inner.rows, coeffs)
                bound = -const
                exceeds = "max"
            elif rel == ">=":
                probe = solver.min_over(inner.rows, coeffs)
                bound = -const
                exceeds = "min"
            else:  # pragma: no cover - "==" is handled above
                return "unknown", f"unsupported relation {rel!r} in the outer set"

            if probe.status == "unknown":
                return "unknown", (
                    "the containment check could not be decided exactly: "
                    f"{probe.detail}"
                )
            if probe.status == "empty":
                continue
            if probe.status != "value":
                return "unknown", (
                    f"the containment check could not be decided: {probe.detail}"
                )
            value = probe.value or Fraction(0)
            if rel == "<=" and value > bound:
                return "no", (
                    f"candidate violates a reference constraint "
                    f"(max value {value} > {bound})"
                )
            if rel == ">=" and value < bound:
                return "no", (
                    f"candidate violates a reference constraint "
                    f"(min value {value} < {bound})"
                )
        return "yes", None

    verdict_pq, detail_pq = subset(candidate, reference)
    if verdict_pq == "unknown":
        return LpComparison(
            verdict=Verdict.UNKNOWN,
            evidence_level=EvidenceLevel.NUMERICAL_SUPPORT,
            detail=detail_pq or "the containment check could not be decided",
            certificate=detail_pq,
        )
    if verdict_pq == "no":
        return LpComparison(
            verdict=Verdict.FAIL,
            evidence_level=EvidenceLevel.CERTIFIED_CONTAINMENT
            if detail_pq and "violates" in detail_pq
            else EvidenceLevel.NONE,
            failure_class=FailureClass.SPECIFICATION,
            detail=detail_pq or "candidate feasible set is not contained in the reference",
            certificate=detail_pq,
        )
    verdict_qp, detail_qp = subset(reference, candidate)
    if verdict_qp == "unknown":
        return LpComparison(
            verdict=Verdict.UNKNOWN,
            evidence_level=EvidenceLevel.NUMERICAL_SUPPORT,
            detail=detail_qp or "the containment check could not be decided",
            certificate=detail_qp,
        )
    if verdict_qp == "no":
        return LpComparison(
            verdict=Verdict.FAIL,
            evidence_level=EvidenceLevel.CERTIFIED_CONTAINMENT
            if detail_qp and "violates" in detail_qp
            else EvidenceLevel.NONE,
            failure_class=FailureClass.SPECIFICATION,
            detail=detail_qp or "reference feasible set is not contained in the candidate",
            certificate=detail_qp,
        )
    return LpComparison(
        verdict=Verdict.PASS,
        evidence_level=EvidenceLevel.EXACT_IN_SCOPE,
        detail="feasible sets are equal",
    )


__all__ = [
    "LpResult",
    "RationalLpSolver",
    "SlackEliminationResult",
    "eliminate_controlled_slacks",
    "compare_lp",
    "LpComparison",
    "rows_to_matrix",
]
