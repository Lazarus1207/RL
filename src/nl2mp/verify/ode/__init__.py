"""ODE verifier (M09, section 7.4).

The first version compares the *dynamics specification* in the original
state coordinates:

    y' = f(t, y; theta),   y(t0) = y0,   t in [t0, T]

Each right-hand side is expanded into an exact rational polynomial and
compared coefficient by coefficient.  This is an exact check, not a numerical
one.

Two behaviours from the framework are worth stating explicitly:

* ``y' = 0`` and ``y' = y`` are **not** equivalent even when ``y(0) = 0``
  gives the same zero trajectory.  The comparison is on the vector field, not
  on a trajectory.
* The implicit form ``y(y' - 1) = 0`` is **rejected**, because dividing by a
  possibly-zero factor is not sound.  The explicit ODE protocol refuses such
  representations instead of guessing a branch.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Mapping, Optional, Tuple

from ...ir.ast import Derivative, Field, Symbol, expr_nodes
from ...ir.normalize import CanonicalODE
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


@dataclass(frozen=True)
class OdeComparison:
    """The result of comparing two canonical ODE forms."""

    verdict: Verdict
    evidence_level: EvidenceLevel
    failure_class: FailureClass = FailureClass.NONE
    failed_requirements: Tuple[str, ...] = ()
    detail: str = ""
    certificate: Optional[str] = None
    components: Tuple[ComponentScore, ...] = ()


def compare_ode(
    candidate: CanonicalODE,
    reference: CanonicalODE,
    *,
    candidate_parameters: Optional[Mapping[str, Fraction]] = None,
    reference_parameters: Optional[Mapping[str, Fraction]] = None,
) -> OdeComparison:
    """Compare a candidate ODE against a reference ODE.

    The check order follows section 7.2: declarations, parameters, core
    relations (the vector field), conditions (initial data and time domain).
    """
    components: List[ComponentScore] = []

    # --- declarations -----------------------------------------------------
    if candidate.state_order == reference.state_order:
        components.append(
            ComponentScore(COMPONENT_DECL, 1.0, "state variables identical")
        )
    elif set(candidate.state_order) == set(reference.state_order):
        components.append(
            ComponentScore(COMPONENT_DECL, 0.5, "state variables match up to ordering")
        )
    else:
        detail = (
            f"state variables differ: {sorted(candidate.state_order)} vs "
            f"{sorted(reference.state_order)}"
        )
        components.append(ComponentScore(COMPONENT_DECL, 0.0, detail))
        return OdeComparison(
            verdict=Verdict.FAIL,
            evidence_level=EvidenceLevel.NONE,
            failure_class=FailureClass.SPECIFICATION,
            failed_requirements=("decl_states",),
            detail=detail,
            components=tuple(components),
        )

    if (candidate.time_variable is None) != (reference.time_variable is None):
        detail = "one model declares a time variable and the other does not"
        components.append(ComponentScore(COMPONENT_DECL, 0.0, detail))
        return OdeComparison(
            verdict=Verdict.FAIL,
            evidence_level=EvidenceLevel.NONE,
            failure_class=FailureClass.SPECIFICATION,
            failed_requirements=("decl_time",),
            detail=detail,
            components=tuple(components),
        )

    # --- parameters -------------------------------------------------------
    param_score, param_detail = _compare_parameters(
        candidate.parameters, reference.parameters
    )
    components.append(ComponentScore(COMPONENT_PARAM, param_score, param_detail))

    # --- core: the vector field -------------------------------------------
    core_score, core_detail, core_fail = _compare_vector_field(candidate, reference)
    components.append(ComponentScore(COMPONENT_CORE, core_score, core_detail))
    if core_fail:
        return OdeComparison(
            verdict=Verdict.FAIL,
            evidence_level=EvidenceLevel.NONE,
            failure_class=FailureClass.SPECIFICATION,
            failed_requirements=("core_vector_field",),
            detail=core_detail,
            components=tuple(components),
        )

    # --- conditions: initial data and time domain -------------------------
    cond_score, cond_detail, cond_fail = _compare_conditions(candidate, reference)
    components.append(ComponentScore(COMPONENT_COND, cond_score, cond_detail))
    if cond_fail:
        return OdeComparison(
            verdict=Verdict.FAIL,
            evidence_level=EvidenceLevel.NONE,
            failure_class=FailureClass.SPECIFICATION,
            failed_requirements=("cond_initial",),
            detail=cond_detail,
            components=tuple(components),
        )

    return OdeComparison(
        verdict=Verdict.PASS,
        evidence_level=EvidenceLevel.EXACT_IN_SCOPE,
        components=tuple(components),
    )


def _compare_parameters(
    candidate: Mapping[str, Fraction], reference: Mapping[str, Fraction]
) -> Tuple[float, str]:
    """Compare the declared parameter values.

    Parameters that appear in both must agree exactly.  A parameter present
    only on one side is tolerated *when* the resulting vector field is
    identical, because section 5.3 allows a dimensioned inline constant
    instead of a named parameter.  The parameter component only reports a
    mismatch when a shared parameter has a different value.
    """
    shared = set(candidate) & set(reference)
    mismatched = sorted(k for k in shared if candidate[k] != reference[k])
    if mismatched:
        details = ", ".join(
            f"{k}: {candidate[k]} vs {reference[k]}" for k in mismatched
        )
        return 0.0, f"parameter values differ ({details})"
    only_cand = sorted(set(candidate) - set(reference))
    only_ref = sorted(set(reference) - set(candidate))
    if only_cand and only_ref:
        return 1.0, (
            "shared parameters agree; names differ "
            f"(candidate-only: {only_cand}, reference-only: {only_ref})"
        )
    if only_cand or only_ref:
        return 1.0, (
            "shared parameters agree; extra named parameter(s) present "
            f"(candidate-only: {only_cand}, reference-only: {only_ref})"
        )
    return 1.0, "all parameter values identical"


def _compare_vector_field(
    candidate: CanonicalODE, reference: CanonicalODE
) -> Tuple[float, str, bool]:
    """Compare the right-hand sides component by component."""
    if set(candidate.polynomials) != set(reference.polynomials):
        missing = sorted(set(reference.polynomials) - set(candidate.polynomials))
        extra = sorted(set(candidate.polynomials) - set(reference.polynomials))
        detail = (
            f"right-hand sides differ: missing {missing}, extra {extra}"
        )
        return 0.0, detail, True

    for state in reference.polynomials:
        cand_poly = candidate.polynomials[state]
        ref_poly = reference.polynomials[state]
        if cand_poly != ref_poly:
            detail = (
                f"right-hand side of {state!r} differs: "
                f"{_render(cand_poly, candidate.variables)} vs "
                f"{_render(ref_poly, reference.variables)}"
            )
            return 0.0, detail, True
    return 1.0, "vector field identical", False


def _compare_conditions(
    candidate: CanonicalODE, reference: CanonicalODE
) -> Tuple[float, str, bool]:
    """Compare initial conditions and the time domain."""
    if set(candidate.initial_conditions) != set(reference.initial_conditions):
        missing = sorted(
            set(reference.initial_conditions) - set(candidate.initial_conditions)
        )
        extra = sorted(set(candidate.initial_conditions) - set(reference.initial_conditions))
        detail = f"initial conditions differ: missing {missing}, extra {extra}"
        return 0.0, detail, True

    for state, ref_value in reference.initial_conditions.items():
        cand_value = candidate.initial_conditions[state]
        if cand_value != ref_value:
            detail = (
                f"initial value of {state!r} differs: {cand_value} vs {ref_value}"
            )
            return 0.0, detail, True

    if candidate.initial_time != reference.initial_time:
        detail = (
            "initial time differs: "
            f"{candidate.initial_time} vs {reference.initial_time}"
        )
        return 0.0, detail, True

    if candidate.time_interval != reference.time_interval:
        detail = (
            f"time interval differs: {candidate.time_interval} vs "
            f"{reference.time_interval}"
        )
        return 0.0, detail, True

    return 1.0, "initial conditions and time domain identical", False


def _render(
    poly: Mapping[Tuple[int, ...], Fraction], variables: Tuple[str, ...]
) -> str:
    """Render a polynomial deterministically for report messages."""
    from ...ir.ast import poly_to_str

    return poly_to_str(poly, list(variables))


def check_explicit_form(equations) -> Optional[str]:
    """Check that every equation is explicitly of the form ``d(state)/dt = rhs``.

    Returns an error description when an equation uses an implicit form such as
    ``y(y' - 1) = 0``, or when a derivative is taken with respect to something
    other than the time variable.
    """
    for eq in equations:
        derivatives = [n for n in expr_nodes(eq.lhs) if isinstance(n, Derivative)]
        if not derivatives:
            return "equation left-hand side contains no derivative"
        if len(derivatives) > 1:
            return "equation left-hand side contains more than one derivative term"
        derivative = derivatives[0]
        orders = set(derivative.orders.values())
        if orders != {1}:
            return f"derivative order {sorted(orders)} is not first order"
        if len(derivative.orders) != 1:
            return "derivative is taken with respect to more than one variable"
        # A product of the state with a derivative is the implicit form that
        # the framework explicitly refuses.
        for node in expr_nodes(eq.lhs):
            if isinstance(node, (Symbol, Field)) and node.id != derivative.field_id:
                return (
                    "the left-hand side mixes the state with its derivative, "
                    "which is an implicit form outside the first version"
                )
        for node in expr_nodes(eq.rhs):
            if isinstance(node, Derivative):
                return "the right-hand side contains a derivative"
    return None


__all__ = [
    "OdeComparison",
    "compare_ode",
    "check_explicit_form",
]
