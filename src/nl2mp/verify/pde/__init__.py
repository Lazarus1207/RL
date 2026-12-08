"""PDE verifier (M10, section 7.5).

The verification unit is:

    equation/operator + field dependence + parameters + space/time domain
    + initial conditions + boundary conditions

Both supported families use a fixed residual convention:

* heat:    ``u_t - kappa * u_xx - f(x, t) = 0``
* poisson: ``-kappa * u_xx - kappa * u_yy - f(x, y) = 0``

Comparing residuals (rather than the raw left- and right-hand sides) makes the
check invariant to how the equation was written down.  Multiplying the whole
equation by a verified non-zero constant is accepted; changing the family or
dropping a term is not.

Two rules from the framework are enforced:

* "absolutely insulated" is **not** silently translated into ``u = 0``; the
  operator on the boundary is compared as written, so a normal derivative and
  a zero value are different conditions.
* A condition present with value zero differs from a missing condition, and
  both differ from a missing condition on a different boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from ...ir.normalize import CanonicalPDE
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

MultiIndex = Tuple[Tuple[str, int], ...]


@dataclass(frozen=True)
class PdeComparison:
    """The result of comparing two canonical PDE forms."""

    verdict: Verdict
    evidence_level: EvidenceLevel
    failure_class: FailureClass = FailureClass.NONE
    failed_requirements: Tuple[str, ...] = ()
    detail: str = ""
    certificate: Optional[str] = None
    components: Tuple[ComponentScore, ...] = ()


def compare_pde(
    candidate: CanonicalPDE,
    reference: CanonicalPDE,
) -> PdeComparison:
    """Compare a candidate PDE against a reference PDE."""
    components: List[ComponentScore] = []

    # --- declarations: field and coordinates ------------------------------
    if candidate.field_id == reference.field_id:
        components.append(ComponentScore(COMPONENT_DECL, 1.0, "field identical"))
    elif set(candidate.spatial_coordinates) == set(reference.spatial_coordinates):
        components.append(
            ComponentScore(
                COMPONENT_DECL, 0.5, "spatial coordinates match up to renaming"
            )
        )
    else:
        detail = (
            f"spatial coordinates differ: {sorted(candidate.spatial_coordinates)} "
            f"vs {sorted(reference.spatial_coordinates)}"
        )
        components.append(ComponentScore(COMPONENT_DECL, 0.0, detail))
        return PdeComparison(
            verdict=Verdict.FAIL,
            evidence_level=EvidenceLevel.NONE,
            failure_class=FailureClass.SPECIFICATION,
            failed_requirements=("decl_geometry",),
            detail=detail,
            components=tuple(components),
        )

    # --- parameters --------------------------------------------------------
    param_score, param_detail = _compare_parameters(
        candidate.parameters, reference.parameters
    )
    components.append(ComponentScore(COMPONENT_PARAM, param_score, param_detail))

    # --- core: the operator and the source --------------------------------
    core_score, core_detail, core_fail = _compare_residual(candidate, reference)
    components.append(ComponentScore(COMPONENT_CORE, core_score, core_detail))
    if core_fail:
        return PdeComparison(
            verdict=Verdict.FAIL,
            evidence_level=EvidenceLevel.NONE,
            failure_class=FailureClass.SPECIFICATION,
            failed_requirements=("core_operator",),
            detail=core_detail,
            components=tuple(components),
        )

    # --- conditions: domain, initial and boundary conditions --------------
    cond_score, cond_detail, cond_fail = _compare_conditions(candidate, reference)
    components.append(ComponentScore(COMPONENT_COND, cond_score, cond_detail))
    if cond_fail:
        return PdeComparison(
            verdict=Verdict.FAIL,
            evidence_level=EvidenceLevel.NONE,
            failure_class=FailureClass.SPECIFICATION,
            failed_requirements=("cond_conditions",),
            detail=cond_detail,
            components=tuple(components),
        )

    return PdeComparison(
        verdict=Verdict.PASS,
        evidence_level=EvidenceLevel.EXACT_IN_SCOPE,
        components=tuple(components),
    )


def _compare_parameters(
    candidate: Mapping[str, Fraction], reference: Mapping[str, Fraction]
) -> Tuple[float, str]:
    shared = set(candidate) & set(reference)
    mismatched = sorted(k for k in shared if candidate[k] != reference[k])
    if mismatched:
        details = ", ".join(
            f"{k}: {candidate[k]} vs {reference[k]}" for k in mismatched
        )
        return 0.0, f"parameter values differ ({details})"
    return 1.0, "shared parameter values identical"


def _compare_residual(
    candidate: CanonicalPDE, reference: CanonicalPDE
) -> Tuple[float, str, bool]:
    """Compare the differential operator and the source term.

    The residual may differ by a non-zero constant factor (the equation may be
    multiplied by a constant), but the *pattern* of derivative terms and the
    source term must match.
    """
    cand_res = {k: v for k, v in candidate.residual.items() if v != 0}
    ref_res = {k: v for k, v in reference.residual.items() if v != 0}

    if set(cand_res) != set(ref_res):
        missing = sorted(set(ref_res) - set(cand_res))
        extra = sorted(set(cand_res) - set(ref_res))
        detail = (
            "the differential operator differs: "
            f"missing derivative terms {missing}, extra {extra}"
        )
        return 0.0, detail, True

    ratios = {cand_res[k] / ref_res[k] for k in ref_res}
    if len(ratios) != 1:
        detail = "the differential operator coefficients are not a common rescaling"
        return 0.0, detail, True
    factor = ratios.pop()
    if factor == 0:
        detail = "the differential operator collapsed to zero"
        return 0.0, detail, True

    # The source term must scale by the same factor.
    if not candidate.source and not reference.source:
        return 1.0, "operator and source identical", False
    if set(candidate.source) != set(reference.source):
        detail = "the source term differs"
        return 0.0, detail, True
    for mono, ref_coef in reference.source.items():
        cand_coef = candidate.source[mono]
        if cand_coef != ref_coef * factor:
            detail = (
                f"the source term differs (coefficient {cand_coef} vs {ref_coef})"
            )
            return 0.0, detail, True
    return 1.0, "operator and source identical", False


def _compare_conditions(
    candidate: CanonicalPDE, reference: CanonicalPDE
) -> Tuple[float, str, bool]:
    """Compare domain sizes, initial and boundary conditions."""
    # --- domain lengths ---------------------------------------------------
    for coord, ref_len in reference.domain_lengths.items():
        cand_len = candidate.domain_lengths.get(coord)
        if cand_len is None:
            detail = f"the length of {coord!r} is missing"
            return 0.0, detail, True
        if cand_len != ref_len:
            detail = f"the length of {coord!r} differs: {cand_len} vs {ref_len}"
            return 0.0, detail, True

    if candidate.time_interval != reference.time_interval:
        detail = (
            f"the time interval differs: {candidate.time_interval} vs "
            f"{reference.time_interval}"
        )
        return 0.0, detail, True

    # --- initial conditions -----------------------------------------------
    cand_init = _group_conditions(candidate.initial_conditions)
    ref_init = _group_conditions(reference.initial_conditions)
    if set(cand_init) != set(ref_init):
        missing = sorted(set(ref_init) - set(cand_init))
        extra = sorted(set(cand_init) - set(ref_init))
        detail = f"initial conditions differ: missing {missing}, extra {extra}"
        return 0.0, detail, True
    for key, ref_value in ref_init.items():
        if cand_init[key] != ref_value:
            detail = (
                f"initial condition {key} differs: {cand_init[key]} vs {ref_value}"
            )
            return 0.0, detail, True

    # --- boundary conditions ----------------------------------------------
    cand_bc = _group_conditions(candidate.boundary_conditions)
    ref_bc = _group_conditions(reference.boundary_conditions)
    if set(cand_bc) != set(ref_bc):
        missing = sorted(set(ref_bc) - set(cand_bc))
        extra = sorted(set(cand_bc) - set(ref_bc))
        detail = f"boundary conditions differ: missing {missing}, extra {extra}"
        return 0.0, detail, True
    for key, ref_value in ref_bc.items():
        if cand_bc[key] != ref_value:
            detail = (
                f"boundary condition {key} differs: {cand_bc[key]} vs {ref_value}"
            )
            return 0.0, detail, True

    return 1.0, "domain, initial and boundary conditions identical", False


def _group_conditions(
    conditions: Sequence[Tuple[str, MultiIndex, Fraction]],
) -> Dict[Tuple[str, MultiIndex], Fraction]:
    """Group conditions into a lookup keyed by (boundary/field, multi-index)."""
    out: Dict[Tuple[str, MultiIndex], Fraction] = {}
    for identifier, orders, value in conditions:
        out[(identifier, orders)] = value
    return out


def normal_derivative_sign(boundary_id: str) -> Fraction:
    """The sign relating the outward normal derivative to the coordinate one.

    On the lower side of a coordinate the outward normal points in the
    negative coordinate direction, so ``d/dn = -d/dx``.  On the upper side
    ``d/dn = +d/dx``.
    """
    if boundary_id.endswith("_lower"):
        return Fraction(-1)
    return Fraction(1)


__all__ = [
    "PdeComparison",
    "compare_pde",
    "normal_derivative_sign",
]
