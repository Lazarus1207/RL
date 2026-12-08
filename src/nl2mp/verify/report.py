"""Verification report structures (section 7.1 / 7.7).

The report is the contract between the verifiers and the reward adapter.  It
must distinguish four verdicts:

``PASS``      exact or certified evidence that the candidate matches the
              reference specification.
``FAIL``      a definite protocol error, a definite requirement violation, or a
              checked counterexample.
``UNKNOWN``  the candidate is legal but equivalence could not be decided.
``ERROR``     the verifier itself failed (infrastructure, timeout, ...).

``UNKNOWN`` and ``ERROR`` must never be turned into a mathematical error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..specs.registry import (
    COMPILER_VERSION,
    NORMALIZER_VERSION,
    SCHEMA_VERSION,
    VERIFIER_VERSION,
)


class Verdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"
    ERROR = "ERROR"


class FailureClass(str, Enum):
    NONE = "NONE"
    PROTOCOL = "PROTOCOL"
    SPECIFICATION = "SPECIFICATION"


class EvidenceLevel(str, Enum):
    """How strong the evidence for a PASS is.

    The main metric only accepts ``EXACT_IN_SCOPE`` and
    ``CERTIFIED_CONTAINMENT``.  ``NUMERICAL_SUPPORT`` is reported separately
    and is never silently promoted to PASS.
    """

    EXACT_IN_SCOPE = "EXACT_IN_SCOPE"
    CERTIFIED_CONTAINMENT = "CERTIFIED_CONTAINMENT"
    NUMERICAL_SUPPORT = "NUMERICAL_SUPPORT"
    NONE = "NONE"


#: Evidence levels that are accepted for a PASS verdict.
PASS_ACCEPTED_EVIDENCE = frozenset(
    {EvidenceLevel.EXACT_IN_SCOPE, EvidenceLevel.CERTIFIED_CONTAINMENT}
)


#: The four rewardable components of section 8.1.
COMPONENT_DECL = "declarations"
COMPONENT_CORE = "core_relations"
COMPONENT_COND = "conditions"
COMPONENT_PARAM = "parameter_domain"
ALL_COMPONENTS = (COMPONENT_DECL, COMPONENT_CORE, COMPONENT_COND, COMPONENT_PARAM)


@dataclass(frozen=True)
class ComponentScore:
    """One auditable sub-score in ``[0, 1]``."""

    name: str
    score: float
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "score": round(float(self.score), 6), "detail": self.detail}


@dataclass(frozen=True)
class VerificationReport:
    """The full verification result for one candidate."""

    problem_id: str
    candidate_id: str
    task_id: str
    verdict: Verdict
    failure_class: FailureClass = FailureClass.NONE
    evidence_level: EvidenceLevel = EvidenceLevel.NONE
    components: Tuple[ComponentScore, ...] = ()
    failed_requirement_ids: Tuple[str, ...] = ()
    counterexample_or_certificate: Optional[str] = None
    applied_equivalences: Tuple[str, ...] = ()
    unsupported_features: Tuple[str, ...] = ()
    error_detail: Optional[str] = None
    unknown_reason: Optional[str] = None
    runtime_ms: float = 0.0
    schema_version: str = SCHEMA_VERSION
    verifier_version: str = VERIFIER_VERSION
    normalizer_version: str = NORMALIZER_VERSION
    compiler_version: str = COMPILER_VERSION

    # --- helpers ----------------------------------------------------------

    @property
    def is_pass(self) -> bool:
        return self.verdict is Verdict.PASS

    @property
    def is_definite_fail(self) -> bool:
        return self.verdict is Verdict.FAIL

    @property
    def is_unresolved(self) -> bool:
        """True for UNKNOWN and ERROR, i.e. states that must not be scored."""
        return self.verdict in (Verdict.UNKNOWN, Verdict.ERROR)

    def component(self, name: str) -> Optional[ComponentScore]:
        for comp in self.components:
            if comp.name == name:
                return comp
        return None

    def component_scores(self) -> Dict[str, float]:
        return {c.name: c.score for c in self.components}

    def with_verdict(
        self,
        verdict: Verdict,
        *,
        failure_class: Optional[FailureClass] = None,
        evidence_level: Optional[EvidenceLevel] = None,
        unknown_reason: Optional[str] = None,
        error_detail: Optional[str] = None,
        failed_requirement_ids: Optional[Sequence[str]] = None,
        counterexample_or_certificate: Optional[str] = None,
    ) -> "VerificationReport":
        """Return a copy with the verdict-related fields replaced."""
        return VerificationReport(
            problem_id=self.problem_id,
            candidate_id=self.candidate_id,
            task_id=self.task_id,
            verdict=verdict,
            failure_class=failure_class or self.failure_class,
            evidence_level=evidence_level or self.evidence_level,
            components=self.components,
            failed_requirement_ids=tuple(
                failed_requirement_ids
                if failed_requirement_ids is not None
                else self.failed_requirement_ids
            ),
            counterexample_or_certificate=(
                counterexample_or_certificate
                if counterexample_or_certificate is not None
                else self.counterexample_or_certificate
            ),
            applied_equivalences=self.applied_equivalences,
            unsupported_features=self.unsupported_features,
            error_detail=error_detail if error_detail is not None else self.error_detail,
            unknown_reason=(
                unknown_reason if unknown_reason is not None else self.unknown_reason
            ),
            runtime_ms=self.runtime_ms,
            schema_version=self.schema_version,
            verifier_version=self.verifier_version,
            normalizer_version=self.normalizer_version,
            compiler_version=self.compiler_version,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "candidate_id": self.candidate_id,
            "task_id": self.task_id,
            "verdict": self.verdict.value,
            "failure_class": self.failure_class.value,
            "evidence_level": self.evidence_level.value,
            "components": [c.to_dict() for c in self.components],
            "failed_requirement_ids": list(self.failed_requirement_ids),
            "counterexample_or_certificate": self.counterexample_or_certificate,
            "applied_equivalences": list(self.applied_equivalences),
            "unsupported_features": list(self.unsupported_features),
            "error_detail": self.error_detail,
            "unknown_reason": self.unknown_reason,
            "runtime_ms": round(self.runtime_ms, 3),
            "schema_version": self.schema_version,
            "verifier_version": self.verifier_version,
            "normalizer_version": self.normalizer_version,
            "compiler_version": self.compiler_version,
        }


def make_report(
    problem_id: str,
    candidate_id: str,
    task_id: str,
    verdict: Verdict,
    **kwargs: Any,
) -> VerificationReport:
    """Convenience constructor for a report."""
    return VerificationReport(
        problem_id=problem_id,
        candidate_id=candidate_id,
        task_id=task_id,
        verdict=verdict,
        **kwargs,
    )


__all__ = [
    "Verdict",
    "FailureClass",
    "EvidenceLevel",
    "PASS_ACCEPTED_EVIDENCE",
    "COMPONENT_DECL",
    "COMPONENT_CORE",
    "COMPONENT_COND",
    "COMPONENT_PARAM",
    "ALL_COMPONENTS",
    "ComponentScore",
    "VerificationReport",
    "make_report",
]
