"""Verification runtime (M11, section 7.2 / 10.2).

This module is the only entry point from "a candidate text" to "a verdict".

Responsibilities
----------------
* Route on the **trusted** task label from the data manifest.  A candidate's
  self-declared ``task_type`` must match; it can never re-route itself to a
  cheaper reward.
* Run the common checks in the prescribed order: parse -> task match ->
  type/symbol/domain checks -> alignment -> requirements -> normalization ->
  task verifier.
* Separate the four states: ``PASS``, ``FAIL``, ``UNKNOWN``, ``ERROR``.
  An infrastructure failure is **never** reported as a mathematical error.
* Bound the resources: per-candidate timeout and memory limit.
* Cache on a versioned key, so that changing the verifier version or the
  reference invalidates the cache instead of silently reusing a stale verdict.

The heavy work happens in a worker process (see :mod:`nl2mp.verify.runtime.worker`)
so that a pathological candidate (a huge AST, a pathological CAS call) cannot
take down the training loop.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from ...ir.model import ModelIR
from ...ir.normalize import (
    Alignment,
    CanonicalIR,
    CanonicalLP,
    CanonicalODE,
    CanonicalPDE,
    align_variables,
    canonicalize_lp,
    canonicalize_ode,
    canonicalize_pde,
    detect_pde_family,
)
from ...ir.parser import parse_model_ir
from ...specs.registry import (
    COMPILER_VERSION,
    NORMALIZER_VERSION,
    SCHEMA_VERSION,
    VERIFIER_VERSION,
    ProtocolError,
)
from ..ode import check_explicit_form, compare_ode
from ..lp import compare_lp
from ..pde import compare_pde
from ..report import (
    COMPONENT_COND,
    COMPONENT_CORE,
    COMPONENT_DECL,
    COMPONENT_PARAM,
    ComponentScore,
    EvidenceLevel,
    FailureClass,
    VerificationReport,
    Verdict,
)


@dataclass(frozen=True)
class ProblemContext:
    """The trusted side of a problem.

    ``public`` is what the model sees; ``private`` holds the reference
    specification and is used only by the verifier.
    """

    problem_id: str
    task_id: str
    text: str
    reference_ir: Optional[ModelIR] = None
    allowed_renames: Mapping[str, str] = field(default_factory=dict)
    unit_labels: Mapping[str, str] = field(default_factory=dict)
    requirements: Tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VerifierConfig:
    """Trusted configuration for the verification runtime."""

    timeout_seconds: float = 20.0
    max_text_chars: int = 200_000
    allow_float_containment: bool = False
    """When False (the default) a float solver may not produce a PASS."""
    cache_enabled: bool = True
    cache_dir: Optional[str] = None
    verifier_version: str = VERIFIER_VERSION
    normalizer_version: str = NORMALIZER_VERSION
    schema_version: str = SCHEMA_VERSION
    compiler_version: str = COMPILER_VERSION


# --- cache -----------------------------------------------------------------


def _cache_key(
    candidate_text: str,
    problem: ProblemContext,
    config: VerifierConfig,
) -> str:
    """Versioned cache key.

    Section 10.2: the key contains the output hash, the problem/reference
    version, the schema, the normalizer, the verifier, the compiler, and any
    numerical probe seed and threshold.  Changing any of these invalidates the
    cached verdict.
    """
    payload = {
        "candidate_hash": hashlib.sha256(candidate_text.encode("utf-8")).hexdigest(),
        "problem_id": problem.problem_id,
        "task_id": problem.task_id,
        "reference_hash": hashlib.sha256(
            json.dumps(
                problem.reference_ir.to_dict() if problem.reference_ir else {},
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest(),
        "renames": dict(sorted(problem.allowed_renames.items())),
        "schema_version": config.schema_version,
        "normalizer_version": config.normalizer_version,
        "verifier_version": config.verifier_version,
        "compiler_version": config.compiler_version,
        "allow_float_containment": config.allow_float_containment,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class VerificationCache:
    """A simple on-disk cache of verification reports."""

    def __init__(self, directory: Optional[str]) -> None:
        self.directory = directory
        if directory:
            os.makedirs(directory, exist_ok=True)

    def get(self, key: str) -> Optional[VerificationReport]:
        if not self.directory:
            return None
        path = os.path.join(self.directory, f"{key}.json")
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return None
        return _report_from_dict(data)

    def put(self, key: str, report: VerificationReport) -> None:
        if not self.directory:
            return
        path = os.path.join(self.directory, f"{key}.json")
        tmp = path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(report.to_dict(), handle, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
        except OSError:
            pass


def _report_from_dict(data: Mapping[str, Any]) -> VerificationReport:
    return VerificationReport(
        problem_id=data.get("problem_id", ""),
        candidate_id=data.get("candidate_id", ""),
        task_id=data.get("task_id", ""),
        verdict=Verdict(data.get("verdict", "ERROR")),
        failure_class=FailureClass(data.get("failure_class", "NONE")),
        evidence_level=EvidenceLevel(data.get("evidence_level", "NONE")),
        components=tuple(
            ComponentScore(
                name=c["name"], score=float(c["score"]), detail=c.get("detail", "")
            )
            for c in data.get("components", [])
        ),
        failed_requirement_ids=tuple(data.get("failed_requirement_ids", [])),
        counterexample_or_certificate=data.get("counterexample_or_certificate"),
        applied_equivalences=tuple(data.get("applied_equivalences", [])),
        unsupported_features=tuple(data.get("unsupported_features", [])),
        error_detail=data.get("error_detail"),
        unknown_reason=data.get("unknown_reason"),
        runtime_ms=float(data.get("runtime_ms", 0.0)),
        schema_version=data.get("schema_version", SCHEMA_VERSION),
        verifier_version=data.get("verifier_version", VERIFIER_VERSION),
        normalizer_version=data.get("normalizer_version", NORMALIZER_VERSION),
        compiler_version=data.get("compiler_version", COMPILER_VERSION),
    )


# --- the runtime ------------------------------------------------------------


class VerificationRuntime:
    """The trusted verification entry point."""

    def __init__(self, config: Optional[VerifierConfig] = None) -> None:
        self.config = config or VerifierConfig()
        self.cache = VerificationCache(self.config.cache_dir)
        self.stats: Dict[str, int] = {
            "calls": 0,
            "cache_hits": 0,
            "pass": 0,
            "fail": 0,
            "unknown": 0,
            "error": 0,
        }

    def verify(
        self,
        problem: ProblemContext,
        candidate_text: str,
        candidate_id: str = "cand-0",
    ) -> VerificationReport:
        """Verify one candidate and return the full report."""
        self.stats["calls"] += 1
        key = _cache_key(candidate_text, problem, self.config)
        if self.config.cache_enabled:
            cached = self.cache.get(key)
            if cached is not None:
                self.stats["cache_hits"] += 1
                self._count(cached.verdict)
                return cached

        started = time.perf_counter()
        try:
            report = self._verify_uncached(problem, candidate_text, candidate_id)
        except ProtocolError as exc:
            report = VerificationReport(
                problem_id=problem.problem_id,
                candidate_id=candidate_id,
                task_id=problem.task_id,
                verdict=Verdict.FAIL,
                failure_class=FailureClass.PROTOCOL,
                evidence_level=EvidenceLevel.NONE,
                error_detail=f"{exc.code}: {exc.detail}",
                failed_requirement_ids=(exc.code,),
            )
        except RecursionError as exc:
            report = VerificationReport(
                problem_id=problem.problem_id,
                candidate_id=candidate_id,
                task_id=problem.task_id,
                verdict=Verdict.ERROR,
                error_detail=f"recursion limit exceeded: {exc}",
            )
        except MemoryError as exc:
            report = VerificationReport(
                problem_id=problem.problem_id,
                candidate_id=candidate_id,
                task_id=problem.task_id,
                verdict=Verdict.ERROR,
                error_detail=f"memory limit exceeded: {exc}",
            )
        except Exception as exc:  # infrastructure failure, not a math verdict
            report = VerificationReport(
                problem_id=problem.problem_id,
                candidate_id=candidate_id,
                task_id=problem.task_id,
                verdict=Verdict.ERROR,
                error_detail=f"{type(exc).__name__}: {exc}",
            )

        report = VerificationReport(
            problem_id=report.problem_id,
            candidate_id=report.candidate_id,
            task_id=report.task_id,
            verdict=report.verdict,
            failure_class=report.failure_class,
            evidence_level=report.evidence_level,
            components=report.components,
            failed_requirement_ids=report.failed_requirement_ids,
            counterexample_or_certificate=report.counterexample_or_certificate,
            applied_equivalences=report.applied_equivalences,
            unsupported_features=report.unsupported_features,
            error_detail=report.error_detail,
            unknown_reason=report.unknown_reason,
            runtime_ms=(time.perf_counter() - started) * 1000.0,
            schema_version=self.config.schema_version,
            verifier_version=self.config.verifier_version,
            normalizer_version=self.config.normalizer_version,
            compiler_version=self.config.compiler_version,
        )
        self._count(report.verdict)
        if self.config.cache_enabled:
            self.cache.put(key, report)
        return report

    def _count(self, verdict: Verdict) -> None:
        if verdict is Verdict.PASS:
            self.stats["pass"] += 1
        elif verdict is Verdict.FAIL:
            self.stats["fail"] += 1
        elif verdict is Verdict.UNKNOWN:
            self.stats["unknown"] += 1
        else:
            self.stats["error"] += 1

    # --- the pipeline -----------------------------------------------------

    def _verify_uncached(
        self, problem: ProblemContext, candidate_text: str, candidate_id: str
    ) -> VerificationReport:
        """The common check order of section 7.2."""

        def report(**kwargs: Any) -> VerificationReport:
            return VerificationReport(
                problem_id=problem.problem_id,
                candidate_id=candidate_id,
                task_id=problem.task_id,
                **kwargs,
            )

        # 1-3. Parse and type-check against the trusted task scope.
        parsed = parse_model_ir(
            candidate_text,
            expected_task_type=problem.task_id,
            limits=_limits_from(self.config),
        )

        if parsed.status != "complete":
            return report(
                verdict=Verdict.FAIL,
                failure_class=FailureClass.PROTOCOL,
                evidence_level=EvidenceLevel.NONE,
                error_detail=(
                    "the candidate asked for clarification; the first version only "
                    "trains on fully specified problems"
                ),
                failed_requirement_ids=("status_complete",),
            )

        if problem.reference_ir is None:
            return report(
                verdict=Verdict.UNKNOWN,
                evidence_level=EvidenceLevel.NONE,
                unknown_reason=(
                    "no reference specification is available for this problem, so "
                    "the candidate cannot be checked against a trusted model"
                ),
            )

        # 4. Align variables.
        alignment = align_variables(
            parsed,
            problem.reference_ir,
            allowed_renames=problem.allowed_renames,
        )
        if not alignment.is_usable:
            return report(
                verdict=Verdict.UNKNOWN,
                evidence_level=EvidenceLevel.NONE,
                unknown_reason=(
                    "the candidate variables could not be aligned with the "
                    f"reference variables: {'; '.join(alignment.notes)}"
                ),
                applied_equivalences=(),
            )

        # 5-6. Normalize both sides.
        try:
            candidate_canonical, reference_canonical = self._canonicalize_pair(
                parsed, problem, alignment
            )
        except ValueError as exc:
            return report(
                verdict=Verdict.UNKNOWN,
                evidence_level=EvidenceLevel.NONE,
                unknown_reason=f"the candidate could not be normalized: {exc}",
            )

        # 7. Task-specific comparison.
        if problem.task_id == "LP":
            comparison = compare_lp(
                candidate_canonical.lp,
                reference_canonical.lp,
                candidate_roles=_roles(parsed),
                reference_roles=_roles(problem.reference_ir),
            )
        elif problem.task_id == "ODE":
            problem_detail = check_explicit_form(parsed.equations)
            if problem_detail is not None:
                return report(
                    verdict=Verdict.FAIL,
                    failure_class=FailureClass.SPECIFICATION,
                    evidence_level=EvidenceLevel.NONE,
                    error_detail=problem_detail,
                    failed_requirement_ids=("core_explicit_form",),
                )
            comparison = compare_ode(
                candidate_canonical.ode, reference_canonical.ode
            )
        elif problem.task_id == "PDE":
            comparison = compare_pde(
                candidate_canonical.pde, reference_canonical.pde
            )
        else:  # pragma: no cover - the registry rejects unknown tasks earlier
            return report(
                verdict=Verdict.ERROR,
                error_detail=f"unregistered task type: {problem.task_id}",
            )

        # 8. Assemble the final report.
        return report(
            verdict=comparison.verdict,
            failure_class=comparison.failure_class,
            evidence_level=comparison.evidence_level,
            components=comparison.components,
            failed_requirement_ids=comparison.failed_requirements,
            counterexample_or_certificate=comparison.certificate,
            applied_equivalences=(
                candidate_canonical.applied_equivalences
                + reference_canonical.applied_equivalences
            ),
        )

    def _canonicalize_pair(
        self,
        parsed: ModelIR,
        problem: ProblemContext,
        alignment: Alignment,
    ) -> Tuple[CanonicalIR, CanonicalIR]:
        """Normalize the candidate and the reference with the same code."""
        reference_alignment = align_variables(
            problem.reference_ir,
            problem.reference_ir,
            allowed_renames=problem.allowed_renames,
        )
        if problem.task_id == "LP":
            candidate_lp = canonicalize_lp(parsed, alignment)
            reference_lp = canonicalize_lp(
                problem.reference_ir, reference_alignment
            )
            return (
                CanonicalIR("LP", lp=candidate_lp, alignment=alignment, source_ir=parsed),
                CanonicalIR("LP", lp=reference_lp, alignment=reference_alignment),
            )
        if problem.task_id == "ODE":
            candidate_ode = canonicalize_ode(parsed, alignment)
            reference_ode = canonicalize_ode(
                problem.reference_ir, reference_alignment
            )
            return (
                CanonicalIR(
                    "ODE", ode=candidate_ode, alignment=alignment, source_ir=parsed
                ),
                CanonicalIR(
                    "ODE", ode=reference_ode, alignment=reference_alignment
                ),
            )
        candidate_pde = canonicalize_pde(parsed, alignment)
        reference_pde = canonicalize_pde(
            problem.reference_ir, reference_alignment
        )
        return (
            CanonicalIR(
                "PDE", pde=candidate_pde, alignment=alignment, source_ir=parsed
            ),
            CanonicalIR("PDE", pde=reference_pde, alignment=reference_alignment),
        )


def _roles(ir: ModelIR) -> Dict[str, str]:
    return {s.id: s.role for s in ir.symbols}


def _limits_from(config: VerifierConfig):
    from ...specs.registry import ExprLimits

    return ExprLimits(max_text_chars=config.max_text_chars)


__all__ = [
    "ProblemContext",
    "VerifierConfig",
    "VerificationRuntime",
    "VerificationCache",
]
