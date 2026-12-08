"""ModelIR data model (section 5.1 of the framework).

These dataclasses are the in-memory representation of a parsed candidate or a
trusted reference specification. They are intentionally strict: every field that
the protocol requires is a required constructor argument, so an incomplete
specification cannot be silently constructed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .ast import Expr, Rational

STATUS_COMPLETE = "complete"
STATUS_NEEDS_CLARIFICATION = "needs_clarification"

ROLE_INDEPENDENT = "independent"
ROLE_STATE = "state"
ROLE_DECISION = "decision"
ROLE_AUXILIARY = "auxiliary"

REL_LE = "<="
REL_GE = ">="
REL_EQ = "="


@dataclass(frozen=True)
class Symbol:
    id: str
    role: str
    coordinate_kind: Optional[str] = None
    depends_on: Tuple[str, ...] = ()
    unit: Optional[str] = None
    meaning: Optional[str] = None


@dataclass(frozen=True)
class Parameter:
    id: str
    value: Rational
    unit: Optional[str] = None
    assumptions: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Domain:
    """Closed or open interval for one variable."""

    variable: str
    lower: Optional[Expr] = None
    upper: Optional[Expr] = None
    lower_inclusive: bool = True
    upper_inclusive: bool = True


@dataclass(frozen=True)
class Objective:
    sense: str  # "maximize" | "minimize"
    expression: Expr


@dataclass(frozen=True)
class Constraint:
    lhs: Expr
    relation: str
    rhs: Expr


@dataclass(frozen=True)
class Equation:
    lhs: Expr
    rhs: Expr


@dataclass(frozen=True)
class InitialCondition:
    """``value of lhs at the point given by ``at`` equals ``rhs``."""

    at: Mapping[str, Expr]
    lhs: Expr
    rhs: Expr


@dataclass(frozen=True)
class BoundaryCondition:
    boundary_id: str
    operator: Expr
    rhs: Expr


@dataclass(frozen=True)
class Geometry:
    kind: str  # "interval" | "rectangle"
    spatial_coordinates: Tuple[str, ...] = ()
    length: Optional[Expr] = None
    lengths: Mapping[str, Expr] = field(default_factory=dict)


@dataclass(frozen=True)
class SourceBinding:
    symbol_id: str
    entity: str
    quantity: Optional[str] = None


@dataclass(frozen=True)
class ModelIR:
    task_type: str
    status: str
    symbols: Tuple[Symbol, ...] = ()
    parameters: Tuple[Parameter, ...] = ()
    domains: Tuple[Domain, ...] = ()
    objective: Optional[Objective] = None
    constraints: Tuple[Constraint, ...] = ()
    equations: Tuple[Equation, ...] = ()
    initial_conditions: Tuple[InitialCondition, ...] = ()
    boundary_conditions: Tuple[BoundaryCondition, ...] = ()
    geometry: Optional[Geometry] = None
    source_bindings: Tuple[SourceBinding, ...] = ()
    missing_information: Tuple[str, ...] = ()
    schema_version: Optional[str] = None

    # --- lookup helpers ---------------------------------------------------

    def symbol_map(self) -> Dict[str, Symbol]:
        return {s.id: s for s in self.symbols}

    def parameter_map(self) -> Dict[str, Parameter]:
        return {p.id: p for p in self.parameters}

    def domain_map(self) -> Dict[str, Domain]:
        return {d.variable: d for d in self.domains}

    def all_ids(self) -> Dict[str, str]:
        """Union of symbol and parameter ids -> kind ('symbol'/'parameter')."""
        out: Dict[str, str] = {}
        for s in self.symbols:
            out[s.id] = "symbol"
        for p in self.parameters:
            out[p.id] = "parameter"
        return out

    def state_ids(self) -> List[str]:
        return [s.id for s in self.symbols if s.role == ROLE_STATE]

    def independent_ids(self) -> List[str]:
        return [s.id for s in self.symbols if s.role == ROLE_INDEPENDENT]

    def decision_ids(self) -> List[str]:
        return [s.id for s in self.symbols if s.role == ROLE_DECISION]

    def time_ids(self) -> List[str]:
        return [
            s.id
            for s in self.symbols
            if s.coordinate_kind == "time" or s.role == ROLE_INDEPENDENT
        ]

    def space_ids(self) -> List[str]:
        return [s.id for s in self.symbols if s.coordinate_kind == "space"]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to the canonical JSON-compatible dict form."""
        from .serialize import ir_to_dict

        return ir_to_dict(self)

    @staticmethod
    def from_dict(data: Mapping[str, Any]) -> "ModelIR":
        from .serialize import ir_from_dict

        return ir_from_dict(data)
