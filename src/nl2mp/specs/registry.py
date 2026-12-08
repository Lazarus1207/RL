"""Versioned task scope and protocol registry (M00).

This module is the single source of truth for:
  * which task types exist in the first version,
  * which ModelIR fields are mandatory / optional per task,
  * which expression nodes and functions are whitelisted per task,
  * which numeric transforms are allowed per task,
  * the resource limits that form part of the public output contract.

Nothing here may be changed silently during a run: every registry carries a
``version`` string that is recorded in manifests, verification reports and
reward records.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Mapping, Tuple

SCHEMA_VERSION = "mir-v1"
VERIFIER_VERSION = "ver-v2"
NORMALIZER_VERSION = "norm-v2"
REWARD_VERSION = "rew-v1"
COMPILER_VERSION = "comp-v1"
DATA_VERSION = "data-v1"
PROMPT_VERSION = "prompt-v1"

TASK_LP = "LP"
TASK_ODE = "ODE"
TASK_PDE = "PDE"
ALL_TASKS: Tuple[str, ...] = (TASK_LP, TASK_ODE, TASK_PDE)


class ProtocolError(Exception):
    """Raised for out-of-contract model output (FAIL / OUT_OF_SPEC).

    This signals "the candidate does not satisfy the output contract". It must
    never be reported as "this mathematical model is wrong in general".
    """

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class ExprLimits:
    """Resource limits that are part of the public output contract."""

    max_nodes: int = 400
    max_depth: int = 24
    max_int_digits: int = 60
    max_symbols: int = 64
    max_parameters: int = 64
    max_constraints: int = 64
    max_equations: int = 32
    max_conditions: int = 32
    max_text_chars: int = 200_000
    max_json_depth: int = 32


@dataclass(frozen=True)
class TaskScope:
    """Registered scope of one task type in the first version."""

    task_type: str
    description: str
    # Top-level ModelIR keys that may be present for this task.
    allowed_top_level: FrozenSet[str]
    # Top-level ModelIR keys that MUST be present (and non-empty) for a
    # ``complete`` candidate.
    required_top_level: FrozenSet[str]
    # Expression node whitelist.
    allowed_expr_ops: FrozenSet[str]
    # Whitelisted elementary functions (first version: sin/cos/exp only, and
    # only where the task registry opens them).
    allowed_functions: FrozenSet[str]
    # Allowed numeric relation operators for LP constraints.
    allowed_relations: FrozenSet[str]
    # Allowed derivative orders per task, e.g. ODE allows exactly 1.
    allowed_derivative_orders: FrozenSet[int]
    # Maximum spatial dimension for PDE geometry.
    max_spatial_dims: int = 1
    # Whether the task uses a `geometry` block.
    uses_geometry: bool = False
    # Whether the task uses an `objective` block.
    uses_objective: bool = False
    # Whether an initial condition is required.  A steady-state PDE (Poisson)
    # has no time coordinate, so it has no initial condition either.
    requires_initial_conditions: bool = True
    # Variable roles that are legal for this task.
    allowed_symbol_roles: FrozenSet[str] = field(default_factory=frozenset)
    # Coordinate kinds legal for this task.
    allowed_coordinate_kinds: FrozenSet[str] = field(default_factory=frozenset)


# --- Shared expression node whitelist -------------------------------------
# op name -> arity spec ("unary" | "variadic" | ("nary", k))
_COMMON_EXPR_OPS: FrozenSet[str] = frozenset(
    {
        "rational",
        "named_constant",
        "quantity",
        "symbol",
        "field",
        "add",
        "mul",
        "neg",
        "pow",
        "derivative",
        "function",
    }
)


def _scope_lp() -> TaskScope:
    return TaskScope(
        task_type=TASK_LP,
        description=(
            "Continuous linear programming: linear objective over continuous "
            "variables subject to linear constraints and explicit variable bounds."
        ),
        allowed_top_level=frozenset(
            {
                "schema_version",
                "task_type",
                "status",
                "symbols",
                "parameters",
                "domains",
                "objective",
                "constraints",
                "source_bindings",
            }
        ),
        required_top_level=frozenset(
            {"task_type", "status", "symbols", "objective", "constraints"}
        ),
        allowed_expr_ops=_COMMON_EXPR_OPS - frozenset({"derivative"}),
        allowed_functions=frozenset(),
        allowed_relations=frozenset({"<=", ">=", "="}),
        allowed_derivative_orders=frozenset(),
        uses_objective=True,
        allowed_symbol_roles=frozenset({"decision", "auxiliary"}),
        allowed_coordinate_kinds=frozenset(),
    )


def _scope_ode() -> TaskScope:
    return TaskScope(
        task_type=TASK_ODE,
        description=(
            "Explicit first-order ODE systems y' = f(t, y) with polynomial "
            "right-hand sides, complete initial conditions and a time domain."
        ),
        allowed_top_level=frozenset(
            {
                "schema_version",
                "task_type",
                "status",
                "symbols",
                "parameters",
                "domains",
                "equations",
                "initial_conditions",
                "source_bindings",
            }
        ),
        required_top_level=frozenset(
            {"task_type", "status", "symbols", "equations", "initial_conditions"}
        ),
        allowed_expr_ops=_COMMON_EXPR_OPS,
        allowed_functions=frozenset(),
        allowed_relations=frozenset(),
        allowed_derivative_orders=frozenset({1}),
        allowed_symbol_roles=frozenset({"independent", "state"}),
        allowed_coordinate_kinds=frozenset({"time"}),
    )


def _scope_pde() -> TaskScope:
    return TaskScope(
        task_type=TASK_PDE,
        description=(
            "Linear constant-coefficient PDEs on an interval or rectangle: "
            "1D heat/diffusion in space and time, or 2D Poisson, with explicit "
            "initial/boundary conditions."
        ),
        allowed_top_level=frozenset(
            {
                "schema_version",
                "task_type",
                "status",
                "symbols",
                "parameters",
                "domains",
                "geometry",
                "equations",
                "initial_conditions",
                "boundary_conditions",
                "source_bindings",
            }
        ),
        required_top_level=frozenset(
            {
                "task_type",
                "status",
                "symbols",
                "equations",
                "initial_conditions",
                "boundary_conditions",
            }
        ),
        allowed_expr_ops=_COMMON_EXPR_OPS,
        allowed_functions=frozenset({"sin", "cos"}),
        allowed_relations=frozenset(),
        allowed_derivative_orders=frozenset({1, 2}),
        max_spatial_dims=2,
        uses_geometry=True,
        allowed_symbol_roles=frozenset({"independent", "state"}),
        allowed_coordinate_kinds=frozenset({"time", "space"}),
    )


_SCOPES: Dict[str, TaskScope] = {
    TASK_LP: _scope_lp(),
    TASK_ODE: _scope_ode(),
    TASK_PDE: _scope_pde(),
}


def get_scope(task_type: str) -> TaskScope:
    """Return the registered scope for ``task_type``.

    Unknown / unregistered task types must be rejected, never guessed.
    """
    try:
        return _SCOPES[task_type]
    except KeyError:
        raise ProtocolError("UNKNOWN_TASK_TYPE", str(task_type)) from None


def all_scopes() -> Mapping[str, TaskScope]:
    return dict(_SCOPES)


#: Legal symbol roles across all tasks, used by the common type checker.
ALL_SYMBOL_ROLES: FrozenSet[str] = frozenset(
    {"independent", "state", "decision", "auxiliary"}
)

#: Legal boundary identifiers for PDE geometry.
BOUNDARY_IDS_1D: Tuple[str, ...] = ("x_lower", "x_upper")
BOUNDARY_IDS_2D: Tuple[str, ...] = (
    "x_lower",
    "x_upper",
    "y_lower",
    "y_upper",
)

#: Named constants available in expressions.
NAMED_CONSTANTS: Mapping[str, str] = {"pi": "pi", "e": "e"}

#: Canonical unit strings used by the first version.
KNOWN_UNITS: Tuple[str, ...] = (
    "1",
    "second",
    "minute",
    "hour",
    "day",
    "meter",
    "gram",
    "kelvin",
    "pascal",
    "1/second",
    "1/hour",
    "1/minute",
    "1/day",
    "m^2/second",
    "m^2/hour",
    "m^2/minute",
    "gram/second",
    "gram/hour",
    "kelvin/second",
    "dimensionless",
)


def registry_fingerprint() -> Dict[str, object]:
    """A small, stable fingerprint of the registry for run manifests."""
    out: Dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "verifier_version": VERIFIER_VERSION,
        "normalizer_version": NORMALIZER_VERSION,
        "reward_version": REWARD_VERSION,
        "compiler_version": COMPILER_VERSION,
    }
    for name, scope in _SCOPES.items():
        out[name] = {
            "allowed_top_level": sorted(scope.allowed_top_level),
            "required_top_level": sorted(scope.required_top_level),
            "allowed_expr_ops": sorted(scope.allowed_expr_ops),
            "allowed_functions": sorted(scope.allowed_functions),
            "allowed_relations": sorted(scope.allowed_relations),
            "allowed_derivative_orders": sorted(scope.allowed_derivative_orders),
            "allowed_symbol_roles": sorted(scope.allowed_symbol_roles),
            "allowed_coordinate_kinds": sorted(scope.allowed_coordinate_kinds),
            "max_spatial_dims": scope.max_spatial_dims,
        }
    return out
