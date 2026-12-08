"""Prompt construction (M03, section 4).

The prompt has a fixed structure so that the SFT targets and the RL prompts
stay in the same format:

    <system>
        The output contract: which task, which JSON shape, which symbols.
    <user>
        The problem statement, followed by the task label and the schema.

The **system prompt** carries the output contract.  It never contains the
reference solution or any hint about the answer, because the prompt is what
the model sees during RL as well.

The **user prompt** carries only public information: the problem text and the
task label.  The reference specification and the aligned variable names stay
on the trusted side of the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..specs.registry import SCHEMA_VERSION, get_scope

SYSTEM_PROMPT = """\
You translate a mathematical word problem into a machine-checkable model.

Your answer MUST be a single JSON object and nothing else.  Do not add any
commentary, explanation or markdown around it.

The JSON object has the following shape:

{{
  "schema_version": "{schema_version}",
  "task_type": "{task_type}",
  "status": "complete",
  "symbols": [...],
  "parameters": [...],
  "domains": [...],
  "objective": {{"sense": "maximize" | "minimize", "expression": <expr>}},
  "constraints": [...],
  "equations": [...],
  "initial_conditions": [...],
  "boundary_conditions": [...],
  "geometry": {{...}},
  "source_bindings": [...]
}}

Include only the sections that belong to the task.  Every expression is one of:

  {{"op": "rational", "num": <int>, "den": <int>}}
  {{"op": "named_constant", "name": "pi" | "e"}}
  {{"op": "quantity", "value": {{"num": <int>, "den": <int>}}, "unit": "<unit>"}}
  {{"op": "symbol", "id": "<variable id>"}}
  {{"op": "field", "id": "<unknown id>"}}
  {{"op": "add", "args": [<expr>, ...]}}
  {{"op": "mul", "args": [<expr>, ...]}}
  {{"op": "neg", "arg": <expr>}}
  {{"op": "pow", "base": <expr>, "exponent": <int>}}
  {{"op": "derivative", "field": "<id>", "orders": {{"<variable>": <int>}}}}
  {{"op": "function", "name": "sin" | "cos", "arg": <expr>}}

Rules for {task_type}:

{rules}

Declare every variable you use in "symbols" with a role of {roles}, and give
every physical quantity a "unit" from the canonical list when one applies.
"""


LP_RULES = """\
- The objective sense is "maximize" or "minimize"; the expression must be
  linear in the decision variables.
- Every constraint has "lhs", "relation" (one of "<=", ">=", "=") and "rhs",
  and both sides must be linear expressions.
- Declare a variable's explicit bounds in "domains" using "lower" and
  "upper"; do not rely on any implicit default such as x >= 0.
- A slack variable is an "auxiliary" symbol.  Use it only when the problem
  genuinely asks for one, and give it a lower bound of 0."""

ODE_RULES = """\
- Every equation has "lhs" and "rhs".  The left-hand side must be exactly
  one first derivative, written as
  {{"op": "derivative", "field": "<state id>", "orders": {{"<time id>": 1}}}},
  and the right-hand side must be a polynomial in the time and state
  variables.
- Do not write an implicit equation that multiplies a state by its own
  derivative; solve for the derivative instead.
- Give every state an initial condition.  An initial condition has "at"
  (the value of the independent variable), "lhs" (the state) and "rhs".
- Declare the time interval in "domains" for the time variable."""

PDE_RULES = """\
- Every equation has "lhs" and "rhs".  The left-hand side must contain the
  first time derivative of the field, written as
  {{"op": "derivative", "field": "<field id>", "orders": {{"<time id>": 1}}}},
  and the right-hand side the second spatial derivative, written as
  {{"op": "derivative", "field": "<field id>", "orders": {{"<space id>": 2}}}}.
- Declare the spatial coordinates with "coordinate_kind": "space" and the
  time coordinate with "coordinate_kind": "time".
- Give the field an initial condition at time 0 and one boundary condition
  per boundary of the geometry.
- Declare the geometry: {{"kind": "interval" | "rectangle",
  "spatial_coordinates": [...], "length": <expr>}}."""

TASK_RULES = {
    "LP": LP_RULES,
    "ODE": ODE_RULES,
    "PDE": PDE_RULES,
}

TASK_ROLES = {
    "LP": '"decision" or "auxiliary"',
    "ODE": '"independent" (the time variable) or "state"',
    "PDE": '"independent" (the coordinates) or "state" (the unknown field)',
}


@dataclass(frozen=True)
class Prompt:
    """A prompt pair."""

    system: str
    user: str
    task_id: str

    def as_messages(self) -> List[Dict[str, str]]:
        """Render the prompt as a chat message list."""
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": self.user},
        ]

    def as_plain(self) -> str:
        """Render the prompt as a single string."""
        return f"{self.system}\n\n{self.user}"


@dataclass(frozen=True)
class ProblemPrompt(Prompt):
    """A prompt that also carries the id of its problem.

    The plain :class:`Prompt` has no problem id, but a generator sometimes
    needs one (the ``EchoGenerator`` looks the reference specification up by
    id).  This subclass adds the field without changing the prompt content.
    """

    problem_id: str = ""


USER_TEMPLATE = """\
Problem:

{text}

Task: {task_type}

Produce the {task_type} model as a single JSON object.
"""


def build_system_prompt(task_id: str) -> str:
    """Build the system prompt for a task."""
    get_scope(task_id)  # validates the task label
    rules = TASK_RULES.get(task_id, "")
    roles = TASK_ROLES.get(task_id, "")
    return SYSTEM_PROMPT.format(
        schema_version=SCHEMA_VERSION,
        task_type=task_id,
        rules=rules,
        roles=roles,
    )


def build_user_prompt(text: str, task_id: str) -> str:
    """Build the user prompt for a problem statement."""
    return USER_TEMPLATE.format(text=text.strip(), task_type=task_id)


def build_prompt(
    text: str, task_id: str, problem_id: str = ""
) -> Prompt:
    """Build the full prompt pair for a problem.

    The ``problem_id`` is carried along so that a generator can route the
    prompt to the right problem without matching on the text.
    """
    return ProblemPrompt(
        system=build_system_prompt(task_id),
        user=build_user_prompt(text, task_id),
        task_id=task_id,
        problem_id=problem_id,
    )


def build_prompt_from_record(record: Mapping[str, Any]) -> Prompt:
    """Build the prompt from a data record."""
    return build_prompt(
        str(record["text"]),
        str(record["task_id"]),
        str(record.get("problem_id", "")),
    )


__all__ = [
    "Prompt",
    "ProblemPrompt",
    "SYSTEM_PROMPT",
    "build_system_prompt",
    "build_user_prompt",
    "build_prompt",
    "build_prompt_from_record",
]
