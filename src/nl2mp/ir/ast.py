"""White-list expression AST (section 5.2 of the framework).

The AST is deliberately small and closed: every node is one of the dataclasses
below, and every arithmetic operation is exact rational arithmetic. No string
from a model is ever passed to ``eval``/``exec``/``parse_expr``.

Node kinds
----------
``Rational(numerator, denominator)``   exact rational literal
``NamedConstant(name)``                e.g. ``pi``
``Quantity(value, unit)``              dimensioned inline constant
``Symbol(id)``                         reference to a declared symbol/parameter
``Field(id)``                          reference to a declared field (state)
``Add(args)``                          sum
``Mul(args)``                          product
``Neg(arg)``                           negation
``Pow(base, exponent)``                integer exponent only
``Derivative(field_id, orders)``       partial derivative, multi-index
``Function(name, arg)``                whitelisted elementary function
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Mapping, Sequence, Tuple, Union


@dataclass(frozen=True)
class Rational:
    numerator: int
    denominator: int = 1

    def __post_init__(self) -> None:
        if self.denominator == 0:
            raise ValueError("zero denominator in Rational")
        if self.denominator < 0:
            object.__setattr__(self, "numerator", -self.numerator)
            object.__setattr__(self, "denominator", -self.denominator)

    @property
    def value(self) -> Fraction:
        return Fraction(self.numerator, self.denominator)

    def as_fraction(self) -> Fraction:
        return Fraction(self.numerator, self.denominator)

    def __str__(self) -> str:
        if self.denominator == 1:
            return str(self.numerator)
        return f"{self.numerator}/{self.denominator}"


@dataclass(frozen=True)
class NamedConstant:
    name: str


@dataclass(frozen=True)
class Quantity:
    value: Rational
    unit: str


@dataclass(frozen=True)
class Symbol:
    id: str


@dataclass(frozen=True)
class Field:
    id: str


@dataclass(frozen=True)
class Add:
    args: Tuple["Expr", ...]


@dataclass(frozen=True)
class Mul:
    args: Tuple["Expr", ...]


@dataclass(frozen=True)
class Neg:
    arg: "Expr"


@dataclass(frozen=True)
class Pow:
    base: "Expr"
    exponent: int


@dataclass(frozen=True)
class Derivative:
    field_id: str
    orders: Mapping[str, int]


@dataclass(frozen=True)
class Function:
    name: str
    arg: "Expr"


#: Union type of every white-list expression node.
Expr = Union[
    Rational,
    NamedConstant,
    Quantity,
    Symbol,
    Field,
    Add,
    Mul,
    Neg,
    Pow,
    Derivative,
    Function,
]


# --- helpers ---------------------------------------------------------------

def rational(value) -> Rational:
    """Build an exact Rational from int/Fraction/str with finite decimals.

    Finite decimal strings are converted directly from their decimal
    representation (never via binary float) so that ``"0.2"`` becomes exactly
    ``1/5`` as required by the framework.
    """
    if isinstance(value, Rational):
        return value
    if isinstance(value, bool):  # bool is an int subclass; reject explicitly
        raise TypeError("bool is not a valid numeric literal")
    if isinstance(value, int):
        return Rational(value, 1)
    if isinstance(value, Fraction):
        return Rational(value.numerator, value.denominator)
    if isinstance(value, float):
        # Exact decimal expansion of the float is not intended; reject to
        # avoid silent rounding decisions.
        raise TypeError("float literals are not accepted; use str or int")
    if isinstance(value, str):
        text = value.strip()
        if "/" in text:
            num_s, den_s = text.split("/", 1)
            return Rational(int(num_s), int(den_s))
        return Rational(*_decimal_to_fraction(text))
    raise TypeError(f"unsupported numeric literal: {value!r}")


def _decimal_to_fraction(text: str) -> Tuple[int, int]:
    """Exact conversion of a finite decimal string to a fraction."""
    if not text:
        raise ValueError("empty numeric literal")
    sign = 1
    if text[0] in "+-":
        if text[0] == "-":
            sign = -1
        text = text[1:]
    if "." in text:
        int_part, _, frac_part = text.partition(".")
    else:
        int_part, frac_part = text, ""
    if not int_part and not frac_part:
        raise ValueError(f"invalid numeric literal: {text!r}")
    if not (int_part + frac_part).isdigit():
        raise ValueError(f"invalid numeric literal: {text!r}")
    frac_part = frac_part.rstrip("0")
    denom = 10 ** len(frac_part)
    numer = int(int_part or "0") * denom + int(frac_part or "0")
    return sign * numer, denom


def expr_str(expr) -> str:
    """Deterministic, human-readable rendering of an expression tree."""
    if isinstance(expr, Rational):
        return str(expr)
    if isinstance(expr, NamedConstant):
        return expr.name
    if isinstance(expr, Quantity):
        return f"{expr.value}[{expr.unit}]"
    if isinstance(expr, Symbol):
        return expr.id
    if isinstance(expr, Field):
        return expr.id
    if isinstance(expr, Add):
        return " + ".join(expr_str(a) for a in expr.args)
    if isinstance(expr, Mul):
        return "*".join(expr_str(a) for a in expr.args)
    if isinstance(expr, Neg):
        return f"-({expr_str(expr.arg)})"
    if isinstance(expr, Pow):
        return f"({expr_str(expr.base)})**{expr.exponent}"
    if isinstance(expr, Derivative):
        parts = ",".join(f"{k}:{v}" for k, v in sorted(expr.orders.items()))
        return f"d({expr.field_id})/d[{parts}]"
    if isinstance(expr, Function):
        return f"{expr.name}({expr_str(expr.arg)})"
    raise TypeError(f"unknown expression node: {type(expr).__name__}")


def expr_nodes(expr) -> List:
    """Return the list of all nodes in the tree (pre-order)."""
    out: List = []
    stack = [expr]
    while stack:
        node = stack.pop()
        out.append(node)
        if isinstance(node, (Add, Mul)):
            stack.extend(node.args)
        elif isinstance(node, Neg):
            stack.append(node.arg)
        elif isinstance(node, Pow):
            stack.append(node.base)
        elif isinstance(node, Function):
            stack.append(node.arg)
    return out


def expr_depth(expr) -> int:
    return _depth(expr, 1)


def _depth(expr, current: int) -> int:
    if isinstance(expr, (Add, Mul)):
        if not expr.args:
            return current
        return max(_depth(a, current + 1) for a in expr.args)
    if isinstance(expr, Neg):
        return _depth(expr.arg, current + 1)
    if isinstance(expr, Pow):
        return _depth(expr.base, current + 1)
    if isinstance(expr, Function):
        return _depth(expr.arg, current + 1)
    return current


def collect_symbol_ids(expr) -> List[str]:
    """Collect referenced symbol/parameter ids in a deterministic order."""
    found: List[str] = []
    seen = set()
    for node in expr_nodes(expr):
        if isinstance(node, (Symbol, Field)):
            if node.id not in seen:
                seen.add(node.id)
                found.append(node.id)
    return found


def collect_derivative_fields(expr) -> List[str]:
    found: List[str] = []
    seen = set()
    for node in expr_nodes(expr):
        if isinstance(node, Derivative) and node.field_id not in seen:
            seen.add(node.field_id)
            found.append(node.field_id)
    return found


# --- exact polynomial algebra ---------------------------------------------
#
# The ODE verifier compares polynomial right-hand sides exactly. Polynomials
# are represented as dict mapping a monomial (exponent tuple over sorted
# variable names) to a Fraction coefficient.


def _poly_add(a: Mapping[Tuple[int, ...], Fraction], b: Mapping[Tuple[int, ...], Fraction]):
    out = dict(a)
    for mono, coef in b.items():
        new = out.get(mono, Fraction(0)) + coef
        if new == 0:
            out.pop(mono, None)
        else:
            out[mono] = new
    return out


def _poly_mul(a: Mapping[Tuple[int, ...], Fraction], b: Mapping[Tuple[int, ...], Fraction]):
    out: Dict[Tuple[int, ...], Fraction] = {}
    for ma, ca in a.items():
        for mb, cb in b.items():
            mono = tuple(x + y for x, y in zip(ma, mb))
            new = out.get(mono, Fraction(0)) + ca * cb
            if new == 0:
                out.pop(mono, None)
            else:
                out[mono] = new
    return out


def _poly_neg(a: Mapping[Tuple[int, ...], Fraction]):
    return {m: -c for m, c in a.items()}


def _poly_pow(a: Mapping[Tuple[int, ...], Fraction], exponent: int, nvars: int):
    if exponent < 0:
        raise ValueError("negative exponent not supported in polynomial form")
    result: Dict[Tuple[int, ...], Fraction] = {tuple([0] * nvars): Fraction(1)}
    for _ in range(exponent):
        result = _poly_mul(result, a)
    return result


def to_polynomial(expr, variables: Sequence[str]) -> Optional[Dict[Tuple[int, ...], Fraction]]:
    """Convert an expression to an exact polynomial, or return ``None``.

    ``None`` means "not representable as a polynomial in ``variables``" (e.g.
    it contains a non-whitelisted function). The comparison is exact.
    """
    var_index = {v: i for i, v in enumerate(variables)}
    n = len(variables)

    def mono_from_ids(ids: Sequence[str]) -> Tuple[int, ...]:
        exps = [0] * n
        for ident in ids:
            if ident not in var_index:
                raise ValueError(f"variable {ident!r} not in variable list")
            exps[var_index[ident]] += 1
        return tuple(exps)

    def rec(e):
        if isinstance(e, Rational):
            return {tuple([0] * n): e.value}
        if isinstance(e, NamedConstant):
            return None
        if isinstance(e, Quantity):
            return None
        if isinstance(e, Symbol):
            if e.id not in var_index:
                raise ValueError(f"variable {e.id!r} not in variable list")
            mono = [0] * n
            mono[var_index[e.id]] = 1
            return {tuple(mono): Fraction(1)}
        if isinstance(e, Field):
            if e.id not in var_index:
                raise ValueError(f"variable {e.id!r} not in variable list")
            mono = [0] * n
            mono[var_index[e.id]] = 1
            return {tuple(mono): Fraction(1)}
        if isinstance(e, Add):
            acc: Dict[Tuple[int, ...], Fraction] = {tuple([0] * n): Fraction(0)}
            for arg in e.args:
                sub = rec(arg)
                if sub is None:
                    return None
                acc = _poly_add(acc, sub)
            return acc
        if isinstance(e, Mul):
            acc = {tuple([0] * n): Fraction(1)}
            for arg in e.args:
                sub = rec(arg)
                if sub is None:
                    return None
                acc = _poly_mul(acc, sub)
            return acc
        if isinstance(e, Neg):
            sub = rec(e.arg)
            if sub is None:
                return None
            return _poly_neg(sub)
        if isinstance(e, Pow):
            if e.exponent < 0:
                return None
            base = rec(e.base)
            if base is None:
                return None
            return _poly_pow(base, e.exponent, n)
        if isinstance(e, Derivative):
            return None
        if isinstance(e, Function):
            return None
        raise TypeError(f"unknown expression node: {type(e).__name__}")

    try:
        return rec(expr)
    except ValueError:
        return None


def poly_to_str(poly: Mapping[Tuple[int, ...], Fraction], variables: Sequence[str]) -> str:
    """Render a polynomial deterministically (for reports and diffing)."""
    if not poly:
        return "0"
    terms = []
    for mono in sorted(poly.keys(), key=lambda m: (sum(m), m)):
        coef = poly[mono]
        if coef == 0:
            continue
        factors = []
        for name, exp in zip(variables, mono):
            if exp == 1:
                factors.append(name)
            elif exp > 1:
                factors.append(f"{name}^{exp}")
        if factors:
            body = "*".join(factors)
            if coef == 1:
                terms.append(body)
            elif coef == -1:
                terms.append(f"-{body}")
            else:
                terms.append(f"{coef}*{body}")
        else:
            terms.append(str(coef))
    return " + ".join(terms) if terms else "0"


def poly_degree(poly: Mapping[Tuple[int, ...], Fraction]) -> int:
    """Total degree of a polynomial."""
    if not poly:
        return 0
    return max(sum(m) for m in poly)


def poly_is_zero(poly: Mapping[Tuple[int, ...], Fraction]) -> bool:
    return not any(c != 0 for c in poly.values())


def poly_diff(poly: Mapping[Tuple[int, ...], Fraction], variables: Sequence[str],
              wrt: str) -> Dict[Tuple[int, ...], Fraction]:
    """Exact partial derivative of a polynomial."""
    if wrt not in variables:
        return {}
    idx = variables.index(wrt)
    out: Dict[Tuple[int, ...], Fraction] = {}
    for mono, coef in poly.items():
        power = mono[idx]
        if power == 0:
            continue
        new_mono = list(mono)
        new_mono[idx] = power - 1
        new_mono_t = tuple(new_mono)
        new_coef = coef * power
        total = out.get(new_mono_t, Fraction(0)) + new_coef
        if total == 0:
            out.pop(new_mono_t, None)
        else:
            out[new_mono_t] = total
    return out


def poly_equal(a: Mapping[Tuple[int, ...], Fraction],
               b: Mapping[Tuple[int, ...], Fraction]) -> bool:
    """Exact equality of two polynomials with the same variable layout."""
    ka = {m: c for m, c in a.items() if c != 0}
    kb = {m: c for m, c in b.items() if c != 0}
    return ka == kb


def poly_scale(a: Mapping[Tuple[int, ...], Fraction],
               factor: Fraction) -> Dict[Tuple[int, ...], Fraction]:
    if factor == 0:
        return {}
    return {m: c * factor for m, c in a.items() if c * factor != 0}
