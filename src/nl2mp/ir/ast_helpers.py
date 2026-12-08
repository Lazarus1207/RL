"""Helpers on top of the white-list AST.

These utilities implement exact, deterministic transformations that the
normalizer and the verifiers share.  They never use floating point.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .ast import (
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
    expr_nodes,
)


def constant_value(expr: Expr) -> Optional[Fraction]:
    """Return the exact value of ``expr`` if it is a pure rational constant."""
    if isinstance(expr, Rational):
        return expr.value
    if isinstance(expr, Quantity):
        return expr.value.value
    if isinstance(expr, Add):
        total = Fraction(0)
        for arg in expr.args:
            value = constant_value(arg)
            if value is None:
                return None
            total += value
        return total
    if isinstance(expr, Mul):
        total = Fraction(1)
        for arg in expr.args:
            value = constant_value(arg)
            if value is None:
                return None
            total *= value
        return total
    if isinstance(expr, Neg):
        value = constant_value(expr.arg)
        return None if value is None else -value
    if isinstance(expr, Pow):
        base = constant_value(expr.base)
        if base is None or expr.exponent < 0:
            return None
        return base**expr.exponent
    return None


def is_affine(expr: Expr, variables: Sequence[str]) -> bool:
    """Return True if ``expr`` is affine in ``variables`` (linear + constant)."""
    var_set = set(variables)

    def rec(e: Expr) -> bool:
        if isinstance(e, (Rational, Quantity, NamedConstant)):
            return True
        if isinstance(e, (Symbol, Field)):
            return e.id in var_set
        if isinstance(e, Add):
            return all(rec(a) for a in e.args)
        if isinstance(e, Neg):
            return rec(e.arg)
        if isinstance(e, Mul):
            # At most one variable-bearing factor.
            var_factors = 0
            for arg in e.args:
                if rec(arg):
                    if isinstance(arg, (Symbol, Field)):
                        var_factors += 1
                    else:
                        # A nested product that is itself affine must be constant.
                        if constant_value(arg) is None:
                            return False
            return var_factors <= 1
        return False

    return rec(expr)


def affine_form(
    expr: Expr, variables: Sequence[str]
) -> Optional[Tuple[Dict[str, Fraction], Fraction]]:
    """Return ``(coefficients, constant)`` if ``expr`` is affine, else ``None``."""
    coeffs: Dict[str, Fraction] = {}
    const = Fraction(0)

    def rec(e: Expr) -> bool:
        nonlocal const
        if isinstance(e, Rational):
            const += e.value
            return True
        if isinstance(e, Quantity):
            const += e.value.value
            return True
        if isinstance(e, NamedConstant):
            return False
        if isinstance(e, (Symbol, Field)):
            if e.id not in variables:
                return False
            coeffs[e.id] = coeffs.get(e.id, Fraction(0)) + Fraction(1)
            return True
        if isinstance(e, Add):
            return all(rec(a) for a in e.args)
        if isinstance(e, Neg):
            ok = rec(e.arg)
            if ok:
                for key in list(coeffs):
                    coeffs[key] = -coeffs[key]
                const = -const
            return ok
        if isinstance(e, Mul):
            return rec_mul(e)
        if isinstance(e, Pow):
            base = constant_value(e.base)
            if base is None:
                return False
            factor = base**e.exponent if e.exponent >= 0 else None
            if factor is None:
                return False
            const += factor
            return True
        return False

    def rec_mul(e: Expr) -> bool:
        nonlocal const
        factors = _flatten_mul(e)
        coef = Fraction(1)
        var_term: Optional[str] = None
        for f in factors:
            value = constant_value(f)
            if value is not None:
                coef *= value
                continue
            if isinstance(f, (Symbol, Field)):
                if f.id not in variables:
                    return False
                if var_term is not None and var_term != f.id:
                    return False  # quadratic or higher
                var_term = f.id
                continue
            return False
        if var_term is None:
            const += coef
            return True
        coeffs[var_term] = coeffs.get(var_term, Fraction(0)) + coef
        return True

    if not rec(expr):
        return None
    return {k: v for k, v in coeffs.items() if v != 0}, const


def _flatten_mul(expr: Expr) -> List[Expr]:
    if isinstance(expr, Mul):
        out: List[Expr] = []
        for arg in expr.args:
            out.extend(_flatten_mul(arg))
        return out
    return [expr]


def to_exact_polynomial(
    expr: Expr, variables: Sequence[str]
) -> Optional[Dict[Tuple[int, ...], Fraction]]:
    """Expand ``expr`` into an exact polynomial over ``variables``.

    Returns ``None`` when the expression is not representable as a polynomial
    (for example because it contains a derivative or a non-whitelisted
    function).  All coefficients are exact rationals.
    """
    var_index = {v: i for i, v in enumerate(variables)}
    n = len(variables)

    def mono_of(name: str) -> Tuple[int, ...]:
        exps = [0] * n
        exps[var_index[name]] = 1
        return tuple(exps)

    def rec(e: Expr) -> Optional[Dict[Tuple[int, ...], Fraction]]:
        if isinstance(e, Rational):
            return {tuple([0] * n): e.value}
        if isinstance(e, Quantity):
            return {tuple([0] * n): e.value.value}
        if isinstance(e, (Symbol, Field)):
            if e.id not in var_index:
                return None
            return {mono_of(e.id): Fraction(1)}
        if isinstance(e, Add):
            acc: Dict[Tuple[int, ...], Fraction] = {tuple([0] * n): Fraction(0)}
            for arg in e.args:
                sub = rec(arg)
                if sub is None:
                    return None
                acc = _poly_add(acc, sub)
            return acc
        if isinstance(e, Mul):
            acc: Dict[Tuple[int, ...], Fraction] = {tuple([0] * n): Fraction(1)}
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
            return {m: -c for m, c in sub.items()}
        if isinstance(e, Pow):
            if e.exponent < 0:
                return None
            base = rec(e.base)
            if base is None:
                return None
            acc = {tuple([0] * n): Fraction(1)}
            for _ in range(e.exponent):
                acc = _poly_mul(acc, base)
            return acc
        return None

    try:
        poly = rec(expr)
    except (KeyError, ValueError):
        return None
    if poly is None:
        return None
    return {m: c for m, c in poly.items() if c != 0}


def _poly_add(
    a: Mapping[Tuple[int, ...], Fraction], b: Mapping[Tuple[int, ...], Fraction]
) -> Dict[Tuple[int, ...], Fraction]:
    out = dict(a)
    for mono, coef in b.items():
        new = out.get(mono, Fraction(0)) + coef
        if new == 0:
            out.pop(mono, None)
        else:
            out[mono] = new
    return out


def _poly_mul(
    a: Mapping[Tuple[int, ...], Fraction], b: Mapping[Tuple[int, ...], Fraction]
) -> Dict[Tuple[int, ...], Fraction]:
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


def poly_equal(
    a: Mapping[Tuple[int, ...], Fraction],
    b: Mapping[Tuple[int, ...], Fraction],
) -> bool:
    """Exact equality of two polynomials with the same variable layout."""
    ka = {m: c for m, c in a.items() if c != 0}
    kb = {m: c for m, c in b.items() if c != 0}
    return ka == kb


def poly_scale(
    a: Mapping[Tuple[int, ...], Fraction], factor: Fraction
) -> Dict[Tuple[int, ...], Fraction]:
    """Scale a polynomial by a rational factor."""
    if factor == 0:
        return {}
    return {m: c * factor for m, c in a.items() if c * factor != 0}


def poly_ratio(
    a: Mapping[Tuple[int, ...], Fraction], b: Mapping[Tuple[int, ...], Fraction]
) -> Optional[Fraction]:
    """Return ``f`` such that ``a == f * b``, or ``None``.

    This is the exact check behind the "positive rescaling of an inequality" and
    "the whole equation multiplied by a non-zero constant" allowances.
    """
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


def poly_is_zero(poly: Mapping[Tuple[int, ...], Fraction]) -> bool:
    return not any(c != 0 for c in poly.values())


def poly_degree(poly: Mapping[Tuple[int, ...], Fraction]) -> int:
    if not poly:
        return 0
    return max(sum(m) for m in poly)


__all__ = [
    "constant_value",
    "is_affine",
    "affine_form",
    "to_exact_polynomial",
    "poly_equal",
    "poly_scale",
    "poly_ratio",
    "poly_is_zero",
    "poly_degree",
]
