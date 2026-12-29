"""Compare two spellings of one sum, for example ``(Ca - K) / K`` and ``Ca / K - 1``.

A form is ``{product: coefficient}``. A product is a set of (factor, power) pairs.
Forms are only compared. The reactions keep the nodes that the user wrote.
"""

from fractions import Fraction
from math import gcd

_LARGEST = 50  # products in one form. A longer sum is a single factor.
_ONE = frozenset()
_MAX_COEFFICIENT = (1 << 256) - 1


def _times(product, other, power=1):
    powers = dict(product)
    for factor, n in other:
        powers[factor] = powers.get(factor, 0) + power * n
    return frozenset((factor, n) for factor, n in powers.items() if n)


def subtract(form, other):
    """Return the form of the difference."""
    result = dict(form)
    for product, coefficient in other.items():
        result[product] = result.get(product, 0) - coefficient
    return {product: coefficient for product, coefficient in result.items() if coefficient}


def _multiply_coefficients(left, right):
    """Cancel common factors before checking the size of the reduced product."""
    a, b = left.numerator, left.denominator
    c, d = right.numerator, right.denominator
    ad, cb = gcd(a, d), gcd(c, b)
    a, b, c, d = a // ad, b // cb, c // cb, d // ad
    if abs(a) > _MAX_COEFFICIENT // abs(c) or b > _MAX_COEFFICIENT // d:
        return None
    return Fraction(a * c, b * d)


def _scale(form, single, power=1):
    (product, coefficient), = single.items()
    result = {}
    for p, c in form.items():
        scaled = _multiply_coefficients(c, coefficient ** power)
        if scaled is None:
            return None
        result[_times(p, product, power)] = scaled
    return result


def ratio(form, difference):
    """Return (product, coefficient) of ``form / difference``, or None if the quotient is not a single product."""
    if not difference or len(form) != len(difference):
        return None
    pivot, scale = next(iter(difference.items()))
    for product, coefficient in form.items():
        multiplier = _multiply_coefficients(coefficient, 1 / scale)
        if multiplier is None:
            continue
        quotient = {_times(product, pivot, -1): multiplier}
        if _scale(difference, quotient) == form:
            return next(iter(quotient.items()))
    return None


def _within_budget(form):
    return form is not None and len(form) <= _LARGEST and all(
        abs(c.numerator) <= _MAX_COEFFICIENT and c.denominator <= _MAX_COEFFICIENT for c in form.values())


class SumForms:
    """Forms of the nodes of one expression graph. Factors are node numbers."""

    def __init__(self, graph, reachable, is_bool):
        self._graph, self._reachable = graph, reachable
        self._forms, self._factors = {}, {}
        self._is_bool = is_bool

    def __call__(self, index):
        for i in self._reachable(self._graph.nodes, (index,)):
            if i not in self._forms:
                self._forms[i] = self._form(i)
        return self._forms[index][1]

    def _sum(self, index, op, parts):
        if op == 'lit' and type(number := self._graph.literal(index)) in (int, float):
            return {_ONE: Fraction(repr(number))} if number else {}
        if op == 'sub':
            return subtract(*parts)
        if op == 'add':
            return subtract(parts[0], subtract({}, parts[1]))
        if op == 'neg':
            return subtract({}, parts[0])
        if op == 'pos':
            return parts[0]
        return self._product(op, parts)

    @staticmethod
    def _product(op, parts):
        if op == 'mul' and min(map(len, parts)) == 1:
            single, other = sorted(parts, key=len)
            return _scale(other, single)
        if op == 'div' and len(parts[1]) == 1:
            return _scale(parts[0], parts[1], -1)
        return None

    def _form(self, index):
        op, args, payload = self._graph.nodes[index]
        parts = [self._forms[arg][1] for arg in args]
        form = None if op in ('add', 'mul') and self._is_bool(index) else self._sum(index, op, parts)
        # Compare species reads independently of their floor.
        key = op, tuple(self._forms[arg][0] for arg in args), None if op == 'clip' else payload
        factor = self._factors.setdefault(key, index)
        if not _within_budget(form):
            form = {frozenset(((factor, 1),)): Fraction(1)}
        return factor, form
