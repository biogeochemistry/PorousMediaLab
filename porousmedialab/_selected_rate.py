"""Let where() ignore an invalid value that it does not select. A NaN in a condition is invalid, as in reaction_ir."""

import ast
import functools
import types

import numpy as np


class InvalidRate(FloatingPointError):
    """A used rate is NaN. The argument is its position, or missing if Python needs the truth of a NaN condition."""


class _Partial(np.lib.mixins.NDArrayOperatorsMixin):
    """A value and the cells where every condition in it is valid."""

    def __init__(self, value, valid):
        self.value, self.valid = value, valid

    def __array__(self, dtype=None, copy=None):
        return np.where(self.valid, self.value, np.nan)

    def __float__(self):
        return float(self.__array__())

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        values, valid = zip(*map(_parts, inputs))
        return _Partial(getattr(ufunc, method)(*values, **kwargs), functools.reduce(np.logical_and, valid))

    def __array_function__(self, *args):  # for example clip()
        raise InvalidRate

    __bool__ = __array_function__  # if, and, or, not


def _parts(x):
    return (x.value, x.valid) if isinstance(x, _Partial) else (x, True)


def _check(value, *operands):
    """Return ``value``, invalid where an operand is NaN."""
    value, valid = _parts(value)
    for operand, known in map(_parts, operands):
        valid = valid & known & ~np.isnan(operand)
    return value if valid.all() else _Partial(value, valid)


def _where(condition, yes, no):
    (chosen, known), (yes, yes_valid), (no, no_valid) = map(_parts, (condition, yes, no))
    return _check(_Partial(np.where(chosen, yes, no), known & np.where(chosen, yes_valid, no_valid)), chosen)


def _test(function, *operands, **options):
    return _check(function(*(_parts(operand)[0] for operand in operands), **options), *operands)


def _isclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False):
    return _test(np.isclose, a, b, rtol, atol, equal_nan=equal_nan)


_TESTS = ('equal', 'not_equal', 'greater', 'greater_equal', 'less', 'less_equal',
          'logical_and', 'logical_or', 'logical_xor', 'logical_not')
_NUMPY = {'isclose': _isclose, **{name: functools.partial(_test, getattr(np, name)) for name in _TESTS}}
_NAMES = {'.check': _check, 'where': _where, 'np': types.SimpleNamespace(**{**vars(np), **_NUMPY, 'where': _where})}


class _CheckComparisons(ast.NodeTransformer):
    def visit_Compare(self, node):
        self.generic_visit(node)
        return ast.Call(ast.Name('.check', ast.Load()), [node, node.left, *node.comparators], [])


@functools.lru_cache(maxsize=32)
def _checked_code(source):
    return compile(ast.fix_missing_locations(_CheckComparisons().visit(ast.parse(source))), '<pml-checked>', 'exec')


def selected(rate, source):
    """Return ``rate`` that evaluates a state again after an invalid operation and stops only if a used value is NaN."""
    checked = {}  # the second form of the rate, built when it is needed

    def evaluate(t, y):
        try:
            return rate(t, y)
        except FloatingPointError as error:
            if not checked:
                exec(_checked_code(source), {**rate.__globals__, **_NAMES}, checked)
            try:
                with np.errstate(invalid='ignore'):
                    result = checked[rate.__name__](t, y)
            except InvalidRate:
                raise
            except Exception:  # an expression that _Partial does not support, for example (A > B).sum()
                raise error from None
        invalid = np.flatnonzero(np.isnan(result))
        if invalid.size:
            raise InvalidRate(int(invalid[0]))
        return result

    return evaluate
