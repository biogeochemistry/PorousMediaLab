"""Declared model units and exact conversion between common units.

A unit string is a product of symbols, optionally followed by divisions:
``'cm2/yr'``, ``'mmol/m2/d'``, ``'mmol m-2 d-1'``, ``'1/s'``. Multiplication
(a space, ``*`` or ``·``) is allowed before the first ``/`` only, so
write ``'cm*mmol/L'`` for the product of ``'cm'`` and ``'mmol/L'``. A symbol may
carry an integer exponent: ``m2``, ``m^2``, ``s-1``, ``s^-1``, ``cm³``.

Conversion factors are exact rationals. A year (``yr``, ``y``, ``a``) is the
Julian year of 365.25 days (31 557 600 s).
"""

import re
from collections.abc import Mapping
from fractions import Fraction
from functools import lru_cache

import numpy as np

__all__ = ['convert']

# Dimension exponents in the order (length, time, amount, mass).
_LENGTH, _TIME, _AMOUNT, _MASS = (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)
_VOLUME = (3, 0, 0, 0)
_MOLAR = (-3, 0, 1, 0)
_YEAR = 36525 * 864  # 365.25 d * 86 400 s/d


def _table():
    entries = {}
    groups = (
        (_LENGTH, {'km': 1000, 'm': 1, 'dm': Fraction(1, 10), 'cm': Fraction(1, 100),
                   'mm': Fraction(1, 10**3), 'um': Fraction(1, 10**6), 'nm': Fraction(1, 10**9)}),
        (_TIME, {'s': 1, 'min': 60, 'h': 3600, 'hr': 3600, 'd': 86400, 'day': 86400,
                 'yr': _YEAR, 'y': _YEAR, 'a': _YEAR}),
        (_AMOUNT, {'mol': 1, 'mmol': Fraction(1, 10**3), 'umol': Fraction(1, 10**6),
                   'nmol': Fraction(1, 10**9), 'pmol': Fraction(1, 10**12)}),
        (_MASS, {'kg': 1000, 'g': 1, 'mg': Fraction(1, 10**3), 'ug': Fraction(1, 10**6),
                 'ng': Fraction(1, 10**9)}),
        (_VOLUME, {'L': Fraction(1, 10**3), 'l': Fraction(1, 10**3), 'mL': Fraction(1, 10**6),
                   'ml': Fraction(1, 10**6), 'uL': Fraction(1, 10**9), 'ul': Fraction(1, 10**9)}),
        (_MOLAR, {'M': 1000, 'mM': 1, 'uM': Fraction(1, 10**3), 'nM': Fraction(1, 10**6)}),
    )
    for dimension, symbols in groups:
        entries.update({name: (Fraction(factor), dimension) for name, factor in symbols.items()})
    return entries


_SYMBOLS = _table()
_DIMENSION_NAMES = ('length', 'time', 'amount', 'mass')
_DECLARABLE = {
    'length': (_LENGTH,),
    'time': (_TIME,),
    'concentration': (_MOLAR, (-3, 0, 0, 1), (0, 0, 1, -1)),
}
_TRANSLATE = str.maketrans({'µ': 'u', 'μ': 'u', '·': '*', '⁻': '-', '¹': '1', '²': '2', '³': '3',
                            '⁴': '4', '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9', '⁰': '0'})
_TERM = re.compile(r'([A-Za-z]+)(?:\^?(-?[1-9][0-9]*))?')
_PRODUCT = re.compile(r'\s*\*\s*|\s+')


def _term(text, unit):
    match = _TERM.fullmatch(text)
    if match is None or match[1] not in _SYMBOLS:
        raise ValueError(f"Unknown unit {unit!r}: cannot read {text!r}. "
                         f"Known symbols: {', '.join(_SYMBOLS)}")
    factor, dimension = _SYMBOLS[match[1]]
    power = int(match[2] or 1)
    return factor ** power, tuple(power * d for d in dimension)


def _parse(unit):
    """Return the exact factor and dimension relative to m, s, mol and g."""
    if not isinstance(unit, str):
        raise TypeError(f"A unit must be a string, got {type(unit).__name__}")
    return _parse_string(str(unit))


@lru_cache(maxsize=256)
def _parse_string(unit):
    head, *tail = unit.translate(_TRANSLATE).split('/')
    head = head.strip()
    numerator = [] if head in ('', '1') else _PRODUCT.split(head)
    if not numerator and not tail:
        raise ValueError(f"Unknown unit {unit!r}: the unit is empty")
    terms = [(_term(text, unit), 1) for text in numerator]
    terms += [(_term(text.strip(), unit), -1) for text in tail]
    factor, dimension = Fraction(1), (0, 0, 0, 0)
    for (term_factor, term_dimension), sign in terms:
        factor *= term_factor ** sign
        dimension = tuple(a + sign * b for a, b in zip(dimension, term_dimension))
    return factor, dimension


def _describe(dimension):
    parts = [name if power == 1 else f'{name}^{power}'
             for name, power in zip(_DIMENSION_NAMES, dimension) if power]
    return ' '.join(parts) or 'dimensionless'


def _scale(value, factor):
    """Apply the factor using float64 multiplication or reciprocal division."""
    array = np.asarray(value, dtype=np.float64)
    if factor.denominator == 1:
        result = array * float(factor.numerator)
    elif factor.numerator == 1:
        result = array / float(factor.denominator)
    else:
        result = array * float(factor)
    return float(result) if result.ndim == 0 else result


def convert(value, from_unit, to_unit):
    """Convert a scalar or array between two units of the same dimension.

    Returns a Python float for scalar input and a new float64 array otherwise.
    A year is the Julian year (365.25 days).

    Raises ValueError for an unknown unit or a dimension mismatch. Molar and
    mass concentrations have different dimensions (no molar mass is assumed).
    """
    source, source_dimension = _parse(from_unit)
    target, target_dimension = _parse(to_unit)
    if source_dimension != target_dimension:
        raise ValueError(f"Cannot convert {from_unit!r} ({_describe(source_dimension)}) "
                         f"to {to_unit!r} ({_describe(target_dimension)})")
    return _scale(value, source / target)


def declare(units, keys, owner):
    """Validate a units= mapping and return a plain dict in the order of keys."""
    if units is None:
        return {}
    if not isinstance(units, Mapping):
        raise TypeError(f"units must be a mapping such as dict(time='yr') or None, "
                        f"got {type(units).__name__}")
    for key, value in units.items():
        if key not in keys:
            raise ValueError(f"{owner} units accept {', '.join(map(repr, keys))}; got {key!r}")
        if not isinstance(value, str):
            raise TypeError(f"units[{key!r}] must be a string, got {type(value).__name__}")
        dimension = _parse(value)[1]
        if dimension not in _DECLARABLE[key]:
            expected = ' or '.join(map(_describe, _DECLARABLE[key]))
            raise ValueError(f"units[{key!r}] = {value!r} has dimension {_describe(dimension)}; "
                             f"expected {expected}")
    return {key: units[key] for key in keys if key in units}


def _declared(declared, name, from_unit):
    unit = declared.get(name)
    if unit is None:
        raise ValueError(f"Cannot convert {from_unit!r} to model units: no {name} unit is "
                         f"declared. Pass to_unit explicitly.")
    return _parse(unit)


def to_model(value, from_unit, declared):
    """Convert value from from_unit into the declared model units."""
    source, dimension = _parse(from_unit)
    length, time, amount, mass = dimension
    target = Fraction(1)
    if amount or mass:
        factor, (c_length, _, c_amount, c_mass) = _declared(declared, 'concentration', from_unit)
        power = amount if c_amount else mass
        if (power * c_amount, power * c_mass) != (amount, mass):
            raise ValueError(f"Cannot convert {from_unit!r} ({_describe(dimension)}) "
                             f"to model units: the concentration {declared['concentration']!r} "
                             f"has a different amount or mass basis")
        target = factor ** power
        length -= power * c_length
    for name, power in (('length', length), ('time', time)):
        if power:
            target *= _declared(declared, name, from_unit)[0] ** power
    return _scale(value, source / target)


def join(*units):
    """Return a product unit string such as 'cm*mmol/L', or None if any part is None."""
    if None in units:
        return None
    if len(units) == 1:
        return units[0]
    # Put every numerator before the first slash so the product can be parsed.
    parts = [unit.split('/') for unit in units]
    numerator = '*'.join(head for head, *_ in parts if head.strip() not in ('', '1'))
    return '/'.join([numerator, *(term for _, *tail in parts for term in tail)])


def per(unit, time):
    """Return 'unit/time', or None if either part is None."""
    return None if unit is None or time is None else f'{unit}/{time}'
