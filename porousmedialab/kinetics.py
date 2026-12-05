"""Rate-law string builders.

Use the returned expression after a multiplication sign, for example
``'k * OM * ' + monod('O2', 'Km_O2')``.
"""

import keyword
from math import isfinite
from numbers import Real

__all__ = ['inhibition', 'monod']


def _identifier(value, argument):
    if isinstance(value, str) and value.isidentifier() and not keyword.iskeyword(value):
        return value
    raise ValueError(f"{argument} must be a species or constant name, got {value!r}")


def _half_saturation(value):
    if isinstance(value, str):
        return _identifier(value, 'half_sat')
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:
            number = float('inf')
        if isfinite(number) and number > 0:
            return repr(number)
    raise ValueError(f"half_sat must be a constant name or a positive finite number, got {value!r}")


def monod(species: str, half_sat: str | Real) -> str:
    """Return ``'species / (half_sat + species)'``."""
    name, km = _identifier(species, 'species'), _half_saturation(half_sat)
    return f'{name} / ({km} + {name})'


def inhibition(species: str, half_sat: str | Real) -> str:
    """Return ``'half_sat / (half_sat + species)'``."""
    name, km = _identifier(species, 'species'), _half_saturation(half_sat)
    return f'{km} / ({km} + {name})'
