"""Private unit-label and grid-lookup helpers shared by plot and plotter."""

import math
import numpy as np

from porousmedialab.units import per


def _label(base, unit, legacy):
    """Return 'base, unit' for a declared unit, else the label used before units existed."""
    return legacy if unit is None else f'{base}, {unit}'


def _unit(lab, key, factor=1):
    """Declared unit of an axis, or None when undeclared or rescaled by factor."""
    return (getattr(lab, 'units', None) or {}).get(key) if factor == 1 else None


def _concentration_unit(lab, element=None):
    elements = element if isinstance(element, (list, tuple)) else (element,)
    if any(name in ('Temperature', 'pH') for name in elements):
        return None
    return _unit(lab, 'concentration')


def _rate_unit(lab, element=None, factor=1):
    return per(_concentration_unit(lab, element), _unit(lab, 'time', factor))


def _nearest_grid_index(grid, value, coordinate):
    lower, upper = grid[0], grid[-1]
    # Allow the rounding error in values such as 0.1 + 0.2 at the upper bound.
    lower_limit = math.nextafter(lower, -math.inf)
    upper_limit = math.nextafter(upper, math.inf)
    if not lower_limit <= value <= upper_limit:
        raise ValueError(f"{coordinate} {value} is outside [{lower}, {upper}]")
    return np.argmin(np.abs(grid - value))


def _default_sample_indices(count):
    """Return up to five evenly spaced integer indices across [0, count - 1]."""
    if count <= 0:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.round(np.linspace(0, count - 1, min(5, count))).astype(np.int64))
