"""Geometry for explicitly supplied Column nodes."""

from dataclasses import dataclass
import math
from numbers import Real

import numpy as np


_NODE_LIMIT = 1_000_000
_COUNT_GUARD = 1 - 1e-12
_NODE_LIMIT_ERROR = "stretched_grid would create more than 1000000 nodes; increase dx_min, dx_max or growth"
_GRID_PRECISION_ERROR = "stretched_grid cannot represent these spacings in float64"


def _readonly(array):
    return np.frombuffer(array.tobytes(), dtype=array.dtype)


def _node_array(nodes):
    message = "x must be a one-dimensional array of at least two finite real coordinates"
    try:
        raw = np.asarray(nodes)
    except Exception as error:
        raise ValueError(message) from error
    if raw.ndim != 1 or raw.size < 2 or raw.dtype.kind not in 'iuf':
        raise ValueError(message)
    with np.errstate(over='ignore', under='ignore'):
        x = raw.astype(np.float64, copy=True)
    if not np.all(np.isfinite(x)):
        raise ValueError(message)
    return x


def _invalid_faces(x, faces):
    return (faces <= x[:-1]) | (faces >= x[1:])


def _control_volumes(h, half):
    # Add before halving for subnormal intervals. Halve first when the
    # sum of two rounded spacings would overflow.
    with np.errstate(over='ignore', under='ignore'):
        total = h[:-1] + h[1:]
        interior = np.where(np.isfinite(total), total / 2, half[:-1] + half[1:])
    return np.r_[half[0], interior, half[-1]]


@dataclass(frozen=True, eq=False)
class ColumnGrid:
    x: np.ndarray
    h: np.ndarray
    volumes: np.ndarray
    faces: np.ndarray
    length: float
    key: tuple[str, tuple[int, ...], bytes]

    @classmethod
    def from_nodes(cls, nodes):
        x = _node_array(nodes)
        if x[0] != 0:
            raise ValueError(f"x[0] must be 0 (the top of the column), got {x[0]!r}; "
                             "shift the nodes with x - x[0]")
        nonincreasing = np.flatnonzero(x[1:] <= x[:-1])
        if nonincreasing.size:
            k = nonincreasing[0]
            raise ValueError(f"x must be strictly increasing, got x[{k+1}] = {x[k+1]!r} <= x[{k}] = {x[k]!r}")
        x[0] = 0.0
        h = np.diff(x)
        half = h / 2
        faces = x[:-1] + half
        invalid = np.flatnonzero(_invalid_faces(x, faces))
        if invalid.size:
            k = invalid[0]
            raise ValueError(f"x spacing is too small to place a face between x[{k}] and x[{k+1}]")
        volumes = _control_volumes(h, half)
        x = _readonly(x)
        return cls(x, _readonly(h), _readonly(volumes), _readonly(faces),
                   float(x[-1]), (x.dtype.str, x.shape, x.base))

    def __reduce__(self):
        return self.from_nodes, (self.x,)

    def stretch_ratio(self):
        with np.errstate(over='ignore'):
            return float(np.max(np.maximum(self.h[1:], self.h[:-1])
                                / np.minimum(self.h[1:], self.h[:-1]), initial=1.0))


def _real_float(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan


def _positive_number(name, value):
    number = _real_float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _grid_intervals(depth, spacing, available):
    count = depth / spacing * _COUNT_GUARD
    if count > available:
        raise ValueError(_NODE_LIMIT_ERROR)
    return math.ceil(count)


def _transition(start, length, dx_min, dx_max, growth):
    end, step = start, dx_min
    cap = dx_max / growth
    while end < length and step < dx_max:
        end += step
        yield end
        step = dx_max if step >= cap else step * growth


def _stretched_layout(length, dx_min, dx_max, growth, uniform_depth):
    available = _NODE_LIMIT - 1
    if growth == 1 or dx_min == dx_max or uniform_depth == length:
        return _grid_intervals(length, dx_min, available), 0, 0
    prefix = _grid_intervals(uniform_depth, dx_min, available)
    start = end = prefix * dx_min
    transition = 0
    for transition, end in enumerate(_transition(start, length, dx_min, dx_max, growth), start=1):
        if prefix + transition > available:
            raise ValueError(_NODE_LIMIT_ERROR)
    tail = _grid_intervals(max(0.0, length - end), dx_max, available - prefix - transition)
    return prefix, transition, tail


def _raw_grid(length, dx_min, dx_max, growth, layout):
    prefix, transition, tail = layout
    raw = np.empty(prefix + transition + tail + 1)
    raw[:prefix + 1] = np.arange(prefix + 1) * dx_min
    if transition:
        start = float(raw[prefix])
        raw[prefix + 1:prefix + transition + 1] = np.fromiter(
            _transition(start, length, dx_min, dx_max, growth), float, count=transition)
    if tail:
        raw[-tail:] = raw[prefix + transition] + np.arange(1, tail + 1) * dx_max
    return raw


def _check_stretched_grid(x, uniform_spacing, run, depth, dx_min, dx_max, growth):
    slack = 8 * math.ulp(float(x[-1]))
    h = np.diff(x)
    if not np.all(np.isfinite(x)) or np.any(h <= 0) or np.any(_invalid_faces(x, x[:-1] + h / 2)):
        raise ValueError(_GRID_PRECISION_ERROR)
    if h[0] > dx_min * (1 + 1e-12) + slack or h.max() > dx_max * (1 + 1e-12) + slack:
        raise ValueError(_GRID_PRECISION_ERROR)
    if np.any(np.maximum(h[1:], h[:-1]) > growth * (1 + 1e-12) * np.minimum(h[1:], h[:-1]) + slack):
        raise ValueError(_GRID_PRECISION_ERROR)
    if (np.any(np.abs(h[:run] - uniform_spacing) > 1e-12 * uniform_spacing + slack)
            or x[run] < depth - slack):
        raise ValueError(_GRID_PRECISION_ERROR)


def stretched_grid(length, dx_min, dx_max, growth=1.05, *, uniform_depth=0.0) -> np.ndarray:
    """Return depths from zero to length, refined near the top for Column.from_grid.

    The spacing is about dx_min down to uniform_depth, then grows by at
    most growth per interval up to dx_max. All depths use the same units.
    """
    L = _positive_number('length', length)
    lo = _positive_number('dx_min', dx_min)
    hi = _positive_number('dx_max', dx_max)
    ratio = _positive_number('growth', growth)
    if not lo <= hi <= L:
        raise ValueError(f"need dx_min <= dx_max <= length, got dx_min={dx_min!r}, dx_max={dx_max!r}, length={length!r}")
    if not 1 <= ratio <= 2:
        raise ValueError(f"growth must be in [1, 2], got {growth!r}")
    depth = _real_float(uniform_depth)
    if not 0 <= depth <= L:
        raise ValueError(f"uniform_depth must be a finite real number in [0, length], got {uniform_depth!r}")
    layout = _stretched_layout(L, lo, hi, ratio, depth)
    prefix, transition, _ = layout
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        raw = _raw_grid(L, lo, hi, ratio, layout)
        if not np.all(np.isfinite(raw)):
            raise ValueError(_GRID_PRECISION_ERROR)
        factor = L / raw[-1]
        x = factor * raw
        if not np.all(np.isfinite(x)):
            raise ValueError(_GRID_PRECISION_ERROR)
        x[0], x[-1] = 0.0, L
        _check_stretched_grid(x, factor * lo, prefix + bool(transition), factor * depth, lo, hi, ratio)
    return x


def inward_derivative_weights(grid, order, at_top):
    x = grid.x
    distances = x[1:order + 1] if at_top else x[-1] - x[-2:-order - 2:-1]
    scale = distances[-1]
    z = distances / scale
    weights = np.empty(order)
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        for j in range(order):
            others = np.delete(z, j)
            weights[j] = np.prod(-others / (z[j] - others)) / (scale * z[j])
    if not np.all(np.isfinite(weights)):
        raise ValueError("x spacing cannot represent the requested flux stencil weights")
    return weights
