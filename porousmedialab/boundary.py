"""Boundary-condition objects and private boundary input parsing."""

from dataclasses import dataclass
from math import inf, isfinite
from numbers import Real
from typing import ClassVar, NamedTuple

import numpy as np


class _Condition:
    __slots__ = ()
    kind: ClassVar[str]

    def __post_init__(self):
        parse_value(self.value, type(self).__name__)

    def __repr__(self):
        return f"{type(self).__name__}({self.value!r})"


@dataclass(frozen=True, repr=False)
class Fixed(_Condition):
    """Fixed concentration, C = value at the boundary, in species concentration units."""

    value: object
    kind: ClassVar[str] = 'dirichlet'


@dataclass(frozen=True, repr=False)
class Flux(_Condition):
    """Diffusive flux per bulk area per time, positive into either boundary.

    For downward depth x and capacity kappa, the flux is -kappa*D*dC/dx
    at the top and +kappa*D*dC/dx at the bottom.
    """

    value: object
    kind: ClassVar[str] = 'flux'


@dataclass(frozen=True, repr=False)
class TotalFlux(_Condition):
    """Diffusive plus advective flux per bulk area per time, positive inward.

    For downward depth x, velocity w and capacity kappa, the flux is
    -kappa*D*dC/dx + kappa*w*C at the top and its opposite at the bottom.
    """

    value: object
    kind: ClassVar[str] = 'total_flux'


@dataclass(frozen=True, repr=False)
class NoFlux(_Condition):
    """Zero diffusive flux, dC/dx = 0. Advection can still carry solute.

    Use TotalFlux(0) for a closed boundary under advection.
    """

    kind: ClassVar[str] = 'flux'
    value: ClassVar[float] = 0.0

    def __repr__(self):
        return 'NoFlux()'


def _finite_real(value, label, *, positive=False):
    if not _real(value):
        raise TypeError(f"Reservoir {label} must be a finite real number, got {value!r}")
    try:
        fval = float(value)
    except OverflowError:
        fval = inf
    if not isfinite(fval) or (positive and fval <= 0.0):
        qual = "positive finite" if positive else "finite"
        raise ValueError(f"Reservoir {label} must be a {qual} real number, got {value!r}")
    return fval


@dataclass(frozen=True, repr=False)
class Reservoir(_Condition):
    """Finite well-mixed top reservoir, H dC_top/dt = -J_top - J_irr + S (coupling='monolithic')."""

    height: float
    conc: float | None = None
    source: float = 0.0
    kind: ClassVar[str] = 'reservoir'

    def __post_init__(self):
        object.__setattr__(self, 'height', _finite_real(self.height, 'height', positive=True))
        if self.conc is not None:
            object.__setattr__(self, 'conc', _finite_real(self.conc, 'conc'))
        object.__setattr__(self, 'source', _finite_real(self.source, 'source'))

    def __repr__(self):
        return f"Reservoir(height={self.height!r}, conc={self.conc!r}, source={self.source!r})"


class Table(NamedTuple):
    times: np.ndarray
    values: np.ndarray


class Entry(NamedTuple):
    start: float
    kind: str
    value: object


def _real(value):
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_, np.timedelta64))


def _finite(value):
    try:
        return _real(value) and isfinite(value)
    except OverflowError:
        return False


def _real_vector(values):
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype.kind not in 'iuf':
        raise ValueError
    with np.errstate(over='ignore'):
        return array.astype(float, copy=True)


def _table(value, label):
    message = (f"Boundary table for {label} needs strictly increasing finite times "
               "and finite values of the same length")
    try:
        times, values = map(_real_vector, value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(message) from error
    if (times.size == 0 or times.shape != values.shape
            or not np.isfinite(times).all() or not np.isfinite(values).all()
            or np.any(times[1:] <= times[:-1])):
        raise ValueError(message)
    return Table(times, values)


def _check_domain(table, label, t):
    first, last = table.times[0], table.times[-1]
    if not first <= t <= last:
        raise ValueError(f"Boundary table for {label} covers [{first}, {last}] "
                         f"and cannot be evaluated at t={t!r}")


def _is_table(value):
    return isinstance(value, tuple) and len(value) == 2


def source_form(value):
    return callable(value) or _is_table(value)


def parse_value(value, label, span=None):
    if callable(value):
        return value
    if _is_table(value):
        table = _table(value, label)
        if span is not None:
            for t in span:
                _check_domain(table, label, t)
        return table
    if _finite(value):
        return value
    error = ValueError if _real(value) else TypeError
    raise error(f"Boundary value for {label} must be a finite real number, "
                f"a callable f(t) or a (times, values) table, got {value!r}")


def dynamic(value):
    return callable(value) or isinstance(value, Table)


def fixed(kind, value):
    return (Entry(-inf, kind, value),)


def is_fixed(entries):
    return entries is not None and entries[0].start == -inf


def keep_input(entries):
    """Retain schedules and dynamic values after applying a pending update."""
    return None if is_fixed(entries) and not dynamic(entries[0].value) else entries


def _check_schedule_item(item, message):
    if isinstance(item, Reservoir):
        raise ValueError(
            "Reservoir cannot be used in a boundary schedule; pass "
            "Reservoir(height=..., conc=..., source=...) to add_species() or set_boundary()")
    if not isinstance(item, (tuple, list)) or len(item) != 3:
        raise ValueError(message)
    start, kind, value = item
    if (isinstance(kind, str) and kind.lower() == 'reservoir') or isinstance(value, Reservoir):
        raise ValueError(
            "Reservoir cannot be used in a boundary schedule; pass "
            "Reservoir(height=..., conc=..., source=...) to add_species() or set_boundary()")
    return start, kind, value


def _parse_schedule(spec, label, t_now, span):
    message = (f"Boundary schedule for {label} must be a list of (t_start, kind, value) "
               "entries with strictly increasing finite t_start")
    entries = []
    previous = -inf
    for item in spec:
        start, kind, value = _check_schedule_item(item, message)
        if not _finite(start) or float(start) <= previous:
            raise ValueError(message)
        previous = float(start)
        entries.append(Entry(previous, kind, parse_value(value, label, span)))
    if not entries:
        raise ValueError(message)
    if entries[0].start > t_now:
        raise ValueError(f"Boundary schedule for {label} must start at or before t={t_now!r}")
    return tuple(entries)


def _reject_reservoir_kind(kind):
    if isinstance(kind, str) and kind.lower() == 'reservoir':
        raise ValueError(
            "Use Reservoir(height=..., conc=..., source=...) to configure a reservoir boundary")


def parse_side(spec, kind, label, t_now, span):
    if isinstance(spec, list):
        return _parse_schedule(spec, label, t_now, span)
    if isinstance(spec, Reservoir):
        raise ValueError(
            "Reservoir must be passed directly as top=Reservoir(height=..., conc=..., source=...)")
    if isinstance(spec, _Condition):
        kind, spec = spec.kind, spec.value
    elif isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[0], str):
        kind, spec = spec
    _reject_reservoir_kind(kind)
    return fixed(kind, parse_value(spec, label, span))


def in_force(entries, t0, t1):
    """Choose the kind for the whole window, excluding a switch at its end."""
    limit = t1 - 1e-6 * (t1 - t0)
    for entry in reversed(entries):
        if entry.start <= limit and (entry.start < t1 or t0 == t1):
            return entry
    return entries[0]


def _evaluate(source, label, t):
    if isinstance(source, Table):
        _check_domain(source, label, t)
        return float(np.interp(t, source.times, source.values))
    value = source(t)
    if not _finite(value):
        raise ValueError(f"Boundary value for {label} at t={t!r} must be a finite "
                         f"real number, got {value!r}")
    return float(value)


def levels(entry, label, t0, t1, cached):
    value = entry.value
    if not dynamic(value):
        return value, None, None
    if cached is not None and cached[0] is value and cached[1] == t0:
        start = cached[2]
    else:
        start = _evaluate(value, label, t0)
    end = start if t0 == t1 else _evaluate(value, label, t1)
    return start, end, (value, t1, end)
