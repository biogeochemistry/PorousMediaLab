"""Pre-run numerical checks and discrete mass-balance reports."""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from math import inf, isfinite

import numpy as np


_STABILITY_TOL = 1e-12
_REAL_AXIS_LIMIT = {'rk4': 2.785293563405945, 'butcher5': 3.386493126653682}
_STABILITY_COEFFICIENTS = {
    'rk4': (1, 1, 1 / 2, 1 / 6, 1 / 24),
    'butcher5': (1, 1, 1 / 2, 1 / 6, 1 / 24, 1 / 120, 1 / 640),
}
_QUANTITIES = {'peclet': 'cell Peclet', 'courant': 'Courant'}
_EXIT_RADII = np.linspace(0, 10, 4001)


def stability_function(method, z):
    """Return the scalar test-equation amplification of an explicit step."""
    return np.polynomial.polynomial.polyval(z, _STABILITY_COEFFICIENTS[method])


def first_exit(method, direction):
    """Find the first exit from the stability region along a unit eigenvalue ray."""
    if direction == -1:
        return _REAL_AXIS_LIMIT[method]
    threshold = 1 + _STABILITY_TOL
    unstable = np.flatnonzero(
        np.abs(stability_function(method, _EXIT_RADII * direction)) > threshold)
    if not unstable.size:
        return inf
    k = unstable[0]
    low, high = _EXIT_RADII[k - 1:k + 1]
    for _ in range(60):
        mid = (low + high) / 2
        if abs(stability_function(method, mid * direction)) > threshold:
            high = mid
        else:
            low = mid
    return float(low)


def _quantity_label(quantity):
    return _QUANTITIES.get(quantity, quantity.replace('_', ' '))


def _number(value):
    return '-' if value is None else f'{value:.4g}'


def _suffix(unit, template=' {}'):
    return '' if unit is None else template.format(unit)


def _limits(dx_max, dt_max, length_unit=None, time_unit=None, *, spatial_label='dx'):
    return [f'{name} <= {value:.4g}{_suffix(unit)}'
            for name, value, unit in ((spatial_label, dx_max, length_unit), ('dt', dt_max, time_unit))
            if value is not None and isfinite(value)]


def _table(rows):
    columns = zip(*rows)
    widths = [max(map(len, column)) for column in columns]
    return '\n'.join('  '.join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()
                     for row in rows)


@dataclass(frozen=True)
class CheckItem:
    """One numerical limit or accuracy guideline."""

    species: str | None
    quantity: str
    value: float
    limit: float
    kind: str
    ok: bool | None
    dx_max: float | None
    dt_max: float | None
    node: int | None = None
    note: str = ''

    def _row(self):
        failed_status = 'FAIL' if self.kind == 'stability' else 'advice'
        status = {True: 'ok', False: failed_status, None: 'n/a'}[self.ok]
        return (self.species or '-', _quantity_label(self.quantity), _number(self.value),
                _number(self.limit), status, _number(self.dx_max), _number(self.dt_max))


@dataclass(frozen=True)
class UnusedNames:
    """Rates and constants in definition order that no expression references."""

    rates: tuple[str, ...] = ()
    constants: tuple[str, ...] = ()

    def __bool__(self):
        return bool(self.rates or self.constants)

    def message(self):
        groups = [f"{label} {', '.join(map(repr, names))}"
                  for label, names in (('rates', self.rates), ('constants', self.constants))
                  if names]
        return ("No rates, dcdt or functions expression uses " + '; '.join(groups)
                + ". Remove them, or ignore UnusedNameWarning if they are intentional.")


@dataclass(frozen=True)
class NumericalCheck:
    """Numerical limits estimated at the initial or committed model state."""

    dt: float
    dx: float | None
    items: tuple[CheckItem, ...]
    dx_max: float
    dt_max: float
    unused_rates: tuple[str, ...] = ()
    unused_constants: tuple[str, ...] = ()
    length_unit: str | None = None
    time_unit: str | None = None
    spacing_range: tuple[float, float] | None = None

    @property
    def ok(self) -> bool:
        return not any(item.kind == 'stability' for item in self.failed())

    def failed(self) -> tuple[CheckItem, ...]:
        """Return violated stability limits and accuracy guidelines."""
        return tuple(item for item in self.items if item.ok is False)

    def summary(self) -> str:
        failures = [item for item in self.failed() if item.kind == 'stability']
        if not failures:
            return 'All numerical limits satisfied.'
        count = len(failures)
        label = 'limit' if count == 1 else 'limits'
        spatial_label = 'dx' if self.spacing_range is None else 'spacing'
        return f'{count} stability {label} violated: ' + '; '.join(
            _failure(item, self.length_unit, self.time_unit, spatial_label=spatial_label)
            for item in failures)

    def __str__(self) -> str:
        grid = f', dx = {self.dx:.4g}{_suffix(self.length_unit)}' if self.dx is not None else ''
        spatial_label = 'dx'
        if self.spacing_range is not None:
            lo, hi = self.spacing_range
            grid = f', spacing = {lo:.4g} to {hi:.4g}{_suffix(self.length_unit)}'
            spatial_label = 'spacing'
        header = ('species', 'quantity', 'value', 'limit', 'status',
                  'dx_max' + _suffix(self.length_unit, ' [{}]'), 'dt_max' + _suffix(self.time_unit, ' [{}]'))
        rows = [header, *(item._row() for item in self.items)]
        notes = [f'{item.species or "-"} {_quantity_label(item.quantity)}: {item.note}'
                 for item in self.items if item.note]
        limits = ', '.join(_limits(self.dx_max, self.dt_max, self.length_unit, self.time_unit,
                                   spatial_label=spatial_label) + [
            f'{name}: no limit' for name, value in ((spatial_label, self.dx_max), ('dt', self.dt_max))
            if not isfinite(value)])
        unused = UnusedNames(self.unused_rates, self.unused_constants)
        return '\n'.join([f'Numerical check (dt = {self.dt:.4g}{_suffix(self.time_unit)}{grid})',
                          _table(rows), *notes, f'Stability limits: {limits}.',
                          *([unused.message()] if unused else [])])

    __repr__ = __str__


def _failure(item, length_unit=None, time_unit=None, *, spatial_label='dx'):
    species = f'{item.species} ' if item.species is not None else ''
    label = f'{species}{_quantity_label(item.quantity)}'
    if item.note:
        return f'{label} ({item.note})'
    limits = _limits(item.dx_max, item.dt_max, length_unit, time_unit, spatial_label=spatial_label)
    advice = f' ({", ".join(limits)})' if limits else ''
    if item.quantity == 'reaction_step':
        return f'{label} is unstable{advice}'
    return f'{label} {item.value:.4g} > {item.limit:.4g}{advice}'


@dataclass(frozen=True, eq=False)
class SpeciesBalance:
    """Inventory change, signed exchanges and numerical residual for one species."""

    species: str
    start: float | np.ndarray
    end: float | np.ndarray
    top_flux: float
    bottom_flux: float
    boundary_in: float
    boundary_out: float
    nonlocal_: float
    reaction: float | np.ndarray
    clamp: float | np.ndarray
    henry: float | np.ndarray
    acid_base: float | np.ndarray
    residual: float | np.ndarray
    scale: float | np.ndarray

    @property
    def relative_residual(self) -> float | np.ndarray:
        scale = np.asarray(self.scale)
        with np.errstate(all='ignore'):
            result = np.divide(np.abs(self.residual), scale,
                               out=np.zeros_like(scale), where=scale != 0)
        return float(result) if result.ndim == 0 else result


@dataclass(frozen=True, eq=False)
class MassBalance:
    """Discrete mass-balance snapshot over the steps committed since reset."""

    t_start: float
    t_end: float
    steps: int
    units: str
    species: Mapping[str, SpeciesBalance]
    unit: str | None = None
    time_unit: str | None = None

    def __getitem__(self, name) -> SpeciesBalance:
        return self.species[name]

    def closes(self, rtol: float = 1e-12) -> bool:
        return all(np.all(balance.relative_residual <= rtol) for balance in self.species.values())

    def __str__(self) -> str:
        rows = [('species', 'start', 'end', 'max relative residual')]
        for name, balance in self.species.items():
            rows.append((name, _amount(balance.start), _amount(balance.end),
                         _number(np.max(balance.relative_residual))))
        return (f'Mass balance (t = {self.t_start:.4g} to {self.t_end:.4g}{_suffix(self.time_unit)}, '
                f'{self.steps} steps)\n{self.units}{_suffix(self.unit, ", {}")}\n{_table(rows)}')

    __repr__ = __str__


def _amount(value):
    if isinstance(value, np.ndarray):
        return np.array2string(value, precision=4, threshold=6, max_line_width=1000)
    return _number(value)


def _zero_sum_tables():
    # NumPy fixes the sign of an all-zero sum. Record it once from NumPy itself.
    signs = (0.0, -0.0)
    single = tuple(float(np.sum(value)) for value in signs)
    sides = {}
    for top in (0.0, -0.0, 1.0, -1.0):
        for bottom in (0.0, -0.0, 1.0, -1.0):
            pair = np.asarray([top, bottom])
            # Keys use the classes of the values that enter max(., 0); only non-positive pairs reach it.
            if -top <= 0 and -bottom <= 0:
                sides[_zero_class(-top), _zero_class(-bottom), 'in'] = float(np.maximum(-pair, 0).sum())
            if top <= 0 and bottom <= 0:
                sides[_zero_class(top), _zero_class(bottom), 'out'] = float(np.maximum(pair, 0).sum())
    return single, sides


def _zero_class(value):
    if value:
        return 'x'
    return 'n' if math.copysign(1.0, value) < 0 else 'p'


def _side_total(a, b, key):
    # Sum of max(a, 0) and max(b, 0) for finite a and b, bitwise equal to the NumPy reduction.
    if a > 0:
        return a + b if b > 0 else a
    if b > 0:
        return b
    return _ZERO_SIDES[_zero_class(a), _zero_class(b), key]


def _scalar_total(value):
    return value if value else _ZERO_SINGLE[math.copysign(1.0, value) < 0]


def _flux_totals(top, bottom, exchange):
    if (type(top) is float and type(bottom) is float and type(exchange) is float
            and math.isfinite(top) and math.isfinite(bottom) and math.isfinite(exchange)):
        return (_scalar_total(top), _scalar_total(bottom), _side_total(-top, -bottom, 'in'),
                _side_total(top, bottom, 'out'), _scalar_total(exchange))
    return _flux_totals_numpy(top, bottom, exchange)


def _flux_totals_numpy(top, bottom, exchange):
    sides = np.asarray([top, bottom])
    return (float(np.sum(top)), float(np.sum(bottom)),
            float(np.maximum(-sides, 0).sum()), float(np.maximum(sides, 0).sum()),
            float(np.sum(exchange)))


_ZERO_SINGLE, _ZERO_SIDES = _zero_sum_tables()


def _species_balance(name, start, end, fluxes, sources):
    top, bottom, _, _, exchange = fluxes
    with np.errstate(all='ignore'):
        residual = (end - start) + (top + bottom) + exchange - sum(sources)
        throughput = abs(top) + abs(bottom) + abs(exchange) + sum(map(np.abs, sources))
        scale = np.maximum(np.maximum(np.abs(start), np.abs(end)), throughput)
    if isinstance(residual, np.ndarray):
        values = (start, end, *sources, residual, scale)
        start, end, *sources, residual, scale = (array.copy() for array in values)
        for array in (start, end, *sources, residual, scale):
            array.flags.writeable = False
    else:
        sources = tuple(map(float, sources))
        residual, scale = float(residual), float(scale)
    return SpeciesBalance(name, start, end, *fluxes, *sources, residual, scale)
