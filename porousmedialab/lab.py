""" PorousMediaLab super class. Contains all the main methods.
"""

from collections import ChainMap
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
from inspect import currentframe
import keyword
from math import inf, isfinite, isnan
from numbers import Real
import operator
import time
from types import MappingProxyType
import warnings

import numpy as np

import porousmedialab.desolver as desolver
import porousmedialab.equilibriumsolver as equilibriumsolver
import porousmedialab.phcalc as phcalc
from porousmedialab import _time_events
from porousmedialab.diagnostics import (
    CheckItem, MassBalance, NumericalCheck, UnusedNames, _REAL_AXIS_LIMIT, _STABILITY_TOL,
    _flux_totals, _limits, _species_balance, first_exit, stability_function,
)
from porousmedialab._selected_rate import InvalidRate, selected
from porousmedialab.dotdict import DotDict
import porousmedialab.saver as saver
from porousmedialab import (
    _argument_floor, _implicit_ph, _monolithic, expressions, phase, reaction_backend, reaction_ir, rosenbrock,
)
from porousmedialab import stoichiometry
from porousmedialab import units as _units_module


_EXPRESSION_NAMESPACE = desolver.expression_namespace()
_RESERVED_SPECIES_NAMES = frozenset((*expressions.GENERATED_LOCALS, 'TIME')).union(
    _EXPRESSION_NAMESPACE, _EXPRESSION_NAMESPACE['__builtins__'])

# Lab.dynamic_functions entries owned by create_dynamic_functions.
_LEGACY_ODE_FUNCTION_KEYS = ('dydt_str', 'dydt', 'solver', 'depth_constants',
                             'dydt_vectorized_str', 'dydt_vectorized')
_BATCHED_FUNCTION_KEYS = (
    'batched_stiff', 'batched_stiff_fallback', 'stored_floors', 'reaction_lowering', 'reaction_params',
    'monolithic_lowering', 'monolithic_workspace', 'monolithic_scc',
    'monolithic_banded_solver', 'monolithic_uniform_grid', 'monolithic_time_functions',
)
_ODE_FUNCTION_KEYS = _LEGACY_ODE_FUNCTION_KEYS + _BATCHED_FUNCTION_KEYS
_ACID_BASE_CONSTANT_KEYS = frozenset(('pKa', 'pKw', 'conc_to_molar'))
_NEGATIVE_POLICIES = ('clip', 'raise', 'allow')
# LSODA can leave a smooth depletion tens of solver tolerances below zero.
_ADAPTIVE_RUN_OUT_TOLERANCES = 30


def _reaction_warning_stacklevel():
    frame = currentframe()
    level = 0
    while frame is not None and frame.f_globals.get('__name__', '').startswith('porousmedialab.'):
        level += 1
        frame = frame.f_back
    return max(1, level)


class NumericalInstabilityError(RuntimeError):
    """Raised when a simulation hits a floating point instability."""

    def __init__(self, message, *, species=None, node=None, x=None, value=None,
                 time_index=None, time=None, dx_max=None, dt_max=None):
        super().__init__(message)
        self.species, self.node, self.x, self.value = species, node, x, value
        self.time_index, self.time = time_index, time
        self.dx_max, self.dt_max = dx_max, dt_max

    def __reduce__(self):
        return type(self), (str(self),), self.__dict__


class MonolithicSolverError(NumericalInstabilityError):
    """Raised when the monolithic coupled solver fails to complete a step."""

    _work = None    # counters of the failed solve

    def __init__(self, message, *, reason=None, time=None, step_size=None,
                 species=None, node=None):
        super().__init__(message, species=species, node=node, time=time)
        self.reason = reason
        self.step_size = step_size


# Round-off of one transport stage lowers an even profile by up to a few 1e-10 of its value (for D * dt / dx**2 up to ~1e6).
_HELD_ROUND_OFF = 1 + 1e-9


class NegativeConcentrationError(ValueError):
    """A species fell below the negative tolerance of a simulation stage."""

    def __init__(self, message, *, species=None, node=None, value=None, stage=None,
                 time_index=None, time=None, tolerance=None, entries=None):
        super().__init__(message)
        self.species, self.node, self.value, self.stage = species, node, value, stage
        self.time_index, self.time = time_index, time
        self.tolerance, self.entries = tolerance, entries

    def __reduce__(self):
        return type(self), (str(self),), self.__dict__


@dataclass(frozen=True)
class ClampCount:
    """Snapshot of reaction endpoint corrections since the last reset."""

    total: int = 0
    by_species: Mapping[str, int] = field(default_factory=dict)
    beyond_tolerance: int = 0
    max_correction: float = 0.0
    floor_lifts: int = 0
    ceiling_clips: int = 0


@dataclass
class _ClampTally:
    by_species: dict = field(default_factory=dict)
    beyond_tolerance: int = 0
    max_correction: float = 0.0
    floor_lifts: int = 0
    ceiling_clips: int = 0

    def snapshot(self):
        return ClampCount(total=sum(self.by_species.values()), by_species=self.by_species.copy(),
                          beyond_tolerance=self.beyond_tolerance, max_correction=self.max_correction,
                          floor_lifts=self.floor_lifts, ceiling_clips=self.ceiling_clips)


_EMPTY_MAPPING = MappingProxyType({})


def _empty_mapping():
    return _EMPTY_MAPPING


@dataclass(frozen=True, eq=False)
class StepReport:
    """Inventory and time-integrated exchanges for one committed step."""

    t0: float
    t1: float
    dt: float
    step_index: int
    inventory_start: Mapping[str, float | np.ndarray]
    inventory_end: Mapping[str, float | np.ndarray]
    top_flux: Mapping[str, float]
    top_advective: Mapping[str, float]
    bottom_flux: Mapping[str, float]
    bottom_advective: Mapping[str, float]
    nonlocal_: Mapping[str, float]
    reaction_amounts: Mapping[str, float | np.ndarray]
    clamp_amounts: Mapping[str, float | np.ndarray]
    henry_amounts: Mapping[str, float | np.ndarray]
    acid_base_amounts: Mapping[str, float | np.ndarray]
    clamp_count: int
    clamp_counts: ClampCount
    reaction_solver_stats: rosenbrock.ReactionSolverStats | None
    rate_amounts: Mapping[str, float] = field(default_factory=_empty_mapping)
    monolithic_solver_stats: _monolithic.MonolithicSolverStats | None = None
    reservoir_top: Mapping[str, float] | None = None
    reservoir_delta: Mapping[str, float] | None = None


@dataclass(frozen=True, eq=False)
class StepState:
    """Picklable checkpoint for a compatible streaming model in this version."""

    schema: tuple
    current_time: float
    step_index: int
    slot_times: np.ndarray
    last_width: float
    started: bool
    acid_base_ready: bool
    profiles: dict
    species_slots: dict
    diagnostic_slots: dict
    estimated_rates: dict
    bindings: dict
    ph_state: tuple
    reaction_solver_stats: rosenbrock.ReactionSolverStats | None
    clamp_counts: ClampCount | None
    boundary: dict
    monolithic_solver_stats: _monolithic.MonolithicSolverStats | None = None
    reservoir_pending: dict | None = None


_SLOT_FIELDS = ('concentration', 'rates', 'alpha')
_STREAM_STRUCTURE_ERROR = "streaming model structure changed. Call reset() before stepping"


def _copy_slots(entries):
    return {name: {key: entry[key].copy() for key in _SLOT_FIELDS if key in entry}
            for name, entry in entries.items()}


def _profile_replacement(values, shape):
    profile = np.asarray(values)
    if profile.dtype.kind in 'cMm' or (
        profile.dtype.kind == 'O' and any(
            value is None or np.asarray(value).dtype.kind in 'cMm' for value in profile.flat
        )
    ):
        raise TypeError("new_profile must contain real numbers")
    candidate = np.empty(shape)
    candidate[...] = profile
    return candidate


def _matches_array(row, shape):
    return (isinstance(row, np.ndarray) and row.shape == shape
            and row.dtype == np.float64 and np.isfinite(row).all())


def _matches_arrays(values, names, shape):
    return (isinstance(values, Mapping) and values.keys() == set(names)
            and all(_matches_array(row, shape) for row in values.values()))


def _matches_slots(slots, fields, shape):
    return (isinstance(slots, Mapping) and slots.keys() == fields.keys()
            and all(_matches_arrays(slots[name], keys, shape) for name, keys in fields.items()))


def _matches_boundary_window(window):
    if not isinstance(window, tuple) or len(window) != 2:
        return False
    history, pending = window
    return (isinstance(history, tuple) and len(history) in (4, 5)
            and all(_matches_boundary_values(row, 2) for row in history)
            and _matches_boundary_values(pending, len(history)))


def _matches_boundary_values(values, size):
    return (isinstance(values, tuple) and len(values) == size
            and all(_checkpoint_real(value) for value in values))


def _checkpoint_real(value, *, allow_nan=False):
    try:
        value = _clock_time(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return isfinite(value) or (allow_nan and isnan(value))


def _write_slots(entries, slots):
    for name, fields in slots.items():
        for key, values in fields.items():
            entries[name][key][:] = values


def _streaming_grid(tstart, tend):
    message = "streaming requires finite tstart and tend with tend >= tstart"
    try:
        start, end = (_clock_time(value) for value in (tstart, tend))
    except (TypeError, ValueError, OverflowError):
        raise ValueError(message) from None
    if not -np.inf < start <= end < np.inf:
        raise ValueError(message)
    return np.array([start, start])


def _clock_time(value):
    if not isinstance(value, Real) or isinstance(value, (bool, np.timedelta64)):
        raise ValueError
    return float(value)


def _merge_reaction_stats(previous, step):
    if previous is None or step is None:
        return previous if step is None else step
    maxima = ('max_node_attempts', 'max_clip_correction')
    route = ('last_route', 'last_fallback_reason', 'last_backend', 'last_backend_fallback')
    fields = {name: value + getattr(previous, name)
              for name, value in vars(step).items() if name not in (*maxima, *route)}
    fields.update({name: max(getattr(previous, name), getattr(step, name)) for name in maxima})
    return replace(step, **fields)


def _merge_clamp_counts(previous, step):
    if step is None:
        step = previous
    elif previous is not None:
        counts = previous.by_species.copy()
        for name, count in step.by_species.items():
            counts[name] = counts.get(name, 0) + count
        return _ClampTally(counts, previous.beyond_tolerance + step.beyond_tolerance,
                           max(previous.max_correction, step.max_correction),
                           previous.floor_lifts + step.floor_lifts,
                           previous.ceiling_clips + step.ceiling_clips)
    if step is None:
        return None
    return _ClampTally(dict(step.by_species), step.beyond_tolerance, step.max_correction,
                       step.floor_lifts, step.ceiling_clips)


def _reported_amounts(names, values):
    if values.ndim == 1:
        return MappingProxyType(dict(zip(names, map(float, values))))
    amounts = {}
    for name, row in zip(names, values):
        row = row.copy()
        row.flags.writeable = False
        amounts[name] = row
    return MappingProxyType(amounts)


_BALANCE_SOURCES = ('reaction_amounts', 'clamp_amounts', 'henry_amounts', 'acid_base_amounts')
_ZERO_FLUX_TOTALS = (0.0,) * 5


class _StepLedger:
    def __init__(self, names, N, weights, profiles=None):
        self.names = names
        self.weights = weights
        self.rows = {name: row for row, name in enumerate(names)}
        shape = (len(names), N) if weights is None else (len(names),)
        if profiles is not None:
            self.initial = self.inventory(profiles, N)
        self.reaction_amounts = np.zeros(shape)
        self.clamp_amounts = np.zeros(shape)
        self.henry_amounts = np.zeros(shape)
        self.acid_base_amounts = np.zeros(shape)
        self.rate_amounts = None
        self.monolithic_solver_stats = None
        self.reservoir_top = None
        self.reservoir_delta = None

    def inventory(self, profiles, N):
        rows = np.asarray([profiles[name] for name in self.names]).reshape(len(self.names), N)
        with np.errstate(all='ignore'):
            return self._reduce(rows)

    def reaction(self, names, initial, raw, result):
        # The generated states are appended after the registered species.
        count = len(self.names)
        if names[:count] != self.names:
            order = [names.index(name) for name in self.names]
            initial, raw, result = initial[order], raw[order], result[order]
        else:
            initial, raw, result = initial[:count], raw[:count], result[:count]
        with np.errstate(all='ignore'):
            self.reaction_amounts += self._reduce(raw - initial)
            self.clamp_amounts += self._reduce(result - raw)

    def equilibrium(self, label, model, i, projected):
        amounts = getattr(self, label)
        with np.errstate(all='ignore'):
            for name, result in projected.items():
                row = self.rows.get(name)
                if row is not None:
                    current = model.species[name]['concentration'][:, i]
                    change = result - current
                    amounts[row] += change if self.weights is None else self.weights[row] @ change

    def _reduce(self, rows):
        if self.weights is None:
            return rows
        return np.einsum('ij,ij->i', self.weights, rows)

    def report(self, model, t0, width):
        names = self.names
        fluxes = [MappingProxyType(dict(zip(names, map(float, values))))
                  for values in zip(*model._stream_fluxes(names))]
        if not fluxes:
            fluxes = [MappingProxyType({})] * 5
        counts = model.clamp_count
        counts = replace(counts, by_species=MappingProxyType(counts.by_species))
        extra = {}
        if self.rate_amounts is not None:
            extra['rate_amounts'] = MappingProxyType(self.rate_amounts)
        if self.monolithic_solver_stats is not None:
            extra['monolithic_solver_stats'] = self.monolithic_solver_stats
        if self.reservoir_top is not None:
            extra['reservoir_top'] = MappingProxyType(self.reservoir_top)
        if self.reservoir_delta is not None:
            extra['reservoir_delta'] = MappingProxyType(self.reservoir_delta)
        return StepReport(
            t0, float(model.time[1]), width, model.step_index + 1,
            _reported_amounts(names, self.initial),
            _reported_amounts(names, self.inventory(model.profiles, model.N)),
            *fluxes,
            _reported_amounts(names, self.reaction_amounts),
            _reported_amounts(names, self.clamp_amounts),
            _reported_amounts(names, self.henry_amounts),
            _reported_amounts(names, self.acid_base_amounts),
            counts.total, counts, model.reaction_solver_stats, **extra)


def _positive_finite(value, name):
    """Return a positive finite scalar as a float."""
    if isinstance(value, Real) and not isinstance(value, (bool, np.timedelta64)):
        try:
            tolerance = float(value)
        except OverflowError:
            tolerance = np.inf
        if 0 < tolerance < np.inf:
            return tolerance
    raise ValueError(f"{name} must be a positive finite number, got {value!r}")


def _positive_int(value, name):
    if (not isinstance(value, (int, np.integer))
            or isinstance(value, (bool, np.timedelta64)) or value <= 0):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _is_zero_dcdt(expression):
    """Return True for a literal zero dcdt entry such as '0', '0.0' or 0."""
    try:
        return float(expression) == 0.0
    except (TypeError, ValueError):
        return False


def build_regular_grid(start, end, step, name):
    """Create an inclusive regular grid and reject silently shifted spacing."""
    if step <= 0:
        raise ValueError(f"{name} step must be positive, got {step}")
    if end < start:
        raise ValueError(f"{name} end must be greater than or equal to start")

    span = end - start
    steps_float = span / step
    steps = int(round(steps_float))
    if not np.isclose(steps_float, steps, rtol=1e-10, atol=1e-12):
        raise ValueError(
            f"{name} range must be divisible by step: start={start}, "
            f"end={end}, step={step}"
        )

    grid = start + np.arange(steps + 1) * step
    grid[-1] = end
    return grid


class Lab:
    """The batch experiments simulations"""

    # Models pickled before these settings existed read the defaults.
    _rtol = desolver._SCIPY_RTOL
    _atol = desolver._SCIPY_ATOL
    _scipy_method = 'LSODA'
    _non_negative_rates = True
    _ode_max_substeps = 4096
    _reaction_solver_stats = None
    _monolithic_solver_stats = None
    _negative_policy = 'clip'
    _negative_tol = None
    _clamp_tally = None
    _clip_run_out_warned = False
    _acid_base_pKw = 14.0
    _conc_to_molar = 1.0
    _water_diagnostic_names = (None, None)
    _background_charge = None
    _acid_base_ready = False
    _expression_binding_ids = ()
    _constants_changed_in_run = False
    _streaming = False
    _stream_time_species = False
    _generated_slot_fields = _SLOT_FIELDS[:2]
    _has_boundary_windows = False
    _stream_started = False
    _stream_initializing = False
    _step_active = False
    _step_ledger = None
    _run_ledger = None
    _step_index = 0
    _last_step_width = 0.0
    _units = None
    _UNIT_KEYS = ('time', 'concentration')

    def __init__(self, tend, dt, tstart=0, *, rtol=desolver._SCIPY_RTOL,
                 atol=desolver._SCIPY_ATOL, scipy_method='LSODA',
                 non_negative_rates=True, ode_max_substeps=4096,
                 negative_policy='clip', negative_tol=None, streaming=False,
                 reaction_backend='numpy', reaction_threads=1, units=None,
                 ph_coupling='operator_split'):
        """Initialize the base Lab model.

        Args:
            tend (float): End time of computation.
            dt (float): Timestep, or nominal width in streaming mode.
            tstart (float): Start time of computation (default: 0).
            rtol (float): Relative tolerance of the SciPy and
                ``batched_stiff`` reaction solvers (default: 1e-3).
            atol (float): Absolute tolerance of the same solvers, in
                concentration units (default: 1e-6).
            scipy_method (str): ``solve_ivp`` method for ``'scipy'`` and the
                ``'batched_stiff'`` fallback: ``'LSODA'`` (default), ``'BDF'``,
                ``'Radau'``, ``'RK45'``, ``'RK23'``, or ``'DOP853'``.
                ``'scipy_sequential'`` supports ``'LSODA'`` only.
            ode_max_substeps (int): Attempts per node and solver pass
                (default: 4096).
            non_negative_rates (bool): ``True`` (default) sets negative rate
                values to zero. ``False`` keeps them, for reversible kinetics.
            negative_policy (str): ``'clip'`` (default), ``'raise'``, or
                ``'allow'`` for species with no explicit policy or signed
                alias.
            negative_tol (float or None): Absolute tolerance in concentration
                units. ``None`` uses the solver tolerances and species scale.
            streaming (bool): Keep a two-slot rolling window for caller-driven
                ``step(dt)`` calls (default: ``False``).
            reaction_backend (str): ``'numpy'`` (default) or ``'compiled'``
                for ``'batched_stiff'``.
            reaction_threads (int): Compiled reaction threads (default: 1).
            units (Mapping or None): Declared units, for example
                ``dict(time='yr', concentration='mmol/L')``. Used in plot
                labels, numerical reports, and saved files.
            ph_coupling (str): ``'operator_split'`` (default) or ``'implicit'``
                charge balance during batched stiff reactions. Implicit mode
                requires total-form acids or read-only ions.
        """
        declared = _units_module.declare(units, self._UNIT_KEYS, type(self).__name__)
        if not isinstance(ph_coupling, str) or ph_coupling not in ('operator_split', 'implicit'):
            raise ValueError(f"ph_coupling must be 'operator_split' or 'implicit', got {ph_coupling!r}")
        if ph_coupling == 'implicit':
            self._ph_coupling = ph_coupling
        self._init_time(tstart, tend, dt, streaming)
        self.species = DotDict({})
        self.dynamic_functions = DotDict({})
        self.profiles = DotDict({})
        self.dcdt = DotDict({})
        self.rates = phase.RateExpressions()
        self.estimated_rates = DotDict({})
        self.constants = DotDict({})
        self.functions = DotDict({})
        self.henry_law_equations = []
        self.acid_base_components = []
        self.acid_base_system = phcalc.System()
        self.diagnostics = DotDict({})
        self._acid_base_bindings = {}
        self.ode_method = 'scipy'
        self.rtol = rtol
        self.atol = atol
        self.scipy_method = scipy_method
        self.non_negative_rates = non_negative_rates
        self.ode_max_substeps = ode_max_substeps
        self.reaction_backend = reaction_backend
        self.reaction_threads = reaction_threads
        self.negative_policy = negative_policy
        self.negative_tol = negative_tol
        # Default spatial resolution; subclasses (Column, Batch) override this.
        self.N = 1
        if declared:
            self._units = declared

    @property
    def units(self):
        """Declared units as a read-only mapping, empty when none are declared."""
        return MappingProxyType(self._units or {})

    def convert(self, value, from_unit, to_unit=None):
        """Convert a scalar or array between explicit or declared model units.

        With to_unit=None the target is the same quantity in the declared
        units, such as 'cm2/yr' for 'm2/s' with length='cm', time='yr'.
        A year is the Julian year (365.25 days).
        Raises ValueError for an unknown unit, a dimension mismatch, or a
        model unit the conversion needs but the model does not declare.
        """
        if to_unit is not None:
            return _units_module.convert(value, from_unit, to_unit)
        return _units_module.to_model(value, from_unit, self.units)

    def _init_time(self, tstart, tend, dt, streaming):
        if not isinstance(streaming, (bool, np.bool_)):
            raise ValueError(f"streaming must be True or False, got {streaming!r}")
        self._streaming = bool(streaming)
        self.tend = tend
        if self.streaming:
            self.time = _streaming_grid(tstart, tend)
            self.dt = _positive_finite(dt, 'dt')
            self._stream_seeds = {}
        else:
            self.time = build_regular_grid(tstart, tend, dt, "time")
            self.dt = dt
        self._stream_start = self._current_time = float(self.time[0])

    @property
    def streaming(self):
        """Whether the model keeps a rolling window for explicit steps."""
        return self._streaming

    @property
    def current_time(self):
        """Time at the last committed streaming step."""
        return self.__dict__.get('_current_time', float(self.time[0]))

    @property
    def step_index(self):
        """Number of committed streaming steps since construction or reset."""
        return self._step_index

    def _require_history(self, operation):
        if self.streaming:
            message = f"{operation}() requires streaming=False"
            if operation == 'change_concentration_profile':
                message += ". Use set_state()"
            raise RuntimeError(message)

    def _require_step_stage(self, operation):
        if self.streaming and not self._step_active:
            self._require_history(operation)

    def _require_initialization_stage(self, operation):
        if not self._stream_initializing:
            self._require_history(operation)

    @contextmanager
    def _stream_initialization(self):
        self._stream_initializing = True
        try:
            yield
        finally:
            self._stream_initializing = False

    def _require_streaming(self, operation):
        if not self.streaming:
            raise RuntimeError(f"{operation}() requires streaming=True")
        if type(self) is Lab:
            raise NotImplementedError(
                f"{operation} must be implemented by a Lab subclass (e.g. Batch, Column)")

    def _assert_setup(self):
        if self.streaming and self._stream_started:
            raise RuntimeError(_STREAM_STRUCTURE_ERROR)

    def _remember_seed(self, name):
        if self.streaming and name not in self._generated_stream_names():
            self._stream_seeds[name] = self.profiles[name].copy()

    def _has_time_species(self):
        return self._stream_time_species

    def _generated_stream_names(self):
        names = ('TIME',) if self._has_time_species() else ()
        return names + (('pH',) if self._has_acid_base() else ())

    def _physical_species(self):
        generated = self._generated_stream_names()
        return tuple(name for name in self.species if name not in generated)

    def _component_structure(self):
        return tuple(
            (tuple(c['species']), c.get('total'), c.get('diagnostics'),
             type(c['pH_object']).__name__, tuple(np.atleast_1d(c['pH_object'].charge)))
            for c in self.acid_base_components)

    def _stream_structure(self, names, *, checkpoint=False):
        dcdt = self.dcdt.items()
        if checkpoint:
            physical = set(names)
            dcdt = ((name, expr) for name, expr in dcdt if name in physical)
        return (tuple((name, self.species[name]['int_transport']) for name in names),
                tuple((name, str(expr)) for name, expr in self.rates.items()),
                tuple((name, str(expr)) for name, expr in dcdt),
                tuple((name, str(expr)) for name, expr in self.functions.items()),
                tuple((eq['aq'], eq['gas']) for eq in self.henry_law_equations),
                self._component_structure(), self._diagnostic_structure(),
                self._water_diagnostic_names, self._background_charge) + self._rate_structure(names)

    def _diagnostic_structure(self):
        return tuple((name, diagnostic.get('total'), 'alpha' in diagnostic)
                     for name, diagnostic in self.diagnostics.items())

    def _stream_schema(self):
        return (2, type(self), self.N, self.streaming, self._generated_stream_names(),
                self._stream_structure(self._physical_species(), checkpoint=True))

    def _checkpoint_species_fields(self, started):
        fields = {name: tuple(key for key in _SLOT_FIELDS if key in self.species[name])
                  for name in self._physical_species()}
        if started:
            fields.update(dict.fromkeys(self._generated_stream_names(), self._generated_slot_fields))
        return fields

    def _valid_checkpoint_payload(self, state):
        if not self._valid_checkpoint_phase(state):
            return False
        row, slots = (self.N,), (self.N, 2)
        species = self._checkpoint_species_fields(state.started)
        diagnostics = {name: tuple(key for key in _SLOT_FIELDS if key in diagnostic)
                       for name, diagnostic in self.diagnostics.items()}
        rates = self.rates if state.started else ()
        return all((
            _matches_arrays(state.profiles, species, row),
            _matches_slots(state.species_slots, species, slots),
            _matches_slots(state.diagnostic_slots, diagnostics, slots),
            _matches_arrays(state.estimated_rates, rates, slots),
            _matches_arrays(state.bindings, self._acid_base_bindings, row),
            _matches_array(state.slot_times, (2,)),
            _checkpoint_real(state.current_time),
            state.reaction_solver_stats is None
            or isinstance(state.reaction_solver_stats, rosenbrock.ReactionSolverStats),
            state.monolithic_solver_stats is None
            or isinstance(state.monolithic_solver_stats, _monolithic.MonolithicSolverStats),
            state.clamp_counts is None or (isinstance(state.clamp_counts, ClampCount)
                                          and isinstance(state.clamp_counts.by_species, Mapping)),
            self._valid_checkpoint_ph(state.ph_state, state.acid_base_ready),
            self._valid_checkpoint_boundary(state.boundary, species),
            self._valid_checkpoint_reservoir(getattr(state, 'reservoir_pending', None)),
        ))

    def _valid_checkpoint_reservoir(self, pending):
        if pending is None:
            return True
        if not isinstance(pending, Mapping):
            return False
        return all(
            name in self.species and '_reservoir' in self.species[name] and _checkpoint_real(val)
            for name, val in pending.items()
        )

    def _valid_checkpoint_phase(self, state):
        return (type(state.started) is bool and type(state.acid_base_ready) is bool
                and state.acid_base_ready == (state.started and self._has_acid_base())
                and type(state.step_index) is int
                and (state.step_index > 0 if state.started else state.step_index == 0)
                and _checkpoint_real(state.last_width)
                and (state.last_width > 0 if state.started else state.last_width == 0))

    def _valid_checkpoint_ph(self, saved, ready):
        if not isinstance(saved, tuple) or len(saved) != 3:
            return False
        pH, solution, concentrations = saved
        return all((
            pH is None or _checkpoint_real(pH),
            solution is None or (isinstance(solution, Mapping) and _matches_array(solution.get('x'), (1,))),
            isinstance(concentrations, tuple) and len(concentrations) == len(self.acid_base_components)
            and all(_checkpoint_real(value, allow_nan=not ready) for value in concentrations),
        ))

    def _valid_checkpoint_boundary(self, boundary, species):
        # Column records a window for every species, including generated ones.
        names = {name for name in species
                 if '_boundary_history' in self.species.get(name, {})
                 or (self._has_boundary_windows and name in self._generated_stream_names())}
        return (isinstance(boundary, Mapping) and boundary.keys() == names
                and all(_matches_boundary_window(window) for window in boundary.values()))

    def _snapshot_reservoir_pending(self):
        pending = {name: float(sp['_reservoir_pending'])
                   for name, sp in self.species.items()
                   if '_reservoir' in sp and sp.get('_reservoir_pending') is not None}
        return pending or None

    def _stream_snapshot(self, schema=(), *, copy_ph=False):
        system = self.acid_base_system
        solution = getattr(system, 'pHsolution', None)
        if copy_ph:
            solution = deepcopy(solution)
        ph_state = (getattr(system, 'pH', None), solution,
                    tuple(c['pH_object'].conc for c in self.acid_base_components))
        boundary = {name: (tuple(tuple(side) for side in sp['_boundary_history']),
                           tuple(sp['_boundary_pending']))
                    for name, sp in self.species.items() if '_boundary_history' in sp}
        tally = self._clamp_tally
        return StepState(
            schema, self.current_time, self.step_index, self.time.copy(), self._last_step_width,
            self._stream_started, self._acid_base_ready,
            {name: profile.copy() for name, profile in self.profiles.items()},
            _copy_slots(self.species), _copy_slots(self.diagnostics),
            {name: rate.copy() for name, rate in self.estimated_rates.items()},
            {name: value.copy() for name, value in self._acid_base_bindings.items()},
            ph_state, self._reaction_solver_stats, None if tally is None else tally.snapshot(),
            boundary, self.__dict__.get('_monolithic_solver_stats'), self._snapshot_reservoir_pending())

    def get_state(self) -> StepState:
        """Capture a checkpoint without advancing the model."""
        self._require_streaming('get_state')
        return self._stream_snapshot(self._stream_schema(), copy_ph=True)

    @property
    def state(self) -> dict[str, np.ndarray]:
        """Return independent float64 copies of the live physical profiles."""
        self._require_streaming('state')
        return {name: self.profiles[name].copy() for name in self._physical_species()}

    def set_state(self, state: StepState | Mapping) -> None:
        """Restore a checkpoint or replace the live physical profiles."""
        self._require_streaming('set_state')
        if isinstance(state, StepState):
            self._restore_checkpoint(state)
            self._refresh_implicit_ph_bindings()
        elif isinstance(state, Mapping):
            self._import_profiles(state)
        else:
            raise TypeError("state must be a StepState or a mapping of species profiles")
        self._run_ledger = None

    @contextmanager
    def _stream_transaction(self):
        saved = self._stream_snapshot()
        original_system = self.acid_base_system
        original_species = self.species.copy()
        original_dcdt = self.dcdt.copy()
        original_functions = self.dynamic_functions.copy()
        original_profiles = self.profiles.copy()
        original_rates = self.estimated_rates.copy()
        fingerprint = self.__dict__.get('_stream_fingerprint')
        changed = self._constants_changed_in_run
        run_out_warned = self._clip_run_out_warned
        try:
            yield saved
        except BaseException:
            self.species.clear()
            self.species.update(original_species)
            self.dcdt.clear()
            self.dcdt.update(original_dcdt)
            self.dynamic_functions.clear()
            self.dynamic_functions.update(original_functions)
            self.acid_base_system = original_system
            self._stream_fingerprint = fingerprint
            self._constants_changed_in_run = changed
            if self.ode_method not in ('rk4', 'butcher5'):
                self._clip_run_out_warned = run_out_warned
            self._write_stream_snapshot(saved)
            for name, values in saved.profiles.items():
                original_profiles[name][:] = values
            for name, values in saved.estimated_rates.items():
                original_rates[name][:] = values
            self.profiles.update(original_profiles)
            self.estimated_rates.update(original_rates)
            raise

    def _write_stream_snapshot(self, state, *, copy_ph=False):
        _write_slots(self.species, state.species_slots)
        _write_slots(self.diagnostics, state.diagnostic_slots)
        self.profiles.clear()
        self.profiles.update({name: row.copy() for name, row in state.profiles.items()})
        self.estimated_rates.clear()
        self.estimated_rates.update({name: values.copy() for name, values in state.estimated_rates.items()})
        for name, values in state.bindings.items():
            self._acid_base_bindings[name][:] = values
        self._restore_stream_ph(state.ph_state, copy_ph)
        self._restore_boundary_windows(state.boundary)
        self.time[:] = state.slot_times
        self._current_time, self._step_index = state.current_time, state.step_index
        self._last_step_width = state.last_width
        self._stream_started, self._acid_base_ready = state.started, state.acid_base_ready
        self._reaction_solver_stats = state.reaction_solver_stats
        self._monolithic_solver_stats = state.monolithic_solver_stats
        self._clamp_tally = _merge_clamp_counts(None, state.clamp_counts)
        pending = getattr(state, 'reservoir_pending', None) or {}
        for name, sp in self.species.items():
            if '_reservoir' in sp:
                sp['_reservoir_pending'] = float(pending[name]) if name in pending else None

    def _restore_stream_ph(self, saved, copy_solution):
        pH, solution, concentrations = saved
        system = self.acid_base_system
        for key, value in (('pH', pH), ('pHsolution', solution)):
            if value is None:
                vars(system).pop(key, None)
            else:
                setattr(system, key, deepcopy(value) if copy_solution else value)
        for component, conc in zip(self.acid_base_components, concentrations):
            component['pH_object'].conc = conc

    def _restore_boundary_windows(self, boundary):
        for name, (history, pending) in boundary.items():
            species = self.species[name]
            for index, side in enumerate(species['_boundary_history']):
                side[:] = history[index] if index < len(history) else (0.0,) * len(side)
            slots = species['_boundary_pending']
            slots[:] = pending + (0.0,) * (len(slots) - len(pending))
            if species['int_transport']:
                species['B'] = None

    def _validate_checkpoint_schema(self, schema, expected):
        if not isinstance(schema, tuple) or len(schema) < 2:
            return
        got, model_type = schema[:2]
        want = expected[0]
        if isinstance(got, int) and model_type is type(self) and got != want:
            raise ValueError(
                f"state was saved with streaming checkpoint schema {got} by another porousmedialab version; "
                f"this {type(self).__name__} uses schema {want}. Checkpoints do not migrate between versions: "
                "re-create the state by re-running the model (spin-up) with this version")

    def _restore_checkpoint(self, state):
        expected = self._stream_schema()
        self._validate_checkpoint_schema(state.schema, expected)
        if state.schema != expected or not self._valid_checkpoint_payload(state):
            raise ValueError("state does not match this streaming model")
        self._check_stream_structure()
        with self._stream_transaction():
            if state.started and not self._stream_started:
                self._initialize_stream_structure()
            elif self._stream_started and not state.started:
                self.reset()
            self._write_stream_snapshot(state, copy_ph=True)
            if state.started:
                self._stream_fingerprint = self._stream_structure(tuple(self.species))

    def _initialize_stream_structure(self):
        # Warm checkpoints already contain the result of initial speciation, and species that have left their start value.
        self._growth_checked = True
        self._validate_acid_base_names()
        with self._stream_initialization():
            self._initialize_reaction_species()
            self._check_expressions()
            self.init_rates_arrays()

    def _initialize_reaction_species(self):
        self.add_time_variable()
        if self._has_acid_base():
            self.create_acid_base_system()

    def _reaction_setup_snapshot(self):
        # Structural setup inserts generated species and can refresh phase
        # bindings. Keep the existing histories and transport factors shared.
        snapshot = object.__new__(type(self))
        snapshot.__dict__ = self.__dict__.copy()
        for name in ('species', 'profiles', 'dcdt'):
            setattr(snapshot, name, copy(getattr(self, name)))
        if self.streaming:
            snapshot._stream_seeds = self._stream_seeds.copy()
        snapshot.time = self.time[:2]
        snapshot.dynamic_functions = DotDict()
        snapshot._phase_bindings = deepcopy(self.__dict__.get('_phase_bindings', {}))
        snapshot.__dict__.pop('_implicit_ph_bindings', None)
        if not (self.streaming and self._stream_started):
            snapshot._validate_acid_base_names()
            with snapshot._stream_initialization():
                snapshot._initialize_reaction_species()
        return snapshot

    def _input_profile(self, name, value):
        if type(value) is np.ndarray and value.dtype == np.float64 and value.shape == (self.N,):
            row = value.copy()
            if np.isfinite(row).all():
                return row
        message = f"state profile for {name!r} must be a finite real array of shape ({self.N},)"
        try:
            row = np.asarray(value)
            if row.dtype.kind not in 'iuf' or row.shape != (self.N,):
                raise ValueError(message)
            with np.errstate(over='ignore', under='ignore'):
                row = row.astype(float, copy=True)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(message) from None
        if not np.all(np.isfinite(row)):
            raise ValueError(message)
        return row

    def _import_profiles(self, mapping):
        names = self._physical_species()
        if set(mapping) != set(names):
            raise ValueError("state must contain exactly the registered physical species")
        self._check_stream_structure()
        rows = {name: self._input_profile(name, mapping[name]) for name in names}
        requested = self._negative_policies()
        checked = {name: row for name, row in rows.items() if requested[name] == 'raise'}
        slot = int(self._stream_started)
        if getattr(self, 'coupling', 'operator_split') != 'monolithic':
            self._check_negative('input', slot, checked, self.profiles)
        with self._stream_transaction():
            for name, row in rows.items():
                concentration = self.species[name]['concentration']
                if slot:
                    concentration[:, slot] = row
                else:
                    concentration[:, :] = row[:, None]
                self.profiles[name] = concentration[:, slot]
                if self.species[name]['int_transport']:
                    self.species[name]['B'] = None
            if self._acid_base_ready:
                self._refresh_imported_chemistry()

    def _refresh_imported_chemistry(self):
        self._refresh_acid_base_constants(slot=1)
        pH = self.profiles['pH']
        self.species['pH']['concentration'][:, 1] = pH
        for component in self.acid_base_components:
            self._refresh_legacy_alpha(component, pH)

    def _refresh_legacy_alpha(self, component, pH):
        names = component['species']
        if names and 'alpha' in self.species[names[0]]:
            alpha = np.atleast_2d(component['pH_object'].alpha(pH))
            for name, fraction in zip(names, alpha.T):
                self.species[name]['alpha'][:, 1] = fraction

    def _check_stream_structure(self):
        if self._stream_started and self._stream_structure(tuple(self.species)) != self._stream_fingerprint:
            raise RuntimeError(_STREAM_STRUCTURE_ERROR)

    def step(self, dt) -> StepReport:
        """Advance by a positive finite width and report all discrete exchanges."""
        self._require_streaming('step')
        self._validate_ph_coupling()
        self._validate_coupling()
        if self._step_active:
            raise RuntimeError("step() is already in progress")
        width = _positive_finite(dt, 'dt')
        t0 = self.current_time
        t1 = float(t0 + width)
        if not t0 < t1 < np.inf:
            raise ValueError("dt must advance time to a finite value")
        self._check_stream_width(width)
        self._check_stream_structure()
        return self._run_stream_step(t0, t1, width)

    def _run_stream_step(self, t0, t1, width):
        nominal = self.dt
        location = None
        try:
            with self._stream_transaction() as saved:
                self._step_active = True
                try:
                    self.time[:] = t0, t1
                    self.dt = width
                    self._reaction_solver_stats = self._monolithic_solver_stats = self._clamp_tally = None
                    self._prepare_stream_inputs(t0, t1)
                    try:
                        with np.errstate(invalid='raise'):
                            report = self._advance_stream_step(t0, width)
                        self._commit_stream_step(saved, report)
                        return report
                    except FloatingPointError as error:
                        location = self._instability_context(error)
                        raise
                finally:
                    self.dt = nominal
                    self._step_active = False
                    self._step_ledger = None
        except FloatingPointError as error:
            if location is None:
                raise
            try:
                check = self.check(dt=width)
            except Exception:
                check = None
            raise self._instability_error(location, self.step_index + 1, t1, check, error) from error

    def _prepare_stream_inputs(self, t0, t1):
        pass

    def _advance_stream_step(self, t0, width):
        first = not self._stream_started
        names = self._physical_species()
        self._step_ledger = _StepLedger(names, self.N, self._step_weights(names), self.profiles)
        for name, profile in self.profiles.items():
            self.species[name]['concentration'][:, 0] = profile
        if first:
            self.pre_run_methods()
            self._stream_fingerprint = self._stream_structure(tuple(self.species))
        self._prepare_stream_transport(width, first)
        self._operators(1, first)
        return self._step_ledger.report(self, t0, width)

    def _commit_stream_step(self, saved, report):
        self._commit_stream_transport()
        for entries in (self.species, self.diagnostics):
            for entry in entries.values():
                for field in _SLOT_FIELDS:
                    if field in entry:
                        entry[field][:, 0] = entry[field][:, 1]
        self._current_time, self._step_index = report.t1, report.step_index
        self._last_step_width, self._stream_started = report.dt, True
        self._reaction_solver_stats = _merge_reaction_stats(
            saved.reaction_solver_stats, self._reaction_solver_stats)
        self._monolithic_solver_stats = _monolithic.merge_monolithic_stats(
            saved.monolithic_solver_stats, self._monolithic_solver_stats)
        tally = self._clamp_tally
        self._clamp_tally = _merge_clamp_counts(
            saved.clamp_counts, None if tally is None else tally.snapshot())
        self._accumulate_stream_balance(report)

    def _accumulate_stream_balance(self, report):
        previous = self._run_ledger
        totals = {} if previous is None else previous['species']
        species = {}
        with np.errstate(all='ignore'):
            for name, start in report.inventory_start.items():
                end = report.inventory_end[name]
                flux = _flux_totals(report.top_flux[name], report.bottom_flux[name], report.nonlocal_[name])
                sources = tuple(getattr(report, term)[name] for term in _BALANCE_SOURCES)
                if name in totals:
                    start, _, old_flux, old_sources = totals[name]
                    flux = tuple(a + b for a, b in zip(old_flux, flux))
                    sources = tuple(a + b for a, b in zip(old_sources, sources))
                species[name] = start, end, flux, sources
        self._run_ledger = {
            'steps': 1 if previous is None else previous['steps'] + 1,
            't_start': report.t0 if previous is None else previous['t_start'],
            't_end': report.t1,
            'species': species,
        }

    def _check_stream_width(self, width):
        pass

    def _prepare_stream_transport(self, width, first):
        pass

    def _commit_stream_transport(self):
        pass

    def _step_weights(self, names, level=0):
        return None

    def _stream_fluxes(self, names):
        return [(0.0,) * 5] * len(names)

    def _reset_streaming(self):
        for name in self._generated_stream_names():
            if name in self._stream_seeds:
                continue
            self.species.pop(name, None)
            self.profiles.pop(name, None)
            self.dcdt.pop(name, None)
        for name in self.profiles.keys() - self.species.keys():
            self.profiles.pop(name)
        for name, species in self.species.items():
            if name not in self._stream_seeds:
                self._remember_seed(name)
            self._reset_species_slots(name, species)
        self._reset_diagnostic_slots()
        self.estimated_rates.clear()
        self._drop_compiled()
        self.acid_base_system = self._new_acid_base_system()
        for component in self.acid_base_components:
            component['pH_object'].conc = np.nan
        self.time[:] = self._stream_start
        self._current_time, self._step_index = self._stream_start, 0
        self._last_step_width, self._stream_started = 0.0, False
        self._stream_fingerprint = None

    def _reset_diagnostic_slots(self):
        for diagnostic in self.diagnostics.values():
            for values in diagnostic.values():
                if isinstance(values, np.ndarray):
                    values.fill(0)
        for values in self._acid_base_bindings.values():
            values.fill(0)

    def _reset_species_slots(self, name, species):
        for field in _SLOT_FIELDS:
            if field in species:
                species[field].fill(0)
        species['concentration'][:, :] = self._stream_seeds[name][:, None]
        self.profiles[name] = species['concentration'][:, 0]

    @property
    def rtol(self):
        """Relative tolerance of the SciPy and batched_stiff reaction solvers."""
        return self._rtol

    @rtol.setter
    def rtol(self, value):
        self._rtol = _positive_finite(value, 'rtol')
        self._drop_compiled(('solver',))

    @property
    def atol(self):
        """Absolute tolerance of the SciPy and batched_stiff reaction solvers.

        Species registered with ``add_species(..., atol=...)`` use their own value.
        """
        return self._atol

    @atol.setter
    def atol(self, value):
        self._atol = _positive_finite(value, 'atol')
        self._drop_compiled(('solver',))

    @property
    def scipy_method(self):
        """solve_ivp method for scipy and the batched_stiff fallback."""
        return self._scipy_method

    @scipy_method.setter
    def scipy_method(self, value):
        if not isinstance(value, str) or value not in desolver._SCIPY_METHODS:
            raise ValueError(
                f"scipy_method must be one of {desolver._SCIPY_METHODS}, got {value!r}")
        self._scipy_method = value
        self._drop_compiled(('solver',))

    @property
    def ode_max_substeps(self):
        """Maximum ROS3 attempts per node in one solver pass."""
        return self._ode_max_substeps

    @ode_max_substeps.setter
    def ode_max_substeps(self, value):
        self._ode_max_substeps = _positive_int(value, 'ode_max_substeps')

    @property
    def ph_coupling(self):
        """Read-only pH coupling mode for the reaction stage."""
        return self.__dict__.get('_ph_coupling', 'operator_split')

    def _validate_ph_coupling(self):
        if self.ph_coupling != 'implicit':
            return
        if self.ode_method != 'batched_stiff':
            raise ValueError("ph_coupling='implicit' requires ode_method='batched_stiff'")
        if self.__dict__.get('_implicit_ph_legacy'):
            raise ValueError("ph_coupling='implicit' requires add_acid(total=...) "
                             "and add_ion(read_only=True); legacy redistribution is unsupported")
        if not self.__dict__.get('_implicit_ph_has_charge'):
            raise ValueError("ph_coupling='implicit' requires a total-form acid or read-only ion "
                             "with nonzero charge")
        if (self.__dict__.get('_implicit_ph_has_reaction_term')
                or not _is_zero_dcdt(self.dcdt.get('pH', 0))):
            raise ValueError("ph_coupling='implicit' requires dcdt['pH'] to be zero")

    def _validate_coupling(self, *, dt=None):
        pass

    @property
    def reaction_backend(self):
        """Engine for the batched stiff reaction stage."""
        return self.__dict__.get('_reaction_backend', 'numpy')

    @reaction_backend.setter
    def reaction_backend(self, value):
        if not isinstance(value, str) or value not in ('numpy', 'compiled'):
            raise ValueError(f"reaction_backend must be 'numpy' or 'compiled', got {value!r}")
        self._reaction_backend = value
        self._drop_compiled(('reaction_lowering', 'reaction_params',
                             'monolithic_lowering', 'monolithic_workspace',
                             'monolithic_scc'))

    @property
    def reaction_threads(self):
        """Maximum threads for the compiled reaction backend."""
        return self.__dict__.get('_reaction_threads', 1)

    @reaction_threads.setter
    def reaction_threads(self, value):
        self._reaction_threads = _positive_int(value, 'reaction_threads')

    @property
    def reaction_solver_stats(self):
        """Cumulative work for batched reaction calls since reset."""
        if self.ode_method == 'batched_stiff':
            return self._reaction_solver_stats
        return None

    @property
    def monolithic_solver_stats(self):
        """Cumulative work for monolithic coupled steps since reset."""
        return self.__dict__.get('_monolithic_solver_stats')

    @property
    def non_negative_rates(self):
        """Whether negative rate values are set to zero."""
        return self._non_negative_rates

    @non_negative_rates.setter
    def non_negative_rates(self, value):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"non_negative_rates must be True or False, got {value!r}")
        self._non_negative_rates = bool(value)
        self._drop_compiled()

    @property
    def negative_policy(self):
        """Default policy for negative species concentrations."""
        return self._negative_policy

    @negative_policy.setter
    def negative_policy(self, value):
        if not isinstance(value, str) or value not in _NEGATIVE_POLICIES:
            raise ValueError(f"negative_policy must be 'clip', 'raise' or 'allow', got {value!r}")
        self._negative_policy = value
        self._drop_compiled()

    @property
    def negative_tol(self):
        """Absolute negative tolerance, or None for a scale-dependent tolerance."""
        return self._negative_tol

    @negative_tol.setter
    def negative_tol(self, value):
        if value is None:
            self._negative_tol = None
            return
        if isinstance(value, Real) and not isinstance(value, (bool, np.timedelta64)):
            try:
                tolerance = float(value)
            except OverflowError:
                tolerance = np.inf
            if 0 <= tolerance < np.inf:
                self._negative_tol = tolerance
                return
        raise ValueError(f"negative_tol must be None or a finite non-negative number, got {value!r}")

    @property
    def clamp_count(self):
        """Return a fresh snapshot of committed reaction endpoint corrections."""
        return ClampCount() if self._clamp_tally is None else self._clamp_tally.snapshot()

    @staticmethod
    def _species_atol_input(name, atol):
        if atol is None:
            return None
        return _positive_finite(atol, f"add_species({name!r}): atol")

    @staticmethod
    def _species_negative_fields(name, allow_negative, negative_policy):
        if negative_policy is None:
            return bool(allow_negative) or name == 'Temperature', None
        if not isinstance(negative_policy, str) or negative_policy not in _NEGATIVE_POLICIES:
            raise ValueError(
                f"negative_policy must be None, 'clip', 'raise' or 'allow', got {negative_policy!r}")
        signed = negative_policy == 'allow'
        if allow_negative is not None and bool(allow_negative) != signed:
            raise ValueError(f"add_species({name!r}): allow_negative={allow_negative!r} conflicts with "
                             f"negative_policy={negative_policy!r}; pass negative_policy only")
        return signed, negative_policy

    def _drop_compiled(self, keys=_ODE_FUNCTION_KEYS):
        """Drop compiled ODE entries so the next step compiles the current settings."""
        functions = self.__dict__.get('dynamic_functions', {})
        for key in keys:
            functions.pop(key, None)

    def _check_sequential_method(self):
        if self.scipy_method != 'LSODA':
            raise ValueError(
                "ode_method='scipy_sequential' supports scipy_method='LSODA' only, "
                f"got {self.scipy_method!r}. Use ode_method='scipy' for other SciPy methods.")

    def __getattr__(self, attr):
        """Dot-notation access to registered species and diagnostics.

        ``__getattr__`` runs only when normal attribute lookup fails, so this
        resolves species names to their DotDict. Unknown names raise
        ``AttributeError`` (not ``KeyError``) so typos surface clearly and
        ``hasattr`` behaves correctly. ``_``-prefixed names, and any access
        before ``species`` is initialised, are rejected immediately to avoid
        infinite recursion (e.g. during copy/unpickle, which probe
        ``__deepcopy__``/``__getstate__`` before ``__init__`` runs).

        Args:
            attr (str): Name of the species or diagnostic.

        Returns:
            DotDict: Record for the requested species or diagnostic.

        Raises:
            AttributeError: If ``attr`` is not a registered species or
                diagnostic.
        """
        if attr.startswith('_') or 'species' not in self.__dict__:
            raise AttributeError(attr)
        if attr in self.species:
            return self.species[attr]
        diagnostics = self.__dict__.get('diagnostics', {})
        if attr in diagnostics:
            return diagnostics[attr]
        raise AttributeError(f"{type(self).__name__!s} has no attribute or species '{attr}'")

    def __getstate__(self):
        # Generated Python functions and SciPy solver objects cannot be pickled.
        # Rebuild their namespaces from the restored state on the next step.
        state = self.__dict__.copy()
        state.pop('_implicit_ph_bindings', None)
        state['dynamic_functions'] = self._pickle_dynamic_functions()
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._refresh_implicit_ph_bindings()

    def _pickle_dynamic_functions(self):
        excluded = (*_ODE_FUNCTION_KEYS, 'rates_vectorized', 'rates_vectorized_str')
        return DotDict({key: value for key, value in self.dynamic_functions.items()
                        if key not in excluded})

    def _validate_species_name(self, name):
        self._assert_setup()
        if (not isinstance(name, str) or not name.isidentifier()
                or keyword.iskeyword(name) or name.startswith('_')):
            raise ValueError(f"Invalid species name: {name!r}")
        if name in _RESERVED_SPECIES_NAMES:
            raise ValueError(f"Species name {name!r} is reserved by the solver")
        if name in self.species:
            raise ValueError(f"Species {name!r} is already registered")
        if name in self.__dict__.get('diagnostics', {}):
            raise ValueError(f"Diagnostic {name!r} is already registered")
        if name in self.__dict__.get('_reactions', ()):
            raise ValueError(f"{name!r} is already a reaction name")
        self._warn_on_attribute_shadow(name)

    def _warn_on_attribute_shadow(self, name):
        if name in vars(self) or hasattr(type(self), name) or name == 'start_computation_time':
            warnings.warn(f"Species {name!r} shadows a model attribute. "
                          f"Access it through species[{name!r}].",
                          UserWarning, stacklevel=4)

    def add_species(self, *args, **kwargs):
        """Register a chemical species on the model.

        Contract method: concrete subclasses must implement this. The
        signature is intentionally permissive because subclass signatures
        diverge. Batch takes a name and initial concentration. Column accepts
        a name with keyword fields and boundary objects, or the legacy
        positional order starting with theta and name.
        """
        raise NotImplementedError(
            "add_species must be implemented by a Lab subclass (e.g. Batch, Column)"
        )

    def transport_integrate(self, i):
        """Integrate the transport (advection-diffusion) step for timestep ``i``.

        Contract method: implemented by spatial models (``Column``). Zero-D
        models such as ``Batch`` have no transport and do not call this.
        """
        self._require_history("transport_integrate")
        raise NotImplementedError(
            "transport_integrate is only defined for spatial models (e.g. Column)"
        )

    def integrate_one_timestep(self, i):
        """Advance the coupled system by one timestep ``i``.

        Contract method: each concrete model (``Batch``, ``Column``) defines its
        own transport/reaction/equilibrium ordering.
        """
        self._require_history("integrate_one_timestep")
        raise NotImplementedError(
            "integrate_one_timestep must be implemented by a Lab subclass "
            "(e.g. Batch, Column)"
        )

    def add_time_variable(self):
        """Register the model's time variable before solving.

        Contract method: implemented by subclasses (``Batch`` adds a 'TIME'
        species with d/dt = 1; ``Column`` is a no-op).
        """
        raise NotImplementedError(
            "add_time_variable must be implemented by a Lab subclass "
            "(e.g. Batch, Column)"
        )

    def create_acid_base_system(self):
        """Build the acid-base ``System`` from registered components.

        Contract method: implemented by subclasses, which differ in how the 'pH'
        species is registered (0-D for ``Batch``, depth profile for ``Column``).
        """
        raise NotImplementedError(
            "create_acid_base_system must be implemented by a Lab subclass "
            "(e.g. Batch, Column)"
        )

    def update_matrices_due_to_bc(self, element, i):
        """Apply boundary conditions to the transport right-hand side.

        Contract method: only spatial models (``Column``) integrate transport;
        zero-D models such as ``Batch`` never call this.
        """
        raise NotImplementedError(
            "update_matrices_due_to_bc is only defined for spatial models "
            "(e.g. Column)"
        )

    def _update_transport_rhs(self, element):
        """Rebuild the transport right-hand side without changing concentrations."""
        raise NotImplementedError(
            "_update_transport_rhs is only defined for spatial models "
            "(e.g. Column)"
        )

    def save_results_in_hdf5(self, filename='results.h5'):
        """Save concentrations, rates and declared unit attributes to HDF5."""
        self._require_history("save_results_in_hdf5")
        self.reconstruct_rates()
        concentrations = {k: v['concentration'] for k, v in self.species.items()}

        results = {}
        results['time'] = self.time
        results['concentrations'] = concentrations
        results['estimated_rates'] = self.estimated_rates
        results['rates'] = self.rates
        results['parameters'] = {k: str(v) for k, v in self.constants.items()}
        attributes = {f'units_{key}': str(value) for key, value in self.units.items()}
        saver.save_dict_to_hdf5(results, filename, attrs=attributes)

    def to_xarray(self, *, cf_metadata=False, include_grid=False):
        """Return the stored results as an xarray.Dataset (requires xarray).

        One variable per species, acid-base diagnostic and estimated rate,
        with dimensions ('x', 'time') for Column, ('cell', 'time') for
        Batch(N > 1) and ('time',) for Batch(N=1). Values are copies of the
        stored arrays. Adaptive solvers store zero rates until
        reconstruct_rates(). Constants and declared units are attributes.

        Args:
            cf_metadata (bool): If True, append CF-style coordinate metadata
                (``axis='T'`` on ``time``; ``axis='Z'``, ``positive='down'``,
                ``standard_name='depth'`` on ``x``) and ``pml_version`` on
                dataset attributes. No ``Conventions`` attribute is written
                because model time has no reference epoch (CF-style, not
                strictly CF-compliant).
            include_grid (bool): If True on a Column, attach ``porosity``
                (when defined) and ``control_volumes`` as non-dimension
                coordinates on ``x``. Raises ValueError on Batch.

        Returns:
            xarray.Dataset: Copy of stored model results.
        """
        self._require_history("to_xarray")
        from porousmedialab import export
        return export.to_xarray(self, cf_metadata=cf_metadata, include_grid=include_grid)

    def to_dataframe(self, species=None, *, x=None, time=None, include='species', units=False):
        """Return stored results as a long pandas.DataFrame (requires pandas).

        Default columns (``include='species'``, ``units=False``) are
        ``time``, ``x`` (Column) or ``cell`` (Batch with N > 1), ``species``,
        and ``value``. ``x`` and ``time`` select the nearest grid nodes; the
        coordinate columns hold the coordinates actually used.

        Args:
            species (str | Iterable[str] | None): Optional subset of names to
                include, preserving requested order.
            x (float | Sequence[float] | None): Nearest depth node selector
                (Column only).
            time (float | Sequence[float] | None): Nearest time node selector.
            include (str): ``'species'`` (concentrations and diagnostics),
                ``'rates'`` (estimated rates with a ``kind`` column), or
                ``'all'`` (concentrations and rates with a ``kind`` column).
            units (bool): If True, append a trailing ``unit`` column matching
                the ``units`` attribute of ``to_xarray()`` (or None).

        Returns:
            pandas.DataFrame: Long-format table of stored results.
        """
        self._require_history("to_dataframe")
        from porousmedialab import export
        return export.to_dataframe(self, species, x=x, time=time, include=include, units=units)

    def to_netcdf(self, path, **kwargs):
        """Write stored results to a NetCDF file (requires xarray and h5netcdf).

        Exports ``self.to_xarray(cf_metadata=True)`` using ``engine='h5netcdf'``
        by default so int64 coordinates are preserved exactly in a deterministic
        NETCDF4/HDF5 container. Pass an explicit ``engine`` keyword argument
        (for example ``engine='scipy'``) to use another xarray backend.

        Args:
            path (str | os.PathLike): Destination NetCDF path.
            **kwargs: Extra keyword arguments forwarded to
                ``xarray.Dataset.to_netcdf()``.

        Returns:
            None: Matches ``xarray.Dataset.to_netcdf()`` for path targets.
        """
        self._require_history("to_netcdf")
        from porousmedialab import export
        return export.to_netcdf(self, path, **kwargs)

    def _export_axis(self):
        """Name and coordinate values of the node axis, or (None, None) for one cell."""
        return (None, None) if self.N == 1 else ('cell', np.arange(self.N, dtype=np.int64))

    @contextmanager
    def _record_history_step(self, i):
        names = self._physical_species()
        with np.errstate(all='ignore'):
            ledger = _StepLedger(names, self.N, self._step_weights(names, i))
        self._step_ledger = ledger
        try:
            yield
        finally:
            self._step_ledger = None

        run = self._run_ledger
        if run is None:
            run = self._run_ledger = {'steps': 0, 'contiguous': True, 'sources': {}}
        if i != run['steps'] + 1:
            run['contiguous'] = False
        if run['contiguous']:
            self._accumulate_history_balance(run['sources'], ledger)
            run['steps'] = i

    @staticmethod
    def _accumulate_history_balance(totals, ledger):
        amounts = tuple(getattr(ledger, term) for term in _BALANCE_SOURCES)
        with np.errstate(all='ignore'):
            for name, *sources in zip(ledger.names, *amounts):
                if name in totals:
                    sources = tuple(a + b for a, b in zip(totals[name], sources))
                totals[name] = sources

    def mass_balance(self, species: str | Iterable[str] | None = None) -> MassBalance:
        """Report inventory and discrete exchanges since the last reset or state import.

        Boundary and nonlocal terms are outward-positive. Reaction, clamp and
        equilibrium terms are positive when they add to a species inventory.
        """
        names = self._balance_names(species)
        with np.errstate(all='ignore'):
            if self.streaming:
                t_start, t_end, steps, balances = self._stream_balances(names)
            else:
                t_start, t_end, steps, balances = self._history_balances(names)
        declared = self.units
        unit = _units_module.join(*(declared.get(key) for key in self._BALANCE_UNIT_KEYS))
        return MassBalance(t_start, t_end, steps, self._balance_units, MappingProxyType(balances),
                           unit, declared.get('time'))

    _balance_units = 'concentration'
    _BALANCE_UNIT_KEYS = ('concentration',)

    def _balance_names(self, species):
        physical = self._physical_species()
        if species is None:
            return physical
        requested = {species} if isinstance(species, str) else set(species)
        for name in requested:
            if name in self._generated_stream_names():
                raise ValueError(f"{name!r} is a generated species")
            if name not in self.species:
                raise KeyError(name)
        return tuple(name for name in physical if name in requested)

    def _stream_balances(self, names):
        run = self._run_ledger
        if run is not None:
            balances = {name: _species_balance(name, *run['species'][name]) for name in names}
            return run['t_start'], run['t_end'], run['steps'], balances
        balances = {}
        for name in names:
            start = self._balance_inventory(name, 0)
            balances[name] = _species_balance(
                name, start, start, _ZERO_FLUX_TOTALS, (np.zeros_like(start),) * 4)
        return self.current_time, self.current_time, 0, balances

    def _history_balances(self, names):
        run = self._run_ledger
        if run is not None and not run['contiguous']:
            raise RuntimeError("mass_balance() needs steps 1..k run in order since the last reset(); "
                               "call reset() or solve()")
        steps = run['steps'] if run is not None else 0
        totals = run['sources'] if run is not None else {}
        balances = {}
        for name in names:
            start = self._balance_inventory(name, 0)
            end = self._balance_inventory(name, steps)
            flux = self._balance_fluxes(name, steps)
            sources = totals.get(name, (np.zeros_like(start),) * 4)
            balances[name] = _species_balance(name, start, end, flux, sources)
        return float(self.time[0]), float(self.time[steps]), steps, balances

    def _balance_inventory(self, name, index):
        if self.streaming:
            return self.profiles[name]
        return self.species[name]['concentration'][:, index]

    def _balance_fluxes(self, name, steps):
        return _ZERO_FLUX_TOTALS

    def check(self, *, dt: float | None = None) -> NumericalCheck:
        """Estimate transport and explicit reaction limits without changing the model.

        History models use the initial concentrations. Streaming models use
        the last committed state. The reaction estimate is local to that state.
        Raises ExpressionError for an invalid rates, dcdt or functions entry
        and reports unused rates and constants.
        """
        try:
            dt = _positive_finite(self.dt if dt is None else dt, 'dt')
        except ValueError:
            raise ValueError("dt must be a positive finite number") from None
        self._validate_ph_coupling()
        self._validate_coupling(dt=dt)
        self._reaction_atol()
        with warnings.catch_warnings(record=True), np.errstate(all='ignore'):
            warnings.simplefilter('always')
            snapshot = self._reaction_setup_snapshot()
            unused = snapshot._expression_check()
            if self.ph_coupling == 'implicit' or getattr(self, 'coupling', 'operator_split') == 'monolithic':
                snapshot._compile_reaction_program(snapshot._reaction_dcdt())
            items = tuple(self._transport_check_items(dt))
            reaction = self._reaction_check_item(dt)
        if reaction is not None:
            items += (reaction,)
        declared = self.units
        return NumericalCheck(dt, getattr(self, 'dx', None), items,
                              self._check_limit(items, 'dx_max'),
                              self._check_limit(items, 'dt_max'),
                              unused.rates, unused.constants,
                              declared.get('length'), declared.get('time'), self._check_spacing_range())

    def _check_spacing_range(self):
        return None

    @staticmethod
    def _check_limit(items, attribute):
        return min((value for item in items if item.kind == 'stability'
                    if (value := getattr(item, attribute)) is not None), default=inf)

    def _transport_check_items(self, dt):
        return ()

    def _reaction_check_item(self, dt):
        method = self.ode_method
        if method not in _REAL_AXIS_LIMIT:
            return None
        limit = _REAL_AXIS_LIMIT[method]
        try:
            if all(_is_zero_dcdt(expr) for expr in self._merged_dcdt().values()):
                return None
            names, jacobian = self._check_jacobian()
            eigenvalues, vectors = np.linalg.eig(jacobian)
            factor = 2 if getattr(self, 'splitting', None) == 'strang' else 1
            return self._reaction_eigenvalue_item(dt, factor, names, eigenvalues, vectors)
        except Exception as error:
            return CheckItem(None, 'reaction_step', np.nan, limit, 'stability',
                             None, None, None, note=f'{type(error).__name__}: {error}')

    def _check_jacobian(self):
        snapshot = self._reaction_setup_snapshot()
        functions, rates, dcdt = snapshot._rate_texts(snapshot._reaction_dcdt())
        constants = snapshot._expression_constants()
        functions = desolver._ordered_functions(functions)
        # Newly generated species exist only on the snapshot. For existing
        # species, keep the same initial or committed slot used by the model.
        if self.streaming:
            profiles = {**snapshot.profiles, **self.profiles}
        else:
            profiles = {name: self.species.get(name, species)['concentration'][:, 0]
                        for name, species in snapshot.species.items()}
        names = [name for name in snapshot.species if name in dcdt]
        size = len(names)

        def evaluate(concentrations):
            increments, _ = desolver._k_loop(concentrations, rates, dcdt, constants,
                                             1.0, snapshot.non_negative_rates, functions)
            return np.column_stack([np.broadcast_to(increments[name], (self.N,)) for name in names])

        base = evaluate(profiles)
        jacobian = np.empty((self.N, size, size))
        epsilon = np.sqrt(np.finfo(float).eps)
        for column, name in enumerate(names):
            old = profiles[name]
            delta = epsilon * np.maximum(np.abs(old), self.atol)
            perturbed = dict(profiles)
            perturbed[name] = old + delta
            jacobian[:, :, column] = (evaluate(perturbed) - base) / delta[:, None]
        return names, jacobian

    def _reaction_eigenvalue_item(self, dt, factor, names, eigenvalues, vectors):
        method = self.ode_method
        limit = _REAL_AXIS_LIMIT[method]
        modes = np.where(eigenvalues.real <= 0, eigenvalues, 0)
        magnitudes = np.abs(modes)
        node, mode = np.unravel_index(magnitudes.argmax(), magnitudes.shape)
        fastest = magnitudes[node, mode]
        if fastest == 0:
            return CheckItem(None, 'reaction_step', 0.0, limit, 'stability', True, None, None)

        # Conjugate rays have the same stability boundary. Only scan each
        # direction once, and use the analytic bound for negative real modes.
        active = magnitudes > 0
        directions = modes[active] / magnitudes[active]
        directions = directions.real + 1j * np.abs(directions.imag)
        unique, inverse = np.unique(directions, return_inverse=True)
        radii = np.array([first_exit(method, ray) for ray in unique])
        dt_max = factor * np.min(radii[inverse] / magnitudes[active])
        h = dt / factor
        amplification = np.abs(stability_function(method, h * modes[active]))
        dominant = names[np.argmax(np.abs(vectors[node, :, mode]))]
        return CheckItem(dominant, 'reaction_step', float(h * fastest), limit, 'stability',
                         bool(np.all(amplification <= 1 + _STABILITY_TOL)),
                         None, float(dt_max), int(node))

    def _solve_check(self):
        return self.check(dt=self.dt)

    def _warn_reaction_step(self, report):
        item = next((item for item in report.failed() if item.quantity == 'reaction_step'), None)
        if item is None:
            return
        method = self.ode_method
        criterion = (f'exceeds the {method} limit {item.limit:.4g}' if item.value > item.limit
                     else f'lies outside the {method} stability region for the reaction modes')
        warnings.warn(
            f"Explicit {method!r} reaction step is unstable at node {item.node} "
            f"(species {item.species!r}): h*|lambda| = {item.value:.4g} {criterion}. "
            f"Use dt <= {item.dt_max:.4g} or ode_method='batched_stiff'.",
            desolver.ReactionStepWarning, stacklevel=_reaction_warning_stacklevel())

    def _instability_context(self, error=None):
        if isinstance(error, InvalidRate):
            if not error.args:
                return {}
            node, row = divmod(error.args[0], len(self.species))
            name = tuple(self.species)[row]
            return dict(species=name, node=node, value=float(self.profiles[name][node]))
        largest = -1.0
        location = {}
        for name in self._physical_species():
            values = self.profiles[name]
            bad = np.flatnonzero(~np.isfinite(values))
            if bad.size:
                return dict(species=name, node=int(bad[0]), value=float(values[bad[0]]))
            magnitude = np.abs(values)
            node = int(magnitude.argmax())
            if magnitude[node] > largest:
                largest = magnitude[node]
                location = dict(species=name, node=node, value=float(values[node]))
        return location

    def _instability_error(self, location, index, time, report, error=None):
        node = location.get('node')
        grid = getattr(self, 'x', None)
        x = float(grid[node]) if grid is not None and node is not None else None
        message = f"Numerical instability at time index {index} (t = {time:.4g})."
        if node is not None:
            where = f"node {node} (x = {x:.4g})" if x is not None else f"cell {node}"
            value = location['value']
            result = f"reached {value:.4g}" if isfinite(value) else "became non-finite"
            message = (f"Numerical instability at time index {index} (t = {time:.4g}): "
                       f"species {location['species']!r} {result} at {where}.")
        if isinstance(error, InvalidRate):
            invalid = f"dcdt of species {location['species']!r} is NaN at {where}" if location else "a condition is NaN"
            return NumericalInstabilityError(
                f"Invalid reaction rate at time index {index} (t = {time:.4g}): {invalid}. Check the rates and functions "
                "for a root, logarithm or fractional power of a negative number, for 0/0 and for inf - inf. Only a branch "
                "that where() does not select may be invalid, not its condition.",
                **location, x=x, time_index=index, time=time)
        dx_max, dt_max = (report.dx_max, report.dt_max) if report is not None else (None, None)
        spatial_label = 'spacing' if self._check_spacing_range() is not None else 'dx'
        advice = _limits(dx_max, dt_max, getattr(report, 'length_unit', None),
                         getattr(report, 'time_unit', None), spatial_label=spatial_label)
        message += f" Adjust dt and {spatial_label} manually"
        if advice:
            message += f"; check() suggests {', '.join(advice)}."
        elif report is not None:
            message += "; check() finds no violated stability limit at the initial state, so reduce dt."
        else:
            message += "."
        return NumericalInstabilityError(message, **location, x=x, time_index=index,
                                         time=time, dx_max=dx_max, dt_max=dt_max)

    def solve(self, verbose=True):
        """Solve the coupled model equations across all time steps.

        Args:
            verbose (bool): If ``True`` (default), print progress and
                estimated runtime.
        """

        self._require_history("solve")
        self.reset()
        report = self._solve_check()
        self._warn_reaction_step(report)
        self._history_input_errors = []
        try:
            with np.errstate(invalid='raise'):
                for i in range(1, len(self.time)):
                    self.integrate_one_timestep(i)
                    if verbose:
                        self.estimate_time_of_computation(i)
        except FloatingPointError as inst:
            if any(inst is error for error in self._history_input_errors):
                raise
            raise self._instability_error(
                self._instability_context(inst), i, float(self.time[i]), report, inst) from inst
        finally:
            del self._history_input_errors
            # TIME is internal to the solve. reconstruct_rates() rebuilds it.
            self.species.pop('TIME', None)
            self.dcdt.pop('TIME', None)
            self.profiles.pop('TIME', None)

    def estimate_time_of_computation(self, i):
        """Estimate total wall time from the first 100 time steps.

        Args:
            i (int): Current time-step index.
        """

        if i == 1:
            self.start_computation_time = time.time()
            print("Simulation started:\n\t",
                  time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()))
        if i == 100:
            total_t = len(self.time) * (
                time.time() - self.start_computation_time
            ) / 100
            m, s = divmod(total_t, 60)
            h, m = divmod(m, 60)
            print(
                "\n\nEstimated time of the code execution:\n\t %dh:%02dm:%02ds"
                % (h, m, s))
            print("Will finish approx.:\n\t",
                  time.strftime("%Y-%m-%d %H:%M:%S",
                                time.localtime(time.time() + total_t)))

    def henry_equilibrium_integrate(self, i):
        """Partition the stored concentrations and refresh transport inputs."""
        self._require_step_stage('henry_equilibrium_integrate')
        projected = {}
        for eq in self.henry_law_equations:
            aq, gas = eq['aq'], eq['gas']
            theta_aq, theta_gas = self._phase_fractions(eq)
            aq_values, gas_values = equilibriumsolver.solve_partition_equilibrium(
                projected.get(aq, self.species[aq]['concentration'][:, i]),
                projected.get(gas, self.species[gas]['concentration'][:, i]),
                eq['Hcc'], theta_aq, theta_gas)
            projected[aq], projected[gas] = aq_values, gas_values
        self._check_equilibrium_negative(i, projected)
        if self._step_ledger is not None:
            self._step_ledger.equilibrium("henry_amounts", self, i, projected)
        for name, values in projected.items():
            self._write_equilibrium_profile(i, name, values)

    def _check_equilibrium_negative(self, i, projected):
        rows = {name: projected[name] for name, policy in self._negative_policies().items()
                if policy == 'raise' and name in projected}
        refs = {name: self.species[name]['concentration'][:, i] for name in rows}
        self._check_negative('equilibrium', i, rows, refs)

    def _write_equilibrium_profile(self, i, name, values):
        species = self.species[name]
        species['concentration'][:, i] = values
        self.profiles[name] = species['concentration'][:, i]
        if species.get('int_transport'):
            self._update_transport_rhs(name)

    def _phase_fractions(self, eq):
        """Return the aqueous and gas volume weights for a partition equation."""
        return 1.0, eq.get('gas_water_ratio', 1.0)

    def _validate_gas_water_ratio(self, ratio):
        """Return a finite non-negative scalar as a float."""
        if (isinstance(ratio, bool)
                or not isinstance(ratio, (int, float, np.integer, np.floating))
                or not 0 <= ratio < np.inf):
            raise ValueError(
                f"gas_water_ratio must be a finite non-negative number, got {ratio!r}")
        return float(ratio)

    def _has_acid_base(self):
        return bool(self.acid_base_components or any(self._water_diagnostic_names))

    def _new_acid_base_system(self):
        return phcalc.System(*(c['pH_object'] for c in self.acid_base_components),
                             pKw=self._acid_base_pKw, conc_to_molar=self._conc_to_molar)

    def _acid_base_totals(self, i, concentrations=None, *, exclude=None):
        """Read model-unit component totals from history or the current profiles."""
        def read(name):
            if concentrations is not None and name in concentrations:
                return np.broadcast_to(np.asarray(concentrations[name], dtype=float), (self.N,))
            if i is None:
                return self.profiles[name]
            return self.species[name]['concentration'][:, i]

        totals = []
        for component in self.acid_base_components:
            name = component.get('total')
            if name is not None and name == exclude:
                total = np.zeros(self.N)
            elif name is not None:
                total = read(name).copy()
            else:
                with np.errstate(invalid='ignore', over='ignore'):
                    total = sum(read(name) for name in component['species'])
            totals.append(self._checked_acid_base_total(total, component, i))
        return totals

    @staticmethod
    def _checked_acid_base_total(total, component, i):
        if not np.all(np.isfinite(total)):
            names = component.get('total', component['species'])
            raise NumericalInstabilityError(
                f"Non-finite total concentration of acid-base component {names} "
                f"at time index {i}.")
        if isinstance(component['pH_object'], phcalc.Acid) and np.any(total < 0):
            warnings.warn("Negative total concentration of an acid-base component "
                          "was treated as zero in the pH charge balance.",
                          RuntimeWarning, stacklevel=5)
            return np.maximum(total, 0.0)
        return total

    def _solve_acid_base_profile(self, i, guess, *, save_solution=False):
        totals = self._acid_base_totals(i)
        system = self.acid_base_system
        try:
            pH, nit, converged = system._solve_ph(guess, concs=totals)
        except phcalc._ChargeBoundsError as error:
            raise NumericalInstabilityError(
                f"Non-finite charge bounds in the acid-base system at time index {i}."
            ) from error
        for component, total in zip(self.acid_base_components, totals):
            component['pH_object'].conc = total[-1]
        system.pH = pH[-1]
        if save_solution:
            fun = None
            if system._has_node_constants():
                fun = np.abs(system._charge_balance(pH, totals)[0][-1:])
            system._set_solution(pH[-1:], nit, converged, fun=fun)
        return pH

    def acid_base_solve_ph(self, i):
        """Solve charge balance at every node and keep the last node's diagnostics."""
        self._require_step_stage('acid_base_solve_ph')
        pH = self._acid_base_ph_profile(i)
        self._check_equilibrium_negative(i, {'pH': pH})
        self._write_equilibrium_profile(i, 'pH', pH)

    def _acid_base_ph_profile(self, i):
        concentrations = self.species['pH']['concentration']
        guess = concentrations[:, i - 1] if i > 0 else None
        return self._solve_acid_base_profile(i, guess, save_solution=(i == len(self.time) - 1))

    def add_partition_equilibrium(self, aq, gas, Hcc, *, gas_water_ratio=None):
        """Register equilibrium between aqueous and gas or sorbed species.

        The partition conserves theta_aq * C_aq + theta_gas * C_gas in
        Column, and C_aq + gas_water_ratio * C_gas in Batch.

        Args:
            aq (str): Name of the aqueous species.
            gas (str): Name of the gas or sorbed species.
            Hcc (float or array): Dimensionless equilibrium constant, C_aq / C_gas.
            gas_water_ratio (float or None): Batch only. Volume of the gas or
                sorbed phase per volume of water. None means equal volumes.
                Zero represents no gas or sorbed phase volume.
        """
        self._assert_setup()
        self._validate_henry_diagnostics(aq, gas)
        equilibriumsolver._checked(Hcc, "Henry's constant")
        equation = {'aq': aq, 'gas': gas, 'Hcc': Hcc}
        if gas_water_ratio is not None:
            equation['gas_water_ratio'] = self._validate_gas_water_ratio(gas_water_ratio)
        self.henry_law_equations.append(equation)

    def henry_equilibrium(self, aq, gas, Hcc, *, gas_water_ratio=None):
        """Alias for :meth:`add_partition_equilibrium`, with Hcc = C_aq / C_gas.

        Uses species volume fractions in Column and the optional
        gas_water_ratio in Batch to conserve bulk mass.
        """
        self.add_partition_equilibrium(aq, gas, Hcc, gas_water_ratio=gas_water_ratio)

    def _validate_henry_diagnostics(self, aq, gas):
        diagnostics = self.__dict__.get('diagnostics', {})
        generated = ('pH',) if self._has_acid_base() else ()
        if any(name in diagnostics or name in generated for name in (aq, gas)):
            raise ValueError("Henry partitioning requires species, not acid-base diagnostics.")

    def _validate_total(self, name):
        if self.ph_coupling == 'implicit' and name == 'pH':
            raise ValueError("The 'pH' diagnostic cannot be an implicit charge input.")
        if name not in self.species:
            raise ValueError(f"Acid-base total or read-only ion {name!r} must be a registered species.")
        for component in self.acid_base_components:
            if name == component.get('total') or name in component['species']:
                raise ValueError(f"Species {name!r} is already in an acid-base component.")

    def add_ion(self, name, charge, *, read_only=False):
        """Register a nondissociating ion, optionally reading it without redistribution."""
        self._assert_setup()
        ion = phcalc.Neutral(charge=charge, conc=np.nan)
        component = {'species': [name], 'pH_object': ion}
        if read_only:
            self._validate_total(name)
            component.update(species=(), total=name, diagnostics=())
            if self.ph_coupling == 'implicit' and float(ion.charge) != 0.0:
                self._implicit_ph_has_charge = True
        else:
            self._validate_legacy_acid_base_names([name])
            if self.ph_coupling == 'implicit':
                self._implicit_ph_legacy = True
        self.acid_base_components.append(component)

    def _validate_legacy_acid_base_names(self, names):
        read_only = {c['total'] for c in self.acid_base_components if 'total' in c}
        if read_only.intersection(names):
            raise ValueError("A read-only total or ion cannot belong to another component.")

    def _validated_acid(self, species, pKa, charge):
        constants = np.array(pKa, dtype=float, ndmin=1)
        if constants.ndim != 1 and not (constants.ndim == 2 and constants.shape[0] == self.N):
            raise ValueError("add_acid: pKa must be uniform or have one row per model node.")
        count = constants.shape[-1]
        if isinstance(species, (str, bytes)) or len(species) != count + 1:
            raise ValueError(
                "add_acid: species must be a sequence with one name per protonation state "
                f"(len(species) == len(pKa) + 1). Got {species!r} and {count} pKa value(s).")
        if np.any(constants[..., 1:] < constants[..., :-1]):
            raise ValueError("add_acid: pKa must be in ascending order.")
        return phcalc.Acid(pKa=constants, charge=charge, conc=np.nan)

    def add_acid(self, species, pKa, charge=0, *, total=None):
        """Register protonation states from most to least protonated.

        Supply ascending pKa values, either uniform or with one row per node.
        With a registered total, the names identify diagnostics. Otherwise
        equilibrium redistributes the concentrations of the named species.
        """
        self._assert_setup()
        acid = self._validated_acid(species, pKa, charge)
        if total is None:
            self._validate_legacy_acid_base_names(species)
            component = {'species': species, 'pH_object': acid}
            if self.ph_coupling == 'implicit':
                self._implicit_ph_legacy = True
        else:
            self._validate_total(total)
            self._validate_new_diagnostics(species)
            for name in species:
                self._add_diagnostic(name, total=total)
            component = {'species': (), 'total': total, 'diagnostics': tuple(species),
                         'pH_object': acid}
            if self.ph_coupling == 'implicit' and np.any(acid.charge):
                self._implicit_ph_has_charge = True
        self.acid_base_components.append(component)

    def add_background_charge(self, name):
        """Register a nonreacting tracer with unit positive charge.

        Allow signed concentrations unless the species has an explicit policy.
        """
        if self._background_charge is not None:
            raise ValueError("Only one background charge species may be registered.")
        self.add_ion(name, 1, read_only=True)
        species = self.species[name]
        if species.get('negative_policy') in (None, 'allow'):
            species.update(negative_policy='allow', allow_negative=True)
        self._background_charge = name

    def _validate_new_diagnostics(self, names):
        for name in names:
            self._validate_species_name(name)
            if name == 'pH' or name in self.constants or name in self.functions or name in self.rates:
                raise ValueError(f"Acid-base diagnostic {name!r} collides with an expression name.")
        if len(set(names)) != len(names):
            raise ValueError("Acid-base diagnostic names must be distinct.")

    def _add_diagnostic(self, name, *, total=None):
        diagnostics = self.__dict__.setdefault('diagnostics', DotDict({}))
        bindings = self.__dict__.setdefault('_acid_base_bindings', {})
        shape = (self.N, self.time.size)
        diagnostic = diagnostics[name] = DotDict(concentration=np.zeros(shape))
        if total is not None:
            diagnostic['total'] = total
            diagnostic['alpha'] = np.zeros(shape)
        bindings[self._diagnostic_binding_name(name, diagnostic)] = np.zeros(self.N)

    @staticmethod
    def _diagnostic_binding_name(name, diagnostic):
        return '_pml_alpha_' + name if 'alpha' in diagnostic else name

    def add_water_diagnostics(self, hydrogen='H', hydroxide='OH'):
        """Expose hydrogen and hydroxide concentrations in model units."""
        self._assert_setup()
        if any(self._water_diagnostic_names):
            raise ValueError("Water diagnostics are already registered.")
        names = [name for name in (hydrogen, hydroxide) if name is not None]
        self._validate_new_diagnostics(names)
        for name in names:
            self._add_diagnostic(name)
        self._water_diagnostic_names = hydrogen, hydroxide

    def set_constants(self, values=None, /, **kwargs):
        """Atomically update existing numeric constants between integration steps.

        Pass a mapping, keyword arguments, or both with disjoint keys. Each
        value must be a finite real scalar or have shape (N,). Array inputs
        are copied into Lab-owned storage. pKa, pKw and conc_to_molar can
        update the acid-base system in the same call.
        """
        if values is not None:
            if not isinstance(values, Mapping):
                raise TypeError("set_constants() requires a mapping as its positional argument")
            duplicates = values.keys() & kwargs.keys()
            if duplicates:
                raise TypeError(f"set_constants() got multiple values for {sorted(duplicates)}")
            kwargs = {**values, **kwargs}
        if not kwargs:
            return

        acid_base = self._split_constant_updates(kwargs)
        plan = self._constant_update_plan(kwargs)
        if acid_base:
            self._apply_acid_base_constants(self._validate_acid_base_constants(**acid_base))
        if plan:
            self._apply_constant_updates(plan)
        if '_constants_changed_in_run' in self.__dict__:
            self._constants_changed_in_run = True

    def _split_constant_updates(self, updates):
        unknown = updates.keys() - self.constants.keys() - _ACID_BASE_CONSTANT_KEYS
        if unknown:
            raise KeyError(f"Unknown constants: {sorted(unknown, key=str)}")
        acid_base = {}
        for name in updates.keys() & _ACID_BASE_CONSTANT_KEYS:
            if name not in self.constants:
                acid_base[name] = updates.pop(name)
            elif self.acid_base_components:
                raise ValueError(f"{name!r} is both a constant and an acid-base keyword; "
                                 "rename the constant or call set_acid_base_constants()")
        return acid_base

    def _numeric_binding(self, value):
        if isinstance(value, np.ndarray):
            return value.dtype.kind in 'iuf' and value.shape in ((), (1,), (self.N,))
        return (isinstance(value, (int, float, np.integer, np.floating))
                and not isinstance(value, (bool, np.timedelta64)))

    def _constant_value(self, name, value):
        if type(value) is float:
            if isfinite(value):
                return value
        elif (type(value) is np.ndarray and value.dtype == np.float64
              and value.shape in ((), (self.N,)) and np.isfinite(value).all()):
            return float(value) if value.ndim == 0 else value
        expected = f"constant {name!r} requires a finite real scalar or shape ({self.N},) for N={self.N}"
        try:
            array = np.asarray(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{expected}, got {type(value).__name__} with no regular shape") from error
        if array.dtype.kind in 'iuf' and array.shape in ((), (self.N,)):
            with np.errstate(over='ignore'):
                normalized = np.asarray(array, dtype=np.float64)
            if np.isfinite(normalized).all():
                return float(normalized) if normalized.ndim == 0 else normalized
        raise ValueError(f"{expected}, got shape {array.shape} and dtype {array.dtype}")

    def _constant_update_plan(self, updates):
        owned = self.__dict__.get('_constant_arrays', {})
        plan = {}
        for name, value in updates.items():
            current = self.constants[name]
            if not self._numeric_binding(current):
                raise ValueError(f"constant {name!r} holds {type(current).__name__}; "
                                 f"set_constants updates numeric constants only (scalar or shape ({self.N},))")
            value = self._constant_value(name, value)
            if not isinstance(value, np.ndarray):
                plan[name] = (value, None)
                continue
            target = owned.get(name)
            if target is not current or target.shape != value.shape or target.dtype != value.dtype:
                target = None
            if target is not None and not target.flags.writeable:
                raise ValueError(f"Lab-owned array for constant {name!r} is read-only")
            plan[name] = (value, target)

        self._copy_constant_sources(plan)
        return plan

    @staticmethod
    def _copy_constant_sources(plan):
        # Prepare fresh owned arrays and capture sources that overlap any
        # existing target before assigning to it.
        targets = [target for _, target in plan.values() if target is not None]
        for name, (value, target) in plan.items():
            if isinstance(value, np.ndarray):
                if target is None or any(np.may_share_memory(value, other) for other in targets):
                    plan[name] = (value.copy(), target)

    def _apply_constant_updates(self, plan):
        owned = self.__dict__.setdefault('_constant_arrays', {})
        for name, (value, target) in plan.items():
            if target is not None:
                target[:] = value
            else:
                self.constants[name] = value
                if isinstance(value, np.ndarray):
                    owned[name] = value
                else:
                    owned.pop(name, None)

    def _acid_constant_updates(self, pKa):
        acids = {}
        for component in self.acid_base_components:
            acid = component['pH_object']
            if isinstance(acid, phcalc.Acid):
                names = component.get('diagnostics', component['species'])
                key = component.get('total', names[0])
                acids[key] = acid, names
        updates = []
        for key, constants in pKa.items():
            acid, names = acids[key]
            updates.append((acid, self._validated_acid(names, constants, acid.charge[0])))
        return updates

    def set_acid_base_constants(self, *, pKa=None, pKw=None, conc_to_molar=None):
        """Validate all updates, then refresh speciation for the current profiles.

        Map pKa updates by total name or first legacy species name. pKw can
        be scalar or per-node. conc_to_molar converts model units to mol/L.
        Stored history stays intact.
        """
        plan = self._validate_acid_base_constants(pKa=pKa, pKw=pKw, conc_to_molar=conc_to_molar)
        self._apply_acid_base_constants(plan)

    def _validate_acid_base_constants(self, *, pKa=None, pKw=None, conc_to_molar=None):
        updates = self._acid_constant_updates({} if pKa is None else pKa)
        pKw = self._acid_base_pKw if pKw is None else phcalc._validate_pkw(pKw, self.N)
        scale = (self._conc_to_molar if conc_to_molar is None
                 else phcalc._validate_conc_to_molar(conc_to_molar))
        return updates, pKw, scale

    def _apply_acid_base_constants(self, plan):
        updates, pKw, scale = plan
        system = self.acid_base_system
        previous = self._acid_base_pKw, self._conc_to_molar
        system_state = vars(system).copy()
        component_states = [(c['pH_object'], vars(c['pH_object']).copy())
                            for c in self.acid_base_components]
        try:
            for acid, updated in updates:
                acid._set_constants(updated.pKa, updated.Ka)
            self._acid_base_pKw, self._conc_to_molar = pKw, scale
            system.pKw = pKw
            system.conc_to_molar = scale
            if self._acid_base_ready:
                self._refresh_acid_base_constants()
            else:
                self._refresh_implicit_ph_bindings()
        except Exception:
            self._acid_base_pKw, self._conc_to_molar = previous
            for obj, state in (*component_states, (system, system_state)):
                vars(obj).clear()
                vars(obj).update(state)
            raise

    def _refresh_acid_base_constants(self, slot=None):
        current_ph = self.profiles['pH']
        saved_ph = current_ph.copy()
        bindings = self._acid_base_bindings
        saved_bindings = {name: values.copy() for name, values in bindings.items()}
        try:
            pH = self._solve_acid_base_profile(None, current_ph, save_solution=True)
            # slot=1 also writes the imported step's diagnostics from the same fractions.
            self._update_acid_base_diagnostics(slot, pH)
        except Exception:
            current_ph[:] = saved_ph
            for name, values in saved_bindings.items():
                bindings[name][:] = values
            raise
        self.profiles['pH'] = pH
        self._refresh_implicit_ph_bindings()

    def _refresh_implicit_ph_bindings(self):
        if self.ph_coupling != 'implicit':
            return
        bindings = self.__dict__.setdefault('_implicit_ph_bindings', {})
        for key, value in zip(_implicit_ph.WATER_KEYS, (self._acid_base_pKw, self._conc_to_molar)):
            self._write_implicit_ph_binding(bindings, key, value)
        for a, component in enumerate(self.acid_base_components):
            names = component.get('diagnostics', ())
            keys = _implicit_ph.acid_keys(a, names)
            if keys:
                beta = component['pH_object']._log_beta
                for k, key in enumerate(keys, 1):
                    self._write_implicit_ph_binding(bindings, key, beta[..., k])

    def _write_implicit_ph_binding(self, bindings, key, value):
        if key not in bindings:
            bindings[key] = np.empty(self.N)
        bindings[key][:] = value

    def _implicit_ph_structure(self):
        rows = {name: j for j, name in enumerate(self.species)}
        parts = []
        for component in self.acid_base_components:
            names = tuple('_pml_alpha_' + name for name in component['diagnostics'])
            z = float(np.ravel(component['pH_object'].charge)[0])
            parts.append((rows[component['total']], z, names))
        return _implicit_ph.Structure(tuple(parts), self._water_diagnostic_names, self._background_charge)

    def background_charge_for_ph(self, pH, concentrations=None, *, i=0):
        """Calculate the background tracer concentration for a prescribed pH."""
        if self._background_charge is None:
            raise ValueError("Register a background charge species first.")
        pH = np.broadcast_to(np.asarray(pH, dtype=float), (self.N,))
        if not np.all(np.isfinite(pH)):
            raise ValueError("pH must be finite.")
        totals = self._acid_base_totals(i, concentrations, exclude=self._background_charge)
        system = self._new_acid_base_system()
        charge, _ = system._charge_balance(pH, totals)
        return -charge / system.conc_to_molar

    def _validate_acid_base_names(self):
        diagnostics = self.__dict__.get('diagnostics') or ()
        if self.ph_coupling == 'implicit':
            diagnostics = {'pH', *diagnostics}
        if diagnostics:
            self._validate_diagnostic_expressions(diagnostics)
        for component in self.acid_base_components:
            if 'total' in component and component['total'] not in self.species:
                raise ValueError(f"Acid-base total or ion {component['total']!r} is unregistered.")
        for equation in self.henry_law_equations:
            self._validate_henry_diagnostics(equation['aq'], equation['gas'])
        background = self._background_charge
        if background is not None and not _is_zero_dcdt(self._merged_dcdt().get(background)):
            raise ValueError("Background charge must have a zero reaction term.")

    def _validate_diagnostic_expressions(self, diagnostics):
        for namespace in (self.constants, self.functions, self.rates):
            for name in namespace:
                if name in diagnostics or name.startswith('_pml_'):
                    raise ValueError(f"Expression name {name!r} is reserved for acid-base diagnostics.")

    def acid_base_equilibrium_solve(self, i):
        """Solve acid-base equilibrium equations at time step ``i``.

        Args:
            i (int): Time-step index.
        """

        self._require_step_stage('acid_base_equilibrium_solve')
        if 'raise' in self._negative_policies().values():
            self._commit_acid_base_projection(i, self._acid_base_ph_profile(i), write_ph=True)
        else:
            self.acid_base_solve_ph(i)
            self.acid_base_update_concentrations(i)

    def acid_base_update_concentrations(self, i):
        """Redistribute component totals using the pH already stored at step i."""
        self._require_step_stage('acid_base_update_concentrations')
        self._commit_acid_base_projection(i, self.species['pH']['concentration'][:, i])

    def _commit_acid_base_projection(self, i, pH, *, write_ph=False):
        projected = {'pH': pH} if write_ph else {}
        fractions = {}
        for component in self.acid_base_components:
            if len(component['species']):
                self._project_acid_base_species(i, pH, component, projected, fractions)
        self._check_equilibrium_negative(i, projected)
        if self._step_ledger is not None:
            self._step_ledger.equilibrium("acid_base_amounts", self, i, projected)
        for name, values in projected.items():
            self._write_equilibrium_profile(i, name, values)
        for name, fraction in fractions.items():
            if 'alpha' in self.species[name]:
                self.species[name]['alpha'][:, i] = fraction
        if self.__dict__.get('diagnostics'):
            self._update_acid_base_diagnostics(i, self.species['pH']['concentration'][:, i])

    def _project_acid_base_species(self, i, pH, component, projected, fractions):
        species = component['species']
        alphas = np.atleast_2d(component['pH_object'].alpha(pH))
        total = 0
        for name in species:
            total += projected.get(name, self.species[name]['concentration'][:, i])
        for name, fraction in zip(species, alphas.T):
            projected[name] = total * fraction
            fractions[name] = fraction

    def _update_acid_base_diagnostics(self, i, pH):
        for component in self.acid_base_components:
            names = component.get('diagnostics')
            if names:
                self._update_acid_diagnostics(i, pH, component, names)
        hydrogen, hydroxide = self._water_diagnostic_names
        if hydrogen is not None:
            self._write_water_diagnostic(i, hydrogen, 10.0**(-pH) / self._conc_to_molar)
        if hydroxide is not None:
            self._write_water_diagnostic(i, hydroxide,
                                         10.0**(pH - self._acid_base_pKw) / self._conc_to_molar)

    def _update_acid_diagnostics(self, i, pH, component, names):
        alpha = np.atleast_2d(component['pH_object'].alpha(pH))
        for name, fraction in zip(names, alpha.T):
            diagnostic = self.diagnostics[name]
            self._acid_base_bindings['_pml_alpha_' + name][:] = fraction
            if i is not None:
                diagnostic['alpha'][:, i] = fraction
                total = self.species[component['total']]['concentration'][:, i]
                diagnostic['concentration'][:, i] = total * fraction

    def _write_water_diagnostic(self, i, name, values):
        self._acid_base_bindings[name][:] = values
        if i is not None:
            self.diagnostics[name]['concentration'][:, i] = values

    def _expression_functions(self):
        diagnostics = self.__dict__.get('diagnostics')
        if not diagnostics:
            return self.functions
        generated = {name: f"{d['total']} * _pml_alpha_{name}" for name, d in diagnostics.items()
                     if 'alpha' in d}
        return {**generated, **self.functions}

    def add_rate(self, name: str, expression: str, *, per: str | None = 'aqueous') -> None:
        """Register a reaction rate per unit of the selected carrier.

        Use per=None to store a plain rate with no automatic conversion.
        """
        self._assert_setup()
        self._validate_rate_name(name)
        if name in self.__dict__.get('_reactions', ()):
            raise ValueError(f"Rate {name!r} belongs to a reaction; edit rates[{name!r}] to change "
                             "its expression")
        if not isinstance(expression, str):
            raise TypeError("rate expression must be a string")
        self._validate_rate_basis(per)
        if not isinstance(self.rates, phase.RateExpressions):
            self.rates = phase.RateExpressions(self.rates)
        self.rates.declare(name, expression, per)

    def add_reaction(self, name: str, equation: str | Mapping[str, Real | str], rate: str, *,
                     per: str | None = None) -> None:
        """Declare a reaction and add its terms to the solver derivatives.

        Use 'reactants -> products' or a mapping of species to signed coefficients.
        Store the expression in rates[name]. In a Column, per selects the rate's
        carrier when changed species have different capacities. Each contribution
        is scaled by the rate carrier's capacity divided by the target capacity.
        Batch requires per=None. Hand-written dcdt entries remain editable.
        """
        self._assert_setup()
        self._validate_rate_name(name)
        if name in self.__dict__.get('_reactions', ()):
            raise ValueError(f"{name!r} is already a reaction")
        if name in self.rates:
            raise ValueError(f"{name!r} is already a rate")
        if not isinstance(rate, str):
            raise TypeError("rate expression must be a string")
        parse = stoichiometry.from_mapping if isinstance(equation, Mapping) else stoichiometry.parse_equation
        species = {name: self.species[name] for name in self._physical_species() if name != 'TIME'}
        sides = parse(equation, species, self.constants, self.diagnostics)
        reaction = stoichiometry.Reaction(name, *sides, per)
        net = reaction.net()
        if not net:
            raise ValueError(f"Reaction {name!r} changes no species: every species has the "
                             "same coefficient on both sides")
        stoichiometry._check_float_range(name, net)
        self._validate_reaction_per(reaction)
        self._check_reaction_carriers(reaction)
        self.rates[name] = rate
        self.__dict__.setdefault('_reactions', {})[name] = reaction
        if self.ph_coupling == 'implicit' and 'pH' in net:
            self._implicit_ph_has_reaction_term = True

    def _validate_reaction_per(self, reaction):
        if reaction.per is not None:
            raise ValueError(f"Reaction {reaction.name!r}: per is not supported by {type(self).__name__}")

    def _check_reaction_carriers(self, reaction):
        pass

    def _validate_reactions(self):
        for reaction in self.__dict__.get('_reactions', {}).values():
            if reaction.name not in self.rates:
                raise ValueError(f"Reaction {reaction.name!r} has no rate: rates[{reaction.name!r}] "
                                 "was removed")
            self._check_reaction_carriers(reaction)

    def _merged_dcdt(self):
        reactions = self.__dict__.get('_reactions')
        if not reactions:
            return self.dcdt
        return stoichiometry.merge(self.dcdt, reactions.values(), _is_zero_dcdt)

    def reaction_table(self) -> stoichiometry.ReactionTable:
        """Return declared reactions and physical species balances before phase conversion."""
        merged = self._merged_dcdt()
        balance = {name: str(merged.get(name, '0')) for name in self._physical_species()
                   if name != 'TIME'}
        reactions = self.__dict__.get('_reactions', {}).values()
        return stoichiometry.table(reactions, self.rates, balance)

    def _validate_rate_name(self, name):
        if (not isinstance(name, str) or not name.isidentifier()
                or keyword.iskeyword(name) or name.startswith('_')):
            raise ValueError(f"Invalid rate name: {name!r}")
        namespaces = (self.species, self.diagnostics, self.constants, self.functions,
                      _RESERVED_SPECIES_NAMES)
        if any(name in namespace for namespace in namespaces):
            raise ValueError(f"Rate {name!r} collides with an expression name")

    def _validate_rate_basis(self, per):
        if per is not None and not isinstance(per, str):
            raise ValueError(f"per must be a string or None, got {per!r}")

    def _rate_bases(self):
        basis = self.rates._basis if isinstance(self.rates, phase.RateExpressions) else {}
        reactions = self.__dict__.get('_reactions')
        if reactions:
            return {**basis, **{name: reaction.per for name, reaction in reactions.items()
                                if reaction.per is not None}}
        return basis

    @property
    def rate_basis(self) -> Mapping[str, str]:
        """A read-only view of the bases declared via add_rate() and add_reaction()."""
        return MappingProxyType(self._rate_bases())

    def effective_dcdt(self) -> dict[str, str]:
        """Return a fresh copy of the validated derivatives used by the solvers."""
        dcdt = self._reaction_dcdt()
        self._validate_phase_factor_names(self.__dict__.get('_phase_factors', ()))
        self._refresh_phase_factors()
        return dict(dcdt)

    def _rate_structure(self, names):
        basis = self._rate_bases()
        structure = (tuple(basis.items()),) if basis else ()
        reactions = self.__dict__.get('_reactions')
        if reactions:
            structure += (('reactions', tuple(r.structure() for r in reactions.values())),)
        return structure

    def _phase_plan(self, dcdt):
        return dcdt, {}

    def _refresh_phase_factors(self, factors=None, bindings=None):
        pass

    def _validate_phase_factor_names(self, factors):
        for name in factors:
            if name in self.constants or name in self.functions or name in self.rates:
                raise ValueError(f"Generated phase factor {name!r} collides with an expression name")

    def _planned(self):
        return bool(self.__dict__.get('_reactions') or self._rate_bases())

    def _reaction_dcdt(self):
        cached = self.__dict__.get('_phase_cache')
        planned = self._planned()
        if not planned and cached is None:
            return self.dcdt
        key = (tuple((name, str(expr)) for name, expr in self.dcdt.items()),
               self._rate_structure(tuple(self.species)))
        if cached is not None and cached[0] == key:
            return self.dcdt if cached[1] is None else cached[1]
        dcdt, factors = self._phase_plan(self._merged_dcdt())
        self._bind_phase_factors(factors)
        self._phase_cache = (key, None if dcdt is self.dcdt else dcdt) if planned else None
        if cached is not None:
            self._drop_compiled()
        return dcdt

    def _bind_phase_factors(self, factors):
        self._validate_phase_factor_names(factors)
        previous = self.__dict__.get('_phase_bindings', {})
        bindings = {name: previous[name] if name in previous else np.empty(self.N)
                    for name in factors}
        self._refresh_phase_factors(factors, bindings)
        self._phase_factors, self._phase_bindings = factors, bindings

    def _rate_texts(self, dcdt):
        groups = self._expression_functions(), self.rates, dcdt
        if not any('**' in str(text) for group in groups for text in group.values()):
            return groups
        lists = self.ode_method in ('rk4', 'butcher5')  # numexpr reads a list as an array
        whole, others = (names - self.species.keys()
                         for names in expressions.constant_names(self.constants, lists=lists))
        key = tuple(tuple((name, str(text)) for name, text in group.items()) for group in groups), whole, others
        cached = self.__dict__.get('_rate_text_cache')
        if cached is None or cached[0] != key:
            cooked = expressions.normalize_rate_powers(whole, *groups, others=others)
            self._rate_text_cache = cached = key, cooked
        return cached[1]

    def _rate_constants(self):
        wide = expressions.wide_rate_constants(self.constants)
        return ChainMap(wide, self.constants) if wide else self.constants

    def _expression_constants(self):
        acid = self.__dict__.get('_acid_base_bindings')
        phases = self.__dict__.get('_phase_bindings')
        constants = self._rate_constants()
        if phases:
            return ChainMap(constants, acid or {}, phases)
        return ChainMap(constants, acid) if acid else constants

    def _reaction_constants(self):
        if self.ph_coupling == 'implicit':
            return ChainMap(self._implicit_ph_bindings, self._rate_constants(),
                            self.__dict__.get('_phase_bindings', {}))
        return self._expression_constants()

    def _expression_values(self, *, exclude_species=()):
        generated = self._expression_functions().keys() - self.functions.keys()
        species = self.species.keys() - exclude_species if exclude_species else self.species
        return {*species, *self._expression_constants(), *generated}

    def _expression_check(self) -> UnusedNames:
        """Raise ExpressionError for an invalid expression and return unused names."""
        self._validate_reactions()
        return expressions.check_expressions(
            self._expression_values(), self.functions, self.rates, self._merged_dcdt(),
            self.ode_method, self.constants)

    def _check_expressions(self):
        """Check after generated species exist and warn on unused names or solver 't'."""
        unused = self._expression_check()
        if unused and unused != self.__dict__.get('_unused_names_warned'):
            warnings.warn(unused.message(), expressions.UnusedNameWarning,
                          stacklevel=_reaction_warning_stacklevel())
        self._unused_names_warned = unused
        solver_time = expressions._solver_time_use(
            self._expression_values(), self.functions, self.rates, self._merged_dcdt())
        if solver_time is not None and solver_time != self.__dict__.get('_solver_time_warned'):
            warnings.warn(expressions._solver_time_deprecation_message(solver_time), FutureWarning,
                          stacklevel=_reaction_warning_stacklevel())
        self._solver_time_warned = solver_time
        if self.__dict__.get('_growth_checked'):
            return
        self._growth_checked = True
        grown = self._zero_start_growth_species()
        if grown:
            warnings.warn(f"These species start at 0 and only grow from themselves, so their reactions keep them at 0: "
                          f"{grown}. Set a small init_conc, for example 1e-6, for a species that should grow.", UserWarning,
                          stacklevel=_reaction_warning_stacklevel())

    def _zero_start_growth_species(self):
        explicit = self.ode_method in ('rk4', 'butcher5')  # they read the plain value
        allowed = self._allow_negative_species()
        signed = allowed | (self.species.keys() & {'pH'})
        signed.update(name for name, entry in self.species.items() if np.any(entry['concentration'][:, 0] < 0))
        species = self.species.keys() - allowed if explicit else self._zero_floor_species()
        constants = {name: value for name, value in self._rate_constants().items() if name not in self.species}
        functions, rates, dcdt = self._rate_texts(self._merged_dcdt())
        declared = dict(zip(self.functions, map(functions.get, self.functions)))
        # A diagnostic such as HS is a share of its total.
        signed |= {name for name, entry in self.__dict__.get('diagnostics', {}).items() if entry.get('total') in signed}
        return [name for name in _argument_floor.grown_from_itself(
            species, declared, rates, dcdt,
            constants=constants, clamped=self.non_negative_rates, signed=signed)
            if self._starts_absent(name)]

    def _starts_absent(self, name):
        """Return whether a species starts at 0 and neither a boundary nor an equilibrium supplies it."""
        species = self.species[name]
        supply = species['concentration'][:, 0], species.get('bc_top_value', 0), species.get('bc_bot_value', 0)
        return not (any(map(np.any, supply)) or any(species.get('_bc_inputs', ()))  # values that change with time
                    or species.get('bc_top_type') == 'reservoir' or self._is_equilibrium_species(name))

    def _acid_base_histories(self):
        return {
            self._diagnostic_binding_name(name, d): d.get('alpha', d['concentration'])
            for name, d in self.__dict__.get('diagnostics', {}).items()
        }

    def init_rates_arrays(self):
        """allocates zero matrices for rates
        """

        self._require_initialization_stage('init_rates_arrays')
        for rate in self.rates:
            self.estimated_rates[rate] = np.zeros((self.N, self.time.size))

    def _exec_ode_function(self, func_str, func_name, *, live_constants=False):
        """Execute a dynamically generated ODE function string and return the function.

        Arguments:
            func_str: generated source or compiled code for the function
            func_name: name of the function to extract from local namespace
            live_constants: bind the current mapping for the batched fallback

        Returns:
            The compiled function object
        """
        constants = self._expression_constants()
        scope = desolver.expression_namespace()
        if live_constants:
            scope['_pml_constants'] = lambda name: desolver._legacy_numpy_scalar(constants[name])
        else:
            scope['_pml_constants'] = desolver._runtime_constant_values(constants)
        local_vars = {}
        exec(func_str, scope, local_vars)
        return local_vars[func_name]

    def _negative_policies(self):
        """Resolve concentration policies in species registration order."""
        model = self._negative_policy
        policies = {}
        for name, species in self.species.items():
            explicit = species.get('negative_policy')
            if explicit is not None:
                policies[name] = explicit
            elif species.get('allow_negative') or (model == 'raise' and species.get('_signed_state')):
                policies[name] = 'allow'
            else:
                policies[name] = model
        return policies

    def _positivity_floor(self, initial, *, clip=True):
        """Per-species floor for batched ROS3 positivity rejection.

        Species with policy 'raise' and a positive reaction-stage tolerance
        get -tolerance, based on the initial profile. Clip species use their
        absolute solver tolerance with a round-off allowance, unless this is a
        second pass. Other rows are unguarded.
        """
        lower = np.full(len(initial), -np.inf, dtype=np.float64)
        if not rosenbrock._POSITIVITY_REJECTION:
            return lower
        for idx, (name, policy) in enumerate(self._negative_policies().items()):
            if policy == 'raise':
                tolerance = float(self._negative_tolerance(initial[idx], None, self._atol_of(name)))
                if tolerance > 0.0:
                    lower[idx] = -tolerance
            elif clip and policy == 'clip' and not (name == 'pH' and self.ph_coupling == 'implicit'):
                profile = initial[idx]
                peak = np.max(np.abs(profile), where=np.isfinite(profile), initial=0.0)
                round_off = 64 * np.finfo(np.float64).eps * peak
                lower[idx] = -max(self._atol_of(name), round_off)
        return lower

    def _reaction_marks(self, program):
        """What ROS3 must know about each species, see rosenbrock.reaction_marks."""
        kept = [policy != 'allow' for policy in self._negative_policies().values()]
        moved = [bool(species.get('int_transport')) for species in self.species.values()]
        return rosenbrock.reaction_marks(program, kept, moved)

    def _zero_floor_species(self, policies=None):
        """Species that reactions read at max(y, 0)."""
        if not _argument_floor._ZERO_FLOOR:
            return frozenset()
        if policies is None:
            policies = self._negative_policies()
        constants = self._reaction_constants()
        expressions = _argument_floor._expression_constants(constants)
        groups = self._rate_texts(self._reaction_dcdt())
        return _argument_floor.zero_floor_species(
            tuple(policies.items()), tuple((name, expressions.get(name)) for name in constants),
            *(tuple((name, str(expr)) for name, expr in group.items()) for group in groups))

    def _allow_negative_species(self):
        """Species exempt from the non-negative floor in generated RHS code."""
        return {name for name, policy in self._negative_policies().items() if policy == 'allow'}

    def _atol_of(self, name, species=None):
        """Absolute tolerance of one species: its own atol, else the model atol."""
        entry = (self.species if species is None else species).get(name)
        value = None if entry is None else entry.get('atol')
        if value is None:
            return self.atol
        return _positive_finite(value, f"atol of species {name!r}")

    def _reaction_atol(self):
        """Per-species absolute tolerance in registration order, validated.

        A species atol must not exceed negative_tol for a 'raise' species
        with negative_tol > 0: accepted steps would otherwise sit outside the
        negative tolerance that the positivity rejection and commit check use.
        """
        atol = np.empty(len(self.species), dtype=np.float64)
        policies = None
        limit = self._negative_tol
        check_limit = limit is not None and limit > 0
        for idx, (name, species) in enumerate(self.species.items()):
            atol[idx] = value = self._atol_of(name)
            if not check_limit or species.get('atol') is None:
                continue
            if policies is None:
                policies = self._negative_policies()
            if policies[name] == 'raise' and value > limit:
                raise ValueError(
                    f"atol={value:g} of species {name!r} exceeds negative_tol={limit:g}. "
                    "A species with negative_policy='raise' needs atol <= negative_tol; "
                    "lower its atol or raise negative_tol.")
        return atol

    def _species_atol_overrides(self):
        return tuple((name, species['atol']) for name, species in self.species.items()
                     if species.get('atol') is not None)

    def _scipy_atol(self, points):
        """SciPy atol: the model scalar, or the point-major per-species vector."""
        atol = self._reaction_atol()
        if not self._species_atol_overrides():
            return self.atol
        return np.tile(atol, points)

    def _negative_tolerance(self, rows, refs, atol, *, rtol=None):
        if self._negative_tol is not None:
            return self._negative_tol
        scale = np.max(np.abs(rows), axis=-1, where=np.isfinite(rows), initial=0)
        if refs is not None:
            ref_scale = np.max(np.abs(refs), axis=-1, where=np.isfinite(refs), initial=0)
            scale = np.maximum(scale, ref_scale)
        return atol + (self.rtol if rtol is None else rtol) * scale

    def _negative_error(self, stage, i, name, node, value, tolerance, entries):
        i, time = self._negative_cursor(i)
        x = self._negative_node_location(node)
        noun = 'entry' if entries == 1 else 'entries'
        message = (f"{name!r} = {value:.6g} at node {node}{x} in the {stage} stage of step {i} "
                   f"(t = {time:.6g}) is below -{tolerance:.3g} (negative_policy='raise'; "
                   f"{entries} {noun} below tolerance). Reduce dt or dx, check initial and boundary "
                   "values, or set negative_policy='allow' for a signed variable.")
        return NegativeConcentrationError(message, species=name, node=node, value=value,
                                          stage=stage, time_index=i, time=time,
                                          tolerance=tolerance, entries=entries)

    def _negative_cursor(self, i):
        if self._step_active:
            return self.step_index + 1, float(self.time[1])
        if self.streaming:
            return self.step_index, self.current_time
        return int(i), float(self.time[int(i)])

    def _negative_node_location(self, node):
        return ''

    def _check_negative(self, stage, i, rows, refs=None, species=None):
        """Check candidate profiles of 'raise' species before committing the stage."""
        worst = None
        entries = 0
        for name, values in rows.items():
            if not np.any(values < 0):
                continue
            tolerance = self._negative_tolerance(values, None if refs is None else refs[name],
                                                 self._atol_of(name, species))
            bad = (values < -tolerance) & np.isfinite(values)
            if stage != 'input' and self._negative_tol is None and bad.any():
                # The limit shrinks with the profile. A value that an earlier stage accepted stays accepted.
                held = np.where(np.isfinite(refs[name]), np.fmin(refs[name], 0.0), 0.0)
                floor = held * _HELD_ROUND_OFF
                if stage == 'transport':
                    # Transport spreads a deficit. The part that this does not explain must stay within the limit.
                    lowest, spread = self._spread_deficit(name, held, i)
                    floor = np.maximum(lowest * _HELD_ROUND_OFF, spread - tolerance)
                bad &= ~(values >= floor)
            count = int(np.count_nonzero(bad))
            if count:
                entries += count
                node = int(np.argmin(np.where(bad, values, np.inf)))
                value = float(values[node])
                if worst is None or value < worst[2]:
                    worst = name, node, value, float(tolerance)
        if worst is not None:
            raise self._negative_error(stage, i, *worst, entries)

    def _check_initial_negative(self):
        rows = {name: self.species[name]['concentration'][:, 0]
                for name, policy in self._negative_policies().items() if policy == 'raise'}
        self._check_negative('input', 0, rows)

    def create_dynamic_functions(self):
        """Refresh SciPy solvers and check the batched program structure.

        After a mid-run method switch, missing entries compile on demand.
        """
        self._drop_compiled(_LEGACY_ODE_FUNCTION_KEYS if self.ode_method == 'batched_stiff'
                            else _ODE_FUNCTION_KEYS)
        if self.ode_method == 'batched_stiff':
            self._batched_program()
        elif self.ode_method == 'scipy':
            self._legacy_reaction_function('dydt_vectorized', self._compile_vectorized_function)
        elif self.ode_method == 'scipy_sequential':
            self._legacy_reaction_function('solver', self._compile_sequential_functions)

    def _legacy_reaction_function(self, key, compile_function, texts=None):
        if texts is None:
            texts = self._rate_texts(self._reaction_dcdt())
        marker = (self._negative_policies(), self._species_atol_overrides(),
                  *(tuple(group.items()) for group in texts))
        if marker != self.__dict__.get('_legacy_function_key'):
            self._drop_compiled(_LEGACY_ODE_FUNCTION_KEYS)
            self._legacy_function_key = marker
        return self._compiled(key, compile_function)

    def _compile_sequential_functions(self):
        """Compile the single-point ODE function and its LSODA solver."""
        self._check_sequential_method()
        functions, rates, dcdt = self._rate_texts(self._reaction_dcdt())
        func_str = desolver.create_ode_function(
            self.species, functions, self._expression_constants(), rates, dcdt,
            non_negative_rates=self.non_negative_rates,
            allow_negative=self._allow_negative_species(), _runtime_scalars=True,
            _zero_floor=self._zero_floor_species())
        self.dynamic_functions['dydt_str'] = func_str
        self.dynamic_functions['dydt'] = self._exec_ode_function(func_str, 'f')
        self.dynamic_functions['solver'] = desolver.create_solver(
            selected(self.dynamic_functions['dydt'], func_str), rtol=self.rtol, atol=self._scipy_atol(1))
        self.dynamic_functions['depth_constants'] = desolver._depth_constants(
            self._expression_constants(), self.N)

    def _compile_vectorized_function(self):
        """Compile the point-major ODE function for all N points."""
        functions, rates, dcdt = self._rate_texts(self._reaction_dcdt())
        vec_func_str = desolver.create_vectorized_ode_function(
            self.species, functions, self._expression_constants(), rates, dcdt,
            self.N, non_negative_rates=self.non_negative_rates,
            allow_negative=self._allow_negative_species(), layout='point', _runtime_scalars=True,
            _zero_floor=self._zero_floor_species())
        self.dynamic_functions['dydt_vectorized_str'] = vec_func_str
        self.dynamic_functions['dydt_vectorized'] = self._exec_ode_function(
            vec_func_str, 'f_vectorized')

    def _batched_program_key(self, policies=None, texts=None):
        functions, rates, dcdt = self._rate_texts(self._reaction_dcdt()) if texts is None else texts
        if policies is None:
            policies = self._negative_policies()
        key = (
            tuple(policies.items()),
            tuple((name, str(expr)) for name, expr in functions.items()),
            tuple((name, str(expr)) for name, expr in rates.items()),
            tuple(sorted((name, str(expr)) for name, expr in dcdt.items())),
            frozenset(self._expression_constants()), self.non_negative_rates, self.N,
            self._zero_floor_species(policies),  # a constant with a new text can change it
        )
        if self.ph_coupling == 'implicit':
            return (*key, ('implicit', self._implicit_ph_structure()))
        return key

    def _compile_reaction_program(self, dcdt):
        implicit = None
        if self.ph_coupling == 'implicit':
            self._validate_acid_base_names()
            self._refresh_implicit_ph_bindings()
            implicit = self._implicit_ph_structure()
        monolithic = getattr(self, 'coupling', 'operator_split') == 'monolithic'
        # The monolithic solver holds a used-up 'clip' species in place itself. It needs the slope of its rates at zero for that.
        closed = [] if monolithic else [name for name, policy in self._negative_policies().items() if policy == 'clip']
        functions, rates, dcdt = self._rate_texts(dcdt)
        try:
            return reaction_ir.compile_reactions(
                self.species, functions, self._reaction_constants(), rates, dcdt,
                N=self.N, non_negative_rates=self.non_negative_rates,
                allow_negative=self._allow_negative_species(), implicit_ph=implicit,
                zero_floor=self._zero_floor_species(),
                two_lists=monolithic, closed=closed)
        except reaction_ir.UnsupportedReaction as error:
            raw = self._expression_functions(), self.rates, self._reaction_dcdt()
            for section, old, new in zip(('functions', 'rates', 'dcdt'), raw, (functions, rates, dcdt)):
                for name, text in new.items():
                    prefix = f'{str(text).strip()!r}: '
                    if error.location == f'{section}[{name!r}]' and error.detail.startswith(prefix):
                        detail = f'{str(old[name]).strip()!r}: {error.detail[len(prefix):]}'
                        raise reaction_ir.UnsupportedReaction(error.reason, error.location, detail) from None
            raise

    def _compile_batched(self):
        dcdt = self._reaction_dcdt()
        try:
            program = self._compile_reaction_program(dcdt)
            classification = None
        except reaction_ir.UnsupportedReaction as exc:
            if self.ph_coupling == 'implicit' or getattr(self, 'coupling', 'operator_split') == 'monolithic':
                raise
            program, classification = None, (exc.reason, exc.location, str(exc))
        self.dynamic_functions['batched_stiff'] = self._batched_program_key(), program, classification

    def _batched_program(self, policies=None, texts=None):
        entry = self._compiled('batched_stiff', self._compile_batched)
        if entry[0] != self._batched_program_key(policies, texts):
            self._drop_compiled(_BATCHED_FUNCTION_KEYS)
            entry = self._compiled('batched_stiff', self._compile_batched)
        return entry

    def _batched_fallback_code(self):
        functions, rates, dcdt = self._rate_texts(self._reaction_dcdt())
        # Numeric bindings remain live. Other values use the same expression
        # source as SciPy and invalidate only the fallback when that source changes.
        sources = {
            name: None if isinstance(value, (int, float, complex, np.number, np.bool_, np.ndarray))
            else str(value)
            for name, value in self._expression_constants().items()
        }
        source_key = (tuple(sources.items()), *(tuple(group.items()) for group in (functions, rates, dcdt)))
        cached = self.dynamic_functions.get('batched_stiff_fallback')
        if cached is not None and cached[0] == source_key:
            return cached[1]
        source = desolver._create_vectorized_ode_function(
            self.species, functions, sources, rates, dcdt,
            self.N, non_negative_rates=self.non_negative_rates,
            allow_negative=self._allow_negative_species(), layout='point',
            _live_constants=True, _zero_floor=self._zero_floor_species())
        code = compile(source, '<pml-reaction-fallback>', 'exec')
        self.dynamic_functions['batched_stiff_fallback'] = source_key, code, source
        return code

    def _compiled(self, key, compile_function):
        """Reuse a cached entry or compile it from the current model state.

        A mid-run method switch compiles only the entries missing from the cache.
        """
        ids = tuple(id(value) for name in ('_acid_base_bindings', '_phase_bindings',
                                           '_implicit_ph_bindings')
                    for value in (self.__dict__.get(name) or {}).values())
        if ids or self._expression_binding_ids:
            if ids != self._expression_binding_ids:
                self._drop_compiled()
                self._expression_binding_ids = ids
        if key not in self.dynamic_functions:
            compile_function()
        return self.dynamic_functions[key]

    def reset(self):
        """Restore the initial profiles and per-step rate arrays."""
        self._run_ledger = None
        self._reaction_solver_stats = None
        self._monolithic_solver_stats = None
        self._clamp_tally = None
        self._acid_base_ready = False
        if self.streaming:
            self._reset_streaming()
        shape = (self.N, self.time.size)
        for element, species in self.species.items():
            self.profiles[element] = species['concentration'][:, 0]
            # Reconstruction stores (N, T - 1) finite differences. The
            # explicit solvers write one column per time step.
            if 'rates' in species and species['rates'].shape != shape:
                species['rates'] = np.zeros(shape)

    def pre_run_methods(self):
        """pre-run before solve
        initiates acid-base system and creates dynamic functions (strings of ODE)
        for reaction solver
        """
        self._assert_setup()
        self._require_step_stage('pre_run_methods')
        self._validate_ph_coupling()
        self._validate_coupling()
        self._refresh_implicit_ph_bindings()
        self._reaction_atol()
        if getattr(self, 'coupling', 'operator_split') != 'monolithic':
            self._check_initial_negative()
        self._constants_changed_in_run = False
        self._validate_acid_base_names()
        with self._stream_initialization():
            self._initialize_reaction_species()
            self._check_expressions()
            if self._has_acid_base():
                self.acid_base_equilibrium_solve(0)
            self._reaction_dcdt()
            self._validate_phase_factor_names(self.__dict__.get('_phase_factors', ()))
            self._refresh_phase_factors()
            self.create_dynamic_functions()
            self.init_rates_arrays()
        self._acid_base_ready = self._has_acid_base()

    def change_concentration_profile(self, element, i, new_profile):
        """Replace a species concentration profile at time step ``i``.

        A replacement at index 0 sets the initial inventory. A later replacement that changes
        the inventory leaves a residual in ``mass_balance()``.

        Args:
            element (str): Name of the species.
            i (int): Time-step index.
            new_profile (float or array-like): A scalar, a vector with one value per node or
                batch cell, or a single row of those values. Stored as ``float64``.
        """

        if isinstance(i, (bool, np.bool_)):
            raise TypeError("i must be an integer time-step index")
        i = operator.index(i)
        self._require_history("change_concentration_profile")
        species = self.species[element]
        concentration = species['concentration']
        history = concentration[:, i]
        i %= concentration.shape[1]
        candidate = _profile_replacement(new_profile, history.shape)
        if self._negative_policies()[element] == 'raise':
            self._check_negative('input', i, {element: candidate}, self.profiles)

        if species.get('bc_top_type') is None or (
                species['int_transport'] and self._is_equilibrium_species(element)):
            history[:] = candidate
            self.profiles[element] = history
            if species['int_transport']:
                self._update_transport_rhs(element)
        else:
            self.profiles[element] = candidate
            self.update_matrices_due_to_bc(element, i)

    def _is_equilibrium_species(self, element):
        return (any(element in (eq['aq'], eq['gas']) for eq in self.henry_law_equations)
                or any(element in component['species']
                       for component in self.acid_base_components))

    def _refresh_transport_after_reaction(self, element, i):
        if not self.species[element]['int_transport']:
            return
        if self._is_equilibrium_species(element):
            # Preserve the reacted boundary concentration for the next projection.
            self._update_transport_rhs(element)
        else:
            self.update_matrices_due_to_bc(element, i)

    def reactions_integrate(self, i):
        self._require_step_stage('reactions_integrate')
        functions, rates, dcdt = self._rate_texts(self._reaction_dcdt())
        C_new, rates_per_elem, rates_per_rate = desolver.ode_integrate(
            self.profiles,
            dcdt,
            rates,
            self._expression_constants(),
            self.dt,
            solver=self.ode_method,
            functions=functions,
            non_negative_rates=self.non_negative_rates)
        policies = self._negative_policies()
        names = tuple(policies)
        raw = np.asarray([C_new[name] for name in names])
        worst = self._commit_negative_policy(
            i, names, raw, floor=0.0, policies=policies,
            find_worst=not self._clip_run_out_warned)
        if self._step_ledger is not None:
            lower = np.array([0.0 if policies[name] == 'clip' else -np.inf for name in names])
            self._record_stream_reaction(names, raw, np.maximum(raw, lower[:, None]))

        # init_rates_arrays() (run in pre_run_methods before the first
        # integration) pre-allocates estimated_rates for every rate, so these
        # keys are guaranteed to exist; a missing key now surfaces as a real
        # error instead of being silently swallowed.
        for rate_name in rates_per_rate:
            self.estimated_rates[rate_name][:, i - 1] = rates_per_rate[rate_name]

        for element in C_new:
            if policies[element] == 'clip':
                C_new[element][C_new[element] < 0] = 0
            self.profiles[element] = C_new[element]
            self.species[element]['concentration'][:, i] = self.profiles[
                element]
            self.species[element]['rates'][:, i] = rates_per_elem[
                element] / self.dt
            self._refresh_transport_after_reaction(element, i)
        self._warn_clip_run_out_if_needed(i, worst)

    def _start_reaction_clock(self, i):
        """Start step i at the time of the model: the rounding of earlier steps must not move a switch.

        A caller of integrate_one_timestep who uses a width off the grid keeps the clock.
        """
        if 'TIME' not in self.profiles or not _time_events.plan(self, self._rate_texts(self._reaction_dcdt())):
            return
        clock = self.profiles['TIME']
        start, end = self.time[int(i) - 1], self.time[i]
        rounding = 4 * np.spacing(max(abs(self.time[0]), abs(end)))
        if self.streaming or abs(end - start - self.dt) <= rounding and np.abs(clock - start).max() <= i * rounding:
            self.profiles['TIME'] = np.full_like(clock, start)

    def _reaction_pieces(self, texts):
        comparisons = _time_events.plan(self, texts)
        return _time_events.prepare(self, comparisons) if comparisons else ()

    def _set_reaction_clock(self, texts, initial, result):
        """Set TIME exactly, because solver steps add it with rounding and the next call must not start early or late."""
        if _time_events.plan(self, texts):
            row = tuple(self.species).index('TIME')
            clock = slice(row, None, len(self.species)) if np.ndim(result) == 1 else row
            result[clock] = initial[clock] + self.dt

    def _run_reaction_pieces(self, pieces, initial, solve):
        width = self.dt
        initial_notices = self.__dict__.get('_reaction_fallback_warnings', set()).copy()
        self._time_event_entry = initial
        self._time_event_step = width / 16
        state = initial
        try:
            with warnings.catch_warnings(record=True) as caught:
                for self.dt, self._time_event_limits in pieces:
                    state = solve(state)
        except BaseException as error:
            # Discard warnings and fallback bookkeeping from the abandoned solve.
            self._reaction_fallback_warnings = initial_notices
            if not isinstance(error, Exception):
                raise
            return None
        finally:
            self.dt = width
            del self._time_event_limits, self._time_event_entry, self._time_event_step
        for warning in caught:
            warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno,
                                   source=warning.source)
        return state

    def _reaction_time_rhs(self, rhs, stride):
        limits = self.__dict__.get('_time_event_limits')
        if limits is None:
            return rhs
        row = tuple(self.species).index('TIME')

        def bounded(t, state):
            effective = state.copy()
            time = effective[row::stride]
            np.clip(time, *limits, out=time)
            return rhs(t, effective)

        return bounded

    def _scipy_accuracy(self, points):
        """Return SciPy tolerances and the step limit for the current reaction call.

        Smaller steps help find narrow peaks after a cut. Tighter tolerances
        compensate for underestimated errors when a species crosses a threshold.
        """
        atol, step = self._scipy_atol(points), self.__dict__.get('_time_event_step')
        if step is None:
            return dict(rtol=self.rtol, atol=atol, max_step=np.inf)
        share = .03 if self.scipy_method == 'BDF' else .3
        return dict(rtol=max(share * self.rtol, min(self.rtol, 1e-12)), atol=share * atol, max_step=step)

    def _integrate_cells(self, dydt, initial):
        """Solve a reaction step of all cells, once more with BDF if LSODA fails or stalls."""
        def solve(rhs):
            return desolver.ode_integrate_vectorized(
                rhs, initial, self.dt, method=self.scipy_method, **self._scipy_accuracy(self.N),
                **self._reaction_jacobian_options())

        if self.scipy_method in ('BDF', 'Radau'):
            kinked = [policy != 'allow' for policy in self._negative_policies().values()]
            return solve(desolver._downhill(dydt, np.tile(kinked, initial.size // len(kinked))))
        if self.scipy_method != 'LSODA':
            return solve(dydt)
        try:
            return solve(desolver._limited(dydt, self.dt))
        except desolver.ODESolverError as error:
            try:
                return self._repeat_with_bdf(dydt, initial, error)
            except desolver.ODESolverError:  # a stall that BDF cannot solve may still end
                return solve(desolver._limited(dydt, self.dt, parts=100))

    def _repeat_with_bdf(self, dydt, initial, error):
        """Solve a step that LSODA could not finish, as next to a used-up species. This needs a small atol.

        Raise the error of LSODA if BDF fails too, for any numerical reason, or if the rate drives a 'clip' species below 0.
        """
        cells, atol = initial.size // len(self.species), self._scipy_atol(1)
        floors = self._stored_floors(self.species, self._negative_policies())[:, 0]
        small = np.where(floors == desolver.CONCENTRATION_CLIP_MIN, floors, 1e-13)
        try:
            result = desolver.ode_integrate_vectorized(
                desolver._limited(dydt, self.dt), initial, self.dt, method='BDF', rtol=min(self.rtol, 1e-6),
                atol=np.tile(np.minimum(atol, small), cells), max_step=self.__dict__.get('_time_event_step', np.inf),
                jac_sparsity=desolver._pointwise_jac_sparsity(cells, len(self.species)) if cells > 1 else None)
        except (ArithmeticError, RuntimeError, ValueError):  # also an invalid operation or a singular matrix
            raise error
        lowest = np.minimum(initial, 0).reshape(cells, -1) - atol  # a pH can start below 0
        if np.any((result.reshape(cells, -1) < lowest) & (floors >= 0)):
            raise error
        return result

    def reactions_integrate_scipy(self, i):
        """Integrate reaction ODEs sequentially across nodes with SciPy.

        Args:
            i (int): Time-step index.
        """

        self._require_step_stage('reactions_integrate_scipy')
        self._reaction_atol()
        species_names = list(self.species)
        initial = [self.profiles[name] for name in species_names]
        texts = self._rate_texts(self._reaction_dcdt())
        pieces = self._reaction_pieces(texts)
        solver = self._legacy_reaction_function('solver', self._compile_sequential_functions, texts)
        result = None
        if pieces:
            result = self._run_reaction_pieces(pieces, np.asarray(initial),
                                               lambda state: self._solve_sequential(state, solver))
        if result is None:
            result = self._solve_sequential(initial, solver)
        self._set_reaction_clock(texts, initial, result)

        raw = result
        result = self._clip_reaction_concentrations(species_names, raw)
        worst = self._commit_negative_policy(
            i, species_names, raw, find_worst=not self._clip_run_out_warned)
        if self._step_ledger is not None:
            self._record_stream_reaction(species_names, raw, result)
        for idx, element in enumerate(species_names):
            self.species[element]['concentration'][:, i] = result[idx]
            self.profiles[element] = self.species[element]['concentration'][:, i]
            self._refresh_transport_after_reaction(element, i)

        self._warn_clip_run_out_if_needed(i, worst)

    def _solve_sequential(self, initial, solver):
        species_names = list(self.species)
        yinit = np.empty(len(species_names))
        result = np.empty((len(species_names), self.N))
        dydt = self.dynamic_functions['dydt']
        rhs = None
        if '_time_event_limits' in self.__dict__:
            rhs = self._sequential_time_rhs(dydt, species_names)
            solver = desolver.create_solver(rhs, **self._scipy_accuracy(1))
        constants = dydt.__globals__['_pml_constants']
        expression_constants = self._expression_constants()
        constants.update(desolver._runtime_constant_values(expression_constants))
        depth_constants = self.dynamic_functions['depth_constants']
        depth_constants.clear()
        depth_constants.update(desolver._depth_constants(expression_constants, self.N))

        # Keep the history column untouched until every depth has succeeded.
        try:
            for point in range(self.N):
                for name, values in depth_constants.items():
                    constants[name] = values[0 if values.size == 1 else point]
                for idx, name in enumerate(species_names):
                    yinit[idx] = initial[idx][point]
                result[:, point] = self._solve_sequential_point(solver, rhs, yinit, point)
        finally:
            constants.update(depth_constants)

        return result

    def _solve_sequential_point(self, solver, rhs, initial, point):
        try:
            return desolver.ode_integrate_scipy(solver, initial, self.dt)
        except desolver.ODESolverError as error:
            fallback = rhs or selected(self.dynamic_functions['dydt'], self.dynamic_functions['dydt_str'])
            return self._repeat_with_bdf(fallback, initial, error)
        except InvalidRate as error:
            raise InvalidRate(*(entry + point * len(self.species) for entry in error.args)) from None

    def _sequential_time_rhs(self, dydt, names):
        return self._reaction_time_rhs(selected(dydt, self.dynamic_functions['dydt_str']), len(names))

    def reactions_integrate_vectorized(self, i):
        """Integrates ODE of reactions using vectorized solver.

        Solves all N spatial points in one solve_ivp call from 0 to the
        current ``self.dt``. The state is point-major: entry ``p * S + s``
        holds species ``s`` at point ``p``. Expressions in rates, dcdt and
        functions must be pointwise, so the Jacobian is block diagonal. For
        multi-point columns LSODA uses the bandwidth ``S - 1``, and BDF and
        Radau use the block sparsity pattern.

        Args:
            i (int): Time-step index.
        """
        self._require_step_stage('reactions_integrate_vectorized')
        texts = self._rate_texts(self._reaction_dcdt())
        dydt = self._legacy_reaction_function('dydt_vectorized', self._compile_vectorized_function, texts)
        dydt.__globals__['_pml_constants'].update(
            desolver._runtime_constant_values(self._expression_constants()))
        species_names = list(self.species)
        initial_conc = np.empty((self.N, len(species_names)))
        for idx, name in enumerate(species_names):
            initial_conc[:, idx] = self.profiles[name]
        rhs = selected(dydt, self.dynamic_functions['dydt_vectorized_str'])
        pieces = self._reaction_pieces(texts)
        initial = initial_conc.ravel()
        result_flat = None
        if pieces:
            result_flat = self._run_reaction_pieces(pieces, initial, lambda state: self._integrate_cells(
                self._reaction_time_rhs(rhs, len(species_names)), state))
        if result_flat is None:
            result_flat = self._integrate_cells(rhs, initial)
        self._set_reaction_clock(texts, initial, result_flat)

        # (N, S) result viewed as (S, N) for the per-species clip and storage.
        raw = result_flat.reshape(self.N, -1).T
        result = self._clip_reaction_concentrations(species_names, raw)
        worst = self._commit_negative_policy(
            i, species_names, raw, find_worst=not self._clip_run_out_warned)
        if self._step_ledger is not None:
            self._record_stream_reaction(species_names, raw, result)

        # Update species dictionaries with new concentrations
        for idx, name in enumerate(species_names):
            self.species[name]['concentration'][:, i] = result[idx, :]
            self.profiles[name] = result[idx, :]
            self._refresh_transport_after_reaction(name, i)

        self._warn_clip_run_out_if_needed(i, worst)

    def _batched_fallback(self, initial, key, classification, work, program=None):
        reason, location, message = classification
        classifications = self.__dict__.setdefault('_reaction_fallback_warnings', set())
        notice = (key, reason, location)
        if notice not in classifications:
            warnings.warn(
                f"batched_stiff: {message}. Using scipy/{self.scipy_method}.",
                desolver.ReactionFallbackWarning, stacklevel=_reaction_warning_stacklevel())
            classifications.add(notice)
        dydt = self._reaction_time_rhs(self._batched_fallback_rhs(program), len(self.species))

        def counted_rhs(t, y):
            work.rhs_calls += 1
            work.rhs_node_evals += self.N
            return dydt(t, y)

        result = self._integrate_cells(counted_rhs, np.ascontiguousarray(initial.T).ravel())
        return result.reshape(self.N, -1).T

    def _batched_fallback_rhs(self, program):
        if self.ph_coupling != 'implicit':
            code = self._batched_fallback_code()
            return selected(self._exec_ode_function(code, 'f_vectorized', live_constants=True),
                            self.dynamic_functions['batched_stiff_fallback'][2])
        constants = self._reaction_constants()
        nodes = np.arange(self.N)

        def dydt(t, y):
            rhs = program.rhs(y.reshape(self.N, -1).T, constants, nodes)
            if not np.isfinite(rhs).all():
                node = int(np.flatnonzero(~np.isfinite(rhs).all(axis=0))[0])
                raise desolver.ODESolverError(
                    f'batched_stiff: nonfinite implicit SciPy RHS at node {node}, t={t:.17g}')
            return rhs.T.ravel()

        return dydt

    def _record_reaction_stats(self, work, route, reason, raw, clipped):
        previous = self._reaction_solver_stats or rosenbrock.ReactionSolverStats()
        counters = {
            name: value + getattr(previous, name)
            for name, value in vars(work).items()
            if name not in ('last_backend', 'last_backend_fallback', 'repeated', 'clip_pass_rejected')
        }
        counters['max_node_attempts'] = max(previous.max_node_attempts, work.max_node_attempts)
        correction = np.abs(clipped - raw)
        self._reaction_solver_stats = replace(
            previous, calls=previous.calls + 1,
            fallback_calls=previous.fallback_calls + int(reason is not None),
            last_route=route, last_fallback_reason=reason,
            backend_calls=previous.backend_calls + int(work.last_backend == 'compiled'),
            last_backend=work.last_backend, last_backend_fallback=work.last_backend_fallback,
            clipped_entries=previous.clipped_entries + int(np.count_nonzero(correction)),
            max_clip_correction=max(previous.max_clip_correction, float(correction.max(initial=0))),
            **counters)

    def _warn_clip_repeat(self, cause, count):
        if self.__dict__.get('_clip_repeat_warned', False):
            return
        warnings.warn(
            f'batched_stiff: {cause}. '
            f"{count} node(s) solved again without the 'clip' depletion check. "
            'Clipping can create mass there. Set atol at or below the smallest '
            'half-saturation constant, or use a smaller dt.',
            RuntimeWarning, stacklevel=_reaction_warning_stacklevel())
        self._clip_repeat_warned = True

    def _warn_clip_run_out_if_needed(self, i, worst):
        if worst is not None:
            self._warn_clip_run_out(i, *worst)

    def _warn_clip_run_out(self, i, name, node, fall):
        if self._clip_run_out_warned:
            return
        _, time = self._negative_cursor(i)
        grid = getattr(self, 'x', None)
        where = (f'node {node} (x = {grid[node]:.6g}, t = {time:.6g})'
                 if grid is not None else f'cell {node} (t = {time:.6g})')
        method = 'monolithic' if getattr(self, 'coupling', None) == 'monolithic' else self.ode_method
        if method in ('rk4', 'butcher5'):
            details = (
                f"The reactions took {fall:.6g} too much, and clipping to zero added this amount, "
                "so the products can be too large. A smaller dt may not help. "
                f"Use ode_method='batched_stiff'. mass_balance()[{name!r}].clamp gives the "
                "amount added during the run.")
        else:
            details = (
                f"The reactions took about {fall:.6g} too much, "
                "and the clip added at least this amount, "
                f"so the products can be too large. Check that every rate that consumes {name!r} "
                f"falls smoothly to zero with {name!r}, for example k*{name}/(K + {name}). "
                "If they all do, use a smaller rtol and atol.")
            if not self.streaming or self._step_ledger is not None:
                details += f" mass_balance()[{name!r}].clamp gives the clipping correction of the run."
        warnings.warn(
            f"{name!r} ran out in a reaction step of {method!r} at {where}. "
            f"{details} This warning appears once per model.",
            desolver.ReactionStepWarning, stacklevel=_reaction_warning_stacklevel())
        self._clip_run_out_warned = True

    def _warn_reaction_backend(self, key, reason, location, message):
        notices = self.__dict__.setdefault('_reaction_fallback_warnings', set())
        notice = (key, reason, location)
        if notice not in notices:
            warnings.warn(f'batched_stiff: compiled reaction backend {message}. Using NumPy ROS3.',
                          desolver.ReactionBackendWarning, stacklevel=_reaction_warning_stacklevel())
            notices.add(notice)
        return f'{reason} at {location}' if location else reason

    def _try_compiled_reactions(self, initial, key, program, constants, work, clip, max_step):
        try:
            return reaction_backend.integrate(self, program, initial, constants, work, clip, max_step), None
        except reaction_backend._Unavailable as exc:
            detail = '' if exc.reason == 'backend_not_installed' else f': {exc.detail}'
            reason = self._warn_reaction_backend(key, exc.reason, None,
                                                 f'unavailable ({exc.reason}{detail})')
        except reaction_ir.UnsupportedReaction as exc:
            action = 'lower' if exc.reason == 'unsupported_compiled_expression' else 'use'
            reason = self._warn_reaction_backend(key, exc.reason, exc.location,
                                                 f'cannot {action} {exc.location} ({exc.detail})')
        except rosenbrock.SingularTangent as exc:
            if work.clip_pass_rejected:
                raise
            location = f'dcdt[{tuple(self.species)[exc.row]!r}]'
            reason = self._warn_reaction_backend(
                key, 'compiled_singular_analytical_jacobian', location,
                f'found a nonfinite analytical Jacobian at {location} ({exc})')
        return None, reason

    def _solve_batched_reactions(self, initial, key, program, classification, *, max_step=np.inf):
        work = rosenbrock._Work()
        try:
            result, work, route, reason = self._solve_reaction_call(
                initial, key, program, classification, work, clip=True, max_step=max_step)
            repeat = None
            if route == 'ros3' and work.repeated:
                node = min(work.repeated)
                repeat = f'{work.repeated[node]} at node {node}', len(work.repeated)
            return result, work, route, reason, repeat
        except (desolver.ODESolverError, rosenbrock.SingularTangent) as exc:
            if not work.clip_pass_rejected:
                raise
            cause = str(exc).removeprefix('batched_stiff: ').partition(', ')[0]
            if isinstance(exc, rosenbrock.SingularTangent):
                cause = f'singular_analytical_jacobian at {cause}'

        # Carry forward the failed call's restarts and count the restart of every cell.
        replacement = rosenbrock._Work(node_repeated=work.node_repeated + self.N)
        done = self._solve_reaction_call(
            initial, key, program, classification, replacement, clip=False, max_step=max_step)
        return (*done, (cause, self.N))

    def _solve_reaction_call(self, initial, key, program, classification, work, *, clip, max_step):
        if classification is None:
            try:
                constants = self._reaction_constants()
                reaction_ir.validate_constants(constants, self.N)
                if self.reaction_backend == 'compiled':
                    done, work.last_backend_fallback = self._try_compiled_reactions(
                        initial, key, program, constants, work, clip, max_step)
                    if done is not None:
                        work.last_backend = 'compiled'
                        return (*done, 'ros3', None)
                result, work = self._solve_numpy_reactions(program, initial, constants, work, clip, max_step)
                return result, work, 'ros3', None
            except reaction_ir.UnsupportedReaction as exc:
                if self.ph_coupling == 'implicit':
                    raise
                classification = exc.reason, exc.location, str(exc)
            except rosenbrock.SingularTangent as exc:
                if work.clip_pass_rejected:
                    raise
                work.last_backend = None
                name = tuple(self.species)[exc.row]
                location = f'dcdt[{name!r}]'
                reason = 'singular_analytical_jacobian'
                classification = reason, location, f'{reason} at {location} ({exc})'
        result = self._batched_fallback(initial, key, classification, work, program)
        reason, location, _ = classification
        return result, work, f'scipy/{self.scipy_method}', f'{reason} at {location}'

    def _solve_numpy_reactions(self, program, initial, constants, work, clip, max_step):
        work.last_backend = 'numpy'
        floor_state = self.__dict__.get('_time_event_entry', initial)
        legacy_floor = self._positivity_floor(floor_state, clip=False)
        if '_time_event_limits' in self.__dict__:
            program = program._limit_time(tuple(self.species).index('TIME'), self._time_event_limits)
        result, work = rosenbrock.integrate(
            program, initial, self.dt, constants, rtol=self.rtol,
            atol=self._reaction_atol(), max_attempts=self.ode_max_substeps, counts=work,
            lower=self._positivity_floor(floor_state) if clip else legacy_floor,
            repeat_lower=legacy_floor if clip else None, marks=self._reaction_marks(program), max_step=max_step)
        return result, work

    def _solve_batched_time_events(self, initial, events, options):
        works = []
        repeats = []
        fallback = None

        def solve(state):
            nonlocal route, fallback
            # Keep a symmetric pulse from hiding its error in one large step.
            max_step = min(self._time_event_step, 0.3 * self.dt)
            result, work, route, reason, repeat = self._solve_batched_reactions(state, *options, max_step=max_step)
            works.append(work)
            if reason is not None:
                fallback = route, reason
            if repeat is not None:
                repeats.append(repeat)
            return result

        route = None
        raw = self._run_reaction_pieces(events, initial, solve)
        if raw is None:
            return self._solve_batched_reactions(initial, *options)
        work = works[-1]
        for prior in works[:-1]:
            for key, value in vars(prior).items():
                if key == 'max_node_attempts':
                    work.max_node_attempts = max(work.max_node_attempts, value)
                elif type(value) is int:
                    setattr(work, key, getattr(work, key) + value)
        if fallback:
            route, reason = fallback
        else:
            reason = None
        return raw, work, route, reason, repeats[-1] if repeats else None

    def reactions_integrate_batched(self, i):
        """Advance all reaction nodes, then clip and commit the complete result."""
        self._require_step_stage('reactions_integrate_batched')
        names = tuple(self.species)
        initial = np.asarray([self.profiles[name] for name in names], dtype=float)
        initial = initial.reshape(len(names), self.N)
        policies = self._negative_policies()
        texts = self._rate_texts(self._reaction_dcdt())
        options = self._batched_program(policies, texts)
        events = self._reaction_pieces(texts)
        if not events:
            raw, work, route, reason, repeat = self._solve_batched_reactions(initial, *options)
        else:
            raw, work, route, reason, repeat = self._solve_batched_time_events(initial, events, options)
        self._set_reaction_clock(texts, initial, raw)
        result = self._clip_reaction_concentrations(names, raw)
        if self.ph_coupling == 'implicit':
            ph_row = names.index('pH')
            result[ph_row] = raw[ph_row]
            physical = np.arange(len(names)) != ph_row
            worst = self._commit_negative_policy(
                i, names[:ph_row] + names[ph_row + 1:], raw[physical],
                policies=policies, find_worst=not self._clip_run_out_warned)
        else:
            worst = self._commit_negative_policy(
                i, names, raw, policies=policies, find_worst=not self._clip_run_out_warned)
        self._record_reaction_stats(work, route, reason, raw, result)
        if self._step_ledger is not None:
            self._step_ledger.reaction(names, initial, raw, result)
        for idx, name in enumerate(names):
            self.species[name]['concentration'][:, i] = result[idx]
            self.profiles[name] = result[idx]
            self._refresh_transport_after_reaction(name, i)
        if repeat is not None:
            self._warn_clip_repeat(*repeat)
        self._warn_clip_run_out_if_needed(i, worst)

    def _record_stream_reaction(self, names, raw, result):
        initial = np.asarray([self.profiles[name] for name in names])
        self._step_ledger.reaction(tuple(names), initial, raw, result)

    def _reaction_bandwidth(self):
        """Half-bandwidth of the point-major reaction Jacobian.

        A single point (Batch) keeps the dense Jacobian: the band would span
        the whole matrix and save no work.
        """
        if self.N > 1 and self.species:
            return len(self.species) - 1
        return None

    def _reaction_jacobian_options(self):
        """Jacobian structure of the point-major reaction system.

        LSODA takes the band. BDF and Radau take the block sparsity pattern.
        Explicit methods use no Jacobian.
        """
        bandwidth = self._reaction_bandwidth()
        if self.scipy_method == 'LSODA':
            return {'lband': bandwidth, 'uband': bandwidth}
        if bandwidth is not None and self.scipy_method in ('BDF', 'Radau'):
            return {'jac_sparsity': desolver._pointwise_jac_sparsity(
                self.N, bandwidth + 1)}
        return {}

    def _clip_reaction_concentrations(self, species_names, concentrations):
        """Apply the endpoint bounds of the SciPy and batched solvers. A species that was never there stays at 0."""
        lower_bounds = self._stored_floors(species_names, self._negative_policies())
        absent = (concentrations == 0) & (lower_bounds == desolver._TRACE)
        return np.where(absent, 0.0, np.clip(concentrations, lower_bounds, desolver.CONCENTRATION_CLIP_MAX))

    def _stored_floors(self, names, policies):
        """Lowest stored value of each species, found once for each compiled program."""
        cached = self.dynamic_functions.get('stored_floors')
        if cached is None or cached[0] != policies:
            zero = self._zero_floor_species(policies)
            cached = self.dynamic_functions['stored_floors'] = policies, {
                name: -desolver.CONCENTRATION_CLIP_MAX if policy != 'clip' else
                desolver._TRACE if name in zero else desolver.CONCENTRATION_CLIP_MIN
                for name, policy in policies.items()}
        return np.array([[cached[1][name]] for name in names])

    def _commit_negative_policy(self, i, names, raw, *,
                                floor=None, policies=None, find_worst=False):
        if policies is None:
            policies = self._negative_policies()
        rows = {name: row for name, row in zip(names, raw) if policies[name] == 'raise'}
        self._check_negative('reaction', i, rows, self.profiles)
        clip = np.array([policies[name] == 'clip' for name in names], dtype=bool)
        if floor is None:
            floor = self._stored_floors(names, policies)
        return self._tally_clamps(names, raw, floor, clip, find_worst=find_worst)

    def _tally_clamps(self, names, raw, floor, clip, *, find_worst=False, filter_run_out=None):
        if raw.size == 0:
            return None
        negative = (raw < 0) & clip[:, None]
        counts = np.count_nonzero(negative, axis=1)
        if self._clamp_tally is None:
            self._clamp_tally = _ClampTally()
        tally = self._clamp_tally
        worst = None
        if counts.any():
            worst = self._tally_negative_clamps(
                names, raw, floor, negative, counts, tally, find_worst=find_worst,
                filter_run_out=filter_run_out)
        if np.ndim(floor):
            limit = desolver.CONCENTRATION_CLIP_MAX
            lifts = (raw >= 0) & (raw < floor) & (floor == desolver.CONCENTRATION_CLIP_MIN)
            limits = (raw > limit) | ((raw < -limit) & ~clip[:, None])
            tally.floor_lifts += int(np.count_nonzero(lifts, axis=1).sum())
            tally.ceiling_clips += int(np.count_nonzero(limits, axis=1).sum())
        return worst

    def _tally_negative_clamps(self, names, raw, floor, negative, counts, tally, *,
                               find_worst=False, filter_run_out=None):
        active = np.flatnonzero(counts)
        refs = []
        for idx in active:
            name = names[idx]
            tally.by_species[name] = tally.by_species.get(name, 0) + int(counts[idx])
            refs.append(self.profiles[name])
        values = raw[active]
        atol = np.array([self._atol_of(names[idx]) for idx in active])
        refs = np.asarray(refs)
        tolerance = self._negative_tolerance(values, refs, atol)
        beyond = values < -np.asarray(tolerance)[..., None]
        added = int(np.count_nonzero(beyond, axis=1).sum())
        tally.beyond_tolerance += added
        tally.max_correction = max(tally.max_correction,
                                   float(np.max(floor - raw, where=negative, initial=0)))
        if not find_worst:
            return None
        return self._find_clip_run_out(
            names, active, values, refs, atol, tolerance, added, filter_run_out)

    @np.errstate(all='ignore')  # A floating-point trap in this check must not stop a step.
    def _find_clip_run_out(self, names, active, values, refs, atol, tolerance, added, filter_run_out):
        explicit = self.ode_method in ('rk4', 'butcher5')
        if explicit and not added:
            return None
        if explicit:
            tol = np.asarray(tolerance, dtype=float)[..., None]
        else:
            tol = _ADAPTIVE_RUN_OUT_TOLERANCES * (atol[:, None] + self.rtol * np.abs(refs))
        fall = np.minimum(refs, 0) - values  # transport may leave a negative start
        if filter_run_out is not None:
            filter_run_out(active, fall, tol)
        beyond = fall > tol
        if not beyond.any():
            return None
        # A fixed-step override is shared by all species and may be zero.
        score = fall
        if not explicit or self._negative_tol is None and np.all(tol > 0):
            score = fall / tol
        score = np.where(beyond, score, -np.inf)
        row, node = np.unravel_index(int(np.argmax(score)), score.shape)
        return names[active[row]], int(node), float(fall[row, node])

    def reconstruct_rates(self):
        """Evaluate reaction rates and concentration changes after a run."""
        self._require_history("reconstruct_rates")
        if self._constants_changed_in_run:
            warnings.warn("reconstruct_rates() uses the current constants at every stored time. "
                          "Historical constants from set_constants() are unavailable.",
                          UserWarning, stacklevel=2)
        if self.ode_method in ('scipy', 'scipy_sequential', 'batched_stiff'):
            self._reconstruct_rates_scipy()
        else:
            self._reconstruct_rates_numexpr()

        for spc in self.species:
            self.species[spc]['rates'] = (
                self.species[spc]['concentration'][:, 1:] -
                self.species[spc]['concentration'][:, :-1]) / self.dt

    def _reconstruct_rates_scipy(self):
        """Reconstruct the adaptive solvers' rates over all N points per timestep."""
        # Use vectorized rate function - processes all N spatial points at once
        entry = expressions._solver_time_use(self._expression_values(), self.functions, self.rates)
        if entry is not None:
            raise entry.error("reconstruct_rates() cannot evaluate 't', the time within each "
                              "solver step, which is not stored.", name='t')
        allow_negative = self._allow_negative_species()
        if self.ph_coupling == 'implicit':
            self._validate_acid_base_names()
            allow_negative.add('pH')
        functions, rates, dcdt = self._rate_texts(self._reaction_dcdt())
        constants = self._expression_constants()
        zero_floor = desolver._floor_plan(
            list(self.species), constants, functions, rates,
            dcdt, self._zero_floor_species(), allow_negative).zero
        rates_vec_str = desolver.create_vectorized_rate_function(
            self.species, functions, constants, rates,
            self.N, non_negative_rates=self.non_negative_rates,
            allow_negative=allow_negative, _runtime_scalars=True,
            _zero_floor=zero_floor, _dcdt=dcdt)
        self.dynamic_functions['rates_vectorized_str'] = rates_vec_str
        self.dynamic_functions['rates_vectorized'] = self._exec_ode_function(
            rates_vec_str, 'rates_vectorized')

        shape = (self.N, self.time.size)
        conc = np.asarray([np.broadcast_to(species['concentration'], shape)
                           for species in self.species.values()])
        rate_func = self.dynamic_functions['rates_vectorized']
        histories = self._acid_base_histories()
        bindings = self.__dict__.get('_acid_base_bindings', {})
        current = {name: bindings[name].copy() for name in histories}
        try:
            for i in range(len(self.time)):
                for name, history in histories.items():
                    bindings[name][:] = history[:, i]
                rates = np.atleast_2d(rate_func(conc[:, :, i]))
                for name, rate in zip(self.rates, rates):
                    self.estimated_rates[name][:, i] = rate
        finally:
            for name, values in current.items():
                bindings[name][:] = values

    def _reconstruct_rates_numexpr(self):
        """Reconstruct rates for the explicit (rk4 / butcher5) solvers by
        evaluating each rate expression with numexpr over the full (N, T)
        concentration arrays at once, clamped to non-negative when
        ``non_negative_rates`` is True.

        numexpr evaluates the whole time axis in one call per rate, replacing the
        previous nested timestep/rate Python loop that rebuilt the concentration
        dict on every iteration.
        """
        constants = dict(self._rate_constants())
        for name, values in desolver._depth_constants(constants, self.N).items():
            constants[name] = values[:, None]
        conc = {name: species['concentration'] for name, species in self.species.items()}
        constants.update(self._acid_base_histories())
        functions, rates, _ = self._rate_texts(self._reaction_dcdt())
        rates = desolver._evaluate_rates(
            desolver._ordered_functions(functions), rates, {**constants, **conc}, self.non_negative_rates)
        for name, rate in rates.items():
            self.estimated_rates[name][:, :] = rate
