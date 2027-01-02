from collections import OrderedDict
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import replace
from difflib import get_close_matches
from inspect import signature
from itertools import product
from math import inf, isfinite
import warnings

import numpy as np
import numexpr as ne
from pathlib import Path

import porousmedialab.desolver as desolver
from porousmedialab import (
    _column_transport, _monolithic, _monolithic_checks, boundary, expressions, phase as phase_rates,
    reaction_backend, reaction_ir,
)
from porousmedialab._column_grid import ColumnGrid, inward_derivative_weights
from porousmedialab.diagnostics import CheckItem, _flux_totals
from porousmedialab.dotdict import DotDict
from porousmedialab.lab import (Lab, MonolithicSolverError, NegativeConcentrationError,
                                 NumericalInstabilityError, _is_zero_dcdt,
                                 _positive_finite, _reaction_warning_stacklevel, build_regular_grid)
from porousmedialab.plotting_mixins import ColumnPlottingMixin
from porousmedialab.richardsmodel import ColumnWaterFlow, _column_faces


_DIRICHLET = desolver.BoundaryConditionType.DIRICHLET
_ZERO_BOUNDARY_BUDGET = (0.0,) * 5
_ZERO_DCDT = '0'
# Minimum user rtol keeps the scaled relative tolerance at or above 1e-11.
_REPEAT_FACTORS = ((1e-2, 1e-9), (1e-4, 1e-7), (1e-6, 1e-5), (1e-8, 1e-3))
# What a repeated solve of a monolithic column step leaves out, what can go wrong there, and what helps.
_REPEAT_ADVICE = ' Set atol at or below the smallest half-saturation constant, use a smaller dt, or refine the grid.'
_REPEAT_WARNINGS = {
    'limit': "limit of dt / 10 for its internal steps while a rate changes with TIME. A short pulse can be lost there. "
             "Increase ode_max_substeps or use a smaller dt.",
    'raise': "refill and direction checks of the 'raise' species. "
             "Such a species can lose its supply there or give it to the wrong product." + _REPEAT_ADVICE,
    'all': "depletion, refill, direction and rate-crossing checks. Clamped rates can run in reverse there, "
           "clipping can create mass, and a species near zero can lose its supply or give it to the wrong product." + _REPEAT_ADVICE,
}
_MISSING = object()
_BOUNDARY_FIELDS = ('bc_top_value', 'bc_top_type', 'bc_bot_value', 'bc_bot_type')
_BOUNDARY_ARGS = ('bc_top_type', 'bc_top_value', 'bc_bot_type', 'bc_bot_value')
_BOUNDARY_SIDES = ('top', 'bottom')
_EMPTY_BOUNDARY = (None, None)
_BOUNDARY_UNDO = (*_BOUNDARY_ARGS, '_bc_inputs', '_bc_cache', '_bc_end', '_exchange_levels',
                  '_reservoir', '_reservoir_pending', '_reservoir_seed_pending')
_LEGACY_SPECIES_ORDER = ('theta', 'name', 'D', 'init_conc', *_BOUNDARY_FIELDS, 'w',
                         'int_transport', 'allow_negative')


# One-sided first-derivative stencils at a boundary node, keyed by accuracy
# order: (coefficients, divisor). Coefficient k multiplies the k-th node
# counted inward from the boundary, so the weighted sum divided by
# divisor * dx is dC/dx at the top and -dC/dx at the bottom. Order p is exact
# for polynomials of degree p and needs p + 1 nodes.
_FLUX_STENCILS = {
    1: ((-1, 1), 1),
    2: ((-3, 4, -1), 2),
    3: ((-11, 18, -9, 2), 6),
    4: ((-25, 48, -36, 16, -3), 12),
}


def _lower_bc_type(bc_type):
    """Lower-case a boundary type string and pass None through."""
    return bc_type.lower() if isinstance(bc_type, str) else bc_type


def _real_zero_array(value):
    try:
        array = np.asarray(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if array.dtype.kind in 'iuf' and not np.any(array):
        return array
    return None


def _flow_array(flow, field, shape):
    message = f"flow.{field} must be a finite real array of shape {shape}"
    try:
        value = np.asarray(getattr(flow, field))
        if value.shape != shape or value.dtype.kind not in 'iuf':
            raise ValueError(message)
        with np.errstate(over='ignore'):
            array = value.astype(np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(message) from error
    if not np.all(np.isfinite(array)):
        raise ValueError(message)
    array.flags.writeable = False
    return array


def _column_porosity(value, x):
    if value is None:
        return None
    if callable(value):
        value = value(x.copy())
    n = x.size
    message = (f"porosity must be a real scalar or a length-N array (N={n}) with values in (0, 1], "
               "or a callable f(x) that returns one")
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in 'iuf' or raw.shape not in ((), (n,)):
            raise ValueError(message)
        with np.errstate(over='ignore'):
            porosity = np.broadcast_to(raw, (n,)).astype(np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(message) from error
    if not np.all((porosity > 0) & (porosity <= 1)):
        raise ValueError(message)
    porosity.flags.writeable = False
    return porosity


def _bind_species_args(args, fields):
    """Bind positional arguments to the named fields and identify the legacy form."""
    legacy = bool(args) and not isinstance(args[0], str)
    order = _LEGACY_SPECIES_ORDER if legacy else ('name',)
    if len(args) > len(order):
        if legacy:
            raise TypeError(f"add_species() takes at most {len(order)} positional arguments "
                            f"({len(args)} given)")
        raise TypeError("add_species() takes the species name as its only positional argument "
                        "when the name comes first; pass the other fields as keywords")
    for key, value in zip(order, args):
        if fields[key] is not _MISSING:
            raise TypeError(f"add_species() got multiple values for argument {key!r}")
        fields[key] = value
    if fields['name'] is _MISSING:
        raise TypeError("add_species() missing required argument: 'name'")
    return legacy


def _boundary_condition(name, side, value):
    if value is None:
        return boundary.NoFlux()
    if isinstance(value, boundary._Condition):
        return value
    raise TypeError(f"add_species({name!r}): {side} must be Fixed, Flux, TotalFlux, NoFlux or Reservoir (top only), "
                    f"got {value!r}")


def _check_boundary_input(name, given, used, mobile):
    if given and used:
        raise ValueError(f"add_species({name!r}): {given[0]}= conflicts with {used[0]}=. "
                         "Pass boundary objects (top=, bottom=) or the bc_* fields, not both")
    if given and mobile is not None and not mobile:
        raise ValueError(f"Immobile species {name!r} takes no boundary conditions "
                         f"(mobile=False); omit {', '.join(given)}")


def _condition_pair_fields(name, sides):
    top = _boundary_condition(name, 'top', sides[0])
    bottom = _boundary_condition(name, 'bottom', sides[1])
    if isinstance(bottom, boundary.Reservoir):
        raise ValueError("Reservoir is supported only on the top boundary")
    if isinstance(top, boundary.Reservoir):
        return top, 'reservoir', bottom.value, bottom.kind
    return top.value, top.kind, bottom.value, bottom.kind


def _boundary_fields(name, sides, fields, *, legacy, mobile):
    """Resolve the object form to the four existing boundary fields."""
    given = [side for side, value in zip(_BOUNDARY_SIDES, sides) if value is not None]
    used = [key for key, value in zip(_BOUNDARY_FIELDS, fields) if value is not _MISSING]
    _check_boundary_input(name, given, used, mobile)
    if used or (legacy and not given):
        return fields
    if isinstance(mobile, (bool, np.bool_)) and not mobile:
        return fields
    return _condition_pair_fields(name, sides)


def _check_phase(phase):
    if phase is not None and (not isinstance(phase, str) or phase not in phase_rates.PHASES):
        raise ValueError(f"phase must be 'aqueous', 'solid' or None, got {phase!r}")


_DEFAULT_TRANSPORT_SCHEME = (0.5, 'central')


class Column(ColumnPlottingMixin, Lab):
    """Column module solves Advection-Diffusion-Reaction Equation
    in porous media"""

    _grid = None
    _defer_transport_rhs = False
    water_flow = None
    _flow_level = 0
    _water_flow_locked = False
    _water_flow_acid_start = None

    _defer_transport_history = False
    _coupling = 'operator_split'
    _max_step = None
    _UNIT_KEYS = ('length', 'time', 'concentration')
    _TRANSPORT_CACHE_SIZE = 8

    def __init__(self, length, dx, tend, dt, w=0, ode_method='scipy',
                 numexpr_threads=None, *, tstart=0, splitting='lie',
                 rtol=desolver._SCIPY_RTOL, atol=desolver._SCIPY_ATOL,
                 scipy_method='LSODA', non_negative_rates=True, ode_max_substeps=4096,
                 negative_policy='clip', negative_tol=None, streaming=False,
                 time_weight=0.5, advection='central',
                 reaction_backend='numpy', reaction_threads=1, porosity=None, units=None,
                 ph_coupling='operator_split', coupling='operator_split', max_step=None):
        """Initialize the domain and solver settings of a 1D column model.

        Args:
            length (float): Domain length.
            dx (float): Uniform grid spacing.
            tend (float): End time of the simulation.
            dt (float): Timestep, or nominal width in streaming mode.
            w (float): Default advective velocity for all species (default: 0).
            ode_method (str): Reaction ODE solver method (default: ``'scipy'``).
            numexpr_threads (int or None): Optional numexpr thread count.
            tstart (float): Start time of the simulation (default: 0).
            splitting (str): ``'lie'`` (default) applies equilibrium after
                transport and after the reaction step. ``'strang'`` uses half
                reaction steps around transport and is second order in time
                for Crank-Nicolson transport with kinetics alone. With
                ``'strang'``, directly assigned boundary values (such as
                ``species['A'].bc_top_value``) take effect one step earlier
                than with ``'lie'``. The ``'rk4'`` and ``'butcher5'`` solvers
                store the mean of the two half-step rates in ``rates`` and
                ``estimated_rates``.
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
                ``'allow'``.
            negative_tol (float or None): Absolute negative tolerance in
                concentration units. ``None`` uses the solver tolerances and
                species scale.
            streaming (bool): Keep a two-slot rolling window for caller-driven
                ``step(dt)`` calls (default: ``False``).
            time_weight (float): Implicit weight in ``[0.5, 1.0]``, from
                Crank-Nicolson to backward Euler.
            advection (str): ``'central'``, donor-node ``'upwind'``, or
                ``'auto'`` upwinding above the directional or boundary Peclet
                threshold.
            reaction_backend (str): ``'numpy'`` (default) or ``'compiled'``
                for ``'batched_stiff'``. See
                ``porousmedialab.reaction_backend`` to prepare the compiled
                engine. Engine fallback emits ``ReactionBackendWarning``, a
                subclass of ``ReactionFallbackWarning``.
            reaction_threads (int): Compiled reaction threads (default: 1).
            porosity (float, array-like, callable, or None): Pore volume
                fraction in ``(0, 1]``, a scalar, a length-N array, or
                ``f(x)`` returning either. The callable receives a copy of the
                depth grid and runs once. The result is stored as the
                read-only ``column.porosity`` array.
            units (Mapping or None): Declared ``'length'``, ``'time'``, and
                ``'concentration'`` units, for example
                ``dict(length='cm', time='yr', concentration='mmol/L')``. Used
                in plot labels, ``check()``, ``mass_balance()``, and saved
                files.
            ph_coupling (str): ``'operator_split'`` (default) or ``'implicit'``
                charge balance during batched stiff reactions. Implicit mode
                requires total-form acids or read-only ions.
            coupling (str): ``'operator_split'`` (default) or ``'monolithic'``
                coupled transport-reaction-pH integration. Monolithic mode
                requires ``streaming=True`` and
                ``ode_method='batched_stiff'``.
            max_step (float or None): Optional maximum internal sub-step width
                in model time units for ``coupling='monolithic'``.
                If a part of a rate that depends only on ``TIME`` bends by more than a
                tenth of its largest size inside a column step, the solver takes
                internal steps of at most a tenth of this column step. It does the same
                if a whole rate, or a factor that meets a species, changes by more than
                half of its largest size. ``TIME`` inside a switch, such as ``where(TIME
                > 5, 1, 0)``, does not count for this second threshold. The solver uses
                the smaller of this limit and ``max_step``. If the step does not finish
                like that, the solver starts it again without this limit. If that
                succeeds, it warns once per model. For a pulse shorter than a third of
                the column step, set ``max_step`` to at most a third of its length.
        """
        self._init_column(length, dx, tend, dt, w, ode_method, numexpr_threads,
                          tstart=tstart, splitting=splitting, rtol=rtol, atol=atol,
                          scipy_method=scipy_method, non_negative_rates=non_negative_rates,
                          ode_max_substeps=ode_max_substeps, negative_policy=negative_policy,
                          negative_tol=negative_tol, streaming=streaming, time_weight=time_weight,
                          advection=advection, reaction_backend=reaction_backend,
                          reaction_threads=reaction_threads, porosity=porosity, units=units,
                          ph_coupling=ph_coupling, coupling=coupling, max_step=max_step)

    @classmethod
    def from_grid(cls, x, tend, dt, **kwargs) -> 'Column':
        """Build a Column on explicit node depths starting at zero.

        Nodes must be strictly increasing and include both ends. Keyword
        arguments, including ph_coupling, have the same defaults as in Column().
        This constructor
        does not call subclass overrides of __init__.
        """
        if 'length' in kwargs or 'dx' in kwargs:
            raise TypeError("from_grid derives length from x and does not accept length or dx")
        grid = ColumnGrid.from_nodes(x)
        allowed = signature(Column._init_column).parameters.keys() - {'self', '_grid'}
        for name in kwargs:
            if name not in allowed:
                raise TypeError(f"{cls.__name__}.from_grid() got an unexpected keyword argument {name!r}")
        model = cls.__new__(cls)
        model._init_column(grid.length, None, tend, dt, _grid=grid, **kwargs)
        return model

    def _init_column(self, length, dx, tend, dt, w=0, ode_method='scipy',
                     numexpr_threads=None, *, tstart=0, splitting='lie',
                     rtol=desolver._SCIPY_RTOL, atol=desolver._SCIPY_ATOL,
                     scipy_method='LSODA', non_negative_rates=True, ode_max_substeps=4096,
                     negative_policy='clip', negative_tol=None, streaming=False,
                     time_weight=0.5, advection='central',
                     reaction_backend='numpy', reaction_threads=1, porosity=None, units=None,
                     ph_coupling='operator_split', coupling='operator_split', max_step=None,
                     _grid=None):
        if not isinstance(coupling, str) or coupling not in ('operator_split', 'monolithic'):
            raise ValueError(f"coupling must be 'operator_split' or 'monolithic', got {coupling!r}")
        self._coupling = coupling
        self.max_step = max_step
        self._transport_defaults = (desolver._time_weight(time_weight), desolver._advection(advection))
        self.splitting = splitting
        if numexpr_threads is not None:
            if numexpr_threads <= 0:
                raise ValueError(
                    f"numexpr_threads must be positive, got {numexpr_threads}"
                )
            ne.set_num_threads(numexpr_threads)
        super().__init__(tend, dt, tstart=tstart, rtol=rtol, atol=atol,
                         scipy_method=scipy_method,
                         non_negative_rates=non_negative_rates,
                         ode_max_substeps=ode_max_substeps,
                         negative_policy=negative_policy, negative_tol=negative_tol,
                         streaming=streaming, reaction_backend=reaction_backend,
                         reaction_threads=reaction_threads, units=units, ph_coupling=ph_coupling)
        if _grid is None:
            self.x = build_regular_grid(0, length, dx, "space")
        else:
            self.x = _grid.x
        self._grid = _grid
        self.N = self.x.size
        self._porosity = _column_porosity(porosity, self.x)
        self.length = length
        self.dx = dx
        self.w = w
        self.ode_method = ode_method
        if ode_method == 'scipy_sequential':
            self._check_sequential_method()
        if self._coupling == 'monolithic':
            self._validate_coupling()

    @property
    def coupling(self):
        """Read-only transport-reaction coupling mode ('operator_split' or 'monolithic')."""
        return self.__dict__.get('_coupling', 'operator_split')

    @property
    def max_step(self):
        """Maximum internal sub-step width in model time units for coupling='monolithic'."""
        return self.__dict__.get('_max_step', None)

    @max_step.setter
    def max_step(self, value):
        if value is None:
            self._max_step = None
            return
        if self.coupling != 'monolithic':
            raise ValueError("max_step requires coupling='monolithic'")
        self._max_step = _positive_finite(value, 'max_step')

    def _validate_coupling(self, *, dt=None):
        if self.coupling != 'monolithic':
            if any(self._is_active_reservoir(sp) for sp in self.species.values()):
                raise ValueError("Reservoir top boundary requires coupling='monolithic'")
            return
        if not self.streaming:
            raise ValueError("coupling='monolithic' requires streaming=True")
        if self.ode_method != 'batched_stiff':
            raise ValueError("coupling='monolithic' requires ode_method='batched_stiff'")
        if self.reaction_threads != 1:
            raise ValueError("coupling='monolithic' requires reaction_threads=1")
        self._validate_monolithic_features()
        self._validate_all_reservoirs()
        self._reaction_atol()
        if dt is not None:
            self._validate_monolithic_boundary_plan(dt)

    def _has_other_phased_species(self, species):
        return any(sp.get('phase') is not None for sp in self.species.values() if sp is not species)

    def _validate_reservoir_carrier(self, name, species):
        if not species['int_transport']:
            raise ValueError(
                f"Reservoir top boundary needs a transported pore-water species; {name!r} is immobile")
        if species.get('phase') == 'solid' or species.get('density') is not None:
            raise ValueError(
                f"Reservoir top boundary applies to pore-water solutes; {name!r} is a solid species")
        if any(eq['gas'] == name for eq in self.henry_law_equations):
            raise ValueError(
                f"Reservoir top boundary applies to pore-water solutes; "
                f"{name!r} is the gas or sorbed side of a partition equilibrium")
        if species.get('phase') is None and self._has_other_phased_species(species):
            raise ValueError(
                f"Species {name!r} has no phase; in a model with declared phases only "
                "phase='aqueous' species support Reservoir")

    @staticmethod
    def _is_active_reservoir(species):
        if '_reservoir' in species:
            return True
        if species.get('bc_top_type') != 'reservoir':
            return False
        return not species.get('_bc_inputs', _EMPTY_BOUNDARY)[0]

    def _check_reservoir_conc_negative(self, name, species, conc, *, new_species=False):
        policy = species['negative_policy'] or self._negative_policy
        if policy != 'raise' or species.get('allow_negative'):
            return
        values = np.full(self.N, np.nan)
        values[0] = float(conc)
        if new_species:
            self._check_negative('input', 0, {name: values}, {name: species['concentration'][:, 0]},
                                 species={name: species})
        else:
            self._check_negative('input', 1 if self._stream_started else 0, {name: values}, self.profiles)

    def _validate_reservoir_species(self, name, species, res=None, *, new_species=False):
        if self.coupling != 'monolithic':
            raise ValueError("Reservoir top boundary requires coupling='monolithic'")
        self._validate_reservoir_carrier(name, species)
        if '_exchange_alpha' in species and species.get('_exchange_c0') is not None:
            raise ValueError(f"Reservoir species {name!r} requires nonlocal exchange with c0='top'")
        conc = res.conc if res is not None else species.get('_reservoir_pending')
        if conc is not None:
            self._check_reservoir_conc_negative(name, species, conc, new_species=new_species)

    def _validate_all_reservoirs(self):
        for name, sp in self.species.items():
            if self._is_active_reservoir(sp):
                self._validate_reservoir_species(name, sp)

    def _validate_monolithic_features(self):
        if self._has_acid_base() and self.ph_coupling != 'implicit':
            raise ValueError(
                "coupling='monolithic' requires ph_coupling='implicit' when an acid-base system is present")
        if self.henry_law_equations:
            raise ValueError("coupling='monolithic' does not support Henry or partition equilibria")
        if self.water_flow is not None or any(sp.get('_water_flow') for sp in self.species.values()):
            raise ValueError("coupling='monolithic' does not support water flow")

    def _validate_monolithic_boundary_plan(self, dt):
        t0 = self.current_time
        plans, exchanges = self._plan_boundary_inputs(self.step_index + 1, t0, t0 + dt)
        for name, _, args, end, _, _ in plans:
            self._check_monolithic_bc_constant(name, args[1], args[3], end)
        for species, levels in exchanges:
            if levels is not None and levels[1] is not None and levels[1] != levels[0]:
                raise ValueError(
                    "coupling='monolithic' requires constant nonlocal exchange c0 within a step")

    def _validate_monolithic_step_boundaries(self):
        for name, species in self.species.items():
            end = species.get('_bc_end')
            if end is not None:
                self._check_monolithic_bc_constant(
                    name, species['bc_top_value'], species['bc_bot_value'], end)
            levels = species.get('_exchange_levels')
            if levels is not None and levels[1] is not None and levels[1] != levels[0]:
                raise ValueError(
                    f"coupling='monolithic' requires constant nonlocal exchange c0 within a step ({name!r})")

    @staticmethod
    def _check_monolithic_bc_constant(name, top_start, bot_start, end):
        if end[0] is not None and end[0] != top_start:
            raise ValueError(
                f"coupling='monolithic' requires constant boundary values within a step "
                f"({name!r} top boundary changes from {top_start!r} to {end[0]!r})")
        if end[1] is not None and end[1] != bot_start:
            raise ValueError(
                f"coupling='monolithic' requires constant boundary values within a step "
                f"({name!r} bottom boundary changes from {bot_start!r} to {end[1]!r})")

    def _stream_schema(self):
        prior = super()._stream_schema()
        if self._grid is None:
            key = ('uniform', self.x.dtype.str, self.x.shape, self.x.tobytes(), self.dx)
        else:
            key = ('explicit', *self._grid.key, self.dx)
        schema = (3, *prior[1:], key)
        if self.coupling == 'monolithic':
            return (*schema, 'monolithic')
        return schema

    def __setstate__(self, state):
        attributes, slots = state if isinstance(state, tuple) else (state, {})
        if attributes is not None:
            super().__setstate__(attributes)
        for name, value in slots.items():
            setattr(self, name, value)
        if self._grid is not None:
            self.x = self._grid.x
        if self.porosity is not None:
            self.porosity.flags.writeable = False
        # Revalidate cached factors when loading a saved column.
        self.__dict__.pop('_last_phase_material', None)
        for species in self.__dict__.get('species', {}).values():
            self._restore_transport_species(species)

    def _restore_transport_species(self, species):
        history = species.get('_boundary_history')
        if history is None:
            self._init_boundary_budget(species)
        elif len(history) == 4:
            species['_boundary_history'] = (*history, [0.0] * self.time.size)
            species['_boundary_pending'] = [*species['_boundary_pending'], 0.0]
        for field in ('density', '_exchange_alpha'):
            array = species.get(field)
            if isinstance(array, np.ndarray):
                array.flags.writeable = False
        if 'AL' in species and 'AL_lu' not in species:
            species['AL_lu'] = desolver.factorize_transport_matrix(species['AL'])

    @property
    def spacings(self):
        """Read-only operator spacings between nodes, in model length units."""
        if self._grid is not None:
            return self._grid.h
        h = np.full(self.N - 1, float(self.dx))
        h.flags.writeable = False
        return h

    @property
    def control_volumes(self):
        """Read-only control-volume widths, in model length units."""
        if self._grid is not None:
            return self._grid.volumes
        volumes = desolver._control_volume_weights(self.N, self.dx)
        volumes.flags.writeable = False
        return volumes

    @property
    def porosity(self):
        """Read-only pore volume fraction per node, or None when omitted."""
        return self.__dict__.get('_porosity')

    @property
    def splitting(self):
        """Operator splitting scheme for transport and reactions."""
        return self._splitting

    @splitting.setter
    def splitting(self, value):
        if not isinstance(value, str) or value not in ('lie', 'strang'):
            raise ValueError(f"splitting must be 'lie' or 'strang', got {value!r}")
        self._splitting = value

    def add_species(self, *args, name=_MISSING, theta=_MISSING, D=_MISSING, init_conc=_MISSING,
                    phase=_MISSING, density=None, top=None, bottom=None, w=_MISSING,
                    mobile=None, int_transport=_MISSING, allow_negative=_MISSING,
                    negative_policy=None, time_weight=None, advection=None,
                    bc_top_value=_MISSING, bc_top_type=_MISSING,
                    bc_bot_value=_MISSING, bc_bot_type=_MISSING, atol=None) -> None:
        """Add a chemical species to the column model.

        Use ``add_species(name, D=..., init_conc=..., top=Fixed(...))``.
        The name is the only positional argument in this form. With
        ``Column(..., porosity=...)``, omitted theta uses the porosity
        for aqueous species (the default phase), or 1 minus the porosity
        for ``phase='solid'``. Solid species need porosity below 1 at every
        node. An explicit theta without phase leaves the species phase
        undeclared. With both phase and column porosity, an explicit theta
        must match that phase's volume fraction exactly.

        Boundary objects use depth x and velocity w positive downward,
        and capacity kappa = theta (or theta*density for mass-based solids).
        Fluxes are per unit bulk area per time, positive into either end.

        ==============  ================================  ================================
        Object          Top                               Bottom
        ==============  ================================  ================================
        Fixed(g)        C = g                             C = g
        Flux(g)         -kappa*D*dC/dx = g                +kappa*D*dC/dx = g
        TotalFlux(g)    -kappa*D*dC/dx + kappa*w*C = g    +kappa*D*dC/dx - kappa*w*C = g
        NoFlux()        dC/dx = 0                         dC/dx = 0
        ==============  ================================  ================================

        Omitted sides default to NoFlux(), which allows advective exchange.
        Use TotalFlux(0) for a closed boundary under advection. Boundary
        values may be numbers, functions of time, or (times, values) tables.

        Legacy positional form:
            ``add_species(theta, name, D, init_conc, bc_top_value, bc_top_type,
            bc_bot_value, bc_bot_type, w, int_transport, allow_negative)``.
            A non-string first positional argument selects this order.
            When using the bc_* fields, supply all four for mobile species.
            When using a boundary object in either form, omit every bc_* field.

        Face Peclet numbers above 2 allow central advection to oscillate.
        With uniform porosity the threshold is ``|w| * dx / D > 2``. A
        ``'neumann'`` or ``'flux'`` inlet and a ``'danckwerts'`` or
        ``'total_flux'`` outlet (even a closed one) become anti-diffusive
        above a boundary Peclet of 2. ``TransportStabilityWarning`` reports
        these risks. Use ``'danckwerts'`` at inlets. Courant informs temporal
        resolution. Keep the effective Fourier number at most 1 to avoid
        negative explicit diagonals.

        Args:
            name (str): Name of the element. ``'TIME'`` is reserved by the
                solver.
            D (float or array-like): Effective diffusion at the grid nodes.
            init_conc (float or numpy.ndarray): Initial concentration profile.
            theta (float or array-like): Explicit phase volume fraction.
            top (Fixed, Flux, TotalFlux, NoFlux, Reservoir, or None): Top
                boundary condition. ``None`` is equivalent to omission.
            bottom (Fixed, Flux, TotalFlux, NoFlux, or None): Bottom boundary
                condition. ``None`` is equivalent to omission.
            mobile (bool or None): ``False`` for an immobile species. Omit
                ``D``, ``w``, and boundary conditions in that case. ``None``
                follows ``int_transport``, which defaults to ``True``.
            phase (str or None): ``'aqueous'`` or ``'solid'`` declares a
                shared ``theta``.
            density (float or array-like): Mass per volume of solids. With
                ``phase='solid'``, concentration is per mass and capacity is
                ``theta * density``.
            int_transport (bool): Compatibility alias for ``mobile``. Legacy
                calls with ``int_transport=False`` may still provide transport
                fields.
            w (float): Advective velocity for this element (default: column
                value).
            allow_negative (bool or None): ``True`` aliases
                ``negative_policy='allow'``. ``'Temperature'`` is signed by
                default.
            negative_policy (str or None): ``'clip'``, ``'raise'``, or
                ``'allow'`` overrides the model policy. ``None`` uses the
                legacy alias or the model policy.
            time_weight (float or None): Implicit transport weight in
                ``[0.5, 1.0]``. ``None`` inherits the column default. Applies
                only to transported species.
            advection (str or None): ``'central'``, ``'upwind'``, or
                ``'auto'``. ``None`` inherits the column default. Applies only
                to transported species.
            atol (float or None): Absolute tolerance of this species in the
                adaptive reaction solvers and the negative check. ``None``
                uses the model ``atol``.
        """
        fields = dict(theta=theta, name=name, D=D, init_conc=init_conc,
                      bc_top_value=bc_top_value, bc_top_type=bc_top_type,
                      bc_bot_value=bc_bot_value, bc_bot_type=bc_bot_type,
                      w=w, int_transport=int_transport, allow_negative=allow_negative)
        legacy = _bind_species_args(args, fields)
        name = fields['name']
        self._validate_species_name(name)
        atol = self._species_atol_input(name, atol)
        boundaries = _boundary_fields(name, (top, bottom), tuple(fields[key] for key in _BOUNDARY_FIELDS),
                                      legacy=legacy, mobile=mobile)
        theta, phase = self._species_theta(name, fields['theta'], phase)
        w, allow_negative = fields['w'], fields['allow_negative']
        self._register_species_fields(
            name, theta, fields['D'], fields['init_conc'], boundaries,
            None if w is _MISSING else w, fields['int_transport'],
            None if allow_negative is _MISSING else allow_negative,
            negative_policy=negative_policy, mobile=mobile, phase=phase, density=density,
            time_weight=time_weight, advection=advection, atol=atol)

    def _phase_fraction(self, name, phase):
        _check_phase(phase)
        porosity = self.porosity
        if phase is None or porosity is None:
            raise ValueError(f"add_species({name!r}): pass theta=, or phase='aqueous' or 'solid' "
                             "with Column(..., porosity=...)")
        if phase == 'aqueous':
            return porosity
        fraction = 1 - porosity
        if not np.all(fraction > 0):
            raise ValueError(f"add_species({name!r}): phase='solid' needs porosity < 1 at every node")
        return fraction

    def _species_theta(self, name, theta, phase):
        if theta is _MISSING:
            phase = 'aqueous' if phase is _MISSING else phase
            return self._phase_fraction(name, phase), phase
        phase = None if phase is _MISSING else phase
        if phase is not None and self.porosity is not None:
            expected = self._phase_fraction(name, phase)
            supplied = np.ones(self.N) * theta
            if not np.array_equal(supplied, expected):
                difference = np.max(np.abs(supplied - expected))
                raise ValueError(f"add_species({name!r}): theta conflicts with phase={phase!r}. The column "
                                 f"porosity gives a different {phase} volume fraction (max |difference| "
                                 f"{difference:.3g}). Omit theta to use the porosity, or omit phase")
        return theta, phase

    def _parse_initial_reservoir(self, top, top_type, bot_type):
        reservoir = top if isinstance(top, boundary.Reservoir) else None
        top_kind = _lower_bc_type(top_type)
        bot_kind = _lower_bc_type(bot_type)
        if (reservoir is None and top_kind == 'reservoir') or bot_kind == 'reservoir':
            raise ValueError(
                "Legacy bc_top_type='reservoir' is not supported; pass "
                "top=Reservoir(height=..., conc=..., source=...)")
        return reservoir, 0.0 if reservoir is not None else top, top_kind, bot_kind

    def _attach_initial_reservoir(self, name, species, reservoir):
        if reservoir is None:
            return
        self._validate_reservoir_species(name, species, reservoir, new_species=True)
        species['bc_top_value'] = (float(reservoir.conc) if reservoir.conc is not None
                                   else float(species['concentration'][0, 0]))
        species['_reservoir'] = replace(reservoir, conc=None)
        species['_reservoir_pending'] = reservoir.conc
        species['_reservoir_seed_pending'] = reservoir.conc

    def _register_species_fields(self, name, theta, D, init_conc, boundaries, w, int_transport,
                                 allow_negative, *, negative_policy, mobile, phase, density,
                                 time_weight, advection, atol=None):
        D, w, boundaries, int_transport = self._resolve_mobility(
            name, D, w, boundaries, int_transport, mobile)
        if init_conc is _MISSING:
            raise TypeError("add_species() missing required argument: 'init_conc'")
        immobile = mobile is not None and not mobile
        if not immobile:
            D = self._transport_diffusion(name, D, boundaries, int_transport)
        scheme = self._species_transport_scheme(name, int_transport, time_weight, advection)
        signed, policy = self._species_negative_fields(name, allow_negative, negative_policy)
        top, top_type, bottom, bot_type = boundaries
        reservoir, top_val, top_kind, bot_kind = self._parse_initial_reservoir(top, top_type, bot_type)
        species = DotDict(
            bc_top_value=top_val, bc_top_type=top_kind,
            bc_bot_value=bottom, bc_bot_type=bot_kind,
            theta=np.ones(self.N) * theta, D=D, init_conc=init_conc,
            concentration=np.zeros((self.N, self.time.size)),
            rates=np.zeros((self.N, self.time.size)),
            w=self.w if w is None or w is False else w,
            int_transport=int_transport, allow_negative=signed, negative_policy=policy,
        )
        species.update(self._declared_carrier_fields(name, species['theta'], phase, density))
        if scheme is not None:
            species['_transport_scheme'] = scheme
        if immobile:
            species['_immobile_declared'] = True
        if atol is not None:
            species['atol'] = atol
        self._init_boundary_budget(species)
        species['concentration'][:, 0] = init_conc
        self._attach_initial_reservoir(name, species, reservoir)
        self._seed_boundary_inputs(name, species)
        self._register_column_species(name, species)

    def _species_transport_scheme(self, name, transported, time_weight, advection):
        if not transported:
            if time_weight is not None or advection is not None:
                raise ValueError(f"add_species({name!r}): time_weight and advection apply only "
                                 "to transported species")
            return None
        lam_default, advection_default = self.__dict__.get('_transport_defaults', _DEFAULT_TRANSPORT_SCHEME)
        return (lam_default if time_weight is None else desolver._time_weight(time_weight),
                advection_default if advection is None else desolver._advection(advection))

    def _declared_carrier_fields(self, name, theta, phase, density):
        _check_phase(phase)
        if density is not None and phase != 'solid':
            raise ValueError("density requires phase='solid'")
        if phase is None:
            return {}
        for first, species in self.species.items():
            if species.get('phase') == phase:
                phase_rates.validate_shared_theta(name, phase, theta, first, species['theta'])
                break
        fields = {'phase': phase}
        if density is not None:
            fields['density'] = phase_rates.solid_density(density, self.N)
        return fields

    @staticmethod
    def _capacity(species):
        density = species.get('density')
        return species['theta'] if density is None else species['theta'] * density

    def _validate_rate_basis(self, per):
        if per is None:
            return
        choices = (*phase_rates.PHASES, *self.species)
        if isinstance(per, str) and per in choices:
            return
        message = f"per must be 'aqueous', 'solid', None or a registered species, got {per!r}"
        matches = get_close_matches(per, choices) if isinstance(per, str) else []
        if matches:
            message += f". Did you mean {', '.join(map(repr, matches))}?"
        raise ValueError(message)

    def _rate_structure(self, names):
        declarations = tuple(
            (name, phase_rates.carrier_token(name, self.species[name]),
             self.species[name].get('phase'), bool(self.species[name].get('_water_flow')))
            for name in names if self.species[name].get('phase') is not None
            or self.species[name].get('density') is not None
            or self.species[name].get('_water_flow'))
        exchanges = tuple((name, 'nonlocal_exchange') for name in names
                          if '_exchange_alpha' in self.species[name])
        return super()._rate_structure(names) + declarations + exchanges

    def _phase_plan(self, dcdt):
        basis = self._rate_bases()
        if not basis:
            return dcdt, {}
        tokens = {name: phase_rates.carrier_token(name, entry)
                  for name, entry in self.species.items()}
        anchors = phase_rates.phase_anchors(self.species)
        bound = {name for name, entry in self.species.items() if entry.get('_water_flow')}
        bound.update(('phase', self.species[name].get('phase')) for name in tuple(bound))
        return phase_rates.phase_plan(dcdt, basis, tokens, anchors, bound)

    def _validate_reaction_per(self, reaction):
        per = reaction.per
        if per is None:
            return
        self._validate_rate_basis(per)
        if per in phase_rates.PHASES:
            if not any(entry.get('phase') == per for entry in self.species.values()):
                raise ValueError(f"Reaction {reaction.name!r}: per={per!r} needs a species declared "
                                 f"with phase={per!r}. Pass per=<species> instead")
        elif per not in reaction.species:
            raise ValueError(f"Reaction {reaction.name!r}: per={per!r} is not in the equation. "
                             f"Use one of {', '.join(map(repr, reaction.species))}, "
                             "or per='aqueous' or 'solid'")

    def _reaction_carrier(self, name):
        species = self.species[name]
        if species.get('density') is not None:
            return 'solid mass'
        return species.get('phase') or f'theta of {name}'

    def _same_capacity(self, names):
        reference = self._capacity(self.species[names[0]])
        return all(np.array_equal(reference, self._capacity(self.species[name])) for name in names[1:])

    def _carrier_message(self, name, changed):
        groups = {}
        for species in changed:
            groups.setdefault(self._reaction_carrier(species), []).append(species)
        listed = '; '.join(f"{', '.join(members)} ({carrier})" for carrier, members in groups.items())
        declared = {entry.get('phase') for entry in self.species.values()}
        aliases = ' or '.join(repr(phase) for phase in phase_rates.PHASES if phase in declared)
        hint = f" or per={aliases}" if aliases else ''
        return (f"Reaction {name!r} changes species with different capacities: {listed}. "
                f"Pass per=<species> (one of {', '.join(map(repr, changed))}){hint} "
                "to name the volume (or solid mass) the rate is expressed per")

    def _check_reaction_carriers(self, reaction):
        if reaction.per is not None:
            return
        names = tuple(reaction.net())
        bound = tuple(name for name in names if self.species[name].get('_water_flow'))
        if bound and len(bound) != len(names):
            raise ValueError(f"Reaction {reaction.name!r} mixes ColumnWaterFlow species "
                             f"({', '.join(bound)}) with other species. A reaction with a "
                             "water-flow-bound species may change only water-flow-bound species, "
                             "and no per= conversion involves them")
        if not self._same_capacity(names):
            raise ValueError(self._carrier_message(reaction.name, names))

    def _refresh_phase_factors(self, factors=None, bindings=None):
        anchors = phase_rates.phase_anchors(self.species)
        if factors is None:
            factors = self.__dict__.get('_phase_factors', {})
            bindings = self.__dict__.get('_phase_bindings', {})
        # Certify the factors only after every in-place update succeeds.
        self.__dict__.pop('_last_phase_material', None)
        for name, (source, target) in factors.items():
            numerator = self._carrier_capacity(source, anchors)
            denominator = self._carrier_capacity(target, anchors)
            np.divide(numerator, denominator, out=bindings[name])
        self._last_phase_material = self._phase_material_signature(factors)

    def _carrier_capacity(self, token, anchors):
        kind, name = token
        if kind == 'phase':
            return self.species[anchors[name]]['theta']
        return self._capacity(self.species[name])

    def __getstate__(self):
        state = super().__getstate__()
        # SuperLU cannot be serialized. Preserve the active matrices and
        # let the rolling window repopulate its width-specific cache.
        state['species'] = DotDict({name: self._transport_pickle_state(species)
                                    for name, species in self.species.items()})
        return state

    @staticmethod
    def _transport_pickle_state(species):
        state = DotDict(species)
        state.pop('AL_lu', None)
        if '_lu_cache' in state:
            state['_lu_cache'] = OrderedDict()
        return state

    def _resolve_mobility(self, name, D, w, boundaries, int_transport, mobile):
        if mobile is None:
            transported = True if int_transport is _MISSING else int_transport
        else:
            if not isinstance(mobile, (bool, np.bool_)):
                raise ValueError(f"mobile must be True, False or None, got {mobile!r}")
            transported = bool(mobile)
            if int_transport is not _MISSING and transported != bool(int_transport):
                raise ValueError(f"mobile={transported} contradicts int_transport={not transported}")
            if not transported:
                return self._immobile_transport_fields(name, D, w, boundaries)
        return D, w, boundaries, transported

    def _validate_immobile_diffusion(self, name, D):
        if D is not _MISSING and D is not None:
            zero = _real_zero_array(D)
            if zero is None:
                raise ValueError(f"Immobile species {name!r} takes no diffusion coefficient "
                                 "(mobile=False); omit D")
            if zero.shape not in ((), (self.N,)):
                # Preserve the diffusivity shape error for an off-grid zero array.
                desolver._canonical_diffusion(zero, self.N)

    def _immobile_transport_fields(self, name, D, w, boundaries):
        self._validate_immobile_diffusion(name, D)
        if w is not None and w is not False:
            zero = _real_zero_array(w)
            if zero is None or zero.shape not in ((), (self.N,)):
                raise ValueError(f"Immobile species {name!r} takes no velocity (mobile=False); omit w")
        given = [field for field, value in zip(_BOUNDARY_FIELDS, boundaries)
                 if value is not _MISSING and value is not None]
        if given:
            raise ValueError(f"Immobile species {name!r} takes no boundary conditions "
                             f"(mobile=False); omit {', '.join(given)}")
        return 0.0, 0.0, (None, None, None, None), False

    def _transport_diffusion(self, name, D, boundaries, transported):
        missing = [field for field, value in zip(('D', *_BOUNDARY_FIELDS), (D, *boundaries))
                   if value is _MISSING]
        if missing:
            raise TypeError(f"add_species() missing required argument(s) for mobile species {name!r}: "
                            f"{', '.join(missing)}. Declare an immobile species with mobile=False")
        if not transported:
            return D
        zero = _real_zero_array(D)
        if zero is not None and zero.shape in ((), (self.N,)):
            raise ValueError(f"Diffusion coefficient must be positive and finite, got 0 for mobile "
                             f"species {name!r}. Declare an immobile species with "
                             "add_species(..., mobile=False) and omit D, w and boundary conditions")
        return desolver._canonical_diffusion(D, self.N)

    def _register_column_species(self, name, species):
        transported = species['int_transport']
        if transported:
            if self.streaming:
                self._bc_kinds(species)
                self._validate_stream_boundary_values(species['bc_top_value'], species['bc_bot_value'])
                species.update(_lu_cache=OrderedDict(), B=None)
                self._pin_setup_profile(species)
            elif self._grid is None:
                self._template_AL_AR(name, species)
            else:
                species.update(self._build_operator(name, species, species['D'], self.dt), B=None)
        self.species[name] = species
        self.profiles[name] = species['concentration'][:, 0]
        if self.streaming:
            species['concentration'][:, 1] = self.profiles[name]
        elif transported:
            try:
                self.update_matrices_due_to_bc(name, 0)
                if self._grid is not None:
                    # Publish refreshed phase factors only after validating the initial RHS.
                    self._refresh_phase_factors()
            except BaseException:
                self.species.pop(name, None)
                self.profiles.pop(name, None)
                raise
        self.dcdt[name] = _ZERO_DCDT
        self._remember_seed(name)

    def _init_boundary_budget(self, species):
        species['_boundary_history'] = tuple([0.0] * self.time.size for _ in _ZERO_BOUNDARY_BUDGET)
        species['_boundary_pending'] = list(_ZERO_BOUNDARY_BUDGET)

    def save_final_profiles(self, directory='.'):
        """Saves init conditons from profiles of all species in the
        current folder in CSV file with the name of species
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for p in self.profiles:
            np.savetxt(
                directory / f'{p}.csv',
                np.array([self.x, self.profiles[p]]).T,
                delimiter=',')

    def load_initial_conditions(self, directory='.'):
        """Loads init conditons from profiles of all species in the
        current folder in CSV file with the name of species
        """
        self._assert_setup()
        directory = Path(directory)
        for elem, species in self.species.items():
            init_values = np.loadtxt(directory / f'{elem}.csv', delimiter=',')
            init_conc = np.interp(self.x, init_values[:, 0], init_values[:, 1])
            if not self.streaming and species['int_transport'] and not species.get('_water_flow'):
                self._template_AL_AR(elem, species)
            species['init_conc'] = init_conc
            species['concentration'][:, 0] = init_conc
            self.profiles[elem] = species['concentration'][:, 0]
            if self.streaming:
                if species['int_transport']:
                    self._pin_setup_profile(species)
                species['concentration'][:, 1] = self.profiles[elem]
                self._remember_seed(elem)
            elif species['int_transport']:
                self.update_matrices_due_to_bc(elem, 0)
        if self._water_flow_acid_start is not None:
            self._water_flow_acid_start = None

    def set_water_flow(self, flow: ColumnWaterFlow | None, *, species: str | Iterable[str],
                       advection: str = 'central') -> None:
        """Couple selected aqueous species to a time-dependent water flow.

        Bind or replace a ColumnWaterFlow before stepping or after reset().
        Select all forms of any coupled acid-base component together.
        Pass None to detach the whole flow. Change any inflow_concentration
        boundaries to legacy kinds before releasing their species.
        """
        if flow is not None and self.streaming:
            raise ValueError("ColumnWaterFlow requires streaming=False")
        if self._water_flow_locked or self._flow_level > 0:
            raise RuntimeError("Reset the column before changing water flow")
        if flow is None:
            self._replace_water_flow(None, (), advection)
            return
        if not isinstance(flow, ColumnWaterFlow):
            raise TypeError("flow must be a ColumnWaterFlow or None")
        if not isinstance(advection, str) or advection not in ('central', 'upwind'):
            raise ValueError(f"advection must be 'central' or 'upwind', got {advection!r}")
        names = self._water_flow_species_names(species)
        snapshot = self._water_flow_snapshot(flow)
        self._replace_water_flow(snapshot, names, advection)

    def _water_flow_species_names(self, species):
        message = "species must be a name or an iterable of names"
        try:
            names = (species,) if isinstance(species, str) else tuple(species)
        except TypeError as error:
            raise TypeError(message) from error
        if not all(isinstance(name, str) for name in names):
            raise TypeError(message)
        if not names or len(set(names)) != len(names):
            raise ValueError("Select at least one species and list each species only once")
        for name in names:
            self._validate_water_flow_species(name)
        self._validate_water_flow_equilibria(names)
        return names

    def _validate_water_flow_species(self, name):
        species = self.species[name]
        if species.get('_transport_scheme', _DEFAULT_TRANSPORT_SCHEME) != _DEFAULT_TRANSPORT_SCHEME:
            raise ValueError(f"ColumnWaterFlow species {name!r} requires time_weight=0.5 "
                             "and advection='central'")
        if species.get('density') is not None:
            raise ValueError(f"Species {name!r} has density and cannot be bound to ColumnWaterFlow")
        if not species['int_transport']:
            raise ValueError(f"Species {name!r} has int_transport=False (immobile, mobile=False)")
        if any(map(boundary.keep_input, species.get('_bc_inputs', ()))):
            self._reject_water_flow_source(name)

    def _validate_water_flow_equilibria(self, selected):
        selected = set(selected)
        for equation in self.henry_law_equations:
            name = equation['gas']
            if name in selected:
                raise ValueError(f"Species {name!r} is a gas or sorbed partition partner")
        for component in self.acid_base_components:
            names = component['species']
            if selected.intersection(names) and (not selected.issuperset(names)
                    or not all(self.species[name]['int_transport'] for name in names)):
                raise ValueError(f"Select all transported forms of acid-base component {names!r} together. "
                                 "Every form must have int_transport=True.")

    def _water_flow_snapshot(self, flow):
        n, t = self.N, self.time.size
        shapes = dict(x=(n,), faces=(n + 1,), volume=(n,), time=(t,),
                      theta=(n, t), storage=(n, t), q=(n + 1, t - 1))
        snapshot = ColumnWaterFlow(**{key: _flow_array(flow, key, shape)
                                      for key, shape in shapes.items()})
        if not np.array_equal(snapshot.time, self.time):
            raise ValueError("flow.time must equal column.time")
        if not np.array_equal(snapshot.x, self.x):
            raise ValueError("flow.x must equal column.x")
        faces = _column_faces(self.x)
        if not (np.array_equal(snapshot.faces, faces)
                and np.array_equal(snapshot.volume, np.diff(faces))):
            raise ValueError("flow grid must match the column half-cell grid")
        if np.any(snapshot.theta <= 0) or np.any(snapshot.storage <= 0):
            raise ValueError("flow.theta and flow.storage must be positive")
        return snapshot

    def _replace_water_flow(self, flow, names, advection):
        # Stage every released species before changing either the binding or a profile.
        released = self._prepare_water_flow_release(names)
        if flow is not None:
            self._warn_water_flow_balance(flow)
        diagnosed = {}
        for name in names:
            species = self.species[name]
            kinds = desolver._water_flow_bc_kinds(species['bc_top_type'], species['bc_bot_type'])
            diagnosed[name] = self._warn_water_flow_diagnostics(name, flow, species['D'], kinds, advection)
        for name, species, profile in released:
            original = self.species[name]
            original.pop('_water_flow')
            original.pop('_advection')
            original.pop('_water_flow_diagnosed')
            original.update(species)
            self.profiles[name] = profile
            original['concentration'][:, 0] = profile
        self.water_flow, self._flow_level = flow, 0
        for name in names:
            self.species[name].update(_water_flow=True, _advection=advection, B=None,
                                      _water_flow_diagnosed={diagnosed[name]})

    def _prepare_water_flow_release(self, names):
        released = []
        if self.water_flow is None:
            return released
        for name, species in self.species.items():
            if species.get('_water_flow') and name not in names:
                legacy = DotDict(species)
                legacy.pop('_water_flow')
                legacy.pop('_advection')
                legacy.pop('_water_flow_diagnosed')
                legacy.pop('_rhs_buffer', None)
                self._template_AL_AR(name, legacy)
                profile, legacy['B'] = self._boundary_update(name, legacy, True)
                released.append((name, legacy, profile))
        return released

    def _warn_water_flow_balance(self, flow):
        max_residual = np.max(np.abs(flow.balance_residual()), initial=0.0)
        if max_residual > 1e-10 * np.max(flow.volume[:, None] * flow.storage):
            warnings.warn("Water flow does not balance storage and Darcy flux. "
                          "Uniform concentrations may change.", UserWarning, stacklevel=4)

    def _warn_water_flow_diagnostics(self, name, flow, D, kinds, advection, *, diagnosed=(), stacklevel=4):
        D = desolver._validated_diffusion(D, self.N)
        key = (kinds, advection, self._material_bytes(D), id(flow))
        if key not in diagnosed:
            detail = desolver._water_flow_diagnostics(flow, D, kinds, advection)
            if detail is not None:
                warnings.warn(f"Water-flow transport for species {name!r}: {detail}",
                              desolver.TransportStabilityWarning, stacklevel=stacklevel)
        return key

    def _boundary_span(self, start):
        return None if self.streaming else (start, float(self.time[-1]))

    def _fixed_boundary_inputs(self, name, args, start):
        span = self._boundary_span(start)
        values = args[1::2]
        try:
            return tuple(boundary.fixed(kind, boundary.parse_value(value, f"{name!r} {side}", span))
                         for side, kind, value in zip(_BOUNDARY_SIDES, args[::2], values))
        except (TypeError, ValueError):
            if self.streaming and not any(map(boundary.source_form, values)):
                # Preserve validation for legacy streaming calls with scalar inputs.
                self._validate_stream_boundary_values(*values)
            raise

    def _seed_boundary_inputs(self, name, species):
        if not species['int_transport']:
            return
        start = float(self.time[0])
        raw_args = tuple(species[key] for key in _BOUNDARY_ARGS)
        is_res = raw_args[0] == 'reservoir'
        seed_args = ('dirichlet', *raw_args[1:]) if is_res else raw_args
        inputs = self._fixed_boundary_inputs(name, seed_args, start)
        if not any(map(boundary.keep_input, inputs)):
            return
        desolver._validate_bc_combination(seed_args[0], seed_args[2])
        args, _, cache = self._boundary_levels(name, species, inputs, start, start)
        policy = species['negative_policy'] or self._negative_policy
        if policy == 'raise' and not species['allow_negative']:
            values = self._dirichlet_values(*args)
            self._check_negative('input', 0, {name: values}, {name: species['concentration'][:, 0]},
                                 species={name: species})
        if is_res:
            species.update(bc_bot_type=args[2], bc_bot_value=args[3])
            self._store_boundary_inputs(species, (None, inputs[1]), (None, cache[1]))
        else:
            species.update(zip(_BOUNDARY_ARGS, args))
            self._store_boundary_inputs(species, inputs, cache)

    @staticmethod
    def _reject_water_flow_source(name):
        raise ValueError(f"Time-dependent boundary values are not supported for ColumnWaterFlow species ({name!r})")

    @staticmethod
    def _store_boundary_inputs(species, inputs, cache, *, pending=False):
        if not pending:
            inputs = tuple(map(boundary.keep_input, inputs))
        if any(inputs):
            species.update(_bc_inputs=inputs, _bc_cache=cache)
        else:
            species.pop('_bc_inputs', None)
            species.pop('_bc_cache', None)

    @staticmethod
    def _boundary_levels(name, species, inputs, t0, t1, cache=_EMPTY_BOUNDARY):
        args, ends, evaluated = [], [], []
        for index, (side, entries, cached) in enumerate(zip(_BOUNDARY_SIDES, inputs, cache)):
            if entries is None:
                kind, value = (species[key] for key in _BOUNDARY_ARGS[2 * index:2 * index + 2])
                end = record = None
            else:
                entry = boundary.in_force(entries, t0, t1)
                kind = _lower_bc_type(entry.kind)
                value, end, record = boundary.levels(entry, f"{name!r} {side}", t0, t1, cached)
            args.extend((kind, value))
            ends.append(end)
            evaluated.append(record)
        return tuple(args), tuple(ends), tuple(evaluated)

    @staticmethod
    def _boundary_input_kinds(species, inputs):
        for key, entries in zip(_BOUNDARY_ARGS[::2], inputs):
            if entries:
                yield dict.fromkeys(str(entry.kind).lower() for entry in entries)
            else:
                kind = species[key]
                yield ('dirichlet',) if kind == 'reservoir' else (kind,)

    def _validate_boundary_inputs(self, name, species, inputs):
        if species.get('_water_flow') and any(map(boundary.keep_input, inputs)):
            self._reject_water_flow_source(name)
        parser = desolver._water_flow_bc_kinds if species.get('_water_flow') else desolver._validate_bc_combination
        for top, bottom in product(*self._boundary_input_kinds(species, inputs)):
            parser(top, bottom)

    def _commit_standard_boundary(self, species, state, top, bottom, start):
        inputs, cache = self._replace_boundary_inputs(species, state, (top, bottom), start)
        self._validate_boundary_inputs(species, state, inputs)
        if self.streaming and self._stream_started:
            if top is not None and '_reservoir' in state:
                self._clear_reservoir_fields(state)
            self._store_boundary_inputs(state, inputs, cache, pending=True)
            return
        args, _, cache = self._boundary_levels(species, state, inputs, start, start, cache)
        self._change_boundary_at_index(species, 0, args, False)
        if top is not None and '_reservoir' in state:
            self._clear_reservoir_fields(state)
        self._store_boundary_inputs(state, inputs, cache)

    def set_boundary(self, species, *, top=None, bottom=None) -> None:
        """Set a side with a boundary object, value, (kind, value), or schedule.

        Fixed, Flux, TotalFlux and NoFlux set the kind and value together.
        A schedule is a list of (start, kind, value) entries.
        Values may be numbers, callables of model time, or (times, values)
        interpolation tables. None preserves the side. A schedule uses the
        entry at the step end, with a switch at that end applied from the
        next step. Dirichlet re-pins use the start value before transport
        and the end value after transport. Fluxes use the trapezoidal mean.

        In history mode this is a setup call at time[0]. In streaming mode
        subsequent updates apply with the next step. Changes to values
        reuse the transport factorization.
        """
        state = self.species[species]
        if state.get('_immobile_declared'):
            raise ValueError(f"Species {species!r} is immobile (mobile=False) and takes no boundary conditions")
        if not state['int_transport']:
            raise ValueError(f"Species {species!r} is not transported (int_transport=False)")
        if top is None and bottom is None:
            return
        if isinstance(bottom, boundary.Reservoir):
            raise ValueError("Reservoir is supported only on the top boundary")
        start = self.current_time if self.streaming else float(self.time[0])
        if self._is_reservoir_update(state, top):
            self._apply_set_reservoir(species, state, top, bottom, start)
            return
        if self._is_reservoir_bottom_only(state, top):
            bot_plan = self._prepare_reservoir_bottom(species, state, bottom, start)
            self._commit_reservoir_bottom(species, state, *bot_plan)
            return
        self._commit_standard_boundary(species, state, top, bottom, start)

    @staticmethod
    def _is_reservoir_update(state, top):
        if isinstance(top, boundary.Reservoir):
            return True
        return top is not None and boundary._real(top) and '_reservoir' in state

    @staticmethod
    def _is_reservoir_bottom_only(state, top):
        return top is None and '_reservoir' in state

    @staticmethod
    def _clear_reservoir_fields(state):
        state.pop('_reservoir', None)
        state.pop('_reservoir_pending', None)
        state.pop('_reservoir_seed_pending', None)
        state.pop('_bc_kinds', None)

    def _apply_set_reservoir(self, species, state, top, bottom, start):
        res = (top if isinstance(top, boundary.Reservoir)
               else replace(state['_reservoir'], conc=boundary._finite_real(top, 'conc')))
        self._validate_reservoir_species(species, state, res)
        bot_plan = (self._prepare_reservoir_bottom(species, state, bottom, start)
                    if bottom is not None else None)
        state['bc_top_type'] = 'reservoir'
        state['_reservoir'] = replace(res, conc=None)
        state['_reservoir_pending'] = res.conc
        state.pop('_bc_kinds', None)
        state.pop('_bc_end', None)
        if not self._stream_started:
            state['_reservoir_seed_pending'] = res.conc
            state['bc_top_value'] = (float(self.profiles[species][0]) if res.conc is None
                                     else float(res.conc))
        old_in = state.get('_bc_inputs', _EMPTY_BOUNDARY)
        old_ca = state.get('_bc_cache', _EMPTY_BOUNDARY)
        self._store_boundary_inputs(state, (None, old_in[1]), (None, old_ca[1]), pending=self._stream_started)
        if bot_plan is not None:
            self._commit_reservoir_bottom(species, state, *bot_plan)

    def _prepare_reservoir_bottom(self, species, state, bottom, start):
        inputs, cache = self._replace_boundary_inputs(species, state, (None, bottom), start)
        self._validate_boundary_inputs(species, state, inputs)
        if self.streaming and self._stream_started:
            return inputs, cache, None
        args, _, cache = self._boundary_levels(species, state, (None, inputs[1]), start, start, (None, cache[1]))
        self._validate_stream_boundary_values(args[3])
        self._check_boundary_negative(species, 0, 'flux', 0.0, args[2], args[3])
        return inputs, cache, args

    def _commit_reservoir_bottom(self, species, state, inputs, cache, args):
        if args is None:
            self._store_boundary_inputs(state, (None, inputs[1]), (None, cache[1]), pending=True)
            return
        state.update(bc_bot_type=args[2], bc_bot_value=args[3])
        state.pop('_bc_kinds', None)
        self._pin_setup_profile(state)
        self.profiles[species] = state['concentration'][:, 0]
        state['concentration'][:, 1] = self.profiles[species]
        seed = self._stream_seeds[species].copy()
        self._pin_setup_profile(state, seed)
        self._stream_seeds[species] = seed
        self._store_boundary_inputs(state, (None, inputs[1]), (None, cache[1]))

    def _replace_boundary_inputs(self, name, species, specs, start):
        inputs = list(species.get('_bc_inputs', _EMPTY_BOUNDARY))
        cache = list(species.get('_bc_cache', _EMPTY_BOUNDARY))
        span = self._boundary_span(start)
        for index, (side, spec, key) in enumerate(zip(_BOUNDARY_SIDES, specs, _BOUNDARY_ARGS[::2])):
            if spec is not None:
                old = inputs[index]
                kind = old[0].kind if boundary.is_fixed(old) else species[key]
                inputs[index] = boundary.parse_side(spec, kind, f"{name!r} {side}", start, span)
                cache[index] = None
        return tuple(inputs), tuple(cache)

    def change_boundary_conditions(self, element, i, bc_top_value, bc_top_type,
                                   bc_bot_value, bc_bot_type, *, verbose=False):
        """Set boundary values and rebuild matrices if a boundary kind changes.

        In streaming mode, direct edits to theta, density, D, w and boundary
        conditions take effect automatically at the next step().
        In history mode, call template_AL_AR(element) and update_matrices_due_to_bc(
        element, i) after editing theta, density, D or w for a transported species.
        Call before integrate_one_timestep(i) to record a Dirichlet re-pin
        in the boundary flux for step i. Set verbose=True to print changes.
        A callable or (times, values) table is attached at the start time
        of step i, or at time[0] for i=0. A number detaches that side's source.
        Species declared with mobile=False have no boundary conditions.
        """
        species = self.species[element]
        if species.get('_immobile_declared'):
            raise ValueError(f"Species {element!r} is immobile (mobile=False) and takes no boundary conditions")
        args = (_lower_bc_type(bc_top_type), bc_top_value, _lower_bc_type(bc_bot_type), bc_bot_value)
        if args[0] == 'reservoir' or args[2] == 'reservoir':
            raise ValueError(
                "Legacy bc_top_type='reservoir' is not supported; use "
                "set_boundary(..., top=Reservoir(height=..., conc=..., source=...))")
        water_flow = species.get('_water_flow')
        if water_flow and any(map(boundary.source_form, args[1::2])):
            self._reject_water_flow_source(element)
        if water_flow or not species['int_transport']:
            self._change_boundary_at_index(element, i, args, verbose)
            return
        start = self.current_time if self.streaming else float(self.time[max(0, i - 1)])
        inputs = self._fixed_boundary_inputs(element, args, start)
        self._validate_boundary_inputs(element, species, inputs)
        args, _, cache = self._boundary_levels(element, species, inputs, start, start)
        self._change_boundary_at_index(element, i, args, verbose)
        self._clear_reservoir_fields(species)
        self._store_boundary_inputs(species, inputs, cache)

    def _change_boundary_at_index(self, element, i, args, verbose):
        if self.streaming:
            self._change_streaming_boundary(element, i, *args)
        else:
            self._change_history_boundary(element, i, *args, verbose)

    def _change_history_boundary(self, element, i, top_type, bc_top_value, bot_type, bc_bot_value, verbose):
        species = self.species[element]
        self._check_boundary_negative(element, i, top_type, bc_top_value, bot_type, bc_bot_value)
        if species.get('_water_flow'):
            self._change_water_flow_boundary(
                element, i, bc_top_value, top_type, bc_bot_value, bot_type, verbose)
            return
        transported = species['int_transport']
        rebuild = False
        if transported:
            new_kinds = desolver._validate_bc_combination(top_type, bot_type)
            rebuild = self._needs_transport_matrix(species, new_kinds)
        if not rebuild and not self._boundary_values_changed(
                species, top_type, bc_top_value, bot_type, bc_bot_value):
            return
        if verbose:
            print(f"Boundary conditions changed for {element} at time {self.time[i]}")
        updated = dict(species, bc_top_type=top_type, bc_top_value=bc_top_value,
                       bc_bot_type=bot_type, bc_bot_value=bc_bot_value)
        if rebuild:
            self._template_AL_AR(element, updated)
        if transported:
            self._apply_transport_boundary_change(element, i, updated)
        species.update(updated)

    def _change_streaming_boundary(self, name, i, top, top_value, bottom, bottom_value):
        next_index = self.step_index + 1
        setup = i == 0 and not self._stream_started
        if not (setup or i is None or i == next_index):
            raise ValueError("streaming boundary index must be None, 0 during setup, "
                             f"or the next step index {next_index}")
        species = self.species[name]
        if species['int_transport']:
            desolver._validate_bc_combination(top, bottom)
            self._validate_stream_boundary_values(top_value, bottom_value)
        self._check_boundary_negative(name, 0 if setup else 1, top, top_value, bottom, bottom_value)
        species.update(bc_top_type=top, bc_top_value=top_value,
                       bc_bot_type=bottom, bc_bot_value=bottom_value)
        if setup and species['int_transport']:
            self._pin_setup_profile(species)
            self.profiles[name] = species['concentration'][:, 0]
            species['concentration'][:, 1] = self.profiles[name]
            seed = self._stream_seeds[name].copy()
            self._pin_setup_profile(species, seed)
            self._stream_seeds[name] = seed

    @staticmethod
    def _validate_stream_boundary_values(*values):
        for value in values:
            try:
                valid = np.ndim(value) == 0 and np.isrealobj(value) and np.isfinite(value)
            except TypeError:
                valid = False
            if not valid:
                raise ValueError(f"streaming boundary value must be finite and real, got {value!r}")

    def _pin_setup_profile(self, species, profile=None):
        if profile is None:
            profile = species['concentration'][:, 0]
        top, bottom = self._bc_kinds(species)
        if species.get('bc_top_type') == 'reservoir':
            if bottom is _DIRICHLET:
                profile[-1] = species['bc_bot_value']
            return
        if self._grid is None:
            desolver._apply_boundary_values(
                None, profile, top, species['bc_top_value'],
                bottom, species['bc_bot_value'],
                self._capacity(species), species['D'], self.dt, self.dx, rhs=False)
        else:
            _column_transport.apply_boundary_values(
                self._grid, None, profile, (top, bottom),
                (species['bc_top_value'], species['bc_bot_value']),
                self._capacity(species), self.dt, rhs=False)

    def _check_boundary_negative(self, name, i, top_type, top, bottom_type, bottom):
        species = self.species[name]
        policy = species['negative_policy'] or self._negative_policy
        if policy == 'raise' and not species.get('allow_negative') and not species.get('_signed_state'):
            values = self._dirichlet_values(top_type, top, bottom_type, bottom)
            self._check_negative('input', i, {name: values}, self.profiles)

    def _dirichlet_values(self, top_type, top, bottom_type, bottom):
        values = np.full(self.N, np.nan)
        for node, kind, value in ((0, top_type, top), (-1, bottom_type, bottom)):
            if desolver._BC_ALIASES.get(str(kind).lower()) is _DIRICHLET:
                values[node] = value
        return values

    def _check_initial_negative(self):
        rows = {}
        for name, policy in self._negative_policies().items():
            if policy == 'raise':
                species = self.species[name]
                values = self._dirichlet_values(
                    species['bc_top_type'], species['bc_top_value'],
                    species['bc_bot_type'], species['bc_bot_value'])
                rows[name] = np.fmin(species['concentration'][:, 0], values)
        self._check_negative('input', 0, rows)

    def _negative_node_location(self, node):
        return f" (x = {self.x[node]:.6g})"

    @staticmethod
    def _boundary_values_changed(species, top_type, top_value, bottom_type, bottom_value):
        return (species['bc_top_type'] != top_type or species['bc_top_value'] != top_value
                or species['bc_bot_type'] != bottom_type or species['bc_bot_value'] != bottom_value)

    def _change_water_flow_boundary(self, element, i, top_value, top_type,
                                    bottom_value, bottom_type, verbose):
        species = self.species[element]
        kinds = desolver._water_flow_bc_kinds(top_type, bottom_type)
        values = (top_type, top_value, bottom_type, bottom_value)
        keys = ('bc_top_type', 'bc_top_value', 'bc_bot_type', 'bc_bot_value')
        if not self._boundary_values_changed(species, *values):
            return
        diagnosed = species['_water_flow_diagnosed']
        key = self._warn_water_flow_diagnostics(
            element, self.water_flow, species['D'], kinds, species['_advection'], diagnosed=diagnosed)
        if verbose:
            print(f"Boundary conditions changed for {element} at time {self.time[i]}")
        updated = dict(species, **dict(zip(keys, values)))
        if not self._is_equilibrium_species(element):
            self._apply_transport_boundary_change(element, i, updated)
        species.update(updated, B=None)
        diagnosed.add(key)

    def _apply_transport_boundary_change(self, element, i, species, *, first=None):
        first = i == 1 if first is None else first
        initial_acid_base = first and any(
            element in component['species'] for component in self.acid_base_components)
        if initial_acid_base or (self.splitting == 'strang' and self._is_equilibrium_species(element)):
            # Transport accounts for the pin from the equilibrated profile.
            _, species['B'] = self._boundary_update(
                element, species, not (self._defer_transport_rhs or self.streaming))
            return
        history = species['concentration'][:, i]
        profile, species['B'] = self._boundary_update(
            element, species, not (self._defer_transport_rhs or self.streaming), pin_step=i)
        self.profiles[element] = profile
        history[:] = profile

    def _needs_transport_matrix(self, species, new_kinds):
        if 'AL_lu' not in species:
            return True
        try:
            current_kinds = self._bc_kinds(species)
        except desolver.InvalidBoundaryConditionError:
            # A directly assigned invalid kind can be repaired here.
            return True
        # A direct edit to a boundary string refreshes the parser cache only.
        return new_kinds != species.get('_matrix_bc_kinds', current_kinds)

    def template_AL_AR(self, element):
        """Refresh phase factors and rebuild any transport matrices for a species."""
        species = self.species[element]
        if species.get('_immobile_declared'):
            self._refresh_phase_factors()
            return
        if species.get('_water_flow'):
            diagnosed = species['_water_flow_diagnosed']
            key = self._warn_water_flow_diagnostics(
                element, self.water_flow, species['D'], self._bc_kinds(species), species['_advection'],
                diagnosed=diagnosed, stacklevel=3)
            species['B'] = None
            diagnosed.add(key)
            return
        if self.streaming:
            self._refresh_phase_factors()
            self._retire_transport_cache(species)
        else:
            self._template_AL_AR(element, species)

    def _template_AL_AR(self, element, species):
        self._refresh_phase_factors()
        species.update(self._build_operator(element, species, species['D'], self.dt), B=None)

    def _transport_stencil(self, species, D, width, capacity, kinds):
        w = species['w']
        top_type = 'dirichlet' if species['bc_top_type'] == 'reservoir' else species['bc_top_type']
        arguments = (capacity, D, w, top_type, species['bc_bot_type'], width, self.dx)
        exchange, number = self._operator_exchange(species, capacity, kinds, width)
        lam, advection = species.get('_transport_scheme', _DEFAULT_TRANSPORT_SCHEME)
        AL, AR, beta = desolver._assemble_operator(
            *arguments, self.N, exchange=exchange, lam=lam, advection=advection)
        diagnostics = desolver.transport_diagnostics(
            AL, AR, *arguments, exchange_number=number, time_weight=lam, advection=advection)
        return AL, AR, beta, exchange, diagnostics

    def _explicit_transport_stencil(self, species, D, width, capacity, kinds):
        grid = self._grid
        exchange, number = self._operator_exchange(species, capacity, kinds, width)
        lam, advection = species.get('_transport_scheme', _DEFAULT_TRANSPORT_SCHEME)
        rates = _column_transport.face_rates(grid, capacity, D, species['w'], kinds, width)
        AL, AR, beta, L, R = _column_transport.assemble(
            grid, capacity, rates, kinds, width, exchange, lam, advection)
        diag = _column_transport.diagnostics(
            grid, AL, AR, capacity, rates, kinds, width, beta, number, lam, advection)
        return AL, AR, beta, exchange, L, R, diag, rates

    def _build_operator(self, name, species, D, width):
        capacity, w = self._capacity(species), species['w']
        top, bottom = kinds = self._bc_kinds(species)
        if self._grid is None:
            AL, AR, beta, exchange, diagnostics = self._transport_stencil(
                species, D, width, capacity, kinds)
            advice = self._transport_dx_advice(diagnostics)
        else:
            AL, AR, beta, exchange, L, R, diagnostics, rates = self._explicit_transport_stencil(
                species, D, width, capacity, kinds)
            advice = self._explicit_dx_advice(diagnostics, rates)
        lam, advection = diagnostics.time_weight, diagnostics.advection
        desolver._warn_if_unstable(
            diagnostics, species=name, stacklevel=_reaction_warning_stacklevel() + 1, advice=advice)
        lu = desolver.factorize_transport_matrix(AL)
        if self._grid is None:
            coefs = desolver._boundary_budget_coefficients(capacity, D, w, self.dx, exchange=exchange, beta=beta)
        else:
            coefs = _column_transport.budget_coefficients(self._grid, capacity, rates.q, L, R, exchange)
        window = desolver._prepare_boundary_budget(
            coefs, top is _DIRICHLET, bottom is _DIRICHLET, float(width), self.N == 2, lam)
        return dict(AL=AL, AR=AR, AL_lu=lu, _matrix_bc_kinds=kinds, _exchange=exchange,
                    _budget_coefs=coefs, _budget_window=window,
                    _scheme=(lam, advection), _upwind_mask=beta)

    def _transport_dx_advice(self, diagnostics):
        peclet = max(diagnostics.peclet, *diagnostics.boundary_peclet)
        if diagnostics.anti_diffusive or (
                diagnostics.advection == 'central' and peclet > desolver._PECLET_LIMIT):
            dx_max = self.dx * 2 / peclet
            return f" Suggested dx <= {dx_max:.4g} (current dx = {self.dx:.6g}), or advection='auto'."
        return None

    def _explicit_dx_advice(self, diagnostics, rates):
        peclet = max(diagnostics.peclet, *diagnostics.boundary_peclet)
        if diagnostics.anti_diffusive or (
                diagnostics.advection == 'central' and peclet > desolver._PECLET_LIMIT):
            return _column_transport.spacing_advice(self._grid, rates)
        return None

    def _check_spacing_range(self):
        if self._grid is not None:
            h = self._grid.h
            return float(h.min()), float(h.max())
        return None

    def _transport_check_items(self, dt):
        self._validate_all_reservoirs()
        if self.coupling == 'monolithic':
            yield CheckItem(None, 'coupling', np.nan, np.nan, 'info', None, None, None,
                            note="coupling='monolithic': splitting and time_weight are not used")
        if self._grid is not None:
            ratio = self._grid.stretch_ratio()
            yield CheckItem(None, 'stretch_ratio', ratio, 2.0, 'accuracy', ratio <= 2, None, None)
        for name, species in self.species.items():
            if not species.get('int_transport'):
                continue
            res = species.get('_reservoir')
            if res is not None:
                yield CheckItem(name, 'reservoir', res.height, np.nan, 'info', None, None, None,
                                note=f"top reservoir H={res.height:g}, source={res.source:g}")
            if species.get('_water_flow'):
                yield self._water_flow_check_item(name, species)
            elif self._grid is None:
                yield from self._species_transport_check(name, species, dt)
            else:
                yield from self._explicit_species_transport_check(name, species, dt)

    def _water_flow_check_item(self, name, species):
        try:
            note = desolver._water_flow_diagnostics(
                self.water_flow, species['D'], self._bc_kinds(species, cache=False), species['_advection'])
            return CheckItem(name, 'water_flow', np.nan, np.nan, 'stability',
                             note is None, None, None, note=note or '')
        except Exception as error:
            return CheckItem(name, 'water_flow', np.nan, np.nan, 'stability',
                             None, None, None, note=f'{type(error).__name__}: {error}')

    def _explicit_check_values(self, species, dt):
        capacity = self._capacity(species)
        kinds = self._bc_kinds(species, cache=False)
        *_, diag, rates = self._explicit_transport_stencil(species, species['D'], dt, capacity, kinds)
        peclet = max(diag.peclet, *diag.boundary_peclet)
        cap = float(_column_transport.spacing_caps(rates).min())
        diffusion = _column_transport.diffusion_number(self._grid, capacity, rates.diffusion, dt)
        return peclet, cap, diag.courant, diffusion, diag.exchange_number

    def _transport_check_scheme(self, species):
        lam, advection = species.get('_transport_scheme', _DEFAULT_TRANSPORT_SCHEME)
        return (1.0 if self.coupling == 'monolithic' else lam), advection

    def _explicit_species_transport_check(self, name, species, dt):
        lam, advection = self._transport_check_scheme(species)
        pe_kind = 'stability' if advection == 'central' else 'accuracy'
        diffusion_limit = inf if lam == 1 else 1 / (2 * (1 - lam))
        exchange_limit = inf if lam == 1 else 1 / (1 - lam)
        note = ''
        try:
            peclet, cap, courant, diffusion, exchange = self._explicit_check_values(species, dt)
        except Exception as error:
            note = f'{type(error).__name__}: {error}'
            peclet = courant = diffusion = exchange = np.nan
            cap = inf
        yield CheckItem(name, 'peclet', peclet, 2.0, pe_kind,
                        None if note else peclet <= desolver._PECLET_LIMIT,
                        cap if isfinite(cap) else None, None, note=note)
        yield self._explicit_step_limit(name, dt, 'courant', courant, 1.0, 'accuracy', note)
        yield self._explicit_step_limit(name, dt, 'diffusion_number', diffusion, diffusion_limit, 'accuracy', note)
        if '_exchange_alpha' in species:
            yield self._explicit_step_limit(name, dt, 'exchange_number', exchange, exchange_limit, 'stability', note)

    @staticmethod
    def _explicit_step_limit(name, dt, quantity, value, limit, kind, note):
        maximum = dt * limit / value if value > 0 and isfinite(limit) else None
        return CheckItem(name, quantity, value, limit, kind,
                         None if note else value <= limit, None, maximum, note=note)

    def _species_transport_check(self, name, species, dt):
        lam, advection = self._transport_check_scheme(species)
        pe_kind = 'stability' if advection == 'central' else 'accuracy'
        diffusion_limit = inf if lam == 1 else 1 / (2 * (1 - lam))
        exchange_limit = inf if lam == 1 else 1 / (1 - lam)
        has_exchange = '_exchange_alpha' in species
        try:
            *_, diag = self._transport_stencil(
                species, species['D'], dt, self._capacity(species), self._bc_kinds(species, cache=False))
            peclet = max(diag.peclet, *diag.boundary_peclet)
            pe_item = CheckItem(name, 'peclet', peclet, 2.0, pe_kind,
                                peclet <= desolver._PECLET_LIMIT,
                                self.dx * 2 / peclet if peclet > 0 else None, None)
            number, note = diag.exchange_number, ''
        except Exception as error:
            number, note = np.nan, f'{type(error).__name__}: {error}'
            pe_item = CheckItem(name, 'peclet', np.nan, 2.0, pe_kind, None, None, None, note=note)
        yield pe_item
        yield self._transport_accuracy_item(name, species, dt, 'courant', 1.0, self.dx)
        yield self._transport_accuracy_item(
            name, species, dt, 'diffusion_number', diffusion_limit, self.dx ** 2)
        if has_exchange:
            max_dt = exchange_limit * dt / number if number > 0 and lam < 1 else None
            yield CheckItem(name, 'exchange_number', number, exchange_limit, 'stability',
                            None if note else number <= exchange_limit, None, max_dt, note=note)

    @staticmethod
    def _transport_accuracy_item(name, species, dt, quantity, limit, spacing):
        try:
            coefficient = species['D'] if quantity == 'diffusion_number' else np.abs(species['w'])
            maximum = float(np.max(coefficient))
            value = maximum * dt / spacing
            max_dt = spacing * limit / maximum if maximum > 0 and isfinite(limit) else None
            return CheckItem(name, quantity, value, limit, 'accuracy', value <= limit, None, max_dt)
        except Exception as error:
            return CheckItem(name, quantity, np.nan, limit, 'accuracy',
                             None, None, None, note=f'{type(error).__name__}: {error}')

    @staticmethod
    def _operator_exchange(species, capacity, kinds, width):
        alpha = species.get('_exchange_alpha')
        if alpha is None or not np.any(alpha):
            return None, 0.0
        top, bottom = kinds
        active = slice(int(top is _DIRICHLET), alpha.size - int(bottom is _DIRICHLET))
        exchange = np.zeros_like(alpha)
        exchange[active] = capacity[active] * alpha[active]
        return exchange, float(np.max(alpha[active], initial=0.0) * width)

    def _parse_exchange_c0(self, species, entry, c0, start):
        if isinstance(c0, str) and c0 == 'top':
            return None
        if '_reservoir' in entry:
            raise ValueError(f"Reservoir species {species!r} requires nonlocal exchange with c0='top'")
        value = boundary.parse_value(c0, f"{species!r} c0", self._boundary_span(start))
        return boundary.Entry(-np.inf, None, value)

    def add_nonlocal_exchange(self, species, alpha, *, c0='top') -> None:
        """Register or replace implicit pore-water exchange for a transported solute.

        Alpha is a finite nonnegative rate (inverse model time), scalar or
        one value per node. Zero disables exchange. The reference c0 may be
        the top Dirichlet value, a number, a callable, or a time-value table.
        """
        entry = self.species[species]
        self._validate_exchange_species(species, entry)
        alpha = self._exchange_alpha(alpha)
        start = self.current_time if self.streaming else float(self.time[0])
        source = self._parse_exchange_c0(species, entry, c0, start)
        if self.streaming:
            entry.update(_exchange_alpha=alpha, _exchange_c0=source)
            return
        active = np.any(alpha)
        levels = self._exchange_levels(species, source, start, start) if active else None
        candidate = dict(entry, _exchange_alpha=alpha, _exchange_c0=source,
                         _exchange_levels=levels, _rhs_buffer=np.empty(self.N))
        old_alpha = entry.get('_exchange_alpha')
        changed = active if old_alpha is None else not np.array_equal(old_alpha, alpha)
        if changed:
            candidate.update(self._build_operator(species, candidate, candidate['D'], self.dt))
        _, candidate['B'] = self._boundary_update(species, candidate, True)
        entry.update(candidate)

    def _exchange_alpha(self, alpha):
        message = f"alpha must be a finite non-negative scalar or a length-N array (N={self.N})"
        try:
            values = np.asarray(alpha)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(message) from None
        real = values.dtype.kind in 'iuf' or (values.ndim == 0 and boundary._real(values))
        if not real or values.shape not in ((), (self.N,)) or np.any(values < 0):
            raise ValueError(message)
        try:
            with np.errstate(over='ignore', under='ignore'):
                array = np.broadcast_to(values, (self.N,)).astype(np.float64, copy=True)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(message) from None
        if not np.isfinite(array).all():
            raise ValueError(message)
        array.flags.writeable = False
        return array

    def _validate_exchange_species(self, name, species):
        if not species['int_transport']:
            raise ValueError(f"Nonlocal exchange needs a transported pore-water species; "
                             f"{name!r} is immobile (mobile=False)")
        phase = species.get('phase')
        if phase == 'solid':
            raise ValueError(f"Nonlocal exchange applies to pore-water solutes; {name!r} has phase='solid'")
        if any(eq['gas'] == name for eq in self.henry_law_equations):
            raise ValueError(f"Nonlocal exchange applies to pore-water solutes; "
                             f"{name!r} is the gas or sorbed side of a partition equilibrium")
        if phase is None and any(sp.get('phase') is not None for sp in self.species.values()):
            raise ValueError(f"Species {name!r} has no phase; in a model with declared phases only "
                             "phase='aqueous' species exchange pore water. "
                             "Declare add_species(..., phase='aqueous')")
        if species.get('_water_flow'):
            raise ValueError(f"Nonlocal exchange is not supported for ColumnWaterFlow species ({name!r})")

    @staticmethod
    def _exchange_levels(name, source, t0, t1):
        if source is None:
            return None
        start, end, _ = boundary.levels(source, f"{name!r} c0", t0, t1, None)
        return start, end

    def _exchange_mean(self, species, end, lam):
        levels = species.get('_exchange_levels')
        if levels is None:
            levels = species['bc_top_value'], None if end is None else end[0]
        return float(desolver._flux_time_mean(*levels, False, lam))

    def update_diffusion(self, species, D) -> None:
        """Replace effective diffusivity without changing concentrations or budgets."""
        entry = self.species[species]
        if not entry['int_transport']:
            raise ValueError(f"Species {species!r} has int_transport=False (immobile, mobile=False)")
        D = desolver._canonical_diffusion(D, self.N)
        if self.streaming:
            entry['D'] = D
            self._retire_transport_cache(entry)
            return
        if entry.get('_water_flow'):
            key = self._warn_water_flow_diagnostics(
                species, self.water_flow, D, self._bc_kinds(entry), entry['_advection'])
            entry.update(D=D, B=None, _water_flow_diagnosed={key})
            return
        candidate = dict(entry, D=D, _rhs_buffer=np.empty(self.N))
        self._template_AL_AR(species, candidate)
        _, candidate['B'] = self._boundary_update(species, candidate, True)
        entry.update(candidate)

    @staticmethod
    def _material_bytes(value):
        array = np.asarray(value)
        return array.dtype.str, array.shape, array.tobytes()

    def _retire_transport_cache(self, species):
        species['_lu_cache'].clear()
        species.pop('_material_signature', None)
        species['B'] = None

    def _transport_key_extra(self, species):
        return species.get('_transport_scheme', _DEFAULT_TRANSPORT_SCHEME)

    def _select_operator(self, name, species, width):
        signature = (self._material_bytes(self._capacity(species)), self._material_bytes(species['w']),
                     self._material_bytes(species['D']),
                     self.dx if self._grid is None else self._grid.key)
        if '_exchange_alpha' in species:
            signature += (self._material_bytes(species['_exchange_alpha']),)
        cache = species['_lu_cache']
        same_material = signature == species.get('_material_signature')
        key = (float(width), *self._bc_kinds(species)) + self._transport_key_extra(species)
        entry = cache.get(key) if same_material else None
        if entry is None:
            entry = self._build_operator(name, species, species['D'], width)
            if not same_material:
                cache.clear()
                species['_material_signature'] = signature
            cache[key] = entry
            if len(cache) > self._TRANSPORT_CACHE_SIZE:
                cache.popitem(last=False)
        else:
            cache.move_to_end(key)
        species.update(entry, B=None)

    def _phase_material_signature(self, factors):
        unphased = {name for pair in factors.values() for kind, name in pair if kind == 'species'}
        return tuple(self._phase_material_entry(name, species)
                     for name, species in self.species.items()
                     if species.get('phase') is not None or name in unphased)

    def _phase_material_entry(self, name, species):
        theta = self._material_bytes(species['theta'])
        density = species.get('density')
        return name, theta, self._material_bytes(self._capacity(species)) if density is not None else None

    def _prepare_monolithic_transport(self, transported):
        self._validate_monolithic_step_boundaries()
        self._monolithic_res_step = {}
        for species in self.species.values():
            species.pop('_bc_end', None)
        volumes = (desolver._control_volume_weights(self.N, self.dx)
                   if self._grid is None else self.control_volumes)
        for name, species in transported:
            self._apply_monolithic_due_pins(name, species, volumes)

    def _prepare_stream_transport(self, width, first):
        reactions = self.__dict__.get('_reactions')
        if reactions:
            self._validate_reactions()
        signature = self._phase_material_signature(self.__dict__.get('_phase_factors', {}))
        if signature != self.__dict__.get('_last_phase_material', ()):
            self._refresh_phase_factors()
        transported = [(name, sp) for name, sp in self.species.items() if sp['int_transport']]
        if self.coupling == 'monolithic':
            self._prepare_monolithic_transport(transported)
            return
        for name, species in transported:
            self._select_operator(name, species, width)
        for name, species in transported:
            self._apply_due_pins(name, species, first)

    def _equilibrate_reservoir(self, name, species, volumes):
        res = species['_reservoir']
        c0_pending = species.get('_reservoir_pending')
        profile = self.profiles[name]
        c0_old = float(profile[0])
        if c0_pending is not None:
            self._check_boundary_negative(name, 1, 'dirichlet', c0_pending, 'flux', 0.0)
            m0 = float(volumes[0] * self._capacity(species)[0])
            H = res.height
            delta_bw = m0 * (c0_old - c0_pending) / (H + m0)
            c_eq = c0_pending + delta_bw
            updated = profile.copy()
            updated[0] = c_eq
            self.profiles[name] = updated
            species['concentration'][:, 1] = updated
            species['_boundary_pending'][0] += H * delta_bw
            species['_reservoir_pending'] = None
        else:
            delta_bw = 0.0
            c_eq = c0_old
        species['bc_top_value'] = c_eq
        self._monolithic_res_step[name] = delta_bw

    def _resolve_monolithic_pin_kinds(self, name, species, volumes):
        top, bottom = self._bc_kinds(species)
        if species.get('bc_top_type') == 'reservoir':
            self._equilibrate_reservoir(name, species, volumes)
            top = None
        return top, bottom

    def _apply_monolithic_due_pins(self, name, species, volumes):
        top, bottom = self._resolve_monolithic_pin_kinds(name, species, volumes)
        profile = self.profiles[name]
        top_val, bot_val = species['bc_top_value'], species['bc_bot_value']
        if top is _DIRICHLET or bottom is _DIRICHLET:
            self._check_boundary_negative(name, 1, 'flux' if top is None else top.value, top_val, bottom.value, bot_val)
        pin_top = top is _DIRICHLET and profile[0] != top_val
        pin_bot = bottom is _DIRICHLET and profile[-1] != bot_val
        if not (pin_top or pin_bot):
            return
        cap = self._capacity(species)
        updated = profile.copy()
        pending = species['_boundary_pending']
        if pin_top:
            pending[0] -= float(volumes[0] * cap[0]) * (top_val - float(updated[0]))
            updated[0] = top_val
        if pin_bot:
            pending[2] -= float(volumes[-1] * cap[-1]) * (bot_val - float(updated[-1]))
            updated[-1] = bot_val
        self.profiles[name] = updated
        species['concentration'][:, 1] = updated

    def _apply_due_pins(self, name, species, first):
        top, bottom = self._bc_kinds(species)
        profile = self.profiles[name]
        top_value, bottom_value = species['bc_top_value'], species['bc_bot_value']
        if ((top is _DIRICHLET and profile[0] != top_value)
                or (bottom is _DIRICHLET and profile[-1] != bottom_value)):
            self._check_boundary_negative(name, 1, top.value, top_value, bottom.value, bottom_value)
            self._apply_transport_boundary_change(name, 1, species, first=first)

    def _bc_kinds(self, species, *, cache=True):
        key = (species['bc_top_type'], species['bc_bot_type'])
        cached = species.get('_bc_kinds')
        if cached is None or cached[0] != key:
            parser = (desolver._water_flow_bc_kinds if species.get('_water_flow')
                      else desolver._validate_bc_combination)
            top_key = 'dirichlet' if key[0] == 'reservoir' else key[0]
            cached = (key, parser(top_key, key[1]))
            if cache:
                species['_bc_kinds'] = cached
        return cached[1]

    def _boundary_update(self, element, species, rhs, *, pin_step=0):
        # Dirichlet conditions modify the profile. It may be a view of history.
        before = self.profiles[element]
        old_top = old_bottom = 0.0
        if pin_step >= 1:
            previous = np.asarray(before)
            old_top, old_bottom = previous.item(0), previous.item(-1)
        return self._apply_boundary_update(
            species, before.copy(), rhs, pin_step, old_top, old_bottom)

    def _apply_boundary_update(self, species, profile, rhs, pin_step, old_top, old_bottom):
        if species.get('_water_flow'):
            top, bottom = self._bc_kinds(species)
            return self._pin_water_flow_boundary(
                species, profile, top, bottom, pin_step, old_top, old_bottom), None
        return self._apply_legacy_boundary_update(species, profile, rhs, pin_step, old_top, old_bottom)

    def _apply_legacy_boundary_update(self, species, profile, rhs, pin_step, old_top, old_bottom):
        top, bottom = self._bc_kinds(species)
        if not rhs and species.get('_exchange') is None:
            # Without a right-hand side both grid kinds only pin the Dirichlet values.
            if top is _DIRICHLET:
                profile[0] = species['bc_top_value']
            if bottom is _DIRICHLET:
                profile[-1] = species['bc_bot_value']
            if pin_step >= 1 and species['int_transport']:
                self._book_dirichlet_repin(species, profile, (top, bottom), old_top, old_bottom)
            return profile, None
        out = species.get('_rhs_buffer')
        if rhs and out is None:
            out = species['_rhs_buffer'] = np.empty(self.N)
        end = species.get('_bc_end')
        exchange = species.get('_exchange')
        lam, _ = species.get('_scheme', _DEFAULT_TRANSPORT_SCHEME)
        c0bar = self._exchange_mean(species, end, lam) if exchange is not None else 0.0
        if self._grid is None:
            profile, B = desolver._apply_boundary_values(
                species.get('AR'), profile, top, species['bc_top_value'],
                bottom, species['bc_bot_value'], self._capacity(species), species['D'],
                self.dt, self.dx, rhs=rhs, out=out, end=end, lam=lam,
                exchange=exchange, c0bar=c0bar)
        else:
            profile, B = _column_transport.apply_boundary_values(
                self._grid, species.get('AR'), profile, (top, bottom),
                (species['bc_top_value'], species['bc_bot_value']), self._capacity(species), self.dt,
                rhs=rhs, out=out, end=end, lam=lam, exchange=exchange, c0bar=c0bar)
        if pin_step >= 1 and species['int_transport']:
            self._book_dirichlet_repin(species, profile, (top, bottom), old_top, old_bottom)
        return profile, B

    @staticmethod
    def _book_dirichlet_repin(species, profile, kinds, old_top, old_bottom):
        top, bottom = kinds
        if top is _DIRICHLET and (delta := profile.item(0) - old_top):
            species['_boundary_pending'][0] -= species['_budget_coefs'][6] * delta
        if bottom is _DIRICHLET and (delta := profile.item(-1) - old_bottom):
            species['_boundary_pending'][2] -= species['_budget_coefs'][7] * delta

    def _pin_water_flow_boundary(self, species, profile, top, bottom, pin_step, old_top, old_bottom):
        flow, level = self.water_flow, self._flow_level
        pending = species['_boundary_pending']
        for row, kind, value, old, slot in (
                (0, top, species['bc_top_value'], old_top, 0),
                (-1, bottom, species['bc_bot_value'], old_bottom, 2)):
            if kind is _DIRICHLET:
                profile[row] = value
                if pin_step >= 1:
                    pending[slot] -= flow.volume[row] * flow.storage[row, level] * (value - old)
        return profile

    def update_matrices_due_to_bc(self, element, i):
        """Update transport right-hand side and boundary pins for step ``i``.

        Args:
            element (str): Name of the species.
            i (int): Step index.
        """
        self._require_step_stage('update_matrices_due_to_bc')
        species = self.species[element]
        profile, species['B'] = self._boundary_update(
            element, species, not (self._defer_transport_rhs or self.streaming), pin_step=i)
        self.profiles[element] = profile
        self._write_transport_history(species, i, profile)

    # Keep the public hook for subclasses that supply their own update.
    _default_boundary_update = update_matrices_due_to_bc

    def _update_transport_rhs(self, element):
        """Rebuild the transport right-hand side without changing concentrations."""
        if self._defer_transport_rhs or self.streaming:
            self.species[element]['B'] = None
        else:
            self._build_transport_rhs(element)

    def _build_transport_rhs(self, element):
        species = self.species[element]
        if species.get('_water_flow'):
            species['B'] = None
            return
        _, rhs = self._boundary_update(element, species, True)
        if self.streaming and not np.isfinite(rhs).all():
            raise NumericalInstabilityError(
                "Numerical instability in the transport right-hand side.", species=element)
        species['B'] = rhs

    @contextmanager
    def _deferred_transport_rhs(self):
        if self._defer_transport_rhs:
            yield
            return
        self._defer_transport_rhs = True
        try:
            yield
        except BaseException:
            # An interrupted stage may have changed profiles before refreshing B.
            for species in self.species.values():
                if species.get('int_transport'):
                    species['B'] = None
            raise
        finally:
            self._defer_transport_rhs = False
        # Streaming always starts with a fresh RHS for the selected width.
        if self.streaming:
            return
        # Use the full time step and preserve the stored equilibrium profiles.
        for element, species in self.species.items():
            if species.get('int_transport'):
                self._build_transport_rhs(element)

    def reset(self):
        """Restore the initial profiles and rebuild the transport right-hand sides."""
        if self._water_flow_acid_start is not None:
            self._restore_water_flow_acid_start()
        super().reset()
        self._flow_level = 0
        self._water_flow_locked = False
        for element, species in self.species.items():
            self._init_boundary_budget(species)
            species.pop('_bc_end', None)
            if '_reservoir' in species:
                seed_pending = species.get('_reservoir_seed_pending', None)
                species['_reservoir_pending'] = seed_pending
                species['bc_top_value'] = (float(self.profiles[element][0]) if seed_pending is None
                                           else float(seed_pending))
            if species.get('int_transport'):
                self._update_transport_rhs(element)

    _has_boundary_windows = True

    def _uses_time_variable(self):
        dcdt = self._merged_dcdt()
        sections = (self.functions, self.rates, dcdt)
        if not any('TIME' in str(expr) for mapping in sections for expr in mapping.values()):
            return False
        return expressions._unbound_use(
            'TIME', self._expression_values(exclude_species=('TIME',)),
            self.functions, self.rates, dcdt, ignore_syntax_errors=True) is not None

    def _has_time_species(self):
        return 'TIME' in self.species or self._uses_time_variable()

    def add_time_variable(self):
        """Register the internal TIME species when an expression references TIME."""
        self._assert_setup()
        self._require_initialization_stage('add_time_variable')
        self.species.pop('TIME', None)
        self.dcdt.pop('TIME', None)
        self.profiles.pop('TIME', None)
        if not self._uses_time_variable():
            return
        self._register_species_fields(
            'TIME', 1.0, 0.0, float(self.time[0]), (0, 'flux', 0, 'flux'), 0, False, True,
            negative_policy=None, mobile=None, phase=None, density=None, time_weight=None,
            advection=None)
        self.dcdt['TIME'] = '1'

    def reconstruct_rates(self):
        """Reconstruct rates with TIME taken from the model time grid when used."""
        self._require_history("reconstruct_rates")
        if 'TIME' in self.species or not self._uses_time_variable():
            return super().reconstruct_rates()
        self.species['TIME'] = DotDict(
            concentration=np.broadcast_to(self.time, (self.N, self.time.size)),
            allow_negative=True)
        try:
            return super().reconstruct_rates()
        finally:
            self.species.pop('TIME', None)

    def create_acid_base_system(self):
        self._assert_setup()
        self._require_initialization_stage('create_acid_base_system')
        self.species.pop('pH', None)
        self.add_species(
            theta=1,
            name='pH',
            D=0,
            init_conc=7,
            bc_top_value=7,
            bc_top_type='dirichlet',
            bc_bot_value=7,
            bc_bot_type='dirichlet',
            w=None,
            int_transport=False)
        self.species['pH']['_signed_state'] = True
        self.acid_base_system = self._new_acid_base_system()

    def _has_reactions(self):
        """Return True when rates or non-zero dcdt expressions need integrating."""
        if self.rates:
            return True
        for expression in self.dcdt.values():
            if expression is not _ZERO_DCDT and not _is_zero_dcdt(expression):
                return True
        return False

    def integrate_one_timestep(self, i):
        """Advance one step and record its boundary exchange and equilibrium."""
        self._require_history("integrate_one_timestep")
        self._validate_ph_coupling()
        if i >= 1:
            self._prepare_history_inputs(i)
        if self.water_flow is not None and not self._water_flow_locked and i >= 1:
            self._lock_water_flow()
        self._integrate_one_timestep(i)

    def _plan_boundary_inputs(self, i, t0, t1):
        plans, exchanges = [], []
        for name, species in self.species.items():
            inputs = species.get('_bc_inputs')
            if inputs is not None:
                args, end, cache = self._boundary_levels(name, species, inputs, t0, t1, species['_bc_cache'])
                self._check_boundary_levels(name, 1 if self.streaming else i, args, end)
                plans.append((name, species, args, end, inputs, cache))
            if '_exchange_alpha' in species:
                top = species['bc_top_type'] if inputs is None else args[0]
                self._plan_exchange(exchanges, name, species, top, i, t0, t1)
        return plans, exchanges

    def _check_boundary_levels(self, name, i, args, end):
        self._check_boundary_negative(name, i, *args)
        if end != _EMPTY_BOUNDARY:
            top, start_top, bottom, start_bottom = args
            self._check_boundary_negative(name, i, top, start_top if end[0] is None else end[0],
                                          bottom, start_bottom if end[1] is None else end[1])

    def _plan_exchange(self, exchanges, name, species, top, i, t0, t1):
        if i == 1:
            self._validate_exchange_species(name, species)
        if not np.any(species['_exchange_alpha']):
            return
        source = species['_exchange_c0']
        if top == 'reservoir':
            if source is not None:
                raise ValueError(f"Reservoir species {name!r} requires nonlocal exchange with c0='top'")
            kind = _DIRICHLET
        else:
            kind = desolver._parse_bc_type(top, 'top')
        if source is None and kind is not _DIRICHLET:
            raise ValueError(f"Nonlocal exchange of {name!r} uses c0='top' but the top boundary "
                             f"is {top!r} in the step ending at t={t1!r}; pass c0= explicitly")
        exchanges.append((species, self._exchange_levels(name, source, t0, t1)))

    @staticmethod
    def _apply_exchange_inputs(exchanges):
        for species, levels in exchanges:
            species.update(_exchange_levels=levels, B=None)

    def _prepare_history_inputs(self, i):
        t0, t1 = float(self.time[i - 1]), float(self.time[i])
        try:
            plans, exchanges = self._plan_boundary_inputs(i, t0, t1)
        except FloatingPointError as error:
            # Keep callback failures distinct from failures in the solver.
            errors = self.__dict__.get('_history_input_errors')
            if errors is not None:
                errors.append(error)
            raise
        for name, species, args, end, inputs, cache in plans:
            self._change_history_boundary(name, i, *args, False)
            self._store_boundary_inputs(species, inputs, cache)
            if end != _EMPTY_BOUNDARY:
                species.update(_bc_end=end, B=None)
        self._apply_exchange_inputs(exchanges)

    def _prepare_stream_inputs(self, t0, t1):
        plans, exchanges = self._plan_boundary_inputs(self.step_index + 1, t0, t1)
        for _, species, args, end, inputs, cache in plans:
            species.update(zip(_BOUNDARY_ARGS, args))
            self._store_boundary_inputs(species, inputs, cache)
            if end != _EMPTY_BOUNDARY:
                species['_bc_end'] = end
            else:
                species.pop('_bc_end', None)
        self._apply_exchange_inputs(exchanges)

    @contextmanager
    def _stream_transaction(self):
        saved = [(species, {key: species[key] for key in _BOUNDARY_UNDO if key in species})
                 for species in self.species.values()
                 if '_bc_inputs' in species or '_exchange_alpha' in species or '_reservoir' in species]
        with super()._stream_transaction() as snapshot:
            try:
                yield snapshot
            except BaseException:
                for species, fields in saved:
                    for key in _BOUNDARY_UNDO:
                        species.pop(key, None)
                    species.update(fields)
                raise

    def _record_boundary_window(self, i):
        for species in self.species.values():
            pending = species['_boundary_pending']
            top, top_adv, bottom, bottom_adv, nonlocal_history = species['_boundary_history']
            top[i], top_adv[i], bottom[i], bottom_adv[i], nonlocal_history[i] = pending
            pending[:] = _ZERO_BOUNDARY_BUDGET

    def _stream_fluxes(self, names):
        windows = [self.species[name]['_boundary_pending'] for name in names]
        for name, window in zip(names, windows):
            if not all(map(isfinite, window)):
                raise NumericalInstabilityError(
                    "Numerical instability in the transport boundary budget.", species=name)
        return windows

    def _commit_stream_transport(self):
        self._record_boundary_window(1)

    def _step_weights(self, names, level=0):
        volumes = (desolver._control_volume_weights(self.N, self.dx)
                   if self._grid is None else self.control_volumes)
        weights = []
        for name in names:
            species = self.species[name]
            if species.get('_water_flow'):
                weights.append(self.water_flow.volume * self.water_flow.storage[:, level])
            else:
                weights.append(volumes * self._capacity(species))
        return np.asarray(weights).reshape(len(names), self.N)

    def _check_stream_width(self, width):
        if self.splitting == 'strang' and width / 2 == 0 and self._has_reactions():
            raise ValueError("dt is too small for a Strang half step")

    def _lock_water_flow(self):
        self._validate_water_flow_equilibria(
            name for name, species in self.species.items() if species.get('_water_flow'))
        self._water_flow_locked = True

    def _integrate_one_timestep(self, i):
        self._validate_ph_coupling()
        if i < 2:
            self.pre_run_methods()
        with self._record_history_step(i):
            self._operators(i, first=(i == 1))
            if i >= 1:
                self._record_boundary_window(i)

    def _operators(self, i, first):
        factors = self.__dict__.get('_phase_factors')
        if factors:
            self._validate_phase_factor_names(factors)
        if self.coupling == 'monolithic':
            self._monolithic_step(self.dt)
            return
        self._split_operators(i, first)

    def _split_operators(self, i, first):
        transport = self._transport_stage if self.streaming else self.transport_integrate
        reacting = self._has_reactions()
        if reacting and self.splitting == 'strang':
            self._strang_step(i, first)
            return
        if not (reacting or self.henry_law_equations or self._has_acid_base()):
            transport(i)
            return
        with self._deferred_transport_rhs():
            transport(i)
            self._equilibrate(i)
            if reacting:
                self._start_reaction_clock(i)
                self._integrate_reactions(i)
                self._equilibrate(i)

    def _monolithic_program(self, policies):
        _, prog, classification = self._batched_program(policies)
        if classification is not None:
            raise reaction_ir.UnsupportedReaction(*classification)
        consts = self._reaction_constants()
        try:
            reaction_ir.validate_constants(consts, self.N)
        except reaction_ir.UnsupportedReaction as exc:
            if exc.detail == 'expected a finite value':
                raise MonolithicSolverError(
                    f"monolithic solver: nonfinite value in {exc.location}",
                    reason='nonfinite', time=float(self.time[0]), step_size=float(self.dt)) from exc
            raise
        return prog, consts

    def _monolithic_scc_and_workspace(self, tr, prog, n_rates):
        scc_key = (prog, tr.active_idx.tobytes())
        cached_scc = self.dynamic_functions.get('monolithic_scc')
        if cached_scc is None or cached_scc[0] != scc_key:
            plan = _monolithic.build_scc_plan(tr.active_idx, prog.ir.jac.keys())
            self.dynamic_functions['monolithic_scc'] = (scc_key, plan)
        else:
            plan = cached_scc[1]
        ws_key = (tr.S_tot, tr.N, n_rates, id(plan))
        cached_ws = self.dynamic_functions.get('monolithic_workspace')
        if cached_ws is None or cached_ws[0] != ws_key:
            ws = _monolithic.CompiledWorkspace(tr.S_tot, tr.N, n_rates, plan)
            self.dynamic_functions['monolithic_workspace'] = (ws_key, ws)
        else:
            ws = cached_ws[1]
        return plan, ws

    def _monolithic_banded_solver(self, tr):
        key = (tr.S_tot, tr.N, tr.active_idx.tobytes())
        cached = self.dynamic_functions.get('monolithic_banded_solver')
        if cached is None or cached[0] != key:
            solver = _monolithic.BandedLinearSolver(
                tr.S_tot, tr.N, tr.active_idx, tr.diag_t, tr.sub_t, tr.sup_t, tr.pinned)
            self.dynamic_functions['monolithic_banded_solver'] = (key, solver)
            return solver
        return cached[1]

    def _monolithic_run_compiled(self, tr, res, prog, consts, rate_theta, Y0, width, t0, max_step,
                                 rtol, atol, floor, res_floor, crossing_limit, cycle_limit):
        clipped = len(floor) > tr.S_tot
        try:
            numba = reaction_backend._import_numba()
            low = reaction_backend._monolithic_lowering(self, prog)
            run, key, compiled_now = reaction_backend._monolithic_dispatcher(numba, low, clipped)
        except reaction_backend._Unavailable as exc:
            raise RuntimeError(str(exc)) from None
        prev_key = self.__dict__.get('_monolithic_last_dispatcher_key')
        recomp_pre = int(compiled_now or (prev_key is not None and prev_key != key))
        P, PG = reaction_backend._live_params(self, low, consts, tr.N)
        plan, ws = self._monolithic_scc_and_workspace(tr, prog, rate_theta.shape[0])
        sig_before = len(run.signatures)
        self._monolithic_last_dispatcher_key = key
        out = _monolithic.integrate_compiled(
            run, ws, plan, tr, res, Y0, width, t0, max_step,
            np.ascontiguousarray(P.T), np.ascontiguousarray(PG.T),
            rate_theta, rtol, atol, floor, res_floor,
            int(self.ode_max_substeps), recomp_pre, MonolithicSolverError, crossing_limit,
            cycle_limit=cycle_limit)
        sig_delta = max(0, len(run.signatures) - sig_before)
        if sig_delta:
            out = replace(out, stats=replace(out.stats, recompiles=out.stats.recompiles + sig_delta))
        return out

    def _monolithic_passes(self, tr, prog, atol):
        clip = _monolithic.clip_rows(self, prog)
        raised = _monolithic.clip_rows(self, prog, 'raise')
        clip_floor = _monolithic.clip_floor(atol, clip, raised)
        crossings = prog is not None and bool(prog.crossings)
        passes = [(clip_floor, _monolithic_checks.CROSSING_LIMIT)]
        if raised and (clip or crossings):
            # Without the tests that cover the 'raise' species on their own. All other checks stay.
            passes.append((np.where(np.isnan(clip_floor), -inf, clip_floor), _monolithic_checks.CROSSING_LIMIT))
        if clip or raised or crossings:
            # This pass takes the steps of a solver without the checks. If it fails too, its error stands.
            passes.append((np.full(tr.S_tot, -inf), -1))
        return passes, bool(clip or raised)

    @staticmethod
    def _solve_monolithic_passes(advance, passes):
        failed = spent = None
        for checked, crossing_limit in passes:
            try:
                out = advance(checked, crossing_limit)
                break
            except MonolithicSolverError as error:
                if error.reason == 'cycle':
                    error._work = _monolithic.discard_solves(
                        _monolithic.merge_monolithic_stats(spent, error._work))
                    raise
                if checked is passes[-1][0]:
                    raise
                failed = failed or error
                spent = _monolithic.merge_monolithic_stats(spent, _monolithic.fail_solve(error._work))
        kept = replace(out.stats, unresolved_crossings=out.unresolved_crossings)
        out = replace(out, stats=_monolithic.merge_monolithic_stats(spent, kept))
        return out, failed, crossing_limit

    @staticmethod
    def _monolithic_repeat_levels(prog, rtol, atol):
        if prog is None or not prog.crossings:
            return ()
        smallest_atol = float(atol.min())
        return tuple(factor for factor, minimum_rtol in _REPEAT_FACTORS
                     if rtol >= minimum_rtol and smallest_atol * factor > 0.0)

    def _monolithic_level(self, tr, res, prog, consts, rate_theta, Y0, width, t0, max_step, policies, rtol, atol):
        floor, commit_floor, ntols = _monolithic.positivity_floor(
            self, tr, Y0, policies, rtol=rtol, atol=atol)
        res_floor, commit_res_floor = _monolithic.reservoir_floor(self, tr, Y0, res, policies, ntols, atol)
        passes, check_species = self._monolithic_passes(tr, prog, atol)

        def advance(checked, crossing_limit, cycle_limit):
            lower = np.concatenate((floor, checked)) if check_species else floor
            if crossing_limit < 0:
                cycle_limit = -1
            if self.reaction_backend == 'compiled':
                return self._monolithic_run_compiled(
                    tr, res, prog, consts, rate_theta, Y0, width, t0, max_step, rtol, atol, lower, res_floor,
                    crossing_limit, cycle_limit)
            return _monolithic.integrate_numpy(
                tr, res, prog, consts, rate_theta, Y0, width, t0, max_step,
                rtol, atol, lower, res_floor, int(self.ode_max_substeps),
                MonolithicSolverError, backend='numpy', solver=self._monolithic_banded_solver(tr),
                crossing_limit=crossing_limit, cycle_limit=cycle_limit)

        return advance, passes, (commit_floor, commit_res_floor, ntols)

    @staticmethod
    def _monolithic_repeat_trial(level, factor, cycle_limit, check_result):
        advance, passes, _ = level(factor)
        try:
            trial = advance(*passes[0], cycle_limit)
        except MonolithicSolverError as error:
            return None, _monolithic.discard_solves(error._work), error.reason == 'attempt_limit'
        try:
            check_result(trial)
        except NegativeConcentrationError:
            # A completed solve rejected at its endpoint did not stop at the attempt limit.
            return None, _monolithic.discard_solves(trial.stats), False
        unsettled = (trial.cycle_turns > _monolithic_checks.CYCLE_TURNS
                     and trial.stats.accepted_steps * factor > 1.0)
        kept = replace(trial.stats, unresolved_crossings=trial.unresolved_crossings,
                       unresolved_cycles=int(unsettled))
        return trial, kept, False

    def _monolithic_last_resort(self, advance, passes, spent, check_result):
        try:
            out, failed, crossing_limit = self._solve_monolithic_passes(
                lambda checked, limit: advance(checked, limit, -1), passes)
            check_result(out)
        except (MonolithicSolverError, NegativeConcentrationError) as error:
            text = error.args[0].removesuffix('.') + '. The repeats with smaller tolerances did not finish either.'
            if getattr(error, 'reason', None) == 'attempt_limit':
                text += ' Increase ode_max_substeps, for example tenfold.'
            error.args = (text,)
            raise
        kept = replace(out.stats, unresolved_cycles=1)
        return replace(out, stats=_monolithic.merge_monolithic_stats(spent, kept)), failed, crossing_limit

    def _monolithic_repeats(self, spent, levels, level, check_result):
        capped = False
        for idx, factor in enumerate(levels):
            limit = _monolithic_checks.CYCLE_TURNS if idx + 1 < len(levels) else 0
            trial, work, capped = self._monolithic_repeat_trial(level, factor, limit, check_result)
            spent = _monolithic.merge_monolithic_stats(spent, work)
            if trial is not None:
                return replace(trial, stats=spent), spent, False
            if capped:
                break
        return None, spent, capped

    def _monolithic_solve_step(self, advance, passes, levels, level, check_result):
        cycle_limit = _monolithic_checks.CYCLE_TURNS if levels else -1
        try:
            out, failed, crossing_limit = self._solve_monolithic_passes(
                lambda checked, limit: advance(checked, limit, cycle_limit), passes)
        except MonolithicSolverError as error:
            if error.reason != 'cycle':
                raise
            spent = error._work
        else:
            return out, failed, crossing_limit, False

        out, spent, capped = self._monolithic_repeats(spent, levels, level, check_result)
        if out is not None:
            return out, None, _monolithic_checks.CROSSING_LIMIT, False
        out, failed, crossing_limit = self._monolithic_last_resort(advance, passes, spent, check_result)
        return out, failed, crossing_limit, capped

    def _monolithic_solve_limited(self, levels, level, check_result):
        """Try the column step with the limit for TIME: the first pass and its repeats after a cycle, nothing else.

        Return the result, or None with the error and the work of the solves that are given up.
        """
        advance, passes, _ = level(1.0)
        out = None
        try:
            out = advance(*passes[0], _monolithic_checks.CYCLE_TURNS if levels else -1)
            check_result(out)
        except NegativeConcentrationError as error:
            return None, error, _monolithic.discard_solves(out.stats)
        except MonolithicSolverError as error:
            if error.reason != 'cycle':
                return None, error, _monolithic.fail_solve(error._work)
            failed = error
        else:
            kept = replace(out.stats, unresolved_crossings=out.unresolved_crossings)
            return replace(out, stats=kept), None, None

        out, spent, _ = self._monolithic_repeats(
            _monolithic.discard_solves(failed._work), levels, level, check_result)
        if out is not None and spent.unresolved_cycles == 0:
            return out, None, None
        if out is not None:
            # The last repeat finished, but its cycle stays open.
            solves = spent.discarded_solves + 1
            spent = replace(_monolithic.discard_solves(spent), discarded_solves=solves, unresolved_cycles=0)
        return None, failed, spent

    def _monolithic_solve(self, limit, advance, passes, levels, level, check_result):
        """Solve a column step, first with the step limit for TIME, then, if that does not finish, as if there were none."""
        given_up = spent = None
        if limit != self.max_step:
            out, given_up, spent = self._monolithic_solve_limited(
                levels, lambda factor: level(factor, limit), check_result)
            if out is not None:
                return out, None, None, _monolithic_checks.CROSSING_LIMIT, False
        out, failed, crossing_limit, capped = self._monolithic_solve_step(advance, passes, levels, level, check_result)
        out = replace(out, stats=_monolithic.merge_monolithic_stats(spent, out.stats))
        return out, given_up, failed, crossing_limit, capped

    def _monolithic_step(self, width):
        if not self.species:
            empty = _monolithic.MonolithicSolverStats(backend=self.reaction_backend)
            self._monolithic_solver_stats = empty
            if self._step_ledger is not None:
                self._step_ledger.rate_amounts = {}
                self._step_ledger.monolithic_solver_stats = empty
            return
        if self.ph_coupling == 'implicit':
            self._refresh_implicit_ph_bindings()
        t0 = float(self.time[0])
        policies = self._negative_policies()
        prog, consts = self._monolithic_program(policies)
        tr = _monolithic.build_transport(self, width)
        res = _monolithic.build_reservoir(self, tr)
        rate_names, rate_theta = _monolithic.build_rate_weights(self)
        Y0 = np.asarray([self.profiles[name] for name in tr.names], dtype=np.float64)
        Y0 = Y0.reshape(tr.S_tot, tr.N).copy()
        rtol, atol = float(self.rtol), self._reaction_atol()

        def level(factor, max_step=self.max_step):
            scaled_atol = atol if factor == 1.0 else atol * factor
            return self._monolithic_level(
                tr, res, prog, consts, rate_theta, Y0, width, t0, max_step, policies, rtol * factor, scaled_atol)

        advance, passes, (commit_floor, commit_res_floor, ntols) = level(1.0)

        def check_result(trial):
            self._check_monolithic_raise_policies(
                tr, trial.Y_end, policies, commit_floor, ntols, res, commit_res_floor)

        levels = self._monolithic_repeat_levels(prog, rtol, atol)
        limit = _monolithic_checks.step_limit(prog, consts, tr.names, t0, width, self.max_step, self.dynamic_functions)
        out, given_up, failed, crossing_limit, capped = self._monolithic_solve(
            limit, advance, passes, levels, level, check_result)
        self._commit_monolithic_result(
            tr, res, out, policies, commit_floor, commit_res_floor, ntols, rate_names, (prog, consts))
        if given_up is not None:
            self._warn_monolithic_repeat(given_up, 'limit')
        if out.stats.unresolved_cycles:
            self._warn_monolithic_cycle(capped)
        if failed is not None:
            self._warn_monolithic_repeat(failed, 'all' if crossing_limit < 0 else 'raise')
        if out.unresolved_crossings:
            self._warn_monolithic_crossing(out.unresolved_crossings)

    def _warn_monolithic_cycle(self, capped):
        if self.__dict__.get('_monolithic_cycle_warned', False):
            return
        self._monolithic_cycle_warned = True
        advice = 'Increase ode_max_substeps, for example tenfold.' if capped else 'Use a smaller rtol and atol.'
        warnings.warn(
            'monolithic solver: a rate crossed its threshold more than 10 times in one column step, and the repeats '
            'with smaller tolerances did not settle it. The amounts in this step can be wrong. ' + advice,
            RuntimeWarning, stacklevel=_reaction_warning_stacklevel())

    def _warn_monolithic_repeat(self, error, left_out):
        flag = f'_monolithic_repeat_warned_{left_out}'
        if self.__dict__.get(flag, False):
            return
        setattr(self, flag, True)
        lost = _REPEAT_WARNINGS[left_out]
        where = '' if error.species is None else f' ({error.species} at node {error.node})'
        reason = getattr(error, 'reason', 'negative concentration')
        reason = 'a rate kept crossing its threshold' if reason == 'cycle' else reason
        warnings.warn(
            f'monolithic solver: {reason}{where}. The step was solved again without the {lost}',
            RuntimeWarning, stacklevel=_reaction_warning_stacklevel())

    def _warn_monolithic_crossing(self, count):
        if self.__dict__.get('_monolithic_crossing_warned', False):
            return
        self._monolithic_crossing_warned = True
        warnings.warn(
            f'monolithic solver: {count} substep(s) accepted although a rate that switches off ran in '
            'reverse by more than the tolerance. Set max_step or use a smaller dt.',
            RuntimeWarning, stacklevel=_reaction_warning_stacklevel())

    @staticmethod
    def _check_raise_node0(name, z_val, cfl, ntol, worst, entries, neg_events):
        if z_val < cfl:
            entries += 1
            if worst is None or z_val < worst[2]:
                worst = (name, 0, z_val, max(0.0, float(-cfl)))
        if z_val < -ntol:
            neg_events += 1
        return worst, entries, neg_events

    def _check_monolithic_raise_policies(self, tr, raw, policies, floor, ntols, res, commit_res_floor):
        res_map = {int(s): k for k, s in enumerate(res.res_idx)}
        worst = None
        entries = 0
        neg_events = 0
        for idx, name in enumerate(tr.names):
            if idx == tr.ph_row or policies.get(name, 'clip') != 'raise':
                continue
            arr = raw[idx]
            active = ~tr.pinned[idx]
            bad = (arr < floor[idx]) & active
            count = int(np.count_nonzero(bad))
            if count:
                entries += count
                node = int(np.argmin(np.where(bad, arr, np.inf)))
                val = float(arr[node])
                if worst is None or val < worst[2]:
                    worst = (name, node, val, max(0.0, float(-floor[idx])))
            neg_events += int(np.count_nonzero((arr < -ntols[idx]) & active))
            if idx in res_map:
                k = res_map[idx]
                worst, entries, neg_events = self._check_raise_node0(
                    name, float(arr[0]), float(commit_res_floor[k]), float(ntols[idx]),
                    worst, entries, neg_events)
        if worst is not None:
            raise self._negative_error('monolithic', 1, *worst, entries)
        return neg_events

    def _monolithic_apply_policies(self, tr, raw, policies, floor, ntols, res, commit_res_floor, chemistry):
        neg_events = self._check_monolithic_raise_policies(
            tr, raw, policies, floor, ntols, res, commit_res_floor)
        res_set = set(map(int, res.res_idx))
        committed = raw.copy()
        clip_names, clip_raw, clip_flags = [], [], []
        step_clamps = 0
        for idx, name in enumerate(tr.names):
            if idx == tr.ph_row:
                continue
            policy = policies.get(name, 'clip')
            raw_row = raw[idx]
            if policy == 'clip':
                neg = raw_row < 0.0
                if idx in res_set:
                    neg[0] = False
                    raw_row = raw_row.copy()
                    raw_row[0] = max(0.0, float(raw_row[0]))
                if np.any(neg):
                    step_clamps += int(np.count_nonzero(neg))
                    committed[idx] = np.where(neg, 0.0, raw[idx])
            clip_names.append(name)
            clip_raw.append(raw_row)
            clip_flags.append(policy == 'clip')
        worst = self._tally_monolithic_clamps(
            tr, clip_names, clip_raw, clip_flags, committed, chemistry)
        return committed, step_clamps, neg_events, worst

    def _tally_monolithic_clamps(self, tr, names, raw, clip, committed, chemistry):
        if not names:
            return None

        def filter_run_out(active, fall, tol):
            rows = np.flatnonzero(np.arange(tr.S_tot) != tr.ph_row)[active]
            fall[tr.pinned[rows]] = 0.0
            mobile = tr.is_transported[rows]
            if (fall[mobile] > tol[mobile]).any():
                program, constants = chemistry
                taken = 0.0
                if program is not None:
                    # Transport can cause part of the fall. Count only what the end sink can take.
                    rates = program.rhs(committed, constants, np.arange(tr.N))[rows[mobile]]
                    taken = np.where(np.isfinite(rates) & (rates < 0), -rates * self.dt, 0.0)
                fall[mobile] = np.minimum(fall[mobile], taken)

        return self._tally_clamps(
            names, np.asarray(raw, dtype=np.float64), 0.0, np.asarray(clip, dtype=bool),
            find_worst=not self._clip_run_out_warned, filter_run_out=filter_run_out)

    def _record_monolithic_ledger(self, ledger, tr, res, out, committed, raw, rate_names, step_stats):
        idx_by_name = {name: i for i, name in enumerate(tr.names)}
        for row, name in enumerate(ledger.names):
            s = idx_by_name[name]
            ledger.reaction_amounts[row] += float(out.rxn_amounts[s])
            ledger.clamp_amounts[row] += float(tr.masses[s] @ (committed[s] - raw[s]))
        ledger.rate_amounts = {rname: float(val) for rname, val in zip(rate_names, out.rate_amounts)}
        ledger.monolithic_solver_stats = step_stats
        if res.m > 0:
            res_step = self.__dict__.get('_monolithic_res_step', {})
            ledger.reservoir_top = {
                name: float(committed[s, 0]) for name, s in zip(res.names, res.res_idx)
            }
            ledger.reservoir_delta = {
                name: float(res.H[k] * (res_step.get(name, 0.0) + out.dz_accum[k]))
                for k, name in enumerate(res.names)
            }

    def _commit_monolithic_result(self, tr, res, out, policies, floor, commit_res_floor, ntols, rate_names, chemistry):
        raw = out.Y_end
        committed, step_clamps, neg_events, worst = self._monolithic_apply_policies(
            tr, raw, policies, floor, ntols, res, commit_res_floor, chemistry)
        step_stats = replace(out.stats, clamp_count=step_clamps, negative_policy_events=neg_events)
        self._monolithic_solver_stats = step_stats
        for idx, name in enumerate(tr.names):
            if idx != tr.ph_row:
                self.species[name]['concentration'][:, 1] = committed[idx]
                self.profiles[name] = self.species[name]['concentration'][:, 1]
            pending = self.species[name]['_boundary_pending']
            pending[0] += float(out.top_flux[idx])
            pending[1] += float(out.top_adv[idx])
            pending[2] += float(out.bot_flux[idx])
            pending[3] += float(out.bot_adv[idx])
            pending[4] += float(out.nonlocal_out[idx])
        if self.ph_coupling == 'implicit':
            self._refresh_implicit_ph_bindings()
            self.acid_base_equilibrium_solve(1)
        if self._step_ledger is not None:
            self._record_monolithic_ledger(
                self._step_ledger, tr, res, out, committed, raw, rate_names, step_stats)
        self._warn_clip_run_out_if_needed(1, worst)

    def pre_run_methods(self):
        self._assert_setup()
        if self.water_flow is None or not self.acid_base_components:
            return super().pre_run_methods()
        starts = self._bound_acid_starts()
        super().pre_run_methods()
        self._water_flow_acid_start = [
            {name: (initial, self.species[name]['concentration'][:, 0].tobytes())
             for name, initial in start.items()} for start in starts] or None

    def _bound_acid_starts(self):
        # Legacy equilibrium overwrites column zero for these bound components.
        starts = []
        for component in self.acid_base_components:
            names = component['species']
            if len(names) and all(self.species.get(name, {}).get('_water_flow') for name in names):
                starts.append({name: self.species[name]['concentration'][:, 0].copy() for name in names})
        return starts

    def _restore_water_flow_acid_start(self):
        for component in self._water_flow_acid_start:
            if all(self.species[name].get('_water_flow')
                   and self.species[name]['concentration'][:, 0].tobytes() == projected
                   for name, (_, projected) in component.items()):
                for name, (initial, _) in component.items():
                    self.species[name]['concentration'][:, 0] = initial
        self._water_flow_acid_start = None

    def transport_integrate(self, i):
        """Integrate transport and carry immobile species into this step.

        Boundary exchange accumulates until integrate_one_timestep records it.
        Call reset() after NumericalInstabilityError or NegativeConcentrationError.
        """
        self._require_history("transport_integrate")
        self._transport_stage(i)

    def _transport_stage(self, i):
        if self.water_flow is not None and not self._water_flow_locked and i >= 1:
            self._lock_water_flow()
        refs = {name: self.profiles[name].copy()
                for name, policy in self._negative_policies().items() if policy == 'raise'}
        self._defer_transport_history = bool(refs)
        try:
            self._transport_species(i)
            if refs:
                self._commit_checked_transport(i, refs)
        finally:
            self._defer_transport_history = False
        if not self.streaming:
            self._flow_level = i

    def _commit_checked_transport(self, i, refs):
        rows = {name: self.profiles[name] for name in refs}
        self._check_negative('transport', i, rows, refs)
        for name, species in self.species.items():
            species['concentration'][:, i] = self.profiles[name]

    def _spread_deficit(self, name, held, i):
        """Return the lowest deficit that enters the transport of step i, and what this makes of the deficits alone.

        All boundary inputs count as 0, so a negative fixed value must itself stay within the limit.
        """
        species = self.species[name]
        water_flow = species.get('_water_flow')
        if not species['int_transport'] or (water_flow and i < 1):
            return held.min(), held
        kinds = self._bc_kinds(species)
        alone = dict(species, bc_top_value=0.0, bc_bot_value=0.0, _bc_end=None, _exchange_levels=(0.0, None),
                     _rhs_buffer=None)
        held, rhs = self._apply_boundary_update(alone, held, True, 0, 0.0, 0.0)
        if water_flow:
            return held.min(), self._solve_water_flow(species, held, kinds, (0.0, 0.0), i)[0]
        spread = species['AL_lu'].solve(rhs)
        for index, kind in zip((0, -1), kinds):
            if kind is _DIRICHLET:
                spread[index] = 0.0
        return held.min(), spread

    def _transport_species(self, i):
        integrate = self.transport_integrate_one_element
        for element, species in self.species.items():
            if species['int_transport']:
                integrate(element, i)
            else:
                self._write_transport_history(species, i, self.profiles[element])

    def _write_transport_history(self, species, i, profile):
        if not self._defer_transport_history:
            species['concentration'][:, i] = profile

    def transport_integrate_one_element(self, element, i):
        # Reuse the cached LU factorization of AL (see template_AL_AR) instead of
        # re-factorizing every timestep; only the right-hand side B changes.
        self._require_step_stage('transport_integrate_one_element')
        species = self.species[element]
        if species.get('_water_flow'):
            self._transport_water_flow(element, species, i)
            return
        rhs = species['B']
        if rhs is None:
            self._build_transport_rhs(element)
            rhs = species['B']
        # Equilibrium can leave before as a view of the history column for i.
        profiles = self.profiles
        before = profiles[element].item
        old_top, old_top_next = before(0), before(1)
        old_bottom_prev, old_bottom = before(-2), before(-1)
        solved = species['AL_lu'].solve(rhs)
        end = solved.item
        solved_top, solved_bottom = end(0), end(-1)
        end_values = species.pop('_bc_end', None)
        if i >= 1:
            if not (self.streaming or self._water_flow_locked):
                if self.water_flow is not None:
                    self._lock_water_flow()
                self._water_flow_locked = True
            exchange_input = None
            if species.get('_exchange') is not None:
                lam, _ = species.get('_scheme', _DEFAULT_TRANSPORT_SCHEME)
                exchange_input = profiles[element], solved, self._exchange_mean(species, end_values, lam)
            desolver._transport_window_budget_values(
                species['_budget_window'], species['_boundary_pending'],
                old_top, old_top_next, old_bottom_prev, old_bottom,
                solved_top, end(1), end(-2), solved_bottom,
                dirichlet_start=self._dirichlet_start_levels(species, end_values), exchange_input=exchange_input,
            )
        if end_values is not None:
            self._finish_boundary_levels(species, end_values)
        self._finish_legacy_transport(element, i, species, solved, solved_top, solved_bottom)

    def _dirichlet_start_levels(self, species, end):
        if end is None:
            return None
        return tuple(species[key] if value is not None and kind is _DIRICHLET else None
                     for key, kind, value in zip(_BOUNDARY_ARGS[1::2], self._bc_kinds(species), end))

    @staticmethod
    def _finish_boundary_levels(species, end):
        for key, value in zip(_BOUNDARY_ARGS[1::2], end):
            if value is not None:
                species[key] = value

    def _finish_legacy_transport(self, element, i, species, solved, solved_top, solved_bottom):
        refresh = self.update_matrices_due_to_bc
        if refresh != self._default_boundary_update:
            self.profiles[element] = solved
            self._write_transport_history(species, i, solved)
            refresh(element, i)
            return
        try:
            # The LU result is fresh, so the boundary update can pin it directly.
            profile, species['B'] = self._apply_legacy_boundary_update(
                species, solved, not (self._defer_transport_rhs or self.streaming),
                i, solved_top, solved_bottom)
        except BaseException:
            # Keep the unpinned solve result if preparing the next RHS fails.
            solved[0], solved[-1] = solved_top, solved_bottom
            self.profiles[element] = solved
            self._write_transport_history(species, i, solved)
            raise
        self.profiles[element] = profile
        self._write_transport_history(species, i, profile)

    def _transport_water_flow(self, element, species, i):
        if i < 1:
            return
        if not self._water_flow_locked:
            self._lock_water_flow()
        kinds = self._bc_kinds(species)
        values = species['bc_top_value'], species['bc_bot_value']
        try:
            solved, amounts = self._solve_water_flow(species, self.profiles[element], kinds, values, i)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError) as error:
            raise NumericalInstabilityError(
                f"Water-flow transport failed for {element!r} at step {i}") from error
        self.profiles[element] = solved
        self._write_transport_history(species, i, solved)
        pending = species['_boundary_pending']
        for slot, amount in enumerate(amounts):
            pending[slot] += amount

    def _solve_water_flow(self, species, profile, kinds, values, i):
        flow = self.water_flow
        k = i - 1
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            G = desolver._water_flow_conductance(
                flow.theta[:, k:i + 1], species['D'], np.diff(flow.x)[:, None])
            return desolver._water_flow_window(
                profile, flow.volume, flow.storage[:, k], flow.storage[:, i],
                G[:, 0], G[:, 1], flow.q[:, k], flow.time[i] - flow.time[k],
                kinds, values, species['_advection'])

    def _equilibrate(self, i, *, henry=True):
        """Apply Henry partitioning followed by acid-base speciation."""
        if henry and self.henry_law_equations:
            self.henry_equilibrium_integrate(i)
        if self._has_acid_base():
            self.acid_base_equilibrium_solve(i)

    def _integrate_reactions(self, i):
        if self.ode_method == 'scipy':
            self.reactions_integrate_vectorized(i)
        elif self.ode_method == 'scipy_sequential':
            self.reactions_integrate_scipy(i)
        elif self.ode_method == 'batched_stiff':
            self.reactions_integrate_batched(i)
        else:
            self.reactions_integrate(i)

    def _strang_step(self, i, first):
        """Use two half reaction steps around one full transport step."""
        ledger = self._step_ledger
        weighted_flow = ledger is not None and self.water_flow is not None
        if weighted_flow:
            weights = ledger.weights
            with np.errstate(all='ignore'):
                ledger.weights = self._step_weights(ledger.names, i - 1)
        self._start_reaction_clock(i)
        self._half_reaction_step(i, initial=first)
        if weighted_flow:
            ledger.weights = weights
        first_half = [rate.copy() for rate in self._reaction_rate_columns(i)]
        with self._deferred_transport_rhs():
            transport = self._transport_stage if self.streaming else self.transport_integrate
            transport(i)
            self._equilibrate(i)
            self._half_reaction_step(i)
        # Store the average reaction rate over the full step.
        for rate, first in zip(self._reaction_rate_columns(i), first_half):
            rate += first
            rate /= 2

    def _half_reaction_step(self, i, *, initial=False):
        """Integrate half a reaction step and restore equilibrium."""
        with self._deferred_transport_rhs():
            dt = self.dt
            self.dt = dt / 2
            try:
                self._integrate_reactions(i)
            finally:
                self.dt = dt
            # Defer the initial Henry partitioning until after the first transport step.
            self._equilibrate(i, henry=not initial)

    def _reaction_rate_columns(self, i):
        """Return views of the rate columns the explicit solvers write."""
        if self.ode_method in ('scipy', 'scipy_sequential', 'batched_stiff'):
            return []
        return ([species['rates'][:, i] for species in self.species.values()]
                + [rate[:, i - 1] for rate in self.estimated_rates.values()])

    def _phase_fractions(self, eq):
        """Return the phase capacities for a partition equation."""
        aqueous = self.species[eq['aq']]
        if aqueous.get('_water_flow'):
            return self.water_flow.storage[:, self._flow_level], self._capacity(self.species[eq['gas']])
        return self._capacity(aqueous), self._capacity(self.species[eq['gas']])

    def _validate_gas_water_ratio(self, ratio):
        raise ValueError("gas_water_ratio applies to Batch; Column takes the "
                         "phase volume fractions from species theta")

    _balance_units = 'amount per bulk area (concentration x length)'
    _BALANCE_UNIT_KEYS = ('length', 'concentration')

    def _export_axis(self):
        return 'x', self.x.copy()

    def _balance_inventory(self, name, index):
        if self.streaming:
            return float(self._step_weights((name,))[0] @ self.profiles[name])
        return float(self.inventory(name, index))

    def _balance_fluxes(self, name, steps):
        slots = slice(1, steps + 1)
        flux = self.boundary_flux(name, slots)
        return _flux_totals(flux.top_flux, flux.bottom_flux, self.nonlocal_exchange(name, slots))

    def inventory(self, elem, idx=slice(None)):
        """Return the areal amount at the selected stored times.

        Weight concentration by species capacity and control_volumes, or
        by water storage and flow volumes for a bound species. Units are
        substance amount per bulk area.
        An integer idx returns a NumPy scalar.
        Raises KeyError for an unknown species.
        """
        species = self.species[elem]
        if species.get('_water_flow'):
            flow = self.water_flow
            return flow.volume @ (flow.storage[:, idx] * species['concentration'][:, idx])
        weights = (desolver._control_volume_weights(self.N, self.dx)
                   if self._grid is None else self.control_volumes)
        return (weights * self._capacity(species)) @ species['concentration'][:, idx]

    def boundary_flux(self, elem, idx=slice(None), *, rate=False) -> desolver.BoundaryFlux:
        """Return boundary exchange over the transport steps ending at idx.

        Entry i covers (t[i-1], t[i]] and entry 0 is zero. Positive flux
        leaves the column, upward at the top and downward at the bottom.
        Amounts are in concentration times length per unit bulk area.
        Use rate=True for step-mean flux. Divide amounts by dt for unbound
        species and by the corresponding np.diff(flow.time) widths for bound
        species. Integer indices return floats and slices return copied arrays.
        integrate_one_timestep and solve record the amounts. Species with
        int_transport=False give zeros. Raises KeyError for unknown species.

        Dirichlet re-pins contribute to the diffusive amount. For a change
        in boundary conditions, call change_boundary_conditions before
        integrate_one_timestep(i) to include the pin in step i. Inventory
        closure is limited by the linear-solve residual, which increases
        with D*dt/dx**2. A relative tolerance of 1e-12 per step can be too
        tight for diffusion numbers above roughly 250.
        """
        species = self.species[elem]
        history = species['_boundary_history'][:4]
        if isinstance(idx, (slice, np.integer)) or type(idx) is int:
            values = np.asarray([side[idx] for side in history])
        else:
            values = np.asarray(history)[:, idx]
        if rate:
            values /= self._boundary_flux_widths(species, idx)
        if values.ndim == 1:
            return desolver.BoundaryFlux(*map(float, values))
        return desolver.BoundaryFlux(*values)

    def nonlocal_exchange(self, elem, idx=slice(None), *, rate=False):
        """Return outward-positive pore-water exchange per step or its mean rate.

        Entry zero is zero. Entry i covers (t[i-1], t[i]]. Integer indices
        return floats and slices return copied arrays.
        """
        species = self.species[elem]
        history = species['_boundary_history'][4]
        if type(idx) is bool:
            raise TypeError("nonlocal_exchange does not accept a boolean index")
        if isinstance(idx, (slice, np.integer)) or type(idx) is int:
            values = np.asarray(history[idx])
        else:
            values = np.asarray(history)[idx]
        if rate:
            width = self._boundary_flux_widths(species, idx) if self.streaming else self.dt
            values = values / width
        return float(values) if np.ndim(values) == 0 else values

    def _boundary_flux_widths(self, species, idx):
        if self.streaming:
            return np.array([1.0, self._last_step_width or 1.0])[idx]
        if species.get('_water_flow'):
            widths = np.concatenate(([1.0], np.diff(self.water_flow.time)))
            return widths[None, :][:, idx]
        return self.dt

    def _estimate_flux(self, elem, idx, order, at_top):
        """Return the outward boundary flux of the stored profile.

        The flux is kappa_b * (D * dC/dn -/+ w_b * C_b), where b is the
        boundary node and dC/dn is a one-sided difference along the inward
        direction, anchored at b.
        """
        species = self.species[elem]
        if species.get('_water_flow'):
            raise ValueError("estimate_flux_* uses constant theta and w; "
                             "use boundary_flux for species that follow a water flow")
        if (isinstance(order, bool) or not isinstance(order, (int, np.integer))
                or order not in _FLUX_STENCILS):
            raise ValueError(
                f"order must be one of 1, 2, 3, or 4, got {order!r}")
        if self.N <= order:
            raise ValueError(
                f"order={order} needs at least {order + 1} grid nodes, "
                f"the column has {self.N}")
        C, capacity = species['concentration'], self._capacity(species)
        node, step, advective_sign = (0, 1, -1) if at_top else (-1, -1, 1)
        if self._grid is None:
            coeffs, divisor = _FLUX_STENCILS[order]
            gradient = sum(coeff * C[node + step * k, idx]
                           for k, coeff in enumerate(coeffs)) / (divisor * self.dx)
        else:
            gradient = self._explicit_flux_gradient(C, idx, order, at_top)
        # w is a scalar or a per-node array, as in the transport matrices.
        w_node = np.broadcast_to(species['w'], capacity.shape)[node]
        D = species['D'] if np.ndim(species['D']) == 0 else np.asarray(species['D'])[node]
        return (capacity[node] * D * gradient
                + advective_sign * capacity[node] * w_node * C[node, idx])

    def _explicit_flux_gradient(self, C, idx, order, at_top):
        node, step = (0, 1) if at_top else (-1, -1)
        weights = inward_derivative_weights(self._grid, order, at_top)
        anchor = C[node, idx]
        return sum(weight * (C[node + step * k, idx] - anchor)
                   for k, weight in enumerate(weights, start=1))

    def estimate_flux_at_top(self, elem, idx=slice(None, None, None), order=4):
        """Estimate the flux leaving the column through the top boundary.

        Returns -J(0) with J = kappa * (-D * dC/dx + w * C), the diffusive
        plus advective flux, positive in +x (downward). Positive values leave
        the column (upward) and inflow is negative. kappa is carrier capacity
        and w is velocity, both evaluated at node 0. dC/dx is a one-sided finite difference of the stored
        profile over the order + 1 nodes next to the boundary. Units:
        substance amount per unit time and bulk area.

        Reactions and equilibrium can change the stored profile and make
        the estimate differ from the flux through the boundary during
        transport. With kinetic reactions, reduce dt along with dx to limit
        the splitting error.
        For the flux realised by the transport step use boundary_flux.

        Args:
            elem (str): name of the species
            idx (int, slice or array): index into the time axis of the
                stored concentrations (default: all stored times)
            order (int): accuracy order of the derivative, 1 to 4
                (default: 4)

        Returns:
            numpy scalar or array with the shape of concentration[0, idx]

        Raises:
            KeyError: elem is not a registered species.
            ValueError: the species follows a water flow, order is outside
                integers 1 to 4, or the grid has fewer than order + 1 nodes.
        """
        return self._estimate_flux(elem, idx, order, at_top=True)

    def estimate_flux_at_bottom(self,
                                elem,
                                idx=slice(None, None, None),
                                order=4):
        """Estimate the flux leaving the column through the bottom boundary.

        Returns J(L) with J = kappa * (-D * dC/dx + w * C), the diffusive
        plus advective flux, positive in +x (downward). Positive values leave
        the column (downward) and inflow is negative. kappa and w are evaluated
        at the last node. See estimate_flux_at_top for the derivative,
        the units, the arguments and the errors.
        For the flux realised by the transport step use boundary_flux.
        Raises ValueError for species that follow a water flow.
        """
        return self._estimate_flux(elem, idx, order, at_top=False)
