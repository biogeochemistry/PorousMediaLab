""" PorousMediaLab super class. Contains all the main methods.
"""

from collections import ChainMap
from collections.abc import Mapping
from dataclasses import replace
from inspect import currentframe
import keyword
from numbers import Real
import time
import warnings

import numpy as np

import porousmedialab.desolver as desolver
import porousmedialab.equilibriumsolver as equilibriumsolver
import porousmedialab.phcalc as phcalc
from porousmedialab.dotdict import DotDict
import porousmedialab.saver as saver
from porousmedialab import reaction_ir, rosenbrock


_EXPRESSION_NAMESPACE = desolver.expression_namespace()
_RESERVED_SPECIES_NAMES = frozenset(
    ('t', 'y', 'dydt', 'y_2d', 'dydt_2d', 'conc_2d', 'TIME')
).union(_EXPRESSION_NAMESPACE, _EXPRESSION_NAMESPACE['__builtins__'])

# Lab.dynamic_functions entries owned by create_dynamic_functions.
_LEGACY_ODE_FUNCTION_KEYS = ('dydt_str', 'dydt', 'solver', 'depth_constants',
                             'dydt_vectorized_str', 'dydt_vectorized')
_BATCHED_FUNCTION_KEYS = ('batched_stiff', 'batched_stiff_fallback')
_ODE_FUNCTION_KEYS = _LEGACY_ODE_FUNCTION_KEYS + _BATCHED_FUNCTION_KEYS
_ACID_BASE_CONSTANT_KEYS = frozenset(('pKa', 'pKw', 'conc_to_molar'))


def _reaction_warning_stacklevel():
    frame = currentframe()
    level = 0
    while frame is not None and frame.f_globals.get('__name__', '').startswith('porousmedialab.'):
        level += 1
        frame = frame.f_back
    return max(1, level)


class NumericalInstabilityError(RuntimeError):
    """Raised when a simulation hits a floating point instability."""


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
    _acid_base_pKw = 14.0
    _conc_to_molar = 1.0
    _water_diagnostic_names = (None, None)
    _background_charge = None
    _acid_base_ready = False
    _acid_base_binding_ids = ()
    _constants_changed_in_run = False

    def __init__(self, tend, dt, tstart=0, *, rtol=desolver._SCIPY_RTOL,
                 atol=desolver._SCIPY_ATOL, scipy_method='LSODA',
                 non_negative_rates=True, ode_max_substeps=4096):
        """ init function

        initialize the lab class

        Arguments:
            tend {float} -- end time of computation
            dt {float} -- timestep

        Keyword Arguments:
            tstart {float} -- start time of computation (default: {0})
            rtol {float} -- relative tolerance of the SciPy and
                batched_stiff reaction solvers (default: {1e-3})
            atol {float} -- absolute tolerance of the same solvers, in
                concentration units (default: {1e-6})
            scipy_method {str} -- solve_ivp method for scipy and the batched_stiff fallback:
                'LSODA' (default), 'BDF', 'Radau', 'RK45', 'RK23' or
                'DOP853'. 'scipy_sequential' supports 'LSODA' only.
            ode_max_substeps {int} -- attempts per node and batched reaction call
                (default: 4096).
            non_negative_rates {bool} -- True (default) sets negative rate
                values to zero. False keeps them, for reversible kinetics.
        """

        self.tend = tend
        self.dt = dt
        self.time = build_regular_grid(tstart, tend, dt, "time")
        self.species = DotDict({})
        self.dynamic_functions = DotDict({})
        self.profiles = DotDict({})
        self.dcdt = DotDict({})
        self.rates = DotDict({})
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
        # Default spatial resolution; subclasses (Column, Batch) override this.
        self.N = 1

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
        """Absolute tolerance of the SciPy and batched_stiff reaction solvers."""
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
        """Maximum ROS3 attempts per node in one reaction call."""
        return self._ode_max_substeps

    @ode_max_substeps.setter
    def ode_max_substeps(self, value):
        self._ode_max_substeps = _positive_int(value, 'ode_max_substeps')

    @property
    def reaction_solver_stats(self):
        """Cumulative work for batched reaction calls since reset."""
        if self.ode_method == 'batched_stiff':
            return self._reaction_solver_stats
        return None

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

        Arguments:
            attr {str} -- name of the species

        Returns:
            DotDict -- DotDict of the requested species

        Raises:
            AttributeError: if ``attr`` is not a registered species.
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
        if self.__dict__.get('_acid_base_bindings'):
            excluded = (*_ODE_FUNCTION_KEYS, 'rates_vectorized', 'rates_vectorized_str')
            state['dynamic_functions'] = DotDict({
                key: value for key, value in self.dynamic_functions.items() if key not in excluded
            })
        return state

    def _validate_species_name(self, name):
        if (not isinstance(name, str) or not name.isidentifier()
                or keyword.iskeyword(name) or name.startswith('_')):
            raise ValueError(f"Invalid species name: {name!r}")
        if name in _RESERVED_SPECIES_NAMES:
            raise ValueError(f"Species name {name!r} is reserved by the solver")
        if name in self.species:
            raise ValueError(f"Species {name!r} is already registered")
        if name in self.__dict__.get('diagnostics', {}):
            raise ValueError(f"Diagnostic {name!r} is already registered")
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
        diverge (``Batch.add_species(name, init_conc)`` vs
        ``Column.add_species(theta, name, D, init_conc, bc_top_value,
        bc_top_type, bc_bot_value, bc_bot_type, ...)``).
        """
        raise NotImplementedError(
            "add_species must be implemented by a Lab subclass (e.g. Batch, Column)"
        )

    def transport_integrate(self, i):
        """Integrate the transport (advection-diffusion) step for timestep ``i``.

        Contract method: implemented by spatial models (``Column``). Zero-D
        models such as ``Batch`` have no transport and do not call this.
        """
        raise NotImplementedError(
            "transport_integrate is only defined for spatial models (e.g. Column)"
        )

    def integrate_one_timestep(self, i):
        """Advance the coupled system by one timestep ``i``.

        Contract method: each concrete model (``Batch``, ``Column``) defines its
        own transport/reaction/equilibrium ordering.
        """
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
        """concentrations and rate profiles in the
        hdf5 files
        """
        self.reconstruct_rates()
        concentrations = {k: v['concentration'] for k, v in self.species.items()}

        results = {}
        results['time'] = self.time
        results['concentrations'] = concentrations
        results['estimated_rates'] = self.estimated_rates
        results['rates'] = self.rates
        results['parameters'] = {k: str(v) for k, v in self.constants.items()}

        saver.save_dict_to_hdf5(results, filename)

    def solve(self, verbose=True):
        """ solves coupled PDEs

        Keyword Arguments:
            verbose {bool} -- if true verbose output (default: {True})
            with estimation of computational time etc.
        """

        self.reset()
        try:
            with np.errstate(invalid='raise'):
                for i in range(1, len(self.time)):
                    self.integrate_one_timestep(i)
                    if verbose:
                        self.estimate_time_of_computation(i)
        except FloatingPointError as inst:
            raise NumericalInstabilityError(
                "Numerical instability. Adjust dt and dx manually."
            ) from inst
        finally:
            # TIME is internal to the solve. Batch.reconstruct_rates rebuilds it.
            self.species.pop('TIME', None)
            self.dcdt.pop('TIME', None)
            self.profiles.pop('TIME', None)

    def estimate_time_of_computation(self, i):
        """ function estimates time required for computation

        uses first hundread of steps to estimate approximate
        time for computation of all steps

        Arguments:
            i {int} -- index of time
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
        for eq in self.henry_law_equations:
            aq, gas = self.species[eq['aq']], self.species[eq['gas']]
            theta_aq, theta_gas = self._phase_fractions(eq)
            aq['concentration'][:, i], gas['concentration'][:, i] = (
                equilibriumsolver.solve_partition_equilibrium(
                    aq['concentration'][:, i], gas['concentration'][:, i],
                    eq['Hcc'], theta_aq, theta_gas))
            for elem in (eq['gas'], eq['aq']):
                self.profiles[elem] = self.species[elem]['concentration'][:, i]
                if self.species[elem]['int_transport']:
                    # The next transport step enforces the boundary condition.
                    self._update_transport_rhs(elem)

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
        concentrations = self.species['pH']['concentration']
        guess = concentrations[:, i - 1] if i > 0 else None
        concentrations[:, i] = self._solve_acid_base_profile(
            i, guess, save_solution=(i == len(self.time) - 1))
        self.profiles['pH'] = concentrations[:, i]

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
        if aq in diagnostics or gas in diagnostics:
            raise ValueError("Henry partitioning requires species, not acid-base diagnostics.")

    def _validate_total(self, name):
        if name not in self.species:
            raise ValueError(f"Acid-base total or read-only ion {name!r} must be a registered species.")
        for component in self.acid_base_components:
            if name == component.get('total') or name in component['species']:
                raise ValueError(f"Species {name!r} is already in an acid-base component.")

    def add_ion(self, name, charge, *, read_only=False):
        """Register a nondissociating ion, optionally reading it without redistribution."""
        ion = phcalc.Neutral(charge=charge, conc=np.nan)
        component = {'species': [name], 'pH_object': ion}
        if read_only:
            self._validate_total(name)
            component.update(species=(), total=name, diagnostics=())
        else:
            self._validate_legacy_acid_base_names([name])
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
        acid = self._validated_acid(species, pKa, charge)
        if total is None:
            self._validate_legacy_acid_base_names(species)
            component = {'species': species, 'pH_object': acid}
        else:
            self._validate_total(total)
            self._validate_new_diagnostics(species)
            for name in species:
                self._add_diagnostic(name, total=total)
            component = {'species': (), 'total': total, 'diagnostics': tuple(species),
                         'pH_object': acid}
        self.acid_base_components.append(component)

    def add_background_charge(self, name):
        """Register one signed, nonreacting tracer with unit positive charge."""
        if self._background_charge is not None:
            raise ValueError("Only one background charge species may be registered.")
        self.add_ion(name, 1, read_only=True)
        self.species[name]['allow_negative'] = True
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
        except Exception:
            self._acid_base_pKw, self._conc_to_molar = previous
            for obj, state in (*component_states, (system, system_state)):
                vars(obj).clear()
                vars(obj).update(state)
            raise

    def _refresh_acid_base_constants(self):
        current_ph = self.profiles['pH']
        saved_ph = current_ph.copy()
        bindings = self._acid_base_bindings
        saved_bindings = {name: values.copy() for name, values in bindings.items()}
        try:
            pH = self._solve_acid_base_profile(None, current_ph, save_solution=True)
            self._update_acid_base_diagnostics(None, pH)
        except Exception:
            current_ph[:] = saved_ph
            for name, values in saved_bindings.items():
                bindings[name][:] = values
            raise
        self.profiles['pH'] = pH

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
        diagnostics = self.__dict__.get('diagnostics')
        if diagnostics:
            self._validate_diagnostic_expressions(diagnostics)
        for component in self.acid_base_components:
            if 'total' in component and component['total'] not in self.species:
                raise ValueError(f"Acid-base total or ion {component['total']!r} is unregistered.")
        for equation in self.henry_law_equations:
            self._validate_henry_diagnostics(equation['aq'], equation['gas'])
        background = self._background_charge
        if background is not None and not _is_zero_dcdt(self.dcdt.get(background)):
            raise ValueError("Background charge must have a zero reaction term.")

    def _validate_diagnostic_expressions(self, diagnostics):
        for namespace in (self.constants, self.functions, self.rates):
            for name in namespace:
                if name in diagnostics or name.startswith('_pml_'):
                    raise ValueError(f"Expression name {name!r} is reserved for acid-base diagnostics.")

    def acid_base_equilibrium_solve(self, i):
        """solves acid-base equilibrium equations

        Arguments:
            i {int} -- step in time
        """

        self.acid_base_solve_ph(i)
        self.acid_base_update_concentrations(i)

    def acid_base_update_concentrations(self, i):
        """Redistribute each acid-base component's total concentration across
        its species using the speciation fractions (alpha) at the current pH.

        Shared by Batch (N=1) and Column (N>1). ``np.atleast_2d`` normalises the
        alpha array so the same column indexing works whether ``alpha`` returns
        a 1-D array (single pH value, Batch) or a 2-D array (pH profile,
        Column). Components whose species allocate an ``alpha`` field (Batch)
        also get the fractions stored there.

        Arguments:
            i {int} -- step in time
        """
        pH = self.species['pH']['concentration'][:, i]
        for component in self.acid_base_components:
            if len(component['species']):
                self._redistribute_acid_base_species(i, pH, component)
        if self.__dict__.get('diagnostics'):
            self._update_acid_base_diagnostics(i, pH)

    def _redistribute_acid_base_species(self, i, pH, component):
        species = component['species']
        alphas = np.atleast_2d(component['pH_object'].alpha(pH))
        total = 0
        for name in species:
            total += self.species[name]['concentration'][:, i]
        for idx, name in enumerate(species):
            self.species[name]['concentration'][:, i] = total * alphas[:, idx]
            self.profiles[name] = self.species[name]['concentration'][:, i]
            if 'alpha' in self.species[name]:
                self.species[name]['alpha'][:, i] = alphas[:, idx]
            if self.species[name].get('int_transport'):
                self._update_transport_rhs(name)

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

    def _expression_constants(self):
        bindings = self.__dict__.get('_acid_base_bindings')
        return ChainMap(self.constants, bindings) if bindings else self.constants

    def _acid_base_histories(self):
        return {
            self._diagnostic_binding_name(name, d): d.get('alpha', d['concentration'])
            for name, d in self.__dict__.get('diagnostics', {}).items()
        }

    def init_rates_arrays(self):
        """allocates zero matrices for rates
        """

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

    def _allow_negative_species(self):
        """Set of species names exempt from the non-negative concentration floor.

        Populated from the per-species ``allow_negative`` flag set in
        ``add_species`` (auto-enabled for 'Temperature'). Used to keep signed
        state variables (e.g. sub-zero temperature) intact across every ODE path.
        """
        return {name for name, sp in self.species.items()
                if sp.get('allow_negative')}

    def create_dynamic_functions(self):
        """Refresh SciPy solvers and check the batched program structure.

        After a mid-run method switch, missing entries compile on demand.
        """
        self._drop_compiled(_LEGACY_ODE_FUNCTION_KEYS if self.ode_method == 'batched_stiff'
                            else _ODE_FUNCTION_KEYS)
        if self.ode_method == 'batched_stiff':
            self._batched_program()
        elif self.ode_method == 'scipy':
            self._compiled('dydt_vectorized', self._compile_vectorized_function)
        elif self.ode_method == 'scipy_sequential':
            self._compiled('solver', self._compile_sequential_functions)

    def _compile_sequential_functions(self):
        """Compile the single-point ODE function and its LSODA solver."""
        self._check_sequential_method()
        func_str = desolver.create_ode_function(
            self.species, self._expression_functions(), self._expression_constants(), self.rates, self.dcdt,
            non_negative_rates=self.non_negative_rates,
            allow_negative=self._allow_negative_species(), _runtime_scalars=True)
        self.dynamic_functions['dydt_str'] = func_str
        self.dynamic_functions['dydt'] = self._exec_ode_function(func_str, 'f')
        self.dynamic_functions['solver'] = desolver.create_solver(
            self.dynamic_functions['dydt'], rtol=self.rtol, atol=self.atol)
        self.dynamic_functions['depth_constants'] = desolver._depth_constants(
            self._expression_constants(), self.N)

    def _compile_vectorized_function(self):
        """Compile the point-major ODE function for all N points."""
        vec_func_str = desolver.create_vectorized_ode_function(
            self.species, self._expression_functions(), self._expression_constants(), self.rates, self.dcdt,
            self.N, non_negative_rates=self.non_negative_rates,
            allow_negative=self._allow_negative_species(), layout='point', _runtime_scalars=True)
        self.dynamic_functions['dydt_vectorized_str'] = vec_func_str
        self.dynamic_functions['dydt_vectorized'] = self._exec_ode_function(
            vec_func_str, 'f_vectorized')

    def _batched_program_key(self):
        signed = self._allow_negative_species()
        return (
            tuple((name, name in signed) for name in self.species),
            tuple((name, str(expr)) for name, expr in self._expression_functions().items()),
            tuple((name, str(expr)) for name, expr in self.rates.items()),
            tuple(sorted((name, str(expr)) for name, expr in self.dcdt.items())),
            frozenset(self._expression_constants()), self.non_negative_rates, self.N,
        )

    def _compile_batched(self):
        key = self._batched_program_key()
        try:
            program = reaction_ir.compile_reactions(
                self.species, self._expression_functions(), self._expression_constants(), self.rates, self.dcdt,
                N=self.N, non_negative_rates=self.non_negative_rates,
                allow_negative=self._allow_negative_species())
            classification = None
        except reaction_ir.UnsupportedReaction as exc:
            program, classification = None, (exc.reason, exc.location, str(exc))
        self.dynamic_functions['batched_stiff'] = key, program, classification

    def _batched_program(self):
        entry = self._compiled('batched_stiff', self._compile_batched)
        if entry[0] != self._batched_program_key():
            self._drop_compiled(_BATCHED_FUNCTION_KEYS)
            entry = self._compiled('batched_stiff', self._compile_batched)
        return entry

    def _batched_fallback_code(self):
        # Numeric bindings remain live. Other values use the same expression
        # source as SciPy and invalidate only the fallback when that source changes.
        sources = {
            name: None if isinstance(value, (int, float, complex, np.number, np.bool_, np.ndarray))
            else str(value)
            for name, value in self._expression_constants().items()
        }
        source_key = tuple(sources.items())
        cached = self.dynamic_functions.get('batched_stiff_fallback')
        if cached is not None and cached[0] == source_key:
            return cached[1]
        source = desolver._create_vectorized_ode_function(
            self.species, self._expression_functions(), sources, self.rates, self.dcdt,
            self.N, non_negative_rates=self.non_negative_rates,
            allow_negative=self._allow_negative_species(), layout='point',
            _live_constants=True)
        code = compile(source, '<pml-reaction-fallback>', 'exec')
        self.dynamic_functions['batched_stiff_fallback'] = source_key, code
        return code

    def _compiled(self, key, compile_function):
        """Reuse a cached entry or compile it from the current model state.

        A mid-run method switch compiles only the entries missing from the cache.
        """
        bindings = self.__dict__.get('_acid_base_bindings')
        if bindings:
            binding_ids = tuple(id(array) for array in bindings.values())
            if binding_ids != self._acid_base_binding_ids:
                self._drop_compiled()
                self._acid_base_binding_ids = binding_ids
        if key not in self.dynamic_functions:
            compile_function()
        return self.dynamic_functions[key]

    def reset(self):
        """Restore the initial profiles and per-step rate arrays."""
        self._reaction_solver_stats = None
        self._acid_base_ready = False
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
        self._constants_changed_in_run = False
        self._validate_acid_base_names()
        self.add_time_variable()
        if self._has_acid_base():
            self.create_acid_base_system()
            self.acid_base_equilibrium_solve(0)
        self.create_dynamic_functions()
        self.init_rates_arrays()
        self._acid_base_ready = self._has_acid_base()

    def change_concentration_profile(self, element, i, new_profile):
        """change concentration in profile vectors

        Arguments:
            element {str} -- name of the element
            i {int} -- step in time
            new_profile {np.array} -- vector of new concetrations
        """

        species = self.species[element]
        if species['int_transport'] and self._is_equilibrium_species(element):
            species['concentration'][:, i] = new_profile
            self.profiles[element] = species['concentration'][:, i]
            self._update_transport_rhs(element)
        else:
            self.profiles[element] = new_profile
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
        C_new, rates_per_elem, rates_per_rate = desolver.ode_integrate(
            self.profiles,
            self.dcdt,
            self.rates,
            self._expression_constants(),
            self.dt,
            solver=self.ode_method,
            functions=self._expression_functions(),
            non_negative_rates=self.non_negative_rates)

        # init_rates_arrays() (run in pre_run_methods before the first
        # integration) pre-allocates estimated_rates for every rate, so these
        # keys are guaranteed to exist; a missing key now surfaces as a real
        # error instead of being silently swallowed.
        for rate_name in rates_per_rate:
            self.estimated_rates[rate_name][:, i - 1] = rates_per_rate[rate_name]

        allow_negative = self._allow_negative_species()
        for element in C_new:
            if element not in allow_negative:
                # the concentration should be positive
                C_new[element][C_new[element] < 0] = 0
            self.profiles[element] = C_new[element]
            self.species[element]['concentration'][:, i] = self.profiles[
                element]
            self.species[element]['rates'][:, i] = rates_per_elem[
                element] / self.dt
            self._refresh_transport_after_reaction(element, i)

    def reactions_integrate_scipy(self, i):
        """integrates ODE of reactions

        Arguments:
            i {int} -- step in time
        """

        species_names = list(self.species)
        yinit = np.empty(len(species_names))
        result = np.empty((len(species_names), self.N))
        solver = self._compiled('solver', self._compile_sequential_functions)
        constants = self.dynamic_functions['dydt'].__globals__['_pml_constants']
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
                    yinit[idx] = self.profiles[name][point]
                result[:, point] = desolver.ode_integrate_scipy(solver, yinit, self.dt)
        finally:
            constants.update(depth_constants)

        result = self._clip_reaction_concentrations(species_names, result)
        for idx, element in enumerate(species_names):
            self.species[element]['concentration'][:, i] = result[idx]
            self.profiles[element] = self.species[element]['concentration'][:, i]
            self._refresh_transport_after_reaction(element, i)

    def reactions_integrate_vectorized(self, i):
        """Integrates ODE of reactions using vectorized solver.

        Solves all N spatial points in one solve_ivp call from 0 to the
        current ``self.dt``. The state is point-major: entry ``p * S + s``
        holds species ``s`` at point ``p``. Expressions in rates, dcdt and
        functions must be pointwise, so the Jacobian is block diagonal. For
        multi-point columns LSODA uses the bandwidth ``S - 1``, and BDF and
        Radau use the block sparsity pattern.

        Arguments:
            i: step in time
        """
        dydt = self._compiled('dydt_vectorized', self._compile_vectorized_function)
        dydt.__globals__['_pml_constants'].update(
            desolver._runtime_constant_values(self._expression_constants()))
        species_names = list(self.species)
        initial_conc = np.empty((self.N, len(species_names)))
        for idx, name in enumerate(species_names):
            initial_conc[:, idx] = self.profiles[name]
        result_flat = desolver.ode_integrate_vectorized(
            dydt, initial_conc.ravel(), self.dt, method=self.scipy_method,
            rtol=self.rtol, atol=self.atol, **self._reaction_jacobian_options())

        # (N, S) result viewed as (S, N) for the per-species clip and storage.
        result = self._clip_reaction_concentrations(
            species_names, result_flat.reshape(self.N, -1).T)

        # Update species dictionaries with new concentrations
        for idx, name in enumerate(species_names):
            self.species[name]['concentration'][:, i] = result[idx, :]
            self.profiles[name] = result[idx, :]
            self._refresh_transport_after_reaction(name, i)

    def _batched_fallback(self, initial, key, classification, work):
        reason, location, message = classification
        classifications = self.__dict__.setdefault('_reaction_fallback_warnings', set())
        notice = (key, reason, location)
        if notice not in classifications:
            warnings.warn(
                f"batched_stiff: {message}. Using scipy/{self.scipy_method}.",
                desolver.ReactionFallbackWarning, stacklevel=_reaction_warning_stacklevel())
            classifications.add(notice)
        code = self._batched_fallback_code()
        dydt = self._exec_ode_function(code, 'f_vectorized', live_constants=True)

        def counted_rhs(t, y):
            work.rhs_calls += 1
            work.rhs_node_evals += self.N
            return dydt(t, y)

        result = desolver.ode_integrate_vectorized(
            counted_rhs, np.ascontiguousarray(initial.T).ravel(), self.dt,
            method=self.scipy_method, rtol=self.rtol, atol=self.atol,
            **self._reaction_jacobian_options())
        return result.reshape(self.N, -1).T

    def _record_reaction_stats(self, work, route, reason, raw, clipped):
        previous = self._reaction_solver_stats or rosenbrock.ReactionSolverStats()
        counters = {
            name: value + getattr(previous, name)
            for name, value in vars(work).items()
        }
        counters['max_node_attempts'] = max(previous.max_node_attempts, work.max_node_attempts)
        correction = np.abs(clipped - raw)
        self._reaction_solver_stats = replace(
            previous, calls=previous.calls + 1,
            fallback_calls=previous.fallback_calls + int(reason is not None),
            last_route=route, last_fallback_reason=reason,
            clipped_entries=previous.clipped_entries + int(np.count_nonzero(correction)),
            max_clip_correction=max(previous.max_clip_correction, float(correction.max(initial=0))),
            **counters)

    def _solve_batched_reactions(self, initial, key, program, classification):
        work = rosenbrock._Work()
        if classification is None:
            try:
                constants = self._expression_constants()
                reaction_ir.validate_constants(constants, self.N)
                result, work = rosenbrock.integrate(
                    program, initial, self.dt, constants, rtol=self.rtol,
                    atol=self.atol, max_attempts=self.ode_max_substeps, counts=work)
                return result, work, 'ros3', None
            except reaction_ir.UnsupportedReaction as exc:
                classification = exc.reason, exc.location, str(exc)
            except rosenbrock.SingularTangent as exc:
                name = tuple(self.species)[exc.row]
                location = f'dcdt[{name!r}]'
                reason = 'singular_analytical_jacobian'
                classification = reason, location, f'{reason} at {location} ({exc})'
        result = self._batched_fallback(initial, key, classification, work)
        reason, location, _ = classification
        return result, work, f'scipy/{self.scipy_method}', f'{reason} at {location}'

    def reactions_integrate_batched(self, i):
        """Advance all reaction nodes, then clip and commit the complete result."""
        names = tuple(self.species)
        initial = np.asarray([self.profiles[name] for name in names], dtype=float)
        initial = initial.reshape(len(names), self.N)
        raw, work, route, reason = self._solve_batched_reactions(initial, *self._batched_program())
        result = self._clip_reaction_concentrations(names, raw)
        self._record_reaction_stats(work, route, reason, raw, result)
        for idx, name in enumerate(names):
            self.species[name]['concentration'][:, i] = result[idx]
            self.profiles[name] = result[idx]
            self._refresh_transport_after_reaction(name, i)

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
        """Clip the SciPy result while preserving signed species."""
        allow_negative = self._allow_negative_species()
        lower_bounds = np.array([
            -desolver.CONCENTRATION_CLIP_MAX if name in allow_negative
            else desolver.CONCENTRATION_CLIP_MIN
            for name in species_names
        ])
        return np.clip(concentrations, lower_bounds[:, None], desolver.CONCENTRATION_CLIP_MAX)

    def reconstruct_rates(self):
        """Evaluate reaction rates and concentration changes after a run."""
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
        rates_vec_str = desolver.create_vectorized_rate_function(
            self.species, self._expression_functions(), self._expression_constants(), self.rates,
            self.N, non_negative_rates=self.non_negative_rates,
            allow_negative=self._allow_negative_species(), _runtime_scalars=True)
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
        constants = dict(self.constants)
        for name, values in desolver._depth_constants(constants, self.N).items():
            constants[name] = values[:, None]
        conc = {name: species['concentration'] for name, species in self.species.items()}
        constants.update(self._acid_base_histories())
        functions = desolver._ordered_functions(self._expression_functions())
        rates = desolver._evaluate_rates(
            functions, self.rates, {**constants, **conc}, self.non_negative_rates)
        for name, rate in rates.items():
            self.estimated_rates[name][:, :] = rate
