"""Module for batch experiments simulations (O-Dimensinal): reactions and
pH equlibrium simulations
"""
import numpy as np
import porousmedialab.desolver as desolver
from porousmedialab.dotdict import DotDict
from porousmedialab.lab import Lab, NumericalInstabilityError, _SLOT_FIELDS, _positive_int
from porousmedialab.plotting_mixins import BatchPlottingMixin


class Batch(BatchPlottingMixin, Lab):
    """Independent reaction cells with no spatial transport."""

    _stream_time_species = True
    _generated_slot_fields = _SLOT_FIELDS

    def __init__(self, tend, dt, ode_method='scipy', *, N=1, tstart=0,
                 rtol=desolver._SCIPY_RTOL, atol=desolver._SCIPY_ATOL,
                 scipy_method='LSODA', non_negative_rates=True, ode_max_substeps=4096,
                 negative_policy='clip', negative_tol=None, streaming=False,
                 reaction_backend='numpy', reaction_threads=1, units=None,
                 ph_coupling='operator_split'):
        """Initialize a closed reactor without spatial transport.

        Args:
            tend (float): end time of the simulation
            dt (float): timestep
            ode_method (str): ODE solver method. The default 'scipy' method
                uses one adaptive step size for all cells.
            N (int): number of independent cells (default: 1), fixed at
                construction.
            tstart (float): start time of the simulation (default: 0)
            rtol (float): relative tolerance of the SciPy and
                batched_stiff solvers (default: 1e-3)
            atol (float): absolute tolerance of the same solvers, in
                concentration units (default: 1e-6)
            scipy_method (str): solve_ivp method for scipy and the batched_stiff fallback.
                Choices are 'LSODA' (default), 'BDF', 'Radau', 'RK45', 'RK23'
                and 'DOP853'. 'scipy_sequential' supports 'LSODA' only.
            ode_max_substeps (int): attempts per node and solver pass
                (default: 4096).
            non_negative_rates (bool): True (default) sets negative rate
                values to zero. False keeps them for reversible kinetics.
            negative_policy (str): 'clip' (default), 'raise', or 'allow'.
            negative_tol (float or None): absolute negative tolerance in
                concentration units. None uses the solver tolerances and species scale.
            reaction_backend (str): 'numpy' (default) or 'compiled' for
                'batched_stiff'. See porousmedialab.reaction_backend to prepare
                the compiled engine. Engine fallback emits ReactionBackendWarning,
                a subclass of ReactionFallbackWarning.
            reaction_threads (int): compiled reaction threads (default: 1).
            ph_coupling (str): 'operator_split' (default) or 'implicit'
                charge balance during batched stiff reactions. Implicit mode
                requires total-form acids or read-only ions.
            units (mapping or None): declared 'time' and 'concentration'
                units, for example dict(time='d', concentration='umol/L').
                Used in plot labels, check(), mass_balance() and saved files.
        """
        super().__init__(tend, dt, tstart=tstart, rtol=rtol, atol=atol,
                         scipy_method=scipy_method,
                         non_negative_rates=non_negative_rates,
                         ode_max_substeps=ode_max_substeps,
                         negative_policy=negative_policy, negative_tol=negative_tol,
                         streaming=streaming, reaction_backend=reaction_backend,
                         reaction_threads=reaction_threads, units=units, ph_coupling=ph_coupling)
        self.N = _positive_int(N, 'N')
        self.ode_method = ode_method
        if ode_method == 'scipy_sequential':
            self._check_sequential_method()

    def _validate_reaction_per(self, reaction):
        if reaction.per is not None:
            raise ValueError(f"Reaction {reaction.name!r}: Batch has a single phase; per must be None")

    def _validate_rate_basis(self, per):
        if per is not None and (not isinstance(per, str) or per != 'aqueous'):
            raise ValueError("Batch has a single phase; per must be 'aqueous' or None")

    def add_species(self, name, init_conc, allow_negative=None, *, negative_policy=None,
                    atol=None):
        """Register a chemical species in the batch model.

        Args:
            name (string): name of the element. 'TIME' is reserved by the solver.
            init_conc (float or array): uniform scalar or one value per cell
            allow_negative (bool or None): True aliases negative_policy='allow'.
                'Temperature' is signed by default.
            negative_policy (str or None): 'clip', 'raise', or 'allow' overrides
                the model policy. None uses the legacy alias or the model policy.
            atol (float or None): absolute tolerance of this species in the
                adaptive reaction solvers and the negative check. None uses
                the model atol.
        """
        self._validate_species_name(name)
        signed, policy = self._species_negative_fields(name, allow_negative, negative_policy)
        atol = self._species_atol_input(name, atol)
        if self.N > 1:
            expected = (f"{name!r} initial concentration must be a real scalar or "
                        f"shape ({self.N},) for N={self.N}")
            try:
                init_conc = np.asarray(init_conc)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{expected}, got an input with no regular shape") from error
            if init_conc.dtype.kind not in 'iuf' or init_conc.shape not in ((), (self.N,)):
                raise ValueError(f"{expected}, got shape {init_conc.shape} and dtype {init_conc.dtype}")
        self._register_species(name, init_conc, signed, policy)
        if atol is not None:
            self.species[name]['atol'] = atol
        self._remember_seed(name)

    def _register_species(self, name, init_conc, allow_negative, negative_policy=None):
        self.species[name] = DotDict({})
        self.species[name]['init_conc'] = init_conc
        self.species[name]['concentration'] = np.zeros((self.N,
                                                           self.time.size))
        self.species[name]['alpha'] = np.zeros((self.N, self.time.size))
        self.species[name]['rates'] = np.zeros((self.N, self.time.size))
        self.species[name]['concentration'][:, 0] = self.species[name][
            'init_conc']
        self.profiles[name] = self.species[name]['concentration'][:, 0]
        if self.streaming:
            self.species[name]['concentration'][:, 1] = self.profiles[name]
        self.species[name]['int_transport'] = False
        self.species[name]['allow_negative'] = allow_negative
        self.species[name]['negative_policy'] = negative_policy
        self.dcdt[name] = '0'

    def pre_run_methods(self):
        self._assert_setup()
        if self.N > 1:
            for name, profile in self.profiles.items():
                if not np.isfinite(profile).all():
                    raise NumericalInstabilityError(
                        f"{name!r} has a non-finite initial concentration.", species=name)
        super().pre_run_methods()

    def integrate_one_timestep(self, i):
        """Summary

        Args:
            i (TYPE): Description
        """
        self._require_history("integrate_one_timestep")
        self._validate_ph_coupling()
        if i == 1:
            self.pre_run_methods()
        with self._record_history_step(i):
            self._operators(i, first=(i == 1))

    def _operators(self, i, first):
        self._start_reaction_clock(i)
        if self.ode_method == 'scipy':
            self.reactions_integrate_vectorized(i)
        elif self.ode_method == 'scipy_sequential':
            self.reactions_integrate_scipy(i)
        elif self.ode_method == 'batched_stiff':
            self.reactions_integrate_batched(i)
        else:
            self.reactions_integrate(i)
        if self.henry_law_equations:
            self.henry_equilibrium_integrate(i)
        if self._has_acid_base():
            self.acid_base_equilibrium_solve(i)

    def add_time_variable(self):
        """Refresh the internal TIME species used by time-dependent expressions."""
        self._assert_setup()
        self._require_initialization_stage('add_time_variable')
        self.species.pop('TIME', None)
        self._register_species('TIME', self.time[0], allow_negative=True)
        self.dcdt['TIME'] = '1'

    def reconstruct_rates(self):
        """Reconstruct rates with TIME taken from the model time grid."""
        self._require_history("reconstruct_rates")
        if 'TIME' in self.species:
            # A manually stepped run still owns its TIME history.
            return super().reconstruct_rates()
        self.species['TIME'] = DotDict(
            concentration=self.time[np.newaxis, :], allow_negative=True)
        try:
            return super().reconstruct_rates()
        finally:
            self.species.pop('TIME', None)

    def create_acid_base_system(self):
        """creates an object of acid-base system stores it as instance variable
        creates variable 'pH' with initial pH=7.
        """
        self._assert_setup()
        self._require_initialization_stage('create_acid_base_system')
        self.species.pop('pH', None)
        self.add_species(name='pH', init_conc=7)
        self.species['pH']['_signed_state'] = True
        self.acid_base_system = self._new_acid_base_system()
