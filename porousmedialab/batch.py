"""Module for batch experiments simulations (O-Dimensinal): reactions and
pH equlibrium simulations
"""
import numpy as np
import porousmedialab.desolver as desolver
import porousmedialab.phcalc as phcalc
from porousmedialab.dotdict import DotDict
from porousmedialab.lab import Lab
from porousmedialab.plotting_mixins import BatchPlottingMixin


class Batch(BatchPlottingMixin, Lab):
    """The batch experiments simulations

    Attributes:
        acid_base_system (obj): object of acid-base system
        N (int): spatial resolution (=1)
        plot (TYPE):
        plot_delta (TYPE): Description
        plot_deltas (TYPE): Description
        plot_fractions (TYPE): Description
        plot_profiles (TYPE): Description
        plot_rate (TYPE): Description
        plot_rates (TYPE): Description
    """

    def __init__(self, tend, dt, ode_method='scipy', *, tstart=0,
                 rtol=desolver._SCIPY_RTOL, atol=desolver._SCIPY_ATOL,
                 scipy_method='LSODA', non_negative_rates=True, ode_max_substeps=4096):
        """Initialize a closed reactor without spatial transport.

        Args:
            tend (float): end time of the simulation
            dt (float): timestep
            ode_method (str): ODE solver method
            tstart (float): start time of the simulation (default: 0)
            rtol (float): relative tolerance of the SciPy and
                batched_stiff solvers (default: 1e-3)
            atol (float): absolute tolerance of the same solvers, in
                concentration units (default: 1e-6)
            scipy_method (str): solve_ivp method for scipy and the batched_stiff fallback.
                Choices are 'LSODA' (default), 'BDF', 'Radau', 'RK45', 'RK23'
                and 'DOP853'. 'scipy_sequential' supports 'LSODA' only.
            ode_max_substeps (int): attempts per node and batched reaction call
                (default: 4096).
            non_negative_rates (bool): True (default) sets negative rate
                values to zero. False keeps them for reversible kinetics.
        """
        super().__init__(tend, dt, tstart=tstart, rtol=rtol, atol=atol,
                         scipy_method=scipy_method,
                         non_negative_rates=non_negative_rates,
                         ode_max_substeps=ode_max_substeps)
        self.N = 1
        self.ode_method = ode_method
        if ode_method == 'scipy_sequential':
            self._check_sequential_method()

    def add_species(self, name, init_conc, allow_negative=False):
        """Register a chemical species in the batch model.

        Args:
            name (string): name of the element. 'TIME' is reserved by the solver.
            init_conc (float): initial concentration
            allow_negative (bool): if True, the species is exempt from the
                non-negative concentration floor (it may stay below zero). The
                name 'Temperature' is auto-enrolled for backward compatibility.
        """
        self._validate_species_name(name)
        self._register_species(name, init_conc, allow_negative)

    def _register_species(self, name, init_conc, allow_negative):
        self.species[name] = DotDict({})
        self.species[name]['init_conc'] = init_conc
        self.species[name]['concentration'] = np.zeros((self.N,
                                                           self.time.size))
        self.species[name]['alpha'] = np.zeros((self.N, self.time.size))
        self.species[name]['rates'] = np.zeros((self.N, self.time.size))
        self.species[name]['concentration'][:, 0] = self.species[name][
            'init_conc']
        self.profiles[name] = self.species[name]['concentration'][:, 0]
        self.species[name]['int_transport'] = False
        self.species[name]['allow_negative'] = allow_negative or (name == 'Temperature')
        self.dcdt[name] = '0'

    def integrate_one_timestep(self, i):
        """Summary

        Args:
            i (TYPE): Description
        """
        if i == 1:
            self.pre_run_methods()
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
        if self.acid_base_components:
            self.acid_base_equilibrium_solve(i)

    def add_time_variable(self):
        """Refresh the internal TIME species used by time-dependent expressions."""
        self.species.pop('TIME', None)
        self._register_species('TIME', self.time[0], allow_negative=True)
        self.dcdt['TIME'] = '1'

    def reconstruct_rates(self):
        """Reconstruct rates with TIME taken from the model time grid."""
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
        self.species.pop('pH', None)
        self.add_species(name='pH', init_conc=7)
        self.acid_base_system = phcalc.System(
            *[c['pH_object'] for c in self.acid_base_components])
