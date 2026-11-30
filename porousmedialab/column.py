import numpy as np
import numexpr as ne
from pathlib import Path

import porousmedialab.desolver as desolver
import porousmedialab.phcalc as phcalc
from porousmedialab.dotdict import DotDict
from porousmedialab.lab import Lab, build_regular_grid
from porousmedialab.plotting_mixins import ColumnPlottingMixin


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


def _is_zero_dcdt(expression):
    """Return True for a literal zero dcdt entry such as '0', '0.0' or 0."""
    try:
        return float(expression) == 0.0
    except (TypeError, ValueError):
        return False


class Column(ColumnPlottingMixin, Lab):
    """Column module solves Advection-Diffusion-Reaction Equation
    in porous media"""

    def __init__(self, length, dx, tend, dt, w=0, ode_method='scipy',
                 numexpr_threads=None, *, tstart=0, splitting='lie',
                 rtol=desolver._SCIPY_RTOL, atol=desolver._SCIPY_ATOL,
                 scipy_method='LSODA', non_negative_rates=True):
        """ initializing the domain of the column model

        Arguments:
            length {float} -- the length of the domain
            dx {float} -- mesh size
            tend {float} -- time of simulation
            dt {float} -- timestep in the model

        Keyword Arguments:
            w {float} -- default advective flux for all species (default: {0})
            ode_method {str} -- method to solve ode (default: {'scipy'})
            numexpr_threads {int} -- optional numexpr thread count
            tstart {float} -- start time of the simulation (default: {0})
            splitting {str} -- 'lie' (default) applies equilibrium after
                transport and after the reaction step. 'strang' uses half
                reaction steps around transport and is second order in time
                for transport with kinetics alone. With 'strang', directly
                assigned boundary values (such as species['A'].bc_top_value)
                take effect one step earlier than with 'lie'. The 'rk4' and
                'butcher5' solvers store the mean of the two half-step rates
                in rates and estimated_rates.
            rtol {float} -- relative tolerance of the 'scipy' and
                'scipy_sequential' reaction solvers (default: {1e-3})
            atol {float} -- absolute tolerance of the same solvers, in
                concentration units (default: {1e-6})
            scipy_method {str} -- solve_ivp method of ode_method='scipy':
                'LSODA' (default), 'BDF', 'Radau', 'RK45', 'RK23' or
                'DOP853'. 'scipy_sequential' supports 'LSODA' only.
            non_negative_rates {bool} -- True (default) sets negative rate
                values to zero. False keeps them, for reversible kinetics.
        """
        self.splitting = splitting
        if numexpr_threads is not None:
            if numexpr_threads <= 0:
                raise ValueError(
                    f"numexpr_threads must be positive, got {numexpr_threads}"
                )
            ne.set_num_threads(numexpr_threads)
        super().__init__(tend, dt, tstart=tstart, rtol=rtol, atol=atol,
                         scipy_method=scipy_method,
                         non_negative_rates=non_negative_rates)
        self.x = build_regular_grid(0, length, dx, "space")
        self.N = self.x.size
        self.length = length
        self.dx = dx
        self.w = w
        self.ode_method = ode_method
        if ode_method == 'scipy_sequential':
            self._check_sequential_method()

    @property
    def splitting(self):
        """Operator splitting scheme for transport and reactions."""
        return self._splitting

    @splitting.setter
    def splitting(self, value):
        if not isinstance(value, str) or value not in ('lie', 'strang'):
            raise ValueError(f"splitting must be 'lie' or 'strang', got {value!r}")
        self._splitting = value

    def add_species(self,
                    theta,
                    name,
                    D,
                    init_conc,
                    bc_top_value,
                    bc_top_type,
                    bc_bot_value,
                    bc_bot_type,
                    w=None,
                    int_transport=True,
                    allow_negative=False):
        """add chemical compund to the column model with boundary
        conditions

        A 'neumann' or 'flux' inlet (top w > 0 or bottom w < 0) can grow
        spuriously at cell Pe = |w|*dx/D > 2 with a Dirichlet or closed
        outlet. Use 'danckwerts' for inlets.

        Arguments:
            theta {numpy.array} -- porosity or 1 minus porosity
            name {str} -- name of the element. 'TIME' is reserved by the solver.
            D {float} -- total diffusion
            init_conc {float or numpy.array} -- initial concentration
            bc_top_value {float} -- concentration for 'dirichlet'/'constant',
                inward diffusive flux (-theta*D*dC/dx) for 'neumann'/'flux',
                or inward total flux (-theta*D*dC/dx + theta*w*C) for
                'danckwerts'/'total_flux'. Depth x increases downward.
            bc_top_type {str or None} -- top boundary type. None is valid
                only with int_transport=False.
            bc_bot_value {float} -- concentration or inward flux as above.
                Inward flux at the bottom is positive upward. Zero Neumann
                flux allows advective exchange. Zero Danckwerts flux closes
                the boundary.
            bc_bot_type {str or None} -- bottom boundary type. None is valid
                only with int_transport=False.

        Keyword Arguments:
            w {float} -- advective term for this element (default: column value)
            int_transport {bool} -- integrate transport? (default: {True})
            allow_negative {bool} -- exempt this species from the non-negative
                concentration floor (default: False; 'Temperature' auto-enrolled)
        """
        self._validate_species_name(name)
        self.species[name] = DotDict({})
        self.species[name]['bc_top_value'] = bc_top_value
        self.species[name]['bc_top_type'] = _lower_bc_type(bc_top_type)
        self.species[name]['bc_bot_value'] = bc_bot_value
        self.species[name]['bc_bot_type'] = _lower_bc_type(bc_bot_type)
        self.species[name]['theta'] = np.ones((self.N)) * theta
        self.species[name]['D'] = D
        self.species[name]['init_conc'] = init_conc
        self.species[name]['concentration'] = np.zeros((self.N,
                                                           self.time.size))
        self.species[name]['rates'] = np.zeros((self.N, self.time.size))
        self.species[name]['concentration'][:, 0] = self.species[name][
            'init_conc']
        self.profiles[name] = self.species[name]['concentration'][:, 0]
        if w is None or w is False:
            self.species[name]['w'] = self.w
        else:
            self.species[name]['w'] = w
        self.species[name]['int_transport'] = int_transport
        self.species[name]['allow_negative'] = allow_negative or (name == 'Temperature')
        if int_transport:
            self.template_AL_AR(name)
            self.update_matrices_due_to_bc(name, 0)
        self.dcdt[name] = '0'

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
        directory = Path(directory)
        for elem in self.species:
            init_values = np.loadtxt(directory / f'{elem}.csv', delimiter=',')
            init_conc_at_x = init_values[:, 1]
            x = init_values[:, 0]
            init_conc = np.interp(self.x, x, init_conc_at_x)
            self.species[elem]['init_conc'] = init_conc
            self.species[elem]['concentration'][:, 0] = self.species[elem]['init_conc']
            self.profiles[elem] = self.species[elem]['concentration'][:, 0]
            # Only transported species have AL/AR/LU matrices to rebuild; a
            # no-transport / D=0 species (e.g. pH or an immobile species) would
            # raise in create_template_AL_AR. Mirror the add_species guard.
            if self.species[elem]['int_transport']:
                self.template_AL_AR(elem)
                self.update_matrices_due_to_bc(elem, 0)

    def change_boundary_conditions(self, element, i, bc_top_value, bc_top_type,
                                   bc_bot_value, bc_bot_type):
        """Methods checks if boundary conditions are changed and if yes
        generates new matrices for solving PDE
        """

        if (self.species[element].bc_top_type != bc_top_type.lower()
                or self.species[element].bc_top_value != bc_top_value
                or self.species[element].bc_bot_type != bc_bot_type.lower()
                or self.species[element].bc_bot_value != bc_bot_value):
            print("Boundary conditions changed for {} at time {}".format(
                element, self.time[i]))
            self.species[element].bc_top_type = bc_top_type.lower()
            self.species[element].bc_top_value = bc_top_value
            self.species[element].bc_bot_type = bc_bot_type.lower()
            self.species[element].bc_bot_value = bc_bot_value
            self.template_AL_AR(element)
            if self.splitting == 'strang':
                self._refresh_transport_after_reaction(element, i)
            else:
                self.update_matrices_due_to_bc(element, i)

    def template_AL_AR(self, element):
        """creates the templates of matrices for linear algebra solutions

        Arguments:
            element {str} -- name of the element for which it creates AL,AR
        """
        self.species[element]['AL'], self.species[
            element]['AR'] = desolver.create_template_AL_AR(
                self.species[element]['theta'], self.species[element]['D'],
                self.species[element]['w'],
                self.species[element]['bc_top_type'],
                self.species[element]['bc_bot_type'], self.dt, self.dx, self.N)
        # Cache the LU factorization of the (now-constant) AL. This single
        # rebuild point is reached by add_species, load_initial_conditions, and
        # change_boundary_conditions, so the cache stays consistent with AL.
        self.species[element]['AL_lu'] = desolver.factorize_transport_matrix(
            self.species[element]['AL'])

    def update_matrices_due_to_bc(self, element, i):
        """updating the matrices due to boundary conditions

        Arguments:
            element {str} -- name of the element
            i {int} -- number of the step
        """
        species = self.species[element]
        # Dirichlet conditions modify the profile. It may be a view of history.
        profile, species['B'] = desolver.update_matrices_due_to_bc(
            species['AR'], self.profiles[element].copy(), species['theta'],
            species['D'], species['w'], species['bc_top_type'],
            species['bc_top_value'], species['bc_bot_type'],
            species['bc_bot_value'], self.dt, self.dx, self.N)

        self.profiles[element] = profile
        species['concentration'][:, i] = profile

    def _update_transport_rhs(self, element):
        """Rebuild the transport right-hand side without changing concentrations."""
        species = self.species[element]
        # Dirichlet conditions pin the input in place. Copy the profile to
        # preserve speciation and avoid adding mass on mixed-BC re-runs.
        _, species['B'] = desolver.update_matrices_due_to_bc(
            species['AR'], self.profiles[element].copy(), species['theta'],
            species['D'], species['w'], species['bc_top_type'],
            species['bc_top_value'], species['bc_bot_type'],
            species['bc_bot_value'], self.dt, self.dx, self.N)

    def reset(self):
        """Restore the initial profiles and rebuild the transport right-hand sides."""
        super().reset()
        for element, species in self.species.items():
            if species.get('int_transport'):
                self._update_transport_rhs(element)

    def add_time_variable(self):
        # for now we just added it in the batch system. Not sure if we
        # need it here.
        pass

    def create_acid_base_system(self):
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
        self.acid_base_system = phcalc.System(
            *[c['pH_object'] for c in self.acid_base_components])

    def _has_reactions(self):
        """Return True when rates or non-zero dcdt expressions need integrating."""
        return bool(self.rates) or not all(
            _is_zero_dcdt(expression) for expression in self.dcdt.values())

    def integrate_one_timestep(self, i):
        """Advance one step and apply equilibrium to the stored result."""
        if i < 2:
            self.pre_run_methods()
        reacting = self._has_reactions()
        if reacting and self.splitting == 'strang':
            self._strang_step(i)
            return
        self.transport_integrate(i)
        self._equilibrate(i)
        if reacting:
            self._integrate_reactions(i)
            self._equilibrate(i)

    def transport_integrate(self, i):
        """Integrate transport and carry immobile species into this step."""
        for element, species in self.species.items():
            if species['int_transport']:
                self.transport_integrate_one_element(element, i)
            else:
                species['concentration'][:, i] = self.profiles[element]

    def transport_integrate_one_element(self, element, i):
        # Reuse the cached LU factorization of AL (see template_AL_AR) instead of
        # re-factorizing every timestep; only the right-hand side B changes.
        self.profiles[element] = self.species[element]['AL_lu'].solve(
            self.species[element]['B'])
        self.species[element]['concentration'][:, i] = self.profiles[element]
        self.update_matrices_due_to_bc(element, i)

    def _equilibrate(self, i, *, henry=True):
        """Apply Henry partitioning followed by acid-base speciation."""
        if henry and self.henry_law_equations:
            self.henry_equilibrium_integrate(i)
        if self.acid_base_components:
            self.acid_base_equilibrium_solve(i)

    def _integrate_reactions(self, i):
        if self.ode_method == 'scipy':
            self.reactions_integrate_vectorized(i)
        elif self.ode_method == 'scipy_sequential':
            self.reactions_integrate_scipy(i)
        else:
            self.reactions_integrate(i)

    def _strang_step(self, i):
        """Use two half reaction steps around one full transport step."""
        self._half_reaction_step(i, initial=(i == 1))
        first_half = [rate.copy() for rate in self._reaction_rate_columns(i)]
        self.transport_integrate(i)
        self._equilibrate(i)
        self._half_reaction_step(i)
        # Store the average reaction rate over the full step.
        for rate, first in zip(self._reaction_rate_columns(i), first_half):
            rate += first
            rate /= 2

    def _half_reaction_step(self, i, *, initial=False):
        """Integrate half a reaction step and restore equilibrium."""
        dt = self.dt
        self.dt = dt / 2
        try:
            self._integrate_reactions(i)
        finally:
            self.dt = dt
        # Reaction integration refreshed the transport RHS with the half step.
        for element, species in self.species.items():
            if species['int_transport']:
                self._update_transport_rhs(element)
        # Defer the initial Henry partitioning until after the first transport step.
        self._equilibrate(i, henry=not initial)

    def _reaction_rate_columns(self, i):
        """Return views of the rate columns the explicit solvers write."""
        if self.ode_method in ('scipy', 'scipy_sequential'):
            return []
        return ([species['rates'][:, i] for species in self.species.values()]
                + [rate[:, i - 1] for rate in self.estimated_rates.values()])

    def _phase_fractions(self, eq):
        """Return the species theta arrays for a partition equation."""
        return self.species[eq['aq']]['theta'], self.species[eq['gas']]['theta']

    def _validate_gas_water_ratio(self, ratio):
        raise ValueError("gas_water_ratio applies to Batch; Column takes the "
                         "phase volume fractions from species theta")

    def _estimate_flux(self, elem, idx, order, at_top):
        """Return the outward boundary flux of the stored profile.

        The flux is theta_b * (D * dC/dn -/+ w_b * C_b), where b is the
        boundary node and dC/dn is a one-sided difference along the inward
        direction, anchored at b.
        """
        species = self.species[elem]
        if (isinstance(order, bool) or not isinstance(order, (int, np.integer))
                or order not in _FLUX_STENCILS):
            raise ValueError(
                f"order must be one of 1, 2, 3, or 4, got {order!r}")
        if self.N <= order:
            raise ValueError(
                f"order={order} needs at least {order + 1} grid nodes, "
                f"the column has {self.N}")
        C, theta = species['concentration'], species['theta']
        coeffs, divisor = _FLUX_STENCILS[order]
        node, step, advective_sign = (0, 1, -1) if at_top else (-1, -1, 1)
        gradient = sum(coeff * C[node + step * k, idx]
                       for k, coeff in enumerate(coeffs)) / (divisor * self.dx)
        # w is a scalar or a per-node array, as in the transport matrices.
        w_node = np.broadcast_to(species['w'], theta.shape)[node]
        return (theta[node] * species['D'] * gradient
                + advective_sign * theta[node] * w_node * C[node, idx])

    def estimate_flux_at_top(self, elem, idx=slice(None, None, None), order=4):
        """Estimate the flux leaving the column through the top boundary.

        Returns -J(0) with J = theta * (-D * dC/dx + w * C), the diffusive
        plus advective flux, positive in +x (downward). Positive values leave
        the column (upward) and inflow is negative. theta and w are the values
        at node 0. dC/dx is a one-sided finite difference of the stored
        profile over the order + 1 nodes next to the boundary. Units:
        concentration * length / time, per unit bulk area.

        Reactions and equilibrium can change the stored profile and make
        the estimate differ from the flux through the boundary during
        transport. With kinetic reactions, reduce dt along with dx to limit
        the splitting error.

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
            ValueError: order is not an integer from 1 to 4, or the grid has
                fewer than order + 1 nodes.
        """
        return self._estimate_flux(elem, idx, order, at_top=True)

    def estimate_flux_at_bottom(self,
                                elem,
                                idx=slice(None, None, None),
                                order=4):
        """Estimate the flux leaving the column through the bottom boundary.

        Returns J(L) with J = theta * (-D * dC/dx + w * C), the diffusive
        plus advective flux, positive in +x (downward). Positive values leave
        the column (downward) and inflow is negative. theta and w are the
        values at the last node. See estimate_flux_at_top for the derivative,
        the units, the arguments and the errors.
        """
        return self._estimate_flux(elem, idx, order, at_top=False)
