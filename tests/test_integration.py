"""Integration tests for multi-species reactive transport simulations.

These tests validate the mathematical correctness of simulations by comparing
against analytical solutions or known conservation laws.
"""

import warnings

import pytest
import numpy as np
from numpy.testing import assert_allclose

from tests.physics_helpers import cell_widths, integrate_profiles
from porousmedialab import desolver
from porousmedialab.batch import Batch
from porousmedialab.column import Column


class TestMassConservation:
    """Tests that verify mass conservation in closed systems."""

    def test_batch_first_order_decay_total_mass(self):
        """In A -> B reaction, total mass (A + B) should be conserved."""
        batch = Batch(tend=10.0, dt=0.01)
        batch.add_species(name='A', init_conc=1.0)
        batch.add_species(name='B', init_conc=0.0)
        batch.constants['k'] = 0.5
        batch.rates['decay'] = 'k * A'
        batch.dcdt['A'] = '-decay'
        batch.dcdt['B'] = 'decay'
        batch.solve(verbose=False)

        # Total mass should be conserved
        # Concentration array shape is (N, time_steps) where N=1 for Batch
        total_initial = 1.0  # A=1, B=0
        total_final = batch.species['A']['concentration'][0, -1] + batch.species['B']['concentration'][0, -1]
        assert_allclose(total_final, total_initial, rtol=1e-3)

    def test_batch_reversible_reaction_equilibrium(self):
        """A <-> B should reach equilibrium K = k_f/k_r."""
        batch = Batch(tend=50.0, dt=0.01)
        batch.add_species(name='A', init_conc=1.0)
        batch.add_species(name='B', init_conc=0.0)
        batch.constants['kf'] = 0.2  # Forward rate
        batch.constants['kr'] = 0.1  # Reverse rate
        batch.rates['forward'] = 'kf * A'
        batch.rates['reverse'] = 'kr * B'
        batch.dcdt['A'] = '-forward + reverse'
        batch.dcdt['B'] = 'forward - reverse'
        batch.solve(verbose=False)

        # At equilibrium: K = kf/kr = [B]/[A] = 2
        A_final = batch.species['A']['concentration'][0, -1]
        B_final = batch.species['B']['concentration'][0, -1]
        K_observed = B_final / A_final
        K_expected = 0.2 / 0.1  # = 2
        assert_allclose(K_observed, K_expected, rtol=0.05)


class TestAnalyticalSolutions:
    """Tests that compare numerical results to analytical solutions."""

    def test_batch_first_order_decay(self):
        """First-order decay: C(t) = C0 * exp(-k*t)."""
        k = 0.5
        C0 = 1.0
        tend = 5.0

        batch = Batch(tend=tend, dt=0.001)
        batch.add_species(name='A', init_conc=C0)
        batch.constants['k'] = k
        batch.rates['decay'] = 'k * A'
        batch.dcdt['A'] = '-decay'
        batch.solve(verbose=False)

        # Compare with analytical solution
        # Concentration array shape is (N, time_steps) where N=1 for Batch
        # Get all time steps for the single spatial point
        numerical = batch.species['A']['concentration'][0, :]
        times = batch.time
        analytical = C0 * np.exp(-k * times)

        # Should match within 0.1%
        assert_allclose(numerical, analytical, rtol=1e-3)

    def test_batch_second_order_reaction(self):
        """Second-order reaction: dA/dt = -k*A^2, A(t) = A0/(1+k*A0*t)."""
        k = 0.1
        A0 = 2.0
        tend = 10.0
        dt = 0.001

        batch = Batch(tend=tend, dt=dt)
        batch.add_species(name='A', init_conc=A0)
        batch.constants['k'] = k
        batch.rates['r'] = 'k * A * A'
        batch.dcdt['A'] = '-r'
        batch.solve(verbose=False)

        # Compare with analytical solution
        numerical = batch.species['A']['concentration'][0, :]
        times = batch.time
        analytical = A0 / (1 + k * A0 * times)

        assert_allclose(numerical, analytical, rtol=1e-2)


class TestMultiSpeciesSystems:
    """Tests for systems with multiple interacting species."""

    def test_three_species_cascade(self):
        """Test A -> B -> C cascade reaction."""
        batch = Batch(tend=50.0, dt=0.01)
        batch.add_species(name='A', init_conc=1.0)
        batch.add_species(name='B', init_conc=0.0)
        batch.add_species(name='C', init_conc=0.0)
        batch.constants['k1'] = 0.3
        batch.constants['k2'] = 0.1
        batch.rates['r1'] = 'k1 * A'
        batch.rates['r2'] = 'k2 * B'
        batch.dcdt['A'] = '-r1'
        batch.dcdt['B'] = 'r1 - r2'
        batch.dcdt['C'] = 'r2'
        batch.solve(verbose=False)

        # Mass conservation: A + B + C = 1
        total = (batch.species['A']['concentration'][0, -1] +
                 batch.species['B']['concentration'][0, -1] +
                 batch.species['C']['concentration'][0, -1])
        assert_allclose(total, 1.0, rtol=1e-3)

        # At long time, almost all should be C
        assert batch.species['C']['concentration'][0, -1] > 0.95

    def test_michaelis_menten_kinetics(self):
        """Test Michaelis-Menten enzyme kinetics."""
        batch = Batch(tend=50.0, dt=0.01)
        batch.add_species(name='S', init_conc=10.0)  # Substrate
        batch.add_species(name='P', init_conc=0.0)   # Product
        batch.constants['Vmax'] = 1.0
        batch.constants['Km'] = 2.0
        batch.rates['r'] = 'Vmax * S / (Km + S)'
        batch.dcdt['S'] = '-r'
        batch.dcdt['P'] = 'r'
        batch.solve(verbose=False)

        # Mass conservation
        total = batch.species['S']['concentration'][0, -1] + batch.species['P']['concentration'][0, -1]
        assert_allclose(total, 10.0, rtol=1e-3)


class TestColumnTransport:
    """Tests for 1D column transport simulations."""

    def test_column_dirichlet_steady_state(self):
        """With constant BCs and no reactions, should reach steady state."""
        col = Column(length=1, dx=0.1, tend=10.0, dt=0.01, w=0)
        col.add_species(
            theta=1.0, name='tracer', D=0.1, init_conc=0,
            bc_top_value=1.0, bc_top_type='dirichlet',
            bc_bot_value=0.0, bc_bot_type='dirichlet'
        )
        col.solve(verbose=False)

        # Should have linear profile at steady state
        # Concentration array shape is (N, time_steps) where N is spatial points
        # Get final time step profile (all spatial points at last time)
        profile = col.species['tracer']['concentration'][:, -1]
        # Linear from 1 at top to 0 at bottom
        expected = 1.0 - col.x / col.length
        assert_allclose(profile, expected, atol=0.01)

    def test_column_advection_pulse(self):
        """A Gaussian pulse advects and spreads with the prescribed velocity and diffusivity."""
        w, D, x0, s0 = 0.5, 0.05, 2.5, 0.25
        col = Column(length=10, dx=0.05, tend=5, dt=0.01, w=w)
        x = col.x
        init_conc = np.exp(-0.5 * ((x - x0) / s0)**2)
        with warnings.catch_warnings():
            warnings.simplefilter('error', desolver.TransportStabilityWarning)
            col.add_species(
                theta=1, name='tracer', D=D, init_conc=init_conc,
                bc_top_value=0, bc_top_type='dirichlet',
                bc_bot_value=0, bc_bot_type='flux',
            )
            col.solve(verbose=False)

        concentration = col.tracer.concentration
        widths = cell_widths(col)
        mass = integrate_profiles(concentration, widths)
        centroid = integrate_profiles(concentration, widths * x) / mass
        variance = integrate_profiles(concentration, widths * x**2) / mass - centroid**2
        exact_centroid = x0 + w * col.time
        exact_variance = s0**2 + 2 * D * col.time
        assert_allclose(mass, mass[0], rtol=1e-9, atol=0)
        assert_allclose(centroid, exact_centroid, rtol=0, atol=1e-6)
        assert_allclose(variance, exact_variance, rtol=1e-6, atol=0)

        s = np.sqrt(exact_variance[-1])
        exact = s0 / s * np.exp(-0.5 * ((x - exact_centroid[-1]) / s)**2)
        # Baseline max error: 1.1562e-3. The 2e-3 ceiling limits the margin.
        assert_allclose(concentration[:, -1], exact, rtol=0, atol=2e-3)


class TestNumericalStability:
    """Tests for numerical stability and convergence."""

    def test_timestep_convergence(self):
        """Smaller timesteps should give more accurate results."""
        errors = []
        for dt in [0.1, 0.01, 0.001]:
            batch = Batch(tend=5.0, dt=dt)
            batch.add_species(name='A', init_conc=1.0)
            batch.constants['k'] = 0.5
            batch.rates['r'] = 'k * A'
            batch.dcdt['A'] = '-r'
            batch.solve(verbose=False)

            analytical_final = np.exp(-0.5 * 5.0)
            numerical_final = batch.species['A']['concentration'][0, -1]
            error = abs(numerical_final - analytical_final)
            errors.append(error)

        # Errors should decrease with smaller timestep
        assert errors[1] < errors[0]
        assert errors[2] < errors[1]


class TestReconstructRates:
    """Reconstruct-rates behavior across ode_method branches (scipy single &
    multi-rate, scipy_sequential, rk4, butcher5). Locks behavior before the
    method is split into per-solver helpers."""

    @pytest.mark.parametrize("method",
                             ['scipy', 'scipy_sequential', 'rk4', 'butcher5'])
    def test_reconstruct_single_rate(self, method):
        """estimated_rates['R'] should equal k*A at every timestep and the
        species delta-rates should be the backward difference / dt."""
        batch = Batch(tend=1.0, dt=0.01, ode_method=method)
        batch.add_species(name='A', init_conc=1.0)
        batch.constants['k'] = 0.5
        batch.rates['R'] = 'k * A'
        batch.dcdt['A'] = '-R'
        batch.solve(verbose=False)
        batch.reconstruct_rates()

        A = batch.species['A']['concentration'][0, :]
        assert_allclose(batch.estimated_rates['R'][0, :], 0.5 * A, rtol=1e-7)
        expected_delta = np.diff(A) / batch.dt
        assert_allclose(batch.species['A']['rates'][0, :], expected_delta,
                        rtol=1e-7)

    @pytest.mark.parametrize("method",
                             ['scipy', 'scipy_sequential', 'rk4', 'butcher5'])
    def test_reconstruct_multi_rate(self, method):
        """Multiple rates must each be reconstructed (exercises the stacked
        scipy branch and the per-rate numexpr branch)."""
        # Keep concentrations clear of the 1e-16 clip floor so the scipy
        # (clipped) and numexpr (unclipped) rate paths agree on k*conc.
        batch = Batch(tend=1.0, dt=0.01, ode_method=method)
        batch.add_species(name='A', init_conc=1.0)
        batch.add_species(name='B', init_conc=0.5)
        batch.add_species(name='C', init_conc=0.0)
        batch.constants['k1'] = 0.3
        batch.constants['k2'] = 0.1
        batch.rates['r1'] = 'k1 * A'
        batch.rates['r2'] = 'k2 * B'
        batch.dcdt['A'] = '-r1'
        batch.dcdt['B'] = 'r1 - r2'
        batch.dcdt['C'] = 'r2'
        batch.solve(verbose=False)
        batch.reconstruct_rates()

        A = batch.species['A']['concentration'][0, :]
        B = batch.species['B']['concentration'][0, :]
        assert_allclose(batch.estimated_rates['r1'][0, :], 0.3 * A, rtol=1e-7)
        assert_allclose(batch.estimated_rates['r2'][0, :], 0.1 * B, rtol=1e-7)
        # species delta-rate arrays = backward difference / dt (inline delta loop)
        for sp in ('A', 'B', 'C'):
            conc = batch.species[sp]['concentration'][0, :]
            assert_allclose(batch.species[sp]['rates'][0, :],
                            np.diff(conc) / batch.dt, rtol=1e-7)


class TestAllowNegativeClipping:
    """Signed species can cross zero and default species keep their floor."""

    @pytest.mark.parametrize("method",
                             ['scipy', 'scipy_sequential', 'rk4', 'butcher5'])
    def test_temperature_stays_negative_all_methods(self, method):
        """Temperature is auto-enrolled as allow_negative and must reach sub-zero
        values in every ODE path (regression guard for the old default-scipy
        floor at 1e-16)."""
        batch = Batch(tend=1.0, dt=0.1, ode_method=method)
        batch.add_species(name='Temperature', init_conc=5.0)
        batch.constants['k'] = 10.0
        batch.rates['Rc'] = 'k'
        batch.dcdt['Temperature'] = '-Rc'
        batch.solve(verbose=False)
        final = batch.species['Temperature']['concentration'][0, -1]
        assert final < -1.0, f"{method}: Temperature floored to {final}, expected ~ -5"

    @pytest.mark.parametrize("method", ['scipy', 'scipy_sequential', 'rk4', 'butcher5'])
    def test_default_species_still_clipped(self, method):
        """A default species driven negative is floored at its non-negative bound."""
        batch = Batch(tend=1.0, dt=0.1, ode_method=method)
        batch.add_species(name='O2', init_conc=5.0)
        batch.constants['k'] = 10.0
        batch.rates['Rc'] = 'k'
        batch.dcdt['O2'] = '-Rc'
        batch.solve(verbose=False)
        final = batch.species['O2']['concentration'][0, -1]
        assert final >= -1e-9, f"{method}: default species not floored ({final})"

    def test_allow_negative_kwarg_on_named_species(self):
        """An explicit allow_negative=True species (not named Temperature) also
        keeps sub-zero values on the default path."""
        batch = Batch(tend=1.0, dt=0.1, ode_method='scipy')
        batch.add_species(name='charge', init_conc=5.0, allow_negative=True)
        batch.constants['k'] = 10.0
        batch.rates['Rc'] = 'k'
        batch.dcdt['charge'] = '-Rc'
        batch.solve(verbose=False)
        assert batch.species['charge']['concentration'][0, -1] < -1.0


class TestMixedScalarVectorRateReconstruction:
    """Regression: a model mixing a constant-only (scalar) rate with a
    species-dependent (vector) rate must reconstruct rates without a shape error.
    Previously np.stack raised 'all input arrays must have the same shape' after
    an otherwise successful solve (vectorized scipy / scipy_sequential)."""

    @pytest.mark.parametrize("method", ['scipy', 'scipy_sequential'])
    def test_mixed_rate_reconstruct(self, method):
        batch = Batch(tend=0.5, dt=0.1, ode_method=method)
        batch.add_species(name='A', init_conc=1.0)
        batch.constants['k'] = 0.5
        batch.constants['k0'] = 0.2
        batch.rates['R0'] = 'k0'      # zero-order (scalar)
        batch.rates['R1'] = 'k * A'   # first-order (vector)
        batch.dcdt['A'] = '-R1 + R0'
        batch.solve(verbose=False)
        batch.reconstruct_rates()  # must not raise
        # zero-order rate is constant k0 everywhere
        assert_allclose(batch.estimated_rates['R0'][0, :], 0.2, rtol=1e-7)
        # first-order rate equals k * A at each timestep
        A = batch.species['A']['concentration'][0, :]
        assert_allclose(batch.estimated_rates['R1'][0, :], 0.5 * A, rtol=1e-7)


@pytest.mark.parametrize("method", ['scipy', 'scipy_sequential', 'rk4', 'butcher5'])
def test_depth_varying_functions_and_rates(method):
    # Equal counts make accidental depth/time broadcasting numerically wrong
    # without causing a shape error.
    column = Column(length=3.0, dx=1.0, tend=0.3, dt=0.1, ode_method=method)
    for name in ('A', 'B'):
        column.add_species(
            theta=1, name=name, D=0, init_conc=1.0,
            bc_top_value=0, bc_top_type='flux',
            bc_bot_value=0, bc_bot_type='flux', int_transport=False)
    depth_rate = np.array([0.2, 0.4, 0.6, 0.8])
    column.constants['k'] = depth_rate
    column.constants['scale'] = np.array([0.5])
    column.functions['flux'] = 'coefficient * A'
    column.functions['coefficient'] = 'k * exp(scale)'
    column.rates['decay'] = 'flux'
    column.rates['transfer'] = 'decay'
    column.dcdt.update(A='-transfer', B='flux')

    column.solve(verbose=False)
    column.reconstruct_rates()

    a = column.species['A']['concentration']
    b = column.species['B']['concentration']
    coefficient = depth_rate[:, None] * np.exp(0.5)
    expected_a = np.exp(-coefficient * column.time)
    assert_allclose(a, expected_a, rtol=2e-3)
    assert_allclose(b, 2.0 - expected_a, rtol=2e-3)
    for rate in ('decay', 'transfer'):
        assert_allclose(column.estimated_rates[rate], coefficient * a)


def test_generated_rates_use_nonfinite_constants():
    batch = Batch(tend=0.1, dt=0.1)
    batch.add_species(name='A', init_conc=1.0)
    batch.constants.update(missing=np.nan, upper=np.float32(np.inf), lower=-np.inf)
    batch.rates['decay'] = 'where(np.isnan(missing) & (A < upper) & (A > lower), A, 0)'
    batch.dcdt['A'] = '-decay'

    batch.solve(verbose=False)
    batch.reconstruct_rates()

    a = batch.species['A']['concentration'][0]
    assert_allclose(a, np.exp(-batch.time), rtol=1e-3)
    assert_allclose(batch.estimated_rates['decay'][0], a)


def test_later_depth_failure_keeps_reaction_history_unwritten(monkeypatch):
    column = Column(length=1.0, dx=1.0, tend=0.1, dt=0.1, ode_method='scipy_sequential')
    column.add_species(
        theta=1, name='A', D=0, init_conc=np.array([1.0, 2.0]),
        bc_top_value=0, bc_top_type='flux',
        bc_bot_value=0, bc_bot_type='flux', int_transport=False)
    column.rates['decay'] = 'A'
    column.dcdt['A'] = '-decay'
    history_before = column.species['A']['concentration'].copy()
    integrate = desolver.ode_integrate_scipy

    def fail_at_second_depth(solver, yinit, timestep):
        if yinit[0] == 2.0:
            raise desolver.ODESolverError("second depth failed")
        return integrate(solver, yinit, timestep)

    def fail_again(*args, **kwargs):
        raise desolver.ODESolverError("the repeat with BDF failed")

    monkeypatch.setattr(desolver, 'ode_integrate_scipy', fail_at_second_depth)
    monkeypatch.setattr(desolver, 'ode_integrate_vectorized', fail_again)
    with pytest.raises(desolver.ODESolverError, match="second depth failed"):
        column.solve(verbose=False)

    # No depth holds an integrated value. The failed step keeps the input profile.
    input_profile = history_before[:, 0]
    assert_allclose(column.species['A']['concentration'],
                    np.repeat(input_profile[:, None], 2, axis=1))
    assert_allclose(column.profiles['A'], input_profile)
