"""Tests for Column model (1D advection-diffusion-reaction)."""

import warnings

import pytest
import numpy as np
from numpy.testing import assert_allclose
from scipy import special

from porousmedialab.column import Column


class TestColumnInitialization:
    """Tests for Column class initialization."""

    def test_init_sets_domain_parameters(self):
        """Column should store length, dx, tend, dt correctly."""
        col = Column(length=10, dx=0.1, tend=1.0, dt=0.001, w=0.5)
        assert col.length == 10
        assert col.dx == 0.1
        assert col.tend == 1.0
        assert col.dt == 0.001
        assert col.w == 0.5

    def test_init_creates_spatial_grid(self):
        """Column should create correct spatial grid."""
        col = Column(length=10, dx=0.1, tend=1.0, dt=0.001)
        assert len(col.x) == 101  # 0, 0.1, 0.2, ..., 10.0
        assert_allclose(col.x[0], 0.0)
        assert_allclose(col.x[-1], 10.0)

    def test_init_sets_n_from_grid(self):
        """N should be set from spatial grid size."""
        col = Column(length=10, dx=0.5, tend=1.0, dt=0.001)
        assert col.N == 21  # 10/0.5 + 1

    def test_init_rejects_non_divisible_spatial_grid(self):
        """Spatial grid should not silently change the requested dx."""
        with pytest.raises(ValueError, match="space range must be divisible"):
            Column(length=10, dx=3, tend=1.0, dt=0.001)

    def test_init_default_advection_zero(self):
        """Default advection should be 0."""
        col = Column(length=10, dx=0.1, tend=1.0, dt=0.001)
        assert col.w == 0

    def test_init_default_ode_method(self):
        """Default ODE method should be 'scipy'."""
        col = Column(length=10, dx=0.1, tend=1.0, dt=0.001)
        assert col.ode_method == 'scipy'


class TestColumnRegistration:
    def test_accepts_offset_time_grid(self):
        col = Column(length=1, dx=1, tend=2.5, dt=0.5, tstart=2)
        assert_allclose(col.time, [2, 2.5])

    def test_column_rejects_reserved_time_species(self):
        col = Column(length=2, dx=1, tend=1.0, dt=0.1)
        with pytest.raises(ValueError, match='reserved by the solver'):
            col.add_species(1, 'TIME', 0, 5, 0, 'flux', 0, 'flux', int_transport=False)
        assert not col.species

    def test_rejects_duplicate_without_replacing_profile(self):
        col = Column(length=1, dx=1, tend=1, dt=0.1)
        args = (1, 'A', 0)
        boundaries = (0, 'dirichlet', 0, 'dirichlet')
        col.add_species(*args, 3, *boundaries, int_transport=False)

        with pytest.raises(ValueError, match='already'):
            col.add_species(*args, 10, *boundaries, int_transport=False)

        assert_allclose(col.profiles['A'], [3, 3])


class TestColumnAddSpecies:
    """Tests for adding species to Column."""

    def test_add_species_creates_entry(self):
        """add_species should create species in dict."""
        col = Column(length=10, dx=1, tend=1.0, dt=0.001)
        col.add_species(
            theta=1, name='O2', D=1e-5, init_conc=0,
            bc_top_value=1, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='flux'
        )
        assert 'O2' in col.species

    def test_add_species_sets_diffusion(self):
        """add_species should store diffusion coefficient."""
        col = Column(length=10, dx=1, tend=1.0, dt=0.001)
        col.add_species(
            theta=1, name='O2', D=1e-5, init_conc=0,
            bc_top_value=1, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='flux'
        )
        assert col.species['O2']['D'] == 1e-5

    def test_add_species_sets_boundary_conditions(self):
        """add_species should store boundary conditions."""
        col = Column(length=10, dx=1, tend=1.0, dt=0.001)
        col.add_species(
            theta=1, name='O2', D=1e-5, init_conc=0,
            bc_top_value=1.5, bc_top_type='dirichlet',
            bc_bot_value=0.5, bc_bot_type='flux'
        )
        assert col.species['O2']['bc_top_value'] == 1.5
        assert col.species['O2']['bc_top_type'] == 'dirichlet'
        assert col.species['O2']['bc_bot_value'] == 0.5
        assert col.species['O2']['bc_bot_type'] == 'flux'

    def test_add_species_bc_type_lowercase(self):
        """Boundary condition types should be converted to lowercase."""
        col = Column(length=10, dx=1, tend=1.0, dt=0.001)
        col.add_species(
            theta=1, name='O2', D=1e-5, init_conc=0,
            bc_top_value=1, bc_top_type='DIRICHLET',
            bc_bot_value=0, bc_bot_type='Flux'
        )
        assert col.species['O2']['bc_top_type'] == 'dirichlet'
        assert col.species['O2']['bc_bot_type'] == 'flux'

    def test_add_species_creates_matrices(self):
        """add_species with int_transport=True should create AL, AR matrices."""
        col = Column(length=10, dx=1, tend=1.0, dt=0.001)
        col.add_species(
            theta=1, name='O2', D=1e-5, init_conc=0,
            bc_top_value=1, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='flux',
            int_transport=True
        )
        assert 'AL' in col.species['O2']
        assert 'AR' in col.species['O2']

    def test_add_species_uniform_porosity(self):
        """Scalar theta should be expanded to array."""
        col = Column(length=10, dx=1, tend=1.0, dt=0.001)
        col.add_species(
            theta=0.5, name='O2', D=1e-5, init_conc=0,
            bc_top_value=1, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='flux'
        )
        assert len(col.species['O2']['theta']) == col.N
        assert_allclose(col.species['O2']['theta'], 0.5)

    def test_add_species_custom_advection(self):
        """Species can have custom advection velocity."""
        col = Column(length=10, dx=1, tend=1.0, dt=0.001, w=0.5)
        col.add_species(
            theta=1, name='O2', D=1e-5, init_conc=0,
            bc_top_value=1, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='flux',
            w=0.1  # Custom advection
        )
        assert col.species['O2']['w'] == 0.1

    def test_add_species_default_advection(self):
        """Species without custom w should use column's w."""
        col = Column(length=10, dx=1, tend=1.0, dt=0.001, w=0.5)
        col.add_species(
            theta=1, name='O2', D=1e-5, init_conc=0,
            bc_top_value=1, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='flux'
        )
        assert col.species['O2']['w'] == 0.5

    def test_add_species_explicit_zero_advection(self):
        """Explicit w=0 should override a nonzero column default."""
        col = Column(length=10, dx=1, tend=1.0, dt=0.001, w=0.5)
        col.add_species(
            theta=1, name='O2', D=1e-5, init_conc=0,
            bc_top_value=1, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='flux',
            w=0
        )
        assert col.species['O2']['w'] == 0


class TestColumnTransport:
    """Tests for transport equation integration."""

    def test_pure_diffusion_steady_state(self):
        """Pure diffusion with constant BCs should reach linear steady state."""
        col = Column(length=1, dx=0.1, tend=10.0, dt=0.01, w=0)
        col.add_species(
            theta=1, name='C', D=0.1, init_conc=0,
            bc_top_value=1, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='dirichlet'
        )

        col.solve(verbose=False)

        # Steady state for pure diffusion with Dirichlet BCs is linear
        expected = 1.0 - col.x / col.length
        actual = col.species['C']['concentration'][:, -1]
        assert_allclose(actual, expected, atol=0.01)

    def test_dirichlet_bc_preserved(self):
        """Dirichlet boundary values should be maintained throughout."""
        col = Column(length=10, dx=0.5, tend=0.5, dt=0.01, w=0)
        col.add_species(
            theta=1, name='C', D=1.0, init_conc=0.5,
            bc_top_value=1.0, bc_top_type='dirichlet',
            bc_bot_value=0.0, bc_bot_type='dirichlet'
        )

        col.solve(verbose=False)

        # Check boundary values at all times
        top_values = col.species['C']['concentration'][0, :]
        bot_values = col.species['C']['concentration'][-1, :]
        assert_allclose(top_values, 1.0)
        assert_allclose(bot_values, 0.0)

    def test_transport_with_advection(self):
        """Transport with advection should show downstream movement."""
        col = Column(length=10, dx=0.1, tend=0.5, dt=0.001, w=1.0)
        col.add_species(
            theta=1, name='C', D=0.01, init_conc=0,
            bc_top_value=1, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='flux'
        )

        col.solve(verbose=False)

        # Concentration should decrease with depth
        final = col.species['C']['concentration'][:, -1]
        assert final[0] > final[-1]

    def test_no_transport_flag(self):
        """Species with int_transport=False should not have transport matrices."""
        col = Column(length=10, dx=1, tend=0.1, dt=0.01, w=1.0)
        col.add_species(
            theta=1, name='C', D=1.0, init_conc=5.0,
            bc_top_value=0, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='flux',
            int_transport=False
        )

        # With int_transport=False, no AL/AR matrices should be created
        assert 'AL' not in col.species['C']
        assert 'AR' not in col.species['C']
        assert col.species['C']['int_transport'] is False


class TestColumnAnalyticalComparison:
    """Tests comparing numerical to analytical solutions."""

    @pytest.mark.slow
    def test_advection_diffusion_analytical(self):
        """Compare to analytical solution for ADR equation."""
        w = 0.2
        D = 40
        tend = 0.1
        dx = 0.1
        length = 100
        dt = 0.001

        col = Column(length, dx, tend, dt, w)
        col.add_species(
            theta=1, name='O2', D=D, init_conc=0,
            bc_top_value=1, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='flux'
        )

        col.solve(verbose=False)

        # Analytical solution (erfc for semi-infinite domain)
        x = col.x
        sol = 0.5 * (
            special.erfc((x - w * tend) / 2 / np.sqrt(D * tend)) +
            np.exp(w * x / D) *
            special.erfc((x + w * tend) / 2 / np.sqrt(D * tend))
        )

        # Compare only in region away from bottom boundary
        actual = col.species['O2']['concentration'][:, -1]
        # Use only first half of domain to avoid boundary effects
        n_compare = len(x) // 2
        assert_allclose(actual[:n_compare], sol[:n_compare], atol=0.05)


class TestColumnReactions:
    """Tests for reactions in Column model."""

    def test_first_order_decay_in_column(self):
        """Test first-order decay with transport."""
        col = Column(length=10, dx=0.5, tend=1.0, dt=0.01, w=0, ode_method='rk4')
        col.add_species(
            theta=1, name='A', D=0.1, init_conc=1.0,
            bc_top_value=1.0, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='flux'
        )
        col.constants['k'] = 1.0
        col.rates['R'] = 'k * A'
        col.dcdt['A'] = '-R'

        col.solve(verbose=False)

        # All concentrations should decrease due to decay
        init = col.species['A']['concentration'][:, 0]
        final = col.species['A']['concentration'][:, -1]
        # Interior points (not BC) should decay
        assert np.all(final[1:] <= init[1:])


class TestColumnBoundaryConditions:
    """Tests for different boundary condition combinations."""

    def test_neumann_neumann_bc(self):
        """Test flux BCs at both boundaries."""
        col = Column(length=10, dx=0.5, tend=0.1, dt=0.001, w=0)
        col.add_species(
            theta=1, name='C', D=1.0, init_conc=1.0,
            bc_top_value=0, bc_top_type='flux',
            bc_bot_value=0, bc_bot_type='flux'
        )

        col.solve(verbose=False)

        # With zero flux at both ends, total mass should be conserved
        init_mass = col.species['C']['concentration'][:, 0].sum()
        final_mass = col.species['C']['concentration'][:, -1].sum()
        assert_allclose(final_mass, init_mass, rtol=0.01)

    def test_mixed_bc_neumann_dirichlet(self):
        """Test flux at top, constant at bottom."""
        col = Column(length=10, dx=0.5, tend=0.5, dt=0.01, w=0)
        col.add_species(
            theta=1, name='C', D=1.0, init_conc=0.5,
            bc_top_value=0.1, bc_top_type='flux',
            bc_bot_value=0, bc_bot_type='dirichlet'
        )

        col.solve(verbose=False)

        # Bottom BC should be maintained
        assert_allclose(col.species['C']['concentration'][-1, -1], 0.0)

    @staticmethod
    def _inventory(col):
        species = col.species['C']
        widths = np.full(col.N, col.dx)
        widths[[0, -1]] *= 0.5
        return (widths * species['theta']) @ species['concentration']

    def _deposition_column(self, w, top, g_top, bot, g_bot):
        col = Column(length=10, dx=0.5, tend=0.5, dt=0.01, w=w)
        col.add_species(theta=1, name='C', D=1.0, init_conc=0,
                        bc_top_value=g_top, bc_top_type=top, bc_bot_value=g_bot, bc_bot_type=bot)
        return col

    def test_danckwerts_deposition_adds_the_prescribed_mass_at_peclet_above_two(self):
        # Cell Péclet number is 2.5.
        col = self._deposition_column(5, 'danckwerts', 10.0, 'danckwerts', 0.0)
        col.solve(verbose=False)
        C = col.species['C']['concentration']
        assert_allclose(self._inventory(col), 10.0 * col.time, rtol=0, atol=1e-12)
        assert C.min() > -1e-12

    def test_reset_restarts_total_flux_transport_from_initial_profile(self):
        col = self._deposition_column(1, 'total_flux', 0.3, 'danckwerts', 0.0)
        col.integrate_one_timestep(1)
        first_step = col.profiles['C'].copy()
        col.integrate_one_timestep(2)

        col.reset()
        assert_allclose(col.profiles['C'], 0.0, rtol=0, atol=0)
        col.integrate_one_timestep(1)

        assert_allclose(self._inventory(col)[1], 0.3 * col.dt, rtol=0, atol=1e-12)
        assert_allclose(col.profiles['C'], first_step, rtol=0, atol=1e-12)

    def test_strang_switches_to_a_closed_outlet_mid_run(self):
        col = Column(length=2, dx=0.5, tend=0.03, dt=0.01, w=1,
                     splitting='strang', ode_method='rk4')
        col.add_species(theta=1, name='C', D=1.0, init_conc=1.0,
                        bc_top_value=0.3, bc_top_type='total_flux',
                        bc_bot_value=0, bc_bot_type='neumann')
        col.dcdt['C'] = '0.2'
        col.integrate_one_timestep(1)
        col.integrate_one_timestep(2)
        col.change_boundary_conditions('C', 2, 0.5, 'danckwerts', 0, 'total_flux')
        col.integrate_one_timestep(3)

        # The two half source steps cancel in the average outlet concentration.
        outlet = col.species['C']['concentration'][-1, :3]
        open_outflow = col.w * (outlet[1:] + outlet[:-1]) / 2
        source = 0.2 * col.length
        mass_change = np.diff(self._inventory(col))
        assert_allclose(mass_change[:2], col.dt * (0.3 + source - open_outflow),
                        rtol=0, atol=1e-12)
        assert_allclose(mass_change[2], col.dt * (0.5 + source), rtol=0, atol=1e-12)

    def test_flux_deposition_keeps_its_sign_at_peclet_above_two(self):
        """'flux' is the diffusive flux: mass grows by the flux plus the advective inflow."""
        col = self._deposition_column(5, 'flux', 10.0, 'flux', 0.0)
        col.solve(verbose=False)
        C = col.species['C']['concentration']
        mass = self._inventory(col)
        top = (C[0, 1:] + C[0, :-1]) / 2
        bottom = (C[-1, 1:] + C[-1, :-1]) / 2
        influx = 10.0 + 5 * (top - bottom)
        assert_allclose(np.diff(mass), col.dt * influx, rtol=0, atol=1e-11)
        assert C.min() > -1e-12
        assert C[0, -1] > 1.0

    @pytest.mark.parametrize('w', [2.0, -2.0])
    def test_closed_danckwerts_column_conserves_a_pulse(self, w):
        col = Column(length=20, dx=0.5, tend=1.0, dt=0.01, w=w)
        x = col.x
        init = np.exp(-(x - 1) ** 2 / 0.5) + np.exp(-(x - 19) ** 2 / 0.5)
        col.add_species(theta=0.7, name='C', D=2.0, init_conc=init, bc_top_value=0, bc_top_type='danckwerts',
                        bc_bot_value=0, bc_bot_type='danckwerts')
        col.solve(verbose=False)
        mass = self._inventory(col)
        assert_allclose(mass, mass[0], rtol=1e-12)

    @pytest.mark.parametrize('kind,exact,rtol', [('danckwerts', 2 * (1 - np.exp(-1)), 1e-4),
                                                 ('flux', 2 * (np.e - 1), 2.5e-4)])
    def test_steady_state_separates_total_and_diffusive_flux(self, kind, exact, rtol):
        col = Column(length=2, dx=0.05, tend=40, dt=0.02, w=0.5)
        col.add_species(theta=1, name='C', D=1.0, init_conc=0, bc_top_value=1.0, bc_top_type=kind,
                        bc_bot_value=0, bc_bot_type='dirichlet')
        col.solve(verbose=False)
        assert_allclose(col.species['C']['concentration'][0, -1], exact, rtol=rtol)


class TestColumnChangeBoundaryConditions:
    """Tests for dynamic boundary condition changes."""

    def test_change_bc_updates_species(self):
        """change_boundary_conditions should update species BC values."""
        col = Column(length=10, dx=1, tend=0.1, dt=0.01, w=0)
        col.add_species(
            theta=1, name='C', D=1.0, init_conc=0,
            bc_top_value=1, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='dirichlet'
        )

        col.change_boundary_conditions(
            'C', i=5,
            bc_top_value=2.0, bc_top_type='dirichlet',
            bc_bot_value=0.5, bc_bot_type='flux'
        )

        assert col.species['C']['bc_top_value'] == 2.0
        assert col.species['C']['bc_bot_type'] == 'flux'


class TestColumnFluxEstimation:
    """Tests for flux estimation methods."""

    def test_estimate_flux_at_top(self):
        """estimate_flux_at_top should return flux array."""
        col = Column(length=10, dx=0.5, tend=0.1, dt=0.01, w=0)
        col.add_species(
            theta=1, name='C', D=1.0, init_conc=0,
            bc_top_value=1, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='dirichlet'
        )
        col.solve(verbose=False)

        flux = col.estimate_flux_at_top('C', order=2)
        assert len(flux) == len(col.time)

    def test_estimate_flux_at_bottom(self):
        """estimate_flux_at_bottom should return flux array."""
        col = Column(length=10, dx=0.5, tend=0.1, dt=0.01, w=0)
        col.add_species(
            theta=1, name='C', D=1.0, init_conc=0,
            bc_top_value=1, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='dirichlet'
        )
        col.solve(verbose=False)

        flux = col.estimate_flux_at_bottom('C', order=2)
        assert len(flux) == len(col.time)

    def test_flux_estimators_apply_idx_to_advective_term(self):
        """Flux estimators should slice advective concentrations consistently."""
        col = Column(length=10, dx=1, tend=0.2, dt=0.1, w=0)
        col.add_species(
            theta=1, name='C', D=0, init_conc=0,
            bc_top_value=0, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='dirichlet',
            w=2,
            int_transport=False
        )
        col.species['C']['concentration'][0, :] = [1.0, 2.0, 3.0]
        col.species['C']['concentration'][-1, :] = [4.0, 5.0, 6.0]

        idx = slice(1, None)
        assert_allclose(col.estimate_flux_at_top('C', idx=idx, order=1),
                        [-4.0, -6.0])
        assert_allclose(col.estimate_flux_at_bottom('C', idx=idx, order=1),
                        [10.0, 12.0])

    def test_flux_estimators_reject_invalid_order(self):
        """Only implemented finite-difference orders should be accepted."""
        col = Column(length=10, dx=1, tend=0.1, dt=0.1, w=0)
        col.add_species(
            theta=1, name='C', D=0, init_conc=0,
            bc_top_value=0, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='dirichlet',
            int_transport=False
        )
        with pytest.raises(ValueError, match="order must be"):
            col.estimate_flux_at_top('C', order=5)

    def test_flux_estimators_match_prerefactor_snapshot(self):
        """Lock exact finite-difference flux outputs (orders 1-4, top & bottom)
        on a fixture with D!=0, w!=0 and non-uniform theta, so the flux
        de-duplication cannot change numerical behavior. Snapshot captured from
        the pre-refactor implementation."""
        col = Column(length=6, dx=1.0, tend=0.2, dt=0.1, w=0.5)
        col.add_species(
            theta=1, name='C', D=2.0, init_conc=0,
            bc_top_value=0, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='dirichlet',
            w=0.5, int_transport=False
        )
        col.species['C']['theta'] = np.array(
            [1.0, 0.9, 0.8, 0.85, 0.95, 0.7, 0.75])
        col.species['C']['concentration'] = (
            (np.arange(7)[:, None] + 1.0) + np.array([0.0, 0.5, 1.0])[None, :])

        expected_top = {
            1: [0.9000000000000004, 0.5500000000000003, 0.20000000000000018],
            2: [0.30000000000000115, -0.12499999999999867, -0.5500000000000007],
            3: [0.26666666666666805, -0.19166666666666643, -0.650000000000001],
            4: [1.3666666666666714, 0.9833333333333403, 0.6000000000000023],
        }
        expected_bottom = {
            1: [2.125, 2.4124999999999996, 2.6999999999999993],
            2: [5.625000000000002, 6.237500000000001, 6.85],
            3: [7.124999999999997, 7.87083333333333, 8.616666666666667],
            4: [8.224999999999998, 9.045833333333327, 9.86666666666666],
        }
        idx = slice(1, None)
        for order in (1, 2, 3, 4):
            assert_allclose(col.estimate_flux_at_top('C', order=order),
                            expected_top[order])
            assert_allclose(col.estimate_flux_at_bottom('C', order=order),
                            expected_bottom[order])
            # idx slicing must select the matching time columns.
            assert_allclose(col.estimate_flux_at_top('C', idx=idx, order=order),
                            expected_top[order][1:])
            assert_allclose(
                col.estimate_flux_at_bottom('C', idx=idx, order=order),
                expected_bottom[order][1:])

    def test_flux_estimators_match_prerefactor_snapshot_non_unit_dx(self):
        """Same flux characterization at dx=0.5, so the /self.dx factor is
        actually exercised (the dx=1.0 snapshot cannot catch a dropped or
        misplaced dx). Snapshot captured from the refactored implementation."""
        col = Column(length=3, dx=0.5, tend=0.2, dt=0.1, w=0.5)
        col.add_species(
            theta=1, name='C', D=2.0, init_conc=0,
            bc_top_value=0, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='dirichlet',
            w=0.5, int_transport=False
        )
        col.species['C']['theta'] = np.array(
            [1.0, 0.9, 0.8, 0.85, 0.95, 0.7, 0.75])
        col.species['C']['concentration'] = (
            (np.arange(7)[:, None] + 1.0) + np.array([0.0, 0.5, 1.0])[None, :])

        expected_top = {
            1: [2.3000000000000007, 1.8500000000000005, 1.4000000000000004],
            2: [1.1000000000000023, 0.5000000000000027, -0.10000000000000142],
            3: [1.033333333333336, 0.36666666666666714, -0.30000000000000193],
            4: [3.2333333333333427, 2.7166666666666806, 2.2000000000000046],
        }
        expected_bottom = {
            1: [1.625, 2.0124999999999993, 2.3999999999999986],
            2: [8.625000000000004, 9.662500000000001, 10.7],
            3: [11.624999999999995, 12.92916666666666, 14.233333333333334],
            4: [13.824999999999996, 15.279166666666656, 16.73333333333332],
        }
        for order in (1, 2, 3, 4):
            assert_allclose(col.estimate_flux_at_top('C', order=order),
                            expected_top[order])
            assert_allclose(col.estimate_flux_at_bottom('C', order=order),
                            expected_bottom[order])


class TestColumnAcidBase:
    """Tests for acid-base equilibrium concentration updates in Column."""

    def test_acid_base_update_concentrations_redistributes_by_alpha(self):
        """Column.acid_base_update_concentrations should redistribute each
        component's total across its species by the per-depth speciation
        fractions (2D alpha path), leave neutral ions unchanged, and NOT store
        an alpha field (Column species have none). Snapshot from the
        pre-refactor implementation (N>1, varying pH profile)."""
        col = Column(length=2, dx=1, tend=0.02, dt=0.01, w=0)
        common = dict(bc_top_value=0, bc_top_type='dirichlet',
                      bc_bot_value=0, bc_bot_type='dirichlet',
                      int_transport=False)
        col.add_species(theta=1, name='HAc', D=0, init_conc=0.1, **common)
        col.add_species(theta=1, name='Ac', D=0, init_conc=0.0, **common)
        col.add_acid(['HAc', 'Ac'], pKa=[4.76], charge=0)
        col.add_species(theta=1, name='Na', D=0, init_conc=0.05, **common)
        col.add_ion(name='Na', charge=1)
        col.create_acid_base_system()

        i = 1
        col.species['pH']['concentration'][:, i] = [4.0, 4.76, 5.5]
        col.species['HAc']['concentration'][:, i] = [0.08, 0.05, 0.03]
        col.species['Ac']['concentration'][:, i] = [0.02, 0.05, 0.07]
        col.species['Na']['concentration'][:, i] = [0.05, 0.05, 0.05]
        col.acid_base_update_concentrations(i)

        assert_allclose(
            col.species['HAc']['concentration'][:, i],
            [0.08519483458525738, 0.05, 0.015395489956790518])
        assert_allclose(
            col.species['Ac']['concentration'][:, i],
            [0.014805165414742631, 0.05, 0.08460451004320949])
        assert_allclose(col.species['Na']['concentration'][:, i],
                        [0.05, 0.05, 0.05])
        # total acid concentration is conserved per depth
        assert_allclose(
            col.species['HAc']['concentration'][:, i]
            + col.species['Ac']['concentration'][:, i], [0.1, 0.1, 0.1])
        assert 'alpha' not in col.species['HAc']

    def test_solve_end_to_end_acid_base_speciation(self):
        """End-to-end: Column.solve() (N>1, with transport) drives the real
        dispatch onto the inherited acid_base_update_concentrations and yields
        pH-consistent per-depth speciation with a conserved total. Guards the
        unified base method through solve() for the spatial case."""
        col = Column(length=2, dx=1, tend=0.03, dt=0.01, w=0)

        def add_acid_species(name, init):
            # int_transport=True so solve() propagates concentrations; Dirichlet
            # BCs equal to init keep the profile steady for transport.
            col.add_species(theta=1, name=name, D=0.01, init_conc=init,
                            bc_top_value=init, bc_top_type='dirichlet',
                            bc_bot_value=init, bc_bot_type='dirichlet',
                            int_transport=True)

        add_acid_species('HAc', 0.08)
        add_acid_species('Ac', 0.02)
        col.add_acid(['HAc', 'Ac'], pKa=[4.76], charge=0)
        add_acid_species('Na', 0.05)
        col.add_ion(name='Na', charge=1)
        col.create_acid_base_system()
        col.solve(verbose=False)

        pH = col.species['pH']['concentration'][:, -1]
        HAc = col.species['HAc']['concentration'][:, -1]
        Ac = col.species['Ac']['concentration'][:, -1]
        # pH solved at every depth (off the default 7.0)
        assert np.all(pH < 6.0)
        # total conserved per depth
        assert_allclose(HAc + Ac, 0.10, rtol=1e-6)
        # speciation consistent with the solved pH per depth (Henderson-Hasselbalch)
        ratio = 10.0 ** (pH - 4.76)
        assert_allclose(HAc, (HAc + Ac) / (1.0 + ratio), rtol=1e-6)
        # Column does not store alpha
        assert 'alpha' not in col.species['HAc']

    def test_ph_depth_scan_window_edge_fallback(self):
        """When pH changes by more than the +/-0.1 depth-scan half-width between
        adjacent depths, the scan argmin pins to a window edge; the PR5 fallback
        must do a full solve so the deep pH is correct, not edge-pinned."""
        import porousmedialab.phcalc as phcalc
        col = Column(length=2, dx=1, tend=0.02, dt=0.01, w=0)
        common = dict(D=0, bc_top_value=0, bc_top_type='dirichlet',
                      bc_bot_value=0, bc_bot_type='dirichlet', int_transport=False)
        col.add_species(theta=1, name='HA', init_conc=0.0, **common)
        col.add_species(theta=1, name='A', init_conc=0.0, **common)
        col.add_acid(['HA', 'A'], pKa=[2.0], charge=0)
        col.add_species(theta=1, name='Na', init_conc=0.0, **common)
        col.add_ion(name='Na', charge=1)
        col.create_acid_base_system()

        i = 1
        totA = np.array([0.1, 0.1, 0.1])
        Na = np.array([0.001, 0.05, 0.05])  # acidic at depth 0, near-pKa deeper
        col.species['HA']['concentration'][:, i] = totA
        col.species['A']['concentration'][:, i] = 0.0
        col.species['Na']['concentration'][:, i] = Na
        col.acid_base_solve_ph(i)
        pH = col.species['pH']['concentration'][:, i]

        def reference(tota, na):
            system = phcalc.System(phcalc.Acid(pKa=[2.0], charge=0, conc=tota),
                                   phcalc.Neutral(charge=1, conc=na))
            system.pHsolve(guess_est=True)
            return system.pH

        expected = np.array([reference(totA[j], Na[j]) for j in range(3)])
        assert_allclose(pH, expected, atol=1e-2)
        # depth-1 pH lies OUTSIDE the +/-0.1 window centred on depth-0's pH, so a
        # local scan alone could not yield it: the full-solve fallback must fire.
        assert pH[1] > pH[0] + 0.1

    @pytest.fixture
    def acetate_column(self):
        col = Column(length=2, dx=1, tend=0.02, dt=0.01, w=0)
        for name, initial in [('HA', 0.1), ('A', 0), ('Na', 0.05)]:
            col.add_species(theta=1, name=name, D=0, init_conc=initial,
                            bc_top_value=0, bc_top_type='dirichlet',
                            bc_bot_value=0, bc_bot_type='dirichlet',
                            int_transport=False)
        col.add_acid(['HA', 'A'], pKa=[4.76])
        col.add_ion('Na', charge=1)
        col.create_acid_base_system()
        return col

    def test_column_ph_matches_reference_every_node(self, acetate_column):
        col = acetate_column
        col.species['HA']['concentration'][:, 1] = [0.1, 0.03, 0.15]
        col.species['A']['concentration'][:, 1] = [0, 0.02, 0]
        col.species['Na']['concentration'][:, 1] = [0.001, 0.025, 0.18]
        col.acid_base_solve_ph(1)
        # 80-digit bisection of h - Kw/h + Na - total*Ka/(h+Ka) = 0.
        expected = [3.0466526123130793, 4.76060291630747, 12.477121296376213]
        assert_allclose(col.species['pH']['concentration'][:, 1], expected, atol=1e-10, rtol=0)

    def test_initial_ph_not_overwritten_by_step_one(self, acetate_column):
        col = acetate_column
        col.acid_base_solve_ph(0)
        ph = col.species['pH']['concentration']
        initial = ph[:, 0].copy()
        col.species['HA']['concentration'][:, 1] = [0.1, 0.2, 0.3]
        col.acid_base_solve_ph(1)
        assert np.all(np.abs(ph[:, 1] - initial) > 0.1)
        np.testing.assert_array_equal(ph[:, 0], initial)
        np.testing.assert_array_equal(col.profiles['pH'], ph[:, 1])

    def test_negative_acid_total_clamped_with_warning(self, acetate_column):
        col = acetate_column
        acid = col.species['HA']['concentration']
        acid[:, 1:] = [[0.1], [-1e-9], [0.1]]
        # The default filter shows a constant message once per call site.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("default")
            for i in (1, 2):
                col.acid_base_solve_ph(i)
        assert len(caught) == 1 and caught[0].category is RuntimeWarning
        assert "treated as zero in the pH charge balance" in str(caught[0].message)
        np.testing.assert_array_equal(col.species['pH']['concentration'][1, 1:], 7.0)
        np.testing.assert_array_equal(acid[1, 1:], -1e-9)

    @pytest.mark.parametrize("total", [np.nan, np.inf])
    def test_nonfinite_total_raises_numerical_instability(self, acetate_column, total):
        from porousmedialab.lab import NumericalInstabilityError

        col = acetate_column
        col.species['HA']['concentration'][1, 1] = total
        with pytest.raises(NumericalInstabilityError, match=r"Non-finite total.*HA.*time index 1"):
            col.acid_base_solve_ph(1)

    def test_overflowing_charge_bounds_raise_numerical_instability(self, acetate_column):
        from porousmedialab.lab import NumericalInstabilityError

        col = acetate_column
        # A divalent ion at the largest finite total overflows the charge bound.
        col.acid_base_components[-1]['pH_object'].charge = 2
        col.species['Na']['concentration'][:, 1] = [0.05, 1e308, 0.05]
        with np.errstate(all='raise'):
            with pytest.raises(NumericalInstabilityError, match=r"charge bounds.*time index 1"):
                col.acid_base_solve_ph(1)

    def test_system_state_after_run_is_scalar(self):
        from scipy.optimize import OptimizeResult

        col = Column(length=2, dx=1, tend=0.02, dt=0.01, w=0)
        # Linear totals between Dirichlet end values stay fixed during the run.
        profiles = {'HA': [0.1, 0.125, 0.15], 'A': [0, 0, 0], 'Na': [0.001, 0.0905, 0.18]}
        for name, profile in profiles.items():
            col.add_species(theta=1, name=name, D=0.01, init_conc=np.array(profile, dtype=float),
                            bc_top_value=profile[0], bc_top_type='dirichlet',
                            bc_bot_value=profile[-1], bc_bot_type='dirichlet')
        col.add_acid(['HA', 'A'], pKa=[4.76])
        col.add_ion('Na', charge=1)
        col.solve(verbose=False)

        pH = col.species['pH']['concentration'][:, -1]
        # 80-digit bisection of h - Kw/h + Na - total*Ka/(h+Ka) = 0.
        expected = [3.0466526123130793, 5.178944619512967, 12.477121296376213]
        assert_allclose(pH, expected, atol=1e-10, rtol=0)
        system = col.acid_base_system
        acid, ion = system.species
        assert np.ndim(acid.conc) == np.ndim(ion.conc) == 0
        assert acid.conc == pytest.approx(0.15, abs=1e-15) and ion.conc == 0.18
        assert isinstance(system.pH, np.float64) and system.pH == pH[-1]
        result = system.pHsolution
        assert isinstance(result, OptimizeResult) and result.success and result.status == 0
        assert result.x.shape == (1,) and result.x[0] == system.pH
        assert np.ndim(result.fun) == 0 and result.fun <= 1e-14
        assert result.nit >= 1
        assert system._diff_pos_neg(np.linspace(0, 14, 15)).shape == (15,)


class TestColumnPlotMethods:
    """Tests that plot methods exist (smoke tests)."""

    def test_has_plot_methods(self):
        """Column should have plot methods defined."""
        col = Column(length=10, dx=1, tend=1.0, dt=0.01)
        assert hasattr(col, 'plot_profiles')
        assert hasattr(col, 'plot_profile')
        assert hasattr(col, 'contour_plot')
        assert hasattr(col, 'plot_depths')
        assert hasattr(col, 'plot_times')


class TestColumnSaveLoad:
    """Tests for saving and loading profiles."""

    def test_save_final_profiles(self, tmp_path):
        """save_final_profiles should create CSV files."""
        col = Column(length=10, dx=1, tend=0.01, dt=0.001, w=0)
        col.add_species(
            theta=1, name='C', D=1.0, init_conc=1.0,
            bc_top_value=1, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='dirichlet'
        )
        col.solve(verbose=False)
        col.save_final_profiles(directory=tmp_path)

        assert (tmp_path / 'C.csv').exists()

    def test_load_initial_conditions_from_directory(self, tmp_path):
        """load_initial_conditions should read profiles from the requested directory."""
        source = Column(length=10, dx=1, tend=0.01, dt=0.001, w=0)
        source.add_species(
            theta=1, name='C', D=1.0, init_conc=np.linspace(0, 1, 11),
            bc_top_value=0, bc_top_type='dirichlet',
            bc_bot_value=1, bc_bot_type='dirichlet'
        )
        source.save_final_profiles(directory=tmp_path)

        target = Column(length=10, dx=1, tend=0.01, dt=0.001, w=0)
        target.add_species(
            theta=1, name='C', D=1.0, init_conc=0,
            bc_top_value=0, bc_top_type='dirichlet',
            bc_bot_value=1, bc_bot_type='dirichlet'
        )
        target.load_initial_conditions(directory=tmp_path)

        assert_allclose(target.species['C']['init_conc'], source.profiles['C'])

    def test_load_initial_conditions_with_no_transport_species(self, tmp_path):
        """Loading ICs for a model containing a no-transport / D=0 species must
        not try to rebuild that species' (nonexistent) transport matrices."""
        source = Column(length=4, dx=1, tend=0.01, dt=0.001, w=0)
        source.add_species(
            theta=1, name='O2', D=1.0, init_conc=np.linspace(0, 1, 5),
            bc_top_value=0, bc_top_type='dirichlet',
            bc_bot_value=1, bc_bot_type='dirichlet')
        source.add_species(
            theta=1, name='immobile', D=0, init_conc=np.linspace(2, 3, 5),
            bc_top_value=0, bc_top_type='flux',
            bc_bot_value=0, bc_bot_type='flux', int_transport=False)
        source.save_final_profiles(directory=tmp_path)

        target = Column(length=4, dx=1, tend=0.01, dt=0.001, w=0)
        target.add_species(
            theta=1, name='O2', D=1.0, init_conc=0,
            bc_top_value=0, bc_top_type='dirichlet',
            bc_bot_value=1, bc_bot_type='dirichlet')
        target.add_species(
            theta=1, name='immobile', D=0, init_conc=0,
            bc_top_value=0, bc_top_type='flux',
            bc_bot_value=0, bc_bot_type='flux', int_transport=False)
        target.load_initial_conditions(directory=tmp_path)  # must not raise

        assert_allclose(target.species['immobile']['init_conc'],
                        source.profiles['immobile'])
        assert 'AL_lu' not in target.species['immobile']  # no factorization


class TestColumnTier4Followups:
    """Coverage gaps surfaced by the Tier-4 review: LU-cache invalidation after a
    boundary-condition change, and the new Column allow_negative wiring."""

    def test_lu_cache_refreshed_on_bc_change(self):
        """change_boundary_conditions rebuilds AL; the cached LU factorization
        must be refreshed to match, or transport solves would use a stale AL."""
        import scipy.sparse.linalg as sla
        col = Column(length=5, dx=1, tend=0.05, dt=0.01, w=0)
        col.add_species(theta=1, name='O2', D=1.0, init_conc=0,
                        bc_top_value=1, bc_top_type='dirichlet',
                        bc_bot_value=0, bc_bot_type='dirichlet')
        lu_before = col.species['O2']['AL_lu']
        col.change_boundary_conditions('O2', 1, bc_top_value=2,
                                       bc_top_type='neumann',
                                       bc_bot_value=0, bc_bot_type='dirichlet')
        lu_after = col.species['O2']['AL_lu']
        assert lu_after is not lu_before  # cache rebuilt at the template choke point
        B = col.species['O2']['B']
        assert_allclose(lu_after.solve(B),
                        sla.spsolve(col.species['O2']['AL'], B), atol=1e-12)

    def test_column_temperature_stays_negative(self):
        """Column.add_species auto-enrolls 'Temperature' as allow_negative, so a
        Temperature species reaches sub-zero values through Column.solve()."""
        col = Column(length=2, dx=1, tend=1.0, dt=0.1, w=0)
        col.add_species(theta=1, name='Temperature', D=0, init_conc=5.0,
                        bc_top_value=0, bc_top_type='flux',
                        bc_bot_value=0, bc_bot_type='flux', int_transport=False)
        col.constants['k'] = 10.0
        col.rates['Rc'] = 'k'
        col.dcdt['Temperature'] = '-Rc'
        col.solve(verbose=False)
        assert col.species['Temperature']['allow_negative'] is True
        assert np.all(col.species['Temperature']['concentration'][:, -1] < -1.0)

    def test_column_allow_negative_kwarg_stored(self):
        """Explicit allow_negative=True is stored on a non-Temperature species."""
        col = Column(length=2, dx=1, tend=0.02, dt=0.01, w=0)
        col.add_species(theta=1, name='charge', D=0, init_conc=1.0,
                        bc_top_value=0, bc_top_type='flux',
                        bc_bot_value=0, bc_bot_type='flux',
                        int_transport=False, allow_negative=True)
        assert col.species['charge']['allow_negative'] is True


class TestColumnTransportRhsSync:
    @pytest.mark.parametrize('bcs', [
        ('dirichlet', 1.0, 'dirichlet', 0.0),
        ('flux', 0.3, 'dirichlet', 0.0),
        ('dirichlet', 1.0, 'neumann', 0.0),
        ('flux', 0.2, 'flux', 0.0),
    ])
    @pytest.mark.parametrize('ode_method', [
        None, 'scipy', 'scipy_sequential', 'rk4', 'butcher5',
    ])
    def test_repeated_solve_bit_identical(self, bcs, ode_method):
        top_type, top_value, bot_type, bot_value = bcs
        col = Column(length=10, dx=0.5, tend=1.0, dt=0.05, w=0.2,
                     ode_method=ode_method)
        col.add_species(theta=0.8, name='A', D=1.0, init_conc=0.4,
                        bc_top_value=top_value, bc_top_type=top_type,
                        bc_bot_value=bot_value, bc_bot_type=bot_type)
        col.add_species(theta=1, name='P', D=0, init_conc=0.1,
                        bc_top_value=0, bc_top_type='flux',
                        bc_bot_value=0, bc_bot_type='flux', int_transport=False)
        if ode_method is not None:
            col.constants['k'] = 0.7
            col.rates['R'] = 'k * A'
            col.dcdt['A'] = '-R'
            col.dcdt['P'] = 'R'

        initial_rhs = col.species['A']['B'].copy()
        col.reset()
        np.testing.assert_array_equal(col.species['A']['B'], initial_rhs)
        col.solve(verbose=False)
        first = {name: sp['concentration'].copy() for name, sp in col.species.items()}
        col.solve(verbose=False)
        for name, expected in first.items():
            np.testing.assert_array_equal(col.species[name]['concentration'], expected)

        col.reset()
        np.testing.assert_array_equal(col.species['A']['B'], initial_rhs)
        for name, expected in first.items():
            np.testing.assert_array_equal(col.profiles[name], expected[:, 0])
        assert 'B' not in col.species['P']

    @staticmethod
    def _carbonate_column(mixed_bc=False):
        col = Column(length=10, dx=0.5, tend=0.2, dt=0.02, ode_method='rk4')
        initial = np.where(col.x <= 5, 0.01, 0.0)
        for name, diffusion, concentration in [
            ('H2CO3', 1.0, initial),
            ('HCO3', 0.3, 0.0),
            ('CO3', 0.3, 0.0),
            ('Na', 1.0, initial),
        ]:
            top_dirichlet = mixed_bc and name == 'HCO3'
            col.add_species(theta=1, name=name, D=diffusion, init_conc=concentration,
                            bc_top_value=0.001 if top_dirichlet else 0.0,
                            bc_top_type='dirichlet' if top_dirichlet else 'flux',
                            bc_bot_value=0, bc_bot_type='flux')
        col.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.35, 10.33], charge=0)
        col.add_ion('Na', charge=1)
        return col

    def test_acid_base_equilibrium_refreshes_initial_rhs(self):
        col = self._carbonate_column()
        col.create_acid_base_system()
        col.acid_base_equilibrium_solve(0)

        bicarbonate = col.species['HCO3']
        np.testing.assert_array_equal(bicarbonate['B'],
                                      bicarbonate['AR'] @ col.profiles['HCO3'])

    def test_rate_free_acid_base_transport_matches_zero_rate(self):
        rate_free = self._carbonate_column()
        reference = self._carbonate_column()
        reference.rates['R'] = '0 * H2CO3'
        reference.dcdt['H2CO3'] = '-R'
        rate_free.solve(verbose=False)
        reference.solve(verbose=False)

        for name in ('H2CO3', 'HCO3', 'CO3'):
            assert_allclose(rate_free.species[name]['concentration'],
                            reference.species[name]['concentration'], rtol=0, atol=1e-12)

    def test_mixed_bc_acid_base_rerun_preserves_speciation(self):
        col = self._carbonate_column(mixed_bc=True)
        col.solve(verbose=False)
        first = {name: sp['concentration'].copy() for name, sp in col.species.items()}
        col.solve(verbose=False)

        # Re-speciating the stored t=0 concentrations can introduce roundoff.
        for name, expected in first.items():
            assert_allclose(col.species[name]['concentration'], expected,
                            rtol=1e-12, atol=1e-15)

    def test_dirichlet_kinetics_use_speciated_boundary_concentration(self):
        col = Column(length=2, dx=1, tend=0.01, dt=0.01, ode_method='rk4')
        for name, initial in [('HAc', 0.08), ('Ac', 0.02), ('Na', 0.05)]:
            col.add_species(theta=1, name=name, D=0.01, init_conc=initial,
                            bc_top_value=initial, bc_top_type='dirichlet',
                            bc_bot_value=initial, bc_bot_type='dirichlet')
        col.add_species(theta=1, name='P', D=0, init_conc=0,
                        bc_top_value=0, bc_top_type='flux',
                        bc_bot_value=0, bc_bot_type='flux', int_transport=False)
        col.add_acid(['HAc', 'Ac'], pKa=[4.76], charge=0)
        col.add_ion('Na', charge=1)
        col.rates['R'] = 'HAc'
        col.dcdt['HAc'] = '-R'
        col.dcdt['P'] = 'R'
        col.solve(verbose=False)

        pH = col.species['pH']['concentration'][[0, -1], 0]
        speciated_acid = 0.1 / (1 + 10 ** (pH - 4.76))
        expected_product = speciated_acid * -np.expm1(-col.dt)
        assert_allclose(col.species['P']['concentration'][[0, -1], 1],
                        expected_product, rtol=1e-9, atol=0)


class TestColumnVariablePorosity:
    def test_closed_column_keeps_uniform_profile_and_mass(self):
        col = Column(length=10, dx=0.25, tend=2.0, dt=0.005)
        theta = 0.5 + 0.4 * np.exp(-col.x / 3)
        col.add_species(theta=theta, name='C', D=1.0, w=0.0, init_conc=1.0,
                        bc_top_value=0, bc_top_type='flux',
                        bc_bot_value=0, bc_bot_type='flux')
        col.solve(verbose=False)

        concentration = col.species['C']['concentration']
        weights = np.ones(col.N)
        weights[[0, -1]] = 0.5
        mass = col.dx * (weights * theta) @ concentration
        assert_allclose(concentration, 1.0, rtol=0, atol=1e-12)
        assert_allclose(mass / mass[0], 1.0, rtol=0, atol=1e-12)

    def test_single_node_column_rejected(self):
        col = Column(length=0, dx=0.1, tend=1.0, dt=0.1)
        with pytest.raises(ValueError, match='N must be an integer >= 2'):
            col.add_species(theta=0.9, name='C', D=1.0, init_conc=1.0,
                            bc_top_value=0, bc_top_type='flux',
                            bc_bot_value=0, bc_bot_type='flux')


class TestColumnUntransportedBoundaryTypes:
    def test_none_boundary_types_are_kept_without_transport(self):
        col = Column(length=1, dx=0.1, tend=0.05, dt=0.01)
        col.add_species(1, 'A', 0, 1.0, None, None, None, None, int_transport=False)
        col.add_species(1, 'B', 0, 1.0, 0, 'DIRICHLET', 0, 'Flux', int_transport=False)

        assert col.species['A']['bc_top_type'] is None
        assert col.species['A']['bc_bot_type'] is None
        assert col.species['B']['bc_top_type'] == 'dirichlet'
        assert col.species['B']['bc_bot_type'] == 'flux'
        col.solve(verbose=False)
        np.testing.assert_array_equal(col.profiles['A'], 1.0)

    @pytest.mark.parametrize('top, bottom, side', [
        (None, 'flux', 'top'), ('dirichlet', None, 'bottom')])
    def test_none_boundary_type_with_transport_raises(self, top, bottom, side):
        from porousmedialab.desolver import InvalidBoundaryConditionError

        col = Column(length=1, dx=0.1, tend=0.05, dt=0.01)
        with pytest.raises(InvalidBoundaryConditionError,
                           match=f"{side} boundary condition type: 'None'"):
            col.add_species(1, 'A', 1e-2, 1.0, 1.0, top, 0, bottom)


class TestColumnDirectDcdt:
    @pytest.mark.parametrize('transport', [True, False],
                             ids=['transported', 'untransported'])
    @pytest.mark.parametrize('method, rtol', [
        ('scipy', 1e-4), ('scipy_sequential', 1e-2),
        ('rk4', 1e-8), ('butcher5', 1e-11)])
    def test_first_order_decay_without_named_rates(self, method, rtol, transport):
        col = Column(length=1, dx=0.1, tend=0.5, dt=0.01, ode_method=method)
        if transport:
            col.add_species(1, 'A', 1e-3, 1.0, 0, 'flux', 0, 'flux')
        else:
            col.add_species(1, 'A', 0, 1.0, None, None, None, None,
                            int_transport=False)
        col.constants['k'] = 2.0
        col.dcdt['A'] = '-k * A'

        col.solve(verbose=False)

        assert_allclose(col.species['A']['concentration'][:, -1],
                        np.exp(-1.0), rtol=rtol)

    @pytest.mark.parametrize('zero', ['0', '0.0', ' 0 ', 0, 0.0])
    def test_literal_zero_dcdt_skips_the_reaction_step(self, zero):
        col = Column(length=1, dx=0.1, tend=0.05, dt=0.01)
        col.add_species(1, 'A', 1e-2, 0.0, 0.0, 'flux', 0, 'flux')
        col.dcdt['A'] = zero

        col.solve(verbose=False)

        # A reaction step would apply the concentration floor.
        np.testing.assert_array_equal(col.species['A']['concentration'], 0.0)
