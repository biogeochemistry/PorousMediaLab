"""Tests for Column model (1D advection-diffusion-reaction)."""

import inspect
import warnings

import numexpr as ne
import pytest
import numpy as np
from numpy.testing import assert_allclose

from tests.physics_helpers import column_inventory
from porousmedialab.column import Column
from porousmedialab import desolver
from porousmedialab.desolver import InvalidBoundaryConditionError, TransportStabilityWarning


@pytest.fixture
def record_numexpr_threads(monkeypatch):
    previous_count = ne.get_num_threads()
    set_threads = ne.set_num_threads
    calls = []

    def record(count):
        calls.append(count)
        return set_threads(count)

    monkeypatch.setattr(ne, 'set_num_threads', record)
    try:
        yield calls
    finally:
        set_threads(previous_count)


class TestColumnInitialization:
    """Tests for Column class initialization."""

    @pytest.mark.parametrize('count', [0, -1])
    def test_numexpr_threads_must_be_positive(self, count):
        with pytest.raises(ValueError, match='numexpr_threads must be positive'):
            Column(length=1, dx=0.5, tend=0.1, dt=0.01, numexpr_threads=count)

    def test_constructor_configures_numexpr_threads(self, record_numexpr_threads):
        Column(length=1, dx=0.5, tend=0.1, dt=0.01, numexpr_threads=2)
        assert record_numexpr_threads == [2]
        assert ne.get_num_threads() == 2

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

    @pytest.mark.filterwarnings('ignore::porousmedialab.desolver.TransportStabilityWarning')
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

    @pytest.mark.filterwarnings('ignore::porousmedialab.desolver.TransportStabilityWarning')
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

    @pytest.mark.filterwarnings('ignore::porousmedialab.desolver.TransportStabilityWarning')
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


class TestColumnReactions:
    """Tests for reactions in Column model."""

    def test_first_order_decay_in_column(self):
        """A uniform reacting column follows the same decay at every node."""
        col = Column(length=10, dx=0.5, tend=1, dt=0.01, ode_method='rk4')
        col.add_species(
            theta=1, name='A', D=0.1, init_conc=1.0,
            bc_top_value=0, bc_top_type='flux',
            bc_bot_value=0, bc_bot_type='flux',
        )
        col.constants['k'] = 1.0
        col.rates['R'] = 'k * A'
        col.dcdt['A'] = '-R'
        col.solve(verbose=False)

        expected = np.broadcast_to(np.exp(-col.time), (col.N, col.time.size))
        assert_allclose(col.A.concentration, expected, rtol=1e-9, atol=0)

    def test_first_order_decay_steady_state_refines_with_strang_splitting(self):
        errors = []
        # Baseline max errors: 3.7875e-4 (coarse) and 9.4996e-5 (fine).
        for dx, dt, tolerance in [(0.05, 0.01, 2e-3), (0.025, 0.005, 3e-4)]:
            col = Column(length=3, dx=dx, tend=10, dt=dt, splitting='strang')
            D, k = 0.1, 1
            col.add_species(
                theta=1, name='A', D=D, init_conc=0,
                bc_top_value=1, bc_top_type='dirichlet',
                bc_bot_value=0, bc_bot_type='flux',
            )
            col.constants['k'] = k
            col.rates['R'] = 'k * A'
            col.dcdt['A'] = '-R'
            col.solve(verbose=False)

            m = np.sqrt(k / D)
            exact = np.cosh(m * (col.length - col.x)) / np.cosh(m * col.length)
            actual = col.A.concentration[:, -1]
            assert_allclose(actual, exact, rtol=0, atol=tolerance)
            errors.append(np.max(np.abs(actual - exact)))

        assert errors[1] <= errors[0] / 3


def test_change_concentration_profile_applies_boundary_and_refreshes_next_step():
    def column(initial):
        col = Column(length=2, dx=0.5, tend=0.02, dt=0.01)
        col.add_species(
            theta=1, name='C', D=1, init_conc=initial,
            bc_top_value=1, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='flux',
        )
        return col

    updated = column(0)
    new = np.array([3, 0.5, 0.7, 0.8, 0.4])
    fresh = column(new)
    updated.change_concentration_profile('C', 0, new)
    assert_allclose(updated.profiles['C'], [1, 0.5, 0.7, 0.8, 0.4], rtol=0, atol=0)
    updated.integrate_one_timestep(1)
    fresh.integrate_one_timestep(1)
    assert_allclose(updated.C.concentration[:, 1], fresh.C.concentration[:, 1], rtol=0, atol=0)


class TestColumnBoundaryConditions:
    """Tests for different boundary condition combinations."""

    def test_warning_names_species_and_points_to_matrix_build_caller(self, tmp_path):
        col = Column(length=4, dx=1, tend=0.02, dt=0.01, w=5)
        with pytest.warns(TransportStabilityWarning, match="species 'A'") as caught:
            expected_lineno = inspect.currentframe().f_lineno + 1
            col.add_species(theta=1, name='A', D=1.0, init_conc=1.0,
                            bc_top_value=0, bc_top_type='flux',
                            bc_bot_value=0, bc_bot_type='dirichlet')
        assert len(caught) == 1
        assert caught[0].filename == __file__
        assert caught[0].lineno == expected_lineno

        with warnings.catch_warnings():
            warnings.simplefilter('error', TransportStabilityWarning)
            col.solve(verbose=False)
            col.change_boundary_conditions('A', 1, 0.1, 'flux', 0, 'dirichlet')
        with pytest.warns(TransportStabilityWarning, match="species 'A'") as caught:
            expected_lineno = inspect.currentframe().f_lineno + 1
            col.change_boundary_conditions('A', 1, 0.1, 'danckwerts', 0, 'dirichlet')
        assert len(caught) == 1
        assert caught[0].filename == __file__
        assert caught[0].lineno == expected_lineno

        col.save_final_profiles(directory=tmp_path)
        with pytest.warns(TransportStabilityWarning, match="species 'A'") as caught:
            expected_lineno = inspect.currentframe().f_lineno + 1
            col.load_initial_conditions(directory=tmp_path)
        assert len(caught) == 1
        assert caught[0].filename == __file__
        assert caught[0].lineno == expected_lineno

        with pytest.warns(TransportStabilityWarning, match="species 'A'") as caught:
            expected_lineno = inspect.currentframe().f_lineno + 1
            col.template_AL_AR('A')
        assert len(caught) == 1
        assert caught[0].filename == __file__
        assert caught[0].lineno == expected_lineno

    def test_value_and_alias_changes_reuse_matrices_and_apply_values(self, capsys):
        col = self._deposition_column(0, 'flux', 0.0, 'dirichlet', 0.0)
        matrices = {key: col.C[key] for key in ('AL', 'AR', 'AL_lu')}
        col.change_boundary_conditions('C', 0, 0.5, 'flux', 0, 'dirichlet')
        assert capsys.readouterr().out == ''
        assert col.C.B[0] == pytest.approx(2 * col.dt / col.dx * 0.5)
        col.change_boundary_conditions('C', 1, 0.5, 'NEUMANN', 0, 'constant', verbose=True)
        assert capsys.readouterr().out == f'Boundary conditions changed for C at time {col.time[1]}\n'
        assert col.C.bc_top_type == 'neumann'
        assert col.C.bc_bot_type == 'constant'
        assert all(col.C[key] is old for key, old in matrices.items())

    def test_invalid_boundary_change_preserves_species_and_profile(self):
        col = self._deposition_column(0, 'flux', 0.0, 'dirichlet', 0.0)
        before = dict(col.C)
        previous_profile = col.profiles['C']
        with pytest.raises(InvalidBoundaryConditionError, match='bottom boundary'):
            col.change_boundary_conditions('C', 1, 0.5, 'danckwerts', 2, 'invalid')
        assert col.C.keys() == before.keys()
        assert all(col.C[key] is value for key, value in before.items())
        assert col.profiles['C'] is previous_profile

    def test_warning_as_error_leaves_new_species_unregistered(self):
        col = Column(length=4, dx=1, tend=0.02, dt=0.01, w=5)
        with warnings.catch_warnings():
            warnings.simplefilter('error', TransportStabilityWarning)
            with pytest.raises(TransportStabilityWarning):
                col.add_species(theta=1, name='A', D=1, init_conc=1,
                                bc_top_type='flux', bc_top_value=0,
                                bc_bot_type='dirichlet', bc_bot_value=0)
        assert 'A' not in col.species
        assert 'A' not in col.profiles

    def test_warning_as_error_preserves_profile_during_initial_condition_load(self, tmp_path):
        col = self._deposition_column(0, 'flux', 0.0, 'dirichlet', 0.0)
        profile = col.profiles['C'].copy()
        rhs = col.C.B.copy()
        np.savetxt(tmp_path / 'C.csv', np.column_stack((col.x, np.ones(col.N))), delimiter=',')
        col.C.w = 5
        with warnings.catch_warnings():
            warnings.simplefilter('error', TransportStabilityWarning)
            with pytest.raises(TransportStabilityWarning):
                col.load_initial_conditions(directory=tmp_path)
        np.testing.assert_array_equal(col.profiles['C'], profile)
        np.testing.assert_array_equal(col.C.concentration[:, 0], profile)
        np.testing.assert_array_equal(col.C.B, rhs)

    def test_invalid_bottom_flux_preserves_rhs_and_boundary_values(self):
        col = Column(length=2, dx=1, tend=0.02, dt=0.01)
        col.add_species(theta=1, name='C', D=1.0, init_conc=1.0,
                        bc_top_type='flux', bc_top_value=0.3,
                        bc_bot_type='flux', bc_bot_value=0)
        rhs = col.C.B
        previous_rhs = rhs.copy()
        with pytest.raises(TypeError):
            col.change_boundary_conditions('C', 0, 1.0, 'flux', 'bad', 'flux')
        assert col.C.B is rhs
        np.testing.assert_array_equal(rhs, previous_rhs)
        assert (col.C.bc_top_value, col.C.bc_bot_value) == (0.3, 0.0)
        expected = np.linalg.solve(col.C.AL.toarray(), previous_rhs)
        col.transport_integrate_one_element('C', 1)
        assert_allclose(col.profiles['C'], expected, rtol=0, atol=1e-14)

    @pytest.mark.parametrize('warnings_as_errors', [False, True])
    def test_singular_boundary_change_warns_before_factorization(self, warnings_as_errors):
        col = Column(length=1, dx=1, tend=2, dt=1, w=4)
        col.add_species(theta=1, name='A', D=1, init_conc=[1, 2],
                        bc_top_type='dirichlet', bc_top_value=1,
                        bc_bot_type='dirichlet', bc_bot_value=2)
        old_objects = {key: col.A[key] for key in ('AL', 'AR', 'AL_lu', 'B')}
        rhs = col.A.B.copy()
        if warnings_as_errors:
            with warnings.catch_warnings():
                warnings.simplefilter('error', TransportStabilityWarning)
                with pytest.raises(TransportStabilityWarning, match='non-positive implicit diagonal'):
                    col.change_boundary_conditions('A', 1, 0, 'flux', 2, 'dirichlet')
        else:
            with pytest.warns(TransportStabilityWarning, match='non-positive implicit diagonal'):
                with pytest.raises(RuntimeError, match='singular'):
                    col.change_boundary_conditions('A', 1, 0, 'flux', 2, 'dirichlet')
        assert (col.A.bc_top_type, col.A.bc_top_value) == ('dirichlet', 1)
        assert all(col.A[key] is old for key, old in old_objects.items())
        np.testing.assert_array_equal(col.A.B, rhs)
        col.transport_integrate_one_element('A', 1)
        np.testing.assert_array_equal(col.profiles['A'], [1, 2])

    def test_immobile_species_accepts_none_boundary_types(self):
        col = Column(length=2, dx=1, tend=0.02, dt=0.01)
        col.add_species(theta=1, name='A', D=0, init_conc=1, bc_top_value=0,
                        bc_top_type=None, bc_bot_value=0, bc_bot_type=None,
                        int_transport=False)
        col.change_boundary_conditions('A', 1, 3, None, 4, None)
        assert (col.A.bc_top_type, col.A.bc_top_value) == (None, 3)
        assert (col.A.bc_bot_type, col.A.bc_bot_value) == (None, 4)
        assert 'AL_lu' not in col.A
        assert col.A.concentration[0, 0] == 1

    def test_direct_boundary_type_mutation_revalidates_cached_kinds(self):
        col = self._deposition_column(0, 'flux', 0.0, 'dirichlet', 0.0)
        col.C.bc_top_type = 'invalid'
        with pytest.raises(InvalidBoundaryConditionError, match='top boundary'):
            col.update_matrices_due_to_bc('C', 0)

    def test_explicit_change_rebuilds_matrix_after_direct_kind_edit(self):
        col = self._deposition_column(0, 'flux', 0.0, 'dirichlet', 0.0)
        old_lu = col.C.AL_lu
        col.C.bc_top_type = 'dirichlet'
        col.C.bc_top_value = 0.5
        col.update_matrices_due_to_bc('C', 0)
        col.change_boundary_conditions('C', 0, 0.5, 'dirichlet', 0, 'dirichlet')
        assert col.C.AL_lu is not old_lu
        assert col.C.AL[0, 1] == 0
        assert col.C.B[0] == 0.5

    def test_explicit_refresh_applies_direct_diffusion_edit(self):
        col = self._deposition_column(0, 'dirichlet', 1.0, 'dirichlet', 0.0)
        old_AL = col.C.AL
        col.C.D *= 2
        col.change_boundary_conditions('C', 0, 2.0, 'dirichlet', 0.0, 'dirichlet')
        assert col.C.AL is old_AL

        col.template_AL_AR('C')
        col.update_matrices_due_to_bc('C', 0)
        assert col.C.AL[1, 0] == 2 * old_AL[1, 0]
        np.testing.assert_array_equal(col.C.B, col.C.AR @ col.profiles['C'])

    def test_neumann_neumann_bc(self):
        """Zero flux at both ends conserves a variable-porosity inventory."""
        col = Column(length=10, dx=0.5, tend=0.1, dt=0.001, w=0)
        theta = 0.4 + 0.3 * np.exp(-col.x / 3)
        col.add_species(
            theta=theta, name='C', D=1, init_conc=np.exp(-(col.x - 4)**2),
            bc_top_value=0, bc_top_type='flux',
            bc_bot_value=0, bc_bot_type='flux',
        )
        col.solve(verbose=False)

        mass = column_inventory(col)
        assert_allclose(mass, mass[0], rtol=1e-12, atol=0)
        concentration = col.C.concentration
        assert np.max(np.abs(concentration[:, -1] - concentration[:, 0])) > 1e-2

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

    def _deposition_column(self, w, top, g_top, bot, g_bot):
        col = Column(length=10, dx=0.5, tend=0.5, dt=0.01, w=w)
        col.add_species(theta=1, name='C', D=1.0, init_conc=0,
                        bc_top_value=g_top, bc_top_type=top, bc_bot_value=g_bot, bc_bot_type=bot)
        return col

    def test_danckwerts_deposition_adds_the_prescribed_mass_at_peclet_above_two(self):
        # Cell Péclet number is 2.5.
        with pytest.warns(TransportStabilityWarning, match="bottom 'danckwerts' outlet"):
            col = self._deposition_column(5, 'danckwerts', 10.0, 'danckwerts', 0.0)
        col.solve(verbose=False)
        C = col.species['C']['concentration']
        assert_allclose(column_inventory(col), 10.0 * col.time, rtol=0, atol=1e-12)
        assert C.min() > -1e-12

    def test_reset_restarts_total_flux_transport_from_initial_profile(self):
        col = self._deposition_column(1, 'total_flux', 0.3, 'danckwerts', 0.0)
        col.integrate_one_timestep(1)
        first_step = col.profiles['C'].copy()
        col.integrate_one_timestep(2)

        col.reset()
        assert_allclose(col.profiles['C'], 0.0, rtol=0, atol=0)
        col.integrate_one_timestep(1)

        assert_allclose(column_inventory(col)[1], 0.3 * col.dt, rtol=0, atol=1e-12)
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
        mass_change = np.diff(column_inventory(col))
        assert_allclose(mass_change[:2], col.dt * (0.3 + source - open_outflow),
                        rtol=0, atol=1e-12)
        assert_allclose(mass_change[2], col.dt * (0.5 + source), rtol=0, atol=1e-12)

    def test_flux_deposition_keeps_its_sign_at_peclet_above_two(self):
        """'flux' is the diffusive flux: mass grows by the flux plus the advective inflow."""
        with pytest.warns(TransportStabilityWarning, match="top 'neumann' inlet"):
            col = self._deposition_column(5, 'flux', 10.0, 'flux', 0.0)
        col.solve(verbose=False)
        C = col.species['C']['concentration']
        mass = column_inventory(col)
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
        mass = column_inventory(col)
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


def _flux_profile_column(length, dx, theta, profile, D=2.0, w=0.5, n_times=3):
    """Return an unsolved column holding profile(x) scaled by 1, 1.5, 2, ..."""
    col = Column(length=length, dx=dx, tend=0.1 * (n_times - 1), dt=0.1, w=w)
    col.add_species(
        theta=1, name='C', D=D, init_conc=0,
        bc_top_value=0, bc_top_type='dirichlet',
        bc_bot_value=0, bc_bot_type='dirichlet',
        w=w, int_transport=False
    )
    col.species['C']['theta'] = np.asarray(theta(col.x), dtype=float)
    scale = 1.0 + 0.5 * np.arange(n_times)
    col.species['C']['concentration'] = profile(col.x)[:, None] * scale
    return col, scale


def _solved_flux_column(theta, top, bottom, tend, D=1.0, dx=0.1, dt=0.0025):
    """Return a solved diffusion column of length 1 with w = 0."""
    col = Column(length=1, dx=dx, tend=tend, dt=dt, w=0)
    col.add_species(
        theta=theta, name='C', D=D, init_conc=0,
        bc_top_value=top[1], bc_top_type=top[0],
        bc_bot_value=bottom[1], bc_bot_type=bottom[0]
    )
    col.solve(verbose=False)
    return col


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

    @pytest.mark.parametrize('order', [0, 5, True, np.bool_(True), 4.0, '4'])
    def test_flux_estimators_reject_invalid_order(self, order):
        """Only the integers 1 to 4 are accepted as order."""
        col, _ = _flux_profile_column(3.0, 0.5, np.ones_like, lambda x: x)
        with pytest.raises(ValueError,
                           match="order must be one of 1, 2, 3, or 4"):
            col.estimate_flux_at_top('C', order=order)

    def test_flux_estimators_accept_numpy_integer_order(self):
        """A NumPy integer order selects the same stencil as the int."""
        col, _ = _flux_profile_column(3.0, 0.5, np.ones_like, lambda x: x**3)
        assert_allclose(col.estimate_flux_at_top('C', order=np.int64(3)),
                        col.estimate_flux_at_top('C', order=3), rtol=0)

    def test_flux_estimators_report_unknown_species_first(self):
        """An unknown species raises KeyError even with an invalid order."""
        col, _ = _flux_profile_column(3.0, 0.5, np.ones_like, lambda x: x)
        with pytest.raises(KeyError):
            col.estimate_flux_at_top('missing', order=5)

    def test_flux_estimators_need_order_plus_one_nodes(self):
        """order needs order + 1 nodes; fewer raise ValueError at both ends."""
        for order in (1, 2, 3, 4):
            enough, _ = _flux_profile_column(
                float(order), 1.0, np.ones_like, lambda x: x)
            assert enough.N == order + 1
            assert np.isfinite(
                enough.estimate_flux_at_top('C', order=order)).all()
            assert np.isfinite(
                enough.estimate_flux_at_bottom('C', order=order)).all()
            short, _ = _flux_profile_column(
                float(order - 1), 1.0, np.ones_like, lambda x: x)
            assert short.N == order
            message = f"order={order} needs at least {order + 1} grid nodes"
            for estimate in (short.estimate_flux_at_top,
                             short.estimate_flux_at_bottom):
                with pytest.raises(ValueError, match=message):
                    estimate('C', order=order)

    @pytest.mark.parametrize('order', [1, 2, 3, 4])
    def test_flux_stencils_recover_polynomials_at_boundary_nodes(self, order):
        """Order p returns theta_b*(D*dC/dx -/+ w*C) exactly for degree p."""
        poly = np.polynomial.Polynomial(
            [1.3, -0.7, 0.45, -0.21, 0.05][:order + 1])
        col, scale = _flux_profile_column(
            3.0, 0.5, lambda x: 1.0 - 0.1 * x + 0.03 * x**2, poly)
        theta, D, w, length = col.species['C']['theta'], 2.0, 0.5, 3.0
        top = theta[0] * (D * poly.deriv()(0.0) - w * poly(0.0)) * scale
        bottom = theta[-1] * (
            -D * poly.deriv()(length) + w * poly(length)) * scale
        assert_allclose(col.estimate_flux_at_top('C', order=order), top,
                        rtol=1e-12)
        assert_allclose(col.estimate_flux_at_bottom('C', order=order), bottom,
                        rtol=1e-12)
        idx = slice(1, None)
        assert_allclose(col.estimate_flux_at_top('C', idx=idx, order=order),
                        top[1:], rtol=1e-12)
        assert_allclose(col.estimate_flux_at_bottom('C', idx=idx, order=order),
                        bottom[1:], rtol=1e-12)

    def test_flux_stencils_are_anchored_at_boundary_nodes(self):
        """A parabola with zero slope at the boundary gives the one-cell
        difference dx for order 1 and zero for orders 2 to 4."""
        dx = 0.1
        top, scale = _flux_profile_column(
            1.0, dx, np.ones_like, lambda x: x**2, D=1.0, w=0.0)
        bottom, _ = _flux_profile_column(
            1.0, dx, np.ones_like, lambda x: (1.0 - x)**2, D=1.0, w=0.0)
        assert_allclose(top.estimate_flux_at_top('C', order=1), dx * scale,
                        rtol=1e-12)
        assert_allclose(bottom.estimate_flux_at_bottom('C', order=1),
                        dx * scale, rtol=1e-12)
        for order in (2, 3, 4):
            assert_allclose(top.estimate_flux_at_top('C', order=order), 0.0,
                            atol=1e-12)
            assert_allclose(bottom.estimate_flux_at_bottom('C', order=order),
                            0.0, atol=1e-12)

    @pytest.mark.parametrize('order', [1, 2, 3, 4])
    def test_flux_vanishes_for_uniform_concentration_with_variable_theta(
            self, order):
        """A uniform profile has no diffusive flux, whatever theta(x) is."""
        col, _ = _flux_profile_column(
            1.0, 0.1, lambda x: 0.9 - 0.4 * x,
            lambda x: np.full_like(x, 0.3), D=1.0, w=0.0)
        assert_allclose(col.estimate_flux_at_top('C', order=order), 0.0,
                        atol=1e-12)
        assert_allclose(col.estimate_flux_at_bottom('C', order=order), 0.0,
                        atol=1e-12)

    def test_steady_state_flux_matches_linear_profile(self):
        """Steady diffusion with constant theta carries
        D*theta*(C_top - C_bot)/L in at the top and out at the bottom."""
        col = _solved_flux_column(
            0.8, ('dirichlet', 1.0), ('dirichlet', 0.25), tend=3.0)
        downward = 1.0 * 0.8 * (1.0 - 0.25) / 1.0
        for order in (1, 2, 3, 4):
            assert_allclose(col.estimate_flux_at_top('C', idx=-1, order=order),
                            -downward, rtol=1e-9)
            assert_allclose(
                col.estimate_flux_at_bottom('C', idx=-1, order=order),
                downward, rtol=1e-9)

    def test_steady_state_flux_with_depth_varying_theta(self):
        """Steady diffusion with theta(x) carries
        D*(C_top - C_bot)/integral(dx/theta). The solved profile and the
        stencils of order 2 to 4 reproduce it to O(dx**2)."""
        col = Column(length=1, dx=0.05, tend=2.0, dt=0.0005, w=0)
        col.add_species(
            theta=0.4 + 0.5 * np.exp(-col.x), name='C', D=1.2, init_conc=0,
            bc_top_value=2.0, bc_top_type='dirichlet',
            bc_bot_value=0.5, bc_bot_type='dirichlet'
        )
        col.solve(verbose=False)
        # integral of dx/(0.4 + 0.5*exp(-x)) from 0 to 1
        resistance = (1.0 + np.log((0.4 + 0.5 * np.exp(-1.0)) / 0.9)) / 0.4
        downward = 1.2 * (2.0 - 0.5) / resistance
        for order in (2, 3, 4):
            assert_allclose(col.estimate_flux_at_top('C', idx=-1, order=order),
                            -downward, rtol=1e-3)
            assert_allclose(
                col.estimate_flux_at_bottom('C', idx=-1, order=order),
                downward, rtol=1e-3)

    def test_flux_estimates_are_positive_out_of_the_column(self):
        """A steady diffusive inflow of 0.5 through one end is reported as
        -0.5 there and as +0.5 at the other end, where it leaves."""
        inflow_top = _solved_flux_column(
            0.8, ('flux', 0.5), ('dirichlet', 0.0), tend=8.0)
        inflow_bottom = _solved_flux_column(
            0.8, ('dirichlet', 0.0), ('flux', 0.5), tend=8.0)
        for order in (1, 2, 3, 4):
            kwargs = dict(idx=-1, order=order)
            assert_allclose(inflow_top.estimate_flux_at_top('C', **kwargs),
                            -0.5, rtol=1e-6)
            assert_allclose(inflow_top.estimate_flux_at_bottom('C', **kwargs),
                            0.5, rtol=1e-6)
            assert_allclose(
                inflow_bottom.estimate_flux_at_bottom('C', **kwargs),
                -0.5, rtol=1e-6)
            assert_allclose(inflow_bottom.estimate_flux_at_top('C', **kwargs),
                            0.5, rtol=1e-6)

    def test_flux_estimators_index_time_and_use_boundary_w(self):
        """An array w contributes its boundary value at every stored time,
        also when the grid and the time axis have the same length."""
        col, scale = _flux_profile_column(
            3.0, 0.5, np.ones_like, lambda x: 1.0 + x, D=1.0, n_times=7)
        assert col.N == col.time.size == 7
        col.species['C']['w'] = np.linspace(0.5, 1.5, col.N)
        top = (1.0 - 0.5 * 1.0) * scale      # theta*(D*dC/dx - w[0]*C[0])
        bottom = (-1.0 + 1.5 * 4.0) * scale  # theta*(-D*dC/dx + w[-1]*C[-1])
        assert_allclose(col.estimate_flux_at_top('C', order=2), top,
                        rtol=1e-12)
        assert_allclose(col.estimate_flux_at_bottom('C', order=2), bottom,
                        rtol=1e-12)
        last = col.estimate_flux_at_top('C', idx=-1, order=2)
        assert np.ndim(last) == 0
        assert_allclose(last, top[-1], rtol=1e-12)
        assert_allclose(col.estimate_flux_at_top('C', idx=[0, 2], order=2),
                        top[[0, 2]], rtol=1e-12)
        mask = np.arange(7) % 3 == 0
        assert_allclose(col.estimate_flux_at_top('C', idx=mask, order=2),
                        top[mask], rtol=1e-12)
        col.species['C']['w'] = [0.5, 1.5]
        with pytest.raises(ValueError):
            col.estimate_flux_at_top('C', order=2)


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
    @pytest.mark.parametrize('splitting,expected_builds', [('lie', 1), ('strang', 2)])
    def test_coupled_step_build_count_and_final_rhs(self, monkeypatch, splitting, expected_builds):
        col = self._carbonate_column(mixed_bc=True)
        col.splitting = splitting
        col.add_species(theta=0.3, name='CO2_g', D=0.5, init_conc=0,
                        bc_top_value=0, bc_top_type='flux',
                        bc_bot_value=0, bc_bot_type='flux')
        col.henry_equilibrium('H2CO3', 'CO2_g', 0.83)
        col.rates['R'] = '0.2 * H2CO3'
        col.dcdt['H2CO3'] = '-R'
        col.H2CO3.bc_top_value = 0.01
        col.integrate_one_timestep(1)

        builds = []
        transport_matvec = desolver._transport_matvec

        def count_builds(matrix, *args, **kwargs):
            builds.append(matrix)
            return transport_matvec(matrix, *args, **kwargs)

        monkeypatch.setattr(desolver, '_transport_matvec', count_builds)
        col.integrate_one_timestep(2)
        for name, species in col.species.items():
            if species['int_transport']:
                assert sum(AR is species.AR for AR in builds) == expected_builds

        col.solve(verbose=False)
        for name in ('H2CO3', 'HCO3', 'CO3', 'Na', 'CO2_g'):
            species = col.species[name]
            profile = col.profiles[name].copy()
            if name == 'HCO3':
                profile[0] = species.bc_top_value
            expected = species.AR @ profile
            if name == 'H2CO3':
                expected[0] += 2 * col.dt / col.dx * species.bc_top_value
            assert_allclose(species.B, expected, rtol=0, atol=1e-14)

    def test_transport_after_interrupted_strang_half_step_uses_surviving_profile(self, monkeypatch):
        col = Column(length=2, dx=1, tend=0.03, dt=0.01, ode_method='rk4', splitting='strang')
        col.add_species(theta=1, name='A', D=1.0, init_conc=[1.0, 3.0, 2.0],
                        bc_top_value=0, bc_top_type='flux',
                        bc_bot_value=0, bc_bot_type='flux')
        col.dcdt['A'] = 'A'
        dt = col.dt
        col.integrate_one_timestep(1)
        previous_profile = col.profiles['A'].copy()
        stale_rhs = col.A.B.copy()

        def interrupt(element, i):
            # The first half-step has stored the reaction result before this call.
            raise KeyboardInterrupt('interrupted before refreshing the transport RHS')

        with monkeypatch.context() as patch:
            patch.setattr(col, '_refresh_transport_after_reaction', interrupt)
            with pytest.raises(KeyboardInterrupt, match='interrupted before refreshing'):
                col.integrate_one_timestep(2)
        assert col.dt == dt
        surviving_profile = col.profiles['A'].copy()
        assert not np.allclose(surviving_profile, previous_profile)
        fresh_rhs = col.A.AR @ surviving_profile
        assert not np.allclose(fresh_rhs, stale_rhs)
        expected = np.linalg.solve(col.A.AL.toarray(), fresh_rhs)
        col.transport_integrate_one_element('A', 3)
        assert_allclose(col.profiles['A'], expected, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(col.A.B, col.A.AR @ col.profiles['A'])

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


@pytest.mark.parametrize('grid_kind', ['uniform', 'from_grid'])
@pytest.mark.parametrize('top_kind', ['dirichlet', 'flux', 'total_flux'])
@pytest.mark.parametrize('bot_kind', ['dirichlet', 'flux', 'total_flux'])
@pytest.mark.parametrize('pin_step', [0, 1])
def test_boundary_update_without_rhs_matches_boundary_functions(
        monkeypatch, grid_kind, top_kind, bot_kind, pin_step):
    from porousmedialab import _column_transport

    def make_col(with_exchange=False):
        if grid_kind == 'uniform':
            col = Column(1.0, 0.2, 0.1, 0.01, w=0.05, streaming=True)
        else:
            col = Column.from_grid([0.0, 0.05, 0.15, 0.35, 0.65, 1.0], 0.1, 0.01, w=0.05, streaming=True)
        col.add_species(0.7, 'A', 0.02, np.linspace(1.0, 2.0, col.N),
                        2.5, top_kind, 0.3, bot_kind)
        if with_exchange:
            col.add_nonlocal_exchange('A', 0.5)
        col.step(0.01)
        return col

    col = make_col(with_exchange=False)
    oracle_col = make_col(with_exchange=False)
    profile = np.linspace(0.8, 1.9, col.N)
    old_top, old_bottom = 0.5, 1.1

    sp = col.species['A']
    oracle_sp = oracle_col.species['A']
    sp['_boundary_pending'] = np.array([1.2, 0.0, -0.7, 0.0], dtype=float)
    oracle_sp['_boundary_pending'] = sp['_boundary_pending'].copy()

    # Fast path must not call desolver._apply_boundary_values / _column_transport.apply_boundary_values.
    called = []
    orig_uniform = desolver._apply_boundary_values
    orig_grid = _column_transport.apply_boundary_values

    def spy_uniform(*args, **kwargs):
        called.append('uniform')
        return orig_uniform(*args, **kwargs)

    def spy_grid(*args, **kwargs):
        called.append('grid')
        return orig_grid(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(desolver, '_apply_boundary_values', spy_uniform)
        patch.setattr(_column_transport, 'apply_boundary_values', spy_grid)
        actual_prof, actual_rhs = col._apply_legacy_boundary_update(
            sp, profile.copy(), False, pin_step, old_top, old_bottom)
    assert called == []
    assert actual_rhs is None

    # Oracle: direct call to the underlying boundary function + Dirichlet re-pin booking.
    top, bottom = oracle_col._bc_kinds(oracle_sp)
    end = oracle_sp.get('_bc_end')
    lam, _ = oracle_sp.get('_scheme', (0.5, 0.5))
    if grid_kind == 'uniform':
        oracle_prof, oracle_rhs = orig_uniform(
            oracle_sp.get('AR'), profile.copy(), top, oracle_sp['bc_top_value'],
            bottom, oracle_sp['bc_bot_value'], oracle_col._capacity(oracle_sp),
            oracle_sp['D'], oracle_col.dt, oracle_col.dx, rhs=False, out=None,
            end=end, lam=lam, exchange=None, c0bar=0.0)
    else:
        oracle_prof, oracle_rhs = orig_grid(
            oracle_col._grid, oracle_sp.get('AR'), profile.copy(), (top, bottom),
            (oracle_sp['bc_top_value'], oracle_sp['bc_bot_value']),
            oracle_col._capacity(oracle_sp), oracle_col.dt, rhs=False, out=None,
            end=end, lam=lam, exchange=None, c0bar=0.0)
    if pin_step >= 1 and oracle_sp['int_transport']:
        oracle_col._book_dirichlet_repin(oracle_sp, oracle_prof, (top, bottom), old_top, old_bottom)

    assert oracle_rhs is None
    assert actual_prof.tobytes() == oracle_prof.tobytes()
    assert sp['_boundary_pending'].tobytes() == oracle_sp['_boundary_pending'].tobytes()

    # Exchange species must still take the old path even when rhs=False.
    if top_kind == 'dirichlet' and bot_kind == 'flux':
        ex_col = make_col(with_exchange=True)
        ex_sp = ex_col.species['A']
        ex_sp['_boundary_pending'] = np.zeros(4, dtype=float)
        ex_called = []

        def spy_ex_uniform(*args, **kwargs):
            ex_called.append('uniform')
            return orig_uniform(*args, **kwargs)

        def spy_ex_grid(*args, **kwargs):
            ex_called.append('grid')
            return orig_grid(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(desolver, '_apply_boundary_values', spy_ex_uniform)
            patch.setattr(_column_transport, 'apply_boundary_values', spy_ex_grid)
            ex_prof, ex_rhs = ex_col._apply_legacy_boundary_update(
                ex_sp, profile.copy(), False, pin_step, old_top, old_bottom)
        assert ex_called == ['uniform' if grid_kind == 'uniform' else 'grid']
        assert ex_rhs is None
        assert ex_prof[0] == ex_sp['bc_top_value']

