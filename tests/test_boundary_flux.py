"""Conservation and API contracts for realised column boundary exchange."""

from dataclasses import FrozenInstanceError, astuple

import numpy as np
import pytest
from scipy.integrate import trapezoid

from tests.physics_helpers import assert_balance_matches_column_history

from porousmedialab import Column
from porousmedialab.desolver import (
    BoundaryFlux,
    _assemble_AL_AR,
    _boundary_budget_coefficients,
    _transport_window_budget,
)


def _assert_closure(inventory, top, bottom, source=0, tolerance=1e-12):
    scale = np.max(np.abs(inventory)) + np.max(np.abs(top) + np.abs(bottom))
    residual = np.diff(inventory) + top[1:] + bottom[1:] - source
    assert np.max(np.abs(residual)) <= tolerance * scale


def _add_source(column, element, expression):
    column.rates['R'] = expression
    column.dcdt[element] = 'R'


KINDS = ('dirichlet', 'neumann', 'danckwerts')


@pytest.mark.parametrize('top', KINDS)
@pytest.mark.parametrize('bottom', KINDS)
@pytest.mark.parametrize('variable_theta', (False, True))
@pytest.mark.parametrize('velocity', ('zero', 'down', 'up', 'array'))
@pytest.mark.parametrize('nodes', (2, 3, 21))
@pytest.mark.parametrize('splitting', ('lie', 'strang'))
@pytest.mark.parametrize('source', (0.0, 0.7))
def test_stored_inventory_closes_each_transport_step(
        top, bottom, variable_theta, velocity, nodes, splitting, source):
    dt = 0.01
    column = Column(1, 1 / (nodes - 1), 40 * dt, dt, ode_method='rk4', splitting=splitting)
    theta = np.random.default_rng(1).uniform(0.4, 0.9, nodes) if variable_theta else 0.8
    w = {'zero': 0.0, 'down': 0.9, 'up': -0.6, 'array': 0.3 + 0.4 * column.x}[velocity]
    top_value = dict(dirichlet=1.3, neumann=0.4, danckwerts=0.25)[top]
    bottom_value = dict(dirichlet=0.2, neumann=-0.3, danckwerts=0.15)[bottom]
    initial = 1 + 0.5 * np.sin(3 * column.x)
    column.add_species(theta, 'A', 0.7, initial, top_value, top, bottom_value, bottom, w=w)
    if source:
        _add_source(column, 'A', str(source))
    for i in range(1, column.time.size):
        if i % 10 == 0:
            column.change_boundary_conditions(
                'A', i, top_value * (1 + 0.01 * i), top, bottom_value, bottom)
        column.integrate_one_timestep(i)

    flux = column.boundary_flux('A')
    source_amount = source * dt * trapezoid(np.broadcast_to(theta, column.x.shape), x=column.x)
    _assert_closure(column.inventory('A'), flux.top_flux, flux.bottom_flux, source_amount)


@pytest.mark.parametrize('kind', ('neumann', 'danckwerts'))
@pytest.mark.parametrize('nodes', (2, 21))
def test_prescribed_flux_is_recovered_at_both_ends(kind, nodes):
    dt = 0.01
    column = Column(1, 1 / (nodes - 1), 0.4, dt)
    theta = 0.5 + 0.3 * column.x
    top_in, bottom_in = 0.4, -0.3
    column.add_species(theta, 'A', 0.7, 1 + column.x, top_in, kind, bottom_in, kind,
                       w=-0.4 + column.x)
    column.solve(verbose=False)
    flux = column.boundary_flux('A', slice(1, None))
    top = flux.top_diffusive if kind == 'neumann' else flux.top_flux
    bottom = flux.bottom_diffusive if kind == 'neumann' else flux.bottom_flux
    scale = np.max(column.inventory('A')) + np.max(np.abs(flux.top_flux) + np.abs(flux.bottom_flux))
    np.testing.assert_allclose(-top, dt * top_in, rtol=0, atol=1e-12 * scale)
    np.testing.assert_allclose(-bottom, dt * bottom_in, rtol=0, atol=1e-12 * scale)


@pytest.mark.parametrize('splitting', ('lie', 'strang'))
def test_freeze_thaw_preserves_carbon_and_tracks_direct_dirichlet_changes(splitting):
    length, dt = 2.0, 0.002
    column = Column(length, 0.05, 0.6, dt, splitting=splitting, ode_method='rk4')
    column.add_species(0.8, 'TIC', 0.3, 1.0, 0, 'flux', 0, 'flux')
    column.add_species(0.2, 'CO2g', 0.3, 0.0, 0, 'flux', 0, 'flux')
    column.add_species(0.99, 'Temperature', 5.0, 5.0, 5.0, 'constant', 0, 'flux')
    column.add_partition_equilibrium('TIC', 'CO2g', 0.166)
    _add_source(column, 'TIC', '0.5')
    for i in range(1, column.time.size):
        column.Temperature.bc_top_value = 5 + 5 * np.sin(2 * np.pi * i / 37)
        kind = 'constant' if (i // 50) % 2 else 'flux'
        column.change_boundary_conditions('CO2g', i, 0, kind, 0, 'flux')
        column.integrate_one_timestep(i)

    dissolved, gas = (column.boundary_flux(name) for name in ('TIC', 'CO2g'))
    _assert_closure(
        column.inventory('TIC') + column.inventory('CO2g'),
        dissolved.top_flux + gas.top_flux,
        dissolved.bottom_flux + gas.bottom_flux,
        0.5 * dt * length * 0.8,
    )
    temperature = column.boundary_flux('Temperature')
    _assert_closure(column.inventory('Temperature'), temperature.top_flux, temperature.bottom_flux)
    balance = column.mass_balance()
    assert balance.closes()
    for name in balance.species:
        assert_balance_matches_column_history(column, name, balance)


def test_two_node_budget_uses_dirichlet_value_on_shared_inner_face():
    column = Column(1, 1, 0.02, 0.01)
    column.add_species([0.6, 0.8], 'A', 0.7, 1, 1, 'dirichlet', 0.2, 'neumann')
    for i, concentration in enumerate((2.0, 3.0), start=1):
        column.A.bc_top_value = concentration
        column.integrate_one_timestep(i)
    flux = column.boundary_flux('A')
    _assert_closure(column.inventory('A'), flux.top_flux, flux.bottom_flux)
    np.testing.assert_allclose(flux.bottom_diffusive[1:], -0.002, rtol=0, atol=1e-14)


def test_standalone_two_node_window_supports_nondefault_time_weight():
    coefs = _boundary_budget_coefficients([0.5, 0.5], 2.0, 2.0, 1.0)
    amounts = _transport_window_budget(
        coefs, (1.0, 3.0, 1.0, 3.0), (2.0, 4.0, 2.0, 4.0),
        True, False, 0.5, lam=0.25, two_nodes=True,
    )
    # Means are 2 and 3.25. The shared face contributes 0.6875 and each
    # half cell gains 0.25 in storage.
    assert amounts == (-0.9375, -1.0, 0.4375, 1.625)


@pytest.mark.parametrize('splitting', ('lie', 'strang'))
@pytest.mark.parametrize('dt', (0.02, 0.005, 0.00125))
def test_reacting_dirichlet_flux_matches_steady_state(splitting, dt):
    length, k, diffusion, theta = 5.0, 4.0, 1.0, 0.8
    column = Column(length, 0.05, 3, dt, ode_method='rk4', splitting=splitting)
    column.add_species(theta, 'A', diffusion, 0.0, 1.0, 'dirichlet', 0.0, 'flux')
    column.constants['k'] = k
    column.rates['decay'] = 'k*A'
    column.dcdt['A'] = '-decay'
    column.solve(verbose=False)
    exact = theta * np.sqrt(k * diffusion) * np.tanh(length * np.sqrt(k / diffusion))
    assert -column.boundary_flux('A', -1, rate=True).top_flux == pytest.approx(exact, rel=0.005)


@pytest.mark.parametrize('diffusion_number', (160, 1600))
def test_large_diffusion_number_closes_within_solve_residual(diffusion_number):
    dt, dx = 0.01, 0.05
    column = Column(1, dx, 0.4, dt)
    theta = np.random.default_rng(3).uniform(0.4, 0.9, column.N)
    column.add_species(theta, 'A', diffusion_number * dx**2 / dt, 1 + column.x,
                       1.3, 'dirichlet', 0.15, 'danckwerts', w=0.5)
    column.solve(verbose=False)
    flux = column.boundary_flux('A')
    _assert_closure(column.inventory('A'), flux.top_flux, flux.bottom_flux,
                    tolerance=16 * np.finfo(float).eps * (1 + diffusion_number))


def test_boundary_face_coefficients_match_interior_matrix_rows():
    rng = np.random.default_rng(3)
    dx = 0.1
    for _ in range(200):
        nodes = int(rng.integers(5, 30))
        dt, diffusion = rng.uniform(0.001, 1), rng.uniform(0.01, 5)
        theta, w = rng.uniform(0.2, 1, nodes), rng.uniform(-2, 2, nodes)
        AL, AR = _assemble_AL_AR(theta, diffusion, w, 'dirichlet', 'danckwerts', dt, dx, nodes)
        K = (AR - AL).toarray()
        expected = [K[1, 0], K[1, 1] + K[2, 1], -K[-3, -2] - K[-2, -2], -K[-2, -1]]
        actual = np.asarray(_boundary_budget_coefficients(theta, diffusion, w, dx)[:4]) * dt / dx
        scale = np.max(theta) * diffusion * dt / dx**2 + np.max(np.abs(theta * w)) * dt / dx
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13 * scale)


def test_inventory_indices_and_current_theta():
    column = Column(2, 1, 0.2, 0.1)
    column.add_species([0.5, 0.75, 0.25], 'A', 0, [2, 4, 8], None, None, None, None,
                       int_transport=False)
    column.solve(verbose=False)
    assert isinstance(column.inventory('A', np.int64(0)), np.floating)
    assert column.inventory('A', 0) == 4.5
    np.testing.assert_array_equal(column.inventory('A', slice(None, None, 2)), [4.5, 4.5])
    column.species['A'].theta *= 2
    assert column.inventory('A', 0) == 9.0
    np.testing.assert_array_equal(astuple(column.boundary_flux('A')), np.zeros((4, 3)))


def test_boundary_flux_scalars_slices_and_rates():
    column = Column(1, 0.5, 0.2, 0.1, w=0.5)
    column.add_species(0.8, 'A', 0.7, 1, 0.2, 'neumann', 0.3, 'neumann')
    column.solve(verbose=False)
    flux = column.boundary_flux('A')
    scalar = column.boundary_flux('A', np.int64(-1))
    assert isinstance(scalar, BoundaryFlux)
    assert all(type(value) is float for value in astuple(scalar))
    assert astuple(scalar) == tuple(value[-1] for value in astuple(flux))
    with pytest.raises(FrozenInstanceError):
        scalar.top_flux = 42
    rate = column.boundary_flux('A', slice(1, None), rate=True)
    np.testing.assert_array_equal(astuple(rate), np.asarray(astuple(flux))[:, 1:] / column.dt)
    assert scalar.top_diffusive == pytest.approx(-0.02)
    assert scalar.bottom_diffusive == pytest.approx(-0.03)
    flux.top_flux[1] = 42
    assert column.boundary_flux('A', 1).top_flux != 42


def test_flux_history_reset_repeat_solve_and_setup_pin():
    column = Column(1, 0.5, 0.2, 0.1)
    column.add_species(0.8, 'A', 0.7, 1, 2, 'dirichlet', 0, 'flux')
    column.change_boundary_conditions('A', 0, 3, 'dirichlet', 0, 'flux')
    column.solve(verbose=False)
    expected = astuple(column.boundary_flux('A'))
    assert astuple(column.boundary_flux('A', 0)) == (0.0, 0.0, 0.0, 0.0)
    _assert_closure(column.inventory('A'), expected[0], expected[2])
    column.change_boundary_conditions('A', 2, 4, 'dirichlet', 0, 'flux')
    column.change_boundary_conditions('A', 2, 3, 'dirichlet', 0, 'flux')
    column.reset()
    np.testing.assert_array_equal(astuple(column.boundary_flux('A')), np.zeros((4, 3)))
    column.solve(verbose=False)
    np.testing.assert_array_equal(astuple(column.boundary_flux('A')), expected)
    column.solve(verbose=False)
    np.testing.assert_array_equal(astuple(column.boundary_flux('A')), expected)


def test_step_failure_preserves_pending_pin_for_retry(monkeypatch):
    column = Column(1, 0.5, 0.2, 0.1)
    column.add_species(0.8, 'A', 0.7, 1, 1, 'dirichlet', 0, 'flux')
    column.change_boundary_conditions('A', 1, 2, 'dirichlet', 0, 'flux')

    def interrupt_initialization():
        raise RuntimeError('interrupted before transport')

    with monkeypatch.context() as patch:
        patch.setattr(column, 'pre_run_methods', interrupt_initialization)
        with pytest.raises(RuntimeError, match='interrupted before transport'):
            column.integrate_one_timestep(1)
    assert astuple(column.boundary_flux('A', 1)) == (0.0, 0.0, 0.0, 0.0)
    column.integrate_one_timestep(1)
    flux = column.boundary_flux('A', slice(0, 2))
    _assert_closure(column.inventory('A', slice(0, 2)), flux.top_flux, flux.bottom_flux)


def test_rhs_failure_keeps_the_unpinned_transport_result():
    column = Column(2, 1, 0.25, 0.125)
    column.add_species(1, 'A', 0.5, 1.0, 1.0, 'dirichlet', 0.0, 'flux')
    column.A.bc_top_value = 2.0
    column.A.bc_bot_value = 'invalid'

    with pytest.raises(TypeError):
        column.transport_integrate_one_element('A', 1)

    np.testing.assert_allclose(column.profiles['A'], [1.0, 1.0, 1.0])
    np.testing.assert_array_equal(column.A.concentration[:, 1], column.profiles['A'])


@pytest.mark.parametrize('method', ('inventory', 'boundary_flux'))
def test_unknown_species_raises_key_error(method):
    column = Column(1, 0.5, 0.2, 0.1)
    with pytest.raises(KeyError, match='missing'):
        getattr(column, method)('missing')
