"""Conservation and API contracts for column transport driven by water flow."""

from dataclasses import astuple, fields, replace
import inspect
from itertools import product
import pickle
from types import SimpleNamespace
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from porousmedialab import Column, desolver, vg
from porousmedialab.desolver import InvalidBoundaryConditionError, TransportStabilityWarning
from porousmedialab.lab import NumericalInstabilityError
from porousmedialab.richardsmodel import ColumnWaterFlow, RichardsModel


LEGACY_KINDS = ('dirichlet', 'neumann', 'danckwerts')
INFLOW = 'inflow_concentration'
KINDS = (*LEGACY_KINDS, INFLOW)
SPLITTINGS = ('lie', 'strang')


def _column(nodes=5, steps=8, splitting='lie'):
    return Column(1, 1 / (nodes - 1), steps / 16, 1 / 16, splitting=splitting, ode_method='rk4')


def _add(col, name='A', initial=1.0, kinds=('neumann', 'neumann'), values=(0.0, 0.0),
         D=0.375, theta=0.6, w=0.0, mobile=True):
    top, bottom = ('neumann' if kind == INFLOW else kind for kind in kinds)
    col.add_species(theta, name, D, initial, values[0], top, values[1], bottom,
                    w=w, int_transport=mobile)


def _flow(col, q, initial_storage=0.4, theta_ratio=0.9):
    faces = np.r_[col.x[0], (col.x[:-1] + col.x[1:]) / 2, col.x[-1]]
    volume = np.diff(faces)
    q = np.broadcast_to(q, (col.N + 1, col.time.size - 1)).copy()
    changes = np.diff(col.time) * (q[:-1] - q[1:]) / volume[:, None]
    storage = np.c_[np.broadcast_to(initial_storage, volume.shape),
                    np.asarray(initial_storage)[..., None] + np.cumsum(changes, axis=1)]
    return ColumnWaterFlow(col.x.copy(), faces, volume, col.time.copy(),
                           theta_ratio * storage, storage, q)


def _synthetic(col, *, rain_top=False):
    rng = np.random.default_rng(82)
    windows = np.arange(col.time.size - 1)
    q = rng.uniform(-0.02, 0.02, (col.N + 1, windows.size))
    q[0] = 0.033 * np.cos(windows * np.pi / 4)
    q[-1] = 0.025 * np.cos((windows + 1) * np.pi / 4)
    if rain_top:
        q[0] = 0.002 + np.abs(q[0])
    return _flow(col, q, 0.35 + 0.05 * np.sin(3 * col.x))


def _change(col, name, i, kinds, values):
    col.change_boundary_conditions(name, i, values[0], kinds[0], values[1], kinds[1])


def _trace(col, name='A'):
    return col.species[name]['concentration']


def _assert_closure(col, names=('A',), source=0, tol=1e-13):
    inventory = sum(col.inventory(name) for name in names)
    top = sum(col.boundary_flux(name).top_flux for name in names)
    bottom = sum(col.boundary_flux(name).bottom_flux for name in names)
    scale = np.max(np.abs(inventory)) + np.max(np.abs(top) + np.abs(bottom))
    residual = np.diff(inventory) + top[1:] + bottom[1:] - source
    assert np.max(np.abs(residual)) <= tol * scale
    assert np.max(np.abs(np.cumsum(residual))) <= tol * scale
    return scale


def _source_amount(col, flow, source):
    water = flow.volume @ flow.storage
    if col.splitting == 'strang':
        return source * col.dt * (water[:-1] + water[1:]) / 2
    return source * col.dt * water[1:]


@pytest.mark.parametrize('kinds', tuple(product(KINDS, repeat=2)))
@pytest.mark.parametrize('nodes', (2, 3, 5, 21))
@pytest.mark.parametrize('advection', ('central', 'upwind'))
@pytest.mark.parametrize('splitting', SPLITTINGS)
def test_t1_uniform_tracer_follows_balanced_storage(kinds, nodes, advection, splitting):
    col = _column(nodes, splitting=splitting)
    c = 1.75
    initial_values = tuple(c if kind == 'dirichlet' else 0 for kind in kinds)
    _add(col, initial=c, kinds=kinds, values=initial_values)
    col.rates['inert'] = '0.0'
    col.dcdt['A'] = 'inert'
    flow = _synthetic(col, rain_top=kinds[0] == INFLOW)
    col.set_water_flow(flow, species='A', advection=advection)
    for i, (q_top, q_bottom) in enumerate(zip(flow.q[0], -flow.q[-1]), start=1):
        values = tuple({'dirichlet': c, 'neumann': 0, 'danckwerts': q * c, INFLOW: c}[kind]
                       for kind, q in zip(kinds, (q_top, q_bottom)))
        _change(col, 'A', i, kinds, values)
        col.integrate_one_timestep(i)
    assert_allclose(_trace(col), c, rtol=0, atol=3e-14)


def _scalar_face_flux(col, flow, profile, face, level, window, D):
    left, right = face - 1, face
    pore_fraction = 2 / (1 / flow.theta[left, level] + 1 / flow.theta[right, level])
    gradient = (profile[right] - profile[left]) / (col.x[right] - col.x[left])
    velocity = flow.q[face, window]
    return velocity * (profile[left] + profile[right]) / 2 - D * pore_fraction * gradient


def test_t2_first_window_matches_independent_scalar_oracle():
    col = _column(steps=1)
    D = 0.25
    _add(col, initial=np.array([0.6, 0.8, 1.4, 0.9, 0.3]),
         kinds=('dirichlet', 'neumann'), values=(1.1, 0.04), D=D)
    flow = _flow(col, np.array([0.12, -0.05, 0.075, -0.09, 0.03, -0.035])[:, None],
                 np.array([0.38, 0.5, 0.34, 0.41, 0.46]))
    col.set_water_flow(flow, species='A')
    col.integrate_one_timestep(1)
    before, after = _trace(col).T
    # Scalar face fluxes and cell residuals with both concentration levels.
    inner = np.array([sum(_scalar_face_flux(col, flow, profile, face, level, 0, D)
                          for level, profile in enumerate((before, after))) / 2
                      for face in range(1, col.N)])
    bottom_in = 0.04 - flow.q[-1, 0] * (before[-1] + after[-1]) / 2
    change = flow.volume * (flow.storage[:, 1] * after - flow.storage[:, 0] * before)
    residual = change[1:] - col.dt * (inner - np.r_[inner[1:], -bottom_in])
    assert_allclose(residual, 0, rtol=0, atol=2e-14)
    assert after[0] == 1.1
    assert_allclose(after, [1.1, 0.9194551841054932, 1.1728046728155146, 0.8651704384389985, 0.5384168761796774], rtol=0, atol=2e-14)
    actual = col.boundary_flux('A', 1)
    assert_allclose(actual.top_flux, -change[0] - col.dt * inner[0], rtol=0, atol=2e-14)
    assert_allclose(actual.top_advective, -col.dt * flow.q[0, 0] * 1.1, rtol=0, atol=2e-14)


@pytest.mark.parametrize('kind', ('neumann', 'danckwerts', INFLOW))
def test_t2_boundary_ledger_recovers_prescribed_exchange(kind):
    col = _column()
    values = (0.32, 0.22)
    _add(col, initial=1 + col.x, kinds=(kind, kind), values=values)
    flow = _synthetic(col)
    col.set_water_flow(flow, species='A')
    _change(col, 'A', 0, (kind, kind), values)
    col.solve(verbose=False)
    scale = _assert_closure(col)
    boundary = col.boundary_flux('A', slice(1, None))
    mean = (_trace(col)[:, 1:] + _trace(col)[:, :-1]) / 2
    for side, inward, c_mean, value in zip(
            ('top', 'bottom'), (flow.q[0], -flow.q[-1]), mean[[0, -1]], values):
        total = getattr(boundary, f'{side}_flux')
        advective = getattr(boundary, f'{side}_advective')
        diffusive = getattr(boundary, f'{side}_diffusive')
        if kind == INFLOW:
            outgoing = 0.0 if side == 'top' else inward * c_mean
            expected_adv = -np.diff(flow.time) * np.where(inward > 0, inward * value, outgoing)
            assert_allclose(total, expected_adv, rtol=0, atol=5e-14 * scale)
        else:
            expected_adv = -np.diff(flow.time) * inward * c_mean
            measured = diffusive if kind == 'neumann' else total
            assert_allclose(measured, -np.diff(flow.time) * value, rtol=0, atol=5e-14 * scale)
        assert_allclose(advective, expected_adv, rtol=0, atol=5e-14 * scale)


@pytest.mark.parametrize('idx', (0, -1, np.int64(2), slice(1, None, 2),
                                 [3, 0, -1], [True, False, True, False, True], (1, 2), ()))
def test_t2_inventory_and_mean_rate_follow_time_index(idx):
    col = Column(1, 0.25, 100000.4, 0.1, tstart=1e5)
    _add(col, initial=1.2, kinds=('danckwerts', 'danckwerts'), values=(0.2, -0.1))
    flow = _flow(col, 0.0)
    col.set_water_flow(flow, species='A')
    col.solve(verbose=False)
    inventory = np.sum(flow.volume[:, None] * flow.storage * _trace(col), axis=0)
    index = list(idx) if isinstance(idx, tuple) else idx
    assert_allclose(col.inventory('A', idx), inventory[index], rtol=0, atol=1e-15)
    widths = np.r_[1.0, np.diff(flow.time)]
    assert np.any(widths[1:] != col.dt)
    amounts = col.boundary_flux('A', idx)
    rates = col.boundary_flux('A', idx, rate=True)
    for amount, rate in zip(astuple(amounts), astuple(rates)):
        assert_allclose(rate, amount / widths[index], rtol=0, atol=1e-15)


@pytest.mark.parametrize('kinds', tuple(product(KINDS, repeat=2)))
@pytest.mark.parametrize('nodes', (2, 5, 21))
@pytest.mark.parametrize('splitting', SPLITTINGS)
def test_t3_budget_closes_with_reactions_and_boundary_repins(kinds, nodes, splitting):
    col = _column(nodes, splitting=splitting)
    _add(col, initial=1.2 + 0.5 * col.x, kinds=kinds, values=(1.3, 0.9))
    col.dcdt['A'] = '0.5'
    flow = _synthetic(col)
    col.set_water_flow(flow, species='A')
    for i in range(1, col.time.size):
        values = tuple({'dirichlet': base + i / 32, 'neumann': 0.03 * i,
                        'danckwerts': 0.02 * i, INFLOW: 1.1 + i / 16}[kind]
                       for kind, base in zip(kinds, (1.3, 0.9)))
        _change(col, 'A', i, kinds, values)
        col.integrate_one_timestep(i)
    _assert_closure(col, source=_source_amount(col, flow, 0.5))


def test_t3_budget_closure_at_large_diffusion_number():
    col = _column(nodes=21)
    _add(col, initial=1 + col.x, D=1600 * col.dx**2 / col.dt,
         kinds=('dirichlet', 'danckwerts'), values=(1.2, 0.01))
    flow = _synthetic(col)
    col.set_water_flow(flow, species='A')
    col.solve(verbose=False)
    _assert_closure(col, tol=4e-12)


def _richards(col, times, head, top, bottom, Ss):
    z = (np.arange(40) + 0.5) * 1.2 * col.length / 40
    model = RichardsModel(z, times, np.broadcast_to(head, z.shape).copy(),
                          qTop=top, qBot=bottom, soil_params=dict(vg.HygieneSandstone(), Ss=Ss))
    model.solve()
    grid = SimpleNamespace(x=col.x, time=times)
    return model.to_column(grid), model.psi[-1]


@pytest.mark.parametrize('Ss', (0.0, 1e-3))
def test_t4_richards_infiltration_followed_by_drainage(Ss):
    col = Column(1, 0.05, 0.2, 0.01)
    first, head = _richards(col, col.time[:11], -3.0, -0.5, 0.0, Ss)
    second, _ = _richards(col, col.time[10:], head, 0.0, None, Ss)
    flow = replace(first, time=col.time,
                   theta=np.c_[first.theta, second.theta[:, 1:]],
                   storage=np.c_[first.storage, second.storage[:, 1:]],
                   q=np.c_[first.q, second.q])
    _add(col, 'Uniform', 2.0, kinds=('danckwerts', 'neumann'), D=0.1)
    _add(col, 'Tracer', 1 + col.x, kinds=('danckwerts', 'neumann'), D=0.1)
    col.set_water_flow(flow, species=('Uniform', 'Tracer'), advection='upwind')
    _change(col, 'Uniform', 0, (INFLOW, INFLOW), (2.0, 0.0))
    _change(col, 'Tracer', 0, (INFLOW, INFLOW), (1.2, 0.0))
    col.solve(verbose=False)
    assert_allclose(_trace(col, 'Uniform'), 2.0, atol=5e-13, rtol=0)
    _assert_closure(col, ('Tracer',))
    drained = col.boundary_flux('Tracer', slice(11, None)).bottom_flux
    assert np.all(drained > 0)


@pytest.mark.parametrize('Ss', (0.0, 1e-3))
def test_t4_richards_evaporation_retains_solute(Ss):
    col = Column(1, 0.05, 0.2, 0.01)
    flow, _ = _richards(col, col.time, -1.0, 0.025, 0.0, Ss)
    assert np.all(flow.q[0] < 0)
    _add(col, kinds=('danckwerts', 'danckwerts'), D=1e-3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', TransportStabilityWarning)
        col.set_water_flow(flow, species='A', advection='upwind')
        _change(col, 'A', 0, (INFLOW, 'danckwerts'), (0.5, 0.0))
        col.solve(verbose=False)
    assert not [w for w in caught if w.category is TransportStabilityWarning]
    exchange = col.boundary_flux('A')
    assert_array_equal(exchange.top_advective, 0)
    assert_allclose(exchange.top_flux, 0, atol=1e-14, rtol=0)
    assert_allclose(col.inventory('A'), col.inventory('A', 0), atol=1e-14, rtol=0)
    assert _trace(col)[0, -1] > 1


def _assert_transport_equivalent(reference, bound, names):
    for name in names:
        expected = _trace(reference, name)
        assert_allclose(_trace(bound, name), expected, atol=1e-12 * np.max(abs(expected)), rtol=0)
        expected = np.asarray(astuple(reference.boundary_flux(name)))
        actual = np.asarray(astuple(bound.boundary_flux(name)))
        assert_allclose(actual, expected, atol=1e-12 * np.max(abs(expected)), rtol=0)


@pytest.mark.parametrize('kinds', tuple(product(LEGACY_KINDS, repeat=2)))
@pytest.mark.parametrize('nodes', (2, 3, 21))
@pytest.mark.parametrize('w', (0.3, -0.2, 0.9, -0.6))
@pytest.mark.parametrize('splitting', SPLITTINGS)
def test_t5_constant_hydraulics_match_legacy_transport(kinds, nodes, w, splitting):
    legacy, bound = (_column(nodes, splitting=splitting) for _ in range(2))
    theta = 0.6
    for col in (legacy, bound):
        _add(col, initial=1 + 0.5 * np.sin(3 * col.x), kinds=kinds,
             values=(1.2, 0.05), theta=theta, w=w, D=0.7)
        col.dcdt['A'] = '0.2'
    flow = _flow(bound, theta * w, initial_storage=theta, theta_ratio=1.0)
    bound.set_water_flow(flow, species='A')
    for col in (legacy, bound):
        col.solve(verbose=False)
    _assert_transport_equivalent(legacy, bound, ('A',))


def _add_equilibrium(col, equilibrium, *, mobile_gas=True, w=0.0):
    _add(col, 'A', initial=1 + 0.5 * col.x, kinds=('dirichlet', 'neumann'), values=(1.3, 0.0), w=w)
    _add(col, 'B', initial=0.4, theta=0.18 if equilibrium == 'henry' else 0.6,
         values=(0.015, 0), mobile=mobile_gas, w=w)
    if equilibrium == 'henry':
        col.henry_equilibrium('A', 'B', 0.8)
        return ('A',)
    col.add_acid(('A', 'B'), 4.7)
    return ('A', 'B')


@pytest.mark.parametrize('splitting', SPLITTINGS)
@pytest.mark.parametrize('equilibrium', ('henry', 'acid'))
def test_t5_constant_storage_matches_legacy_with_reacting_equilibria(splitting, equilibrium):
    legacy, bound = (_column(splitting=splitting) for _ in range(2))
    w, theta = 0.3, 0.6
    for col in (legacy, bound):
        names = _add_equilibrium(col, equilibrium, w=w)
        col.dcdt['B'] = '0.3'
    flow = _flow(bound, theta * w, initial_storage=theta, theta_ratio=1.0)
    bound.set_water_flow(flow, species=names)
    for col in (legacy, bound):
        col.solve(verbose=False)
    _assert_transport_equivalent(legacy, bound, ('A', 'B'))


@pytest.mark.parametrize('splitting', SPLITTINGS)
@pytest.mark.parametrize('mobile_gas', (True, False))
def test_t6_henry_conserves_combined_inventory_at_both_stage_levels(splitting, mobile_gas):
    col = _column(splitting=splitting)
    _add_equilibrium(col, 'henry', mobile_gas=mobile_gas)
    col.dcdt['A'] = '0.5'
    flow = _synthetic(col)
    col.set_water_flow(flow, species='A')
    col.solve(verbose=False)
    _assert_closure(col, ('A', 'B'), _source_amount(col, flow, 0.5))
    assert_allclose(_trace(col)[:, 1:], 0.8 * _trace(col, 'B')[:, 1:], atol=2e-15, rtol=0)


@pytest.mark.parametrize('splitting', SPLITTINGS)
@pytest.mark.parametrize('henry', (False, True))
def test_t6_budget_closes_when_boundary_kinds_change_mid_run(splitting, henry):
    col = _column(splitting=splitting)
    _add(col, initial=1 + col.x)
    if henry:
        _add(col, 'B', initial=0.4, theta=0.18)
        col.henry_equilibrium('A', 'B', 0.8)
    col.dcdt['A'] = '0.5'
    flow = _synthetic(col)
    col.set_water_flow(flow, species='A', advection='upwind')
    boundaries = {
        2: (('dirichlet', INFLOW), (0.8, 0.5)),
        4: (('danckwerts', 'dirichlet'), (0.01, 1.15)),
        6: (('flux', 'neumann'), (0.03, -0.02)),
    }
    for i in range(1, col.time.size):
        if i in boundaries:
            _change(col, 'A', i, *boundaries[i])
        col.integrate_one_timestep(i)
    _assert_closure(col, ('A', 'B') if henry else ('A',), _source_amount(col, flow, 0.5))


@pytest.mark.parametrize('splitting', SPLITTINGS)
def test_t6_acid_base_dirichlet_change_before_first_step_is_booked_once(splitting):
    col = _column(splitting=splitting)
    names = _add_equilibrium(col, 'acid')
    col.dcdt['B'] = '0.15'
    flow = _synthetic(col)
    col.set_water_flow(flow, species=names)
    _change(col, 'A', 1, ('dirichlet', 'neumann'), (0.85, 0.0))
    for i in range(1, col.time.size):
        col.integrate_one_timestep(i)
    _assert_closure(col, names, _source_amount(col, flow, 0.15), tol=1e-12)


@pytest.mark.parametrize('splitting', SPLITTINGS)
@pytest.mark.parametrize('bound', (False, True), ids=('legacy', 'water-flow'))
@pytest.mark.parametrize('start', ('manual', 'reset', 'solve'))
@pytest.mark.parametrize('kinds', (('dirichlet', 'flux'), ('flux', 'dirichlet'),
                                  ('dirichlet', 'dirichlet')))
def test_step_one_dirichlet_change_conserves_acetate(splitting, bound, start, kinds):
    def acetate_column():
        col = Column(1, 0.25, 0.05, 0.01, splitting=splitting, ode_method='rk4')
        for name in ('HAc', 'Ac', 'Na'):
            _add(col, name, 1e-3, D=0.1, theta=0.5)
        col.add_acid(('HAc', 'Ac'), 4.76)
        col.add_ion('Na', 1)
        # Exercise the Strang half-reaction steps without changing the inventory.
        col.rates['inert'] = '0.0'
        col.dcdt['Na'] = 'inert'
        if bound:
            q = np.r_[0, np.full(col.N - 1, 0.012), 0][:, None]
            col.set_water_flow(_flow(col, q), species=('HAc', 'Ac', 'Na'))
        return col

    col, reference = acetate_column(), acetate_column()
    reference.solve(verbose=False)
    if start == 'reset':
        col.reset()
    values = tuple(value if kind == 'dirichlet' else 0
                   for kind, value in zip(kinds, (3e-3, 4e-3)))
    _change(col, 'HAc', 1, kinds, values)
    if start == 'solve':
        col.solve(verbose=False)
    else:
        for i in range(1, col.time.size):
            col.integrate_one_timestep(i)

    _assert_closure(col, ('HAc', 'Ac'))
    for name in ('HAc', 'Ac', 'pH'):
        assert_array_equal(_trace(col, name)[:, 0], _trace(reference, name)[:, 0])
    flux = col.boundary_flux('HAc', 1)
    for kind, amount in zip(kinds, (flux.top_flux, flux.bottom_flux)):
        if kind == 'dirichlet':
            assert amount < 0
        else:
            assert amount == pytest.approx(0, abs=1e-17)


@pytest.mark.parametrize('splitting', SPLITTINGS)
@pytest.mark.parametrize('edit', ('profile', 'history'))
def test_step_one_pins_preserve_edited_initial_totals_in_mixed_column(splitting, edit):
    col = _column(splitting=splitting)
    acetate = ('HAc', 'Ac')
    carbonate = ('H2CO3', 'HCO3', 'CO3')
    for name in (*acetate, *carbonate, 'Tracer'):
        _add(col, name, 0.4 + 0.1 * col.x)
    col.add_acid(acetate, 4.76)
    col.add_acid(carbonate, (6.35, 10.33))
    col.set_water_flow(_synthetic(col), species=carbonate)
    col.solve(verbose=False)

    changed = 0.7 + 0.2 * col.x
    expected = [changed + sum(_trace(col, name)[:, 0] for name in forms[1:])
                for forms in (acetate, carbonate)]
    for name in ('HAc', 'H2CO3'):
        if edit == 'profile':
            col.change_concentration_profile(name, 0, changed.copy())
        else:
            _trace(col, name)[:, 0] = changed
    col.reset()
    _change(col, 'HAc', 1, ('dirichlet', 'flux'), (0.9, 0))
    _change(col, 'H2CO3', 1, ('flux', 'dirichlet'), (0, 0.8))
    _change(col, 'Tracer', 1, ('dirichlet', 'dirichlet'), (0.5, 0.6))
    for i in range(1, col.time.size):
        if i == 3:
            _change(col, 'HAc', i, ('dirichlet', 'dirichlet'), (0.8, 0.9))
        col.integrate_one_timestep(i)

    for forms, total in zip((acetate, carbonate), expected):
        assert_allclose(sum(_trace(col, name)[:, 0] for name in forms), total,
                        rtol=3e-15, atol=0)
        _assert_closure(col, forms)
    _assert_closure(col, ('Tracer',))
    assert_array_equal(_trace(col, 'Tracer')[[0, -1], 1], (0.5, 0.6))


@pytest.mark.parametrize('splitting', SPLITTINGS)
def test_t8_mixed_column_preserves_unbound_species_bytes(splitting):
    legacy, bound = (_column(splitting=splitting) for _ in range(2))
    for col in (legacy, bound):
        for name in ('A', 'B'):
            _add(col, name, 1.1 + col.x, w=0.2)
        _add(col, 'Solid', 0.4 + col.x, theta=0.25, w=0.06)
        _add(col, 'Gas', 0.2 + col.x, theta=0.15, w=-0.1)
        _add(col, 'Immobile', 0.5 + col.x, mobile=False)
        col.dcdt['Solid'] = '0.1'
        col.dcdt['Gas'] = '0.2'
    bound.set_water_flow(_synthetic(bound), species=('A', 'B'))
    for col in (legacy, bound):
        col.solve(verbose=False)
    assert np.max(abs(_trace(legacy) - _trace(bound))) > 1e-4
    for name in ('Solid', 'Gas', 'Immobile'):
        for field in ('concentration', 'rates'):
            assert legacy.species[name][field].tobytes() == bound.species[name][field].tobytes()
        assert legacy.inventory(name).tobytes() == bound.inventory(name).tobytes()
        for rate in (False, True):
            assert all(a.tobytes() == b.tobytes() for a, b in zip(
                astuple(legacy.boundary_flux(name, rate=rate)),
                astuple(bound.boundary_flux(name, rate=rate))))


@pytest.mark.parametrize('selection, error, message', [
    (None, TypeError, 'name or an iterable'),
    (42, TypeError, 'name or an iterable'),
    (['A', 42], TypeError, 'name or an iterable'),
    ([], ValueError, 'at least one'),
    (['A', 'A'], ValueError, 'only once'),
    ('Missing', KeyError, 'Missing'),
    ('Immobile', ValueError, 'int_transport=False'),
    ('Gas', ValueError, 'gas or sorbed partition partner'),
    ('Acid', ValueError, 'all transported forms'),
])
def test_t7_rejects_invalid_species_selection(selection, error, message):
    col = _column()
    for name in ('A', 'Gas', 'Acid', 'Base'):
        _add(col, name)
    _add(col, 'Immobile', mobile=False)
    col.henry_equilibrium('A', 'Gas', 0.8)
    col.add_acid(('Acid', 'Base'), 4.7)
    with pytest.raises(error, match=message):
        col.set_water_flow(_synthetic(col), species=selection)
    assert col.water_flow is None


@pytest.mark.parametrize('equilibrium', ('henry', 'acid', 'acid with immobile sibling'))
@pytest.mark.parametrize('step', ('integrate_one_timestep', 'transport_integrate'))
def test_t7_revalidates_equilibria_registered_after_binding(equilibrium, step):
    col = _column()
    _add(col)
    _add(col, 'B')
    _add(col, 'Immobile', mobile=False)
    flow = _synthetic(col)
    col.set_water_flow(flow, species='B')
    if equilibrium == 'henry':
        col.henry_equilibrium('A', 'B', 0.8)
    else:
        col.add_acid(('B', 'Immobile') if equilibrium.endswith('sibling') else ('A', 'B'), 4.7)
    with pytest.raises(ValueError, match='partition partner|all transported forms'):
        getattr(col, step)(1)
    for name in ('A', 'B'):
        assert_array_equal(_trace(col, name)[:, 1], 0)
    col.set_water_flow(None, species='B')


def test_t7_rejects_bound_acid_with_immobile_sibling_on_bind():
    col = _column()
    _add(col)
    _add(col, 'Immobile', mobile=False)
    col.add_acid(('A', 'Immobile'), 4.7)
    with pytest.raises(ValueError, match='all transported forms'):
        col.set_water_flow(_synthetic(col), species='A')
    assert col.water_flow is None


@pytest.mark.parametrize('field, transform, message', [
    ('time', lambda a: a[1:], r'flow.time must be .* shape'),
    ('x', lambda a: a[1:], r'flow.x must be .* shape'),
    ('faces', lambda a: a[1:], r'flow.faces must be .* shape'),
    ('volume', lambda a: a[1:], r'flow.volume must be .* shape'),
    ('theta', lambda a: a.T, r'flow.theta must be .* shape'),
    ('storage', lambda a: a[:, 1:], r'flow.storage must be .* shape'),
    ('q', lambda a: a[:, 1:], r'flow.q must be .* shape'),
    ('theta', lambda a: a.astype(str), r'flow.theta must be a finite real array'),
    ('q', lambda a: a.astype(complex), r'flow.q must be a finite real array'),
    ('storage', lambda a: a * np.nan, r'flow.storage must be a finite real array'),
    ('theta', lambda a: a * np.inf, r'flow.theta must be a finite real array'),
    ('x', lambda a: a + 0.01, 'must equal column.x'),
    ('time', lambda a: a + 0.01, 'must equal column.time'),
    ('faces', lambda a: a + 0.01, 'half-cell grid'),
    ('volume', lambda a: a + 0.01, 'half-cell grid'),
    ('theta', lambda a: a * 0, 'must be positive'),
    ('storage', lambda a: -a, 'must be positive'),
])
def test_t7_bad_flow_replacement_leaves_binding_unchanged(field, transform, message):
    col = _column()
    _add(col)
    flow = _synthetic(col)
    col.set_water_flow(flow, species='A')
    current = col.water_flow
    bad = replace(flow, **{field: transform(getattr(flow, field))})
    with pytest.raises(ValueError, match=message):
        col.set_water_flow(bad, species='A')
    assert col.water_flow is current


def test_t7_binding_requires_flow_type_species_and_supported_advection():
    col = _column()
    _add(col)
    flow = _synthetic(col)
    with pytest.raises(TypeError, match='ColumnWaterFlow or None'):
        col.set_water_flow(object(), species='A')
    with pytest.raises(TypeError, match='species'):
        col.set_water_flow(flow)
    with pytest.raises(ValueError, match='central.*upwind'):
        col.set_water_flow(flow, species='A', advection='automatic')
    assert col.water_flow is None


def test_t7_balance_warning_as_error_is_atomic_and_unbalanced_budget_still_closes():
    col = _column()
    _add(col)
    flow = _synthetic(col)
    unbalanced = replace(flow, storage=flow.storage * 1.5)
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        with pytest.raises(UserWarning, match='does not balance'):
            col.set_water_flow(unbalanced, species='A')
    assert col.water_flow is None
    with pytest.warns(UserWarning, match='does not balance'):
        col.set_water_flow(unbalanced, species='A')
    col.solve(verbose=False)
    _assert_closure(col)
    assert np.max(abs(_trace(col) - 1.0)) > 1e-4


def test_t7_snapshot_reset_and_detach_preserve_legacy_path():
    col = _column()
    _add(col)
    _add(col, 'B', 1.2 + col.x)
    flow = _synthetic(col)
    legacy = _column()
    _add(legacy)
    _add(legacy, 'B', 1.2 + legacy.x)
    legacy.solve(verbose=False)
    col.set_water_flow(flow, species=(n for n in ('A', 'B')))
    for field in fields(flow):
        original = getattr(flow, field.name)
        snapshot = getattr(col.water_flow, field.name)
        assert snapshot.dtype == np.float64 and not snapshot.flags.writeable
        assert_array_equal(snapshot, original)
        original.fill(99.0)
        assert np.all(snapshot != 99.0)
    snapshot = col.water_flow
    for name in ('A', 'B'):
        for estimate in (col.estimate_flux_at_top, col.estimate_flux_at_bottom):
            with pytest.raises(ValueError, match='use boundary_flux'):
                estimate(name)
    col.solve(verbose=False)
    before = _trace(col).tobytes()
    for replacement in (None, snapshot):
        with pytest.raises(RuntimeError, match='Reset the column'):
            col.set_water_flow(replacement, species='A')
    col.solve(verbose=False)
    assert _trace(col).tobytes() == before
    col.reset()
    assert col.water_flow is snapshot
    assert_array_equal(col.boundary_flux('A').top_flux, 0)
    col.set_water_flow(None, species='A')
    col.solve(verbose=False)
    for name in ('A', 'B'):
        assert _trace(col, name).tobytes() == _trace(legacy, name).tobytes()


def test_t7_boundary_validation_and_release_are_atomic():
    col = _column()
    _add(col)
    _add(col, 'B')
    flow = _synthetic(col)
    with pytest.raises(InvalidBoundaryConditionError, match='Invalid top boundary'):
        _change(col, 'B', 0, (INFLOW, 'flux'), (0.3, 0.0))
    col.set_water_flow(flow, species=('A', 'B'))
    _change(col, 'B', 0, (INFLOW.upper(), 'flux'), (1.1, 0.0))
    snapshot = col.water_flow
    with pytest.raises(InvalidBoundaryConditionError, match='Invalid bottom boundary'):
        _change(col, 'B', 0, ('dirichlet', 'garbage'), (0.3, 0.0))
    assert col.species['B'].bc_top_type == INFLOW
    assert col.species['B'].bc_top_value == 1.1
    for replacement in (None, flow):
        with pytest.raises(InvalidBoundaryConditionError, match=INFLOW):
            col.set_water_flow(replacement, species='A')
        assert col.water_flow is snapshot
        assert col.species['A']['B'] is None
    _change(col, 'B', 0, ('dirichlet', 'flux'), (1.3, 0.0))
    col.set_water_flow(flow, species='A')
    assert col.species['B']['B'] is not None
    col.integrate_one_timestep(1)
    assert _trace(col, 'B')[0, 1] == 1.3


@pytest.mark.parametrize('step', ('integrate_one_timestep', 'transport_integrate',
                                  'transport_integrate_one_element'))
def test_t7_first_unbound_step_also_locks_binding(step):
    col = _column()
    _add(col)
    flow = _synthetic(col)
    args = ('A', 1) if step == 'transport_integrate_one_element' else (1,)
    getattr(col, step)(*args)
    with pytest.raises(RuntimeError, match='Reset the column'):
        col.set_water_flow(flow, species='A')
    col.reset()
    col.set_water_flow(flow, species='A')


@pytest.mark.parametrize('step', ('transport_integrate', 'transport_integrate_one_element'))
def test_t7_direct_bound_transport_locks_binding(step):
    col = _column()
    _add(col)
    flow = _synthetic(col)
    col.set_water_flow(flow, species='A')
    args = ('A', 1) if step == 'transport_integrate_one_element' else (1,)
    getattr(col, step)(*args)
    assert_allclose(_trace(col)[:, 1], 1, atol=3e-15, rtol=0)
    with pytest.raises(RuntimeError, match='Reset the column'):
        col.set_water_flow(None, species='A')
    col.reset()
    col.set_water_flow(None, species='A')


@pytest.mark.parametrize('advection', ('central', 'upwind'))
def test_t7_high_peclet_warns_once_and_only_upwind_keeps_the_front_bounded(advection):
    col = Column(1, 0.01, 10.0, 0.01)
    _add(col, initial=0, kinds=('dirichlet', 'neumann'), values=(1.0, 0.0), D=1e-6)
    flow = _flow(col, 0.12, initial_storage=0.3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', TransportStabilityWarning)
        col.set_water_flow(flow, species='A', advection=advection)
        col.solve(verbose=False)
    alerts = [str(w.message) for w in caught if w.category is TransportStabilityWarning]
    if advection == 'central':
        assert len(alerts) == 1
        assert all(part in alerts[0] for part in (
            "species 'A'", 'window', 'Peclet', 'Courant', 'diagonal loss', "advection='upwind'"))
        assert _trace(col).max() > 1.1
    else:
        assert not alerts
        assert _trace(col).max() <= 1 + 4e-15
        assert _trace(col).min() >= -4e-15


def test_t7_diagnostics_refresh_on_kind_change_and_ignore_pinned_rows(monkeypatch):
    col = _column(nodes=2)
    _add(col, kinds=('dirichlet', 'dirichlet'), values=(1, 1), D=1e-6)
    flow = _flow(col, -0.12)
    diagnose = desolver._water_flow_diagnostics
    scans = []

    def record_scan(flow, D, kinds, advection):
        scans.append(kinds)
        return diagnose(flow, D, kinds, advection)

    monkeypatch.setattr(desolver, '_water_flow_diagnostics', record_scan)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', TransportStabilityWarning)
        col.set_water_flow(flow, species='A')
    assert not [w for w in caught if w.category is TransportStabilityWarning]
    with warnings.catch_warnings():
        warnings.simplefilter('error', TransportStabilityWarning)
        with pytest.raises(TransportStabilityWarning, match='window'):
            _change(col, 'A', 1, ('dirichlet', 'neumann'), (1, 0))
    assert col.species['A'].bc_bot_type == 'dirichlet'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', TransportStabilityWarning)
        bound_pairs = [('dirichlet', 'neumann'), ('dirichlet', 'dirichlet'),
                       ('constant', 'flux'), ('constant', 'constant')]
        for i, kinds in enumerate(bound_pairs, 1):
            _change(col, 'A', i, kinds, (1, 0 if i % 2 else 1))
            col.integrate_one_timestep(i)
        alerts = [w for w in caught if w.category is TransportStabilityWarning]
        assert len(alerts) == 1
        col.reset()
        col.set_water_flow(flow, species='A')
        _change(col, 'A', 1, ('constant', 'flux'), (1, 0))
    assert len([w for w in caught if w.category is TransportStabilityWarning]) == 2
    assert len(scans) == 5


@pytest.mark.parametrize('side', ('top', 'bottom'))
def test_t7_balanced_neumann_wetting_under_upwind_is_silent(side):
    col = _column(nodes=2)
    _add(col, D=1e-6)
    flux = np.array([0.12, 0, 0]) if side == 'top' else np.array([0, 0, -0.12])
    flow = _flow(col, flux[:, None])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', TransportStabilityWarning)
        col.set_water_flow(flow, species='A', advection='upwind')
        col.solve(verbose=False)
    assert not [w for w in caught if w.category is TransportStabilityWarning]
    assert_allclose(_trace(col), 1.0, atol=3e-15, rtol=0)


@pytest.mark.parametrize('failure', ('singular', 'nonfinite'))
def test_t7_failed_window_leaves_no_exchange_or_solution(failure):
    col = _column(nodes=2, steps=1)
    _add(col, kinds=('dirichlet', 'neumann'), values=(1.0, 0.0), D=1.0)
    flow = _flow(col, 0.0, initial_storage=0.5, theta_ratio=1.0)
    if failure == 'singular':
        flow.q[-1, 0] = -8.5
        with pytest.warns(UserWarning) as caught:
            col.set_water_flow(flow, species='A', advection='upwind')
        alert, = [str(w.message) for w in caught if w.category is TransportStabilityWarning]
        assert 'Refine dx.' in alert
        assert "advection='upwind'" not in alert
    else:
        col.set_water_flow(flow, species='A')
        _change(col, 'A', 0, ('dirichlet', 'neumann'), (1.0, np.inf))
    with pytest.raises(NumericalInstabilityError, match="Water-flow transport failed for 'A' at step 1") as caught:
        col.integrate_one_timestep(1)
    assert caught.value.__cause__ is not None
    assert astuple(col.boundary_flux('A', 1)) == (0.0,) * 4
    assert_array_equal(_trace(col)[:, 1], 0)


@pytest.mark.parametrize('splitting', SPLITTINGS)
def test_t6_repeated_acid_base_solves_restore_the_same_initial_profiles(splitting):
    col = _column(splitting=splitting)
    names = _add_equilibrium(col, 'acid')
    col.dcdt['B'] = '0.15'
    col.set_water_flow(_synthetic(col), species=names)
    col.solve(verbose=False)
    first = tuple(_trace(col, name).tobytes() for name in (*names, 'pH'))
    first_flux = astuple(col.boundary_flux('A'))
    col.solve(verbose=False)
    assert tuple(_trace(col, name).tobytes() for name in (*names, 'pH')) == first
    assert all(a.tobytes() == b.tobytes() for a, b in zip(
        first_flux, astuple(col.boundary_flux('A'))))


@pytest.mark.parametrize('edit', ('profile', 'history'))
def test_t6_time_zero_edits_survive_repeat_solves_for_bound_and_unbound_acids(edit):
    col = _column()
    names = _add_equilibrium(col, 'acid')
    _add(col, 'C', initial=0.9 + col.x)
    _add(col, 'D', initial=0.2 + col.x)
    col.add_acid(('C', 'D'), 6.3)
    col.set_water_flow(_synthetic(col), species=names)
    col.solve(verbose=False)
    changed = 0.3 + 0.8 * col.x
    expected = {base: changed + _trace(col, base)[:, 0] for base in ('B', 'D')}
    for acid in ('A', 'C'):
        if edit == 'profile':
            col.change_concentration_profile(acid, 0, changed.copy())
        else:
            _trace(col, acid)[:, 0] = changed
    col.solve(verbose=False)
    for acid, base in (('A', 'B'), ('C', 'D')):
        assert_allclose(_trace(col, acid)[:, 0] + _trace(col, base)[:, 0],
                        expected[base], rtol=3e-15, atol=0)


@pytest.mark.parametrize('splitting', SPLITTINGS)
def test_t8_repeated_solves_keep_unrelated_unbound_acid_on_legacy_path(splitting):
    legacy, bound = (_column(splitting=splitting) for _ in range(2))
    for col in (legacy, bound):
        _add(col, 'A', initial=0.6 + col.x)
        col.add_ion('A', charge=0)
        _add(col, 'HA', initial=1 + col.x)
        _add(col, 'Anion', initial=0.4)
        col.add_acid(('HA', 'Anion'), 4.7)
        col.dcdt['HA'] = '0.05'
    bound.set_water_flow(_synthetic(bound), species='A')
    for _ in range(2):
        for col in (legacy, bound):
            col.solve(verbose=False)
        for name in ('HA', 'Anion', 'pH'):
            assert _trace(legacy, name).tobytes() == _trace(bound, name).tobytes()


def test_t7_legacy_column_pickle_uses_water_flow_defaults():
    old = _column()
    _add(old, mobile=False)
    restored = pickle.loads(pickle.dumps(old))
    assert (restored.water_flow, restored._flow_level, restored._water_flow_locked,
            restored._water_flow_acid_start) == (None, 0, False, None)
    restored.solve(verbose=False)
    assert_array_equal(_trace(restored), 1)


def test_t7_template_al_ar_diagnoses_bound_species_at_caller_line():
    col = _column(nodes=2)
    _add(col, kinds=('dirichlet', 'neumann'), values=(1, 0))
    col.set_water_flow(_flow(col, -0.12), species='A')
    col.species['A'].D = 1e-6
    with pytest.warns(TransportStabilityWarning) as caught:
        caller_line = inspect.currentframe().f_lineno + 1
        col.template_AL_AR('A')
    warning, = caught
    assert (warning.filename, warning.lineno) == (__file__, caller_line)
    assert col.species['A'].B is None


def test_t7_load_initial_conditions_replaces_bound_acid_profiles(tmp_path):
    col = _column()
    names = _add_equilibrium(col, 'acid')
    flow = _synthetic(col)
    col.set_water_flow(flow, species=names)
    col.solve(verbose=False)
    inputs = {'A': np.full(col.N, 1.3), 'B': 0.9 + col.x, 'pH': np.full(col.N, 7)}
    for name, profile in inputs.items():
        np.savetxt(tmp_path / f'{name}.csv', np.column_stack((col.x, profile)), delimiter=',')
    col.load_initial_conditions(tmp_path)
    col.solve(verbose=False)
    assert_allclose(_trace(col)[:, 0] + _trace(col, 'B')[:, 0],
                    inputs['A'] + inputs['B'], rtol=3e-15, atol=0)
    _assert_closure(col, names)


def test_t7_diagnostics_warn_for_boundary_growth_even_with_positive_implicit_matrix():
    col = _column(nodes=2)
    _add(col, kinds=('dirichlet', 'danckwerts'), values=(1, 0), D=0.01)
    flow = _flow(col, 0.12)
    with pytest.warns(TransportStabilityWarning, match=r'has boundary growth \(bottom\)'):
        col.set_water_flow(flow, species='A')
