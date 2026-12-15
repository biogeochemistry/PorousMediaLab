"""Accuracy, conservation, and compatibility of the transport time schemes."""

from itertools import product
import pickle
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.sparse import spdiags

from benchmarks.fixtures import vansjo_stress
from porousmedialab import Column, desolver as ds
from porousmedialab.lab import NegativeConcentrationError
from tests.test_column_water_flow import _flow


KINDS = ('dirichlet', 'flux', 'total_flux')
PAIRS = tuple(product(KINDS, repeat=2))
SCHEMES = ('central', 'upwind', 'auto')
WEIGHTS = (0.5, 0.6, 0.75, 0.9, 1.0)
FIELDS = ('top_flux', 'top_advective', 'bottom_flux', 'bottom_advective')
EXPECTED_TRANSPORT_WARNINGS = pytest.mark.filterwarnings(
    'ignore::porousmedialab.desolver.TransportStabilityWarning')


def _grid(nodes, h, steps=3, **options):
    dx = 0.125
    return Column(dx * (nodes - 1), dx, steps * h, h, ode_method='rk4', **options)


def _add(model, name='S', *, phi=1, D=1, w=0, initial=1,
         kinds=('flux', 'flux'), values=(0, 0), **options):
    model.add_species(phi, name, D, initial, values[0], kinds[0], values[1], kinds[1],
                      w=w, **options)


def _matrices(w, kinds=('total_flux', 'total_flux'), *,
              phi=None, D=1, dx=1, h=1, lam=1, advection='auto', exchange=None):
    if phi is None:
        phi = np.ones(len(w))
    AL, AR, mask = ds._assemble_operator(phi, D, w, *kinds, h, dx, len(phi),
                                         lam=lam, advection=advection, exchange=exchange)
    diag = ds.transport_diagnostics(AL, AR, phi, D, w, *kinds, h, dx,
                                    time_weight=lam, advection=advection)
    return AL, AR, mask, diag


def _bytes(value):
    return np.asarray(value, dtype='<f8').tobytes()


def _csr_bytes(matrix):
    return matrix.data.tobytes(), matrix.indices.tobytes(), matrix.indptr.tobytes()


def _legacy_matrices(phi, D, w, kinds, h, dx):
    """4.13.0 Crank-Nicolson assembly, evaluated with the local SciPy build."""
    q = phi * np.broadcast_to(w, phi.shape) * h / dx
    s_face = ds._face_conductance(phi, ds._uniform_diffusion(D)) * h / dx / dx
    s_lo = np.append(s_face, 0.0)
    s_up = np.insert(s_face, 0, 0.0)
    s_diagonal = (s_lo + s_up) / 2
    n = len(phi)
    AL = spdiags([-s_lo / 2 - q / 4, phi + s_diagonal, -s_up / 2 + q / 4],
                 [-1, 0, 1], n, n, format='csr')
    AR = spdiags([s_lo / 2 + q / 4, phi - s_diagonal, s_up / 2 - q / 4],
                 [-1, 0, 1], n, n, format='csr')
    for row, near, face, inward, kind in ((0, 1, 0, 1, kinds[0]), (-1, -2, -1, -1, kinds[1])):
        diag, offdiag, diag_rhs, offdiag_rhs = _legacy_row(
            kind, phi[row], s_face[face], q[row], q[near], inward)
        AL[row, row], AL[row, near], AR[row, row], AR[row, near] = diag, offdiag, diag_rhs, offdiag_rhs
    return AL, AR


def _legacy_row(kind, phi, diffusion, own, near, inward):
    if kind == 'dirichlet':
        return phi, 0, phi, 0
    advection = inward * own / 2
    if kind == 'flux':
        advection = -advection
    diagonal = diffusion + advection
    neighbour = -diffusion + inward * near / 2
    return phi + diagonal, neighbour, phi - diagonal, -neighbour


def _legacy_coefs(phi, D, w, dx):
    top, next_top, prev_bottom, bottom = map(float, phi[[0, 1, -2, -1]])
    D = ds._uniform_diffusion(D)
    velocity = np.broadcast_to(w, phi.shape)
    q_top, q_next, q_prev, q_bottom = (float(phi[i]) * float(velocity[i]) for i in (0, 1, -2, -1))
    if np.ndim(D) == 0:
        diff_top = 2 * top * (next_top / (top + next_top)) * float(D) / dx
        diff_bottom = 2 * prev_bottom * (bottom / (prev_bottom + bottom)) * float(D) / dx
    else:
        K = ds._face_conductance(phi, D)
        diff_top, diff_bottom = float(K[0]) / dx, float(K[-1]) / dx
    return (diff_top + q_top / 2, -diff_top + q_next / 2,
            diff_bottom + q_prev / 2, -diff_bottom + q_bottom / 2,
            q_top, q_bottom, dx / 2 * top, dx / 2 * bottom)


def _legacy_pin(profile, pins):
    for node, value in pins:
        profile[node] = value


def _legacy_rhs(AR, profile, phi, D, kinds, values, h):
    rhs = AR @ profile
    D = ds._uniform_diffusion(D)
    for node, kind, value in zip((0, -1), kinds, values):
        if kind != 'dirichlet':
            rhs[node] += ds._boundary_forcing(value, phi[node], D, h, .125)
    return rhs


def _legacy_flux(coefs, start, solved, kinds, values, h):
    amounts = []
    means = _legacy_face_means(start, solved, kinds)
    for side, kind, value in zip((0, 1), kinds, values):
        node = 0 if side == 0 else -1
        left, right = (0, 1) if side == 0 else (-2, -1)
        a, b = coefs[2 * side:2 * side + 2]
        direction = -1 if side == 0 else 1
        storage, velocity = coefs[6 + side], coefs[4 + side]
        new, old = solved[node].item(), start[node].item()
        amount = -storage * (new - old) + direction * h * (a * means[left] + b * means[right])
        if kind == 'dirichlet' and new != value:
            amount -= storage * (value - new)
        amounts.extend([0.0 + amount, 0.0 + (direction * h * velocity) * means[node]])
    return tuple(amounts)


def _legacy_face_means(start, solved, kinds):
    means = [(old + new) * .5 for old, new in zip(start.tolist(), solved.tolist())]
    for node, kind in zip((0, -1), kinds):
        if kind == 'dirichlet':
            means[node] = solved[node].item()
    return means


def _legacy_steps(AL, AR, coefs, initial, phi, D, kinds, values, h):
    lu = ds.factorize_transport_matrix(AL)
    profile = initial.copy()
    pins = [(node, value) for node, kind, value in zip((0, -1), kinds, values) if kind == 'dirichlet']
    _legacy_pin(profile, pins)
    profiles, fluxes = [profile], [(0., 0., 0., 0.)]
    for _ in range(3):
        solved = lu.solve(_legacy_rhs(AR, profile, phi, D, kinds, values, h))
        fluxes.append(_legacy_flux(coefs, profile, solved, kinds, values, h))
        profile = solved.copy()
        _legacy_pin(profile, pins)
        profiles.append(profile)
    return np.column_stack(profiles), np.asarray(fluxes).T


@pytest.mark.parametrize('nodes,kinds,diffusion', tuple(product((2, 9, 29), PAIRS, range(3))))
@pytest.mark.parametrize('variable_w', [False, True])
def test_t1_legacy_bits(nodes, kinds, diffusion, variable_w):
    h = .03125
    grid = _grid(nodes, h)
    x, dx = grid.x, grid.dx
    phi, initial = .73 + x / 15, 1 + x / 10
    D = (.785, np.full(nodes, .785), .715 + x / 8)[diffusion]
    w = x / 20 - .09 if variable_w else .27
    values = (.75, .375)
    AL, AR = _legacy_matrices(phi, D, w, kinds, h, dx)
    coefs = _legacy_coefs(phi, D, w, dx)
    profiles, fluxes = _legacy_steps(AL, AR, coefs, initial, phi, D, kinds, values, h)
    expected_rhs = _legacy_rhs(AR, profiles[:, 0], phi, D, kinds, values, h)

    for options in ({}, {'time_weight': .5, 'advection': 'central'}, {'advection': 'auto'}):
        model = _grid(nodes, h, **options)
        _add(model, phi=phi, D=D, w=w, initial=initial, kinds=kinds, values=values)
        sp = model.S
        assert _csr_bytes(sp.AL) == _csr_bytes(AL)
        assert _csr_bytes(sp.AR) == _csr_bytes(AR)
        assert _bytes(sp._budget_coefs) == _bytes(coefs)
        assert _bytes(sp.B) == _bytes(expected_rhs)
        model.solve(verbose=False)
        actual = model.boundary_flux('S')
        assert _bytes(sp.concentration) == _bytes(profiles)
        assert _bytes([getattr(actual, field) for field in FIELDS]) == _bytes(fluxes)


def test_t2_donor_node_converging_and_diverging():
    AL, AR, _, _ = _matrices([2, -3, 1], advection='upwind')
    assert_array_equal(AL.toarray(), [[7, -8, 0], [-3, 6, -1], [0, -2, 3]])
    assert_array_equal(AR.toarray(), np.eye(3))


def test_t3_auto_mask_uses_both_raw_directions_and_the_threshold():
    AL, _, beta, diag = _matrices([4., -4., -2., 3.])
    assert_array_equal(beta, [False, True, True])
    assert_array_equal(AL.diagonal(-1), [-3, -1, -2])
    assert_array_equal(AL.diagonal(1), [-6, -3, -1])
    assert diag.upwind_faces == 2
    assert _matrices([0, 2.])[2] is None
    assert_array_equal(_matrices([0, 2 * (1 + 2e-12)])[2], [True])
    AL, _, beta, diag = _matrices([5, 5], ('dirichlet', 'total_flux'), h=10)
    assert_array_equal(beta, [True])
    assert AL[-1, -1] == 21
    assert diag.message() is None


def test_t3_auto_upwinds_the_inner_face_of_an_antidiffusive_boundary():
    args = ([0., 0., -.5, -10.], ('total_flux', 'flux'))
    central, _, _, risk = _matrices(*args, h=.04, advection='central')
    AL, _, beta, diag = _matrices(*args, h=.04)
    assert central[-1, -1] == pytest.approx(.68)
    assert risk.anti_diffusive == ('bottom',)
    assert AL[-1, -1] == pytest.approx(1.08)
    assert_array_equal(beta, [False, False, True])
    assert diag.message() is None


def test_t3_diffusion_update_reselects_faces_only_for_changed_species():
    model = _grid(9, .015625, streaming=True, time_weight=1, advection='auto')
    _add(model, 'S', D=.005, w=.25)
    _add(model, 'T', D=.005, w=.25)
    model.step(model.dt)
    assert model.S._upwind_mask.all()
    old_S, old_T = model.S.AL_lu, model.T.AL_lu
    model.update_diffusion('S', .05)
    assert not model.S._lu_cache
    model.step(model.dt)
    assert model.S._upwind_mask is None
    assert model.S.AL_lu is not old_S and model.T.AL_lu is old_T


def _top(t):
    return .25 + 2 * t


def _bottom(t):
    return .12 - t


def _variable_material(model, kinds, *, solid=False):
    x = model.x
    options = dict(phase='solid', density=1.5 + x / 3) if solid else {}
    _add(model, phi=.5 + .35 * np.exp(-x / 2), D=.03 + .3 * np.exp(-x),
         w=6 * np.cos(np.pi * x / 3), initial=1 + .2 * np.sin(x),
         kinds=kinds, values=(_top, _bottom), **options)


def _assert_fluxes(actual, kinds, gbar, h):
    for side, kind, value in zip(('top', 'bottom'), kinds, gbar):
        amount = getattr(actual, f'{side}_flux')
        if kind == 'flux':
            amount -= getattr(actual, f'{side}_advective')
        if kind != 'dirichlet':
            assert amount == pytest.approx(-h * value, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize('lam,kinds,nodes', tuple(product(WEIGHTS, PAIRS, (2, 3, 31))))
@pytest.mark.parametrize('advection', [pytest.param('central', marks=EXPECTED_TRANSPORT_WARNINGS), 'upwind', 'auto'])
def test_t4_prescribed_flux_closure_and_stream_history_bits(lam, advection, kinds, nodes):
    h = .0078125
    options = dict(time_weight=lam, advection=advection, negative_policy='allow')
    history, stream = _grid(nodes, h, **options), _grid(nodes, h, streaming=True, **options)
    for model in (history, stream):
        _variable_material(model, kinds, solid=nodes == 31)
    history.solve(verbose=False)
    for i in range(1, 4):
        report = stream.step(h)
        actual = stream.boundary_flux('S', -1)
        expected = history.boundary_flux('S', i)
        assert _bytes([getattr(actual, f) for f in FIELDS]) == _bytes([getattr(expected, f) for f in FIELDS])
        assert _bytes(stream.profiles['S']) == _bytes(history.S.concentration[:, i])
        delta = report.inventory_end['S'] - report.inventory_start['S']
        residual = delta + actual.top_flux + actual.bottom_flux
        scale = abs(report.inventory_end['S']) + abs(actual.top_flux) + abs(actual.bottom_flux)
        assert abs(residual) <= 1e-12 * scale
        gbar = tuple((1 - lam) * g(report.t0) + lam * g(report.t1) for g in (_top, _bottom))
        _assert_fluxes(actual, kinds, gbar, h)


@pytest.mark.parametrize('advection', [pytest.param('central', marks=EXPECTED_TRANSPORT_WARNINGS), 'upwind', 'auto'])
def test_t4_solid_phase_capacity_matches_volume_basis_twin(advection):
    model = _grid(31, .0078125, time_weight=.75, advection=advection, negative_policy='allow')
    kinds = ('dirichlet', 'total_flux')
    _variable_material(model, kinds, solid=True)
    s = model.S
    _add(model, 'Twin', phi=s.theta * s.density, D=s.D, w=s.w, initial=s.init_conc,
         kinds=kinds, values=(_top, _bottom))
    model.solve(verbose=False)
    assert _bytes(s.concentration) == _bytes(model.Twin.concentration)
    for field in FIELDS:
        assert _bytes(getattr(model.boundary_flux('S'), field)) == _bytes(
            getattr(model.boundary_flux('Twin'), field))


@pytest.mark.parametrize('lam,number', tuple(product((.5, .75, 1.), (1.9, 2., np.nextafter(2., np.inf), 2.1, 4., np.nextafter(4., np.inf)))))
def test_t5_exchange_sign_warning_and_conservation(lam, number, recwarn):
    model = Column(1, .1, 1, 1, streaming=True, time_weight=lam, negative_policy='allow')
    _add(model, D=.001)
    model.add_nonlocal_exchange('S', number, c0=0)
    report = model.step(model.dt)
    expected = (1 - (1 - lam) * number) / (1 + lam * number)
    assert_allclose(model.profiles['S'], expected, rtol=0, atol=2e-13)
    delta = report.inventory_end['S'] - report.inventory_start['S']
    assert delta + report.nonlocal_['S'] == pytest.approx(0, abs=1e-12)
    emitted = [w for w in recwarn if w.category is ds.TransportStabilityWarning]
    assert len(emitted) == int((1 - lam) * number > 1)


def _random_case(rng, kinds, n):
    phi, D = rng.uniform(.25, 2, n), rng.uniform(.01, 1, n)
    w, alpha = rng.uniform(-4, 4, n), rng.uniform(0, 3, n)
    dx, h = rng.uniform(.05, 2, 2)
    for row, kind, inward in ((0, kinds[0], 1), (-1, kinds[1], -1)):
        if kind == 'flux' and inward * w[row] > 0:
            h = min(h, .49 * dx / abs(w[row]))
        if kind == 'dirichlet':
            alpha[row] = 0
    return phi, D, w, alpha, dx, h


@pytest.mark.parametrize('advection', ['upwind', 'auto'])
def test_t6_backward_euler_positivity_sweep(advection):
    rng = np.random.default_rng(111)
    for kinds, _ in product(PAIRS, range(340)):
        phi, D, w, alpha, dx, h = _random_case(rng, kinds, int(rng.integers(2, 13)))
        AL, AR, _, diag = _matrices(w, kinds, phi=phi, D=D, dx=dx, h=h,
                                    advection=advection, exchange=phi * alpha)
        assert not diag.loses_positivity, (kinds, phi, D, w, alpha, dx, h)
        assert_array_equal(AR.diagonal(), phi)
        assert np.all(AL.diagonal() > 0)


@pytest.mark.parametrize('h,pivot', [(.25, 5 / 6), (.5, 0), (1, -7 / 3)])
def test_t6_neumann_inlet_bound_is_strict(h, pivot):
    AL, _, _, diag = _matrices([1, -1], ('flux', 'flux'), h=h, advection='upwind')
    last_pivot = AL[1, 1] - AL[1, 0] / AL[0, 0] * AL[0, 1]
    assert last_pivot == pytest.approx(pivot, abs=1e-15)
    assert diag.loses_positivity == (h >= .5)


def test_t6_documented_neumann_bound_excludes_the_singular_case():
    guide = Path(__file__).resolve().parents[1] / 'docs' / 'science' / 'discretization.md'
    assert '`2*abs(w)*dt/dx < 1`' in guide.read_text()


def test_t6_ar_diagonals_include_mixed_stencil_and_exchange_weights():
    # Pe activates only face 1: a=[2, 0, -1], b=[-2, -2, 1.5], s=1.
    # Row 1 has a_1 - b_0 = 2, row 2 has a_2 - b_1 = 1. Bottom outflow has loss 2(1 + 3/2).
    _, AR, _, _ = _matrices([4, -4, -2, 3], ('dirichlet', 'flux'), lam=.75,
                             exchange=np.array([0., 1., 3., 2.]))
    assert_array_equal(AR.diagonal(), [1., -.25, -.75, -1.5])


@pytest.mark.parametrize('lam,two_level,node_one', [
    (.5, False, -.685155885), (1., False, .114137586),
    (.5, True, .157422058), (1., True, .114137586),
])
def test_t7_high_fourier_dirichlet_jump(lam, two_level, node_one):
    h = 1 / 365  # Diffusivity is in cm²/year and each window is one day.
    model = Column(30, .1, 30 * h, h, time_weight=lam, negative_policy='allow')
    top = (lambda t: float(t == 0)) if two_level else 0
    _add(model, phi=.92, D=248.2, kinds=('dirichlet', 'flux'), values=(top, 0))
    model.solve(verbose=False)
    assert model.S.concentration[1, 1] == pytest.approx(node_one, abs=1e-8)
    if lam == 1:
        assert model.S.concentration.min() >= 0


def _surface_temperature(t):
    days = 365 * t
    mean = 5 if days % 14 < 7 else -10
    return mean + 5 * np.sin(2 * np.pi * days)


@pytest.mark.parametrize('lam,limit', [(.5, .1), (1., 1e-9)])
def test_t8_freeze_thaw_temperature_envelope_and_budget(lam, limit):
    model = Column(40, .2, .074, 1e-4, time_weight=lam)
    model.add_species(.99, 'Temperature', 281000, 5,
                      _surface_temperature, 'dirichlet', 0, 'flux')
    model.solve(verbose=False)
    trace = model.Temperature.concentration
    previous, current = trace[:, :-1], trace[:, 1:]
    lower = np.minimum(previous.min(axis=0), current[0])
    upper = np.maximum(previous.max(axis=0), current[0])
    assert max(np.max(lower - current), np.max(current - upper)) < limit
    if lam == .5:
        assert trace[1, 192] == pytest.approx(-9.0345488, abs=1e-6)
    flux = model.boundary_flux('Temperature')
    inventory = model.inventory('Temperature')
    residual = np.diff(inventory) + flux.top_flux[1:] + flux.bottom_flux[1:]
    scale = np.abs(inventory[1:]) + np.abs(flux.top_flux[1:]) + 1
    assert np.max(np.abs(residual) / scale) < 1e-12


def _order_error(lam, case, h):
    D, dx, phi = .17, .05, .8
    model = Column(1, dx, 1, h, time_weight=lam, ode_method='rk4',
                   splitting='strang' if case == 'strang' else 'lie')
    kinds = ('dirichlet', 'flux' if case == 'moving_dn' else 'dirichlet')
    if case.startswith('moving'):
        r = np.exp(.8 * dx)
        eigenvalue = D * (r + 1 / r - 2) / dx**2
        initial = r**np.arange(model.N)
        bottom = initial[-1]
        if case == 'moving_dn':
            bottom = dx / 2 * phi * eigenvalue * bottom - phi * D / dx * (initial[-2] - bottom)
        values = (lambda t: np.exp(eigenvalue * t), lambda t: bottom * np.exp(eigenvalue * t))
    else:
        initial = np.sin(np.pi * model.x)
        initial[[0, -1]] = 0
        eigenvalue = -4 * D * (np.sin(np.pi * dx / 2) / dx)**2
        values = (0, 0)
    _add(model, phi=phi, D=D, initial=initial, kinds=kinds, values=values)
    if case == 'strang':
        model.dcdt['S'] = '-0.4*S'
        eigenvalue -= .4
    model.solve(verbose=False)
    return np.max(np.abs(model.profiles['S'] - initial * np.exp(eigenvalue)))


@pytest.mark.parametrize('case,lam', tuple(product(('sine', 'moving_dd', 'moving_dn', 'strang'), (.5, 1.))))
def test_t9_temporal_order(case, lam):
    errors = [_order_error(lam, case, 2.**-p) for p in (3, 4, 5, 6)]
    orders = np.log2(np.asarray(errors[:-1]) / errors[1:])[-2:]
    lower, upper = (1.95, 2.05) if lam == .5 else (.94, 1.05)
    assert np.all((lower <= orders) & (orders <= upper)), (errors, orders)


@pytest.mark.parametrize('pe,central_limit', [(10, -.68), (100, -4.7)])
def test_t10_high_peclet_transient_and_steady(pe, central_limit):
    def solve(advection, h):
        w = np.full(11, pe / .1)
        AL, _, _, _ = _matrices(w, ('dirichlet', 'dirichlet'), dx=.1, h=h, advection=advection)
        return ds.factorize_transport_matrix(AL).solve(np.r_[np.zeros(10), 1.])

    assert solve('central', .13).min() < central_limit
    for h in (.13, 1e6):
        auto, upwind = solve('auto', h), solve('upwind', h)
        assert min(auto) >= -1e-15
        assert_allclose(auto, upwind, rtol=0, atol=1e-13)
        assert np.min(np.diff(upwind)) > -1e-14


def _cache_model(*, advection='central'):
    model = _grid(9, .015625, streaming=True)
    _add(model, 'CN')
    _add(model, 'BE', time_weight=1, advection=advection,
         kinds=('total_flux', 'flux'), values=(_top, 0), D=.02, w=.8)
    return model


def test_t11_factor_reuse_widths_values_kinds_and_lru(monkeypatch):
    factorize = ds.factorize_transport_matrix
    builds = []

    def spy(matrix):
        builds.append(matrix.shape)
        return factorize(matrix)

    monkeypatch.setattr(ds, 'factorize_transport_matrix', spy)
    model = _cache_model(advection='upwind')
    h = model.dt
    for width in (h, h / 2, h, h / 2):
        model.step(width)
    assert len(builds) == 4
    model.set_boundary('BE', top=('total_flux', .13))
    model.step(h)
    assert len(builds) == 4
    model.set_boundary('BE', top=('dirichlet', .75))
    model.step(h)
    assert len(builds) == 5
    h_key = next(iter(model.BE._lu_cache))
    for scale in range(2, 8):
        model.step(h / 2**scale)
    assert len(builds) == 17
    assert len(model.BE._lu_cache) == 8 and h_key not in model.BE._lu_cache
    assert all(len(key) == 5 for key in model.BE._lu_cache)


def test_t11_rebuilds_coefs_for_changed_auto_boundary_stencil_and_reuses_entries():
    model = Column(3, 1, 1, .04, streaming=True, time_weight=1, advection='auto')
    _add(model, w=[0, 0, -.5, -10], kinds=('total_flux', 'total_flux'), values=(_top, _bottom))
    model.step(model.dt)
    fixed_operator = model.S.AL_lu
    assert model.S._upwind_mask is None
    for kind in ('flux', 'total_flux', 'flux'):
        model.set_boundary('S', bottom=(kind, _bottom))
        report = model.step(model.dt)
        flux = model.boundary_flux('S', -1)
        _assert_fluxes(flux, ('total_flux', kind), (_top(report.t1), _bottom(report.t1)), model.dt)
        if kind == 'total_flux':
            assert model.S.AL_lu is fixed_operator and model.S._upwind_mask is None
        else:
            assert_array_equal(model.S._upwind_mask, [False, False, True])


def test_t11_key_includes_scheme_and_cached_entry_controls_rhs_and_budget(monkeypatch):
    model = _cache_model(advection='upwind')
    expected = _cache_model(advection='upwind')
    for column in (model, expected):
        column.add_nonlocal_exchange('BE', 3., c0=_bottom)
        column.step(column.dt)
    be_factor = model.BE.AL_lu

    # Change private configuration to force a miss at the same width and kinds.
    # Then simulate a divergent configuration after a cached operator was selected.
    for scheme in ((.75, 'upwind'), (1., 'auto')):
        model.BE['_transport_scheme'] = scheme
        model._select_operator('BE', model.BE, model.dt)
        assert model.BE.AL_lu is not be_factor
    model.BE['_transport_scheme'] = (1., 'upwind')
    select = model._select_operator

    def change_after_selection(name, species, width):
        select(name, species, width)
        if name == 'BE':
            species['_transport_scheme'] = (.5, 'central')

    monkeypatch.setattr(model, '_select_operator', change_after_selection)
    expected.update_diffusion('BE', expected.BE.D)
    actual, reference = model.step(model.dt), expected.step(expected.dt)
    assert model.BE.AL_lu is be_factor
    assert _bytes(model.profiles['BE']) == _bytes(expected.profiles['BE'])
    for field in (*FIELDS, 'nonlocal_'):
        assert _bytes(getattr(actual, field)['BE']) == _bytes(getattr(reference, field)['BE'])


def _validate_public_scheme(options):
    args = (np.ones(2), 1, 0, 'flux', 'flux', 1, 1)
    matrices = ds.create_template_AL_AR(*args, 2)
    return (lambda: _grid(2, .125, **options),
            lambda: ds.create_template_AL_AR(*args, 2, **options),
            lambda: ds.transport_diagnostics(*matrices, *args, **options))


@pytest.mark.parametrize('value', [
    .499, 1.001, np.nan, np.inf, True, np.bool_(False), '1', 1j, np.array(1.),
    np.timedelta64(1, 'D'), np.nextafter(np.longdouble(1), np.longdouble(2)), None,
])
def test_t12_invalid_weight_exact_message_and_atomicity(value):
    options = {'time_weight': value}
    model = _grid(2, .125)
    calls = _validate_public_scheme(options)
    if value is not None:
        calls += (lambda: _add(model, **options),)
    for call in calls:
        with pytest.raises(ValueError) as error:
            call()
        assert str(error.value) == f"time_weight must be a finite real number in [0.5, 1.0], got {value!r}"
    assert not model.species


@pytest.mark.parametrize('value', ['Upwind', 1, None, np.str_('upwind')])
def test_t12_invalid_advection_exact_message(value):
    for call in _validate_public_scheme({'advection': value}):
        with pytest.raises(ValueError) as error:
            call()
        assert str(error.value) == f"advection must be 'central', 'upwind' or 'auto', got {value!r}"


@pytest.mark.parametrize('value', [1, np.int64(1), np.float32(.75)])
def test_t12_real_scalars_and_independent_inheritance_survive_reset(value):
    model = _grid(9, .125, time_weight=value, advection='upwind')
    _add(model, 'A', time_weight=.5)
    _add(model, 'B', advection='auto')
    _add(model, 'C')
    factors = tuple(model.species[name].AL_lu for name in ('A', 'B', 'C'))
    model.reset()
    assert model.A._transport_scheme == (.5, 'upwind')
    assert model.B._transport_scheme == (float(value), 'auto')
    assert model.C._transport_scheme == (float(value), 'upwind')
    assert type(model.C._transport_scheme[0]) is float
    assert tuple(model.species[name].AL_lu for name in ('A', 'B', 'C')) == factors


@pytest.mark.parametrize('options', [{'time_weight': .5}, {'advection': 'central'}])
@pytest.mark.parametrize('legacy', [False, True])
def test_t12_explicit_scheme_rejected_after_mobility_checks(options, legacy):
    model = _grid(2, .125, time_weight=1., advection='upwind')

    def add(overrides):
        if legacy:
            _add(model, int_transport=False, **overrides)
        else:
            model.add_species(1, 'S', init_conc=1, mobile=False, **overrides)

    with pytest.raises(ValueError) as error:
        add(options)
    assert str(error.value) == "add_species('S'): time_weight and advection apply only to transported species"
    assert not model.species
    add({})
    assert '_transport_scheme' not in model.S


def test_t12_legacy_pickle_defaults_to_cn_central():
    model = _grid(9, .125, streaming=True)
    _add(model, D=.1, initial=model.x)
    clone = pickle.loads(pickle.dumps(model))
    model.__dict__.pop('_transport_defaults')
    model.S.pop('_transport_scheme')
    legacy = pickle.loads(pickle.dumps(model))
    _add(legacy, 'B')
    assert legacy.B._transport_scheme == (.5, 'central')
    legacy.step(legacy.dt)
    clone.step(clone.dt)
    assert legacy.S._scheme == (.5, 'central')
    assert _bytes(legacy.profiles['S']) == _bytes(clone.profiles['S'])


def _warned_build(w, kinds, lam, advection, h):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ds.TransportStabilityWarning)
        ds.create_template_AL_AR(np.ones(len(w)), 1, w, *kinds, h, 1, len(w),
                                 time_weight=lam, advection=advection)
    return [warning for warning in caught if warning.category is ds.TransportStabilityWarning]


def test_t13_legacy_warning_text_stacklevel_and_new_scheme_text():
    kinds = ('dirichlet', 'dirichlet')
    default = _warned_build([10.] * 4, kinds, .5, 'central', 1)
    assert len(default) == 1
    assert default[0].filename == __file__
    assert str(default[0].message) == (
        "Transport loses implicit positivity. The face Peclet number reaches 10 (> 2), so central "
        "advection can oscillate and give negative concentrations. Refine the grid until the face "
        "Peclet number is at most 2. (Courant |w|*dt/dx = 10, effective Fourier number = 1. "
        "Crank-Nicolson is stable at any dt for pure diffusion.)")
    for weight, tail in ((1., 'Backward Euler'), (.75, 'The theta-method with time_weight=0.75')):
        warning, = _warned_build([10.] * 4, kinds, weight, 'central', 1)
        assert 'central advection can oscillate' in str(warning.message)
        assert str(warning.message).endswith(f'{tail} is stable at any dt for pure diffusion.)')


@pytest.mark.parametrize('advection', ['upwind', 'auto'])
def test_t13_no_pe_warning_for_upwind_faces_or_explicit_diagonal(advection):
    assert _warned_build([50.] * 4, ('dirichlet', 'total_flux'), 1., advection, 1) == []
    assert _warned_build([0.] * 4, ('dirichlet', 'flux'), .5, 'central', 68) == []
    _, _, _, diag = _matrices([50.] * 4, ('dirichlet', 'total_flux'), advection=advection)
    assert diag.fourier == 0 and diag.upwind_faces == 3 and diag.peclet == 50
    warning, = _warned_build([5., 5., -5.], ('flux', 'flux'), 1., advection, 1)
    message = str(warning.message)
    assert 'face Peclet' not in message and 'anti-diffusive' not in message
    assert message.index("The top 'neumann' inlet") < message.index("The bottom 'neumann' inlet")


def test_t14_water_flow_rejects_non_default_scheme_before_staging(monkeypatch):
    model = _grid(9, .125)
    _add(model, 'A')
    _add(model, 'B', time_weight=1)
    flow = _flow(model, 0)
    model.set_water_flow(flow, species='A', advection='upwind')
    old = model.water_flow

    def unexpected_snapshot(flow):
        pytest.fail('Water flow snapshot must follow validation')

    monkeypatch.setattr(model, '_water_flow_snapshot', unexpected_snapshot)
    with pytest.raises(ValueError) as error:
        model.set_water_flow(flow, species=('A', 'B'))
    assert str(error.value) == "ColumnWaterFlow species 'B' requires time_weight=0.5 and advection='central'"
    assert model.water_flow is old and model.A._water_flow and not model.B.get('_water_flow')


@pytest.mark.parametrize('lam,node_one', [(.5, -.565723918), (1., .150459851)])
def test_t15_vansjo_hco3_transport_stage(lam, node_one):
    class ObservedColumn(Column):
        def transport_integrate_one_element(self, name, i):
            super().transport_integrate_one_element(name, i)
            if name == 'HCO3':
                self.raw_hco3 = self.profiles[name][1]

    model = vansjo_stress.build(1, time_weight=lam, column_class=ObservedColumn, negative_policy='allow')
    model.solve(verbose=False)
    assert model.raw_hco3 == pytest.approx(node_one, abs=1e-6)
    strict = vansjo_stress.build(1, time_weight=lam, negative_policy='raise')
    if lam == .5:
        with pytest.raises(NegativeConcentrationError, match='transport'):
            strict.solve(verbose=False)
    else:
        strict.solve(verbose=False)


@pytest.mark.parametrize('kinds,streaming', tuple(product(PAIRS, [False, True])))
def test_t16_backward_euler_time_varying_boundaries_and_bath(kinds, streaming):
    model = _grid(3, .125, time_weight=1, streaming=streaming)
    _add(model, phi=.8, kinds=kinds, values=(_top, _bottom))
    bath = 'top' if kinds[0] == 'dirichlet' else _top
    model.add_nonlocal_exchange('S', 3., c0=bath)
    explicit = _grid(3, .125, time_weight=1, streaming=streaming)
    _add(explicit, phi=.8, kinds=kinds, values=(_top, _bottom))
    explicit.add_nonlocal_exchange('S', 3., c0=_top)
    for i in range(1, 4):
        _advance(model, i)
        _advance(explicit, i)
        _check_be_window(model, explicit, i, kinds)


def _advance(model, i):
    if model.streaming:
        model.step(model.dt)
    else:
        model.integrate_one_timestep(i)


def _check_be_window(model, explicit, i, kinds):
    idx = -1 if model.streaming else i
    end = i * model.dt
    flux = model.boundary_flux('S', idx)
    _assert_fluxes(flux, kinds, (_top(end), _bottom(end)), model.dt)
    assert _bytes(model.profiles['S']) == _bytes(explicit.profiles['S'])
    if kinds[0] == 'dirichlet':
        assert model.S.AL[0, 0] == .8 and model.S.AR[0, 0] == .8
        assert model.profiles['S'][0] == pytest.approx(_top(end))
    if kinds[1] == 'dirichlet':
        assert model.S.AL[-1, -1] == .8 and model.S.AR[-1, -1] == .8
        assert model.profiles['S'][-1] == pytest.approx(_bottom(end))
    active = slice(int(kinds[0] == 'dirichlet'), model.N - int(kinds[1] == 'dirichlet'))
    volume = np.array([.5, 1, .5]) * model.dx
    expected = model.dt * (.8 * 3 * volume[active]) @ (model.profiles['S'][active] - _top(end))
    assert model.nonlocal_exchange('S', idx) == pytest.approx(expected, abs=1e-14)
