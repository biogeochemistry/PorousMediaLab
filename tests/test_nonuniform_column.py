"""Accuracy, conservation and compatibility contracts for explicit Column grids."""

from dataclasses import astuple, fields, replace
import hashlib
from importlib.util import find_spec
from itertools import product, starmap
import math
from pathlib import Path
import pickle
import re
from time import perf_counter
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from porousmedialab import (
    Batch, Calibrator, Column, Fixed, Flux, NumericalInstabilityError, TotalFlux, stretched_grid,
)
from porousmedialab import _column_transport, desolver, reaction_backend, reaction_ir
from porousmedialab import column as column_module
from porousmedialab.desolver import TransportStabilityWarning


FIXTURES = Path(__file__).with_name('fixtures')
IRREGULAR = np.array([0., .05, .15, .2, .55, 1.])
KINDS = ('dirichlet', 'neumann', 'danckwerts')
ALIASES = ('constant', 'flux', 'total_flux')
SCHEMES = ('central', 'upwind', 'auto')
LAMBDAS = (.5, .75, 1.)
PAIRS = tuple(product(KINDS, repeat=2))
DT = 1 / 64
SOURCE_FIELDS = ('reaction_amounts', 'clamp_amounts', 'henry_amounts', 'acid_base_amounts')


def _s85():
    return stretched_grid(30, .05, 1, 1.15, uniform_depth=2)


def _s79():
    return stretched_grid(30, .01, 1, 1.08)


def _volume(x):
    h = np.diff(x)
    return np.r_[h[0] / 2, (h[1:] + h[:-1]) / 2, h[-1] / 2]


def _species(col, kinds=('dirichlet', 'neumann'), values=(1., .01), **kw):
    kwargs = dict(D=.35, init_conc=1.1 + .2 * col.x, theta=.7, w=0.)
    kwargs.update(kw)
    col.add_species('A', bc_top_type=kinds[0], bc_top_value=values[0],
                    bc_bot_type=kinds[1], bc_bot_value=values[1], **kwargs)
    return col.species['A']


def _assert_exact_error(kind, message, func, *args, **kwargs):
    with pytest.raises(kind, match=r'^' + re.escape(message) + r'$'):
        func(*args, **kwargs)


class _InvalidNodes:
    def __array__(self, dtype=None, copy=None):
        raise RuntimeError("can't convert these nodes")


@pytest.mark.parametrize('bad', (1, [0], [[0, 1]], [False, True], [0, 1j], ['0', '1'],
                                np.array([0, 1], object), [0, np.inf], [0, np.nan], _InvalidNodes()))
def test_t01_bad_nodes(bad):
    _assert_exact_error(ValueError, 'x must be a one-dimensional array of at least two finite real coordinates',
                        Column.from_grid, bad, DT, DT)


def test_t01_node_error_order():
    _assert_exact_error(TypeError, 'from_grid derives length from x and does not accept length or dx',
                        Column.from_grid, [], DT, DT, length=1)
    _assert_exact_error(TypeError, 'from_grid derives length from x and does not accept length or dx',
                        Column.from_grid, [], DT, DT, dx=.1)
    _assert_exact_error(ValueError, f'x[0] must be 0 (the top of the column), got {np.float64(1)!r}; '
                                   'shift the nodes with x - x[0]', Column.from_grid, [1, 1, 0], DT, DT)
    _assert_exact_error(ValueError, f'x must be strictly increasing, got x[2] = {np.float64(1)!r} '
                                   f'<= x[1] = {np.float64(1)!r}',
                        Column.from_grid, [0, 1, 1, .2], DT, DT)
    _assert_exact_error(ValueError, 'x spacing is too small to place a face between x[0] and x[1]',
                        Column.from_grid, [0, math.ulp(0)], DT, DT)
    _assert_exact_error(ValueError, 'x spacing is too small to place a face between x[1] and x[2]',
                        Column.from_grid, [0, 1., math.nextafter(1., math.inf)], DT, DT)


def test_t01_from_grid_reports_its_own_unexpected_keyword():
    _assert_exact_error(TypeError, "Column.from_grid() got an unexpected keyword argument 'timestep'",
                        Column.from_grid, IRREGULAR, DT, DT, timestep=DT)


@pytest.mark.parametrize('name', ('from_grid', 'spacings', 'control_volumes'))
def test_t01_grid_attribute_shadow_warning(name):
    col = Column.from_grid(IRREGULAR, DT, DT)
    with pytest.warns(UserWarning, match=rf"Species '{name}' shadows a model attribute"):
        col.add_species(name, theta=1., init_conc=1., mobile=False)
    assert name in col.species


def test_t01_immutable_geometry_and_porosity():
    calls = []

    def porosity(x):
        assert x.flags.writeable
        calls.append(x.copy())
        x[:] = .7
        return x

    nodes = np.array([0, 3])
    col = Column.from_grid(nodes, DT, DT, porosity=porosity)
    nodes[1] = 100
    assert len(calls) == 1
    assert_array_equal(calls[0], [0, 3])
    assert_array_equal(col.x, [0, 3])
    assert_array_equal(col.spacings, [3])
    assert_array_equal(col.control_volumes, [1.5, 1.5])
    assert col.N == 2 and col.dx is None and col.x.dtype == np.float64 and col.length == 3.
    assert_array_equal(col.porosity, [.7, .7])
    for data in (col.x, col.spacings, col.control_volumes):
        with pytest.raises(ValueError):
            data.flags.writeable = True
    assert not np.signbit(Column.from_grid([-0., 1.], DT, DT).x[0])
    uniform = Column(3, 1, DT, DT)
    assert uniform.spacings.dtype == np.float64
    assert uniform.spacings is not uniform.spacings
    assert uniform.x.flags.writeable
    assert not uniform.spacings.flags.writeable and not uniform.control_volumes.flags.writeable


def test_t01_subnormal_control_volume_widths():
    ulp = math.ulp(0)
    col = Column.from_grid([0., 3 * ulp, 6 * ulp], DT, DT)
    assert_array_equal(col.control_volumes, [2 * ulp, 3 * ulp, 2 * ulp])


def test_t03_two_fixed_rows_with_subnormal_spacing():
    col = Column.from_grid([0., 1e-310], 1., 1.)
    sp = _species(col, ('dirichlet', 'dirichlet'), (.25, .75), D=1e-310, theta=.5)
    for operator in ('AL', 'AR'):
        assert_array_equal(sp[operator].toarray(), .5 * np.eye(2))
    col.solve(verbose=False)
    assert_array_equal(sp['concentration'][:, -1], [.25, .75])


@pytest.mark.parametrize('w', (1e308, -1e308))
def test_t03_two_fixed_rows_reject_overflowing_face_coefficients(w):
    col = Column.from_grid([0., 1.], 1., 1.)
    with pytest.raises(ValueError, match='Explicit-grid transport face coefficients must be finite'):
        col.add_species('A', theta=1., D=1.5e308, w=w, init_conc=1.,
                        top=Fixed(.25), bottom=Fixed(.75))


@pytest.mark.parametrize(('args', 'depth', 'message'), [
    ((False, 0, 1, 3), -1, 'length must be a positive finite number, got False'),
    ((1, np.inf, 2, 3), -1, 'dx_min must be a positive finite number, got inf'),
    ((1, .1, '0.5', 3), -1, "dx_max must be a positive finite number, got '0.5'"),
    ((1, .1, .5, 0), -1, 'growth must be a positive finite number, got 0'),
    ((1, .5, .1, 3), -1, 'need dx_min <= dx_max <= length, got dx_min=0.5, dx_max=0.1, length=1'),
    ((1, .1, .5, 3), -1, 'growth must be in [1, 2], got 3'),
    ((1, 1e-8, .5, 1.1), True, 'uniform_depth must be a finite real number in [0, length], got True'),
    ((1, .1, .5, 1), 2, 'uniform_depth must be a finite real number in [0, length], got 2'),
    ((1_000_000, 1, 1, 1), 0, 'stretched_grid would create more than 1000000 nodes; increase dx_min, dx_max or growth'),
    ((1., 1e-7, 1e-7, 1.1), 0, 'stretched_grid would create more than 1000000 nodes; increase dx_min, dx_max or growth'),
    ((1.75e308, 8e307, 9e307, 1.15), 0, 'stretched_grid cannot represent these spacings in float64'),
    ((math.ulp(0),) * 3 + (1,), 0, 'stretched_grid cannot represent these spacings in float64'),
])
def test_t01_stretched_grid_errors(args, depth, message):
    _assert_exact_error(ValueError, message, stretched_grid, *args, uniform_depth=depth)


def _geometric_intervals(L, lo, hi, growth, depth):
    if growth == 1 or lo == hi or depth == L:
        return [lo] * math.ceil(L / lo * (1 - 1e-12))
    intervals = [lo] * math.ceil(depth / lo * (1 - 1e-12))
    length = sum(intervals)
    step = lo
    while length < L:
        intervals.append(step)
        length += step
        step = min(hi, step * growth)
    # The interval count at a capped tail uses a guarded covering quotient.
    if len(intervals) > 1 and length - intervals[-1] >= L - 1e-12 * hi:
        intervals.pop()
    return intervals


def test_t01_stretched_grid_recipes():
    plain = stretched_grid(30, .0125, .5, 1.05)
    assert plain.size == 118
    assert plain.flags.writeable and plain.dtype == np.float64
    assert_array_equal(plain, stretched_grid(30, .0125, .5, 1.05, uniform_depth=0.))
    assert _s79().size == 79
    x = _s85()
    assert x.size == 85 and x[41] >= 1.98
    assert_allclose(np.diff(x[:42]), x[1], atol=8 * math.ulp(30), rtol=1e-12)
    assert np.all((.95 <= np.diff(x[x >= 20])) & (np.diff(x[x >= 20]) <= 1))
    assert stretched_grid(.07, .01, .01).size == 8
    assert stretched_grid(.15, .01, .02, 1.5, uniform_depth=.07)[8] < .081
    assert stretched_grid(100, .01, .02, 1.9)[-1] == 100
    assert stretched_grid(999_999, 1, 1).size == 1_000_000
    assert_allclose(stretched_grid(1, .2, .8, uniform_depth=1), np.linspace(0, 1, 6), atol=2e-16)
    assert_allclose(stretched_grid(1, .2, .8, 1), np.linspace(0, 1, 6), atol=2e-16)
    assert stretched_grid(1, .35, .9, 1.2).size == 4


def _check_grid_guarantees(x, L, lo, hi, growth, depth, count, factor):
    slack = 8 * math.ulp(L)
    h = np.diff(x)
    faces = x[:-1] + h / 2
    assert np.all(np.isfinite(x)) and x[0] == 0 and x[-1] == L
    assert np.all(x[:-1] < faces) and np.all(faces < x[1:])
    assert h[0] <= lo * (1 + 1e-12) + slack
    assert np.max(h) <= hi * (1 + 1e-12) + slack
    assert np.all(np.maximum(h[1:], h[:-1]) <= growth * (1 + 1e-12) * np.minimum(h[1:], h[:-1]) + slack)
    assert np.max(np.abs(h[:count] - factor * lo)) <= 1e-12 * factor * lo + slack
    assert x[count] >= factor * depth - slack


def test_t01_stretched_grid_random_sweep():
    rng = np.random.default_rng(108)
    for i in range(250):
        L = 10. ** rng.uniform(-3, 4)
        lo = L * rng.uniform(.002, .22)
        hi = rng.uniform(lo, L)
        growth = 1 + 10. ** rng.uniform(-5, 0)
        depth = float(rng.uniform(0, L)) if i % 2 else 0.
        x = stretched_grid(L, lo, hi, growth, uniform_depth=depth)
        intervals = _geometric_intervals(L, lo, hi, growth, depth)
        assert x.size == len(intervals) + 1
        count = min(x.size - 1, math.ceil(depth / lo * (1 - 1e-12)) + 1)
        _check_grid_guarantees(x, L, lo, hi, growth, depth, count, L / math.fsum(intervals))


def _refinement_grid(n, family):
    if family == 'smooth':
        return np.expm1(1.7 * np.linspace(0, 1, n + 1)) / np.expm1(1.7)
    if family == 'jump':
        split = round(2 * n / 3)
        return np.r_[np.linspace(0, 1 / 3, split, endpoint=False), np.linspace(1 / 3, 1, n - split + 1)]
    h = np.random.default_rng(42).uniform(.7, 1.3, n)
    x = np.r_[0, np.cumsum(h)]
    return x / x[-1]


def _norms(x, error):
    return np.array([np.max(abs(error)), np.sqrt(_volume(x) @ (error * error))])


def _steady_profile(col, kind, phi):
    sp = col.species['A']
    initial = sp['concentration'][:, 0]
    matrix = sp['AL'].toarray() - np.diag(phi)
    rhs = sp['B'] - phi * initial
    for node, name in zip((0, -1), kind):
        if name == 'dirichlet':
            matrix[node, node], rhs[node] = phi[node], phi[node] * initial[node]
    return np.linalg.solve(matrix, rhs)


def _steady_error(n, family, kinds, sign, advection):
    x = _refinement_grid(n, family)
    phi, exact = .65 + .1 * x, np.exp(x)
    q = (sign * .8 + .1 * x) / exact
    D, alpha = 1 / (phi * exact), .1 / (phi * (4 - exact))
    outward = (1 - (q * exact)[0], (q * exact)[-1] - 1)
    available = {'dirichlet': (exact[0], exact[-1]), 'neumann': (-1., 1.),
                 'danckwerts': tuple(-value for value in outward)}
    col = Column.from_grid(x, DT, DT, time_weight=1, advection=advection)
    _species(col, kinds, tuple(available[kind][j] for j, kind in enumerate(kinds)),
             init_conc=exact, theta=phi, D=D, w=q / phi)
    col.add_nonlocal_exchange('A', alpha, c0=4.)
    return _norms(x, _steady_profile(col, kinds, phi) - exact)


@pytest.mark.parametrize(('kinds', 'sign'), [(('dirichlet', 'dirichlet'), 1),
                                            (('danckwerts', 'neumann'), 1),
                                            (('neumann', 'danckwerts'), -1)])
@pytest.mark.parametrize(('family', 'advection'), [('smooth', 'central'), ('jump', 'central'),
                                                 ('random', 'central'), ('smooth', 'upwind')])
def test_t02_steady_spatial_order(kinds, sign, family, advection):
    errors = [_steady_error(n, family, kinds, sign, advection) for n in (16, 32, 64, 128, 256)]
    slopes = np.log2(np.asarray(errors[-3:-1]) / errors[-2:])
    if advection == 'upwind':
        assert np.all((.9 <= slopes) & (slopes <= 1.1)), slopes
    elif family == 'smooth':
        assert np.all((1.9 <= slopes) & (slopes <= 2.1)), slopes
    else:
        assert np.all(slopes >= 1.75), slopes


def _transient_error(n, family, q):
    x = _refinement_grid(n, family)
    phi, D = .8 * np.exp(-x / 2), np.exp(x) / .8
    s = -2 * np.expm1(-x / 2)
    k = np.pi / s[-1]
    end, dt = .02, .00005

    def exact(t):
        result = 1 + .4 * np.exp(q * s / 2 - (k * k + q * q / 4) * t / .8) * np.sin(k * s)
        result[[0, -1]] = 1
        return result

    col = Column.from_grid(x, end, dt)
    _species(col, ('dirichlet', 'dirichlet'), (1., 1.), init_conc=exact(0.), theta=phi, D=D, w=q / phi)
    col.solve(verbose=False)
    return _norms(x, col.species['A']['concentration'][:, -1] - exact(end))


@pytest.mark.parametrize('family', ('smooth', 'jump', 'random'))
@pytest.mark.parametrize('q', (0., .8))
def test_t02_transient_spatial_order(family, q):
    errors = [_transient_error(n, family, q) for n in (16, 32, 64, 128)]
    slopes = np.log2(np.asarray(errors[-3:-1]) / errors[-2:])
    if family == 'smooth':
        assert np.all((1.9 <= slopes) & (slopes <= 2.1)), slopes
    else:
        assert np.all(slopes >= 1.75), slopes


def test_t02_linear_pure_diffusion():
    col = Column.from_grid(IRREGULAR, 4 * DT, DT)
    _species(col, ('dirichlet', 'dirichlet'), (1., 2.), init_conc=1 + col.x)
    col.solve(verbose=False)
    assert np.max(abs(col.species['A']['concentration'] - (1 + col.x[:, None]))) <= 1e-12


def _conductance(phi, D):
    # Two equal-length resistances in series, with capacity included.
    k = phi * np.broadcast_to(D, phi.shape)
    return 2 / (1 / k[:-1] + 1 / k[1:])


def _donor_mask(q, G, kinds, scheme):
    if scheme == 'central':
        return np.zeros(G.size, dtype=bool)
    if scheme == 'upwind':
        return np.ones(G.size, dtype=bool)
    limit = desolver._PECLET_LIMIT
    mask = (q[1:] > limit * G) | (-q[:-1] > limit * G)
    sign = {'dirichlet': 0, 'neumann': 1, 'danckwerts': -1}
    mask[0] |= sign[kinds[0]] * q[0] > limit * G[0]
    mask[-1] |= -sign[kinds[1]] * q[-1] > limit * G[-1]
    return mask


def _oracle_face_matrix(x, phi, D, w, kinds, scheme):
    q = phi * w
    G = _conductance(phi, D) / np.diff(x)
    beta = _donor_mask(q, G, kinds, scheme)
    left = G + np.where(beta, np.maximum(q[:-1], 0), q[:-1] / 2)
    right = -G + np.where(beta, np.minimum(q[1:], 0), q[1:] / 2)
    faces = np.zeros((x.size + 1, x.size))
    for j, (a, b) in enumerate(zip(left, right), start=1):
        faces[j, j - 1:j + 1] = (a, b)
    if kinds[0] == 'neumann':
        faces[0, 0] = q[0]
    if kinds[1] == 'neumann':
        faces[-1, -1] = q[-1]
    return faces[:-1] - faces[1:]


def _dense_window(x, phi, D, w, kinds, scheme, lam, alpha, reference, initial, start, end):
    V = _volume(x)
    X = phi * alpha
    matrix = _oracle_face_matrix(x, phi, D, w, kinds, scheme) - np.diag(V * X)
    mass = np.diag(V * phi)
    AL, AR = mass - lam * DT * matrix, mass + (1 - lam) * DT * matrix
    C0 = initial.copy()
    forcing = V * X * reference
    for j, node in enumerate((0, -1)):
        if kinds[j] == 'dirichlet':
            C0[node] = start[j]
            AL[node] = AR[node] = mass[node]
            forcing[node] = V[node] * phi[node] * (end[j] - start[j]) / DT
        else:
            forcing[node] += (1 - lam) * start[j] + lam * end[j]
    return AL / V[:, None], AR / V[:, None], (AR @ C0 + DT * forcing) / V


@pytest.mark.parametrize('x', (np.array([0., .8]), IRREGULAR), ids=('two', 'irregular'))
@pytest.mark.parametrize('kind_ids', tuple(product(range(3), repeat=2)))
@pytest.mark.parametrize('alias', (False, True))
@pytest.mark.parametrize('scheme', SCHEMES)
@pytest.mark.parametrize('lam', LAMBDAS)
@pytest.mark.parametrize('sign', (-1, 1))
@pytest.mark.parametrize('array_D', (False, True))
def test_t03_independent_dense_amount_oracle(x, kind_ids, alias, scheme, lam, sign, array_D):
    kinds = tuple(KINDS[i] for i in kind_ids)
    names = tuple((ALIASES if alias else KINDS)[i] for i in kind_ids)
    theta, D = .72 + .1 * x, (.21 + .07 * x if array_D else .21)
    w, initial = sign * (1.1 + .3 * x), 1.4 - .2 * x
    start = (.8, .2)
    col = Column.from_grid(x, DT, DT, time_weight=lam, advection=scheme)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always', TransportStabilityWarning)
        sp = _species(col, names, start, D=D, w=w, theta=theta, density=2.5, phase='solid',
                      init_conc=initial)
        # Exchange is aqueous-only. Test it on the density-one arm in T5.
        AL, AR, rhs = _dense_window(x, 2.5 * theta, D, w, kinds, scheme, lam, 0., 0.,
                                    initial, start, start)
        _assert_window(sp, AL, AR, rhs)
        assert_allclose(col._apply_legacy_boundary_update(sp, initial.copy(), True, 0, 0., 0.)[1],
                        rhs, atol=3e-15, rtol=3e-15)
        col.solve(verbose=False)
    assert_allclose(sp['concentration'][:, -1], np.linalg.solve(AL, rhs), atol=3e-15, rtol=3e-15)


def _assert_window(sp, AL, AR, rhs):
    assert_allclose(sp['AL'].toarray(), AL, atol=3e-15, rtol=3e-15)
    assert_allclose(sp['AR'].toarray(), AR, atol=3e-15, rtol=3e-15)
    assert_allclose(sp['B'], rhs, atol=3e-15, rtol=3e-15)


def test_t03_time_weighted_rhs_with_exchange():
    x = IRREGULAR
    col = Column.from_grid(x, DT, DT, time_weight=.75, advection='auto')
    initial, theta = 1.2 - .3 * x, .7 + .05 * x
    start, end = (.8, .1), (1.1, .2)
    sp = _species(col, values=start, theta=theta, init_conc=initial)
    alpha = 2 * np.exp(-x)
    col.add_nonlocal_exchange('A', alpha, c0='top')
    sp['_bc_end'] = end
    ref = .25 * start[0] + .75 * end[0]
    alpha[0] = 0.
    AL, AR, rhs = _dense_window(x, theta, .35, 0., ('dirichlet', 'neumann'), 'auto', .75,
                               alpha, ref, initial, start, end)
    _, actual = col._apply_legacy_boundary_update(sp, initial.copy(), True, 0, 0., 0.)
    assert_allclose(actual, rhs, atol=3e-15, rtol=3e-15)
    assert_allclose(sp['AL'].toarray(), AL, atol=3e-15, rtol=3e-15)
    assert_allclose(sp['AR'].toarray(), AR, atol=3e-15, rtol=3e-15)


def test_t03_nonfinite_boundary_forcing_preserves_rhs_buffer():
    col = Column.from_grid(IRREGULAR, DT, DT)
    sp = _species(col, ('neumann', 'neumann'), (0., 0.))
    before = sp['_rhs_buffer'].copy()
    # Use a wider window to overflow only the forcing.
    col.dt = 1.
    sp['bc_top_value'] = np.finfo(float).max
    _assert_exact_error(ValueError, 'Explicit-grid boundary forcing must be finite',
                        col._build_transport_rhs, 'A')
    assert_array_equal(sp['_rhs_buffer'], before)


def test_t03_overflowing_rhs_preserves_rhs_buffer():
    col = Column.from_grid([0., 1.], .5, .5)
    sp = _species(col, ('neumann', 'neumann'), (0., 0.), D=.01, theta=1., init_conc=1e308)
    before = sp['_rhs_buffer'].copy()
    # The matvec and the new forcing are each finite. Their sum overflows.
    sp['bc_top_value'] = 1e308
    _assert_exact_error(FloatingPointError, 'Explicit-grid transport right-hand side must be finite',
                        col._build_transport_rhs, 'A')
    assert_array_equal(sp['_rhs_buffer'], before)


@pytest.mark.parametrize(('initial', 'top', 'drift', 'error', 'message'), (
    ([1., np.nan, 1.], Flux(0.), False, FloatingPointError, 'transport right-hand side must be finite'),
    (1., Flux(1e308), False, ValueError, 'boundary forcing must be finite'),
    (1., TotalFlux(1e308), False, ValueError, 'boundary forcing must be finite'),
    (1., Fixed(1e308), False, ValueError, 'boundary forcing must be finite'),
    (1., Flux(0.), True, ValueError, "Species 'Y'.*species of one phase share theta"),
), ids=('nan', 'flux', 'total-flux', 'fixed', 'phase-drift'))
def test_t03_failed_species_registration_is_atomic(initial, top, drift, error, message):
    col = Column.from_grid([0., .1, 1.], 1., .5, time_weight=1.)
    col.add_species('X', theta=.5, init_conc=2., phase='solid', density=2., D=.01,
                    top=Flux(0.), bottom=Flux(0.))
    col.add_species('Y', theta=.5, init_conc=3., phase='solid', mobile=False)
    col.add_rate('R', '0', per='X')
    col.dcdt['Y'] = 'R'
    col.effective_dcdt()
    entry = col.species['X']
    assert col._phase_bindings
    bindings = {name: values.copy() for name, values in col._phase_bindings.items()}
    material = col._last_phase_material
    density = entry['density']
    # A refresh would change the existing conversion factor after a material edit.
    entry['density'] = density * 1.5
    if drift:
        col.species['Y']['theta'][0] = .4
    history = {key: entry[key].copy() for key in ('theta', 'density', 'concentration', 'B')}
    profiles = {name: values.copy() for name, values in col.profiles.items()}
    dcdt = dict(col.dcdt)
    prior_attributes = set(vars(col))
    kwargs = dict(theta=2., D=.01, bottom=Flux(0.))
    with pytest.raises(error, match=message):
        col.add_species('Z', init_conc=initial, top=top, **kwargs)

    assert tuple(col.species) == ('X', 'Y')
    assert col.dcdt == dcdt
    assert set(vars(col)) == prior_attributes
    assert col._last_phase_material == material
    _bytes_equal(col._phase_bindings, bindings)
    _bytes_equal(col.profiles, profiles)
    _bytes_equal({key: col.species['X'][key] for key in history}, history)
    assert_array_equal(col.species['Y']['theta'], [.4 if drift else .5, .5, .5])

    entry['density'] = density
    col.species['Y']['theta'][:] = .5
    col.add_species('Z', init_conc=1., top=Flux(0.), **kwargs)
    col.solve(verbose=False)
    assert_allclose(col.profiles['Z'], 1.)
    assert_allclose(col.profiles['X'], 2.)
    assert_allclose(col.profiles['Y'], 3.)


def _run_closure(col, D, w, kinds, irrigation):
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always', TransportStabilityWarning)
        _species(col, kinds, (.7, .05), D=D, w=w, theta=.8,
                 init_conc=np.random.default_rng(3).uniform(.2, 1., col.N))
        if irrigation:
            alpha = irrigation * np.exp(-col.x / (col.length / 7.5))
            col.add_nonlocal_exchange('A', alpha, c0='top' if kinds[0] == 'dirichlet' else .3)
        col.solve(verbose=False)
    return float(np.max(col.mass_balance()['A'].relative_residual))


@pytest.mark.parametrize('fo', (1, 100, 600, 1e3, 2e3, 5e3, 1e4, 2e4))
@pytest.mark.parametrize('mls', (False, True))
def test_t04_closure_as_diffusion_increases(fo, mls):
    x, dt, w, irrigation = (_s79(), 1 / 365, .1, 7.2) if mls else (
        stretched_grid(1, .01, .25, 1.15), .01, 3., 2.)
    dx = .1 if mls else .01
    if mls:
        limit = 1e-12 if fo <= 600 else 5e-12
    else:
        limit = np.interp(fo, [1, 100, 101, 600, 601, 2e4],
                          [1e-13, 1e-13, 1e-12, 1e-12, 2e-11, 2e-11])
    explicit, uniform = [], []
    for kinds, lam, scheme, alpha in product(PAIRS, (.5, 1.), ('central', 'auto'), (0., irrigation)):
        kw = dict(tend=20 * dt, dt=dt, time_weight=lam, advection=scheme, negative_policy='allow')
        col = Column.from_grid(x, **kw)
        base = Column(float(x[-1]), dx, **kw)
        residual = _run_closure(col, fo * min(np.diff(x))**2 / dt, w, kinds, alpha)
        if mls and lam == 1. and alpha and kinds in (('dirichlet', 'neumann'), ('danckwerts', 'neumann')):
            assert residual <= 1e-12
        explicit.append(residual)
        uniform.append(_run_closure(base, fo * dx**2 / dt, w, kinds, alpha))
    assert max(explicit) <= limit
    assert max(explicit) <= max(uniform)


@pytest.mark.parametrize('x', ([0., 1.], [0., .1, 1.]))
def test_t04_small_grids_close(x):
    col = Column.from_grid(x, 20 * DT, DT, time_weight=1)
    assert _run_closure(col, 1., .2, ('dirichlet', 'neumann'), 2.) <= 1e-13


def _check_stored_flux(col, report, name):
    stored = col.boundary_flux(name, -1)
    for field in ('top_flux', 'top_advective', 'bottom_flux', 'bottom_advective'):
        assert np.float64(getattr(stored, field)).tobytes() == np.float64(getattr(report, field)[name]).tobytes()


def _check_transport_step(col, report, name, opening, before, weights, rtol):
    after = col.state[name]
    start, end = report.inventory_start[name], report.inventory_end[name]
    tolerance = 32 * np.finfo(float).eps
    assert col.inventory(name, -1) == weights @ col.species[name]['concentration'][:, -1]
    assert abs(start - before) <= tolerance * sum(abs(weights * opening))
    assert abs(end - col.inventory(name, -1)) <= tolerance * sum(abs(weights * after))
    fluxes = (report.top_flux[name], report.bottom_flux[name], report.nonlocal_[name])
    assert abs(end - start + sum(fluxes)) <= rtol * max(abs(start), abs(end), sum(map(abs, fluxes)))
    _check_stored_flux(col, report, name)
    assert col.nonlocal_exchange(name, -1) == fluxes[-1]


@pytest.mark.parametrize('lam', LAMBDAS)
@pytest.mark.parametrize('nodes', ([0., .8], IRREGULAR, _s85()), ids=('two', 'irregular', 'mls'))
@pytest.mark.parametrize('positional', (False, True))
def test_t05_streaming_irrigation(lam, nodes, positional):
    x = np.asarray(nodes)
    phi, alpha = .72 + .08 * x / x[-1], 1 + .2 * np.exp(-x)
    extra = {} if positional else {'porosity': lambda nodes: .72 + .08 * nodes / x[-1]}
    col = Column.from_grid(x, .25, DT, streaming=True, time_weight=lam,
                           advection='auto', negative_policy='raise', **extra)
    if positional:
        col.add_species(phi, 'A', .02, 1 + x / x[-1], 1., 'dirichlet', .01, 'flux', phase='aqueous')
        col.add_species(1 - phi, 'OM', .03, 1., .01, 'total_flux', 0., 'flux', phase='solid', density=1.)
    else:
        col.add_species('A', D=.02, init_conc=1 + x / x[-1], top=Fixed(1), bottom=Flux(.01), phase='aqueous')
        col.add_species('OM', D=.03, init_conc=1., top=TotalFlux(.01), bottom=Flux(0), phase='solid', density=2.5)
    col.add_species(1, 'sink', init_conc=-.1, mobile=False, negative_policy='allow')
    col.add_nonlocal_exchange('A', alpha, c0='top')
    weights = {'A': _volume(x) * phi, 'OM': _volume(x) * ((1 - phi) * (1. if positional else 2.5)),
               'sink': _volume(x)}
    _run_irrigation(col, weights, alpha, lam)


def _run_irrigation(col, weights, alpha, lam):
    for step, width in enumerate((DT, DT / 2, DT, DT / 4)):
        start = col.current_time
        c0_start, c0_end = 1 + start, 1 + start + width
        col.set_boundary('A', top=Fixed(lambda t: 1 + t))
        col.update_diffusion('A', .02 + (.01 + step * .001) * col.x / col.length)
        opening = {name: col.state[name].copy() for name in weights}
        before = {name: col.inventory(name, -1) for name in weights}
        report = col.step(width)
        for name, w in weights.items():
            _check_transport_step(col, report, name, opening[name], before[name], w, 1e-13)
        mean = (1 - lam) * opening['A'] + lam * col.state['A']
        reference = (1 - lam) * c0_start + lam * c0_end
        expected = width * ((weights['A'] * alpha)[1:] @ (mean[1:] - reference))
        assert_allclose(report.nonlocal_['A'], expected, rtol=1e-12, atol=1e-15)
        assert np.all(col.state['sink'] < 0)


@pytest.mark.parametrize('kind', ('flux', 'total_flux'))
@pytest.mark.parametrize('at_top', (True, False))
@pytest.mark.parametrize('w', (-.12, 0., .12))
def test_t06_prescribed_inward_flux_signs(kind, at_top, w):
    col = Column.from_grid(IRREGULAR, DT, DT, streaming=True, time_weight=1, advection='auto')
    x = col.x
    live = (kind, .08) if at_top or kind == 'flux' else (kind, 0.)
    sides = (live, ('total_flux', 0.)) if at_top else (('total_flux', 0.), live)
    theta = .7 + .05 * x
    _species(col, tuple(side[0] for side in sides), tuple(side[1] for side in sides),
             D=.17 * (1 + x), theta=theta, w=w)
    report = col.step(DT)
    end, sign, name = (0, -1, 'top') if at_top else (-1, 1, 'bottom')
    adv = sign * DT * theta[end] * w * col.state['A'][end]
    assert_allclose(getattr(report, f'{name}_advective')['A'], adv, atol=1e-12, rtol=0)
    expected = -DT * live[1] + (adv if kind == 'flux' else 0.)
    assert_allclose(getattr(report, f'{name}_flux')['A'], expected, atol=1e-12, rtol=0)
    assert_allclose(report.inventory_end['A'] - report.inventory_start['A'], -expected, atol=1e-12, rtol=0)
    _check_stored_flux(col, report, 'A')


def test_t06_timed_active_fluxes_with_dynamic_exchange_reference():
    lam, theta, velocity, alpha = .75, .7, .12, .5
    col = Column.from_grid(IRREGULAR, 3 * DT, DT, streaming=True, time_weight=lam)
    col.add_species('A', D=.17, theta=theta, w=velocity, init_conc=1.,
                    top=Flux(lambda t: .1 + t), bottom=TotalFlux(lambda t: .03 + 2 * t))
    col.add_nonlocal_exchange('A', alpha, c0=lambda t: .5 + 3 * t)
    for width in (DT, DT / 2):
        weighted_time = col.current_time + lam * width
        opening = col.state['A'].copy()
        report = col.step(width)
        mean = (1 - lam) * opening + lam * col.state['A']
        expected_top = -width * (.1 + weighted_time + theta * velocity * mean[0])
        expected_bottom = -width * (.03 + 2 * weighted_time)
        expected_exchange = width * alpha * theta * (_volume(col.x) @ (mean - (.5 + 3 * weighted_time)))
        assert_allclose([report.top_flux['A'], report.bottom_flux['A'], report.nonlocal_['A']],
                        [expected_top, expected_bottom, expected_exchange], rtol=1e-13, atol=0.)
    assert col.mass_balance().closes()


def _fixed_budget(col, before, theta, D, width, report):
    after = col.state['A']
    m = _volume(col.x) * theta
    g = _conductance(theta, D) / np.diff(col.x)
    face_flux = g * (after[:-1] - after[1:])
    expected = (m[0] * (before[0] - after[0]) - width * face_flux[0],
                m[-1] * (before[-1] - after[-1]) + width * face_flux[-1])
    assert_allclose((report.top_flux['A'], report.bottom_flux['A']), expected, rtol=1e-10, atol=1e-15)
    _check_stored_flux(col, report, 'A')
    return expected


@pytest.mark.parametrize('x', ([0., 1.], IRREGULAR))
def test_t06_half_cell_cold_and_warm_repins(x):
    theta, D = .6 + .2 * np.asarray(x), 1e-12
    col = Column.from_grid(x, 3 * DT, DT, streaming=True, time_weight=1, advection='auto')
    _species(col, ('dirichlet', 'dirichlet'), (.3, .7), D=D, theta=theta, init_conc=.4)
    opening = col.state['A'].copy()
    col.set_boundary('A', top=.5, bottom=.6)
    col.set_state({'A': opening.copy()})
    cold = col.step(DT)
    top, bottom = _fixed_budget(col, opening, theta, D, DT, cold)
    assert top < 0 < bottom
    assert_allclose(cold.top_flux['A'], -_volume(col.x)[0] * theta[0] * .2, rtol=1e-10)
    opening = col.state['A'].copy()
    col.set_boundary('A', top=.6, bottom=.4)
    warm = col.step(DT)
    _fixed_budget(col, opening, theta, D, DT, warm)
    opening = col.state['A'].copy()
    col.set_boundary('A', top=Fixed(lambda t: .6 + t), bottom=Fixed(lambda t: .4 - t))
    timed = col.step(DT)
    _fixed_budget(col, opening, theta, D, DT, timed)


def test_t06_history_bottom_repin_uses_bottom_half_cell():
    col = Column.from_grid(IRREGULAR, DT, DT, time_weight=1)
    theta, D = .6 + .2 * col.x, 1e-12
    _species(col, ('dirichlet', 'dirichlet'), (.3, .7), D=D, theta=theta, init_conc=.4)
    col.change_boundary_conditions('A', 1, .3, 'dirichlet', .4, 'dirichlet')
    col.integrate_one_timestep(1)
    before, after = col.species['A']['concentration'].T
    G = _conductance(theta, D)[-1] / col.spacings[-1]
    expected = col.control_volumes[-1] * theta[-1] * (before[-1] - after[-1])
    expected += DT * G * (after[-2] - after[-1])
    assert expected > 0
    assert_allclose(col.boundary_flux('A', -1).bottom_flux, expected, rtol=1e-12)


def test_t06_solid_deposition_and_diffusion_into_top():
    col = Column.from_grid(IRREGULAR, DT, DT, streaming=True, time_weight=1, advection='auto')
    _species(col, ('dirichlet', 'total_flux'), (1., 0.), init_conc=.1)
    col.add_species(.3, 'OM', .2, 1., .4, 'total_flux', 0., 'total_flux', phase='solid', density=2.5, w=.1)
    report = col.step(DT)
    assert report.top_flux['A'] < 0
    assert report.top_flux['OM'] == pytest.approx(-.4 * DT, abs=1e-12)
    assert report.top_advective['OM'] < 0
    _check_stored_flux(col, report, 'OM')
    _check_stored_flux(col, report, 'A')


def _mask(col, name):
    sp = col.species[name]
    beta = col._explicit_transport_stencil(sp, sp['D'], col.dt, col._capacity(sp), col._bc_kinds(sp))[2]
    return np.zeros(col.N - 1, dtype=bool) if beta is None else beta


@pytest.mark.parametrize(('at_top', 'kind', 'sign'), [(True, 'neumann', 1), (False, 'neumann', -1),
                                                     (True, 'danckwerts', -1), (False, 'danckwerts', 1)])
@pytest.mark.parametrize('scale', (1 - 1e-8, 1., 1 + 1e-8))
def test_t07_boundary_only_auto_cutoff(at_top, kind, sign, scale):
    x = [0., .5, .625, .75] if at_top else [0., .125, .25, .75]
    node = 0 if at_top else -1
    w = np.zeros(4)
    w[node] = sign * desolver._PECLET_LIMIT * scale / .5
    kinds = (kind, 'dirichlet') if at_top else ('dirichlet', kind)
    col = Column.from_grid(x, DT, DT, advection='auto', units={'length': 'cm', 'time': 'yr'})
    _species(col, kinds, (0., .1) if at_top else (.1, 0.), theta=1., D=1., w=w)
    mask = _mask(col, 'A')
    assert np.count_nonzero(mask) == int(scale > 1)
    assert bool(mask[node]) is (scale > 1)
    checked = col.check()
    assert checked.spacing_range == (.125, .5) and checked.dx is None
    assert 'spacing = 0.125 to 0.5 cm' in str(checked)
    assert 'spacing: no limit' in str(checked)
    items = {item.quantity: item for item in checked.items}
    assert items['peclet'].value == pytest.approx(desolver._PECLET_LIMIT * scale)
    assert items['peclet'].dx_max == pytest.approx(2 / abs(w[node]))
    assert items['courant'].value == pytest.approx(DT * abs(w[node]) / .5)
    assert items['diffusion_number'].value == pytest.approx(DT / .125**2)
    assert items['stretch_ratio'].value == 4
    assert items['stretch_ratio'].species is None and not items['stretch_ratio'].ok
    assert checked.ok


def test_t07_spacing_cap_ignores_signed_zero():
    x = [0., .125, .25, .375, .625, 1.]
    w = np.array([0., 0., -0., 0., 12., 0.])
    col = Column.from_grid(x, DT, DT, advection='auto')
    sp = _species(col, ('dirichlet', 'dirichlet'), (.25, .75), theta=1., D=1., w=w)
    rates = _column_transport.face_rates(col._grid, col._capacity(sp), 1., w, col._bc_kinds(sp), DT)
    assert not np.signbit(rates.adverse).any()
    signed_rates = replace(rates, adverse=np.array([-0., 0., 0., 12., 0.]))
    assert_array_equal(_column_transport.spacing_caps(signed_rates), [np.inf] * 3 + [1 / 6, np.inf])
    item, = (i for i in col.check().items if i.quantity == 'peclet')
    assert item.dx_max == pytest.approx(1 / 6)


def test_t07_peclet_canonicalizes_signed_zero():
    col = Column.from_grid([0., 1.], DT, DT)
    _species(col, ('neumann', 'neumann'), (0., 0.), w=[0., -0.])
    report = col.check()
    item, = (i for i in report.items if i.quantity == 'peclet')
    assert item.value == 0. and not np.signbit(item.value)
    assert re.search(r'^A\s+cell Peclet\s+0\s', str(report), re.MULTILINE)


@pytest.mark.parametrize('gas_D', ('molecular', 'bioturbation'))
def test_t07_storefjorden_gas_mask(gas_D):
    from tests.fixtures import storefjorden141 as sf

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', TransportStabilityWarning)
        col = sf.build(x=_s85(), gas_D=gas_D)
        sp = col.species['CH4g']
        phi, D, w = col._capacity(sp), sp['D'], sp['w']
        *_, diag, _ = col._explicit_transport_stencil(sp, D, col.dt, phi, col._bc_kinds(sp))
        assert not diag.loses_positivity
        active = _mask(col, 'CH4g')
        for day in range(2):
            sf.begin_day(col, day)
            report = col.step(sf.DT)
            assert abs(report.bottom_flux['CH4g']) < 1e-14
    assert not [item for item in caught if issubclass(item.category, TransportStabilityWarning)]
    G = _conductance(phi, D) / np.diff(col.x)
    kinds = ('dirichlet', 'danckwerts')
    expected = _donor_mask(phi * w, G, kinds, 'auto')
    assert_array_equal(active, expected)
    items = {i.quantity: i for i in col.check().items if i.species == 'CH4g'}
    assert items['courant'].kind == items['peclet'].kind == 'accuracy'
    assert not items['courant'].ok
    if gas_D == 'molecular':
        assert not expected.any() and items['peclet'].ok
    else:
        assert np.count_nonzero(expected) == 30
        assert col.x[np.flatnonzero(expected)[0]] == pytest.approx(3.91, abs=.02)
        assert not items['peclet'].ok
        _check_gas_central_warning(col.x, phi, w, D)


@pytest.mark.parametrize('upper', (False, True), ids=('lower', 'upper'))
@pytest.mark.parametrize('factor', (.5, 1.5), ids=('below-tol', 'above-tol'))
def test_t07_explicit_diagnostics_use_target_row(upper, factor):
    x = [0., .9, 1.] if upper else [0., .1, 1.]
    G = 1 / min(np.diff(x))
    lam = .75
    pe = 2 * (1 + factor * 1e-12 / lam)
    w = [0., -4 * G, pe * G] if upper else [-pe * G, 4 * G, 0.]
    col = Column.from_grid(x, DT, DT, time_weight=lam)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', TransportStabilityWarning)
        sp = _species(col, ('dirichlet', 'dirichlet'), (.25, .75), theta=1., D=1., w=np.array(w))
    *_, diag, _ = col._explicit_transport_stencil(sp, 1., DT, np.ones(3), col._bc_kinds(sp))
    assert diag.loses_positivity is (factor > 1.)
    # Pe=4 targets a fixed row. The interior AR diagonal only sees diffusion.
    assert diag.peclet == pytest.approx(pe, rel=0., abs=2e-15)
    assert diag.fourier == pytest.approx((1 - lam) * DT * sum(1 / np.diff(x)) / .5)


def test_t07_fourier_includes_exchange_at_nonunit_capacity():
    x = [0., .125, 1.]
    lam, D, alpha = .75, .25, 3.
    col = Column.from_grid(x, DT, DT, time_weight=lam)
    sp = _species(col, ('dirichlet', 'dirichlet'), (.25, .75), theta=.5, D=D)
    col.add_nonlocal_exchange('A', alpha, c0=0.)
    *_, diag, _ = col._explicit_transport_stencil(sp, D, DT, col._capacity(sp), col._bc_kinds(sp))
    # The only active row has volume 0.5. Both diffusion and exchange scale with theta.
    expected = (1 - lam) * DT * (D * sum(1 / np.diff(x)) / .5 + alpha)
    assert diag.fourier == pytest.approx(expected)


def _check_gas_central_warning(x, phi, w, D):
    q = phi * w
    K = _conductance(phi, D)
    h = np.diff(x)
    adverse = np.maximum(0., -q[:-1])
    adverse[-1] = max(adverse[-1], -q[-1])
    j = np.argmax(adverse / (K / h))
    cap = 2 * K[j] / adverse[j]
    expected = (f" Suggested spacing <= {cap:.4g} near x = {x[j] + h[j] / 2:.4g} "
                f"(current spacing = {h[j]:.4g}), or advection='auto'.")
    col = Column.from_grid(x, 1 / 365, 1 / 365, time_weight=1)
    with pytest.warns(TransportStabilityWarning, match=re.escape(expected)):
        _species(col, ('dirichlet', 'danckwerts'), (0., 0.), D=D, theta=phi, w=w)
    item, = (i for i in col.check().failed() if i.quantity == 'peclet')
    assert item.kind == 'stability' and not col.check().ok


def test_t07_instability_error_uses_spacing(monkeypatch):
    col = Column.from_grid([0., .1, 1.], DT, DT, units={'length': 'cm'})
    with pytest.warns(TransportStabilityWarning):
        _species(col, ('neumann', 'neumann'), (0., 0.), D=1., theta=1., w=10.)
    assert 'spacing <= 0.2 cm' in col.check().summary()

    def fail(i, first):
        raise FloatingPointError('injected during transport')

    monkeypatch.setattr(col, '_operators', fail)
    with pytest.raises(NumericalInstabilityError, match=r'Adjust dt and spacing manually; '
                                                        r'check\(\) suggests spacing <= 0\.2 cm'):
        col.solve(verbose=False)


@pytest.mark.parametrize('explicit', (False, True))
def test_t07_instability_fallback_uses_grid_label(monkeypatch, explicit):
    col = (Column.from_grid([0., .1, 1.], DT, DT, streaming=True) if explicit
           else Column(1., .1, DT, DT, streaming=True))
    _species(col)

    def fail(*args, **kwargs):
        raise FloatingPointError('injected during transport')

    monkeypatch.setattr(col, '_operators', fail)
    monkeypatch.setattr(col, 'check', fail)
    label = 'spacing' if explicit else 'dx'
    with pytest.raises(NumericalInstabilityError, match=rf'Adjust dt and {label} manually\.$'):
        col.step(DT)


def _bytes_equal(actual, expected):
    if isinstance(expected, (np.ndarray, np.number, float)):
        assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()
    elif hasattr(expected, 'keys'):
        assert actual.keys() == expected.keys()
        for key in expected:
            _bytes_equal(actual[key], expected[key])
    elif hasattr(expected, '__dataclass_fields__'):
        assert type(actual) is type(expected)
        for field in fields(expected):
            _bytes_equal(getattr(actual, field.name), getattr(expected, field.name))
    else:
        assert actual == expected


def test_t08_reconfigured_history_operator_matches_fresh():
    def model():
        return Column.from_grid(IRREGULAR, 4 * DT, DT, advection='auto', time_weight=.75)

    changed, fresh = model(), model()
    D = .2 + .3 * IRREGULAR
    _species(changed)
    changed.update_diffusion('A', D)
    changed.change_boundary_conditions('A', 0, .8, 'dirichlet', .02, 'total_flux')
    changed.add_nonlocal_exchange('A', .2)
    _species(fresh, ('dirichlet', 'total_flux'), (.8, .02), D=D)
    for col in (changed, fresh):
        col.add_nonlocal_exchange('A', 2 * np.exp(-col.x), c0='top')
        col.solve(verbose=False)
    for quantity in ('AL', 'AR'):
        _bytes_equal(changed.species['A'][quantity].toarray(), fresh.species['A'][quantity].toarray())
    _bytes_equal(changed.species['A']['concentration'], fresh.species['A']['concentration'])
    _bytes_equal(changed.boundary_flux('A'), fresh.boundary_flux('A'))
    _bytes_equal(changed.nonlocal_exchange('A'), fresh.nonlocal_exchange('A'))


def test_t08_factors_are_keyed_by_width_and_changed_species():
    col = Column.from_grid(IRREGULAR, DT, DT, streaming=True)
    for name in ('A', 'B'):
        col.add_species(name, theta=.7, D=.2, init_conc=1., top=Fixed(1), bottom=TotalFlux(0))
    col.step(DT)
    sp, other = (col.species[n] for n in ('A', 'B'))
    first, unchanged = sp['AL_lu'], other['AL_lu']
    col.update_diffusion('A', .2 + col.x)
    col.step(DT)
    second = sp['AL_lu']
    assert second is not first and other['AL_lu'] is unchanged
    col.step(DT / 2)
    assert sp['AL_lu'] is not second
    col.step(DT)
    assert sp['AL_lu'] is second and other['AL_lu'] is unchanged


def _checkpoint_model(x=None, length=1.):
    if x is None:
        col = Column(length, length / 4, DT, DT, streaming=True, ode_method='rk4')
    else:
        col = Column.from_grid(x, DT, DT, streaming=True, ode_method='rk4')
    _species(col)
    col.constants['k'] = .02
    col.dcdt['A'] = '-k*A'
    return col


def _forced_step(col, day, dt):
    col.set_constants(k=.02 + day / 64)
    col.update_diffusion('A', .25 + col.x * (day / 64))
    col.set_boundary('A', top=.9 + day / 64)
    return col.step(dt)


@pytest.mark.parametrize('explicit', (False, True))
@pytest.mark.parametrize('warm', (False, True))
def test_t09_same_grid_replay(explicit, warm):
    col = _checkpoint_model(IRREGULAR if explicit else None)
    if warm:
        _forced_step(col, 1, DT)
    saved = col.get_state()
    assert saved.schema[:2] == (3, Column)
    route = 'explicit' if explicit else 'uniform'
    assert saved.schema[-1] == (route, col.x.dtype.str, col.x.shape, col.x.tobytes(), col.dx)
    report = _forced_step(col, 2, DT / 2)
    profiles = {name: v.copy() for name, v in col.state.items()}
    col.set_state(saved)
    _bytes_equal(_forced_step(col, 2, DT / 2), report)
    _bytes_equal(col.state, profiles)


def _assert_checkpoint_rejected(col, state, message):
    before = pickle.dumps(col.get_state())
    _assert_exact_error(ValueError, message, col.set_state, state)
    assert pickle.dumps(col.get_state()) == before


def test_t09_grid_and_route_mismatches():
    x = np.linspace(0, 1, 5)
    explicit, uniform = _checkpoint_model(x), _checkpoint_model()
    explicit.step(DT)
    uniform.step(DT)
    altered = x.copy()
    altered[2] += .02
    pairs = ((explicit, _checkpoint_model(altered)), (uniform, explicit),
             (explicit, uniform), (uniform, _checkpoint_model(length=2)))
    for source, target in pairs:
        _assert_checkpoint_rejected(target, source.get_state(), 'state does not match this streaming model')


@pytest.mark.parametrize('explicit', (False, True))
def test_t09_frozen_v2_checkpoint_and_fabricated_version(explicit):
    col = _checkpoint_model(np.linspace(0, 1, 5) if explicit else None)
    col.step(DT)
    saved = col.get_state()
    legacy = pickle.loads((FIXTURES / 'column_state_v4_22_1.pkl').read_bytes())
    assert len(legacy.schema) == 6 and legacy.schema[:2] == (2, Column) and legacy.step_index == 1
    fabricated = replace(saved, schema=(2, *saved.schema[1:-1]))
    message = ("state was saved with streaming checkpoint schema 2 by another porousmedialab version; "
               "this Column uses schema 3. Checkpoints do not migrate between versions: "
               "re-create the state by re-running the model (spin-up) with this version")
    for previous in (legacy, fabricated):
        _assert_checkpoint_rejected(col, previous, message)
    malformed = replace(saved, schema=(2,))
    _assert_checkpoint_rejected(col, malformed, 'state does not match this streaming model')


def test_t09_batch_keeps_schema_two():
    model = Batch(DT, DT, streaming=True)
    model.add_species('A', 1.)
    saved = model.get_state()
    assert saved.schema[:2] == (2, Batch)
    first = model.step(DT)
    model.set_state(saved)
    _bytes_equal(model.step(DT), first)


def test_t09_version_error_uses_receiving_schema(monkeypatch):
    col = _checkpoint_model(IRREGULAR)
    saved = col.get_state()
    monkeypatch.setattr(col, '_stream_schema', lambda: (4, *saved.schema[1:]))
    _assert_checkpoint_rejected(
        col, saved, 'state was saved with streaming checkpoint schema 3 by another porousmedialab version; '
        'this Column uses schema 4. Checkpoints do not migrate between versions: '
        're-create the state by re-running the model (spin-up) with this version')


def test_t09_mapping_import_owns_nodes_and_preserves_time():
    col = _checkpoint_model(IRREGULAR)
    col.step(DT)
    stamp, x = col.current_time, col.x
    values = .8 + x
    col.set_state({'A': values})
    values[:] = 0.
    assert_array_equal(col.state['A'], .8 + x)
    assert col.x is x and col.current_time == stamp
    before = pickle.dumps(col.get_state())
    _assert_exact_error(ValueError, "state profile for 'A' must be a finite real array of shape (6,)",
                        col.set_state, {'A': np.ones(5)})
    with pytest.raises(ValueError):
        col.set_state({'wrong': np.ones(6)})
    assert pickle.dumps(col.get_state()) == before


@pytest.mark.parametrize('solved', (False, True))
def test_t10_history_pickle_and_reset(solved):
    col = Column.from_grid(IRREGULAR, 4 * DT, DT)
    _species(col)
    if solved:
        col.solve(verbose=False)
    reloaded = pickle.loads(pickle.dumps(col))
    for arr in (reloaded.x, reloaded.spacings, reloaded.control_volumes):
        with pytest.raises(ValueError):
            arr.flags.writeable = True
    assert_array_equal(reloaded.x, col.x)
    if not solved:
        col.solve(verbose=False)
    reloaded.reset()
    reloaded.solve(verbose=False)
    _bytes_equal(reloaded.species['A']['concentration'], col.species['A']['concentration'])
    _bytes_equal(reloaded.boundary_flux('A'), col.boundary_flux('A'))


def test_t10_warm_streaming_pickle_bitwise():
    col = _checkpoint_model(IRREGULAR)
    _forced_step(col, 1, DT)
    reloaded = pickle.loads(pickle.dumps(col))
    assert reloaded.x is reloaded._grid.x and not reloaded.x.flags.writeable
    _bytes_equal(_forced_step(reloaded, 2, DT / 2), _forced_step(col, 2, DT / 2))
    _bytes_equal(reloaded.state, col.state)


def test_t10_grid_unpickling_revalidates_nodes():
    grid = Column.from_grid(IRREGULAR, DT, DT)._grid
    tampered = replace(grid, x=np.array([0., .1, .1]))
    with pytest.raises(ValueError, match='x must be strictly increasing'):
        pickle.loads(pickle.dumps(tampered))


def test_t10_grid_equality_and_hash_support_array_geometry():
    first = Column.from_grid(IRREGULAR, DT, DT)._grid
    second = Column.from_grid(IRREGULAR * 2, DT, DT)._grid
    assert first != second
    assert len({first, second}) == 2


def test_t10_v4221_model_pickle_loads_as_uniform():
    col = pickle.loads((FIXTURES / 'column_v4_22_1.pkl').read_bytes())
    assert col.dx == .25 and col.x.flags.writeable
    assert_array_equal(col.spacings, [.25] * 4)
    assert_array_equal(col.control_volumes, [.125, .25, .25, .25, .125])
    col.solve(verbose=False)
    assert col.inventory('A', -1) == 1.
    mobile = Column(1, .25, DT, DT)
    _species(mobile)
    restored = pickle.loads(pickle.dumps(mobile))
    mobile.solve(verbose=False)
    restored.solve(verbose=False)
    _bytes_equal(restored.species['A']['concentration'], mobile.species['A']['concentration'])


def test_t11_coordinate_consumers(tmp_path):
    pytest.importorskip('xarray')
    from matplotlib import pyplot as plt

    col = Column.from_grid(IRREGULAR, DT, DT)
    col.add_species('A', theta=1., init_conc=0., mobile=False)
    np.savetxt(tmp_path / 'A.csv', [[0, 1], [.25, 2], [1, 4]], delimiter=',')
    col.load_initial_conditions(tmp_path)
    expected = np.interp(col.x, [0, .25, 1], [1, 2, 4])
    assert_array_equal(col.profiles['A'], expected)
    col.solve(verbose=False)
    assert_array_equal(col.to_xarray().coords['x'], IRREGULAR)
    view = col.to_dataframe('A', x=[.14, .6], time=[0])
    assert_array_equal(view.x, [.15, .55])
    assert_array_equal(view.value, expected[[2, 4]])
    assert Calibrator(col)._depth_index(.14) == 2
    ax = col.plot_profile('A')
    try:
        assert_array_equal(ax.lines[0].get_ydata(), -IRREGULAR)
    finally:
        plt.close(ax.figure)


def _watch_counts(monkeypatch):
    counts = dict(program=0, dispatcher=0, factor=0)

    def wrap(module, symbol, key):
        original = getattr(module, symbol)

        def counted(*args, **kwargs):
            counts[key] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(module, symbol, counted)

    wrap(reaction_ir, 'compile_reactions', 'program')
    wrap(reaction_backend, '_build_dispatcher', 'dispatcher')
    wrap(desolver.linalg, 'splu', 'factor')
    return counts


def _check_reaction_step(col, width, backend):
    from tests.test_reaction_backend import _assert_engine

    report = col.step(width)
    stats = report.reaction_solver_stats
    _assert_engine(stats, backend)
    assert report.clamp_count == 0 and stats.clipped_entries == 0
    return report


def _sf_diffusion_only(col, sf, day):
    D = sf.diffusivities(col.x, day, col._sf141['gas_D'])
    changed = [name for name in sf.MOBILE if not np.array_equal(D[name], col._sf141['D'][name])]
    assert len(changed) == 8
    for name in changed:
        col.update_diffusion(name, D[name])
    col._sf141['D'] = D


def _sf_boundary_only(col, sf, day):
    values = sf.bath(day) | sf.solid_flux(day)
    for name, value in values.items():
        col.set_boundary(name, top=value)
    return values


def _counter_phase(col, sf, action, days, counts, backend, expected_factors):
    before = counts.copy()
    for day in days:
        values = action(col, sf, day)
        report = _check_reaction_step(col, sf.DT, backend)
        if values is not None:
            _check_sf_boundary_values(col, sf, values, report)
    assert counts['program'] == before['program']
    assert counts['dispatcher'] == before['dispatcher']
    assert counts['factor'] - before['factor'] == expected_factors


def _check_sf_boundary_values(col, sf, values, report):
    for name in sf.AQUEOUS:
        assert col.state[name][0] == pytest.approx(values[name], rel=1e-14)
    for name in sf.SOLIDS:
        assert report.top_flux[name] == pytest.approx(-sf.DT * values[name], abs=1e-12)


def _full_sf_day(col, sf, day):
    sf.begin_day(col, day)


def _sf_constants_only(col, sf, day):
    col.set_constants(sf.constants(day))


def _counter_run(x, backend, counts):
    from tests.fixtures import storefjorden141 as sf

    counts.update(program=0, dispatcher=0, factor=0)
    col = sf.build(x=x, backend=backend)
    sf.begin_day(col, 0)
    _check_reaction_step(col, sf.DT, backend)
    assert counts == dict(program=1, dispatcher=int(backend == 'compiled'), factor=10)
    _counter_phase(col, sf, _full_sf_day, range(1, 10), counts, backend, 72)
    _counter_phase(col, sf, _sf_constants_only, (40, 70, 100), counts, backend, 0)
    _counter_phase(col, sf, _sf_diffusion_only, (120, 200, 300), counts, backend, 24)
    _counter_phase(col, sf, _sf_boundary_only, (250, 251, 252), counts, backend, 0)
    return col.state


@pytest.mark.parametrize('grid', (_s79, _s85))
def test_t12_numpy_storefjorden_counters(grid, monkeypatch):
    _counter_run(grid(), 'numpy', _watch_counts(monkeypatch))


@pytest.mark.skipif(find_spec('numba') is None, reason='Numba fast extra unavailable')
@pytest.mark.parametrize('grid', (_s79, _s85))
def test_t12_compiled_storefjorden_counters(grid, monkeypatch, tmp_path):
    from collections import OrderedDict

    monkeypatch.setenv('NUMBA_CACHE_DIR', str(tmp_path))
    monkeypatch.setattr(reaction_backend, '_CACHE', OrderedDict())
    counts = _watch_counts(monkeypatch)
    numpy = _counter_run(grid(), 'numpy', counts)
    native = _counter_run(grid(), 'compiled', counts)
    for name, profile in numpy.items():
        assert np.max(abs(native[name] - profile)) <= 1e-12 * (np.ptp(profile) or 1.)


@pytest.mark.skipif(find_spec('numba') is None, reason='Numba fast extra unavailable')
def test_t12_sparse_reactions_on_an_explicit_grid():
    from tests.test_ros3_sparse import _assert_sparse_selected, _ring

    def model(backend):
        col = Column.from_grid(IRREGULAR, DT, DT, ode_method='batched_stiff', streaming=True,
                               reaction_backend=backend, time_weight=1)
        _ring(lambda name, c: col.add_species(.7, name, .03, c, 0, 'total_flux', 0, 'total_flux'), col)
        col.constants['K'] = .5 + col.x
        return col

    native, numpy = model('compiled'), model('numpy')
    _assert_sparse_selected(native)
    for width in (DT, DT / 2, DT):
        _check_reaction_step(native, width, 'compiled')
        _check_reaction_step(numpy, width, 'numpy')
        for name in native.state:
            assert_allclose(native.state[name], numpy.state[name], rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize('splitting', ('lie', 'strang'))
def test_t12_henry_and_acid_base_component_inventory(splitting):
    col = Column.from_grid(IRREGULAR, DT, DT, streaming=True, splitting=splitting, ode_method='rk4')
    col.add_species(.7, 'A', .1, 1 + col.x, 0., 'total_flux', 0., 'total_flux')
    col.add_species(.2, 'G', init_conc=.4, mobile=False)
    col.add_species(.7, 'DIC', .1, 2. + col.x, 0., 'total_flux', 0., 'total_flux')
    col.add_species(.7, 'Bg', init_conc=-1., mobile=False, negative_policy='allow')
    col.add_partition_equilibrium('A', 'G', 2.)
    col.add_acid(['CO2aq', 'HCO3', 'CO3'], [6.4, 10.3], total='DIC')
    col.add_background_charge('Bg')
    col.set_acid_base_constants(conc_to_molar=1e-3)
    col.dcdt['G'] = '0.01 * A'
    col.dcdt['A'] = '-0.01 * A * (0.2 / 0.7)'
    initial = col.inventory('A', -1) + col.inventory('G', -1), col.inventory('DIC', -1)
    for width in (DT, DT / 2, DT):
        col.step(width)
        now = col.inventory('A', -1) + col.inventory('G', -1), col.inventory('DIC', -1)
        assert_allclose(now, initial, rtol=1e-12, atol=0)


@pytest.mark.parametrize('storage', (0., 1e-3, None), ids=('incompressible', 'compressible', 'variable_sign'))
def test_t13_water_flow_and_explicit_transport(storage):
    from porousmedialab import vg
    from porousmedialab.richardsmodel import RichardsModel
    from tests.test_column_water_flow import _synthetic

    col = Column.from_grid(stretched_grid(1, .02, .08, 1.1), .2, .01, ode_method='rk4')
    if storage is None:
        flow = _synthetic(col)
        assert np.any(flow.q > 0) and np.any(flow.q < 0)
    else:
        z = (np.arange(40) + .5) * 1.2 / 40
        model = RichardsModel(z, col.time, np.full(z.size, -3.), qTop=-.5, qBot=0.,
                              soil_params=dict(vg.HygieneSandstone(), Ss=storage))
        model.solve()
        flow = model.to_column(col)
    assert_allclose(flow.volume, col.control_volumes, rtol=0, atol=3e-16)
    assert np.max(abs(flow.balance_residual())) < 5e-14
    _run_flow_tracers(col, flow)


def _run_flow_tracers(col, flow):
    from tests.test_column_water_flow import _assert_closure

    for name, value in (('Uniform', 2.), ('Tracer', 1 + col.x)):
        col.add_species(.6, name, .1, value, 0., 'total_flux', 0., 'total_flux')
    _species(col)
    baseline = Column.from_grid(col.x, .2, .01, ode_method='rk4')
    _species(baseline)
    col.set_water_flow(flow, species=('Uniform', 'Tracer'), advection='upwind')
    col.change_boundary_conditions('Tracer', 0, 1.2, 'inflow_concentration', 1.2, 'inflow_concentration')
    for i, (q_top, q_bottom) in enumerate(zip(flow.q[0], flow.q[-1]), start=1):
        col.change_boundary_conditions('Uniform', i, 2 * q_top, 'total_flux', -2 * q_bottom, 'total_flux')
        col.integrate_one_timestep(i)
    baseline.solve(verbose=False)
    assert_allclose(col.species['Uniform']['concentration'], 2., rtol=0, atol=5e-13)
    _assert_closure(col, ('Tracer',))
    _bytes_equal(col.species['A']['concentration'], baseline.species['A']['concentration'])


def test_t13_water_flow_restrictions():
    from tests.test_column_water_flow import _synthetic

    x = IRREGULAR
    col = Column.from_grid(x, 4 * DT, DT)
    _species(col)
    flow = _synthetic(col)
    col.set_water_flow(flow, species='A')
    with pytest.raises(ValueError, match='use boundary_flux'):
        col.estimate_flux_at_top('A')
    with pytest.raises(ValueError, match='Time-dependent boundary values'):
        col.set_boundary('A', top=Fixed(lambda t: 1 + t))
    with pytest.raises(ValueError, match='ColumnWaterFlow'):
        col.add_nonlocal_exchange('A', .5)
    stream = Column.from_grid(x, DT, DT, streaming=True)
    with pytest.raises((ValueError, RuntimeError), match='streaming'):
        stream.set_water_flow(flow, species='A')


@pytest.mark.parametrize('at_top', (True, False))
@pytest.mark.parametrize('order', (1, 2, 3, 4))
def test_t14_polynomial_exactness_and_estimator_order(order, at_top):
    method = 'estimate_flux_at_top' if at_top else 'estimate_flux_at_bottom'
    nodes = IRREGULAR
    for degree in range(order + 1):
        col = Column.from_grid(nodes, DT, DT)
        d = nodes if at_top else nodes[-1] - nodes
        _species(col, ('neumann', 'neumann'), (0., 0.), theta=1., D=1., init_conc=.125 + d**degree)
        assert_allclose(getattr(col, method)('A', 0, order=order), float(degree == 1), atol=2e-14, rtol=0)
    errors = []
    for scale in (.125, .0625, .03125, .015625):
        geom = np.r_[0, np.cumsum(scale * 1.3**np.arange(4))]
        x = geom if at_top else geom[-1] - geom[::-1]
        col = Column.from_grid(x, DT, DT)
        _species(col, ('neumann', 'neumann'), (0., 0.), theta=1., D=1., init_conc=np.exp(x))
        exact = 1. if at_top else -np.exp(x[-1])
        errors.append(abs(getattr(col, method)('A', 0, order=order) - exact))
    assert np.log2(errors[-2] / errors[-1]) >= order - .15


def test_t14_rejects_nonfinite_estimator_weights():
    col = Column.from_grid([0., 1e-310], DT, DT)
    _species(col, ('dirichlet', 'dirichlet'), (.25, .75), D=1e-310)
    _assert_exact_error(ValueError, 'x spacing cannot represent the requested flux stencil weights',
                        col.estimate_flux_at_top, 'A', 0, order=1)


def _check_normalized(actual, reference, tolerance=5e-14):
    assert np.max(abs(actual - reference)) <= tolerance * max(1., np.max(abs(reference)))


@pytest.mark.parametrize('kinds', PAIRS)
@pytest.mark.parametrize('lam', LAMBDAS)
@pytest.mark.parametrize('scheme', SCHEMES)
@pytest.mark.parametrize('exchange', (False, True))
def test_t15_uniform_equivalence(kinds, lam, scheme, exchange):
    kw = dict(tend=3 * DT, dt=DT, time_weight=lam, advection=scheme)
    base = Column(1, .1, **kw)
    x = base.x
    explicit = Column.from_grid(x, **kw)
    for col in (base, explicit):
        _species(col, kinds, (1.1 if kinds[0] == 'dirichlet' else .01,
                              .9 if kinds[1] == 'dirichlet' else .005),
                 D=.021 + .03 * x, theta=.62 + .2 * x, init_conc=1.2 + .1 * x, w=.1 - .18 * x)
        if exchange:
            col.add_nonlocal_exchange('A', .3 + x, c0=.9)
    _check_uniform_pair(base, explicit)


def _check_uniform_pair(base, explicit):
    legacy, candidate = [col.species['A'] for col in (base, explicit)]
    for key in ('AL', 'AR'):
        _check_normalized(candidate[key].toarray(), legacy[key].toarray())
    _check_normalized(candidate['B'], legacy['B'])
    for col in (base, explicit):
        col.solve(verbose=False)
    _check_normalized(candidate['concentration'], legacy['concentration'])
    _check_normalized(np.asarray(astuple(explicit.boundary_flux('A'))),
                      np.asarray(astuple(base.boundary_flux('A'))))
    _check_normalized(explicit.nonlocal_exchange('A'), base.nonlocal_exchange('A'))
    _check_normalized(explicit.inventory('A'), base.inventory('A'))
    for side in ('estimate_flux_at_top', 'estimate_flux_at_bottom'):
        _check_normalized(getattr(explicit, side)('A'), getattr(base, side)('A'), 1e-12)


def test_t15_cutoff_can_select_different_stencils_on_same_nodes():
    options = dict(tend=DT, dt=DT, time_weight=1, advection='auto')
    uniform = Column(1., .1, **options)
    explicit = Column.from_grid(uniform.x, **options)
    velocity = desolver._PECLET_LIMIT / .1
    # At the tolerance boundary, clipping off-diagonals for the M-matrix
    # diagnostic can itself vary by a rounding bit.
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always', TransportStabilityWarning)
        for col in (uniform, explicit):
            _species(col, ('dirichlet', 'dirichlet'), (.5, .25), D=1., theta=1., w=velocity)
    legacy = uniform._transport_stencil(
        uniform.species['A'], 1., DT, np.ones(uniform.N), uniform._bc_kinds(uniform.species['A']))[2]
    assert legacy is None
    mask = _mask(explicit, 'A')
    assert_array_equal(mask, velocity / (1. / np.diff(explicit.x)) > desolver._PECLET_LIMIT)
    assert np.any(mask)


def _census_record(kinds, lam, scheme, exchange, array_D):
    dims = dict(tend=2 * DT, dt=DT, time_weight=lam, advection=scheme)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', TransportStabilityWarning)
        col = Column(1., .125, **dims)
        x = col.x
        sp = _species(col, kinds, (1., .25), theta=.5 + x / 4, w=-4.,
                      D=.125 + x / 8 if array_D else .125, init_conc=1.25 - x / 8)
        if exchange:
            col.add_nonlocal_exchange('A', .5 + x, c0=.75)
        inputs = (sp['AL'].toarray(), sp['AR'].toarray(), str(col.check()))
        rhs = sp['B'].copy()
        col.solve(verbose=False)
    flux = astuple(col.boundary_flux('A'))
    estimates = tuple(method('A', -1, order=p)
                      for method, p in product((col.estimate_flux_at_top, col.estimate_flux_at_bottom), range(1, 5)))
    record = (*inputs, tuple(str(w.message) for w in caught))
    return (_digest(record), rhs, sp['concentration'], flux, estimates,
            col.nonlocal_exchange('A'), col.inventory('A'),
            col.mass_balance()['A'].relative_residual)


def _digest(record):
    digest = hashlib.sha256()
    for entry in record:
        encoded = repr(entry).encode() if isinstance(entry, (str, tuple)) else np.asarray(entry, dtype='<f8').tobytes()
        digest.update(len(encoded).to_bytes(4, 'little'))
        digest.update(encoded)
    return digest.hexdigest()


def _uniform_census():
    cases = product(PAIRS, LAMBDAS, SCHEMES, (False, True), (False, True))
    names = ('digests', 'B', 'concentration', 'boundary_flux', 'estimates',
             'nonlocal_exchange', 'inventory', 'mass_balance')
    return {name: np.asarray(values, dtype=str if name == 'digests' else np.float64)
            for name, values in zip(names, zip(*starmap(_census_record, cases)), strict=True)}


def test_uniform_bitwise_census():
    actual = _uniform_census()
    with np.load(FIXTURES / 'column_uniform_v4_22_1.npz') as fixture:
        assert fixture['commit'].item() == '579a87ffd745edc03f8b5ea139347c20c79fadae'
        assert_array_equal(actual['digests'], fixture['digests'])
        # Sparse matvecs, solves and reductions can round differently across builds.
        for key in ('B', 'concentration', 'boundary_flux', 'estimates', 'nonlocal_exchange', 'inventory'):
            reference = fixture[key]
            assert actual[key].shape == reference.shape, key
            for result, expected in zip(actual[key], reference, strict=True):
                _check_normalized(result, expected, 5e-14)
        assert_allclose(actual['mass_balance'], fixture['mass_balance'], rtol=5e-14, atol=5e-15)


@pytest.mark.parametrize('streaming', (False, True))
def test_uniform_column_does_not_use_explicit_grid_route(monkeypatch, streaming):
    def unexpected(*args, **kwargs):
        pytest.fail('A uniform Column invoked the explicit-grid route')

    class ExplicitTransportSentinel:
        __getattr__ = unexpected

    monkeypatch.setattr(column_module, '_column_transport', ExplicitTransportSentinel())
    monkeypatch.setattr(column_module, 'inward_derivative_weights', unexpected)
    monkeypatch.setattr(column_module.ColumnGrid, 'from_nodes', unexpected)
    col = Column(1., .125, DT, DT, streaming=streaming, advection='auto')
    _species(col, ('dirichlet', 'dirichlet'), (1., 1.), init_conc=1., theta=1., w=.1)
    assert col.check().ok
    if streaming:
        col.step(DT)
    else:
        col.solve(verbose=False)
    assert_allclose(col.profiles['A'], 1.)
    assert col.estimate_flux_at_top('A', -1) == pytest.approx(-.1)
    assert col.estimate_flux_at_bottom('A', -1) == pytest.approx(.1)


@pytest.mark.slow
def test_t16_sediment_acceptance():
    from tests.fixtures import sediment141 as sed

    start = perf_counter()
    x = stretched_grid(30, .0125, .5, 1.05)
    assert x.size == 118
    with warnings.catch_warnings(record=True) as caught:
        col = sed.configure(Column.from_grid(x, sed.TEND, sed.DT, **sed.column_kwargs()))
        col.solve(verbose=False)
    assert not caught
    measured = sed.metrics(col)
    errors = sed.compare(measured, sed.load(FIXTURES / 'ref' / 'uniform_dx0.0125.npz'))
    profile = max(v for k, v in errors.items() if k.startswith('profile:'))
    assert profile <= 1e-3
    limits = {'swi_amount:O2': 5e-4, 'swi_last_day:O2': 5e-4, 'swi_amount:NH4': 8e-4,
              'inventory:OM': 8e-4, 'o2_penetration': 1e-3}
    for key, limit in limits.items():
        assert errors[key] <= limit, (key, errors[key])
    assert measured['mass_balance_max_rel'] <= 1e-12
    print(f'T16 118 nodes, {perf_counter() - start:.2f} s, profile={profile:.4g}, '
          f'closure={measured["mass_balance_max_rel"]:.4g}, errors={errors}')


def _sf_step(col, sf, day):
    sf.begin_day(col, day)
    return col.step(sf.DT)


def _sf_window(col, sf, start):
    results = []
    for day in (start, start + 1):
        report = _sf_step(col, sf, day)
        results.append((report, {name: arr.copy() for name, arr in col.state.items()}))
    return results


def _sf_replay(col, sf, day):
    checkpoint = col.get_state()
    expected = _sf_window(col, sf, day)
    col.set_state(checkpoint)
    for (report, profiles), (replay, recovered) in zip(expected, _sf_window(col, sf, day)):
        _bytes_equal(replay, report)
        _bytes_equal(recovered, profiles)
    col.set_state(checkpoint)


def _summarize_storefjorden(col, sf, days, *, gate):
    swi = {group: np.zeros(days) for group in sf.SWI_GROUPS}
    misses = 0
    for day in range(days):
        if day == 120:
            _sf_replay(col, sf, day)
        report = _sf_step(col, sf, day)
        for group, members in sf.SWI_GROUPS.items():
            swi[group][day] = sum(report.top_flux[s] + report.nonlocal_[s] for s in members)
        misses += _check_sf_receipt(col, sf, report, gate)
    metrics = {f'swi:{group}': series for group, series in swi.items()}
    for name in sf.MOBILE:
        metrics[f'profile:{name}'] = np.interp(sf.COMPARE_X, col.x, col.state[name])
    for name in sf.SOLIDS:
        metrics[f'inventory:{name}'] = col.inventory(name, -1)
    return metrics, misses


def _check_sf_receipt(col, sf, report, gate):
    assert report.clamp_count == 0
    assert min(min(row) for row in col.state.values()) >= 0
    assert abs(report.bottom_flux['CH4g']) < 1e-14
    assert report.bottom_flux['SO4'] < 0
    assert_allclose(report.bottom_flux['SO4'], -sf.SO4_BOTTOM_FX * sf.DT + report.bottom_advective['SO4'],
                    atol=1e-12, rtol=0)
    _, _, closed = sf.receipt_residuals(report)
    if gate:
        assert closed, report.step_index
    return int(not closed)


def _check_sf_metrics(sf, metrics, reference):
    limits = {'annual': 1e-2, 'dailyL2': 1e-2, 'profile': 2e-2}
    sensitive = {'annual': 5e-4, 'dailyL2': 2e-3, 'profile': 4e-3}
    errors = sf.compare(metrics, reference)
    for key, error in errors.items():
        metric, species = key.split(':')
        assert error <= (sensitive if species in ('O2', 'NO3') else limits)[metric], (key, error)
    for name in sf.SOLIDS:
        key = f'inventory:{name}'
        assert abs(metrics[key] - reference[key]) <= 2e-3 * abs(reference[key])
    return errors


@pytest.mark.slow
def test_t17_storefjorden_acceptance():
    from tests.fixtures import storefjorden141 as sf

    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        col = sf.build(x=_s85())
        assert col.N == 85
        metrics, misses = _summarize_storefjorden(col, sf, 365, gate=True)
    assert not caught
    ref = sf.load(FIXTURES / 'storefjorden141_uniform_dx0.0125.npz')
    assert (ref['reference_commit'], ref['reference_N'], ref['days'], ref['gas_D']) == (
        '579a87ffd745edc03f8b5ea139347c20c79fadae', 2401, 365, 'molecular')
    errors = _check_sf_metrics(sf, metrics, ref)
    print(f'T17 85 nodes, {perf_counter() - start:.2f} s, {misses} receipt misses, errors={errors}')


def _receipt_model(grid, case, splitting, method, lam):
    H = 1 / 128
    kw = dict(w=.01, ode_method=method, splitting=splitting, streaming=True,
              time_weight=lam, rtol=1e-9, atol=1e-12)
    model = Column(1, .125, 6 * H, H, **kw) if grid is None else Column.from_grid(grid, 6 * H, H, **kw)
    x = model.x
    model.add_species(.7 + .1 * x, 'A', .02, 2 - x, 2., 'dirichlet', -.01, 'flux')
    model.add_species(.7 + .1 * x, 'S', .05, .02 + 0 * x, 0., 'dirichlet', 0., 'flux')
    model.dcdt['S'] = '-5'
    if case == 'carbonate':
        _receipt_carbonate(model)
    else:
        model.add_species(.7 + .1 * x, 'Aion', .02, .3 + 0 * x, .3, 'dirichlet', 0., 'flux')
        model.add_acid(['A', 'Aion'], 6.4)
        model.dcdt['A'] = '-0.01 * A'
        model.add_nonlocal_exchange('Aion', 2 * np.exp(-x), c0='top')
    model.add_nonlocal_exchange('A', 3 * np.exp(-2 * x), c0='top')
    model.add_nonlocal_exchange('S', 1., c0='top')
    return model


def _receipt_carbonate(model):
    for name, value, theta in [('G', .7, .2), ('DIC', 2., .8), ('Bg', -1., .8)]:
        model.add_species(theta, name, 0, value, None, None, None, None, int_transport=False)
    model.add_partition_equilibrium('A', 'G', 2.)
    model.add_acid(['CO2aq', 'HCO3', 'CO3'], [6.4, 10.3], total='DIC')
    model.add_background_charge('Bg')
    model.add_water_diagnostics()
    model.set_acid_base_constants(conc_to_molar=1e-3)
    model.constants['k'] = .07
    model.rates['source'] = 'k*A + 0.001*HCO3'
    model.dcdt['DIC'] = 'source'
    model.dcdt['A'] = '-source'


def _assert_gross_receipt(report, seen):
    for name, start in report.inventory_start.items():
        end = report.inventory_end[name]
        exported = [report.top_flux[name], report.bottom_flux[name], report.nonlocal_[name]]
        parts = [float(np.sum(getattr(report, term)[name])) for term in SOURCE_FIELDS]
        gross = sum(map(abs, exported + parts))
        residual = abs(end - start + sum(exported) - sum(parts))
        floor = 32 * math.ulp(max(abs(start), abs(end)))
        assert residual <= max(1e-13 * gross, floor), (report.step_index, name, residual, gross, floor)
        for term, value in zip((*SOURCE_FIELDS, 'nonlocal_'), (*parts, exported[-1])):
            if value:
                seen.add(term)


@pytest.mark.parametrize('grid', (None, IRREGULAR, stretched_grid(1, .005, .1, 1.15, uniform_depth=.05)),
                         ids=('uniform', 'irregular', 'stretched'))
@pytest.mark.parametrize('splitting', ('lie', 'strang'))
@pytest.mark.parametrize('method', ('rk4', 'batched_stiff'))
@pytest.mark.parametrize('lam', (.5, 1.))
def test_t18_gross_receipt_with_every_term(grid, splitting, method, lam):
    H = 1 / 128
    seen = set()
    for case in ('carbonate', 'acid'):
        model = _receipt_model(grid, case, splitting, method, lam)
        for i, width in enumerate((H, H / 2, H / 4, H, 2 * H, H)):
            if i == 3:
                model.set_boundary('A', top=1.8)
                model.update_diffusion('A', .03)
            _assert_gross_receipt(model.step(width), seen)
    assert seen == {*SOURCE_FIELDS, 'nonlocal_'}
