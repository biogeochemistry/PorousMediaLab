"""ROS3 repeats a step that is far off although the linear and the nonlinear part of its error estimate cancel."""
import warnings

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from porousmedialab import Batch, Column, _ros3_numba, _ros3_sparse, reaction_backend, rosenbrock
from porousmedialab.desolver import ODESolverError, ReactionFallbackWarning

T, RTOL, ATOL = 0.1, 1e-3, 1e-6
# X + Z <-> Y with a supply of each species. One step of T returned X = 0.221 instead of 0.500.
START = dict(X=1.0, Z=1.0, Y=0.1)
FAR_OFF = dict(ka=200.0, kb=50.0, u=1.0, v=-0.5, w=0.0)
MILD = dict(ka=1.0, kb=0.5, u=1.0, v=-0.5, w=0.0)
RATES = {'r': 'ka * X * Z - kb * Y'}
DCDT = {'X': 'u - r', 'Z': 'v - r', 'Y': 'w + r'}
UPTAKE = 'V * A / (K + A)'


@pytest.fixture(params=['numpy', 'compiled'])
def backend(request):
    if request.param == 'compiled':
        pytest.importorskip('numba')
    return request.param


def _batch(backend, constants, start=START, rates=RATES, dcdt=DCDT, *, dt=T, rtol=RTOL, atol=ATOL, **options):
    options = dict(non_negative_rates=False) | options
    model = Batch(dt, dt, ode_method='batched_stiff', reaction_backend=backend, rtol=rtol, atol=atol, **options)
    for name, value in start.items():
        model.add_species(name, value)
    model.constants.update(constants)
    model.rates.update(rates)
    model.dcdt.update(dcdt)
    return model


def _solve(model):
    model.solve(verbose=False)
    stats = model.reaction_solver_stats
    if stats.last_backend != model.reaction_backend or stats.fallback_calls:
        pytest.fail('wrong backend or a fallback')
    return np.array([model.species[name].concentration[..., -1] for name in model.dcdt]), stats


def _exact(c, start=START, dt=T):
    def slope(_, y):
        r = c['ka'] * y[0] * y[1] - c['kb'] * y[2]
        return [c['u'] - r, c['v'] - r, c['w'] + r]
    return solve_ivp(slope, (0, dt), list(start.values()), method='LSODA', rtol=1e-10, atol=1e-12).y[:, -1]


def _units(value, exact, rtol=RTOL, atol=ATOL):
    return np.max(np.abs(value - exact) / (atol + rtol * np.abs(exact)))


def _without_the_test(monkeypatch):
    monkeypatch.setattr(rosenbrock, '_CURVATURE_LIMIT', np.inf)
    source = _ros3_numba.SOURCE
    assert source.count('_CURVATURE_LIMIT = 3.3') == 1
    monkeypatch.setattr(_ros3_numba, 'SOURCE', source.replace('_CURVATURE_LIMIT = 3.3', '_CURVATURE_LIMIT = np.inf'))


@pytest.mark.parametrize('constants, start, dt', [
    ({}, {}, T), (dict(ka=50.0, kb=10.0, v=0.5), {}, T), (dict(ka=50.0, kb=5.0, u=-1.0, v=0.0), {}, 0.02),
    (dict(kb=0.2, u=-0.1, v=-0.6, w=0.6), dict(Y=2.0), T)],
    ids=['far off', 'other constants', 'short step', 'a later step'])
@pytest.mark.parametrize('scale', [1, 10], ids=['default tolerances', 'loose tolerances'])
def test_c1_a_step_that_is_far_off_is_repeated(backend, constants, start, dt, scale):
    constants, start = FAR_OFF | constants, START | start
    value, stats = _solve(_batch(backend, constants, start, dt=dt, rtol=scale * RTOL, atol=scale * ATOL))
    assert _units(value[:, 0], _exact(constants, start, dt), scale * RTOL, scale * ATOL) < 4
    assert stats.node_rejected > 0 and stats.node_attempts <= 30


def test_c2_quadratic_loss(backend):
    value, _ = _solve(_batch(backend, dict(k=1000.0, m=2.0, s=0.5), dict(A=0.1, B=1.0), {'r': 'k * A**2 - m * B'},
                             {'A': 's - 2 * r', 'B': 'r'}))
    assert _units(value[:, 0], np.array([0.048466, 1.050767])) < 1


# Constants and attempts. The nonlinearity is too small for the solve, or the solve finds that it is below the limit.
QUIET = {'no solve': (MILD, 1), 'solve below the limit': (dict(ka=2.0, kb=1.0, u=-1.0, v=0.0, w=0.0), 3),
         'no reaction': (dict(ka=0.0, kb=0.0, u=0.0, v=0.0, w=0.0), 1)}


@pytest.mark.parametrize('case', QUIET)
def test_c3_a_call_without_a_new_rejection_keeps_its_bits(monkeypatch, backend, case):
    constants, attempts = QUIET[case]
    value, stats = _solve(_batch(backend, constants))
    _without_the_test(monkeypatch)
    without, expected = _solve(_batch(backend, constants))
    assert value.tobytes() == without.tobytes() and stats == expected
    assert stats.node_attempts == attempts


def test_c4_a_node_that_fails_starts_over_without_the_test(monkeypatch, backend):
    # One attempt is enough without the test. The node gets the result that it had before the test existed.
    value, stats = _solve(_batch(backend, FAR_OFF, ode_max_substeps=1))
    assert (stats.node_attempts, stats.node_accepted, stats.max_node_attempts) == (2, 1, 2)
    _without_the_test(monkeypatch)
    without, stats = _solve(_batch(backend, FAR_OFF, ode_max_substeps=1))
    assert stats.node_attempts == 1
    assert value.tobytes() == without.tobytes()


def test_c5_a_repeated_step_leaves_the_other_cells_alone(backend):
    def solve(cells):
        constants = {name: np.array([FAR_OFF[name], MILD[name], 0.0])[cells] for name in FAR_OFF}
        value, stats = _solve(_batch(backend, constants, N=len(cells)))
        return value, stats.node_attempts

    values, attempts = solve([0, 1, 2])
    single = [solve([cell]) for cell in range(3)]
    np.testing.assert_array_equal(values, np.concatenate([value for value, _ in single], axis=1))
    assert attempts == sum(count for _, count in single)
    assert [count for _, count in single][1:] == [1, 1]


@pytest.mark.parametrize('limit, constants, runs_out, attempts', [
    (12, {}, False, 3 * 12 + 1), (8, dict(ka=50.0, kb=10.0, F=1.05), True, 7 * 8 + 1)], ids=['four', 'eight'])
def test_c6_a_node_can_need_several_passes(backend, limit, constants, runs_out, attempts):
    # Each pass gives up one test: the one at the end of a step, the curvature test (second model: before that one) and
    # the retries for lost supply. If W runs out, all of it once more without the clip floor. A test that was given
    # up stays off. The last pass takes one attempt.
    start, dcdt = START | dict(A=1e-14), DCDT | dict(A='F - R')
    if runs_out:
        start, dcdt = start | dict(W=0.01), dcdt | dict(W='-V')
    model = _batch(backend, FAR_OFF | dict(F=2.0, V=1.0, K=1e-7) | constants, start, RATES | dict(R=UPTAKE), dcdt,
                   ode_max_substeps=limit)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*solved again')
        _, stats = _solve(model)
    assert stats.max_node_attempts == attempts


@pytest.mark.usefixtures('older_checks_alone')
@pytest.mark.parametrize('limit', [1, 2, 3])
def test_c18_each_cell_repeats_for_its_own_reason(backend, limit):
    # Cell 0 needs one attempt. Cell 1 fails after a retry for lost supply only, cell 2 after a large curvature.
    constants = {name: np.array([MILD[name], MILD[name], FAR_OFF[name]]) for name in FAR_OFF}
    constants['F'] = np.array([0.0, 2.0, 0.0])

    def solve(cells, threads=1):
        own = dict(V=1.0, K=1e-7) | {name: value[cells] for name, value in constants.items()}
        return _solve(_batch(backend, own, START | dict(A=1e-14), RATES | dict(R=UPTAKE), DCDT | dict(A='F - R'),
                             N=len(cells), ode_max_substeps=limit, reaction_threads=threads))

    single = [solve([cell]) for cell in range(3)]
    assert [stats.node_attempts for _, stats in single] == [1, limit + 1, limit + 1]
    assert [stats.node_crossing_unresolved for _, stats in single] == [0, 1, 0]
    for threads in [1, 2] if backend == 'compiled' else [1]:
        values, stats = solve([0, 1, 2], threads)
        np.testing.assert_array_equal(values, np.concatenate([value for value, _ in single], axis=1))
        assert (stats.node_attempts, stats.max_node_attempts) == (2 * limit + 3, limit + 1)
        assert stats.node_accepted == sum(own.node_accepted for _, own in single)
        assert stats.node_crossing_unresolved == 1


@pytest.mark.parametrize('limit', [3, 24])
def test_c19_the_first_failure_decides_how_the_call_ends(backend, limit):
    # After TIME = 0.09, the Jacobian is singular, which leads to SciPy. With 3 attempts, cell 1 fails at its small
    # steps for Q while cell 0 repeats the call after a large curvature.
    start = START | dict(Q=np.array([0.155, 0.001]), U=1.0)
    dcdt = DCDT | dict(Q='TIME * TIME', U='where(TIME > 0.09, sqrt(U - 1), 0.0)')
    model = _batch(backend, FAR_OFF, start, dcdt=dcdt, dt=0.5, N=2, ode_max_substeps=limit, negative_policy='allow',
                   scipy_method='RK45')
    if limit == 3:
        with warnings.catch_warnings(), pytest.raises(ODESolverError, match='attempt_limit at node 1'):
            warnings.simplefilter('error')
            model.solve(verbose=False)
        for name, value in start.items():
            np.testing.assert_array_equal(model.profiles[name], value)
        return
    with pytest.warns(ReactionFallbackWarning):
        model.solve(verbose=False)
    stats = model.reaction_solver_stats
    assert stats.last_route == 'scipy/RK45'
    assert stats.last_fallback_reason == "singular_analytical_jacobian at dcdt['U']"
    values = np.array([model.species[name].concentration[:, -1] for name in START])
    assert _units(values, _exact(FAR_OFF, dt=0.5)[:, None]) < 4


def _kernels(plan=None):
    """The compiled functions as plain Python, with the sparse route if there is a plan."""
    scope = dict(np=np, jit=lambda f: f, parallel_jit=lambda f: f, prange=range)
    scope.update({name: getattr(rosenbrock, name) for name in reaction_backend._TABLEAU})
    route = _ros3_numba.SPARSE_SOURCE + _ros3_sparse.source(plan) if plan else _ros3_numba.DENSE_ROUTE_SOURCE
    exec(_ros3_numba.SOURCE.replace('from porousmedialab._ros3_power import _npow', '') + route, scope)
    return scope


def _state(random, size):
    """One step with a curvature between zero and far above the limit."""
    y, k1 = random.uniform(0, 1, (2, size, 1))
    trial = y * random.uniform(0.5, 1.5, (size, 1))
    J = random.normal(size=(1, size, size)) * 10**random.uniform(-1, 3)
    curvature = random.normal(size=(size, 1)) * (ATOL + RTOL * np.maximum(y, trial)) * 10**random.uniform(-1, 2.5)
    return y, trial, k1, J, k1 / rosenbrock._GAMMA + curvature


def _decide(y, trial, k1, J, hq2, h, off=0, atol=ATOL):
    """The decision of the NumPy driver: accepted, factor and rejections."""
    size = len(y)
    run = rosenbrock._Integration(y, T, None)
    run.curvature_rejects[0] = off
    factors, _ = rosenbrock._factor_blocks(np.eye(size) - rosenbrock._GAMMA * h * J, run.work)
    factor, accept = np.full(1, 5.0), np.ones(1, dtype=bool)
    run._control_curvature(np.array([0]), y, trial, k1, factors, hq2, RTOL, atol, factor, accept)
    return accept[0], factor[0], run.curvature_rejects[0]


def _decide_compiled(kernels, y, trial, k1, J, hq2, h, off=0, atol=ATOL):
    size, retries, pivots = len(y), np.array([0, 0, 0, off]), np.full(len(y), -1)
    matrix, lu, gh = np.empty((size, size)), None, rosenbrock._GAMMA * h
    if '_sparse_factor' in kernels:
        original, lu = np.empty(kernels['_SPARSE_ORIGINAL']), np.empty(kernels['_SPARSE_FACTORS'])
        assert kernels['_sparse_factor'](original, lu, kernels['_sparse_form'](J[0], gh, original)[0])
    else:
        assert kernels['_form_matrix'](matrix, J[0], gh) and kernels['_lu'](matrix, pivots)
    stages = np.array([k1[:, 0], k1[:, 0], k1[:, 0], hq2[:, 0], trial[:, 0]])
    atol = np.broadcast_to(atol, (size, 1))[:, 0]
    norm = kernels['_curvature_norm'](0.5, y[:, 0], stages, lu, matrix, pivots, RTOL, atol, retries)
    return norm, retries[3]


def test_c7_both_backends_decide_alike():
    kernels, random, rejected = _kernels(), np.random.default_rng(38), 0
    for _ in range(400):
        h, off = 10**random.uniform(-5, 0), int(random.choice([0, 3, -1]))
        state = _state(random, random.integers(1, 6))
        accept, factor, count = _decide(*state, h, off)
        norm, compiled_count = _decide_compiled(kernels, *state, h, off)
        assert (norm <= 1.0, compiled_count) == (accept, count)
        if accept:
            assert norm == 0.5 and factor == 5.0
        else:
            assert factor == pytest.approx(min(max(0.9 * norm**(-1 / 3), 0.2), 0.85), rel=1e-9)
        rejected += not accept
    assert 80 < rejected < 320


def _one_species(units, growth=0.0):
    """A curvature in units of ATOL + RTOL * 0.5. The solve divides it by 1 - growth."""
    y, k1 = np.array([[0.5]]), np.array([[0.3]])
    J = np.full((1, 1, 1), growth / (rosenbrock._GAMMA * T))
    return y, y, k1, J, k1 / rosenbrock._GAMMA + units * (ATOL + RTOL * 0.5)


ROUTES = pytest.mark.parametrize('plan', [None, _ros3_sparse.symbolic(1, [(0, 0)])], ids=['dense', 'sparse'])


@ROUTES
@pytest.mark.parametrize('units, factor', [
    (3.29, 5.0), (3.31, 0.85), (33.0, 0.9 * 10**(-1 / 3)), (-33.0, 0.9 * 10**(-1 / 3)), (1e6, 0.2),
    (np.nan, 5.0), (np.inf, 5.0)])
def test_c8_limit_and_next_step(units, factor, plan):
    state = _one_species(units)
    assert _decide(*state, T)[:2] == (factor == 5.0, pytest.approx(factor, rel=1e-6))
    norm, count = _decide_compiled(_kernels(plan), *state, T)
    assert (norm <= 1.0, count) == (factor == 5.0, int(factor < 5.0))


@ROUTES
@pytest.mark.parametrize('units, rejected', [(1.64, 0), (1.66, 1)])
def test_c14_the_solve_needs_half_of_the_limit(units, rejected, plan):
    # With this growth, the solve multiplies the curvature by 4. So both cases are above the limit after the solve.
    state = _one_species(units, growth=0.75)
    assert _decide(*state, T)[2] == rejected
    assert _decide_compiled(_kernels(plan), *state, T)[1] == rejected


def _two_species(units):
    """Two species without a reaction at zero, with a curvature in units of ATOL."""
    y, k1 = np.zeros((2, 1)), np.full((2, 1), 0.3)
    return y, y, k1, np.zeros((1, 2, 2)), k1 / rosenbrock._GAMMA + ATOL * np.array(units)[:, None]


ROUTES_2 = pytest.mark.parametrize('plan', [None, _ros3_sparse.symbolic(2, [(0, 0), (1, 1)])], ids=['dense', 'sparse'])


@ROUTES_2
@pytest.mark.parametrize('units, atol, rejected', [
    ((5.0, 0.0), (ATOL, 1.0), 1), ((5.0, 0.0), (1.0, ATOL), 0),
    ((0.0, 5.0), (ATOL, 1.0), 0), ((0.0, 5.0), (1.0, ATOL), 1)])
def test_c16_each_species_has_its_own_atol(units, atol, rejected, plan):
    state, atol = _two_species(units), np.array(atol)[:, None]
    assert _decide(*state, T, atol=atol)[2] == rejected
    assert _decide_compiled(_kernels(plan), *state, T, atol=atol)[1] == rejected


@ROUTES_2
@pytest.mark.parametrize('units', [(np.nan, 33.0), (33.0, np.nan)])
def test_c17_a_curvature_that_is_not_finite_rejects_nothing(units, plan):
    # The other species alone would reject the step.
    state = _two_species(units)
    assert _decide(*state, T) == (True, 5.0, 0)
    assert _decide_compiled(_kernels(plan), *state, T) == (0.5, 0)


def test_c9_sparse_and_dense_factors_give_the_same_norm():
    ring = [(i, (i + k) % 5) for i in range(5) for k in (0, 1)]
    sparse, dense, random = _kernels(_ros3_sparse.symbolic(5, ring)), _kernels(), np.random.default_rng(9)
    used = np.zeros((5, 5))
    used[tuple(zip(*ring))] = 1
    rejected = 0
    for _ in range(100):
        y, trial, k1, J, hq2 = _state(random, 5)
        J = J * used - 1e3 * np.eye(5)  # decay on the diagonal: the sparse factors need no pivoting
        norm, count = _decide_compiled(sparse, y, trial, k1, J, hq2, 1e-3)
        assert (norm, count) == pytest.approx(_decide_compiled(dense, y, trial, k1, J, hq2, 1e-3), rel=1e-9)
        rejected += count
    assert 20 < rejected < 80


def test_c10_a_dense_step_between_sparse_steps_leaves_no_old_factors(monkeypatch):
    pytest.importorskip('numba')
    monkeypatch.setattr(reaction_backend, '_STAGE_LU', 'sparse')
    route = _ros3_numba.SPARSE_SOURCE
    assert route.count('    if _try_sparse(') == 1
    # After an odd number of rejections, the step uses the dense factors.
    monkeypatch.setattr(_ros3_numba, 'SPARSE_SOURCE', route.replace(
        '    if _try_sparse(', '    if counters[5] % 2 == 0 and _try_sparse('))
    for constants in (FAR_OFF, FAR_OFF | dict(ka=50.0, kb=10.0), FAR_OFF | dict(kb=10.0)):
        value, stats = _solve(_batch('compiled', constants))
        expected, reference = _solve(_batch('numpy', constants))
        np.testing.assert_allclose(value, expected, rtol=1e-9)
        assert stats.node_attempts == reference.node_attempts
        assert stats.lu_node_factors == stats.node_attempts


def test_c11_threads_do_not_change_the_bits():
    pytest.importorskip('numba')
    names = np.linspace(0, 1, 8)
    constants = {name: FAR_OFF[name] * (1 - names) + MILD[name] * names for name in FAR_OFF}
    value, stats = _solve(_batch('compiled', constants, N=8))
    threaded, expected = _solve(_batch('compiled', constants, N=8, reaction_threads=2))
    assert value.tobytes() == threaded.tobytes() and stats == expected


BOOLEAN = '(X > 0) * ka * X * Z - kb * Y'


@pytest.mark.parametrize('rate, constants', [
    (RATES['r'], dict(ka=200, kb=50)), (RATES['r'], dict(ka=np.int32(200), kb=np.full(1, 50))),
    (RATES['r'], dict(ka=np.float32(200), kb=np.float32(50))), (BOOLEAN, {}), (BOOLEAN, dict(ka=np.float32(200)))],
    ids=['integers', 'int32 and array', 'float32', 'Boolean', 'Boolean and float32'])
def test_c12_types_of_constants_and_rates(backend, rate, constants):
    value, stats = _solve(_batch(backend, FAR_OFF | constants, rates={'r': rate}))
    expected, reference = _solve(_batch('numpy', FAR_OFF))
    np.testing.assert_allclose(value, expected, rtol=1e-9)
    assert stats.node_attempts == reference.node_attempts


@pytest.mark.parametrize('splitting, constants', [('lie', {}), ('strang', dict(ka=50.0, kb=10.0, u=-1.0, v=0.0))],
                         ids=['lie', 'strang'])
def test_c13_column_with_operator_splitting(backend, splitting, constants):
    constants = FAR_OFF | constants
    model = Column(length=0.2, dx=0.1, tend=T, dt=T, w=0, ode_method='batched_stiff', reaction_backend=backend,
                   rtol=RTOL, atol=ATOL, splitting=splitting, non_negative_rates=False)
    for name, value in START.items():
        model.add_species(name, theta=1.0, init_conc=value, mobile=False)
    model.constants.update(constants)
    model.rates.update(RATES)
    model.dcdt.update(DCDT)
    value, _ = _solve(model)
    assert _units(value, _exact(constants)[:, None]) < 4


@pytest.mark.parametrize('clamp', ['X - K', 'X * Z / K - 1'], ids=['clamp', 'clamp with a product'])
def test_c15_a_model_with_a_clamped_rate(backend, clamp):
    # The clamped sink of X takes less than 0.2 units. The solver uses other code for models with such rates.
    rates, dcdt = RATES | dict(P=f'kp * where({clamp} > 0, {clamp}, 0)'), DCDT | dict(X='u - r - P')
    value, stats = _solve(_batch(backend, FAR_OFF | dict(kp=1e-3, K=0.1), rates=rates, dcdt=dcdt))
    assert _units(value[:, 0], _exact(FAR_OFF)) < 4
    assert stats.node_rejected > 0
