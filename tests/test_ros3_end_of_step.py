"""ROS3 repeats a step if its rates at the end are not those that it used, or if a species below atol outgrows the step.

The rules are tested with NumPy. The compiled backend must then take the same steps in each of these models.
The numbers of the models are chosen so that round-off does not change the steps. If a step ends exactly at a switch, it can.
"""
import numpy as np
import pytest

from porousmedialab import Batch, Column, Fixed, NoFlux, _ros3_numba, reaction_backend, rosenbrock
from porousmedialab.desolver import ODESolverError

RTOL, ATOL, LIMIT = 1e-3, 1e-6, 200
SWITCH = 'V * where(O > 0.5, 1, 0)'


def _batch(start, rates, dcdt, constants, *, backend='numpy', rtol=RTOL, **options):
    model = Batch(1.0, 1.0, ode_method='batched_stiff', reaction_backend=backend, rtol=rtol, atol=ATOL, **options)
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


COUNTS = ('node_attempts', 'node_accepted', 'node_repeated', 'node_crossing_unresolved', 'rhs_node_evals',
          'jac_node_evals', 'lu_node_factors')


def _counts(stats):
    return np.array([getattr(stats, name) for name in COUNTS])


def _units(value, exact):
    return np.max(np.abs(np.ravel(value) - exact) / (ATOL + RTOL * np.abs(exact)))


def _without_the_tests(monkeypatch):
    # A node goes back at its first rejection. Then it takes the steps that it took before the two tests existed.
    monkeypatch.setattr(rosenbrock, '_END_TRIES', 0)


def _switch(t0, V=0.1):
    """The rate of C ends when O falls below 0.5 at t0."""
    return dict(O=1.0, C=0.0), dict(W=SWITCH), dict(O='-c', C='W'), dict(V=V, c=0.5 / t0)


def _share(t0=0.7, s=1e-2, k=1e6):
    """Two sinks share the supply of B, and the larger sink ends at t0. B stays at a trace."""
    q, b0 = 0.01 * k, s / (1.01 * k)
    P = s * t0 / 1.01
    end = s / q + (b0 - s / q) * np.exp(-q * (1 - t0))
    model = (dict(O=1.0, B=b0, P=0.0, Q=0.0), dict(R1='k * B * where(O > 0.5, 1, 0)', R2='0.01 * k * B'),
             dict(O='-c', B='s - R1 - R2', P='R1', Q='R2'), dict(s=s, k=k, c=0.5 / t0))
    return model, np.array([0.5 / t0 * (2 * t0 - 1), end, P, s - P - end + b0])


def _fade(L=100.0, k=1e6):
    """A pair of rates holds A at K. The one that makes A fades with X, so that A falls at last."""
    return (dict(A=0.5 - 0.5 / k, X=0.0),
            dict(R='k * where(A > K, A - K, 0)', Q='k * exp(-L * X) * where(A < K, K - A, 0)'),
            dict(A='-s - R + Q', X='s2'), dict(k=k, K=0.5, L=L, s=0.5, s2=1.0))


def _growth(a=1e-7, mu=30.0):
    grown = a * np.exp(mu)
    return (dict(A=a), dict(R='mu * A * (1 - A)'), dict(A='R'), dict(mu=mu)), grown / (1 + grown - a)


def _hold(s=0.05, V=0.13):
    """O falls to the switch of its uptake and stays there. ROS3 needs thousands of steps for that."""
    return dict(O=0.51), dict(R=SWITCH), dict(O='s - R'), dict(s=s, V=V)


# A rate that ends or starts within the step.

@pytest.mark.parametrize('t0, attempts', [(0.46, 43), (0.7, 21), (0.85, 20)])
def test_e1_rate_that_ends_within_the_step(t0, attempts):
    value, stats = _solve(_batch(*_switch(t0)))
    assert _units(value[1], 0.1 * t0) < 1
    assert stats.node_attempts == pytest.approx(attempts, rel=0.15) and stats.node_crossing_unresolved == 0


@pytest.mark.parametrize('policy', ['allow', 'clip', 'raise'])
def test_e2_supply_goes_to_the_right_product(policy):
    model, exact = _share()
    value, stats = _solve(_batch(*model, negative_policy=policy))
    assert _units(value, exact) < 1 and stats.node_attempts < 60


def test_e3_pair_of_rates_that_fades():
    value, stats = _solve(_batch(*_fade()))
    assert _units(value[0], 0.0489378) < 1 and stats.node_attempts < 40


def test_e4_growth_from_a_trace():
    model, exact = _growth()
    value, stats = _solve(_batch(*model))
    assert _units(value, exact) < 1 and stats.node_attempts < 100


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
def test_e17_a_species_without_a_supply_keeps_the_slopes_of_the_start(backend):
    # B runs out. A gets its supply at 0.6, so the slopes at the end are looked up just above zero, but only for A.
    # The supply is far below atol, and B does not change A: nothing to repeat.
    if backend == 'compiled':
        pytest.importorskip('numba')
    model = _batch(dict(X=0.0, B=9.9e-7, A=0.0), {}, dict(X='1', B='-k * B', A='s * where(X > 0.6, 1, 0) - A'),
                   dict(k=100.0, s=1e-8), backend=backend)
    assert _solve(model)[1].node_attempts == 1


def test_e18_a_stage_of_a_repeated_step_may_pass_a_switch():
    # S starts at the switch and falls. A stage of a repeated step rises 1.3e-9 above it, and the rate Q is 0.1 there.
    # Q raises whole numbers, and NumPy has no negative whole powers of these.
    value, _ = _solve(_batch(
        dict(X=0.0, C=0.0, S=1e-6, T=0.0), dict(R='8e-6 * where(X < 0.96, 1, 0)', Q='10 ** where(S > 1e-6, -1, 0)'),
        dict(X='1', C='R', S='-1e-8 * exp(-((X - 0.7) / 0.04)**2)', T='1e-12 * Q'), {}))
    assert _units(value, np.array([1.0, 0.96 * 8e-6, 1e-6 - 4e-10 * np.sqrt(np.pi), 1e-12])) < 1


# What the tests cost, and where they are off.

def test_e5_a_quiet_step_costs_one_more_evaluation(monkeypatch):
    model = dict(A=1.0, B=0.0), dict(R='k * A'), dict(A='-R', B='R'), dict(k=0.1)
    value, stats = _solve(_batch(*model))
    assert (stats.node_attempts, stats.rhs_node_evals, stats.jac_node_evals, stats.lu_node_factors) == (1, 3, 1, 1)
    _without_the_tests(monkeypatch)
    assert value.tobytes() == _solve(_batch(*model))[0].tobytes()


def test_e6_the_next_step_uses_the_rates_at_the_end():
    _, stats = _solve(_batch(*_growth()[0]))
    assert stats.jac_node_evals < stats.node_attempts + 5
    assert stats.rhs_node_evals < 2 * stats.node_attempts + stats.node_accepted + 5


def test_e7_a_node_that_does_not_end_goes_back(monkeypatch):
    # With a ramp, this model needs 29 attempts and does not go back.
    monkeypatch.setattr(rosenbrock, '_RAMPS', False)
    value, stats = _solve(_batch(*_hold()))
    _without_the_tests(monkeypatch)
    without, before = _solve(_batch(*_hold()))
    assert value.tobytes() == without.tobytes()
    assert stats.node_repeated == before.node_repeated == 1
    assert before.node_attempts < stats.node_attempts <= before.node_attempts + LIMIT


def test_e8_the_limit_grows_with_the_number_of_steps(monkeypatch):
    # The switch needs 21 attempts, and 39 with the smaller rtol, which allows ten times more.
    monkeypatch.setattr(rosenbrock, '_END_TRIES', 10)
    for rtol, right in ((1e-3, False), (1e-6, True)):
        value, stats = _solve(_batch(*_switch(0.7), rtol=rtol))
        assert (_units(value[1], 0.07) < 1) == right and stats.node_repeated == (not right)


def _column(mobile, backend='numpy'):
    transport = dict(D=0.01, top=Fixed(1e-8), bottom=NoFlux(), init_conc=0.0) if mobile else dict(
        mobile=False, init_conc=1e-8)
    model = Column(1.0, 0.1, 10.0, 10.0, 1.0 if mobile else 0.0, ode_method='batched_stiff', reaction_backend=backend)
    model.add_species('A', theta=1.0, **transport)
    model.add_species('P', theta=1.0, init_conc=0.0, mobile=False)
    model.constants['mu'] = 2.0
    model.rates['R'] = 'mu * A'
    model.dcdt.update(A='R', P='R')
    return model


def test_e9_growth_of_a_transported_species_is_not_followed(monkeypatch):
    # The reaction step does not see that the flow carries A away. It would follow a growth by exp(20).
    value, stats = _solve(_column(mobile=True))
    assert stats.node_attempts == stats.node_accepted == 11
    _without_the_tests(monkeypatch)
    assert value.tobytes() == _solve(_column(mobile=True))[0].tobytes()


def test_e9_a_node_with_such_a_species_is_left_out():
    model = _column(mobile=True)
    model.add_species('B', theta=1.0, mobile=False, init_conc=1e-8)
    model.dcdt['B'] = 'mu * B'
    assert _solve(model)[1].node_attempts == 11


def test_e10_growth_of_an_attached_species_is_followed():
    # Exact: 4.85. Below its atol, the tolerances do not limit the error of A. Without the rule, A ends near zero.
    value, _ = _solve(_column(mobile=False))
    assert (value[0] > 2.0).all()


# These rates have no value where X is above 1.
INVALID = ['where(X > 1, log(1 - X), 1)', '1 / where(X > 1, 0, 1)']


def _invalid(rate=INVALID[1], V=(0.1, 0.0), t0=(0.7, 0.7), x=(0.0, 1.5)):
    """The rate of C ends at t0. In the second cell, X ends above 1."""
    start, rates, dcdt, _ = _switch(0.7)
    return (start | dict(X=0.0, D=0.0), rates | dict(R=rate), dcdt | dict(X='x', D='R'),
            dict(V=np.array(V), c=0.5 / np.array(t0), x=np.array(x)))


@pytest.mark.parametrize('cells', [
    dict(V=(0.1, 0.0)), dict(V=(0.0, 0.0)), dict(V=(0.1, 0.1), t0=(0.7, 0.3), x=(0.0, 1.01))],
    ids=['one ends at once', 'both end at once', 'one ends earlier'])
@pytest.mark.parametrize('rate', INVALID)
def test_e11_a_rate_without_a_value_at_the_end_rejects_nothing(rate, cells):
    cells = dict(V=(0.1, 0.0), t0=(0.7, 0.7), x=(0.0, 1.5)) | cells
    value, stats = _solve(_batch(*_invalid(rate, **cells), N=2))  # no later step needs the rate of the second cell
    assert _units(value[1], np.multiply(cells['V'], cells['t0'])) < 1
    single = [_batch(*_invalid(rate, **{name: both[k:k + 1] for name, both in cells.items()})) for k in range(2)]
    np.testing.assert_array_equal(_counts(stats), sum(_counts(_solve(model)[1]) for model in single))


@pytest.mark.parametrize('rate', INVALID)
def test_e11_a_rate_without_a_value_costs_nothing(rate):
    _, stats = _solve(_batch(*_invalid(rate, V=(0.0,), t0=(0.7,), x=(1.5,))))
    assert (stats.node_attempts, stats.rhs_node_evals, stats.jac_node_evals, stats.lu_node_factors) == (1, 3, 1, 1)


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
def test_e11_the_next_step_reports_a_rate_without_a_value(backend):
    if backend == 'compiled':
        pytest.importorskip('numba')
    model = dict(A=1.0, X=0.0, D=0.0), dict(R='k * A * A', Q=INVALID[1]), dict(A='-R', X='3', D='Q'), dict(k=100.0)
    with pytest.raises(ODESolverError, match='nonfinite_base_rhs'):
        _solve(_batch(*model, backend=backend))


# One model with all kinds of rates. The constants of a cell select some of them.
NET = (dict(F='s * where(O > 0.5, on, off)', G='mu * A', R='V * A / (K + A)', S='k * A * A',
            H='h * where(A > 1e-7, A - 1e-7, 0)', U='u * B', Z='z * where(P > 0, 1, 0)'),
       dict(A='F + G - R - S - H', O='-0.7', P='R + S + H - Z', B='R + S + H - U'))
NONE = dict(s=0.0, on=1.0, off=1.0, mu=0.0, V=0.0, K=1e-7, k=0.0, h=0.0, u=0.0, z=0.0)
T0 = 0.5 / 0.7
CELL = {  # policy, start of A, constants, exact ends of A, P and B, attempts
    'two sinks': ('strict', 1e-5, dict(s=0.003, V=500.0, K=5e-8, k=1e4), (0, 0.00301, 0.00301), 95),
    'late supply': ('clip', 0.0, dict(s=1e-4, on=0.0, V=10.0, K=1e-5), (0, 1e-4 * (1 - T0), 1e-4 * (1 - T0)), 26),
    'late trace': ('allow', 1e-7, dict(s=2e-6, on=0.0, V=1e5, K=5e-7),
                   (0, 1e-7 + 2e-6 * (1 - T0), 1e-7 + 2e-6 * (1 - T0)), 37),
    'growth': ('clip', 1e-9, dict(mu=5.0), (1e-9 * np.exp(5), 0, 0), 12),
    'growth at K': ('clip', 1e-7, dict(mu=2.0, h=1e4), (1.0002e-7, 2.0002e-7, 2.0002e-7), 10),
    'growth and sink': ('clip', 1e-5, dict(s=1e-6, on=0.0, mu=20.0, V=200.0),
                        (0, 1e-5 + 1e-6 * (1 - T0), 1e-5 + 1e-6 * (1 - T0)), 57),
    'used up twice': ('clip', 5e-7, dict(V=2000.0, K=2e-6, u=200.0), (0, 5e-7, 0), 17),
    'no slope': ('allow', 1e-7, dict(V=20.0, K=5e-8, z=10.0), (0, 0, 1e-7), 35)}
# These cells run out of attempts. They give up one test after the other, and the results can be wrong.
FAIL = {'growth': ('clip', 1e-7, dict(V=5000.0, K=1e-8, z=0.2), 20, 3, 61),
        'curved': ('strict', 0.5, dict(s=2.0, off=0.0, V=0.0, k=5e4, mu=0.0), 80, 2, 201)}


def _net(cells, policy, backend='numpy', **options):
    if policy == 'strict':
        policy, options = 'raise', options | dict(negative_tol=0.0)
    constants = {name: np.array([(NONE | cell)[name] for _, cell in cells]) for name in NONE}
    start = dict(A=np.array([a for a, _ in cells]), O=1.0, P=0.0, B=0.0)
    return _batch(start, *NET, constants, backend=backend, N=len(cells), negative_policy=policy, **options)


@pytest.mark.parametrize('name', CELL)
def test_e12_one_kind_of_rates_after_the_other(name):
    policy, a, constants, exact, attempts = CELL[name]
    value, stats = _solve(_net([(a, constants)], policy))
    assert _units(value[[0, 2, 3], 0], np.array(exact)) < 1
    assert stats.node_attempts == pytest.approx(attempts, rel=0.15) and stats.node_repeated == 0


@pytest.mark.parametrize('name', FAIL)
def test_e13_a_cell_gives_up_one_test_after_the_other(name):
    policy, a, constants, limit, repeats, attempts = FAIL[name]
    _, stats = _solve(_net([(a, constants)], policy, ode_max_substeps=limit))
    assert stats.node_repeated == repeats and stats.node_attempts == pytest.approx(attempts, rel=0.1)


# Cells and backends.

CELLS = {'quiet': dict(V=0.0), 'switch': {}, 'late': dict(c=0.6), 'holds': dict(V=0.13, c=0.05, u=1.0, o=0.51)}


def _cells(names):
    values = [dict(V=0.1, c=0.7, u=0.0, o=1.0) | CELLS[name] for name in names]
    constants = {key: np.array([value[key] for value in values]) for key in values[0]}
    start = dict(O=constants.pop('o'), C=1.0)
    return start, dict(W=SWITCH), dict(O='c * (2 * u - 1) - u * W', C='W'), constants


@pytest.mark.parametrize('backend, threads, order', [
    ('numpy', 1, [0, 1, 2, 3]), ('numpy', 1, [3, 1, 0, 2]), ('compiled', 2, [3, 1, 0, 2])])
def test_e14_a_cell_does_not_depend_on_its_neighbours(backend, threads, order):
    if backend == 'compiled' and pytest.importorskip('numba').config.NUMBA_NUM_THREADS < threads:
        pytest.skip('needs two threads')
    names = [list(CELLS)[k] for k in order]
    single = [_solve(_batch(*_cells([name]), backend=backend)) for name in names]
    value, stats = _solve(_batch(*_cells(names), backend=backend, N=4, reaction_threads=threads))
    np.testing.assert_array_equal(value, np.concatenate([one for one, _ in single], axis=1))
    np.testing.assert_array_equal(_counts(stats), sum(_counts(one) for _, one in single))


def _mineral():
    """Fe and S stay at the solubility product K, and a switch ends the supply of S."""
    return (dict(Fe=1.0, S=1.0 + 1e-9, M=0.2, O=1.0),
            dict(R='k * (Fe * S - K)', D='k * M * (K - Fe * S)', F='v * where(O > 0.5, 1, 0)'),
            dict(Fe='u - R + D', S='F - R + D', M='R - D', O='-c'), dict(k=1e5, K=1.0, u=1.5, v=0.5, c=0.7))


MODELS = {'share': _share()[0], 'fade': _fade(), 'mineral': _mineral(), 'hold': _hold(),
          'invalid': _invalid(V=(0.0,), t0=(0.7,), x=(1.5,))}


def _model(name, backend):
    if name == 'column':
        return _column(True, backend)
    if name == 'long hold':  # 417 attempts. The smaller rtol allows more than 200 before the cell goes back.
        return _batch(*_hold(s=0.02, V=0.0343), backend=backend, rtol=1e-4)
    if name in FAIL:
        policy, a, constants, limit, *_ = FAIL[name]
        return _net([(a, constants)], policy, backend, ode_max_substeps=limit)
    if name in ('clip', 'allow', 'strict'):
        return _net([cell[1:3] for cell in CELL.values() if cell[0] == name], name, backend)
    return _batch(*MODELS[name], backend=backend)


@pytest.mark.parametrize('model, factors', [
    *[(name, factors) for factors in ('dense', 'sparse') for name in ('clip', 'allow', 'strict', *FAIL)],
    ('share', 'dense'), ('fade', 'sparse'), ('mineral', 'dense'), ('mineral', 'sparse'), ('hold', 'auto'),
    ('long hold', 'auto'), ('invalid', 'auto'), ('column', 'auto')])
def test_e15_both_backends_take_the_same_steps(monkeypatch, model, factors):
    pytest.importorskip('numba')
    monkeypatch.setattr(reaction_backend, '_STAGE_LU', factors)
    (expected, reference), (value, stats) = (_solve(_model(model, backend)) for backend in ('numpy', 'compiled'))
    np.testing.assert_allclose(value, expected, rtol=1e-8, atol=1e-12)
    if model in FAIL:  # the compiled first pass does not count the thresholds that it passes: one strict pass more
        assert stats.node_repeated == reference.node_repeated + 1
        monkeypatch.setattr(rosenbrock, '_RAMPS', False)  # without this pass, the steps are the same
        reference, stats = (_solve(_model(model, backend))[1] for backend in ('numpy', 'compiled'))
    np.testing.assert_array_equal(_counts(stats), _counts(reference))


# In a step, no species can lose more than it has. Its sinks slow down instead.
# slopes[i, j]: change of dcdt of i with j.
STOCK = {  # slopes, stocks, miss, changes
    'the product loses the rest': ([[-1, 0], [1, 0]], [1, np.inf], [-4, 0], [-1, -3]),
    'one after the other': ([[-1, 1], [-1, 0]], [1, 1], [0, -3], [-1, -1]),
    'not a sink that slows down': ([[-1, -1], [-1, 0]], [1, 1], [0, -3], [3, -6])}


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
@pytest.mark.parametrize('name', STOCK)
def test_e16_no_species_loses_more_than_it_has(name, backend):
    slopes, stock, miss, expected = (np.array(value, dtype=float) for value in STOCK[name])
    change = np.linalg.solve(np.eye(2) - slopes, miss)
    if backend == 'numpy':
        change = rosenbrock._bounded(np.eye(2), slopes, miss, change, stock, rosenbrock._Work())
    else:  # the template as plain Python
        scope = dict(np=np, jit=lambda f: f, parallel_jit=lambda f: f, prange=range)
        exec(_ros3_numba.SOURCE.replace('from porousmedialab._ros3_power import _npow', ''), scope)
        scope['_bounded'](slopes, 1.0, miss, change, stock, np.zeros(10, dtype=int))
    np.testing.assert_allclose(change, expected, atol=1e-12)
