"""Species that rest far below atol between a supply and a fast sink, in a monolithic column step."""

import copy
from math import erf, exp, expm1, log, pi, sqrt
import pickle
import re
import warnings

import numpy as np
import pytest

from porousmedialab import Column, Fixed, NoFlux, Reservoir, _monolithic, _monolithic_checks, reaction_backend
from porousmedialab.lab import MonolithicSolverError, NegativeConcentrationError
from tests import test_monolithic_crossing as crossing, test_monolithic_cycles as cycles
from tests.test_monolithic_depletion import _column, _refill_functions, _run, backend  # noqa: F401

POLICIES = pytest.mark.parametrize('policy', ('clip', 'raise'))


def _box(backend, policy, species, rates, dcdt, constants, **options):  # noqa: F811
    """One column step of 1 in two equal nodes without transport."""
    return _column(backend, species, rates, dcdt, constants, solids=tuple(species), nodes=2, dt=1.0,
                   negative_policy=policy, **options)


def _units(column, expected):
    return max(float(np.max(np.abs(column.profiles[name] - value) / (1e-6 + 1e-3 * np.abs(value))))
               for name, value in expected.items())


def _attempts(column):
    return column.monolithic_solver_stats.attempts


@pytest.fixture(autouse=True)
def _no_repeat_without_checks():
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        yield


# 1. A supply that a fast sink takes at once. 4.37.1 jumps around zero with 'clip': 315 attempts, or a stop from k = 1e7 on.
@POLICIES
@pytest.mark.parametrize('k', (1e5, 1e7, 1e9))
def test_a_fast_sink_passes_the_supply_on(backend, policy, k):  # noqa: F811
    column = _run(_box(backend, policy, dict(B=0.0, P=0.0), dict(R='k * B'), dict(B='s - R', P='R'), dict(s=1e-4, k=k)))
    assert _units(column, dict(P=1e-4)) < 0.1 and _attempts(column) <= 10


# 2. Fast diffusion between a supply at the top and a sink below. 4.37.1 puts P up to 294 units off with 'raise' and 163 with
# 'clip'. P after 5 steps from Radau at rtol 1e-9, atol 1e-13; the first sink node takes all.
@POLICIES
def test_products_appear_at_the_right_depth(backend, policy):  # noqa: F811
    x = np.linspace(0.0, 1.0, 11)
    column = Column(1.0, 0.1, 5.0, 1.0, streaming=True, ode_method='batched_stiff', coupling='monolithic',
                    reaction_backend=backend, negative_policy=policy)
    column.add_species('A', theta=1.0, D=5.0, init_conc=0.0, top=NoFlux(), bottom=NoFlux())
    column.add_species('P', theta=1.0, init_conc=0.0, mobile=False)
    column.constants.update(s=np.where(x < 0.3, 0.02, 0.0), V=np.where(x > 0.55, 0.1, 0.0))
    column.rates['R'] = 'V * A / (1e-7 + A)'
    column.dcdt.update(A='s - R', P='R')
    _run(column, 5)
    expected = np.zeros(11)
    expected[6:9] = 2.4805223981e-1, 2.4698794160e-4, 1.2343191246e-7
    assert _units(column, dict(P=expected)) < 1.0 and _attempts(column) <= 80


# 3. One of two sinks ends inside the step. 4.37.1 gives its supply to the wrong product: 125 and 222 units.
@POLICIES
@pytest.mark.parametrize('end', (0.5, 0.7))
def test_a_sink_that_ends_leaves_the_supply_to_the_other_one(backend, policy, end):  # noqa: F811
    s, k = 1e-3, 1e6
    column = _run(_box(
        backend, policy, dict(O=1.0, B=s / (1.01 * k), P=0.0, Q=0.0),
        dict(R1='k * B * where(O > 0.5, 1, 0)', R2='0.01 * k * B'), dict(O='-c', B='s - R1 - R2', P='R1', Q='R2'),
        dict(s=s, k=k, c=0.5 / end)))
    first = s * end / 1.01
    assert _units(column, dict(P=first, Q=s - first)) < 1.0


# The strong sink ends, and a first-order and a second-order sink share the supply. Without the test of the supply at rest or
# without the test of a step that ends below zero, L is 226 units off. 4.37.1 stops with 'clip' and is 226 units off with 'raise'.
# With 'allow', B has no slope below zero, but it stays above zero. So the limit of 50 rejections does not count here.
@pytest.fixture
def no_forecast(monkeypatch):
    """The compiled driver is a text with this limit in it, and the text is kept."""
    monkeypatch.setattr(_monolithic_checks, 'FORECAST_LIMIT', 0)
    _monolithic_checks.driver.cache_clear()
    yield
    monkeypatch.undo()
    _monolithic_checks.driver.cache_clear()


@pytest.mark.parametrize('policy', ('clip', 'raise', 'allow'))
def test_two_sinks_share_the_supply_after_a_stronger_one_ends(backend, policy, request):  # noqa: F811
    s, l, q, end = 1e-3, 1e5, 1e14, 0.6
    column = _box(
        backend, 'raise', dict(O=1.0, B=0.0, P=0.0, Q=0.0),
        dict(R='where(O > 0.5, 0.1, 0) * B / (5e-10 + B)', L='l * B', S='q * B**2'),
        dict(O='-c', B='s - R - L - S', P='L', Q='S'), dict(s=s, l=l, q=q, c=0.5 / end))
    column.species['B']['negative_policy'] = policy
    if policy == 'allow':
        request.getfixturevalue('no_forecast')
    _run(column)
    b = (-l + sqrt(l * l + 4.0 * q * s)) / (2.0 * q)
    assert _units(column, dict(P=l * b * (1.0 - end), Q=q * b * b * (1.0 - end))) < 1.0


# 4. Growth by the own rate from 1e-8. 4.37.1 ends at 0 after 2 attempts.
@POLICIES
def test_growth_from_far_below_atol(backend, policy):  # noqa: F811
    column = _run(_box(backend, policy, dict(A=1e-8), dict(R='mu * A * (1 - A)'), dict(A='R'), dict(mu=14.0)))
    np.testing.assert_allclose(column.profiles['A'], 1e-8 * exp(14.0) / (1.0 + 1e-8 * (exp(14.0) - 1.0)), rtol=5e-2)


# 5. A second-order sink has no slope at zero. 4.37.1 ends 275 units off after 3,231 attempts, and 48 after 1,485.
@pytest.mark.parametrize('policy, q', (('clip', 1e4), ('raise', 1e3)))
def test_a_second_order_sink_does_not_take_too_much(backend, policy, q):  # noqa: F811
    s, k = 1e-4, 1e12
    column = _run(_box(backend, policy, dict(B=0.0, P=0.0, Q=0.0), dict(R1='k * B**2', R2='q * B'),
                       dict(B='s - R1 - R2', P='R1', Q='R2'), dict(s=s, k=k, q=q)))
    b = (-q + sqrt(q * q + 4.0 * k * s)) / (2.0 * k)
    assert _units(column, dict(P=k * b * b, Q=q * b)) < 1.0 and _attempts(column) <= 20


# 6. A rate beside a species at rest switches off in the last part of a step. 4.37.1 ends 3.4 and 3.3 units off.
@pytest.mark.parametrize('V', (1e-3, 1e-1))
def test_a_rate_that_switches_off_beside_a_species_at_rest(backend, V):  # noqa: F811
    column = _run(_box(
        backend, 'raise', dict(O=1.0, B=0.0, P=0.0, C=0.0), dict(R='1e6 * B', W='V * where(O > 0.5, 1, 0)'),
        dict(O='-c', B='1e-4 - R', P='R', C='W'), dict(V=V, c=0.5 / 0.75)))
    assert _units(column, dict(P=1e-4, C=0.75 * V)) < 1.0


def test_backends_take_the_same_steps_beside_a_ramp():
    """A step that the checks at its end reject starts again with the ramp as it was at its start."""
    if not reaction_backend.available():
        pytest.skip('compiled backend unavailable')
    columns = [_run(_box(
        backend, 'clip', dict(O=1.0, B=0.0, P=0.0, Q=0.0), dict(R='k * B * where(O > 0.5, O - 0.5, 0)', S='0.01 * k * B'),
        dict(O='-c', B='s - R - S', P='R', Q='S'), dict(s=1e-3, k=1e6, c=0.5 / 0.8))) for backend in ('numpy', 'compiled')]  # noqa: F811
    assert _attempts(columns[0]) == _attempts(columns[1])
    for name in columns[0].species:
        np.testing.assert_allclose(columns[0].profiles[name], columns[1].profiles[name], rtol=1e-9, atol=1e-15)


def test_a_rate_of_a_fixed_value_does_not_repeat_a_step(backend):  # noqa: F811
    """The same rate takes O only in the first node, where O is fixed, so nothing can go wrong."""
    attempts = []
    for V in (0.0, 10.0):
        column = _column(backend, dict(X=1.0, B=0.0, P=0.0, O=1.0), dict(R='1e6 * B', W='V * where(X > 0.5, 1, 0)'),
                         dict(X='-c', B='1e-4 - R', P='R', O='-W'), dict(V=np.array([V, 0.0, 0.0, 0.0, 0.0]), c=0.5 / 0.75),
                         solids=('X', 'B', 'P'), dt=1.0, D=1e-3, top='fixed', negative_policy='raise')
        attempts.append(_attempts(_run(column)))
    assert attempts[0] == attempts[1]


# 7. A pulse of supply. 4.37.1 steps over it in three of the four models: 262 to 470 units.
@POLICIES
@pytest.mark.parametrize('t0', (0.37, 0.6))
@pytest.mark.parametrize('w', (0.02, 0.05))
def test_a_pulse_of_supply_is_found(backend, policy, t0, w):  # noqa: F811
    column = _run(_box(backend, policy, dict(B=0.0, P=0.0), dict(I='1e-2 * exp(-((TIME - t0) / w)**2)', R='1e6 * B'),
                       dict(B='I - R', P='R'), dict(t0=t0, w=w)))
    amount = 1e-2 * w * sqrt(pi) / 2.0 * (erf((1.0 - t0) / w) + erf(t0 / w))
    assert _units(column, dict(P=amount)) < 1.0


# TIME itself changes by more than half of its size in the first step. That counts only where it meets a species.
@pytest.mark.parametrize('rate, expected', (
    ('k * B', [None] * 4), ('k * B * (2 + sin(TIME * 0.157))', [None] * 4), ('k * B * where(TIME >= 0, 1, 2)', [None] * 4),
    ('k * B * (2 + k**(-1) * sin(TIME * 0.157))', [None] * 4),
    ('k * B * (2 + cos(TIME * 1.2 + 2.5))', [0.1, None, 0.1, 0.1]), ('k * B * (20 + cos(TIME * 1.2 + 2.5))', [0.1, None, 0.1, 0.1]),
    ('k * B * where(TIME < 2.5, 1, 0)', [None, None, 0.1, None]), ('k * B * TIME', [0.1, None, None, None]),
    ('k * B * TIME**2', [0.1, 0.1, 0.1, None]), ('k * TIME / 8e10', [0.1, None, None, None])))
def test_only_a_supply_that_changes_limits_the_step(rate, expected, monkeypatch):
    column = _box('numpy', 'raise', dict(B=0.0, P=0.0), dict(R=rate), dict(B='s - R', P='R'), dict(s=1e-4, k=np.int64(10**6)))
    limits, step_limit = [], _monolithic_checks.step_limit
    monkeypatch.setattr(_monolithic_checks, 'step_limit', lambda *args: limits.append(step_limit(*args)) or limits[-1])
    _run(column, 4)
    assert limits == expected


# If the steps of dt / 10 do not finish, the column step is solved again as if there were no limit for TIME: with 12 attempts the
# steps are too many, in the next two models the solver needs a later pass, and in the last two a mineral crosses its threshold
# again and again. The repeats of 'cycle' have too few attempts for the short steps, and those of 'open cycle' do not settle.
def _with_clock(column):
    column.add_species('X', theta=1.0, init_conc=0.0, mobile=False, atol=1e-6, negative_policy='allow')
    column.constants.update(omega=19.0, amp=1e-8)
    column.dcdt['X'] = 'amp * (1 + sin(omega * TIME))'
    return column


def _step_supply(backend, policy):  # noqa: F811
    return _box(backend, policy, dict(A=1.0), {}, dict(A='where(TIME < 0.5, 1e-3, 2e-3)'), {}, ode_max_substeps=12)


@pytest.mark.parametrize('build', (
    lambda b: _step_supply(b, 'allow'), lambda b: _step_supply(b, 'clip'),
    lambda b: _step_supply(b, 'raise'),
    lambda b: crossing._supplied_beside_a_ramp(b, *crossing.ENDS, 30),
    lambda b: crossing._supplied_beside_a_ramp(b, *crossing.ENDS, 14),
    lambda b: _with_clock(cycles._mineral(b, cycles._DISSOLVE, ode_max_substeps=61)),
    lambda b: _with_clock(cycles._mineral(b, cycles._OPEN, ode_max_substeps=400))),
    ids=('allow', 'clip', 'raise', 'raise pass', 'last pass', 'cycle', 'open cycle'))
def test_a_step_that_the_limit_stops_is_solved_as_if_there_were_none(backend, build, monkeypatch):  # noqa: F811
    def run():
        column = build(backend)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', RuntimeWarning)
            return column, column.step(1.0), [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]

    column, new, messages = run()
    monkeypatch.setattr(_monolithic_checks, 'step_limit', lambda *args: args[5])
    alone, old, expected = run()
    assert re.search('without the limit of dt / 10.*Increase ode_max_substeps', messages[0]) and messages[1:] == expected
    for name in column.species:
        np.testing.assert_array_equal(column.profiles[name], alone.profiles[name])
    assert (new.rate_amounts, new.reaction_amounts) == (old.rate_amounts, old.reaction_amounts)
    new, old = new.monolithic_solver_stats, old.monolithic_solver_stats
    spent = new.failed_attempts + new.discarded_attempts - old.failed_attempts - old.discarded_attempts
    assert 0 < spent == new.attempts - old.attempts
    assert new.unresolved_cycles == old.unresolved_cycles


@pytest.mark.parametrize('end, solves, failed, discarded, message', (
    ('finished', 1, (0, 0), (0, 0), None), ('settled', 2, (0, 0), (1, 3), None),
    ('attempt_limit', 2, (1, 3), (0, 0), 'attempt_limit'), ('refused', 2, (0, 0), (1, 5), 'negative concentration'),
    ('no repeat finishes', 3, (0, 0), (2, 6), 'a rate kept crossing its threshold'),
    ('stays open', 3, (0, 0), (2, 208), 'a rate kept crossing its threshold')))
def test_every_end_of_the_solve_with_the_limit(end, solves, failed, discarded, message):
    """Only a result that settles ends the step. All other work is counted as failed or discarded, and nothing is left open."""
    column, visited, good, refused = cycles._mineral('numpy'), [], cycles._fake_result(), cycles._fake_result(attempts=5)

    def level(factor, limit=None):
        def run(_, crossing_limit, cycle_limit):
            visited.append((factor, limit))
            assert crossing_limit == 24
            if limit is None or end == 'finished':
                return good
            if end == 'refused':
                return refused
            if factor == 1.0 or end == 'no repeat finishes':
                cycles._stop('attempt_limit' if end == 'attempt_limit' or factor < 1.0 else 'cycle')
            return cycles._fake_result(attempts=205, accepted_steps=200, turns=17 if end == 'stays open' else 0)
        return run, [(np.array([0.0]), 24), (np.array([-np.inf]), -1)], None

    def check_result(out):
        if out is refused:
            raise NegativeConcentrationError('below zero')

    advance, passes, _ = level(1.0)
    out, given_up, later, crossing_limit, capped = column._monolithic_solve(0.1, advance, passes, (0.01,), level, check_result)
    first = [(1.0, 0.1), (0.01, 0.1)][:1 if end in ('finished', 'attempt_limit', 'refused') else 2]
    assert visited == first + [(1.0, None)] * (message is not None) and len(visited) == solves
    stats = out.stats
    assert (stats.failed_solves, stats.failed_attempts) == failed and (stats.discarded_solves, stats.discarded_attempts) == discarded
    assert stats.attempts == failed[1] + discarded[1] + (205 if end == 'settled' else 4)
    assert (stats.unresolved_cycles, later, crossing_limit, capped) == (0, None, 24, False)
    assert (given_up is None) == (message is None)
    if message is not None:
        with pytest.warns(RuntimeWarning, match=f'^monolithic solver: {message}. The step was solved again without the limit'):
            column._warn_monolithic_repeat(given_up, 'limit')


# 8. Without a tolerance below zero, the solver keeps no slope at zero for A and B. In the first model B passes zero again and
# again, so the test of the supply at rest has a limit there. The attempts depend on round-off: 237 to 3,202 in 500 variants with
# numbers changed by 1e-12 of their size, and more than 8,400 without the limit. The second one needs this test: 811 attempts without
# it. 4.37.1 stops there, because B ends below zero.
@pytest.mark.parametrize('top, atol, max_step, attempts', ((Fixed, 2e-8, 0.07, 5000), (NoFlux, 4e-7, None, 100)), ids=('fixed', 'closed'))
def test_a_fast_pair_without_a_tolerance_below_zero(backend, top, atol, max_step, attempts):  # noqa: F811
    x = np.linspace(0.0, 1.0, 5)
    column = Column(1.0, 0.25, 0.5, 0.5, streaming=True, ode_method='batched_stiff', coupling='monolithic', max_step=max_step,
                    reaction_backend=backend, negative_policy='raise', negative_tol=0.0)
    for name, D, start, size in (('A', 0.47, 1e-8 * (1.0 + x), atol), ('B', 0.13, 3e-8 * (1.9 - x), 1.5e-7)):
        column.add_species(name, theta=1.0, D=D, init_conc=start, top=Fixed(start[0]) if top is Fixed else NoFlux(), bottom=NoFlux(), atol=size)
    column.add_species('P', theta=1.0, init_conc=0.0, mobile=False, atol=2e-8, negative_policy='clip')
    column.constants.update(k=4.5e12, j=3.6e5, q=1.17e3, z=2.34e4, s=1.4e-4 * (0.1 + x * x))
    column.rates.update(R='k * A**2', U='j * B', V='q * B', W='z * A')
    column.dcdt.update(A='s - 2 * R + 2 * U - W', B='R - U - V', P='2 * V + W')
    assert _attempts(_run(column)) < attempts


# 9. No reaction runs backwards for a deficit. Only the supply of the species fills it.
def test_a_regulator_makes_no_product_of_a_deficit(backend):  # noqa: F811
    """A runs out, and it only slows R down. R cannot pass V in this step, and the exact P is 8.55213e-6."""
    column = _box(backend, 'clip', dict(A=1e-4, X=1.0, P=0.0), dict(R='V * X * exp(-A / K)'), dict(A='s - k * A', X='-R', P='R'),
                  dict(k=100.0, V=1e-5, K=1e-10, s=1e-11))
    amount = column.step(1.0).rate_amounts['R']
    assert _units(column, dict(P=8.55213e-6)) < 1.0 and 0.0 < amount <= 1e-5 and column.profiles['P'].max() <= 1e-5


@pytest.mark.parametrize('start', (1e-3, 0.0))
def test_a_sink_that_switches_on_does_not_pay_for_the_one_before(backend, start):  # noqa: F811
    """R leaves a deficit of A, and then W takes over. Without a tolerance below zero for P, a negative amount of W would end the run."""
    column = _box(backend, 'raise', dict(A=1e-4, Q=0.0, P=start), dict(R='where(A > limit, k * A, 0)', W='where(A > limit, 0, r * A)'),
                  dict(A='s - R - W', Q='R', P='W'), dict(k=100.0, r=10.0, s=1e-11, limit=1e-10),
                  **({} if start else dict(negative_tol=0.0)))
    column.species['A']['negative_policy'] = 'raise' if start else 'clip'
    amounts = column.step(1.0).rate_amounts
    assert min(amounts.values()) >= 0.0 and column.profiles['P'].min() >= start
    assert _units(column, dict(P=start, Q=1e-4)) < 1.0


@pytest.mark.parametrize('top', (None, 'fixed', 'reservoir'))
def test_the_mass_balance_closes_with_deficits(backend, top):  # noqa: F811
    column = _column(backend, dict(A=1e-2, B=0.0, P=0.0), dict(R='V * A / (1e-9 + A)', Q='1e7 * B'),
                     dict(A='-R', B='R - Q', P='Q'), dict(V=0.05), solids=('P',), nodes=5, dt=1.0, D=1e-3, height=0.2,
                     top=top, negative_policy='raise')
    column.step(1.0)
    for budget in column.mass_balance().species.values():
        assert abs(budget.residual) < 1e-16


def _numpy_filled(h, transport, reservoir, program, constants, Y, start, band):
    """Return the state, rates and slopes after the fill, what the fill takes back from the right-hand sides, and the covered deficits."""
    part, _, new, (rate, _, slopes, _), covered = _monolithic._numpy_fill(
        h, transport, reservoir, program, constants, np.arange(transport.N), Y, start, band, None, True)
    return new, rate, slopes, part.rhs_const, covered


def _compiled_filled(column, h, transport, reservoir, program, constants, Y, start, floor):
    """The same from the compiled code. It works in place, so its way back is checked here too."""
    (F, Fc, J, states), shape = start, Y.T.shape
    reaction_backend.prepare(column)
    compiled, inputs = _refill_functions(column, program, constants)
    system = (transport.diag_t, transport.sub_t, transport.sup_t, transport.rhs_const, transport.pinned, reservoir.pinned_eff,
              transport.L_face, transport.R_face, reservoir.res_idx, reservoir.S, reservoir.m0, reservoir.den, reservoir.alpha,
              reservoir.Wirr)
    new, rate, slopes = Y.T.copy(), F.T.copy(), J.copy()
    opening = *(np.empty(shape) for _ in range(3)), np.empty(shape[0], bool), np.empty(shape[0], bool), np.empty(shape, bool)
    loss = np.empty_like(Y), np.empty_like(reservoir.S)
    read, tangent = states[0].T.copy(), (states[0] if states[1] is None else states[1]).T.copy()
    held, m = (tangent != read).any(axis=1), len(reservoir.S)
    border = reservoir.eps, np.zeros((*shape, m)), np.zeros((m, shape[1]))
    compiled['res_refresh_jac'](slopes, transport.pinned, reservoir.res_idx, *border)
    state = new, rate, slopes, tangent, held, *border[1:]
    before = [part.copy() for part in state]
    compiled['_fill'](h, new, *inputs, -1, rate, Fc.T.copy(), slopes, compiled['_new_band'](floor, -floor[2:], shape[0]), system, border,
                      read, tangent, held, np.empty(2), opening, loss)
    filled = [part.copy() for part in state]
    compiled['_take_back'](True, new, rate, *inputs, -1, slopes, system, border, tangent, held, np.empty(2), opening)
    assert not np.array_equal(filled[2], slopes)
    for part, old in zip(state, before):
        np.testing.assert_array_equal(part, old)    # a repeated step begins like the first one
    return filled[0].T, filled[1].T, filled[2], loss[0], opening[-1].T


def _covered_by_hand(Y, matrix, begin, free, low):
    """The implicit step of a species without the sinks of the low nodes, but never above zero there: one node after the other, until
    nothing changes. Return the low nodes that reach zero."""
    end = np.where(free, np.minimum(Y, 0.0), Y)
    for _ in range(2000):
        for n in np.flatnonzero(free):
            end[n] = (begin[n] + matrix[n] @ end - matrix[n, n] * end[n]) / (1.0 - matrix[n, n])
            end[n] = min(end[n], 0.0) if low[n] else end[n]
    return free & low & (end == 0.0)


@POLICIES
@pytest.mark.parametrize('top, D', ((None, 1e-9), ('fixed', 0.02), ('fixed', 1.0), ('reservoir', 0.02), ('reservoir', 1.0)))
def test_the_supply_of_a_step_fills_the_deficits_first(backend, top, D, policy):  # noqa: F811
    """A has a fast sink, and B feeds its own growth. The sinks may only work where a step without them would end above zero."""
    h, k, feed = 0.1, 1e5, np.array([1e-5, 9e-6, 0.0, 0.0, 6e-6, 0.0, 2e-4, 0.0])
    # With a solid B, its rate in the first cell depends on the water, where the sink of A goes off.
    column = _column(backend, dict(A=1e-3, B=1e-3), dict(R='k * A', S='g * B'), dict(A='s - R', B='b + S + 1e-9 * R'),
                     dict(s=feed, k=k, g=3.0, b=np.r_[np.full(7, 1e-4), 1e-9]), nodes=8,
                     solids=('B',) if (top, D) == ('reservoir', 0.02) else (), D=D, height=0.2, top=top, negative_policy=policy)
    program, constants = column._monolithic_program(column._negative_policies())
    transport = _monolithic.build_transport(column, 1.0)
    reservoir = _monolithic.build_reservoir(column, transport)
    floor = np.r_[np.full(2, -1e-6 if policy == 'raise' else -np.inf), np.full(2, -1e-6)]
    band = _monolithic._tangent_band(floor[:2], -floor[2:], 8, floor[2:])
    # Node 2 is at zero, node 5 a little above it, and node 7 is so far above that its sink works. B is round-off below zero, and
    # in node 7 its supply is smaller than that.
    Y = np.array([[-5e-7, -5e-7, 0.0, -9e-7, -8e-7, 2e-10, -5e-7, 3e-6], np.full(8, -5e-10)])
    if top == 'fixed':
        Y[0, :2] = 1e-5, -9.9e-7    # node 1 needs the supply from above. A sink does not change the fixed value
    F, Fc, J, _, _, states = _monolithic._numpy_eval_jac(transport, reservoir, program, constants, np.arange(8), Y, band, None)
    problem = h, transport, reservoir, program, constants, Y, (F, Fc, J, states)
    new, rate, slopes, loss, tested = _numpy_filled(*problem, band) if backend == 'numpy' else _compiled_filled(column, *problem, floor)

    def step(profile):
        return Y[0] + h * _monolithic._numpy_net_rate(transport, reservoir, Y, 0, profile, feed)

    free, low, begin = ~reservoir.pinned_eff[0], Y[0] < 1e-9, step(np.zeros(8))
    matrix = np.array([step(unit) - begin for unit in np.eye(8)]).T
    matrix[7, 7] -= h * k
    covered = _covered_by_hand(Y[0], matrix, begin, free, low)
    assert 0 < covered.sum() < 7
    np.testing.assert_array_equal(new[0], np.where(covered & (Y[0] < 0.0), 0.0, Y[0]))
    np.testing.assert_array_equal(tested, [covered & (Y[0] < 0.0), np.zeros(8)])    # round-off is not tested at the end of the step
    np.testing.assert_allclose(slopes[:, 0, 0][free], np.where(covered | ~low, -k, 0.0)[free])
    np.testing.assert_allclose(new[1][1:], np.r_[np.zeros(6), Y[1, 7] + h * F[1, 7]], atol=1e-22)
    assert new[1][7] < 0.0
    # The step loses as much as the fill has added.
    supply = _monolithic._numpy_total_rate(transport, reservoir, new, Fc)
    np.testing.assert_allclose(supply - rate, (new - Y) / h, rtol=1e-6, atol=1e-18)
    np.testing.assert_allclose((transport.rhs_const - loss)[:, 1:], ((new - Y) / h)[:, 1:], rtol=1e-9, atol=1e-18)


@POLICIES
def test_only_a_fast_sink_has_its_deficit_filled(backend, policy):  # noqa: F811
    """The supply covers all four deficits. The sinks of A and of B in node 0 are 99 and 0 times as fast as the step, those of B in node 1
    and of A in node 1 a hundred times and more. A deficit that stays has the slopes below zero, and is tested at the end like the others."""
    sinks = np.array([[99.0, 1e5], [0.0, 100.0]])
    column = _box(backend, policy, dict(A=0.0, B=0.0), dict(R='k * A', S='l * B'), dict(A='s - R', B='s - S'),
                  dict(s=2e-6, k=sinks[0], l=sinks[1]))
    program, constants = column._monolithic_program(column._negative_policies())
    transport = _monolithic.build_transport(column, 1.0)
    reservoir = _monolithic.build_reservoir(column, transport)
    floor = np.r_[np.full(2, -1e-6 if policy == 'raise' else -np.inf), np.full(2, -1e-6)]
    band, Y = _monolithic._tangent_band(floor[:2], -floor[2:], 2, floor[2:]), np.array([[-5e-7, -5e-7], [-9e-7, -2e-9]])
    F, Fc, J, _, _, states = _monolithic._numpy_eval_jac(transport, reservoir, program, constants, np.arange(2), Y, band, None)
    problem = 1.0, transport, reservoir, program, constants, Y, (F, Fc, J, states)
    new, _, slopes, _, tested = _numpy_filled(*problem, band) if backend == 'numpy' else _compiled_filled(column, *problem, floor)
    np.testing.assert_array_equal(new, np.where(sinks >= 100.0, 0.0, Y))
    np.testing.assert_array_equal(np.einsum('nss->sn', slopes), np.where(sinks >= 100.0, -sinks, 0.0))
    assert tested.all()


def _made(supply, k, sink, deficit):
    """Exact amount of k * A in a time of 1, if A starts at this deficit and has a constant supply and a linear sink."""
    left = 1.0 - deficit / supply
    return k * (supply * left**2 / 2 if sink == 0.0 else supply / sink * (left + expm1(-sink * left) / sink))


@POLICIES
@pytest.mark.parametrize('sink', (0.0, 99.0, 101.0))
def test_a_product_feels_when_its_species_passes_zero(backend, policy, sink):  # noqa: F811
    """P does not use A up. If the supply filled the deficit first, A would leave zero at once with a smaller rate, and P would be
    159 units off with 'clip' and 331 with 'raise' without a sink, and 4 with these."""
    column = _run(_box(backend, policy, dict(A=-9e-7, P=0.0), dict(R='k * A', L='l * A'), dict(A='s - L', P='R'), dict(s=1.8e-6, k=1e6, l=sink)))
    assert _units(column, dict(P=_made(1.8e-6, 1e6, sink, 9e-7))) < 0.1 and _attempts(column) <= 40


@POLICIES
@pytest.mark.parametrize('height, sink', ((71.0, 685.0), (0.05, 199.0), (0.05, 201.0)))
def test_the_water_shares_its_sink_with_the_reservoir(backend, policy, height, sink):  # noqa: F811
    """The same in the water. Its sink acts only with the share m0 / (height + m0), so it takes 0.48, 99.5 and 100.5 times what there is
    in a step. If the full sink counted as fast, P would be 13.5 units off in the first model."""
    supply, deficit, share = 4.6e-7, 3.2e-7, 0.05 / (height + 0.05)
    column = Column(0.1, 0.1, 1.0, 1.0, streaming=True, ode_method='batched_stiff', coupling='monolithic', reaction_backend=backend,
                    negative_policy=policy)
    column.add_species('A', theta=1.0, D=1e-30, init_conc=np.array([-deficit, 0.0]), bottom=NoFlux(),
                       top=Reservoir(height, conc=-deficit, source=supply * (height + 0.05)))
    column.add_species('P', theta=1.0, init_conc=0.0, mobile=False)
    column.constants.update(k=np.array([488.0, 0.0]), l=np.array([sink, 0.0]))
    column.rates.update(R='k * A', L='l * A')
    column.dcdt.update(A='-L', P='R')
    _run(column)
    assert _units(column, dict(P=[_made(supply, 488.0, sink * share, deficit), 0.0])) < 1.0 and _attempts(column) <= 40


@POLICIES
def test_a_fast_sink_is_fast_in_the_water_and_below_it(backend, policy):  # noqa: F811
    """The share belongs to the water alone, and only once. The sinks take 198 and 1000 times what there is in a step, so the step fills both
    deficits. If the share counted twice, or in the node below too, a deficit would stay: 19 and 17 attempts."""
    supply, deficit, share = 4.6e-7, 3.2e-7, 0.05 / 5.05
    column = Column(0.1, 0.1, 1.0, 1.0, streaming=True, ode_method='batched_stiff', coupling='monolithic', reaction_backend=backend,
                    negative_policy=policy)
    column.add_species('A', theta=1.0, D=1e-30, init_conc=-deficit, bottom=NoFlux(), top=Reservoir(5.0, conc=-deficit, source=supply * 5.05))
    column.add_species('P', theta=1.0, init_conc=0.0, mobile=False)
    column.constants.update(k=488.0, l=np.array([2e4, 1e3]), s=np.array([0.0, supply]))
    column.rates.update(R='k * A', L='l * A')
    column.dcdt.update(A='s - L', P='R')
    _run(column)
    assert _units(column, dict(P=[_made(supply, 488.0, sink, deficit) for sink in (2e4 * share, 1e3)])) < 0.1 and _attempts(column) <= 5


def test_a_product_feels_a_deficit_from_the_last_column_step(backend):  # noqa: F811
    """The same, but the first column step leaves the deficit. Only 'raise' carries it to the next one."""
    column = _box(backend, 'raise', dict(A=1e-8, P=0.0), dict(R='k * A', L='l * A'), dict(A='s - L', P='R'), dict(s=0.0, k=0.0, l=10.0))
    column.step(1.0)
    deficit = -column.profiles['A'][0]
    assert deficit > 5e-9
    column.constants.update(s=2.0 * deficit, k=1e8, l=0.0)
    column.step(1.0)
    assert _units(column, dict(P=_made(2.0 * deficit, 1e8, 0.0, deficit))) < 1.0 and _attempts(column) <= 100


@POLICIES
def test_a_deficit_that_stays_is_tested_too(backend, policy):  # noqa: F811
    """R has no slope below zero, but its square is positive in the middle of a step that passes zero. If only the filled deficits were
    tested at the end of a step, R would take a unit back from P, which may not fall."""
    column = _box(backend, policy, dict(A=-7.7e-8, O=1.0, P=0.0), dict(S='s * O', L='l * A', R='k * A * A'), dict(A='S - L', O='-O', P='R'),
                  dict(s=2.46e-6, l=1.57e4, k=4.14e10), **_strict(policy))
    column.species['P']['negative_policy'] = 'raise'
    report = column.step(1.0)
    assert min(report.rate_amounts.values()) >= 0.0 and column.profiles['P'].min() >= 0.0 and _attempts(column) <= 40


@POLICIES
def test_a_watched_clamp_beside_a_deficit_that_stays(backend, policy):  # noqa: F811
    """The right node fills the deficit of A by diffusion, and A has a slow sink. R ends when A passes zero, at log(13 / 7) / 0.8. The check
    for crossings needs the slopes below zero too. If it had those above zero, it would refuse the long steps: 31 attempts."""
    column = _box(backend, policy, dict(P=0.0), dict(R='where(A < T, T - A, 0)'), dict(P='b * R'),
                  dict(T=1e-11, b=np.array([1e5, 0.0]), k=np.array([3.0, 0.0])))
    column.add_species('A', theta=1.0, D=0.2, init_conc=[-3e-7, 1e-6], top=NoFlux(), bottom=NoFlux())
    column.dcdt['A'] = '-k * A'
    assert _units(_run(column), dict(P=[1e-6 * log(13.0 / 7.0) / 0.8, 0.0])) < 0.2 and _attempts(column) <= 8


@POLICIES
def test_a_deficit_takes_nothing_from_the_zero_beside_it(backend, policy):  # noqa: F811
    """A runs out in two nodes and has no supply. If the sinks of the empty nodes beside them stay on, they run backwards."""
    column = _column(backend, dict(A=1e-5 * np.array([1.0, 1.0, 0.0, 0.0, 0.0]), P=0.0), dict(R='V * A / (4e-11 + A)'), dict(A='-R', P='R'),
                     dict(V=2e-2), solids=('P',), dt=1.0, negative_policy=policy)
    column.species['A']['D'] = 0.25
    for _ in range(3):
        before = column.profiles['P'].copy()
        _run(column)
        assert _attempts(column) <= 20
        assert np.min(column.profiles['P'] - before) > -1e-12
    assert np.max(np.abs(column.profiles['P'] - [1e-5, 1e-5, 0.0, 0.0, 0.0])) < 1e-6


# P from Radau at rtol 1e-11, atol 1e-16
@POLICIES
@pytest.mark.parametrize('s, V, D, irrigation, expected', (
    (2e-4, 1.2e-3, 0.7, 14.0, [2.21123e-4, 2.15811e-4, 2.17227e-4, 2.18584e-4, 2.16223e-4]),
    (4e-4, 3e-3, 2.0, 0.0, [4.27863e-4, 4.15354e-4, 4.15987e-4, 4.17667e-4, 4.14716e-4])))
def test_the_water_does_not_keep_a_deficit(backend, policy, s, V, D, irrigation, expected):  # noqa: F811
    """B runs out in the water first. A deficit that stays there pulls B out of the sediment: 4.37.2 is 11 units off with 'raise'."""
    start = 2e-5 * np.array([1.2, 0.6, 0.8, 0.95, 0.65])
    column = _column(backend, dict(B=start, P=0.0), dict(R='V * B / (5e-9 + B)'), dict(B='s - R', P='R'), dict(s=s, V=V), top='reservoir',
                     solids=('P',), dt=1.0, D=D, height=0.05, negative_policy=policy)
    if irrigation:
        column.add_nonlocal_exchange('B', np.array([0.0] + [irrigation] * 4), c0='top')
    _run(column)
    assert _units(column, dict(P=expected)) < 0.1 and _attempts(column) <= 40
    assert max(abs(budget.residual) for budget in column.mass_balance().species.values()) < 1e-15


@POLICIES
def test_a_deficit_does_not_change_the_shares_of_two_sinks(backend, policy):  # noqa: F811
    """A runs out, and then two sinks pass its supply on in shares that change. 4.37.2: 2.2 and 1.8 units off after 83 and 92 attempts."""
    column = _run(_box(backend, policy, dict(A=1e-4, P=0.0, Q=0.0),
                       dict(R='A / (1e-9 + A) * where(TIME < 1, 1 - TIME, 0)', S='A / (1e-9 + A) * TIME'),
                       dict(A='s - R - S', P='R', Q='S'), dict(s=1e-4)))
    assert _units(column, dict(P=1.5e-4, Q=5e-5)) < 0.1 and _attempts(column) <= 60


@POLICIES
def test_growth_starts_from_round_off_below_zero(backend, policy):  # noqa: F811
    """The rates read round-off as zero, so a growth cannot start before it is filled. Without that: 8,224 attempts, and A stays at zero."""
    column = _run(_box(backend, policy, dict(A=4.940798594339153e-4), dict(R='V * A * (TIME - t0 - A) / (K + A)'), dict(A='s + R'),
                       dict(s=1.9812618133804167e-7, V=28.81905659328018, K=1.0273825239374128e-6, t0=0.20099550392097482),
                       non_negative_rates=False))
    assert _units(column, dict(A=0.76430519)) < 1.0 and _attempts(column) <= 200


@POLICIES
def test_round_off_beside_a_sink_stays(backend, policy):  # noqa: F811
    """The second-order sink takes a little more than the supply. If each step filled that: 8,215 attempts and 23 units, or a stop."""
    column = _run(_box(backend, policy, dict(X=1e-5, P=0.0),
                       dict(R='where(TIME < t0, 0.1, 0) * X / (5e-10 + X)', L='l * X', Q='q * X * X'), dict(X='u - R - L - Q', P='Q'),
                       dict(u=9.745063337512939e-5, t0=0.24786064550788103, l=565428.5793561306, q=1.5462123606291362e16)))
    assert _units(column, dict(P=5.64229142e-5)) < 1.0 and _attempts(column) <= 100


def _strict(policy):
    """Options for a column in which a 'raise' species may not end below zero. A species that starts there needs 'clip' then."""
    return dict(negative_tol=0.0) if policy == 'clip' else {}


@POLICIES
@pytest.mark.parametrize('start, rates, dcdt', (
    # The rate at the start of the step promises ten times as much as B has.
    (dict(A=-5e-8, B=1e-8, P=0.0), dict(U='10 * B', R='1000 * A'), dict(A='U - R', B='-U', P='R')),
    # The growth S hides most of the sink R in the rate of A, and no species shows what R takes.
    (dict(B=1e-8, A=-5e-8), dict(U='10 * B', R='1e5 * A', S='99000 * A'), dict(A='U + S - R', B='-U')),
    # B has only 0.98 of what A lacks. A rate in the middle of the step is positive, but the amount is below zero.
    (dict(A=-6.45e-8, B=1e-7, P=0.0), dict(R='1e6 * A'), dict(A='B - 0.001 * R', B='-B', P='R')),
    # The same without a name, first for a product and then for a species that is used.
    (dict(A=-6.45e-8, B=1e-7, P=1e-3), {}, dict(A='B - 1e3 * A', B='-B', P='1e6 * A')),
    (dict(A=-6.45e-8, B=1e-7, P=1e-3), {}, dict(A='B - 1e3 * A', B='-B', P='-1e6 * A'))),
    ids=('fades', 'growth', 'middle', 'product', 'used'))
def test_a_supply_that_is_too_small_runs_no_reaction_backwards(backend, policy, start, rates, dcdt):  # noqa: F811
    """If the step fills more than the supply can bring, it takes the rest from a product, and P may not end below zero with 'clip'."""
    column = _box(backend, policy, start, rates, dcdt, {}, **_strict(policy))
    if 'P' in start:
        column.species['P']['negative_policy'] = 'raise'
    assert column.step(1.0).rate_amounts.get('R', 0.0) == 0.0 and _attempts(column) <= 10
    np.testing.assert_array_equal(column.profiles.get('P', 0.0), start.get('P', 0.0))


@POLICIES
def test_a_supply_that_is_just_enough_needs_no_shorter_step(backend, policy):  # noqa: F811
    """The same model. B brings 6.32e-8, and A lacks 6.28e-8, so R gets the rest. The test weighs the stages like the booking."""
    column = _box(backend, policy, dict(A=-6.28e-8, B=1e-7, P=0.0), dict(R='1e6 * A'), dict(A='B - 0.001 * R', B='-B', P='R'), {},
                  **_strict(policy))
    # The exact amount is from Radau at rtol 1e-11.
    assert abs(column.step(1.0).rate_amounts['R'] - 3.7523e-7) < 1e-6 and column.profiles['P'][0] > 0.0 and _attempts(column) == 1


@POLICIES
def test_a_washout_fills_round_off_without_short_steps(backend, policy):  # noqa: F811
    """A grows, but the flow into the water above takes it away faster. Its round-off below zero is filled in every step, and this fill can
    never be more than the supply. 8,197 attempts if it is tested like a deficit."""
    column = Column(1.0, 0.125, 30.0, 10.0, 5.0, streaming=True, ode_method='batched_stiff', coupling='monolithic', reaction_backend=backend,
                    negative_policy=policy)
    column.add_species('A', theta=1.0, D=0.01, init_conc=1e-8, top=Reservoir(0.3, conc=1e-8, source=0.0), bottom=NoFlux())
    column.rates['R'] = '6 * A'
    column.dcdt['A'] = 'R'
    assert _attempts(_run(column, 3)) <= 20
    assert np.max(np.abs(column.profiles['A'])) < 1e-12


@pytest.mark.filterwarnings('ignore:These species start at 0:UserWarning')
@POLICIES
def test_a_repeated_step_forgets_the_filled_deficit(backend, policy):  # noqa: F811
    """The supply covers the deficit of A in the left node, where A switches Q off. That step is singular, because X grows, and the shorter
    one has to begin again with the state before it. P from the reference in small steps."""
    column = _box(backend, policy, dict(P=1e-6, X=0.0), dict(Q='where(A < T, T - A, 0)'), dict(P='b * Q', X='2 * X'),
                  dict(T=1e-12, b=np.array([5e3, 0.0]), k=np.array([1e-3, 0.0]), s=np.array([2.7e-8, 0.0])), **_strict(policy))
    column.add_species('A', theta=1.0, D=1.0, init_conc=[-5e-9, 4.5e-8], top=NoFlux(), bottom=NoFlux())
    column.dcdt['A'] = '-s - k * A'
    column.species['P']['negative_policy'] = 'raise'
    assert _units(_run(column), dict(P=np.array([1.0004162e-6, 1e-6]))) < 0.05 and _attempts(column) <= 40


@POLICIES
def test_a_node_without_a_pivot_is_covered(backend, policy):  # noqa: F811
    """Slow mixing against the flow. Without row swaps, a pivot of the matrix that looks for the covered nodes is exactly zero, so the
    deficit of node 0 stays, which costs two more attempts. P from two matrix exponentials: until A is zero in node 0, and after that."""
    column = Column(1.0, 0.5, 1.0, 1.0, streaming=True, ode_method='batched_stiff', coupling='monolithic', reaction_backend=backend,
                    negative_policy=policy)
    column.add_species('A', theta=1.0, D=0.125, w=-1.0, init_conc=[-5e-9, 2e-8, 2e-8], top=NoFlux(), bottom=NoFlux())
    column.add_species('P', theta=1.0, init_conc=0.0, mobile=False)
    column.constants['k'] = np.array([300.0, 0.0, 0.0])
    column.rates['R'] = 'k * A'
    column.dcdt.update(A='-R', P='R')
    assert _units(_run(column), dict(P=np.array([6.41773778e-8, 0.0, 0.0]))) < 0.005 and _attempts(column) == 1


def test_a_deficit_from_the_last_column_step_takes_nothing_back(backend):  # noqa: F811
    """Only 'raise' carries a deficit from one column step to the next."""
    column = _box(backend, 'raise', dict(A=1e-8, B=1e-9, P=1e-5), dict(U='q * B', R='k * A'), dict(A='U - R', B='-U', P='R'), dict(k=10.0, q=0.0))
    column.step(1.0)
    made = column.profiles['P'].copy()
    assert column.profiles['A'].max() < -5e-9
    column.constants.update(k=1000.0, q=10.0)
    assert column.step(1.0).rate_amounts['R'] >= 0.0
    assert (column.profiles['P'] >= made).all()


@POLICIES
@pytest.mark.parametrize('k', (1.6e7, 1e9))
def test_a_fixed_value_of_zero_makes_no_product(backend, policy, k):  # noqa: F811
    """Round-off of the matrix in the top node must not run R backwards there."""
    column = Column(1.0, 0.125, 5.0, 1.0, streaming=True, ode_method='batched_stiff', coupling='monolithic', reaction_backend=backend,
                    negative_policy=policy, **_strict(policy))
    column.add_species('A', theta=1.0, D=0.05, init_conc=0.0, top=Fixed(0.0), bottom=NoFlux())
    column.add_species('S', theta=1.0, init_conc=6e-7, mobile=False)
    column.add_species('P', theta=1.0, init_conc=0.0, mobile=False, negative_policy='raise')
    column.constants.update(k=k, q=2.85)
    column.rates.update(U='q * S', R='k * A')
    column.dcdt.update(A='U - R', S='-U', P='R')
    _run(column, 3)
    assert column.profiles['P'][0] == 0.0 and column.profiles['P'][1:].min() > 5e-7


@pytest.mark.parametrize('reaction, transport', ((1e6, 1.0), (1.0, 1e6)))
def test_the_matrix_has_no_round_off_for_a_fixed_value(reaction, transport):
    """A slope or a coupling larger than the diagonal makes LAPACK swap rows."""
    pinned = np.zeros((3, 4), bool)
    pinned[0, [0, 2]] = True
    for seed in range(10):
        rng = np.random.default_rng(seed)
        sub, sup = transport * rng.uniform(0.5, 1.0, (2, 3, 3))
        solver = _monolithic.BandedLinearSolver(3, 4, np.arange(3), np.full((3, 4), -2.0 * transport), sub, sup, pinned)
        assert solver.factor(reaction * rng.uniform(-1.0, 1.0, (4, 3, 3)), 1.0)
        assert (solver.solve(rng.uniform(0.5, 1.0, (4, 3)))[pinned.T] == 0.0).all()


@POLICIES
def test_a_sink_without_a_slope_at_zero(backend, policy):  # noqa: F811
    """R has a half-saturation constant far below atol and no slope at zero. If B starts there, it jumps over the whole range in which R
    works: a stop. 4.37.2 needs 59 attempts with 'clip' and stops with 'raise'."""
    column = _run(_box(backend, policy, dict(B=1e-3, P=0.0), dict(R='V * B**2 / (K**2 + B**2)'), dict(B='s - R', P='R'),
                       dict(V=0.1, K=3e-11, s=1e-3)))
    assert _units(column, dict(P=2e-3)) < 1.0 and _attempts(column) <= 200


@POLICIES
@pytest.mark.parametrize('start, V, K, sigmoid', ((-2e-8, 1e-4, 1e-11, False), (-5e-8, 1e-7, 3e-12, False), (-2e-8, 1e-4, 1e-11, True)))
def test_a_deficit_only_slows_a_rate_down(backend, policy, start, V, K, sigmoid):  # noqa: F811
    """A stays below zero, so R does not see it. A has no slope at zero, but no sink either: the slopes a little further up, which are those
    for a sink such as that of C, would slow R down. Also if both are in the same node."""
    species, constants = dict(A=start, B=1e-8, P=0.0), dict(V=V, K=K)
    rates, dcdt = dict(U='10 * B', R='V / (1 + (A / K)**2)'), dict(A='U', B='-U', P='R')
    if sigmoid:
        species.update(C=-5e-8, Q=0.0)
        rates['S'] = 'W * C**2 / (L**2 + C**2)'
        dcdt.update(C='s - S', Q='S')
        constants.update(W=0.1, L=3e-11, s=1e-3)
    column = _run(_box(backend, policy, species, rates, dcdt, constants))
    assert _units(column, dict(P=V)) < 0.01 and _attempts(column) <= 200
    assert not sigmoid or _units(column, dict(Q=1e-3)) < 1.0


@pytest.mark.parametrize('h, covered', ((0.99, True), (1.0, False), (1.01, False)))
def test_a_node_is_not_covered_if_the_step_has_no_answer(backend, h, covered):  # noqa: F811
    """Flow from both sides. With node 0 at zero, the matrix is singular for h = 1."""
    column = Column(1.0, 1.0, 1.0, 1.0, streaming=True, ode_method='batched_stiff', coupling='monolithic', reaction_backend=backend,
                    negative_policy='raise')
    column.add_species('A', theta=1.0, D=0.5, w=np.array([2.0, -2.0]), init_conc=[-5e-9, 2e-8], top=NoFlux(), bottom=NoFlux())
    column.constants.update(k=np.array([10.0, 0.0]))
    column.rates['R'] = 'k * A'
    column.dcdt['A'] = '-R'
    program, constants = column._monolithic_program(column._negative_policies())
    transport = _monolithic.build_transport(column, 1.0)
    reservoir, Y, low = _monolithic.build_reservoir(column, transport), np.array([[-5e-9, 2e-8]]), np.array([True, False])
    band = _monolithic._tangent_band(np.array([-1e-6]), np.array([1e-6]), 2, np.array([np.nan]))
    F, Fc, J, _, _, states = _monolithic._numpy_eval_jac(transport, reservoir, program, constants, np.arange(2), Y, band, None)
    if backend == 'numpy':
        found = _monolithic._numpy_covered(h, transport, reservoir, program, constants, 0, Y, (F, Fc, J, states), low)
    else:
        reaction_backend.prepare(column)
        (compiled, inputs), found = _refill_functions(column, program, constants), np.empty(2, bool)
        system = (transport.diag_t, transport.sub_t, transport.sup_t, transport.rhs_const, transport.pinned, reservoir.pinned_eff,
                  transport.L_face, transport.R_face, reservoir.res_idx, reservoir.S, reservoir.m0, reservoir.den, reservoir.alpha,
                  reservoir.Wirr)
        compiled['_covered_nodes'](h, 0, Y.T.copy(), *inputs, Fc.T.copy(), J, low, system, found)
    assert found.tolist() == [covered, False]


def test_round_off_is_no_switch(backend):  # noqa: F811
    """The rates read a deficit below 1e-3 atol as zero, and so must their forecast. Without that, each step is repeated 50 times."""
    column = _box(backend, 'raise', dict(B=-9e-10, P=0.0), dict(R='k * B'), dict(B='s - R', P='R'), dict(k=1e8, s=1e-4))
    assert _attempts(_run(column, 10)) <= 100
    np.testing.assert_allclose(column.profiles['P'], 1e-3, rtol=1e-5)
    column = _run(_box(backend, 'raise', dict(O=1.0, B=-9e-10, P=0.0, C=0.0), dict(R='k * B', W='V * where(O > 0.5, 1, 0)'),
                       dict(O='-2 / 3', B='s - R', P='R', C='W'), dict(k=1e8, s=1e-4, V=1e-3)))
    assert _units(column, dict(P=1e-4, C=7.5e-4)) < 1.0


# 10. The look at TIME before a column step, and the state that it leaves behind.
def test_a_branch_that_is_not_selected_does_not_end_the_run(backend):  # noqa: F811
    column = _run(_box(backend, 'clip', dict(A=0.0), {}, dict(A='where(TIME < 2, 1.0, 1.0 / k)'), dict(k=0.0)))
    np.testing.assert_allclose(column.profiles['A'], 1.0, rtol=1e-12)


def test_a_branch_without_a_value_does_not_limit_the_steps(backend):  # noqa: F811
    column = _run(_box(backend, 'raise', dict(A=0.0), {}, dict(A='where(A < 2, 1.0, log(TIME - 5))'), {}))
    assert _attempts(column) <= 12 and column.profiles['A'][0] == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize('k', (100, np.int64(100), np.float32(100.0), np.array(100.0), np.array([100.0, 100.0])))
def test_the_type_of_a_constant_does_not_hide_a_pulse(backend, k):  # noqa: F811
    """A NumPy integer has no negative powers, but the rates read it as a Python number."""
    column = _run(_box(backend, 'raise', dict(B=0.0, P=0.0), dict(I='k**(-1) * where(TIME > 0.45, where(TIME < 0.8, 1, 0), 0)', R='1e6 * B'),
                       dict(B='I - R', P='R'), dict(k=k)))
    assert column.profiles['P'][0] == pytest.approx(0.35 / float(np.max(k)), rel=2e-3)


def test_an_error_in_the_look_at_time_limits_the_steps(monkeypatch):
    def fail(*args):
        raise ArithmeticError('no value')
    column = _box('numpy', 'raise', dict(A=0.0), {}, dict(A='1.0 + 0 * TIME'), {})
    monkeypatch.setattr(_monolithic_checks, '_time_functions', fail)
    assert _run(column).monolithic_solver_stats.max_step_taken <= 0.1
    np.testing.assert_allclose(column.profiles['A'], 1.0, rtol=1e-12)


def test_a_column_with_time_goes_on_after_a_restart(backend):  # noqa: F811
    def build():
        return _box(backend, 'raise', dict(P=1.0), {}, dict(P='-0.1 * P * (1 + sin(TIME))'), {})
    column, restarted = _run(build(), 2), _run(pickle.loads(pickle.dumps(_run(build()))))
    np.testing.assert_array_equal(column.profiles['P'], restarted.profiles['P'])
    assert _attempts(column) == _attempts(restarted)


# 11. Growth. The matrix of the step is singular where h J = 2.
@pytest.mark.filterwarnings('ignore:These species start at 0:UserWarning')
@pytest.mark.parametrize('policy', ('clip', 'raise', 'allow'))
@pytest.mark.parametrize('s', (0.0, 1e-8))
def test_a_singular_matrix_is_a_step_that_is_too_long(backend, policy, s):  # noqa: F811
    column = _run(_box(backend, policy, dict(A=0.0), {}, dict(A='s + 2 * A'), dict(s=s)))
    assert _units(column, dict(A=0.5 * s * expm1(2.0))) < 0.01 and _attempts(column) < 10


@pytest.mark.filterwarnings('ignore:These species start at 0:UserWarning')
@pytest.mark.parametrize('growth, options, reason', (
    (2.0 / np.cumprod([1.0, 0.2, 0.2, 0.2, 0.2]), dict(ode_max_substeps=5), 'attempt_limit'), (np.full(5, 2.0), dict(tstart=1e14), 'underflow')))
def test_a_run_ends_if_no_shorter_step_helps(backend, growth, options, reason):  # noqa: F811
    """Each of the first five steps is singular in one node, or a shorter one is below the round-off of TIME. Without the growth, one step is
    enough."""
    def build(mu):
        column = Column(1.0, 0.25, options.get('tstart', 0.0) + 1.0, 1.0, streaming=True, ode_method='batched_stiff', coupling='monolithic',
                        reaction_backend=backend, negative_policy='allow', **options)
        column.add_species('A', theta=1.0, init_conc=0.0, mobile=False)
        column.add_species('X', theta=1.0, init_conc=1.0, mobile=False)
        column.constants['mu'] = mu
        column.dcdt.update(A='mu * A', X='-1e-6 * X')    # so slow that the first step is the whole column step
        return column

    assert _attempts(_run(build(np.zeros(5)))) == 1
    growing = build(growth)
    with pytest.raises(MonolithicSolverError) as stop:
        growing.step(1.0)
    assert (stop.value.reason, stop.value.time) == (reason, options.get('tstart', 0.0))    # no step was accepted
    np.testing.assert_array_equal(growing.profiles['X'], 1.0)


@pytest.mark.filterwarnings('ignore:These species start at 0:UserWarning')
def test_growth_in_the_water_can_be_singular(backend):  # noqa: F811
    """The water has an equation of its own beside the matrix. SciPy warned there, which is an error in this file."""
    column = Column(1.0, 1.0, 1.0, 1.0, streaming=True, ode_method='batched_stiff', coupling='monolithic', reaction_backend=backend,
                    negative_policy='clip')
    column.add_species('A', theta=1.0, init_conc=0.0, D=1.0, top=Reservoir(0.5, conc=0.0), bottom=Fixed(0.0))
    column.constants['mu'] = np.array([6.0, 0.0])
    column.dcdt['A'] = 'mu * A'
    assert _run(column).monolithic_solver_stats.rejected_steps >= 1 and _attempts(column) < 10
    np.testing.assert_array_equal(column.profiles['A'], 0.0)


def test_flow_on_a_coarse_grid_is_no_growth(backend):  # noqa: F811
    """The couplings of two neighbours have different signs, and both eigenvalues are -9.58 +- 9.47i. 8,205 attempts if the pivots of the
    matrix decide. A from the matrix exponential."""
    column = Column(1.0, 0.5, 4000.0, 4000.0, 10.0, streaming=True, ode_method='batched_stiff', coupling='monolithic',
                    reaction_backend=backend, negative_policy='raise')
    column.add_species('A', theta=1.0, D=0.01, init_conc=1e-8, top=Fixed(1e-8), bottom=NoFlux())
    column.constants.update(mu=np.array([0.0, 1.0, 0.0]), q=np.array([0.0, 2.5e-12, 0.0]))
    column.dcdt['A'] = 'mu * A + q * TIME'
    assert _attempts(_run(column)) <= 30
    np.testing.assert_allclose(column.profiles['A'][1:], [1.2212374e-8, 1.22123602e-8], rtol=1e-6)


@pytest.mark.parametrize('dt', (100.0, 1e4))
def test_growth_that_is_washed_out_needs_no_short_steps(backend, dt):  # noqa: F811
    """A grows at a rate of 1, but the flow takes it away faster. 4.37.2 needs 24 and 26 attempts."""
    column = Column(1.0, 0.1, 3.0 * dt, dt, 1.0, streaming=True, ode_method='batched_stiff', coupling='monolithic',
                    reaction_backend=backend, negative_policy='raise')
    column.add_species('A', theta=1.0, D=0.01, init_conc=0.0, top=Fixed(1e-8), bottom=NoFlux())
    column.dcdt['A'] = 'A'
    assert _attempts(_run(column, 3)) <= 30
    np.testing.assert_allclose(column.profiles['A'][-1], 2.72322696e-8, rtol=1e-6)


@pytest.mark.parametrize('rate', (20.0, 100.0))
def test_growth_in_the_water_alone_needs_no_short_steps(backend, rate):  # noqa: F811
    """The water above has 1,000 times the volume of its node, so the growth there is slow. 4.37.2 needs 1 attempt."""
    column = Column(1.0, 1.0, 1.0, 1.0, streaming=True, ode_method='batched_stiff', coupling='monolithic', reaction_backend=backend,
                    negative_policy='raise')
    column.add_species('A', theta=1.0, D=1e-12, init_conc=1e-8, top=Reservoir(1000.0, conc=1e-8, source=0.0), bottom=NoFlux())
    column.constants['mu'] = np.array([rate, 0.0])
    column.dcdt['A'] = 'mu * A'
    assert _attempts(_run(column)) == 1


@pytest.mark.parametrize('rates, dcdt, supply', (
    (dict(S='k * B', W='top * V * where(O > 0.5, 1, 0)'), dict(A='W', B='s - S', P='S'), 1e-4),    # rule D
    (dict(S='top * k * A * where(O > 0.5, 1, 0)', W='top * k * A * where(O > 0.5, 0, 1)'), dict(A='top * s - S - W', B='S', P='W'), 5e-4)))
def test_a_switch_in_the_water_alone_needs_no_short_steps(backend, rates, dcdt, supply):  # noqa: F811
    """A reaction of the top node changes the water by a thousandth of its rate, so its species does not follow its supply there."""
    column = Column(1.0, 1.0, 1.0, 1.0, streaming=True, ode_method='batched_stiff', coupling='monolithic', reaction_backend=backend,
                    negative_policy='raise')
    column.add_species('A', theta=1.0, D=1e-12, init_conc=0.0, top=Reservoir(1000.0, conc=0.0, source=0.0), bottom=NoFlux())
    for name, start in dict(B=0.0, P=0.0, O=1.0).items():
        column.add_species(name, theta=1.0, init_conc=start, mobile=False)
    column.constants.update(k=1e6 if 'B' in rates['S'] else 100.0, V=1e-3, s=supply, top=np.array([1.0, 0.0]))
    column.rates.update(rates)
    column.dcdt.update(dcdt, O='-2 / 3')
    assert _run(column).monolithic_solver_stats.positivity_rejected == 0
    assert _attempts(column) <= 12


@pytest.mark.parametrize('nodes', (10, 11))
def test_a_buried_species_grows_on_a_coarse_grid(backend, nodes):  # noqa: F811
    """There is little mixing, so the couplings of two neighbours have different signs. All nodes grow alike: a logistic function. 4.37.2
    loses the growth: it ends at 0 instead of 8.1e-5. With 10 nodes, an even number of rates is too fast, and only their mean shows it."""
    column = Column(1.0, 1.0 / (nodes - 1), 1.0, 1.0, 1.0, streaming=True, ode_method='batched_stiff', coupling='monolithic', reaction_backend=backend,
                    negative_policy='clip')
    column.add_species('A', theta=1.0, D=1e-3, init_conc=1e-8, top=NoFlux(), bottom=NoFlux())
    column.constants['mu'] = 9.0
    column.dcdt['A'] = 'mu * A * (1 - A)'
    transport = _monolithic.build_transport(column, 1.0)
    assert (transport.sub_t * transport.sup_t < 0.0).any()
    _run(column)
    np.testing.assert_allclose(column.profiles['A'], 1.0 / (1.0 + (1e8 - 1.0) * np.exp(-9.0)), rtol=0.05)


def _growth_check(backend, nodes):
    """The growth check for one species in so many nodes: f(h, diagonal of the transport, lower, upper couplings, fixed nodes, slopes)."""
    column = _column(backend, dict(A=1e-3), dict(R='k * A'), dict(A='R'), dict(k=1.0), nodes=nodes)
    program, constants = column._monolithic_program(column._negative_policies())
    if backend == 'compiled':
        reaction_backend.prepare(column)
        check = _refill_functions(column, program, constants)[0]['_feeds_itself']
        return lambda h, diagonal, lower, upper, fixed, own: check(
            h, 0, own[:, None, None], (diagonal[None], lower[None], upper[None], None, fixed[None]))
    transport = _monolithic.build_transport(column, 1.0)

    def check(h, diagonal, lower, upper, fixed, own):
        transport.diag_t[0], transport.sub_t[0], transport.sup_t[0], transport.pinned[0] = diagonal, lower, upper, fixed
        return _monolithic._numpy_feeds_itself(h, transport, 0, own)
    return check


def _random_growth(random, mixed):
    """Growth and transport of one species in 6 nodes, some with a fixed value: the arguments of the check and the matrix of the free nodes."""
    own, diagonal, fixed = random.normal(0.0, 3.0, 6), -random.random(6), random.random(6) < 0.2
    lower, upper = random.normal(0.0, 3.0, (2, 5)) if mixed else random.random((2, 5))
    if mixed:
        upper[0] = -np.copysign(upper[0], lower[0])
    matrix = np.diag(own + diagonal) + np.diag(lower, -1) + np.diag(upper, 1)
    return (diagonal, lower, upper, fixed, own), matrix[np.ix_(~fixed, ~fixed)]


def _feeds_itself(matrix, highest, mixed):
    """The rule for a step of 1. If neighbours have couplings of two signs, an odd number of real eigenvalues above 1, 2, 4, ... decides,
    or their mean. The highest growth of a node ends the list."""
    values = np.linalg.eigvals(matrix)
    growing = values.real[abs(values.imag) < 1e-9]
    above = [(growing >= 2.0 ** k).sum() for k in range(int(np.ceil(np.log2(highest))))]
    if not mixed:
        return above[0] > 0
    proved = any(n % 2 for n in above) or matrix.trace() > len(matrix)
    assert not proved or values.real.max() >= 1.0
    return proved


@pytest.mark.parametrize('mixed', (False, True), ids=('one-sign', 'two-signs'))
def test_a_species_feeds_itself_if_its_largest_eigenvalue_does(backend, mixed):  # noqa: F811
    """The unit of time does not matter."""
    check, random, found = _growth_check(backend, 6), np.random.default_rng(3), 0
    for _ in range(300):
        (*transport, fixed, own), matrix = _random_growth(random, mixed)
        for h in (0.1, 0.3, 1.0):
            if h * own.max() > 1.0:    # a node grows fast enough
                grows = _feeds_itself(h * matrix, h * own.max(), mixed)
                for unit in (1.0, 1e170):
                    assert check(h * unit, *(part / unit for part in transport), fixed, own / unit) == grows
                found += grows
    assert 200 < found < 700


@pytest.mark.parametrize('matrix, grows', (([[1.0, -2.0, 0.0], [1.0, -1.5, 1.0], [0.0, -1.0, -1.0]], False),    # 0.21 and -0.86 +- 1.28i
                                           ([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, -1.0, -5.0]], True)))      # 1.93, -0.11 and -4.82
def test_a_pivot_of_zero_counts_as_negative(backend, matrix, grows):  # noqa: F811
    """At h = 1, the first pivot is exactly zero. The next one must see it as negative, or the number of negative pivots is wrong."""
    matrix = np.array(matrix)
    check = _growth_check(backend, 3)
    assert grows == (np.linalg.eigvals(matrix).real.max() > 1.0)
    lower, upper, own = (np.diag(matrix, k).copy() for k in (-1, 1, 0))
    assert check(1.0, -np.ones(3), lower, upper, np.zeros(3, bool), own + 1.0) == grows


def test_a_repeated_step_starts_like_the_first_one(monkeypatch):
    """The first step that fills a deficit is refused once. It has switched the sink off in the node with the smaller supply. This changes
    the slope of A - T in the switch, which the first step must not leave behind either."""
    starts, fill, check = [], _monolithic._numpy_fill, _monolithic._numpy_end_checks

    def recorded(h, tr, res, program, constants, nodes, Y, start, band, watch, checks):
        begin, slopes = copy.deepcopy(start), watch.G.copy()
        result = fill(h, tr, res, program, constants, nodes, Y, start, band, watch, checks)
        starts.append((h, (Y.copy(), *begin[:3], *begin[3], slopes), bool((result[2] != Y).any()), bool((watch.G != slopes).any())))
        return result

    def refused(*arguments):
        return (('A', 0), None) if [filled for _, _, filled, _ in starts] == [False] * (len(starts) - 1) + [True] else check(*arguments)

    monkeypatch.setattr(_monolithic, '_numpy_fill', recorded)
    monkeypatch.setattr(_monolithic, '_numpy_end_checks', refused)
    _run(_box('numpy', 'clip', dict(A=-5e-7, P=0.0, Q=0.0), dict(R='k * A', S='where(A > T, A - T, 0)'), dict(A='s - R', P='R', Q='S'),
              dict(k=1e3, T=1e-3, s=np.array([1e-6, 1e-7]))))
    first = [filled for _, _, filled, _ in starts].index(True)
    (h, state, _, turned), (shorter, again, _, _) = starts[first:first + 2]
    assert shorter == h / 2 and turned
    for old, new in zip(state, again):
        np.testing.assert_array_equal(new, old)


# 12. The policy of a species does not depend on the size of its numbers.
@pytest.mark.parametrize('atol', (1e-123, 1e-124))
def test_a_clip_species_keeps_its_checks_at_any_atol(backend, atol):  # noqa: F811
    column = _box(backend, 'clip', {}, {}, {}, {})
    column.add_species('B', theta=1.0, init_conc=0.0, mobile=False, atol=atol)
    column.add_species('X', theta=1.0, init_conc=0.0, mobile=False, atol=16.0)
    column.dcdt.update(X='1.0', B='where(X > 0.4, where(X < 0.6, 1e-119, 0.0), 0.0)')
    np.testing.assert_allclose(_run(column).profiles['B'], 2e-120, rtol=1e-2)


def test_a_raise_species_without_a_tolerance_is_checked_for_growth_only(backend):  # noqa: F811
    """Both backends take one step over the pulse, like 4.37.2."""
    growth = _box(backend, 'raise', dict(A=1e-10), {}, dict(A='1.2 * A'), {}, negative_tol=0.0)
    assert _attempts(_run(growth)) == 3
    column = _box(backend, 'raise', dict(B=1e-8), {}, {}, {}, negative_tol=0.0)
    column.add_species('X', theta=1.0, init_conc=0.0, mobile=False, atol=16.0)
    column.dcdt.update(X='1.0', B='where(X > 0.4, where(X < 0.6, 1.0, 0.0), 0.0)')
    assert _attempts(_run(column)) == 1
