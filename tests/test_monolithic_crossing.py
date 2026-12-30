"""Clamped rates that switch off inside a monolithic column step."""

import re
from types import SimpleNamespace
import warnings

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from porousmedialab import (
    Column, Fixed, MonolithicSolverError, NoFlux, Reservoir, _monolithic, _monolithic_checks, reaction_backend,
    reaction_ir, reaction_lowering,
)

TOLERANCES = {'default': (1e-3, 1e-6), 'tight': (1e-6, 1e-10)}
FORMS = {'max': 'k * (Ca - K)', 'where': 'k * where(Ca > K, Ca - K, 0)'}
WORK = ('attempts', 'accepted_steps', 'rejected_steps', 'positivity_rejected')


@pytest.fixture(params=('numpy', 'compiled'))
def backend(request):
    if request.param == 'compiled' and not reaction_backend.available():
        pytest.skip('compiled backend unavailable')
    return request.param


def _column(backend, species, rates, dcdt, constants, *, tolerance='default', top=None, height=0.1, n=5, immobile='MZ',
            **options):
    rtol, atol = TOLERANCES[tolerance]
    column = Column(1.0, 1.0 / (n - 1), 10.0, 1.0, streaming=True, ode_method='batched_stiff',
                    coupling='monolithic', reaction_backend=backend, rtol=rtol, atol=atol,
                    **{'negative_policy': 'allow', **options})
    for name, value in species.items():
        if name in immobile:
            column.add_species(name, theta=1.0, init_conc=value, mobile=False)
            continue
        start = float(np.ravel(value)[0])
        bc = {None: NoFlux(), 'fixed': Fixed(start), 'reservoir': Reservoir(height, conc=start, source=0.0)}[top]
        column.add_species(name, theta=1.0, D=1e-9 if top is None else 1e-2, init_conc=value, top=bc, bottom=NoFlux())
    column.constants.update(constants)
    column.rates.update(rates)
    column.dcdt.update(dcdt)
    return column


def _late(backend, form='max', k=1e8, X=1.0, **options):
    """The supply X of Ca reaches zero at t = 0.8. Then precipitation must stop, not run in reverse."""
    return _column(backend, dict(X=X, Ca=0.5 + np.asarray(X) / k, M=0.2), dict(Rp=FORMS[form]),
                   dict(X='-c', Ca='X - Rp', M='Rp'), dict(k=k, K=0.5, c=1.25), **options)


def _ramp(backend, form='max', k=1e9, **options):
    """The supply b - X reaches zero at t = 0.5."""
    return _column(backend, dict(X=0.0, Ca=0.5 + 0.5 / k, M=1.0), dict(Rp=FORMS[form]),
                   dict(X='1.0', Ca='b - X - Rp', M='Rp'), dict(k=k, K=0.5, b=0.5), **options)


def _pair(backend, **options):
    """Precipitation and dissolution of one mineral. Dissolution takes over when the supply X decays."""
    return _column(backend, dict(X=0.5, Mn=1.0, C=0.5, M=0.05),
                   dict(Rx='X', Rs='0.3 * Mn / (Mn + 1e-6)', Rp='1e6 * (Mn * C / K - 1)', Rd='1e6 * M * (1 - Mn * C / K)'),
                   dict(X='-Rx', Mn='Rx - Rs - Rp + Rd', C='-Rp + Rd', M='Rp - Rd'), dict(K=0.5),
                   negative_policy='raise', **options)


def _work(column):
    return [getattr(column.monolithic_solver_stats, name) for name in WORK]


def _run(column, steps=1):
    for _ in range(steps):
        column.step(1.0 / steps)
    return column


def _without_check(monkeypatch, build, steps=1):
    """Run the same model as the solver runs its repeat: no crossing check."""
    with monkeypatch.context() as patch:
        patch.setattr(_monolithic_checks, 'CROSSING_LIMIT', -1)
        return _run(build(), steps)


def _error(column, reference):
    return max(float(np.max(np.abs(column.profiles[n] - v) / (column.atol + column.rtol * np.abs(v))))
               for n, v in reference.items())


@pytest.mark.parametrize('form', FORMS)
@pytest.mark.parametrize('tolerance', TOLERANCES)
@pytest.mark.parametrize('build, reference', (
    (_late, dict(Ca=0.5 - 0.025, M=0.6)), (_ramp, dict(Ca=0.5 - 0.125, M=1.125))))
def test_a_rate_does_not_run_in_reverse(backend, build, reference, tolerance, form):
    column = _run(build(backend, form, tolerance=tolerance))
    assert _error(column, reference) <= 0.25
    assert 1 <= column.monolithic_solver_stats.rejected_steps <= 4
    assert column.monolithic_solver_stats.attempts <= 20


def test_the_default_policy_has_the_check(backend):
    column = _run(_ramp(backend, negative_policy='clip'))
    assert _error(column, dict(Ca=0.375, M=1.125)) <= 0.25
    assert column.monolithic_solver_stats.rejected_steps >= 1


def _held(backend, **options):
    """A is used up at once and held at zero until its sink ends at 0.757. Rp stops at 0.676 in the same nodes."""
    stop, k = 0.676, 1e8
    return _column(backend, dict(A=3e-5, Ca=0.5 + stop / k, M=1.0),
                   dict(RA='where(TIME < end, V * A / (Km + A), -mu * A)', Rp=FORMS['where']),
                   dict(A='s - RA', Ca='stop - TIME - Rp', M='Rp'),
                   dict(V=6.547, Km=1.5e-8, mu=15.0, s=1.7e-6, end=0.757, k=k, K=0.5, stop=stop),
                   n=3, negative_policy='clip', non_negative_rates=False, **options)


def test_a_release_ends_with_the_step_that_is_rejected(backend):
    """A trial past 0.757 releases A. The retry ends at 0.676, where the sink still holds it."""
    column = _held(backend, ode_max_substeps=45)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _run(column)
    assert _error(column, dict(Ca=0.5 - 0.324 ** 2 / 2)) <= 0.25


def test_an_accepted_step_keeps_its_release(backend, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(reaction_ir, '_CROSSING_CONTROL', False)
        old = _run(_held(backend))
    monkeypatch.setattr(_monolithic_checks, 'CROSSING_LIMIT', 0)
    with pytest.warns(RuntimeWarning, match='in reverse'):
        new = _run(_held(backend))
    assert _work(new) == _work(old)
    for name in new.species:
        assert_array_equal(new.profiles[name], old.profiles[name])


@pytest.mark.parametrize('stop', (0.35, 0.5, 0.6, 0.9))
def test_a_crossing_and_a_refill_in_one_step(backend, stop):
    """Precipitation stops at t = 0.8. The sink of the 'raise' species B ends before or after it, then B keeps its supply."""
    def build(name):
        column = _column(name, dict(X=1.0, Ca=0.5 + 1e-8, M=0.2, B=0.0),
                         dict(Rp='k * (Ca - K)', Rb='where(TIME < stop, 1, 0) * B / (1e-7 + B)'),
                         dict(X='-c', Ca='X - Rp', M='Rp', B='s - Rb'), dict(k=1e8, K=0.5, c=1.25, s=1e-2, stop=stop),
                         n=3, immobile='MB')
        column.species['B']['negative_policy'] = 'raise'
        return _run(column)
    column = build(backend)
    assert _error(column, dict(M=0.6, B=1e-2 * (1.0 - stop))) <= 1.0
    attempts, _, rejected, refills = _work(column)
    assert attempts <= 50 and 0 < refills <= rejected
    assert _work(build('numpy')) == _work(column)


def _supplied_beside_a_ramp(backend, sink, supply, limit, X=0.52):
    """Precipitation stops at t = X. B is a 'raise' species near zero with its own supply and sink. Exact: M = 0.02 * X**2."""
    column = _column(backend, dict(X=X, Ca=0.5 + X / 1e8, M=0.0, B=0.0), dict(Rp='k * (Ca - K)', Rb=sink),
                     dict(X='-1', Ca='X - Rp', M='Rp - demand', B=f'{supply} - Rb'), dict(k=1e8, K=0.5, demand=0.48 * X**2),
                     n=3, immobile='MB', ode_max_substeps=limit)
    for name in 'MB':
        column.species[name]['negative_policy'] = 'raise'
    return column


ENDS = 'where(TIME < 0.52, 1, 0) * B / (1e-7 + B)', '1e-2'
INHIBITED = '1e4 * B / (1e-9 + B) * 1e-9 / (1e-9 + B)', '100 * (1 + TIME)'
WITHOUT_RAISE_CHECKS = (
    "refill and direction checks of the 'raise' species. "
    "Such a species can lose its supply there or give it to the wrong product.")
WITHOUT_CHECKS = (
    "depletion, refill, direction and rate-crossing checks. Clamped rates can run in reverse there, "
    "clipping can create mass, and a species near zero can lose its supply or give it to the wrong product.")


@pytest.mark.parametrize('sink, limit, message', (
    (ENDS, 4096, None), (ENDS, 30, WITHOUT_RAISE_CHECKS), (ENDS, 14, WITHOUT_CHECKS),
    (INHIBITED, 200, WITHOUT_RAISE_CHECKS), (INHIBITED, 14, WITHOUT_CHECKS)),
    ids=('all checks', 'as before', 'no check', 'inhibited, as before', 'inhibited, no check'))
def test_each_pass_of_a_step(backend, monkeypatch, sink, limit, message):
    """The first pass has all checks, the next one no test of B on its own, the last one none. Each starts from the opening state."""
    # TIME would add a solve (test_a_step_that_the_limit_stops_is_solved_as_if_there_were_none).
    monkeypatch.setattr(_monolithic_checks, 'step_limit', lambda *args: args[5])
    column = _supplied_beside_a_ramp(backend, *sink, limit)
    if message is None:
        _run(column)
        assert _error(column, dict(M=0.02 * 0.52**2, B=1e-2 * 0.48)) <= 1.0
        return
    with pytest.warns(RuntimeWarning, match=re.escape('solved again without the ' + message)) as caught:
        report = column.step(1.0)
    assert sum('solved again' in str(w.message) for w in caught) == 1
    failed = 1 if message == WITHOUT_RAISE_CHECKS else 2
    if failed == 1:
        assert _error(column, dict(M=0.02 * 0.52**2)) <= 1.0

    clip_floor = _monolithic.clip_floor
    monkeypatch.setattr(_monolithic, 'clip_floor', lambda atol, rows, raised=(): clip_floor(atol, rows))
    if failed == 2:
        monkeypatch.setattr(_monolithic_checks, 'CROSSING_LIMIT', -1)
    alone = _supplied_beside_a_ramp(backend, *sink, limit)
    expected = alone.step(1.0)
    for name in column.species:
        assert_array_equal(column.profiles[name], alone.profiles[name])
        if name != 'TIME':
            assert column.mass_balance()[name].clamp == alone.mass_balance()[name].clamp
    assert report.rate_amounts == expected.rate_amounts
    assert report.reaction_amounts == expected.reaction_amounts
    new, old = report.monolithic_solver_stats, expected.monolithic_solver_stats
    assert new.attempts == old.attempts + failed * limit
    assert new.attempts == new.accepted_steps + new.rejected_steps
    assert (new.min_step, new.max_step_taken) == (old.min_step, old.max_step_taken)
    assert (new.clamp_count, new.negative_policy_events) == (old.clamp_count, old.negative_policy_events)


def test_each_kind_of_repeat_warns_once(backend):
    column = _supplied_beside_a_ramp(backend, *INHIBITED, 200)
    opening = {name: column.profiles[name].copy() for name in column.species}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for limit in (200, 200, 14, 14, 200):
            column.ode_max_substeps = limit
            column.set_state(opening)
            column.step(1.0)
    messages = [str(w.message) for w in caught if 'solved again' in str(w.message)]
    assert len(messages) == 2
    assert WITHOUT_RAISE_CHECKS in messages[0]
    assert WITHOUT_CHECKS in messages[1]


@pytest.mark.parametrize('top', ('fixed', 'reservoir'))
@pytest.mark.parametrize('tolerance', TOLERANCES)
def test_crossing_with_transport(backend, top, tolerance):
    options = dict(top=top, n=11)
    column = _run(_late(backend, tolerance=tolerance, **options))
    reference = _run(_late(backend, max_step=2e-3, tolerance='tight', **options))
    assert _error(column, {n: reference.profiles[n] for n in ('Ca', 'M')}) <= 1.0


@pytest.mark.parametrize('tolerance, attempts', (('default', 90), ('tight', 160)))
def test_many_nodes_cross_one_after_the_other(backend, tolerance, attempts):
    """One rejection repeats the whole column step, so the retry has to end at the crossing."""
    supply = np.linspace(0.6, 1.0, 41)
    column = _run(_late(backend, X=supply, n=41, tolerance=tolerance))
    crossing = supply / 1.25
    assert _error(column, dict(Ca=0.5 - 0.625 * (1.0 - crossing) ** 2, M=0.2 + supply ** 2 / 2.5)) <= 1.5
    assert column.monolithic_solver_stats.attempts <= attempts


def test_a_rate_that_stops_and_starts_again_inside_a_step(backend):
    """The supply (t - 0.16) (t - 0.84) is positive at both ends of the step and negative between them."""
    k, p, q = 1e9, 0.16, 0.84
    column = _column(backend, dict(X=0.0, V=0.0, Ca=0.5 + p * q / k, M=1.0), dict(Rp=FORMS['max']),
                     dict(X='1.0', V='2 * X', Ca='V - X + pq - Rp', M='Rp - V + X - pq'), dict(k=k, K=0.5, pq=p * q),
                     tolerance='tight', n=3)

    def supplied(t):
        return t ** 3 / 3 - t * t / 2 + p * q * t
    # From p on Ca follows the supply. It rises again after q, but does not reach K before the end of the step.
    calcium = 0.5 + min(supplied(1.0) - supplied(p), 0.0)
    assert _error(_run(column), dict(Ca=calcium)) <= 2.0


def _opposed(backend, b, back, k=1e8, tolerance='tight', **options):
    """A ramp with a slower opposed rate that brings Ca back to K after the crossing at t = b."""
    return _column(backend, dict(X=0.0, Ca=0.5 + b / k, M=1.0), dict(Rp=FORMS['max'], Rd='back * (K - Ca)'),
                   dict(X='1.0', Ca='b - X - Rp + Rd', M='Rp - Rd'), dict(k=k, K=0.5, b=b, back=back),
                   tolerance=tolerance, n=3, **options)


@pytest.mark.parametrize('b, back', ((0.5, 10.0), (0.99, 1e3), (0.5, 1e6)))
def test_a_takeover_is_accurate(backend, b, back):
    """dCa/dt = b - t + back (K - Ca) after the crossing. The opposed rate has only the rest of the step to act."""
    rest = 1.0 - b
    calcium = 0.5 - (rest - (1.0 - np.exp(-back * rest)) / back) / back
    assert _error(_run(_opposed(backend, b, back)), dict(Ca=calcium)) <= 1.0


@pytest.mark.parametrize('feed, stop', ((1e-12, 0.89), (1e-8, 0.7)))
def test_an_unrelated_clamp_leaves_the_takeover_accurate(backend, feed, stop):
    """Rt stops earlier in the step and moves almost nothing. It must not set the time of the takeover."""
    column = _opposed(backend, 0.99, 1e3)
    column.constants.update(feed=feed, stop=stop)
    column.rates['Rt'] = 'feed * (stop - X)'
    column.dcdt['M'] = 'Rp - Rd + Rt'
    calcium = 0.5 - (0.01 - (1.0 - np.exp(-10.0)) / 1e3) / 1e3
    assert _error(_run(column), dict(Ca=calcium)) <= 1.0
    assert column.monolithic_solver_stats.attempts <= 25


def test_an_unrelated_clamp_causes_no_retry(backend):
    """Rt stops just before the end. The rest of the step after it is too short to accept the takeover at t = 0.5."""
    column = _opposed(backend, 0.5, 1e5, tolerance='default')
    column.constants.update(feed=1e-12, stop=0.999)
    column.rates['Rt'] = 'feed * (stop - X)'
    column.dcdt['M'] = 'Rp - Rd + Rt'
    assert _run(column).monolithic_solver_stats.rejected_steps == 0


def test_the_retry_ends_at_the_first_of_two_stops(backend, monkeypatch):
    monkeypatch.setattr(_monolithic_checks, 'CROSSING_LIMIT', 1)  # an accepted step gives a new budget
    k, stop = 1e8, dict(Ca=0.35, Fe=0.7)
    column = _column(backend, dict(X=0.0, Ca=0.5 + stop['Ca'] / k, Fe=0.5 + stop['Fe'] / k, M=2.0),
                     dict(Rp='k * (Ca - K)', Rq='k * (Fe - K)'),
                     dict(X='1.0', Ca='bc - X - Rp', Fe='bf - X - Rq', M='Rp + Rq'),
                     dict(k=k, K=0.5, bc=stop['Ca'], bf=stop['Fe']), n=3)
    assert _error(_run(column), {n: 0.5 - (1.0 - t) ** 2 / 2 for n, t in stop.items()}) <= 0.25
    assert column.monolithic_solver_stats.rejected_steps == 2


def test_two_takeovers_in_one_node(backend):
    """The later one has less time to act. The time of the earlier one would hide 18 units."""
    k, b, back = 1e8, dict(Ca=0.9, Fe=0.99), dict(Ca=1e5, Fe=1e3)
    column = _column(backend, dict(X=0.0, Ca=0.5 + b['Ca'] / k, Fe=0.5 + b['Fe'] / k, M=2.0),
                     dict(Rp='k * (Ca - K)', Rd='kd * (K - Ca)', Rq='k * (Fe - K)', Rs='ks * (K - Fe)'),
                     dict(X='1.0', Ca='bc - X - Rp + Rd', Fe='bf - X - Rq + Rs', M='Rp - Rd + Rq - Rs'),
                     dict(k=k, K=0.5, kd=back['Ca'], ks=back['Fe'], bc=b['Ca'], bf=b['Fe']), tolerance='tight', n=3)
    exact = {n: 0.5 - ((1 - b[n]) - (1 - np.exp(-back[n] * (1 - b[n]))) / back[n]) / back[n] for n in b}
    assert _error(_run(column), exact) <= 2.0


@pytest.mark.parametrize('units, rejected', ((0.98, 0), (1.03, 1)))
def test_the_limit_is_one_tolerance_unit(backend, units, rejected):
    """The amount in reverse is c (1 - t)^2 / 2 after the crossing at t. Ca has the smallest scale."""
    scale = 1e-6 + 1e-3 * 0.5
    column = _late(backend, X=1.25 - np.sqrt(2.0 * 1.25 * units * scale))
    assert _run(column).monolithic_solver_stats.rejected_steps == rejected


@pytest.mark.parametrize('top', (None, 'fixed'))
def test_a_clamp_that_is_off_may_overflow_elsewhere(backend, top):
    column = _column(backend, dict(A=0.2, P=1.0), dict(R='A - K'), dict(A='0', P='(R * a) * a'),
                     dict(K=0.5, a=1e180), n=3, top=top)
    _run(column, 2)
    np.testing.assert_allclose(column.profiles['P'], 1.0)


@pytest.mark.parametrize('top, fed, units, rejected', (
    (None, 'Ca', 1.8, 1), ('fixed', 'Ca', 1.8, 0), ('fixed', 'M', 1.8, 1),
    ('reservoir', 'Ca', 1.8, 0), ('reservoir', 'Ca', 5.4, 1), ('reservoir', 'M', 1.8, 1)))
def test_feeds_at_the_top_node(backend, top, fed, units, rejected):
    """A fixed value takes nothing. A reservoir of height 1 takes a fifth. Only the top node runs in reverse."""
    k = 2 * units * (1e-6 + 1e-3) / 0.99 ** 2
    column = _column(backend, dict(Z=[32768.01, 32767.0, 32767.0], Ca=1.0, M=1.0), dict(Rp='k * (Z - K)'),
                     dict(Z='-1.0', **{fed: 'Rp'}), dict(k=k, K=32768.0), top=top, height=1.0, n=3)
    assert _run(column).monolithic_solver_stats.rejected_steps == rejected


def _compiled(column):
    """The compiled functions of the program that this column ran."""
    run = reaction_backend._cached_monolithic_dispatcher(column._monolithic_last_dispatcher_key)
    return run.py_func.__globals__


def _share(backend, g, G, D, K0, K1, J=0.0, trial=0.0, atol=1.0):
    """The share that a step of size 1 from zero may keep. One node, one species."""
    g, G, D = np.array(g, float), np.array(G, float)[:, None], np.array(D, float)[None, :]
    y, trial, K0, K1, atol, unit = (np.array([v], float) for v in (0.0, trial, K0, K1, atol, 1.0))
    J, rtol, size = np.array([[J]], float), 1e-3, len(g)
    if backend == 'numpy':
        program = SimpleNamespace(ir=SimpleNamespace(crossing_lists=((0, size),)))
        reservoir = SimpleNamespace(pinned_eff=np.zeros((1, 1), bool), res_idx=(), eps=())
        watch = _monolithic_checks.Watch(program, reservoir)
        watch.g, watch.G, watch.D = g[:, None], G[..., None], D[..., None]
        with np.errstate(all='ignore'):
            return watch.share(1.0, y[:, None], trial[:, None], K0[:, None], K1[:, None], J[None], rtol, atol)
    return _compiled(_run(_late('compiled')))['_node_share'](
        1.0, y, trial, K0, K1, J, g, G, D, unit, rtol, atol, *np.empty((3, size)), np.empty(1), np.empty((1, 1)),
        np.empty(1, np.int64), np.empty(1))


def test_the_limits_of_one_node(backend):
    # A straight argument from 1 to -1 has the mean 0.25 in reverse.
    assert _share(backend, [1], [1], [3.9], -1, -3) == 1.0
    assert _share(backend, [1], [1], [4.1], -1, -3) == 0.5
    # Two clamps with 0.6 units each count together.
    assert _share(backend, [1, 1], [1, 1], [2.4, 2.4], -1, -3) == 0.5
    # The larger of both ends sets the scale.
    assert [_share(backend, [1], [1], [6e-6], -1, -3, trial=y, atol=1e-6) for y in (0.0, 1e-3)] == [0.5, 1.0]
    # A takeover may move the species by two units: here by 1.9 and 2.1.
    assert [_share(backend, [1, -1], [1, -1], [16, d], -1, -3, J=16 + d) for d in (-8.4, -7.6)] == [1.0, 0.5]
    # The retry keeps between 1e-4 and 0.98 of the step.
    assert _share(backend, [1], [1], [1], -1e5, -3e5) == 1e-4
    assert _share(backend, [1], [1], [1e5], 0, -2.02) == 0.98


def test_retry_when_an_inclusive_clamp_starts_at_the_threshold(backend):
    column = _column(backend, dict(X=16384.0, Y=1.0),
                     dict(A='0.5 - t', B='t - 0.5', C='where(X >= 16384, t, 0)', D='where(X > 16384, t, 0)'),
                     dict(X='1', Y='A - B + C - D - 0.5 + t**2 * (1 - t)'), {}, n=3, immobile=('X', 'Y'))
    column.functions['t'] = 'X - 16384'
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        _run(column)
    assert _error(column, {'Y': 0.5827954444449767}) < 0.01
    assert column.monolithic_solver_stats.attempts == 11
    assert column.monolithic_solver_stats.backend == backend


def test_retry_uses_the_original_feeds_after_tangent_projection(backend):
    species = ('A', 'B', 'C', 'M', 'S')
    constants = dict(K=0.5, T=5e-16, q=1e14)
    rates = dict(P='A - K', O='K - B', Q='q * where(M < T, 2 * (T - M), 0)')
    rhs = dict(A='-0.3', B='-0.3', C='-0.18', M='1.5e-15', S='-P + 2 * O - Q')
    program = reaction_ir.compile_reactions(
        species, {}, constants, rates, rhs, N=1, non_negative_rates=True, two_lists=True, zero_floor=('M',))
    y = np.array([[0.6], [0.6], [0.55], [-1e-8], [1.0]])
    delta = np.array([[-0.3], [-0.3], [-0.15], [1.5e-15], [0.0]])
    atol = np.full(len(species), 1e-6)
    band = _monolithic._tangent_band(np.full(len(species), np.nan), atol)
    band[0][3, 0] = -1e-7
    band[1][3] = 1e-15   # beyond T: the original list then has no slope there
    tangent = _monolithic._tangent_state(y, delta, band)
    trial = y + delta
    pinned = np.zeros_like(y, dtype=bool)
    if backend == 'numpy':
        watch = _monolithic_checks.Watch(program, SimpleNamespace(pinned_eff=pinned, res_idx=()))
        watch.rhs_jac(y, constants, np.arange(1))
        _, jac = watch.rhs_jac(tangent, constants, np.arange(1), tangent=True)
        with np.errstate(all='ignore'):
            share = watch.share(1.0, y, trial, delta, delta, jac, 1e-3, atol)
    else:
        numba = pytest.importorskip('numba')
        lowered = reaction_lowering.lower(program, include_rates=True)
        run, _, _ = reaction_backend._monolithic_dispatcher(numba, lowered)
        kernels = run.py_func.__globals__
        watch = kernels['_new_watch'](1, len(species), pinned, np.empty(0, np.int64), np.empty(0))
        params = tuple(a[:, 0].copy() for a in lowered.params(constants, 1))
        f, jac = np.empty(len(species)), np.empty((1, len(species), len(species)))
        evaluate = kernels['_rhs_jac_crossings']
        evaluate(y[:, 0].copy(), *params, f, jac[0], watch[1][0], watch[2][0], watch[3][0])
        evaluate(tangent[:, 0].copy(), *params, f, jac[0], watch[4], watch[2][0], watch[3][0])
        share = kernels['_crossing_share'](1.0, y.T, trial.T, delta.T, delta.T, jac, watch, 1e-3, atol)
    assert share == pytest.approx(1 / 6, abs=1e-15, rel=0)


def test_wider_crossing_list_can_request_a_shorter_retry(backend):
    constants = dict(K=1.0, T=1.5)
    program = reaction_ir.compile_reactions(
        ('A', 'Y'), {}, constants, dict(P='where(A > K, A - K, 0)', Q='where(A > T, A / T - 1, 0)'),
        dict(A='0', Y='P + Q'), N=1, non_negative_rates=False, two_lists=True)
    y = np.array([[2.0], [1.0]])
    k0 = np.array([[-1.0], [0.0]])
    k1 = np.array([[-3.0], [0.0]])
    trial = y + 0.5 * (k0 + k1)
    atol = np.full(2, 1e-6)
    pinned = np.zeros_like(y, dtype=bool)
    ranges = program.ir.crossing_lists
    if backend == 'numpy':
        watch = _monolithic_checks.Watch(program, SimpleNamespace(pinned_eff=pinned, res_idx=()))
        _, jac = watch.rhs_jac(y, constants, np.arange(1))
        with np.errstate(all='ignore'):
            share = watch.share(1.0, y, trial, k0, k1, jac, 0.0, atol)
            separate = [watch._share(1.0, y, trial, k0, k1, jac, 0.0, atol,
                                     watch.g[start:stop], watch.G[start:stop], watch.D[:, start:stop])
                        for start, stop in ranges]
    else:
        numba = pytest.importorskip('numba')
        lowered = reaction_lowering.lower(program, include_rates=True)
        run, _, _ = reaction_backend._monolithic_dispatcher(numba, lowered)
        kernels = run.py_func.__globals__
        watch = kernels['_new_watch'](1, 2, pinned, np.empty(0, np.int64), np.empty(0))
        params = tuple(a[:, 0].copy() for a in lowered.params(constants, 1))
        f, jac = np.empty(2), np.empty((1, 2, 2))
        _, g, G, D, _, unit, amount, zero, own, *scratch = watch
        kernels['_rhs_jac_crossings'](y[:, 0], *params, f, jac[0], g[0], G[0], D[0])
        share = kernels['_crossing_share'](1.0, y.T, trial.T, k0.T, k1.T, jac, watch, 0.0, atol)
        separate = [kernels['_node_share'](1.0, y[:, 0], trial[:, 0], k0[:, 0], k1[:, 0], jac[0],
                                           g[0, start:stop], G[0, start:stop], D[0, :, start:stop],
                                           unit[0], 0.0, atol, amount[start:stop], zero[start:stop],
                                           own[start:stop], *scratch)
                    for start, stop in ranges]
    assert separate == pytest.approx([0.5, 0.25], abs=1e-15, rel=0)
    assert share == min(separate)


STEEP = (dict(A=32768.0, B=32768.0, X=32768.0, P=1.0), dict(R='a * (B - A) + c - d * (X - x)'),
         dict(A='2.0', B='2.0', X='1.0', P='b * R - d * (c - d * (X - x))'))
HANDOVER = (dict(A=65536.0, B=65536.0, X=32768.0, P=1.0),
            dict(R='1 - 2 * (X - x)', S='2 * (X - x) - 1', U='a * (a * (B - A)) - 1'),
            dict(A='4.0', B='4.0', X='1.0', P='R - S - 1 + U'))
PARABOLA = '((X - x) * (1 - 0.5 * (X - x)) + 0.375)'
LARGE = (dict(X=131072.0, V=32768.0, P=1.0), dict(R=f'a * {PARABOLA}'),
         dict(X='8 - 12 * (V - 32768)', V='1.0', P=f'b * R - {PARABOLA}'))
LATE = '1 + 20 * (X - x) - 28 * (V - x) - a * (Y - x)'
LAST = (dict(X=32768.0, V=32768.0, Y=32768.0, P=1.0), dict(R=LATE),
        dict(X='1.0', V='X - x', Y='1.0', P=f'b * (R - ({LATE}))'))


@pytest.mark.parametrize('model, constants, attempts', (
    pytest.param(STEEP, dict(a=1e308, b=1e-308, c=1.0, d=0.0), 9, id='the path of a stop is not finite'),
    pytest.param(STEEP, dict(a=1e308, b=0.0, c=1.0, d=0.0), 1, id='the same without a feed'),
    pytest.param(STEEP, dict(a=1e18, b=1.0, c=2.0, d=1.0), 1, id='products that cancel are far above the argument'),
    pytest.param(HANDOVER, dict(a=1e200), 9, id='the path of a start is not finite'),
    pytest.param(LARGE, dict(x=131072.0, a=1.0, b=1.0), 16, id='an ordinary rate'),
    pytest.param(LARGE, dict(x=131072.0, a=1e308, b=1e-308), 16, id='the same near the largest number'),
    pytest.param(LAST, dict(a=2.0 ** -52, b=1e30), 3, id='the root is the end of the step')))
def test_extreme_arguments(backend, model, constants, attempts):
    """Both backends take the same number of attempts."""
    column = _run(_column(backend, *model, {'x': 32768.0, **constants}, n=3, immobile='ABPVXY'))
    assert _work(column)[0] == attempts
    if model is LARGE:
        assert _error(column, dict(P=1.16024126)) <= 1.0


def test_a_change_that_overflows_does_not_count_without_a_slope(backend):
    """The first two stages of A add up to more than the largest number. R does not depend on A."""
    column = _column(backend, dict(X=1.0, A=0.0, P=1.0), dict(R='X'), dict(X='0', A='a', P='R'), dict(a=1.25e307),
                     n=3, immobile='AXP')
    column.atol = 4e307
    column.step(10.0)
    np.testing.assert_allclose(column.profiles['P'], 11.0)
    assert column.monolithic_solver_stats.rejected_steps == 0


def test_the_tangent_keeps_the_opening_argument(backend):
    """The state of the tangent can lie on the other side of the clamp."""
    column = _run(_late(backend, n=3))
    pinned, at_zero, below = np.zeros((3, 3), bool), np.zeros((3, 3)), np.full((3, 3), -0.5)
    if backend == 'numpy':
        program = column._compile_reaction_program(column._reaction_dcdt())
        watch = _monolithic_checks.Watch(program, SimpleNamespace(pinned_eff=pinned, res_idx=(), eps=()))
        watch.g = 7.0
        watch.rhs_jac(at_zero, column._reaction_constants(), np.arange(3), tangent=True)
        assert watch.g == 7.0
        return
    names, params = _compiled(column), column.dynamic_functions['reaction_params'][3:]
    watch = names['_new_watch'](3, 3, pinned, np.empty(0, np.int64), np.empty(0))
    watch[1][:] = 7.0
    assert names['_project_tangent'](
        below, *(np.ascontiguousarray(p.T) for p in params), -1, np.ones((3, 3)), np.full(3, -1.0),
        np.empty((3, 3, 3)), at_zero, np.zeros(3, bool), np.zeros(3, np.int64), watch) == 0
    assert_array_equal(watch[1], 7.0)


def test_a_takeover_by_the_opposed_clamp_is_not_rejected(backend, monkeypatch):
    # Measure the crossing check alone. A threshold cycle can spend extra attempts at finer tolerances.
    monkeypatch.setattr(Column, '_monolithic_repeat_levels', staticmethod(lambda *args: ()))
    new, old = _run(_pair(backend), 10), _without_check(monkeypatch, lambda: _pair(backend), 10)
    assert _work(new)[0] <= 1.05 * _work(old)[0]


_OPENING = 'k * K * where(Ca < K, 1 - Ca / K, 0)'


@pytest.mark.parametrize('rates, extra, auto', (
    pytest.param(dict(B='P - 0.75'), 'B + where(Ca > 2, Ca / 2 - 1, 0)', True, id='nested-at-zero'),
    pytest.param({}, f'where(Ca > K, {_OPENING}, 0)', True, id='guarded-opening'),
    pytest.param(dict(Q=f'{_OPENING} * exp(-100 * (X - 16384)**2)'), 'Q', True, id='decayed-factor'),
    pytest.param(dict(Q='q * where(Ca > K, Ca / K - 1, 0)'), 'Q', False, id='negative-factor'),
))
def test_legacy_retries_are_preserved_with_additional_clamps(backend, rates, extra, auto):
    k = 67108864.0
    closing = 'k * (Ca - K)' if auto else '(k / 2) * where(Ca > K, Ca - K, 0)'
    constants = dict(k=k, K=0.5) if auto else dict(k=k, K=0.5, q=-16777216.0)
    column = _column(backend, dict(X=16384.0, Ca=0.5 + 0.75 / k), {'P': closing, **rates},
                     dict(X='1', Ca=f'16384.75 - X - P + {extra}'), constants,
                     n=3, immobile=('X', 'Ca'), non_negative_rates=auto)
    _assert_crossing_result(column, backend, 0.46875000000000006, 3)


def _assert_crossing_result(column, backend, calcium, attempts):
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        _run(column)
    assert _error(column, {'Ca': calcium}) < 0.01
    assert _work(column)[0] == attempts
    assert column.monolithic_solver_stats.backend == backend


@pytest.mark.parametrize('threshold, expected, attempts', (
    pytest.param('K - (Z - x0)', 0.46875000000000006, 3, id='falling-threshold'),
    pytest.param('K', 0.4999999962747099, 16, id='real-opening'),
))
def test_opening_with_a_moving_or_fixed_threshold(backend, threshold, expected, attempts):
    k, x0 = 67108864.0, 16384.0
    species = dict(X=x0, Ca=0.5 + 0.75 / k)
    equations = dict(X='1', Ca='x0 + 0.75 - X - P + Q')
    if 'Z' in threshold:
        species['Z'] = x0
        equations['Z'] = '0.75 * (X - x0)**2'
    rates = dict(P='k * (Ca - K)', Q='k * where(Ca < T, T - Ca, 0)')
    column = _column(backend, species, rates, equations, dict(k=k, K=0.5, x0=x0),
                     n=3, immobile=species)
    column.functions['T'] = threshold
    _assert_crossing_result(column, backend, expected, attempts)


def test_a_late_unrelated_switch_does_not_excuse_an_earlier_stop(backend):
    k, d = 65536.0, 1.0 - 2**-12
    rates = dict(R='k * (Ca - K)', S=_OPENING, U='128 * (d - X)', V='128 * (X - d)')
    column = _column(backend, dict(X=0.0, Ca=0.5 + 0.5 / k, Z=2**-10), rates,
                     dict(X='1', Ca='0.5 - X - R + where(X < 0.25, S, 0)', Z='U - V - 128 * (d - X)'),
                     dict(k=k, K=0.5, d=d), n=3, immobile=('X', 'Ca', 'Z'))
    _assert_crossing_result(column, backend, 0.3750000001164153, 14)


def test_an_opening_with_positive_feedback_keeps_the_legacy_retry(backend):
    k, K = 65536.0, 2.0
    column = _column(backend, dict(X=0.0, Ca=K + 0.5 / k), dict(R='k * (Ca - K)', S=_OPENING),
                     dict(X='1', Ca='0.5 - X - R - (Ca - 1) * S'), dict(k=k, K=K), n=3, immobile=('X', 'Ca'))
    _assert_crossing_result(column, backend, 0.9999923708964988, 61)


def test_a_guard_open_at_both_ends_can_suppress_the_takeover(backend):
    k, x0 = float(2**32), 16384.0
    column = _column(backend, dict(X=x0, Ca=0.5 + 0.5 / k), dict(P='k * (Ca - K)', Q=_OPENING),
                     dict(X='1', Ca='x0 + 0.5 - X - P + where((X < x0 + 0.125) | (X >= x0 + 1), Q, 0)'),
                     dict(k=k, K=0.5, x0=x0), n=3, immobile=('X', 'Ca'))
    _assert_crossing_result(column, backend, 0.3749999999994524, 18)


def test_a_clamp_with_no_value_below_the_threshold(backend):
    column = _column(backend, dict(X=0.0, Ca=0.7, M=0.1),
                     dict(R='k * where(Ca > K, sqrt(Ca - H) * (Ca / K - 1), 0)'),
                     dict(X='1', Ca='0.2 - X - R', M='R'), dict(k=1e5, K=0.5, H=0.4),
                     n=3, immobile=('X', 'Ca', 'M'), negative_policy='clip')
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        _run(column)
    reference = dict(Ca=0.18002917401788443, M=0.31997082598211524)
    assert _error(column, reference) <= 1.0
    assert column.monolithic_solver_stats.backend == backend


def test_a_rate_that_stays_on_is_bitwise_unchanged(backend, monkeypatch):
    def build():
        return _late(backend, X=3.0, top='fixed', n=11)
    new, old = _run(build()), _without_check(monkeypatch, build)
    assert _work(new) == _work(old)
    for name in new.species:
        assert_array_equal(new.profiles[name], old.profiles[name])


def test_a_failed_step_is_repeated_without_the_check(backend, monkeypatch):
    old = _without_check(monkeypatch, lambda: _ramp(backend))
    limit = _work(old)[0]
    with pytest.warns(RuntimeWarning, match='solved again') as caught:
        new = _run(_ramp(backend, ode_max_substeps=limit))
    assert sum('solved again' in str(w.message) for w in caught) == 1
    for name in new.species:
        assert_array_equal(new.profiles[name], old.profiles[name])
    assert _work(new)[0] == limit + _work(old)[0]


def test_a_step_that_fails_without_the_check_still_fails(backend):
    column = _ramp(backend, ode_max_substeps=3)
    with pytest.raises(MonolithicSolverError, match='attempt_limit'):
        column.step(1.0)
    np.testing.assert_allclose(column.profiles['M'], 1.0)


def test_an_unresolved_crossing_is_reported_once(backend, monkeypatch):
    monkeypatch.setattr(_monolithic_checks, 'CROSSING_LIMIT', 0)
    column = _ramp(backend)
    opening = {name: column.profiles[name].copy() for name in column.species}
    with pytest.warns(RuntimeWarning, match='in reverse') as caught:
        for _ in range(2):
            column.step(1.0)
            column.set_state(opening)
    assert sum('in reverse' in str(w.message) for w in caught) == 1


@pytest.mark.filterwarnings('ignore:monolithic solver')
@pytest.mark.parametrize('calls, unresolved', ((24, 0), (25, 1), (50, 2)))
def test_the_budget_of_one_step(monkeypatch, calls, unresolved):
    """24 retries, then the step is accepted and the next one has a new budget."""
    shares = iter([0.98] * calls)
    monkeypatch.setattr(_monolithic_checks.Watch, 'share', lambda *args: next(shares, 1.0))
    assert _run(_late('numpy', X=3.0)).monolithic_solver_stats.rejected_steps == calls - unresolved


def test_a_resolved_crossing_does_not_warn(backend):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _run(_late(backend, tolerance='tight'))


@pytest.mark.parametrize('top', ('fixed', 'reservoir'))
def test_backends_take_the_same_steps(top):
    if not reaction_backend.available():
        pytest.skip('compiled backend unavailable')
    numpy, compiled = (_run(_late(b, top=top, n=11, tolerance='tight')) for b in ('numpy', 'compiled'))
    assert _work(numpy) == _work(compiled)
    for name in ('X', 'Ca', 'M'):
        np.testing.assert_allclose(compiled.profiles[name], numpy.profiles[name], rtol=1e-9, atol=1e-13)


def test_prepare_compiles_the_same_driver():
    if not reaction_backend.available():
        pytest.skip('compiled backend unavailable')
    column = _late('compiled')
    reaction_backend.prepare(column)
    assert _run(column).monolithic_solver_stats.recompiles == 0


def test_a_model_without_clamps_keeps_its_driver():
    source = pytest.importorskip('porousmedialab._monolithic_numba').MONOLITHIC_DRIVER_SOURCE
    column = _column('numpy', dict(A=1.0, M=0.0), dict(R='k * A'), dict(A='-R', M='R'), dict(k=1.0),
                     non_negative_rates=False)
    program = column._compile_reaction_program(column._reaction_dcdt())
    assert not program.crossings
    assert _monolithic.clip_rows(column, program) == ()
    assert _monolithic_checks.driver(False, False) == source
