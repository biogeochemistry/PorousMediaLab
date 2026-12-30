"""Consecutive threshold crossings, repeated solves, and discarded work."""
from dataclasses import replace
from itertools import product
import pickle
import sys
from types import SimpleNamespace
import warnings

import numpy as np
from numpy.testing import assert_array_equal
import pytest
from scipy.integrate import solve_ivp

from porousmedialab import Column, Fixed, MonolithicSolverError, MonolithicSolverStats, NoFlux, Recorder, Reservoir
from porousmedialab import _monolithic, _monolithic_checks, reaction_backend
from porousmedialab.lab import NegativeConcentrationError


@pytest.fixture(params=['numpy', 'compiled'])
def backend(request):
    if request.param == 'compiled':
        pytest.importorskip('numba')
    return request.param


_CYCLE_WARNING = (
    'monolithic solver: a rate crossed its threshold more than 10 times in one column step, and the repeats '
    'with smaller tolerances did not settle it. The amounts in this step can be wrong. '
)
_CAP_ADVICE = 'Increase ode_max_substeps, for example tenfold.'
_COUNTS = ('discarded_solves', 'discarded_attempts', 'discarded_accepted_steps', 'unresolved_cycles')


def _column(backend, *, n=21, start=0., **kw):
    return Column(1., 1 / (n - 1), start + 5., 1., tstart=start, streaming=True,
                  ode_method='batched_stiff', coupling='monolithic', reaction_backend=backend,
                  negative_policy='raise', non_negative_rates=False, **kw)


# (precipitation, diffusion, threshold slope, supply, mineral, yield, dissolution, gap)
_PRECIP = (69087.39354563534, 1472.4713075847624, .0009409742785086957, .008022436896773327,
           1.2641147457447877, .7644925971074793, 0., 0.)
_DISSOLVE = (6691.002796601646, 141.86277039716634, .0002750451854650677, .028118167684550742,
             3.597251884024817, 6.305452463894538, 2.8611092553157267, 0.)
_TWO_MINERALS = (5554.132125887416, 151.43348926785316, .0026089080674880387, .0021895549009537264,
                 1.8762471774181604, 6.990342855443353, 0., .0002607290911428138)
_SCALED = (29373.236895309463, 981.4682091175475, .00029609438622275175, .001007473938379806,
           .2911006324202056, 2.6489278793796407, 0., 0.)
_FIXED = (6239812.461927529, 61.365327622488415, .0006798090167226659, .02064048294004621,
          1.1509984604313168, 5.451930258572955, 0., 0.)
_OPEN = (5127787.177601041, 9.6802852358057, .0018261267071283899, .0004292732160458431,
         7.278180226628365, 1.6379702266468161, 0., 0.)
# A neighborhood of the capped case avoids sensitivity at the finest tolerance.
_CAP = (56704229.80595383, 922.459500578637, .00014826929050081454, .0008046645433863038,
        .510523361518856, .8985842211751383, 0., 0.)


def _mineral(backend, params=_PRECIP, *, scale=1., top=None, **kw):
    k, diff, slope, supply, mineral, yield_, dissolution, gap = params
    c = _column(backend, **kw)
    n = c.N
    ca0 = scale * (1. - .25 * supply)
    c.add_species('Ca', theta=1., D=diff / (n - 1)**2, init_conc=ca0,
                  top=NoFlux() if top is None else top, bottom=NoFlux())
    c.add_species('M', theta=1., init_conc=scale * mineral, mobile=False)
    c.constants.update(K=scale * (1. + slope * np.arange(n) / n), k=k, s=scale * supply, f=yield_)
    c.rates['B'] = 'k * where(Ca > K, Ca - K, 0)'
    c.dcdt.update(Ca='s - B', M='f * B')
    if dissolution:
        c.constants['kd'] = dissolution / scale
        c.rates['R'] = 'kd * M * where(Ca < K, K - Ca, 0)'
        c.dcdt.update(Ca='s - B + R', M='f * (B - R)')
    if gap:
        c.add_species('M2', theta=1., init_conc=scale * mineral, mobile=False)
        c.constants['K2'] = c.constants['K'] + scale * gap
        c.rates['P'] = '0.3 * k * where(Ca > K2, Ca - K2, 0)'
        c.dcdt.update(Ca='s - B - P', M2='f * P')
    return c


def _reference(params, *, scale=1., top=None):
    """Integrate the finite-volume balances with Radau, using Ca relative to the threshold offset."""
    k, diff, slope, supply, mineral, yield_, dissolution, gap = params
    n = 21
    dx = 1. / (n - 1)
    K = scale * slope * np.arange(n) / n
    A = diff * (np.diag(-2. * np.ones(n)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1))
    A[0, 1] = A[-1, -2] = 2. * diff
    active = np.ones(n)
    initial = np.full(n, -.25 * supply * scale)
    if top == 'fixed':
        initial[0], active[0], A[0] = 0., 0., 0.
    if isinstance(top, float):
        mix = .5 * dx / (top + .5 * dx)
        initial[0] *= mix
        active[0] = mix
        A[0] *= mix

    def rhs(_, y):
        ca, m = y[:n], y[n:2*n]
        b = k * np.maximum(ca - K, 0.)
        r = (dissolution / scale) * m * np.maximum(K - ca, 0.)
        p = .3 * k * np.maximum(ca - K - gap * scale, 0.) if gap else np.zeros(n)
        dca = A @ ca + active * (scale * supply - b + r - p)
        flux = diff * dx * (ca[1] - ca[0])
        if top == 'fixed':
            flux += .5 * dx * (scale * supply - b[0] + r[0] - p[0])
        return np.r_[dca, yield_ * (b - r), yield_ * p, flux]

    y0 = np.r_[initial, np.full(2*n, mineral * scale), 0.]
    sol = solve_ivp(rhs, (0., 3.), y0, method='Radau', t_eval=[1., 2., 3.], rtol=2e-9, atol=1e-12)
    assert sol.success
    return sol.y.T


@pytest.mark.parametrize('case', ['precipitation', 'dissolution', 'two minerals', 'scaled', 'fixed', 'reservoir'])
def test_repeated_columns_against_radau(backend, case):
    params, scale, top = {
        'precipitation': (_PRECIP, 1., None), 'dissolution': (_DISSOLVE, 1., None),
        'two minerals': (_TWO_MINERALS, 1., None), 'scaled': (_SCALED, 1000., None),
        'fixed': (_FIXED, 1., 'fixed'), 'reservoir': (_OPEN, 1., 3.9980545520979285),
    }[case]
    boundary = Fixed(1.) if top == 'fixed' else Reservoir(top, conc=1.) if top else None
    model = _mineral(backend, params, scale=scale, top=boundary)
    reference = _reference(params, scale=scale, top=top)
    repeats = 0
    flux = 0.
    for expected in reference:
        report = model.step(1.)
        s = report.monolithic_solver_stats
        repeats += s.discarded_solves
        assert not (s.failed_solves or s.unresolved_crossings or s.unresolved_cycles)
        for j, name in enumerate(('M', 'M2')):
            if name in model.profiles:
                target = expected[(j+1)*model.N:(j+2)*model.N]
                np.testing.assert_allclose(model.profiles[name], target, rtol=1e-3, atol=1e-6)
        flux += report.top_flux['Ca']
        if top == 'fixed':
            assert flux == pytest.approx(expected[-1], abs=1e-6, rel=1e-3)
    assert repeats > 0
    assert model.mass_balance().closes()


def test_silently_wrong_without_repeat(backend, monkeypatch):
    expected = _reference(_PRECIP)[-1, 21:42]
    monkeypatch.setattr(Column, '_monolithic_repeat_levels', staticmethod(lambda *args: ()))
    model = _mineral(backend)
    for _ in range(3):
        model.step(1.)
    error = abs(model.profiles['M'] - expected) / (1e-6 + 1e-3 * abs(expected))
    assert error.max() > 5.


def _record_stats(model, monkeypatch):
    results = []
    original = model._monolithic_level

    def level(*args):
        advance, passes, commit = original(*args)

        def observed(checked, crossing_limit, cycle_limit):
            try:
                result = advance(checked, crossing_limit, cycle_limit)
            except MonolithicSolverError as error:
                results.append((cycle_limit, error.reason, error._work))
                raise
            results.append((cycle_limit, 'ok', result.stats))
            return result
        return observed, passes, commit

    monkeypatch.setattr(model, '_monolithic_level', level)
    return results


def test_repeated_report_recorder_and_checkpoint(backend, monkeypatch):
    pytest.importorskip('pandas')
    model = _mineral(backend)
    old = model.get_state()
    stats = MonolithicSolverStats()
    for name in _COUNTS:
        object.__delattr__(stats, name)
    restored = pickle.loads(pickle.dumps(replace(old, monolithic_solver_stats=stats)))
    assert all(getattr(restored.monolithic_solver_stats, name) == 0 for name in _COUNTS)
    model.set_state(restored)
    solves = _record_stats(model, monkeypatch)
    recorder = Recorder(model)
    first = model.step(1.)
    recorder.append(first)
    s = first.monolithic_solver_stats
    assert not (s.failed_solves or s.unresolved_crossings or s.unresolved_cycles)
    assert solves[0][1] == 'cycle'
    work = [entry[2] for entry in solves]
    assert s.discarded_solves == len(work) - 1
    assert s.attempts == sum(w.attempts for w in work)
    assert s.accepted_steps == sum(w.accepted_steps for w in work)
    assert s.attempts - s.discarded_attempts == work[-1].attempts
    assert s.accepted_steps - s.discarded_accepted_steps == work[-1].accepted_steps
    second = model.step(1.)
    recorder.append(second)
    assert not second.monolithic_solver_stats.discarded_solves
    for name in _COUNTS:
        assert recorder.solver_stats()[f'monolithic_{name}'].tolist() == [getattr(s, name), 0]
        assert getattr(model.monolithic_solver_stats, name) == getattr(s, name)
    checkpoint = pickle.loads(pickle.dumps(model.get_state()))
    assert checkpoint.monolithic_solver_stats == model.monolithic_solver_stats
    model.reset()
    assert model.monolithic_solver_stats is None


def test_increasing_attempt_limit_recovers_a_capped_column(backend):
    kw = dict(rtol=1e-5, atol=1e-8)
    model = _mineral(backend, _CAP, **kw)
    opening = model.get_state()
    with pytest.raises(MonolithicSolverError, match=r'The repeats with smaller tolerances did not finish either\. '
                                                  r'Increase ode_max_substeps, for example tenfold\.$') as caught:
        model.step(1.)
    assert caught.value.reason == 'attempt_limit'
    assert model.current_time == opening.current_time
    assert model.monolithic_solver_stats is None
    higher = _mineral(backend, _CAP, ode_max_substeps=40960, **kw)
    report = higher.step(1.)
    assert report.monolithic_solver_stats.discarded_solves > 0
    assert not report.monolithic_solver_stats.unresolved_cycles
    np.testing.assert_allclose(higher.profiles['M'], _reference(_CAP)[0, 21:42], rtol=1e-3, atol=1e-6)


def _turn_counter(backend, opening, gradient, time_row):
    if backend == 'numpy':
        watch = _monolithic_checks.Watch.__new__(_monolithic_checks.Watch)
        watch.g = np.array([[opening]])
        watch.G = np.array(gradient)[None, :, None]
        watch.start_turns(time_row, 1e-3, np.full(len(gradient), 1e-6))

        def count(g, y):
            watch.g[:] = g
            return watch.count_turns(y[:, None])
        return count

    model = _mineral(backend)
    program, _ = model._monolithic_program(model._negative_policies())
    lowering = reaction_backend._monolithic_lowering(model, program)
    run, _, _ = reaction_backend._monolithic_dispatcher(pytest.importorskip('numba'), lowering, clipped=True)
    count_turns = sys.modules[run.__module__]._count_turns
    side = np.array([[opening > 0.]])
    near = np.zeros_like(side)
    turns = np.zeros(side.shape, dtype=np.int64)
    G = np.array(gradient)[None, None, :]
    atol = np.full(len(gradient), 1e-6)
    most = 0

    def count(g, y):
        nonlocal most
        most = max(most, count_turns(y[None, :], np.array([[g]]), G, side, near, turns, time_row, 1e-3, atol))
        return most
    return count


def test_tenth_near_crossing_and_distance_reset(backend):
    y = np.array([1., 365.])
    count = _turn_counter(backend, -.0001, [1., 1.], 1)
    # First change marks the threshold as near, and the next ten are counted.
    values = [count(.0001 * (-1)**j, y) for j in range(10)]
    assert values == list(range(10))
    assert count(.1, y) == 9
    # The outside look also changed side. It must not be the tenth counted change.
    assert count(-.0001, y) == 9
    after_reset = [count(.0001 * (-1)**j, y) for j in range(10)]
    assert after_reset[-1] == 10


@pytest.mark.parametrize('gradient,time_row', [([0., 0.], -1), ([0., 1.], 1),
                                               ([np.inf, 1.], -1), ([np.nan, 1.], -1)])
def test_no_turn_without_finite_species_gradient(backend, gradient, time_row):
    count = _turn_counter(backend, -.0001, gradient, time_row)
    y = np.array([1., 365.])
    with np.errstate(all='ignore'):
        assert [count(.0001 * (-1)**j, y) for j in range(14)] == [0] * 14


def _quiet_case(backend, kind):
    c = _column(backend, n=11, start=365.)
    for name, value in (('O', 1.), ('C', 1.), ('F', 1e-12)):
        c.add_species(name, theta=1., D=.01, init_conc=value, top=NoFlux(), bottom=NoFlux())
    if kind == 'oscillator':
        c.constants.update(k=7.16 * 12., threshold=2.)
        c.rates.update(G='k * O**2 * C', P='where(O > threshold, O - threshold, 0)')
        c.dcdt.update(O='k * (1 - 4*O) + G', C='3*k - G', F='P')
    else:
        c.constants['omega'] = 12*np.pi
        c.rates['L'] = 'where(sin(omega*TIME) > 0, sin(omega*TIME), 0)'
        c.rates['R'] = '0.1 * C * O / (O + 0.1)'
        c.dcdt.update(O='L - R', C='0.2 * L - 0.1 * R')
    return c


@pytest.mark.parametrize('kind', ['light', 'oscillator'])
def test_resolved_switches_keep_same_bits(backend, kind, monkeypatch):
    active = _quiet_case(backend, kind)
    s = active.step(1.).monolithic_solver_stats
    assert (s.discarded_solves, s.unresolved_cycles) == (0, 0)
    monkeypatch.setattr(Column, '_monolithic_repeat_levels', staticmethod(lambda *args: ()))
    disabled = _quiet_case(backend, kind)
    base = disabled.step(1.).monolithic_solver_stats
    assert s.attempts == base.attempts
    for name in active.profiles:
        assert_array_equal(active.profiles[name].view('uint64'), disabled.profiles[name].view('uint64'))


@pytest.mark.parametrize('above', [False, True])
def test_carrier_requires_more_than_four_distances(backend, above):
    distance = 2.**-13
    slope = 1024.
    size = 4. * distance / slope
    y = np.array([np.nextafter(size, np.inf) if above else size])
    count = _turn_counter(backend, -distance, [slope], -1)
    values = [count(distance * (-1)**j, y) for j in range(11)]
    assert values == (list(range(11)) if above else [0] * 11)


def test_tiny_carrier_with_repeated_switches(backend):
    model = _column(backend, n=11)
    model.add_species('O', theta=1., D=.01, init_conc=1., top=Fixed(1.), bottom=NoFlux())
    model.add_species('F', theta=1., init_conc=1e-12, mobile=False)
    model.constants.update(w=12*np.pi, a=3., kx=50.)
    model.rates['X'] = 'kx * F * where(O > 1, O - 1, 0)'
    model.dcdt.update(O='a * sin(w * TIME) - (O - 1) - X', F='-X')
    s = model.step(1.).monolithic_solver_stats
    assert (s.discarded_solves, s.unresolved_cycles) == (0, 0)


def test_elapsed_time_does_not_contribute_to_cycle_distance(backend):
    model = _column(backend, n=3, start=365., max_step=.02)
    model.add_species('X', theta=1., init_conc=.05, mobile=False)
    model.add_species('O', theta=1., init_conc=1., mobile=False)
    model.constants.update(epoch=365.-.05, start=365., w=12*np.pi)
    g = 'TIME - epoch - X'
    model.rates['P'] = f'where({g} > 0, {g}, 0)'
    model.dcdt.update(X='1 + 0.05 * w * cos(w * (TIME - start))', O='P')
    s = model.step(1.).monolithic_solver_stats
    assert model.profiles['O'][0] > 1.
    assert (s.discarded_solves, s.unresolved_cycles) == (0, 0)


@pytest.mark.parametrize('rtol,count', [(1e-3, 4), (1e-5, 3), (1e-9, 1), (np.nextafter(1e-9, 0.), 0)])
def test_repeat_levels_at_rtol_cutoffs(rtol, count):
    prog = SimpleNamespace(crossings=(1,))
    assert len(Column._monolithic_repeat_levels(prog, rtol, np.array([1e-6]))) == count
    tiny = np.array([np.nextafter(0., 1.), 1e-6])
    assert Column._monolithic_repeat_levels(prog, rtol, tiny) == ()


def test_level_floors_and_explicit_negative_tolerance():
    model = _mineral('numpy')
    model.species['M']['atol'] = 1e-5
    policies = model._negative_policies()
    tr = _monolithic.build_transport(model, 1.)
    initial = np.array([model.profiles[name] for name in tr.names])
    atol = model._reaction_atol()
    factor = .01
    floor, commit, ntols = _monolithic.positivity_floor(
        model, tr, initial, policies, atol=atol * factor, rtol=model.rtol * factor)
    assert_array_equal(ntols, factor * atol + (factor * model.rtol) * abs(initial).max(axis=1))
    assert_array_equal(floor, -10. * (atol * factor))
    assert_array_equal(commit, floor)
    model.negative_tol = 0.
    floor, commit, ntols = _monolithic.positivity_floor(
        model, tr, initial, policies, atol=atol * factor, rtol=model.rtol * factor)
    assert_array_equal(ntols, 0.)
    assert_array_equal(floor, -np.inf)
    assert_array_equal(commit, 0.)


def test_repeat_dispatches_scaled_floors(backend, monkeypatch):
    model = _mineral(backend)
    model.add_species('R', theta=1., D=.01, init_conc=1., top=Reservoir(1., conc=1.), bottom=NoFlux(), atol=2e-6)
    model.add_species('C', theta=1., init_conc=1., mobile=False, negative_policy='clip', atol=1e-5)
    model.dcdt['C'] = 's'
    atol = model._reaction_atol()
    rtol = model.rtol
    calls = []

    def observe(rtol, atol, floor, res_floor):
        calls.append((rtol, atol.copy(), floor.copy(), res_floor.copy()))

    if backend == 'numpy':
        original = _monolithic.integrate_numpy

        def run(tr, res, prog, consts, theta, initial, width, time, max_step, rtol, atol, floor, res_floor,
                *args, **kwargs):
            observe(rtol, atol, floor, res_floor)
            return original(tr, res, prog, consts, theta, initial, width, time, max_step, rtol, atol, floor,
                            res_floor, *args, **kwargs)

        monkeypatch.setattr(_monolithic, 'integrate_numpy', run)
    else:
        original = model._monolithic_run_compiled

        def run(tr, res, prog, consts, theta, initial, width, time, max_step, rtol, atol, floor, res_floor, *args):
            observe(rtol, atol, floor, res_floor)
            return original(tr, res, prog, consts, theta, initial, width, time, max_step, rtol, atol, floor, res_floor,
                            *args)

        monkeypatch.setattr(model, '_monolithic_run_compiled', run)

    report = model.step(1.)
    assert report.monolithic_solver_stats.discarded_solves > 0
    opened, repeated = calls[:2]
    for factor, (level_rtol, level_atol, floor, res_floor) in zip((1., .01), (opened, repeated)):
        assert level_rtol == rtol * factor
        assert_array_equal(level_atol, atol * factor)
        assert_array_equal(floor, [
            -10. * level_atol[0], -10. * level_atol[1], -10. * level_atol[2], -np.inf,
            np.nan, np.nan, -np.inf, -level_atol[3],
        ])
        assert_array_equal(res_floor, [-level_atol[2]])


def _zero_negative_tolerance_column(backend, opening, **kw):
    model = _mineral(backend, negative_tol=0., **kw)
    model.add_species('X', theta=1., init_conc=opening, mobile=False)
    model.constants['sink'] = 1e-12
    model.dcdt['X'] = '-sink * TIME**3'
    return model


def test_rejected_endpoint_does_not_contribute_step_sizes(backend, monkeypatch):
    opening = 2.50035e-13
    model = _zero_negative_tolerance_column(backend, opening)
    solves = _record_stats(model, monkeypatch)
    s = model.step(1.).monolithic_solver_stats
    completed = [work for _, reason, work in solves if reason == 'ok']
    assert len(completed) > 1
    assert s.discarded_solves == len(solves) - 1
    kept = _zero_negative_tolerance_column(backend, opening, rtol=model.rtol * 1e-8, atol=model.atol * 1e-8)
    ref = kept.step(1.).monolithic_solver_stats
    for name, profile in model.profiles.items():
        assert_array_equal(profile.view('uint64'), kept.profiles[name].view('uint64'))
    assert s.attempts - s.discarded_attempts == ref.attempts
    assert s.accepted_steps - s.discarded_accepted_steps == ref.accepted_steps
    assert (s.min_step, s.max_step_taken) == (ref.min_step, ref.max_step_taken)
    assert model.monolithic_solver_stats == s


def test_repeats_keep_user_tolerances_after_negative_error(backend):
    model = _zero_negative_tolerance_column(backend, 0., rtol=8e-4, atol=2e-6)
    model.species['M']['atol'] = 1e-5
    with pytest.raises(NegativeConcentrationError, match=r"signed variable\. The repeats with smaller tolerances did not finish either\.$"):
        model.step(1.)
    assert (model.rtol, model.atol, model.negative_tol) == (8e-4, 2e-6, 0.)
    assert_array_equal(model._reaction_atol(), [2e-6, 1e-5, 2e-6])
    assert model.monolithic_solver_stats is None


def _fake_result(attempts=4, accepted_steps=3, turns=0):
    return _monolithic.MonolithicResult(
        *([None] * 8), MonolithicSolverStats(attempts=attempts, accepted_steps=accepted_steps),
        cycle_turns=turns)


def _stop(reason, attempts=3):
    error = MonolithicSolverError(reason, reason=reason, time=0.1, step_size=0.01)
    error._work = MonolithicSolverStats(attempts=attempts, accepted_steps=1)
    raise error


def test_first_failed_pass_and_cycle_are_both_discarded():
    model = _mineral('numpy')
    passes = [(np.array([.1]), 24), (np.array([.2]), 24), (np.array([.3]), -1)]

    def run(floor, _, limit):
        assert limit == 9
        _stop('underflow' if floor is passes[0][0] else 'cycle')

    def fine(factor):
        assert factor == .01
        return lambda floor, crossing, limit: _fake_result(), passes, None

    out, failed, crossing_limit, capped = model._monolithic_solve_step(run, passes, (.01,), fine, lambda _: None)
    s = out.stats
    assert not (failed or capped or s.failed_solves)
    assert crossing_limit == 24
    assert (s.discarded_solves, s.discarded_attempts, s.discarded_accepted_steps) == (2, 6, 2)
    assert (s.attempts, s.accepted_steps) == (10, 5)


@pytest.mark.parametrize('reason', ['attempt_limit', 'underflow', 'final check'])
def test_repeat_progression_and_last_resort_warning(reason):
    model = _mineral('numpy', negative_tol=0.)
    passes = [(np.array([0.]), 24), (np.array([-np.inf]), -1)]
    visited = []
    fallback = _fake_result()
    rejected = _fake_result()

    def original(_, check, cycle_limit):
        if cycle_limit > 0:
            _stop('cycle')
        return fallback

    def level(factor):
        def run(_, crossing, limit):
            visited.append((factor, crossing, limit))
            if factor == .01:
                if reason == 'final check':
                    return rejected
                _stop(reason)
            return _fake_result(attempts=205, accepted_steps=200, turns=17)
        return run, passes, None

    def check_result(out):
        if out is rejected:
            raise NegativeConcentrationError('negative after the final check')

    factors = (.01, .0001)
    result, failed, _, capped = model._monolithic_solve_step(original, passes, factors, level, check_result)
    s = result.stats
    if reason == 'attempt_limit':
        assert visited == [(.01, 24, 9)]
        assert (s.unresolved_cycles, s.discarded_solves) == (1, 2)
        assert s.attempts - s.discarded_attempts == fallback.stats.attempts
        assert capped and failed is None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model._warn_monolithic_cycle(capped)
            model._warn_monolithic_cycle(capped)
        assert [str(w.message) for w in caught] == [_CYCLE_WARNING + _CAP_ADVICE]
    else:
        assert visited == [(.01, 24, 9), (.0001, 24, 0)]
        assert (s.unresolved_cycles, s.discarded_solves) == (0, 2)
        assert s.attempts - s.discarded_attempts == 205


def test_finest_level_can_finish_with_an_unresolved_cycle():
    model = _mineral('numpy')
    passes = [(np.array([0.]), 24)]

    def level(factor):
        assert factor == .01

        def run(_, crossing, limit):
            assert (crossing, limit) == (24, 0)
            return _fake_result(attempts=205, accepted_steps=200, turns=17)
        return run, passes, None

    out, failed, _, capped = model._monolithic_solve_step(
        lambda *args: _stop('cycle'), passes, (.01,), level, lambda _: None)
    assert (out.stats.unresolved_cycles, out.stats.discarded_solves) == (1, 1)
    assert failed is None
    with pytest.warns(RuntimeWarning) as caught:
        model._warn_monolithic_cycle(capped)
    assert str(caught[0].message) == _CYCLE_WARNING + 'Use a smaller rtol and atol.'


def test_cycle_in_a_rate_with_a_species_and_time(backend, monkeypatch):
    model = _mineral(backend)
    model.constants['clock'] = 1e-14
    g = 'Ca - K - clock * TIME'
    model.rates['B'] = f'k * where({g} > 0, {g}, 0)'
    solves = _record_stats(model, monkeypatch)
    model.step(1.)
    limit, reason, work = solves[0]
    assert (limit, reason) == (9, 'cycle')
    assert (work.attempts, work.accepted_steps) == (36, 22)


@pytest.mark.parametrize('policy,top', list(product(('raise', 'clip'), ('flux', 'reservoir'))))
def test_vansjo_keeps_ordinary_steps_bit_identical(backend, policy, top, monkeypatch):
    from benchmarks.fixtures import vansjo_stress as fixture

    class ImplicitColumn(Column):
        def add_species(self, *args, **kwargs):
            if kwargs.get('name') in ('HCO3', 'CO3'):
                return None
            return super().add_species(*args, **kwargs)

        def add_acid(self, species, pKa, charge=0, *, total=None):
            return super().add_acid(('CO2aq', 'HCO3', 'CO3'), pKa, total='DIC')

        def add_ion(self, name, charge, *, read_only=False):
            if name == 'Bg' and not read_only:
                return self.add_background_charge('Bg')
            return super().add_ion(name, charge, read_only=True)

    for key in ('rates', 'dcdt'):
        monkeypatch.setitem(fixture.MODEL, key, {
            name: expr.replace('(DIC + HCO3 + CO3)', '(DIC)') for name, expr in fixture.MODEL[key].items()
        })

    def build():
        c = fixture.build(200, ode_method='batched_stiff', column_class=ImplicitColumn, streaming=True,
                          coupling='monolithic', ph_coupling='implicit', reaction_threads=1,
                          negative_policy=policy, reaction_backend=backend)
        if top == 'reservoir':
            for name in fixture.MODEL['aqueous']:
                if name != 'Bg':
                    c.set_boundary(name, top=Reservoir(377.89, conc=float(c.profiles[name][0]), source=0.))
        return c

    def solve(model):
        states, attempts = [], []
        for _ in range(3):
            s = model.step(fixture.DT).monolithic_solver_stats
            assert s.discarded_solves == s.unresolved_cycles == 0
            attempts.append(s.attempts)
            states.append(np.array([model.profiles[name] for name in model.profiles]).view('uint64'))
        return states, attempts

    states, attempts = solve(build())
    monkeypatch.setattr(Column, '_monolithic_repeat_levels', staticmethod(lambda *args: ()))
    ordinary, ordinary_attempts = solve(build())
    assert attempts == ordinary_attempts
    assert_array_equal(states, ordinary)


def test_repeated_precipitation_with_flow_against_radau(backend):
    params = (392704.5466384446, 61.90132060787469, -.0012311428073961987, .01029287223651163,
              .6234218296871264, .5546407967953987, 0., 0.)
    k, diff, slope, supply, mineral, yield_, _, _ = params
    flow = min(10., .1 * diff) * .22657663615300938 / 100.
    model = _mineral(backend, params, top=Fixed(1.), w=flow)
    tr = _monolithic.build_transport(model, 1.)
    n = model.N
    row = tr.names.index('Ca')
    transport = np.diag(tr.diag_t[row]) + np.diag(tr.sub_t[row], -1) + np.diag(tr.sup_t[row], 1)
    source = transport @ np.ones(n) + tr.rhs_const[row]
    free = ~tr.pinned[row]
    K = slope * np.arange(n) / n

    def rhs(_, y):
        rate = k * np.maximum(y[:n] - K, 0.)
        return np.r_[free * (transport @ y[:n] + source + supply - rate), yield_ * rate]

    initial = np.r_[np.where(free, -.25 * supply, 0.), np.full(n, mineral)]
    ref = solve_ivp(rhs, (0., 3.), initial, method='Radau', t_eval=[1., 2., 3.], rtol=2e-9, atol=1e-12)
    assert ref.success
    for target in ref.y[n:].T:
        model.step(1.)
        np.testing.assert_allclose(model.profiles['M'], target, rtol=1e-3, atol=1e-6)
    assert model.monolithic_solver_stats.discarded_solves > 0
    assert model.mass_balance().closes()


def test_last_resort_error_without_attempt_limit_advice():
    model = _mineral('numpy')
    passes = [(np.array([0.]), 24), (np.array([-np.inf]), -1)]

    def original(_, check, cycle_limit):
        _stop('cycle' if cycle_limit > 0 else 'underflow')

    def level(factor):
        return lambda *args: _stop('nonfinite'), passes, None

    with pytest.raises(MonolithicSolverError) as caught:
        model._monolithic_solve_step(original, passes, (.01,), level, lambda _: None)
    assert caught.value.reason == 'underflow'
    assert str(caught.value) == 'underflow. The repeats with smaller tolerances did not finish either.'


def test_last_resort_keeps_original_bits_and_warns_once(backend, monkeypatch):
    model = _mineral(backend, _CAP)
    start = model.get_state()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        s = model.step(1.).monolithic_solver_stats
        state = np.array([model.profiles[name] for name in model.profiles]).view('uint64')
        model.set_state(replace(start, monolithic_solver_stats=model.monolithic_solver_stats))
        second = model.step(1.).monolithic_solver_stats
    assert s.unresolved_cycles == second.unresolved_cycles == 1
    assert [str(w.message) for w in caught] == [_CYCLE_WARNING + _CAP_ADVICE]
    monkeypatch.setattr(Column, '_monolithic_repeat_levels', staticmethod(lambda *args: ()))
    ordinary = _mineral(backend, _CAP)
    ref = ordinary.step(1.).monolithic_solver_stats
    assert s.attempts - s.discarded_attempts == ref.attempts
    assert s.failed_solves == ref.failed_solves
    assert_array_equal(state, np.array([ordinary.profiles[name] for name in ordinary.profiles]).view('uint64'))
