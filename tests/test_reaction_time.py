"""Reaction time switches use the duration on each side of an edge."""
import ast
import math
import pickle
import warnings

import numpy as np
import pytest

from porousmedialab import Batch, Column, _ros3_numba, desolver, expressions, reaction_backend, rosenbrock
from porousmedialab.lab import NumericalInstabilityError


ROUTES = [
    ('scipy', 'numpy'), ('scipy_sequential', 'numpy'), ('batched_stiff', 'numpy'),
    pytest.param('batched_stiff', 'compiled', marks=pytest.mark.skipif(
        not reaction_backend.available(), reason='compiled reaction backend unavailable')),
]
CLOSED = dict(bc_top_value=0., bc_top_type='flux', bc_bot_value=0., bc_bot_type='flux')


@pytest.mark.parametrize('method,backend', ROUTES)
@pytest.mark.parametrize('splitting', ['lie', 'strang'])
@pytest.mark.parametrize('streaming', [False, True])
def test_column_pulse_through_a_function(method, backend, splitting, streaming):
    model = Column(.4, .1, 1., 1., w=0., ode_method=method, reaction_backend=backend,
                   splitting=splitting, streaming=streaming)
    model.add_species('A', theta=.8, D=.03, init_conc=0., **CLOSED)
    model.functions['pulse'] = 'where((TIME > 0.411) & (TIME <= 0.413), 1., 0.)'
    model.rates['supply'] = 'pulse'
    model.dcdt['A'] = 'supply'
    if streaming:
        model.step(1.)
    else:
        model.solve(verbose=False)
    np.testing.assert_allclose(model.profiles['A'], .002, atol=1e-12, rtol=0)


@pytest.mark.parametrize('method,backend', ROUTES)
def test_node_edges_track_live_constants_after_pickle(method, backend):
    model = Batch(2., 1., N=2, streaming=True, ode_method=method, reaction_backend=backend)
    model.add_species('A', 0.)
    model.constants['edge'] = np.array([.25, .75])
    model.dcdt['A'] = 'where(TIME < edge, 1., 0.)'
    model.step(1.)
    np.testing.assert_allclose(model.profiles['A'], [.25, .75], atol=2e-15, rtol=0)
    restored = pickle.loads(pickle.dumps(model))
    restored.constants['edge'][:] = [1.75, 1.25]
    restored.step(1.)
    np.testing.assert_allclose(restored.profiles['A'], [1., 1.], atol=2e-15, rtol=0)


@pytest.mark.parametrize('method,backend', ROUTES)
def test_one_float_between_time_edges_keeps_its_dose(method, backend):
    model = Batch(2., 1., tstart=1., streaming=True, ode_method=method, reaction_backend=backend)
    model.add_species('A', 0.)
    left = math.nextafter(1., math.inf)
    right = math.nextafter(left, math.inf)
    model.constants.update(left=left, right=right, dose=1/(right-left))
    model.dcdt['A'] = 'where((TIME >= left) & (TIME < right), dose, 0.)'
    model.step(1.)
    assert model.profiles['A'][0] == pytest.approx(1., abs=2e-15)


@pytest.mark.parametrize('method,backend', ROUTES)
def test_two_edges_after_call_end_deliver_dose_in_next_call(method, backend):
    model = Batch(2., 1., streaming=True, ode_method=method, reaction_backend=backend)
    model.add_species('A', 0.)
    left, right = 1.+2e-10, 1.+4e-10
    model.constants.update(left=left, right=right, dose=1/(right-left))
    model.dcdt['A'] = 'where((TIME >= left) & (TIME < right), dose, 0.)'
    model.step(1.)
    assert model.profiles['A'][0] == 0.
    model.step(1.)
    assert model.profiles['A'][0] == pytest.approx(1., abs=2e-15)


def test_uneven_grid_finds_periodic_changes(monkeypatch):
    model = Batch(257., 257., ode_method='scipy', streaming=True)
    model.add_species('A', 0.)
    model.dcdt['A'] = 'where(cos(6.283185307179586 * TIME) > 0.5, 1., 0.)'
    run_pieces = model._run_reaction_pieces
    bounds = []

    def observe(pieces, initial, solve):
        bounds.extend(limits for _, limits in pieces)
        return run_pieces(pieces, initial, solve)

    monkeypatch.setattr(model, '_run_reaction_pieces', observe)
    model.step(257.)
    assert len(set(bounds)) - 1 == 514
    assert model.profiles['A'][0] == pytest.approx(257/3, abs=1e-10)


def test_piece_stop_restarts_sequential_scipy_from_its_original_state():
    model = Batch(20., 20., ode_method='scipy_sequential', streaming=True)
    for name in ('A', 'AGE', 'B'):
        model.add_species(name, 0.)
    model.dcdt.update(A='sqrt(TIME - AGE + .01)', AGE='1', B='where(TIME > 10, 1e-9, 0.)')
    model.step(20.)
    assert model.profiles['A'][0] == pytest.approx(2., abs=1e-10)
    assert model.profiles['AGE'][0] == pytest.approx(20.)


def test_bdf_retry_in_second_piece(monkeypatch):
    model = Batch(1., 1., ode_method='scipy', streaming=True)
    model.add_species('A', 0.)
    model.dcdt['A'] = 'where(TIME > 0.25, 1., 0.)'
    integrate = desolver.ode_integrate_vectorized
    attempts = []

    def fail_second_piece(rhs, initial, width, *, method, **kwargs):
        attempts.append((method, width))
        if method == 'LSODA' and width > .5:
            raise desolver.ODESolverError('second piece LSODA failure')
        return integrate(rhs, initial, width, method=method, **kwargs)

    monkeypatch.setattr(desolver, 'ode_integrate_vectorized', fail_second_piece)
    model.step(1.)
    assert [method for method, _ in attempts] == ['LSODA', 'LSODA', 'BDF']
    assert model.profiles['A'][0] == pytest.approx(.75)


def test_failed_release_retry_rolls_back_streaming(monkeypatch):
    model = Batch(1., 1., ode_method='scipy', streaming=True)
    model.add_species('A', 0.)
    model.dcdt['A'] = 'where(TIME > 0.25, 1., 0.)'
    integrate = model._integrate_cells
    calls = []

    def stop_after_first_piece(rhs, initial):
        calls.append(model.dt)
        if len(calls) > 1:
            raise desolver.ODESolverError('cannot complete the call')
        return integrate(rhs, initial)

    monkeypatch.setattr(model, '_integrate_cells', stop_after_first_piece)
    with pytest.raises(desolver.ODESolverError, match='cannot complete the call'):
        model.step(1.)
    assert calls == pytest.approx([.25, .75, 1.])
    assert model.current_time == 0.
    assert model.state['A'][0] == 0.
    monkeypatch.undo()
    model.step(1.)
    assert model.state['A'][0] == pytest.approx(.75)


@pytest.mark.parametrize('policy', ['clip', 'raise', 'allow'])
def test_policy_applies_only_after_the_original_call(policy):
    model = Batch(1., 1., ode_method='scipy', streaming=True)
    model.add_species('A', .1, negative_policy=policy)
    model.dcdt['A'] = 'where(TIME > .5, .4, -.3)'
    with warnings.catch_warnings(record=True) as caught:
        model.step(1.)
    assert not caught
    assert model.profiles['A'][0] == pytest.approx(.15, abs=1e-10)


def test_invalid_look_keeps_the_original_rate_error():
    model = Batch(1., 1., ode_method='scipy', streaming=True)
    model.add_species('A', 0.)
    model.constants['invalid'] = -1.
    model.dcdt['A'] = 'where(TIME < sqrt(invalid), 1., 0.) + where(TIME > 0.4, 1., 0.)'
    with pytest.raises(NumericalInstabilityError, match='Invalid reaction rate'):
        model.step(1.)


def test_solver_local_time_keeps_the_entire_call():
    model = Batch(1., 1., ode_method='scipy', streaming=True)
    model.add_species('A', 0.)
    model.dcdt['A'] = 't + where(TIME > 0.5, 1., 0.)'
    with pytest.warns(FutureWarning, match='start of the current reaction step'):
        model.step(1.)
    assert model.profiles['A'][0] == pytest.approx(1., rel=.003)


def test_dense_first_call_does_not_scan_future_calls(monkeypatch):
    from porousmedialab import _time_events

    model = Batch(100., 100., ode_method='scipy', streaming=True)
    model.add_species('A', 0.)
    model.constants['period'] = 2*np.pi
    model.dcdt['A'] = 'where(sin(period*TIME)>0.9, 1., 0.)'

    def no_forecast(*args):
        pytest.fail('A call that needs denser samples must scan only its own interval')

    monkeypatch.setattr(_time_events, '_forecast', no_forecast)
    model.step(100.)
    expected = 100. * math.acos(.9) / math.pi
    assert model.profiles['A'][0] == pytest.approx(expected, rel=1e-4)


def test_ordinary_left_limit_stays_away_from_a_singular_edge():
    from porousmedialab import _time_events

    lo, hi = _time_events._bounds(0., .125, {0.: 0.}, .125, {0.: False})
    assert lo == 1e-15 * .125
    assert hi == .125


@pytest.mark.parametrize('backend', ['numpy', pytest.param('compiled', marks=pytest.mark.skipif(
    not reaction_backend.available(), reason='compiled reaction backend unavailable'))])
def test_implicit_ph_in_a_time_pulse(backend):
    model = Batch(1., 1., N=4, streaming=True, ode_method='batched_stiff', ph_coupling='implicit',
                  reaction_backend=backend)
    model.add_species('W', 0.)
    model.add_species('A', np.array([1., 1.1, 1.2, 1.3]))
    model.add_species('Bg', np.linspace(.05, .2, 4), allow_negative=True)
    model.add_acid(('HA', 'An'), 7., total='A')
    model.add_background_charge('Bg')
    model.rates['supply'] = 'pH * where((TIME > 0.41) & (TIME < 0.411), 1., 0.)'
    model.dcdt['W'] = 'supply'
    model.step(1.)
    np.testing.assert_allclose(model.profiles['W'], .001 * model.profiles['pH'], atol=1e-11, rtol=0.)


@pytest.mark.parametrize('comparison,dt,restart', [
    ('sin(5.853052421191861*TIME)*sin(0.6537373128692116*TIME) > -0.38789366862683644', .1, 3),
    ('sin(2.6133174686560157*TIME)*sin(1.8422209012168915*TIME) > -0.5542108090919976', .7, 9),
])
def test_sampled_edge_dose_survives_restart(comparison, dt, restart):
    def build():
        model = Batch(40*dt, dt, ode_method='scipy', streaming=True)
        model.add_species('A', 1.)
        model.add_species('B', .1)
        model.constants.update(q=3., k=.7)
        model.rates.update(S=f'where({comparison}, q, 0)', L='k*A')
        model.dcdt.update(A='S - L', B='L - 0.1*B')
        return model

    model = build()
    for _ in range(restart):
        model.step(dt)
    restored = build()
    restored.set_state(model.get_state())
    for _ in range(restart, 40):
        model.step(dt)
        restored.step(dt)
    for name in ('A', 'B', 'TIME'):
        np.testing.assert_allclose(restored.profiles[name], model.profiles[name], atol=1e-12, rtol=0.)


@pytest.mark.parametrize('source,expected', [
    ('where(sin(2*np.pi*TIME) > 0.99, 1, 0)', math.acos(.99)/math.pi),
    ('where(abs(TIME - .5) < np.e / 1000, 1, 0)', 2*math.e/1000),
])
def test_numpy_attributes_are_constants_for_the_time_search(source, expected):
    model = Batch(1., 1., ode_method='scipy', streaming=True)
    model.add_species('A', 0.)
    model.dcdt['A'] = source
    model.step(1.)
    assert model.profiles['A'][0] == pytest.approx(expected, rel=1e-7)


def test_nonfinite_comparison_keeps_the_other_pulse():
    model = Batch(4., 1., tstart=3., ode_method='scipy_sequential', streaming=True)
    model.add_species('A', 0.)
    model.add_species('B', 0.)
    model.dcdt.update(A='where(1/(TIME - 3) > 5, 1, 0)', B='where((TIME > 3.4) & (TIME < 3.41), 1, 0)')
    with np.errstate(divide='ignore'):
        model.step(1.)
    assert model.profiles['A'][0] == pytest.approx(.2, abs=1e-3)
    assert model.profiles['B'][0] == pytest.approx(.01, rel=1e-7)


@pytest.mark.parametrize('function', ['np.cbrt(TIME + 1)', 'np.log2(TIME + 1.12345)'])
def test_unreadable_comparison_keeps_the_other_pulse(monkeypatch, function):
    import numexpr
    from porousmedialab import expressions

    compile_expression = numexpr.NumExpr
    attempts = []

    def without_log2(expression, signature):
        if 'log2(' in expression:
            attempts.append(expression)
            raise NotImplementedError('log2 is unavailable in this evaluator')
        return compile_expression(expression, signature)

    monkeypatch.setattr(numexpr, 'NumExpr', without_log2)
    model = Batch(2., 1., ode_method='scipy', streaming=True)
    model.add_species('A', 0.)
    model.dcdt['A'] = f'where({function} > 5, 1, 0) + where((TIME > .4) & (TIME < .41), 1, 0)'
    try:
        model.step(1.)
        model.step(1.)
    finally:
        expressions._time_programs.cache_clear()
    assert len(attempts) == ('log2' in function)
    assert model.profiles['A'][0] == pytest.approx(.01, rel=1e-7)


def test_float32_step_does_not_cut_at_a_deadline_after_the_run(monkeypatch):
    start = 1000000.15
    dt = np.float32(.1)
    model = Batch(start + 1., dt, tstart=start, ode_method='scipy')
    model.add_species('A', 101.)
    model.constants['deadline'] = start + 1.01
    model.dcdt['A'] = 'where(TIME < deadline, -100., 0.)'

    def fail_if_cut(*args):
        pytest.fail('The deadline is after the last reaction call')

    monkeypatch.setattr(model, '_run_reaction_pieces', fail_if_cut)
    model.solve(verbose=False)
    assert model.profiles['A'][0] == pytest.approx(101. - 100. * 10 * float(dt), abs=1e-10)


@pytest.mark.parametrize('method', ['scipy', 'scipy_sequential', 'batched_stiff'])
def test_time_search_accepts_a_numeric_derivative(method):
    model = Batch(1., 1., ode_method=method, streaming=True)
    model.add_species('A', 0.)
    model.add_species('B', 0.)
    model.dcdt.update(A='TIME', B=1)
    model.step(1.)
    assert model.state['A'][0] == pytest.approx(.5, abs=1e-5)
    assert model.state['B'][0] == pytest.approx(1.)


@pytest.mark.parametrize('method,backend', ROUTES)
def test_triangular_pulse_cuts_at_the_bend(monkeypatch, method, backend):
    model = Batch(2., .5, ode_method=method, reaction_backend=backend)
    model.add_species('A', 0.)
    model.dcdt['A'] = 'where(abs(TIME - .73) < .12, 1 - abs(TIME - .73)/.12, 0)'
    run_pieces = model._run_reaction_pieces
    upper_limits = []

    def observe(pieces, initial, solve):
        upper_limits.extend(hi for _, (_, hi) in pieces)
        return run_pieces(pieces, initial, solve)

    monkeypatch.setattr(model, '_run_reaction_pieces', observe)
    model.solve(verbose=False)
    has_bend = any(math.isclose(hi, .73, abs_tol=1e-9, rel_tol=0.) for hi in upper_limits)
    assert has_bend == (method == 'batched_stiff')
    tolerance = 1e-8 if method == 'batched_stiff' else 3e-4
    assert model.profiles['A'][0] == pytest.approx(.12, abs=tolerance, rel=0.)


def test_flat_topped_pulse_cuts_at_both_shoulders():
    model = Batch(4., .5, ode_method='batched_stiff')
    model.add_species('A', 0.)
    center, half_width, peak = .478247, .047317, .2775996967950222
    model.constants.update(center=center, half_width=half_width, peak=peak)
    model.functions['slope'] = '1.5 * (1 - abs((TIME - center) / half_width))'
    model.dcdt['A'] = 'where(abs(TIME - center) < half_width, peak * (1 + slope - abs(1 - slope)) / 2, 0)'
    model.solve(verbose=False)
    # The shoulders are at center +/- half_width / 3.
    expected = peak * (4 * half_width / 3)
    assert model.profiles['A'][0] == pytest.approx(expected, abs=2e-10)


@pytest.mark.parametrize('backend', ['numpy', pytest.param('compiled', marks=pytest.mark.skipif(
    not reaction_backend.available(), reason='compiled reaction backend unavailable'))])
def test_symmetric_formation_pulse_keeps_the_ledger_nonnegative(backend):
    model = Batch(4., .5, streaming=True, ode_method='batched_stiff', reaction_backend=backend, rtol=1e-3)
    model.add_species('P', 1.)
    model.constants.update(edge=.75, omega=8*np.pi, q=.0024)
    model.dcdt['P'] = 'where(TIME >= edge, q * (1 + cos(omega * (TIME - edge))), 0)'
    amounts = []
    for day in range(4):
        model.constants['edge'] = day + .75
        for _ in range(2):
            report = model.step(.5)
            assert report.reaction_solver_stats.last_route == 'ros3'
            assert report.reaction_solver_stats.last_backend == backend
            amounts.append(report.reaction_amounts['P'][0])
    assert min(amounts) >= 0.
    assert sum(amounts) == pytest.approx(.0024, abs=1e-6 + 1e-3 * 1.0024, rel=0.)


def test_interrupted_piece_restores_the_fallback_notice(monkeypatch):
    model = Batch(1., 1., streaming=True, ode_method='batched_stiff')
    model.add_species('A', 0.)
    model.dcdt['A'] = 'np.floor(1.5) + where((TIME > .25) & (TIME < .75), .001, 0.)'

    def interrupt(*args):
        raise KeyboardInterrupt

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with monkeypatch.context() as patch:
            patch.setattr(model, '_integrate_cells', interrupt)
            with pytest.raises(KeyboardInterrupt):
                model.step(1.)
        assert not caught
        assert model.current_time == model.state['A'][0] == 0.
        report = model.step(1.)
    fallback = [warning for warning in caught if issubclass(warning.category, desolver.ReactionFallbackWarning)]
    assert len(fallback) == 1
    assert report.reaction_solver_stats.fallback_calls > 0
    assert model.state['A'][0] == pytest.approx(1.0005)


@pytest.mark.parametrize('source', ['TIME', 'A'])
def test_clamped_rate_chain_bounds_comparison_expansion(monkeypatch, source):
    parse = ast.parse
    clamped_parses = []

    def observe(text, *args, **kwargs):
        if text.startswith('where((') and text.endswith(', 0)'):
            clamped_parses.append(text)
        return parse(text, *args, **kwargs)

    monkeypatch.setattr(ast, 'parse', observe)
    rates = (('R0', source),) + tuple((f'R{i}', f'R{i-1}') for i in range(1, 14))
    terms = expressions._time_comparisons(
        ((), rates, (('B', 'where(R13 > .5, 1, 0) + where(TIME > .25, 1, 0)'),)),
        frozenset(), True, 'batched_stiff')
    assert len(clamped_parses) <= (1014 if source == 'TIME' else 14)
    assert [term[0] for term in terms] == ['TIME > 0.25']


@pytest.mark.parametrize('method,backend', ROUTES)
def test_bound_constant_t_can_set_a_time_switch(method, backend):
    model = Batch(1., 1., ode_method=method, reaction_backend=backend, streaming=True)
    model.add_species('A', 0.)
    model.constants['t'] = .41
    model.dcdt['A'] = 'where((TIME >= t) & (TIME < t + .01), 2 * TIME, 0.)'
    model.step(1.)
    tolerance = 1e-5 if method in ('scipy', 'scipy_sequential') else 1e-12
    assert model.state['A'][0] == pytest.approx(.0083, abs=tolerance, rel=0.)


def test_adaptive_solver_keeps_float32_constant_dormant():
    model = Batch(10.2, 2e-7, tstart=10.1999997, ode_method='batched_stiff', streaming=True)
    model.add_species('A', 1.)
    model.constants['deadline'] = np.float32(10.2)
    model.dcdt['A'] = 'where(TIME < deadline, 5000000., 0.)'
    model.step(2e-7)
    # The released solver reads the scalar as 10.2.
    assert float(model.state['A'][0]).hex() == '0x1.fffffffffffffp+0'
    assert model.reaction_solver_stats.rhs_calls == 3
    assert model.reaction_solver_stats.node_attempts == 1


@pytest.mark.parametrize('method,backend', ROUTES[:3])
@pytest.mark.parametrize('named', [False, True], ids=['triangle', 'named-box'])
def test_narrow_abs_window_cuts_at_both_edges(monkeypatch, method, backend, named):
    model = Batch(2., .5, ode_method=method, reaction_backend=backend)
    model.add_species('A', 0.)
    c, w = .7345, 5e-5
    model.constants.update(c=c, w=w)
    if named:
        model.functions['d'] = 'abs(TIME - c)'
        model.dcdt['A'] = 'where(d < w, 1, 0)'
    else:
        model.dcdt['A'] = 'where(abs(TIME - c) < w, 1 - abs(TIME - c)/w, 0)'

    run_pieces = model._run_reaction_pieces
    upper_limits = []

    def observe(pieces, initial, solve):
        upper_limits.extend(hi for _, (_, hi) in pieces)
        return run_pieces(pieces, initial, solve)

    monkeypatch.setattr(model, '_run_reaction_pieces', observe)
    model.solve(verbose=False)
    dose, tolerance = (2*w, 1e-9) if named else (w, 3e-6)
    assert model.profiles['A'][0] == pytest.approx(dose, abs=tolerance, rel=0.)
    for edge in (c - w, c + w):
        assert any(math.isclose(hi, edge, abs_tol=1e-12, rel_tol=0.) for hi in upper_limits)


@pytest.mark.parametrize('method,rate', [
    (method, rate)
    for method in ('scipy', 'scipy_sequential')
    for rate in ('exp(-abs(TIME - c)/5e-5)', '-(abs(TIME - c)**-0.5)*A')
])
def test_abs_outside_comparison_keeps_call_whole(monkeypatch, method, rate):
    model = Batch(2., .5, ode_method=method, non_negative_rates=False)
    model.add_species('A', 1.)
    model.constants['c'] = 1.1374868450180498
    model.dcdt['A'] = rate

    def fail_if_cut(*args):
        pytest.fail('A bend outside a comparison must keep this call whole')

    monkeypatch.setattr(model, '_run_reaction_pieces', fail_if_cut)
    model.solve(verbose=False)


@pytest.mark.parametrize('method', ['rk4', 'butcher5'])
def test_explicit_solver_keeps_time_pulse_in_one_call(monkeypatch, method):
    model = Batch(1., 1., ode_method=method, streaming=True)
    model.add_species('A', 0.)
    model.dcdt['A'] = 'where((TIME > .21) & (TIME < .22), 1, 0)'

    def fail_if_cut(*args):
        pytest.fail('The explicit solver must take the original step')

    monkeypatch.setattr(model, '_run_reaction_pieces', fail_if_cut)
    model.step(1.)


@pytest.mark.parametrize('method,backend', ROUTES[:3])
def test_abs_comparison_with_negative_limit_keeps_call_whole(monkeypatch, method, backend):
    model = Batch(1., 1., ode_method=method, reaction_backend=backend, streaming=True)
    model.add_species('A', 0.)
    model.constants['c'] = .73
    model.dcdt['A'] = 'where(abs(TIME - c) > -.01, 1, 0)'

    def fail_if_cut(*args):
        pytest.fail('The absolute value stays above a negative limit')

    monkeypatch.setattr(model, '_run_reaction_pieces', fail_if_cut)
    model.step(1.)
    assert model.profiles['A'][0] == pytest.approx(1.)


@pytest.mark.parametrize('method,backend,rate,condition', [
    (method, backend, rate, condition)
    for method, backend in ROUTES[:3]
    for rate, condition in (
        ('abs(TIME - c)', 'd < w'),
        ('abs(TIME - c)/w', 'd < 1'),
        ('0.5*abs(TIME - c) + 1', 'w/2 > d - 1'),
    )
] + [pytest.param('batched_stiff', 'compiled', 'abs(TIME - c)', 'd < w', marks=pytest.mark.skipif(
    not reaction_backend.available(), reason='compiled reaction backend unavailable'))])
def test_clamped_rate_keeps_narrow_abs_window(method, backend, rate, condition):
    model = Batch(1., .5, ode_method=method, reaction_backend=backend)
    model.add_species('A', 0.)
    model.constants.update(c=.7345, w=5e-5)
    model.rates['d'] = rate
    model.dcdt['A'] = f'where({condition}, 1/w, 0)'
    model.solve(verbose=False)
    assert model.profiles['A'][0] == pytest.approx(2., abs=1e-6, rel=0.)


@pytest.mark.parametrize('method', ['scipy', 'scipy_sequential'])
def test_scipy_resolves_narrow_cusp_after_cut(method):
    model = Batch(1., .5, ode_method=method)
    model.add_species('A', 0.)
    model.dcdt['A'] = 'exp(-abs(TIME - .27)/.01)*where(TIME > .05, 1, .5)'
    model.solve(verbose=False)
    assert model.profiles['A'][0] == pytest.approx(.02, abs=1e-4, rel=0.)


def test_scipy_step_limit_applies_only_to_cut_pieces(monkeypatch):
    width = 1.
    rtol, atol, species_atol = 1e-3, 1e-6, 1e-8
    integrate = desolver.ode_integrate_vectorized
    settings = []
    stop = False

    def observe(*args, **kwargs):
        settings.append((kwargs['max_step'], kwargs['rtol'], kwargs['atol']))
        if stop and len(settings) == 2:
            raise RuntimeError('stop in second piece')
        return integrate(*args, **kwargs)

    def run(rate):
        model = Batch(width, width, ode_method='scipy', streaming=True, rtol=rtol, atol=atol)
        model.add_species('A', 0., atol=species_atol)
        model.dcdt['A'] = rate
        model.step(width)

    def check(expected):
        assert len(settings) == len(expected)
        for (step, relative, absolute), (expected_step, scale) in zip(settings, expected):
            assert step == expected_step
            assert relative == scale * rtol
            np.testing.assert_array_equal(absolute, scale * np.array([species_atol, atol]))
        settings.clear()

    monkeypatch.setattr(desolver, 'ode_integrate_vectorized', observe)
    run('1')
    check([(np.inf, 1.)])
    pulse = 'where(TIME > .25, 1, 0)'
    run(pulse)
    piece = (width/16, .3)
    check([piece, piece])
    stop = True
    run(pulse)
    check([piece, piece, (np.inf, 1.)])


@pytest.mark.parametrize('method', ['scipy', 'scipy_sequential'])
def test_scipy_resolves_species_threshold_after_time_cut(method):
    rtol, atol = 1e-3, 1e-6
    errors = []
    for threshold in np.linspace(.4, .8, 21):
        model = Batch(10., 10., ode_method=method, rtol=rtol, atol=atol)
        model.add_species('A', 0.)
        model.add_species('B', 1.)
        model.constants['h'] = threshold
        model.dcdt.update(A='where(TIME > 1, 0.1, 0) + where(B > h, 1, 0)', B='-0.1*B')
        model.solve(verbose=False)
        exact = .9 - 10 * math.log(threshold)
        errors.append(abs(model.profiles['A'][0] - exact) / (atol + rtol * exact))

    assert max(errors) <= 3.


@pytest.mark.parametrize('method,backend', ROUTES[2:])
def test_ros3_resolves_species_window_before_time_cut(method, backend):
    rtol, atol = 1e-3, 1e-6
    errors = []
    for initial_b in np.linspace(.9, 1.1, 21):
        model = Batch(6., 6., ode_method=method, reaction_backend=backend, rtol=rtol, atol=atol)
        model.add_species('A', 0.)
        model.add_species('B', initial_b)
        model.dcdt.update(A='where(TIME > 5.75, .1, 0) + where((B > .62) & (B < .7), 4, 0)', B='-.1*B')
        model.solve(verbose=False)
        start, end = np.clip(10 * np.log(initial_b / np.array([.7, .62])), 0., 6.)
        exact = .025 + 4 * (end - start)
        errors.append(abs(model.profiles['A'][0] - exact) / (atol + rtol * exact))

    assert max(errors) <= 3.


@pytest.mark.parametrize('method,backend', ROUTES[:3])
@pytest.mark.parametrize('ticks,expect_pieces', [(6, False), (2**17, False), (2**19, True)])
def test_time_cuts_require_room_for_clock_increments(monkeypatch, method, backend, ticks, expect_pieces):
    start = 1.7e9
    width = ticks * math.ulp(start)
    model = Batch(start + width, width, tstart=start, ode_method=method, reaction_backend=backend, streaming=True)
    model.add_species('A', 0.)
    model.constants['edge'] = start + width / 2
    model.dcdt['A'] = 'where(TIME >= edge, 1, 0)'
    run_pieces = model._run_reaction_pieces
    lengths = []

    def observe(pieces, initial, solve):
        lengths.extend(length for length, _ in pieces)
        return run_pieces(pieces, initial, solve)

    monkeypatch.setattr(model, '_run_reaction_pieces', observe)
    model.step(width)
    assert bool(lengths) == expect_pieces


@pytest.mark.parametrize('method,backend', ROUTES[:3])
def test_deep_comparison_preserves_independent_time_pulse(method, backend):
    model = Batch(1., 1., ode_method=method, reaction_backend=backend, streaming=True)
    model.add_species('A', 0.)
    model.add_species('B', 0.)
    model.dcdt.update(A='where((TIME > .3125) & (TIME < .31256103515625), 16384, 0)',
                      B='where(f4 > 0, 1, 0)')
    argument = 'TIME + 0.01'
    for index in range(5):
        name = f'f{index}'
        model.functions[name] = 'sin(' * 41 + argument + ')' * 41
        argument = name

    model.step(1.)
    assert model.state['A'][0] == pytest.approx(1., abs=1e-9, rel=0.)


def _held_species(backend):
    model = Batch(1., 1., ode_method='batched_stiff', reaction_backend=backend)
    for name, initial in {'X': 1., 'Z': 1., 'A': 0., 'P': 0., 'Q': 0.}.items():
        model.add_species(name, initial)
    model.constants['k'] = 5e-4
    # The compiled backend lowers conjunctions of comparisons.
    both = '&' if backend == 'compiled' else '*'
    model.rates.update(R='k * (X > 1)', S=f'k * ((X**2 > 1) {both} (TIME > 0.4))',
                       U='k * (0.3 + 0.24 * cos(4 * TIME))')
    model.dcdt.update(X='U - R', Z='0', A='-A', P='R', Q='S')
    return model


@pytest.mark.parametrize('method,backend', ROUTES[2:])
def test_a_time_cut_keeps_the_work_of_a_held_species_small(method, backend):
    model = _held_species(backend)
    model.solve(verbose=False)
    stats = model.reaction_solver_stats
    assert stats.last_backend == backend
    assert stats.node_attempts <= 700

    def supply(time):
        return 5e-4 * (0.3 * time + 0.06 * np.sin(4 * time))

    assert model.profiles['P'][0] == pytest.approx(supply(1.), abs=1.2e-6)
    assert model.profiles['Q'][0] == pytest.approx(supply(1.) - supply(.4), abs=2.4e-6)


@pytest.mark.parametrize('method,backend', ROUTES[2:])
@pytest.mark.parametrize('case', ['short piece', 'restart', 'ramps'])
def test_ros3_internal_steps_respect_the_time_cut_limit(monkeypatch, method, backend, case):
    if case == 'short piece':
        model = Batch(1., 1., ode_method=method, reaction_backend=backend)
        model.add_species('A', 0.)
        model.dcdt['A'] = 'where(TIME > 0.05, 2, 1)'
        edge = .05
    else:
        model = _held_species(backend)
        monkeypatch.setattr(rosenbrock, '_RAMPS', case == 'ramps')
        edge = .4
    calls = []
    solve = model._solve_batched_reactions

    def record(*args, **kwargs):
        calls.append(model.dt)
        return solve(*args, **kwargs)

    monkeypatch.setattr(model, '_solve_batched_reactions', record)
    ramped = []
    advance = rosenbrock._Integration._advance

    def check_steps(self, nodes, step, trial, factor, accept, *args):
        assert np.all(step[accept] <= min(1. / 16, 0.3 * self.dt))
        if self.ramps is not None:
            ramped.extend(nodes[accept & self.ramps.any[nodes]])
        advance(self, nodes, step, trial, factor, accept, *args)

    monkeypatch.setattr(rosenbrock._Integration, '_advance', check_steps)
    if backend == 'compiled':
        # Observe accepted native steps before the solver caches the next RHS.
        anchor = '            counters[4] += 1\n'
        source = _ros3_numba.SOURCE
        assert source.count(anchor) == 1
        check = '            assert step <= min(1.0 / 16, 0.3 * dt)\n'
        monkeypatch.setattr(_ros3_numba, 'SOURCE', source.replace(anchor, check + anchor))

    model.solve(verbose=False)
    np.testing.assert_allclose(calls, [edge, 1. - edge])
    stats = model.reaction_solver_stats
    assert stats.last_backend == backend
    if case == 'restart':
        assert stats.node_repeated > 0
    if case == 'ramps':
        assert ramped


@pytest.mark.parametrize('method,backend', ROUTES)
@pytest.mark.parametrize('start,offset', [(1.7e9, .25), (1.3e9, .4)])
def test_cut_call_does_not_read_time_after_its_end(method, backend, start, offset):
    model = Batch(start + 1., 1., tstart=start, ode_method=method, reaction_backend=backend, streaming=True)
    model.add_species('A', 0.)
    model.add_species('B', 0.)
    model.constants.update(edge=start + offset, future=math.nextafter(start + 1., math.inf))
    model.dcdt.update(A='where(TIME >= future, 50, 0)', B='where(TIME >= edge, 50, 0)')
    model.step(1.)
    assert model.profiles['A'][0] == 0.


@pytest.mark.parametrize('method,backend', ROUTES)
@pytest.mark.parametrize('offset', [-5., .25, 2.4])
def test_time_is_exact_after_each_call_with_a_time_comparison(method, backend, offset):
    start = 1.7e9
    model = Batch(start + 5., 1., tstart=start, ode_method=method, reaction_backend=backend, streaming=True)
    model.add_species('B', 0.)
    model.constants['edge'] = start + offset
    model.dcdt['B'] = 'where(TIME >= edge, 50, 0)'
    for call in range(5):
        model.step(1.)
        assert model.profiles['TIME'][0] == start + call + 1.


@pytest.mark.parametrize('method,backend', ROUTES)
@pytest.mark.parametrize('offset', [-5., .03, 2.4])
def test_strang_steps_keep_the_clock_of_the_model(method, backend, offset):
    start = 1.7e9
    tick = math.ulp(start)
    dt = 419431 * tick  # half a step is no whole number of ticks
    model = Column(1., .5, start + 32 * dt, dt, tstart=start, w=0., splitting='strang', ode_method=method,
                   reaction_backend=backend, streaming=True)
    model.add_species('A', theta=1., init_conc=0., mobile=False)
    model.add_species('B', theta=1., init_conc=0., mobile=False)
    model.constants.update(edge=start + offset, future=start + 32 * dt + 16 * tick)
    model.dcdt.update(A='where(TIME >= future, 500, 0)', B='where(TIME >= edge, 1, 0)')
    for _ in range(32):
        report = model.step(dt)
        assert np.abs(model.profiles['TIME'] - report.t1).max() <= tick
    np.testing.assert_array_equal(model.profiles['A'], 0.)


@pytest.mark.parametrize('ticks,late', [(3, 2), (10, 0), (16, 0)])
@pytest.mark.parametrize('method,backend', ROUTES)
def test_tiny_strang_steps_do_not_start_a_later_source(method, backend, ticks, late):
    start = 1.7e9
    dt = ticks * math.ulp(start)
    end = start + 12 * dt
    model = Column(1., .5, end, dt, tstart=start, w=0., splitting='strang', ode_method=method,
                   reaction_backend=backend, streaming=True)
    model.add_species('A', theta=1., init_conc=0., mobile=False)
    model.constants.update(due=end + late * math.ulp(start), q=1 / dt)
    model.dcdt['A'] = 'where(TIME >= due, q, 0)'
    for _ in range(12):
        model.step(dt)
    np.testing.assert_array_equal(model.profiles['A'], 0.)


@pytest.mark.parametrize('method,backend', ROUTES)
def test_steps_with_a_width_of_their_own_keep_their_clock(method, backend):
    start = -2.**44
    model = Batch(-64 * start, -start, tstart=start, ode_method=method, reaction_backend=backend)
    model.add_species('A', 0.)
    model.dcdt['A'] = 'where(TIME >= 0, 2, 0)'
    model.reset()
    for i, model.dt in enumerate((-start - 2., .5), 1):
        model.integrate_one_timestep(i)
    assert model.profiles['TIME'][0] == -1.5
    assert model.profiles['A'][0] == 0.


@pytest.mark.parametrize('method,backend', ROUTES)
def test_step_off_the_grid_keeps_a_clock_near_the_grid_time(method, backend):
    # The clock is 4 last digits of the start before the second grid time.
    start = -2.**46
    model = Batch(-start, -start, tstart=start, ode_method=method, reaction_backend=backend)
    model.add_species('A', 0.)
    model.dcdt['A'] = 'where(TIME >= 0.01, 1, 0)'
    model.reset()
    for i, model.dt in enumerate((-start - .0625, .5), 1):
        model.integrate_one_timestep(i)
    assert model.profiles['TIME'][0] == .4375
    np.testing.assert_allclose(model.profiles['A'], .4275, rtol=1e-6)


@pytest.mark.parametrize('method,backend', ROUTES)
def test_change_of_the_solver_puts_the_clock_on_the_time_grid(method, backend):
    start = 1.7e9
    model = Batch(start + 80., .2, tstart=start, ode_method='rk4', reaction_backend=backend)
    model.add_species('A', 0.)
    model.constants['due'] = start + 80. + 10 * math.ulp(start)
    model.dcdt['A'] = 'where(TIME >= due, 500, 0)'
    model.reset()
    for i in range(1, len(model.time)):
        if i == 301:
            assert abs(model.profiles['TIME'][0] - model.time[300]) > 20 * math.ulp(start)
            model.ode_method = method
        model.integrate_one_timestep(i)
    assert abs(model.profiles['TIME'][0] - model.time[-1]) <= math.ulp(start)
    assert model.profiles['A'][0] == 0.


@pytest.mark.parametrize('kind', ['lie', 'strang'])
@pytest.mark.parametrize('method,backend', ROUTES)
def test_short_step_after_a_long_step_starts_at_the_model_time(method, backend, kind):
    start = -2.**49
    model = Column(1., .5, 1., 1., tstart=start, w=0., splitting=kind, ode_method=method,
                   reaction_backend=backend, streaming=True)
    model.add_species('A', theta=1., init_conc=0., mobile=False)
    model.dcdt['A'] = 'where(TIME >= 0, 1, 0)'
    model.step(math.nextafter(-start, 0.))
    for dt in (.1, .2):
        model.step(dt)
    np.testing.assert_allclose(model.profiles['A'], model.current_time, rtol=1e-6)


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('method,backend', ROUTES)
def test_switch_one_digit_after_the_start_does_not_read_an_earlier_time(method, backend, sign):
    start = 1.7e9
    tick = math.ulp(start)
    model = Batch(start + .5, .5, tstart=start, ode_method=method, reaction_backend=backend, streaming=True)
    for name in 'ABC':
        model.add_species(name, 0., negative_policy='raise')
    model.constants.update(start=start, edge=start + tick, q=sign * 1e6, pulse=1 / tick)
    model.dcdt.update(A='where(TIME < start, q, 0)', B='where(TIME >= edge, 1, 0)',
                      C='where((TIME >= start) & (TIME < edge), pulse, 0)')
    model.step(.5)
    assert model.profiles['A'][0] == 0.
    np.testing.assert_allclose(model.profiles['B'], .5 - tick, rtol=1e-6)
    np.testing.assert_allclose(model.profiles['C'], 1., rtol=1e-6)


@pytest.mark.parametrize('method,backend', ROUTES)
def test_saved_cuts_find_a_switch_between_two_calls(method, backend):
    # The third call starts one last digit before 1.7e9 + 2 * 0.1.
    start, dt = 1.7e9, .1
    tick = math.ulp(start)
    model = Batch(start + 1., dt, tstart=start, ode_method=method, reaction_backend=backend, streaming=True)
    model.add_species('A', 0.)
    model.constants.update(edge=start + 2 * dt, q=0.)
    model.dcdt['A'] = 'where((TIME - edge)**3 < 0, q, 0)'
    for _ in range(2):
        model.step(dt)
    assert model.constants['edge'] - model.current_time == tick
    model.set_constants(q=1 / tick)
    model.step(dt)
    np.testing.assert_allclose(model.profiles['A'], 1., rtol=1e-6)


@pytest.mark.parametrize('method,backend', ROUTES)
def test_pulse_up_to_a_grid_time_is_complete(method, backend):
    # The grid time is 0.10000000000000009, and the pulse ends at 0.1.
    model = Batch(.2, .1, tstart=-1., ode_method=method, reaction_backend=backend)
    model.add_species('B', 0.)
    model.dcdt['B'] = 'where((TIME >= 0.095) & (TIME < 0.1), 10, 0)'
    model.solve(verbose=False)
    np.testing.assert_allclose(model.B.concentration[0, -1], .05, rtol=1e-6)


@pytest.mark.parametrize('method,backend', ROUTES)
def test_cut_in_the_last_digits_of_a_call_keeps_the_other_cuts(method, backend):
    start = -2.**30
    model = Batch(1., 1. - start, tstart=start, ode_method=method, reaction_backend=backend, streaming=True)
    model.add_species('A', 0.)
    model.add_species('B', 0.)
    model.constants['due'] = 1. - 2.**-40
    model.dcdt.update(A='where(TIME >= due, 1, 0)', B='where((TIME > -5e8) & (TIME < -499999000), 1, 0)')
    model.step(1. - start)
    np.testing.assert_allclose(model.profiles['B'], 1000., rtol=1e-6)


@pytest.mark.parametrize('method,backend', ROUTES)
def test_unsigned_step_index(method, backend):
    model = Batch(2., 1., ode_method=method, reaction_backend=backend)
    model.add_species('A', 0.)
    model.dcdt['A'] = 'where(TIME >= 0.5, 1, 0)'
    model.reset()
    for i in np.arange(1, 3, dtype=np.uint64):
        model.integrate_one_timestep(i)
    np.testing.assert_allclose(model.A.concentration[0], [0., .5, 1.5], rtol=1e-6)


@pytest.mark.parametrize('start,dt', [(1.7e9, .2), (-5., .1)])
@pytest.mark.parametrize('kind', ['batch', 'lie', 'strang'])
@pytest.mark.parametrize('method,backend', ROUTES)
def test_stored_steps_keep_the_clock_on_the_time_grid(method, backend, kind, start, dt, monkeypatch):
    end = start + 100 * dt
    tick = math.ulp(max(abs(start), end))
    options = dict(tstart=start, ode_method=method, reaction_backend=backend)
    if kind == 'batch':
        model = Batch(end, dt, **options)
    else:
        model = Column(1., .5, end, dt, splitting=kind, **options)
    for name in 'AB':
        model.add_species(name, init_conc=0., **({} if kind == 'batch' else dict(theta=1., mobile=False)))
    # Adding dt step by step at 1.7e9 would end 20 ticks late, after the future source starts.
    model.constants.update(edge=start + 50.5 * dt, future=end + 10 * tick)
    model.dcdt.update(A='where(TIME >= future, 500, 0)', B='where(TIME >= edge, 1, 0)')
    advance = model.integrate_one_timestep

    def observe(i):
        advance(i)
        assert np.abs(model.profiles['TIME'] - model.time[i]).max() <= 2 * tick

    monkeypatch.setattr(model, 'integrate_one_timestep', observe)
    model.solve(verbose=False)
    np.testing.assert_array_equal(model.profiles['A'], 0.)
    np.testing.assert_allclose(model.profiles['B'], 49.5 * dt, rtol=1e-6)


@pytest.mark.parametrize('method', ['scipy', 'batched_stiff'])
def test_bdf_resolves_a_species_switch_in_a_cut_call(method):
    dt = .09546334564774565
    decay, initial, threshold = 4.096847820243039, 2.9589358103365173, 2.017165051786067
    edge, uptake, supply = .05623423413530186, 5.559722843013803, .0019592621775012245
    model = Batch(dt, dt, ode_method=method, scipy_method='BDF', streaming=True)
    model.add_species('A', 0.)
    model.add_species('B', initial)
    model.constants.update(decay=decay, threshold=threshold, edge=edge, uptake=uptake, supply=supply)
    model.dcdt.update(A='where(TIME > edge, supply, 0) + where(B < threshold, uptake, 0)', B='-decay * B')
    if method == 'batched_stiff':
        # The floor function sends this expression through the configured SciPy fallback.
        model.dcdt['A'] += ' + np.floor(0.5)'
        with pytest.warns(desolver.ReactionFallbackWarning):
            report = model.step(dt)
        assert report.reaction_solver_stats.last_route == 'scipy/BDF'
    else:
        model.step(dt)
    exact = uptake * (dt - math.log(initial / threshold) / decay) + supply * (dt - edge)
    assert model.profiles['A'][0] == pytest.approx(exact, abs=5 * (model.atol + model.rtol * exact), rel=0.)


@pytest.mark.parametrize('method,backend', ROUTES[:3])
def test_unreadable_rate_comparison_keeps_an_independent_pulse(method, backend):
    model = Batch(1., 1., ode_method=method, reaction_backend=backend, streaming=True)
    model.add_species('A', 0.)
    model.add_species('B', 0.)
    model.rates['R'] = 'sin(' * 199 + 'TIME + 0.01' + ')' * 199
    model.dcdt.update(A='where((TIME > .3125) & (TIME < .31256103515625), 16384, 0)', B='where(R > 0, 1, 0)')
    model.step(1.)
    assert model.profiles['A'][0] == pytest.approx(1., abs=1e-9, rel=0.)
