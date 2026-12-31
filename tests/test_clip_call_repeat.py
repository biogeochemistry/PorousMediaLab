"""A reaction call that fails after a depletion retry is solved again as a whole, as in 4.34.0."""

from dataclasses import replace
import warnings

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from porousmedialab import Batch, Column, NegativeConcentrationError, reaction_backend, rosenbrock
from porousmedialab.desolver import ODESolverError, ReactionBackendWarning

SETTINGS = [('numpy', 1), ('compiled', 1), ('compiled', 4)]


@pytest.fixture(params=SETTINGS, ids=lambda p: f'{p[0]}-{p[1]}')
def setting(request):
    if request.param[0] == 'compiled' and not reaction_backend.available():
        pytest.skip('compiled backend unavailable')
    return dict(zip(('reaction_backend', 'reaction_threads'), request.param))


def _batch(setting, N=1, **options):
    return Batch(0.1, 0.1, 'batched_stiff', N=N, **setting, **options)


def _competing_nodes(setting):
    """Node 0 needs the SciPy fallback; node 1 reaches the limit only with the depletion check."""
    m = _batch(setting, 2, scipy_method='RK45', ode_max_substeps=3)
    for name, value in (('A', np.array([0.06, 1.0])), ('B', 1.0), ('D', 1.0)):
        m.add_species(name, value)
    m.constants['k'] = np.array([3.6, 20.0])
    m.dcdt.update(A='-1.0', B='where(A < 0.005, sqrt(B-1), 0.0)', D='-k*D')
    return m


def _window(setting, dB, *, ph=False):
    """A runs out in one step on 4.34.0. dB fails only at the new intermediate state A = 0.015 of node 1."""
    m = _batch(setting, 3, **(dict(ph_coupling='implicit') if ph else {}))
    m.add_species('A', np.array([0.3, 0.06, 0.2]))
    m.add_species('B', 1.0, negative_policy='allow')
    if ph:
        m.add_species('Tot', 1.0)
        m.add_species('Bg', 0.05, allow_negative=True)
        m.add_acid(('HA', 'An'), 7.0, total='Tot')
        m.add_background_charge('Bg')
        m.dcdt['Tot'] = '0.0 * pH'
    m.dcdt.update(A='-1.0', B=dB)
    return m


OVERFLOW = 'where(A > 0.014, where(A < 0.016, exp(1000 * A / 0.015), 0.0), 0.0)'
SINGULAR = 'where(A > 0.014, where(A < 0.016, sqrt(B - 1), 0.0), 0.0)'


def _run(model):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            model.solve(verbose=False)
            error = None
        except (ODESolverError, NegativeConcentrationError) as exc:
            error = exc
    repeat = [str(w.message) for w in caught if 'solved again' in str(w.message)]
    other = [(w.category, str(w.message)) for w in caught if 'solved again' not in str(w.message)]
    return error, repeat, other


def _old_and_new(build, monkeypatch):
    old, floor = build(), Batch._positivity_floor
    with monkeypatch.context() as patch:  # the floors of 4.34.0: 'raise' only
        patch.setattr(Batch, '_positivity_floor', lambda self, initial, **_: floor(self, initial, clip=False))
        old_run = _run(old)
    new = build()
    return old, old_run, new, _run(new)


@pytest.mark.parametrize('build, route, discarded_restarts', [
    (_competing_nodes, 'scipy/RK45', 1),
    (lambda s: _window(s, OVERFLOW), 'ros3', 0),
    (lambda s: _window(s, SINGULAR), 'ros3', 0),
    (lambda s: _window(s, OVERFLOW, ph=True), 'ros3', 0),
    (lambda s: _window(s, SINGULAR, ph=True), 'ros3', 0),
], ids=['competing-nodes', 'overflow', 'singular', 'overflow-implicit-ph', 'singular-implicit-ph'])
def test_c13_a_failed_call_is_solved_again_as_before(setting, build, route, discarded_restarts, monkeypatch):
    old, (old_error, none, old_texts), new, (error, repeat, texts) = _old_and_new(lambda: build(setting), monkeypatch)
    assert old_error is None and error is None and not none
    assert len(repeat) == 1 and f'{new.N} node(s) solved again' in repeat[0]
    assert texts == old_texts  # no extra fallback or backend warning from the failed pass
    expected_restarts = old.reaction_solver_stats.node_repeated + new.N + discarded_restarts
    assert new.reaction_solver_stats == replace(old.reaction_solver_stats, node_repeated=expected_restarts)
    assert new.reaction_solver_stats.last_route == route
    if route == 'ros3':
        assert new.reaction_solver_stats.last_backend == setting['reaction_backend']
        assert not any(issubclass(category, ReactionBackendWarning) for category, _ in texts)
    for name in new.species:
        assert_array_equal(new.species[name]['concentration'], old.species[name]['concentration'])


def test_c13_a_positivity_rejection_in_a_healthy_node_can_trigger_the_call_repeat(setting, monkeypatch):
    def build():
        model = _batch(setting, 2, scipy_method='RK45')
        model.add_species('A', np.array([0.3, 0.06]))
        model.add_species('B', 1.0, negative_policy='allow')
        model.constants['g'] = np.array([1.0, 0.0])
        model.dcdt.update(A='-1.0', B='where(g > 0, sqrt(B-1), 0.0)')
        return model

    old, (old_error, old_repeat, old_warnings), new, (error, repeat, other) = _old_and_new(build, monkeypatch)
    assert old_error is None and error is None and not old_repeat
    # NumPy sees the singular tangent before making a trial. Compiled also tries the healthy node.
    if setting['reaction_backend'] == 'compiled':
        assert len(repeat) == 1 and '2 node(s) solved again' in repeat[0]
    else:
        assert not repeat
    assert other == old_warnings
    assert new.reaction_solver_stats == replace(old.reaction_solver_stats, node_repeated=new.N if repeat else 0)
    for name in 'AB':
        assert_array_equal(new.species[name]['concentration'], old.species[name]['concentration'])


def test_c14_a_call_that_fails_anyway_reports_the_old_error(setting, monkeypatch):
    def build():
        m = _batch(setting, 2, ode_max_substeps=1, negative_tol=1e-6)
        for name, value, policy in (('A', 0.06, 'clip'), ('B', 0.06, 'raise'), ('C', 1.0, 'allow')):
            m.add_species(name, value, negative_policy=policy)
        m.constants.update(k=np.array([1.0, 0.0]), K=np.array([0.0, 1e6]))
        m.dcdt.update(A='-k', B='-k', C='-K*C')
        return m
    _, old, new, (error, repeat, texts) = _old_and_new(build, monkeypatch)
    assert isinstance(old[0], ODESolverError) and isinstance(error, ODESolverError)
    assert str(old[0]) == str(error) and 'attempt_limit at node 0' in str(error)
    assert error.__context__ is None and error.__cause__ is None
    assert not repeat
    assert new.reaction_solver_stats is None or new.reaction_solver_stats.calls == 0
    for name in 'ABC':
        assert_array_equal(new.species[name]['concentration'][:, 1:], 0.0)


@pytest.mark.usefixtures('older_checks_alone')
def test_c15_a_negative_result_of_the_finer_path_still_raises(setting, monkeypatch):
    # The exact end value of B is -1.5e-4 * sqrt(pi). One large step misses the pulse.
    def build():
        model = _batch(setting, negative_tol=1e-6)
        model.add_species('A', 0.06, negative_policy='clip')
        model.add_species('B', 0.0, negative_policy='raise')
        model.dcdt.update(A='-1.0', B='-exp(-((A - 0.015) / 0.00015)**2)')
        return model

    _, (old_error, old_repeat, _), model, (error, repeat, _) = _old_and_new(build, monkeypatch)
    assert old_error is None and not old_repeat
    assert isinstance(error, NegativeConcentrationError) and "'B'" in str(error)
    assert not repeat
    assert model.reaction_solver_stats is None
    for name in 'AB':
        assert_array_equal(model.species[name]['concentration'][:, 1:], 0.0)


@pytest.mark.parametrize('policy, dA', [('raise', '-1.0'), ('clip', '1.0')])
def test_c16_no_second_pass_without_a_depletion_retry(setting, policy, dA, monkeypatch):
    passes = []
    backend = setting['reaction_backend']
    owner = rosenbrock if backend == 'numpy' else reaction_backend
    real = owner.integrate
    monkeypatch.setattr(owner, 'integrate', lambda *a, **k: (passes.append(1), real(*a, **k))[1])
    m = _batch(setting, ode_max_substeps=1, negative_tol=1e-6, negative_policy=policy)
    m.add_species('A', 0.06)
    m.dcdt['A'] = dA
    if policy == 'clip':  # Error control rejects this trial before the positivity check.
        m.add_species('D', 1.0)
        m.dcdt['D'] = '-1e6*D'
    error, repeat, _ = _run(m)
    assert isinstance(error, ODESolverError) and not repeat
    assert len(passes) == 1


def test_c17_at_most_two_passes(setting, monkeypatch):
    passes = []
    owner = rosenbrock if setting['reaction_backend'] == 'numpy' else reaction_backend
    real = owner.integrate
    monkeypatch.setattr(owner, 'integrate', lambda *a, **k: (passes.append(1), real(*a, **k))[1])
    m = _window(setting, OVERFLOW)
    assert _run(m)[0] is None
    assert len(passes) == 2


@pytest.mark.parametrize('dB, limit', [('0.0', 8), (OVERFLOW, 4096)], ids=['node', 'whole-call'])
def test_failed_repeat_keeps_negative_error_with_runtime_warnings_as_errors(setting, dB, limit):
    model = _batch(setting, negative_tol=0.0, ode_max_substeps=limit)
    model.add_species('A', 0.06, negative_policy='clip')
    model.add_species('B', 0.0, negative_policy='allow')
    model.add_species('C', 0.06, negative_policy='raise')
    model.dcdt.update(A='-1.0', B=dB, C='-1.0')

    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        with pytest.raises(NegativeConcentrationError, match="'C'"):
            model.solve(verbose=False)
    assert model.reaction_solver_stats is None


@pytest.mark.parametrize('dB, limit', [('0.0', 8), (OVERFLOW, 4096)], ids=['node', 'whole-call'])
def test_successful_repeat_commits_before_runtime_warning_is_raised(setting, dB, limit):
    model = _batch(setting, negative_tol=0.0, ode_max_substeps=limit)
    model.add_species('A', 0.06, negative_policy='clip')
    model.add_species('B', 0.0, negative_policy='allow')
    model.add_species('C', 0.3, negative_policy='raise')
    model.dcdt.update(A='-1.0', B=dB, C='-1.0')

    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        with pytest.raises(RuntimeWarning, match=r'1 node\(s\) solved again'):
            model.solve(verbose=False)
    assert model.clamp_count.total == 1
    stats = model.reaction_solver_stats
    assert stats is not None
    assert stats.calls == 1
    assert stats.last_backend == setting['reaction_backend']
    assert model.A.concentration[0, -1] == 1e-75
    assert model.C.concentration[0, -1] == pytest.approx(0.2)


def test_streaming_column_warns_after_a_failed_repeat_is_corrected(setting):
    model = Column(0.4, 0.1, 0.2, 0.1, porosity=1.0, streaming=True,
                   ode_method='batched_stiff', negative_tol=0.0, **setting)
    model.add_species('A', init_conc=[0.3, 0.06, 0.2, 0.06, 0.3], mobile=False)
    model.add_species('B', init_conc=0.0, negative_policy='allow', mobile=False)
    model.add_species('C', init_conc=[0.2, 0.06, 0.2, 0.06, 0.2],
                      negative_policy='raise', mobile=False)
    model.dcdt.update(A='-1.0', B=OVERFLOW, C='-1.0')

    before = model.get_state()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(NegativeConcentrationError, match="'C'"):
            model.step(0.1)
    assert not any('solved again' in str(w.message) for w in caught)
    after = model.get_state()
    assert after.current_time == before.current_time and after.step_index == before.step_index
    assert after.reaction_solver_stats == before.reaction_solver_stats
    for name in 'ABC':
        assert_array_equal(after.profiles[name], before.profiles[name])

    state = model.state
    state['C'] = np.full(model.N, 0.3)
    model.set_state(state)
    with pytest.warns(RuntimeWarning, match=r'5 node\(s\) solved again'):
        model.step(0.1)
    assert model.reaction_solver_stats.last_backend == setting['reaction_backend']
