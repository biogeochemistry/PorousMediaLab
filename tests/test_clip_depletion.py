"""Mass created when a 'clip' species runs out inside a batched_stiff step."""

import pickle
import warnings

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from porousmedialab import Batch, Column, Recorder, reaction_backend, rosenbrock
from porousmedialab.desolver import ODESolverError

PHASES = np.linspace(0.03, 0.99, 33)
TOLERANCES = {'default': (1e-3, 1e-6), 'tight': (1e-6, 1e-10)}
STATS = ('node_attempts', 'node_accepted', 'node_rejected', 'node_positivity_rejected', 'max_node_attempts')


@pytest.fixture(params=('numpy', 'compiled'))
def backend(request):
    if request.param == 'compiled' and not reaction_backend.available():
        pytest.skip('compiled backend unavailable')
    return request.param


def _monod(backend, tolerance='default', km=1e-9, a0=0.1 * PHASES, **options):
    rtol, atol = TOLERANCES[tolerance]
    model = Batch(0.1, 0.1, 'batched_stiff', N=len(a0), rtol=rtol, atol=atol, reaction_backend=backend, **options)
    model.add_species('A', np.array(a0))
    model.add_species('P', 0.0)
    model.constants.update(k=1.0, Km=km)
    model.rates['R'] = 'k * A / (Km + A)'
    model.dcdt.update(A='-R', P='R')
    return model


def _solve(model, backend):
    model.solve(verbose=False)
    stats = model.reaction_solver_stats
    assert (stats.last_backend, stats.last_route, stats.fallback_calls) == (backend, 'ros3', 0)
    return stats


def _created(model, names):
    return sum(model.species[n]['concentration'][:, -1] - model.species[n]['concentration'][:, 0] for n in names)


@pytest.mark.parametrize('tolerance', TOLERANCES)
@pytest.mark.parametrize('km', (1e-9, 1e-6, 1e-4))
def test_c1_monod_depletion_conserves_mass(backend, tolerance, km):
    model = _monod(backend, tolerance, km)
    _solve(model, backend)
    leak = 0.1 * 1e-16 / (km + 1e-16)  # the rate reads max(A, 1e-16) after A has run out
    assert np.max(np.abs(_created(model, 'AP'))) <= 1.05 * (TOLERANCES[tolerance][1] + leak)
    assert model.reaction_solver_stats.max_node_attempts <= 300


def test_c2_buffer_mineral_depletion_conserves_mass(backend):
    m0 = 0.1 * PHASES
    model = Batch(0.1, 0.1, 'batched_stiff', N=len(m0), reaction_backend=backend)
    for name, value in (('Ca', 0.5), ('M', m0), ('S', 0.0)):
        model.add_species(name, value)
    model.constants.update(k2=1e8, K=0.5)
    model.rates.update(Rs='Ca / (Ca + 1e-9)', Rd='k2 * M * (K - Ca)')
    model.dcdt.update(Ca='-Rs + Rd', M='-Rd', S='Rs')
    _solve(model, backend)
    assert np.max(np.abs(_created(model, ('Ca', 'M', 'S')))) <= 1.05e-6
    assert model.reaction_solver_stats.max_node_attempts <= 300


@pytest.mark.parametrize('threads', (1, 2))
def test_c3_column_front_clamp_and_work(backend, threads):
    if backend == 'numpy' and threads > 1:
        pytest.skip('threads apply to the compiled backend')
    model = Column(5, 0.1, 1.0, 0.05, ode_method='batched_stiff', reaction_backend=backend, reaction_threads=threads)
    model.add_species(1.0, 'O2', 1.0, 0.0, 0.25, 'dirichlet', 0.0, 'flux')
    model.add_species(1.0, 'P', 1.0, 0.0, 0.0, 'dirichlet', 0.0, 'flux')
    model.constants.update(k=1.0, Km=1e-5)
    model.rates['R'] = 'k * O2 / (Km + O2)'
    model.dcdt.update(O2='-R', P='R')
    _solve(model, backend)
    entry = model.mass_balance()['O2']
    assert abs(np.sum(entry.reaction)) > 0.1
    assert np.sum(entry.clamp) <= 1e-5 * abs(np.sum(entry.reaction))
    assert model.reaction_solver_stats.node_attempts <= 7300  # 6096 on 4.34.0, 6926 with the guard


@pytest.mark.parametrize('tolerance, limit', (('default', 60), ('tight', 100)))
@pytest.mark.parametrize('a0', (0.55, 0.0))
def test_c4_sink_that_ignores_the_reactant_does_not_stall(backend, tolerance, limit, a0):
    rtol, atol = TOLERANCES[tolerance]
    model = Batch(2.0, 0.1, 'batched_stiff', rtol=rtol, atol=atol, reaction_backend=backend)
    model.add_species('A', a0)
    model.constants['k'] = 1.0
    model.rates['R'] = 'k'
    model.dcdt['A'] = '-R'
    _solve(model, backend)
    assert model.reaction_solver_stats.max_node_attempts <= limit
    assert model.A.concentration[0, -1] == 1e-16


def test_c5_atol_below_round_off_does_not_underflow(backend):
    model = Batch(1.0, 1.0, 'batched_stiff', atol=1e-18, reaction_backend=backend)
    model.add_species('A', 0.5)
    model.rates['R'] = 'k'
    model.constants['k'] = 1.0
    model.dcdt['A'] = '-R'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        stats = _solve(model, backend)
    assert not any(isinstance(w.message, RuntimeWarning) for w in caught)
    assert stats.max_node_attempts <= 200


def test_c6_no_crossing_is_bitwise_unchanged(backend, monkeypatch):
    on = _monod(backend, a0=np.linspace(0.11, 0.5, 8))
    _solve(on, backend)
    monkeypatch.setattr(rosenbrock, '_POSITIVITY_REJECTION', False)
    off = _monod(backend, a0=np.linspace(0.11, 0.5, 8))
    _solve(off, backend)
    assert on.reaction_solver_stats == off.reaction_solver_stats
    for name in 'AP':
        assert_array_equal(on.species[name]['concentration'], off.species[name]['concentration'])


def test_c7_backends_do_the_same_work():
    if not reaction_backend.available():
        pytest.skip('compiled backend unavailable')
    numpy, compiled = _monod('numpy'), _monod('compiled')
    _solve(numpy, 'numpy'), _solve(compiled, 'compiled')
    assert [getattr(numpy.reaction_solver_stats, n) for n in STATS] == [
        getattr(compiled.reaction_solver_stats, n) for n in STATS]
    for name in 'AP':
        np.testing.assert_allclose(numpy.species[name]['concentration'],
                                   compiled.species[name]['concentration'], rtol=1e-12, atol=0.0)


def test_c8_mixed_policies_conserve_the_partners(backend):
    model = Batch(0.1, 0.1, 'batched_stiff', reaction_backend=backend, negative_policy='raise')
    model.add_species('A', 0.06, negative_policy='clip')
    model.add_species('P', 0.0)
    model.add_species('S', 0.3, negative_policy='allow')
    model.constants.update(k=1.0, Km=1e-9)
    model.rates['R'] = 'k * A / (Km + A)'
    model.dcdt.update(A='-R', P='R', S='-R')
    _solve(model, backend)
    assert abs(model.P.concentration[0, -1] - 0.06) <= 1.1e-6
    assert abs(model.S.concentration[0, -1] - 0.24) <= 1.1e-6


# --- nodes that reach a step limit after a guard retry are solved again without the 'clip' floors ---

KMS = (1e-9, 1e-8, 1e-7, 3e-7, 1e-6, 1e-4)
SUPPLY = (.01, .03, .1, .3, .6, .9, .99)
STARTS = (.05, .01, 1e-3, 1e-4, 1e-5, 1e-6, 5e-7, 0.0, -1e-3)


def _near_zero_grid():
    return tuple(x.ravel() for x in np.meshgrid(KMS, SUPPLY, STARTS, indexing='ij'))


def _held_near_zero(backend, threads=1, *, grid=None, **options):
    km, q, a0 = _near_zero_grid() if grid is None else grid
    b = Batch(0.1, 0.1, 'batched_stiff', N=len(a0), reaction_backend=backend, reaction_threads=threads, **options)
    b.add_species('A', a0.copy(), negative_policy='clip')
    b.add_species('P', 0.0)
    b.add_species('S', 10.0)
    b.constants.update(k=1.0, Km=km, q=q)
    b.rates.update(R='k * A / (Km + A)', Q='q * S / (1e-3 + S)')
    b.dcdt.update(A='Q - R', P='R', S='-Q')
    return b


def _end_state(model):
    return np.array([model.species[n]['concentration'][:, -1] for n in 'APS'])


@pytest.mark.parametrize('threads', (1, 4))
def test_c9_a_call_that_completed_before_still_completes(backend, threads, monkeypatch):
    if backend == 'numpy' and threads > 1:
        pytest.skip('threads apply to the compiled backend')
    _check_near_zero_grid(backend, threads, 'clip', monkeypatch)


def test_c10_the_repeat_keeps_the_raise_floor(backend, monkeypatch):
    _check_near_zero_grid(backend, 1, 'raise', monkeypatch)


def _check_near_zero_grid(backend, threads, policy, monkeypatch):
    grid = _near_zero_grid()
    floor = Batch._positivity_floor
    finished = np.zeros(len(grid[0]), dtype=bool)
    legacy_states, guarded_states = [], []
    rescues = healthy = 0

    def build(selection):
        return _held_near_zero(backend, threads, grid=tuple(x[selection] for x in grid),
                               negative_policy=policy)

    for node, a0 in enumerate(grid[2]):
        selection = slice(node, node + 1)
        old = build(selection)
        with monkeypatch.context() as patch:
            # Only change the floor policy. An exhausted node must take the real failure path.
            patch.setattr(Batch, '_positivity_floor',
                          lambda self, initial, **_: floor(self, initial, clip=False))
            try:
                _solve(old, backend)
            except ODESolverError as exc:
                assert 'attempt_limit' in str(exc) or 'step_underflow' in str(exc)
                continue
        finished[node] = True
        new = build(selection)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _solve(new, backend)
        legacy = _end_state(old)[:, 0]
        state = _end_state(new)[:, 0]
        legacy_states.append(legacy)
        guarded_states.append(state)
        if any('solved again' in str(w.message) for w in caught):
            assert_array_equal(state, legacy)
            rescues += 1
        elif a0 >= 0 and state[0] > 0:
            assert state.sum() - 10.0 - a0 <= 1.05e-6
            healthy += 1

    assert rescues > 0
    assert healthy > 200

    # Exercise the unmodified driver on the whole profile of legacy-completing nodes.
    profile = build(finished)
    with pytest.warns(RuntimeWarning, match='solved again'):
        stats = _solve(profile, backend)
    state = _end_state(profile)
    # A whole-call repeat can use the legacy solution for a node that completed
    # with the depletion floor in isolation. Check each node against both paths.
    legacy_match = np.isclose(state, np.array(legacy_states).T, rtol=profile.rtol, atol=profile.atol).all(axis=0)
    guarded_match = np.isclose(state, np.array(guarded_states).T, rtol=profile.rtol, atol=profile.atol).all(axis=0)
    assert (legacy_match | guarded_match).all()
    assert stats.max_node_attempts <= 2 * profile.ode_max_substeps


def test_c11_one_warning_per_model_and_counted_work(backend):
    model = Batch(0.3, 0.1, 'batched_stiff', reaction_backend=backend, ode_max_substeps=8)
    model.add_species('A', 0.06)
    model.add_species('P', 0.0)
    model.constants.update(k=1.0, Km=1e-9)
    model.rates['R'] = 'k * A / (Km + A)'
    model.dcdt.update(A='-R', P='R')
    with pytest.warns(RuntimeWarning, match='solved again') as caught:
        stats = _solve(model, backend)
    assert sum('solved again' in str(w.message) for w in caught) == 1
    assert 8 < stats.max_node_attempts <= 16
    assert stats.max_clip_correction > 0.01  # the repeated node keeps the 4.34.0 result
    restored = pickle.loads(pickle.dumps(model))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        assert _solve(restored, backend) == stats
    assert not any('solved again' in str(w.message) for w in caught)


def test_c12_a_stop_without_clip_retries_still_raises(backend):
    model = _held_near_zero(backend, ode_max_substeps=1)
    with pytest.raises(ODESolverError, match='attempt_limit'):
        model.solve(verbose=False)
    for name in 'APS':
        assert_array_equal(model.species[name]['concentration'][:, 1:], 0.0)


def test_c12_raise_floor_can_stop_the_second_pass(backend):
    model = Batch(0.1, 0.1, 'batched_stiff', N=2, reaction_backend=backend,
                  ode_max_substeps=1, negative_tol=1e-6)
    model.add_species('A', np.array([0.06, 0.2]), negative_policy='clip')
    model.add_species('B', np.array([0.06, 0.2]), negative_policy='raise')
    model.add_species('P', 0.0)
    model.dcdt.update(A='-1', B='-1', P='2')

    with pytest.raises(ODESolverError, match='attempt_limit at node 0'):
        model.solve(verbose=False)
    assert model.reaction_solver_stats is None
    for name in 'ABP':
        assert_array_equal(model.species[name]['concentration'][:, 1:], 0.0)


def _column_with_local_supply(backend, threads, *, streaming=False):
    model = Column(0.4, 0.1, 0.1, 0.1, porosity=1.0, ode_method='batched_stiff',
                   reaction_backend=backend, reaction_threads=threads, ode_max_substeps=8,
                   streaming=streaming)
    for name, value in (('A', np.array([0.2, 0.2, 0.001, 0.2, 0.2])), ('P', 0.0), ('S', 10.0)):
        model.add_species(name, D=1e-8, init_conc=value)
    model.constants.update(k=1.0, Km=np.array([1e-5, 1e-6, 1e-9, 1e-8, 1e-7]),
                           q=np.array([0.01, 0.0325, 0.99, 0.0775, 0.1]),
                           feed=np.array([0.0, 1.0, 1.0, 1.0, 0.0]),
                           guard_input=np.array([-1.0, 1.0, 1.0, 1.0, -1.0]))
    # The inactive branches mask invalid comparisons at the end nodes.
    model.rates.update(R='k * A / (Km + A)',
                       Q='where(feed > 0, q * S / (1e-3 + S) * where(sqrt(guard_input) > 0, 1, 0), 0.0)')
    model.dcdt.update(A='Q - R', P='R', S='-Q')
    return model


@pytest.mark.parametrize('threads', (1, 4))
def test_column_repeats_only_the_node_with_near_zero_reactant(backend, threads, monkeypatch):
    if backend == 'numpy' and threads > 1:
        pytest.skip('threads apply to the compiled backend')
    before = _column_with_local_supply(backend, threads)
    with monkeypatch.context() as patch:
        patch.setattr(rosenbrock, '_POSITIVITY_REJECTION', False)
        old = _solve(before, backend)
    assert old.max_node_attempts == 1

    after = _column_with_local_supply(backend, threads)
    with pytest.warns(RuntimeWarning, match=r'attempt_limit at node 2\. 1 node\(s\) solved again'):
        stats = _solve(after, backend)
    assert stats.max_node_attempts == 9
    assert stats.node_attempts - old.node_attempts == 8
    for name in 'APS':
        assert_array_equal(after.species[name]['concentration'], before.species[name]['concentration'])

    streamed = _column_with_local_supply(backend, threads, streaming=True)
    recorder = Recorder(streamed)
    with pytest.warns(RuntimeWarning, match='attempt_limit at node 2'):
        recorder.append(streamed.step(0.1))
    frame = pickle.loads(pickle.dumps(recorder)).solver_stats()
    assert int(frame['reaction_node_attempts'].sum()) == stats.node_attempts
    assert int(frame['reaction_max_node_attempts'].max()) == stats.max_node_attempts
    assert frame['reaction_last_backend'].iloc[-1] == backend
    assert 'reaction_repeated' not in frame


def _implicit_ph_depletion(backend):
    model = Batch(0.05, 0.05, N=4, ode_method='batched_stiff', ph_coupling='implicit',
                  reaction_backend=backend, ode_max_substeps=20)
    model.add_species('A', np.array([1.0, 1.1, 1.2, 1.3]))
    model.add_species('Bg', np.linspace(0.05, 0.2, 4), allow_negative=True)
    model.add_species('O2', np.array([0.3, 0.05, 1e-3, 1e-4]))
    model.add_species('S', 0.0)
    model.add_acid(('HA', 'An'), 7.0, total='A')
    model.add_background_charge('Bg')
    model.constants.update(V=1.0, Km=1e-7)
    model.rates['R'] = 'V * O2 / (Km + O2) * (1.0 + 0.05 * pH)'
    model.dcdt.update(A='0.01 * R', O2='-R', S='R')
    return model


def test_repeated_node_recomputes_implicit_ph(backend, monkeypatch):
    before = _implicit_ph_depletion(backend)
    with monkeypatch.context() as patch:
        patch.setattr(rosenbrock, '_POSITIVITY_REJECTION', False)
        _solve(before, backend)
    after = _implicit_ph_depletion(backend)
    with pytest.warns(RuntimeWarning, match=r'attempt_limit at node 1\..*solved again'):
        stats = _solve(after, backend)
    assert stats.max_node_attempts > after.ode_max_substeps
    for name in ('A', 'O2', 'S', 'pH'):
        assert_array_equal(after.species[name]['concentration'][1], before.species[name]['concentration'][1])
