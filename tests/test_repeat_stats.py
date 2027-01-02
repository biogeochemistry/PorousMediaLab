"""Per-step and cumulative statistics for solves repeated with fewer checks."""
from dataclasses import replace
import pickle
import warnings

import numpy as np
import pytest

from porousmedialab import (
    Batch, Column, MonolithicSolverError, MonolithicSolverStats, Recorder, _monolithic_checks, _ros3_numba, rosenbrock)
from porousmedialab._monolithic import MonolithicResult
from tests.test_monolithic_crossing import ENDS, _ramp, _supplied_beside_a_ramp
from tests.test_ros3_curvature import FAR_OFF, _batch
from tests.test_ros3_lost_supply import MONOD, _batch as _supply_batch


@pytest.fixture(params=['numpy', 'compiled'])
def backend(request):
    if request.param == 'compiled':
        pytest.importorskip('numba')
    return request.param


@pytest.fixture(autouse=True)
def _no_limit_for_time(monkeypatch):
    """The counts are those of the checks. A limit of the steps for TIME would add a solve."""
    monkeypatch.setattr(_monolithic_checks, 'step_limit', lambda *args: args[5])


def _pulse(backend):
    column = Column(1., .5, 100., 1., streaming=True, ode_method='batched_stiff', coupling='monolithic',
                    negative_policy='raise', non_negative_rates=False, rtol=1e-3, atol=1e-6,
                    reaction_backend=backend, ode_max_substeps=41)
    column.add_species('B', theta=1., init_conc=1e-4, mobile=False)
    column.add_species('P', theta=1., init_conc=0., mobile=False)
    column.rates['RB'] = '1e-2 * where(TIME < 0.5, 1, 0) * B / (1e-7 + B)'
    column.dcdt.update(B='1e-4 - RB', P='RB')
    return column


def _monolithic_counts(stats):
    return stats.failed_solves, stats.failed_attempts, stats.failed_accepted_steps, stats.unresolved_crossings


def test_monolithic_repeated_steps_and_rollback(backend):
    model = _pulse(backend)
    opening = model.get_state()
    with pytest.warns(RuntimeWarning, match='attempt_limit') as caught:
        first = model.step(1.)
    assert _monolithic_counts(first.monolithic_solver_stats) == (1, 41, 23, 0)
    assert (first.monolithic_solver_stats.attempts, first.monolithic_solver_stats.accepted_steps) == (66, 39)
    model.set_state(replace(opening, monolithic_solver_stats=model.monolithic_solver_stats))
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        second = model.step(1.)
    assert len(caught) == 1
    assert _monolithic_counts(second.monolithic_solver_stats) == (1, 41, 23, 0)

    assert _monolithic_counts(model.monolithic_solver_stats) == (2, 82, 46, 0)
    retry = replace(opening, monolithic_solver_stats=model.monolithic_solver_stats)
    checkpoint = pickle.loads(pickle.dumps(retry))
    restored = _pulse(backend)
    restored.set_state(checkpoint)
    with warnings.catch_warnings(), pytest.raises(RuntimeWarning, match='attempt_limit'):
        warnings.simplefilter('error', RuntimeWarning)
        restored.step(1.)
    assert restored.monolithic_solver_stats == checkpoint.monolithic_solver_stats
    assert restored.current_time == checkpoint.current_time


@pytest.mark.filterwarnings('ignore:monolithic solver')
@pytest.mark.parametrize('limit, expected', [(30, 1), (14, 2)])
def test_failed_solves_accumulate_through_middle_pass(backend, limit, expected):
    model = _supplied_beside_a_ramp(backend, *ENDS, limit)
    stats = model.step(1.).monolithic_solver_stats
    assert stats.failed_solves == expected
    assert stats.failed_attempts == limit * expected
    assert 0 < stats.failed_accepted_steps < stats.accepted_steps


def test_monolithic_underflow_keeps_only_final_crossings():
    # The first pass accepted a step that is later discarded. Only the kept solve's crossings count.
    work = MonolithicSolverStats(attempts=3, accepted_steps=1)
    error = MonolithicSolverError('underflow', reason='underflow', time=1., step_size=0.)
    error._work = work
    kept = MonolithicResult(*([None] * 8), MonolithicSolverStats(attempts=2, accepted_steps=2),
                            unresolved_crossings=1)
    passes = [(np.array([0.]), 0), (np.array([-np.inf]), 0)]

    def advance(floor, _):
        if floor is passes[0][0]:
            raise error
        return kept

    out, failed, _ = Column._solve_monolithic_passes(advance, passes)
    assert failed is error
    assert _monolithic_counts(out.stats) == (1, 3, 1, 1)
    assert (out.stats.attempts, out.stats.accepted_steps) == (5, 3)


def test_monolithic_crossing_and_recorder(monkeypatch, backend):
    pytest.importorskip('pandas')
    from porousmedialab import _monolithic_checks

    monkeypatch.setattr(_monolithic_checks, 'CROSSING_LIMIT', 0)
    model = _ramp(backend)
    opening = model.get_state()
    rec = Recorder(model)
    with pytest.warns(RuntimeWarning, match='in reverse'):
        report = model.step(1.)
    rec.append(report)
    stats = report.monolithic_solver_stats
    assert stats.unresolved_crossings > 0
    assert stats.failed_solves == 0
    table = rec.solver_stats()
    for name in ('failed_solves', 'failed_attempts', 'failed_accepted_steps', 'unresolved_crossings'):
        assert table[f'monolithic_{name}'].tolist() == [getattr(stats, name)]

    model.set_state(replace(opening, monolithic_solver_stats=model.monolithic_solver_stats))
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        second = model.step(1.).monolithic_solver_stats
    assert second.unresolved_crossings == stats.unresolved_crossings
    assert model.monolithic_solver_stats.unresolved_crossings == 2 * stats.unresolved_crossings


def test_curvature_repeat_then_clean_step_and_rollback(monkeypatch, backend):
    model = _batch(backend, FAR_OFF, streaming=True, ode_max_substeps=1)
    opening = model.state
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        first = model.step(.1).reaction_solver_stats
    assert first.last_backend == backend
    assert (first.node_attempts, first.node_accepted, first.node_repeated) == (2, 1, 1)
    model.ode_max_substeps = 4096
    second = model.step(.1).reaction_solver_stats
    assert second.node_repeated == 0 and model.reaction_solver_stats.node_repeated == 1
    checkpoint = pickle.loads(pickle.dumps(model.get_state()))
    model.set_state(opening)
    model.ode_max_substeps = 1

    def fail(_saved, report):
        assert report.reaction_solver_stats.node_repeated == 1
        raise RuntimeError('commit interrupted')

    monkeypatch.setattr(model, '_commit_stream_step', fail)
    with pytest.raises(RuntimeError, match='commit interrupted'):
        model.step(.1)
    assert model.reaction_solver_stats == checkpoint.reaction_solver_stats
    assert model.current_time == checkpoint.current_time
    model.reset()
    assert model.reaction_solver_stats is None
    model.set_state(checkpoint)
    assert model.reaction_solver_stats.node_repeated == 1


@pytest.mark.parametrize('clip, expected', [(False, 2), (True, 5)])
def test_repeat_after_lost_supply_and_clip(backend, clip, expected):
    start, dcdt = {'A': 1e-14}, {'A': 'F - R'}
    if clip:
        start, dcdt = start | {'X': .01}, dcdt | {'X': '-V'}
    model = _supply_batch(backend, start, {'R': MONOD}, dcdt, dict(F=2., V=1., K=1e-8),
                          streaming=True, negative_policy='clip', non_negative_rates=False, ode_max_substeps=4)
    with warnings.catch_warnings(record=True) as caught:
        stats = model.step(.1).reaction_solver_stats
    assert stats.last_backend == backend
    assert stats.node_repeated == expected
    assert sum('1 node(s) solved again' in str(w.message) for w in caught) == int(clip)


def test_ros3_repeat_below_attempt_limit(monkeypatch, backend):
    # Force the next proposal after the first curvature rejection to be too small to advance.
    steps = rosenbrock._Integration._steps

    def too_small(self, nodes, limit):
        self.h[nodes[self.curvature_rejects[nodes] > 0]] = 0.
        return steps(self, nodes, limit)

    monkeypatch.setattr(rosenbrock._Integration, '_steps', too_small)
    anchor = '        step = min(h, dt - t, max_step)\n'
    replacement = '        step = 0.0 if retries[3] > 0 else min(h, dt - t, max_step)\n'
    assert _ros3_numba.SOURCE.count(anchor) == 1
    monkeypatch.setattr(_ros3_numba, 'SOURCE', _ros3_numba.SOURCE.replace(anchor, replacement))
    model = _batch(backend, FAR_OFF, streaming=True, ode_max_substeps=10)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        stats = model.step(.1).reaction_solver_stats
    assert stats.last_backend == backend
    assert (stats.node_attempts, stats.node_accepted, stats.node_repeated) == (2, 1, 1)


def test_whole_call_repeat_counts_only_on_backend_that_replays(backend):
    model = Batch(.1, .1, 'batched_stiff', N=2, streaming=True, scipy_method='RK45', reaction_backend=backend)
    model.add_species('A', np.array([.3, .06]))
    model.add_species('B', 1., negative_policy='allow')
    model.constants['g'] = np.array([1., 0.])
    model.dcdt.update(A='-1.0', B='where(g > 0, sqrt(B-1), 0.0)')
    with warnings.catch_warnings(record=True) as caught:
        stats = model.step(.1).reaction_solver_stats
    assert stats.last_route == 'scipy/RK45'
    assert stats.node_repeated == (2 if backend == 'compiled' else 0)
    assert sum('2 node(s) solved again' in str(w.message) for w in caught) == int(backend == 'compiled')


@pytest.mark.parametrize('whole_call, compiled_repeats', [(False, 3), (True, 11)],
                         ids=['fallback', 'whole-call-repeat'])
def test_scipy_fallback_counts_restarts_in_discarded_passes(backend, whole_call, compiled_repeats):
    model = Batch(.1, .1, N=4, streaming=True, ode_method='batched_stiff', non_negative_rates=False,
                  scipy_method='RK45', reaction_backend=backend, ode_max_substeps=1)
    for name, value in (('X', 1.), ('Z', 1.), ('Y', .1)):
        model.add_species(name, value)
    model.add_species('Aux', 1., negative_policy='allow')
    model.constants['gate'] = np.array([1., 0., 0., 0.])
    model.rates['Chem'] = '200*X*Z - 50*Y'
    model.dcdt.update(X='1 - Chem', Z='-.5 - Chem', Y='Chem',
                      Aux='where(gate > 0, sqrt(Aux - 1), 0)')
    if whole_call:
        model.add_species('Clip', np.array([.3, .04, .3, .3]))
        model.dcdt['Clip'] = '-1'

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        stats = model.step(.1).reaction_solver_stats
    assert stats.last_route == 'scipy/RK45'
    assert stats.node_attempts == stats.node_accepted == 0
    assert (stats.jac_calls, stats.jac_node_evals) == (1, model.N)
    # Compiled repeats 3 cells before fallback. With depletion it restarts 4
    # cells in the discarded call, repeats all 4, then restarts another 3.
    assert stats.node_repeated == (compiled_repeats if backend == 'compiled' else 0)
    assert model.reaction_solver_stats.node_repeated == stats.node_repeated
    assert sum('4 node(s) solved again' in str(w.message) for w in caught) == (
        whole_call and backend == 'compiled')


def test_old_checkpoint_defaults_and_new_reaction_recorder():
    pytest.importorskip('pandas')
    model = _batch('numpy', FAR_OFF, streaming=True, ode_max_substeps=1)
    checkpoint = model.get_state()
    old_reaction = rosenbrock.ReactionSolverStats(calls=1)
    old_monolithic = MonolithicSolverStats(attempts=1)
    for stats, names in [(old_reaction, ['node_repeated']),
                         (old_monolithic, ['failed_solves', 'failed_attempts', 'failed_accepted_steps',
                                           'unresolved_crossings'])]:
        for name in names:
            object.__delattr__(stats, name)
    old = replace(checkpoint, reaction_solver_stats=old_reaction, monolithic_solver_stats=old_monolithic)
    loaded = pickle.loads(pickle.dumps(old))
    assert loaded.reaction_solver_stats.node_repeated == 0
    assert _monolithic_counts(loaded.monolithic_solver_stats) == (0, 0, 0, 0)
    model.set_state(loaded)
    rec = Recorder(model)
    rec.append(model.step(.1))
    assert rec.solver_stats()['reaction_node_repeated'].tolist() == [1]
    result = model.get_state()
    assert result.reaction_solver_stats.node_repeated == 1
    assert result.reaction_solver_stats.calls == 2
