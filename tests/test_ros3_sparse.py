"""Symbolic structure and guarded compiled ROS3 behavior."""

from dataclasses import replace
from hashlib import sha256
import os
import pickle
from random import Random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from porousmedialab import Batch, Column, NegativeConcentrationError, _ros3_numba, _ros3_sparse, reaction_ir, rosenbrock
from porousmedialab import reaction_backend as backend
from porousmedialab.desolver import ODESolverError
from tests.test_reaction_backend import _assert_bytes, _assert_engine, _vansjo, isolated_cache, native
from tests.test_reaction_lowering import model_program, workload


@pytest.mark.parametrize('name,order,factors,fill,updates', [
    ('vansjo', (12, 15, 23, 24, 28, 13, 14, 30, 31, 32, 33, 7, 35, 27, 29, 26, 34, 25,
                3, 11, 8, 9, 5, 10, 4, 16, 6, 17, 0, 1, 2, 18, 19, 20, 21, 22), 332, 31, 721),
    ('sediment', (17, 15, 16, 13, 14, 18, 2, 5, 6, 7, 9, 1, 10, 0, 3, 4, 8, 11, 12), 143, 13, 232),
    ('mls', (11, 22, 25, 26, 19, 13, 20, 24, 21, 23, 8, 14, 15, 18, 9, 17, 3, 16, 7, 6,
             0, 1, 2, 4, 5, 10, 12), 226, 10, 438),
])
def test_t1_workload_plans(name, order, factors, fill, updates):
    model = workload(name)
    plan = backend._lowering(model, model_program(model)).stage_plan
    assert plan.order == order
    assert (plan.factor_entries, plan.factor_entries - len(plan.original), plan.updates) == (factors, fill, updates)
    entries = list(reversed(plan.original))
    assert _ros3_sparse.symbolic(plan.size, entries) == plan
    Random(139).shuffle(entries)
    assert _ros3_sparse.symbolic(plan.size, entries) == plan
    assert _ros3_sparse.select(plan)


def test_t1_empty_isolated_and_tied_rows():
    empty = _ros3_sparse.symbolic(0, ())
    assert (empty.original, empty.order, empty.panels) == ((), (), ())
    assert empty.factor_entries == empty.divisions == empty.updates == 0
    assert not _ros3_sparse.select(empty)
    plan = _ros3_sparse.symbolic(5, [(2, 1), (1, 3), (3, 2)])
    assert plan.order == (0, 4, 1, 2, 3)
    assert plan.panels == (((), ()), ((), ()), ((2,), (3,)), ((3,), (3,)), ((), ()))
    assert plan.factor_entries == len(plan.original) + 1


def test_t1_plan_and_source_are_hash_seed_independent():
    # String keys give the input coordinates different iteration orders across hash seeds.
    script = '''
from hashlib import sha256
from porousmedialab import _ros3_sparse
entries = {f'{i},{(i - offset) % 20}' for i in range(20) for offset in (0, 1, 4)}
plan = _ros3_sparse.symbolic(20, (tuple(map(int, key.split(','))) for key in entries))
print(repr(plan), sha256(_ros3_sparse.source(plan).encode()).hexdigest())
'''
    results = [subprocess.check_output([sys.executable, '-c', script],
                                       env=os.environ | {'PYTHONHASHSEED': seed}) for seed in ('1', '82')]
    assert results[0] == results[1]


def _python_kernels(matrix, *, rhs=None):
    plan = _ros3_sparse.symbolic(len(matrix), zip(*np.nonzero(matrix)))
    scope = dict(np=np, jit=lambda fn: fn, parallel_jit=lambda fn: fn, prange=range, _rhs=rhs)
    scope.update({name: getattr(rosenbrock, name) for name in backend._TABLEAU})
    template = _ros3_numba.SOURCE.replace('from porousmedialab._ros3_power import _npow', '')
    exec(template + _ros3_numba.SPARSE_SOURCE + _ros3_sparse.source(plan), scope)
    original = np.empty(len(plan.original))
    lu = np.empty(plan.factor_entries)
    return scope, original, lu


def _python_solve(matrix, rhs):
    kernels, original, lu = _python_kernels(matrix)
    jacobian = np.eye(len(matrix)) - matrix
    norm, tiny = kernels['_sparse_form'](jacobian, 1., original)
    assert kernels['_sparse_factor'](original, lu, norm)
    stage = np.empty_like(rhs)
    with np.errstate(over='ignore'):
        good = kernels['_sparse_solve'](lu, original, rhs, stage, tiny)
    return good, stage


def test_t1_emitted_sparse_solve_handles_fill_without_numba():
    matrix = np.array([[4., 1., 0.], [0., 4., 1.], [1., 0., 4.]])
    good, stage = _python_solve(matrix, np.array([3., -1., 13.]))
    assert good
    assert_allclose(stage, [1., -1., 3.], rtol=0, atol=1e-14)


@pytest.mark.parametrize('size,divisions,updates,factors,selected', [
    (15, 2, 1, 21, False),
    (16, 2, 1, 21, True),
    (16, 40, 175, 112, True),   # 390 / 2600 = 0.15
    (16, 41, 175, 112, False),
    (20, 32, 50, 180, True),    # 180 / 400 = 0.45
    (20, 32, 50, 181, False),
], ids=['size-15', 'size-16', 'lu-at', 'lu-above', 'fill-at', 'fill-above'])
def test_t2_independent_selector_boundaries(size, divisions, updates, factors, selected):
    metrics = SimpleNamespace(size=size, divisions=divisions, updates=updates, factor_entries=factors)
    assert _ros3_sparse.select(metrics) is selected


def test_t2_near_dense_and_small_topologies_stay_dense():
    assert not _ros3_sparse.select(_ros3_sparse.symbolic(5, ()))
    plan = _ros3_sparse.symbolic(16, ((i, j) for i in range(16) for j in range(16) if (i, j) != (0, 15)))
    assert not _ros3_sparse.select(plan)


@pytest.mark.parametrize('extra_blocks,updates,selected', [(5, 1536, True), (6, 1537, False)])
def test_t2_update_cap(extra_blocks, updates, selected):
    size, entries = 0, []
    for block in (17, 5, 3, *(2,) * extra_blocks):
        indices = range(size, size + block)
        entries.extend((i, j) for i in indices for j in indices)
        size += block
    plan = _ros3_sparse.symbolic(size, entries)
    assert plan.updates == updates
    assert _ros3_sparse.select(plan) is selected


def test_t2_forced_dense_matches_legacy_stage_entry(native, monkeypatch):
    monkeypatch.setattr(backend, '_STAGE_LU', 'dense')
    # The legacy driver has no crossing control.
    monkeypatch.setattr(reaction_ir, '_CROSSING_CONTROL', False)
    state, ph, report = next(_vansjo(1))
    _assert_engine(report.reaction_solver_stats)

    # Restore the v4.22.0 call site and scratch layout for the same lowered model.
    legacy = _ros3_numba.SOURCE.replace(
        'original = np.empty(_SPARSE_ORIGINAL)\n    sparse_lu = np.empty(_SPARSE_FACTORS)\n    b = np.empty(size)\n    ', '')
    legacy = legacy.replace(
        '_attempt(y, p, pg, step, f, jacobian, original, sparse_lu, b,\n                         matrix, pivots, stages, counters)',
        '_stages(y, p, pg, step, f, jacobian, matrix, pivots, stages, counters)')
    # The curvature test is newer. Without the sparse scratch it solves with the dense factors.
    legacy = legacy.replace('stages, sparse_lu, matrix', 'stages, matrix, matrix')
    legacy += _ros3_numba.DENSE_ROUTE_SOURCE[_ros3_numba.DENSE_ROUTE_SOURCE.index('@jit\ndef _curvature_solve('):]
    monkeypatch.setattr(backend, '_selected_source', lambda lowering: legacy)
    expected, ref_ph, ref_report = next(_vansjo(1))
    _assert_bytes(state, expected)
    assert ph.tobytes() == ref_ph.tobytes()
    _assert_bytes(report.reaction_amounts, ref_report.reaction_amounts)
    assert report.reaction_solver_stats == ref_report.reaction_solver_stats


def _affine(jacobian, rhs, dt, *, atol=1e5, max_substeps=32):
    model = Batch(dt, dt, 'batched_stiff', N=4, streaming=True,
                  negative_policy='allow', reaction_backend='compiled',
                  rtol=1e-3, atol=atol, ode_max_substeps=max_substeps)
    names = [f'X{i}' for i in range(len(rhs))]
    for name in names:
        model.add_species(name, 0.)
    for i, row in enumerate(jacobian):
        forcing = f'B{i}'
        model.constants[forcing] = float(rhs[i])
        summands = [forcing]
        for j in np.flatnonzero(row):
            name = f'A{i}_{j}'
            model.constants[name] = float(row[j])
            summands.append(f'{name}*{names[j]}')
        model.dcdt[names[i]] = '+'.join(summands)
    return model


def _from_matrix(matrix, rhs, dt, **options):
    gh = rosenbrock._GAMMA * dt
    return _affine((np.eye(len(rhs)) - matrix) / gh, rhs / gh, dt, **options)


def _natural_order(monkeypatch):
    lower = backend._lowering

    def natural(model, program):
        result = lower(model, program)
        plan = result.stage_plan
        return replace(result, stage_plan=_ros3_sparse.symbolic(plan.size, plan.original, tuple(range(plan.size))))

    monkeypatch.setattr(backend, '_lowering', natural)


def _step(model, width=None):
    with np.errstate(all='ignore'):
        report = model.step(model.dt if width is None else width)
    _assert_engine(report.reaction_solver_stats)
    return report.reaction_solver_stats


def _compare_routes(monkeypatch, build):
    monkeypatch.setattr(backend, '_STAGE_LU', 'dense')
    dense = build()
    dense_stats = _step(dense)
    monkeypatch.setattr(backend, '_STAGE_LU', 'sparse')
    sparse = build()
    sparse_stats = _step(sparse)
    return dense.state, dense_stats, sparse.state, sparse_stats


def _assert_replay(dense, dense_stats, sparse, sparse_stats, retries):
    _assert_bytes(dense, sparse)
    assert (sparse_stats.node_attempts, sparse_stats.node_rejected) == (dense_stats.node_attempts,
                                                                      dense_stats.node_rejected)
    assert sparse_stats.lu_node_factors - sparse_stats.node_attempts == retries
    assert sparse_stats.lu_node_factors - dense_stats.lu_node_factors == retries


def _ce2(size):
    matrix = np.eye(size) - np.diag(np.full(size - 1, 9.), -1)
    matrix[:-1, -1] = 1.
    return matrix


@pytest.mark.parametrize('case', ['ce1', 'ce2-20', 'ce2-36', 'ce2-growth-only'])
def test_t3_counterexamples_replay_every_attempt(native, monkeypatch, case):
    _natural_order(monkeypatch)
    if case == 'ce1':
        matrix = np.array([[1., 1e308, 0.], [-9., 1e308, 0.], [0., 1., 1.]])
        rhs = np.ones(3)
    else:
        matrix = _ce2(36 if case == 'ce2-36' else 20)
        # Zero forcing leaves growth as the only guard that can trigger.
        rhs = np.zeros(20) if case == 'ce2-growth-only' else matrix.sum(axis=1)
    dense, ds, sparse, ss = _compare_routes(
        monkeypatch, lambda: _from_matrix(matrix, rhs, 2 / rosenbrock._GAMMA, max_substeps=1))
    _assert_replay(dense, ds, sparse, ss, ds.node_attempts)


@pytest.mark.parametrize('matrix,rhs,dt', [
    (np.array([[-2., -.5, 0.], [1., 3., 2.], [0., -1., 4.]]), [1., -2., 3.], .5),
    (np.diag([2.**-40, -2., 1e70]) + np.diag([1e-14, -1.], 1), [1e-16, 1., 1e20], 1 / rosenbrock._GAMMA),
    (np.array([[2., -1., 0.], [1., 2., 0.], [0., -1., 3.]]), [1., 2., -1.], 2.**20),
], ids=['negative-diagonal', 'ill-scaled', 'large-step'])
def test_t4_adversarial_matrices_can_remain_sparse(native, monkeypatch, matrix, rhs, dt):
    dense, _, sparse, ss = _compare_routes(monkeypatch, lambda: _from_matrix(matrix, np.array(rhs), dt))
    for name, reference in dense.items():
        error = np.abs(sparse[name] - reference) / (1e-6 + 1e-3 * np.abs(reference))
        assert np.isfinite(sparse[name]).all() and np.max(error) <= 1e-7
    assert ss.lu_node_factors == ss.node_attempts


@pytest.mark.parametrize('matrix,rhs', [
    (np.array([[0., 1., 0.], [1., 2., 0.], [0., 0., 2.]]), [1., 3., 2.]),
    (np.array([[1., 1., 0.], [1., 1. + 2.**-48, 0.], [0., 0., 2.]]), [0., 0., 0.]),
], ids=['zero', 'cancellation'])
def test_t4_unqualified_pivots_replay_even_with_zero_forcing(native, monkeypatch, matrix, rhs):
    _natural_order(monkeypatch)
    dense, ds, sparse, ss = _compare_routes(
        monkeypatch, lambda: _from_matrix(matrix, np.array(rhs), 1 / rosenbrock._GAMMA, max_substeps=1))
    _assert_replay(dense, ds, sparse, ss, ds.node_attempts)


def test_t4_recovery_requalifies_after_a_dense_retry(native, monkeypatch):
    _natural_order(monkeypatch)
    matrix = np.array([[1., 1., 0.], [1., 1. + 2.**-48, 0.], [0., 0., 2.]])
    rhs = np.array([2., 2. + 2.**-48, 2.])
    dense, ds, sparse, ss = _compare_routes(
        monkeypatch, lambda: _from_matrix(matrix, rhs, 1 / rosenbrock._GAMMA))
    _assert_replay(dense, ds, sparse, ss, retries=4)
    assert ss.node_attempts == 12 and ss.node_rejected == 4


def test_t4_overflow_rejects_then_recovers(native, monkeypatch):
    def build():
        return _affine(np.diag([-1e308, -6., -1.]), np.zeros(3), 8.)

    dense, ds, sparse, ss = _compare_routes(monkeypatch, build)
    _assert_bytes(dense, sparse)
    assert (ds.node_attempts, ds.node_rejected) == (ss.node_attempts, ss.node_rejected) == (28, 12)
    # Formation overflow occurs before either LU is counted. Subsequent finite attempts stay sparse.
    assert ss.lu_node_factors == ds.lu_node_factors == 16


def _python_attempt(kernels, original, lu, y, jacobian, rhs):
    size = len(y)
    counters = np.zeros(6, dtype=np.int64)
    stages = np.empty((5, size))
    with np.errstate(over='ignore'):
        ok = kernels['_try_sparse'](y, (), (), 1 / rosenbrock._GAMMA, rhs, jacobian,
                                    original, lu, np.empty(size), stages, counters)
    return ok, stages, counters


def test_t4_finite_entries_can_overflow_the_matrix_norm():
    matrix = np.array([[1e308, 1e308], [0., 2.]])
    kernels, original, lu = _python_kernels(matrix)

    def unexpected_factor(*args):
        pytest.fail('A non-finite row norm must stop the attempt before factorization')

    kernels['_sparse_factor'] = unexpected_factor
    ok, _, counts = _python_attempt(kernels, original, lu, np.zeros(2), np.eye(2) - matrix, np.zeros(2))
    assert np.isfinite(original).all()
    assert not ok and counts[2] == 0


@pytest.mark.parametrize('rhs', [[.5, .5, 0.], [.75, .75, 2. * 2.**-1074]],
                         ids=['zero-underflow', 'nonzero-subnormal'])
def test_t4_sparse_certificate_rejects_underflowed_products(rhs):
    a = 2.**-1074
    matrix = np.array([[1., 0., 1.], [0., 1., 0.], [a, a, 0.]])
    good, _ = _python_solve(matrix, np.array(rhs))
    assert not good


def test_t4_certificate_rejects_a_nonfinite_magnitude():
    good, stage = _python_solve(np.eye(1), np.array([1e308]))
    assert stage[0] == 1e308  # The residual is zero, but its scale overflows.
    assert not good


def test_t4_sparse_trial_overflow_stops_before_rhs():
    def unexpected_rhs(*args):
        pytest.fail('An overflowing trial must stop the attempt before the trial RHS')

    kernels, original, lu = _python_kernels(np.array([[.5]]), rhs=unexpected_rhs)
    ok, stages, counts = _python_attempt(kernels, original, lu, np.array([9e307]),
                                        np.array([[.5]]), np.array([4.5e307]))
    assert stages[0, 0] == 9e307 and np.isinf(stages[4, 0])
    assert not ok and counts[0] == 0 and counts[2] == 1


def test_t4_automatic_sparse_underflow_replays_dense_failure(native, monkeypatch):
    a = 2.**-1074
    matrix = np.eye(16)
    matrix[:5, :5] = [[0., a, a, 1., 0.], [1., 1., 0., 0., 0.], [0., 0., 1., 0., 0.],
                      [0., 0., 0., 2., 1.], [0., 0., 0., 1., 2.]]
    rhs = np.zeros(16)
    rhs[1:3] = .5
    failures = []
    for mode in ('dense', 'auto'):
        monkeypatch.setattr(backend, '_STAGE_LU', mode)
        model = _from_matrix(matrix, rhs, 1 / rosenbrock._GAMMA, max_substeps=1)
        if mode == 'auto':
            _assert_sparse_selected(model)
        with pytest.raises(ODESolverError, match='attempt_limit at node 0') as error:
            _step(model)
        failures.append(str(error.value))
    assert failures[0] == failures[1]


def test_t4_exact_zero_row_stays_sparse_when_underflow_screen_fails(native, monkeypatch):
    monkeypatch.setattr(backend, '_STAGE_LU', 'auto')
    matrix = np.eye(16)
    matrix[0, 1] = 2.**-1074
    rhs = np.zeros(16)
    rhs[2] = .5
    model = _from_matrix(matrix, rhs, 1 / rosenbrock._GAMMA, max_substeps=1)
    _assert_sparse_selected(model)
    stats = _step(model)
    assert stats.lu_node_factors == stats.node_attempts == model.N
    assert not np.any(model.state['X0'])


@pytest.mark.usefixtures('older_checks_alone')
def test_t4_large_multipliers_can_pass_certification(native, monkeypatch):
    size = 36

    def build():
        model = Batch(10., 10., 'batched_stiff', N=2, streaming=True, negative_policy='allow',
                      reaction_backend='compiled', rtol=1e-6, atol=1e-9, ode_max_substeps=20_000)
        for i in range(size):
            model.add_species(f'X{i}', 1.)
            model.dcdt[f'X{i}'] = f'-X{i}' + (f' + 1e4 * X{i-1}' if i else '')
        return model

    # The certified sparse route can complete where dense pivoting exhausts attempts.
    monkeypatch.setattr(backend, '_STAGE_LU', 'dense')
    with pytest.raises(ODESolverError, match='attempt_limit at node 0'):
        _step(build())
    monkeypatch.setattr(backend, '_STAGE_LU', 'sparse')
    model = build()
    stats = _step(model)
    assert stats.lu_node_factors == stats.node_attempts
    assert all(np.isfinite(values).all() for values in model.state.values())


def _late_fault(monkeypatch, stage):
    selected = backend._selected_source

    def faulty_source(lowering):
        template = selected(lowering)
        if 'def _sparse_solve(' not in template:
            return template
        solve = template[template.index('@jit\ndef _sparse_solve'):]
        solve = solve.replace('def _sparse_solve(', 'def _corrupted_solve(')
        solve = solve.replace('    good = True', '    x0 += 0.01\n    good = True')
        call = f'_sparse_solve(lu, original, b, k{stage}, tiny)'
        assert template.count(call) == 1
        return template.replace(call, call.replace('_sparse_solve', '_corrupted_solve')) + '\n' + solve

    monkeypatch.setattr(backend, '_selected_source', faulty_source)


@pytest.mark.parametrize('stage', [2, 3])
def test_t5_late_failure_restarts_the_whole_attempt(native, monkeypatch, stage):
    # Dense swaps the first pivot, so the two routes need not produce the same k1 or trial RHS.
    jac = np.array([[.25, .6], [-3.1, -1.2]])
    _late_fault(monkeypatch, stage)
    dense, ds, sparse, ss = _compare_routes(
        monkeypatch, lambda: _affine(jac, np.array([.7, -1.1]), 1 / rosenbrock._GAMMA, max_substeps=1))
    _assert_replay(dense, ds, sparse, ss, ds.node_attempts)
    assert ss.rhs_node_evals == ss.rhs_calls == ds.rhs_node_evals + ds.node_attempts


def test_t5_retry_does_not_latch_dense_after_rejection(native, monkeypatch):
    jac = np.array([[.25, .6], [-3.1, -1.2]])
    _late_fault(monkeypatch, 2)
    dense, ds, sparse, ss = _compare_routes(
        monkeypatch, lambda: _affine(jac, np.array([.7, -1.1]), 1 / rosenbrock._GAMMA, atol=.01))
    assert ds.node_rejected > 0
    _assert_replay(dense, ds, sparse, ss, ds.node_attempts)


def test_t5_competing_failures_preserve_order_and_checkpoint(native, monkeypatch):
    messages = []
    for mode in ('dense', 'sparse'):
        monkeypatch.setattr(backend, '_STAGE_LU', mode)
        model = _affine(np.diag([-1e308, -6., -1.]), np.zeros(3), 8., max_substeps=1)
        model.set_constants(A0_0=np.array([-1e308, -6., -1e308, -6.]))
        checkpoint = pickle.dumps(model.get_state())
        with pytest.raises(ODESolverError, match='attempt_limit at node 0') as error:
            _step(model)
        messages.append(str(error.value))
        assert pickle.dumps(model.get_state()) == checkpoint
    assert messages[0] == messages[1]


def _ring(add_species, model):
    names = [f'X{i}' for i in range(20)]
    for i, name in enumerate(names):
        add_species(name, .25 + .03 * i)
    for i, name in enumerate(names):
        model.dcdt[name] = f'K*({names[i - 1]}-{name})'
    return names


def _assert_sparse_selected(model):
    program = model_program(model)
    lowering = backend._lowering(model, program)
    numba = backend._import_numba()
    run = backend._dispatcher(numba, lowering, model.reaction_threads > 1)
    assert hasattr(sys.modules[run.__module__], '_sparse_factor')


def test_t7_sparse_ring_conserves_elements(native):
    model = Batch(1., .01, 'batched_stiff', N=4, streaming=True, negative_policy='allow',
                  reaction_backend='compiled', rtol=1e-7, atol=1e-10)
    names = _ring(model.add_species, model)
    model.constants['K'] = np.array([3., 13., 30., 80.])
    initial = sum(model.species[name]['init_conc'] for name in names)
    _assert_sparse_selected(model)
    for day in range(100):
        if day == 30:
            model.set_constants(K=np.array([7., 8., 14., 21.]))
        report = model.step(.01)
        _assert_engine(report.reaction_solver_stats)
        assert_allclose(sum(report.reaction_amounts[name] for name in names), 0., rtol=0, atol=1e-12)
        assert_allclose(sum(model.state[name] for name in names), initial, rtol=0, atol=1e-12)
    stats = model.reaction_solver_stats
    assert stats.lu_node_factors == stats.node_attempts


def test_t8_sparse_parallel_nodes_use_independent_scratch(native):
    if backend._import_numba().config.NUMBA_NUM_THREADS < 4:
        pytest.skip('Numba is limited to fewer than four threads')

    def run(threads):
        model = Batch(1., .01, 'batched_stiff', N=64, streaming=True, reaction_backend='compiled',
                      reaction_threads=threads, rtol=1e-7, atol=1e-10)
        _ring(model.add_species, model)
        model.constants['K'] = np.linspace(3., 80., model.N)
        _assert_sparse_selected(model)
        for _ in range(6):
            _step(model)
        return model.state, model.reaction_solver_stats

    state, stats = run(1)
    for _ in range(2):
        parallel, parallel_stats = run(4)
        _assert_bytes(state, parallel)
        assert stats == parallel_stats


def test_t8_sparse_step_preserves_arithmetic_order(native, monkeypatch):
    monkeypatch.setattr(backend, '_STAGE_LU', 'auto')
    model = Batch(1., .01, 'batched_stiff', N=4, streaming=True, reaction_backend='compiled',
                  rtol=1e-3, atol=1e5, ode_max_substeps=1)
    names = _ring(model.add_species, model)
    model.constants['K'] = np.array([3., 13., 30., 80.])
    _assert_sparse_selected(model)
    stats = _step(model)
    assert stats.lu_node_factors == stats.node_attempts == model.N
    values = np.asarray([model.state[name] for name in names], dtype='<f8')
    assert sha256(values.tobytes()).hexdigest() == 'de94bd07932324ed8bd86bdbcacd9c7ea8b92ccf7f311712c36887120f214fa7'


def test_t8_guard_and_emitted_code_are_part_of_dispatcher_identity(native, monkeypatch, tmp_path):
    monkeypatch.setenv('NUMBA_CACHE_DIR', str(tmp_path))
    monkeypatch.setattr(backend, '_STAGE_LU', 'sparse')
    model = _affine(-np.eye(3), np.ones(3), .25)
    lowering = backend._lowering(model, model_program(model))
    numba = backend._import_numba()
    run = backend._dispatcher(numba, lowering, False)
    original = backend._sparse_source

    def key_after(transform):
        monkeypatch.setattr(backend, '_sparse_source', lambda plan: transform(original(plan)))
        return backend._dispatcher(numba, lowering, False)

    changed_guard = key_after(lambda source: source.replace('1e-12 * magnitude', '2e-12 * magnitude'))
    changed_code = key_after(lambda source: source.replace('    norm = 0.0', '    norm = abs(0.0)'))
    assert len({run, changed_guard, changed_code}) == 3
    assert len(list(tmp_path.glob('porousmedialab/2/pml_ros3_*.py'))) == 3


def test_t9_live_constants_reuse_dispatcher_through_replay_and_rollback(
        native, isolated_cache, monkeypatch, tmp_path):
    monkeypatch.setenv('NUMBA_CACHE_DIR', str(tmp_path))
    monkeypatch.setattr(backend, '_STAGE_LU', 'sparse')
    model = _affine(np.diag([-1., -2., -3.]), np.ones(3), .25, atol=1e-5, max_substeps=4000)
    seen = []
    original = backend._dispatcher

    def capture(*args):
        run = original(*args)
        seen.append(run)
        return run

    monkeypatch.setattr(backend, '_dispatcher', capture)
    _step(model)
    modules = set(tmp_path.rglob('pml_ros3_*.py'))
    assert len(modules) == 1
    checkpoint = model.get_state()
    model.set_constants(A0_0=np.array([-1., -2., -3., -4.]))
    first = _step(model, .01)
    expected = model.state
    model.set_state(checkpoint)
    assert _step(model, .01) == first
    _assert_bytes(model.state, expected)
    model.set_state(checkpoint)
    model.ode_max_substeps = 1
    model.set_constants(A0_0=np.full(4, -1e5))
    with pytest.raises(ODESolverError, match='attempt_limit at node 0'):
        _step(model)
    assert pickle.dumps(model.get_state()) == pickle.dumps(checkpoint)
    model.ode_max_substeps = 4000
    model.set_constants(A0_0=np.array([-1., -2., -3., -4.]))
    assert _step(model, .01) == first
    _assert_bytes(model.state, expected)
    assert len(set(seen)) == len(seen[0].signatures) == 1
    assert set(tmp_path.rglob('pml_ros3_*.py')) == modules


def _column(splitting):
    model = Column(1, .25, 1, .04, ode_method='batched_stiff', reaction_backend='compiled',
                   streaming=True, splitting=splitting, negative_policy='raise', atol=1e-3)

    def add_species(name, initial):
        model.add_species(.7, name, .02, initial, 0, 'flux', 0, 'flux')

    _ring(add_species, model)
    model.constants.update(K=1., sink=0.)
    model.dcdt['X0'] += '-sink'
    return model


@pytest.mark.parametrize('splitting,calls', [('lie', 1), ('strang', 2)])
def test_t9_column_streaming_replays_and_merges_sparse_retries(native, monkeypatch, splitting, calls):
    model = _column(splitting)
    _assert_sparse_selected(model)
    _step(model)
    checkpoint = model.get_state()
    model.set_constants(sink=100.)
    with pytest.raises(NegativeConcentrationError):
        _step(model)
    assert pickle.dumps(model.get_state()) == pickle.dumps(checkpoint)
    model.set_constants(sink=0.)
    with monkeypatch.context() as dense:
        dense.setattr(backend, '_STAGE_LU', 'dense')
        ds = _step(model, .01)
        expected = model.state
    model.set_state(checkpoint)
    _late_fault(monkeypatch, 2)
    ss = _step(model, .01)
    assert ds.calls == ss.calls == calls
    _assert_replay(expected, ds, model.state, ss, ds.node_attempts)
    assert ss.rhs_node_evals == ds.rhs_node_evals + ds.node_attempts
