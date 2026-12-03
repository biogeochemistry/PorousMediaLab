"""Accuracy, adaptivity and public lifecycle of the batched stiff solver."""

from dataclasses import FrozenInstanceError, asdict
import hashlib
import json
import os
import pickle
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import null_space

from benchmarks.benchmark_batched_reactions import THREADS, accuracy_metrics, build_case, passes_accuracy
from porousmedialab import desolver, reaction_ir, rosenbrock, saver
from porousmedialab.batch import Batch
from porousmedialab.column import Column


def _program(dcdt, constants, size, signed=()):
    return reaction_ir.compile_reactions(
        dcdt, {}, constants, {}, dcdt, N=size, allow_negative=signed)


def _integrate(program, initial, dt, constants, rtol=1e-3, atol=1e-6):
    return rosenbrock.integrate(
        program, initial, dt, constants, rtol=rtol, atol=atol, max_attempts=4096)


def _model_program(model):
    return reaction_ir.compile_reactions(
        model.species, model.functions, model.constants, model.rates, model.dcdt,
        N=model.N, non_negative_rates=model.non_negative_rates,
        allow_negative=model._allow_negative_species())


def test_t8_fixed_step_order():
    program = _program({'A': '-5*A**2'}, {}, 1)
    errors = []
    for steps in (4, 8, 16, 32):
        y = np.ones((1, 1))
        for _ in range(steps):
            y, work = _integrate(program, y, 0.1 / steps, {}, rtol=1.)
            assert work.node_attempts == work.lu_node_factors == 1
        errors.append(abs(y[0, 0] - 2 / 3))
    ratios = np.array(errors[:-1]) / errors[1:]
    assert ((7.6 <= ratios) & (ratios <= 8.4)).all()


def test_t8_linear_stiffness_and_one_factorization_per_attempt(monkeypatch):
    constants = {'k': np.array([0, 10, 1e4, 1e6])}
    program = _program(dict(A='-k*A', B='k*A'), constants, 4)
    state = np.array([[1., 1., 1., 1.], [0., 0., 0., 0.]])
    getrf, getrs = rosenbrock.dgetrf, rosenbrock.dgetrs
    calls = {'getrf': 0, 'getrs': 0}

    def factor(*args, **kwargs):
        calls['getrf'] += 1
        return getrf(*args, **kwargs)

    def solve(*args, **kwargs):
        calls['getrs'] += 1
        return getrs(*args, **kwargs)

    monkeypatch.setattr(rosenbrock, 'dgetrf', factor)
    monkeypatch.setattr(rosenbrock, 'dgetrs', solve)
    result, work = _integrate(program, state, 0.01, constants, 1e-7, 1e-10)
    expected = np.exp(-constants['k'] * 0.01)
    assert_allclose(result, [expected, 1. - expected], rtol=2e-6, atol=5e-9)
    assert_allclose(result.sum(axis=0), state.sum(axis=0), rtol=0, atol=2e-13)
    assert calls['getrf'] == work.lu_node_factors == work.node_attempts
    assert calls['getrs'] == 3 * work.node_attempts


def _robertson_reference(initial, constants, dt):
    def rhs(t, y, k1):
        a, b, c = np.clip(y, 1e-16, 1e16)
        r1 = k1*a
        r2 = constants['k2']*b*b
        r3 = constants['k3']*b*c
        return [-r1 + r3, r1 - r2 - r3, r2]

    values = []
    for y, k1 in zip(initial.T, constants['k1']):
        solution = solve_ivp(rhs, (0, dt), y, args=(k1,), method='BDF',
                             rtol=1e-11, atol=1e-14)
        assert solution.success, solution.message
        values.append(solution.y[:, -1])
    return np.array(values).T


def test_t9_robertson_stiffness_and_conservation():
    constants = {'k1': np.geomspace(1, 1e6, 8), 'k2': 3e7, 'k3': 1e4}
    dcdt = dict(A='-k1*A+k3*B*C', B='k1*A-k2*B*B-k3*B*C', C='k2*B*B')
    program = _program(dcdt, constants, 8)
    initial = np.zeros((3, 8))
    initial[0] = np.linspace(0.5, 1, 8)
    reference = _robertson_reference(initial, constants, 0.01)
    errors = []
    tolerances = [(1e-3, 1e-6, 2e-5), (1e-5, 1e-8, 1e-7), (1e-7, 1e-10, 3e-9)]
    for rtol, atol, bound in tolerances:
        result, work = _integrate(program, initial, 0.01, constants, rtol, atol)
        errors.append(np.abs(result - reference).max())
        assert errors[-1] <= bound
        counts = []
        for node, k1 in enumerate(constants['k1']):
            local = constants | {'k1': float(k1)}
            single = _program(dcdt, local, 1)
            endpoint, solo = _integrate(single, initial[:, node:node + 1], 0.01, local, rtol, atol)
            counts.append(solo.node_accepted)
            assert_allclose(result[:, node:node + 1], endpoint, rtol=0, atol=3e-15)
        assert max(counts) > min(counts)
        assert work.node_accepted == sum(counts)
        assert_allclose(result.sum(axis=0), initial[0], rtol=0, atol=3e-13)
    assert errors[0] > errors[1] > errors[2]


def test_t9_inert_species_do_not_dilute_the_controlling_error():
    reactive = {'A': '-20*A'}
    expanded = reactive | {f'Inert{i}': '0' for i in range(16)}
    solo, solo_work = _integrate(_program(reactive, {}, 1), np.ones((1, 1)), 0.1, {})
    mixed, mixed_work = _integrate(_program(expanded, {}, 1), np.ones((17, 1)), 0.1, {})
    assert mixed_work.node_rejected == solo_work.node_rejected
    assert mixed_work.node_attempts == solo_work.node_attempts
    assert_array_equal(mixed[0], solo[0])
    assert_array_equal(mixed[1:], 1.)


def _column(size, *, dt=0.01, steps=1, **kwargs):
    return Column(size - 1, 1, steps * dt, dt, **kwargs)


def _species(model, name, initial, *, diffusion=0, theta=1, transport=False):
    model.add_species(theta, name, diffusion, initial, 0, 'flux', 0, 'flux',
                      int_transport=transport)


def test_t10_singular_factor_retries_only_the_affected_node(monkeypatch):
    constants = {'k': np.array([0., 1., 2., 3.])}
    p = _program({'A': '-k*A'}, constants, 4)
    initial = np.ones((1, 4))
    original = rosenbrock.dgetrf
    index = 0

    def singular(matrix):
        nonlocal index
        index += 1
        lu, piv, info = original(matrix)
        return lu, piv, 1 if index == 3 else info

    monkeypatch.setattr(rosenbrock, 'dgetrf', singular)
    result, work = _integrate(p, initial, 0.01, constants, 1e-5, 1e-8)
    assert (work.node_attempts, work.node_accepted, work.node_rejected) == (6, 5, 1)
    assert work.jac_node_evals == 5
    assert_allclose(result[0], np.exp(-constants['k']*0.01), rtol=1e-7)


def test_t10_nonfinite_trial_and_sparse_retry():
    # The first stage crosses the square root domain in one node at h=dt.
    constants = {'s': np.array([1., 0.])}
    dcdt = {'A': 's*(0.1-sqrt(A))'}
    initial = np.array([[0.5, 2.]])
    p = _program(dcdt, constants, 2, signed=('A',))
    result, work = _integrate(p, initial, 10., constants)
    local = {'s': 1.}
    single = _program(dcdt, local, 1, signed=('A',))
    endpoint, solo = _integrate(single, initial[:, :1], 10., local)
    assert solo.node_rejected > 0
    assert work.node_rejected == solo.node_rejected
    assert work.node_attempts == solo.node_attempts + 1
    assert work.node_accepted == solo.node_accepted + 1
    assert_array_equal(result, [[endpoint[0, 0], 2.]])


@pytest.mark.parametrize('initial, reason', [(1., 'attempt_limit'), (np.nan, 'nonfinite_initial_state')])
def test_t10_failure_leaves_history_and_profiles_intact(initial, reason):
    model = _column(4, ode_method='batched_stiff', ode_max_substeps=1)
    _species(model, 'A', [1., initial, 1., 1.])
    _species(model, 'B', 1.)
    model.constants['k'] = np.array([0., 1e6, 0., 0.])
    model.dcdt.update(A='-k*A', B='k*A')
    model.pre_run_methods()
    snapshot = {name: (model.species[name]['concentration'].tobytes(),
                       model.profiles[name].tobytes()) for name in model.species}
    with pytest.raises(desolver.ODESolverError, match=rf'{reason} at node 1, t=0, h=.+, dt=0.01'):
        model.reactions_integrate_batched(1)
    for name in snapshot:
        assert snapshot[name] == (model.species[name]['concentration'].tobytes(),
                                  model.profiles[name].tobytes())
    assert model.reaction_solver_stats is None


def test_t10_exhausted_raw_state_is_projected_only_at_commit(monkeypatch):
    dt = 0.01
    model = Batch(dt, dt, 'batched_stiff')
    initial = 1e-8
    model.add_species('A', initial)
    model.add_species('B', 1.)
    model.dcdt.update(A='-1', B='1')
    projected = model._clip_reaction_concentrations
    raw = []

    def record(names, values):
        raw.append(values.copy())
        return projected(names, values)

    real_factor = rosenbrock.dgetrf
    fail_once = True

    def first_rejection(matrix):
        nonlocal fail_once
        lu, piv, info = real_factor(matrix)
        if fail_once:
            fail_once = False
            return lu, piv, 1
        return lu, piv, info

    monkeypatch.setattr(model, '_clip_reaction_concentrations', record)
    monkeypatch.setattr(rosenbrock, 'dgetrf', first_rejection)
    model.solve(verbose=False)
    endpoint, = raw
    assert_allclose(endpoint[:2, 0], [initial - dt, 1.01], rtol=0, atol=2e-15)
    assert_allclose(endpoint[:2, 0].sum(), initial + 1, rtol=0, atol=2e-15)
    assert model.A.concentration[0, -1] == 1e-16
    stats = model.reaction_solver_stats
    assert stats.clipped_entries == 1
    assert_allclose(stats.max_clip_correction, dt - initial + 1e-16, rtol=0, atol=2e-15)


def test_t10_replenishment_from_exact_floor_uses_the_interior_tangent():
    model = Batch(0.002, 0.001, 'batched_stiff')
    model.add_species('A', 1e-16)
    model.dcdt['A'] = '1e5 - 1e7*A'
    model.solve(verbose=False)
    assert_allclose(model.A.concentration[0, 1:], 0.01, rtol=5e-4)
    assert model.reaction_solver_stats.max_node_attempts < 30


def test_t11_batch_integrates_signed_time_and_henry_mass():
    model = Batch(0.2, 0.1, 'batched_stiff', tstart=-0.2, rtol=1e-8, atol=1e-11)
    model.add_species('A', 2)
    model.add_species('aq', 1.)
    model.add_species('gas', 0.2)
    model.henry_equilibrium('aq', 'gas', 0.83, gas_water_ratio=0.5)
    model.dcdt['A'] = 'TIME'
    model.solve(verbose=False)
    assert_allclose(model.A.concentration[0], 2 + (model.time**2 - 0.04)/2,
                    rtol=0, atol=2e-12)
    aq, gas = model.aq.concentration[0], model.gas.concentration[0]
    assert_allclose(aq + 0.5 * gas, 1.1, rtol=0, atol=2e-12)
    assert_allclose(aq[1:], 0.83 * gas[1:], rtol=0, atol=2e-12)


def _reactive_column(method, splitting):
    model = _column(4, dt=0.02, steps=2, ode_method=method, splitting=splitting,
                    rtol=1e-8, atol=1e-11)
    for name, initial in [('HAc', 0.05), ('Ac', 0.05), ('aq', 1.), ('gas', 0.2)]:
        _species(model, name, initial, diffusion=0.01, transport=True)
    _species(model, 'Na', 0.05)
    model.add_acid(['HAc', 'Ac'], pKa=[4.76], charge=0)
    model.add_ion('Na', charge=1)
    model.henry_equilibrium('aq', 'gas', 0.83)
    model.dcdt.update(HAc='0.02*aq', aq='-0.1*aq')
    return model


@pytest.mark.parametrize('splitting, sequence', [('lie', 'THPRHP'), ('strang', 'RPTHPRHP')])
def test_t11_splitting_order_and_composition(splitting, sequence, monkeypatch):
    model = _reactive_column('batched_stiff', splitting)
    reference = _reactive_column('scipy', splitting)
    reference.rtol, reference.atol = 1e-11, 1e-14
    reference.solve(verbose=False)
    events = []
    reaction_widths = []

    def track(method, event):
        original = getattr(model, method)

        def wrapped(i):
            if i == 1:
                events.append(event)
                if event == 'R':
                    reaction_widths.append(model.dt)
            return original(i)
        monkeypatch.setattr(model, method, wrapped)

    track('transport_integrate', 'T')
    track('henry_equilibrium_integrate', 'H')
    track('acid_base_equilibrium_solve', 'P')
    track('reactions_integrate_batched', 'R')
    model.solve(verbose=False)
    assert ''.join(events) == sequence
    assert reaction_widths == ([0.02] if splitting == 'lie' else [0.01, 0.01])
    for name in model.species:
        assert_allclose(model.species[name]['concentration'],
                        reference.species[name]['concentration'], rtol=2e-6, atol=2e-8)


@pytest.mark.parametrize('bad', [False, np.bool_(True), 0, -1, 1.5, np.inf, np.timedelta64(1, 'D')])
def test_t12_rejects_nonpositive_or_noninteger_step_limits(bad):
    with pytest.raises(ValueError, match='ode_max_substeps must be a positive integer'):
        Batch(1, 1, 'batched_stiff', ode_max_substeps=bad)


def test_t12_constructor_defaults_stats_reset_and_cache():
    assert Batch(1, 1).ode_method == _column(2).ode_method == 'scipy'
    model = _column(4, steps=2, splitting='strang', ode_max_substeps=np.int64(8))
    model.ode_method = 'batched_stiff'
    _species(model, 'A', 1.)
    model.rates['r'] = '-0.1*A'
    model.dcdt['A'] = 'r'
    assert type(model.ode_max_substeps) is int and model.ode_max_substeps == 8
    assert model.reaction_solver_stats is None
    model.integrate_one_timestep(1)
    first = model.reaction_solver_stats
    assert first.calls == 2 and first.node_accepted == 2 * model.N
    with pytest.raises(FrozenInstanceError):
        first.calls = 0
    with pytest.raises(AttributeError):
        model.reaction_solver_stats = None
    program = model._batched_program()[1]
    model.rtol, model.atol, model.ode_max_substeps = 1e-5, 1e-8, 16
    model.integrate_one_timestep(2)
    after = model.reaction_solver_stats
    assert after.calls == 4 and after.node_accepted == 4 * model.N
    assert after.max_node_attempts == 1
    assert model._batched_program()[1] is program
    model.ode_method = 'scipy'
    assert model.reaction_solver_stats is None
    model.ode_method = 'batched_stiff'
    model.reset()
    assert model.reaction_solver_stats is None
    model.non_negative_rates = False
    assert 'batched_stiff' not in model.dynamic_functions
    model.solve(verbose=False)
    assert model._batched_program()[1] is not program
    assert np.all(model.A.concentration[:, -1] < 1)


@pytest.mark.parametrize('fallback', [False, True])
def test_t12_pickle_rate_reconstruction_and_hdf5(fallback, tmp_path):
    model = Batch(0.2, 0.1, 'batched_stiff', ode_max_substeps=32, non_negative_rates=False)
    model.add_species('A', 2.)
    model.constants['k'] = 1.
    model.rates['r'] = 'k*TIME' if not fallback else 'np.maximum(k*TIME, 0)'
    model.dcdt['A'] = '-r'
    model = pickle.loads(pickle.dumps(model))
    assert model.ode_max_substeps == 32
    # Simulate an older pickle without either new instance-level attribute.
    del model._ode_max_substeps
    model = pickle.loads(pickle.dumps(model))
    assert model.ode_max_substeps == 4096 and model.reaction_solver_stats is None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', desolver.ReactionFallbackWarning)
        model.solve(verbose=False)
    assert sum(w.category is desolver.ReactionFallbackWarning for w in caught) == int(fallback)
    assert model.reaction_solver_stats.fallback_calls == (2 if fallback else 0)
    model.constants['k'] = 3.
    model.reconstruct_rates()
    expected_rate = (3. * model.time)[None, :]
    assert_array_equal(model.estimated_rates['r'], expected_rate)
    expected_change = np.diff(model.A.concentration, axis=1) / model.dt
    assert_array_equal(model.A.rates, expected_change)
    path = tmp_path / 'results.h5'
    model.save_results_in_hdf5(path)
    data = saver.load_dict_from_hdf5(path)
    assert_array_equal(data['estimated_rates']['r'], expected_rate)
    assert_array_equal(data['concentrations']['A'], model.A.concentration)


@pytest.mark.parametrize('method', ['rk4', 'butcher5'])
def test_t12_explicit_solver_is_picklable_after_switching_from_batched_stiff(method):
    model = Batch(0.1, 0.1, 'batched_stiff')
    model.add_species('A', 1.)
    model.dcdt['A'] = '-A'
    model.solve(verbose=False)
    model.ode_method = method
    model.solve(verbose=False)
    restored = pickle.loads(pickle.dumps(model))
    assert restored.ode_method == method
    assert_array_equal(restored.A.concentration, model.A.concentration)


def _determinism_payload():
    result = {}
    for case, steps in [('sediment', 3), ('vansjo', 2)]:
        model = build_case(case, steps, 'batched_stiff')
        model.solve(verbose=False)
        model.reconstruct_rates()
        digest = hashlib.sha256()
        for name in model.species:
            digest.update(model.species[name]['concentration'].tobytes())
        for rate in model.estimated_rates.values():
            digest.update(rate.tobytes())
        digest.update(pickle.dumps(asdict(model.reaction_solver_stats)))
        result[case] = digest.hexdigest()
    return json.dumps(result, sort_keys=True)


def test_t13_hash_seed_invariance_of_stored_results_rates_and_stats():
    path = Path(__file__).resolve()
    test_file = repr(str(path))
    command = ('import runpy; print(runpy.run_path(' + test_file
               + ')["_determinism_payload"]())')
    env = os.environ | dict.fromkeys(THREADS, '1')
    results = [
        subprocess.check_output([sys.executable, '-c', command],
                                cwd=path.parents[1], env=env | {'PYTHONHASHSEED': seed})
        for seed in ('11', '11', '97')
    ]
    assert results[0] == results[1] == results[2]


@pytest.mark.parametrize('case', ['sediment', 'vansjo'])
def test_t13_subset_matches_the_same_nodes_in_a_full_batch(case):
    model = build_case(case, 1, 'batched_stiff')
    model.pre_run_methods()
    initial = np.array([model.profiles[name] for name in model.species])
    p = _model_program(model)
    full, _ = _integrate(p, initial, model.dt, model.constants)
    nodes = np.array([0, 1, model.N // 2, model.N - 1])
    constants = {
        name: value[nodes] if isinstance(value, np.ndarray) and value.shape == (model.N,) else value
        for name, value in model.constants.items()
    }
    subset_program = reaction_ir.compile_reactions(
        model.species, model.functions, constants, model.rates, model.dcdt, N=len(nodes),
        non_negative_rates=model.non_negative_rates, allow_negative=model._allow_negative_species())
    subset, _ = _integrate(subset_program, initial[:, nodes], model.dt, constants)
    assert_allclose(full[:, nodes], subset, rtol=1e-12, atol=2e-18)


def _stoichiometry(model):
    rates = tuple(model.rates)
    basis = dict(zip(rates, np.eye(len(rates))))
    # The benchmark fixtures are a trusted set of expressions linear in the rates.
    code = [compile(str(model.dcdt[name]), '<fixture dcdt>', 'eval') for name in model.species]
    scope = {'__builtins__': {}}
    matrix = np.array([
        np.broadcast_to(eval(expr, scope, model.constants | basis), (len(rates),))
        for expr in code
    ])
    combination = np.linspace(-1, 1, len(rates))
    values = model.constants | dict(zip(rates, combination))
    assert_allclose(matrix @ combination, [eval(expr, scope, values) for expr in code],
                    rtol=1e-13, atol=1e-13)
    return matrix


@pytest.mark.slow
@pytest.mark.parametrize('case,steps', [('sediment', 10), ('vansjo', 3)])
def test_t14_fixture_history_accuracy_and_raw_invariants(case, steps, monkeypatch):
    model = build_case(case, steps, 'batched_stiff')
    raw_states = []
    integrate = rosenbrock.integrate

    def capture(program, initial, dt, constants, **kwargs):
        result, work = integrate(program, initial, dt, constants, **kwargs)
        if not raw_states:
            raw_states.extend((initial.copy(), result.copy()))
        return result, work

    monkeypatch.setattr(rosenbrock, 'integrate', capture)
    model.solve(verbose=False)
    bdf, lsoda = [build_case(case, steps, method) for method in ('BDF', 'LSODA')]
    for reference in (bdf, lsoda):
        reference.rtol, reference.atol = 1e-9, 1e-12
        reference.solve(verbose=False)
    crosscheck = accuracy_metrics(lsoda, bdf)
    accuracy = accuracy_metrics(model, bdf)
    assert crosscheck['max'] <= 0.02, crosscheck
    assert passes_accuracy(case, accuracy), accuracy
    stats = model.reaction_solver_stats
    assert stats.last_route == 'ros3' and stats.fallback_calls == 0
    weights = null_space(_stoichiometry(model).T)
    initial, raw = raw_states
    drift = np.abs(weights.T @ (raw - initial)) / (1 + np.abs(weights.T) @ np.abs(initial))
    print(case, 'accuracy', accuracy, 'references', crosscheck, 'raw drift', drift.max())
    assert weights.shape[1] > 0 and drift.max() <= 2e-11


def test_t13_active_nodes_are_evaluated_in_original_order(monkeypatch):
    model = build_case('sediment', 2, 'batched_stiff')
    real_rhs, real_jac = reaction_ir.ReactionProgram.rhs, reaction_ir.ReactionProgram.rhs_jac
    gathered = []

    def rhs(self, y, constants, nodes):
        assert np.all(np.diff(nodes) > 0)
        gathered.append(len(nodes))
        return real_rhs(self, y, constants, nodes)

    def rhs_jac(self, y, constants, nodes):
        assert np.all(np.diff(nodes) > 0)
        return real_jac(self, y, constants, nodes)

    monkeypatch.setattr(reaction_ir.ReactionProgram, 'rhs', rhs)
    monkeypatch.setattr(reaction_ir.ReactionProgram, 'rhs_jac', rhs_jac)
    model.solve(verbose=False)
    assert min(gathered) < model.N
