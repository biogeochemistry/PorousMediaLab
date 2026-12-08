"""Validated, atomic runtime forcing across the reaction routes."""
from collections import UserDict
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from unittest.mock import patch
import warnings

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from porousmedialab import desolver, reaction_ir
from porousmedialab.batch import Batch
from porousmedialab.column import Column
from tests.test_batch_cells import METHODS, assert_relative_error, assert_trajectories_equal


def simple_reactor(method='scipy', kind=Batch, *, N=3, tend=0.24, initial=None):
    if kind is Column:
        lab = Column(1.0, 0.1, tend, 0.02, ode_method=method)
        lab.add_species(1, 'X', 0.01, np.linspace(1, 2, lab.N), 0, 'flux', 0, 'flux')
    else:
        lab = Batch(tend, 0.02, method, N=N)
        lab.add_species('X', np.linspace(1, 2, N) if initial is None else initial)
    lab.constants.update(k=1.5, T=20, DayFrac=0.6)
    lab.rates['loss'] = 'k * 1.07**(T - 20) * DayFrac * X'
    lab.dcdt['X'] = '-loss'
    return lab


def advance(lab, first, last):
    for i in range(first, last + 1):
        lab.integrate_one_timestep(i)


def test_set_constants_call_forms():
    batch = simple_reactor()
    assert batch.set_constants() is None
    assert batch.set_constants(UserDict(k=2)) is None
    assert batch.constants['k'] == 2.0
    batch.set_constants(T=30)
    assert batch.constants['T'] == 30.0
    batch.set_constants({'k': 3}, T=25)
    assert batch.constants['k'] == 3.0 and batch.constants['T'] == 25.0
    with pytest.raises(TypeError, match='mapping'):
        batch.set_constants([('k', 4)])
    with pytest.raises(TypeError, match=r"multiple values for \['k'\]"):
        batch.set_constants({'k': 4}, k=5)


BAD_VALUES = [
    [1, 2, 3, 4], [1], [[1], [2], [3]],
    np.nan, np.inf, -np.inf, [1, np.nan, 3], [1, np.inf, 3], [1, -np.inf, 3],
    True, np.bool_(True), [True, False, True], 1j, '1', b'1', None,
    np.array([1, 2, 3], dtype=object), np.timedelta64(1), np.datetime64('2026-12-03'),
    10**30, [[1], [2, 3]],
]


@pytest.mark.parametrize('bad', BAD_VALUES)
def test_invalid_value_keeps_existing_bindings_and_values(bad):
    batch = simple_reactor()
    batch.set_constants(k=[1, 2, 3])
    owned = batch.constants['k']
    old_t = batch.constants['T']
    with pytest.raises(ValueError, match=r"constant 'T'.*N=3"):
        batch.set_constants(k=[4, 5, 6], T=bad)
    assert batch.constants['k'] is owned
    assert_array_equal(owned, [1, 2, 3])
    assert batch.constants['T'] is old_t


@pytest.mark.parametrize('target', ['2 * k', lambda: 10, True, 1j, [1, 2, 3], np.ones((3, 1))])
def test_nonnumeric_target_rolls_back_other_updates(target):
    batch = simple_reactor()
    batch.constants['T'] = target
    k = batch.constants['k']
    with pytest.raises(ValueError, match=r"constant 'T' holds"):
        batch.set_constants(k=4, T=10)
    assert batch.constants['k'] is k
    assert batch.constants['T'] is target


def test_unknown_keys_are_all_reported_in_order():
    batch = simple_reactor()
    k = batch.constants['k']
    with pytest.raises(KeyError, match=r"\['alpha', 'zeta'\]"):
        batch.set_constants(k=2, zeta=1, alpha=2)
    assert batch.constants['k'] is k


def check_step_update(live, ref):
    live.integrate_one_timestep(1)
    compiled = live.dynamic_functions.copy()
    advance(live, 2, 9)
    live.set_constants(k=0.9, T=np.linspace(2, 25, live.N))
    advance(live, 10, live.time.size - 1)

    advance(ref, 1, 9)
    ref.constants.update(k=0.9, T=np.linspace(2, 25, ref.N))
    ref._drop_compiled()
    ref.create_dynamic_functions()
    advance(ref, 10, ref.time.size - 1)
    assert_trajectories_equal(live, ref)
    assert live.dynamic_functions.keys() == compiled.keys()
    for name, value in compiled.items():
        assert live.dynamic_functions[name] is value, name


@pytest.mark.parametrize('kind', [Batch, Column])
@pytest.mark.parametrize('method', METHODS)
def test_step_updates_match_recompile_with_no_new_generators(method, kind):
    live, ref = simple_reactor(method, kind), simple_reactor(method, kind)
    owners = ((desolver, 'create_ode_function'), (desolver, '_create_vectorized_ode_function'),
              (desolver, 'create_vectorized_ode_function'), (reaction_ir, 'compile_reactions'))
    matrices = {key: live.X[key] for key in ('AL', 'AR', 'AL_lu') if key in live.X}

    with patch_generators(owners) as spies:
        # Only the live run's step 1 and the reference run's two compilations
        # can call the generators.
        check_step_update(live, ref)
        sequential, private, vectorized, batched = [spy.call_count for spy in spies]
    assert sequential == 3 * (method == 'scipy_sequential')
    assert private == vectorized == 3 * (method == 'scipy')
    assert batched == 3 * (method == 'batched_stiff')
    for key, matrix in matrices.items():
        assert live.X[key] is matrix


@contextmanager
def patch_generators(owners):
    with ExitStack() as stack:
        yield [stack.enter_context(patch.object(owner, name, wraps=getattr(owner, name)))
               for owner, name in owners]


def test_numeric_updates_reuse_batched_fallback_code():
    lab = simple_reactor('batched_stiff', tend=0.04)
    lab.rates['loss'] = 'np.maximum(k * T * X, 0)'
    with pytest.warns(desolver.ReactionFallbackWarning):
        lab.integrate_one_timestep(1)
    cached = lab.dynamic_functions['batched_stiff_fallback']
    next_initial = lab.profiles['X'].copy()
    lab.set_constants(k=0, T=[10, 15, 20])
    with patch.object(desolver, '_create_vectorized_ode_function',
                      wraps=desolver._create_vectorized_ode_function) as generator:
        lab.integrate_one_timestep(2)
    generator.assert_not_called()
    assert lab.dynamic_functions['batched_stiff_fallback'] is cached
    assert_array_equal(lab.profiles['X'], next_initial)
    assert lab.reaction_solver_stats.fallback_calls == 2


def test_array_storage_copies_then_reuses_the_owned_buffer():
    batch = simple_reactor()
    caller = np.arange(6)[::2]
    batch.set_constants(k=caller)
    owned = batch.constants['k']
    assert owned is batch._constant_arrays['k']
    assert owned.dtype == np.float64 and owned.flags.c_contiguous
    caller[:] = 99
    assert_array_equal(owned, [0, 2, 4])
    batch.set_constants(k=[5, 6, 7])
    assert batch.constants['k'] is owned
    assert_array_equal(owned, [5, 6, 7])

    batch.set_constants(k=8)
    assert type(batch.constants['k']) is float
    assert 'k' not in batch._constant_arrays
    assert_array_equal(owned, [5, 6, 7])
    single = simple_reactor(N=1)
    single.constants['k'] = np.inf
    single.set_constants(k=[2])
    assert_array_equal(single.constants['k'], [2])


def test_simultaneous_updates_read_the_original_owned_arrays():
    batch = simple_reactor()
    batch.set_constants(k=[1, 2, 3], T=[4, 5, 6])
    k, temperature = batch.constants['k'], batch.constants['T']
    batch.set_constants(k=temperature, T=k[::-1])
    assert batch.constants['k'] is k and batch.constants['T'] is temperature
    assert_array_equal(k, [4, 5, 6])
    assert_array_equal(temperature, [3, 2, 1])


@pytest.mark.parametrize('method', ['scipy', 'scipy_sequential'])
@pytest.mark.parametrize('N', [1, 5])
def test_runtime_bindings_equal_legacy_literals(method, N, monkeypatch):
    def make():
        lab = simple_reactor(method, N=N)
        lab.constants.update(a=0.2, b=2, c=True, d=np.float64(0.321),
                             e=np.float32(0.678), f=np.int64(3), g=np.inf)
        lab.rates['loss'] = '(a + b + c + d + e + f + 1/(1+g)) * X'
        return lab

    actual, reference = make(), make()
    actual.solve(verbose=False)
    actual.reconstruct_rates()
    for name in ('create_ode_function', 'create_vectorized_ode_function',
                 'create_vectorized_rate_function'):
        generator = getattr(desolver, name)

        def legacy(*args, generator=generator, **kwargs):
            kwargs.pop('_runtime_scalars', None)
            return generator(*args, **kwargs)

        monkeypatch.setattr(desolver, name, legacy)
    reference.solve(verbose=False)
    reference.reconstruct_rates()
    assert_trajectories_equal(actual, reference)
    assert_array_equal(actual.estimated_rates['loss'], reference.estimated_rates['loss'])


@pytest.mark.parametrize('method', ['scipy', 'scipy_sequential'])
def test_legacy_expression_can_use_the_namespace_key_as_a_local_constant(method):
    lab = simple_reactor(method, tend=0.04)
    lab.constants['_pml_constants'] = 1.0
    lab.rates['loss'] = 'k * _pml_constants * X'
    lab.integrate_one_timestep(1)
    expected = lab.profiles['X'].copy()
    lab.set_constants(_pml_constants=0.0)
    lab.integrate_one_timestep(2)
    assert_array_equal(lab.profiles['X'], expected)
    with pytest.warns(UserWarning):
        lab.reconstruct_rates()
    assert_array_equal(lab.estimated_rates['loss'], np.zeros((lab.N, lab.time.size)))


def carbonate_batch():
    batch = simple_reactor(tend=0.04)
    batch.add_species('DIC', [1, 2, 3])
    batch.add_acid(['CO2', 'HCO3', 'CO3'], [6.35, 10.33], total='DIC')
    batch.add_water_diagnostics()
    batch.integrate_one_timestep(1)
    return batch


def test_acid_base_keywords_share_immediate_refresh():
    actual, reference = carbonate_batch(), carbonate_batch()
    update = dict(pKa={'DIC': [[6.0, 9.0], [6.2, 9.2], [6.4, 9.4]]},
                  pKw=[13.5, 14.0, 14.2], conc_to_molar=1e-3)
    old_profile = actual.profiles['pH'].copy()
    old_history = actual.pH.concentration.copy()
    compiled = actual.dynamic_functions['dydt_vectorized']
    actual.set_constants(T=[18, 19, 20], **update)
    reference.set_constants(T=[18, 19, 20])
    reference.set_acid_base_constants(**update)
    assert actual.dynamic_functions['dydt_vectorized'] is compiled
    assert not np.array_equal(old_profile, actual.profiles['pH'])
    assert_array_equal(actual.profiles['pH'], reference.profiles['pH'])
    assert_array_equal(actual.pH.concentration, old_history)
    actual.integrate_one_timestep(2)
    reference.integrate_one_timestep(2)
    assert_trajectories_equal(actual, reference)


@pytest.mark.parametrize('keyword', ['pKw', 'pKa', 'conc_to_molar'])
def test_acid_base_keyword_collision_depends_on_registered_components(keyword):
    plain = simple_reactor()
    plain.constants[keyword] = 4
    plain.set_constants({keyword: 5})
    assert plain.constants[keyword] == 5.0
    acid = carbonate_batch()
    acid.constants[keyword] = 4
    with pytest.raises(ValueError, match='both a constant and an acid-base keyword'):
        acid.set_constants({keyword: 5})
    assert acid.constants[keyword] == 4


@pytest.mark.parametrize('updates, error', [
    ({'pKa': {'missing': [3, 4]}, 'T': [1, 2, 3]}, KeyError),
    ({'pKa': {'DIC': [4, 3]}, 'T': [1, 2, 3]}, ValueError),
    ({'pKw': [1, 2], 'T': [1, 2, 3]}, ValueError),
    ({'conc_to_molar': False, 'T': [1, 2, 3]}, ValueError),
    ({'pKw': [13, 14, 15], 'T': [1, 2]}, ValueError),
])
def test_invalid_mixed_updates_leave_acid_base_and_numeric_constants_untouched(updates, error):
    lab = carbonate_batch()
    temperature = lab.constants['T']
    pH = lab.profiles['pH']
    acid = lab.acid_base_components[0]['pH_object']
    initial = acid.pKa, lab._acid_base_pKw, lab._conc_to_molar
    with pytest.raises(error):
        lab.set_constants(updates)
    assert lab.constants['T'] is temperature
    assert lab.profiles['pH'] is pH
    assert acid.pKa is initial[0]
    assert lab._acid_base_pKw == initial[1]
    assert lab._conc_to_molar == initial[2]


@pytest.mark.parametrize('combined', [False, True])
def test_refresh_failure_restores_live_acid_base_state(combined, monkeypatch):
    lab = carbonate_batch()
    lab.set_constants(T=[18, 19, 20])
    temperature = lab.constants['T']
    acid = lab.acid_base_components[0]['pH_object']
    objects = [(obj, vars(obj).copy()) for obj in (acid, lab.acid_base_system)]
    previous_pKw, previous_scale = lab._acid_base_pKw, lab._conc_to_molar
    profile, history = lab.profiles['pH'], lab.pH.concentration.copy()
    bindings = [(key, array, array.copy()) for key, array in lab._acid_base_bindings.items()]
    refresh = lab._update_acid_base_diagnostics

    def fail(i, pH):
        refresh(i, pH)
        raise ArithmeticError('failed after refreshing diagnostics')

    monkeypatch.setattr(lab, '_update_acid_base_diagnostics', fail)
    updates = dict(pKa={'DIC': [4, 8]}, pKw=[12, 13, 14], conc_to_molar=1e-3)
    with pytest.raises(ArithmeticError, match='failed after refreshing'):
        if combined:
            lab.set_constants(T=[1, 2, 3], **updates)
        else:
            lab.set_acid_base_constants(**updates)

    assert lab.constants['T'] is temperature
    assert_array_equal(temperature, [18, 19, 20])
    assert lab.profiles['pH'] is profile
    assert_array_equal(lab.pH.concentration, history)
    assert lab._acid_base_pKw is previous_pKw
    assert lab._conc_to_molar is previous_scale
    for obj, state in objects:
        assert vars(obj).keys() == state.keys()
        assert all(vars(obj)[key] is value for key, value in state.items())
    for key, array, initial in bindings:
        assert lab._acid_base_bindings[key] is array
        assert_array_equal(array, initial)


def test_reconstruction_warns_about_current_forcing_and_resets_on_new_run():
    batch = simple_reactor()
    batch.set_constants(k=2)
    advance(batch, 1, 5)
    with warnings.catch_warnings(record=True) as caught:
        batch.reconstruct_rates()
    assert not caught
    batch.set_constants(k=3)
    advance(batch, 6, batch.time.size - 1)
    with pytest.warns(UserWarning, match='current constants at every stored time'):
        batch.reconstruct_rates()
    batch.solve(verbose=False)
    batch.set_constants(k=4)
    with pytest.warns(UserWarning, match='current constants at every stored time'):
        batch.reconstruct_rates()
    batch.solve(verbose=False)
    with warnings.catch_warnings(record=True) as caught:
        batch.reconstruct_rates()
    assert not caught


@pytest.mark.parametrize('method', ['scipy', 'scipy_sequential', 'batched_stiff'])
def test_mid_run_deepcopy_uses_its_own_constant_arrays(method):
    original = simple_reactor(method)
    original.set_constants(T=[15, 20, 25])
    advance(original, 1, 5)
    clone = deepcopy(original)
    clone.set_constants(k=0.5, T=[10, 12, 14])
    original.set_constants(k=1.0, T=[26, 28, 30])
    for model, k, temperature in ((clone, 0.5, [10, 12, 14]), (original, 1.0, [26, 28, 30])):
        fresh = simple_reactor(method)
        fresh.set_constants(T=[15, 20, 25])
        advance(fresh, 1, 5)
        fresh.constants.update(k=k, T=np.asarray(temperature, dtype=float))
        fresh.create_dynamic_functions()
        advance(fresh, 6, fresh.time.size - 1)
        advance(model, 6, model.time.size - 1)
        assert_trajectories_equal(model, fresh)


def test_daily_vector_forcing_matches_independent_cells():
    rng = np.random.default_rng(108)
    temperature = rng.uniform(5, 25, (25, 30))
    daylight = rng.uniform(0.1, 1.0, 30)
    batch = simple_reactor('batched_stiff', N=25, tend=0.6)

    def simulate(lab, temps):
        for i, day in enumerate(daylight, start=1):
            lab.set_constants(T=temps[..., i - 1], DayFrac=day)
            lab.integrate_one_timestep(i)

    with patch.object(reaction_ir, 'compile_reactions', wraps=reaction_ir.compile_reactions) as spy:
        simulate(batch, temperature)
    assert spy.call_count == 1
    assert batch.reaction_solver_stats.fallback_calls == 0
    assert batch.reaction_solver_stats.last_route == 'ros3'
    for cell in range(batch.N):
        single = simple_reactor('batched_stiff', N=1, tend=0.6,
                                initial=batch.X.concentration[cell, 0])
        simulate(single, temperature[cell])
        assert_relative_error(batch.X.concentration[cell], single.X.concentration[0], 1e-13)


def test_constant_and_profile_fast_paths_match_slow_path():
    class _ArraySubclass(np.ndarray):
        pass

    class _FloatSubclass(float):
        pass

    batch = simple_reactor('batched_stiff', N=3)

    def slow_constant_value(name, value):
        expected = f"constant {name!r} requires a finite real scalar or shape ({batch.N},) for N={batch.N}"
        try:
            array = np.asarray(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{expected}, got {type(value).__name__} with no regular shape") from error
        if array.dtype.kind in 'iuf' and array.shape in ((), (batch.N,)):
            with np.errstate(over='ignore'):
                normalized = np.asarray(array, dtype=np.float64)
            if np.isfinite(normalized).all():
                return float(normalized) if normalized.ndim == 0 else normalized
        raise ValueError(f"{expected}, got shape {array.shape} and dtype {array.dtype}")

    def slow_input_profile(name, value):
        message = f"state profile for {name!r} must be a finite real array of shape ({batch.N},)"
        try:
            row = np.asarray(value)
            if row.dtype.kind not in 'iuf' or row.shape != (batch.N,):
                raise ValueError(message)
            with np.errstate(over='ignore', under='ignore'):
                row = row.astype(float, copy=True)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(message) from None
        if not np.all(np.isfinite(row)):
            raise ValueError(message)
        return row

    non_contig = np.arange(6, dtype=np.float64)[::2]
    assert not non_contig.flags.c_contiguous
    f64_vec = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    f64_sub = np.array([1.0, 2.0, 3.0], dtype=np.float64).view(_ArraySubclass)
    f32_vec = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    i64_vec = np.array([1, 2, 3], dtype=np.int64)

    cases = [
        1.5, -0.0, _FloatSubclass(2.5), np.float64(1.5), np.array(1.5, dtype=np.float64),
        f64_vec, non_contig, f64_sub,
        2, i64_vec, np.float32(1.5), f32_vec,
        True, np.bool_(False), np.array([True, False, True]),
        float('nan'), float('inf'), float('-inf'),
        np.array([1.0, np.nan, 3.0]), np.array([1.0, np.inf, 3.0]), np.array(np.nan),
        np.array([1.0, 2.0], dtype=np.float64), np.ones((3, 1), dtype=np.float64),
    ]

    for value in cases:
        try:
            expected_c = slow_constant_value('k', value)
        except ValueError as slow_err:
            with pytest.raises(ValueError) as fast_err:
                batch._constant_value('k', value)
            assert str(fast_err.value) == str(slow_err)
        else:
            actual_c = batch._constant_value('k', value)
            assert type(actual_c) is type(expected_c), (value, type(actual_c), type(expected_c))
            if isinstance(expected_c, np.ndarray):
                assert actual_c.dtype == np.float64 and actual_c.shape == expected_c.shape
                assert actual_c.tobytes() == expected_c.tobytes()
                if type(value) is np.ndarray and value.dtype == np.float64 and value.shape == (batch.N,):
                    assert actual_c is value
                else:
                    assert actual_c is not value
            else:
                assert np.float64(actual_c).tobytes() == np.float64(expected_c).tobytes()

        try:
            expected_p = slow_input_profile('X', value)
        except ValueError as slow_err:
            with pytest.raises(ValueError) as fast_err:
                batch._input_profile('X', value)
            assert str(fast_err.value) == str(slow_err)
        else:
            actual_p = batch._input_profile('X', value)
            assert type(actual_p) is np.ndarray and actual_p.dtype == np.float64
            assert actual_p.shape == expected_p.shape
            assert actual_p.tobytes() == expected_p.tobytes()
            assert actual_p is not value


def test_acid_base_constants_respeciate_eagerly(monkeypatch):
    def make_batch():
        model = Batch(1.0, 0.01, 'batched_stiff', N=4, streaming=True)
        model.add_species('DIC', [2.0, 2.1, 2.2, 2.3])
        model.add_species('Bg', [-1.0, -1.0, -1.0, -1.0], allow_negative=True)
        model.add_acid(['CO2aq', 'HCO3', 'CO3'], [6.3, 10.3], total='DIC')
        model.add_background_charge('Bg')
        model.add_water_diagnostics()
        model.set_acid_base_constants(conc_to_molar=1e-3)
        model.dcdt['DIC'] = '0.0'
        model.dcdt['Bg'] = '0.0'
        model.step(0.01)
        return model

    model = make_batch()
    ph_before = model.profiles['pH'].copy()
    model.set_constants(pKa={'DIC': [6.0, 10.0]})

    # Before any read surface or step, profiles['pH'] and bindings are already respeciated.
    assert model.profiles['pH'].tobytes() != ph_before.tobytes()
    oracle = make_batch()
    oracle.set_constants(pKa={'DIC': [6.0, 10.0]})
    oracle_ph = oracle._solve_acid_base_profile(None, ph_before, save_solution=True)
    oracle._update_acid_base_diagnostics(None, oracle_ph)
    assert model.profiles['pH'].tobytes() == oracle_ph.tobytes()
    assert model._acid_base_bindings.keys() == oracle._acid_base_bindings.keys()
    for name in oracle._acid_base_bindings:
        assert model._acid_base_bindings[name].tobytes() == oracle._acid_base_bindings[name].tobytes()

    # set_state(mapping) must compute diagnostics in one pass and populate slot 1 eagerly.
    ph_before_import = model.profiles['pH'].copy()
    diag_slots = []
    orig_update = model._update_acid_base_diagnostics

    def spy_update(slot, pH):
        diag_slots.append(slot)
        return orig_update(slot, pH)

    monkeypatch.setattr(model, '_update_acid_base_diagnostics', spy_update)
    new_state = {
        'DIC': np.array([2.6, 2.4, 2.0, 1.8]),
        'Bg': np.array([-1.3, -1.1, -0.9, -0.7]),
    }
    model.set_state(new_state)
    assert diag_slots == [1]

    oracle_import = deepcopy(oracle)
    for name, row in new_state.items():
        oracle_import.species[name]['concentration'][:, 1] = row
        oracle_import.profiles[name] = oracle_import.species[name]['concentration'][:, 1]
    oracle_ph2 = oracle_import._solve_acid_base_profile(None, ph_before_import, save_solution=True)
    oracle_import._update_acid_base_diagnostics(1, oracle_ph2)

    assert model.profiles['pH'].tobytes() == oracle_ph2.tobytes()
    assert model.species['pH']['concentration'][:, 1].tobytes() == oracle_ph2.tobytes()
    for diag in ('CO2aq', 'HCO3', 'CO3', 'H', 'OH'):
        assert (model.diagnostics[diag]['concentration'][:, 1].tobytes()
                == oracle_import.diagnostics[diag]['concentration'][:, 1].tobytes()), diag
    for name in oracle_import._acid_base_bindings:
        assert (model._acid_base_bindings[name].tobytes()
                == oracle_import._acid_base_bindings[name].tobytes()), name

