"""Public routing, native parity, lifecycle, and failure-order contracts."""

from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, is_dataclass
from functools import partial
from hashlib import sha256
import math
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
from threading import Barrier, Event
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from benchmarks.benchmark_batched_reactions import build_case
from benchmarks.fixtures import vansjo_stress
from porousmedialab import Batch, Column, ExpressionError, NegativeConcentrationError, desolver
from porousmedialab import reaction_backend as backend
from porousmedialab import _ros3_numba, reaction_ir, rosenbrock
from porousmedialab.lab import Lab
from tests.fixtures import mls_wc
from tests.test_reaction_lowering import (ZERO_SIGN_CASES, _evaluate_native, _native_kernel,
                                          model_program, workload)


@pytest.fixture
def native():
    if not backend.available():
        pytest.skip('Numba fast extra unavailable')


def _batch(expression='-A', *, backend_name='compiled', initial=1.0, dt=0.01, **options):
    model = Batch(2, dt, 'batched_stiff', N=4, streaming=True, negative_policy='allow',
                  reaction_backend=backend_name, **options)
    model.add_species('A', initial)
    model.dcdt['A'] = expression
    return model


def _assert_engine(stats, name='compiled'):
    assert stats.last_route == 'ros3'
    assert stats.last_backend == name
    assert stats.last_backend_fallback is None
    assert stats.fallback_calls == 0
    if name == 'compiled':
        assert stats.rhs_calls == stats.rhs_node_evals
        assert stats.jac_calls == stats.jac_node_evals
        assert stats.backend_calls == stats.calls


def _assert_bytes(left, right):
    assert left.keys() == right.keys()
    for name in left:
        assert np.asarray(left[name]).tobytes() == np.asarray(right[name]).tobytes(), name


def test_t1_imports_and_default_model_do_not_import_numba():
    script = """
import importlib.abc
import sys

class BlockNumba(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('numba', 'llvmlite'):
            raise AssertionError(f'Unexpected import of {fullname}')

sys.meta_path.insert(0, BlockNumba())
import porousmedialab
model = porousmedialab.Batch(1, .01, 'batched_stiff')
model.add_species('A', 1.)
model.dcdt['A'] = '-A'
model.solve(verbose=False)
assert model.reaction_solver_stats.last_backend == 'numpy'
assert not {'numba', 'llvmlite', 'porousmedialab._ros3_power'} & sys.modules.keys()
"""
    subprocess.run([sys.executable, '-c', script], check=True)


def test_power_digest_reads_source_without_importing_the_engine():
    script = """
from hashlib import sha256
import importlib.abc
from pathlib import Path
import sys
from unittest.mock import patch

blocked = {'numba', 'llvmlite', 'porousmedialab._ros3_power'}

class BlockEngine(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname in blocked:
            raise AssertionError(f'Unexpected import of {fullname}')

sys.meta_path.insert(0, BlockEngine())
from porousmedialab import reaction_backend as backend

source = Path(backend.__file__).with_name('_ros3_power.py').read_bytes()
expected = sha256(source).hexdigest()
assert backend._power_digest() == expected
with patch.object(backend.resources, 'files', side_effect=FileNotFoundError):
    assert backend._power_digest() == expected
    backend._power_digest.cache_clear()
    assert backend._power_digest() is None
assert not blocked & sys.modules.keys()
"""
    subprocess.run([sys.executable, '-c', script], check=True)


def test_power_digest_changes_dispatcher_cache_key():
    lowered = SimpleNamespace(key='same kernels')
    template, tableau = _ros3_numba.SOURCE, {'_GAMMA': rosenbrock._GAMMA}
    before = sha256(b'old codegen').hexdigest()
    after = sha256(b'new codegen').hexdigest()
    assert backend._cache_key(lowered, template, tableau, before) != backend._cache_key(
        lowered, template, tableau, after)


def test_unreadable_power_source_compiles_in_memory(monkeypatch):
    monkeypatch.setattr(backend, '_power_digest', lambda: None)
    monkeypatch.setattr(backend, '_CACHE', OrderedDict())

    def unexpected_cache(*args):
        pytest.fail('A dispatcher without a source digest must skip disk caching')

    module, run = SimpleNamespace(_ready_modes={}), object()

    def build_module(numba, name, source, path, tableau):
        assert path is None
        return module

    monkeypatch.setattr(backend, '_cache_file', unexpected_cache)
    monkeypatch.setattr(backend, '_module', build_module)
    monkeypatch.setattr(backend, '_compile_dispatcher', lambda *args: run)
    numba = object()
    lowered = backend.reaction_lowering.lower(model_program(_batch('8 ** A')), ('A',))
    assert backend._dispatcher(numba, lowered, False) is run


def test_t1_default_numpy_identical_for_vansjo_and_water_column():
    implicit, explicit = [build_case('vansjo', 1, 'batched_stiff') for _ in range(2)]
    explicit.reaction_backend = 'numpy'
    for model in (implicit, explicit):
        model.solve(verbose=False)
        _assert_engine(model.reaction_solver_stats, 'numpy')
    _assert_bytes({k: v.concentration for k, v in implicit.species.items()},
                  {k: v.concentration for k, v in explicit.species.items()})
    default_days = mls_wc.replay(mls_wc.build(), days=3)
    numpy_days = mls_wc.replay(mls_wc.build(reaction_backend='numpy'), days=3)
    for (state, ph, report), (expected, pH, reference) in zip(default_days, numpy_days):
        _assert_bytes(state, expected)
        assert ph.tobytes() == pH.tobytes()
        _assert_bytes(report.reaction_amounts, reference.reaction_amounts)
        assert report.reaction_solver_stats == reference.reaction_solver_stats


@pytest.mark.parametrize('expression, rates, zero_rhs', ZERO_SIGN_CASES)
def test_t3_batch_step_observes_variant_zero_sign(native, expression, rates, zero_rhs):
    initial, dt = np.array([1.0, -1.0]), .01
    expected = initial + dt * ~np.signbit(zero_rhs)
    for name in ('numpy', 'compiled'):
        model = Batch(2, dt, 'batched_stiff', N=2, streaming=True, negative_policy='allow',
                      reaction_backend=name, non_negative_rates=True)
        model.add_species('A', initial)
        model.rates.update(rates)
        model.dcdt['A'] = f'where(1.0 / ({expression}) > 0, 1.0, 0.0)'
        report = model.step(dt)
        _assert_engine(report.reaction_solver_stats, name)
        assert_allclose(model.state['A'], expected, rtol=0, atol=2e-15)


def test_t4_missing_backend_warns_once_and_matches_numpy(monkeypatch):
    imported = backend.import_module

    def missing(name):
        if name == 'numba':
            raise ModuleNotFoundError("No module named 'numba'", name='numba')
        return imported(name)

    monkeypatch.setattr(backend, 'import_module', missing)
    assert backend.available() is False
    assert backend.engine_info()['numba'] is None
    model, reference = _batch(), _batch(backend_name='numpy')
    with pytest.warns(desolver.ReactionFallbackWarning) as caught:
        for _ in range(3):
            report = model.step(.01)
            reference.step(.01)
    assert len(caught) == 1
    assert caught[0].category is desolver.ReactionBackendWarning
    assert str(caught[0].message) == (
        'batched_stiff: compiled reaction backend unavailable (backend_not_installed). Using NumPy ROS3.')
    _assert_bytes(model.state, reference.state)
    assert report.reaction_solver_stats.last_backend_fallback == 'backend_not_installed'
    stats = model.reaction_solver_stats
    assert (stats.last_backend, stats.backend_calls, stats.fallback_calls) == ('numpy', 0, 0)


@pytest.mark.parametrize('failure, detail', [
    (ImportError('broken llvmlite import'), 'broken llvmlite import'),
    (OSError('broken shared library'), 'broken shared library'),
    (('0.60.1', False), 'Numba 0.60.1 requires >=0.61'),
    (('0.68.1', True), 'Numba JIT is disabled'),
])
def test_t4_backend_unavailability_diagnostics(monkeypatch, failure, detail):
    def incompatible(name):
        assert name == 'numba'
        if isinstance(failure, Exception):
            raise failure
        version, disabled = failure
        return SimpleNamespace(__version__=version, config=SimpleNamespace(DISABLE_JIT=disabled))

    monkeypatch.setattr(backend, 'import_module', incompatible)
    reason = f'backend_incompatible: {detail}'
    expected = f'batched_stiff: compiled reaction backend unavailable ({reason}). Using NumPy ROS3.'
    model = _batch()
    assert not backend.available()
    with pytest.raises(RuntimeError, match=f'^{re.escape(reason)}$') as caught:
        backend.prepare(model)
    assert type(caught.value) is RuntimeError
    with pytest.warns(desolver.ReactionBackendWarning, match=f'^{re.escape(expected)}$'):
        model.step(.01)
    assert model.reaction_solver_stats.last_backend_fallback == 'backend_incompatible'
    assert_allclose(model.state['A'], np.exp(-.01), rtol=2e-8)


def test_prepare_reports_unknown_name_before_compiling(native):
    model = _batch('k * AA')
    model.constants['k'] = 1
    message = "dcdt['A'] = 'k * AA': unknown name 'AA' at column 5. Did you mean 'A'?"
    with pytest.raises(ExpressionError, match=f'^{re.escape(message)}$'):
        backend.prepare(model)


def test_prepare_reports_unsupported_expression_once(native):
    model = _batch('-np.maximum(A, 0)')
    with pytest.raises(reaction_ir.UnsupportedReaction) as caught:
        backend.prepare(model)
    assert caught.value.reason == 'unsupported_expression'
    assert str(caught.value).count("unsupported_expression at dcdt['A']") == 1


def test_t4_substeps_above_int64_use_numpy(native):
    model = _batch(ode_max_substeps=2**63)
    reference = _batch(backend_name='numpy', ode_max_substeps=2**63)
    with pytest.warns(desolver.ReactionBackendWarning, match='ode_max_substeps exceeds int64'):
        report = model.step(.01)
    reference.step(.01)
    _assert_bytes(model.state, reference.state)
    stats = report.reaction_solver_stats
    assert (stats.last_route, stats.last_backend, stats.last_backend_fallback) == (
        'ros3', 'numpy', 'backend_incompatible')


@pytest.mark.parametrize('expression', [
    '(A > 0) + (A < 2)',
    'where((A > 0)**2 * 100 * 2 < 0, 1.0, 0.0)',
])
def test_t4_compiled_expression_fallback_preserves_predicate_semantics(native, expression):
    model = _batch(expression)
    with pytest.warns(desolver.ReactionBackendWarning, match=r"cannot lower dcdt\['A'\]"):
        report = model.step(.01)
    assert report.reaction_solver_stats.last_backend_fallback == "unsupported_compiled_expression at dcdt['A']"
    assert_allclose(model.state['A'], 1.01, rtol=0, atol=1e-14)


def test_t4_compile_failure_is_cached_per_mode(native, monkeypatch, tmp_path):
    numba = backend._import_numba()
    monkeypatch.setenv('NUMBA_CACHE_DIR', str(tmp_path))
    original = backend._compile_dispatcher
    attempts = []

    def fail_serial(engine, module, parallel):
        attempts.append(parallel)
        if not parallel:
            raise numba.core.errors.TypingError('intentional typing failure')
        return original(engine, module, parallel)

    monkeypatch.setattr(backend, '_compile_dispatcher', fail_serial)
    model = _batch('0.7463*A')
    reference = _batch('0.7463*A', backend_name='numpy')
    with pytest.warns(desolver.ReactionBackendWarning, match='backend_compile_failed') as caught:
        for _ in range(3):
            report = model.step(.01)
            reference.step(.01)
    assert len(caught) == 1
    assert report.reaction_solver_stats.last_backend_fallback == 'backend_compile_failed'
    _assert_bytes(model.state, reference.state)
    model.reaction_threads = 2
    _assert_engine(model.step(.01).reaction_solver_stats)
    assert attempts == [False, True]


def test_t10_scalar_power_preserves_nonfinite_rhs_error(native):
    errors = []
    for name in ('numpy', 'compiled'):
        model = _batch('where((-exp(A))**K > 0, 1.0, 0.0)', initial=1000, backend_name=name)
        model.constants['K'] = 0.5
        checkpoint = pickle.dumps(model.get_state())
        with pytest.raises(desolver.ODESolverError, match='nonfinite_base_rhs at node 0') as caught:
            model.step(.01)
        errors.append(str(caught.value))
        assert pickle.dumps(model.get_state()) == checkpoint
        assert model.step_index == 0
        assert model.reaction_solver_stats is None
    assert errors[0] == errors[1]


def test_t4_live_integer_binding_fallback_recovers_after_rebinding(native):
    model = _batch('where(K + (A > 0) < 0, 1.0, 0.0)')
    model.constants['K'] = np.array([127, 126, 125, 124], dtype=np.int8)
    with pytest.warns(desolver.ReactionBackendWarning, match=r"cannot use constants\['K'\]"):
        first = model.step(.01)
    assert first.reaction_solver_stats.last_backend_fallback == "unsupported_compiled_binding at constants['K']"
    assert_allclose(model.state['A'], [1.01, 1., 1., 1.], rtol=0, atol=1e-14)
    model.set_constants(K=np.array([-2.0, 0.0, 0.0, 0.0]))
    second = model.step(.01)
    _assert_engine(second.reaction_solver_stats)
    assert model.reaction_solver_stats.backend_calls == 1
    assert_allclose(model.state['A'], [1.02, 1., 1., 1.], rtol=0, atol=1e-14)


@pytest.mark.parametrize('expression, scalar', [
    ('(A > 0) | ~(K > 0)', 1),
    ('(A > 0) & ~(K > 0)', 1.0),
    ('-0.5 * A * ((A > 0) | ~(K > 0))', 1.0),
])
@pytest.mark.filterwarnings("ignore:Bitwise inversion '~' on bool is deprecated:DeprecationWarning")
def test_t4_hoisted_predicate_binding_checks_live_dtype(native, expression, scalar):
    initial = np.array([1.0, -1.0, 1.0, -1.0])
    model = _batch(expression, initial=initial)
    reference = _batch(expression, initial=initial, backend_name='numpy')
    binding = np.array([0, 1, 1, 0])
    model.constants['K'] = reference.constants['K'] = binding
    _assert_engine(model.step(.01).reaction_solver_stats)
    reference.step(.01)
    _assert_bytes(model.state, reference.state)

    if sys.version_info >= (3, 16):
        return
    if type(scalar) is int:
        model.constants['K'] = reference.constants['K'] = scalar
    else:
        model.set_constants(K=scalar)
        reference.set_constants(K=scalar)
    with pytest.warns(desolver.ReactionBackendWarning, match=r"cannot use constants\['K'\]"):
        fallback = model.step(.01)
    reference.step(.01)
    stats = fallback.reaction_solver_stats
    assert (stats.last_route, stats.last_backend) == ('ros3', 'numpy')
    assert stats.last_backend_fallback == "unsupported_compiled_binding at constants['K']"
    _assert_bytes(model.state, reference.state)

    model.set_constants(K=binding)
    reference.set_constants(K=binding)
    _assert_engine(model.step(.01).reaction_solver_stats)
    reference.step(.01)
    _assert_bytes(model.state, reference.state)


@pytest.mark.parametrize('dtype, other, use_rate', [
    (np.uint8, -1, True),
    (np.int8, -129, True),
    (np.uint8, -3, False),
    (np.int8, -3, False),
    (np.int8, 200, False),
    (np.int16, 0, False),
    (np.int32, 0, False),
    (np.uint16, 0, False),
    (np.uint32, 0, False),
    (np.uint64, 0, False),
])
def test_t4_narrow_integer_where_matches_numpy(native, dtype, other, use_rate):
    expression = 'R' if use_rate else f'where(A > 0, K, {other}) * A'
    initial = np.array([3.0, 1.0, -1.0, 3.0])
    model = _batch(expression, initial=initial)
    reference = _batch(expression, initial=initial, backend_name='numpy')
    for batch in (model, reference):
        batch.constants['K'] = np.full(4, 4, dtype=dtype)
        if use_rate:
            batch.rates['R'] = f'where(A > 0, where(A < 2, K, {other}), -1.0)'
    with pytest.warns(desolver.ReactionBackendWarning, match=r"cannot use constants\['K'\]"):
        report = model.step(.01)
    reference.step(.01)
    stats = report.reaction_solver_stats
    assert (stats.last_route, stats.last_backend, stats.last_backend_fallback) == (
        'ros3', 'numpy', "unsupported_compiled_binding at constants['K']")
    _assert_bytes(model.state, reference.state)


@pytest.mark.parametrize('dtype', [np.uint8, np.int8])
def test_t4_zero_dimensional_narrow_integer_binding_differs_from_scalar(native, dtype):
    initial = np.array([3.0, 1.0, -1.0, -3.0])
    expression = 'where(A > 0, K, -3)'
    for value in (np.array(4, dtype=dtype), dtype(4)):
        model = _batch(expression, initial=initial)
        reference = _batch(expression, initial=initial, backend_name='numpy')
        model.constants['K'] = reference.constants['K'] = value
        if isinstance(value, np.ndarray):
            with pytest.warns(desolver.ReactionBackendWarning, match=r"cannot use constants\['K'\]"):
                stats = model.step(.01).reaction_solver_stats
            assert (stats.last_backend, stats.last_backend_fallback) == (
                'numpy', "unsupported_compiled_binding at constants['K']")
        else:
            _assert_engine(model.step(.01).reaction_solver_stats)
        reference.step(.01)
        _assert_bytes(model.state, reference.state)


_RECIPROCAL_COMPARISON = 'where(A > 0, where(A > 0, K, 1) ** -1.0 == 1.0 / K, 0)'


@pytest.mark.parametrize('expression, constants, reason', [
    (_RECIPROCAL_COMPARISON, {'K': np.full(4, 1923, dtype=np.int64)}, 'binding'),
    (_RECIPROCAL_COMPARISON, {'K': 1923}, 'binding'),
    ('where(A >= 0, K, 1) ** 0.5', {'K': np.full(4, 3015, dtype=np.int64)}, 'binding'),
    ('where(A >= 0, K, 1) ** 0.5', {'K': 3015}, 'binding'),
    ('where(A >= 0, K, 1) ** H', {'K': 3015, 'H': 0.5}, 'binding'),
    ('where(A >= 0, 1923, 1) ** -1.0', {}, 'expression'),
    ('where(A >= 0, 3015, 1) ** 0.5', {}, 'expression'),
    ('where(A >= 0, 3015, 1) ** H', {'H': 0.5}, 'expression'),
    ('where(A >= 0, 3015, 1) ** H', {'H': -1.0}, 'expression'),
    ('10 ** where(A > 0, K, 1)', {'K': 2}, 'binding'),
    ('10 ** where(A > 0, K, 1)', {'K': np.full(4, 2, dtype=np.int64)}, 'binding'),
    ('10 ** where(A > 0, 2, 1)', {}, 'expression'),
])
def test_t4_integer_power_matches_numpy(native, expression, constants, reason):
    model = _batch(expression)
    reference = _batch(expression, backend_name='numpy')
    model.constants.update(constants)
    reference.constants.update(constants)
    location = "constants['K']" if reason == 'binding' else "dcdt['A']"
    with pytest.warns(desolver.ReactionBackendWarning, match=re.escape(location)):
        report = model.step(.01)
    reference.step(.01)
    stats = report.reaction_solver_stats
    assert (stats.last_route, stats.last_backend, stats.last_backend_fallback) == (
        'ros3', 'numpy', f'unsupported_compiled_{reason} at {location}')
    _assert_bytes(model.state, reference.state)


@pytest.mark.parametrize('expression, constants', [
    ('10**(-A)', {}),
    ('10 ** where(A > 0, K, 1)', {'K': np.full(4, 0.25, dtype=np.float64)}),
    ('2 ** ((A - K) / 10)', {'K': 2}),
])
def test_t4_integer_literal_with_float_exponent_stays_compiled(native, recwarn, expression, constants):
    initial = np.array([3.25, 1.0, -0.5, 2.75])
    model = _batch(expression, initial=initial)
    reference = _batch(expression, initial=initial, backend_name='numpy')
    model.constants.update(constants)
    reference.constants.update(constants)
    _assert_engine(model.step(.01).reaction_solver_stats)
    reference.step(.01)
    _assert_bytes(model.state, reference.state)
    assert not recwarn


def test_t4_float_reciprocal_stays_compiled(native, recwarn):
    model = _batch(_RECIPROCAL_COMPARISON)
    reference = _batch(_RECIPROCAL_COMPARISON, backend_name='numpy')
    model.constants['K'] = reference.constants['K'] = np.full(4, 1923.0, dtype=np.float64)
    _assert_engine(model.step(.01).reaction_solver_stats)
    reference.step(.01)
    _assert_bytes(model.state, reference.state)
    assert not recwarn


@pytest.mark.parametrize('expression, rates, binding', [
    ('-A*R', {'R': 'K > 0'}, 1),
    ('-A*R', {'R': 'K > 0'}, 1.0),
    ('where(~(K > 0), A, 2*A)', {}, np.array([-1, 0, 1, 2])),
    pytest.param('where(~(K > 0), A, 2*A)', {}, 1,
                 marks=pytest.mark.skipif(sys.version_info >= (3, 16), reason='scalar ~bool removed')),
    pytest.param('A * ~(K > 0)', {}, 1,
                 marks=pytest.mark.skipif(sys.version_info >= (3, 16), reason='scalar ~bool removed')),
])
@pytest.mark.filterwarnings("ignore:Bitwise inversion '~' on bool is deprecated:DeprecationWarning")
def test_t4_non_bitwise_scalar_predicate_compiles(native, expression, rates, binding):
    initial = np.array([1.0, -1.0, 2.0, -2.0])
    model = _batch(expression, initial=initial)
    reference = _batch(expression, initial=initial, backend_name='numpy')
    for batch in (model, reference):
        batch.rates.update(rates)
        batch.constants['K'] = binding
    backend.prepare(model)
    _assert_engine(model.step(.01).reaction_solver_stats)
    reference.step(.01)
    _assert_bytes(model.state, reference.state)

    program = model_program(model)
    species = tuple(model.species)
    constants = model._expression_constants()
    y = np.stack([model.profiles[name] for name in species])
    indices = np.arange(model.N)
    expected = program.rhs_jac(y, constants, indices)
    actual = _native_kernel(program, constants, y, indices, species)
    for observed, wanted in zip(actual, expected):
        assert observed.tobytes() == wanted.tobytes()


@pytest.mark.skipif(sys.version_info >= (3, 16), reason='scalar ~bool removed')
@pytest.mark.filterwarnings("ignore:Bitwise inversion '~' on bool is deprecated:DeprecationWarning")
def test_t4_hoisted_inversion_bound_accounts_for_scalar_minus_two(native):
    expression = 'where(9007199254740991 - where(A > 0, ~(1 > 0), 0) == 9007199254740992, 1.0, 0.0)'
    model = _batch(expression)
    reference = _batch(expression, backend_name='numpy')
    with pytest.warns(desolver.ReactionBackendWarning, match=r"cannot lower dcdt\['A'\]"):
        report = model.step(.01)
    assert report.reaction_solver_stats.last_backend_fallback == "unsupported_compiled_expression at dcdt['A']"
    reference.step(.01)
    _assert_bytes(model.state, reference.state)


def test_t4_live_integer_rate_clipping_matches_numpy_until_float_rebinding(native):
    model = _batch('where(1.0 / R > 0, 1.0, 0.0)')
    model.rates['R'] = 'where(A > 0, K, 1)'
    binding = np.array([-3, 1, -3, 1])
    model.constants['K'] = binding
    with pytest.warns(desolver.ReactionBackendWarning, match=r"cannot use constants\['K'\]"):
        first = model.step(.01)
    assert first.reaction_solver_stats.last_backend == 'numpy'
    assert_allclose(model.state['A'], 1.01, rtol=0, atol=1e-14)
    model.set_constants(K=binding.astype(float))
    _assert_engine(model.step(.01).reaction_solver_stats)
    assert_allclose(model.state['A'], [1.01, 1.02, 1.01, 1.02], rtol=0, atol=1e-14)


@pytest.mark.parametrize('expression, constants, reason', [
    ('-np.maximum(A, 0)', {}, 'unsupported_expression'),
    ('-K*A', {'K': np.ones((1, 4))}, 'unsupported_constant'),
])
def test_legacy_scipy_route_skips_compiled_engine(monkeypatch, expression, constants, reason):
    def unexpected(*args):
        pytest.fail('The optional engine was called for an ineligible #104 expression')

    monkeypatch.setattr(backend, 'integrate', unexpected)
    model = _batch(expression)
    model.constants.update(constants)
    with pytest.warns(desolver.ReactionFallbackWarning, match=reason) as caught:
        model.step(.01)
    assert len(caught) == 1 and caught[0].category is desolver.ReactionFallbackWarning
    stats = model.reaction_solver_stats
    assert stats.last_route == 'scipy/LSODA'
    assert stats.last_backend is stats.last_backend_fallback is None


@pytest.mark.parametrize('maker', [Lab, Batch, lambda **kw: Column(1, .25, **kw)])
def test_t5_constructor_and_property_validation(maker):
    model = maker(tend=1, dt=.1, reaction_backend='compiled', reaction_threads=np.int64(4))
    assert (model.reaction_backend, model.reaction_threads) == ('compiled', 4)
    for value in (None, [], 'fast', 1):
        message = f"reaction_backend must be 'numpy' or 'compiled', got {value!r}"
        with pytest.raises(ValueError, match=f'^{re.escape(message)}$'):
            model.reaction_backend = value
    for value in (0, -1, 1.5, True, np.inf):
        message = f'reaction_threads must be a positive integer, got {value!r}'
        with pytest.raises(ValueError, match=f'^{re.escape(message)}$'):
            model.reaction_threads = value


def test_t5_old_pickles_and_species_shadowing():
    model = Batch(1, .01)
    del model._reaction_backend, model._reaction_threads
    restored = pickle.loads(pickle.dumps(model))
    assert (restored.reaction_backend, restored.reaction_threads) == ('numpy', 1)
    for name in ('reaction_backend', 'reaction_threads'):
        with pytest.warns(UserWarning, match=f"Species '{name}' shadows a model attribute"):
            restored.add_species(name, 2.0)
        assert restored.species[name].concentration[0, 0] == 2.0


def test_t5_stats_merge_backend_switch_and_warm_pickle(native):
    model = _batch()
    backend.prepare(model)
    assert model.reaction_solver_stats is None
    first = model.step(.01)
    restored = pickle.loads(pickle.dumps(model))
    assert restored.reaction_backend == 'compiled'
    _assert_bytes(model.state, restored.state)
    checkpoint = model.get_state()
    model.reaction_backend = 'numpy'
    assert 'reaction_lowering' not in model.dynamic_functions
    second = model.step(.01)
    _assert_engine(first.reaction_solver_stats)
    _assert_engine(second.reaction_solver_stats, 'numpy')
    assert model.reaction_solver_stats.calls == 2
    assert model.reaction_solver_stats.backend_calls == 1
    model.set_state(checkpoint)
    assert model.reaction_solver_stats == restored.reaction_solver_stats
    model.reaction_backend = 'compiled'
    expected = restored.step(.01)
    actual = model.step(.01)
    _assert_bytes(model.state, restored.state)
    assert actual.reaction_solver_stats == expected.reaction_solver_stats
    _assert_engine(model.reaction_solver_stats)


@pytest.mark.parametrize('name', ['vansjo', 'sediment', 'mls'])
def test_t6_compiled_kernels_match_numpy(native, name):
    model = workload(name)
    program = model_program(model)
    constants = model._expression_constants()
    rng = np.random.default_rng(413)
    y = rng.normal(size=(len(model.species), model.N))
    y[:, 3] = 1e20
    y[:, 11] = -1e20
    y[:, 40] = np.nan
    indices = np.array([0, 3, 11, 40, model.N - 1])
    expected = program.rhs_jac(y[:, indices], constants, indices)
    actual = _native_kernel(program, constants, y, indices, tuple(model.species))
    for got, want in zip(actual, expected):
        assert_allclose(got, want, rtol=2e-12, atol=2e-12, equal_nan=True)


# CPython calls scalar C libm pow for these finite inputs.
_LIBM_POWER = np.vectorize(math.pow, otypes=[float])


def _base_power_reference(a, exponent):
    return _LIBM_POWER(a, exponent), exponent * _LIBM_POWER(a, exponent - 1.0)


def _exponent_power_reference(base, exponent, slope):
    value = _LIBM_POWER(base, exponent)
    return value, (value * math.log(base)) * slope


_GENERAL_POWER_CASES = [
    ('A ** where(~(K > 0), 0*(A>0)+0.5, 0.5)', 3015.0, {'K': np.array([-1, 1, -1, 1])},
     partial(_base_power_reference, exponent=0.5)),
    ('A ** (0*(A>0)+0.5)', 3015.0, {}, partial(_base_power_reference, exponent=0.5)),
    ('A ** (0*(A>0)-1.0)', 1923.0, {}, partial(_base_power_reference, exponent=-1.0)),
    ('2 ** (-A)', 6.538099337333513, {}, lambda a: _exponent_power_reference(2.0, -a, -1.0)),
    ('2.0 ** (-A)', 6.538099337333513, {}, lambda a: _exponent_power_reference(2.0, -a, -1.0)),
    ('2 ** ((A - K) / 10)', -63.38099337333513, {'K': 2},
     lambda a: _exponent_power_reference(2.0, (a - 2) / 10, 0.1)),
    ('8 ** A', np.random.default_rng(413).uniform(-10, 10, 4), {},
     lambda a: _exponent_power_reference(8.0, a, 1.0)),
    ('8 ** (1024/3)', 1.0, {}, lambda _: (math.pow(8.0, 1024 / 3), 0.0)),
    ('8 ** ((1024 + 0*(A>0))/3)', 1.0, {}, lambda _: (math.pow(8.0, 1024 / 3), 0.0)),
]


def _assert_external_power_call(llvm):
    assert re.search(r'\bcall double @pow\(', llvm)
    assert not re.search(r'llvm\.(?:sqrt|exp2)|@exp2\(|fdiv double 1\.0', llvm)
    declaration = re.search(r'^declare double @pow\(double, double\)[^\n]*?(#\d+)', llvm, re.M)
    assert declaration is not None
    assert re.search(rf'^attributes {declaration[1]} = \{{[^\n]*\bnobuiltin\b', llvm, re.M)


@pytest.mark.parametrize('expression, initial, constants, reference', _GENERAL_POWER_CASES)
def test_general_power_matches_numpy_without_llvm_folding(native, expression, initial, constants, reference):
    model = _batch(expression, initial=initial)
    model.constants.update(constants)
    program = model_program(model)
    y = np.stack([model.profiles['A']])
    indices = np.arange(model.N)
    expected_rhs, expected_jac = program.rhs_jac(y, constants, indices)
    assert np.isfinite(expected_rhs).all()
    scalar_rhs, scalar_jac = reference(y[0])
    scalar_rhs = np.broadcast_to(scalar_rhs, y.shape)
    scalar_jac = np.broadcast_to(scalar_jac, (model.N,)).reshape(-1, 1, 1)

    lowered = backend.reaction_lowering.lower(program, ('A',))
    p, pg = lowered.params(constants, model.N)
    source = _ros3_numba.SOURCE + '\n' + lowered.source.replace('def _rhs', '@jit\ndef _rhs')
    numba = backend._import_numba()
    name = f'pml_test_ros3_{lowered.key}'
    module = backend._module(numba, name, source, None, {})
    try:
        rhs, jac = _evaluate_native(module, y, p, pg, indices)
        assert rhs.tobytes() == scalar_rhs.tobytes()
        assert jac.tobytes() == scalar_jac.tobytes()
        assert_allclose(rhs, expected_rhs, rtol=2e-15, atol=0)
        assert_allclose(jac, expected_jac, rtol=2e-15, atol=0)
        if expression == '8 ** (1024/3)':
            assert '_npow' not in lowered.source
        else:
            for kernel in (module._rhs, module._rhs_jac):
                _assert_external_power_call(kernel.inspect_llvm(kernel.signatures[0]))
    finally:
        sys.modules.pop(name)
    _assert_general_power_trajectory(expression, initial, constants, scalar_rhs[0], expected_rhs[0])


def _assert_general_power_trajectory(expression, initial, constants, scalar_rhs, numpy_rhs):
    # Keep A fixed and amplify even a one-bit difference into B's trajectory.
    results = []
    for backend_name, expected_rhs in (('compiled', scalar_rhs), ('numpy', numpy_rhs)):
        stepper = _batch('0.0', initial=initial, backend_name=backend_name)
        stepper.add_species('B', 0.0)
        stepper.constants.update(constants, Expected=expected_rhs)
        stepper.dcdt['B'] = f'where(({expression}) == Expected, 1.0, 0.0)'
        report = stepper.step(.01)
        _assert_engine(report.reaction_solver_stats, backend_name)
        assert_allclose(stepper.state['B'], 0.01, rtol=0, atol=2e-15)
        results.append((stepper.state, report.reaction_amounts))
    for actual, expected in zip(*results):
        _assert_bytes(actual, expected)


def test_t6_compiled_nan_truth_and_sign(native):
    expressions = {'A': 'abs(A)', 'B': 'where(B, 2.0, 1.0)',
                   'C': 'where(log(C) > 0, C, 1.0)', 'D': 'D'}
    y = np.array([[-0.0, 0.0], [np.nan, 0.0], [-1.0, 0.0], [np.nan, 1e20]])
    program = reaction_ir.compile_reactions(expressions, {}, {}, {}, expressions, N=2,
                                            allow_negative=expressions)
    f, jac = _native_kernel(program, {}, y, np.arange(2), tuple(expressions))
    assert_array_equal(f, [[0.0, 0.0], [2.0, 1.0], [np.nan, 1.0], [np.nan, 1e16]])
    assert not np.signbit(jac[:, 0, 0]).any()


def _parity(actual, expected):
    differences = [((actual[key] - ref) / (1e-6 + 1e-3 * np.abs(ref))).ravel()
                   for key, ref in expected.items()]
    error = np.concatenate(differences)
    assert np.abs(error).max() <= .01
    assert np.sqrt(np.mean(error**2)) <= 5e-4


def _amount_parity(actual, expected):
    for name, reference in expected.items():
        assert_allclose(actual[name], reference, rtol=1e-6, atol=1e-10, err_msg=name)


def _vansjo(threads, name='compiled', fixed=False):
    model = vansjo_stress.build(2, 'batched_stiff', streaming=True,
                               reaction_backend=name, reaction_threads=threads,
                               time_weight=1.0 if fixed else 0.5)
    width = 1 / 2920 if fixed else vansjo_stress.DT
    for i in range(16 if fixed else 2):
        report = model.step(width)
        if not fixed or i >= 8:
            yield model.state, model.profiles['pH'].copy(), report


def _sediment(name):
    model = build_case('sediment', 3, 'batched_stiff')
    model.reaction_backend = name
    model.solve(verbose=False)
    return model


@pytest.fixture
def sparse_dispatches(monkeypatch):
    dispatcher = backend._dispatcher
    used = []

    def record(*args):
        run = dispatcher(*args)
        used.append('_sparse_factor' in run.py_func.__globals__)
        return run

    monkeypatch.setattr(backend, '_dispatcher', record)
    return used


def test_t7_sediment_matches_numpy(native, sparse_dispatches):
    reference, compiled = _sediment('numpy'), _sediment('compiled')
    assert sparse_dispatches and all(sparse_dispatches)
    _assert_engine(compiled.reaction_solver_stats)
    _parity({k: v.concentration for k, v in compiled.species.items()},
            {k: v.concentration for k, v in reference.species.items()})


def test_t7_sediment_streaming_reaction_amounts_match_numpy(native, sparse_dispatches):
    models = [build_case('sediment', 1, 'batched_stiff',
                         column_class=partial(Column, streaming=True, reaction_backend=name))
              for name in ('compiled', 'numpy')]
    compiled, reference = models
    for _ in range(3):
        actual, expected = [model.step(model.dt) for model in models]
        _assert_engine(actual.reaction_solver_stats)
        _parity(compiled.state, reference.state)
        _amount_parity(actual.reaction_amounts, expected.reaction_amounts)
    assert sparse_dispatches and all(sparse_dispatches)


@pytest.mark.parametrize('name', ['vansjo', 'vansjo-fixed', 'mls'])
def test_t7_streaming_matches_numpy(native, name):
    if name == 'mls':
        numpy_result = mls_wc.replay(mls_wc.build())
        native_result = mls_wc.replay(mls_wc.build(reaction_backend='compiled'))
    else:
        numpy_result = _vansjo(1, 'numpy', fixed=name.endswith('fixed'))
        native_result = _vansjo(1, fixed=name.endswith('fixed'))
    for (actual, ph, report), (ref, ref_ph, ref_report) in zip(native_result, numpy_result):
        _assert_engine(report.reaction_solver_stats)
        _parity(actual, ref)
        assert_allclose(ph, ref_ph, rtol=0, atol=1e-4)
        _amount_parity(report.reaction_amounts, ref_report.reaction_amounts)


def _report_values(value):
    if isinstance(value, Mapping):
        return {key: _report_values(item) for key, item in value.items()}
    if is_dataclass(value):
        return tuple(_report_values(getattr(value, field.name)) for field in fields(value))
    return value


def _trajectory_digest(threads):
    digest = sha256()
    mls = mls_wc.build(reaction_backend='compiled', reaction_threads=threads)
    for history in (_vansjo(threads), mls_wc.replay(mls)):
        for state, ph, report in history:
            _assert_engine(report.reaction_solver_stats)
            digest.update(pickle.dumps((state, ph, _report_values(report))))
    if threads == 1:
        with pytest.raises(ValueError, match='not initialized'):
            backend._import_numba().threading_layer()
    return digest.hexdigest()


def test_t8_determinism_in_fresh_processes_and_disk_cache(native, tmp_path):
    env = os.environ | {'NUMBA_CACHE_DIR': str(tmp_path), 'NUMBA_DEBUG_CACHE': '1'}
    cache = tmp_path / 'porousmedialab'
    old_schema = cache / '1'
    old_schema.mkdir(parents=True)
    legacy = old_schema / 'pml_ros3_legacy.py'
    legacy.write_text("raise AssertionError('schema-1 module loaded')\n")
    results = []
    for threads in (1, 4, 1, 4):
        command = f'from tests.test_reaction_backend import _trajectory_digest; print(_trajectory_digest({threads}))'
        completed = subprocess.run([sys.executable, '-c', command], env=env,
                                   text=True, capture_output=True)
        assert completed.returncode == 0, completed.stderr
        results.append(completed.stdout)
    assert len({result.splitlines()[-1] for result in results}) == 1
    for mode, output in zip(('serial', 'parallel'), results[2:]):
        hits = [line for line in output.splitlines()
                if '[cache] data loaded' in line and f'.integrate_{mode}-' in line]
        assert len(hits) == 2, output
    assert len(list((cache / '2').glob('pml_ros3_*.py'))) == 2
    assert list(old_schema.iterdir()) == [legacy]


def test_general_power_disk_cache_reloads_in_fresh_process(native, tmp_path):
    script = """
from numpy.testing import assert_allclose
from tests.test_reaction_backend import _assert_engine, _batch

model = _batch('8 ** A', initial=-1.42)
reference = _batch('8 ** A', initial=-1.42, backend_name='numpy')
_assert_engine(model.step(.01).reaction_solver_stats)
reference.step(.01)
assert_allclose(model.state['A'], reference.state['A'], rtol=2e-15, atol=0)
print(model.state['A'].tobytes().hex())
"""
    env = os.environ | {'NUMBA_CACHE_DIR': str(tmp_path), 'NUMBA_DEBUG_CACHE': '1'}
    cold, warm = [subprocess.run([sys.executable, '-c', script], env=env,
                                 text=True, capture_output=True) for _ in range(2)]
    for run in (cold, warm):
        assert run.returncode == 0, run.stderr
    assert re.search(r'\[cache\] data saved .*\.integrate_serial-', cold.stdout)
    assert re.search(r'\[cache\] data loaded .*\.integrate_serial-', warm.stdout)
    assert '[cache] data saved' not in warm.stdout
    assert cold.stdout.splitlines()[-1] == warm.stdout.splitlines()[-1]


def test_t8_serial_dispatch_does_not_call_parallel_api(native, monkeypatch):
    numba = backend._import_numba()
    model = _batch('-0.18*A')

    def unexpected(*args):
        pytest.fail('Serial execution touched the Numba threading API')

    monkeypatch.setattr(numba, 'get_num_threads', unexpected)
    monkeypatch.setattr(numba, 'set_num_threads', unexpected)
    backend.prepare(model)
    model.step(.01)
    _assert_engine(model.reaction_solver_stats)


@pytest.mark.parametrize('fails', [False, True])
def test_t8_parallel_restores_mask(native, monkeypatch, fails):
    numba = backend._import_numba()
    if numba.config.NUMBA_NUM_THREADS < 2:
        pytest.skip('Numba thread capacity cannot exercise a distinct mask')
    model = _batch('-0.18*A', reaction_threads=2)
    original = backend._dispatcher
    previous = numba.get_num_threads()

    def dispatch(*args):
        run = original(*args)

        def check_mask(*run_args):
            assert numba.get_num_threads() == 2
            if fails:
                raise RuntimeError('dispatcher failed')
            return run(*run_args)

        return check_mask

    monkeypatch.setattr(backend, '_dispatcher', dispatch)
    numba.set_num_threads(1)
    try:
        if fails:
            with pytest.raises(RuntimeError, match='dispatcher failed'):
                model.step(.01)
        else:
            _assert_engine(model.step(.01).reaction_solver_stats)
        assert numba.get_num_threads() == 1
    finally:
        numba.set_num_threads(previous)


def test_t8_cache_evicts_least_recently_used_module(native, monkeypatch, tmp_path):
    monkeypatch.setenv('NUMBA_CACHE_DIR', str(tmp_path))
    numba = backend._import_numba()
    topologies = [_lower_batch(f'{175 + i / 123}*A') for i in range(backend._CACHE_SIZE + 1)]
    runs = [backend._dispatcher(numba, topology, False) for topology in topologies[:-1]]
    assert backend._dispatcher(numba, topologies[0], False) is runs[0]
    newest = backend._dispatcher(numba, topologies[-1], False)
    names = {module.__name__ for module in backend._CACHE.values()}
    assert len(names) == backend._CACHE_SIZE
    evicted = runs[1].py_func.__module__
    assert evicted not in names and evicted not in sys.modules
    assert {runs[0].py_func.__module__, newest.py_func.__module__} <= names


def _lower_batch(expression):
    model = _batch(expression)
    return backend._lowering(model, model_program(model))


def test_t8_source_cache_replacement_is_atomic(monkeypatch, tmp_path):
    monkeypatch.setenv('NUMBA_CACHE_DIR', str(tmp_path))
    path = backend._cache_file('concurrent', 'original')
    content = ('serial\n' * 9000, 'parallel\n' * 11000)
    both_ready, release = Barrier(3), Event()
    replace = os.replace

    def wait_to_replace(source, target):
        both_ready.wait(timeout=10)
        assert release.wait(timeout=10)
        replace(source, target)

    monkeypatch.setattr(backend.os, 'replace', wait_to_replace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        writers = [pool.submit(backend._cache_file, 'concurrent', source) for source in content]
        try:
            both_ready.wait(timeout=10)
            assert path.read_text() == 'original'
        finally:
            release.set()
        assert all(writer.result(timeout=10) == path for writer in writers)
    assert path.read_text() in content
    assert list(path.parent.iterdir()) == [path]


def test_t8_warm_dispatch_does_not_wait_on_unrelated_cold_build(native, monkeypatch, tmp_path):
    monkeypatch.setenv('NUMBA_CACHE_DIR', str(tmp_path))
    numba = backend._import_numba()
    warm = _lower_batch('0.79264*A')
    cold = _lower_batch('0.82254*A')
    known = backend._dispatcher(numba, warm, False)
    started, release = Event(), Event()
    original = backend._compile_dispatcher
    attempts = []

    def paused(*args):
        attempts.append(args)
        started.set()
        assert release.wait(timeout=15)
        return original(*args)

    monkeypatch.setattr(backend, '_compile_dispatcher', paused)
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = pool.submit(backend._dispatcher, numba, cold, False)
        try:
            assert started.wait(timeout=10)
            duplicate = pool.submit(backend._dispatcher, numba, cold, False)
            ready = pool.submit(backend._dispatcher, numba, warm, False)
            assert ready.result(timeout=5) is known
        finally:
            release.set()
        assert pending.result(timeout=30) is duplicate.result(timeout=30)
    assert len(attempts) == 1


@pytest.mark.skipif(not hasattr(os, 'fork'), reason='fork is unavailable')
def test_t8_fork_resets_inherited_cache_locks(native, monkeypatch, tmp_path):
    monkeypatch.setenv('NUMBA_CACHE_DIR', str(tmp_path))
    script = """
import os
from threading import Event, Lock, Thread
from porousmedialab import Batch, reaction_backend as backend

model = Batch(1, .01, 'batched_stiff', streaming=True, reaction_backend='compiled')
model.add_species('A', 1.)
model.dcdt['A'] = '0.8274*A'
backend.prepare(model)

build, held, release = Lock(), Event(), Event()
backend._BUILD_LOCKS['in-flight'] = build
def hold_locks():
    with backend._CACHE_LOCK, build:
        held.set()
        release.wait(10)

worker = Thread(target=hold_locks)
worker.start()
assert held.wait(5)
child = os.fork()
if child == 0:
    if 'in-flight' in backend._BUILD_LOCKS or not backend._CACHE_LOCK.acquire(timeout=1):
        os._exit(1)
    backend._CACHE_LOCK.release()
    report = model.step(.01)
    os._exit(0 if report.reaction_solver_stats.last_backend == 'compiled' else 1)
try:
    _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 0
finally:
    release.set()
    worker.join()
"""
    subprocess.run([sys.executable, '-c', script], check=True, timeout=30)


def test_t8_cache_identity_includes_tableau_and_template(native, monkeypatch, tmp_path):
    monkeypatch.setenv('NUMBA_CACHE_DIR', str(tmp_path))
    expression = '0.6365*A'
    original = _batch(expression)
    backend.prepare(original)
    _assert_engine(original.step(.01).reaction_solver_stats)

    monkeypatch.setattr(rosenbrock, '_M2', 0.1)
    changed, expected = _batch(expression), _batch(expression, backend_name='numpy')
    _assert_engine(changed.step(.01).reaction_solver_stats)
    expected.step(.01)
    assert_allclose(changed.state['A'], expected.state['A'], rtol=0, atol=1e-14)
    assert not np.array_equal(changed.state['A'], original.state['A'])
    assert len(list(tmp_path.rglob('pml_ros3_*.py'))) == 2

    monkeypatch.setattr(_ros3_numba, 'SOURCE', _ros3_numba.SOURCE + '\n# Changed template\n')
    backend.prepare(_batch(expression))
    assert len(list(tmp_path.rglob('pml_ros3_*.py'))) == 3


def test_unwritable_cache_uses_memory(native, monkeypatch, tmp_path):
    blocked = tmp_path / 'not-a-directory'
    blocked.touch()
    monkeypatch.setenv('NUMBA_CACHE_DIR', str(blocked))
    assert backend.engine_info()['cache_dir'] is None
    model = _batch('-0.193*A')
    backend.prepare(model)
    model.step(.01)
    _assert_engine(model.reaction_solver_stats)


@pytest.mark.parametrize('cache_env', ['NUMBA_CACHE_DIR', 'XDG_CACHE_HOME', None])
def test_cache_with_unavailable_home_directory(native, isolated_cache, monkeypatch, tmp_path, cache_env):
    def no_home():
        raise RuntimeError('Could not determine home directory.')

    monkeypatch.setattr(Path, 'home', no_home)
    for name in ('NUMBA_CACHE_DIR', 'XDG_CACHE_HOME'):
        monkeypatch.delenv(name, raising=False)
    if cache_env:
        monkeypatch.setenv(cache_env, str(tmp_path))
    expected = tmp_path / 'porousmedialab' / backend.reaction_lowering._SCHEMA if cache_env else None
    assert backend.engine_info()['cache_dir'] == (str(expected.resolve()) if expected else None)
    model = _batch('-0.194*A')
    _assert_engine(model.step(.01).reaction_solver_stats)
    if expected is not None:
        assert len(list(expected.glob('pml_ros3_*.py'))) == 1


@pytest.fixture
def numba_disk_cache(native, monkeypatch, tmp_path):
    numba = backend._import_numba()
    previous_env = os.environ.get('NUMBA_CACHE_DIR')
    # Earlier environment patches may have ended since Numba last reloaded.
    numba.config.reload_config()
    previous_config = numba.config.CACHE_DIR
    try:
        with monkeypatch.context() as patch:
            patch.setenv('NUMBA_CACHE_DIR', str(tmp_path))
            numba.config.reload_config()
            yield numba
    finally:
        numba.config.reload_config()
        assert os.environ.get('NUMBA_CACHE_DIR') == previous_env
        assert numba.config.CACHE_DIR == previous_config


def test_second_dispatcher_uses_memory_on_disk_cache_error(numba_disk_cache, isolated_cache, tmp_path):
    numba = numba_disk_cache
    model = _batch('-0.195*A')
    _assert_engine(model.step(.01).reaction_solver_stats)
    lowering = backend._lowering(model, model_program(model))
    serial = backend._dispatcher(numba, lowering, False)
    module = sys.modules[serial.py_func.__module__]
    # A directory at the index path produces an OSError even when tests run as root.
    blocked = Path(module.integrate_parallel._cache._cache_file._index_path)
    assert blocked.is_relative_to(tmp_path.resolve())
    blocked.mkdir()
    model.reaction_threads = 2
    _assert_engine(model.step(.01).reaction_solver_stats)
    parallel = backend._dispatcher(numba, lowering, True)
    assert parallel.py_func.__code__.co_filename.startswith('<')
    assert backend._dispatcher(numba, lowering, False) is serial
    model.reaction_threads = 1
    _assert_engine(model.step(.01).reaction_solver_stats)


def test_second_dispatcher_rolls_back_after_cache_save_and_memory_failure(
        numba_disk_cache, isolated_cache, monkeypatch):
    numba = numba_disk_cache
    lowering = _lower_batch('-0.196*A')
    serial = backend._dispatcher(numba, lowering, False)
    key, = backend._CACHE
    name = serial.py_func.__module__
    previous = sys.modules[name]
    dirty = previous.integrate_parallel
    observed = []
    compile_dispatcher = backend._compile_dispatcher

    def fail_save(*args):
        assert dirty.signatures
        observed.append(backend._cached_dispatcher(key, True)[1])
        raise OSError('disk cache save failed')

    def fail_memory_retry(engine, module, parallel):
        if module is not previous and parallel:
            raise OSError('memory retry failed')
        return compile_dispatcher(engine, module, parallel)

    with monkeypatch.context() as patch:
        patch.setattr(dirty._cache, 'save_overload', fail_save)
        patch.setattr(backend, '_compile_dispatcher', fail_memory_retry)
        with pytest.raises(backend._Unavailable, match='memory retry failed'):
            backend._dispatcher(numba, lowering, True)

    assert sys.modules.get(name) is previous
    assert backend._dispatcher(numba, lowering, False) is serial
    assert observed == [None]
    assert backend._dispatcher(numba, lowering, True) is not dirty


@pytest.fixture
def isolated_cache(monkeypatch):
    prior_modules = {module.__name__: module for module in backend._CACHE.values()}
    cache = OrderedDict()
    monkeypatch.setattr(backend, '_CACHE', cache)
    yield
    for module in cache.values():
        sys.modules.pop(module.__name__, None)
    sys.modules.update(prior_modules)


def _setup_bytes(model):
    state = vars(model).copy()
    state['species'] = {
        name: {key: id(value) if key == 'AL_lu' else value for key, value in species.items()}
        for name, species in model.species.items()
    }
    return pickle.dumps(state)


@pytest.mark.parametrize('case', ['batch-solve', 'batch-step', 'batch-acid', 'vansjo', 'mls', 'column-phase'])
def test_t9_prepare_reuses_first_run_kernel_without_mutating_model(native, isolated_cache, monkeypatch,
                                                                  tmp_path, case):
    monkeypatch.setenv('NUMBA_CACHE_DIR', str(tmp_path))
    original = backend._dispatcher
    seen = []

    def dispatcher(numba, lowering, parallel):
        run = original(numba, lowering, parallel)
        seen.append((lowering.key, run, parallel))
        return run

    monkeypatch.setattr(backend, '_dispatcher', dispatcher)
    model = _prepare_case(case)
    before = _setup_bytes(model)
    backend.prepare(model)
    assert _setup_bytes(model) == before
    assert len(seen) == 1
    if model.streaming:
        model.step(model.dt)
    else:
        model.solve(verbose=False)
    _assert_engine(model.reaction_solver_stats)
    assert len(seen) > 1 and len(set(seen)) == 1
    assert len(seen[0][1].signatures) == 1
    assert seen[0][2] is (case == 'column-phase')
    assert len(list(tmp_path.rglob('pml_ros3_*.py'))) == 1


def _prepare_case(case):
    if case == 'column-phase':
        model = _phase_column('compiled')
        model.reaction_threads = 2
        return model
    if case == 'batch-step':
        return _batch('-0.6873*A + TIME')
    if case == 'batch-acid':
        model = _batch('0.032*A*pH')
        model.add_species('HAc', 0.1)
        model.add_species('Ac', 0.0)
        model.add_acid(['HAc', 'Ac'], pKa=[4.76], charge=0)
        return model
    if case == 'mls':
        return mls_wc.build(reaction_backend='compiled')
    if case == 'vansjo':
        model = build_case('vansjo', 1, 'batched_stiff')
        model.reaction_backend = 'compiled'
        return model
    model = Batch(.01, .01, 'batched_stiff', reaction_backend='compiled')
    model.add_species('A', 1.0)
    model.dcdt['A'] = '-0.4837*A'
    return model


def test_t9_live_phase_and_acid_base_bindings_reuse_engine(native, monkeypatch):
    seen = []
    original = backend._dispatcher

    def dispatcher(numba, lowering, parallel):
        run = original(numba, lowering, parallel)
        seen.append((lowering.key, run))
        return run

    monkeypatch.setattr(backend, '_dispatcher', dispatcher)
    model = mls_wc.build(reaction_backend='compiled')
    days = list(mls_wc.replay(model))
    assert len(seen) == 5 and len(set(seen)) == 1
    assert not np.array_equal(days[0][1], days[-1][1])
    model = _phase_column('compiled')
    for day in range(3):
        model.A.theta[:] *= .95
        model.Sm.density = 1.1 * model.Sm.density
        model.set_constants(k=.4 + day/10, gain=np.linspace(1., 2. + day, model.N))
        report = model.step(.01)
        assert abs(sum(report.reaction_amounts.values())) < 2e-13
    assert len(seen) == 8 and len(set(seen[-3:])) == 1
    assert all(len(run.signatures) == 1 for _, run in seen)


def _phase_column(name):
    model = Column(1, .25, 1, .01, ode_method='batched_stiff', streaming=True,
                   reaction_backend=name)
    model.add_species(.7, 'A', .02, 1.5, 0, 'flux', 0, 'flux', phase='aqueous')
    model.add_species(.3, 'Sm', init_conc=.2, mobile=False, phase='solid', density=2.65)
    model.constants.update(k=.4, gain=np.ones(model.N))
    model.add_rate('Rp', 'k*gain*A')
    model.add_rate('Rd', '0.4*Sm', per='Sm')
    model.dcdt.update(A='-Rp + Rd', Sm='Rp - Rd')
    return model


def _raw_integration(model, initial, *, native_route):
    program = model_program(model)
    constants = model._expression_constants()
    if native_route:
        return backend.integrate(model, program, initial, constants, rosenbrock._Work())
    return rosenbrock.integrate(program, initial, model.dt, constants, rtol=model.rtol,
                                atol=model.atol, max_attempts=model.ode_max_substeps)


@pytest.mark.parametrize('case', ['round', 'initial', 'limit'])
def test_t10_failure_order_and_exact_numpy_message(native, case):
    model = _batch('where(K > 0, -K*A, log(-1))', ode_max_substeps=1, reaction_threads=4)
    model.constants['K'] = np.array([1e6, 1e6 if case == 'limit' else -1.0, 2., 2.])
    y = np.ones((1, 4))
    if case == 'initial':
        y[0, -1] = np.nan
    expected_node = {'round': 'nonfinite_base_rhs at node 1', 'initial': 'nonfinite_initial_state at node 3',
                     'limit': 'attempt_limit at node 0'}[case]
    messages = []
    for native_route in (False, True):
        with pytest.raises(desolver.ODESolverError, match=expected_node) as caught:
            _raw_integration(model, y, native_route=native_route)
        messages.append(str(caught.value))
    assert len(set(messages)) == 1


def test_t10_nonfinite_initial_state_precedes_hoist_errors(native):
    model = _batch('A + K**-1')
    model.constants['K'] = np.arange(1, model.N + 1)
    y = np.array([[1.0, np.nan, 2.0, np.inf]])
    with pytest.raises(desolver.ODESolverError, match='nonfinite_initial_state at node 1') as expected:
        _raw_integration(model, y, native_route=False)
    with pytest.raises(desolver.ODESolverError) as actual:
        _raw_integration(model, y, native_route=True)
    assert str(actual.value) == str(expected.value)


def test_t10_width_failure_wins_same_round_before_rhs_refresh():
    failures = np.array([[4, 2, 1, 0, 0], [3, 2, 0, 0, 0], [3, 3, 0, 0, 0]], dtype=np.int64)
    clocks = np.array([[.25, .1], [.25, 1e-20], [.5, 1e-20]])
    # NumPy checks every active node's width before refreshing any node.
    with pytest.raises(desolver.ODESolverError, match='step_underflow at node 1'):
        backend._raise_failure(failures, clocks, .75)


def test_t10_competing_nonfinite_jacobian_entries_are_reported_node_then_row_major(native):
    model = _batch('1 + sqrt(B)', reaction_threads=4)
    model.add_species('B', 0.0)
    model.dcdt['B'] = '1 + sqrt(A) + sqrt(B)'
    initial = np.array([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
    for native_route in (False, True):
        with pytest.raises(rosenbrock.SingularTangent) as caught:
            _raw_integration(model, initial, native_route=native_route)
        failure = caught.value
        assert (failure.node, failure.row, failure.column) == (0, 0, 1)


def test_t10_failed_step_preserves_committed_state_and_stats(native):
    model = _batch('-K*A', ode_max_substeps=1)
    model.constants['K'] = 1.0
    model.step(.01)
    model.set_constants(K=np.array([1.0, 1e6, 1.0, 1.0]))
    before = pickle.dumps(model.get_state())
    stats = model.reaction_solver_stats
    with pytest.raises(desolver.ODESolverError, match='attempt_limit at node 1'):
        model.step(.01)
    assert pickle.dumps(model.get_state()) == before
    assert model.reaction_solver_stats == stats
    assert model.step_index == 1 and model.current_time == .01


def test_t10_singular_jacobian_restarts_numpy_then_scipy(native):
    initial = np.array([1.0, -0.0, 2.0, 3.0])
    model = _batch('1 + sqrt(A)', initial=initial)
    reference = _batch('1 + sqrt(A)', initial=initial, backend_name='numpy')
    with pytest.warns(desolver.ReactionFallbackWarning, match='singular_analytical_jacobian'):
        expected = reference.step(.01)
    with pytest.warns(desolver.ReactionFallbackWarning) as caught:
        actual = model.step(.01)
    assert [warning.category for warning in caught] == [desolver.ReactionBackendWarning,
                                                         desolver.ReactionFallbackWarning]
    assert str(caught[0].message) == (
        "batched_stiff: compiled reaction backend found a nonfinite analytical Jacobian at dcdt['A'] "
        "(node 1, Jacobian entry (0, 0)). Using NumPy ROS3.")
    stats = model.reaction_solver_stats
    assert stats.last_backend_fallback == "compiled_singular_analytical_jacobian at dcdt['A']"
    assert stats.last_fallback_reason == "singular_analytical_jacobian at dcdt['A']"
    assert (stats.backend_calls, stats.fallback_calls, stats.last_route) == (0, 1, 'scipy/LSODA')
    assert stats.last_backend is expected.reaction_solver_stats.last_backend is None
    _assert_bytes(model.state, reference.state)
    _assert_bytes(actual.reaction_amounts, expected.reaction_amounts)


def test_t10_compiled_only_singular_jacobian_restarts_full_numpy_interval(native, monkeypatch):
    def singular(*args):
        raise rosenbrock.SingularTangent(1, 0, 0)

    monkeypatch.setattr(backend, 'integrate', singular)
    initial = np.array([1.0, 2.0, 3.0, 4.0])
    model = _batch('-2*A', initial=initial)
    reference = _batch('-2*A', initial=initial, backend_name='numpy')
    expected = reference.step(.01)
    with pytest.warns(desolver.ReactionBackendWarning, match='nonfinite analytical Jacobian') as caught:
        actual = model.step(.01)
    assert [warning.category for warning in caught] == [desolver.ReactionBackendWarning]
    stats = actual.reaction_solver_stats
    assert (stats.last_route, stats.last_backend, stats.backend_calls, stats.fallback_calls) == (
        'ros3', 'numpy', 0, 0)
    assert stats.last_backend_fallback == "compiled_singular_analytical_jacobian at dcdt['A']"
    _assert_bytes(model.state, reference.state)
    _assert_bytes(actual.reaction_amounts, expected.reaction_amounts)


def test_t10_attempt_controller_caps_retries_and_refreshes_after_accept(native):
    model = _batch('-K*A*A', dt=.25, rtol=1e-3, atol=1e-6)
    model.constants['K'] = np.array([1., 5., 10., 25.])
    inputs = np.ones((1, model.N))
    numpy_y, numpy_work = _raw_integration(model, inputs, native_route=False)
    native_y, compiled_work = _raw_integration(model, inputs, native_route=True)
    assert numpy_work.node_rejected > 0
    assert compiled_work == rosenbrock._Work(
        **(vars(numpy_work) | {'rhs_calls': numpy_work.rhs_node_evals,
                              'jac_calls': numpy_work.jac_node_evals}))
    assert_allclose(native_y, numpy_y, rtol=0, atol=3e-15)


def test_t10_rejection_cap_applies_to_a_barely_rejected_attempt(native):
    model = _batch('-K*A*A', dt=.25, ode_max_substeps=1)
    model.constants['K'] = 2.965963500809601
    # The first error norm is about 1.054, so the unconstrained factor is >0.85.
    match = 'attempt_limit at node 0, t=0, h=0.21249999999999999, dt=0.25'
    with pytest.raises(desolver.ODESolverError, match=re.escape(match)):
        _raw_integration(model, np.ones((1, model.N)), native_route=True)


@pytest.mark.parametrize('mode', ['auto', 'sparse'])
def test_t11_closed_network_conserves_elements(native, monkeypatch, mode):
    monkeypatch.setattr(backend, '_STAGE_LU', mode)
    model = _batch('-r1', rtol=1e-7, atol=1e-10)
    for name in ('B', 'C', 'D', 'E'):
        model.add_species(name, 1.0)
    model.rates.update(r1='10*A', r2='30*B', forward='3*D', reverse='8*E')
    model.dcdt.update(B='r1-r2', C='r2', D='reverse-forward', E='forward-reverse')
    for _ in range(100):
        report = model.step(.01)
        for group in ('ABC', 'DE'):
            assert_allclose(sum(report.reaction_amounts[name] for name in group), 0, rtol=0, atol=1e-12)
    assert_allclose(sum(model.state[name] for name in 'ABC'), 3, rtol=1e-12)
    assert_allclose(model.state['D'] + model.state['E'], 2, rtol=1e-12)
    _assert_engine(model.reaction_solver_stats)


@pytest.mark.parametrize('splitting', ['lie', 'strang'])
def test_t12_checkpoint_retry_widths_and_rollback(native, splitting):
    model = Column(1, .25, 1, .04, ode_method='batched_stiff', reaction_backend='compiled',
                   streaming=True, splitting=splitting, negative_policy='raise')
    model.add_species(.7, 'A', .02, 1.0, 0, 'flux', 0, 'flux')
    model.constants['k'] = 1.0
    model.dcdt['A'] = '-k'
    model.step(.04)
    checkpoint = model.get_state()
    model.set_constants(k=100.0)
    with pytest.raises(NegativeConcentrationError):
        model.step(.04)
    assert pickle.dumps(checkpoint) == pickle.dumps(model.get_state())
    model.set_constants(k=2.0)
    for width in (.02, .01, .005):
        first = model.step(width)
        after = model.state
        model.set_state(checkpoint)
        second = model.step(width)
        _assert_bytes(model.state, after)
        _assert_bytes(first.reaction_amounts, second.reaction_amounts)
        assert first.reaction_solver_stats == second.reaction_solver_stats
        model.set_state(checkpoint)


def test_t12_unexpected_native_error_rolls_back_both_strang_halves(native, monkeypatch):
    model = Column(1, .25, 1, .04, ode_method='batched_stiff', reaction_backend='compiled',
                   streaming=True, splitting='strang')
    model.add_species(.7, 'A', .02, [1.0, .9, .8, .7, .6], 0, 'flux', 0, 'flux')
    model.dcdt['A'] = '-0.3817*A'
    model.step(.04)
    checkpoint = model.get_state()
    original, completed = backend._dispatcher, []
    error = ValueError('unexpected native runtime error')

    def dispatcher(*args):
        run = original(*args)

        def fail_second_half(*args):
            run(*args)
            completed.append(args[1])
            if len(completed) == 2:
                raise error

        return fail_second_half

    with monkeypatch.context() as patch:
        patch.setattr(backend, '_dispatcher', dispatcher)
        with pytest.raises(ValueError) as caught:
            model.step(.02)
    assert caught.value is error and completed == [.01, .01]
    assert pickle.dumps(checkpoint) == pickle.dumps(model.get_state())
    first = model.step(.02)
    _assert_engine(first.reaction_solver_stats)
    after = model.state
    model.set_state(checkpoint)
    replayed = model.step(.02)
    _assert_bytes(model.state, after)
    assert pickle.dumps(_report_values(first)) == pickle.dumps(_report_values(replayed))


@pytest.mark.parametrize('policy', ['clip', 'allow'])
def test_t12_native_endpoint_uses_existing_negative_commit_policy(native, policy):
    model = Batch(1, .1, 'batched_stiff', streaming=True, reaction_backend='compiled',
                  negative_policy=policy)
    model.add_species('A', .25)
    model.dcdt['A'] = '-5.0'
    report = model.step(.1)
    _assert_engine(report.reaction_solver_stats)
    assert_allclose(report.reaction_amounts['A'], -.5, rtol=0, atol=1e-14)
    assert report.clamp_count == int(policy == 'clip')
    assert_allclose(model.state['A'], 1e-16 if policy == 'clip' else -.25, rtol=0, atol=1e-14)


def _assert_live_params_match_oracle(model):
    _, program, _ = model._batched_program()
    lowering = backend._lowering(model, program)
    constants = model._reaction_constants()
    actual_p, actual_g = backend._live_params(model, lowering, constants, model.N)
    oracle_p, oracle_g = lowering.params(constants, model.N)
    assert actual_p.dtype == oracle_p.dtype and actual_p.shape == oracle_p.shape
    assert actual_p.tobytes() == oracle_p.tobytes()
    assert actual_g.dtype == oracle_g.dtype and actual_g.shape == oracle_g.shape
    assert actual_g.tobytes() == oracle_g.tobytes()


def _build_live_param_model(kind, coupling, *, backend_name='compiled', with_acid=True):
    dt = 0.01
    if kind == 'batch':
        model = Batch(1.0, dt, 'batched_stiff', N=1, streaming=True,
                      reaction_backend=backend_name, ph_coupling=coupling)
        model.add_species('A', 1.2)
        if with_acid:
            model.add_species('DIC', 2.0)
            model.add_species('Bg', -1.0, allow_negative=True)
        a_init = np.array([0.3])
    else:
        model = Column(1.0, 0.25, 1.0, dt, ode_method='batched_stiff', streaming=True,
                       reaction_backend=backend_name, ph_coupling=coupling)
        model.add_species(0.7, 'A', 0.02, np.linspace(1.0, 1.4, model.N),
                          1.0, 'dirichlet', 0.0, 'flux')
        if with_acid:
            model.add_species(0.7, 'DIC', 0.02, np.full(model.N, 2.0),
                              2.0, 'dirichlet', 0.0, 'flux')
            model.add_species(0.7, 'Bg', 0.02, np.full(model.N, -1.0),
                              -1.0, 'dirichlet', 0.0, 'flux', allow_negative=True)
        a_init = np.linspace(0.2, 0.6, model.N)
    if with_acid:
        model.add_acid(['CO2aq', 'HCO3', 'CO3'], [6.3, 10.3], total='DIC')
        model.add_background_charge('Bg')
        model.add_water_diagnostics()
        model.set_acid_base_constants(conc_to_molar=1e-3)
    model.constants['k'] = 0.5
    model.constants['a'] = a_init.copy()
    if with_acid:
        model.rates['decay'] = 'a * A + 1e-3 * HCO3'
        model.dcdt['A'] = '-decay - k * A'
        model.dcdt['DIC'] = '0.1 * decay'
        model.dcdt['Bg'] = '0.0'
    else:
        model.dcdt['A'] = 'k * A - a * A'
    return model


def _apply_live_param_mutation(model, mutation):
    n = model.N
    if mutation == 'rebind_scalar':
        model.constants['k'] = 2.0
    elif mutation == 'negative_zero':
        model.constants['k'] = -0.0
    elif mutation == 'inplace_element':
        model.constants['a'][-1] += 1e-12
    elif mutation == 'inplace_copyto':
        np.copyto(model.constants['a'], np.linspace(0.4, 0.8, n))
    elif mutation == 'inplace_slice':
        model.constants['a'][:] = np.linspace(0.5, 0.9, n)
    elif mutation == 'inplace_fill':
        model.constants['a'].fill(0.45)
    elif mutation == 'set_constants_scalar':
        model.set_constants(k=1.75)
    elif mutation == 'set_constants_array':
        model.set_constants(a=np.linspace(0.15, 0.55, n))
    elif mutation == 'set_acid_base_constants':
        model.set_constants(pKa={'DIC': [6.1, 10.1]}, pKw=13.8, conc_to_molar=2e-3)
    elif mutation == 'set_acid_base_method':
        model.set_acid_base_constants(pKa={'DIC': [6.2, 10.2]}, pKw=13.9, conc_to_molar=1.5e-3)
    elif mutation == 'speciation_refresh':
        mapping = {name: model.profiles[name].copy() for name in model._physical_species()}
        mapping['DIC'] = mapping['DIC'] + 0.3
        mapping['Bg'] = mapping['Bg'] - 0.15
        model.set_state(mapping)
    elif mutation == 'structural_rate_dcdt':
        model.rates['decay'] = '(1.2 * k + a) * A + 1e-3 * HCO3'
        model.dcdt['A'] = '-1.1 * decay'
    elif mutation == 'structural_policy':
        model.non_negative_rates = True
        model.negative_policy = 'allow'
    elif mutation == 'structural_species_function':
        model.functions['scale'] = '2.0 * k'
        if isinstance(model, Column):
            model.add_species(0.7, 'B', 0.02, np.full(n, 0.5), 0.5, 'dirichlet', 0.0, 'flux')
        else:
            model.add_species('B', 0.5)
        model.dcdt['B'] = '0.05 * scale * A'
    elif mutation == 'structural_add_reaction':
        model.add_reaction('mineralization', 'A -> DIC', '0.02 * A')
    elif mutation == 'backend_switch':
        model.reaction_backend = 'numpy'
        assert 'reaction_params' not in model.dynamic_functions
        model.reaction_backend = 'compiled'
    elif mutation == 'ode_method_and_reset':
        model.ode_method = 'scipy'
        model.ode_method = 'batched_stiff'
        model.reset()
        model.constants['k'] = 1.25
    elif mutation == 'transport_update':
        model.species['A']['bc_top_value'] = 1.6
        model.species['A']['D'] = 0.03
        model.species['A']['theta'] = np.full(n, 0.65)
        model.update_diffusion('A', 0.035)
    elif mutation == 'phase_bindings':
        model.species['S']['theta'] = np.full(n, 0.35)
        model.species['S']['density'] = 2.4
        model._refresh_phase_factors()
    else:
        raise AssertionError(f'Unknown mutation {mutation!r}')


@pytest.mark.parametrize('kind', ['batch', 'column'])
@pytest.mark.parametrize('coupling', ['operator_split', 'implicit'])
@pytest.mark.parametrize('mutation', [
    'rebind_scalar',
    'negative_zero',
    'inplace_element',
    'inplace_copyto',
    'inplace_slice',
    'inplace_fill',
    'set_constants_scalar',
    'set_constants_array',
    'set_acid_base_constants',
    'set_acid_base_method',
    'speciation_refresh',
    'structural_rate_dcdt',
    'structural_policy',
    'structural_species_function',
    'structural_add_reaction',
    'backend_switch',
    'ode_method_and_reset',
    'transport_update',
    'phase_bindings',
])
def test_live_params_matches_uncached_after_every_mutation(kind, coupling, mutation):
    if mutation in ('transport_update', 'phase_bindings') and kind != 'column':
        pytest.skip('Column-only mutation')
    if mutation == 'phase_bindings' and coupling != 'operator_split':
        pytest.skip('Phase binding mutation covered on operator_split Column')

    compiled = backend.available()
    bname = 'compiled' if compiled else 'numpy'

    def make():
        if mutation == 'phase_bindings':
            m = Column(1.0, 0.25, 1.0, 0.01, ode_method='batched_stiff', streaming=True,
                       reaction_backend=bname)
            m.add_species(0.7, 'A', 0.02, np.full(m.N, 1.0), 1.0, 'dirichlet', 0.0, 'flux')
            m.add_species(0.3, 'S', 0.0, np.full(m.N, 2.0), 0.0, 'flux', 0.0, 'flux',
                          phase='solid', density=2.6, int_transport=False)
            m.constants['k'] = 0.2
            m.add_reaction('dissolve', 'S -> A', 'k * S', per='solid')
            return m
        m = _build_live_param_model(kind, coupling, backend_name=bname, with_acid=True)
        if mutation == 'negative_zero':
            m.constants['k'] = 0.0
        return m

    model = make()
    if mutation in ('structural_rate_dcdt', 'structural_species_function', 'structural_add_reaction'):
        # Structural edits are only legal before streaming starts.
        _assert_live_params_match_oracle(model)
        assert 'reaction_params' in model.dynamic_functions
        _apply_live_param_mutation(model, mutation)
        _assert_live_params_match_oracle(model)
        fresh = make()
        _apply_live_param_mutation(fresh, mutation)
        if compiled:
            r_model = model.step(0.01)
            r_fresh = fresh.step(0.01)
            _assert_bytes(model.state, fresh.state)
            _assert_bytes(r_model.reaction_amounts, r_fresh.reaction_amounts)
        return

    model.step(0.01)
    if not compiled:
        _assert_live_params_match_oracle(model)
    assert 'reaction_params' in model.dynamic_functions

    if mutation == 'set_constants_array':
        # Pre-own the constant array so the second set_constants writes in place.
        model.set_constants(a=np.linspace(0.25, 0.65, model.N))
        model.step(0.01)
        if not compiled:
            _assert_live_params_match_oracle(model)

    if mutation == 'negative_zero':
        # Confirm +0.0 is cached before flipping to -0.0.
        _assert_live_params_match_oracle(model)
        _, prog, _ = model._batched_program()
        k_idx = backend._lowering(model, prog).constant_names.index('k')
        stored_before = model.dynamic_functions['reaction_params'][2][k_idx]
        assert stored_before == 0.0 and math.copysign(1.0, stored_before) > 0

    _apply_live_param_mutation(model, mutation)
    _assert_live_params_match_oracle(model)
    if mutation == 'negative_zero':
        _, prog, _ = model._batched_program()
        k_idx = backend._lowering(model, prog).constant_names.index('k')
        stored_k = model.dynamic_functions['reaction_params'][2][k_idx]
        assert stored_k == 0.0 and math.copysign(1.0, stored_k) < 0

    if compiled:
        fresh = make()
        if mutation != 'ode_method_and_reset':
            fresh.step(0.01)
            if mutation == 'set_constants_array':
                fresh.set_constants(a=np.linspace(0.25, 0.65, fresh.N))
                fresh.step(0.01)
        _apply_live_param_mutation(fresh, mutation)
        # Clear fresh memo so it packs uncached from scratch.
        fresh.dynamic_functions.pop('reaction_params', None)
        r_model = model.step(0.01)
        r_fresh = fresh.step(0.01)
        _assert_bytes(model.state, fresh.state)
        _assert_bytes(r_model.reaction_amounts, r_fresh.reaction_amounts)
        assert r_model.reaction_solver_stats == r_fresh.reaction_solver_stats


def test_live_params_distinguishes_int_float_and_bool_types(monkeypatch):
    from porousmedialab import reaction_lowering

    # Float vs int in float_required: 1.0 compiles, 1 must miss the memo and fail eligibility.
    float_model = _batch('where(K + (A > 0) < 0, 1.0, 0.0)', backend_name='numpy')
    float_model.constants['K'] = 1.0
    _, prog_f, _ = float_model._batched_program()
    low_f = backend._lowering(float_model, prog_f)
    p1, g1 = backend._live_params(float_model, low_f, float_model._reaction_constants(), float_model.N)
    op1, og1 = low_f.params(float_model._reaction_constants(), float_model.N)
    assert p1.tobytes() == op1.tobytes() and g1.tobytes() == og1.tobytes()
    assert 'reaction_params' in float_model.dynamic_functions
    float_model.constants['K'] = 1
    with pytest.raises(reaction_ir.UnsupportedReaction, match='cannot convert dtype int64'):
        backend._live_params(float_model, low_f, float_model._reaction_constants(), float_model.N)

    # Python bool vs int vs float: exact type must match even though True == 1 == 1.0.
    type_model = _batch('-K * A', backend_name='numpy')
    type_model.constants['K'] = 1.0
    _, prog_t, _ = type_model._batched_program()
    low_t = backend._lowering(type_model, prog_t)
    pack_calls = []
    orig_pack = reaction_lowering.Lowering.pack

    def spy_pack(self, bound, size):
        pack_calls.append(bound)
        return orig_pack(self, bound, size)

    monkeypatch.setattr(reaction_lowering.Lowering, 'pack', spy_pack)
    for value, expected_calls in ((1.0, 1), (1.0, 1), (1, 2), (1, 2), (True, 3), (True, 3)):
        type_model.constants['K'] = value
        p, g = backend._live_params(type_model, low_t, type_model._reaction_constants(), type_model.N)
        op, og = orig_pack(low_t, low_t.bind(type_model._reaction_constants(), type_model.N), type_model.N)
        assert p.tobytes() == op.tobytes() and g.tobytes() == og.tobytes()
        assert len(pack_calls) == expected_calls


def test_live_params_reuses_pack_only_for_identical_values(monkeypatch):
    from porousmedialab import reaction_lowering

    class _ArraySubclass(np.ndarray):
        pass

    class _FloatSubclass(float):
        pass

    compiled = backend.available()
    model = Batch(1.0, 0.01, 'batched_stiff', N=3, streaming=True,
                  reaction_backend='compiled' if compiled else 'numpy')
    model.add_species('A', [1.0, 1.2, 1.4])
    model.constants['k'] = 0.5
    model.constants['a'] = np.array([0.1, 0.2, 0.3])
    model.dcdt['A'] = '-(k + a) * A'

    _, program, _ = model._batched_program()
    lowering = backend._lowering(model, program)

    calls = []
    orig_pack = reaction_lowering.Lowering.pack

    def spy_pack(self, bound, size):
        calls.append((bound, size))
        return orig_pack(self, bound, size)

    monkeypatch.setattr(reaction_lowering.Lowering, 'pack', spy_pack)

    def advance_or_eval():
        if compiled:
            model.step(0.01)
        else:
            backend._live_params(model, lowering, model._reaction_constants(), model.N)

    # 3 unchanged steps -> pack called once.
    advance_or_eval()
    advance_or_eval()
    advance_or_eval()
    assert len(calls) == 1
    assert 'reaction_params' in model.dynamic_functions

    # Scalar change -> repacks once, then hits again.
    model.set_constants(k=0.6)
    advance_or_eval()
    assert len(calls) == 2
    advance_or_eval()
    assert len(calls) == 2

    # In-place array change -> repacks once.
    model.constants['a'][1] += 1e-12
    advance_or_eval()
    assert len(calls) == 3

    # ndarray subclass -> never stored, repacks every call.
    model.constants['a'] = np.array([0.1, 0.2, 0.3]).view(_ArraySubclass)
    advance_or_eval()
    assert len(calls) == 4
    assert 'reaction_params' not in model.dynamic_functions
    advance_or_eval()
    assert len(calls) == 5
    assert 'reaction_params' not in model.dynamic_functions

    # float subclass -> never stored, repacks every call.
    sub_consts = {**model._reaction_constants(), 'a': np.array([0.1, 0.2, 0.3]), 'k': _FloatSubclass(0.6)}
    backend._live_params(model, lowering, sub_consts, model.N)
    assert len(calls) == 6
    assert 'reaction_params' not in model.dynamic_functions
    backend._live_params(model, lowering, sub_consts, model.N)
    assert len(calls) == 7
    assert 'reaction_params' not in model.dynamic_functions

    # Object-dtype array -> never stored, repacks every call.
    obj_lowering = reaction_lowering.Lowering(
        key='obj-test',
        source='',
        frontier=(0,),
        hoist=lambda Y, K: ((np.asarray(K[0], dtype=np.float64),), (True,)),
        constant_names=('k',),
        nodes=(('const', (), 'k'),),
        float_required=frozenset(),
        bool_required=frozenset(),
    )
    obj_consts = {'k': np.array([0.5, 0.5, 0.5], dtype=object)}
    assert backend._stored_value(obj_consts['k']) is None
    before = len(calls)
    backend._live_params(model, obj_lowering, obj_consts, 3)
    assert len(calls) == before + 1
    assert 'reaction_params' not in model.dynamic_functions
    backend._live_params(model, obj_lowering, obj_consts, 3)
    assert len(calls) == before + 2
    assert 'reaction_params' not in model.dynamic_functions


def test_pickle_and_deepcopy_with_live_param_memo():
    from copy import deepcopy

    compiled = backend.available()
    model = Column(1.0, 0.25, 1.0, 0.01, ode_method='batched_stiff', streaming=True,
                   reaction_backend='compiled' if compiled else 'numpy')
    model.add_species(0.7, 'A', 0.02, np.linspace(1.0, 1.4, model.N),
                      1.0, 'dirichlet', 0.0, 'flux')
    model.constants['k'] = 0.4
    model.dcdt['A'] = '-k * A'

    if compiled:
        model.step(0.01)
        model.step(0.01)
    else:
        model.step(0.01)
        _, program, _ = model._batched_program()
        lowering = backend._lowering(model, program)
        backend._live_params(model, lowering, model._reaction_constants(), model.N)

    assert 'reaction_params' in model.dynamic_functions
    if compiled:
        assert 'reaction_params' not in model.__getstate__()['dynamic_functions']

    unpickled = pickle.loads(pickle.dumps(model))
    cloned = deepcopy(model)
    assert 'reaction_params' not in unpickled.dynamic_functions
    assert 'reaction_params' not in cloned.dynamic_functions

    r_orig = model.step(0.01)
    r_pick = unpickled.step(0.01)
    r_copy = cloned.step(0.01)
    _assert_bytes(unpickled.state, model.state)
    _assert_bytes(cloned.state, model.state)
    _assert_bytes(r_pick.reaction_amounts, r_orig.reaction_amounts)
    _assert_bytes(r_copy.reaction_amounts, r_orig.reaction_amounts)
    assert r_pick.reaction_solver_stats == r_orig.reaction_solver_stats
    assert r_copy.reaction_solver_stats == r_orig.reaction_solver_stats

    # Switching back to numpy must drop the entry so pickling succeeds without compiled keys.
    assert 'reaction_params' in model.dynamic_functions or not compiled
    if not compiled:
        _, program, _ = model._batched_program()
        lowering = backend._lowering(model, program)
        backend._live_params(model, lowering, model._reaction_constants(), model.N)
        assert 'reaction_params' in model.dynamic_functions
    model.reaction_backend = 'numpy'
    assert 'reaction_params' not in model.dynamic_functions
    restored_numpy = pickle.loads(pickle.dumps(model))
    assert 'reaction_params' not in restored_numpy.dynamic_functions
    r_orig2 = model.step(0.01)
    r_np2 = restored_numpy.step(0.01)
    _assert_bytes(restored_numpy.state, model.state)
    _assert_bytes(r_np2.reaction_amounts, r_orig2.reaction_amounts)

