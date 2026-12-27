"""Accuracy, retry bounds, and backend parity for clamped rates that switch off."""

import ast
from dataclasses import replace
from hashlib import sha256
from math import cos, exp, expm1, log1p
import pickle
import re
import sys
import warnings

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from benchmarks.benchmark_batched_reactions import build_case
from porousmedialab import Batch, Column, NumericalInstabilityError, Recorder
from porousmedialab import _implicit_ph, _ros3_numba, reaction_backend, reaction_ir, reaction_lowering, rosenbrock
from tests.test_reaction_lowering import _kernel_scope, _native_kernel, model_program, workload
from tests.test_relu_kink import _s1_batch


RTOL, ATOL = 1e-6, 1e-10
PAIR_REFERENCE = {
    1e6: [1.0107449, 0.494684324, 0.0553156765],
    1e9: [1.01074513, 0.494684552, 0.0553154477],
}


def _require_backend(backend):
    if backend == 'compiled' and not reaction_backend.available():
        pytest.skip('Numba fast extra unavailable')


@pytest.fixture(params=['numpy', 'compiled'])
def backend(request):
    _require_backend(request.param)
    return request.param


def _batch(backend, species, rates, dcdt, constants, *, tend=0.2, dt=0.1, **options):
    kwargs = dict(rtol=RTOL, atol=ATOL, reaction_backend=backend)
    kwargs.update(options)
    model = Batch(tend, dt, ode_method='batched_stiff', **kwargs)
    for name, value in species.items():
        model.add_species(name, value)
    model.constants.update(constants)
    model.rates.update(rates)
    model.dcdt.update(dcdt)
    return model


def _solve(model, names, *, unresolved=0):
    model.solve(verbose=False)
    stats = model.reaction_solver_stats
    assert stats.last_backend == model.reaction_backend
    assert stats.fallback_calls == 0
    # The last call alone would hide a call that fell back to NumPy.
    assert stats.backend_calls == (stats.calls if model.reaction_backend == 'compiled' else 0)
    if unresolved is not None:
        assert stats.node_crossing_unresolved == unresolved
    return np.array([model.species[n]['concentration'][:, -1] for n in names]), stats


def _off(monkeypatch, build, names, *, unresolved=0):
    with monkeypatch.context() as patch:
        patch.setattr(reaction_ir, '_CROSSING_CONTROL', False)
        return _solve(build(), names, unresolved=unresolved)


def _limit_retries(monkeypatch, limit):
    monkeypatch.setattr(rosenbrock, '_CROSSING_LIMIT', limit)
    source = _ros3_numba.SOURCE
    assert source.count('_CROSSING_LIMIT = 24') == 1
    monkeypatch.setattr(_ros3_numba, 'SOURCE', source.replace('_CROSSING_LIMIT = 24', f'_CROSSING_LIMIT = {limit}'))


def _accurate(actual, reference):
    reference = np.asarray(reference)
    assert np.max(np.abs(actual[:, 0] - reference) / (ATOL + RTOL * np.abs(reference))) <= 1.0


def _bitwise(actual, reference):
    assert_array_equal(actual.view(np.uint64), reference.view(np.uint64))


def _attempts(stats):
    return stats.node_accepted, stats.node_rejected, stats.node_positivity_rejected, stats.lu_node_factors


def _backend_parity(model, stats, build, names):
    if model.reaction_backend == 'compiled':
        _, numpy_stats = _solve(build('numpy'), names)
        assert _attempts(stats) == _attempts(numpy_stats)


def _sat(backend, *, ca=0.5 + 5e-13, rate='k * (Ca - K)', **options):
    return _batch(backend, {'Ca': ca, 'M': 0.2}, {'Rp': rate, 'Rs': 'Ca / (Ca + 1e-9)'},
                  {'Ca': '-Rp - Rs', 'M': 'Rp'}, {'k': 1e8, 'K': 0.5}, **options)


def _decay(backend, dt):
    return _batch(backend, {'X': 1.0, 'Ca': 0.5, 'M': 0.2},
                  {'Rx': 'X', 'Rp': 'k * (Ca - K)', 'Rs': 'sink * Ca / (Ca + 1e-9)'},
                  {'X': '-Rx', 'Ca': 'Rx - Rp - Rs', 'M': 'Rp'},
                  {'k': 1e8, 'K': 0.5, 'sink': 0.3}, tend=3.0, dt=dt)


def _pair(backend, k, distributed=False, *,
          rates=('k * (Mn * C / K - 1)', 'k * M * (1 - Mn * C / K)'), **options):
    mn = 'Rx - Rs - x * Rp + x * Rd' if distributed else 'Rx - Rs - Rp + Rd'
    mineral = 'x * (Rp - Rd)' if distributed else 'Rp - Rd'
    return _batch(backend, {'X': 0.5, 'Mn': 1.0, 'C': 0.5, 'M': 0.05},
                  {'Rx': 'X', 'Rs': 'sink * Mn / (Mn + 1e-6)',
                   'Rp': rates[0], 'Rd': rates[1]},
                  {'X': '-Rx', 'Mn': mn, 'C': '-Rp + Rd', 'M': mineral},
                  {'k': k, 'K': 0.5, 'sink': 0.3, **({'x': 1.0} if distributed else {})},
                  tend=1.0, negative_policy='raise', **options)


def _renumbered(source):
    # The watched argument of a hand-written clamp shifts the numbers of later nodes.
    names = {}
    return re.sub(r'\b[agv]\d+\b', lambda name: names.setdefault(name[0], f'v{len(names)}'), source)


@pytest.mark.parametrize('case, expected', [
    ('vansjo', 16), ('monod', ()), ('signed', ()), ('s1', ('R',)),
    ('pair', ('Rp', 'Rd')), ('sediment', ('R21', 'R21m', 'R22', 'R22m', 'R23', 'R23m')),
])
def test_k1_scope_and_source_identity(monkeypatch, case, expected):
    def build():
        if case in ('vansjo', 'sediment'):
            return workload(case)
        if case == 'monod':
            return _batch('numpy', {'A': 1.0}, {'R': 'A / (A + 1)'}, {'A': '-R'}, {})
        if case == 'pair':
            return _pair('numpy', 1e6)
        model = _s1_batch()
        model.non_negative_rates = case != 'signed'
        return model

    enabled = model_program(build())
    with monkeypatch.context() as patch:
        patch.setattr(reaction_ir, '_CROSSING_CONTROL', False)
        disabled = model_program(build())
    assert not disabled.crossings
    model = build()
    arguments = {arg for arg, _, _ in enabled.crossings}
    names = {name for name, index in zip(model.rates, enabled.ir.rates)
             if enabled.ir.nodes[index][0] == 'relu' and enabled.ir.nodes[index][1][0] in arguments}
    if isinstance(expected, int):
        # Hand-written where() clamps inside rates that are never negative.
        assert not names
        assert len(enabled.crossings) == expected
    else:
        assert names == set(expected)
        assert len(enabled.crossings) == len(expected)
    for include_rates in (True, False):
        left, right = (reaction_lowering.lower(program, include_rates=include_rates) for program in (enabled, disabled))
        assert (left.source == right.source) is (not expected)
        assert (left.key == right.key) is (not expected)
    if isinstance(expected, int):
        assert _renumbered(enabled.source) == _renumbered(disabled.source)
        return
    assert enabled.source == disabled.source
    if not expected:
        template = reaction_backend._selected_source(left)
        assert template == reaction_backend._selected_source(right)
        tableau = {name: getattr(rosenbrock, name) for name in reaction_backend._TABLEAU}
        assert reaction_backend._cache_key(left, template, tableau, None) == (
            reaction_backend._cache_key(right, template, tableau, None))


CROSSING_EXPRESSIONS = [
    'A * n - 0.5',
    '(A > 0.1) * A * n - 0.5',
    'A * where(A > 0.1, n, 2) - 0.5',
    'A * where(n < 3, n, 3) - where(A > 0.5, A, 0.5)',
    'A * min(n, 3) - max(A, 0.5)',
    '(A * n) ** 2 - 0.5',
    '(A > 0.1) * (B > 0.2) * A - 0.5',
    'where(A > 0.1, A, B) * Q - 0.5',
    'sqrt(A > 0.1) * A - 0.5',
    'n * where(A >= 0.5, A - 0.5, 0)',
    'n * where(A > 0.5, A - 0.5, 0)',
    'where(A * n > 0.5, A * n - 0.5, 0)',
    '-n * where(A > 0.5, 0.5 - A, 0)',
]


@pytest.fixture(params=CROSSING_EXPRESSIONS)
def crossing_expression(request):
    return request.param


@pytest.fixture(params=[2, 2.0, np.array([2, 3]), np.array([2.0, 3.0])],
                ids=['int', 'float', 'int-array', 'float-array'])
def crossing_coefficient(request):
    return request.param


@pytest.fixture(params=['direct', 'predicate', 'indirect', 'product'])
def crossing_feed(request):
    return request.param


@pytest.fixture(params=['A - 0.5', 'where(B > 0.2, A, B) - 0.5'])
def crossing_model(crossing_expression, crossing_coefficient, crossing_feed, request):
    rates = {'Q': request.param, 'R': crossing_expression}
    if crossing_feed == 'indirect':
        rates['S'] = 'R - 0.1'
    rhs = {'direct': '-R', 'predicate': 'where(R > 0, -A, 0.0)',
           'indirect': '-S', 'product': '-Q * R'}[crossing_feed]
    return rates, {'A': rhs, 'B': '0.0'}, {'n': crossing_coefficient}


def test_crossing_lowering_preserves_eligibility(monkeypatch, crossing_model, crossing_feed):
    rates, rhs, constants = crossing_model

    def lower():
        program = None
        try:
            program = reaction_ir.compile_reactions(('A', 'B'), {}, constants, rates,
                                                    rhs, N=2)
            lowering = reaction_lowering.lower(program)
            lowering.params(constants, 2)
        except reaction_ir.UnsupportedReaction as error:
            return error.reason, program.crossings if program is not None else None, None
        return None, program.crossings, lowering

    with monkeypatch.context() as patch:
        patch.setattr(reaction_ir, '_CROSSING_CONTROL', False)
        off_error, _, off = lower()
    on_error, crossings, on = lower()
    assert on_error == off_error
    if crossings is not None:
        assert bool(crossings) == (crossing_feed != 'predicate')
    if on is not None and not crossings and rates['R'].startswith(('n * where(', 'where(A * n >')):
        assert _renumbered(on.source) == _renumbered(off.source)
    elif on is not None and not crossings:
        assert (on.source, on.key) == (off.source, off.key)
        driver = reaction_backend._selected_source(on)
        assert driver == reaction_backend._selected_source(off)
        tableau = {name: getattr(rosenbrock, name) for name in reaction_backend._TABLEAU}
        assert reaction_backend._cache_key(on, driver, tableau, None) == (
            reaction_backend._cache_key(off, driver, tableau, None))


@pytest.mark.parametrize('rate, rhs, crossing, coefficient', [
    pytest.param(rate, rhs, crossing, coefficient, id=f'{case}-{kind}')
    for case, rate, rhs, crossing in (
        ('scaled', 'A - 0.5', '-2 * R * (A > 0.1) * n', True),
        ('scaled-distributed', 'A - 0.5', '0 - (A > 0.1) * (R * n) * 2', True),
        ('constant', '-n', '1.0 * R - A', False),
    )
    for kind, coefficient in (
        ('int', 2), ('int32', np.int32(2)), ('int64', np.int64(2)), ('float', 2.0),
        ('int32-array', np.array([2, -3], dtype=np.int32)),
        ('int64-array', np.array([2, -3], dtype=np.int64)),
        ('float-array', np.array([2.0, -3.0])),
    )
] + [pytest.param('where(A > 0.5, 3, 0) - 1', '-(R ** (A > 0.2))', False, None, id='piecewise')])
def test_crossing_feeds_preserve_binding(monkeypatch, rate, rhs, crossing, coefficient):
    def lower():
        constants = {} if coefficient is None else {'n': coefficient}
        program = reaction_ir.compile_reactions(('A',), {}, constants, {'R': rate}, {'A': rhs}, N=2)
        lowered = reaction_lowering.lower(program)
        lowered.params(constants, 2)
        return program, lowered

    if crossing and np.ndim(coefficient) and coefficient.dtype == np.int32:
        # The existing compiled ABI cannot pack a live int32 array.
        for enabled in (False, True):
            with monkeypatch.context() as patch:
                patch.setattr(reaction_ir, '_CROSSING_CONTROL', enabled)
                with pytest.raises(reaction_ir.UnsupportedReaction, match='unsupported_compiled_binding'):
                    lower()
        return

    with monkeypatch.context() as patch:
        patch.setattr(reaction_ir, '_CROSSING_CONTROL', False)
        off_program, off = lower()
    on_program, on = lower()
    assert on.crossings == crossing
    if not crossing:
        assert on_program.source == off_program.source
        assert (on.source, on.key) == (off.source, off.key)


def _crossing_and_jacobian_gradients(monkeypatch, dcdt, rates, constants, states, zero_floor, kink,
                                     *, allow_negative=()):
    """Use the step Jacobian's own differentiation pass for the raw rate arguments."""
    jacobian = reaction_ir._Tangents.jacobian
    reference = {}

    def capture(tangents, seeds, outputs, ph_root=None, *, extra_outputs=None):
        if extra_outputs is None:
            return jacobian(tangents, seeds, outputs, ph_root)
        arguments = [clamp[1] for clamp in tangents.crossing_rates(outputs, ())]
        offset = len(extra_outputs)
        entries, rate_entries = jacobian(tangents, seeds, outputs, ph_root,
                                         extra_outputs=[*extra_outputs, *arguments])
        rate_jac = {}
        for (row, column), derivative in rate_entries.items():
            if row < offset:
                rate_jac[row, column] = derivative
            else:
                reference.setdefault(arguments[row - offset], []).append((column, derivative))
        return entries, rate_jac

    with monkeypatch.context() as patch:
        patch.setattr(reaction_ir._Tangents, 'jacobian', capture)
        patch.setattr(reaction_ir, '_RELU_KINK_RULE', kink)
        program = reaction_ir.compile_reactions(tuple(dcdt), {}, constants, rates, dcdt,
                                                N=states.shape[1], zero_floor=zero_floor,
                                                allow_negative=allow_negative)
    if not program.crossings:
        return program.ir.nodes, None, None
    nodes = np.arange(states.shape[1])
    _, _, arguments, gradients, _ = program.rhs_jac_crossings(states, constants, nodes)
    # Emit the reference gradients using the same NumPy evaluation rules.
    oracle = replace(program.ir, crossings=tuple(
        (arg, tuple(reference.get(arg, ())), feeds) for arg, _, feeds in program.crossings))
    oracle_kernel = reaction_ir._compile_kernels(oracle, program.constant_names)[-1]
    expected = program._evaluate(oracle_kernel, states, constants, nodes)[3]
    assert gradients.dtype == np.float64
    assert_array_equal(gradients, expected)
    return program.ir.nodes, arguments, gradients


@pytest.mark.parametrize('zero_floor', [(), ('A', 'B')], ids=['positive-floor', 'zero-floor'])
def test_crossing_gradient_matches_step_jacobian(monkeypatch, crossing_model, crossing_feed, zero_floor):
    rates, dcdt, constants = crossing_model
    states = np.array([[0, 0, .25, .25, .5, .5, 1, 1, -1, -1, np.nan, 0],
                       [0, 2, 0, .5, .5, 2, 1, 2, 0, 2, 1, np.nan]])
    value = constants['n']
    if isinstance(value, np.ndarray):
        constants = {'n': np.tile(value, states.shape[1] // value.size)}
    for kink in (False, True):
        if 'min(' in rates['R']:
            with pytest.raises(reaction_ir.UnsupportedReaction, match='unsupported_expression'):
                _crossing_and_jacobian_gradients(
                    monkeypatch, dcdt, rates, constants, states, zero_floor, kink)
        else:
            _, _, gradient = _crossing_and_jacobian_gradients(
                monkeypatch, dcdt, rates, constants, states, zero_floor, kink)
            assert (gradient is None) == (crossing_feed == 'predicate')


def test_t4_crossing_gradient_keeps_boolean_kink_classification(monkeypatch):
    rates = {'R': '(B > 1) * A - C'}
    dcdt = {'A': '0', 'B': '0', 'C': '0', 'X': 'R'}
    states = np.array([[0, 0, 1e-16], [2, .5, 2], [0, 0, 0], [0, 0, 0]], dtype=float)
    off_nodes, g_off, off = _crossing_and_jacobian_gradients(
        monkeypatch, dcdt, rates, {}, states, ('A',), False)
    on_nodes, g_on, on = _crossing_and_jacobian_gradients(
        monkeypatch, dcdt, rates, {}, states, ('A',), True)
    assert_array_equal(g_on, g_off)
    assert g_on[0, 2] == 0.0
    assert_array_equal(on, off)
    assert_array_equal(on[0, 0], [1.0, 0.0, 1.0])
    assert on_nodes == off_nodes


def test_nested_crossing_gradient_respects_kink_rule(monkeypatch):
    rates = {'R': 'C - A', 'S': 'R - C'}
    dcdt = {'A': '0', 'B': '0', 'C': '0', 'X': 'S'}
    states = np.array([[0, 0, 1], [2, .5, 2], [0, 0, 0], [0, 0, 0]], dtype=float)
    _, g_off, off = _crossing_and_jacobian_gradients(
        monkeypatch, dcdt, rates, {}, states, ('A',), False, allow_negative=('C',))
    _, g_on, on = _crossing_and_jacobian_gradients(
        monkeypatch, dcdt, rates, {}, states, ('A',), True, allow_negative=('C',))
    assert_array_equal(g_on, g_off)
    assert_array_equal(g_on[:, 0], 0.0)
    assert_array_equal(off[:, 0, 0], [-1.0, -1.0])
    assert_array_equal(on[:, 0, 0], [-1.0, 0.0])


def test_crossing_gradient_preserves_hoisted_integer_arithmetic(monkeypatch):
    # Both coefficients fit in binary64, but their product wraps in the step's
    # int64 derivative. Converting the seed before the product gives 2**64.
    constants = {name: np.full(2, 2**32, dtype=np.int64) for name in ('n', 'm')}
    dcdt = {'A': '-R'}
    rates = {'R': 'A * n * m - 0.5'}
    y = np.array([[1.0, 0.0]])
    for kink in (False, True):
        _, _, gradient = _crossing_and_jacobian_gradients(
            monkeypatch, dcdt, rates, constants, y, ('A',), kink)
        assert_array_equal(gradient, 0.0)
    program = reaction_ir.compile_reactions(('A',), {}, constants, rates, dcdt, N=2, zero_floor=('A',))
    lowering = reaction_lowering.lower(program)
    p, pg = lowering.params(constants, 2)
    f, g = np.empty_like(y), np.empty_like(y)
    J, G, D = (np.empty((1, 1, 2)) for _ in range(3))
    _kernel_scope(lowering)['_rhs_jac_crossings'](y, p, pg, f, J, g, G, D)
    assert_array_equal(G, -J)
    assert_array_equal(G, 0.0)


@pytest.mark.parametrize('expression, later, rhs', [
    ('(A > 0.1) * A * n - 0.5', {}, 'where(R > 0, -A, 0.0)'),
    ('A * n - 0.5', {}, '-R'),
    ('(A > 0.1) * A - 0.5', {'S': 'R - 0.1'}, '-S * n'),
], ids=['predicate-only', 'integer-gradient', 'predicate-gradient-indirect'])
def test_integer_clamp_gradient_keeps_compiled_backend(monkeypatch, expression, later, rhs):
    _require_backend('compiled')

    def build():
        return _batch('compiled', {'A': 1.0}, {'R': expression, **later}, {'A': rhs},
                      {'n': 2}, tend=0.1)

    off, _ = _off(monkeypatch, build, ('A',))
    model = build()
    reaction_backend.prepare(model)
    y, stats = _solve(model, ('A',))
    np.testing.assert_allclose(y, off, rtol=RTOL, atol=ATOL)
    assert stats.backend_calls == stats.calls


@pytest.mark.parametrize('policy', ['clip', 'raise'])
def test_k2_trace_reactant_crossing(backend, policy):
    def build(engine):
        return _s1_batch(backend=engine, policy=policy, a0=1e-12, p0=1e-14)
    model = build(backend)
    y, stats = _solve(model, ('A', 'P'))
    assert y[0, 0] <= 1e-10
    assert stats.node_attempts <= 40
    _backend_parity(model, stats, build, ('A', 'P'))


def test_k2_reverse_transfer_below_tolerance_is_accepted(backend):
    model = _batch(backend, {'A': 1.0 + 1e-10}, {'R': 'A - 1'}, {'A': 'R - 2'}, {},
                   tend=1e-8, dt=1e-8)
    y, stats = _solve(model, ('A',))
    _accurate(y, [1.0 + 1e-10 - 2e-8])
    assert (stats.node_accepted, stats.node_rejected) == (1, 0)


def test_k2_integer_feed_keeps_compiled_backend():
    _require_backend('compiled')
    model = _batch('compiled', {'A': 1.0}, {'R': 'k * (A - K)'}, {'A': '0 - (A > 0) * R * n'},
                   {'k': 1.0, 'K': 0.5, 'n': 2})
    reaction_backend.prepare(model)
    y, stats = _solve(model, ('A',))
    _accurate(y, [0.5 + 0.5 * exp(-0.4)])
    assert stats.backend_calls == stats.calls

    model = _sat('compiled')
    model.constants['n'] = 2
    model.dcdt.update(Ca='0 - (Ca > 0) * Rp * n - Rs', M='(Ca > 0) * Rp * n')
    y, stats = _solve(model, ('Ca', 'M'))
    _accurate(y, [0.3, 0.2])
    assert stats.node_rejected > 0
    assert stats.backend_calls == stats.calls


@pytest.mark.parametrize('first', [-1.0, 0.0], ids=['negative', 'zero'])
def test_crossing_feed_unit_with_nonpositive_first_species(backend, first):
    ca = 0.5 + 5e-13
    model = _batch(backend, {'X': first, 'Ca': ca, 'M': 0.2},
                   {'Rp': 'k * (Ca - K)', 'Rs': 'Ca / (Ca + 1e-9)'},
                   {'X': '0', 'Ca': '-Rp - Rs', 'M': 'Rp'}, {'k': 1e8, 'K': 0.5})
    model.species['X']['negative_policy'] = 'allow'
    program = model_program(model)
    _, _, _, _, feeds = program.rhs_jac_crossings(
        np.array([[first], [ca], [0.2], [0.0]]), model._reaction_constants(), np.array([0]))

    y, stats = _solve(model, ('Ca', 'M'))
    assert stats.node_attempts == 13
    assert y[1, 0] == pytest.approx(0.19999987469167002, rel=0, abs=ATOL)
    assert_array_equal(feeds[:, 0, 0], [0.0, -1.0, 1.0, 0.0])


@pytest.mark.parametrize('policy', ['clip', 'raise'])
def test_k3_larger_reactant_is_unchanged(monkeypatch, backend, policy):
    def build(engine):
        return _s1_batch(backend=engine, policy=policy, a0=1e-3)
    model = build(backend)
    y, stats = _solve(model, ('A', 'P'))
    off, off_stats = _off(monkeypatch, lambda: build(backend), ('A', 'P'))
    _bitwise(y, off)
    assert stats == off_stats
    _accurate(y[:1], [6.66667e-4])
    _backend_parity(model, stats, build, ('A', 'P'))


@pytest.mark.parametrize('policy', ['clip', 'raise'])
@pytest.mark.parametrize('excess', [1e-12, 1e-9, 1e-6, 1e-4])
def test_k4_precipitation_only(backend, policy, excess):
    def build(engine):
        return _sat(engine, ca=0.5 * (1 + excess), negative_policy=policy)
    model = build(backend)
    y, stats = _solve(model, ('Ca', 'M'))
    # Exact with a unit sink. The regularized sink changes Ca by < 1e-9.
    delta = 0.5 * excess
    precipitated = delta - log1p(1e8 * delta) / 1e8
    _accurate(y, [0.3 + delta - precipitated, 0.2 + precipitated])
    _backend_parity(model, stats, build, ('Ca', 'M'))


@pytest.mark.parametrize('dt', [0.1, 3.0])
def test_k5_decaying_supply(monkeypatch, backend, dt):
    names = ('Ca', 'M')
    model = _decay(backend, dt)
    y, stats = _solve(model, names)
    _, off = _off(monkeypatch, lambda: _decay(backend, dt), names)
    _accurate(y, [0.211404773, 0.538808159])
    assert stats.node_attempts <= 1.25 * off.node_attempts
    _backend_parity(model, stats, lambda engine: _decay(engine, dt), names)


@pytest.mark.parametrize('k', PAIR_REFERENCE)
@pytest.mark.parametrize('distributed', [False, True], ids=['grouped', 'distributed'])
def test_k6_precipitation_dissolution_takeover(monkeypatch, backend, k, distributed):
    names = ('Mn', 'C', 'M')
    y, stats = _solve(_pair(backend, k, distributed), names)
    _, off = _off(monkeypatch, lambda: _pair(backend, k, distributed), names)
    _accurate(y, PAIR_REFERENCE[k])
    # At k = 1e9, ROS3 takes many steps again as two halves. The error falls from 0.95 to 0.02 of the tolerance.
    assert stats.node_attempts <= {1e6: 1.25, 1e9: 1.4}[k] * off.node_attempts
    assert stats.lu_node_factors <= {1e6: 1.25, 1e9: 4.3}[k] * off.lu_node_factors


def _chatter(backend):
    model = _batch(backend, {'C': 0.0, 'S': 1.0, 'Ca': 0.5, 'M': 0.2}, {'Rp': 'k * (Ca - K)'},
                   {'C': '-w * S', 'S': 'w * C', 'Ca': 'amp * w * C - Rp', 'M': 'Rp'},
                   {'k': 1e8, 'K': 0.5, 'w': 20.0, 'amp': 0.2}, tend=1.0, dt=0.05)
    for name in ('C', 'S'):
        model.species[name]['negative_policy'] = 'allow'
    return model


def test_k7_chatter_runs_unchanged(monkeypatch, backend):
    names = ('Ca', 'M')
    model = _chatter(backend)
    y, stats = _solve(model, names)
    off, off_stats = _off(monkeypatch, lambda: _chatter(backend), names)
    _bitwise(y, off)
    assert stats.node_attempts == off_stats.node_attempts
    _accurate(y, [0.5 + 0.2 * (cos(20) - 1), 0.2])
    _backend_parity(model, stats, _chatter, names)


def _late_crossing(backend, k):
    model = _batch(backend, {'Ca': 0.5, 'M': 0.2}, {'Rp': 'k * (Ca - K)'},
                   {'Ca': 'X - Rp', 'M': 'Rp'}, {'k': k, 'K': 0.5}, tend=1.0, dt=1.0)
    model.add_species('X', 1.0, negative_policy='allow')
    model.dcdt['X'] = '-1.25'
    return model


@pytest.mark.parametrize('k', [1e8, 1e10])
def test_k7_late_crossing(backend, k):
    y, _ = _solve(_late_crossing(backend, k), ('Ca', 'M'))
    _accurate(y, [0.475, 0.6])


def test_k7_late_crossing_forced_sparse(monkeypatch):
    _require_backend('compiled')
    monkeypatch.setattr(reaction_backend, '_STAGE_LU', 'sparse')
    y, _ = _solve(_late_crossing('compiled', 1e8), ('Ca', 'M'))
    _accurate(y, [0.475, 0.6])


@pytest.mark.parametrize('form', ['product', 'square', 'saturation'])
def test_k8_curved_arguments(backend, form):
    if form == 'saturation':
        initial = {'Mn': 1.0 + 1e-9, 'C': 0.5, 'M': 0.2}
        model = _batch(backend, initial, {'R': 'k * (Mn * C / K - 1)'},
                       {'Mn': '-R - 1', 'C': '-R', 'M': 'R'}, {'k': 1e8, 'K': 0.5})
        reference = [0.8, 0.5, 0.2]
    else:
        square = form == 'square'
        initial = {'A': 0.5, 'P': 0.25 * (1 - 1e-9)} if square else {
            'A': 1.0, 'B': 0.5, 'P': 0.5 * (1 - 1e-9)}
        row = {'A': '-R', 'P': 'R + 0.5'} if square else {'A': '-R', 'B': '-R', 'P': 'R + 0.5'}
        argument = 'A * A - P' if square else 'A * B - P'
        model = _batch(backend, initial, {'R': f'k * ({argument})'}, row, {'k': 1e8}, tend=1.0)
        reference = [0.5, 0.75] if square else [1.0, 0.5, 1.0]
    y, _ = _solve(model, initial)
    _accurate(y, reference)


def test_k9_nested_clamps(backend):
    model = _sat(backend)
    model.rates['Ro'] = 'Rp - (-3)'
    model.dcdt.update(Ca='3 - Ro - Rs', M='Ro - 3')
    y, _ = _solve(model, ('Ca', 'M'))
    _accurate(y, [0.3, 0.2])


def _column(method, backend, policy, clamp=False):
    kwargs = dict(rtol=RTOL, atol=ATOL, reaction_backend=backend) if method == 'batched_stiff' else {
        'rtol': 1e-9, 'atol': 1e-13, 'scipy_method': 'LSODA'}
    model = Column(length=10, dx=0.5, tend=1.0, dt=0.1, ode_method=method, negative_policy=policy, **kwargs)
    model.add_species(name='Ca', theta=1.0, D=5.0, init_conc=0.5,
                      bc_top_value=1.0, bc_top_type='dirichlet', bc_bot_value=0.0, bc_bot_type='flux')
    model.add_species(name='M', theta=1.0, init_conc=0.2 if clamp else 0.0, mobile=False)
    rate = '1e8 * where(Ca / 0.5 > 1, Ca / 0.5 - 1, 0)' if clamp else '1e8 * (Ca / 0.5 - 1)'
    model.rates.update(Rp=rate, Rs='0.3 * Ca')
    model.dcdt.update(Ca='-Rp - Rs', M='Rp')
    return model


# With mineral present, no positivity floor can catch the reversed hand-written clamp.
@pytest.mark.parametrize('policy, clamp', [('clip', False), ('raise', False), ('clip', True)])
def test_k10_column_matches_lsoda(backend, policy, clamp):
    names = ('Ca', 'M')
    y, _ = _solve(_column('batched_stiff', backend, policy, clamp), names)
    reference = _column('scipy', backend, policy, clamp)
    reference.solve(verbose=False)
    expected = np.array([reference.species[n]['concentration'][:, -1] for n in names])
    assert np.max(np.abs(y - expected)) <= 1e-6


@pytest.mark.parametrize('limit', [0, 1])
def test_k11_exhausted_crossing_budget(monkeypatch, backend, limit):
    def build():
        return _s1_batch(backend=backend, policy='clip', a0=1e-12, p0=1e-14)
    names = ('A', 'P')
    _limit_retries(monkeypatch, limit)
    y, stats = _solve(build(), names, unresolved=1)
    if limit == 0:
        # Without the crossing check, the check for lost supply still counts this step.
        off, _ = _off(monkeypatch, build, names, unresolved=1)
        _bitwise(y, off)
    else:
        assert (stats.node_accepted, stats.node_rejected) == (17, 1)


def test_k12_failed_takeover_solve(monkeypatch, backend):
    names = ('Mn', 'C', 'M')
    results = []
    for fault in ('nan', 'inf', 'singular'):
        with monkeypatch.context() as patch:
            patch.setattr(reaction_backend, '_STAGE_LU', 'dense')
            if backend == 'numpy':
                solve = rosenbrock._switched_change

                def fail(matrix, rhs, work):
                    if fault == 'singular':
                        return solve(np.zeros_like(matrix), rhs, work)
                    solve(matrix, rhs, work)
                    return np.full_like(rhs, float(fault))

                patch.setattr(rosenbrock, '_switched_change', fail)
            else:
                anchor = '    if not _lu(matrix, pivots) or not _solve(matrix, pivots, b):'
                source = _ros3_numba.CROSSING_SOURCE
                assert source.count(anchor) == 1
                injection = '    matrix[:, :] = 0.0\n' if fault == 'singular' else f'    return np.{fault}\n'
                if fault != 'singular':
                    anchor = '    norm = 0.0\n    for i in range(len(y)):\n        scale = atol[i]'
                    assert source.count(anchor) == 1
                patch.setattr(_ros3_numba, 'CROSSING_SOURCE', source.replace(anchor, injection + anchor))
            y, stats = _solve(_pair(backend, 1e9), names, unresolved=None)
            assert stats.lu_node_factors > stats.node_attempts
            _accurate(y, PAIR_REFERENCE[1e9])
            results.append((y, stats))
    for y, stats in results[1:]:
        _bitwise(y, results[0][0])
        assert stats == results[0][1]


@pytest.mark.parametrize('failed', [False, True], ids=['successful', 'failed'])
def test_k12_weak_takeover_still_rejects_crossing(monkeypatch, backend, failed):
    monkeypatch.setattr(reaction_backend, '_STAGE_LU', 'dense')
    if failed and backend == 'numpy':
        solve = rosenbrock._switched_change

        def singular(matrix, rhs, work):
            return solve(np.zeros_like(matrix), rhs, work)

        monkeypatch.setattr(rosenbrock, '_switched_change', singular)
    elif failed:
        anchor = '    if not _lu(matrix, pivots) or not _solve(matrix, pivots, b):'
        source = _ros3_numba.CROSSING_SOURCE
        assert source.count(anchor) == 1
        monkeypatch.setattr(_ros3_numba, 'CROSSING_SOURCE', source.replace(
            anchor, '    matrix[:, :] = 0.0\n' + anchor))

    model = _sat(backend)
    model.rates['Rd'] = 'kd * M * (K - Ca)'
    model.constants['kd'] = 1e-3
    model.dcdt.update(Ca='-Rp + Rd - Rs', M='Rp - Rd')
    y, stats = _solve(model, ('Ca', 'M'))
    # After the early crossing, Ca is approximately K - t and dM/dt is
    # approximately -kd * t * M. The sink correction is below tolerance.
    mineral = 0.2 * exp(-1e-3 * 0.2**2 / 2)
    _accurate(y, [0.3 + 0.2 - mineral, mineral])
    assert stats.node_rejected > 0
    assert stats.lu_node_factors > stats.node_attempts


@pytest.mark.parametrize('nonfinite', ['matrix', 'rhs'])
def test_n4_nonfinite_takeover_inputs_keep_reverse_norm(monkeypatch, backend, nonfinite):
    # The second rate takes over. Its switched contribution overflows only
    # the specified input, while the first rate gives a finite reverse norm.
    if nonfinite == 'matrix':
        k1 = np.array([rosenbrock._GAMMA * 1.1])
        g, G, D = np.array([3.0, -9e307]), np.array([[-4.0], [1e308]]), np.array([[1.0, -2.0]])
    else:
        k1 = np.array([5.0])
        g, G, D = np.array([3.0, -0.1]), np.array([[-4.0], [0.25]]), np.array([[1.0, 1e308]])
    y, trial, J = np.array([1.0]), np.array([2.1]), np.zeros((1, 1))
    scale = ATOL + RTOL * trial
    expected = -(g[0] - 4.0 * k1[0] / rosenbrock._GAMMA) / scale[0]

    if backend == 'numpy':
        def unexpected(*args):
            pytest.fail('A nonfinite takeover system reached the linear solver')
        monkeypatch.setattr(rosenbrock, 'dgetrf', unexpected)
        with np.errstate(over='ignore'):
            norm = rosenbrock._crossing_norm(1.0, J, k1, k1, g, G, D, scale, np.eye(1), rosenbrock._Work())
    else:
        name = '_test_ros3_nonfinite_takeover'
        source = _ros3_numba.crossing_driver() + _ros3_numba.CROSSING_DENSE_SOURCE
        native = reaction_backend._module(reaction_backend._import_numba(), name, source, None,
                                          {'_GAMMA': rosenbrock._GAMMA})
        try:
            stages = np.zeros((5, 1))
            stages[0], stages[4] = k1, trial
            norm = native._crossing_norm(
                y, 1.0, stages, J, np.empty(1), np.empty(1), np.empty(1), np.eye(1),
                np.zeros(1, dtype=np.int64), np.empty(1), np.empty(2), (g, G, D),
                RTOL, np.array([ATOL]), np.zeros(8, dtype=np.int64))
        finally:
            sys.modules.pop(name)
    assert norm == pytest.approx(expected)


def test_k13_sediment_work_and_endpoints(monkeypatch, backend):
    def build():
        model = build_case('sediment', 20, 'batched_stiff')
        model.reaction_backend = backend
        return model
    model = build()
    y, stats = _solve(model, model.species)
    off, off_stats = _off(monkeypatch, build, model.species)
    _bitwise(y, off)
    assert stats == off_stats


def test_k14_independent_cells_and_threads(backend):
    ca = np.array([0.5 + 5e-13, 0.3, 0.5 + 1e-6, 0.7, 0.5])
    names = ('Ca', 'M')
    y, work = _solve(_sat(backend, ca=ca, N=len(ca)), names)
    cells = [_solve(_sat(backend, ca=value), names) for value in ca]
    _bitwise(y, np.hstack([state for state, _ in cells]))
    assert_array_equal(_attempts(work), np.sum([_attempts(stats) for _, stats in cells], axis=0))
    if backend == 'compiled':
        parallel, parallel_work = _solve(_sat(backend, ca=ca, N=len(ca), reaction_threads=2), names)
        _bitwise(y, parallel)
        assert work == parallel_work


def _implicit(backend, *, dt=0.25, **options):
    model = _batch(backend, {'X': 1.0, 'DIC': 1.0, 'Ca': 1.0, 'M': 0.0},
                   {'Rp': 'k * (Ca * CO3 / K - 1)', 'Rx': '3 * X'},
                   {'X': '-Rx', 'DIC': 'Rx - Rp - ks * CO3', 'Ca': 'Rx - Rp - ks * Ca',
                    'M': 'Rp', 'Bg': '0', 'pH': '0'}, {'k': 1e6, 'K': 0.2, 'ks': 0.3},
                   tend=2.0, dt=dt, ph_coupling='implicit', **options)
    model.add_species('Bg', 1.2, negative_policy='allow')
    model.add_species('pH', 8.0, negative_policy='raise')
    model.add_acid(('CO2', 'HCO3', 'CO3'), (6.2, 10.1), total='DIC')
    model.add_background_charge('Bg')
    return model


@pytest.mark.parametrize('backend, route', [('numpy', None), ('compiled', 'dense'), ('compiled', 'sparse')])
def test_k15_implicit_ph(monkeypatch, backend, route):
    _require_backend(backend)
    if route:
        monkeypatch.setattr(reaction_backend, '_STAGE_LU', route)
    names = ('DIC', 'Ca', 'M', 'pH')
    reference, _ = _solve(_implicit('numpy', dt=0.01, rtol=1e-8, atol=1e-12), names)
    model = _implicit(backend)
    y, _ = _solve(model, names)
    if route:
        lowering = model.dynamic_functions['reaction_lowering'][1]
        assert ('def _try_sparse' in reaction_backend._selected_source(lowering)) == (route == 'sparse')
    _accurate(y, reference[:, 0])


def test_k16_old_stats_pickle_can_continue(backend):
    model = _s1_batch(backend=backend)
    stats = rosenbrock.ReactionSolverStats(calls=2)
    object.__delattr__(stats, 'node_crossing_unresolved')
    old = pickle.loads(pickle.dumps(stats))
    assert old.node_crossing_unresolved == 0
    model._reaction_solver_stats = old
    model._record_reaction_stats(rosenbrock._Work(node_crossing_unresolved=1), 'ros3', None,
                                 np.zeros(1), np.zeros(1))
    assert model.reaction_solver_stats.calls == 3
    assert model.reaction_solver_stats.node_crossing_unresolved == 1


def test_k17_compiled_template_and_constants():
    for source, expected in {
        'SOURCE': '659084aaa7328a93460d417bba7e9b76f2b785968174c169b39e382fd3d3e38b',
        'SPARSE_SOURCE': 'f78d44de5f7925d99aaccb447127f4aa351e4db0a85345ca6e836fddf77c3838',
        'DENSE_ROUTE_SOURCE': 'c36471003d091fecbd0e71ca5fb7c630b83cdfc8275abff1714eb4985b9fb47e',
    }.items():
        assert sha256(getattr(_ros3_numba, source).encode()).hexdigest() == expected
    compile(_ros3_numba.crossing_driver(), '<crossing-driver>', 'exec')
    # Evaluate the constants without importing the optional native engine.
    constants = ast.parse(_ros3_numba.SOURCE + _ros3_numba.CROSSING_SOURCE)
    constants.body = [node for node in constants.body if isinstance(node, ast.Assign)]
    scope = {'_GAMMA': rosenbrock._GAMMA}
    exec(compile(constants, '<crossing-constants>', 'exec'), scope)
    for constant in ('_CROSSING_LIMIT', '_CROSSING_MIN_FACTOR', '_CROSSING_MAX_FACTOR', '_CROSSING_TAKEOVER',
                     '_CROSSING_END', '_LATE_START_MIN_FACTOR', '_LATE_START_MAX_FACTOR',
                     '_LATE_START_SEEN', '_LOST_SUPPLY_TRACE', '_LOST_SUPPLY_JOINT',
                     '_LOST_SUPPLY_SINGLE', '_LOST_SUPPLY_FACTOR'):
        assert scope[constant] == getattr(rosenbrock, constant)



@pytest.mark.parametrize('rate', ['idle_infinite_feed', 'unfed_overflow', 'absent_mineral'])
def test_n1_n2_n3_inactive_rates_preserve_sat(backend, rate):
    names = ('Ca', 'M')
    tend = 0.1 if rate == 'unfed_overflow' else 0.2
    reference, reference_stats = _solve(_sat(backend, tend=tend), names)
    model = _sat(backend, tend=tend)
    if rate == 'idle_infinite_feed':
        model.constants.update(a=1e200, b=1e200)
        model.rates['Rb'] = '-Ca'
        model.dcdt.update(Ca='-Rp - Rs + a * (b * Rb)', M='Rp + a * (b * Rb)')
        assert reference_stats.node_attempts == 13
    elif rate == 'unfed_overflow':
        model.add_species('X', 13.0)
        model.rates['Q'] = '1e308 * sin(X)'
        model.dcdt['X'] = 'where(X > 20, Q, -100)'
        # The check for late starts evaluates the end of one step.
        reference_stats = replace(reference_stats, **{name: getattr(reference_stats, name) + 1 for name in (
            'rhs_calls', 'rhs_node_evals', 'jac_calls', 'jac_node_evals')})
    else:
        model.add_species('Z', 0.0, negative_policy='allow')
        model.rates['Rz'] = 'sqrt(Z) * (0.1 - Ca)'
        model.dcdt['Z'] = '-Rz'
    y, stats = _solve(model, names)
    _bitwise(y, reference)
    assert stats == reference_stats


def test_n3_stationary_absent_mineral_preserves_pair_takeover(backend):
    model = _pair(backend, 1e9)
    model.add_species('Z', 0.0, negative_policy='allow')
    model.rates['Rz'] = 'sqrt(Z) * (0.1 - C)'
    model.dcdt['Z'] = '-Rz'
    y, stats = _solve(model, ('Mn', 'C', 'M', 'Z'))
    _accurate(y, [*PAIR_REFERENCE[1e9], 0.0])
    assert stats.node_attempts <= 300


def test_n4_overflowing_takeover_does_not_accept_step(backend):
    model = _batch(backend, {'A': 1.0}, {'R1': '3 - 4 * (A - 1)', 'R2': '1e308 * ((A - 1) - 0.9)'},
                   {'A': 'R1 - 2 * R2 + 4 * (A - 1) - 1.9'}, {}, tend=1.0, dt=1.0)
    with np.errstate(over='ignore', invalid='ignore'), pytest.raises(NumericalInstabilityError, match=r"species 'A'"):
        model.solve(verbose=False)


@pytest.mark.parametrize('dt', [None, 0.1, 3.0], ids=['sat', 'decay-short', 'decay-long'])
def test_n5_infinite_counted_feed_retries(backend, dt):
    names = ('Ca', 'M')
    if dt is None:
        model = _sat(backend)
        _, plain = _solve(_sat(backend), names)
        reference = [0.3, 0.2]
        model.dcdt['Ca'] = '-a * (b * Rp) - Rs'
    else:
        model = _decay(backend, dt)
        _, plain = _solve(_decay(backend, dt), names)
        reference = [0.211404773, 0.538808159]
        model.dcdt['Ca'] = 'Rx - a * (b * Rp) - Rs'
    model.constants.update(k=1e-301, a=1e155, b=1e154)
    model.dcdt['M'] = 'a * (b * Rp)'
    y, stats = _solve(model, names)
    _accurate(y, reference)
    assert stats.node_rejected > plain.node_rejected
    if dt is not None:
        assert stats.node_attempts <= 2 * plain.node_attempts


def test_n6_failed_late_solve_retries(monkeypatch, backend):
    monkeypatch.setattr(reaction_backend, '_STAGE_LU', 'dense')
    if backend == 'numpy':
        step = rosenbrock._ros3_step

        def invalid_late_factors(*args):
            trial, error, valid, k1, factors, base = step(*args)
            # The ordinary stages are complete. Only the diagnostic solve
            # receives these factors.
            bad_factors = [(k, np.full_like(lu, np.nan), pivots) for k, lu, pivots in factors]
            return trial, error, valid, k1, bad_factors, base

        monkeypatch.setattr(rosenbrock, '_ros3_step', invalid_late_factors)
    else:
        source = _ros3_numba.CROSSING_DENSE_SOURCE
        anchor = 'return _solve(matrix, pivots, late)'
        assert source.count(anchor) == 1
        monkeypatch.setattr(_ros3_numba, 'CROSSING_DENSE_SOURCE', source.replace(anchor, 'return False'))
    y, stats = _solve(_sat(backend), ('Ca', 'M'))
    _accurate(y, [0.3, 0.2])
    assert stats.node_rejected > 2


def test_n6_refused_sparse_late_solve_uses_dense_factors(monkeypatch):
    _require_backend('compiled')
    monkeypatch.setattr(reaction_backend, '_STAGE_LU', 'sparse')
    names = ('Ca', 'M')
    reference, reference_stats = _solve(_late_crossing('compiled', 1e8), names)
    source = _ros3_numba.CROSSING_SPARSE_SOURCE
    anchor = 'if _sparse_solve(lu, original, k1, late, tiny):'
    assert source.count(anchor) == 1
    monkeypatch.setattr(_ros3_numba, 'CROSSING_SPARSE_SOURCE', source.replace(anchor, 'if False:'))
    y, stats = _solve(_late_crossing('compiled', 1e8), names)
    _bitwise(y, reference)
    assert stats == replace(reference_stats, lu_node_factors=reference_stats.lu_node_factors + 13)


def test_n7_old_recorder_stats_read_attach_append_export(tmp_path):
    import pandas as pd

    model = _batch('numpy', {'A': 0.7, 'P': 0.2}, {'R': 'A / (A + 1)'},
                   {'A': '-R', 'P': 'R'}, {}, streaming=True)
    recorder = Recorder(model)
    recorder.append(model.step(0.1))
    state = recorder.__getstate__()
    # Represent a 4.33.0 state and also exercise short numeric and text columns.
    del state['_reaction_stats']['node_crossing_unresolved']
    state['_clamp_summary']['max_correction'] = []
    state['_reaction_stats']['last_route'] = []
    del state['_monolithic_stats']['backend']

    restored = Recorder.__new__(Recorder)
    restored.__setstate__(state)
    column = 'reaction_node_crossing_unresolved'
    old = restored.solver_stats()
    assert np.isnan(old[column].iloc[0])
    assert np.isnan(old['clamp_max_correction'].iloc[0])
    assert old['reaction_last_route'].iloc[0] is None
    assert restored._monolithic_stats['backend'] == [None]

    restored.attach(model)
    restored.append(model.step(0.1))
    assert_array_equal(restored.solver_stats()[column], [np.nan, 0.0])
    path = tmp_path / 'solver-stats.csv'
    restored.solver_stats().to_csv(path, index=False)
    assert_array_equal(pd.read_csv(path)[column], [np.nan, 0.0])


CLAMP_FORMS = [
    'k * where(Ca > K, Ca - K, 0)', 'k * where(Ca >= K, Ca - K, 0)', 'k * where(K < Ca, Ca - K, 0)',
    'k * where(Ca <= K, 0, Ca - K)', 'k * where(Ca - K > 0, Ca - K, 0)',
    'where(k * (Ca - K) > 0, k * (Ca - K), 0)', 'where(Ca > K, k * (Ca - K) * M / (M + 1e-12), 0)',
    'k * M / (M + 1e-12) * where(Ca > K, Ca - K, 0)', 'where(M > 0, k * where(Ca > K, Ca - K, 0), 0)',
    '-k * where(Ca > K, K - Ca, 0)', '-1 * where(k * (K - Ca) < 0, k * (K - Ca), 0)',
    'k * where(K > Ca, 0, Ca - K)',
    'k * K * where(Ca / K > 1.0, Ca / K - 1, 0)',
    'k * K * where(1.0 < Ca / K, Ca / K - 1, 0)',
    'k * K * where(Ca / K > 1, Ca / K - 1.0, 0)',
    'k * K * where(1 < Ca / K, Ca / K - 1.0, 0)']


@pytest.mark.parametrize('signed', [False, True], ids=['auto', 'signed'])
@pytest.mark.parametrize('backend, form', [
    *(('numpy', form) for form in CLAMP_FORMS), ('compiled', CLAMP_FORMS[0]), ('compiled', CLAMP_FORMS[9]),
    ('compiled', CLAMP_FORMS[-4]), ('compiled', CLAMP_FORMS[-1])])
def test_w1_hand_written_clamp_matches_automatic_clamp(backend, form, signed):
    _require_backend(backend)
    _, automatic = _solve(_sat(backend), ('Ca', 'M'))
    model = _sat(backend, rate=form, non_negative_rates=not signed)
    assert len(model_program(model).crossings) == 1
    y, stats = _solve(model, ('Ca', 'M'))
    _accurate(y, [0.3, 0.2])
    assert stats.node_attempts == automatic.node_attempts


_OMEGA = 'Mn * C / K'
PAIR_FORMS = {
    'greater': (f'k * where({_OMEGA} > 1, {_OMEGA} - 1, 0)', f'k * M * where({_OMEGA} < 1, 1 - {_OMEGA}, 0)'),
    'greater-equal': (f'k * where({_OMEGA} >= 1, {_OMEGA} - 1, 0)', f'k * M * where({_OMEGA} <= 1, 1 - {_OMEGA}, 0)'),
    'factor-inside': (f'where({_OMEGA} > 1, k * ({_OMEGA} - 1), 0)', f'where({_OMEGA} < 1, k * M * (1 - {_OMEGA}), 0)'),
    'mirrored': (f'k * where({_OMEGA} > 1, {_OMEGA} - 1, 0)', f'-k * M * where({_OMEGA} < 1, {_OMEGA} - 1, 0)')}


# With non_negative_rates=True, the other pairs use the automatic clamp and keep the steps of 4.34.1.
@pytest.mark.parametrize('backend, form, signed', [
    ('numpy', 'greater', False), ('compiled', 'greater', False),
    *(('numpy', form, True) for form in PAIR_FORMS), ('compiled', 'greater-equal', True)])
def test_w2_hand_written_pair_sees_the_takeover(monkeypatch, backend, form, signed):
    _require_backend(backend)

    def build():
        return _pair(backend, 1e9, rates=PAIR_FORMS[form], non_negative_rates=not signed)
    names = ('Mn', 'C', 'M')
    assert len(model_program(build()).crossings) == 2
    y, stats = _solve(build(), names)
    _, off = _off(monkeypatch, build, names)
    _accurate(y, PAIR_REFERENCE[1e9])
    assert stats.node_attempts <= 1.55 * off.node_attempts


def test_w2_mirrored_half_predicts_the_same_transfers():
    def predictions(dissolution, sign=''):
        program = reaction_ir.compile_reactions(
            ('Ca', 'M'), {}, {'k': 2.0, 'K': 0.5}, {'R': 'k * where(Ca > K, Ca - K, 0)', 'Q': dissolution},
            {'Ca': f'{sign}Q - R', 'M': f'R - ({sign}Q)'}, N=2, non_negative_rates=False)
        assert len(program.crossings) == 2
        return program.rhs_jac_crossings(np.array([[0.3, 0.8], [0.2, 0.7]]), {'k': 2.0, 'K': 0.5}, np.arange(2))
    plain = predictions('k * M * where(Ca < K, K - Ca, 0)')
    for mirrored in (predictions('-k * M * where(Ca < K, Ca - K, 0)'),
                     predictions('k * M * where(Ca < K, Ca - K, 0)', '-')):
        for expected, actual in zip(plain, mirrored):
            assert_array_equal(actual, expected)


@pytest.mark.parametrize('rate', [
    'where(Ca > K, k, 0)', 'where(Ca > K, Ca - 0.4, 0)', 'where(Ca > K, 2 * (Ca - K), Ca - K)',
    'where(Ca > K, Ca / K - 1, 0)', 'where(Ca == K, 0, Ca - K)', 'where(M > 0, Ca - K, 0)', '(Ca - K) * (Ca > K)',
    'where((Ca > K) & (M > 0.1), Ca - K, 0)', 'where(Ca > K, (Ca - K) ** 2, 0)', 'where(Ca > K, -k * (Ca - K), 0)',
    'where(Ca > K, (M - 0.1) * (Ca - K), 0)', 'where(Ca > K, (Ca - K) / (M - 0.1), 0)',
    'where(Ca > K, M - K, 0)', 'where(Ca > K, M / (Ca - K), 0)', 'k * where(M > 0, M, 0)', 'where(Ca > K, Ca - K, 1)'])
def test_w3_other_forms_change_nothing(monkeypatch, rate):
    def lower():
        program = reaction_ir.compile_reactions(
            ('Ca', 'M'), {}, {'k': 2.0, 'K': 0.5}, {'R': rate}, {'Ca': '-R', 'M': 'R'}, N=2, non_negative_rates=False)
        return program.ir, reaction_lowering.lower(program).key
    program = lower()
    monkeypatch.setattr(reaction_ir, '_CROSSING_CONTROL', False)
    assert program == lower()


def test_w4_hand_written_clamp_next_to_an_automatic_clamp_keeps_its_checks(backend):
    # R fades inside the step. If the check watched R too, R would excuse the
    # reverse step of Q, and the first attempt would end 9e4 tolerance units off.
    model = _batch(backend, {'A': 0.499999995, 'X': 0.0},
                   {'R': 'k * exp(-1e4 * X) * where(A > K, A - K, 0)', 'Q': 'k * (K - A)'},
                   {'A': '0.5 - R + Q', 'X': '1'}, {'k': 1e8, 'K': 0.5}, tend=0.1, dt=0.1)
    assert len(model_program(model).crossings) == 1
    y, _ = _solve(model, ('A',))
    _accurate(y, [0.549510622198])


@pytest.mark.parametrize('rates, digest', [
    ({'R': 'k * (A - K)', 'S': '0.5 * R'}, '785fa588f0894c93'),
    ({'R': 'A - B', 'S': 'B * R / (B + 1) - 0.1'}, 'a269c7a63c4f2b2b'),
    ({'R': 'k * (A > K) * (A - K)', 'S': 'exp(-A) * R'}, 'b8dc4d0da0d336f0')], ids=['constant', 'nested', 'smooth'])
def test_w5_model_without_where_keeps_the_program_of_4_34_1(rates, digest):
    ir = reaction_ir.compile_reactions(('A', 'B'), {}, {'k': 2.0, 'K': 0.5}, rates, {'A': '-R - S', 'B': 'S'}, N=2).ir
    assert ir.crossings
    assert sha256(repr((ir.nodes, ir.crossings)).encode()).hexdigest()[:16] == digest


@pytest.mark.parametrize('factor', ['(1 - 2)', '(a - b)'], ids=['literals', 'named-constants'])
def test_w5_negative_constant_factor_keeps_steps(monkeypatch, backend, factor):
    # The automatic clamp holds S at zero, so the reverse step of R moves nothing.
    def build():
        return _batch(backend, {'A': 0.51, 'P': 0.2}, {'R': 'k * where(A > K, A - K, 0)', 'S': f'{factor} * R'},
                      {'A': '-S - 1', 'P': 'S'}, {'k': 1e8, 'K': 0.5, 'a': 1.0, 'b': 2.0}, ode_max_substeps=4)
    y, stats = _solve(build(), ('A', 'P'))
    off, off_stats = _off(monkeypatch, build, ('A', 'P'))
    _bitwise(y, off)
    assert stats.node_attempts == off_stats.node_attempts


def test_w6_clamp_and_run_out_in_one_call(backend):
    # The hand-written clamp switches off, then the clipped reactant runs out.
    model = _sat(backend, rate='k * where(Ca > K, Ca - K, 0)', tend=0.8, dt=0.8)
    y, stats = _solve(model, ('Ca', 'M'))
    assert stats.node_positivity_rejected > 0
    assert 0.0 <= y[0, 0] <= 2 * ATOL
    _accurate(y[1:], [0.2])


@pytest.mark.parametrize('rate', ['{0} * where(Ca > K, Ca - K, 0)', 'where(Ca > K, {0} * (Ca - K), 0)'],
                         ids=['outside', 'inside'])
def test_w7_compile_work_grows_linearly_with_shared_factors(rate):
    def calls(depth):
        functions = {'f0': 'M + 1', **{f'f{i + 1}': f'f{i} * f{i}' for i in range(depth)}}
        count = 0

        def profile(frame, event, argument):
            nonlocal count
            count += event in ('call', 'c_call')
            if count > 200_000:
                raise RuntimeError('the compile work grows with the number of paths')
        previous = sys.getprofile()
        sys.setprofile(profile)
        try:
            reaction_ir.compile_reactions(('Ca', 'M'), functions, {'K': 0.5}, {'R': rate.format(f'f{depth}')},
                                          {'Ca': '-R', 'M': 'R'}, N=2, non_negative_rates=False, zero_floor=('Ca', 'M'))
        finally:
            sys.setprofile(previous)
        return count
    assert calls(24) <= 2.5 * calls(12)


@pytest.mark.parametrize('rate', ['where(A > 0.1, f8, 0)', 'where(f8 > 0.1, f8 + c - 0.1, c)'],
                         ids=['branch', 'compared'])
def test_w7_long_sum_in_another_form_compiles(rate):
    functions = {'f0': 'A', **{f'f{i + 1}': f'f{i}' + ' + c' * 100 for i in range(8)}}
    program = reaction_ir.compile_reactions(
        ('A',), functions, {'c': 1e-6}, {'R': rate}, {'A': '-R'}, N=2, non_negative_rates=False)
    assert not program.crossings


def test_w7_uncovered_sum_matches_crossing_control_off(monkeypatch, backend):
    def build():
        model = _batch(backend, {'A': 0.6}, {'R': 'where(f4 > K, f4 + c - K, 0)'},
                       {'A': '-R'}, {'K': 0.5, 'c': 1e-6},
                       tend=0.1, dt=0.1, non_negative_rates=False, negative_policy='raise')
        model.functions['f0'] = 'A'
        for i in range(4):
            model.functions[f'f{i + 1}'] = f'f{i}' + ' + c' * 100
        return model

    model = build()
    assert not model_program(model).crossings
    y, stats = _solve(model, ('A',))
    reference, reference_stats = _off(monkeypatch, build, ('A',))
    _bitwise(y, reference)
    assert stats.node_attempts == reference_stats.node_attempts


@pytest.mark.parametrize('rate', [
    'k * where(A >= K, A - K, 0) * where(M >= J, M - J, 0)',
    'k * where(A >= K, A - K, 0) * where(M > J, M - J, 0)',
    'k * where(A > K, A - K, 0) * where(M >= J, M - J, 0)',
    'k * where(A >= K, (A - K) * where(M >= J, M - J, 0), 0)',
    'k * where(M > J, (M - J) * where(A > K, A - K, 0), 0)',
    'k * where(M >= J, w * where(A >= K, A - K, 0) * (M - J), 0)',
    '-k * where(A >= K, K - A, 0) * where(J <= M, M - J, 0)',
], ids=['both-inclusive', 'left-inclusive', 'right-inclusive', 'nested', 'nested-strict', 'nested-scaled', 'mirrored'])
def test_w8_inclusive_clamp_factors_match_automatic(backend, rate):
    def build(rate, automatic):
        constants = {'k': 1e8, 'K': 0.5, 'J': 0.05}
        if 'w *' in rate:
            constants['w'] = 1.0
        return _batch(backend, {'A': 0.500001, 'M': 0.25}, {'R': rate},
                      {'A': '-1 - R', 'M': 'R'}, constants,
                      tend=0.1, dt=0.1, non_negative_rates=automatic, negative_policy='raise')

    names = ('A', 'M')
    expected, automatic = _solve(build('k * (A - K) * (M - J)', True), names)
    model = build(rate, False)
    assert len(model_program(model).crossings) == 1
    y, stats = _solve(model, names)
    _accurate(y, expected[:, 0])
    assert stats.node_attempts == automatic.node_attempts


@pytest.mark.parametrize('comparison', ['>=', '>'], ids=['inclusive', 'strict'])
def test_w8_nested_clamp_uses_same_attempts_with_small_limit(backend, comparison):
    def build(rate, automatic):
        return _batch(
            backend, {'A': 0.500001529, 'M': 0.05122168}, {'R': rate},
            {'A': '-eps - R', 'M': 'f + R'}, {'K': 0.5, 'J': 0.05, 'k': 1.2701e8, 'f': 0.026177, 'eps': 0.639421},
            tend=0.12756, dt=0.12756, non_negative_rates=automatic, negative_policy='raise', ode_max_substeps=24)

    names = ('A', 'M')
    expected, automatic = _solve(build('k * (A - K) * (M - J)', True), names)
    rate = f'k * where(M {comparison} J, (M - J) * where(A {comparison} K, A - K, 0), 0)'
    y, stats = _solve(build(rate, False), names)
    _accurate(y, expected[:, 0])
    assert stats.node_attempts == automatic.node_attempts == 22


@pytest.mark.parametrize('rate', [
    'k * M * where(A > K, A - K, 0)', 'where(A > K, k * M * (A - K), 0)', 'where(A > K, A - K, 0) / tau * M',
    '-k * M * where(A > K, K - A, 0)', 'M * where(A <= K, 0, k * (A - K))',
    '-tau * k * where(A > K, K - A, 0) * k * M', '-where(A > K, K - A, 0) * k * M',
    '(-1 / tau) * where(A > K, K - A, 0) * M', 'k * M * excess'])
def test_w8_factors_belong_to_the_watched_rate(backend, rate):
    # The linear model reverses the rate through M while A - K stays positive.
    def growth(rate, automatic):
        model = _batch(backend, {'A': 0.500001, 'M': 0.2}, {'R': rate}, {'A': '-1 - R', 'M': 'R'},
                       {'k': 1e8, 'K': 0.5, 'tau': 1e-8}, tend=0.1, dt=0.1, non_negative_rates=automatic)
        model.functions['excess'] = 'where(A > K, A - K, 0)'
        return model
    _, automatic = _solve(growth('k * M * (A - K)', True), ('A', 'M'))
    y, stats = _solve(growth(rate, False), ('A', 'M'))
    _accurate(y, [0.400000152, 0.200000848])
    assert stats.node_attempts == automatic.node_attempts


@pytest.mark.parametrize('rates', [
    {'R': 'excess', 'S': 'k * M * excess'}, {'R': 'k * excess', 'S': 'k * excess * M'},
    {'R': 'k * excess', 'S': 'M * R'}], ids=['bare', 'copy', 'rate-of-rate'])
def test_w8_rates_that_share_a_clamp_match_automatic_clamps(backend, rates):
    def shared(rates, excess, automatic):
        model = _batch(backend, {'A': 0.500001, 'M': 0.2, 'N': 0.1}, rates, {'A': '-1 - R - S', 'M': 'S', 'N': 'R'},
                       {'k': 1e8, 'K': 0.5}, tend=0.1, dt=0.1, non_negative_rates=automatic)
        model.functions['excess'] = excess
        return model
    expected, automatic = _solve(shared(rates, 'A - K', True), ('A', 'M', 'N'))
    y, stats = _solve(shared(rates, 'where(A > K, A - K, 0)', False), ('A', 'M', 'N'))
    _accurate(y, expected[:, 0])
    assert y[0, 0] == pytest.approx(0.4, abs=1e-5)
    assert stats.node_attempts == automatic.node_attempts


def test_w8_clamp_in_dcdt_is_watched_with_its_factors(backend):
    def model(rates, source, automatic):
        return _batch(backend, {'A': 0.500001, 'M': 0.2}, rates, {'A': '-1', 'M': source}, {'k': 1e8, 'K': 0.5},
                      tend=0.1, dt=0.1, non_negative_rates=automatic)
    _, automatic = _solve(model({'R': 'k * M * (A - K)'}, 'R', True), ('A', 'M'))
    y, stats = _solve(model({}, 'k * M * where(A > K, A - K, 0)', False), ('A', 'M'))
    _accurate(y, [0.400001, 0.20001000025])
    assert stats.node_attempts == automatic.node_attempts


@pytest.mark.parametrize('rates, watched', [
    ({'R': 'M * f', 'S': '2 * f'}, 2), ({'R': 'M * f', 'S': 'M * R'}, 2), ({'R': 'M * f', 'S': 'M * f + f'}, 2),
    ({'R': '(M - 0.1) * f + f', 'S': '0'}, 1), ({'R': 'f / (M + 1)', 'S': '(M + 1) / f + f'}, 2),
    ({'R': 'M * where(M > H, M - H, 0) * f', 'S': '0'}, 1), ({'R': 'M * f * where(M > H, M - H, 0)', 'S': '0'}, 1),
    ({'R': 'f', 'S': 'where(M > K, M - K, 1)'}, 1)],
    ids=['two-rates', 'rate-of-rate', 'also-alone', 'unknown-sign', 'divisor', 'two-clamps', 'two-clamps-swapped',
         'other-branch'])
def test_w8_each_rate_is_watched_once(rates, watched):
    program = reaction_ir.compile_reactions(
        ('A', 'M'), {'f': 'where(A > K, A - K, 0)'}, {'K': 0.5, 'H': 0.1}, rates, {'A': '-R - S', 'M': 'R + S'}, N=2,
        non_negative_rates=False)
    assert len(program.crossings) == watched


@pytest.mark.parametrize('rate, signed', [
    ('k * M * where(A > K, A - K, 0)', True), ('k * M * where(A > K, A - K, 0)', False), ('k * M * (A - K)', False)],
    ids=['hand-written-signed', 'hand-written-auto', 'automatic'])
def test_w10_growth_from_exactly_zero_stays_zero(backend, rate, signed):
    # The check follows any growth of M closely, so M must not start from a seed.
    model = _batch(backend, {'A': 0.5, 'M': 0.0}, {'R': rate}, {'A': '1 - R', 'M': 'R'}, {'k': 1e8, 'K': 0.5},
                   tend=0.5, non_negative_rates=not signed)
    assert len(model_program(model).crossings) == 1
    y, _ = _solve(model, ('A', 'M'))
    _accurate(y, [1.0, 0.0])


@pytest.mark.parametrize('rate', [
    'n * where(A > K, A - K, 0) * where(A > 1, 1, 2)', 'where(A > K, n * (A - K), 0) * (A > 0.1)',
    '-n * where(A > K, K - A, 0) * where(A > 1, 1, 2)', 'n * where(A < K, K - A, 0) * where(A > 1, 1, 2)',
])
def test_w11_integer_constant_keeps_the_compiled_backend(rate):
    pytest.importorskip('numba')
    model = _batch('compiled', {'A': 0.9}, {'R': rate}, {'A': '-R'}, {'n': 2, 'K': 0.5}, tend=0.01, dt=0.01,
                   non_negative_rates=False)
    assert len(model_program(model).crossings) == 1
    _, stats = _solve(model, ('A',))
    assert stats.last_backend == 'compiled'


def test_w11_gradient_is_binary64_for_a_float16_constant():
    # n * n is infinite in float16, but the rate multiplies n with A first.
    model = _batch('numpy', {'A': 1.0}, {'R': 'n * where(A > 0.5, A - 0.5, 0) * n * s'}, {'A': '-R'},
                   {'n': np.array([256], dtype=np.float16), 's': 1 / 65536}, tend=0.01, dt=0.01,
                   non_negative_rates=False)
    assert len(model_program(model).crossings) == 1
    y, stats = _solve(model, ('A',))
    _accurate(y, [0.5 + 0.5 * np.exp(-0.01)])
    assert stats.node_attempts == 1


def test_w11_long_product_in_a_mirrored_clamp_compiles():
    model = _batch('numpy', {'A': 0.4, 'M': 0.2}, {'R': 'where(A < K, f11 * (A - K), 0)'}, {'A': '-1', 'M': 'R'},
                   {'k': 1.0, 'K': 0.5}, tend=0.1, dt=0.1, non_negative_rates=False, negative_policy='raise')
    model.functions['f0'] = 'k'
    for i in range(11):
        model.functions[f'f{i + 1}'] = f'f{i}' + ' * k' * 100
    assert len(model_program(model).crossings) == 1
    y, _ = _solve(model, ('A', 'M'))
    _accurate(y, [0.3, 0.185])


def test_w9_numpy_kernel_is_built_once_on_first_use(monkeypatch):
    builds = []
    compile_crossings = reaction_ir._compile_crossings
    monkeypatch.setattr(reaction_ir, '_compile_crossings', lambda *args: builds.append(1) or compile_crossings(*args))
    model = _sat('numpy', rate='k * where(Ca > K, Ca - K, 0)')
    assert model_program(model).crossings
    assert not builds
    _solve(model, ('Ca', 'M'))
    assert len(builds) == 1


@pytest.mark.parametrize('max_substeps', [4096, 1])
def test_n2_idle_unfed_overflow_needs_one_attempt(backend, max_substeps):
    # The feed of Q is structurally present but zero for X <= 20. Without the
    # runtime filter its overflowing prediction rejects the step.
    model = _batch(backend, {}, {'Q': '1e308 * sin(X)'}, {}, {}, tend=1.0, dt=1.0,
                   ode_max_substeps=max_substeps)
    model.add_species('X', 13.0, negative_policy='allow')
    model.dcdt['X'] = 'where(X > 20, Q, -12)'
    assert len(model_program(model).crossings) == 1
    y, stats = _solve(model, ('X',))
    assert y[0, 0] == pytest.approx(1.0, rel=0, abs=ATOL)
    assert stats.node_attempts == 1




# A rate that starts late: off at the start of a step and in its stages, on at the end.

def _late(backend, *, hand=False, k=1e9, b=0.45, **options):
    # B rises by v = 1 and reaches K at t = K - b.
    rate = 'k * where(B > K, B - K, 0)' if hand else 'k * (B - K)'
    return _batch(backend, {'B': b}, {'S': rate}, {'B': 'v - S'}, {'k': k, 'K': 0.5, 'v': 1.0}, tend=0.1,
                  non_negative_rates=not hand, **options)


def _two_thresholds(backend, *, excess=1e-5, b=0.45, k=1e9, u=0.1, **options):
    # A stops its rate early in the step, B starts its rate late.
    return _batch(backend, {'A': 0.5 + excess, 'B': b}, {'R': 'k * (A - K)', 'S': 'k * (B - K)'},
                  {'A': '-u - R', 'B': 'v - S'}, {'k': k, 'K': 0.5, 'u': u, 'v': 1.0}, tend=0.1, **options)


@pytest.mark.parametrize('hand', [False, True], ids=['automatic', 'hand-written'])
@pytest.mark.parametrize('k', [10.0, 1e4, 1e9])
@pytest.mark.parametrize('b', [0.41, 0.45, 0.455])
def test_l1_rate_that_starts_late_is_not_missed(backend, hand, k, b):
    y, _ = _solve(_late(backend, hand=hand, k=k, b=b), ('B',))
    _accurate(y, [0.5 - expm1(-k * (0.1 - (0.5 - b))) / k])


@pytest.mark.parametrize('start', [0.0, 0.2])
@pytest.mark.parametrize('argument, order', [('A * B', 1), ('A * B / K', 0)], ids=['product', 'ratio'])
def test_l2_late_start_with_a_curved_argument(backend, start, argument, order):
    # With A = B = 0 the argument has no slope at the start of the step. Saturation is reached at 60 % of the step.
    threshold = 'K' if order else '1'
    model = _batch(backend, {'A': start, 'B': start, 'M': 0.0}, {'R': f'k * ({argument} - {threshold})'},
                   {'A': 'u - R', 'B': 'u - R', 'M': 'R'}, {'k': 1e10, 'K': (start + 0.06) ** 2, 'u': 1.0}, tend=0.1)
    y, _ = _solve(model, ('A', 'B', 'M'))
    _accurate(y, [start + 0.06, start + 0.06, 0.04])


@pytest.mark.parametrize('distance', [-1e-6, 1e-6])
def test_l3_rate_that_is_barely_on_in_the_second_stage(backend, distance):
    # The second stage of a constant supply is at gamma * h. A rate that starts just before it is almost zero there.
    start = 0.5 - rosenbrock._GAMMA * 0.1 * (1 - distance)
    model = _batch(backend, {'B': start}, {'S': 'k * (B - K)'}, {'B': 'v - S'}, {'k': 100.0, 'K': 0.5, 'v': 1.0},
                   tend=0.1)
    y, _ = _solve(model, ('B',))
    _accurate(y, [0.5 - expm1(-100.0 * (0.1 - (0.5 - start))) / 100.0])


def test_l4_late_starts_in_some_cells(backend):
    # Off for the whole step, two late starts, and on from the beginning.
    b = np.array([0.3, 0.45, 0.41, 0.6])
    y, _ = _solve(_late(backend, b=b, N=len(b)), ('B',))
    _accurate(y.T, [0.4, 0.5, 0.5, 0.5])
    _bitwise(y, np.hstack([_solve(_late(backend, b=value), ('B',))[0] for value in b]))


def test_l4_rejected_cell_does_not_evaluate_its_trial_clamp(monkeypatch):
    # The first full trial of the cell with k = 2 makes the exponent negative.
    k, probed = np.array([0.0, 2.0]), []
    original = reaction_ir.ReactionProgram.rhs_clamps
    monkeypatch.setattr(reaction_ir.ReactionProgram, 'rhs_clamps',
                        lambda self, y, *args: (probed.append(y[0].min()), original(self, y, *args))[1])
    model = _batch('numpy', {'X': 1.0}, {'R': '(X - 2) * 10**where(X < 0.12, -1, 0)'},
                   {'X': '-k * X - R'}, {'k': k}, N=2, tend=1.0, dt=1.0)
    y, stats = _solve(model, ('X',))
    _accurate(y.T, np.exp(-k))
    assert stats.node_rejected > 0
    assert min(probed) > 0.12


@pytest.mark.parametrize('case', ['batch', 'column'])
def test_l4_invalid_trial_clamp_does_not_stop_the_solve(case):
    # The first reaction endpoint crosses the power's domain boundary. The column transports X before the next call.
    first_step = 0.7406853706495286  # ROS3 with the 4.35.2 crossing check
    if case == 'batch':
        model = Batch(1.0, 1.0, ode_method='batched_stiff', reaction_backend='numpy')
        model.add_species('X', 1.0)
        expected = [[1.0, first_step]]
    else:
        model = Column(2.0, 1.0, 2.0, 1.0, ode_method='batched_stiff', reaction_backend='numpy')
        model.add_species(1.0, 'X', 10.0, 1.0, 1.0, 'constant', 1.0, 'constant')
        expected = [[1.0, 1.0, 1.0], [1.0, first_step, 0.8978340043947732], [1.0, 1.0, 1.0]]
    model.rates['R'] = '(X - 2) * 10**where(X < 0.74075, -1, 0)'
    model.dcdt['X'] = '-0.3 * X - R'
    _solve(model, ('X',))
    np.testing.assert_allclose(model.species['X']['concentration'], expected, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize('order', [[0, 1], [1, 0]])
@pytest.mark.parametrize('case', ['clamp', 'other rate'])
def test_l4_invalid_trial_does_not_hide_a_late_start_in_another_cell(case, order):
    # In one cell the trial leaves the domain of a power. S starts late in the other one.
    if case == 'clamp':
        constants = {'drive': np.array([0.0, 1.0])[order], 'k': np.array([0.3, 0.0])[order]}
        model = _batch('numpy', {'X': 1.0, 'Q': 1.0},
                       {'R': '(X - 2) * 10**where(X < 0.74075, -1, 0)', 'S': '100 * (X - 1.75)'},
                       {'X': 'drive - k * X - R', 'Q': 'S'}, constants, N=2, tend=1.0, dt=1.0, rtol=1e-3, atol=1e-6)
    else:
        model = _batch('numpy', {'X': 1.0, 'Q': 1.0}, {'S': '100 * (X - 1.75)'},
                       {'X': '1', 'Q': 'S * 10**where(X > L, -1, 0)'}, {'L': np.array([1.9, 3.0])[order]},
                       N=2, tend=1.0, dt=1.0)
    y, _ = _solve(model, ('Q',))
    assert y[0, order.index(1)] == pytest.approx(4.125, rel=1e-3)


def test_l5_start_that_moves_less_than_one_unit_adds_no_attempts(monkeypatch, backend):
    def build():
        return _late(backend, k=1e-5)
    y, stats = _solve(build(), ('B',))
    off, off_stats = _off(monkeypatch, build, ('B',))
    _bitwise(y, off)
    assert _attempts(stats) == _attempts(off_stats)
    # The check evaluates the end of the step once, and the counters show it.
    assert (stats.rhs_node_evals, stats.jac_node_evals) == (3, 2)


@pytest.mark.parametrize('limit', [0, 1])
def test_l6_late_starts_have_their_own_budget(monkeypatch, backend, limit):
    _limit_retries(monkeypatch, limit)
    y, _ = _solve(_late(backend), ('B',), unresolved=1 - limit)
    assert y[0, 0] == pytest.approx(0.5 if limit else 0.55, abs=1e-6)
    if limit == 0:
        # One rate stops and one starts in the same step. The step counts once.
        model = _batch(backend, {'A': 0.57, 'B': 0.45}, {'R': 'j * (A - K)', 'S': 'k * (B - K)'},
                       {'A': '-v - R', 'B': 'v - S'}, {'j': 0.1, 'k': 10.0, 'K': 0.5, 'v': 1.0}, tend=0.1)
        _, stats = _solve(model, ('A', 'B'), unresolved=1)
        assert stats.node_attempts == 1
        return
    # The stop of A uses the only retry for stops. The start of B still has its own.
    y, _ = _solve(_two_thresholds(backend, excess=1e-6, b=0.42, k=1e8, u=3.0), ('A', 'B'), unresolved=1)
    assert y[1, 0] == pytest.approx(0.5, abs=1e-6)
    # Two late starts in one step. The retry ends at the first one, and the solver then sees the second one.
    model = _batch(backend, {'A': 0.455, 'B': 0.42}, {'R': 'k * (A - K)', 'S': 'k * (B - K)'},
                   {'A': 'v - R', 'B': 'v - S'}, {'k': 100.0, 'K': 0.5, 'v': 1.0}, tend=0.1)
    y, _ = _solve(model, ('A', 'B'))
    _accurate(y, [0.5 - expm1(-100.0 * (b - 0.4)) / 100.0 for b in (0.455, 0.42)])


@pytest.mark.parametrize('case', ['vansjo', 'sediment', 'implicit-ph', 'hand-written'])
def test_l7_clamp_arguments_match_the_full_evaluation(case):
    model = {'implicit-ph': lambda: _implicit('numpy'), 'hand-written': lambda: _late('numpy', hand=True)}.get(
        case, lambda: workload(case))()
    program, constants = model_program(model), model._reaction_constants()
    y = np.random.default_rng(9).lognormal(-2, 3, (len(program.ir.dcdt), 40))
    if case == 'implicit-ph':
        y[list(model.species).index('DIC'), 0] = np.nan
    constants = {name: np.resize(value, 40) if np.ndim(value) else value for name, value in constants.items()}
    nodes = np.arange(40)
    with np.errstate(all='ignore'):
        expected = program.rhs_jac_crossings(y, constants, nodes)[2]
        assert_array_equal(program.rhs_clamps(y, constants, nodes), expected)
        if case == 'implicit-ph':
            assert np.isnan(expected[:, 0]).all()
            return
        lowering = reaction_lowering.lower(program)
        p, pg = lowering.params(constants, 40)
        actual = np.empty_like(expected)
        _kernel_scope(lowering)['_rhs_clamps'](y, p, pg, actual)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, equal_nan=True)


def test_l7_ph_independent_clamp_skips_the_ph_solve(monkeypatch, backend):
    model = _implicit(backend)
    model.rates['Rp'] = 'k * (Ca - K)'
    program, constants = model_program(model), model._reaction_constants()
    y = np.array([[1.0, 1.0], [1.0, 2.0], [0.8, 1.4], [0.0, 0.0], [1.2, 1.2], [8.0, 8.0]])
    nodes = np.arange(y.shape[1])
    expected = program.rhs_jac_crossings(y, constants, nodes)[2]
    assert expected.shape == (1, 2)
    assert np.isfinite(expected).all()

    if backend == 'numpy':
        def unexpected(*args):
            pytest.fail('A pH-independent clamp tried to solve pH')

        monkeypatch.setattr(_implicit_ph, 'roots', unexpected)
        actual = program.rhs_clamps(y, constants, nodes)
    else:
        lowered = reaction_lowering.lower(program)
        p, pg = lowered.params(constants, len(nodes))
        source = _ros3_numba.SOURCE + '\n' + lowered.source.replace('def _rhs', '@jit\ndef _rhs')
        name = '_test_ros3_ph_independent_clamp'
        native = reaction_backend._module(reaction_backend._import_numba(), name, source, None, {})
        try:
            actual = np.empty_like(expected)
            for node in nodes:
                native._rhs_clamps(y[:, node], p[:, node], pg[:, node], actual[:, node])
            assert not native._ph_root.signatures
        finally:
            sys.modules.pop(name)
    assert_array_equal(actual, expected)


def test_l8_partner_of_a_rate_that_stopped_costs_no_steps(backend):
    # Dissolution takes over at the threshold where precipitation stops. The late-start check costs no attempts:
    # the run needs 297 with and without it.
    y, stats = _solve(_pair(backend, 1e9), ('Mn', 'C', 'M'))
    _accurate(y, PAIR_REFERENCE[1e9])
    assert stats.node_attempts <= 325


def test_l9_partner_that_the_second_stage_has_seen_costs_no_steps(backend):
    # The curved argument puts dissolution beyond the tolerance of its inputs at the end of the step, but the
    # second stage has already seen it. Retries at the threshold end at the attempt limit here.
    saturation = 'Fe ** 3 * P ** 2 / K'
    model = _batch(backend, {'Fe': 0.5, 'P': 0.02, 'M': 0.05, 'X': 0.5},
                   {'Rp': f'k * ({saturation} - 1)', 'Rd': f'k * M * (1 - {saturation})',
                    'Rs': 'Fe / (Fe + 1e-6)', 'Rx': '5 * X'},
                   {'Fe': '-3 * Rp + 3 * Rd - Rs + Rx', 'P': '-2 * Rp + 2 * Rd', 'M': 'Rp - Rd', 'X': '-Rx'},
                   {'k': 1e6, 'K': 6e-4}, tend=0.1, rtol=1e-5, atol=1e-8)
    y, stats = _solve(model, ('Fe', 'P', 'M'))
    # Reference from Radau with rtol=1e-11 and atol=1e-13.
    np.testing.assert_allclose(y[:, 0], [0.63871406186254, 0.04798615076107, 0.03600692461946],
                               rtol=1e-5, atol=1e-8)
    assert stats.node_attempts <= 685


def test_l10_rate_with_a_factor_that_falls_during_the_step(backend):
    # With the slopes from the start of the step, the tolerance of A would hide the start.
    model = _batch(backend, {'A': 0.44, 'V': 1.0, 'M': 0.0}, {'R': 'k * V ** 6 * (A - K)'},
                   {'A': 'v - R', 'V': '-w', 'M': 'R'}, {'k': 1e11, 'K': 0.5, 'v': 1.0, 'w': 9.0}, tend=0.1)
    y, _ = _solve(model, ('A', 'M'))
    speed = 1e11 * 0.1 ** 6  # at the end, where V = 0.1
    excess = (1.0 - 6 * 9.0 / (0.1 * speed)) / speed
    _accurate(y, [0.5 + excess, 0.04 - excess])


@pytest.mark.parametrize('rate, change', [('k * where(X > K, X - K, 0)', 'X * R'),
                                          ('where(O < 0.4, k * where(X > K, X - K, 0), 0)', 'R')],
                         ids=['factor', 'redox-switch'])
def test_l16_rate_without_a_feed_at_the_start_of_the_step(backend, rate, change):
    model = _batch(backend, {'X': 0.0, 'O': 1.0, 'Q': 1.0}, {'R': rate}, {'X': 'u', 'O': '-u', 'Q': change},
                   {'k': 10.0, 'K': 0.7, 'u': 1.0}, tend=1.0, dt=1.0)
    y, _ = _solve(model, ('Q',))
    _accurate(y, [1.0 + 10.0 * ((1 - 0.7 ** 3) / 3 - 0.7 * (1 - 0.7 ** 2) / 2) if change == 'X * R' else 1.45])


@pytest.mark.parametrize('k', [1.0, 100.0])
def test_l11_start_at_the_beginning_of_the_step_costs_nothing(backend, k):
    # One rate stops and its opposite starts at t = 0. The second stage has seen both, and the net rate is linear.
    model = _batch(backend, {'X': 0.5, 'Q': 1.0},
                   {'R': 'k * where(X >= K, X - K, 0)', 'P': 'k * where(X < K, K - X, 0)'},
                   {'X': 'v', 'Q': 'R - P'}, {'k': k, 'K': 0.5, 'v': 1.0}, tend=1.0, dt=1.0, non_negative_rates=False)
    y, stats = _solve(model, ('Q',))
    _accurate(y, [1.0 + k / 2])
    assert stats.node_attempts == 1


def test_l11_late_start_from_exactly_zero_clamp_argument(backend):
    # The argument starts at zero, becomes negative, and switches on when X reaches K.
    threshold = 0.7
    model = _batch(backend, {'X': 0.0, 'Q': 1.0}, {'R': 'k * X * (X - K)'}, {'X': 'u', 'Q': 'R'},
                   {'k': 10.0, 'K': threshold, 'u': 1.0}, tend=1.0, dt=1.0)
    y, _ = _solve(model, ('Q',))
    _accurate(y, [1.0 + 10.0 * ((1 - threshold ** 3) / 3 - threshold * (1 - threshold ** 2) / 2)])


def test_l12_opposite_rate_that_has_stopped_does_not_hide_a_start(backend):
    # P moves almost nothing. Its curved argument is far below zero at the end of the step, where R has started.
    model = _batch(backend, {'X': 0.0, 'Q': 1.0},
                   {'R': '10 * (X - 0.8)', 'P': 'e - 25 * where(X > 0.6, 1, 0) * (X - 0.6) ** 2'},
                   {'X': 'v', 'Q': 'R - P'}, {'e': 1e-9, 'v': 1.0}, tend=1.0, dt=1.0)
    y, _ = _solve(model, ('Q',))
    _accurate(y, [1.2])


def test_l13_first_precipitation_beside_a_dissolution_rate(backend):
    model = _batch(backend, {'A': 0.4, 'M': 0.0}, {'Rp': 'k * (A / K - 1)', 'Rd': 'k * M * (1 - A / K)'},
                   {'A': 'u - Rp + Rd', 'M': 'Rp - Rd'}, {'k': 1e8, 'K': 0.46, 'u': 1.0}, tend=0.1)
    y, _ = _solve(model, ('A', 'M'))
    _accurate(y, [0.46, 0.04])


def test_l14_first_mineral_with_a_reciprocal_saturation(backend):
    # Without iron and sulfide the argument is about -1e32, so the part of the step before the start rounds to 1.
    model = _batch(backend, {'Fe': 0.0, 'S': 0.0, 'M': 0.0}, {'R': 'k * (1 - K / (Fe * S))'},
                   {'Fe': 'u - R', 'S': 'u - R', 'M': 'R'}, {'k': 1e8, 'K': 0.49, 'u': 1.0}, tend=1.0, dt=1.0)
    y, _ = _solve(model, ('Fe', 'S', 'M'))
    _accurate(y, [0.7, 0.7, 0.3])


def test_l15_second_pass_of_a_call_has_a_new_budget(monkeypatch, backend):
    # Z of the second cell becomes negative. The call starts again for this cell, and the late start needs its retry.
    _limit_retries(monkeypatch, 1)
    model = _batch(backend, {'X': 0.1, 'Q': 1.0, 'Z': np.array([2.0, 0.95])}, {'R': 'X - K'},
                   {'X': 'u', 'Q': 'R', 'Z': '-u'}, {'K': 0.4, 'u': 1.0}, N=2, tend=1.0, dt=1.0,
                   ode_max_substeps=16, negative_policy='clip')
    with pytest.warns(RuntimeWarning, match='solved again'):
        y, _ = _solve(model, ('Q',))
    _accurate(y.T, [1.245, 1.245])


# Eight ways to write a clamp that is on at its threshold. The first four are on above K, the others below K.
AT_THRESHOLD = (
    'k * where(X >= K, X - K, 0)', 'k * where(X < K, 0, X - K)',
    '-k * where(X >= K, K - X, 0)', '-k * where(X < K, 0, K - X)',
    'k * M * where(X <= K, K - X, 0)', 'k * where(X > K, 0, K - X)',
    '-k * where(X <= K, X - K, 0)', '-k * where(X > K, 0, X - K)')


def _at_threshold(add_species, forms, m):
    """Every X starts at K and leaves the range of its clamp at once, so the clamps move nothing."""
    rates, dcdt = {}, {}
    for i, form in forms:
        sign = 1 if i < 4 else -1
        add_species(f'X{i}', 0.5)
        add_species(f'M{i}', m)
        rates[f'R{i}'] = form.replace('X', f'X{i}').replace('M', f'M{i}')
        dcdt.update({f'X{i}': f'{-sign} - {sign} * R{i}', f'M{i}': f'{sign} * R{i}'})
    return rates, dcdt


@pytest.mark.parametrize('place', ['rates', 'dcdt'])
def test_e1_clamp_that_leaves_its_threshold_moves_nothing(backend, place):
    model = _batch(backend, {}, {}, {}, {'k': 1e6, 'K': 0.5}, tend=0.1, non_negative_rates=place == 'dcdt')
    rates, dcdt = _at_threshold(model.add_species, list(enumerate(AT_THRESHOLD)), 0.2)
    if place == 'dcdt':
        dcdt = {name: re.sub(r'R\d', lambda rate: f'({rates[rate[0]]})', rhs) for name, rhs in dcdt.items()}
        rates = {}
    model.rates.update(rates)
    model.dcdt.update(dcdt)
    y, stats = _solve(model, [f'{name}{i}' for name in 'XM' for i in range(8)])
    _accurate(y, [0.4] * 4 + [0.6] * 4 + [0.2] * 8)
    assert stats.node_attempts == 1


def _threshold_column(coupling, backend='numpy'):
    model = Column(1.0, 0.5, 0.1, 0.1, ode_method='batched_stiff', reaction_backend=backend, coupling=coupling,
                   streaming=True, non_negative_rates=False)
    rates, dcdt = _at_threshold(
        lambda name, value: model.add_species(theta=1.0, name=name, init_conc=value, mobile=False),
        enumerate(AT_THRESHOLD), 0.2)
    model.constants.update(k=1e6, K=0.5)
    model.rates.update(rates)
    model.dcdt.update(dcdt)
    return model


def test_e2_operator_split_column_that_starts_at_the_threshold(backend):
    model = _threshold_column('operator_split', backend)
    model.step(0.1)
    for i in range(8):
        np.testing.assert_allclose(model.state[f'X{i}'], 0.4 if i < 4 else 0.6, rtol=0, atol=2e-6)
        np.testing.assert_allclose(model.state[f'M{i}'], 0.2, rtol=0, atol=2e-6)
    stats = model.reaction_solver_stats
    assert (stats.last_backend, stats.fallback_calls) == (backend, 0)
    assert stats.backend_calls == (stats.calls if backend == 'compiled' else 0)


def test_e3_change_of_the_whole_argument_decides(backend):
    # The threshold of R0 and R1 falls with time. X0 falls faster, so R0 stays off. X1 falls more slowly, so R1
    # starts at once. The argument of R2 is at rest at the start of the step and rises later. X3 rises, but its
    # threshold S rises faster, so R3 stays off.
    model = _batch(backend, {**{f'X{i}': 0.5 for i in range(4)}, **{f'M{i}': 0.2 for i in range(4)}, 'S': 0.5},
                   {'R0': 'k * where(X0 >= K - TIME, X0 - (K - TIME), 0)',
                    'R1': 'k * where(X1 >= K - TIME, X1 - (K - TIME), 0)', 'R2': 'k * where(X2 >= K, X2 - K, 0)',
                    'R3': 'k * where(X3 >= S, X3 - S, 0)'},
                   {'X0': '-1.5 - R0', 'X1': '-0.5 - R1', 'X2': 'TIME - R2', 'X3': '1 - R3', 'S': '2',
                    **{f'M{i}': f'R{i}' for i in range(4)}},
                   {'k': 1e9, 'K': 0.5}, tend=0.1, non_negative_rates=False)
    y, stats = _solve(model, ('X0', 'X1', 'X2', 'X3', 'M0', 'M1', 'M2', 'M3'))
    _accurate(y, [0.35, 0.4, 0.5, 0.6, 0.2, 0.25, 0.205, 0.2])
    assert stats.node_attempts == 1


def _digest(ir):
    return sha256(repr((ir.nodes, ir.crossings)).encode()).hexdigest()[:16]


@pytest.mark.parametrize('rate, digest', [
    ('k * where(X > K, X - K, 0)', '6cdc39a7f92e7a81'), ('k * where(X <= K, 0, X - K)', '83f32fc7b9835702'),
    ('k * where(X < K, K - X, 0)', 'b5f46bade3277795'), ('k * where(X >= K, 0, K - X)', '355b472d4573ced8'),
    ('where((X > 0) * n >= K, M * ((X > 0) * n - K), 0)', '16d03fd125373f1f'),
    ('k * where(pH >= K, pH - K, 0)', '83223ae1ffb6a710'),
    ('k * where(X + pH >= K, X + pH - K, 0)', '3b573620ecc64730')])
def test_e4_clamp_outside_the_rule_keeps_its_program(rate, digest):
    # The first four are off at their threshold. The difference of the fifth has no slope in any species. The last two
    # depend on an implicit pH, which moves with the ion X.
    dcdt, constants, structure = {'X': '-R', 'M': 'R'}, {'k': 2.0, 'K': 0.5, 'n': 1.0}, None
    if 'pH' in rate:
        dcdt['pH'] = '0'
        constants.update(dict.fromkeys(_implicit_ph.WATER_KEYS, 1.0))
        structure = _implicit_ph.Structure(((0, 1.0, ()),), (None, None), None)

    def program(**options):
        return reaction_ir.compile_reactions(tuple(dcdt), {}, constants, {'R': rate}, dcdt, N=2,
                                             non_negative_rates=False, implicit_ph=structure, **options)
    ir = program().ir
    assert len(ir.crossings) == 1
    assert ir == program(monolithic=True).ir  # no rule
    assert _digest(ir) == digest  # of version 4.35.7


def test_e5_slope_that_is_not_finite_below_the_threshold_does_no_harm(backend):
    # The slopes of R0 and R1 are NaN below K, those of R2 and R3 infinite at A = B = 0. All four clamps are off.
    rates = {'R0': 'k * where(X0 >= K, (X0 - K) * sqrt(X0 - K), 0)',
             'R1': 'k * where(X1 < K, 0, (X1 - K)**1.5 * (X1 - K))',
             'R2': 'k * where(sqrt(A) >= K, sqrt(A) - K, 0)',
             'R3': 'k * where(X3 >= K + sqrt(B), X3 - (K + sqrt(B)), 0)'}
    dcdt = {'X0': '1 - R0', 'X1': '1 - R1', 'A': '1 - R2', 'X3': '1 - R3', 'B': '0 * B', 'M': 'R0 + R1 + R2 + R3'}
    species = {'X0': 0.3, 'X1': 0.3, 'A': 0.0, 'X3': 0.3, 'B': 0.0, 'M': 0.2}
    y, stats = _solve(_batch(backend, species, rates, dcdt, {'k': 1e3, 'K': 0.5}, tend=0.1, non_negative_rates=False,
                             negative_policy='allow'), species)
    _accurate(y, [0.4, 0.4, 0.1, 0.4, 0.0, 0.2])
    assert stats.node_attempts == 1


def test_e6_negative_constant_does_not_turn_the_direction_around(backend):
    # X0 and X1 rise from K, so their clamps start at once. X2 and X3 fall from K, so theirs move nothing.
    forms = ('where(X{0} >= K, a * (X{0} - K), 0)', 'where(X{0} < K, 0, a * (X{0} - K))')
    species = {**{f'X{i}': 0.5 for i in range(4)}, **{f'M{i}': 0.2 for i in range(4)}}
    dcdt = {f'X{i}': f'{1 if i < 2 else -1} + R{i}' for i in range(4)}
    dcdt.update({f'M{i}': f'-R{i}' for i in range(4)})
    y, stats = _solve(_batch(backend, species, {f'R{i}': forms[i % 2].format(i) for i in range(4)}, dcdt,
                             {'a': -1e8, 'K': 0.5}, tend=0.1, non_negative_rates=False), species)
    _accurate(y, [0.5, 0.5, 0.4, 0.4, 0.3, 0.3, 0.2, 0.2])
    assert stats.node_attempts == 1


def test_e7_two_tests_or_a_ph_in_a_clamp_keep_the_backend(backend):
    # The slope of R in Ca and the change of Ca are tests, 0 or 1. The argument of Q changes with no species, and
    # the difference in P has no slope at all.
    model = _implicit(backend, dt=1.0, non_negative_rates=False)
    for terms in (model.rates, model.dcdt, model.constants):
        terms.clear()
    model.constants.update(K=1.0, p0=14.0, n=2.0)
    model.rates.update(R='where((X > 0) * Ca >= K, (X > 0) * Ca - K, 0)', Q='where(pH >= p0, pH - p0, 0)',
                       P='where((X > 0) * n >= K, DIC * ((X > 0) * n - K), 0)')
    model.dcdt.update(X='0 * X', DIC='0', Ca='(X > 0)', M='R + Q + P', Bg='0', pH='0')
    y, stats = _solve(model, ('Ca', 'M'))
    _accurate(y, [3.0, 4.0])
    assert stats.node_attempts == 2


def test_e8_direction_uses_binary64_for_int64_constants():
    n = np.array([3_500_000_000], dtype=np.int64)
    constants = {'n': n, 'L': 3.5e9}
    program = reaction_ir.compile_reactions(('X', 'M'), {}, constants, {'R': 'where(n * X >= L, n * X - L, 0)'},
                                            {'X': 'n', 'M': 'R'}, N=1, non_negative_rates=False)
    assert program.rhs_jac(np.array([[1.0], [0.2]]), constants, np.arange(1))[1][0, 1, 0] == 3.5e9


def test_e9_species_at_zero_moves_the_threshold(backend):
    # Both thresholds rise faster than X, because S and Y grow from 0. A slope that is masked at 0 would hide this.
    # The comparison of X1 reads Y = 1e-16 for 0, so its threshold starts at K + 1e-8.
    model = _batch(backend, {'X0': 0.5, 'X1': 0.5 + 1e-8, 'Y': 0.0, 'M0': 0.2, 'M1': 0.2},
                   {'R0': 'k * where(X0 >= K * (1 + S / h), X0 - K * (1 + S / h), 0)',
                    'R1': 'k * where(X1 >= K + sqrt(Y), X1 - (K + sqrt(Y)), 0)'},
                   {'X0': '0.2 - R0', 'X1': '0.2 - R1', 'Y': '1', 'M0': 'R0', 'M1': 'R1'},
                   {'k': 1e6, 'K': 0.5, 'h': 1.0}, tend=0.1, non_negative_rates=False, rtol=1e-3, atol=1e-6)
    model.add_species('S', 0.0, negative_policy='raise')
    model.dcdt['S'] = '1'
    y, stats = _solve(model, ('X0', 'X1', 'M0', 'M1'))
    _accurate(y, [0.52, 0.52 + 1e-8, 0.2, 0.2])
    assert stats.node_attempts == 1


def test_e10_implicit_ph_in_the_difference_keeps_the_slope(backend):
    # The only acid is absent, so the pH stays 7, where the slope of the root is NaN. X rises from K, so R starts at
    # once. The difference in S does not depend on the pH, so the rule holds: Z falls from K, and S moves nothing.
    model = _batch(backend, {'X': 0.5, 'Z': 0.5, 'M': 0.2, 'Q': 0.2, 'A': 0.0},
                   {'R': 'k * where(X + sqrt((pH - 7)**2) >= K, X + sqrt((pH - 7)**2) - K, 0)',
                    'S': 'k * where(Z >= K, Z - K, 0)'},
                   {'X': '0.2 - R', 'Z': '-1 - S', 'M': 'R', 'Q': 'S', 'A': '0', 'pH': '0'}, {'k': 1e6, 'K': 0.5},
                   tend=0.1, ph_coupling='implicit', non_negative_rates=False)
    model.add_species('pH', 7.0, negative_policy='raise')
    model.add_acid(('HA', 'An'), (5.0,), total='A')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        y, stats = _solve(model, ('X', 'Z', 'M', 'Q'))
    _accurate(y, [0.5 + 2e-7, 0.4, 0.22 - 2e-7, 0.2])
    assert stats.node_attempts == 1


@pytest.mark.parametrize('coupling, same', [('operator_split', False), ('monolithic', True)])
def test_e11_only_monolithic_columns_keep_the_program_without_the_rule(monkeypatch, coupling, same):
    with_rule = model_program(_threshold_column(coupling)).ir
    monkeypatch.setattr(reaction_ir._Tangents, '_moving_side', lambda self, condition, *_: condition)
    assert (model_program(_threshold_column(coupling)).ir == with_rule) is same
    assert (_digest(with_rule) == '6534a10dd339edaa') is same  # of version 4.35.7


def test_e12_monolithic_clamp_starts_at_once_if_transport_raises_its_species(backend):
    # The reactions alone would lower G. A clamp that waits until G is above K needs hundreds of attempts here.
    model = Column(1.0, 0.1, 0.1, 0.1, ode_method='batched_stiff', reaction_backend=backend, coupling='monolithic',
                   streaming=True, non_negative_rates=False)
    model.add_species(theta=1.0, name='G', D=0.01, init_conc=1.0, bc_top_value=2.0, bc_top_type='dirichlet',
                      bc_bot_value=0.0, bc_bot_type='flux')
    model.constants.update(k=1e6, K=1.0, s=0.1)
    model.rates['R'] = 'k * where(G >= K, G - K, 0)'
    model.dcdt['G'] = '-R - s * G / (G + 0.1)'
    model.step(0.1)
    np.testing.assert_allclose(model.state['G'][[1, -1]], [1.0, 0.990913], rtol=0, atol=2e-5)
    assert model.monolithic_solver_stats.attempts <= 20


def test_e14_change_that_cannot_be_computed_keeps_the_slope(backend):
    # Y - Z stays 0, where the root has an infinite slope. In the first cell Y and Z rest, in the second they grow.
    model = _batch(backend, {'X': 0.5, 'M': 0.2, 'Y': 0.0, 'Z': 0.0},
                   {'R': 'k * where(X + sqrt(Y - Z) >= K, X + sqrt(Y - Z) - K, 0)'},
                   {'X': 'w - R', 'M': 'R', 'Y': 'v', 'Z': 'v'},
                   {'k': 1e6, 'K': 0.5, 'w': 0.2, 'v': np.array([0.0, 1e-3])}, N=2, tend=0.1, non_negative_rates=False)
    y, stats = _solve(model, ('X', 'M'))
    _accurate(y.reshape(-1, 1), [0.5 + 2e-7] * 2 + [0.22 - 2e-7] * 2)
    assert stats.node_attempts == 2


def test_e15_infinite_change_has_a_direction(backend):
    # The slope of sqrt(Y) is infinite at 0. Y raises the threshold in the first cell and lowers it in the second, so
    # the clamps are off in the first cell only. S subtracts the terms in the other order.
    model = _batch(backend, {'X': 0.5, 'M': 0.2, 'Q': 0.2, 'Y': 0.0},
                   {'R': 'k * where(X >= K + sqrt(Y), X - (K + sqrt(Y)), 0)',
                    'S': '-k * where(X >= K + sqrt(Y), K + sqrt(Y) - X, 0)'},
                   {'X': '0', 'M': 'R', 'Q': 'S', 'Y': 'v'}, {'k': 1e6, 'K': 0.5, 'v': np.array([1.0, -1.0])}, N=2,
                   non_negative_rates=False, negative_policy='allow')
    program, constants, nodes = model_program(model), model._reaction_constants(), np.arange(2)
    y = np.array([species['concentration'][:, 0] for species in model.species.values()])
    if backend == 'compiled':
        jacobian = _native_kernel(program, constants, y, nodes, tuple(model.species))[1]
    else:
        jacobian = program.rhs_jac(y, constants, nodes)[1]
    assert_array_equal(jacobian[:, 1:3, 0], [[0.0, 0.0], [1e6, 1e6]])


def test_e16_direction_uses_binary64_for_float16_constants():
    # n * u is above the largest float16 number. X starts at the threshold of X - Y, below and above it. Y rises faster.
    model = _batch('numpy', {'X': np.array([1.0, 0.8, 2.5]), 'Y': 0.5, 'M': 0.0}, {},
                   {'X': 'u', 'Y': '2 * u', 'M': 'where(n * X - n * Y >= K, n * X - n * Y - K, 0)'},
                   {'n': np.full(3, 0.25, dtype=np.float16), 'K': 0.125, 'u': 4e5}, N=3, tend=1e-6, dt=1e-6,
                   non_negative_rates=False)
    y, stats = _solve(model, ('M',))
    _accurate(y.T, [0.0, 0.0, 3.25e-7])
    assert stats.node_attempts == 3
