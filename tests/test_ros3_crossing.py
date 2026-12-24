"""Accuracy, retry bounds, and backend parity for automatically clamped rates."""

import ast
from dataclasses import replace
from hashlib import sha256
from math import cos, exp, log1p
import pickle
import sys

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from benchmarks.benchmark_batched_reactions import build_case
from porousmedialab import Batch, Column, NumericalInstabilityError, Recorder
from porousmedialab import _ros3_numba, reaction_backend, reaction_ir, reaction_lowering, rosenbrock
from tests.test_reaction_lowering import _kernel_scope, model_program, workload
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
    if unresolved is not None:
        assert stats.node_crossing_unresolved == unresolved
    return np.array([model.species[n]['concentration'][:, -1] for n in names]), stats


def _off(monkeypatch, build, names):
    with monkeypatch.context() as patch:
        patch.setattr(reaction_ir, '_CROSSING_CONTROL', False)
        return _solve(build(), names)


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


def _sat(backend, *, ca=0.5 + 5e-13, **options):
    return _batch(backend, {'Ca': ca, 'M': 0.2}, {'Rp': 'k * (Ca - K)', 'Rs': 'Ca / (Ca + 1e-9)'},
                  {'Ca': '-Rp - Rs', 'M': 'Rp'}, {'k': 1e8, 'K': 0.5}, **options)


def _decay(backend, dt):
    return _batch(backend, {'X': 1.0, 'Ca': 0.5, 'M': 0.2},
                  {'Rx': 'X', 'Rp': 'k * (Ca - K)', 'Rs': 'sink * Ca / (Ca + 1e-9)'},
                  {'X': '-Rx', 'Ca': 'Rx - Rp - Rs', 'M': 'Rp'},
                  {'k': 1e8, 'K': 0.5, 'sink': 0.3}, tend=3.0, dt=dt)


def _pair(backend, k, distributed=False):
    mn = 'Rx - Rs - x * Rp + x * Rd' if distributed else 'Rx - Rs - Rp + Rd'
    mineral = 'x * (Rp - Rd)' if distributed else 'Rp - Rd'
    return _batch(backend, {'X': 0.5, 'Mn': 1.0, 'C': 0.5, 'M': 0.05},
                  {'Rx': 'X', 'Rs': 'sink * Mn / (Mn + 1e-6)',
                   'Rp': 'k * (Mn * C / K - 1)', 'Rd': 'k * M * (1 - Mn * C / K)'},
                  {'X': '-Rx', 'Mn': mn, 'C': '-Rp + Rd', 'M': mineral},
                  {'k': k, 'K': 0.5, 'sink': 0.3, **({'x': 1.0} if distributed else {})},
                  tend=1.0, negative_policy='raise')


@pytest.mark.parametrize('case, expected', [
    ('mls', ()), ('vansjo', ()), ('monod', ()), ('signed', ()), ('s1', ('R',)),
    ('pair', ('Rp', 'Rd')), ('sediment', ('R21', 'R21m', 'R22', 'R22m', 'R23', 'R23m')),
])
def test_k1_scope_and_source_identity(monkeypatch, case, expected):
    def build():
        if case in ('mls', 'vansjo', 'sediment'):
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
    assert names == set(expected)
    assert len(enabled.crossings) == len(expected)
    left = reaction_lowering.lower(enabled, include_rates=bool(expected))
    right = reaction_lowering.lower(disabled, include_rates=bool(expected))
    assert left.source == right.source
    assert left.key == right.key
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
    if on is not None and not crossings:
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
        arguments = [tangents.graph.nodes[index][1][0] for index in tangents.crossing_rates(outputs)]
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
    assert stats.node_attempts <= 1.25 * off.node_attempts
    assert stats.lu_node_factors <= 1.25 * off.lu_node_factors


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


def _column(method, backend, policy):
    kwargs = dict(rtol=RTOL, atol=ATOL, reaction_backend=backend) if method == 'batched_stiff' else {
        'rtol': 1e-9, 'atol': 1e-13, 'scipy_method': 'LSODA'}
    model = Column(length=10, dx=0.5, tend=1.0, dt=0.1, ode_method=method, negative_policy=policy, **kwargs)
    model.add_species(name='Ca', theta=1.0, D=5.0, init_conc=0.5,
                      bc_top_value=1.0, bc_top_type='dirichlet', bc_bot_value=0.0, bc_bot_type='flux')
    model.add_species(name='M', theta=1.0, init_conc=0.0, mobile=False)
    model.rates.update(Rp='1e8 * (Ca / 0.5 - 1)', Rs='0.3 * Ca')
    model.dcdt.update(Ca='-Rp - Rs', M='Rp')
    return model


@pytest.mark.parametrize('policy', ['clip', 'raise'])
def test_k10_column_matches_lsoda(backend, policy):
    names = ('Ca', 'M')
    y, _ = _solve(_column('batched_stiff', backend, policy), names)
    reference = _column('scipy', backend, policy)
    reference.solve(verbose=False)
    expected = np.array([reference.species[n]['concentration'][:, -1] for n in names])
    assert np.max(np.abs(y - expected)) <= 1e-6


@pytest.mark.parametrize('limit', [0, 1])
def test_k11_exhausted_crossing_budget(monkeypatch, backend, limit):
    def build():
        return _s1_batch(backend=backend, policy='clip', a0=1e-12, p0=1e-14)
    names = ('A', 'P')
    monkeypatch.setattr(rosenbrock, '_CROSSING_LIMIT', limit)
    monkeypatch.setattr(_ros3_numba, 'CROSSING_SOURCE',
                        _ros3_numba.CROSSING_SOURCE.replace('_CROSSING_LIMIT = 24', f'_CROSSING_LIMIT = {limit}'))
    y, stats = _solve(build(), names, unresolved=1)
    if limit == 0:
        off, _ = _off(monkeypatch, build, names)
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
        'SOURCE': 'f4bf06904892c69d69d6cc3d3b5c0e9b7023b479eaae8c7b7fa59806b7978ea4',
        'SPARSE_SOURCE': 'f78d44de5f7925d99aaccb447127f4aa351e4db0a85345ca6e836fddf77c3838',
        'DENSE_ROUTE_SOURCE': 'c36471003d091fecbd0e71ca5fb7c630b83cdfc8275abff1714eb4985b9fb47e',
    }.items():
        assert sha256(getattr(_ros3_numba, source).encode()).hexdigest() == expected
    compile(_ros3_numba.crossing_driver(), '<crossing-driver>', 'exec')
    # Evaluate the constants without importing the optional native engine.
    constants = ast.parse(_ros3_numba.CROSSING_SOURCE)
    constants.body = [node for node in constants.body if isinstance(node, ast.Assign)]
    scope = {'_GAMMA': rosenbrock._GAMMA}
    exec(compile(constants, '<crossing-constants>', 'exec'), scope)
    for name in ('LIMIT', 'MIN_FACTOR', 'MAX_FACTOR', 'TAKEOVER', 'END'):
        constant = f'_CROSSING_{name}'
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
            trial, error, valid, k1, factors = step(*args)
            # The ordinary stages are complete. Only the diagnostic solve
            # receives these factors.
            bad_factors = [(k, np.full_like(lu, np.nan), pivots) for k, lu, pivots in factors]
            return trial, error, valid, k1, bad_factors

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
