"""NumPy oracles for the generated scalar reaction kernels."""

import sys
import weakref

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from benchmarks.benchmark_batched_reactions import build_case
from porousmedialab import _ros3_numba, reaction_backend, reaction_ir, reaction_lowering
from tests.fixtures import mls_wc


def _program(dcdt, constants, size, rates=None):
    return reaction_ir.compile_reactions(dcdt, {}, constants, rates or {}, dcdt, N=size,
                                         allow_negative=dcdt)


def _kernel_scope(lowered):
    # Evaluate the emitted expressions on every node against the independent
    # NumPy ReactionProgram kernels, without importing the optional compiler.
    def clip(value, lo, hi):
        return np.where(value < lo, lo, np.where(value > hi, hi, value))

    def power(base, exponent, scalar):
        if scalar.size and scalar.all():
            return base ** exponent.flat[0].item()
        return np.power(base, exponent)

    scope = dict(np=np, jit=lambda kernel: kernel, _power=power, _npow=np.power, _flag=lambda b: np.asarray(b, dtype=float),
                 _where=np.where, _guard=lambda x, g: np.where(g, x, np.nan), _clip=clip, _sign=np.sign)
    exec(compile(lowered.source + lowered.own_rates, '<test-reaction-source>', 'exec'), scope)
    return scope


def _evaluate(lowered, y, constants):
    p, pg = lowered.params(constants, y.shape[1])
    scope = _kernel_scope(lowered)
    rhs, f = np.empty_like(y), np.empty_like(y)
    jacobian = np.empty((y.shape[0], y.shape[0], y.shape[1]))
    with np.errstate(all='ignore'):
        scope['_rhs'](y, p, pg, rhs)
        scope['_rhs_jac'](y, p, pg, f, jacobian)
    assert_array_equal(f, rhs)
    return f, jacobian.transpose(2, 0, 1)


def _native_kernel(program, constants, y, indices, species):
    lowered = reaction_lowering.lower(program, species)
    p, pg = lowered.params(constants, y.shape[1])
    numba = reaction_backend._import_numba()
    source = _ros3_numba.SOURCE + '\n' + lowered.source.replace('def _rhs', '@jit\ndef _rhs')
    name = f'pml_test_ros3_{lowered.key}'
    module = reaction_backend._module(numba, name, source, None, {})
    try:
        return _evaluate_native(module, y, p, pg, indices)
    finally:
        sys.modules.pop(name)


def _evaluate_native(module, y, p, pg, indices):
    f, j = np.empty((y.shape[0], len(indices))), np.empty((len(indices), y.shape[0], y.shape[0]))
    for k, node in enumerate(indices):
        rhs = np.empty(y.shape[0])
        args = (y[:, node].copy(), p[:, node].copy(), pg[:, node].copy())
        module._rhs_jac(*args, f[:, k], j[k])
        module._rhs(*args, rhs)
        _assert_exact(f[:, k], rhs)
    return f, j


def _assert_exact(actual, expected):
    assert_array_equal(actual, expected)
    non_nan = ~np.isnan(expected)
    assert_array_equal(np.signbit(actual[non_nan]), np.signbit(expected[non_nan]))


@pytest.fixture(params=['generated', 'native'])
def semantics_kernel(request):
    if request.param == 'native':
        if not reaction_backend.available():
            pytest.skip('Numba fast extra unavailable')

        def native(program, y, constants):
            return _native_kernel(program, constants, y, np.arange(y.shape[1]), ('A',))

        return native

    def generated(program, y, constants):
        return _evaluate(reaction_lowering.lower(program, ('A',)), y, constants)

    return generated


def model_program(model):
    if model.streaming:
        model._compile_batched()
    else:
        model.pre_run_methods()
    return model._batched_program()[1]


def workload(name):
    if name == 'mls':
        model = mls_wc.build()
        next(mls_wc.replay(model, days=1))
        assert len(model.species) == 27 and {'TIME', 'pH'} <= model.species.keys()
        return model
    return build_case(name, 1, 'batched_stiff')


@pytest.mark.parametrize('name', ['vansjo', 'sediment', 'mls'])
def test_t2_lowering_matches_numpy_for_workload_kernels(name):
    model = workload(name)
    program = model_program(model)
    constants = model._expression_constants()
    lowered = reaction_lowering.lower(program, tuple(model.species))
    rng = np.random.default_rng(413)
    y = rng.normal(size=(len(model.species), model.N))
    y[:, :5] = [np.nan, np.inf, -np.inf, -1e20, 1e20]
    y[:, 5] = -0.0
    expected = program.rhs_jac(y, constants, np.arange(model.N))
    actual = _evaluate(lowered, y, constants)
    for observed, reference in zip(actual, expected):
        _assert_exact(observed, reference)


@pytest.mark.parametrize('name', ['vansjo', 'sediment'])
def test_the_rate_of_one_species_is_that_of_the_whole_program(name):
    """At a value of its own and at zero, to the last bit. The kernel must not read the old value of the species."""
    model = workload(name)
    program, constants, nodes = model_program(model), model._expression_constants(), np.arange(model.N)
    lowered = reaction_lowering.lower(program, tuple(model.species), include_rates=True)
    scope, (p, pg) = _kernel_scope(lowered), lowered.params(constants, model.N)
    rng = np.random.default_rng(414)
    y, value = rng.normal(size=(len(model.species), model.N)), rng.normal(size=model.N)
    y[:, :5] = [np.nan, np.inf, -np.inf, -1e20, 1e20]
    reacting = 0
    for s in range(len(y)):
        hidden, kernel = y.copy(), scope.get(f'_own_rates_{s}')
        hidden[s] = np.nan
        with np.errstate(all='ignore'):
            rates = (0.0, 0.0) if kernel is None else kernel(hidden, p, pg, value)
        reacting += kernel is not None
        for own, rate in zip((value, 0.0), rates):
            hidden[s] = own
            expected = program.rhs(hidden, constants, nodes)[s]
            _assert_exact(np.broadcast_to(rate, model.N), expected)
            _assert_exact(program.own_rate(s, hidden, constants, nodes), expected)
    assert reacting > 10


@pytest.mark.parametrize('expression, expected', [
    ('A > 1', [0.0, 1.0, 1.0]),
    ('where(A > 1, A > 2, A > 3)', [0.0, 0.0, 1.0]),
    ('2', [2.0, 2.0, 2.0]),
    ('k', [0.75, 0.25, 0.5]),
])
def test_own_rate_returns_float64(expression, expected):
    constants = {'k': np.array([0.25, 0.5, 0.75], dtype=np.float32)}
    y = np.array([[0.5, 2.0, 4.0]])
    program = _program({'A': expression}, constants, y.shape[1])
    rate = program.own_rate(0, y, constants, np.array([2, 0, 1]))
    assert rate.dtype == np.float64
    assert_array_equal(rate, expected)


@pytest.mark.parametrize('expression, constants, expected', [
    ('where(A, 2.0, 1.0)', {}, [2.0, 1.0, 2.0, 2.0]),
    ('A', {}, [np.nan, -0.0, -4.0, 4.0]),
    ('R', {}, [np.nan, -0.0, -0.0, 4.0]),
    ('A**2', {}, [np.nan, 0.0, 16.0, 16.0]),
    ('A**0.5', {}, [np.nan, -0.0, np.nan, 2.0]),
    ('where(A > 0, A, log(-1))', {}, [np.nan, np.nan, np.nan, 4.0]),
    ('where((A > 0) | ~(A < 1), A, 2.0)', {}, [np.nan, 2.0, 2.0, 4.0]),
    ('where((A > 0) & (A < 5), A, 2.0)', {}, [2.0, 2.0, 2.0, 4.0]),
    ('where(log(A) > 0, A, 2.0)', {}, [np.nan, 2.0, np.nan, 4.0]),
    ('where(K/0 > 0, A, 1.0)', {'K': 1.0}, [np.nan] * 4),
    ('where(K/0 > 0, A, 1.0)', {'K': np.ones(4)}, [np.nan, -0.0, -4.0, 4.0]),
    ('where(0.0**(-1.0) > 0, A, 1.0)', {}, [np.nan] * 4),
    ('where(2**64+1 == 2**64, A, 1.0)', {}, [1.0] * 4),
    ('1.0', {}, [1.0] * 4),
])
def test_t3_ieee_and_scalar_hoisting(semantics_kernel, expression, constants, expected):
    y = np.array([[np.nan, -0.0, -4.0, 4.0]])
    program = _program({'A': expression}, constants, y.shape[1], rates={'R': 'A'})
    f, j = semantics_kernel(program, y, constants)
    _assert_exact(f[0], np.asarray(expected))
    assert_allclose(j, program.rhs_jac(y, constants, np.arange(y.shape[1]))[1], equal_nan=True)


ZERO_SIGN_CASES = [
    pytest.param('-where(A > 0, 0, 1)', {}, [0.0, -1.0], id='integer-neg'),
    pytest.param('R', {'R': 'where(A > 0, -3, 1)'}, [0.0, 1.0], id='integer-relu'),
    pytest.param('where(A > 0, 0, 1) * (where(A > 0, 0, 1) - 2)', {},
                 [0.0, -1.0], id='integer-mul'),
    pytest.param('-where(A > 0, 0.0, 1.0)', {}, [-0.0, -1.0], id='float-neg'),
    pytest.param('R', {'R': 'where(A > 0, -3.0, 1.0)'}, [-0.0, 1.0], id='float-relu'),
]


@pytest.mark.parametrize('expression, rates, expected', ZERO_SIGN_CASES)
def test_t3_variant_integer_zero_and_float_signbits(semantics_kernel, expression, rates, expected):
    y = np.array([[1.0, -1.0]])
    program = _program({'A': expression}, {}, y.shape[1], rates=rates)
    observed, _ = semantics_kernel(program, y, {})
    reference, _ = program.rhs_jac(y, {}, np.arange(y.shape[1]))
    _assert_exact(observed[0], np.asarray(expected))
    _assert_exact(observed, reference)


@pytest.mark.parametrize('expression, constants, rates, expected', [
    ('where(A > 0, 0, 1) * -3', {}, {}, [0.0, -3.0]),
    ('-where(A > 0, 0, -3)', {}, {}, [0.0, 3.0]),
    ('A * where(A > 0, K, 1) ** -1', {'K': 2.0}, {}, [0.5, -1.0]),
    ('R', {'K': np.array([-3, 1])}, {'R': 'where(A > 0, K, -1.0)'}, [-0.0, -0.0]),
])
def test_t3_negative_literals_keep_arithmetic_eligible(semantics_kernel, expression, constants, rates, expected):
    y = np.array([[1.0, -1.0]])
    program = _program({'A': expression}, constants, y.shape[1], rates=rates)
    f, j = semantics_kernel(program, y, constants)
    expected_f, expected_j = program.rhs_jac(y, constants, np.arange(y.shape[1]))
    _assert_exact(f[0], np.asarray(expected))
    _assert_exact(f, expected_f)
    _assert_exact(j, expected_j)


@pytest.mark.parametrize('rate, expected', [
    ('where(A > 0, -3, 1)', [0.0, 1.0]),
    ('where(A > 0, -3.0, 1.0)', [-0.0, 1.0]),
])
def test_t3_rate_clamp_preserves_jacobian_zero_sign(semantics_kernel, rate, expected):
    y = np.array([[1.0, -1.0]])
    program = _program({'A': 'R*A'}, {}, y.shape[1], rates={'R': rate})
    _, j = semantics_kernel(program, y, {})
    _assert_exact(j[:, 0, 0], np.asarray(expected))
    _assert_exact(j, program.rhs_jac(y, {}, np.arange(y.shape[1]))[1])


def test_t3_sign_at_signed_zero_and_jacobian_clip_mask(semantics_kernel):
    y = np.array([[-0.0, 0.0, -1.0, 1.0, np.nan, 1e20]])
    # The tangent of abs contains sign, with a zero derivative outside the clip.
    program = _program({'A': 'abs(A)'}, {}, y.shape[1])
    _, j = semantics_kernel(program, y, {})
    assert_array_equal(j[:, 0, 0], [0.0, 0.0, -1.0, 1.0, 0.0, 0.0])
    assert not np.signbit(j[:2, 0, 0]).any()


def test_live_binding_rejects_dtype_or_magnitude_and_reuses_lowering():
    constants = {'K': np.array([1.0, 2.0])}
    program = _program({'A': 'A*K'}, constants, 2)
    lowered = reaction_lowering.lower(program, ('A',))
    for value in (np.ones(2, dtype=np.float32), 2**53 + 1):
        with pytest.raises(reaction_ir.UnsupportedReaction,
                           match=r"unsupported_compiled_binding at constants\['K'\]"):
            lowered.params({'K': value}, 2)
    new = {'K': np.array([2**53, 3], dtype=np.int64)}
    f, _ = _evaluate(lowered, np.ones((1, 2)), new)
    assert_array_equal(f, [[2**53, 3]])
    assert lowered.key == reaction_lowering.lower(_program({'A': 'A*K'}, new, 2), ('A',)).key


@pytest.mark.parametrize('expression', [
    'exp(A > 0)',
    'where(A > 0, 9007199254740992, 0) + 1 == 9007199254740992',
])
def test_integer_and_narrow_ufuncs_cannot_silently_change_predicates(expression):
    program = _program({'A': expression}, {}, 2)
    with pytest.raises(reaction_ir.UnsupportedReaction,
                       match=r"unsupported_compiled_expression at dcdt\['A'\]"):
        reaction_lowering.lower(program, ('A',))


def test_t3_transcendentals_arithmetic_and_array_power_match_numpy(semantics_kernel):
    expression = (
        'exp(A) - cos(A) + sin(A) * tan(A) + log10(abs(A) + 1.0) + (+A)**K'
        ' + where((A != 0) & (A >= -1) & (A <= 1), -A, A)'
    )
    y = np.array([[-1.0, -0.5, 0.0, 0.5]])
    constants = {'K': np.array([1.0, 2.0, 3.0, 0.5])}
    program = _program({'A': expression}, constants, y.shape[1])
    f, j = semantics_kernel(program, y, constants)
    expected_f, expected_j = program.rhs_jac(y, constants, np.arange(y.shape[1]))
    assert_allclose(f, expected_f, rtol=2e-12, atol=2e-12)
    assert_allclose(j, expected_j, rtol=2e-12, atol=2e-12, equal_nan=True)


def test_t3_power_preserves_scalar_and_array_ieee_semantics(semantics_kernel):
    # The overflowed base reaches infinity even though species inputs are clipped.
    y = np.array([[-0.0, 0.0, -np.inf, np.inf, -1000.0, 1000.0]])
    base = 'where(abs(A) > 1, (A / abs(A)) * exp(abs(A)), A)'
    indices = np.arange(y.shape[1])
    for expression, constants in [('A**-1', {}), (f'({base})**-1', {}), (f'({base})**K', {'K': 1.0})]:
        program = _program({'A': expression}, constants, y.shape[1])
        bindings = [constants]
        if constants:
            bindings = [{'K': k} for k in (-1.0, 0.0, 0.5, 1.0, 2.0)]
            bindings += [{'K': np.full(y.shape[1], k)} for k in (-1.0, 0.5, 2.0)]
        for binding in bindings:
            expected, _ = program.rhs_jac(y, binding, indices)
            observed, _ = semantics_kernel(program, y, binding)
            _assert_exact(observed, expected)


def test_lowering_does_not_keep_reaction_program_alive():
    program = _program({'A': 'K*A'}, {'K': 2.0}, 2)
    ref = weakref.ref(program)
    lowered = reaction_lowering.lower(program)
    del program
    assert ref() is None
    f, _ = _evaluate(lowered, np.ones((1, 2)), {'K': 3.0})
    assert_array_equal(f, [[3.0, 3.0]])
