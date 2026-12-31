"""Reaction grammar parity, analytical tangents and SciPy fallback contracts."""

from graphlib import CycleError
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.integrate import BDF

from benchmarks.benchmark_batched_reactions import build_case
from porousmedialab import ExpressionError, desolver, reaction_ir
from porousmedialab.batch import Batch
from porousmedialab.column import Column


def _compile(model):
    return reaction_ir.compile_reactions(
        model.species, model.functions, model.constants, model.rates, model.dcdt,
        N=model.N, non_negative_rates=model.non_negative_rates,
        allow_negative=model._allow_negative_species())


def _assert_parity(state, functions, constants, rates, dcdt, signed=(), clamp=True):
    size = state.shape[1]
    program = reaction_ir.compile_reactions(
        dcdt, functions, constants, rates, dcdt, N=size,
        non_negative_rates=clamp, allow_negative=signed)
    source = desolver.create_vectorized_ode_function(
        dcdt, functions, constants, rates, dcdt, size,
        non_negative_rates=clamp, allow_negative=signed)
    scope = desolver.expression_namespace(constants)
    exec(source, scope)
    expected = scope['f_vectorized'](0.0, state.ravel()).reshape(state.shape)
    actual = program.rhs(state, constants, np.arange(size))
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize('case', ['sediment', 'vansjo'])
def test_t1_fixture_rhs_matches_legacy_bits(case):
    model = build_case(case, 1, 'LSODA')
    model.pre_run_methods()
    state = np.array([model.profiles[name] for name in model.species])
    _assert_parity(state, model.functions, model.constants, model.rates,
                   {name: model.dcdt[name] for name in model.species}, model._allow_negative_species())


@pytest.mark.parametrize('rates,dcdt,functions', [
    ({'R': 'k * C'}, {'C': '-R'}, {}),
    ({'R': 'k * A'}, {'A': '-R'}, {}),
    ({'R': 'k * A'}, {'A': '-R', 'B': 'R'}, {}),
    ({'R1': 'k1*A', 'R2': 'k2*B'}, {'A': '-R1', 'B': '-R2'}, {}),
    ({'R': 'scaled'}, {'A': '-R', 'B': 'R'}, {'scaled': 'k*A'}),
    ({'R': 'k*O2*CH4'}, {'O2': '-R', 'CH4': '-R'}, {}),
    ({'R1': 'k*A', 'R2': 'k*A*A'}, {'A': '-R1-R2'}, {}),
    ({'R': 'k*A*B'}, {'A': '-R', 'B': '-R'}, {}),
    ({'r1': 'k1*A', 'r2': 'k2*B**2'}, {'A': '-r1', 'B': 'r1-r2'}, {}),
    ({'R1': 'k1*A*A', 'R2': 'k2*A*B'}, {'A': '-R1 - R2', 'B': 'R1 - R2'}, {}),
    ({}, {'A': '0'}, {}),
])
def test_t1_desolver_grammar_models_match_legacy_bits(rates, dcdt, functions):
    state = np.broadcast_to(np.array([1.0, -0.5, 0.0, 0.2]), (len(dcdt), 4))
    _assert_parity(state, functions, {'k': 2.0, 'k1': 3.0, 'k2': 0.2}, rates, dcdt)


def _assert_fd(program, state, constants, nodes):
    _, jac = program.rhs_jac(state, constants, nodes)
    numeric = np.empty_like(jac)
    for j in range(len(state)):
        delta = 1e-3 * np.maximum(1e-3, np.abs(state[j]))
        offset = np.zeros_like(state)
        offset[j] = delta
        fp2, fp1, fm1, fm2 = [
            program.rhs(state + n * offset, constants, nodes) for n in (2, 1, -1, -2)
        ]
        numeric[:, :, j] = ((8 * (fp1 - fm1) - (fp2 - fm2)) / (12 * delta)).T
    moderated = np.abs(jac - numeric) / (1 + np.abs(jac))
    assert moderated.max() <= 5e-6


@pytest.mark.parametrize('case', ['sediment', 'vansjo'])
def test_t2_fixture_jacobian_matches_five_point_differences(case):
    model = build_case(case, 1, 'LSODA')
    model.pre_run_methods()
    nodes = np.array([0, 3, 11, 40, model.N - 1])
    state = np.array([model.profiles[name][nodes] for name in model.species])
    for i, name in enumerate(model.species):
        if name not in model._allow_negative_species():
            state[i] = np.maximum(state[i], 1e-4)
    _assert_fd(_compile(model), state, model.constants, nodes)


def test_t2_grammar_tangents_match_five_point_differences():
    functions = dict(third='second + A', second='first / B', first='+A - -B',
                     A='A + 0.5')
    rates = {
        'r1': 'exp(B) + np.exp(A) + log(A) + np.log(B) + log10(A) + np.log10(B)',
        'r2': 'sqrt(A) + np.sqrt(B) + sin(A) + np.sin(B) + cos(A) + np.cos(B)',
        'r3': 'tan(A/4) + np.tan(B/4) + abs(C) + np.abs(C) + np.absolute(C)',
        'r4': 'A**2 + A**k + 2**B + A**B + third',
        'r5': 'where((A > 1) & ~(B <= 0), B / C, A * C)',
        'r6': 'np.where((A < 1) | (B >= 1.5), 2*r4, r5)',
        'r7': 'where((A == B) | (B != C), r6, A)',
    }
    dcdt = dict(A='r1 - r2', B='r3 + r4', C='r7')
    constants = {'k': np.array([0.3, 1.2, 2.1])}
    state = np.array([[0.7, 1.1, 0.3], [0.8, 0.9, 0.3], [-0.5, 0.4, -0.2]])
    # Keep equality comparisons off their switching surfaces.
    state[1, 2] += 0.05
    program = reaction_ir.compile_reactions(dcdt, functions, constants, rates, dcdt, N=3,
                                            allow_negative=('C',), non_negative_rates=False)
    _assert_fd(program, state, constants, np.arange(3))
    _assert_parity(state, functions, constants, rates, dcdt, ('C',), False)


def _program(rhs, size, *, constants=None, rates=None, signed=(), clamp=False, functions=None):
    return reaction_ir.compile_reactions(
        rhs, functions or {}, constants or {}, rates or {}, rhs,
        N=size, allow_negative=signed, non_negative_rates=clamp)


@pytest.mark.parametrize('clamp, expected', [(False, [2, 1, 1, 0]), (True, [2, 0, 0, 0])])
def test_t3_where_derivative_uses_the_selected_branch(clamp, expected):
    y = np.array([[2., 1., 3., 0.]])
    constants = {'th': np.arange(1., 5.)}
    program = _program({'A': 'r'}, 4, constants=constants, clamp=clamp,
                       rates={'r': 'where(A > th, 2*(A - th), A - th)'})
    _, jac = program.rhs_jac(y, constants, np.arange(4))
    assert_array_equal(jac[:, 0, 0], expected)


def test_t3_comparison_tie_uses_the_false_branch():
    tie = _program(dict(A='where(A > B, 3*A, 3*B)', B='0'), 1)
    assert_array_equal(tie.rhs_jac(np.ones((2, 1)), {}, [0])[1][0, 0], [0, 3])


def test_t3_inactive_domain_faults_are_masked_but_active_predicates_fail():
    program = _program({'A': 'where(A > 0, sqrt(A), log(-A))'}, 2, signed=('A',))
    y = np.array([[4., -2.]])
    with np.errstate(invalid='raise', divide='raise'):
        f, jac = program.rhs_jac(y, {}, [0, 1])
        assert_array_equal(jac[:, 0, 0], [0.25, -0.5])
        assert_allclose(f[0], [2, np.log(2)])
        for inactive in ('1/0', 'where(1/0 > 0, 2, 3)'):
            scalar_fault = _program({'A': f'where(A > 0, 1, {inactive})'}, 1)
            assert_array_equal(scalar_fault.rhs(y[:, :1], {}, [0]), [[1]])
        nested_fault = _program({'A': 'where(A > 0, 1, where(sqrt(A)>0, 2, 3))'}, 2,
                                signed=('A',))
        assert_array_equal(nested_fault.rhs(y, {}, [0, 1]), [[1, np.nan]])
    model = Batch(0.1, 0.1, 'batched_stiff')
    model.add_species('A', 1)
    model.dcdt['A'] = 'where(sqrt(-A) > 0, 2, 1)'
    with pytest.raises(desolver.ODESolverError, match='nonfinite_base_rhs at node 0'):
        model.solve(verbose=False)


@pytest.mark.parametrize('condition,k', [
    pytest.param('1/0 > 0', None, id='literal-division'),
    pytest.param('1/k > 0', 0.0, id='live-float-division'),
    pytest.param('1/k > 0', np.float64(0.0), id='live-float64-division'),
    pytest.param('2.0**1024 > 0', None, id='scalar-overflow'),
    pytest.param('0/0', None, id='literal-nan'),
    pytest.param('sqrt(-A)', None, id='array-nan'),
])
def test_t3_active_predicate_faults_fail(condition, k):
    model = Batch(0.1, 0.1, 'batched_stiff')
    model.add_species('A', 1.)
    model.dcdt['A'] = f'where({condition}, -A, 0)'
    if k is not None:
        model.constants['k'] = 1.
        model.solve(verbose=False)
        model.constants['k'] = k
    with pytest.raises(desolver.ODESolverError, match='nonfinite_base_rhs at node 0'):
        model.solve(verbose=False)


@pytest.mark.parametrize('expression,constants', [
    pytest.param('where(exp(1000*A) > 2, where(-exp(1000*A) < -2, -A, 0), 0)',
                 {}, id='infinite-comparison'),
    pytest.param('where(1/(A-A) > 2, -A, 0)', {}, id='array-division'),
    pytest.param('where(exp(1000*A), -A, 0)', {}, id='positive-infinite-condition'),
    pytest.param('where(-exp(1000*A), -A, 0)', {}, id='negative-infinite-condition'),
    pytest.param('where(k + 1 > 0, -A, -2*A)', {'k': np.uint64(2**64 - 1)},
                 id='large-positive-int'),
    pytest.param('where(-k*k < 0, -A, -2*A)', {'k': np.int64(2**40)},
                 id='large-negative-int'),
    pytest.param('where(A > 2, where(k*k > 0, 1, 2), -A)', {'k': np.int64(2**40)},
                 id='inactive-large-int'),
])
def test_t3_overflowing_comparison_and_where_operands_match_scipy(expression, constants):
    dcdt = {'A': expression}
    results = {}
    with np.errstate(over='ignore', divide='ignore'):
        _assert_parity(np.ones((1, 1)), {}, constants, {}, dcdt)
        for method in ('scipy', 'batched_stiff'):
            model = Batch(0.2, 0.1, method, rtol=1e-9, atol=1e-12)
            model.add_species('A', 1.)
            model.constants.update(constants)
            model.dcdt.update(dcdt)
            model.solve(verbose=False)
            results[method] = model.A.concentration
    assert model.reaction_solver_stats.last_route == 'ros3'
    assert_allclose(results['batched_stiff'], results['scipy'], rtol=5e-9, atol=1e-12)


def test_t4_clip_relu_abs_and_zero_power_kinks():
    lo, hi = desolver.CONCENTRATION_CLIP_MIN, desolver.CONCENTRATION_CLIP_MAX
    y = np.array([[0., lo, hi, 2*hi], [-2*hi, -hi, 0., hi]])
    p = _program(dict(A='A', S='S'), 4, signed=('S',))
    _, j = p.rhs_jac(y, {}, np.arange(4))
    assert_array_equal(j[:, 0, 0], [0, 1, 1, 0])
    assert_array_equal(j[:, 1, 1], [0, 1, 1, 1])

    y = np.array([[-1., 0., 1.], [1., 1., 1.]])
    p = _program(dict(A='abs(A) + A**0 + A**k', B='r'), 3, signed=('A',),
                 constants={'k': 0}, rates={'r': 'A'}, clamp=True)
    f, j = p.rhs_jac(y, {'k': 0}, np.arange(3))
    assert_array_equal(f[0], [3, 2, 3])
    assert_array_equal(j[:, 0, 0], [-1, 0, 1])
    assert_array_equal(j[:, 1, 0], [0, 0, 1])
    _, j_one = p.rhs_jac(y, {'k': 1}, np.arange(3))
    assert_array_equal(j_one[:, 0, 0], [0, 1, 2])


def test_t5_runtime_values_and_original_subset_ids(monkeypatch):
    model = Column(3, 1, 0.2, 0.1, ode_method='batched_stiff')
    model.add_species(1, 'A', 0, 1, 0, 'flux', 0, 'flux', int_transport=False)
    model.constants.update(k=9.87654321, arr=np.array([2., 3., 4., 5.]),
                           zero_dim=np.array(2.), singleton=np.array([3.]))
    model.dcdt['A'] = 'k*A + arr*A*zero_dim + singleton'
    original = reaction_ir.compile_reactions
    compiled = []

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        compiled.append(result)
        return result

    monkeypatch.setattr(reaction_ir, 'compile_reactions', spy)
    model._batched_program()
    p, = compiled
    assert '9.87654321' not in p.source
    nodes = np.array([1, 3])
    state = np.array([[2., 4.]])
    before, jac = p.rhs_jac(state, model.constants, nodes)
    model.constants['arr'][3] = 15
    after, jac_after = p.rhs_jac(state, model.constants, nodes)
    assert_array_equal(after - before, [[0, 80]])
    assert_array_equal(jac_after - jac, [[[0]], [[20]]])
    model.constants['k'] = 7.
    model.constants['arr'] = np.array([10., 20., 30., 40.])
    model.constants['zero_dim'][()] = 3
    assert model._batched_program()[1] is p
    f, j = p.rhs_jac(state, model.constants, nodes)
    assert_array_equal(f, [[137, 511]])
    assert_array_equal(j[:, 0, 0], [67, 127])
    assert len(compiled) == 1
    fresh = original(model.species, model.functions, model.constants, model.rates,
                     model.dcdt, N=model.N)
    for actual, expected in zip((f, j), fresh.rhs_jac(state, model.constants, nodes)):
        assert actual.tobytes() == expected.tobytes()
    model.constants['extra'] = 1
    assert model._batched_program()[1] is not p
    assert len(compiled) == 2


def test_t6_binding_order_self_reference_and_model_errors():
    p = _program({'A': '-r2'}, 1, constants={'k': 2.},
                 rates={'r1': 'g', 'r2': '3*r1'}, functions={'g': '2*f', 'f': 'A+k'})
    f, j = p.rhs_jac(np.ones((1, 1)), {'k': 2.}, [0])
    assert_array_equal(f, [[-18]])
    assert_array_equal(j, [[[-6]]])
    assert_array_equal(p.rates(np.ones((1, 1)), {'k': 2.}, [0]), [[6], [18]])
    p = _program({'A': 'f'}, 1, constants={'f': 3.}, functions={'f': 'f+A'})
    assert_array_equal(p.rhs(np.ones((1, 1)), {'f': 3.}, [0]), [[4]])
    with pytest.raises(CycleError):
        _program({'A': 'f'}, 1, functions={'f': 'g', 'g': 'f'})
    with pytest.raises(ValueError, match="Missing dcdt expressions for species: \\['A'\\]"):
        reaction_ir.compile_reactions(['A'], {}, {}, {}, {}, N=1)


@pytest.mark.parametrize('expression', [
    'np.maximum(A, 1)', 'A[0]', '1 if A > 1 else 0', 'A > 1 and A < 2',
    '0 < A < 1', 'len(A)', 't', 'unknown', 'True', '1e1000', 'A | 1',
    'np.exp(x=A)', 'sqrt(A, A)', 'ne.evaluate("A")',
])
def test_t6_unsupported_grammar_records_expression_location(expression):
    with pytest.raises(reaction_ir.UnsupportedReaction) as error:
        _program({'A': 'r'}, 1, rates={'r': expression})
    assert error.value.reason == 'unsupported_expression'
    assert error.value.location == "rates['r']"
    assert error.value.detail.startswith(repr(expression))


@pytest.mark.parametrize('expression,constants', [('np.exp(A)', {'np': 1}), ('exp(A)', {'exp': 1})])
def test_t6_shadowed_function_is_ineligible(expression, constants):
    with pytest.raises(reaction_ir.UnsupportedReaction, match='shadowed'):
        _program({'A': expression}, 1, constants=constants)


def _immobile(model):
    for name in ('A', 'B'):
        model.add_species(1, name, 0, 1, 0, 'flux', 0, 'flux', int_transport=False)


@pytest.mark.parametrize('expression,k,reason,location,detail', [
    ('-np.maximum(k*A, 0)', 2., 'unsupported_expression', "dcdt['A']", 'np.maximum'),
    ('-k*A', np.array([[1., 2., 3., 4.]]), 'unsupported_constant', "constants['k']", 'shape'),
    ('-k*A + t', 2., 'unsupported_expression', "dcdt['A']", '-k*A + t'),
])
def test_t7_fallback_warns_once_and_matches_scipy(expression, k, reason, location, detail):
    results = {}
    for method in ('scipy', 'batched_stiff'):
        model = Column(3, 1, 0.2, 0.1, ode_method=method)
        _immobile(model)
        model.constants['k'] = k
        model.dcdt['A'] = expression
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', desolver.ReactionFallbackWarning)
            model.integrate_one_timestep(1)
            model.solve(verbose=False)
            model.solve(verbose=False)
        results[method] = model.A.concentration
        if method == 'batched_stiff':
            notices = [w for w in caught if w.category is desolver.ReactionFallbackWarning]
            notice, = notices
            stable_reason = f'{reason} at {location}'
            assert stable_reason in str(notice.message) and detail in str(notice.message)
            assert Path(notice.filename) == Path(__file__)
            stats = model.reaction_solver_stats
            assert stats.fallback_calls == stats.calls == 2
            assert stats.last_route == 'scipy/LSODA'
            assert stats.last_fallback_reason == stable_reason
    assert results['scipy'].tobytes() == results['batched_stiff'].tobytes()


def test_t7_missing_name_and_selected_singular_tangent():
    model = Batch(0.001, 0.001, 'batched_stiff', scipy_method='BDF')
    model.add_species('A', 0, allow_negative=True)
    model.dcdt['A'] = 'missing'
    with warnings.catch_warnings():
        warnings.simplefilter('error', desolver.ReactionFallbackWarning)
        with pytest.raises(ExpressionError, match=r"dcdt\['A'\] = 'missing': unknown name"):
            model.solve(verbose=False)

    model.dcdt['A'] = '1 + sqrt(A)'
    with pytest.warns(desolver.ReactionFallbackWarning, match=r'node 0, Jacobian entry \(0, 0\)'):
        model.solve(verbose=False)
    assert model.reaction_solver_stats.last_route == 'scipy/BDF'
    assert model.reaction_solver_stats.last_fallback_reason == "singular_analytical_jacobian at dcdt['A']"
    reference = Batch(0.001, 0.001, 'scipy', scipy_method='BDF', rtol=1e-11, atol=1e-14)
    reference.add_species('A', 0, allow_negative=True)
    reference.dcdt['A'] = model.dcdt['A']
    reference.solve(verbose=False)
    assert_allclose(model.A.concentration, reference.A.concentration, rtol=0, atol=1e-6)


@pytest.mark.parametrize('scalar,literal,expression,timestep', [
    (np.int64(2), 2, '-k**-1*A', 0.1),
    (np.int32(100_000), 100_000, 'k*k*A', 1e-11),
    (np.float32(0.1), 0.1, '-k*k*A', 0.1),
    (np.array(0.1, dtype=np.float32), np.array(0.1, dtype=np.float32), '-k*k*A', 0.1),
    (np.array([0.1], dtype=np.float32), np.array([0.1], dtype=np.float32), '-k*k*A', 0.1),
], ids=['int64-negative-power', 'int32-product', 'float32', 'float32-0d', 'float32-1d'])
@pytest.mark.parametrize('fallback', [False, True])
def test_t7_numpy_scalar_constants_match_legacy_rhs_and_route_solutions(
        scalar, literal, expression, timestep, fallback, monkeypatch):
    samples = []
    if fallback:
        original = desolver.ode_integrate_vectorized

        def capture(rhs, initial, dt, **kwargs):
            samples.append(rhs(0., initial).tobytes())
            return original(rhs, initial, dt, **kwargs)

        monkeypatch.setattr(desolver, 'ode_integrate_vectorized', capture)
        expression = f'np.maximum({expression}, -1)'
        cases = [('scipy', literal, 0), ('batched_stiff', scalar, 1)]
    else:
        _assert_parity(np.ones((1, 1)), {}, {'k': scalar}, {}, {'A': expression})
        cases = [('batched_stiff', scalar, 0)]
        if not isinstance(scalar, np.ndarray):
            cases.insert(0, ('batched_stiff', literal, 0))
    results = []
    for method, value, fallback_warnings in cases:
        model = Batch(timestep, timestep, method)
        model.add_species('A', 1.)
        model.constants['k'] = value
        model.dcdt['A'] = expression
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', desolver.ReactionFallbackWarning)
            model.solve(verbose=False)
        assert sum(w.category is desolver.ReactionFallbackWarning for w in caught) == fallback_warnings
        results.append(model.A.concentration.tobytes())
    assert model.reaction_solver_stats.last_route == ('scipy/LSODA' if fallback else 'ros3')
    if len(results) == 2:
        assert results[0] == results[1]
    if fallback:
        expected, actual = samples
        assert actual == expected


def test_t7_fallback_string_constants_and_internal_names_match_scipy():
    results = {}
    for method in ('scipy', 'batched_stiff'):
        model = Batch(0.2, 0.1, method)
        model.add_species('A', 1.)
        model.constants.update(_pml_constant_value=2., _pml_constants=1., k='A + 2')
        model.dcdt['A'] = '-k*_pml_constants*_pml_constant_value'
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', desolver.ReactionFallbackWarning)
            model.solve(verbose=False)
            model.constants['k'] = 'A + 3'
            model.solve(verbose=False)
        assert sum(w.category is desolver.ReactionFallbackWarning for w in caught) == int(
            method == 'batched_stiff')
        results[method] = model.A.concentration.tobytes()
    assert results['batched_stiff'] == results['scipy']


@pytest.mark.parametrize('scipy_method', ['LSODA', 'BDF', 'Radau'])
def test_t7_fallback_uses_live_constants_and_scipy_options(monkeypatch, scipy_method):
    model = Column(3, 1, 0.2, 0.1, ode_method='batched_stiff', scipy_method=scipy_method,
                   rtol=1e-8, atol=1e-11)
    _immobile(model)
    model.constants['k'] = 2.
    model.dcdt['A'] = '-np.maximum(k*A, 0)'
    options = []
    original = desolver.solve_ivp

    def checked(*args, **kwargs):
        options.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(desolver, 'solve_ivp', checked)
    with pytest.warns(desolver.ReactionFallbackWarning):
        model.integrate_one_timestep(1)
    model.constants = type(model.constants)(k=4.)
    model.integrate_one_timestep(2)
    assert_allclose(model.A.concentration[:, -1], np.exp(-0.6), rtol=2e-7)
    expected = model._reaction_jacobian_options()
    assert len(options) == 2
    for call in options:
        assert (call['rtol'], call['atol']) == (1e-8, 1e-11)
        assert issubclass(call['method'], BDF) if scipy_method == 'BDF' else call['method'] == scipy_method
        for key, value in expected.items():
            actual = call[key]
            if hasattr(value, 'toarray'):
                assert_array_equal(actual.toarray(), value.toarray())
            else:
                assert actual == value


def test_t7_transient_unsupported_constant_recovers_with_the_same_program():
    model = Column(3, 1, 0.2, 0.1, ode_method='batched_stiff')
    _immobile(model)
    model.constants['k'] = np.ones((1, 4))
    model.dcdt['A'] = '-k*A'
    with pytest.warns(desolver.ReactionFallbackWarning, match='unsupported_constant'):
        model.integrate_one_timestep(1)
    program = model._batched_program()[1]
    model.constants['k'] = np.ones(4)
    model.integrate_one_timestep(2)
    assert model._batched_program()[1] is program
    assert model.reaction_solver_stats.last_route == 'ros3'
    assert model.reaction_solver_stats.last_fallback_reason is None


@pytest.mark.parametrize('rate, constants, expected', [
    ('10 ** where(A < 2, -1, 0)', {}, 0.1),
    ('K ** where(A < 2, -1, 0)', dict(K=10), 0.1),
    ('K ** where(A < 2, m, n)', dict(K=10, m=-1, n=2), 0.1),
    ('where(A < 2, K, 1) ** m', dict(K=10, m=-1), 0.1),
    ('10 ** ((A < 2) - 2)', {}, 0.1),
    ('K ** (-where(K > 2, 1, 0))', dict(K=10), 0.1),  # a NumPy number and not an array
    ('K ** m * A', dict(K=np.array([10, 10]), m=np.array([-1, -1])), 0.1),
    ('where((A > 0)**2 * 100 * 2 < 0, 0.1, 0.0)', {}, 0.1),  # a truth value keeps the short type of NumPy
])
def test_t8_powers_of_whole_numbers(rate, constants, expected):
    program = reaction_ir.compile_reactions({'A': {}, 'B': {}}, {}, constants, {'Q': rate}, {'A': '0', 'B': 'Q'}, N=2)
    y, nodes = np.ones((2, 2)), np.arange(2)
    rates, slopes = program.rhs_jac(y, constants, nodes)
    assert_allclose(rates[1], expected, rtol=1e-15)
    assert_allclose(slopes[:, 1], [[expected if rate.endswith('A') else 0.0, 0.0]] * 2, rtol=1e-15)
    assert_allclose(program.rates(y, constants, nodes)[0], expected, rtol=1e-15)


@pytest.mark.parametrize('rate, constants', [
    ('K ** 2 - (K - 1) * (K + 1)', dict(K=np.full(2, 100000001))),  # 1, and 0 in binary64
    ('1 / (1 - K ** n)', dict(K=np.full(2, -1), n=np.array([2**53 + 1, 2**53 + 3]))),  # 0.5, and 1 / 0 in binary64
    ('where(K ** 0.5 < 54.909015653169384, 1, 0)', dict(K=np.full(2, 3015))),
    ('1e6 * (K ** n - K * K)', dict(K=np.full(2, 1.1, np.float32), n=np.full(2, 2, np.int8))),
    ('where((A > 0) ** n * 100 * 2 < 0, 1, 0)', dict(n=np.full(2, 2, np.int8))),
], ids=['large', 'odd', 'root', 'float32', 'truth'])
def test_t8_a_rate_that_numpy_can_evaluate_keeps_its_value(rate, constants):
    expected = eval(rate, dict(constants, A=np.ones(2), where=np.where))
    program = reaction_ir.compile_reactions({'A': {}, 'B': {}}, {}, constants, {'Q': rate}, {'A': '0', 'B': 'Q'}, N=2)
    y, nodes = np.ones((2, 2)), np.arange(2)
    assert_array_equal(program.rhs_jac(y, constants, nodes)[0][1], expected)
    assert_array_equal(program.rates(y, constants, nodes)[0], expected)


@pytest.mark.parametrize('base, exponent, kind', [
    (np.full(2, 100000001), 2, np.int64),
    (np.full(2, -1), np.array([2**53 + 1, 2**53 + 3]), np.int64),
    (np.full(2, 3015), 0.5, np.float64),
    (np.full(2, 1.1, np.float32), np.full(2, 2, np.int8), np.float32),
    (np.ones(2, bool), np.full(2, 2, np.int8), np.int8),
])
def test_t8_a_power_has_the_type_of_numpy(base, exponent, kind):
    power = reaction_ir._power(base, exponent)
    assert power.dtype == (base ** exponent).dtype == kind
    assert_array_equal(power, base ** exponent)


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
def test_t8_powers_of_constants_stay_exact(backend):
    if backend == 'compiled':
        pytest.importorskip('numba')
    batch = Batch(1.0, 1.0, N=2, ode_method='batched_stiff', reaction_backend=backend)
    batch.constants.update(K=np.full(2, 100000001), J=np.full(2, -1), n=np.array([2**53 + 1, 2**53 + 3]))
    for name, rate in (('A', 'K ** 2 - (K - 1) * (K + 1)'), ('B', '1 / (1 - J ** n)')):
        batch.add_species(name, init_conc=0.0)
        batch.dcdt[name] = rate
    batch.solve(verbose=False)
    assert batch.reaction_solver_stats.last_backend == backend
    assert_allclose([batch.A.concentration[:, -1], batch.B.concentration[:, -1]], [[1.0] * 2, [0.5] * 2], rtol=1e-12)


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
def test_t8_a_model_with_a_negative_whole_power_runs(backend):
    if backend == 'compiled':  # the compiled reactions evaluate K ** m with NumPy first
        pytest.importorskip('numba')
    rate = 'K ** m * A' if backend == 'compiled' else '10 ** where(A < 2, -1, 0)'
    options = dict(ode_method='batched_stiff', streaming=True)
    batch = Batch(1.0, 1.0, N=2, reaction_backend=backend, **options)
    column = Column(1.0, 0.5, 1.0, 1.0, reaction_backend='numpy', coupling='monolithic', **options)
    for model in (batch, column):
        model.constants.update(K=np.full(model.N, 10), m=np.full(model.N, -1))
        start = {} if model is batch else dict(theta=1.0, mobile=False)
        model.add_species('A', init_conc=1.0, **start)
        model.add_species('B', init_conc=0.0, **start)
        model.rates['Q'] = rate
        model.dcdt.update(A='0', B='Q')
        model.step(1.0)
        assert_allclose(model.state['B'], 0.1, rtol=1e-12)
    assert batch.reaction_solver_stats.last_backend == backend


@pytest.mark.parametrize('dt', [1.0, 0.5])
@pytest.mark.parametrize('rate, base, exponents, k', [
    ('K ** n - (K - 1) * (K + 1)', [100000001, 1], [2, -1], 6.0),
    ('where(n > 0, K ** n - (K - 1) * (K + 1), K ** n)', [100000001, 10], [2, -1], 100.0),
    ('(1 - K ** n) / 2', [-1, -1], [2**53 + 1, -1], 100.0),
    ('K ** n', [10, 10], [0, -1], 100.0),
], ids=['smooth', 'where', 'odd', 'small'])
def test_t8_exponents_of_both_signs_run_on_numpy(rate, base, exponents, k, dt):
    """The type of NumPy depends on the nodes in a call. The compiled reactions take the power of all nodes at once."""
    pytest.importorskip('numba')
    results = []
    for backend in ('numpy', 'compiled'):
        batch = Batch(1.0, dt, N=2, ode_method='batched_stiff', reaction_backend=backend)
        batch.add_species('A', init_conc=1.0)
        batch.add_species('P', init_conc=0.0)
        batch.constants.update(K=np.array(base), n=np.array(exponents), k=np.array([k, 0.0]))
        batch.dcdt.update(A='-k * A', P=rate)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', desolver.ReactionFallbackWarning)
            batch.solve(verbose=False)
        stats = batch.reaction_solver_stats
        reason = 'unsupported_compiled_binding at invariant reaction expression' if backend == 'compiled' else None
        assert (stats.last_backend, stats.last_backend_fallback, stats.fallback_calls) == ('numpy', reason, 0)
        results.append([batch.A.concentration, batch.P.concentration, stats.node_attempts])
    for ours, theirs in zip(*results):
        assert_array_equal(ours, theirs)


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
def test_t8_a_compiled_monolithic_column_refuses_exponents_of_both_signs(backend):
    if backend == 'compiled':
        pytest.importorskip('numba')
    column = Column(1.0, 0.5, 1.0, 1.0, ode_method='batched_stiff', streaming=True, coupling='monolithic',
                    reaction_backend=backend)
    column.constants.update(K=np.full(3, 10), n=np.array([2, 2, -1]))
    column.add_species('B', theta=1.0, init_conc=0.0, mobile=False)
    column.dcdt['B'] = 'K ** n'
    if backend == 'compiled':
        with pytest.raises(reaction_ir.UnsupportedReaction, match='unsupported_compiled_binding'):
            column.step(1.0)
    else:
        column.step(1.0)
        assert_allclose(column.state['B'], [100.0, 100.0, 0.1], rtol=1e-12)
