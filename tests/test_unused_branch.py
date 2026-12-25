"""An invalid value stops the SciPy solvers only if where() selects it or a used condition needs it, as in ROS3."""
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import solve_ivp

from porousmedialab import Batch, Column, NumericalInstabilityError, _selected_rate, desolver, rosenbrock

SCIPY = {
    'LSODA': dict(ode_method='scipy'),
    'BDF': dict(ode_method='scipy', scipy_method='BDF'),
    'Radau': dict(ode_method='scipy', scipy_method='Radau'),
    'sequential': dict(ode_method='scipy_sequential'),
    'fallback': dict(ode_method='batched_stiff'),
}
ROS3 = {
    'numpy': dict(ode_method='batched_stiff', reaction_backend='numpy'),
    'compiled': dict(ode_method='batched_stiff', reaction_backend='compiled'),
}
EXPLICIT = {'rk4': dict(ode_method='rk4'), 'butcher5': dict(ode_method='butcher5')}
# A - 1 is negative where A > 1 is false.
INVALID = {
    'power': '(A - 1)**1.5',
    'sqrt': 'sqrt(A - 1)',
    'log': 'log(A - 1)',
    '0/0': '(A - A)/(A - A)',
    'inf - inf': '(exp(800 + A) - exp(801 + A))',
}
INFINITE = {'1/0': '1/(A - A)', 'overflow': 'exp(800 + A)', 'log(0)': 'log(A - A)'}
# A is 0.5 and falls, so sqrt(A - 1) is NaN. The function c is sqrt(A - 1) > 0.5.
STOPS = {
    'comparison': 'where(sqrt(A - 1) > 0.5, k, k*A)',
    'second operand': 'where(0.5 <= sqrt(A - 1), k, k*A)',
    'not equal': 'where(sqrt(A - 1) != 0.5, k, k*A)',
    'np.where': 'np.where(np.sqrt(A - 1) > 0.5, k, k*A)',
    'only constants': 'where(sqrt(K - 1) > 0.5, k, k*A)',
    'and': 'where((sqrt(A - 1) > 0.5) & (A < 1), k, k*A)',
    'and with false': 'where((A > 1) & (sqrt(A - 1) > 0.5), k, k*A)',
    'or': 'where((sqrt(A - 1) > 0.5) | (A > 1), k, k*A)',
    'or with true': 'where((A < 1) | (sqrt(A - 1) > 0.5), k, k*A)',
    'not': 'where(~(sqrt(A - 1) > 0.5), k, k*A)',
    'factor': 'k*A + (sqrt(A - 1) > 0.5)',
    'left factor': '(sqrt(A - 1) > 0.5)*k + k*A',
    'factor in a condition': 'where(A*(sqrt(A - 1) > 0.5) < 1, k, k*A)',
    'number': 'where(sqrt(A - 1), k, k*A)',
    'function': 'where(c, k, k*A)',
    'function with not': 'where(~c, k, k*A)',
    'function as factor': 'k*A + c',
    'in the used branch': 'where(A < 1, where(sqrt(A - 1) > 0.5, k, 0), k*A)',
    'condition in a condition': 'where(where(A < 1, sqrt(A - 1), 0) > 0.5, k, k*A)',
    'equal branches': 'where(sqrt(A - 1) > 0.5, k*A, k*A)',
}
GOES_ON = {
    'nested': 'where(A > 1, where(sqrt(A - 1) > 0.5, k, 0), k*A)',
    'nested number': 'where(A > 1, where(sqrt(A - 1), k, 0), k*A)',
    'nested and': 'where(A > 1, where((A > 2) & (sqrt(A - 1) > 0.5), k, 0), k*A)',
    'nested not': 'where(A > 1, where(~(sqrt(A - 1) > 0.5), k, 0), k*A)',
    'nested function': 'where(A > 1, where(c, k, 0), k*A)',
    'unused factor': 'where(A > 1, k*(sqrt(A - 1) > 0.5), k*A)',
    'unused in a condition': 'where(where(A > 1, sqrt(A - 1), 0) > 0.5, k, k*A)',
    'inf': 'where(1/(A - A) < 1, k*sqrt(A - 1), k*A)',
    'inf and -inf': 'where(1/(A - A) < -1/(A - A), k*sqrt(A - 1), k*A)',
    'inf as number': 'where(1/(A - A), k*A, k*sqrt(A - 1))',
}


def _batch(rate, route='LSODA', A=.5, functions=(), **options):
    model = Batch(1, .1, **{**SCIPY, **ROS3, **EXPLICIT}[route], **options)
    model.add_species('A', A)
    model.add_species('P', 0.)
    model.constants['k'] = .5
    if 'K' in rate:
        model.constants['K'] = .25
    model.functions.update(functions)
    model.rates['R'] = f'{rate} + 0*t' if route == 'fallback' else rate
    model.dcdt.update(A='-R - 0.1*A', P='R')
    return model


def _solve(model):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # legacy t, the fallback, and division by zero or overflow
        model.solve(verbose=False)
    return np.array([model.species[name]['concentration'] for name in ('A', 'P')])


@pytest.mark.parametrize('route', SCIPY)
@pytest.mark.parametrize('name', [*INVALID, *INFINITE])
def test_u1_unused_branch_gives_the_result_of_the_other_branch(route, name):
    expression = {**INVALID, **INFINITE}[name]
    result = _solve(_batch(f'where(A > 1, k*{expression}, k*A)', route))
    assert_array_equal(result, _solve(_batch('where(A > 1, k, k*A)', route)))


@pytest.mark.parametrize('route', [*SCIPY, *ROS3, *EXPLICIT])
def test_u2_precipitation_with_fractional_order_in_one_of_two_cells(route):
    model = _batch('where(A > 1, k*(A - 1)**1.5, 0)', route, A=np.array([2., .5]), N=2, rtol=1e-8, atol=1e-10)
    _, P = _solve(model)
    exact = solve_ivp(lambda t, y: [-.5*max(y[0] - 1, 0)**1.5 - .1*y[0], .5*max(y[0] - 1, 0)**1.5],
                      (0, 1), [2., 0.], method='DOP853', rtol=1e-12, atol=1e-14)
    assert_allclose(P[0, -1], exact.y[1, -1], rtol=1e-6)
    assert not P[1].any()


@pytest.mark.parametrize('route', SCIPY)
def test_u3_invalid_function_and_nested_branch_can_be_unused(route):
    expected = _solve(_batch('where(A > 1, k, k*A)', route))
    assert_array_equal(_solve(_batch('where(A > 1, k*f, k*A)', route, functions={'f': '(A - 1)**1.5'})), expected)
    assert_array_equal(_solve(_batch('where(A > 1, where(A > 2, sqrt(A - 2), log(A - 1)), k*A)', route)), expected)


@pytest.mark.parametrize('route', SCIPY)
@pytest.mark.parametrize('name', INVALID)
def test_u4_used_nan_stops_and_names_the_cause(route, name):
    model = _batch(f'where(A < 1, k*{INVALID[name]}, k*A)', route)
    with pytest.raises(NumericalInstabilityError, match=r"dcdt of species 'A' is NaN at cell 0") as caught:
        _solve(model)
    error = caught.value
    assert 'Adjust dt' not in str(error) and 'Invalid reaction rate at time index 1' in str(error)
    assert (error.species, error.node, error.value, error.time_index) == ('A', 0, .5, 1)
    assert isinstance(error.__cause__, FloatingPointError)


@pytest.mark.parametrize('route', SCIPY)
@pytest.mark.parametrize('rate', ['where(A < 1, k*sqrt(A - 0.4), 0)', 'where(A < 1, k*(sqrt(A - 0.4) > 0.1), 0)'])
def test_u5_error_reports_species_and_cell(route, rate):
    # Cell 0 has an unused invalid branch, cell 2 uses it. Only P gets the rate.
    model = _batch(rate, route, A=np.array([2., .5, .3]), N=3)
    model.dcdt['A'] = '-0.01*A'
    with pytest.raises(NumericalInstabilityError) as caught:
        _solve(model)
    assert (caught.value.species, caught.value.node) == ('P', 2)
    assert "dcdt of species 'P' is NaN at cell 2" in str(caught.value)


@pytest.mark.parametrize('route', ['LSODA', 'BDF', 'sequential'])
@pytest.mark.parametrize('streaming', [False, True])
@pytest.mark.parametrize('rate', ['sqrt(A - 1)', '0.1*A*(sqrt(A - 1) > 0.5)'])
def test_u6_column_error_has_the_depth_and_a_step_rolls_back(route, streaming, rate):
    column = Column(1, .25, .2, .1, streaming=streaming, **SCIPY[route])
    column.add_species(theta=1, name='A', D=1e-9, init_conc=np.array([2., 2., 2., .5, 2.]), bc_top_value=2,
                       bc_top_type='constant', bc_bot_value=0, bc_bot_type='flux')
    column.rates['R'] = rate
    column.dcdt['A'] = '-R'
    with pytest.raises(NumericalInstabilityError, match=r'is NaN at node 3 \(x = 0.75\)') as caught:
        column.step(.1) if streaming else column.solve(verbose=False)
    assert caught.value.x == .75
    if streaming:
        assert column.step_index == 0
        column.rates['R'] = f'where(A > 1, {rate}, 0)'
        column.step(.1)
        assert column.state['A'][3] == pytest.approx(.5, rel=1e-6)


@pytest.mark.parametrize('method', ['LSODA', 'BDF', 'Radau'])
def test_u7_implicit_ph_fallback(method, monkeypatch):
    from tests.test_implicit_ph import _DT, _single_acid

    def singular(*args, **kwargs):
        raise rosenbrock.SingularTangent(0, 0, 0)

    results = []
    for expression in ('where(pH > 100, (pH - 100)**1.5, 12 - pH)', '12 - pH'):
        model = _single_acid(expression=expression, scipy_method=method)
        with monkeypatch.context() as patch, pytest.warns(desolver.ReactionFallbackWarning):
            patch.setattr(rosenbrock, 'integrate', singular)
            assert model.step(_DT).reaction_solver_stats.last_route == f'scipy/{method}'
        results.append(model.state['A'])
    assert_array_equal(*results)


def test_u8_repeat_with_bdf_accepts_an_unused_branch(monkeypatch):
    def failing(*args):
        raise desolver.ODESolverError('LSODA')

    monkeypatch.setattr(desolver, 'ode_integrate_scipy', failing)
    result = _solve(_batch('where(A > 1, k*sqrt(A - 1), k*A)', 'sequential'))
    assert_allclose(result[1, 0, -1], 5/6*.5*(1 - np.exp(-.6)), rtol=1e-4)
    with pytest.raises(desolver.ODESolverError, match='LSODA'):
        _solve(_batch(STOPS['comparison'], 'sequential'))


@pytest.mark.parametrize('route', SCIPY)
def test_u9_second_form_is_built_once_and_only_after_an_invalid_operation(route):
    build = _selected_rate._checked_code
    build.cache_clear()
    _solve(_batch('where(A > 1, k, k*A)', route))
    assert build.cache_info()[:2] == (0, 0)
    model = _batch('where(A > 0.4, k*A, k*sqrt(0.4 - A))', route, N=2)  # invalid in each of the ten steps
    _solve(model)
    assert build.cache_info().misses == 1


def test_u9_valid_rate_is_evaluated_once():
    calls = []
    rate = _selected_rate.selected(lambda t, y: calls.append(t) or np.sqrt(y), 'not needed')
    with np.errstate(invalid='raise'):
        assert_array_equal(rate(0., np.array([4., np.inf])), [2., np.inf])
    assert calls == [0.]


def _rate(expression, state, route='f'):
    """Return dA/dt of the generated rate function, evaluated as in a run."""
    source = (f"def {route}(t, y):\n\t dydt = np.zeros(len(y))\n\t A = y\n\t R = {expression}\n\t dydt[:] = R\n"
              "\t return dydt")
    names = {}
    exec(source, desolver.expression_namespace(), names)
    with np.errstate(invalid='raise', divide='ignore'):
        return _selected_rate.selected(names[route], source)(0., np.array(state))


def test_u10_infinite_rate_is_left_to_the_solver():
    # The invalid operation of the third cell is not used. inf and -inf together are no NaN.
    rate = 'where(A > 0, 1/(A - A), where(A < -1, -1/(A - A), 0*sqrt(A*A*A)))'
    assert_array_equal(_rate(rate, [4., -2., 0.]), [np.inf, -np.inf, 0.])


def test_u11_other_cells_keep_the_exact_value():
    # sqrt(A) > 1 is NaN in the first cell, which does not use it. True + True is True for NumPy, not 2.
    rate = 'where(A < 0, 7, ((sqrt(A) > 1) + (A > 2))**2/3 + where(sqrt(A) > 1, A, -A))'
    state = [-1., .25, 4., 9.]
    result = _rate(rate, state)
    assert_array_equal(result[1:], _rate(rate, state[1:]))
    assert_array_equal(result, [7, -.25, 1/3 + 4, 1/3 + 9])


@pytest.mark.parametrize('name', [*STOPS, *GOES_ON])
@pytest.mark.parametrize('backend', ROS3)
def test_c1_nan_in_a_condition_has_the_outcome_of_ros3(name, backend):
    if backend == 'compiled':
        pytest.importorskip('numba')
    rate = {**STOPS, **GOES_ON}[name]
    functions = {'c': 'sqrt(A - 1) > 0.5'} if 'c,' in rate or rate.endswith('+ c') else {}
    if name in STOPS:
        with pytest.raises(desolver.ODESolverError, match='nonfinite'):
            _solve(_batch(rate, backend, functions=functions))
        for route in SCIPY:
            with pytest.raises(NumericalInstabilityError, match=r"dcdt of species 'A' is NaN at cell 0") as caught:
                _solve(_batch(rate, route, functions=functions))
            assert 'may be invalid, not its condition' in str(caught.value)
        return
    tight = dict(rtol=1e-9, atol=1e-12)
    expected = _solve(_batch(rate, backend, functions=functions, **tight))
    for route in SCIPY:
        result = _solve(_batch(rate, route, functions=functions, **tight))
        assert_allclose(result, expected, rtol=1e-6)
        assert_array_equal(result, _solve(_batch('where(A > 1, k, k*A)', route, **tight)))


@pytest.mark.parametrize('route', ['LSODA', 'BDF', 'Radau', 'sequential', 'fallback'])
@pytest.mark.parametrize('rate', [
    'k if sqrt(A - 1) > 0.5 else k*A', 'k*A*(sqrt(A - 1) > 0.5 or 1)', 'k*A*(not sqrt(A - 1) > 0.5)',
    'where(0 < sqrt(A - 1) < 1, k, k*A)', 'np.clip(sqrt(A - 1) > 0.5, 0, 1)*k',
    'np.select([sqrt(A - 1) > 0.5], [k], k*A)',
])
def test_c2_condition_without_a_rule_stops(route, rate):
    # Python needs one truth value, and clip() and select() lose the mask. ROS3 leaves these expressions to SciPy.
    with pytest.raises(NumericalInstabilityError, match='Invalid reaction rate at time index 1') as caught:
        _solve(_batch(rate, route))
    assert 'Adjust dt' not in str(caught.value) and 'NaN' in str(caught.value)


@pytest.mark.parametrize('route', SCIPY)
@pytest.mark.parametrize('condition', [
    'np.greater(sqrt(A - 1), 0.5)', 'np.less_equal(0.5, sqrt(A - 1))', 'np.isclose(sqrt(A - 1), 0.5)',
    'np.isclose(sqrt(A - 1), 0.5, atol=0.01)', 'np.isclose(sqrt(A - 1) > 0.5, 1)',
    'np.isclose(a=sqrt(A - 1), b=0.5)', 'np.isclose(A, b=sqrt(A - 1) > 0.5)', 'np.isclose(A, k, atol=sqrt(A - 1))',
    'np.isclose(A, k, rtol=sqrt(A - 1) > 0.5)', 'np.isclose(A, k, 0, sqrt(A - 1))',
    'np.logical_not(np.isclose(k, sqrt(A - 1)))',
    'np.logical_and(sqrt(A - 1), 1)', 'np.logical_or(A < 1, sqrt(A - 1) > 0.5)', 'np.logical_not(sqrt(A - 1) > 0.5)',
])
def test_c3_numpy_tests_follow_the_rule_of_the_operators(route, condition):
    with pytest.raises(NumericalInstabilityError, match=r"dcdt of species 'A' is NaN at cell 0"):
        _solve(_batch(f'where({condition}, k, k*A)', route))
    assert_array_equal(_solve(_batch(f'where(A > 1, where({condition}, k, 0), k*A)', route)),
                       _solve(_batch('where(A > 1, k, k*A)', route)))


@pytest.mark.parametrize('route', SCIPY)
@pytest.mark.parametrize('operands', [
    'A, 1, rtol=0, atol=0.01', 'A, b=1, atol=0.01', 'a=A, b=1, atol=0.01', 'A, 1, 0, 0.01',
])
def test_c3_numpy_test_with_options_in_a_valid_condition(route, operands):
    rate = f'where(np.isclose({operands}), log(A - 1), k*A)'
    assert_array_equal(_solve(_batch(rate, route)), _solve(_batch('k*A', route)))


@pytest.mark.parametrize('route', SCIPY)
def test_c3_unsupported_expression_keeps_the_first_error(route):
    with pytest.raises(NumericalInstabilityError, match='Numerical instability at time index 1'):
        _solve(_batch('where(A > 1, (sqrt(A - 1) > 0.5).sum(), k*A)', route))


@pytest.mark.parametrize('route', ['LSODA', 'sequential', 'fallback'])
def test_c4_nan_in_a_function_or_in_dcdt(route):
    model = _batch('k*A', route, functions={'f': 'where(sqrt(A - 1) > 0.5, 1, 2)'})
    model.dcdt['P'] = 'R*f'
    with pytest.raises(NumericalInstabilityError, match=r"dcdt of species 'P' is NaN at cell 0"):
        _solve(model)
    model = _batch('k*A', route)
    model.dcdt['P'] = 'where(sqrt(A - 1) > 0.5, R, 0)'
    with pytest.raises(NumericalInstabilityError, match=r"dcdt of species 'P' is NaN at cell 0"):
        _solve(model)


@pytest.mark.parametrize('route', ['LSODA', 'sequential', 'fallback'])
def test_c5_second_form_reads_the_constants_of_the_run(route):
    model = _batch('where(A > K, k*sqrt(A - K), K*A)', route, streaming=True, rtol=1e-9, atol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.constants['K'] = 1.
        model.step(.1)
        first = model.state['A'].copy()
        model.set_constants(K=2.)
        model.step(.1)
    assert_allclose(first, .5*np.exp(-.11), rtol=1e-6)
    assert_allclose(model.state['A'], first*np.exp(-.21), rtol=1e-6)
