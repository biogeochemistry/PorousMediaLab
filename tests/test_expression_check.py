"""Pre-run expression validation and unused-name reporting contracts."""
import pickle
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

import porousmedialab
from porousmedialab import desolver
from porousmedialab.batch import Batch
from porousmedialab.column import Column

METHODS = ['scipy', 'scipy_sequential', 'rk4', 'butcher5', 'batched_stiff']


def _expressions():
    return porousmedialab.ExpressionError, porousmedialab.UnusedNameWarning


def _batch(method='scipy', rate='k * A', dcdt='-R', **options):
    model = Batch(1, 0.1, method, **options)
    model.add_species('A', 1)
    model.constants['k'] = 1
    model.rates['R'] = rate
    model.dcdt['A'] = dcdt
    return model


def _column(method='scipy', rate='k * A', dcdt='-R'):
    model = Column(1, 0.25, 0.2, 0.1, ode_method=method)
    model.add_species(0.5, 'A', 0.01, 1, 0, 'flux', 0, 'flux')
    model.constants['k'] = 1
    model.rates['R'] = rate
    model.dcdt['A'] = dcdt
    return model


def _solve(model):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        model.solve(verbose=False)


@pytest.mark.parametrize('build', [_batch, _column])
@pytest.mark.parametrize('method', METHODS)
def test_t1_issue_example_raises_before_integration(build, method):
    ExpressionError, _ = _expressions()
    model = build(method, rate='k * AA')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(ExpressionError) as caught:
            model.solve(verbose=False)
    error = caught.value
    assert isinstance(error, ValueError)
    assert str(error) == "rates['R'] = 'k * AA': unknown name 'AA' at column 5. Did you mean 'A'?"
    assert (error.section, error.key, error.expression) == ('rates', 'R', 'k * AA')
    assert (error.name, error.column, error.suggestions) == ('AA', 5, ('A',))
    assert not model.A.concentration[:, 1:].any()
    assert not model.dynamic_functions
    assert model.reaction_solver_stats is None


@pytest.mark.parametrize('method', METHODS)
def test_t2_unknown_rate_in_dcdt(method):
    ExpressionError, _ = _expressions()
    model = _batch(method, dcdt='-Rr')
    with pytest.raises(ExpressionError, match=re.escape(
            "dcdt['A'] = '-Rr': unknown name 'Rr' at column 2. Did you mean 'R'?")):
        model.solve(verbose=False)


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('rate,dcdt,message', [
    ('k * (A', '-R', "rates['R'] = 'k * (A': invalid syntax at column 5: '(' was never closed."),
    ('  k * (A', '-R', "rates['R'] = '  k * (A': invalid syntax at column 7: '(' was never closed."),
    ('k * A', '-R +', "dcdt['A'] = '-R +': invalid syntax at column 5: invalid syntax."),
    ('(k * A\n + )', '-R',
     "rates['R'] = '(k * A\\n + )': invalid syntax at line 2, column 4: invalid syntax."),
])
def test_t3_syntax_errors_report_position(method, rate, dcdt, message):
    ExpressionError, _ = _expressions()
    model = _batch(method, rate=rate, dcdt=dcdt)
    with pytest.raises(ExpressionError) as caught:
        model.solve(verbose=False)
    assert str(caught.value).startswith(message)
    assert caught.value.name is None and caught.value.__cause__ is None


@pytest.mark.parametrize('method', METHODS)
def test_t4_rates_bind_in_insertion_order(method):
    ExpressionError, _ = _expressions()
    model = _batch(method)
    model.rates.clear()
    model.rates.update(R1='R2 * 2', R2='k * A')
    model.dcdt['A'] = '-R1'
    with pytest.raises(ExpressionError, match=re.escape(
            "rates['R1'] = 'R2 * 2': 'R2' at column 1 is used before it is defined; rates are "
            "evaluated in insertion order; define 'R2' before 'R1'.")):
        model.solve(verbose=False)
    model.rates.clear()
    model.rates['R'] = 'R * k'
    model.dcdt['A'] = '-R'
    with pytest.raises(ExpressionError, match='rates cannot use their own value'):
        model.solve(verbose=False)
    model.rates.clear()
    model.functions['f'] = 'R * 2'
    model.rates['R'] = 'k * A'
    model.dcdt['A'] = '-f'
    with pytest.raises(ExpressionError, match='functions are evaluated before rates'):
        model.solve(verbose=False)
    model.functions['f'] = 'f * 2'
    with pytest.raises(ExpressionError, match='functions cannot use their own value'):
        model.solve(verbose=False)


@pytest.mark.parametrize('method', METHODS)
def test_t4_shadowing_and_backward_references_stay_valid(method):
    model = _batch(method)
    model.rates.clear()
    model.rates.update(k='k * 2', R0='k * A', R='R0 / 2')
    model.functions.update(g='h + 1', h='k')
    model.dcdt['A'] = '-R * g / (h + 1)'
    _solve(model)
    reference = _batch(method, rate='k * A', dcdt='-R')
    reference.constants['k'] = 1.0
    _solve(reference)
    assert model.A.concentration.tobytes() == reference.A.concentration.tobytes()


@pytest.mark.parametrize('method,rate,methods', [
    ('rk4', 'np.maximum(k * A, 0)', "'scipy', 'scipy_sequential', 'batched_stiff'"),
    ('butcher5', 'np.maximum(k * A, 0)', "'scipy', 'scipy_sequential', 'batched_stiff'"),
    ('scipy', 'k * tanh(A)', "'rk4', 'butcher5'"),
])
def test_t5_method_specific_names(method, rate, methods):
    ExpressionError, _ = _expressions()
    model = _batch(method, rate=rate)
    with pytest.raises(ExpressionError, match=re.escape(
            f"is not available with ode_method={method!r}; use ode_method {methods}.")):
        model.solve(verbose=False)


@pytest.mark.parametrize('method', ['rk4', 'butcher5'])
def test_t5_explicit_methods_reject_solver_time_and_point_to_time(method):
    ExpressionError, _ = _expressions()
    model = _batch(method, rate='k * A * t')
    with pytest.raises(ExpressionError, match=re.escape(
            f"name 't' at column 9 is not available with ode_method={method!r}; "
            "'t' is not model time on any method; use TIME.")):
        model.solve(verbose=False)


@pytest.mark.parametrize('method', ['scipy', 'scipy_sequential', 'batched_stiff'])
@pytest.mark.parametrize('rate', [
    'k * A * t', 'np.maximum(k * A, 0)', '(lambda z: z * k)(A)',
    'k * A * len([q for q in range(1)])', 'where(A > 0, k * A, 0) * TIME ** 0',
])
def test_t6_generated_code_names_stay_valid(method, rate):
    model = _batch(method, rate=rate)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        warnings.simplefilter('ignore', desolver.ReactionFallbackWarning)
        if rate == 'k * A * t':
            warnings.simplefilter('always', FutureWarning)
            with pytest.warns(FutureWarning, match='Use TIME for model time'):
                model.solve(verbose=False)
        else:
            model.solve(verbose=False)
    assert np.isfinite(model.A.concentration).all()


@pytest.mark.parametrize('rate,where', [
    ('(lambda q: q)(k * A) + q', 'column 24'),
    ('k * A * len([q for q in q])', 'column 25'),
    ('k * A * len([0 for q[0] in range(1)])', 'column 20'),
    ('(lambda: (q := k * A))() + q', 'column 28'),
    ('(lambda q=q: q)(k * A)', 'column 11'),
    ('(lambda é: é)(k * A) + q', 'column 24'),
    ('\n  k * A * q', 'line 2, column 11'),
])
def test_t6_local_bindings_do_not_hide_free_names(rate, where):
    ExpressionError, _ = _expressions()
    model = _batch('scipy', rate=rate)
    with pytest.raises(ExpressionError, match=re.escape(f"unknown name 'q' at {where}.")):
        model.solve(verbose=False)


def test_t6_walrus_target_is_local_to_its_expression():
    model = _batch('scipy', rate='(scaled := k * A) + scaled')
    reference = _batch('scipy', rate='2 * k * A')
    _solve(model)
    _solve(reference)
    assert model.A.concentration.tobytes() == reference.A.concentration.tobytes()


def test_t6_misspelled_function_suggests_a_function():
    ExpressionError, _ = _expressions()
    model = _batch('scipy', rate='k * exxp(-A)')
    with pytest.raises(ExpressionError, match=re.escape("Did you mean 'exp'?")):
        model.solve(verbose=False)
    model = _batch('scipy', rate='k * missing')
    with pytest.raises(ExpressionError, match=re.escape(
            "unknown name 'missing' at column 5. It is not a species, constant, function or rate.")):
        model.solve(verbose=False)


def _unused_messages(caught):
    _, UnusedNameWarning = _expressions()
    return [w for w in caught if issubclass(w.category, UnusedNameWarning)]


@pytest.mark.parametrize('method', METHODS)
def test_t7_one_warning_lists_unused_rates_and_constants(method):
    _, UnusedNameWarning = _expressions()
    assert issubclass(UnusedNameWarning, UserWarning)
    cases = [
        (dict(extra_rate=True), "No rates, dcdt or functions expression uses rates 'Q'. Remove "
                                "them, or ignore UnusedNameWarning if they are intentional."),
        (dict(extra_constant=True), "No rates, dcdt or functions expression uses constants "
                                    "'T'. Remove them, or ignore UnusedNameWarning if they are "
                                    "intentional."),
        (dict(extra_rate=True, extra_constant=True),
         "No rates, dcdt or functions expression uses rates 'Q'; constants 'T'. Remove them, or "
         "ignore UnusedNameWarning if they are intentional."),
    ]
    for options, message in cases:
        model = _batch(method)
        if options.get('extra_rate'):
            model.rates['Q'] = '2 * k * A'
        if options.get('extra_constant'):
            model.constants['T'] = 5
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model.solve(verbose=False)
            model.solve(verbose=False)
        notice, = _unused_messages(caught)
        assert str(notice.message) == message
        assert Path(notice.filename) == Path(__file__)


def test_t7_warning_repeats_only_when_the_unused_set_changes():
    model = _batch()
    model.constants['T'] = 5
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.solve(verbose=False)
        model.constants['T2'] = 6
        model.solve(verbose=False)
        model.solve(verbose=False)
        del model.constants['T'], model.constants['T2']
        model.solve(verbose=False)
        model.constants['T'] = 5
        model.solve(verbose=False)
    assert [str(w.message).split(' Remove')[0] for w in _unused_messages(caught)] == [
        "No rates, dcdt or functions expression uses constants 'T'.",
        "No rates, dcdt or functions expression uses constants 'T', 'T2'.",
        "No rates, dcdt or functions expression uses constants 'T'.",
    ]


def test_t8_check_raises_the_same_error_and_reports_unused_names():
    ExpressionError, _ = _expressions()
    model = _batch('rk4', rate='k * AA')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(ExpressionError) as from_check:
            model.check()
        with pytest.raises(ExpressionError) as from_solve:
            model.solve(verbose=False)
    assert str(from_check.value) == str(from_solve.value)
    model = _batch('scipy')
    model.rates['Q'] = 'A'
    model.constants['T'] = 5
    species, dcdt = dict(model.species), dict(model.dcdt)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        report = model.check()
    assert not caught
    assert (report.unused_rates, report.unused_constants) == (('Q',), ('T',))
    assert str(report).endswith("uses rates 'Q'; constants 'T'. Remove them, or ignore "
                                "UnusedNameWarning if they are intentional.")
    assert dict(model.species) == species and dict(model.dcdt) == dcdt
    clean = _batch('scipy').check()
    assert (clean.unused_rates, clean.unused_constants) == ((), ())
    assert 'UnusedNameWarning' not in str(clean)


def test_t9_batch_cells_and_streaming():
    ExpressionError, UnusedNameWarning = _expressions()
    model = _batch('batched_stiff', rate='k * AA', N=3)
    with pytest.raises(ExpressionError, match="Did you mean 'A'"):
        model.solve(verbose=False)
    stream = Batch(1, 0.1, 'scipy', streaming=True)
    stream.add_species('A', 1)
    stream.constants.update(k=1, T=5)
    stream.rates['R'] = 'k * AA'
    stream.dcdt['A'] = '-R'
    with pytest.raises(ExpressionError):
        stream.step(0.1)
    assert stream.step_index == 0
    stream.rates['R'] = 'k * A'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        stream.step(0.1)
        stream.step(0.1)
    notice, = _unused_messages(caught)
    assert "constants 'T'" in str(notice.message)


def test_t10_error_pickles():
    ExpressionError, _ = _expressions()
    with pytest.raises(ExpressionError) as caught:
        _batch(rate='k * AA').solve(verbose=False)
    copy = pickle.loads(pickle.dumps(caught.value))
    assert type(copy) is ExpressionError and str(copy) == str(caught.value)
    assert vars(copy) == vars(caught.value)


def test_t11_exports():
    ExpressionError, UnusedNameWarning = _expressions()
    assert {'ExpressionError', 'UnusedNameWarning'} <= set(porousmedialab.__all__)
    assert issubclass(ExpressionError, ValueError)


def test_t12_warm_restore_checks_the_receiving_model():
    ExpressionError, _ = _expressions()

    def model(method):
        stream = Batch(1, 0.1, method, streaming=True)
        stream.add_species('A', 1)
        stream.constants['k'] = 1
        stream.rates['R'] = 'k * A * (1 + t)'
        stream.dcdt['A'] = '-R'
        return stream

    source = model('scipy')
    with pytest.warns(FutureWarning, match='Use TIME for model time'):
        source.step(0.1)
    state = source.get_state()
    target = model('scipy')
    with pytest.warns(FutureWarning, match='Use TIME for model time'):
        target.set_state(state)
    target.step(0.1)
    source.step(0.1)
    assert target.state['A'].tobytes() == source.state['A'].tobytes()
    target = model('rk4')
    with pytest.raises(ExpressionError, match=re.escape(
            "name 't' at column 14 is not available with ode_method='rk4'; "
            "'t' is not model time on any method; use TIME.")):
        target.set_state(state)
    assert target.step_index == 0


@pytest.mark.parametrize('method', [*METHODS, 'compiled', 'monolithic', 'monolithic_compiled'])
@pytest.mark.parametrize('text,constants,expected', [
    ('10 ** where(X < 2, -1, 0)', {}, .1),
    ('10 ** (X < 2)', {}, 10.),
    ('10**-3', {}, .001),
    ('where((10**where(X<2,-1,0) > 0.5) & (X > 0), 1, 0)', {}, 0.),
    ('where((10**where(X<2,-1,0) > 0.05) & (X > 0), 1, 0)', {}, 1.),
    ('1e-20 * 10**(20*((X<2)&(X>0)))', {}, 1.),
    ('10 ** exponent', {'exponent': -1}, .1),
    ('10 ** exponent', {'exponent': np.array([-1], dtype=np.int8)}, .1),
    ('q ** where(X < 2, -1, 0)', {'q': 10}, .1),
    ('1e-20 * 10 ** where(X < 2, 20, 0)', {}, 1.),
    ('1e-19 * 3 ** where(X < 2, 40, 0)', {}, 1e-19 * 3.**40),
    ('q ** 2', {'q': np.array([12], dtype=np.int8)}, 144.),
    ('q*q', {'q': np.array([256], dtype=np.int16)}, 65536.),
    ('1e-8*(q*q)', {'q': np.array([65536], dtype=np.int32)}, 42.94967296),
    ('abs(q)', {'q': np.array([-128], dtype=np.int8)}, 128.),
    ('-q', {'q': np.array([-128], dtype=np.int8)}, 128.),
    ('-q', {'q': np.array([1], dtype=np.uint8)}, -1.),
    ('where(q + q == -56, 1, 2)', {'q': np.array([100], dtype=np.int8)}, 2.),
    ('where(q == 9007199254740992, 1, 2)', {'q': np.array([9007199254740993])}, 2.),
    ('(10 ** where(X < 2, 1, -1)) & 3', {}, 2.),
    ('(10 ** where(X < 2, 16, -1) + 1 - 10000000000000000)', {}, 0.),
    ('1 / 2', {}, .5),
    ('q // 3', {'q': np.array([-7], dtype=np.int8)}, -3.),
    ('q % 3', {'q': np.array([-7], dtype=np.int8)}, 2.),
    ('where(q, 3, 5)', {'q': np.bool_(True)}, 3.),
    ('q[j]', {'q': np.array([7.]), 'j': np.int8(0)}, 7.),
    ('aux', {}, .1),
    ('direct', {}, .1),
])
def test_whole_number_rates(method, text, constants, expected):
    from porousmedialab import NoFlux, reaction_backend, reaction_ir

    if 'compiled' in method and not reaction_backend.available():
        pytest.skip('Numba is unavailable')
    monolithic = method.startswith('monolithic')
    options = dict(non_negative_rates=False)
    if monolithic:
        model = Column(1., .5, 1., 1., porosity=1., coupling='monolithic',
                       ode_method='batched_stiff', streaming=True, **options,
                       reaction_backend='compiled' if method.endswith('compiled') else 'numpy')
        for name, initial in [('X', 1.), ('P', 300.)]:
            model.add_species(name, init_conc=initial, D=.1, top=NoFlux(), bottom=NoFlux(),
                              phase='aqueous')
    else:
        if method in ('compiled', 'batched_stiff'):
            options['reaction_backend'] = 'compiled' if method == 'compiled' else 'numpy'
        model = Batch(1., 1., ode_method='batched_stiff' if method == 'compiled' else method,
                      **options)
        model.add_species('X', np.int8(1))
        model.add_species('P', 300.)
    model.constants.update(constants)
    if text == 'aux':
        model.functions['aux'] = '10 ** where(X < 2, -1, 0)'
    if text == 'direct':
        model.dcdt['P'] = '10 ** where(X < 2, -1, 0)'
    else:
        model.rates['R'] = text
        model.dcdt['P'] = 'R'
    if monolithic and text in ('(10 ** where(X < 2, 1, -1)) & 3', 'q // 3', 'q % 3',
                              'where(q, 3, 5)', 'q[j]'):
        with pytest.raises(reaction_ir.UnsupportedReaction):
            model.step(1.)
        return
    if method == 'monolithic_compiled' and '10000000000000000' in text:
        with pytest.raises(reaction_ir.UnsupportedReaction, match="unsupported scalar operation 'lit'"):
            model.step(1.)
        return
    if text == 'q[j]' and method in ('rk4', 'butcher5', 'scipy_sequential'):
        with pytest.raises((ValueError, IndexError)):
            model.solve(verbose=False)
        return
    if monolithic:
        model.step(1.)
    else:
        model.solve(verbose=False)
    np.testing.assert_allclose(model.profiles['P'], 300. + expected, atol=1e-8, rtol=0)
    if not monolithic and text != 'direct':
        model.reconstruct_rates()
        np.testing.assert_allclose(model.estimated_rates['R'], expected, atol=1e-12, rtol=1e-12)
    assert all(model.constants[name] is value for name, value in constants.items())
    if text != 'direct':
        assert model.rates['R'] == text


@pytest.mark.parametrize('method', ['scipy', 'rk4', 'batched_stiff'])
def test_whole_power_live_exponent_and_export(method, tmp_path):
    import h5py

    model = Batch(3., 1., ode_method=method)
    model.add_species('P', 0.)
    text = '10 ** q'
    model.rates['R'] = text
    model.dcdt['P'] = 'R'
    model.constants['q'] = np.array([1], dtype=np.int8)
    model.integrate_one_timestep(1)
    model.constants['q'][0] = -1
    model.integrate_one_timestep(2)
    model.set_constants(q=-2)
    model.integrate_one_timestep(3)
    np.testing.assert_allclose(model.P.concentration[0], [0., 10., 10.1, 10.11])
    filename = tmp_path / 'whole-power.h5'
    with pytest.warns(UserWarning, match='current constants'):
        model.save_results_in_hdf5(filename)
    with h5py.File(filename) as data:
        assert data['rates/R'].asstr()[()] == text
        assert data['parameters/q'].asstr()[()] == str(model.constants['q'])
        np.testing.assert_allclose(data['estimated_rates/R'][()], .01)


@pytest.mark.parametrize('rate, expected', [
    ('10**sign(where(X<2,-1,1))', '10.0 ** sign(where(X < 2, -1, 1))'),
    ('10**maximum(where(X<2,-1,1),-2)', '10.0 ** maximum(where(X < 2, -1, 1), -2)'),
    ('q[10**exponent]', 'q[10**exponent]'),
    ('10**20', '10**20'),
])
def test_whole_power_types_in_calls_and_indices(rate, expected):
    from porousmedialab.expressions import normalize_rate_powers

    _, rates, _ = normalize_rate_powers({'q', 'exponent'}, {}, {'R': rate}, {})
    assert rates['R'] == expected


def test_whole_power_reports_original_fallback_expression():
    text = 'np.maximum(10**where(A<2,-1,0), 0)'
    model = _batch('batched_stiff', rate=text)
    with pytest.warns(desolver.ReactionFallbackWarning, match=re.escape(repr(text))):
        model.solve(verbose=False)


def test_whole_power_follows_chained_function_and_rate_types():
    from porousmedialab.expressions import normalize_rate_powers

    functions = {'E': 'where(X<2,-1,0)', 'F': 'E + 1'}
    rates = {'R': 'F - 1', 'Q': '10**R'}
    _, prepared_rates, dcdt = normalize_rate_powers(set(), functions, rates, {'X': '10**R'})
    assert prepared_rates['Q'] == dcdt['X'] == '10.0 ** R'


@pytest.mark.parametrize('method', ['scipy', 'rk4', 'butcher5', 'batched_stiff'])
@pytest.mark.parametrize('function, rate, expected', [
    ('10**E', 'k*A*((f & 3) > 0)', 1.),
    ('E**2', 'k*A*(1 << f)', 2.),
    ('10**where(A < 2, -E, 0)', 'k*where((f > 0.05) & (A > 0), 1, 0)', 1.),
])
def test_whole_power_through_function_in_bitwise_rate(method, function, rate, expected):
    model = _batch(method, rate=rate, dcdt='0')
    model.add_species('P', 0.)
    model.dcdt['P'] = 'R'
    model.constants['E'] = 1
    model.functions['f'] = function
    model.solve(verbose=False)
    np.testing.assert_allclose(model.P.concentration[0, -1], expected, atol=1e-10)


@pytest.mark.parametrize('method', ['scipy', 'batched_stiff'])
@pytest.mark.parametrize('functions, rates, derivative, constants, expected', [
    ({'f': '2**n'}, {'R': 'q[f]*A'}, 'R', {'n': 1}, 3.),
    ({'f': 'g + 1', 'g': 'n**2'}, {'R': 'q[f]*A'}, 'R', {'n': 1}, 3.),
    ({'f': '2**n'}, {'R': 'f'}, 'q[R]*A', {'n': 1}, 3.),
    ({'f': '2**n'}, {'R': 'q[f]*A + f - 2'}, 'R', {'n': 1}, 3.),
    ({}, {'R': '(10**E)[i]'}, 'R', {'E': np.array([1, 2]), 'i': 0}, 10.),
    ({'f': 'n**2'}, {'R': 'q[f]*f[j]'}, 'R', {'n': np.array([1, 2]), 'j': 1}, [4., 20.]),
    ({'f': 'n**2'}, {'R': 'q[f[j]]'}, 'R', {'n': np.array([1, 2]), 'j': 1}, 5.),
    ({}, {'R': 'np.take(q, (n**2)[j], mode="clip")'}, 'R', {'n': np.array([1, 2]), 'j': 1}, 5.),
    ({'f': 'n**2'}, {'R': 'np.take(q, f)'}, 'R', {'n': np.array([1, 2])}, [1., 5.]),
    ({}, {'R': 'np.take(q, np.maximum(n**2, 2))'}, 'R', {'n': np.array([1, 2])}, [3., 5.]),
    ({}, {'R': 'np.bitwise_and(n**2, 3)'}, 'R', {'n': np.array([1, 2])}, [1., 0.]),
    ({}, {'R': 'np.sum([q[i] for i in range(m**2)])'}, 'R', {'m': 2}, 4.),
    ({}, {'R': 'np.minimum(10**E, .05)'}, 'R', {'E': np.array([-1, -2])}, [.05, .01]),
    ({}, {'R': 'np.take(q, n**2) * 10.0**E'}, 'R',
     {'n': np.array([1, 2]), 'E': np.array([-1, -2])}, [.1, .05]),
    ({'f': 'n**2', 'g': 'f', 'h': 'g'}, {'R': '(np.take # Use the table.\n(q, h))'}, 'R',
     {'n': np.array([1, 2])}, [1., 5.]),
    ({'f': '10.0**E', 'g': 'f'}, {'R': 'g.take(j, mode="clip")'}, 'R',
     {'E': np.array([-1, -2]), 'j': 1}, .01),
    ({'f': 'n**2'}, {'R': 'f.astype(np.int64, casting="safe") * .25'}, 'R', {'n': np.array([1, 2])}, [.25, 1.]),
    ({}, {'R': 'np.minimum(n**2, 3, dtype=np.int64) * .25'}, 'R', {'n': np.array([1, 2])}, [.25, .75]),
    ({}, {'R': 'np.sum([q[k] for k in (m**2, m)])'}, 'R', {'m': 2}, 8.),
    ({}, {'R': '([.5]*m**0 + [1.5]*m**0) * q[1:3]'}, 'R', {'m': 2}, [.5, 4.5]),
    ({}, {'R': '(m**2).bit_length()'}, 'R', {'m': 2}, 3.),
    ({}, {'R': 'np.minimum(n**2, 3, np.empty_like(n)) * .25'}, 'R', {'n': np.array([1, 2])}, [.25, .75]),
    ({}, {'R': 'np.abs([.5, 1.5][:] * m**0)'}, 'R', {'m': 2}, [.5, 1.5]),
    ({}, {'R': '4 + np.arctan2(-n**2, -1)'}, 'R', {'n': np.array([0, 1])}, [4 + np.pi, 4 - .75*np.pi]),
    ({'f': '[.5, 1.5]'}, {'R': 'np.abs(f * m**0)'}, 'R', {'m': 2}, [.5, 1.5]),
    ({}, {'R': 'np.abs(values * m**0)'}, 'R', {'m': 2, 'values': [.5, 1.5]}, [.5, 1.5]),
    ({'clip': 'np.minimum'}, {'R': 'clip(n**2, 3, out) * .25'}, 'R',
     {'n': np.array([1, 2]), 'out': np.array([0, 0])}, [.25, .75]),
    ({}, {'R': '.75 if m**0 is one else .25'}, 'R', {'m': 2, 'one': 1}, .75),
    ({'f': 'm**0'}, {'R': '.75 if f is not one else .25'}, 'R', {'m': 2, 'one': 1}, .25),
    ({'f': '10**E > .05'}, {'R': 'q[f + 0]'}, 'R', {'E': np.array([-1, -2])}, [1., 0.]),
])
def test_whole_power_through_reaction_name_in_index(method, functions, rates, derivative,
                                                    constants, expected):
    model = _batch(method, dcdt='0', N=2)
    model.add_species('P', 0.)
    del model.constants['k']
    model.constants.update(constants)
    if 'q' in rates['R'] or 'q' in derivative:
        model.constants['q'] = np.array([0., 1., 3., 0., 5.])
    model.functions.update(functions)
    model.rates.update(rates)
    model.dcdt['P'] = derivative
    model.solve(verbose=False)
    np.testing.assert_allclose(model.P.concentration[:, -1], expected, atol=1e-10)
    if derivative == 'R':
        model.reconstruct_rates()
        np.testing.assert_allclose(model.estimated_rates['R'][:, -1], expected, atol=1e-12)


def test_one_power_that_can_need_whole_numbers_keeps_all_powers():
    from porousmedialab.expressions import normalize_rate_powers

    groups = {'f': '10**E'}, {'R': 'q[n**2]', 'S': 'f'}, {'X': '10**E'}
    assert normalize_rate_powers({'E', 'n'}, *groups) == groups


def test_whole_power_with_list_constant():
    model = _batch('rk4', rate='k*10**exponent', dcdt='R')
    model.constants.update(exponent=[-1], unused=[[1.], [1., 2.]])
    model.solve(verbose=False)
    np.testing.assert_allclose(model.A.concentration[0, -1], 1.1, atol=1e-10)
