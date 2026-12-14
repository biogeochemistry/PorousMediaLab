"""Model-time semantics (TIME in Batch and Column), solver 't' deprecation, and L1."""

from pathlib import Path
import importlib.util
import re
import warnings

import numpy as np
import pytest

from porousmedialab import Batch, Column, ExpressionError

ALL_METHODS = ('scipy', 'scipy_sequential', 'batched_stiff', 'rk4', 'butcher5')
SCIPY_FAMILY = ('scipy', 'scipy_sequential', 'batched_stiff')
EXPLICIT_METHODS = ('rk4', 'butcher5')
HAS_NUMBA = importlib.util.find_spec('numba') is not None
HAS_XARRAY = importlib.util.find_spec('xarray') is not None
HAS_PANDAS = importlib.util.find_spec('pandas') is not None

T_SPAN = 0.1
DT = 0.01


def _time_column(method='scipy', *, tstart=0.0, splitting='lie', streaming=False,
                 negative_policy='clip', reaction_backend='numpy'):
    col = Column(
        1.0, 0.25, tstart + T_SPAN, DT, ode_method=method, tstart=tstart,
        splitting=splitting, streaming=streaming, negative_policy=negative_policy,
        reaction_backend=reaction_backend,
    )
    col.add_species(1.0, 'A', 0.0, 1.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    col.add_species(1.0, 'B', 0.01, 1.0, 1.0, 'constant', 0.0, 'flux')
    col.rates['R'] = 'TIME'
    col.dcdt['A'] = '-R'
    col.dcdt['B'] = '-0.1 * B'
    return col


def _model_time_prediction(tstart, span=T_SPAN):
    return 1.0 - ((tstart + span) ** 2 - tstart ** 2) / 2.0


def _future_warnings(caught):
    return [w for w in caught if issubclass(w.category, FutureWarning)]


# ---------- AC1: Column TIME across all 5 methods, Lie & Strang, ts=0 and 5 ----------

@pytest.mark.parametrize('splitting', ('lie', 'strang'))
@pytest.mark.parametrize('method', ALL_METHODS)
@pytest.mark.parametrize('tstart', (0.0, 5.0))
def test_ac1_column_time_matches_model_time(splitting, method, tstart):
    col = _time_column(method, tstart=tstart, splitting=splitting)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        col.solve(verbose=False)
    expected = _model_time_prediction(tstart)
    tol = 5e-5 if (method == 'batched_stiff' and tstart == 0.0) else 1e-6
    np.testing.assert_allclose(col.A.concentration[:, -1], expected, rtol=0.0, atol=tol)
    assert 'TIME' not in col.species
    assert 'TIME' not in col.dcdt
    assert 'TIME' not in col.profiles
    if method == 'batched_stiff':
        stats = col.reaction_solver_stats
        assert stats.fallback_calls == 0
        assert stats.last_route == 'ros3'
        assert stats.last_backend == 'numpy'


@pytest.mark.parametrize('splitting', ('lie', 'strang'))
def test_ac1_column_time_with_implicit_ph(splitting):
    col = Column(1.0, 0.25, 5.0 + T_SPAN, DT, ode_method='batched_stiff', tstart=5.0,
                 splitting=splitting, ph_coupling='implicit')
    col.add_species(1.0, 'A', 0.0, 1.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    col.add_species(1.0, 'DIC', 0.01, 2.0, 2.0, 'constant', 0.0, 'flux')
    col.add_species(1.0, 'Bg', 0.0, -1.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    col.add_acid(['CO2aq', 'HCO3', 'CO3'], [6.4, 10.3], total='DIC')
    col.add_background_charge('Bg')
    col.add_water_diagnostics()
    col.set_acid_base_constants(conc_to_molar=1e-3)
    col.rates['R'] = 'TIME'
    col.dcdt['A'] = '-R'
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        col.solve(verbose=False)
    np.testing.assert_allclose(col.A.concentration[:, -1], _model_time_prediction(5.0), rtol=0.0, atol=1e-6)
    assert col.reaction_solver_stats.fallback_calls == 0
    assert 'TIME' not in col.species
    assert np.isfinite(col.pH.concentration).all()


@pytest.mark.skipif(not HAS_NUMBA, reason='numba not installed')
def test_ac1_column_time_compiled_backend():
    col = _time_column('batched_stiff', tstart=5.0, splitting='strang', reaction_backend='compiled')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        col.solve(verbose=False)
    np.testing.assert_allclose(col.A.concentration[:, -1], _model_time_prediction(5.0), rtol=0.0, atol=1e-6)
    stats = col.reaction_solver_stats
    assert stats.fallback_calls == 0
    assert stats.last_backend == 'compiled'


@pytest.mark.parametrize('policy', ('clip', 'raise'))
@pytest.mark.parametrize('tstart', (-1.0, 0.0, 5.0))
@pytest.mark.parametrize('method', ('scipy', 'batched_stiff', 'rk4'))
def test_ac1_column_time_with_negative_policies_and_zero_floor(policy, tstart, method):
    col = Column(1.0, 0.5, tstart + T_SPAN, DT, ode_method=method, tstart=tstart,
                 negative_policy=policy, non_negative_rates=False)
    col.add_species(1.0, 'A', 0.0, 2.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    col.rates['R'] = 'TIME'
    col.dcdt['A'] = '-R'
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        col.solve(verbose=False)
    expected = 2.0 - ((tstart + T_SPAN) ** 2 - tstart ** 2) / 2.0
    np.testing.assert_allclose(col.A.concentration[:, -1], expected, rtol=0.0, atol=1e-6)
    col.reconstruct_rates()
    np.testing.assert_array_equal(col.estimated_rates['R'], np.broadcast_to(col.time, (col.N, col.time.size)))


@pytest.mark.parametrize('method', ALL_METHODS)
def test_ac1_column_check_before_solve_with_time(method):
    col = _time_column(method, tstart=5.0)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        report = col.check()
    assert report.unused_rates == ()
    assert 'TIME' not in col.species
    assert 'TIME' not in col.dcdt


@pytest.mark.parametrize('source', ('functions', 'dcdt', 'add_reaction'))
def test_ac1_column_time_from_functions_dcdt_and_add_reaction(source):
    col = Column(1.0, 0.5, 5.0 + T_SPAN, DT, ode_method='batched_stiff', tstart=5.0)
    col.add_species(1.0, 'A', 0.0, 1.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    col.add_species(1.0, 'C', 0.0, 0.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    if source == 'functions':
        col.functions['f'] = 'TIME'
        col.rates['R'] = 'f'
        col.dcdt['A'] = '-R'
    elif source == 'dcdt':
        col.dcdt['A'] = '-TIME'
    else:
        col.add_reaction('R', 'A -> C', 'TIME')
    col.solve(verbose=False)
    np.testing.assert_allclose(col.A.concentration[:, -1], _model_time_prediction(5.0), rtol=0.0, atol=1e-6)
    assert col.reaction_solver_stats.fallback_calls == 0


# ---------- AC2: Column reconstruct_rates() with R = 'TIME' ----------

@pytest.mark.parametrize('splitting', ('lie', 'strang'))
@pytest.mark.parametrize('method', ALL_METHODS)
@pytest.mark.parametrize('tstart', (0.0, 5.0))
def test_ac2_column_reconstruct_rates_time_grid_exact(splitting, method, tstart):
    col = _time_column(method, tstart=tstart, splitting=splitting)
    col.solve(verbose=False)
    col.reconstruct_rates()
    expected = np.broadcast_to(col.time, (col.N, col.time.size))
    np.testing.assert_array_equal(col.estimated_rates['R'], expected)
    assert 'TIME' not in col.species


def test_ac2_column_manual_step_reconstruct_rates_keeps_time_history():
    col = _time_column('scipy', tstart=5.0)
    for i in range(1, len(col.time)):
        col.integrate_one_timestep(i)
    assert 'TIME' in col.species
    col.reconstruct_rates()
    np.testing.assert_allclose(col.estimated_rates['R'], np.broadcast_to(col.time, (col.N, col.time.size)),
                               rtol=0.0, atol=1e-12)


# ---------- AC3: Column streaming, warm restore, reset, state, mass_balance, export ----------

@pytest.mark.parametrize('splitting', ('lie', 'strang'))
@pytest.mark.parametrize('method', ALL_METHODS)
def test_ac3_column_streaming_variable_widths_restore_and_reset(splitting, method):
    widths = (0.02, 0.05, 0.03)
    col = _time_column(method, tstart=5.0, splitting=splitting, streaming=True)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        col.step(widths[0])
        checkpoint = col.get_state()
        for width in widths[1:]:
            col.step(width)
    np.testing.assert_allclose(col.A.concentration[:, 1], 0.495, rtol=0.0, atol=1e-5)
    assert 'TIME' not in col.state
    balance = col.mass_balance()
    assert 'TIME' not in balance.species
    with pytest.raises(ValueError, match='generated species'):
        col.mass_balance('TIME')
    if method == 'batched_stiff':
        assert col.reaction_solver_stats.fallback_calls == 0

    # Warm restore onto a fresh unstarted streaming Column matches bitwise.
    restored = _time_column(method, tstart=5.0, splitting=splitting, streaming=True)
    restored.set_state(checkpoint)
    for width in widths[1:]:
        restored.step(width)
    assert restored.state['A'].tobytes() == col.state['A'].tobytes()
    assert restored.state['B'].tobytes() == col.state['B'].tobytes()

    # reset() restarts TIME at tstart and replays bitwise.
    first_a = col.state['A'].tobytes()
    col.reset()
    assert col.current_time == 5.0
    assert 'TIME' not in col.species
    for width in widths:
        col.step(width)
    assert col.state['A'].tobytes() == first_a


def test_ac3_column_streaming_with_acid_base_warm_restore_and_profile_import():
    def build():
        col = Column(1.0, 0.5, 5.1, 0.02, ode_method='batched_stiff', tstart=5.0, streaming=True)
        col.add_species(1.0, 'A', 0.0, 1.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
        col.add_species(1.0, 'DIC', 0.01, 2.0, 2.0, 'constant', 0.0, 'flux')
        col.add_species(1.0, 'Bg', 0.0, -1.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
        col.add_acid(['CO2aq', 'HCO3', 'CO3'], [6.4, 10.3], total='DIC')
        col.add_background_charge('Bg')
        col.set_acid_base_constants(conc_to_molar=1e-3)
        col.rates['R'] = 'TIME'
        col.dcdt['A'] = '-R'
        return col

    src = build()
    src.step(0.02)
    state = src.get_state()
    dst = build()
    dst.set_state(state)
    src.step(0.05)
    dst.step(0.05)
    assert dst.state['A'].tobytes() == src.state['A'].tobytes()
    assert dst.profiles['TIME'].tobytes() == src.profiles['TIME'].tobytes()
    # Warm profile import takes physical species only and keeps TIME at current_time.
    before_import = dst.profiles['TIME'].tobytes()
    imported = dst.state
    imported['A'] = np.full(dst.N, 3.0)
    dst.set_state(imported)
    assert dst.profiles['TIME'].tobytes() == before_import
    np.testing.assert_allclose(dst.profiles['TIME'], dst.current_time, rtol=0.0, atol=1e-14)


def test_ac3_column_history_time_excluded_from_mass_balance_and_exports():
    col = _time_column('scipy', tstart=5.0)
    col.solve(verbose=False)
    col.reconstruct_rates()
    assert 'TIME' not in col.mass_balance().species
    with pytest.raises(ValueError, match='generated species'):
        col.mass_balance('TIME')
    if HAS_XARRAY:
        ds = col.to_xarray()
        assert 'TIME' not in ds.data_vars
    if HAS_PANDAS:
        df = col.to_dataframe()
        assert 'TIME' not in set(df['species'])


# ---------- AC4: Non-TIME Column stays unchanged, shadowed TIME not registered ----------

@pytest.mark.parametrize('method', ALL_METHODS)
def test_ac4_non_time_column_never_registers_time_and_keeps_schema(method):
    col = Column(1.0, 0.5, 0.1, 0.01, ode_method=method, streaming=True)
    col.add_species(1.0, 'B', 0.01, 1.0, 1.0, 'constant', 0.0, 'flux')
    col.dcdt['B'] = '-0.1 * B'
    assert col._generated_stream_names() == ()
    schema = col._stream_schema()
    assert schema[0] == 3 and schema[4] == ()
    col.step(0.01)
    assert 'TIME' not in col.species
    assert 'TIME' not in col.dcdt
    if method == 'scipy':
        assert 'TIME' not in col.dynamic_functions['dydt_vectorized_str']


@pytest.mark.parametrize('setup', [
    ({'TIME': 2.0}, {}, {'R': 'TIME * A'}),
    ({}, {'TIME': '2 + 0 * A'}, {'R': 'TIME * A'}),
    ({}, {}, {'TIME': '2 + 0 * A', 'R': 'TIME * A'}),
    ({}, {}, {'R': '(lambda TIME: 2 * TIME)(A)'}),
])
def test_ac4_shadowed_time_on_column_does_not_register_generated_time(setup):
    consts, funcs, rates = setup
    col = Column(1.0, 0.5, 0.05, 0.01, ode_method='scipy')
    col.add_species(1.0, 'A', 0.0, 1.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    col.constants.update(consts)
    col.functions.update(funcs)
    col.rates.update(rates)
    col.dcdt['A'] = '-R'
    assert col._generated_stream_names() == ()
    col.solve(verbose=False)
    col.reconstruct_rates()
    np.testing.assert_array_equal(col.estimated_rates['R'], 2.0 * col.A.concentration)


def test_ac4_syntax_error_on_column_reports_real_section_and_key():
    col = Column(1.0, 0.5, 0.05, 0.01, ode_method='scipy')
    col.add_species(1.0, 'A', 0.0, 1.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    col.rates['R'] = 'TIME +'
    col.dcdt['A'] = '-R'
    with pytest.raises(ExpressionError) as caught:
        col.solve(verbose=False)
    assert caught.value.section == 'rates' and caught.value.key == 'R'


# ---------- AC5: Solver 't' deprecation FutureWarning & dedup ----------

@pytest.mark.parametrize('kind', ('Batch', 'Column'))
@pytest.mark.parametrize('method', SCIPY_FAMILY)
@pytest.mark.parametrize('section,key,expr', [
    ('functions', 'g', '1 + t'),
    ('rates', 'R', 'k * A * t'),
    ('dcdt', 'A', '-k * A * t'),
])
def test_ac5_solver_t_emits_exact_future_warning_once_and_preserves_value(kind, method, section, key, expr):
    if kind == 'Batch':
        model = Batch(0.05, 0.01, ode_method=method)
        model.add_species('A', 1.0)
    else:
        model = Column(1.0, 0.5, 0.05, 0.01, ode_method=method)
        model.add_species(1.0, 'A', 0.0, 1.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    model.constants['k'] = 1.0
    if section == 'functions':
        model.functions[key] = expr
        model.rates['R'] = 'k * A * g'
        model.dcdt['A'] = '-R'
    elif section == 'rates':
        model.rates[key] = expr
        model.dcdt['A'] = '-R'
    else:
        model.dcdt[key] = expr

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.solve(verbose=False)
        model.solve(verbose=False)
    future = _future_warnings(caught)
    assert len(future) == 1
    expected = (f"{section}[{key!r}] = {expr!r}: 't' is the time since the start of the "
                "current reaction step, not model time. It is deprecated and will be removed "
                "in 5.0. Use TIME for model time.")
    assert str(future[0].message) == expected
    assert Path(future[0].filename) == Path(__file__)


def test_ac5_solver_t_warning_dedup_changes_and_streaming():
    model = Batch(0.05, 0.01, ode_method='scipy')
    model.add_species('A', 1.0)
    model.constants['k'] = 1.0
    model.rates['R'] = 'k * A * t'
    model.dcdt['A'] = '-R'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.solve(verbose=False)
        model.solve(verbose=False)
        model.rates['R'] = '2 * k * A * t'
        model.solve(verbose=False)
        model.rates['R'] = 'k * A * TIME'
        model.solve(verbose=False)
        model.rates['R'] = 'k * A * t'
        model.solve(verbose=False)
    assert [str(w.message).split(':')[0] for w in _future_warnings(caught)] == [
        "rates['R'] = 'k * A * t'",
        "rates['R'] = '2 * k * A * t'",
        "rates['R'] = 'k * A * t'",
    ]

    stream = Column(1.0, 0.5, 0.1, 0.01, ode_method='scipy', streaming=True)
    stream.add_species(1.0, 'A', 0.0, 1.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    stream.rates['R'] = 'A * t'
    stream.dcdt['A'] = '-R'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        stream.step(0.01)
        stream.step(0.01)
        stream.step(0.01)
    assert len(_future_warnings(caught)) == 1


@pytest.mark.parametrize('splitting,expected', [('lie', 0.9995), ('strang', 0.99975)])
@pytest.mark.parametrize('tstart', (0.0, 5.0))
def test_ac5_step_local_t_value_unchanged(splitting, tstart, expected):
    col = Column(1.0, 0.5, tstart + T_SPAN, DT, ode_method='scipy', tstart=tstart, splitting=splitting)
    col.add_species(1.0, 'A', 0.0, 1.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    col.rates['R'] = 't'
    col.dcdt['A'] = '-R'
    with pytest.warns(FutureWarning, match='Use TIME for model time'):
        col.solve(verbose=False)
    np.testing.assert_allclose(col.A.concentration[:, -1], expected, rtol=0.0, atol=1e-5)


def test_ac5_constant_and_same_named_function_t_emits_no_warning():
    model = Batch(0.05, 0.01, ode_method='scipy')
    model.add_species('A', 1.0)
    model.constants['t'] = 1.0
    model.functions['t'] = '1 + t'
    model.rates['R'] = 't * A'
    model.dcdt['A'] = '-R'
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        model.solve(verbose=False)
        model.reconstruct_rates()
    np.testing.assert_array_equal(model.estimated_rates['R'], 2.0 * model.A.concentration)


# ---------- AC6: L1 binding-aware solver-time detection (48 prototype cases) ----------

L1_CASES = [
    pytest.param({'t': 2.0}, {}, {'R': 't*A'}, None, id='const-t'),
    pytest.param({}, {'t': '2+0*A'}, {'R': 't*A'}, None, id='func-t'),
    pytest.param({}, {}, {'t': '2+0*A', 'R': 't*A'}, None, id='rate-t-before-R'),
    pytest.param({}, {}, {'R': '(lambda t: 2*t)(A)'}, None, id='lambda-t'),
    pytest.param({}, {'t': '1+t'}, {'R': 'A*t'}, ('functions', 't'), id='func-t-self-ref'),
    pytest.param({}, {'g': '1+t'}, {'R': 'A*g'}, ('functions', 'g'), id='func-g-uses-t'),
    pytest.param({}, {}, {'R': 'A*(1+t)'}, ('rates', 'R'), id='rate-R-uses-t'),
    pytest.param({}, {}, {'R': 't*A', 't': '2+0*A'}, ('rates', 'R'), id='rate-R-before-rate-t'),
]


@pytest.mark.parametrize('kind', ('Batch', 'Column'))
@pytest.mark.parametrize('method', SCIPY_FAMILY)
@pytest.mark.parametrize('consts,funcs,rates,expected_error', L1_CASES)
def test_ac6_l1_binding_aware_reconstruct_and_warning(kind, method, consts, funcs, rates, expected_error):
    if kind == 'Batch':
        model = Batch(0.05, 0.01, ode_method=method)
        model.add_species('A', 1.0)
    else:
        model = Column(1.0, 0.5, 0.05, 0.01, ode_method=method)
        model.add_species(1.0, 'A', 0.0, 1.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    model.constants.update(consts)
    model.functions.update(funcs)
    model.rates.update(rates)
    model.dcdt['A'] = '-R'

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.solve(verbose=False)
    future = _future_warnings(caught)

    if expected_error is None:
        assert future == []
        model.reconstruct_rates()
        np.testing.assert_array_equal(model.estimated_rates['R'], 2.0 * model.A.concentration)
    else:
        assert len(future) == 1
        with pytest.raises(ExpressionError, match="reconstruct_rates\\(\\) cannot evaluate 't'") as exc:
            model.reconstruct_rates()
        assert (exc.value.section, exc.value.key, exc.value.name) == (*expected_error, 't')


# ---------- AC7: rk4 / butcher5 with solver 't' names TIME ----------

@pytest.mark.parametrize('kind', ('Batch', 'Column'))
@pytest.mark.parametrize('method', EXPLICIT_METHODS)
@pytest.mark.parametrize('section', ('functions', 'rates', 'dcdt'))
def test_ac7_explicit_methods_solver_t_error_names_time(kind, method, section):
    if kind == 'Batch':
        model = Batch(0.05, 0.01, ode_method=method)
        model.add_species('A', 1.0)
    else:
        model = Column(1.0, 0.5, 0.05, 0.01, ode_method=method)
        model.add_species(1.0, 'A', 0.0, 1.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    if section == 'functions':
        model.functions['g'] = '1 + t'
        model.dcdt['A'] = '-A * g'
    elif section == 'rates':
        model.rates['R'] = 'A * t'
        model.dcdt['A'] = '-R'
    else:
        model.dcdt['A'] = '-A * t'

    with pytest.raises(ExpressionError, match=re.escape(
            f"is not available with ode_method={method!r}; "
            "'t' is not model time on any method; use TIME.")) as exc:
        model.solve(verbose=False)
    assert 'scipy' not in str(exc.value)
    assert exc.value.section == section and exc.value.name == 't'


@pytest.mark.parametrize('method', EXPLICIT_METHODS)
def test_ac7_explicit_methods_allow_model_bound_t(method):
    model = Column(1.0, 0.5, 0.05, 0.01, ode_method=method)
    model.add_species(1.0, 'A', 0.0, 1.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    model.constants['t'] = 2.0
    model.rates['R'] = 't * A'
    model.dcdt['A'] = '-R'
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        model.solve(verbose=False)
        model.reconstruct_rates()
    np.testing.assert_array_equal(model.estimated_rates['R'], 2.0 * model.A.concentration)
