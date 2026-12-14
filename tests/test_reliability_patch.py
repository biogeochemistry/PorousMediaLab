"""Reliability patch 4.25.1: validation gaps and pickling."""

import copy
import pickle
import warnings

import numpy as np
import pytest
from scipy.sparse.linalg import SuperLU

from porousmedialab import Batch, Column, desolver
from porousmedialab.calibrator import Calibrator
from porousmedialab.expressions import ExpressionError

METHODS = ('scipy', 'scipy_sequential', 'rk4', 'butcher5', 'batched_stiff')
SCIPY_FAMILY = ('scipy', 'scipy_sequential', 'batched_stiff')
HENRY = "Henry partitioning requires species"
BACKGROUND = "Background charge must have a zero reaction term"


# ---------- T1 Henry partitioning with the generated pH ----------
def _henry_batch(ph_coupling='operator_split', *, henry=('Na', 'pH'), first=False):
    method = 'batched_stiff' if ph_coupling == 'implicit' else 'scipy'
    lab = Batch(0.01, 0.01, ode_method=method, ph_coupling=ph_coupling)
    lab.add_species('Na', 1.0)
    if first:
        lab.add_partition_equilibrium(*henry, 1.0)
    lab.add_ion('Na', 1, read_only=True)
    lab.add_water_diagnostics()
    if not first:
        lab.add_partition_equilibrium(*henry, 1.0)
    return lab


@pytest.mark.parametrize('ph_coupling', ('operator_split', 'implicit'))
@pytest.mark.parametrize('henry', (('Na', 'pH'), ('pH', 'Na')))
def test_t1_henry_rejects_generated_ph_at_registration(ph_coupling, henry):
    with pytest.raises(ValueError, match=HENRY):
        _henry_batch(ph_coupling, henry=henry)


@pytest.mark.parametrize('ph_coupling', ('operator_split', 'implicit'))
def test_t1_henry_registered_before_acid_base_fails_before_any_step(ph_coupling):
    lab = _henry_batch(ph_coupling, first=True)
    with pytest.raises(ValueError, match=HENRY):
        lab.check()
    with pytest.raises(ValueError, match=HENRY):
        lab.solve(verbose=False)
    assert lab.Na.concentration[0, -1] == 0.0  # no step was committed


def test_t1_henry_rejects_generated_ph_in_column():
    col = Column(1.0, 0.25, 0.01, 0.01)
    col.add_species(name='Na', D=1.0, init_conc=1.0, theta=1.0)
    col.add_partition_equilibrium('Na', 'pH', 1.0)
    col.add_ion('Na', 1, read_only=True)
    col.add_water_diagnostics()
    with pytest.raises(ValueError, match=HENRY):
        col.solve(verbose=False)


def test_t1_user_species_named_ph_without_acid_base_is_unchanged():
    lab = Batch(0.02, 0.01)
    lab.add_species('Na', 1.0)
    lab.add_species('pH', 3.0)
    lab.add_partition_equilibrium('Na', 'pH', 1.0)
    lab.solve(verbose=False)
    assert lab.Na.concentration[0, -1] == 2.0 and lab.pH.concentration[0, -1] == 2.0


# ---------- T2 declarative reactions on the background charge ----------
def _background(order, ph_coupling='operator_split', equation='A -> Bg'):
    method = 'batched_stiff' if ph_coupling == 'implicit' else 'scipy'
    lab = Batch(0.02, 0.01, ode_method=method, ph_coupling=ph_coupling)
    lab.add_species('A', 1.0)
    lab.add_species('Bg', 1.0)
    if order == 'before':
        lab.add_reaction('r', equation, '1.')
    lab.add_background_charge('Bg')
    lab.add_water_diagnostics()
    if order == 'after':
        lab.add_reaction('r', equation, '1.')
    return lab


@pytest.mark.parametrize('ph_coupling', ('operator_split', 'implicit'))
@pytest.mark.parametrize('order', ('before', 'after'))
def test_t2_declared_reaction_cannot_change_background_charge(order, ph_coupling):
    lab = _background(order, ph_coupling)
    with pytest.raises(ValueError, match=BACKGROUND):
        lab.check()
    with pytest.raises(ValueError, match=BACKGROUND):
        lab.solve(verbose=False)


def test_t2_background_as_net_zero_participant_is_unchanged():
    lab = _background('after', equation='A + Bg -> Bg')
    lab.solve(verbose=False)
    assert np.all(lab.Bg.concentration == 1.0)
    assert lab.A.concentration[0, -1] < 1.0


# ---------- T3 sensitivity() bounds ----------
def _calibrator(k, lower, upper):
    lab = Batch(1.0, 0.05)
    lab.add_species('A', 1.0)
    lab.constants['k'] = k
    lab.rates['R'] = 'k*A'
    lab.dcdt['A'] = '-R'
    cal = Calibrator(lab)
    cal.add_parameter('k', lower, upper)
    t = np.linspace(0.1, 1.0, 10)
    cal.add_measurement('A', np.exp(-2.0 * t), t)
    return cal


@pytest.mark.parametrize('k, lower, upper, message', [
    (5.0, 1.0, 3.0, r"Value of 'k' \(5\) lies outside its bounds \[1, 3\]"),
    (0.5, 1.0, None, r"Value of 'k' \(0.5\) lies outside its bounds \[1, inf\]"),
    (2.0, 3.0, 1.0, r"Bounds of 'k' must satisfy lower <= upper, got \[3, 1\]"),
    (2.0, np.nan, 3.0, r"Bounds of 'k' must satisfy lower <= upper, got \[nan, 3\]"),
    (np.inf, None, None, r"Value of 'k' \(inf\) lies outside"),
])
def test_t3_sensitivity_rejects_invalid_evaluation_point(k, lower, upper, message):
    cal = _calibrator(k, lower, upper)
    with pytest.raises(ValueError, match=message):
        cal.sensitivity()
    assert cal.lab.constants['k'] == k or np.isnan(k)
    assert not cal.lab.species['A']['concentration'][0, 1:].any()  # no solve ran


def test_t3_sensitivity_valid_points_are_unchanged():
    inside = _calibrator(2.0, 1.0, 3.0).sensitivity().values
    free = _calibrator(2.0, None, None).sensitivity().values
    assert inside.tobytes() == free.tobytes()
    at_upper = _calibrator(2.0, 1.0, 2.0).sensitivity().values  # backward difference
    assert np.isfinite(at_upper).all()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        fixed = _calibrator(2.0, 2.0, 2.0).sensitivity().values
    assert np.isnan(fixed).all()


# ---------- T4 pickling and copying ----------
def _batch(method, streaming=False):
    lab = Batch(0.05, 0.01, ode_method=method, N=3, streaming=streaming)
    lab.add_species('A', 1.0)
    lab.add_species('B', 0.0)
    lab.constants['k'] = 3.0
    lab.rates['R'] = 'k*A'
    lab.dcdt['A'] = '-R'
    lab.dcdt['B'] = 'R'
    return lab


def _column(method, streaming=False):
    col = Column(1.0, 0.1, 0.05, 0.01, ode_method=method, streaming=streaming)
    col.add_species(name='A', D=1.0, init_conc=0.0, theta=1.0, bc_top_value=1.0,
                    bc_top_type='dirichlet', bc_bot_value=0.0, bc_bot_type='flux')
    col.add_species(name='B', D=0.5, init_conc=0.0, theta=1.0, bc_top_value=0.0,
                    bc_top_type='flux', bc_bot_value=0.0, bc_bot_type='flux')
    col.constants['k'] = 3.0
    col.rates['R'] = 'k*A'
    col.dcdt['A'] = '-R'
    col.dcdt['B'] = 'R'
    return col


def _history(model):
    return b''.join(model.species[name]['concentration'].tobytes() for name in ('A', 'B'))


def _unpicklable(value, seen=None):
    seen = set() if seen is None else seen
    if id(value) in seen:
        return False
    seen.add(id(value))
    if isinstance(value, SuperLU) or callable(value) and not isinstance(value, type):
        return True
    if isinstance(value, dict):
        return any(_unpicklable(v, seen) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_unpicklable(v, seen) for v in value)
    return False


@pytest.mark.parametrize('make', (_batch, _column))
@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('solved', (False, True))
def test_t4_history_models_pickle_and_deepcopy_bitwise(make, method, solved):
    reference = make(method)
    reference.solve(verbose=False)
    model = make(method)
    if solved:
        model.solve(verbose=False)
    state = model.__getstate__()
    assert not _unpicklable(state['species']) and not _unpicklable(state['dynamic_functions'])
    for restored in (pickle.loads(pickle.dumps(model)), copy.deepcopy(model)):
        if solved:
            assert _history(restored) == _history(reference)
            restored.reset()
        restored.solve(verbose=False)
        assert _history(restored) == _history(reference)
    if solved:  # the original keeps its live solver objects
        model.reset()
        model.solve(verbose=False)
        assert _history(model) == _history(reference)


@pytest.mark.parametrize('make', (_batch, _column))
@pytest.mark.parametrize('method', METHODS)
def test_t4_streaming_models_continue_bitwise_after_copy(make, method):
    model = make(method, streaming=True)
    model.step(0.01)
    copies = (pickle.loads(pickle.dumps(model)), copy.deepcopy(model))
    for stepped in (model, *copies):
        stepped.step(0.01)
        stepped.step(0.01)
    for restored in copies:
        for name in ('A', 'B'):
            assert restored.profiles[name].tobytes() == model.profiles[name].tobytes()


# ---------- T5 numexpr reductions ----------
@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('reduction', ('max', 'min', 'sum', 'prod'))
@pytest.mark.parametrize('section', ('functions', 'rates', 'dcdt'))
def test_t5_reductions_are_rejected_with_a_where_hint(method, reduction, section):
    lab = Batch(0.02, 0.01, ode_method=method, N=3)
    lab.add_species('A', np.array([1.0, 2.0, 3.0]))
    text = f'{reduction}(A, 0)'
    if section == 'functions':
        lab.functions['f'] = text
        lab.rates['R'] = 'f'
        lab.dcdt['A'] = '-R'
    elif section == 'rates':
        lab.rates['R'] = text
        lab.dcdt['A'] = '-R'
    else:
        lab.dcdt['A'] = f'-{text}'
    with pytest.raises(ExpressionError, match=r'reduction over all model nodes.*where\(a > b, a, b\)') as caught:
        lab.check()
    assert caught.value.name == reduction and caught.value.section == section


@pytest.mark.parametrize('method', ('rk4', 'butcher5'))
def test_t5_elementwise_numexpr_functions_are_unchanged(method):
    results = []
    for text in ('maximum(k*A, 0)', 'where(k*A > 0, k*A, 0)'):
        lab = Batch(0.2, 0.01, ode_method=method, N=5)
        lab.add_species('A', np.linspace(1.0, 2.0, 5))
        lab.constants['k'] = 1.0
        lab.rates['R'] = text
        lab.dcdt['A'] = '-R'
        lab.solve(verbose=False)
        results.append(lab.A.concentration.tobytes())
    assert results[0] == results[1]


# ---------- T6 reconstruct_rates with the step time t ----------
@pytest.mark.parametrize('method', SCIPY_FAMILY)
@pytest.mark.parametrize('section', ('functions', 'rates'))
def test_t6_reconstruct_rates_names_step_time(method, section):
    lab = Batch(0.05, 0.01, ode_method=method)
    lab.add_species('A', 1.0)
    if section == 'functions':
        lab.functions['g'] = '1 + t'
        lab.rates['R'] = 'A * g'
    else:
        lab.rates['R'] = 'A * (1 + t)'
    lab.dcdt['A'] = '-R'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', desolver.ReactionFallbackWarning)
        with pytest.warns(FutureWarning, match='Use TIME for model time'):
            lab.solve(verbose=False)
    with pytest.raises(ExpressionError, match="reconstruct_rates\\(\\) cannot evaluate 't'") as caught:
        lab.reconstruct_rates()
    assert caught.value.name == 't' and caught.value.section == section


def test_t6_reconstruct_rates_without_t_is_unchanged():
    lab = Batch(0.05, 0.01)
    lab.add_species('A', 1.0)
    lab.rates['R'] = '2 * A'
    lab.dcdt['A'] = '-R'
    lab.solve(verbose=False)
    lab.reconstruct_rates()
    np.testing.assert_array_equal(lab.estimated_rates['R'], 2 * lab.A.concentration)


# ---------- T7 module attributes ----------
@pytest.mark.parametrize('method', SCIPY_FAMILY)
@pytest.mark.parametrize('text, attribute, suggestion', [
    ('np.expp(-A)', 'np.expp', 'np.exp'),
    ('A * np.linalg.normm([1.0])', 'np.linalg.normm', 'np.linalg.norm'),
])
def test_t7_unknown_module_attribute_is_an_expression_error(method, text, attribute, suggestion):
    lab = Batch(0.02, 0.01, ode_method=method)
    lab.add_species('A', 1.0)
    lab.rates['R'] = text
    lab.dcdt['A'] = '-R'
    with pytest.raises(ExpressionError, match=f"unknown attribute '{attribute}'") as caught:
        lab.check()
    assert caught.value.name == attribute and suggestion in caught.value.suggestions


@pytest.mark.parametrize('text', ('np.exp(-A)', 'np.maximum(A, 0)', 'A + 0 * np.random.rand()',
                                  'np.where(np.isnan(A), 0, A)', '(lambda np: np.T)(A)'))
def test_t7_valid_module_attributes_are_unchanged(text):
    lab = Batch(0.02, 0.01)
    lab.add_species('A', 1.0)
    lab.rates['R'] = text
    lab.dcdt['A'] = '-R'
    lab.solve(verbose=False)


# ---------- T8 float64 range of declared coefficients ----------
@pytest.mark.parametrize('equation, species, problem', [
    ('1e309/3 A -> B', 'A', 'overflows'),
    ('1e309 A -> B', 'A', 'overflows'),
    ('(1e200 * 1e200) A -> B', 'A', 'overflows'),
    ('1e308 A + 1e308 A -> B', 'A', 'overflows'),
    ('A -> 3/1e-310 B', 'B', 'overflows'),
    ('1e-400 A -> B', 'A', 'rounds to zero in'),
    ('A -> 1e-330 B', 'B', 'rounds to zero in'),
    ({'A': -1, 'B': 10 ** 400}, 'B', 'overflows'),
    ({'A': -1, 'B': '1e-400'}, 'B', 'rounds to zero in'),
])
def test_t8_coefficients_outside_float64_fail_at_add_reaction(equation, species, problem):
    lab = Batch(0.02, 0.01)
    lab.add_species('A', 1.0)
    lab.add_species('B', 0.0)
    with pytest.raises(ValueError, match=f"Reaction 'r': the net coefficient of '{species}' "
                                         f"{problem} float64"):
        lab.add_reaction('r', equation, 'A')
    assert 'r' not in lab.rates and not lab.__dict__.get('_reactions')


@pytest.mark.parametrize('equation, balance', [
    ('1e300 A -> B', {'A': '-' + str(10 ** 300) + ' * r', 'B': 'r'}),
    ('A -> 1/3 B', {'A': '-r', 'B': '0.3333333333333333 * r'}),
    ({'A': -1, 'B': 1e-320}, {'A': '-r', 'B': '1e-320 * r'}),
    ('A + 1e308 A -> B', None),
])
def test_t8_representable_coefficients_are_unchanged(equation, balance):
    lab = Batch(0.02, 0.01)
    lab.add_species('A', 1.0)
    lab.add_species('B', 0.0)
    lab.add_reaction('r', equation, '1e-320 * A')
    table = lab.reaction_table()
    if balance is not None:
        assert dict(table.balance) == balance
    lab.solve(verbose=False)
