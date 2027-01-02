"""ODE tolerances, SciPy method selection and signed reaction rates."""
import copy
from fractions import Fraction
import pickle
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import Radau

from porousmedialab import desolver
from porousmedialab.batch import Batch
from porousmedialab.calibrator import Calibrator
from porousmedialab.column import Column
from porousmedialab.saver import load_dict_from_hdf5

ENGINES = ('scipy', 'scipy_sequential', 'rk4', 'butcher5')
METHODS = ('LSODA', 'BDF', 'Radau', 'RK45', 'RK23', 'DOP853')
TIGHT = dict(rtol=1e-8, atol=1e-10)
MATCH_SEQUENTIAL = "supports scipy_method='LSODA' only"


def _immobile(col, name, init_conc):
    col.add_species(theta=1, name=name, D=0, init_conc=init_conc, bc_top_value=0,
                    bc_top_type='flux', bc_bot_value=0, bc_bot_type='flux',
                    int_transport=False)


def _model(kind, **options):
    """A Batch, or an immobile six-point Column that uses the banded path."""
    if kind == 'batch':
        return Batch(tend=1, dt=0.1, **options)
    return Column(length=2.5, dx=0.5, tend=1, dt=0.1, **options)


def _add(model, name, init_conc):
    if isinstance(model, Batch):
        model.add_species(name, init_conc)
    else:
        _immobile(model, name, init_conc)


def _relaxing(kind='batch', **options):
    """Relax C from 2 to 1 with unit rate constant and conserved total C + M = 2."""
    model = _model(kind, **options)
    _add(model, 'C', 2.0)
    _add(model, 'M', 0.0)
    model.constants.update(k=1.0, Ceq=1.0)
    model.rates['R'] = 'k*(Ceq - C)'
    model.dcdt.update(C='R', M='-R')
    return model


def _trace(kind, **options):
    """First-order decay of a 1e-9 M species next to a 1e-3 M species."""
    model = _model(kind, **options)
    _add(model, 'A', 1e-9)
    _add(model, 'B', 1e-3)
    model.constants['k'] = 1.0
    model.rates['R'] = 'k*A'
    model.rates['Q'] = 'k*B'
    model.dcdt.update(A='-R', B='-Q')
    return model


def _cosine_column(engine, splitting, k, **options):
    """Diffusing cosine profile around Ceq with zero-flux boundaries."""
    x = np.linspace(0, 1, 21)
    col = Column(length=1.0, dx=0.05, tend=0.5, dt=0.01, ode_method=engine,
                 splitting=splitting, non_negative_rates=False, **options)
    col.add_species(theta=1.0, name='C', D=0.05, init_conc=1.5 + 0.5 * np.cos(np.pi * x),
                    bc_top_value=0.0, bc_top_type='flux', bc_bot_value=0.0,
                    bc_bot_type='flux')
    col.constants.update(k=k, Ceq=1.5)
    col.rates['R'] = 'k*(Ceq - C)'
    col.dcdt['C'] = 'R'
    col.solve(verbose=False)
    return col


def _stiff_column(num_points=30, **options):
    """A -> B -> C with a depth-dependent fast first step."""
    col = Column(length=(num_points - 1) * 0.5, dx=0.5, tend=0.2, dt=0.1, **options)
    for name, init_conc in (('A', 1.0), ('B', 0.0), ('P', 0.0)):
        _immobile(col, name, init_conc)
    col.constants['k1'] = np.linspace(10.0, 1e4, num_points)
    col.constants['k2'] = 1.0
    col.rates['R1'] = 'k1*A'
    col.rates['R2'] = 'k2*B'
    col.dcdt.update(A='-R1', B='R1 - R2', P='R2')
    return col


class _IntegratorSpy:
    """Record the keywords and count the RHS evaluations of each reaction step."""

    def __init__(self, monkeypatch):
        self.calls, self.nfev = [], 0
        self._integrate = desolver.ode_integrate_vectorized
        monkeypatch.setattr(desolver, 'ode_integrate_vectorized', self)

    def __call__(self, fun, y0, timestep, **kwargs):
        self.calls.append(kwargs)

        def counted(t, y):
            self.nfev += 1
            return fun(t, y)
        return self._integrate(counted, y0, timestep, **kwargs)


# --- tolerances -----------------------------------------------------------

@pytest.mark.parametrize('kind', ['batch', 'column'])
@pytest.mark.parametrize('engine', ['scipy', 'scipy_sequential'])
def test_trace_species_decay_meets_tight_tolerances(engine, kind):
    model = _trace(kind, ode_method=engine, rtol=1e-6, atol=1e-18)
    model.solve(verbose=False)
    decay = np.exp(-model.time)
    assert_allclose(model.species['A']['concentration'], 1e-9 * decay * np.ones((model.N, 1)),
                    rtol=1e-4)
    assert_allclose(model.species['B']['concentration'], 1e-3 * decay * np.ones((model.N, 1)),
                    rtol=1e-4)


@pytest.mark.parametrize('engine', ['scipy', 'scipy_sequential'])
def test_tight_atol_resolves_a_lone_trace_species(engine):
    def error(**options):
        batch = Batch(tend=1, dt=0.1, ode_method=engine, **options)
        batch.add_species('A', 1e-9)
        batch.constants['k'] = 1.0
        batch.rates['R'] = 'k*A'
        batch.dcdt['A'] = '-R'
        batch.solve(verbose=False)
        exact = 1e-9 * np.exp(-batch.time)
        return np.max(np.abs(batch.species['A']['concentration'][0] / exact - 1))

    tight_error = error(rtol=1e-6, atol=1e-18)
    assert tight_error < 1e-4
    assert tight_error < error() / 100


# --- signed rates ---------------------------------------------------------

@pytest.mark.parametrize('engine', ENGINES)
def test_default_clamp_freezes_a_reversible_rate(engine):
    batch = _relaxing(ode_method=engine)
    batch.solve(verbose=False)
    batch.reconstruct_rates()
    assert_array_equal(batch.species['C']['concentration'], 2.0)
    assert_array_equal(batch.estimated_rates['R'], 0.0)


@pytest.mark.parametrize('engine', ENGINES)
def test_batch_relaxes_with_signed_rates(engine):
    batch = _relaxing(ode_method=engine, non_negative_rates=False, **TIGHT)
    batch.solve(verbose=False)
    decay = np.exp(-batch.time)
    concentration = batch.species['C']['concentration'][0]
    assert_allclose(concentration, 1 + decay, rtol=2e-6)
    assert_allclose(concentration + batch.species['M']['concentration'][0], 2.0,
                    rtol=0, atol=1e-12)
    batch.reconstruct_rates()
    assert_allclose(batch.estimated_rates['R'][0], -decay, atol=2e-6)
    assert_allclose(batch.species['C']['rates'][0], np.diff(1 + decay) / batch.dt, atol=5e-6)


@pytest.mark.parametrize('engine', ENGINES)
def test_batch_conserves_mass_with_a_smooth_dissolution_limiter(engine):
    batch = Batch(tend=3, dt=0.1, ode_method=engine, non_negative_rates=False, **TIGHT)
    batch.add_species('C', 0.5)
    batch.add_species('M', 0.1)
    batch.constants.update(k=1.0, Ceq=1.0)
    batch.rates['R'] = 'where(C < Ceq, k*(C - Ceq)*M, k*(C - Ceq))'
    batch.dcdt.update(C='-R', M='R')
    batch.solve(verbose=False)
    dissolved = batch.species['C']['concentration'][0]
    mineral = batch.species['M']['concentration'][0]
    assert_allclose(dissolved + mineral, 0.6, rtol=0, atol=1e-12)
    assert 0 < mineral[-1] < 0.03


@pytest.mark.parametrize('splitting', ['lie', 'strang'])
@pytest.mark.parametrize('engine', ENGINES)
def test_column_relaxes_with_both_rate_signs(engine, splitting):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        control = _cosine_column(engine, splitting, 0.0, **TIGHT)
        col = _cosine_column(engine, splitting, 1.0, **TIGHT)
    if engine in ('rk4', 'butcher5'):
        # Rates stored during the run keep their sign at both ends.
        assert col.estimated_rates['R'][0, 0] < -0.4 and col.estimated_rates['R'][-1, 0] > 0.4
        assert col.species['C']['rates'][0, 1] < -0.4 and col.species['C']['rates'][-1, 1] > 0.4
    # The reaction commutes with zero-flux transport, so the transport-only
    # run predicts the reacting run exactly.
    concentration = col.species['C']['concentration']
    predicted = 1.5 + np.exp(-col.time) * (control.species['C']['concentration'] - 1.5)
    assert_allclose(concentration, predicted, rtol=0, atol=2e-6)
    col.reconstruct_rates()
    rate = col.estimated_rates['R']
    assert_allclose(rate, 1.5 - concentration, rtol=0, atol=1e-12)
    assert rate.min() < -0.4 and rate.max() > 0.4


@pytest.mark.parametrize('splitting', ['lie', 'strang'])
@pytest.mark.parametrize('engine', ENGINES)
@pytest.mark.parametrize('expression', ['({x})*(({x}) > 0)', 'where({x} > 0, {x}, 0)'])
def test_expression_clamp_matches_the_default_clamp(engine, splitting, expression):
    def run(rate, **options):
        col = Column(length=2.5, dx=0.5, tend=1, dt=0.1, ode_method=engine,
                     splitting=splitting, **options)
        col.add_species(theta=0.8, name='C', D=0.02, init_conc=np.linspace(0.5, 2, 6),
                        bc_top_value=0, bc_top_type='flux', bc_bot_value=0,
                        bc_bot_type='flux')
        _immobile(col, 'M', 1.0)
        col.constants.update(k=1.0, Ceq=1.0)
        col.rates['R'] = rate
        col.dcdt.update(C='-R', M='R')
        col.solve(verbose=False)
        col.reconstruct_rates()
        return col

    rate = 'k*(C - Ceq)'
    default = run(rate)
    explicit = run(expression.format(x=rate), non_negative_rates=False)
    for name in ('C', 'M'):
        assert_allclose(explicit.species[name]['concentration'],
                        default.species[name]['concentration'], rtol=0, atol=1e-15)
    assert_allclose(explicit.estimated_rates['R'], default.estimated_rates['R'],
                    rtol=0, atol=1e-15)
    assert default.estimated_rates['R'].max() > 0.5


# --- SciPy methods --------------------------------------------------------

@pytest.mark.parametrize('kind', ['batch', 'column'])
@pytest.mark.parametrize('method', METHODS)
def test_scipy_methods_reach_the_analytic_solution(method, kind):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        model = _relaxing(kind, scipy_method=method, non_negative_rates=False, **TIGHT)
        model.solve(verbose=False)
        model.reconstruct_rates()
    decay = np.exp(-model.time) * np.ones((model.N, 1))
    assert_allclose(model.species['C']['concentration'], 1 + decay, rtol=1e-6)
    assert_allclose(model.estimated_rates['R'], -decay, atol=1e-6)


@pytest.mark.parametrize('method, keys', [
    ('LSODA', {'lband', 'uband'}), ('BDF', {'jac_sparsity'}), ('Radau', {'jac_sparsity'}),
    ('RK45', set()), ('RK23', set()), ('DOP853', set()),
])
def test_column_passes_the_jacobian_structure_of_the_method(monkeypatch, method, keys):
    spy = _IntegratorSpy(monkeypatch)
    col = _stiff_column(num_points=4, scipy_method=method, rtol=1e-5, atol=1e-9)
    col.constants['k1'] = np.linspace(1.0, 4.0, 4)
    col.integrate_one_timestep(1)
    call = spy.calls[0]
    assert set(call) == {'method', 'rtol', 'atol', 'max_step'} | keys
    assert call['max_step'] == np.inf
    assert (call['method'], call['rtol'], call['atol']) == (method, 1e-5, 1e-9)
    if method == 'LSODA':
        assert (call['lband'], call['uband']) == (2, 2)
    if keys == {'jac_sparsity'}:
        block = np.ones((3, 3))
        assert_array_equal(call['jac_sparsity'].toarray(), np.kron(np.eye(4), block))


@pytest.mark.parametrize('method', ['BDF', 'Radau'])
def test_block_sparsity_matches_the_dense_jacobian(monkeypatch, method):
    def run(sparse):
        with monkeypatch.context() as patch:
            if not sparse:
                patch.setattr(desolver, '_pointwise_jac_sparsity', lambda *shape: None)
            spy = _IntegratorSpy(patch)
            col = _stiff_column(num_points=100, scipy_method=method, rtol=1e-8, atol=1e-12)
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                col.solve(verbose=False)
        state = np.stack([col.species[name]['concentration'] for name in 'ABP'])
        return state, spy.nfev

    sparse, sparse_nfev = run(True)
    dense, dense_nfev = run(False)
    assert_allclose(sparse, dense, rtol=1e-6, atol=1e-10)
    # A dense Jacobian costs N*S evaluations, the block pattern S.
    assert dense_nfev - sparse_nfev > 100 * 3 - 3
    time = np.array([0.0, 0.1, 0.2])
    k1 = np.linspace(10.0, 1e4, 100)[:, None]
    assert_allclose(sparse[0], np.exp(-k1 * time), rtol=1e-4, atol=1e-9)
    assert_allclose(sparse.sum(axis=0), 1.0, rtol=1e-10)


@pytest.mark.parametrize('method', ['BDF', 'Radau'])
def test_single_species_column_uses_a_diagonal_pattern(monkeypatch, method):
    spy = _IntegratorSpy(monkeypatch)
    col = Column(length=5, dx=0.5, tend=0.2, dt=0.1, scipy_method=method, **TIGHT)
    _immobile(col, 'A', 1.0)
    col.constants['k'] = np.linspace(1.0, 100.0, 11)
    col.rates['R'] = 'k*A'
    col.dcdt['A'] = '-R'
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        col.solve(verbose=False)
    assert_array_equal(spy.calls[0]['jac_sparsity'].toarray(), np.eye(11))
    assert_allclose(col.species['A']['concentration'][:, -1],
                    np.exp(-0.2 * np.linspace(1.0, 100.0, 11)), rtol=1e-6, atol=1e-8)


def test_batch_passes_no_jacobian_structure(monkeypatch):
    spy = _IntegratorSpy(monkeypatch)
    batch = _relaxing(scipy_method='BDF')
    batch.integrate_one_timestep(1)
    call = spy.calls[0]
    assert 'lband' not in call
    assert 'uband' not in call
    assert 'jac_sparsity' not in call


@pytest.mark.parametrize('engine', ['rk4', 'butcher5'])
def test_explicit_engines_ignore_the_scipy_settings(engine):
    plain = _relaxing(ode_method=engine, non_negative_rates=False)
    tuned = _relaxing(ode_method=engine, non_negative_rates=False, rtol=1e-10, atol=1e-14,
                      scipy_method='BDF')
    plain.solve(verbose=False)
    tuned.solve(verbose=False)
    assert_array_equal(tuned.species['C']['concentration'],
                       plain.species['C']['concentration'])


# --- validation and error timing -----------------------------------------

@pytest.mark.parametrize('name', ['rtol', 'atol'])
@pytest.mark.parametrize('value', [0, -1e-3, np.nan, np.inf, True, '1e-3', None, [1e-3],
                                   {'A': 1e-9}, np.array([1e-9, 1e-6]),
                                   np.timedelta64(1, 'ns'), 10**400])
def test_invalid_tolerances_raise(name, value):
    with pytest.raises(ValueError, match=f'{name} must be a positive finite number'):
        Batch(tend=1, dt=0.1, **{name: value})
    batch = Batch(tend=1, dt=0.1)
    with pytest.raises(ValueError, match=f'{name} must be a positive finite number'):
        setattr(batch, name, value)
    assert getattr(batch, name) == {'rtol': 1e-3, 'atol': 1e-6}[name]


@pytest.mark.parametrize('value', ['lsoda', 'rk4', 'vode', None, 1, Radau])
def test_invalid_scipy_method_raises(value):
    with pytest.raises(ValueError, match='scipy_method must be one of'):
        Column(length=1, dx=0.5, tend=1, dt=0.1, scipy_method=value)
    col = Column(length=1, dx=0.5, tend=1, dt=0.1)
    with pytest.raises(ValueError, match='scipy_method must be one of'):
        col.scipy_method = value
    assert col.scipy_method == 'LSODA'


@pytest.mark.parametrize('value', [0, 1, 'yes', None])
def test_invalid_non_negative_rates_raises(value):
    with pytest.raises(ValueError, match='non_negative_rates must be True or False'):
        Batch(tend=1, dt=0.1, non_negative_rates=value)
    batch = Batch(tend=1, dt=0.1)
    with pytest.raises(ValueError, match='non_negative_rates must be True or False'):
        batch.non_negative_rates = value
    assert batch.non_negative_rates is True


def test_defaults_and_real_scalars():
    col = Column(length=1, dx=0.5, tend=1, dt=0.1)
    assert (col.rtol, col.atol, col.scipy_method, col.non_negative_rates) == (
        1e-3, 1e-6, 'LSODA', True)
    col.rtol, col.atol = np.float64(1e-7), np.float32(1e-9)
    assert type(col.rtol) is float and type(col.atol) is float
    col.rtol = Fraction(1, 10**6)
    assert col.rtol == 1e-6
    col.non_negative_rates = np.bool_(False)
    assert col.non_negative_rates is False


@pytest.mark.parametrize('method', ['BDF', 'RK45'])
def test_sequential_engine_rejects_other_methods_in_the_constructor(method):
    with pytest.raises(ValueError, match=MATCH_SEQUENTIAL):
        Batch(tend=1, dt=0.1, ode_method='scipy_sequential', scipy_method=method)
    with pytest.raises(ValueError, match=MATCH_SEQUENTIAL):
        Column(length=1, dx=0.5, tend=1, dt=0.1, ode_method='scipy_sequential',
               scipy_method=method)


@pytest.mark.parametrize('order', ['method_last', 'engine_last'])
def test_sequential_engine_rejects_other_methods_at_the_first_step(order):
    if order == 'method_last':
        batch = _relaxing(ode_method='scipy_sequential')
        batch.scipy_method = 'BDF'
    else:
        batch = _relaxing(scipy_method='BDF')
        batch.ode_method = 'scipy_sequential'
    with pytest.raises(ValueError, match=MATCH_SEQUENTIAL):
        batch.solve(verbose=False)
    assert_array_equal(batch.species['C']['concentration'][0, 1:], 0.0)
    batch.ode_method = 'scipy'
    batch.solve(verbose=False)
    assert batch.species['C']['concentration'][0, -1] == 2.0


def test_sequential_engine_rejects_a_method_changed_between_steps():
    batch = _relaxing(ode_method='scipy_sequential', non_negative_rates=False)
    batch.integrate_one_timestep(1)
    batch.scipy_method = 'Radau'
    with pytest.raises(ValueError, match=MATCH_SEQUENTIAL):
        batch.integrate_one_timestep(2)
    batch.scipy_method = 'LSODA'
    batch.integrate_one_timestep(2)
    assert batch.species['C']['concentration'][0, 2] < batch.species['C']['concentration'][0, 1]


@pytest.mark.parametrize('splitting', ['lie', 'strang'])
def test_column_rejects_a_switch_to_sequential_with_bdf(splitting):
    col = _relaxing('column', splitting=splitting, scipy_method='BDF',
                    non_negative_rates=False)
    col.integrate_one_timestep(1)
    concentration = col.species['C']['concentration']
    previous = concentration[:, 1].copy()
    untouched = concentration[:, 2].copy()

    col.ode_method = 'scipy_sequential'
    with pytest.raises(ValueError, match=MATCH_SEQUENTIAL):
        col.integrate_one_timestep(2)

    # The immobile species is carried forward only when transport runs first.
    assert_array_equal(concentration[:, 2], previous if splitting == 'lie' else untouched)
    assert_array_equal(concentration[:, 1], previous)


# --- lifecycle ------------------------------------------------------------

@pytest.mark.parametrize('engine', ENGINES)
def test_flag_change_between_steps_takes_effect(engine):
    batch = _relaxing(ode_method=engine, **TIGHT)
    for step in range(1, 6):
        batch.integrate_one_timestep(step)
    batch.non_negative_rates = False
    for step in range(6, 11):
        batch.integrate_one_timestep(step)
    concentration = batch.species['C']['concentration'][0]
    assert_array_equal(concentration[:6], 2.0)
    assert_allclose(concentration[-1], 1 + np.exp(-0.5), rtol=2e-6)


@pytest.mark.parametrize('engine', ['scipy', 'scipy_sequential'])
def test_tolerance_change_between_steps_equals_a_restart(engine):
    def chain(**options):
        col = _stiff_column(num_points=6, ode_method=engine, **options)
        col.constants['k1'] = np.linspace(1.0, 50.0, 6)
        return col

    changed, unchanged = chain(), chain()
    for col in (changed, unchanged):
        col.integrate_one_timestep(1)
    changed.rtol, changed.atol = 1e-9, 1e-14
    changed.integrate_one_timestep(2)
    unchanged.integrate_one_timestep(2)

    restarted = chain(rtol=1e-9, atol=1e-14)
    for name in 'ABP':
        restarted.species[name]['init_conc'] = changed.species[name]['concentration'][:, 1]
        restarted.species[name]['concentration'][:, 0] = changed.species[name]['concentration'][:, 1]
        restarted.profiles[name] = restarted.species[name]['concentration'][:, 0]
    restarted.integrate_one_timestep(1)
    for name in 'ABP':
        assert_array_equal(changed.species[name]['concentration'][:, 2],
                           restarted.species[name]['concentration'][:, 1])
    assert not np.array_equal(changed.species['B']['concentration'][:, 2],
                              unchanged.species['B']['concentration'][:, 2])


def test_tolerance_change_keeps_the_compiled_function():
    col = _stiff_column(num_points=4)
    col.integrate_one_timestep(1)
    compiled = col.dynamic_functions['dydt_vectorized']
    col.rtol, col.atol, col.scipy_method = 1e-6, 1e-9, 'BDF'
    assert col.dynamic_functions['dydt_vectorized'] is compiled
    col.non_negative_rates = False
    assert not col.dynamic_functions


def test_settings_survive_reset_copy_pickle_and_hdf5(tmp_path):
    options = dict(non_negative_rates=False, scipy_method='Radau', **TIGHT)
    batch = _relaxing(**options)
    restored = pickle.loads(pickle.dumps(batch))
    batch.solve(verbose=False)
    first = batch.species['C']['concentration'].copy()
    batch.reset()
    clone = copy.deepcopy(batch)
    for model in (batch, clone, restored):
        assert {name: getattr(model, name) for name in options} == options
        model.solve(verbose=False)
        assert_array_equal(model.species['C']['concentration'], first)
    path = tmp_path / 'signed.h5'
    batch.save_results_in_hdf5(str(path))
    saved = load_dict_from_hdf5(str(path))
    assert set(saved) == {'time', 'concentrations', 'estimated_rates', 'rates', 'parameters'}
    assert_allclose(saved['estimated_rates']['R'][0], -np.exp(-batch.time), atol=2e-6)


def test_model_stored_before_the_settings_existed_uses_the_defaults():
    batch = _relaxing()
    state = {key: value for key, value in vars(batch).items()
             if key not in ('_rtol', '_atol', '_scipy_method', '_non_negative_rates')}
    restored = Batch.__new__(Batch)
    restored.__dict__.update(state)
    assert (restored.rtol, restored.atol, restored.scipy_method,
            restored.non_negative_rates) == (1e-3, 1e-6, 'LSODA', True)
    restored.solve(verbose=False)
    assert restored.species['C']['concentration'][0, -1] == 2.0


def test_calibrator_keeps_the_settings():
    truth = _relaxing(non_negative_rates=False, **TIGHT)
    truth.constants['k'] = 2.0
    truth.solve(verbose=False)
    batch = _relaxing(non_negative_rates=False, **TIGHT)
    calibrator = Calibrator(batch)
    calibrator.add_parameter('k', 0.5, 5.0)
    calibrator.add_measurement('C', truth.species['C']['concentration'][0], truth.time)
    calibrator.run()
    assert_allclose(batch.constants['k'], 2.0, rtol=1e-3)
    assert (batch.rtol, batch.atol, batch.non_negative_rates) == (1e-8, 1e-10, False)


# --- desolver keywords ----------------------------------------------------

def test_desolver_tolerance_keywords():
    def decay(t, y):
        return -y

    initial = np.array([1e-9, 1.0])
    exact = initial * np.exp(-1.0)
    vectorized = desolver.ode_integrate_vectorized(decay, initial, 1.0, rtol=1e-10, atol=1e-20)
    solver = desolver.create_solver(decay, rtol=1e-10, atol=1e-20)
    sequential = desolver.ode_integrate_scipy(solver, initial, 1.0)
    assert_allclose(vectorized, exact, rtol=1e-8)
    assert_allclose(sequential, exact, rtol=1e-8)


def test_desolver_accepts_a_solver_class_and_a_sparsity_pattern():
    def decay(t, y):
        return -np.array([1.0, 50.0]) * y

    initial = np.array([1.0, 1.0])
    exact = np.exp(-np.array([1.0, 50.0]))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        by_class = desolver.ode_integrate_vectorized(decay, initial, 1.0, method=Radau,
                                                     rtol=1e-8, atol=1e-12)
        sparse = desolver.ode_integrate_vectorized(
            decay, initial, 1.0, method='BDF', rtol=1e-8, atol=1e-12,
            jac_sparsity=desolver._pointwise_jac_sparsity(2, 1))
    assert_allclose(by_class, exact, rtol=1e-6, atol=1e-12)
    assert_allclose(sparse, exact, rtol=1e-5, atol=1e-12)


@pytest.mark.parametrize('solver', ['rk4', 'butcher5'])
def test_desolver_explicit_step_keeps_negative_rates(solver):
    arguments = ({'C': np.array([2.0])}, {'C': 'R'}, {'R': 'k*(Ceq - C)'},
                 {'k': 1.0, 'Ceq': 1.0}, 0.1)
    clamped = desolver.ode_integrate(*arguments, solver=solver)
    signed = desolver.ode_integrate(*arguments, solver=solver, non_negative_rates=False)
    assert clamped[0]['C'][0] == 2.0 and clamped[2]['R'][0] == 0.0
    assert_allclose(signed[0]['C'][0], 1 + np.exp(-0.1), rtol=1e-6)
    assert_allclose(signed[2]['R'][0], (np.exp(-0.1) - 1) / 0.1, rtol=1e-5)
    assert_allclose(signed[2]['R'][0] * 0.1, signed[1]['C'][0], rtol=1e-12)
