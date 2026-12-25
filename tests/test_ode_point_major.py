"""Point-major banded LSODA and reaction compilation regressions."""
import copy
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from porousmedialab import ExpressionError, desolver
from porousmedialab.batch import Batch
from porousmedialab.column import Column


def _column(N=5, tend=0.2, dt=0.1, ode_method='scipy'):
    return Column(length=(N - 1) * 0.5, dx=0.5, tend=tend, dt=dt, ode_method=ode_method)


def _immobile(col, name, init_conc, **kwargs):
    col.add_species(theta=1, name=name, D=0, init_conc=init_conc, bc_top_value=0,
                    bc_top_type='flux', bc_bot_value=0, bc_bot_type='flux',
                    int_transport=False, **kwargs)


def _exec(source):
    scope = desolver.expression_namespace()
    exec(source, scope)
    return scope['f_vectorized']


def _chain(N=41, k2=1e4, tend=0.1, dt=0.01):
    """A -> B -> C with depth-varying k1; stiff for large k2."""
    col = _column(N, tend=tend, dt=dt)
    for name, c0 in (('A', 1.0), ('B', 0.0), ('C', 0.0)):
        _immobile(col, name, c0)
    col.constants['k1'] = np.linspace(1.0, 5.0, col.N)
    col.constants['k2'] = k2
    col.rates['r1'] = 'k1 * A'
    col.rates['r2'] = 'k2 * B'
    col.dcdt.update(A='-r1', B='r1 - r2', C='r2')
    return col


class _IntegratorSpy:
    """Record the band, state size and RHS evaluations of each reaction step."""

    def __init__(self, monkeypatch):
        self.calls, self.nfev = [], 0
        self._integrate = desolver.ode_integrate_vectorized
        monkeypatch.setattr(desolver, 'ode_integrate_vectorized', self)

    def __call__(self, fun, y0, timestep, **kwargs):
        self.calls.append((len(y0), kwargs.get('lband'), kwargs.get('uband')))

        def counted(t, y):
            self.nfev += 1
            return fun(t, y)
        return self._integrate(counted, y0, timestep, **kwargs)


def test_point_layout_stores_species_of_one_point_together():
    source = desolver.create_vectorized_ode_function(
        {'A': {}, 'B': {}}, {}, {'k': 2.0}, {'R': 'k * A'}, {'A': '-R', 'B': 'R + B'},
        N=3, layout='point')
    y = np.array([1.0, 10.0, 2.0, 20.0, 3.0, 30.0])  # index p * S + s
    expected = np.array([-2.0, 12.0, -4.0, 24.0, -6.0, 36.0])
    assert_array_equal(_exec(source)(0.0, y), expected)


def test_unknown_layout_is_rejected():
    with pytest.raises(ValueError, match="layout must be 'species' or 'point'"):
        desolver.create_vectorized_ode_function(
            {'A': {}}, {}, {}, {}, {'A': '0'}, N=2, layout='points')


def test_banded_jacobian_matches_dense_on_block_coupled_system():
    """Banded and dense LSODA agree on a stiff system with 3 x 3 blocks."""
    S, N = 3, 30
    source = desolver.create_vectorized_ode_function(
        {'A': {}, 'B': {}, 'C': {}}, {}, {'k1': 0.04, 'k2': 3e7, 'k3': 1e4},
        {'r1': 'k1 * A', 'r2': 'k2 * B * B', 'r3': 'k3 * B * C'},
        {'A': '-r1 + r3', 'B': 'r1 - r2 - r3', 'C': 'r2'}, N=N, layout='point')
    f = _exec(source)
    counts = []

    def counted(t, y):
        counts[-1] += 1
        return f(t, y)
    y0 = np.column_stack([np.linspace(0.5, 1.0, N), np.zeros(N), np.zeros(N)]).ravel()
    results = []
    for band in (None, S - 1):
        counts.append(0)
        results.append(desolver.ode_integrate_vectorized(counted, y0, 10.0, lband=band, uband=band))
    assert_allclose(results[1], results[0], rtol=1e-9, atol=1e-15)
    assert counts[1] * 5 < counts[0]


def test_rk45_integrates_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        result = desolver.ode_integrate_vectorized(
            lambda t, y: -y, np.ones(3), 1.0, method='RK45')
    assert_allclose(result, np.exp(-1.0), rtol=1e-3)


def test_banded_finite_difference_jacobian_equals_dense():
    """Grouped finite differences recover the generated RHS's dense Jacobian."""
    N, S = 5, 3
    f = _exec(desolver.create_vectorized_ode_function(
        {'A': {}, 'B': {}, 'C': {}}, {}, {'k1': 2.0, 'k2': 3.0},
        {'r1': 'k1 * A * B', 'r2': 'k2 * B * C'},
        {'A': '-r1', 'B': 'r1 - r2', 'C': 'r2'}, N=N, layout='point'))
    n, eps = N * S, 1e-7
    y = np.random.default_rng(59).uniform(0.2, 2.0, size=n)
    f0 = f(0.0, y)
    dense = np.column_stack([(f(0.0, y + eps * np.eye(n)[j]) - f0) / eps for j in range(n)])
    band, banded = S - 1, np.zeros((n, n))
    for group in range(2 * band + 1):
        columns = range(group, n, 2 * band + 1)
        perturbed = y.copy()
        perturbed[list(columns)] += eps
        df = (f(0.0, perturbed) - f0) / eps
        for j in columns:
            rows = slice(max(0, j - band), min(n, j + band + 1))
            banded[rows, j] = df[rows]
    assert_array_equal(banded, dense)


def test_rates_stay_signed_without_the_non_negative_clamp():
    """Negative reaction rates are preserved when clamping is disabled."""
    f = _exec(desolver.create_vectorized_ode_function(
        {'A': {}, 'B': {}}, {}, {'k': 1.0}, {'r': 'k * (A - B)'}, {'A': '-r', 'B': 'r'},
        N=2, non_negative_rates=False, layout='point'))
    assert_array_equal(f(0.0, np.array([1.0, 3.0, 5.0, 2.0])), [2.0, -2.0, -3.0, 3.0])


def test_transported_acid_base_column_matches_the_sequential_solver(monkeypatch):
    """Transported species and the immobile pH species share one banded state."""
    def build(method):
        col = Column(length=1.0, dx=0.1, tend=0.05, dt=0.01, ode_method=method)
        for name, top in (('HA', 1e-3), ('Am', 0.0), ('X', 1.0)):
            col.add_species(theta=0.8, name=name, D=0.2, init_conc=top / 2, bc_top_value=top,
                            bc_top_type='dirichlet', bc_bot_value=0, bc_bot_type='flux')
        col.add_acid(species=['HA', 'Am'], pKa=[4.75])
        col.constants['k'] = 5.0
        col.rates['r'] = 'k * X * HA'
        col.dcdt.update(HA='r', Am='0', X='-r')
        return col
    spy = _IntegratorSpy(monkeypatch)
    banded = build('scipy')
    banded.solve(verbose=False)
    assert list(banded.species) == ['HA', 'Am', 'X', 'pH']
    assert spy.calls == [(44, 3, 3)] * 5
    sequential = build('scipy_sequential')
    sequential.solve(verbose=False)
    for name in banded.species:
        assert_allclose(banded.species[name]['concentration'],
                        sequential.species[name]['concentration'], rtol=1e-3, atol=1e-6)


def test_single_point_models_keep_the_dense_jacobian(monkeypatch):
    """N == 1 (Batch with TIME, one-point Column) keeps the dense path."""
    spy = _IntegratorSpy(monkeypatch)
    batch = Batch(tend=0.2, dt=0.1)
    batch.add_species('A', 1.0)
    batch.dcdt['A'] = '-TIME * A'
    batch.solve(verbose=False)
    col = Column(length=0, dx=0.1, tend=0.1, dt=0.1)
    _immobile(col, 'A', 1.0)
    col.dcdt['A'] = '-A'
    col.solve(verbose=False)
    acid = Batch(tend=0.1, dt=0.1)
    acid.add_species('HA', 1e-3)
    acid.add_species('Am', 0.0)
    acid.add_acid(species=['HA', 'Am'], pKa=[4.75])
    acid.solve(verbose=False)
    # Batch: A + TIME (2 steps); Column: A (1 step); Batch: HA + Am + pH + TIME (1 step).
    assert spy.calls == [(2, None, None)] * 2 + [(1, None, None), (4, None, None)]
    assert_allclose(batch.species['A']['concentration'][0], np.exp(-batch.time ** 2 / 2), rtol=1e-3)


def test_single_species_column_evaluates_one_column_group(monkeypatch):
    counts = []
    for num_points in (11, 101):
        with monkeypatch.context() as patch:
            spy = _IntegratorSpy(patch)
            col = _column(N=num_points, tend=0.05, dt=0.01)
            _immobile(col, 'A', np.linspace(1.0, 2.0, num_points))
            col.constants['k'] = 1e4
            col.dcdt['A'] = '-k * (A - 0.5)'
            col.solve(verbose=False)
        assert spy.calls == [(num_points, 0, 0)] * 5
        assert_allclose(col.species['A']['concentration'][:, -1], 0.5, rtol=1e-3)
        counts.append(spy.nfev)
    assert counts[1] < 2 * counts[0]


def test_point_major_state_keeps_per_point_values():
    """depth constants, ordered functions, constant rates and signed species."""
    col = _column(N=6, tend=0.5, dt=0.1)
    _immobile(col, 'A', np.linspace(1.0, 2.0, 6))
    _immobile(col, 'B', 0.0)
    _immobile(col, 'Z', np.arange(1.0, 7.0))
    _immobile(col, 'Temperature', 0.2)
    col.constants.update(k=np.linspace(0.5, 3.0, 6), half=np.array([0.5]), source=2.0)
    col.functions['double_rate'] = 'rate / half'  # declared before its dependency
    col.functions['rate'] = 'k * half'
    col.rates['decay'] = 'double_rate * A'
    col.rates['production'] = 'source'
    col.dcdt.update(A='-decay', B='production', Z='0', Temperature='-1')
    col.solve(verbose=False)
    t = col.time[None, :]
    assert_allclose(col.species['A']['concentration'],
                    np.linspace(1.0, 2.0, 6)[:, None] * np.exp(-col.constants['k'][:, None] * t),
                    rtol=5e-3)  # measured max 2.44e-3 after 5 steps
    assert_allclose(col.species['B']['concentration'], np.broadcast_to(2.0 * t, (6, 6)), rtol=1e-9)
    assert_array_equal(col.species['Z']['concentration'], np.repeat(np.arange(1.0, 7.0)[:, None], 6, 1))
    assert_allclose(col.species['Temperature']['concentration'][:, -1], -0.3, rtol=1e-9)


def test_dynamic_functions_hold_only_the_active_method():
    col = _chain(N=5, tend=0.02)
    col.solve(verbose=False)
    assert set(col.dynamic_functions) == {'dydt_vectorized', 'dydt_vectorized_str', 'stored_floors'}
    col.ode_method = 'scipy_sequential'
    col.solve(verbose=False)
    assert set(col.dynamic_functions) == {'dydt', 'dydt_str', 'solver', 'depth_constants', 'stored_floors'}
    col.ode_method = 'rk4'
    col.solve(verbose=False)
    assert not col.dynamic_functions


def test_method_switch_from_an_explicit_solver_compiles_on_demand():
    col = _chain(N=5, k2=10.0, tend=0.03, dt=0.01)
    col.ode_method = 'rk4'
    col.integrate_one_timestep(1)
    assert not col.dynamic_functions
    col.ode_method = 'scipy'
    col.integrate_one_timestep(2)
    assert set(col.dynamic_functions) == {'dydt_vectorized', 'dydt_vectorized_str', 'stored_floors'}
    col.ode_method = 'scipy_sequential'
    col.integrate_one_timestep(3)
    assert {'dydt', 'solver', 'depth_constants'} <= set(col.dynamic_functions)
    reference = _chain(N=5, k2=10.0, tend=0.03, dt=0.01)
    reference.solve(verbose=False)
    assert_allclose(col.species['C']['concentration'], reference.species['C']['concentration'],
                    rtol=1e-3, atol=1e-6)


def test_rate_reconstruction_survives_the_next_solve():
    """reconstruct_rates entries are not ODE entries and a rerun is bitwise equal."""
    col = _chain(N=5, tend=0.02)
    col.solve(verbose=False)
    col.reconstruct_rates()
    first = col.species['C']['concentration'].copy()
    rates = col.estimated_rates['r2'].copy()
    col.solve(verbose=False)
    assert 'rates_vectorized' in col.dynamic_functions
    col.reconstruct_rates()
    assert_array_equal(col.species['C']['concentration'], first)
    assert_array_equal(col.estimated_rates['r2'], rates)


@pytest.mark.parametrize('method', ['scipy', 'batched_stiff'])
def test_repeated_solve_and_deepcopy_are_bit_identical(method):
    """no solver history survives between solve() calls or copies."""
    col = _chain()
    col.ode_method = method
    col.solve(verbose=False)
    first = col.species['B']['concentration'].copy()
    clone = copy.deepcopy(col)
    clone.constants['k2'] = 1e3
    clone.solve(verbose=False)
    col.solve(verbose=False)
    assert_array_equal(col.species['B']['concentration'], first)
    assert not np.allclose(clone.species['B']['concentration'], first)


def test_step_result_does_not_depend_on_previous_steps():
    """each reaction step restarts LSODA from the stored state."""
    col = _chain(tend=0.02, dt=0.01)
    col.solve(verbose=False)
    restart = _chain(tend=0.01, dt=0.01)
    for name in ('A', 'B', 'C'):
        restart.species[name]['concentration'][:, 0] = col.species[name]['concentration'][:, 1]
    restart.solve(verbose=False)
    for name in ('A', 'B', 'C'):
        assert_array_equal(restart.species[name]['concentration'][:, 1],
                           col.species[name]['concentration'][:, 2])


def test_reaction_step_reads_dt_at_call_time():
    """a step taken with a halved dt equals a model built with that dt."""
    col = _chain(tend=0.02, dt=0.01)
    col.integrate_one_timestep(1)
    col.dt = 0.005
    col.integrate_one_timestep(2)
    half = _chain(tend=0.01, dt=0.01)
    half.dt = 0.005
    for name in ('A', 'B', 'C'):
        half.species[name]['concentration'][:, 0] = col.species[name]['concentration'][:, 1]
        half.profiles[name] = half.species[name]['concentration'][:, 0]
    half.integrate_one_timestep(1)
    for name in ('A', 'B', 'C'):
        assert_array_equal(col.species[name]['concentration'][:, 2],
                           half.species[name]['concentration'][:, 1])


def test_model_change_after_solve_is_compiled(monkeypatch):
    """Species, rates and constants added after a run reach the next run and its band."""
    col = _chain(N=5, tend=0.02)
    col.solve(verbose=False)
    _immobile(col, 'D', 0.0)
    col.rates['r3'] = 'k3 * C'
    col.constants['k3'] = 1.0
    col.dcdt['C'] = 'r2 - r3'
    col.dcdt['D'] = 'r3'
    spy = _IntegratorSpy(monkeypatch)
    col.solve(verbose=False)
    assert col.species['D']['concentration'][:, -1].min() > 1e-6
    assert spy.calls == [(20, 3, 3), (20, 3, 3)]


def test_failed_step_keeps_history_and_the_next_solve_succeeds(monkeypatch):
    """ODESolverError leaves the pre-reaction concentrations intact."""
    col = _chain(N=5, tend=0.02)
    # Transport carries the initial concentrations of immobile species into step 1.
    before = {name: species['concentration'][:, 0].copy()
              for name, species in col.species.items()}

    def fail(*args, **kwargs):
        raise desolver.ODESolverError('forced failure')

    monkeypatch.setattr(desolver, 'ode_integrate_vectorized', fail)
    with pytest.raises(desolver.ODESolverError, match='forced failure'):
        col.solve(verbose=False)
    assert set(before) == {'A', 'B', 'C'}
    for name, column in before.items():
        assert_array_equal(col.species[name]['concentration'][:, 1], column)
    monkeypatch.undo()
    col.solve(verbose=False)
    fresh = _chain(N=5, tend=0.02)
    fresh.solve(verbose=False)
    assert_array_equal(col.species['C']['concentration'], fresh.species['C']['concentration'])


def test_expression_error_propagates():
    """an exception raised by a user expression is not wrapped."""
    col = _chain(N=5, tend=0.02)
    col.rates['r2'] = 'k2 * B * len(1)'
    with pytest.raises(TypeError, match='len'):
        col.solve(verbose=False)


def test_unknown_name_is_reported_before_integration():
    col = _chain(N=5, tend=0.02)
    col.rates['r2'] = 'k2 * B * missing_name'
    with pytest.raises(ExpressionError, match="rates\\['r2'\\].*'missing_name'"):
        col.solve(verbose=False)
    assert not col.C.concentration[:, 1:].any()


def test_stiff_column_rhs_evaluations_do_not_grow_with_the_grid(monkeypatch):
    """The banded Jacobian costs 2*S - 1 RHS evaluations, not N*S.

    Measured: 1251 evaluations at N=101 and 1253 at N=11 with the band;
    15555 and 2517 on the dense path.
    """
    counts = []
    for num_points in (11, 101):
        spy = _IntegratorSpy(monkeypatch)
        _chain(N=num_points, tend=0.2, dt=0.01).solve(verbose=False)
        monkeypatch.undo()
        counts.append(spy.nfev)
    assert counts[1] < 2 * counts[0]
