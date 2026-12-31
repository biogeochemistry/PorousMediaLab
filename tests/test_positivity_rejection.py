"""Tests for positivity-aware step rejection in batched_stiff ROS3."""

from copy import deepcopy

from collections import OrderedDict
from itertools import product

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from tests.physics_helpers import assert_balance_matches_column_history

from porousmedialab import Batch, Column, Fixed, NegativeConcentrationError, NoFlux, reaction_backend, rosenbrock


BACKENDS = ('numpy', 'compiled')
_COUNTER_FIELDS = (
    'node_attempts',
    'node_accepted',
    'node_rejected',
    'node_positivity_rejected',
    'max_node_attempts',
)


def _require_backend(backend):
    if backend == 'compiled' and not reaction_backend.available():
        pytest.skip('compiled backend unavailable')


def _counters(stats):
    return tuple(getattr(stats, field) for field in _COUNTER_FIELDS)


def _monod_column(backend='numpy', threads=1, *, rtol=1e-2, atol=1e-8, tend=2.0, dt=0.01,
                  negative_policy='raise', negative_tol=1e-8, streaming=False, **kwargs):
    model = Column(
        2, 0.05, tend, dt,
        ode_method='batched_stiff',
        rtol=rtol,
        atol=atol,
        negative_policy=negative_policy,
        negative_tol=negative_tol,
        reaction_backend=backend,
        reaction_threads=threads,
        streaming=streaming,
        **kwargs,
    )
    model.add_species(0.8, 'O2', 1.0, 0.0, 0.3, 'dirichlet', 0.0, 'flux')
    model.add_species(0.8, 'NO3', 1.0, 0.0, 0.05, 'dirichlet', 0.0, 'flux')
    model.add_species(0.2, 'OM', 0, 5, 5, 'dirichlet', 0, 'flux', int_transport=False)
    model.constants.update(V=20.0, Km=1e-3, Kn=1e-3, KOM=0.5, Ki=1e-3)
    model.rates.update(
        R1='V*O2/(Km+O2)*OM/(KOM+OM)',
        R2='V*NO3/(Kn+NO3)*Ki/(Ki+O2)*OM/(KOM+OM)',
    )
    model.dcdt.update(O2='-R1', NO3='-0.8*R2', OM='-0.25*(R1+R2)')
    return model


def _zero_order_batch(backend='numpy', *, negative_policy='raise', negative_tol=1e-8, **kwargs):
    model = Batch(
        2, 1.0, 'batched_stiff',
        rtol=1e-3,
        atol=1e-8,
        negative_policy=negative_policy,
        negative_tol=negative_tol,
        reaction_backend=backend,
        **kwargs,
    )
    model.add_species('A', 0.5)
    model.constants['k0'] = 1.0
    model.rates['R'] = 'k0'
    model.dcdt['A'] = '-R'
    return model


def _floor_leak_batch(backend='numpy', *, negative_tol=1e-8, **kwargs):
    model = Batch(
        2, 1.0, 'batched_stiff',
        rtol=1e-4,
        atol=1e-8,
        negative_policy='raise',
        negative_tol=negative_tol,
        reaction_backend=backend,
        **kwargs,
    )
    model.add_species('A', 1e-12)
    model.add_species('C', 1.0)
    model.constants['k'] = 1e10
    model.rates['R'] = 'k*A*C'
    model.dcdt.update(A='-R', C='-R')
    return model


def _decay_tail_batch(backend='numpy', *, negative_tol=1e-8, **kwargs):
    model = Batch(
        5, 1.0, 'batched_stiff',
        N=4,
        rtol=1e-3,
        atol=1e-6,
        negative_policy='raise',
        negative_tol=negative_tol,
        reaction_backend=backend,
        **kwargs,
    )
    model.add_species('A', [1.0, 0.1, 1e-3, 1e-5])
    model.add_species('B', [0.0, 0.0, 0.0, 0.0])
    model.constants['k'] = 1e6
    model.rates['R'] = 'k*A'
    model.dcdt.update(A='-R', B='R')
    return model


def _implicit_ph_model(kind='batch', backend='numpy', *, streaming=False):
    opts = dict(
        ode_method='batched_stiff',
        ph_coupling='implicit',
        negative_policy='raise',
        negative_tol=1e-8,
        rtol=1e-2,
        atol=1e-6,
        reaction_backend=backend,
        streaming=streaming,
    )
    if kind == 'batch':
        model = Batch(0.5, 0.05, N=4, **opts)
        model.add_species('A', np.array([1.0, 1.1, 1.2, 1.3]))
        model.add_species('Bg', np.linspace(0.05, 0.2, 4))
        model.add_species('O2', np.array([0.3, 0.05, 1e-3, 1e-4]))
    else:
        model = Column(1.0, 0.25, 0.5, 0.05, porosity=0.8, **opts)
        model.add_species(name='A', D=0.0, init_conc=np.linspace(1.0, 1.3, model.N),
                          int_transport=False, phase='aqueous')
        model.add_species(name='Bg', D=0.0, init_conc=np.linspace(0.05, 0.2, model.N),
                          int_transport=False, phase='aqueous')
        model.add_species(name='O2', D=0.05, init_conc=np.array([0.3, 0.05, 1e-3, 1e-4, 1e-4]),
                          top=Fixed(0.3), bottom=NoFlux(),
                          int_transport=True, phase='aqueous')
    model.add_acid(('HA', 'An'), 7.0, total='A')
    model.add_background_charge('Bg')
    model.constants.update(V=40.0, Km=1e-3)
    model.rates['R_ox'] = 'V * O2 / (Km + O2) * (1.0 + 0.05 * pH)'
    model.dcdt.update(A='0.01 * R_ox', O2='-R_ox')
    return model


def _error_fields(exc):
    return (exc.stage, exc.species, exc.node, exc.time_index)


# ---------------------------------------------------------------------------
# T1: predicate table on rosenbrock._factor_and_accept
# ---------------------------------------------------------------------------

_FLOOR_CASES = [
    pytest.param(1e-6, -1.0, -2e-8, -1e-8, True, id='positive-start'),
    pytest.param(0.0, -1.0, -2e-8, -1e-8, True, id='zero-start'),
    pytest.param(1e-6, -1.0, -1e-8, -1e-8, False, id='trial-at-floor'),
    pytest.param(-1e-12, 1.0, -2e-8, -1e-8, True, id='band-upward'),
    pytest.param(-1e-12, -1.0, -2e-8, -1e-8, False, id='band-downward'),
    pytest.param(-1e-12, 0.0, -2e-8, -1e-8, False, id='band-stationary'),
    pytest.param(-2e-8, 1.0, -3e-8, -1e-8, False, id='below-floor'),
    pytest.param(-0.0, -1.0, -2e-8, -1e-8, True, id='negative-zero-start'),
    pytest.param(1.0, -1.0, -1e6, -np.inf, False, id='unguarded-species'),
]


@pytest.mark.parametrize('start, rate, end, floor, rejected', _FLOOR_CASES)
def test_t1_factor_and_accept_predicate_table(start, rate, end, floor, rejected):
    assert rosenbrock._POSITIVITY_NORM == 8.0
    factor, accept, positivity = rosenbrock._factor_and_accept(
        np.array([[start]]), np.array([[end]]), np.array([[1e-9]]), np.array([True]),
        1e-3, 1e-6, lower=np.array([floor]), f=np.array([[rate]]))
    assert bool(accept[0]) is not rejected
    assert bool(positivity[0]) is rejected
    if rejected:
        assert factor[0] == 0.45
    else:
        assert factor[0] > 1.0


@pytest.fixture(scope='module')
def compiled_crosses_floor():
    _require_backend('compiled')
    import numba
    from porousmedialab._ros3_numba import SOURCE

    scope = dict(np=np, jit=numba.njit, parallel_jit=numba.njit, prange=numba.prange)
    exec(SOURCE, scope)
    return scope['_crosses_floor']


@pytest.mark.parametrize('start, rate, end, floor, rejected', _FLOOR_CASES)
def test_t1_compiled_crosses_floor_table(compiled_crosses_floor, start, rate, end, floor, rejected):
    assert compiled_crosses_floor(np.array([start]), np.array([rate]), np.array([end]),
                                  np.array([floor])) is rejected


def test_t1_factor_and_accept_error_gates():
    atol = 1e-6
    rtol = 1e-3
    lower = np.array([-1e-8])
    y = np.array([[0.0]])
    trial = np.array([[-2e-8]])
    f = np.array([[1.0]])

    # A norm above one takes priority over the positivity controller.
    scale = atol + rtol * abs(trial[0, 0])
    expected_factor = min(np.clip(0.9 * 1.5 ** (-1.0 / 3), 0.2, 5.0), 0.85)
    factor, accept, positivity = rosenbrock._factor_and_accept(
        y, trial, np.array([[1.5 * scale]]), np.array([True]), rtol, atol, lower, f)
    assert not accept[0]
    assert not positivity[0]
    assert_allclose(factor[0], expected_factor, rtol=0, atol=1e-15)
    assert factor[0] != 0.45

    factor, accept, positivity = rosenbrock._factor_and_accept(
        y, trial, np.array([[0.0]]), np.array([False]), rtol, atol, lower, f)
    assert not accept[0]
    assert not positivity[0]
    assert factor[0] == 0.2

    _, accept, positivity = rosenbrock._factor_and_accept(
        y, trial, np.array([[1e-9]]), np.array([True]), rtol, atol, lower=None, f=f)
    assert accept[0]
    assert positivity is None


def test_t1_factor_and_accept_multiple_nodes():
    # Nodes 1 and 3 cross below the floor for species 0. Species 1 has no floor.
    y = np.array([[0.0, 1e-6, -1e-12, -1e-12], [1.0, 1.0, 1.0, 1.0]])
    f = np.array([[-1.0, -1.0, -1.0, 1.0], [-1.0, -1.0, -1.0, -1.0]])
    trial = np.array([[-1e-8, -2e-8, -2e-8, -2e-8], [-1e3, -1e3, -1e3, -1e3]])
    factor, accept, positivity = rosenbrock._factor_and_accept(
        y, trial, np.full_like(y, 1e-12), np.ones(4, dtype=bool), 1e-3, 1e-6,
        np.array([-1e-8, -np.inf]), f)
    assert_array_equal(accept, [True, False, True, False])
    assert_array_equal(positivity, [False, True, False, True])
    assert_array_equal(factor[[1, 3]], [0.45, 0.45])


@pytest.mark.parametrize('backend', BACKENDS)
def test_t1_strict_inequality_boundary(backend):
    """Exact equality trial == lower is accepted (strict '<') on both backends."""
    _require_backend(backend)

    def _make(policy, tol):
        m = Batch(0.0625, 0.0625, 'batched_stiff', rtol=1e-3, atol=1e-6,
                  negative_policy=policy, negative_tol=tol, reaction_backend=backend)
        m.add_species('A', 0.0)
        m.constants['k0'] = 1.0
        m.rates['R'] = 'k0'
        m.dcdt['A'] = '-R'
        return m

    probe = _make('allow', 0.0)
    probe.solve(verbose=False)
    exact_trial = float(probe.A.concentration[0, -1])
    assert exact_trial < 0.0
    assert probe.reaction_solver_stats.node_attempts == 1

    boundary = _make('raise', -exact_trial)
    boundary.solve(verbose=False)
    assert boundary.reaction_solver_stats.node_positivity_rejected == 0
    assert boundary.reaction_solver_stats.node_attempts == 1
    assert float(boundary.A.concentration[0, -1]) == exact_trial


def _floor_control(backend, initial, rate, rhs, constants, *, atol=1e-8, rtol=1e-3, dt=1e-3):
    model = Batch(dt, dt, 'batched_stiff', N=len(initial), atol=atol, rtol=rtol,
                  negative_policy='raise', negative_tol=1e-8, reaction_backend=backend)
    model.add_species('A', initial)
    model.constants.update(constants)
    model.rates['R'] = rate
    model.dcdt['A'] = rhs
    return model


def _source_sink_grid():
    return np.array(list(product((-0.99e-8, -0.5e-8, -1e-9), (1e-6, 1e-4, 1e-2, 1.0),
                                 (1e2, 1e4, 1e6, 1e8)))).T


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('atol', [1e-8, 1e-7])
def test_band_floor_overshoot(backend, atol):
    """C1: a stiff source-sink model overshoots from an upward-moving band start."""
    _require_backend(backend)
    initial, source, decay = _source_sink_grid()
    model = _floor_control(backend, initial, 'k*A', 's - R', dict(k=decay, s=source), atol=atol)
    model.solve(verbose=False)
    assert np.min(model.A.concentration) >= -1e-8
    assert model.reaction_solver_stats.node_positivity_rejected > 0


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('initial, expected', [
    pytest.param(-0.5e-8, -1.000000005, id='C2-band'),
    pytest.param(0.5, -0.5, id='C2b-positive'),
    pytest.param(-1e-8, -1.00000001, id='C3b-at-floor'),
])
def test_band_floor_genuine_crossing(backend, initial, expected):
    _require_backend(backend)
    model = _floor_control(backend, [initial], 'k0', '-R', dict(k0=1.0), dt=1.0)
    with pytest.raises(NegativeConcentrationError) as exc:
        model.solve(verbose=False)
    assert _error_fields(exc.value) == ('reaction', 'A', 0, 1)
    assert_allclose(exc.value.value, expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize('backend', BACKENDS)
def test_band_floor_upward_start_at_floor(backend):
    """C3a: the floor itself is inside the guarded band when the RHS is positive."""
    _require_backend(backend)
    model = _floor_control(backend, [-1e-8] * 4, 'k*A', 's - R',
                           dict(k=np.array([1e2, 1e4, 1e6, 1e8]), s=1e-2), atol=1e-7)
    model.solve(verbose=False)
    assert model.reaction_solver_stats.node_positivity_rejected == 1


@pytest.mark.parametrize('backend', BACKENDS)
def test_band_floor_start_below_floor(backend):
    """C4: a below-floor start fails input validation even with a positive RHS."""
    _require_backend(backend)
    model = _floor_control(backend, [-2e-8] * 4, 'k*A', 's - R',
                           dict(k=np.array([1e2, 1e4, 1e6, 1e8]), s=1e-2), atol=1e-7)
    with pytest.raises(NegativeConcentrationError) as exc:
        model.solve(verbose=False)
    assert _error_fields(exc.value) == ('input', 'A', 0, 0)
    assert_allclose(exc.value.value, -2e-8, rtol=0, atol=1e-22)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('initial, rhs, constants, atol, rtol', [
    pytest.param([-1e-8], '-R', dict(k=1e6), 1e-8, 1e-3, id='C3c-stationary-at-floor'),
    pytest.param(_source_sink_grid()[0], 's - R', dict(zip(('s', 'k'), _source_sink_grid()[1:])),
                 1e-12, 1e-6, id='C5-tight-tolerance'),
])
def test_band_floor_no_crossing_is_bitwise_unchanged(backend, initial, rhs, constants, atol, rtol,
                                                     monkeypatch):
    _require_backend(backend)
    on = _floor_control(backend, initial, 'k*A', rhs, constants, atol=atol, rtol=rtol)
    on.solve(verbose=False)
    with monkeypatch.context() as override:
        # Neither case triggered the guard at the frozen parent. Compare against
        # the unguarded path on the same platform to avoid pinning libm round-off.
        override.setattr(rosenbrock, '_POSITIVITY_REJECTION', False)
        off = _floor_control(backend, initial, 'k*A', rhs, constants, atol=atol, rtol=rtol)
        off.solve(verbose=False)
    assert on.A.concentration.tobytes() == off.A.concentration.tobytes()
    assert _counters(on.reaction_solver_stats) == _counters(off.reaction_solver_stats)
    assert on.reaction_solver_stats.node_positivity_rejected == 0


# ---------------------------------------------------------------------------
# T2: loose-tolerance tail (S4) + parity + 1t == 4t determinism + inventory
# ---------------------------------------------------------------------------

@pytest.mark.usefixtures('older_checks_alone')
@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize(
    ('atol', 'expected_node', 'expected_step'),
    [(1e-8, 2, 4), (1e-6, 17, 1)],
)
def test_t2_loose_tolerance_column_monod(backend, atol, expected_node, expected_step, monkeypatch):
    _require_backend(backend)
    with monkeypatch.context() as m:
        m.setattr(rosenbrock, '_POSITIVITY_REJECTION', False)
        off = _monod_column(backend, atol=atol)
        with pytest.raises(NegativeConcentrationError) as caught:
            off.solve(verbose=False)
        assert _error_fields(caught.value) == ('reaction', 'O2', expected_node, expected_step)

    on = _monod_column(backend, atol=atol)
    on.solve(verbose=False)
    assert on.O2.concentration.min() >= -1e-8
    assert on.NO3.concentration.min() >= -1e-8
    stats = on.reaction_solver_stats
    assert stats.last_backend == backend
    assert stats.node_positivity_rejected > 0
    assert stats.node_positivity_rejected <= stats.node_rejected
    balance = on.mass_balance()
    assert balance.closes()
    for name in ('O2', 'NO3', 'OM'):
        assert_balance_matches_column_history(on, name, balance)


@pytest.mark.parametrize('atol', (1e-8, 1e-6))
def test_t2_loose_tolerance_parity_and_threads(atol):
    _require_backend('compiled')
    np_col = _monod_column('numpy', atol=atol)
    np_col.solve(verbose=False)

    c1 = _monod_column('compiled', threads=1, atol=atol)
    c1.solve(verbose=False)

    c4 = _monod_column('compiled', threads=4, atol=atol)
    c4.solve(verbose=False)

    # Backend parity: equal counters, values within existing sediment parity tolerance
    assert _counters(np_col.reaction_solver_stats) == _counters(c1.reaction_solver_stats)
    for name in ('O2', 'NO3', 'OM'):
        assert_allclose(c1.species[name]['concentration'], np_col.species[name]['concentration'],
                        rtol=1e-6, atol=1e-10)

    # Compiled determinism: 1 thread == 4 threads bitwise, including counters
    assert _counters(c1.reaction_solver_stats) == _counters(c4.reaction_solver_stats)
    for name in ('O2', 'NO3', 'OM'):
        assert_array_equal(c1.species[name]['concentration'], c4.species[name]['concentration'])


# ---------------------------------------------------------------------------
# T3: genuine zero-order crossing (S2)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('backend', BACKENDS)
def test_t3_genuine_zero_order_crossing(backend, monkeypatch):
    _require_backend(backend)
    with monkeypatch.context() as m:
        m.setattr(rosenbrock, '_POSITIVITY_REJECTION', False)
        off = _zero_order_batch(backend)
        with pytest.raises(NegativeConcentrationError) as off_exc:
            off.solve(verbose=False)

    on = _zero_order_batch(backend)
    with pytest.raises(NegativeConcentrationError) as on_exc:
        on.solve(verbose=False)
    assert _error_fields(on_exc.value) == _error_fields(off_exc.value) == ('reaction', 'A', 0, 1)
    assert_allclose(on_exc.value.value, off_exc.value.value, rtol=1e-14, atol=1e-15)

    # Must terminate well within a tight attempt budget (prototype needs 75)
    tight = _zero_order_batch(backend, ode_max_substeps=128)
    with pytest.raises(NegativeConcentrationError) as tight_exc:
        tight.solve(verbose=False)
    assert _error_fields(tight_exc.value) == ('reaction', 'A', 0, 1)
    assert_allclose(tight_exc.value.value, on_exc.value.value, rtol=0, atol=0)


def test_t3_genuine_zero_order_parity():
    _require_backend('compiled')
    with pytest.raises(NegativeConcentrationError) as np_exc:
        _zero_order_batch('numpy').solve(verbose=False)
    with pytest.raises(NegativeConcentrationError) as c_exc:
        _zero_order_batch('compiled').solve(verbose=False)
    assert _error_fields(np_exc.value) == _error_fields(c_exc.value)
    assert_allclose(c_exc.value.value, np_exc.value.value, rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------------
# T4: floor leak (S3)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('backend', BACKENDS)
def test_t4_floor_leak(backend, monkeypatch):
    _require_backend(backend)
    with monkeypatch.context() as m:
        m.setattr(rosenbrock, '_POSITIVITY_REJECTION', False)
        off = _floor_leak_batch(backend)
        off.solve(verbose=False)

    on = _floor_leak_batch(backend)
    on.solve(verbose=False)
    assert float(on.A.concentration[0, -1]) >= -1e-8
    assert_allclose(on.A.concentration[0, -1], -2.92e-22, rtol=1e-2, atol=1e-24)
    assert on.A.concentration.tobytes() == off.A.concentration.tobytes()
    assert on.reaction_solver_stats.node_accepted == 2
    assert on.reaction_solver_stats.node_rejected == 0
    assert on.reaction_solver_stats.node_positivity_rejected == 0


def test_t4_floor_leak_parity():
    _require_backend('compiled')
    np_m = _floor_leak_batch('numpy')
    np_m.solve(verbose=False)
    c_m = _floor_leak_batch('compiled')
    c_m.solve(verbose=False)
    assert_allclose(c_m.A.concentration, np_m.A.concentration, rtol=1e-12, atol=1e-14)
    assert c_m.reaction_solver_stats.node_accepted == np_m.reaction_solver_stats.node_accepted == 2
    assert c_m.reaction_solver_stats.node_rejected == np_m.reaction_solver_stats.node_rejected == 0


# ---------------------------------------------------------------------------
# T4b: parked state + leak (S1)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('backend', BACKENDS)
def test_t4b_parked_state_and_floor_leak(backend, monkeypatch):
    _require_backend(backend)
    with monkeypatch.context() as m:
        m.setattr(rosenbrock, '_POSITIVITY_REJECTION', False)
        with pytest.raises(NegativeConcentrationError) as off_exc:
            _decay_tail_batch(backend).solve(verbose=False)
        assert _error_fields(off_exc.value) == ('reaction', 'A', 3, 1)

    on = _decay_tail_batch(backend)
    on.solve(verbose=False)
    st = on.reaction_solver_stats
    assert (st.node_accepted, st.node_rejected, st.node_positivity_rejected) == (130, 63, 5)
    a_end = on.A.concentration[:, -1]
    assert np.all(a_end >= -1e-8) and np.all(a_end < 0.0)


def test_t4b_parked_state_parity():
    _require_backend('compiled')
    np_m = _decay_tail_batch('numpy')
    np_m.solve(verbose=False)
    c_m = _decay_tail_batch('compiled')
    c_m.solve(verbose=False)
    assert_allclose(c_m.A.concentration, np_m.A.concentration, rtol=1e-10, atol=1e-12)
    assert c_m.reaction_solver_stats.node_accepted == np_m.reaction_solver_stats.node_accepted
    assert c_m.reaction_solver_stats.node_rejected == np_m.reaction_solver_stats.node_rejected
    assert (c_m.reaction_solver_stats.node_positivity_rejected
            == np_m.reaction_solver_stats.node_positivity_rejected)


# ---------------------------------------------------------------------------
# T5: negative_tol=0.0, 'allow', and _POSITIVITY_REJECTION=False
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('backend', BACKENDS)
def test_t5_allow_bitwise_unchanged(backend, monkeypatch):
    _require_backend(backend)
    on_col = _monod_column(backend, atol=1e-6, tend=0.5, negative_policy='allow', negative_tol=1e-8)
    on_col.solve(verbose=False)
    on_batch = _zero_order_batch(backend, negative_policy='allow', negative_tol=1e-8)
    on_batch.solve(verbose=False)

    with monkeypatch.context() as m:
        m.setattr(rosenbrock, '_POSITIVITY_REJECTION', False)
        off_col = _monod_column(backend, atol=1e-6, tend=0.5, negative_policy='allow', negative_tol=1e-8)
        off_col.solve(verbose=False)
        off_batch = _zero_order_batch(backend, negative_policy='allow', negative_tol=1e-8)
        off_batch.solve(verbose=False)

    assert on_col.reaction_solver_stats == off_col.reaction_solver_stats
    assert on_col.reaction_solver_stats.node_positivity_rejected == 0
    for name in ('O2', 'NO3', 'OM'):
        assert_array_equal(on_col.species[name]['concentration'], off_col.species[name]['concentration'])

    assert on_batch.reaction_solver_stats == off_batch.reaction_solver_stats
    assert on_batch.reaction_solver_stats.node_positivity_rejected == 0
    assert_array_equal(on_batch.A.concentration, off_batch.A.concentration)


@pytest.mark.parametrize('backend', BACKENDS)
def test_t5_zero_tolerance_unguarded_and_no_spin(backend, monkeypatch):
    _require_backend(backend)
    # Zero tolerance on T2 (atol=1e-6) and T3 must match flag-False exactly and never spin
    for make in (
        lambda: _monod_column(backend, atol=1e-6, tend=0.2, negative_policy='raise',
                              negative_tol=0.0, ode_max_substeps=128),
        lambda: _zero_order_batch(backend, negative_policy='raise', negative_tol=0.0,
                                  ode_max_substeps=128),
    ):
        with monkeypatch.context() as m:
            m.setattr(rosenbrock, '_POSITIVITY_REJECTION', False)
            with pytest.raises(NegativeConcentrationError) as off_exc:
                make().solve(verbose=False)
        with pytest.raises(NegativeConcentrationError) as on_exc:
            make().solve(verbose=False)
        assert _error_fields(on_exc.value) == _error_fields(off_exc.value)
        assert on_exc.value.value == off_exc.value.value

    # Non-raising model with negative_tol=0.0 is bitwise identical with counter 0
    def _gentle():
        m = Batch(1.0, 0.25, 'batched_stiff', rtol=1e-4, atol=1e-8,
                  negative_policy='raise', negative_tol=0.0, reaction_backend=backend)
        m.add_species('A', 1.0)
        m.rates['R'] = '0.1 * A'
        m.dcdt['A'] = '-R'
        return m

    on = _gentle()
    on.solve(verbose=False)
    with monkeypatch.context() as m:
        m.setattr(rosenbrock, '_POSITIVITY_REJECTION', False)
        off = _gentle()
        off.solve(verbose=False)
    assert on.reaction_solver_stats == off.reaction_solver_stats
    assert on.reaction_solver_stats.node_positivity_rejected == 0
    assert_array_equal(on.A.concentration, off.A.concentration)


# ---------------------------------------------------------------------------
# T6: floor vector (_positivity_floor)
# ---------------------------------------------------------------------------

def test_t6_positivity_floor_vector(monkeypatch):
    # Mixed policies on a 'raise' model: default raise, clip override, allow override, signed Temperature
    model = Batch(1.0, 0.1, 'batched_stiff', N=3, rtol=1e-2, atol=1e-5,
                  negative_policy='raise', negative_tol=1e-8)
    model.add_species('R', [1.0, 2.0, 3.0])
    model.add_species('C', [1.0, 2.0, 3.0], negative_policy='clip')
    model.add_species('L', [1.0, 2.0, 3.0], negative_policy='allow')
    model.add_species('Temperature', [10.0, 15.0, 20.0])

    initial = np.array([
        [1.0, 2.0, 3.0],
        [1.0, 2.0, 3.0],
        [1.0, 2.0, 3.0],
        [10.0, 15.0, 20.0],
    ])
    lower = model._positivity_floor(initial)
    assert lower.dtype == np.float64
    assert lower.flags['C_CONTIGUOUS']
    assert_array_equal(lower, [-1e-8, -1e-5, -np.inf, -np.inf])
    assert_array_equal(model._positivity_floor(initial, clip=False), [-1e-8, -np.inf, -np.inf, -np.inf])

    # negative_tol = 0.0 disables the 'raise' floor only
    model.negative_tol = 0.0
    assert_array_equal(model._positivity_floor(initial), [-np.inf, -1e-5, -np.inf, -np.inf])

    # negative_tol = None -> -(atol + rtol * max_finite |row|), NaN ignored, uses initial (not profiles)
    model.negative_tol = None
    model.profiles['R'] = np.array([1e5, 1e5, 1e5])
    probe = np.array([
        [np.nan, -4.0, 2.0],
        [1.0, 2.0, 3.0],
        [1.0, 2.0, 3.0],
        [10.0, 15.0, 20.0],
    ])
    expected_tol = model.atol + model.rtol * 4.0
    assert_array_equal(model._positivity_floor(probe), [-expected_tol, -1e-5, -np.inf, -np.inf])

    # All-NaN row uses scale 0 -> -atol
    all_nan = probe.copy()
    all_nan[0, :] = np.nan
    assert_array_equal(model._positivity_floor(all_nan), [-model.atol, -1e-5, -np.inf, -np.inf])

    # Private escape disables guarding completely
    with monkeypatch.context() as m:
        m.setattr(rosenbrock, '_POSITIVITY_REJECTION', False)
        assert_array_equal(model._positivity_floor(initial), np.full(4, -np.inf))

    # Reverse override: model policy 'clip' with one species overridden to 'raise'
    clip_model = Batch(1.0, 0.1, 'batched_stiff', N=2, negative_policy='clip', negative_tol=1e-7)
    clip_model.add_species('A', [1.0, 2.0])
    clip_model.add_species('B', [1.0, 2.0], negative_policy='raise')
    assert_array_equal(clip_model._positivity_floor(np.ones((2, 2))), [-1e-6, -1e-7])
    clip_model.atol = 1e-18  # below the round-off of the profile
    assert_array_equal(clip_model._positivity_floor(np.full((2, 2), 3.0)), [-3.0 * 64 * 2.0**-52, -1e-7])

    # Implicit pH: solver-owned pH and Bg are unguarded; physical 'raise' species guarded
    ph_model = _implicit_ph_model('batch', 'numpy')
    snap = ph_model._reaction_setup_snapshot()
    names = tuple(snap.species)
    ph_init = np.asarray([snap.profiles[name] for name in names], dtype=float)
    ph_lower = snap._positivity_floor(ph_init)
    assert ph_lower[names.index('pH')] == -np.inf
    assert ph_lower[names.index('Bg')] == -np.inf
    assert ph_lower[names.index('O2')] == -1e-8
    assert ph_lower[names.index('A')] == -1e-8

    # Live solve with negative_tol=None passes floor computed from initial profile, not endpoint
    seen_lowers = []
    real_integrate = rosenbrock.integrate

    def spy_integrate(*args, **kwargs):
        seen_lowers.append(kwargs['lower'].copy())
        return real_integrate(*args, **kwargs)

    monkeypatch.setattr(rosenbrock, 'integrate', spy_integrate)
    grow = Batch(1.0, 1.0, 'batched_stiff', rtol=1e-2, atol=1e-6,
                 negative_policy='raise', negative_tol=None)
    grow.add_species('A', 0.0)
    grow.rates['R'] = '100.0'
    grow.dcdt['A'] = 'R'
    grow.solve(verbose=False)
    assert len(seen_lowers) == 1
    assert seen_lowers[0][0] == -grow.atol


# ---------------------------------------------------------------------------
# T7: zero recompiles on runtime floor / policy changes
# ---------------------------------------------------------------------------

def test_t7_runtime_floor_zero_recompiles(monkeypatch):
    _require_backend('compiled')
    monkeypatch.setattr(reaction_backend, '_CACHE', OrderedDict())
    model = _monod_column('compiled', atol=1e-8, tend=0.2, dt=0.01,
                          negative_policy='raise', negative_tol=1e-8, streaming=True)
    # Warm the dispatcher
    model.step(0.01)

    compiles = 0
    real_compile = reaction_backend._compile_dispatcher

    def counting_compile(*args, **kwargs):
        nonlocal compiles
        compiles += 1
        return real_compile(*args, **kwargs)

    monkeypatch.setattr(reaction_backend, '_compile_dispatcher', counting_compile)

    model.negative_tol = 1e-7
    model.step(0.01)
    model.negative_tol = None
    model.step(0.01)
    model.negative_tol = 1e-8
    model.step(0.01)
    assert compiles == 0

    # Switching between 'clip' and 'raise' changes the argument floor, so each
    # unseen policy signature compiles once and returning to a seen one reuses.
    model.negative_policy = 'clip'
    model.step(0.01)
    assert compiles == 1
    model.negative_policy = 'raise'
    model.step(0.01)
    assert compiles == 1
    model.species['O2']['negative_policy'] = 'clip'
    model.step(0.01)
    assert compiles == 2
    model.species['O2']['negative_policy'] = 'raise'
    model.step(0.01)
    assert compiles == 2

    # Switching to 'allow' changes the generated RHS floor and does recompile
    model.species['O2']['negative_policy'] = 'allow'
    model.step(0.01)
    assert compiles == 3


# ---------------------------------------------------------------------------
# T8: stats accounting and StepState checkpoints
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('backend', BACKENDS)
def test_t8_stats_accounting_and_checkpoints(backend):
    _require_backend(backend)
    model = _monod_column(backend, atol=1e-6, tend=0.1, dt=0.01, streaming=True)
    step_positivity = 0
    saved = None
    for idx in range(10):
        report = model.step(0.01)
        st = report.reaction_solver_stats
        assert st.node_positivity_rejected <= st.node_rejected
        assert st.node_accepted + st.node_rejected == st.node_attempts
        step_positivity += st.node_positivity_rejected
        if idx == 4:
            saved = model.get_state()

    total = model.reaction_solver_stats
    assert total.node_positivity_rejected > 0
    assert total.node_positivity_rejected == step_positivity
    assert total.node_positivity_rejected <= total.node_rejected
    assert total.node_accepted + total.node_rejected == total.node_attempts

    # Restore mid-run checkpoint and replay steps 5..9
    expected_total = total
    model.set_state(saved)
    assert model.reaction_solver_stats.node_positivity_rejected == saved.reaction_solver_stats.node_positivity_rejected
    for _ in range(5):
        model.step(0.01)
    assert model.reaction_solver_stats == expected_total

    # Checkpoint schema heads unchanged: Batch/Lab = 2, Column = 3
    assert saved.schema[0] == 3
    batch = Batch(0.1, 0.05, 'batched_stiff', streaming=True, reaction_backend=backend)
    batch.add_species('A', 1.0)
    batch.rates['R'] = '0.1 * A'
    batch.dcdt['A'] = '-R'
    assert batch.get_state().schema[0] == 2


# ---------------------------------------------------------------------------
# T9: implicit pH coupling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('kind', ('batch', 'column'))
@pytest.mark.parametrize('backend', BACKENDS)
def test_t9_implicit_ph_positivity_rejection(kind, backend, monkeypatch):
    _require_backend(backend)
    with monkeypatch.context() as m:
        m.setattr(rosenbrock, '_POSITIVITY_REJECTION', False)
        off = _implicit_ph_model(kind, backend)
        with pytest.raises(NegativeConcentrationError) as caught:
            off.solve(verbose=False)
        assert caught.value.species == 'O2'

    on = _implicit_ph_model(kind, backend)
    snap = on._reaction_setup_snapshot()
    names = tuple(snap.species)
    initial = np.asarray([snap.profiles[name] for name in names], dtype=float)
    lower = snap._positivity_floor(initial)
    assert lower[names.index('pH')] == -np.inf
    assert lower[names.index('Bg')] == -np.inf
    assert lower[names.index('O2')] == -1e-8

    on.solve(verbose=False)
    stats = on.reaction_solver_stats
    assert stats.last_backend == backend
    assert stats.node_positivity_rejected > 0
    assert on.O2.concentration.min() >= -1e-8
    # pH row is committed raw (finite physical pH values, never clipped to 1e-16)
    ph = on.pH.concentration
    assert np.isfinite(ph).all()
    assert (ph > 1.0).all() and (ph < 13.0).all()
    assert on.clamp_count.by_species.get('pH', 0) == 0


@pytest.mark.parametrize('kind', ('batch', 'column'))
def test_t9_implicit_ph_parity(kind):
    _require_backend('compiled')
    np_model = _implicit_ph_model(kind, 'numpy')
    np_model.solve(verbose=False)

    c_model = _implicit_ph_model(kind, 'compiled')
    c_model.solve(verbose=False)

    assert _counters(np_model.reaction_solver_stats) == _counters(c_model.reaction_solver_stats)
    assert c_model.reaction_solver_stats.node_positivity_rejected > 0
    for name in ('A', 'Bg', 'O2', 'pH'):
        assert_allclose(c_model.species[name]['concentration'], np_model.species[name]['concentration'],
                        rtol=1e-6, atol=1e-10)


# ---------------------------------------------------------------------------
# T10: streaming step(dt) matches solve() bitwise + mid-run StepState replay
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('backend', BACKENDS)
def test_t10_streaming_matches_solve_and_checkpoint_replay(backend):
    _require_backend(backend)
    n_steps = 20
    dt = 0.01
    tend = n_steps * dt

    batch_run = _monod_column(backend, atol=1e-8, tend=tend, dt=dt, streaming=False)
    batch_run.solve(verbose=False)

    stream = _monod_column(backend, atol=1e-8, tend=tend, dt=dt, streaming=True)
    checkpoint = None
    for idx in range(n_steps):
        stream.step(dt)
        if idx == 7:
            checkpoint = stream.get_state()

    assert stream.reaction_solver_stats.node_positivity_rejected > 0
    assert stream.reaction_solver_stats == batch_run.reaction_solver_stats
    for name in ('O2', 'NO3', 'OM'):
        assert_array_equal(stream.profiles[name], batch_run.species[name]['concentration'][:, -1])

    # Replay from mid-run checkpoint reproduces final state and stats bitwise
    expected_profiles = {name: stream.profiles[name].copy() for name in ('O2', 'NO3', 'OM')}
    expected_stats = deepcopy(stream.reaction_solver_stats)
    stream.set_state(checkpoint)
    for _ in range(n_steps - 8):
        stream.step(dt)
    assert stream.reaction_solver_stats == expected_stats
    for name in ('O2', 'NO3', 'OM'):
        assert_array_equal(stream.profiles[name], expected_profiles[name])
