"""Numerical, accounting and lifecycle contracts for pore-water exchange."""

from fractions import Fraction
from itertools import product

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.special import i0, k0

from porousmedialab import Column
from porousmedialab import desolver
from porousmedialab.richardsmodel import ColumnWaterFlow


KINDS = ('dirichlet', 'flux', 'total_flux')


def _column(dt=0.01, *, dx=0.1, tend=1, **options):
    return Column(1, dx, tend, dt, ode_method='rk4', **options)


def _closed(dt=0.01, **options):
    model = _column(dt, **options)
    model.add_species(0.8, 'S', 1, 1, 0, 'flux', 0, 'flux')
    return model


def _tide(t):
    return 0.2 + 0.1 * np.sin(20 * t)


def _closure_reference(model, top, timed):
    if top == 'dirichlet':
        if timed:
            model.set_boundary('S', top=_tide)
        return 'top'
    return _tide if timed else 0.3


def _check_order(errors):
    orders = np.log2(np.asarray(errors[:-1]) / errors[1:])
    assert np.all((1.95 <= orders) & (orders <= 2.05)), errors


@pytest.mark.parametrize('top,bottom', list(product(KINDS, repeat=2)))
@pytest.mark.parametrize('variable_theta,w,decaying,timed', list(product(
    (False, True), (0, 0.5), (False, True), (False, True))))
def test_t1_history_closure(top, bottom, variable_theta, w, decaying, timed):
    model = _column(dx=0.025, tend=0.5, w=w)
    x = model.x
    theta = 0.6 + 0.3 * np.exp(-x / 0.3) if variable_theta else np.full(model.N, 0.8)
    top_value = 0.2 if top == 'dirichlet' else 0.1
    bottom_value = 0.05 if bottom == 'dirichlet' else -0.03
    model.add_species(theta, 'S', 0.05, 1 + 0.5 * np.sin(3 * x),
                      top_value, top, bottom_value, bottom)

    c0 = _closure_reference(model, top, timed)
    model.add_nonlocal_exchange('S', 5 * np.exp(-2 * x) if decaying else 3, c0=c0)
    model.solve(verbose=False)
    profiles = model.species['S'].concentration
    volume = np.full(model.N, model.dx)
    volume[[0, -1]] /= 2
    inventory = (theta * volume) @ profiles
    flux = model.boundary_flux('S')
    assert_allclose(np.diff(inventory),
                    -(flux.top_flux + flux.bottom_flux + model.nonlocal_exchange('S'))[1:],
                    rtol=0, atol=1e-12 * max(1, np.max(np.abs(inventory))))
    if top == 'dirichlet':
        assert_array_equal(profiles[0], _tide(model.time) if timed else top_value)
    if bottom == 'dirichlet':
        assert_array_equal(profiles[-1], bottom_value)


@pytest.mark.parametrize('splitting', ['lie', 'strang'])
def test_t1_variable_diffusion_reaction_ledger(splitting):
    model = _column(streaming=True, dx=0.025, splitting=splitting)
    x = model.x
    model.add_species(0.6 + 0.3 * np.exp(-x), 'S', 0.08 + 0.05 * x, 1 + x,
                      0.2, 'dirichlet', 0.0, 'total_flux', phase='aqueous', w=0.5)
    model.add_species(0.3, 'I', init_conc=1, mobile=False, phase='solid')
    model.add_nonlocal_exchange('S', 5 * np.exp(-2 * x))
    model.add_rate('loss', '0.1 * S')
    model.dcdt['S'] = '-loss'
    for width in (0.01, 0.015, 0.01):
        report = model.step(width)
        assert report.reaction_amounts['S'] < 0
        assert report.nonlocal_['S'] > 0
        assert report.nonlocal_['I'] == 0.0
        for name in ('S', 'I'):
            external = -report.top_flux[name] - report.bottom_flux[name] - report.nonlocal_[name]
            internal = (report.reaction_amounts[name] + report.clamp_amounts[name]
                        + report.henry_amounts[name] + report.acid_base_amounts[name])
            assert report.inventory_end[name] - report.inventory_start[name] == pytest.approx(
                external + internal, rel=0, abs=1e-12)


@pytest.mark.parametrize('timed', [False, True])
def test_t2_relaxation_and_time_order(timed):
    alpha, mean, amplitude, omega = 2, 0.25, 0.5, 2 * np.pi

    def c0(t):
        return mean + amplitude * np.sin(omega * t)

    errors = []
    for h in (0.1, 0.05, 0.025, 0.0125):
        model = _closed(h)
        model.add_nonlocal_exchange('S', Fraction(alpha), c0=c0 if timed else Fraction(mean))
        model.solve(verbose=False)
        time = model.time
        concentration = model.species['S'].concentration
        decay = np.exp(-alpha * time)
        exact = mean + (1 - mean) * decay
        if timed:
            exact += (alpha * amplitude / (alpha**2 + omega**2)
                      * (alpha * np.sin(omega * time) - omega * np.cos(omega * time) + omega * decay))
        else:
            ratio = (1 - alpha * h / 2) / (1 + alpha * h / 2)
            discrete = mean + (1 - mean) * ratio ** np.arange(time.size)
            assert_allclose(concentration - discrete, 0, rtol=0, atol=1e-14)
        errors.append(np.max(np.abs(concentration - exact)))
    _check_order(errors)


def _steady(model):
    # A fixed point of the public setup's transport map. Replace pinned rows
    # with their prescribed values to solve the steady equation directly.
    species = model.species['S']
    matrix = (species.AL - species.AR).toarray()
    forcing = species.B - species.AR @ model.profiles['S']
    matrix[[0, -1], :] = 0
    matrix[0, 0] = matrix[-1, -1] = 1
    forcing[[0, -1]] = 1, 0
    return np.linalg.solve(matrix, forcing)


def _bessel_basis(x):
    z = (2 / 3) * np.sqrt(20) * np.exp(-1.5 * x)
    return np.stack((i0(z), k0(z)), axis=-1)


@pytest.mark.parametrize('decaying,threshold', [(False, 2e-6), (True, 3e-6)])
def test_t3_t4_steady_spatial_order(decaying, threshold):
    coefficients = np.linalg.solve(_bessel_basis(np.array([0, 1])), [0, -1])
    errors = []
    for dx in (0.05, 0.025, 0.0125, 0.00625):
        model = _column(dx=dx)
        x = model.x
        model.add_species(0.8, 'S', 1, 0, 1, 'dirichlet', 0, 'dirichlet')
        model.add_nonlocal_exchange('S', 20 * np.exp(-3 * x) if decaying else 4)
        exact = (1 + _bessel_basis(x) @ coefficients if decaying
                 else 1 - np.sinh(2 * x) / np.sinh(2))
        errors.append(np.max(np.abs(_steady(model) - exact)))
    _check_order(errors)
    assert errors[-1] < threshold


def test_t5_prescribed_diffusive_flux_excludes_half_cell_exchange():
    model = _column(tend=0.1)
    model.add_species(0.8, 'S', 0.08, 1, 0.2, 'dirichlet', 0.07, 'flux')
    model.add_nonlocal_exchange('S', 5)
    model.solve(verbose=False)
    assert_allclose(model.boundary_flux('S', slice(1, None), rate=True).bottom_flux,
                    -0.07, rtol=0, atol=1e-12)


def test_t6_zero_registration_leaves_legacy_transport_bitwise_identical():
    def run(register):
        model = _column(w=0.3)
        model.add_species(0.7, 'S', 0.1, 1, 0.2, 'dirichlet', 0.0, 'flux')
        if register:
            model.add_nonlocal_exchange('S', 0)
        model.solve(verbose=False)
        assert_array_equal(model.nonlocal_exchange('S'), 0.0)
        return model.species['S'].concentration, model.boundary_flux('S')

    plain, plain_flux = run(False)
    zero, zero_flux = run(True)
    assert plain.tobytes() == zero.tobytes()
    for field in ('top_flux', 'top_advective', 'bottom_flux', 'bottom_advective'):
        assert getattr(plain_flux, field).tobytes() == getattr(zero_flux, field).tobytes()


@pytest.fixture
def factorization_count(monkeypatch):
    factorize = desolver.factorize_transport_matrix
    calls = []

    def count(matrix):
        calls.append(None)
        return factorize(matrix)

    monkeypatch.setattr(desolver, 'factorize_transport_matrix', count)
    return calls


def test_t7_history_rebuilds_for_alpha_or_kind_only(factorization_count):
    model = _column()
    model.add_species(0.8, 'S', 0.1, 1, 0.2, 'dirichlet', 0.0, 'flux')
    model.add_nonlocal_exchange('S', 3)
    assert len(factorization_count) == 2
    model.set_boundary('S', top=0.3)
    model.integrate_one_timestep(1)
    model.change_boundary_conditions('S', 2, 0.4, 'dirichlet', 0, 'flux', verbose=False)
    model.integrate_one_timestep(2)
    model.add_nonlocal_exchange('S', 3, c0=lambda t: 0.2 + t)
    model.integrate_one_timestep(3)
    assert len(factorization_count) == 2
    model.add_nonlocal_exchange('S', 4, c0=0.3)
    assert len(factorization_count) == 3
    model.change_boundary_conditions('S', 4, 0.0, 'flux', 0.0, 'flux', verbose=False)
    model.integrate_one_timestep(4)
    assert len(factorization_count) == 4


def test_t7_stream_rematerializes_all_widths_and_uses_legacy_keys(factorization_count):
    model = _closed(streaming=True)
    model.add_nonlocal_exchange('S', 2, c0=0.2)
    for h in (0.01, 0.02, 0.01):
        model.step(h)
    assert len(factorization_count) == 2
    model.add_nonlocal_exchange('S', 2, c0=lambda t: 0.3 + t)
    model.step(0.02)
    assert len(factorization_count) == 2
    model.add_nonlocal_exchange('S', 4, c0=0.3)
    initial = model.profiles['S'].copy()
    model.step(0.01)
    assert_allclose(model.profiles['S'] - 0.3, (initial - 0.3) * (0.98 / 1.02),
                    rtol=0, atol=1e-14)
    assert len(factorization_count) == 3
    model.step(0.02)
    assert len(factorization_count) == 4
    model.set_boundary('S', top=('total_flux', 0))
    model.step(0.01)
    assert len(factorization_count) == 5
    model.set_boundary('S', top=('flux', 0))
    model.step(0.01)
    assert len(factorization_count) == 5
    flux = desolver.BoundaryConditionType.NEUMANN
    total_flux = desolver.BoundaryConditionType.DANCKWERTS
    assert set(model.species['S']['_lu_cache']) == {
        (0.01, flux, flux, 0.5, 'central'),
        (0.02, flux, flux, 0.5, 'central'),
        (0.01, total_flux, flux, 0.5, 'central'),
    }


@pytest.mark.parametrize('number', [1.9, 2.0, 2.1, 4.0])
def test_t8_cn_sign_and_stability_warning(number, recwarn):
    model = _closed(0.1, streaming=True)
    model.add_nonlocal_exchange('S', number / 0.1, c0=0.25)
    model.step(0.1)
    ratio = (model.profiles['S'] - 0.25) / 0.75
    assert_allclose(ratio, (1 - number / 2) / (1 + number / 2), rtol=0, atol=1e-14)
    matching = [str(item.message) for item in recwarn if item.category is desolver.TransportStabilityWarning]
    if number > 2:
        assert matching == [
            f"exchange number {number:.3g} exceeds 2: Crank-Nicolson exchange changes the sign "
            "of C - C0; reduce dt or use time_weight=1.0"]
    else:
        assert matching == []


def test_t8_dirichlet_rates_do_not_count_toward_warning_or_budget(recwarn):
    model = _column(dx=1, streaming=True)
    model.add_species(0.8, 'S', 1, 0.7, 0.2, 'dirichlet', 0.7, 'dirichlet')
    model.add_nonlocal_exchange('S', 1000)
    report = model.step(0.1)
    assert_array_equal(model.profiles['S'], [0.2, 0.7])
    assert report.nonlocal_['S'] == 0
    assert not [item for item in recwarn if item.category is desolver.TransportStabilityWarning]


def test_t8_theta_seam_uses_backward_euler_for_exchange(recwarn):
    model = _closed(streaming=True, time_weight=1.0)
    model.add_nonlocal_exchange('S', 40, c0=([0, 0.1], [0.2, 0.5]))
    report = model.step(0.1)
    expected = (1 + 4 * 0.5) / (1 + 4)
    assert_allclose(model.profiles['S'], expected, rtol=0, atol=1e-14)
    assert report.nonlocal_['S'] == pytest.approx(0.1 * 0.8 * 40 * (expected - 0.5), abs=1e-14)
    assert not [item for item in recwarn if item.category is desolver.TransportStabilityWarning]


ALPHA_ERROR = "alpha must be a finite non-negative scalar or a length-N array (N=11)"
IMMOBILE_ERROR = "Nonlocal exchange needs a transported pore-water species; 'I' is immobile (mobile=False)"
SOLID_ERROR = "Nonlocal exchange applies to pore-water solutes; 'S' has phase='solid'"
GAS_ERROR = "Nonlocal exchange applies to pore-water solutes; 'S' is the gas or sorbed side of a partition equilibrium"
PHASE_ERROR = ("Species 'S' has no phase; in a model with declared phases only phase='aqueous' species "
               "exchange pore water. Declare add_species(..., phase='aqueous')")


@pytest.mark.parametrize('alpha', [-1, np.inf, np.nan, True, 1j, '1', [1], [[0] * 11], [0] * 10 + [-1]])
def test_t9_bad_alpha_leaves_existing_registration_unchanged(alpha):
    model = _closed()
    model.add_nonlocal_exchange('S', 2, c0=0)
    matrix = model.species['S'].AL
    rhs = model.species['S'].B.copy()
    with pytest.raises(ValueError) as error:
        model.add_nonlocal_exchange('S', alpha, c0=0.3)
    assert str(error.value) == ALPHA_ERROR
    assert model.species['S'].AL is matrix
    assert_array_equal(model.species['S'].B, rhs)


@pytest.mark.parametrize('value,error_type,message', [
    ('bottom', TypeError, "Boundary value for 'S' c0 must be a finite real number, "
                         "a callable f(t) or a (times, values) table, got 'bottom'"),
    (np.inf, ValueError, "Boundary value for 'S' c0 must be a finite real number, "
                         "a callable f(t) or a (times, values) table, got inf"),
    (([0, 0], [1, 2]), ValueError, "Boundary table for 'S' c0 needs strictly increasing finite "
                                   "times and finite values of the same length"),
])
def test_t9_reference_uses_boundary_value_validation(value, error_type, message):
    model = _closed()
    matrix = model.species['S'].AL
    with pytest.raises(error_type) as error:
        model.add_nonlocal_exchange('S', 2, c0=value)
    assert str(error.value) == message
    assert model.species['S'].AL is matrix
    assert_array_equal(model.nonlocal_exchange('S'), 0)


def test_t9_unknown_immobile_and_solid():
    model = _column()
    model.add_species(0.2, 'I', init_conc=1, mobile=False)
    model.add_species(0.2, 'S', 1, 1, 0, 'flux', 0, 'flux', phase='solid')
    with pytest.raises(KeyError) as error:
        model.add_nonlocal_exchange('unknown', 1)
    assert error.value.args == ('unknown',)
    with pytest.raises(KeyError):
        model.nonlocal_exchange('unknown')
    for name, message in (('I', IMMOBILE_ERROR), ('S', SOLID_ERROR)):
        with pytest.raises(ValueError) as error:
            model.add_nonlocal_exchange(name, 1)
        assert str(error.value) == message
        assert_array_equal(model.nonlocal_exchange(name), 0)


def test_t9_bound_water_flow():
    model = _closed(tend=0.02)
    faces = np.r_[model.x[0], (model.x[:-1] + model.x[1:]) / 2, model.x[-1]]
    storage = np.full((model.N, model.time.size), 0.8)
    flow = ColumnWaterFlow(model.x, faces, np.diff(faces), model.time, storage, storage,
                           np.zeros((model.N + 1, model.time.size - 1)))
    model.set_water_flow(flow, species='S')
    with pytest.raises(ValueError) as error:
        model.add_nonlocal_exchange('S', 1)
    assert str(error.value) == "Nonlocal exchange is not supported for ColumnWaterFlow species ('S')"
    assert_array_equal(model.nonlocal_exchange('S', rate=True), 0)


@pytest.mark.parametrize('phase,expected', [('aqueous', PHASE_ERROR), (None, GAS_ERROR)])
@pytest.mark.parametrize('streaming', [False, True])
def test_t9_partition_or_phase_added_after_exchange(phase, expected, streaming):
    model = _closed(streaming=streaming)
    model.add_nonlocal_exchange('S', 2, c0=0.3)
    model.add_species(0.8, 'A', 1, 1, 0, 'flux', 0, 'flux', phase=phase)
    if phase is None:
        model.add_partition_equilibrium('A', 'S', 1)
    start = model.profiles['S'].copy()
    with pytest.raises(ValueError) as error:
        model.add_nonlocal_exchange('S', 3, c0=0.3)
    assert str(error.value) == expected
    with pytest.raises(ValueError) as error:
        _advance(model, 1)
    assert str(error.value) == expected
    assert_array_equal(model.profiles['S'], start)
    assert_array_equal(model.nonlocal_exchange('S'), 0)
    assert '_lu_cache' not in model.species['S'] or not model.species['S']['_lu_cache']


def _advance(model, i):
    return model.step(model.dt) if model.streaming else model.integrate_one_timestep(i)


@pytest.mark.parametrize('streaming', [False, True])
def test_t9_c0_top_schedule_switch_is_rejected_before_mutation(streaming):
    model = _column(streaming=streaming)
    model.add_species(0.8, 'S', 1, 1, 0.2, 'dirichlet', 0, 'flux')
    model.set_boundary('S', top=[(0, 'dirichlet', 0.2), (0.01, 'flux', 0.0)])
    model.add_nonlocal_exchange('S', 2)
    _advance(model, 1)
    start = model.profiles['S'].copy()
    history = model.nonlocal_exchange('S')
    with pytest.raises(ValueError) as error:
        _advance(model, 2)
    assert str(error.value) == ("Nonlocal exchange of 'S' uses c0='top' but the top boundary "
                                "is 'flux' in the step ending at t=0.02; pass c0= explicitly")
    assert_array_equal(model.profiles['S'], start)
    assert_array_equal(model.nonlocal_exchange('S'), history)
    assert model.species['S'].bc_top_type == 'dirichlet'
    if streaming:
        assert model.current_time == 0.01
    model.add_nonlocal_exchange('S', 2, c0=0.2)
    _advance(model, 2)
    assert model.species['S'].bc_top_type == 'flux'


def test_t9_registration_is_structural_and_alpha_is_owned():
    model = _closed(streaming=True)
    model.step(0.01)
    alpha = np.full(model.N, 2, dtype=np.float32)
    model.add_nonlocal_exchange('S', alpha, c0=0.25)
    with pytest.raises(RuntimeError, match=r'^streaming model structure changed\. Call reset\(\) before stepping$'):
        model.step(0.01)
    alpha[:] = 0
    stored = model.species['S']['_exchange_alpha']
    assert stored.dtype == np.float64 and not stored.flags.writeable
    model.reset()
    assert model.step(0.01).nonlocal_['S'] > 0


@pytest.mark.parametrize('idx', [True, False])
def test_nonlocal_exchange_rejects_boolean_indices(idx):
    with pytest.raises(TypeError):
        _closed().nonlocal_exchange('S', idx)


def test_t10_history_streaming_and_overlying_water_ledger():
    def make_column(streaming):
        col = _column(streaming=streaming, tend=0.04)
        col.add_species(0.8, 'S', 0.1, 1.1, 0.2, 'dirichlet', 0.0, 'total_flux', phase='aqueous')
        col.add_nonlocal_exchange('S', 7.2 * np.exp(-0.25 * col.x))
        return col

    history = make_column(False)
    history.solve(verbose=False)
    assert history.nonlocal_exchange('S', 0) == 0.0
    stream = make_column(True)
    for i in range(1, history.time.size):
        report = stream.step(history.dt)
        amount = history.nonlocal_exchange('S', i)
        assert isinstance(amount, float)
        assert report.nonlocal_['S'].hex() == amount.hex() == stream.nonlocal_exchange('S', 1).hex()
        assert amount > 0
        assert stream.nonlocal_exchange('S', 1, rate=True) == amount / report.dt
        water_change = report.top_flux['S'] + amount
        sediment_change = report.inventory_end['S'] - report.inventory_start['S']
        assert water_change + sediment_change == pytest.approx(0.0, rel=0, abs=1e-13)
    copied = history.nonlocal_exchange('S')
    copied[:] = 0
    assert history.nonlocal_exchange('S', -1) > 0
    stream.reset()
    assert_array_equal(stream.nonlocal_exchange('S'), 0)
    assert stream.step(history.dt).nonlocal_['S'] == history.nonlocal_exchange('S', 1)
