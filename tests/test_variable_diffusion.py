"""Finite-volume transport with depth-dependent effective diffusivity."""

from itertools import product
import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.sparse import SparseEfficiencyWarning
from scipy.sparse.linalg import spsolve

from porousmedialab import Column, desolver as ds
from porousmedialab.lab import NumericalInstabilityError
from porousmedialab.richardsmodel import ColumnWaterFlow

from tests.test_streaming_step import H, assert_bits, assert_closure


KINDS = ('dirichlet', 'flux', 'total_flux')


def assemble(theta, D, w, kinds, h, dx):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', SparseEfficiencyWarning)
        return ds._assemble_AL_AR(theta, D, w, *kinds, h, dx, len(theta))


def compare_operators(theta, scalar, vector, w, kinds):
    N, dx = len(theta), .125
    reference = assemble(theta, scalar, w, kinds, H, dx)
    actual = assemble(theta, vector, w, kinds, H, dx)
    for left, right in zip(reference, actual):
        assert_bits(left.data, right.data)
        assert_bits(left.indices, right.indices)
        assert_bits(left.indptr, right.indptr)
    profile = np.linspace(1., 2., N)
    results = []
    for D, (AL, AR) in zip((scalar, vector), (reference, actual)):
        coefs = ds._boundary_budget_coefficients(theta, D, w, dx)
        window = ds._prepare_boundary_budget(coefs, *(k == 'dirichlet' for k in kinds), H, False)
        _, rhs = ds.update_matrices_due_to_bc(AR, profile.copy(), theta, D, w,
                                              kinds[0], 1.5, kinds[1], .1, H, dx, N)
        diag = ds.transport_diagnostics(AL, AR, theta, D, w, *kinds, H, dx)
        results.append((coefs, window, rhs, ds.factorize_transport_matrix(AL).solve(rhs), diag))
    assert_bits(*results)


@pytest.mark.parametrize('kinds', tuple(product(KINDS, repeat=2)))
def test_uniform_diffusion_uses_scalar_transport_path_bitwise(kinds):
    rng = np.random.default_rng(42)
    theta, w = rng.uniform(.2, .95, 9), rng.uniform(-.05, .05, 9)
    D = .04
    compare_operators(theta, D, np.full(9, D), w, kinds)
    models = [Column(1, .125, 6 * H, H, w=w, streaming=True) for _ in range(2)]
    for model, coefficient in zip(models, (D, np.full(9, D))):
        model.add_species(theta, 'A', coefficient, 1 + model.x, .1, kinds[0], .2, kinds[1])
    for _ in range(6):
        assert_bits(models[0].step(H), models[1].step(H))
        assert_bits(models[0].state, models[1].state)


def test_equal_faces_keep_legacy_arithmetic_with_mixed_diffusion():
    theta = np.random.default_rng(42).uniform(.2, .95, 9)
    D = np.repeat([.04, .09, .12], 3)
    equal = D[:-1] == D[1:]
    expected = (2 * theta[:-1] * (theta[1:] / (theta[:-1] + theta[1:]))) * D[:-1]
    assert_bits(ds._face_conductance(theta, D)[equal], expected[equal])


def steady_solution(theta, D, dx):
    AL, AR = assemble(theta, D, 0, ('dirichlet', 'dirichlet'), 1., dx)
    operator = (AL - AR).tolil()
    operator[0, 0] = operator[-1, -1] = 1.
    rhs = np.zeros(len(theta))
    rhs[0] = 1.
    return spsolve(operator.tocsr(), rhs)


@pytest.mark.parametrize('D_right', [4., .01])
def test_two_layer_series_resistance_is_exact(D_right):
    x = np.linspace(0, 1, 41)
    dx, interface = 1 / 40, .5125
    k_left, k_right = .9, .6 * D_right
    theta, D = np.where(x < interface, .9, .6), np.where(x < interface, 1., D_right)
    rate = 1 / (interface / k_left + (1 - interface) / k_right)
    expected = np.where(x < interface, 1 - rate * x / k_left, rate * (1 - x) / k_right)
    actual = steady_solution(theta, D, dx)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)
    # Independent series resistances, including the two half cells at the interface.
    k = theta * D
    resistance = dx / (2 * k[:-1]) + dx / (2 * k[1:])
    np.testing.assert_allclose(-np.diff(actual) / resistance, rate, rtol=0, atol=1e-13)


@pytest.mark.parametrize('variable_theta', [False, True])
def test_smooth_diffusion_has_second_order_steady_convergence(variable_theta):
    def capacity(x):
        return .6 + .3 * np.exp(-x / .4) if variable_theta else .7 + 0 * x

    def diffusivity(x):
        return 1 + (3 if variable_theta else 1) * x**2

    def resistance(x):
        return 1 / (capacity(x) * diffusivity(x))

    errors = []
    for nodes in (21, 41, 81, 161, 321):
        x = np.linspace(0, 1, nodes)
        actual = steady_solution(capacity(x), diffusivity(x), 1 / (nodes - 1))
        if variable_theta:
            exact = 1 - np.array([quad(resistance, 0., depth)[0] for depth in x]) / quad(resistance, 0., 1.)[0]
        else:
            exact = 1 - np.arctan(x) / np.arctan(1.)
        errors.append(np.max(np.abs(actual - exact)))
    ratios = np.array(errors[:-1]) / errors[1:]
    assert np.all((np.log2(ratios) >= 1.95) & (np.log2(ratios) <= 2.05)), errors
    assert np.all(ratios >= 3.8)
    assert errors[-1] < 1e-5


@pytest.mark.parametrize('nodes,w', tuple(product((2, 3, 9), (-.1, 0, .1))))
@pytest.mark.parametrize('kinds', tuple(product(KINDS, repeat=2)))
# The coarsest grid crosses the central-advection stability threshold.
@pytest.mark.filterwarnings("ignore::porousmedialab.desolver.TransportStabilityWarning")
def test_varying_diffusion_closes_every_boundary_pair(nodes, w, kinds):
    model = Column(1, 1 / (nodes - 1), 6 * H, H, w=w, streaming=True)
    D = np.linspace(.03, .17, nodes)
    top, bottom = kinds
    model.add_species(.7 + .1 * model.x, 'A', D, 1 + model.x, .015, top, .03, bottom)
    for width in (H, H / 2, H / 4):
        report = model.step(width)
        assert_closure(report)
        realised = model.boundary_flux('A', -1)
        if top != 'dirichlet':
            amount = realised.top_diffusive if top == 'flux' else realised.top_flux
            assert amount == pytest.approx(-width * .015, abs=1e-12)
        if bottom != 'dirichlet':
            amount = realised.bottom_diffusive if bottom == 'flux' else realised.bottom_flux
            assert amount == pytest.approx(-width * .03, abs=1e-12)
        model.update_diffusion('A', 1.2 * D)


def test_positive_bottom_flux_is_upward_into_the_column():
    model = Column(1, .125, 1, H, streaming=True)
    model.add_species(.7, 'A', 1 + model.x, 1., 0., 'total_flux', .3, 'flux')
    report = model.step(H)
    assert report.bottom_flux['A'] / report.dt == pytest.approx(-.3, abs=1e-12)
    assert_closure(report)


@pytest.mark.parametrize('D', [None, 0, -1, np.nan, np.inf, True, 1 + 1j, [1, 2],
                               np.ones((9, 1)), np.full(9, 0), np.full(9, np.inf)])
def test_bad_diffusivity_leaves_model_untouched(D):
    model = Column(1, .125, 1, H, streaming=True)
    message = 'Diffusion coefficient must be a positive finite real scalar or a length-N array (N=9)'
    add_message = message
    if (type(D) is int and D == 0) or np.array_equal(D, np.zeros(9, dtype=int)):
        add_message = ("Diffusion coefficient must be positive and finite, got 0 for mobile species 'A'. "
                       "Declare an immobile species with add_species(..., mobile=False) and omit D, w and boundary conditions")
    with pytest.raises(ValueError) as error:
        model.add_species(.7, 'A', D, 1, 0, 'flux', 0, 'flux')
    assert str(error.value) == add_message
    assert not model.species
    model.add_species(.7, 'A', .1, 1, 0, 'flux', 0, 'flux')
    model.step(H)
    saved, operators = model.get_state(), list(model.A._lu_cache)
    with pytest.raises(ValueError) as error:
        model.update_diffusion('A', D)
    assert str(error.value) == message
    assert_bits(model.get_state(), saved)
    assert list(model.A._lu_cache) == operators


def test_extreme_face_conductance_and_underflowing_forcing():
    with np.errstate(all='raise'):
        theta = np.array([.95, .96, .97])
        for D in (1e308, np.array([9.5e307, 1e308, 1e308])):
            K = ds._face_conductance(theta, D)
            assert np.all(np.isfinite(K)) and np.all(K > 0)
    theta, D = np.ones(3), np.array([1e-300, 2e-300, 3e-300])
    _, AR = assemble(theta, D, 0., ('flux', 'flux'), 1e-30, 1.)
    _, rhs = ds.update_matrices_due_to_bc(AR, np.zeros(3), theta, D, 0, 'flux', 3e24,
                                          'flux', 1e24, 1e-30, 1., 3)
    np.testing.assert_allclose(rhs, [6e-6, 0, 2e-6], rtol=1e-15, atol=0)
    with pytest.raises(ValueError, match='^Diffusive face conductance must be positive and finite$'):
        ds._face_conductance(np.full(3, 2.), np.full(3, 1e308))


@pytest.mark.parametrize('streaming', [False, True])
def test_update_diffusion_preserves_profiles_and_exchanges(streaming):
    model = Column(1, .125, 6 * H, H, streaming=streaming)
    model.add_species(.7, 'A', .04, 1 + model.x, 1.5, 'dirichlet', .01, 'flux')
    model.add_species(.7, 'I', None, 1., None, None, None, None, int_transport=False)
    if streaming:
        model.step(H)
    else:
        model.integrate_one_timestep(1)
    profile = model.profiles['A'].copy()
    budget = model.boundary_flux('A', 1)
    previous = model.A.AL_lu
    D = np.linspace(.05, .1, model.N)
    model.update_diffusion('A', D)
    D[:] = .04
    assert model.A.D[-1] == .1 and not model.A.D.flags.writeable
    assert_bits(model.profiles['A'], profile)
    assert_bits(model.boundary_flux('A', 1), budget)
    if streaming:
        assert model.A.B is None and not model.A._lu_cache
        assert_closure(model.step(H))
    assert model.A.AL_lu is not previous
    with pytest.raises(KeyError, match='missing'):
        model.update_diffusion('missing', .05)
    with pytest.raises(ValueError, match="Species 'I' has int_transport=False"):
        model.update_diffusion('I', .05)


def test_diagnostics_and_flux_estimators_use_face_and_endpoint_diffusion():
    theta, D, w = np.array([.5, .8, .9]), np.array([.001, .1, .2]), np.array([.5, .7, .9])
    dx = .5
    kinds = 'flux', 'total_flux'
    AL, AR = assemble(theta, D, w, kinds, H, dx)
    diagnostic = ds.transport_diagnostics(AL, AR, theta, D, w, *kinds, H, dx)
    diffusion = 2 / (1 / (theta[:-1] * D[:-1]) + 1 / (theta[1:] * D[1:]))
    q = theta * w
    expected_fourier = max((diffusion[0] / dx**2 - q[0] / (2 * dx)) * H / theta[0],
                           sum(diffusion) / (2 * dx**2) * H / theta[1],
                           (diffusion[-1] / dx**2 - q[-1] / (2 * dx)) * H / theta[-1])
    assert diagnostic.peclet == pytest.approx(max(q[1:] * dx / diffusion), rel=2e-14)
    assert diagnostic.boundary_peclet == pytest.approx((q[0] * dx / diffusion[0],
                                                       q[-1] * dx / diffusion[-1]), rel=2e-14)
    assert diagnostic.fourier == pytest.approx(expected_fourier, abs=2e-14)
    model = Column(1, dx, H, H, streaming=True)
    model.add_species(theta, 'A', D, 2 + model.x, 0., 'flux', 0., 'flux')
    assert model.estimate_flux_at_top('A', idx=0, order=1) == pytest.approx(theta[0] * D[0])
    assert model.estimate_flux_at_bottom('A', idx=0, order=1) == pytest.approx(-theta[-1] * D[-1])


def test_failed_diffusion_or_width_rebuild_does_not_publish_operator():
    model = Column(1, .5, H, H, w=1)
    model.add_species(.8, 'A', .5, 1, 0, 'flux', 0, 'flux')
    factor, rhs = model.A.AL_lu, model.A.B
    with warnings.catch_warnings():
        warnings.simplefilter('error', ds.TransportStabilityWarning)
        with pytest.raises(ds.TransportStabilityWarning):
            model.update_diffusion('A', [.001, .002, .003])
    assert model.A.AL_lu is factor and model.A.B is rhs and model.A.D == .5
    stream = Column(1, .5, H, H, w=1, streaming=True)
    stream.add_species(.8, 'A', .5, 1, 0, 'flux', 0, 'flux')
    stream.step(H)
    factor, saved = stream.A.AL_lu, stream.get_state()
    stream.A.D = np.array([.001, .002, .003])
    with warnings.catch_warnings():
        warnings.simplefilter('error', ds.TransportStabilityWarning)
        with pytest.raises(ds.TransportStabilityWarning):
            stream.step(H / 2)
    assert stream.A.AL_lu is factor and len(stream.A._lu_cache) == 1
    assert_bits(stream.get_state(), saved)


def test_water_flow_with_varying_diffusion_closes_inventory():
    model = Column(1, .25, 4 * H, H, ode_method='rk4')
    faces = np.r_[0., (model.x[:-1] + model.x[1:]) / 2, 1.]
    volume = np.diff(faces)
    q = np.tile(np.linspace(.015, -.01, model.N + 1)[:, None], (1, 4))
    initial = .4 + .05 * model.x
    storage = np.c_[initial, initial[:, None] + np.cumsum(H * (q[:-1] - q[1:]) / volume[:, None], axis=1)]
    flow = ColumnWaterFlow(model.x, faces, volume, model.time, .9 * storage, storage, q)
    model.add_species(.7, 'A', np.linspace(.1, .2, 5), 1 + model.x, 0, 'total_flux', 0, 'total_flux')
    model.set_water_flow(flow, species='A', advection='upwind')
    model.integrate_one_timestep(1)
    model.update_diffusion('A', np.linspace(.15, .3, 5))
    for i in range(2, 5):
        model.integrate_one_timestep(i)
    np.testing.assert_allclose(np.diff(model.inventory('A')), 0, atol=1e-13, rtol=0)


def test_water_flow_varying_storage_and_diffusion_match_series_resistance():
    model = Column(1, .25, H, H, ode_method='rk4')
    theta = np.array([.6, .6, .9, .9, .9])
    D = np.array([.1, .1, .9, .9, .9])
    faces = np.r_[0., (model.x[:-1] + model.x[1:]) / 2, 1.]
    volume = np.diff(faces)
    storage = np.repeat(theta[:, None], 2, axis=1)
    flow = ColumnWaterFlow(model.x, faces, volume, model.time, storage, storage, np.zeros((6, 1)))
    resistance = .125 / (theta[:-1] * D[:-1]) + .125 / (theta[1:] * D[1:])
    steady = 1 - np.r_[0., resistance.cumsum()] / resistance.sum()
    model.add_species(.8, 'A', D, steady, 1, 'dirichlet', 0, 'dirichlet')
    model.set_water_flow(flow, species='A')
    model.integrate_one_timestep(1)
    np.testing.assert_allclose(model.profiles['A'], steady, rtol=0, atol=1e-14)


@pytest.mark.parametrize('offset', [-1e-7, 0., 1e-7])
def test_variable_face_m_matrix_at_peclet_limit(offset):
    theta, D = np.full(3, .8), np.array([3., 2., 1.])
    w, dx, h = (2 + offset) * (4 / 3), 1., H
    kinds = ('dirichlet', 'dirichlet')
    AL, AR = assemble(theta, D, w, kinds, h, dx)
    diagnostics = ds.transport_diagnostics(AL, AR, theta, D, w, *kinds, h, dx)
    assert diagnostics.peclet == pytest.approx(2 + offset, abs=1e-14, rel=0)
    assert diagnostics.loses_positivity == (offset > 0)


def test_extreme_step_width_with_zero_forcing_stays_finite():
    model = Column(1, .5, H, H, streaming=True)
    model.add_species(.8, 'A', [1e-310, 2e-310, 3e-310], 1, 0, 'flux', 0, 'flux')
    report = model.step(1e308)
    np.testing.assert_allclose(model.state['A'], 1, atol=1e-15, rtol=0)
    assert_closure(report)


@pytest.mark.parametrize('overflow', ['rhs', 'boundary'])
def test_extreme_transport_overflow_rolls_back(overflow):
    model = Column(1, .25, H, H, streaming=True)
    if overflow == 'rhs':
        D, width, flux = np.linspace(1e-310, 2e-310, 5), 1e307, 10.
    else:
        D, width, flux = np.linspace(8e307, 1e308, 5), 1e-311, 0.
    model.add_species(.9, 'A', D, 1 + model.x, flux, 'flux', 0, 'flux')
    before = model.get_state()
    message = 'right-hand side' if overflow == 'rhs' else 'boundary budget'
    with pytest.raises(NumericalInstabilityError, match=message):
        model.step(width)
    assert_bits(model.get_state(), before)
