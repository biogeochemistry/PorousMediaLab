"""Regression tests for the Richards solver and its boundary conditions."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from porousmedialab import vg
from porousmedialab.richardsmodel import RichardsModel


Z = np.arange(0.05, 1, 0.1)
DURATION = 0.1

MODES = {
    "flux_free": {"qTop": -0.01},
    "dirichlet_free": {"qTop": None, "psiTop": -0.5},
    "flux_dirichlet": {"qTop": -0.01, "psiBot": -1.0},
    "flux_flux": {"qTop": -0.01, "qBot": 0.0},
    "dirichlet_dirichlet": {"qTop": None, "psiTop": -0.5, "psiBot": -1.5},
    "dirichlet_flux": {"qTop": None, "psiTop": -0.5, "qBot": 0.0},
}


def _solve_without_warnings(model):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.solve()


@pytest.mark.parametrize("mode", MODES)
def test_solve_runs_for_boundary_mode(mode):
    model = RichardsModel(Z, DURATION, np.full(Z.size, -1.0), **MODES[mode])
    _solve_without_warnings(model)

    assert model.psi.shape == (2, Z.size)
    assert np.all(np.isfinite(model.psi))
    assert_array_equal(model.psi0, model.psi[-1])
    if mode == "dirichlet_free":
        assert_allclose(model.psi[-1, -3:], -0.5, rtol=0, atol=1e-3)


@pytest.mark.parametrize("mode", ["no_flux", "dirichlet"])
def test_hydrostatic_equilibrium_is_steady(mode):
    psi = -1.0 - Z
    if mode == "dirichlet":
        half_dz = (Z[1] - Z[0]) / 2
        bc = {"qTop": None, "psiTop": psi[-1] - half_dz, "psiBot": psi[0] + half_dz}
    else:
        bc = {"qTop": 0.0, "qBot": 0.0}
    model = RichardsModel(Z, DURATION, psi, **bc)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rate = model.RichardsEquation(
            psi, 0, model.dz, model.n, model.p,
            model.qTop, model.qBot, model.psiTop, model.psiBot,
        )
    assert np.max(np.abs(rate)) < 1e-9
    _solve_without_warnings(model)
    assert_allclose(model.psi[-1], psi, rtol=0, atol=1e-8)


def test_unit_gradient_free_drainage_is_steady():
    pars = vg.HygieneSandstone()
    psi = np.full(Z.size, -0.7)
    model = RichardsModel(Z, DURATION, psi, qTop=-vg.KFun(-0.7, pars), soil_params=pars)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rate = model.RichardsEquation(
            psi, 0, model.dz, model.n, model.p, model.qTop, None, None, None,
        )
    assert_allclose(rate, 0.0, rtol=0, atol=1e-12)


def test_flux_boundaries_conserve_water():
    pars = dict(vg.HygieneSandstone(), Ss=0.0)
    model = RichardsModel(Z, DURATION, np.full(Z.size, -1.0),
                          qTop=-0.01, qBot=0.0, soil_params=pars)
    _solve_without_warnings(model)
    theta = vg.thetaFun(model.psi, pars)
    water_change = np.sum(theta[-1] - theta[0]) * model.dz
    assert_allclose(water_change, (model.qBot - model.qTop) * DURATION,
                    rtol=1e-5, atol=0)


@pytest.mark.parametrize("bc", [{"qTop": None}, {"qTop": [], "psiTop": []}])
def test_missing_top_boundary_raises(bc):
    with pytest.raises(ValueError, match="Top boundary"):
        RichardsModel(Z, DURATION, np.full(Z.size, -1.0), **bc)


def test_missing_top_boundary_after_reassignment_raises():
    model = RichardsModel(Z, DURATION, np.full(Z.size, -1.0))
    model.qTop = None
    with pytest.raises(ValueError, match="Top boundary"):
        model.solve()


@pytest.mark.parametrize(
    "soil_params",
    [
        pytest.param(dict(vg.HygieneSandstone(), n=1.0), id="n_one"),
        pytest.param(dict(vg.HygieneSandstone(), alpha=0.0), id="zero_alpha"),
        pytest.param(dict(vg.HygieneSandstone(), Ks=0.0), id="zero_ks"),
        pytest.param(dict(vg.HygieneSandstone(), thetaS=vg.HygieneSandstone()["thetaR"]),
                     id="theta_s_equals_theta_r"),
        pytest.param(dict(vg.HygieneSandstone(), Ss=-1.0), id="negative_storage"),
        pytest.param(dict(vg.HygieneSandstone(), n=np.nan), id="n_nan"),
        pytest.param({"n": 2.0}, id="partial_dict"),
    ],
)
def test_invalid_soil_params_raise(soil_params):
    with pytest.raises(ValueError, match="van Genuchten"):
        RichardsModel(Z, DURATION, np.full(Z.size, -1.0), soil_params=soil_params)


def test_zero_storage_saturated_node_raises():
    psi = np.full(Z.size, -1.0)
    psi[-1] = 0.0
    model = RichardsModel(Z, DURATION, psi, soil_params=dict(vg.HygieneSandstone(), Ss=0.0))
    with pytest.raises(ValueError, match="C\\(psi\\) must be positive"):
        _solve_without_warnings(model)


def test_zero_storage_unsaturated_runs():
    model = RichardsModel(Z, DURATION, np.full(Z.size, -1.0),
                          soil_params=dict(vg.HygieneSandstone(), Ss=0.0))
    _solve_without_warnings(model)
    assert np.all(np.isfinite(model.psi))


def test_single_node_grid():
    model = RichardsModel(np.array([0.5]), DURATION, np.array([-1.0]))
    _solve_without_warnings(model)
    assert model.psi.shape == (2, 1)
    assert np.all(np.isfinite(model.psi))
