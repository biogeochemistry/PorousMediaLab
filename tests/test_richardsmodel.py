"""Regression tests for the Richards solver and its boundary conditions."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from porousmedialab import vg
from porousmedialab.column import Column
from porousmedialab.richardsmodel import RichardsConvergenceError, RichardsModel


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


def test_zero_storage_saturated_node_is_solved_conservatively():
    psi = np.full(Z.size, -1.0)
    psi[-1] = 0.0
    model = RichardsModel(Z, DURATION, psi, qBot=0.0,
                          soil_params=dict(vg.HygieneSandstone(), Ss=0.0))
    _solve_without_warnings(model)
    _assert_water_balance(model)
    assert np.all(np.isfinite(model.psi))


def test_richards_equation_rejects_zero_capacity():
    psi = np.full(Z.size, -1.0)
    psi[-1] = 0.0
    pars = dict(vg.HygieneSandstone(), Ss=0.0)
    model = RichardsModel(Z, DURATION, psi, soil_params=pars)
    with pytest.raises(ValueError, match=r"C\(psi\) must be positive"):
        model.RichardsEquation(psi, 0, model.dz, model.n, pars, model.qTop, None, None, None)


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


CELIA = dict(thetaR=0.102, thetaS=0.368, alpha=3.35, n=2.0, m=0.5,
             Ks=7.96608, neta=0.5, Ss=0.0)


def _cell_centres(n):
    return (np.arange(n) + 0.5) / n


def _assert_water_balance(model):
    net_input = np.cumsum(np.diff(model.t) * (model.q[:, 0] - model.q[:, -1]))
    water = model.water_storage()
    assert np.max(np.abs(water[1:] - water[0] - net_input)) <= 1e-12 * np.max(np.abs(net_input))


@pytest.mark.parametrize("Ss", [0.0, 1e-6])
@pytest.mark.parametrize("top", ["flux", "head"])
@pytest.mark.parametrize("soil, initial, duration, top_head, top_flux", [
    pytest.param(CELIA, -10.0, 0.25, -0.75, -0.2, id="celia"),
    pytest.param(vg.HygieneSandstone(), -3.0, 0.05, -0.2, -0.5, id="sandstone"),
    pytest.param(vg.BeitNetofaClay(), -10.0, 5.0, -0.1, -0.001, id="clay"),
])
def test_sharp_front_water_balance(soil, initial, duration, top_head, top_flux, top, Ss):
    bc = dict(qTop=top_flux) if top == "flux" else dict(qTop=None, psiTop=top_head)
    z = _cell_centres(40)
    model = RichardsModel(z, np.linspace(0, duration, 6), np.full(z.size, initial),
                          qBot=0.0, soil_params=dict(soil, Ss=Ss), **bc)
    model.solve()
    assert model.water_storage()[-1] - model.water_storage()[0] > 1e-3
    _assert_water_balance(model)


def test_geometric_grid_uses_true_cell_widths():
    z = np.r_[0.01, 0.01 + np.cumsum(np.geomspace(0.02, 0.09, 19))]
    pars = dict(vg.SiltLoamGE3(), Ss=0.0)
    model = RichardsModel(z, 0.5, np.full(z.size, -1.0), qBot=0.0, soil_params=pars)
    model.solve()

    spacing = np.diff(z)
    widths = np.r_[spacing[0], (spacing[:-1] + spacing[1:]) / 2, spacing[-1]]
    assert_allclose(model.dzCell, widths)
    stored = np.dot(widths, np.diff(vg.thetaFun(model.psi, pars), axis=0)[0])
    assert_allclose(stored, 0.005, rtol=1e-12, atol=0)


def test_pressure_head_boundaries_bracket_profile():
    model = RichardsModel(Z, DURATION, np.full(Z.size, -1.0), **MODES["dirichlet_dirichlet"])
    model.solve()
    assert np.all(model.psi[-1] >= model.psiBot)
    assert np.all(model.psi[-1] <= model.psiTop)


@pytest.mark.parametrize("Ss", [0.0, 1e-6])
@pytest.mark.parametrize("grid", ["uniform", "random"])
@pytest.mark.parametrize("boundary", ["no_flux", "head"])
def test_hydrostatic_water_table_is_steady(Ss, grid, boundary):
    z = Z if grid == "uniform" else np.sort(np.random.default_rng(0).uniform(0, 1, 30))
    table = 0.3
    if boundary == "head":
        bottom = z[0] - (z[1] - z[0]) / 2
        top = z[-1] + (z[-1] - z[-2]) / 2
        bc = dict(qTop=None, psiTop=table - top, psiBot=table - bottom)
    else:
        bc = dict(qTop=0.0, qBot=0.0)
    model = RichardsModel(z, 10.0, table - z, soil_params=dict(vg.HygieneSandstone(), Ss=Ss), **bc)
    model.solve()
    assert_allclose(model.psi, np.broadcast_to(table - z, model.psi.shape), rtol=0, atol=1e-12)
    assert_allclose(model.q, 0, rtol=0, atol=1e-14)


def test_unit_gradient_free_drainage_on_nonuniform_grid():
    pars = vg.HygieneSandstone()
    z = np.sort(np.random.default_rng(0).uniform(0, 1, 30))
    flux = -vg.KFun(-0.7, pars)
    model = RichardsModel(z, 10.0, np.full(z.size, -0.7), qTop=flux, soil_params=pars)
    model.solve()
    assert_allclose(model.psi, -0.7, rtol=0, atol=1e-12)
    assert_allclose(model.q, flux, rtol=1e-12)


def _infiltration(z, steps):
    end = 0.05
    model = RichardsModel(z, end, -2.0 + 1.5 * z**2, qTop=None, psiTop=-0.5,
                          psiBot=-2.0, soil_params=CELIA)
    model.solve(dt_initial=end / steps, dt_max=end / steps, time_tol=np.inf)
    assert model.stats["steps"] == steps
    return -model.q[0, -1] * end


def _refinement_order(coarse, medium, fine):
    return np.log2(abs(coarse - medium) / abs(medium - fine))


@pytest.mark.parametrize("stretch", [0.0, 0.4])
def test_spatial_convergence_order(stretch):
    def grid(n):
        xi = _cell_centres(n)
        return xi + stretch * np.sin(2 * np.pi * xi) / (2 * np.pi)

    amounts = [_infiltration(grid(n), 100) for n in (20, 40, 80)]
    assert _refinement_order(*amounts) > 1.8


def test_temporal_convergence_order():
    amounts = [_infiltration(_cell_centres(20), steps) for steps in (25, 50, 100)]
    assert 0.9 < _refinement_order(*amounts) < 1.1


def test_solution_is_invariant_under_unit_conversion():
    lengths, times = 100, 86400
    z = _cell_centres(30)
    t = np.linspace(0, 0.05, 6)
    psi0 = np.full(z.size, -3.0)
    pars = vg.HygieneSandstone()
    converted = dict(pars, alpha=pars["alpha"] / lengths, Ss=pars["Ss"] / lengths,
                     Ks=pars["Ks"] * lengths / times)
    metres = RichardsModel(z, t, psi0, qTop=-0.5, qBot=0.0, soil_params=pars)
    centimetres = RichardsModel(z * lengths, t * times, psi0 * lengths,
                                qTop=-0.5 * lengths / times, qBot=0.0, soil_params=converted)
    metres.solve()
    centimetres.solve()
    assert metres.stats["steps"] == centimetres.stats["steps"]
    assert_allclose(metres.psi, centimetres.psi / lengths, rtol=1e-9, atol=0)


def test_array_output_times_from_nonzero_start():
    t = np.array([2.0, 2.01, 2.03, 2.1])
    model = RichardsModel(Z, t, np.full(Z.size, -1.0))
    model.solve()
    assert_array_equal(model.t, t)
    assert model.psi.shape == (4, 10)
    assert model.q.shape == (3, 11)
    assert_array_equal(model.psi[0], -np.ones(Z.size))
    _assert_water_balance(model)


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("mode", MODES)
def test_small_grids_conserve_water(n, mode):
    z = 0.05 + np.arange(n) * 0.1
    model = RichardsModel(z, 0.01, np.full(n, -1.0), **MODES[mode])
    model.solve()
    assert model.psi.shape == (2, n)
    assert model.q.shape == (1, n + 1)
    _assert_water_balance(model)


@pytest.mark.parametrize("t", [0.0, -1.0, np.nan, [0.0], [0, 0.1, 0.1], [[0, 0.1]]])
def test_invalid_output_times_raise(t):
    with pytest.raises(ValueError, match="output times"):
        RichardsModel(Z, t, np.full(Z.size, -1.0))


@pytest.mark.parametrize("z, psi0, message", [
    ([], [], "1-D"),
    ([[0, 1]], [-1, -1], "1-D"),
    ([0.1, np.nan], [-1, -1], "finite"),
    ([0.1, 0.1], [-1, -1], "strictly increasing"),
    ([0.2, 0.1], [-1, -1], "strictly increasing"),
    (Z, [-1], "psi0"),
    (Z, np.full(Z.size, np.nan), "psi0"),
])
def test_invalid_grid_or_initial_head_raises(z, psi0, message):
    with pytest.raises(ValueError, match=message):
        RichardsModel(z, DURATION, psi0)


@pytest.mark.parametrize("boundary", ["qTop", "qBot", "psiTop", "psiBot"])
@pytest.mark.parametrize("value", [np.inf, [0], "flux", 1j])
def test_invalid_boundary_value_raises(boundary, value):
    with pytest.raises(ValueError, match=boundary):
        RichardsModel(Z, DURATION, np.full(Z.size, -1.0), **{boundary: value})


def test_layered_soil_is_rejected():
    pars = dict(vg.HygieneSandstone(), Ks=np.ones(Z.size))
    with pytest.raises(ValueError, match="parameters must be scalars"):
        RichardsModel(Z, DURATION, np.full(Z.size, -1.0), soil_params=pars)


@pytest.mark.parametrize("name", ["dt_initial", "dt_min", "dt_max", "time_tol", "max_steps"])
@pytest.mark.parametrize("value", [0, -1, np.nan, "small", 1j])
def test_invalid_solver_controls_raise(name, value):
    model = RichardsModel(Z, DURATION, np.full(Z.size, -1.0))
    with pytest.raises(ValueError, match=name):
        model.solve(**{name: value})


def test_substep_budget_raises_and_leaves_initial_state_intact():
    psi0 = np.full(Z.size, -1.0)
    model = RichardsModel(Z, DURATION, psi0)
    with pytest.raises(RichardsConvergenceError, match="More than 1 substeps"):
        model.solve(max_steps=1)
    assert_array_equal(model.psi0, psi0)
    assert not hasattr(model, "q")


def test_saturated_column_needs_pressure_datum_when_storage_is_zero():
    model = RichardsModel(Z, DURATION, np.full(Z.size, 0.1), qTop=0.0, qBot=0.0,
                          soil_params=dict(vg.HygieneSandstone(), Ss=0.0))
    with pytest.raises(ValueError, match="pressure is indeterminate"):
        model.solve()


@pytest.mark.parametrize("n, end", [(1, 0.07), (50, 0.5)])
def test_closed_column_cannot_overfill_when_storage_is_zero(n, end):
    model = RichardsModel(_cell_centres(n), end, np.full(n, -3.0), qTop=-0.5, qBot=0.0,
                          soil_params=dict(vg.HygieneSandstone(), Ss=0.0))
    with pytest.raises(RichardsConvergenceError, match="below dt_min=.*pore space"):
        model.solve()


def test_extremely_dry_sandstone_raises_convergence_error():
    z = _cell_centres(50)
    model = RichardsModel(z, 0.03, np.full(z.size, -100.0), qTop=-1.0, qBot=0.0,
                          soil_params=dict(vg.HygieneSandstone(), Ss=0.0))
    with pytest.raises(RichardsConvergenceError, match=r"No convergence at t=.*below dt_min"):
        model.solve()


def test_dry_sandstone_front_conserves_water():
    z = _cell_centres(50)
    model = RichardsModel(z, 0.03, np.full(z.size, -10.0), qTop=-1.0,
                          soil_params=dict(vg.HygieneSandstone(), Ss=0.0))
    model.solve()
    _assert_water_balance(model)


@pytest.mark.parametrize("Ss", [0.0, 1e-6])
def test_ponding_in_beit_netofa_clay(Ss):
    z = _cell_centres(50)
    model = RichardsModel(z, 5.0, np.full(z.size, -10.0), qTop=None, psiTop=0.05,
                          soil_params=dict(vg.BeitNetofaClay(), Ss=Ss))
    model.solve()
    assert model.psi[-1, -1] > 0
    assert model.stats["steps"] < 1000
    _assert_water_balance(model)


def test_water_table_can_drain_freely_without_elastic_storage():
    z = _cell_centres(50)
    model = RichardsModel(z, 0.05, 0.9 - z, qTop=0.0,
                          soil_params=dict(vg.HygieneSandstone(), Ss=0.0))
    model.solve()
    assert model.q[0, 0] < 0
    _assert_water_balance(model)


def test_dry_boundary_evaporation_agrees_on_refined_grid():
    evaporation = []
    for n in (50, 100):
        z = _cell_centres(n)
        model = RichardsModel(z, 0.5, np.full(n, -0.5), qTop=None, psiTop=-10.0,
                              qBot=0.0, soil_params=dict(vg.HygieneSandstone(), Ss=0.0))
        model.solve()
        evaporation.append(0.5 * model.q[0, -1])
    assert min(evaporation) > 1e-2
    assert_allclose(evaporation[0], evaporation[1], rtol=0.1, atol=0)


@pytest.mark.parametrize("Ss", [0.0, 1e-3])
@pytest.mark.parametrize("grid, length, surface", [
    ("matched", 1.0, None), ("unaligned", 1.0, None), ("subdomain", 0.8, 0.9),
])
def test_column_flow_balance_and_orientation(grid, length, surface, Ss):
    col = Column(length=length, dx=0.05, tend=0.1, dt=0.01)
    z = _cell_centres(40 if grid == "matched" else 37)
    pars = dict(vg.HygieneSandstone(), Ss=Ss)
    model = RichardsModel(z, col.time, np.full(z.size, -3.0), qTop=-0.5,
                          qBot=0.0, soil_params=pars)
    model.solve()
    flow = model.to_column(col, z_surface=surface)
    assert_array_equal(flow.x, col.x)
    assert_array_equal(flow.time, col.time)
    assert flow.theta.shape == flow.storage.shape == (col.N, col.time.size)
    assert flow.q.shape == (col.N + 1, col.time.size - 1)
    assert_allclose(flow.volume.sum(), length)
    assert np.min(flow.theta) >= pars["thetaR"]
    assert np.max(flow.theta) <= pars["thetaS"]
    assert np.max(np.abs(flow.balance_residual())) <= 1e-14
    assert flow.theta[0, -1] > flow.theta[-1, -1]
    if Ss == 0:
        assert_array_equal(flow.storage, flow.theta)
    else:
        assert np.max(np.abs(flow.storage - flow.theta)) > 1e-4
    if surface is None:
        assert_allclose(flow.q[0], -model.q[:, -1], rtol=0, atol=1e-14)
        assert_allclose(flow.q[0], 0.5)


def test_column_flow_requires_solved_model():
    col = Column(length=0.8, dx=0.05, tend=0.1, dt=0.01)
    model = RichardsModel(Z, col.time, np.full(Z.size, -1.0))
    with pytest.raises(ValueError, match=r"Call solve\(\)"):
        model.to_column(col)


@pytest.mark.parametrize("mismatch, message", [
    ("time", "t=column.time"), ("domain", "inside the Richards domain"),
    ("grid", "Column grid x"),
])
def test_column_flow_rejects_mismatched_inputs(mismatch, message):
    col = Column(length=0.8, dx=0.05, tend=0.1, dt=0.01)
    z = Z * 0.5 if mismatch == "domain" else Z
    model = RichardsModel(z, col.time, np.full(z.size, -1.0))
    model.solve()
    if mismatch == "time":
        col.time += 0.01
    elif mismatch == "grid":
        col.x = np.array([0, np.nan])
    with pytest.raises(ValueError, match=message):
        model.to_column(col)


def test_richards_equation_uses_explicit_uniform_grid_and_soil():
    model = RichardsModel([0.1, 0.3, 0.8], 0.1, [-1.0, -1.0, -1.0])
    psi = np.array([-2.0, -1.0])
    dz = 0.4
    top_flux, bottom_flux = -0.1, 0
    K = vg.KFun(psi, CELIA)
    interior_flux = -K.mean() * ((psi[1] - psi[0]) / dz + 1)
    expected = -np.diff([bottom_flux, interior_flux, top_flux]) / (dz * vg.CFun(psi, CELIA))
    rate = model.RichardsEquation(psi, 0, dz, psi.size, CELIA, top_flux, bottom_flux, None, None)
    assert_allclose(rate, expected)


def test_water_table_can_rise_without_elastic_storage():
    z = _cell_centres(20)
    model = RichardsModel(z, 0.5, -1.0 - z, qTop=0.0, psiBot=0.5,
                          soil_params=dict(vg.HygieneSandstone(), Ss=0.0))
    model.solve()
    assert model.q[0, 0] > 0
    assert model.psi[-1, 0] > 0
    _assert_water_balance(model)
