"""Tests for Van Genuchten soil hydraulic functions."""

import pytest
import numpy as np
from numpy.testing import assert_allclose

from porousmedialab.vg import (
    thetaFun, CFun, KFun, storageFun, _create_soil_params, _dKFun,
    HygieneSandstone, TouchetSiltLoam, SiltLoamGE3,
    GuelphLoamDrying, GuelphLoamWetting, BeitNetofaClay
)


class TestThetaFun:
    """Tests for the water content function theta(psi)."""

    def test_saturated_at_zero_suction(self, van_genuchten_pars):
        """At psi >= 0, soil should be saturated (theta = thetaS)."""
        pars = van_genuchten_pars
        theta = thetaFun(0.0, pars)
        assert_allclose(theta, pars['thetaS'])

    def test_saturated_at_positive_pressure(self, van_genuchten_pars):
        """At positive psi (ponded), soil should be saturated."""
        pars = van_genuchten_pars
        theta = thetaFun(1.0, pars)
        assert_allclose(theta, pars['thetaS'])

    def test_decreasing_with_suction(self, van_genuchten_pars):
        """Water content should decrease with increasing suction (more negative psi)."""
        pars = van_genuchten_pars
        theta_0 = thetaFun(0.0, pars)
        theta_1 = thetaFun(-1.0, pars)
        theta_5 = thetaFun(-5.0, pars)
        assert theta_0 >= theta_1 >= theta_5

    def test_approaches_residual(self, van_genuchten_pars):
        """At very dry conditions, theta should approach thetaR."""
        pars = van_genuchten_pars
        theta = thetaFun(-1000.0, pars)
        # Should be close to thetaR but not less
        assert theta >= pars['thetaR']
        assert theta < pars['thetaS']

    def test_between_residual_and_saturated(self, van_genuchten_pars):
        """Theta should always be between thetaR and thetaS."""
        pars = van_genuchten_pars
        psi_values = np.linspace(-100, 10, 50)
        for psi in psi_values:
            theta = thetaFun(psi, pars)
            assert pars['thetaR'] <= theta <= pars['thetaS']

    def test_vectorized_input(self, van_genuchten_pars):
        """Function should work with array input."""
        pars = van_genuchten_pars
        psi = np.array([-10, -5, -1, 0, 1])
        theta = thetaFun(psi, pars)
        assert len(theta) == 5


class TestCFun:
    """Tests for the specific moisture capacity C(psi)."""

    def test_capacity_at_saturation(self, van_genuchten_pars):
        """Capacity at saturation should equal Ss (specific storage)."""
        pars = van_genuchten_pars
        # At saturation (Se=1), C should be dominated by Ss term
        C = CFun(0.0, pars)
        # For saturated conditions, Se=1 so first term is 1*Ss
        # Second term involves dSe/dh which is 0 at saturation
        assert_allclose(C, pars['Ss'], rtol=0.01)

    def test_capacity_positive(self, van_genuchten_pars):
        """Specific capacity should always be positive."""
        pars = van_genuchten_pars
        psi_values = np.linspace(-100, 0, 50)
        for psi in psi_values:
            C = CFun(psi, pars)
            assert C >= 0

    def test_capacity_vectorized(self, van_genuchten_pars):
        """Function should work with array input."""
        pars = van_genuchten_pars
        psi = np.array([-10, -5, -1, 0])
        C = CFun(psi, pars)
        assert len(C) == 4


class TestKFun:
    """Tests for the hydraulic conductivity K(psi)."""

    def test_saturated_conductivity(self, van_genuchten_pars):
        """At saturation, K should equal Ks."""
        pars = van_genuchten_pars
        K = KFun(0.0, pars)
        assert_allclose(K, pars['Ks'])

    def test_saturated_conductivity_positive_psi(self, van_genuchten_pars):
        """At positive psi, K should still equal Ks."""
        pars = van_genuchten_pars
        K = KFun(1.0, pars)
        assert_allclose(K, pars['Ks'])

    def test_decreasing_with_suction(self, van_genuchten_pars):
        """K should decrease with increasing suction."""
        pars = van_genuchten_pars
        K_0 = KFun(0.0, pars)
        K_1 = KFun(-1.0, pars)
        K_5 = KFun(-5.0, pars)
        assert K_0 >= K_1 >= K_5

    def test_positive_conductivity(self, van_genuchten_pars):
        """K should always be positive."""
        pars = van_genuchten_pars
        psi_values = np.linspace(-100, 10, 50)
        for psi in psi_values:
            K = KFun(psi, pars)
            assert K >= 0

    def test_k_less_than_ks(self, van_genuchten_pars):
        """Unsaturated K should be less than or equal to Ks."""
        pars = van_genuchten_pars
        psi_values = np.linspace(-100, 0, 50)
        for psi in psi_values:
            K = KFun(psi, pars)
            assert K <= pars['Ks'] * 1.001  # Small tolerance

    def test_vectorized_input(self, van_genuchten_pars):
        """Function should work with array input."""
        pars = van_genuchten_pars
        psi = np.array([-10, -5, -1, 0, 1])
        K = KFun(psi, pars)
        assert len(K) == 5


class TestSoilPresets:
    """Tests for predefined soil parameter sets."""

    def test_hygiene_sandstone_parameters(self):
        """HygieneSandstone should return valid parameters."""
        pars = HygieneSandstone()
        assert pars['thetaR'] < pars['thetaS']
        assert pars['alpha'] > 0
        assert pars['n'] > 1
        assert pars['Ks'] > 0
        assert 'm' in pars
        assert_allclose(pars['m'], 1 - 1 / pars['n'])

    def test_touchet_silt_loam_parameters(self):
        """TouchetSiltLoam should return valid parameters."""
        pars = TouchetSiltLoam()
        assert pars['thetaR'] < pars['thetaS']
        assert pars['n'] > 1
        assert_allclose(pars['m'], 1 - 1 / pars['n'])

    def test_silt_loam_ge3_parameters(self):
        """SiltLoamGE3 should return valid parameters."""
        pars = SiltLoamGE3()
        assert pars['thetaR'] < pars['thetaS']
        assert pars['n'] > 1
        assert_allclose(pars['m'], 1 - 1 / pars['n'])

    def test_guelph_loam_drying_parameters(self):
        """GuelphLoamDrying should return valid parameters."""
        pars = GuelphLoamDrying()
        assert pars['thetaR'] < pars['thetaS']
        assert pars['n'] > 1
        assert_allclose(pars['m'], 1 - 1 / pars['n'])

    def test_guelph_loam_wetting_parameters(self):
        """GuelphLoamWetting should return valid parameters."""
        pars = GuelphLoamWetting()
        assert pars['thetaR'] < pars['thetaS']
        assert pars['n'] > 1
        assert_allclose(pars['m'], 1 - 1 / pars['n'])

    def test_beit_netofa_clay_parameters(self):
        """BeitNetofaClay should return valid parameters."""
        pars = BeitNetofaClay()
        assert pars['thetaR'] <= pars['thetaS']
        assert pars['n'] > 1
        assert_allclose(pars['m'], 1 - 1 / pars['n'])

    def test_hysteresis(self):
        """Drying and wetting curves should differ (hysteresis)."""
        pars_dry = GuelphLoamDrying()
        pars_wet = GuelphLoamWetting()
        # Alpha typically differs between drying and wetting
        assert pars_dry['alpha'] != pars_wet['alpha']
        # thetaS may also differ
        assert pars_dry['thetaS'] != pars_wet['thetaS']


class TestVanGenuchtenPhysics:
    """Physical consistency tests for Van Genuchten model."""

    def test_m_n_relationship(self, van_genuchten_pars):
        """Verify m = 1 - 1/n relationship."""
        pars = van_genuchten_pars
        expected_m = 1 - 1 / pars['n']
        assert_allclose(pars['m'], expected_m)

    def test_effective_saturation_range(self, van_genuchten_pars):
        """Effective saturation should be between 0 and 1."""
        pars = van_genuchten_pars
        psi_values = np.linspace(-100, 10, 100)
        for psi in psi_values:
            theta = thetaFun(psi, pars)
            Se = (theta - pars['thetaR']) / (pars['thetaS'] - pars['thetaR'])
            assert 0 <= Se <= 1.001  # Small tolerance

    def test_water_retention_monotonic(self, van_genuchten_pars):
        """Water retention curve should be monotonically increasing with psi."""
        pars = van_genuchten_pars
        psi = np.linspace(-50, 0, 100)
        theta = thetaFun(psi, pars)
        # Check monotonicity
        differences = np.diff(theta)
        assert np.all(differences >= -1e-10)  # Allow small numerical errors

    def test_conductivity_decreases_orders_of_magnitude(self, van_genuchten_pars):
        """K can decrease by several orders of magnitude."""
        pars = van_genuchten_pars
        K_sat = KFun(0.0, pars)
        K_dry = KFun(-50.0, pars)
        # K should decrease significantly
        assert K_dry < K_sat / 10  # At least one order of magnitude


class TestCreateSoilParams:
    """Tests for the _create_soil_params helper."""

    def test_returns_all_required_keys(self):
        """Helper should return dict with all 8 required keys."""
        pars = _create_soil_params(0.1, 0.4, 0.5, 2.0, 1.0)
        required_keys = {'thetaR', 'thetaS', 'alpha', 'n', 'm', 'Ks', 'neta', 'Ss'}
        assert set(pars.keys()) == required_keys

    def test_computes_m_correctly(self):
        """Helper should compute m = 1 - 1/n."""
        pars = _create_soil_params(0.1, 0.4, 0.5, 2.0, 1.0)
        assert_allclose(pars['m'], 1 - 1 / 2.0)

    def test_default_neta_and_ss(self):
        """Helper should use default neta=0.5 and Ss=1e-6."""
        pars = _create_soil_params(0.1, 0.4, 0.5, 2.0, 1.0)
        assert pars['neta'] == 0.5
        assert pars['Ss'] == 1e-6

    def test_custom_neta_and_ss(self):
        """Helper should accept custom neta and Ss."""
        pars = _create_soil_params(0.1, 0.4, 0.5, 2.0, 1.0, neta=0.8, Ss=1e-4)
        assert pars['neta'] == 0.8
        assert pars['Ss'] == 1e-4


class TestRichardsModelUsesVg:
    """Test that RichardsModel uses vg module functions (not local copies)."""

    def test_richardsmodel_no_local_vg_functions(self):
        """RichardsModel should not define its own thetaFun/CFun/KFun."""
        import inspect
        from porousmedialab.richardsmodel import RichardsModel
        source = inspect.getsource(RichardsModel)
        assert 'def thetaFun' not in source
        assert 'def CFun' not in source
        assert 'def KFun' not in source

    def test_richardsmodel_can_instantiate(self):
        """RichardsModel should instantiate without errors."""
        from porousmedialab.richardsmodel import RichardsModel
        z = np.arange(0.05, 5, 0.1)
        psi0 = np.ones(z.size) * -2.0
        model = RichardsModel(z, 1.0, psi0)
        assert model.n == z.size

    def test_richardsmodel_preserves_constructor_arguments(self):
        """Boundary arguments should not be overwritten by defaults."""
        from porousmedialab.richardsmodel import RichardsModel
        z = np.arange(0.05, 5, 0.1)
        psi0 = np.ones(z.size) * -2.0
        model = RichardsModel(
            z, 1.0, psi0,
            qTop=-0.02,
            qBot=0.01,
            psiTop=-1.0,
            psiBot=-3.0)

        assert model.qTop == -0.02
        assert model.qBot == 0.01
        assert model.psiTop == -1.0
        assert model.psiBot == -3.0
        assert_allclose(model.dz, 0.1)


@pytest.mark.parametrize(
    "soil",
    [HygieneSandstone, BeitNetofaClay, SiltLoamGE3,
     pytest.param(lambda: dict(SiltLoamGE3(), n=3.0, m=1 / 3), id="general_m")],
)
def test_capacity_matches_finite_difference_of_theta(soil):
    pars = soil()
    psi = -np.logspace(-2, 1.3, 50)
    h = 1e-5 * np.abs(psi)
    theta = thetaFun(psi, pars)
    saturation = (theta - pars["thetaR"]) / (pars["thetaS"] - pars["thetaR"])
    derivative = (thetaFun(psi + h, pars) - thetaFun(psi - h, pars)) / (2 * h)
    assert_allclose(CFun(psi, pars), saturation * pars["Ss"] + derivative,
                    rtol=1e-4, atol=1e-8)


def test_capacity_near_saturation_matches_closed_form():
    pars = BeitNetofaClay()
    psi = -1e-12
    alpha, n, m = pars["alpha"], pars["n"], pars["m"]
    x = alpha * abs(psi)
    saturation = (1 + x**n)**(-m)
    derivative = alpha * m * n * x**(n - 1) * (1 + x**n)**(-m - 1)
    expected = saturation * pars["Ss"] + (pars["thetaS"] - pars["thetaR"]) * derivative
    assert_allclose(CFun(psi, pars), expected, rtol=1e-12, atol=0)


def test_zero_storage_gives_zero_capacity_when_saturated():
    actual = CFun([0, 1], dict(HygieneSandstone(), Ss=0.0))
    np.testing.assert_array_equal(actual, [0.0, 0.0])


def test_conductivity_dry_limit_matches_asymptote():
    pars = HygieneSandstone()
    psi = np.array([-20.0, -50.0, -1000.0])
    w = (pars["alpha"] * np.abs(psi))**pars["n"]
    saturation = (1 + w)**(-pars["m"])
    expected = pars["Ks"] * saturation**pars["neta"] * (pars["m"] / (1 + w))**2
    actual = KFun(psi, pars)
    assert np.all(actual > 0)
    assert_allclose(actual, expected, rtol=1e-10, atol=0)


@pytest.mark.parametrize("soil", [BeitNetofaClay, SiltLoamGE3])
def test_conductivity_saturated_limit_matches_closed_form(soil):
    pars = soil()
    psi = -np.logspace(-12, -3, 10)
    w = (pars["alpha"] * np.abs(psi))**pars["n"]
    saturation = (1 + w)**(-pars["m"])
    expected = pars["Ks"] * saturation**pars["neta"] * (1 - (w / (1 + w))**pars["m"])**2
    assert_allclose(KFun(psi, pars), expected, rtol=1e-12, atol=0)


def test_conductivity_is_monotone_and_bounded():
    pars = HygieneSandstone()
    dry = KFun(-np.logspace(0, 3, 31), pars)
    assert np.all((dry >= 0) & (dry <= pars["Ks"]))
    assert np.all(np.diff(dry) < 0)
    np.testing.assert_array_equal(KFun([0.0, 1.0], pars), [pars["Ks"]] * 2)


@pytest.mark.parametrize("overrides", [{}, {"neta": 0.0}, {"Ss": 0.0}],
                         ids=["default", "zero_neta", "zero_storage"])
def test_extreme_psi_no_warnings(van_genuchten_pars, overrides):
    import warnings

    pars = dict(van_genuchten_pars, **overrides)
    psi = np.array([0.0, -0.0, -1e-320, -1e308, -np.inf, np.inf, np.nan])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for fun in (thetaFun, CFun, KFun):
            result = fun(psi, pars)
            assert np.all(np.isfinite(result[:-1]))
            assert np.isnan(result[-1])


@pytest.mark.parametrize("fun", [thetaFun, CFun, KFun])
def test_scalar_and_array_return_types(fun, van_genuchten_pars):
    scalar = fun(-1.0, van_genuchten_pars)
    array = fun(np.array([-1.0]), van_genuchten_pars)
    assert isinstance(scalar, np.float64)
    assert isinstance(array, np.ndarray) and array.shape == (1,)


@pytest.mark.parametrize(
    "name, value",
    [
        ("n", 0.0), ("n", 1.0), ("n", np.inf), ("n", np.nan),
        ("alpha", 0.0), ("Ks", 0.0), ("Ks", np.inf),
        ("thetaS", 0.1), ("thetaR", -0.1), ("Ss", -1.0),
    ],
)
def test_create_soil_params_rejects_unphysical_parameters(name, value):
    params = dict(thetaR=0.1, thetaS=0.4, alpha=0.5, n=2.0, Ks=1.0)
    params[name] = value
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        _create_soil_params(**params)


def test_setpars_rejects_zero_n_before_computing_m(monkeypatch):
    from porousmedialab.vg import setpars

    values = iter(["0.1", "0.4", "0.5", "0", "1.0", "0.5", "1e-6"])
    monkeypatch.setattr("builtins.input", lambda _: next(values))
    with pytest.raises(ValueError, match=r"\bn\b"):
        setpars()


def test_storage_derivative_is_moisture_capacity(van_genuchten_pars):
    pars = dict(van_genuchten_pars, Ss=0.01)
    psi = np.array([-3.0, -1.2, -0.5, -0.02, 0.25])
    step = 1e-5
    derivative = (storageFun(psi + step, pars) - storageFun(psi - step, pars)) / (2 * step)
    assert_allclose(derivative, CFun(psi, pars), rtol=1e-6, atol=0)


def test_storage_matches_closed_form_at_n_equal_two(van_genuchten_pars):
    pars = dict(van_genuchten_pars, n=2.0, m=0.5, alpha=3.35, Ss=0.1)
    psi = -np.logspace(-3, 6, 50)
    theta = pars["thetaR"] + (pars["thetaS"] - pars["thetaR"]) / np.hypot(1, pars["alpha"] * psi)
    elastic = pars["Ss"] * np.arcsinh(pars["alpha"] * psi) / pars["alpha"]
    assert_allclose(storageFun(psi, pars), theta + elastic, rtol=1e-13, atol=0)


@pytest.mark.parametrize("soil", [
    HygieneSandstone(), BeitNetofaClay(), dict(SiltLoamGE3(), m=1 / 3),
    dict(SiltLoamGE3(), n=1.001, m=2.0),
])
def test_storage_matches_quadrature(soil):
    from scipy.integrate import quad

    pars = dict(soil, Ss=0.02)
    alpha, n, m = pars["alpha"], pars["n"], pars["m"]
    def effective_saturation(head):
        return (1 + (alpha * abs(head))**n)**-m

    for psi in (-0.01, -1.0, -30.0):
        integral, _ = quad(effective_saturation, 0, psi, epsrel=1e-12, epsabs=0)
        expected = thetaFun(psi, pars) + pars["Ss"] * integral
        assert_allclose(storageFun(psi, pars), expected, rtol=1e-10, atol=0)


def test_storage_without_elasticity_equals_water_content(van_genuchten_pars):
    pars = dict(van_genuchten_pars, Ss=0.0)
    psi = np.array([[-np.inf, -1.0], [0.0, np.inf]])
    np.testing.assert_array_equal(storageFun(psi, pars), thetaFun(psi, pars))


@pytest.mark.parametrize("neta", [0.0, 0.5])
def test_conductivity_derivative_matches_central_difference(neta, van_genuchten_pars):
    pars = dict(van_genuchten_pars, neta=neta)
    psi = -np.logspace(-2, 1, 30)
    step = 1e-5 * np.abs(psi)
    expected = (KFun(psi + step, pars) - KFun(psi - step, pars)) / (2 * step)
    assert_allclose(_dKFun(psi, pars), expected, rtol=1e-6, atol=0)


@pytest.mark.parametrize("pars", [HygieneSandstone(), dict(BeitNetofaClay(), neta=0.0)])
def test_storage_and_conductivity_derivative_at_extreme_heads(pars):
    import warnings

    psi = np.array([0.0, -0.0, -1e-320, -1e308, -np.inf, np.inf, np.nan])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        storage = storageFun(psi, pars)
        derivative = _dKFun(psi, pars)
    assert np.all(np.isfinite(storage[:4]))
    assert np.isposinf(storage[5])
    assert np.isnan(storage[6])
    if pars["m"] * pars["n"] <= 1:
        assert np.isneginf(storage[4])
    else:
        assert np.isfinite(storage[4])
    assert np.all(np.isfinite(derivative[:6]))
    np.testing.assert_array_equal(derivative[[0, 1, 4, 5]], 0)
    assert np.isnan(derivative[6])
