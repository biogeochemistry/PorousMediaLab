"""Tests for pH calculation module (Acid, Neutral, System classes)."""

import pytest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import brentq

from porousmedialab.phcalc import Acid, Neutral, System, _water_ph
from tests.physics_helpers import freshwater_pks, mass_action_fractions


class TestNeutral:
    """Tests for the Neutral ion class."""

    def test_neutral_requires_charge(self):
        """Neutral ion must have charge defined."""
        with pytest.raises(ValueError, match="charge.*must be defined"):
            Neutral(conc=0.1)

    def test_neutral_stores_charge(self):
        """Neutral ion should store the charge."""
        ion = Neutral(charge=-1, conc=0.1)
        assert ion.charge == -1
        assert ion.conc == 0.1

    def test_neutral_alpha_always_one(self):
        """Alpha for neutral ion is always 1.0 at any pH."""
        ion = Neutral(charge=1, conc=0.1)
        # Single pH value
        alpha = ion.alpha(7.0)
        assert_allclose(alpha, [[1.0]])

        # Array of pH values
        phs = np.array([1.0, 4.0, 7.0, 10.0, 14.0])
        alphas = ion.alpha(phs)
        assert_allclose(alphas, np.ones((5, 1)))

    def test_neutral_positive_ion(self):
        """Test a positive neutral ion (e.g., K+)."""
        k_plus = Neutral(charge=1, conc=0.05)
        assert k_plus.charge == 1
        assert k_plus.alpha(7.0).shape == (1, 1)

    def test_neutral_negative_ion(self):
        """Test a negative neutral ion (e.g., Cl-)."""
        cl_minus = Neutral(charge=-1, conc=0.1)
        assert cl_minus.charge == -1


class TestAcid:
    """Tests for the Acid class."""

    def test_acid_requires_ka_or_pka(self):
        """Acid must have Ka or pKa defined."""
        with pytest.raises(ValueError, match="Ka or pKa"):
            Acid(charge=0, conc=0.1)

    def test_acid_requires_charge(self):
        """Acid must have charge defined."""
        with pytest.raises(ValueError, match="charge.*must be defined"):
            Acid(pKa=[4.76], conc=0.1)

    def test_acid_accepts_pka_zero(self):
        """pKa=0.0 is a valid (strong) acid: the truthiness check used to treat
        it as 'undefined'. Now handled via `is None` checks."""
        acid = Acid(pKa=0.0, charge=0, conc=0.1)
        assert_allclose(acid.Ka, [1.0], rtol=1e-12)  # Ka = 10**(-0) = 1
        assert_allclose(acid.pKa, [0.0], atol=1e-12)

    def test_acid_accepts_numpy_array_pka(self):
        """A NumPy array of pKa values must not trip the ambiguous-truth-value
        error that the old `not pKa` check raised."""
        acid = Acid(pKa=np.array([2.0, 7.0]), charge=0, conc=0.1)
        assert_allclose(acid.pKa, [2.0, 7.0], rtol=1e-12)

    def test_acid_pka_to_ka_conversion(self):
        """Verify pKa is correctly converted to Ka."""
        acid = Acid(pKa=[4.76], charge=0, conc=0.1)
        expected_ka = 10**(-4.76)
        assert_allclose(acid.Ka, [expected_ka], rtol=1e-10)

    def test_acid_ka_to_pka_conversion(self):
        """Verify Ka is correctly converted to pKa."""
        ka = 1.74e-5  # Acetic acid
        acid = Acid(Ka=[ka], charge=0, conc=0.1)
        expected_pka = -np.log10(ka)
        assert_allclose(acid.pKa, [expected_pka], rtol=1e-10)

    def test_monoprotic_alpha_sum_to_one(self):
        """Alpha fractions must sum to 1.0 for monoprotic acid."""
        acid = Acid(pKa=[4.76], charge=0, conc=0.1)
        for ph in [1.0, 4.0, 4.76, 7.0, 10.0, 14.0]:
            alphas = acid.alpha(ph)
            assert_allclose(alphas.sum(), 1.0, rtol=1e-10)

    def test_polyprotic_alpha_sum_to_one(self):
        """Alpha fractions must sum to 1.0 for polyprotic acid."""
        # Phosphoric acid: H3PO4
        acid = Acid(pKa=[2.148, 7.198, 12.375], charge=0, conc=0.1)
        for ph in [1.0, 4.0, 7.0, 10.0, 14.0]:
            alphas = acid.alpha(ph)
            assert_allclose(alphas.sum(), 1.0, rtol=1e-10)

    def test_alpha_at_pka(self):
        """At pH = pKa, adjacent alpha values should be equal."""
        pka = 4.76
        acid = Acid(pKa=[pka], charge=0, conc=0.1)
        alphas = acid.alpha(pka)
        # At pH = pKa, [HA] = [A-], so alpha0 = alpha1 = 0.5
        assert_allclose(alphas[0], 0.5, rtol=0.01)
        assert_allclose(alphas[1], 0.5, rtol=0.01)

    def test_alpha_low_ph_protonated(self):
        """At very low pH, acid should be fully protonated."""
        acid = Acid(pKa=[4.76], charge=0, conc=0.1)
        alphas = acid.alpha(0.0)  # Very acidic
        # alpha0 (HA) should be close to 1
        assert alphas[0] > 0.99

    def test_alpha_high_ph_deprotonated(self):
        """At very high pH, acid should be fully deprotonated."""
        acid = Acid(pKa=[4.76], charge=0, conc=0.1)
        alphas = acid.alpha(14.0)  # Very basic
        # alpha1 (A-) should be close to 1
        assert alphas[-1] > 0.99

    def test_charge_array_monoprotic(self):
        """Monoprotic acid should have 2 charge states."""
        acid = Acid(pKa=[4.76], charge=0, conc=0.1)
        assert len(acid.charge) == 2
        assert_allclose(acid.charge, [0, -1])

    def test_charge_array_polyprotic(self):
        """Polyprotic acid should have n+1 charge states."""
        acid = Acid(pKa=[2.148, 7.198, 12.375], charge=0, conc=0.1)
        assert len(acid.charge) == 4
        assert_allclose(acid.charge, [0, -1, -2, -3])

    def test_pka_sorting(self):
        """pKa values should be sorted in ascending order."""
        # Pass pKa in wrong order
        acid = Acid(pKa=[12.375, 2.148, 7.198], charge=0, conc=0.1)
        assert acid.pKa[0] < acid.pKa[1] < acid.pKa[2]

    def test_alpha_array_input(self):
        """Alpha should work with array of pH values."""
        acid = Acid(pKa=[4.76], charge=0, conc=0.1)
        phs = np.array([2.0, 4.76, 7.0, 10.0])
        alphas = acid.alpha(phs)
        assert alphas.shape == (4, 2)
        # Each row should sum to 1
        for i in range(4):
            assert_allclose(alphas[i, :].sum(), 1.0, rtol=1e-10)

    def test_carbonic_acid(self):
        """Test carbonic acid (H2CO3) speciation."""
        # pKa1 = 6.35, pKa2 = 10.33
        acid = Acid(pKa=[6.35, 10.33], charge=0, conc=0.001)
        assert len(acid.charge) == 3  # H2CO3, HCO3-, CO3^2-

        # At pH 7, HCO3- should dominate
        alphas = acid.alpha(8.0)
        assert alphas[1] > alphas[0]  # HCO3- > H2CO3
        assert alphas[1] > alphas[2]  # HCO3- > CO3^2-


class TestSystem:
    """Tests for the acid-base System class."""

    def test_pure_water_ph(self):
        """Pure water should have pH close to 7."""
        system = System()
        system.pHsolve(guess=7.0)
        assert_allclose(system.pH, 7.0, atol=0.1)

    def test_strong_acid_ph(self):
        """Strong acid (high conc, low pKa) should give pH less than 7."""
        # The System class minimizes charge balance difference
        # For acids with charge=1 (like NH4+), it's cationic
        # Use charge=0 for neutral acid (like acetic acid)
        strong_acid = Acid(pKa=[1.0], charge=0, conc=0.1)
        system = System(strong_acid)
        system.pHsolve(guess=1.0, tol=1e-8)
        # pH should be acidic (less than 7)
        assert system.pH < 7.0

    def test_weak_acid_ph(self):
        """Weak acid should give pH between 7 and strong acid pH."""
        # 0.1 M acetic acid
        acetic = Acid(pKa=[4.76], charge=0, conc=0.1)
        system = System(acetic)
        system.pHsolve(guess=3.0)
        # pH should be around 2.87 for 0.1 M acetic acid
        assert 2.5 < system.pH < 3.5

    def test_buffer_solution(self):
        """Buffer solution should have pH close to pKa."""
        # Acetate buffer: acetic acid + sodium acetate
        acetic = Acid(pKa=[4.76], charge=0, conc=0.1)
        sodium = Neutral(charge=1, conc=0.05)  # Na+
        # Adding Na+ shifts equilibrium
        system = System(acetic, sodium)
        system.pHsolve(guess=5.0)
        # pH should be close to pKa for buffer
        assert 4.0 < system.pH < 5.5

    def test_charge_balance(self):
        """System should achieve charge balance at solution pH."""
        acid = Acid(pKa=[4.76], charge=0, conc=0.1)
        system = System(acid)
        system.pHsolve()
        # At solution pH, charge balance should be near zero
        diff = system._diff_pos_neg(system.pH)
        assert diff < 1e-4

    def test_guess_estimation(self):
        """Automated guess estimation should work."""
        acid = Acid(pKa=[4.76], charge=0, conc=0.1)
        system = System(acid)
        system.pHsolve(guess_est=True, est_num=100)
        assert hasattr(system, 'pH')
        assert 2.0 < system.pH < 5.0

    def test_multiple_acids(self):
        """System with multiple acids should solve correctly."""
        acetic = Acid(pKa=[4.76], charge=0, conc=0.05)
        phosphoric = Acid(pKa=[2.148, 7.198, 12.375], charge=0, conc=0.01)
        system = System(acetic, phosphoric)
        system.pHsolve(guess=4.0)
        # Should converge to a valid pH
        assert 1.0 < system.pH < 7.0

    def test_diff_pos_neg_array(self):
        """_diff_pos_neg should work with array input."""
        acid = Acid(pKa=[4.76], charge=0, conc=0.1)
        system = System(acid)
        phs = np.linspace(0, 14, 100)
        diffs = system._diff_pos_neg(phs)
        assert len(diffs) == 100
        # Diffs should have a minimum somewhere
        assert diffs.min() < diffs[0]
        assert diffs.min() < diffs[-1]

    def test_convergence_tolerance(self):
        """Solution should respect tolerance setting."""
        acid = Acid(pKa=[4.76], charge=0, conc=0.1)
        system = System(acid)
        system.pHsolve(tol=1e-8)
        diff = system._diff_pos_neg(system.pH)
        assert diff < 1e-4  # Should be within tolerance

    def test_pHsolve_honors_method_argument(self, monkeypatch):
        """The `method` argument must be forwarded to scipy.optimize.minimize
        (previously hardcoded to 'Nelder-Mead')."""
        import porousmedialab.phcalc as phcalc
        captured = {}
        real_minimize = phcalc.spo.minimize

        def spy(fun, x0, *args, **kwargs):
            captured['method'] = kwargs.get('method')
            return real_minimize(fun, x0, *args, **kwargs)

        monkeypatch.setattr(phcalc.spo, 'minimize', spy)
        acid = Acid(pKa=[4.76], charge=0, conc=0.1)
        system = System(acid)
        system.pHsolve(method='Powell', tol=1e-6)
        assert captured['method'] == 'Powell'


class TestAcidBaseIntegration:
    """Integration tests for acid-base calculations."""

    def test_phosphate_buffer(self):
        """Phosphoric acid should satisfy independent electroneutrality."""
        pKa = np.array([2.148, 7.198, 12.375])
        concentration = 0.1
        system = System(Acid(pKa=pKa, charge=0, conc=concentration))
        system.pHsolve(guess=4.0)

        dissociation_products = np.r_[1, np.cumprod(10**(-pKa))]
        charges = np.arange(4)

        def charge_balance(pH):
            h = 10.0**(-pH)
            terms = h**(3 - charges) * dissociation_products
            alphas = terms / terms.sum()
            return h - 1e-14 / h - concentration * (charges @ alphas)

        # The independent reference gives pH 1.631738669604935 on the baseline.
        pH_reference = brentq(charge_balance, 0, 14, xtol=1e-14)
        assert abs(system.pH - pH_reference) < 1e-9
        assert abs(charge_balance(system.pH)) <= 1e-12 * concentration

    def test_henderson_hasselbalch(self):
        """The conjugate-base to acid ratio is 10 raised to pH - pKa."""
        pKa = 4.76
        acid = Acid(pKa=[pKa], charge=0, conc=0.1)
        offsets = np.arange(-2, 3)
        alphas = acid.alpha(pKa + offsets)

        assert_allclose(alphas[:, 1] / alphas[:, 0], 10.0**offsets, rtol=1e-12, atol=0)


class TestScalarSpeciation:
    @pytest.mark.parametrize("scalar", [int, float, np.float64, np.float32, np.int64, np.array])
    def test_numpy_scalar_inputs(self, scalar):
        value = scalar(7)
        neutral = Neutral(charge=0, conc=0.1)
        acid = Acid(pKa=value, charge=0, conc=0.0)
        assert acid.pKa.shape == (1,)
        assert Acid(Ka=value, charge=0).Ka.shape == (1,)
        assert neutral.alpha(value).shape == (1, 1)
        assert acid.alpha(value).shape == (2,)
        system = System(neutral, acid)
        assert np.shape(system._diff_pos_neg(value)) == ()
        system.pHsolve(guess=value)
        assert system.pH == 7.0

    @pytest.mark.parametrize("count", [1, 3])
    def test_array_shapes_preserved(self, count):
        phs = np.linspace(4.0, 8.0, count)
        acid = Acid(pKa=[4.76, 8.0], charge=0, conc=0.1)
        neutral = Neutral(charge=1, conc=0.05)
        assert acid.alpha(phs).shape == ((3,) if count == 1 else (count, 3))
        assert neutral.alpha(phs).shape == (count, 1)
        assert System(acid, neutral)._diff_pos_neg(phs).shape == (count,)

    @pytest.mark.parametrize("pka", [[4.76], [2.148, 7.198, 12.375], [-10, 1.99], [6.35, 10.33]])
    def test_alpha_matches_legacy_formula(self, pka):
        acid = Acid(pKa=pka, charge=0)
        phs = np.linspace(0, 14, 1401)
        h = 10.0**(-phs[:, None])
        powers = np.arange(len(pka), -1, -1)
        weights = h**powers * np.cumprod([1.0, *(10.0**(-np.array(pka)))])
        expected = weights / weights.sum(axis=1, keepdims=True)
        assert_allclose(acid.alpha(phs), expected, atol=1e-13, rtol=0)

    def test_alpha_finite_extreme_ph(self):
        acid = Acid(pKa=np.linspace(-5, 20, 12), charge=0)
        with np.errstate(invalid='raise', over='raise', divide='raise'):
            fractions = acid.alpha(np.linspace(-400, 400, 801))
        assert np.isfinite(fractions).all()
        assert_allclose(fractions.sum(axis=1), 1.0, atol=1e-12, rtol=0)
        assert fractions[0, 0] == fractions[-1, -1] == 1.0

    def test_pka_setter_refreshes_alpha(self):
        acid = Acid(pKa=7, charge=0)
        acid.pKa = [3]
        assert_allclose(acid.alpha(3.0), [0.5, 0.5], rtol=0, atol=1e-14)
        assert_allclose(acid.Ka, [1e-3], rtol=1e-14)

    def test_ka_setter_updates_protonation_states(self):
        acid = Acid(pKa=7, charge=1)
        acid.Ka = [1e-8, 1e-4]
        assert_allclose(acid.pKa, [4, 8], rtol=0, atol=1e-14)
        assert_allclose(acid.charge, [1, 0, -1])
        assert_allclose(acid.alpha(6.0), np.array([0.01, 1, 0.01]) / 1.02, rtol=1e-14)

    @pytest.mark.parametrize("attribute", ["Ka", "pKa", "charge"])
    def test_inplace_constant_mutation_raises(self, attribute):
        acid = Acid(pKa=7, charge=0)
        with pytest.raises(ValueError, match="read-only"):
            getattr(acid, attribute)[0] = 3.0

    def test_charge_reassignment_raises(self):
        acid = Acid(pKa=[4, 8], charge=1)
        with pytest.raises(AttributeError):
            acid.charge = [2, 1, 0]
        assert_allclose(acid.charge, [1, 0, -1], rtol=0, atol=0)

    @pytest.mark.parametrize("charge", [np.inf, np.nan, [1, 0]])
    def test_invalid_charge_raises(self, charge):
        with pytest.raises(ValueError, match="finite scalar"):
            Acid(pKa=4, charge=charge)

    @pytest.mark.parametrize("constants, message", [
        ({"Ka": -1e-5}, "positive"), ({"Ka": 0}, "positive"),
        ({"Ka": float('inf')}, "finite"), ({"Ka": [[[1, 2]]]}, "per-node"),
        ({"pKa": float('nan')}, "finite"), ({"pKa": [[[1, 2]]]}, "per-node"),
        ({"pKa": -400}, "positive Ka"), ({"pKa": 400}, "positive Ka"),
    ])
    def test_invalid_constants_raise(self, constants, message):
        with np.errstate(over='raise', divide='raise', invalid='raise', under='raise'):
            with pytest.raises(ValueError, match=message):
                Acid(charge=0, **constants)


def _decimal_ph(components):
    """Independent 80-digit bisection of the mass-action charge balance."""
    from decimal import Decimal, localcontext

    with localcontext() as context:
        context.prec = 80
        ten = Decimal(10)
        kw = ten**-14
        terms = [
            (tuple(ten**(-Decimal(pka)) for pka in pkas), charge, Decimal(total))
            for pkas, charge, total in components
        ]

        def balance(ph):
            h = ten**(-ph)
            result = h - kw / h
            for constants, charge, total in terms:
                weights = [Decimal(1)]
                for ka in constants:
                    weights.append(weights[-1] * ka / h)
                result += total * sum((charge - k) * w for k, w in enumerate(weights)) / sum(weights)
            return result

        lo, hi = Decimal(-40), Decimal(40)
        for _ in range(265):
            mid = (lo + hi) / 2
            if balance(mid) > 0:
                lo = mid
            else:
                hi = mid
        return float((lo + hi) / 2)


def _make_system(components):
    return System(*(
        Acid(pKa=pkas, charge=charge, conc=total) if pkas else Neutral(charge, total)
        for pkas, charge, total in components
    ))


_PHOSPHATE = (2.148, 7.198, 12.375)


def _seeded_systems():
    rng = np.random.default_rng(60)
    for _ in range(300):
        species = []
        for _ in range(rng.integers(0, 5)):
            if rng.random() < 0.6:
                pka = rng.uniform(-12, 22, rng.integers(1, 5))
                species.append(Acid(pKa=pka, charge=int(rng.integers(-3, 4)), conc=10**rng.uniform(-9, 1)))
            else:
                species.append(Neutral(charge=int(rng.integers(-3, 4)), conc=10**rng.uniform(-9, 1)))
        yield System(*species), rng.uniform(-5, 20)


class TestBracketedPH:
    @pytest.mark.parametrize("species", [
        (), (Acid(pKa=4.76, charge=0, conc=0.0), Neutral(1, 0.0)),
        (Neutral(0, 0.3),), (Neutral(1, 1.0), Neutral(-1, 1.0)),
    ], ids=["water", "zero-totals", "uncharged", "sodium-chloride"])
    def test_closed_form_ph_exact_neutral(self, species):
        system = System(*species)
        system.pHsolve()
        assert system.pH == 7.0

    @pytest.mark.parametrize("charge,total", [
        (-1, 1e-8), (-1, 1e-3), (-1, 10.0), (1, 10.0), (2, 5.0),
        (-1, 1e155), (1, 1e155), (-1, 1e308), (1, 1e308),
    ])
    def test_closed_form_ph(self, charge, total):
        from decimal import Decimal, localcontext

        with localcontext() as context:
            context.prec = 80
            net = Decimal(abs(charge * total))
            kw = Decimal('1e-14')
            hydrogen = (net + (net**2 + 4 * kw).sqrt()) / 2
            if charge > 0:
                hydrogen = kw / hydrogen
            expected = float(-hydrogen.log10())
        system = System(Neutral(charge, total))
        system.pHsolve()
        assert system.pHsolution.success
        assert system.pH == pytest.approx(expected, abs=1e-10, rel=0)

    @pytest.mark.parametrize("components", [
        (((4.76,), 0, 0.1),),
        ((_PHOSPHATE, 0, 0.1),),
        ((_PHOSPHATE, 0, 0.1), ((), 1, 0.1)),
        ((_PHOSPHATE, 0, 0.1), ((), 1, 0.3)),
        (((6.35, 10.33), 0, 1e-3), ((), 2, 1e-2)),
        (((9.25,), 1, 0.1), ((), -1, 0.1)),
        (((9.25,), 1, 0.1),),
        (((-10, 1.99), 0, 0.1),),
        (((13.8,), 1, 0.01),),
        ((tuple(1.0 + 12.0 * k / 19.0 for k in range(20)), 0, 0.05), ((), 1, 0.4)),
        (((), 1, -1e-3),),
        # A dominant neutral species leaves only trace charged fractions.
        (((0.18,), 1, 1.0),),
        (((-2.0, 14.0), 1, 1.0),),
        (((-0.44, -0.43, 0.01, 13.8), 3, 0.13),),
        (((-2.0,), 1, 10.0),),
        (((-5.0,), 1, 100.0),),
    ], ids=[
        "acetic", "phosphoric", "monosodium-phosphate", "trisodium-phosphate",
        "carbonate-calcium", "ammonium-chloride", "ammonia", "sulfuric",
        "sodium-hydroxide", "20-protic", "negative-neutral", "urea", "zwitterion",
        "polyprotic-cation", "concentrated-weak-base", "very-concentrated-weak-base",
    ])
    def test_ph_matches_high_precision_reference(self, components):
        system = _make_system(components)
        system.pHsolve()
        assert system.pHsolution.success
        assert abs(system.pH - _decimal_ph(components)) <= 1e-10

    @pytest.mark.parametrize("components", [
        (((), -1, 1.0), ((), 1, 1.0 + 1e-12)),
        (((), 1, 10.0), ((), -1, 10.0), ((4.76,), 0, 1e-6)),
        (((-10,), 0, 1.0), ((), 1, 1.0)),
    ], ids=["near-canceling-ions", "salt-and-dilute-acid", "strong-acid-and-sodium"])
    def test_ill_conditioned_cases_meet_conditioning_bound(self, components):
        system = _make_system(components)
        system.pHsolve()
        expected = _decimal_ph(components)
        h, oh = 10.0**(-expected), 10.0**(expected - 14.0)
        scale = h + oh + sum(abs(total) * max(abs(charge), abs(charge - len(pkas)))
                             for pkas, charge, total in components)
        _, slope = system._charge_balance(expected, system._concentrations())
        tolerance = 1e-10 + 8 * np.finfo(float).eps * scale / abs(slope)
        assert system.pHsolution.success
        assert abs(system.pH - expected) <= tolerance

    def test_bracket_signs_and_monotonicity(self):
        from scipy.optimize import brentq

        for system, guess in _seeded_systems():
            concs = system._concentrations()
            lo, hi = system._bracket(concs)
            balance, _ = system._charge_balance(np.linspace(lo, hi, 31), concs)
            assert balance[0] > 0 > balance[-1]
            assert np.all(np.diff(balance) < 0)
            expected = brentq(lambda ph: system._charge_balance(ph, concs)[0], lo, hi, xtol=1e-14)
            system.pHsolve(guess=guess)
            assert abs(system.pH - expected) <= 1e-11

    def test_iteration_count_regression(self):
        iterations = []
        for system, guess in _seeded_systems():
            system.pHsolve(guess=guess)
            assert system.pHsolution.success
            iterations.append(system.pHsolution.nit)
        assert np.mean(iterations) <= 8
        assert max(iterations) <= 25

    def test_warm_start_does_not_change_root(self):
        system = _make_system(((_PHOSPHATE, 0, 0.1), ((), 1, 0.15)))
        phs = []
        for guess in [-50, 0, 7, 14, 100, np.nan, np.inf]:
            system.pHsolve(guess=guess)
            assert system.pHsolution.success
            phs.append(system.pH)
        assert max(phs) - min(phs) <= 1e-12

    @pytest.mark.filterwarnings("error")
    def test_tight_tolerance_converges_without_warning(self):
        components = ((_PHOSPHATE, 0, 0.1), ((), 1, 0.15))
        system = _make_system(components)
        system.pHsolve(tol=1e-16)
        assert system.pHsolution.success
        assert abs(system.pH - _decimal_ph(components)) <= 1e-12

    @pytest.mark.parametrize("tol", [0, -1e-5, np.inf, np.nan])
    def test_invalid_tol_raises(self, tol):
        with pytest.raises(ValueError, match="tol must be positive and finite"):
            System().pHsolve(tol=tol)

    @pytest.mark.parametrize("components, guess, tol", [
        ((((10.0,), 0, 1.0),), 0.0, 0.5),
        ((((7.0,) * 10, 0, 1.0),), 7.0, 0.25),
    ], ids=["monoprotic", "polyprotic"])
    def test_coarse_tolerance_bounds_error(self, components, guess, tol):
        # A Newton step shorter than tol does not bound the error far from the root.
        system = _make_system(components)
        system.pHsolve(guess=guess, tol=tol)
        assert system.pHsolution.success
        assert abs(system.pH - _decimal_ph(components)) <= tol

    @pytest.mark.parametrize("species", [
        (Neutral(2, 1e308),), (Neutral(-2, 1e308),),
        (Neutral(1, 1e308), Neutral(1, 1e308)), (Acid(pKa=4, charge=2, conc=1e308),),
    ], ids=["positive-product", "negative-product", "sum", "acid-charge"])
    def test_overflowing_charge_bounds_raise(self, species):
        with np.errstate(all='raise'):
            with pytest.raises(ValueError, match="charge bounds must be finite"):
                System(*species).pHsolve()

    def test_max_iterations_warns_and_returns_estimate(self):
        system = System(Acid(pKa=4.76, charge=0, conc=0.1))
        expected = _decimal_ph((((4.76,), 0, 0.1),))
        with pytest.warns(RuntimeWarning, match="did not converge"):
            estimate, iterations, converged = system._solve_ph(guess=7.0, maxiter=1)
        assert not converged
        assert iterations == 1
        assert abs(estimate[0] - expected) < abs(7.0 - expected)

    def test_negative_acid_concentration_raises(self):
        system = System(Acid(pKa=7, charge=0, conc=-1e-3), Neutral(-1, 5e-4))
        with pytest.raises(ValueError, match="Acid concentrations must be non-negative"):
            system.pHsolve()

    @pytest.mark.parametrize("total", [np.nan, np.inf, -np.inf])
    def test_nonfinite_concentration_raises(self, total):
        with pytest.raises(ValueError, match="concentrations must be finite"):
            System(Neutral(-1, total)).pHsolve()


class TestPHsolveCompatibility:
    def test_pHsolution_fields(self):
        from scipy.optimize import OptimizeResult

        system = System(Neutral(-1, 10.0))
        assert system.pHsolve() is None
        result = system.pHsolution
        assert isinstance(result, OptimizeResult)
        assert result.x.shape == (1,)
        assert isinstance(system.pH, np.float64)
        assert result.x[0] == system.pH
        assert result.fun == pytest.approx(abs(10.0**(-system.pH) - 10.0**(system.pH - 14) - 10),
                                           abs=1e-14, rel=0)
        assert result.success and result.status == 0 and result.message
        assert result.nit > 0 and result.nfev >= result.nit

    @pytest.mark.parametrize("guess_est", [False, True])
    def test_method_argument_is_deprecated(self, guess_est):
        system = System(Acid(pKa=4.76, charge=0, conc=0.1))
        with pytest.warns(DeprecationWarning, match=r"pHsolve\(method"):
            system.pHsolve(guess=np.float32(7), guess_est=guess_est, est_num=100, method='Powell')
        assert system.pHsolution.success
        assert isinstance(system.pH, np.float64)

    def test_guess_est_is_deprecated_noop(self):
        system = System(Acid(pKa=4.76, charge=0, conc=0.1))
        system.pHsolve()
        expected = system.pH
        with pytest.warns(DeprecationWarning, match="guess_est=True"):
            system.pHsolve(guess_est=True, est_num=None)
        assert system.pH == expected

    def test_legacy_failure_warns_instead_of_printing(self, monkeypatch, capsys):
        import porousmedialab.phcalc as phcalc

        def unsuccessful(*args, **kwargs):
            return phcalc.spo.OptimizeResult(x=np.array([7.0]), success=False, message="test failure")

        monkeypatch.setattr(phcalc.spo, "minimize", unsuccessful)
        with pytest.warns(DeprecationWarning, match="deprecated"):
            with pytest.warns(RuntimeWarning, match="Unsuccessful pH optimization: test failure"):
                System().pHsolve(method="Nelder-Mead")
        assert capsys.readouterr() == ("", "")


def test_default_charge_brackets_and_roots_preserve_legacy_bits():
    rng = np.random.default_rng(108)
    q = np.r_[0.0, rng.normal(size=50) * 10.0**rng.uniform(-20, 20, 50)]
    term = np.log10(0.5 * np.abs(q) + 0.5 * np.hypot(q, 2e-7))
    assert_array_equal(_water_ph(q), np.where(q >= 0, 14.0 + term, -term))
    for _ in range(50):
        species = [
            Acid(pKa=[6.35, 10.33], charge=0, conc=10.0**rng.uniform(-10, -1, 25)),
            Acid(pKa=9.25, charge=1, conc=10.0**rng.uniform(-10, -1, 25)),
            Neutral(charge=1, conc=rng.normal(size=25) * 1e-3),
        ]
        legacy = System(*species)
        explicit = System(*species, pKw=14.0, conc_to_molar=1.0)
        legacy.pHsolve()
        explicit.pHsolve()
        assert_array_equal(legacy.pHsolution.x, explicit.pHsolution.x)
        assert legacy.pHsolution.nit == explicit.pHsolution.nit


_FRESHWATER = [
    pytest.param(1, 0, 0.0, 1, id='CO2'),
    pytest.param(2, 0, 2.0, 1, id='NaHCO3'),
    pytest.param(1, 1, 0.0, 2, id='NH3'),
    pytest.param(1, 1, -1.0, 2, id='NH4Cl'),
    pytest.param(1, 0, 0.0, 3, id='H2S'),
    pytest.param(0.5, 0, 0.5, 3, id='NaHS'),
]


def _freshwater_case(temperature, total, charge, bg, pk_index):
    pkw, *pk = freshwater_pks(temperature)
    pka = pk[pk_index - 1]
    acid = Acid(pKa=pka, charge=charge, conc=total)
    return pkw, pka, acid, Neutral(charge=1, conc=bg)


def _water_terms(pH, pkw):
    h = 10.0**(-pH)
    return h, 10.0**(-pkw) / h


@pytest.mark.parametrize('temperature', [0, 5, 15, 25, 30])
@pytest.mark.parametrize('total,charge,bg,pk_index', _FRESHWATER)
def test_freshwater_ph_and_fractions_against_molar_reference(temperature, total, charge, bg, pk_index):
    pkw, pka, acid, ion = _freshwater_case(temperature, total, charge, bg, pk_index)
    scale = 1e-3

    def balance(pH):
        h, oh = _water_terms(pH, pkw)
        fractions = mass_action_fractions(pH, pka)
        charges = charge - np.arange(fractions.size)
        return h - oh + scale * (total * (fractions @ charges) + bg)

    expected = brentq(balance, -2, 16, xtol=1e-15)
    system = System(acid, ion, pKw=pkw, conc_to_molar=scale)
    system.pHsolve()
    assert abs(system.pH - expected) <= 1e-10
    assert_allclose(total * acid.alpha(system.pH),
                    total * mass_action_fractions(expected, pka), rtol=1e-10, atol=0)
    h, oh = _water_terms(system.pH, pkw)
    normalizer = h + oh + scale * (total * max(abs(charge), abs(charge - len(pka))) + abs(bg))
    residual = abs(balance(system.pH))
    assert residual / normalizer <= 1e-10
    assert abs(system.pHsolution.fun - residual) / normalizer <= 1e-14


@pytest.mark.parametrize('temperature', [0, 5])
@pytest.mark.parametrize('total,charge,bg,pk_index', [_FRESHWATER[i] for i in (0, 2, 3, 4, 5)])
def test_cold_unbuffered_cases_expose_scaling_and_pkw_errors(temperature, total, charge, bg, pk_index):
    pkw, _, acid, ion = _freshwater_case(temperature, total, charge, bg, pk_index)
    actual = System(acid, ion, pKw=pkw, conc_to_molar=1e-3)
    unscaled = System(acid, ion, pKw=pkw)
    warm_water = System(acid, ion, conc_to_molar=1e-3)
    for system in (actual, unscaled, warm_water):
        system.pHsolve()
    assert abs(actual.pH - unscaled.pH) >= 1.4
    if (pk_index == 2 and bg == 0) or pk_index == 3 and bg > 0:
        limit = 0.35 if temperature == 5 and bg > 0 else 0.4
        assert actual.pH - warm_water.pH >= limit


def test_pure_water_ph_tracks_dissociation_at_each_node():
    pkw, *_ = freshwater_pks([0, 5, 25, 30])
    water = System(pKw=pkw)
    water.pHsolve()
    assert_allclose(water.pHsolution.x, pkw / 2, atol=1e-14, rtol=0)


@pytest.mark.parametrize('use_ka', [False, True])
def test_per_node_acid_constants_match_scalar_solves(use_ka):
    pkw, carbonate, *_ = freshwater_pks([0, 5, 15, 25, 30])
    constants = {'Ka': 10.0**(-carbonate[:, ::-1])} if use_ka else {'pKa': carbonate[:, ::-1]}
    acid = Acid(charge=0, conc=2.0, **constants)
    system = System(acid, Neutral(charge=1, conc=2.0), pKw=pkw, conc_to_molar=1e-3)
    system.pHsolve()
    scalar_ph = []
    for kw, row in zip(pkw, carbonate):
        scalar = System(Acid(pKa=row, charge=0, conc=2.0), Neutral(charge=1, conc=2.0),
                        pKw=kw, conc_to_molar=1e-3)
        scalar.pHsolve()
        scalar_ph.append(scalar.pH)
    assert_allclose(system.pHsolution.x, scalar_ph, rtol=0, atol=1e-13)
    assert_allclose(acid.alpha(7.5), mass_action_fractions(7.5, carbonate), rtol=1e-12)
    assert Acid(pKa=carbonate[:1], charge=0).alpha(7.5).shape == (1, 3)
    with pytest.raises(ValueError, match="one value per pKa row"):
        acid.alpha([7.5, 8.5])


@pytest.mark.filterwarnings('error::RuntimeWarning')
@pytest.mark.parametrize('total,bg,pka', [
    (0.0, 0.0, [6.5, 10.5]), (1e-15, 0.0, [6.5, 10.5]),
    (2.0, -1000.0, [6.5, 10.5]), (2.0, 1000.0, [6.5, 10.5]),
    (2.0, -1e6, [6.5, 10.5]), (2.0, 1e6, [6.5, 10.5]),
    (1.0, 3.0, [2.15, 7.20, 12.35]),
])
def test_scaled_bracket_handles_dilute_polyprotic_and_extreme_charges(total, bg, pka):
    pkw, *_ = freshwater_pks(0)
    acid = Acid(pKa=pka, charge=0, conc=total)
    system = System(acid, Neutral(charge=1, conc=bg), pKw=pkw, conc_to_molar=1e-3)
    system.pHsolve()
    h, oh = _water_terms(system.pH, pkw)
    alpha = mass_action_fractions(system.pH, pka)
    residual = h - oh + 1e-3 * (bg - total * (alpha @ np.arange(alpha.size)))
    assert system.pHsolution.success
    assert abs(residual) / (h + oh + 1e-3 * (abs(bg) + total * len(pka))) <= 1e-10
    if total < 1e-14:
        assert abs(system.pH - pkw / 2) <= 1e-10


def test_per_node_scaled_charge_derivative():
    pkw, carbonate, *_ = freshwater_pks([0, 15, 30])
    system = System(Acid(pKa=carbonate, charge=0), pKw=pkw, conc_to_molar=1e-3)
    pH = np.array([4.3, 7.5, 10.2])
    totals = [np.array([0.75, 1.5, 3.0])]
    _, derivative = system._charge_balance(pH, totals)
    step = 1e-5
    plus, _ = system._charge_balance(pH + step, totals)
    minus, _ = system._charge_balance(pH - step, totals)
    assert_allclose(derivative, (plus - minus) / (2 * step), rtol=1e-6, atol=0)


@pytest.mark.parametrize('value', [0, -1, np.inf, np.nan, True, np.bool_(False), [1], 1+0j])
def test_system_rejects_invalid_molar_scaling(value):
    with pytest.raises(ValueError, match="conc_to_molar"):
        System(conc_to_molar=value)


@pytest.mark.parametrize('value', [[], [[14]], [14, np.inf], np.nan])
def test_system_rejects_invalid_pkw(value):
    system = System()
    with pytest.raises(ValueError, match="pKw"):
        system.pKw = value
    assert system.pKw == 14.0


@pytest.mark.parametrize('pkw', [[14], [12, 13, 14]])
def test_system_rejects_pkw_vectors_that_do_not_match_the_node_count(pkw):
    system = System(Neutral(charge=1, conc=[0.1, 0.2]), pKw=pkw)
    with pytest.raises(ValueError, match="one value per node"):
        system.pHsolve()
