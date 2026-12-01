"""Tests for statistical metrics module."""

import pytest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from porousmedialab.metrics import (
    filter_nan, percentage_deviation, pc_bias, apb, rmse,
    norm_rmse, mae, bias, NS, likelihood, correlation,
    index_agreement, squared_error, coefficient_of_determination, rsquared
)


class TestFilterNan:
    """Tests for NaN filtering utility."""

    def test_removes_nan_from_observed(self):
        """Verify NaN values in observed data are removed along with corresponding simulated."""
        s = np.array([1, 2, 3, 4, 5])
        o = np.array([1, np.nan, 3, np.nan, 5])
        s_filtered, o_filtered = filter_nan(s, o)

        assert_array_equal(s_filtered, [1, 3, 5])
        assert_array_equal(o_filtered, [1, 3, 5])

    def test_no_nan_unchanged(self):
        """When no NaN present, arrays should be unchanged."""
        s = np.array([1.0, 2.0, 3.0])
        o = np.array([1.1, 2.1, 3.1])
        s_filtered, o_filtered = filter_nan(s, o)

        assert_array_equal(s_filtered, s)
        assert_array_equal(o_filtered, o)

    def test_rejects_unequal_lengths_before_filtering(self):
        with pytest.raises(ValueError, match='same length'):
            filter_nan([1, np.nan], [1])

    def test_flattens_multidimensional(self):
        """Multi-dimensional arrays should be flattened."""
        s = np.array([[1, 2], [3, 4]])
        o = np.array([[1, np.nan], [3, 4]])
        s_filtered, o_filtered = filter_nan(s, o)

        assert s_filtered.ndim == 1
        assert len(s_filtered) == 3


class TestRMSE:
    """Tests for Root Mean Squared Error."""

    def test_perfect_match(self):
        """RMSE should be 0 when simulated equals observed."""
        s = np.array([1.0, 2.0, 3.0, 4.0])
        o = np.array([1.0, 2.0, 3.0, 4.0])
        assert_allclose(rmse(s, o), 0.0)

    def test_known_rmse(self):
        """Test RMSE with known values."""
        s = np.array([1.0, 2.0, 3.0])
        o = np.array([2.0, 3.0, 4.0])
        # Differences: 1, 1, 1 -> squared: 1, 1, 1 -> mean: 1 -> sqrt: 1
        assert_allclose(rmse(s, o), 1.0)

    def test_rmse_is_positive(self):
        """RMSE should always be non-negative."""
        s = np.array([5.0, 10.0, 15.0])
        o = np.array([1.0, 2.0, 3.0])
        assert rmse(s, o) >= 0

    def test_rmse_with_nan(self):
        """RMSE should handle NaN values in observed."""
        s = np.array([1.0, 2.0, 3.0])
        o = np.array([1.0, np.nan, 3.0])
        result = rmse(s, o)
        assert_allclose(result, 0.0)  # Perfect match for non-NaN values


class TestNormRMSE:
    """Tests for Normalized RMSE."""

    def test_normalized_by_std(self):
        """Verify RMSE is normalized by standard deviation of observed."""
        s = np.array([1.0, 2.0, 3.0])
        o = np.array([1.0, 2.0, 3.0])
        result = norm_rmse(s, o)
        assert_allclose(result, 0.0)

    def test_nrmse_unit_std(self):
        """Test with unit standard deviation."""
        s = np.array([0.0, 0.0, 0.0])
        o = np.array([0.0, 1.0, 2.0])  # std = sqrt(2/3)
        r = rmse(s, o)
        expected = r / np.std(o)
        assert_allclose(norm_rmse(s, o), expected)


class TestMAE:
    """Tests for Mean Absolute Error."""

    def test_perfect_match(self):
        """MAE should be 0 when simulated equals observed."""
        s = np.array([1.0, 2.0, 3.0])
        o = np.array([1.0, 2.0, 3.0])
        assert_allclose(mae(s, o), 0.0)

    def test_known_mae(self):
        """Test MAE with known values."""
        s = np.array([1.0, 2.0, 3.0])
        o = np.array([2.0, 4.0, 6.0])
        # Differences: 1, 2, 3 -> mean: 2
        assert_allclose(mae(s, o), 2.0)

    def test_mae_symmetric(self):
        """MAE is symmetric: MAE(s,o) == MAE(o,s)."""
        s = np.array([1.0, 5.0, 10.0])
        o = np.array([2.0, 3.0, 8.0])
        assert_allclose(mae(s, o), mae(o, s))


class TestBias:
    """Tests for mean bias."""

    def test_no_bias(self):
        """Bias should be 0 for identical arrays."""
        s = np.array([1.0, 2.0, 3.0])
        o = np.array([1.0, 2.0, 3.0])
        assert_allclose(bias(s, o), 0.0)

    def test_positive_bias(self):
        """Positive bias when simulated > observed."""
        s = np.array([2.0, 3.0, 4.0])
        o = np.array([1.0, 2.0, 3.0])
        assert bias(s, o) > 0
        assert_allclose(bias(s, o), 1.0)

    def test_negative_bias(self):
        """Negative bias when simulated < observed."""
        s = np.array([1.0, 2.0, 3.0])
        o = np.array([2.0, 3.0, 4.0])
        assert bias(s, o) < 0
        assert_allclose(bias(s, o), -1.0)


class TestPercentBias:
    """Tests for percent bias."""

    def test_no_bias(self):
        """Percent bias should be 0 for identical arrays."""
        s = np.array([1.0, 2.0, 3.0])
        o = np.array([1.0, 2.0, 3.0])
        assert_allclose(pc_bias(s, o), 0.0)

    def test_known_percent_bias(self):
        """Test percent bias with known values."""
        s = np.array([1.0, 2.0, 3.0])  # sum = 6
        o = np.array([2.0, 4.0, 6.0])  # sum = 12
        # pc_bias = 100 * (6-12) / 12 = -50%
        assert_allclose(pc_bias(s, o), -50.0)


class TestAPB:
    """Tests for Absolute Percent Bias."""

    def test_no_difference(self):
        """APB should be 0 for identical arrays."""
        s = np.array([1.0, 2.0, 3.0])
        o = np.array([1.0, 2.0, 3.0])
        assert_allclose(apb(s, o), 0.0)

    def test_known_apb(self):
        """Test APB with known values."""
        s = np.array([1.0, 2.0, 3.0])  # sum_abs_diff = 1+2+3 = 6
        o = np.array([2.0, 4.0, 6.0])  # sum_o = 12
        # apb = 100 * 6 / 12 = 50%
        assert_allclose(apb(s, o), 50.0)


class TestNashSutcliffe:
    """Tests for Nash-Sutcliffe Efficiency."""

    def test_perfect_match(self):
        """NS should be 1.0 for perfect match."""
        s = np.array([1.0, 2.0, 3.0, 4.0])
        o = np.array([1.0, 2.0, 3.0, 4.0])
        assert_allclose(NS(s, o), 1.0)

    def test_ns_mean_predictor(self):
        """NS should be 0 when model is as good as mean of observed."""
        o = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        s = np.full_like(o, np.mean(o))
        assert_allclose(NS(s, o), 0.0)

    def test_ns_worse_than_mean(self):
        """NS should be negative when model is worse than mean."""
        o = np.array([1.0, 2.0, 3.0])
        s = np.array([10.0, 20.0, 30.0])  # Very bad prediction
        assert NS(s, o) < 0

    def test_ns_range(self):
        """NS should be <= 1.0."""
        s = np.random.rand(100)
        o = np.random.rand(100)
        assert NS(s, o) <= 1.0


class TestCorrelation:
    """Tests for correlation coefficient."""

    def test_perfect_positive_correlation(self):
        """Perfect positive correlation should give r=1."""
        s = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        o = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
        assert_allclose(correlation(s, o), 1.0)

    def test_perfect_negative_correlation(self):
        """Perfect negative correlation should give r=-1."""
        s = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        o = np.array([10.0, 8.0, 6.0, 4.0, 2.0])
        assert_allclose(correlation(s, o), -1.0)

    def test_no_correlation(self):
        """Uncorrelated data should give r close to 0."""
        np.random.seed(42)
        s = np.random.rand(1000)
        o = np.random.rand(1000)
        assert abs(correlation(s, o)) < 0.1

    def test_empty_after_filter_returns_nan(self):
        """Correlation should return NaN if all data filtered out."""
        s = np.array([1.0, 2.0])
        o = np.array([np.nan, np.nan])
        assert np.isnan(correlation(s, o))


class TestCoefficientOfDetermination:
    """Tests for R-squared (coefficient of determination)."""

    def test_perfect_match(self):
        """R2 should be 1.0 for perfect match."""
        s = np.array([1.0, 2.0, 3.0, 4.0])
        o = np.array([1.0, 2.0, 3.0, 4.0])
        assert_allclose(coefficient_of_determination(s, o), 1.0)

    def test_r2_mean_predictor(self):
        """R2 should be 0 when predicting mean."""
        o = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        s = np.full_like(o, np.mean(o))
        assert_allclose(coefficient_of_determination(s, o), 0.0, atol=1e-10)

    def test_r2_positive_correlation(self):
        """R2 should be positive for correlated data."""
        np.random.seed(42)
        o = np.random.rand(100) * 10
        s = o + np.random.rand(100) * 0.5  # Add small noise
        r2 = coefficient_of_determination(s, o)
        assert r2 > 0.9  # Should be highly correlated

    def test_r2_matches_residual_and_total_sums_of_squares(self):
        observed = np.array([1.0, 2.0, 3.0, 4.0])
        simulated = np.array([1.0, 2.0, 3.0, 5.0])
        # SS_res = 1, SS_tot = 5, so R² = 1 - 1 / 5.
        assert_allclose(coefficient_of_determination(simulated, observed), 0.8, rtol=1e-15, atol=0)

    def test_rsquared_alias_contract(self):
        observed = np.array([1.0, 2.0, 3.0, 4.0])
        simulated = np.array([1.0, 2.0, 3.0, 5.0])
        assert rsquared(simulated, observed) == coefficient_of_determination(simulated, observed)

    def test_zero_variance_raises(self):
        """Should raise ValueError when observed has zero variance."""
        s = np.array([1.0, 2.0, 3.0])
        o = np.array([5.0, 5.0, 5.0])
        with pytest.raises(ValueError, match="zero variance"):
            coefficient_of_determination(s, o)


class TestSquaredError:
    """Tests for squared error."""

    def test_zero_error(self):
        """Squared error should be 0 for perfect match."""
        s = np.array([1.0, 2.0, 3.0])
        o = np.array([1.0, 2.0, 3.0])
        assert_allclose(squared_error(s, o), 0.0)

    def test_known_squared_error(self):
        """Test squared error with known values."""
        s = np.array([1.0, 2.0, 3.0])
        o = np.array([2.0, 3.0, 4.0])
        # Squared differences: 1, 1, 1 -> sum = 3
        assert_allclose(squared_error(s, o), 3.0)


class TestIndexOfAgreement:
    """Tests for index of agreement."""

    def test_perfect_agreement(self):
        """Index should be 1.0 for perfect match."""
        s = np.array([1.0, 2.0, 3.0, 4.0])
        o = np.array([1.0, 2.0, 3.0, 4.0])
        assert_allclose(index_agreement(s, o), 1.0)

    def test_ia_range(self):
        """Index of agreement should be between 0 and 1."""
        np.random.seed(42)
        s = np.random.rand(100)
        o = np.random.rand(100)
        ia = index_agreement(s, o)
        assert 0 <= ia <= 1


class TestLikelihood:
    """Tests for likelihood function."""

    def test_perfect_match_likelihood(self):
        """Likelihood should be 1.0 for perfect match."""
        s = np.array([1.0, 2.0, 3.0, 4.0])
        o = np.array([1.0, 2.0, 3.0, 4.0])
        assert_allclose(likelihood(s, o), 1.0)

    def test_likelihood_range(self):
        """Likelihood should be between 0 and 1."""
        np.random.seed(42)
        s = np.random.rand(100)
        o = np.random.rand(100)
        L = likelihood(s, o)
        assert 0 <= L <= 1

    def test_likelihood_n_parameter(self):
        """Higher N should give lower likelihood for imperfect match."""
        s = np.array([1.0, 2.0, 3.0])
        o = np.array([1.1, 2.1, 3.1])
        L5 = likelihood(s, o, N=5)
        L10 = likelihood(s, o, N=10)
        assert L10 < L5


class TestPercentageDeviation:
    """Tests for percentage deviation."""

    def test_no_deviation_2d(self):
        """Percentage deviation should be 0 for identical 2D arrays."""
        s = np.array([[1.0, 2.0, 3.0]])
        o = np.array([[1.0, 2.0, 3.0]])
        assert_allclose(percentage_deviation(s, o), 0.0)

    def test_known_deviation_2d(self):
        """Test percentage deviation with known 2D values."""
        s = np.array([[1.0, 2.0]])
        o = np.array([[2.0, 4.0]])
        assert_allclose(percentage_deviation(s, o), 50.0)

    def test_percentage_deviation_1d(self):
        """Test percentage deviation with 1D arrays."""
        s = np.array([1.5, 3.0])
        o = np.array([1.0, 2.0])
        assert_allclose(percentage_deviation(s, o), 50.0)

    def test_zero_observed_raises(self):
        """Should raise ValueError when observed contains zeros."""
        s = np.array([1.0, 2.0])
        o = np.array([0.0, 2.0])
        with pytest.raises(ValueError, match="contain zeros"):
            percentage_deviation(s, o)


class TestInputValidation:
    """Tests for input validation that raises errors on invalid inputs."""

    def test_pc_bias_raises_on_zero_sum(self):
        """Test that pc_bias raises when sum(o) == 0."""
        s = np.array([1.0, 2.0, 3.0])
        o = np.array([0.0, 0.0, 0.0])
        with pytest.raises(ValueError, match="sum of observed.*zero"):
            pc_bias(s, o)

    def test_apb_raises_on_zero_sum(self):
        """Test that apb raises when sum(o) == 0."""
        s = np.array([1.0, 2.0, 3.0])
        o = np.array([0.0, 0.0, 0.0])
        with pytest.raises(ValueError, match="sum of observed.*zero"):
            apb(s, o)

    def test_norm_rmse_raises_on_zero_std(self):
        """Test that norm_rmse raises when std(o) == 0."""
        s = np.array([1.0, 2.0, 3.0])
        o = np.array([5.0, 5.0, 5.0])  # All same value - zero std
        with pytest.raises(ValueError, match="zero standard deviation"):
            norm_rmse(s, o)

    def test_ns_raises_on_constant_observed(self):
        """Test that NS raises when observed values have zero variance."""
        s = np.array([1.0, 2.0, 3.0])
        o = np.array([5.0, 5.0, 5.0])  # All same value - zero variance
        with pytest.raises(ValueError, match="zero variance"):
            NS(s, o)

    def test_likelihood_raises_on_zero_variance(self):
        """Test that likelihood raises when observed values have zero variance."""
        s = np.array([1.0, 2.0, 3.0])
        o = np.array([5.0, 5.0, 5.0])  # All same value - zero variance
        with pytest.raises(ValueError, match="zero variance"):
            likelihood(s, o)

    def test_index_agreement_raises_on_zero_denominator(self):
        """Test that index_agreement raises when denominator is zero."""
        # When s == o and both are constant, denominator becomes zero
        s = np.array([5.0, 5.0, 5.0])
        o = np.array([5.0, 5.0, 5.0])
        with pytest.raises(ValueError, match="denominator is zero"):
            index_agreement(s, o)


class TestMetricArrayInputs:
    def test_python_lists_filter_nan_pairs(self):
        assert_allclose(rmse([2, np.nan, 9], [0, 4, np.nan]), 2)

    def test_apb_uses_observation_magnitudes(self):
        assert_allclose(apb(np.array([0, 2]), np.array([-2, 2])), 50.0)

    def test_percentage_deviation_requires_a_valid_pair(self):
        with pytest.raises(ValueError, match="no valid observations"):
            percentage_deviation(np.array([1]), np.array([np.nan]))
