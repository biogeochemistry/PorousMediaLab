"""Statistical metrics for Calibrator routines
"""

import numpy as np


def filter_nan(s, o):
    """Flatten equal-length inputs and remove pairs containing a NaN."""
    s = np.asarray(s, dtype=float).ravel()
    o = np.asarray(o, dtype=float).ravel()
    if s.size != o.size:
        raise ValueError("Simulated and observed values must have the same length")
    valid = ~(np.isnan(s) | np.isnan(o))
    return s[valid], o[valid]


def percentage_deviation(s, o):
    """Mean absolute percentage deviation (100 times the mean relative error).

    Args:
        s (array-like): Simulated values.
        o (array-like): Observed values.

    Returns:
        float: Mean absolute percentage deviation.

    Raises:
        ValueError: If no valid observations remain or any observed value is zero.
    """
    s, o = filter_nan(s, o)
    if not o.size:
        raise ValueError("Cannot compute percentage deviation: no valid observations")
    if np.any(np.abs(o) < np.finfo(float).tiny):
        raise ValueError("Cannot compute percentage deviation: observed values contain zeros")
    return 100.0 * np.mean(np.abs(s - o) / np.abs(o))


def pc_bias(s, o):
    """Compute percent bias between simulated and observed values.

    Args:
        s (array-like): Simulated values.
        o (array-like): Observed values.

    Returns:
        float: Percent bias.

    Raises:
        ValueError: If the sum of observed values is zero.
    """
    s, o = filter_nan(s, o)
    sum_o = np.sum(o)
    if abs(sum_o) < np.finfo(float).tiny:
        raise ValueError("Cannot compute percent bias: sum of observed values is zero")
    return 100.0 * np.sum(s - o) / sum_o


def apb(s, o):
    """Compute absolute percent bias between simulated and observed values.

    Args:
        s (array-like): Simulated values.
        o (array-like): Observed values.

    Returns:
        float: Absolute percent bias.

    Raises:
        ValueError: If the sum of observed magnitudes is zero.
    """
    s, o = filter_nan(s, o)
    sum_o = np.sum(np.abs(o))
    if sum_o < np.finfo(float).tiny:
        raise ValueError("Cannot compute absolute percent bias: sum of observed magnitudes is zero")
    return 100.0 * np.sum(np.abs(s - o)) / sum_o


def rmse(s, o):
    """Compute root mean squared error.

    Args:
        s (array-like): Simulated values.
        o (array-like): Observed values.

    Returns:
        float: Root mean squared error.
    """
    s, o = filter_nan(s, o)
    return np.sqrt(np.mean((s - o)**2))


def norm_rmse(s, o):
    """Compute root mean squared error normalized by observed standard deviation.

    Args:
        s (array-like): Simulated values.
        o (array-like): Observed values.

    Returns:
        float: Normalized root mean squared error (RMSE divided by observed SD).

    Raises:
        ValueError: If observed values have zero standard deviation.
    """
    s, o = filter_nan(s, o)
    std_o = np.std(o)
    if std_o < np.finfo(float).tiny:
        raise ValueError("Cannot compute normalized RMSE: observed values have zero standard deviation")
    return rmse(s, o) / std_o


def mae(s, o):
    """Compute mean absolute error.

    Args:
        s (array-like): Simulated values.
        o (array-like): Observed values.

    Returns:
        float: Mean absolute error.
    """
    s, o = filter_nan(s, o)
    return np.mean(abs(s - o))


def bias(s, o):
    """Compute mean signed bias (simulated minus observed).

    Args:
        s (array-like): Simulated values.
        o (array-like): Observed values.

    Returns:
        float: Mean bias.
    """
    s, o = filter_nan(s, o)
    return np.mean(s - o)


def NS(s, o):
    """Compute the Nash-Sutcliffe model efficiency coefficient.

    Args:
        s (array-like): Simulated values.
        o (array-like): Observed values.

    Returns:
        float: Nash-Sutcliffe efficiency coefficient.

    Raises:
        ValueError: If observed values have zero variance.
    """
    s, o = filter_nan(s, o)
    denom = np.sum((o - np.mean(o))**2)
    if abs(denom) < np.finfo(float).tiny:
        raise ValueError("Cannot compute Nash-Sutcliffe coefficient: observed values have zero variance")
    return 1 - np.sum((s - o)**2) / denom


def likelihood(s, o, N=5):
    """Compute exponential likelihood metric from squared residuals.

    Args:
        s (array-like): Simulated values.
        o (array-like): Observed values.
        N (float): Scaling parameter (default: 5).

    Returns:
        float: Likelihood value.

    Raises:
        ValueError: If observed values have zero variance.
    """
    s, o = filter_nan(s, o)
    denom = np.sum((o - np.mean(o))**2)
    if abs(denom) < np.finfo(float).tiny:
        raise ValueError("Cannot compute likelihood: observed values have zero variance")
    return np.exp(-N * np.sum((s - o)**2) / denom)


def correlation(s, o):
    """Compute Pearson correlation coefficient.

    Args:
        s (array-like): Simulated values.
        o (array-like): Observed values.

    Returns:
        float: Correlation coefficient, or ``nan`` when no valid pairs remain.
    """
    s, o = filter_nan(s, o)
    if s.size == 0:
        corr = np.nan
    else:
        corr = np.corrcoef(o, s)[0, 1]

    return corr


def index_agreement(s, o):
    """Compute Willmott's index of agreement.

    Args:
        s (array-like): Simulated values.
        o (array-like): Observed values.

    Returns:
        float: Index of agreement.

    Raises:
        ValueError: If the denominator is zero.
    """
    s, o = filter_nan(s, o)
    denom = np.sum((np.abs(s - np.mean(o)) + np.abs(o - np.mean(o)))**2)
    if abs(denom) < np.finfo(float).tiny:
        raise ValueError("Cannot compute index of agreement: denominator is zero")
    ia = 1 - (np.sum((o - s)**2)) / denom
    return ia


def squared_error(s, o):
    """Compute sum of squared errors.

    Args:
        s (array-like): Simulated values.
        o (array-like): Observed values.

    Returns:
        float: Sum of squared errors.
    """
    s, o = filter_nan(s, o)
    return np.sum((s - o)**2)


def coefficient_of_determination(s, o):
    """Compute the coefficient of determination (R-squared).

    Args:
        s (array-like): Simulated values.
        o (array-like): Observed values.

    Returns:
        float: Coefficient of determination.

    Raises:
        ValueError: If observed values have zero variance.
    """
    s, o = filter_nan(s, o)
    ss_res = np.sum((s - o)**2)
    ss_tot = np.sum((o - np.mean(o))**2)
    if abs(ss_tot) < np.finfo(float).tiny:
        raise ValueError("Cannot compute coefficient of determination: observed values have zero variance")
    return 1 - (ss_res / ss_tot)


def rsquared(s, o):
    """Compute the coefficient of determination (R-squared).

    Backward-compatible alias for :func:`coefficient_of_determination`.
    Previously backed by ``sklearn.metrics.r2_score``; scikit-learn was dropped
    as a dependency since the two are mathematically identical for
    well-conditioned inputs.

    Args:
        s (array-like): Simulated values.
        o (array-like): Observed values.

    Returns:
        float: Coefficient of determination.
    """
    return coefficient_of_determination(s, o)
