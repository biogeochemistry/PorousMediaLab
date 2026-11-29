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
    """
    Mean absolute percentage deviation (100 times the mean relative error).
    input:
        s: simulated
        o: observed
    output:
        percent deviation

    Raises:
        ValueError: if no valid observations remain or any observed value is zero
    """
    s, o = filter_nan(s, o)
    if not o.size:
        raise ValueError("Cannot compute percentage deviation: no valid observations")
    if np.any(np.abs(o) < np.finfo(float).tiny):
        raise ValueError("Cannot compute percentage deviation: observed values contain zeros")
    return 100.0 * np.mean(np.abs(s - o) / np.abs(o))


def pc_bias(s, o):
    """
    Percent Bias
    input:
        s: simulated
        o: observed
    output:
        pc_bias: percent bias

    Raises:
        ValueError: if sum of observed values is zero
    """
    s, o = filter_nan(s, o)
    sum_o = np.sum(o)
    if abs(sum_o) < np.finfo(float).tiny:
        raise ValueError("Cannot compute percent bias: sum of observed values is zero")
    return 100.0 * np.sum(s - o) / sum_o


def apb(s, o):
    """
    Absolute Percent Bias
    input:
        s: simulated
        o: observed
    output:
        apb_bias: absolute percent bias

    Raises:
        ValueError: if the sum of observed magnitudes is zero
    """
    s, o = filter_nan(s, o)
    sum_o = np.sum(np.abs(o))
    if sum_o < np.finfo(float).tiny:
        raise ValueError("Cannot compute absolute percent bias: sum of observed magnitudes is zero")
    return 100.0 * np.sum(np.abs(s - o)) / sum_o


def rmse(s, o):
    """
    Root Mean Squared Error
    input:
        s: simulated
        o: observed
    output:
        rmse: root mean squared error
    """
    s, o = filter_nan(s, o)
    return np.sqrt(np.mean((s - o)**2))


def norm_rmse(s, o):
    """
    Normalized to stanard deviation Root Mean Squared Error
    input:
        s: simulated
        o: observed
    output:
        nrmse: normalized root mean squared error: RMSE / mean or SD

    Raises:
        ValueError: if observed values have zero standard deviation
    """
    s, o = filter_nan(s, o)
    std_o = np.std(o)
    if std_o < np.finfo(float).tiny:
        raise ValueError("Cannot compute normalized RMSE: observed values have zero standard deviation")
    return rmse(s, o) / std_o


def mae(s, o):
    """
    Mean Absolute Error
    input:
        s: simulated
        o: observed
    output:
        maes: mean absolute error
    """
    s, o = filter_nan(s, o)
    return np.mean(abs(s - o))


def bias(s, o):
    """
    Bias
    input:
        s: simulated
        o: observed
    output:
        bias: bias
    """
    s, o = filter_nan(s, o)
    return np.mean(s - o)


def NS(s, o):
    """
    Nash-Sutcliffe model efficiency coefficient
    input:
        s: simulated
        o: observed
    output:
        ns: Nash Sutcliffe efficient coefficient

    Raises:
        ValueError: if observed values have zero variance
    """
    s, o = filter_nan(s, o)
    denom = np.sum((o - np.mean(o))**2)
    if abs(denom) < np.finfo(float).tiny:
        raise ValueError("Cannot compute Nash-Sutcliffe coefficient: observed values have zero variance")
    return 1 - np.sum((s - o)**2) / denom


def likelihood(s, o, N=5):
    """
    Likelihood
    input:
        s: simulated
        o: observed
        N: scaling parameter (default 5)
    output:
        L: likelihood

    Raises:
        ValueError: if observed values have zero variance
    """
    s, o = filter_nan(s, o)
    denom = np.sum((o - np.mean(o))**2)
    if abs(denom) < np.finfo(float).tiny:
        raise ValueError("Cannot compute likelihood: observed values have zero variance")
    return np.exp(-N * np.sum((s - o)**2) / denom)


def correlation(s, o):
    """
    correlation coefficient
    input:
        s: simulated
        o: observed
    output:
        corr: correlation coefficient
    """
    s, o = filter_nan(s, o)
    if s.size == 0:
        corr = np.nan
    else:
        corr = np.corrcoef(o, s)[0, 1]

    return corr


def index_agreement(s, o):
    """
    index of agreement
    input:
        s: simulated
        o: observed
    output:
        ia: index of agreement

    Raises:
        ValueError: if denominator is zero
    """
    s, o = filter_nan(s, o)
    denom = np.sum((np.abs(s - np.mean(o)) + np.abs(o - np.mean(o)))**2)
    if abs(denom) < np.finfo(float).tiny:
        raise ValueError("Cannot compute index of agreement: denominator is zero")
    ia = 1 - (np.sum((o - s)**2)) / denom
    return ia


def squared_error(s, o):
    """
    squared error
    input:
        s: simulated
        o: observed
    output:
        se: squared error
    """
    s, o = filter_nan(s, o)
    return np.sum((s - o)**2)


def coefficient_of_determination(s, o):
    """
    coefficient of determination (r-squared)
    input:
        s: simulated
        o: observed
    output:
        r2: coefficient of determination

    Raises:
        ValueError: if observed values have zero variance
    """
    s, o = filter_nan(s, o)
    ss_res = np.sum((s - o)**2)
    ss_tot = np.sum((o - np.mean(o))**2)
    if abs(ss_tot) < np.finfo(float).tiny:
        raise ValueError("Cannot compute coefficient of determination: observed values have zero variance")
    return 1 - (ss_res / ss_tot)


def rsquared(s, o):
    """
    coefficient of determination (r-squared)

    Backward-compatible alias for coefficient_of_determination. Previously backed
    by sklearn's r2_score; scikit-learn was dropped as a dependency since the two
    are mathematically identical for well-conditioned inputs.
    input:
        s: simulated
        o: observed
    output:
        r2: coefficient of determination
    """
    return coefficient_of_determination(s, o)
