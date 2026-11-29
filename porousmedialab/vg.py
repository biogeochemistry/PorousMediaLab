# These are the van Genuchten (1980) equations
# The input is matric potential, psi and the hydraulic parameters.
# psi can be a scalar or an array.
import numpy as np


_REQUIRED_KEYS = ('thetaR', 'thetaS', 'alpha', 'n', 'm', 'Ks', 'neta', 'Ss')


def _check_lower_bound(name, value, lower, strict=True):
    values = np.asarray(value, dtype=float)
    above_bound = values > lower if strict else values >= lower
    if not np.all(np.isfinite(values) & above_bound):
        relation = ">" if strict else ">="
        raise ValueError(f"van Genuchten {name} must be finite and {relation} {lower}.")


def _validate_params(pars):
    """Raise ValueError unless the required van Genuchten parameters are physical."""
    missing = [key for key in _REQUIRED_KEYS if key not in pars]
    if missing:
        raise ValueError(f"Missing van Genuchten parameters: {', '.join(missing)}.")

    for name, lower in (('n', 1.0), ('alpha', 0.0), ('m', 0.0), ('Ks', 0.0)):
        _check_lower_bound(name, pars[name], lower)
    for name in ('thetaR', 'Ss'):
        _check_lower_bound(name, pars[name], 0.0, strict=False)
    if not np.all(np.isfinite(pars['neta'])):
        raise ValueError("van Genuchten neta must be finite.")

    theta_s = np.asarray(pars['thetaS'], dtype=float)
    if not np.all(np.isfinite(theta_s) & (theta_s > pars['thetaR'])):
        raise ValueError("van Genuchten thetaS must be finite and greater than thetaR.")
    return pars


def _log_vg_terms(psi, pars):
    """Compute shared log-space terms and effective saturation."""
    psi = np.asarray(psi, dtype=float)
    saturated = psi >= 0.0
    log_x = np.log(pars['alpha']) + np.log(np.where(saturated, 1.0, -psi))
    log_xn = pars['n'] * log_x
    correction = np.log1p(np.exp(-np.abs(log_xn)))
    # log(1 + x**n) = max(log(x**n), 0) + log1p(exp(-abs(log(x**n)))).
    log_se = -pars['m'] * (np.maximum(log_xn, 0.0) + correction)
    saturation = np.exp(np.where(saturated, 0.0, log_se))
    return saturated, log_x, log_xn, correction, saturation


def _effective_saturation(psi, pars):
    """Effective saturation Se(psi), vectorized over a psi array or scalar."""
    *_, saturation = _log_vg_terms(psi, pars)
    return saturation


def thetaFun(psi, pars):
    Se = _effective_saturation(psi, pars)
    return pars['thetaR'] + (pars['thetaS'] - pars['thetaR']) * Se


def CFun(psi, pars):
    saturated, log_x, _, correction, Se = _log_vg_terms(psi, pars)
    alpha, n, m = pars['alpha'], pars['n'], pars['m']
    # Combine the powers of x before evaluating the derivative to avoid cancellation.
    exponent = np.where(log_x > 0.0, m * n + 1.0, n - 1.0)
    log_derivative = (np.log(alpha) + np.log(m) + np.log(n)
                      - exponent * np.abs(log_x) - (m + 1.0) * correction)
    dSedpsi = np.exp(np.where(saturated, -np.inf, log_derivative))
    return Se * pars['Ss'] + (pars['thetaS'] - pars['thetaR']) * dSedpsi


def KFun(psi, pars):
    saturated, _, log_xn, correction, Se = _log_vg_terms(psi, pars)
    # log(1 + x**(-n)) keeps the conductivity factor accurate for dry soil.
    log_inverse = np.maximum(-log_xn, 0.0) + correction
    term = -np.expm1(-pars['m'] * log_inverse)
    return pars['Ks'] * np.where(saturated, 1.0, Se**pars['neta'] * term**2)


_SERIES_TERMS = np.arange(50)


def _power_coefficients(power):
    """Return the coefficients of (1 - x)**power."""
    k = _SERIES_TERMS[:-1]
    return np.r_[1.0, np.cumprod((k - power) / (k + 1))]


def _storage_integral(log_x, n, m):
    """Integrate (1 + x**n)**(-m) from zero to x."""
    # With u = x**n / (1 + x**n), this is an incomplete beta integral
    # with exponents a - 1 and b - 1. Expand in u up to 1/2 and in
    # 1 - u beyond 1/2 so both power series converge at least geometrically.
    a, b = 1 / n, m - 1 / n
    k = _SERIES_TERMS
    near = log_x <= 0
    integral = np.empty_like(log_x)
    powers = a + k
    low_coefficients = _power_coefficients(b - 1) / powers
    log_u = -np.logaddexp(0, -n * log_x[near, None])
    integral[near] = np.sum(low_coefficients * np.exp(powers * log_u), axis=1)
    if np.any(~near):
        log_half = -np.log(2)
        at_one = np.dot(low_coefficients, np.exp(powers * log_half))
        log_v = -np.logaddexp(0, n * log_x[~near, None])
        powers = b + k
        nonzero = np.where(powers == 0, 1, powers)
        log_ratio = log_half - log_v
        with np.errstate(invalid='ignore', over='ignore'):
            delta = powers * log_ratio
            far = np.exp(powers * log_half) - np.exp(powers * log_v)
            close = np.exp(powers * log_v) * np.expm1(delta)
            terms = np.where(powers == 0, log_ratio,
                             np.where(np.abs(delta) > 1, far, close) / nonzero)
        integral[~near] = at_one + np.sum(_power_coefficients(a - 1) * terms, axis=1)
    return integral / n


def _elastic_storage(psi, pars):
    """Return Ss times the integral of effective saturation from zero to psi."""
    psi = np.asarray(psi, dtype=float)
    Ss = pars['Ss']
    if Ss == 0:
        return np.where(np.isnan(psi), np.nan, 0.0)[()]
    dry = psi < 0
    result = np.asarray(Ss * np.where(dry, 0.0, psi))
    if not np.any(dry):
        return result[()]
    log_x = np.log(pars['alpha']) + np.log(-psi[dry])
    integral = _storage_integral(log_x, pars['n'], pars['m'])
    result[dry] = -Ss * integral / pars['alpha']
    return result[()]


def storageFun(psi, pars):
    """Return total storage, including elastic storage, with derivative CFun."""
    return thetaFun(psi, pars) + _elastic_storage(psi, pars)


def _dKFun(psi, pars):
    """Return the analytic head derivative of the van Genuchten-Mualem conductivity."""
    psi = np.asarray(psi, dtype=float)
    saturated, log_x, log_xn, correction, _ = _log_vg_terms(psi, pars)
    alpha, n, m, neta = pars['alpha'], pars['n'], pars['m'], pars['neta']
    exponent = np.where(log_x > 0, m * n + 1, n - 1)
    log_dSe = (np.log(alpha) + np.log(m) + np.log(n)
               - exponent * np.abs(log_x) - (m + 1) * correction)
    log_inverse = np.maximum(-log_xn, 0) + correction
    log_Se = -m * (np.maximum(log_xn, 0) + correction)
    term = -np.expm1(-m * log_inverse)
    # Differentiate the effective saturation power and the squared Mualem factor.
    with np.errstate(over='ignore', invalid='ignore'):
        p1 = (0.0 if neta == 0 else
              neta * np.exp((neta - 1) * log_Se + log_dSe) * term**2)
        p2 = 2 * np.exp((neta + 1 / m - 1) * log_Se - (m - 1) * log_inverse + log_dSe) * term
        derivative = pars['Ks'] * (p1 + p2)
    return np.where(saturated | np.isneginf(psi), 0.0, derivative)[()]


def setpars():
    pars = {}
    pars['thetaR'] = float(input("thetaR = "))
    pars['thetaS'] = float(input("thetaS = "))
    pars['alpha'] = float(input("alpha = "))
    pars['n'] = float(input("n = "))
    _check_lower_bound('n', pars['n'], 1.0)
    pars['m'] = 1 - 1 / pars['n']
    pars['Ks'] = float(input("Ks = "))
    pars['neta'] = float(input("neta = "))
    pars['Ss'] = float(input("Ss = "))
    return _validate_params(pars)


def _create_soil_params(thetaR, thetaS, alpha, n, Ks, neta=0.5, Ss=1e-6):
    _check_lower_bound('n', n, 1.0)
    return _validate_params({
        'thetaR': thetaR, 'thetaS': thetaS, 'alpha': alpha,
        'n': n, 'm': 1 - 1 / n, 'Ks': Ks, 'neta': neta, 'Ss': Ss
    })


# The soil presets use metres and days.
def HygieneSandstone():
    return _create_soil_params(0.153, 0.25, 0.79, 10.4, 1.08)


def TouchetSiltLoam():
    return _create_soil_params(0.19, 0.469, 0.5, 7.09, 3.03)


def SiltLoamGE3():
    return _create_soil_params(0.131, 0.396, 0.423, 2.06, 0.0496)


def GuelphLoamDrying():
    return _create_soil_params(0.218, 0.520, 1.15, 2.03, 0.316)


def GuelphLoamWetting():
    return _create_soil_params(0.218, 0.434, 2.0, 2.76, 0.316)


def BeitNetofaClay():
    return _create_soil_params(0.0, 0.446, 0.152, 1.17, 0.00082)
