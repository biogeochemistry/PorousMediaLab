""" Module for the calibration of the parameters with experimental results
"""
import warnings
from collections import Counter, OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.special import ndtri, stdtrit

from porousmedialab.desolver import ODESolverError
from porousmedialab.dotdict import DotDict
from porousmedialab.lab import NegativeConcentrationError, NumericalInstabilityError
from porousmedialab.metrics import norm_rmse

_SOLVER_ERRORS = (ODESolverError, NumericalInstabilityError, NegativeConcentrationError)
_REL_STEP = 1e-2            # central-difference step relative to |parameter|
_BOUND_RTOL = 1e-6          # fraction of a finite bound span that counts as "at the bound"
_NULL_PROJECTION = 0.1      # share of a parameter in the null space that names it


class CalibrationWarning(UserWarning):
    """A calibration diagnostic is incomplete or unreliable."""


def find_indexes_of_intersections(s, o, eps):
    """
    find indexes of intersections simulated vs observed
    Args:
        s: simulated values (usually time)
        o: observed values (usually time/dates)
        eps: epsilon of time

    Returns:
        idxs: indexes of simulated values
    """

    return _matching_time_indexes(s, o, eps)[0]


def _matching_time_indexes(s, o, eps):
    simulated = np.asarray(s)
    sim_idx = []
    obs_idx = []
    for index, time in enumerate(o):
        matches = np.flatnonzero(np.abs(simulated - time) <= eps * 1.01)
        if matches.size:
            sim_idx.append(matches[0])
            obs_idx.append(index)
    return np.asarray(sim_idx, dtype=int), np.asarray(obs_idx, dtype=int)


def _readonly(array):
    array = np.array(array, dtype=float)
    array.flags.writeable = False
    return array


def _freeze_arrays(result):
    for name, value in vars(result).items():
        if isinstance(value, np.ndarray):
            object.__setattr__(result, name, _readonly(value))
        elif isinstance(value, dict):
            object.__setattr__(result, name, {key: _readonly(array)
                                              for key, array in value.items()})


def _restore_result(result, state):
    vars(result).update(state)
    _freeze_arrays(result)


def _parameter_index(names, name):
    try:
        return names.index(name)
    except ValueError:
        raise KeyError(name) from None


def _validated_sigma(sigma, shape):
    try:
        if np.iscomplexobj(sigma):
            raise ValueError("sigma must be real")
        sigma = np.asarray(sigma, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("sigma must contain real numbers") from error
    if sigma.ndim and sigma.shape != shape:
        raise ValueError("sigma must be a scalar or have one value per measurement")
    if not np.all(np.isfinite(sigma) & (sigma > 0)):
        raise ValueError("sigma must be positive and finite")
    return sigma.copy() if sigma.ndim else float(sigma)


def _is_least_squares(method):
    return isinstance(method, str) and method.lower() == 'least_squares'


def _validate_rel_step(rel_step):
    if not (np.isfinite(rel_step) and rel_step > 0):
        raise ValueError("rel_step must be positive and finite")


def _fd_step(value, lower, upper, rel_step):
    span = upper - lower
    scale = abs(value)
    if value == 0:
        scale = span if np.isfinite(span) else 1.0
    h = rel_step * scale
    if h <= 0 or value - h == value + h:
        raise ValueError("The finite-difference step is too small")
    if lower <= value - h and value + h <= upper:
        return h, (1, -1)
    if lower <= value + h <= upper:
        return h, (1,)
    if lower <= value - h <= upper:
        return h, (-1,)
    if upper - value >= value - lower:
        return upper - value, (1,)
    return value - lower, (-1,)


def _check_evaluation_point(names, x, lb, ub):
    for name, value, low, high in zip(names, x, lb, ub):
        if not low <= high:
            raise ValueError(f"Bounds of {name!r} must satisfy lower <= upper, "
                             f"got [{low:g}, {high:g}]")
        if not (np.isfinite(value) and low <= value <= high):
            raise ValueError(f"Value of {name!r} ({value:g}) lies outside its bounds "
                             f"[{low:g}, {high:g}]")


def _at_bound(x, lb, ub):
    span = ub - lb
    bound = np.where(np.isfinite(lb), lb, ub)
    tol = np.where(np.isfinite(span), _BOUND_RTOL * span,
                   1e-10 * np.maximum(1.0, np.abs(bound)))
    return ((x - lb <= tol) & np.isfinite(lb)) | ((ub - x <= tol) & np.isfinite(ub))


def _linearised_covariance(jacobian, s2, rank_rtol):
    norms = np.linalg.norm(jacobian, axis=0)
    zero = norms == 0
    scale = np.where(zero, 1.0, norms)
    _, singular, vt = np.linalg.svd(jacobian / scale, full_matrices=False)
    keep = singular > rank_rtol * singular.max(initial=0.0)
    unidentified = zero | (np.linalg.norm(vt[~keep], axis=0) >= _NULL_PROJECTION)
    inverse_factor = vt[keep] / singular[keep, None] / scale
    covariance = s2 * (inverse_factor.T @ inverse_factor)
    covariance[unidentified, :] = np.nan
    covariance[:, unidentified] = np.nan
    covariance[unidentified, unidentified] = np.inf
    return covariance, singular, int(keep.sum()), unidentified


def _correlation(covariance, standard_errors):
    valid = np.isfinite(standard_errors) & (standard_errors > 0)
    correlation = np.full_like(covariance, np.nan)
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        np.divide(covariance, np.outer(standard_errors, standard_errors),
                  out=correlation, where=valid[:, None] & valid)
    correlation[valid, valid] = 1.0
    return correlation


def _warn_uncertainty(result, rank_rtol, fit_method):
    free = len(result.names) - len(result.at_bound)
    if result.rank < free:
        message = (f"The Jacobian is rank deficient (numerical rank {result.rank} of {free}, "
                   f"rank_rtol = {rank_rtol:g}).")
        if result.non_identifiable:
            names = ', '.join(map(repr, result.non_identifiable))
            message += (f" The measurements cannot identify {names} separately. "
                        "Their standard errors are inf.")
        yield message
    if result.at_bound:
        names = ', '.join(map(repr, result.at_bound))
        yield f"Parameters {names} lie at a bound and are held fixed. Their standard errors are nan."
    if result.sum_of_squares == 0 and not result.absolute_sigma:
        yield ("The residuals are zero, so identifiable free parameters have zero standard "
               "errors. Pass sigma= to add_measurement() and use absolute_sigma=True for "
               "known measurement errors.")
    if not _is_least_squares(fit_method):
        yield (f"The parameters were fitted with method {fit_method!r}, not least_squares. "
               "The intervals assume a least-squares optimum.")


def _warn_sensitivity(zero_names, zero_outputs):
    if zero_names:
        names = ', '.join(map(repr, zero_names))
        yield f"Parameters {names} are zero. Their log-sensitivities are undefined (nan)."
    if zero_outputs:
        labels = ', '.join(map(repr, zero_outputs))
        yield f"The simulated values of {labels} are all zero. Their sensitivities are nan."


def _uncertainty_result(names, x, at_bound, jacobian, residuals, confidence,
                        absolute_sigma, rank_rtol, fit_method, rel_step):
    ssr = float(residuals @ residuals)
    dof = residuals.size - x.size
    s2 = 1.0 if absolute_sigma else ssr / dof
    tail = (1 - confidence) / 2
    critical = float(-ndtri(tail) if absolute_sigma else -stdtrit(dof, tail))

    free = np.flatnonzero(~at_bound)
    cov_free, singular, rank, unidentified = _linearised_covariance(jacobian, s2, rank_rtol)
    covariance = np.full((x.size, x.size), np.nan)
    covariance[np.ix_(free, free)] = cov_free
    standard_errors = np.sqrt(np.diag(covariance))
    half_width = np.full_like(standard_errors, np.inf)
    np.multiply(critical, standard_errors, out=half_width,
                where=~np.isinf(standard_errors))
    return ParameterUncertainty(
        names=names, values=x, standard_errors=standard_errors,
        lower=x - half_width, upper=x + half_width, covariance=covariance,
        correlation=_correlation(covariance, standard_errors),
        confidence=float(confidence), critical_value=critical,
        distribution='normal' if absolute_sigma else 't', dof=dof,
        n_observations=residuals.size, sum_of_squares=ssr, residual_variance=s2,
        absolute_sigma=bool(absolute_sigma), rank=rank, singular_values=singular,
        non_identifiable=tuple(names[j] for j in free[unidentified]),
        at_bound=tuple(names[j] for j in np.flatnonzero(at_bound)),
        fit_method=fit_method if isinstance(fit_method, str) else None,
        rel_step=float(rel_step))


def _fmt(value):
    return f'{value:.4g}'


def _table(rows):
    widths = [max(map(len, column)) for column in zip(*rows)]
    return '\n'.join('  '.join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip()
                     for row in rows)


@dataclass(frozen=True)
class ParameterEstimate:
    """Value, standard error and confidence interval of one calibrated parameter."""

    name: str
    value: float
    standard_error: float
    lower: float
    upper: float


@dataclass(frozen=True, eq=False)
class ParameterUncertainty:
    """Linearised parameter uncertainty at the calibrated optimum."""

    names: tuple[str, ...]
    values: np.ndarray
    standard_errors: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    covariance: np.ndarray
    correlation: np.ndarray
    confidence: float
    critical_value: float
    distribution: str
    dof: int
    n_observations: int
    sum_of_squares: float
    residual_variance: float
    absolute_sigma: bool
    rank: int
    singular_values: np.ndarray
    non_identifiable: tuple[str, ...]
    at_bound: tuple[str, ...]
    fit_method: str | None
    rel_step: float

    __post_init__ = _freeze_arrays
    __setstate__ = _restore_result

    def __getitem__(self, name) -> ParameterEstimate:
        j = _parameter_index(self.names, name)
        return ParameterEstimate(name, float(self.values[j]), float(self.standard_errors[j]),
                                 float(self.lower[j]), float(self.upper[j]))

    def summary(self) -> str:
        p = len(self.names)
        n = self.n_observations
        parts = [f"{p} parameter{'s' * (p != 1)}, {n} observation{'s' * (n != 1)}, "
                 f"{self.dof} degree{'s' * (self.dof != 1)} of freedom"]
        if self.non_identifiable:
            parts.append('not identifiable: ' + ', '.join(self.non_identifiable))
        if self.at_bound:
            parts.append('at a bound: ' + ', '.join(self.at_bound))
        if not (self.non_identifiable or self.at_bound):
            with np.errstate(all='ignore'):
                relative = np.divide(self.standard_errors, np.abs(self.values),
                                     out=np.full_like(self.values, np.nan), where=self.values != 0)
            if np.any(np.isfinite(relative)):
                j = int(np.argmax(np.where(np.isfinite(relative), relative, -np.inf)))
                parts.append(f'largest relative standard error {100 * relative[j]:.3g} % '
                             f'({self.names[j]})')
        return '; '.join(parts) + '.'

    def to_dataframe(self):
        """Return one row per parameter (requires pandas)."""
        import pandas as pd
        return pd.DataFrame({'value': self.values, 'standard_error': self.standard_errors,
                             'lower': self.lower, 'upper': self.upper},
                            index=pd.Index(self.names, name='parameter'))

    def __str__(self) -> str:
        level = f'{100 * self.confidence:g} %'
        scale = ('known sigma' if self.absolute_sigma
                 else f's^2 = {self.residual_variance:.4g}')
        header = (f'Parameter uncertainty ({self.n_observations} observations, '
                  f'dof = {self.dof}, {scale}, {self.distribution} = '
                  f'{self.critical_value:.4g})')
        rows = [('parameter', 'value', 'std. error', f'{level} lower', f'{level} upper')]
        rows += [(n, _fmt(v), _fmt(s), _fmt(lo), _fmt(hi)) for n, v, s, lo, hi in zip(
            self.names, self.values, self.standard_errors, self.lower, self.upper)]
        lines = [header, _table(rows)]
        if len(self.names) > 1:
            corr = [('correlation', *self.names)]
            corr += [(n, *(_fmt(c) for c in row)) for n, row in zip(self.names, self.correlation)]
            lines.append(_table(corr))
        if not _is_least_squares(self.fit_method):
            lines.append(f'Fitted with {self.fit_method!r}. Intervals assume a least-squares '
                         'optimum.')
        return '\n'.join(lines + [self.summary()])

    __repr__ = __str__


@dataclass(frozen=True, eq=False)
class ParameterSensitivity:
    """Local normalised sensitivities d ln(output) / d ln(parameter)."""

    names: tuple[str, ...]
    outputs: tuple[str, ...]
    parameter_values: np.ndarray
    values: np.ndarray
    elasticities: dict[str, np.ndarray]
    times: dict[str, np.ndarray]
    rel_step: float

    __post_init__ = _freeze_arrays
    __setstate__ = _restore_result

    def __getitem__(self, name) -> Mapping[str, float]:
        j = _parameter_index(self.names, name)
        return MappingProxyType({out: float(v) for out, v in zip(self.outputs, self.values[j])})

    def summary(self) -> str:
        finite = np.where(np.isfinite(self.values), self.values, -np.inf)
        best = [f'{out}: {self.names[int(np.argmax(finite[:, k]))]}'
                for k, out in enumerate(self.outputs) if np.any(np.isfinite(self.values[:, k]))]
        if not best:
            return 'No output has a defined relative sensitivity.'
        return 'Most influential parameter per output: ' + ', '.join(best) + '.'

    def to_dataframe(self):
        """Return parameters as rows and outputs as columns (requires pandas)."""
        import pandas as pd
        return pd.DataFrame(self.values, index=pd.Index(self.names, name='parameter'),
                            columns=list(self.outputs))

    def plot(self, ax=None):
        """Grouped bar chart: one group per parameter, one bar per measured output."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots()
        width = 0.8 / max(len(self.outputs), 1)
        positions = np.arange(len(self.names))
        for k, output in enumerate(self.outputs):
            ax.bar(positions + (k - (len(self.outputs) - 1) / 2) * width, self.values[:, k],
                   width, label=output)
        ax.set_xticks(positions)
        ax.set_xticklabels(self.names)
        ax.set_ylabel('relative sensitivity |d ln y / d ln p|')
        ax.legend()
        return ax

    def __str__(self) -> str:
        rows = [('parameter', 'value', *self.outputs)]
        rows += [(n, _fmt(p), *(_fmt(v) for v in row))
                 for n, p, row in zip(self.names, self.parameter_values, self.values)]
        return '\n'.join([f'Relative sensitivity |d ln y / d ln p| (rel_step = {self.rel_step:g})',
                          _table(rows), self.summary()])

    __repr__ = __str__


@dataclass(frozen=True)
class _Series:
    label: str
    name: str
    depth_index: int
    sim_idx: np.ndarray
    observed: np.ndarray
    sigma: np.ndarray


class Calibrator:
    """ class setups and executes calibration routines
    """

    def __init__(self, lab):
        """ defines which parameters to calibrate, range of the
        parameters, optimization function etc.

        NOTE: self.parameters is ordered dictionary
        to ensure iteration over the same order and
        assigning correct x0 values

        """
        self.lab = lab
        self.parameters = OrderedDict({})
        self.measurements = DotDict({})
        self.error = np.nan
        self.verbose = False
        self._metric_fun = norm_rmse

    def add_parameter(self, name, lower_boundary, upper_boundary):
        """Register a scalar model constant to calibrate.

        Args:
            name (str): Name of the constant matching ``model.constants``.
            lower_boundary (float or None): Lower bound for optimization.
            upper_boundary (float or None): Upper bound for optimization.
        """
        self.parameters[name] = DotDict({})
        self.parameters[name]['lower_boundary'] = lower_boundary
        self.parameters[name]['upper_boundary'] = upper_boundary
        self.parameters[name]['value'] = self.lab.constants[name]

    def add_measurement(self, name, values, time, depth=0, *, sigma=None):
        """Register measured values and model timestamps for a species and depth.

        Registering the same depth replaces that series. The latest series is
        accessible at ``measurements[name]``; other depths use ``(name, depth)``.
        ``sigma`` (scalar or one value per observation, positive) weights the
        residuals of ``run(method='least_squares')`` and ``uncertainty()``.
        """
        values = np.asarray(values).ravel()
        time = np.asarray(time).ravel()
        if values.size != time.size:
            raise ValueError("Measurement values and timestamps must have the same length")
        if sigma is not None:
            sigma = _validated_sigma(sigma, values.shape)

        previous = self.measurements.get(name)
        if previous is not None and previous['depth'] != depth:
            self.measurements[name, previous['depth']] = previous
            self.measurements.pop((name, depth), None)
        self.measurements[name] = DotDict(values=values, time=time, depth=depth)
        if sigma is not None:
            self.measurements[name]['sigma'] = sigma

    def estimate_error(self, metric_fun=norm_rmse, disp=True):
        """Sum the metric for all measurement series over matched timestamps."""
        err = 0.0
        for key, measurement in self.measurements.items():
            name = key[0] if isinstance(key, tuple) else key
            sim_idx, obs_idx = _matching_time_indexes(
                self.lab.time, measurement['time'], self.lab.dt / 2)
            if not sim_idx.size:
                raise ValueError(f"No matching measurement times for {name!r} "
                                 f"at depth {measurement['depth']}")
            depth_idx = self._depth_index(measurement['depth'])
            simulated = self.lab.species[name]['concentration'][depth_idx, sim_idx]
            err += metric_fun(simulated, measurement['values'][obs_idx])
        if not np.isfinite(err):
            raise ValueError("Calibration metric returned a non-finite error")
        if disp:
            label = getattr(metric_fun, '__name__', type(metric_fun).__name__)
            print('::::: {} = {: .4e}'.format(label, err))
        self.error = err

    def _depth_index(self, depth):
        x = self.lab.__dict__.get('x')
        if x is not None:
            return int(np.abs(x - depth).argmin())
        if self.lab.N == 1:
            return 0
        if (not isinstance(depth, (int, np.integer))
                or isinstance(depth, (bool, np.timedelta64)) or not 0 <= depth < self.lab.N):
            raise ValueError(f"Batch depth must be a cell index in [0, {self.lab.N}), got {depth!r}")
        return int(depth)

    def _apply_parameters(self, values):
        for index, name in enumerate(self.parameters):
            self.lab.constants[name] = values[index]

    def min_function(self, x):
        """Evaluate the trial parameters, penalizing unstable solver trials."""
        self._apply_parameters(x)
        if self.verbose:
            for name in self.parameters:
                print('{} = {: .4e}'.format(name, self.lab.constants[name]))
        try:
            self.lab.solve(verbose=False)
        except (ODESolverError, NumericalInstabilityError, NegativeConcentrationError):
            # A finite value keeps finite-difference optimizers usable.
            self.error = 1e20
            return self.error
        self.estimate_error(metric_fun=self._metric_fun, disp=self.verbose)
        return self.error

    def iter_params(self):
        """creates initial x0

        NOTE: self.parameters is ordered dictionary
        to ensure iteration over the same order and
        assigning correct x0 values

        Returns:
            x0 -- x0 vector for minimization function
        """
        x0 = []
        bnds = []
        for p in self.parameters:
            x0.append(self.parameters[p]['value'])
            bnds.append((self.parameters[p]['lower_boundary'],
                         self.parameters[p]['upper_boundary']))
        return x0, bnds

    def print_final_results(self):
        """Solve at the optimizer's returned parameters and report that result."""
        self._apply_parameters(self.res.x)
        self.lab.solve(verbose=False)
        print(self.res.message)
        self.estimate_error(metric_fun=self._metric_fun)
        print('Calibrated parameters:')
        for param in self.parameters:
            print('\t{} = {: .4e}'.format(param, self.lab.constants[param]))

    def plot_final_results(self, *, species=None, residuals=True, ncols=2, axes=None):
        """Plot measured series (with sigma error bars) against the model at the fitted parameters.

        Solves the model once at res.x and returns (Figure, ndarray of Axes); see porousmedialab.plot.fit.
        """
        self._require_fit('plot_final_results')
        from porousmedialab import plot
        return plot.fit(self, species=species, residuals=residuals, ncols=ncols, axes=axes)

    def run(self, verbose=False, method="TNC", metric_fun=norm_rmse):
        """Fit the parameters and report the final result.

        ``method='least_squares'`` minimises the sum of squared (sigma-weighted)
        residuals with ``scipy.optimize.least_squares``; ``metric_fun`` is then
        only used for the reported error. Other methods minimise
        ``metric_fun(simulated, observed)`` with ``scipy.optimize.minimize``.
        """
        self.verbose = verbose
        self._metric_fun = metric_fun
        x0, bnds = self.iter_params()

        if _is_least_squares(method):
            self.res = self._run_least_squares(x0)
        else:
            options = {'maxfun': 500} if method.upper() == 'TNC' else {'maxiter': 100}

            self.res = minimize(
                self.min_function,
                x0,
                method=method,
                bounds=bnds,
                options=options)
        self._fit_method = method

        self.print_final_results()

    def _bounds(self):
        lb = np.array([-np.inf if p['lower_boundary'] is None else p['lower_boundary']
                       for p in self.parameters.values()], dtype=float)
        ub = np.array([np.inf if p['upper_boundary'] is None else p['upper_boundary']
                       for p in self.parameters.values()], dtype=float)
        return lb, ub

    def _parameter_vector(self, values=None):
        if values is None:
            values = (self.lab.constants[name] for name in self.parameters)
        vector = []
        for name, value in zip(self.parameters, values):
            if not isinstance(value, Real):
                raise TypeError(f"Parameter {name!r} must be a real scalar")
            vector.append(value)
        return np.asarray(vector, dtype=float)

    def _series(self):
        counts = Counter(key[0] if isinstance(key, tuple) else key for key in self.measurements)
        series = []
        for key, measurement in self.measurements.items():
            name = key[0] if isinstance(key, tuple) else key
            sim_idx, obs_idx = _matching_time_indexes(
                self.lab.time, measurement['time'], self.lab.dt / 2)
            if not sim_idx.size:
                raise ValueError(f"No matching measurement times for {name!r} "
                                 f"at depth {measurement['depth']}")
            values = np.asarray(measurement['values'], dtype=float)
            sigma = measurement.get('sigma')
            sigma = np.broadcast_to(np.asarray(1.0 if sigma is None else sigma, dtype=float),
                                    values.shape)[obs_idx]
            observed = values[obs_idx]
            keep = ~np.isnan(observed)
            label = name if counts[name] == 1 else f"{name}@{measurement['depth']:g}"
            series.append(_Series(label, name, self._depth_index(measurement['depth']),
                                  sim_idx[keep], observed[keep], sigma[keep]))
        if not series:
            raise ValueError("Add at least one measurement with add_measurement()")
        return series

    def _outputs(self, x, series):
        """Solve at x and return the simulated values at the matched observations."""
        self._apply_parameters(x)
        self.lab.solve(verbose=False)
        out = np.concatenate([self.lab.species[s.name]['concentration'][s.depth_index, s.sim_idx]
                              for s in series]).astype(float)
        if not np.all(np.isfinite(out)):
            raise NumericalInstabilityError("The model returned non-finite concentrations")
        return out

    def _residuals(self, x):
        key = np.asarray(x, dtype=float).tobytes()
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        if self.verbose:
            for name, value in zip(self.parameters, x):
                print('{} = {: .4e}'.format(name, value))
        first = self._cache is None
        try:
            out = self._outputs(x, self._fit_series)
        except _SOLVER_ERRORS:
            if first:
                raise
            # least_squares shrinks its trust region on non-finite residuals.
            return np.full(self._observed.size, np.nan)
        residuals = (out - self._observed) / self._sigma
        self._cache = (key, residuals, out)
        if self.verbose:
            print('::::: sum of squares = {: .4e}'.format(residuals @ residuals))
        return residuals

    def _fit_jacobian(self, x):
        self._residuals(x)
        base = self._cache[2]
        lb, ub = self._bounds()
        derivative, _ = self._derivatives(np.asarray(x, dtype=float), lb, ub, _REL_STEP,
                                          self._fit_series, base=base)
        return derivative / self._sigma[:, None]

    def _run_least_squares(self, x0):
        lb, ub = self._bounds()
        self._parameter_vector()
        x0 = self._parameter_vector(x0)
        for name, value, low, high in zip(self.parameters, x0, lb, ub):
            if not low < high:
                raise ValueError(f"least_squares needs lower < upper bound for {name!r}")
            if not low <= value <= high:
                raise ValueError(f"Initial value of {name!r} ({value:g}) lies outside "
                                 f"its bounds [{low:g}, {high:g}]")
        series = self._series()
        self._fit_series = series
        self._observed = np.concatenate([s.observed for s in series])
        self._sigma = np.concatenate([s.sigma for s in series])
        self._cache = None
        try:
            return least_squares(self._residuals, x0, jac=self._fit_jacobian, bounds=(lb, ub),
                                 method='trf', x_scale='jac')
        finally:
            del self._fit_series, self._observed, self._sigma, self._cache

    def _probe(self, x, j, h, sides, series):
        values = {}
        error = None
        for side in sides:
            shifted = x.copy()
            shifted[j] += side * h
            try:
                values[side] = self._outputs(shifted, series)
            except _SOLVER_ERRORS as caught:
                error = caught
        if not values:
            name = tuple(self.parameters)[j]
            raise RuntimeError(f"The model failed to solve when {name!r} was perturbed "
                               f"by {h:.3g}") from error
        return values

    def _derivatives(self, x, lb, ub, rel_step, series, base=None, columns=None):
        """Differentiate the matched outputs and solve at the base point last."""
        columns = range(x.size) if columns is None else columns
        probes = []
        try:
            for j in columns:
                h, sides = _fd_step(x[j], lb[j], ub[j], rel_step)
                probes.append((h, self._probe(x, j, h, sides, series)))
            if base is None:
                base = self._outputs(x, series)
        finally:
            self._apply_parameters(x)
        derivative = np.empty((base.size, len(probes)))
        for k, (h, values) in enumerate(probes):
            if len(values) == 2:
                derivative[:, k] = (values[1] - values[-1]) / (2 * h)
            else:
                side, value = next(iter(values.items()))
                derivative[:, k] = side * (value - base) / h
        return derivative, base

    def _require_fit(self, caller):
        if getattr(self, 'res', None) is None:
            raise RuntimeError(f"Call run() before {caller}()")
        x = np.asarray(self.res.x).ravel()
        if x.size != len(self.parameters):
            raise RuntimeError(f"The parameters changed after run(); call run() again "
                               f"before {caller}()")
        self._parameter_vector()
        return self._parameter_vector(x)

    def uncertainty(self, confidence=0.95, *, absolute_sigma=False, rel_step=_REL_STEP,
                    rank_rtol=1e-3) -> ParameterUncertainty:
        """Estimate linearised standard errors, intervals and correlations at res.x.

        The covariance is ``s^2 (J^T J)^-1`` for the Jacobian ``J`` of the
        sigma-weighted residuals, with ``s^2 = SSR / (n - p)``. Set
        ``absolute_sigma=True`` to use ``s^2 = 1`` and normal intervals.
        """
        if not 0 < confidence < 1:
            raise ValueError("confidence must be between 0 and 1")
        _validate_rel_step(rel_step)
        if not (np.isfinite(rank_rtol) and rank_rtol >= 0):
            raise ValueError("rank_rtol must be nonnegative and finite")
        x = self._require_fit('uncertainty')
        names = tuple(self.parameters)
        lb, ub = self._bounds()
        series = self._series()
        observed = np.concatenate([s.observed for s in series])
        sigma = np.concatenate([s.sigma for s in series])
        n, p = observed.size, x.size
        if n <= p:
            raise ValueError(f"uncertainty() needs more matched observations than parameters "
                             f"(n = {n}, p = {p})")

        at_bound = _at_bound(x, lb, ub)
        free = np.flatnonzero(~at_bound)
        derivative, base = self._derivatives(x, lb, ub, rel_step, series, columns=free)
        residuals = (base - observed) / sigma
        fit_method = getattr(self, '_fit_method', None)
        result = _uncertainty_result(
            names, x, at_bound, derivative / sigma[:, None], residuals, confidence,
            absolute_sigma, rank_rtol, fit_method, rel_step)
        for message in _warn_uncertainty(result, rank_rtol, fit_method):
            warnings.warn(message, CalibrationWarning, stacklevel=2)
        return result

    def sensitivity(self, *, rel_step=_REL_STEP) -> ParameterSensitivity:
        """Compute local relative sensitivities at the current model constants.

        For each series ``y`` and parameter ``p``, return pointwise elasticities
        ``(dy_i/dp) p / y_i`` and the summary ``|p| ||dy/dp|| / ||y||``.
        """
        _validate_rel_step(rel_step)
        if not self.parameters:
            raise ValueError("Add at least one parameter with add_parameter()")
        names = tuple(self.parameters)
        x = self._parameter_vector()
        lb, ub = self._bounds()
        _check_evaluation_point(names, x, lb, ub)
        series = self._series()
        nonzero = np.flatnonzero(x != 0)
        derivative, base = self._derivatives(x, lb, ub, rel_step, series, columns=nonzero)
        full = np.full((base.size, x.size), np.nan)
        full[:, nonzero] = derivative
        values = np.full((x.size, len(series)), np.nan)
        elasticities, times, start = {}, {}, 0
        zero_outputs = []
        for k, s in enumerate(series):
            stop = start + s.sim_idx.size
            y, g = base[start:stop], full[start:stop]
            elasticity = np.full_like(g, np.nan)
            np.divide(g * x, y[:, None], out=elasticity, where=y[:, None] != 0)
            elasticities[s.label] = elasticity
            times[s.label] = self.lab.time[s.sim_idx]
            norm = np.linalg.norm(y)
            if norm == 0:
                zero_outputs.append(s.label)
            else:
                values[:, k] = np.abs(x) * np.linalg.norm(g, axis=0) / norm
            start = stop
        zero_names = tuple(names[j] for j in np.flatnonzero(x == 0))
        for message in _warn_sensitivity(zero_names, zero_outputs):
            warnings.warn(message, CalibrationWarning, stacklevel=2)
        return ParameterSensitivity(names, tuple(s.label for s in series), x, values,
                                    elasticities, times, float(rel_step))
