""" Module for the calibration of the parameters with experimental results
"""
from collections import OrderedDict

import numpy as np
from scipy.optimize import minimize

from porousmedialab.desolver import ODESolverError
from porousmedialab.dotdict import DotDict
from porousmedialab.lab import NegativeConcentrationError, NumericalInstabilityError
from porousmedialab.metrics import norm_rmse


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
        """ add parameter to calibrate

        Arguments:
            name {str} -- name of the parameter matching name in model
            lb {float} -- lower boundary
            ub {float} -- upper boundary
        """
        self.parameters[name] = DotDict({})
        self.parameters[name]['lower_boundary'] = lower_boundary
        self.parameters[name]['upper_boundary'] = upper_boundary
        self.parameters[name]['value'] = self.lab.constants[name]

    def add_measurement(self, name, values, time, depth=0):
        """Register measured values and model timestamps for a species and depth.

        Registering the same depth replaces that series. The latest series is
        accessible at ``measurements[name]``; other depths use ``(name, depth)``.
        """
        values = np.asarray(values).ravel()
        time = np.asarray(time).ravel()
        if values.size != time.size:
            raise ValueError("Measurement values and timestamps must have the same length")

        previous = self.measurements.get(name)
        if previous is not None and previous['depth'] != depth:
            self.measurements[name, previous['depth']] = previous
            self.measurements.pop((name, depth), None)
        self.measurements[name] = DotDict(values=values, time=time, depth=depth)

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

    def plot_final_results(self):
        """function plot graphs of measured vs modeled

        """
        raise NotImplementedError

    def run(self, verbose=False, method="TNC", metric_fun=norm_rmse):
        """Minimize metric_fun(simulated, observed) and report the final result."""
        self.verbose = verbose
        self._metric_fun = metric_fun
        x0, bnds = self.iter_params()

        options = {'maxfun': 500} if method.upper() == 'TNC' else {'maxiter': 100}

        self.res = minimize(
            self.min_function,
            x0,
            method=method,
            bounds=bnds,
            options=options)

        self.print_final_results()
