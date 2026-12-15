"""Least-squares fit, parameter uncertainty and local sensitivity (#101)."""

import pickle
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from porousmedialab import Batch, CalibrationWarning, Column
from porousmedialab.calibrator import Calibrator, ParameterEstimate
from porousmedialab.desolver import ODESolverError
from porousmedialab.metrics import rmse

K, C0, SIGMA = 2.0, 1.0, 0.01
T = np.round(np.arange(1, 11) * 0.1, 10)


def decay(k=1.5, method='rk4', expression='k * A', **constants):
    batch = Batch(tend=1.0, dt=0.1, ode_method=method)
    batch.add_species('A', init_conc=C0)
    if k is not None:
        batch.constants['k'] = k
    batch.constants.update(constants)
    batch.rates['R'] = expression
    batch.dcdt['A'] = '-R'
    return batch


def noisy(seed):
    return C0 * np.exp(-K * T) + np.random.default_rng(seed).normal(0.0, SIGMA, T.size)


def fitted(observed, sigma=None, method='least_squares', **kwargs):
    calibrator = Calibrator(decay(**kwargs))
    calibrator.add_parameter('k', 0.1, 10.0)
    calibrator.add_measurement('A', observed, T, sigma=sigma)
    calibrator.run(method=method)
    return calibrator


def analytical_se():
    jacobian = -C0 * T * np.exp(-K * T)
    return SIGMA / np.sqrt(jacobian @ jacobian)


# --- run(method='least_squares') -------------------------------------------------

def test_least_squares_recovers_rate_and_reports(capsys):
    calibrator = fitted(noisy(0))
    assert calibrator.res.success and calibrator.res.x.shape == (1,)
    assert abs(calibrator.lab.constants['k'] - K) < 3 * analytical_se()
    out = capsys.readouterr().out
    assert 'Calibrated parameters:' in out and 'norm_rmse' in out


def test_least_squares_matches_sse_minimum():
    observed = noisy(1)
    calibrator = fitted(observed)
    k_hat = calibrator.res.x[0]
    lab = decay()

    def sse(k):
        lab.constants['k'] = k
        lab.solve(verbose=False)
        return np.sum((lab.species['A']['concentration'][0, 1:] - observed) ** 2)

    assert sse(k_hat) <= min(sse(k_hat * 1.001), sse(k_hat * 0.999))


def test_least_squares_validates_bounds_and_start():
    calibrator = Calibrator(decay(k=20.0))
    calibrator.add_parameter('k', 0.1, 10.0)
    calibrator.add_measurement('A', noisy(0), T)
    with pytest.raises(ValueError, match="outside its bounds"):
        calibrator.run(method='least_squares')
    calibrator = Calibrator(decay(k=1.0))
    calibrator.add_parameter('k', 1.0, 1.0)
    calibrator.add_measurement('A', noisy(0), T)
    with pytest.raises(ValueError, match="lower < upper"):
        calibrator.run(method='least_squares')


def test_least_squares_accepts_open_bounds():
    calibrator = Calibrator(decay())
    calibrator.add_parameter('k', None, None)
    calibrator.add_measurement('A', noisy(0), T)
    calibrator.run(method='LEAST_SQUARES')
    assert abs(calibrator.res.x[0] - K) < 0.1
    result = calibrator.uncertainty()
    assert result.at_bound == () and np.isfinite(result['k'].standard_error)


def test_least_squares_sigma_weights_residuals():
    observed = noisy(2)
    weights = np.where(T < 0.5, 1e-3, 1.0)
    expected_weights = weights.copy()
    calibrator = fitted(observed, sigma=weights)
    weights[:] = 1.0
    expected = (calibrator.lab.species['A']['concentration'][0, 1:] - observed) / expected_weights
    assert_allclose(calibrator.res.fun, expected)
    assert_allclose(calibrator.uncertainty().sum_of_squares, expected @ expected)


def test_failed_trial_shrinks_step_and_failed_start_raises(monkeypatch):
    calibrator = Calibrator(decay())
    calibrator.add_parameter('k', 0.1, 10.0)
    calibrator.add_measurement('A', noisy(0), T)
    solve = calibrator.lab.solve
    failed = []

    def fragile(verbose=False):
        rate = calibrator.lab.constants['k']
        if rate >= 3.0 or (abs(rate - 1.5) > 0.1 and not failed):
            failed.append(rate)
            raise ODESolverError('trial failed')
        solve(verbose=verbose)

    monkeypatch.setattr(calibrator.lab, 'solve', fragile)
    calibrator.run(method='least_squares')
    assert failed and abs(calibrator.res.x[0] - K) < 0.1
    calibrator.lab.constants['k'] = 3.0
    calibrator.add_parameter('k', 0.1, 10.0)
    with pytest.raises(ODESolverError, match='trial failed'):
        calibrator.run(method='least_squares')


# --- uncertainty(): acceptance criteria -----------------------------------------

def test_standard_error_matches_analytical_with_known_sigma():
    calibrator = fitted(noisy(0), sigma=SIGMA)
    result = calibrator.uncertainty(absolute_sigma=True)
    assert result.distribution == 'normal' and result.residual_variance == 1.0
    ratio = result.standard_errors[0] / analytical_se()
    print(f'Known-sigma SE / analytical SE = {ratio:.6f}')
    assert abs(ratio - 1) < 0.05


@pytest.mark.slow
def test_interval_covers_true_rate_in_95_percent_of_200_seeds():
    covered, squared = 0, []
    for seed in range(200):
        calibrator = Calibrator(decay())
        calibrator.add_parameter('k', 0.1, 10.0)
        calibrator.add_measurement('A', noisy(seed), T)
        calibrator.run(method='least_squares')
        result = calibrator.uncertainty()
        covered += result.lower[0] <= K <= result.upper[0]
        squared.append(result.standard_errors[0] ** 2)
    rms_ratio = np.sqrt(np.mean(squared)) / analytical_se()
    print(f'Coverage = {covered}/200, RMS SE / analytical SE = {rms_ratio:.6f}')
    assert 0.92 <= covered / 200 <= 0.98
    assert abs(rms_ratio - 1) < 0.05


def test_t_interval_formula():
    from scipy.stats import t as student
    result = fitted(noisy(3)).uncertainty(confidence=0.9)
    assert result.dof == T.size - 1 and result.distribution == 't'
    assert_allclose(result.critical_value, student.ppf(0.95, result.dof), rtol=1e-12)
    assert_allclose(result.residual_variance, result.sum_of_squares / result.dof)
    assert_allclose(result.upper - result.values, result.critical_value * result.standard_errors)


@pytest.mark.parametrize('expression,names', [
    ('k1 * k2 * A', ('k1', 'k2')),
    ('(k1 + k2) * A', ('k1', 'k2')),
])
def test_rank_deficient_jacobian_warns_and_names_parameters(expression, names):
    calibrator = Calibrator(decay(None, expression=expression, k1=1.0, k2=0.8))
    calibrator.add_parameter('k1', 0.01, 10.0)
    calibrator.add_parameter('k2', 0.01, 10.0)
    calibrator.add_measurement('A', noisy(0), T)
    calibrator.run(method='least_squares')
    with pytest.warns(CalibrationWarning, match="rank deficient.*'k1', 'k2'"):
        result = calibrator.uncertainty()
    assert result.non_identifiable == names and result.rank == 1
    assert np.all(np.isinf(result.standard_errors))
    assert np.all(np.isinf(result.lower)) and np.all(np.isinf(result.upper))


def test_independent_parameter_keeps_finite_error_next_to_unidentifiable_pair():
    lab = decay(None, expression='k1 * k2 * A', k1=1.0, k2=0.8)
    lab.add_species('B', 1.0)
    lab.constants['k3'] = 0.5
    lab.rates['R3'] = 'k3 * B'
    lab.dcdt['B'] = '-R3'
    calibrator = Calibrator(lab)
    for name in ('k1', 'k2', 'k3'):
        calibrator.add_parameter(name, 0.01, 10.0)
    calibrator.add_measurement('A', noisy(0), T)
    calibrator.add_measurement('B', np.exp(-0.7 * T) + 0.01 * np.sin(31 * T), T)
    calibrator.run(method='least_squares')
    with pytest.warns(CalibrationWarning, match='rank deficient'):
        result = calibrator.uncertainty()
    assert result.non_identifiable == ('k1', 'k2')
    assert np.isfinite(result['k3'].standard_error) and result.correlation[2, 2] == 1.0


# --- uncertainty(): formulas and edge cases --------------------------------------

def monod(Vmax=3.0, Km=1.0):
    batch = Batch(tend=1.0, dt=0.1, ode_method='rk4')
    batch.add_species('S', init_conc=3.0)
    batch.constants.update(Vmax=Vmax, Km=Km)
    batch.rates['R'] = 'Vmax * S / (Km + S)'
    batch.dcdt['S'] = '-R'
    return batch


def test_covariance_equals_inverse_normal_matrix():
    truth = monod(4.0, 2.0)
    truth.solve(verbose=False)
    calibrator = Calibrator(monod())
    calibrator.add_parameter('Vmax', 0.1, 100.0)
    calibrator.add_parameter('Km', 0.01, 100.0)
    calibrator.add_measurement('S', truth.species['S']['concentration'][0, 1:]
                               + 0.02 * np.cos(17 * T), T)
    calibrator.run(method='least_squares')
    result = calibrator.uncertainty()
    x = result.values
    columns = []
    for j in range(2):
        h = 1e-2 * x[j]
        up, down = x.copy(), x.copy()
        up[j] += h
        down[j] -= h
        plus, minus = monod(*up), monod(*down)
        plus.solve(verbose=False)
        minus.solve(verbose=False)
        columns.append((plus.species['S']['concentration'][0, 1:]
                        - minus.species['S']['concentration'][0, 1:]) / (2 * h))
    jacobian = np.array(columns).T
    expected = result.residual_variance * np.linalg.inv(jacobian.T @ jacobian)
    assert_allclose(result.covariance, expected, rtol=1e-9)
    assert_allclose(np.diag(result.correlation), 1.0)


def test_uncertainty_needs_a_fit_with_current_parameters():
    calibrator = Calibrator(decay())
    calibrator.add_parameter('k', 0.1, 10.0)
    calibrator.add_measurement('A', noisy(0), T)
    with pytest.raises(RuntimeError, match=r'Call run\(\) before uncertainty'):
        calibrator.uncertainty()
    calibrator.run(method='least_squares')
    calibrator.lab.constants['k2'] = 1.0
    calibrator.add_parameter('k2', 0.1, 10.0)
    with pytest.raises(RuntimeError, match='parameters changed'):
        calibrator.uncertainty()


def test_uncertainty_after_minimize_warns_but_reports():
    calibrator = fitted(noisy(0), method='Nelder-Mead')
    with pytest.warns(CalibrationWarning, match="'Nelder-Mead', not least_squares"):
        result = calibrator.uncertainty()
    assert result.fit_method == 'Nelder-Mead' and np.isfinite(result.standard_errors[0])


def test_too_few_observations():
    calibrator = Calibrator(decay())
    calibrator.add_parameter('k', 0.1, 10.0)
    calibrator.add_measurement('A', [0.8], [0.1])
    calibrator.run(method='least_squares', metric_fun=rmse)
    with pytest.raises(ValueError, match=r'n = 1, p = 1'):
        calibrator.uncertainty()


def test_exact_data_gives_zero_error_with_warning():
    lab = decay(k=K)
    lab.solve(verbose=False)
    calibrator = fitted(lab.species['A']['concentration'][0, 1:].copy(), k=K)
    with pytest.warns(CalibrationWarning, match='residuals are zero'):
        result = calibrator.uncertainty()
    assert result.standard_errors[0] == 0.0 and np.isnan(result.correlation[0, 0])
    assert_array_equal(result.lower, result.values)
    assert_array_equal(result.upper, result.values)


def test_parameter_at_bound_is_held_fixed():
    lab = decay(k=0.5)
    lab.add_species('B', 1.0)
    lab.constants['j'] = 0.5
    lab.rates['RB'] = 'j * B'
    lab.dcdt['B'] = '-RB'
    calibrator = Calibrator(lab)
    calibrator.add_parameter('k', 0.1, 1.0)
    calibrator.add_parameter('j', 0.1, 10.0)
    calibrator.add_measurement('A', noisy(0), T)
    calibrator.add_measurement('B', np.exp(-0.7 * T) + 0.01 * np.sin(31 * T), T)
    calibrator.run(method='least_squares')
    with pytest.warns(CalibrationWarning, match="'k' lie at a bound"):
        result = calibrator.uncertainty()
    assert result.at_bound == ('k',)
    assert np.isnan(result['k'].standard_error) and np.isfinite(result['j'].standard_error)


def test_uncertainty_leaves_lab_solved_at_optimum():
    calibrator = fitted(noisy(0))
    calibrator.lab.constants['k'] = 5.0
    result = calibrator.uncertainty()
    reference = decay(k=result.values[0])
    reference.solve(verbose=False)
    assert calibrator.lab.constants['k'] == result.values[0]
    assert_array_equal(calibrator.lab.species['A']['concentration'],
                       reference.species['A']['concentration'])


def test_uncertainty_result_is_read_only_and_printable():
    result = fitted(noisy(0)).uncertainty()
    assert isinstance(result['k'], ParameterEstimate)
    with pytest.raises(ValueError):
        result.standard_errors[0] = 1.0
    text = str(result)
    assert text.startswith('Parameter uncertainty') and '95 % lower' in text
    assert result.summary().startswith('1 parameter, 10 observations')
    restored = pickle.loads(pickle.dumps(result))
    assert restored.names == ('k',)
    assert_array_equal(restored.covariance, result.covariance)
    assert not restored.covariance.flags.writeable

    sensitivity = fitted(noisy(0)).sensitivity()
    restored = pickle.loads(pickle.dumps(sensitivity))
    assert restored.outputs == ('A',)
    assert_array_equal(restored.elasticities['A'], sensitivity.elasticities['A'])
    assert not restored.elasticities['A'].flags.writeable
    assert not restored.times['A'].flags.writeable
    assert not restored.values.flags.writeable
    for report in (result, sensitivity):
        with pytest.raises(KeyError, match='missing'):
            report['missing']


@pytest.mark.parametrize('kwargs', [
    {'confidence': 1.0}, {'confidence': 0}, {'rel_step': 0}, {'rank_rtol': -1},
])
def test_uncertainty_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        fitted(noisy(0)).uncertainty(**kwargs)


# --- sensitivity() ---------------------------------------------------------------

def test_sensitivity_of_decay_is_minus_k_t_before_run():
    calibrator = Calibrator(decay(k=K))
    calibrator.add_parameter('k', 0.1, 10.0)
    calibrator.add_measurement('A', noisy(0), T)
    result = calibrator.sensitivity()
    y = np.exp(-K * T)
    assert_allclose(result.elasticities['A'][:, 0], -K * T, rtol=1e-3)
    assert_allclose(result['k']['A'], np.linalg.norm(K * T * y) / np.linalg.norm(y), rtol=1e-3)
    assert calibrator.lab.constants['k'] == K
    reference = decay(k=K)
    reference.solve(verbose=False)
    assert_array_equal(calibrator.lab.species['A']['concentration'],
                       reference.species['A']['concentration'])


def test_sensitivity_zero_parameter_and_zero_output_are_nan():
    lab = decay(k=K, expression='k * A + j', j=0.0)
    lab.add_species('B', 0.0)
    lab.dcdt['B'] = '0'
    calibrator = Calibrator(lab)
    calibrator.add_parameter('k', 0.1, 10.0)
    calibrator.add_parameter('j', 0.0, 1.0)
    calibrator.add_measurement('A', noisy(0), T)
    calibrator.add_measurement('B', np.zeros(T.size), T)
    with pytest.warns(CalibrationWarning) as caught:
        result = calibrator.sensitivity()
    messages = ' '.join(str(w.message) for w in caught)
    assert "'j' are zero" in messages and "'B' are all zero" in messages
    assert np.isnan(result['j']['A']) and np.isnan(result['k']['B'])
    assert np.isfinite(result['k']['A'])


def test_sensitivity_labels_depth_series_and_plots_headless():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    col = Column(length=10, dx=0.5, tend=1.0, dt=0.05)
    col.add_species(theta=0.8, name='A', D=1.0, init_conc=0.4, bc_top_value=1.0,
                    bc_top_type='dirichlet', bc_bot_value=0, bc_bot_type='flux')
    col.constants['k'] = 0.7
    col.rates['R'] = 'k * A'
    col.dcdt['A'] = '-R'
    col.solve(verbose=False)
    calibrator = Calibrator(col)
    calibrator.add_parameter('k', 0.1, 2.0)
    for depth in (1.0, 3.0):
        index = int(depth / 0.5)
        calibrator.add_measurement('A', col.species['A']['concentration'][index, 4::4].copy(),
                                   col.time[4::4], depth=depth)
    result = calibrator.sensitivity()
    assert result.outputs == ('A@3', 'A@1')
    try:
        ax = result.plot()
        assert len(ax.patches) == 2 and ax.get_xticklabels()[0].get_text() == 'k'
    finally:
        plt.close('all')


# --- add_measurement(sigma=...) and unchanged behaviour --------------------------

@pytest.mark.parametrize('sigma', [0.0, -1.0, np.nan, [1.0, 2.0], 'bad', 1j])
def test_sigma_must_be_positive_with_matching_length(sigma):
    calibrator = Calibrator(decay())
    with pytest.raises(ValueError, match='sigma'):
        calibrator.add_measurement('A', [1.0, 0.9, 0.8], [0.1, 0.2, 0.3], sigma=sigma)


def test_sigma_does_not_change_metric_error():
    calibrator = Calibrator(decay())
    calibrator.lab.solve(verbose=False)
    calibrator.add_measurement('A', noisy(0), T, sigma=0.5)
    calibrator.estimate_error(disp=False)
    plain = Calibrator(calibrator.lab)
    plain.add_measurement('A', noisy(0), T)
    plain.estimate_error(disp=False)
    assert calibrator.error == plain.error


@pytest.mark.parametrize('lower', [-2.0, 0.0])
def test_zero_rate_uses_bound_span_for_step_when_free(lower):
    lab = decay(k=0.0, expression='k + 10 * k**3')
    lab.non_negative_rates = False
    cal = Calibrator(lab)
    cal.add_parameter('k', lower, 3.0)
    cal.add_measurement('A', np.ones_like(T), T, sigma=SIGMA)
    cal.run(method='least_squares', metric_fun=rmse)
    if lower == 0:
        with pytest.warns(CalibrationWarning, match="'k' lie at a bound"):
            result = cal.uncertainty(absolute_sigma=True)
        assert np.isnan(result['k'].standard_error)
        assert result.rank == 0 and result.singular_values.size == 0
    else:
        result = cal.uncertainty(absolute_sigma=True)
        assert result['k'].value == 0
        step = 0.01 * (3.0 - lower)
        expected = SIGMA / ((1 + 10 * step**2) * np.linalg.norm(T))
        assert_allclose(result['k'].standard_error, expected, rtol=1e-12)


def test_nan_observation_is_excluded_from_residuals_and_dof():
    observed = noisy(0)
    observed[3] = np.nan
    sigma = 0.01 + 0.02 * T
    calibrator = fitted(observed, sigma=sigma)
    result = calibrator.uncertainty()
    keep = ~np.isnan(observed)
    simulated = calibrator.lab.species['A']['concentration'][0, 1:]
    expected = (simulated[keep] - observed[keep]) / sigma[keep]
    assert_allclose(calibrator.res.fun, expected)
    assert result.n_observations == 9 and result.dof == 8
    assert abs(result['k'].value - K) < 0.1


def test_least_squares_uses_the_selected_batch_cell():
    lab = Batch(tend=1.0, dt=0.1, ode_method='rk4', N=3)
    lab.add_species('A', init_conc=[1.0, 3.0, 4.0])
    lab.constants['k'] = 1.5
    lab.dcdt['A'] = '-k * A'
    cal = Calibrator(lab)
    cal.add_parameter('k', 0.1, 10.0)
    observed = 4.0 * np.exp(-K * T)
    cal.add_measurement('A', observed, T, depth=2)
    cal.run(method='least_squares')
    assert cal.res.x[0] == pytest.approx(K, abs=1e-4)
    simulated = lab.species['A']['concentration'][2, 1:]
    assert_allclose(cal.res.fun, simulated - observed)


def test_sensitivity_falls_back_to_one_side_and_restores_after_failure(monkeypatch):
    lab = decay(k=K)
    cal = Calibrator(lab)
    cal.add_parameter('k', 0.1, 10.0)
    cal.add_measurement('A', noisy(0), T)
    solve = lab.solve
    errors = []

    def fragile(verbose=False):
        if lab.constants['k'] > K:
            errors.append(ODESolverError('positive probe failed'))
            raise errors[-1]
        solve(verbose=verbose)

    monkeypatch.setattr(lab, 'solve', fragile)
    result = cal.sensitivity()
    reference, minus = decay(k=K), decay(k=K * 0.99)
    reference.solve(verbose=False)
    minus.solve(verbose=False)
    y = reference.species['A']['concentration'][0, 1:]
    perturbed = minus.species['A']['concentration'][0, 1:]
    assert len(errors) == 1
    assert_allclose(result.elasticities['A'][:, 0], (y - perturbed) / (0.01 * y))
    assert_array_equal(lab.species['A']['concentration'][0, 1:], y)

    def both_fail(verbose=False):
        if lab.constants['k'] != K:
            errors.append(ODESolverError('probe failed'))
            raise errors[-1]
        solve(verbose=verbose)

    monkeypatch.setattr(lab, 'solve', both_fail)
    with pytest.raises(RuntimeError, match="'k' was perturbed") as error:
        cal.sensitivity()
    assert error.value.__cause__ is errors[-1]
    assert len(errors) == 3 and lab.constants['k'] == K


def test_diagnostics_and_least_squares_reject_array_constants():
    cal = fitted(noisy(0))
    cal.lab.constants['k'] = np.array([1.0, 2.0, 3.0])
    for diagnostic in (cal.sensitivity, cal.uncertainty):
        with pytest.raises(TypeError, match="'k'.*real scalar"):
            diagnostic()
    cal.add_parameter('k', 0.1, 10.0)
    with pytest.raises(TypeError, match="'k'.*real scalar"):
        cal.run(method='least_squares')


def test_calibration_result_types_are_available_at_package_root():
    from porousmedialab import ParameterSensitivity, ParameterUncertainty
    from porousmedialab import calibrator

    assert CalibrationWarning is calibrator.CalibrationWarning
    assert ParameterSensitivity is calibrator.ParameterSensitivity
    assert ParameterUncertainty is calibrator.ParameterUncertainty


def test_calibration_guide_example(tmp_path, monkeypatch):
    import matplotlib
    import matplotlib.pyplot as plt

    guide = Path(__file__).resolve().parents[1] / 'docs' / 'how-to' / 'calibration.md'
    example = guide.read_text().split('```python\n', 1)[1].split('```', 1)[0]
    monkeypatch.chdir(tmp_path)
    with matplotlib.rc_context({'backend': 'Agg'}):
        try:
            exec(compile(example, str(guide), 'exec'), {})
        finally:
            plt.close('all')


def test_diagnostics_dataframes_keep_parameter_names_and_values():
    pytest.importorskip('pandas')
    cal = fitted(noisy(0))
    uncertainty, sensitivity = cal.uncertainty(), cal.sensitivity()
    estimates, elasticities = uncertainty.to_dataframe(), sensitivity.to_dataframe()
    assert estimates.shape == (1, 4) and elasticities.shape == (1, 1)
    assert estimates.index.name == elasticities.index.name == 'parameter'
    assert estimates.loc['k', 'standard_error'] == uncertainty['k'].standard_error
    assert elasticities.loc['k', 'A'] == sensitivity['k']['A']
