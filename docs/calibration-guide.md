# Calibration Guide

Use `Calibrator` to fit scalar constants in a `Batch` or `Column` to measured
concentrations. Register each constant and its lower and upper bounds. Use
`None` for an open bound. The registered starting value must lie within the
bounds, and the lower bound must be strictly below the upper bound.

## Fit a decay rate

```python
import numpy as np
from porousmedialab import Batch, Calibrator

model = Batch(tend=1.0, dt=0.1, ode_method="rk4")
model.add_species("A", init_conc=1.0)
model.constants["k"] = 1.5
model.rates["R"] = "k * A"
model.dcdt["A"] = "-R"

times = model.time[1:]
rng = np.random.default_rng(0)
observed = np.exp(-2.0 * times) + rng.normal(0.0, 0.01, times.size)

cal = Calibrator(model)
cal.add_parameter("k", 0.1, 10.0)
cal.add_measurement("A", observed, times, sigma=0.01)
cal.run(method="least_squares")

print(cal.uncertainty(absolute_sigma=True))
sensitivity = cal.sensitivity()
sensitivity.plot()
```

`least_squares` minimizes the sum of squared residuals. Each residual is
`(simulated - observed) / sigma` at a matched timestamp. Supply a positive
finite `sigma` in the same units as the observations, either one number for
the series or one per observation. The default weight uses `sigma=1`.
NaN observations are dropped. Use `depth` for the measurement coordinate in
a `Column` or the zero-based cell index in a multi-cell `Batch`.

Weighting keeps large concentration or high-variance series from
dominating the fit. In the Roden example, the unweighted fit gives
`k1 = 1.68e-6` and is driven by Fe2 and CO2 concentrations near 20 mM.
Setting each series' `sigma` to 5% of its maximum gives
`k1 = 1.158e-6` with a standard error of `3.7e-8`. A Nelder-Mead fit using
`norm_rmse` gives `k1 = 1.117e-6`. The [Roden tutorial](tutorials/batch-roden.md)
runs these fits step by step.

With `least_squares`, `metric_fun` controls the final reported error. Existing
`minimize` methods still optimize the selected metric and ignore `sigma`.
A central-difference Jacobian can require two model solves per free parameter,
so each least-squares iteration may be expensive for a slow Column model.

### Solver tolerances

If a fit stops near its starting value, try setting `rtol=1e-6` on your model
or using a fixed-step solver at a suitable `dt`. Adaptive step selection at
the default `rtol=1e-3` caused relative output jumps around `1e-4` between nearby
parameter values in the Roden example. These jumps can obscure derivatives
estimated by finite differences.

## Read the uncertainty estimates

`cal.uncertainty()` evaluates the weighted residual Jacobian at the fitted
parameters. The result includes standard errors, confidence intervals,
covariance, correlation and numerical rank. Use `result["k"]` for one
parameter or `result.to_dataframe()` for a table.

| Result | Interpretation |
| --- | --- |
| Finite standard error | The local data support an estimate of the parameter. |
| `inf` standard error | The data cannot identify the parameter separately. Its interval is unbounded. |
| `nan` standard error | The parameter sits at a bound and the Jacobian treats it as fixed. |

The default 95% interval uses a Student t quantile with `n - p` degrees of
freedom, where `n` is the matched observation count and `p` is the number of
registered parameters. Use `absolute_sigma=True` and supply known measurement
standard deviations to use a normal quantile. The linearized intervals can
extend beyond the fitting bounds and are approximate for nonlinear models.
`CalibrationWarning` names bound-active and unidentifiable parameters. After
a different optimizer, the intervals still assume a least-squares optimum.

## Compare local sensitivities

`cal.sensitivity()` uses the current constants, so you can call it at
nominal parameters before fitting. For each matched output value `y_i` and
parameter `p`, the signed elasticity is `(dy_i/dp) * p / y_i`. The table
and grouped bar chart report `|p| * ||dy/dp|| / ||y||` for each measured
series. This dimensionless summary is the output-squared-weighted RMS
elasticity. Use `result.elasticities` for the pointwise signs and
`result.plot(ax=...)` to draw into existing Matplotlib axes.

An individual zero output has undefined pointwise elasticity. A zero
parameter or an all-zero output series also has undefined summary sensitivity
and raises a `CalibrationWarning`. Both diagnostics use a 1% relative
finite-difference step by default and accept a different `rel_step`.
