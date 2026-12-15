# Parameter Calibration, Uncertainty, and Sensitivity

Use `Calibrator` to fit scalar constants in a `Batch` or `Column` to measured concentrations, compute linearized parameter uncertainty, and evaluate local sensitivities.

## Fit a decay rate with weighted least squares

Register each scalar constant with lower and upper bounds (`None` for an open bound). The starting value in `model.constants` must lie inside the bounds, and the lower bound must be strictly below the upper bound.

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

### Weighting and measurement matching

- `method="least_squares"` minimizes the sum of squared weighted residuals $(\text{simulated} - \text{observed}) / \sigma$ over matched timestamps.
- Supply a positive finite `sigma` in the same units as the observations (one scalar per series or one value per observation; default `sigma=1`). `NaN` observations are dropped automatically.
- Pass `depth` in `add_measurement(..., depth=...)` to select a spatial coordinate in a `Column` or a zero-based cell index in a multi-cell `Batch(N > 1)`.
- Weighting prevents high-concentration or high-variance species from dominating the objective. For example, on the Roden (2008) anoxic degradation dataset (where Fe2 and CO2 reach ~20 mM while NO3 and SO4 are ~1.5 mM), an unweighted fit gives `k1 = 1.68e-6` 1/s, setting `sigma` to 5% of each series maximum gives `k1 = 1.158e-6` 1/s (0.1000 1/d, SE `3.7e-8` 1/s), and a Nelder-Mead fit using `norm_rmse` gives `k1 = 1.117e-6` 1/s. {ref}`sphx_glr_gallery_calibration_plot_roden_calibration.py` runs the weighted and unweighted fits with uncertainty, sensitivity and residual plots ({doc}`../tutorials/batch-roden` describes the forward model).
- With `least_squares`, `metric_fun` controls the final reported error summary. SciPy `minimize` methods optimize `metric_fun` directly and ignore `sigma`.
- A central-difference Jacobian requires two model solves per free parameter per iteration, which can be expensive on large `Column` models.

### Solver tolerances during calibration

If an optimizer stalls near its starting guess, tighten `rtol` (for example `rtol=1e-6`) or use a fixed-step solver at a small `dt`. At the default `rtol=1e-3`, adaptive step-size changes can introduce ~`1e-4` relative jitter between neighboring parameter values, obscuring finite-difference derivatives.

## Reading uncertainty estimates

`cal.uncertainty()` evaluates the weighted residual Jacobian at the fitted parameters and returns a `ParameterUncertainty` object containing standard errors, confidence intervals, covariance, correlation matrix, and numerical rank. Index by parameter name (`result["k"]`) or call `result.to_dataframe()`.

| Standard error | Interpretation |
| --- | --- |
| Finite | The local data support an estimate of the parameter. |
| `inf` | The parameter is not separately identifiable from the data; its interval is unbounded. |
| `nan` | The parameter sits at an active bound and is treated as fixed by the Jacobian. |

- By default, 95% confidence intervals use a Student $t$ quantile with $n - p$ degrees of freedom ($n$ matched observations, $p$ registered parameters). Pass `absolute_sigma=True` with known measurement standard deviations to use a normal quantile.
- Linearized intervals are local approximations for nonlinear models and may extend past optimization bounds.
- `CalibrationWarning` flags bound-active and unidentifiable parameters.

## Comparing local sensitivities

`cal.sensitivity()` evaluates sensitivities at the current `model.constants` (usable before or after fitting). For matched output $y_i$ and parameter $p$, the pointwise signed elasticity is:

$$E_{i,p} = \frac{\partial y_i}{\partial p} \frac{p}{y_i}$$

The returned `ParameterSensitivity` object reports the dimensionless output-squared-weighted RMS elasticity per measured series:

$$S_p = |p| \frac{\|\partial y / \partial p\|_2}{\|y\|_2}$$

Access pointwise signs through `result.elasticities` and draw a grouped bar chart onto existing Matplotlib axes with `result.plot(ax=...)`. Individual zero outputs have undefined pointwise elasticity; zero parameters or all-zero series raise `CalibrationWarning`. Both `uncertainty()` and `sensitivity()` use a 1% relative finite-difference step by default (`rel_step=0.01`).
