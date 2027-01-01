# Plotting Results

Use `porousmedialab.plot` for publication-ready Matplotlib figures without mutating global `rcParams`, or the legacy `Batch` and `Column` plotting methods for quick exploratory plots.

## `porousmedialab.plot` (recommended)

`porousmedialab.plot` imports lazily via `from porousmedialab import plot` (or `porousmedialab.plot`), requires only NumPy and Matplotlib (no pandas, seaborn, or xarray), never calls `plt.show()`, and accepts an existing Matplotlib `Axes` via `ax=` (or `axes=` for `plot.fit`; `plot.panel` creates its own grid).

### Supported sources

| Function | Accepted sources |
| --- | --- |
| `plot.time_depth(source, species, ...)` | History `Column`, `Recorder` of a `Column` |
| `plot.profiles(source, species, ...)` | History `Column`, streaming `Column` (`times=None`), `Recorder` of a `Column` |
| `plot.timeseries(source, species, ...)` | History `Batch`, history `Column`, `Recorder` |
| `plot.panel(source, species=None, kind=...)` | Same as chosen `kind` (`'profiles'`, `'time_depth'`, `'timeseries'`) |
| `plot.boundary_fluxes(source, species, ...)` | History `Column`, `Recorder` of a `Column` |
| `plot.budget(source, species, ...)` | `Recorder` only (per-step ledger) |
| `plot.closure(source, species=None, ...)` | `Batch`, `Column` (history or streaming), `Recorder`, `MassBalance` |
| `plot.pathways(source, reactions=None, ...)` | History `Column`, monolithic `Column` `Recorder` |
| `plot.fit(calibrator, ...)` | Fitted `Calibrator` (also via `calibrator.plot_final_results()`) |
| `plot.style(name='paper')` | Context manager (`'paper'` or `'talk'`) restoring `rcParams` on exit |

```python
from porousmedialab import plot

with plot.style("paper"):
    ax = plot.time_depth(column, "O2", time_unit="d", robust=True)
    ax.figure.savefig("o2_time_depth.png")

fig, axes = plot.panel(column, ["O2", "DIC", "pH"], kind="profiles", ncols=3)
```

### Depth convention

Depth is stored and plotted as a positive coordinate (`+x`) and drawn downward with the idempotent `ax.yaxis.set_inverted(True)`. Calling `plot.profiles` multiple times on the same `Axes` keeps depth pointing downward.

### Boundary flux sign convention

Boundary inputs (`Flux`, `TotalFlux`) are positive into the column at both ends, while ledgers and `Column.boundary_flux()` are positive outward from the sediment. `plot.boundary_fluxes` exposes this explicitly through `positive`:

| `positive` | Meaning | Y-axis direction label |
| --- | --- | --- |
| `'out'` (default) | Positive leaving the sediment (matches `boundary_flux` and `Recorder.ledger`) | `positive out of sediment` |
| `'in'` | Positive entering the sediment (matches prescribed `Flux` / `TotalFlux` sign) | `positive into sediment` |

Pass `side='top'`, `'bottom'`, or `'both'`, `rate=True` (step-mean flux with `steps-pre`) or `rate=False` (cumulative exchange), and `include_nonlocal=True` to include nonlocal exchange and `top + nonlocal` when active.

### Budget scopes (`plot.budget`)

`plot.budget(rec, species, scope=...)` plots every term as its contribution to the chosen scope inventory (positive adds), so `change == sum(contributions) + residual` per step:

| `scope` | Change line | Contribution terms |
| --- | --- | --- |
| `'sediment'` | `inventory change` | `top boundary` (`-top_flux`), `bottom boundary` (`-bottom_flux`), `nonlocal exchange` (`-nonlocal_`), `reaction`, `clamp`, `henry`, `acid-base` |
| `'reservoir'` | `reservoir change` | `SWI flux` (`top_flux`), `nonlocal exchange` (`nonlocal_`), `source` |
| `'combined'` | `total change` | `bottom boundary` (`-bottom_flux`), `source`, `reaction`, `clamp`, `henry`, `acid-base` |

All-zero contribution terms are omitted; the change line and residual line are always drawn.

### Reaction pathways (`plot.pathways`)

For history `Column` runs, each reaction rate is integrated with its carrier volume fraction weight `w_r` from `_monolithic.build_rate_weights` times `control_volumes` (dict-API rates without `per` use bulk weight 1.0), matching the monolithic `rate_amounts` ledger. Call `column.reconstruct_rates()` before `plot.pathways(column)` after adaptive solvers (`'scipy'`, `'scipy_sequential'`, `'batched_stiff'`). After `reconstruct_rates()`, this integral is wrong for a reaction that stays on a switch: see `estimated_rates` in {doc}`export`.

### Calibration fits (`plot.fit` and `Calibrator.plot_final_results`)

```python
fig, axes = calibrator.plot_final_results(residuals=True, ncols=2)
```

`plot.fit` applies `calibrator.res.x` and solves `calibrator.lab` once so the plotted model curve and residuals match the fitted optimum.

### Style presets (`plot.style`)

`with plot.style("paper"):` and `with plot.style("talk"):` apply compact publication or presentation typography via `matplotlib.rc_context` and restore `matplotlib.rcParams` cleanly on exit.

## Legacy `Batch` and `Column` plotting methods

Legacy methods remain available on `Batch` and `Column` for backward compatibility, now accepting acid-base diagnostics, returning their `Axes` (or lists of `Axes`), supporting keyword-only `ax=` on single-figure helpers (which makes `ax` current via `plt.sca(ax)`), and including `Column.plot_fractions(idx=0)`.

```python
# Batch legacy methods
batch.plot("O2")
batch.plot_profiles()
batch.reconstruct_rates()
batch.plot_rates()
batch.plot_deltas()
batch.plot_fractions()

# Column legacy methods
column.plot_profiles()
column.plot_profile("O2")
column.contour_plot("O2")
column.plot_depths("O2")
column.plot_times("O2")
column.plot_fractions(idx=0)
```

Streaming models (`streaming=True`) keep only a two-sample rolling buffer. `plot_profile()`, `plot_profiles()`, and `custom_plot()` inspect the live profile on streaming models; legacy time-axis plotters raise `RuntimeError` directing you to record the run with `porousmedialab.Recorder` and plot it with `porousmedialab.plot`.
