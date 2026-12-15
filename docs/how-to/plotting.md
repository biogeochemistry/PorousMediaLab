# Plotting Results

Visualize concentration profiles, depth-time contours, time series, reaction rates, concentration deltas, and acid-base fractions with built-in `Batch` and `Column` plotting helpers.

## Batch plotting methods

Plots label axes with declared `time` and `concentration` units when set on the model. When `time_factor != 1`, rescaled time and rate axes keep generic labels.

```python
# Plot a single species (pass idx=k for cell k in Batch(N > 1))
batch.plot("O2")

# Plot all registered species
batch.plot_profiles()

# Reconstruct and plot reaction rates (required after adaptive solvers)
batch.reconstruct_rates()
batch.plot_rates()
batch.plot_rate("aerobic")

# Plot concentration rates of change (deltas)
batch.plot_deltas()
batch.plot_delta("O2")

# Plot acid-base speciation fractions
batch.plot_fractions()
```

The adaptive solvers (`'scipy'`, `'scipy_sequential'`, `'batched_stiff'`) leave `estimated_rates` at zero during integration. Call `reconstruct_rates()` before plotting rates. `plot_deltas()` works directly from stored concentration changes.

## Column plotting methods

Axes and colorbars include declared units when all required units are set. With `contour_plot(days=True)`, the rescaled time axis keeps the generic `Time` label.

```python
# Final concentration profiles for all species or a single species
column.plot_profiles()
column.plot_profile("O2")

# Depth vs. time contour plots
column.contour_plot("O2")
column.plot_contourplots()

# Time series at specific depths (in declared length units)
column.plot_depths("O2", [1, 5, 10])

# Depth profiles at specific times
column.plot_times("O2", [0.1, 0.5, 1.0])

# Reconstruct and plot reaction rate contours
column.reconstruct_rates()
column.plot_contourplots_of_rates()
```

### Rate reconstruction with `batched_stiff`

When `ode_method='batched_stiff'`, `reconstruct_rates()` evaluates expressions with the SciPy rate evaluator, which evaluates both branches of `where(cond, a, b)` eagerly. Keep both branches numerically evaluable on stored profiles if you plan to call `reconstruct_rates()`.

## Custom Matplotlib figures

All stored arrays are standard NumPy arrays, so you can build publication figures directly with Matplotlib:

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
mesh = ax.pcolormesh(column.time, column.x, column.O2.concentration, shading="nearest")
ax.invert_yaxis()  # Depth positive downward
ax.set_xlabel("Time [yr]")
ax.set_ylabel("Depth [cm]")
fig.colorbar(mesh, ax=ax, label="O2 [mmol/L]")
```

Note that streaming models (`streaming=True`) keep only a two-slot rolling buffer: `plot_profile()` and `plot_profiles()` inspect the live profile, whereas time-axis plots require either history mode (`streaming=False`) or collecting profiles externally from `column.state`.
