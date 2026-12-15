# Accessing and Exporting Data

Read stored arrays directly, export history runs to `xarray.Dataset` or `pandas.DataFrame`, and save or reload HDF5 archives with declared unit metadata.

## Direct array access

```python
# Column concentration array: shape (N, T)
conc = column.O2.concentration
x = column.x
time = column.time

profile_at_t10 = column.O2.concentration[:, 10]
timeseries_at_d5 = column.O2.concentration[5, :]

# Batch(N=1) concentration time series
conc_batch = batch.O2.concentration[0]
```

### Public result fields vs. internal solver state

| Field | Role | Meaning |
| --- | --- | --- |
| `model.time`, `column.x` | Public result | Stored times `(T,)` and node depths `(N,)`. |
| `species[name].concentration`, `diagnostics[name].concentration` | Public result | Stored concentrations, shape `(N, T)`. Column `0` holds initial conditions. |
| `estimated_rates[name]` | Public result | Reaction rates, shape `(N, T)`. After `reconstruct_rates()`, column `i` evaluates the rate at `time[i]`. Adaptive solvers store zeros until reconstruction. |
| `species[name].rates` | Public result | After `reconstruct_rates()`, shape `(N, T - 1)` holding forward differences divided by `dt` for all processes together, labelled by interval start. |
| `init_conc`, `theta`, `D`, `w`, `bc_*`, `phase`, `allow_negative`, `negative_policy`, `int_transport` | Setup input | Model configuration stored per species. |
| `AL`, `AR`, `AL_lu`, `B`, `alpha`, `_`-prefixed keys, `profiles`, `dynamic_functions` | Internal | Solver state that may change between releases. |

## Exporting to `xarray`

Install the `[export]` extra with `pip install "porousmedialab[export]"`, then call `to_xarray()`:

```python
ds = column.to_xarray()
```

- **Column:** variables have dimensions `('x', 'time')`.
- **Batch:** variables have dimensions `('time',)` for `N=1` and `('cell', 'time')` for `N > 1` (`cell` starts at `0`).
- Each variable carries a `kind` attribute (`'species'`, `'diagnostic'`, or `'rate'`) and declared `units` where applicable; rates also include their `expression`.
- Dataset attributes record model constants and declared units (`units_length`, `units_time`, `units_concentration`, which are reserved attribute names).
- Give species, diagnostics, and rates distinct names that do not collide with coordinates (`x`, `time`, `cell`).
- For interval concentration changes matching reconstructed species rates (labelled by interval end), compute `ds["O2"].diff("time") / model.dt`.

## Exporting to `pandas`

```python
# Column: select nearest depths and times
df = column.to_dataframe("O2", x=[2.0, 5.0], time=1.0)

# Batch: select nearest times (x must be None)
df_batch = batch.to_dataframe(["O2"], time=[0.1, 0.2])
```

- Columns are `time, x, species, value` for `Column`, `time, species, value` for `Batch(N=1)`, and `time, cell, species, value` for `Batch(N > 1)`.
- Requested coordinates snap to the nearest stored grid node (ties go to the lower coordinate), and the table reports the actual coordinates used. Coordinates more than half an end step outside the grid raise `ValueError`.
- Filter `x` and `time` on large runs to keep tables compact.

## Saving to HDF5

```python
column.save_results_in_hdf5("results.h5")
```

The HDF5 archive stores:

- `time` (and `x` for columns)
- `concentrations` (all species)
- `estimated_rates` (calculated or reconstructed rates)
- `parameters` (model constants)
- Root attributes `units_length`, `units_time`, and `units_concentration` when units are declared

Read unit metadata back with:

```python
from porousmedialab.saver import load_units_from_hdf5

units = load_units_from_hdf5("results.h5")  # {} if no units were declared
```

`to_xarray()`, `to_dataframe()`, and `save_results_in_hdf5()` require history mode (`streaming=False`). In streaming mode, read `model.state` and `StepReport` objects from each `step(dt)` call.
