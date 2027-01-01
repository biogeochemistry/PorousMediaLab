# Accessing and Exporting Data

Read stored arrays directly, export history or recorded streaming runs to `xarray.Dataset`, `pandas.DataFrame`, or NetCDF4/HDF5 (`h5netcdf`), convert diagnostic reports to DataFrames, and save or reload HDF5 archives with declared unit metadata.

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
| `estimated_rates[name]` | Public result | Reaction rates, shape `(N, T)`. After `reconstruct_rates()`, column `i` evaluates the rate at `time[i]`. Adaptive solvers store zeros until reconstruction. If a solution stays on a switch such as `where(O > Oc, V, 0)`, the stored rate is not the rate at which the reaction runs. At the end of a call the solver usually puts the concentration directly beside the threshold, on the side where the solution is for the shorter time (see [solvers](../science/solvers.md)). The stored rate is that of this side: `V` if the switch is on for less than half of the time, else 0. For the turnover, use `mass_balance()['P'].reaction` of a product `P` that only this reaction makes. |
| `species[name].rates` | Public result | After `reconstruct_rates()`, shape `(N, T - 1)` holding forward differences divided by `dt` for all processes together, labelled by interval start. |
| `init_conc`, `theta`, `D`, `w`, `bc_*`, `phase`, `allow_negative`, `negative_policy`, `int_transport` | Setup input | Model configuration stored per species. |
| `AL`, `AR`, `AL_lu`, `B`, `alpha`, `_`-prefixed keys, `profiles`, `dynamic_functions` | Internal | Solver state that may change between releases. |

## Exporting to `xarray`

Install the `[export]` extra (`xarray` and `h5netcdf`) with `pip install "porousmedialab[export]"`, then call `to_xarray()`:

```python
ds = column.to_xarray()
ds_cf = column.to_xarray(cf_metadata=True, include_grid=True)
```

- **Column:** variables have dimensions `('x', 'time')`.
- **Batch:** variables have dimensions `('time',)` for `N=1` and `('cell', 'time')` for `N > 1` (`cell` starts at `0`).
- Each variable carries a `kind` attribute (`'species'`, `'diagnostic'`, or `'rate'`) and declared `units` where applicable (`pH` and `Temperature` omit `units`); rates also include their `expression`.
- Dataset attributes record model constants and declared units (`units_length`, `units_time`, `units_concentration`, which are reserved attribute names).
- Pass `cf_metadata=True` to append CF-style coordinate attributes (`axis='T'` on `time`; `axis='Z'`, `positive='down'`, `standard_name='depth'` on `x`) and `pml_version` on dataset attributes (`pml_version` is reserved when `cf_metadata=True`). No `Conventions` attribute is written because PorousMediaLab time has no reference epoch.
- Pass `include_grid=True` on a `Column` to attach `porosity` (when defined) and `control_volumes` (with `units` when a length unit is declared) as non-dimension coordinates on `x`. Passing `include_grid=True` on a `Batch` raises `ValueError`.
- Give species, diagnostics, and rates distinct names that do not collide with coordinates (`x`, `time`, `cell`, and `porosity` or `control_volumes` when `include_grid=True`).
- For interval concentration changes matching reconstructed species rates (labelled by interval end), compute `ds["O2"].diff("time") / model.dt`.

## Exporting to NetCDF

Write a CF-style NetCDF4/HDF5 file directly with `to_netcdf()` (requires the `[export]` extra, `xarray` and `h5netcdf`):

```python
column.to_netcdf("results.nc")
```

- `to_netcdf()` exports `to_xarray(cf_metadata=True)` using `engine="h5netcdf"` by default so `int64` coordinates (such as `cell` on multi-cell `Batch` models) are preserved exactly in a deterministic NETCDF4/HDF5 container.
- Extra keyword arguments are forwarded to `xarray.Dataset.to_netcdf()` (for example `encoding=...` for HDF5 compression or an explicit `engine="scipy"` to use another xarray backend without requiring `h5netcdf`).
- Streaming runs use `Recorder.to_netcdf(path)` (see {doc}`streaming-and-checkpoints`).

## Exporting to `pandas`

```python
# Column: select nearest depths and times
df = column.to_dataframe("O2", x=[2.0, 5.0], time=1.0)

# Include estimated rates and declared unit strings
df_all = column.to_dataframe(include="all", units=True)

# Batch: select nearest times (x must be None)
df_batch = batch.to_dataframe(["O2"], time=[0.1, 0.2])
```

- Default columns (`include="species"`, `units=False`) are `time, x, species, value` for `Column`, `time, species, value` for `Batch(N=1)`, and `time, cell, species, value` for `Batch(N > 1)`.
- Pass `include="rates"` or `include="all"` to export estimated rates alongside a `kind` column (`'species'`, `'diagnostic'`, or `'rate'`).
- Pass `units=True` to append a trailing `unit` column matching the `units` attribute of `to_xarray()` (or `None` for `pH`, `Temperature`, or undeclared units).
- Requested coordinates snap to the nearest stored grid node (ties go to the lower coordinate), and the table reports the actual coordinates used. Coordinates more than half an end step outside the grid raise `ValueError`.
- Filter `x` and `time` on large runs to keep tables compact.

## Diagnostic DataFrames

Convert conservation and stability reports directly to `pandas.DataFrame` tables:

```python
mb_df = column.mass_balance().to_dataframe()
chk_df = column.check().to_dataframe()
```

- `MassBalance.to_dataframe()` returns one row per species for `Column` and `Batch(N=1)` (or one row per `(species, cell)` with an `int64` `cell` column for `Batch(N > 1)`), with run metadata stored in `frame.attrs`.
- `NumericalCheck.to_dataframe()` returns one row per check item (`species`, `quantity`, `value`, `limit`, `kind`, `ok`, `dx_max`, `dt_max`, `node`, `note`) with grid and unused-name summary metadata in `frame.attrs`.

## Saving to HDF5

```python
column.save_results_in_hdf5("results.h5")
```

Saving calls `reconstruct_rates()` before writing the archive. The archive stores the following entries.

- `time` (the time coordinate)
- `concentrations` (all species)
- `estimated_rates` (reconstructed rates)
- `rates` (rate expressions)
- `parameters` (model constants as strings)
- Root attributes `units_length`, `units_time`, and `units_concentration` when units are declared

The archive omits the column depth coordinate `x`. Use `to_xarray()` or `to_netcdf()` to export it.

Read unit metadata back with:

```python
from porousmedialab.saver import load_units_from_hdf5

units = load_units_from_hdf5("results.h5")  # {} if no units were declared
```

`model.to_xarray()`, `model.to_dataframe()`, `model.to_netcdf()`, and `model.save_results_in_hdf5()` require history mode (`streaming=False`). For streaming models, attach a {class}`~porousmedialab.Recorder` (see {doc}`streaming-and-checkpoints`) or read `model.state` and `StepReport` objects directly.
