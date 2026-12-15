# Streaming Mode, Checkpoints, and Restarts

Drive a `Batch` or `Column` one step at a time with `streaming=True`, inspect exact per-step `StepReport` ledgers, implement checkpoint/retry loops with `get_state()` and `set_state()`, and save or load CSV restart profiles.

## Driving a model with `streaming=True`

Choose `streaming=True` when coupling PorousMediaLab to an external driver, adapting outer step widths dynamically, or running long simulations without storing full `(N, T)` arrays in memory.

### Streaming Column with checkpoint and retry

```python
import numpy as np
from porousmedialab import Column, Fixed

column = Column(length=4, dx=0.1, tend=1, dt=0.01, streaming=True, porosity=0.8)
column.add_species("A", D=0.02 + 0.01 * column.x, init_conc=1, top=Fixed(1))
column.set_boundary("A", top=Fixed(1.2))

checkpoint = column.get_state()
reports = [column.step(0.01)]
if reports[0].top_flux["A"] < -0.0082:
    column.set_state(checkpoint)
    reports = [column.step(0.005), column.step(0.005)]

column.update_diffusion("A", np.full(column.N, 0.03))
```

### Streaming Batch

```python
from porousmedialab import Batch

batch = Batch(tend=1, dt=0.01, N=3, streaming=True)
batch.add_species("A", [1.0, 2.0, 3.0])
batch.constants["k"] = 0.1
batch.dcdt["A"] = "-k * A"

batch.set_constants(k=[0.1, 0.2, 0.3])
batch.set_state({"A": [1.5, 2.0, 2.5]})
checkpoint = batch.get_state()
report = batch.step(0.02)
updated_profiles = batch.state
batch.set_state(checkpoint)
```

In streaming mode, `tend` is metadata and the constructor's `dt` is the nominal width. Each `step(dt)` commits a positive finite time width and advances `current_time` and `step_index`. All five reaction solvers support streaming.

## Reading `StepReport`

Each committed `step(dt)` returns a frozen `StepReport` with read-only mappings over physical species:

- **Column:** `inventory_start`, `inventory_end`, `top_flux`, `top_advective`, `bottom_flux`, `bottom_advective`, `nonlocal_`, `reaction_amounts`, `clamp_amounts`, `henry_amounts`, `acid_base_amounts` (all in concentration times length per bulk area, **outward positive** at both boundaries). Diffusive exchange (including Dirichlet re-pins) is `top_flux - top_advective` and `bottom_flux - bottom_advective`.
- **Batch:** inventories and reaction, clamp, Henry, and acid-base amounts are read-only length-`N` arrays in concentration units; boundary and nonlocal fluxes are zero.
- **Monolithic and Reservoir extras:** `rate_amounts`, `monolithic_solver_stats`, `reservoir_top`, and `reservoir_delta` (see {doc}`monolithic-and-reservoir`).

For every Column species, the discrete step balance closes to roundoff:

$$\Delta I = I_{\text{end}} - I_{\text{start}} = -\text{top\_flux} - \text{bottom\_flux} - \text{nonlocal\_} + \text{reaction\_amounts} + \text{clamp\_amounts} + \text{henry\_amounts} + \text{acid\_base\_amounts}$$

## Checkpoints (`StepState`) and profile imports

- `get_state()` captures a `StepState` snapshot of profiles, clock, equilibrium bindings, telemetry, and (for monolithic reservoir columns) pending reservoir resets. Capture it after configuring inputs for the upcoming step.
- `set_state(checkpoint)` restores exact replay state on a compatible streaming model (same grid, constructor route, coupling mode, and package version).
- `model.state` returns independent copies of the live physical profiles. `set_state(mapping)` imports new profile vectors (refreshing warm chemistry diagnostics) without resetting the clock.
- A failed `step()` automatically rolls back to the last committed state.
- `reset()` restores the initial setup seeds and permits structural model edits (adding species, rates, or phase declarations).

Each transported species caches up to 8 LU factorizations keyed by `(dt, boundary_kinds)`. Changing boundary values reuses factors; changing `theta`, `density`, `w`, or `D` retires affected factors.

Note that `solve()`, `integrate_one_timestep()`, `reconstruct_rates()`, `model.to_xarray()`, `model.to_dataframe()`, `model.to_netcdf()`, `save_results_in_hdf5()`, and `ColumnWaterFlow` require history mode (`streaming=False`). In streaming mode, attach a {class}`~porousmedialab.Recorder` or read `column.state`, `inventory(..., -1)`, `boundary_flux(..., -1)`, `nonlocal_exchange(..., -1)`, and `StepReport` objects directly.

## Recording streaming runs with `Recorder`

Attach {class}`~porousmedialab.Recorder` to any `streaming=True` `Batch` or `Column` to capture strided concentration snapshots alongside an every-step conservation and solver-telemetry ledger:

```python
import pickle
from porousmedialab import Column, Fixed, Recorder

column = Column(length=4, dx=0.1, tend=1, dt=0.01, streaming=True, porosity=0.8)
column.add_species("A", D=0.02, init_conc=1.0, top=Fixed(1.0))

rec = Recorder(column, every=10)
for _ in range(100):
    rec.append(column.step(0.01))

# NumPy access without pandas
profile = rec.concentration("A")
top_flux = rec.ledger("top_flux", "A")

# Tabular balances, solver stats, and NetCDF/xarray exports
sediment_budget = rec.budget(scope="sediment")
stats = rec.solver_stats()
ds = rec.to_xarray(cf_metadata=True, include_grid=True)
rec.to_netcdf("streaming_run.nc")
```

### Snapshots, stride, and automatic rollback

- `Recorder(model, species=None, *, every=1, keep_reports=False)` captures an initial snapshot at construction and takes subsequent snapshots whenever `report.step_index % every == 0`. Use `every=1` or choose a step count divisible by `every` when you need the final step snapshotted.
- On a fresh acid-base model, equilibrium is first solved inside step 1, so the initial `t0` snapshot holds `NaN` for `pH` and acid-base diagnostics and matches history mode bitwise for every step `k >= 1`.
- Passing each committed `StepReport` through `rec.append(model.step(dt))` records an every-step ledger independent of `every` and returns the same `report`.
- Rolling back with `model.set_state(checkpoint)` or `model.reset()` and appending the retried step automatically calls `rec.truncate(report.step_index - 1)` so retried entries overwrite superseded history cleanly. If rollback empties snapshots on a live-constructed `Recorder` started on an already-stepped model with `every > 1`, a live snapshot is retaken for that step so profile exports remain valid.
- Missing steps (`report.step_index > frontier + 1`), stale reports, or model structure changes raise without mutating the `Recorder`.

### Read-only metadata, ledgers, and per-step budgets

- Read-only properties expose `rec.species`, `rec.ledger_species` (empty tuple before the first append), `rec.rate_names` (in first-seen order), `rec.units` (read-only mapping captured at construction), `rec.time`, `rec.step_index`, `rec.x`, `rec.every`, `rec.keep_reports`, and `rec.model`.
- `rec.ledger(term, name=None)` returns independent NumPy arrays (`float64`, or `int64` for `step_index`) without requiring `pandas`.
- `rec.solver_stats()` returns a per-step `pandas.DataFrame` of clamp counts and `reaction_*` / `monolithic_*` solver counters.
- `rec.budget(species=None, *, scope="sediment")` returns per-step mass balances as a long `pandas.DataFrame`:
  - `scope="sediment"` (default): `inventory_change`, `top_flux`, `bottom_flux`, `nonlocal_`, `reaction`, `clamp`, `henry`, `acid_base`, `residual`. Boundary and `nonlocal_` terms are outward-positive from the sediment; source terms are positive into the sediment.
  - `scope="reservoir"`: `reservoir_delta`, `top_flux`, `nonlocal_`, `source`, `residual`, with `reservoir_delta` positive into the reservoir and `source = S * dt`. One-shot `Reservoir(conc=...)` resets change the reservoir outside any step, so summing `reservoir_delta` across steps does not equal `H * (C_top_end - C_top_start)` when resets occurred.
  - `scope="combined"`: `inventory_change`, `reservoir_delta`, `source`, `bottom_flux`, `reaction`, `clamp`, `henry`, `acid_base`, `residual`.

### Replaying stored reports and pickling across restarts

- `Recorder.from_reports(model, reports)` replays a sequence of stored `StepReport` objects into a ledger-only `Recorder`. For reservoir species, `reservoir_source` is derived as `reservoir_delta - top_flux - nonlocal_` (zero reservoir residual by construction). Profile methods (`concentration()`, `to_xarray()`, `to_dataframe()`, `to_netcdf()`) raise `ValueError` until live snapshots are appended.
- With `keep_reports=False` (the default), a `Recorder` can be pickled with `pickle.dump` / `pickle.load` without pickling the model: dataset metadata is frozen at pickle time and the restored instance is detached (`rec.model is None`). Call `rec.attach(model)` with a compatible streaming model (matching class, `N`, bitwise `x`, and recorded species) to resume recording.
- `Recorder(keep_reports=True)` retains raw `StepReport` objects in `rec.reports` and raises `TypeError` if pickled once reports have been recorded.

## Saving and loading CSV restart profiles

For simple warm-start restarts across scripts:

```python
column.save_final_profiles(directory="restart_profiles")
```

Load those CSV files back as initial conditions on a matching column:

```python
column.load_initial_conditions(directory="restart_profiles")
```
