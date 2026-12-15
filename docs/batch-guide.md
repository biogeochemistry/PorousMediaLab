# Batch Reactor Guide

The `Batch` class simulates 0-dimensional (0D) batch reactor experiments - closed systems where only reactions occur without spatial transport.

## Creating a Batch

```python
from porousmedialab.batch import Batch

batch = Batch(tend=40, dt=1)
```

**Parameters:**
- `tstart` (float): Start time of simulation (default `0`)
- `tend` (float): End time of simulation (in your chosen time units)
- `dt` (float): Timestep for integration, or nominal width in streaming mode
- `units` (mapping or None): Declared `time` and `concentration` units, such as
  `dict(time='d', concentration='mM')`. Either can be omitted. A `length` key
  raises `ValueError`. See [Declaring units and converting inputs](column-guide.md#declaring-units-and-converting-inputs)
  for supported units and `convert()`.
- `streaming` (bool): Keep a two-slot window for caller-controlled time steps (default `False`).
- `ode_method` (str): Reaction solver. Options are `'scipy'` (default),
  `'scipy_sequential'`, `'batched_stiff'`, `'rk4'` and `'butcher5'`.
- `reaction_backend` (str): `'numpy'` (default) or `'compiled'` for `'batched_stiff'`.
- `reaction_threads` (int): Compiled reaction workers. The default `1` uses the
  serial dispatcher. Higher values allow parallel work across cells.
- `N` (int): Number of independent reaction cells (default `1`). Pass it
  by keyword at construction.
- `rtol`, `atol` (float): Relative and absolute tolerances for the SciPy and batched stiff solvers.
  Defaults are `1e-3` and `1e-6`. Absolute tolerance is in concentration units.
- `scipy_method` (str): Integrator for `'scipy'` and the `'batched_stiff'` fallback. Options are
  `'LSODA'` (default), `'BDF'`, `'Radau'`, `'RK45'`, `'RK23'` and `'DOP853'`.
  `'scipy_sequential'` supports only `'LSODA'`.
- `ode_max_substeps` (int): Maximum attempts per node in a batched reaction
  call, including rejected steps. The default is `4096`.
- `non_negative_rates` (bool): `True` (default) sets negative rates to zero.
  Set it to `False` to keep both signs.

## Many independent cells with `Batch(N=...)`

Each cell has its own concentrations, reactions, Henry partitioning, and
acid-base balance. There is no transport between cells. Set `N` at
construction and keep it fixed for the life of the model.

```python
batch = Batch(1.0, 0.01, 'batched_stiff', N=3)
batch.add_species('O2', [0.1, 0.2, 0.3])
batch.add_species('CH4', 0.001)
batch.constants['k'] = 0.5
batch.rates['oxidation'] = 'k * O2 * CH4'
batch.dcdt['O2'] = '-oxidation'
batch.dcdt['CH4'] = '-oxidation'
batch.solve(verbose=False)
batch.plot('O2', idx=2)
```

For `N > 1`, each initial concentration is a real scalar (broadcast to all
cells) or an array of shape `(N,)`. Concentrations, fractions, and estimated
reaction rates have shape `(N, T)`, where `T = batch.time.size`. Current
profiles have shape `(N,)`. After `reconstruct_rates()`, species rate-of-change
histories have shape `(N, T - 1)`.

Use `batched_stiff` on its ROS3 route or `scipy_sequential` when independent
adaptive step control is important. The default `scipy` solver controls step
size across all cells, so its trajectories can differ from separate runs
within solver tolerances. `rk4` and `butcher5` apply the same fixed-step method
elementwise. Plotting methods accept the zero-based `idx` (default `0`).
For calibration, `add_measurement(..., depth=2)` selects cell 2. See the
[Calibration Guide](calibration-guide.md) for fitting and diagnostics.

## Adding Species

```python
batch.add_species(name='O2', init_conc=0.2)
batch.add_species(name='CH4', init_conc=0.001)
batch.add_species(name='CO2', init_conc=0)
```

**Parameters:**
- `name` (str): Name of the chemical species (used in rate expressions)
- `init_conc` (float): Initial concentration
- `negative_policy` (str or None) overrides the model policy for this species.
- `allow_negative=True` is the legacy alias for `negative_policy='allow'`.
- `atol` (float or None): Per-species absolute tolerance for the adaptive
  reaction solvers and the default negative check. `None` uses the model `atol`.

## Declaring reactions

Use `add_reaction(name, equation, rate)` to derive the derivatives from a
chemical equation. A Batch has one volume basis per cell, so `per` must
be `None`.

```python
from porousmedialab import Batch

batch = Batch(1.0, 0.01)
batch.add_species('A', 1.0)
batch.add_species('B', 0.0)
batch.add_reaction('decay', '2 A -> B', '0.2 * A')
print(batch.reaction_table())
batch.solve(verbose=False)
```

You can also write the equation as `{'A': -2, 'B': 1}`. The
[column reaction guide](column-guide.md#defining-reactions) covers
equation syntax and the `porousmedialab.kinetics` string helpers.
A declared reaction contributes to any hand-written `batch.dcdt` entries.
`batch.reaction_table()` shows the combined derivatives.

## Registering rates

Batch has one volume basis per cell. Use `batch.add_rate(name, expression)`
to declare an aqueous rate, or pass `per=None` for the same behavior and
metadata as a plain `batch.rates[name] = expression` assignment.

```python
from porousmedialab import Batch

batch = Batch(1.0, 0.01)
batch.add_species('A', 1.0)
batch.add_rate('decay', '0.2 * A', per='aqueous')
batch.dcdt['A'] = '-decay'
batch.solve(verbose=False)
```

`Batch.add_rate` accepts `per='aqueous'` and `per=None`. Both use the
same concentration basis. `batch.rate_basis` is a read-only view of explicitly declared
bases, and `batch.effective_dcdt()` returns a copy of the derivative
expressions used by the solvers.

## Negative concentrations

Set `negative_policy` on a `Batch` or `Column`, and override it for individual
species with `add_species(..., negative_policy=...)`.

| Policy | Behavior |
| --- | --- |
| `'clip'` (default) | Applies the legacy floor at the reaction commit. The explicit solvers use zero. SciPy and `batched_stiff` use `1e-16` and bound the upper endpoint at `1e16`. |
| `'raise'` | Checks inputs and each transport, equilibrium, and reaction stage before committing its outputs. Retains negatives within tolerance. |
| `'allow'` | Permits signed concentrations. |

On the adaptive reaction solvers, `'raise'` and `'allow'` use the signed
endpoint bounds `[-1e16, 1e16]`. `'raise'` species enter rate expressions as
`max(c, 0)`, except inside `log`, `log10`, `sqrt`, denominators, power bases
other than literal exponents 0 or >= 1, comparisons and other calls, which keep
the positive floor `1e-16`. A depleted `'raise'` reactant therefore contributes
no rate. Named functions and rates used in singular positions keep
positive-floor aliases automatically; models with shadowed names, unsupported
lexical constructs or callees, or singular non-numeric constant expressions
fall back to the legacy `1e-16` floor across the model. `'clip'` species keep
the `1e-16` floor everywhere.

On the `batched_stiff` ROS3 route (both NumPy and compiled backends), any
`'raise'` species with a positive negative tolerance also guards adaptive
trials: if an error-accepted step takes a species from `y >= 0` below
`-tolerance`, the attempt is rejected and retried at `0.45 * h`. A species that
starts a step below zero is not guarded on that step, so genuine negative
crossings terminate cleanly and still raise `NegativeConcentrationError` at the
reaction commit. Species with `'clip'`, `'allow'`, or `negative_tol=0.0` are
unguarded, and SciPy routes are unchanged. `reaction_solver_stats.node_positivity_rejected`
counts these positivity-rejected attempts (a subset of `node_rejected`).

| Priority | Policy source |
| --- | --- |
| 1 | Explicit species policy. Passing a contradictory `allow_negative` flag raises `ValueError`. |
| 2 | Signed species with `allow_negative=True`, including `Temperature` and internal `TIME` by default. `add_background_charge()` sets `'allow'` unless the species has an explicit policy. |
| 3 | Solver-owned pH uses `'allow'` under a model policy of `'raise'`. |
| 4 | Model policy. |

By default, the negative tolerance is `atol + rtol * scale`, where `atol` is
the species' own `atol` (or the model `atol` when unset) and `scale` is
the largest finite absolute concentration for that species across the input
and output of the stage. Set `negative_tol` to a finite non-negative number
in concentration units to use an absolute threshold, including zero.

Import `NegativeConcentrationError` from `porousmedialab`. The error reports
the species, node or Batch cell index, value, stage, step index, time,
tolerance, and number of violations. Use `reset()` or `solve()` before
restarting after an error.

`model.clamp_count` returns a snapshot since the last reset. Its fields are
`total` and `by_species` for negative clipped entries, `beyond_tolerance`
for the subset below the negative tolerance, and `max_correction` for the
largest correction of a negative entry. `floor_lifts` counts non-negative
adaptive endpoints raised to `1e-16`, and `ceiling_clips` counts endpoints
limited at the bounds of magnitude `1e16`. Call `solve()` to start a new
run with a fresh count. In a Column, clamping requires a reaction commit.

## Defining Constants

Constants are parameters used in rate expressions:

```python
batch.constants['k1'] = 0.1          # Rate constant
batch.constants['Km'] = 0.001        # Half-saturation constant
batch.constants['T'] = 25            # Temperature
```

## Changing constants between steps

`set_constants()` updates existing numeric constants with finite real scalars
or arrays of shape `(N,)`. It accepts a mapping and keyword arguments with
distinct keys. The full update is validated before any change, and the model
copies arrays into its own storage. The next reaction step uses the new
values without rebuilding its solver.

```python
def run_with_forcing(Nz, tend, dt, Tz, day_frac):
    wc = Batch(tend, dt, 'batched_stiff', N=Nz)
    wc.add_species('DOC', 1.0)
    wc.constants.update(T=20.0, DayFrac=1.0, k=0.1)
    wc.rates['decay'] = 'k * 1.07**(T - 20) * DayFrac * DOC'
    wc.dcdt['DOC'] = '-decay'
    wc.reset()
    for i in range(1, wc.time.size):
        wc.set_constants(T=Tz[:, i - 1], DayFrac=day_frac[i - 1])
        wc.integrate_one_timestep(i)
    return wc
```

The same call can include acid-base updates such as
`pKa={'DIC': pka_by_cell}, pKw=pkw_by_cell, conc_to_molar=1e-3`. These use
the validation rules of `set_acid_base_constants()` and refresh the current
pH profile and speciation bindings immediately when the run has started.

After an update during or after a run, `reconstruct_rates()` warns that it
evaluates the stored concentrations with the current constants at every time.

## Defining Rate Expressions

Rate expressions are strings. The SciPy solvers compile them to NumPy code.
`'rk4'`, `'butcher5'` and their rate reconstruction evaluate them with
numexpr. Use the operators and functions below for compatibility with every
solver.

```python
# First-order kinetics
batch.rates['R1'] = 'k1 * CH4'

# Michaelis-Menten kinetics
batch.rates['R2'] = 'k1 * O2 / (Km + O2)'

# Multiple terms
batch.rates['R3'] = 'k1 * CH4 * O2 / (Km + O2)'

# Inhibition term
batch.rates['R4'] = 'k1 * CH4 * Km / (Km + CO2)'
```

**Available operators:** `+`, `-`, `*`, `/`, `**` (power)

**Available functions:** `exp`, `log`, `log10`, `sqrt`, `sin`, `cos`, `tan`, `abs`, `where`

Use `TIME` for model time in `functions`, `rates`, and `dcdt` on every ODE
method (history, streaming, and `reconstruct_rates()`). `'scipy'`,
`'scipy_sequential'`, and `'batched_stiff'` also accept `np.<function>` and
still accept step-local `t` for backward compatibility, emitting a
`FutureWarning`. `t` is the time since the start of the current reaction step,
not model time, `reconstruct_rates()` cannot evaluate it, and it will be
removed in 5.0; use `TIME` instead.
`'rk4'` and `'butcher5'` also accept numexpr functions such as `tanh`, except
the reductions `max`, `min`, `sum` and `prod`, which combine all nodes. Use
`where(a > b, a, b)` for an elementwise maximum. A name or `np.` attribute
that the selected method cannot evaluate raises `ExpressionError` before the
run.
The rates above are alternatives. A rate that no expression uses triggers
`UnusedNameWarning`.

## Setting dcdt (Time Derivatives)

Define how each species concentration changes over time:

```python
# Methane oxidation uses the R3 rate from above
batch.dcdt['CH4'] = '-R3'
batch.dcdt['O2'] = '-2 * R3'
batch.dcdt['CO2'] = 'R3'
```

## Running the Simulation

```python
batch.solve(verbose=True)
```

**Parameters:**
- `verbose` (bool): If `True`, prints progress and time estimates

### Numerical checks and mass balance

Use `batch.check()` to estimate explicit reaction step limits at the initial
concentrations. Use `batch.check(dt=...)` to check a proposed width. Streaming
batches use the latest committed concentrations.

After solving or stepping, `batch.mass_balance()` reports the concentration
change attributed to reaction, clamp and equilibrium for every physical
species. Each species has one value per cell, including a one-element array
for `N=1`. The report covers completed steps since the last reset or streaming
state import. Use `balance.closes()` to check the relative residual in every
cell.

## Driving a batch one step at a time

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

Each call to `step(dt)` commits one positive finite width in model time units.
`tend` is metadata. Read `current_time` and `step_index` to track progress.
All five reaction solvers support streaming. The `StepReport` inventories and
reaction, clamp, Henry and acid-base amounts are read-only length-`N` arrays
in concentration units. Boundary and nonlocal fluxes are zero for Batch.
Each cell's concentration change is the sum of those four amount arrays.

`state` returns independent physical profile copies. Import through
`set_state(mapping)` with the full set of physical species. Warm imports
refresh the pH and diagnostic bindings while leaving the clock and report
history unchanged. `get_state()` and `set_state(checkpoint)` save and restore
the rolling state for retries. Restore a checkpoint on a compatible streaming
model in the same package version and use the same inputs to replay.
An exception during a step automatically rolls it back. Use `reset()` to
return to the original setup profiles and allow edits to the model structure.

## Solver settings

Pass `rtol`, `atol`, `scipy_method` and `non_negative_rates` by keyword or assign
them on an existing model. Changes take effect at the next reaction step.

- **Trace species.** The default `atol=1e-6` may be too large to resolve trace
  concentrations. Choose an absolute tolerance below the smallest concentration
  you need to resolve, for example `Batch(tend, dt, atol=1e-12)`. On the SciPy
  and batched stiff engines, `'clip'` species use the `1e-16` argument and
  commit floor, while `'raise'` species enter regular rate positions as
  `max(c, 0)` and keep `1e-16` only in singular positions (`log`, `log10`,
  `sqrt`, denominators, power bases other than literal exponents 0 or >= 1,
  comparisons, and other non-regular calls). `'rk4'` and
  `'butcher5'` floor committed concentrations at `0`.
  With LSODA, avoid `rtol < 100 * eps` (where `eps` is machine epsilon) and
  extreme values such as `atol <= 1e-155` when any state component starts at
  zero, since these settings can cause solver warnings, a return code of `-3`
  in `'scipy_sequential'`, or a stalled integration. On `'scipy_sequential'`,
  stiff sinks starting far below `atol` (for example `A0 = 1e-12` with
  `atol = 1e-8`) can raise `ODESolverError` instead of
  `NegativeConcentrationError` once the `1e-16` floor is removed; use
  `'batched_stiff'` or `'scipy'` for stiff trace sinks.
- **Per-species `atol`.** Pass `add_species(..., atol=...)` to override the
  model `atol` for one species in `batched_stiff` (NumPy and compiled),
  `'scipy'`, `'scipy_sequential'`, and the `negative_tol=None` tolerance.
  The value must be a positive finite number in model concentration units, and
  changing it never recompiles compiled kernels. When a species has an explicit
  `atol`, an effective `negative_policy='raise'`, and a positive `negative_tol`,
  its `atol` must satisfy `atol <= negative_tol`; otherwise `check()`, `solve()`,
  or the next reaction step raises `ValueError` before changing model state.
- **Reversible reactions.** With `non_negative_rates=False`, a rate such as
  `k*(C_sat - C)` or `k*(Omega - 1)` can describe a reaction in both directions.
  If the reverse (dissolution) rate persists after the consumed phase `M` is
  depleted, the concentration floor hides the overshoot and silently creates mass.
  The indicator `(M > 0)` stays true at the SciPy engines' `1e-16` floor, so
  multiply the dissolution branch by a smooth factor that vanishes as `M`
  approaches zero, such as `M` on any engine or `M/(M + eps)` with a small
  positive `eps` on adaptive SciPy solvers (use a sufficiently small `dt` for
  this second factor with `'rk4'` or `'butcher5'`).
  Review models that rely on the default rate clamp before enabling signed rates.
  To keep a particular rate one-directional, write its expression as
  `(x)*((x) > 0)` or `where(x > 0, x, 0)`, replacing `x` with that rate expression.
  Reconstructed rates also keep their sign.
  **Known limitation (`batched_stiff`):** a forward-only clamped rate
  (`non_negative_rates=True`) with a stiff negative dependence on another species
  can carry a reverse flux for one step when a step starts on the active side
  with its reactant below `atol` and crosses the clamp kink inside that step;
  use `ode_method='scipy'`, a smaller `dt`, or a reactant floor above `atol`.
- **Method.** `'BDF'` and `'Radau'` suit stiff systems. `'RK45'`, `'RK23'` and
  `'DOP853'` suit non-stiff systems. The `'rk4'` and `'butcher5'` engines ignore
  `rtol`, `atol` and `scipy_method`. Their accuracy and stability depend on `dt`.

### Batched stiff reactions

Set `ode_method='batched_stiff'` to use the adaptive ROS3 solver with an
analytical Jacobian. Each node accepts a step when the largest scaled error
over its species is at most 1. The error scale for each species is
`atol + rtol * max(abs(start), abs(trial))`. Results can differ from SciPy
within the scale of the configured tolerances. The solver clips concentrations
once when it stores a completed reaction interval.

The analytical path supports finite numeric literals, species and constants,
arithmetic (`+ - * / **`), single comparisons, and `&`, `|`, and `~` on
comparisons. It supports `exp`, `log`, `log10`, `sqrt`, `sin`, `cos`,
`tan`, `abs`, and `where` with positional arguments, including their NumPy
spellings and `np.absolute`. Use the generated species `TIME` for kinetics that
depend on model time. Runtime constants can be real scalars, zero-dimensional arrays,
one-element arrays, or arrays with one value per node.

An unsupported expression, unsupported constant binding, or non-finite
analytical Jacobian sends the whole reaction call to the configured
`scipy_method`. `ReactionFallbackWarning` reports the reason once per program
classification. `reaction_solver_stats` provides a read-only snapshot of
the route, fallback reason, evaluations, attempts, positivity rejections
(`node_positivity_rejected`, a subset of `node_rejected`), and endpoint clipping
accumulated since `reset()`. The property is `None` until the first completed
batched call and when a legacy solver is selected.

#### Optional compiled backend

Install `porousmedialab[fast]` and select `reaction_backend='compiled'` with
`ode_method='batched_stiff'`. Call `reaction_backend.prepare(batch)` from the
`porousmedialab.reaction_backend` module to warm the configured dispatcher before a
timed run. When the engine cannot run a reaction call, the solver tries NumPy
ROS3 and emits a `ReactionBackendWarning` once per program classification. This
warning is a subclass of `ReactionFallbackWarning`.

In `batch.reaction_solver_stats`, `backend_calls` counts completed compiled
reaction calls, `last_backend` records the last ROS3 engine (`'numpy'` or
`'compiled'`, or `None` if ROS3 did not complete), and `last_backend_fallback`
records why the compiled backend was bypassed, when applicable.

For supported reaction topologies the compiled backend solves the ROS3 stage
systems with a static sparse LU. Every sparse solve is checked. If a check
fails, that attempt is recomputed with dense partial-pivoting LU at the same
step size. A recomputed attempt counts as one node attempt. `lu_node_factors`
counts the factorizations performed by both passes, and `rhs_calls` and
`rhs_node_evals` count their right-hand side evaluations. When every attempted
stage matrix has a finite maximum absolute row sum,
`lu_node_factors - node_attempts` is the number of recomputed attempts.
The first compiled call per reaction topology can take tens of seconds, and
the result is cached on disk.

Set `reaction_threads` above 1 to parallelize across nodes in operator-split
runs. The serial dispatcher leaves Numba's thread pool uninitialized. Use the
`spawn` or `forkserver` multiprocessing start method if the parent has used a
threaded dispatcher or may be compiling a reaction kernel; `fork` requires a
quiescent parent with no concurrent Numba compilation.

## Accessing Results

Results are stored in species dictionaries:

```python
# Get concentration time series (shape: [N, num_timesteps])
conc = batch.O2.concentration

# Get final concentration
final = batch.O2.concentration[0, -1]

# Get time array
time = batch.time

# Plot concentration vs time
import matplotlib.pyplot as plt
plt.plot(batch.time, batch.O2.concentration[0])
```

| Field | Role | Meaning |
| --- | --- | --- |
| `batch.time` | Public result | Stored times, shape `(T,)`. |
| `species[name].concentration`, `diagnostics[name].concentration` | Public result | Stored concentrations, shape `(N, T)`. Species start at their initial concentration in column 0. |
| `estimated_rates[name]` | Public result | Reaction rates, shape `(N, T)`. After `reconstruct_rates()`, column `i` holds the rate evaluated at the concentrations at `time[i]`. During a run, `rk4` and `butcher5` put the rate of step `i+1` in column `i` and leave the last column zero. `scipy`, `scipy_sequential` and `batched_stiff` store zeros until reconstruction. |
| `species[name].rates` | Public result | During a run, `rk4` and `butcher5` store the reaction change of step `i` divided by `dt` in column `i`. Adaptive solvers store zeros. After reconstruction, shape `(N, T-1)` holds forward differences of concentration divided by `dt` for all processes, labelled by interval start. |
| `init_conc`, `allow_negative`, `negative_policy`, `int_transport` in a species record | Input | Model setup. |
| `alpha` and `_`-prefixed species fields, `profiles`, `dynamic_functions` | Internal | Solver state that may change between releases. |

### Exporting to xarray and pandas

Install xarray with `pip install "porousmedialab[export]"`. Then run
`ds = batch.to_xarray()` to copy the stored concentrations, diagnostics and
estimated rates. Variables have dimension `('time',)` for `Batch(N=1)` and
dimensions `('cell', 'time')` for `Batch(N>1)`. The `cell` coordinate starts
at 0. If you need concentration changes per unit time, compute
`ds['O2'].diff('time') / batch.dt`. Its values match the reconstructed
species rates and are labelled by interval end.

`batch.to_dataframe(['O2'], time=[0.1, 0.2])` returns the columns
`time, species, value` for one cell and `time, cell, species, value` for
multiple cells. It includes every cell. The `x` argument is reserved for
columns. Each requested time selects the nearest stored time, ties go to the
earlier time, and the table shows the times used. Selections more than half
an end step past the grid raise `ValueError`. Select times to limit the size
of the table for long runs.

Both exports require history. For a streaming batch, use `batch.state`.

## Plotting Methods

Plots show declared time and concentration units where applicable. When
`time_factor != 1`, the rescaled time and rate axes keep their generic labels.

Built-in plotting methods:

```python
# Plot single species
batch.plot('O2')

# Plot all species
batch.plot_profiles()

# Plot reaction rates
batch.reconstruct_rates()
batch.plot_rates()

# Plot rate of change (delta)
batch.plot_deltas()
```

The SciPy solvers leave `estimated_rates` at zero until reconstruction.
`plot_deltas()` works directly from concentration changes or stored
deltas. Use `plot_rate(rate)` for a single reaction, `plot_delta(element)`
for a single species and `plot_fractions()` for acid-base fractions.

## Saving Results

Save results to HDF5 format:

```python
batch.save_results_in_hdf5()
```

This creates `results.h5` containing:
- `time`: Time array
- `concentrations`: All species concentrations
- `estimated_rates`: Calculated rates
- `parameters`: Constants used

Pass a filename to write somewhere else:

```python
batch.save_results_in_hdf5('batch-results.h5')
```

The HDF5 root group has `units_time` and `units_concentration` attributes
for the units you declare. Read them back as a mapping with
`porousmedialab.saver.load_units_from_hdf5('batch-results.h5')`. Files without
declared units return an empty dictionary.

After saving, `to_xarray()` contains the same stored times, species
concentrations and reconstructed rates as the HDF5 file for those variables.

## Advanced: Henry Equilibrium

For gas-liquid partitioning, specify the dimensionless ratio
`Hcc = C_aq / C_gas`. The default `gas_water_ratio=None` assumes equal
volumes. `henry_equilibrium` is an alias for `add_partition_equilibrium`.

```python
# Add both aqueous and gas species
batch.add_species(name='CO2_aq', init_conc=0.001)
batch.add_species(name='CO2_gas', init_conc=0)

# Set Henry equilibrium (Hcc is dimensionless Henry constant)
batch.add_partition_equilibrium(aq='CO2_aq', gas='CO2_gas', Hcc=0.83)

# For a headspace whose volume is 25% of the water volume, use this call instead:
# batch.add_partition_equilibrium(aq='CO2_aq', gas='CO2_gas', Hcc=0.83, gas_water_ratio=0.25)
```

## Advanced: Acid-Base Equilibrium

For pH-dependent systems:

```python
# Add carbonate species
batch.add_species(name='H2CO3', init_conc=0.001)
batch.add_species(name='HCO3', init_conc=0.01)
batch.add_species(name='CO3', init_conc=0.0001)

# Define acid with pKa values
batch.add_acid(
    species=['H2CO3', 'HCO3', 'CO3'],
    pKa=[6.35, 10.33],
    charge=0  # Charge of fully protonated form
)

# Add non-dissociating ion
batch.add_species(name='Na', init_conc=0.1)
batch.add_ion(name='Na', charge=1)

# Create the acid-base system for a history run
if not batch.streaming:
    batch.create_acid_base_system()
```

After `create_acid_base_system()`, a `pH` species is automatically created and tracked.
In streaming mode, the first `step()` initializes `TIME` and, when acid-base
chemistry is configured, `pH`.

## Acid-base on transported totals

Register the total concentration as a species and pass the names of its
protonation states as diagnostics. For dissolved inorganic carbon (DIC) in
mmol/L, use `conc_to_molar=1e-3`.

```python
from porousmedialab import Batch

batch = Batch(tend=1.0, dt=0.01)
batch.add_species('DIC', init_conc=2.0)
batch.add_species('Bg', init_conc=0.0)
batch.add_acid(['CO2', 'HCO3', 'CO3'], [6.35, 10.33], total='DIC')
batch.add_background_charge('Bg')
batch.add_water_diagnostics()
batch.set_acid_base_constants(pKw=14.0, conc_to_molar=1e-3)
batch.Bg.concentration[:, 0] = batch.background_charge_for_ph(7.5)

batch.constants['k'] = 1.0
batch.rates['degassing'] = 'k * CO2'
batch.dcdt['DIC'] = '-degassing'
batch.solve(verbose=False)
bicarbonate = batch.HCO3.concentration
```

During a reaction step, each acid form uses the changing total and the
fraction from the last equilibrium solve. `H` and `OH` stay fixed until
the next equilibrium solve. Their concentrations use the same units as
the total. Histories are available through `batch.diagnostics` or attribute
access. Each acid-form history includes its `alpha` fraction.

`Bg` is a signed tracer with unit positive charge and a zero reaction term.
It closes electroneutrality. Calculate total alkalinity separately as a
diagnostic if your model needs it.

After a run has started, `set_acid_base_constants()` refreshes pH and
reaction bindings for the current profiles while preserving stored history.
Pass pKa updates by total name, for example
`batch.set_acid_base_constants(pKa={'DIC': [6.3, 10.2]})`.

### Implicit pH coupling

Pass `ph_coupling='implicit'` with `ode_method='batched_stiff'` on a
`Batch`, `Column`, or `Column.from_grid()` when pH-dependent reactions
turn over enough protons in one step to change the buffer appreciably.
The NumPy and compiled engines solve charge balance at every reaction
evaluation and differentiate through that equilibrium. Each evaluation
costs more. The default `ph_coupling='operator_split'` holds pH and
speciation fixed during each reaction stage.

Implicit coupling requires at least one charged component, a total-form acid
(`total=`) or read-only ion (`read_only=True`, including a background charge
tracer). Use only non-redistributing acid-base components and keep the net
reaction term for `pH` zero. Rates can read `pH`, registered water diagnostics
and generated speciated concentrations. Temperature-dependent pKa and pKw can
still be updated with `set_constants()`.

In operator-split runs, implicit pH coupling operates within the reaction
stage: transport and reactions still advance in separate stages, so the outer
step size and diffusivity refresh schedule can affect the position of a shallow
mineral front. For simultaneous transport, reactions, and implicit pH in 1D
columns, use `coupling='monolithic'`. In the Storefjorden sediment case,
implicit coupling removed the daily pH oscillation, while siderite
precipitation with limited iron buffering could still produce a shallow high-pH
plateau. The acceptance checks use cycle detection and conservation.

## Complete Example

```python
from porousmedialab.batch import Batch

# Create batch reactor
batch = Batch(tend=40, dt=1)

# Add species
batch.add_species(name='OM', init_conc=0.01)    # Organic matter
batch.add_species(name='O2', init_conc=0.2)     # Oxygen
batch.add_species(name='CO2', init_conc=0)      # Carbon dioxide

# Set constants
batch.constants['k'] = 0.5      # Degradation rate
batch.constants['Km'] = 0.02    # Half-saturation

# Define rate
batch.rates['R_deg'] = 'k * OM * O2 / (Km + O2)'

# Set time derivatives
batch.dcdt['OM'] = '-R_deg'
batch.dcdt['O2'] = '-R_deg'
batch.dcdt['CO2'] = 'R_deg'

# Run and plot
batch.solve()
batch.plot_profiles()
```

## Tips

1. **Timestep selection**: Start with a larger `dt` and decrease if you see numerical instabilities
2. **Units**: Be consistent with units throughout (e.g., mol/L for concentrations, 1/day for rates)
3. **Debugging**: Use `verbose=True` to see simulation progress
4. **Rate expressions**: Ensure all variables in rate expressions are defined as species or constants
