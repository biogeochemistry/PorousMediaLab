# Batch Reactor Guide

The `Batch` class simulates 0-dimensional (0D) batch reactor experiments - closed systems where only reactions occur without spatial transport.

## Creating a Batch

```python
from porousmedialab.batch import Batch

batch = Batch(tend=40, dt=1)
```

**Parameters:**
- `tend` (float): End time of simulation (in your chosen time units)
- `dt` (float): Timestep for integration
- `ode_method` (str): Reaction solver. Options are `'scipy'` (default),
  `'scipy_sequential'`, `'rk4'` and `'butcher5'`.
- `rtol`, `atol` (float): Relative and absolute tolerances for the SciPy solvers.
  Defaults are `1e-3` and `1e-6`. Absolute tolerance is in concentration units.
- `scipy_method` (str): Integrator for `ode_method='scipy'`. Options are
  `'LSODA'` (default), `'BDF'`, `'Radau'`, `'RK45'`, `'RK23'` and `'DOP853'`.
  `'scipy_sequential'` supports only `'LSODA'`.
- `non_negative_rates` (bool): `True` (default) sets negative rates to zero.
  Set it to `False` to keep both signs.

## Adding Species

```python
batch.add_species(name='O2', init_conc=0.2)
batch.add_species(name='CH4', init_conc=0.001)
batch.add_species(name='CO2', init_conc=0)
```

**Parameters:**
- `name` (str): Name of the chemical species (used in rate expressions)
- `init_conc` (float): Initial concentration

## Defining Constants

Constants are parameters used in rate expressions:

```python
batch.constants['k1'] = 0.1          # Rate constant
batch.constants['Km'] = 0.001        # Half-saturation constant
batch.constants['T'] = 25            # Temperature
```

## Defining Rate Expressions

Rate expressions are strings evaluated using [numexpr](https://github.com/pydata/numexpr):

```python
# First-order kinetics
batch.rates['R1'] = 'k1 * A'

# Michaelis-Menten kinetics
batch.rates['R2'] = 'Vmax * S / (Km + S)'

# Multiple terms
batch.rates['R3'] = 'k1 * A * B / (Km + B)'

# Inhibition term
batch.rates['R4'] = 'k1 * A * Km_inh / (Km_inh + I)'
```

**Available operators:** `+`, `-`, `*`, `/`, `**` (power)

**Available functions:** `exp`, `log`, `log10`, `sqrt`, `sin`, `cos`, `tan`, `abs`, `where`

## Setting dcdt (Time Derivatives)

Define how each species concentration changes over time:

```python
# Simple consumption and production
batch.dcdt['A'] = '-R1'
batch.dcdt['B'] = 'R1'

# Multiple reactions affecting one species
batch.dcdt['C'] = 'R1 - R2 + 0.5 * R3'

# Stoichiometric coefficients
batch.dcdt['O2'] = '-2 * R1 - 4 * R2'
```

## Running the Simulation

```python
batch.solve(verbose=True)
```

**Parameters:**
- `verbose` (bool): If `True`, prints progress and time estimates

## Solver settings

Pass `rtol`, `atol`, `scipy_method` and `non_negative_rates` by keyword or assign
them on an existing model. Changes take effect at the next reaction step.

- **Trace species.** The default `atol=1e-6` may be too large to resolve trace
  concentrations. Choose an absolute tolerance below the smallest concentration
  you need to resolve, for example `Batch(tend, dt, atol=1e-12)`. PorousMediaLab
  floors concentrations for species that disallow negative values at `1e-16`
  with the SciPy engines and at `0` with `'rk4'` and `'butcher5'`.
  With LSODA, avoid `rtol < 100 * eps` (where `eps` is machine epsilon) and
  extreme values such as `atol <= 1e-155` when any state component starts at
  zero, since these settings can cause solver warnings, a return code of `-3`
  in `'scipy_sequential'`, or a stalled integration.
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
- **Method.** `'BDF'` and `'Radau'` suit stiff systems. `'RK45'`, `'RK23'` and
  `'DOP853'` suit non-stiff systems. The `'rk4'` and `'butcher5'` engines ignore
  `rtol`, `atol` and `scipy_method`. Their accuracy and stability depend on `dt`.

## Accessing Results

Results are stored in species dictionaries:

```python
# Get concentration time series (shape: [1, num_timesteps])
conc = batch.A.concentration

# Get final concentration
final = batch.A.concentration[0, -1]

# Get time array
time = batch.time

# Plot concentration vs time
import matplotlib.pyplot as plt
plt.plot(batch.time, batch.A.concentration[0])
```

## Plotting Methods

Built-in plotting methods:

```python
# Plot single species
batch.plot('A')

# Plot all species
batch.plot_profiles()

# Plot reaction rates
batch.plot_rates()

# Plot rate of change (delta)
batch.plot_deltas()
```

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
batch.save_results_in_hdf5('outputs/batch-results.h5')
```

## Advanced: Henry Equilibrium

For gas-liquid partitioning:

```python
# Add both aqueous and gas species
batch.add_species(name='CO2_aq', init_conc=0.001)
batch.add_species(name='CO2_gas', init_conc=0)

# Set Henry equilibrium (Hcc is dimensionless Henry constant)
batch.henry_equilibrium(aq='CO2_aq', gas='CO2_gas', Hcc=0.83)

# For a headspace whose volume is 25% of the water volume, use this call instead:
# batch.henry_equilibrium(aq='CO2_aq', gas='CO2_gas', Hcc=0.83, gas_water_ratio=0.25)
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

# Create the acid-base system
batch.create_acid_base_system()
```

After `create_acid_base_system()`, a `pH` species is automatically created and tracked.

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
