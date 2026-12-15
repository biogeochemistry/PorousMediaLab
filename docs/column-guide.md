# Column Transport Guide

The `Column` class solves the 1D advection-diffusion-reaction equation in porous media, combining spatial transport with chemical reactions.

## Creating a Column

```python
from porousmedialab import Column, Fixed, TotalFlux

column = Column(length=25, dx=0.2, tend=1, dt=0.001, w=0.2, porosity=0.9)
```

**Parameters:**
- `length` (float): Domain length (e.g., sediment depth in cm)
- `dx` (float): Grid spacing (mesh size)
- `tstart` (float): Start time of simulation (default `0`)
- `tend` (float): End time of simulation
- `dt` (float): Timestep, or nominal width in streaming mode
- `streaming` (bool): Keep a two-slot window for caller-controlled time steps (default `False`).
- `w` (float): Default advection velocity (burial rate)
- `units` (mapping or None): Declared `length`, `time` and `concentration`
  units. Any subset is allowed. Read the declaration through `column.units`.
- `porosity` (float, length-`N` array, or callable): Pore volume fraction
  in `(0, 1]` at each of the `N` grid nodes. A callable `f(x)` receives
  a copy of the depth grid and returns a scalar or a length-`N` array.
  `column.porosity` is a read-only array, or `None` if you omit porosity.
- `time_weight` (float): Implicit transport weight from 0.5 (Crank-Nicolson)
  to 1.0 (backward Euler). The default is 0.5.
- `advection` (str): `'central'` (default), `'upwind'`, or `'auto'`.
- `ode_method` (str): Reaction solver. Options are `'scipy'` (default),
  `'scipy_sequential'`, `'batched_stiff'`, `'rk4'` and `'butcher5'`.
- `reaction_backend` (str): `'numpy'` (default) or `'compiled'` for `'batched_stiff'`.
- `reaction_threads` (int): Compiled reaction workers. The default `1` uses the
  serial dispatcher. Higher values allow parallel work across depths.
- `numexpr_threads` (int): Optional process-wide numexpr thread count. Applies
  to `'rk4'`, `'butcher5'` and their rate reconstruction.
- `splitting` (str): `'lie'` (default) or `'strang'`. Strang splitting gives
  second-order coupling with Crank-Nicolson transport and smooth kinetics.
  Equilibrium updates still use first-order splitting.
- `rtol`, `atol` (float): Relative and absolute tolerances for the SciPy and batched stiff solvers.
  Defaults are `1e-3` and `1e-6`. Absolute tolerance is in concentration units.
  Individual species can override `atol` via `add_species(..., atol=...)`.
- `scipy_method` (str): Integrator for `'scipy'` and the `'batched_stiff'` fallback. Options are
  `'LSODA'` (default), `'BDF'`, `'Radau'`, `'RK45'`, `'RK23'` and `'DOP853'`.
  `'scipy_sequential'` supports only `'LSODA'`.
- `ode_max_substeps` (int): Maximum attempts per node in a batched reaction
  call, including rejected steps. The default is `4096`.
- `non_negative_rates` (bool): `True` (default) sets negative rates to zero.
  Set it to `False` to keep both signs. See [Solver settings](batch-guide.md#solver-settings)
  for tolerance limits and how to preserve mass when the dissolving phase is depleted.

With `'batched_stiff'`, ROS3 adapts its step at each depth using the
largest scaled species error at that node. Each Strang half has its own
attempt budget. See [Batched stiff reactions](batch-guide.md#batched-stiff-reactions)
for the expression grammar, tolerance scaling, and SciPy fallback.
`column.reaction_solver_stats` reports cumulative work (including
`node_positivity_rejected`, the subset of `node_rejected` caused by ROS3
positivity rejection) and endpoint clipping since `reset()`, including both
Strang halves.
Known limitation: with `non_negative_rates=True`, a forward-only clamped rate
with a stiff negative dependence on another species can carry a reverse flux for
one step when a step starts on the active side with its reactant below `atol`
and crosses the clamp kink inside that step; use `ode_method='scipy'`, a smaller
`dt`, or a reactant floor above `atol`.

Install `porousmedialab[fast]` to select `reaction_backend='compiled'`. When the
compiled backend cannot run a reaction call, the solver tries NumPy ROS3 and
emits a `ReactionBackendWarning`, a subclass of `ReactionFallbackWarning`.
`backend_calls` counts completed compiled calls, `last_backend` records the
last ROS3 engine, and `last_backend_fallback` records why the compiled backend
was bypassed, when applicable. See [Optional compiled backend](batch-guide.md#optional-compiled-backend).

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

## Non-uniform grids

Use `Column.from_grid(x, tend, dt, **kwargs)` to specify the depth of every
node. Supply at least two finite, strictly increasing depths, starting at
zero at the sediment-water interface. The last node sets the column length.
Use the same model options as for `Column()`, supplied as keywords.

```python
from porousmedialab import Column, stretched_grid

# Storefjorden example in cm and years, with a fine layer near the interface.
x = stretched_grid(30.0, 0.05, 1.0, 1.15, uniform_depth=2.0)
column = Column.from_grid(x, tend=1.0, dt=1 / 365,
                          time_weight=1.0, advection="auto",
                          units={"length": "cm", "time": "yr"})
```

`stretched_grid` keeps the spacing near `dx_min` down to approximately
`uniform_depth`, then increases it geometrically up to `dx_max`. The helper
scales all intervals together to end at exactly the requested length. Start
with `growth <= 1.1` and check grid convergence for your profiles and boundary
amounts. The Storefjorden recipe above uses 85 nodes and keeps approximately
0.049 cm spacing in the upper 2 cm. For refinement at the bottom or at both
ends, supply your own nodes.

`column.dx is None` identifies an explicit grid. Its `x` and `spacings`
arrays are read-only. `control_volumes` gives the read-only trapezoid
weights, with half an interval at either end and half the sum of neighbouring
intervals at each interior node. The solver uses these widths for inventory
and boundary accounting, along with the species capacity. All three arrays
use the declared length unit. The legacy `Column(length, dx, ...)` constructor
keeps its existing transport arithmetic. Even evenly spaced nodes supplied
through `from_grid` use the explicit finite-volume operator and can differ
from the legacy result by roundoff or by the stencil chosen near an auto
upwind cutoff.

`check()` reports the spacing range, local Courant and Peclet limits, and
the largest adjacent-spacing ratio. A stretch ratio above 2 is an accuracy
advisory. For rising gas with a closed bottom, use `TotalFlux(0)`. Low gas
diffusivity can push local Peclet numbers above 2 on coarse faces. With
`advection="auto"` those faces use first-order donor upwinding. Use the
Peclet item's `dx_max` to choose a finer maximum spacing. In the Storefjorden
example, molecular diffusion plus bioturbation gives a gas Peclet number
below 0.16 and a Courant advisory near 1.83. With bioturbation alone,
reducing `dx_max` from 1.0 to 0.3 cm keeps the gas Peclet number below 2.

The boundary flux estimators use the local node distances for their
one-sided polynomial derivative. Use `boundary_flux()` for the amounts
realised by the transport step.

Streaming checkpoints require the same grid and constructor route.
Upgrading from 4.22 changes the Column checkpoint schema. Re-run the model's
spin-up to create a compatible checkpoint. To transfer profiles between
grids, interpolate them in the caller and pass one vector per physical
species to `set_state(mapping)`. This leaves the receiving column's clock
unchanged.

## Declaring units and converting inputs

The solver uses the numbers you supply. Declare units to label plots and
numerical reports and to record the units in saved HDF5 results. Call
`column.convert()` to convert a scalar or array before passing it to the solver.

```python
column = Column(25, 0.2, 1, 0.001, units=dict(length='cm', time='yr', concentration='mmol/L'))
diffusivity = column.convert(1e-9, 'm2/s')  # 315.576 cm2/yr
flux = column.convert(1, 'mmol/m2/d')      # 36.525 (mmol/L)*cm/yr
```

With no explicit target, `convert` expresses the source quantity in the required
declared units. Diffusivity uses length squared per time. Areal flux uses
concentration times length per time (`C*L/T`). Missing units raise
`ValueError` if the conversion needs them. For an explicit target, use
`column.convert(value, from_unit, to_unit)` or import `convert` from
`porousmedialab.units`. The conversion requires matching dimensions.
`mol/L` and `mg/L` differ in their amount and mass basis.

| Dimension | Symbols |
| --- | --- |
| Length | `km`, `m`, `dm`, `cm`, `mm`, `um`, `nm` |
| Time | `s`, `min`, `h`, `hr`, `d`, `day`, `yr`, `y`, `a` |
| Amount | `mol`, `mmol`, `umol`, `nmol`, `pmol` |
| Mass | `kg`, `g`, `mg`, `ug`, `ng` |
| Volume | `L`, `l`, `mL`, `ml`, `uL`, `ul` |
| Molar concentration | `M`, `mM`, `uM`, `nM` |

Symbols are case-sensitive. Use `u`, `µ` or `μ` for the micro prefix.
Powers can follow a symbol as in `m2`, `m^2`, `cm³` and `s-1`. Multiply
with spaces, `*` or `·` before the first slash. Each slash divides by one
term. Write `cm*mmol/L` for a product with `mmol/L` or `1/s` for reciprocal
seconds. Concentration declarations accept amount per volume, mass per volume
and amount per mass, such as `mmol/L`, `mg/L` and `umol/g`.

`convert` uses the Julian year (365.25 d). A time grid set with
`dt = 1/365` and `contour_plot(days=True)` use 365 days per year.

## Adding Species

```python
column.add_species('O2', D=368, init_conc=0, top=Fixed(0.231))
```

**Parameters:**
- `name` (str): Species identifier.
- `D` (float or length-`N` array): Positive effective diffusivity at the grid nodes.
- `init_conc` (float or array): Initial concentration profile.
- `phase` (str or None): Use `'aqueous'` for porosity or `'solid'` for
  `1 - porosity`. Solids require porosity below 1 at each node. The
  default phase is aqueous when you omit `theta`.
- `theta` (float or array): Explicit volume fraction. When you supply
  `theta` without `phase`, the species has its own carrier.
- `top`, `bottom`: Boundary objects from the table below. Either side can
  default to `NoFlux()`.
- `density` (float, length-`N` array, or None) is mass per volume of solids
  and requires `phase='solid'`. Registration copies positive finite values to
  read-only float64 storage.
- `w` (float): Species-specific advection velocity (uses column default if not set)
- `time_weight`, `advection`: Optional overrides for transported species.
  Each `None` value inherits the corresponding column default at registration.
- `mobile` (bool or None): Use `False` for immobile species such as solids without bioturbation or reaction accumulators. The default (`None`) follows `int_transport`.
- `int_transport` (bool): Compatibility alias for `mobile`. Defaults to `True`.
- `negative_policy` (str or None) overrides the model policy for this species.
- `allow_negative=True` is the legacy alias for `negative_policy='allow'`.
- `atol` (float or None): Per-species absolute tolerance in concentration units
  for `batched_stiff`, `'scipy'`, `'scipy_sequential'`, and the default negative
  check. `None` uses the model `atol`. For a species with an explicit `atol`,
  effective policy `'raise'`, and `negative_tol > 0`, `atol` must satisfy
  `atol <= negative_tol` or `check()`, `solve()`, and `step()` raise `ValueError`.

If you supply both `theta` and `phase` on a column with porosity, `theta`
must equal the phase fraction at each node. Use `1 - phi` for solids when
porosity is `phi`. Rounding can make a literal such as `0.2` differ
from `1 - 0.8`. You can omit `theta` to use the
column fraction. In a column without porosity, supply `theta` yourself.
Species of the same declared phase must have identical `theta` arrays.

For an immobile species, omit `D`, `w`, and the boundary conditions.
Reactions and equilibria can still change its concentration at each node.

```python
column.add_species('N2_sink', init_conc=0.0, mobile=False)
```

### Legacy positional form

```python
column.add_species(0.9, 'O2', 368, 0, 0.231, 'dirichlet', 0, 'flux')
```

A non-string first positional argument selects the legacy order. Pass
the name first or use keywords only for the keyword form. Both forms
accept the four `bc_*` fields. If you use any of them, supply all four
for a mobile species. Combining any `bc_*` field with a boundary object
raises `ValueError`, even when they refer to different sides. A legacy
positional declaration with no boundary objects still requires the
`bc_*` fields for mobile species.

## Negative concentrations

```python
from porousmedialab import Column, NegativeConcentrationError

column = Column(length=2, dx=0.05, tend=1, dt=0.01, negative_policy='raise')
column.add_species(0.8, 'Bg', 1, -0.5, -0.2, 'dirichlet', 0, 'flux',
                   negative_policy='allow')
```

| Effective policy | Effect |
| --- | --- |
| `'clip'` (default) | Applies the legacy floor at the reaction commit only. Clamping requires kinetics. |
| `'raise'` | Reports values below the negative tolerance in inputs, transport, equilibrium, and reactions. Values inside tolerance stay in the profile. |
| `'allow'` | Permits signed concentrations, such as a net background charge. |

| Priority | Policy source |
| --- | --- |
| 1 | Explicit species policy. Contradictory `allow_negative` flags raise `ValueError`. |
| 2 | `allow_negative=True`, including the default for `Temperature`. `add_background_charge()` sets `'allow'` unless the species has an explicit policy. |
| 3 | Solver-owned pH uses `'allow'` under model `'raise'`. |
| 4 | Model policy. |

The default tolerance is `atol + rtol * scale`, where `atol` is the species
`atol` (or the model `atol` when unset) and `scale` is the largest
finite absolute concentration of the species across the input and output
of the stage. `negative_tol=0.0` checks for any finite negative value.
Other finite non-negative values set an absolute threshold in concentration
units. A `NegativeConcentrationError` gives the species, node and depth,
stage, step and time in its message. Call `reset()` or `solve()` to restart.

`column.clamp_count` gives a fresh snapshot of reaction endpoint corrections
since the last reset. The Batch guide lists solver-specific bounds, error
attributes, and counter fields. [Batch guide](batch-guide.md#negative-concentrations)

On the adaptive solvers, `'raise'` species enter rate expressions as `max(c, 0)`,
except inside `log`, `log10`, `sqrt`, denominators, power bases other than
literal exponents 0 or >= 1, comparisons and other calls, which keep the
positive floor `1e-16`. A depleted `'raise'` reactant therefore contributes no
rate. `'clip'` species keep the `1e-16` floor everywhere.

With `ode_method='batched_stiff'` on either ROS3 backend, `'raise'` species
with a positive negative tolerance reject error-accepted trials that cross from
`y >= 0` below `-tolerance` and retry at `0.45 * h`. Species already below zero
at the start of a step are unguarded so genuine crossings still raise
`NegativeConcentrationError` instead of stalling; `'clip'`, `'allow'`,
`negative_tol=0.0`, and SciPy routes are unaffected. Cumulative positivity
rejections are reported in `column.reaction_solver_stats.node_positivity_rejected`.

## Boundary Conditions

Depth `x` and velocity `w` are positive downward. Flux values are measured per
unit bulk area and are positive into the column at either end, downward at the
top and upward at the bottom. In the table, `g` is the prescribed boundary
value and `kappa` is the carrier capacity per bulk volume. It equals `theta`
for volume-based concentrations and `theta*density` for mass-based solids.

| Boundary object | Type strings (case-insensitive) | Top | Bottom | Typical use |
| --- | --- | --- | --- | --- |
| `Fixed(g)` | `'dirichlet'`, `'constant'` | `C = g` | `C = g` | Known concentration |
| `Flux(g)` | `'neumann'`, `'flux'` | `-kappa*D*dC/dx = g` | `+kappa*D*dC/dx = g` | Prescribed diffusive flux |
| `TotalFlux(g)` | `'danckwerts'`, `'total_flux'` | `-kappa*D*dC/dx + kappa*w*C = g` | `+kappa*D*dC/dx - kappa*w*C = g` | Deposition, an inlet feed, or a closed boundary |
| `NoFlux()` | `'flux'` with value 0 | `dC/dx = 0` | `dC/dx = 0` | Zero-gradient outflow or burial |

`NoFlux()` sets zero diffusive flux and allows advective exchange. Use
`TotalFlux(0)` to close a boundary under advection. Without advection,
the two flux conditions give the same result.

For a feed with concentration `C_in` and downward velocity `w`, prescribe
`kappa*w*C_in` at a Danckwerts top boundary. Use zero Neumann flux at the
bottom for a free outlet. A deposition flux also uses `'danckwerts'`.

Use `'danckwerts'` for inlets. With central advection and a `'flux'` or `'neumann'` inlet
(top `w > 0` or bottom `w < 0`) and a Dirichlet or closed outlet,
concentrations can grow spuriously at cell Péclet numbers
`Pe = |w|*dx/D > 2`. For uniform porosity, the inlet diagonal
contribution `s_b*(1 - Pe/2)` becomes negative and anti-diffusive,
where `s_b = kappa*D*dt/dx**2`.

## Dissolved vs. Solid Species

Dissolved oxygen above uses the porosity `phi` for its phase fraction.
Solid organic matter uses `1 - phi`.

```python
column.add_species('OM', D=20, init_conc=10, phase='solid', top=TotalFlux(100))
```

Solids typically have:
- Lower diffusion (bioturbation/mixing): D ≈ 10-50 cm²/yr
- Danckwerts boundary at the top (prescribed deposition)
- Zero diffusive flux at the bottom (solids leave by burial)

## Nonlocal pore-water exchange (bioirrigation)

Use `add_nonlocal_exchange` to relax a transported pore-water solute toward
a reference concentration throughout the sediment. The transport balance
includes the term `-theta * alpha * (C - C0)`, where `theta` is porosity and
`alpha` is a nonnegative rate in inverse model time. For depth in cm and
time in years, `alpha` has units yr⁻¹. A scalar applies at all depths.
A length-`N` array specifies a rate at each node.

```python
# A column with depth in cm, time in years, and a top Dirichlet value for O2.
column.add_nonlocal_exchange('O2', 7.2 * np.exp(-0.25 * column.x))

# History amount for the step ending at index i.
oxygen_to_water = column.boundary_flux('O2', i).top_flux
oxygen_to_water += column.nonlocal_exchange('O2', i)

# With streaming=True, use the same sum for an individual step.
report = streaming_column.step(1 / 365)
oxygen_to_water = report.top_flux['O2'] + report.nonlocal_['O2']
```

By default, `c0='top'` uses the top Dirichlet value at both ends of each
step. Set `c0` to a number, `f(t)`, or a linear interpolation table
`(times, values)` to specify a separate reference. Use an explicit `c0`
when a schedule makes the top boundary a flux boundary. Calling
`add_nonlocal_exchange` again replaces the rate and reference. Set
`alpha=0` to disable exchange. In streaming mode, first-time registration
after stepping requires calling `reset()` before the next step.

Only transported pore-water solutes can exchange. In a model with declared
phases, the solute must have `phase='aqueous'`. Solids, gas or sorbed
partition partners, and water-flow-bound species are excluded.
Keyword species that take their volume fraction from column porosity
declare a phase. In a mixed model, add `phase='aqueous'` to any legacy
solute declaration that uses nonlocal exchange.

The exchange amount is positive when solute leaves the pore water. It uses
the same concentration-times-length units as boundary amounts, for example
µmol cm⁻² when concentrations are in µmol cm⁻³ of pore water. Dirichlet
nodes contribute through their boundary budget. The accessor returns step
amounts by default and step-mean rates with `rate=True`. The discrete
transport inventory change is `-top_flux - bottom_flux - nonlocal_`.

Exchange uses the species' transport time weight. For pure exchange with a
constant bath, the solution preserves the sign of `C - C0` when
`(1 - time_weight) * max(alpha) * dt <= 1` over the active nodes. The solver
warns above this limit. Backward Euler preserves the sign at any step width.

## Defining Reactions

Use `add_reaction(name, equation, rate, per=...)` to derive the derivatives
from a chemical equation. This example transfers a solute to an immobile
solid using precipitation per pore-water volume and dissolution per mass
of solid.

```python
from porousmedialab import Column, TotalFlux

column = Column(length=1, dx=0.1, tend=0.1, dt=0.01, porosity=lambda x: 0.7 + 0.2 * (1 - x))
column.add_species('A', D=0.1, init_conc=1, top=TotalFlux(0), bottom=TotalFlux(0))
column.add_species('S', init_conc=0.1, mobile=False, phase='solid', density=2.65)

column.add_reaction('precipitation', 'A -> S', '0.5 * A', per='aqueous')
column.add_reaction('dissolution', 'S -> A', '0.2 * S', per='S')
print(column.reaction_table())
column.solve(verbose=False)
total_inventory = column.inventory('A') + column.inventory('S')
```

Register the species and constants first. Separate terms with `+` and use
`->` to separate the sides. Coefficients need a space before the species
name. They can be numbers, fractions such as `1/4`, or parenthesized
expressions of model constants, as in `(yield_A) A -> S`. Either side can
be empty for a source or sink. A mapping such as `{'A': -2, 'S': 1}`
is equivalent to `'2 A -> S'`. For a reversible reaction, use a signed
rate with `non_negative_rates=False`.

| `per` | Rate basis |
| --- | --- |
| `None` (default) | Common capacity of all species with a nonzero net coefficient. If their capacities differ, specify a carrier. |
| `'aqueous'` or `'solid'` | Pore-water or solid volume. At least one registered species must declare the selected phase. |
| A species in the equation | That species' carrier, including solid mass when it has a density. |

Phase names take precedence over species names. A capacity is the volume
fraction `theta`, or `theta * density` for a mass-basis solid. A reaction
with a water-flow-bound species and `per=None` must change only species
bound to water flow.

`column.reaction_table()` lists the equations, rates, carriers, net
coefficients and per-species balances before phase conversion. To change
a rate expression, edit `column.rates[name]`. Build Monod and inhibition
factors with `monod('O2', 'Km_O2')` and `inhibition('O2', 'Km_O2')` from
`porousmedialab.kinetics`. The helpers return strings for use after `*`,
such as `'k * OM * ' + monod('O2', 'Km_O2')`.

For manual derivatives, use `add_rate(name, expression, per=...)` with
`column.dcdt[species]`. Its default `per='aqueous'` selects pore-water volume.
A plain `column.rates[name] = expression` assignment or `add_rate(..., per=None)`
stores an unscaled rate. Both styles can appear in the same model. Terms
from declared reactions are added to any hand-written derivatives.
`column.rate_basis` shows the declared rate bases.

Each occurrence of a declared rate `R` uses the following conversion, with
`F = theta_solid / theta_aqueous` evaluated at every node.

| Rate carrier | Target carrier | Term |
| --- | --- | --- |
| Same carrier as the target | Same carrier as the rate | `R` |
| Pore-water volume | Solid volume | `R / F` |
| Solid volume | Pore-water volume | `R * F` |
| Any other differing pair | Species capacity `kappa_target` | `R * (kappa_rate / kappa_target)` |

A converted rate can appear in sums, with unary signs, multiplied by a
coefficient free of converted rates, or in a division numerator. Expressions
such as `R**2`, `1/R`, and `exp(R)` raise an error when `R` needs conversion.
`column.effective_dcdt()` returns the expressions used by the solvers without
editing `column.dcdt`. After `reconstruct_rates()`, `estimated_rates` uses
each rate's own basis and the species rate histories use each species' units.

`inventory()` integrates `kappa*C` over depth using half cells at the
boundaries. Flux boundaries take values per bulk area, and Dirichlet
boundaries take values in the species' concentration units. A mass-basis
species cannot bind to `ColumnWaterFlow`. A conversion cannot use a
water-flow-bound species as its source or target.

Use `column.set_constants(k=k_by_node)` to update reaction constants between
integration steps. Each value must be a finite real scalar or have shape
`(column.N,)`. The validated update applies to the next reaction stage and
leaves the transport matrices intact. The call can also include `pKa`,
`pKw`, and `conc_to_molar` for the acid-base system.

## Equilibrium in a column

Register an aqueous and a gas species, then call
`column.add_partition_equilibrium(aq, gas, Hcc)` with their names and the
dimensionless ratio `Hcc = C_aq / C_gas`. Partitioning conserves
`kappa_aq * C_aq + kappa_gas * C_gas` using each species' carrier capacity.
A mass-basis solid can serve as the partition partner for linear sorption.
Use `Hcc = 1/Kd` for the partition law `C_solid = Kd * C_aq`.
`henry_equilibrium` is an alias. For acid-base equilibrium, follow the
[Batch Guide](batch-guide.md#advanced-acid-base-equilibrium).

### Transported acid-base totals

Add DIC, background charge, and explicit ions as regular Column species
with their own transport and boundary conditions. Then register their
contributions to the charge balance. This example calculates freshwater
carbonate and water dissociation constants on a 0 to 30 °C profile.

```python
import numpy as np
from porousmedialab import Column

column = Column(length=1.0, dx=0.02, tend=1.0, dt=0.01)
column.add_species(1, 'DIC', 1, 2.0, 2.0, 'dirichlet', 0, 'flux')
column.add_species(1, 'Ca2', 1, 1.0, 1.0, 'dirichlet', 0, 'flux')
column.add_species(1, 'Bg', 1, 0.0, 0.0, 'flux', 0, 'flux')

t = 273.15 + np.linspace(0, 30, column.N)
pkw = 4470.99 / t - 6.0875 + 0.01706 * t
pk1 = (356.3094 + 0.06091964 * t - 21834.37 / t
       - 126.8339 * np.log10(t) + 1684915 / t**2)
pk2 = (107.8871 + 0.03252849 * t - 5151.79 / t
       - 38.92561 * np.log10(t) + 563713.9 / t**2)
column.add_acid(['CO2', 'HCO3', 'CO3'], np.column_stack((pk1, pk2)), total='DIC')
column.add_ion('Ca2', charge=2, read_only=True)
column.add_background_charge('Bg')
column.set_acid_base_constants(pKw=pkw, conc_to_molar=1e-3)
column.change_concentration_profile('Bg', 0, column.background_charge_for_ph(7.5))
```

A per-node pKa array has shape `(N, number_of_dissociations)`. Supply
pKw as a scalar or an `(N,)` array. Read-only ions contribute their
current concentration to the charge balance. Their profiles follow their
own reaction and transport equations.

Use `inventory('DIC')` and `boundary_flux('DIC')` for the transported
total. Diagnostic species such as `HCO3` are available through
`column.diagnostics` and have no inventory or boundary budget of their own.
Henry partitioning requires registered species. To model gas exchange
through a diagnostic, use a rate such as `kL * (CO2 - CO2sat)` on DIC.

## Running the Simulation

```python
column.solve(verbose=True)
```

### Numerical checks and mass balance

```python
print(column.check())
column.solve(verbose=False)
balance = column.mass_balance()
print(balance)
```

`check(dt=...)` evaluates a proposed step width without changing the model.
The reaction check estimates local stability at the initial concentrations
(or the committed streaming state). Stability limits can change as a nonlinear
reaction proceeds. Columns using upwind or auto advection report Peclet as an
accuracy guideline.

**Time-dependent kinetics: use `TIME`.** Refer to `TIME` in `functions`,
`rates`, or `dcdt` to access model time across all five ODE methods, Lie and
Strang splitting, history and streaming runs, and `reconstruct_rates()`. When
an expression references `TIME`, the column automatically registers an
untransported internal `TIME` species initialized to `tstart` with
`d(TIME)/dt = 1`; columns that do not reference `TIME` register nothing. `TIME`
is excluded from `state`, `mass_balance()`, and exports.

`'scipy'`, `'scipy_sequential'`, and `'batched_stiff'` also accept
`np.<function>` and still accept step-local `t` for backward compatibility,
emitting a `FutureWarning`. `t` is the time since the start of the current
reaction step, not model time, `reconstruct_rates()` cannot evaluate it, and it
will be removed in 5.0; use `TIME` instead.
`'rk4'` and `'butcher5'` also accept numexpr functions such as `tanh`, except
the reductions `max`, `min`, `sum` and `prod`, which combine all nodes. Use
`where(a > b, a, b)` for an elementwise maximum. A name or `np.` attribute
that the selected method cannot evaluate raises `ExpressionError` before the
run. Unused rates and constants appear in the
check report and trigger `UnusedNameWarning` at the start of a run when the
set changes.

`mass_balance("O2")["O2"]` reports the inventory, outward-positive boundary
and nonlocal exchanges, and changes from reactions, clamps and equilibrium.
Column amounts are per bulk area. `balance.closes()` compares the relative
residual of each species with a default tolerance of `1e-12`. The report covers
completed steps since `reset()` or a streaming `set_state()`.

With declared units, `check()` labels the step width, grid spacing and
corresponding limits. A mass balance has `report.unit` when both length
and concentration are declared, for example `'cm*mmol/L'`. Use it as the
source unit in `column.convert(value, report.unit, 'mmol/m2')`.

## Streaming time steps

Choose `streaming=True` to advance a column from a coupled driver. Pass a
positive finite width in model time units to each `step(dt)`. The model starts
at `tstart`, and `tend` is metadata. `current_time` and `step_index` advance
when the step commits. The constructor's `dt` stays available as the nominal
width.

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

`StepReport` holds the start and end inventories and time-integrated exchanges
for each registered physical species. Amounts are in concentration times length
per unit bulk area, with outward flux positive at each boundary. Use
`top_flux - top_advective` or `bottom_flux - bottom_advective` for the
diffusive exchange including Dirichlet re-pins. For each species the discrete
balance, to round-off and the residual of the transport solve, is

```text
inventory_end - inventory_start = -top_flux - bottom_flux - nonlocal_
                                 + reaction_amounts + clamp_amounts
                                 + henry_amounts + acid_base_amounts
```

`nonlocal_` is the outward-positive pore-water exchange amount configured
with `add_nonlocal_exchange()`. It is zero for species without exchange.
`reaction_amounts` use the solver endpoint before clipping or re-pinning.
`clamp_amounts` include all endpoint projections. `clamp_count`,
`clamp_counts` and `reaction_solver_stats` report work within the step.
The two latter fields include the step-local maxima. The report and its
mappings are read-only.

`get_state()` captures a `StepState` for replay in the same version on a
compatible streaming model. Capture it after applying the inputs for the next
step. Restoring it reinstates profiles, clock, equilibrium bindings and
telemetry. Keep the inputs for the retried step, including boundary values,
constants, diffusivity and solver options, consistent with the checkpoint.
A failed `step()` automatically restores the preceding committed state.

Read `column.state` for independent copies of the live physical profiles and
pass a mapping with the same species keys and one length-`N` array per species
to `set_state(mapping)`. This import refreshes chemistry diagnostics on warm
models, and the next step takes its starting inventory from the imported
profiles. `reset()` restores the setup seeds and allows changes to the model
structure. Use `inventory(..., -1)`, `boundary_flux(..., -1)`,
`nonlocal_exchange(..., -1)` and the flux estimators at index `-1` for
current results. The last boundary rate uses the actual width of the
committed step. Save reports externally for a longer history. Indexed
integration, `solve()`, rate reconstruction, HDF5 export and
`ColumnWaterFlow` require history mode.

Pass `None` or the next logical step index to `change_boundary_conditions`
to change inputs for the next step. Use index `0` during setup to update initial
Dirichlet pins and reset seeds. Each transported species retains up to eight
LU factorizations by step width and canonical boundary kinds. Boundary values
reuse factors. Changing `theta`, `density`, `w`, or `D` retires the affected
transport factors. Reaction conversion factors refresh after a carrier
capacity changes, including for immobile species. Update the `theta` of all
species in the same declared phase before the next step. To change a solid's
density, replace `species[name]['density']` with a positive finite scalar or
length-`N` array. Calling `add_rate` with a new declaration or editing the
phase or density basis changes the model structure and requires `reset()`.

## Depth-dependent diffusion

Supply one effective diffusivity per node, such as a molecular diffusivity
adjusted for local tortuosity plus a mixing diffusivity. The finite-volume
operator takes the harmonic mean of the neighbouring products `kappa * D`.
This preserves a single conservative flux through interfaces where both
properties jump. Scalar and uniform-array diffusivities use the same
arithmetic. The flux estimators use the local endpoint value of `D`.

Call `update_diffusion(name, D)` between steps. It keeps concentrations and
recorded exchanges intact and stores an independent copy of an array input.
In streaming mode the next call to `step()` factors the updated operator for
its width. History mode rebuilds the operator immediately. A positive
prescribed diffusive flux at the bottom still points upward into the column.

## Accessing Results

```python
# Concentration array: shape (N, num_timesteps)
# N = number of spatial points
conc = column.O2.concentration

# Depth array
x = column.x

# Time array
time = column.time

# Get profile at specific time index
profile_at_t10 = column.O2.concentration[:, 10]

# Get time series at specific depth index
timeseries_at_d5 = column.O2.concentration[5, :]
```

| Field | Role | Meaning |
| --- | --- | --- |
| `column.time`, `column.x` | Public result | Stored times and node depths, shapes `(T,)` and `(N,)`. |
| `species[name].concentration`, `diagnostics[name].concentration` | Public result | Stored concentrations, shape `(N, T)`. Species start at their initial concentration in column 0. |
| `estimated_rates[name]` | Public result | Reaction rates, shape `(N, T)`. After `reconstruct_rates()`, column `i` holds the rate evaluated at the concentrations at `time[i]`. During a run, `rk4` and `butcher5` put the rate of step `i+1` in column `i` and leave the last column zero. `scipy`, `scipy_sequential` and `batched_stiff` store zeros until reconstruction. |
| `species[name].rates` | Public result | During a run, `rk4` and `butcher5` store the reaction change of step `i` divided by `dt` in column `i`. Adaptive solvers store zeros. After reconstruction, shape `(N, T-1)` holds forward differences of concentration divided by `dt` for transport, reactions and equilibrium together, labelled by interval start. |
| `init_conc`, `theta`, `D`, `w`, `bc_*`, `phase`, `allow_negative`, `negative_policy`, `int_transport` in a species record | Input | Model setup. |
| `AL`, `AR`, `AL_lu`, `B`, `alpha` and `_`-prefixed species fields, `profiles`, `dynamic_functions` | Internal | Solver matrices and state that may change between releases. |

### Exporting to xarray and pandas

Install xarray with `pip install "porousmedialab[export]"`. Then run
`ds = column.to_xarray()` to copy the stored arrays with dimensions
`('x', 'time')`. Each variable has a `kind` attribute (`species`,
`diagnostic` or `rate`) and applicable declared `units`. Rates also have
their registered `expression`. The dataset attributes hold constants and
declared units. After reconstruction, `ds['O2'].diff('time') / column.dt`
matches the reconstructed species rates and labels them by interval end.

`column.to_dataframe('O2', x=[2.0, 5.0], time=1.0)` returns concentrations
in columns `time, x, species, value`. Each requested depth or time selects
the nearest grid node. Ties go to the lower coordinate, and the table shows
the coordinates used. Values up to half an end step past the grid select
the end node. Values farther away raise `ValueError`. Use `x` and `time`
to limit the size of the table for large runs.

For xarray export, give species, diagnostics and rates distinct names that
differ from the model's coordinates. The names `units_length`, `units_time`
and `units_concentration` are reserved for dataset attributes.
Both exports require history. For a streaming column, use `column.state`.

## Plotting Methods

Axes and colorbars show declared units where all required units are available.
With `contour_plot(days=True)`, the rescaled time axis keeps the generic
`Time` label.

```python
# Final concentration profiles for all species
column.plot_profiles()

# Single species profile
column.plot_profile('O2')

# Contour plot (depth vs time)
column.contour_plot('O2')

# Contour plots for all species
column.plot_contourplots()

# Time series at specific depths
column.plot_depths('O2', [1, 5, 10])  # Depths in cm

# Profiles at specific times
column.plot_times('O2', [0.1, 0.5, 1.0])  # Times

# Contour plots of reaction rates
column.reconstruct_rates()
column.plot_contourplots_of_rates()
```

The SciPy solvers leave `estimated_rates` at zero during the solve.
`reconstruct_rates()` evaluates the reaction rates from the stored concentrations.
For `'batched_stiff'`, reconstruction uses the SciPy rate evaluator, which
evaluates both branches of `where` eagerly. Keep both rate branches evaluable
on the stored profiles if you plan to reconstruct rates.

## Flux Estimation

`estimate_flux_at_top` and `estimate_flux_at_bottom` return the diffusive plus
advective flux `J = kappa*(-D*dC/dx + w*C)` at the boundary node, signed
positive **out of the column**: `-J` at the top (upward) and `J` at the bottom
(downward). Inflow is negative. `kappa` and `w` are the values at the boundary
node. The unit is substance amount per unit time and bulk area.

```python
# Flux at top boundary over time
flux_top = column.estimate_flux_at_top('O2')

# Flux at bottom boundary
flux_bot = column.estimate_flux_at_bottom('O2')

# With specific time indices
flux_top_subset = column.estimate_flux_at_top('O2', idx=slice(0, 100))

# Last stored time only (returns one value)
flux_top_last = column.estimate_flux_at_top('O2', idx=-1)

# Lower order derivative (default is 4)
flux_top = column.estimate_flux_at_top('O2', order=2)
```

The derivative is a one-sided difference over the `order + 1` nodes next to
the boundary (`order` 1 to 4, default 4), so the grid needs at least
`order + 1` nodes. It assumes that the profile and `theta` are smooth across
these nodes. A porosity step between two of them, or a front thinner than
about three cells, can bias every order by tens of percent. Reduce `dx` until
such features lie outside the stencil.

The estimate uses the stored profile, which is the state after reactions and
equilibrium. In a column with reactions or equilibrium it can differ from the
flux that the transport step moved across the boundary, and it need not be
zero at a zero-flux boundary. With kinetic reactions the difference is
proportional to `dt/dx`, so reduce the time step together with `dx`.

## Saving and Loading Profiles

After `column.save_results_in_hdf5()`, `to_xarray()` contains the same stored
times, species concentrations and reconstructed rates as the HDF5 file for
those variables.

Save final profiles for restart:
```python
column.save_final_profiles()
# Creates CSV files: O2.csv, OM.csv, etc.
```

Profiles can also be written to a specific directory:

```python
column.save_final_profiles(directory='restart_profiles')
```

Load profiles as initial conditions:
```python
column.load_initial_conditions()
# Loads from CSV files in current directory
```

To load from a directory:

```python
column.load_initial_conditions(directory='restart_profiles')
```

## Changing Boundary Conditions

In a custom time loop, pass the time index at which the boundary changes.
The method is quiet by default. Set `verbose=True` to print the species
and time of the change.

```python
column.change_boundary_conditions(
    element='O2',
    i=1,  # Time index for this example
    bc_top_value=0.1,
    bc_top_type='dirichlet',
    bc_bot_value=0,
    bc_bot_type='flux',
    verbose=True
)
```

### Time-dependent values and schedules

Boundary objects and the legacy value fields accept numbers, callables
`f(t)` and `(times, values)` tables. A callable
receives a Python float in model time units and returns a finite real scalar.
Tables use linear interpolation over finite, strictly increasing times and
must cover the evaluation times. History models check table coverage at
registration. Transport samples tables at step ends, so use a sufficiently
small step to resolve changes between knots.

Call `set_boundary()` to update either side independently. Pass a number,
callable or table to keep the current kind. Pass a boundary object or
`(kind, value)` to set the kind and value together. For a schedule, pass a
list of `(start, kind, value)` entries in increasing time order. Omit a
side to keep its inputs. This Freeze-Thaw example alternates the oxygen
boundary between a fixed concentration and zero diffusive flux.

```python
import numpy as np
from porousmedialab import Fixed

def surface_temperature(t):
    days = 365 * t
    mean = 5 if days % 14 < 7 else -10
    return mean + 5 * np.sin(2 * np.pi * days)

column.set_boundary("Temperature", top=Fixed(surface_temperature))
column.set_boundary("O2", top=[
    (0, "dirichlet", 0.231),
    (7 / 365, "flux", 0),
    (14 / 365, "dirichlet", 0.231),
    (21 / 365, "flux", 0),
])
column.solve()
```

A schedule starts at or before the current time. For a step from `t0` to
`t1`, the entry is selected at `t1 - 1e-6 * (t1 - t0)` and applies to
the entire step. A switch exactly at a step end takes effect on the next
step. Value changes reuse the existing transport factors. A change of kind
uses the operator for that kind.

| Splitting | Operator order | Dirichlet re-pins |
| --- | --- | --- |
| Lie | Transport, equilibrium, reaction, equilibrium | End value after transport |
| Strang | Half reaction, equilibrium, transport, equilibrium, half reaction, equilibrium | Start value before transport, end value after transport |

Transport couples the start and end Dirichlet values and uses the trapezoidal
mean of prescribed flux values. The Dirichlet boundary budget uses both
levels for the interior face. These rules also apply to streaming steps,
where `t0` is `current_time` and `t1 = t0 + dt`. The two-level forcing is
second order in time for transport. Lie splitting with reactions remains
first order.

In history mode, `set_boundary()` sets up the run and pins an initial
Dirichlet value at `time[0]` without adding to the flux ledger. Use
`change_boundary_conditions(..., i, ...)` in a manual loop. A source
attached for step `i >= 1` starts at `time[i-1]`. In streaming mode,
`set_boundary()` pins the seed while cold and applies subsequent updates on
the next step. Boundary inputs stay with the model across checkpoint replay.

A numeric update detaches a source on that side. For a sourced side, the
solver overwrites direct edits to `bc_top_value` or `bc_bot_value` at the
start of the next step. These attributes hold the evaluated end values
after the step. Use tables or module-level functions for models you need to
pickle. Use `copy.deepcopy()` to copy a model with a lambda source.
`ColumnWaterFlow` species accept numeric boundary values.

## Complete Example

```python
from porousmedialab import Column, Fixed, TotalFlux

# Create sediment column
w = 0.2       # Burial rate (cm/yr)
L = 25        # Depth (cm)
dx = 0.2      # Grid spacing (cm)
t = 1         # Simulation time (years)
dt = 1e-3     # Timestep (years)
phi = 0.9     # Porosity

sediment = Column(L, dx, t, dt, w, porosity=phi)

# Add dissolved oxygen
sediment.add_species('O2', D=368, init_conc=0, top=Fixed(0.231))

# Add organic matter (solid)
sediment.add_species('OM', D=20, init_conc=10, phase='solid', top=TotalFlux(100))

# Add CO2 product
sediment.add_species('CO2', D=368, init_conc=0, top=Fixed(0))

# Define reaction
sediment.constants['k'] = 1.0
sediment.constants['Km'] = 0.02

sediment.rates['R_ox'] = 'k * OM * O2 / (Km + O2)'

sediment.dcdt['O2'] = '-R_ox'
sediment.dcdt['OM'] = '-R_ox'
sediment.dcdt['CO2'] = 'R_ox'

# Run simulation
sediment.solve()

# Visualize
sediment.plot_profiles()
sediment.contour_plot('O2')
```

For a larger reaction network, see the [sediment diagenesis tutorial](tutorials/sediment-column.md).
## Transport with time-dependent water flow

Solve a Richards model on `column.time` and map it onto the transport grid.
Add each species with a standard boundary kind, then bind the aqueous species
that follow the flow. [Richards mapping example](richards-guide.md#mapping-water-flow-to-a-column-grid)

```python
flow = model.to_column(column)
column.set_water_flow(flow, species='Cl', advection='upwind')
column.change_boundary_conditions('Cl', 0, 1.0, 'inflow_concentration',
                                  0.0, 'inflow_concentration')
column.solve(verbose=False)
amount = column.inventory('Cl')
exchange = column.boundary_flux('Cl')
```

For each bound species, the transport step uses the downward Darcy flux `q`,
the volumetric water content `theta` for face diffusion, and the total water
`storage` for solute capacity. Total storage includes elastic storage. It
also weights the areal inventory and the aqueous side of Henry partitioning.
Gas phases keep their constant species `theta`. Select the aqueous forms of
an acid-base component together.

In the table, `Q_in` is the inward Darcy flux, `q` at the top and `-q` at
the bottom. Boundary exchange is per unit bulk area.

| Boundary kind | Boundary value | Behaviour with water flow |
| --- | --- | --- |
| `dirichlet`, `constant` | Concentration | Pin the boundary node to the specified concentration during transport. |
| `neumann`, `flux` | Inward diffusive flux | Add advective exchange using the boundary concentration. Use zero diffusive flux for liquid outflow, including liquid exfiltration at the top. |
| `danckwerts`, `total_flux` | Inward total flux | Set the sum of advective and diffusive fluxes. A value of zero closes the boundary to solute. |
| `inflow_concentration` | Concentration of incoming water | At either end, inflow brings `Q_in * g` for concentration `g`. Top evaporation retains solute. Bottom drainage exports solute at the boundary concentration. |

A spatially uniform tracer stays uniform when the water-flow balance closes and
the boundary data admit that concentration. For a uniform concentration `c`,
use `c` at a Dirichlet boundary, zero Neumann flux, `Q_in * c` at a Danckwerts
boundary, or `c` for inflow. Evaporation at an `inflow_concentration` top
concentrates the remaining solute.

Species bound to `ColumnWaterFlow` require the default species scheme,
`time_weight=0.5` and `advection='central'`. The `set_water_flow` keyword
`advection` controls the water-flow stencil. Choose `'upwind'` for
advection-dominated flow, and reduce the time step if the Courant number
is high. Check realised amounts with `boundary_flux`. Set `rate=True`
to divide by the actual width of each interval. The `estimate_flux_*`
methods require the constant-flow transport path.

Bind or replace the flow before the first step or after `reset()`. The column
takes a read-only copy of the input. To detach, first change any
`inflow_concentration` boundaries to standard kinds and call
`column.set_water_flow(None, species='Cl')` to release all bound species.

## Monolithic coupled transport-reaction-pH solver

By default, `Column` uses operator splitting (`coupling='operator_split'`).
When fast reactions deplete a solute inside the top boundary layer within
a single outer step, operator splitting can under-predict boundary fluxes
unless the outer step is subdivided. Pass `coupling='monolithic'` to
`Column` or `Column.from_grid()` to integrate transport, kinetic
reactions, and implicit pH simultaneously with an adaptive 3rd-order
L-stable Rodas3 method inside each `step()` call:

```python
from porousmedialab import Column, Fixed, NoFlux, reaction_backend

column = Column.from_grid(
    x, tend=1.0, dt=1 / 365,
    streaming=True,
    ode_method='batched_stiff',
    ph_coupling='implicit',
    coupling='monolithic',
    reaction_backend='compiled',  # or 'numpy'
    rtol=1e-4, atol=1e-8,
    max_step=None,                # optional sub-step cap in model time units
)
```

Requirements and behavior under `coupling='monolithic'`:

- Requires `streaming=True`, `ode_method='batched_stiff'`, and
  `reaction_threads=1`. If an acid-base system is registered,
  `ph_coupling='implicit'` is required. Henry/partition equilibria,
  water flow, and dynamic callable or table boundary/exchange values
  that differ between the start and end of a step are rejected with
  `ValueError`. Piecewise-constant boundary schedules resolve per step
  using the same rule as `operator_split`, and updating values between
  steps via `set_boundary()` is supported.
- `coupling` is read-only after construction. `max_step` accepts `None`
  or a positive finite number in model time units and can be adjusted
  between steps. `splitting` and `time_weight` are ignored (`check()`
  reports an informational note).
- There is no silent fallback to operator splitting or another backend.
  Step failures (`attempt_limit`, `underflow`, `nonfinite`, `singular`,
  `ph_root`) raise `MonolithicSolverError` (a subclass of
  `NumericalInstabilityError`) and leave the model at the pre-step
  state.
- Under `negative_policy='raise'`, each species gets a per-species
  positivity floor fixed once from its opening state
  `min(-min(negative_tol, 10 * atol), min(0, min_n C_0))`: opening or
  imported negative concentrations below `-negative_tol` are accepted
  unless the step drives any active node of that species below its
  opening minimum, and are counted in
  `MonolithicSolverStats.negative_policy_events`. Because Rodas3 is not
  positivity-preserving, setting `negative_tol=0.0` disables the
  in-step positivity guard (preventing substep stalls) while still
  raising `NegativeConcentrationError` if an active node commits with a
  truncation-level undershoot ahead of a front entering zero; prefer
  `negative_tol=None` (default) or a positive `negative_tol` under
  `coupling='monolithic'`.
- Each `StepReport` populates exact discrete boundary fluxes,
  `nonlocal_`, `reaction_amounts`, `clamp_amounts`, per-reaction bulk
  amounts `rate_amounts` (weighted by carrier capacity `w_r(x)`: the
  common species capacity for default `add_reaction(..., per=None)`,
  the declared phase volume fraction or species capacity for explicit
  `per=...`, and `1.0` for plain `add_rate(..., per=None)` and dict
  rates), and per-step `monolithic_solver_stats`
  (`MonolithicSolverStats`). Matching `Column.mass_balance()`,
  `reaction_amounts` integrates over all grid nodes (with Dirichlet
  boundary fluxes including the matching boundary-cell reaction term)
  and `clamp_amounts` is positive when negative concentrations are
  lifted to zero, so
  `dI = -top_flux - bottom_flux - nonlocal_ + reaction_amounts + clamp_amounts`
  closes to roundoff. Cumulative statistics are available on
  `column.monolithic_solver_stats` and saved in `StepState` checkpoints.
- Use `reaction_backend.prepare(column)` to warm the compiled Numba
  dispatcher before stepping. Updating diffusion, constants, or boundary
  values between steps causes zero recompilations.
- `StepState` checkpoints carry a `'monolithic'` schema marker so
  checkpoints cannot be restored across `operator_split` and `monolithic`
  columns.

### Finite well-mixed top reservoir (`Reservoir`)

Under `coupling='monolithic'`, aqueous transported species can couple their top
boundary to a finite well-mixed overlying water reservoir of height `H = V_contact / A_sed`
(in model length units) with optional constant source `S` (amount per bulk area
per model time, negative values allowed):

```python
from porousmedialab import Column, Fixed, NoFlux, Reservoir

column.add_species(
    'O2', D=120.0, init_conc=0.1, phase='aqueous',
    top=Reservoir(height=377.89, conc=0.112, source=0.0),
    bottom=NoFlux(),
)
# Daily update between steps (height, one-shot reset conc, source):
column.set_boundary('O2', top=Reservoir(377.89, conc=0.108, source=0.0))
```

Governing balance (inward-to-sediment positive `J`):

```text
H * dC_top/dt = -J_top - J_irr + S
```

Because `Column` uses a vertex-centred grid, node 0 has half control volume
`V0` and capacity `m0 = V0 * kappa_0`. Continuity `C_0 = C_top` lumps the
reservoir and node-0 half cell into one unknown `z = C_top = C_0` with capacity
`H + m0`, solved implicitly inside the same Rodas3 step and implicit pH system.
In the limit `H -> inf`, trajectories and `top_flux` converge to `Fixed(C0)` at
`O(1/H)`.

Update semantics and requirements:

- **One-shot `conc` reset vs continuity.** Passing `Reservoir(H, conc=C0, source=S)`
  updates `H` and `S` and schedules a one-shot reset to `C0` for the next
  `step()`. At step start, node 0 is conservatively equilibrated with the
  reservoir without creating mass:
  `Delta_bw = m0 * (C0_old - C0) / (H + m0)` and `C_eq = C0 + Delta_bw`.
  Passing `conc=None` updates `H` and `S` while keeping the evolved `C_top`
  (on first attach, starting from the current node-0 value with `Delta_bw = 0`).
  Passing a plain number `set_boundary(name, top=v)` while the species is a
  reservoir keeps `H` and `S` and schedules a reset to `float(v)`. Switching
  to `Fixed`, `Flux`, `TotalFlux`, or `NoFlux` leaves reservoir mode and clears
  the reservoir configuration and any pending reset.
- **Discrete conservation identities.** When at least one reservoir is attached,
  `StepReport.reservoir_top` and `StepReport.reservoir_delta` return read-only
  mappings in registration order (`None` when no reservoir is attached).
  `reservoir_delta` is accumulated directly from `H * (Delta_bw + sum dz)` to
  avoid catastrophic cancellation at large `H`, and satisfies:
  - Sediment (unchanged, `mass_balance()` closes untouched):
    `dI_sed = -top_flux - bottom_flux - nonlocal_ + reaction_amounts + clamp_amounts`
  - Reservoir:
    `reservoir_delta = top_flux + nonlocal_ + S * dt`
  - Combined:
    `dI_sed + reservoir_delta = S * dt - bottom_flux + reaction_amounts + clamp_amounts`
- **Positivity and uptake bound.** For `'raise'` (`negative_tol > 0`), `z` uses
  the in-step and commit floor `min(-min(negative_tol, atol), min(0, C_eq))`;
  for `'raise'` with `negative_tol=0.0`, the in-step positivity guard is off
  and commit enforces the strict floor `min(0, C_eq)` at node 0; for `'clip'`,
  `z` uses `min(-atol, min(0, C_eq))` and is never clipped at node 0 so the
  reservoir identity closes exactly. Consequently, uptake satisfies
  `-(top_flux + nonlocal_) <= H * (C_top_start + atol) + S * dt`. A negative
  source `S < 0` that exceeds the reservoir inventory raises
  `MonolithicSolverError('underflow')` and rolls back the step.
- **Scope and free gases.** `Reservoir` is supported only on `Column` with
  `coupling='monolithic'`, on the top boundary, for aqueous transported solutes,
  and with `c0='top'` when nonlocal exchange is attached. Legacy
  `bc_top_type='reservoir'`, `('reservoir', v)` tuples, and boundary schedules
  are rejected with `ValueError`. A free gas declared with `phase='aqueous'`
  (such as dissolved/ebullitive `CH4g` sharing pore-water porosity) cannot be
  distinguished automatically and should stay on `Fixed(0.0)` by caller choice.
- **Checkpoints and restarts.** `C_top` lives in `profiles[name][0]` with no
  second copy; unconsumed `conc` resets are stored in
  `StepState.reservoir_pending`. `reset()` restores the pre-first-step pending
  reset while keeping `H` and `S`. When restoring a checkpoint and updating
  daily forcing, follow **restore, then configure** (`set_state(checkpoint)`
  before `set_boundary(...)`), because `set_state(StepState)` overwrites
  `reservoir_pending` from the checkpoint whereas `set_state(mapping)` updates
  profiles only and preserves any pending reset. Updating `H`, `conc`, `source`,
  `D`, `alpha`, constants, or the set of reservoir species causes zero Numba
  recompilations.

## Tips

1. **Transport schemes.** Set column defaults at construction. Each transported
   species can override either keyword in `add_species`. The settings apply
   to transport, time-dependent boundary data and nonlocal pore-water exchange.

   | Setting | Effect |
   | --- | --- |
   | `time_weight=0.5` (default) | Crank-Nicolson, second order in time for smooth transport data |
   | `0.5 < time_weight < 1.0` | Theta-method, first order in time |
   | `time_weight=1.0` | Backward Euler, first order in time |
   | `advection='central'` (default) | Centered advection. A directional face Péclet number above 2 can cause oscillations. |
   | `advection='upwind'` | First-order donor-node advection on every face, with added numerical diffusion |
   | `advection='auto'` | Upwind a face when either directional face Péclet number or an applicable boundary Péclet number exceeds 2, up to roundoff tolerance. Center the other faces. |

   With `time_weight=1.0` and `advection='upwind'` or `'auto'`, transport
   preserves non-negative concentrations at any `dt` for every boundary pair
   and any non-negative nonlocal exchange rate, provided initial, Dirichlet,
   inward flux and bath values are non-negative and every `'flux'` side is
   an outflow, stagnant, or an inlet with `2*abs(w)*dt/dx < 1`. Use
   `'danckwerts'` at inlets. For a fixed backward Euler scheme with automatic
   upwinding in a streaming model, for example:

   ```python
   column = Column(length=10, dx=0.1, tend=1, dt=0.01,
                   streaming=True, time_weight=1.0, advection='auto')
   ```

   Crank-Nicolson is stable at any `dt` for pure diffusion. For positivity,
   `D*dt/dx**2 <= 1` is sufficient in uniform pure diffusion with non-negative
   inputs. `desolver.transport_diagnostics(...)` reports physical face and
   boundary Péclet numbers, Courant and effective Fourier numbers, the scheme
   and the number of upwinded faces. A Fourier number above 1 indicates a
   negative explicit diagonal. `TransportStabilityWarning` reports loss of
   implicit positivity, anti-diffusive central boundary rows, or an explicit
   exchange weight that reverses the sign of the bath concentration difference.
2. **Grid resolution.** Put several nodes across steep fronts, such as the
   oxygen penetration depth. Use a smaller uniform `dx` or pass node depths
   to `Column.from_grid()`. `stretched_grid()` can refine the grid near the top.
3. **Solver selection.** `'scipy'` is the default and can be faster on fine grids
   with few species, as in the stiff-chain benchmark. Try `'batched_stiff'` for
   pointwise stiff kinetics with many interacting species.
4. **Units**: Common choices:
   - Length: cm
   - Time: years or days
   - Concentration: mol/L or µmol/cm³
   - Diffusion: cm²/time_unit
5. **Debugging**: Check `column.x` to verify grid setup
