# Boundaries, Schedules, and Nonlocal Exchange

Configure top and bottom boundary conditions on `Column`, drive time-varying forcing with callables, interpolation tables, or piecewise schedules, add bioirrigation (nonlocal pore-water exchange), and update depth-dependent diffusivities.

## Boundary condition objects

Depth $x$ and velocity $w$ are positive downward. Prescribed boundary flux values $g$ are measured per unit bulk area and are **positive into the column** at both ends (downward at the top, upward at the bottom). Carrier capacity $\kappa$ equals $\theta$ for volume-based species and $\theta \rho$ for mass-based solids. See {doc}`../science/conventions` for the full sign convention table.

| Boundary object | Legacy type strings | Top ($x = 0$) | Bottom ($x = L$) | Typical use |
| --- | --- | --- | --- | --- |
| `Fixed(g)` | `'dirichlet'`, `'constant'` | $C = g$ | $C = g$ | Known boundary concentration |
| `Flux(g)` | `'neumann'`, `'flux'` | $-\kappa D \frac{\partial C}{\partial x} = g$ | $+\kappa D \frac{\partial C}{\partial x} = g$ | Prescribed diffusive flux |
| `TotalFlux(g)` | `'danckwerts'`, `'total_flux'` | $-\kappa D \frac{\partial C}{\partial x} + \kappa w C = g$ | $+\kappa D \frac{\partial C}{\partial x} - \kappa w C = g$ | Deposition, inlet feed, or closed boundary |
| `NoFlux()` | `'flux'` with value `0` | $\frac{\partial C}{\partial x} = 0$ | $\frac{\partial C}{\partial x} = 0$ | Zero-gradient outflow / burial |
| `Reservoir(H, conc, source)` | *(object only)* | Coupled well-mixed overlying box | *(top only)* | Finite bottom-water reservoir under `coupling='monolithic'` |

`NoFlux()` sets zero diffusive flux and allows advective burial or outflow. Use `TotalFlux(0)` to close a boundary completely under advection.

### Inlet stability rule

Use `TotalFlux(...)` (`'danckwerts'`) for advective inlets. For a feed of concentration $C_{\text{in}}$ and downward velocity $w$, prescribe $\kappa w C_{\text{in}}$ at the top and `NoFlux()` at the bottom for a free outlet. With central advection and a `Flux` (`'neumann'`) inlet (top $w > 0$ or bottom $w < 0$), concentrations can grow spuriously when the cell Péclet number $\text{Pe} = |w|\Delta x / D > 2$.

## Time-dependent values and schedules

Boundary objects accept scalars, callables `f(t)` (returning a finite float for model time `t`), and `(times, values)` linear interpolation tables.

Use `set_boundary()` to update either side independently:

- Pass a number, callable, or table to update the value while keeping the boundary kind.
- Pass a boundary object (`Fixed(...)`, `TotalFlux(...)`, etc.) or `(kind, value)` to set kind and value together.
- Pass a list of `(start_time, kind, value)` tuples in strictly increasing time order for a piecewise schedule.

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

### Schedule evaluation and two-level forcing

For a step from $t_0$ to $t_1$, the active schedule entry is evaluated at $t_1 - 10^{-6}(t_1 - t_0)$ and applies for the whole step, so a switch exactly at $t_1$ takes effect on the following step.

| Splitting | Operator order | Dirichlet re-pins |
| --- | --- | --- |
| Lie (`'lie'`) | Transport, equilibrium, reaction, equilibrium | End value after transport |
| Strang (`'strang'`) | Half reaction, equilibrium, transport, equilibrium, half reaction, equilibrium | Start value before transport, end value after transport |

Transport couples start and end Dirichlet values and uses the trapezoidal mean of prescribed flux values (second-order in time for pure transport). Value updates reuse cached LU factorizations; kind changes use the operator for the new kind.

In a manual history loop, use `change_boundary_conditions(element, i, bc_top_value, bc_top_type, bc_bot_value, bc_bot_type, verbose=False)` to update step `i`. In streaming mode, pass `None` or the next logical step index, or call `set_boundary()` between `step()` calls.

Use interpolation tables or module-level functions if you need to pickle a model; use `copy.deepcopy()` for models with lambda boundary sources.

## Nonlocal pore-water exchange (bioirrigation)

Use `add_nonlocal_exchange(species, alpha, c0='top')` to add a relaxation source/sink $-\theta \alpha (C - C_0)$ to a transported aqueous solute, where $\alpha \ge 0$ is an exchange rate in inverse model time (scalar or length-`N` array):

```python
# Depth in cm, time in yr, top Dirichlet boundary for O2
column.add_nonlocal_exchange("O2", 7.2 * np.exp(-0.25 * column.x))

# History step ending at index i (outward positive)
oxygen_to_water = column.boundary_flux("O2", i).top_flux
oxygen_to_water += column.nonlocal_exchange("O2", i)

# Streaming step (outward positive)
report = streaming_column.step(1 / 365)
oxygen_to_water = report.top_flux["O2"] + report.nonlocal_["O2"]
```

- `c0='top'` (default) uses the top Dirichlet concentration at both ends of each step. Supply a scalar, callable `f(t)`, or `(times, values)` table when the top boundary is not `Fixed`.
- Calling `add_nonlocal_exchange()` again replaces the rate and reference; `alpha=0` disables exchange. In streaming mode, registering exchange for the first time after stepping requires `reset()`.
- Only transported aqueous solutes are eligible (solids, partition partners, and `ColumnWaterFlow`-bound species are excluded).
- Exchange amounts are **positive when solute leaves pore water** (outward positive), so the discrete transport inventory change is $-\text{top\_flux} - \text{bottom\_flux} - \text{nonlocal\_}$.
- For pure exchange with constant $C_0$, sign preservation requires $(1 - \theta_t)\max(\alpha)\Delta t \le 1$, where $\theta_t$ is `time_weight`. Backward Euler (`time_weight=1.0`) preserves sign for any `dt`.

## Depth-dependent diffusion

Pass a length-`N` array for `D` in `add_species` to represent tortuosity-adjusted molecular diffusion plus depth-varying bioturbation. The finite-volume operator uses the harmonic mean of neighbouring $\kappa D$ products at every interior face so fluxes remain strictly conservative across sharp property jumps.

Call `column.update_diffusion(name, D)` between steps to change diffusivity without touching concentrations or recorded exchanges. In streaming mode, the updated operator is factored on the next `step()`; in history mode, it rebuilds immediately.
