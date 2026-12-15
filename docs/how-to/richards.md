# Unsaturated Water Flow (Richards Equation)

`RichardsModel` simulates 1D vertical water flow in variably saturated soils using a mass-conservative mixed-form finite-volume scheme (Celia, Bouloutas, and Zarba, 1990) with backward Euler time stepping, Newton iteration, and adaptive substeps, and maps the resulting flow field conservatively onto a `Column` grid.

## Governing equations, grid, and units

The mixed-form Richards equation with upward vertical elevation $z$ is:

$$\frac{\partial S}{\partial t} = -\frac{\partial q}{\partial z}$$

$$q = -K(\psi) \left(\frac{\partial \psi}{\partial z} + 1\right)$$

$$S(\psi) = \theta(\psi) + S_s \int_0^\psi S_e(h)\,\mathrm{d}h$$

where $\psi$ is pressure head, $\theta(\psi)$ is volumetric water content, $S_e$ is effective saturation, $S_s$ is specific storage, $K(\psi)$ is hydraulic conductivity, and $q$ is upward-positive Darcy flux. `vg.storageFun(psi, pars)` evaluates $S(\psi)$ and `vg.CFun(psi, pars)` evaluates $\mathrm{d}S/\mathrm{d}\psi$.

```text
z increases upward
          -- top face, q[-1]
          o  top cell centre, z[-1]
          -- interior face, halfway between centres
          o  ...
          -- interior face
          o  bottom cell centre, z[0]
          -- bottom face, q[0]
```

Supply strictly increasing cell-centre elevations `z`. Boundary faces sit half the nearest cell spacing beyond the end centres (a one-cell grid has thickness `0.1`). The model exposes face elevations as `zFaces` and cell thicknesses as `dzCell`.

Use one consistent length unit for elevations and pressure head, and one consistent time unit. Conductivity and flux use $L/T$; van Genuchten $\alpha$ and specific storage $S_s$ use $L^{-1}$. Bundled soil presets in `porousmedialab.vg` use metres and days.

## Boundaries and output times

Flux $q$ is positive **upward**, so negative `qTop` is infiltration:

- Top boundary: `qTop` (default `-0.01`) takes precedence over `psiTop`. Set `qTop=None` and supply `psiTop` for a prescribed top pressure head.
- Bottom boundary: `qBot` takes precedence over `psiBot`. Omitting both gives a free-draining bottom ($q = -K$ at the bottom cell). Set a face flux to `0` for an impermeable boundary.
- Interior and prescribed-head faces use the arithmetic mean of adjacent conductivities.

A scalar `t` specifies a duration starting at `0`; an array `t` gives all output times and may start at a nonzero time. `model.psi` has shape `(T, n)` and `model.q` has shape `(T - 1, n + 1)` containing substep-time-averaged face fluxes over each output interval. After a solve, `psi0` holds a copy of the final head profile; reset it to rerun from the original initial condition.

## Solver controls

All controls are optional keyword arguments to `solve()` (`span = t[-1] - t[0]`):

| Keyword | Default | Purpose |
| --- | --- | --- |
| `dt_initial` | `1e-4 * span` | Initial substep size, capped by `dt_max` |
| `dt_min` | `1e-10 * span` | Minimum allowed substep size on retries |
| `dt_max` | `span` | Maximum allowed substep size |
| `time_tol` | `1e-5` | Dimensionless local error control on water-content changes (`np.inf` disables) |
| `max_steps` | `10000 + ceil(interval / dt_max)` | Maximum attempted substeps per output interval |

For cell $i$ and substep $\Delta t$, Newton iteration solves the discrete conservation equation:

$$\Delta z_i \left(S_i^{n+1} - S_i^n\right) = \Delta t \left(q_i^{n+1} - q_{i+1}^{n+1}\right)$$

A substep converges when every cell's water-content residual is at most $10^{-10}$ and the relative head update $|\Delta \psi| / (|\psi| + 1/\alpha)$ is at most $10^{-8}$. Failed Newton solves retry at $\Delta t / 2$. `model.stats` reports accepted `steps`, Newton `iterations`, and `rejected` substeps. Reduce `time_tol` or `dt_max` for tighter first-order temporal accuracy.

## Checking the water balance

```python
import numpy as np
from porousmedialab import Column, vg
from porousmedialab.richardsmodel import RichardsModel

column = Column(length=1.0, dx=0.05, tend=0.1, dt=0.01)
z = (np.arange(20) + 0.5) / 20
soil = vg.HygieneSandstone()
model = RichardsModel(
    z, column.time, np.full(z.size, -1.0),
    qTop=-0.01, qBot=0.0, soil_params=soil,
)
model.solve()

water = model.water_storage()
net_inflow = np.diff(model.t) * (model.q[:, 0] - model.q[:, -1])
residual = water[1:] - water[0] - np.cumsum(net_inflow)
```

`water_storage()` integrates total water storage per unit area across the column. Interior face fluxes telescope exactly, so `residual` measures closure to floating-point and nonlinear solver tolerances.

## Mapping water flow to a `Column` grid

`model.to_column(column, z_surface=None)` conservatively maps Richards water content, total storage, and fluxes onto any history `Column` (uniform or `Column.from_grid`) whose time grid matches `model.t` and whose depths lie inside the Richards domain (increasing downward from `z_surface`, default top Richards face):

```python
flow = model.to_column(column)
cell_balance = flow.balance_residual()

column.add_species(
    theta=0.3, name="Cl", D=0.01, init_conc=1.0,
    bc_top_value=0.0, bc_top_type="total_flux",
    bc_bot_value=0.0, bc_bot_type="total_flux",
)
column.set_water_flow(flow, species="Cl", advection="upwind")
column.change_boundary_conditions(
    "Cl", 0, 1.0, "inflow_concentration",
    0.0, "inflow_concentration",
)
column.solve(verbose=False)
amount = column.inventory("Cl")
exchange = column.boundary_flux("Cl")
```

In `ColumnWaterFlow`:

- `theta` and `storage` have shape `(N, T)` (control-volume averages); `storage` includes elastic storage and weights solute capacity, areal inventory, and aqueous Henry partitioning, while `theta` weights face diffusion.
- `q` has shape `(N + 1, T - 1)` and is **positive downward** (matching `Column` depth $x$), so infiltration enters at positive `q[0]`.
- `balance_residual()` verifies cell-by-cell storage closure against net inflow over every interval.

### Solute boundary conditions with water flow

Let $Q_{\text{in}}$ be inward Darcy flux ($q$ at top, $-q$ at bottom):

| Boundary kind | Value | Behavior with water flow |
| --- | --- | --- |
| `'dirichlet'`, `'constant'` | Concentration | Pin boundary node concentration during transport. |
| `'neumann'`, `'flux'` | Inward diffusive flux | Add advective exchange using boundary concentration; use `0` for liquid outflow/exfiltration. |
| `'danckwerts'`, `'total_flux'` | Inward total flux | Prescribe combined advective + diffusive flux (`0` closes the boundary to solute). |
| `'inflow_concentration'` | Incoming water concentration $g$ | Inflow supplies $Q_{\text{in}} g$; top evaporation retains solute; bottom drainage exports solute at boundary concentration. |

Water-flow-bound species require default species transport settings (`time_weight=0.5`, `advection='central'`) and use the `advection` argument passed to `set_water_flow()`. Bind or replace flow before the first step or after `reset()`. To detach, reset any `'inflow_concentration'` boundaries to standard kinds and call `column.set_water_flow(None, species=...)`.

## Known limits

- Each run uses one set of scalar soil parameters.
- Fixed-flux top boundaries keep their prescribed flux during ponding; switch to `psiTop` for a ponded surface.
- With $S_s = 0$, a fully saturated column requires a prescribed-head boundary to fix the pressure level, and a closed column can accept water only up to available pore space.
- Very dry, steep retention curves (for example `HygieneSandstone` at $\psi_0 \le -20\;\text{m}$) can exhaust the minimum step size or substep budget and raise `porousmedialab.richardsmodel.RichardsConvergenceError`.

## Reference

Celia, M. A., Bouloutas, E. T., and Zarba, R. L. (1990). A general mass-conservative numerical solution for the unsaturated flow equation. *Water Resources Research*, 26(7), 1483-1496. [doi:10.1029/WR026i007p01483](https://doi.org/10.1029/WR026i007p01483).

See also {ref}`sphx_glr_gallery_flow_plot_richards_infiltration.py` for an executed infiltration and bromide tracer example.
