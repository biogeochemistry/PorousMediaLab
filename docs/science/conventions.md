# Coordinate, Phase, and Flux Sign Conventions

This page is the single canonical reference for all coordinate directions, carrier capacities, and flux sign conventions across PorousMediaLab.

## Spatial coordinates and velocity

| Model | Coordinate | Positive direction | Velocity / Darcy flux |
| --- | --- | --- | --- |
| `Column` / `Column.from_grid` | Depth `x` ($0$ at top/SWI, $L$ at bottom) | **Downward** | `w > 0` is **downward** (burial / infiltration) |
| `RichardsModel` | Elevation `z` (`z[0]` at bottom, `z[-1]` at top) | **Upward** | `q > 0` is **upward** (`qTop < 0` is infiltration) |
| `ColumnWaterFlow` (`model.to_column(col)`) | Depth `x` (matching `Column`) | **Downward** | `q > 0` is **downward** (`q[0] > 0` is infiltration) |

## Flux sign convention (inputs vs. outputs)

```{important}
**Boundary condition inputs** are positive **INTO** the column at both ends.
**Reported fluxes and ledgers** (`StepReport`, `MassBalance`, `boundary_flux()`, `nonlocal_exchange()`, `estimate_flux_at_top()`, `estimate_flux_at_bottom()`) are positive **OUT OF** the column at both ends.
```

| Quantity | Where it appears | Sign convention | Top ($x = 0$) meaning of positive value | Bottom ($x = L$) meaning of positive value |
| --- | --- | --- | --- | --- |
| `Flux(g)` | `add_species`, `set_boundary` | **Inward positive** | Downward diffusive flux into column: $-\kappa D \frac{\partial C}{\partial x} = g$ | Upward diffusive flux into column: $+\kappa D \frac{\partial C}{\partial x} = g$ |
| `TotalFlux(g)` | `add_species`, `set_boundary` | **Inward positive** | Downward total flux (deposition / feed) into column: $-\kappa D \frac{\partial C}{\partial x} + \kappa w C = g$ | Upward total flux into column: $+\kappa D \frac{\partial C}{\partial x} - \kappa w C = g$ |
| `top_flux`, `bottom_flux` | `StepReport`, `MassBalance`, `boundary_flux()` | **Outward positive** | Efflux from sediment into overlying water (uptake by sediment is **negative**) | Loss downward out of column base |
| `top_advective`, `bottom_advective` | `StepReport`, `boundary_flux()` | **Outward positive** | Advective loss out of top | Advective burial out of bottom |
| `nonlocal_` | `StepReport`, `MassBalance`, `nonlocal_exchange()` | **Outward positive** | Pore-water solute leaving sediment to overlying bath | *(integrated over all nodes)* |
| `estimate_flux_at_top()`, `estimate_flux_at_bottom()` | `Column` methods | **Outward positive** | $-J(0)$ upward out of top | $+J(L)$ downward out of bottom |
| `Reservoir(..., source=S)` | `add_species`, `set_boundary` | **Into reservoir positive** | External supply to overlying water box | *(top boundary only)* |

To compute benthic uptake (flux **into** the sediment across the sediment-water interface) from a `StepReport`:

```python
swi_uptake_amount = -report.top_flux["O2"]               # areal amount into sediment
swi_uptake_rate = -report.top_flux["O2"] / report.dt     # areal rate into sediment
total_uptake_rate = -(report.top_flux["O2"] + report.nonlocal_["O2"]) / report.dt
```

## Discrete mass-balance identities

With outward-positive `top_flux`, `bottom_flux`, and `nonlocal_`, and positive `clamp_amounts` when negative values are lifted upward:

1. **Sediment column (`StepReport` and `MassBalance`):**

   $$\Delta I_{\text{sed}} = -\text{top\_flux} - \text{bottom\_flux} - \text{nonlocal\_} + \text{reaction\_amounts} + \text{clamp\_amounts} + \text{henry\_amounts} + \text{acid\_base\_amounts}$$

2. **Overlying `Reservoir` (`coupling='monolithic'`):**

   $$\text{reservoir\_delta} = \text{top\_flux} + \text{nonlocal\_} + S\,\Delta t$$

3. **Combined sediment + reservoir:**

   $$\Delta I_{\text{sed}} + \text{reservoir\_delta} = S\,\Delta t - \text{bottom\_flux} + \text{reaction\_amounts} + \text{clamp\_amounts}$$

`MassBalance` always reports the sediment domain so its closure identity is identical whether or not a `Reservoir` is attached.

## Carrier capacities and areal units

| Species type | Concentration unit $C$ | Carrier capacity $\kappa$ | Areal inventory $\int \kappa C\,\mathrm{d}x$ | Areal flux unit |
| --- | --- | --- | --- | --- |
| Aqueous (`phase='aqueous'`) | Per pore-water volume | $\phi$ | $C \cdot L$ | $C \cdot L / T$ |
| Volume-based solid (`phase='solid'`, `density=None`) | Per solid volume | $1 - \phi$ | $C \cdot L$ | $C \cdot L / T$ |
| Mass-based solid (`phase='solid'`, `density=` $\rho$) | Per solid mass | $(1 - \phi)\rho$ | $\kappa C \cdot L$ (amount per bulk area) | $\kappa C \cdot L / T$ |
| `ColumnWaterFlow`-bound solute | Per pore-water volume | $S$ (total storage) | $C \cdot L$ | $C \cdot L / T$ |

For reactions declared with `add_reaction(..., per=...)` or `add_rate(..., per=...)`, PorousMediaLab converts between carrier capacities automatically using $\kappa_{\text{rate}} / \kappa_{\text{target}}$ (for solid-to-aqueous volume basis, $F = (1 - \phi) / \phi$).

## Legacy plotting depth axis

Legacy `Column` plotting methods (`contour_plot`, `plot_profile`, etc.) plot depth as negative `-column.x` on the y-axis for historical compatibility. New custom Matplotlib plots should plot positive `column.x` and call `ax.invert_yaxis()`.
