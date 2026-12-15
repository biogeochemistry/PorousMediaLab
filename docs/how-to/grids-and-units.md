# Grids and Units

Build uniform or stretched 1D spatial grids with `Column` and `Column.from_grid`, inspect control volumes, declare physical units, and convert inputs consistently.

## Uniform vs. non-uniform stretched grids

Use `Column(length, dx, ...)` for uniform grids, or `Column.from_grid(x, tend, dt, **kwargs)` with explicit node depths starting at `0.0`:

```python
from porousmedialab import Column, stretched_grid

# Fine spacing (~0.05 cm) in the top 2 cm, stretching smoothly to 1.0 cm down to 30 cm
x = stretched_grid(30.0, 0.05, 1.0, 1.15, uniform_depth=2.0)
column = Column.from_grid(
    x, tend=1.0, dt=1 / 365,
    time_weight=1.0, advection="auto",
    units={"length": "cm", "time": "yr"},
)
```

- `stretched_grid(length, dx_min, dx_max, growth=1.1, uniform_depth=0.0)` keeps spacing near `dx_min` down to `uniform_depth`, then grows intervals geometrically up to `dx_max`, scaling all intervals proportionally so the last node lands exactly on `length`.
- Start with `growth <= 1.15` and check grid convergence on profiles and boundary fluxes. For refinement at the bottom or at both ends, pass your own strictly increasing 1D node array to `Column.from_grid`.
- `column.dx` is `None` on explicit grids. Read-only arrays `column.x`, `column.spacings`, and `column.control_volumes` expose the node locations, interval widths, and trapezoid control-volume weights (half an interval at each boundary node, half the sum of adjacent intervals at interior nodes).
- Even evenly spaced nodes passed through `Column.from_grid` use the explicit finite-volume operator, so results may differ at roundoff from the legacy `Column(length, dx, ...)` constructor.

Run `column.check()` to inspect the spacing range, largest adjacent stretch ratio (ratios above 2 trigger an accuracy advisory), and local Courant and Péclet numbers.

To transfer profiles from one grid to another in streaming mode, interpolate the arrays in your driver and pass the mapping to `set_state(mapping)` on the target column.

## Declaring units and converting inputs

The numerical solvers operate on the numbers you supply. Declaring `units` labels plots, `check()` summaries, `mass_balance()` reports, `to_xarray()` variables, and HDF5 root attributes, and enables automatic conversion via `model.convert()`:

```python
column = Column(
    25, 0.2, 1, 0.001,
    units=dict(length="cm", time="yr", concentration="mmol/L"),
)
diffusivity = column.convert(1e-9, "m2/s")  # 315.576 cm2/yr
flux = column.convert(1, "mmol/m2/d")       # 36.525 (mmol/L)*cm/yr
```

- With two arguments `model.convert(value, from_unit)`, the target unit is inferred from the model's declared units (diffusivity as $L^2/T$, areal flux as $C \cdot L / T$, etc.). Missing declarations raise `ValueError`.
- With three arguments `model.convert(value, from_unit, to_unit)` (or `from porousmedialab.units import convert`), any dimensionally compatible conversion is performed explicitly. Amount-based (`mol/L`) and mass-based (`mg/L`) concentrations have distinct dimensions and cannot be converted without molar mass.

| Dimension | Supported symbols |
| --- | --- |
| Length | `km`, `m`, `dm`, `cm`, `mm`, `um`, `nm` |
| Time | `s`, `min`, `h`, `hr`, `d`, `day`, `yr`, `y`, `a` |
| Amount | `mol`, `mmol`, `umol`, `nmol`, `pmol` |
| Mass | `kg`, `g`, `mg`, `ug`, `ng` |
| Volume | `L`, `l`, `mL`, `ml`, `uL`, `ul` |
| Molar concentration | `M`, `mM`, `uM`, `nM` |

### Unit expression syntax

- Symbols are case-sensitive. Use `u`, `µ`, or `μ` for the micro prefix.
- Powers follow symbols directly (`m2`, `m^2`, `cm³`, `s-1`).
- Multiply with spaces, `*`, or `·` before the first slash; each `/` divides by one term (`cm*mmol/L`, `1/s`).
- Concentration declarations accept amount/volume, mass/volume, and amount/mass (`mmol/L`, `mg/L`, `umol/g`).
- `convert()` uses the Julian year (`365.25 d`). A manual time grid using `dt = 1/365` and legacy `contour_plot(days=True)` use 365 days per year.
