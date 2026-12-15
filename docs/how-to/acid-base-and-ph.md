# Acid-Base Speciation, Implicit pH, and Henry Partitioning

Configure equilibrium gas-liquid or linear sorption partitioning, classical or transported-total acid-base speciation, temperature-dependent $\text{p}K_a$ / $\text{p}K_w$ profiles, and implicit pH coupling inside stiff solvers.

## Henry and linear sorption partitioning

Register an aqueous species and a gas (or mass-basis solid) partner, then call `add_partition_equilibrium(aq, gas, Hcc)` (alias `henry_equilibrium`):

```python
batch.add_species(name="CO2_aq", init_conc=0.001)
batch.add_species(name="CO2_gas", init_conc=0.0)

# Dimensionless Henry ratio Hcc = C_aq / C_gas (equal volumes by default)
batch.add_partition_equilibrium(aq="CO2_aq", gas="CO2_gas", Hcc=0.83)

# Headspace volume equal to 25% of water volume
# batch.add_partition_equilibrium(aq="CO2_aq", gas="CO2_gas", Hcc=0.83, gas_water_ratio=0.25)
```

In a `Column`, partitioning conserves $\kappa_{\text{aq}} C_{\text{aq}} + \kappa_{\text{gas}} C_{\text{gas}}$ using each species' carrier capacity. A mass-basis solid (`phase='solid'`, `density=...`) can serve as the partner for linear sorption $C_{\text{solid}} = K_d C_{\text{aq}}$ by passing `Hcc = 1 / Kd`.

## Classical acid-base equilibrium

When individual protonation states are registered as separate species:

```python
batch.add_species(name="H2CO3", init_conc=0.001)
batch.add_species(name="HCO3", init_conc=0.01)
batch.add_species(name="CO3", init_conc=0.0001)

batch.add_acid(
    species=["H2CO3", "HCO3", "CO3"],
    pKa=[6.35, 10.33],
    charge=0,  # Charge of fully protonated form
)

batch.add_species(name="Na", init_conc=0.1)
batch.add_ion(name="Na", charge=1)

if not batch.streaming:
    batch.create_acid_base_system()
```

After `create_acid_base_system()`, a `pH` species is created and tracked automatically. In streaming mode, the first `step()` initializes `pH` when acid-base components are configured.

## Acid-base on transported totals

For 1D reactive transport (and for implicit pH coupling), register the total dissolved component (such as `DIC`) as a transported species and expose its protonation states as diagnostics:

```python
from porousmedialab import Batch

batch = Batch(tend=1.0, dt=0.01)
batch.add_species("DIC", init_conc=2.0)
batch.add_species("Bg", init_conc=0.0)
batch.add_acid(["CO2", "HCO3", "CO3"], [6.35, 10.33], total="DIC")
batch.add_background_charge("Bg")
batch.add_water_diagnostics()
batch.set_acid_base_constants(pKw=14.0, conc_to_molar=1e-3)
batch.Bg.concentration[:, 0] = batch.background_charge_for_ph(7.5)

batch.constants["k"] = 1.0
batch.rates["degassing"] = "k * CO2"
batch.dcdt["DIC"] = "-degassing"
batch.solve(verbose=False)
bicarbonate = batch.HCO3.concentration
```

- `conc_to_molar=1e-3` converts concentrations in `mmol/L` to `mol/L` for the charge-balance root find.
- `Bg` is a signed tracer (`negative_policy='allow'`, charge `+1`, zero reaction term) that closes electroneutrality.
- Diagnostic histories (`CO2`, `HCO3`, `CO3`, `H`, `OH`) live in `model.diagnostics` and via attribute access (`batch.HCO3.concentration`), and carry `alpha` fractions.
- In a `Column`, `inventory('DIC')` and `boundary_flux('DIC')` track the transported total; diagnostics have no separate inventory or boundary budget.

### Depth- and temperature-dependent constants in a column

```python
import numpy as np
from porousmedialab import Column

column = Column(length=1.0, dx=0.02, tend=1.0, dt=0.01)
column.add_species(1, "DIC", 1, 2.0, 2.0, "dirichlet", 0, "flux")
column.add_species(1, "Ca2", 1, 1.0, 1.0, "dirichlet", 0, "flux")
column.add_species(1, "Bg", 1, 0.0, 0.0, "flux", 0, "flux")

t = 273.15 + np.linspace(0, 30, column.N)
pkw = 4470.99 / t - 6.0875 + 0.01706 * t
pk1 = (356.3094 + 0.06091964 * t - 21834.37 / t
       - 126.8339 * np.log10(t) + 1684915 / t**2)
pk2 = (107.8871 + 0.03252849 * t - 5151.79 / t
       - 38.92561 * np.log10(t) + 563713.9 / t**2)
column.add_acid(["CO2", "HCO3", "CO3"], np.column_stack((pk1, pk2)), total="DIC")
column.add_ion("Ca2", charge=2, read_only=True)
column.add_background_charge("Bg")
column.set_acid_base_constants(pKw=pkw, conc_to_molar=1e-3)
column.change_concentration_profile("Bg", 0, column.background_charge_for_ph(7.5))
```

Per-node `pKa` arrays have shape `(N, num_dissociations)`, and `pKw` is a scalar or `(N,)` array. Update them between steps with `set_acid_base_constants(pKa={'DIC': ...}, pKw=...)` or `set_constants(...)` without erasing stored history.

## Implicit pH coupling

Pass `ph_coupling='implicit'` with `ode_method='batched_stiff'` on a `Batch`, `Column`, or `Column.from_grid()` when pH-dependent reactions turn over enough protons in one step to change the buffer appreciably. The NumPy and compiled engines solve charge balance at every reaction evaluation and differentiate analytically through that equilibrium. Each evaluation costs more than the default `ph_coupling='operator_split'`, which holds pH and speciation fixed during each reaction stage.

Requirements and behavior:

- Requires at least one charged component: a total-form acid (`total=`) or read-only ion (`read_only=True`, including a background charge tracer).
- Use only non-redistributing acid-base components and keep the net reaction term for `pH` zero.
- Rate expressions can read `pH`, registered water diagnostics (`H`, `OH`), and generated speciated concentrations (`CO2`, `HCO3`, `CO3`, etc.).
- Temperature-dependent `pKa` and `pKw` can still be updated between steps with `set_constants()`.
- In operator-split runs (`coupling='operator_split'`), implicit pH coupling operates within the reaction stage: transport and reactions still advance in separate stages, so the outer step size and diffusivity refresh schedule can affect the position of a shallow mineral front. For simultaneous transport, reactions, and implicit pH in 1D columns, combine `ph_coupling='implicit'` with `coupling='monolithic'` (see {doc}`monolithic-and-reservoir`).
- In the Storefjorden sediment benchmark, implicit coupling removed the daily pH oscillation, while siderite precipitation with limited iron buffering could still produce a shallow high-pH plateau; acceptance checks verify both cycle suppression and conservation.

See also {ref}`sphx_glr_gallery_column_plot_carbonate_ph_implicit.py` for an executed monolithic implicit-pH sediment column with calcite dissolution.
