# Sediment Diagenesis Model

This tutorial builds an early diagenesis model simulating biogeochemical
processes in marine sediments, including two-pool organic matter degradation,
secondary redox reoxidation, and mineral precipitation/dissolution.

## Overview

Marine sediment diagenesis combines:

- **Primary reactions**: Organic matter degradation via sequential electron acceptors
- **Secondary reactions**: Reoxidation of reduced species and carbonate/sulfide mineral kinetics
- **Transport**: Molecular diffusion, burial advection, and solid-phase bioturbation

All concentrations in this tutorial are in `mmol/L` of their respective carrier
phase (pore water for aqueous species, solid volume for solid species), depth is
in `cm`, and time is in `yr`.

## Step 1: Set Up the Column

```python
from porousmedialab import Column, Fixed, TotalFlux
from porousmedialab.kinetics import inhibition, monod

# Domain parameters (cm, yr, mmol/L)
w = 0.2       # Burial rate (cm/yr)
t = 1.0       # Simulation time (yr)
dx = 0.2      # Grid spacing (cm)
L = 25.0      # Sediment depth (cm)
phi = 0.9     # Porosity (-)
dt = 1e-3     # Timestep (yr)

sediment = Column(
    L, dx, t, dt, w, porosity=phi,
    units=dict(length="cm", time="yr", concentration="mmol/L"),
)
```

## Step 2: Add Dissolved Species

Dissolved species use porosity $\phi$ (`phase="aqueous"`, the default when
`porosity` is supplied). Top concentrations are fixed with `Fixed(...)`, and
the default bottom boundary (`NoFlux()`) sets zero diffusive flux while
allowing burial to carry solutes out.

```python
sediment.add_species("O2", D=368, init_conc=0, top=Fixed(0.231))
sediment.add_species("NO3", D=359, init_conc=0, top=Fixed(1.5e-3))
sediment.add_species("Mn2", D=220, init_conc=2e-3, top=Fixed(2e-3))
sediment.add_species("Fe2", D=127, init_conc=0, top=Fixed(0))
sediment.add_species("SO4", D=189, init_conc=15, top=Fixed(28))
sediment.add_species("NH4", D=363, init_conc=22e-3, top=Fixed(22e-3))
sediment.add_species("CH4", D=220, init_conc=0, top=Fixed(0))
sediment.add_species("TIC", D=220, init_conc=0, top=Fixed(0))
sediment.add_species("TRS", D=284, init_conc=0, top=Fixed(0))
```

## Step 3: Add Solid Species

Solid species use solid volume fraction $1 - \phi$ (`phase="solid"`) and mix
through bioturbation ($D = 20\;\text{cm}^2\,\text{yr}^{-1}$). The Danckwerts
top boundary (`TotalFlux(...)`) prescribes total deposition flux per bulk
sediment area (in $\text{mmol}\,\text{L}^{-1}\,\text{cm}\,\text{yr}^{-1}$),
with `TotalFlux(0)` closing the top boundary. Adsorption is omitted in this
tutorial, so `adsFe`, `adsMn`, and `adsNH4` stay at numerical zero.

```python
sediment.add_species("OM1", D=20, init_conc=15, phase="solid", top=TotalFlux(180))
sediment.add_species("OM2", D=20, init_conc=5, phase="solid", top=TotalFlux(40))
sediment.add_species("MnO2", D=20, init_conc=0, phase="solid", top=TotalFlux(40))
sediment.add_species("FeOH3", D=20, init_conc=0, phase="solid", top=TotalFlux(75))
sediment.add_species("MnCO3", D=20, init_conc=0, phase="solid", top=TotalFlux(0))
sediment.add_species("FeCO3", D=20, init_conc=0, phase="solid", top=TotalFlux(0))
sediment.add_species("adsFe", D=20, init_conc=0, phase="solid", top=TotalFlux(0))
sediment.add_species("adsMn", D=20, init_conc=0, phase="solid", top=TotalFlux(0))
sediment.add_species("adsNH4", D=20, init_conc=0, phase="solid", top=TotalFlux(0))
sediment.add_species("FeS", D=20, init_conc=0, phase="solid", top=TotalFlux(0))
```

## Step 4: Define Constants

Set the C:N ratios (`x1`, `y1`, `x2`, `y2`), decay rates, half-saturation
constants, secondary reaction rates, and mineral solubility products:

```python
sediment.constants.update(
    x1=112, y1=16, x2=200, y2=20,
    k_OM1=1.0, k_OM2=0.1,
    H=10**(-7.5 + 3),
    Km_O2=20e-3, Km_NO3=5e-3, Km_SO4=1.6, Km_MnO2=16, Km_FeOH3=100,
    xMn=1, xFe=1,
    k7=5e6 * 1e-3, k8=1.4e5 * 1e-3, k9=5e7 * 1e-3, k10=3e6 * 1e-3,
    k11=5e6 * 1e-3, k12=1.6e5 * 1e-3, k13=2e4 * 1e-3, k14=8e3 * 1e-3,
    k15=3e5 * 1e-3, k16=1e10 * 1e-3, k17=1e4 * 1e-3,
    k21=1e-4 * 1e3, k21m=2.5e-1,
    k22=4.5e-4 * 1e3, k22m=2.5e-1,
    k23=1.5e-5 * 1e3, k23m=1e-3,
    K_MnCO3=10**(-8.5 + 6), K_FeCO3=10**(-8.4 + 6), K_FeS=10**(-2.2 + 3),
)
```

```{note}
**Automatic solid/aqueous phase scaling:** Declaring reactions with
`per="solid"` or `per="aqueous"` lets PorousMediaLab apply the exact local
phase-volume ratio $(1 - \phi)/\phi$ automatically at every depth node,
conserving bulk mass across solid and aqueous phases. Earlier versions of this
tutorial used a manual constant `F = 0.6` from Wang and Van Cappellen (1996,
*Geochimica et Cosmochimica Acta* 60:2993-3014, Table 3), where
$F = \rho (1 - \phi)/\phi$ converts per-gram dry sediment rates to pore-water
rates. Because solid species declared in PorousMediaLab without `density=` are
expressed per volume of solids, the consistent conversion at $\phi = 0.9$ is
$(1 - \phi)/\phi = 0.111$. Using `per="solid"` and `per="aqueous"` applies the
exact phase factor automatically and stays consistent with any depth-varying
porosity profile (if quoting per-gram literature rates, pass `density=` on the
solid species and set `per=` to a solid species name).
```

## Step 5: Declare Primary Degradation Reactions (`per="solid"`)

Both organic matter pools (`OM1` and `OM2`) are expressed per unit solid volume,
so their degradation reactions use `per="solid"`. Denitrification and sulfide
oxidation by metal oxides produce $\text{N}_2$ and elemental sulfur, which are
not tracked explicitly.

```python
inh_O2 = inhibition("O2", "Km_O2")
inh_NO3 = inhibition("NO3", "Km_NO3")
inh_MnO2 = inhibition("MnO2", "Km_MnO2")
inh_FeOH3 = inhibition("FeOH3", "Km_FeOH3")
inh_SO4 = inhibition("SO4", "Km_SO4")

for tag, om, k, x, y in [
    ("a", "OM1", "k_OM1", "x1", "y1"),
    ("b", "OM2", "k_OM2", "x2", "y2"),
]:
    sediment.add_reaction(
        f"R1{tag}",
        f"{om} + (({x} + 2 * {y}) / {x}) O2 -> ({y} / {x}) NO3 + TIC",
        f"{k} * {om} * " + monod("O2", "Km_O2"),
        per="solid",
    )
    sediment.add_reaction(
        f"R2{tag}",
        f"{om} + ((4 * {x} + 3 * {y}) / (5 * {x})) NO3 -> TIC",
        f"{k} * {om} * " + monod("NO3", "Km_NO3") + f" * {inh_O2}",
        per="solid",
    )
    sediment.add_reaction(
        f"R3{tag}",
        f"{om} + 2 MnO2 -> 2 Mn2 + ({y} / {x}) NH4 + TIC",
        f"{k} * {om} * " + monod("MnO2", "Km_MnO2") + f" * {inh_NO3} * {inh_O2}",
        per="solid",
    )
    sediment.add_reaction(
        f"R4{tag}",
        f"{om} + 4 FeOH3 -> 4 Fe2 + ({y} / {x}) NH4 + TIC",
        f"{k} * {om} * " + monod("FeOH3", "Km_FeOH3") + f" * {inh_MnO2} * {inh_NO3} * {inh_O2}",
        per="solid",
    )
    sediment.add_reaction(
        f"R5{tag}",
        f"{om} + 1/2 SO4 -> 1/2 TRS + ({y} / {x}) NH4 + TIC",
        f"{k} * {om} * " + monod("SO4", "Km_SO4") + f" * {inh_FeOH3} * {inh_MnO2} * {inh_NO3} * {inh_O2}",
        per="solid",
    )
    sediment.add_reaction(
        f"R6{tag}",
        f"{om} -> 1/2 CH4 + ({y} / {x}) NH4 + 1/2 TIC",
        f"{k} * {om} * {inh_SO4} * {inh_FeOH3} * {inh_MnO2} * {inh_NO3} * {inh_O2}",
        per="solid",
    )
```

## Step 6: Declare Secondary and Mineral Reactions

Each secondary reaction specifies whether its rate constant is defined per
unit solid volume (`per="solid"`) or per unit pore-water volume
(`per="aqueous"`):

```python
# Secondary redox reoxidation
sediment.add_reaction("R7", "adsMn + 1/2 O2 -> MnO2", "k7 * O2 * adsMn", per="solid")
sediment.add_reaction("R8", "Fe2 + 1/4 O2 -> FeOH3", "k8 * O2 * Fe2", per="aqueous")
sediment.add_reaction("R9", "adsFe + 1/4 O2 -> FeOH3", "k9 * O2 * adsFe", per="solid")
sediment.add_reaction("R10", "MnO2 + 2 Fe2 -> Mn2 + 2 FeOH3", "k10 * MnO2 * Fe2", per="solid")
sediment.add_reaction("R11", "NH4 + 2 O2 -> NO3", "k11 * NH4 * O2", per="aqueous")
sediment.add_reaction("R12", "TRS + 2 O2 -> SO4", "k12 * TRS * O2", per="aqueous")
sediment.add_reaction("R13", "MnO2 + TRS -> Mn2", "k13 * TRS * MnO2", per="solid")
sediment.add_reaction("R14", "2 FeOH3 + TRS -> 2 Fe2", "k14 * TRS * FeOH3", per="solid")
sediment.add_reaction("R15", "FeS + 2 O2 -> Fe2 + SO4", "k15 * FeS * O2", per="solid")
sediment.add_reaction("R16", "CH4 + 2 O2 -> TIC", "k16 * CH4 * O2", per="aqueous")
sediment.add_reaction("R17", "CH4 + SO4 -> TIC + TRS", "k17 * CH4 * SO4", per="aqueous")

# Mineral precipitation and dissolution (MnCO3, FeCO3, FeS)
sediment.add_reaction(
    "R21", "(xMn) Mn2 + TIC -> (xMn) MnCO3",
    "k21 * (Mn2 * TIC / xMn / K_MnCO3 - 1)", per="solid",
)
sediment.add_reaction(
    "R21m", "(xMn) MnCO3 -> (xMn) Mn2 + TIC",
    "k21m * MnCO3 * (1 - Mn2 * TIC / xMn / K_MnCO3)", per="solid",
)
sediment.add_reaction(
    "R22", "(xFe) Fe2 + TIC -> (xFe) FeCO3",
    "k22 * (Fe2 * TIC / xFe / K_FeCO3 - 1)", per="solid",
)
sediment.add_reaction(
    "R22m", "(xFe) FeCO3 -> (xFe) Fe2 + TIC",
    "k22m * FeCO3 * (1 - Fe2 * TIC / xFe / K_FeCO3)", per="solid",
)
sediment.add_reaction(
    "R23", "Fe2 + TRS -> FeS",
    "k23 * (Fe2 * TRS / H / K_FeS - 1)", per="solid",
)
sediment.add_reaction(
    "R23m", "FeS -> Fe2 + TRS",
    "k23m * FeS * (1 - Fe2 * TRS / H / K_FeS)", per="solid",
)
```

Inspect the complete stoichiometric summary before running with
`print(sediment.reaction_table())`.

## Step 7: Run, Check Balance, and Visualize

Solve the model, verify both per-species discrete mass conservation and
cross-phase depth-integrated carbon conservation across all reaction terms,
and plot depth-time contours. Reconstruct reaction rates from the stored
profiles before plotting rate contours.

```python
sediment.solve(verbose=False)
mb = sediment.mass_balance()
assert mb.closes(1e-10)

# Depth-integrated carbon balance across solid and aqueous reaction terms
c_species = ("OM1", "OM2", "TIC", "CH4", "MnCO3", "FeCO3")
c_rxn_net = sum(mb[s].reaction for s in c_species)
om_consumed = -(mb["OM1"].reaction + mb["OM2"].reaction)
assert abs(c_rxn_net) < 1e-12 * om_consumed

for species in ("CH4", "Fe2", "FeCO3"):
    sediment.contour_plot(species)

sediment.reconstruct_rates()
sediment.plot_contourplots_of_rates()
```

## Results

With the phase-consistent `per="solid"` and `per="aqueous"` formulation above
($(1 - \phi)/\phi = 0.111$ at $\phi = 0.9$), the one-year simulation closes
depth-integrated carbon reaction balance to round-off and produces the
following profiles at $t = 1\;\text{yr}$:

- Dissolved oxygen ($\text{O}_2$) drops below 1% of its bottom-water concentration at 2.4 cm.
- Dissolved $\text{Fe(II)}$ (`Fe2`) peaks at 5.4 cm (`0.44 mmol/L`).
- Dissolved methane ($\text{CH}_4$) peaks at 5.6 cm (`6.4e-4 mmol/L`) and extends into deeper sediment.
- Solid iron carbonate ($\text{FeCO}_3$) peaks at 6.8 cm and accumulates below the oxic zone.

```{note}
The static reference figures below still come from the legacy `F = 0.6`
benchmark run (where solid-phase rates were scaled 5.4x larger, placing the
`Fe2`, `CH4`, and `FeCO3` peaks shallower at 2.4, 4.0, and 3.2 cm). They will
be replaced with freshly rendered figures from the `per="solid"` run when
this tutorial is ported to the example gallery.
```

![CH4 concentration, depth vs time (legacy F = 0.6 reference)](../images/sediment-column-01.png)

![Fe2 concentration, depth vs time (legacy F = 0.6 reference)](../images/sediment-column-02.png)

![FeCO3 concentration, depth vs time (legacy F = 0.6 reference)](../images/sediment-column-03.png)

## Tips for Diagenesis Models

1. **Start simple.** Add reaction pathways gradually and check `sediment.reaction_table()`.
2. **Check mass balance.** Call `sediment.mass_balance()` to verify exact discrete closure over boundary fluxes, reactions, and clamps.
3. **Verify zonation.** Use the oxygen profile to check oxygen penetration and compare sulfate and methane profiles to locate the sulfate-methane transition zone.
4. **Refine near the interface.** Use `stretched_grid()` with `Column.from_grid()` to resolve millimeter-scale oxic zones without inflating total node count.
5. **Check for steady state.** Compare profiles at different times before treating the final profiles as steady.
