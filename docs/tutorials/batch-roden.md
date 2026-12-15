# Organic Matter Degradation (Roden 2008)

This tutorial models organic matter degradation following Roden (2008)
and shows how to represent sequential terminal electron acceptor processes
in a closed `Batch` reactor.

## Overview

In anoxic sediments, organic matter is degraded through a sequence of electron
acceptors in order of decreasing energy yield:

1. **Nitrate reduction** ($\text{NO}_3^- \rightarrow \text{N}_2$)
2. **Iron reduction** ($\text{Fe(III)} \rightarrow \text{Fe(II)}$)
3. **Sulfate reduction** ($\text{SO}_4^{2-} \rightarrow \text{H}_2\text{S}$)
4. **Methanogenesis** ($\text{CO}_2 \rightarrow \text{CH}_4$)

Each pathway is inhibited when a more favorable electron acceptor is available.

## Step 1: Create the Batch Reactor

Declare time and concentration units at construction so plots and mass-balance
reports carry explicit unit labels.

```python
from porousmedialab import Batch
from porousmedialab.kinetics import inhibition, monod

# 40-day experiment with 1-day timestep
batch = Batch(tend=40, dt=1, units=dict(time="d", concentration="mol/L"))
```

## Step 2: Add Chemical Species

```python
# Organic matter (electron donor)
batch.add_species(name="POC", init_conc=12e-3)  # mol/L

# Electron acceptors
batch.add_species(name="NO3", init_conc=1.5e-3)  # Nitrate
batch.add_species(name="Fe3", init_conc=20e-3)   # Fe(III)
batch.add_species(name="SO4", init_conc=1.7e-3)  # Sulfate

# Products
batch.add_species(name="CO2", init_conc=2e-3)    # Carbon dioxide
batch.add_species(name="Fe2", init_conc=0)       # Fe(II)
batch.add_species(name="CH4", init_conc=0)       # Methane
```

## Step 3: Define Kinetic Constants

We use Michaelis-Menten kinetics with inhibition terms:

```python
# Base degradation rate
batch.constants["k1"] = 0.1  # 1/day

# Half-saturation constants (inhibition thresholds)
batch.constants["Km_NO3"] = 0.001e-3  # Very low: NO3 inhibits others strongly
batch.constants["Km_Fe3"] = 2e-3      # Moderate
batch.constants["Km_SO4"] = 0.3e-4    # Low
```

## Step 4: Declare Reactions and Stoichiometry

Use `add_reaction(name, equation, rate)` together with the `monod` and
`inhibition` string helpers from `porousmedialab.kinetics` so stoichiometry
and rate expressions stay compact and verified before the solve:

```python
inh_NO3 = inhibition("NO3", "Km_NO3")
inh_Fe3 = inhibition("Fe3", "Km_Fe3")
inh_SO4 = inhibition("SO4", "Km_SO4")

# Nitrate reduction: 5 CH2O + 4 NO3 -> 5 CO2 + ...
batch.add_reaction(
    "r_NO3",
    "POC + 4/5 NO3 -> CO2",
    "k1 * POC * " + monod("NO3", "Km_NO3"),
)

# Iron reduction: CH2O + 4 Fe(III) -> 4 Fe(II) + CO2 + ...
batch.add_reaction(
    "r_Fe3",
    "POC + 4 Fe3 -> 4 Fe2 + CO2",
    "k1 * POC * " + monod("Fe3", "Km_Fe3") + f" * {inh_NO3}",
)

# Sulfate reduction: 2 CH2O + SO4 -> 2 CO2 + ...
batch.add_reaction(
    "r_SO4",
    "POC + 1/2 SO4 -> CO2",
    "k1 * POC * " + monod("SO4", "Km_SO4") + f" * {inh_Fe3} * {inh_NO3}",
)

# Methanogenesis: 2 CH2O -> CO2 + CH4
batch.add_reaction(
    "r_CH4",
    "POC -> 1/2 CO2 + 1/2 CH4",
    f"k1 * POC * {inh_SO4} * {inh_Fe3} * {inh_NO3}",
)
```

Each rate multiplies by `Km / (Km + Acceptor)` for every more favorable
acceptor. When an acceptor concentration is high, its inhibition factor tends
toward zero, suppressing downstream pathways.

## Step 5: Run and Verify Mass Balance

```python
batch.solve(verbose=False)
assert batch.mass_balance().closes(1e-10)
```

## Step 6: Visualize Results

```python
import matplotlib.pyplot as plt

fig, ax1 = plt.subplots(figsize=(8, 5))
ax2 = ax1.twinx()

# Left axis: NO3, SO4, CH4
ax1.plot(batch.time, 1e3 * batch.NO3.concentration[0], label="NO3")
ax1.plot(batch.time, 1e3 * batch.SO4.concentration[0], label="SO4")
ax1.plot(batch.time, 1e3 * batch.CH4.concentration[0], label="CH4")
ax1.set_ylabel("NO3, SO4, CH4 [mM]")
ax1.set_ylim(0, 2.5)

# Right axis: Fe(II), CO2
ax2.plot(batch.time, 1e3 * batch.Fe2.concentration[0], "C3", label="Fe(II)")
ax2.plot(batch.time, 1e3 * batch.CO2.concentration[0], "C4", label="CO2")
ax2.set_ylabel("Fe(II), CO2 [mM]")
ax2.set_ylim(0, 25)

ax1.set_xlabel("Time [days]")
ax1.legend(loc="upper left")
ax2.legend(loc="upper right")
plt.show()
```

## Results

![Modeled and measured concentrations over 40 days](../images/batch-roden-results.png)

The lines show the model and the points show measurements from Roden (2008).
The plotting code above reproduces the model lines.

The simulation shows the characteristic sequential pattern:

1. **Days 0 to 2**: $\text{NO}_3^-$ is rapidly consumed (blue line drops to zero).
2. **Days 2 to 15**: $\text{Fe(III)}$ reduction dominates and $\text{Fe(II)}$ accumulates (red).
3. **Days 10 to 25**: $\text{SO}_4^{2-}$ (orange) drops as $\text{Fe(III)}$ is depleted.
4. **Days 20+**: Methanogenesis starts as $\text{SO}_4^{2-}$ depletes (green rises).

$\text{CO}_2$ (purple) accumulates throughout as the product of all degradation pathways.

{ref}`sphx_glr_gallery_calibration_plot_roden_calibration.py` fits `k1` to these
measurements with weighted least squares and reports its uncertainty.

## Key Takeaways

1. **Inhibition terms** create the sequential redox ladder: each pathway waits for more favorable acceptors to deplete.
2. **Michaelis-Menten kinetics** provide smooth transitions between pathways.
3. **Stoichiometric equations** via `add_reaction` keep mass balances consistent and auditable with `batch.reaction_table()` and `batch.mass_balance()`.

## Complete Code

```python
from porousmedialab import Batch
from porousmedialab.kinetics import inhibition, monod

batch = Batch(tend=40, dt=1, units=dict(time="d", concentration="mol/L"))

batch.add_species(name="POC", init_conc=12e-3)
batch.add_species(name="CO2", init_conc=2e-3)
batch.add_species(name="Fe2", init_conc=0)
batch.add_species(name="CH4", init_conc=0)
batch.add_species(name="NO3", init_conc=1.5e-3)
batch.add_species(name="Fe3", init_conc=20e-3)
batch.add_species(name="SO4", init_conc=1.7e-3)

batch.constants.update(Km_NO3=0.001e-3, Km_Fe3=2e-3, Km_SO4=0.3e-4, k1=0.1)

inh_NO3 = inhibition("NO3", "Km_NO3")
inh_Fe3 = inhibition("Fe3", "Km_Fe3")
inh_SO4 = inhibition("SO4", "Km_SO4")

batch.add_reaction("r_NO3", "POC + 4/5 NO3 -> CO2", "k1 * POC * " + monod("NO3", "Km_NO3"))
batch.add_reaction(
    "r_Fe3",
    "POC + 4 Fe3 -> 4 Fe2 + CO2",
    "k1 * POC * " + monod("Fe3", "Km_Fe3") + f" * {inh_NO3}",
)
batch.add_reaction(
    "r_SO4",
    "POC + 1/2 SO4 -> CO2",
    "k1 * POC * " + monod("SO4", "Km_SO4") + f" * {inh_Fe3} * {inh_NO3}",
)
batch.add_reaction(
    "r_CH4",
    "POC -> 1/2 CO2 + 1/2 CH4",
    f"k1 * POC * {inh_SO4} * {inh_Fe3} * {inh_NO3}",
)

batch.solve(verbose=False)
assert batch.mass_balance().closes(1e-10)
batch.plot_profiles()
```

## Reference

Roden, E. E. (2008). Microbiological Controls on Geochemical Kinetics 1:
Fundamentals and Case Study on Microbial Fe(III) Oxide Reduction.
In S. L. Brantley, J. D. Kubicki, and A. F. White (Eds.),
*Kinetics of Water-Rock Interaction* (pp. 335-415). Springer.
[doi:10.1007/978-0-387-73563-4_8](https://doi.org/10.1007/978-0-387-73563-4_8).
