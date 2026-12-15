"""
Pore-water pH and calcite dissolution in a lake sediment
========================================================

Aerobic respiration in the top millimetres of a hard-water lake sediment adds
dissolved inorganic carbon (DIC) without alkalinity, so pore-water pH drops and
calcite becomes undersaturated below the sediment-water interface (SWI).
Calcite then dissolves, adding Ca and DIC (alkalinity), which buffers the pH.
The dissolution rate depends on the carbonate ion, a pH-dependent diagnostic,
so reactions are coupled to the charge balance with ``ph_coupling='implicit'``.
Monolithic coupling (``coupling='monolithic'``) keeps the shallow pH minimum
independent of the outer time step ``dt``, whereas operator splitting shifts it
with ``dt``.

DIC is the transported total of the carbonate system; CO2, HCO3 and CO3 are
diagnostics solved from the charge balance at every node:

.. math::

   \\text{Bg} + 2\\,\\text{Ca}^{2+} + \\text{H}^+
   - \\text{OH}^- - \\text{HCO}_3^- - 2\\,\\text{CO}_3^{2-} = 0

Constants are freshwater values at 25 C (pK1 = 6.35, pK2 = 10.33, pKw = 14.0,
log Ksp = -8.48, i.e. Ksp = 3.3e-3 mmol2/L2); activity corrections are
neglected. In full mode (60 d), O2 falls below 1 % of bottom water at 0.64 cm,
the pH minimum sits at 0.43 cm, and deep pore water approaches calcite
equilibrium (Omega near 0.999 at 10 cm).

Units: depth in cm, time in days, concentration in mmol/L.
"""

# %%
# Model setup
# -----------
# Default ``non_negative_rates=True`` wraps each rate expression in a
# non-negative clamp, so ``k_diss * CaCO3 * (1 - Ca2 * CO3 / Ksp)`` drives
# calcite dissolution only (no precipitation when Omega > 1).
import os

import matplotlib.pyplot as plt
import numpy as np

from porousmedialab import (
    Column,
    Fixed,
    NoFlux,
    Recorder,
    TotalFlux,
    plot,
    stretched_grid,
)
from porousmedialab.kinetics import monod

QUICK = os.environ.get("PML_EXAMPLE_MODE") == "quick"
# sphinx_gallery_thumbnail_number = 2

x = stretched_grid(10.0, 0.05, 0.5, 1.1, uniform_depth=0.5)
dt = 2.0
tend = 20.0 if QUICK else 60.0

col = Column.from_grid(
    x,
    tend=tend,
    dt=dt,
    w=5.5e-4,
    porosity=0.8,
    streaming=True,
    coupling="monolithic",
    ode_method="batched_stiff",
    ph_coupling="implicit",
    reaction_backend="numpy",
    rtol=1e-6,
    atol=1e-10,
    units=dict(length="cm", time="d", concentration="mmol/L"),
)
col.add_species(
    "O2",
    D=1.0,
    init_conc=0.3 * np.exp(-x / 0.3),
    phase="aqueous",
    top=Fixed(0.3),
    bottom=NoFlux(),
)
col.add_species(
    "DIC", D=0.8, init_conc=2.0, phase="aqueous", top=Fixed(2.0),
    bottom=NoFlux(),
)
col.add_species(
    "Ca2", D=0.6, init_conc=1.0, phase="aqueous", top=Fixed(1.0),
    bottom=NoFlux(),
)
col.add_species(
    "Bg", D=0.8, init_conc=0.0, phase="aqueous", top=Fixed(0.0),
    bottom=NoFlux(),
)
col.add_species(
    "OM",
    D=0.02,
    init_conc=300.0 * np.exp(-x / 0.6) + 20.0,
    phase="solid",
    top=TotalFlux(1.2),
    bottom=NoFlux(),
)
col.add_species(
    "CaCO3",
    D=0.02,
    init_conc=2000.0,
    phase="solid",
    top=TotalFlux(0.0),
    bottom=NoFlux(),
)

col.add_acid(["CO2", "HCO3", "CO3"], [6.35, 10.33], total="DIC")
col.add_ion("Ca2", charge=2, read_only=True)
col.add_background_charge("Bg")
col.add_water_diagnostics()
col.set_acid_base_constants(pKw=14.0, conc_to_molar=1e-3)

# Background charge (alkalinity not carried by Ca or DIC) that gives pH 7.8.
bg = col.background_charge_for_ph(7.8)
col.set_state({**col.profiles, "Bg": bg})
col.set_boundary("Bg", top=Fixed(float(bg[0])))

col.constants.update(k_ox=0.05, Km_O2=0.008, k_diss=1e-3, Ksp=3.3e-3)
col.add_reaction(
    "respiration",
    "OM + O2 -> DIC",
    "k_ox * OM * " + monod("O2", "Km_O2"),
    per="solid",
)
col.add_reaction(
    "calcite_dissolution",
    "CaCO3 -> Ca2 + DIC",
    "k_diss * CaCO3 * (1 - Ca2 * CO3 / Ksp)",
    per="solid",
)
print(col.check())

# %%
# Run and record
# --------------
rec = Recorder(col)
for _ in range(int(round(tend / dt))):
    rec.append(col.step(dt))
print(col.mass_balance())

# %%
# Carbonate speciation and pH
# ---------------------------
# Diagnostic profiles start at the first step (``t = dt``), because ``t = 0``
# precedes the first charge-balance solve in streaming mode.
fig, axes = plot.panel(
    rec,
    ["pH", "DIC", "CO2", "HCO3", "CO3", "O2"],
    kind="profiles",
    times=[dt, tend / 2, tend],
)
for ax in axes:
    ax.set_ylim(3.0, 0.0)

# %%
# pH through time
# ---------------
fig, ax = plt.subplots(constrained_layout=True)
plot.time_depth(rec, "pH", ax=ax, cmap="RdBu")
ax.set_ylim(3.0, 0.0)

# %%
# Calcite saturation at the end of the run
# ----------------------------------------
omega = (
    rec.concentration("Ca2")[:, -1] * rec.concentration("CO3")[:, -1] / 3.3e-3
)
fig, ax = plt.subplots(constrained_layout=True)
ax.semilogx(omega, x)
ax.axvline(1.0, color="0.5", linestyle="--")
ax.set_xlabel("Calcite saturation state, Omega")
ax.set_ylabel("Depth, cm")
ax.yaxis.set_inverted(True)

# %%
# Checks
# ------
assert col.mass_balance().closes(1e-10)
conc = rec.concentration
dic_parts = conc("CO2") + conc("HCO3") + conc("CO3")
spec_err = float(
    np.max(np.abs(dic_parts - conc("DIC"))[:, 1:] / conc("DIC")[:, 1:])
)
charge = (
    conc("Bg")
    + 2 * conc("Ca2")
    + conc("H")
    - conc("OH")
    - conc("HCO3")
    - 2 * conc("CO3")
)
scale = (
    conc("Bg") ** 2
    + (2 * conc("Ca2")) ** 2
    + conc("HCO3") ** 2
    + (2 * conc("CO3")) ** 2
)
charge_err = float(np.max(np.abs(charge[:, 1:]) / np.sqrt(scale[:, 1:])))
ph = conc("pH")
o2 = conc("O2")[:, -1]
o2_pen = float(x[np.argmax(o2 < 0.01 * o2[0])])
ph_min_depth = float(x[np.argmin(ph[:, -1])])
print(f"speciation closure={spec_err:.2e}, charge closure={charge_err:.2e}")
print(
    f"pH range=[{float(ph[:, -1].min()):.3f}, {float(ph[:, -1].max()):.3f}], "
    f"omega range=[{float(omega.min()):.3f}, {float(omega.max()):.3f}]"
)
print(
    f"O2 penetration={o2_pen:.2f} cm, pH min at {ph_min_depth:.2f} cm, "
    f"omega deep={float(omega[-1]):.3f}"
)
assert spec_err < 1e-10
assert charge_err < 1e-8
assert ph[:, -1].min() < 7.8 - 0.2  # respiration acidifies the pore water
assert omega.min() < 1.0 < omega.max()  # undersaturated below SWI, super at it
