"""
Sediment under a finite bottom-water reservoir
==============================================

A 15 cm marine sediment column exchanges O2, NO3 and SO4 with a finite,
well-mixed bottom-water box (60 cm of water above the sediment, as in a closed
benthic chamber). Organic matter rains onto the sediment and is respired
through the redox sequence O2, NO3, SO4 in a low-reactivity, deep-sea-like
setting where O2 penetrates about 5 cm by day 90 (1 % of bottom water at
5.1 cm).

The monolithic solver integrates transport, reactions and the overlying
reservoir simultaneously in each step. With inward-to-sediment flux
:math:`J_{\\text{top}}`, nonlocal flux :math:`J_{\\text{irr}}`, reservoir
height :math:`H`, and external source :math:`S`, the reservoir obeys

.. math::

   H \\frac{\\mathrm{d}C_{\\text{top}}}{\\mathrm{d}t}
   = -J_{\\text{top}} - J_{\\text{irr}} + S

and the discrete combined sediment-plus-reservoir balance closes every step:

.. math::

   \\Delta I_{\\text{sed}} + \\text{reservoir\\_delta}
   = S\\,\\Delta t - \\text{bottom\\_flux} + \\text{reaction} + \\text{clamp}

A :class:`~porousmedialab.Recorder` captures the per-step ledgers required by
the budget and closure plots.

Units: depth in cm, time in days, concentration in mmol/L of pore water
(solid OM in mmol/L of solids).
"""

# %%
# Model setup
# -----------
# The grid is refined near the sediment-water interface (SWI), where the
# initial O2 and NO3 gradients are steepest.
import os

import matplotlib.pyplot as plt
import numpy as np

from porousmedialab import (
    Column,
    NoFlux,
    Recorder,
    Reservoir,
    TotalFlux,
    plot,
    stretched_grid,
)
from porousmedialab.kinetics import inhibition, monod

QUICK = os.environ.get("PML_EXAMPLE_MODE") == "quick"
# sphinx_gallery_thumbnail_number = 1

# Contract with docs/scripts/readme_figures.py: the module-level names ``col``
# and ``rec`` and this full-mode model are the single source of the README hero
# figures. Changing this model requires regenerating the hero PNGs.
x = stretched_grid(15.0, 0.08, 0.9, 1.12, uniform_depth=0.8)
dt = 2.0
tend = 30.0 if QUICK else 90.0

col = Column.from_grid(
    x,
    tend=tend,
    dt=dt,
    w=5.5e-4,
    porosity=lambda z: 0.75 + 0.15 * np.exp(-0.25 * z),
    streaming=True,
    ode_method="batched_stiff",
    coupling="monolithic",
    reaction_backend="numpy",
    rtol=1e-5,
    atol=1e-9,
    units=dict(length="cm", time="d", concentration="mmol/L"),
)
col.add_species(
    "O2",
    D=1.01,
    init_conc=0.28 * np.exp(-x / 1.5),
    phase="aqueous",
    top=Reservoir(height=60.0, conc=0.28, source=0.0),
    bottom=NoFlux(),
)
col.add_species(
    "NO3",
    D=0.96,
    init_conc=0.12 * np.exp(-x / 3.0),
    phase="aqueous",
    top=Reservoir(height=60.0, conc=0.12, source=0.0),
    bottom=NoFlux(),
)
col.add_species(
    "SO4",
    D=0.52,
    init_conc=1.20 + 0.30 * np.exp(-x / 5.0),
    phase="aqueous",
    top=Reservoir(height=60.0, conc=1.50, source=0.0),
    bottom=NoFlux(),
)
col.add_species(
    "OM",
    D=0.041,
    init_conc=18.0,
    phase="solid",
    top=TotalFlux(0.40),
    bottom=NoFlux(),
)

col.constants.update(k=0.0045, Km_O2=0.02, Km_NO3=0.01, Km_SO4=0.15)
col.add_reaction(
    "aerobic",
    "OM + O2 ->",
    "k * OM * " + monod("O2", "Km_O2"),
    per="solid",
)
col.add_reaction(
    "denit",
    "OM + 4/5 NO3 ->",
    "k * OM * " + monod("NO3", "Km_NO3") + " * " + inhibition("O2", "Km_O2"),
    per="solid",
)
col.add_reaction(
    "sulfate",
    "OM + 1/2 SO4 ->",
    "0.5 * k * OM * "
    + monod("SO4", "Km_SO4")
    + " * "
    + inhibition("NO3", "Km_NO3")
    + " * "
    + inhibition("O2", "Km_O2"),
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
# Pore-water O2 through time
# --------------------------
fig, ax = plt.subplots(constrained_layout=True)
plot.time_depth(rec, "O2", ax=ax)
ax.set_ylim(6.0, 0.0)

# %%
# Benthic exchange across the SWI
# -------------------------------
# ``positive='in'`` draws uptake by the sediment as positive values.
fig, axes = plt.subplots(1, 3, figsize=(10, 4.2), constrained_layout=True)
for ax, name in zip(axes, ["O2", "NO3", "SO4"]):
    plot.boundary_fluxes(rec, name, positive="in", ax=ax)
    ax.set_ylabel("SWI flux (positive into sediment),\ncm*mmol/L/d")

# %%
# Sediment and reservoir budget and closure
# -----------------------------------------
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(10, 4.2), constrained_layout=True
)
plot.budget(rec, "O2", scope="combined", ax=ax1)
ax1.set_ylabel(
    "Cumulative amount (positive adds\nto sediment + reservoir), cm*mmol/L"
)
plot.closure(rec, ax=ax2)

# %%
# Checks
# ------
assert col.mass_balance().closes(1e-10)
for name in ["O2", "NO3", "SO4"]:
    top_flux = rec.ledger("top_flux", name)
    res_delta = rec.ledger("reservoir_delta", name)
    res_source = rec.ledger("reservoir_source", name)
    scale = float(np.max(np.abs(top_flux)) + np.max(np.abs(res_delta)))
    res_reservoir = res_delta - (
        top_flux + rec.ledger("nonlocal_", name) + res_source
    )
    d_sed = (
        rec.ledger("inventory_end", name)
        - rec.ledger("inventory_start", name)
    )
    res_combined = (
        d_sed
        + res_delta
        + rec.ledger("bottom_flux", name)
        - (
            res_source
            + rec.ledger("reaction_amounts", name)
            + rec.ledger("clamp_amounts", name)
            + rec.ledger("henry_amounts", name)
            + rec.ledger("acid_base_amounts", name)
        )
    )
    rel_res = float(np.max(np.abs(res_reservoir)) / scale)
    rel_comb = float(np.max(np.abs(res_combined)) / scale)
    print(f"{name}: reservoir={rel_res:.2e}, combined={rel_comb:.2e}")
    assert np.max(np.abs(res_reservoir)) <= 1e-10 * scale
    assert np.max(np.abs(res_combined)) <= 1e-10 * scale
    # Closed box: bottom water is drawn down monotonically.
    assert np.all(np.diff(rec.ledger("reservoir_top", name)) < 0)
assert rec.ledger("clamp_count").sum() == 0
