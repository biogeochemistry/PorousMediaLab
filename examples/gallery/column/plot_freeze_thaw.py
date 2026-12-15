"""
Freeze-thaw cycles in a soil column
===================================

A 40 cm organic soil goes through two freeze-thaw cycles in 27 days: the
surface is thawed in weeks 1 and 3 (mean 5 C) and frozen in weeks 2 and 4
(mean -10 C), with a daily cycle of 5 C on top. While the surface is frozen,
gas exchange stops: the O2 and CO2(g) boundaries switch from a fixed
atmospheric value to no flux. Respiration of organic matter (OM) with O2 and
Fe(III) reduction follow a Q10 temperature dependence, and Fe(II) is
reoxidised by O2. When the surface thaws, the CO2 that accumulated in the
pore space escapes in a burst.

Temperature is carried as a passive tracer with the thermal diffusivity of the
soil (281000 cm2/yr, about 0.9e-6 m2/s) and drives the rates through
``Q10 ** ((Temperature - 5) / 10)``. CO2(g) is in partition equilibrium with
dissolved inorganic carbon (TIC). OM and Fe(OH)3 are immobile solids.

Units: depth in cm, time in years (the axes below are converted to days),
concentration in mmol/L of the carrier phase.
"""

# %%
# Model setup
# -----------
import os

import matplotlib.pyplot as plt
import numpy as np

from porousmedialab import Column, Fixed, plot

QUICK = os.environ.get("PML_EXAMPLE_MODE") == "quick"
# sphinx_gallery_thumbnail_number = 3

phi = 0.8
L, dx = 40.0, 0.2
tend = round(27 / 365, 4)  # 0.074 yr, a whole number of time steps
dt = 1e-4  # yr, about 53 min
ftc = Column(
    L, dx, tend, dt, porosity=phi,
    units=dict(length="cm", time="yr", concentration="mmol/L"),
)

# Two Fe(OH)3-rich layers (5 to 15 cm and 25 to 35 cm).
fe3_mask = ((ftc.x > 5) & (ftc.x <= 15)) | ((ftc.x > 25) & (ftc.x <= 35))
fe3_init = np.where(fe3_mask, 75.0, 0.0)

ftc.add_species("O2", D=368, init_conc=0, top=Fixed(0.231))
ftc.add_species("TIC", D=320, init_conc=0)
ftc.add_species("Fe2", D=127, init_conc=0)
ftc.add_species("CO2g", D=320, init_conc=0)
ftc.add_partition_equilibrium("TIC", "CO2g", 0.2 * 0.83)
ftc.add_species("OM", init_conc=15, mobile=False, phase="solid")
ftc.add_species("FeOH3", init_conc=fe3_init, mobile=False, phase="solid")
ftc.add_species(
    "Temperature", theta=0.99, D=281000, init_conc=5, top=Fixed(5.0),
)

ftc.constants.update(k_OM=1.0, Km_O2=1e-3, Km_FeOH3=2.0, k8=1.4e5, Q10=4.0)
q10 = "Q10 ** ((Temperature - 5) / 10)"
ftc.add_reaction(
    "R1", "OM + O2 -> TIC",
    f"{q10} * k_OM * OM * O2 / (Km_O2 + O2)", per="solid",
)
ftc.add_reaction(
    "R2", "OM + 4 FeOH3 -> 4 Fe2 + TIC",
    f"{q10} * k_OM * OM * FeOH3 / (Km_FeOH3 + FeOH3)"
    " * Km_O2 / (Km_O2 + O2)",
    per="solid",
)
ftc.add_reaction(
    "R8", "Fe2 + 1/4 O2 -> FeOH3", "k8 * O2 * Fe2", per="aqueous",
)
print(ftc.reaction_table())

# %%
# Thermal forcing and the gas-exchange schedule
# ---------------------------------------------
# A callable top boundary gives the surface temperature at any model time; a
# list of ``(start time, type, value)`` entries switches the gas boundaries.


def surface_temperature(t):
    days = 365 * t
    mean = 5 if days % 14 < 7 else -10
    return mean + 5 * np.sin(2 * np.pi * days)


ftc.set_boundary("Temperature", top=surface_temperature)
for name, inlet in [("O2", 0.231), ("CO2g", 0.0)]:
    ftc.set_boundary(name, top=[
        (0, "dirichlet", inlet),
        (7 / 365, "flux", 0),
        (14 / 365, "dirichlet", inlet),
        (21 / 365, "flux", 0),
    ])
print(ftc.check())
ftc.solve(verbose=False)
print(ftc.mass_balance())

# %%
# Temperature
# -----------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
plot.time_depth(ftc, "Temperature", ax=axes[0], time_unit="d", cmap="RdBu_r")
axes[0].set_ylim(40.0, 0.0)
plot.timeseries(
    ftc, "Temperature", depths=[0.0, 5.0, 20.0], ax=axes[1], time_unit="d",
)

# %%
# Concentrations
# --------------
fig, axes = plot.panel(
    ftc, ["O2", "TIC", "CO2g", "Fe2", "FeOH3", "OM"],
    kind="time_depth", time_unit="d",
)

# %%
# CO2 release at the surface
# --------------------------
# ``boundary_fluxes`` with ``positive="out"`` shows outgassing as positive.
# The flux is zero while the surface is frozen and peaks when it thaws.
fig, ax = plt.subplots(constrained_layout=True)
plot.boundary_fluxes(ftc, "CO2g", positive="out", time_unit="d", ax=ax)
for day in (7, 14, 21):
    ax.axvline(day, color="0.6", linewidth=0.8, linestyle="--")

# %%
# Checks
# ------
mb = ftc.mass_balance()
days = ftc.time * 365
# positive out of the soil
flux = ftc.boundary_flux("CO2g", rate=True).top_flux
o2_flux = ftc.boundary_flux("O2", rate=True).top_flux
start, end = days[:-1], days[1:]
# steps well inside a frozen week
frozen = ((start > 7.05) & (end < 13.95)) | (start > 21.05)
thawed = (end < 6.95) | ((start > 14.05) & (end < 20.95))
carbon = mb["OM"].reaction + mb["TIC"].reaction + mb["CO2g"].reaction
om_used = -mb["OM"].reaction
temp = ftc.species["Temperature"].concentration
k20 = int(np.argmin(np.abs(ftc.x - 20.0)))
print(f"OM respired {om_used:.4e}, carbon reaction residual {carbon:.2e}")
max_frozen_co2 = np.max(np.abs(flux[1:][frozen]))
print(
    f"max |CO2 flux| while frozen {max_frozen_co2:.2e}, "
    f"peak {flux.max():.3e} on day {days[np.argmax(flux)]:.2f}"
)
print(
    f"temperature range at 0 cm {temp[0].min():.2f} to "
    f"{temp[0].max():.2f} C, at 20 cm {temp[k20].min():.2f} to "
    f"{temp[k20].max():.2f} C"
)
assert mb.closes(1e-10)
# OM carbon ends up in TIC and CO2(g)
assert abs(carbon) < 1e-12 * om_used
# no gas exchange while frozen
assert max_frozen_co2 < 1e-12 * flux.max()
assert np.max(np.abs(o2_flux[1:][frozen])) < 1e-12 * np.max(np.abs(o2_flux))
# outgassing peaks at the second thaw
assert 14.0 <= days[np.argmax(flux)] <= 14.5
assert np.all(o2_flux[1:][thawed] <= 0.0)  # O2 only enters the soil
# the soil damps the surface signal
assert np.ptp(temp[k20]) < 0.8 * np.ptp(temp[0])
