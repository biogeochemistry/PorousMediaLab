"""
Calcite dissolution and gypsum precipitation in a limestone column
==================================================================

Acidic, sulfate-rich water (pH 3, 20 mmol/L sulfate, as in acid mine
drainage) flows through a 10 cm column of limestone sand. Calcite
dissolves and neutralises the acid; the Ca it releases meets the sulfate of
the inflow, the water becomes supersaturated with gypsum, and gypsum
precipitates in the column. Calcite reaches equilibrium within the first
centimetres and the outflow is near neutral.

Dissolved inorganic carbon (DIC) and total sulfate (ST) are transported
totals; CO2, HCO3, CO3, HSO4 and SO4 are diagnostics solved from the charge
balance at every node, with a background charge (Bg) for the ions that do not
react. Constants are 25 C values with activity corrections neglected:
pK1 = 6.35, pK2 = 10.33 (carbonate), pKa = 1.99 (HSO4), pKw = 14.0,
Ksp = 3.3e-3 mmol2/L2 (calcite) and 26.3 mmol2/L2 (gypsum).

Precipitation rates are per volume of pore water (``per="aqueous"``) and
dissolution rates per volume of solids (``per="solid"``); PorousMediaLab
converts between the two with the local porosity. With the default
``non_negative_rates=True`` each rate is one-directional, for example
``k_dis * CaCO3 * (1 - Omega)`` dissolves calcite only when Omega < 1.

Units: distance from the inlet in cm, time in days, concentration in mmol/L of
the carrier phase (pore water or solids).
"""

# %%
# Model setup
# -----------
import os

import matplotlib.pyplot as plt
import numpy as np

from porousmedialab import Column, Fixed, NoFlux, plot

QUICK = os.environ.get("PML_EXAMPLE_MODE") == "quick"
# sphinx_gallery_thumbnail_number = 1

tend, dt = 10.0, 0.01
col = Column(
    10.0, 0.2, tend, dt, w=5.0, porosity=0.4,
    ode_method="batched_stiff", reaction_backend="numpy",
    rtol=1e-6, atol=1e-10,
    units=dict(length="cm", time="d", concentration="mmol/L"),
)
inflow = {"DIC": 0.02, "ST": 20.0, "Ca2": 0.0}

col.add_species(
    "DIC", D=1.0, init_conc=2.0, top=Fixed(inflow["DIC"]), bottom=NoFlux(),
)
col.add_species(
    "ST", D=1.0, init_conc=0.0, top=Fixed(inflow["ST"]), bottom=NoFlux(),
)
col.add_species(
    "Ca2", D=1.0, init_conc=1.0, top=Fixed(inflow["Ca2"]), bottom=NoFlux(),
)
col.add_species("Bg", D=1.0, init_conc=0.0, bottom=NoFlux())
# 10 % calcite by solid volume
col.add_species("CaCO3", init_conc=2710.0, phase="solid", mobile=False)
col.add_species("CaSO4", init_conc=0.0, phase="solid", mobile=False)

col.add_acid(["CO2", "HCO3", "CO3"], [6.35, 10.33], total="DIC")
col.add_acid(["HSO4", "SO4"], [1.99], charge=-1, total="ST")
col.add_ion("Ca2", charge=2, read_only=True)
col.add_background_charge("Bg")
col.add_water_diagnostics()
col.set_acid_base_constants(pKw=14.0, conc_to_molar=1e-3)

# Background charge of resident pore water (pH 7.6) and inflow (pH 3.0).
col.change_concentration_profile("Bg", 0, col.background_charge_for_ph(7.6))
inflow_profiles = {
    name: np.full(col.N, value) for name, value in inflow.items()
}
bg_in = col.background_charge_for_ph(3.0, inflow_profiles)[0]
col.set_boundary("Bg", top=Fixed(float(bg_in)))
bg_pw = col.species["Bg"].concentration[-1, 0]
print(
    f"background charge: pore water {bg_pw:.3f}, inflow {bg_in:.3f} mmol/L"
)

col.constants.update(
    Ksp_cal=3.3e-3, Ksp_gyp=10 ** -4.58 * 1e6, k_pre=1.0, k_dis=2e-3,
)
omega_cal, omega_gyp = "Ca2 * CO3 / Ksp_cal", "Ca2 * SO4 / Ksp_gyp"
col.add_reaction(
    "R_pre_CaCO3", "Ca2 + DIC -> CaCO3",
    f"k_pre * ({omega_cal} - 1)", per="aqueous",
)
col.add_reaction(
    "R_dis_CaCO3", "CaCO3 -> Ca2 + DIC",
    f"k_dis * CaCO3 * (1 - {omega_cal})", per="solid",
)
col.add_reaction(
    "R_pre_CaSO4", "Ca2 + ST -> CaSO4",
    f"k_pre * ({omega_gyp} - 1)", per="aqueous",
)
col.add_reaction(
    "R_dis_CaSO4", "CaSO4 -> Ca2 + ST",
    f"k_dis * CaSO4 * (1 - {omega_gyp})", per="solid",
)
print(col.check())
col.solve(verbose=False)
print(col.mass_balance())

# %%
# Neutralisation front
# --------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
plot.time_depth(col, "pH", ax=axes[0], cmap="RdBu")
plot.timeseries(col, "pH", depths=[1.0, 10.0], ax=axes[1])

# %%
# Profiles
# --------
fig, axes = plot.panel(
    col, ["pH", "Ca2", "SO4", "DIC", "CaSO4", "CaCO3"],
    kind="profiles", times=[1.0, 5.0, tend],
)

# %%
# Saturation indices at the end of the run
# ----------------------------------------
# The inlet node holds the Ca-free inflow, so the indices start at the next
# node.
diag = col.diagnostics
ca = col.species["Ca2"].concentration[1:, -1]
si_cal = np.log10(ca * diag["CO3"]["concentration"][1:, -1] / 3.3e-3)
si_gyp = np.log10(
    ca * diag["SO4"]["concentration"][1:, -1] / (10 ** -4.58 * 1e6)
)
fig, ax = plt.subplots(constrained_layout=True)
ax.plot(si_cal, col.x[1:], label="calcite")
ax.plot(si_gyp, col.x[1:], label="gypsum")
ax.axvline(0.0, color="0.5", linestyle="--")
ax.set_xlabel("Saturation index, log10(IAP / Ksp)")
ax.set_ylabel("Distance from inlet, cm")
ax.yaxis.set_inverted(True)
ax.legend()

# %%
# Checks
# ------
mb = col.mass_balance()
species_names = ("DIC", "ST", "Ca2", "Bg", "CaCO3", "CaSO4", "pH")
diag_names = ("CO2", "HCO3", "CO3", "HSO4", "SO4", "H", "OH")
conc = {name: col.species[name].concentration for name in species_names}
conc.update({name: diag[name]["concentration"] for name in diag_names})
dic_parts = conc["CO2"] + conc["HCO3"] + conc["CO3"]
st_parts = conc["HSO4"] + conc["SO4"]
charge = (
    conc["Bg"] + 2 * conc["Ca2"] + conc["H"] - conc["OH"]
    - conc["HCO3"] - 2 * conc["CO3"] - conc["HSO4"] - 2 * conc["SO4"]
)
scale = np.sqrt(
    conc["Bg"] ** 2 + (2 * conc["Ca2"]) ** 2
    + conc["HCO3"] ** 2 + (2 * conc["SO4"]) ** 2
)
dissolved = -mb["CaCO3"].reaction
element = {
    "Ca": mb["Ca2"].reaction + mb["CaCO3"].reaction + mb["CaSO4"].reaction,
    "C": mb["DIC"].reaction + mb["CaCO3"].reaction,
    "S": mb["ST"].reaction + mb["CaSO4"].reaction,
}
ph_out = conc["pH"][-1]
elem_str = ", ".join(f"{k} {v:.1e}" for k, v in element.items())
print(
    f"calcite dissolved {dissolved:.3f}, "
    f"gypsum formed {mb['CaSO4'].reaction:.3f} cm*mmol/L; "
    f"element residuals {elem_str}"
)
gyp_end = conc["CaSO4"][:, -1]
print(
    f"outflow pH {ph_out[-1]:.2f}, max gypsum {gyp_end.max():.3f} mmol/L at "
    f"{col.x[np.argmax(gyp_end)]:.1f} cm, outlet calcite SI {si_cal[-1]:.4f}"
)
assert mb.closes(1e-10)
assert max(abs(v) for v in element.values()) < 1e-12 * dissolved
assert np.max(np.abs(dic_parts - conc["DIC"]) / conc["DIC"]) < 1e-10
st_rel = (
    np.abs(st_parts - conc["ST"])[:, 1:]
    / np.maximum(conc["ST"][:, 1:], 1e-3)
)
assert np.max(st_rel) < 1e-10
assert np.max(np.abs(charge) / scale) < 1e-8
assert ph_out[-1] > 7.0  # pH 3 inflow is neutralised
# no gypsum in the acidic inlet water
assert gyp_end[0] < 1e-12 < 1.0 < gyp_end.max()
assert abs(si_cal[-1]) < 0.01  # outflow at calcite equilibrium
