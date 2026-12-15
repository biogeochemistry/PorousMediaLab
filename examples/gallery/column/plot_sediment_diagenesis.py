"""
Early diagenesis in a marine sediment
=====================================

The reaction network of the :doc:`sediment tutorial
</tutorials/sediment-column>`, run for one year: two pools of organic matter
(OM1, labile; OM2, refractory) are degraded with O2, NO3, MnO2, Fe(OH)3 and
SO4 and by methanogenesis, the reduced products are reoxidised, and Mn and Fe
carbonates and FeS precipitate and dissolve. The rate laws and constants
follow Wang and Van Cappellen (1996), Geochimica et Cosmochimica Acta 60,
2993-3014.

Organic matter and the minerals are solids, so the reactions that are written
per volume of solids use ``per="solid"`` and the reoxidation of dissolved
species uses ``per="aqueous"``; PorousMediaLab converts both to the other
phase with the local porosity. The coupled transport, reaction and
equilibrium problem is solved with ``coupling="monolithic"``, which has no
operator-splitting error, so the output interval ``dt`` only sets how often
the state is recorded.

Units: depth in cm, time in years, concentration in mmol/L of the carrier
phase (pore water or solids).
"""

# %%
# Model setup
# -----------
import os

import numpy as np

from porousmedialab import Column, Fixed, Recorder, TotalFlux, plot
from porousmedialab.kinetics import inhibition, monod

QUICK = os.environ.get("PML_EXAMPLE_MODE") == "quick"
# sphinx_gallery_thumbnail_number = 1

# burial cm/yr, length cm, grid cm, porosity
w, L, dx, phi = 0.2, 25.0, 0.2, 0.9
dt = 0.025  # yr, output interval
tend = 0.25 if QUICK else 1.0
sediment = Column(
    L, dx, tend, dt, w, porosity=phi,
    streaming=True, coupling="monolithic",
    ode_method="batched_stiff", reaction_backend="numpy",
    rtol=1e-5, atol=1e-9,
    units=dict(length="cm", time="yr", concentration="mmol/L"),
)
aqueous_species = [
    ("O2", 368, 0, 0.231), ("NO3", 359, 0, 1.5e-3), ("Mn2", 220, 2e-3, 2e-3),
    ("Fe2", 127, 0, 0), ("SO4", 189, 15, 28), ("NH4", 363, 22e-3, 22e-3),
    ("CH4", 220, 0, 0), ("TIC", 220, 0, 0), ("TRS", 284, 0, 0),
]
for name, D, c0, top in aqueous_species:
    sediment.add_species(name, D=D, init_conc=c0, top=Fixed(top))

solid_species = [
    ("OM1", 15, 180), ("OM2", 5, 40), ("MnO2", 0, 40), ("FeOH3", 0, 75),
    ("MnCO3", 0, 0), ("FeCO3", 0, 0), ("adsFe", 0, 0), ("adsMn", 0, 0),
    ("adsNH4", 0, 0), ("FeS", 0, 0),
]
for name, c0, flux in solid_species:
    sediment.add_species(
        name, D=20, init_conc=c0, phase="solid", top=TotalFlux(flux),
    )

sediment.constants.update(
    x1=112, y1=16, x2=200, y2=20, k_OM1=1.0, k_OM2=0.1, H=10 ** (-7.5 + 3),
    Km_O2=20e-3, Km_NO3=5e-3, Km_SO4=1.6, Km_MnO2=16, Km_FeOH3=100,
    xMn=1, xFe=1,
    k7=5e6 * 1e-3, k8=1.4e5 * 1e-3, k9=5e7 * 1e-3, k10=3e6 * 1e-3,
    k11=5e6 * 1e-3, k12=1.6e5 * 1e-3, k13=2e4 * 1e-3, k14=8e3 * 1e-3,
    k15=3e5 * 1e-3, k16=1e10 * 1e-3, k17=1e4 * 1e-3,
    k21=1e-4 * 1e3, k21m=2.5e-1, k22=4.5e-4 * 1e3, k22m=2.5e-1,
    k23=1.5e-5 * 1e3, k23m=1e-3,
    K_MnCO3=10 ** (-8.5 + 6), K_FeCO3=10 ** (-8.4 + 6),
    K_FeS=10 ** (-2.2 + 3),
)

# %%
# Reactions
# ---------
inh = {
    s: inhibition(s, f"Km_{s}")
    for s in ("O2", "NO3", "MnO2", "FeOH3", "SO4")
}
om_pools = [
    ("a", "OM1", "k_OM1", "x1", "y1"),
    ("b", "OM2", "k_OM2", "x2", "y2"),
]
for tag, om, k, x, y in om_pools:
    base = f"{k} * {om}"
    primary = [
        (
            "R1",
            f"{om} + (({x} + 2 * {y}) / {x}) O2 -> ({y} / {x}) NO3 + TIC",
            monod("O2", "Km_O2"),
        ),
        (
            "R2",
            f"{om} + ((4 * {x} + 3 * {y}) / (5 * {x})) NO3 -> TIC",
            f"{monod('NO3', 'Km_NO3')} * {inh['O2']}",
        ),
        (
            "R3",
            f"{om} + 2 MnO2 -> 2 Mn2 + ({y} / {x}) NH4 + TIC",
            f"{monod('MnO2', 'Km_MnO2')} * {inh['NO3']} * {inh['O2']}",
        ),
        (
            "R4",
            f"{om} + 4 FeOH3 -> 4 Fe2 + ({y} / {x}) NH4 + TIC",
            f"{monod('FeOH3', 'Km_FeOH3')} * {inh['MnO2']}"
            f" * {inh['NO3']} * {inh['O2']}",
        ),
        (
            "R5",
            f"{om} + 1/2 SO4 -> 1/2 TRS + ({y} / {x}) NH4 + TIC",
            f"{monod('SO4', 'Km_SO4')} * {inh['FeOH3']}"
            f" * {inh['MnO2']} * {inh['NO3']} * {inh['O2']}",
        ),
        (
            "R6",
            f"{om} -> 1/2 CH4 + ({y} / {x}) NH4 + 1/2 TIC",
            f"{inh['SO4']} * {inh['FeOH3']}"
            f" * {inh['MnO2']} * {inh['NO3']} * {inh['O2']}",
        ),
    ]
    for name, equation, limitation in primary:
        sediment.add_reaction(
            name + tag, equation, f"{base} * {limitation}", per="solid",
        )

secondary = [
    ("R7", "adsMn + 1/2 O2 -> MnO2", "k7 * O2 * adsMn", "solid"),
    ("R8", "Fe2 + 1/4 O2 -> FeOH3", "k8 * O2 * Fe2", "aqueous"),
    ("R9", "adsFe + 1/4 O2 -> FeOH3", "k9 * O2 * adsFe", "solid"),
    ("R10", "MnO2 + 2 Fe2 -> Mn2 + 2 FeOH3", "k10 * MnO2 * Fe2", "solid"),
    ("R11", "NH4 + 2 O2 -> NO3", "k11 * NH4 * O2", "aqueous"),
    ("R12", "TRS + 2 O2 -> SO4", "k12 * TRS * O2", "aqueous"),
    ("R13", "MnO2 + TRS -> Mn2", "k13 * TRS * MnO2", "solid"),
    ("R14", "2 FeOH3 + TRS -> 2 Fe2", "k14 * TRS * FeOH3", "solid"),
    ("R15", "FeS + 2 O2 -> Fe2 + SO4", "k15 * FeS * O2", "solid"),
    ("R16", "CH4 + 2 O2 -> TIC", "k16 * CH4 * O2", "aqueous"),
    ("R17", "CH4 + SO4 -> TIC + TRS", "k17 * CH4 * SO4", "aqueous"),
    (
        "R21",
        "(xMn) Mn2 + TIC -> (xMn) MnCO3",
        "k21 * (Mn2 * TIC / xMn / K_MnCO3 - 1)",
        "solid",
    ),
    (
        "R21m",
        "(xMn) MnCO3 -> (xMn) Mn2 + TIC",
        "k21m * MnCO3 * (1 - Mn2 * TIC / xMn / K_MnCO3)",
        "solid",
    ),
    (
        "R22",
        "(xFe) Fe2 + TIC -> (xFe) FeCO3",
        "k22 * (Fe2 * TIC / xFe / K_FeCO3 - 1)",
        "solid",
    ),
    (
        "R22m",
        "(xFe) FeCO3 -> (xFe) Fe2 + TIC",
        "k22m * FeCO3 * (1 - Fe2 * TIC / xFe / K_FeCO3)",
        "solid",
    ),
    (
        "R23",
        "Fe2 + TRS -> FeS",
        "k23 * (Fe2 * TRS / H / K_FeS - 1)",
        "solid",
    ),
    (
        "R23m",
        "FeS -> Fe2 + TRS",
        "k23m * FeS * (1 - Fe2 * TRS / H / K_FeS)",
        "solid",
    ),
]
for name, equation, rate, per in secondary:
    sediment.add_reaction(name, equation, rate, per=per)
print(sediment.reaction_table())

# %%
# Run and record
# --------------
rec = Recorder(sediment)
for _ in range(int(round(tend / dt))):
    rec.append(sediment.step(dt))
print(sediment.mass_balance())

# %%
# Redox zonation through time
# ---------------------------
fig, axes = plot.panel(
    rec, ["O2", "NO3", "SO4", "CH4", "Fe2", "TRS"], kind="time_depth",
)
for ax in axes:
    ax.set_ylim(12.0, 0.0)

# %%
# Solid phases at the end of the run
# ----------------------------------
fig, axes = plot.panel(
    rec, ["OM1", "OM2", "MnO2", "FeOH3", "FeCO3", "FeS"],
    kind="profiles", times=[tend],
)

# %%
# Degradation pathways of the labile pool
# ---------------------------------------
# Depth-integrated rates from the Recorder ledger, in amount per bulk area per
# year.
ax = plot.pathways(rec, ["R1a", "R2a", "R3a", "R4a", "R5a", "R6a"])

# %%
# Checks
# ------
mb = sediment.mass_balance()
carbon = ("OM1", "OM2", "TIC", "CH4", "MnCO3", "FeCO3")
om_used = -(mb["OM1"].reaction + mb["OM2"].reaction)
carbon_residual = sum(mb[s].reaction for s in carbon)
clamp = max(abs(mb[s].clamp) for s in sediment.species)
o2 = sediment.profiles["O2"]
o2_depth = sediment.x[np.argmax(o2 < 0.01 * o2[0])]
peaks = {
    s: sediment.x[np.argmax(sediment.profiles[s])]
    for s in ("Fe2", "CH4", "FeCO3")
}
print(
    f"OM degraded {om_used:.3f} cm*mmol/L; "
    f"carbon residual {carbon_residual:.1e}; largest clamp {clamp:.1e}"
)
peak_str = ", ".join(f"{s} {d:.1f} cm" for s, d in peaks.items())
print(f"O2 below 1 % at {o2_depth:.1f} cm; peaks: {peak_str}")
assert mb.closes(1e-10)
assert abs(carbon_residual) < 1e-12 * om_used
assert clamp < 1e-6 * om_used
assert 1.0 < o2_depth < 6.0
