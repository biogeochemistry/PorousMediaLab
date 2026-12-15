"""
Titration of phosphoric acid with a strong base
===============================================

Sodium hydroxide is added at a constant rate to 0.1 mol/L phosphoric acid,
and the charge balance gives pH and the four phosphate species at every
step. The titration curve shows three buffer regions around pKa1 = 2.148,
pKa2 = 7.198 and pKa3 = 12.375 and two equivalence points, at one and two
equivalents of base. The volume added with the titrant is neglected.

Total phosphate (PT) is the model species; H3PO4, H2PO4, HPO4 and PO4 are
diagnostics. Na+ is an ion that does not take part in the acid-base
equilibrium, so the base is fully dissociated. A second model treats NaOH as
an ion pair with pKa 13.8, which matters only above pH 12.

Units: time in minutes, concentration in mol/L; base is added at
0.01 mol/L per minute, so 10 minutes are one equivalent.
"""

# %%
# Model
# -----
import os

import matplotlib.pyplot as plt
import numpy as np

from porousmedialab import Batch, plot

QUICK = os.environ.get("PML_EXAMPLE_MODE") == "quick"
# sphinx_gallery_thumbnail_number = 1

P_TOTAL, DOSE = 0.1, 0.01  # mol/L and mol/L per minute
PKA = [2.148, 7.198, 12.375]


def titration(ion_pair):
    """Return the solved titration; base is Na+ alone or the NaOH ion pair."""
    bl = Batch(
        tend=30.0, dt=0.1, units=dict(time="min", concentration="mol/L"),
    )
    bl.add_species(name="PT", init_conc=P_TOTAL)
    bl.add_acid(["H3PO4", "H2PO4", "HPO4", "PO4"], PKA, total="PT")
    bl.add_species(name="Na", init_conc=0.0)
    if ion_pair:
        bl.add_species(name="NaOH", init_conc=0.0)
        bl.add_acid(["Na", "NaOH"], [13.8], charge=1)
        bl.dcdt["NaOH"] = f"{DOSE}"
    else:
        bl.add_ion("Na", charge=1)
        bl.dcdt["Na"] = f"{DOSE}"
    bl.add_water_diagnostics()
    bl.solve(verbose=False)
    return bl


strong = titration(ion_pair=False)
pair = titration(ion_pair=True)
print(strong.mass_balance())

# %%
# Titration curve
# ---------------
eq = strong.time * DOSE / P_TOTAL  # equivalents of base added
ph = strong.species["pH"].concentration[0]
ph_pair = pair.species["pH"].concentration[0]
fig, ax = plt.subplots(constrained_layout=True)
ax.plot(eq, ph, label="Na+ (strong base)")
ax.plot(eq, ph_pair, "--", label="NaOH ion pair, pKa 13.8")
for pka in PKA:
    ax.axhline(pka, color="0.7", linewidth=0.8)
ax.set_xlabel("Base added, equivalents of total phosphate")
ax.set_ylabel("pH")
ax.set_ylim(0.0, 14.0)
ax.legend()

# %%
# Speciation
# ----------
fig, axes = plot.panel(
    strong, ["H3PO4", "H2PO4", "HPO4", "PO4"],
    kind="timeseries", ncols=2, sharey=True,
)
for ax in axes:
    ax.set_yscale("log")
    ax.set_ylim(1e-8, 0.2)

# %%
# Checks
# ------
diag_names = ("H3PO4", "H2PO4", "HPO4", "PO4", "H", "OH")
species = {n: strong.diagnostics[n]["concentration"][0] for n in diag_names}
na = strong.species["Na"].concentration[0]
p_sum = (
    species["H3PO4"] + species["H2PO4"] + species["HPO4"] + species["PO4"]
)
charge = (
    na + species["H"] - species["OH"]
    - species["H2PO4"] - 2 * species["HPO4"] - 3 * species["PO4"]
)
slope = np.gradient(ph, eq)
peaks = [
    eq[np.argmax(np.where(np.abs(eq - e) < 0.4, slope, 0.0))]
    for e in (1.0, 2.0)
]
half = int(np.argmin(np.abs(eq - 1.5)))
print(
    f"pH at 1.5 equivalents {ph[half]:.4f} (pKa2 {PKA[1]}); "
    f"equivalence points at {peaks[0]:.2f} and {peaks[1]:.2f} eq"
)
p_err = np.max(np.abs(p_sum - P_TOTAL)) / P_TOTAL
q_err = np.max(np.abs(charge)) / P_TOTAL
print(f"phosphate closure {p_err:.1e}, charge closure {q_err:.1e}")
diff = np.abs(ph - ph_pair)
print(
    f"ion pair vs Na+: largest pH difference {diff[ph < 9].max():.1e} "
    f"below pH 9, {diff.max():.2f} overall "
    f"(final pH {ph[-1]:.2f} and {ph_pair[-1]:.2f})"
)
assert strong.mass_balance().closes(1e-10)
assert pair.mass_balance().closes(1e-10)
assert np.max(np.abs(p_sum - P_TOTAL)) < 1e-10 * P_TOTAL
assert np.max(np.abs(charge)) < 1e-8 * P_TOTAL
# half-way to the second equivalence point, pH = pKa2
assert abs(ph[half] - PKA[1]) < 0.01
assert abs(peaks[0] - 1.0) <= 0.05 and abs(peaks[1] - 2.0) <= 0.05
# the ion pair matters only at high pH
assert diff[ph < 9].max() < 2e-3 and diff.max() > 0.05
