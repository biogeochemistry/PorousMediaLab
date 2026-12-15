"""
Phenol degradation by a microbial community (Watson et al., 2003)
=================================================================

An anoxic microcosm of aquifer sediment degrades phenol for 470 days.
Fermenters (X_F) turn phenol into acetate and H2; four guilds then oxidise
acetate with NO3 (X_N), with Mn(IV) and Fe(III) oxides (X_I), with SO4
(X_S) or by methanogenesis (X_M), and H2 is oxidised by the same electron
acceptors. Mn and Fe oxides come in a more reactive and a less reactive
(``_LR``) fraction. Rates are Monod terms in substrate and acceptor, times
biomass for the acetate guilds, with inhibition terms that impose the
electron acceptor sequence. Fe(II) and Mn(II) sorb and CH4 degasses through
linear partition equilibria.

Biomass is counted in C-mol, so every reaction conserves carbon; N, S, Fe
and Mn are conserved as well, and the last cell checks all five elements.
Two changes from the legacy notebook make that true. First, the reaction of
H2 with the less reactive Fe oxide now consumes two Fe(III) per two Fe(II)
produced (the notebook removed one). Second, the six Fe(III) and Mn(IV)
reduction rates get a Monod factor in their oxide with ``K_OX = 1e-6`` mol/L.
Without it these rates do not depend on the oxide, reduction continues after
the oxides are exhausted, and the negative concentrations that result are
clipped: the notebook model created about 3.9 mmol/L of Fe and 0.4 mmol/L of
Mn that way (the ``clamp`` column of ``mass_balance()``).

Units: time in days, concentration in mol/L. The rate constants of the paper
are per second and are converted with 86400 s/d. Because the smallest
guilds start at 5e-9 mol/L, the absolute tolerance is set to 1e-12 mol/L;
the default (1e-6) is larger than most concentrations of this model.

Reference: Watson, I. A., Oswald, S. E., Mayer, K. U., Wu, Y. and Banwart,
S. A. (2003). Modeling kinetic processes controlling hydrogen and acetate
concentrations in an aquifer-derived microcosm. Environmental Science and
Technology, 37(17), 3910-3919.
"""

# %%
# Species and constants
# ---------------------
import os

import matplotlib.pyplot as plt
import numpy as np

from porousmedialab import Batch, plot
from porousmedialab.kinetics import inhibition, monod

QUICK = os.environ.get("PML_EXAMPLE_MODE") == "quick"
# sphinx_gallery_thumbnail_number = 1

bl = Batch(
    tend=470.0, dt=1.0, ode_method="batched_stiff", reaction_backend="numpy",
    rtol=1e-6, atol=1e-12, units=dict(time="d", concentration="mol/L"),
)

k_mn = k_fe = 0.15  # reactive fraction of the Mn and Fe oxides
initial = {
    "X_F": 5e-4, "X_N": 1e-4, "X_I": 2e-5, "X_S": 2.5e-7, "X_M": 5e-9,
    "C6H6O": 1e-3, "CH3COO": 0.0, "H2": 0.0, "TIC": 2e-4,
    "NO3": 2.9e-4, "MNO2": 4e-4 * k_mn, "MNO2_LR": 4e-4 * (1 - k_mn),
    "FEOOH": 3e-3 * k_fe, "FEOOH_LR": 3e-3 * (1 - k_fe), "SO4": 6.6e-4,
    "FE2": 0.0, "MN2": 0.0, "N2": 0.0, "HS": 0.0, "CH4": 0.0,
}
for name, c0 in initial.items():
    bl.add_species(name=name, init_conc=c0)
partitions = [
    ("FE2", "Fe2sorbed", 0.02),
    ("MN2", "Mn2sorbed", 0.06),
    ("CH4", "CH4g", 1.4e-2),
]
for dissolved, partner, k in partitions:
    bl.add_species(name=partner, init_conc=0.0)
    bl.add_partition_equilibrium(dissolved, partner, k)

bl.constants.update(
    K_M_C6H6O=1.1e-4, K_M_CH3COO_N=5e-4, K_M_CH3COO_MN=5e-4,
    K_M_CH3COO_FE=5e-4, K_M_CH3COO_S=1e-4, K_M_CH3COO_TIC=5e-4,
    K_M_NO3=8.1e-6, K_M_SO4=1.6e-4,
    K_M_H2_N=1e-7, K_M_H2_MN=5e-7, K_M_H2_FE=5e-7, K_M_H2_S=1e-6,
    K_M_H2_CH4=5e-6,
    K_I_AC_NO3=1.6e-5, K_I_AC_SO4=1.6e-5, K_I_FEOOH_LR=1e-6,
    K_I_FEOOH_MR_SO4=1e-6, K_I_FEOOH_MR_MN=1e-7, K_I_FEOOH_MR_FE=1e-7,
    K_I_SO4_MN=1e-5, K_I_SO4_FE=1e-5,
    K_OX=1e-6,  # oxide limitation, not in the paper (see the introduction)
)
per_second = dict(
    K_MAX_F=3.8e-8, K_AC_MAX_N=2e-5, K_AC_MAX_MN=9e-8, K_AC_MAX_FE=4.1e-7,
    K_AC_MAX_S=1e-5, K_AC_MAX_CH4=5e-9, K_H2_MAX_N=1e-7, K_H2_MAX_MN=1.1e-8,
    K_H2_MAX_FE=5e-8, K_H2_MAX_S=9e-8, K_H2_MAX_CH4=1e-8,
)
bl.constants.update({
    name: value * 86400.0 for name, value in per_second.items()
})

# %%
# Reactions
# ---------
ac = {
    g: monod("CH3COO", f"K_M_CH3COO_{g}")
    for g in ("N", "MN", "FE", "S", "TIC")
}
h2 = {g: monod("H2", f"K_M_H2_{g}") for g in ("N", "MN", "FE", "S", "CH4")}
no_no3 = inhibition("NO3", "K_I_AC_NO3")
ox = {
    name: monod(name, "K_OX")
    for name in ("MNO2", "MNO2_LR", "FEOOH", "FEOOH_LR")
}
reactions = [
    (
        "fermentation",
        "C6H6O -> 2.4 CH3COO + 2 H2 + 1.2 X_F",
        "K_MAX_F * X_F * " + monod("C6H6O", "K_M_C6H6O"),
    ),
    (
        "ac_NO3",
        "CH3COO + 1.28 NO3 -> 1.6 TIC + 0.64 N2 + 0.4 X_N",
        f"K_AC_MAX_N * X_N * {ac['N']} * " + monod("NO3", "K_M_NO3"),
    ),
    (
        "ac_MnO2",
        "CH3COO + 1.6 MNO2_LR -> 1.6 MN2 + 0.8 TIC + 1.2 X_I",
        f"K_AC_MAX_MN * X_I * {ac['MN']} * {no_no3} * {ox['MNO2_LR']}",
    ),
    (
        "ac_FeOOH",
        "CH3COO + 3.2 FEOOH_LR -> 3.2 FE2 + 0.8 TIC + 1.2 X_I",
        f"K_AC_MAX_FE * X_I * {ac['FE']} * {no_no3} * {ox['FEOOH_LR']}",
    ),
    (
        "ac_SO4",
        "CH3COO + 0.95 SO4 -> 0.95 HS + 1.9 TIC + 0.1 X_S",
        f"K_AC_MAX_S * X_S * {ac['S']} * "
        + monod("SO4", "K_M_SO4") + f" * {no_no3}",
    ),
    (
        "ac_CH4",
        "CH3COO -> 0.6 CH4 + 0.6 TIC + 0.8 X_M",
        f"K_AC_MAX_CH4 * X_M * {ac['TIC']} * {no_no3} * "
        + inhibition("SO4", "K_I_AC_SO4"),
    ),
    (
        "h2_NO3",
        "H2 + 0.4 NO3 -> 0.2 N2",
        f"K_H2_MAX_N * {h2['N']} * " + monod("NO3", "K_M_NO3"),
    ),
    (
        "h2_MnO2",
        "H2 + MNO2 -> MN2",
        f"K_H2_MAX_MN * {h2['MN']} * {ox['MNO2']}",
    ),
    (
        "h2_MnO2_LR",
        "H2 + MNO2_LR -> MN2",
        f"K_H2_MAX_MN * {h2['MN']} * {ox['MNO2_LR']} * "
        + inhibition("FEOOH", "K_I_FEOOH_MR_MN")
        + " * " + inhibition("SO4", "K_I_SO4_MN"),
    ),
    (
        "h2_FeOOH",
        "H2 + 2 FEOOH -> 2 FE2",
        f"K_H2_MAX_FE * {h2['FE']} * {ox['FEOOH']}",
    ),
    (
        "h2_FeOOH_LR",
        "H2 + 2 FEOOH_LR -> 2 FE2",
        f"K_H2_MAX_FE * {h2['FE']} * {ox['FEOOH_LR']} * "
        + inhibition("FEOOH", "K_I_FEOOH_MR_FE")
        + " * " + inhibition("SO4", "K_I_SO4_FE"),
    ),
    (
        "h2_SO4",
        "H2 + 0.25 SO4 -> 0.25 HS",
        f"K_H2_MAX_S * {h2['S']} * " + monod("SO4", "K_M_SO4")
        + " * " + inhibition("FEOOH", "K_I_FEOOH_MR_SO4"),
    ),
    (
        "h2_CH4",
        "H2 + 0.25 TIC -> 0.25 CH4",
        f"K_H2_MAX_CH4 * {h2['CH4']} * "
        + inhibition("FEOOH_LR", "K_I_FEOOH_LR"),
    ),
]
for name, equation, rate in reactions:
    bl.add_reaction(name, equation, rate)
print(bl.reaction_table())
bl.solve(verbose=False)
print(bl.mass_balance())

# %%
# Model and measurements
# ----------------------
# Measured series of the microcosm: times in days, concentrations in mol/L.
data = {
    "C6H6O": (
        [
            3.286, 6.009, 9.465, 12.410, 15.389, 20.246, 26.868, 33.560,
            43.091, 57.068, 72.554, 82.637, 93.192, 103.973, 113.058, 121.410,
            131.636, 133.106, 143.961, 153.046, 175.449, 189.721, 199.287,
            211.426, 246.847, 295.959, 330.171, 343.194, 365.081, 386.452,
            445.421, 456.787, 465.838, 473.159, 480.518, 545.520, 551.482,
            592.637,
        ],
        1e-4 * np.array([
            9.169, 9.693, 9.259, 9.654, 9.480, 9.175, 9.874, 9.486, 9.143,
            8.884, 8.412, 8.412, 8.328, 8.069, 8.243, 8.030, 7.415, 6.289,
            5.467, 4.652, 4.477, 4.477, 4.089, 3.830, 3.053, 2.497, 1.630,
            1.202, 1.293, 1.034, 0.342, 0.342, 0.342, 2.696, 2.052, 0.907,
            0.476, 0.399,
        ]),
    ),
    "TIC": (
        [
            122.147, 131.915, 144.467, 153.598, 176.683, 189.495, 199.395,
            210.770, 247.330, 295.336, 330.495, 342.313, 365.250, 386.638,
            444.955, 456.222, 465.128, 473.360, 479.726, 545.687,
        ],
        1e-4 * np.array([
            7.863, 8.411, 9.998, 13.579, 12.024, 15.631, 19.147, 17.681,
            21.629, 23.262, 24.773, 24.387, 24.394, 26.843, 25.538, 21.211,
            25.840, 23.891, 26.077, 28.489,
        ]),
    ),
    "CH3COO": (
        [
            1.975, 43.952, 53.565, 72.077, 82.769, 93.567, 103.181, 113.229,
            122.162, 132.207, 132.672, 152.872, 175.652, 189.071, 198.469,
            143.686, 211.170, 247.230, 330.862, 295.986, 365.090, 342.522,
            386.724, 445.563, 464.544, 455.861, 473.120, 479.979, 545.557,
            592.244,
        ],
        1e-4 * np.array([
            0.151, 0.076, 0.076, 0.454, 0.904, 1.730, 2.148, 2.733, 2.567,
            1.752, 2.025, 1.528, 1.062, 1.860, 2.056, 0.542, 3.228, 3.248,
            1.584, 2.247, 1.315, 1.513, 3.331, 1.353, 1.115, 2.874, 5.951,
            7.078, 8.467, 3.590,
        ]),
    ),
    "SO4": (
        [
            2.723, 13.089, 4.890, 8.790, 17.206, 20.093, 26.377, 32.916,
            44.509, 57.545, 72.279, 81.922, 92.285, 103.192, 113.844, 121.571,
            131.145, 134.215, 144.109, 152.343, 176.614, 189.505, 198.641,
            211.750, 247.682, 296.403, 330.419, 343.459, 366.427, 387.480,
            444.682, 455.121, 465.015,
        ],
        1e-4 * np.array([
            6.408, 7.057, 7.819, 7.819, 7.916, 6.495, 6.689, 6.606, 6.565,
            7.765, 6.563, 6.894, 7.722, 7.402, 6.532, 6.243, 4.808, 3.513,
            2.668, 1.246, 0.541, 0.485, 0.140, 0.0140, 0.0140, 0.0140, 0.0140,
            0.0140, 0.0155, 0.0155, 0.0167, 0.0167, 0.0167,
        ]),
    ),
    "NO3": (
        [
            2.708, 4.875, 9.209, 12.602, 16.250, 20.333, 26.902, 33.403,
            43.515, 57.023, 72.009, 82.448, 94.109, 105.050, 114.476, 122.276,
            132.459, 143.584,
        ],
        1e-4 * np.array([
            2.858, 3.135, 2.887, 2.679, 2.831, 2.183, 2.127, 1.753, 0.167,
            0.114, 0.072, 0.043, 0.043, 0.085, 0.085, 0.085, 0.085, 0.0,
        ]),
    ),
    "FE2": (
        [
            5.735, 38.461, 69.561, 99.869, 149.892, 190.223, 261.581, 356.076,
            413.057, 477.192, 495.929,
        ],
        1e-5 * np.array([
            0.478, 0.393, 0.347, 0.363, 1.611, 3.251, 6.585, 9.475, 9.393,
            9.138, 10.207,
        ]),
    ),
    "MN2": (
        [
            5.864, 100.037, 150.097, 190.314, 262.250, 356.388, 414.520,
            476.941, 496.865,
        ],
        1e-5 * np.array([
            1.740, 0.369, 1.018, 1.376, 2.073, 3.302, 2.434, 3.054, 2.878,
        ]),
    ),
}
panels = [("C6H6O", "TIC"), ("CH3COO",), ("SO4", "NO3"), ("FE2", "MN2")]
fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
for ax, names in zip(axes.flat, panels):
    for name in names:
        plot.timeseries(bl, name, ax=ax)
        t_obs, c_obs = data[name]
        ax.scatter(t_obs, c_obs, s=12, color=ax.lines[-1].get_color())
    ax.set_xlim(0.0, 470.0)
    ax.set_ylim(0.0, None)
    ax.set_title(", ".join(names))
    ax.set_ylabel("Concentration, mol/L")

# %%
# Which guild is active when
# --------------------------
# Rates of acetate and H2 oxidation grouped by electron acceptor.
bl.reconstruct_rates()
rate = {name: bl.estimated_rates[name][0] for name, _, _ in reactions}
groups = {
    "NO3": ["ac_NO3", "h2_NO3"],
    "Mn(IV)": ["ac_MnO2", "h2_MnO2", "h2_MnO2_LR"],
    "Fe(III)": ["ac_FeOOH", "h2_FeOOH", "h2_FeOOH_LR"],
    "SO4": ["ac_SO4", "h2_SO4"],
    "CO2 (methanogenesis)": ["ac_CH4", "h2_CH4"],
}
fig, ax = plt.subplots(constrained_layout=True)
for label, names in groups.items():
    ax.plot(bl.time, sum(rate[n] for n in names), label=label)
ax.set_yscale("log")
ax.set_ylim(1e-10, None)
ax.set_xlabel("Time, d")
ax.set_ylabel("Electron donor oxidation rate, mol/L/d")
ax.legend()

# %%
# What the comparison shows
# -------------------------
# The Fe and Mn oxides are exhausted near day 290. From then on acetate is
# consumed only by the small sulfate-reducing and methanogenic guilds and
# accumulates faster than measured, and dissolved Fe(II) levels off at about
# 6e-5 mol/L against 1.0e-4 mol/L measured. With the sorption constant used
# here (50 sorbed per dissolved), the measured Fe(II) implies about 5 mmol/L of
# reduced Fe, more than the 3 mmol/L of Fe(III) in the model: the reducible
# Fe(III) pool of the microcosm was larger than assumed.
ox_left = (
    bl.species["FEOOH"].concentration[0]
    + bl.species["FEOOH_LR"].concentration[0]
)
fe2_end = bl.species["FE2"].concentration[0, -1]
print(
    f"Fe oxides exhausted on day {bl.time[np.argmax(ox_left < 1e-9)]:.0f}; "
    f"dissolved Fe(II) at 470 d {fe2_end:.2e} mol/L"
)

# %%
# Checks
# ------
conc = {name: bl.species[name].concentration[0] for name in bl.species}
biomass = sum(conc[x] for x in ("X_F", "X_N", "X_I", "X_S", "X_M"))
totals = {
    "C": (
        6 * conc["C6H6O"] + 2 * conc["CH3COO"] + conc["TIC"]
        + conc["CH4"] + conc["CH4g"] + biomass
    ),
    "N": conc["NO3"] + 2 * conc["N2"],
    "S": conc["SO4"] + conc["HS"],
    "Fe": conc["FEOOH"] + conc["FEOOH_LR"] + conc["FE2"] + conc["Fe2sorbed"],
    "Mn": conc["MNO2"] + conc["MNO2_LR"] + conc["MN2"] + conc["Mn2sorbed"],
}
drift = {
    element: np.max(np.abs(total - total[0])) / total[0]
    for element, total in totals.items()
}
print("relative element drift", {k: f"{v:.1e}" for k, v in drift.items()})


def first_day_below(name, fraction):
    return bl.time[np.argmax(conc[name] < fraction * conc[name][0])]


d_no3 = first_day_below("NO3", 0.01)
d_so4_half = first_day_below("SO4", 0.5)
d_so4 = first_day_below("SO4", 0.01)
phenol_frac = conc["C6H6O"][-1] / conc["C6H6O"][0]
print(f"NO3 below 1 % on day {d_no3:.0f}, SO4 below 1 % on day {d_so4:.0f}")
print(f"phenol left at 470 d: {phenol_frac:.2e} of the initial amount")
assert bl.mass_balance().closes(1e-10)
# only clipping at the 1e-12 mol/L tolerance level remains
assert max(drift.values()) < 1e-7
assert d_no3 < d_so4_half < d_so4 < 470.0
assert conc["C6H6O"][-1] < 0.01 * conc["C6H6O"][0]
