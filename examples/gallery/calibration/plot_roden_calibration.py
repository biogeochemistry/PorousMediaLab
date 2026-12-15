"""
Calibrating a rate constant on Roden (2008) incubation data
===========================================================

Roden (2008) incubated anoxic sediment slurries and followed NO3, Fe(II),
SO4, CH4 and CO2 for 36 days. A single first-order decay constant ``k1`` for
particulate organic carbon (POC) drives a redox sequence NO3 > Fe(III) > SO4 >
methanogenesis, with Monod limitation and inhibition terms.

The fit uses :class:`~porousmedialab.Calibrator` with weighted least squares:
each series gets ``sigma`` equal to 5 % of its maximum, so the low
concentration species (NO3, SO4, CH4, about 1.5 mmol/L) weigh as much as Fe(II)
and CO2 (about 20 mmol/L). Linearised uncertainty and local sensitivities
follow.

Units: time in days, concentration in mmol/L.

Reference: Roden, E. E. (2008). Microbiological controls on geochemical
kinetics 1: Fundamentals and case study on microbial Fe(III) oxide reduction.
In Kinetics of Water-Rock Interaction, Springer, 335-415.
"""

# %%
# Forward model
# -------------
import os

import matplotlib.pyplot as plt
import numpy as np

from porousmedialab import Batch, Calibrator

QUICK = os.environ.get("PML_EXAMPLE_MODE") == "quick"
# sphinx_gallery_thumbnail_number = 2


def roden_batch():
    """Return the Roden (2008) redox-sequence batch model, k1 in 1/d."""
    model = Batch(
        tend=40.0, dt=1.0, units=dict(time="d", concentration="mmol/L")
    )
    for name, conc in [
        ("POC", 12.0),
        ("CO2", 2.0),
        ("Fe2", 0.0),
        ("CH4", 0.0),
        ("NO3", 1.5),
        ("Fe3", 17.8),
        ("SO4", 1.7),
        ("CH4g", 0.0),
    ]:
        model.add_species(name=name, init_conc=conc)
    model.add_partition_equilibrium("CH4", "CH4g", 1.4)
    model.constants.update(k1=1.0, Km_NO3=0.001, Km_Fe3=2.0, Km_SO4=0.03)
    no3_inh = "Km_NO3 / (Km_NO3 + NO3)"
    fe3_inh = "Km_Fe3 / (Km_Fe3 + Fe3)"
    model.rates["r_NO3"] = "k1 * POC * NO3 / (Km_NO3 + NO3)"
    model.rates["r_Fe3"] = f"k1 * POC * Fe3 / (Km_Fe3 + Fe3) * {no3_inh}"
    model.rates["r_SO4"] = (
        f"k1 * POC * SO4 / (Km_SO4 + SO4) * {fe3_inh} * {no3_inh}"
    )
    model.rates["r_CH4"] = (
        f"k1 * POC * Km_SO4 / (Km_SO4 + SO4) * {fe3_inh} * {no3_inh}"
    )
    model.dcdt.update(
        POC="-r_NO3 - r_Fe3 - r_SO4 - r_CH4",
        NO3="-4 / 5 * r_NO3",
        Fe3="-4 * r_Fe3",
        Fe2="4 * r_Fe3",
        SO4="-1 / 2 * r_SO4",
        CO2="r_NO3 + r_Fe3 + r_SO4 + 0.5 * r_CH4",
        CH4="1 / 2 * r_CH4",
    )
    return model


# Measured series: sampling times (d) and concentrations (mmol/L).
data = {
    "SO4": (
        [
            0.013, 1.013, 2.016, 3.005, 4.985, 6.851, 8.865,
            11.882, 14.899, 18.713, 23.057, 28.923, 35.955,
        ],
        [
            1.643, 1.646, 1.565, 1.678, 1.484, 1.360, 1.121,
            0.754, 0.336, 0.011, 0.014, 0.003, 0.002,
        ],
    ),
    "NO3": (
        [
            0.036, 1.054, 1.988, 3.053, 5.008, 6.859, 9.018,
            11.864, 14.857, 18.734, 23.065, 28.895, 35.898,
        ],
        [1.710, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ),
    "Fe2": (
        [
            0.017, 0.988, 2.003, 3.033, 4.987, 6.916, 8.909,
            11.923, 14.896, 18.653, 23.070, 28.984, 35.975,
        ],
        [
            1.588, 2.307, 5.167, 10.080, 15.267, 16.464, 18.682,
            18.846, 16.893, 18.819, 19.503, 19.049, 19.254,
        ],
    ),
    "CH4": (
        [
            0.049, 1.016, 2.018, 3.011, 5.014, 6.872, 8.894,
            11.903, 14.888, 18.724, 23.030, 28.954, 35.978,
        ],
        [
            0.005, 0.002, 0.005, 0.005, 0.005, 0.005, 0.022,
            0.044, 0.077, 0.091, 0.168, 0.347, 0.637,
        ],
    ),
    "CO2": (
        [
            0.156, 1.032, 2.070, 3.072, 5.069, 6.893, 8.919,
            11.928, 14.948, 18.766, 23.078, 28.996, 35.988,
        ],
        [
            1.076, 2.109, 3.247, 5.008, 7.323, 8.342, 9.048,
            9.648, 10.971, 10.958, 11.512, 10.448, 10.802,
        ],
    ),
}

# %%
# Weighted least-squares fit
# --------------------------
cal = Calibrator(roden_batch())
for name, (t, values) in data.items():
    values = np.asarray(values)
    cal.add_measurement(
        name, values, np.asarray(t), sigma=0.05 * values.max()
    )
cal.add_parameter("k1", 1e-3, 10.0)
cal.run(method="least_squares")
k1 = float(cal.res.x[0])
print(f"k1 = {k1:.4f} 1/d = {k1 / 86400:.4e} 1/s")

# %%
# Uncertainty and sensitivity
# ---------------------------
# Because sigma = 5 % of each series maximum underestimates the observed
# scatter (reduced variance s^2 > 1), the default ``absolute_sigma=False``
# scaling by residual variance is appropriate here.
unc = cal.uncertainty()
print(unc)
sens = cal.sensitivity()
print(sens)
fig, ax = plt.subplots(constrained_layout=True)
sens.plot(ax=ax)

# %%
# Fitted model against the data
# -----------------------------
# Upper panels: data with sigma error bars and the model at the fitted k1.
# Lower panels: weighted residuals (model - observed) / sigma.
fig, axes = cal.plot_final_results()

# %%
# Why weighting matters
# ---------------------
# Without sigma, the residuals of Fe(II) and CO2 (about 20 mmol/L) dominate the
# objective and the fit moves away from the SO4 and CH4 data.
unweighted = Calibrator(roden_batch())
for name, (t, values) in data.items():
    unweighted.add_measurement(name, np.asarray(values), np.asarray(t))
unweighted.add_parameter("k1", 1e-3, 10.0)
unweighted.run(method="least_squares")
k1_u = float(unweighted.res.x[0])
print(f"unweighted k1 = {k1_u:.4f} 1/d = {k1_u / 86400:.4e} 1/s")

# %%
# Checks
# ------
est = unc["k1"]
assert cal.res.success
assert abs(k1 / 86400 - 1.158e-6) <= 0.005 * 1.158e-6
assert abs(est.standard_error / 86400 - 3.7e-8) <= 0.05 * 3.7e-8
assert est.lower < k1 < est.upper and est.standard_error < 0.05 * k1
assert abs(k1_u / 86400 - 1.68e-6) <= 0.005 * 1.68e-6
