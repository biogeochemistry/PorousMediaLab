"""
Verification against analytical solutions
=========================================

Two closed-form benchmarks check the transport and the reaction solvers:

* advection-dispersion from a constant-concentration inlet into a
  semi-infinite column (Ogata and Banks, 1961):

  .. math::

     C(x, t) = \\frac{C_0}{2} \\left[
       \\operatorname{erfc}\\!\\left(\\frac{x - wt}{2\\sqrt{Dt}}\\right)
       + \\exp\\!\\left(\\frac{wx}{D}\\right)
         \\operatorname{erfc}\\!\\left(\\frac{x + wt}{2\\sqrt{Dt}}\\right)
     \\right]

* first-order decay, :math:`C(t) = C_0 e^{-kt}`.

Each comparison is then repeated on a sequence of refined grids or time steps.
The slope of the error on a log-log plot is the observed order of accuracy:
2 for the Crank-Nicolson (``time_weight=0.5``), central-difference transport
scheme refined at a fixed Courant number, and 4 for the classical Runge-Kutta
(``rk4``) reaction integrator.

Reference: Ogata, A. and Banks, R. B. (1961). A solution of the differential
equation of longitudinal dispersion in porous media. USGS Professional Paper
411-A.
"""

# %%
# The packaged comparisons
# ------------------------
import os

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from porousmedialab import Batch, Column
from porousmedialab.analytical_solutions import (
    ogata_banks,
    reaction_equation_plot,
    transport_equation_plot,
)

QUICK = os.environ.get("PML_EXAMPLE_MODE") == "quick"
# sphinx_gallery_thumbnail_number = 2

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
transport = transport_equation_plot(show=False, ax=ax1)
ax1.set_title("Ogata-Banks, w = 5, D = 5, t = 5")
reaction = reaction_equation_plot(show=False, ax=ax2)
ax2.set_title("First-order decay, k = 2, rk4")
print(
    f"transport max abs error {transport.max_abs_error:.2e}, "
    f"reaction {reaction.max_abs_error:.2e}"
)

# %%
# Grid convergence of the transport solver
# ----------------------------------------
# The time step follows the grid (Courant number 0.5), so space and time are
# refined together.
w, D, length, tend = 1.0, 0.1, 10.0, 4.0
spacings = [0.2, 0.1, 0.05] if QUICK else [0.2, 0.1, 0.05, 0.025]
transport_errors = []
for dx in spacings:
    col = Column(length, dx, tend, 0.5 * dx / w, w=w)
    col.add_species(
        name="C",
        D=D,
        init_conc=0.0,
        theta=1.0,
        bc_top_value=1.0,
        bc_top_type="dirichlet",
        bc_bot_value=0.0,
        bc_bot_type="flux",
    )
    col.solve(verbose=False)
    exact = ogata_banks(col.x, tend, w, D)
    err = float(
        np.max(np.abs(col.species["C"]["concentration"][:, -1] - exact))
    )
    transport_errors.append(err)
check = col.check()
print(check)

# %%
# Time-step convergence of the reaction solver
# --------------------------------------------
k, t_end = 2.0, 1.0
steps = [0.1, 0.05, 0.025] if QUICK else [0.1, 0.05, 0.025, 0.0125]
reaction_errors = []
for dt in steps:
    batch = Batch(t_end, dt, ode_method="rk4")
    batch.add_species("C", init_conc=1.0)
    batch.constants["k"] = k
    batch.rates["R"] = "k * C"
    batch.dcdt["C"] = "-R"
    batch.solve(verbose=False)
    c_end = float(batch.species["C"]["concentration"][0, -1])
    reaction_errors.append(abs(c_end - float(np.exp(-k * t_end))))

# %%
# Observed orders of accuracy
# ---------------------------
transport_order = float(
    np.polyfit(np.log(spacings), np.log(transport_errors), 1)[0]
)
reaction_order = float(
    np.polyfit(np.log(steps), np.log(reaction_errors), 1)[0]
)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
ax1.loglog(
    spacings,
    transport_errors,
    "o-",
    label=f"observed, slope {transport_order:.2f}",
)
ref_t = transport_errors[0] * (np.array(spacings) / spacings[0]) ** 2
ax1.loglog(spacings, ref_t, "k--", label="slope 2")
ax1.set_xticks(spacings)
ax1.set_xticklabels([f"{dx:g}" for dx in spacings])
ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
ax1.set_xlabel("Grid spacing dx")
ax1.set_ylabel("Max abs error")
ax1.set_title("Transport")
ax1.legend()
ax2.loglog(
    steps,
    reaction_errors,
    "o-",
    label=f"observed, slope {reaction_order:.2f}",
)
ref_r = reaction_errors[0] * (np.array(steps) / steps[0]) ** 4
ax2.loglog(steps, ref_r, "k--", label="slope 4")
ax2.set_xticks(steps)
ax2.set_xticklabels([f"{dt:g}" for dt in steps])
ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
ax2.set_xlabel("Time step dt")
ax2.set_ylabel("Abs error at t = 1")
ax2.set_title("Reaction (rk4)")
ax2.legend()
print(
    f"transport order {transport_order:.3f}, errors",
    " ".join(f"{e:.3e}" for e in transport_errors),
)
print(
    f"reaction order {reaction_order:.3f}, errors",
    " ".join(f"{e:.3e}" for e in reaction_errors),
)

# %%
# Checks
# ------
assert transport.max_abs_error < 1e-4 and reaction.max_abs_error < 1e-12
assert check.ok
assert 1.8 <= transport_order <= 2.3
assert 3.8 <= reaction_order <= 4.3
assert col.mass_balance().closes(1e-10)
