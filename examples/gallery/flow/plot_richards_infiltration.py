"""
Infiltration into an unsaturated soil and a solute tracer
=========================================================

Rain infiltrates at a constant rate into a 1 m silt loam profile that starts
dry. :class:`~porousmedialab.richardsmodel.RichardsModel` solves the mixed-form
Richards equation with a mass-conservative finite-volume scheme:

.. math::

   \\frac{\\partial S}{\\partial t} = -\\frac{\\partial q}{\\partial z},
   \\qquad
   q = -K(\\psi)\\left(\\frac{\\partial \\psi}{\\partial z} + 1\\right)

where vertical elevation :math:`z` increases upward. Mapping the solution onto
a :class:`~porousmedialab.Column` via ``richards.to_column(column)`` converts
the Darcy flux :math:`q` to positive downward, matching column depth, so a
bromide tracer carried by the infiltrating water can be transported on the
same grid.

The wetting front moves faster than the tracer front: new water fills only the
dry pore space (:math:`z_w = I / (\\theta_{\\text{wet}} - \\theta_0)`),
while the tracer must displace all resident water
(:math:`z_c = I / \\theta_{\\text{wet}}`), with cumulative infiltration
:math:`I = q t`.

Units: metres and days. Concentration in mmol/L.
"""

# %%
# Water flow
# ----------
import os

import matplotlib.pyplot as plt
import numpy as np

from porousmedialab import Column, plot, vg
from porousmedialab.richardsmodel import RichardsModel

QUICK = os.environ.get("PML_EXAMPLE_MODE") == "quick"
# sphinx_gallery_thumbnail_number = 1

length, dx = 1.0, 0.02
tend = 2.0 if QUICK else 4.0
dt = 0.02
q_rain = 0.03  # m/d, below Ks = 0.0496 m/d (no ponding)

column = Column(
    length,
    dx,
    tend,
    dt,
    units=dict(length="m", time="d", concentration="mmol/L"),
)
n_cells = int(round(length / dx))
z = (np.arange(n_cells) + 0.5) * dx  # cell-centre elevations, upward
soil = vg.SiltLoamGE3()
psi0 = np.full(n_cells, -10.0)  # dry initial head, m
richards = RichardsModel(
    z, column.time, psi0, qTop=-q_rain, soil_params=soil
)  # free drainage at the bottom
richards.solve()

flow = richards.to_column(column)
print(richards.stats)

# %%
# Water content and pressure head
# -------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
mesh = ax1.pcolormesh(
    flow.time, flow.x, flow.theta, shading="nearest", cmap="Blues"
)
fig.colorbar(mesh, ax=ax1, label="Water content, m3/m3")
ax1.set_xlabel("Time, d")
ax1.set_ylabel("Depth, m")
ax1.yaxis.set_inverted(True)
depth = z[-1] + dx / 2 - z
for k in np.linspace(0, richards.t.size - 1, 5).astype(int):
    ax2.plot(richards.psi[k], depth, label=f"t = {richards.t[k]:g} d")
ax2.set_xlabel("Pressure head, m")
ax2.set_ylabel("Depth, m")
ax2.yaxis.set_inverted(True)
ax2.legend()

# %%
# Bromide carried by the infiltrating water
# -----------------------------------------
column.add_species(
    theta=0.3,
    name="Br",
    D=1e-4,
    init_conc=0.0,
    bc_top_value=0.0,
    bc_top_type="total_flux",
    bc_bot_value=0.0,
    bc_bot_type="total_flux",
)
column.set_water_flow(flow, species="Br", advection="upwind")
column.change_boundary_conditions(
    "Br", 0, 1.0, "inflow_concentration", 0.0, "inflow_concentration"
)
column.solve(verbose=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
plot.time_depth(column, "Br", ax=ax1)
plot.profiles(column, "Br", ax=ax2)

# %%
# Checks
# ------
water_residual = flow.balance_residual()
storage = richards.water_storage()
net_inflow = np.diff(richards.t) * (richards.q[:, 0] - richards.q[:, -1])
richards_residual = storage[1:] - storage[0] - np.cumsum(net_inflow)
infiltrated = q_rain * tend
theta0, theta_end = flow.theta[:, 0], flow.theta[:, -1]
wet_front = float(
    flow.x[np.argmax(theta_end - theta0 < 0.5 * (theta_end[0] - theta0[0]))]
)
br = column.species["Br"]["concentration"][:, -1]
br_front = float(flow.x[np.argmax(br < 0.5)])
wet_est = float(infiltrated / (theta_end[0] - theta0[0]))
br_est = float(infiltrated / theta_end[0])
print(f"max cell water residual {float(np.max(np.abs(water_residual))):.2e} m")
print(
    f"profile water residual {float(np.max(np.abs(richards_residual))):.2e} m,"
    f" infiltrated {infiltrated:.3f} m"
)
print(f"wetting front {wet_front:.3f} m (estimate {wet_est:.3f} m)")
print(f"tracer front {br_front:.3f} m (estimate {br_est:.3f} m)")
print(column.mass_balance())

assert np.max(np.abs(water_residual)) <= 1e-10 * infiltrated
assert np.max(np.abs(richards_residual)) <= 1e-8 * infiltrated
assert column.mass_balance().closes(1e-10)
assert br_front < wet_front
assert abs(wet_front - wet_est) <= 0.2 * wet_front
assert abs(br_front - br_est) <= 0.2 * br_front
