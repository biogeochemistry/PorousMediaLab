"""Analytical comparisons for transport and first-order decay.

The transport reference is Ogata and Banks (1961), USGS Professional Paper
411-A. The solution assumes unit, uniform porosity (theta = 1). Use consistent
units: position in L, time in T, velocity in L/T, and diffusivity in L²/T.
Concentration has the same units as the prescribed boundary concentration.
"""

from typing import NamedTuple

import numpy as np
from scipy import special

import porousmedialab.desolver as desolver


class Comparison(NamedTuple):
    """Numerical and analytical profiles and their maximum absolute error."""

    coordinate: np.ndarray
    numerical: np.ndarray
    analytical: np.ndarray
    max_abs_error: float


def ogata_banks(x, t, w, D, c0=1.0) -> np.ndarray:
    """Return the semi-infinite advection-diffusion solution as a float64 array.

    The initial concentration is zero for x > 0, and the inlet concentration
    at x = 0 is c0 for t > 0. Position may be array-like. Time and diffusivity
    must be strictly positive, and all inputs must be finite.
    """
    x = np.asarray(x, dtype=np.float64)
    t, w, D, c0 = map(float, (t, w, D, c0))
    if not np.all(np.isfinite([t, w, D, c0])) or not np.all(np.isfinite(x)):
        raise ValueError("Ogata-Banks inputs must be finite")
    if t <= 0 or D <= 0 or np.any(x < 0):
        raise ValueError("Ogata-Banks requires t > 0, D > 0, and x >= 0")

    scale = 2 * np.sqrt(D * t)
    a = (x - w * t) / scale
    b = (x + w * t) / scale
    nonnegative = b >= 0
    second = np.empty_like(x)
    # w*x/D - b**2 = -a**2. For negative b, w < 0 keeps exp(w*x/D) bounded.
    second[nonnegative] = np.exp(-a[nonnegative] ** 2) * special.erfcx(b[nonnegative])
    negative = ~nonnegative
    second[negative] = np.exp(w * x[negative] / D) * special.erfc(b[negative])
    return np.asarray(c0 * (0.5 * (special.erfc(a) + second)))


def _plot_comparison(coordinate, numerical, analytical, stride, *, show=True, ax=None):
    import matplotlib.pyplot as plt

    created = ax is None
    if created:
        plt.figure()
        ax = plt.gca()
    ax.plot(coordinate, analytical, 'k', label='Analytical solution')
    ax.scatter(coordinate[::stride], numerical[::stride], marker='x', label='Numerical')
    ax.set_xlim([coordinate[0], coordinate[-1]])
    ax.ticklabel_format(useOffset=False)
    ax.grid(linestyle='-', linewidth=0.2)
    ax.legend()
    if created:
        ax.figure.tight_layout()
    if show:
        plt.show()
    return ax


def _transport_comparison(length, bottom_boundary, plot):
    from porousmedialab.column import Column

    w, tend, dx, dt, D = 5, 5, 0.1, 0.001, 5
    lab = Column(length, dx, tend, dt, w)
    lab.add_species(
        theta=1, name='O2', D=D, init_conc=0,
        bc_top_value=1, bc_top_type='dirichlet',
        bc_bot_value=0, bc_bot_type=bottom_boundary,
    )
    lab.solve(verbose=plot)
    x = lab.x
    numerical = lab.species['O2'].concentration[:, -1]
    analytical = ogata_banks(x, tend, w, D)
    return x, numerical, analytical


def transport_equation_boundary_effect(*, plot=True, show=True, ax=None) -> Comparison:
    """Compare profiles and report the error on the upstream half of the column."""
    if not plot and ax is not None:
        raise ValueError("ax requires plot=True")
    x, numerical, analytical = _transport_comparison(30, 'flux', plot)
    upstream = x <= x[-1] / 2
    error = float(np.max(np.abs(numerical[upstream] - analytical[upstream])))
    if plot:
        _plot_comparison(x, numerical, analytical, stride=10, show=show, ax=ax)
    return Comparison(x, numerical, analytical, error)


def transport_equation_plot(*, plot=True, show=True, ax=None) -> Comparison:
    """Compare the numerical transport profile with the semi-infinite solution."""
    if not plot and ax is not None:
        raise ValueError("ax requires plot=True")
    x, numerical, analytical = _transport_comparison(100, 'dirichlet', plot)
    error = float(np.max(np.abs(numerical - analytical)))
    if plot:
        _plot_comparison(x, numerical, analytical, stride=10, show=show, ax=ax)
    return Comparison(x, numerical, analytical, error)


def reaction_equation_plot(*, plot=True, show=True, ax=None) -> Comparison:
    """Compare RK4 with the exact first-order decay solution."""
    if not plot and ax is not None:
        raise ValueError("ax requires plot=True")
    C0 = {'C': 1}
    coef = {'k': 2}
    rates = {'R': 'k*C'}
    dcdt = {'C': '-R'}
    dt = 0.001
    T = 10
    time = np.linspace(0, T, int(T / dt) + 1)
    num_sol = np.empty(time.size)
    num_sol[0] = C0['C']
    for i in range(1, time.size):
        C_new, _, _ = desolver.ode_integrate(
            C0, dcdt, rates, coef, dt, solver='rk4')
        num_sol[i] = C0['C'] = C_new['C']
    exact = np.exp(-coef['k'] * time)
    error = float(np.max(np.abs(num_sol - exact)))
    if plot:
        _plot_comparison(time, num_sol, exact, stride=100, show=show, ax=ax)
    return Comparison(time, num_sol, exact, error)
