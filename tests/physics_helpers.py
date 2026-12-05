"""Finite-volume integrals on the column's uniform nodal grid."""

import numpy as np


def cell_widths(col):
    widths = np.full(col.N, col.dx)
    widths[[0, -1]] *= 0.5
    return widths


def integrate_profiles(concentration, weights):
    """Integrate each stored time column with the supplied nodal weights."""
    return np.einsum('i,ij->j', weights, concentration)


def column_inventory(col):
    species = col.species['C']
    return integrate_profiles(species['concentration'], cell_widths(col) * species['theta'])


def assert_balance_matches_column_history(column, name, report):
    row = report[name]
    flux = column.boundary_flux(name, slice(1, report.steps + 1))
    start = column.inventory(name, 0)
    end = column.inventory(name, report.steps)
    assert np.float64(row.start).tobytes() == np.float64(start).tobytes()
    assert np.float64(row.end).tobytes() == np.float64(end).tobytes()
    assert row.top_flux == flux.top_flux.sum()
    assert row.bottom_flux == flux.bottom_flux.sum()


def freshwater_pks(celsius):
    """Freshwater dissociation exponents from MLS Interface Contract 3.5."""
    t = np.asarray(celsius) + 273.15
    pkw = 4470.99 / t - 6.0875 + 0.01706 * t
    pk1 = 356.3094 + 0.06091964 * t - 21834.37 / t - 126.8339 * np.log10(t) + 1684915 / t**2
    pk2 = 107.8871 + 0.03252849 * t - 5151.79 / t - 38.92561 * np.log10(t) + 563713.9 / t**2
    pkn = 0.09018 + 2729.92 / t
    pks = (13275.3 / t + 34.6435 * np.log(t) - 225.838) / np.log(10)
    return pkw, np.stack((pk1, pk2), axis=-1), pkn[..., None], pks[..., None]


def mass_action_fractions(pH, pka):
    """Calculate fractions using products of Ka and powers of [H+] in mol/L."""
    ka = 10.0**(-np.asarray(pka))
    beta = np.concatenate((np.ones(ka.shape[:-1] + (1,)), np.cumprod(ka, axis=-1)), axis=-1)
    weights = beta * (10.0**(-np.asarray(pH)[..., None]))**np.arange(ka.shape[-1], -1, -1)
    return weights / weights.sum(axis=-1, keepdims=True)
