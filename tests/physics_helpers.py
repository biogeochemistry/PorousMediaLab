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
