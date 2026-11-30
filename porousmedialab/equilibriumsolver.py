import numpy as np


def solve_henry_law(totC_vec, HenryC):
    """Solves Henry's law for gas-aqueous equilibrium.

    Args:
        totC_vec: total concentration vector
        HenryC: Henry's constant

    Returns:
        tuple: (g, a) where g is gas phase and a is aqueous phase concentration

    Raises:
        ValueError: if HenryC is not positive (a dimensionless Henry's constant
            must be > 0; non-positive values are unphysical and HenryC == -1
            also causes division by zero)
    """
    if HenryC <= 0:
        raise ValueError(
            f"Henry's constant must be positive, got {HenryC}")
    g = totC_vec / (1 + HenryC)
    a = totC_vec - g
    return g, a


def _checked(value, name, allow_zero=False):
    """Return a float array after checking its type and range."""
    arr = np.asarray(value)
    if arr.size == 0 or arr.dtype.kind not in ('i', 'u', 'f'):
        raise ValueError(f"{name} must contain real numbers, got {value}")
    value = arr.astype(float, copy=False)
    in_range = value >= 0 if allow_zero else value > 0
    if not np.all(in_range & (value < np.inf)):
        kind = 'non-negative' if allow_zero else 'positive'
        raise ValueError(f"{name} must be {kind} and finite, got {value}")
    return value


def solve_partition_equilibrium(c_aq, c_gas, Hcc, theta_aq=1.0, theta_gas=1.0):
    """Partition two phases while conserving bulk mass at each node.

    Args:
        c_aq: Aqueous concentration per unit volume of water.
        c_gas: Gas or sorbed concentration per unit volume of that phase.
        Hcc: Dimensionless equilibrium constant, C_aq / C_gas.
        theta_aq: Dimensionless aqueous volume fraction.
        theta_gas: Dimensionless gas or sorbed volume fraction.

    Each argument may be a scalar or a broadcastable array-like object.
    The conserved concentration per unit bulk volume is
    theta_aq * c_aq + theta_gas * c_gas.

    Returns:
        tuple: Equilibrated (aqueous, gas or sorbed) concentrations.

    Raises:
        ValueError: If inputs cannot be broadcast, Hcc or theta_aq is not
            positive and finite, or theta_gas is not non-negative and finite.
    """
    Hcc = _checked(Hcc, "Henry's constant")
    theta_aq = _checked(theta_aq, 'theta_aq')
    theta_gas = _checked(theta_gas, 'theta_gas', allow_zero=True)
    c_aq = np.asarray(c_aq, dtype=float)
    c_gas = np.asarray(c_gas, dtype=float)
    ratio = theta_gas / theta_aq
    total = c_aq + ratio * c_gas
    gas = total / (ratio + Hcc)
    # Subtract the gas share to retain the balance and the equal-volume
    # arithmetic of solve_henry_law.
    return total - ratio * gas, gas
