"""Concentration-form theta transport on explicitly supplied Column nodes."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import diags

from porousmedialab import desolver


_FIXED = desolver.BoundaryConditionType.DIRICHLET
_NEUMANN = desolver.BoundaryConditionType.NEUMANN


@dataclass(frozen=True)
class FaceRates:
    conductance: np.ndarray
    diffusion: np.ndarray
    velocity: np.ndarray
    q: np.ndarray
    pe_right: np.ndarray
    pe_left: np.ndarray
    boundary_pe: tuple[float, float]
    adverse: np.ndarray


def _boundary_adverse(kind, inward):
    if kind is _FIXED:
        return 0.0
    return max(0.0, inward if kind is _NEUMANN else -inward)


def _active_adverse(q, kinds):
    top, bottom = kinds
    right, left = np.maximum(0, q[1:]), np.maximum(0, -q[:-1])
    if top is _FIXED:
        right[0] = 0.0
    if bottom is _FIXED:
        left[-1] = 0.0
    return np.maximum(right, left) + 0.0


def face_rates(grid, capacity, D, w, kinds, width):
    capacity, velocity, D = desolver._validate_transport_inputs(
        capacity, D, w, width, grid.h[0], grid.x.size)
    K = desolver._face_conductance(capacity, D)
    with np.errstate(over='ignore', under='ignore', divide='ignore', invalid='ignore'):
        q = capacity * velocity
        G = K / grid.h
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(G)) or np.any(G <= 0):
            raise ValueError("Explicit-grid transport face rates must be finite with positive diffusion")
        boundary_q = np.array([_boundary_adverse(kinds[0], q[0]), _boundary_adverse(kinds[1], -q[-1])])
        boundary_pe = tuple(map(float, boundary_q / G[[0, -1]]))
        adverse = _active_adverse(q, kinds)
        adverse[0] = max(adverse[0], boundary_q[0])
        adverse[-1] = max(adverse[-1], boundary_q[1])
        return FaceRates(K, G, velocity, q, q[1:] / G, -q[:-1] / G, boundary_pe, adverse)


def _face_coefficients(rates, beta):
    q = rates.q
    a, b = q[:-1] / 2, q[1:] / 2
    if beta is not None:
        a[beta] = np.maximum(q[:-1][beta], 0)
        b[beta] = np.minimum(q[1:][beta], 0)
    return rates.diffusion + a, b - rates.diffusion


def _loss_diagonals(grid, L, R, q, kinds, width, exchange):
    loss = np.r_[L, 0.0] - np.r_[0.0, R]
    lower, upper = -L, R.copy()
    active = np.ones(loss.size, dtype=bool)
    for node, kind, inward, neighbour in ((0, kinds[0], q[0], upper),
                                          (-1, kinds[1], -q[-1], lower)):
        if kind is _FIXED:
            loss[node] = neighbour[node] = 0.0
            active[node] = False
        elif kind is _NEUMANN:
            loss[node] -= inward
    scale = np.divide(width, grid.volumes, out=np.zeros_like(loss), where=active)
    lower *= scale[1:]
    upper *= scale[:-1]
    loss *= scale
    if exchange is not None:
        loss += width * exchange
    return lower, loss, upper


def assemble(grid, capacity, rates, kinds, width, exchange, lam, advection):
    beta = desolver._face_upwind_mask(advection, rates.pe_right, rates.pe_left, rates.boundary_pe)
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        L, R = _face_coefficients(rates, beta)
        if not (np.isfinite(L).all() and np.isfinite(R).all()):
            raise ValueError("Explicit-grid transport face coefficients must be finite")
        lower, loss, upper = _loss_diagonals(grid, L, R, rates.q, kinds, width, exchange)
        AL = diags((lam * lower, capacity + lam * loss, lam * upper), (-1, 0, 1), format='csr')
        mu = 1 - lam
        AR = diags((-mu * lower, capacity - mu * loss, -mu * upper), (-1, 0, 1), format='csr')
    if not (np.all(np.isfinite(AL.data)) and np.all(np.isfinite(AR.data))):
        raise ValueError("Explicit-grid transport matrix entries must be finite")
    return AL, AR, beta, L, R


def budget_coefficients(grid, capacity, q, L, R, exchange):
    m = grid.volumes * capacity
    coefs = (L[0], R[0], L[-1], R[-1], q[0], q[-1], m[0], m[-1])
    if exchange is not None:
        coefs += (grid.volumes * exchange,)
    return coefs


def diagnostics(grid, AL, AR, capacity, rates, kinds, width, beta, exchange_number,
                lam, advection):
    top, bottom = kinds
    active_right = slice(int(top is _FIXED), None)
    active_left = slice(None, grid.h.size - int(bottom is _FIXED))
    peclet = max(float(np.max(rates.pe_right[active_right], initial=0.0)),
                 float(np.max(rates.pe_left[active_left], initial=0.0)))
    anti_diffusive, nonpositive = desolver._boundary_diagnostics(AL, top, bottom, rates.boundary_pe, beta)
    with np.errstate(over='ignore', divide='ignore'):
        tolerance = desolver._PECLET_TOL * abs(width) * rates.diffusion
        m_matrix = desolver._is_transport_m_matrix(
            AL, (tolerance / grid.volumes[1:], tolerance / grid.volumes[:-1]))
        w = rates.velocity
        courant = width * float(np.max(np.maximum(abs(w[:-1]), abs(w[1:])) / grid.h))
    return desolver.TransportDiagnostics(
        peclet=peclet + 0.0, courant=courant, fourier=float(np.max(1 - AR.diagonal() / capacity)),
        boundary_peclet=rates.boundary_pe, anti_diffusive=anti_diffusive,
        nonpositive_diagonal=nonpositive, _boundary_kinds=kinds, loses_positivity=not m_matrix,
        exchange_number=exchange_number, time_weight=lam, advection=advection,
        upwind_faces=int(np.count_nonzero(beta)))


def spacing_caps(rates):
    with np.errstate(over='ignore'):
        return 2 * np.divide(rates.conductance, rates.adverse,
                             out=np.full_like(rates.conductance, np.inf), where=rates.adverse > 0)


def spacing_advice(grid, rates):
    with np.errstate(over='ignore'):
        face = np.argmax(rates.adverse / rates.diffusion)
    cap = spacing_caps(rates)[face]
    return (f" Suggested spacing <= {cap:.4g} near x = {grid.faces[face]:.4g} "
            f"(current spacing = {grid.h[face]:.4g}), or advection='auto'.")


def diffusion_number(grid, capacity, G, width):
    with np.errstate(over='ignore', divide='ignore'):
        incident = np.r_[G, 0.0] + np.r_[0.0, G]
        return float(width / 2 * np.max(incident / (capacity * grid.volumes)))


def _boundary_forcing(grid, capacity, fixed, values, end, width, lam):
    forcing, pins = [], []
    for node, pinned, old, new in zip((0, -1), fixed, values, end):
        if pinned:
            forcing.append(0.0)
            pins.append(capacity[node] * (old if new is None else new))
        else:
            mean = desolver._flux_time_mean(old, new, False, lam)
            forcing.append(width / grid.volumes[node] * mean if mean else 0.0)
    if not np.isfinite(forcing + pins).all():
        raise ValueError("Explicit-grid boundary forcing must be finite")
    return forcing


def _exchange_forcing(exchange, width, c0bar, forcing):
    if exchange is None:
        return None
    source = (width * exchange) * c0bar
    if (not np.isfinite(source).all()
            or not np.isfinite(source[[0, -1]] + forcing).all()):
        raise ValueError("Explicit-grid exchange forcing must be finite")
    return source


def apply_boundary_values(grid, AR, profile, kinds, values, capacity, width, *, rhs=True,
                          out=None, end=None, lam=0.5, exchange=None, c0bar=0.0):
    top_fixed, bottom_fixed = fixed = tuple(kind is _FIXED for kind in kinds)
    for node, pinned, value in zip((0, -1), fixed, values):
        if pinned:
            profile[node] = value
    if not rhs:
        return profile, None
    end = (None, None) if end is None else end
    with np.errstate(over='ignore', invalid='ignore'):
        forcing = _boundary_forcing(grid, capacity, fixed, values, end, width, lam)
        source = _exchange_forcing(exchange, width, c0bar, forcing)
        B = AR @ profile
        B[0] += forcing[0]
        B[-1] += forcing[-1]
        if source is not None:
            B += source
        desolver._set_dirichlet_rhs(B, capacity, end, top_fixed, bottom_fixed)
    if not np.isfinite(B).all():
        raise FloatingPointError("Explicit-grid transport right-hand side must be finite")
    if out is not None:
        out[:] = B
        B = out
    return profile, B
