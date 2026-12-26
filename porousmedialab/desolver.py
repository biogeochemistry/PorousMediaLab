import ast
import collections
import enum
import warnings
from dataclasses import dataclass, field
from functools import partial
from graphlib import TopologicalSorter

import numexpr as ne
import numpy as np
from scipy.linalg import solve_banded
from scipy.sparse import csr_array, csr_matrix, eye, kron
from scipy.sparse import linalg
from scipy.sparse import spdiags
from scipy.integrate import BDF, ode, solve_ivp

try:
    from scipy.sparse._sparsetools import csr_matvec as _csr_matvec
except ImportError:
    _csr_matvec = None

# Concentration clipping bounds applied inside generated ODE/rate functions to
# keep values within a numerically safe range and avoid overflow/underflow.
CONCENTRATION_CLIP_MIN = 1e-16
_TRACE = 1e-75  # a used-up species: stored minimum, read in comparisons and safe divisors, see _argument_floor
CONCENTRATION_CLIP_MAX = 1e+16
_SCIPY_RTOL = 1e-3
_SCIPY_ATOL = 1e-6
_PECLET_TOL = 1e-12
_PECLET_LIMIT = 2 * (1 + _PECLET_TOL)
_CSR_INDEX_DTYPES = (np.dtype('int32'), np.dtype('int64'))
_FLOAT64_DTYPE = np.dtype('float64')
# solve_ivp methods selectable through Lab.scipy_method. LSODA is the default.
_SCIPY_METHODS = ('LSODA', 'BDF', 'Radau', 'RK45', 'RK23', 'DOP853')


def expression_namespace(constants=None):
    """Build the namespace for generated expressions.

    Pass the generator's constants when they contain arrays or non-finite
    numeric values.
    """
    return {
        '_pml_constants': dict(constants or {}),
        'np': np,
        'ne': ne,
        'exp': np.exp,
        'log': np.log,
        'log10': np.log10,
        'sqrt': np.sqrt,
        'sin': np.sin,
        'cos': np.cos,
        'tan': np.tan,
        'abs': np.abs,
        'where': np.where,
        '__builtins__': {'len': len, 'range': range},
    }


class InvalidBoundaryConditionError(ValueError):
    """Raised when an invalid boundary condition type is provided."""
    pass


class BoundaryConditionType(enum.Enum):
    """Boundary-condition kinds for the transport solver.

    Flux values are positive into the column at both ends. DIRICHLET fixes
    the concentration. NEUMANN prescribes the diffusive flux and lets
    advection carry the boundary concentration across the boundary. A value
    of zero gives a zero gradient. DANCKWERTS prescribes the sum of diffusive
    and advective fluxes. A value of zero closes the boundary.

    Face Peclet numbers above 2 allow central advection to oscillate.
    With uniform porosity this threshold is |w|*dx/D > 2. Above a
    boundary Peclet of 2, a Neumann inlet or a Danckwerts outlet (even
    a closed one) is anti-diffusive and the solution can grow.
    TransportStabilityWarning reports these risks. Use Danckwerts at
    inlets. Courant informs temporal resolution. The Fourier diagnostic
    should stay at or below 1 to keep the explicit diagonal non-negative.
    """
    DIRICHLET = 'dirichlet'
    NEUMANN = 'neumann'
    DANCKWERTS = 'danckwerts'


class NumericalStabilityWarning(UserWarning):
    """A discretization can leave its numerical stability region."""


class ReactionStepWarning(NumericalStabilityWarning):
    """An explicit reaction step exceeds the estimated stability region."""


class TransportStabilityWarning(NumericalStabilityWarning):
    """Transport can lose implicit positivity or exhibit boundary growth."""


@dataclass(frozen=True)
class TransportDiagnostics:
    """Checks for the assembled theta-method matrices and chosen face stencil."""

    peclet: float  # Largest directional face Peclet over active rows.
    courant: float  # Maximum absolute Courant number.
    fourier: float  # Largest normalized explicit diagonal loss.
    boundary_peclet: tuple  # Top and bottom, zero for inactive directions.
    anti_diffusive: tuple  # Boundary names with negative transport diagonal.
    nonpositive_diagonal: tuple  # Boundary names with AL diagonal <= 0.
    loses_positivity: bool  # AL fails the nonsingular M-matrix check.
    _boundary_kinds: tuple = field(default=(None, None), repr=False)
    exchange_number: float = 0.0  # Maximum alpha*dt over active rows.

    time_weight: float = 0.5
    advection: str = 'central'
    upwind_faces: int = 0

    def message(self, species=None):
        """Return warning text for implicit positivity loss or boundary growth."""
        if not (self.loses_positivity or self.anti_diffusive):
            return None
        prefix = "Transport" if species is None else f"Transport for species {species!r}"
        if self.loses_positivity:
            parts = [f"{prefix} loses implicit positivity."]
        else:
            parts = [f"{prefix} has anti-diffusive boundary growth risk."]
        if self.advection == 'central' and self.peclet > _PECLET_LIMIT:
            parts.append(
                f"The face Peclet number reaches {self.peclet:.6g} (> 2), so central "
                "advection can oscillate and give negative concentrations. "
                "Refine the grid until the face Peclet number is at most 2.")
        elif self.loses_positivity:
            parts.append("The implicit tridiagonal matrix fails the M-matrix check. Reduce dt.")
        parts.extend(self._boundary_messages())
        for boundary in self.nonpositive_diagonal:
            parts.append(f"The {boundary} boundary row has a non-positive implicit diagonal. "
                         "Reduce dt.")
        parts.append(
            f"(Courant |w|*dt/dx = {self.courant:.6g}, "
            f"effective Fourier number = {self.fourier:.6g}. "
            f"{_time_scheme_name(self.time_weight)} is stable at any dt for pure diffusion.)")
        return " ".join(parts)

    def _boundary_messages(self):
        for boundary, peclet, kind in zip(
                ('top', 'bottom'), self.boundary_peclet, self._boundary_kinds):
            if boundary in self.anti_diffusive:
                yield _anti_diffusive_message(boundary, peclet, kind)
            elif ((self.time_weight, self.advection) != (0.5, 'central')
                  and self.loses_positivity and kind is BoundaryConditionType.NEUMANN
                  and peclet > 0):
                yield (f"The {boundary} 'neumann' inlet advects its own concentration into "
                       "the column. Use 'danckwerts' at inlets.")


def _time_scheme_name(lam):
    return {0.5: "Crank-Nicolson", 1.0: "Backward Euler"}.get(
        lam, f"The theta-method with time_weight={lam:.6g}")


def _anti_diffusive_message(boundary, peclet, kind):
    explanation = f"is anti-diffusive (boundary Peclet {peclet:.6g} > 2) and the solution can grow."
    if kind is BoundaryConditionType.NEUMANN:
        return f"The {boundary} 'neumann' inlet row {explanation} Use 'danckwerts' at inlets."
    if kind is BoundaryConditionType.DANCKWERTS:
        return f"The {boundary} 'danckwerts' outlet row {explanation} Refine dx near the outlet."
    return f"The {boundary} boundary row {explanation}"


def transport_diagnostics(AL, AR, phi, diff_coef, adv_coef, bc_top_type, bc_bot_type, dt, dx,
                          *, exchange_number=0.0, time_weight=0.5, advection='central'):
    """Return advection and time-step diagnostics for matrices from the same grid.

    The face Peclet number accounts for the harmonic face porosity and only
    uses entries in active rows. The Fourier number is max(1 - diag(AR)/phi),
    which reaches 1 when an explicit diagonal is zero. Courant and Fourier
    are informational. The implicit positivity flag tests AL for a
    nonsingular M-matrix, allowing roundoff at cancelled off-diagonals.
    Anti-diffusive boundaries can amplify concentration perturbations even
    when the implicit solve preserves positivity. Pass the same time_weight and
    advection that were used to build the matrices. Only central boundary
    faces contribute to the anti-diffusive boundary check.
    """
    lam, advection = _time_weight(time_weight), _advection(advection)
    N = AL.shape[0] if AL.shape else 0
    if AL.shape != (N, N) or AR.shape != (N, N):
        raise ValueError("AL and AR must have matching square shapes")
    if N < 2:
        raise ValueError(f"N must be an integer >= 2, got {N}")
    phi, w, diff_coef = _validate_transport_inputs(phi, diff_coef, adv_coef, dt, dx, N)
    top, bottom = _validate_bc_combination(bc_top_type, bc_bot_type)
    pe_up, pe_lo, advective_peclet, face_scale, coupling_tol = (
        _transport_peclet(phi, w, diff_coef, dt, dx))
    boundary_pe = _boundary_peclet(top, bottom, advective_peclet, face_scale)
    beta = _face_upwind_mask(advection, pe_up, pe_lo, boundary_pe)
    # Dirichlet rows have no neighbour entry, including on a two-node grid.
    if top is BoundaryConditionType.DIRICHLET:
        pe_up = pe_up[1:]
    if bottom is BoundaryConditionType.DIRICHLET:
        pe_lo = pe_lo[:-1]
    peclet = max(float(np.max(pe_up, initial=0.0)), float(np.max(pe_lo, initial=0.0)))
    anti_diffusive, nonpositive = _boundary_diagnostics(AL, top, bottom, boundary_pe, beta)
    return TransportDiagnostics(
        peclet=peclet, courant=float(np.max(np.abs(w)) * dt / dx),
        fourier=float(np.max(1.0 - AR.diagonal() / phi)),
        boundary_peclet=boundary_pe, anti_diffusive=anti_diffusive,
        nonpositive_diagonal=nonpositive, _boundary_kinds=(top, bottom),
        loses_positivity=not _is_transport_m_matrix(AL, coupling_tol),
        exchange_number=exchange_number, time_weight=lam, advection=advection,
        upwind_faces=int(np.count_nonzero(beta)) if beta is not None else 0)


def _transport_peclet(phi, w, D, dt, dx):
    if np.ndim(D) == 0:
        face = _harmonic_porosity(phi)
        cell = w * dx / D
        upper = (phi[1:] / face) * cell[1:]
        lower = -(phi[:-1] / face) * cell[:-1]
        conductance = face * D
        advection = phi * cell
    else:
        face = conductance = _face_conductance(phi, D)
        advection = phi * w * dx
        upper, lower = advection[1:] / face, -advection[:-1] / face
    tolerance = _PECLET_TOL * (conductance * abs(dt) / dx / dx)
    return upper, lower, advection, face, tolerance


def _boundary_peclet(top, bottom, advective_peclet, phi_face):
    result = []
    for kind, node, inward in ((top, 0, 1), (bottom, -1, -1)):
        if kind is BoundaryConditionType.DIRICHLET:
            result.append(0.0)
            continue
        sigma = 1 if kind is BoundaryConditionType.DANCKWERTS else -1
        pe = float(-sigma * inward * advective_peclet[node] / phi_face[node])
        result.append(max(pe, 0.0))
    return tuple(result)


def _face_upwind_mask(advection, pe_up, pe_lo, boundary_pe):
    if advection == 'central':
        return None
    if advection == 'upwind':
        return np.ones(pe_up.shape, dtype=bool)
    beta = (pe_up > _PECLET_LIMIT) | (pe_lo > _PECLET_LIMIT)
    beta[0] |= boundary_pe[0] > _PECLET_LIMIT
    beta[-1] |= boundary_pe[-1] > _PECLET_LIMIT
    return beta if np.any(beta) else None


def _boundary_diagnostics(AL, top, bottom, boundary_pe, beta):
    anti_diffusive, nonpositive = [], []
    for name, kind, node, pe in zip(('top', 'bottom'), (top, bottom), (0, -1), boundary_pe):
        if kind is BoundaryConditionType.DIRICHLET:
            continue
        if pe > _PECLET_LIMIT and (beta is None or not beta[node]):
            anti_diffusive.append(name)
        if AL[node, node] <= 0:
            nonpositive.append(name)
    return tuple(anti_diffusive), tuple(nonpositive)


def _is_transport_m_matrix(AL, coupling_tol):
    """A tridiagonal Z-matrix is a nonsingular M-matrix iff its Thomas pivots are positive."""
    lower = AL.diagonal(-1)
    upper = AL.diagonal(1)
    lower_tol, upper_tol = coupling_tol if isinstance(coupling_tol, tuple) else (coupling_tol, coupling_tol)
    if np.any(lower > lower_tol) or np.any(upper > upper_tol):
        return False
    # Treat roundoff at Pe = 2 as zero before checking the pivots.
    lower = np.minimum(lower, 0)
    upper = np.minimum(upper, 0)
    diagonal = AL.diagonal()
    pivot = diagonal[0]
    for subdiag, diag, superdiag in zip(lower, diagonal[1:], upper):
        if not np.isfinite(pivot) or pivot <= 0:
            return False
        pivot = diag - (subdiag / pivot) * superdiag
    return bool(np.isfinite(pivot) and pivot > 0)


def _warn_if_unstable(diagnostics, species=None, stacklevel=3, *, advice=None):
    message = diagnostics.message(species)
    lam, number = diagnostics.time_weight, diagnostics.exchange_number
    explicit = 1 - lam
    if explicit * number > 1:
        scheme = "Crank-Nicolson exchange" if lam == 0.5 else f"Exchange with time_weight={lam:.6g}"
        exchange_message = (
            f"exchange number {number:.3g} exceeds {1 / explicit:.3g}: "
            f"{scheme} changes the sign of C - C0; reduce dt or use time_weight=1.0")
        message = f"{message} {exchange_message}" if message else exchange_message
    if message is not None:
        warnings.warn(message + (advice or ""), TransportStabilityWarning, stacklevel=stacklevel)


# Case-insensitive boundary-condition strings and their canonical kinds.
_BC_ALIASES = {
    'dirichlet': BoundaryConditionType.DIRICHLET,
    'constant': BoundaryConditionType.DIRICHLET,
    'neumann': BoundaryConditionType.NEUMANN,
    'flux': BoundaryConditionType.NEUMANN,
    'danckwerts': BoundaryConditionType.DANCKWERTS,
    'total_flux': BoundaryConditionType.DANCKWERTS,
}


def _parse_bc_type(value, descriptor):
    """Resolve a boundary-condition type string to a BoundaryConditionType.

    Arguments:
        value: boundary condition type ('dirichlet', 'constant', 'neumann',
            'flux', 'danckwerts', or 'total_flux'), matched case-insensitively.
        descriptor: boundary name used in the error message, e.g.
            'top boundary' or 'bottom boundary'.

    Returns:
        The matching BoundaryConditionType member.

    Raises:
        InvalidBoundaryConditionError: if value is not a recognized type.
    """
    canonical = _BC_ALIASES.get(str(value).lower())
    if canonical is None:
        valid_types = ', '.join(repr(name) for name in _BC_ALIASES)
        raise InvalidBoundaryConditionError(
            f"Invalid {descriptor} condition type: '{value}'. "
            f"Valid types are: {valid_types}"
        )
    return canonical


def _validate_bc_combination(bc_top_type, bc_bot_type):
    """Validate and canonicalize a (top, bottom) boundary-condition pair.

    The top boundary is parsed first so an invalid top type is reported before
    an invalid bottom type, preserving the original error precedence.

    Returns:
        Tuple ``(top, bottom)`` of BoundaryConditionType members.

    Raises:
        InvalidBoundaryConditionError: if either type is not recognized.
    """
    top = _parse_bc_type(bc_top_type, "top boundary")
    bot = _parse_bc_type(bc_bot_type, "bottom boundary")
    return top, bot


_INFLOW_CONCENTRATION = 'inflow_concentration'
_WATER_FLOW_LAM = 0.5


def _parse_water_flow_bc(value, descriptor):
    if isinstance(value, str) and value.lower() == _INFLOW_CONCENTRATION:
        return _INFLOW_CONCENTRATION
    return _parse_bc_type(value, descriptor)


def _water_flow_bc_kinds(top, bottom):
    return (_parse_water_flow_bc(top, "top boundary"),
            _parse_water_flow_bc(bottom, "bottom boundary"))


def _water_flow_conductance(theta, D, spacing):
    D = _uniform_diffusion(D)
    if np.ndim(D) == 0:
        return D * _harmonic_porosity(theta) / spacing
    return _face_conductance(theta, D[:, None]) / spacing


def _water_flow_weight(q, advection):
    return (q >= 0).astype(float) if advection == 'upwind' else 0.5


def _inflow_outflow_alpha(inward, at_top):
    """Retain solute during top evaporation and export it during bottom drainage."""
    return 0.0 if at_top else np.minimum(inward, 0.0)


def _water_flow_boundary_alpha(kind, inward, at_top):
    if kind is BoundaryConditionType.NEUMANN:
        return inward
    if kind == _INFLOW_CONCENTRATION:
        return _inflow_outflow_alpha(inward, at_top)
    return 0.0


def _water_flow_boundary_row(band, rhs, start, row, kind, value, inward, tau, lam):
    if kind is BoundaryConditionType.DIRICHLET:
        band[1, row], rhs[row] = 1.0, value
        if row == 0:
            band[0, 1] = 0.0
        else:
            band[2, -2] = 0.0
        return
    alpha = _water_flow_boundary_alpha(kind, inward, row == 0)
    beta = value
    if kind == _INFLOW_CONCENTRATION:
        beta = inward * value if inward > 0 else 0.0
    band[1, row] -= lam * tau * alpha
    rhs[row] += tau * ((1 - lam) * alpha * start[row] + beta)


def _water_flow_advective_amount(kind, inward, at_top, value, mean, tau):
    if kind == _INFLOW_CONCENTRATION:
        if inward > 0:
            return -tau * inward * value
        inward = _inflow_outflow_alpha(inward, at_top)
    return -tau * inward * mean


def _water_flow_ledger(C, start, solved, m0, m1, explicit_flux, cu1, cd1,
                       boundaries, tau, lam):
    amounts = []
    for row, kind, value, inward in boundaries:
        at_top = row == 0
        face, left, right, sign = (0, 0, 1, -1) if at_top else (-1, -2, -1, 1)
        implicit_flux = cu1[face] * solved[left] + cd1[face] * solved[right]
        flux = (1 - lam) * explicit_flux[face] + lam * implicit_flux
        change = m1[row] * solved[row] - m0[row] * C[row]
        mean = (1 - lam) * start[row] + lam * solved[row]
        amounts.extend((-change + sign * tau * flux,
                        _water_flow_advective_amount(kind, inward, at_top, value, mean, tau)))
    return tuple(amounts)


def _water_flow_window(C, volume, storage0, storage1, G0, G1, q, tau, kinds,
                       values, advection, lam=_WATER_FLOW_LAM):
    """Solve one amount-form transport window and return the realised outward amounts."""
    top, bottom = kinds
    v_top, v_bottom = values
    start = C.copy()
    if top is BoundaryConditionType.DIRICHLET:
        start[0] = v_top
    if bottom is BoundaryConditionType.DIRICHLET:
        start[-1] = v_bottom

    inner_q = q[1:-1]
    weight = _water_flow_weight(inner_q, advection)
    adv_left, adv_right = inner_q * weight, inner_q * (1 - weight)
    cu0, cd0 = adv_left + G0, adv_right - G0
    cu1, cd1 = adv_left + G1, adv_right - G1
    m0, m1 = volume * storage0, volume * storage1
    implicit_dt, explicit_dt = lam * tau, (1 - lam) * tau
    band = np.zeros((3, C.size))
    band[1] = m1
    band[1, :-1] += implicit_dt * cu1
    band[0, 1:] = implicit_dt * cd1
    band[2, :-1] = -implicit_dt * cu1
    band[1, 1:] -= implicit_dt * cd1
    explicit_flux = cu0 * start[:-1] + cd0 * start[1:]
    rhs = m0 * start
    rhs[:-1] -= explicit_dt * explicit_flux
    rhs[1:] += explicit_dt * explicit_flux

    boundaries = ((0, top, v_top, q[0]), (-1, bottom, v_bottom, -q[-1]))
    for row, kind, value, inward in boundaries:
        _water_flow_boundary_row(band, rhs, start, row, kind, value, inward, tau, lam)
    if not (np.all(np.isfinite(band)) and np.all(np.isfinite(rhs))):
        raise ValueError("Nonfinite water-flow system")
    solved = solve_banded((1, 1), band, rhs, check_finite=False)
    if not np.all(np.isfinite(solved)):
        raise ValueError("Nonfinite water-flow solution")
    if top is BoundaryConditionType.DIRICHLET:
        solved[0] = v_top
    if bottom is BoundaryConditionType.DIRICHLET:
        solved[-1] = v_bottom
    amounts = _water_flow_ledger(C, start, solved, m0, m1, explicit_flux, cu1, cd1,
                                 boundaries, tau, lam)
    if not np.all(np.isfinite(amounts)):
        raise ValueError("Nonfinite water-flow boundary exchange")
    return solved, amounts


def _water_flow_diagonal(cu, cd):
    diagonal = np.empty((cu.shape[0] + 1, cu.shape[1]))
    diagonal[:-1] = cu
    diagonal[-1] = 0.0
    diagonal[1:] -= cd
    return diagonal


def _water_flow_pivot_failure(diagonal, lower, upper, tolerance):
    failed = np.any((lower > tolerance) | (upper > tolerance), axis=0)
    lower = np.minimum(lower, 0)
    upper = np.minimum(upper, 0)
    pivot = diagonal[0]
    for subdiag, diag, superdiag in zip(lower, diagonal[1:], upper):
        valid = np.isfinite(pivot) & (pivot > 0)
        failed |= ~valid
        pivot = diag - (subdiag / np.where(valid, pivot, 1)) * superdiag
    return failed | ~np.isfinite(pivot) | (pivot <= 0)


def _water_flow_diagnostics(flow, D, kinds, advection):
    """Return one warning message if a window loses positivity or has boundary growth."""
    D = _validated_diffusion(D, flow.theta.shape[0])
    if flow.q.shape[1] == 0:
        return None
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        message = _water_flow_diagnostic_message(flow, D, kinds, advection)
    if message is None:
        return None
    advice = "Refine dx." if advection == 'upwind' else "Use advection='upwind' or refine dx."
    return f"{message} {advice}"


def _water_flow_diagnostic_message(flow, D, kinds, advection):
    q = flow.q[1:-1]
    spacing = np.diff(flow.x)[:, None]
    G0 = _water_flow_conductance(flow.theta[:, :-1], D, spacing)
    G1 = _water_flow_conductance(flow.theta[:, 1:], D, spacing)
    weight = _water_flow_weight(q, advection)
    cu, cd = q * weight + G1, q * (1 - weight) - G1
    loss0 = _water_flow_diagonal(q * weight + G0, q * (1 - weight) - G0)
    loss1 = _water_flow_diagonal(cu, cd)
    pe_upper = np.maximum(q, 0.0) / G1
    pe_lower = np.maximum(-q, 0.0) / G1
    inward = (flow.q[0], -flow.q[-1])
    growth = []
    for row, kind, flux in zip((0, -1), kinds, inward):
        if kind is BoundaryConditionType.DIRICHLET:
            (cd if row == 0 else cu)[row] = 0.0
            (pe_upper if row == 0 else pe_lower)[row] = 0.0
            loss0[row] = loss1[row] = 0.0
            growth.append(np.zeros_like(flux, dtype=bool))
        else:
            alpha = _water_flow_boundary_alpha(kind, flux, row == 0)
            loss0[row] -= alpha
            loss1[row] -= alpha
            offset = _neumann_inflow_accumulation(flow, row, kind, flux)
            growth.append((loss0[row] + offset < -_PECLET_TOL * (G0[row] + offset))
                          | (loss1[row] + offset < -_PECLET_TOL * (G1[row] + offset)))
    return _summarize_water_flow_diagnostics(
        flow, loss0, loss1, cu, cd, G1, growth, np.maximum(pe_upper, pe_lower))


def _neumann_inflow_accumulation(flow, row, kind, inward):
    if kind is not BoundaryConditionType.NEUMANN:
        return 0.0
    # Water added at the boundary concentration fills new storage. Correct
    # the growth indicator only. The implicit pivot test uses the actual AL.
    accumulation = flow.volume[row] * np.diff(flow.storage[row]) / np.diff(flow.time)
    return np.where(inward > 0, np.maximum(accumulation, 0.0), 0.0)


def _summarize_water_flow_diagnostics(flow, loss0, loss1, cu, cd, G1, growth, face_pe):
    tau = np.diff(flow.time)
    half_dt = _WATER_FLOW_LAM * tau
    volume = flow.volume[:, None]
    m0, m1 = volume * flow.storage[:, :-1], volume * flow.storage[:, 1:]
    diagonal = m1 + half_dt * loss1
    failed = _water_flow_pivot_failure(diagonal, -half_dt * cu, half_dt * cd,
                                       _PECLET_TOL * half_dt * G1)
    risky = failed | growth[0] | growth[1]
    if not np.any(risky):
        return None
    pe = np.max(face_pe, axis=0)
    courant = tau * np.max(np.abs(flow.q), axis=0) / np.min(m0, axis=0)
    diagonal_loss = np.max(half_dt * loss0 / m0, axis=0)
    score = np.maximum.reduce((pe / 2, courant, diagonal_loss))
    window = int(np.argmax(np.where(risky, np.nan_to_num(score, nan=np.inf), -np.inf)))
    sides = ', '.join(side for side, risk in zip(('top', 'bottom'), growth) if risk[window])
    if sides and not failed[window]:
        risk = f'boundary growth ({sides})'
    elif sides:
        risk = f'implicit positivity loss and boundary growth ({sides})'
    else:
        boundary_failures = ((cd[0] > _PECLET_TOL * G1[0]) | (diagonal[0] <= 0),
                             (-cu[-1] > _PECLET_TOL * G1[-1]) | (diagonal[-1] <= 0))
        side = ', '.join(name for name, mask in zip(('top', 'bottom'), boundary_failures)
                         if mask[window])
        risk = f"implicit positivity loss ({side or 'interior or coupled rows'})"
    return (f"window {window} (step {window + 1}) has {risk}. "
            f"Face Peclet {pe[window]:.6g}, Courant {courant[window]:.6g}, "
            f"explicit diagonal loss {diagonal_loss[window]:.6g}.")


def _validated_diffusion(D, N, *, legacy_errors=False):
    message = ("Diffusion coefficient must be a positive finite real scalar "
               f"or a length-N array (N={N})")
    try:
        values = np.asarray(D)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(message) from None
    if legacy_errors and values.ndim == 0:
        message = f"Diffusion coefficient must be positive and finite, got {D}"
    if values.shape not in ((), (N,)) or values.dtype.kind not in 'iuf':
        raise ValueError(message)
    with np.errstate(over='ignore', under='ignore'):
        values = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError(message)
    return values if values.ndim else D


def _canonical_diffusion(D, N):
    validated = _validated_diffusion(D, N)
    if np.ndim(validated) == 0:
        return validated[()] if isinstance(validated, np.ndarray) else validated
    values = validated.copy()
    values.flags.writeable = False
    return values


def _uniform_diffusion(D):
    if np.isscalar(D):
        return D
    values = np.asarray(D)
    if values.ndim == 0:
        return D
    return values[0] if np.all(values == values[0]) else values


def _harmonic_porosity(theta):
    left, right = theta[:-1], theta[1:]
    return 2 * left * (right / (left + right))


def _face_conductance(theta, D):
    with np.errstate(over='ignore', under='ignore', invalid='ignore', divide='ignore'):
        if np.ndim(D) == 0:
            K = _harmonic_porosity(theta) * D
        else:
            K = _variable_face_conductance(theta, D)
    if not np.all(np.isfinite(K)) or np.any(K <= 0):
        raise ValueError("Diffusive face conductance must be positive and finite")
    return K


def _variable_face_conductance(theta, D):
    left, right = theta[:-1], theta[1:]
    D_left, D_right = np.broadcast_arrays(D[:-1], D[1:])
    equal = np.broadcast_to(D_left == D_right, left.shape)
    K = np.empty_like(left)
    left_D, right_D = np.broadcast_to(D_left, left.shape), np.broadcast_to(D_right, right.shape)
    lo, hi = left[equal], right[equal]
    K[equal] = (2 * lo * (hi / (lo + hi))) * left_D[equal]
    a, b = left[~equal] * left_D[~equal], right[~equal] * right_D[~equal]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    K[~equal] = lo / (0.5 + 0.5 * (lo / hi))
    return K


def _validate_transport_inputs(phi, diff_coef, adv_coef, dt, dx, N):
    if np.ndim(dx) != 0 or not np.isfinite(dx) or dx <= 0:
        raise ValueError(f"dx must be positive and finite, got {dx}")
    phi = np.asarray(phi, dtype=float)
    if phi.shape != (N,):
        raise ValueError(
            f"Porosity (phi) must be a 1-D array of length N={N}, got shape {phi.shape}")
    if not np.all(np.isfinite(phi)):
        raise ValueError("Porosity (phi) must be finite")
    if np.any(phi <= 0):
        raise ValueError("Porosity (phi) cannot contain zero or negative values")
    D = _uniform_diffusion(_validated_diffusion(diff_coef, N, legacy_errors=True))
    w = np.broadcast_to(np.asarray(adv_coef, dtype=float), phi.shape)
    if not np.all(np.isfinite(w)):
        raise ValueError("Advection coefficient must be finite")
    if np.ndim(dt) != 0 or not np.isfinite(dt):
        raise ValueError(f"dt must be a finite scalar, got {dt}")
    return phi, w, D


def _time_weight(value):
    numeric = isinstance(value, (int, float, np.integer, np.floating))
    if (not numeric or isinstance(value, (bool, np.bool_, np.timedelta64))
            or not 0.5 <= value <= 1.0):
        raise ValueError(f"time_weight must be a finite real number in [0.5, 1.0], got {value!r}")
    return float(value)


def _advection(value):
    if type(value) is not str or value not in ('central', 'upwind', 'auto'):
        raise ValueError(f"advection must be 'central', 'upwind' or 'auto', got {value!r}")
    return value


def _boundary_row(kind, phi_b, s_b, q_b, q_n, inward):
    """Return the diagonal and neighbour entries of AL, then AR.

    For flux boundaries, integrate the balance over a half cell and scale it
    by 2*dt/dx. The inner face carries harmonic-face diffusion, with
    s_b = phi_face*D*dt/dx**2, and central advection, with q = phi*w*dt/dx
    at the boundary (q_b) and neighbouring node (q_n). A Neumann boundary also
    advects the boundary node through the outer face. The inward direction is
    +1 at the top and -1 at the bottom.
    """
    if kind is BoundaryConditionType.DIRICHLET:
        return phi_b, 0, phi_b, 0
    advection = inward * q_b / 2
    if kind is BoundaryConditionType.NEUMANN:
        advection = -advection
    diagonal = s_b + advection
    neighbour = -s_b + inward * q_n / 2
    return phi_b + diagonal, neighbour, phi_b - diagonal, -neighbour


def create_template_AL_AR(phi, diff_coef, adv_coef, bc_top_type, bc_bot_type,
                          dt, dx, N, *, time_weight=0.5, advection='central'):
    """Build the theta-method matrices AL and AR for transport.

    The equation is d(phi*C)/dt = d/dx(phi*D*dC/dx - phi*w*C).
    Interior control volumes have width dx, and boundary control volumes
    have width dx/2. Dirichlet fixes the concentration, Neumann prescribes
    the diffusive flux, and Danckwerts prescribes the total flux.

    Args:
        phi (array-like): Length-N array with the porosity of each control
            volume, converted to float64 before assembly. Material interfaces
            lie on faces between nodes. For an interface at a node, supply
            the cell average at that node.
        diff_coef (float or array-like): Positive scalar or length-N diffusivity.
        adv_coef (float or array-like): Advection coefficient w, as a scalar
            or a length-N array.
        bc_top_type (str): Top boundary condition type.
        bc_bot_type (str): Bottom boundary condition type.
        dt (float): Time step.
        dx (float): Spatial step.
        N (int): Number of mesh nodes.
        time_weight (float): Implicit weight in [0.5, 1.0], from Crank-Nicolson
            to backward Euler.
        advection (str): 'central', donor-node 'upwind', or 'auto', which
            upwinds faces above the directional or boundary Peclet threshold.

    Returns:
        Tuple of CSR matrices (AL, AR).

    Raises:
        ValueError: If dx is not finite and positive, N is not an integer >= 2, phi has a shape
            other than (N,) or contains nonfinite or nonpositive values, or
            diff_coef is not a finite positive scalar or length-N array, or adv_coef or dt is nonfinite.
        InvalidBoundaryConditionError: If either boundary type is invalid.
    """
    lam, advection = _time_weight(time_weight), _advection(advection)
    args = (phi, diff_coef, adv_coef, bc_top_type, bc_bot_type, dt, dx)
    AL, AR = _assemble_AL_AR(*args, N, lam=lam, advection=advection)
    _warn_if_unstable(transport_diagnostics(AL, AR, *args, time_weight=lam, advection=advection))
    return AL, AR


def _assemble_AL_AR(phi, diff_coef, adv_coef, bc_top_type, bc_bot_type, dt, dx, N,
                    *, exchange=None, lam=0.5, advection='central'):
    AL, AR, _ = _assemble_operator(phi, diff_coef, adv_coef, bc_top_type, bc_bot_type,
                                   dt, dx, N, exchange=exchange, lam=lam, advection=advection)
    return AL, AR


def _assemble_operator(phi, diff_coef, adv_coef, bc_top_type, bc_bot_type, dt, dx, N,
                       *, exchange=None, lam=0.5, advection='central'):
    if not isinstance(N, (int, np.integer)) or N < 2:
        raise ValueError(f"N must be an integer >= 2, got {N}")
    phi, w, diff_coef = _validate_transport_inputs(phi, diff_coef, adv_coef, dt, dx, N)
    q = phi * w * dt / dx
    s_face = _face_conductance(phi, diff_coef) * dt / dx / dx
    top, bottom = _validate_bc_combination(bc_top_type, bc_bot_type)
    beta = _operator_mask(phi, w, diff_coef, dx, advection, top, bottom)
    if lam == 0.5 and beta is None:
        AL, AR = _assemble_cn_central(phi, q, s_face, top, bottom, N)
    else:
        AL, AR = _assemble_weighted(phi, q, s_face, top, bottom, N, lam, beta)
    if exchange is not None:
        loss = dt * exchange
        AL.setdiag(AL.diagonal() + lam * loss)
        AR.setdiag(AR.diagonal() - (1 - lam) * loss)
    return AL, AR, beta


def _operator_mask(phi, w, D, dx, advection, top, bottom):
    if advection == 'central':
        return None
    if advection == 'upwind':
        return np.ones(phi.size - 1, dtype=bool)
    pe_up, pe_lo, advective_peclet, face_scale, _ = _transport_peclet(phi, w, D, 1, dx)
    boundary_pe = _boundary_peclet(top, bottom, advective_peclet, face_scale)
    return _face_upwind_mask(advection, pe_up, pe_lo, boundary_pe)


def _assemble_cn_central(phi, q, s_face, top, bottom, N):
    # spdiags indexes by column. Column j couples to row j+1 through face
    # j+1/2 and to row j-1 through face j-1/2.
    s_lo = np.append(s_face, 0.0)
    s_up = np.insert(s_face, 0, 0.0)
    s_diagonal = _diffusion_diagonal(s_lo, s_up)
    AL = spdiags(
        [-s_lo / 2 - q / 4, phi + s_diagonal, -s_up / 2 + q / 4], [-1, 0, 1],
        N,
        N,
        format='csr')
    AR = spdiags(
        [s_lo / 2 + q / 4, phi - s_diagonal, s_up / 2 - q / 4], [-1, 0, 1], N, N,
        format='csr')

    AL[0, 0], AL[0, 1], AR[0, 0], AR[0, 1] = _boundary_row(
        top, phi[0], s_face[0], q[0], q[1], 1)
    AL[-1, -1], AL[-1, -2], AR[-1, -1], AR[-1, -2] = _boundary_row(
        bottom, phi[-1], s_face[-1], q[-1], q[-2], -1)
    return AL, AR


def _assemble_weighted(phi, q, s_face, top, bottom, N, lam, beta):
    """Assemble from one conservative rate per face, indexed by column."""
    a, b = q[:-1] / 2, q[1:] / 2
    if beta is not None:
        a[beta] = np.maximum(q[:-1][beta], 0)
        b[beta] = np.minimum(q[1:][beta], 0)
    lower = np.append(s_face + a, 0.0)
    upper = np.insert(s_face - b, 0, 0.0)
    diagonal = np.empty(N)
    diagonal[1:-1] = s_face[:-1] + s_face[1:]
    if beta is not None:
        diagonal[1:-1] += a[1:] - b[:-1]
    diagonal[0] = _boundary_loss(top, s_face[0], q[0], beta is not None and beta[0])
    diagonal[-1] = _boundary_loss(bottom, s_face[-1], -q[-1], beta is not None and beta[-1])
    upper[1] = 0 if top is BoundaryConditionType.DIRICHLET else 2 * upper[1]
    lower[-2] = 0 if bottom is BoundaryConditionType.DIRICHLET else 2 * lower[-2]
    mu = 1 - lam
    AL = spdiags([-lam * lower, phi + lam * diagonal, -lam * upper], [-1, 0, 1], N, N, format='csr')
    AR = spdiags([mu * lower, phi - mu * diagonal, mu * upper], [-1, 0, 1], N, N, format='csr')
    return AL, AR


def _boundary_loss(kind, diffusion, inward_q, upwind):
    if kind is BoundaryConditionType.DIRICHLET:
        return 0.0
    q = -inward_q if kind is BoundaryConditionType.NEUMANN else inward_q
    own = max(q, 0.0) if upwind else q / 2
    return 2 * (diffusion + own)


def _diffusion_diagonal(lower, upper):
    # Retain scalar rounding unless the pre-halving sum overflows.
    with np.errstate(over='ignore'):
        total = lower + upper
    if np.all(np.isfinite(total)):
        return total / 2
    return lower / 2 + upper / 2


@dataclass(frozen=True)
class BoundaryFlux:
    """Boundary exchange per unit bulk area, outward-positive at both ends."""

    top_flux: float | np.ndarray
    top_advective: float | np.ndarray
    bottom_flux: float | np.ndarray
    bottom_advective: float | np.ndarray

    @property
    def top_diffusive(self):
        return self.top_flux - self.top_advective

    @property
    def bottom_diffusive(self):
        return self.bottom_flux - self.bottom_advective


def _control_volume_weights(N, dx):
    weights = np.full(N, float(dx))
    weights[0] = weights[-1] = dx / 2
    return weights


def _boundary_budget_coefficients(phi, diff_coef, adv_coef, dx, *, exchange=None, beta=None):
    """Return the two inner face coefficients, outer advection and storage."""
    phi = np.asarray(phi, dtype=float)
    w = np.broadcast_to(np.asarray(adv_coef, dtype=float), phi.shape)
    top, top_next, bottom_prev, bottom = map(float, (phi[0], phi[1], phi[-2], phi[-1]))
    q_top = top * float(w[0])
    q_bottom = bottom * float(w[-1])
    D, dx = _uniform_diffusion(diff_coef), float(dx)
    if np.ndim(D) == 0:
        top_face = 2 * top * (top_next / (top + top_next))
        bottom_face = 2 * bottom_prev * (bottom / (bottom_prev + bottom))
        top_diffusion = top_face * float(D) / dx
        bottom_diffusion = bottom_face * float(D) / dx
    else:
        K = _face_conductance(phi, D)
        top_diffusion, bottom_diffusion = float(K[0]) / dx, float(K[-1]) / dx
    q_next = top_next * float(w[1])
    q_prev = bottom_prev * float(w[-2])
    top_face = _budget_face(top_diffusion, q_top, q_next, beta is not None and beta[0])
    bottom_face = _budget_face(bottom_diffusion, q_prev, q_bottom, beta is not None and beta[-1])
    half_dx = dx / 2
    coefs = (*top_face, *bottom_face, q_top, q_bottom, half_dx * top, half_dx * bottom)
    if exchange is not None:
        coefs += (_control_volume_weights(phi.size, dx) * exchange,)
    return coefs


def _budget_face(diffusion, left, right, upwind):
    if upwind:
        return diffusion + max(left, 0.0), -diffusion + min(right, 0.0)
    return diffusion + left / 2, -diffusion + right / 2


def _transport_window_budget(coefs, start, solved, top_dirichlet, bottom_dirichlet,
                             dt, lam=0.5, *, two_nodes=False):
    """Return outward amounts from the two half-cell transport balances."""
    window = _prepare_boundary_budget(coefs, top_dirichlet, bottom_dirichlet, dt, two_nodes, lam)
    old_top, old_top_next, old_bottom_prev, old_bottom = start
    new_top, new_top_next, new_bottom_prev, new_bottom = solved
    return _transport_window_budget_values(
        window, None, old_top, old_top_next, old_bottom_prev, old_bottom,
        new_top, new_top_next, new_bottom_prev, new_bottom)


def _prepare_boundary_budget(coefs, top_dirichlet, bottom_dirichlet, dt, two_nodes, lam=0.5):
    """Cache time weights and the leading factor in each advective amount."""
    a_top, b_top, a_bottom, b_bottom, q_top, q_bottom, m_top, m_bottom, *weights = coefs
    return (a_top, b_top, a_bottom, b_bottom, -dt * q_top, dt * q_bottom, m_top, m_bottom,
            top_dirichlet, bottom_dirichlet, dt, two_nodes, 1 - lam, lam, *weights)


def _transport_window_budget_values(window, pending,
                                     old_top, old_top_next, old_bottom_prev, old_bottom,
                                     new_top, new_top_next, new_bottom_prev, new_bottom,
                                     *, dirichlet_start=None, exchange_input=None):
    """Evaluate the same balance for a standalone window or a pending step."""
    boundary_window = window if exchange_input is None else window[:-1]
    (a_top, b_top, a_bottom, b_bottom, top_advection, bottom_advection, m_top, m_bottom,
     top_dirichlet, bottom_dirichlet, dt, two_nodes, explicit, lam) = boundary_window
    top_mean = new_top if top_dirichlet else explicit * old_top + lam * new_top
    bottom_mean = new_bottom if bottom_dirichlet else explicit * old_bottom + lam * new_bottom
    if dirichlet_start is not None:
        top_start, bottom_start = dirichlet_start
        if top_start is not None:
            top_mean = explicit * top_start + lam * new_top
        if bottom_start is not None:
            bottom_mean = explicit * bottom_start + lam * new_bottom
    if two_nodes:
        # On a two-node grid both inner faces see both boundary pins.
        top_next_mean, bottom_prev_mean = bottom_mean, top_mean
    else:
        top_next_mean = explicit * old_top_next + lam * new_top_next
        bottom_prev_mean = explicit * old_bottom_prev + lam * new_bottom_prev
    top_face = a_top * top_mean + b_top * top_next_mean
    bottom_face = a_bottom * bottom_prev_mean + b_bottom * bottom_mean
    top_flux = -m_top * (new_top - old_top) - dt * top_face
    top_adv = top_advection * top_mean
    bottom_flux = -m_bottom * (new_bottom - old_bottom) + dt * bottom_face
    bottom_adv = bottom_advection * bottom_mean
    if pending is None:
        return top_flux, top_adv, bottom_flux, bottom_adv
    if exchange_input is not None:
        top_exchange, bottom_exchange, nonlocal_amount = _window_exchange(
            window[-1], exchange_input, dt, explicit, lam, top_dirichlet, bottom_dirichlet)
        top_flux -= top_exchange
        bottom_flux -= bottom_exchange
        pending[4] += nonlocal_amount
    pending[0] += top_flux
    pending[1] += top_adv
    pending[2] += bottom_flux
    pending[3] += bottom_adv


def _window_exchange(weights, exchange_input, dt, explicit, lam, top_fixed, bottom_fixed):
    start, solved, c0bar = exchange_input
    active = slice(int(top_fixed), weights.size - int(bottom_fixed))
    difference = explicit * start[active] + lam * solved[active] - c0bar
    top = 0.0 if top_fixed else dt * weights[0] * difference[0]
    bottom = 0.0 if bottom_fixed else dt * weights[-1] * difference[-1]
    return top, bottom, dt * (weights[active] @ difference)


def _flux_forcing(value, s_b, phi_b, diff_coef, dx):
    """Return 2*dt/dx*value in the arithmetic order used for zero advection."""
    return 2 * 2 * value * (s_b / 2) * dx / phi_b / diff_coef


def update_matrices_due_to_bc(AR, profile, phi, diff_coef, adv_coef,
                              bc_top_type, bc_top, bc_bot_type, bc_bot, dt, dx,
                              N):
    """Apply boundary values and return the updated profile and transport RHS.

    Dirichlet values are written into the profile. The transport matrices
    carry the advection terms, so adv_coef and N are retained for callers.
    Both flux kinds add
    2*dt/dx times the prescribed inward flux to the boundary row. With flux
    conditions at both ends, the trapezoidal bulk mass changes by dt times
    the sum of the inward fluxes. For Neumann, that sum also includes the
    inward advective flux of the boundary node, averaged over the step.
    """
    top_type, bot_type = _validate_bc_combination(bc_top_type, bc_bot_type)
    return _apply_boundary_values(AR, profile, top_type, bc_top, bot_type, bc_bot,
                                  phi, _validated_diffusion(diff_coef, N), dt, dx)


def _compatible_csr_arrays(indptr, indices, data):
    return (indptr.dtype == indices.dtype
            and indices.dtype in _CSR_INDEX_DTYPES
            and data.dtype == _FLOAT64_DTYPE
            and indptr.flags.carray and indices.flags.carray and data.flags.carray)


def _can_reuse_csr_output(profile, out, shape):
    rows, cols = shape
    if not (profile.dtype == out.dtype == _FLOAT64_DTYPE
            and profile.shape == (cols,) and out.shape == (rows,)):
        return False
    profile_flags, out_flags = profile.flags, out.flags
    # Distinct owning arrays cannot overlap. Check views before clearing out.
    return (profile_flags.carray and out_flags.carray
            and ((profile_flags.owndata and out_flags.owndata)
                 or not np.may_share_memory(out, profile)))


def _transport_matvec(AR, profile, out):
    if (_csr_matvec is None or type(AR) not in (csr_matrix, csr_array)
            or type(profile) is not np.ndarray or type(out) is not np.ndarray
            or profile is out or not _can_reuse_csr_output(profile, out, AR.shape)):
        return AR @ profile
    indptr, indices, data = AR.indptr, AR.indices, AR.data
    if not _compatible_csr_arrays(indptr, indices, data):
        return AR @ profile
    # SciPy's CSR kernel accumulates into the supplied output.
    out.fill(0.0)
    try:
        _csr_matvec(*AR.shape, indptr, indices, data, profile, out)
    except (TypeError, ValueError):
        return AR @ profile
    return out


def _apply_boundary_values(AR, profile, top_type, bc_top, bot_type, bc_bot,
                           phi, diff_coef, dt, dx, *, rhs=True, out=None, end=None, lam=0.5,
                           exchange=None, c0bar=0.0):
    top_fixed = top_type is BoundaryConditionType.DIRICHLET
    bottom_fixed = bot_type is BoundaryConditionType.DIRICHLET
    if top_fixed:
        profile[0] = bc_top
    if bottom_fixed:
        profile[-1] = bc_bot
    if not rhs:
        return profile, None
    if end is not None:
        bc_top = _flux_time_mean(bc_top, end[0], top_fixed, lam)
        bc_bot = _flux_time_mean(bc_bot, end[1], bottom_fixed, lam)
    D = _uniform_diffusion(diff_coef)
    top_forcing = 0.0 if top_fixed else _boundary_forcing(bc_top, phi[0], D, dt, dx)
    bottom_forcing = 0.0 if bottom_fixed else _boundary_forcing(bc_bot, phi[-1], D, dt, dx)
    # Validate both forcing values before overwriting a reusable RHS.
    B = _transport_matvec(AR, profile, out)
    if not top_fixed:
        B[0] = B[0] + top_forcing
    if not bottom_fixed:
        B[-1] = B[-1] + bottom_forcing
    if exchange is not None:
        B += (dt * exchange) * c0bar
    _set_dirichlet_rhs(B, phi, end, top_fixed, bottom_fixed)
    return profile, B


def _flux_time_mean(start, end, fixed, lam):
    if fixed or end is None or start == end:
        return start
    if lam == 1:
        return end
    return end + (1 - lam) * (start - end)


def _set_dirichlet_rhs(B, phi, end, top_fixed, bottom_fixed):
    if end is None:
        return
    for node, value, fixed in ((0, end[0], top_fixed), (-1, end[1], bottom_fixed)):
        if fixed and value is not None:
            B[node] = phi[node] * value


def _boundary_forcing(value, theta, D, dt, dx):
    if value == 0:
        return 0.0
    if np.ndim(D) != 0:
        return 2 * dt / dx * value
    s_b = theta * D * dt / dx / dx
    return float(_flux_forcing(value, s_b, theta, D, dx))


def linear_alg_solver(A, B):
    # use_umfpack was dropped: it is a silent no-op unless scikit-umfpack is
    # installed (not a dependency). Cached callers should prefer
    # factorize_transport_matrix(A).solve(B) to avoid re-factorizing per step.
    return linalg.spsolve(A, B)


def factorize_transport_matrix(AL):
    """Pre-factorize the implicit transport matrix ``AL`` once.

    ``AL`` is constant between ``create_template_AL_AR`` rebuilds (only the
    right-hand side ``B`` changes per timestep), so caching its LU factorization
    and reusing ``.solve(B)`` replaces a full ``spsolve`` every step, giving
    roughly a 10x speedup on the tridiagonal systems used here.

    Returns:
        A SuperLU object whose ``.solve(B)`` applies the cached factorization.
    """
    return linalg.splu(AL.tocsc())


def _ordered_functions(functions, *, _deterministic=False):
    """Return auxiliary expressions in dependency order."""
    if not functions:
        return ()

    expressions = {name: str(expr) for name, expr in functions.items()}
    dependencies = {}
    for name, expr in expressions.items():
        tree = ast.parse(expr.strip(), mode='eval')
        references = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        # The right-hand side can reuse a same-named species or constant.
        references.discard(name)
        matches = references & expressions.keys()
        dependencies[name] = sorted(matches) if _deterministic else matches
    return tuple((name, expressions[name])
                 for name in TopologicalSorter(dependencies).static_order())


def _evaluate_rates(functions, rates, scope, non_negative_rates=True):
    """Evaluate auxiliary expressions and rates in a shared numexpr scope."""
    for name, expression in functions:
        scope[name] = ne.evaluate(expression, scope)

    values = {}
    for name, expression in rates.items():
        value = ne.evaluate(expression, scope)
        if non_negative_rates:
            value = value * (value > 0)
        scope[name] = values[name] = value
    return values


def _depth_constants(constants, num_points):
    """Return 1-D arrays that broadcast over the spatial grid."""
    return {name: value for name, value in constants.items()
            if isinstance(value, np.ndarray) and value.shape in ((1,), (num_points,))}


def _k_loop(conc, rates, dcdt, coef, dt, non_negative_rates=True, functions=()):
    """Evaluate reaction rates and the dt-scaled dcdt increments at ``conc``.

    Returns ``(Kn, rates_per_rate)`` where ``Kn[element]`` is the increment
    ``dt * dcdt`` and ``rates_per_rate`` holds the (optionally clamped
    non-negative) rate values. Shared by the explicit rk4/butcher5 integrators.
    """
    scope = {**coef, **conc}
    rates_per_rate = _evaluate_rates(functions, rates, scope, non_negative_rates)
    increments = {name: dt * ne.evaluate(expression, scope)
                  for name, expression in dcdt.items()}
    return increments, rates_per_rate


def _sum_k(A, B, b):
    """Return ``{k: A[k] + b * B[k]}`` for a Runge-Kutta stage offset.

    ``B`` already carries a factor of ``dt`` from ``_k_loop`` (``Kn = dt *
    ...``), so the stage offset must NOT multiply by ``dt`` again. A previous
    implementation did, which collapsed every RK stage point to a first-order
    perturbation and silently degraded both ``rk4`` and ``butcher5`` to Euler
    accuracy. The ``dt`` parameter was removed so any stray caller fails loudly
    instead of reintroducing the double-``dt`` bug.
    """
    C_new = {}
    for k in A:
        C_new[k] = A[k] + b * B[k]
    return C_new


def _rk4_step(C_0, stage):
    """Integrate one timestep with the 4th Order Runge-Kutta method.

        k_1 = dt*dcdt(C0, dt)
        k_2 = dt*dcdt(C0+0.5*k_1, dt)
        k_3 = dt*dcdt(C0+0.5*k_2, dt)
        k_4 = dt*dcdt(C0+k_3, dt)
        C_new = C0 + (k_1+2*k_2+2*k_3+k_4)/6
    """
    k1, rates_per_rate1 = stage(C_0)
    k2, rates_per_rate2 = stage(_sum_k(C_0, k1, 0.5))
    k3, rates_per_rate3 = stage(_sum_k(C_0, k2, 0.5))
    k4, rates_per_rate4 = stage(_sum_k(C_0, k3, 1))

    rates_per_rate = {}
    for rate_name in rates_per_rate1:
        rates_per_rate[rate_name] = (
            rates_per_rate1[rate_name] + 2 * rates_per_rate2[rate_name] +
            2 * rates_per_rate3[rate_name] + rates_per_rate4[rate_name]) / 6

    C_new = {}
    rates_per_element = {}
    for element in C_0:
        rates_per_element[element] = (
            k1[element] + 2 * k2[element] + 2 * k3[element] + k4[element]
        ) / 6
        C_new[element] = C_0[element] + rates_per_element[element]
    return C_new, rates_per_element, rates_per_rate


def _butcher5_step(C_0, stage):
    """Integrate one timestep with a 5th Order Butcher method.

        k_1 = dt*sediment_rates(C0, dt);
        k_2 = dt*sediment_rates(C0 + 1/4*k_1, dt);
        k_3 = dt*sediment_rates(C0 + 1/8*k_1 + 1/8*k_2, dt);
        k_4 = dt*sediment_rates(C0 - 1/2*k_2 + k_3, dt);
        k_5 = dt*sediment_rates(C0 + 3/16*k_1 + 9/16*k_4, dt);
        k_6 = dt*sediment_rates(C0 - 3/7*k_1 + 2/7*k_2 + 12/7*k_3 - 12/7*k_4 + 8/7*k_5, dt);
        C_new = C0 + (7*k_1 + 32*k_3 + 12*k_4 + 32*k_5 + 7*k_6)/90;
    """
    k1, rpr1 = stage(C_0)
    k2, rpr2 = stage(_sum_k(C_0, k1, 1 / 4))
    k3, rpr3 = stage(_sum_k(_sum_k(C_0, k1, 1 / 8), k2, 1 / 8))
    k4, rpr4 = stage(_sum_k(_sum_k(C_0, k2, -0.5), k3, 1))
    k5, rpr5 = stage(_sum_k(_sum_k(C_0, k1, 3 / 16), k4, 9 / 16))
    k6, rpr6 = stage(
        _sum_k(
            _sum_k(
                _sum_k(_sum_k(_sum_k(C_0, k1, -3 / 7), k2, 2 / 7), k3, 12 / 7),
                k4, -12 / 7), k5, 8 / 7))

    rates_per_rate = {}
    for rate_name in rpr1:
        rates_per_rate[rate_name] = (
            7 * rpr1[rate_name] + 32 * rpr3[rate_name] +
            12 * rpr4[rate_name] + 32 * rpr5[rate_name] +
            7 * rpr6[rate_name]) / 90

    C_new = {}
    rates_per_element = {}
    for element in C_0:
        rates_per_element[element] = (
            7 * k1[element] + 32 * k3[element] + 12 * k4[element] +
            32 * k5[element] + 7 * k6[element]) / 90
        C_new[element] = C_0[element] + rates_per_element[element]
    return C_new, rates_per_element, rates_per_rate


def ode_integrate(C0, dcdt, rates, coef, dt, solver='rk4', *, functions=None,
                  non_negative_rates=True):
    """Integrate one explicit Runge-Kutta step.

    Optional auxiliary functions use the same numexpr syntax as rates and can
    reference constants, species and other auxiliary functions. With
    ``non_negative_rates=False`` negative rate values are kept.
    """
    if solver == 'rk4':
        step = _rk4_step
    elif solver == 'butcher5':
        step = _butcher5_step
    else:
        raise ValueError(f"Unknown solver: '{solver}'. Valid options are 'rk4' and 'butcher5'.")
    stage = partial(_k_loop, rates=rates, dcdt=dcdt, coef=coef, dt=dt,
                    non_negative_rates=non_negative_rates,
                    functions=_ordered_functions(functions))
    return step(C0, stage)


def _follow_run_outs(ordinary, policies, C0, dcdt, rates, coef, dt, solver, functions, non_negative_rates):
    """Repeat an explicit step in the cells where it takes a 'clip' species below 0.

    The new step runs up to the time at which the first species is used up, and
    goes on without it. If other reactions still supply a used-up species, a run
    with a trace of it and the run without it are mixed so that exactly the
    supply is used up. Each run holds whole reactions, so the mixture does too.

    A run is used only for the time it covers. If it does not confirm the time
    of the run-out, what is left of the species counts as a supply that is
    spread evenly over the rest of the step.

    Return the step, and the number of cells that keep the ordinary one because
    the new one is not finite or takes a 'raise' species further below 0.
    """
    names, count = list(C0), len(C0)
    start, end = np.array(list(C0.values())), np.array(list(ordinary[0].values()))
    clip, guarded = (np.array([policies[name] == policy for name in names])[:, None] for policy in ('clip', 'raise'))
    hit = (clip & (end < 0) & (end < start)).any(axis=0)
    if not hit.any():
        return ordinary, 0
    step, functions = _rk4_step if solver == 'rk4' else _butcher5_step, _ordered_functions(functions)
    at = np.arange(hit.size)

    def table(result):
        return np.array([np.broadcast_to(row, hit.shape) for part in result[1:] for row in part.values()])

    # A run that moves a species further than this is unstable.
    huge = 1e8 * np.fmax(np.abs(start), np.abs(table(ordinary)[:count])).max(axis=0)

    def run(share, trace=np.zeros_like(start)):
        """Increments per full step, mean rates and which species have no trace, over the next ``share`` of the step."""

        def stage(conc):
            read = {name: np.where(gone[row], trace[row], np.abs(value) if clip[row] else value)
                    for row, (name, value) in enumerate(conc.items())}
            return _k_loop(read, rates, dcdt, coef, dt * share, non_negative_rates, functions)

        flow = table(step(dict(zip(names, start + done[:count])), stage))
        flow[:count] /= share
        return np.vstack([flow, trace == 0])

    def balanced(share):
        """As ``run``, but the used-up species react as fast as they are supplied."""
        stock = np.where(gone, np.maximum(start + done[:count], 0), 0.0)
        spent = np.where(left > 0, stock / left, 0.0)  # per full step, so that nothing is left at its end
        flow = without = run(share)
        turns, traces, earlier = np.zeros_like(start), np.zeros_like(start), []
        for turn in range(2 * count):  # the second time with the others: a reaction can need two used-up species
            supply = np.where(gone & (turns <= turn // count), np.maximum(flow[:count] + spent, 0), 0.0)
            row = supply.argmax(axis=0)  # in each cell the species with the largest supply first
            supply = supply[row, at]
            if not (supply > 0).any():
                continue
            trace = traces * (turn >= count)
            trace[row, at] = np.maximum(0.03 * supply * share, 0.5 * stock[row, at])
            present = run(share, trace)
            # Later, beside others, only what is supplied counts. The stock is soon gone.
            traces[row, at] = np.where(supply > 0, np.maximum(0.03 * flow[row, at] * share, 0), traces[row, at])
            change = present - without
            for other, effect in earlier:  # keep the earlier species in balance
                kept = effect[other, at] < 0
                change = change - np.where(kept, change[other, at] / effect[other, at], 0.0) * effect
                change[other, at] = np.where(kept, 0.0, change[other, at])
            uses = (supply > 0) & (change[row, at] < 0)
            change = np.where(uses, change, 0.0)
            # Up to the first limit: a used-up species has lost what is supplied, a reaction would run backwards, or a
            # species would react faster than it can. No limit is a species that already loses more than is supplied,
            # to a reaction that ignores it. fmin, because a rate such as 1 / A is infinite without A.
            less = np.vstack([gone & (flow[:count] >= -spent), (np.minimum(without, present) >= 0)[count:]]) & (change < 0)
            rest = np.maximum(np.vstack([flow[:count] + spent, flow[count:]]), 0)
            mix = np.where(uses, np.fmin.reduce(np.where(less, rest / -change, np.inf)), 0.0)
            flow = flow + mix * change
            empty = less & (rest <= -(1 + 1e-14) * mix * change)  # exactly, without round-off
            flow[:count] = np.where(empty[:count], -spent, flow[:count])
            # Two unstable runs that cancel each other leave no valid digits.
            flow[:count][(np.abs(mix * change[:count]) > huge) & (np.abs(flow[:count]) < huge)] = np.nan
            earlier.append((row, change))
            turns[row, at] += np.where(uses, 2, supply > 0)
        return flow[:-count]

    def run_out(flow):
        """The row of the species that runs out first at this ``flow``, and after which part of the step (inf: none)."""
        state = start + done[:count]
        short = clip & ~gone & (flow[:count] < 0) & (state + left * flow[:count] < 0)
        when = np.where(short, np.where(state > 0, -state / flow[:count], 0.0), np.inf)
        first = when.argmin(axis=0)
        return first, when[first, at]

    with np.errstate(all='ignore'):
        gone, left, flow = np.zeros_like(start, dtype=bool), np.ones(hit.size), table(ordinary)
        done = np.zeros_like(flow)
        for _ in names:
            first, when = run_out(flow)
            cells = np.isfinite(when)
            if not cells.any():
                break
            expected = np.where(cells, when, 0.0)
            near = balanced(0.99 * expected) if expected.any() else flow  # at the run-out a Monod rate would be 0
            then, when = run_out(near)
            if (early := (when > 0) & (when < 0.95 * expected)).any():  # once more, over the time that was found
                expected = np.where(early, when, expected)
                near = balanced(0.99 * expected)
                then, when = run_out(near)
            fits = (expected > 0) & (when > 0.8 * expected)
            out = cells & ((expected == 0) | fits & (when < 1.05 * expected))
            flow, first = np.where(fits, near, flow), np.where(fits & out, then, first)
            part = np.where(fits, np.where(out, when, 0.99 * expected), 0.0)
            done, left = done + part * flow, left - part
            done[first, at] = np.where(out & (start[first, at] >= 0), -start[first, at], done[first, at])
            gone[first, at] |= cells
            flow = np.where(cells, balanced(left), flow)
        slip = 1e-14 * (np.abs(start) + np.abs(done[:count]) + np.abs(left * flow[:count]))  # round-off
        done += left * flow
        done[:count] = np.where(gone & (start >= 0) & (np.abs(start + done[:count]) < slip), -start, done[:count])
        new = start + done[:count]
        lower = np.minimum(end, 0) - 1e-12 * np.where(gone, np.maximum(np.abs(start), np.abs(end)), 0).max(axis=0)
        use = hit & (np.isfinite(new) & ~(guarded & (new < lower))).all(axis=0)
        done = np.where(use, done, table(ordinary))
        kept = np.count_nonzero(hit & ~use & np.isfinite(end).all(axis=0))
    new = dict(zip(names, np.where(use, new, end)))
    return (new, dict(zip(names, done)), dict(zip(rates, done[count:]))), kept


def _legacy_numpy_scalar(value):
    """Match the literals emitted for finite NumPy scalars in the SciPy backend."""
    if isinstance(value, (np.number, np.bool_)) and not isinstance(value, np.timedelta64):
        if np.isfinite(value):
            if type(value) is np.float64 or isinstance(value, (np.integer, np.bool_)):
                return value.item()
            return ast.literal_eval(str(value))
    return value


def _runtime_constant_values(constants):
    return {name: _legacy_numpy_scalar(value) for name, value in constants.items()}


def _is_runtime_scalar(value):
    return (isinstance(value, (int, float, complex, np.number, np.bool_))
            and not isinstance(value, np.timedelta64))


def _constant_source(name, value, live_binding, runtime_scalars=False,
                     runtime_binding='_pml_constants'):
    if live_binding is not None:
        return f'{live_binding}({name!r})' if value is None else value
    if runtime_scalars and _is_runtime_scalar(value):
        return f'{runtime_binding}[{name!r}]'
    if isinstance(value, np.ndarray) or (
            isinstance(value, (float, complex, np.number)) and not np.isfinite(value)):
        return f'{runtime_binding}[{name!r}]'
    return str(value)


def _append_functions_constants_rates(body, functions, constants, rates, non_negative_rates,
                                     *, live_binding=None, runtime_scalars=False,
                                     runtime_binding='_pml_constants'):
    """Appends function, constant, and rate definitions to function body string.

    This is a shared helper for ODE function generators.

    Arguments:
        body: current function body string
        functions: dict of functions provided by user
        constants: dict of constants provided by user
        rates: dict of rates provided by user
        non_negative_rates: if True, clamp negative rates to zero

    Returns:
        Updated function body string
    """
    for name, value in constants.items():
        source = _constant_source(name, value, live_binding, runtime_scalars, runtime_binding)
        body += f'\n\t {name} = {source}'
    for name, expression in _ordered_functions(functions):
        body += f'\n\t {name} = {expression}'
    for k, v in rates.items():
        body += f'\n\t {k} = {v}'
        if non_negative_rates:
            body += f'\n\t {k} = {k}*({k}>0)'
    return body


def _runtime_signature(name, args, local_names, runtime_scalars):
    binding = '_pml_constants'
    if runtime_scalars and any(binding in names for names in local_names):
        # Keep the namespace reachable when an existing model uses this name.
        while any(binding in names for names in local_names):
            binding += '_'
        args += f', {binding}=_pml_constants'
    return f'def {name}({args}):\n', binding


def _floor_plan(species_list, constants, functions, rates, dcdt, zero_floor, allow_negative=()):
    from porousmedialab import _argument_floor
    effective = frozenset(zero_floor) - frozenset(allow_negative) if zero_floor else ()
    return _argument_floor.plan(species_list, constants, functions, rates, dcdt, effective)


def _append_clipped_species(body, species_list, index_expr, allow_negative, plan=None):
    """Append clipped species-extraction lines to a generated function body.

    ``index_expr(i)`` returns the right-hand-side indexing for species ``i`` as a
    string (e.g. ``'y[0]'`` or ``'y_2d[0, :]'``). Species named in
    ``allow_negative`` keep a symmetric magnitude bound ``[-MAX, MAX]`` so they
    may stay negative (e.g. Temperature); species in ``plan.zero`` use a ``0.0``
    lower bound ``[0.0, MAX]`` for regular expression positions; all others keep
    the non-negative concentration floor ``[MIN, MAX]``. When ``plan.aliases``
    assigns a positive-floor alias (e.g. ``_pml_pos_<name>``) for singular
    positions, that alias is emitted alongside the species with ``[MIN, MAX]``.
    Every binding emits an ``np.clip(...)`` call for numerical-overflow safety.

    Arguments:
        body: current function body string
        species_list: ordered list of species names
        index_expr: callable mapping species index -> indexing expression string
        allow_negative: set of species names allowed to remain negative
        plan: optional ``_argument_floor.FloorPlan`` supplying zero-floored
            species and positive-floor alias names

    Returns:
        Updated function body string
    """
    zero = () if plan is None else plan.zero
    aliases = {} if plan is None else plan.aliases
    for i, s in enumerate(species_list):
        lower = (-CONCENTRATION_CLIP_MAX if s in allow_negative
                 else 0.0 if s in zero else CONCENTRATION_CLIP_MIN)
        if s in aliases:  # np.maximum costs a quarter of np.clip
            low = _TRACE if s in plan.low else CONCENTRATION_CLIP_MIN
            body += (f'\n\t {s} = np.minimum(np.maximum({index_expr(i)}, 0.0), {CONCENTRATION_CLIP_MAX})'
                     f'\n\t {aliases[s]} = np.maximum({s}, {low})')
        else:
            body += f'\n\t {s} = np.clip({index_expr(i)}, {lower}, {CONCENTRATION_CLIP_MAX})'
    return body


def _validate_dcdt_species(species, dcdt):
    species_names = set(species)
    dcdt_names = set(dcdt)
    missing = species_names - dcdt_names
    extra = dcdt_names - species_names
    if missing:
        raise ValueError(f"Missing dcdt expressions for species: {sorted(missing)}")
    if extra:
        raise ValueError(f"dcdt contains unknown species: {sorted(extra)}")


def create_ode_function(species,
                        functions,
                        constants,
                        rates,
                        dcdt,
                        non_negative_rates=True,
                        allow_negative=None,
                        *,
                        _runtime_scalars=False,
                        _zero_floor=()):
    """Creates the string of ODE function for single-point integration.

    Arguments:
        species: dict of species provided by user
        functions: dict of functions provided by user
        constants: dict of constants provided by user
        rates: dict of rates provided by user
        dcdt: dict of dcdt provided by user
        non_negative_rates: prevent negative rate values (default True)
        allow_negative: set of species names allowed to remain negative
            (skip the non-negative clip floor); default None means all clipped

    Returns:
        String representation of the ODE function
    """
    _validate_dcdt_species(species, dcdt)
    allow_negative = allow_negative or set()
    species_list = list(species.keys())

    body, binding = _runtime_signature(
        'f', 't, y', (species, constants, functions, rates), _runtime_scalars)
    body += "\t dydt = np.zeros(len(y))"
    plan = _floor_plan(species_list, constants, functions, rates, dcdt, _zero_floor, allow_negative)

    # Extract species with clipping
    body = _append_clipped_species(
        body, species_list, lambda i: f'y[{i}]', allow_negative, plan)

    # Add functions, constants, and rates
    body = _append_functions_constants_rates(
        body, plan.functions, constants, plan.rates, non_negative_rates,
        runtime_scalars=_runtime_scalars, runtime_binding=binding)

    # Add dcdt assignments
    for i, s in enumerate(species_list):
        body += f'\n\t dydt[{i}] = {plan.dcdt[s]}  # {s}'

    body += "\n\t return dydt"
    return body


# Generated array shape and per-species index for each state layout.
_VECTORIZED_LAYOUTS = {
    'species': ('({S}, {N})', '[{i}, :]'),
    'point': ('({N}, {S})', '[:, {i}]'),
}


def create_vectorized_ode_function(species,
                                   functions,
                                   constants,
                                   rates,
                                   dcdt,
                                   N,
                                   non_negative_rates=True,
                                   allow_negative=None,
                                   *,
                                   layout='species',
                                   _runtime_scalars=False,
                                   _zero_floor=()):
    """Creates vectorized ODE function handling all N spatial points at once.

    State vector y has shape (N*S,) where S = number of species. The default
    ``layout='species'`` reshapes it to (S, N). ``layout='point'`` reshapes it
    to (N, S): entry ``p * S + s`` is species ``s`` at point ``p``, so the
    Jacobian of pointwise reactions has bandwidth ``S - 1``.

    Arguments:
        species: dict of species provided by user
        functions: dict of functions provided by user
        constants: dict of constants provided by user
        rates: dict of rates provided by user
        dcdt: dict of dcdt provided by user
        N: number of spatial points
        non_negative_rates: prevent negative rate values (default True)
        allow_negative: set of species names allowed to remain negative
            (skip the non-negative clip floor); default None means all clipped
        layout: 'species' (default) or 'point', see above

    Returns:
        String representation of the vectorized ODE function

    Raises:
        ValueError: for an unknown layout
    """
    return _create_vectorized_ode_function(
        species, functions, constants, rates, dcdt, N, non_negative_rates,
        allow_negative, layout=layout, _runtime_scalars=_runtime_scalars, _zero_floor=_zero_floor)


def _create_vectorized_ode_function(
        species, functions, constants, rates, dcdt, N, non_negative_rates,
        allow_negative, *, layout, _live_constants=False, _runtime_scalars=False, _zero_floor=()):
    if not isinstance(layout, str) or layout not in _VECTORIZED_LAYOUTS:
        raise ValueError(f"layout must be 'species' or 'point', got {layout!r}")
    num_species = len(species)
    species_list = list(species.keys())
    _validate_dcdt_species(species, dcdt)
    allow_negative = allow_negative or set()
    shape, index = _VECTORIZED_LAYOUTS[layout]
    shape = shape.format(S=num_species, N=N)

    body, binding = _runtime_signature(
        'f_vectorized', 't, y', (species, constants, functions, rates), _runtime_scalars)
    live_binding = None
    if _live_constants:
        local_names = set(species) | constants.keys() | functions.keys() | rates.keys()
        live_binding = '_pml_constant_value'
        while live_binding in local_names:
            live_binding += '_'
        body = f"def f_vectorized(t, y, {live_binding}=_pml_constants):\n"
    body += f"\t y_2d = y.reshape{shape}\n"
    body += f"\t dydt_2d = np.zeros({shape})\n"

    plan = _floor_plan(species_list, constants, functions, rates, dcdt, _zero_floor, allow_negative)
    # Extract species (each becomes array of shape (N,))
    body = _append_clipped_species(
        body, species_list, lambda i: 'y_2d' + index.format(i=i), allow_negative, plan)

    # Add functions, constants, and rates
    body = _append_functions_constants_rates(
        body, plan.functions, constants, plan.rates, non_negative_rates,
        live_binding=live_binding, runtime_scalars=_runtime_scalars, runtime_binding=binding)

    # Add dcdt assignments
    for i, s in enumerate(species_list):
        body += f'\n\t dydt_2d{index.format(i=i)} = {plan.dcdt[s]}  # {s}'

    body += "\n\t return dydt_2d.ravel()"
    return body


def create_rate_function(species,
                         functions,
                         constants,
                         rates,
                         dcdt,
                         non_negative_rates=False,
                         allow_negative=None):
    """Creates the string of rates function for rate reconstruction.

    Arguments:
        species: dict of species provided by user
        functions: dict of functions provided by user
        constants: dict of constants provided by user
        rates: dict of rates provided by user
        dcdt: dict of dcdt provided by user (unused, kept for API consistency)
        non_negative_rates: prevent negative rate values (default False)
        allow_negative: set of species names allowed to remain negative
            (skip the non-negative clip floor); default None means all clipped

    Returns:
        String representation of the rates function
    """
    allow_negative = allow_negative or set()
    body = "def rates(y):\n"

    # Extract species with clipping
    body = _append_clipped_species(
        body, list(species), lambda i: f'y[{i}]', allow_negative)

    # Add functions, constants, and rates
    body = _append_functions_constants_rates(body, functions, constants, rates, non_negative_rates)

    # Return all rate values
    body += "\n\t return "
    body += ', '.join(rates.keys())

    return body


def create_vectorized_rate_function(species,
                                    functions,
                                    constants,
                                    rates,
                                    N,
                                    non_negative_rates=False,
                                    allow_negative=None,
                                    *,
                                    _runtime_scalars=False,
                                    _zero_floor=(), _dcdt={}):
    """Creates vectorized rate function for rate reconstruction across N points.

    Processes all N spatial points at once instead of point-by-point.
    Input shape: (num_species, N) - concentrations for all species at all points
    Output shape: (N,) for one rate, (num_rates, N) otherwise.
    With no rates, the output is an empty array of shape (0, N).

    Arguments:
        species: dict of species provided by user
        functions: dict of functions provided by user
        constants: dict of constants provided by user
        rates: dict of rates provided by user
        N: number of spatial points
        non_negative_rates: prevent negative rate values (default False)
        allow_negative: set of species names allowed to remain negative
            (skip the non-negative clip floor); default None means all clipped

    Returns:
        String representation of the vectorized rates function
    """
    num_species = len(species)
    num_rates = len(rates)
    allow_negative = allow_negative or set()
    species_list = list(species.keys())
    rate_list = list(rates.keys())

    body, binding = _runtime_signature(
        'rates_vectorized', 'conc_2d', (species, constants, functions, rates), _runtime_scalars)
    body += f"\t # conc_2d shape: ({num_species}, {N})\n"
    body += f"\t # Each species becomes array of shape ({N},)\n"

    plan = _floor_plan(species_list, constants, functions, rates, _dcdt, _zero_floor, allow_negative)
    # Extract species (each becomes array of shape (N,))
    body = _append_clipped_species(
        body, species_list, lambda i: f'conc_2d[{i}, :]', allow_negative, plan)

    # Add functions, constants, and rates
    body = _append_functions_constants_rates(
        body, plan.functions, constants, plan.rates, non_negative_rates,
        runtime_scalars=_runtime_scalars, runtime_binding=binding)

    # Return stacked rate arrays. Each rate is broadcast to shape (N,) first so
    # that a constant-only (scalar) rate can be stacked alongside a
    # species-dependent (vector) rate; without this, np.stack raises on the mixed
    # shapes for a model that mixes zero-order and higher-order rates.
    if num_rates == 0:
        body += f"\n\t return np.empty((0, {N}))"
    elif num_rates == 1:
        body += f"\n\t return np.broadcast_to({rate_list[0]}, ({N},))"
    else:
        stacked = ', '.join(f'np.broadcast_to({r}, ({N},))' for r in rate_list)
        body += f"\n\t return np.stack([{stacked}], axis=0)"

    return body


def create_solver(dydt, *, rtol=_SCIPY_RTOL, atol=_SCIPY_ATOL):
    """Return the single-point LSODA solver with the given tolerances."""
    return ode(dydt).set_integrator('lsoda', rtol=rtol, atol=atol)


def ode_integrate_scipy(solver, yinit, timestep):
    """Advance the sequential solver to the requested time or raise."""
    solver.set_initial_value(yinit, 0.0)
    if timestep > 0:
        solver.integrate(timestep)
        if not solver.successful() or solver.t != timestep:
            raise ODESolverError(
                f"ODE solver failed to reach t={timestep}: reached t={solver.t} "
                f"(LSODA return code {solver.get_return_code()})."
            )
    return solver.y


class ReactionFallbackWarning(UserWarning):
    """The batched stiff reaction solver used the configured SciPy fallback."""


class ReactionBackendWarning(ReactionFallbackWarning):
    """The compiled reaction backend was requested but NumPy ROS3 was used."""


class ODESolverError(RuntimeError):
    """Raised when the ODE solver fails to converge."""
    pass


def _limited(rhs, step, parts=10, limit=50_000):
    """Return ``rhs`` with a limit for the calls in each part of a step. LSODA can stall next to a used-up species."""
    calls = collections.Counter()

    def limited(t, y):
        part = int(parts * t / step)  # a rejected trial far ahead counts there
        calls[part] += 1
        if calls[part] > limit:
            raise ODESolverError(f'ODE solver needs more than {limit} evaluations, reached t={t:.6g}.')
        return rhs(t, y)

    return limited


def _downhill(rhs, kinked):
    """Return ``rhs`` for BDF and Radau, which step their Jacobian along the sign of the rate.

    A used-up species below zero has the rate 0. A tiny negative rate keeps that step off the kink at zero.
    ``kinked`` is False for ``'allow'`` species, which have no kink there.
    """
    def downhill(t, y):
        rate = rhs(t, y)
        return np.where(kinked & (y < 0) & (rate == 0), -1e-300, rate)

    return downhill


class _BDF(BDF):
    """BDF with defined start values.

    SciPy subtracts a row of random memory in the first step and does not use the result. A signalling nan in this
    row would stop ``solve()``, which raises on invalid operations.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.D[2:] = 0.0


def _pointwise_jac_sparsity(num_points, num_species):
    """Jacobian sparsity of pointwise reactions for a point-major state.

    One dense block of ``num_species`` rows and columns per point.
    """
    return kron(eye(num_points, dtype=np.int8, format='csc'),
                np.ones((num_species, num_species), dtype=np.int8), format='csc')


def ode_integrate_vectorized(dydt_func, initial_state, timestep, method='LSODA',
                             *, lband=None, uband=None, rtol=_SCIPY_RTOL,
                             atol=_SCIPY_ATOL, jac_sparsity=None):
    """Integrates vectorized ODE using scipy.integrate.solve_ivp.

    Arguments:
        dydt_func: vectorized ODE function f(t, y) where y has shape (N*S,)
        initial_state: initial state, shape (N*S,)
        timestep: integration time
        method: solver method (default 'LSODA' which auto-detects stiffness)
        lband, uband: lower and upper Jacobian bandwidths passed to LSODA;
            None for both (default) keeps the dense Jacobian
        rtol, atol: relative and absolute tolerances (default 1e-3 and 1e-6)
        jac_sparsity: sparsity pattern of the Jacobian for 'BDF' and 'Radau'.
            None (default) keeps the dense Jacobian

    Returns:
        Final state array, shape (N*S,)

    Raises:
        ODESolverError: if the solver fails to converge
    """
    options = {} if lband is None and uband is None else {'lband': lband, 'uband': uband}
    if jac_sparsity is not None:
        options['jac_sparsity'] = jac_sparsity
    solution = solve_ivp(
        dydt_func,
        t_span=(0.0, timestep),
        y0=initial_state,
        method=_BDF if method == 'BDF' else method,
        t_eval=[timestep],
        rtol=rtol,
        atol=atol,
        **options
    )
    if not solution.success:
        raise ODESolverError(
            f"ODE solver failed: {solution.message}. "
            f"Consider adjusting timestep or checking for numerical instabilities."
        )
    return solution.y[:, -1]
