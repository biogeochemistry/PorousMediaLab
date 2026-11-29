from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded

import porousmedialab.vg as vg


_SINGLE_NODE_DZ = 0.1
_THETA_TOL = 1e-10
_HEAD_RTOL = 1e-8
_MAX_ITER = 25


class RichardsConvergenceError(RuntimeError):
    """Raised when the solver exhausts its time-step size or substep budget."""


@dataclass(frozen=True)
class ColumnWaterFlow:
    """Water content, total storage and downward Darcy flux on a Column grid."""

    x: np.ndarray
    faces: np.ndarray
    volume: np.ndarray
    time: np.ndarray
    theta: np.ndarray
    storage: np.ndarray
    q: np.ndarray

    def balance_residual(self):
        """Return storage change minus net inflow for each cell and interval."""
        dt = np.diff(self.time)
        storage_change = self.volume[:, None] * np.diff(self.storage, axis=1)
        return storage_change - dt * (self.q[:-1] - self.q[1:])


def _grid(z):
    z = np.asarray(z, dtype=float)
    if z.ndim != 1 or z.size == 0:
        raise ValueError("z must be a non-empty 1-D array of node elevations.")
    if not np.all(np.isfinite(z)):
        raise ValueError("z must be finite.")
    spacing = np.diff(z)
    if np.any(spacing <= 0):
        raise ValueError("z must be strictly increasing (index 0 is the bottom node).")
    half_spacing = spacing / 2 if spacing.size else np.array([_SINGLE_NODE_DZ / 2])
    faces = np.concatenate(([z[0] - half_spacing[0]], z[:-1] + spacing / 2,
                            [z[-1] + half_spacing[-1]]))
    distance = np.concatenate(([half_spacing[0]], spacing, [half_spacing[-1]]))
    return z, faces, np.diff(faces), distance


def _output_times(t):
    times = np.array(t, dtype=float, copy=True)
    if times.ndim == 0:
        times = np.array([0.0, float(times)])
    if (times.ndim != 1 or times.size < 2 or not np.all(np.isfinite(times))
            or np.any(np.diff(times) <= 0)):
        raise ValueError("t must be a positive duration or a strictly increasing 1-D "
                         "array of at least two output times.")
    return times


def _face_flux(psi, p, distance, qTop, qBot, psiTop, psiBot, derivative=False):
    """Return upward Darcy flux and derivatives with respect to the heads below and above."""
    K = vg.KFun(psi, p)
    dK = vg._dKFun(psi, p) if derivative else np.zeros_like(psi)
    q = np.empty(psi.size + 1)
    below = np.zeros_like(q)
    above = np.zeros_like(q)

    h = distance[1:-1]
    K_face = 0.5 * (K[:-1] + K[1:])
    gradient = (psi[1:] - psi[:-1]) / h + 1
    q[1:-1] = -K_face * gradient
    below[1:-1] = K_face / h - 0.5 * gradient * dK[:-1]
    above[1:-1] = -K_face / h - 0.5 * gradient * dK[1:]

    if qTop is not None:
        q[-1] = qTop
    else:
        h = distance[-1]
        K_face = 0.5 * (K[-1] + vg.KFun(psiTop, p))
        gradient = (psiTop - psi[-1]) / h + 1
        q[-1] = -K_face * gradient
        below[-1] = K_face / h - 0.5 * gradient * dK[-1]

    if qBot is not None:
        q[0] = qBot
    elif psiBot is None:
        q[0], above[0] = -K[0], -dK[0]
    else:
        h = distance[0]
        K_face = 0.5 * (K[0] + vg.KFun(psiBot, p))
        gradient = (psi[0] - psiBot) / h + 1
        q[0] = -K_face * gradient
        above[0] = -K_face / h - 0.5 * gradient * dK[0]
    return q, below, above


def _newton_update(capacity, below, above, residual):
    bands = np.zeros((3, capacity.size))
    bands[1] = capacity - above[:-1] + below[1:]
    bands[0, 1:] = above[1:-1]
    bands[2, :-1] = -below[1:-1]
    try:
        update = solve_banded((1, 1), bands, -residual)
    except (np.linalg.LinAlgError, ValueError):
        return None
    return update if np.all(np.isfinite(update)) else None


def _backtrack(evaluate, psi, update, merit):
    # Keep the full Newton step as a fallback. The next iteration still checks
    # the residual before accepting it.
    with np.errstate(over='ignore', invalid='ignore'):
        full = evaluate(psi + update)
        if full[-1] < merit or full[-1] <= _THETA_TOL:
            return update, full
        for _ in range(10):
            update = 0.5 * update
            trial = evaluate(psi + update)
            if trial[-1] < merit or trial[-1] <= _THETA_TOL:
                return update, trial
    return full[0] - psi, full


def _real_scalar(value):
    array = np.asarray(value)
    return array.ndim == 0 and array.dtype.kind in 'biuf'


def _positive(name, value, default, allow_inf=False):
    if value is None:
        return default
    if not (_real_scalar(value) and value > 0
            and (np.isfinite(value) or (allow_inf and value == np.inf))):
        raise ValueError(f"{name} must be a positive finite number or None.")
    return float(value)


@dataclass(frozen=True)
class _StepControls:
    dt_min: float
    dt_max: float
    time_tol: float
    max_steps: int | None


@dataclass(frozen=True)
class _WaterState:
    psi: np.ndarray
    storage: np.ndarray
    theta: np.ndarray
    rate: np.ndarray | None = None
    dt: float | None = None


def _error_factor(error, tolerance):
    return max(0.2, 0.9 * np.sqrt(tolerance / error))


def _next_step(dt, dt_try, iterations, error, controls):
    factor = 1.0
    if iterations <= 4:
        factor = 1.25
    elif iterations >= 10:
        factor = 0.7
    if error > 0:
        factor = min(factor, _error_factor(error, controls.time_tol))
    size = max(dt, dt_try) if factor >= 1 else dt_try
    return min(controls.dt_max, max(controls.dt_min, size * factor))


def _column_faces(x):
    if (x.ndim != 1 or x.size < 2 or not np.all(np.isfinite(x))
            or np.any(np.diff(x) <= 0)):
        raise ValueError("Column grid x must be strictly increasing with at least 2 nodes.")
    return np.concatenate(([x[0]], x[:-1] + np.diff(x) / 2, [x[-1]]))


def _control_volume_mean(values, cell_width, depth, faces, volume):
    # Integrate the piecewise-constant cell values in top-to-bottom order.
    cumulative = np.cumsum(values[:, ::-1] * cell_width[::-1], axis=1)
    cumulative = np.pad(cumulative, ((0, 0), (1, 0)))
    at_faces = np.array([np.interp(faces, depth, row) for row in cumulative])
    return (np.diff(at_faces, axis=1) / volume).T


class RichardsModel:
    """Cell-centred finite-volume model of variably saturated water flow."""

    def __init__(self, z, t, psi0, qTop=-0.01, qBot=None, psiTop=None,
                 psiBot=None, soil_params=None):
        self.qTop = self._normalize_boundary(qTop)
        self.qBot = self._normalize_boundary(qBot)
        self.psiTop = self._normalize_boundary(psiTop)
        self.psiBot = self._normalize_boundary(psiBot)
        self.p = soil_params or vg.HygieneSandstone()
        self.z, self.zFaces, self.dzCell, self._distance = _grid(z)
        self.n = self.z.size
        self.dz = float(np.mean(np.diff(self.z))) if self.n > 1 else _SINGLE_NODE_DZ
        self.ProfileDepth = float(self.zFaces[-1] - self.zFaces[0])
        self.t = _output_times(t)
        self.psi0 = np.asarray(psi0, dtype=float)
        self._validate()

    def _validate(self):
        self._validate_boundaries()
        vg._validate_params(self.p)
        if any(np.ndim(self.p[key]) for key in vg._REQUIRED_KEYS):
            raise ValueError("van Genuchten parameters must be scalars; layered soils "
                             "are not supported.")
        psi0 = np.asarray(self.psi0, dtype=float)
        if psi0.shape != (self.n,) or not np.all(np.isfinite(psi0)):
            raise ValueError(f"psi0 must be a finite array of shape ({self.n},).")

    def _validate_boundaries(self):
        if self.qTop is None and self.psiTop is None:
            raise ValueError(
                "Top boundary undefined: set qTop (flux) or psiTop (pressure head).")
        for name in ('qTop', 'qBot', 'psiTop', 'psiBot'):
            value = getattr(self, name)
            if value is not None and not (_real_scalar(value) and np.isfinite(value)):
                raise ValueError(f"{name} must be a finite scalar or None.")

    def _has_head_boundary(self):
        return self.qTop is None or (self.qBot is None and self.psiBot is not None)

    @staticmethod
    def _normalize_boundary(value):
        if isinstance(value, list) and len(value) == 0:
            return None
        return value

    def RichardsEquation(self, psi, t, dz, n, p, qTop, qBot, psiTop, psiBot):
        """Return the pressure-head rate on the model grid or an explicit uniform grid."""
        psi = np.asarray(psi, dtype=float)
        C = vg.CFun(psi, p)
        if not np.all(C > 0.0):
            raise ValueError(
                "Specific moisture capacity C(psi) must be positive at every node. "
                "A saturated node (psi >= 0) needs Ss > 0.")
        if n == self.n and np.isclose(dz, self.dz):
            distance, cell = self._distance, self.dzCell
        else:
            distance, cell = np.full(n + 1, float(dz)), dz
            distance[0] = distance[-1] = 0.5 * dz
        q, _, _ = _face_flux(psi, p, distance, qTop, qBot, psiTop, psiBot)
        return -np.diff(q) / cell / C

    def _step(self, psi_old, storage_old, dt, bc):
        p, dz_cell = self.p, self.dzCell
        has_head = self._has_head_boundary()
        head_scale = 1 / p['alpha']
        n, m = p['n'], p['m']
        psi_inf = -((n - 1) / (m * n + 1)) ** (1 / n) * head_scale

        def evaluate(psi):
            q, below, above = _face_flux(psi, p, self._distance, *bc, derivative=True)
            storage = vg.storageFun(psi, p)
            residual = dz_cell * (storage - storage_old) / dt + np.diff(q)
            merit = np.max(np.abs(dt * residual / dz_cell))
            return psi, q, below, above, storage, residual, merit

        trial = evaluate(psi_old)
        head_error = 0.0
        water_tolerance = 0.0
        for iteration in range(_MAX_ITER + 1):
            psi, q, below, above, storage, residual, merit = trial
            if not np.isfinite(merit):
                break
            capacity = vg.CFun(psi, p)
            if not has_head and not np.any(capacity > 0):
                break
            if merit <= water_tolerance and head_error <= _HEAD_RTOL:
                return psi, iteration, (q, storage)
            if iteration == _MAX_ITER:
                break
            update = _newton_update(dz_cell * capacity / dt, below, above, residual)
            if update is None:
                break
            crosses_inflection = (psi < 1.2 * psi_inf) & (psi + update > 0.5 * psi_inf)
            update = np.where(crosses_inflection, psi_inf - psi, update)
            update, trial = _backtrack(evaluate, psi, update, merit)
            head_error = np.max(np.abs(update) / (np.abs(trial[0]) + head_scale))
            water_tolerance = _THETA_TOL
        return None, iteration, None

    def _trial_step(self, state, dt, bc, time_tol):
        psi, iterations, result = self._step(state.psi, state.storage, dt, bc)
        if psi is None:
            return None, None, iterations, 0.0
        q, storage = result
        theta = vg.thetaFun(psi, self.p)
        rate = (theta - state.theta) / dt
        error = 0.0
        if state.rate is not None and np.isfinite(time_tol):
            error = dt**2 / (dt + state.dt) * np.max(np.abs(rate - state.rate))
        return _WaterState(psi, storage, theta, rate, dt), q, iterations, error

    def _convergence_error(self, t, dt, dt_min):
        message = (f"No convergence at t={t:.6g}: time step {dt:.3g} is below "
                   f"dt_min={dt_min:.3g}.")
        if self.p['Ss'] == 0 and not self._has_head_boundary():
            message += (" With Ss = 0 and no pressure-head boundary the column cannot "
                        "take more water than its pore space.")
        return RichardsConvergenceError(message)

    def _integrate_interval(self, start, stop, state, dt, bc, controls, stats):
        volume = np.zeros(self.n + 1)
        span = stop - start
        budget = controls.max_steps or 10000 + int(np.ceil(span / controls.dt_max))
        elapsed = 0.0
        for _ in range(budget):
            remaining = span - elapsed
            last = dt >= remaining * (1 - 1e-12)
            dt_try = remaining if last else dt
            if elapsed + dt_try == elapsed:
                raise RichardsConvergenceError(
                    f"Time step {dt_try:.3g} cannot advance t={start + elapsed:.6g}.")
            new, q, iterations, error = self._trial_step(state, dt_try, bc, controls.time_tol)
            stats['iterations'] += iterations
            if new is None or error > 4 * controls.time_tol:
                stats['rejected'] += 1
                factor = 0.5 if new is None else _error_factor(error, controls.time_tol)
                dt = dt_try * factor
                if dt < controls.dt_min:
                    raise self._convergence_error(start + elapsed, dt, controls.dt_min)
                continue
            stats['steps'] += 1
            volume += dt_try * q
            state = new
            dt = _next_step(dt, dt_try, iterations, error, controls)
            if last:
                return state, dt, volume / span
            elapsed += dt_try
        raise RichardsConvergenceError(f"More than {budget} substeps between t={start} and t={stop}.")

    def solve(self, dt_initial=None, dt_min=None, dt_max=None, time_tol=1e-5,
              max_steps=None):
        """Integrate to each output time and record heads, mean face fluxes and statistics."""
        self._validate()
        span = self.t[-1] - self.t[0]
        dt_max = _positive('dt_max', dt_max, span)
        dt_min = _positive('dt_min', dt_min, 1e-10 * span)
        dt = min(_positive('dt_initial', dt_initial, 1e-4 * span), dt_max)
        time_tol = _positive('time_tol', time_tol, 1e-5, allow_inf=True)
        if max_steps is not None and (isinstance(max_steps, bool)
                                      or not isinstance(max_steps, (int, np.integer))
                                      or max_steps <= 0):
            raise ValueError("max_steps must be a positive integer or None.")
        controls = _StepControls(dt_min, dt_max, time_tol, max_steps)

        psi = np.asarray(self.psi0, dtype=float).copy()
        if self.p['Ss'] == 0 and not self._has_head_boundary() and np.all(psi >= 0):
            raise ValueError("Every cell is saturated, Ss = 0 and no pressure-head boundary "
                             "is set: the pressure is indeterminate. Set Ss > 0 or psiTop/psiBot.")
        bc = (self.qTop, self.qBot, self.psiTop, self.psiBot)
        state = _WaterState(psi, vg.storageFun(psi, self.p), vg.thetaFun(psi, self.p))
        out = np.empty((self.t.size, self.n))
        out[0] = psi
        flux = np.empty((self.t.size - 1, self.n + 1))
        stats = {'steps': 0, 'iterations': 0, 'rejected': 0}
        for k, (start, stop) in enumerate(zip(self.t[:-1], self.t[1:])):
            state, dt, flux[k] = self._integrate_interval(start, stop, state, dt, bc, controls, stats)
            out[k + 1] = state.psi
        self.psi, self.q, self.stats = out, flux, stats
        self.psi0 = out[-1].copy()

    def water_storage(self):
        """Return total water stored per unit area at every output time."""
        return np.sum(self.dzCell * vg.storageFun(self.psi, self.p), axis=-1)

    def to_column(self, column, z_surface=None):
        """Map storage and flux conservatively to a Column's depth and time grids."""
        if not hasattr(self, 'q'):
            raise ValueError("Call solve() before to_column().")
        x = np.asarray(column.x, dtype=float)
        faces = _column_faces(x)
        time = np.asarray(column.time, dtype=float)
        if not np.array_equal(time, self.t):
            raise ValueError("Solve the model with t=column.time before mapping it to the column.")
        top = self.zFaces[-1] if z_surface is None else float(z_surface)
        depth = top - self.zFaces[::-1]
        tolerance = 1e-12 * self.ProfileDepth
        if not np.isfinite(top) or x[0] < depth[0] - tolerance or x[-1] > depth[-1] + tolerance:
            raise ValueError("The column [x[0], x[-1]] must lie inside the Richards domain.")

        volume = np.diff(faces)
        theta = _control_volume_mean(vg.thetaFun(self.psi, self.p), self.dzCell, depth, faces, volume)
        # Integration and differencing can overshoot the physical bounds by round-off.
        theta = np.clip(theta, self.p['thetaR'], self.p['thetaS'])
        storage = theta.copy()
        if self.p['Ss'] != 0:
            storage = _control_volume_mean(vg.storageFun(self.psi, self.p), self.dzCell,
                                           depth, faces, volume)
        q = np.array([np.interp(faces, depth, row) for row in -self.q[:, ::-1]]).T
        return ColumnWaterFlow(x.copy(), faces, volume, time.copy(), theta, storage, q)
