"""Per-node adaptive ROS3 for autonomous, pointwise reaction systems."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg.lapack import dgetrf, dgetrs

from porousmedialab.desolver import ODESolverError


# ROS3 tableau (Sandu et al., 1997). The third stage reuses the second RHS.
_GAMMA = 0.43586652150845899941601945119356
_C21 = -1.0156171083877702091975600115545
_C31 = 4.0759956452537699824805835358067
_C32 = 9.2076794298330791242156818474003
_M2 = 6.1697947043828245592553615689730
_M3 = -0.42772256543218573326238373806514
_E1 = 0.5
_E2 = -2.9079558716805469821718236208017
_E3 = 0.22354069897811569627360909276199
# An error-accepted trial that takes a guarded species from y >= 0 to below its
# floor is rejected as if its error norm were 8: the next step is 0.45 h.
_POSITIVITY_NORM = 8.0
_POSITIVITY_REJECTION = True  # private: tests and emergency escape only


@dataclass(frozen=True)
class ReactionSolverStats:
    """Work and clipping for completed batched reaction calls.

    Backend calls count successful compiled integrations. The last backend
    and its fallback describe ROS3 routing. SciPy routing has its own fields.
    """

    calls: int = 0
    fallback_calls: int = 0
    last_route: str | None = None
    last_fallback_reason: str | None = None
    rhs_calls: int = 0
    rhs_node_evals: int = 0
    jac_calls: int = 0
    jac_node_evals: int = 0
    lu_node_factors: int = 0
    node_attempts: int = 0
    node_accepted: int = 0
    node_rejected: int = 0
    max_node_attempts: int = 0
    node_positivity_rejected: int = 0
    clipped_entries: int = 0
    max_clip_correction: float = 0.0
    backend_calls: int = 0
    last_backend: str | None = None
    last_backend_fallback: str | None = None


class SingularTangent(RuntimeError):
    """The selected analytical Jacobian is non-finite at a base state."""

    def __init__(self, node, row, column):
        self.node, self.row, self.column = node, row, column
        super().__init__(f'node {node}, Jacobian entry ({row}, {column})')


@dataclass
class _Work:
    rhs_calls: int = 0
    rhs_node_evals: int = 0
    jac_calls: int = 0
    jac_node_evals: int = 0
    lu_node_factors: int = 0
    node_attempts: int = 0
    node_accepted: int = 0
    node_rejected: int = 0
    max_node_attempts: int = 0
    node_positivity_rejected: int = 0
    last_backend: str | None = None
    last_backend_fallback: str | None = None


def _factor_blocks(matrix, work):
    factors = []
    valid = np.isfinite(matrix).all(axis=(1, 2))
    for k in np.flatnonzero(valid):
        lu, piv, info = dgetrf(matrix[k])
        if info < 0:
            raise ODESolverError(f'batched_stiff: dgetrf failed with info={info}')
        if info == 0 and np.isfinite(lu).all():
            factors.append((k, lu, piv))
        else:
            valid[k] = False
        work.lu_node_factors += 1
    return factors, valid


def _solve_stage(factors, values, valid):
    valid &= np.isfinite(values).all(axis=0)
    stage = np.zeros_like(values)
    for k, lu, piv in factors:
        if valid[k]:
            solved, info = dgetrs(lu, piv, values[:, k])
            if info:
                raise ODESolverError(f'batched_stiff: dgetrs failed with info={info}')
            stage[:, k] = solved
    valid &= np.isfinite(stage).all(axis=0)
    return stage


def _stage_rhs(program, stage_state, constants, nodes, valid, work):
    valid &= np.isfinite(stage_state).all(axis=0)
    count = int(np.count_nonzero(valid))
    if count:
        work.rhs_calls += 1
        work.rhs_node_evals += count
    if count == len(nodes):
        return program.rhs(stage_state, constants, nodes)
    q2 = np.zeros_like(stage_state)
    if count:
        q2[:, valid] = program.rhs(stage_state[:, valid], constants, nodes[valid])
    return q2


def _ros3_step(program, constants, nodes, y, f0, J, h, eye, work):
    """Take one trial step for each supplied node, sharing only the RHS batches."""
    matrix = eye - (_GAMMA * h[:, None, None]) * J
    factors, valid = _factor_blocks(matrix, work)
    k1 = _solve_stage(factors, (_GAMMA * h) * f0, valid)
    q2 = _stage_rhs(program, y + k1, constants, nodes, valid, work)
    stage_base = h * q2
    k2 = _solve_stage(factors, _GAMMA * (stage_base + _C21 * k1), valid)
    k3 = _solve_stage(factors, _GAMMA * (stage_base + _C31 * k1 + _C32 * k2), valid)
    trial = y + k1 + _M2 * k2 + _M3 * k3
    error = _E1 * k1 + _E2 * k2 + _E3 * k3
    valid &= np.isfinite(trial).all(axis=0)
    return trial, error, valid


def _crosses_floor(y, f, trial, lower):
    # Guard nonnegative starts and upward-moving starts in [floor, 0).
    # A genuine crossing from the band reaches the concentration check at commit.
    floor = lower[:, None]
    guarded = (y >= 0.0) | ((y >= floor) & (f > 0.0))
    return ((trial < floor) & guarded).any(axis=0)


def _factor_and_accept(y, trial, error, valid, rtol, atol, lower=None, f=None):
    scale = atol + rtol * np.maximum(np.abs(y), np.abs(trial))
    norm = np.max(np.abs(error) / scale, axis=0)
    norm = np.where(valid & np.isfinite(norm), norm, np.inf)
    positivity = None
    if lower is not None:
        positivity = (norm <= 1.0) & _crosses_floor(y, f, trial, lower)
        norm = np.where(positivity, _POSITIVITY_NORM, norm)
    accept = norm <= 1.0
    factor = np.clip(0.9 * np.maximum(norm, 1e-16) ** (-1.0 / 3), 0.2, 5.0)
    factor[~accept] = np.minimum(factor[~accept], 0.85)
    return factor, accept, positivity


class _Integration:
    def __init__(self, Y, dt):
        self.Y = np.array(Y, dtype=np.float64, copy=True, order='C')
        species, size = self.Y.shape
        self.dt = dt
        self.t = np.zeros(size)
        self.h = np.full(size, dt, dtype=float)
        self.tries = np.zeros(size, dtype=int)
        self.fresh = np.ones(size, dtype=bool)
        self.f = np.empty_like(self.Y)
        self.J = np.empty((size, species, species))
        self.eye = np.eye(species)
        self.work = _Work()

    def _fail(self, reason, node, step):
        hint = '. Increase ode_max_substeps to allow more attempts.' if reason == 'attempt_limit' else ''
        raise ODESolverError(
            f'batched_stiff: {reason} at node {node}, t={self.t[node]:.17g}, '
            f'h={step:.17g}, dt={self.dt:.17g}{hint}')

    def _steps(self, nodes, max_attempts):
        t = self.t[nodes]
        step = np.minimum(self.h[nodes], self.dt - t)
        exhausted = self.tries[nodes] >= max_attempts
        blocked = (t + step == t) | (step <= 0)
        failed = np.flatnonzero(exhausted | blocked)
        if failed.size:
            k = failed[0]
            self._fail('attempt_limit' if exhausted[k] else 'step_underflow', nodes[k], step[k])
        return step

    def _check_initial(self):
        invalid = np.flatnonzero(~np.isfinite(self.Y).all(axis=0))
        if invalid.size:
            self._fail('nonfinite_initial_state', invalid[0], self.dt)

    def _refresh(self, program, constants, nodes):
        fresh = nodes[self.fresh[nodes]]
        if not fresh.size:
            return
        f, J = program.rhs_jac(self.Y[:, fresh], constants, fresh)
        self.work.rhs_calls += 1
        self.work.jac_calls += 1
        self.work.rhs_node_evals += len(fresh)
        self.work.jac_node_evals += len(fresh)
        bad_f = ~np.isfinite(f).all(axis=0)
        finite_j = np.isfinite(J)
        failed = np.flatnonzero(bad_f | ~finite_j.all(axis=(1, 2)))
        if failed.size:
            k = failed[0]
            node = fresh[k]
            if bad_f[k]:
                self._fail('nonfinite_base_rhs', node, min(self.h[node], self.dt - self.t[node]))
            row, column = np.argwhere(~finite_j[k])[0]
            raise SingularTangent(node, row, column)
        self.f[:, fresh], self.J[fresh] = f, J
        self.fresh[fresh] = False

    def _advance(self, nodes, step, trial, factor, accept, positivity=None):
        self.tries[nodes] += 1
        self.h[nodes] = step * factor
        accepted = nodes[accept]
        self.Y[:, accepted] = trial[:, accept]
        t, h = self.t[accepted], step[accept]
        self.t[accepted] = np.where(h >= (self.dt - t) * (1 - 1e-12), self.dt, t + h)
        self.fresh[accepted] = True
        self.work.node_attempts += len(nodes)
        self.work.node_accepted += len(accepted)
        self.work.node_rejected += len(nodes) - len(accepted)
        if positivity is not None:
            self.work.node_positivity_rejected += int(np.count_nonzero(positivity))

    def run(self, program, constants, rtol, atol, max_attempts, lower=None):
        self._check_initial()
        while (nodes := np.flatnonzero(self.t < self.dt)).size:
            step = self._steps(nodes, max_attempts)
            self._refresh(program, constants, nodes)
            y = self.Y[:, nodes]
            f = self.f[:, nodes]
            trial, error, valid = _ros3_step(
                program, constants, nodes, y, f, self.J[nodes], step,
                self.eye, self.work)
            factor, accept, positivity = _factor_and_accept(
                y, trial, error, valid, rtol, atol, lower, f)
            self._advance(nodes, step, trial, factor, accept, positivity)


def integrate(program, Y0, dt, constants, *, rtol, atol, max_attempts, counts=None, lower=None):
    """Advance species-major states, returning the raw endpoint and work counts.

    ``lower`` is the per-species positivity floor (``-inf`` = unguarded), or
    None for no positivity rejection. ``atol`` is a scalar or one value per
    species row of ``Y0``.
    """
    workspace = _Integration(Y0, dt)
    if np.ndim(atol):
        atol = np.asarray(atol, dtype=np.float64)
        if atol.shape != workspace.Y.shape[:1]:
            raise ValueError(f'atol must be a scalar or have shape {workspace.Y.shape[:1]}, '
                             f'got {atol.shape}')
        atol = atol[:, None]
    if counts is not None:
        workspace.work = counts
    try:
        with np.errstate(all='ignore'):
            if workspace.Y.size:
                workspace.run(program, constants, rtol, atol, max_attempts, lower)
    finally:
        workspace.work.max_node_attempts = int(workspace.tries.max(initial=0))
    return workspace.Y, workspace.work
