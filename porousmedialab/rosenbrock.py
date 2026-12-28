"""Per-node adaptive ROS3 for autonomous, pointwise reaction systems."""

from contextlib import suppress
from dataclasses import dataclass, field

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

_CURVATURE_LIMIT = 3.3  # tolerance units
_CROSSING_LIMIT = 24
_CROSSING_MIN_FACTOR = 1e-4
_CROSSING_MAX_FACTOR = 0.2
_CROSSING_TAKEOVER = 2.0
_LATE_START_MIN_FACTOR = 0.2
_LATE_START_MAX_FACTOR = 0.85
_LATE_START_SEEN = 0.1
_LOST_SUPPLY_TRACE = 100.0
_LOST_SUPPLY_JOINT = 2.0
_LOST_SUPPLY_SINGLE = 0.1
_LOST_SUPPLY_FACTOR = 0.5
_CROSSING_END = 1.0 / _GAMMA - 1.0


@dataclass(frozen=True)
class ReactionSolverStats:
    """Work and clipping for completed batched reaction calls.

    Backend calls count successful compiled integrations. The last backend
    and its fallback describe ROS3 routing. SciPy routing has its own fields.
    Steps accepted although a crossing or lost-supply check asked for a retry count as unresolved.
    If ROS3 takes a step again as two halves, these count as evaluations, not as attempts.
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
    node_crossing_unresolved: int = 0
    node_repeated: int = 0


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
    node_crossing_unresolved: int = 0
    node_repeated: int = 0
    repeated: dict[int, str] = field(default_factory=dict)
    clip_pass_rejected: bool = False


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
    return trial, error, valid, k1, factors, stage_base


def _crosses_floor(y, f, trial, lower):
    # Guard nonnegative starts and upward-moving starts in [floor, 0).
    # A genuine crossing from the band reaches the concentration check at commit.
    floor = lower[:, None] if lower.ndim == 1 else lower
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


def _linear_rates(g, G, change):
    moving = change != 0.0
    return g + G[:, moving] @ change[moving]


def _reverse_norm(h, g, D, linear, scale):
    counted = (g > 0.0) & ~(linear >= 0.0)
    feeds, reversed_rates = np.abs(D[:, counted]), -linear[counted]
    if not (np.isfinite(feeds).all() and np.isfinite(reversed_rates).all()):
        return np.inf
    norm = np.max(h * (feeds @ reversed_rates) / scale)
    return norm if np.isfinite(norm) else np.inf


def _switched_change(matrix, rhs, work):
    """Reuse the stage solver for the switched system and its finite checks."""
    if not np.isfinite(rhs).all():
        return None
    factors, valid = _factor_blocks(matrix[None], work)
    change = _solve_stage(factors, rhs[:, None], valid)
    return change[:, 0] if valid[0] else None


def _crossing_norm(h, J, k1, late, g, G, D, scale, eye, work):
    """Measure the reverse transfer in tolerance units at two linear states."""
    fed = (D != 0.0).any(axis=0)
    g, G, D = g[fed], G[fed], D[:, fed]
    end = k1 + _CROSSING_END * late
    if not np.isfinite(end).all():
        return np.inf

    worst, linear = 0.0, g
    for change in (k1, end):
        rates = _linear_rates(g, G, change)
        norm = _reverse_norm(h, g, D, rates, scale)
        if norm > worst:
            worst, linear = norm, rates

    # If an idle rate takes over, test the net change after both switches.
    starts = (g <= 0.0) & ~(linear <= 0.0)
    if worst <= 1.0 or not np.isfinite(worst) or not starts.any():
        return worst
    switched = starts | ((g > 0.0) & ~(linear >= 0.0))
    feeds = D[:, switched] * np.where(starts[switched], 1.0, -1.0)
    slopes, rates = G[switched], linear[switched]
    if not (np.isfinite(feeds).all() and np.isfinite(slopes).all() and np.isfinite(rates).all()):
        return worst
    matrix = eye - (_GAMMA * h) * (J + feeds @ slopes)
    change = _switched_change(matrix, h * (feeds @ rates), work)
    if change is None:
        return worst
    corrected = np.max(np.abs(change) / scale)
    if not np.isfinite(corrected):
        return worst
    return corrected if corrected > _CROSSING_TAKEOVER else 0.0


class _Integration:
    def __init__(self, Y, dt, repeat_lower):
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
        self.crossings = None
        self.crossing_rejects = np.zeros((3, size), dtype=int)  # stops, late starts and lost supplies
        self.curvature_rejects = np.zeros(size, dtype=int)  # -1: test off
        self.supply_tries = np.zeros(size, dtype=int)  # attempts before the node started over
        self.initial = np.asarray(Y, dtype=np.float64)
        self.repeat_lower = repeat_lower
        if repeat_lower is not None:
            self.positivity_rejected = np.zeros(size, dtype=bool)
            self.prior_tries = np.zeros(size, dtype=int)

    def _restart(self, nodes, exhausted):
        self.work.node_repeated += nodes.size
        self.work.repeated.update(
            (int(node), 'attempt_limit' if limit else 'step_underflow')
            for node, limit in zip(nodes, exhausted))
        self.prior_tries[nodes] = self.tries[nodes]
        self._rewind(nodes)

    def _rewind(self, nodes):
        self.Y[:, nodes] = self.initial[:, nodes]
        self.t[nodes] = 0.0
        self.h[nodes] = self.dt
        self.tries[nodes] = 0
        self.fresh[nodes] = True  # Recompute the RHS, Jacobian and crossing data.
        self.crossing_rejects[:, nodes] = 0
        self.curvature_rejects[nodes] = 0

    def _start_over(self, failed):
        # Smaller steps after a large curvature or a lost supply can make a node fail. It repeats the call without
        # the curvature test. If this test rejected nothing, the budget for lost supplies is also used up,
        # so that lost steps are only counted.
        curved = self.curvature_rejects[failed] > 0
        lost = (self.crossing_rejects[2, failed] > 0) & (self.crossing_rejects[2, failed] <= _CROSSING_LIMIT)
        again = failed[curved | lost]
        self.work.node_repeated += again.size
        self.supply_tries[again] += self.tries[again]
        self._rewind(again)
        self.curvature_rejects[again] = -1
        self.crossing_rejects[2, failed[lost & ~curved]] = _CROSSING_LIMIT + 1
        return again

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
        if not (exhausted | blocked).any():
            return step
        if self._start_over(nodes[exhausted | blocked]).size:
            return self._steps(nodes, max_attempts)
        if self.repeat_lower is not None:
            restart = ((exhausted | blocked) & self.positivity_rejected[nodes]
                       & (self.prior_tries[nodes] == 0))
            if restart.any():
                self._restart(nodes[restart], exhausted[restart])
                step[restart] = self.dt
                exhausted[restart] = False
                blocked[restart] = False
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
            return False
        if self.crossings is None:
            f, J = program.rhs_jac(self.Y[:, fresh], constants, fresh)
        else:
            f, J, *data = program.rhs_jac_crossings(self.Y[:, fresh], constants, fresh)
            for cached, values in zip(self.crossings, data):
                cached[..., fresh] = values
        self.work.rhs_calls += 1
        self.work.jac_calls += 1
        self.work.rhs_node_evals += len(fresh)
        self.work.jac_node_evals += len(fresh)
        bad_f = ~np.isfinite(f).all(axis=0)
        finite_j = np.isfinite(J)
        failed = np.flatnonzero(bad_f | ~finite_j.all(axis=(1, 2)))
        self.f[:, fresh], self.J[fresh] = f, J
        self.fresh[fresh] = False
        if not failed.size:
            return False
        again = self._start_over(fresh[failed])
        failed = failed[~np.isin(fresh[failed], again)]
        if failed.size:
            k = failed[0]
            node = fresh[k]
            if bad_f[k]:
                self._fail('nonfinite_base_rhs', node, min(self.h[node], self.dt - self.t[node]))
            row, column = np.argwhere(~finite_j[k])[0]
            raise SingularTangent(node, row, column)
        if again.size:
            self._refresh(program, constants, again)
        return again.size > 0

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

    def _retry_crossing(self, kind, k, node, h, shrink, factor, accept, unresolved):
        t = self.t[node]
        if self.crossing_rejects[kind, node] < _CROSSING_LIMIT and t + h * shrink > t:
            self.crossing_rejects[kind, node] += 1
            accept[k], factor[k] = False, shrink
        else:
            unresolved[k] = True

    def _control_curvature(self, nodes, y, trial, k1, factors, hq2, rtol, atol, factor, accept):
        """Reject steps whose second stage is too far from its linear prediction.

        The error estimate adds a linear part and a part from this curvature. If they cancel, it is small although
        the step is far off. For smooth rates, both parts are of third order in the step size.
        """
        curvature = hq2 - k1 / _GAMMA  # k1 / gamma is the linear prediction of hq2
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(trial))
        # The solve rarely enlarges the curvature much. It is skipped if the curvature is below half of the limit.
        picks = (accept & (self.curvature_rejects[nodes] >= 0)
                 & (np.max(np.abs(curvature) / scale, axis=0) > 0.5 * _CURVATURE_LIMIT))
        if not picks.any():
            return
        solved = _solve_stage(factors, curvature, picks)
        norm = np.max(np.abs(solved) / scale, axis=0) / _CURVATURE_LIMIT
        reject = picks & (norm > 1.0)
        accept[reject] = False
        factor[reject] = np.clip(0.9 * norm[reject] ** (-1.0 / 3), 0.2, 0.85)
        self.curvature_rejects[nodes[reject]] += 1

    def _control_crossings(self, nodes, step, y, trial, k1, factors, rtol, atol, factor, accept, unresolved):
        g, G, D = (values[..., nodes] for values in self.crossings)
        # Extrapolate from gamma*h to screen out rates that cannot cross in this step.
        active = accept & (g > 0.0) & (D != 0.0).any(axis=0)
        slopes = np.where(active[:, None, :] & (k1 != 0.0), G, 0.0)
        linear = g + np.einsum('rjn,jn->rn', slopes, k1)
        candidates = (active & ~(linear > (1.0 - _GAMMA) * g)).any(axis=0)
        if not candidates.any():
            return
        solved = candidates.copy()
        late = _solve_stage(factors, k1, solved)
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(trial))
        for k in np.flatnonzero(candidates):
            node, h = nodes[k], step[k]
            norm = np.inf
            if solved[k]:
                norm = _crossing_norm(h, self.J[node], k1[:, k], late[:, k], g[:, k], G[..., k],
                                      D[..., k], scale[:, k], self.eye, self.work)
            if norm <= 1.0:
                continue
            shrink = min(max(0.9 / norm, _CROSSING_MIN_FACTOR), _CROSSING_MAX_FACTOR)
            self._retry_crossing(0, k, node, h, shrink, factor, accept, unresolved)

    def _halves(self, program, constants, nodes, h, y):
        """Take each step again as two steps of length h. Return both ends, the second is infinite if it fails."""
        work = vars(self.work).copy()
        try:
            half, _, valid, _, _, _ = _ros3_step(
                program, constants, nodes, y, self.f[:, nodes], self.J[nodes], h, self.eye, self.work)
            half, end = np.where(valid, half, y), np.full_like(y, np.inf)
            ok = np.flatnonzero(valid)
            if ok.size:
                f, J = program.rhs_jac(half[:, ok], constants, nodes[ok])
                self.work.rhs_calls += 1
                self.work.jac_calls += 1
                self.work.rhs_node_evals += ok.size
                self.work.jac_node_evals += ok.size
                second, _, complete, _, _, _ = _ros3_step(
                    program, constants, nodes[ok], half[:, ok], f, J, h[ok], self.eye, self.work)
                end[:, ok[complete]] = second[:, complete]
            return np.array([half, end])
        except ValueError:
            # NumPy cannot evaluate the rates of some cell. It must not change the other cells.
            if len(nodes) == 1:
                return np.full((2, *y.shape), np.inf)
            vars(self.work).update(work)  # Each cell starts again. Do not count the evaluations of the batch.
            return np.concatenate([self._halves(program, constants, nodes[[k]], h[[k]], y[:, [k]])
                                   for k in range(len(nodes))], axis=2)

    def _control_curved(self, program, constants, rtol, atol, lower, nodes, step, y, trial, k1, factor, accept,
                        unresolved, max_attempts):
        """Compare a step with its two halves if the second stage finds a curved clamp below its threshold.

        The step holds the linear form of an argument such as Fe * S - K at zero, but the product of the changes can
        take the second stage below zero. The clamp hides that from the solution and from the error estimate. Keep the
        end of the halves if both ends agree.
        """
        watched = accept & self.curved[:, None] & (self.crossings[0][:, nodes] > 0.0)
        picks = np.flatnonzero(watched.any(axis=0))
        if not picks.size:
            return
        second = program.rhs_clamps(y[:, picks] + k1[:, picks], constants, nodes[picks])
        picks = picks[(watched[:, picks] & (second < 0.0)).any(axis=0)]
        if not picks.size:
            return
        half, end = trial.copy(), trial.copy()
        half[:, picks], end[:, picks] = self._halves(program, constants, nodes[picks], step[picks] / 2, y[:, picks])
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(trial))
        norm = np.max(np.abs(end - trial) / scale, axis=0)
        norm[~np.isfinite(norm)] = np.inf
        if lower is not None:
            floor = lower[:, None] if lower.ndim == 1 else lower
            # The halves must not cross a floor that the whole step respects.
            below = ((end < floor) & (trial >= floor)).any(axis=0)
            norm[below | _crosses_floor(y, self.f[:, nodes], half, lower)] = np.inf
        agree = norm <= 1.0
        trial[:, agree] = end[:, agree]
        for k in np.flatnonzero(accept & ~agree):
            shrink = min(max(0.9 * norm[k] ** -0.5, _LATE_START_MIN_FACTOR), _LATE_START_MAX_FACTOR)
            t, tries = self.t[nodes[k]], self.tries[nodes[k]]
            # Keep half of the attempts for the ordinary steps.
            if 2 * tries < max_attempts and t + step[k] * shrink > t:
                accept[k], factor[k] = False, shrink
            else:
                unresolved[k] = True

    def _control_late_starts(self, program, constants, rtol, atol, nodes, step, y, trial, k1, factor, accept,
                             unresolved):
        # ROS3 evaluates no stage after y + k1, so the trial state can miss a rate that starts later.
        g = self.crossings[0][:, nodes]
        late = accept & ~unresolved & (g <= 0.0)
        picks = np.flatnonzero(late.any(axis=0))
        if not picks.size:
            return
        end = program.rhs_clamps(trial[:, picks], constants, nodes[picks])
        late[:, picks] &= end > 0.0
        starting = late[:, picks].any(axis=0)
        picks = picks[starting]
        if not picks.size:
            return
        # The error estimate judges a rate that is substantial in the second stage.
        stage = program.rhs_clamps(y[:, picks] + k1[:, picks], constants, nodes[picks])
        late[:, picks] &= stage <= _LATE_START_SEEN * end[:, starting]
        picks = np.flatnonzero(late.any(axis=0))
        if not picks.size:
            return
        _, _, end, slopes, feeds = program.rhs_jac_crossings(trial[:, picks], constants, nodes[picks])
        self.work.rhs_calls += 1
        self.work.jac_calls += 1
        self.work.rhs_node_evals += len(picks)
        self.work.jac_node_evals += len(picks)
        g, late = g[:, picks], late[:, picks]
        scale = (atol + rtol * np.maximum(np.abs(y), np.abs(trial)))[:, picks]
        late &= (step[picks] * np.abs(feeds) * end > scale[:, None]).any(axis=0)
        # Within the tolerance of its inputs, a rate can be the partner of one that stopped at this threshold.
        late &= end > _CROSSING_TAKEOVER * np.einsum('rjn,jn->rn', np.abs(slopes), scale)
        starts = np.where(late, 1.0 / (1.0 - end / g), np.inf).min(axis=0)
        for k, start in zip(picks[starts < np.inf], starts[starts < np.inf]):
            shrink = min(max(start, _LATE_START_MIN_FACTOR), _LATE_START_MAX_FACTOR)
            self._retry_crossing(1, k, nodes[k], step[k], shrink, factor, accept, unresolved)

    def _probe(self, program, constants, nodes, states):
        self.work.rhs_calls += 1
        self.work.rhs_node_evals += len(nodes)
        try:
            return program.rhs(states, constants, nodes)
        except ValueError:
            # NumPy cannot evaluate the rates of some cell. Leave that cell out: a probe must not stop a run.
            if len(nodes) == 1:
                return np.full_like(states, np.nan)
        cells = [self._probe(program, constants, nodes[k:k + 1], states[:, k:k + 1]) for k in range(len(nodes))]
        return np.concatenate(cells, axis=1)

    def _control_lost_supply(self, program, constants, nodes, step, y, trial, k1, hq2, rtol, atol, factor, accept,
                             unresolved):
        # An uptake that saturates between y and y + k1 keeps its steep slope at y in all three stages.
        # That slope also damps the error estimate, so supply beyond the uptake can vanish unseen.
        # (I - gamma h J) k1 = gamma h f, so k1 / gamma is the linear prediction of hq2 = h f(y + k1).
        near = accept & ~unresolved & (y <= _LOST_SUPPLY_TRACE * atol)
        if not near.any():
            return
        unit = atol + rtol * np.maximum(np.abs(y), np.abs(trial))
        flagged = near & (
            hq2 - k1 / _GAMMA > _LOST_SUPPLY_JOINT * unit)
        picks = np.flatnonzero(flagged.any(axis=0))
        if not picks.size:
            return
        flagged, unit, trial = flagged[:, picks], unit[:, picks], trial[:, picks]
        start = np.minimum(y[:, picks], trial)
        part = np.ones(picks.size)
        # The other species can change inside the step. Look at both states that are known.
        for others in (trial, (y + k1)[:, picks]):
            # Raise the flagged species together: raising one alone would show no uptake if its partner in the rate
            # is at a trace too. If a species still gains more than the raise, the trial is too low for it.
            raised = np.where(flagged, trial + _LOST_SUPPLY_JOINT * unit, others)
            gain = step[picks] * self._probe(program, constants, nodes[picks], raised)
            species, k = np.nonzero(flagged & (gain > raised - start) & (gain < np.inf))
            if not k.size:
                continue
            # Confirm each one alone, closer to the trial: another raised species can feed it.
            pair = np.arange(k.size)
            single = np.where(flagged, trial, others)[:, k]
            single[species, pair] += _LOST_SUPPLY_SINGLE * unit[species, k]
            alone = step[picks[k]] * self._probe(program, constants, nodes[picks[k]], single)[species, pair]
            lost = (alone > single[species, pair] - start[species, k]) & (alone < np.inf)
            species, k = species[lost], k[lost]
            np.minimum.at(part, k, (raised - start)[species, k] / gain[species, k])
        for k in np.flatnonzero(part < 1.0):
            shrink = max(_LOST_SUPPLY_FACTOR * part[k], _CROSSING_MIN_FACTOR)
            self._retry_crossing(2, picks[k], nodes[picks[k]], step[picks[k]], shrink, factor, accept, unresolved)

    def run(self, program, constants, rtol, atol, max_attempts, lower=None):
        self._check_initial()
        rates = len(program.crossings)
        if rates:
            self.curved = np.isin(np.arange(rates), program.ir.curved)
            species, size = self.Y.shape
            self.crossings = (np.empty((rates, size)), np.empty((rates, species, size)),
                              np.empty((species, rates, size)))
        while (nodes := np.flatnonzero(self.t < self.dt)).size:
            step = self._steps(nodes, max_attempts)
            if self._refresh(program, constants, nodes):  # a node has started over
                step = self._steps(nodes, max_attempts)
            y = self.Y[:, nodes]
            f = self.f[:, nodes]
            trial, error, valid, k1, factors, hq2 = _ros3_step(
                program, constants, nodes, y, f, self.J[nodes], step,
                self.eye, self.work)
            floors = lower
            if self.work.repeated:
                floors = np.where(self.prior_tries[nodes] != 0, self.repeat_lower[:, None], lower[:, None])
            factor, accept, positivity = _factor_and_accept(
                y, trial, error, valid, rtol, atol, floors, f)
            if self.repeat_lower is not None:
                self.positivity_rejected[nodes] |= positivity
            self._control_curvature(nodes, y, trial, k1, factors, hq2, rtol, atol, factor, accept)
            unresolved, hidden = np.zeros((2, len(nodes)), dtype=bool)
            if rates:
                self._control_crossings(nodes, step, y, trial, k1, factors, rtol, atol, factor, accept, unresolved)
                self._control_curved(program, constants, rtol, atol, floors, nodes, step, y, trial, k1, factor,
                                     accept, hidden, max_attempts)
                # Test late starts at the end that the step keeps, also if a curved argument is unresolved.
                late = nodes, step, y, trial, k1, factor, accept, unresolved
                try:
                    self._control_late_starts(program, constants, rtol, atol, *late)
                except ValueError:
                    # NumPy cannot evaluate the rates at the trial of some cell. Check the cells one by one and
                    # leave that cell out: a probe must not stop a run. A later evaluation raises if it gets there.
                    for k in range(len(nodes)):
                        with suppress(ValueError):
                            self._control_late_starts(program, constants, rtol, atol, *(a[..., k:k + 1] for a in late))
            self._control_lost_supply(program, constants, nodes, step, y, trial, k1, hq2, rtol, atol, factor, accept,
                                      unresolved)
            self.work.node_crossing_unresolved += int(np.count_nonzero((unresolved | hidden) & accept))
            self._advance(nodes, step, trial, factor, accept, positivity)


def integrate(program, Y0, dt, constants, *, rtol, atol, max_attempts, counts=None, lower=None,
              repeat_lower=None):
    """Advance species-major states, returning the raw endpoint and work counts.

    ``lower`` is the per-species positivity floor (``-inf`` = unguarded), or
    None for no positivity rejection. After a step limit with a positivity
    rejection, the affected node can start over once with ``repeat_lower``.
    ``atol`` is a scalar or one value per species row of ``Y0``.
    """
    if np.array_equal(lower, repeat_lower):
        repeat_lower = None
    workspace = _Integration(Y0, dt, repeat_lower)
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
        if workspace.repeat_lower is not None:
            workspace.work.clip_pass_rejected = bool(workspace.positivity_rejected.any())
        tries = workspace.tries + workspace.supply_tries
        if workspace.work.repeated:
            tries = tries + workspace.prior_tries
        workspace.work.max_node_attempts = int(tries.max(initial=0))
    return workspace.Y, workspace.work
