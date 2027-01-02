"""Per-node adaptive ROS3 for autonomous, pointwise reaction systems."""

from contextlib import suppress
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from scipy.linalg.lapack import dgetrf, dgetrs

from porousmedialab import _switches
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
_END_LIMIT = 2.0  # tolerance units
_END_FACTOR = 0.5
_END_TRACE = 1e-3  # atol
_END_TANGENT = 1e-200
_END_GROWTH = 1.0 + 1e-9  # time constants. The retry of a longer step lands on 1, up to round-off
_END_TRIES = 200  # attempts of a node after the first rejection by the end test or the growth rule
_RAMP_TRIES = 3  # times as many after the start of a ramp
_SHORT = 1e-9  # of a call: so short a last step on a ramp may end at a state without rates
_RAMP_LIMIT = 200  # rejections of one kind in one call for a node with a ramp. A swinging solution needs more than 24
_RAMPS = True  # private: tests only
# (h f0 + h J0 (trial - y)) from the stages, because h J k = k / gamma - (its right side) / gamma
_P1 = 1.0 / _GAMMA - _M2 * _C21 - _M3 * _C31
_P2 = _M2 / _GAMMA - _M3 * _C32
_P3 = _M3 / _GAMMA
_P4 = -(_M2 + _M3)


@dataclass(frozen=True)
class ReactionSolverStats:
    """Work and clipping for completed batched reaction calls.

    Backend calls count successful compiled integrations. The last backend
    and its fallback describe ROS3 routing. SciPy routing has its own fields.
    Steps accepted although a test for a crossing, lost supply, growth or the rates at the end asked for a retry
    count as unresolved.
    If ROS3 takes a step again as two halves, these count as evaluations, not as attempts.
    The counts of a node are those of the work that it needs alone.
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


class FirstPass(NamedTuple):
    """The first pass of the nodes that failed in it, if the compiled solver has made it."""

    nodes: np.ndarray
    errors: dict  # node -> (reason, error)
    tests: np.ndarray  # as Order.tests
    tries: np.ndarray
    refused: np.ndarray  # of all nodes: the floor refused a step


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
    return trial, error, valid, k1, factors, stage_base, _P1 * k1 + _P2 * k2 + _P3 * k3 + _P4 * stage_base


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


def _bounded(eye, slopes, miss, change, stock, work):
    """Solve (I - slopes) change = miss, but no species loses more than its stock: its sinks then slow down together."""
    free = change
    empty = np.zeros(len(miss), dtype=bool)
    while (more := ~empty & (change < -stock)).any():
        empty |= more
        try:
            work.lu_node_factors += 1
            change = np.linalg.solve(np.where(empty, 0.0, eye) - slopes, miss + np.where(empty, stock, 0.0))
        except np.linalg.LinAlgError:
            return free
        if not np.isfinite(change).all() or (change[empty] > 0.0).any():  # not a sink that slows down
            return free
        change[empty] = -stock[empty]
    return change


class _Integration:
    def __init__(self, Y, dt, repeat_lower, max_step=np.inf):
        self.Y = np.array(Y, dtype=np.float64, copy=True, order='C')
        species, size = self.Y.shape
        self.dt = dt
        self.max_step = max_step
        self.t = np.zeros(size)
        self.h = np.full(size, dt, dtype=float)
        self.tries = np.zeros(size, dtype=int)
        self.fresh = np.ones(size, dtype=bool)
        self.f = np.empty_like(self.Y)
        self.J = np.empty((size, species, species))
        self.eye = np.eye(species)
        self.work = _Work()
        self.crossings = None
        self.crossing_rejects = np.zeros((5, size), dtype=int)  # stops, late starts, lost supplies, ends and growth
        self.end_tries = np.zeros(size, dtype=int)  # attempts at the first rejection by the last two. -1: both off
        self.end_budget = np.inf
        self.curvature_rejects = np.zeros(size, dtype=int)  # -1: test off
        self.supply_tries = np.zeros(size, dtype=int)  # attempts before the node started over
        self.ahead = np.zeros(size, dtype=bool)  # rates and slopes at the end of the step are known
        self.initial = np.asarray(Y, dtype=np.float64)
        self.ramps = None
        self.errors = {}  # node -> (reason, error) of its last failure without ramps
        self.repeat_lower = repeat_lower
        if repeat_lower is not None:
            self.positivity_rejected = np.zeros(size, dtype=bool)
            self.prior_tries = np.zeros(size, dtype=int)

    def _restart(self, nodes):
        self.work.node_repeated += nodes.size
        self.work.repeated.update((int(node), self.errors[node][0]) for node in nodes)
        self.prior_tries[nodes] = self.tries[nodes]
        self._rewind(nodes)
        self.end_tries[nodes] = 0

    def _rewind(self, nodes):
        self.Y[:, nodes] = self.initial[:, nodes]
        self.t[nodes] = 0.0
        self.h[nodes] = self.dt
        self.tries[nodes] = 0
        self.fresh[nodes] = True  # Recompute the RHS, Jacobian and crossing data.
        self.crossing_rejects[:, nodes] = 0
        self.curvature_rejects[nodes] = 0
        if self.ramps is not None:
            self.ramps.count[:, nodes] = self.ramps.turns[:, nodes] = 0

    def _again(self, nodes):
        """Go back to the start of the pass. The tests that were off stay off."""
        self.work.node_repeated += nodes.size
        curvature = np.minimum(self.curvature_rejects[nodes], 0)
        supply = np.where(self.crossing_rejects[2, nodes] > _CROSSING_LIMIT, _CROSSING_LIMIT + 1, 0)
        self._rewind(nodes)
        self.curvature_rejects[nodes], self.crossing_rejects[2, nodes] = curvature, supply

    def _start_over(self, failed):
        # Smaller steps after a large curvature or a lost supply can make a node fail. It repeats the call without
        # the curvature test. If this test rejected nothing, the budget for lost supplies is also used up,
        # so that lost steps are only counted. The end test and the growth rule must not cost much where they do
        # not help: a node that does not end soon after their first rejection first repeats the call without them.
        # What was off before stays off, because that pass would fail again in the same way.
        ends = self.end_tries[failed] > 0
        curved = ~ends & (self.curvature_rejects[failed] > 0)
        lost = ~ends & (self.crossing_rejects[2, failed] > 0) & (self.crossing_rejects[2, failed] <= _CROSSING_LIMIT)
        no_curvature = curved | lost | (self.curvature_rejects[failed] < 0)
        no_supply = lost & ~curved | (self.crossing_rejects[2, failed] > _CROSSING_LIMIT)
        self.end_tries[failed[ends]] = -1
        again = failed[ends | curved | lost]
        self.work.node_repeated += again.size
        self.supply_tries[again] += self.tries[again]
        self._rewind(again)
        self.curvature_rejects[failed[no_curvature]] = -1
        self.crossing_rejects[2, failed[no_supply]] = _CROSSING_LIMIT + 1
        return again

    def _repeat_plain(self, failed):
        """Repeat the call without a test, or without the 'clip' floor. Return the nodes that have no such pass left."""
        rest = failed[~np.isin(failed, self._start_over(failed))]
        if self.repeat_lower is None or not rest.size:
            return rest
        restart = self._has_floor(rest) & [self.errors[node][0] != 'nonfinite_base_rhs' for node in rest]
        if restart.any():
            self._restart(rest[restart])
        return rest[~restart]

    def _has_floor(self, nodes):
        """True where the floor refused a step and the node still has it."""
        return (self.positivity_rejected[nodes] & (self.prior_tries[nodes] == 0) if self.repeat_lower is not None
                else np.zeros(len(nodes), dtype=bool))

    def _repeat_ramped(self, nodes, at):
        """Repeat the call with ramps and with all tests."""
        order = self.ramps.order
        order.at[nodes] = at
        self.work.node_repeated += nodes.size
        self.supply_tries[nodes] += self.tries[nodes]
        self._rewind(nodes)
        self.end_tries[nodes] = 0

    def _go_on(self, first):
        """Go on after this first pass. The other nodes are done. The pass with ramps starts also in a node that has
        not passed one threshold several times: up to there it is the first pass again.
        """
        others = np.ones(len(self.t), dtype=bool)
        others[first.nodes] = False
        self.t[others] = self.dt
        self.errors.update(first.errors)
        self.tries[first.nodes] = first.tries
        self.ramps.order.tests[:, first.nodes] = first.tests
        if self.repeat_lower is not None:
            self.positivity_rejected |= first.refused
        self._repeat_ramped(first.nodes, _switches.STRICT)

    def _next_pass(self, failed, errors=None):
        """Start the next pass of each node that cannot go on, see _switches.Order, or raise the error of one of them.

        errors holds (reason, error) of these nodes. A node that fails with ramps has those of its last pass without.
        """
        if self.ramps is None:
            self.errors.update(errors)
            rest = self._repeat_plain(failed)
        else:
            rest = self._in_order(failed, errors)
        if rest.size:
            raise self.errors[rest[0]][1]

    def _in_order(self, failed, errors):
        """Start the next passes of a model with switches. Return the nodes that have none."""
        order = self.ramps.order
        at, order.doubt[failed] = order.at[failed], False
        plain, strict, last = failed[~order.ramps(failed)], failed[at == _switches.STRICT], failed[at == _switches.LAST]
        self.errors.update((node, errors[node]) for node in plain)
        order.passed[plain] |= self.ramps.several(plain)
        new = failed[(at == _switches.FIRST) & order.passed[failed]]
        order.tests[:, new] = self.end_tries[new], self.curvature_rejects[new], self.crossing_rejects[2, new]
        self._repeat_ramped(new, _switches.STRICT)
        # The other repeats go on where the first pass has ended.
        self.end_tries[strict], self.curvature_rejects[strict], self.crossing_rejects[2, strict] = order.tests[:, strict]
        self.ramps.stop(strict)
        plain = np.setdiff1d(failed, [*new, *last])
        order.at[plain] = _switches.PLAIN
        rest = self._repeat_plain(plain)
        # The caller repeats some failed calls in another way. Only the others end the run.
        singular = np.array([isinstance(self.errors[node][1], SingularTangent) for node in rest], dtype=bool)
        ends = order.passed[rest] & ~singular & ~self._has_floor(rest)
        self._repeat_ramped(rest[ends], _switches.LAST)
        return np.union1d(last, rest[~ends])

    def _error(self, reason, node, step):
        hint = '. Increase ode_max_substeps to allow more attempts.' if reason == 'attempt_limit' else ''
        return ODESolverError(
            f'batched_stiff: {reason} at node {node}, t={self.t[node]:.17g}, '
            f'h={step:.17g}, dt={self.dt:.17g}{hint}')

    def _steps(self, nodes, max_attempts):
        t = self.t[nodes]
        step = np.minimum(self.h[nodes], np.minimum(self.dt - t, self.max_step))
        exhausted = self.tries[nodes] >= max_attempts
        ends = self.end_tries[nodes]
        budget = self.end_budget
        if self.ramps is not None and self.ramps.active:
            step = np.minimum(step, self.ramps.longest(nodes))
            budget = np.where(self.ramps.any[nodes], _RAMP_TRIES * budget, budget)
        late = (ends > 0) & (self.tries[nodes] >= ends + budget)
        off = late & self._ramped(nodes)  # a ramp may not have started yet
        if off.any():
            off &= self.ramps.order.passed[nodes]
        self.end_tries[nodes[off]] = -1
        exhausted |= late & ~off
        blocked = (t + step == t) | (step <= 0)
        failed = np.flatnonzero(exhausted | blocked)
        if not failed.size:
            return step
        reasons = ['attempt_limit' if exhausted[k] else 'step_underflow' for k in failed]
        self._next_pass(nodes[failed], {
            nodes[k]: (reason, self._error(reason, nodes[k], step[k])) for k, reason in zip(failed, reasons)})
        return self._steps(nodes, max_attempts)

    def _check_initial(self):
        invalid = np.flatnonzero(~np.isfinite(self.Y).all(axis=0))
        if invalid.size:
            raise self._error('nonfinite_initial_state', invalid[0], self.dt)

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
        if self.ramps is not None:
            self.ramps.look(fresh)
        if not failed.size:
            return False
        errors = {}
        for k in failed:
            node, reason = fresh[k], 'nonfinite_base_rhs'
            errors[node] = reason, (
                self._error(reason, node, min(self.h[node], self.dt - self.t[node])) if bad_f[k] else
                SingularTangent(node, *np.argwhere(~finite_j[k])[0]))
        self._next_pass(fresh[failed], errors)
        self._refresh(program, constants, fresh[failed])
        return True

    def _advance(self, nodes, step, trial, factor, accept, positivity=None):
        self.tries[nodes] += 1
        self.h[nodes] = step * factor
        accepted = nodes[accept]
        self.Y[:, accepted] = trial[:, accept]
        t, h = self.t[accepted], step[accept]
        self.t[accepted] = np.where(h >= (self.dt - t) * (1 - 1e-12), self.dt, t + h)
        self.fresh[accepted] = ~self.ahead[accepted]
        self.work.node_attempts += len(nodes)
        self.work.node_accepted += len(accepted)
        self.work.node_rejected += len(nodes) - len(accepted)
        if positivity is not None:
            self.work.node_positivity_rejected += int(np.count_nonzero(positivity))

    def _retry_crossing(self, kind, k, node, h, shrink, factor, accept, unresolved):
        t = self.t[node]
        limit = _RAMP_LIMIT if kind == 3 and self.ramps is not None and self.ramps.any[node] else _CROSSING_LIMIT
        if self.crossing_rejects[kind, node] < limit and t + h * shrink > t:
            self.crossing_rejects[kind, node] += 1
            accept[k], factor[k] = False, shrink
            if kind > 2 and self.end_tries[node] == 0:
                self.end_tries[node] = self.tries[node] + 1
        else:
            unresolved[k] = True

    def _control_curvature(self, nodes, y, trial, k1, factors, hq2, rtol, atol, factor, accept):
        """Reject steps whose second stage is too far from its linear prediction.

        The error estimate adds a linear part and a part from this curvature. If they cancel, it is small although
        the step is far off. For smooth rates, both parts are of third order in the step size. Return the tolerances.
        """
        curvature = hq2 - k1 / _GAMMA  # k1 / gamma is the linear prediction of hq2
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(trial))
        # The solve rarely enlarges the curvature much. It is skipped if the curvature is below half of the limit.
        picks = (accept & (self.curvature_rejects[nodes] >= 0)
                 & (np.max(np.abs(curvature) / scale, axis=0) > 0.5 * _CURVATURE_LIMIT))
        if not picks.any():
            return scale
        solved = _solve_stage(factors, curvature, picks)
        norm = np.max(np.abs(solved) / scale, axis=0) / _CURVATURE_LIMIT
        reject = picks & (norm > 1.0)
        accept[reject] = False
        factor[reject] = np.clip(0.9 * norm[reject] ** (-1.0 / 3), 0.2, 0.85)
        self.curvature_rejects[nodes[reject]] += 1
        return scale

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
            half, _, valid, *_ = _ros3_step(
                program, constants, nodes, y, self.f[:, nodes], self.J[nodes], h, self.eye, self.work)
            half, end = np.where(valid, half, y), np.full_like(y, np.inf)
            ok = np.flatnonzero(valid)
            if ok.size:
                f, J = program.rhs_jac(half[:, ok], constants, nodes[ok])
                self.work.rhs_calls += 1
                self.work.jac_calls += 1
                self.work.rhs_node_evals += ok.size
                self.work.jac_node_evals += ok.size
                second, _, complete, *_ = _ros3_step(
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

    def _control_curved(self, program, constants, rtol, atol, lower, nodes, step, y, trial, k1, linear, scale, factor,
                        accept, unresolved, max_attempts):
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
        norm = np.max(np.abs(end - trial) / scale, axis=0)
        norm[~np.isfinite(norm)] = np.inf
        if lower is not None:
            floor = lower[:, None] if lower.ndim == 1 else lower
            # The halves must not cross a floor that the whole step respects.
            below = ((end < floor) & (trial >= floor)).any(axis=0)
            norm[below | _crosses_floor(y, self.f[:, nodes], half, lower)] = np.inf
        agree = norm <= 1.0
        trial[:, agree] = end[:, agree]
        scale[:] = atol + rtol * np.maximum(np.abs(y), np.abs(trial))
        for k in picks[agree[picks]]:
            linear[:, k] = step[k] * (self.f[:, nodes[k]] + self.J[nodes[k]] @ (trial[:, k] - y[:, k]))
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

    def _control_growth(self, nodes, step, y, trial, f, atol, factor, accept, unresolved):
        """Reject a step if a species that starts below its atol outgrows the matrix or is used up despite a gain.

        In operator split, a reaction step does not see that transport carries a species away. It would follow a growth
        that the model does not have, in many small steps. So the rule leaves out nodes in which a transported species
        outgrows the matrix.
        """
        small = np.abs(y) < atol
        if not small.any():
            return
        small &= accept & (f > 0.0) & (self.end_tries[nodes] >= 0)
        if not small.any():
            return
        growth = step * self.J[nodes].diagonal(axis1=1, axis2=2).T
        trace = _END_TRACE * atol
        small &= ~(self.moved & (growth > _END_GROWTH)).any(axis=0)
        long = small & (growth > _END_GROWTH)
        # The deficit of a species without a sink of its own counts only if the step promises it more than its atol.
        used_up = small & (self.sinks | (step * f > atol)) & (growth <= 0.0) & (y > -trace) & (trial < -trace)
        for k in np.flatnonzero((long | used_up).any(axis=0)):
            shrink = min(_END_FACTOR, 1.0 / np.max(growth[:, k], where=long[:, k], initial=1.0))
            self._retry_crossing(4, k, nodes[k], step[k], shrink, factor, accept, unresolved)

    def _control_end(self, program, constants, nodes, step, y, trial, linear, scale, factor, accept, unresolved,
                     middle=None):
        """Reject steps whose rates at the end are not those that the slopes of the start predict.

        ROS3 reads no rate after 0.44 of the step, so the error estimate does not see what changes later. The rates and
        slopes at the end also serve the next step. linear is h f + h J (trial - y) at the start.
        """
        if not accept.any():
            return
        checked = accept & (self.end_tries[nodes] >= 0)
        more = accept & (step < (self.dt - self.t[nodes]) * (1 - 1e-12))
        # The next steps need the rates and slopes at these ends, and so does the look at a ramp. Most of the cost is
        # per call, so the last steps of other nodes join in. If no node goes on, the rates are enough.
        ends = more if self.ramps is None else more | accept & self.ramps.any[nodes]
        go = np.flatnonzero(ends | checked) if ends.any() else np.zeros(0, dtype=int)
        self._count(go.size, np.count_nonzero(ends))  # another last step needs the rates alone
        f1, data = self._ends(program, constants, nodes, trial, checked, go)
        miss = step * f1 - linear
        limit = _END_LIMIT * scale
        far = checked & (np.abs(miss) > limit).any(axis=0)
        seen = self._ramps_at_ends(far, go, nodes, step, more, miss, factor, accept, unresolved)
        if far.any() and (picks := np.flatnonzero(far & np.isfinite(miss).all(axis=0))).size:
            last = np.count_nonzero(~ends[picks])
            self._count(last, last)
            J1 = (data[1][np.searchsorted(go, picks)] if go.size else
                  self._look(program, constants, nodes[picks], trial[:, picks])[1])
            self._judge_end(program, constants, nodes, step, y, trial, miss, linear, limit, picks, J1, f1, factor,
                            accept, unresolved)
        if go.size:
            keep = (accept & more)[go]
            self._keep_ends(nodes[go], data, keep)
            if seen is not None:
                self.ramps.ends(nodes[go], middle[:, go], seen, accept[go], keep)

    def _ramps_at_ends(self, far, go, nodes, step, more, miss, factor, accept, unresolved):
        """Return the ramps at the ends of the steps. Shorten a step that is far off because the solution leaves a ramp:
        the mean of the slopes at both ends says nothing about it. Shorten also a step to a state without rates: a place
        beside a threshold is not reached there.
        """
        if self.ramps is None or not go.size:
            return None
        seen = self.ramps.seen
        lost = accept & self.ramps.any[nodes] & ~np.isfinite(miss).all(axis=0)
        lost &= more | (step > _SHORT * self.dt)
        accept[lost], factor[lost] = False, _END_FACTOR
        for k in np.flatnonzero(far & self.ramps.leaves(seen[1], go, nodes)):
            self._retry_crossing(3, k, nodes[k], step[k], _END_FACTOR, factor, accept, unresolved)
            far[k] = False
        return seen

    def _ends(self, program, constants, nodes, trial, checked, go):
        """Return the rates at the ends of the steps, and all data of the cells in go."""
        if go.size == len(nodes):  # the usual case needs no copies
            data = self._look(program, constants, nodes, trial)
            return data[0], data
        f1, data = np.full_like(trial, np.nan), None
        if go.size:
            data = self._look(program, constants, nodes[go], trial[:, go])
            f1[:, go] = data[0]
        elif (last := np.flatnonzero(checked)).size:
            f1[:, last] = self._probe(program, constants, nodes[last], trial[:, last])
        return f1, data

    def _keep_ends(self, nodes, data, keep):
        """Keep the data at the end of accepted steps for the next steps. _refresh reports what is not finite."""
        keep &= np.isfinite(data[0]).all(axis=0) & np.isfinite(data[1]).all(axis=(1, 2))
        if not keep.all():
            nodes, data = nodes[keep], [v[keep] if i == 1 else v[..., keep] for i, v in enumerate(data)]
        self.f[:, nodes], self.J[nodes] = data[:2]
        for cached, values in zip(self.crossings or (), data[2:]):
            cached[..., nodes] = values
        self.ahead[nodes] = True

    def _count(self, rates, slopes):
        self.work.rhs_node_evals += int(rates)
        self.work.jac_node_evals += int(slopes)

    def _look(self, program, constants, nodes, states):
        """Return rates, slopes and clamps. The caller counts the nodes."""
        self.work.rhs_calls += 1
        self.work.jac_calls += 1
        return (program.rhs_jac if self.crossings is None else program.rhs_jac_crossings)(states, constants, nodes)

    def _try_late_starts(self, program, constants, rtol, atol, *late):
        try:
            self._control_late_starts(program, constants, rtol, atol, *late)
        except ValueError:
            # NumPy cannot evaluate the rates at the trial of some cell. Check the cells one by one and
            # leave that cell out: a probe must not stop a run. A later evaluation raises if it gets there.
            for k in range(len(late[0])):
                with suppress(ValueError):
                    self._control_late_starts(program, constants, rtol, atol, *(a[..., k:k + 1] for a in late))

    def _judge_end(self, program, constants, nodes, step, y, trial, miss, linear, limit, picks, J1, f1, factor,
                   accept, unresolved):
        """Reject a step if the miss at its end is still above the limit with the mean slopes and after a solve."""
        node, h, Y1 = nodes[picks], step[picks], trial[:, picks]
        miss, limit, change = miss[:, picks], limit[:, picks], Y1 - y[:, picks]
        bend = linear[:, picks] - h * self.f[:, node]  # h J0 change
        big = np.abs(miss) > limit

        def judge():  # The mean slope is exact for a product of two species.
            mean = miss + 0.5 * (bend - h * np.einsum('nij,jn->in', J1, change))
            return mean, (big & (np.abs(mean) > limit)).any(axis=0)
        mean, wide = judge()
        if not wide.any():
            return
        # Rates that read a negative value as zero can have no slope at or below zero. If the species has a supply,
        # take the slopes just above zero, else those of the start.
        flat = self.signless & (Y1 <= 0.0) & ~J1.any(axis=1).T & wide
        if flat.any():
            fed = flat & (f1[:, picks] > 0.0)
            if (some := fed.any(axis=0)).any():
                self._count(some.sum(), some.sum())
                J1[some] = self._look(program, constants, node[some], np.where(fed, _END_TANGENT, Y1)[:, some])[1]
            J1 = np.where((flat & ~fed).T[:, None, :], self.J[node], J1)
            mean, wide = judge()
        at = np.flatnonzero(wide)
        slopes = (_GAMMA * h[at])[:, None, None] * J1[at]
        stock = np.where(self.signless & (Y1 > 0.0), Y1 / _GAMMA, np.inf)[:, at]
        for m, lu, pivots in _factor_blocks(self.eye - slopes, self.work)[0]:
            k = at[m]
            for raw in (mean[:, k], miss[:, k]):  # both must be too large
                left = dgetrs(lu, pivots, raw)[0]
                if (left < -stock[:, m]).any():
                    left = _bounded(self.eye, slopes[m], raw, left, stock[:, m], self.work)
                if not (np.isfinite(left).all() and (np.abs(left) > limit[:, k]).any()):
                    break
            else:
                self._retry_crossing(3, picks[k], node[k], h[k], _END_FACTOR, factor, accept, unresolved)

    def run(self, program, constants, rtol, atol, max_attempts, lower, marks, first=None):
        self._check_initial()
        self.signless, self.moved, self.sinks = np.asarray(marks, dtype=bool)[..., None]
        # The number of steps of a method of third order grows like this if rtol gets smaller.
        self.end_budget = _END_TRIES * max(1.0, (1e-3 / rtol) ** (1 / 3))
        rates = len(program.crossings)
        if rates:
            self.curved = np.isin(np.arange(rates), program.ir.curved)
            species, size = self.Y.shape
            self.crossings = (np.empty((rates, size)), np.empty((rates, species, size)),
                              np.empty((species, rates, size)))
        program = self._with_ramps(program, rtol, atol)
        if first is not None:
            self._go_on(first)
        while (nodes := np.flatnonzero(self.t < self.dt)).size:
            step = self._steps(nodes, max_attempts)
            if self._refresh(program, constants, nodes):  # a node has started over
                step = self._steps(nodes, max_attempts)
            y = self.Y[:, nodes]
            f = self.f[:, nodes]
            trial, error, valid, k1, factors, hq2, linear = _ros3_step(
                program, constants, nodes, y, f, self.J[nodes], step,
                self.eye, self.work)
            middle = None if self.ramps is None else self.ramps.stage(nodes, step)
            floors = self._floors(nodes, lower)
            factor, accept, positivity = _factor_and_accept(
                y, trial, error, valid, rtol, atol, floors, f)
            if self.repeat_lower is not None:
                self.positivity_rejected[nodes] |= positivity & ~self._ramped(nodes)
            scale = self._control_curvature(nodes, y, trial, k1, factors, hq2, rtol, atol, factor, accept)
            unresolved, hidden = np.zeros((2, len(nodes)), dtype=bool)
            if rates:
                self._control_crossings(nodes, step, y, trial, k1, factors, rtol, atol, factor, accept, unresolved)
                self._control_curved(program, constants, rtol, atol, floors, nodes, step, y, trial, k1, linear, scale,
                                     factor, accept, hidden, max_attempts)
                # Test late starts at the end that the step keeps, also if a curved argument is unresolved.
                self._try_late_starts(program, constants, rtol, atol, nodes, step, y, trial, k1, factor, accept,
                                      unresolved)
            self._control_lost_supply(program, constants, nodes, step, y, trial, k1, hq2, rtol, atol, factor, accept,
                                      unresolved)
            self._control_growth(nodes, step, y, trial, f, atol, factor, accept, unresolved)
            self.ahead[nodes] = False
            self._control_end(program, constants, nodes, step, y, trial, linear, scale, factor, accept, unresolved,
                              middle)
            self.work.node_crossing_unresolved += int(np.count_nonzero((unresolved | hidden) & accept))
            self._advance(nodes, step, trial, factor, accept, positivity)
            if self.ramps is not None:
                self._start_ramps(constants)
        if self.ramps is not None:
            self.ramps.settle(self.Y, constants)

    def _floors(self, nodes, lower):
        if not self.work.repeated:
            return lower
        return np.where(self.prior_tries[nodes] != 0, self.repeat_lower[:, None], lower[:, None])

    def _ramped(self, nodes):
        """True where a repeat without ramps must not know of this pass."""
        return np.zeros(len(nodes), dtype=bool) if self.ramps is None else self.ramps.order.ramps(nodes)

    def _with_ramps(self, program, rtol, atol):
        """Return the program with ramps if the model has switches."""
        if _RAMPS and getattr(program, 'switch_kernels', None) is not None:
            self.ramps = program = _switches.Ramps(program, self.Y, self.dt, rtol, atol, self.signless, self.work)
        return program

    def _start_ramps(self, constants):
        """Read the rates again where a ramp has changed, and start those that are due."""
        ramps = self.ramps
        self.fresh[ramps.changed], self.ahead[ramps.changed] = True, False
        if ramps.due:
            self._go_with(*ramps.start(constants, self.Y, self.t, self.initial))
        ramps.changed = ramps.changed[:0]
        if (doubt := np.flatnonzero(ramps.order.doubt)).size:
            self._next_pass(doubt)

    def _go_with(self, new, back):
        """Go on with the new ramps, or from the start of the call."""
        if back.size:
            tries = self.tries[back]
            self._again(back)
            self.tries[back] = tries  # these repeats have no attempts of their own
        self.fresh[new], self.ahead[new] = True, False
        self.crossing_rejects[3, new] = 0
        # A new ramp needs the end test, also where it was off before.
        self.end_tries[new] = np.where(self.end_tries[new] > 0, self.tries[new], 0)


def reaction_marks(program, signless, moved=False):
    """Flags per species: may not become negative, moved by transport between the calls, rate depends on itself."""
    marks = np.zeros((3, len(signless)), dtype=np.uint8)
    marks[0], marks[1] = signless, moved
    marks[2] = [(row, row) in program.ir.jac for row in range(len(signless))]
    return marks


def _marks_of_floor(program, lower):
    return reaction_marks(program, np.zeros(len(program.ir.dcdt)) if lower is None else np.isfinite(lower))


def integrate(program, Y0, dt, constants, *, rtol, atol, max_attempts, counts=None, lower=None,
              repeat_lower=None, marks=None, first=None, max_step=np.inf):
    """Advance species-major states, returning the raw endpoint and work counts.

    ``lower`` is the per-species positivity floor (``-inf`` = unguarded), or
    None for no positivity rejection. After a step limit with a positivity
    rejection, the affected node can start over once with ``repeat_lower``.
    ``max_step`` caps the internal step size in every pass.
    ``atol`` is a scalar or one value per species row of ``Y0``.
    ``marks`` are those of ``reaction_marks``. None means: the species with a floor may not
    become negative, and transport moves none.
    ``first`` is the ``FirstPass`` of the compiled solver: then only its nodes are solved, and the others keep ``Y0``.
    """
    if np.array_equal(lower, repeat_lower):
        repeat_lower = None
    workspace = _Integration(Y0, dt, repeat_lower, max_step)
    if np.ndim(atol):
        atol = np.asarray(atol, dtype=np.float64)
        if atol.shape != workspace.Y.shape[:1]:
            raise ValueError(f'atol must be a scalar or have shape {workspace.Y.shape[:1]}, '
                             f'got {atol.shape}')
        atol = atol[:, None]
    if counts is not None:
        workspace.work = counts
    if marks is None:
        marks = _marks_of_floor(program, lower)
    try:
        with np.errstate(all='ignore'):
            if workspace.Y.size:
                workspace.run(program, constants, rtol, atol, max_attempts, lower, marks, first)
    finally:
        if workspace.repeat_lower is not None:
            workspace.work.clip_pass_rejected = bool(workspace.positivity_rejected.any())
        tries = workspace.tries + workspace.supply_tries
        if workspace.work.repeated:
            tries = tries + workspace.prior_tries
        workspace.work.max_node_attempts = int(tries.max(initial=0))
    return workspace.Y, workspace.work
