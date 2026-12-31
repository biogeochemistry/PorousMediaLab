"""Compiled step checks of the monolithic Rodas3 solver, added to its driver as text edits.

Hold: the rates of a species that ran out have a slope at zero, but none below. So the slopes of a deficit of at most
one atol are taken just above zero while the species has a net gain. The rates read a deficit below 1e-3 atol as zero.

Fill: a deficit is matter that a sink took too much. No reaction runs backwards for it: the supply of the species fills it
first. An implicit step of this species alone, without its sinks in the nodes at or below zero, shows where the supply covers
the deficit. There the step starts at zero and has a constant loss as large as the deficit, so the sinks share only the rest
of the supply. In the other nodes at or below zero the sinks are off: they would have to make what flows to the neighbours.

Depletion: a reaction that removes a 'clip' species keeps its rate for the whole
step, so the species ends below zero and the clip returns it as new mass. The
check rejects such a step. An entry passes if a smaller step cannot help: it is
below the floor already at the start, or the chemistry removes as much without the
species, at the start or at the end of the step.

Refill: the hold keeps a species at zero, also if its real sink ends inside the
step. So the driver asks where the species would go from its start, if all others were as
they are at a quarter, at the middle and at the end of the step. The answer comes from two
implicit half steps of this species alone over the column, with its transport, irrigation
and reservoir and with its own sinks as straight lines through zero. If the step reached
less than a quarter of this growth, after a quarter of an atol is taken off, the driver
repeats the step with half the size. This must be true from one atol, where the end of a
sink shows, and from the own values of the species, from which a profile at rest does not
grow as long as the others keep it at rest. A species that would not grow from one atol at any of the three
times needs no such test. If a species feeds its own growth at the end of the step, the driver drops the hold.

Direction: a held species passes its supply on through its sinks, in the shares that
the tangent has at the start of the step. If one of two sinks ends inside the step, the
species stays at zero, but its partners get the wrong amounts. So the driver compares
the shares with those at the middle and at the end of the step.

End of the step: a species that starts below one atol is invisible to the error test. If it grows by itself, faster than
transport takes it away and than the step can follow, or if it ends below zero after a net gain at the start, the step was
too long. If a fast sink holds it, its net rate at the end must be near zero. What is left of it is supply that went to the
partners in the shares of the start, so the driver compares these shares with those at the end. In such a node it also
compares the rates at the end with their forecast from the stages. The next step uses the rates and slopes at the end again.
The water above a reservoir has an equation of its own and is not checked here.

Steps can get as small as time resolves: a fast precipitation that uses up its metal at the start
of a column step needs steps far below round-off of dt.

Crossing: the linear model of a step runs a clamped rate in reverse after its
argument crosses zero. The check follows the argument through the linear state at
h/2 and h. Two backward Euler substeps lead there and the first two stages already
contain them: the changes are K0 and (K0 + K1) / 2. If the amount in reverse
exceeds one tolerance unit, the step is retried up to the point where the first
rate reaches zero. If another watched clamp starts in the same node, the net effect
decides.
"""

from dataclasses import replace
from functools import cache

import numpy as np


CLIP_TANGENT = 1e-200   # in units of atol: far below any half-saturation constant, or the partners of the species lose mass
CLIP_GROWTH = 0.25    # in tolerance units: growth that one step may hold back, or supply that it may send to the wrong partner
FORECAST_MISS = 2.0   # in tolerance units: a rate at the end of a step may be so far from its forecast
FORECAST_LIMIT = 50   # rejections for this reason in one column step, then such steps are accepted
CROSSING_LIMIT = 24   # consecutive rejections, then the step is accepted
CYCLE_TURNS = 9       # the tenth counted change ends the solve
_CARRIES = 4.0        # minimum contribution of a species relative to the distance
_TAKEOVER = 2.0       # tolerance units
_MIN_SHARE = 1e-4
_MAX_SHARE = 0.98


def _below(a, b):
    """Mean of max(-x, 0) on a straight line from a to b."""
    low, high = np.minimum(a, b), np.maximum(a, b)
    # high - low can overflow. The ratio can too, but the mean is then below 3e-309. NaN stays NaN.
    return np.where(low >= 0.0, 0.0, np.where(high <= 0.0, -0.5 * (a + b), 0.5 * low / (high / low - 1.0)))


class Watch:
    """Watched clamps of one NumPy column step: argument g, gradient G and feeds D."""

    def __init__(self, program, reservoir):
        self.program = program
        # Feeds act on free unknowns. A reservoir unknown takes the share eps.
        self.unit = np.where(reservoir.pinned_eff, 0.0, 1.0)
        for k, s in enumerate(reservoir.res_idx):
            self.unit[s, 0] = reservoir.eps[k]

    def rhs_jac(self, Y, constants, nodes, *, tangent=False):
        f, J, g, self.G, D = self.program.rhs_jac_crossings(Y, constants, nodes)
        self.D = np.where(self.unit[:, None, :] != 0.0, D, 0.0) * self.unit[:, None, :]
        if not tangent:
            self.g = g
        return f, J

    def start_turns(self, time_row, rtol, atol):
        self.side = self.g > 0.0
        self.near = np.zeros_like(self.side)
        self.turns = np.zeros(self.side.shape, dtype=np.int64)
        self.most_turns = 0
        self.time_row, self.rtol, self.atol = time_row, rtol, atol

    def count_turns(self, Y):
        """Count consecutive crossings that stay within one tolerance unit."""
        side = self.g > 0.0
        turned = side != self.side
        self.side = side
        if not (turned | self.near).any():
            return self.most_turns
        distance, slope, size = np.abs(self.g), np.abs(self.G), np.abs(Y)
        carries = slope * size > _CARRIES * distance[:, None]
        if self.time_row >= 0:
            carries[:, self.time_row] = False
        unit = np.where(carries, slope * (self.atol[:, None] + self.rtol * size), 0.0).sum(axis=1)
        inside = (distance < unit) & (unit < np.inf) & np.isfinite(slope).all(axis=1)
        self.turns += turned & self.near & inside
        self.near = (self.near | turned) & inside
        self.turns[~self.near] = 0
        self.most_turns = max(self.most_turns, int(self.turns.max()))
        return self.most_turns

    def share(self, h, Y, Ynew, K0, K1, J_chem, rtol, atol):
        """Return 1 to accept the step, or the share of it to retry."""
        # A clamp in the expanded list cannot excuse a retry of the original list.
        share = 1.0
        for start, stop in self.program.ir.crossing_lists:
            share = min(share, self._share(h, Y, Ynew, K0, K1, J_chem, rtol, atol,
                                           self.g[start:stop], self.G[start:stop], self.D[:, start:stop]))
        return share

    def _share(self, h, Y, Ynew, K0, K1, J_chem, rtol, atol, g, G, D):
        fed = (D != 0.0).any(axis=0)
        # The compiled sum skips the same zeros and has separate products too. np.einsum can fuse them, which hides an overflow.
        mid, end = (g + np.where((G != 0.0) & (change != 0.0), G * change, 0.0).sum(axis=1)
                    for change in (K0, 0.5 * (K0 + K1)))
        stops = fed & (g > 0.0) & ~((mid >= 0.0) & (end >= 0.0))
        share = 1.0
        for n in np.flatnonzero(stops.any(axis=0)):
            scale = atol + rtol * np.maximum(np.abs(Y[:, n]), np.abs(Ynew[:, n]))
            off, x, m, e = stops[:, n], g[:, n], mid[:, n], end[:, n]
            amount = 0.5 * (_below(x, m) + _below(m, e))
            norm = np.max(h * (np.abs(D[:, off, n]) @ amount[off]) / scale)
            if norm <= 1.0:
                continue
            roots = np.where(m >= 0.0, 0.5 + 0.5 / (1.0 - e / m), 0.5 / (1.0 - m / x))[off]
            if np.isfinite(norm):
                # Clamps with less than an equal share of a unit set neither the retry nor the time of a takeover.
                own = np.max(h * np.abs(D[:, off, n]) * amount[off] / scale[:, None], axis=0)
                roots = roots[own >= min(1.0 / len(own), np.max(own))]
            on = fed[:, n] & (x <= 0.0)
            amount = np.where(on, 0.5 * (_below(-x, -m) + _below(-m, -e)), amount)
            on &= ~(amount <= 0.0)
            rest = 1.0 - np.max(roots)
            if not (np.isfinite(norm) and on.any() and self._takes_over(h, n, off, on, amount, rest, J_chem[n], scale, G, D)):
                share = min(share, max(_MIN_SHARE, np.min(roots)), _MAX_SHARE)
        return share

    def _takes_over(self, h, n, off, on, amount, rest, J, scale, G, D):
        """True if switching the clamps at their crossings changes little.

        The change acts for the rest of the step after the latest crossing. An earlier crossing
        acts longer, so this damps its effect too little and errs on the side of a retry.
        """
        both = off | on
        D, G = D[:, both, n], G[both][..., n]
        matrix = np.eye(len(J)) - 0.5 * h * rest * (self.unit[:, n, None] * J + (D * np.where(on[both], 1.0, -1.0)) @ G)
        rhs = h * (D @ amount[both])
        if not (np.isfinite(matrix).all() and np.isfinite(rhs).all()):
            return False
        try:
            change = np.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError:
            return False
        return bool((np.abs(change) <= _TAKEOVER * scale).all())

LEVEL_ROUNDS = 5      # rounds of the iteration for the value to which the supply lifts a held species
COVER_ROUNDS = 20  # the nodes in which a supply covers a deficit settle in one to three rounds
AT_ZERO = -1e200  # a sink that keeps a species at zero
FAST_SINK = 100.0  # a step fills a deficit only if the species has a sink of its own that is this much faster
FLAT = 1e-100  # a slope of a sink at CLIP_TANGENT below this is zero: a sink of higher order than one
TIME_SHARE = 1e-6     # a column step below this share of the model time keeps the lower limit of the step size

# ``floor`` holds the 'raise' floors in its first S entries and the 'clip' floors in the next S.
_CLIP_SOURCE = r"""

@jit
def _new_band(floor, atol, N):
    # Per species: the lower edge -atol of the kink band in each node (NaN if not guarded), and in the last row the state that
    # the tangent takes there.
    S = len(atol)
    band = np.empty((N + 1, S))
    for s in range(S):
        raised = np.isfinite(floor[s])
        band[:, s] = -atol[s] if raised or np.isfinite(floor[S + s]) else np.nan
        band[-1, s] = 0.0 if raised else _CLIP_TANGENT * atol[s]
    return band


@jit
def _clip_violation(h, Y, Y2, Ynew, P, PG, K0, K1, K2, K3, Fc0, Fc2, Fc3, J_chem, floor, y, f, J):
    N, S = Ynew.shape
    for s in range(S):
        low = floor[S + s]
        if not np.isfinite(low):
            continue
        for n in range(N):
            if not Ynew[n, s] < low or not Y[n, s] >= low:
                continue
            booked = _B12 * Fc0[n, s] + _B3 * Fc2[n, s] + _B4 * Fc3[n, s]
            for j in range(S):
                booked += J_chem[n, s, j] * (_B1 * K0[n, j] + _B2 * K1[n, j] + _B3 * K2[n, j] + _B4 * K3[n, j])
            passes = False
            for end in range(2):
                for j in range(S):
                    y[j] = Y2[n, j] if end else Y[n, j]
                y[s] = 0.0
                _rhs_jac(y, P[n], PG[n], f, J)
                passes = passes or -np.inf < h * (f[s] - booked) <= -low
            if not passes:
                return s, n
    return -1, -1


@jit
def _is_tested(y, edge, clip, atol, slope):
    # Within one atol of zero: a 'clip' species, and a 'raise' species in a node in which it has a sink of its own.
    # A released 'clip' species (edge = inf) only above zero: below zero it follows its own rate.
    held = edge < 0.0 or y > 0.0 if clip else edge < 0.0 and slope < 0.0
    return held and -atol <= y < atol


@jit
def _implicit_step(half, coupling, sink, b, x, work):
    # Solve (1 - half * (coupling + sink)) x = b from the deepest node up. The water above (node 0) can exchange with every node.
    # Return False if the matrix is singular or a pivot had to be replaced.
    N = len(b)
    to_above, pivot, to_below, to_water, from_all = work
    for n in range(N):
        to_above[n], to_below[n] = -half * coupling[0, n], -half * coupling[2, n]
        to_water[n], from_all[n] = -half * coupling[3, n], -half * coupling[4, n]
        pivot[n], x[n] = 1.0 - half * (coupling[1, n] + sink[n]), b[n]
    to_water[1] += to_above[1]
    from_all[1] += to_below[0]
    to_above[1] = 0.0
    # Upward flow can cancel a pivot. It then counts as this small part of the other entries of its row.
    least = 1e-6 * (np.abs(to_above) + np.abs(to_below) + np.abs(to_water))
    least[0] = 1e-6 * np.abs(from_all).sum()
    exact = True
    for n in range(N - 1, -1, -1):
        if not abs(pivot[n]) > least[n]:
            if n == 0 and exact and pivot[0] == 0.0:
                # The matrix is singular. A shorter step has an answer.
                x[:] = np.inf
                return False
            pivot[n], exact = least[n] or 1e-6, False
        if n > 1:
            share = to_below[n - 1] / pivot[n]
            pivot[n - 1] -= share * to_above[n]
            to_water[n - 1] -= share * to_water[n]
            x[n - 1] -= share * x[n]
        if n > 0:
            share = from_all[n] / pivot[n]
            from_all[n - 1] -= share * to_above[n]
            pivot[0] -= share * to_water[n]
            x[0] -= share * x[n]
    x[0] /= pivot[0]
    for n in range(1, N):
        x[n] = (x[n] - to_above[n] * x[n - 1] - to_water[n] * x[0]) / pivot[n]
    return exact


@jit
def _pivoted_step(half, coupling, sink, b, x):
    # The same step with a search for the pivots, for a matrix that needs it. Return False if it is singular.
    N = len(b)
    matrix, pivots = np.zeros((N, N)), np.empty(N, dtype=np.int64)
    for n in range(N):
        matrix[n, n] = 1.0 - half * (coupling[1, n] + sink[n])
        if n > 0:
            matrix[n, n - 1], matrix[n - 1, n] = -half * coupling[0, n], -half * coupling[2, n - 1]
    matrix[1:, 0] -= half * coupling[3, 1:]
    matrix[0, 1:] -= half * coupling[4, 1:]
    x[:] = b
    if not _lu_inplace(matrix, pivots):
        return False
    _lu_solve_vec(matrix, pivots, x)
    return True


@jit
def _coupling_rows(s, system, coupling, source, share):
    # What a node gets from the node above, itself, the node below and the water above, and what the water gets from it.
    diag_t, sub_t, sup_t, rhs_const, _, fixed, L_face, R_face, res_idx, res_S, res_m0, res_den, res_alpha, res_Wirr = system
    N = len(source)
    coupling[:], source[:], share[:] = 0.0, 0.0, 0.0
    for n in range(N):
        if not fixed[s, n]:
            source[n], share[n] = rhs_const[s, n], 1.0
            coupling[0, n] = sub_t[s, n - 1] if n > 0 else 0.0
            coupling[1, n] = diag_t[s, n]
            coupling[2, n] = sup_t[s, n] if n < N - 1 else 0.0
    for k in range(len(res_idx)):
        if res_idx[k] == s:
            source[0], share[0] = res_S[k] / res_den[k], res_m0[k] / res_den[k]
            coupling[1, 0], coupling[2, 0] = -L_face[s, 0] / res_den[k], -R_face[s, 0] / res_den[k]
            for n in range(1, N):
                coupling[1, 0] -= res_Wirr[k, n] / res_den[k]
                coupling[3, n] = 0.0 if fixed[s, n] else res_alpha[k, n]
                coupling[4, n] = res_Wirr[k, n] / res_den[k]


@jit
def _net_rate(n, value, chem, coupling, source, share):
    N = len(value)
    rate = share[n] * chem[n] + source[n] + coupling[1, n] * value[n] + coupling[3, n] * value[0]
    if n > 0:
        rate += coupling[0, n] * value[n - 1]
    if n < N - 1:
        rate += coupling[2, n] * value[n + 1]
    if n == 0:
        for j in range(1, N):
            rate += coupling[4, j] * value[j]
    return rate


@jit
def _can_grow(s, small, flat, others, P, PG, coupling, source, share):
    # Would this species grow from one atol at some part of the step? If not, there is no refill to hold back.
    chem = np.zeros(len(flat))
    for k in range(len(others)):
        _own_rate(s, flat, others[k], P, PG, small, chem)
        for n in range(len(flat)):
            if small[n] and not _net_rate(n, flat, chem, coupling, source, share) <= 0.0:
                return True
    return False


@jit
def _refills(h, s, y, own, flat, reached, atol, P, PG, tested, coupling, source, share, feeds):
    # Where would this species go from its start, if all others were as they are in y? Return a node in which it would grow
    # much more than it did. ``feeds`` marks the nodes in which it feeds its own growth.
    N = len(own)
    chem, bare, sink, rate, first, second = np.zeros((6, N))
    work, held, start = np.empty((5, N)), tested.copy(), flat
    _own_rates(s, flat, y, P, PG, share > 0.0, chem, bare)
    for n in range(N):
        # Its own sink is a line through zero, so it takes less where the supply does not reach.
        slope = share[n] * (chem[n] - bare[n])
        sink[n] = min(0.0, slope / flat[n]) if flat[n] > 0.0 else 0.0
        feeds[n] = tested[n] and slope > 0.0 and _net_rate(n, flat, chem, coupling, source, share) > 0.0
    # The end of a sink shows only at one atol. A profile at rest can grow there, but not from its own values,
    # as long as the others keep it at rest.
    for end in range(2):
        if end:
            start = own
            _own_rate(s, own, y, P, PG, own != flat, chem)
        for n in range(N):
            rate[n] = 0.5 * h * _net_rate(n, start, chem, coupling, source, share)
        _implicit_step(0.5 * h, coupling, sink, rate, first, work)
        rate += first
        _implicit_step(0.5 * h, coupling, sink, rate, second, work)
        held &= _CLIP_GROWTH * (second * (1.0 - h * sink) - _CLIP_GROWTH * atol) > reached
        if not held.any():
            return -1
    return np.argmax(held)


@jit
def _held_entries(Y, band, atol, J_chem, low, fixed, small, tested):
    # An entry within one atol of zero is too small for the error test. Return True if the tangent can hold one of them.
    N, S = Y.shape
    found = False
    for n in range(N):
        for s in range(S):
            small[s, n] = -atol[s] <= Y[n, s] < atol[s] and not fixed[s, n]
            tested[s, n] = (small[s, n] and not np.isinf(low[s])
                            and _is_tested(Y[n, s], band[n, s], np.isfinite(low[s]), atol[s], J_chem[n, s, s]))
            found = found or tested[s, n]
    return found


@jit
def _holds_back_growth(h, Y, Ynew, P, PG, band, atol, J_chem, low, system):
    N, S = Y.shape
    small, tested, release = np.zeros((3, S, N), np.bool_)
    if not _held_entries(Y, band, atol, J_chem, low, system[5], small, tested):
        return -1, -1
    parts, others = (0.25, 0.5, 1.0), np.empty((3, N, S))
    for k in range(3):
        others[k] = (1.0 - parts[k]) * Y + parts[k] * Ynew
    coupling, source, share = np.empty((5, N)), np.empty(N), np.empty(N)
    for s in range(S):
        if not tested[s].any():
            continue
        own, flat = Y[:, s].copy(), np.where(small[s], atol[s], Y[:, s])
        # An entry that starts below zero sees no sink, so the end of its step proves nothing.
        reached = np.where(own < 0.0, 0.0, np.maximum(Ynew[:, s], 0.0))
        _coupling_rows(s, system, coupling, source, share)
        if not _can_grow(s, small[s], flat, others, P, PG, coupling, source, share):
            continue
        for k in range(3):
            n = _refills(h, s, others[k], own, flat, reached, atol[s], P, PG, tested[s], coupling, source, share, release[s])
            if n >= 0:
                return s, n
    for s in range(S):
        if np.isfinite(low[s]):
            # The start of such a growth is now inside a short step, and the tangent above zero would never let it go.
            band[:N, s][release[s]] = np.inf
    return -1, -1


@jit
def _lift(h, y, held, supply, p, pg, work):
    # Lift each held species to the value to which the supply takes it against its sinks. Weak sinks and sinks of higher order need it.
    low, f, f_low, J = work
    low[:] = y
    for k in range(_LEVEL_ROUNDS):
        _rhs_jac(y, p, pg, f, J)
        if k == 0:
            f_low[:] = f
        moving = False
        for s in range(len(y)):
            move = (supply[s] + h * (f[s] - f_low[s]) - (y[s] - low[s])) / (1.0 - h * min(J[s, s], 0.0))
            if held[s] and np.isfinite(move):
                y[s] = max(y[s] + move, low[s])
                moving = moving or abs(move) > 0.1 * abs(y[s])
        if not moving:
            break
    _rhs_jac(y, p, pg, f, J)
    return J


@jit
def _moved_shares(lost, J0, J1, start, atol, rtol):
    # Return a species whose sinks would pass this amount on to the partners in other shares with J1 than with J0.
    for s in range(len(lost)):
        if lost[s] > 0.0 and J1[s, s] < 0.0:
            for j in range(len(lost)):
                miss = lost[s] * abs(J1[j, s] / J1[s, s] - J0[j, s] / J0[s, s])
                if miss > _CLIP_GROWTH * (atol[j] + rtol * abs(start[j])):
                    return s
    return -1


@jit
def _misdirects(h, Y, Ynew, P, PG, stages, J_chem, Y_tan, tan_flag, low, atol, rtol, work):
    K0, K1, K2, K3, _, _ = stages
    N, S = Y.shape
    y, held, supply = np.empty(S), np.empty(S, np.bool_), np.empty(S)
    for n in range(N):
        if not tan_flag[n]:
            continue
        for s in range(S):
            w = _B1 * K0[n, s] + _B2 * K1[n, s] + _B3 * K2[n, s] + _B4 * K3[n, s]
            held[s] = Y_tan[n, s] != Y[n, s] and not np.isinf(low[s])
            supply[s] = -h * w * J_chem[n, s, s] if held[s] else 0.0
        for part in (0.5, 1.0):
            for s in range(S):
                y[s] = Y_tan[n, s] if held[s] else (1.0 - part) * Y[n, s] + part * Ynew[n, s]
            s = _moved_shares(np.abs(supply), J_chem[n], _lift(h, y, held, supply, P[n], PG[n], work), Y[n], atol, rtol)
            if s >= 0:
                return s, n
    return -1, -1


@jit
def _loses_supply(h, Y, Y2, Ynew, P, PG, Fc0, Fc2, Fc3, J_chem, stages, Y_tan, tan_flag, band, floor, atol, rtol, system, work):
    N, S = Y.shape
    K0, K1, K2, K3, _, _ = stages
    y, f, _, J = work
    vs, vn = _clip_violation(h, Y, Y2, Ynew, P, PG, K0, K1, K2, K3, Fc0, Fc2, Fc3, J_chem, floor, y, f, J)
    if vs >= 0:
        # All checked species of these nodes are held again: the hold of one makes the steps longer for the others.
        for n in range(N):
            for s in range(S):
                if Ynew[n, vs] < floor[S + vs] and np.isfinite(floor[S + s]):
                    band[n, s] = -atol[s]
        return vs, vn
    vs, vn = _misdirects(h, Y, Ynew, P, PG, stages, J_chem, Y_tan, tan_flag, floor[S:], atol, rtol, work)
    if vs < 0:
        vs, vn = _holds_back_growth(h, Y, Ynew, P, PG, band, atol, J_chem, floor[S:], system)
    return vs, vn


@jit
def _own_supply(h, s, Y, P, PG, Fc0, J_chem, low, source, share, chem, sink, begin):
    # The rates without the sinks in the nodes ``low``, the sinks elsewhere, and the right-hand side of an implicit step.
    above = np.empty(len(low), np.bool_)
    for n in range(len(low)):
        chem[n], above[n] = Fc0[n, s], low[n] and Y[n, s] > 0.0
        sink[n] = 0.0 if low[n] else share[n] * min(J_chem[n, s, s], 0.0)
    if above.any():
        _own_rate(s, np.zeros(len(low)), Y, P, PG, above, chem)
    for n in range(len(low)):
        begin[n] = Y[n, s] + h * (source[n] + share[n] * chem[n] - sink[n] * Y[n, s])


@jit
def _covered_nodes(h, s, Y, P, PG, Fc0, J_chem, low, system, covered):
    # In which of the nodes ``low``, at or below zero, does a step of size h cover the deficit of this species and feed its sinks?
    # This is one implicit step of the species alone, with its transport and without its sinks in these nodes. Where it would end
    # above zero, the sinks take the rest of the supply and keep the species at zero. Elsewhere they would run backwards.
    # A node that drops out takes supply from the nodes beside it, so others can follow.
    N = Y.shape[0]
    chem, sink, begin, end, source, share = np.empty((6, N))
    coupling, work = np.empty((5, N)), np.empty((5, N))
    _coupling_rows(s, system, coupling, source, share)
    _own_supply(h, s, Y, P, PG, Fc0, J_chem, low, source, share, chem, sink, begin)
    covered[:] = low
    for _ in range(_COVER_ROUNDS):
        now = np.where(covered, _AT_ZERO, sink)
        if not _implicit_step(h, coupling, now, begin, end, work) and not _pivoted_step(h, coupling, now, begin, end):
            break
        if not np.isfinite(end).all():
            break
        level, settled = np.where(covered, 0.0, end), True
        for n in range(N):
            if covered[n] and not Y[n, s] + h * _net_rate(n, level, chem, coupling, source, share) >= 0.0:
                covered[n] = settled = False
        if settled:
            return
    covered[:] = False


@jit
def _low_nodes(s, Y, band, fixed, low):
    # Mark the nodes in which this species is at or below zero and held. Return True if one of them has a deficit.
    found = False
    for n in range(len(low)):
        trace = 1e-3 * band[n, s]
        low[n] = band[n, s] <= Y[n, s] < -trace and not fixed[s, n]
        found = found or low[n] and Y[n, s] < trace
    return found


@jit
def _switch(s, Y, band, Y_read, Y_tan, low, covered, moved, tested):
    # Set the state for the slopes of this species in the nodes ``low``, and mark the deficits that are covered.
    for n in range(len(low)):
        if low[n]:
            state = Y_read[n, s] if covered[n] else min(Y_read[n, s], _CLIP_TANGENT * band[n, s])
            if covered[n] and Y[n, s] < 1e-3 * band[n, s]:
                tested[n, s], state = True, band[-1, s]
            if state != Y_tan[n, s]:
                Y_tan[n, s], moved[n] = state, True


@jit
def _flat(J, tested, flat):
    # Mark the covered species without a slope of their own at zero. Return whether there is one.
    for s in range(len(J)):
        flat[s] = tested[s] and abs(J[s, s]) < _FLAT
    return flat.any()


@jit
def _leave_flat(n, band, Y_tan, P, PG, ph_row, J_chem, ftmp, tested, moved, flat):
    # A sink such as V * C**2 / (K**2 + C**2) has no slope at zero. A species that starts there would jump over it, so its deficit
    # stays, with the slopes a little further up.
    state, again = Y_tan[n].copy(), False
    for s in range(len(flat)):
        if flat[s]:
            Y_tan[n, s] = -1e-9 * band[n, s]
    _tangent_slopes(n, Y_tan, P, PG, ph_row, J_chem, ftmp)
    for s in range(len(flat)):
        if flat[s] and J_chem[n, s, s] < -_FLAT:
            tested[n, s], moved[n] = False, True
        elif flat[s]:
            Y_tan[n, s], again = state[s], True
    if again:
        _tangent_slopes(n, Y_tan, P, PG, ph_row, J_chem, ftmp)


@jit
def _fill_fast(n, h, share, Y, Y_read, Y_tan, P, PG, ph_row, J_chem, ftmp, tested, moved, fill):
    # Fill the covered deficits of species with a fast sink. With a slow sink, or none, the partners feel when the species passes
    # zero. Only a step that starts at the deficit knows that, with the slopes of the lower side. The water shares its sink with the
    # reservoir, so there only this share of it empties the species.
    slow = False
    for s in range(Y.shape[1]):
        if tested[n, s] and h * share[n, s] * J_chem[n, s, s] <= -_FAST_SINK:
            fill[n, s] = -Y[n, s]
        elif tested[n, s]:
            Y_tan[n, s], slow = Y_read[n, s], True
    if slow:
        moved[n] = True
        _tangent_slopes(n, Y_tan, P, PG, ph_row, J_chem, ftmp)


@jit
def _cover(h, Y, P, PG, ph_row, Fc0, J_chem, band, system, Y_read, Y_tan, tan_flag, ftmp, fill, moved, tested):
    # Switch the sinks on where the supply covers the deficit of a species, and off elsewhere. Mark the covered deficits.
    N, S = Y.shape
    low, covered, flat, share = np.empty(N, np.bool_), np.empty(N, np.bool_), np.empty(S, np.bool_), np.ones((N, S))
    for k in range(len(system[8])):
        share[0, system[8][k]] = system[10][k] / system[11][k]
    for s in range(S):
        if _low_nodes(s, Y, band, system[5], low):
            _covered_nodes(h, s, Y, P, PG, Fc0, J_chem, low, system, covered)
            _switch(s, Y, band, Y_read, Y_tan, low, covered, moved, tested)
    for n in range(N):
        if moved[n]:
            _tangent_slopes(n, Y_tan, P, PG, ph_row, J_chem, ftmp)
        if _flat(J_chem[n], tested[n], flat):
            _leave_flat(n, band, Y_tan, P, PG, ph_row, J_chem, ftmp, tested, moved, flat)
        _fill_fast(n, h, share, Y, Y_read, Y_tan, P, PG, ph_row, J_chem, ftmp, tested, moved, fill)
        tan_flag[n] = tan_flag[n] or moved[n]


@jit
def _deficits(h, Y, F0, J_chem, band, fixed, fill):
    # Fill the round-off of a species that feeds its own growth, which cannot start below zero. Return whether there is a deficit.
    N, S = Y.shape
    deep = False
    for n in range(N):
        for s in range(S):
            y, edge = Y[n, s], band[n, s]
            if not edge <= y < 0.0 or fixed[s, n]:
                continue
            if y < 1e-3 * edge:
                deep = True
            elif J_chem[n, s, s] > 0.0 and F0[n, s] > 0.0:
                fill[n, s] = min(-y, h * F0[n, s])
    return deep


@jit
def _fill(h, Y, P, PG, ph_row, F0, Fc0, J_chem, band, system, border, Y_read, Y_tan, tan_flag, ftmp, opening, loss):
    # Let the supply of the step fill the held deficits first. The step starts at zero, and a constant loss as large as the
    # deficit is a part of its transport, so the sinks share only the rest of the supply. ``opening`` keeps what a repeated step
    # has to begin with, and the covered deficits for the test of the finished step.
    rhs_const, res_idx, res_S, res_den = system[3], system[8], system[9], system[11]
    Y_open, F_open, tan_open, flag_open, moved, tested = opening
    Y_open[:], F_open[:], loss[0][:], loss[1][:], moved[:], tested[:] = Y, F0, rhs_const, res_S, False, False
    fill = np.zeros_like(Y)
    if _deficits(h, Y, F0, J_chem, band, system[5], fill):
        tan_open[:], flag_open[:] = Y_tan, tan_flag
        _cover(h, Y, P, PG, ph_row, Fc0, J_chem, band, system, Y_read, Y_tan, tan_flag, ftmp, fill, moved, tested)
        _new_border(J_chem, moved, system, border)
    if np.any(fill):
        Y += fill
        loss[0][:] = rhs_const - fill.T / h
        for k in range(len(res_idx)):
            loss[1][k] -= res_den[k] * fill[0, res_idx[k]] / h
        _total_rates(Y, Fc0, system, loss, F0)


@jit
def _new_border(J_chem, moved, system, border):
    if moved[0] and len(system[8]) > 0:
        res_refresh_jac(J_chem, system[4], system[8], border[0], border[1], border[2])


@jit
def _take_back(filled, Y, F0, P, PG, ph_row, J_chem, system, border, Y_tan, tan_flag, ftmp, opening):
    # The last attempt was rejected. Begin again with the state, the rates and the slopes before the fill.
    if not filled:
        return
    Y_open, F_open, tan_open, flag_open, moved, _ = opening
    Y[:], F0[:] = Y_open, F_open
    for n in range(len(moved)):
        if moved[n]:
            Y_tan[n], tan_flag[n] = tan_open[n], flag_open[n]
            _tangent_slopes(n, Y_tan, P, PG, ph_row, J_chem, ftmp)
    _new_border(J_chem, moved, system, border)


@jit
def _book_fill(Y, opening, res_idx, res_m0, top_flux, dz_accum):
    # The stages of the water contain the loss that fills its deficit, but its change is the whole one.
    for k in range(len(res_idx)):
        fill = Y[0, res_idx[k]] - opening[0, res_idx[k]]
        top_flux[res_idx[k]] -= res_m0[k] * fill
        dz_accum[k] += fill


@jit
def _total_rates(Y, Fc, system, source, F):
    diag_t, sub_t, sup_t, _, pinned, _, L_face, R_face, res_idx, _, res_m0, res_den, res_alpha, res_Wirr = system
    add_transport_rhs(Y, Fc, diag_t, sub_t, sup_t, source[0], pinned, F)
    if len(res_idx) > 0:
        res_add_rhs(Y, Fc, pinned, res_idx, source[1], res_m0, res_den, res_alpha, res_Wirr, L_face, R_face, F)


@jit
def _is_backwards(R0, R2, R3, change):
    # Has the amount of one of these reactions the other sign than all the rates that it is made of?
    for r in range(len(R0)):
        booked = _B12 * R0[r] + _B3 * R2[r] + _B4 * R3[r] + change[r]
        if booked < 0.0 <= min(R0[r], R2[r], R3[r]) or booked > 0.0 >= max(R0[r], R2[r], R3[r]):
            return True
    return False


@jit
def _books_backwards(n, P, PG, Fc0, J_chem, stages, amounts, change):
    # Would the step book such an amount in this node, for a species or for a named rate?
    K0, K1, K2, K3, _, _ = stages
    Fc2, Fc3, R0, R2, R3, dRw, Y_read, Y_tan, tan_flag, w_vec, rtmp = amounts
    for s in range(len(change)):
        w_vec[n, s] = _B1 * K0[n, s] + _B2 * K1[n, s] + _B3 * K2[n, s] + _B4 * K3[n, s]
    for s in range(len(change)):
        change[s] = 0.0
        for j in range(len(change)):
            change[s] += J_chem[n, s, j] * w_vec[n, j]
    _node_rates_jvp(n, Y_read, w_vec, P, PG, R0, dRw, Y_tan, tan_flag, rtmp)
    return _is_backwards(Fc0[n], Fc2[n], Fc3[n], change) or _is_backwards(R0[n], R2[n], R3[n], dRw[n])


@jit
def _runs_back(P, PG, Fc0, J_chem, tested, stages, amounts):
    # The supply of a covered deficit was too small in the end: a reaction of this node runs backwards. The fill of round-off is
    # never more than the net rate brings, so only a real deficit can do this. A washout fills round-off in every step: 8 attempts,
    # and 4,161 if it counts too.
    vs, vn, change = -1, -1, np.empty(tested.shape[1])
    for n in range(len(tested)):
        for s in range(tested.shape[1] if vs < 0 else vs):
            if tested[n, s]:
                if _books_backwards(n, P, PG, Fc0, J_chem, stages, amounts, change):
                    vs, vn = s, n
                break
    return vs, vn


@jit
def _is_fast(n, s, h, Y, J_chem, fixed, atol):
    # Below one atol, with a sink of its own that is faster than the step: such a species follows its supply.
    return abs(Y[n, s]) < atol[s] and not fixed[s, n] and -h * J_chem[n, s, s] > 1.0


@jit
def _feeds_itself(h, s, J_chem, system):
    # Would this species, alone in the column with its transport, grow faster than such a step can follow? The matrix
    # 1 - h (J + transport) of the species loses its positive pivots at the first h at which that is so. Transport that carries
    # the species away faster than it grows keeps them positive. Flow with little mixing on a coarse grid can give two neighbours
    # couplings of different signs, and then a negative pivot can also come from a stable oscillation. Two proofs of growth are
    # left: an odd number of negative pivots (the determinant is negative, so there is a real eigenvalue above 1 / h), and a mean
    # of the diagonal above 1 / h (it is also the mean of the eigenvalues). Growth in a small part of the column can be missed if
    # an even number of its rates is too fast for the step.
    diag_t, sub_t, sup_t, pinned = system[0], system[1], system[2], system[4]
    mixed, most = (np.sign(sub_t[s]) * np.sign(sup_t[s]) < 0.0).any(), J_chem[:, s, s].max()
    while h * most > 1.0:
        pivot, lower, turns, excess = np.inf, 0.0, 0, 0.0
        for n in range(len(J_chem)):
            if n > 0:
                lower = h * sub_t[s, n - 1] * (h * sup_t[s, n - 1])
            gain = 1.0 if pinned[s, n] else h * (J_chem[n, s, s] + diag_t[s, n])
            excess += gain - 1.0
            # A zero counts as a negative pivot, so the next one has to see it as negative too.
            pivot = np.inf if pinned[s, n] else 1.0 - gain - lower / pivot or -1e-300
            turns += not pivot > 0.0
        if turns % 2 or excess > 0.0:
            return True
        if not mixed:
            return turns > 0
        h *= 0.5
    return False


@jit
def _turns_around(h, Y, Ynew, F0, J_chem, system, atol):
    # Below one atol, a net gain can end as a loss, and the error test does not see it. The matrix of the step changes its sign
    # near h J = 2: a species that feeds its own growth would then shrink. A sink without a slope at zero, such as k * C**2, is
    # not in the matrix: a step that ends below zero took more than there was.
    N, S = Y.shape
    for s in range(S):
        slow = False
        for n in range(N):
            # A deficit that the step cannot fill has the rates of zero until the end of the step.
            if -1e-3 * atol[s] <= Y[n, s] < atol[s] and F0[n, s] > 0.0 and not system[4][s, n]:
                if Ynew[n, s] < -1e-3 * atol[s]:
                    return s, n
                if h * J_chem[n, s, s] > 1.0 and not slow:
                    slow = not _feeds_itself(h, s, J_chem, system)
                    if not slow:
                        return s, n
    return -1, -1


@jit
def _end_rates(h, final, Y, Ynew, P, PG, ph_row, J_chem, band, atol, system, end, rtmp):
    # Evaluate the end of the step in the nodes with a fast sink. Nobody uses the slopes after the last step of a column step.
    known, Y1, F1, Fc1, J1, ftmp1 = end
    N, S = Y.shape
    _without_traces(Ynew, band, Y1)
    for n in range(N):
        Fc1[n] = 0.0
        for s in range(S):
            if _is_fast(n, s, h, Y, J_chem, system[4], atol):
                known[n] = 1
                break
        if known[n] and not _node_end(n, final, Y1, P, PG, ph_row, Fc1, J1, ftmp1, rtmp):
            known[:] = 0
            return False
    if not known.any():
        return False
    _total_rates(Ynew, Fc1, system, (system[3], system[9]), F1)
    return True


@jit
def _node_end(n, final, Y1, P, PG, ph_row, Fc1, J1, ftmp1, rtmp):
    if final:
        _rhs_rates(Y1[n], P[n], PG[n], Fc1[n], rtmp)
        return (ph_row < 0 or not np.isnan(Fc1[n, ph_row])) and _node_rhs_finite(Fc1[n], ph_row)
    _node_slopes(n, Y1, P, PG, Fc1, J1, ftmp1)
    return (ph_row < 0 or not np.isnan(Fc1[n, ph_row])) and _node_jac_finite(Fc1[n], J1[n], ph_row)


@jit
def _read_changes(n, h, Y, Ynew, J_chem, band, gap, change):
    # Forget what the step did to deficits below 1e-3 atol: the rates read them as zero.
    for j in range(len(change)):
        edge = 1e-3 * band[n, j]
        change[j] = (0.0 if edge <= Ynew[n, j] < 0.0 else Ynew[n, j]) - (0.0 if edge <= Y[n, j] < 0.0 else Y[n, j])
        unread = Ynew[n, j] - Y[n, j] - change[j]
        if unread != 0.0:
            for s in range(len(gap)):
                gap[s] += h * J_chem[n, s, j] * unread


@jit
def _forecast_gap(n, h, Y, Ynew, start, stages, F1, band, fixed, rest, atol, rtol, gap, change):
    # How far are the reaction rates at the end of the step from their forecast with the slopes of its start? A sink that ends
    # inside a step leaves this trace, but the error estimate hardly sees it.
    F0, J_chem, opening = start[0], start[2], start[3]
    K0, K1, K2, K3, F2, F3 = stages
    found = False
    for s in range(len(gap)):
        # The stages contain the product of the slopes and the change. Their rates contain the loss that fills a deficit.
        gap[s] = h * (F0[n, s] + F1[n, s] + F2[n, s] + F3[n, s]) - 2.0 * (K0[n, s] + K1[n, s] + 7.0 / 3.0 * K2[n, s] + K3[n, s])
        gap[s] -= Y[n, s] - opening[n, s]
    _read_changes(n, h, Y, Ynew, J_chem, band, gap, change)
    for s in range(len(gap)):
        off = abs(gap[s]) > _FORECAST_MISS * (atol[s] + rtol * abs(Y[n, s])) and not fixed[s, n] and not rest[s]
        gap[s] = gap[s] if off else 0.0
        found = found or off
    return found


@jit
def _gap_stays(n, h, Y, J_chem, J1, atol, rtol, gap, change):
    # The mean of the slopes at both ends is exact for a product of two species. What is left is a rate that switched inside the step.
    for s in range(len(gap)):
        if gap[s] != 0.0:
            miss = gap[s]
            for j in range(len(gap)):
                miss += 0.5 * h * (J_chem[n, s, j] - J1[n, s, j]) * change[j]
            if abs(miss) > _FORECAST_MISS * (atol[s] + rtol * abs(Y[n, s])):
                return s
    return -1


@jit
def _misfeeds(n, h, Y, Ynew, P, PG, F1, J_chem, J1, rest, lost, atol, rtol, work):
    # The step did not follow a change of the sinks. The partners got the lost supply in the shares of the start.
    s = _moved_shares(lost, J_chem[n], J1[n], Y[n], atol, rtol)
    fed = (lost > 0.0) & (F1[n] > 0.0)
    if s >= 0 or not fed.any():
        return s
    # The supply lifts the species from this end value, and its sinks can have other shares there.
    y, supply = np.where(rest, np.maximum(Ynew[n], 0.0), Ynew[n]), np.where(fed, lost, 0.0)
    return _moved_shares(supply, J_chem[n], _lift(h, y, fed, supply, P[n], PG[n], work), Y[n], atol, rtol)


@jit
def _lost_supply(n, h, Y, Ynew, F1, J_chem, band, fixed, atol, more, rest, lost):
    # At rest, below one atol, the net rate of a species is near zero at the end of the step. What is left went to its partners.
    # A species outside the band has no slopes below zero. Where one passes zero, the shares of its partners change with it, and
    # a shorter step may not settle them. Return whether there is one. Then the node counts only if there are more rejections left.
    least, loose = _CLIP_GROWTH * np.min(atol), False
    for s in range(len(rest)):
        rest[s] = abs(Ynew[n, s]) < atol[s] and _is_fast(n, s, h, Y, J_chem, fixed, atol)
        lost[s] = h * abs(F1[n, s])
        if not (rest[s] and lost[s] > least):
            lost[s] = 0.0
        loose = loose or np.isnan(band[n, s]) and (Y[n, s] < 0.0) != (Ynew[n, s] < 0.0)
    if loose and not more:
        lost[:] = 0.0
    return loose


@jit
def _check_node(n, h, final, Y, Ynew, P, PG, ph_row, start, stages, band, atol, rtol, fixed, end, marks, work, more):
    # Return a species that needs a shorter step, and whether this counts toward the limit of such rejections. The tests that
    # count run only if there are more left.
    J_chem = start[2]
    known, Y1, F1, Fc1, J1, ftmp1 = end
    rest, lost, gap, change = marks
    loose = _lost_supply(n, h, Y, Ynew, F1, J_chem, band, fixed, atol, more, rest, lost)
    off = more and _forecast_gap(n, h, Y, Ynew, start, stages, F1, band, fixed, rest, atol, rtol, gap, change)
    if final and not (off or lost.any()):
        return -1, False
    if _hold(n, Y1, F1, band, Y1) or final:
        known[n] = 2 * _tangent_slopes(n, Y1, P, PG, ph_row, J1, ftmp1)
    s = _misfeeds(n, h, Y, Ynew, P, PG, F1, J_chem, J1, rest, lost, atol, rtol, work)
    if s < 0 and off:
        return _gap_stays(n, h, Y, J_chem, J1, atol, rtol, gap, change), True
    return s, loose


@jit
def _end_checks(h, final, Y, Ynew, P, PG, ph_row, start, stages, amounts, band, atol, rtol, system, end, work, more):
    # Check the end of a step for the species that start it below one atol, where the error test sees nothing. Return the entry
    # that needs a shorter step, and whether this counts toward the limit of such rejections.
    F0, Fc0, J_chem, _, tested = start
    # The water above a reservoir has its own equation and is not checked, like a fixed value.
    known, fixed = end[0], system[4]
    N, S = Y.shape
    vs, vn = _runs_back(P, PG, Fc0, J_chem, tested, stages, amounts)
    if vs < 0:
        vs, vn = _turns_around(h, Y, Ynew, F0, J_chem, system, atol)
    if vs >= 0 or not _end_rates(h, final, Y, Ynew, P, PG, ph_row, J_chem, band, atol, system, end, amounts[-1]):
        return vs, vn, False
    marks = np.empty(S, np.bool_), np.empty(S), np.empty(S), np.empty(S)
    for n in range(N):
        if known[n] > 0:
            s, off = _check_node(
                n, h, final, Y, Ynew, P, PG, ph_row, start, stages, band, atol, rtol, fixed, end, marks, work, more and vs < 0)
            if s >= 0 and not off:
                return s, n, False
            if s >= 0:
                vs, vn = s, n
    return vs, vn, vs >= 0
"""

_CLIP_EDITS = (
    ('v >= 1e-3 * band[s] else v', 'v >= 1e-3 * band[n, s] else v'),
    ('        if v >= band[s] and v < 1e-3 * band[s] and F0[n, s] > 0.0:\n            Y_tan[n, s] = 0.0\n',
     '        if v >= band[n, s] and v < 1e-3 * band[n, s] and F0[n, s] > 0.0:\n            Y_tan[n, s] = band[-1, s]\n'),
    ('    band = np.empty(Y.shape[1])\n', """    band = _new_band(floor, atol, Y.shape[0])
    kept = np.empty_like(band)
    ftmp1 = np.empty(Y.shape[1])
    Y1, F1, Fc1, J1 = np.empty_like(Y), np.empty_like(Y), np.empty_like(Y), np.empty_like(J_chem)
    work = np.empty(Y.shape[1]), np.empty(Y.shape[1]), np.empty(Y.shape[1]), np.empty((Y.shape[1], Y.shape[1]))
    system = (diag_t, sub_t, sup_t, rhs_const, pinned, pinned_eff, L_face, R_face,
              res_idx, res_S, res_m0, res_den, res_alpha, res_Wirr)
    # The last solve of a column step runs without the checks at the ends of a step.
    checks, filled = counters[12] >= 0, False
    missed = 0
    opening = (np.empty_like(Y), np.empty_like(Y), np.empty_like(Y), np.empty_like(tan_flag), np.empty_like(tan_flag),
               np.empty(Y.shape, np.bool_))
    loss, border = (np.empty_like(rhs_const), np.empty_like(res_S)), (res_eps, B_res, C_node0)
"""),
    ('        step, is_final = _next_step(dt - t, h, max_step)\n', """        _take_back(filled, Y, F0, P, PG, ph_row, J_chem, system, border, Y_tan, tan_flag, ftmp, opening)
        filled = False
        step, is_final = _next_step(dt - t, h, max_step)
"""),
    ('        stage_rc, err = _attempt_step(\n', """        source = rhs_const, res_S
        if checks:
            _fill(step, Y, P, PG, ph_row, F0, Fc0, J_chem, band, system, border, Y_read, Y_tan, tan_flag, ftmp, opening, loss)
            source, filled = loss, True
        stage_rc, err = _attempt_step(
"""),
    ('\n            diag_t, sub_t, sup_t, rhs_const, pinned, pinned_eff, L_face, R_face, rtol, atol,\n            res_idx, res_S,',
     '\n            diag_t, sub_t, sup_t, source[0], pinned, pinned_eff, L_face, R_face, rtol, atol,\n            res_idx, source[1],'),
    ('    for s in range(Y.shape[1]):\n        band[s] = -atol[s] if np.isfinite(floor[s]) else np.nan\n', ''),
    ('    if not is_final and step < 16.0 * _EPS * max(abs(t0 + t), dt):\n',
     '    if not is_final and (t + step == t or dt < _TIME_SHARE * abs(t0) and step < 16.0 * _EPS * abs(t0 + t)):\n'),
    ('        vs, vn = _check_floors(Ynew, pinned, floor, res_idx, res_floor)\n', """        stages = K0, K1, K2, K3, F2, F3
        kept[:] = band
        vs, vn = _check_floors(Ynew, pinned, floor, res_idx, res_floor)
        if vs < 0:
            vs, vn = _loses_supply(
                step, Y, Y2, Ynew, P, PG, Fc0, Fc2, Fc3, J_chem, stages, Y_tan, tan_flag, band, floor, atol, rtol, system, work)
"""),
    ('        _accept_step(\n', """        if checks:
            vs, vn, off = _end_checks(
                step, is_final, Y, Ynew, P, PG, ph_row, (F0, Fc0, J_chem, opening[0], opening[-1]), stages,
                (Fc2, Fc3, R0, R2, R3, dRw, Y_read, Y_tan, tan_flag, w_vec, rtmp), band, atol, rtol, system,
                (known, Y1, F1, Fc1, J1, ftmp1), work, missed < _FORECAST_LIMIT)
            if vs >= 0:
                counters[1] += 1
                counters[2] += 1
                missed += off
                known[:], band[:] = 0, kept
                prev_rejected, last_vs, last_vn, h = True, vs, vn, 0.5 * step
                continue
            _book_fill(Y, opening[0], res_idx, res_m0, top_flux, dz_accum)
        _accept_step(
"""),
    ('        t = _advance_time(t, step, dt, is_final)\n', """        t = _advance_time(t, step, dt, is_final)
        filled = False
        if known.any():
            # The next step starts with these rates and slopes.
            Fc0, Fc1, J_chem, J1, ftmp, ftmp1 = Fc1, Fc0, J1, J_chem, ftmp1, ftmp
"""),
)


_CROSSING_SOURCE = r"""

@jit
def _cycle_unit(distance, Y, gradient, time_row, rtol, atol):
    unit = 0.0
    for j in range(len(Y)):
        slope = abs(gradient[j])
        if not np.isfinite(slope):
            return np.inf
        size = abs(Y[j])
        if j != time_row and slope * size > _CARRIES * distance:
            unit += slope * (atol[j] + rtol * size)
    return unit


@jit
def _count_turns(Y, g, G, side, near, turns, time_row, rtol, atol):
    most = 0
    for n in range(g.shape[0]):
        for r in range(g.shape[1]):
            now = g[n, r] > 0.0
            turned = now != side[n, r]
            side[n, r] = now
            if not (turned or near[n, r]):
                continue
            distance = abs(g[n, r])
            unit = _cycle_unit(distance, Y[n], G[n, r], time_row, rtol, atol)
            if not distance < unit < np.inf:
                near[n, r] = False
                turns[n, r] = 0
            elif turned:
                turns[n, r] += int(near[n, r])
                near[n, r] = True
                most = max(most, turns[n, r])
    return most


@jit
def _path(g, slope, K0, K1):
    mid = end = 0.0
    for j in range(len(slope)):
        if slope[j] != 0.0:
            half, change = K0[j], 0.5 * (K0[j] + K1[j])
            if half != 0.0:
                mid += slope[j] * half
            if change != 0.0:
                end += slope[j] * change
    return g + mid, g + end


@jit
def _below(a, b):
    low, high = np.minimum(a, b), np.maximum(a, b)
    if low >= 0.0:
        return 0.0
    return -0.5 * (a + b) if high <= 0.0 else 0.5 * low / (high / low - 1.0)


@jit
def _is_fed(D, unit, r):
    for i in range(len(unit)):
        if unit[i] != 0.0 and D[i, r] != 0.0:
            return True
    return False


@jit
def _takes_over(h, rest, J, g, G, D, unit, amount, scale, matrix, pivots, b):
    S = len(b)
    for i in range(S):
        b[i] = 0.0
        for j in range(S):
            matrix[i, j] = unit[i] * J[i, j]
        if unit[i] != 0.0:
            for r in range(len(g)):
                if amount[r] == 0.0 or D[i, r] == 0.0:
                    continue
                feed = unit[i] * D[i, r]
                b[i] += h * feed * amount[r]
                for j in range(S):
                    matrix[i, j] += feed * G[r, j] if g[r] <= 0.0 else -feed * G[r, j]
        for j in range(S):
            matrix[i, j] = (1.0 if i == j else 0.0) - _GAMMA * h * rest * matrix[i, j]
            if not np.isfinite(matrix[i, j]):
                return False
        if not np.isfinite(b[i]):
            return False
    if not _lu_inplace(matrix, pivots):
        return False
    _lu_solve_vec(matrix, pivots, b)
    for i in range(S):
        if not abs(b[i]) <= _TAKEOVER * scale[i]:
            return False
    return True


@jit
def _node_share(h, y, trial, K0, K1, J, g, G, D, unit, rtol, atol, amount, zero, own, scale, matrix, pivots, b):
    stops = False
    for r in range(len(g)):
        amount[r] = own[r] = 0.0
        if g[r] > 0.0 and _is_fed(D, unit, r):
            mid, end = _path(g[r], G[r], K0, K1)
            if not (mid >= 0.0 and end >= 0.0):
                amount[r] = 0.5 * (_below(g[r], mid) + _below(mid, end))
                first = 0.5 + 0.5 / (1.0 - end / mid) if mid >= 0.0 else 0.5 / (1.0 - mid / g[r])
                zero[r] = first if np.isfinite(first) else 0.0
                stops = True
    if not stops:
        return 1.0
    norm = 0.0
    for i in range(len(y)):
        scale[i] = atol[i] + rtol * max(abs(y[i]), abs(trial[i]))
        reverse = 0.0
        for r in range(len(g)):
            if amount[r] != 0.0 and unit[i] != 0.0:
                part = abs(unit[i] * D[i, r]) * amount[r]
                reverse += part
                own[r] = max(own[r], h * part / scale[i])
        reverse *= h / scale[i]
        norm = max(norm, reverse) if np.isfinite(reverse) else np.inf
    if norm <= 1.0:
        return 1.0
    # Clamps with less than an equal share of a unit set neither the retry nor the time of a takeover.
    count = 0
    for r in range(len(g)):
        count += amount[r] != 0.0
    limit = min(1.0 / count, np.max(own)) if norm < np.inf else 0.0
    root, last = 1.0, 0.0
    for r in range(len(g)):
        if amount[r] != 0.0 and not own[r] < limit:
            root, last = min(root, zero[r]), max(last, zero[r])
    if norm < np.inf:
        starts = False
        for r in range(len(g)):
            if g[r] <= 0.0 and _is_fed(D, unit, r):
                mid, end = _path(g[r], G[r], K0, K1)
                amount[r] = 0.5 * (_below(-g[r], -mid) + _below(-mid, -end))
                starts |= amount[r] > 0.0
        if starts and _takes_over(h, 1.0 - last, J, g, G, D, unit, amount, scale, matrix, pivots, b):
            return 1.0
    return min(max(root, _MIN_SHARE), _MAX_SHARE)


@jit
def _crossing_share(h, Y, Ynew, K0, K1, J_chem, watch, rtol, atol):
    _, g, G, D, _, unit, amount, zero, own, scale, matrix, pivots, b = watch
    share = 1.0
    for n in range(Y.shape[0]):
        for start, stop in _CROSSING_LISTS:
            rows = slice(start, stop)
            share = min(share, _node_share(h, Y[n], Ynew[n], K0[n], K1[n], J_chem[n], g[n, rows], G[n, rows],
                                           D[n, :, rows], unit[n], rtol, atol, amount[rows], zero[rows],
                                           own[rows], scale, matrix, pivots, b))
    return share


@jit
def _new_watch(N, S, pinned_eff, res_idx, res_eps):
    unit = np.empty((N, S))
    for n in range(N):
        for s in range(S):
            unit[n, s] = 0.0 if pinned_eff[s, n] else 1.0
    for k in range(res_idx.shape[0]):
        unit[0, res_idx[k]] = res_eps[k]
    R = _CROSSINGS
    return (np.empty(S), np.empty((N, R)), np.empty((N, R, S)), np.empty((N, S, R)), np.empty(R),
            unit, np.empty(R), np.empty(R), np.empty(R), np.empty(S), np.empty((S, S)), np.empty(S, dtype=np.int64), np.empty(S))
"""

# ``ftmp`` carries the watch arrays through the driver.
_CROSSING_EDITS = (
    ('    _rhs_jac(Y[n], P[n], PG[n], Fc[n], J_chem[n])\n',
     '    _rhs_jac_crossings(Y[n], P[n], PG[n], Fc[n], J_chem[n], ftmp[1][n], ftmp[2][n], ftmp[3][n])\n'),
    ('def _tangent_slopes(n, Y, P, PG, ph_row, J_chem, ftmp):\n    _rhs_jac(Y[n], P[n], PG[n], ftmp, J_chem[n])\n',
     'def _tangent_slopes(n, Y, P, PG, ph_row, J_chem, watch):\n    ftmp = watch[0]\n'
     '    _rhs_jac_crossings(Y[n], P[n], PG[n], ftmp, J_chem[n], watch[4], watch[2][n], watch[3][n])\n'),
    ('    ftmp = np.empty(Y.shape[1])\n',
     '    ftmp = _new_watch(Y.shape[0], Y.shape[1], pinned_eff, res_idx, res_eps)\n'
     '    crossing_limit, crossed = counters[12], 0\n'
     '    cycle_limit, time_row = counters[14], counters[16]\n'
     '    turns = np.zeros((Y.shape[0], _CROSSINGS), dtype=np.int64)\n'
     '    near = np.zeros((Y.shape[0], _CROSSINGS), dtype=np.bool_)\n'),
    ('    t = 0.0\n    fresh_jac = False\n',
     '    side = ftmp[1] > 0.0\n    t = 0.0\n    fresh_jac = False\n'),
    ('        fresh_jac = False\n',
     '        if fresh_jac and cycle_limit >= 0:\n'
     '            most = _count_turns(Y, ftmp[1], ftmp[2], side, near, turns, time_row, rtol, atol)\n'
     '            counters[15] = max(counters[15], most)\n'
     '            if 0 < cycle_limit < most:\n'
     '                _set_failure(counters, step_info, 6, t0 + t, step, -1, -1)\n'
     '                return\n'
     '        fresh_jac = False\n'),
    ('            prev_rejected, last_vs, last_vn, h = True, vs, vn, 0.5 * step\n            continue\n',
     '            prev_rejected, last_vs, last_vn, h = True, vs, vn, 0.5 * step\n            continue\n'
     '        if crossing_limit >= 0:\n'
     '            share = _crossing_share(step, Y, Ynew, K0, K1, J_chem, ftmp, rtol, atol)\n'
     '            if share < 1.0:\n'
     '                if crossed < crossing_limit:\n'
     '                    crossed += 1\n'
     '                    counters[1] += 1\n'
     '                    prev_rejected, last_vs, last_vn, h = True, -1, -1, share * step\n'
     '                    continue\n'
     '                counters[13] += 1\n'
     '            crossed = 0\n'),
)

_LU_IMPORT = ('    violates_reservoir_floor, add_transport_rhs,',
              '    _lu_inplace, _lu_solve_vec, violates_reservoir_floor, add_transport_rhs,')

# The refill check releases species for the end of a step. A step that the crossing check rejects has no such end.
_CLIP_CROSSING_EDITS = (
    ('    ftmp1 = np.empty(Y.shape[1])\n',
     '    ftmp1 = _new_watch(Y.shape[0], Y.shape[1], pinned_eff, res_idx, res_eps)\n'),
    ('                    crossed += 1\n', '                    crossed += 1\n                    band[:] = kept\n'),
)


@cache
def driver(clipped, crossings):
    """Return the driver template with the checks that a model needs.

    The text is kept for the life of the process. A test that patches a constant or a source string that goes into it
    has to call ``driver.cache_clear()`` before and after.
    """
    from porousmedialab import _monolithic_numba
    source = _monolithic_numba.MONOLITHIC_DRIVER_SOURCE
    if clipped or crossings:
        source = _edit(source, (_LU_IMPORT,))
    if clipped:
        source = _edit(source, _CLIP_EDITS) + f"""
_CLIP_TANGENT = {CLIP_TANGENT!r}
_CLIP_GROWTH = {CLIP_GROWTH!r}
_LEVEL_ROUNDS = {LEVEL_ROUNDS!r}
_COVER_ROUNDS = {COVER_ROUNDS!r}
_AT_ZERO = {AT_ZERO!r}
_FAST_SINK = {FAST_SINK!r}
_FLAT = {FLAT!r}
_TIME_SHARE = {TIME_SHARE!r}
_FORECAST_MISS = {FORECAST_MISS!r}
_FORECAST_LIMIT = {FORECAST_LIMIT!r}
""" + _CLIP_SOURCE
    if crossings:
        source = _edit(source, _CROSSING_EDITS) + f"""
_TAKEOVER = {_TAKEOVER!r}
_CARRIES = {_CARRIES!r}
_MIN_SHARE = {_MIN_SHARE!r}
_MAX_SHARE = {_MAX_SHARE!r}
""" + _CROSSING_SOURCE
    if clipped and crossings:
        source = _edit(source, _CLIP_CROSSING_EDITS)
    return source


def _edit(source, edits):
    for anchor, replacement in edits:
        if source.count(anchor) != 1:
            raise RuntimeError(f'monolithic driver expected one occurrence of {anchor!r}')
        source = source.replace(anchor, replacement)
    return source


TIME_PARTS = 10  # largest internal step in a column step in which TIME bends a rate: this part of the column step
_TIME_SHARES = np.linspace(0.0, 1.0, 4 * TIME_PARTS + 1)


def _time_functions(program, row):
    """Return a function of (state, constants) for every part of the rates that depends on TIME alone, and which parts are whole."""
    from porousmedialab import reaction_ir
    moves = _time_nodes(program.ir, row)
    parts = [i for i in moves if moves[i]]
    whole = _whole_nodes(program.ir, moves)
    scope = dict(reaction_ir._KERNEL_SCOPE)
    # The kernel of the rates: a branch that is not selected cannot raise an error there.
    exec(reaction_ir._emit_kernel(replace(program.ir, ph_root=None), 'parts', program.constant_names, parts,
                                  [f"    return [{', '.join(f'v{i}' for i in parts)}]"]), scope)
    return scope['parts'], [i in whole for i in parts]


def _time_nodes(ir, row):
    """Return {node: does it depend on TIME} for every node of the rates that reads only TIME and constants."""
    from porousmedialab import _implicit_ph, reaction_ir
    moves = {}
    for i in reaction_ir._reachable(ir.nodes, (*ir.rates, *ir.dcdt)):
        op, args, payload = ir.nodes[i]
        if op == 'species':
            if payload == row:
                moves[i] = True
        elif op not in _implicit_ph.OPS and all(a in moves for a in args):
            moves[i] = any(moves[a] for a in args)
    return moves


def _whole_nodes(ir, moves):
    """Return the nodes that are a rate or meet a species. Others are arguments of these, such as TIME in where(TIME > 5, 1, 0)."""
    from porousmedialab import reaction_ir
    roots = {*ir.rates, *ir.dcdt}
    return roots.union(*(ir.nodes[i][1] for i in reaction_ir._reachable(ir.nodes, roots) if i not in moves))


def _changes_little(value, share, whole):
    value = np.atleast_2d(np.asarray(value, dtype=float))
    value = value[np.isfinite(value).any(axis=-1)]    # a part without any value belongs to a branch that is not selected
    line = value[..., :1] + share * (value[..., -1:] - value[..., :1])
    size = np.abs(value).max(axis=-1, keepdims=True)
    moved = value.max(axis=-1, keepdims=True) - value.min(axis=-1, keepdims=True)
    return (np.abs(value - line) <= 0.1 * size).all() and (not whole or (moved <= 0.5 * size).all())


def _time_parts(program, constants, names, t0, width, cache):
    """Yield every part of the rates that depends on TIME alone at 41 times of the column step, and whether it is whole."""
    from porousmedialab import reaction_ir
    kept = cache.get('monolithic_time_functions')
    if kept is None or kept[0] is not program:
        kept = cache['monolithic_time_functions'] = (program, *_time_functions(program, names.index('TIME')))
    state = np.zeros((len(names), 4 * TIME_PARTS + 1))
    state[names.index('TIME')] = t0 + _TIME_SHARES * width
    bound = [reaction_ir._constant_at(constants[k], slice(None), program.size) for k in program.constant_names]
    return zip(kept[1](state, [value[:, None] if np.ndim(value) else value for value in bound]), kept[2])


def step_limit(program, constants, names, t0, width, max_step, cache):
    """Return the largest internal step. A pulse that depends on TIME can lie between the ends of a long step, where
    no test of the solver sees it. So the step is limited if a part of the rates that depends on TIME alone bends by more
    than a tenth of its size inside the column step, or if a whole part changes by more than half of it."""
    if program is None or 'TIME' not in names:
        return max_step
    try:
        with np.errstate(all='ignore'):
            if all(_changes_little(value, _TIME_SHARES, whole)
                   for value, whole in _time_parts(program, constants, names, t0, width, cache)):
                return max_step
    except Exception:    # This look ahead must not end a run. If the error matters, the rates raise it too. Else the limit is safe.
        pass
    limit = width / TIME_PARTS
    return limit if max_step is None else min(limit, max_step)
