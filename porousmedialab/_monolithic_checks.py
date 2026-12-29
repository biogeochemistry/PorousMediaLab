"""Compiled step checks of the monolithic Rodas3 solver, added to its driver as text edits.

Depletion: a reaction that removes a 'clip' species keeps its rate for the whole
step, so the species ends below zero and the clip returns it as new mass. The
check rejects such a step. An entry passes if a smaller step cannot help: it is
below the floor already at the start, or the chemistry removes as much without the
species, at the start or at the end of the step. In the nodes that such a step took
below the floor, the driver then takes the tangent of a slightly negative 'clip' entry
just above zero, as it does at zero for 'raise' species.

Refill: the tangent holds a species at zero, also if its real sink ends inside the
step. So the driver asks where the species would go from its start, if all others were as
they are at a quarter, at the middle and at the end of the step. The answer comes from two
implicit half steps of this species alone over the column, with its transport, irrigation
and reservoir and with its own sinks as straight lines through zero. If the step reached
less than a quarter of this growth, after a quarter of an atol is taken off, the driver
repeats the step with half the size. This must be true from one atol, where the end of a
sink shows, and from the own values of the species, from which a profile at rest does not
grow as long as the others keep it at rest. If a species feeds its own growth at the end
of the step, the driver drops the tangent. The tangent and this test cover all reacting
'clip' species of a node where one ran out: the tangent of one makes the steps longer for
the others as well. This test always covers the 'raise' species, in all nodes in which they
have a sink of their own. Their tangent is at zero from the start.

Direction: a held species passes its supply on through its sinks, in the shares that
the tangent has at the start of the step. If one of two sinks ends inside the step, the
species stays at zero, but its partners get the wrong amounts. So the driver compares
the shares with those at the middle and at the end of the step. This test covers the same
species as the refill test.

Without a depletion or a small 'raise' entry the steps are those of the plain driver. Steps
can get as small as time resolves: a fast precipitation that uses up its metal at the start
of a column step needs steps far below round-off of dt.

Crossing: the linear model of a step runs a clamped rate in reverse after its
argument crosses zero. The check follows the argument through the linear state at
h/2 and h. Two backward Euler substeps lead there and the first two stages already
contain them: the changes are K0 and (K0 + K1) / 2. If the amount in reverse
exceeds one tolerance unit, the step is retried up to the point where the first
rate reaches zero. If another watched clamp starts in the same node, the net effect
decides.
"""

from functools import cache

import numpy as np


CLIP_TANGENT = 1e-9   # in units of atol: far below any half-saturation constant, or the partners of the species lose mass
CLIP_HOLD = 0.1       # in units of atol: a species below this refills first, its later growth starts from there
CLIP_GROWTH = 0.25    # in tolerance units: growth that one step may hold back, or supply that it may send to the wrong partner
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
        eligibility = np.asarray(program.ir.established_crossings)
        self.established = (eligibility[:, None] != 0, eligibility == 2) if eligibility.size else None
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
        share = 1.0
        if self.established is not None:
            share = self._share(h, Y, Ynew, K0, K1, J_chem, rtol, atol, *self.established)
        return min(share, self._share(h, Y, Ynew, K0, K1, J_chem, rtol, atol))

    def _share(self, h, Y, Ynew, K0, K1, J_chem, rtol, atol, may_stop=True, may_open=True):
        g, fed = self.g, (self.D != 0.0).any(axis=0)
        # The compiled sum skips the same zeros and has separate products too. np.einsum can fuse them, which hides an overflow.
        mid, end = (g + np.where((self.G != 0.0) & (change != 0.0), self.G * change, 0.0).sum(axis=1)
                    for change in (K0, 0.5 * (K0 + K1)))
        stops = fed & (g > 0.0) & ~((mid >= 0.0) & (end >= 0.0)) & may_stop
        share = 1.0
        for n in np.flatnonzero(stops.any(axis=0)):
            scale = atol + rtol * np.maximum(np.abs(Y[:, n]), np.abs(Ynew[:, n]))
            off, x, m, e = stops[:, n], g[:, n], mid[:, n], end[:, n]
            amount = 0.5 * (_below(x, m) + _below(m, e))
            norm = np.max(h * (np.abs(self.D[:, off, n]) @ amount[off]) / scale)
            if norm <= 1.0:
                continue
            roots = np.where(m >= 0.0, 0.5 + 0.5 / (1.0 - e / m), 0.5 / (1.0 - m / x))[off]
            if np.isfinite(norm):
                # Clamps with less than an equal share of a unit set neither the retry nor the time of a takeover.
                own = np.max(h * np.abs(self.D[:, off, n]) * amount[off] / scale[:, None], axis=0)
                roots = roots[own >= min(1.0 / len(own), np.max(own))]
            on = fed[:, n] & (x <= 0.0) & may_open
            amount = np.where(on, 0.5 * (_below(-x, -m) + _below(-m, -e)), amount)
            on &= ~(amount <= 0.0)
            rest = 1.0 - np.max(roots)
            if not (np.isfinite(norm) and on.any() and self._takes_over(h, n, off, on, amount, rest, J_chem[n], scale)):
                share = min(share, max(_MIN_SHARE, np.min(roots)), _MAX_SHARE)
        return share

    def _takes_over(self, h, n, off, on, amount, rest, J, scale):
        """True if switching the clamps at their crossings changes little.

        The change acts for the rest of the step after the latest crossing. An earlier crossing
        acts longer, so this damps its effect too little and errs on the side of a retry.
        """
        both = off | on
        D, G = self.D[:, both, n], self.G[both][..., n]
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
TIME_SHARE = 1e-6     # a column step below this share of the model time keeps the lower limit of the step size

# ``floor`` holds the 'raise' floors in its first S entries and the 'clip' floors in the next S.
_CLIP_SOURCE = r"""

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
def _ran_out(band):
    # Did a 'clip' species run out in this column step?
    for s in range(band.shape[1]):
        if band[-1, s] > 0.0 and not np.isnan(band[:-1, s]).all():
            return True
    return False


@jit
def _is_tested(y, edge, state, atol, slope):
    # Within one atol of zero: a 'clip' species (state > 0) in a node where one ran out (edge set), and a 'raise'
    # species in a node in which it has a sink of its own.
    # A released 'clip' species (edge = inf) only above zero: below zero it follows its own rate.
    held = edge < 0.0 or edge == edge and y > 0.0 if state > 0.0 else edge < 0.0 and slope < 0.0
    return held and -atol <= y < atol


@jit
def _implicit_step(half, coupling, sink, b, x, work):
    # Solve (1 - half * (coupling + sink)) x = b from the deepest node up. The water above (node 0) can exchange with every node.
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
                return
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


@jit
def _holds_back_growth(h, Y, Ynew, P, PG, band, atol, J_chem, low, diag_t, sub_t, sup_t, rhs_const, pinned, L_face, R_face,
                       res_idx, res_S, res_m0, res_den, res_alpha, res_Wirr):
    N, S = Y.shape
    held = np.zeros(S, np.bool_)
    for s in range(S):
        for n in range(N):
            held[s] = held[s] or not pinned[s, n] and _is_tested(Y[n, s], band[n, s], band[N, s], atol[s], J_chem[n, s, s])
    if not _ran_out(band):
        held &= np.isnan(low)
    if not held.any():
        return -1, -1
    start, share, chem, bare, sink, rate, first, second = np.empty((8, N))
    tested, feeds, wanted = np.empty((3, N), np.bool_)
    work, others, release = np.empty((5, N)), np.empty((N, S)), np.zeros((N, S), np.bool_)
    for part in (0.25, 0.5, 1.0):
        for n in range(N):
            for s in range(S):
                others[n, s] = (1.0 - part) * Y[n, s] + part * Ynew[n, s]
        for s in range(S):
            if not held[s]:
                continue
            # What a node gets from the node above, itself, the node below and the water above, and what the water gets from it.
            coupling, source = np.zeros((5, N)), rhs_const[s].copy()
            share[:] = 1.0
            for n in range(N):
                if not pinned[s, n]:
                    coupling[0, n] = sub_t[s, n - 1] if n > 0 else 0.0
                    coupling[1, n] = diag_t[s, n]
                    coupling[2, n] = sup_t[s, n] if n < N - 1 else 0.0
            for k in range(len(res_idx)):
                if res_idx[k] == s:
                    source[0], share[0] = res_S[k] / res_den[k], res_m0[k] / res_den[k]
                    coupling[1, 0], coupling[2, 0] = -L_face[s, 0] / res_den[k], -R_face[s, 0] / res_den[k]
                    for n in range(1, N):
                        coupling[1, 0] -= res_Wirr[k, n] / res_den[k]
                        coupling[3, n] = 0.0 if pinned[s, n] else res_alpha[k, n]
                        coupling[4, n] = res_Wirr[k, n] / res_den[k]
            for n in range(N):
                start[n], tested[n], wanted[n] = Y[n, s], False, not pinned[s, n]
                chem[n], bare[n] = 0.0, 0.0
                if pinned[s, n]:
                    source[n] = 0.0
                elif -atol[s] <= Y[n, s] < atol[s]:
                    start[n] = atol[s]
                    # A species that ran out in one node is small in others too, and the refill can start there.
                    tested[n] = np.isnan(band[n, s]) or _is_tested(Y[n, s], band[n, s], band[N, s], atol[s], J_chem[n, s, s])
            # Where would this species go from its start, if all others were as they are at this part of the step?
            _own_rates(s, start, others, P, PG, wanted, chem, bare)
            for n in range(N):
                # Its own sink is a line through zero, so it takes less where the supply does not reach.
                slope = share[n] * chem[n] - share[n] * bare[n]
                sink[n] = min(0.0, slope / start[n]) if start[n] > 0.0 else 0.0
                feeds[n] = slope > 0.0
            # The end of a sink shows only at one atol. A profile at rest can grow there, but not from its own values,
            # as long as the others keep it at rest.
            for own in (False, True):
                if own:
                    for n in range(N):
                        wanted[n] = start[n] != Y[n, s] and not pinned[s, n]
                        start[n] = Y[n, s]
                    _own_rates(s, start, others, P, PG, wanted, chem, bare)
                for n in range(N):
                    rate[n] = share[n] * chem[n] + source[n] + coupling[1, n] * start[n] + coupling[3, n] * start[0]
                    rate[n] += coupling[0, n] * start[n - 1] if n > 0 else 0.0
                    rate[n] += coupling[2, n] * start[n + 1] if n < N - 1 else 0.0
                    rate[0] += coupling[4, n] * start[n]
                if part == 1.0 and not own and band[N, s] > 0.0:
                    # The start of such a growth is now inside a short step, and the tangent above zero would never let it go.
                    release[:, s] = tested & feeds & (rate > 0.0)
                rate *= 0.5 * h
                _implicit_step(0.5 * h, coupling, sink, rate, first, work)
                rate += first
                _implicit_step(0.5 * h, coupling, sink, rate, second, work)
                for n in range(N):
                    growth = second[n] * (1.0 - h * sink[n])
                    # An entry that starts below zero sees no sink, so the end of its step proves nothing.
                    reached = max(Ynew[n, s], 0.0) if Y[n, s] >= 0.0 else 0.0
                    tested[n] = tested[n] and _CLIP_GROWTH * (growth - _CLIP_GROWTH * atol[s]) > reached
                if not tested.any():
                    break
            for n in range(N):
                if tested[n]:
                    return s, n
    for n in range(N):
        for s in range(S):
            if release[n, s]:
                band[n, s] = np.inf
    return -1, -1


@jit
def _misdirects(h, Y, Ynew, P, PG, K0, K1, K2, K3, J_chem, Y_tan, tan_flag, band, low, atol, rtol, y, f, f_low, J):
    N, S = Y.shape
    covered = np.isnan(low)
    covered |= _ran_out(band)
    for n in range(N):
        if not tan_flag[n]:
            continue
        for part in (0.5, 1.0):
            for j in range(S):
                held = covered[j] and Y_tan[n, j] != Y[n, j]
                y[j] = Y_tan[n, j] if held else (1.0 - part) * Y[n, j] + part * Ynew[n, j]
            # The supply lifts a held species against the sinks of this state to a value. Weak sinks and sinks of higher order need it.
            for k in range(_LEVEL_ROUNDS):
                _rhs_jac(y, P[n], PG[n], f, J)
                moving = False
                for s in range(S):
                    if k == 0:
                        f_low[s] = f[s]
                    if covered[s] and Y_tan[n, s] != Y[n, s]:
                        w = h * (_B1 * K0[n, s] + _B2 * K1[n, s] + _B3 * K2[n, s] + _B4 * K3[n, s])
                        move = ((-w * J_chem[n, s, s] + h * (f[s] - f_low[s]) - (y[s] - Y_tan[n, s]))
                                / (1.0 - h * min(J[s, s], 0.0)))
                        if np.isfinite(move):
                            y[s] = max(y[s] + move, Y_tan[n, s])
                            moving = moving or abs(move) > 0.1 * abs(y[s])
                if not moving:
                    break
            _rhs_jac(y, P[n], PG[n], f, J)
            for s in range(S):
                if not (covered[s] and Y_tan[n, s] != Y[n, s] and J[s, s] < 0.0):
                    continue
                w = h * (_B1 * K0[n, s] + _B2 * K1[n, s] + _B3 * K2[n, s] + _B4 * K3[n, s])
                for j in range(S):
                    miss = abs(w * (J[j, s] * J_chem[n, s, s] / J[s, s] - J_chem[n, j, s]))
                    if miss > _CLIP_GROWTH * (atol[j] + rtol * abs(Y[n, j])):
                        return s, n
    return -1, -1
"""

_CLIP_EDITS = (
    ('        vs, vn = _check_floors(Ynew, pinned, floor, res_idx, res_floor)\n',
     '        vs, vn = _check_floors(Ynew, pinned, floor, res_idx, res_floor)\n'
     '        if vs < 0:\n'
     '            vs, vn = _clip_violation(\n'
     '                step, Y, Y2, Ynew, P, PG, K0, K1, K2, K3, Fc0, Fc2, Fc3, J_chem, floor, rhs_tmp[0], F2[0], J_end[0])\n'
     '            if vs >= 0:\n'
     '                for n in range(Y.shape[0]):\n'
     '                    if Ynew[n, vs] < floor[Y.shape[1] + vs]:\n'
     '                        for s in range(Y.shape[1]):\n'
     '                            if np.isfinite(floor[Y.shape[1] + s]):\n'
     '                                band[n, s] = -_CLIP_HOLD * atol[s]\n'
     '            else:\n'
     '                vs, vn = _misdirects(\n'
     '                    step, Y, Ynew, P, PG, K0, K1, K2, K3, J_chem, Y_tan, tan_flag, band, floor[Y.shape[1]:], atol, rtol,\n'
     '                    rhs_tmp[0], F2[0], F3[0], J_end[0])\n'
     '            if vs < 0:\n'
     '                vs, vn = _holds_back_growth(\n'
     '                    step, Y, Ynew, P, PG, band, atol, J_chem, floor[Y.shape[1]:], diag_t, sub_t, sup_t, rhs_const, pinned_eff, L_face, R_face,\n'
     '                    res_idx, res_S, res_m0, res_den, res_alpha, res_Wirr)\n'),
    ('            if v >= band[s] and v < 1e-3 * band[s] and F0[n, s] > 0.0:\n',
     '            if v >= band[n, s] and v < 1e-3 * band[n, s] and F0[n, s] > 0.0:\n'),
    ('                Y_tan[n, s] = 0.0\n', '                Y_tan[n, s] = band[N, s]\n'),
    ('    band = np.empty(Y.shape[1])\n',
     '    band = np.empty((Y.shape[0] + 1, Y.shape[1]))\n'
     '    J_end = np.empty_like(J_chem)\n'),
    ('    if not is_final and step < 16.0 * _EPS * max(abs(t0 + t), dt):\n', '    if not is_final and (t + step == t or dt < _TIME_SHARE * abs(t0) and step < 16.0 * _EPS * abs(t0 + t)):\n'),
    ('        band[s] = -atol[s] if np.isfinite(floor[s]) else np.nan\n',
     '        band[:, s] = -atol[s] if np.isfinite(floor[s]) else np.nan\n'
     '        band[-1, s] = 0.0 if np.isfinite(floor[s]) else _CLIP_TANGENT * atol[s]\n'),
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
def _node_share(h, y, trial, K0, K1, J, g, G, D, unit, rtol, atol, amount, zero, own, scale, matrix, pivots, b,
                eligible=None):
    stops = False
    for r in range(len(g)):
        amount[r] = own[r] = 0.0
        if g[r] > 0.0 and (eligible is None or eligible[r] != 0) and _is_fed(D, unit, r):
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
            if g[r] <= 0.0 and (eligible is None or eligible[r] == 2) and _is_fed(D, unit, r):
                mid, end = _path(g[r], G[r], K0, K1)
                amount[r] = 0.5 * (_below(-g[r], -mid) + _below(-mid, -end))
                starts |= amount[r] > 0.0
        if starts and _takes_over(h, 1.0 - last, J, g, G, D, unit, amount, scale, matrix, pivots, b):
            return 1.0
    return min(max(root, _MIN_SHARE), _MAX_SHARE)


@jit
def _crossing_share(h, Y, Ynew, K0, K1, J_chem, watch, rtol, atol):
    _, g, G, D, _, unit, amount, zero, own, scale, matrix, pivots, b, established = watch
    share = 1.0
    for n in range(Y.shape[0]):
        if established.size:
            share = min(share, _node_share(h, Y[n], Ynew[n], K0[n], K1[n], J_chem[n], g[n], G[n], D[n], unit[n],
                                           rtol, atol, amount, zero, own, scale, matrix, pivots, b, established))
        share = min(share, _node_share(h, Y[n], Ynew[n], K0[n], K1[n], J_chem[n], g[n], G[n], D[n], unit[n],
                                       rtol, atol, amount, zero, own, scale, matrix, pivots, b))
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
    established = np.array(_ESTABLISHED_CROSSINGS, dtype=np.int8)
    return (np.empty(S), np.empty((N, R)), np.empty((N, R, S)), np.empty((N, S, R)), np.empty(R),
            unit, np.empty(R), np.empty(R), np.empty(R), np.empty(S), np.empty((S, S)), np.empty(S, dtype=np.int64), np.empty(S), established)
"""

# ``ftmp`` carries the watch arrays through the driver.
_CROSSING_EDITS = (
    ('    violates_reservoir_floor, add_transport_rhs,',
     '    _lu_inplace, _lu_solve_vec, violates_reservoir_floor, add_transport_rhs,'),
    ('def _eval_all_jac(Y, P, PG, Fc, J_chem, ph_row):\n', 'def _eval_all_jac(Y, P, PG, Fc, J_chem, ph_row, watch):\n'),
    ('        _rhs_jac(Y[n], P[n], PG[n], Fc[n], J_chem[n])\n',
     '        _rhs_jac_crossings(Y[n], P[n], PG[n], Fc[n], J_chem[n], watch[1][n], watch[2][n], watch[3][n])\n'),
    ('_eval_all_jac(Y, P, PG, Fc0, J_chem, ph_row)\n', '_eval_all_jac(Y, P, PG, Fc0, J_chem, ph_row, ftmp)\n'),
    ('def _project_tangent(Y, P, PG, ph_row, F0, band, J_chem, Y_tan, tan_flag, ftmp):\n',
     'def _project_tangent(Y, P, PG, ph_row, F0, band, J_chem, Y_tan, tan_flag, watch):\n    ftmp = watch[0]\n'),
    ('_rhs_jac(Y_tan[n], P[n], PG[n], ftmp, J_chem[n])\n',
     '_rhs_jac_crossings(Y_tan[n], P[n], PG[n], ftmp, J_chem[n], watch[4], watch[2][n], watch[3][n])\n'),
    ('    ftmp = np.empty(Y.shape[1])\n',
     '    ftmp = _new_watch(Y.shape[0], Y.shape[1], pinned_eff, res_idx, res_eps)\n'
     '    crossing_limit, crossed = counters[12], 0\n'
     '    cycle_limit, time_row = counters[14], counters[16]\n'
     '    turns = np.zeros((Y.shape[0], _CROSSINGS), dtype=np.int64)\n'
     '    near = np.zeros((Y.shape[0], _CROSSINGS), dtype=np.bool_)\n'),
    ('    t = 0.0\n    fresh_jac = False\n',
     '    side = ftmp[1] > 0.0\n    t = 0.0\n    fresh_jac = False\n'),
    ('        fresh_jac = False\n        stage_rc, err = _attempt_step(\n',
     '        if fresh_jac and cycle_limit >= 0:\n'
     '            most = _count_turns(Y, ftmp[1], ftmp[2], side, near, turns, time_row, rtol, atol)\n'
     '            counters[15] = max(counters[15], most)\n'
     '            if 0 < cycle_limit < most:\n'
     '                _set_failure(counters, step_info, 6, t0 + t, step, -1, -1)\n'
     '                return\n'
     '        fresh_jac = False\n        stage_rc, err = _attempt_step(\n'),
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

# The refill check releases species for the end of a step. A step that the crossing check rejects has no such end.
_RELEASE_EDITS = (
    ('        vs, vn = _check_floors(Ynew, pinned, floor, res_idx, res_floor)\n',
     '        before = band.copy()\n'
     '        vs, vn = _check_floors(Ynew, pinned, floor, res_idx, res_floor)\n'),
    ('                    crossed += 1\n', '                    crossed += 1\n                    band[:] = before\n'),
)


@cache
def driver(clipped, crossings):
    """Return the driver template with the checks that a model needs.

    The text is kept for the life of the process. A test that patches a constant or a source string that goes into it
    has to call ``driver.cache_clear()`` before and after.
    """
    from porousmedialab import _monolithic_numba
    source = _monolithic_numba.MONOLITHIC_DRIVER_SOURCE
    if clipped:
        source = _edit(source, _CLIP_EDITS) + f'\n_CLIP_TANGENT = {CLIP_TANGENT!r}\n_CLIP_HOLD = {CLIP_HOLD!r}\n_CLIP_GROWTH = {CLIP_GROWTH!r}\n_LEVEL_ROUNDS = {LEVEL_ROUNDS!r}\n_TIME_SHARE = {TIME_SHARE!r}\n' + _CLIP_SOURCE
    if crossings:
        source = _edit(source, _CROSSING_EDITS) + f"""
_TAKEOVER = {_TAKEOVER!r}
_CARRIES = {_CARRIES!r}
_MIN_SHARE = {_MIN_SHARE!r}
_MAX_SHARE = {_MAX_SHARE!r}
""" + _CROSSING_SOURCE
    if clipped and crossings:
        source = _edit(source, _RELEASE_EDITS)
    return source


def _edit(source, edits):
    for anchor, replacement in edits:
        if source.count(anchor) != 1:
            raise RuntimeError(f'monolithic driver expected one occurrence of {anchor!r}')
        source = source.replace(anchor, replacement)
    return source
