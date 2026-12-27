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
the others as well. From then on this test also covers the 'raise' species, in all nodes
in which they have a sink of their own. Their tangent is at zero from the start.

Direction: a held species passes its supply on through its sinks, in the shares that
the tangent has at the start of the step. If one of two sinks ends inside the step, the
species stays at zero, but its partners get the wrong amounts. So the driver compares
the shares with those at the middle and at the end of the step. This test covers the same
species as the refill test.

Without a depletion the steps are those of the plain driver. Steps can get as small as
time resolves: a fast precipitation that uses up its metal at the start of a column
step needs steps far below round-off of dt.
"""

CLIP_TANGENT = 1e-9   # in units of atol: far below any half-saturation constant, or the partners of the species lose mass
CLIP_HOLD = 0.1       # in units of atol: a species below this refills first, its later growth starts from there
CLIP_GROWTH = 0.25    # in tolerance units: growth that one step may hold back, or supply that it may send to the wrong partner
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
def _own_rate(value, s, part, Y, Ynew, p, pg, y, f, r):
    # The rate of species s at this value, if all others are as they are at this part of the step.
    for j in range(len(Y)):
        y[j] = (1.0 - part) * Y[j] + part * Ynew[j]
    y[s] = value
    _rhs_rates(y, p, pg, f, r)
    return f[s]


@jit
def _holds_back_growth(h, Y, Ynew, P, PG, band, atol, J_chem, diag_t, sub_t, sup_t, rhs_const, pinned, L_face, R_face,
                       res_idx, res_S, res_m0, res_den, res_alpha, res_Wirr, y, f, r):
    N, S = Y.shape
    held = np.zeros(S, np.bool_)
    for s in range(S):
        for n in range(N):
            held[s] = held[s] or not pinned[s, n] and _is_tested(Y[n, s], band[n, s], band[N, s], atol[s], J_chem[n, s, s])
    if not (_ran_out(band) and held.any()):
        return -1, -1
    start, share, chem, sink, rate, first, second = np.empty((7, N))
    tested, feeds, release = np.empty(N, np.bool_), np.empty(N, np.bool_), np.zeros((N, S), np.bool_)
    work = np.empty((5, N))
    for part in (0.25, 0.5, 1.0):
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
                start[n], tested[n] = Y[n, s], False
                chem[n], sink[n], feeds[n] = 0.0, 0.0, False
                if pinned[s, n]:
                    source[n] = 0.0
                    continue
                if -atol[s] <= Y[n, s] < atol[s]:
                    start[n] = atol[s]
                    # A species that ran out in one node is small in others too, and the refill can start there.
                    tested[n] = np.isnan(band[n, s]) or _is_tested(Y[n, s], band[n, s], band[N, s], atol[s], J_chem[n, s, s])
                # Where would this species go from its start, if all others were as they are at this part of the step?
                chem[n] = share[n] * _own_rate(start[n], s, part, Y[n], Ynew[n], P[n], PG[n], y, f, r)
                # Its own sink is a line through zero, so it takes less where the supply does not reach.
                slope = chem[n] - share[n] * _own_rate(0.0, s, part, Y[n], Ynew[n], P[n], PG[n], y, f, r)
                sink[n] = min(0.0, slope / start[n]) if start[n] > 0.0 else 0.0
                feeds[n] = slope > 0.0
            # The end of a sink shows only at one atol. A profile at rest can grow there, but not from its own values,
            # as long as the others keep it at rest.
            for own in (False, True):
                if own:
                    for n in range(N):
                        if start[n] != Y[n, s] and not pinned[s, n]:
                            chem[n] = share[n] * _own_rate(Y[n, s], s, part, Y[n], Ynew[n], P[n], PG[n], y, f, r)
                        start[n] = Y[n, s]
                for n in range(N):
                    rate[n] = chem[n] + source[n] + coupling[1, n] * start[n] + coupling[3, n] * start[0]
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
def _misdirects(h, Y, Ynew, P, PG, K0, K1, K2, K3, J_chem, Y_tan, tan_flag, band, atol, rtol, y, f, f_low, J):
    N, S = Y.shape
    if not _ran_out(band):
        return -1, -1
    for n in range(N):
        if not tan_flag[n]:
            continue
        for part in (0.5, 1.0):
            for j in range(S):
                held = Y_tan[n, j] != Y[n, j]
                y[j] = Y_tan[n, j] if held else (1.0 - part) * Y[n, j] + part * Ynew[n, j]
            # The supply lifts a held species against the sinks of this state to a value. Weak sinks and sinks of higher order need it.
            for k in range(_LEVEL_ROUNDS):
                _rhs_jac(y, P[n], PG[n], f, J)
                moving = False
                for s in range(S):
                    if k == 0:
                        f_low[s] = f[s]
                    if Y_tan[n, s] != Y[n, s]:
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
                if not (Y_tan[n, s] != Y[n, s] and J[s, s] < 0.0):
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
     '                    step, Y, Ynew, P, PG, K0, K1, K2, K3, J_chem, Y_tan, tan_flag, band, atol, rtol,\n'
     '                    rhs_tmp[0], F2[0], F3[0], J_end[0])\n'
     '            if vs < 0:\n'
     '                vs, vn = _holds_back_growth(\n'
     '                    step, Y, Ynew, P, PG, band, atol, J_chem, diag_t, sub_t, sup_t, rhs_const, pinned_eff, L_face, R_face,\n'
     '                    res_idx, res_S, res_m0, res_den, res_alpha, res_Wirr, rhs_tmp[0], F2[0], R_end)\n'),
    ('            if v >= band[s] and v < 1e-3 * band[s] and F0[n, s] > 0.0:\n',
     '            if v >= band[n, s] and v < 1e-3 * band[n, s] and F0[n, s] > 0.0:\n'),
    ('                Y_tan[n, s] = 0.0\n', '                Y_tan[n, s] = band[N, s]\n'),
    ('    band = np.empty(Y.shape[1])\n',
     '    band = np.empty((Y.shape[0] + 1, Y.shape[1]))\n'
     '    J_end = np.empty_like(J_chem)\n'
     '    R_end = np.empty(R2.shape[1])\n'),
    ('    if not is_final and step < 16.0 * _EPS * max(abs(t0 + t), dt):\n', '    if not is_final and (t + step == t or dt < _TIME_SHARE * abs(t0) and step < 16.0 * _EPS * abs(t0 + t)):\n'),
    ('        band[s] = -atol[s] if np.isfinite(floor[s]) else np.nan\n',
     '        band[:, s] = -atol[s] if np.isfinite(floor[s]) else np.nan\n'
     '        band[-1, s] = 0.0 if np.isfinite(floor[s]) else _CLIP_TANGENT * atol[s]\n'),
)


def driver(clipped):
    """Return the driver template with the checks that a model needs."""
    from porousmedialab import _monolithic_numba
    source = _monolithic_numba.MONOLITHIC_DRIVER_SOURCE
    if clipped:
        source = _edit(source, _CLIP_EDITS) + f'\n_CLIP_TANGENT = {CLIP_TANGENT!r}\n_CLIP_HOLD = {CLIP_HOLD!r}\n_CLIP_GROWTH = {CLIP_GROWTH!r}\n_LEVEL_ROUNDS = {LEVEL_ROUNDS!r}\n_TIME_SHARE = {TIME_SHARE!r}\n' + _CLIP_SOURCE
    return source


def _edit(source, edits):
    for anchor, replacement in edits:
        if source.count(anchor) != 1:
            raise RuntimeError(f'monolithic driver expected one occurrence of {anchor!r}')
        source = source.replace(anchor, replacement)
    return source
