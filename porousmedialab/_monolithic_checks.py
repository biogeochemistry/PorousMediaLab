"""Compiled step checks of the monolithic Rodas3 solver, added to its driver as text edits.

Depletion: a reaction that removes a 'clip' species keeps its rate for the whole
step, so the species ends below zero and the clip returns it as new mass. The
check rejects such a step. An entry passes if a smaller step cannot help: it is
below the floor already at the start, or the chemistry removes as much without the
species, at the start or at the end of the step. In the nodes that such a step took
below the floor, the driver then takes the tangent of a slightly negative 'clip' entry
just above zero, as it does at zero for 'raise' species.

Refill: the tangent holds a species at zero, also if its real sink ends inside the
step. So the driver evaluates the total rate of the species at one atol, at the middle
and at the end of the step. If the species would gain more than a part of an atol there
in such a step, it repeats the step with half the size. If a species feeds its own
growth at the end of the step, the driver drops the tangent. The tangent and this test
cover all 'clip' species of a node where one ran out: the tangent of one makes the
steps longer for the others as well.

Direction: a held species passes its supply on through its sinks, in the shares that
the tangent has at the start of the step. If one of two sinks ends inside the step, the
species stays at zero, but its partners get the wrong amounts. So the driver compares
the shares with those at the middle and at the end of the step.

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
                passes = passes or h * (f[s] - booked) <= -low
            if not passes:
                return s, n
    return -1, -1


@jit
def _is_tested(y, edge, state, atol):
    # A 'clip' species (state > 0) within one atol of zero, in a node where one ran out (edge set).
    # A released one (edge = inf) only above zero: below zero it follows its own rate.
    return state > 0.0 and -atol <= y < atol and (edge < 0.0 or edge == edge and y > 0.0)


@jit
def _holds_back_growth(h, Y, Ynew, P, PG, band, atol, diag_t, sub_t, sup_t, rhs_const, pinned,
                       L_face, R_face, res_idx, res_S, res_m0, res_den, res_alpha, res_Wirr, state, Fc, F, J):
    N, S = Y.shape
    lift, flat, tested = np.empty(N), np.empty(N), np.empty(N, np.bool_)
    release = np.zeros((N, S), np.bool_)
    for part in (0.25, 0.5, 1.0):
        for s in range(S):
            found = False
            for n in range(N):
                tested[n] = _is_tested(Y[n, s], band[n, s], band[N, s], atol[s])
                found = found or tested[n]
            if not found:
                continue
            for n in range(N):
                for j in range(S):
                    state[n, j] = (1.0 - part) * Y[n, j] + part * Ynew[n, j]
                lift[n] = 0.0
                if -atol[s] <= Y[n, s] < atol[s]:
                    # The transport sees all small entries move together. One that stays at zero would drain its neighbour.
                    lift[n], state[n, s] = state[n, s], atol[s]
                    # A species that ran out in one node is small in others too, and the refill can start there.
                    tested[n] = tested[n] or np.isnan(band[n, s])
                if tested[n]:
                    _rhs_jac(state[n], P[n], PG[n], Fc[n], J[n])
            # At one flat value the fluxes between these entries vanish, and a lifted profile keeps a flux that only passes.
            for lifted in (False, True):
                add_transport_rhs(state, Fc, diag_t, sub_t, sup_t, rhs_const, pinned, F)
                if res_idx.shape[0] > 0:
                    res_add_rhs(state, Fc, pinned, res_idx, res_S, res_m0, res_den, res_alpha, res_Wirr, L_face, R_face, F)
                for n in range(N):
                    if lifted:
                        F[n, s] = min(flat[n], F[n, s])
                    else:
                        flat[n] = F[n, s]
                        state[n, s] += lift[n]
            for n in range(N):
                growth = h * F[n, s]
                if (tested[n] and growth > _CLIP_GROWTH * atol[s]
                        and (Y[n, s] < 0.0 or Ynew[n, s] < max(atol[s], _CLIP_GROWTH * growth))):
                    return s, n
            if part == 1.0:
                for n in range(N):
                    if tested[n] and F[n, s] > 0.0 and J[n, s, s] > 0.0:
                        release[n, s] = True
    for n in range(N):
        for s in range(S):
            if release[n, s]:
                band[n, s] = np.inf
    return -1, -1


@jit
def _misdirects(h, Y, Ynew, P, PG, K0, K1, K2, K3, J_chem, Y_tan, tan_flag, state, atol, rtol, y, f, f_low, J):
    N, S = Y.shape
    for n in range(N):
        if not tan_flag[n]:
            continue
        for part in (0.5, 1.0):
            for j in range(S):
                held = state[j] > 0.0 and Y_tan[n, j] != Y[n, j]
                y[j] = Y_tan[n, j] if held else (1.0 - part) * Y[n, j] + part * Ynew[n, j]
            # The supply lifts a held species against the sinks of this state to a value. Weak sinks and sinks of higher order need it.
            for k in range(_LEVEL_ROUNDS):
                _rhs_jac(y, P[n], PG[n], f, J)
                moving = False
                for s in range(S):
                    if k == 0:
                        f_low[s] = f[s]
                    if state[s] > 0.0 and Y_tan[n, s] != Y[n, s]:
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
                if not (state[s] > 0.0 and Y_tan[n, s] != Y[n, s] and J[s, s] < 0.0):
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
     '                    step, Y, Ynew, P, PG, K0, K1, K2, K3, J_chem, Y_tan, tan_flag, band[-1], atol, rtol,\n'
     '                    rhs_tmp[0], F2[0], F3[0], J_end[0])\n'
     '            if vs < 0:\n'
     '                vs, vn = _holds_back_growth(\n'
     '                    step, Y, Ynew, P, PG, band, atol, diag_t, sub_t, sup_t, rhs_const, pinned,\n'
     '                    L_face, R_face, res_idx, res_S, res_m0, res_den, res_alpha, res_Wirr, rhs_tmp, F2, F3, J_end)\n'),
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
