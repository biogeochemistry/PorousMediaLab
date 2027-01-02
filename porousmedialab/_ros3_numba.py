"""Source template for the compiled per-node ROS3 engine."""

# The generated module supplies the tableau, kernels, and JIT decorators.
SOURCE = r"""
from porousmedialab._ros3_power import _npow

# Same values as in rosenbrock.
_POSITIVITY_NORM = 8.0
_CURVATURE_LIMIT = 3.3
_CROSSING_LIMIT = 24
_CROSSING_MIN_FACTOR = 1e-4
_LOST_SUPPLY_TRACE = 100.0
_LOST_SUPPLY_JOINT = 2.0
_LOST_SUPPLY_SINGLE = 0.1
_LOST_SUPPLY_FACTOR = 0.5
_END_LIMIT = 2.0
_END_FACTOR = 0.5
_END_TRACE = 1e-3
_END_TANGENT = 1e-200
_END_GROWTH = 1.0 + 1e-9
_END_TRIES = 200
# Entries of retries: stops, late starts, lost supplies, curvature (-1: test off), ends, growth and
# the attempts at the first rejection by the last two (-1: both off).
_CURVATURE, _END, _GROWTH, _END_START = 3, 4, 5, 6


@jit
def _clip(value, lower, upper):
    if value < lower:
        return lower
    if value > upper:
        return upper
    return value


@jit
def _flag(value):
    return 1.0 if value else 0.0


@jit
def _where(condition, yes, no):
    return yes if condition != 0.0 else no


@jit
def _guard(value, selected):
    return value if selected else np.nan


@jit
def _sign(value):
    if value > 0.0:
        return 1.0
    if value < 0.0:
        return -1.0
    return 0.0 if value == 0.0 else value


@jit
def _power(base, exponent, scalar):
    if scalar:
        if exponent == -1.0:
            return 1.0 / base
        if exponent == 0.0:
            return 1.0
        if exponent == 0.5:
            return np.sqrt(base)
        if exponent == 1.0:
            return base
        if exponent == 2.0:
            return base * base
    return _npow(base, exponent)


@jit
def _pivot(matrix, column):
    row = column
    largest = abs(matrix[column, column])
    for candidate in range(column + 1, len(matrix)):
        magnitude = abs(matrix[candidate, column])
        if magnitude > largest:
            row, largest = candidate, magnitude
    return row


@jit
def _lu(matrix, pivots):
    # Dense partial pivoting, reusing one factorization for the three stages.
    size = len(matrix)
    for k in range(size):
        row = _pivot(matrix, k)
        pivots[k] = row
        pivot = matrix[row, k]
        if pivot == 0.0:
            return False
        if row != k:
            for j in range(size):
                matrix[k, j], matrix[row, j] = matrix[row, j], matrix[k, j]
        for i in range(k + 1, size):
            multiplier = matrix[i, k] / pivot
            matrix[i, k] = multiplier
            if multiplier != 0.0:
                for j in range(k + 1, size):
                    matrix[i, j] -= multiplier * matrix[k, j]
    return _first_nonfinite(matrix.ravel()) == -1


@jit
def _first_nonfinite(values):
    for i in range(len(values)):
        if not np.isfinite(values[i]):
            return i
    return -1


@jit
def _solve(matrix, pivots, stage):
    if _first_nonfinite(stage) != -1:
        return False
    size = len(stage)
    for k in range(size):
        row = pivots[k]
        if row != k:
            stage[k], stage[row] = stage[row], stage[k]
    for i in range(size):
        value = stage[i]
        for j in range(i):
            value -= matrix[i, j] * stage[j]
        stage[i] = value
    for i in range(size - 1, -1, -1):
        value = stage[i]
        for j in range(i + 1, size):
            value -= matrix[i, j] * stage[j]
        stage[i] = value / matrix[i, i]
    return _first_nonfinite(stage) == -1


@jit
def _form_matrix(matrix, jacobian, gh):
    valid = True
    for i in range(len(matrix)):
        for j in range(len(matrix)):
            value = (1.0 if i == j else 0.0) - gh * jacobian[i, j]
            matrix[i, j] = value
            valid &= np.isfinite(value)
    return valid


@jit
def _stages(y, p, pg, step, f, jacobian, matrix, pivots, stages, counters):
    k1, k2, k3, q2, trial = stages
    gh = _GAMMA * step
    if not _form_matrix(matrix, jacobian, gh):
        return False
    counters[2] += 1
    if not _lu(matrix, pivots):
        return False
    for i in range(len(y)):
        k1[i] = gh * f[i]
    if not _solve(matrix, pivots, k1):
        return False
    for i in range(len(y)):
        trial[i] = y[i] + k1[i]
    if _first_nonfinite(trial) != -1:
        return False
    _rhs(trial, p, pg, q2)
    counters[0] += 1
    for i in range(len(y)):
        q2[i] = step * q2[i]
        k2[i] = _GAMMA * (q2[i] + _C21 * k1[i])
    if not _solve(matrix, pivots, k2):
        return False
    for i in range(len(y)):
        k3[i] = _GAMMA * ((q2[i] + _C31 * k1[i]) + _C32 * k2[i])
    return _solve(matrix, pivots, k3)


@jit
def _error_norm(y, stages, rtol, atol):
    k1, k2, k3, _, trial = stages
    norm = 0.0
    for i in range(len(y)):
        value = ((y[i] + k1[i]) + _M2 * k2[i]) + _M3 * k3[i]
        trial[i] = value
        error = (_E1 * k1[i] + _E2 * k2[i]) + _E3 * k3[i]
        scale = atol[i] + rtol * max(abs(y[i]), abs(value))
        ratio = abs(error) / scale
        if not np.isfinite(value) or not np.isfinite(ratio):
            return np.inf
        norm = max(norm, ratio)
    return norm


@jit
def _crosses_floor(y, f, trial, lower):
    for i in range(len(y)):
        if trial[i] < lower[i] and (y[i] >= 0.0 or (y[i] >= lower[i] and f[i] > 0.0)):
            return True
    return False


@jit
def _flag_lost_supply(y, stages, rtol, atol):
    # Write the raise of each flagged species over stage 2, and 0 for the others. Stages 2 and 3 are no longer needed.
    k1, rises, _, hq2, trial = stages
    flagged = False
    for i in range(len(y)):
        rise = _LOST_SUPPLY_JOINT * (atol[i] + rtol * max(abs(y[i]), abs(trial[i])))
        starved = y[i] <= _LOST_SUPPLY_TRACE * atol[i] and hq2[i] - k1[i] / _GAMMA > rise
        rises[i] = rise if starved else 0.0
        flagged = flagged or starved
    return flagged


@jit
def _probe_state(y, stages, state, stage, raised):
    # The flagged species at the trial, raised or not. The others at the trial or at the second stage.
    k1, rises, trial = stages[0], stages[1], stages[4]
    for i in range(len(y)):
        if rises[i] > 0.0:
            state[i] = trial[i] + rises[i] if raised else trial[i]
        else:
            state[i] = y[i] + k1[i] if stage else trial[i]


@jit
def _lost_supply(y, p, pg, step, stages, rtol, atol, counters):
    # The same check as _control_lost_supply in rosenbrock. Return the part of the step for the retry, or 1.
    if not _flag_lost_supply(y, stages, rtol, atol):
        return 1.0
    _, rises, gain, alone, trial = stages
    part, state = 1.0, np.empty(len(y))
    for stage in (False, True):
        _probe_state(y, stages, state, stage, True)
        _rhs(state, p, pg, gain)
        counters[0] += 1
        _probe_state(y, stages, state, stage, False)
        for i in range(len(y)):
            start = min(y[i], trial[i])
            room = trial[i] + rises[i] - start
            if rises[i] > 0.0 and room < step * gain[i] < np.inf:
                state[i] = trial[i] + _LOST_SUPPLY_SINGLE * (atol[i] + rtol * max(abs(y[i]), abs(trial[i])))
                _rhs(state, p, pg, alone)
                counters[0] += 1
                if state[i] - start < step * alone[i] < np.inf:
                    part = min(part, room / (step * gain[i]))
                state[i] = trial[i]
    return max(_LOST_SUPPLY_FACTOR * part, _CROSSING_MIN_FACTOR) if part < 1.0 else 1.0


@jit
def _retry(kind, shrink, norm, factor, t, step, retries, counters):
    # The same decision as _retry_crossing in rosenbrock.
    if shrink < 1.0:
        if retries[kind] < _CROSSING_LIMIT and t + step * shrink > t:
            retries[kind] += 1
            return 2.0, shrink
        counters[7] += 1
    return norm, factor


@jit
def _watch(size):
    # Storage for the clamps of _look: their values, slopes and feeds.
    return None


@jit
def _look(y, p, pg, f, jacobian, watch, counters):
    _rhs_jac(y, p, pg, f, jacobian)
    counters[0] += 1
    counters[1] += 1


@jit
def _refresh(y, p, pg, f, jacobian, watch, counters, failure):
    _look(y, p, pg, f, jacobian, watch, counters)
    if _first_nonfinite(f) != -1:
        return 4
    invalid = _first_nonfinite(jacobian.ravel())
    if invalid != -1:
        failure[3], failure[4] = divmod(invalid, len(y))
        return 5
    return 0


@jit
def _record_failure(failure, clock, reason, tries, phase, t, step):
    failure[0], failure[1], failure[2] = reason, tries, phase
    clock[0], clock[1] = t, step


@jit
def _step_failure(tries, limit, t, step, start, budget):
    # start: the attempts at the first rejection by the growth rule or the test at the end of a step
    if tries >= limit or (start > 0 and tries >= start + budget):
        return 2
    if t + step == t or step <= 0.0:
        return 3
    return 0


@jit
def _accepted_time(t, step, dt):
    return dt if step >= (dt - t) * (1.0 - 1e-12) else t + step


@jit
def _step_norm(valid, y, f, stages, linear, lower, rtol, atol, counters):
    norm = _error_norm(y, stages, rtol, atol) if valid else np.inf
    if norm <= 1.0 and _crosses_floor(y, f, stages[4], lower):
        counters[6] += 1
        return _POSITIVITY_NORM
    if norm <= 1.0:  # The curvature test overwrites the stages.
        _predict(stages, linear)
    return norm


@jit
def _rewind(y, first, start, no_curvature, no_supply, retries):
    y[:] = first
    retries[:] = 0
    retries[_END_START] = start
    if no_curvature:
        retries[_CURVATURE] = -1
    if no_supply:
        retries[2] = _CROSSING_LIMIT + 1


@jit
def _start_over(y, first, retries):
    # The same decision as _start_over in rosenbrock.
    ends, curved, lost = retries[_END_START] > 0, retries[_CURVATURE] > 0, 0 < retries[2] <= _CROSSING_LIMIT
    if not (ends or curved or lost):
        return False
    start = -1 if ends else retries[_END_START]
    no_curvature = not ends or retries[_CURVATURE] < 0
    no_supply = not (ends or curved) or retries[2] > _CROSSING_LIMIT
    _rewind(y, first, start, no_curvature, no_supply, retries)
    return True


@jit
def _curvature_norm(norm, y, stages, lu, matrix, pivots, rtol, atol, retries):
    # The same decision as _control_curvature in rosenbrock. Stages 2 and 3 are free after the error test.
    if not norm <= 1.0 or retries[_CURVATURE] < 0:
        return norm
    k1, curvature, solved, hq2, trial = stages
    size = 0.0
    for i in range(len(y)):
        curvature[i] = hq2[i] - k1[i] / _GAMMA
        size = max(size, abs(curvature[i]) / (atol[i] + rtol * max(abs(y[i]), abs(trial[i]))))
    if not size > 0.5 * _CURVATURE_LIMIT or not _curvature_solve(curvature, solved, lu, matrix, pivots):
        return norm
    size = 0.0
    for i in range(len(y)):
        size = max(size, abs(solved[i]) / (atol[i] + rtol * max(abs(y[i]), abs(trial[i]))))
    size /= _CURVATURE_LIMIT
    if not size > 1.0:
        return norm
    retries[_CURVATURE] += 1
    return size


@jit
def _predict(stages, linear):
    # h f + h J (trial - y) from the stages.
    k1, k2, k3, q2, _ = stages
    for i in range(len(linear)):
        linear[i] = ((_P1 * k1[i] + _P2 * k2[i]) + _P3 * k3[i]) + _P4 * q2[i]


@jit
def _used_up(start, end, gain, own, sink, atol):
    # The species starts with a net gain and is used up all the same, by a sink that is not in its own slope.
    return ((sink or gain > atol) and own <= 0.0 and start > -_END_TRACE * atol and end < -_END_TRACE * atol)


@jit
def _growth(y, trial, f, jacobian, step, atol, moved, sinks):
    # The same rule as _control_growth in rosenbrock. Return the part of the step for the retry, or 1.
    largest, used_up = 1.0, False
    for i in range(len(y)):
        if moved[i] and step * jacobian[i, i] > _END_GROWTH:
            return 1.0
        if abs(y[i]) < atol[i] and f[i] > 0.0:
            largest = max(largest, step * jacobian[i, i])
            used_up |= _used_up(y[i], trial[i], step * f[i], jacobian[i, i], sinks[i], atol[i])
    return min(_END_FACTOR, 1.0 / largest) if used_up or largest > _END_GROWTH else 1.0


@jit
def _mean_miss(y, trial, step, f, slopes, linear, miss, limit, mean):
    # Replace the slopes of the start by the mean slopes. Is a miss still above the limit?
    wide = False
    for i in range(len(y)):
        drift = 0.0
        for j in range(len(y)):
            drift += slopes[i, j] * (trial[j] - y[j])
        mean[i] = miss[i] + 0.5 * ((linear[i] - step * f[i]) - step * drift)
        wide |= abs(miss[i]) > limit[i] and abs(mean[i]) > limit[i]
    return wide


@jit
def _overdrawn(value, stock, empty):
    # Mark the species that would lose more than they have. Is there a new one?
    more = False
    for i in range(len(value)):
        if not empty[i] and value[i] < -stock[i]:
            empty[i] = more = True
    return more


@jit
def _form_bounded(matrix, value, slopes, gh, miss, stock, empty):
    # An empty species loses its stock. The unknown is then the part of the miss that it cannot take.
    for i in range(len(miss)):
        for j in range(len(miss)):
            matrix[i, j] = (1.0 if i == j and not empty[j] else 0.0) - gh * slopes[i, j]
        value[i] = miss[i] + (stock[i] if empty[i] else 0.0)


@jit
def _bounded(slopes, gh, miss, change, stock, counters):
    # The same solve as _bounded in rosenbrock. It replaces the change, or leaves it if this does not work.
    size = len(miss)
    matrix, pivots = np.empty((size, size)), np.empty(size, dtype=np.int64)
    empty, value = np.zeros(size, dtype=np.bool_), change.copy()
    while _overdrawn(value, stock, empty):
        _form_bounded(matrix, value, slopes, gh, miss, stock, empty)
        counters[2] += 1
        if not _lu(matrix, pivots) or not _solve(matrix, pivots, value):
            return
        for i in range(size):
            if empty[i]:
                if value[i] > 0.0:
                    return
                value[i] = -stock[i]
    change[:] = value


@jit
def _solved_miss(slopes, gh, miss, limit, stock, matrix, pivots, counters):
    change = miss.copy()
    if not _solve(matrix, pivots, change):
        return False
    for i in range(len(miss)):
        if change[i] < -stock[i]:
            _bounded(slopes, gh, miss, change, stock, counters)
            break
    for i in range(len(miss)):
        if abs(change[i]) > limit[i]:
            return True
    return False


@jit
def _flat_at_zero(j, trial, signless, J1):
    return trial[j] <= 0.0 and signless[j] and not J1[:, j].any()


@jit
def _zero_slopes(trial, p, pg, jacobian, f1, J1, signless, counters):
    # Rates that read a negative value as zero can have no slope at or below zero. If the species has a supply,
    # take the slopes just above zero, else those of the start.
    size = len(trial)
    state, slopes, flat, fed = trial.copy(), J1, False, False
    for j in range(size):
        if _flat_at_zero(j, trial, signless, J1):
            flat = True
            if f1[j] > 0.0:
                state[j], fed = _END_TANGENT, True
    if flat:
        slopes = J1.copy()
    if fed:
        _look(state[::1], p, pg, np.empty(size), slopes, _watch(size), counters)
    for j in range(size):
        if _flat_at_zero(j, trial, signless, J1) and not f1[j] > 0.0:
            slopes[:, j] = jacobian[:, j]
    return flat, slopes


@jit
def _far_miss(y, trial, step, f1, linear, rtol, atol, miss, limit):
    # The rates at the end against the forecast of the step.
    far = False
    for i in range(len(y)):
        miss[i] = step * f1[i] - linear[i]
        limit[i] = _END_LIMIT * (atol[i] + rtol * max(abs(y[i]), abs(trial[i])))
        far |= abs(miss[i]) > limit[i]
    return far and _first_nonfinite(miss) == -1


@jit
def _miss_stays(trial, slopes, gh, mean, miss, limit, signless, matrix, pivots, counters):
    # Does the miss stay above the limit after the solve? A fast sink can take it back at once.
    if not _form_matrix(matrix, slopes, gh):
        return False
    counters[2] += 1
    if not _lu(matrix, pivots):
        return False
    stock = np.full(len(trial), np.inf)
    for i in range(len(trial)):
        if trial[i] > 0.0 and signless[i]:
            stock[i] = trial[i] / _GAMMA
    return (_solved_miss(slopes, gh, mean, limit, stock, matrix, pivots, counters)
            and _solved_miss(slopes, gh, miss, limit, stock, matrix, pivots, counters))


@jit
def _end_missed(y, trial, p, pg, step, f, jacobian, f1, J1, known, linear, signless, rtol, atol, matrix, pivots,
                watch, counters):
    # The same decision as _control_end and _judge_end in rosenbrock.
    miss, limit, mean = np.empty(len(y)), np.empty(len(y)), np.empty(len(y))
    if not _far_miss(y, trial, step, f1, linear, rtol, atol, miss, limit):
        return False
    if not known:
        _look(trial[::1], p, pg, f1, J1, watch, counters)
    if not _mean_miss(y, trial, step, f, J1, linear, miss, limit, mean):
        return False
    flat, slopes = _zero_slopes(trial, p, pg, jacobian, f1, J1, signless, counters)
    if flat and not _mean_miss(y, trial, step, f, slopes, linear, miss, limit, mean):
        return False
    return _miss_stays(trial, slopes, _GAMMA * step, mean, miss, limit, signless, matrix, pivots, counters)


@jit
def _retry_end(kind, shrink, norm, factor, t, step, tries, retries, counters):
    rejected = retries[kind]
    norm, factor = _retry(kind, shrink, norm, factor, t, step, retries, counters)
    if retries[_END_START] == 0 and retries[kind] > rejected:
        retries[_END_START] = tries + 1
    return norm, factor


@jit
def _control_end(y, p, pg, dt, t, step, norm, factor, f, jacobian, f1, J1, linear, stages, marks, rtol, atol, matrix,
                 pivots, watch, tries, retries, counters):
    # The growth rule and the test at the end of a step. The last value: are the rates of the next step known?
    trial, checked = stages[4], retries[_END_START] >= 0
    if norm <= 1.0 and checked:
        shrink = _growth(y, trial, f, jacobian, step, atol, marks[1], marks[2])
        norm, factor = _retry_end(_GROWTH, shrink, norm, factor, t, step, tries, retries, counters)
    if not norm <= 1.0:
        return norm, factor, False
    more = _accepted_time(t, step, dt) < dt
    if more:  # The next step needs the rates and slopes at the end.
        _look(trial[::1], p, pg, f1, J1, watch, counters)
    elif checked:
        _rhs(trial, p, pg, f1)
        counters[0] += 1
    if checked and _end_missed(y, trial, p, pg, step, f, jacobian, f1, J1, more, linear, marks[0], rtol, atol,
                               matrix, pivots, watch, counters):
        norm, factor = _retry_end(_END, _END_FACTOR, norm, factor, t, step, tries, retries, counters)
    return norm, factor, more and _first_nonfinite(f1) == -1 and _first_nonfinite(J1.ravel()) == -1


@jit
def _node(y, p, pg, dt, max_step, rtol, atol, lower, marks, limit, counters, failure, clock):
    if _first_nonfinite(y) != -1:
        _record_failure(failure, clock, 1, 0, 0, 0.0, dt)
        return
    size = len(y)
    f = np.empty(size)
    jacobian = np.empty((size, size))
    matrix = np.empty_like(jacobian)
    pivots = np.empty(size, dtype=np.int64)
    stages = np.empty((5, size))
    original = np.empty(_SPARSE_ORIGINAL)
    sparse_lu = np.empty(_SPARSE_FACTORS)
    b = np.empty(size)
    retries = np.zeros(7, dtype=np.int64)
    linear, f1, J1 = np.empty(size), np.empty(size), np.empty_like(jacobian)
    watch, watch1 = _watch(size), _watch(size)
    budget = _END_TRIES * max(1.0, (1e-3 / rtol) ** (1 / 3))
    first, spent = y.copy(), 0
    t, h, tries, fresh = 0.0, dt, 0, True
    while t < dt:
        step = min(h, dt - t, max_step)
        reason, phase = _step_failure(tries, limit, t, step, retries[_END_START], budget), 0
        if not reason and fresh:
            reason, phase = _refresh(y, p, pg, f, jacobian, watch, counters, failure), 1
        if reason:
            if _start_over(y, first, retries):
                counters[8] += 1
                t, h, spent, tries, fresh = 0.0, dt, spent + tries, 0, True
                continue
            _record_failure(failure, clock, reason, spent + tries, phase, t, step)
            break
        pivots[0] = -1
        valid = _attempt(y, p, pg, step, f, jacobian, original, sparse_lu, b,
                         matrix, pivots, stages, counters)
        norm = _step_norm(valid, y, f, stages, linear, lower, rtol, atol, counters)
        norm = _curvature_norm(norm, y, stages, sparse_lu, matrix, pivots, rtol, atol, retries)
        factor = _clip(0.9 * max(norm, 1e-16) ** (-1.0 / 3), 0.2, 5.0)
        unresolved = counters[7]
        if norm <= 1.0:
            kind, shrink = 2, _lost_supply(y, p, pg, step, stages, rtol, atol, counters)
            norm, factor = _retry(kind, shrink, norm, factor, t, step, retries, counters)
        norm, factor, ahead = _control_end(y, p, pg, dt, t, step, norm, factor, f, jacobian, f1, J1, linear, stages, marks,
                                           rtol, atol, matrix, pivots, watch1, tries, retries, counters)
        tries += 1
        fresh = False
        if norm <= 1.0:
            counters[4] += 1
            counters[7] = min(counters[7], unresolved + 1)
            y[:] = stages[4]
            t = _accepted_time(t, step, dt)
            fresh = not ahead
            if ahead:
                f, f1, jacobian, J1, watch, watch1 = f1, f, J1, jacobian, watch1, watch
        else:
            counters[5] += 1
            counters[7] = unresolved
            factor = min(factor, 0.85)
        h = step * factor
    counters[3] = spent + tries


@jit
def integrate_serial(Y, dt, max_step, P, PG, rtol, atol, lower, marks, limit, counts, failures, clocks):
    for n in range(Y.shape[1]):
        _node(Y[:, n], P[:, n].copy(), PG[:, n].copy(), dt, max_step, rtol, atol, lower, marks, limit,
              counts[n], failures[n], clocks[n])


@parallel_jit
def integrate_parallel(Y, dt, max_step, P, PG, rtol, atol, lower, marks, limit, counts, failures, clocks):
    for n in prange(Y.shape[1]):
        _node(Y[:, n], P[:, n].copy(), PG[:, n].copy(), dt, max_step, rtol, atol, lower, marks, limit,
              counts[n], failures[n], clocks[n])
"""


SPARSE_SOURCE = r"""

@jit
def _try_sparse(y, p, pg, step, f, jacobian, original, lu, b, stages, counters):
    k1, k2, k3, q2, trial = stages
    gh = _GAMMA * step
    matrix_norm, tiny = _sparse_form(jacobian, gh, original)
    if not (np.isfinite(gh) & np.isfinite(matrix_norm)):
        return False
    counters[2] += 1
    if not _sparse_factor(original, lu, matrix_norm):
        return False
    for i in range(len(y)):
        b[i] = gh * f[i]
    if not _sparse_solve(lu, original, b, k1, tiny):
        return False
    for i in range(len(y)):
        trial[i] = y[i] + k1[i]
    if _first_nonfinite(trial) != -1:
        return False
    _rhs(trial, p, pg, q2)
    counters[0] += 1
    for i in range(len(y)):
        q2[i] = step * q2[i]
        b[i] = _GAMMA * (q2[i] + _C21 * k1[i])
    if not _sparse_solve(lu, original, b, k2, tiny):
        return False
    for i in range(len(y)):
        b[i] = _GAMMA * ((q2[i] + _C31 * k1[i]) + _C32 * k2[i])
    return _sparse_solve(lu, original, b, k3, tiny)


@jit
def _attempt(y, p, pg, step, f, jacobian, original, lu, b, matrix, pivots, stages, counters):
    if _try_sparse(y, p, pg, step, f, jacobian, original, lu, b, stages, counters):
        return True
    return _stages(y, p, pg, step, f, jacobian, matrix, pivots, stages, counters)


@jit
def _curvature_solve(curvature, solved, lu, matrix, pivots):
    # The marker shows that the stages used the sparse factors. These have just passed the checks of three solves.
    if pivots[0] < 0:
        _sparse_substitute(lu, curvature, solved)
        return _first_nonfinite(solved) == -1
    solved[:] = curvature
    return _solve(matrix, pivots, solved)

"""


DENSE_ROUTE_SOURCE = r"""

_SPARSE_ORIGINAL = 1
_SPARSE_FACTORS = 1


@jit
def _attempt(y, p, pg, step, f, jacobian, original, lu, b, matrix, pivots, stages, counters):
    return _stages(y, p, pg, step, f, jacobian, matrix, pivots, stages, counters)


@jit
def _curvature_solve(curvature, solved, lu, matrix, pivots):
    solved[:] = curvature
    return _solve(matrix, pivots, solved)
"""

# These helpers and the checked driver edits are used only for crossing models.
CROSSING_SOURCE = r"""

_CROSSING_MAX_FACTOR = 0.2
_CROSSING_TAKEOVER = 2.0
_LATE_START_MIN_FACTOR = 0.2
_LATE_START_MAX_FACTOR = 0.85
_LATE_START_SEEN = 0.1
_CROSSING_END = 1.0 / _GAMMA - 1.0


@jit
def _has_feed(D, r):
    for i in range(len(D)):
        if D[i, r] != 0.0:
            return True
    return False


@jit
def _linear_rate(g, slope, change):
    delta = 0.0
    for j in range(len(change)):
        if change[j] != 0.0:
            delta += slope[j] * change[j]
    return g + delta


@jit
def _may_reverse(g, G, D, k1):
    for r in range(len(g)):
        if g[r] > 0.0 and not _linear_rate(g[r], G[r], k1) > (1.0 - _GAMMA) * g[r]:
            if _has_feed(D, r):
                return True
    return False


@jit
def _linear_rates(g, G, D, change, rates):
    for r in range(len(g)):
        # Leaving an unfed argument at its base value prevents either switch.
        rates[r] = _linear_rate(g[r], G[r], change) if _has_feed(D, r) else g[r]


@jit
def _reverse_norm(y, trial, h, g, D, rates, rtol, atol):
    worst = 0.0
    for i in range(len(y)):
        reverse = 0.0
        for r in range(len(g)):
            if g[r] > 0.0 and not rates[r] >= 0.0 and D[i, r] != 0.0:
                reverse += abs(D[i, r]) * -rates[r]
        scale = atol[i] + rtol * max(abs(y[i]), abs(trial[i]))
        norm = h * reverse / scale
        if not np.isfinite(norm):
            return np.inf
        worst = max(worst, norm)
    return worst


@jit
def _switch(g, linear):
    if g > 0.0 and not linear >= 0.0:
        return -1.0
    if g <= 0.0 and not linear <= 0.0:
        return 1.0
    return 0.0


@jit
def _switched_norm(y, trial, h, J, matrix, pivots, b, g, G, D, rates, rtol, atol, counters):
    for i in range(len(y)):
        b[i] = 0.0
        matrix[i, :] = 0.0
        for r in range(len(g)):
            switch = _switch(g[r], rates[r])
            if switch == 0.0 or D[i, r] == 0.0:
                continue
            feed = D[i, r] * switch
            b[i] += feed * rates[r]
            for j in range(len(y)):
                matrix[i, j] += feed * G[r, j]
        b[i] *= h
        for j in range(len(y)):
            matrix[i, j] = (1.0 if i == j else 0.0) - (_GAMMA * h) * (J[i, j] + matrix[i, j])
    if _first_nonfinite(matrix.ravel()) != -1 or _first_nonfinite(b) != -1:
        return np.nan
    counters[2] += 1
    if not _lu(matrix, pivots) or not _solve(matrix, pivots, b):
        return np.nan
    norm = 0.0
    for i in range(len(y)):
        scale = atol[i] + rtol * max(abs(y[i]), abs(trial[i]))
        norm = max(norm, abs(b[i]) / scale)
    return norm


@jit
def _crossing_norm(y, h, stages, J, original, lu, b, matrix, pivots, late, rates, watch,
                   rtol, atol, counters):
    g, G, D = watch
    k1, trial = stages[0], stages[4]
    if not _may_reverse(g, G, D, k1):
        return 0.0
    if not _late_solve(k1, late, h, J, original, lu, matrix, pivots, counters):
        return np.inf
    for i in range(len(y)):
        late[i] = k1[i] + _CROSSING_END * late[i]
    if _first_nonfinite(late) != -1:
        return np.inf
    _linear_rates(g, G, D, k1, rates)
    worst = _reverse_norm(y, trial, h, g, D, rates, rtol, atol)
    if worst == np.inf:
        return worst
    _linear_rates(g, G, D, late, rates)
    norm = _reverse_norm(y, trial, h, g, D, rates, rtol, atol)
    if norm > worst:
        worst = norm
    else:
        _linear_rates(g, G, D, k1, rates)
    if worst <= 1.0 or worst == np.inf:
        return worst
    for r in range(len(g)):
        if _switch(g[r], rates[r]) > 0.0:
            adjusted = _switched_norm(y, trial, h, J, matrix, pivots, b, g, G, D, rates, rtol, atol, counters)
            if not np.isfinite(adjusted):
                return worst
            return adjusted if adjusted > _CROSSING_TAKEOVER else 0.0
    return worst


@jit
def _late_start_candidates(y, p, pg, trial, k1, rates, g):
    # ROS3 evaluates no stage after y + k1, so the trial state can miss a rate that starts later.
    if (g > 0.0).all():
        return None
    _rhs_clamps(trial, p, pg, rates)
    for r in range(len(g)):
        if not (g[r] <= 0.0 and rates[r] > 0.0):
            rates[r] = 0.0
    if not rates.any():
        return None
    end = rates.copy()
    # The error estimate judges a rate that is substantial in the second stage.
    _rhs_clamps(y + k1, p, pg, rates)
    for r in range(len(g)):
        if not rates[r] <= _LATE_START_SEEN * end[r]:
            end[r] = 0.0
    return end if end.any() else None


@jit
def _late_start(y, p, pg, trial, k1, h, matrix, scale, rates, watch, rtol, atol, counters):
    # Return the part of the step before the first late start, or 1.
    g, _, feeds = watch
    end = _late_start_candidates(y, p, pg, trial, k1, rates, g)
    start = 1.0
    if end is None:
        return start
    G, D = np.empty_like(watch[1]), np.empty_like(feeds)
    # y is a strided view. trial[::1] has the same type, so Numba compiles this large kernel only once.
    _rhs_jac_crossings(trial[::1], p, pg, scale, matrix, rates, G, D)
    counters[0] += 1
    counters[1] += 1
    for r in range(len(g)):
        if end[r] > 0.0:
            tolerance, moves = 0.0, False
            for i in range(len(y)):
                scale[i] = atol[i] + rtol * max(abs(y[i]), abs(trial[i]))
                tolerance += abs(G[r, i]) * scale[i]
                moves |= h * abs(D[i, r]) * end[r] > scale[i]
            # Within the tolerance of its inputs, a rate can be the partner of one that stopped at this threshold.
            if moves and end[r] > _CROSSING_TAKEOVER * tolerance:
                part = 1.0 / (1.0 - end[r] / g[r])  # can round to 1
                start = min(start, _clip(part, _LATE_START_MIN_FACTOR, _LATE_START_MAX_FACTOR))
    return start


@jit
def _crossing_retry(y, p, pg, h, stages, J, original, lu, b, matrix, pivots, late, rates, watch, rtol, atol, counters):
    reverse = _crossing_norm(y, h, stages, J, original, lu, b, matrix, pivots, late, rates, watch, rtol, atol, counters)
    if reverse > 1.0:
        return 0, _clip(0.9 / reverse, _CROSSING_MIN_FACTOR, _CROSSING_MAX_FACTOR)
    start = _late_start(y, p, pg, stages[4], stages[0], h, matrix, late, rates, watch, rtol, atol, counters)
    if start < 1.0:
        return 1, start
    return 2, _lost_supply(y, p, pg, h, stages, rtol, atol, counters)
"""


# These helpers are used only for models with a curved clamp argument.
CURVED_SOURCE = r"""

@jit
def _hidden(y, p, pg, k1, rates, g):
    # The second stage finds a curved clamp below its threshold that is on at the start.
    on = False
    for r in _CURVED:
        on |= g[r] > 0.0
    if not on:
        return False
    _rhs_clamps(y + k1, p, pg, rates)
    for r in _CURVED:
        if g[r] > 0.0 and rates[r] < 0.0:
            return True
    return False


@jit
def _half_step(y, p, pg, h, f, J, original, lu, b, matrix, pivots, stages, end, counters):
    if not _attempt(y, p, pg, h, f, J, original, lu, b, matrix, pivots, stages, counters):
        return False
    k1, k2, k3, _, _ = stages
    for i in range(len(y)):
        end[i] = ((y[i] + k1[i]) + _M2 * k2[i]) + _M3 * k3[i]
    return _first_nonfinite(end) == -1


@jit
def _halves_norm(y, p, pg, h, f, J, original, lu, b, matrix, pivots, trial, linear, rates, watch, lower, rtol, atol,
                 counters):
    # Compare a step with its two halves of length h. Keep the end of the halves if both ends agree.
    stages, end = np.empty((5, len(y))), np.empty(len(y))
    if not _half_step(y, p, pg, h, f, J, original, lu, b, matrix, pivots, stages, end, counters):
        return np.inf
    # The halves must not cross a floor that the whole step respects.
    below = _crosses_floor(y, f, end, lower)
    half_f, half_J, G, D = np.empty_like(f), np.empty_like(J), np.empty_like(watch[1]), np.empty_like(watch[2])
    # end[::1] has the type of the strided view y, so Numba compiles the large kernels only once.
    _rhs_jac_crossings(end[::1], p, pg, half_f, half_J, rates, G, D)
    counters[0] += 1
    counters[1] += 1
    if not _half_step(end[::1], p, pg, h, half_f, half_J, original, lu, b, matrix, pivots, stages, end, counters):
        return np.inf
    if below:
        return np.inf
    norm = 0.0
    for i in range(len(y)):
        ratio = abs(end[i] - trial[i]) / (atol[i] + rtol * max(abs(y[i]), abs(trial[i])))
        if not np.isfinite(ratio) or end[i] < lower[i] <= trial[i]:
            return np.inf
        norm = max(norm, ratio)
    if norm <= 1.0:
        trial[:] = end
        for i in range(len(y)):
            drift = 0.0
            for j in range(len(y)):
                drift += J[i, j] * (trial[j] - y[j])
            linear[i] = 2 * h * (f[i] + drift)
    return norm


@jit
def _use_retry(crossed, kind, t, h, shrink):
    if crossed[kind] < _CROSSING_LIMIT and t + h * shrink > t:
        crossed[kind] += 1
        return True
    return False


@jit
def _crossing_control(y, p, pg, t, h, f, stages, linear, J, original, lu, b, matrix, pivots, late, rates, watch, lower,
                      rtol, atol, tries, limit, crossed, counters):
    # Return the factor of a retry, or 1.
    k1, trial = stages[0], stages[4]
    unresolved = missed = False
    norm = _crossing_norm(y, h, stages, J, original, lu, b, matrix, pivots, late, rates, watch, rtol, atol, counters)
    if norm > 1.0:
        shrink = _clip(0.9 / norm, _CROSSING_MIN_FACTOR, _CROSSING_MAX_FACTOR)
        if _use_retry(crossed, 0, t, h, shrink):
            return shrink
        unresolved = True
    if _hidden(y, p, pg, k1, rates, watch[0]):
        norm = _halves_norm(y, p, pg, h / 2, f, J, original, lu, b, matrix, pivots, trial, linear, rates, watch, lower,
                            rtol, atol, counters)
        if norm > 1.0:
            shrink = _clip(0.9 * norm ** -0.5, _LATE_START_MIN_FACTOR, _LATE_START_MAX_FACTOR)
            # Keep half of the attempts for the ordinary steps.
            if 2 * tries < limit and t + h * shrink > t:
                return shrink
            missed = True
    if not unresolved:
        kind, shrink = 1, _late_start(y, p, pg, trial, k1, h, matrix, late, rates, watch, rtol, atol, counters)
        if shrink == 1.0:
            kind, shrink = 2, _lost_supply(y, p, pg, h, stages, rtol, atol, counters)
        if shrink < 1.0:
            if _use_retry(crossed, kind, t, h, shrink):
                return shrink
            unresolved = True
    if unresolved or missed:
        counters[7] += 1
    return 1.0
"""


CROSSING_DENSE_SOURCE = r"""

@jit
def _late_solve(k1, late, h, J, original, lu, matrix, pivots, counters):
    late[:] = k1
    return _solve(matrix, pivots, late)
"""


CROSSING_SPARSE_SOURCE = r"""

@jit
def _late_solve(k1, late, h, J, original, lu, matrix, pivots, counters):
    # A dense stage attempt already replaced the marker and kept its factors.
    if pivots[0] < 0:
        tiny = np.inf
        for value in original:
            tiny = _min_nonzero(tiny, abs(value))
        if _sparse_solve(lu, original, k1, late, tiny):
            return True
        # The sparse factors can pass the stages and decline this right-hand side.
        if not _form_matrix(matrix, J, _GAMMA * h):
            return False
        counters[2] += 1
        if not _lu(matrix, pivots):
            return False
    late[:] = k1
    return _solve(matrix, pivots, late)
"""


_CROSSING_EDITS = (
    ('    return None\n',
     '    return np.empty(_CROSSINGS), np.empty((_CROSSINGS, size)), np.empty((size, _CROSSINGS))\n'),
    ('watch, counters):\n    _rhs_jac(y, p, pg, f, jacobian)\n',
     'watch, counters):\n'
     '    g, G, D = watch\n'
     '    _rhs_jac_crossings(y, p, pg, f, jacobian, g, G, D)\n'),
    ('    t, h, tries, fresh = 0.0, dt, 0, True\n',
     '    late, rates = np.empty(size), np.empty(_CROSSINGS)\n'
     '    t, h, tries, fresh = 0.0, dt, 0, True\n'),
    ('            kind, shrink = 2, _lost_supply(y, p, pg, step, stages, rtol, atol, counters)\n',
     '            kind, shrink = _crossing_retry(y, p, pg, step, stages, jacobian, original, sparse_lu, b, matrix,\n'
     '                                           pivots, late, rates, watch, rtol, atol, counters)\n'),
)

_CURVED_EDITS = (
    *_CROSSING_EDITS[:-1],
    ('            kind, shrink = 2, _lost_supply(y, p, pg, step, stages, rtol, atol, counters)\n'
     '            norm, factor = _retry(kind, shrink, norm, factor, t, step, retries, counters)\n',
     '            shrink = _crossing_control(y, p, pg, t, step, f, stages, linear, jacobian, original, sparse_lu, b,\n'
     '                                       matrix, pivots, late, rates, watch, lower, rtol, atol, tries, limit,\n'
     '                                       retries, counters)\n'
     '            if shrink < 1.0:\n'
     '                norm, factor = 2.0, shrink\n'),
)


_START_OVER = (
    '            if _start_over(y, first, retries):\n'
    '                counters[8] += 1\n'
    '                t, h, spent, tries, fresh = 0.0, dt, spent + tries, 0, True\n'
    '                continue\n')
_STOP = '            failure[5], failure[6], failure[7] = retries[_END_START], retries[_CURVATURE], retries[2]\n'


def switch_driver(source):
    """Stop a node where its first pass fails: NumPy repeats the call for it, with ramps."""
    if source.count(_START_OVER) != 1:
        raise RuntimeError('ROS3 switch driver expected one start over')
    return source.replace(_START_OVER, _STOP)


def crossing_driver(curved=False):
    """Add crossing control to the existing driver after the acceptance tests."""
    source = SOURCE
    for anchor, replacement in _CURVED_EDITS if curved else _CROSSING_EDITS:
        if source.count(anchor) != 1:
            raise RuntimeError(f'ROS3 crossing driver expected one occurrence of {anchor!r}')
        source = source.replace(anchor, replacement)
    return source + CROSSING_SOURCE + (CURVED_SOURCE if curved else '')
