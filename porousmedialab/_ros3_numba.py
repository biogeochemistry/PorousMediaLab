"""Source template for the compiled per-node ROS3 engine."""

# The generated module supplies the tableau, kernels, and JIT decorators.
SOURCE = r"""
from porousmedialab._ros3_power import _npow

# Same value as rosenbrock._POSITIVITY_NORM.
_POSITIVITY_NORM = 8.0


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
def _refresh(y, p, pg, f, jacobian, counters, failure):
    _rhs_jac(y, p, pg, f, jacobian)
    counters[0] += 1
    counters[1] += 1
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
def _step_failure(tries, limit, t, step):
    if tries >= limit:
        return 2
    if t + step == t or step <= 0.0:
        return 3
    return 0


@jit
def _accepted_time(t, step, dt):
    return dt if step >= (dt - t) * (1.0 - 1e-12) else t + step


@jit
def _node(y, p, pg, dt, rtol, atol, lower, limit, counters, failure, clock):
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
    t, h, tries, fresh = 0.0, dt, 0, True
    while t < dt:
        step = min(h, dt - t)
        reason = _step_failure(tries, limit, t, step)
        if reason:
            _record_failure(failure, clock, reason, tries, 0, t, step)
            break
        if fresh:
            reason = _refresh(y, p, pg, f, jacobian, counters, failure)
            if reason:
                _record_failure(failure, clock, reason, tries, 1, t, step)
                break
        valid = _attempt(y, p, pg, step, f, jacobian, original, sparse_lu, b,
                         matrix, pivots, stages, counters)
        norm = _error_norm(y, stages, rtol, atol) if valid else np.inf
        if norm <= 1.0 and _crosses_floor(y, f, stages[4], lower):
            norm = _POSITIVITY_NORM
            counters[6] += 1
        factor = _clip(0.9 * max(norm, 1e-16) ** (-1.0 / 3), 0.2, 5.0)
        tries += 1
        fresh = norm <= 1.0
        if fresh:
            counters[4] += 1
            y[:] = stages[4]
            t = _accepted_time(t, step, dt)
        else:
            counters[5] += 1
            factor = min(factor, 0.85)
        h = step * factor
    counters[3] = tries


@jit
def integrate_serial(Y, dt, P, PG, rtol, atol, lower, limit, counts, failures, clocks):
    for n in range(Y.shape[1]):
        _node(Y[:, n], P[:, n].copy(), PG[:, n].copy(), dt, rtol, atol, lower, limit,
              counts[n], failures[n], clocks[n])


@parallel_jit
def integrate_parallel(Y, dt, P, PG, rtol, atol, lower, limit, counts, failures, clocks):
    for n in prange(Y.shape[1]):
        _node(Y[:, n], P[:, n].copy(), PG[:, n].copy(), dt, rtol, atol, lower, limit,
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

"""


DENSE_ROUTE_SOURCE = r"""

_SPARSE_ORIGINAL = 1
_SPARSE_FACTORS = 1


@jit
def _attempt(y, p, pg, step, f, jacobian, original, lu, b, matrix, pivots, stages, counters):
    return _stages(y, p, pg, step, f, jacobian, matrix, pivots, stages, counters)
"""
