"""Charge balance and live parameter layout for implicit reaction pH."""

from dataclasses import dataclass
from math import log

import numpy as np

from porousmedialab.phcalc import _water_ph


LN10 = log(10.0)
_RTOL = float(4 * np.finfo(float).eps)
_MAX_ITERATIONS = 100
WATER_KEYS = ('_pml_ph_pKw', '_pml_ph_m')
OPS = frozenset(('ph', 'ph_alpha', 'ph_charge', 'ph_slope'))


@dataclass(frozen=True)
class Structure:
    """Ordered (state row, top charge, alpha names) components and water names."""

    components: tuple
    water: tuple
    background: str | None = None

    @property
    def keys(self):
        return (*WATER_KEYS, *(name for a, (_, _, names) in enumerate(self.components)
                               for name in acid_keys(a, names)))


def acid_keys(component, names):
    return tuple(f'_pml_ph_logbeta_{component}_{k}' for k in range(1, len(names)))


def ph(result):
    return result[0]


def slope(result):
    return result[1]


def charge(result, component):
    return result[2][component]


def alpha(result, component, state):
    return result[3][component][state]


def _components(structure, rows, params):
    offset = len(WATER_KEYS)
    for (_, z, names), row in zip(structure.components, rows):
        if names:
            count = len(names) - 1
            yield np.maximum(row, 0.0), z, (0.0, *params[offset:offset + count])
            offset += count
        else:
            yield row, z, ()


def _bounds(components, pkw, m):
    low, high = 0.0, 0.0
    for total, z, beta in components:
        bottom = z - (len(beta) - 1) if beta else z
        low = low + total * bottom
        high = high + total * z
    return _water_ph(m * low, pkw) - 0.1, _water_ph(m * high, pkw) + 0.1


def _moments(p, z, beta):
    logs = tuple(b + (LN10 * k) * p for k, b in enumerate(beta[1:], 1))
    peak = 0.0
    for term in logs:
        peak = np.maximum(peak, term)
    weights = (np.exp(-peak), *(np.exp(term - peak) for term in logs))
    denominator = sum(weights)
    fractions = tuple(weight / denominator for weight in weights)
    mean = sum((z - k) * a for k, a in enumerate(fractions))
    variance = sum(a * ((z - k) - mean)**2 for k, a in enumerate(fractions))
    return mean, variance, fractions


def _balance(p, components, pkw, m):
    net, variance = 0.0, 0.0
    means, fractions = [], []
    for total, z, beta in components:
        mean, var, states = _moments(p, z, beta) if beta else (z, 0.0, ())
        net = net + total * mean
        variance = variance + total * var
        means.append(mean)
        fractions.append(states)
    h, oh = 10.0**(-p), 10.0**(p - pkw)
    f = m * net + (h - oh)
    df = -LN10 * (h + oh + m * variance)
    return f, df, (h, oh), tuple(means), tuple(fractions)


def _correction(f, df):
    valid = np.isfinite(f) & np.isfinite(df) & (df < 0)
    return np.divide(f, df, out=np.full_like(f, np.inf), where=valid)


def _iterate(components, pkw, m, lo, hi, valid):
    p = 0.5 * (lo + hi)
    previous = hi - lo
    done = ~valid
    iterations = np.zeros(p.shape, dtype=int)
    for iteration in range(1, _MAX_ITERATIONS + 1):
        f, df, *_ = _balance(p, components, pkw, m)
        lo = np.where(~done & (f > 0), p, lo)
        hi = np.where(~done & (f < 0), p, hi)
        step = _correction(f, df)
        candidate = p - step
        width = hi - lo
        tol = 1e-12 + _RTOL * np.abs(p)
        small, narrow = np.abs(step) <= tol, width <= tol
        bisect = ((candidate <= lo) | (candidate >= hi)
                  | (np.abs(step) > 0.5 * previous) | ~np.isfinite(candidate))
        next_p = np.where(narrow | (~small & bisect), 0.5 * (lo + hi),
                          np.clip(candidate, lo, hi))
        p = np.where(done | (f == 0), p, next_p)
        iterations[~done] = iteration
        done |= (f == 0) | small | narrow
        if done.all():
            break
        previous = np.where(bisect, width, np.abs(step))
    return np.where(done & valid, p, np.nan), lo, hi, iterations


def roots(structure, rows, params, lanes):
    """Solve independent lanes and evaluate all moments at the polished root."""
    pkw, m = params[:2]
    components = tuple(_components(structure, rows, params))
    lo, hi = (np.broadcast_to(v, (lanes,)) for v in _bounds(components, pkw, m))
    valid = np.isfinite(lo) & np.isfinite(hi) & (lo < hi)
    for row in rows:
        valid &= np.isfinite(row)
    p, lo, hi, iterations = _iterate(components, pkw, m, lo, hi, valid)
    f, df, *_ = _balance(p, components, pkw, m)
    step = _correction(f, df)
    p = np.where(np.isfinite(step), np.clip(p - step, lo, hi), np.nan)
    f, df, (h, oh), means, fractions = _balance(p, components, pkw, m)
    valid = np.isfinite(p) & np.isfinite(f) & np.isfinite(df) & (df < 0)
    valid &= np.isfinite(h / m) & np.isfinite(oh / m)
    return np.broadcast_to(np.where(valid, p, np.nan), (lanes,)), df, means, fractions, iterations


def _scalar_moments(count):
    # Literal arity keeps the Numba kernel allocation-free.
    logs = [f'    l{k} = beta[{k-1}] + ({LN10!r} * {k}) * p' for k in range(1, count)]
    peak = 'max(0.0, ' + ', '.join(f'l{k}' for k in range(1, count)) + ')' if logs else '0.0'
    weights = ['    w0 = np.exp(-peak)']
    weights.extend(f'    w{k} = np.exp(l{k} - peak)' for k in range(1, count))
    denom = ' + '.join(f'w{k}' for k in range(count))
    fractions = [f'    a{k} = w{k} / denom' for k in range(count)]
    mean = ' + '.join(f'(z - {k}) * a{k}' for k in range(count))
    var = ' + '.join(f'a{k} * ((z - {k}) - mean)**2' for k in range(count))
    states = ' '.join(f'a{k},' for k in range(count))
    return '\n'.join(('@jit', f'def _ph_moments_{count}(p, z, beta):', *logs,
                      f'    peak = {peak}', *weights, f'    denom = {denom}', *fractions,
                      f'    mean = {mean}', f'    return mean, {var}, ({states})'))


def _scalar_balance(structure):
    lines = ['@jit', 'def _ph_balance(p, rows, params):', '    pkw, m = params[:2]',
             '    net, variance = 0.0, 0.0']
    fractions = []
    offset = len(WATER_KEYS)
    for a, (_, z, names) in enumerate(structure.components):
        if names:
            end = offset + len(names) - 1
            lines.append(f'    q{a}, v, a{a} = _ph_moments_{len(names)}(p, {z!r}, params[{offset}:{end}])')
            lines.extend((f'    net += rows[{a}] * q{a}', f'    variance += rows[{a}] * v'))
            offset = end
        else:
            lines.extend((f'    q{a} = {z!r}', f'    net += rows[{a}] * q{a}', f'    a{a} = ()'))
        fractions.append(f'a{a},')
    means = ' '.join(f'q{a},' for a in range(len(structure.components)))
    lines.extend(('    h, oh = 10.0**(-p), 10.0**(p - pkw)',
                  f'    df = -{LN10!r} * (h + oh + m * variance)',
                  f'    return m * net + (h - oh), df, h, oh, ({means}), ({" ".join(fractions)})'))
    return '\n'.join(lines)


def _scalar_bounds(structure):
    lines = ['@jit', 'def _ph_bounds(rows, pkw, m):', '    low, high = 0.0, 0.0']
    for a, (_, z, names) in enumerate(structure.components):
        bottom = z - (len(names) - 1) if names else z
        lines.extend((f'    low += rows[{a}] * {bottom!r}', f'    high += rows[{a}] * {z!r}'))
    lines.append('    return _ph_water(m * low, pkw) - 0.1, _ph_water(m * high, pkw) + 0.1')
    return '\n'.join(lines)


_SCALAR_SOLVE = f'''
@jit
def _ph_water(q, pkw):
    water = 2.0 * 10.0**(-0.5 * pkw)
    half = 0.5 * abs(q) + 0.5 * np.hypot(q, water)
    term = np.log10(half)
    return pkw + term if q >= 0 else -term

@jit
def _ph_step(f, df):
    if np.isfinite(f) and np.isfinite(df) and df < 0.0:
        return f / df
    return np.inf

@jit
def _ph_candidate(p, step, lo, hi, previous):
    tol = 1e-12 + {_RTOL!r} * abs(p)
    newton = p - step
    width = hi - lo
    if width <= tol:
        return 0.5 * (lo + hi), width, True
    if abs(step) <= tol:
        return min(max(newton, lo), hi), abs(step), True
    if not np.isfinite(newton) or newton <= lo or newton >= hi or abs(step) > 0.5 * previous:
        return 0.5 * (lo + hi), width, False
    return newton, abs(step), False

@jit
def _ph_iterate(rows, params, lo, hi):
    p = 0.5 * (lo + hi)
    previous = hi - lo
    for _ in range({_MAX_ITERATIONS}):
        f, df, _, _, _, _ = _ph_balance(p, rows, params)
        if f == 0.0:
            return p, lo, hi
        if f > 0.0:
            lo = p
        if f < 0.0:
            hi = p
        p, previous, done = _ph_candidate(p, _ph_step(f, df), lo, hi, previous)
        if done:
            return p, lo, hi
    return np.nan, lo, hi

@jit
def _ph_finish(p, rows, params, lo, hi):
    f, df, _, _, _, _ = _ph_balance(p, rows, params)
    step = _ph_step(f, df)
    if np.isfinite(step):
        p = min(max(p - step, lo), hi)
    else:
        p = np.nan
    f, df, h, oh, means, fractions = _ph_balance(p, rows, params)
    m = params[1]
    if not (np.isfinite(f) and np.isfinite(df) and df < 0.0
            and np.isfinite(h / m) and np.isfinite(oh / m)):
        p = np.nan
    return p, df, means, fractions

@jit
def _ph_start(rows, params):
    pkw, m = params[:2]
    lo, hi = _ph_bounds(rows, pkw, m)
    if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
        return _ph_finish(np.nan, rows, params, lo, hi)
    p, lo, hi = _ph_iterate(rows, params, lo, hi)
    return _ph_finish(p, rows, params, lo, hi)
'''


def _scalar_root(structure):
    totals = ', '.join(f'_ph_total(rows[{a}])' if names else f'rows[{a}]'
                       for a, (_, _, names) in enumerate(structure.components))
    return f'''
@jit
def _ph_total(total):
    return max(total, 0.0) if np.isfinite(total) else np.nan

@jit
def _ph_root(rows, params):
    return _ph_start(({totals},), params)
'''


def scalar_source(structure):
    """Generate scalar helpers from topology alone, with numerical values supplied at runtime."""
    arities = sorted({len(names) for _, _, names in structure.components if names})
    return '\n\n'.join((*map(_scalar_moments, arities), _scalar_balance(structure),
                         _scalar_bounds(structure), _SCALAR_SOLVE, _scalar_root(structure)))
