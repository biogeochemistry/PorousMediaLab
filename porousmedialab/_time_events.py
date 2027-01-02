"""Find time switches and bends before an operator-split reaction call."""
from collections import Counter
from functools import lru_cache
import math
import struct
import warnings

import numexpr as ne
import numpy as np
from numexpr.necompiler import getType

from porousmedialab import desolver, expressions


_TICKS = 2**18  # the shortest call with cuts, in last digits of TIME: each internal step rounds its clock
_UNREADABLE = (ArithmeticError, KeyError, NotImplementedError, SyntaxError, TypeError, ValueError)

def plan(model, groups):
    # A solver without an error test reads other times after a cut, so that a right result can change.
    if model.dcdt.get('TIME') != '1' or model.ode_method in ('rk4', 'butcher5'):
        return ()
    method = model.ode_method
    names = model.constants.keys()
    field = model.dynamic_functions.get('time_event_plan')
    clamp = model.non_negative_rates
    if field and field[:3] == (groups, names, (method, clamp)):
        return field[3]
    try:
        definitions = tuple(tuple(group.items()) for group in groups)
        constants = frozenset(model._expression_constants().keys() - model.species.keys())
        terms = expressions._time_comparisons(definitions, constants, clamp, method)
        result = tuple(filter(expressions._time_term_readable, terms))
    except (RecursionError, SyntaxError, TypeError, ValueError):
        result = ()
    model.dynamic_functions['time_event_plan'] = tuple(map(dict, groups)), frozenset(names), (method, clamp), result
    return result




class _Comparison:
    def __init__(self, expression, checks, values):
        signature = tuple((name, getType(value)) for name, value in values.items())
        programs = expressions._time_programs((expression, *checks), signature)
        if not programs:
            raise ValueError('unsupported comparison operands')
        self.test, *self.checks = programs

    def __call__(self, scope, time):
        scope['TIME'] = time
        for fn in self.checks:
            if not np.isfinite(fn.run(*(scope[key] for key in fn.input_names))).all():
                raise ValueError('nonfinite comparison operand')
        return self.test.run(*(scope[key] for key in self.test.input_names))


def _order(time):
    bits = struct.unpack('>Q', struct.pack('>d', time))[0]
    return ((1 << 64) - 1) ^ bits if bits >> 63 else bits | 1 << 63


def _times(ordered):
    ordered = np.asarray(ordered, dtype=np.uint64)
    return np.where(ordered >> np.uint64(63), ordered ^ np.uint64(1 << 63), ~ordered).view(np.float64)


def _edge(read, scope, left, right, side):
    lo, hi = _order(left), _order(right)
    while hi - lo > 1:
        steps = min(hi - lo, 256)
        whole, rest = divmod(hi - lo, steps)
        index = np.arange(steps + 1, dtype=np.uint64)
        offsets = np.uint64(lo) + index * np.uint64(whole) + index * np.uint64(rest) // np.uint64(steps)
        position = int(np.flatnonzero(read(scope, _times(offsets)) != side)[0])
        lo, hi = map(int, offsets[position-1:position+1])
    return float(_times(hi))


@lru_cache(maxsize=4)
def _fractions(size):
    index = np.arange(size, dtype=float)
    index[1:-1] += .7 * (index[1:-1]**2 * .6180339887498949 % 1. - .5)
    return index / (size - 1)


def _grid(start, stop, size):
    grid = start + (stop-start) * _fractions(size)
    grid[-1] = stop
    return grid


def _sample(read, points, arrays, count):
    block_size = max(1, 1_000_000 // points.size)
    for first in range(0, count, block_size):
        last = min(first + block_size, count)
        scope = {name: value[first:last, None] if value.ndim else value for name, value in arrays.items()}
        sides = np.broadcast_to(read(scope, points), (last-first, len(points)))
        rows, indexes = np.nonzero(sides[:, :-1] != sides[:, 1:])
        yield from ((node+first, interval, sides[node, interval]) for node, interval in zip(rows, indexes))


def _sparse(enough):
    return all(i != j or b-a >= 4 for (i, a, _), (j, b, _) in zip(enough, enough[1:]))


def _edges(read, points, arrays, changes):
    for node, interval, side in changes:
        scope = {name: value[node] if value.ndim else value for name, value in arrays.items()}
        yield _edge(read, scope, points[interval], points[interval+1], side)


def _refine(read, start, stop, arrays, count):
    for size in (4097, 65537):
        points = _grid(start, stop, size)
        changes = list(_sample(read, points, arrays, count))
        if _sparse(changes):
            return tuple(_edges(read, points, arrays, changes))
    return ()


def _forecast(read, start, width, arrays, count):
    calls = start + np.arange(1, 17) * width  # no gap between two calls: rounding could hide a switch there
    starts, ends = calls[:-1], calls[1:] + 1e-9 * width
    points = starts[:, None] + (ends-starts)[:, None] * _fractions(257)
    points[:, -1] = ends
    changes = [[] for _ in starts]
    for node, index, side in _sample(read, points.ravel(), arrays, count):
        call, interval = divmod(index, 257)
        if interval < 256:
            changes[call].append((node, interval, side))
    for grid, found in zip(points, changes):
        if _sparse(found):
            yield from _edges(read, grid, arrays, found)
        else:
            yield from _refine(read, grid[0], grid[-1], arrays, count)


def _search(read, linear, start, stop, horizon, width, arrays, count):
    if linear:
        end = max(stop, horizon)
        points = np.array([start, end])
        return end, tuple(_edges(read, points, arrays, _sample(read, points, arrays, count)))
    points = _grid(start, stop, 257)
    changes = list(_sample(read, points, arrays, count))
    if not _sparse(changes):
        return stop, _refine(read, start, stop, arrays, count)
    first = tuple(_edges(read, points, arrays, changes))
    return start + 16 * width, first + tuple(_forecast(read, start, width, arrays, count))


def _look_in_call(read, linear, start, stop, arrays, count):
    points = _grid(start, stop, 2 if linear else 257)
    changes = list(_sample(read, points, arrays, count))
    if linear or _sparse(changes):
        return tuple(_edges(read, points, arrays, changes))
    return _refine(read, start, stop, arrays, count)


def _find(term, start, stop, horizon, width, values, size):
    expr, linear, checks, _ = term
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        values = {key: np.asarray(value) for key, value in values.items()}
        if not all(np.isfinite(value).all() for value in values.values()):
            raise ValueError('nonfinite comparison binding')
        count = size if any(value.ndim for value in values.values()) else 1
        arrays = {key: np.broadcast_to(v, (count,)) if v.ndim else v for key, v in values.items()}
        read = _Comparison(expr, checks, values)
        try:
            return _search(read, linear, start, stop, horizon, width, arrays, count)
        except (ArithmeticError, ValueError):
            return stop, _look_in_call(read, linear, start, stop, arrays, count)


def _signature(value):
    if type(value) is float:
        return struct.pack('d', value)
    if type(value) in (bool, int):
        return type(value), value
    array = np.asarray(value)
    return array.dtype.str, array.shape, array.tobytes()


@lru_cache(maxsize=64)
def _scalar_search(term, start, stop, horizon, width, bindings, signature):
    # The signature preserves the sign of a floating-point zero.
    return _find(term, start, stop, horizon, width, dict(zip(term[3], bindings)), 1)


def _cached_search(term, start, stop, horizon, width, values, size, signature):
    if all(type(value) in (float, bool, int) for value in values.values()):
        return _scalar_search(term, start, stop, horizon, width, tuple(values.values()), signature)
    return _find(term, start, stop, horizon, width, values, size)


def _term_edges(term, start, stop, constants, width, horizon, size, cache):
    values = {key: constants[key] for key in term[3]}
    signature = tuple(map(_signature, values.values())), None if term[1] else width
    previous = cache.get(term)
    if previous is None or not previous[0] <= start <= stop <= previous[1] or signature != previous[2]:
        try:
            end, edges = _cached_search(term, start, stop, horizon, width, values, size, signature)
        except _UNREADABLE:
            end, edges = stop, ()
        previous = cache[term] = start, end, signature, edges
    return previous[3]


def _cuts(plan, start, stop, constants, width, horizon, size, cache):
    cuts = {}
    for term in plan:
        try:
            edges = _term_edges(term, start, stop, constants, width, horizon, size, cache)
        except _UNREADABLE:
            continue
        for edge in edges:
            if start < edge <= stop:
                cuts[edge] = cuts.get(edge, False) or not term[1]
    return dict(sorted(cuts.items()))


def _snap(edge, start, stop, width):
    for end in (start, stop):
        if abs(edge-end) <= min(4 * math.ulp(end), 1e-9 * width) and abs(_order(edge)-_order(end)) <= 4:
            return end
    return edge


def _limits(start, stop, width, cuts):
    outside = next((edge for edge in cuts if edge > stop), None)
    snapped = {edge: _snap(edge, start, stop, width) for edge in cuts if edge <= stop}
    destinations = Counter(snapped.values())
    if outside is not None:
        destinations[stop] += 1
    limits = {point if destinations[point] == 1 else edge: edge for edge, point in snapped.items()}
    if outside is not None and stop not in limits:
        limits[stop] = outside
    return limits


def _room(edge, sampled, span, width):
    """Leave room for the original comparison to settle at a rounded edge."""
    return min(max(1e-9 * width, 16 * math.ulp(edge)), span / 4) if sampled.get(edge) else 0.


def _bounds(left, right, limits, width, sampled):
    low = limits.get(left, -math.inf)
    high = limits.get(right, right)
    span = right - left
    lo = low
    hi = high
    if left in limits:
        lo = max(math.nextafter(low, math.inf), low + 1e-15 * width, low + _room(low, sampled, span, width))
    if right in limits:
        hi = min(math.nextafter(math.nextafter(high, -math.inf), -math.inf), high - _room(high, sampled, span, width))
    if left in limits and right in limits:
        lo = min(lo, math.nextafter(high, -math.inf))
    return lo, max(hi, lo, left)


def prepare(model, comparisons):
    clocks = model.profiles['TIME']
    start = float(clocks[0])
    width = float(model.dt)
    end = start + width
    if not start < end < math.inf or width < _TICKS * math.ulp(end):
        return ()
    cache = model.dynamic_functions.setdefault('time_event_edges', {})
    try:
        constants = desolver._runtime_constant_values(model._expression_constants())
        cuts = _cuts(comparisons, start, end + 1e-9 * width, constants,
                     width, model.tend, model.N, cache)
    except _UNREADABLE:
        return ()
    if not cuts:
        return ()
    if clocks.size > 1 and not np.max(np.abs(clocks-start)) <= 1e-9 * width:
        return ()
    return _pieces(start, end, width, cuts)


def _pieces(start, end, width, cuts):
    limits = _limits(start, end, width, cuts)
    edges = sorted({start, end, *limits})
    pieces = [(width - (a - start) if b == end else b - a, _bounds(a, b, limits, width, cuts))
              for a, b in zip(edges, edges[1:])]
    return [piece for piece in pieces if piece[0] > 0]  # a cut in the last digits of the call can leave no time
