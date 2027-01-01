"""ROS3 on the threshold of a switch, for example ``where(O > K, 1, 0)``.

If O rises below K and falls above it, the solution stays at K: the switch is on for a part of the time. A step sees
only one side and crosses the threshold again and again. Then ROS3 mixes the rates of both sides in this node:
``s * (rates above) + (1 - s) * (rates below)``. The share ``s`` goes from 0 to 1 along a ramp, and the threshold is
where ``s`` holds the solution. Along the ramp, the change of the rates moves no species by more than its tolerance
unit. The text of the model does not change.

The exact solution goes to and fro between the places directly below and above the threshold. So each side of a ramp
reads all other comparisons at its own place there, not at the state, which rests near the middle of the ramp.

Most calls end without a ramp. ``Order`` tells when a node may have one.
"""

from typing import NamedTuple

import numpy as np

from porousmedialab import _sum_forms

_PASSES = 3  # of one threshold in one call, before its ramp starts
_MOST = 6  # ramps of one node. Each one doubles the evaluations while the solution is on all of them.
_SENSE = {'gt': 1, 'ge': 1, 'lt': -1, 'le': -1}
_COMPARES = {**_SENSE, 'eq': 1, 'ne': 1}
_JUMPS = frozenset((*_COMPARES, 'and', 'or', 'not', 'where', 'ph'))  # their value can jump, or it is the pH
_USED_UP = 2e-16  # reads the slope of a used-up species: just above the floor with which the rates read it
_BELOW = 10.0  # times atol: how far below zero a stage takes a used-up species
_DRIFT, _SHIFT = 1.2, 0.1  # changes of the width and of the share at the threshold that a ramp follows
_NEAR = 0.1  # of the width: the largest distance of the solution from the middle of its ramp
_SWING = 0.1  # of a tolerance unit: the width of a ramp whose jump moves the solution only through other species
_BESIDE = 1e-7  # of a tolerance unit: from a threshold to the places directly below and above it
_OTHER = 1e-3  # of its own tolerance unit: the largest change of a species on the way to such a place
_VISIBLE = 1e-14  # relative: a smaller distance from a threshold is rounding
_MOVES = 5  # to such a place, because a threshold can be curved
_PARTS = 20  # of a call: the longest step of a node on a ramp, while its rates have comparisons without a ramp
_SHARED = 1e-3  # a ramp with less of a mode that grows is stable
_SINGULAR = 1e-3  # smallest determinant of the scaled jumps with which several ramps hold a solution
_TINY = 1e-6  # of a tolerance unit: on the threshold
_ROUNDING = 1e-12  # relative: a smaller determinant or jump is zero
_END = 1e-9  # of a tolerance unit: from a threshold to the end of a call
_HOME = 1.2  # tolerance units: the longest way from the start of a call to a ramp there. settle() leaves up to 1.1
_SAME = 1e-9  # of a tolerance unit: two thresholds are one
FIRST, STRICT, PLAIN, LAST = range(4)  # the passes of Order


class Switch(NamedTuple):
    """The comparisons with one threshold: high - low against 0."""

    high: int
    low: int
    members: tuple  # (node, op, sense). The sense is 1 if the comparison is true for high > low, and -1 if false
    acts_on: tuple  # species in high or low that the switch can move


class _Nodes:
    """The part of a graph that SumForms reads."""

    def __init__(self, nodes, literal):
        self.nodes, self.literal = nodes, literal


def _key(form):
    """Return the form divided by one of its coefficients, and the sign of this coefficient."""
    pivot = min(form, key=lambda product: sorted(product))
    scale = form[pivot]
    return frozenset((product, coefficient / scale) for product, coefficient in form.items()), 1 if scale > 0 else -1


class _Text:
    """The comparisons in the rates of a model."""

    def __init__(self, graph, outputs, reachable, is_bool):
        self.nodes, self.outputs, self.reachable = graph.nodes, outputs, reachable
        self.sums = _sum_forms.SumForms(_Nodes(graph.nodes, graph.literal), reachable, is_bool)
        self.parents, self.jumping = {}, set()
        for i in reachable(graph.nodes, outputs):
            op, args, _ = graph.nodes[i]
            if op in _JUMPS or not self.jumping.isdisjoint(args):
                self.jumping.add(i)
            for arg in args:
                self.parents.setdefault(arg, []).append(i)
        self.compares = [i for i in sorted(self.jumping) if graph.nodes[i][0] in _COMPARES]

    def form(self, i):
        """Return high - low of a comparison as a sum of products, or nothing if this difference can jump."""
        high, low = self.nodes[i][1]
        if high not in self.jumping and low not in self.jumping:
            return _sum_forms.subtract(self.sums(high), self.sums(low))

    def breaks(self, i, form):
        """Tell if the rates can jump where comparison i changes. A clamp has equal values of ``where`` there."""
        return i in self.outputs or any(self._breaks(i, *self.nodes[parent][:2], form) for parent in self.parents[i])

    def _breaks(self, i, op, args, form):
        if op != 'where' or i in args[1:]:
            return True
        ratio = _sum_forms.ratio(_sum_forms.subtract(self.sums(args[1]), self.sums(args[2])), form)
        return ratio is None or any(  # such a factor can be infinite at the threshold
            _sum_forms.ratio(self.sums(k), form)
            for k in self.reachable(self.nodes, [factor for factor, _ in ratio[0]]))

    def reads(self, i):
        return {self.nodes[k][2] for k in self.reachable(self.nodes, (i,)) if self.nodes[k][0] == 'species'}

    def moves(self, members):
        """Return the species whose rates change with these comparisons, also through other species."""
        moved = {row for row, output in enumerate(self.outputs)
                 if not members.isdisjoint(self.reachable(self.nodes, (output,)))}
        while more := {row for row, output in enumerate(self.outputs)
                       if row not in moved and not moved.isdisjoint(self.reads(output))}:
            moved |= more
        return moved


def _switch(text, members):
    """Return the switch with these comparisons, or nothing if the rates do not jump there or nothing is held."""
    if not any(jump for *_, jump in members):
        return None
    first, op, turn, _ = next(member for member in members if member[1] in _SENSE)
    acts_on = tuple(sorted(text.moves({i for i, *_ in members}) & text.reads(first)))
    if not acts_on:
        return None
    turn *= _SENSE[op]  # the sense of the others is relative to high - low of the first
    return Switch(*text.nodes[first][1], tuple((i, op_i, sense * turn) for i, op_i, sense, _ in members), acts_on)


def find(graph, outputs, reachable, is_bool):
    """Return the switches that can hold a species at their threshold, the species that the comparisons read if one of
    these switches has other comparisons beside it, the comparisons, and those whose sides cannot jump.

    A clamp, ``where(Ca > K, k * (Ca - K), 0)``, is no switch, because its rate does not jump. A comparison that cannot
    act, through the rates, on a species that it reads is no switch too: a clock or a season.
    """
    text, found, smooth = _Text(graph, outputs, reachable, is_bool), {}, []
    for i in text.compares:
        form = text.form(i)
        if form is not None:
            smooth.append(i)
        if form:
            key, sign = _key(form)
            op = graph.nodes[i][0]
            found.setdefault(key, []).append((i, op, sign * _COMPARES[op], op in _SENSE and text.breaks(i, form)))
    switches = tuple(filter(None, (_switch(text, members) for members in found.values())))
    alone = all(len(switch.members) == len(text.compares) for switch in switches)
    others = () if alone else tuple(sorted(set().union(*map(text.reads, text.compares))))
    return switches, others, tuple(text.compares), tuple(smooth)


def forced(switches):
    """Return the text that replaces the value of each comparison. F holds 1 above, -1 below and 0 for no ramp."""
    text = {'eq': 'F[{0}] > 1', 'ne': 'F[{0}] < 2'}
    return {i: (j, text.get(op, 'F[{0}] > 0' if sense > 0 else 'F[{0}] < 0').format(j))
            for j, switch in enumerate(switches) for i, op, sense in switch.members}


def sides(switches):
    """Return the text of an array that is true where high > low."""
    rows = [next(f'v{i}' if sense > 0 else f'(~v{i})' for i, op, sense in switch.members if op in _SENSE)
            for switch in switches]
    return f'{rows[0]}[None]' if len(rows) == 1 else 'np.array((%s))' % ', '.join(rows)


def _balance(pushes, speeds, limit=_SINGULAR):
    """Return the changes of the shares that stop all speeds of a node, or NaN if the jumps do not give them."""
    if pushes.shape[1] == 1:
        return np.where(np.isfinite(pushes) & (pushes != 0.0), -speeds / pushes, np.nan)
    scaled = pushes / np.max(np.abs(pushes), axis=2, keepdims=True)
    scaled /= np.max(np.abs(scaled), axis=1, keepdims=True)
    fits, changes = np.abs(np.linalg.det(scaled)) > limit, np.full(speeds.shape, np.nan)
    changes[fits] = -np.linalg.solve(pushes[fits], speeds[fits])
    return changes


def _modes(pushes):
    """Return the eigenvalues and the eigenvectors of the matrix of each node."""
    return np.linalg.eig(pushes) if pushes.shape[1] > 1 else (pushes[:, 0], np.ones_like(pushes))


def _within(share):
    return (share > 0.0) & (share < 1.0)


def _hold(at_the_state, on_the_threshold, stable):
    """Return the share at which the solution stays on the threshold, or +-infinity if only the state beside it rests.

    A share that is not stable does not hold the solution: a larger one leads up, and a smaller one down.
    """
    rests = _within(at_the_state) & ~(stable & _within(on_the_threshold))
    beside = np.where((on_the_threshold > 0.5) == stable, np.inf, -np.inf)
    return np.where(rests, beside, np.where(stable, on_the_threshold, np.nan))


def _kept(moves, J, time):
    """Return what the species keep of these rates after this time. moves: (rate, species, node, ...)."""
    stiff, rates = np.eye(moves.shape[1]) - time[:, None, None] * J, np.moveaxis(moves, (2, 1), (0, 1))
    kept = -_balance(stiff, rates.reshape(*rates.shape[:2], -1), _ROUNDING).reshape(rates.shape)
    return np.moveaxis(np.where(np.isfinite(kept).all(axis=tuple(range(1, kept.ndim)), keepdims=True), kept, rates),
                       (0, 1), (2, 1))


def _along(ways, slopes, held, place):
    """Return the motion along the ways of the switches in held that takes the place of each of them to zero."""
    both = (held[:, None] & held[None]).transpose(2, 0, 1)
    pushes = np.where(both, np.einsum('jsn,isn->nji', slopes, ways), np.eye(len(held)))
    changes = _balance(pushes, np.where(held, place, 0.0).T[..., None], _ROUNDING)
    return np.einsum('isn,in->sn', ways, changes[..., 0].T)


def _corners(share, inside, forced):
    """Return the corners of the ramps of each node: the first one, nodes, sides, weights and slopes of the weights."""
    count = 1 << inside.sum(axis=0)
    first, column = np.cumsum(count) - count, np.repeat(np.arange(len(count)), count)
    rank, digit = np.arange(len(column)) - first[column], np.maximum(np.cumsum(inside, axis=0) - 1, 0)
    F = np.zeros((len(share), len(column)), dtype=int) if forced is None else forced[:, column]
    weight, signs = np.ones(len(column)), {}
    for j in np.flatnonzero(inside.any(axis=1)):
        mixed, side = inside[j, column], np.where(rank >> digit[j, column] & 1, 1, -1)
        part = np.where(side > 0, share[j, column], 1.0 - share[j, column])
        F[j] = np.where(mixed, side, F[j])
        weight *= np.where(mixed, part, 1.0)
        signs[j] = np.where(mixed, side / part, 0.0)
    return first, column, F, weight, signs


def _sums(terms, axis, first=(0,)):
    """Return the sum of each group of terms along the axis, or zero if only rounding is left: no jump of this rate."""
    total, size = (np.add.reduceat(part, first, axis=axis) for part in (terms, np.abs(terms)))
    return np.where(np.abs(total) > _ROUNDING * size, total, 0.0)


class End(NamedTuple):
    """The ramps at a state: arrays with one value for each switch and node."""

    state: np.ndarray
    place: np.ndarray  # high - low
    slopes: np.ndarray  # of the place in the species
    inside: np.ndarray  # the state is on the ramp
    width: np.ndarray  # of the ramp, or 1
    share: np.ndarray
    goal: np.ndarray  # the share at which the solution stays on the threshold
    narrow: np.ndarray  # the width for which the jump moves no species by more than its tolerance unit along the ramp
    jumps: dict  # switch -> change of the rates from below to above


class Order:
    """The passes in which a node tries to solve its call. It ends with the first one that succeeds.

    FIRST has no ramps. If it fails and the node has passed one threshold several times, STRICT repeats the call with
    ramps. The node leaves it at the first doubt: another comparison has not the same value at the state and beside the
    threshold of a ramp. PLAIN are the repeats without ramps that ROS3 takes after FIRST, as if there was no STRICT.
    Where they end the run, LAST repeats the call with ramps and has no doubts.
    """

    def __init__(self, size):
        self.at = np.full(size, FIRST)
        self.passed, self.doubt = np.zeros((2, size), dtype=bool)  # passed: one threshold, several times, without ramps
        self.tests = np.zeros((3, size), dtype=int)  # of ROS3, at the end of FIRST

    def ramps(self, nodes):
        """True for the nodes that may have ramps."""
        return (self.at[nodes] == STRICT) | (self.at[nodes] == LAST)


class Ramps:
    """The reaction program for ROS3, with ramps in the nodes that need them. It has the methods of the program."""

    def __init__(self, program, Y, dt, rtol, atol, signless, work):
        self.order = Order(Y.shape[1])
        self.program, self.crossings, self.ir = program, program.crossings, program.ir
        self.switches, self.others, self.work = program.ir.switches, program.ir.others, work
        self.members = np.array([len(switch.members) for switch in self.switches])
        self.switch_of = {i: j for j, switch in enumerate(self.switches) for i, *_ in switch.members}
        self.dt, self.rtol, self.signless = dt, rtol, signless
        self.atol = np.broadcast_to(atol, (len(Y), 1))
        self.acts = np.zeros((len(self.switches), len(Y)), dtype=bool)
        for j, switch in enumerate(self.switches):
            self.acts[j, list(switch.acts_on)] = True
        self.read = np.isin(np.arange(len(Y)), self.others)[:, None]  # by a comparison
        shape = len(self.switches), Y.shape[1]
        self.on, self.above = np.zeros((2, *shape), dtype=bool)  # ramps, and the sides at the start of the step
        self.held = np.zeros(shape, dtype=bool)  # the ramp held the solution when the state was last on it
        self.any = np.zeros(shape[1], dtype=bool)  # nodes with ramps
        self.count, self.turns = np.zeros((2, *shape), dtype=int)  # all passes, and those from start to end
        self.centre, self.width = np.zeros((2, *shape))
        self.goal = np.full(shape, np.nan)  # at the start of the step
        self.jump = np.zeros((shape[0], *Y.shape))  # of the rates at the threshold of a ramp
        self.way = np.zeros((shape[0], *Y.shape))  # of the state through this threshold
        self.time = np.zeros(shape[1])  # the last step
        self.changed, self.due, self.active = np.zeros(0, dtype=int), False, False  # active: a node has a ramp
        self.plain, self.near = program.switch_kernels(False), None  # near: the call starts on the threshold

    # The kernels
    def _evaluate(self, name, Y, C, nodes):
        if self.active and self.any[nodes].any():
            out, sides, end = self._mix(name, Y, C, nodes)
        else:
            (*out, sides), end = self.program.evaluate(self.plain[name], Y, C, nodes), None
        if name != 'rhs_clamps':
            self.nodes, self.seen = nodes, (sides, end)
        return out

    def rhs(self, Y, C, nodes):
        return self._evaluate('rhs', Y, C, nodes)[0]

    def rhs_jac(self, Y, C, nodes):
        return self._evaluate('rhs_jac', Y, C, nodes)

    def rhs_jac_crossings(self, Y, C, nodes):
        return self._evaluate('rhs_jac_crossings', Y, C, nodes)

    def rhs_clamps(self, Y, C, nodes):
        return self._evaluate('rhs_clamps', Y, C, nodes)[0]

    def _arguments(self, Y, C, nodes, read=None):
        """Return high - low of each switch and its slopes, or those that read gives.

        A used-up species goes on along its slope a little below zero, so that a threshold far below atol is not passed
        at zero. Farther below, the threshold reads it as the rates do.
        """
        low, read = (Y < _USED_UP) & (Y >= -_BELOW * self.atol) & self.signless, read or self.program.switch_arguments
        if not low.any():
            return read(Y, C, nodes)
        z, slopes = read(np.where(low, _USED_UP, Y), C, nodes)
        return z + np.sum(slopes * np.where(low, Y - _USED_UP, 0.0), axis=1), slopes

    def _mix(self, name, Y, C, nodes, forced=None, held=None):
        """Mix the rates of both sides of each ramp on which the state is, with their slopes. Return also the sides that
        the text gives, and the ramps at the state. Beside a ramp the text decides, except between the ramp and its
        threshold: there the ramp does.

        forced holds 1 or -1 for a switch that must be above or below, else 0. held holds high - low of the switches
        with a ramp, if Y is not where the solution stands on them.
        """
        z, slopes = self._arguments(Y, C, nodes)
        on = self.on[:, nodes] if forced is None else self.on[:, nodes] & (forced == 0)
        share = np.where(on, self.centre[:, nodes] + (z if held is None else held) / self.width[:, nodes], 0.0)
        inside = (share > 0.0) & (share < 1.0)
        first, column, F, weight, signs = _corners(share, inside, forced)
        # A call can start a little beside its threshold, and the ramp is there. It decides between the two.
        between = on & np.where(z > 0.0, share <= 0.0, (z < 0.0) & (share >= 1.0))
        F = np.where(between[:, column], np.where(z > 0.0, -1, 1)[:, column], F)
        parts, sides, X = self._rates(name, Y[:, column], C, nodes[column], F, z[:, column], slopes[..., column])
        self._compare(Y[:, column], X, C, nodes[column], (inside | between)[:, column], forced)
        out = parts if len(column) == len(nodes) else [
            np.add.reduceat(value * weight[:, None, None], first, axis=0) if k == 1 else
            np.add.reduceat(value * weight, first, axis=-1) for k, value in enumerate(parts)]
        end = None
        if name.startswith('rhs_jac'):
            self.work.jac_node_evals += len(column) - len(nodes)
            width = np.where(inside, self.width[:, nodes], 1.0)
            end = End(Y, z, slopes, inside, width, share, *np.full((2, *z.shape), np.nan), {})
            self._slopes(end, nodes, out, first, {
                j: [value * (weight * sign)[(..., *(None,) * 2 * (k == 1))] for k, value in enumerate(parts[:3])]
                for j, sign in signs.items()})
        if name != 'rhs_clamps':  # it looks at a state again
            self.work.rhs_node_evals += len(column) - len(nodes)
            sides = sides[:, first]
        return out, sides, end

    def _rates(self, name, Y, C, nodes, F, z, slopes):
        """Return the rates of each corner, the sides that the text gives, and the places that the comparisons read."""
        X = self._places(Y, C, nodes, F, z, slopes) if self.others else Y
        *parts, sides = self.program.evaluate(self.program.switch_kernels(True)[name], Y, C, nodes, F, X)
        parts[0][:, np.isnan(X).any(axis=0)] = np.nan  # a comparison reads NaN as if it was a number
        return parts, sides, X

    def _compare(self, Y, X, C, nodes, inside, forced):
        """Doubt a comparison that has another value at X than at Y, but not that of a ramp that decides at Y."""
        strict = self.order.at[nodes] == STRICT
        if forced is not None or not self.others or not (inside & strict).any():
            return
        values, arguments = self.program.compare_kernels()
        other = self.program.evaluate(values, X, C, nodes) != self.program.evaluate(values, Y, C, nodes)
        for row, i in enumerate(self.ir.compares):
            if i in self.switch_of:
                other[row] &= ~inside[self.switch_of[i]]
        if other.any():
            other[np.isin(self.ir.compares, self.ir.smooth)] &= ~self._same(arguments, Y, C, nodes, inside)
        self.order.doubt[nodes[other.any(axis=0) & strict]] = True

    def _same(self, arguments, Y, C, nodes, inside):
        """True for a comparison that is the event of a ramp around the state in another text, for example with another
        constant of the same value: at the state, it has the same place and the same slopes.
        """
        z, slopes = self._arguments(Y, C, nodes, lambda *state: self.program.evaluate(arguments, *state))
        slopes = slopes * self._unit(Y)
        event = np.concatenate((z[:, None], slopes), axis=1) / np.sum(np.abs(slopes), axis=1)[:, None]
        same = np.zeros(z.shape, dtype=bool)
        for row, i in enumerate(self.ir.smooth):
            if i in self.switch_of:
                for sign in (1, -1):
                    same |= inside[self.switch_of[i]] & (np.abs(event - sign * event[row]).sum(axis=1) <= _SAME)
        return same

    def _places(self, Y, C, nodes, F, z, slopes, beside=_BESIDE):
        """Return for each corner its place directly beside the thresholds of its ramps, along their jumps.

        F holds the side: 1 is above, -1 is below, 0 is no ramp. A place that is not reached is NaN, and so are all
        rates of this corner.
        """
        X, at = Y.copy(), np.flatnonzero(F.any(axis=0))
        if not at.size:
            return X
        Y, nodes, z, slopes = Y[:, at], nodes[at], z[:, at], slopes[..., at]
        held, ways, far = F[:, at] != 0, self.way[:, :, nodes], np.arange(len(at))
        size = self._distance(Y, slopes, ways, beside or _BESIDE)
        target, close = (F[:, at] if beside else 0.0) * size, 0.1 * size
        # A loss that uses up a species gets slower with it: the species comes near zero, but not to it. The species
        # that a threshold of these ramps reads are free.
        slow, place = self.signless & (Y > 0.0) & ~(held[:, None] & (slopes != 0.0)).any(axis=0), Y.copy()
        for _ in range(_MOVES):  # those that are not there yet
            at_start = Y[:, far]
            moved = place[:, far] + _along(ways[..., far], slopes, held[:, far], z - target[:, far])
            low = slow[:, far] & (moved < 0.5 * at_start)
            if low.any():
                moved = np.where(low, 0.25 * at_start ** 2 / (at_start - moved), moved)
            place[:, far] = moved
            z, slopes = self._arguments(moved, C, nodes[far])
            more = (held[:, far] & ~(np.abs(z - target[:, far]) <= close[:, far])).any(axis=0)
            far, z, slopes = far[more], z[:, more], slopes[..., more]
            if not far.size:
                break
        place[:, far] = np.nan
        X[:, at] = place
        return X

    def _distance(self, Y, slopes, ways, part):
        """Return high - low of the places beside each threshold: this part of a tolerance unit. But on the way there,
        another species with a small stock must not pass a threshold of its own.
        """
        unit = self._unit(Y)
        moves = np.max(np.abs(ways) / unit, axis=1) / np.abs(np.sum(slopes * ways, axis=1))
        size = np.minimum(part * np.sum(np.abs(slopes) * unit, axis=1), _OTHER / moves)
        least = _VISIBLE * np.sum(np.abs(slopes * Y), axis=1)
        if part == _END:  # the state stays there: no species goes more than a unit away
            least = np.minimum(least, 1.0 / moves)
        return np.maximum(size, least)

    def _slopes(self, end, nodes, out, first, changes):
        """Add the slopes of the shares, and fill the values of the ramps in end."""
        rates, slopes = [out[0]], [out[1]]
        for j, (change, bend, *clamps) in changes.items():
            end.jumps[j] = jump = np.where(end.inside[j], _sums(change, 1, first), 0.0)
            rates.append(jump)
            slopes.append(np.add.reduceat(bend, first, axis=0))
            ramp = np.where(end.inside[j], end.slopes[j] / end.width[j], 0.0)
            out[1] = out[1] + (jump[:, None] * ramp).transpose(2, 0, 1)
            for clamp in clamps:
                out[3] += np.add.reduceat(clamp, first, axis=1)[:, None] * ramp
        if (on := np.flatnonzero(end.inside.any(axis=0))).size:
            moves = self._at_both(end, on, np.stack(rates)[..., on], np.stack(slopes)[:, on])
            if (look := self._goals(end, on, moves)).any():
                k, width = on[look], end.narrow[:, on[look]]
                self._goals(end, k, _kept(moves[..., look, :], slopes[0][k], self.time[nodes[k]]))
                end.narrow[:, k] = width  # what the species do not keep moves the solution off a smaller one

    def _at_both(self, end, k, rates, slopes):
        """Return the rates and their jumps at the state and on the thresholds of the ramps.

        Beside its threshold, a fast species can be at rest.
        """
        size = np.where(self.acts[..., None], end.slopes[..., k], 0.0) * self._unit(end.state[:, k])
        back = np.where(end.inside[:, k], end.place[:, k], 0.0)[:, None] * size / np.sum(size**2, axis=1, keepdims=True)
        change = np.einsum('mnij,jn->min', slopes, np.sum(back, axis=0) * self._unit(end.state[:, k]))
        return np.stack((rates, rates - np.where(np.isfinite(change), change, 0.0)), axis=3)

    def _goals(self, end, k, moves):
        """Fill the goals and the widths in end[k], and return where these goals are not stable.

        moves holds the rates and the jump of each ramp, both at the state and on the thresholds.
        """
        inside, slopes, ramps = end.inside[:, k], end.slopes[..., k], list(end.jumps)
        ones = np.repeat(np.eye(len(inside))[None], len(k), axis=0)
        speeds = _sums(np.einsum('isn,msnp->spnim', slopes, moves), 0)[0] * inside.T[..., None]
        pushes = np.repeat(-ones[None], 2, axis=0)
        pushes[..., ramps] = np.where(inside[ramps].T[:, None], speeds[..., 1:], pushes[..., ramps])
        # A jump that moves no threshold does not hold the solution. A small push tells if the solution passes or rests.
        idle = inside & ~np.any(pushes[1], axis=1).T
        small = np.where(speeds[1, ..., 0] != 0.0, 0.1 * np.abs(speeds[1, ..., 0]), 1.0)
        pushes += np.where(idle.T, small, 0.0)[..., None] * ones
        shares = np.stack([-_balance(push, np.concatenate((speed[..., :1], ones), axis=2))
                           for push, speed in zip(pushes, speeds)])
        fits = np.isfinite(shares).all(axis=(0, 2, 3))
        # Each push moves the state, and a narrow ramp turns the same motion into a larger change of its share.
        growth, modes = _modes(np.where(fits[:, None, None], pushes[1], -ones) / end.width[:, k].T[..., None])
        grows = growth.real > _SINGULAR * np.abs(growth)
        stable = ~np.any(grows[:, None] & (np.abs(modes) > _SHARED), axis=2).T
        goal = _hold(*(end.share[:, k] - shares[..., 0].transpose(0, 2, 1)), stable)
        end.goal[:, k] = np.where(inside & fits, goal, np.nan)
        ways = np.einsum('jsn,nji->isn', moves[1:, ..., 0], shares[0][:, ramps, 1:])
        narrow = 1.0 / np.max(np.abs(ways) / self._unit(end.state[:, k]), axis=1)
        end.narrow[:, k] = np.where(fits & ~idle, narrow, np.nan)
        return ~stable.all(axis=0)

    # The steps
    def longest(self, nodes):
        """Return the longest step of each node.

        A ramp takes long steps. They must not miss a short change of a comparison that no ramp of this node holds.
        """
        free = self.any[nodes] & (self.members @ self.on[:, nodes] < len(self.ir.compares))
        return np.where(free, self.dt / _PARTS, self.dt)

    def stage(self, nodes, step):
        """Return the sides at the second stage. A step without this stage is not accepted."""
        self.time[nodes] = step
        seen = self.seen[0]
        if seen.shape[1] == len(nodes):
            return seen
        sides = np.zeros((len(self.switches), self.on.shape[1]), dtype=bool)
        if seen.shape[1] == len(self.nodes):
            sides[:, self.nodes] = seen
        return sides[:, nodes]

    def look(self, nodes):
        """Keep the sides, the goals and the jumps at the start of the next step."""
        sides, end = self.seen
        self.above[:, nodes] = sides
        if end is not None:
            self._keep(nodes, end, slice(None))

    def _keep(self, nodes, end, k):
        """Keep the goals and the jumps of the nodes end[k], and the ways through their thresholds."""
        self.goal[:, nodes] = goal = end.goal[:, k]
        for j, jump in end.jumps.items():
            at = end.inside[j, k]
            self.held[j, nodes[at]] = _within(goal[j, at])
            self.jump[j][:, nodes[at]] = jump[:, k][:, at]
        self._turn(nodes, end, k)

    def _turn(self, nodes, end, k):
        """Fit the ways of the state through the thresholds to the end of a step: along the jump, if the ramp holds the
        solution. Else the solution takes the short way.
        """
        Y = end.state[:, k]
        for j in np.flatnonzero(self.on[:, nodes].any(axis=1)):
            slopes, jump = end.slopes[j][:, k], self.jump[j][:, nodes]
            along = self.held[j, nodes] & self._reaches(Y, jump, slopes, end.place[j, k])
            self.way[j][:, nodes] = np.where(along, jump, slopes * self.acts[j][:, None] * self._unit(Y) ** 2)

    def _reaches(self, Y, way, slopes, place):
        """Tell if this way leads to the threshold before a species changes by half that a comparison reads.

        If not, the state did not come this way: such a species can be far below its tolerance, or its own reactions are
        so fast that it does not keep what it gets. A threshold that reads one species leaves no other way.
        """
        change = place * way / np.sum(slopes * way, axis=0)
        free = ~self.read | (slopes != 0.0) & (np.count_nonzero(slopes, axis=0) == 1)
        return (free | (np.abs(change) <= 0.5 * np.abs(Y))).all(axis=0)

    def leaves(self, end, go, nodes):
        """True where a node has a ramp that does not hold the solution at the end of its step."""
        out = np.zeros(len(nodes), dtype=bool)
        if end is not None:
            out[go] = (self.on[:, nodes[go]] & ~((end.goal > 0.0) & (end.goal < 1.0))).any(axis=0)
        return out

    def ends(self, nodes, middle, seen, accept, more):
        """Look at the ends of the accepted steps. If the call goes on after them, count how often a step takes a node
        through a threshold: before and after its second stage.
        """
        sides, end = seen
        if end is not None:
            self._keep(nodes[accept], end, accept)
            self._follow(nodes[more], end.place[:, more], end.goal[:, more], end.narrow[:, more])
        first, second = self.above[:, nodes] != middle, middle != sides
        if not (first | second).any():
            return
        nodes, first, second = nodes[more], first[:, more], second[:, more]  # the other steps are rejected or the last
        self.above[:, nodes] = sides[:, more]
        self.count[:, nodes] += first.astype(int) + second
        self.turns[:, nodes] += first ^ second
        self.due = self.due or bool(self._ready(nodes).any())

    def _ready(self, nodes):
        # A ramp that the solution misses starts again. One that holds the solution does not.
        holds = self.on[:, nodes] & _within(self.goal[:, nodes])
        return (self.count[:, nodes] >= _PASSES) & ~holds & self.order.ramps(nodes)

    def _follow(self, nodes, place, goal, narrow):
        """Keep the solution at the middle of its ramp, and fit the ramp to the jump.

        A solution that lags behind a share that changes stays inside: its distance gives the smallest width.
        """
        width, held = self.width[:, nodes], self.on[:, nodes] & (goal > 0.0) & (goal < 1.0)
        reach = np.abs(place) / np.where(held, 2.0 * _NEAR * np.minimum(goal, 1.0 - goal), 1.0)
        fits = np.where(np.isfinite(narrow), np.maximum(narrow, np.minimum(reach, width)), width)
        moved = held & ((fits > _DRIFT * width) | (width > _DRIFT * fits))
        self.width[:, nodes] = np.where(moved, fits, width)
        moved |= held & (np.abs(goal - self.centre[:, nodes]) > _SHIFT)
        # The state stays on its ramp, also where the share has changed by more than its distance allows.
        share = goal + np.where(held, place, 0.0) / np.where(held, self.width[:, nodes], 1.0)
        shift = np.clip(share, 0.5 * goal, 0.5 + 0.5 * goal) - share
        self.centre[:, nodes] = np.where(moved, goal + shift, self.centre[:, nodes])
        # The solution rests beside the threshold: there the ramp ends, and the text decides.
        beside, edge = self.on[:, nodes] & np.isinf(goal), np.clip(goal, 0.0, 1.0)
        moved |= beside & (self.centre[:, nodes] != edge)
        self.centre[:, nodes] = np.where(beside, edge, self.centre[:, nodes])
        self.changed = nodes[moved.any(axis=0)]

    def _unit(self, Y):
        return self.atol + self.rtol * np.abs(Y)

    # The start and the end of ramps
    def start(self, C, Y, t, initial):
        """Start the ramps that are due. Return the nodes with a new ramp, and those that go back to the start of the
        call, because they stood on the threshold there. A node with too many ramps must leave its pass.
        """
        self.due, left = False, self.dt - t
        due = self._ready(slice(None)) & (left > 0.0)
        self.order.passed |= due.any(axis=0)  # already true if NumPy has made the first pass
        if self.near is None:
            z, slopes = self._arguments(initial, C, np.arange(len(left)))
            self.near = np.abs(z) <= np.sum(np.abs(slopes) * self._unit(initial), axis=1)
        home = due & self.near & ~self.on
        started, back = np.zeros((2, Y.shape[1]), dtype=bool)
        full = np.zeros(Y.shape[1], dtype=bool)
        while (nodes := np.flatnonzero(due.any(axis=0))).size:
            j = np.argmax(due[:, nodes], axis=0)
            full[nodes] = np.sum(self.on[:, nodes], axis=0) - self.on[j, nodes] >= _MOST
            j, nodes = j[~full[nodes]], nodes[~full[nodes]]
            at = home[j, nodes]
            begun = self._begin(C, j, nodes, np.where(at, initial[:, nodes], Y[:, nodes]),
                                np.where(at, self.dt, left[nodes]), at)
            started[nodes] |= begun
            back[nodes] |= begun & at
            refused = j[~begun & ~at], nodes[~begun & ~at]
            self.count[refused] = 0
            self.turns[refused] = np.where(self.any[refused[1]], _PASSES, self.turns[refused])
            due[j, nodes], home[j, nodes] = at & ~begun, False  # not from the start: then from here
            due &= ~full
        self.order.doubt |= full  # each ramp doubles the work
        return np.flatnonzero(started & ~full), np.flatnonzero(back & ~full)

    def _begin(self, C, j, nodes, Y, left, home):
        """Start a ramp at switch j[k] in nodes[k] if the rates jump at its threshold. Return where."""
        rows, at, unit, again = np.arange(len(nodes)), Y, self._unit(Y), self.on[j, nodes]
        for turn in range(5):  # go to the threshold, each species in proportion to its tolerance
            z, slopes = self._arguments(at, C, nodes)
            place = z if turn == 0 else place
            size = slopes[j, :, rows].T * self.acts[j].T * unit
            far = np.abs(z[j, rows]) > _TINY * np.abs(size).max(axis=0)
            if turn == 4 or not far.any():
                break
            at = at - np.where(far, z[j, rows] * size * unit / np.sum(size ** 2, axis=0), 0.0)
        valid = np.isfinite(z[j, rows]) & np.isfinite(size).all(axis=0) & size.any(axis=0)
        both, F = np.tile(nodes, 2), np.zeros((len(z), 2 * len(nodes)), dtype=int)
        F[np.tile(j, 2), np.arange(F.shape[1])] = np.repeat((-1, 1), len(nodes))
        self.jump[j, :, nodes] = self.way[j, :, nodes] = (size * unit).T
        for turn in range(1 + bool(self.others)):  # first at that place, then at the place along the jump
            if turn:
                along = self._places(Y, C, nodes, F[:, len(nodes):], place, slopes, 0.0)
                at = np.where(np.isfinite(along), along, at)
            valid &= ~self._second(j, nodes, slopes)
            (sides, *_), _, end = self._mix('rhs_jac', np.hstack((at, at)), C, both, F, np.hstack((place, place)))
            self.work.rhs_node_evals += 2 * len(nodes)
            self.work.jac_node_evals += 2 * len(nodes)
            jump = np.subtract(*np.hsplit(sides, 2)[::-1])
            back = np.sum(slopes[j, :, rows].T * jump, axis=0) < 0.0
            self.jump[j, :, nodes] = np.where(back, jump, size * unit).T
            back &= self._reaches(Y, jump, slopes[j, :, rows].T, place[j, rows])
            self.way[j, :, nodes] = np.where(back, jump, size * unit).T
        # Each side of the threshold has its own shares of the other ramps: those that hold, else the ends of the ramps.
        for i, change in end.jumps.items():
            goal = np.where(np.isfinite(end.goal[i]), np.clip(end.goal[i], 0.0, 1.0),
                            np.sum(end.slopes[i] * sides, axis=0) > 0.0)
            sides = sides + np.where(end.inside[i], change * (goal - end.share[i]), 0.0)
        sides = sides.reshape(len(at), 2, -1)
        jump, (below, above) = sides[:, 1] - sides[:, 0], np.sum(slopes[j, :, rows].T[:, None] * sides, axis=0)
        holds = (above < 0.0) & (below > 0.0)
        # A solution that passes the threshold only once can have its second stage on the other side in two steps.
        begun = valid & np.isfinite(jump).all(axis=0) & (holds | ~home & ~again & (self.turns[j, nodes] >= _PASSES))
        if not begun.any():
            return begun
        narrow = np.abs(above - below) / np.max(np.abs(jump) / unit, axis=0)
        moves = np.abs(size * jump / unit)
        direct = moves.any(axis=0)
        wide = np.abs(size)[np.argmax(np.where(direct, moves, np.abs(size)), axis=0), rows]
        # Long steps miss a narrow ramp. In a wide one, the solution lags behind a share that changes. So start between.
        # If the jump acts only through other species, the solution swings, and a wide ramp changes the time of a pass.
        narrow = np.minimum(narrow, wide)
        width = np.where(holds, np.where(home, narrow, np.sqrt(wide * narrow)), np.where(direct, wide, _SWING * wide))
        begun &= (~home | (np.abs(place[j, rows]) <= _HOME * narrow)) & (np.abs(jump) * left > unit).any(axis=0)
        new = j[begun], nodes[begun]
        self.on[new], self.held[new], self.count[new] = True, True, 0
        self.width[new] = width[begun]
        self.centre[new] = self.goal[new] = np.where(holds, below / (below - above), 0.5)[begun]
        self.any[nodes] |= begun
        self.active = True
        if (several := begun & (self.on[:, nodes].sum(axis=0) > 1)).any():
            self._share(at[:, several], C, nodes[several], place[:, several])
        rest = begun & home
        self._stay(nodes[rest], place[:, rest], self.rtol * np.sum(np.abs(slopes) * Y, axis=1)[:, rest])
        return begun

    def _stay(self, nodes, place, unit):
        """Let the solution stay where the call before this one has left it: a little beside the thresholds.

        A species below atol does not stay, because its rates can depend on its place.
        """
        held = self.on[:, nodes] & _within(self.goal[:, nodes]) & (np.abs(place) <= _NEAR * unit)
        here = self.goal[:, nodes] - place / np.where(held, self.width[:, nodes], 1.0)
        self.centre[:, nodes] = np.where(held, here, self.centre[:, nodes])

    def _share(self, Y, C, nodes, place):
        """Let several ramps of a node start with the shares that hold the solution together."""
        for _ in range(_MOVES):
            end = self._mix('rhs_jac', Y, C, nodes, held=place)[-1]
            self.work.rhs_node_evals += len(nodes)
            self.work.jac_node_evals += len(nodes)
            self.goal[:, nodes] = end.goal
            self._follow(nodes, place, end.goal, self.width[:, nodes])
            more = np.isin(nodes, self.changed)
            if not more.any():
                break
            Y, nodes, place = Y[:, more], nodes[more], place[:, more]

    def _second(self, j, nodes, slopes):
        """Tell where one motion passes the threshold of switch j[k] and that of a ramp of nodes[k]. Only one of them
        can hold the solution. If it is not the old one, the old ramp goes away.
        """
        place, way = slopes[j, :, np.arange(len(nodes))], self.jump[j, :, nodes]
        second = np.zeros(len(nodes), dtype=bool)
        for i in np.flatnonzero(self.on[:, nodes].any(axis=1)):
            old, back = slopes[i].T, self.jump[i, :, nodes]
            straight = np.sum(place * way, axis=1) * np.sum(old * back, axis=1)
            across = np.sum(place * back, axis=1) * np.sum(old * way, axis=1)
            same = np.abs(straight - across) < _SINGULAR * np.maximum(np.abs(straight), np.abs(across))
            same &= self.on[i, nodes] & (j != i)
            holds = (self.goal[i, nodes] > 0.0) & (self.goal[i, nodes] < 1.0)
            second |= same & holds
            self.on[i, nodes[same & ~holds]] = False
        return second

    def stop(self, nodes):
        """Take the ramps away."""
        self.on[:, nodes] = self.any[nodes] = False

    def settle(self, Y, C):
        """Leave a state next to the only threshold that holds it, where the solution is for the shorter time.

        From there, the first pass of the next call sees the threshold at once. From the other side, one long step can
        pass it twice, unseen. The state moves only along the jump: the reactions make this change.
        """
        if not self.active:
            return
        nodes = np.flatnonzero(self.on.sum(axis=0) == 1)
        here, goal = Y[:, nodes], self.goal[:, nodes]
        holds = self.on[:, nodes] & _within(goal) & (self.way[..., nodes] == self.jump[..., nodes]).all(axis=1)
        F = np.where(holds, np.where(goal > 0.5, -1, 1), 0)
        place = self._places(here, C, nodes, F, *self._arguments(here, C, nodes), _END)
        small = (np.abs(place - here) <= 0.01 * np.abs(here)).all(axis=0)  # else a fast species can pass its threshold
        Y[:, nodes] = np.where(small, place, here)

    def several(self, nodes):
        """True for the nodes that have passed one threshold several times in this pass."""
        return (self.count[:, nodes] >= _PASSES).any(axis=0)
