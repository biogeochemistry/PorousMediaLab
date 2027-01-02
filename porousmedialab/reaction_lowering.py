"""Generate scalar reaction kernels and hoist their state-independent inputs."""

import ast
from dataclasses import dataclass
from hashlib import sha256
import operator
import re

import numpy as np

from porousmedialab import _implicit_ph, _ros3_sparse, reaction_ir as ir


_SCHEMA = '2'
_PREDICATES = ir._PREDICATES
_COMPARE = frozenset(ir._COMPARE.values())
_BITWISE = _PREDICATES - _COMPARE
_ARITHMETIC = frozenset(('add', 'sub', 'mul', 'div', 'pow', 'neg', 'pos'))
_NARROW_UFUNCS = frozenset(('exp', 'log', 'log10', 'sqrt', 'sin', 'cos', 'tan'))
_INTEGER_BOUNDS = {'add': operator.add, 'sub': operator.add, 'mul': operator.mul,
                   'where': max, 'neg': abs, 'pos': abs, 'abs': abs, 'relu': abs, 'sign': abs}
_OPS = {
    **ir._SOURCE,
    **dict.fromkeys(_implicit_ph.OPS),
    **{op: f'_flag({ir._SOURCE[op]})' for op in _COMPARE},
    'and': '_flag(({0} != 0.0) & ({1} != 0.0))',
    'or': '_flag(({0} != 0.0) | ({1} != 0.0))',
    'not': '_flag({0} == 0.0)',
    'where': '_where({0}, {1}, {2})',
    'relu': '{0} * _flag({0} > 0.0)',
    'sign': '_sign({0})',
    'pow': '_npow({0}, {1})',
}
_POW_LITERALS = {-1.0: '1.0 / {0}', 0.0: '1.0', 0.5: 'np.sqrt({0})',
                 1.0: '{0}', 2.0: '{0} * {0}'}
_EXACT_INT = 2 ** 53
_LOCAL = re.compile(r'\b[bfgv](\d+)\b')
_TARGET = re.compile(r'    [bfgv](\d+) = ')


def _integer_fits(value):
    if type(value) is int:
        return abs(value) <= _EXACT_INT
    return value.min(initial=0) >= -_EXACT_INT and value.max(initial=0) <= _EXACT_INT


@dataclass(frozen=True)
class Lowering:
    """Source and live parameter binder for a reaction topology."""

    key: str
    source: str
    frontier: tuple
    hoist: object
    constant_names: tuple
    nodes: tuple
    float_required: frozenset
    bool_required: frozenset
    stage_plan: _ros3_sparse.Symbolic | None = None
    crossings: bool = False
    curved: bool = False
    own_rates: str = ''
    switches: bool = False
    time_row: int | None = None

    def params(self, constants, size):
        """Pack all nodes' live values and guard flags in species-major order."""
        return self.pack(self.bind(constants, size), size)

    def bind(self, constants, size):
        """Gather the live values that the hoisted program reads, without evaluating it."""
        if self.hoist is None:
            return None
        indices = np.arange(size)
        return tuple(ir._constant_at(constants[key], indices, size) for key in self.constant_names)

    def pack(self, bound, size):
        """Evaluate the hoisted program on bound values from bind().

        Must depend only on ``bound``, ``size``, and immutable fields of this
        frozen Lowering so callers can memoize the packed arrays by bound value.
        """
        count = len(self.frontier)
        values = np.empty((count + 2 * (self.time_row is not None), size))
        guards = np.empty((count, size), dtype=np.uint8)
        if self.time_row is not None:
            values[count] = -np.inf
            values[count + 1] = np.inf
        if bound is None:
            return values, guards
        with np.errstate(all='ignore'):
            hoisted, selected = self.hoist(None, bound)
        for row, (index, value) in enumerate(zip(self.frontier, hoisted)):
            binding = self._eligible(index, value)
            values[row] = binding
            # Bit 0 carries the hoisted guard, bit 1 the exponent's rank.
            guards[row] = np.asarray(selected[row], dtype=np.uint8) | (2 if binding.ndim == 0 else 0)
        return values, guards

    def _eligible(self, index, value):
        array = np.asarray(value)
        if index in self.bool_required and array.dtype != np.bool_:
            detail = f'predicate requires a Boolean binding, got dtype {array.dtype}'
        elif array.dtype == np.float64 or (
                index not in self.float_required and _exact_binary64(value, array)):
            return array
        else:
            detail = f'cannot convert dtype {array.dtype} to binary64 without changing NumPy semantics'
        location = _binding_location(self.nodes, index)
        raise ir.UnsupportedReaction('unsupported_compiled_binding', location, detail)


def _exact_binary64(value, array):
    return array.dtype == np.bool_ or (
        (type(value) is int or array.dtype == np.int64) and _integer_fits(value))


def _binding_location(nodes, index):
    for ancestor in ir._reachable(nodes, (index,)):
        op, _, name = nodes[ancestor]
        if op == 'const':
            return f'constants[{name!r}]'
    return 'invariant reaction expression'


def _variant_nodes(nodes):
    variant = []
    for op, args, _ in nodes:
        variant.append(op == 'species' or any(variant[arg] for arg in args))
    return variant


def _jacobian_entries(graph):
    return [(row, column, *graph.nodes[index][1][:2])
            for (row, column), index in sorted(graph.jac.items())]


def _rate_jacobian_entries(graph):
    return [(row, column, *graph.nodes[index][1][:2])
            for (row, column), index in sorted(graph.rate_jac.items())]


def _frontier(nodes, variant, roots, reachable):
    operands, bitwise = set(), set()
    for index in reachable:
        if variant[index]:
            op, args, _ = nodes[index]
            operands.update(args)
            if op in _BITWISE:
                bitwise.update(args)
    frontier = tuple(i for i in sorted(operands.union(roots)) if not variant[i] and nodes[i][0] != 'lit')
    return frontier, frozenset(bitwise.intersection(frontier))


def _power(base, exponent):
    """Refuse whole exponents that are negative in some nodes only: the type of NumPy depends on the nodes in a call."""
    try:
        return base ** exponent
    except ValueError:
        if np.any(np.asarray(exponent) >= 0):
            raise ir.UnsupportedReaction('unsupported_compiled_binding', 'invariant reaction expression',
                                         'whole exponents that are negative in some nodes only') from None
        return ir._power(base, exponent)


def _hoist(graph, frontier, names):
    if not frontier:
        return None, {}
    lines, guards = ir._emit_nodes(graph, frontier, names)
    values = ''.join(f'v{i}, ' for i in frontier)
    selected = ''.join(f'{guards.get(i, True)}, ' for i in frontier)
    source = '\n'.join(['def hoist(Y, K):', *lines, f'    return ({values}), ({selected})'])
    scope = ir._KERNEL_SCOPE | {'_power': _power}
    exec(compile(source, '<pml-hoist>', 'exec'), scope)
    return scope['hoist'], guards


def _is_bool(op, args, predicates):
    if op in _PREDICATES:
        return True
    if op in ('where', 'abs', 'relu'):
        return all(arg in predicates for arg in (args[1:] if op == 'where' else args))
    return False


def _nonnegative_integer_literal(node):
    op, _, payload = node
    return op == 'lit' and payload[0] == 'int' and int(payload[1]) >= 0


def _bounded_predicate(index, predicates, bounds):
    return index in predicates and bounds.get(index) == 1


def _power_bound(base, exponent, node, predicate):
    if not predicate and not _nonnegative_integer_literal(node):
        return _EXACT_INT + 1
    if base > 1 and exponent > 53:
        return _EXACT_INT + 1
    return base ** exponent if not predicate else max(base, 1)


def _integer_literal_bound(payload):
    kind, value = payload
    return abs(int(value)) if kind == 'int' else None


def _integer_bound(nodes, index, bounds, variant, predicates):
    op, args, payload = nodes[index]
    if op in _PREDICATES:
        # Hoisted bitwise operations can inherit Python's scalar ~True == -2.
        return 1 + (op in _BITWISE and not variant[index])
    if op == 'lit':
        return _integer_literal_bound(payload)
    operands = args[1:] if op == 'where' else args
    if any(arg not in bounds for arg in operands):
        return None
    values = [bounds[arg] for arg in operands]
    if op == 'pow':
        exponent = args[1]
        return _power_bound(*values, nodes[exponent], _bounded_predicate(exponent, predicates, bounds))
    operation = _INTEGER_BOUNDS.get(op)
    return operation(*values) if operation is not None else None


def _unsupported_power(nodes, args, variant, predicates, bounds):
    base, exponent = args
    boolean_exponent = _bounded_predicate(exponent, predicates, bounds)
    # A binary64 array exponent promotes an integer literal base to binary64.
    float_array_power = (_nonnegative_integer_literal(nodes[base]) and variant[exponent]
                         and exponent not in bounds and exponent not in predicates)
    return base in predicates or (base in bounds and not (
        boolean_exponent or _nonnegative_integer_literal(nodes[exponent]) or float_array_power))


def _unsupported(nodes, index, variant, predicates, bounds):
    op, args, _ = nodes[index]
    if bounds.get(index, 0) > _EXACT_INT:
        return True
    if op == 'pow':
        return _unsupported_power(nodes, args, variant, predicates, bounds)
    if op in _ARITHMETIC | _NARROW_UFUNCS and all(arg in predicates for arg in args):
        return True
    return op not in _OPS and op not in ('species', 'clip', 'const', 'lit')


def _large_literals(nodes, indices):
    for index in indices:
        op, _, payload = nodes[index]
        if op == 'lit' and (_integer_literal_bound(payload) or 0) > _EXACT_INT:
            yield index


def _analyze_operations(nodes, variant, roots):
    predicates, bounds, bad = set(), {}, set(_large_literals(nodes, roots))
    for index in ir._reachable(nodes, roots):
        op, args, _ = nodes[index]
        if _is_bool(op, args, predicates):
            predicates.add(index)
        # A small hoisted integer, such as a negative literal, can make a
        # variant expression integer-valued too.
        bound = _integer_bound(nodes, index, bounds, variant, predicates)
        if bound is not None and (variant[index] or op == 'lit' or bound <= _EXACT_INT):
            bounds[index] = min(bound, _EXACT_INT + 1)
        if variant[index]:
            if _unsupported(nodes, index, variant, predicates, bounds):
                bad.add(index)
            bad.update(_large_literals(nodes, args))
    return bad, bounds


def _check_operations(nodes, variant, roots, species):
    unsupported, bounds = _analyze_operations(nodes, variant, [root for _, root in roots])
    if not unsupported:
        return bounds.keys()
    for row, root in roots:
        bad = unsupported.intersection(ir._reachable(nodes, (root,)))
        if bad:
            op = nodes[min(bad)][0]
            location = row if isinstance(row, str) else f'dcdt[{species[row]!r}]'
            raise ir.UnsupportedReaction('unsupported_compiled_expression', location,
                                         f'unsupported scalar operation {op!r}')


def _needs_float_binding(op, bounded_integer):
    # A predicate combined with an integer array can select an integer ufunc
    # (including overflow). A rate clamp also needs to distinguish integer
    # zero from a negative signed zero.
    if op == 'relu':
        return not bounded_integer
    return op in _ARITHMETIC | _NARROW_UFUNCS | {'abs'}


def _integer_binding_dependencies(nodes, frontier, integer_nodes):
    return {
        index: {index} for index in frontier
        if index not in integer_nodes or _literal_kind(nodes, index) != 'int'
    }


def _float_requirements(nodes, variant, reachable, frontier, integer_nodes, ph_params=()):
    maybe_integer = _integer_binding_dependencies(nodes, frontier, integer_nodes)
    required = set(ph_params).intersection(frontier)
    floating = set(ph_params)
    for index in reachable:
        op, args, _ = nodes[index]
        operands = args[1:] if op == 'where' else args
        required.update(_power_base_requirements(op, args, variant[index], maybe_integer))
        if _float_result(nodes, index, operands, variant[index], floating):
            floating.add(index)
        elif variant[index] and op not in _PREDICATES:
            dependencies = set().union(*(maybe_integer.get(arg, ()) for arg in operands))
            maybe_integer[index] = dependencies
            if _needs_float_binding(op, index in integer_nodes):
                required.update(dependencies)
    return frozenset(required)


def _power_base_requirements(op, args, variant, maybe_integer):
    return maybe_integer.get(args[0], ()) if op == 'pow' and variant else ()


def _literal_kind(nodes, index):
    op, args, payload = nodes[index]
    if op == 'neg':
        op, _, payload = nodes[args[0]]
    return payload[0] if op == 'lit' else None


def _float_result(nodes, index, operands, variant, floating):
    op, _, _ = nodes[index]
    if op in ('species', 'clip') or op in _implicit_ph.OPS:
        return True
    if _literal_kind(nodes, index) == 'float':
        return True
    return variant and op not in _PREDICATES and (
        op == 'div' or any(arg in floating for arg in operands))


class _Source:
    def __init__(self, nodes, variant, frontier, hoist_guards, integer_nodes):
        self.time_row = None
        self.nodes = nodes
        self.variant = variant
        self.integer_nodes = integer_nodes
        self.slots = {index: row for row, index in enumerate(frontier)}
        self._base_guards = {i: f'((pg[{self.slots[i]}] & 1) != 0)' for i in frontier if i in hoist_guards}
        self.guards = dict(self._base_guards)
        self._dedup = any(op == 'clip' and payload[0] == 0.0 for op, _, payload in nodes)

    def ref(self, index):
        op, _, payload = self.nodes[index]
        if op == 'lit':
            return repr(float(ast.literal_eval(payload[1])))
        return f'v{index}' if self.variant[index] else f'p[{self.slots[index]}]'

    def expression(self, op, args, payload):
        if op == 'species':
            if payload == self.time_row:
                return f'_clip(y[{payload}], p[{len(self.slots)}], p[{len(self.slots) + 1}])'
            return f'y[{payload}]'
        refs = [self.ref(arg) for arg in args]
        if op == 'clip':
            return f'_clip({refs[0]}, {float(payload[0])!r}, {float(payload[1])!r})'
        if op == 'pow':
            return self.power(args[1], refs)
        if op in _implicit_ph.OPS:
            return self.ph_expression(op, args, payload, refs)
        return _OPS[op].format(*refs)

    def ph_expression(self, op, args, payload, refs):
        if op == 'ph':
            n = len(payload.components)
            rows = ', '.join(refs[:n])
            params = ', '.join(refs[n:])
            return f'_ph_root(({rows},), ({params},))'
        root = f'b{args[0]}'
        if op == 'ph_alpha':
            component, state, _ = payload
            return f'{root}[3][{component}][{state}]'
        if op == 'ph_charge':
            return f'{root}[2][{payload}]'
        return f'{root}[1]'

    def power(self, exponent, refs):
        op, args, _ = self.nodes[exponent]
        if op == 'lit':
            return _POW_LITERALS.get(float(refs[1]), _OPS['pow']).format(*refs)
        if op == 'neg' and self.nodes[args[0]][0] == 'lit':
            value = -float(self.ref(args[0]))
            return _POW_LITERALS.get(value, _OPS['pow']).format(*refs)
        if exponent in self.slots:
            return f'_power({refs[0]}, {refs[1]}, (pg[{self.slots[exponent]}] & 2) != 0)'
        return _OPS['pow'].format(*refs)

    def _branch_guard(self, condition, yes, no):
        yes_g, no_g = self.guards.get(yes, True), self.guards.get(no, True)
        if yes_g is True and no_g is True:
            return None
        if self._dedup and yes_g == no_g:
            return yes_g
        return f'_where({self.ref(condition)}, {yes_g}, {no_g})'

    def checks(self, op, args):
        if op == 'where':
            condition, yes, no = args
            checks = self.not_nan((condition,))
            branch = self._branch_guard(condition, yes, no)
            if branch is not None:
                checks.append(branch)
            if condition in self.guards:
                checks.append(self.guards[condition])
            return checks
        checks = [self.guards[arg] for arg in args if arg in self.guards]
        if op in _COMPARE:
            checks.extend(self.not_nan(args))
        return checks

    def not_nan(self, args):
        return [f'({self.ref(arg)} == {self.ref(arg)})'
                for arg in args if not ir._is_finite(self.nodes, arg, dedup=self._dedup)]

    def _emit_guard(self, index, checks, guard_exprs):
        expr = ' & '.join(dict.fromkeys(checks))
        if guard_exprs is not None and expr in guard_exprs:
            self.guards[index] = guard_exprs[expr]
            return None
        guard = self.guards[index] = f'g{index}'
        if guard_exprs is not None:
            guard_exprs[expr] = guard_exprs[guard] = guard
        return f'    {guard} = {expr}'

    def _emit_step(self, index, lines):
        op, args, payload = self.nodes[index]
        expression = self.expression(op, args, payload)
        if op == 'ph':
            lines.append(f'    b{index} = {expression}')
            expression = f'b{index}[0]'
        if index in self.integer_nodes:
            # Integer zero has no sign, even after negation or multiplication.
            expression = f'({expression}) + 0.0'
        lines.append(f'    v{index} = {expression}')
        return op, args

    def _body_split(self, reachable):
        self.guards = dict(self._base_guards)
        guard_exprs = {} if self._dedup else None
        val_lines, guard_lines, checked, hoist_used = [], [], [], []
        target = guard_lines if self._dedup else val_lines
        for index in reachable:
            if not self.variant[index]:
                continue
            op, args = self._emit_step(index, val_lines)
            checks = self.checks(op, args)
            if checks:
                line = self._emit_guard(index, checks, guard_exprs)
                if line is not None:
                    target.append(line)
                if self._dedup:
                    checked.extend(ir._checked_operands(self.nodes, op, args))
                    hoist_used.extend(self._base_guards[a] for a in args if a in self._base_guards)
        return val_lines, guard_lines, list(dict.fromkeys(checked)), list(dict.fromkeys(hoist_used))

    def _guard_tests(self, guarded_f, guarded_j, checked, hoist_used):
        hoist = list(hoist_used)
        roots = [r for _, r in guarded_f]
        roots.extend(p for _, _, _, p in guarded_j)
        hoist.extend(self._base_guards[n] for n in roots if n in self._base_guards)
        return [f'({self.ref(a)} == {self.ref(a)})' for a in checked] + list(dict.fromkeys(hoist))

    def _lazy_guard_body(self, guarded_f, guarded_j, guard_lines):
        lines = ['    if not np.all(_ok):']
        lines.extend('    ' + gl for gl in guard_lines)
        for i, r in guarded_f:
            lines.append(f'        f[{i}] = _guard(f[{i}], {self.guards[r]})')
        for r, c, m, p in guarded_j:
            lines.append(
                f'        J[{r}, {c}] = _where({self.ref(m)}, _guard(J[{r}, {c}], {self.guards[p]}), 0.0)')
        return lines

    def _lazy_guard_lines(self, roots, entries, guard_lines, checked, hoist_used, extra=()):
        guarded_f = [(i, root) for i, root in enumerate(roots) if root in self.guards]
        guarded_j = [(r, c, m, p) for r, c, m, p in (entries or ()) if p in self.guards]
        guarded_extra = [(target, node) for target, node in extra if node in self.guards]
        if not (guarded_f or guarded_j or guarded_extra):
            return []
        tests = self._guard_tests(guarded_f + guarded_extra, guarded_j, checked, hoist_used)
        if not tests:
            return []
        lines = ['    _ok = True']
        for start in range(0, len(tests), 12):
            lines.append('    _ok = _ok & ' + ' & '.join(tests[start:start + 12]))
        lines.extend(self._lazy_guard_body(guarded_f, guarded_j, guard_lines))
        lines.extend(f'        {target} = _guard({target}, {self.guards[node]})'
                     for target, node in guarded_extra)
        return lines

    def root(self, index):
        ref = self.ref(index)
        return f'_guard({ref}, {self.guards[index]})' if index in self.guards else ref

    def _kernel_reachable(self, roots, entries, ph_root):
        jac_roots = [i for _, _, mask, partial in entries for i in (mask, partial)] if entries else []
        extra = () if ph_root is None else (ph_root,)
        return ir._reachable(self.nodes, (*roots, *jac_roots, *extra))

    def kernel(self, roots, entries=(), ph_root=None, crossings=()):
        with_jacobian = entries is not None
        name = '_rhs_jac(y, p, pg, f, J)' if with_jacobian else '_rhs(y, p, pg, f)'
        crossing_outputs = []
        if crossings:
            name = '_rhs_jac_crossings(y, p, pg, f, J, g, G, D)'
            for rate, (arg, gradient, feeds) in enumerate(crossings):
                crossing_outputs.append((f'g[{rate}]', arg))
                crossing_outputs.extend((f'G[{rate}, {col}]', node) for col, node in gradient)
                crossing_outputs.extend((f'D[{row}, {rate}]', node) for row, node in feeds)
        reachable = self._kernel_reachable((*roots, *(node for _, node in crossing_outputs)), entries, ph_root)
        val_lines, guard_lines, checked, hoist_used = self._body_split(reachable)
        lines = [f'def {name}:', *val_lines]
        value_of = self.ref if self._dedup else self.root
        lines.extend(f'    f[{i}] = {value_of(root)}' for i, root in enumerate(roots))
        if with_jacobian:
            lines.extend(self.jacobian(entries, value_of))
        if crossings:
            lines.extend(('    G[:, :] = 0.0', '    D[:, :] = 0.0'))
            lines.extend(f'    {target} = {value_of(node)}' for target, node in crossing_outputs)
        if self._dedup:
            lines.extend(self._lazy_guard_lines(roots, entries, guard_lines, checked, hoist_used, crossing_outputs))
        if ph_root is not None:
            lines.extend(_poison_lines(ph_root, with_jacobian))
        if len(lines) == 1:
            lines.append('    pass')
        return '\n'.join(lines)

    def jacobian(self, entries, value_of=None):
        value_of = self.root if value_of is None else value_of
        yield '    J[:, :] = 0.0'
        for row, column, mask, partial in entries:
            yield f'    J[{row}, {column}] = _where({self.ref(mask)}, {value_of(partial)}, 0.0)'

    def _guard_block_header(self, tests, guard_lines):
        lines = ['    _ok = True']
        for start in range(0, len(tests), 12):
            lines.append('    _ok = _ok & ' + ' & '.join(tests[start:start + 12]))
        lines.append('    if not np.all(_ok):')
        lines.extend('    ' + gl for gl in guard_lines)
        return lines

    def _guarded_dr_lines(self, rate_entries, guarded_dr):
        affected = {row for row, _, _, _ in guarded_dr}
        lines = [f'        dr[{row}] = 0.0' for row in sorted(affected)]
        for row, col, mask, partial in rate_entries:
            if row in affected:
                ref = self.ref(partial)
                val = f'_guard({ref}, {self.guards[partial]})' if partial in self.guards else ref
                lines.append(f'        dr[{row}] += _where({self.ref(mask)}, {val}, 0.0) * v[{col}]')
        return lines

    def _guarded_roots(self, roots):
        return [(i, root) for i, root in enumerate(roots) if root in self.guards]

    def _guard_prefix(self, guarded_roots, guarded_entries, guard_lines, checked, hoist_used):
        if not (guarded_roots or guarded_entries):
            return None
        tests = self._guard_tests(guarded_roots, guarded_entries, checked, hoist_used)
        return self._guard_block_header(tests, guard_lines) if tests else None

    def _lazy_rates_guard_lines(self, rate_roots, rate_entries, guard_lines, checked, hoist_used):
        guarded_r = self._guarded_roots(rate_roots)
        guarded_dr = [e for e in (rate_entries or ()) if e[3] in self.guards]
        lines = self._guard_prefix(guarded_r, guarded_dr, guard_lines, checked, hoist_used)
        if lines is None:
            return []
        lines.extend(f'        r[{i}] = _guard(r[{i}], {self.guards[r]})' for i, r in guarded_r)
        if guarded_dr:
            lines.extend(self._guarded_dr_lines(rate_entries, guarded_dr))
        return lines

    def _lazy_rhs_rates_guards(self, rhs_roots, rate_roots, guard_lines, checked, hoist_used):
        guarded_f = self._guarded_roots(rhs_roots)
        guarded_r = self._guarded_roots(rate_roots)
        lines = self._guard_prefix(guarded_f + guarded_r, (), guard_lines, checked, hoist_used)
        if lines is None:
            return []
        lines.extend(f'        f[{i}] = _guard(f[{i}], {self.guards[root]})' for i, root in guarded_f)
        lines.extend(f'        r[{i}] = _guard(r[{i}], {self.guards[root]})' for i, root in guarded_r)
        return lines

    def rhs_rates_kernel(self, rhs_roots, rate_roots, ph_root=None):
        extra = () if ph_root is None else (ph_root,)
        reachable = ir._reachable(self.nodes, (*rhs_roots, *rate_roots, *extra))
        val_lines, guard_lines, checked, hoist_used = self._body_split(reachable)
        lines = ['def _rhs_rates(y, p, pg, f, r):', *val_lines]
        value_of = self.ref if self._dedup else self.root
        lines.extend(f'    f[{i}] = {value_of(root)}' for i, root in enumerate(rhs_roots))
        lines.extend(f'    r[{i}] = {value_of(root)}' for i, root in enumerate(rate_roots))
        if self._dedup:
            lines.extend(self._lazy_rhs_rates_guards(rhs_roots, rate_roots, guard_lines, checked, hoist_used))
        if ph_root is not None:
            lines.extend([f'    if np.isnan(v{ph_root}):', '        f[:] = np.nan', '        r[:] = np.nan'])
        if len(lines) == 1:
            lines.append('    pass')
        return '\n'.join(lines)

    def own_rates_kernel(self, species, root, ph_root=None):
        """Emit the rate of one species at a value of its own, with and without its rate at zero, from the nodes that this rate reads."""
        reachable = ir._reachable(self.nodes, (root,))
        own = set()
        for index in reachable:
            op, args, payload = self.nodes[index]
            if op == 'species' and payload == species or not own.isdisjoint(args):
                own.add(index)
        val_lines, guard_lines, _, _ = self._body_split(reachable)
        lines = [*val_lines, *guard_lines, f'    f{root} = {self.root(root)}']
        if ph_root in reachable:
            lines.append(f'    f{root} = _guard(f{root}, v{ph_root} == v{ph_root})')
        lines = [line.replace(f'= y[{species}]', '= value') for line in lines]
        bare = [self._at_zero(line, own) for line in lines if int(_TARGET.match(line)[1]) in own]
        result = f'f{root}, {self._at_zero(f"f{root}", own)}'
        return '\n'.join([f'def _own_rates_{species}(y, p, pg, value):', *lines, *bare, f'    return {result}', '', '',
                          '@jit', f'def _own_rate_{species}(y, p, pg, value):', *lines, f'    return f{root}'])

    @staticmethod
    def _at_zero(line, own):
        line = _LOCAL.sub(lambda name: name[0] + '_0' if int(name[1]) in own else name[0], line)
        return re.sub(r'= value$', '= 0.0', line)

    def rates_jvp_kernel(self, rate_roots, rate_entries, ph_root=None):
        reachable = self._kernel_reachable(rate_roots, rate_entries, ph_root)
        val_lines, guard_lines, checked, hoist_used = self._body_split(reachable)
        lines = ['def _rates_jvp(y, v, p, pg, r, dr):', *val_lines]
        value_of = self.ref if self._dedup else self.root
        lines.extend(f'    r[{i}] = {value_of(root)}' for i, root in enumerate(rate_roots))
        lines.append('    dr[:] = 0.0')
        for row, col, mask, partial in rate_entries:
            lines.append(f'    dr[{row}] += _where({self.ref(mask)}, {value_of(partial)}, 0.0) * v[{col}]')
        if self._dedup:
            lines.extend(self._lazy_rates_guard_lines(rate_roots, rate_entries, guard_lines, checked, hoist_used))
        if ph_root is not None:
            lines.extend([f'    if np.isnan(v{ph_root}):', '        r[:] = np.nan', '        dr[:] = np.nan'])
        return '\n'.join(lines)


def _poison_lines(ph_root, with_jacobian):
    lines = [f'    if np.isnan(v{ph_root}):', '        f[:] = np.nan']
    if with_jacobian:
        lines.append('        J[:, :] = np.nan')
    return lines


def _located_roots(graph, entries, rate_entries):
    located = [*enumerate(graph.dcdt), *((row, i) for row, _, mask, partial in entries for i in (mask, partial))]
    if rate_entries is not None:
        located.extend((f'rates[{r}]', root) for r, root in enumerate(graph.rates))
        located.extend((f'rates[{r}]', i) for r, _, mask, partial in rate_entries for i in (mask, partial))
    if graph.ph_root is not None:
        located.append((0, graph.ph_root))
    for rate, (arg, gradient, feeds) in enumerate(graph.crossings):
        label = f'clamp[{rate}]'
        located.append((label, arg))
        located.extend((label, value) for _, value in (*gradient, *feeds))
    return located


def lower(program, species=None, *, include_rates=False, time_row=None):
    """Lower a NumPy reaction program without retaining it or importing Numba."""
    graph, names = program.ir, program.constant_names
    nodes, rhs = graph.nodes, graph.dcdt
    variant, entries = _variant_nodes(nodes), _jacobian_entries(graph)
    rate_entries = _rate_jacobian_entries(graph) if include_rates else None
    located = _located_roots(graph, entries, rate_entries)
    crossings = graph.crossings
    roots = [root for _, root in located]
    reachable = ir._reachable(nodes, roots)
    # Large scalar integers inside a hoisted expression keep Python semantics.
    scalar_roots = [(row, root) for row, root in located if variant[root] or nodes[root][0] == 'lit']
    integer_nodes = _check_operations(
        nodes, variant, scalar_roots, range(len(rhs)) if species is None else species)
    frontier, bool_required = _frontier(nodes, variant, roots, reachable)
    hoist, guards = _hoist(graph, frontier, names)
    emitter = _Source(nodes, variant, frontier, guards, integer_nodes)
    emitter.time_row = time_row
    source = _kernel_source(graph, emitter, entries, rate_entries=rate_entries)
    key = sha256(f'{_SCHEMA}\n{source}'.encode()).hexdigest()
    ph_params = _ph_params(graph)
    float_required = _float_requirements(nodes, variant, reachable, frontier, integer_nodes, ph_params)
    stage_plan = _sparse_topology(len(rhs), entries)
    return Lowering(key, source, frontier, hoist, names, nodes, float_required, bool_required, stage_plan,
                    bool(crossings), bool(crossings and graph.curved),
                    _own_rates_source(graph, emitter) if include_rates else '', bool(graph.switches), time_row)


def _ph_params(graph):
    if graph.ph_root is None:
        return ()
    _, args, topology = graph.nodes[graph.ph_root]
    return args[len(topology.components):]


def _kernel_source(graph, emitter, entries, *, rate_entries=None):
    ph_root = graph.ph_root
    if rate_entries is not None:
        parts = [
            emitter.rhs_rates_kernel(graph.dcdt, graph.rates, ph_root),
            emitter.kernel(graph.dcdt, entries, ph_root),
            emitter.rates_jvp_kernel(graph.rates, rate_entries, ph_root),
        ]
    else:
        parts = [
            emitter.kernel(graph.dcdt, None, ph_root),
            emitter.kernel(graph.dcdt, entries, ph_root),
        ]
        if graph.crossings:
            roots = [argument for argument, _, _ in graph.crossings]
            clamp_ph = ph_root if ph_root in ir._reachable(graph.nodes, roots) else None
            arguments = emitter.kernel(roots, None, clamp_ph)
            parts.append(arguments.replace('_rhs(', '_rhs_clamps(', 1))
    if graph.crossings:
        parts.extend((emitter.kernel(graph.dcdt, entries, ph_root, graph.crossings),
                      f'_CROSSINGS = {len(graph.crossings)}'))
        if rate_entries is not None:
            parts.append(f'_CROSSING_LISTS = {graph.crossing_lists!r}')
        if graph.curved and rate_entries is None:
            parts.append(f'_CURVED = {graph.curved}')
    source = '\n\n'.join(parts) + '\n'
    if ph_root is not None:
        source += '\n' + _implicit_ph.scalar_source(graph.nodes[ph_root][2]) + '\n'
    return source


def _own_rates_source(graph, emitter):
    """Kernels that evaluate the rate of a single species over the column, for the refill test of the monolithic solver."""
    kernels, calls = [], []
    for species, root in enumerate(graph.dcdt):
        op, _, payload = graph.nodes[root]
        if op == 'lit' and payload[1] in ('0', '0.0'):
            continue
        kernels.append('@jit\n' + emitter.own_rates_kernel(species, root, graph.ph_root))
        calls.append(f"""    if s == {species}:
        for n in range(len(wanted)):
            if wanted[n]:
                at_value[n], at_zero[n] = _own_rates_{species}(Y[n], P[n], PG[n], value[n])""")
    calls = '\n'.join(calls) or '    pass'
    one = calls.replace('at_value[n], at_zero[n] = _own_rates_', 'at_value[n] = _own_rate_')
    return '\n\n\n'.join(('', *kernels, f'@jit\ndef _own_rates(s, value, Y, P, PG, wanted, at_value, at_zero):\n{calls}\n',
                          f'@jit\ndef _own_rate(s, value, Y, P, PG, wanted, at_value):\n{one}\n'))


def _sparse_topology(size, entries):
    return _ros3_sparse.symbolic(size, ((i, j) for i, j, _, _ in entries))
