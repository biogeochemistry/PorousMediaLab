"""Generate scalar reaction kernels and hoist their state-independent inputs."""

import ast
from dataclasses import dataclass
from hashlib import sha256
import operator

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
        values = np.empty((len(self.frontier), size))
        guards = np.empty(values.shape, dtype=np.uint8)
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


def _hoist(graph, frontier, names):
    if not frontier:
        return None, {}
    lines, guards = ir._emit_nodes(graph, frontier, names)
    values = ''.join(f'v{i}, ' for i in frontier)
    selected = ''.join(f'{guards.get(i, True)}, ' for i in frontier)
    source = '\n'.join(['def hoist(Y, K):', *lines, f'    return ({values}), ({selected})'])
    scope = {'np': np}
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
            raise ir.UnsupportedReaction('unsupported_compiled_expression', f'dcdt[{species[row]!r}]',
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
        self.nodes = nodes
        self.variant = variant
        self.integer_nodes = integer_nodes
        self.slots = {index: row for row, index in enumerate(frontier)}
        self.guards = {i: f'((pg[{self.slots[i]}] & 1) != 0)' for i in frontier if i in hoist_guards}

    def ref(self, index):
        op, _, payload = self.nodes[index]
        if op == 'lit':
            return repr(float(ast.literal_eval(payload[1])))
        return f'v{index}' if self.variant[index] else f'p[{self.slots[index]}]'

    def expression(self, op, args, payload):
        if op == 'species':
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

    def checks(self, op, args):
        if op == 'where':
            condition, yes, no = args
            checks = self.not_nan((condition,))
            if yes in self.guards or no in self.guards:
                checks.append(f'_where({self.ref(condition)}, {self.guards.get(yes, True)}, '
                              f'{self.guards.get(no, True)})')
            if condition in self.guards:
                checks.append(self.guards[condition])
            return checks
        checks = [self.guards[arg] for arg in args if arg in self.guards]
        if op in _COMPARE:
            checks.extend(self.not_nan(args))
        return checks

    def not_nan(self, args):
        return [f'({self.ref(arg)} == {self.ref(arg)})'
                for arg in args if self.nodes[arg][0] not in ir._FINITE_LEAVES]

    def body(self, reachable):
        for index in reachable:
            if self.variant[index]:
                op, args, payload = self.nodes[index]
                expression = self.expression(op, args, payload)
                if op == 'ph':
                    yield f'    b{index} = {expression}'
                    expression = f'b{index}[0]'
                if index in self.integer_nodes:
                    # Integer zero has no sign, even after negation or multiplication.
                    expression = f'({expression}) + 0.0'
                yield f'    v{index} = {expression}'
                checks = self.checks(op, args)
                if checks:
                    guard = self.guards[index] = f'g{index}'
                    yield f'    {guard} = ' + ' & '.join(dict.fromkeys(checks))

    def root(self, index):
        ref = self.ref(index)
        return f'_guard({ref}, {self.guards[index]})' if index in self.guards else ref

    def kernel(self, roots, entries=(), ph_root=None):
        with_jacobian = entries is not None
        name = '_rhs_jac(y, p, pg, f, J)' if with_jacobian else '_rhs(y, p, pg, f)'
        jac_roots = [i for _, _, mask, partial in entries for i in (mask, partial)] if entries else []
        extra = () if ph_root is None else (ph_root,)
        reachable = ir._reachable(self.nodes, (*roots, *jac_roots, *extra))
        lines = [f'def {name}:', *self.body(reachable)]
        lines.extend(f'    f[{i}] = {self.root(root)}' for i, root in enumerate(roots))
        if with_jacobian:
            lines.extend(self.jacobian(entries))
        if ph_root is not None:
            lines.extend(_poison_lines(ph_root, with_jacobian))
        if len(lines) == 1:
            lines.append('    pass')
        return '\n'.join(lines)


    def jacobian(self, entries):
        yield '    J[:, :] = 0.0'
        for row, column, mask, partial in entries:
            yield f'    J[{row}, {column}] = _where({self.ref(mask)}, {self.root(partial)}, 0.0)'


def _poison_lines(ph_root, with_jacobian):
    lines = [f'    if np.isnan(v{ph_root}):', '        f[:] = np.nan']
    if with_jacobian:
        lines.append('        J[:, :] = np.nan')
    return lines


def lower(program, species=None):
    """Lower a NumPy reaction program without retaining it or importing Numba."""
    graph, names = program.ir, program.constant_names
    nodes, rhs = graph.nodes, graph.dcdt
    variant, entries = _variant_nodes(nodes), _jacobian_entries(graph)
    located = [*enumerate(rhs), *((row, i) for row, _, mask, partial in entries for i in (mask, partial))]
    if graph.ph_root is not None:
        located.append((0, graph.ph_root))
    roots = [root for _, root in located]
    reachable = ir._reachable(nodes, roots)
    # Large scalar integers inside a hoisted expression keep Python semantics.
    scalar_roots = [(row, root) for row, root in located if variant[root] or nodes[root][0] == 'lit']
    integer_nodes = _check_operations(
        nodes, variant, scalar_roots, range(len(rhs)) if species is None else species)
    frontier, bool_required = _frontier(nodes, variant, roots, reachable)
    hoist, guards = _hoist(graph, frontier, names)
    emitter = _Source(nodes, variant, frontier, guards, integer_nodes)
    source = _kernel_source(graph, emitter, entries)
    key = sha256(f'{_SCHEMA}\n{source}'.encode()).hexdigest()
    ph_params = _ph_params(graph)
    float_required = _float_requirements(nodes, variant, reachable, frontier, integer_nodes, ph_params)
    stage_plan = _sparse_topology(len(rhs), entries)
    return Lowering(key, source, frontier, hoist, names, nodes, float_required, bool_required, stage_plan)


def _ph_params(graph):
    if graph.ph_root is None:
        return ()
    _, args, topology = graph.nodes[graph.ph_root]
    return args[len(topology.components):]


def _kernel_source(graph, emitter, entries):
    ph_root = graph.ph_root
    source = (emitter.kernel(graph.dcdt, None, ph_root) + '\n\n'
              + emitter.kernel(graph.dcdt, entries, ph_root) + '\n')
    if ph_root is not None:
        source += '\n' + _implicit_ph.scalar_source(graph.nodes[ph_root][2]) + '\n'
    return source


def _sparse_topology(size, entries):
    return _ros3_sparse.symbolic(size, ((i, j) for i, j, _, _ in entries))
