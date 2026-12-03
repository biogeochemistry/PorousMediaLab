"""Lower pointwise reaction expressions to NumPy kernels and exact Jacobians."""

import ast
import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from porousmedialab import desolver


_CLIP_MIN = desolver.CONCENTRATION_CLIP_MIN
_CLIP_MAX = desolver.CONCENTRATION_CLIP_MAX
_FUNCTIONS = frozenset(('exp', 'log', 'log10', 'sqrt', 'sin', 'cos', 'tan', 'abs', 'where'))
_BINARY = {
    ast.Add: 'add', ast.Sub: 'sub', ast.Mult: 'mul', ast.Div: 'div',
    ast.Pow: 'pow', ast.BitAnd: 'and', ast.BitOr: 'or',
}
_COMPARE = {
    ast.Gt: 'gt', ast.GtE: 'ge', ast.Lt: 'lt', ast.LtE: 'le', ast.Eq: 'eq', ast.NotEq: 'ne',
}
_UNARY = {ast.USub: 'neg', ast.UAdd: 'pos', ast.Invert: 'not'}
_PREDICATES = frozenset(_COMPARE.values()) | {'and', 'or', 'not'}
_SOURCE = {
    'add': '{0} + {1}', 'sub': '{0} - {1}', 'mul': '{0} * {1}', 'div': '{0} / {1}',
    'pow': '{0} ** {1}', 'neg': '-{0}', 'pos': '+{0}',
    'gt': '{0} > {1}', 'ge': '{0} >= {1}', 'lt': '{0} < {1}', 'le': '{0} <= {1}',
    'eq': '{0} == {1}', 'ne': '{0} != {1}', 'and': '{0} & {1}', 'or': '{0} | {1}',
    'not': '~{0}', 'where': 'np.where({0}, {1}, {2})', 'relu': '{0} * ({0} > 0)',
    'sign': 'np.sign({0})',
    **{name: f'np.{name}({{0}})' for name in sorted(_FUNCTIONS - {'where'})},
}


class UnsupportedReaction(ValueError):
    """Classify a reaction program or runtime binding for whole-call fallback."""

    def __init__(self, reason, location, detail=''):
        self.reason = reason
        self.location = location
        self.detail = detail
        super().__init__(f'{reason} at {location}' + (f': {detail}' if detail else ''))


@dataclass(frozen=True)
class ReactionIR:
    """Topologically ordered nodes and the rate, RHS and sparse Jacobian outputs."""

    nodes: tuple
    rates: tuple
    dcdt: tuple
    jac: MappingProxyType


class _Graph:
    def __init__(self):
        self.nodes = []
        self._ids = {}

    def add(self, op, *args, payload=None):
        key = (op, args, payload)
        index = self._ids.get(key)
        if index is None:
            index = self._ids[key] = len(self.nodes)
            self.nodes.append(key)
        return index

    def lit(self, value):
        return self.add('lit', payload=(type(value).__name__, repr(value)))

    def literal(self, index):
        op, _, payload = self.nodes[index]
        return ast.literal_eval(payload[1]) if op == 'lit' else None


class _Lower(ast.NodeVisitor):
    def __init__(self, graph, bindings, assigned, location, expression):
        self.graph = graph
        self.bindings = bindings
        self.assigned = assigned
        self.location = location
        self.expression = expression

    def fail(self, detail):
        raise UnsupportedReaction('unsupported_expression', self.location,
                                  f'{self.expression!r}: {detail}')

    def visit_Constant(self, node):
        value = node.value
        if type(value) not in (int, float) or (type(value) is float and not math.isfinite(value)):
            self.fail('expected a finite integer or float')
        return self.graph.lit(value)

    def visit_Name(self, node):
        if node.id not in self.bindings:
            self.fail(f'unbound name {node.id!r}')
        return self.bindings[node.id]

    def _operator(self, op, *operands):
        if op is None:
            self.fail('unsupported operator')
        args = tuple(self.visit(arg) for arg in operands)
        if op in ('and', 'or', 'not') and any(
                self.graph.nodes[arg][0] not in _PREDICATES for arg in args):
            self.fail('bitwise operators require comparison operands')
        return self.graph.add(op, *args)

    def visit_BinOp(self, node):
        return self._operator(_BINARY.get(type(node.op)), node.left, node.right)

    def visit_UnaryOp(self, node):
        return self._operator(_UNARY.get(type(node.op)), node.operand)

    def visit_Compare(self, node):
        if len(node.ops) != 1:
            self.fail('chained comparison')
        return self._operator(_COMPARE.get(type(node.ops[0])), node.left, node.comparators[0])

    def _call_name(self, func):
        if isinstance(func, ast.Name) and func.id not in self.assigned:
            return func.id
        if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                and func.value.id == 'np' and 'np' not in self.assigned):
            return 'abs' if func.attr == 'absolute' else func.attr
        self.fail('unsupported or shadowed function')

    def visit_Call(self, node):
        name = self._call_name(node.func)
        arity = 3 if name == 'where' else 1
        if name not in _FUNCTIONS or node.keywords or len(node.args) != arity:
            self.fail(f'unsupported call to {name!r}')
        return self.graph.add(name, *(self.visit(arg) for arg in node.args))

    def generic_visit(self, node):
        self.fail(f'unsupported syntax {type(node).__name__}')


def _lower(graph, bindings, assigned, section, name, expression):
    expression = str(expression).strip()
    lower = _Lower(graph, bindings, assigned, f'{section}[{name!r}]', expression)
    try:
        tree = ast.parse(expression, mode='eval')
    except SyntaxError as exc:
        lower.fail(exc.msg)
    return lower.visit(tree.body)


class _Tangents:
    """Forward-mode derivatives, with absent directions represented structurally."""

    def __init__(self, graph):
        self.graph = graph
        self.add = graph.add
        self.zero, self.one = graph.lit(0.0), graph.lit(1.0)

    def _multiply(self, a, b):
        if a == self.one:
            return b
        if b == self.one:
            return a
        return self.add('mul', a, b)

    def _scale(self, directions, factor):
        return {j: self._multiply(factor, d) for j, d in directions.items()}

    def _combine(self, left, right, op):
        result = dict(left)
        for j, d in right.items():
            if j in result:
                result[j] = self.add(op, result[j], d)
            else:
                result[j] = self.add('neg', d) if op == 'sub' else d
        return result

    def _quotient(self, args, left, right, value):
        numerator = self._combine(left, self._scale(right, value), 'sub')
        return {j: self.add('div', d, args[1]) for j, d in numerator.items()}

    def _base_power(self, base, exponent, directions):
        literal = self.graph.literal(exponent)
        if not directions or literal == 0:
            return {}
        if literal == 1:
            return directions
        if literal is not None:
            power = base if literal == 2 else self.add(
                'pow', base, self.graph.lit(literal - 1))
            return self._scale(directions, self._multiply(exponent, power))
        minus_one = self.add('sub', exponent, self.one)
        factor = self._multiply(exponent, self.add('pow', base, minus_one))
        zero = self.add('eq', exponent, self.zero)
        one = self.add('eq', exponent, self.one)
        return {
            j: self.add('where', zero, self.zero,
                        self.add('where', one, d, self._multiply(factor, d)))
            for j, d in directions.items()
        }

    def _power(self, args, left, right, value):
        base, exponent = args
        result = self._base_power(base, exponent, left)
        if right:
            factor = self._multiply(value, self.add('log', base))
            result = self._combine(result, self._scale(right, factor), 'add')
        return result

    def _binary(self, op, args, left, right, value):
        if op in ('add', 'sub'):
            return self._combine(left, right, op)
        if op == 'mul':
            return self._combine(self._scale(left, args[1]), self._scale(right, args[0]), 'add')
        if op == 'div':
            return self._quotient(args, left, right, value)
        return self._power(args, left, right, value)

    def _unary(self, op, arg, directions, value):
        add, lit = self.add, self.graph.lit
        if op == 'pos':
            return directions
        if op == 'neg':
            return {j: add('neg', d) for j, d in directions.items()}
        if op == 'relu':
            positive = add('gt', arg, self.zero)
            return {j: add('where', positive, d, self.zero) for j, d in directions.items()}
        if op in ('log', 'log10', 'sqrt'):
            denominator = {
                'log': lambda: arg,
                'log10': lambda: add('mul', arg, lit(math.log(10.0))),
                'sqrt': lambda: add('mul', lit(2.0), value),
            }[op]()
            return {j: add('div', d, denominator) for j, d in directions.items()}
        factor = {
            'exp': lambda: value,
            'sin': lambda: add('cos', arg),
            'cos': lambda: add('neg', add('sin', arg)),
            'tan': lambda: add('add', self.one, add('pow', value, lit(2))),
            'abs': lambda: add('sign', arg),
        }[op]()
        return self._scale(directions, factor)

    def _where(self, condition, left, right):
        return {
            j: self.add('where', condition, left.get(j, self.zero), right.get(j, self.zero))
            for j in sorted(left.keys() | right.keys())
        }

    def _derive(self, index, op, args, previous):
        if op in _PREDICATES or not args:
            return {}
        if op == 'where':
            condition, yes, no = args
            return self._where(condition, previous[yes], previous[no])
        directions = [previous[arg] for arg in args]
        if not any(directions):
            return {}
        if len(args) == 1:
            return self._unary(op, args[0], directions[0], index)
        return self._binary(op, args, *directions, index)

    def jacobian(self, seeds, outputs):
        previous = []
        masks = {}
        for index, (op, args, payload) in enumerate(tuple(self.graph.nodes)):
            if index in seeds:
                j = seeds[index]
                previous.append({j: self.one})
                raw, = args
                lo, hi = payload
                masks[j] = self.add('and', self.add('ge', raw, self.graph.lit(lo)),
                                    self.add('le', raw, self.graph.lit(hi)))
            else:
                previous.append(self._derive(index, op, args, previous))
        # Clip tangents factor out by column. Selecting zero after differentiation
        # also masks an undefined tangent of a species held outside its bounds.
        return {
            (i, j): self.add('where', masks[j], derivative, self.zero)
            for i, index in enumerate(outputs)
            for j, derivative in sorted(previous[index].items())
        }


def _binding_error(name, detail):
    return UnsupportedReaction('unsupported_constant', f'constants[{name!r}]', detail)


def _validate_constant(name, value, size):
    if isinstance(value, np.ndarray):
        if value.shape not in ((), (1,), (size,)) or value.dtype.kind not in 'iuf':
            raise _binding_error(name, f'shape {value.shape}, dtype {value.dtype}')
        finite = np.isfinite(value).all()
    elif type(value) in (int, float) or isinstance(value, (np.integer, np.floating)):
        finite = type(value) is int or np.isfinite(value)
        if isinstance(value, np.timedelta64):
            raise _binding_error(name, 'expected a real number')
    else:
        raise _binding_error(name, f'unsupported value type {type(value).__name__}')
    if not finite:
        raise _binding_error(name, 'expected a finite value')


def _constant_at(value, nodes, size):
    if isinstance(value, np.ndarray) and value.shape == (size,) and size != 1:
        return value[nodes]
    return desolver._legacy_numpy_scalar(value)


def _reachable(nodes, roots):
    needed, pending = set(), list(roots)
    while pending:
        index = pending.pop()
        if index not in needed:
            needed.add(index)
            pending.extend(nodes[index][1])
    return sorted(needed)


def _emit_node(op, args, payload, constant_slots):
    if op == 'lit':
        return payload[1]
    if op == 'const':
        return f'K[{constant_slots[payload]}]'
    if op == 'species':
        return f'Y[{payload}]'
    if op == 'clip':
        return f'np.clip(v{args[0]}, {payload[0]!r}, {payload[1]!r})'
    return _SOURCE[op].format(*(f'v{arg}' for arg in args))


_FINITE_LEAVES = frozenset(('species', 'clip', 'const', 'lit')) | _PREDICATES


def _operand_checks(nodes, args):
    return [f'(type(v{arg}) is int or ~np.isnan(v{arg}))'
            for arg in args if nodes[arg][0] not in _FINITE_LEAVES]


def _selected_checks(nodes, op, args, guards):
    if op == 'where':
        condition, yes, no = args
        checks = _operand_checks(nodes, (condition,))
        if yes in guards or no in guards:
            checks.append(f'np.where(v{condition}, {guards.get(yes, True)}, {guards.get(no, True)})')
        if condition in guards:
            checks.append(guards[condition])
        return checks
    checks = [guards[arg] for arg in args if arg in guards]
    if op in _COMPARE.values():
        checks.extend(_operand_checks(nodes, args))
    return checks


def _emit_nodes(ir, roots, keys):
    slots = {key: i for i, key in enumerate(keys)}
    lines, guards, array_ops = [], {}, set()
    for index in _reachable(ir.nodes, roots):
        op, args, payload = ir.nodes[index]
        expression = _emit_node(op, args, payload, slots)
        if op in ('species', 'clip', 'where') or any(arg in array_ops for arg in args):
            array_ops.add(index)
        _emit_assignment(lines, index, op, expression, index in array_ops)
        checks = _selected_checks(ir.nodes, op, args, guards)
        if checks:
            guards[index] = f'g{index}'
            lines.append(f'    g{index} = ' + ' & '.join(dict.fromkeys(checks)))
    return lines, guards


def _emit_assignment(lines, index, op, expression, is_array):
    target = f'v{index}'
    if not is_array and op in ('div', 'pow'):
        # Keep the ordinary scalar operation, but let inactive branches mask
        # scalar domain faults just as they mask vectorized domain faults.
        lines.extend((
            '    try:',
            f'        {target} = {expression}',
            '    except ArithmeticError:',
            f'        {target} = np.nan',
        ))
        if op == 'pow':
            lines.extend((
                f'    if isinstance({target}, complex):',
                f'        {target} = np.nan',
            ))
    else:
        lines.append(f'    {target} = {expression}')


def _emit_kernel(ir, name, keys, roots, tail):
    body, guards = _emit_nodes(ir, roots, keys)
    for index in sorted(guards.keys() & set(roots)):
        body.append(f'    v{index} = np.where({guards[index]}, v{index}, np.nan)')
    return '\n'.join([f'def {name}(Y, K):', *body, *tail])


def _jacobian_storage(ir):
    partials, masks, lines = [], {}, []
    for (i, j), index in ir.jac.items():
        # The forward pass ends each entry with the clip test for its column.
        _, (condition, partial, _), _ = ir.nodes[index]
        partials.append(partial)
        masks[j] = condition
        lines.append(f'    J[:, {i}, {j}] = v{partial}')
    if masks:
        lines.append('    outside = np.zeros(Y.T.shape, dtype=bool)')
        for j, condition in sorted(masks.items()):
            lines.append(f'    outside[:, {j}] = ~v{condition}')
        lines.append('    np.copyto(J, 0.0, where=outside[:, None, :])')
    return (*partials, *masks.values()), lines


def _compile_kernels(ir, keys):
    rhs = ir.dcdt
    size = len(rhs)
    rhs_tail = [f'    F = np.empty(({size}, Y.shape[1]))']
    rhs_tail.extend(f'    F[{i}] = v{index}' for i, index in enumerate(rhs))
    jac_tail = [f'    J = np.zeros((Y.shape[1], {size}, {size}))']
    jac_roots, storage = _jacobian_storage(ir)
    jac_tail.extend(storage)
    rate_items = ', '.join(f'np.broadcast_to(v{i}, (Y.shape[1],))' for i in ir.rates)
    source = '\n\n'.join((
        _emit_kernel(ir, 'rhs', keys, rhs, [*rhs_tail, '    return F']),
        _emit_kernel(ir, 'rhs_jac', keys, (*rhs, *jac_roots),
                     [*rhs_tail, *jac_tail, '    return F, J']),
        _emit_kernel(ir, 'rates', keys, ir.rates, [f'    return [{rate_items}]']),
    ))
    scope = {'np': np}
    exec(compile(source, '<pml-reactions>', 'exec'), scope)
    return source, scope['rhs'], scope['rhs_jac'], scope['rates']


@dataclass(frozen=True)
class ReactionProgram:
    """Stateless NumPy implementation of the reaction kernel protocol."""

    ir: ReactionIR
    constant_names: tuple
    size: int
    source: str
    _rhs: object
    _rhs_jac: object
    _rates: object

    def __deepcopy__(self, memo):
        return self

    def _evaluate(self, kernel, Y, C, nodes):
        bound = tuple(_constant_at(C[key], nodes, self.size) for key in self.constant_names)
        with np.errstate(all='ignore'):
            return kernel(Y, bound)

    def rhs(self, Y, C, nodes):
        return self._evaluate(self._rhs, Y, C, nodes)

    def rhs_jac(self, Y, C, nodes):
        return self._evaluate(self._rhs_jac, Y, C, nodes)

    def rates(self, Y, C, nodes):
        return self._evaluate(self._rates, Y, C, nodes)


def validate_constants(constants, size):
    for name in sorted(constants):
        _validate_constant(name, constants[name], size)


def _ordered_functions(functions):
    try:
        return desolver._ordered_functions(functions, _deterministic=True)
    except SyntaxError:
        # Locate the invalid definition without changing the existing cycle error.
        for name, expression in functions.items():
            try:
                ast.parse(str(expression).strip(), mode='eval')
            except SyntaxError as exc:
                raise UnsupportedReaction('unsupported_expression', f'functions[{name!r}]',
                                          f'{expression!r}: {exc.msg}') from exc
        raise


def _build_ir(species, functions, keys, rates, dcdt, non_negative_rates, allow_negative):
    graph = _Graph()
    bindings, seeds = {}, {}
    assigned = set(species) | set(keys) | functions.keys() | rates.keys()
    for i, name in enumerate(species):
        raw = graph.add('species', payload=i)
        lo = -_CLIP_MAX if name in allow_negative else _CLIP_MIN
        index = graph.add('clip', raw, payload=(lo, _CLIP_MAX))
        bindings[name] = index
        seeds[index] = i
    for name in keys:
        bindings[name] = graph.add('const', payload=name)
    for name, expr in _ordered_functions(functions):
        bindings[name] = _lower(graph, bindings, assigned, 'functions', name, expr)
    rate_ids = []
    for name, expr in rates.items():
        value = _lower(graph, bindings, assigned, 'rates', name, expr)
        bindings[name] = graph.add('relu', value) if non_negative_rates else value
        rate_ids.append(bindings[name])
    outputs = tuple(_lower(graph, bindings, assigned, 'dcdt', name, dcdt[name]) for name in species)
    jacobian = _Tangents(graph).jacobian(seeds, outputs)
    return ReactionIR(tuple(graph.nodes), tuple(rate_ids), outputs, MappingProxyType(jacobian))


def compile_reactions(species, functions, constants, rates, dcdt, *, N,
                      non_negative_rates=True, allow_negative=()):
    """Compile the model structure. Constant values are checked at integration time."""
    desolver._validate_dcdt_species(species, dcdt)
    keys = tuple(sorted(constants))
    ir = _build_ir(species, functions, keys, rates, dcdt, non_negative_rates, allow_negative)
    return ReactionProgram(ir, keys, N, *_compile_kernels(ir, keys))
