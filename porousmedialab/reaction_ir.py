"""Lower pointwise reaction expressions to NumPy kernels and exact Jacobians."""

import ast
import math
from dataclasses import dataclass, field, replace
from functools import cache
from types import MappingProxyType

import numpy as np

from porousmedialab import _argument_floor, _implicit_ph, _sum_forms, _switches, desolver


_EMPTY_MAPPING = MappingProxyType({})


def _empty_mapping():
    return _EMPTY_MAPPING


_CLIP_MIN = desolver.CONCENTRATION_CLIP_MIN
_CLIP_MAX = desolver.CONCENTRATION_CLIP_MAX
# Private switch for A/B checks and tests. False restores the 4.28.0 relu tangent.
_RELU_KINK_RULE = True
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
_CROSSING_CONTROL = True  # Private comparison switch for crossing control.
_POWER_END = 2  # A clamp with a power from 1 to below this is watched.
_ALWAYS_NONNEG = _PREDICATES | frozenset(('exp', 'abs', 'relu', 'sqrt', 'ph_alpha'))
_PRESERVE_NONNEG = frozenset(('add', 'mul', 'div', 'pos'))
_SOURCE = {
    'add': '{0} + {1}', 'sub': '{0} - {1}', 'mul': '{0} * {1}', 'div': '{0} / {1}',
    'pow': '_power({0}, {1})', 'neg': '-{0}', 'pos': '+{0}',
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
    ph_root: int | None = None
    rate_jac: MappingProxyType = field(default_factory=_empty_mapping)
    crossings: tuple = ()
    curved: tuple = ()  # rows of crossings whose argument is not linear in the state
    # Half-open ranges in crossings, checked independently by the monolithic solver.
    crossing_lists: tuple = ()
    switches: tuple = ()  # comparisons that can hold a species at their threshold, see _switches
    forced: MappingProxyType = field(default_factory=_empty_mapping)  # text for the value of a comparison in a ramp
    others: tuple = ()  # the species that comparisons read, if a switch has other comparisons beside it
    compares: tuple = ()  # the comparisons in the rates, if the model has switches
    smooth: tuple = ()  # those whose sides cannot jump


@dataclass(frozen=True)
class _NewClamp:
    origin: int
    rest: int
    arm_sign: int
    sign: int
    exponent: int | None
    named: bool
    inner_path: tuple
    outer_path: tuple = ()
    inside: tuple = ()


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
    def __init__(self, graph, bindings, assigned, location, expression, origins=None):
        self.graph = graph
        self.bindings = bindings
        self.assigned = assigned
        self.location = location
        self.expression = expression
        self.origins = {} if origins is None else origins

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
            name = self.origins.get(node.id, node.id)
            self.fail(f'unbound name {name!r}')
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


def _lower(graph, bindings, assigned, section, name, expression, *, display=None, origins=None):
    expression = str(expression).strip()
    shown = expression if display is None else str(display).strip()
    lower = _Lower(graph, bindings, assigned, f'{section}[{name!r}]', shown, origins)
    try:
        tree = ast.parse(expression, mode='eval')
    except SyntaxError as exc:
        lower.fail(exc.msg)
    return lower.visit(tree.body)


_SAFE_MASK_CONSUMERS = frozenset((
    'add', 'sub', 'mul', 'neg', 'pos', 'abs', 'sin', 'cos', 'relu', 'where',
)) | _PREDICATES


def _safe_pow_exponent(nodes, index):
    op, _, payload = nodes[index]
    return op == 'lit' and ast.literal_eval(payload[1]) in (0, 1)


def _unsafe_mask_nodes(nodes):
    # Only bounded-derivative consumers may receive an early-masked kind=2
    # quotient; all other ops (including div, exp, log, sqrt, pow not in {0, 1})
    # mark their operands unsafe so kind=1 stays unmasked until merge.
    unsafe = set()
    for index in range(len(nodes) - 1, -1, -1):
        op, args, _ = nodes[index]
        safe = op in _SAFE_MASK_CONSUMERS or (op == 'pow' and _safe_pow_exponent(nodes, args[1]))
        if index in unsafe or not safe:
            unsafe.update(args)
    return unsafe


def _merge_kind(lkind, rkind):
    if lkind == rkind:
        return lkind
    return 0 if (lkind == 0 or rkind == 0) else 2


class _Tangents:
    """Forward-mode derivatives, with absent directions represented structurally."""

    def __init__(self, graph, closed=()):
        self.graph, self.closed = graph, closed
        self.add = graph.add
        self.zero, self.one = graph.lit(0.0), graph.lit(1.0)
        self._zero_raw = {}
        self._zero_eq = {}
        self._masks = {}
        self._bool = {}
        self._unsafe_mask = set()
        self._state = []
        self._nonneg_memo = {}
        self._sums = _sum_forms.SumForms(graph, _reachable, self._is_bool)

    def _depends_on_state(self, index):
        nodes, state = self.graph.nodes, self._state
        for i in range(len(state), index + 1):
            op, args, _ = nodes[i]
            state.append(op == 'species' or any(state[a] for a in args))
        return state[index]

    def _same(self, a, b):
        # Equal up to the floor of species leaves (comparisons read 1e-75 aliases).
        # Long sums can exceed Python's recursion limit. Visit shared subtrees once.
        nodes = self.graph.nodes
        pending, seen = [(a, b)], set()
        while pending:
            a, b = pair = pending.pop()
            if a == b or pair in seen:
                continue
            seen.add(pair)
            (oa, aa, pa), (ob, ab, pb) = nodes[a], nodes[b]
            if oa != ob or len(aa) != len(ab):
                return False
            if oa == 'clip':
                if aa != ab:
                    return False
            elif pa == pb:
                pending.extend(zip(aa, ab))
            else:
                return False
        return True

    def _clamp_idiom(self, condition, value):
        # Match strict where(a - b > 0, a - b, 0), where(p > q, p - q, 0), and
        # where(q < p, p - q, 0) when at most one side of the difference depends
        # on state (avoids >=/<= kink activation and state-vs-state floor mismatch).
        nodes = self.graph.nodes
        vop, vargs, _ = nodes[value]
        if vop != 'sub' or (self._depends_on_state(vargs[0]) and self._depends_on_state(vargs[1])):
            return False
        op, args, _ = nodes[condition]
        if op == 'gt':
            p, q = args
        elif op == 'lt':
            q, p = args
        else:
            return False
        if self.graph.literal(q) == 0 and self._same(value, p):
            return True
        return self._same(vargs[0], p) and self._same(vargs[1], q)

    def _nonneg_where(self, condition, yes, no):
        return self._nonneg(no) and (self._nonneg(yes) or self._clamp_idiom(condition, yes))

    def _nonneg_node(self, index):
        op, args, payload = self.graph.nodes[index]
        if op == 'clip':
            return payload[0] >= 0.0
        if op == 'lit':
            return ast.literal_eval(payload[1]) >= 0
        if op == 'neg':
            return False
        if op in _ALWAYS_NONNEG or not self._depends_on_state(index):
            return True
        if op in _PRESERVE_NONNEG:
            return all(map(self._nonneg, args))
        if op == 'pow':
            return self._nonneg(args[0])
        if op == 'where':
            return self._nonneg_where(*args)
        return False

    def _nonneg(self, index):
        """Return True if node ``index`` is provably >= 0 on the solver domain.

        Constants and state-independent subexpressions are assumed nonnegative
        (needed for rate constants and half-saturation constants). A clamped
        rate that places a negative constant in such a position keeps the
        4.28.0 tangent, except in the cases of ``_sign_at_zero``.
        """
        result = self._nonneg_memo.get(index)
        if result is None:
            result = self._nonneg_memo[index] = self._nonneg_node(index)
        return result

    def _is_bool(self, index):
        cached = self._bool.get(index)
        if cached is not None:
            return cached
        op, args, _ = self.graph.nodes[index]
        if op in _PREDICATES:
            result = True
        elif op == 'where':
            result = self._is_bool(args[1]) and self._is_bool(args[2])
        elif op in ('abs', 'relu', 'pos'):
            result = self._is_bool(args[0])
        elif op in ('add', 'mul'):
            result = self._is_bool(args[0]) and self._is_bool(args[1])
        else:
            result = False
        self._bool[index] = result
        return result

    def _negate(self, node):
        if self._is_bool(node):
            return self.add('mul', self.graph.lit(-1.0), node)
        return self.add('neg', node)

    def _binop(self, op, a, b):
        if self._is_bool(a) and self._is_bool(b):
            a = self.add('mul', self.one, a)
        return self.add(op, a, b)

    def _multiply(self, a, b):
        if a == self.one:
            return b
        if b == self.one:
            return a
        return self._binop('mul', a, b)

    def _mask1(self, col, derivative):
        return self.add('where', self._masks[col, 1], derivative, self.zero)

    def _scale(self, directions, factor):
        return {col: (kind, self._multiply(factor, d)) for col, (kind, d) in directions.items()}

    def _combine(self, left, right, op):
        result = dict(left)
        for col, (rkind, rd) in right.items():
            if col not in result:
                result[col] = (rkind, self._negate(rd) if op == 'sub' else rd)
                continue
            lkind, ld = result[col]
            target = _merge_kind(lkind, rkind)
            ld = self._mask1(col, ld) if lkind == 1 and target != 1 else ld
            rd = self._mask1(col, rd) if rkind == 1 and target != 1 else rd
            result[col] = (target, self._binop(op, ld, rd))
        return result

    def _quotient(self, args, left, right, value):
        numerator = self._combine(left, self._scale(right, value), 'sub')
        promote = value not in self._unsafe_mask
        result = {}
        for col, (kind, d) in numerator.items():
            q = self._binop('div', d, args[1])
            if promote and kind == 1 and col in self._zero_raw:
                # Mask a shared singular-denominator derivative once as kind=2
                # (masked by mask1, not zero-floored) to avoid repeated _mask1
                # calls on every downstream sum and spurious relu zero-gates.
                result[col] = (2, self._mask1(col, q))
            else:
                result[col] = (kind, q)
        return result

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
            col: (kind, self.add('where', zero, self.zero,
                                 self.add('where', one, d, self._multiply(factor, d))))
            for col, (kind, d) in directions.items()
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

    def _relu_gate(self, gt, ge, col):
        zero_eq = self._zero_eq.get(col)
        if zero_eq is None:
            zero_eq = self._zero_eq[col] = self.add('eq', self._zero_raw[col], self.zero)
        return self.add('where', zero_eq, ge, gt)

    def _sign_at_zero(self, arg):
        """Return the node whose sign tells if a clamped rate can run at zero, and whether ``arg`` is a plain product.

        ``k * (1 - Om) * A`` is 0 there for both signs of ``1 - Om``. So take the fixed factors of a product.
        A sum, a where() or a power with a named exponent can have any sign.
        """
        fixed, rest = None, [(arg, True)]
        for _ in range(100):  # a nested product can be very long
            index, numerator = rest.pop()
            if self.graph.nodes[index][0] != 'lit' and not self._depends_on_state(index):
                fixed = index if fixed is None else self.add('mul', fixed, index)
            elif (parts := self._signed_parts(index, numerator)) is None:
                break
            else:
                rest += parts
            if not rest:
                return arg if fixed is None else fixed, True
        return arg, False

    def _signed_parts(self, index, numerator):
        """Return the arguments that set the sign of a node, or None if it can have any sign."""
        op, args, _ = self.graph.nodes[index]
        if op in ('mul', 'div', 'pos'):
            return zip(args, (numerator, numerator and op == 'mul'))
        if op == 'pow' and self.graph.literal(args[1]) is not None:
            # An odd power keeps the sign, an even one is positive.
            return [(args[0], numerator)] if self.graph.literal(args[1]) % 2 else []
        return None if op == 'pow' or numerator and op in ('add', 'where') else []

    def _relu_derivatives(self, arg, directions):
        # Gate relu per direction: plain arg > 0 for every direction except
        # (j, 0) of a zero-floored species, which switches to arg >= 0 when
        # raw_j == 0. Keeping positive species, (j, 1) alias tangents, and
        # implicit-pH (-1, 0) on plain gt prevents stiff-equilibrium leaks.
        add = self.add
        gt = add('gt', arg, self.zero)
        ge = None
        result = {}
        for col, (kind, d) in directions.items():
            if kind == 0 and col in self._zero_raw:
                if ge is None:
                    sign, product = self._sign_at_zero(arg) if self._nonneg(arg) else (arg, False)
                    ge = add('ge', sign, self.zero)
                gate = self._relu_gate(gt, ge, col)
                if _RELU_KINK_RULE and not self._is_bool(d) and not product:
                    # At the kink (raw_j == 0, arg == 0) keep only the one-sided
                    # derivative from above, max(d, 0): a negative slope would
                    # linearize a reverse flux that the clamp forbids (#155).
                    d = add('where', gt, d, add('relu', d))
            else:
                gate = gt
            result[col] = (kind, add('where', gate, d, self.zero))
        return result

    def _unary(self, op, arg, directions, value):
        add, lit = self.add, self.graph.lit
        if op == 'pos':
            return directions
        if op == 'neg':
            return {col: (kind, self._negate(d)) for col, (kind, d) in directions.items()}
        if op == 'relu':
            return self._relu_derivatives(arg, directions)
        if op in ('log', 'log10', 'sqrt'):
            denominator = {
                'log': lambda: arg,
                'log10': lambda: add('mul', arg, lit(math.log(10.0))),
                'sqrt': lambda: add('mul', lit(2.0), value),
            }[op]()
            return {col: (kind, self._binop('div', d, denominator)) for col, (kind, d) in directions.items()}
        factor = {
            'exp': lambda: value,
            'sin': lambda: add('cos', arg),
            'cos': lambda: add('neg', add('sin', arg)),
            'tan': lambda: add('add', self.one, add('pow', value, lit(2))),
            'abs': lambda: add('sign', arg),
        }[op]()
        return self._scale(directions, factor)

    def _where_branch(self, col, entry, target_kind):
        if entry is None:
            return self.zero
        kind, node = entry
        return self._mask1(col, node) if kind == 1 and target_kind != 1 else node

    def _where(self, condition, left, right):
        result = {}
        for col in sorted(left.keys() | right.keys()):
            le, re = left.get(col), right.get(col)
            if le is None:
                kind = re[0]
            elif re is None:
                kind = le[0]
            else:
                kind = _merge_kind(le[0], re[0])
            lv = self._where_branch(col, le, kind)
            rv = self._where_branch(col, re, kind)
            result[col] = (kind, self.add('where', condition, lv, rv))
        return result

    def _ph_alpha(self, index, args, payload):
        component, k, z = payload
        mean = self.add('ph_charge', *args, payload=component)
        delta = self.add('sub', self.graph.lit(z - k), mean)
        return {-1: (0, self.add('mul', self.graph.lit(-_implicit_ph.LN10),
                                 self.add('mul', index, delta)))}

    def _derive(self, index, op, args, previous):
        if op == 'ph':
            return {-1: (0, self.one)}
        if op == 'ph_alpha':
            return self._ph_alpha(index, args, self.graph.nodes[index][2])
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

    def _difference(self, high, low):
        """Return the form of high - low, or None if it always has one sign.

        A state-independent term can have either sign: Ca + Km > 0 can switch
        when Km is negative.
        """
        if not (self._depends_on_state(high) or self._depends_on_state(low)):
            return None
        difference, signs = _sum_forms.subtract(self._sums(high), self._sums(low)), set()
        for product, coefficient in difference.items():
            factors = [factor for factor, _ in product]
            fixed = factors and not any(map(self._depends_on_state, factors))
            known = all(map(self._nonneg, factors)) and not fixed
            signs |= {coefficient > 0} if known else {True, False}
        return difference if len(signs) == 2 else None

    def _number(self, index):
        """Return the value of an expression that holds only numbers, or None."""
        form = self._sums(index)
        return None if any(form) else form.get(frozenset(), 0)

    def _scaled(self, value, difference, signs):
        """Return (sign, exponent, factors) if the value is the difference, or a power of it, times positive factors."""
        op, args, _ = self.graph.nodes[value]
        exponent = args[1] if op == 'pow' and not self._depends_on_state(args[1]) else None
        ratio = _sum_forms.ratio(self._sums(value if exponent is None else args[0]), difference)
        if ratio is None or (exponent is not None and ratio[1] < 0):
            return None
        # ``1 - K / Ca`` is not a clamp of ``Ca - K``: it has no finite value at Ca = 0.
        factors, coefficient = ratio
        if not self._positive_state_factors(factors, signs):
            return None
        return (1 if coefficient > 0 else -1), exponent, [factor for factor, _ in factors]

    def _positive_state_factors(self, factors, signs):
        return all(signs[factor] > 0 and (power >= 0 or not self._depends_on_state(factor))
                   for factor, power in factors)

    def _sides(self, condition, value, zero):
        """Return (high, low, value) of where(high > low, value, 0) or where(high <= low, 0, value), or None."""
        op, args, _ = self.graph.nodes[condition]
        if op not in ('gt', 'ge', 'lt', 'le'):
            return None
        high, low = args if op in ('gt', 'ge') else args[::-1]
        if self.graph.literal(value) == 0:
            high, low, value, zero = low, high, zero, value
        return (high, low, value) if self.graph.literal(zero) == 0 else None

    def _hand_clamp(self, condition, value, zero, signs):
        """Recognize the written form of sign * max(z, 0) and return (z, sign, factors).

        The value is F * (a - b) or F * (b - a) for the compared terms a and b, or F * a
        if b is 0. The returned factor nodes can include a recognized clamp.
        """
        nodes, literal = self.graph.nodes, self.graph.literal
        op, args, _ = nodes[condition]
        if op not in ('gt', 'ge', 'lt', 'le'):
            return None
        high, low = args if op in ('gt', 'ge') else args[::-1]
        if literal(value) == 0:
            high, low, value, zero = low, high, zero, value
        if literal(zero) != 0 or self._nonneg(value):
            return None

        def same_term(x, y):
            # Compare a literal threshold by value, even if its spelling differs.
            return self._same(x, y) or (literal(x) is not None and literal(x) == literal(y))

        rest, path = value, []
        while True:
            op, args, _ = nodes[rest]
            for sign, a, b in ((1, high, low), (-1, low, high)):
                if literal(b) == 0 and self._same(rest, a) or (
                        op == 'sub' and same_term(args[0], a) and same_term(args[1], b)):
                    # A factor of 1.0 in each cell keeps the gradient in binary64 for constants of other types.
                    z = self.add('mul', rest, self.add('where', condition, self.one, self.one))
                    z = z if sign > 0 else self._negate(z)
                    for op, args, side in reversed(path):
                        z = self.add(op, *(z if k == side else arg for k, arg in enumerate(args)))
                    return z, sign, [args[1 - side] for _, args, side in path]
            if op == 'mul' and signs[args[0]] > 0:
                side = 1
            elif op in ('mul', 'div') and signs[args[1]] > 0:
                side = 0
            else:
                return None
            path.append((op, args, side))
            rest = args[side]

    def crossing_rates(self, outputs, rates, *, automatic=None):
        """Return (node, z, sign, inside) for each watched clamp with the value sign * max(z, 0).

        The clamps among the nodes in ``inside`` are factors of z, so z replaces them.
        """
        nodes = self.graph.nodes
        reachable = _reachable(nodes, outputs)
        clamps = self._automatic_clamps(reachable) if automatic is None else automatic
        if clamps:
            # A hand-written clamp next to them could excuse a reverse step that the check rejects.
            return clamps
        if not any(nodes[i][0] == 'where' and 0 in map(self.graph.literal, nodes[i][1][1:]) for i in reachable):
            return []
        written, signs = {}, {}
        in_rates = set(_reachable(nodes, rates))
        for i in reachable:
            op, args, _ = nodes[i]
            nonneg = self._nonneg(i)  # Arguments come first. This keeps the recursion shallow.
            self._is_bool(i)
            signs[i] = (-signs[args[0]] if op == 'neg' else signs[args[0]] * signs[args[1]]
                        if op in ('mul', 'div') else int(nonneg))
            if op == 'where' and (clamp := self._hand_clamp(*args, signs)):
                # The clamps among its factors belong to z, as in a product of clamps.
                written[i] = clamp
                signs[i] = clamp[1]
            for side in {'neg': (0,), 'mul': (0, 1), 'div': (0,)}.get(op, ()):
                # A factor belongs to z, up to the whole rate, as in the automatic clamp.
                factor = -1 if op == 'neg' else signs[args[1 - side]]
                if args[side] in written and factor and (i in in_rates or args[side] not in rates):
                    z, sign, _ = written[args[side]]
                    if op != 'neg':
                        z = self.add(op, *(z if k == side else arg for k, arg in enumerate(args)))
                        z = z if factor > 0 else self._negate(z)
                    # The other factor can be a clamp too.
                    written[i] = (z, sign if factor > 0 else -sign, [arg for arg in args if arg in written])
        return [(i, *clamp) for i, clamp in written.items()]

    def _automatic_clamps(self, reachable):
        nodes = self.graph.nodes
        return [(i, nodes[i][1][0], 1, ()) for i in reachable
                if nodes[i][0] == 'relu' and not self._nonneg(nodes[i][1][0])]

    def _crossing_plan(self, outputs, rates, two_lists):
        """Return the original and expanded lists when they differ."""
        first = self.crossing_rates(outputs, rates)
        nodes = self.graph.nodes
        reachable = _reachable(nodes, outputs)
        if (first and not two_lists) or not any(nodes[i][0] == 'where' for i in reachable):
            return (first,)
        automatic = self._automatic_clamps(reachable)
        legacy = self.crossing_rates(outputs, rates, automatic=()) if automatic else first
        new = self._new_clamps(reachable, rates, legacy, automatic)
        if automatic:
            full = self._monolithic_crossings(automatic, legacy, new, reachable, rates)
        else:
            full = legacy + self._new_crossing_entries(new)
        return (full,) if full == first or not first else (first, full)

    def _monolithic_crossings(self, automatic, legacy, new, reachable, rates):
        nodes = self.graph.nodes
        covered = {index for index in _reachable(nodes, [arg for _, arg, _, _ in automatic])
                   if nodes[index][0] == 'where' and 0 in map(self.graph.literal, nodes[index][1][1:])}

        def independent(index):
            return covered.isdisjoint(_reachable(nodes, (index,)))

        legacy = [entry for entry in legacy if independent(entry[0])]
        new = {index: watch for index, watch in new.items() if independent(index)}
        chains = self._new_clamps(reachable, rates, (), automatic)
        extended = [self._closed_argument(entry, chains.get(entry[1])) for entry in automatic]
        return extended + legacy + self._new_crossing_entries(new)

    def _closed_argument(self, entry, watch):
        if watch is None or watch.sign <= 0:
            return entry
        index, arg, sign, inside = entry
        z = self._new_argument(watch)
        if watch.named:
            z = self._power_gate(z, watch.exponent, self.zero)
        # Preserve the automatic argument and its slope unless the new argument
        # can describe an opening from below.
        closed = self.add('where', self.add('lt', z, self.zero), z, arg)
        return index, self.add('where', self.add('gt', arg, self.zero), arg, closed), sign, inside

    def _form_match(self, sides, signs):
        """Find a scaled threshold difference or a power of it in the active arm."""
        difference = self._difference(*sides[:2])
        if difference is None:
            return None
        pending, seen = [(sides[2], [])], set()
        while pending:
            rest, path = pending.pop()
            if rest in seen:
                continue
            seen.add(rest)
            if scaled := self._scaled(rest, difference, signs):
                factors = [*scaled[2], *(args[1 - side] for op, args, side, _ in path if op != 'neg')]
                if self._has_threshold_factor(factors, difference):
                    return None
                return rest, path, *scaled[:2]
            op, args, _ = self.graph.nodes[rest]
            pending.extend((args[side], [*path, (op, args, side, factor)])
                           for side, factor in self._form_operands(op, args, signs))
        return None

    @staticmethod
    def _form_operands(op, args, signs):
        if op == 'neg':
            yield 0, -1
        for side in {'mul': (0, 1), 'div': (0,)}.get(op, ()):
            if factor := signs[args[1 - side]]:
                yield side, factor

    def _has_threshold_factor(self, factors, difference):
        return any(_sum_forms.ratio(self._sums(i), difference) for i in _reachable(self.graph.nodes, factors))

    def _new_clamps(self, reachable, rates, legacy, automatic):
        """Collect new watches without consuming any of the legacy entries."""
        nodes = self.graph.nodes
        in_rates = set(_reachable(nodes, rates))
        legacy_signs = {i: sign for i, _, sign, _ in legacy}
        clamps = {i for i, _, _, _ in automatic} | legacy_signs.keys()
        written, signs, contains_clamp = {}, {}, {}
        dropped = set()
        for i in reachable:
            op, args, _ = nodes[i]
            self._nonneg(i)
            self._is_bool(i)
            signs[i] = legacy_signs[i] if i in legacy_signs else self._strict_sign(i, signs)
            if op == 'where' and i not in legacy_signs:
                self._match_new_where(i, args, signs, contains_clamp, clamps, written)
            self._follow_clamp(i, op, args, signs, clamps, written, rates, i in in_rates, dropped)
            contains_clamp[i] = i in clamps or any(map(contains_clamp.get, args))
        return {i: watch for i, watch in written.items() if i not in dropped}

    def _match_new_where(self, index, args, signs, contains_clamp, clamps, written):
        sides = self._sides(*args)
        if sides is None or (match := self._form_match(sides, signs)) is None:
            return
        rest, path, sign, exponent = match
        number = self._number(exponent) if exponent is not None else None
        if contains_clamp[sides[2]] or (number is not None and not 1 <= number < _POWER_END):
            return
        arm_sign = sign
        for _, _, _, factor in path:
            sign *= factor
        signs[index] = sign
        clamps.add(index)
        written[index] = _NewClamp(index, rest, arm_sign, sign, exponent, exponent is not None and number is None,
                                   tuple(path))

    def _strict_sign(self, index, signs):
        op, args, _ = self.graph.nodes[index]
        if op == 'neg':
            return -signs[args[0]]
        if op in ('mul', 'div'):
            return signs[args[0]] * signs[args[1]]
        if op == 'lit':
            return int(self.graph.literal(index) > 0)
        if op == 'const' or op in _ALWAYS_NONNEG:
            return 1
        if op == 'clip':
            return int(self._nonneg(index))
        return int(self._preserves_nonnegative(op, args, {a: signs[a] > 0 for a in args}))

    @staticmethod
    def _preserves_nonnegative(op, args, nonneg):
        parts = {'where': args[1:], 'pow': args[:1]}.get(op, args if op in _PRESERVE_NONNEG else ())
        return bool(parts) and all(map(nonneg.get, parts))

    def _follow_clamp(self, index, op, args, signs, clamps, written, rates, in_rate, dropped):
        sides = {'neg': (0,), 'mul': (0, 1), 'div': (0,)}.get(op, ())
        if not sides or not any(arg in clamps for arg in args):
            return
        clamps.add(index)
        if len(args) == 2 and all(arg in clamps for arg in args):
            if self._drop_named_product_watches(args, sides, written, dropped):
                signs[index] = 0
            return
        self._continue_new_clamp(index, op, args, sides, signs, written, rates, in_rate)

    @staticmethod
    def _continue_new_clamp(index, op, args, sides, signs, written, rates, in_rate):
        for side in sides:
            source = args[side]
            if source not in written or (not in_rate and source in rates):
                continue
            factor = -1 if op == 'neg' else signs[args[1 - side]]
            if factor:
                watch = written[source]
                path = (*watch.outer_path, (op, args, side, factor))
                written[index] = replace(watch, sign=watch.sign * factor, outer_path=path, inside=(source,))
                return

    @staticmethod
    def _drop_named_product_watches(args, sides, written, dropped):
        # Keep the source available to other uses until the traversal ends.
        named = {args[side] for side in sides if args[side] in written and written[args[side]].named}
        dropped.update(named)
        return bool(named)

    def _new_crossing_entries(self, written):
        entries = []
        for index, watch in written.items():
            z = self._new_argument(watch)
            if watch.named:
                z = self._power_gate(z, watch.exponent, self.one)
            entries.append((index, z, watch.sign, watch.inside))
        return entries

    def _new_argument(self, watch):
        nodes = self.graph.nodes
        condition, yes, _ = nodes[watch.origin][1]
        rest, exponent = watch.rest, watch.exponent
        if exponent is None:
            z = self.add('mul', rest, self.add('where', condition, self.one, self.one))
            z = z if watch.arm_sign > 0 else self._negate(z)
        else:
            mirror = self._negate(self.add('pow', self._negate(nodes[rest][1][0]), exponent))
            z = self.add('where', condition, *((mirror, rest) if self.graph.literal(yes) == 0 else (rest, mirror)))
        z = self._scale_new_argument(z, reversed(watch.inner_path), whole_arm=True)
        return self._scale_new_argument(z, watch.outer_path, whole_arm=False)

    def _scale_new_argument(self, z, path, *, whole_arm):
        # Apply the arm's sign after rebuilding it. Then follow each operation
        # on the watch from the where() node toward its use in a rate.
        sign = 1
        for op, args, side, factor in path:
            if op != 'neg':
                z = self.add(op, *(z if k == side else arg for k, arg in enumerate(args)))
                if whole_arm:
                    sign *= factor
                elif factor < 0:
                    z = self._negate(z)
        return z if sign > 0 else self._negate(z)

    def _power_gate(self, z, exponent, fallback):
        eligible = self.add('and', self.add('ge', exponent, self.one),
                            self.add('lt', exponent, self.graph.lit(float(_POWER_END))))
        return self.add('where', eligible, z, fallback)

    def crossing_feeds(self, outputs, clamps, raw):
        """Differentiate the RHS with respect to perturbations of clamp outputs."""
        # Broadcast one like a step tangent. A scalar literal could hoist the
        # first product and erase its floating type in compiled lowering.
        gate = self.add('gt', raw, self.zero)
        unit = self.add('where', gate, self.one, self.one)
        slots = {index: {r: (0, unit if sign > 0 else self._negate(unit))}
                 for r, (index, _, sign, _) in enumerate(clamps)}
        inside = {clamp[0]: clamp[-1] for clamp in clamps}
        written = {r for r, (index, _, _, _) in enumerate(clamps)
                   if self.graph.nodes[index][0] != 'relu'}
        previous = [{} for _ in range(max(outputs) + 1)]
        for index in _reachable(self.graph.nodes, outputs):
            op, args, _ = self.graph.nodes[index]
            if op in ('ph', 'ph_alpha'):
                continue
            if op == 'relu' and written:
                directions = self._relu_crossing_feeds(index, args, previous[args[0]], written)
            else:
                directions = self._derive(index, op, args, previous)
            if index in slots:
                # A nested clamp carries its input directions and its own perturbation.
                # The clamps that its argument replaces are not input directions.
                replaced = {r for part in inside[index] for r in slots.get(part, ())}
                directions = {r: way for r, way in directions.items() if r not in replaced} | slots[index]
            previous[index] = directions
        feeds = [[] for _ in clamps]
        for row, output in enumerate(outputs):
            for rate, (_, derivative) in previous[output].items():
                feeds[rate].append((row, derivative))
        return feeds

    def _relu_crossing_feeds(self, index, args, entering, written):
        arg, = args
        # Automatic entries keep the original gate. Written entries keep their
        # slope through the wrapper at zero.
        passes = self.add('ge', arg, self.zero)
        automatic = {slot: way for slot, way in entering.items() if slot not in written}
        directions = self._derive(index, 'relu', args, {arg: automatic})
        directions.update({slot: (kind, self.add('where', passes, slope, self.zero))
                           for slot, (kind, slope) in entering.items() if slot in written})
        return directions

    def _combine_direct(self, column, derivatives, masks):
        entry = derivatives.get(column)
        if entry is None:
            return None, None
        kind, partial = entry
        return masks[column, 0 if kind == 2 else kind], partial

    def _seed(self, slot, args, payload, masks):
        col, kind = slot
        raw, = args
        lo, hi = payload
        closed = kind == 0 and lo == 0.0 and col in self.closed  # no slope at exactly 0
        if kind == 0 and lo == 0.0 and not closed:
            self._zero_raw[col] = raw
        masks[slot] = self._masks[slot] = self.add(
            'and', self.add('gt' if closed else 'ge', raw, self.graph.lit(lo)),
            self.add('le', raw, self.graph.lit(hi)))
        return {col: (kind, self.one)}

    def jacobian(self, seeds, outputs, ph_root=None, *, extra_outputs=None):
        primal = tuple(self.graph.nodes)
        self._unsafe_mask = _unsafe_mask_nodes(primal)
        previous, masks = [], {}
        for index, (op, args, payload) in enumerate(primal):
            if index in seeds:
                previous.append(self._seed(seeds[index], args, payload, masks))
            else:
                previous.append(self._derive(index, op, args, previous))
        if ph_root is not None:
            partials = dict(self._ph_partials(ph_root))
            entries = self._implicit_jacobian(outputs, previous, masks, partials)
            if extra_outputs is None:
                return entries
            return entries, self._implicit_jacobian(extra_outputs, previous, masks, partials)
        # Each column carries at most one tangent; positive-floor alias terms
        # are masked with masks[col, 1] when merged into a zero-floor tangent.
        entries = self._direct_jacobian(outputs, previous, masks)
        if extra_outputs is None:
            return entries
        return entries, self._direct_jacobian(extra_outputs, previous, masks)

    def _direct_jacobian(self, outputs, previous, masks):
        entries = {}
        for i, index in enumerate(outputs):
            derivatives = previous[index]
            for j in sorted(derivatives):
                mask, partial = self._combine_direct(j, derivatives, masks)
                entries[i, j] = self.add('where', mask, partial, self.zero)
        return entries

    def _ph_partials(self, ph_root):
        _, args, structure = self.graph.nodes[ph_root]
        count = len(structure.components)
        m = args[count + 1]
        slope = self.add('ph_slope', ph_root)
        for a, (row, z, names) in enumerate(structure.components):
            if z == 0 and len(names) <= 1:
                continue
            raw = args[a]
            mean = self.add('ph_charge', ph_root, payload=a) if names else self.graph.lit(z)
            derivative = self.add('div', self.add('neg', self.add('mul', m, mean)), slope)
            active = self.add('gt', raw, self.zero) if names else None
            yield row, (derivative, active)

    def _implicit_entry(self, column, fixed, ph_tangent, masks, partials):
        mask, direct = self._combine_direct(column, fixed, masks)
        if direct is not None:
            direct = self.add('where', mask, direct, self.zero)
        if ph_tangent is None or column not in partials:
            return direct
        partial, active = partials[column]
        if ph_tangent != self.one:
            # A zero tangent can select an inactive branch even if dp/dy overflows.
            inactive = self.add('eq', ph_tangent, self.zero)
            partial = self.add('where', inactive, self.zero, partial)
        feedback = self._multiply(ph_tangent, partial)
        if active is not None:
            feedback = self.add('where', active, feedback, self.zero)
        return feedback if direct is None else self.add('add', direct, feedback)

    def _implicit_jacobian(self, outputs, previous, masks, partials):
        always = self.graph.lit(True)
        entries = {}
        for i, index in enumerate(outputs):
            fixed = dict(previous[index])
            ph_entry = fixed.pop(-1, None)
            ph_tangent = None if ph_entry is None else ph_entry[1]
            columns = fixed.keys() | partials.keys() if ph_tangent is not None else fixed.keys()
            for j in sorted(columns):
                entry = self._implicit_entry(j, fixed, ph_tangent, masks, partials)
                entries[i, j] = self.add('where', always, entry, self.zero)
        return entries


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


def _power(base, exponent):
    """NumPy raises an error for a whole number with a negative whole exponent. Only then take the power in binary64."""
    try:
        return base ** exponent
    except ValueError:
        return np.asarray(base, dtype=np.float64) ** exponent


_KERNEL_SCOPE = {'np': np, '_power': _power}  # the names in the source of every kernel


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


_STATES = {'species': 'Y', 'place': 'X'}  # X: the place at which a comparison reads its operands


def _emit_node(op, args, payload, constant_slots):
    if op == 'lit':
        return payload[1]
    if op == 'const':
        return f'K[{constant_slots[payload]}]'
    if op in _STATES:
        return f'{_STATES[op]}[{payload}]'
    if op == 'clip':
        return f'np.clip(v{args[0]}, {payload[0]!r}, {payload[1]!r})'
    if op in _implicit_ph.OPS:
        return _emit_ph(op, args, payload)
    return _SOURCE[op].format(*(f'v{arg}' for arg in args))


def _emit_ph(op, args, payload):
    if op == 'ph':
        count = len(payload.components)
        rows = ', '.join(f'v{i}' for i in args[:count])
        params = ', '.join(f'v{i}' for i in args[count:])
        return f'_ph.roots(PH, ({rows},), ({params},), Y.shape[1])'
    root = f'b{args[0]}'
    if op == 'ph_alpha':
        a, k, _ = payload
        return f'_ph.alpha({root}, {a}, {k})'
    if op == 'ph_charge':
        return f'_ph.charge({root}, {payload})'
    return f'_ph.slope({root})'


_FINITE_LEAVES = frozenset(('species', 'place', 'clip', 'const', 'lit')) | _PREDICATES


def _is_bool_node(nodes, index):
    stack, seen = [index], set()
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        op, args, _ = nodes[i]
        if op in _PREDICATES:
            continue
        if op != 'where':
            return False
        stack.extend(args[1:])
    return True


def _is_finite(nodes, index, *, dedup=False):
    op, args, _ = nodes[index]
    return op in _FINITE_LEAVES or (
        dedup and op == 'where' and _is_bool_node(nodes, args[1]) and _is_bool_node(nodes, args[2]))


def _operand_checks(nodes, args, *, dedup=False):
    return [f'(type(v{arg}) is int or ~np.isnan(v{arg}))'
            for arg in args if not _is_finite(nodes, arg, dedup=dedup)]


def _branch_guard(condition, yes, no, guards, *, dedup=False):
    yes_g, no_g = guards.get(yes, True), guards.get(no, True)
    if yes_g is True and no_g is True:
        return None
    if dedup and yes_g == no_g:
        return yes_g
    return f'np.where(v{condition}, {yes_g}, {no_g})'


def _selected_checks(nodes, op, args, guards, *, dedup=False):
    if op == 'where':
        condition, yes, no = args
        checks = _operand_checks(nodes, (condition,), dedup=dedup)
        branch = _branch_guard(condition, yes, no, guards, dedup=dedup)
        if branch is not None:
            checks.append(branch)
        if condition in guards:
            checks.append(guards[condition])
        return checks
    checks = [guards[arg] for arg in args if arg in guards]
    if op in _COMPARE.values():
        checks.extend(_operand_checks(nodes, args, dedup=dedup))
    return checks


def _array_has_nan(array):
    total = array.sum()
    return bool(total != total)


def _has_nan(*values):
    same = []
    for value in values:
        if not isinstance(value, np.ndarray):
            if value != value:
                return True
        elif not same or value.shape == same[0].shape:
            same.append(value)
        elif _array_has_nan(value):
            return True
    if not same:
        return False
    total = same[0].sum() if len(same) == 1 else np.sum(same)
    return bool(total != total)


def _checked_operands(nodes, op, args):
    if op == 'where':
        return (args[0],) if not _is_finite(nodes, args[0], dedup=True) else ()
    if op in _COMPARE.values():
        return tuple(arg for arg in args if not _is_finite(nodes, arg, dedup=True))
    return ()


_ZERO_LIT = ('lit', (), ('float', '0.0'))


def _node_uses(nodes, reachable):
    uses = {}
    for i in reachable:
        for arg in nodes[i][1]:
            uses[arg] = uses.get(arg, 0) + 1
    return uses


def _zero_eq_nodes(nodes, reachable):
    return {
        i for i in reachable
        if nodes[i][0] == 'eq' and nodes[nodes[i][1][0]][0] == 'species'
        and nodes[nodes[i][1][1]] == _ZERO_LIT
    }


def _match_relu_gate(nodes, zero_eq, index):
    op, args, _ = nodes[index]
    if op != 'where' or args[0] not in zero_eq:
        return None
    z, ge, gt = args
    if (nodes[ge][0] != 'ge' or nodes[gt][0] != 'gt'
            or nodes[ge][1][1] != nodes[gt][1][1] or nodes[nodes[ge][1][1]] != _ZERO_LIT):
        return None
    return gt, ge, nodes[ge][1][0], z


def _exclusive_nodes(hits, uses, root_set):
    return {node for node, count in hits.items()
            if uses.get(node) == count and node not in root_set}


def _match_relu_kink(nodes, gate_map, index):
    # Match where(gate, K, 0) with K = where(gt, d, relu(d)) built by _relu_derivatives.
    op, args, _ = nodes[index]
    if op != 'where' or args[0] not in gate_map or nodes[args[2]] != _ZERO_LIT:
        return None
    kink = args[1]
    kop, kargs, _ = nodes[kink]
    if kop != 'where':
        return None
    gt, d, r = kargs
    if gt != gate_map[args[0]][0] or nodes[r] != ('relu', (d,), None):
        return None
    return kink, d, r, gate_map[args[0]][2]


def _collect_relu_kinks(nodes, reachable, gate_map):
    kinks = {}
    for i in reachable:
        match = _match_relu_kink(nodes, gate_map, i)
        if match is not None:
            kink, d, r, z = match
            entry = kinks.setdefault(kink, [nodes[kink][1][0], d, r, set(), 0])
            entry[3].add(z)
            entry[4] += 1
    return kinks


def _relu_kink_plan(nodes, reachable, roots, gate_map, *, uses=None):
    """Identify kink values whose relu(d) NumPy evaluates only when a zero gate is live."""
    if not gate_map:
        return {}, set()
    root_set = set(roots)
    uses = _node_uses(nodes, reachable) if uses is None else uses
    kink_map, hits = {}, {}
    for kink, (gt, d, r, zs, count) in _collect_relu_kinks(nodes, reachable, gate_map).items():
        if uses.get(kink) != count or kink in root_set or max(zs) > kink:
            continue
        kink_map[kink] = (gt, d, tuple(sorted(zs)))
        hits[r] = hits.get(r, 0) + 1
    return kink_map, _exclusive_nodes(hits, uses, root_set)


def _plan_relu_gates(nodes, reachable, roots, zero_eq, uses):
    root_set = set(roots)
    gate_map, ge_hits = {}, {}
    for i in reachable:
        match = _match_relu_gate(nodes, zero_eq, i)
        if match is not None:
            gt, ge, arg, z = match
            gate_map[i] = (gt, arg, z)
            ge_hits[ge] = ge_hits.get(ge, 0) + 1
    return gate_map, _exclusive_nodes(ge_hits, uses, root_set)


def _relu_gate_plan(nodes, reachable, roots):
    """Identify per-direction relu zero gates so NumPy skips empty ge/where work."""
    zero_eq = _zero_eq_nodes(nodes, reachable)
    if not zero_eq:
        return zero_eq, {}, set()
    gate_map, skip = _plan_relu_gates(nodes, reachable, roots, zero_eq, _node_uses(nodes, reachable))
    return zero_eq, gate_map, skip


def _relu_lazy_plan(nodes, reachable, roots):
    zero_eq = _zero_eq_nodes(nodes, reachable)
    if not zero_eq:
        return zero_eq, {}, {}, set()
    uses = _node_uses(nodes, reachable)
    gate_map, skip = _plan_relu_gates(nodes, reachable, roots, zero_eq, uses)
    kink_map, kink_skip = _relu_kink_plan(nodes, reachable, roots, gate_map, uses=uses)
    return zero_eq, gate_map, kink_map, skip | kink_skip


def _emit_step(lines, index, node, slots, is_array, zero_eq, gate_map, skip, kink_map=None):
    if kink_map and index in kink_map:
        # Kink value: relu(d) is needed only where some node sits at raw_j == 0.
        gt, d, zs = kink_map[index]
        live = ' or '.join(f'a{z}' for z in zs)
        lines.append(f'    v{index} = np.where(v{gt}, v{d}, v{d} * (v{d} > 0)) if {live} else v{d}')
        return
    if index in gate_map:
        gt, arg, z = gate_map[index]
        lines.append(f'    v{index} = np.where(v{z}, v{arg} >= 0.0, v{gt}) if a{z} else v{gt}')
        return
    if index in skip:
        return
    op, args, payload = node
    expression = _emit_node(op, args, payload, slots)
    if op == 'ph':
        lines.append(f'    b{index} = {expression}')
        expression = f'_ph.ph(b{index})'
    _emit_assignment(lines, index, op, expression, is_array)
    if index in zero_eq:
        lines.append(f'    a{index} = bool(v{index}.any())')


def _emit_guard(guards, guard_exprs, target, index, checks):
    expr = ' & '.join(dict.fromkeys(checks))
    if guard_exprs is not None and expr in guard_exprs:
        guards[index] = guard_exprs[expr]
        return
    guard = guards[index] = f'g{index}'
    target.append(f'    {guard} = {expr}')
    if guard_exprs is not None:
        guard_exprs[expr] = guard_exprs[guard] = guard


def _emit_floor(lines, index, leaf, bounds, floors):
    """Read a species of a state with its floor. One call for the whole state costs less than one for this row."""
    state = _STATES[leaf[0]]
    if (state, bounds) not in floors:
        floors[state, bounds] = f'{state}{len(floors)}'
        lines.append(f'    {floors[state, bounds]} = np.clip({state}, {bounds[0]!r}, {bounds[1]!r})')
    lines.append(f'    v{index} = {floors[state, bounds]}[{leaf[2]}]')


def _emit_value(lines, index, ir, floors, *step):
    """Emit the value of a node. A ramp can force the value of a comparison."""
    op, args, bounds = node = ir.nodes[index]
    if op == 'clip' and ir.nodes[args[0]][0] in _STATES:
        _emit_floor(lines, index, ir.nodes[args[0]], bounds, floors)
        return
    _emit_step(lines, index, node, *step)
    if index in ir.forced:
        j, side = ir.forced[index]
        lines.append(f'    v{index} = np.where(F[{j}] != 0, {side}, v{index})')


def _emit_nodes(ir, roots, keys, *, guard_lines=None, checked=None):
    slots = {key: i for i, key in enumerate(keys)}
    lines, guards, array_ops, floors = [], {}, set(), {}
    reachable = _reachable(ir.nodes, roots)
    if guard_lines is None:
        guard_exprs, target = None, lines
        zero_eq, gate_map, kink_map, skip = set(), {}, {}, set()
    else:
        guard_exprs, target = {}, guard_lines
        zero_eq, gate_map, kink_map, skip = _relu_lazy_plan(ir.nodes, reachable, roots)
    dedup = guard_lines is not None
    for index in reachable:
        op, args, _ = ir.nodes[index]
        if op in ('species', 'place', 'clip', 'where') or any(arg in array_ops for arg in args):
            array_ops.add(index)
        _emit_value(lines, index, ir, floors, slots, index in array_ops, zero_eq, gate_map, skip, kink_map)
        checks = _selected_checks(ir.nodes, op, args, guards, dedup=dedup)
        if checks:
            _emit_guard(guards, guard_exprs, target, index, checks)
            if checked is not None:
                checked.extend(_checked_operands(ir.nodes, op, args))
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


def _append_guards(body, guards, roots, guard_lines, checked):
    guard_roots = sorted(guards.keys() & set(roots))
    if guard_lines is None:
        body.extend(f'    v{i} = np.where({guards[i]}, v{i}, np.nan)' for i in guard_roots)
        return
    if guard_roots and checked:
        operands = ', '.join(f'v{arg}' for arg in dict.fromkeys(checked))
        body.append(f'    if _has_nan({operands}):')
        body.extend('    ' + line for line in guard_lines)
        body.extend(f'        v{i} = np.where({guards[i]}, v{i}, np.nan)' for i in guard_roots)


def _emit_kernel(ir, name, keys, roots, tail, *, split_guards=False, params='Y, K'):
    if ir.forced:
        params += ', F, X'
    if ir.ph_root is not None:
        roots = (*roots, ir.ph_root)
    guard_lines, checked = ([], []) if split_guards else (None, None)
    body, guards = _emit_nodes(ir, roots, keys, guard_lines=guard_lines, checked=checked)
    _append_guards(body, guards, roots, guard_lines, checked)
    if ir.ph_root is not None:
        body.append(f'    invalid_ph = np.isnan(v{ir.ph_root})')
    return '\n'.join([f'def {name}({params}):', *body, *tail])


def _rates_jvp_storage(ir):
    roots, lines = [], []
    for (r, j), index in ir.rate_jac.items():
        _, (condition, partial, _), _ = ir.nodes[index]
        roots.append(partial)
        if ir.ph_root is not None:
            lines.append(f'    dR[{r}] += v{partial} * V[{j}]')
        else:
            roots.append(condition)
            lines.append(f'    dR[{r}] += np.where(v{condition}, v{partial}, 0.0) * V[{j}]')
    return tuple(roots), lines


def _jacobian_storage(ir):
    partials, masks, lines, mixed = [], {}, [], []
    for (i, j), index in ir.jac.items():
        # The forward pass ends each entry with the clip test for its column.
        _, (condition, partial, _), _ = ir.nodes[index]
        partials.append(partial)
        if masks.setdefault(j, condition) != condition:
            mixed.append((i, j, condition, partial))
        lines.append(f'    J[:, {i}, {j}] = v{partial}')
    if masks and ir.ph_root is None:
        lines.append('    outside = np.zeros(Y.T.shape, dtype=bool)')
        for j, condition in sorted(masks.items()):
            lines.append(f'    outside[:, {j}] = ~v{condition}')
        lines.append('    np.copyto(J, 0.0, where=outside[:, None, :])')
        # An entry that reads a species only at the other floor keeps its own test.
        lines.extend(f'    J[:, {i}, {j}] = np.where(v{condition}, v{partial}, 0.0)'
                     for i, j, condition, partial in mixed)
    return (*partials, *masks.values(), *(entry[2] for entry in mixed)), lines


def _compile_rates_jvp(ir, keys, split, base_scope):
    n_rates = len(ir.rates)
    jvp_roots, jvp_storage = _rates_jvp_storage(ir)
    jvp_tail = [f'    R = np.empty(({n_rates}, Y.shape[1]))',
                f'    dR = np.zeros(({n_rates}, Y.shape[1]))']
    jvp_tail.extend(f'    R[{i}] = v{index}' for i, index in enumerate(ir.rates))
    jvp_tail.extend(jvp_storage)
    if ir.ph_root is not None:
        jvp_tail.append('    R[:, invalid_ph] = np.nan')
        jvp_tail.append('    dR[:, invalid_ph] = np.nan')
    jvp_source = _emit_kernel(
        ir, 'rates_jvp', keys, (*ir.rates, *jvp_roots),
        [*jvp_tail, '    return R, dR'], split_guards=split, params='Y, V, K')
    scope = dict(base_scope)
    exec(compile(jvp_source, '<pml-reactions-jvp>', 'exec'), scope)
    return scope['rates_jvp']


def _compile_crossings(ir, keys, split, scope, rhs_jac_roots, rhs_jac_tail, sides=''):
    rates, species = len(ir.crossings), len(ir.dcdt)
    roots = list(rhs_jac_roots)
    tail = [
        *rhs_jac_tail, f'    g = np.empty(({rates}, Y.shape[1]))',
        f'    G = np.zeros(({rates}, {species}, Y.shape[1]))',
        f'    D = np.zeros(({species}, {rates}, Y.shape[1]))',
    ]
    for rate, (argument, gradient, feeds) in enumerate(ir.crossings):
        roots.append(argument)
        roots.extend(value for _, value in (*gradient, *feeds))
        tail.append(f'    g[{rate}] = v{argument}')
        tail.extend(f'    G[{rate}, {col}] = v{value}' for col, value in gradient)
        tail.extend(f'    D[{row}, {rate}] = v{value}' for row, value in feeds)
    source = _emit_kernel(ir, 'rhs_jac_crossings', keys, tuple(roots),
                          [*tail, f'    return F, J, g, G, D{sides}'], split_guards=split)
    arguments = tuple(argument for argument, _, _ in ir.crossings)
    tail = [f'    g = np.empty(({rates}, Y.shape[1]))']
    tail.extend(f'    g[{i}] = v{index}' for i, index in enumerate(arguments))
    clamp_ir = ir
    if ir.ph_root is not None:
        if ir.ph_root in _reachable(ir.nodes, arguments):
            tail.append('    g[:, invalid_ph] = np.nan')
        else:
            clamp_ir = replace(ir, ph_root=None)
    end = f'    return g{sides and ", None"}'
    source += '\n\n' + _emit_kernel(clamp_ir, 'rhs_clamps', keys, arguments, [*tail, end],
                                      split_guards=split)
    exec(compile(source, '<pml-reactions-crossings>', 'exec'), scope)
    return scope


def _kernel_parts(ir):
    rhs = ir.dcdt
    size = len(rhs)
    split = any(op == 'clip' and payload[0] == 0.0 for op, _, payload in ir.nodes)
    rhs_tail = [f'    F = np.empty(({size}, Y.shape[1]))']
    rhs_tail.extend(f'    F[{i}] = v{index}' for i, index in enumerate(rhs))
    jac_tail = [f'    J = np.zeros((Y.shape[1], {size}, {size}))']
    jac_roots, storage = _jacobian_storage(ir)
    jac_tail.extend(storage)
    if ir.ph_root is not None:
        rhs_tail.append('    F[:, invalid_ph] = np.nan')
        jac_tail.append('    J[invalid_ph] = np.nan')
    scope = _KERNEL_SCOPE | ({'_has_nan': _has_nan} if split else {})
    if ir.ph_root is not None:
        scope.update(_ph=_implicit_ph, PH=ir.nodes[ir.ph_root][2])
    return rhs, split, rhs_tail, jac_roots, jac_tail, scope


def _beside(nodes, compares):
    """Copy nodes so that these comparisons read all their operands from X. Return the copy and the new places."""
    graph, here, there, operands = _Graph(), [], {}, {*_reachable(nodes, compares)}
    for i, (op, args, payload) in enumerate(nodes):
        if i in operands:
            there[i] = graph.add('place' if op == 'species' else op, *(there[arg] for arg in args), payload=payload)
        here.append(there[i] if i in compares else graph.add(op, *(here[arg] for arg in args), payload=payload))
    return tuple(graph.nodes), here


def _read_beside(ir):
    """Let the comparisons in the rates read all their operands from a second state, X. The rates still read Y."""
    nodes, here = _beside(
        ir.nodes, {i for i in _reachable(ir.nodes, ir.dcdt) if ir.nodes[i][0] in _COMPARE.values()})

    def moved(slots):
        return tuple((slot, here[i]) for slot, i in slots)

    return replace(
        ir, nodes=nodes, rates=(), dcdt=tuple(here[i] for i in ir.dcdt), jac=dict(moved(ir.jac.items())),
        ph_root=None if ir.ph_root is None else here[ir.ph_root], rate_jac=_EMPTY_MAPPING,
        crossings=tuple((here[argument], *map(moved, parts)) for argument, *parts in ir.crossings),
        switches=tuple(switch._replace(members=tuple((here[i], *member) for i, *member in switch.members))
                       for switch in ir.switches),
        forced={here[i]: text for i, text in ir.forced.items()})


def _compile_switch_kernels(ir, keys):
    """Compile the kernels of ROS3 for a model with switches. They also return the sides of the switches."""
    if ir.forced and ir.others:
        ir = _read_beside(ir)
    rhs, split, rhs_tail, jac_roots, jac_tail, scope = _kernel_parts(ir)
    sides = ', ' + _switches.sides(ir.switches)
    if ir.crossings:
        _compile_crossings(ir, keys, split, scope, (*rhs, *jac_roots), [*rhs_tail, *jac_tail], sides)
    source = '\n\n'.join((
        _emit_kernel(ir, 'rhs', keys, rhs, [*rhs_tail, f'    return F{sides}'], split_guards=split),
        _emit_kernel(ir, 'rhs_jac', keys, (*rhs, *jac_roots),
                     [*rhs_tail, *jac_tail, f'    return F, J{sides}'], split_guards=split)))
    exec(compile(source, '<pml-reactions-switches>', 'exec'), scope)
    return scope


def _compile_compare_values(ir, keys):
    """Compile the values of the comparisons in the rates."""
    values = ', '.join(f'np.broadcast_to(v{i}, (Y.shape[1],))' for i in ir.compares)
    *_, scope = _kernel_parts(ir)
    source = _emit_kernel(ir, 'values', keys, ir.compares, [f'    return np.array([{values}], dtype=bool)'])
    exec(compile(source, '<pml-reactions-comparisons>', 'exec'), scope)
    return scope['values']


def _compile_switch_arguments(nodes, seeds, closed, switches, keys):
    """Compile high - low of each switch and its slopes in the species."""
    graph, new = _Graph(), {}
    for index in _reachable(nodes, [side for switch in switches for side in (switch.high, switch.low)]):
        op, args, payload = nodes[index]
        new[index] = graph.add(op, *(new[arg] for arg in args), payload=payload)
    values = [graph.add('sub', new[switch.high], new[switch.low]) for switch in switches]
    slopes = _Tangents(graph, closed).jacobian({new[i]: seeds[i] for i in new.keys() & seeds.keys()}, values)
    shape = f'({len(values)}, {1 + max(row for row, _ in seeds.values())}, Y.shape[1])'
    tail = ['    Z = np.empty((len(G), Y.shape[1]))', *(f'    Z[{j}] = v{value}' for j, value in enumerate(values)),
            *(f'    G[{j}, {row}] = v{value}' for (j, row), value in slopes.items()), '    return Z, G']
    part = ReactionIR(tuple(graph.nodes), (), tuple(values), _EMPTY_MAPPING)
    scope = dict(_KERNEL_SCOPE)
    source = _emit_kernel(part, 'arguments', keys, (*values, *slopes.values()), [f'    G = np.zeros({shape})', *tail])
    exec(compile(source, '<pml-reactions-thresholds>', 'exec'), scope)
    return scope['arguments']


def _compile_kernels(ir, keys):
    rhs, split, rhs_tail, jac_roots, jac_tail, scope = _kernel_parts(ir)
    rate_items = ', '.join(f'np.broadcast_to(v{i}, (Y.shape[1],))' for i in ir.rates)
    if ir.ph_root is not None:
        rate_items = ', '.join(f'np.where(invalid_ph, np.nan, v{i})' for i in ir.rates)
    source = '\n\n'.join((
        _emit_kernel(ir, 'rhs', keys, rhs, [*rhs_tail, '    return F'], split_guards=split),
        _emit_kernel(ir, 'rhs_jac', keys, (*rhs, *jac_roots),
                     [*rhs_tail, *jac_tail, '    return F, J'], split_guards=split),
        _emit_kernel(ir, 'rates', keys, ir.rates, [f'    return [{rate_items}]'], split_guards=False),
    ))
    exec(compile(source, '<pml-reactions>', 'exec'), scope)
    rates_jvp = _compile_rates_jvp(ir, keys, split, scope)
    arguments = crossings = None
    if ir.crossings:
        # Compiled ROS3 lowers the crossing IR directly. Build the NumPy
        # kernels only when NumPy runs the crossing check, including fallback.
        @cache
        def crossing_kernels():
            return _compile_crossings(ir, keys, split, scope, (*rhs, *jac_roots), [*rhs_tail, *jac_tail])

        def arguments(Y, K):
            return crossing_kernels()['rhs_clamps'](Y, K)

        def crossings(Y, K):
            return crossing_kernels()['rhs_jac_crossings'](Y, K)

    @cache
    def own_rate(row):
        # Built only for a species that the refill test of the monolithic solver covers.
        part = ir if ir.ph_root in _reachable(ir.nodes, (rhs[row],)) else replace(ir, ph_root=None)
        rate = f'np.where(invalid_ph, np.nan, v{rhs[row]})' if part.ph_root is not None else f'v{rhs[row]}'
        kernel = dict(scope)
        exec(compile(_emit_kernel(part, 'own_rate', keys, (rhs[row],), [f'    return {rate}'], split_guards=split),
                     '<pml-own-rate>', 'exec'), kernel)
        return kernel['own_rate']

    return source, scope['rhs'], scope['rhs_jac'], scope['rates'], rates_jvp, own_rate, arguments, crossings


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
    _rates_jvp: object
    _own_rate: object
    _rhs_clamps: object = None
    _rhs_jac_crossings: object = None
    switch_kernels: object = None  # (with ramps) -> kernels by name
    _switch_arguments: object = None
    compare_kernels: object = None  # () -> the values of the comparisons, and high - low of the smooth ones with slopes

    @property
    def crossings(self):
        return self.ir.crossings

    def rhs_clamps(self, Y, C, nodes):
        return self._evaluate(self._rhs_clamps, Y, C, nodes)

    def rhs_jac_crossings(self, Y, C, nodes):
        return self._evaluate(self._rhs_jac_crossings, Y, C, nodes)

    def __deepcopy__(self, memo):
        return self

    def _evaluate(self, kernel, Y, C, nodes):
        bound = tuple(_constant_at(C[key], nodes, self.size) for key in self.constant_names)
        with np.errstate(all='ignore'):
            return kernel(Y, bound)

    def own_rate(self, row, Y, C, nodes):
        """Return the rate of one species, without the rest of the network."""
        rate = np.asarray(self._evaluate(self._own_rate(row), Y, C, nodes), dtype=np.float64)
        return np.broadcast_to(rate, (Y.shape[1],))

    def evaluate(self, kernel, Y, C, nodes, *more):
        bound = tuple(_constant_at(C[key], nodes, self.size) for key in self.constant_names)
        with np.errstate(all='ignore'):
            return kernel(Y, bound, *more)

    def switch_arguments(self, Y, C, nodes):
        """Return high - low of each switch and its slopes: (switch, node) and (switch, species, node)."""
        return self._evaluate(self._switch_arguments(), Y, C, nodes)

    def rhs(self, Y, C, nodes):
        return self._evaluate(self._rhs, Y, C, nodes)

    def rhs_jac(self, Y, C, nodes):
        return self._evaluate(self._rhs_jac, Y, C, nodes)

    def rates(self, Y, C, nodes):
        return self._evaluate(self._rates, Y, C, nodes)

    def rates_jvp(self, Y, V, C, nodes):
        bound = tuple(_constant_at(C[key], nodes, self.size) for key in self.constant_names)
        with np.errstate(all='ignore'):
            return self._rates_jvp(Y, V, bound)


    def _limit_time(self, row, limits):
        return _LimitedTimeProgram(**vars(self), time_row=row, time_limits=limits)


@dataclass(frozen=True)
class _LimitedTimeProgram(ReactionProgram):
    time_row: int = -1
    time_limits: tuple = (-math.inf, math.inf)

    def _read_time(self, state):
        effective = state.copy()
        np.clip(state[self.time_row], *self.time_limits, out=effective[self.time_row])
        return effective

    def _evaluate(self, kernel, Y, C, nodes):
        return super()._evaluate(kernel, self._read_time(Y), C, nodes)

    def evaluate(self, kernel, Y, C, nodes, *more):
        return super().evaluate(kernel, self._read_time(Y), C, nodes, *more)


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


def _bind_implicit_ph(graph, bindings, structure, raw):
    params = tuple(bindings[name] for name in structure.keys)
    root = graph.add('ph', *(raw[row] for row, _, _ in structure.components),
                     *params, payload=structure)
    bindings['pH'] = root
    pkw, m = params[:2]
    base = graph.lit(10.0)
    hydrogen, hydroxide = structure.water
    if hydrogen is not None:
        bindings[hydrogen] = graph.add('div', graph.add('pow', base, graph.add('neg', root)), m)
    if hydroxide is not None:
        bindings[hydroxide] = graph.add('div', graph.add('pow', base, graph.add('sub', root, pkw)), m)
    for a, (_, z, names) in enumerate(structure.components):
        acid_params = (bindings[key] for key in _implicit_ph.acid_keys(a, names))
        args = (root, *acid_params)
        for k, name in enumerate(names):
            bindings[name] = graph.add('ph_alpha', *args, payload=(a, k, z))
    return root


def _species_bindings(graph, species, allow_negative, plan):
    bindings, seeds, raw = {}, {}, []
    for i, name in enumerate(species):
        node = graph.add('species', payload=i)
        raw.append(node)
        lo = -_CLIP_MAX if name in allow_negative else 0.0 if name in plan.zero else _CLIP_MIN
        index = graph.add('clip', node, payload=(lo, _CLIP_MAX))
        bindings[name] = index
        seeds[index] = (i, 0)
        alias = plan.aliases.get(name)
        if alias is not None:
            low = desolver._TRACE if name in plan.low else _CLIP_MIN
            positive = graph.add('clip', node, payload=(low, _CLIP_MAX))
            bindings[alias] = positive
            seeds[positive] = (i, 1)
    return bindings, seeds, raw


def _lower_rates(graph, bindings, assigned, plan, rates, non_negative_rates):
    rate_ids = []
    for name, expr in plan.rates.items():
        orig = plan.origins.get(name, name)
        value = _lower(
            graph, bindings, assigned, 'rates', orig, expr, display=rates[orig], origins=plan.origins)
        bindings[name] = graph.add('relu', value) if non_negative_rates else value
        if name in rates:
            rate_ids.append(bindings[name])
    return rate_ids


def _crossing_jacobians(graph, seeds, outputs, rate_ids, ph_root, raw, closed, two_lists):
    tangents = _Tangents(graph, closed)
    plan = tangents._crossing_plan(outputs, rate_ids, two_lists) if _CROSSING_CONTROL else ()
    arguments = [clamp[1] for clamps in plan for clamp in clamps]
    # Share the Jacobian's derivative operations and kink decisions. Casting
    # a seed early can change integer arithmetic before the binary64 store.
    jacobian, rates = tangents.jacobian(seeds, outputs, ph_root, extra_outputs=[*rate_ids, *arguments])
    rate_jac, gradients = {}, {}
    offset = len(rate_ids)
    for (row, column), derivative in rates.items():
        if row < offset:
            rate_jac[row, column] = derivative
        else:
            gradients.setdefault(row - offset, []).append((column, derivative))
    crossings, lists = _pack_crossing_lists(graph, outputs, raw, plan, gradients)
    return jacobian, rate_jac, crossings, lists


def _pack_crossing_lists(graph, outputs, raw, plan, gradients):
    crossings, ranges, offset = (), [], 0
    for clamps in plan:
        rows = _crossing_rows(graph, outputs, raw, clamps,
                              (gradients.get(i) for i in range(offset, offset + len(clamps))))
        offset += len(clamps)
        if rows and rows != crossings:
            ranges.append((len(crossings), len(crossings) + len(rows)))
            crossings += rows
    return crossings, tuple(ranges)


def _crossing_rows(graph, outputs, raw, clamps, gradients):
    # A clamp without a gradient cannot switch in the linear model.
    watched = [(clamp, tuple(gradient)) for clamp, gradient in zip(clamps, gradients) if gradient]
    if not watched:
        return ()
    feeds = _Tangents(graph).crossing_feeds(outputs, tuple(clamp for clamp, _ in watched), raw[0])
    # Predicate-only uses have no feed derivative.
    return tuple((clamp[1], gradient, tuple(feed)) for (clamp, gradient), feed in zip(watched, feeds) if feed)


def _curved_rows(nodes, crossings):
    # The gradient of a curved argument reads the state. The choice of a where() branch alone does not count.
    values = [(op, args[1:] if op == 'where' else args) for op, args, _ in nodes]
    return tuple(row for row, (_, gradient, _) in enumerate(crossings)
                 if any(values[index][0] in ('species', 'ph')
                        for index in _reachable(values, [slope for _, slope in gradient])))


def _bind_reaction_inputs(graph, bindings, keys, implicit_ph, raw, plan, functions):
    clipped = dict(bindings)
    for name in keys:
        bindings[name] = graph.add('const', payload=name)
    ph_root = None if implicit_ph is None else _bind_implicit_ph(graph, bindings, implicit_ph, raw)
    for name, alias in plan.aliases.items():
        if bindings[name] != clipped[name]:
            bindings[alias] = bindings[name]
    assigned = bindings.keys() | plan.functions.keys() | plan.rates.keys()
    functions_map = {} if functions is None else functions
    for name, expr in _ordered_functions(plan.functions):
        orig = plan.origins.get(name, name)
        bindings[name] = _lower(
            graph, bindings, assigned, 'functions', orig, expr,
            display=functions_map[orig], origins=plan.origins)
    return ph_root, assigned


def _build_ir(species, functions, keys, rates, dcdt, non_negative_rates, allow_negative,
              implicit_ph=None, zero_floor=(), closed=(), two_lists=False):
    effective_zero = frozenset(zero_floor) - frozenset(allow_negative) if zero_floor else ()
    plan = _argument_floor.plan(species, keys, functions, rates, dcdt, effective_zero)
    graph = _Graph()
    bindings, seeds, raw = _species_bindings(graph, species, allow_negative, plan)
    ph_root, assigned = _bind_reaction_inputs(graph, bindings, keys, implicit_ph, raw, plan, functions)
    rate_ids = _lower_rates(graph, bindings, assigned, plan, rates, non_negative_rates)
    outputs = tuple(
        _lower(graph, bindings, assigned, 'dcdt', name, plan.dcdt[name],
               display=dcdt[name], origins=plan.origins)
        for name in species)
    switches, found = (), ()
    if not two_lists:
        switches, *found = _switches.find(graph, outputs, _reachable, _Tangents(graph)._is_bool)
    jacobian, rate_jac, crossings, lists = _crossing_jacobians(
        graph, seeds, outputs, rate_ids, ph_root, raw, closed, two_lists)
    return ReactionIR(tuple(graph.nodes), tuple(rate_ids), outputs,
                      MappingProxyType(jacobian), ph_root, MappingProxyType(rate_jac), crossings,
                      _curved_rows(graph.nodes, crossings), lists, switches, _EMPTY_MAPPING, *found), seeds


def compile_reactions(species, functions, constants, rates, dcdt, *, N,
                      non_negative_rates=True, allow_negative=(), implicit_ph=None, zero_floor=(), closed=(),
                      two_lists=False):
    """Compile the model structure. Constant values are checked at integration time.

    Rates have no slope in the ``closed`` species where these are exactly 0.
    With ``two_lists`` (monolithic coupling), the program can have two crossing lists:
    first the list that ROS3 uses, then a wider one with automatic and hand-written clamps.
    """
    desolver._validate_dcdt_species(species, dcdt)
    keys = tuple(sorted(constants))
    closed = {i for i, name in enumerate(species) if name in closed}
    ir, seeds = _build_ir(species, functions, keys, rates, dcdt, non_negative_rates, allow_negative, implicit_ph,
                          zero_floor, closed, two_lists)
    program = ReactionProgram(ir, keys, N, *_compile_kernels(ir, keys))
    if not ir.switches:
        return program

    @cache
    def switch_kernels(ramps):
        return _compile_switch_kernels(replace(ir, forced=_switches.forced(ir.switches)) if ramps else ir, keys)

    @cache
    def switch_arguments():
        return _compile_switch_arguments(ir.nodes, seeds, closed, ir.switches, keys)

    @cache
    def compare_kernels():
        smooth = [_switches.Switch(*ir.nodes[i][1], (), ()) for i in ir.smooth]
        return _compile_compare_values(ir, keys), _compile_switch_arguments(ir.nodes, seeds, closed, smooth, keys)

    return replace(program, switch_kernels=switch_kernels, _switch_arguments=switch_arguments,
                   compare_kernels=compare_kernels)
