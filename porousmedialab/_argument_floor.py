"""Choose the argument floor of each species occurrence.

Reactions read a species as ``max(y, 0)`` where the value and first derivative
stay finite at zero (sums, products, numerators, powers with a literal exponent
0 or >= 1, exp, abs, where branches). Comparisons and divisors that stay above
zero without the species, as ``K + C``, read ``max(y, 1e-75)``.
Singular positions (log/log10/sqrt arguments, other divisors, other power bases,
other calls) read ``max(y, 1e-16)``. If a species has one, its comparisons and
divisors read 1e-16 too, and a 'clip' species reads 1e-16 in the whole model.
Species that a comparison weighs against each other or adds, as ``A > B`` or ``A + B > K``, get the same decision.
"""

import ast
from dataclasses import dataclass, field
import functools
import math

import numpy as np

# Private switch for A/B checks. False restores the single positive floor.
_ZERO_FLOOR = True
_GUARD = 1e-15  # the largest number that counts as a guard against a division by zero
_REGULAR_CALLS = frozenset(('exp', 'sin', 'cos', 'tan', 'abs'))
# The functions that need no np prefix.
_MATH = {name: getattr(np, name) for name in (*_REGULAR_CALLS, 'absolute', 'log', 'log10', 'sqrt', 'where')}
_NEVER_NEGATIVE = frozenset(('exp', 'abs', 'absolute', 'sqrt'))
_UNSAFE_NODES = (
    ast.Lambda, ast.NamedExpr, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Starred,
)


@dataclass(frozen=True)
class FloorPlan:
    """Rewritten expressions and the positive-floor aliases they read."""

    zero: frozenset
    dependent: frozenset
    aliases: dict
    functions: dict
    rates: dict
    dcdt: dict
    origins: dict = field(default_factory=dict)
    low: frozenset = frozenset()


def _regular_exponent(node):
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if not isinstance(node, ast.Constant) or type(node.value) not in (int, float):
        return False
    try:
        value = float(sign * node.value)
    except OverflowError:
        return False
    return math.isfinite(value) and (value == 0 or value >= 1)


def _products(left, right):
    return frozenset(a * b for a in left for b in right)


def _call_name(func, assigned):
    if isinstance(func, ast.Name) and func.id not in assigned:
        return func.id
    if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
            and func.value.id == 'np' and 'np' not in assigned):
        return 'abs' if func.attr == 'absolute' else func.attr
    raise ValueError('unsupported or shadowed callee')


def _parse(expressions):
    return {name: ast.parse(str(expression).strip(), mode='eval').body for name, expression in expressions.items()}


def _leaf_signs(node, constants):
    if not isinstance(node, ast.Name):
        return frozenset(() if getattr(node, 'value', None) == 0 else (1,))
    if node.id not in constants:
        return frozenset((1,))
    value = constants[node.id]
    if isinstance(value, (np.ndarray, np.generic)):
        real = value.dtype.kind in 'biuf'
    else:
        real = isinstance(value, (int, float))
    if not real:
        return frozenset((-1, 1))
    if np.all(value >= 0):
        return frozenset((1,)) if np.any(value > 0) else frozenset()
    if np.all(value <= 0):
        return frozenset((-1,))
    return frozenset((-1, 1))  # Mixed signs or NaN.


class _Reads:
    """Find the species that an expression reads, and those that it reads in a singular position."""

    def __init__(self, species, functions, rates, constants=None, *, clamped=True, signed=frozenset()):
        self.species, self.functions, self.signed = species, _parse(functions), signed
        self.definitions = {**_parse(rates), **self.functions}
        self.constants = {} if constants is None else constants
        self.clamped_rates = rates.keys() - functions.keys() if clamped else frozenset()
        # One visit for each part of an expression, or the work doubles with every nested function.
        for name in ('names', 'number', 'vanishing', 'signs', 'weighs', 'singular'):
            setattr(self, name, functools.cache(getattr(self, name)))

    def names(self, node):
        return frozenset().union(*(
            self.names(self.definitions[item.id]) if item.id in self.definitions else self.species & {item.id}
            for item in ast.walk(node) if isinstance(item, ast.Name)))

    def number(self, node):
        """Return the value of a number such as 1e-20, np.finfo(float).tiny or a function of numbers, or None."""
        names = {item.id for item in ast.walk(node) if isinstance(item, ast.Name)} - {'np', *_MATH}
        attributes = {item.attr for item in ast.walk(node) if isinstance(item, ast.Attribute)}
        try:
            values = {name: self.number(self.definitions[name]) for name in names}
            if 'random' in attributes or any(value is None for value in values.values()):
                return None
            with np.errstate(all='ignore'):
                value = eval(ast.unparse(node), {'__builtins__': {}, 'np': np, **_MATH}, values)
            float(value + 0)  # only a check, because it changes 10**18 + 1. '5' is not a number
            return value
        except Exception:  # not a number
            return None

    def vanishing(self, node, sure=False):
        """Return the species without which ``node`` can be zero, or without which it is zero if ``sure``."""
        if isinstance(node, ast.Name) and node.id in self.definitions:
            tree = self.definitions[node.id]
            return self.vanishing(tree, sure) - (self.singular(tree) if sure else frozenset())
        if not sure and (value := self.number(node)) is not None:
            return frozenset(('',) if abs(value) <= _GUARD else ())  # C + 1e-20 is zero too. No species has this name
        op = getattr(node, 'op', None)
        if isinstance(op, (ast.Add, ast.Sub) if sure else ast.Add):
            left, right = self.vanishing(node.left, sure), self.vanishing(node.right, sure)
            if sure:
                return left & right
            return left | right if left and right else frozenset()  # A + B can be zero, K + C cannot
        if isinstance(op, ast.Mult):
            return self.vanishing(node.left, sure) | self.vanishing(node.right, sure)
        if isinstance(op, (ast.Pow, ast.Div)):
            return self.vanishing(node.left, sure)
        if isinstance(op, (ast.USub, ast.UAdd)):
            return self.vanishing(node.operand, sure)
        if sure and isinstance(node, ast.Call) and len(node.args) == 3:  # where(test, mu * C, 0)
            return self.vanishing(node.args[1], True) & self.vanishing(node.args[2], True)
        if sure and not _leaf_signs(node, self.constants):
            return self.species
        return self.names(node) if not sure or isinstance(node, ast.Name) else frozenset()

    def signs(self, node):
        """Return the signs that the terms of ``node`` have. A clamped rate has no negative values."""
        op = getattr(node, 'op', None)
        if isinstance(op, (ast.USub, ast.UAdd)):
            return _products(self.signs(node.operand), (-1 if isinstance(op, ast.USub) else 1,))
        if isinstance(op, (ast.Mult, ast.Div)):
            return _products(self.signs(node.left), self.signs(node.right))
        if isinstance(op, (ast.Add, ast.Sub)):
            return self.signs(node.left) | _products(self.signs(node.right), (-1 if isinstance(op, ast.Sub) else 1,))
        if definition := self.definitions.get(getattr(node, 'id', None)):
            signs = self.signs(definition)
            return signs & {1} if node.id in self.clamped_rates else signs
        return self._other_signs(node, op)

    def _other_signs(self, node, op):
        if isinstance(node, (ast.Name, ast.Constant)):
            return frozenset((-1, 1)) if getattr(node, 'id', None) in self.signed else _leaf_signs(node, self.constants)
        if isinstance(node, ast.BoolOp):  # 'and' and 'or' return one of their operands
            return frozenset().union(*map(self.signs, node.values))
        if isinstance(node, ast.Call):
            return self._call_signs(node)
        if isinstance(op, ast.Pow):
            return frozenset((1,) if self._nonnegative_power(node) else (-1, 1))
        if isinstance(node, ast.Compare) or isinstance(op, ast.Not):
            return frozenset((1,))
        return self._numeric_signs(node)

    def _call_signs(self, node):
        try:
            name = _call_name(node.func, self.definitions)
        except ValueError:
            return frozenset((-1, 1))
        if name == 'where' and len(node.args) == 3:
            return self.signs(node.args[1]) | self.signs(node.args[2])
        if name in _NEVER_NEGATIVE:
            return frozenset((1,))
        return self._numeric_signs(node)

    def _numeric_signs(self, node):
        # The numeric evaluator does not apply the rate clamp.
        if any(isinstance(part, ast.Name) and part.id in self.definitions for part in ast.walk(node)):
            return frozenset((-1, 1))
        value = self.number(node)
        return frozenset((1,) if value is not None and value >= 0 else (-1, 1))

    def _nonnegative_power(self, node):
        # Only an odd whole exponent preserves the sign of a negative base.
        if -1 not in self.signs(node.left):
            return True
        exponent = node.right
        if isinstance(exponent, ast.Name):
            power = None if exponent.id in self.definitions else self.constants.get(exponent.id)
        elif isinstance(exponent, ast.UnaryOp) and isinstance(exponent.operand, ast.Constant):
            power = self.number(exponent)
        else:
            power = getattr(exponent, 'value', None)
        return (isinstance(power, (int, float, np.integer, np.floating))
                and -math.inf < power < math.inf and power % 2 != 1)

    def weighs(self, node):
        """Return whether ``node`` weighs species against each other, as ``A > B`` or ``A + w * B``, not ``A * B``."""
        if isinstance(node, ast.Name):
            return node.id in self.definitions and self.weighs(self.definitions[node.id])
        mixed = sum(bool(self.names(part)) for part in ast.iter_child_nodes(node)) > 1
        if isinstance(getattr(node, 'op', None), ast.Mult):
            mixed = mixed and bool(self.singular(node))  # A * (1 / B) is A / B
        return mixed or any(map(self.weighs, ast.iter_child_nodes(node)))

    def singular(self, node):
        if isinstance(node, ast.Name):
            return self.singular(self.definitions[node.id]) if node.id in self.definitions else frozenset()
        found, op = frozenset().union(*map(self.singular, ast.iter_child_nodes(node))), getattr(node, 'op', None)
        if isinstance(op, ast.Div):
            return found | self.vanishing(node.right) & self.species
        if isinstance(op, ast.Pow) and not _regular_exponent(node.right):
            return found | self.names(node.left)
        return self.names(node) if self.irregular(node, op) else found

    def irregular(self, node, op):
        """Return whether every species in ``node`` is in a singular position, as in ``C % 2`` or ``C > 1e-20``."""
        if isinstance(node, ast.Compare):
            return any(0 < (self.number(side) or 0) <= _GUARD for side in (node.left, *node.comparators))
        if isinstance(node, ast.Call):
            return _call_name(node.func, ()) not in _REGULAR_CALLS | {'where'}
        return isinstance(node, (ast.BoolOp, ast.IfExp, ast.Subscript)) or isinstance(op, (ast.Mod, ast.FloorDiv))


@functools.lru_cache(maxsize=64)
def singular_species(species, functions, rates, dcdt):
    """Return the ``species`` with a singular position in ``rates`` or ``dcdt``, or all if a term is unclear."""
    try:
        reads = _Reads(species, dict(functions), dict(rates))
        terms = [*_parse(dict(rates)).values(), *_parse(dict(dcdt)).values()]
        singular = frozenset().union(*map(reads.singular, terms))
        # Two absent species are equal only if both read the same value.
        weighed = [reads.names(node) for tree in (*terms, *reads.functions.values()) for node in ast.walk(tree)
                   if isinstance(node, ast.Compare) and reads.weighs(node)]
        for _ in weighed:  # A > B and B > C link three species
            singular = singular.union(*(group for group in weighed if group & singular))
        return singular
    except (SyntaxError, ValueError, RecursionError):
        return species


@functools.lru_cache(maxsize=64)
def zero_floor_species(policies, constants, functions, rates, dcdt):
    """Return the species that a program reads at max(y, 0). The storage of ``'clip'`` species must follow this.

    A ``'clip'`` species with a singular position is not one of them. The set is empty if ``plan`` keeps the old
    reads, for example because a constant and a rate have the same name, or a rate is named ``sqrt``.
    """
    singular = singular_species(frozenset(name for name, _ in policies), functions, rates, dcdt)
    zero = [name for name, policy in policies if policy == 'raise' or policy == 'clip' and name not in singular]
    return plan([name for name, _ in policies], dict(constants), *map(dict, (functions, rates, dcdt)), zero).zero


class _Rewrite(ast.NodeTransformer):
    def __init__(self, targets, assigned, singular):
        self.targets, self.assigned, self.singular, self.hits = targets, assigned, singular, set()

    def _in(self, node, singular):
        saved = self.singular
        self.singular = saved or singular
        try:
            return self.visit(node)
        finally:
            self.singular = saved

    def visit_Name(self, node):
        if self.singular and node.id in self.targets and isinstance(node.ctx, ast.Load):
            self.hits.add(node.id)
            return ast.copy_location(ast.Name(self.targets[node.id], ast.Load()), node)
        return node

    def visit_BinOp(self, node):
        if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            left = right = False
        elif isinstance(node.op, ast.Div):
            left, right = False, True
        elif isinstance(node.op, ast.Pow):
            left, right = not _regular_exponent(node.right), False
        else:
            left = right = True
        node.left, node.right = self._in(node.left, left), self._in(node.right, right)
        return node

    def visit_UnaryOp(self, node):
        node.operand = self._in(node.operand, not isinstance(node.op, (ast.USub, ast.UAdd)))
        return node

    def visit_Call(self, node):
        name = _call_name(node.func, self.assigned)
        if name in _REGULAR_CALLS and len(node.args) == 1 and not node.keywords:
            node.args = [self._in(node.args[0], False)]
        elif name == 'where' and len(node.args) == 3 and not node.keywords:
            cond, yes, no = node.args
            node.args = [self._in(cond, True), self._in(yes, False), self._in(no, False)]
        else:
            node.args = [self._in(arg, True) for arg in node.args]
            node.keywords = [self._in(kw, True) for kw in node.keywords]
        return node

    def generic_visit(self, node):
        saved = self.singular
        self.singular = True
        try:
            return super().generic_visit(node)
        finally:
            self.singular = saved


def _rewrite(expression, targets, assigned, singular=False):
    """Return (source, names replaced) for one expression."""
    tree = ast.parse(str(expression).strip(), mode='eval')
    if any(isinstance(node, _UNSAFE_NODES) for node in ast.walk(tree)):
        raise ValueError('unsupported lexical construct')
    rewrite = _Rewrite(targets, assigned, singular)
    body = rewrite._in(tree.body, singular)
    return (ast.unparse(body), rewrite.hits) if rewrite.hits else (str(expression), rewrite.hits)


def _names(expression):
    tree = ast.parse(str(expression).strip(), mode='eval')
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


def _alias_prefix(used):
    prefix = '_pml_pos_'
    while any(name.startswith(prefix) for name in used):
        prefix += '_'
    return prefix


def _is_numeric_constant(value):
    return (isinstance(value, (int, float, complex, np.number, np.bool_, np.ndarray))
            and not isinstance(value, np.timedelta64))


def _expression_constants(constants):
    if not hasattr(constants, 'items'):
        return {}
    return {
        name: str(value)
        for name, value in constants.items()
        if value is not None and not _is_numeric_constant(value)
    }


def _dependent_names(floored, expr_constants, ordered_functions, rates):
    dependent = set(floored)
    for group in (expr_constants.items(), ordered_functions, rates.items()):
        for name, expression in group:
            if _names(expression) & dependent:
                dependent.add(name)
    return dependent


def _rewrite_mapping(mapping, targets, assigned):
    rewritten, hits = {}, set()
    for name, expression in mapping.items():
        rewritten[name], expr_hits = _rewrite(expression, targets, assigned)
        hits |= expr_hits
    return rewritten, hits


def _singular_variants(needed, floored, expr_constants, functions, rates, targets, assigned):
    variants = {}
    pending = sorted(needed - floored)
    while pending:
        name = pending.pop()
        if name in variants:
            continue
        if name in expr_constants:
            raise ValueError('singular constant expression')
        source = functions[name] if name in functions else rates[name]
        variants[name], hits = _rewrite(source, targets, assigned, singular=True)
        needed |= hits
        pending.extend(sorted(hits - floored - variants.keys()))
    return variants


def _attach_variants(new_functions, new_rates, variants, targets):
    origins = {}
    for name in list(new_functions):
        if name in variants:
            alias = targets[name]
            new_functions[alias] = variants[name]
            origins[alias] = name
    ordered_rates = {}
    for name, expression in new_rates.items():
        ordered_rates[name] = expression
        if name in variants:
            alias = targets[name]
            ordered_rates[alias] = variants[name]
            origins[alias] = name
    return new_functions, ordered_rates, origins


def grown_from_itself(species, functions, rates, dcdt, *, constants=None, clamped=True, signed=frozenset()):
    """Return the ``species`` that have a source, but whose ``dcdt`` is zero without them, as in ``mu * B``."""
    try:
        reads = _Reads(species, functions, rates, constants, clamped=clamped, signed=signed)
        return [name for name, term in _parse(dcdt).items() if name in species and 1 in reads.signs(term)
                and name in reads.vanishing(term, True) - reads.singular(term)]
    except (SyntaxError, ValueError, RecursionError):
        return []


def plan(species, constants, functions, rates, dcdt, zero_floor=()):
    """Split occurrences of the ``zero_floor`` species between the two floors."""
    from porousmedialab import desolver
    functions = {} if functions is None else functions
    floored = frozenset(species).intersection(zero_floor) if (_ZERO_FLOOR and zero_floor) else frozenset()
    if not floored:
        return FloorPlan(frozenset(), frozenset(), {}, dict(functions), dict(rates), dict(dcdt))
    groups = (set(species), set(constants), set(functions), set(rates))
    assigned = set().union(*groups)
    legacy = FloorPlan(frozenset(), frozenset(), {}, dict(functions), dict(rates), dict(dcdt))
    if sum(map(len, groups)) != len(assigned) or assigned & {'np', *_MATH}:  # what a name means must be clear
        return legacy
    try:
        expr_constants = _expression_constants(constants)
        ordered_functions = desolver._ordered_functions(functions, _deterministic=True)
        dependent = _dependent_names(floored, expr_constants, ordered_functions, rates)
        singular = singular_species(frozenset(species), *(tuple(group.items()) for group in (functions, rates, dcdt)))
        prefix = _alias_prefix(assigned)
        targets = {name: prefix + name for name in dependent}
        _, c_hits = _rewrite_mapping(expr_constants, targets, assigned)
        if c_hits:
            return legacy
        new_functions, f_hits = _rewrite_mapping(functions, targets, assigned)
        new_rates, r_hits = _rewrite_mapping(rates, targets, assigned)
        new_dcdt, d_hits = _rewrite_mapping(dcdt, targets, assigned)
        needed = f_hits | r_hits | d_hits
        variants = _singular_variants(
            needed, floored, expr_constants, functions, rates, targets, assigned)
    except (SyntaxError, ValueError, RecursionError):
        return legacy
    new_functions, ordered_rates, origins = _attach_variants(new_functions, new_rates, variants, targets)
    aliases = {name: targets[name] for name in sorted(floored & needed)}
    return FloorPlan(floored, frozenset(dependent), aliases, new_functions, ordered_rates, new_dcdt, origins,
                     floored - singular)
