"""Choose the argument floor of each 'raise' species occurrence.

A 'raise' species keeps its signed state, so reactions read it as ``max(y, 0)``
where the value and first derivative stay finite at zero (sums, products,
numerators, powers with a literal exponent 0 or >= 1, exp, abs, where branches).
Singular positions (log/log10/sqrt arguments, denominators, other power bases,
comparisons, other calls) keep ``max(y, 1e-16)`` through aliases.
"""

import ast
from dataclasses import dataclass, field
import math

import numpy as np

# Private switch for A/B checks. False restores the single positive floor.
_ZERO_FLOOR = True
_REGULAR_CALLS = frozenset(('exp', 'sin', 'cos', 'tan', 'abs'))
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


def _call_name(func, assigned):
    if isinstance(func, ast.Name) and func.id not in assigned:
        return func.id
    if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
            and func.value.id == 'np' and 'np' not in assigned):
        return 'abs' if func.attr == 'absolute' else func.attr
    raise ValueError('unsupported or shadowed callee')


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
    if sum(map(len, groups)) != len(assigned):
        return legacy
    try:
        expr_constants = _expression_constants(constants)
        ordered_functions = desolver._ordered_functions(functions, _deterministic=True)
        dependent = _dependent_names(floored, expr_constants, ordered_functions, rates)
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
    return FloorPlan(floored, frozenset(dependent), aliases, new_functions, ordered_rates, new_dcdt, origins)
