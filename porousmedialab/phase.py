"""Private carrier planning and expression rewriting for phase-aware rates."""

import ast
import re

import numpy as np

from porousmedialab.dotdict import DotDict


PHASES = ('aqueous', 'solid')
_AQUEOUS = ('phase', 'aqueous')
_SOLID = ('phase', 'solid')


class RateExpressions(DotDict):
    """Keep declarations attached to rates registered through add_rate()."""

    def __init__(self, expressions=(), basis=None):
        super().__init__(expressions)
        self.__dict__['_basis'] = {} if basis is None else dict(basis)

    def __reduce__(self):
        return type(self), (dict(self), self._basis)

    def declare(self, name, expression, basis):
        super().__setitem__(name, expression)
        if basis is None:
            self._basis.pop(name, None)
        else:
            self._basis[name] = basis

    def __setitem__(self, name, expression):
        self.declare(name, expression, None)

    __setattr__ = __setitem__

    def __delitem__(self, name):
        super().__delitem__(name)
        self._basis.pop(name, None)

    __delattr__ = __delitem__

    def update(self, *args, **kwargs):
        for name, expression in dict(*args, **kwargs).items():
            self[name] = expression

    def __ior__(self, other):
        self.update(other)
        return self

    def clear(self):
        super().clear()
        self._basis.clear()

    def pop(self, name, *default):
        expression = super().pop(name, *default)
        self._basis.pop(name, None)
        return expression

    def popitem(self):
        name, expression = super().popitem()
        self._basis.pop(name, None)
        return name, expression


def validate_shared_theta(name, phase, theta, first, reference):
    if not np.array_equal(theta, reference):
        raise ValueError(f"Species {name!r} has phase {phase!r} but its theta differs from "
                         f"{first!r}; species of one phase share theta")


def solid_density(value, n):
    message = f"density must be a positive finite scalar or a length-N array (N={n})"
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in 'iuf' or raw.shape not in ((), (n,)):
            raise ValueError(message)
        density = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(message) from error
    if not np.all(np.isfinite(density) & (density > 0)):
        raise ValueError(message)
    density.flags.writeable = False
    return density


def phase_anchors(species):
    anchors = {}
    for name, entry in species.items():
        phase = entry.get('phase')
        if phase is None:
            continue
        first = anchors.setdefault(phase, name)
        if first != name:
            validate_shared_theta(name, phase, entry['theta'], first, species[first]['theta'])
    return anchors


def carrier_token(name, species):
    if species.get('density') is not None:
        return 'mass', name
    if species.get('phase') is not None:
        return 'phase', species['phase']
    return 'species', name


def _rate_names(tree, rates):
    names = (node.id for node in ast.walk(tree) if isinstance(node, ast.Name))
    return dict.fromkeys(name for name in names if name in rates)


def _linear_children(node, rates):
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return (node.operand,)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return node.left, node.right
        if isinstance(node.op, ast.Div):
            return (node.left,)
        if isinstance(node.op, ast.Mult):
            if not _rate_names(node.left, rates) or not _rate_names(node.right, rates):
                return node.left, node.right
    return ()


def _check_linearity(node, rates, linear=True):
    """Return the first converted rate used in a nonlinear position."""
    if isinstance(node, ast.Name) and not linear and node.id in rates:
        return node.id
    allowed = _linear_children(node, rates) if linear else ()
    for child in ast.iter_child_nodes(node):
        violation = _check_linearity(child, rates, child in allowed)
        if violation is not None:
            return violation
    return None


class _ConvertRates(ast.NodeTransformer):
    def __init__(self, actions):
        self.actions = actions

    def visit_Name(self, node):
        if node.id not in self.actions:
            return node
        op, factor = self.actions[node.id]
        return ast.BinOp(left=node, op=op(), right=ast.Name(id=factor, ctx=ast.Load()))


def _conversion(source, target):
    if (source, target) == (_AQUEOUS, _SOLID):
        return ast.Div, '_pml_F', (_SOLID, _AQUEOUS)
    if (source, target) == (_SOLID, _AQUEOUS):
        return ast.Mult, '_pml_F', (_SOLID, _AQUEOUS)
    return ast.Mult, f'_pml_Q_{source[1]}__{target[1]}', (source, target)


def _actions(name, rates, tokens, anchors, bound, factors):
    target = tokens[name]
    actions = {}
    for rate, basis in rates.items():
        source = ('phase', basis) if basis in PHASES else tokens[basis]
        if source == target:
            continue
        if source[0] == 'phase' and source[1] not in anchors:
            raise ValueError(f"Rate {rate!r} is declared per={basis!r} but no species has phase={basis!r}. "
                             "Declare phases with add_species(..., phase=...) or use add_rate(..., per=None)")
        if not bound.isdisjoint((name, target, basis, source)):
            raise ValueError(f"Rate {rate!r} conversion for dcdt[{name!r}] cannot involve "
                             "a species bound to ColumnWaterFlow")
        op, factor, pair = _conversion(source, target)
        if factors.setdefault(factor, pair) != pair:
            raise ValueError(f"Generated phase factor {factor!r} has conflicting carriers")
        actions[rate] = op, factor
    return actions


def _rate_names_in_order(tree, basis):
    names = sorted((node for node in ast.walk(tree) if isinstance(node, ast.Name)),
                   key=lambda node: (node.lineno, node.col_offset))
    return {node.id: basis[node.id] for node in names if node.id in basis}


def _rewrite(name, expression, basis, actions, tree):
    violation = _check_linearity(tree.body, actions)
    if violation is not None:
        raise ValueError(f"Rate {violation!r} (per={basis[violation]!r}) must enter dcdt[{name!r}] "
                         f"linearly (c*R, R/c, sums); got {expression!r}")
    return ast.unparse(_ConvertRates(actions).visit(tree))


def phase_plan(dcdt, basis, tokens, anchors, bound):
    """Return compiled derivatives and their factors' numerator and denominator tokens."""
    rewritten = {}
    factors = {}
    referenced = False
    for name in tokens:
        expression = dcdt.get(name)
        if not basis.keys() & set(re.findall(r'\b\w+\b', str(expression))):
            continue
        tree = ast.parse(str(expression).strip(), mode='eval')
        rates = _rate_names_in_order(tree, basis)
        referenced |= bool(rates)
        actions = _actions(name, rates, tokens, anchors, bound, factors)
        if actions:
            rewritten[name] = _rewrite(name, expression, basis, actions, tree)
    if referenced and all(phase in anchors for phase in PHASES):
        factors.setdefault('_pml_F', (_SOLID, _AQUEOUS))
    return ({**dcdt, **rewritten} if rewritten else dcdt), factors
