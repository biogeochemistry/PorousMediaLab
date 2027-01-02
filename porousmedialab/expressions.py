"""Check rate, dcdt and function expressions before a run."""

import ast
import difflib
import types
from contextlib import suppress
from dataclasses import dataclass
from functools import lru_cache

import numexpr as ne
import numpy as np

from porousmedialab import desolver
from porousmedialab.diagnostics import UnusedNames

# Every ODE method evaluates these functions.
PORTABLE_FUNCTIONS = frozenset(('exp', 'log', 'log10', 'sqrt', 'sin', 'cos', 'tan', 'abs', 'where'))
# Locals of the generated SciPy functions. Lab also reserves them as species names.
GENERATED_LOCALS = ('t', 'y', 'dydt', 'y_2d', 'dydt_2d', 'conc_2d')
_NAMESPACE = desolver.expression_namespace()
_GENERATED = frozenset((*GENERATED_LOCALS, *_NAMESPACE['__builtins__'],
                        *(name for name in _NAMESPACE if not name.startswith('_'))))
# numexpr evaluates these as reductions over every model node, never elementwise.
_NUMEXPR_REDUCTIONS = frozenset(('max', 'min', 'sum', 'prod'))
_NUMEXPR = frozenset(getattr(ne.expressions, 'functions', PORTABLE_FUNCTIONS)) - _NUMEXPR_REDUCTIONS
METHOD_NAMES = {
    'scipy': _GENERATED, 'scipy_sequential': _GENERATED, 'batched_stiff': _GENERATED,
    'rk4': _NUMEXPR, 'butcher5': _NUMEXPR,
}
_KINDS = 'species, constant, function or rate'


class ExpressionError(ValueError):
    """An invalid rates, dcdt or functions entry, found before integration."""

    def __init__(self, message, *, section=None, key=None, expression=None, name=None,
                 column=None, suggestions=()):
        super().__init__(message)
        self.section, self.key, self.expression = section, key, expression
        self.name, self.column, self.suggestions = name, column, tuple(suggestions)

    def __reduce__(self):
        return type(self), (str(self),), self.__dict__


class UnusedNameWarning(UserWarning):
    """Rates or constants that no rates, dcdt or functions expression references."""


@dataclass(frozen=True)
class _Entry:
    section: str
    key: str
    text: str

    @property
    def label(self):
        return f'{self.section}[{self.key!r}] = {self.text!r}'

    def error(self, detail, **context):
        return ExpressionError(f'{self.label}: {detail}', section=self.section, key=self.key,
                               expression=self.text, **context)


def _position(text, lineno, offset, *, byte_offset=False):
    """Map a position in the stripped AST input to the original expression."""
    # The parser normalizes CRLF and CR to LF. Other Unicode line separators
    # can occur inside strings and do not advance AST line numbers.
    normalized = text.replace('\r\n', '\n').replace('\r', '\n')
    lead = normalized[:len(normalized) - len(normalized.lstrip())]
    lines = normalized.strip().split('\n')
    line = lines[min(lineno, len(lines)) - 1]
    if byte_offset:
        column = len(line.encode()[:offset].decode(errors='ignore')) + 1
    else:
        end = len(line) + 1
        column = min(offset, end) if offset and offset > 0 else end
    if lineno == 1:
        column += len(lead.rsplit('\n', 1)[-1])
    return lineno + lead.count('\n'), column


def _where(lineno, column):
    return f'column {column}' if lineno == 1 else f'line {lineno}, column {column}'


def _parse(entry):
    try:
        return ast.parse(entry.text.strip(), mode='eval')
    except SyntaxError as exc:
        lineno, column = _position(entry.text, exc.lineno or 1, exc.offset)
        raise entry.error(f'invalid syntax at {_where(lineno, column)}: {exc.msg}.',
                          column=column) from None


class _NameLoads(ast.NodeVisitor):
    """Collect loads with their lexical scopes and record direct calls."""

    def __init__(self):
        self.assignments = set()
        self.scopes = (self.assignments,)
        self.loads = []
        self.calls = set()

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            self.loads.append((node, self.scopes))

    def visit_Call(self, node):
        self.calls.add(id(node.func))
        self.generic_visit(node)

    def visit_NamedExpr(self, node):
        self.assignments.add(node.target.id)
        self.visit(node.value)

    def visit_Lambda(self, node):
        args = node.args
        self.visit(args)  # Defaults are evaluated in the enclosing scope.
        outer_scopes, outer_assignments = self.scopes, self.assignments
        self.assignments = {arg.arg for arg in ast.iter_child_nodes(args)
                            if isinstance(arg, ast.arg)}
        self.scopes = (*outer_scopes, self.assignments)
        self.visit(node.body)
        self.scopes, self.assignments = outer_scopes, outer_assignments

    def _visit_comprehension(self, node):
        first, *rest = node.generators
        self.visit(first.iter)  # The first iterable is outside the implicit scope.
        targets = {part.id for generator in node.generators for part in ast.walk(generator.target)
                   if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store)}
        outer_scopes = self.scopes
        self.scopes = (*outer_scopes, targets)
        self.visit(first.target)
        for condition in first.ifs:
            self.visit(condition)
        for generator in rest:
            self.visit(generator)
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, ast.comprehension):
                self.visit(child)
        self.scopes = outer_scopes

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _visit_comprehension


def _free_names(tree):
    """Load free names in source order."""
    visitor = _NameLoads()
    visitor.visit(tree)
    loads = (node for node, scopes in visitor.loads
             if not any(node.id in scope for scope in scopes))
    return sorted(loads, key=lambda node: (node.lineno, node.col_offset)), visitor.calls


class _Checker:
    """Bind names in evaluation order: functions, then rates, then dcdt."""

    def __init__(self, values, functions, rates, method):
        self.values = frozenset(values)
        self.rates = rates
        self.method = method
        self.builtins = PORTABLE_FUNCTIONS | METHOD_NAMES.get(method, _GENERATED)
        self.model = self.values | functions.keys() | rates.keys()
        self.defined = set(self.values | functions.keys())
        self.used = set()

    def check(self, section, key, expression):
        entry = _Entry(section, key, str(expression))
        visible = self.defined
        if section == 'functions' and key not in self.values:
            # A function can reuse a same-named species or constant only.
            visible = self.defined - {key}
        tree = _parse(entry)
        free, calls = _free_names(tree)
        for node in free:
            self.used.add(node.id)
            if node.id not in visible and node.id not in self.builtins:
                raise self._error(entry, node, id(node) in calls)
        self._check_module_attributes(entry, tree, {id(node) for node in free}, visible)
        if section == 'rates':
            self.defined.add(key)

    def _check_module_attributes(self, entry, tree, free, visible):
        for node in ast.walk(tree):
            chain = []
            while isinstance(node, ast.Attribute):
                chain.append(node.attr)
                node = node.value
            if not (chain and isinstance(node, ast.Name) and id(node) in free
                    and node.id not in visible):
                continue
            value = _NAMESPACE.get(node.id)
            if not isinstance(value, types.ModuleType):
                continue
            path = node.id
            for attr in reversed(chain):
                if not hasattr(value, attr):
                    raise self._attribute_error(entry, node, value, path, attr)
                value, path = getattr(value, attr), f'{path}.{attr}'

    def _attribute_error(self, entry, node, module, path, attr):
        lineno, column = _position(entry.text, node.lineno, node.col_offset, byte_offset=True)
        public = sorted(name for name in dir(module) if not name.startswith('_'))
        suggestions = tuple(f'{path}.{name}'
                            for name in difflib.get_close_matches(attr, public, n=3))
        hint = (' Did you mean ' + ' or '.join(map(repr, suggestions)) + '?' if suggestions
                else '')
        return entry.error(f'unknown attribute {path + "." + attr!r} at {_where(lineno, column)}.'
                           f'{hint}', name=f'{path}.{attr}', column=column,
                           suggestions=suggestions)

    def _error(self, entry, node, call):
        name = node.id
        lineno, column = _position(entry.text, node.lineno, node.col_offset,
                                   byte_offset=True)
        where = _where(lineno, column)
        context = dict(name=name, column=column)
        if name in _NUMEXPR_REDUCTIONS:
            return entry.error(f'{name!r} at {where} is not supported: numexpr (rk4, butcher5) '
                               'evaluates it as a reduction over all model nodes, not '
                               'elementwise. Use where(a > b, a, b) for an elementwise maximum '
                               'or where(a < b, a, b) for a minimum.', **context)
        if name in self.rates or (name == entry.key and entry.section != 'dcdt'):
            return entry.error(f'{name!r} at {where} is used before it is defined; '
                               f'{self._order(entry, name)}', **context)
        methods = [method for method, names in METHOD_NAMES.items() if name in names]
        if methods:
            if name == 't':
                return entry.error(f"name 't' at {where} is not available with "
                                   f"ode_method={self.method!r}; 't' is not model time on any "
                                   "method; use TIME.", **context)
            listed = ', '.join(map(repr, methods))
            return entry.error(f'name {name!r} at {where} is not available with '
                               f'ode_method={self.method!r}; use ode_method {listed}.', **context)
        return self._unknown(entry, name, where, call, context)

    def _order(self, entry, name):
        if name == entry.key:
            return f'{entry.section} cannot use their own value.'
        if entry.section == 'functions':
            return 'functions are evaluated before rates and cannot use them.'
        return f'rates are evaluated in insertion order; define {name!r} before {entry.key!r}.'

    def _unknown(self, entry, name, where, call, context):
        candidates = {n for n in self.model if not n.startswith('_pml_')}
        if call:
            candidates |= self.builtins
        suggestions = tuple(difflib.get_close_matches(name, sorted(candidates), n=3))
        hint = (' Did you mean ' + ' or '.join(map(repr, suggestions)) + '?' if suggestions
                else f' It is not a {_KINDS}.')
        return entry.error(f'unknown name {name!r} at {where}.{hint}',
                           suggestions=suggestions, **context)


def _has_free_name(entry, name, *, ignore_syntax_errors=False):
    try:
        free, _ = _free_names(_parse(entry))
    except ExpressionError:
        if ignore_syntax_errors:
            return False
        raise
    return any(node.id == name for node in free)


def _unbound_use(name, values, functions, rates, dcdt=None, *, ignore_syntax_errors=False):
    """Return the first _Entry whose free *name* is not bound by the model, else None."""
    defined = set(values) | set(functions)
    for section, mapping in (('functions', functions), ('rates', rates), ('dcdt', dcdt or {})):
        for key, expression in mapping.items():
            entry = _Entry(section, key, str(expression))
            visible = defined - {key} if section == 'functions' and key not in values else defined
            if name not in visible and _has_free_name(
                    entry, name, ignore_syntax_errors=ignore_syntax_errors):
                return entry
            if section == 'rates':
                defined.add(key)
    return None


def _solver_time_use(values, functions, rates, dcdt=None):
    """First entry whose free 't' is the solver step time, not a model binding, else None."""
    return _unbound_use('t', values, functions, rates, dcdt)


def _solver_time_deprecation_message(entry):
    return (f"{entry.label}: 't' is the time since the start of the current reaction step, "
            "not model time. It is deprecated and will be removed in 5.0. Use TIME for model time.")


_INTEGER_OPERATORS = (ast.BitAnd, ast.BitOr, ast.BitXor, ast.Invert, ast.LShift, ast.RShift)
# Functions such as arctan2 can distinguish -0.0 from 0.0.
_MATH_FUNCTIONS = PORTABLE_FUNCTIONS | {
    'arccos', 'arccosh', 'arcsin', 'arcsinh', 'arctan', 'arctanh', 'ceil', 'clip', 'cosh', 'expm1',
    'floor', 'fmod', 'hypot', 'isfinite', 'isinf', 'isnan', 'log1p', 'log2', 'maximum', 'minimum',
    'round', 'sign', 'sinh', 'tanh', 'trunc',
}
_ARITHMETIC = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.IfExp, ast.Compare, ast.Name,
               ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.expr_context)


def _is_arithmetic(node, defined):
    """Numbers, names, operators and mathematical functions without an output array or a dtype."""
    match node:
        case ast.Is() | ast.IsNot():
            return False
        case ast.Call(func=ast.Name(id=name)) if name in defined:  # for example clip = np.minimum
            return False
        case ast.Constant(value=value):
            return isinstance(value, (int, float, complex))
        case ast.Attribute(value=ast.Name(id='np'), attr=name):
            return name in _MATH_FUNCTIONS or isinstance(getattr(np, name, None), float)  # np.pi
        case ast.Call(func=ast.Name(id=name) | ast.Attribute(value=ast.Name(id='np'), attr=name),
                      args=args, keywords=[]):
            inputs = 3 if name in ('where', 'clip') else getattr(getattr(np, name, None), 'nin', 1)
            return name in _MATH_FUNCTIONS and len(args) == inputs
    return isinstance(node, _ARITHMETIC)


def constant_names(constants, *, lists):
    """Classify constants as whole numbers or as outside numeric arithmetic."""
    def kind(value):
        if isinstance(value, int):
            return 'i'
        if lists or not isinstance(value, (list, tuple)):
            with suppress(ValueError):  # a list of unequal lists
                return np.asarray(value).dtype.kind
        return 'O'

    kinds = {name: kind(value) for name, value in constants.items()}
    return (frozenset(name for name in kinds if kinds[name] in 'iub'),
            frozenset(name for name in kinds if kinds[name] not in 'iubfc'))


def wide_rate_constants(constants):
    return {name: value.astype(np.int64) for name, value in constants.items()
            if isinstance(value, np.ndarray) and value.dtype.kind in 'iu' and value.dtype.itemsize < 8}


class _RatePowers:
    """Give whole powers a float base. Names map to what their expressions hold."""

    def __init__(self, names, others, defined):
        self.names, self.floats, self.others, self.defined = set(names), set(), set(others), defined

    def whole(self, node):
        match node:
            case ast.Constant(value=value):
                return isinstance(value, int)
            case ast.Name(id=name):
                return name in self.names
            case ast.Compare():
                return True
            case ast.BinOp(op=ast.Div()):
                return False
            case ast.Call(func=ast.Name(id='where'), args=[_, *arms], keywords=[]):
                return all(map(self.whole, arms))
            case ast.Call(args=args, keywords=keywords):
                return all(map(self.whole, (*args, *(kw.value for kw in keywords))))
        return all(self.whole(child) for child in ast.iter_child_nodes(node) if isinstance(child, ast.expr))

    def visit(self, node):
        """Track whether a promoted power affects the value beyond any comparison."""
        self.other |= not _is_arithmetic(node, self.defined)
        if isinstance(node, ast.Name):
            self.other |= node.id in self.others
            self.changed |= node.id in self.floats
            return node.id in self.floats
        reached = False
        for child in ast.iter_child_nodes(node):
            reached |= self.visit(child)
        if self._promote(node):
            base = node.left
            node.left = (ast.Constant(float(base.value)) if isinstance(base, ast.Constant)
                         else ast.BinOp(ast.Constant(1.0), ast.Mult(), base))
            self.changed = True
            return True
        self.other |= reached and isinstance(getattr(node, 'op', None), _INTEGER_OPERATORS)
        return reached and not isinstance(node, ast.Compare)

    def _promote(self, node):
        return (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow)
                and self.whole(node) and any(isinstance(part, ast.Name) for part in ast.walk(node)))

    def normalize(self, text, name=None):
        tree = ast.parse(str(text).strip(), mode='eval')
        self.changed = self.other = False
        reached = self.visit(tree)
        if self.changed and self.other:
            raise _NeedsWholePowers
        if name is not None:
            for names, belongs in ((self.names, self.whole(tree.body)),
                                   (self.floats, reached), (self.others, self.other)):
                if belongs:
                    names.add(name)
                else:
                    names.discard(name)
        return ast.unparse(tree.body) if self.changed else text


class _NeedsWholePowers(Exception):
    """A changed power meets a form that can need whole numbers."""


def normalize_rate_powers(whole_names, functions, rates, dcdt, others=()):
    """Give whole powers a float base, or change nothing if one of them can need whole numbers."""
    powers = _RatePowers(whole_names, others, functions.keys() | rates.keys())
    try:
        ordered = {name: powers.normalize(text, name) for name, text in desolver._ordered_functions(functions)}
        return ({name: ordered[name] for name in functions},
                {name: powers.normalize(text, name) for name, text in rates.items()},
                {name: powers.normalize(text) for name, text in dcdt.items()})
    except _NeedsWholePowers:
        return functions, rates, dcdt


def check_expressions(values, functions, rates, dcdt, method, constants):
    """Raise ExpressionError for the first invalid entry and return the unused names.

    values are names bound before any expression (species, constants and
    generated bindings). Entries are checked in evaluation order.
    """
    checker = _Checker(values, functions, rates, method)
    for section, mapping in (('functions', functions), ('rates', rates), ('dcdt', dcdt)):
        for key, expression in mapping.items():
            checker.check(section, key, expression)
    used = checker.used
    return UnusedNames(tuple(name for name in rates if name not in used),
                       tuple(name for name in constants if name not in used))


_ORDERED = (ast.Lt, ast.LtE, ast.Gt, ast.GtE)


def _names(node):
    return {entry.id for entry in ast.walk(node) if isinstance(entry, ast.Name)}


_MAX_EXPANSIONS = 1000


class _TimeDefinitions(ast.NodeTransformer):
    def __init__(self, definitions):
        self.definitions = definitions
        self.active = set()
        self.expansions = 0

    def visit_Name(self, node):
        if node.id not in self.definitions or node.id in self.active:
            return node
        self.expansions += 1
        if self.expansions > _MAX_EXPANSIONS:
            raise ValueError('definitions are nested too deeply')
        self.active.add(node.id)
        result = self.visit(ast.parse(self.definitions[node.id].strip(), mode='eval').body)
        self.active.remove(node.id)
        return result

    def visit_Call(self, node):
        node.args = [self.visit(arg) for arg in node.args]
        return node

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == 'np':
            value = getattr(np, node.attr, None)
            if type(value) is float:
                return ast.Constant(value)
        return node


def _call_name(node):
    return getattr(node.func, 'id', getattr(node.func, 'attr', None))


def _is_abs(node):
    return isinstance(node, ast.Call) and _call_name(node) == 'abs' and len(node.args) == 1


def _switches(tree, bends):
    """Yield ordered comparisons and, if asked, sign changes of abs() outside comparisons."""
    pending = [(tree, False)]
    while pending:
        node, in_comparison = pending.pop()
        if isinstance(node, ast.Compare):
            in_comparison = True
            if len(node.ops) == 1 and isinstance(node.ops[0], _ORDERED):
                yield node
        if bends and not in_comparison and _is_abs(node):
            yield ast.Compare(node.args[0], [ast.Gt()], [ast.Constant(0)])
        pending.extend((child, in_comparison) for child in reversed(list(ast.iter_child_nodes(node))))


def _linear(node):
    if 'TIME' not in _names(node) or isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.UnaryOp):
        return isinstance(node.op, (ast.UAdd, ast.USub)) and _linear(node.operand)
    if isinstance(node, ast.BinOp):
        operands = node.left, node.right
        if isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            return all(map(_linear, operands))
        if isinstance(node.op, ast.Div) and 'TIME' not in _names(node.right):
            return _linear(node.left)
    return False


def _sources(groups, clamp):
    functions, rates, _ = groups
    definitions = dict(functions)
    definitions.update({key: f'where(({text}) > 0, ({text}), 0)' if clamp else text for key, text in rates})
    definitions = {name: str(text) for name, text in definitions.items()}
    return definitions, [str(text) for group in groups for name, text in group if name != 'TIME']


def _reads(node):
    calls = {id(item.func) for item in ast.walk(node) if isinstance(item, ast.Call)}
    return {item.id for item in ast.walk(node) if isinstance(item, ast.Name) and id(item) not in calls}


def _reach(definitions):
    """Return a function that gives every name that an expression reads, also through definitions."""
    @lru_cache(maxsize=None)
    def below(name):
        if name not in definitions:
            return frozenset({name})
        return frozenset().union(*map(below, _reads(ast.parse(definitions[name].strip(), mode='eval')) - {name}))

    return lambda node: frozenset().union(*map(below, _reads(node)))


_TOO_DEEP = (MemoryError, RecursionError, SyntaxError)  # of the Python parser. Such a comparison is sampled


class _Unclamped(ast.NodeTransformer):
    """Strip positive clamps for the linearity check only."""
    def visit_Call(self, node):
        self.generic_visit(node)
        if _call_name(node) == 'where' and len(node.args) == 3:
            condition, value, other = map(ast.unparse, node.args)
            if other == '0' and condition == ast.unparse(ast.Compare(node.args[1], [ast.Gt()], [ast.Constant(0)])):
                return node.args[1]
        return node


def _is_linear(node):
    try:
        node = _Unclamped().visit(ast.parse(ast.unparse(node), mode='eval').body)
    except _TOO_DEEP:
        return False
    occurrences = sum(isinstance(x, ast.Name) and x.id == 'TIME' for x in ast.walk(node))
    return occurrences == 1 and all(map(_linear, (node.left, node.comparators[0])))


def _both_signs(node):
    """Split a comparison of abs(x) into one for x > 0 and one for x < 0, if TIME is linear in both."""
    calls = {ast.unparse(item): item for item in ast.walk(node) if _is_abs(item) and 'TIME' in _names(item)}
    if len(calls) != 1:
        return [node]
    (call, item), = calls.items()
    text, argument = ast.unparse(node), ast.unparse(item.args[0])
    try:
        signs = [ast.parse(text.replace(call, f'where({sign}({argument}) > 0, {sign}({argument}), 0)'), mode='eval').body
                 for sign in ('', '-')]
    except _TOO_DEEP:
        return [node]
    return signs if all(map(_is_linear, signs)) else [node]


def _time_terms(node, definitions, constants, reach):
    """Return the terms of one comparison. One that Python cannot parse again has none, the others stay."""
    try:
        names = reach(node)
        if 'TIME' not in names or names - constants - {'TIME', 'np'}:
            return []
        node = _TimeDefinitions(definitions).visit(ast.parse(ast.unparse(node), mode='eval').body)
        names = _reads(node)
        if 'TIME' not in names or names - constants - {'TIME', 'np'}:
            return []
        keys = tuple(sorted(names & constants))
        return [_time_term(term, keys) for term in _both_signs(node)]
    except (*_TOO_DEEP, ValueError):
        return []


def _text(node):
    return ast.unparse(node).replace('np.', '')


def _time_term(node, keys):
    operands = node.left, node.comparators[0]
    checks = tuple(_text(x) for x in operands if not isinstance(x, (ast.Name, ast.Constant)))
    return _text(node), _is_linear(node), checks, keys


@lru_cache(maxsize=512)
def _time_comparisons(groups, constants, clamp, method):
    definitions, texts = _sources(groups, clamp)
    if not any('TIME' in text for text in texts):
        return ()
    trees = [ast.parse(text.strip(), mode='eval').body for text in texts]
    if 't' not in constants and any('t' in _names(tree) for tree in trees):
        return ()
    reach = _reach(definitions)
    bends = method == 'batched_stiff'
    return tuple(dict.fromkeys(term for tree in trees for node in _switches(tree, bends)
                               for term in _time_terms(node, definitions, constants, reach)))


_UNREADABLE_TIME = (*_TOO_DEEP, ArithmeticError, KeyError, NotImplementedError, TypeError, ValueError)


@lru_cache(maxsize=4096)
def _expression_names(text):
    return ne.necompiler.getExprNames(text, {})[0]


def _time_term_readable(term):
    texts = (term[0], *term[2])
    if not term[3]:
        return bool(_time_programs(texts, ()))
    try:
        for text in texts:
            _expression_names(text)
    except _UNREADABLE_TIME:
        return False
    return True


@lru_cache(maxsize=4096)
def _time_programs(texts, signature):
    types = dict(signature, TIME=np.float64)
    try:
        return tuple(ne.NumExpr(text, [(name, types[name]) for name in _expression_names(text)]) for text in texts)
    except _UNREADABLE_TIME:
        return ()
