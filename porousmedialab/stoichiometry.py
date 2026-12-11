"""Parse reaction equations and derive their dcdt contributions."""

import ast
import re
from collections import Counter
from dataclasses import dataclass, field
from difflib import get_close_matches
from fractions import Fraction
from numbers import Integral, Real
from operator import add, mul, neg, pos, sub, truediv


_NUMBER = r'(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?'
_RATIONAL = re.compile(rf'{_NUMBER}(?:\s*/\s*{_NUMBER})?')
_SIDE_TOKENS = re.compile(rf'(?<!\w){_NUMBER}|[()+]')
_ARROW = re.compile(r'<->|<=>|=>|<-|->|=')


def _exact_root(value, degree):
    """Return an exact nonnegative integer root when one exists."""
    if value < 2:
        return value
    bits = value.bit_length()
    if degree >= bits:
        return None
    low, high = 2, 1 << ((bits + degree - 1) // degree)
    while low <= high:
        middle = (low + high) // 2
        power = middle ** degree
        if power == value:
            return middle
        if power < value:
            low = middle + 1
        else:
            high = middle - 1
    return None


def _power(base, exponent):
    degree = exponent.denominator
    if degree == 1:
        return base ** exponent.numerator
    if base >= 0:
        numerator = _exact_root(base.numerator, degree)
        denominator = _exact_root(base.denominator, degree)
        if numerator is not None and denominator is not None:
            return Fraction(numerator, denominator) ** exponent.numerator
    # An irrational power has no exact rational representation.
    return base ** exponent


_OPERATORS = {ast.Add: add, ast.Sub: sub, ast.Mult: mul, ast.Div: truediv, ast.Pow: _power,
              ast.UAdd: pos, ast.USub: neg}
_SYNTAX = {ast.Expression, ast.BinOp, ast.UnaryOp, ast.Load, *_OPERATORS}


def _number_text(value):
    if value.denominator == 1:
        return str(value.numerator)
    try:
        decimal = repr(float(value))
        if Fraction(decimal) == value:
            return decimal
    except OverflowError:
        pass
    return f'{value.numerator}/{value.denominator}'


def _check_float_range(name, net):
    """Reject net coefficients whose number overflows or rounds to zero in float64."""
    for species, coefficient in net.items():
        if not coefficient.number:
            continue
        try:
            value = abs(float(coefficient.number))
        except OverflowError:
            value = float('inf')
        if value == float('inf'):
            raise ValueError(f"Reaction {name!r}: the net coefficient of {species!r} "
                             "overflows float64")
        if value == 0.0:
            raise ValueError(f"Reaction {name!r}: the net coefficient of {species!r} "
                             "rounds to zero in float64")


def _signed(sign, text, *, trailing=False):
    if trailing:
        operator = '-' if sign < 0 else '+'
        return f'{operator} {text}'
    return f'-{text}' if sign < 0 else text


@dataclass(frozen=True)
class Coefficient:
    """An exact number plus signed symbolic parts in equation order."""

    number: Fraction = Fraction(0)
    symbols: tuple[tuple[int, str], ...] = ()
    display: str | None = field(default=None, compare=False)

    def __add__(self, other):
        return Coefficient(self.number + other.number, self.symbols + other.symbols)

    def __neg__(self):
        return Coefficient(-self.number, tuple((-sign, text) for sign, text in self.symbols))

    def __bool__(self):
        return bool(self.number or self.symbols)

    def without_cancelled_symbols(self):
        if len(self.symbols) < 2:
            return self
        counts = Counter(text for _, text in self.symbols)
        total = Counter()
        for sign, text in self.symbols:
            total[text] += sign
        # Preserve surviving term order and multiplicity when opposite parts cancel.
        cancelled = {text: (count - abs(total[text])) // 2 for text, count in counts.items()}
        symbols = []
        for sign, text in self.symbols:
            if sign * total[text] <= 0:
                continue
            if cancelled[text]:
                cancelled[text] -= 1
            else:
                symbols.append((sign, text))
        return Coefficient(self.number, tuple(symbols))

    def _symbolic_text(self):
        if not self.number and len(self.symbols) == 1:
            sign, text = self.symbols[0]
            return sign, f'({text})'
        parts = [_number_text(self.number)] if self.number else []
        for sign, text in self.symbols:
            parts.append(_signed(sign, f'({text})', trailing=bool(parts)))
        return 1, f'({" ".join(parts)})'

    def term(self, rate):
        """Return the sign and the unsigned contribution to the derivative."""
        if self.symbols:
            sign, text = self._symbolic_text()
            return sign, f'{text} * {rate}'
        sign = -1 if self.number < 0 else 1
        size = abs(self.number)
        if size == 1:
            return sign, rate
        text = str(size.numerator) if size.denominator == 1 else repr(float(size))
        return sign, f'{text} * {rate}'

    def net_text(self):
        if self.symbols:
            return _signed(*self._symbolic_text())
        return _number_text(self.number)

    def equation_text(self):
        if self.display is not None:
            return self.display
        return '' if self.number == 1 and not self.symbols else self.net_text()


@dataclass(frozen=True)
class Reaction:
    """A declared equation and the carrier of its rate."""

    name: str
    reactants: tuple[tuple[str, Coefficient], ...]
    products: tuple[tuple[str, Coefficient], ...]
    per: str | None

    @property
    def equation(self) -> str:
        def side(terms):
            return ' + '.join(f'{coefficient.equation_text()} {name}'.strip()
                              for name, coefficient in terms)
        return f'{side(self.reactants)} -> {side(self.products)}'.strip()

    @property
    def species(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(name for name, _ in self.reactants + self.products))

    def net(self) -> dict[str, Coefficient]:
        """Products minus reactants, omitting coefficients that cancel."""
        total = {}
        for name, coefficient in self.reactants:
            total[name] = total.get(name, Coefficient()) + -coefficient
        for name, coefficient in self.products:
            total[name] = total.get(name, Coefficient()) + coefficient
        return {name: net for name, coefficient in total.items()
                if (net := coefficient.without_cancelled_symbols())}

    def structure(self):
        return self.name, self.reactants, self.products, self.per


class EquationError(ValueError):
    """A malformed reaction equation with the 1-based column of the problem."""

    def __init__(self, message, *, column=None):
        super().__init__(message)
        self.column = column


def _equation_error(equation, column, detail):
    pointer = ' ' * (column - 1) + '^'
    return EquationError(f"Invalid equation at column {column}: {detail}\n  {equation}\n  {pointer}",
                         column=column)


def _suggest(name, choices):
    matches = get_close_matches(name, choices) if isinstance(name, str) else []
    return f" Did you mean {' or '.join(map(repr, matches))}?" if matches else ''


def _check_species(name, species, diagnostics, error, column):
    if isinstance(name, str) and name in species:
        return
    if isinstance(name, str) and name in diagnostics:
        raise error(column, f"{name!r} is a diagnostic computed by the equilibrium stage. "
                            "A reaction changes registered species only")
    raise error(column, f"unknown species {name!r}. Register it with add_species first."
                        f"{_suggest(name, species)}")


def _arrow_position(equation, error):
    arrows = list(_ARROW.finditer(equation))
    for arrow in arrows:
        if arrow[0] != '->':
            raise error(arrow.start() + 1, "only '->' is supported. Write a reversible reaction "
                                          "with a signed rate and non_negative_rates=False")
    if not arrows:
        raise error(len(equation) + 1, "missing '->'")
    if len(arrows) > 1:
        raise error(arrows[1].start() + 1, "more than one '->'")
    return arrows[0].start()


def _split_plus(text, offset, error):
    """Yield term text and its 1-based column, skipping plus signs inside coefficients."""
    depth = start = 0
    for token in _SIDE_TOKENS.finditer(text):
        if token[0] == '(':
            depth += 1
        elif token[0] == ')':
            depth -= 1
            if depth < 0:
                raise error(offset + token.start() + 1, "unmatched ')'")
        elif token[0] == '+' and depth == 0:
            yield text[start:token.start()], offset + start + 1
            start = token.end()
    if depth:
        raise error(offset + len(text) + 1, "missing ')'")
    yield text[start:], offset + start + 1


def _column(source, node):
    """Translate AST byte offsets to the character offsets used in error messages."""
    lines = source.splitlines(keepends=True)
    index = getattr(node, 'lineno', 1) - 1
    prefix = lines[index].encode()[:getattr(node, 'col_offset', 0)].decode()
    return sum(map(len, lines[:index])) + len(prefix) + 1


def _coefficient_tree(source, constants, error):
    invalid = 'a coefficient may use numbers, constants and + - * / ** only'
    if '#' in source:
        raise error(source.index('#') + 1, invalid)
    try:
        tree = ast.parse(source, mode='eval').body
    except SyntaxError as exc:
        raise error(exc.offset or 1, f'invalid coefficient: {exc.msg}') from None
    for node in ast.walk(tree):
        if type(node) in _SYNTAX:
            continue
        if isinstance(node, ast.Name):
            if node.id not in constants:
                raise error(_column(source, node), f"coefficient name {node.id!r} is not a constant. "
                            f"Define constants before add_reaction.{_suggest(node.id, constants)}")
        elif not _decimal_node(source, node):
            raise error(_column(source, node), invalid)
    return tree


def _decimal_node(source, node):
    return (isinstance(node, ast.Constant) and type(node.value) in (int, float)
            and re.fullmatch(_NUMBER, ast.get_source_segment(source, node)))


def _evaluate_number(node, source):
    if isinstance(node, ast.Constant):
        return Fraction(ast.get_source_segment(source, node))
    operation = _OPERATORS[type(node.op)]
    if isinstance(node, ast.UnaryOp):
        return operation(_evaluate_number(node.operand, source))
    left = _evaluate_number(node.left, source)
    right = _evaluate_number(node.right, source)
    return Fraction(operation(left, right))


def _coefficient(node, source, error):
    if any(isinstance(child, ast.Name) for child in ast.walk(node)):
        return Coefficient(symbols=((1, ast.unparse(node)),))
    try:
        return Coefficient(_evaluate_number(node, source))
    except ZeroDivisionError:
        raise error(1, 'coefficient divides by zero') from None
    except (OverflowError, TypeError, ValueError):
        raise error(1, 'coefficient must be a finite real number') from None


def _numeric_coefficient(text, error):
    numerator, _, denominator = text.partition('/')
    try:
        value = Fraction(numerator.strip()) / Fraction(denominator.strip() or 1)
    except ZeroDivisionError:
        raise error(1, 'coefficient divides by zero') from None
    return Coefficient(value, display=''.join(text.split()))


def _paren_coefficient(text, constants, error):
    depth = 1     # The side was checked for balanced parentheses.
    for index, character in enumerate(text[1:], 1):
        depth += {'(': 1, ')': -1}.get(character, 0)
        if depth == 0:
            break
    inner = text[1:index]
    source = inner.strip()
    offset = 1 + len(inner) - len(inner.lstrip())

    def where(column, detail):
        return error(offset + column, detail)

    node = _coefficient_tree(source, constants, where)
    value = _coefficient(node, source, where)
    return Coefficient(value.number, value.symbols, display=f'({" ".join(inner.split())})'), index + 1


def _term(text, column, constants, error):
    column += len(text) - len(text.lstrip())
    text = text.strip()

    def where(offset, detail):
        return error(column + offset - 1, detail)

    if not text:
        raise where(1, "expected a species after '+'")
    if text.startswith('-'):
        raise where(1, "a coefficient must be positive. Write reactants on the left of '->', "
                       "or use the mapping form for signed coefficients")
    length = 0
    if match := _RATIONAL.match(text):
        coefficient, length = _numeric_coefficient(match[0], where), match.end()
    elif text.startswith('('):
        coefficient, length = _paren_coefficient(text, constants, where)
    else:
        coefficient = Coefficient(Fraction(1))
    rest = text[length:]
    if length and rest[:1].strip():
        raise where(length + 1, 'put a space between the coefficient and the species')
    name, name_column = rest.strip(), column + length + len(rest) - len(rest.lstrip())
    if not name.isidentifier():
        raise error(name_column, 'a coefficient must be a number, a fraction such as 1/4, or a '
                                 'parenthesised expression of constants, followed by one species name')
    if not coefficient.symbols and coefficient.number <= 0:
        raise where(1, 'a coefficient must be positive')
    return name, coefficient, name_column


def _side(text, offset, species, constants, diagnostics, error):
    if not text.strip():
        return ()
    # Validate the entire side first so an unmatched parenthesis gets its own error.
    pieces = tuple(_split_plus(text, offset, error))
    terms = []
    for part, column in pieces:
        name, coefficient, column = _term(part, column, constants, error)
        _check_species(name, species, diagnostics, error, column)
        terms.append((name, coefficient))
    return tuple(terms)


def parse_equation(equation, species, constants, diagnostics=()):
    """Return the reactant and product terms of a text equation."""
    if not isinstance(equation, str):
        raise TypeError('equation must be a string or a mapping of species to coefficients')

    def error(column, detail):
        return _equation_error(equation, column, detail)

    arrow = _arrow_position(equation, error)
    reactants = _side(equation[:arrow], 0, species, constants, diagnostics, error)
    products = _side(equation[arrow + 2:], arrow + 2, species, constants, diagnostics, error)
    if not reactants and not products:
        raise error(arrow + 1, "both sides of '->' are empty")
    return reactants, products


def _extract_minus(node):
    """Move a leading negation out of a factor or multiplication/division chain."""
    root, parent = node, None
    while isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
        parent, node = node, node.left
    if not isinstance(node, ast.UnaryOp) or not isinstance(node.op, ast.USub):
        return 1, root
    if parent is None:
        return -1, node.operand
    parent.left = node.operand
    return -1, root


def _real_coefficient(value):
    if isinstance(value, Integral):
        return Fraction(int(value))
    if hasattr(value, 'as_integer_ratio'):
        return Fraction(*value.as_integer_ratio())
    return Fraction(value)


def _mapping_coefficient(name, value, constants):
    if isinstance(value, str):
        def error(column, detail):
            return ValueError(f'coefficient of {name!r} = {value!r}: {detail}')

        source = value.strip()
        node = _coefficient_tree(source, constants, error)
        sign, magnitude = _extract_minus(node)
        coefficient = _coefficient(magnitude, source, error)
    elif isinstance(value, Real) and not isinstance(value, bool):
        sign = 1
        try:
            coefficient = Coefficient(_real_coefficient(value))
        except (ValueError, OverflowError):
            raise ValueError(f'coefficient of {name!r} must be finite, got {value!r}') from None
    else:
        raise TypeError(f'coefficient of {name!r} must be a real number or a string, got {value!r}')
    if not coefficient:
        raise ValueError(f'coefficient of {name!r} is zero')
    if coefficient.number < 0:
        return -sign, -coefficient
    return sign, coefficient


def from_mapping(mapping, species, constants, diagnostics=()):
    """Return terms from {species: coefficient}, with reactants negative."""
    if not mapping:
        raise ValueError('equation mapping is empty')
    sides = {-1: [], 1: []}

    def error(column, detail):
        return ValueError(detail)

    for name, value in mapping.items():
        _check_species(name, species, diagnostics, error, 1)
        sign, coefficient = _mapping_coefficient(name, value, constants)
        sides[sign].append((name, coefficient))
    return tuple(sides[-1]), tuple(sides[1])


def merge(dcdt, reactions, is_zero):
    """Append reaction terms to a copy of the user derivatives."""
    terms = {}
    for reaction in reactions:
        for name, coefficient in reaction.net().items():
            terms.setdefault(name, []).append(coefficient.term(reaction.name))
    merged = dict(dcdt)
    for name, parts in terms.items():
        user = merged.get(name, '0')
        pieces = [] if is_zero(user) else [f'({user})']
        for sign, text in parts:
            pieces.append(_signed(sign, text, trailing=bool(pieces)))
        merged[name] = ' '.join(pieces)
    return merged


@dataclass(frozen=True)
class ReactionEntry:
    """One reaction declared with add_reaction()."""

    name: str
    equation: str
    rate: str | None
    per: str | None
    stoichiometry: dict[str, str]


@dataclass(frozen=True, eq=False)
class ReactionTable:
    """Declared reactions and the per-species balance before phase conversion."""

    reactions: tuple[ReactionEntry, ...]
    balance: dict[str, str]

    def __str__(self):
        from porousmedialab.diagnostics import _table

        rows = [('reaction', 'equation', 'rate', 'per')]
        rows.extend((r.name, r.equation, '<missing>' if r.rate is None else r.rate, r.per or '-')
                    for r in self.reactions)
        lines = ['Reactions', _table(rows)] if self.reactions else ['Reactions: none declared']
        balance = [('species', 'dC/dt (before phase conversion)'), *self.balance.items()]
        return '\n'.join([*lines, '', 'Balance', _table(balance)])

    __repr__ = __str__


def table(reactions, rates, balance):
    entries = []
    for reaction in reactions:
        net = {name: coefficient.net_text() for name, coefficient in reaction.net().items()}
        rate = str(rates[reaction.name]) if reaction.name in rates else None
        entries.append(ReactionEntry(reaction.name, reaction.equation, rate, reaction.per, net))
    return ReactionTable(tuple(entries), balance)
