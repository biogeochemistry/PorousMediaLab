"""Pure Python symbolic elimination and straight-line ROS3 sparse kernels."""

from dataclasses import dataclass
from sys import float_info

_MAX_UPDATES = 1536


@dataclass(frozen=True)
class Symbolic:
    size: int
    original: tuple
    order: tuple
    panels: tuple

    @property
    def divisions(self):
        return sum(len(rows) for rows, _ in self.panels)

    @property
    def updates(self):
        return sum(len(rows) * len(columns) for rows, columns in self.panels)

    @property
    def factor_entries(self):
        return self.size + sum(len(rows) + len(columns) for rows, columns in self.panels)


def _eliminate(active, remaining, pivot):
    remaining.remove(pivot)
    rows = tuple(i for i in remaining if active[i][pivot])
    columns = tuple(j for j in remaining if active[pivot][j])
    for i in rows:
        for j in columns:
            active[i][j] = True
    return rows, columns


def _degree(active, remaining, k):
    return sum(active[k][j] + active[j][k] for j in remaining)


def symbolic(size, entries, order=None):
    original = tuple(sorted(set(entries) | {(i, i) for i in range(size)}))
    active = [[False] * size for _ in range(size)]
    for i, j in original:
        active[i][j] = True
    remaining = list(range(size))
    pivots, panels = [], []
    for pos in range(size):
        pivot = min(remaining, key=lambda k: (_degree(active, remaining, k), k)) if order is None else order[pos]
        panels.append(_eliminate(active, remaining, pivot))
        pivots.append(pivot)
    return Symbolic(size, original, tuple(pivots), tuple(panels))


def select(description):
    n = description.size
    dense_lu = n * (n - 1) // 2 + (n - 1) * n * (2 * n - 1) // 3
    return (16 <= n and 20 * (description.divisions + 2 * description.updates) <= 3 * dense_lu
            and 20 * description.factor_entries <= 9 * n * n and description.updates <= _MAX_UPDATES)


def _row_entries(plan, packed):
    rows = [[] for _ in range(plan.size)]
    for i, j in plan.original:
        rows[i].append((j, packed[i, j]))
    return rows


def _form_source(plan, packed):
    lines = ['def _sparse_form(J, gh, original):', '    norm = 0.0', '    tiny = np.inf']
    for i, row in enumerate(_row_entries(plan, packed)):
        for j, slot in row:
            lines.append(f'    m{slot} = {float(i == j)} - gh * J[{i}, {j}]')
            lines.append(f'    original[{slot}] = m{slot}')
            lines.append(f'    tiny = _min_nonzero(tiny, abs(m{slot}))')
        total = ' + '.join(f'abs(m{slot})' for _, slot in row)
        lines.append(f'    norm = np.maximum(norm, {total})')
    lines.append('    return norm, tiny')
    return lines


def _factor_locals(packed, slots):
    return [f'    a{i}_{j} = ' + (f'original[{packed[i, j]}]' if (i, j) in packed else '0.0')
            for i, j in slots]


def _factor_panel(k, rows, columns, diagonal):
    relative = 64 * float_info.epsilon
    lines = [f'    pivot = a{k}_{k}',
             f'    good &= np.isfinite(pivot) & (abs(pivot) > {relative!r} * abs(original[{diagonal}]))']
    for j in (k, *columns):
        lines.append(f'    good &= abs(a{k}_{j}) <= bound')
    for i in rows:
        lines.append(f'    a{i}_{k} = a{i}_{k} / pivot')
        for j in columns:
            lines.extend((f'    a{i}_{j} -= a{i}_{k} * a{k}_{j}',
                          f'    good &= abs(a{i}_{j}) <= bound'))
    return lines


def _factor_source(plan, packed, slots):
    lines = ['def _sparse_factor(original, lu, norm):',
             f'    bound = min(norm, {float_info.max / 64!r}) * 64.0', '    good = True',
             *_factor_locals(packed, _slots(plan))]
    for k, (rows, columns) in zip(plan.order, plan.panels):
        lines.extend(_factor_panel(k, rows, columns, packed[k, k]))
    lines.extend(f'    lu[{slots[i, j]}] = a{i}_{j}' for i, j in _slots(plan))
    lines.append('    return good')
    return lines


def _solve_panel(k, rows, columns, slots):
    forward = [f'    x{i} -= lu[{slots[i, k]}] * x{k}' for i in rows]
    backward = [f'    x{k} -= lu[{slots[k, j]}] * x{j}' for j in columns]
    backward.append(f'    x{k} = x{k} / lu[{slots[k, k]}]')
    return forward, backward


def _residual_source(plan, packed):
    lines = ['    good = True']
    for i, row in enumerate(_row_entries(plan, packed)):
        lines.extend((f'    residual = b[{i}]', '    magnitude = abs(residual)'))
        for j, slot in row:
            lines.extend((f'    term = original[{slot}] * x{j}', '    residual -= term',
                          '    magnitude += abs(term)'))
        lines.extend(('    good &= np.isfinite(magnitude) & (abs(residual) <= 1e-12 * magnitude)',
                      f'    stage[{i}] = x{i}'))
    lines.extend((f'    if tiny * xmin < {float_info.min!r}:',
                  '        return good and _underflow_safe(original, b, stage)',
                  '    return good'))
    return lines


def _underflow_source(plan, packed):
    # Below this scale, certify only rows whose products are exactly zero.
    lines = ['def _underflow_safe(original, b, stage):', '    safe = True']
    for i, row in enumerate(_row_entries(plan, packed)):
        lines.extend((f'    magnitude = abs(b[{i}])', '    exact_zero = True'))
        for j, slot in row:
            lines.extend((f'    a = original[{slot}]', f'    x = stage[{j}]',
                          '    magnitude += abs(a * x)',
                          '    exact_zero &= (a == 0.0) | (x == 0.0)'))
        lines.append(f'    safe &= (magnitude >= {2.0**-1000!r}) | exact_zero')
    lines.append('    return safe')
    return lines


def _substitution(plan, slots):
    lines = [f'    x{i} = b[{i}]' for i in range(plan.size)]
    panels = [_solve_panel(k, rows, columns, slots)
              for k, (rows, columns) in zip(plan.order, plan.panels)]
    for forward, _ in panels:
        lines.extend(forward)
    for _, backward in reversed(panels):
        lines.extend(backward)
    return lines


def _substitute_source(plan, slots):
    return ['def _sparse_substitute(lu, b, stage):', *_substitution(plan, slots),
            *(f'    stage[{i}] = x{i}' for i in range(plan.size))]


def _solve_source(plan, packed, slots):
    lines = ['def _sparse_solve(lu, original, b, stage, tiny):', *_substitution(plan, slots)]
    lines.append('    xmin = np.inf')
    lines.extend(f'    xmin = _min_nonzero(xmin, abs(x{i}))' for i in range(plan.size))
    return [*lines, *_residual_source(plan, packed)]


def _slots(plan):
    for k, (rows, columns) in zip(plan.order, plan.panels):
        yield (k, k)
        yield from ((i, k) for i in rows)
        yield from ((k, j) for j in columns)


def source(plan):
    packed = {key: pos for pos, key in enumerate(plan.original)}
    slots = {key: pos for pos, key in enumerate(_slots(plan))}
    min_nonzero = ['def _min_nonzero(current, value):',
                   '    return min(current, value) if value != 0.0 else current']
    form = _form_source(plan, packed)
    factor = _factor_source(plan, packed, slots)
    underflow = _underflow_source(plan, packed)
    solve = _solve_source(plan, packed, slots)
    header = f'_SPARSE_ORIGINAL = {len(packed)}\n_SPARSE_FACTORS = {len(slots)}'
    kernels = (min_nonzero, form, factor, underflow, solve, _substitute_source(plan, slots))
    return header + ''.join('\n\n@jit\n' + '\n'.join(lines) for lines in kernels) + '\n'
