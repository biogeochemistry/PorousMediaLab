"""Monolithic implicit coupled transport-reaction-pH solver for Column."""

from dataclasses import dataclass, replace
import math
import time

import numpy as np
from scipy.linalg import lapack, lu_factor, lu_solve
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from porousmedialab import _column_transport, _monolithic_checks, desolver, phase as phase_rates, reaction_ir
from porousmedialab._column_grid import ColumnGrid


# Rodas3 (Sandu et al., 1997), KPP form, exact rationals.
GAMMA = 0.5
A = (
    (0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 0.0),
    (2.0, 0.0, 0.0, 0.0),
    (2.0, 0.0, 1.0, 0.0),
)
C = (
    (0.0, 0.0, 0.0, 0.0),
    (4.0, 0.0, 0.0, 0.0),
    (1.0, -1.0, 0.0, 0.0),
    (1.0, -1.0, -8.0 / 3.0, 0.0),
)
M_VEC = (2.0, 0.0, 1.0, 1.0)
E_VEC = (0.0, 0.0, 0.0, 1.0)
B_VEC = (5.0 / 6.0, -1.0 / 6.0, -1.0 / 6.0, 0.5)
_B12 = B_VEC[0] + B_VEC[1]
_CBAR_K0 = B_VEC[2] * A[2][0] + B_VEC[3] * A[3][0]
_CBAR_K2 = B_VEC[3] * A[3][2]

_EPS = float(np.finfo(np.float64).eps)
_BC_DIRICHLET = 0
_BC_NEUMANN = 1
_BC_TOTAL_FLUX = 2
_BC_RESERVOIR = 3  # Finite well-mixed top reservoir

_FAILURE_REASONS = {
    1: 'attempt_limit',
    2: 'underflow',
    3: 'nonfinite',
    4: 'singular',
    5: 'ph_root',
    6: 'cycle',
}

_DIRICHLET = desolver.BoundaryConditionType.DIRICHLET
_NEUMANN = desolver.BoundaryConditionType.NEUMANN


@dataclass(frozen=True)
class MonolithicSolverStats:
    """Work counters and diagnostics for monolithic implicit Column steps."""

    accepted_steps: int = 0
    rejected_steps: int = 0
    positivity_rejected: int = 0
    attempts: int = 0
    newton_iterations: int = 0
    rhs_evals: int = 0
    jac_evals: int = 0
    lu_factorizations: int = 0
    linear_solves: int = 0
    ph_root_failures: int = 0
    min_step: float = math.inf
    max_step_taken: float = 0.0
    wall_time: float = 0.0
    recompiles: int = 0
    clamp_count: int = 0
    negative_policy_events: int = 0
    backend: str = 'numpy'
    failed_solves: int = 0
    failed_attempts: int = 0
    failed_accepted_steps: int = 0
    unresolved_crossings: int = 0
    discarded_solves: int = 0
    discarded_attempts: int = 0
    discarded_accepted_steps: int = 0
    unresolved_cycles: int = 0


def merge_monolithic_stats(previous, step):
    """Accumulate per-step monolithic statistics into cumulative totals."""
    if previous is None or step is None:
        return previous if step is None else step
    return MonolithicSolverStats(
        accepted_steps=previous.accepted_steps + step.accepted_steps,
        rejected_steps=previous.rejected_steps + step.rejected_steps,
        positivity_rejected=previous.positivity_rejected + step.positivity_rejected,
        attempts=previous.attempts + step.attempts,
        newton_iterations=previous.newton_iterations + step.newton_iterations,
        rhs_evals=previous.rhs_evals + step.rhs_evals,
        jac_evals=previous.jac_evals + step.jac_evals,
        lu_factorizations=previous.lu_factorizations + step.lu_factorizations,
        linear_solves=previous.linear_solves + step.linear_solves,
        ph_root_failures=previous.ph_root_failures + step.ph_root_failures,
        min_step=min(previous.min_step, step.min_step),
        max_step_taken=max(previous.max_step_taken, step.max_step_taken),
        wall_time=previous.wall_time + step.wall_time,
        recompiles=previous.recompiles + step.recompiles,
        clamp_count=previous.clamp_count + step.clamp_count,
        negative_policy_events=previous.negative_policy_events + step.negative_policy_events,
        backend=step.backend,
        failed_solves=previous.failed_solves + step.failed_solves,
        failed_attempts=previous.failed_attempts + step.failed_attempts,
        failed_accepted_steps=previous.failed_accepted_steps + step.failed_accepted_steps,
        unresolved_crossings=previous.unresolved_crossings + step.unresolved_crossings,
        discarded_solves=previous.discarded_solves + step.discarded_solves,
        discarded_attempts=previous.discarded_attempts + step.discarded_attempts,
        discarded_accepted_steps=previous.discarded_accepted_steps + step.discarded_accepted_steps,
        unresolved_cycles=previous.unresolved_cycles + step.unresolved_cycles,
    )


def discard_solves(work):
    """Move a solve and any preceding failed passes into discarded work."""
    return replace(
        work, discarded_solves=work.failed_solves + 1,
        discarded_attempts=work.attempts, discarded_accepted_steps=work.accepted_steps,
        failed_solves=0, failed_attempts=0, failed_accepted_steps=0, unresolved_crossings=0,
        min_step=math.inf, max_step_taken=0.0,
    )


@dataclass(frozen=True, eq=False)
class SCCPlan:
    """Topological SCC decomposition of the node-local chemical Jacobian."""

    size: int
    perm_y: np.ndarray
    comp_starts: np.ndarray
    comp_sizes: np.ndarray
    blk_offsets: np.ndarray
    blk_total: int
    single_idx: np.ndarray
    n_single: int
    up_comp_starts: np.ndarray
    up_row_local: np.ndarray
    up_col_perm: np.ndarray
    up_row_orig: np.ndarray
    up_col_orig: np.ndarray


def _pop_scc(stack, on_stack, root):
    comp = []
    while True:
        w = stack.pop()
        on_stack[w] = False
        comp.append(w)
        if w == root:
            break
    comp.sort()
    return comp


def _tarjan_visit(start, adj, state):
    indices, lowlink, on_stack, stack, sccs = state[:5]
    counter = state[5]
    call = [(start, 0)]
    indices[start] = lowlink[start] = counter
    counter += 1
    stack.append(start)
    on_stack[start] = True
    while call:
        v, edge_i = call[-1]
        neighbors = adj[v]
        if edge_i < len(neighbors):
            call[-1] = (v, edge_i + 1)
            w = neighbors[edge_i]
            if indices[w] == -1:
                indices[w] = lowlink[w] = counter
                counter += 1
                stack.append(w)
                on_stack[w] = True
                call.append((w, 0))
            elif on_stack[w]:
                lowlink[v] = min(lowlink[v], indices[w])
        else:
            call.pop()
            if call:
                parent = call[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[v])
            if lowlink[v] == indices[v]:
                sccs.append(_pop_scc(stack, on_stack, v))
    state[5] = counter


def _tarjan_sccs(n_nodes, adj):
    """Iterative Tarjan SCC returning components in topological order (sources first)."""
    state = [[-1] * n_nodes, [0] * n_nodes, [False] * n_nodes, [], [], 0]
    for start in range(n_nodes):
        if state[0][start] == -1:
            _tarjan_visit(start, adj, state)
    sccs = state[4]
    sccs.reverse()
    return sccs


def build_scc_plan(active_idx, jac_pairs):
    """Build topological SCC plan for active species rows (excluding pH)."""
    active_list = [int(i) for i in active_idx]
    s_act = len(active_list)
    to_act = {orig: a for a, orig in enumerate(active_list)}
    adj = [[] for _ in range(s_act)]
    act_pairs = []
    for row, col in sorted(set(jac_pairs)):
        ar, ac = to_act.get(row), to_act.get(col)
        if ar is not None and ac is not None:
            act_pairs.append((ar, ac))
            if ar != ac:
                adj[ac].append(ar)
    for lst in adj:
        lst.sort()
    sccs = _tarjan_sccs(s_act, adj)
    return _pack_scc_plan(active_list, sccs, act_pairs)


def _pack_upstream_couplings(n_comp, active_list, comp_of, comp_starts, inv_act, act_pairs):
    up_by_comp = [[] for _ in range(n_comp)]
    for ar, ac in act_pairs:
        cr, cc = comp_of[ar], comp_of[ac]
        if cc < cr:
            pr, pc = inv_act[ar], inv_act[ac]
            up_by_comp[cr].append((pr - int(comp_starts[cr]), pc, active_list[ar], active_list[ac]))
    up_starts = np.zeros(n_comp + 1, dtype=np.int64)
    u_rl, u_cp, u_ro, u_co = [], [], [], []
    for c, items in enumerate(up_by_comp):
        items.sort()
        up_starts[c] = len(u_rl)
        for rl, cp, ro, co in items:
            u_rl.append(rl)
            u_cp.append(cp)
            u_ro.append(ro)
            u_co.append(co)
    up_starts[n_comp] = len(u_rl)
    return (
        up_starts,
        np.array(u_rl, dtype=np.int64),
        np.array(u_cp, dtype=np.int64),
        np.array(u_ro, dtype=np.int64),
        np.array(u_co, dtype=np.int64),
    )


def _pack_scc_plan(active_list, sccs, act_pairs):
    perm_act = [a for comp in sccs for a in comp]
    inv_act = {a: p for p, a in enumerate(perm_act)}
    perm_y = np.array([active_list[a] for a in perm_act], dtype=np.int64)
    n_comp = len(sccs)
    comp_starts = np.zeros(n_comp + 1, dtype=np.int64)
    comp_sizes = np.empty(n_comp, dtype=np.int64)
    blk_offsets = np.full(n_comp, -1, dtype=np.int64)
    single_idx = np.full(n_comp, -1, dtype=np.int64)
    pos = blk_off = n_single = 0
    comp_of = {}
    for c, comp in enumerate(sccs):
        s = len(comp)
        comp_starts[c] = pos
        comp_sizes[c] = s
        for a in comp:
            comp_of[a] = c
        if s == 1:
            single_idx[c] = n_single
            n_single += 1
        else:
            blk_offsets[c] = blk_off
            blk_off += s * s
        pos += s
    comp_starts[n_comp] = pos
    up_starts, u_rl, u_cp, u_ro, u_co = _pack_upstream_couplings(
        n_comp, active_list, comp_of, comp_starts, inv_act, act_pairs)
    return SCCPlan(
        size=len(active_list),
        perm_y=perm_y,
        comp_starts=comp_starts,
        comp_sizes=comp_sizes,
        blk_offsets=blk_offsets,
        blk_total=blk_off,
        single_idx=single_idx,
        n_single=n_single,
        up_comp_starts=up_starts,
        up_row_local=u_rl,
        up_col_perm=u_cp,
        up_row_orig=u_ro,
        up_col_orig=u_co,
    )


def _bc_kind_code(kind):
    if kind is _DIRICHLET:
        return _BC_DIRICHLET
    if kind is _NEUMANN:
        return _BC_NEUMANN
    return _BC_TOTAL_FLUX


@dataclass
class MonolithicTransport:
    """Semi-discrete method-of-lines FV transport operator and budget tables."""

    names: tuple
    S_tot: int
    N: int
    ph_row: int
    active_idx: np.ndarray
    volumes: np.ndarray
    capacities: np.ndarray
    masses: np.ndarray
    diag_t: np.ndarray
    sub_t: np.ndarray
    sup_t: np.ndarray
    rhs_const: np.ndarray
    pinned: np.ndarray
    is_transported: np.ndarray
    bc_top_kind: np.ndarray
    bc_bot_kind: np.ndarray
    bc_top_val: np.ndarray
    bc_bot_val: np.ndarray
    L_face: np.ndarray
    R_face: np.ndarray
    q_top: np.ndarray
    q_bot: np.ndarray
    exch_weight: np.ndarray
    exch_c0: np.ndarray


def _fill_species_transport(model, grid, volumes, width, s, sp, cap, arrays):
    (diag_t, sub_t, sup_t, rhs_const, pinned, is_transported,
     bc_top_kind, bc_bot_kind, bc_top_val, bc_bot_val,
     L_face, R_face, q_top, q_bot, exch_weight, exch_c0) = arrays
    is_transported[s] = True
    kinds = model._bc_kinds(sp)
    top_kind, bot_kind = kinds
    bc_top_kind[s] = _BC_RESERVOIR if sp.get('bc_top_type') == 'reservoir' else _bc_kind_code(top_kind)
    bc_bot_kind[s] = _bc_kind_code(bot_kind)
    vals = (float(sp['bc_top_value']), float(sp['bc_bot_value']))
    bc_top_val[s], bc_bot_val[s] = vals
    fixed = (top_kind is _DIRICHLET, bot_kind is _DIRICHLET)
    pinned[s, 0] = fixed[0]
    pinned[s, -1] = fixed[1]
    exchange, _ = model._operator_exchange(sp, cap, kinds, width)
    _, advection = sp.get('_transport_scheme', (0.5, 'central'))
    rates = _column_transport.face_rates(grid, cap, sp['D'], sp['w'], kinds, width)
    beta = desolver._face_upwind_mask(advection, rates.pe_right, rates.pe_left, rates.boundary_pe)
    L, R = _column_transport._face_coefficients(rates, beta)
    if not (np.isfinite(L).all() and np.isfinite(R).all()):
        raise ValueError("Explicit-grid transport face coefficients must be finite")
    lower_loss, diag_loss, upper_loss = _column_transport._loss_diagonals(
        grid, L, R, rates.q, kinds, 1.0, exchange)
    sub_t[s] = -lower_loss / cap[1:]
    diag_t[s] = -diag_loss / cap
    sup_t[s] = -upper_loss / cap[:-1]
    L_face[s], R_face[s] = L, R
    q_top[s], q_bot[s] = rates.q[0], rates.q[-1]
    forcing = _column_transport._boundary_forcing(grid, cap, fixed, vals, (None, None), 1.0, 1.0)
    rhs_const[s, 0] += forcing[0] / cap[0]
    rhs_const[s, -1] += forcing[1] / cap[-1]
    if exchange is not None:
        exch_weight[s] = volumes * exchange
        if bc_top_kind[s] == _BC_RESERVOIR:
            exch_c0[s] = np.nan
        else:
            c0 = float(model._exchange_mean(sp, None, 1.0))
            exch_c0[s] = c0
            src = _column_transport._exchange_forcing(exchange, 1.0, c0, forcing)
            rhs_const[s] += src / cap


def build_transport(model, width):
    """Assemble width-1 method-of-lines transport arrays from Column's FV operators."""
    names = tuple(model.species)
    S_tot = len(names)
    N = model.N
    ph_row = names.index('pH') if model.ph_coupling == 'implicit' and 'pH' in names else -1
    active_idx = np.array([i for i in range(S_tot) if i != ph_row], dtype=np.int64)
    grid = model._grid if model._grid is not None else _uniform_grid(model)
    volumes = np.array(grid.volumes, dtype=np.float64, order='C', copy=True)
    capacities = np.ones((S_tot, N), dtype=np.float64)
    arrays = (
        np.zeros((S_tot, N), dtype=np.float64),
        np.zeros((S_tot, N - 1), dtype=np.float64),
        np.zeros((S_tot, N - 1), dtype=np.float64),
        np.zeros((S_tot, N), dtype=np.float64),
        np.zeros((S_tot, N), dtype=np.bool_),
        np.zeros(S_tot, dtype=np.bool_),
        np.zeros(S_tot, dtype=np.int64),
        np.zeros(S_tot, dtype=np.int64),
        np.zeros(S_tot, dtype=np.float64),
        np.zeros(S_tot, dtype=np.float64),
        np.zeros((S_tot, N - 1), dtype=np.float64),
        np.zeros((S_tot, N - 1), dtype=np.float64),
        np.zeros(S_tot, dtype=np.float64),
        np.zeros(S_tot, dtype=np.float64),
        np.zeros((S_tot, N), dtype=np.float64),
        np.zeros(S_tot, dtype=np.float64),
    )
    pinned = arrays[4]
    for s, name in enumerate(names):
        sp = model.species[name]
        cap = np.asarray(model._capacity(sp), dtype=np.float64)
        capacities[s] = cap
        if s == ph_row:
            pinned[s, :] = True
        elif sp['int_transport']:
            _fill_species_transport(model, grid, volumes, width, s, sp, cap, arrays)
    masses = np.ascontiguousarray(volumes[None, :] * capacities, dtype=np.float64)
    return MonolithicTransport(
        names=names, S_tot=S_tot, N=N, ph_row=ph_row, active_idx=active_idx,
        volumes=volumes, capacities=capacities, masses=masses,
        diag_t=arrays[0], sub_t=arrays[1], sup_t=arrays[2], rhs_const=arrays[3],
        pinned=arrays[4], is_transported=arrays[5],
        bc_top_kind=arrays[6], bc_bot_kind=arrays[7],
        bc_top_val=arrays[8], bc_bot_val=arrays[9],
        L_face=arrays[10], R_face=arrays[11], q_top=arrays[12], q_bot=arrays[13],
        exch_weight=arrays[14], exch_c0=arrays[15],
    )


def _uniform_grid(model):
    cached = model.dynamic_functions.get('monolithic_uniform_grid')
    if cached is not None and cached.x.size == model.N and cached.length == float(model.x[-1]):
        return cached
    grid = ColumnGrid.from_nodes(model.x)
    model.dynamic_functions['monolithic_uniform_grid'] = grid
    return grid


@dataclass
class MonolithicReservoir:
    """Runtime top-reservoir arrays for monolithic integration (m=0 uses shape-1 dummies)."""

    m: int
    names: tuple
    res_idx: np.ndarray
    H: np.ndarray
    S: np.ndarray
    m0: np.ndarray
    den: np.ndarray
    eps: np.ndarray
    Wsum: np.ndarray
    alpha: np.ndarray
    Wirr: np.ndarray
    pinned_eff: np.ndarray


def build_reservoir(model, tr):
    """Build runtime reservoir arrays from Column species and assembled MonolithicTransport."""
    idx_list = [s for s in range(tr.S_tot) if tr.bc_top_kind[s] == _BC_RESERVOIR]
    m = len(idx_list)
    if m == 0:
        z1 = np.zeros(1, dtype=np.float64)
        z2 = np.zeros((1, tr.N), dtype=np.float64)
        return MonolithicReservoir(
            m=0, names=(), res_idx=np.empty(0, dtype=np.int64),
            H=z1, S=z1, m0=z1, den=np.ones(1, dtype=np.float64), eps=z1, Wsum=z1,
            alpha=z2, Wirr=z2, pinned_eff=tr.pinned,
        )
    res_idx = np.asarray(idx_list, dtype=np.int64)
    names = tuple(tr.names[s] for s in idx_list)
    H = np.array([model.species[nm]['_reservoir'].height for nm in names], dtype=np.float64)
    S = np.array([model.species[nm]['_reservoir'].source for nm in names], dtype=np.float64)
    m0 = np.ascontiguousarray(tr.masses[res_idx, 0], dtype=np.float64)
    den = np.ascontiguousarray(H + m0, dtype=np.float64)
    eps = np.ascontiguousarray(m0 / den, dtype=np.float64)
    Wirr = np.ascontiguousarray(tr.exch_weight[res_idx], dtype=np.float64)
    Wirr[:, 0] = 0.0
    alpha = np.zeros((m, tr.N), dtype=np.float64)
    alpha[:, 1:] = Wirr[:, 1:] / tr.masses[res_idx, 1:]
    Wsum = np.ascontiguousarray(Wirr[:, 1:].sum(axis=1), dtype=np.float64)
    pinned_eff = tr.pinned.copy()
    pinned_eff[res_idx, 0] = False
    return MonolithicReservoir(
        m=m, names=names, res_idx=res_idx, H=H, S=S, m0=m0, den=den, eps=eps,
        Wsum=Wsum, alpha=alpha, Wirr=Wirr, pinned_eff=pinned_eff,
    )


def reservoir_floor(model, tr, Y0, res, policies, ntols, atol):
    """In-step and commit positivity floors for reservoir unknowns z (Spec 5.3)."""
    if res.m == 0:
        dummy = np.full(1, -np.inf, dtype=np.float64)
        return dummy, dummy
    floor = np.full(res.m, -np.inf, dtype=np.float64)
    commit = np.full(res.m, -np.inf, dtype=np.float64)
    for k, s in enumerate(res.res_idx):
        name = tr.names[s]
        pol = policies.get(name, 'clip')
        atol_s = float(atol[s])
        c_eq = float(Y0[s, 0])
        if pol == 'raise':
            cfl = min(-min(float(ntols[s]), atol_s), min(0.0, c_eq))
            commit[k] = cfl
            if ntols[s] > 0.0:
                floor[k] = cfl
        elif pol == 'clip':
            floor[k] = commit[k] = min(-atol_s, min(0.0, c_eq))
    return floor, commit


def clip_rows(model, program, kind='clip'):
    """Rows of 'clip' (or 'raise') species with a reaction term."""
    if program is None:
        return ()
    nodes = program.ir.nodes

    def has_reaction(root):
        op, args, literal = nodes[root]
        if kind == 'raise':
            while op in ('neg', 'pos'):
                op, args, literal = nodes[args[0]]
        return op != 'lit' or literal[1] not in ('0', '0.0')

    return tuple(
        row for row, (policy, root) in enumerate(zip(model._negative_policies().values(), program.ir.dcdt))
        if policy == kind and has_reaction(root))


def clip_floor(atol, rows, raised=()):
    """Lowest value that a reaction may leave in each checked species, -inf for no check, or NaN for the direction and refill tests alone."""
    floor = np.full(len(atol), -np.inf)
    floor[list(raised)] = np.nan
    floor[list(rows)] = -atol[list(rows)]
    return floor


def positivity_floor(model, tr, Y0, policies, *, rtol=None, atol=None):
    """Per-species in-step and commit positivity floors fixed from opening state (Spec 4.4)."""
    floor = np.full(tr.S_tot, -np.inf, dtype=np.float64)
    commit_floor = np.full(tr.S_tot, -np.inf, dtype=np.float64)
    ntols = np.zeros(tr.S_tot, dtype=np.float64)
    atol = model._reaction_atol() if atol is None else atol
    for idx, name in enumerate(tr.names):
        if idx == tr.ph_row or policies.get(name) != 'raise':
            continue
        atol_s = float(atol[idx])
        ntol = float(model._negative_tolerance(Y0[idx], None, atol_s, rtol=rtol))
        ntols[idx] = ntol
        active = ~tr.pinned[idx]
        y_min = float(Y0[idx, active].min()) if np.any(active) else 0.0
        base = -min(ntol, 10.0 * atol_s)
        cfloor = min(base, min(0.0, y_min))
        commit_floor[idx] = cfloor
        if ntol > 0.0:
            floor[idx] = cfloor
    return floor, commit_floor, ntols


def _rate_weight_for(model, rname, basis, anchors, reactions):
    if basis is None:
        rxn = reactions.get(rname) if reactions else None
        if rxn is not None and rxn.net():
            return model._capacity(model.species[next(iter(rxn.net()))])
        return 1.0
    if basis in phase_rates.PHASES:
        anchor = anchors.get(basis)
        if anchor is None:
            raise ValueError(
                f"Rate {rname!r} is declared per={basis!r} but no species has phase={basis!r}. "
                "Declare phases with add_species(..., phase=...) or use add_rate(..., per=None)")
        return model.species[anchor]['theta']
    return model._capacity(model.species[basis])


def build_rate_weights(model):
    """Per-rate carrier volume fraction w_r(x) matching Column phase conversion."""
    rate_names = tuple(model.rates.keys())
    N = model.N
    if not rate_names:
        return rate_names, np.zeros((0, N), dtype=np.float64)
    anchors = phase_rates.phase_anchors(model.species)
    rate_bases = model._rate_bases()
    reactions = model.__dict__.get('_reactions') or {}
    weights = np.ones((len(rate_names), N), dtype=np.float64)
    for idx, rname in enumerate(rate_names):
        weights[idx] = _rate_weight_for(model, rname, rate_bases.get(rname), anchors, reactions)
    return rate_names, np.ascontiguousarray(weights, dtype=np.float64)


class BandedLinearSolver:
    """NumPy/SciPy LAPACK banded solver (dgbtrf/dgbtrs) with #160 bordered Schur hook."""

    def __init__(self, S_tot, N, active_idx, diag_t, sub_t, sup_t, pinned):
        self.S_tot = S_tot
        self.N = N
        self.active_idx = np.asarray(active_idx, dtype=np.int64)
        self.S_act = int(self.active_idx.size)
        self.diag_t = diag_t
        self.sub_t = sub_t
        self.sup_t = sup_t
        self.pinned = pinned
        self.kl = self.ku = self.S_act
        self.n_unk = N * self.S_act
        self._ab = np.zeros((2 * self.kl + self.ku + 1, self.n_unk), dtype=np.float64, order='F')
        ii, jj = np.meshgrid(np.arange(self.S_act), np.arange(self.S_act), indexing='ij')
        n_idx = np.arange(N)[:, None, None]
        self._rD = (self.kl + self.ku + ii - jj)[None].repeat(N, 0)
        self._cD = n_idx * self.S_act + jj[None]
        self._col_idx = np.arange(self.n_unk)
        self._diag_eye = np.eye(self.S_act, dtype=np.float64)
        self._lu = None
        self._piv = None
        self._W = None
        self._C = None
        self._Sc_lu = None

    def update_transport(self, diag_t, sub_t, sup_t, pinned):
        """Bind updated per-step transport diagonals without reallocating workspace."""
        self.diag_t = diag_t
        self.sub_t = sub_t
        self.sup_t = sup_t
        self.pinned = pinned
        self._lu = self._piv = None
        self._W = self._C = self._Sc_lu = None

    def factor(self, J_chem, h):
        """Factor M = I/(h * GAMMA) - J into LAPACK banded LU; returns False if singular."""
        self._lu = self._piv = None
        self._W = self._C = self._Sc_lu = None
        inv_hg = 1.0 / (h * GAMMA)
        act = self.active_idx
        S = self.S_act
        N = self.N
        # Build (N, S, S) diagonal blocks in active species order
        D = -J_chem[:, act][:, :, act].copy()
        pin_act = self.pinned[act].T  # (N, S)
        dt_act = self.diag_t[act].T   # (N, S)
        diag_idx = np.arange(S)
        D[:, diag_idx, diag_idx] += inv_hg - dt_act
        if np.any(pin_act):
            rows_n, rows_s = np.nonzero(pin_act)
            D[rows_n, rows_s, :] = 0.0
            D[rows_n, rows_s, rows_s] = inv_hg
        lo = (-self.sub_t[act].T).copy()  # (N-1, S), couples row n+1 to n
        up = (-self.sup_t[act].T).copy()  # (N-1, S), couples row n to n+1
        lo[pin_act[1:]] = 0.0
        up[pin_act[:-1]] = 0.0
        ab = self._ab
        ab[:] = 0.0
        ab[self._rD, self._cD] = D
        if N > 1:
            ab[self.kl + self.ku + S, self._col_idx[:-S]] = lo.ravel()
            ab[self.kl + self.ku - S, self._col_idx[S:]] = up.ravel()
        if not np.isfinite(ab).all():
            return False
        lu, piv, info = lapack.dgbtrf(ab, self.kl, self.ku)
        if info != 0 or not np.isfinite(lu).all():
            return False
        self._lu = lu
        self._piv = piv
        return True

    def solve(self, rhs):
        """Solve M x = rhs; rhs has shape (N, S_tot), returns (N, S_tot) or None."""
        if self._lu is None:
            raise RuntimeError("factor() must succeed before solve()")
        act = self.active_idx
        b_act = rhs[:, act].copy()
        b_act[self.pinned[act].T] = 0.0
        sol, info = lapack.dgbtrs(self._lu, self.kl, self.ku, b_act.ravel(), self._piv)
        if info != 0 or not np.isfinite(sol).all():
            return None
        out = np.zeros((self.N, self.S_tot), dtype=np.float64)
        out[:, act] = sol.reshape(self.N, self.S_act)
        return out

    def factor_bordered(self, B, C, Dz):
        """Factor Schur complement S = Dz - C A^{-1} B using one batched multi-RHS dgbtrs."""
        self._W = self._C = self._Sc_lu = None
        if self._lu is None:
            raise RuntimeError("factor() must succeed before factor_bordered()")
        act = self.active_idx
        m = Dz.shape[0]
        B_act = B[:, act, :].copy()
        B_act[self.pinned[act].T, :] = 0.0
        B_2d = np.asfortranarray(B_act.reshape(self.n_unk, m))
        W_2d, info = lapack.dgbtrs(self._lu, self.kl, self.ku, B_2d, self._piv)
        if info != 0 or not np.isfinite(W_2d).all():
            return False
        W = np.zeros((self.N, self.S_tot, m), dtype=np.float64)
        W[:, act, :] = W_2d.reshape(self.N, self.S_act, m)
        Sc = Dz - np.einsum('mns,nsk->mk', C, W)
        if not np.isfinite(Sc).all():
            return False
        try:
            lu_s, piv_s = lu_factor(Sc, check_finite=False)
        except np.linalg.LinAlgError:
            return False
        if not np.isfinite(lu_s).all() or np.any(np.diag(lu_s) == 0.0):
            return False
        self._W = W
        self._C = np.array(C, dtype=np.float64, copy=True)
        self._Sc_lu = (lu_s, piv_s)
        return True

    def solve_bordered(self, rhs, rhs_z):
        """Solve [[A, B], [C, Dz]] [x, z] = [rhs, rhs_z]."""
        if self._Sc_lu is None:
            raise RuntimeError("factor_bordered() must succeed after factor() before solve_bordered()")
        x0 = self.solve(rhs)
        if x0 is None:
            return None, None
        rz = rhs_z - np.einsum('mns,ns->m', self._C, x0)
        z = lu_solve(self._Sc_lu, rz, check_finite=False)
        if not np.isfinite(z).all():
            return None, None
        x = x0 - np.einsum('nsk,k->ns', self._W, z)
        if not np.isfinite(x).all():
            return None, None
        return x, z


class CompiledBlockSolver:
    """Pure-Numba SCC block-Thomas solver with #160 bordered Schur hook."""

    def __init__(self, plan, S_tot, N, diag_t, sub_t, sup_t, pinned):
        from porousmedialab import _monolithic_numba
        self._nb = _monolithic_numba
        self.plan = plan
        self.S_tot = S_tot
        self.N = N
        self.diag_t = np.array(diag_t, dtype=np.float64, order='C', copy=True)
        self.sub_t = np.array(sub_t, dtype=np.float64, order='C', copy=True)
        self.sup_t = np.array(sup_t, dtype=np.float64, order='C', copy=True)
        self.pinned = np.array(pinned, dtype=np.bool_, order='C', copy=True)
        self._LU_buf = np.empty(max(1, N * plan.blk_total), dtype=np.float64)
        self._G_buf = np.empty(max(1, N * plan.blk_total), dtype=np.float64)
        self._P_buf = np.empty((N, max(1, plan.size)), dtype=np.int64)
        self._td_d = np.empty((max(1, plan.n_single), N), dtype=np.float64)
        self._td_l = np.empty((max(1, plan.n_single), N), dtype=np.float64)
        self._td_u = np.empty((max(1, plan.n_single), N), dtype=np.float64)
        self._Lo_blk = np.zeros((N, max(1, plan.size)), dtype=np.float64)
        self._Up_blk = np.zeros((N, max(1, plan.size)), dtype=np.float64)
        self._x_perm = np.empty((N, max(1, plan.size)), dtype=np.float64)
        self._J_chem = None
        self._W = None
        self._C = None
        self._Sc = None
        self._scpiv = None

    def update_transport(self, diag_t, sub_t, sup_t, pinned):
        """Bind updated per-step transport diagonals without reallocating workspace."""
        expected = (
            (diag_t, self.diag_t.shape),
            (sub_t, self.sub_t.shape),
            (sup_t, self.sup_t.shape),
            (pinned, self.pinned.shape),
        )
        if any(np.shape(arr) != shape for arr, shape in expected):
            raise ValueError("update_transport: shape differs from the SCC plan workspace")
        self.diag_t = np.array(diag_t, dtype=np.float64, order='C', copy=True)
        self.sub_t = np.array(sub_t, dtype=np.float64, order='C', copy=True)
        self.sup_t = np.array(sup_t, dtype=np.float64, order='C', copy=True)
        self.pinned = np.array(pinned, dtype=np.bool_, order='C', copy=True)
        self._J_chem = None
        self._W = self._C = self._Sc = self._scpiv = None

    def factor(self, J_chem, h):
        self._J_chem = None
        self._W = self._C = self._Sc = self._scpiv = None
        p = self.plan
        J_arr = np.array(J_chem, dtype=np.float64, order='C', copy=True)
        inv_hg = 1.0 / (h * GAMMA)
        ok = bool(self._nb.scc_factor(
            J_arr, self.diag_t, self.sub_t, self.sup_t, self.pinned, inv_hg,
            p.perm_y, p.comp_starts, p.comp_sizes, p.blk_offsets, p.single_idx,
            self._LU_buf, self._G_buf, self._P_buf, self._td_d, self._td_l, self._td_u,
            self._Lo_blk, self._Up_blk,
        ))
        if ok:
            self._J_chem = J_arr
        return ok

    def solve(self, rhs):
        if self._J_chem is None:
            raise RuntimeError("factor() must succeed before solve()")
        p = self.plan
        x_out = np.empty((self.N, self.S_tot), dtype=np.float64)
        ok = self._nb.scc_solve(
            self._J_chem, self.pinned, p.perm_y, p.comp_starts, p.comp_sizes, p.blk_offsets,
            p.single_idx, p.up_comp_starts, p.up_row_local, p.up_col_perm, p.up_row_orig,
            p.up_col_orig, self._LU_buf, self._G_buf, self._P_buf, self._td_d, self._td_l,
            self._td_u, self._Lo_blk, self._x_perm, np.ascontiguousarray(rhs, dtype=np.float64),
            x_out,
        )
        return x_out if ok else None

    def factor_bordered(self, B, C, Dz):
        self._W = self._C = self._Sc = self._scpiv = None
        if self._J_chem is None:
            raise RuntimeError("factor() must succeed before factor_bordered()")
        p = self.plan
        m = Dz.shape[0]
        B_c = np.ascontiguousarray(B, dtype=np.float64)
        C_c = np.array(C, dtype=np.float64, order='C', copy=True)
        Dz_c = np.ascontiguousarray(Dz, dtype=np.float64)
        W_perm = np.empty((self.N, max(1, p.size), m), dtype=np.float64)
        W_out = np.empty((self.N, self.S_tot, m), dtype=np.float64)
        Sc = np.empty((m, m), dtype=np.float64)
        scpiv = np.empty(m, dtype=np.int64)
        ok = self._nb.schur_factor(
            self._J_chem, self.pinned, p.perm_y, p.comp_starts, p.comp_sizes, p.blk_offsets,
            p.single_idx, p.up_comp_starts, p.up_row_local, p.up_col_perm, p.up_row_orig,
            p.up_col_orig, self._LU_buf, self._G_buf, self._P_buf, self._td_d, self._td_l,
            self._td_u, self._Lo_blk, W_perm, B_c, C_c, Dz_c, W_out, Sc, scpiv,
        )
        if not ok:
            return False
        self._W = W_out
        self._C = C_c
        self._Sc = Sc
        self._scpiv = scpiv
        return True

    def solve_bordered(self, rhs, rhs_z):
        if self._Sc is None:
            raise RuntimeError("factor_bordered() must succeed after factor() before solve_bordered()")
        p = self.plan
        x_out = np.empty((self.N, self.S_tot), dtype=np.float64)
        z_out = np.empty(self._Sc.shape[0], dtype=np.float64)
        ok = self._nb.schur_solve(
            self._J_chem, self.pinned, p.perm_y, p.comp_starts, p.comp_sizes, p.blk_offsets,
            p.single_idx, p.up_comp_starts, p.up_row_local, p.up_col_perm, p.up_row_orig,
            p.up_col_orig, self._LU_buf, self._G_buf, self._P_buf, self._td_d, self._td_l,
            self._td_u, self._Lo_blk, self._x_perm, self._C, self._W, self._Sc, self._scpiv,
            np.ascontiguousarray(rhs, dtype=np.float64),
            np.ascontiguousarray(rhs_z, dtype=np.float64),
            x_out, z_out,
        )
        return (x_out, z_out) if ok else (None, None)


class CompiledWorkspace:
    """Reusable array workspace for compiled monolithic integration (allocated once per structure)."""

    def __init__(self, S_tot, N, n_rates, plan):
        self.key = (S_tot, N, n_rates, plan.size, plan.blk_total, plan.n_single)
        self.S_tot = S_tot
        self.N = N
        self.plan_size = plan.size
        self.LU_buf = np.empty(max(1, N * plan.blk_total), dtype=np.float64)
        self.G_buf = np.empty(max(1, N * plan.blk_total), dtype=np.float64)
        self.P_buf = np.empty((N, max(1, plan.size)), dtype=np.int64)
        self.td_d = np.empty((max(1, plan.n_single), N), dtype=np.float64)
        self.td_l = np.empty((max(1, plan.n_single), N), dtype=np.float64)
        self.td_u = np.empty((max(1, plan.n_single), N), dtype=np.float64)
        self.Lo_blk = np.zeros((N, max(1, plan.size)), dtype=np.float64)
        self.Up_blk = np.zeros((N, max(1, plan.size)), dtype=np.float64)
        self.x_perm = np.empty((N, max(1, plan.size)), dtype=np.float64)
        self.F0 = np.empty((N, S_tot), dtype=np.float64)
        self.Fc0 = np.empty((N, S_tot), dtype=np.float64)
        self.Fc2 = np.empty((N, S_tot), dtype=np.float64)
        self.Fc3 = np.empty((N, S_tot), dtype=np.float64)
        self.F2 = np.empty((N, S_tot), dtype=np.float64)
        self.F3 = np.empty((N, S_tot), dtype=np.float64)
        self.Y2 = np.empty((N, S_tot), dtype=np.float64)
        self.Y3 = np.empty((N, S_tot), dtype=np.float64)
        self.Ynew = np.empty((N, S_tot), dtype=np.float64)
        self.K0 = np.empty((N, S_tot), dtype=np.float64)
        self.K1 = np.empty((N, S_tot), dtype=np.float64)
        self.K2 = np.empty((N, S_tot), dtype=np.float64)
        self.K3 = np.empty((N, S_tot), dtype=np.float64)
        self.w_vec = np.empty((N, S_tot), dtype=np.float64)
        self.Cbar = np.empty((N, S_tot), dtype=np.float64)
        self.rhs_tmp = np.empty((N, S_tot), dtype=np.float64)
        self.J_chem = np.zeros((N, S_tot, S_tot), dtype=np.float64)
        self.R0 = np.empty((N, n_rates), dtype=np.float64)
        self.R2 = np.empty((N, n_rates), dtype=np.float64)
        self.R3 = np.empty((N, n_rates), dtype=np.float64)
        self.dRw = np.empty((N, n_rates), dtype=np.float64)
        self.top_flux = np.zeros(S_tot, dtype=np.float64)
        self.top_adv = np.zeros(S_tot, dtype=np.float64)
        self.bot_flux = np.zeros(S_tot, dtype=np.float64)
        self.bot_adv = np.zeros(S_tot, dtype=np.float64)
        self.nonlocal_out = np.zeros(S_tot, dtype=np.float64)
        self.rxn_amounts = np.zeros(S_tot, dtype=np.float64)
        self.rate_amounts = np.zeros(n_rates, dtype=np.float64)
        self.counters = np.zeros(17, dtype=np.int64)
        self.step_info = np.zeros(4, dtype=np.float64)
        self._res_cap = -1
        self.ensure_reservoir(0)

    def ensure_reservoir(self, m):
        cap = max(1, int(m))
        if self._res_cap == cap:
            return
        self._res_cap = cap
        self.C_node0 = np.zeros((cap, self.S_tot), dtype=np.float64)
        self.C_diag = np.zeros((cap, self.N), dtype=np.float64)
        self.B_res = np.zeros((self.N, self.S_tot, cap), dtype=np.float64)
        self.W_perm = np.empty((self.N, max(1, self.plan_size), cap), dtype=np.float64)
        self.Dz_res = np.empty((cap, cap), dtype=np.float64)
        self.Sc_res = np.empty((cap, cap), dtype=np.float64)
        self.scpiv_res = np.empty(cap, dtype=np.int64)
        self.rhs_z = np.empty(cap, dtype=np.float64)
        self.z_out = np.empty(cap, dtype=np.float64)
        self.dz_accum = np.zeros(cap, dtype=np.float64)

    def zero_outputs(self):
        self.top_flux.fill(0.0)
        self.top_adv.fill(0.0)
        self.bot_flux.fill(0.0)
        self.bot_adv.fill(0.0)
        self.nonlocal_out.fill(0.0)
        self.rxn_amounts.fill(0.0)
        self.rate_amounts.fill(0.0)
        self.dz_accum.fill(0.0)
        self.counters.fill(0)
        self.step_info.fill(0.0)


@dataclass
class MonolithicResult:
    """Output of one monolithic Rodas3 integration over [t0, t0 + dt]."""

    Y_end: np.ndarray            # (S_tot, N)
    top_flux: np.ndarray         # (S_tot,)
    top_adv: np.ndarray          # (S_tot,)
    bot_flux: np.ndarray         # (S_tot,)
    bot_adv: np.ndarray          # (S_tot,)
    nonlocal_out: np.ndarray     # (S_tot,)
    rxn_amounts: np.ndarray      # (S_tot,)
    rate_amounts: np.ndarray     # (n_rates,)
    stats: MonolithicSolverStats
    dz_accum: np.ndarray | None = None
    unresolved_crossings: int = 0
    cycle_turns: int = 0


def _failed_work(c, wall_time, backend, recompiles=0):
    """Work of a solve that ended with an error. The step sizes stay empty, because none of its steps counts."""
    return MonolithicSolverStats(
        accepted_steps=int(c[0]), rejected_steps=int(c[1]), positivity_rejected=int(c[2]), attempts=int(c[3]),
        rhs_evals=int(c[4]), jac_evals=int(c[5]), lu_factorizations=int(c[6]), linear_solves=int(c[7]),
        ph_root_failures=int(c[8]), wall_time=wall_time, backend=backend, recompiles=recompiles)


def _raise_solver_error(err_cls, reason, time_val, step_size, *, species=None, node=None, work=None):
    loc = '' if species is None else f", species={species!r}, node={node}"
    msg = (f"monolithic solver failed ({reason}) at t={time_val:.17g}, "
           f"h={step_size:.17g}{loc}")
    error = err_cls(msg, reason=reason, time=float(time_val), step_size=float(step_size),
                    species=species, node=node)
    error._work = work
    raise error


def _time_row(names):
    return names.index('TIME') if 'TIME' in names else -1


def integrate_compiled(run, ws, plan, tr, res, Y0, dt, t0, max_step, P_T, PG_T,
                       rate_theta, rtol, atol, floor, res_floor, max_attempts,
                       recompiles, err_cls, crossing_limit=_monolithic_checks.CROSSING_LIMIT, *, cycle_limit=-1):
    """Run the compiled Rodas3 monolithic driver over [t0, t0 + dt]."""
    ws.ensure_reservoir(res.m)
    ws.zero_outputs()
    ws.counters[12] = crossing_limit
    # The driver reads these inputs before clearing the output counters.
    ws.counters[14] = cycle_limit
    ws.counters[16] = _time_row(tr.names)
    Y_ns = np.array(Y0.T, dtype=np.float64, order='C')  # the driver overwrites it
    ms = math.inf if max_step is None else float(max_step)
    t_wall0 = time.perf_counter()
    run(
        Y_ns, float(dt), float(t0), ms, P_T, PG_T, int(tr.ph_row),
        tr.diag_t, tr.sub_t, tr.sup_t, tr.rhs_const, tr.pinned, res.pinned_eff,
        tr.masses, tr.volumes, rate_theta,
        tr.is_transported, tr.bc_top_kind, tr.bc_bot_kind, tr.bc_top_val, tr.bc_bot_val,
        tr.L_face, tr.R_face, tr.q_top, tr.q_bot, tr.exch_weight, tr.exch_c0,
        res.res_idx, res.S, res.m0, res.den, res.eps, res.Wsum, res_floor,
        res.alpha, res.Wirr, ws.C_node0, ws.C_diag, ws.B_res, ws.W_perm,
        ws.Dz_res, ws.Sc_res, ws.scpiv_res, ws.rhs_z, ws.z_out, ws.dz_accum,
        float(rtol), atol, floor, int(max_attempts),
        plan.perm_y, plan.comp_starts, plan.comp_sizes, plan.blk_offsets, plan.single_idx,
        plan.up_comp_starts, plan.up_row_local, plan.up_col_perm, plan.up_row_orig, plan.up_col_orig,
        ws.LU_buf, ws.G_buf, ws.P_buf, ws.td_d, ws.td_l, ws.td_u, ws.Lo_blk, ws.Up_blk, ws.x_perm,
        ws.F0, ws.Fc0, ws.Fc2, ws.Fc3, ws.F2, ws.F3, ws.Y2, ws.Y3, ws.Ynew,
        ws.K0, ws.K1, ws.K2, ws.K3, ws.w_vec, ws.Cbar, ws.rhs_tmp,
        ws.J_chem, ws.R0, ws.R2, ws.R3, ws.dRw,
        ws.top_flux, ws.top_adv, ws.bot_flux, ws.bot_adv, ws.nonlocal_out,
        ws.rxn_amounts, ws.rate_amounts,
        ws.counters, ws.step_info,
    )
    wall = time.perf_counter() - t_wall0
    code = int(ws.counters[9])
    if code != 0:
        vs, vn = int(ws.counters[10]), int(ws.counters[11])
        sp_name = tr.names[vs] if 0 <= vs < tr.S_tot else None
        node_idx = vn if sp_name is not None and vn >= 0 else None
        _raise_solver_error(
            err_cls, _FAILURE_REASONS[code], ws.step_info[2], ws.step_info[3],
            species=sp_name, node=node_idx, work=_failed_work(ws.counters, wall, 'compiled', recompiles))
    c = ws.counters
    stats = MonolithicSolverStats(
        accepted_steps=int(c[0]),
        rejected_steps=int(c[1]),
        positivity_rejected=int(c[2]),
        attempts=int(c[3]),
        newton_iterations=0,
        rhs_evals=int(c[4]),
        jac_evals=int(c[5]),
        lu_factorizations=int(c[6]),
        linear_solves=int(c[7]),
        ph_root_failures=int(c[8]),
        min_step=float(ws.step_info[0]),
        max_step_taken=float(ws.step_info[1]),
        wall_time=wall,
        recompiles=int(recompiles),
        clamp_count=0,
        negative_policy_events=0,
        backend='compiled',
    )
    return MonolithicResult(
        Y_end=np.ascontiguousarray(Y_ns.T),
        top_flux=ws.top_flux.copy(),
        top_adv=ws.top_adv.copy(),
        bot_flux=ws.bot_flux.copy(),
        bot_adv=ws.bot_adv.copy(),
        nonlocal_out=ws.nonlocal_out.copy(),
        rxn_amounts=ws.rxn_amounts.copy(),
        rate_amounts=ws.rate_amounts.copy(),
        stats=stats,
        dz_accum=ws.dz_accum[:res.m].copy() if res.m > 0 else None,
        unresolved_crossings=int(c[13]), cycle_turns=int(c[15]),
    )


def _numpy_transport_rhs(tr, Y_sn):
    """Compute F_transport (S_tot, N) from Y_sn (S_tot, N)."""
    out = tr.diag_t * Y_sn + tr.rhs_const
    out[:, 1:] += tr.sub_t * Y_sn[:, :-1]
    out[:, :-1] += tr.sup_t * Y_sn[:, 1:]
    return out


def _numpy_res_add_rhs(tr, res, Y_sn, Fc, F):
    """Add reservoir irrigation forcing and node-0 reservoir dz/dt onto F (S_tot, N)."""
    if res.m == 0:
        return
    for k, s in enumerate(res.res_idx):
        z = float(Y_sn[s, 0])
        free_n = ~tr.pinned[s, 1:]
        F[s, 1:] += np.where(free_n, res.alpha[k, 1:] * z, 0.0)
        L0 = tr.L_face[s, 0]
        R0 = tr.R_face[s, 0]
        c1 = float(Y_sn[s, 1])
        j_half = L0 * (z - c1) + (L0 + R0) * c1
        irr = float(res.Wirr[k, 1:] @ (Y_sn[s, 1:] - z))
        F[s, 0] = (-j_half + res.m0[k] * Fc[s, 0] + irr + res.S[k]) / res.den[k]


def _numpy_build_border(tr, res, J_chem, h):
    """Build bordered Schur blocks B (N, S_tot, m), C (m, N, S_tot), Dz (m, m)."""
    m = res.m
    inv_hg = 1.0 / (h * GAMMA)
    B = np.zeros((tr.N, tr.S_tot, m), dtype=np.float64)
    C_mat = np.zeros((m, tr.N, tr.S_tot), dtype=np.float64)
    Dz = np.zeros((m, m), dtype=np.float64)
    free0 = ~tr.pinned[:, 0]
    for k, s in enumerate(res.res_idx):
        ek = res.eps[k]
        inv_den = 1.0 / res.den[k]
        B[0, free0, k] = -J_chem[0, free0, s]
        C_mat[k, 0, free0] = -ek * J_chem[0, s, free0]
        if tr.N > 1 and not tr.pinned[s, 1]:
            B[1, s, k] = -tr.sub_t[s, 0]
            C_mat[k, 1, s] = tr.R_face[s, 0] * inv_den
        free_n = ~tr.pinned[s, 1:]
        B[1:, s, k] -= np.where(free_n, res.alpha[k, 1:], 0.0)
        C_mat[k, 1:, s] -= np.where(free_n, res.Wirr[k, 1:] * inv_den, 0.0)
        Dz[k, :] = -ek * J_chem[0, s, res.res_idx]
        Dz[k, k] += inv_hg + (tr.L_face[s, 0] + res.Wsum[k]) * inv_den
    return B, C_mat, Dz


def _numpy_solve_linear(solver, res, rhs_sn):
    """Solve M x = rhs_sn (or bordered system when res.m > 0); returns (S_tot, N) or None."""
    if res.m == 0:
        sol_ns = solver.solve(rhs_sn.T)
        return None if sol_ns is None else sol_ns.T
    rhs_z = rhs_sn[res.res_idx, 0]
    x_ns, z = solver.solve_bordered(rhs_sn.T, rhs_z)
    if x_ns is None:
        return None
    x_ns[0, res.res_idx] = z
    return x_ns.T


def _numpy_eval_rhs(tr, res, program, constants, nodes, Y_sn):
    """Evaluate (F_total, F_chem, ok, ph_fail) in (S_tot, N) layout."""
    if program is None:
        Fc = np.zeros_like(Y_sn)
        ph_fail = False
    else:
        Fc = program.rhs(Y_sn, constants, nodes)
        ph_fail = tr.ph_row >= 0 and bool(np.isnan(Fc[tr.ph_row]).any())
    if ph_fail:
        return None, Fc, False, True
    if tr.ph_row >= 0:
        ok = bool(np.isfinite(Fc[tr.active_idx]).all())
    else:
        ok = bool(np.isfinite(Fc).all())
    if not ok:
        return None, Fc, False, False
    F = Fc + _numpy_transport_rhs(tr, Y_sn)
    F[tr.pinned] = 0.0
    _numpy_res_add_rhs(tr, res, Y_sn, Fc, F)
    if not np.isfinite(F).all():
        return None, Fc, False, False
    return F, Fc, True, False


_TANGENT_ROUNDOFF = 1e-3


def _tangent_band(floor, atol, nodes=1):
    """Per species and node: lower edge -atol of the kink band (NaN if not guarded). Per species: the new state."""
    atol, guarded = np.asarray(atol, dtype=np.float64)[:, None], np.isfinite(floor)[:, None]
    # A 'clip' entry is guarded after it ran out. Its rates have no slope at or below zero,
    # so its tangent is taken above zero.
    return (np.repeat(np.where(guarded, -atol, np.nan), nodes, axis=1),
            np.where(guarded, 0.0, _monolithic_checks.CLIP_TANGENT * atol))


def _tangent_state(Y, F, band):
    """Use the tangent above zero for guarded entries between the band edge and 1e-3 of it, with F > 0.

    Below zero the rate floor suppresses sink derivatives. Close to the kink,
    a positive total RHS can move a stage onto the active side. The band omits
    round-off near zero. Return None if every entry keeps its original tangent.
    """
    edge, state = band
    mask = (Y >= edge) & (Y < _TANGENT_ROUNDOFF * edge) & (F > 0.0)
    return np.where(mask, state, Y) if mask.any() else None


def _numpy_eval_jac(tr, res, program, constants, nodes, Y_sn, band, watch):
    """Evaluate (F_total, F_chem, J_chem, ok, ph_fail, Y_tan)."""
    if program is None:
        Fc = np.zeros_like(Y_sn)
        J_chem = np.zeros((tr.N, tr.S_tot, tr.S_tot), dtype=np.float64)
        ph_fail = False
    else:
        source = program if watch is None else watch
        Fc, J_chem = source.rhs_jac(Y_sn, constants, nodes)
        ph_fail = tr.ph_row >= 0 and bool(np.isnan(Fc[tr.ph_row]).any())
    if ph_fail:
        return None, Fc, J_chem, False, True, None
    act = tr.active_idx
    ok_f = bool(np.isfinite(Fc[act]).all())
    ok_j = bool(np.isfinite(J_chem[:, act][:, :, act]).all())
    if not (ok_f and ok_j):
        return None, Fc, J_chem, False, False, None
    F = Fc + _numpy_transport_rhs(tr, Y_sn)
    F[tr.pinned] = 0.0
    _numpy_res_add_rhs(tr, res, Y_sn, Fc, F)
    if not np.isfinite(F).all():
        return None, Fc, J_chem, False, False, None
    Y_tan = None if program is None else _tangent_state(Y_sn, F, band)
    if Y_tan is not None:
        if watch is None:
            Fc_tan, J_chem = program.rhs_jac(Y_tan, constants, nodes)
        else:
            Fc_tan, J_chem = watch.rhs_jac(Y_tan, constants, nodes, tangent=True)
        if (not np.isfinite(Fc_tan).all()
                or not np.isfinite(J_chem[:, act][:, :, act]).all()):
            return None, Fc, J_chem, False, False, None
    return F, Fc, J_chem, True, False, Y_tan


def _numpy_book_species_fluxes(tr, h, s, Cbar, Fc_bar,
                               top_flux, top_adv, bot_flux, bot_adv, nonlocal_out):
    top_adv[s] += -h * tr.q_top[s] * Cbar[s, 0]
    bot_adv[s] += h * tr.q_bot[s] * Cbar[s, -1]
    tk = tr.bc_top_kind[s]
    if tk == _BC_DIRICHLET:
        j_half = tr.L_face[s, 0] * Cbar[s, 0] + tr.R_face[s, 0] * Cbar[s, 1]
        top_flux[s] += h * (-j_half + tr.masses[s, 0] * Fc_bar[s, 0])
    elif tk == _BC_RESERVOIR:
        top_flux[s] += h * tr.masses[s, 0] * Fc_bar[s, 0]
    elif tk == _BC_NEUMANN:
        top_flux[s] += -h * (tr.bc_top_val[s] + tr.q_top[s] * Cbar[s, 0])
    else:
        top_flux[s] += -h * tr.bc_top_val[s]
    bk = tr.bc_bot_kind[s]
    if bk == _BC_DIRICHLET:
        j_end = tr.L_face[s, -1] * Cbar[s, -2] + tr.R_face[s, -1] * Cbar[s, -1]
        bot_flux[s] += h * (j_end + tr.masses[s, -1] * Fc_bar[s, -1])
    elif bk == _BC_NEUMANN:
        bot_flux[s] += h * (-tr.bc_bot_val[s] + tr.q_bot[s] * Cbar[s, -1])
    else:
        bot_flux[s] += -h * tr.bc_bot_val[s]
    if np.any(tr.exch_weight[s]):
        c0 = Cbar[s, 0] if tk == _BC_RESERVOIR else tr.exch_c0[s]
        nonlocal_out[s] += h * float(tr.exch_weight[s] @ (Cbar[s] - c0))


def _numpy_book_step(tr, res, h, Y, K0, K1, K2, K3, Fc0, Fc2, Fc3, J_chem,
                     program, constants, nodes, rate_theta, Y2, Y3,
                     top_flux, top_adv, bot_flux, bot_adv, nonlocal_out,
                     rxn_amounts, rate_amounts, dz_accum, *, Y_tan):
    """Book exact discrete conservation functionals for one accepted NumPy step."""
    w = B_VEC[0] * K0 + B_VEC[1] * K1 + B_VEC[2] * K2 + B_VEC[3] * K3
    Cbar = Y + _CBAR_K0 * K0 + _CBAR_K2 * K2 + w
    Jw = np.einsum('nij,jn->in', J_chem, w)
    Fc_bar = _B12 * Fc0 + B_VEC[2] * Fc2 + B_VEC[3] * Fc3 + Jw
    rxn_amounts += h * np.einsum('sn,sn->s', tr.masses, Fc_bar)
    for s in range(tr.S_tot):
        if tr.is_transported[s]:
            _numpy_book_species_fluxes(
                tr, h, s, Cbar, Fc_bar, top_flux, top_adv, bot_flux, bot_adv, nonlocal_out)
    if res.m > 0:
        idx = res.res_idx
        L0 = tr.L_face[idx, 0]
        R0 = tr.R_face[idx, 0]
        sLR = L0 + R0
        j0 = L0 * (Y[idx, 0] - Y[idx, 1]) + sLR * Y[idx, 1]
        j2 = L0 * (Y2[idx, 0] - Y2[idx, 1]) + sLR * Y2[idx, 1]
        j3 = L0 * (Y3[idx, 0] - Y3[idx, 1]) + sLR * Y3[idx, 1]
        j_half = _B12 * j0 + B_VEC[2] * j2 + B_VEC[3] * j3 + L0 * w[idx, 0] + R0 * w[idx, 1]
        dz = M_VEC[0] * K0[idx, 0] + M_VEC[2] * K2[idx, 0] + M_VEC[3] * K3[idx, 0]
        top_flux[idx] += -h * j_half - res.m0 * dz
        dz_accum += dz
    if program is not None and rate_amounts.size > 0:
        R0, dRw = program.rates_jvp(Y, w, constants, nodes)
        if Y_tan is not None:
            # The ledger's rate and species derivatives use the same tangent state.
            dRw = program.rates_jvp(Y_tan, w, constants, nodes)[1]
        R2 = np.asarray(program.rates(Y2, constants, nodes), dtype=np.float64)
        R3 = np.asarray(program.rates(Y3, constants, nodes), dtype=np.float64)
        Rbar = _B12 * R0 + B_VEC[2] * R2 + B_VEC[3] * R3 + dRw
        rate_amounts += h * np.einsum('n,rn,rn->r', tr.volumes, rate_theta, Rbar)


def _numpy_stages(tr, res, solver, program, constants, nodes, h, Y, F0, stats_c):
    """Execute the 4 Rodas3 stages on the NumPy backend."""
    inv_h = 1.0 / h
    stats_c[7] += 1
    K0 = _numpy_solve_linear(solver, res, F0)
    if K0 is None:
        return None, 1
    stats_c[7] += 1
    K1 = _numpy_solve_linear(solver, res, F0 + (C[1][0] * inv_h) * K0)
    if K1 is None:
        return None, 1
    Y2 = np.where(res.pinned_eff, Y, Y + A[2][0] * K0)
    stats_c[4] += 1
    F2, Fc2, ok, ph_fail = _numpy_eval_rhs(tr, res, program, constants, nodes, Y2)
    if not ok:
        if ph_fail:
            stats_c[8] += 1
            return None, 2
        return None, 1
    stats_c[7] += 1
    K2 = _numpy_solve_linear(solver, res, F2 + inv_h * (C[2][0] * K0 + C[2][1] * K1))
    if K2 is None:
        return None, 1
    Y3 = np.where(res.pinned_eff, Y, Y + A[3][0] * K0 + A[3][2] * K2)
    stats_c[4] += 1
    F3, Fc3, ok, ph_fail = _numpy_eval_rhs(tr, res, program, constants, nodes, Y3)
    if not ok:
        if ph_fail:
            stats_c[8] += 1
            return None, 2
        return None, 1
    stats_c[7] += 1
    K3 = _numpy_solve_linear(solver, res, F3 + inv_h * (C[3][0] * K0 + C[3][1] * K1 + C[3][2] * K2))
    if K3 is None:
        return None, 1
    return (K0, K1, K2, K3, Y2, Y3, Fc2, Fc3), 0


def _numpy_initial_step(tr, res, program, constants, nodes, Y, dt, t0, ms, rtol, atol, c, err_cls,
                        band, watch, cycle_limit):
    c[4] += 1
    c[5] += 1
    F0, Fc0, J_chem, ok, ph_fail, Y_tan = _numpy_eval_jac(tr, res, program, constants, nodes, Y, band, watch)
    if not ok:
        c[8] += int(ph_fail)
        _raise_solver_error(err_cls, 'ph_root' if ph_fail else 'nonfinite', t0, dt)
    if watch is not None and cycle_limit >= 0:
        watch.start_turns(_time_row(tr.names), rtol, atol)
    active_mask = ~res.pinned_eff
    scale0 = atol[:, None] + rtol * np.abs(Y)
    d1 = float(np.max(np.abs(F0[active_mask]) / scale0[active_mask], initial=0.0))
    if not math.isfinite(d1):
        _raise_solver_error(err_cls, 'nonfinite', t0, dt)
    h_cap = min(dt, ms)
    h = h_cap if d1 == 0.0 else min(h_cap, max(1e-8 * dt, 0.1 / d1))
    return F0, Fc0, J_chem, h, Y_tan


def _numpy_trial_error(tr, active_mask, Y, stage_out, stage_rc, rtol, atol):
    if stage_rc != 0:
        return None, math.inf
    K0, _, K2, K3 = stage_out[:4]
    Ynew = np.where(active_mask, Y + M_VEC[0] * K0 + M_VEC[2] * K2 + M_VEC[3] * K3, Y)
    if not (np.isfinite(Ynew[active_mask]).all() and np.isfinite(K3[active_mask]).all()):
        return None, math.inf
    scale = atol[:, None] + rtol * np.maximum(np.abs(Y), np.abs(Ynew))
    err = float(np.max(np.abs(K3[active_mask]) / scale[active_mask], initial=0.0))
    return Ynew, err


def _numpy_check_limits(step, is_final, t0, t, dt, attempts, max_attempts, err_cls, viol, any_step):
    sp_name, node_idx = viol
    if attempts >= max_attempts:
        _raise_solver_error(err_cls, 'attempt_limit', t0 + t, step, species=sp_name, node=node_idx)
    # A fast precipitation that uses up its metal at the start needs steps far below round-off of dt.
    smallest = 0.0 if any_step else 16.0 * _EPS * max(abs(t0 + t), dt)
    if step <= 0.0 or (not is_final and (step < smallest or t + step == t)):
        _raise_solver_error(err_cls, 'underflow', t0 + t, step, species=sp_name, node=node_idx)


def _numpy_refresh_jac(tr, res, program, constants, nodes, Y, t0, t, step, c, err_cls, band, watch,
                       cycle_limit):
    c[4] += 1
    c[5] += 1
    F0, Fc0, J_chem, ok, ph_fail, Y_tan = _numpy_eval_jac(tr, res, program, constants, nodes, Y, band, watch)
    if not ok:
        c[8] += int(ph_fail)
        _raise_solver_error(err_cls, 'ph_root' if ph_fail else 'nonfinite', t0 + t, step)
    if watch is not None and cycle_limit >= 0:
        c[10] = watch.count_turns(Y)
        if 0 < cycle_limit < c[10]:
            _raise_solver_error(err_cls, 'cycle', t0 + t, step)
    return F0, Fc0, J_chem, Y_tan


def _numpy_next_step(remaining, h, ms):
    snap_ms = ms * (1.0 + 1e-12)
    if remaining <= 1.01 * h and remaining <= snap_ms:
        return remaining, True
    if h >= ms and ms < remaining < 1.5 * ms:
        return 0.5 * remaining, False
    step = min(h, ms)
    if remaining <= step:
        return remaining, True
    return step, False


def _numpy_violates_floor(tr, res, Ynew, guarded, floor, res_floor, base_active):
    if np.any(guarded):
        bad = (Ynew[guarded] < floor[guarded, None]) & base_active[guarded]
        if np.any(bad):
            g_rows, n_cols = np.nonzero(bad)
            s_idx = int(np.flatnonzero(guarded)[g_rows[0]])
            return tr.names[s_idx], int(n_cols[0])
    if res.m > 0:
        for k, s in enumerate(res.res_idx):
            fl = float(res_floor[k])
            if math.isfinite(fl) and Ynew[s, 0] < fl:
                return tr.names[s], 0
    return None, None


def _numpy_violates_clip(h, Y, Ynew, stages, Fc0, J_chem, low, program, constants):
    """Return (row, node) of a 'clip' entry that the chemistry overdraws.

    An entry passes if a smaller step cannot help: it is below the floor already, or the
    chemistry removes as much without the species, at the start or at the end of the step.
    """
    K0, K1, K2, K3, Y2, _, Fc2, Fc3 = stages
    for s, n in zip(*np.nonzero((Ynew < low[:, None]) & (Y >= low[:, None]))):
        w = B_VEC[0] * K0[:, n] + B_VEC[1] * K1[:, n] + B_VEC[2] * K2[:, n] + B_VEC[3] * K3[:, n]
        booked = _B12 * Fc0[s, n] + B_VEC[2] * Fc2[s, n] + B_VEC[3] * Fc3[s, n] + J_chem[n, s] @ w
        ends = np.stack((Y[:, n], Y2[:, n]), axis=1)
        ends[s] = 0.0
        without = program.rhs(ends, constants, np.array([n, n]))[s]
        less = h * (without - booked)
        if not (np.isfinite(less) & (less <= -low[s])).any():
            return int(s), int(n)
    return None, None


def _numpy_growth(h, tr, res, s, rates, sink):
    """Return the growth of species s in two implicit half steps from each of these rates, plus what its own sink takes back."""
    n, own, above, below = np.arange(tr.N), tr.diag_t[s].copy(), tr.sup_t[s].copy(), tr.sub_t[s].copy()
    move = []
    for k in np.flatnonzero(res.res_idx == s):
        # The terms of _numpy_res_add_rhs. The water and node 1 share their entries with the transport, which can cancel them.
        own[0], above[0] = -(tr.L_face[s, 0] + res.Wsum[k]) / res.den[k], (res.Wirr[k, 1] - tr.R_face[s, 0]) / res.den[k]
        below[0] += res.alpha[k, 1]
        sink[0] = sink[0] * res.m0[k] / res.den[k]
        move += [(res.alpha[k, 2:], n[2:], 0 * n[2:]), (res.Wirr[k, 2:] / res.den[k], 0 * n[2:], n[2:])]
    rates[:, res.pinned_eff[s]] = 0.0
    move += [(own + sink, n, n), (above, n[:-1], n[1:]), (below, n[1:], n[:-1])]
    value, row, column = (np.concatenate(part) for part in zip(*move))
    try:
        solve = splu(csc_matrix(((row == column) - 0.5 * h * value, (row, column)))).solve
    except RuntimeError:
        # The matrix is singular, for example with strong flow into a node. A shorter step has an answer.
        return np.full_like(rates, np.inf)
    first = solve(0.5 * h * rates.T)
    return (first + solve(first)).T * (1.0 - h * sink)


def _numpy_holds_back_growth(h, tr, res, program, constants, Y, Ynew, atol, band, J_chem, low):
    """Return (row, node) of a small held entry that would refill in such a step. Release a 'clip' entry that feeds itself."""
    edge, state = band
    clip = state > 0.0
    ran_out = clip & ~np.isnan(edge)
    # An entry within one atol of zero is too small for the error test. A released one below zero follows its own rate.
    small = (Y >= -atol[:, None]) & (Y < atol[:, None]) & ~res.pinned_eff
    # The tangent holds a 'raise' species in all nodes in which it has a sink of its own.
    tested = small & np.where(clip, ran_out & ((Y > 0.0) | np.isfinite(edge)),
                              (edge < 0.0) & (np.einsum('nss->sn', J_chem) < 0.0))
    tested &= clip | ran_out.any() | np.isnan(low)[:, None]
    # A species that ran out in one node is small in others too, and the refill can start there.
    tested |= small & np.isnan(edge) & tested.any(axis=1)[:, None]
    if not tested.any():
        return None, None
    release, nodes = [], np.tile(np.arange(tr.N), 3)
    # An entry that starts below zero sees no sink, so the end of its step proves nothing.
    reached = np.where(Y < 0.0, 0.0, np.maximum(Ynew, 0.0))
    for part in (0.25, 0.5, 1.0):
        now = (1.0 - part) * Y + part * Ynew
        for s in np.flatnonzero(tested.any(axis=1)):
            # Where would this species go from its start, if all others were as they are at this part of the step?
            flat, state = np.where(small[s], atol[s], Y[s]), np.tile(now, 3)
            state[s] = np.concatenate((Y[s], flat, np.zeros(tr.N)))
            at_start, at_flat, bare = program.own_rate(s, state, constants, nodes).reshape(3, tr.N)
            # The end of a sink shows only at one atol. A profile at rest can grow there, but not from its own values,
            # as long as the others keep it at rest.
            rates = []
            for start, rate in ((Y[s], at_start), (flat, at_flat)):
                profile, Fc = now.copy(), np.zeros_like(now)
                profile[s], Fc[s] = start, rate
                F = Fc + _numpy_transport_rhs(tr, profile)
                _numpy_res_add_rhs(tr, res, profile, Fc, F)
                rates.append(F[s])
            # Its own sink is a line through zero, so it takes less where the supply does not reach.
            slope = at_flat - bare
            sink = np.fmin(0.0, slope / np.where(flat > 0.0, flat, np.inf))
            if part == 1.0:
                # The start of such a growth is now inside a short step, and the tangent above zero would never let it go.
                release.append((s, clip[s] & tested[s] & (rates[1] > 0.0) & (slope > 0.0)))
            growth, share = _numpy_growth(h, tr, res, s, np.array(rates), sink), _monolithic_checks.CLIP_GROWTH
            held = tested[s] & (share * (growth - share * atol[s]) > reached[s]).all(axis=0)
            if held.any():
                return int(s), int(np.argmax(held))
    for s, nodes in release:
        edge[s, nodes] = np.inf
    return None, None


def _numpy_supplied_level(program, constants, nodes, h, low, held, supply):
    """Return the state with each held species at the value to which its supply lifts it against its sinks."""
    level, moving = low, np.ones(len(nodes), bool)
    for k in range(_monolithic_checks.LEVEL_ROUNDS):
        R, J = program.rhs_jac(level, constants, nodes)
        if k == 0:
            R_low = R
        with np.errstate(all='ignore'):
            move = (supply + h * (R - R_low) - (level - low)) / (1.0 - h * np.minimum(np.einsum('nss->sn', J), 0.0))
        move = np.where(held & moving & np.isfinite(move), move, 0.0)
        level = np.maximum(level + move, low)
        moving = moving & (np.abs(move) > 0.1 * np.abs(level)).any(axis=0)
        if not moving.any():
            break
    return level


def _numpy_misdirects(h, program, constants, Y, Ynew, Y_tan, stages, J_chem, atol, rtol, band, low):
    """Return (row, node) of a held entry whose sinks change their shares in such a step."""
    edge, state = band
    held = (Y_tan != Y) & (((state > 0.0) & ~np.isnan(edge)).any() | np.isnan(low)[:, None])
    nodes = np.flatnonzero(held.any(axis=0))
    if not len(nodes):
        return None, None
    held, J0 = held[:, nodes], J_chem[nodes]
    w = sum(b * K[:, nodes] for b, K in zip(B_VEC, stages))
    supply = -h * w * np.einsum('nss->sn', J0)
    most = _monolithic_checks.CLIP_GROWTH * (atol[:, None] + rtol * np.abs(Y[:, nodes]))
    for part in (0.5, 1.0):
        now = np.where(held, Y_tan[:, nodes], (1.0 - part) * Y[:, nodes] + part * Ynew[:, nodes])
        now = _numpy_supplied_level(program, constants, nodes, h, now, held, supply)
        J = program.rhs_jac(now, constants, nodes)[1]
        for s, i in zip(*np.nonzero(held & (np.einsum('nss->sn', J) < 0.0))):
            # The step books J0[i, :, s] * w for the partners, with the sinks of this state it would be the other term.
            miss = np.abs(h * w[s, i] * (J[i, :, s] * J0[i, s, s] / J[i, s, s] - J0[i, :, s]))
            if (miss > most[:, i]).any():
                return int(s), int(nodes[i])
    return None, None


def _numpy_grow_step(err, step, ms, prev_rejected):
    fac = min(5.0, max(0.2, 0.9 * max(err, 1e-16) ** (-1.0 / 3.0)))
    if prev_rejected:
        fac = min(fac, 1.0)
    return min(fac * step, ms)


def _numpy_eval_attempt(tr, res, solver, program, constants, nodes, step, Y, F0, J_chem,
                        active_mask, rtol, atol, c, t0, t, err_cls):
    c[3] += 1
    c[6] += 1
    if not solver.factor(J_chem, step):
        _raise_solver_error(err_cls, 'singular', t0 + t, step)
    if res.m > 0:
        B, C_mat, Dz = _numpy_build_border(tr, res, J_chem, step)
        if not solver.factor_bordered(B, C_mat, Dz):
            _raise_solver_error(err_cls, 'singular', t0 + t, step)
    stage_out, stage_rc = _numpy_stages(tr, res, solver, program, constants, nodes, step, Y, F0, c)
    Ynew, err = _numpy_trial_error(tr, active_mask, Y, stage_out, stage_rc, rtol, atol)
    return stage_out, stage_rc, Ynew, err


def _numpy_loop(tr, res, solver, program, constants, rate_theta, Y, buffers, c,
                dt, t0, ms, rtol, atol, floor, res_floor, max_attempts, err_cls, crossing_limit, cycle_limit):
    clip = None if len(floor) == tr.S_tot else floor[tr.S_tot:]
    floor = floor[:tr.S_tot]
    # Steps below round-off of the model time would not advance TIME.
    any_step = clip is not None and dt >= _monolithic_checks.TIME_SHARE * abs(t0)
    nodes = np.arange(tr.N)
    base_active = ~tr.pinned
    active_mask = ~res.pinned_eff
    band = _tangent_band(floor, atol, tr.N)
    watch = None
    if crossing_limit >= 0 and program is not None and program.crossings:
        watch = _monolithic_checks.Watch(program, res)
    crossed = 0
    F0, Fc0, J_chem, h, Y_tan = _numpy_initial_step(
        tr, res, program, constants, nodes, Y, dt, t0, ms, rtol, atol, c, err_cls, band, watch, cycle_limit)
    t, min_step, max_step_taken = 0.0, math.inf, 0.0
    fresh_jac = prev_rejected = False
    consec_nonfinite = 0
    last_viol = (None, None)
    guarded = np.isfinite(floor)
    while t < dt:
        step, is_final = _numpy_next_step(dt - t, h, ms)
        _numpy_check_limits(step, is_final, t0, t, dt, c[3], max_attempts, err_cls, last_viol, any_step)
        if fresh_jac:
            F0, Fc0, J_chem, Y_tan = _numpy_refresh_jac(
                tr, res, program, constants, nodes, Y, t0, t, step, c, err_cls, band, watch, cycle_limit)
            fresh_jac = False
        stage_out, stage_rc, Ynew, err = _numpy_eval_attempt(
            tr, res, solver, program, constants, nodes, step, Y, F0, J_chem,
            active_mask, rtol, atol, c, t0, t, err_cls)
        if not math.isfinite(err):
            c[1] += 1
            consec_nonfinite += 1
            prev_rejected, last_viol = True, (None, None)
            if consec_nonfinite >= 3:
                _raise_solver_error(err_cls, 'ph_root' if stage_rc == 2 else 'nonfinite', t0 + t, step)
            h = 0.2 * step
            continue
        consec_nonfinite = 0
        if err > 1.0:
            c[1] += 1
            prev_rejected, last_viol = True, (None, None)
            h = min(0.85, max(0.2, 0.9 * max(err, 1e-16) ** (-1.0 / 3.0))) * step
            continue
        edge = band[0].copy()
        viol = _numpy_violates_floor(tr, res, Ynew, guarded, floor, res_floor, base_active)
        if viol[0] is None and clip is not None:
            s, n = _numpy_violates_clip(step, Y, Ynew, stage_out, Fc0, J_chem, clip, program, constants)
            if s is not None:
                # All checked species of these nodes: the hold of one makes the steps longer for the others.
                checked = np.isfinite(clip)
                band[0][np.ix_(checked, Ynew[s] < clip[s])] = -_monolithic_checks.CLIP_HOLD * atol[checked, None]
            else:
                if Y_tan is not None:
                    s, n = _numpy_misdirects(
                        step, program, constants, Y, Ynew, Y_tan, stage_out, J_chem, atol, rtol, band, clip)
                if s is None:
                    s, n = _numpy_holds_back_growth(
                        step, tr, res, program, constants, Y, Ynew, atol, band, J_chem, clip)
            if s is not None:
                viol = tr.names[s], n
        if viol[0] is not None:
            c[1] += 1
            c[2] += 1
            prev_rejected, last_viol = True, viol
            h = 0.5 * step
            continue
        K0, K1, K2, K3, Y2, Y3, Fc2, Fc3 = stage_out
        if watch is not None:
            share = watch.share(step, Y, Ynew, K0, K1, J_chem, rtol, atol)
            if share < 1.0:
                if crossed < crossing_limit:
                    crossed += 1
                    c[1] += 1
                    band[0][:] = edge   # a release by the refill check belongs to the end of this step
                    prev_rejected, last_viol = True, (None, None)
                    h = share * step
                    continue
                c[9] += 1
            crossed = 0
        _numpy_book_step(
            tr, res, step, Y, K0, K1, K2, K3, Fc0, Fc2, Fc3, J_chem,
            program, constants, nodes, rate_theta, Y2, Y3, *buffers, Y_tan=Y_tan)
        c[0] += 1
        min_step, max_step_taken = min(min_step, step), max(max_step_taken, step)
        Y = Ynew
        t = dt if is_final else t + step
        fresh_jac = True
        h = _numpy_grow_step(err, step, ms, prev_rejected)
        prev_rejected, last_viol = False, (None, None)
    return Y, min_step, max_step_taken


def integrate_numpy(tr, res, program, constants, rate_theta, Y0, dt, t0, max_step,
                    rtol, atol, floor, res_floor, max_attempts, err_cls, *, backend='numpy', solver=None,
                    crossing_limit=_monolithic_checks.CROSSING_LIMIT, cycle_limit=-1):
    """Run the pure-NumPy/SciPy LAPACK banded Rodas3 monolithic solver over [t0, t0 + dt]."""
    t_wall0 = time.perf_counter()
    if solver is None:
        solver = BandedLinearSolver(
            tr.S_tot, tr.N, tr.active_idx, tr.diag_t, tr.sub_t, tr.sup_t, tr.pinned)
    else:
        solver.update_transport(tr.diag_t, tr.sub_t, tr.sup_t, tr.pinned)
    dz_accum = np.zeros(max(1, res.m), dtype=np.float64)
    buffers = (
        np.zeros(tr.S_tot, dtype=np.float64), np.zeros(tr.S_tot, dtype=np.float64),
        np.zeros(tr.S_tot, dtype=np.float64), np.zeros(tr.S_tot, dtype=np.float64),
        np.zeros(tr.S_tot, dtype=np.float64), np.zeros(tr.S_tot, dtype=np.float64),
        np.zeros(rate_theta.shape[0], dtype=np.float64),
        dz_accum[:res.m],
    )
    c = [0] * 11
    ms = math.inf if max_step is None else float(max_step)
    with np.errstate(all='ignore'):
        try:
            Y, min_step, max_step_taken = _numpy_loop(
                tr, res, solver, program, constants, rate_theta, Y0.copy(), buffers, c,
                dt, t0, ms, rtol, atol, floor, res_floor, max_attempts, err_cls, crossing_limit, cycle_limit)
        except err_cls as error:
            error._work = _failed_work(c, time.perf_counter() - t_wall0, backend)
            raise
    stats = MonolithicSolverStats(
        accepted_steps=c[0], rejected_steps=c[1], positivity_rejected=c[2],
        attempts=c[3], newton_iterations=0, rhs_evals=c[4], jac_evals=c[5],
        lu_factorizations=c[6], linear_solves=c[7], ph_root_failures=c[8],
        min_step=min_step, max_step_taken=max_step_taken, wall_time=time.perf_counter() - t_wall0,
        recompiles=0, clamp_count=0, negative_policy_events=0, backend=backend,
    )
    return MonolithicResult(
        Y_end=Y, top_flux=buffers[0], top_adv=buffers[1], bot_flux=buffers[2],
        bot_adv=buffers[3], nonlocal_out=buffers[4], rxn_amounts=buffers[5],
        rate_amounts=buffers[6], stats=stats,
        dz_accum=dz_accum[:res.m].copy() if res.m > 0 else None,
        unresolved_crossings=c[9], cycle_turns=c[10],
    )
