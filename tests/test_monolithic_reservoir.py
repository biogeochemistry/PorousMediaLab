"""Tests for finite well-mixed top Reservoir BC on the monolithic Column solver (#160)."""

import os
import pickle
import subprocess
import sys
from types import MappingProxyType

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from porousmedialab import (
    Column,
    Fixed,
    Flux,
    MonolithicSolverError,
    NegativeConcentrationError,
    NoFlux,
    Reservoir,
    StepState,
    TotalFlux,
    _monolithic,
    reaction_backend,
    stretched_grid,
)
from porousmedialab.richardsmodel import ColumnWaterFlow

_HAS_NUMBA = reaction_backend.available()
_BACKENDS = ['numpy', 'compiled'] if _HAS_NUMBA else ['numpy']


def _mono_col(length=1.0, dx=0.2, tend=0.2, dt=0.02, *, backend='numpy', grid=None, **kw):
    opts = dict(
        streaming=True,
        ode_method='batched_stiff',
        coupling='monolithic',
        reaction_backend=backend,
        porosity=0.8,
        rtol=1e-6,
        atol=1e-10,
    )
    opts.update(kw)
    if grid is not None:
        return Column.from_grid(grid, tend, dt, **opts)
    return Column(length, dx, tend, dt, **opts)


def _assert_reservoir_closures(report, res_names, H_map, S_map, c_top_start, dt, *, tol=1e-12):
    for name in report.inventory_start:
        dI = report.inventory_end[name] - report.inventory_start[name]
        rhs = (
            -report.top_flux[name]
            - report.bottom_flux[name]
            - report.nonlocal_[name]
            + report.reaction_amounts[name]
            + report.clamp_amounts[name]
        )
        denom = max(
            abs(report.inventory_start[name]),
            abs(report.inventory_end[name]),
            abs(report.top_flux[name]),
            abs(report.bottom_flux[name]),
            abs(report.nonlocal_[name]),
            abs(report.reaction_amounts[name]),
            abs(report.clamp_amounts[name]),
            1e-12,
        )
        assert abs(dI - rhs) / denom <= tol, f"sediment closure failed for {name}"
    for name in res_names:
        H = H_map[name]
        Sdt = S_map[name] * dt
        rd = report.reservoir_delta[name]
        top = report.top_flux[name]
        nl = report.nonlocal_[name]
        # Flux-scaled reservoir closure (Spec 6.3, catches MR8)
        r_denom = max(abs(rd), abs(top), abs(nl), abs(Sdt), 1e-30)
        assert abs(rd - top - nl - Sdt) / r_denom <= tol, f"reservoir closure failed for {name}"
        # Combined sediment + reservoir closure (catches MR1, MR2, MR3, MR11)
        dI = report.inventory_end[name] - report.inventory_start[name]
        comb_lhs = dI + rd
        comb_rhs = Sdt - report.bottom_flux[name] + report.reaction_amounts[name] + report.clamp_amounts[name]
        c_denom = max(
            abs(report.inventory_start[name]),
            abs(report.inventory_end[name]),
            abs(top),
            abs(report.bottom_flux[name]),
            abs(nl),
            abs(report.reaction_amounts[name]),
            abs(Sdt),
            H * max(abs(c_top_start[name]), abs(report.reservoir_top[name])),
            1e-12,
        )
        assert abs(comb_lhs - comb_rhs) / c_denom <= tol, f"combined closure failed for {name}"
        # Consistency with H * (C_top,end - C_top,start)
        cons_denom = H * max(abs(c_top_start[name]), abs(report.reservoir_top[name])) + 1e-30
        assert abs(rd - H * (report.reservoir_top[name] - c_top_start[name])) / cons_denom <= tol


def _build_coupled_reservoir_column(*, backend='numpy', H=5.0, source_o2=0.0,
                                    conc_o2=0.3, conc_dic=2.0, conc_bg=0.2,
                                    neg_policy='raise', neg_tol=1e-8,
                                    with_irrigation=True, with_ph=True,
                                    stretched=True, dt=0.02):
    grid = stretched_grid(2.0, 0.05, 0.25, growth=1.15) if stretched else None
    kw = dict(
        backend=backend,
        grid=grid,
        dt=dt,
        tend=0.2,
        ph_coupling='implicit' if with_ph else 'operator_split',
        advection='auto',
        negative_policy=neg_policy,
        negative_tol=neg_tol,
        porosity=lambda z: 0.9 - 0.1 * z / 2.0,
        rtol=1e-6,
        atol=1e-10,
    )
    col = _mono_col(**kw)
    col.add_species('O2', D=120.0, w=0.4, init_conc=0.1, phase='aqueous',
                    top=Reservoir(H, conc=conc_o2, source=source_o2), bottom=Fixed(0.02))
    col.add_species('DIC', D=70.0, w=0.4, init_conc=1.8, phase='aqueous',
                    top=Reservoir(H, conc=conc_dic, source=0.0), bottom=NoFlux())
    col.add_species('Bg', D=70.0, w=0.4, init_conc=0.25, phase='aqueous',
                    top=Reservoir(H, conc=conc_bg, source=0.0), bottom=NoFlux(),
                    negative_policy='allow')
    col.add_species('OM', D=5.0, w=0.2, init_conc=3.0, phase='solid', density=2.4,
                    top=TotalFlux(4.0), bottom=NoFlux())
    col.add_species('Acc', theta=1.0, init_conc=0.0, mobile=False)
    if with_irrigation:
        col.add_nonlocal_exchange('O2', 4.0 * np.exp(-col.x), c0='top')
        col.add_nonlocal_exchange('DIC', 2.0 * np.exp(-col.x), c0='top')
        col.add_nonlocal_exchange('Bg', 1.5 * np.exp(-col.x), c0='top')
    if with_ph:
        col.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.3, 10.3], charge=0, total='DIC')
        col.add_background_charge('Bg')
    col.constants.update(k_om=12.0, km_o2=0.03)
    ph_factor = ' * (1.0 + 0.1 * H2CO3 / (1e-6 + HCO3))' if with_ph else ''
    rate_expr = f'k_om * OM * O2 / (km_o2 + O2){ph_factor}'
    col.add_reaction('r_om', 'OM + O2 -> DIC + Acc', rate_expr, per='solid')
    return col


def test_reservoir_dataclass_validation_and_repr():
    """API: Reservoir is frozen, validates height/conc/source, rejects bools/callables/tables/schedules."""
    r = Reservoir(10, conc=0.5, source=-1.2)
    assert r.height == 10.0 and isinstance(r.height, float)
    assert r.conc == 0.5 and isinstance(r.conc, float)
    assert r.source == -1.2 and isinstance(r.source, float)
    assert r.kind == 'reservoir'
    assert repr(r) == 'Reservoir(height=10.0, conc=0.5, source=-1.2)'
    assert Reservoir(5.0).conc is None
    assert Reservoir(5.0).source == 0.0
    with pytest.raises(AttributeError):
        r.height = 20.0

    for bad_h in (0.0, -1.0, np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            Reservoir(bad_h)
    for bad_h_type in (True, False, '10', lambda t: 10.0, ([0.0, 1.0], [1.0, 2.0]), [(0.0, 'dirichlet', 1.0)]):
        with pytest.raises(TypeError):
            Reservoir(bad_h_type)
    for bad_c in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError):
            Reservoir(10.0, conc=bad_c)
    for bad_c_type in (True, lambda t: 0.1, ([0.0, 1.0], [0.1, 0.2])):
        with pytest.raises(TypeError):
            Reservoir(10.0, conc=bad_c_type)
    for bad_s in (np.nan, np.inf):
        with pytest.raises(ValueError):
            Reservoir(10.0, source=bad_s)
    for bad_s_type in (False, lambda t: 0.0):
        with pytest.raises(TypeError):
            Reservoir(10.0, source=bad_s_type)


def test_reservoir_api_rejections_preserve_state():
    """API (Section 3.3 & MR12): every out-of-scope call raises ValueError before mutating state."""
    # 1. operator_split rejected (MR12)
    col_sp = Column(1.0, 0.25, 0.1, 0.01, streaming=True, ode_method='batched_stiff',
                    coupling='operator_split', porosity=0.8)
    with pytest.raises(ValueError, match="coupling='monolithic'"):
        col_sp.add_species('O2', D=1.0, init_conc=0.2, phase='aqueous', top=Reservoir(10.0, conc=0.2))
    assert 'O2' not in col_sp.species
    col_sp.add_species('O2', D=1.0, init_conc=0.2, phase='aqueous', top=Fixed(0.2))
    with pytest.raises(ValueError, match="coupling='monolithic'"):
        col_sp.set_boundary('O2', top=Reservoir(10.0, conc=0.2))
    assert col_sp.species['O2']['bc_top_type'] == 'dirichlet'

    # 2. bottom reservoir rejected
    col = _mono_col(negative_policy='raise', negative_tol=1e-8)
    with pytest.raises(ValueError, match='top boundary'):
        col.add_species('A', D=1.0, init_conc=0.2, phase='aqueous', top=Fixed(0.2), bottom=Reservoir(10.0))
    assert 'A' not in col.species
    col.add_species('A', D=1.0, init_conc=0.2, phase='aqueous', top=Fixed(0.2), bottom=NoFlux())
    with pytest.raises(ValueError, match='top boundary'):
        col.set_boundary('A', bottom=Reservoir(10.0))

    # 3. solid, density, immobile, int_transport=False rejected
    with pytest.raises(ValueError, match='solid'):
        col.add_species('S', D=0.5, init_conc=1.0, phase='solid', density=2.5, top=Reservoir(10.0))
    assert 'S' not in col.species
    col.add_species('S', D=0.5, init_conc=1.0, phase='solid', density=2.5, top=NoFlux())
    with pytest.raises(ValueError, match='solid'):
        col.set_boundary('S', top=Reservoir(10.0))
    with pytest.raises(ValueError, match='Immobile'):
        col.add_species('Im', theta=1.0, init_conc=0.5, mobile=False, top=Reservoir(10.0))
    col.add_species('NoTr', theta=0.8, D=0.0, init_conc=0.5, bc_top_value=0.0, bc_top_type='flux',
                    bc_bot_value=0.0, bc_bot_type='flux', int_transport=False)
    with pytest.raises(ValueError, match='not transported'):
        col.set_boundary('NoTr', top=Reservoir(10.0))

    # 4. unphased species in phased model rejected
    with pytest.raises(ValueError, match='no phase'):
        col.add_species('U', theta=0.8, D=1.0, init_conc=0.2, top=Reservoir(10.0))
    assert 'U' not in col.species

    # 5. irrigation with c0 != 'top' rejected in both orders
    col.add_nonlocal_exchange('A', 2.0, c0=0.5)
    with pytest.raises(ValueError, match="c0='top'"):
        col.set_boundary('A', top=Reservoir(10.0, conc=0.2))
    assert '_reservoir' not in col.species['A']
    col.add_species('B', D=1.0, init_conc=0.2, phase='aqueous', top=Reservoir(10.0, conc=0.2))
    with pytest.raises(ValueError, match="c0='top'"):
        col.add_nonlocal_exchange('B', 2.0, c0=0.5)
    assert '_exchange_alpha' not in col.species['B']

    # 6. negative conc below tolerance rejected, while D-48 anoxic -1.398e-12 passes
    with pytest.raises(NegativeConcentrationError):
        col.add_species('Neg', D=1.0, init_conc=0.2, phase='aqueous', top=Reservoir(10.0, conc=-0.1))
    assert 'Neg' not in col.species
    with pytest.raises(NegativeConcentrationError):
        col.set_boundary('B', top=Reservoir(10.0, conc=-0.1))
    assert col.species['B']['_reservoir_pending'] == 0.2
    col.set_boundary('B', top=Reservoir(10.0, conc=-1.398e-12))
    assert col.species['B']['_reservoir_pending'] == pytest.approx(-1.398e-12)

    # 7. legacy bc_top_type='reservoir', ('reservoir', v) tuple, and schedule entries rejected
    with pytest.raises(ValueError, match='Reservoir'):
        col.add_species('Leg', theta=0.8, D=1.0, init_conc=0.2, bc_top_value=0.2,
                        bc_top_type='reservoir', bc_bot_value=0.0, bc_bot_type='flux', phase='aqueous')
    with pytest.raises(ValueError, match='Reservoir'):
        col.set_boundary('A', top=('reservoir', 0.2))
    with pytest.raises(ValueError, match='Reservoir'):
        col.set_boundary('A', top=[(0.0, 'reservoir', 0.2)])
    with pytest.raises(ValueError, match='Reservoir'):
        col.set_boundary('A', top=[Reservoir(10.0, conc=0.2)])
    with pytest.raises(ValueError, match='Reservoir'):
        col.change_boundary_conditions('A', 0, 0.2, 'reservoir', 0.0, 'flux')


def test_reservoir_henry_rejected_and_water_flow_incompatible():
    """API (Section 3.3): Henry partner rejects Reservoir; ColumnWaterFlow and Reservoir are mutually exclusive."""
    col_h = _mono_col()
    col_h.add_species('Aq', D=1.0, init_conc=0.2, phase='aqueous', top=Fixed(0.2))
    col_h.add_species('Gas', D=1.0, init_conc=0.1, phase='aqueous', top=Fixed(0.1))
    col_h.add_partition_equilibrium('Aq', 'Gas', 1.0)
    with pytest.raises(ValueError, match='partition'):
        col_h.set_boundary('Gas', top=Reservoir(10.0, conc=0.1))

    col_w = Column(1.0, 0.5, 0.1, 0.05, streaming=False, porosity=0.5)
    col_w.add_species('Cl', D=1.0, init_conc=0.2, phase='aqueous', top=Fixed(0.2))
    faces = np.array([0.0, 0.25, 0.75, 1.0])
    flow = ColumnWaterFlow(
        x=col_w.x, faces=faces, volume=np.diff(faces), time=col_w.time,
        theta=np.full((col_w.N, col_w.time.size), 0.5),
        storage=np.full((col_w.N, col_w.time.size), 0.5),
        q=np.zeros((col_w.N + 1, col_w.time.size - 1)),
    )
    col_w.set_water_flow(flow, species='Cl')
    with pytest.raises(ValueError, match="coupling='monolithic'"):
        col_w.set_boundary('Cl', top=Reservoir(10.0, conc=0.2))

    col_m = _mono_col(length=1.0, dx=0.5, tend=0.1, dt=0.05, porosity=0.5)
    col_m.add_species('Cl', D=1.0, init_conc=0.2, phase='aqueous', top=Reservoir(10.0, conc=0.2))
    with pytest.raises(ValueError, match='streaming=False'):
        col_m.set_water_flow(flow, species='Cl')


def test_reservoir_update_table_check_and_roundtrip():
    """API (Section 3.2 & MR9): conc reset, conc=None continuity, numeric shorthand, Fixed roundtrip, check()."""
    col = _mono_col(backend='numpy', dt=0.02, tend=0.2)
    col.add_species('A', D=10.0, init_conc=0.5, phase='aqueous',
                    top=Reservoir(5.0, conc=None, source=0.0), bottom=Fixed(0.1))
    # First attach with conc=None starts from node 0 with Delta_bw = 0
    assert col.species['A']['_reservoir_pending'] is None
    chk = col.check()
    assert chk.ok
    res_items = [item for item in chk.items if item.quantity == 'reservoir']
    assert len(res_items) == 1 and res_items[0].species == 'A' and 'H=5' in res_items[0].note

    r1 = col.step(0.02)
    assert isinstance(r1.reservoir_top, MappingProxyType)
    assert isinstance(r1.reservoir_delta, MappingProxyType)
    assert r1.reservoir_top['A'] == pytest.approx(col.profiles['A'][0], rel=0, abs=0)
    assert r1.reservoir_top['A'] < 0.5  # depleted toward bottom Fixed(0.1)
    c_after_1 = r1.reservoir_top['A']
    _assert_reservoir_closures(r1, ('A',), {'A': 5.0}, {'A': 0.0}, {'A': 0.5}, 0.02)

    # Step 2 with conc=None (and updated H, S) keeps evolved C_top continuously (catches MR9)
    col.set_boundary('A', top=Reservoir(8.0, conc=None, source=0.5))
    assert col.species['A']['_reservoir_pending'] is None
    r2 = col.step(0.02)
    _assert_reservoir_closures(r2, ('A',), {'A': 8.0}, {'A': 0.5}, {'A': c_after_1}, 0.02)

    # Numeric shorthand keeps H=8.0, S=0.5 and schedules a one-shot reset to 0.9
    col.set_boundary('A', top=0.9)
    assert col.species['A']['_reservoir'].height == 8.0
    assert col.species['A']['_reservoir'].source == 0.5
    assert col.species['A']['_reservoir_pending'] == 0.9
    r3 = col.step(0.02)
    assert col.species['A']['_reservoir_pending'] is None  # consumed!
    _assert_reservoir_closures(r3, ('A',), {'A': 8.0}, {'A': 0.5}, {'A': 0.9}, 0.02)

    # Step 4 without another set_boundary continues from r3.reservoir_top (consumed reset stays None)
    c_after_3 = r3.reservoir_top['A']
    r4 = col.step(0.02)
    _assert_reservoir_closures(r4, ('A',), {'A': 8.0}, {'A': 0.5}, {'A': c_after_3}, 0.02)

    # Switch to Fixed leaves reservoir mode; report fields return to None
    col.set_boundary('A', top=Fixed(0.4))
    assert '_reservoir' not in col.species['A']
    assert '_reservoir_pending' not in col.species['A']
    r5 = col.step(0.02)
    assert r5.reservoir_top is None
    assert r5.reservoir_delta is None
    assert col.profiles['A'][0] == pytest.approx(0.4, rel=0, abs=0)


def _dense_block_tridiag(S_tot, N, active_idx, J_chem, diag_t, sub_t, sup_t, pinned, inv_hg):
    S_act = len(active_idx)
    M = np.zeros((N * S_act, N * S_act), dtype=np.float64)
    for n in range(N):
        for i, si in enumerate(active_idx):
            row = n * S_act + i
            if pinned[si, n]:
                M[row, row] = inv_hg
                continue
            for j, sj in enumerate(active_idx):
                M[row, n * S_act + j] = (inv_hg - diag_t[si, n] if i == j else 0.0) - J_chem[n, si, sj]
            if n > 0:
                M[row, (n - 1) * S_act + i] = -sub_t[si, n - 1]
            if n < N - 1:
                M[row, (n + 1) * S_act + i] = -sup_t[si, n]
    return M


def _make_la_fixture(m_border, N):
    rng = np.random.default_rng(42 + 17 * m_border + N)
    S_tot, ph_row = 7, 6
    active_idx = np.arange(6, dtype=np.int64)
    jac_keys = [
        (0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (2, 2),
        (3, 0), (3, 3), (4, 4), (5, 2), (5, 5),
    ]
    J_chem = np.zeros((N, S_tot, S_tot), dtype=np.float64)
    for n in range(N):
        for r, c in jac_keys:
            J_chem[n, r, c] = rng.normal(scale=1.5)
        J_chem[n, active_idx, active_idx] -= 5.0
    diag_t = -rng.uniform(0.5, 2.0, size=(S_tot, N))
    sub_t = rng.uniform(0.1, 0.5, size=(S_tot, N - 1))
    sup_t = rng.uniform(0.1, 0.5, size=(S_tot, N - 1))
    L_face = rng.uniform(1.0, 5.0, size=(S_tot, N - 1))
    res_idx = np.arange(m_border, dtype=np.int64)
    pinned = np.zeros((S_tot, N), dtype=np.bool_)
    pinned[ph_row, :] = True
    pinned[res_idx, 0] = True
    if N == 2:
        pinned[res_idx[0], 1] = True
    res_Wirr = rng.uniform(0.0, 0.3, size=(m_border, N))
    res_Wirr[:, 0] = 0.0
    if N == 2:
        res_Wirr[0, 1] = 0.0
    return rng, S_tot, active_idx, jac_keys, J_chem, diag_t, sub_t, sup_t, L_face, res_idx, pinned, res_Wirr


def _expected_border_blocks(S_tot, N, J_chem, sub_t, L_face, R_face, pinned,
                            res_idx, res_alpha, res_den, res_eps, res_Wirr, res_Wsum, inv_hg):
    """Independently assemble Spec Section 4.1 border blocks B, C_node0, C_diag, Dz."""
    m = len(res_idx)
    B_exp = np.zeros((N, S_tot, m), dtype=np.float64)
    C_node0_exp = np.zeros((m, S_tot), dtype=np.float64)
    C_diag_exp = np.zeros((m, N), dtype=np.float64)
    Dz_exp = np.zeros((m, m), dtype=np.float64)
    for k, s in enumerate(res_idx):
        for j in range(S_tot):
            if not pinned[j, 0]:
                B_exp[0, j, k] = -J_chem[0, j, s]
                C_node0_exp[k, j] = -res_eps[k] * J_chem[0, s, j]
        if not pinned[s, 1]:
            B_exp[1, s, k] = -sub_t[s, 0]
            C_diag_exp[k, 1] = R_face[s, 0] / res_den[k]
        for n in range(1, N):
            if not pinned[s, n]:
                B_exp[n, s, k] += -res_alpha[k, n]
                C_diag_exp[k, n] += -res_Wirr[k, n] / res_den[k]
        for l_idx, sl in enumerate(res_idx):
            Dz_exp[k, l_idx] = -res_eps[k] * J_chem[0, s, sl]
        Dz_exp[k, k] += inv_hg + (L_face[s, 0] + res_Wsum[k]) / res_den[k]
    return B_exp, C_node0_exp, C_diag_exp, Dz_exp


@pytest.mark.parametrize('m_border', [1, 5])
@pytest.mark.parametrize('N', [2, 10])
def test_sparse_c_schur_matches_dense_bordered_la_gate(m_border, N):
    """LA gate (Section 11 & MR5): border kernels & sparse-C Schur match independent Spec 4.1 dense solve."""
    if not _HAS_NUMBA:
        pytest.skip('Numba not installed')
    from porousmedialab import _monolithic_numba as nb

    (rng, S_tot, active_idx, jac_keys, J_chem, diag_t, sub_t, sup_t,
     L_face, res_idx, pinned, res_Wirr) = _make_la_fixture(m_border, N)
    S_act = len(active_idx)
    # Nonzero advection so L_face + R_face != 0
    R_face = -L_face + rng.uniform(-0.8, 0.8, size=(S_tot, N - 1))
    assert np.any(L_face + R_face != 0.0)
    res_den = np.full(m_border, 10.05)
    res_eps = np.full(m_border, 0.05) / res_den
    res_alpha = res_Wirr * 2.0
    res_Wsum = res_Wirr[:, 1:].sum(axis=1)

    B_res = np.zeros((N, S_tot, m_border), dtype=np.float64)
    C_node0 = np.zeros((m_border, S_tot), dtype=np.float64)
    C_diag = np.zeros((m_border, N), dtype=np.float64)
    Dz_res = np.zeros((m_border, m_border), dtype=np.float64)
    inv_hg = 1.0 / (0.03 * _monolithic.GAMMA)
    nb.res_init_static(sub_t, pinned, res_idx, res_alpha, res_den, R_face, res_Wirr, B_res, C_diag)
    nb.res_refresh_jac(J_chem, pinned, res_idx, res_eps, B_res, C_node0)
    nb.res_fill_Dz(J_chem, res_idx, res_eps, res_den, L_face, res_Wsum, inv_hg, Dz_res)

    B_exp, C_node0_exp, C_diag_exp, Dz_exp = _expected_border_blocks(
        S_tot, N, J_chem, sub_t, L_face, R_face, pinned,
        res_idx, res_alpha, res_den, res_eps, res_Wirr, res_Wsum, inv_hg,
    )
    np.testing.assert_allclose(B_res, B_exp, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(C_node0, C_node0_exp, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(C_diag, C_diag_exp, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(Dz_res, Dz_exp, rtol=1e-14, atol=1e-14)

    C_3d = np.zeros((m_border, N, S_tot), dtype=np.float64)
    C_3d[:, 0, :] = C_node0_exp
    for k, s in enumerate(res_idx):
        C_3d[k, 1:, s] = C_diag_exp[k, 1:]
    n_unk = N * S_act
    M = _dense_block_tridiag(S_tot, N, active_idx, J_chem, diag_t, sub_t, sup_t, pinned, inv_hg)
    full_mat = np.block([
        [M, B_exp[:, active_idx, :].reshape(n_unk, m_border)],
        [C_3d[:, :, active_idx].reshape(m_border, n_unk), Dz_exp],
    ])
    rhs = np.zeros((N, S_tot), dtype=np.float64)
    rhs[:, active_idx] = rng.normal(size=(N, S_act))
    rhs[pinned.T] = 0.0
    rhs_z = rng.normal(size=(m_border,))
    rhs_vec = np.concatenate([rhs[:, active_idx].ravel(), rhs_z])

    plan = _monolithic.build_scc_plan(active_idx, jac_keys)
    ws = _monolithic.CompiledWorkspace(S_tot, N, 0, plan)
    ws.ensure_reservoir(m_border)
    assert nb.scc_factor(
        J_chem, diag_t, sub_t, sup_t, pinned, inv_hg,
        plan.perm_y, plan.comp_starts, plan.comp_sizes, plan.blk_offsets, plan.single_idx,
        ws.LU_buf, ws.G_buf, ws.P_buf, ws.td_d, ws.td_l, ws.td_u, ws.Lo_blk, ws.Up_blk,
    )
    assert nb.schur_factor_sparse_c(
        J_chem, pinned, plan.perm_y, plan.comp_starts, plan.comp_sizes, plan.blk_offsets,
        plan.single_idx, plan.up_comp_starts, plan.up_row_local, plan.up_col_perm,
        plan.up_row_orig, plan.up_col_orig, ws.LU_buf, ws.G_buf, ws.P_buf, ws.td_d,
        ws.td_l, ws.td_u, ws.Lo_blk, ws.W_perm, B_res, res_idx, C_node0, C_diag,
        Dz_res, ws.Sc_res, ws.scpiv_res,
    )
    x_out = np.empty((N, S_tot), dtype=np.float64)
    z_out = np.empty(m_border, dtype=np.float64)
    assert nb.schur_solve_sparse_c(
        J_chem, pinned, plan.perm_y, plan.comp_starts, plan.comp_sizes, plan.blk_offsets,
        plan.single_idx, plan.up_comp_starts, plan.up_row_local, plan.up_col_perm,
        plan.up_row_orig, plan.up_col_orig, ws.LU_buf, ws.G_buf, ws.P_buf, ws.td_d,
        ws.td_l, ws.td_u, ws.Lo_blk, ws.x_perm, res_idx, C_node0, C_diag, ws.W_perm,
        ws.Sc_res, ws.scpiv_res, rhs, rhs_z, x_out, z_out,
    )
    x_free = x_out.copy()
    x_free[0, res_idx] = 0.0
    sol_sp = np.concatenate([x_free[:, active_idx].ravel(), z_out])
    relres = np.linalg.norm(full_mat @ sol_sp - rhs_vec) / np.linalg.norm(rhs_vec)
    assert relres <= 1e-13
    np.testing.assert_array_equal(x_out[0, res_idx], z_out)


def _carbonate_eq_ph(dic_arr, bg_arr):
    """Independent carbonate equilibrium pH solver from charge balance (pKa=[6.3, 10.3], pKw=14)."""
    k1, k2, kw = 10.0 ** (-6.3), 10.0 ** (-10.3), 10.0 ** (-14.0)
    out = np.empty_like(dic_arr, dtype=np.float64)
    for i, (dic, bg) in enumerate(zip(dic_arr, bg_arr)):
        def _charge(ph):
            h = 10.0 ** (-ph)
            den = h * h + k1 * h + k1 * k2
            return h - kw / h + bg - dic * (k1 * h + 2.0 * k1 * k2) / den
        out[i] = brentq(_charge, 0.0, 14.0, xtol=1e-13)
    return out


def _independent_spec_section2_rhs(Y, tr, prog, consts, nodes, res_spec):
    """Assemble augmented reservoir ODE RHS directly from Spec Section 2 formulas."""
    Fc = prog.rhs(Y, consts, nodes)
    F = Fc + tr.diag_t * Y + tr.rhs_const
    F[:, 1:] += tr.sub_t * Y[:, :-1]
    F[:, :-1] += tr.sup_t * Y[:, 1:]
    F[tr.pinned] = 0.0
    for s, H_s, S_s, alpha_s in res_spec:
        z = float(Y[s, 0])
        free_n = ~tr.pinned[s, 1:]
        F[s, 1:] += np.where(free_n, alpha_s[1:] * z, 0.0)
        j_top = tr.L_face[s, 0] * z + tr.R_face[s, 0] * Y[s, 1]
        j_irr = float(tr.exch_weight[s, 1:] @ (z - Y[s, 1:]))
        m0_s = float(tr.masses[s, 0])
        F[s, 0] = (-j_top + m0_s * Fc[s, 0] - j_irr + S_s) / (H_s + m0_s)
    return F


@pytest.mark.parametrize('backend', _BACKENDS)
def test_reservoir_radau_reference_and_closures_r1(backend):
    """R-1 & MR1/MR4/MR5: monolithic reservoir matches independent Spec 2 Radau reference including pH."""
    dt = 0.02
    H = 0.5
    S_o2 = 0.15
    col = _build_coupled_reservoir_column(
        backend=backend, H=H, source_o2=S_o2, conc_o2=0.3, conc_dic=2.0, conc_bg=0.2,
        with_irrigation=True, with_ph=True, stretched=True, dt=dt,
    )
    rep = col.step(dt)
    _assert_reservoir_closures(
        rep, ('O2', 'DIC', 'Bg'), {'O2': H, 'DIC': H, 'Bg': H},
        {'O2': S_o2, 'DIC': 0.0, 'Bg': 0.0}, {'O2': 0.3, 'DIC': 2.0, 'Bg': 0.2}, dt,
    )

    # Independent SciPy Radau reference directly from Spec Section 2 & Section 5.1 equilibration
    col_ref = _build_coupled_reservoir_column(
        backend='numpy', H=H, source_o2=S_o2, conc_o2=0.3, conc_dic=2.0, conc_bg=0.2,
        with_irrigation=True, with_ph=True, stretched=True, dt=dt,
    )
    snap = col_ref._reaction_setup_snapshot()
    snap._expression_check()
    snap._refresh_implicit_ph_bindings()
    prog, consts = snap._monolithic_program(snap._negative_policies())
    tr = _monolithic.build_transport(snap, dt)
    Y0 = np.asarray([snap.profiles[nm] for nm in tr.names], dtype=np.float64)
    # Apply Spec 5.1 conservative equilibration and bottom Dirichlet pin independently
    res_meta = (('O2', H, S_o2, 0.3), ('DIC', H, 0.0, 2.0), ('Bg', H, 0.0, 0.2))
    res_spec = []
    pinned_eff = tr.pinned.copy()
    for nm, H_s, S_s, c0_s in res_meta:
        s = tr.names.index(nm)
        m0_s = float(tr.masses[s, 0])
        Y0[s, 0] = c0_s + m0_s * (Y0[s, 0] - c0_s) / (H_s + m0_s)
        pinned_eff[s, 0] = False
        alpha_s = np.asarray(snap.species[nm]['_exchange_alpha'], dtype=np.float64)
        res_spec.append((s, H_s, S_s, alpha_s))
    Y0[tr.names.index('O2'), -1] = 0.02
    nodes = np.arange(tr.N)
    free_mask = ~pinned_eff

    def ode_rhs(_t, y_flat):
        Y = Y0.copy()
        Y[free_mask] = y_flat
        return _independent_spec_section2_rhs(Y, tr, prog, consts, nodes, res_spec)[free_mask]

    sol = solve_ivp(ode_rhs, (0.0, dt), Y0[free_mask], method='Radau', rtol=1e-10, atol=1e-14)
    assert sol.success
    Y_ref = Y0.copy()
    Y_ref[free_mask] = sol.y[:, -1]

    for idx, nm in enumerate(tr.names):
        if idx == tr.ph_row:
            continue
        got = col.profiles[nm]
        ref = Y_ref[idx]
        big = np.abs(ref) > 1e-8
        if np.any(big):
            np.testing.assert_allclose(got[big], ref[big], rtol=1e-3, atol=1e-12)
    ph_ref = _carbonate_eq_ph(Y_ref[tr.names.index('DIC')], Y_ref[tr.names.index('Bg')])
    np.testing.assert_allclose(col.profiles['pH'], ph_ref, rtol=0.0, atol=0.01)
    for nm, c0_start in (('O2', 0.3), ('DIC', 2.0), ('Bg', 0.2)):
        idx = tr.names.index(nm)
        rd_ref = H * (Y_ref[idx, 0] - c0_start)
        assert rep.reservoir_delta[nm] == pytest.approx(rd_ref, rel=1e-3, abs=1e-12)
        assert rep.reservoir_top[nm] == pytest.approx(Y_ref[idx, 0], rel=1e-3, abs=1e-12)


@pytest.mark.parametrize('backend', _BACKENDS)
def test_reservoir_error_norm_controls_step_size_mr7(backend):
    """MR7: reservoir unknown z enters Rodas3 error norm and governs step-size control."""
    dt = 0.42
    H = 0.05
    k_rate = 25.0
    col = _mono_col(backend=backend, length=1.0, dx=0.25, tend=1.0, dt=dt,
                    porosity=0.8, rtol=1e-4, atol=1e-6)
    col.add_species('A', D=1e-12, init_conc=np.array([1.0, 0.0, 0.0, 0.0, 0.0]), phase='aqueous',
                    top=Reservoir(H, conc=1.0, source=0.0), bottom=NoFlux())
    col.add_species('B', D=1e-12, init_conc=np.array([1e-3, 0.0, 0.0, 0.0, 0.0]), phase='aqueous',
                    top=Reservoir(H, conc=1e-3, source=0.0), bottom=NoFlux())
    col.constants['k'] = k_rate
    col.add_reaction('auto', 'A + B -> 2 B', 'k * A * B')
    rep = col.step(dt)

    # Interior nodes stay near 0 (negligible error); z follows logistic dB/dt = c * B * (M - B)
    m0 = 0.5 * 0.25 * 0.8
    c_eff = (m0 / (H + m0)) * k_rate
    total_m = 1.001
    b_exact = total_m / (1.0 + ((total_m - 1e-3) / 1e-3) * np.exp(-c_eff * total_m * dt))
    a_exact = total_m - b_exact
    assert rep.monolithic_solver_stats.accepted_steps >= 25
    assert rep.reservoir_top['B'] == pytest.approx(b_exact, rel=1e-3, abs=1e-8)
    assert rep.reservoir_top['A'] == pytest.approx(a_exact, rel=1e-3, abs=1e-8)
    _assert_reservoir_closures(
        rep, ('A', 'B'), {'A': H, 'B': H}, {'A': 0.0, 'B': 0.0}, {'A': 1.0, 'B': 1e-3}, dt,
    )


@pytest.mark.parametrize('backend', _BACKENDS)
def test_reservoir_large_h_converges_to_dirichlet_and_mr8_closure(backend):
    """P-8b & MR8: H -> inf converges at O(1/H) to Dirichlet; H=1e10 flux-scaled closure <= 1e-12."""
    dt = 0.02
    opening = np.full(6, 0.1, dtype=np.float64)
    col_dir = _mono_col(backend=backend, dt=dt, tend=0.2)
    col_dir.add_species('O2', D=100.0, init_conc=0.1, phase='aqueous', top=Fixed(0.3), bottom=NoFlux())
    col_dir.add_nonlocal_exchange('O2', 3.0 * np.exp(-col_dir.x), c0='top')
    col_dir.constants['k'] = 10.0
    col_dir.add_reaction('decay', 'O2 -> ', 'k * O2')
    col_dir.set_state({'O2': opening})
    r_dir = col_dir.step(dt)
    dir_flux = r_dir.top_flux['O2']

    rel_diffs = []
    for H in (1e4, 1e5, 1e6, 1e10):
        col = _mono_col(backend=backend, dt=dt, tend=0.2)
        col.add_species('O2', D=100.0, init_conc=0.1, phase='aqueous',
                        top=Reservoir(H, conc=0.3, source=0.0), bottom=NoFlux())
        col.add_nonlocal_exchange('O2', 3.0 * np.exp(-col.x), c0='top')
        col.constants['k'] = 10.0
        col.add_reaction('decay', 'O2 -> ', 'k * O2')
        col.set_state({'O2': opening})
        rep = col.step(dt)
        _assert_reservoir_closures(rep, ('O2',), {'O2': H}, {'O2': 0.0}, {'O2': 0.3}, dt)
        if H <= 1e6:
            rel_diffs.append(abs(rep.top_flux['O2'] - dir_flux) / abs(dir_flux))
            if H == 1e6:
                np.testing.assert_allclose(col.profiles['O2'], col_dir.profiles['O2'], rtol=1e-3, atol=1e-10)
    # 10x per decade O(1/H) scaling across H = 1e4, 1e5, 1e6
    assert 8.0 < rel_diffs[0] / rel_diffs[1] < 12.0
    assert 8.0 < rel_diffs[1] / rel_diffs[2] < 12.0
    assert rel_diffs[2] < 1e-3


@pytest.mark.skipif(not _HAS_NUMBA, reason='Numba not installed')
def test_reservoir_numpy_vs_compiled_parity_r2():
    """R-2: NumPy vs compiled parity <= 1e-6 rel with implicit pH, c0='top', solids, Bg, S != 0."""
    dt = 0.02
    c_np = _build_coupled_reservoir_column(backend='numpy', H=5.0, source_o2=0.25, dt=dt)
    c_cp = _build_coupled_reservoir_column(backend='compiled', H=5.0, source_o2=0.25, dt=dt)
    r_np = c_np.step(dt)
    r_cp = c_cp.step(dt)
    for nm in ('O2', 'DIC', 'Bg', 'OM', 'Acc', 'pH'):
        np.testing.assert_allclose(c_cp.profiles[nm], c_np.profiles[nm], rtol=1e-6, atol=1e-10)
    for nm in ('O2', 'DIC', 'Bg'):
        assert r_cp.reservoir_top[nm] == pytest.approx(r_np.reservoir_top[nm], rel=1e-6, abs=1e-12)
        assert r_cp.reservoir_delta[nm] == pytest.approx(r_np.reservoir_delta[nm], rel=1e-6, abs=1e-12)
        assert r_cp.top_flux[nm] == pytest.approx(r_np.top_flux[nm], rel=1e-6, abs=1e-12)
        assert r_cp.nonlocal_[nm] == pytest.approx(r_np.nonlocal_[nm], rel=1e-6, abs=1e-12)
    s_np = r_np.monolithic_solver_stats
    s_cp = r_cp.monolithic_solver_stats
    assert abs(s_cp.attempts - s_np.attempts) <= max(1, int(0.05 * s_np.attempts))


@pytest.mark.parametrize('backend', _BACKENDS)
def test_reservoir_positivity_floor_mr6_and_clip_exemption_mr11(backend):
    """MR6 & MR11 (Section 5.3): C_top >= -atol on strong depletion; 'clip' exempts node 0 and closes."""
    # 1. MR6: rapid depletion of small reservoir under raise (ntol > atol) obeys C_top >= -atol
    atol = 1e-6
    col = _mono_col(backend=backend, dt=0.05, tend=0.2, negative_policy='raise',
                    negative_tol=1e-3, atol=atol, rtol=1e-3, non_negative_rates=True)
    col.add_species('O2', D=200.0, init_conc=1e-4, phase='aqueous',
                    top=Reservoir(0.2, conc=1e-4, source=0.0), bottom=NoFlux())
    col.constants['k'] = 500.0
    col.add_reaction('drain', 'O2 -> ', 'k * O2')
    rep = col.step(0.05)
    assert rep.reservoir_top['O2'] >= -atol
    uptake = -(rep.top_flux['O2'] + rep.nonlocal_['O2'])
    assert uptake <= 0.2 * (1e-4 + atol) * (1.0 + 1e-12)
    _assert_reservoir_closures(rep, ('O2',), {'O2': 0.2}, {'O2': 0.0}, {'O2': 1e-4}, 0.05)

    # 1b. MR6 strict floor: unguarded step lands in (-10*atol, -atol) -> must reject to underflow
    col_mr6 = _mono_col(backend=backend, dt=0.02, tend=0.2, negative_policy='raise',
                        negative_tol=1e-2, atol=1e-4, rtol=1e-3)
    col_mr6.add_species('O2', D=1.0, init_conc=0.0, phase='aqueous',
                        top=Reservoir(1.0, conc=0.0, source=-0.025), bottom=NoFlux())
    with pytest.raises(MonolithicSolverError) as exc_mr6:
        col_mr6.step(0.02)
    assert exc_mr6.value.reason == 'underflow'
    assert exc_mr6.value.species == 'O2' and exc_mr6.value.node == 0

    # 2. MR11: 'clip' species is NEVER clipped at node 0, even when C_top commits in [-atol, 0)
    col_c = _mono_col(backend=backend, dt=0.02, tend=0.2, negative_policy='clip',
                      atol=1e-4, rtol=1e-2, non_negative_rates=False)
    col_c.add_species('A', D=1.0, init_conc=0.0, phase='aqueous',
                      top=Reservoir(1.0, conc=0.0, source=-1e-3), bottom=NoFlux())
    col_c.dcdt['A'] = '-1e-3'
    rep_c = col_c.step(0.02)
    assert -1e-4 <= rep_c.reservoir_top['A'] < 0.0
    assert col_c.profiles['A'][0] == rep_c.reservoir_top['A']  # NOT clipped to 0!
    assert col_c.profiles['A'][1:].min() >= 0.0  # interior nodes still clip to 0!
    _assert_reservoir_closures(rep_c, ('A',), {'A': 1.0}, {'A': -1e-3}, {'A': 0.0}, 0.02)

    # 2b. Pure reservoir 'clip' step (interior stays >= 0): node-0 exemption keeps clamp_count == 0
    col_c0 = _mono_col(backend=backend, dt=0.02, tend=0.2, negative_policy='clip',
                       atol=1e-4, rtol=1e-2)
    col_c0.add_species('A', D=1e-6, init_conc=np.array([0.0, 0.5, 0.5, 0.5, 0.5, 0.5]),
                       phase='aqueous', top=Reservoir(1.0, conc=0.0, source=-1e-3), bottom=NoFlux())
    rep_c0 = col_c0.step(0.02)
    assert -1e-4 <= rep_c0.reservoir_top['A'] < 0.0
    assert rep_c0.monolithic_solver_stats.clamp_count == 0
    assert rep_c0.clamp_amounts['A'] == 0.0
    _assert_reservoir_closures(rep_c0, ('A',), {'A': 1.0}, {'A': -1e-3}, {'A': 0.0}, 0.02)

    # 3. S < 0 beyond reservoir inventory ends in MonolithicSolverError('underflow') with rollback
    col_u = _mono_col(backend=backend, dt=0.1, tend=0.2, negative_policy='raise',
                      negative_tol=1e-8, atol=1e-8, rtol=1e-3)
    col_u.add_species('A', D=1.0, init_conc=1e-4, phase='aqueous',
                      top=Reservoir(1.0, conc=1e-4, source=-10.0), bottom=NoFlux())
    with pytest.raises(MonolithicSolverError) as exc_u:
        col_u.step(0.1)
    assert exc_u.value.reason == 'underflow'
    assert exc_u.value.species == 'A' and exc_u.value.node == 0
    assert col_u.species['A']['_reservoir_pending'] == 1e-4


@pytest.mark.parametrize('backend', _BACKENDS)
@pytest.mark.parametrize('mode', ['continuous', 'daily_reset'])
def test_reservoir_restart_pickle_reset_and_step_state_r3(backend, mode):
    """R-3: 5-day chain split at every day (get_state/set_state & pickle), pending checkpoint, old StepState, reset."""
    dt = 0.01
    daily_c = (0.30, 0.25, 0.28, 0.22, 0.26)

    def _make():
        col = _mono_col(backend=backend, dt=dt, tend=0.2)
        col.add_species('O2', D=50.0, init_conc=0.15, phase='aqueous',
                        top=Reservoir(3.0, conc=daily_c[0], source=0.05), bottom=NoFlux())
        col.add_nonlocal_exchange('O2', 2.0 * np.exp(-col.x), c0='top')
        col.constants['k'] = 6.0
        col.add_reaction('decay', 'O2 -> ', 'k * O2')
        return col

    c_full = _make()
    full_reports = []
    for d in range(5):
        if mode == 'daily_reset' and d > 0:
            c_full.set_boundary('O2', top=Reservoir(3.0, conc=daily_c[d], source=0.05))
        full_reports.append(c_full.step(dt))

    # Split at every boundary: checkpoint via pickle; on daily_reset, take checkpoint AFTER set_boundary(conc)
    c_run = _make()
    for d in range(5):
        if mode == 'daily_reset' and d > 0:
            c_run.set_boundary('O2', top=Reservoir(3.0, conc=daily_c[d], source=0.05))
        if d > 0:
            st = pickle.loads(pickle.dumps(c_run.get_state()))
            if mode == 'daily_reset':
                assert st.reservoir_pending == {'O2': daily_c[d]}
            else:
                assert st.reservoir_pending is None
            c_run = _make()
            c_run.set_state(st)
        rep = c_run.step(dt)
        assert rep.reservoir_top['O2'] == full_reports[d].reservoir_top['O2']
        assert rep.reservoir_delta['O2'] == full_reports[d].reservoir_delta['O2']
        assert rep.monolithic_solver_stats.attempts == full_reports[d].monolithic_solver_stats.attempts
    np.testing.assert_array_equal(c_run.profiles['O2'], c_full.profiles['O2'])

    # Full Column pickle roundtrip preserves reservoir config and pending reset
    c_pkl = _make()
    c_pkl.step(dt)
    c_pkl.set_boundary('O2', top=Reservoir(4.0, conc=0.22, source=0.1))
    c_pkl2 = pickle.loads(pickle.dumps(c_pkl))
    r_a = c_pkl.step(dt)
    r_b = c_pkl2.step(dt)
    assert r_b.reservoir_top['O2'] == r_a.reservoir_top['O2']
    assert r_b.reservoir_delta['O2'] == r_a.reservoir_delta['O2']

    # reset() restores pre-first-step pending reset so re-stepping matches bitwise
    c_rst = _make()
    r_first = c_rst.step(dt)
    c_rst.step(dt)
    c_rst.reset()
    assert c_rst.species['O2']['_reservoir_pending'] == daily_c[0]
    r_again = c_rst.step(dt)
    assert r_again.reservoir_top['O2'] == r_first.reservoir_top['O2']
    assert r_again.reservoir_delta['O2'] == r_first.reservoir_delta['O2']


def test_reservoir_step_state_foreign_keys_and_pre_430_compat():
    """R-3: foreign keys in StepState.reservoir_pending raise ValueError; pre-4.30 StepState loads cleanly."""
    col = _mono_col(backend='numpy', dt=0.01, tend=0.1)
    col.add_species('O2', D=10.0, init_conc=0.2, phase='aqueous',
                    top=Reservoir(5.0, conc=0.3), bottom=NoFlux())
    col.add_species('NO3', D=10.0, init_conc=0.1, phase='aqueous',
                    top=Reservoir(5.0, conc=0.1), bottom=NoFlux())
    col.add_species('Tr', D=10.0, init_conc=0.1, phase='aqueous', top=Fixed(0.1), bottom=NoFlux())
    col.step(0.01)
    st = col.get_state()

    # Pre-4.30 pickled StepState without reservoir_pending attribute loads cleanly
    legacy = StepState.__new__(StepState)
    legacy.__dict__.update({k: v for k, v in st.__dict__.items() if k != 'reservoir_pending'})
    restored = pickle.loads(pickle.dumps(legacy))
    assert getattr(restored, 'reservoir_pending', None) is None
    col.set_state(restored)
    assert col.species['O2']['_reservoir_pending'] is None

    # Foreign / non-reservoir key in reservoir_pending raises ValueError
    for bad_pending in ({'Tr': 0.2}, {'Unknown': 0.2}, {'O2': np.nan}):
        bad = StepState.__new__(StepState)
        bad.__dict__.update(st.__dict__)
        bad.__dict__['reservoir_pending'] = bad_pending
        with pytest.raises(ValueError):
            col.set_state(bad)

    # set_state(mapping) preserves pending reset (D-48 loader order)
    col.set_boundary('O2', top=Reservoir(5.0, conc=0.4))
    opening = col.state
    col.set_state(opening)
    assert col.species['O2']['_reservoir_pending'] == 0.4


@pytest.mark.parametrize('backend', _BACKENDS)
@pytest.mark.parametrize('with_irrigation', [False, True])
def test_reservoir_rollback_on_solver_error_rb_and_mr10(backend, with_irrigation):
    """RB & MR10: forced MonolithicSolverError rolls back profiles, pending reset, and bc_top_value."""
    dt = 0.05
    col = _mono_col(backend=backend, dt=dt, tend=0.2, ode_max_substeps=4096)
    col.add_species('O2', D=50.0, init_conc=0.2, phase='aqueous',
                    top=Reservoir(2.0, conc=0.4, source=0.0), bottom=Fixed(0.05))
    if with_irrigation:
        col.add_nonlocal_exchange('O2', 3.0 * np.exp(-col.x), c0='top')
    col.constants['k'] = 200.0
    col.add_reaction('decay', 'O2 -> ', 'k * O2')
    # Warm 1 step, then schedule a pending reset and force failure
    col.step(1e-3)
    col.ode_max_substeps = 3
    col.set_boundary('O2', top=Reservoir(2.5, conc=0.35, source=0.1))
    before_state = col.get_state()
    before_prof = col.profiles['O2'].copy()
    before_top_val = col.species['O2']['bc_top_value']

    # 1. Forced attempt_limit
    with pytest.raises(MonolithicSolverError) as exc1:
        col.step(dt)
    assert exc1.value.reason == 'attempt_limit'
    np.testing.assert_array_equal(col.profiles['O2'], before_prof)
    assert col.species['O2']['_reservoir_pending'] == 0.35
    assert col.species['O2']['_reservoir'].height == 2.5
    assert col.species['O2']['bc_top_value'] == before_top_val
    assert col.step_index == before_state.step_index

    # 2. Forced NaN constant
    col.constants['k'] = np.nan
    with pytest.raises(MonolithicSolverError) as exc2:
        col.step(1e-5)
    assert exc2.value.reason == 'nonfinite'
    np.testing.assert_array_equal(col.profiles['O2'], before_prof)
    assert col.species['O2']['_reservoir_pending'] == 0.35


@pytest.mark.skipif(not _HAS_NUMBA, reason='Numba not installed')
def test_reservoir_zero_warm_recompiles_and_two_process_cache_p8c(tmp_path):
    """P-8c: daily H/C0/S/D/constants/alpha/m updates cause 0 warm recompiles, and 0 compiles in proc 2."""
    cache_dir = tmp_path / 'nb_cache'
    cache_dir.mkdir()
    script = r"""
import os, json
import numpy as np
from porousmedialab import Column, Fixed, NoFlux, Reservoir, reaction_backend

col = Column.from_grid(
    np.linspace(0.0, 1.0, 6), 0.2, 0.01, streaming=True, ode_method='batched_stiff',
    coupling='monolithic', reaction_backend='compiled', porosity=0.8, rtol=1e-5, atol=1e-9,
)
col.add_species('O2', D=50.0, init_conc=0.2, phase='aqueous',
                top=Reservoir(10.0, conc=0.3, source=0.0), bottom=NoFlux())
col.add_species('NO3', D=40.0, init_conc=0.1, phase='aqueous',
                top=Reservoir(10.0, conc=0.15, source=0.0), bottom=NoFlux())
col.add_nonlocal_exchange('O2', 2.0 * np.exp(-col.x), c0='top')
col.constants['k'] = 3.0
col.add_reaction('r1', 'O2 + NO3 -> ', 'k * O2 * NO3')

r1 = col.step(0.01)
run = reaction_backend._MONO_CACHE[col._monolithic_last_dispatcher_key].monolithic_integrate
sig1 = len(run.signatures)

# Day 2: update H, C0, S, D, constants, alpha
col.set_boundary('O2', top=Reservoir(12.0, conc=0.25, source=0.1))
col.set_boundary('NO3', top=Reservoir(12.0, conc=0.12, source=-0.01))
col.update_diffusion('O2', 60.0)
col.set_constants(k=4.0)
col.add_nonlocal_exchange('O2', 3.0 * np.exp(-col.x), c0='top')
r2 = col.step(0.01)

# Day 3: change m from 2 -> 1 (NO3 -> Fixed)
col.set_boundary('NO3', top=Fixed(0.12))
r3 = col.step(0.01)

# Day 4: change m back 1 -> 2, then 2 -> 0
col.set_boundary('NO3', top=Reservoir(8.0, conc=0.11, source=0.0))
r4 = col.step(0.01)
col.set_boundary('O2', top=Fixed(0.25))
col.set_boundary('NO3', top=Fixed(0.11))
r5 = col.step(0.01)

print(json.dumps({
    'r1_recomp': r1.monolithic_solver_stats.recompiles,
    'warm_recomp': [r.monolithic_solver_stats.recompiles for r in (r2, r3, r4, r5)],
    'sig1': sig1,
    'sig_end': len(run.signatures),
}))
"""
    env = dict(os.environ, NUMBA_CACHE_DIR=str(cache_dir), NUMBA_NUM_THREADS='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    env['PYTHONPATH'] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out1 = subprocess.check_output([sys.executable, '-c', script], env=env, text=True)
    out2 = subprocess.check_output([sys.executable, '-c', script], env=env, text=True)
    import json
    d1, d2 = json.loads(out1), json.loads(out2)
    assert d1['warm_recomp'] == [0, 0, 0, 0]
    assert d1['sig1'] == d1['sig_end'] == 1
    assert d2['r1_recomp'] == 0
    assert d2['warm_recomp'] == [0, 0, 0, 0]
    assert d2['sig1'] == d2['sig_end'] == 1


def test_reservoir_set_boundary_atomicity_and_bottom_updates():
    """Atomic set_boundary on failure, post-stream Reservoir->Fixed+exchange, and bottom updates."""
    # 1. Pre-stream Reservoir -> Fixed(-0.5) under raise keeps reservoir intact (no KeyError on step)
    col1 = _mono_col(backend='numpy', negative_policy='raise', negative_tol=1e-8)
    col1.add_species('A', D=5.0, init_conc=0.2, phase='aqueous',
                     top=Reservoir(10.0, conc=0.3), bottom=NoFlux())
    with pytest.raises(NegativeConcentrationError):
        col1.set_boundary('A', top=Fixed(-0.5))
    assert '_reservoir' in col1.species['A']
    assert col1.species['A']['bc_top_type'] == 'reservoir'
    rep1 = col1.step(0.02)
    assert rep1.reservoir_top is not None and 'A' in rep1.reservoir_top

    # 2. Post-stream Reservoir -> Fixed(0.4) followed by add_nonlocal_exchange(c0=0.5): check & step pass
    col2 = _mono_col(backend='numpy', negative_policy='raise', negative_tol=1e-8)
    col2.add_species('A', D=5.0, init_conc=0.2, phase='aqueous',
                     top=Reservoir(10.0, conc=0.3), bottom=NoFlux())
    col2.add_nonlocal_exchange('A', 2.0, c0='top')
    col2.step(0.02)
    col2.set_boundary('A', top=Fixed(0.4))
    col2.add_nonlocal_exchange('A', 2.0, c0=0.5)
    assert col2.check().ok
    rep2 = col2.step(0.02)
    assert rep2.reservoir_top is None
    assert col2.profiles['A'][0] == pytest.approx(0.4)

    # 3. Pre-stream and post-stream set_boundary(bottom=...) on a reservoir species succeed
    col3 = _mono_col(backend='numpy', negative_policy='raise', negative_tol=1e-8)
    col3.add_species('A', D=5.0, init_conc=0.2, phase='aqueous',
                     top=Reservoir(10.0, conc=0.3), bottom=NoFlux())
    col3.set_boundary('A', bottom=Fixed(0.1))
    assert col3.species['A']['bc_top_type'] == 'reservoir'
    assert col3.species['A']['bc_bot_type'] == 'dirichlet'
    assert col3.profiles['A'][-1] == pytest.approx(0.1)
    r3a = col3.step(0.02)
    assert r3a.reservoir_top is not None and col3.profiles['A'][-1] == pytest.approx(0.1)
    col3.set_boundary('A', bottom=Fixed(0.15))
    r3b = col3.step(0.02)
    assert r3b.reservoir_top is not None and col3.profiles['A'][-1] == pytest.approx(0.15)

    # 4. Pre-stream set_boundary(top=Reservoir, bottom=Fixed(-1.0)) under raise is atomic
    col4 = _mono_col(backend='numpy', negative_policy='raise', negative_tol=1e-8)
    col4.add_species('A', D=5.0, init_conc=0.2, phase='aqueous', top=Fixed(0.2), bottom=NoFlux())
    with pytest.raises(NegativeConcentrationError):
        col4.set_boundary('A', top=Reservoir(10.0, conc=0.2), bottom=Fixed(-1.0))
    assert col4.species['A']['bc_top_type'] == 'dirichlet'
    assert '_reservoir' not in col4.species['A']
    assert '_reservoir_pending' not in col4.species['A']


@pytest.mark.parametrize('backend', _BACKENDS)
def test_reservoir_raise_zero_tol_and_small_neg_tol(backend):
    """Spec 5.3: 'raise' with negative_tol=0.0 checks strict commit floor; 0 < ntol < atol uses -ntol."""
    # 1. negative_tol=0.0: in-step guard off, commit enforces strict min(0, C_eq)
    col_zero = _mono_col(backend=backend, dt=0.02, tend=0.2, negative_policy='raise',
                         negative_tol=0.0, atol=1e-4, rtol=1e-3)
    col_zero.add_species('A', D=1.0, init_conc=0.0, phase='aqueous',
                         top=Reservoir(1.0, conc=0.0, source=-1e-3), bottom=NoFlux())
    with pytest.raises(NegativeConcentrationError):
        col_zero.step(0.02)

    # Negative opening C_eq < 0 lifted by diffusion satisfies strict commit floor min(0, C_eq)
    col_open = _mono_col(backend=backend, dt=0.02, tend=0.2, negative_policy='raise',
                         negative_tol=0.0, atol=1e-8, rtol=1e-5)
    col_open.add_species('A', D=5.0, init_conc=0.2, phase='aqueous',
                         top=Reservoir(1.0, conc=None, source=0.0), bottom=NoFlux())
    col_open.set_state({'A': np.array([-1e-4, 0.2, 0.2, 0.2, 0.2, 0.2])})
    rep_open = col_open.step(0.02)
    assert rep_open.reservoir_top['A'] > 0.0

    # 2. 0 < negative_tol < atol: floor is -negative_tol (tighter than -atol)
    col_tight = _mono_col(backend=backend, dt=0.02, tend=0.2, negative_policy='raise',
                          negative_tol=1e-5, atol=1e-3, rtol=1e-3)
    col_tight.add_species('A', D=1.0, init_conc=0.0, phase='aqueous',
                          top=Reservoir(1.0, conc=0.0, source=-0.01), bottom=NoFlux())
    with pytest.raises(MonolithicSolverError) as exc_t:
        col_tight.step(0.02)
    assert exc_t.value.reason == 'underflow'
    assert exc_t.value.species == 'A' and exc_t.value.node == 0


@pytest.mark.parametrize('target_bc', [Flux(0.05), TotalFlux(0.05), NoFlux()])
def test_reservoir_switch_to_flux_totalflux_noflux(target_bc):
    """Spec 3.2: switching Reservoir -> Flux / TotalFlux / NoFlux leaves reservoir mode cleanly."""
    col = _mono_col(backend='numpy', dt=0.02, tend=0.2)
    col.add_species('A', D=5.0, w=0.2, init_conc=0.3, phase='aqueous',
                    top=Reservoir(5.0, conc=0.4), bottom=NoFlux())
    r1 = col.step(0.02)
    assert r1.reservoir_top is not None
    col.set_boundary('A', top=target_bc)
    assert '_reservoir' not in col.species['A']
    assert '_reservoir_pending' not in col.species['A']
    r2 = col.step(0.02)
    assert r2.reservoir_top is None and r2.reservoir_delta is None
    _assert_reservoir_closures(r2, (), {}, {}, {}, 0.02)


@pytest.mark.parametrize('backend', _BACKENDS)
def test_reservoir_n2_dirichlet_bottom_and_registration_order(backend):
    """Spec 4.1 & 3.4: N=2 Dirichlet-bottom end-to-end step and multi-reservoir registration order."""
    # End-to-end N=2 column with Dirichlet bottom
    col_n2 = _mono_col(backend=backend, length=0.5, dx=0.5, dt=0.02, tend=0.2)
    assert col_n2.N == 2
    col_n2.add_species('A', D=10.0, w=0.3, init_conc=0.2, phase='aqueous',
                       top=Reservoir(2.0, conc=0.4, source=0.1), bottom=Fixed(0.1))
    r_n2 = col_n2.step(0.02)
    assert col_n2.profiles['A'][1] == pytest.approx(0.1, rel=0, abs=0)
    _assert_reservoir_closures(r_n2, ('A',), {'A': 2.0}, {'A': 0.1}, {'A': 0.4}, 0.02)

    # Multi-reservoir StepReport preserves registration order (not alphabetical)
    col_ord = _mono_col(backend=backend, dt=0.02, tend=0.2)
    col_ord.add_species('Z_sp', D=5.0, init_conc=0.2, phase='aqueous', top=Reservoir(5.0, conc=0.3))
    col_ord.add_species('NonRes', D=5.0, init_conc=0.2, phase='aqueous', top=Fixed(0.2))
    col_ord.add_species('A_sp', D=5.0, init_conc=0.2, phase='aqueous', top=Reservoir(5.0, conc=0.2))
    col_ord.add_species('M_sp', D=5.0, init_conc=0.2, phase='aqueous', top=Reservoir(5.0, conc=0.1))
    r_ord = col_ord.step(0.02)
    assert list(r_ord.reservoir_top.keys()) == ['Z_sp', 'A_sp', 'M_sp']
    assert list(r_ord.reservoir_delta.keys()) == ['Z_sp', 'A_sp', 'M_sp']


def test_reservoir_multistep_mass_balance_partial_pending_and_phase_validation():
    """Spec 3.3, 6.2 & 7: multi-step mass_balance(), partial pending restore, density & late phase rejection."""
    # 1. Multi-step col.mass_balance() closes sediment budget cleanly
    col_mb = _build_coupled_reservoir_column(backend='numpy', H=5.0, source_o2=0.1, dt=0.02)
    for _ in range(3):
        col_mb.step(0.02)
    mb = col_mb.mass_balance()
    for nm in ('O2', 'DIC', 'Bg', 'OM', 'Acc'):
        assert float(np.max(np.abs(mb[nm].relative_residual))) <= 1e-12

    # 2. Partial StepState.reservoir_pending restore clears other reservoir's pending reset
    col_p = _mono_col(backend='numpy', dt=0.01, tend=0.1)
    col_p.add_species('O2', D=10.0, init_conc=0.2, phase='aqueous', top=Reservoir(5.0, conc=0.3))
    col_p.add_species('NO3', D=10.0, init_conc=0.1, phase='aqueous', top=Reservoir(5.0, conc=None))
    st_partial = col_p.get_state()
    assert st_partial.reservoir_pending == {'O2': 0.3}
    col_p.set_boundary('NO3', top=Reservoir(5.0, conc=0.5))
    assert col_p.species['NO3']['_reservoir_pending'] == 0.5
    col_p.set_state(st_partial)
    assert col_p.species['O2']['_reservoir_pending'] == 0.3
    assert col_p.species['NO3']['_reservoir_pending'] is None

    # 3. density is not None without phase='solid' rejected
    col_d = _mono_col(backend='numpy')
    with pytest.raises(ValueError, match='solid'):
        col_d.add_species('SolD', theta=0.8, D=1.0, init_conc=0.2, density=2.5, top=Reservoir(10.0))
    assert 'SolD' not in col_d.species

    # 4. Late phased-species invalidation at check() and step()
    col_ph = _mono_col(backend='numpy')
    col_ph.add_species('U', theta=0.8, D=1.0, init_conc=0.2, top=Reservoir(10.0, conc=0.2))
    col_ph.add_species('P', D=1.0, init_conc=0.2, phase='aqueous', top=Fixed(0.2))
    with pytest.raises(ValueError, match='no phase'):
        col_ph.check()
    with pytest.raises(ValueError, match='no phase'):
        col_ph.step(0.02)
